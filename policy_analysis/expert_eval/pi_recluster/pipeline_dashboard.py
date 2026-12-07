"""Pipeline observability metrics, Trackio logger, and drop-in Gradio tab.

Reads the shared-filesystem telemetry emitted by the Jean Zay pipeline:
  - fsqueue directories: <root>/prescreen/queue, <root>/extract/queue, <root>/queue
  - event logs:          <root>/events/*.jsonl  (written by _events.py)
  - carbon logs:         <root>/**/emissions.csv (written by _carbon.py)
  - benchmark summary:   <root>/bench/summary.json (written by summarize_bench.py)

Embed in an existing Gradio app (inside `with gr.Tabs():`):
    from pipeline_dashboard import build_pipeline_tab
    build_pipeline_tab(default_root="/path/to/pi_recluster")

Or push a snapshot to Trackio:
    python pipeline_dashboard.py --root /path/to/pi_recluster --trackio-project sufficiency-pipeline

Or run standalone:
    python pipeline_dashboard.py --root /path/to/pi_recluster --serve
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

import fsqueue

STAGES = [
    ("prescreen", "prescreen/queue", "prescreen/outputs"),
    ("extract", "extract/queue", "extract/outputs"),
    ("classify", "queue", "outputs"),
]


def _read_events(events_dir: Path) -> list[dict[str, Any]]:
    if not events_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(events_dir.glob("*.jsonl")):
        try:
            with path.open() as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue
    rows.sort(key=lambda r: r.get("ts", 0.0))
    return rows


def _infer_stage(ev: dict[str, Any]) -> str:
    if ev.get("stage"):
        return str(ev["stage"])
    q = str(ev.get("queue", ""))
    if "prescreen" in q:
        return "prescreen"
    if "extract" in q:
        return "extract"
    return "classify"


def _read_emissions(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in sorted(root.rglob("emissions.csv")):
        try:
            with p.open() as fh:
                for rec in csv.DictReader(fh):
                    rows.append({
                        "file": str(p.relative_to(root)),
                        "stage": rec.get("project_name") or p.parent.name,
                        "duration_h": round(float(rec.get("duration", 0) or 0) / 3600, 3),
                        "energy_kwh": round(float(rec.get("energy_consumed", 0) or 0), 4),
                        "co2_kg": round(float(rec.get("emissions", 0) or 0), 4),
                        "gpu_model": rec.get("gpu_model", ""),
                    })
        except OSError:
            continue
    return rows


def collect_pipeline_metrics(root: str | Path, stale_ttl_s: float = 7200.0) -> dict[str, Any]:
    """Collect queue progress, throughput/errors, carbon, and benchmark tables."""
    root = Path(root)
    now = time.time()
    events = _read_events(root / "events")

    # Aggregate event stats per stage
    stage_ev: dict[str, dict[str, Any]] = {}
    timeline_rows: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for ev in events:
        st = _infer_stage(ev)
        bucket = stage_ev.setdefault(
            st,
            {"items_done": 0, "fails": 0, "units_done": 0, "first_ts": None, "last_ts": None, "rates": []},
        )
        ts = ev.get("ts")
        if ts is not None:
            bucket["first_ts"] = ts if bucket["first_ts"] is None else min(bucket["first_ts"], ts)
            bucket["last_ts"] = ts if bucket["last_ts"] is None else max(bucket["last_ts"], ts)

        kind = ev.get("event", "")
        if kind == "unit_done":
            n_items = int(ev.get("items", 0) or 0)
            n_fails = int(ev.get("fails", 0) or 0)
            bucket["items_done"] += n_items
            bucket["fails"] += n_fails
            bucket["units_done"] += 1
            timeline_rows.append({
                "timestamp": dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "stage": st,
                "cum_units_done": bucket["units_done"],
                "cum_items_done": bucket["items_done"],
                "unit_fails": n_fails,
            })
        elif kind == "chunk_done":
            if ev.get("rate_req_s"):
                bucket["rates"].append(float(ev["rate_req_s"]))
        elif kind in ("stage_failed", "structured_output_degraded") or (
            kind == "stage_end" and ev.get("status") == "failed"
        ):
            warnings.append({
                "time_utc": dt.datetime.fromtimestamp(ts or 0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "stage": st,
                "event": kind,
                "host": ev.get("host", ""),
                "job_id": ev.get("job_id", ""),
            })

    # Queue status per stage
    stage_rows: list[dict[str, Any]] = []
    flat_scalars: dict[str, float] = {}
    for stage_name, q_rel, _ in STAGES:
        q_dir = root / q_rel
        if q_dir.exists():
            st_counts = fsqueue.stats(q_dir)
            stale = sum(
                1
                for p in (q_dir / "claimed").glob(f"*{fsqueue.CLAIM_SEP}*")
                if now - p.stat().st_mtime > stale_ttl_s
            )
        else:
            st_counts = {"todo": 0, "claimed": 0, "done": 0}
            stale = 0

        total_u = st_counts["todo"] + st_counts["claimed"] + st_counts["done"]
        pct = round(100.0 * st_counts["done"] / total_u, 1) if total_u else 0.0
        ev_info = stage_ev.get(stage_name, {})
        items_done = int(ev_info.get("items_done", 0))
        fails = int(ev_info.get("fails", 0))
        fail_pct = round(100.0 * fails / items_done, 2) if items_done else 0.0

        elapsed_s = (
            (ev_info["last_ts"] - ev_info["first_ts"])
            if ev_info.get("first_ts") and ev_info.get("last_ts") and ev_info["last_ts"] > ev_info["first_ts"]
            else 0.0
        )
        req_s = round(items_done / elapsed_s, 1) if elapsed_s > 0 else (
            round(ev_info["rates"][-1], 1) if ev_info.get("rates") else 0.0
        )
        rem_u = st_counts["todo"] + st_counts["claimed"]
        u_done = st_counts["done"]
        eta_min = round((elapsed_s / 60.0) * rem_u / u_done, 1) if (elapsed_s > 0 and u_done > 0) else None

        stage_rows.append({
            "stage": stage_name,
            "todo_units": st_counts["todo"],
            "claimed_units": st_counts["claimed"],
            "stale_claims": stale,
            "done_units": u_done,
            "pct_done": pct,
            "items_done": items_done,
            "fails": fails,
            "fail_rate_pct": fail_pct,
            "agg_req_s": req_s,
            "eta_min": eta_min,
        })
        flat_scalars[f"{stage_name}/pct_done"] = pct
        flat_scalars[f"{stage_name}/done_units"] = float(u_done)
        flat_scalars[f"{stage_name}/todo_units"] = float(st_counts["todo"])
        flat_scalars[f"{stage_name}/claimed_units"] = float(st_counts["claimed"])
        flat_scalars[f"{stage_name}/stale_claims"] = float(stale)
        flat_scalars[f"{stage_name}/items_done"] = float(items_done)
        flat_scalars[f"{stage_name}/fail_rate_pct"] = fail_pct
        flat_scalars[f"{stage_name}/agg_req_s"] = req_s

    # Carbon & GPU-hours
    emissions_rows = _read_emissions(root)
    total_gpu_h = round(sum(r["duration_h"] for r in emissions_rows), 2)
    total_co2_kg = round(sum(r["co2_kg"] for r in emissions_rows), 3)
    flat_scalars["carbon/total_gpu_hours"] = total_gpu_h
    flat_scalars["carbon/total_co2_kg"] = total_co2_kg

    # Benchmarks (if present)
    bench_cls: list[dict[str, Any]] = []
    bench_ext: list[dict[str, Any]] = []
    bench_json = root / "bench" / "summary.json"
    if bench_json.exists():
        try:
            b = json.loads(bench_json.read_text())
            bench_cls = b.get("classification", [])
            bench_ext = b.get("extraction", [])
        except json.JSONDecodeError:
            pass

    return {
        "updated_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "stages": stage_rows,
        "timeline": timeline_rows,
        "emissions": emissions_rows,
        "total_gpu_h": total_gpu_h,
        "total_co2_kg": total_co2_kg,
        "bench_classification": bench_cls,
        "bench_extraction": bench_ext,
        "warnings": warnings[-50:],
        "scalars": flat_scalars,
    }


def log_to_trackio(metrics: dict[str, Any], project: str = "sufficiency-pipeline", run_name: str | None = None) -> bool:
    """Push scalar pipeline metrics to Trackio (no-op if trackio is not installed)."""
    try:
        import trackio  # type: ignore
    except ImportError:
        print("[trackio] package not installed; skipping Trackio logging")
        return False

    trackio.init(project=project, name=run_name or f"pipeline-{dt.datetime.now().strftime('%Y%m%d-%H%M')}")
    trackio.log(metrics["scalars"])
    trackio.finish()
    return True


def _render_state(root_str: str):
    m = collect_pipeline_metrics(root_str)
    stages_df = pd.DataFrame(m["stages"])
    timeline_df = pd.DataFrame(m["timeline"]) if m["timeline"] else pd.DataFrame(
        columns=["timestamp", "stage", "cum_units_done", "cum_items_done", "unit_fails"]
    )
    emissions_df = pd.DataFrame(m["emissions"]) if m["emissions"] else pd.DataFrame(
        columns=["file", "stage", "duration_h", "energy_kwh", "co2_kg", "gpu_model"]
    )
    bench_cls_df = pd.DataFrame(m["bench_classification"]) if m["bench_classification"] else pd.DataFrame()
    bench_ext_df = pd.DataFrame(m["bench_extraction"]) if m["bench_extraction"] else pd.DataFrame()
    warn_df = pd.DataFrame(m["warnings"]) if m["warnings"] else pd.DataFrame(
        columns=["time_utc", "stage", "event", "host", "job_id"]
    )

    total_done = sum(r["items_done"] for r in m["stages"])
    total_active = sum(r["claimed_units"] for r in m["stages"])
    total_stale = sum(r["stale_claims"] for r in m["stages"])
    banner = (
        f"**Pipeline Telemetry** (`{root_str}`) — updated `{m['updated_utc']}`  \n"
        f"- **Active claimed units:** `{total_active}` (stale: `{total_stale}`)  \n"
        f"- **Total items processed (logged):** `{total_done:,}`  \n"
        f"- **Tracked compute / carbon:** `{m['total_gpu_h']} GPU-h` | `{m['total_co2_kg']} kg CO₂eq`"
    )
    return banner, stages_df, timeline_df, emissions_df, bench_cls_df, bench_ext_df, warn_df


def build_pipeline_tab(default_root: str = "data", tab_label: str = "Pipeline & GPU Telemetry"):
    """Drop-in Gradio Tab to embed inside an existing `with gr.Tabs():` app."""
    import gradio as gr  # type: ignore

    with gr.Tab(tab_label):
        with gr.Row():
            root_in = gr.Textbox(value=default_root, label="Pipeline Root ($WORK/pi_recluster mirror)", scale=4)
            refresh_btn = gr.Button("Refresh Metrics", variant="primary", scale=1)

        banner_md = gr.Markdown()
        gr.Markdown("### 1. Stage Queue Progress, Throughput & ETA")
        stages_tbl = gr.Dataframe(interactive=False, wrap=True)

        gr.Markdown("### 2. Cumulative Items Processed Over Time")
        timeline_plot = gr.LinePlot(
            x="timestamp",
            y="cum_items_done",
            color="stage",
            title="Cumulative Items Completed per Stage",
            tooltip=["timestamp", "stage", "cum_items_done", "cum_units_done", "unit_fails"],
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### 3. Compute & Carbon Footprint (`emissions.csv`)")
                emissions_tbl = gr.Dataframe(interactive=False, wrap=True)
            with gr.Column():
                gr.Markdown("### 4. Warnings & Failures")
                warn_tbl = gr.Dataframe(interactive=False, wrap=True)

        gr.Markdown("### 5. Model Benchmark Summary (`bench/summary.json`)")
        with gr.Row():
            bench_cls_tbl = gr.Dataframe(label="Sufficiency Classification (760 Gold)", interactive=False)
            bench_ext_tbl = gr.Dataframe(label="Policy Extraction (90 Gold)", interactive=False)

        outputs = [banner_md, stages_tbl, timeline_plot, emissions_tbl, bench_cls_tbl, bench_ext_tbl, warn_tbl]
        refresh_btn.click(fn=_render_state, inputs=[root_in], outputs=outputs)
        return root_in, refresh_btn, outputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Pipeline root directory (e.g. $WORK/pi_recluster)")
    ap.add_argument("--trackio-project", default=None, help="If set, push scalar snapshot to Trackio")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--serve", action="store_true", help="Launch standalone Gradio dashboard")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()

    metrics = collect_pipeline_metrics(args.root)
    if args.trackio_project:
        log_to_trackio(metrics, project=args.trackio_project, run_name=args.run_name)

    if args.serve:
        import gradio as gr  # type: ignore

        with gr.Blocks(title="ChatSufficiency Pipeline Telemetry") as demo:
            with gr.Tabs():
                build_pipeline_tab(default_root=args.root)
        demo.launch(server_port=args.port)
    else:
        print(json.dumps({"updated_utc": metrics["updated_utc"], "stages": metrics["stages"], "scalars": metrics["scalars"]}, indent=2))


if __name__ == "__main__":
    main()
