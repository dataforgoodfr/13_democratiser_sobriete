"""Aggregate Jean Zay model benchmark results (classification + extraction) into a table.

Reads:
  - Classification outputs: <bench_dir>/gold_predictions_*.jsonl scored against gold/gold.parquet
  - Extraction outputs:     <bench_dir>/extract_*.jsonl checked for JSON & [SECTOR] [TYPE] [ACTOR] format

Writes <bench_dir>/SUMMARY.md and <bench_dir>/summary.json.

Usage:
    python summarize_bench.py --bench-dir "$WORK/pi_recluster/bench" --gold gold/gold.parquet
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

TAG_RE = re.compile(r"^\[[A-Z_]+\]\s+\[[A-Z_]+\]\s+\[[A-Z_]+\]\s+\S+")


def score_classification(pred_path: Path, gold: pd.DataFrame) -> dict:
    recs = {}
    errors = 0
    total = 0
    with pred_path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            r = json.loads(line)
            if "error" in r:
                errors += 1
                continue
            recs[r["policy_uid"]] = r

    valid = tp = fp = fn = tn = exact_5 = strict_tp = strict_tot = sub_ok = sub_tot = 0
    for _, row in gold.iterrows():
        r = recs.get(row["policy_id"])
        if r is None:
            continue
        valid += 1
        g_cat, p_cat = row["category"], r.get("category")
        if p_cat == g_cat:
            exact_5 += 1
        g_pos = g_cat in ("sufficiency", "ambiguous")
        p_pos = p_cat in ("sufficiency", "ambiguous")
        tp += int(g_pos and p_pos)
        fp += int((not g_pos) and p_pos)
        fn += int(g_pos and (not p_pos))
        tn += int((not g_pos) and (not p_pos))
        if g_cat == "sufficiency":
            strict_tot += 1
            if p_cat == "sufficiency":
                strict_tp += 1
                g_sub, p_sub = row.get("sufficiency_code"), r.get("sub_code")
                if pd.notna(g_sub) and p_sub is not None:
                    sub_tot += 1
                    sub_ok += int(int(g_sub) == int(p_sub))

    acc = (tp + tn) / valid if valid else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "run": pred_path.stem.replace("gold_predictions_", ""),
        "valid": valid,
        "errors": errors,
        "bin_acc": round(100 * acc, 1),
        "prec": round(100 * prec, 1),
        "bin_rec": round(100 * rec, 1),
        "bin_f1": round(f1, 3),
        "strict_rec": round(100 * strict_tp / strict_tot, 1) if strict_tot else 0.0,
        "exact_5": round(100 * exact_5 / valid, 1) if valid else 0.0,
        "sub_acc": round(100 * sub_ok / sub_tot, 1) if sub_tot else 0.0,
    }


def score_extraction(pred_path: Path) -> dict:
    total = valid = errors = has_pol = n_pols = tag_ok = 0
    with pred_path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            r = json.loads(line)
            if "error" in r:
                errors += 1
                continue
            valid += 1
            pols = r.get("policies") or []
            if pols:
                has_pol += 1
                n_pols += len(pols)
                tag_ok += sum(1 for p in pols if TAG_RE.match(p.strip()))
    return {
        "run": pred_path.stem.replace("extract_", ""),
        "chunks": total,
        "valid": valid,
        "errors": errors,
        "chunks_with_policies_pct": round(100 * has_pol / valid, 1) if valid else 0.0,
        "avg_policies_per_chunk": round(n_pols / valid, 2) if valid else 0.0,
        "tag_format_ok_pct": round(100 * tag_ok / n_pols, 1) if n_pols else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--gold", default="gold/gold.parquet")
    args = ap.parse_args()

    bdir = Path(args.bench_dir)
    gold = pd.read_parquet(args.gold)

    cls_rows = [score_classification(p, gold) for p in sorted(bdir.glob("gold_predictions_*.jsonl"))]
    ext_rows = [score_extraction(p) for p in sorted(bdir.glob("extract_*.jsonl"))]

    lines = ["# Jean Zay Model Benchmark Summary\n"]
    if cls_rows:
        lines.append("## 1. Sufficiency Classification (760 Expert-Gold Rows)\n")
        lines.append("| Run | Valid | Err | Bin Acc | Prec | Bin Rec | Bin F1 | Strict Rec | 5-Class | Sub-code |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in cls_rows:
            lines.append(
                f"| {r['run']} | {r['valid']} | {r['errors']} | {r['bin_acc']}% | "
                f"{r['prec']}% | {r['bin_rec']}% | {r['bin_f1']} | {r['strict_rec']}% | "
                f"{r['exact_5']}% | {r['sub_acc']}% |"
            )
        lines.append("")

    if ext_rows:
        lines.append("## 2. Policy Extraction (89 Gold Chunks)\n")
        lines.append("| Run | Chunks | Valid | Err | Has Policies | Pols/Chunk | `[SEC][TYPE][ACT]` OK |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in ext_rows:
            lines.append(
                f"| {r['run']} | {r['chunks']} | {r['valid']} | {r['errors']} | "
                f"{r['chunks_with_policies_pct']}% | {r['avg_policies_per_chunk']} | "
                f"{r['tag_format_ok_pct']}% |"
            )
        lines.append("")

    md = "\n".join(lines)
    (bdir / "SUMMARY.md").write_text(md)
    (bdir / "summary.json").write_text(json.dumps({"classification": cls_rows, "extraction": ext_rows}, indent=2))
    print(md)


if __name__ == "__main__":
    main()
