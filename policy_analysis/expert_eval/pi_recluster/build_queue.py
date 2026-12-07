"""Split an items JSONL into fixed-size work units in an fsqueue todo/.

Run on the login node after `build_classify_input.py` (or
`build_pass2_input.py`). Idempotent restarts: done-ness is derived from the
outputs directory (--exclude-done-from), never from the queue itself —
rebuilding after a crash enqueues only rows that have no successful record
yet.

Usage:
    python build_queue.py \\
        --items to_classify_full.jsonl \\
        --queue-dir $WORK/pi_recluster/queue \\
        --exclude-done-from $WORK/pi_recluster/outputs \\
        --rebuild
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import fsqueue
from _events import emit
from classify_vllm import _load_done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--queue-dir", required=True)
    ap.add_argument("--unit-size", type=int, default=8_000)
    ap.add_argument("--exclude-done-from", default=None,
                    help="directory of output *.jsonl — rows already classified are skipped")
    ap.add_argument("--rebuild", action="store_true",
                    help="clear an existing queue before building")
    args = ap.parse_args()

    root = Path(args.queue_dir)
    if root.exists() and any(root.rglob("*.jsonl")):
        if not args.rebuild:
            raise SystemExit(f"{root} is not empty — pass --rebuild to replace it")
        shutil.rmtree(root)
    fsqueue.init(root)

    done: set = set()
    if args.exclude_done_from:
        for out in Path(args.exclude_done_from).glob("*.jsonl"):
            done |= _load_done(out)

    def _flush_unit(buf: list[str], idx: int) -> None:
        name = f"unit_{idx:05d}.jsonl"
        tmp = root / f".{name}.tmp"
        tmp.write_text("".join(buf))
        tmp.rename(root / "todo" / name)

    total = 0
    enqueued = 0
    units = 0
    buf: list[str] = []
    with Path(args.items).open() as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            it = json.loads(line)
            if (it["policy_uid"], it.get("cluster_uid")) in done:
                continue
            buf.append(line if line.endswith("\n") else line + "\n")
            enqueued += 1
            if len(buf) >= args.unit_size:
                _flush_unit(buf, units)
                buf.clear()
                units += 1
    if buf:
        _flush_unit(buf, units)
        units += 1

    skipped = total - enqueued
    print(f"{total:,} items, {skipped:,} already done, "
          f"{enqueued:,} enqueued in {units} unit(s) of {args.unit_size:,}")
    emit("queue_built", queue=str(root), units=units, items=enqueued, skipped_done=skipped)


if __name__ == "__main__":
    main()
