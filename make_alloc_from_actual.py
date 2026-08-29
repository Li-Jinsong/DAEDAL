#!/usr/bin/env python
"""Turn an ACTUAL-generation-length measurement into an allocation CSV.

Source: a uniform-baseline run's per_problem_tokens.csv. `total_raw_tokens` there is constant
(canvas + eos_check_tokens/2), so it says nothing per problem; the informative column is
`effective_tokens` = total minus the trailing EOS padding, i.e. how long the answer actually
was. That is the oracle-ish "this problem needed N tokens" signal.

Emits the same schema as results/alloc_probe_*_continuous.csv:  doc_id,problem_id,length

  python make_alloc_from_actual.py \
      --src results/math_train_baseline_daedal/math_train_1024 \
      --out results/alloc_actual_math_train_1024.csv --scale 1.0
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir holding per_problem_tokens.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the measured length")
    ap.add_argument("--col", default="effective_tokens",
                    help="length column (total_raw_tokens is constant for a uniform run)")
    ap.add_argument("--prefix", default="math_train", help="problem_id prefix")
    ap.add_argument("--min", type=int, default=1, help="floor after scaling")
    ap.add_argument("--cap", type=int, default=None, help="ceiling after scaling (default none)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(args.src) / "per_problem_tokens.csv")))
    out = []
    for r in rows:
        d = int(r["doc_id"])
        L = int(round(float(r[args.col]) * args.scale))
        L = max(args.min, L)
        if args.cap:
            L = min(L, args.cap)
        out.append((d, f"{args.prefix}-{d:05d}", L))
    out.sort()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "problem_id", "length"])
        w.writerows(out)

    L = [x[2] for x in out]
    L_sorted = sorted(L)
    print(f"{args.out}: {len(out)} rows  (scale={args.scale}, col={args.col})")
    print(f"  min={min(L)}  p50={L_sorted[len(L)//2]}  mean={sum(L)/len(L):.1f}  max={max(L)}")


if __name__ == "__main__":
    main()
