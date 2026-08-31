#!/usr/bin/env python
"""Fit a step-0 probe that predicts ANSWER LENGTH, and emit an allocation CSV.

This is the only piece the length experiment adds. Capture already exists
(capture_task_features.py), the label already exists (metrics/math500.py writes
per_problem_tokens.csv), and the runner already exists (scripts/eval_LLaDA_ProbeLen.sh).
canvas_probe.py cannot be reused because it targets the solve grid -- P(solve @ canvas c) --
which is a different question from "how long will the answer be".

  features  hs_answer from capture_task_features.py, i.e. ONE forward pass over
            [prompt][MASK x c] before any token exists. Shape (N, layers, D).
  label     `effective_tokens` from per_problem_tokens.csv = generated tokens minus the
            trailing EOS padding. NOT total_raw_tokens, which is just the canvas and is
            constant across problems.
  output    doc_id,problem_id,length -- the schema LLaDA_ProbeLen reads. It rounds up to
            block_length and clamps to max_gen_length itself, so no snapping here.

Fit on one task, predict on another (math_train -> math500). Layer and alpha are chosen on a
validation split carved out of TRAIN; the eval task is touched only to predict, and its labels
only to report.

  python probe_outlen.py \
      --train-features results/features_math_train/features_math_train_c512.npz \
      --train-labels   results/outlen_labels/math_train_2048/per_problem_tokens.csv \
      --eval-features  results/features_math500/features_math500_c512.npz \
      --eval-labels    results/outlen_labels/math500_2048/per_problem_tokens.csv \
      --out results/alloc_probe_outlen.csv --scale 1.25
"""
from __future__ import annotations

import argparse
import csv
import glob

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ALPHAS = (1e2, 1e3, 1e4, 1e5)


def load(features_npz, labels_csv, label_col="effective_tokens"):
    """(hs_answer, length, doc_id, level) for docs present in BOTH files, aligned by doc_id."""
    z = np.load(features_npz, allow_pickle=True)
    lab = {}
    with open(labels_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lab[int(r["doc_id"])] = float(r[label_col])

    keep = [i for i, d in enumerate(z["doc_id"]) if int(d) in lab]
    if not keep:
        raise SystemExit(f"no doc_id overlap between {features_npz} and {labels_csv}")
    keep = np.asarray(keep)
    doc = z["doc_id"][keep].astype(int)
    return (z["hs_answer"][keep].astype(np.float32), np.array([lab[d] for d in doc]),
            doc, z["level"][keep])


def make_cv_folds(level, n_splits=5, seed=0):
    """Stratified-by-level CV: 20% test per fold, 60/20 of the total as train/val.

    Identical to dllm_probe/probe/cv.py in the companion repo, so the length target is
    estimated under the same protocol as the difficulty and success targets there and the
    paper needs one methods paragraph, not three.
    """
    idx = np.arange(len(level))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for trainval, test in skf.split(idx, level):
        try:
            train, val = train_test_split(trainval, test_size=0.25, random_state=seed,
                                          stratify=level[trainval])
        except ValueError:                       # a level too small to stratify
            train, val = train_test_split(trainval, test_size=0.25, random_state=seed)
        folds.append((train, val, test))
    return folds


def fit(X_all, y, tr, va):
    """Ridge on log2(tokens); layer and alpha picked on `va`. Returns predict().

    log2 because answer lengths are right-skewed and the downstream cost is multiplicative --
    being 100 tokens short matters far more on a 150-token answer than on a 900-token one.
    """
    t = np.log2(np.maximum(y, 1.0))

    best = None                       # (val MAE in tokens, layer, scaler, model)
    for L in range(X_all.shape[1]):
        X = X_all[:, L].astype(np.float64)
        sc = StandardScaler().fit(X[tr])
        A, B = sc.transform(X[tr]), sc.transform(X[va])
        for a in ALPHAS:
            m = Ridge(alpha=a).fit(A, t[tr])
            mae = np.abs(2.0 ** m.predict(B) - y[va]).mean()   # score in TOKENS, not log2
            if best is None or mae < best[0]:
                best = (mae, L, sc, m)

    mae, L, sc, m = best
    print(f"  layer {L}  val MAE {mae:.1f} tok")
    return lambda X_new: 2.0 ** m.predict(sc.transform(X_new[:, L].astype(np.float64)))


def report(name, pred, true, tol=50, big=200):
    """One row of Experiment 1. `under_big` is the column tied to accuracy, not MAE:
    short by <50 tok -> 64.7% solved, short by 200+ -> 14.9%, while over-allocating only
    wastes tokens."""
    e = pred - true
    print(f"{name:<12}{spearmanr(pred, true).correlation:>7.3f}{np.abs(e).mean():>9.1f}"
          f"{pred.mean():>10.0f}{(e < -tol).mean():>10.1%}{(e < -big).mean():>11.1%}"
          f"{(e > tol).mean():>10.1%}")


def read_alloc(path):
    """doc_id -> allocated length, from any allocator's CSV.

    Handles both schemas in this repo: `doc_id,prompt_len,alloc_length` (what SmartCrop and
    DAEDAL Stage-1 write, one file per rank) and `doc_id,problem_id,length` (what ProbeLen
    reads). Sharded runs write one file per rank, so pass a glob and they are merged.
    """
    out = {}
    for p in sorted(glob.glob(path)):
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                col = "alloc_length" if "alloc_length" in r else "length"
                out[int(r["doc_id"])] = float(r[col])
    if not out:
        raise SystemExit(f"no rows matched {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=int, default=0, metavar="K",
                    help="K-fold out-of-fold CV on the EVAL task instead of fitting on a "
                         "separate train task. Use this for datasets with no train split; the "
                         "folds match the companion repo's protocol exactly (stratified by "
                         "level, 20%% test, 60/20 train/val, seed 0).")
    ap.add_argument("--train-features", help="required unless --cv")
    ap.add_argument("--train-labels", help="required unless --cv")
    ap.add_argument("--eval-features", required=True)
    ap.add_argument("--eval-labels", default=None, help="optional; only to report accuracy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="safety margin on the prediction. Under- and over-allocation are NOT "
                         "symmetric: truncating costs accuracy, over-allocating costs tokens. "
                         "Pick this on train/val, never on the eval task.")
    ap.add_argument("--label-col", default="effective_tokens")
    ap.add_argument("--prefix", default="math", help="problem_id prefix")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", nargs="*", default=[], metavar="NAME=GLOB",
                    help="other allocators to score in the same table, e.g. "
                         "smartcrop=results/smartcrop/*/smartcrop_alloc.rank*.csv "
                         "stage1=results/stage1_only-2048/*/stage1_alloc.rank*.csv . "
                         "Scored on the docs they share with the probe, so every row is the "
                         "same problem set.")
    args = ap.parse_args()
    if not args.cv and not (args.train_features and args.train_labels):
        ap.error("give --train-features/--train-labels, or --cv K to fit on the eval task itself")

    Xev, yev, doc, lvl = load(args.eval_features, args.eval_labels or args.train_labels,
                              args.label_col)

    if args.cv:
        # OUT-OF-FOLD. Every problem's canvas is predicted by a model that never saw it, so the
        # concatenated predictions are a legitimate allocation for ONE generation run -- CV costs
        # no extra GPU here, because the expensive step is generation, not fitting.
        print(f"{args.cv}-fold CV on {len(yev)} docs, {Xev.shape[1]} layers "
              f"(stratified by level, seed {args.seed})")
        pred = np.full(len(yev), np.nan)
        for i, (tr, va, te) in enumerate(make_cv_folds(lvl, args.cv, args.seed)):
            print(f"  fold {i}: ", end="")
            pred[te] = fit(Xev, yev, tr, va)(Xev[te])
        assert not np.isnan(pred).any(), "some docs never landed in a test fold"
    else:
        Xtr, ytr, _, _ = load(args.train_features, args.train_labels, args.label_col)
        print(f"train: {len(ytr)} docs, {Xtr.shape[1]} layers")
        tr, va = train_test_split(np.arange(len(ytr)), test_size=0.2, random_state=args.seed)
        pred = fit(Xtr, ytr, tr, va)(Xev)
    pred = pred * args.scale

    if args.eval_labels:
        # Every predictor is scored on the SAME docs -- the intersection of the probe's eval
        # set and each allocator's rows -- so the rows are comparable and not just similar.
        others = {}
        for spec in args.compare:
            name, _, path = spec.partition("=")
            others[name] = read_alloc(path)
        shared = doc
        for m in others.values():
            shared = np.array([d for d in shared if d in m])

        idx = {d: i for i, d in enumerate(doc)}
        sel = np.array([idx[d] for d in shared])
        print(f"\neval: {len(shared)} docs"
              + (f" (intersection with {', '.join(others)})" if others else ""))
        print(f"{'predictor':<12}{'rho':>7}{'MAE':>9}{'mean':>10}{'short>50':>10}"
              f"{'short>200':>11}{'long>50':>10}")
        report("probe", pred[sel], yev[sel])
        for name, m in others.items():
            report(name, np.array([m[d] for d in shared]), yev[sel])
        report("oracle", yev[sel], yev[sel])

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "problem_id", "length"])
        for d, p in zip(doc, pred):
            w.writerow([int(d), f"{args.prefix}-{int(d):05d}", int(round(float(p)))])
    print(f"wrote {args.out}: {len(doc)} rows (scale={args.scale})")


if __name__ == "__main__":
    main()
