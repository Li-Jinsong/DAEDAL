#!/usr/bin/env python
"""Predict the canvas a problem needs, from step-0 (or mid-trajectory) features.

MODEL
  One binary probe PER CANVAS: P(solve @ c | features), c in {32,64,128,256,512}. Five separate
  fits, not one pooled model with canvas as a feature -- the pooled version shares weights across
  canvases and dilutes the per-rung structure that actually carries the signal.

ALLOCATION
  Walk the ladder low->high and take the first canvas with P(solve) >= tau, else the top rung.
  That discretizes to exactly the measured canvases, so the result can be scored offline against
  results/math_train_baseline_daedal -- the full 5-canvas solve grid. No GPU.

WHERE THE FEATURES COME FROM  (--features-at)
  own        each canvas's probe reads features captured AT that canvas (k=0 only; the c32/c128/
             c256/c512 files have no mid-trajectory capture)
  c64:K      all five probes read canvas-64 features at denoising step K (K in 0,8,16,32)
             -- this is the only way to sweep denoising steps, since only c64 has k>0 files

REPORTED
  exact      allocated canvas == true min_solving_canvas   (solvable docs only)
  solve      did the allocated canvas actually solve it    (looked up in the grid)
  tokens     mean canvas + 16 (the eos_check_tokens/2 window the eval adds)
  vs uniform solve-rate minus the uniform baseline interpolated to the same token budget

Examples
  python canvas_probe.py                                  # every block, features at own canvas
  python canvas_probe.py --features-at c64:8              # same, but mid-trajectory features
  python canvas_probe.py --blocks "ALL tabular,hs_answer@L32" --models linear,mlp
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

CS = (32, 64, 128, 256, 512)
EOS_PAD = 16
FEAT_DIR = "results/features_math_train"
LABEL_DIR = "results/math_train_baseline_daedal"

BLOCKS = ["extra_stats", "conf_stats", "eos_profile", "entropy_profile", "top1_profile",
          "norm_profile", "cos_prompt_answer", "hs_answer", "hs_answer@L16", "hs_answer@L32",
          "hs_prompt_answer@L16", "ALL tabular", "ALL tabular + hs@L32"]


def tb(s):
    return 1 if str(s).strip().lower() in ("1", "true", "yes") else 0


def load_labels():
    solved = {}
    for c in CS:
        for r in csv.DictReader(open(f"{LABEL_DIR}/math_train_{c}/per_problem_tokens.csv")):
            solved.setdefault(int(r["doc_id"]), {})[c] = tb(r["is_correct"])
    return solved


def npz_path(canvas, k):
    return f"{FEAT_DIR}/features_math_train_c{canvas}{'' if k == 0 else f'_k{k}'}.npz"


def get_block(z, name, n, tr, seed):
    """Return the named feature block; hidden-state blocks are PCA'd to keep the fit honest."""
    if name == "ALL tabular":
        return np.concatenate([z["extra_stats"], z["conf_stats"], z["eos_profile"],
                               z["entropy_profile"], z["top1_profile"],
                               z["cos_prompt_answer"]], axis=1)
    if name == "ALL tabular + hs@L32":
        tab = get_block(z, "ALL tabular", n, tr, seed)
        hs = get_block(z, "hs_answer@L32", n, tr, seed)
        return np.concatenate([tab, hs], axis=1)
    if name == "norm_profile":
        return z["norm_profile"].reshape(n, -1)
    if "@L" in name:
        pool, layer = name.split("@L")
        X = z[pool][:, int(layer), :].astype(np.float32)
        return PCA(n_components=64, random_state=seed).fit(X[tr]).transform(X)
    X = z[name]
    if X.ndim > 2:                      # bare pool name, e.g. hs_answer -> (n, layers, D)
        X = X.reshape(n, -1).astype(np.float32)
    if X.shape[1] > 256:                # keep wide blocks from swamping 2610 training rows
        X = PCA(n_components=64, random_state=seed).fit(X[tr]).transform(X)
    return X


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-at", default="own",
                    help="'own' = features at each probe's canvas (k=0); 'c64:K' = canvas-64 "
                         "features at denoising step K (0,8,16,32)")
    ap.add_argument("--blocks", default=",".join(BLOCKS))
    ap.add_argument("--models", default="linear,mlp")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.2, help="used only to pick tau")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--never-fallback", default="min", choices=["min", "max"],
                    help="canvas for docs where no rung clears tau (they fail everywhere, so "
                         "'min' wastes the fewest tokens; 'max' is DAEDAL/ProbeLen behaviour)")
    args = ap.parse_args(argv)

    solved = load_labels()
    src = args.features_at
    if src == "own":
        Z = {c: np.load(npz_path(c, 0), allow_pickle=True) for c in CS}
        label = "features@own canvas (k=0)"
    else:
        k = int(src.split(":")[1])
        z = np.load(npz_path(64, k), allow_pickle=True)
        Z = {c: z for c in CS}
        label = f"features@c64 k={k}"

    docs = [int(d) for d in Z[CS[0]]["doc_id"]]
    n = len(docs)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    nte = int(n * args.test_frac)
    nva = int(n * args.val_frac)
    te, va, tr = perm[:nte], perm[nte:nte + nva], perm[nte + nva:]

    grid = np.array([[solved[d][c] for c in CS] for d in docs])          # (n, 5)
    mincol = np.where(grid.any(1), grid.argmax(1), -1)                   # -1 == never solved
    tok = np.array([c + EOS_PAD for c in CS], float)

    print(f"{label}   docs={n}  train={len(tr)} val={len(va)} test={len(te)}")
    print(f"solvable={int((mincol >= 0).mean() * 100)}%   "
          f"min_canvas dist: " + " ".join(
              f"c{CS[i]}={int((mincol == i).sum())}" for i in range(len(CS))) +
          f"  never={int((mincol < 0).sum())}")

    sol_te = te[mincol[te] >= 0]
    print(f"\n--- reference on the SAME test docs ---")
    print(f"{'policy':<26}{'tokens':>8}{'solve':>8}{'exact':>8}")
    for i, c in enumerate(CS):
        print(f"{'uniform ' + str(c):<26}{tok[i]:>8.0f}{100*grid[te, i].mean():>7.1f}%"
              f"{100*(mincol[sol_te] == i).mean():>7.1f}%")
    orc_t = np.where(mincol[te] >= 0, tok[np.clip(mincol[te], 0, None)], tok[-1])
    print(f"{'ORACLE':<26}{orc_t.mean():>8.0f}{100*(mincol[te] >= 0).mean():>7.1f}%{100.0:>7.1f}%")

    print(f"\n{'block':<24}{'model':<8}{'tau':>5}{'tokens':>8}{'solve':>8}"
          f"{'exact':>8}{'vs uni':>8}")
    print("-" * 69)
    uni_solve = grid[te].mean(0)
    for bname in [b.strip() for b in args.blocks.split(",") if b.strip()]:
        X = {c: np.nan_to_num(get_block(Z[c], bname, n, tr, args.seed).astype(np.float64),
                              nan=0.0, posinf=0.0, neginf=0.0) for c in CS}
        for mname in [m.strip() for m in args.models.split(",")]:
            P = {}
            for i, c in enumerate(CS):
                sc = StandardScaler().fit(X[c][tr])
                y = grid[:, i]
                clf = (LogisticRegression(max_iter=3000)
                       if mname == "linear" else
                       MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
                                     early_stopping=True, random_state=args.seed))
                clf.fit(sc.transform(X[c][tr]), y[tr])
                P[i] = clf.predict_proba(sc.transform(X[c]))[:, 1]
            Pm = np.stack([P[i] for i in range(len(CS))], axis=1)

            def alloc(idx, tau):
                hit = Pm[idx] >= tau
                pick = np.argmax(hit, axis=1)
                # Nothing clears tau => the probe thinks NO canvas solves it. Those problems fail
                # at every rung, so the tokens are wasted either way -- spend the least, not the
                # most. (--never-fallback max reproduces the old top-rung behaviour.)
                pick[~hit.any(1)] = len(CS) - 1 if args.never_fallback == "max" else 0
                return pick

            def margin(idx, tau):
                """Solve rate MINUS uniform at the same token budget.

                Selecting tau on solve rate alone is degenerate: solve rate rises monotonically
                with canvas, so the argmax is always 'give everyone the top rung'. The quantity
                that actually defines a useful allocator is the gain over uniform at equal cost.
                """
                p = alloc(idx, tau)
                return grid[idx, p].mean() - np.interp(tok[p].mean(), tok, grid[idx].mean(0))

            best = max(((tau, margin(va, tau)) for tau in np.arange(.05, .96, .05)),
                       key=lambda t: t[1])[0]
            pick = alloc(te, best)
            solve = grid[te, pick].mean()
            exact = (pick[mincol[te] >= 0] == mincol[sol_te]).mean()
            t = tok[pick].mean()
            print(f"{bname:<24}{mname:<8}{best:>5.2f}{t:>8.0f}{100*solve:>7.1f}%"
                  f"{100*exact:>7.1f}%{100*(solve - np.interp(t, tok, uni_solve)):>+8.1f}")


if __name__ == "__main__":
    main()
