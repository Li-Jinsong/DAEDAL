#!/usr/bin/env python
"""Rank EVERY individual feature by how well it predicts the canvas a problem needs.

Two metrics per feature, because they answer different questions:

  RANK   |Spearman(feature, min_solving_canvas)| over SOLVABLE docs only.
         "Does this feature order problems by how much room they need?"
         Never-solved docs are excluded -- they have no min canvas, and including them just
         measures difficulty.

  MARG   mean over rungs of AUC( feature ; solves at next rung | did NOT solve at c ).
         "Among problems this canvas failed, does the feature say which ones a bigger canvas
         rescues?" Difficulty is conditioned out, so this is the allocator's actual question.
         0.5 = useless. Reported as |AUC-0.5| so sign conventions don't matter.

Columns: own = feature read at each canvas (k=0 only); k=0/8/16/32 = read at canvas 64 at that
denoising step (only c64 has mid-trajectory captures).
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CS = (32, 64, 128, 256, 512)
FEAT_DIR = "results/features_math_train"
LABEL_DIR = "results/math_train_baseline_daedal"


def tb(s):
    return 1 if str(s).strip().lower() in ("1", "true", "yes") else 0


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return 0.0 if d == 0 else float((rx * ry).sum() / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=0, help="only print the N best (0 = all)")
    args = ap.parse_args()

    solved = {}
    for c in CS:
        for r in csv.DictReader(open(f"{LABEL_DIR}/math_train_{c}/per_problem_tokens.csv")):
            solved.setdefault(int(r["doc_id"]), {})[c] = tb(r["is_correct"])

    def path(c, k):
        return f"{FEAT_DIR}/features_math_train_c{c}{'' if k == 0 else f'_k{k}'}.npz"

    SOURCES = [("own", {c: np.load(path(c, 0), allow_pickle=True) for c in CS})]
    for k in (0, 8, 16, 32):
        z = np.load(path(64, k), allow_pickle=True)
        SOURCES.append((f"k={k}", {c: z for c in CS}))

    docs = [int(d) for d in SOURCES[0][1][32]["doc_id"]]
    grid = np.array([[solved[d][c] for c in CS] for d in docs])
    mincol = np.where(grid.any(1), grid.argmax(1), -1)
    sol = mincol >= 0
    ymin = np.log2(np.array([CS[i] if i >= 0 else CS[-1] for i in mincol], float))
    print(f"docs={len(docs)}  solvable={sol.sum()} ({100*sol.mean():.1f}%)  "
          f"never={int((~sol).sum())}")

    names = [str(x) for x in SOURCES[0][1][32]["extra_names"]]
    NC = 13   # c32/c128/c256/c512 predate the 11 appended scalars

    def scalar(Z, c, j):
        return Z[c]["extra_stats"][:, j].astype(float)

    def rank_metric(vals):
        return abs(spearman(vals[sol], ymin[sol]))

    def marg_metric(getv):
        out = []
        for i in range(len(CS) - 1):
            keep = grid[:, i] == 0
            y = grid[keep, i + 1]
            if len(np.unique(y)) < 2:
                continue
            out.append(abs(roc_auc_score(y, getv(CS[i])[keep]) - 0.5))
        return float(np.mean(out)) if out else float("nan")

    for metric, title in (("rank", "RANK  |Spearman(feature, min_solving_canvas)|, solvable only"),
                          ("marg", "MARG  mean |AUC-0.5| : next rung solves it | this one failed")):
        rows = []
        for j, nm in enumerate(names):
            cells = []
            for sname, Z in SOURCES:
                if sname == "own" and j >= NC:
                    cells.append(float("nan"))          # not present in the older canvases
                    continue
                if metric == "rank":
                    cells.append(rank_metric(scalar(Z, 64 if sname != "own" else 512, j)))
                else:
                    cells.append(marg_metric(lambda c, Z=Z, j=j: scalar(Z, c, j)))
            rows.append((np.nanmax(cells), nm, cells))
        rows.sort(reverse=True)
        print(f"\n=== {title} ===")
        print(f"{'feature':<22}" + "".join(f"{s:>9}" for s, _ in SOURCES))
        print("-" * (22 + 9 * len(SOURCES)))
        for _, nm, cells in (rows[:args.top] if args.top else rows):
            print(f"{nm:<22}" + "".join("        -" if np.isnan(v) else f"{v:>9.3f}"
                                        for v in cells))

    # hidden states: a 4096-d vector is not a scalar, so score each LAYER with a small probe
    print(f"\n=== hs_answer, per LAYER (ridge probe -> Spearman with min_solving_canvas) ===")
    print(f"{'layer':<22}" + "".join(f"{s:>9}" for s, _ in SOURCES))
    print("-" * (22 + 9 * len(SOURCES)))
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(docs))
    te = perm[: len(docs) // 5]
    tr = np.array([i for i in perm[len(docs) // 5:] if sol[i]])
    tes = np.array([i for i in te if sol[i]])
    for L in range(0, 33, 4):
        cells = []
        for sname, Z in SOURCES:
            c = 512 if sname == "own" else 64
            X = Z[c]["hs_answer"][:, L, :].astype(np.float32)
            sc = StandardScaler().fit(X[tr])
            p = Ridge(alpha=10.0).fit(sc.transform(X[tr]), ymin[tr]).predict(sc.transform(X[tes]))
            cells.append(abs(spearman(p, ymin[tes])))
        print(f"{'hs_answer@L' + str(L):<22}" + "".join(f"{v:>9.3f}" for v in cells))


if __name__ == "__main__":
    main()
