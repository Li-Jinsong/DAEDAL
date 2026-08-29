# Canvas allocation from a step-0 probe

Fork of [Li-Jinsong/DAEDAL](https://github.com/Li-Jinsong/DAEDAL) (ICLR 2026), branch
`probe-canvas`. Most of the fork is new files; the six upstream files it touches are listed at
the bottom.

Companion repo: **DLLMs_Waterloo** — the probe itself (3 models x 3 datasets, difficulty and
success prediction). This repo holds only the **output-length / canvas-allocation** experiment.

## Why the two repos do not share labels

They build different prompts and run different decoders:

| | DLLMs_Waterloo | this repo |
|---|---|---|
| prompt | `problem\n\ninstruction` -> chat template | task YAML -> chat template -> `assistant_prefix="<reasoning> "` |
| decoder | fixed-canvas `generate_llada.py` | `LLaDA_DAEDAL` family (expands, contracts, exits early) |

Measured: at canvas 32, on the same 34 problems, at temperature 0, the two decoders produced
**0/34 identical outputs** (100% vs 47% solved). A different prompt gives a different answer,
and a different answer has a different length.

**So no label ever crosses the repo boundary.** An `out_len` measured in DLLMs_Waterloo is not
the target for a run here. That is what `capture_task_features.py` is for: it rebuilds *this*
repo's prompt exactly and reads the dataset from the task's own YAML, so `doc_id` is the
harness's own `doc_id` and nothing has to be aligned by hand.

## Reproducing

Setup is upstream DAEDAL's: create the env from `requirements.txt`, and put the checkpoint at
`./ckpts/LLaDA-8B-Instruct`. `accelerate_config.yaml` is not committed (it is cluster-specific)
-- edit upstream's for your GPU count and ports.

Everything below runs from the repo root. Times are for one H200.

### Step 1 -- label: how long is the answer, really?

Both tasks, at a canvas wide enough that almost nothing truncates. `math_train` fits the probe,
`math500` evaluates it; they are disjoint.

```bash
TASKS=math_train LENGTHS=2048 BASE_OUTPUT_PATH=./results/outlen_labels \
    bash scripts/eval_LLaDA_Baseline.sh
TASKS=math500    LENGTHS=2048 BASE_OUTPUT_PATH=./results/outlen_labels \
    bash scripts/eval_LLaDA_Baseline.sh

for d in math_train_2048 math500_2048; do
  python metrics/math500.py --res_path results/outlen_labels/$d \
                            --model_path ./ckpts/LLaDA-8B-Instruct
done
```

This writes `per_problem_tokens.csv` in each directory. The column that matters is
**`effective_tokens`** = generated tokens minus the trailing EOS padding; `total_raw_tokens` is
just the canvas and is the same for every problem.

The baseline script pins the canvas by setting both stage thresholds to 0, so nothing expands
and the measured length is the model's own, not the allocator's.

**Check the truncation rate before going on.** At canvas 1024 in the companion repo, 55% of MATH
answers were still running when the canvas ended -- those rows are lower bounds, not lengths,
and regressing on them biases every predictor short. At 2048 it should be a few percent:

```bash
python - <<'EOF'
import csv
for d in ("math_train_2048", "math500_2048"):
    v = [float(r["effective_tokens"])
         for r in csv.DictReader(open(f"results/outlen_labels/{d}/per_problem_tokens.csv"))]
    print(d, "n", len(v), "median", sorted(v)[len(v)//2],
          "hit the canvas", f"{sum(x >= 2040 for x in v)/len(v):.1%}")
EOF
```

### Step 2 -- capture step-0 features

One forward pass per problem over `[prompt][MASK x 512]`. **The canvas must be the same for both
tasks** -- `[prompt][MASK x 64]` and `[prompt][MASK x 512]` are different inputs and give
different hidden states, so a probe fitted at one canvas does not transfer to another.

```bash
python capture_task_features.py --task math_train --canvases 512 --pools hs_answer
python capture_task_features.py --task math500   --canvases 512 --pools hs_answer
```

~25 min per task. Writes `results/features_<task>/features_<task>_c512.npz`, keyed by the
harness's own `doc_id`, so nothing has to be aligned by hand.

### Step 3 -- the two baselines

Both write a per-problem allocation CSV, which is what makes them scoreable as *predictors*
rather than only as end-to-end policies.

```bash
MAX_GEN_LENGTH=2048 bash scripts/eval_LLaDa_stage1.sh    # DAEDAL Stage-1, Stage-2 disabled
bash scripts/eval_LLaDA_SmartCrop.sh                     # EOS inverse-survival crop
```

| | cost of the prediction |
|---|---|
| probe | **1** forward pass |
| SmartCrop | **1** forward pass |
| Stage-1 | `ceil((L - 64) / 8)` passes, ~40 for a 384-token answer |

SmartCrop is the head-to-head at matched cost. Stage-1 is the one the probe beats on cost.

### Step 4 -- fit the probe, and score everything (Experiment 1)

```bash
python probe_outlen.py \
    --train-features results/features_math_train/features_math_train_c512.npz \
    --train-labels   results/outlen_labels/math_train_2048/per_problem_tokens.csv \
    --eval-features  results/features_math500/features_math500_c512.npz \
    --eval-labels    results/outlen_labels/math500_2048/per_problem_tokens.csv \
    --compare "smartcrop=results/smartcrop/*/smartcrop_alloc.rank*.csv" \
              "stage1=results/stage1_only-2048/*/stage1_alloc.rank*.csv" \
    --out results/alloc_probe_outlen.csv --scale 1.25
```

**Datasets with no train split** (gsm8k, or MATH if you would rather not use `math_train`) use
`--cv 5` instead of `--train-features/--train-labels`. That fits out-of-fold on the eval task
itself, with the *same* folds as the companion repo -- stratified by `level`, 20% test, 60/20
train/val, seed 0 -- so the length target is estimated under one protocol with the difficulty
and success targets and the paper needs a single methods paragraph.

CV costs no extra GPU: every problem's canvas is predicted by a model that never saw it, so the
concatenated out-of-fold predictions are a legitimate allocation for **one** generation run.

```bash
python probe_outlen.py --cv 5 \
    --eval-features results/features_math500/features_math500_c512.npz \
    --eval-labels   results/outlen_labels/math500_2048/per_problem_tokens.csv \
    --compare "stage1=results/stage1_only-2048/*/stage1_alloc.rank*.csv" \
    --out results/alloc_probe_cv.csv --scale 1.25
```

Report both where you can: `math_train -> math500` is the transfer setting (no target labels
needed, which is how it would actually be deployed), `--cv 5` is the in-domain ceiling. The gap
between them measures domain shift, which is a result rather than a caveat.

**Every baseline must run at the same `max_gen_length` as the label.** Stage-1 capped at 512
cannot allocate above 512, so scoring it against labels that reach 2048 handicaps it and the
comparison is worthless. Use `MAX_GEN_LENGTH=2048` for Stage-1 and the same ceiling for
SmartCrop.

CPU, under a minute. Every predictor is scored on the docs they all share, so the rows are the
same problem set:

```
predictor       rho      MAE      mean  short>50  short>200   long>50
probe         ...
smartcrop     ...
stage1        ...
oracle        1.000      0.0       ...      0.0%       0.0%      0.0%
```

Read `short>200`, not MAE. Under- and over-allocation are not symmetric: short by <50 tokens ->
64.7% solved, short by 200+ -> 14.9%, while over-allocating only wastes tokens.

`--scale` is a safety margin on the prediction, and SmartCrop has the same free knob in its
`tau` (its paper sweeps 0.5-0.99). **Pick both on math_train, and pin them before looking at
math500** -- otherwise you are tuning one side of your own comparison.

**This is the gate.** If the probe cannot match SmartCrop here, Experiment 2 is only worth
running for the cost argument.

### Step 5 -- allocation at matched compute (Experiment 2)

Every arm runs the same decoder and differs only in the initial canvas.

```bash
# the cost-accuracy curve to interpolate against
LENGTHS="128 256 512 1024 2048" BASE_OUTPUT_PATH=./results/uniform \
    bash scripts/eval_LLaDA_Baseline.sh

# the probe
ALLOC_CSV=./results/alloc_probe_outlen.csv BASE_OUTPUT_PATH=./results/probelen \
    bash scripts/eval_LLaDA_ProbeLen.sh

# oracle upper bound: the length actually generated, +25%
python make_alloc_from_actual.py --src results/outlen_labels/math500_2048 \
    --out results/alloc_oracle.csv --scale 1.25 --prefix math
ALLOC_CSV=./results/alloc_oracle.csv BASE_OUTPUT_PATH=./results/oracle \
    bash scripts/eval_LLaDA_ProbeLen.sh

# CONTROL: the same canvases, permuted across problems
python - <<'EOF'
import csv, random
rows = list(csv.DictReader(open("results/alloc_probe_outlen.csv")))
lens = [r["length"] for r in rows]
random.Random(0).shuffle(lens)
with open("results/alloc_probe_shuffled.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["doc_id", "problem_id", "length"])
    for r, L in zip(rows, lens):
        w.writerow([r["doc_id"], r["problem_id"], L])
EOF
ALLOC_CSV=./results/alloc_probe_shuffled.csv BASE_OUTPUT_PATH=./results/shuffled \
    bash scripts/eval_LLaDA_ProbeLen.sh
```

Then grade each with `python metrics/math500.py --res_path <dir> --model_path ./ckpts/LLaDA-8B-Instruct`.

**The shuffle control is not optional.** Same cost, per-problem matching destroyed. An earlier
MLP in this project scored 27.2% matched against 29.8% shuffled -- worse than random assignment
of its own canvases. Without the control, a "win" can be pure cost effect.

**Report two cost columns:** generation passes (with `steps = gen_length`, this is the canvas)
and total = generation + prediction. The probe adds 1 pass, SmartCrop 1, Stage-1 ~40. That gives
two independent ways to win -- better accuracy at equal canvas, or equal accuracy at lower total
cost.

**Never choose the operating point on test.** Match budgets using test *features* only, or
calibrate on math_train. Tuning a knob on test labels manufactured +2.3, +1.8 and +1.6 points in
this project, all of which vanished under honest selection.

## What this fork adds

Seventeen files, and only one of them is new code.

| file | |
|---|---|
| `probe_outlen.py` | **the only new script.** Fits `effective_tokens ~ hs_answer`, writes the allocation CSV, and scores probe / SmartCrop / Stage-1 / oracle in one table via `--compare` |
| `capture_task_features.py` | step-0 hidden states under this repo's prompt, keyed by `doc_id` |
| `make_alloc_from_actual.py` | measured lengths -> the oracle allocation CSV |
| `models/LLaDA_ProbeLen.py` | denoise at a per-problem canvas from a CSV; no expansion |
| `models/LLaDA_SmartCrop.py` | EOS inverse-survival allocator (one forward pass, like the probe) |
| `dllm_eval/tasks/math_train/` | the 3262-problem fit set, disjoint from math500 |
| `EXPERIMENTS.md` | this file |

`canvas_probe.py` is deliberately **not** here: it targets the solve grid, `P(solve @ canvas c)`,
which is a different question from "how long will the answer be".

### Upstream files this fork modifies

| file | | |
|---|---|---|
| `models/LLaDA_DAEDAL.py` | +33 / -0 | `alloc_out`; purely additive. Makes Stage-1's *prediction* readable per problem, so it can be scored as a predictor and not only end-to-end |
| `models/__init__.py` | +3 / -1 | register `LLaDA_ProbeLen`, `LLaDA_SmartCrop` |
| `metrics/math500.py` | +34 / -2 | emit `per_problem_tokens.csv` -- the length label |
| `scripts/eval_LLaDA_Baseline.sh` | +40 / -40 | run the uniform baseline through the **same** decoder as every other arm, instead of vanilla `LLaDA` (see the script header); `TASKS` overridable so it can label `math_train` too |
| `scripts/eval_LLaDa_stage1.sh`, `eval_LLaDA_ProbeLen.sh`, `eval_LLaDA_SmartCrop.sh` | new | the three allocator arms |
| `.gitignore` | | restore upstream's (it had been deleted locally) + `conda_envs/`, `logs/` |

Cluster config (`accelerate_config.yaml`) is left uncommitted on purpose: it is
environment-specific, not part of the method.
