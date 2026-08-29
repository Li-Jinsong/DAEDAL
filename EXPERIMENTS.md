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

## Experiment 1 — can the probe predict answer length?

One forward pass over `[prompt][MASK x c]`, before any token exists, vs. the length the model
goes on to generate.

### 1. Label: uncensored answer length

At canvas 1024 in the companion repo, 55% of MATH answers and 81% of E2H-AMC answers were still
running when the canvas ended -- those rows are not lengths, they are lower bounds, and
regressing on them biases every predictor short. Label at a canvas wide enough that almost
nothing truncates:

```bash
LENGTHS=2048 BASE_OUTPUT_PATH=./results/outlen_labels bash scripts/eval_LLaDA_Baseline.sh
python metrics/math500.py --res_path results/outlen_labels/math500_2048 \
                          --model_path ./ckpts/LLaDA-8B-Instruct
python make_alloc_from_actual.py --src results/outlen_labels/math500_2048 \
                                 --out results/outlen_math500_2048.csv --scale 1.0
```

The baseline script pins the canvas by setting both stage thresholds to 0, so nothing expands.
`metrics/math500.py` writes `per_problem_tokens.csv`; the column that matters is
**`effective_tokens`** (total minus trailing EOS padding) -- `total_raw_tokens` is just the
canvas and is constant. Check the truncation rate at 2048 before going further.

### 2. Features and probe

```bash
python capture_task_features.py --task math_train      # fit set,  3262 problems
python capture_task_features.py --task math500         # eval set,  500 problems
```

Fit `effective_tokens ~ hs_answer` on `math_train`, predict on `math500`, write
`doc_id,problem_id,length` (the schema every allocator here reads).

### 3. Baselines, as predictors

| predictor | forward passes |
|---|---|
| **probe** | **1** |
| DAEDAL Stage-1 (`alloc_out`) | `ceil((L - 64) / 8)`, ~40 for a 384-token answer |
| SmartCrop | 1 |
| `prompt_len`, constant | 0 |

Stage-1's prediction is its `alloc_out`: the canvas it chose, captured before the
`+eos_check_tokens/2` padding and before the clamp to `max_gen_length`.

```bash
MAX_GEN_LENGTH=2048 bash scripts/eval_LLaDa_stage1.sh     # serves Exp 1 AND Exp 2
bash scripts/eval_LLaDA_SmartCrop.sh
```

Score all of them against the Exp-1 label with Spearman rho, MAE, and the asymmetric error split.
Under- and over-allocation are not symmetric: short by <50 tokens -> 64.7% accuracy, short by
200+ -> 14.9%, while over-allocating only wastes compute. Report `under_big`, not MAE.

**This is the gate.** If the probe cannot match Stage-1 here, Exp 2 is only worth running for
the cost argument.

## Experiment 2 — allocation at matched compute

Every arm runs the **same decoder** and differs only in the initial canvas.

| arm | model | how |
|---|---|---|
| uniform ladder | `LLaDA_DAEDAL` | both stage thresholds 0 |
| Stage-1 | `LLaDA_DAEDAL` | `expand_eos_confidence_threshold=0.0` |
| SmartCrop | `LLaDA_SmartCrop` | |
| **probe** | `LLaDA_ProbeLen` | `alloc_csv=` the Exp-1 predictions |
| oracle | `LLaDA_ProbeLen` | `alloc_csv=results/alloc_actual_math500_1024_x1.25.csv` |
| **probe shuffled** | `LLaDA_ProbeLen` | same canvases, permuted across problems |

```bash
LENGTHS="128 256 512 1024 2048" BASE_OUTPUT_PATH=./results/uniform \
    bash scripts/eval_LLaDA_Baseline.sh
ALLOC_CSV=./results/alloc_probe.csv BASE_OUTPUT_PATH=./results/probelen \
    bash scripts/eval_LLaDA_ProbeLen.sh
```

**The shuffle control is not optional.** Same cost, per-problem matching destroyed. An earlier
MLP here scored 27.2% matched against 29.8% shuffled -- worse than random assignment of its own
canvases. Without the control, a "win" can be pure cost effect.

**Count the predictor's own cost.** Report two columns: generation passes (with
`steps = gen_length`, this is the canvas) and total = generation + prediction. The probe adds 1
pass; Stage-1 adds ~40. That gives two independent ways to win -- better accuracy at equal
canvas, or equal accuracy at lower total cost.

**Never choose the operating point on test.** Use a budget match computed from test *features*
only, or calibrate on a val split. Tuning a knob on test labels manufactured +2.3, +1.8 and
+1.6 points in this project, all of which vanished under honest selection.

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
| `scripts/eval_LLaDA_Baseline.sh` | +39 / -40 | run the uniform baseline through the **same** decoder as every other arm, instead of vanilla `LLaDA` -- see the script header |
| `scripts/eval_LLaDa_stage1.sh`, `eval_LLaDA_ProbeLen.sh`, `eval_LLaDA_SmartCrop.sh` | new | the three allocator arms |
| `.gitignore` | | restore upstream's (it had been deleted locally) + `conda_envs/`, `logs/` |

Cluster config (`accelerate_config.yaml`) is left uncommitted on purpose: it is
environment-specific, not part of the method.
