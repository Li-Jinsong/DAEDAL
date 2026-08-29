#!/usr/bin/env python
"""Capture step-0 hidden-state features for ANY DAEDAL task, at EVERY canvas in the sweep.

Generalizes exp/capture_daedal_features.py (which is hardcoded to MATH-500) so it can featurize
the `math_train` problems produced by scripts/eval_LLaDA_MathTrain_Baseline.sh. Two things make the
features joinable to that sweep's labels:

  1. The dataset + `process_docs` are read from the task's own YAML, so `doc_id` here is the SAME
     index the harness assigned (lm-eval numbers docs by `enumerate(eval_docs)` BEFORE sharding,
     see dllm_eval/api/task.py:722). Nothing to align by hand.
  2. The prompt is rebuilt exactly as DAEDAL builds it: task prompt fn -> chat template
     (add_generation_prompt) -> append the assistant prefill -> tokenize with
     add_special_tokens=False (models/LLaDA.py:673-684 + tok_encode at :567).

WHY ONE ROW PER (problem, canvas) AND NOT 5 REPEATS OF THE SAME PROBLEM
----------------------------------------------------------------------
A step-0 forward over [prompt][MASK*c] is deterministic: no sampling, no dropout. Running it 5x
returns byte-identical hidden states, so repeats buy nothing (`--repeats N` is kept purely as a
determinism CHECK -- it reports the max deviation and saves the mean).

The axis that DOES vary is the canvas. [prompt][MASK*64] and [prompt][MASK*512] are different
inputs and produce different hidden states, and each one pairs with a label the sweep already
measured (`solved_<c>`). So capturing all canvases turns

    3262 problems  ->  regress the noisy `min_solving_canvas`
into
    3262 x 5 = 16310 rows  ->  classify "does canvas c solve problem p?"  (deterministic 0/1 label)

which is more data, a cleaner target, and it can represent the non-monotonicity in the sweep
(solved at 128, unsolved at 256) that a single min-canvas regression cannot.

Lives in the DAEDAL repo root (next to evaluation_script.py) because it reads DAEDAL's task YAMLs
and prompt functions, but it imports the feature helpers (pooled_hidden / confidence_stats) and the
model backends from the dllm_probe repo. That repo is located via DLLM_PROBE_ROOT, falling back to
the parent of this directory; see _find_probe_root().

    # from the DAEDAL repo root: features for the math_train sweep, all five canvases
    python capture_task_features.py --task math_train --canvases 32,64,128,256,512

    # early layers only, to keep the npz small
    python capture_task_features.py --task math_train --layers 0,1,2,4,8

    # if DAEDAL is not nested inside the dllm_probe repo
    DLLM_PROBE_ROOT=~/DLLMs_Waterloo python capture_task_features.py --task math_train
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent                 # the DAEDAL repo root


def _find_probe_root() -> Path:
    """Locate the dllm_probe repo, whose capture/model helpers this script reuses.

    DAEDAL is normally nested inside that repo, but on a cluster it is often cloned standalone
    (e.g. ~/DAEDAL), so allow an explicit override rather than guessing.
    """
    cands = []
    if env := os.environ.get("DLLM_PROBE_ROOT"):
        cands.append(Path(env).expanduser().resolve())
    cands += [_HERE.parent, _HERE.parent.parent]        # nested one or two levels deep
    for c in cands:
        if (c / "dllm_probe" / "__init__.py").exists():
            return c
    raise SystemExit(
        "cannot find the `dllm_probe` package. Tried:\n  "
        + "\n  ".join(str(c) for c in cands)
        + "\nSet DLLM_PROBE_ROOT=/path/to/the/dllm_probe/repo (the dir containing dllm_probe/)."
    )


sys.path.insert(0, str(_find_probe_root()))
from dllm_probe.config import CONF_NAMES                                        # noqa: E402
from dllm_probe.generate_llada import add_gumbel_noise, get_num_transfer_tokens  # noqa: E402
from dllm_probe.models import default_model_key, get_backend                    # noqa: E402
from dllm_probe.pipeline.capture import confidence_stats, pooled_hidden         # noqa: E402

# Region pools (means over positions) + single-position pools. The positional ones survive the
# averaging that mean-pooling does: at step 0 the answer region is all mask tokens, so
# hs_mask_first / hs_mask_last are literally the first and last mask token's state.
#
# hs_answer_tail is the CANVAS-DEPENDENT pool. hs_answer averages the whole answer region, so
# it encodes "is this problem hard?" -- an answer that does not change when the canvas grows,
# which makes it useless as a grow/stop signal. Stage-1 instead scans BACKWARDS from the canvas
# end over eos_check_tokens (=32) slots (LLaDA_DAEDAL._calculate_eos_confidence), asking "does
# the model want to end here?" -- a question whose answer flips as the canvas changes. This pool
# mirrors that window in hidden-state space: the last TAIL_WINDOW positions of the answer region.
TAIL_WINDOW = 32
POOLS = ("hs_answer", "hs_prompt", "hs_prompt_answer",
         "hs_prompt_last", "hs_mask_first", "hs_mask_last", "hs_answer_std",
         "hs_answer_tail",                                  # last 32 (== TAIL_WINDOW)
         "hs_tail8", "hs_tail16", "hs_tail64",              # the same idea, window swept
         "hs_tail_minus_head",                              # last 32 MINUS first 32 (contrast)
         "hs_at_last_content")                              # state at the predicted answer end

NBINS = 16          # positional bins; every canvas in {32..512} divides by 16

# Per-position PROFILES, binned to NBINS so they are comparable across canvas sizes.
PROFILE_NAMES = ("eos_profile", "entropy_profile", "top1_profile")
# Scalars. The EOS ones are the quantity DAEDAL's Stage-1 actually decides on
# (models/LLaDA_DAEDAL.py:_calculate_eos_confidence) and nothing in conf_stats captures it.
EXTRA_NAMES = (
    "eos_mass",             # mean P(EOS) over the answer region
    "eos_expected_len",     # sum_t (1 - P(EOS_t)) -- direct "how long does this want to be"
    "eos_expected_frac",    # the same, divided by canvas
    "eos_argmax_frac",      # fraction of positions whose argmax IS eos
    "eos_first_p10",        # first position with P(EOS) > 0.1, as a fraction of the canvas
    "eos_first_p50",
    "eos_first_p90",
    "eos_tail_conf",        # mean P(EOS) over the LAST 32 positions (DAEDAL's own window)
    "top1_mean", "top5_mass", "top20_mass",
    "digit_argmax_frac",    # fraction of positions whose argmax decodes to a number
    "entropy_slope",        # entropy trend along the canvas (late minus early half)
    # --- APPENDED (older npz files carry only the 13 above; position is load-bearing) ---
    # Direct length readout. Stage-1 infers where the answer ends via a capped, normalized
    # backward scan; these keep the magnitude that the 32-cap and the /32 throw away.
    "last_content",         # last non-EOS argmax position + 1 == predicted length IN TOKENS
    "tail_run",             # gen_length - last_content == trailing EOS slack
    "frac_content",         # last_content / gen_length; 1.0 means "did not fit"
    # Stage-1's exact statistic (argmax filter, backward scan, /K), window swept.
    "stage1_K8", "stage1_K16", "stage1_K32", "stage1_K64",
    # Same windows WITHOUT the argmax filter -- plain mean P(EOS) over the last K.
    "tail_p_mean_K8", "tail_p_mean_K16", "tail_p_mean_K32", "tail_p_mean_K64",
)

TAIL_KS = (8, 16, 32, 64)


def _stage1_conf(am, p_eos, eos_id, K: int) -> float:
    """DAEDAL's _calculate_eos_confidence, vectorized.

    It scans BACKWARD from the canvas end, keeps the first K positions whose argmax is EOS, and
    divides by K even when fewer than K were found. Scanning backward and keeping the first K is
    the same set as the LAST K such positions in forward order.
    """
    pos = (am == eos_id).nonzero().flatten()
    if len(pos) == 0:
        return 0.0
    return float(p_eos[pos[-K:]].sum()) / K


def _last_content(am, eos_id) -> int:
    """Predicted answer length in tokens: last position whose argmax is NOT EOS, + 1."""
    nz = (am != eos_id).nonzero().flatten()
    return int(nz[-1]) + 1 if len(nz) else 0


def hidden_at(hidden_states, pos: int) -> np.ndarray:
    """(n_layers, D) fp16 -- the hidden state at ONE position, across layers."""
    H = torch.stack(hidden_states, dim=0)[:, 0]        # (layers, seq, D)
    return H[:, pos, :].to(torch.float16).cpu().numpy()


def _bin_mean(v: torch.Tensor, nb: int = NBINS) -> np.ndarray:
    """Mean-pool a per-position vector (or (..., positions)) into nb contiguous bins."""
    n = v.shape[-1]
    idx = (torch.arange(n, device=v.device) * nb // n).clamp_(max=nb - 1)
    out = torch.zeros(*v.shape[:-1], nb, device=v.device, dtype=torch.float32)
    cnt = torch.zeros(nb, device=v.device, dtype=torch.float32)
    out.index_add_(-1, idx, v.float())
    cnt.index_add_(0, idx, torch.ones(n, device=v.device))
    return (out / cnt.clamp(min=1)).cpu().numpy()


def _first_cross(p: torch.Tensor, thr: float) -> float:
    """First position where p > thr, as a fraction of the canvas; 1.0 if it never crosses."""
    hit = (p > thr).nonzero()
    return float(hit[0].item()) / len(p) if len(hit) else 1.0


def answer_region_stats(answer_logits, hidden_states, L, gen_length, eos_id, digit_mask):
    """EOS / positional / distributional structure from ONE forward, all canvas-comparable.

    Everything here comes from tensors the forward already produced -- no extra compute -- and
    none of it survives mean-pooling, which is what every feature variant so far has been built on.
    """
    la = answer_logits.float()                              # (gen, V)
    p = F.softmax(la, dim=-1)
    p_eos = p[:, eos_id]
    ent = -(p * torch.log(p + 1e-12)).sum(-1)
    top20 = torch.topk(p, k=min(20, p.shape[-1]), dim=-1).values
    am = la.argmax(-1)
    last_content = _last_content(am, eos_id)
    tail = p_eos[-min(32, gen_length):]                     # DAEDAL's eos_check_tokens window
    half = gen_length // 2

    prof = {
        "eos_profile": _bin_mean(p_eos),
        "entropy_profile": _bin_mean(ent),
        "top1_profile": _bin_mean(top20[:, 0]),
    }
    extra = np.array([
        float(p_eos.mean()),
        float((1.0 - p_eos).sum()),
        float((1.0 - p_eos).mean()),
        float((am == eos_id).float().mean()),
        _first_cross(p_eos, 0.1), _first_cross(p_eos, 0.5), _first_cross(p_eos, 0.9),
        float(tail.mean()),
        float(top20[:, 0].mean()), float(top20[:, :5].sum(-1).mean()), float(top20.sum(-1).mean()),
        float(digit_mask[am].float().mean()),
        float(ent[half:].mean() - ent[:half].mean()),
        # --- appended, same order as EXTRA_NAMES ---
        float(last_content),
        float(gen_length - last_content),
        float(last_content) / max(gen_length, 1),
        *(_stage1_conf(am, p_eos, eos_id, K) for K in TAIL_KS),
        *(float(p_eos[-min(K, gen_length):].mean()) for K in TAIL_KS),
    ], dtype=np.float32)

    H = torch.stack(hidden_states, dim=0)[:, 0]             # (layers, seq, D)
    ans, pro = H[:, L:L + gen_length, :], H[:, :L, :]
    norm_profile = _bin_mean(ans.float().norm(dim=-1))      # (layers, NBINS)
    cos_pa = F.cosine_similarity(ans.float().mean(1), pro.float().mean(1), dim=-1).cpu().numpy()
    return prof, extra, norm_profile.astype(np.float32), cos_pa.astype(np.float32)


@torch.no_grad()
def denoise_capture(backend, prompt_ids, gen_length, ks, layers, pools,
                    eos_id, digit_mask, block_length=32, temperature=0.0):
    """Run LLaDA denoising and pool features after each of the step counts in `ks`.

    Mirrors dllm_probe/generate_llada.generate with steps=gen_length, block_length=32,
    temperature=0, remasking='low_confidence' -- i.e. EXACTLY the settings the fixed-canvas sweep
    used -- so "after k steps" here is the same state as after k steps there. With steps=gen_length
    the schedule commits one token per step, so k is also the number of tokens committed.

    Costs max(ks)+1 forward passes; every k in `ks` is captured in that one pass.
    Returns {k: {"feats": {pool: array}, "conf": (16,), "n_masked": int}}.
    """
    model, mask_id, device = backend.model, backend.mask_id, backend.device
    L = prompt_ids.shape[1]
    x = torch.full((1, L + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :L] = prompt_ids.to(device)

    steps = gen_length                                  # what the sweep used
    num_blocks = gen_length // block_length
    steps_per_block = steps // num_blocks
    kmax, want = max(ks), set(ks)
    out, done = {}, 0

    for nb in range(num_blocks):
        bs, be = L + nb * block_length, L + (nb + 1) * block_length
        ntt = get_num_transfer_tokens((x[:, bs:be] == mask_id), steps_per_block)
        for i in range(steps_per_block):
            o = model(x, output_hidden_states=True)
            if done in want:
                hs = tuple(o.hidden_states[l] for l in layers)
                masked = (x[0, L:L + gen_length] == mask_id).nonzero().flatten()
                first = L + int(masked[0]) if len(masked) else L
                last = L + int(masked[-1]) if len(masked) else L + gen_length - 1
                # hoisted: the answer-region argmax is needed by both the pools below and
                # answer_region_stats; computing it once avoids a second argmax over (gen, V).
                la = o.logits[0, L:L + gen_length, :].float()
                am = la.argmax(-1)
                lc = _last_content(am, eos_id)
                f = {}
                if "hs_answer" in pools:        f["hs_answer"] = pooled_hidden(hs, L, L + gen_length)
                if "hs_answer_tail" in pools:
                    # last TAIL_WINDOW canvas slots; clamped for canvases smaller than the window
                    f["hs_answer_tail"] = pooled_hidden(
                        hs, max(L, L + gen_length - TAIL_WINDOW), L + gen_length)
                for K in (8, 16, 64):
                    if f"hs_tail{K}" in pools:
                        f[f"hs_tail{K}"] = pooled_hidden(
                            hs, max(L, L + gen_length - K), L + gen_length)
                if "hs_tail_minus_head" in pools:
                    w = min(TAIL_WINDOW, gen_length)
                    f["hs_tail_minus_head"] = (
                        pooled_hidden(hs, L + gen_length - w, L + gen_length)
                        - pooled_hidden(hs, L, L + w))
                if "hs_at_last_content" in pools:
                    # state at the predicted answer boundary; lc==0 (all-EOS) -> canvas start
                    f["hs_at_last_content"] = hidden_at(
                        hs, L + min(max(lc - 1, 0), gen_length - 1))
                if "hs_prompt" in pools:        f["hs_prompt"] = pooled_hidden(hs, 0, L)
                if "hs_prompt_answer" in pools: f["hs_prompt_answer"] = pooled_hidden(hs, 0, L + gen_length)
                if "hs_prompt_last" in pools:   f["hs_prompt_last"] = hidden_at(hs, L - 1)
                if "hs_mask_first" in pools:    f["hs_mask_first"] = hidden_at(hs, first)
                if "hs_mask_last" in pools:     f["hs_mask_last"] = hidden_at(hs, last)
                if "hs_answer_std" in pools:
                    H = torch.stack(hs, dim=0)[:, 0]
                    f["hs_answer_std"] = (H[:, L:L + gen_length, :].float().std(1)
                                          .to(torch.float16).cpu().numpy())
                prof, extra, norm_profile, cos_pa = answer_region_stats(
                    la, hs, L, gen_length, eos_id, digit_mask)
                out[done] = dict(feats=f, n_masked=int(len(masked)),
                                 conf=confidence_stats(la), profiles=prof, extra=extra,
                                 norm_profile=norm_profile, cos_prompt_answer=cos_pa)
            if done == kmax:
                return out

            # ---- commit tokens for this step (byte-faithful to generate_llada.generate) ----
            mask_index = (x == mask_id)
            logits = o.logits
            x0 = torch.argmax(add_gumbel_noise(logits, temperature), dim=-1)
            p = F.softmax(logits.float(), dim=-1)
            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            x0_p[:, be:] = -np.inf                      # never select beyond the current block
            x0 = torch.where(mask_index, x0, x)
            conf_sel = torch.where(mask_index, x0_p, torch.full_like(x0_p, -np.inf))
            n = int(ntt[0, i].item())
            if n > 0:
                _, sel = torch.topk(conf_sel[0], k=n)
                x[0, sel] = x0[0, sel]
            done += 1
    return out


class _IgnoreTagLoader(yaml.SafeLoader):
    """YAML loader that turns `!function utils.process_docs` into the plain string."""


_IgnoreTagLoader.add_multi_constructor(
    "!", lambda loader, suffix, node: loader.construct_scalar(node))


def load_task(daedal_dir: Path, task: str):
    """Read a DAEDAL task YAML -> (docs, prompt_fn). doc order == harness doc_id order."""
    ydir = daedal_dir / "dllm_eval" / "tasks" / task
    ypath = ydir / f"{task}.yaml"
    if not ypath.exists():
        raise SystemExit(f"no task YAML at {ypath}")
    cfg = yaml.load(ypath.read_text(), Loader=_IgnoreTagLoader)

    spec = importlib.util.spec_from_file_location(f"daedal_{task}_utils", ydir / "utils.py")
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    ds = load_dataset(cfg["dataset_path"], split=cfg.get("test_split", "test"))
    if "process_docs" in cfg:                      # e.g. math_train's balanced N_PER_CELL sample
        fn = str(cfg["process_docs"]).split(".")[-1]
        ds = getattr(utils, fn)(ds)
        print(f"[task] applied {fn}() -> {len(ds)} docs")
    prompt_fn = getattr(utils, str(cfg["doc_to_text"]).split(".")[-1])
    return ds, prompt_fn


def daedal_prompt_ids(tokenizer, prompt_fn, doc, assistant_prefix: str):
    """The exact token ids DAEDAL feeds the model for one doc."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_fn(doc)}],
        add_generation_prompt=True, tokenize=False)
    text += assistant_prefix
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0), text


def _level_int(v) -> int:
    if isinstance(v, (int, np.integer)):
        return int(v)
    d = "".join(c for c in str(v) if c.isdigit())
    return int(d) if d else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--daedal-dir", default=str(_HERE),
                    help="DAEDAL repo root holding dllm_eval/tasks/ (default: this script's dir)")
    ap.add_argument("--task", default="math_train", help="task name under dllm_eval/tasks/")
    ap.add_argument("--canvases", default="32,64,128,256,512",
                    help="comma list; one npz per canvas, matching the sweep's gen_length values")
    ap.add_argument("--layers", default="all",
                    help="'all' or comma list of hidden-state indices. 0 = embedding output, "
                         "1 = after the first transformer block")
    ap.add_argument("--pools", default="hs_answer,hs_prompt_answer",
                    help=f"subset of {POOLS} (fewer pools = smaller files)")
    ap.add_argument("--backend", default="llada")
    ap.add_argument("--model", default=None)
    ap.add_argument("--assistant-prefix", default="<reasoning>",
                    help="NO trailing space: dllm_eval/utils.py:139 strips it off the model_args "
                         "string, so the harness really prefills '<reasoning>'")
    ap.add_argument("--out-dir", default=None,
                    help="default: <dllm_probe repo>/data/exp/feat_<task>")
    ap.add_argument("--n", type=int, default=None, help="cap #docs (debug)")
    ap.add_argument("--denoise-steps", default="0",
                    help="comma list of denoising step counts to capture at, e.g. '0,1,4,8'. "
                         "0 = the pre-generation state (what the original capture did). All of them "
                         "come from ONE pass costing max(k)+1 forwards. Each k gets its own npz.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    canvases = [int(c) for c in args.canvases.split(",") if c.strip()]
    pools = [p.strip() for p in args.pools.split(",") if p.strip()]
    if bad := set(pools) - set(POOLS):
        raise SystemExit(f"unknown pool(s) {bad}; choose from {POOLS}")
    ks = sorted({int(k) for k in args.denoise_steps.split(",") if k.strip()})
    if min(ks) < 0:
        raise SystemExit("--denoise-steps must be >= 0")


    def out_path(task, canvas, k):
        """k=0 keeps the original filename so existing npz files stay valid."""
        return out_dir / (f"features_{task}_c{canvas}.npz" if k == 0
                          else f"features_{task}_c{canvas}_k{k}.npz")

    ds, prompt_fn = load_task(Path(args.daedal_dir), args.task)
    if args.n is not None:
        ds = ds.select(range(min(args.n, len(ds))))
    docs = list(ds)

    out_dir = (Path(args.out_dir) if args.out_dir
               else _find_probe_root() / "data" / "exp" / f"feat_{args.task}")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in canvases
            if args.overwrite or not all(out_path(args.task, c, k).exists() for k in ks)]
    if not todo:
        print("all (canvas, step) combinations already captured; use --overwrite to redo")
        return
    print(f"docs={len(docs)}  canvases todo={todo}  denoise steps={ks}  pools={pools}  "
          f"layers={args.layers}")

    model_key = args.model or default_model_key(args.backend)
    backend = get_backend(args.backend, model_key)
    backend.load()
    tok = backend.tokenizer

    # layer selection + a size estimate, so a 13 GB mistake is visible before it happens
    with torch.no_grad():
        probe_ids, first_text = daedal_prompt_ids(tok, prompt_fn, docs[0], args.assistant_prefix)
        n_layers = len(backend.step0_forward(probe_ids, 8).hidden_states)
    layers = (list(range(n_layers)) if args.layers == "all"
              else [int(x) for x in args.layers.split(",") if x.strip()])
    if bad := [l for l in layers if not 0 <= l < n_layers]:
        raise SystemExit(f"layer(s) {bad} out of range 0..{n_layers - 1}")
    D = backend.model.config.hidden_size
    per_file = len(docs) * len(layers) * D * 2 * len(pools)
    print(f"hidden_states={n_layers} (0=embeddings, 1=after block 1)  using {len(layers)} layers  "
          f"D={D}")
    print(f"~{per_file / 2**30:.2f} GiB per npz, "
          f"~{per_file * len(todo) * len(ks) / 2**30:.2f} GiB total "
          f"({len(todo)} canvases x {len(ks)} step counts)")
    print(f"forwards per doc-canvas: {max(ks) + 1}  (was 1 before mid-trajectory capture)")
    print(f"=== first DAEDAL prompt (compare to the harness rank-0 log) ===\n{first_text!r}\n=== end ===")

    # EOS id + a vocab mask of "this token is a number", for the answer-region stats
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    digit_mask = torch.zeros(backend.model.config.vocab_size, dtype=torch.bool,
                             device=backend.device)
    for s, tid in tok.get_vocab().items():
        if tid < len(digit_mask) and s.strip("Ġ▁ ").isdigit():
            digit_mask[tid] = True
    print(f"eos_token_id={eos_id}  numeric tokens in vocab={int(digit_mask.sum())}")

    for c in todo:
        if c % 32:
            print(f"[skip] canvas {c} is not a multiple of block_length=32"); continue
        acc = {k: {p: [] for p in pools} for k in ks}
        conf = {k: [] for k in ks}
        n_masked = {k: [] for k in ks}
        prof = {k: {p: [] for p in PROFILE_NAMES} for k in ks}
        extra = {k: [] for k in ks}
        norm_prof = {k: [] for k in ks}
        cos_pa = {k: [] for k in ks}
        doc_id, level, subject, gt_answer, prompt_len = [], [], [], [], []
        for i, doc in enumerate(tqdm(docs, desc=f"canvas {c}")):
            prompt_ids, _ = daedal_prompt_ids(tok, prompt_fn, doc, args.assistant_prefix)
            got = denoise_capture(backend, prompt_ids, c, ks, layers, pools, eos_id, digit_mask)
            for k in ks:
                for p in pools:
                    acc[k][p].append(got[k]["feats"][p])
                for p in PROFILE_NAMES:
                    prof[k][p].append(got[k]["profiles"][p])
                conf[k].append(got[k]["conf"])
                extra[k].append(got[k]["extra"])
                norm_prof[k].append(got[k]["norm_profile"])
                cos_pa[k].append(got[k]["cos_prompt_answer"])
                n_masked[k].append(got[k]["n_masked"])
            doc_id.append(i)
            level.append(_level_int(doc.get("level", doc.get("level_int", 0))))
            subject.append(str(doc.get("subject", doc.get("type", ""))))
            gt_answer.append(str(doc.get("answer", "")))
            prompt_len.append(prompt_ids.shape[1])

        for k in ks:
            out = out_path(args.task, c, k)
            np.savez(
                out,
                **{p: np.stack(acc[k][p]) for p in pools},
                **{p: np.stack(prof[k][p]) for p in PROFILE_NAMES},
                conf_stats=np.stack(conf[k]),
                conf_names=np.asarray(CONF_NAMES),
                extra_stats=np.stack(extra[k]),
                extra_names=np.asarray(EXTRA_NAMES),
                norm_profile=np.stack(norm_prof[k]),
                cos_prompt_answer=np.stack(cos_pa[k]),
                n_bins=np.int32(NBINS),
                doc_id=np.asarray(doc_id, dtype=np.int32),
                level=np.asarray(level, dtype=np.int32),
                subject=np.asarray(subject),
                gt_answer=np.asarray(gt_answer),
                prompt_len=np.asarray(prompt_len, dtype=np.int32),
                n_masked=np.asarray(n_masked[k], dtype=np.int32),
                layers=np.asarray(layers, dtype=np.int32),
                canvas=np.int32(c),
                denoise_steps=np.int32(k),
                task=args.task,
                model=model_key,
                assistant_prefix=args.assistant_prefix,
            )
            print(f"wrote {out}  N={len(doc_id)}  layers={len(layers)}  D={D}  "
                  f"mean masked left={np.mean(n_masked[k]):.1f}/{c}")

    meta = out_dir / "capture_meta.json"
    meta.write_text(json.dumps({
        "task": args.task, "canvases": canvases, "denoise_steps": ks, "layers": layers,
        "pools": pools, "model": model_key, "assistant_prefix": args.assistant_prefix,
        "n_docs": len(docs), "hidden_states": n_layers, "hidden_size": D,
    }, indent=2))
    print(f"wrote {meta}")


if __name__ == "__main__":
    main()
