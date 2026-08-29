"""LLaDA_SmartCrop: pick the canvas length from ONE forward pass over a full-size masked canvas,
instead of DAEDAL's Stage-1 grow loop.

SmartCrop (Diffusion Language Models Are Natively Length-Aware, arXiv:2603.06123):

    phi_i        = Pr(token_i = EoS)                      # softmax over the vocab, per position
    Pr(L* <= l)  = 1 - prod_{j=1..l} (1 - phi_j)          # "inverse survival" -- EoS by position l
    L_hat        = min{ l : Pr(L* <= l) >= tau }          # default tau = 0.9

Note it thresholds the CUMULATIVE termination probability, not per-token phi: a long run of small
phi still trips it. Positions are counted from the start of the answer region.

Contrast with the two other allocators in this repo:
  Stage-1 (LLaDA_DAEDAL)  grows 64 -> +8 -> ... re-running the model each step (~45 forward passes)
  SmartCrop (here)        starts at the FULL canvas, one forward pass, crops down
  ProbeLen (LLaDA_ProbeLen) reads a precomputed length from a CSV, zero extra forward passes

Because it crops rather than grows, the single forward pass is over `crop_canvas` positions
(default = max_gen_length), which is more expensive per pass than Stage-1's early ones.

model_args:
  tau=0.9              cumulative-EoS threshold; the paper sweeps 0.5 - 0.99
  crop_canvas=None     canvas the EoS logits are read from; defaults to max_gen_length
  min_length=32        floor for L_hat
  alloc_out=<path>     optional CSV to dump (doc_id, prompt_len, alloc_length), one per rank,
                       matching stage1_alloc.rank*.csv so the analysis notebooks can read it

Stage-1 expansion and Stage-2 mask insertion are both forced off, so the canvas SmartCrop picks
is the canvas that is denoised. Run with --batch_size 1 (lengths differ per problem).
"""
import logging
import os
from typing import List

import torch
import torch.nn.functional as F
from tqdm import tqdm

from dllm_eval.api.instance import Instance
from dllm_eval.api.registry import register_model
from models.LLaDA_DAEDAL import LLaDA_DAEDAL, generate

eval_logger = logging.getLogger(__name__)


@register_model("LLaDA_SmartCrop")
class LLaDA_SmartCrop(LLaDA_DAEDAL):
    def __init__(self, tau: float = 0.9, crop_canvas=None, min_length: int = 32,
                 alloc_out: str = None, **kwargs):
        self._tau = float(tau)
        self._crop_canvas = None if crop_canvas in (None, "", "None") else int(crop_canvas)
        self._min_length = int(min_length)
        self._alloc_out = alloc_out
        self._alloc_rows = []
        super().__init__(**kwargs)
        if self.rank == 0:
            eval_logger.info(f"[SmartCrop] tau={self._tau} crop_canvas={self._crop_canvas} "
                             f"min_length={self._min_length}")

    @torch.no_grad()
    def _smartcrop_length(self, context_enc, block_length, max_gen_length):
        """One forward pass over a full masked canvas -> cropped length."""
        canvas = self._crop_canvas or max_gen_length
        device = self.device
        prompt = context_enc.to(device)
        prompt_length = prompt.shape[1]

        x = torch.full((1, prompt_length + canvas), self.mask_id, dtype=torch.long, device=device)
        x[:, :prompt_length] = prompt
        attn = torch.ones_like(x, dtype=torch.long)

        with torch.autocast(device_type=device.type if hasattr(device, "type") else "cuda"):
            logits = self.model(x, attention_mask=attn).logits

        # phi over the ANSWER region only; float32 because cumprod over ~1k terms underflows in fp16
        phi = F.softmax(logits[0, prompt_length:, :].float(), dim=-1)[:, self.eot_token_id]
        cdf = 1.0 - torch.cumprod(1.0 - phi, dim=0)          # Pr(L* <= l)

        hit = (cdf >= self._tau).nonzero()
        L = int(hit[0].item()) + 1 if len(hit) else canvas    # never crosses -> keep full canvas
        L = ((L + block_length - 1) // block_length) * block_length      # round UP to a block
        return max(self._min_length, min(L, max_gen_length)), prompt_length

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []
        bar = tqdm(total=len(requests), disable=(self.rank != 0), desc="SmartCrop generate_until")
        gen_kwargs = requests[0].args[1]
        block_length = int(gen_kwargs.get("block_length", 32))
        max_gen_length = int(gen_kwargs.get("max_gen_length", 2048))

        for req in requests:
            context = req.args[0]
            ctx = self.tokenizer.bos_token + context if self.add_bos_token else context
            context_enc, _ = self.tok_batch_encode([ctx], truncation=self.truncation)

            L, prompt_length = self._smartcrop_length(context_enc, block_length, max_gen_length)
            self._alloc_rows.append((req.doc_id, prompt_length, L))

            out_list = generate(
                model=self.model,
                prompt=context_enc,
                tokenizer=self.tokenizer,
                initial_gen_length=L,
                max_gen_length=max_gen_length,
                block_length=block_length,
                temperature=gen_kwargs.get("temperature", 0.0),
                cfg_scale=gen_kwargs.get("cfg_scale", 0.0),
                high_conf_threshold=gen_kwargs.get("high_conf_threshold", 0.90),
                low_conf_threshold=gen_kwargs.get("low_conf_threshold", 0.10),
                expansion_factor=gen_kwargs.get("expansion_factor", 8),
                mask_id=self.mask_id,
                eos_token_id=self.eot_token_id,
                eos_confidence_threshold=0.0,          # <- no Stage-1 grow loop
                expand_eos_confidence_threshold=0.0,   # <- no Stage-2 mask insertion
                eos_check_tokens=gen_kwargs.get("eos_check_tokens", 32),
            )
            gen_tokens = out_list[0][prompt_length:]
            text = self.tokenizer.decode(gen_tokens, skip_special_tokens=False)

            if not self.escape_until:
                for term in gen_kwargs.get("until", []) or []:
                    if term:
                        text = text.split(term)[0]
            res.append(text)
            bar.update(1)
        bar.close()

        if self._alloc_out:
            path = f"{self._alloc_out}.rank{self.rank}.csv"
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("doc_id,prompt_len,alloc_length\n")
                for d, p, L in self._alloc_rows:
                    fh.write(f"{d},{p},{L}\n")
            eval_logger.info(f"[SmartCrop] wrote {len(self._alloc_rows)} allocations -> {path}")
        if self.rank == 0 and self._alloc_rows:
            ls = [L for _, _, L in self._alloc_rows]
            eval_logger.info(f"[SmartCrop] tau={self._tau}: mean alloc {sum(ls)/len(ls):.1f} tok "
                             f"(min {min(ls)}, max {max(ls)})")
        return res
