"""LLaDA_ProbeLen: allocate the canvas length per problem from a CSV of predictions,
instead of DAEDAL's Stage-1 EOS-confidence loop.

The CSV gives, per problem, the length to denoise at (e.g. the probe's predicted min-solving
canvas from canvas_experiment.ipynb, or the oracle's min_solving_canvas). It's keyed by doc_id
(== the 'math-000NN' index, same HuggingFaceH4/MATH-500 order), read straight off each request —
no hidden states, no text matching. We then denoise at exactly that length: no Stage-1 expansion,
no Stage-2 mask insertion (both thresholds forced off).

model_args:
  alloc_csv=<path>        CSV with a problem-id column and a length column
  id_col=<name>          (optional) id column; auto-detected among doc_id/problem_id/id/idx
  len_col=<name>         (optional) length column; auto-detected among length/canvas/alloc/pred/
                         msc/min_solving_canvas/chosen/pred_len
  default_length=256     used (and counted) when a problem isn't in the CSV

Run with --batch_size 1 (lengths differ per problem).
"""
import csv
import logging
import re
from typing import List

from tqdm import tqdm

from dllm_eval.api.instance import Instance
from dllm_eval.api.registry import register_model
from models.LLaDA_DAEDAL import LLaDA_DAEDAL, generate

eval_logger = logging.getLogger(__name__)

_ID_CANDS = ["doc_id", "problem_id", "id", "idx"]
_LEN_CANDS = ["length", "alloc", "alloc_len", "canvas", "pred", "pred_len",
              "msc", "min_solving_canvas", "chosen"]


def _to_idx(v):
    d = re.sub(r"\D", "", str(v))
    return int(d) if d != "" else None


@register_model("LLaDA_ProbeLen")
class LLaDA_ProbeLen(LLaDA_DAEDAL):
    def __init__(self, alloc_csv=None, id_col=None, len_col=None,
                 default_length: int = 256, **kwargs):
        if alloc_csv is None:
            raise ValueError("LLaDA_ProbeLen requires model_args alloc_csv=<path to csv>")
        self._len_map = self._load_csv(alloc_csv, id_col, len_col)
        self._default_length = int(default_length)
        self._hit = 0
        self._miss = 0
        super().__init__(**kwargs)
        if self.rank == 0:
            eval_logger.info(f"[ProbeLen] loaded {len(self._len_map)} allocations from "
                             f"{alloc_csv}; default={self._default_length}")

    @staticmethod
    def _load_csv(path, id_col, len_col):
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            cols = reader.fieldnames or []
            low = {c.lower(): c for c in cols}
            ic = id_col or next((low[c] for c in _ID_CANDS if c in low), None)
            lc = len_col or next((low[c] for c in _LEN_CANDS if c in low), None)
            if ic is None or lc is None:
                raise ValueError(f"could not find id/length columns in {cols}; "
                                 f"pass id_col=... len_col=...")
            m = {}
            for row in reader:
                i = _to_idx(row[ic])
                try:
                    L = int(round(float(row[lc])))
                except (TypeError, ValueError):
                    continue
                if i is not None and L > 0:
                    m[i] = L
            return m

    def _lookup_length(self, doc_id, block_length, max_gen_length):
        L = self._len_map.get(doc_id)
        if L is None:
            self._miss += 1
            L = self._default_length
        else:
            self._hit += 1
        L = ((L + block_length - 1) // block_length) * block_length     # round up to block
        return max(block_length, min(L, max_gen_length))

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []
        alloc_rows = []
        bar = tqdm(total=len(requests), disable=(self.rank != 0), desc="ProbeLen generate_until")
        gen_kwargs = requests[0].args[1]
        block_length = int(gen_kwargs.get("block_length", 32))
        max_gen_length = int(gen_kwargs.get("max_gen_length", 2048))

        for req in requests:
            context = req.args[0]
            L = self._lookup_length(req.doc_id, block_length, max_gen_length)

            ctx = self.tokenizer.bos_token + context if self.add_bos_token else context
            context_enc, _ = self.tok_batch_encode([ctx], truncation=self.truncation)
            prompt_length = context_enc.shape[1]

            batch_alloc = []
            out_list = generate(
                model=self.model,
                prompt=context_enc,
                tokenizer=self.tokenizer,
                alloc_out=batch_alloc,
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
                eos_confidence_threshold=0.0,          # <- no Stage-1 expansion (keep L)
                expand_eos_confidence_threshold=0.0,   # <- no Stage-2 mask insertion
                eos_check_tokens=gen_kwargs.get("eos_check_tokens", 32),
            )
            alloc_rows.append((req.doc_id, prompt_length,
                               batch_alloc[0] if batch_alloc else L))
            gen_tokens = out_list[0][prompt_length:]
            text = self.tokenizer.decode(gen_tokens, skip_special_tokens=False)

            if not self.escape_until:
                for term in gen_kwargs.get("until", []) or []:
                    if term:
                        text = text.split(term)[0]
            res.append(text)
            bar.update(1)
        bar.close()
        if self.rank == 0:
            eval_logger.info(f"[ProbeLen] doc_id lookups: hits={self._hit} misses={self._miss} "
                             f"(misses used default {self._default_length})")
        self._write_alloc_csv(alloc_rows)
        return res
