"""math_train task helpers: same prompt as math500, plus a balanced-sampling process_docs.

Builds probe TRAINING data from the MATH *train* split (disjoint from MATH500):
keeps up to N_PER_CELL problems per (subject, level), and adds an `answer` field
(extracted from the boxed solution) so doc_to_target can grade against it.
"""
import re
from collections import defaultdict

N_PER_CELL = 100


def math_train_prompt(doc):
    system_prompt = (
        "You are a math expert. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{}. \n"
        "Respond in the following format:\n"
        "<reasoning>\n"
        "Your reasoning here\n"
        "</reasoning>\n"
        "<answer>\n"
        "\\boxed{...}\n"
        "</answer>"
    )
    return f"{system_prompt}\n\n{doc['problem']}\n\n"


def _level_int(raw):
    d = "".join(c for c in str(raw) if c.isdigit())
    return int(d) if d else 0


def _last_boxed(s):
    """Return the content of the last \\boxed{...} / \\fbox{...} in s (or None)."""
    idx = s.rfind("\\boxed")
    if idx < 0:
        idx = s.rfind("\\fbox")
        if idx < 0:
            return None
    depth, start = 0, None
    for i in range(idx, len(s)):
        if s[i] == "{":
            if start is None:
                start = i
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return s[start + 1:i]
    return None


def _answer_of(doc):
    a = doc.get("answer")
    if a:
        return str(a)
    return _last_boxed(doc.get("solution", "") or "") or ""


def process_docs(dataset):
    """Balanced sample up to N_PER_CELL per (subject, level); attach answer/subject/level_int."""
    per = defaultdict(int)
    keep = []
    for i, doc in enumerate(dataset):
        subj = doc.get("type") or doc.get("subject") or ""
        lvl = _level_int(doc.get("level", 0))
        if per[(subj, lvl)] >= N_PER_CELL:
            continue
        per[(subj, lvl)] += 1
        keep.append(i)
    ds = dataset.select(keep)

    def _augment(doc):
        return {
            "answer": _answer_of(doc),
            "subject": doc.get("type") or doc.get("subject") or "",
            "level_int": _level_int(doc.get("level", 0)),
        }

    ds = ds.map(_augment)
    ds = ds.filter(lambda d: bool(d["answer"]))       # drop rows we can't grade
    return ds
