"""Directed returns (real.md 7.21): long conversations whose KV is built before the other app opens,
sit idle while it is open, and come back with a follow-up once it has closed.

WildChat's random turns rarely bring back a conversation whose KV was released, so a run can end
with nothing read back.  These conversations make the return certain and identical across runs:

    prefill   at the start of the pressure window, --return-convs L-Eval documents (long-document QA,
              truncated so the first prompt is at most --return-tokens tokens) are sent with their
              first question.  They are then idle: the least recently used KV, released first.
    return    --return-delay-s after the app's "free" event (app_events.csv), each comes back, one
              after another and before any WildChat turn: the same prompt plus L-Eval's reference
              answer to the first question and the second question.  The first prompt is a prefix of
              the return prompt, so the KV built at prefill is reusable (as with WildChat, the KV
              holds the reference answer, not the generated one).

Both engines send the same token lists.  Uses no MLX.
"""

import glob
import json
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LEVAL = os.environ.get("LEVAL_DIR", os.path.join(HERE, "..", "..", "data", "leval", "LEval"))
TASKS = ["narrative_qa", "legal_contract_qa", "financial_qa", "scientific_qa", "natural_question"]
ROLE_CHAT, ROLE_PREFILL, ROLE_RETURN = "chat", "prefill", "return"
CONV_BASE = 1000                              # conv ids of the directed conversations (WildChat uses 0..)


def _ids(tokenizer, msgs):
    t = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    return list(t["input_ids"] if hasattr(t, "keys") else t)


def leval_returns(tokenizer, n: int, max_tokens: int, seed: int) -> list:
    """n (conv_hash, first_prompt, return_prompt) token lists from L-Eval's long-document QA."""
    pool = []
    for task in TASKS:
        for path in sorted(glob.glob(os.path.join(LEVAL, "*", f"{task}.jsonl"))):
            for i, line in enumerate(open(path)):
                r = json.loads(line)
                if len(r["instructions"]) >= 2 and len(r["input"]) >= 6 * max_tokens:   # long enough to truncate
                    pool.append((f"leval:{task}:{i}", r))
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} L-Eval documents long enough (data in {LEVAL})")
    random.Random(seed).shuffle(pool)
    out = []
    for h, r in pool[:n]:
        doc, q0, a0, q1 = r["input"], r["instructions"][0], r["outputs"][0], r["instructions"][1]
        lo, hi = 0, len(doc)                  # longest document prefix whose first prompt fits max_tokens
        while hi - lo > 200:
            mid = (lo + hi) // 2
            if len(_ids(tokenizer, [{"role": "user", "content": doc[:mid] + "\n\n" + q0}])) <= max_tokens:
                lo = mid
            else:
                hi = mid
        u0 = {"role": "user", "content": doc[:lo] + "\n\n" + q0}
        first = _ids(tokenizer, [u0])
        back = _ids(tokenizer, [u0, {"role": "assistant", "content": a0}, {"role": "user", "content": q1}])
        assert back[:len(first)] == first, "return prompt must extend the first prompt"
        out.append((h, first, back))
    return out


class AppFreeWatch:
    """When the other app freed its memory: the first "free" row of run_real's app_events.csv."""

    def __init__(self, path: str):
        self.path, self.t_free = path, None

    def due(self, delay_s: float) -> bool:
        if self.t_free is None and self.path and os.path.exists(self.path):
            for line in open(self.path).read().splitlines()[1:]:
                parts = line.split(",")
                if len(parts) == 3 and parts[2] == "free":
                    self.t_free = float(parts[0])
                    break
        return self.t_free is not None and time.monotonic() >= self.t_free + delay_s
