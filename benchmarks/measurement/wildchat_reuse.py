"""Phase 4 (H3), offline: is conversation prefix reuse skewed, and can write admission
control cut SSD writes of an fs KV tier?
Never imports MLX; nothing is written to a KV store (simulation only).

    uv run python -m benchmarks.measurement.wildchat_reuse DATA [DATA ...] [--max-conversations 20000]

DATA: WildChat-style files, .jsonl (one conversation per line) or .parquet (needs
pyarrow: `uv add pyarrow`). A conversation needs `conversation`: [{role, content}, ...]
and optionally `timestamp` (ISO or epoch seconds); other fields are ignored.

Requests. Turn t of a conversation sends the chat-template rendering (tokenizer of
--tokenizer-repo, local HF cache) of every message up to and including user message t,
with the generation prompt, as vLLM's chat endpoint would. Request time = conversation
timestamp + t x --turn-gap-s (WildChat has no per-turn times: an assumption, recorded).
All requests are replayed in time order.

Blocks. Full --block-tokens blocks only, chained like vLLM prefix caching:
h_i = sha256(h_{i-1} || token ids of block i). Bytes per block = block_tokens x
--kv-bytes-per-token (default 131072, Llama-3.1-8B FP16).

Store. One fs tier with a byte cap and LRU eviction by last store or load (vllm-metal
fs_tier.py). A request hits the longest prefix of its blocks present in the store
(restored); its remaining blocks are recomputed and offered to the admission policy:
  all          write every missing block (the engine today)
  second_hit   write a block only once it has been requested before
  min_len      write only for requests of >= --min-len tokens
  cost_model   write when P(reuse | turn index) x saving > write cost: P from the
               replay so far (written blocks later hit, per turn index, Laplace prior),
               saving = recompute - restore for the request's N and write cost from
               --costmodel (costmodel.json of a Phase 1 run) or the r3-derived defaults
Outputs (results/<timestamp>_h3/): requests.csv (per request), policies.csv (per
policy x cap: bytes written, hit tokens / prompt tokens, requests with a hit, evicted
bytes, written-never-read bytes), skew.json (per-block request counts: top-10 % share,
log-log rank-frequency slope, reuse-interval quantiles), summary.md, figures.
"""

import argparse
import collections
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

POLICIES = ("all", "second_hit", "min_len", "cost_model")
# Defaults from the formal pilot r3 (8B, FP16 KV, N = 256 / 1024): recompute about
# 7.8 ms/token, cold restore about 20 ms + 0.035 ms/token, F_NOCACHE write about
# 0.13 ms/token (reference pass). Replaced by --costmodel when given.
DEFAULT_COST = {"recompute_ms_per_token": 7.8, "restore_ms_fixed": 20.0,
                "restore_ms_per_token": 0.035, "write_ms_per_token": 0.13}


# --- data --------------------------------------------------------------------------

def _ts(v) -> float:
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if hasattr(v, "timestamp"):
        return v.timestamp()
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()


def load_conversations(paths: list[Path], limit: int | None) -> list[dict]:
    out = []
    for p in paths:
        if p.suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError:
                sys.exit("reading .parquet needs pyarrow: `uv add pyarrow`, or convert to .jsonl")
            # batches, so a limit stops reading early (a WildChat shard is ~230 MB)
            pf = pq.ParquetFile(p)
            cols = [c for c in ("conversation", "timestamp") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=500, columns=cols):
                for row in batch.to_pylist():
                    out.append({"conversation": row.get("conversation"),
                                "timestamp": _ts(row.get("timestamp"))})
                    if limit and len(out) >= limit:
                        return out
        else:
            with open(p) as f:
                for line in f:
                    row = json.loads(line)
                    out.append({"conversation": row.get("conversation"),
                                "timestamp": _ts(row.get("timestamp"))})
                    if limit and len(out) >= limit:
                        return out
    return out


def token_ids(rendered) -> list[int]:
    """apply_chat_template(tokenize=True) returns a list in transformers 4 and a
    BatchEncoding (input_ids, attention_mask) in transformers 5."""
    ids = rendered["input_ids"] if hasattr(rendered, "keys") else rendered
    if ids and isinstance(ids[0], list):          # batched form of one conversation
        ids = ids[0]
    return [int(i) for i in ids]


def requests_from(conversations: list[dict], render, turn_gap_s: float) -> list[dict]:
    """render(messages) -> token ids. One request per user turn, sorted by time."""
    reqs = []
    for ci, conv in enumerate(conversations):
        msgs = [{"role": m["role"], "content": m["content"]} for m in conv["conversation"] or []
                if m.get("role") in ("user", "assistant", "system") and m.get("content") is not None]
        turn = 0
        for k, m in enumerate(msgs):
            if m["role"] != "user":
                continue
            reqs.append({"conv": ci, "turn": turn, "t": conv["timestamp"] + turn * turn_gap_s,
                         "tokens": render(msgs[:k + 1])})
            turn += 1
    reqs.sort(key=lambda r: (r["t"], r["conv"], r["turn"]))
    return reqs


# --- blocks and store ----------------------------------------------------------------

def chain_hashes(tokens: list[int], block_tokens: int) -> list[bytes]:
    hs, prev = [], b""
    for i in range(len(tokens) // block_tokens):
        blk = tokens[i * block_tokens:(i + 1) * block_tokens]
        prev = hashlib.sha256(prev + b"".join(t.to_bytes(4, "little") for t in blk)).digest()
        hs.append(prev)
    return hs


class Store:
    """Byte-capped LRU set of block hashes (cap 0: unbounded)."""

    def __init__(self, cap_bytes: int, block_bytes: int):
        self.cap, self.block = cap_bytes, block_bytes
        self.lru: collections.OrderedDict[bytes, None] = collections.OrderedDict()
        self.written = self.evicted = 0
        self.read_since_write: dict[bytes, bool] = {}
        self.never_read_bytes = 0

    def __contains__(self, h):
        return h in self.lru

    def touch(self, h):
        self.lru.move_to_end(h)
        self.read_since_write[h] = True

    def put(self, h):
        if h in self.lru:
            self.lru.move_to_end(h)
            return
        self.lru[h] = None
        self.read_since_write[h] = False
        self.written += self.block
        while self.cap and len(self.lru) * self.block > self.cap:
            old, _ = self.lru.popitem(last=False)
            self.evicted += self.block
            if not self.read_since_write.pop(old):
                self.never_read_bytes += self.block

    def finish(self):
        self.never_read_bytes += sum(self.block for v in self.read_since_write.values() if not v)


def restore_saving_ms(n: int, cost: dict) -> float:
    rec = cost["recompute_ms_per_token"] * n
    res = cost["restore_ms_fixed"] + cost["restore_ms_per_token"] * n
    return rec - res


def simulate(reqs: list[dict], policy: str, cap_bytes: int, block_tokens: int,
             block_bytes: int, min_len: int, cost: dict) -> dict:
    """Replay requests (each with 'hashes', 'turn', 'tokens') through one store."""
    store = Store(cap_bytes, block_bytes)
    seen = collections.Counter()
    written_turn = collections.Counter()      # cost_model: blocks written per turn index
    reused_turn = collections.Counter()       # ... and later hit
    block_turn: dict[bytes, int] = {}
    hit_tokens = prompt_tokens = hit_requests = 0
    for r in reqs:
        hs = r["hashes"]
        prompt_tokens += len(r["tokens"])
        k = 0
        while k < len(hs) and hs[k] in store:
            store.touch(hs[k])
            if hs[k] in block_turn:
                reused_turn[block_turn.pop(hs[k])] += 1
            k += 1
        hit_tokens += k * block_tokens
        hit_requests += k > 0
        missing = hs[k:]
        if policy == "all":
            admit = missing
        elif policy == "second_hit":
            admit = [h for h in missing if seen[h] >= 1]
        elif policy == "min_len":
            admit = missing if len(r["tokens"]) >= min_len else []
        else:
            t = r["turn"]
            p = (reused_turn[t] + 1) / (written_turn[t] + 2)
            n = len(r["tokens"])
            write_cost = cost["write_ms_per_token"] * len(missing) * block_tokens
            admit = missing if p * restore_saving_ms(n, cost) > write_cost else []
        for h in admit:
            store.put(h)
            written_turn[r["turn"]] += 1
            block_turn[h] = r["turn"]
        for h in hs:
            seen[h] += 1
    store.finish()
    return {"policy": policy, "cap_gb": cap_bytes / 1e9, "bytes_written": store.written,
            "hit_tokens": hit_tokens, "prompt_tokens": prompt_tokens,
            "hit_token_frac": hit_tokens / prompt_tokens if prompt_tokens else None,
            "requests": len(reqs), "requests_with_hit": hit_requests,
            "evicted_bytes": store.evicted, "written_never_read_bytes": store.never_read_bytes}


def skew(reqs: list[dict]) -> dict:
    counts, last, intervals = collections.Counter(), {}, []
    for r in reqs:
        for h in r["hashes"]:
            if h in last:
                intervals.append(r["t"] - last[h])
            last[h] = r["t"]
            counts[h] += 1
    freq = sorted(counts.values(), reverse=True)
    if not freq:
        return {"blocks": 0}
    top = freq[: max(1, len(freq) // 10)]
    reuse = [c - 1 for c in freq]
    ranks = [(math.log(i + 1), math.log(c)) for i, c in enumerate(freq) if c > 0]
    mx_ = sum(x for x, _ in ranks) / len(ranks)
    my_ = sum(y for _, y in ranks) / len(ranks)
    sxx = sum((x - mx_) ** 2 for x, _ in ranks)
    slope = sum((x - mx_) * (y - my_) for x, y in ranks) / sxx if sxx else None
    intervals.sort()
    q = lambda p: intervals[min(len(intervals) - 1, int(p * len(intervals)))] if intervals else None
    return {"blocks": len(freq), "requests_of_blocks": sum(freq),
            "top10pct_share_of_reuse": (sum(c - 1 for c in top) / sum(reuse)) if sum(reuse) else None,
            "blocks_never_reused_frac": sum(1 for c in freq if c == 1) / len(freq),
            "rank_frequency_loglog_slope": slope,
            "reuse_interval_s": {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "count": len(intervals)}}


# --- driver ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", type=Path)
    ap.add_argument("--max-conversations", type=int, default=20000)
    ap.add_argument("--tokenizer-repo", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--block-tokens", type=int, default=16)
    ap.add_argument("--kv-bytes-per-token", type=int, default=131072)
    ap.add_argument("--caps-gb", type=float, nargs="+", default=[5, 20, 50])
    ap.add_argument("--min-len", type=int, default=1024)
    ap.add_argument("--turn-gap-s", type=float, default=60.0)
    ap.add_argument("--costmodel", type=Path, help="costmodel.json of a Phase 1 run")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer_repo)
    render = lambda msgs: token_ids(tok.apply_chat_template(msgs, add_generation_prompt=True,
                                                            tokenize=True))
    convs = load_conversations(args.data, args.max_conversations)
    reqs = requests_from(convs, render, args.turn_gap_s)
    for r in reqs:
        r["hashes"] = chain_hashes(r["tokens"], args.block_tokens)
    cost = dict(DEFAULT_COST)
    if args.costmodel:
        cost.update(costmodel_params(json.loads(args.costmodel.read_text())))
    block_bytes = args.block_tokens * args.kv_bytes_per_token

    from benchmarks.measurement.harness.preflight import REPO_ROOT
    out = args.out or REPO_ROOT / "results" / "measurement" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_h3"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    with open(out / "requests.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conv", "turn", "t", "tokens", "blocks"])
        for r in reqs:
            w.writerow([r["conv"], r["turn"], r["t"], len(r["tokens"]), len(r["hashes"])])
    results = [simulate(reqs, p, int(c * 1e9), args.block_tokens, block_bytes, args.min_len, cost)
               for c in args.caps_gb for p in POLICIES]
    with open(out / "policies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    sk = skew(reqs)
    (out / "skew.json").write_text(json.dumps(sk, indent=2))
    (out / "meta.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                               "conversations": len(convs), "requests": len(reqs),
                                               "cost": cost, "turn_time_assumption":
                                               f"conversation timestamp + turn x {args.turn_gap_s} s"},
                                              indent=2))
    plot(results, out / "figures" / "H3_policies.png")
    L = ["# H3 — prefix reuse and write admission (offline replay)", "",
         f"{len(convs)} conversations, {len(reqs)} requests; block {args.block_tokens} tokens = "
         f"{block_bytes / 2**20:.1f} MiB. Request times assume {args.turn_gap_s} s between turns.", "",
         "## Skew", "", "```", json.dumps(sk, indent=1), "```", "", "## Policies", "",
         "| cap GB | policy | written GB | hit-token frac | requests with hit | never-read GB |",
         "|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['cap_gb']:g} | {r['policy']} | {r['bytes_written'] / 1e9:.2f} | "
                 f"{r['hit_token_frac']:.3f} | {r['requests_with_hit']} | "
                 f"{r['written_never_read_bytes'] / 1e9:.2f} |")
    L += ["", "![policies](figures/H3_policies.png)", ""]
    (out / "summary.md").write_text("\n".join(L))
    print(f"wrote {out}")


def costmodel_params(cm: dict) -> dict:
    """recompute b (ms/token) and cold restore d, e from a costmodel.json; write cost from
    kv_write_ms_reference_pass. Missing pieces keep the defaults."""
    out = {}
    try:
        out["recompute_ms_per_token"] = cm["models"]["recompute"]["e2e_first_token_ms"]["coef"][1]
        d, e = cm["models"]["cold"]["e2e_first_token_ms"]["coef"][:2]
        out.update(restore_ms_fixed=d, restore_ms_per_token=e)
    except (KeyError, TypeError, IndexError):
        pass
    w = {int(n): v for n, v in cm.get("kv_write_ms_reference_pass", {}).items() if v}
    if w:
        out["write_ms_per_token"] = sum(v / n for n, v in w.items()) / len(w)
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from benchmarks.measurement.report import MARKERS, SERIES
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, p in enumerate(POLICIES):
        rs = [r for r in results if r["policy"] == p]
        ax.plot([r["bytes_written"] / 1e9 for r in rs], [r["hit_token_frac"] for r in rs],
                marker=MARKERS[k], color=SERIES[k], label=p)
        for r in rs:
            ax.annotate(f"{r['cap_gb']:g} GB", (r["bytes_written"] / 1e9, r["hit_token_frac"]),
                        textcoords="offset points", xytext=(4, 3), fontsize=7)
    ax.set_xlabel("SSD bytes written (GB)")
    ax.set_ylabel("prompt tokens restored (fraction)")
    ax.set_title("H3. Write admission: SSD writes vs restore hits (labels: disk cap)", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
