"""W4 (midterm): does KV written to the SSD survive an engine restart, and how fast is the first turn after it?

Long L-Eval conversations (the relief experiment's long returns, --tokens each): the first question is
asked, then the follow-up question is timed in three conditions, each in a fresh process as after a
real restart (or a quit and relaunch of the app):

  resident    no restart: first question and follow-up in one process (KV in RAM)
  restored    process 1 asks the first question, writes every column to the SSD (store, FP16) and saves
              the index, then exits; process 2 starts with restore_index and asks the follow-up, which
              reads the columns back (uncached reads, F_NOCACHE) while it prefills
  recomputed  process 2 starts with nothing on the SSD and prefills the whole conversation

Greedy decoding: the follow-up's tokens must be identical in all three.

    python -m benchmarks.pressure.restart_restore [--model ...] [--convs 2] [--tokens 4096]

Writes results/runs/restart/<UTC>_restart/: meta.json, restart.csv (one row per conversation and
condition).  SSD writes are capped by --max-write-gb; the KV store is deleted at the end.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from benchmarks.paths import RUNS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def phase(a):
    """One process: runs a single condition step and prints a JSON line."""
    from engine.engine import MacKVEngine
    from engine.profile import load_profile
    from benchmarks.paths import PROFILES
    from .returns import leval_returns
    prof = load_profile(os.path.join(PROFILES, f"device_profile_{a.model.split('/')[-1]}.json"))
    t0 = time.perf_counter()
    eng = MacKVEngine(a.model, store_dir=a.store, profile=prof, auto_profile=prof is None,
                      restore_index=(a.phase == "restore"))
    load_s = time.perf_counter() - t0
    eng.kv.write_limit_bytes = int(a.max_write_gb * 1e9)
    h, first, back = leval_returns(eng.tokenizer, a.convs, a.tokens, a.seed)[a.conv]
    out = {"phase": a.phase, "conv": h, "load_s": load_s, "first_tokens": len(first), "back_tokens": len(back)}
    if a.phase in ("resident", "build"):
        r1 = eng.generate(h, first, max_tokens=a.gen)
        out["first_ttft_s"] = r1.ttft_s
    if a.phase == "build":
        ctx = eng.kv.contexts[h]
        _, st = eng.core.swapout(ctx, 0.0, include_weights=False)
        eng.kv.pool.wait_idle_all()
        eng.kv.save_index()
        out.update(written_mib=eng.kv.written_bytes / 2**20, stored_cells=st.stored)
    else:
        if a.phase == "restore":
            ctx = eng.kv.contexts.get(h)
            out["restored_columns"] = len(ctx.columns) if ctx else 0
        r2 = eng.generate_from_prompt(h, back, max_tokens=a.gen)
        sw = r2.swapin
        out.update(ttft_s=r2.ttft_s, tokens=r2.tokens, text=r2.text,
                   read_mib=getattr(sw, "read_bytes", 0) / 2**20, recomputed_tokens=getattr(sw, "recomputed_tokens", 0),
                   stall_s=getattr(sw, "stall_s", None))
    print("RESULT " + json.dumps(out, default=float), flush=True)
    eng.close()


def run_phase(a, ph, conv, store):
    cmd = [sys.executable, "-m", "benchmarks.pressure.restart_restore", "--phase", ph, "--conv", str(conv),
           "--store", store, "--model", a.model, "--convs", str(a.convs), "--tokens", str(a.tokens),
           "--seed", str(a.seed), "--gen", str(a.gen), "--max-write-gb", str(a.max_write_gb)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode or not line:
        raise SystemExit(f"phase {ph} failed:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
    return json.loads(line[-1][7:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--convs", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--max-write-gb", type=float, default=2.0)
    ap.add_argument("--phase", choices=["resident", "build", "restore", "recompute"])
    ap.add_argument("--conv", type=int, default=0)
    ap.add_argument("--store")
    a = ap.parse_args()
    if a.phase:
        return phase(a)
    from .run_control import machine_state
    run = os.path.join(RUNS, "restart", time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_restart")
    os.makedirs(run)
    meta = {"experiment": "restart_restore", "settings": vars(a), "start_state": machine_state(), "rows": 0}
    rows = []
    try:
        for c in range(a.convs):
            tmp = tempfile.mkdtemp(prefix="restart_", dir=run)
            res = run_phase(a, "resident", c, os.path.join(tmp, "resident"))
            build = run_phase(a, "build", c, os.path.join(tmp, "kv"))
            rest = run_phase(a, "restore", c, os.path.join(tmp, "kv"))
            reco = run_phase(a, "recompute", c, os.path.join(tmp, "empty"))
            shutil.rmtree(tmp, ignore_errors=True)
            same = res["tokens"] == rest["tokens"] == reco["tokens"]
            for cond, r in (("resident", res), ("restored", rest), ("recomputed", reco)):
                rows.append({"conv": r["conv"], "condition": cond, "context_tokens": r["back_tokens"],
                             "ttft_s": round(r["ttft_s"], 3), "read_mib": round(r.get("read_mib", 0), 1),
                             "recomputed_tokens": r.get("recomputed_tokens", 0),
                             "restored_columns": r.get("restored_columns", ""),
                             "written_mib": round(build["written_mib"], 1) if cond == "restored" else 0,
                             "load_s": round(r["load_s"], 1), "same_tokens_all_three": same})
            print(f"{res['conv']}: resident {res['ttft_s']:.2f} s | restored {rest['ttft_s']:.2f} s "
                  f"({rest.get('restored_columns')} columns, {rest.get('read_mib', 0):.0f} MiB read) | "
                  f"recomputed {reco['ttft_s']:.2f} s | identical tokens: {same}", flush=True)
    finally:
        for d in os.listdir(run):
            if d.startswith("restart_"):
                shutil.rmtree(os.path.join(run, d), ignore_errors=True)
        meta.update(rows=len(rows), end_state=machine_state())
        json.dump(meta, open(os.path.join(run, "meta.json"), "w"), indent=2, default=str)
        if rows:
            with open(os.path.join(run, "restart.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print("wrote", run)


if __name__ == "__main__":
    main()
