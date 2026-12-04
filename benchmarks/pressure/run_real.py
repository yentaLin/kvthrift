"""One real-workload run of experiment 1a: our MLX engine serving WildChat is the
memory pressure, instead of the synthetic hog.

    setup      the engine loads the model and the conversations (not timed, not labelled)
    0-20 s     baseline: victim + sampler, engine idle with its weights loaded
    20 s-      pressure: the engine replays WildChat (llm_load.py) for --window-s
    then 20 s  recovery: the engine process exits and hands its memory back

Run from the repository root:

    python -m benchmarks.pressure.run_real --rep 1
    python -m benchmarks.pressure.run_real --policy deficit --victim idle-return --seed 1 \
        --out-root results/runs/pressure/policy                      the paired test

--policy deficit applies the MiB-deficit rule before every engine turn (llm_load.DeficitRule);
--policy none only logs what it would have asked for.  --policy watermark / ttx use the batch rule
(batch_rule.py): release whole batches at the line, and with ttx also one batch early when TTX <= L;
every check goes to checks.csv.  --think-s adds a wait after each turn, with idle checks every --check-s.
--app step|ramp starts the "other app" (app_load.py) --app-start-s into the pressure window: it takes
--app-mib of incompressible memory at once or at --app-rate-mibps and holds it to the end of the
window (app.csv: its own touch latency).  A plateau is a ramp with a smaller --app-mib.
--victim idle-return holds a small region
that is touched all the time plus a --cold-mib region revisited every 10 s (victim.py).

Output: results/runs/pressure/real/<UTC time>_1a_real_llm_<model>_s<seed>_r<rep>/ with the same
files as a control run (meta.json, signals.csv, victim.csv, touches.csv, pressure.csv,
phases.csv), so dataset.load_run, freeze and confirm read it unchanged (shape "llm"), plus
llm.csv (one row per engine turn) and llm_stderr.log.

Safety is the control runs': the window stops when the level reaches critical, when more than
--max-swapout-mib has been swapped out since the sampler's first row (--swap-stop-from start) or since
the other app opened (--swap-stop-from app), or when the sampler has
been silent for 2 s; the engine is then sent SIGTERM (SIGKILL after 5 s), and labels stop there.
Runs that start with more than --valid-swap-gib (or less than --min-swap-gib) of swap in use are kept
but marked valid: false.  The warm-start condition (scripts/configs/relief_warm.env) uses 1.0-2.5 GiB.
This run takes longer than 2 minutes: you launch it.
"""

import argparse
import csv
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time

from . import agent_trace
from engine import osmem

from .run_control import MiB, SamplerTail, git, machine_state, on_ac, stop_child, wait_ready

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import ROOT, RUNS


VLLM_BIN = os.path.join(ROOT, "..", "vllm-metal", ".venv-vllm-metal", "bin", "vllm")


def tree_footprint(pid: int) -> int:
    """phys_footprint of a process and all its descendants (vllm serve runs its engine in a child)."""
    total, todo, seen = 0, [pid], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        total += osmem.proc_rusage(p).get("phys_footprint", 0)
        out = subprocess.run(["pgrep", "-P", str(p)], capture_output=True, text=True).stdout.split()
        todo += [int(x) for x in out]
    return total


def group_pids(pgid: int) -> list:
    out = subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]


def kill_server(server, timeout_s: float = 10.0) -> list:
    """SIGTERM the server's whole process group (it was started in its own session, so its group id
    is its pid), SIGKILL whatever is left after timeout_s, also after the parent itself has exited:
    vllm's EngineCore is a child that can outlive the API server.  Returns pids still alive after."""
    if server is None:
        return []
    pgid = server.pid
    for sig, wait in ((signal.SIGTERM, timeout_s), (signal.SIGKILL, 5.0)):
        if not group_pids(pgid) and server.poll() is not None:
            return []
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait and group_pids(pgid):
            time.sleep(0.2)
    for pid in group_pids(pgid):              # last resort, one by one
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        server.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass
    return group_pids(pgid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mlx-community/Llama-3.1-8B-Instruct-4bit")
    ap.add_argument("--seed", type=int, default=1, help="which WildChat conversations, and their order")
    ap.add_argument("--active", type=int, default=4)
    ap.add_argument("--max-conv-tokens", type=int, default=8192)
    ap.add_argument("--victim-mib", type=int, default=None,
                    help="region touched all the time (default 1024 for --victim active, 64 for idle-return)")
    ap.add_argument("--victim-data", choices=["mixed", "random"], default="mixed")
    ap.add_argument("--victim", choices=["active", "idle-return"], default="active")
    ap.add_argument("--cold-mib", type=int, default=1024, help="idle region of the idle-return victim")
    ap.add_argument("--cold-every-s", type=float, default=10.0, help="how often the idle-return victim comes back")
    ap.add_argument("--app", choices=["none", "step", "ramp"], default="none", help="the other app (app_load.py)")
    ap.add_argument("--app-mib", type=int, default=2048)
    ap.add_argument("--app-rate-mibps", type=float, default=50.0)
    ap.add_argument("--app-start-s", type=float, default=180.0, help="seconds into the pressure window")
    ap.add_argument("--app-episodes", type=int, default=1, help="open/close cycles of the other app")
    ap.add_argument("--app-hold-s", type=float, default=20.0)
    ap.add_argument("--app-off-s", type=float, default=30.0)
    ap.add_argument("--app-close", action="store_true",
                    help="the other app closes after --app-hold-s and stays closed: pressure relief")
    ap.add_argument("--return-convs", type=int, default=0,
                    help="directed returns (returns.py): L-Eval conversations built at the start, "
                         "left idle, sent a follow-up --return-delay-s after the app closed (needs --app-close)")
    ap.add_argument("--return-tokens", type=int, default=4096)
    ap.add_argument("--return-delay-s", type=float, default=5.0)
    ap.add_argument("--return-build-s", type=float, default=0.0,
                    help="seconds into the pressure window when the long conversations are built")
    agent_trace.add_args(ap)
    ap.add_argument("--policy", choices=["none", "deficit", "watermark", "ttx", "dynamic", "mzcache"], default="none")
    ap.add_argument("--engine", choices=["engine", "vllm"], default="engine",
                    help="vllm: a `vllm serve` (vllm-metal) server replays the same WildChat turns (vllm_load.py); "
                         "the run is labelled policy vllm-metal")
    ap.add_argument("--vllm-bin", default=VLLM_BIN)
    ap.add_argument("--vllm-kv-tokens", type=int, default=16384,
                    help="vllm-metal's fixed paged KV pool in tokens (--num-gpu-blocks-override, 16 tokens per block; "
                         "vllm-metal ignores --kv-cache-memory-bytes and otherwise sizes the pool from "
                         "--gpu-memory-utilization 0.92); 16384 tokens = 2 GiB on Llama-3.1-8B. 0: vllm-metal's default")
    ap.add_argument("--vllm-port", type=int, default=8000)
    ap.add_argument("--vllm-max-model-len", type=int, default=8448)
    ap.add_argument("--server-cmd", default=None, help="exact `vllm serve ...` line (overrides the three options above)")
    ap.add_argument("--return-history", action="store_true", help="return model uses each conversation's reuse count")
    ap.add_argument("--fixed-kv-mib", type=float, default=None, help="fixed KV budget instead of the watermark (RQ1)")
    ap.add_argument("--avail-signal", choices=["free_inactive", "conservative"], default="free_inactive",
                    help="watermark's available memory (llm_load.py)")
    ap.add_argument("--write-budget-gb", type=float, default=None,
                    help="release policy's SSD write budget for every watermark arm (llm_load.py); hard cap stays --max-write-gb")
    ap.add_argument("--compression", choices=["none", "q8"], default="none",
                    help="q8: 8-bit compression in RAM before the SSD, in mzCache's order (llm_load.py)")
    ap.add_argument("--release-to-volatile", action="store_true",
                    help="batch policies: releases make KV purgeable instead of freeing it (llm_load.BatchController)")
    ap.add_argument("--mz-step-warn", type=float, default=0.15)
    ap.add_argument("--mz-step-critical", type=float, default=0.25)
    ap.add_argument("--protect-s", type=float, default=0.0)
    ap.add_argument("--r-slopes", type=int, default=3)
    ap.add_argument("--tiers", action="store_true")
    ap.add_argument("--victim-order", choices=["lru", "value"], default="lru")
    ap.add_argument("--admission", choices=["always", "value", "never"], default="always")
    ap.add_argument("--allow-weights", action="store_true")
    ap.add_argument("--resume-wait-s", type=float, default=30.0)
    ap.add_argument("--batch-mib", type=float, default=192.0)
    ap.add_argument("--reclaim-mibps", type=float, default=600.0)
    ap.add_argument("--r-floor-mibps", type=float, default=50.0)
    ap.add_argument("--clear-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="engine clears MLX's buffer cache after every turn")
    ap.add_argument("--think", choices=["none", "fixed", "wildchat"], default="none")
    ap.add_argument("--think-draw", choices=["per-turn", "sequence"], default="per-turn",
                    help="per-turn: each (conversation, turn) has a fixed think time in every run (llm_load.make_think)")
    ap.add_argument("--think-s", type=float, default=0.0)
    ap.add_argument("--think-scale", type=float, default=0.1)
    ap.add_argument("--think-min-s", type=float, default=2.0)
    ap.add_argument("--think-max-s", type=float, default=60.0)
    ap.add_argument("--check-s", type=float, default=1.0)
    ap.add_argument("--reserve-mib", type=float, default=1024.0)
    ap.add_argument("--transient-mib", type=float, default=512.0)
    ap.add_argument("--transient-per-token-mib", type=float, default=0.0)
    ap.add_argument("--floor-frac", type=float, default=0.10)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--baseline-s", type=float, default=20.0)
    ap.add_argument("--window-s", type=float, default=480.0)
    ap.add_argument("--recovery-s", type=float, default=20.0)
    ap.add_argument("--max-swapout-mib", type=float, default=1024.0)
    ap.add_argument("--swap-stop-from", choices=["start", "app"], default="start",
                    help="count --max-swapout-mib from the start of the window, or from when the other app opens "
                         "(so swap from the workload's own start-up, e.g. building the long conversations, does not "
                         "decide whether a policy survives the app)")
    ap.add_argument("--max-write-gb", type=float, default=5.0)
    ap.add_argument("--valid-swap-gib", type=float, default=1.0)
    ap.add_argument("--min-swap-gib", type=float, default=0.0, help="warm start: at least this much swap in use")
    ap.add_argument("--load-timeout-s", type=float, default=300.0)
    ap.add_argument("--out-root", default=os.path.join(RUNS, "pressure", "real"))
    ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()
    if a.victim_mib is None:
        a.victim_mib = 64 if a.victim == "idle-return" else 1024
    if a.victim == "active":
        a.cold_mib = 0
    if a.engine == "vllm":
        a.policy = "vllm-metal"
        if a.load_timeout_s < 600:
            a.load_timeout_s = 600.0                      # vllm serve loads and profiles before /health answers
    if a.workload == "swe-agent":
        a.active = a.agents                               # every agent runs from the start; the run ends when all are done
        a.return_convs = 0
    if a.return_convs and not a.app_close:
        ap.error("--return-convs needs --app-close (the returns are sent after the app closed)")
    if not a.allow_battery and not on_ac():
        raise SystemExit("not on AC power (use --allow-battery for a smoke test)")

    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    tag = a.model.split("/")[-1].replace("-Instruct-4bit", "")
    vtag = f"v{a.victim_mib}{a.victim_data}" + (f"_cold{a.cold_mib}" if a.cold_mib else "")
    if a.app != "none":
        vtag += f"_app{a.app}{a.app_mib}" + (f"at{a.app_rate_mibps:g}" if a.app == "ramp" else "")
        vtag += f"x{a.app_episodes}" if a.app_episodes > 1 else ""
        vtag += f"close{a.app_hold_s:g}" if a.app_close else ""
        vtag += f"_ret{a.return_convs}x{a.return_tokens}" if a.return_convs else ""
        vtag += f"b{a.return_build_s:g}" if a.return_convs and a.return_build_s else ""
    if a.workload == "swe-agent":
        vtag += f"_agents{a.agents}"
    elif a.think != "none":
        vtag += f"_think{a.think}"
    ptag = a.policy + ("_volatile" if a.release_to_volatile else "") + ("_q8" if a.compression == "q8" else "") \
        + (f"_wb{a.write_budget_gb:g}" if a.write_budget_gb else "") \
        + ("_hist" if a.return_history else "") + ("_cons" if a.avail_signal == "conservative" else "") + (f"_fixed{a.fixed_kv_mib:g}" if a.fixed_kv_mib else "")
    name = f"{ts}_1a_real_llm_{tag}_{ptag}_s{a.seed}_{vtag}_r{a.rep}"
    run = os.path.join(a.out_root, name)
    os.makedirs(run)
    start_state = machine_state()
    ok = a.min_swap_gib * 1024 <= start_state["swap_used_mib"] <= a.valid_swap_gib * 1024
    settings = {**vars(a), "shape": "llm", "method": "wildchat", "target_frac": None}
    meta = {"name": name, "experiment": "1a_real", "settings": settings,
            "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
            "boot": subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True).stdout.strip(),
            "machine": {"total_mib": osmem.total_memory() / MiB, "page_size": osmem.PAGE},
            "start_state": start_state, "valid": ok,
            "invalid_reasons": [] if ok else [f"swap in use at start {start_state['swap_used_mib']:.0f} MiB outside "
                                              f"{a.min_swap_gib}-{a.valid_swap_gib} GiB"],
            "dataset": "allenai/WildChat (public), non-toxic conversations with >= 3 turns and >= 8000 characters"}
    print(f"run: {run}")
    if not ok:
        print("warning:", meta["invalid_reasons"][0], "- the run is kept but marked valid: false")

    # models are already in the local Hugging Face cache: never ask the Hub (with no network, vllm serve
    # otherwise retries its file listing for minutes before it loads anything)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    py = sys.executable
    victim = sampler = engine = app = server = None
    # SIGTERM (e.g. a closed terminal) must still reach the finally below, which stops the server
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    phases, rows = [], []

    def phase(label):
        phases.append({"t_mono": time.monotonic(), "phase": label})
        print(f"  {label}", flush=True)

    store = os.path.join(run, "kv_store")
    try:
        if a.engine == "vllm":
            import socket
            with socket.socket() as sock:         # a server left from an earlier run would answer instead
                if sock.connect_ex(("127.0.0.1", a.vllm_port)) == 0:
                    raise SystemExit(f"port {a.vllm_port} is in use (a vllm server still running?): "
                                     f"stop it first (pgrep -fl 'vllm serve')")
            cmd = a.server_cmd or (f"{a.vllm_bin} serve {a.model} --port {a.vllm_port} "
                                   f"--max-model-len {a.vllm_max_model_len} "
                                   + (f"--num-gpu-blocks-override {-(-a.vllm_kv_tokens // 16)}" if a.vllm_kv_tokens else ""))
            meta.update(server_cmd=cmd, vllm_metal_sha=subprocess.run(
                ["git", "-C", os.path.join(ROOT, "..", "vllm-metal"), "rev-parse", "HEAD"],
                capture_output=True, text=True).stdout.strip())
            server = subprocess.Popen(shlex.split(cmd), cwd=run, start_new_session=True, env=env,   # own process group
                                      stdout=open(os.path.join(run, "vllm_server.log"), "w"), stderr=subprocess.STDOUT)
            engine = subprocess.Popen([py, "-m", "benchmarks.pressure.vllm_load", "--url", f"http://127.0.0.1:{a.vllm_port}",
                                       "--server-pid", str(server.pid), "--model", a.model, "--seed", str(a.seed),
                                       "--active", str(a.active), "--max-conv-tokens", str(a.max_conv_tokens),
                                       "--think", a.think, "--think-s", str(a.think_s), "--think-scale", str(a.think_scale),
                                       "--think-min-s", str(a.think_min_s), "--think-max-s", str(a.think_max_s),
                                       "--think-draw", a.think_draw,
                                       "--load-timeout-s", str(a.load_timeout_s), "--out", os.path.join(run, "llm.csv")]
                                      + ["--return-convs", str(a.return_convs), "--return-tokens", str(a.return_tokens),
                                    "--return-delay-s", str(a.return_delay_s), "--return-build-s", str(a.return_build_s), "--app-events", os.path.join(run, "app_events.csv")]
                                  + ["--workload", a.workload, "--agents", str(a.agents), "--agent-min-steps", str(a.agent_min_steps),
                                    "--agent-max-steps", str(a.agent_max_steps), "--agent-max-tokens", str(a.agent_max_tokens),
                                    "--tool-delay-scale", str(a.tool_delay_scale), "--gen-cap", str(a.gen_cap),
                                    "--return-model-seeds", *map(str, a.return_model_seeds)],
                                      cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=open(os.path.join(run, "llm_stderr.log"), "w"), text=True)
        else:
          engine = subprocess.Popen([py, "-m", "benchmarks.pressure.llm_load", "--model", a.model, "--seed", str(a.seed),
                                   "--active", str(a.active), "--max-conv-tokens", str(a.max_conv_tokens),
                                   "--max-write-gb", str(a.max_write_gb), "--store-dir", store,
                                   "--policy", a.policy, "--signals", os.path.join(run, "signals.csv"),
                                   "--reserve-mib", str(a.reserve_mib), "--transient-mib", str(a.transient_mib),
                                   "--floor-frac", str(a.floor_frac), "--out", os.path.join(run, "llm.csv"),
                                   "--batch-mib", str(a.batch_mib), "--reclaim-mibps", str(a.reclaim_mibps),
                                   "--r-floor-mibps", str(a.r_floor_mibps), "--think", a.think, "--think-s", str(a.think_s),
                                   "--clear-cache" if a.clear_cache else "--no-clear-cache",
                                   "--think-scale", str(a.think_scale), "--think-min-s", str(a.think_min_s),
                                   "--think-max-s", str(a.think_max_s), "--think-draw", a.think_draw,
                                   "--check-s", str(a.check_s), "--checks", os.path.join(run, "checks.csv"),
                                   "--protect-s", str(a.protect_s), "--r-slopes", str(a.r_slopes),
                                   "--resume-wait-s", str(a.resume_wait_s),
                                   "--victim-order", a.victim_order, "--admission", a.admission,
                                   "--transient-per-token-mib", str(a.transient_per_token_mib),
                                   "--mz-step-warn", str(a.mz_step_warn), "--mz-step-critical", str(a.mz_step_critical)]
                                  + (["--tiers"] if a.tiers else []) + (["--allow-weights"] if a.allow_weights else [])
                                  + (["--release-to-volatile"] if a.release_to_volatile else [])
                                  + ["--compression", a.compression]
                                  + (["--write-budget-gb", str(a.write_budget_gb)] if a.write_budget_gb else [])
                                  + (["--return-history"] if a.return_history else [])
                                  + ["--avail-signal", a.avail_signal]
                                  + (["--fixed-kv-mib", str(a.fixed_kv_mib)] if a.fixed_kv_mib else [])
                                  + ["--return-convs", str(a.return_convs), "--return-tokens", str(a.return_tokens),
                                    "--return-delay-s", str(a.return_delay_s), "--return-build-s", str(a.return_build_s), "--app-events", os.path.join(run, "app_events.csv")]
                                  + ["--workload", a.workload, "--agents", str(a.agents), "--agent-min-steps", str(a.agent_min_steps),
                                    "--agent-max-steps", str(a.agent_max_steps), "--agent-max-tokens", str(a.agent_max_tokens),
                                    "--tool-delay-scale", str(a.tool_delay_scale), "--gen-cap", str(a.gen_cap),
                                    "--return-model-seeds", *map(str, a.return_model_seeds)],
                                  cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(os.path.join(run, "llm_stderr.log"), "w"), text=True)
        ready = wait_ready(engine, "engine", timeout_s=a.load_timeout_s).split()
        meta.update(engine_pid=int(ready[1]), conversations=int(ready[2]), after_load_state=machine_state())
        victim = subprocess.Popen([py, "-m", "benchmarks.pressure.victim", "--mib", str(a.victim_mib),
                                   "--data", a.victim_data, "--cold-mib", str(a.cold_mib),
                                   "--cold-every-s", str(a.cold_every_s), "--out-dir", run],
                                  cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
        victim_pid = int(wait_ready(victim, "victim").split()[1])
        sampler = subprocess.Popen([py, "-m", "benchmarks.pressure.sampler", "--out", os.path.join(run, "signals.csv"),
                                    "--victim-pid", str(victim_pid)],
                                   cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
        wait_ready(sampler, "sampler")
        meta["victim_pid"] = victim_pid

        phase("baseline")
        time.sleep(a.baseline_s)
        meta["window_state"] = machine_state()
        tail = SamplerTail(os.path.join(run, "signals.csv"))
        tail.poll()
        swap0 = start_state["swap_used_mib"]

        phase("pressure")
        engine.stdin.write("go\n")
        engine.stdin.flush()
        reason, t_end = None, time.monotonic() + a.window_s
        swapped_at_app = None
        t_app = t_end - a.window_s + a.app_start_s if a.app != "none" else None
        while time.monotonic() < t_end:
            if t_app is not None and app is None and time.monotonic() >= t_app:
                app = subprocess.Popen([py, "-m", "benchmarks.pressure.app_load", "--shape", a.app, "--mib", str(a.app_mib),
                                        "--rate-mibps", str(a.app_rate_mibps), "--timeout", str(a.window_s + 60),
                                        "--episodes", str(a.app_episodes), "--hold-s", str(a.app_hold_s),
                                        "--off-s", str(a.app_off_s),
                                        "--out", os.path.join(run, "app.csv")] + (["--close"] if a.app_close else []),
                                       cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
                meta["app_pid"] = int(wait_ready(app, "app").split()[1])
                swapped_at_app = tail.swapped_out_mib()
                meta["swapped_out_at_app_mib"] = swapped_at_app
                phase("app")
            time.sleep(0.25)
            level = osmem.pressure_level()
            tail.poll()
            swapped = tail.swapped_out_mib()
            running = engine.poll() is None
            fp = tree_footprint(meta["engine_pid"]) / MiB if running else 0.0
            rows.append({"t_mono": time.monotonic(), "t_window": time.monotonic() - (t_end - a.window_s),
                         "running": int(running), "footprint_mib": fp, "level": level, "swapped_out_mib": swapped,
                         "swap_growth_mib": osmem.swap_used(default=-1) / MiB - swap0})
            if level >= 4:
                reason = "critical pressure level"
            elif a.swap_stop_from == "start" and swapped > a.max_swapout_mib:
                reason = f"swapped out {swapped:.0f} MiB > {a.max_swapout_mib:.0f} MiB since the run started"
            elif (a.swap_stop_from == "app" and swapped_at_app is not None
                  and swapped - swapped_at_app > a.max_swapout_mib):
                reason = (f"swapped out {swapped - swapped_at_app:.0f} MiB > {a.max_swapout_mib:.0f} MiB "
                          f"since the app opened")
            elif tail.silent_s() > 2.0:
                reason = f"sampler wrote no row for {tail.silent_s():.1f} s: swap-out cannot be checked"
            elif not running:
                err = open(os.path.join(run, "llm_stderr.log")).read().strip().splitlines()
                last = err[-1] if err else ""
                meta["engine_exit"] = f"engine exited with code {engine.returncode}: {last[:300] or 'conversations used up?'}"
                if a.workload == "swe-agent" and engine.returncode == 0:
                    # the client ran out of work; whether every planned step succeeded is checked by agent_report
                    meta["client_finished"], meta["client_finished_t_mono"] = True, time.monotonic()
                break
            if reason:
                break
        meta["abort_reason"] = reason
        meta["abort_t_mono"] = rows[-1]["t_mono"] if reason and rows else None   # labels stop here
        if reason:
            print(f"  safety stop: {reason}")
            meta["invalid_reasons"].append(f"pressure window stopped early: {reason}")
            engine.kill()                                # at once, like the control runs' SIGKILL
            engine.wait()
            kill_server(server, timeout_s=0.0)
            if app is not None:
                app.kill()
                app.wait()
        stop_child(app, timeout_s=5.0)                   # the other app closes with the window
        stop_child(engine, timeout_s=5.0)                # the engine's memory goes back to the system
        kill_server(server)
        phase("recovery")
        time.sleep(a.recovery_s)
        phase("end")
    finally:
        stop_child(engine, timeout_s=5.0)
        left = kill_server(server)
        if server is not None:
            meta["server_left_running"] = left   # should be []: checked with pgrep on the process group
        stop_child(app, timeout_s=5.0)
        stop_child(sampler)
        stop_child(victim)
        if os.path.isdir(store):
            meta["kv_store_bytes"] = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(store) for f in fs)
            shutil.rmtree(store, ignore_errors=True)
        with open(os.path.join(run, "pressure.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["t_mono", "t_window", "running", "footprint_mib", "level",
                                              "swapped_out_mib", "swap_growth_mib"])
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(run, "phases.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["t_mono", "phase"])
            w.writeheader()
            w.writerows(phases)
        meta["end_state"] = machine_state()
        meta["complete"] = bool(phases) and phases[-1]["phase"] == "end"
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    print(f"done: {run}")


if __name__ == "__main__":
    main()
