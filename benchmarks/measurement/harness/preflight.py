"""Preflight: observational checks before an experiment. Never imports MLX.

    scripts/preflight.sh [--model REPO ...] [--cold] [--no-sudo] [--json]

Gating checks print PASS/FAIL; INFO and SKIP lines never fail the preflight.
Preflight does not run purge. Purge *availability* (`sudo -n -l`, which executes
nothing) is checked, and gates only when the run needs cold reads (--cold).
Exit status: 0 if every gating check passed, 1 otherwise.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from benchmarks.measurement.harness import vmstat

from benchmarks.paths import ROOT as REPO_ROOT  # noqa: E402
PURGE_CMD = ["sudo", "-n", "/usr/sbin/purge"]

SWAP_USED_MAX_BYTES = 500 * 2**20
DISK_FREE_MIN_BYTES = 20 * 10**9
PRESSURE_NORMAL = 1


def purge_available() -> bool:
    """True if passwordless sudo is configured for purge (`sudo -n -l CMD` only lists)."""
    r = subprocess.run(["sudo", "-n", "-l", "/usr/sbin/purge"], capture_output=True)
    return r.returncode == 0


def _cmd(args) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:
        return f"<error: {e}>"


# --- individual checks: each returns (status, detail) ----------------------------

def check_git_clean():
    out = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return "FAIL", f"git status failed: {out.stderr.strip()}"
    dirty = [l for l in out.stdout.splitlines() if l.strip()]
    sha = _cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"])
    if dirty:
        shown = ", ".join(l[3:] for l in dirty[:5]) + (" ..." if len(dirty) > 5 else "")
        return "FAIL", f"{len(dirty)} dirty path(s) at {sha}: {shown}"
    return "PASS", f"HEAD {sha}"


def check_ac_power():
    src = vmstat.power_source()
    return ("PASS" if src == "AC Power" else "FAIL"), (src or "unknown power source")


def check_swap(gating: bool = True):
    """gating=False (pressure runs after the L0 run): swap left over from the previous
    pressure level is expected, so it is recorded as INFO instead of failing."""
    sw = vmstat.swap_usage()
    status = "PASS" if sw["used"] < SWAP_USED_MAX_BYTES else "FAIL"
    detail = (f"used {sw['used'] / 2**20:.0f} MiB (limit {SWAP_USED_MAX_BYTES / 2**20:.0f}), "
              f"total {sw['total'] / 2**20:.0f} MiB")
    if not gating:
        return "INFO", detail + " (not gating)"
    return status, detail


def check_pressure():
    lvl = vmstat.pressure_level()
    return ("PASS" if lvl == PRESSURE_NORMAL else "FAIL"), (
        f"kern.memorystatus_vm_pressure_level={lvl} (need {PRESSURE_NORMAL}); "
        f"kern.memorystatus_level={vmstat.sysctl_int('kern.memorystatus_level')}%")


def check_model(repo: str, cache_dir: str | None = None):
    """config, tokenizer, and every weight shard listed in the index are in the HF cache."""
    from huggingface_hub import try_to_load_from_cache  # no network access

    def cached(fn):
        p = try_to_load_from_cache(repo, fn, cache_dir=cache_dir)
        return p if isinstance(p, str) and os.path.isfile(p) and os.path.getsize(p) > 0 else None

    cfg = cached("config.json")
    if not cfg:
        return "FAIL", "config.json not in HF cache"
    snapshot = Path(cfg).parent
    idx = cached("model.safetensors.index.json")
    if idx:
        with open(idx) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    missing = [s for s in shards if not cached(s)]
    if not cached("tokenizer_config.json"):
        missing.append("tokenizer_config.json")
    if not (cached("tokenizer.json") or cached("tokenizer.model")):
        missing.append("tokenizer.json|tokenizer.model")
    repo_dir = snapshot.parents[1]
    incomplete = glob.glob(str(repo_dir / "blobs" / "*.incomplete"))
    if missing or incomplete:
        return "FAIL", (f"snapshot {snapshot.name[:8]}: missing {missing}"
                        + (f"; {len(incomplete)} .incomplete blob(s)" if incomplete else ""))
    size = sum(os.path.getsize(cached(s)) for s in shards)
    return "PASS", (f"snapshot {snapshot.name[:8]}, {len(shards)}/{len(shards)} weight file(s), "
                    f"{size / 1e9:.2f} GB")


def check_disk():
    paths = {"repo": str(REPO_ROOT), "tmp": tempfile.gettempdir()}
    free = {k: shutil.disk_usage(p).free for k, p in paths.items()}
    status = "PASS" if min(free.values()) > DISK_FREE_MIN_BYTES else "FAIL"
    return status, ", ".join(f"{k} {paths[k]}: {v / 1e9:.0f} GB free" for k, v in free.items())


def check_purge(cold: bool, use_sudo: bool):
    if not use_sudo:
        return ("FAIL" if cold else "SKIP"), "not checked (--no-sudo)"
    ok = purge_available()
    detail = "sudo -n purge allowed" if ok else "passwordless purge not configured"
    if cold:
        return ("PASS" if ok else "FAIL"), detail
    return "INFO", detail + " (not required: no cold reads)"


def info_lines() -> list[tuple[str, str, str]]:
    therm = " | ".join(l.strip() for l in _cmd(["pmset", "-g", "therm"]).splitlines() if l.strip())
    lpm = "lowpowermode 1" in _cmd(["pmset", "-g"])
    vm = vmstat.vm_stats()
    return [
        ("thermal", "INFO", therm or "no output"),
        ("low_power_mode", "INFO", "on" if lpm else "off"),
        ("vm_counters", "INFO", f"swapins={vm['swapins']} swapouts={vm['swapouts']} "
                                f"compressor_pages={vm['compressor_page_count']} "
                                f"wired_pages={vm['wire_count']}"),
    ]


# --- driver ---------------------------------------------------------------------

def run_checks(models: list[str], cold: bool = False, use_sudo: bool = True,
               swap_gating: bool = True) -> dict:
    checks = [
        ("git_clean", *check_git_clean()),
        ("ac_power", *check_ac_power()),
        ("swap", *check_swap(swap_gating)),
        ("pressure", *check_pressure()),
        ("purge_available", *check_purge(cold, use_sudo)),
        *[(f"model:{m}", *check_model(m)) for m in models],
        ("disk", *check_disk()),
        *info_lines(),
    ]
    if not models:
        checks.insert(5, ("models", "SKIP", "no --model requested"))
    ok = all(status != "FAIL" for _, status, _ in checks)
    lines = [f"{status:<4} {name:<16} {detail}" for name, status, detail in checks]
    lines.append(f"PREFLIGHT {'PASS' if ok else 'FAIL'}")
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ok": ok, "cold_required": cold, "models": models, "swap_gating": swap_gating,
        "thresholds": {"swap_used_max_bytes": SWAP_USED_MAX_BYTES,
                       "disk_free_min_bytes": DISK_FREE_MIN_BYTES,
                       "pressure_level": PRESSURE_NORMAL},
        "checks": {name: {"status": s, "detail": d} for name, s, d in checks},
        "text": "\n".join(lines),
    }


def gate(models: list[str], cold: bool, force: bool, swap_gating: bool = True) -> dict:
    """Run preflight for a bench. Exits unless it passed or `force` is set.
    run_class is 'formal' only if every gating check passed; otherwise 'forced'
    (excluded from scientific conclusions)."""
    res = run_checks(models, cold=cold, swap_gating=swap_gating)
    print(res["text"])
    res["forced"] = force and not res["ok"]
    res["run_class"] = "formal" if res["ok"] else "forced"
    if not res["ok"] and not force:
        failed = [k for k, v in res["checks"].items() if v["status"] == "FAIL"]
        sys.exit(f"preflight failed ({', '.join(failed)}). Fix these, or rerun with --force "
                 "for a run labelled 'forced' that is excluded from conclusions.")
    if res["forced"]:
        print("WARNING: preflight failed; continuing because of --force. "
              "This run is labelled run_class=forced and must not be used for conclusions.")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="HF repo to check (repeatable)")
    ap.add_argument("--cold", action="store_true", help="run needs cold reads: purge must be available")
    ap.add_argument("--no-sudo", action="store_true", help="do not invoke sudo at all")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args()
    res = run_checks(args.model, cold=args.cold, use_sudo=not args.no_sudo)
    print(json.dumps(res, indent=2) if args.json else res["text"])
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
