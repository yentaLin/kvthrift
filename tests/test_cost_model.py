"""Self-test for analysis/cost_model.py on a synthetic run directory. No MLX, ~10 s.

    uv run python -m tests.test_cost_model
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.measurement import cost_model as cm

MODES = {"recompute": "recompute", "warm": "warm_page_cache", "cold": "cold_after_global_purge",
         "recompute_postpurge": "recompute_after_global_purge"}
TRUE = {"recompute": (40.0, 7.5, 3e-4), "recompute_postpurge": (45.0, 7.5, 3e-4),
        "warm": (200.0, 0.012), "cold": (230.0, 0.05)}
# recompute(N) = restore(N): 7.488 N + 3e-4 N^2 = 160 -> N ~ 21.3 (warm), inside [16, 64]


def make_run(root: Path, ns, reps=5, invalid_every=0, rng=np.random.default_rng(0),
             long_offset=0.0, raw=False):
    """long_offset is added to every mode above prefill_step (2048), so a fit that mixed
    the regimes would be visibly wrong. raw adds raw_warm rows (raw_read_ms only)."""
    run = root / "synthetic_run"
    run.mkdir()
    meta = {"model": "mlx-community/Llama-3.1-8B-Instruct-4bit", "run_class": "formal",
            "snapshot": "/x/snapshots/90215b22", "mlx": "0.32.1", "mlx_lm": "0.32.0",
            "git_sha": "deadbeef", "page_size": 16384, "prefill_step": 2048,
            "reference": {str(n): {"kv_dtype": "mlx.core.float16",
                                   "write_ms_nocache_fullfsync": 0.13 * n} for n in ns}}
    (run / "meta.json").write_text(json.dumps(meta))
    t = 1_000_000_000
    rows, k = [], 0
    for n in ns:
        for r in range(reps):
            for mode, cond in MODES.items():
                c = TRUE[mode]
                base = np.polyval(c[::-1], n) + (long_offset if n > 2048 else 0)
                y = base * (1 + rng.normal(0, 0.01))
                k += 1
                bad = invalid_every and k % invalid_every == 0
                rows.append({"n": n, "rep": r, "mode": mode, "condition": cond,
                             "t0_ns": t, "t_end_ns": t + int(y * 1e6),
                             "e2e_first_token_ms": y + 80, "kv_ready_ms": y,
                             "decode1_ms": 80, "decode2_ms": 70, "prep_ok": True,
                             "validity": "invalid" if bad else "valid",
                             "invalid_reasons": "swapin=1" if bad else "", "run_class": "formal"})
                t += int(y * 1e6) + 10_000_000
            if raw:
                y = (2.0 + 0.01 * n) * (1 + rng.normal(0, 0.01))
                rows.append({"n": n, "rep": r, "mode": "raw_warm", "condition": "raw_read_warm",
                             "t0_ns": t, "t_end_ns": t + int(y * 1e6), "raw_read_ms": y,
                             "prep_ok": True, "validity": "valid", "invalid_reasons": "",
                             "run_class": "formal"})
                t += int(y * 1e6) + 10_000_000
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(run / "runs_validated.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(run / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_ns", "pid_rss", "compressor_pages", "swap_used",
                                          "swapins", "swapouts", "pressure_level"])
        w.writeheader()
        for s in range(900_000_000, t + 200_000_000, 100_000_000):
            w.writerow({"t_ns": s, "pid_rss": 1 << 28, "compressor_pages": 1000, "swap_used": 0,
                        "swapins": 0, "swapouts": 0, "pressure_level": 1})
    return run


def test_full_grid():
    with tempfile.TemporaryDirectory() as d:
        run = make_run(Path(d), [16, 64, 128, 256, 512, 1024, 2048], invalid_every=7)
        import sys
        sys.argv = ["x", str(run)]
        cm.main()
        out = json.loads((run / "costmodel.json").read_text())
        rec = out["models"]["recompute"]["kv_ready_ms"]
        assert rec["status"] == "ok" and rec["form"] == "quadratic"
        a, b, c = rec["coef"]
        assert abs(b - 7.5) / 7.5 < 0.05 and abs(c - 3e-4) / 3e-4 < 0.2, rec["coef"]
        assert rec["r2"] > 0.99 and rec["coefficients"]["b"]["unit"] == "ms/token"
        warm = out["models"]["warm"]["kv_ready_ms"]
        assert warm["form"] == "linear" and abs(warm["coef"][1] - 0.012) / 0.012 < 0.2
        assert out["excluded_rows"] == 140 // 7          # invalid rows counted, not fitted
        x = out["crossover"]["kv_ready_ms:recompute_vs_warm"]
        assert x["observed"]["status"] == "sign change between measured N: observed crossover", x
        roots = x["fitted_interpolation"]["roots_n"]
        assert len(roots) == 1 and abs(roots[0] - 21.3) < 3, roots
        for f in ("costmodel.md", "report.md", "figures/D_costmodel_kv_ready.png",
                  "figures/E_costmodel_e2e.png", "figures/F_costmodel_residuals.png"):
            assert (run / f).exists(), f
        assert "## Cost model" in (run / "report.md").read_text()


def test_long_segment_and_raw():
    with tempfile.TemporaryDirectory() as d:
        run = make_run(Path(d), [16, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
                       long_offset=500.0, raw=True)
        import sys
        sys.argv = ["x", str(run)]
        cm.main()
        out = json.loads((run / "costmodel.json").read_text())
        rec = out["models"]["recompute"]["kv_ready_ms"]
        assert rec["measured_range_n"] == [16, 2048], rec["measured_range_n"]
        assert abs(rec["coef"][1] - 7.5) / 7.5 < 0.05, rec["coef"]   # offset rows not mixed in
        assert "raw_warm" not in out["models"]                       # no decode: no crossover
        long = out["long_segment"]["recompute"]["kv_ready_ms"]
        assert long["status"] == "insufficient_data", long
        assert set(map(int, long["observed_medians_ms"])) == {4096, 8192}   # JSON keys
        raw = out["raw_read"]["raw_warm"]
        assert raw["status"] == "ok" and abs(raw["coef"][1] - 0.01) / 0.01 < 0.1, raw["coef"]


def test_guards():
    # two N only -> insufficient for both forms
    r = cm.fit([256, 256, 1024, 1024], [1, 1.1, 4, 4.1], "linear")
    assert r["status"] == "insufficient_data"
    # decreasing restore data -> nonphysical slope flag
    ns = [16, 64, 256, 1024] * 3
    r = cm.fit(ns, [100 - 0.01 * n for n in ns], "linear")
    flags = cm.flags_for(r, "linear", 16, 1024)
    assert any("negative per-token slope" in f for f in flags), flags
    # fitted crossover outside the range is not reported
    fr = {"status": "ok", "coef": [1000.0, 1.0, 0.0]}
    fs = {"status": "ok", "coef": [0.0, 0.1]}
    x = cm.fitted_crossover(fr, fs, 16, 2048)
    assert x["roots_n"] == [] and "not extrapolated" in x["status"], x


if __name__ == "__main__":
    test_guards()
    test_full_grid()
    test_long_segment_and_raw()
    print("tests/test_cost_model.py: all passed")
