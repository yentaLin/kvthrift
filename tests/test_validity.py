"""Self-tests for benchmarks.measurement.harness.validity and the preflight shard check. No MLX, < 1 s.

    uv run python -m tests.test_validity
"""

import csv
import json
import os
import tempfile

from benchmarks.measurement.harness import validity
from benchmarks.measurement.harness.preflight import check_model

MS = 1_000_000


def _samples(path, ts_ms, pressure=None, on_ac=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t_ns", "pressure_level", "on_ac"])
        w.writeheader()
        for i, t in enumerate(ts_ms):
            w.writerow({"t_ns": t * MS, "pressure_level": (pressure or {}).get(i, 1),
                        "on_ac": (on_ac or {}).get(i, 1)})


def _row(mode="warm", t0=150, t1=180, sin=0, p0=1, p1=1, **kw):
    return {"mode": mode, "t0_ns": t0 * MS, "t_end_ns": t1 * MS, "swapins_delta": sin,
            "pressure_start": p0, "pressure_end": p1, **kw}


def test_validity(tmp):
    path = os.path.join(tmp, "s.csv")
    _samples(path, range(0, 1001, 100), pressure={5: 2}, on_ac={9: 0})
    cases = [
        (_row(), "valid", ""),
        (_row(sin=3), "invalid", "swapin=3"),
        (_row(swapins_delta=None), "unknown", "no_boundary_counters"),
        (_row(p1=4), "invalid", "pressure=4"),
        (_row(t0=450, t1=480), "invalid", "pressure=2"),          # sampled pressure, bracketing sample 5
        (_row(t0=850, t1=880), "invalid", "battery"),             # bracketing sample 9
        (_row(t0=990, t1=1200), "unknown", "sampler_not_bracketing"),
        (_row(mode="cold", resident_before=0.0, purge_rc=0), "valid", ""),
        (_row(mode="cold", resident_before=0.25, purge_rc=0), "invalid", "cold_resident=0.2500"),
        (_row(mode="cold", resident_before=0.0, purge_rc=1), "invalid", "purge_rc=1"),
        (_row(mode="warm", resident_before=0.25), "valid", ""),   # residency rule is cold-only
        (_row(mode="recompute_postpurge", purge_rc=0), "valid", ""),
    ]
    out = validity.validate([c[0] for c in cases], path, run_class="forced", sampler_hz=10)
    for (row, want, reason), got in zip(cases, out):
        assert got["validity"] == want, (row, got)
        assert reason in got["invalid_reasons"], (row, got)
        assert got["valid"] == (want == "valid") and got["run_class"] == "forced"
    # sampler gap > 3 periods -> unknown
    _samples(path, [0, 100, 600, 700])
    got = validity.validate([_row(t0=150, t1=180)], path, run_class="formal", sampler_hz=10)[0]
    assert got["validity"] == "unknown" and "sampler_gap" in got["invalid_reasons"], got
    # pressure is not required in pressure experiments
    _samples(path, range(0, 1001, 100), pressure={1: 4, 2: 4})
    got = validity.validate([_row()], path, run_class="formal", sampler_hz=10,
                            require_pressure_normal=False)[0]
    assert got["validity"] == "valid" and got["pressure_max"] == 4, got


def _fake_repo(cache, repo, files: dict):
    d = os.path.join(cache, "models--" + repo.replace("/", "--"))
    snap = os.path.join(d, "snapshots", "abc123")
    os.makedirs(snap)
    os.makedirs(os.path.join(d, "refs"))
    os.makedirs(os.path.join(d, "blobs"))
    with open(os.path.join(d, "refs", "main"), "w") as f:
        f.write("abc123")
    for name, content in files.items():
        with open(os.path.join(snap, name), "w") as f:
            f.write(content)


def test_shards(tmp):
    base = {"config.json": "{}", "tokenizer_config.json": "{}", "tokenizer.json": "{}"}
    index = json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                       "b": "model-00002-of-00002.safetensors"}})
    _fake_repo(tmp, "t/complete", {**base, "model.safetensors.index.json": index,
                                   "model-00001-of-00002.safetensors": "x",
                                   "model-00002-of-00002.safetensors": "x"})
    _fake_repo(tmp, "t/missing", {**base, "model.safetensors.index.json": index,
                                  "model-00001-of-00002.safetensors": "x"})
    _fake_repo(tmp, "t/single", {**base, "model.safetensors": "x"})
    s, d = check_model("t/complete", cache_dir=tmp)
    assert s == "PASS" and "2/2" in d, d
    s, d = check_model("t/missing", cache_dir=tmp)
    assert s == "FAIL" and "model-00002-of-00002.safetensors" in d, d
    s, d = check_model("t/single", cache_dir=tmp)
    assert s == "PASS" and "1/1" in d, d
    s, d = check_model("t/absent", cache_dir=tmp)
    assert s == "FAIL", d


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_validity(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        test_shards(tmp)
    print("tests/test_validity.py: all passed")
