"""Self-test for analysis/paper.py on synthetic runs. No MLX, ~15 s.

    uv run python -m tests.test_paper
"""

import tempfile
from pathlib import Path

from benchmarks.measurement import paper
from tests.test_cost_model import make_run


def check(run: Path, expect_fit: bool):
    paper.main([str(run)])
    out = run / "paper_figures"
    for stem in ("latency_single_log", "latency_single_linear", "latency_double_log",
                 "latency_double_linear", "memory_single", "memory_double"):
        for ext in ("pdf", "png"):
            assert (out / f"{stem}.{ext}").stat().st_size > 0, f"{stem}.{ext}"
    cap = (out / "captions.md").read_text()
    assert ("Dashed lines" in cap) == expect_fit, cap[:400]
    assert "No fitted curves" in cap or expect_fit
    assert "exclude the earlier cost of writing the KV file" in cap
    assert "OS page cache" in cap and "does not show that other applications were harmed" in cap


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        check(make_run(Path(d), [16, 64, 128, 256, 512, 1024, 2048], invalid_every=9), True)
    with tempfile.TemporaryDirectory() as d:
        check(make_run(Path(d), [256, 1024], reps=3), False)
    print("tests/test_paper.py: all passed")
