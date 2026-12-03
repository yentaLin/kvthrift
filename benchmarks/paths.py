"""Repository locations shared by the library, benchmarks and tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
PROFILES = RESULTS / "profiles"   # device profiles of the engine's cost model
