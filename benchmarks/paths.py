"""Repository locations shared by the library, benchmarks and tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
PROFILES = RESULTS / "profiles"   # device profiles of the engine's cost model (inputs, tracked in git)
RUNS = RESULTS / "runs"           # raw data: one folder per run, never edited
REPORTS = RESULTS / "reports"     # derived: figures, CSVs and tables; can be regenerated at any time
LOGS = RESULTS / "logs"           # console logs of the runs
EXCLUDED = RESULTS / "excluded"   # runs kept but left out of every report, each with a REASON.md
