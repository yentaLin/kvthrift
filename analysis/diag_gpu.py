"""Join a bench/diag_gpu_speed run with a `sudo powermetrics --samplers gpu_power` log.

    uv run python -m analysis.diag_gpu results/<diag run> ~/powermetrics_gpu.txt

powermetrics prints one block per interval, headed by its wall-clock time; each block's
"GPU HW active frequency" (MHz, while active) and "GPU HW active residency" (% of the
interval) are matched to the probes whose [wall_start, wall_end] overlaps the block.
Output (stdout and <run>/gpu_clock.md): per minute since boot, decode / prefill medians
and the median active frequency and residency of the overlapping blocks. Probes from
runs without wall_start (before 2026-10-29 19:30) are matched by min_since_boot.
"""

import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

_HEAD = re.compile(r"\*\*\* Sampled system activity \((\w{3} \w{3}\s+\d+ [\d:]+ \d{4})")
_FREQ = re.compile(r"GPU HW active frequency: (\d+) MHz")
_RES = re.compile(r"GPU HW active residency:\s+([\d.]+)%")


def parse_powermetrics(text: str) -> pd.DataFrame:
    rows = []
    for block in text.split("*** Sampled system activity")[1:]:
        head = _HEAD.search("*** Sampled system activity" + block)
        f, r = _FREQ.search(block), _RES.search(block)
        if not head or not f or not r:
            continue
        ts = datetime.strptime(" ".join(head.group(1).split()), "%a %b %d %H:%M:%S %Y").timestamp()
        rows.append({"wall": ts, "freq_mhz": int(f.group(1)), "residency_pct": float(r.group(1))})
    return pd.DataFrame(rows)


def join(probes: pd.DataFrame, pm: pd.DataFrame, boot: float) -> pd.DataFrame:
    if "wall_start" not in probes:
        probes = probes.assign(wall_start=boot + probes.min_since_boot * 60 - 5,
                               wall_end=boot + probes.min_since_boot * 60 + 5)
    out = []
    for p in probes.itertuples():
        hit = pm[(pm.wall >= p.wall_start - 2) & (pm.wall <= p.wall_end + 2)]
        out.append({"minute": int(p.min_since_boot), "decode_ms": p.decode_ms,
                    "prefill_ms_tok": p.prefill_ms_tok,
                    "freq_mhz": hit.freq_mhz.max() if len(hit) else None,
                    "residency_pct": hit.residency_pct.max() if len(hit) else None})
    return pd.DataFrame(out)


def main(argv=None):
    import json
    run, pm_path = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((run / "meta.json").read_text())
    probes = pd.read_csv(run / "probes.csv")
    pm = parse_powermetrics(pm_path.read_text())
    j = join(probes, pm, meta.get("boot_time") or time.time())
    t = j.groupby("minute").median(numeric_only=True).round(1).reset_index()
    lines = ["| minute since boot | decode ms | prefill ms/tok | GPU active MHz | GPU active % |",
             "|---|---|---|---|---|"]
    lines += [f"| {r.minute} | {r.decode_ms} | {r.prefill_ms_tok} | {r.freq_mhz} | {r.residency_pct} |"
              for r in t.itertuples()]
    md = "# GPU clock vs probe speed\n\n" + "\n".join(lines) + "\n"
    (run / "gpu_clock.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
