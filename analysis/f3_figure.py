"""Paper figure for F3: polled memory-pressure level vs. DispatchSource notifications.

    uv run python -m analysis.f3_figure results/<f3_run> [results/<f3_run> ...]

Writes results/<timestamp>_f3_figure/ with
  f3_notifications.{pdf,png}  one panel per run: polled level (100 Hz) as a step line,
                              each polled transition marked, notifications received by
                              each helper drawn as ticks on their own rows
  transitions.csv             every polled transition with the helpers' matched events
  meta.json                   source runs and per-helper counts
Source run directories are never modified. Event rows with level 0 are the helper's
"subscribed" marker, not notifications (tools/pressure_events.swift).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt

from analysis import report as rep
from analysis.paper import PAPER_RC, _save

LEVEL_NAME = {1: "normal", 2: "warning", 4: "critical"}


def _read(path: Path) -> list[tuple[int, int]]:
    with path.open() as f:
        return [(int(r["t_ns"]), int(r["level"])) for r in csv.DictReader(f)]


def load_run(run: Path) -> dict:
    poll = _read(run / "poll.csv")
    files = sorted(run.glob("events_h*.csv")) or [run / "events.csv"]
    helpers = {}
    for f in files:
        mib = int(f.stem.split("_h")[1]) if "_h" in f.stem else 0
        rows = _read(f)
        helpers[mib] = {"subscribed_ns": next((t for t, lv in rows if lv == 0), None),
                        "events": [(t, lv) for t, lv in rows if lv != 0]}
    trans = [(t, lv) for (_, a), (t, lv) in zip(poll, poll[1:]) if lv != a]
    summary = json.loads((run / "summary.json").read_text())
    return {"run": run, "poll": poll, "trans": trans, "helpers": helpers,
            "summary": summary}


def plot(runs: list[dict], out: Path) -> list[str]:
    plt.rcParams.update(rep.RC if hasattr(rep, "RC") else {})
    plt.rcParams.update(PAPER_RC)
    fig, axes = plt.subplots(len(runs), 1, figsize=(3.25, 1.35 * len(runs)), squeeze=False)
    for k, (ax, r) in enumerate(zip(axes[:, 0], runs), 1):
        t0 = r["poll"][0][0]
        sec = lambda t: (t - t0) / 1e9
        ts = [sec(t) for t, _ in r["poll"]]
        lv = [l for _, l in r["poll"]]
        ax.step(ts, lv, where="post", color=rep.INK, lw=1.2)
        for t, l in r["trans"]:
            ax.plot(sec(t), l, "o", ms=4, color=rep.SERIES[0], mec=rep.SURFACE, mew=0.8,
                    zorder=5)
        # One row per helper below the level line; ticks would mark notifications.
        mibs = sorted(r["helpers"])
        for i, mib in enumerate(mibs):
            y = 0.55 - 0.3 * i
            h = r["helpers"][mib]
            label = f"helper {mib // 1024} GiB" if mib >= 1024 else f"helper {mib} MiB"
            ax.hlines(y, ts[0], ts[-1], color=rep.GRID, lw=0.8)
            for t, _ in h["events"]:
                ax.vlines(sec(t), y - 0.08, y + 0.08, color=rep.SERIES[1], lw=1.2)
            ax.text(ts[0] + 1, y + 0.06, f"{label}: {len(h['events'])} notifications",
                    fontsize=6, color=rep.INK2, va="bottom")
        ax.set_yticks([1, 2])
        ax.set_yticklabels(["normal", "warning"])
        ax.set_ylim(0.55 - 0.3 * (len(mibs) - 1) - 0.2, 2.35)
        ax.set_xlim(ts[0], ts[-1])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Run {k}: {len(r['trans'])} polled transitions", loc="left",
                     fontsize=7, fontweight="normal", color=rep.INK2)
    axes[-1, 0].set_xlabel("Time since polling started (s)")
    axes[0, 0].plot([], [], "o", ms=4, color=rep.SERIES[0], label="Polled transition")
    axes[0, 0].plot([], [], color=rep.INK, lw=1.2, label="Polled level (100 Hz)")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=6)
    fig.tight_layout(h_pad=0.6)
    return _save(fig, out, "f3_notifications")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    runs = [load_run(p) for p in args.runs]
    out = Path("results") / f"{time.strftime('%Y%m%d_%H%M%S')}_f3_figure"
    out.mkdir(parents=True)
    rows = []
    for r in runs:
        t0 = r["poll"][0][0]
        for t, lv in r["trans"]:
            for mib, h in sorted(r["helpers"].items()):
                rows.append({"run": r["run"].name, "helper_hold_mib": mib,
                             "t_s": round((t - t0) / 1e9, 3), "to_level": lv,
                             "to_name": LEVEL_NAME.get(lv, str(lv)),
                             "notifications_received_by_helper": len(h["events"])})
    with (out / "transitions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    files = plot(runs, out)
    meta = {"sources": [str(r["run"]) for r in runs],
            "per_run": [{"run": r["run"].name, "poll_samples": len(r["poll"]),
                         "duration_s": round((r["poll"][-1][0] - r["poll"][0][0]) / 1e9, 1),
                         "transitions": len(r["trans"]),
                         "helpers": {str(m): len(h["events"]) for m, h in r["helpers"].items()}}
                        for r in runs],
            "files": files + ["transitions.csv"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(out)
    print(json.dumps(meta["per_run"], indent=2))


if __name__ == "__main__":
    main()
