"""Summarize replay runs, render replacement figures, and compare paired MLX runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = ["policy", "coverage", "false_rate"]
REQUEST_KEY = ["seed", "t", "session", "turn"]
EVENT_KEY = ["seed", "event", "t", "session", "turn"]
SLOW_MS = 200
MiB = 2**20
LABEL = {
    "q8-all": "Q8 store-all", "hint-q8-all": "Notice + Q8 store-all",
    "hint-q8-value": "Notice + Q8 value (LRU)", "hint-q8-value-ranked": "Notice + Q8 value rank",
}


def summarize(path, scenario):
    events = pd.read_csv(path / "events.csv")
    pred = pd.read_csv(path / "predictions.csv")
    req = events[(events.event == "request") & (events.turn > 0)].copy()
    baseline = req[req.policy == "q8-all"][REQUEST_KEY + ["ttft_ms"]]
    if baseline.empty:
        raise ValueError("Each comparison needs q8-all and at least one return")
    req = req.merge(baseline.rename(columns={"ttft_ms": "baseline_ms"}), on=REQUEST_KEY,
                    how="left", validate="many_to_one")
    if req.baseline_ms.isna().any():
        raise ValueError("Return requests must be identical across policies")
    req["delta_ms"] = req.ttft_ms - req.baseline_ms
    rel = events[events.event == "release"]
    rows = []
    for key, releases in rel.groupby(CONFIG):
        mask = lambda frame: (frame[CONFIG] == key).all(axis=1)
        r = req[mask(req)]
        if len(r) != len(baseline):
            raise ValueError("A policy is missing return requests")
        draws = r.groupby("seed").delta_ms.agg(["count", "sum"])
        boot = np.random.default_rng(42).integers(0, len(draws), (1000, len(draws)))
        means = draws["sum"].to_numpy()[boot].sum(axis=1) / draws["count"].to_numpy()[boot].sum(axis=1)
        p = pred[mask(pred) & (pred.notified == 0)].copy()
        p["bin"] = np.minimum(9, (p.p * 10).astype(int))
        bins = p.groupby("bin")[["p", "returned"]].mean()
        ece = ((bins.p - bins.returned).abs() * p.groupby("bin").size()).sum() / max(1, len(p))
        x = rel[(rel.policy == "q8-all")][["seed", "t", "resident_bytes"]]
        distance = releases.merge(x, on=["seed", "t"], suffixes=("", "_baseline"), validate="one_to_one")
        rows.append(dict(zip(CONFIG, key), scenario=scenario,
                         trials=len(releases.seed.unique()), returns=len(r),
                         release_mib=releases.released_bytes.sum() / MiB,
                         shortfall_mib=releases.shortfall_bytes.sum() / MiB,
                         resident_abs_delta_max_mib=(distance.resident_bytes - distance.resident_bytes_baseline).abs().max() / MiB,
                         written_mib=releases.written_bytes.sum() / MiB,
                         read_mib=r.read_bytes.sum() / MiB,
                         ttft_mean_ms=r.ttft_ms.mean(), ttft_p95_ms=r.ttft_ms.quantile(.95),
                         paired_delta_mean_ms=r.delta_ms.mean(),
                         paired_delta_ci_lo_ms=np.quantile(means, .025),
                         paired_delta_ci_hi_ms=np.quantile(means, .975),
                         slow_return_frac=(r.delta_ms > SLOW_MS).mean(),
                         recompute_prefix_frac=r.recomputed_tokens.sum() / r.prefix_tokens.sum(),
                         restore_prefix_frac=r.restored_token_equivalents.sum() / r.prefix_tokens.sum(),
                         unnotified_predictions=len(p), unnotified_ece=ece,
                         unnotified_brier=((p.p - p.returned) ** 2).mean()))
    summary = pd.DataFrame(rows)
    base = summary.loc[summary.policy == "q8-all", "written_mib"].item()
    summary["write_vs_q8_all"] = summary.written_mib / base if base else np.nan
    return summary


def validate(sim, mlx):
    identity = ("seed", "trace_sha256", "tokenizer_sha256", "timing_input_sha256",
                "profile_sha256", "eligible_pool", "sessions", "pool_size", "max_tokens",
                "duration_s", "start_spread_s", "pressure_every_s", "release_fraction")
    sim_meta = json.loads((sim / "meta.json").read_text())
    mlx_meta = json.loads((mlx / "meta.json").read_text())
    if (sim_meta["backend"], mlx_meta["backend"]) != ("sim", "mlx") or any(
        sim_meta[k] != mlx_meta[k] for k in identity
    ):
        raise ValueError("Validation needs the same paired simulator and MLX inputs")
    measured, estimated = [pd.read_csv(p / "events.csv") for p in (mlx, sim)]
    measured["session"] = measured["session"].fillna(-1)
    measured["turn"] = measured["turn"].fillna(-1)
    estimated["session"] = estimated["session"].fillna(-1)
    estimated["turn"] = estimated["turn"].fillna(-1)
    keys = CONFIG + EVENT_KEY
    paired = measured.merge(estimated, on=keys, how="left", validate="one_to_one",
                            suffixes=("_mlx", "_sim"), indicator=True)
    if (paired._merge != "both").any():
        raise ValueError("There are unpaired MLX events")
    paired["ttft_abs_error_ms"] = (paired.ttft_ms_mlx - paired.ttft_ms_sim).abs()
    for name in ("released_bytes", "written_bytes", "read_bytes", "recomputed_tokens",
                 "restored_token_equivalents"):
        paired[name + "_error"] = paired[name + "_sim"] - paired[name + "_mlx"]
    for backend in ("mlx", "sim"):
        request = paired[(paired.event == "request") & (paired.turn > 0)]
        reference = request.loc[request.policy == "q8-all", REQUEST_KEY + [f"ttft_ms_{backend}"]]
        if not reference.empty:
            baseline = paired.merge(reference, on=REQUEST_KEY, how="left", validate="many_to_one",
                                    suffixes=("", "_ref"))[f"ttft_ms_{backend}_ref"]
            paired[f"paired_delta_ms_{backend}"] = paired[f"ttft_ms_{backend}"] - baseline
            paired[f"slow_{backend}"] = (paired[f"paired_delta_ms_{backend}"] > SLOW_MS).where(baseline.notna())
    if "paired_delta_ms_mlx" in paired and "paired_delta_ms_sim" in paired:
        paired["paired_delta_abs_error_ms"] = (paired.paired_delta_ms_mlx - paired.paired_delta_ms_sim).abs()
    return paired.drop(columns="_merge")


def validation_summary(paired):
    rows = []
    for key, events in paired.groupby(CONFIG):
        r = events[(events.event == "request") & (events.turn > 0)]
        rel = events[events.event == "release"]
        rows.append(dict(zip(CONFIG, key), returns=len(r), releases=len(rel),
                         mean_ttft_abs_error_ms=r.ttft_abs_error_ms.mean(),
                         max_ttft_abs_error_ms=r.ttft_abs_error_ms.max(),
                         mean_paired_delta_abs_error_ms=r.paired_delta_abs_error_ms.mean()
                         if "paired_delta_abs_error_ms" in r else np.nan,
                         max_release_abs_error_bytes=rel.released_bytes_error.abs().max(),
                         total_write_error_bytes=rel.written_bytes_error.sum(),
                         total_read_error_bytes=r.read_bytes_error.sum(),
                         total_recompute_error_tokens=r.recomputed_tokens_error.sum(),
                         slow_frac_mlx=r.slow_mlx.mean() if "slow_mlx" in r else np.nan,
                         slow_frac_sim=r.slow_sim.mean() if "slow_sim" in r else np.nan))
    return pd.DataFrame(rows)


def figures(frame, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = frame[frame.scenario == "base"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for policy, g in base[base.false_rate == 0].groupby("policy"):
        g = g.sort_values("coverage")
        if policy == "q8-all":
            ax.axhline(100, linestyle="--", color="gray", label=LABEL[policy])
        else:
            ax.plot(g.coverage * 100, g.write_vs_q8_all * 100, marker="o", label=LABEL[policy])
    ax.set(xlabel="Coverage of synthetic end notices (%)",
           ylabel="Engine KV writes (% of Q8 store-all)", title="WildChat replay · 8 sessions · no false notices")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig2_replay_writes.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for policy, g in base.groupby("policy"):
        ax.scatter(g.write_vs_q8_all * 100, g.slow_return_frac * 100, label=LABEL[policy], alpha=.8)
    ax.set(xlabel="Engine KV writes (% of Q8 store-all)", ylabel="Returns >200 ms slower than paired Q8 baseline (%)",
           title="Write–latency tradeoff · 8 sessions · all notice settings")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig8_replay_tradeoff.png", dpi=150)
    plt.close(fig)

    subset = frame[(frame.coverage == .5) & (frame.false_rate == .05)]
    scenarios = list(subset.scenario.unique())
    if not scenarios:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for i, (policy, g) in enumerate(subset.groupby("policy")):
        g = g.set_index("scenario").reindex(scenarios)
        ax.bar(np.arange(len(scenarios)) + (i - 1) * .21, g.slow_return_frac * 100, width=.2, label=LABEL[policy])
    ax.set_xticks(range(len(scenarios)), [dict(base="8 / 20%", dense="32 / 20%", deeper="8 / 50%").get(s, s)
                                         for s in scenarios])
    ax.set(xlabel="Sessions / target share of logical KV to reclaim", ylabel="Slower returns (%)",
           title="Sensitivity · 50% notice coverage · 5% false notices")
    ax.legend(fontsize=8)
    fig.savefig(out / "fig9_replay_sensitivity.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=2, action="append", metavar=("SCENARIO", "DIR"))
    p.add_argument("--validate", nargs=2, type=Path, metavar=("SIM_DIR", "MLX_DIR"))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if not args.run and not args.validate:
        p.error("Specify one or more --run arguments or --validate")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.run:
        summary = pd.concat([summarize(Path(path), name) for name, path in args.run], ignore_index=True)
        summary.to_csv(args.out / "replay_summary.csv", index=False)
        if "base" in summary.scenario.values:
            figures(summary, args.out)
    if args.validate:
        paired = validate(*args.validate)
        paired.to_csv(args.out / "replay_validation_events.csv", index=False)
        validation_summary(paired).to_csv(args.out / "replay_validation.csv", index=False)


if __name__ == "__main__":
    main()
