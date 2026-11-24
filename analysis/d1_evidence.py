"""重算 D1 設計討論所需的既有證據；不載入 MLX、不執行效能實驗。"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "20261025_132532_pressure_L0_wiredmax_recommended"
PARTIAL = "20261029_160924_phase1_partial_8b"
QUANT = "20261030_002324_phase1_8b_kv8"
REPLAY = {"on": "20261029_172941_phase1c_load_offloadon",
          "off": "20261029_175749_phase1c_load_offloadoff"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    now = datetime.now(ZoneInfo("America/New_York"))
    out = args.out or ROOT / "results" / f"{now:%Y%m%d_%H%M%S}_d1_evidence"
    out.mkdir(parents=True, exist_ok=False)
    sources = {}

    def source(path):
        path = Path(path)
        if str(path) not in sources:
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def csv(path):
        return pd.read_csv(source(path))

    def js(path):
        return json.loads(source(path).read_text())

    def save(name, rows):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)

    timing, sequence, references, exclusions = [], [], [], []
    paths = {ROOT / "results" / n for n in (BASELINE, PARTIAL, QUANT)}
    paths.update((ROOT / "results").glob("*_pressure_L[012]*"))
    for path in sorted(paths):
        meta = js(path / "meta.json")
        if meta.get("run_class") != "formal":
            exclusions.append({"run": path.name, "reason": "非 formal run"})
            continue
        if not (path / "runs_validated.csv").exists():
            exclusions.append({"run": path.name, "reason": "缺少 runs_validated.csv，未納入計時比較"})
            continue
        d = csv(path / "runs_validated.csv")
        usable = d[(d.run_class == "formal") & (d.validity == "valid")
                   & (d.prep_ok.astype(str).str.lower() == "true")].copy()
        for (n, mode), g in usable.groupby(["n", "mode"]):
            row = {"run": path.name, "n": n, "mode": mode, "count": len(g),
                   "wired_limit": meta.get("wired_limit"),
                   "kv_bits": meta.get("kv_bits", 16)}
            for col in ("e2e_first_token_ms", "kv_ready_ms", "decode2_ms", "file_bytes",
                        "partial_restore_ms", "partial_prefill_ms"):
                if col in g:
                    for stat in ("median", "min", "max"):
                        row[f"{col}_{stat}"] = getattr(g[col], stat)()
            timing.append(row)
        if path.name in (BASELINE, PARTIAL, QUANT):
            for row in usable[usable["mode"] == "recompute"].to_dict("records"):
                sequence.append({"run": path.name, **{k: row[k] for k in
                                 ("n", "rep", "t0_ns", "kv_ready_ms", "decode2_ms")},
                                 "prefill_ms_per_token": row["kv_ready_ms"] / row["n"]})
            for n, ref in meta["reference"].items():
                references.append({"run": path.name, "n": int(n),
                                   "kv_bits": meta.get("kv_bits", 16),
                                   **{k: ref.get(k) for k in ("file_bytes",
                                      "kv_bytes_per_token_measured", "write_ms_nocache_fullfsync")},
                                   **ref.get("quant_accuracy", {})})
    save("timing_summary", timing)
    save("recompute_sequence", sequence)
    save("reference_costs", references)
    save("excluded_runs", exclusions)

    replay, frames = [], {}
    for config, name in REPLAY.items():
        path = ROOT / "results" / name
        summary = js(path / "summary.json")
        assert summary["run_class"] == "formal" and not summary["synthetic"]
        d = csv(path / "requests.csv")
        assert not d.error.fillna("").astype(bool).any()
        frames[config] = d
        for rate, g in d.groupby("rate"):
            item = summary["per_rate"][str(rate)]
            m = item["metrics_delta"]
            assert len(g) == item["requests"]
            replay.append({"run": name, "config": config, "rate": rate,
                           "requests": len(g), "ttft_ms_p50": g.ttft_ms.median(),
                           "ttft_ms_p90": g.ttft_ms.quantile(.9),
                           "tpot_ms_p50": g.tpot_ms.median(),
                           "gpu_to_cpu_bytes": m.get("vllm:kv_offload_store_bytes_total", 0),
                           "cpu_to_gpu_bytes": m.get("vllm:kv_offload_load_bytes_total", 0),
                           "secondary_logical_write_bytes": m.get("vllm:kv_offload_tiering_write_bytes_total", 0),
                           "secondary_logical_read_bytes": m.get("vllm:kv_offload_tiering_read_bytes_total", 0),
                           "fs_occupancy_delta_bytes": m.get("vllm:kv_offload_fs_store_bytes", 0),
                           "preemptions": m.get("vllm:num_preemptions_total", 0)})
    save("replay_summary", replay)
    paired = frames["on"].merge(frames["off"], on=["rate", "session", "turn"],
                                suffixes=("_on", "_off"), validate="one_to_one")
    assert len(paired) == len(frames["on"]) == len(frames["off"]) == 117
    assert (paired.prompt_tokens_on == paired.prompt_tokens_off).all()
    paired["send_drift_s"] = paired.t_send_s_on - paired.t_send_s_off
    paired["ttft_ratio_on_off"] = paired.ttft_ms_on / paired.ttft_ms_off
    paired.to_csv(out / "replay_paired.csv", index=False)
    pairing = []
    for rate, g in paired.groupby("rate"):
        for kind, part in (("first", g[g.turn == 0]), ("later", g[g.turn > 0])):
            pairing.append({"rate": rate, "turn_group": kind, "requests": len(part),
                            "ttft_ratio_median": part.ttft_ratio_on_off.median(),
                            "absolute_send_drift_s_median": part.send_drift_s.abs().median(),
                            "absolute_send_drift_s_max": part.send_drift_s.abs().max()})
    save("replay_pairing_summary", pairing)

    h1, checks = [], []
    for path in sorted((ROOT / "results").glob("20261030_*_h1_*")):
        summary = js(path / "summary.json")
        assert summary["run_class"] == "formal"
        marks, hog = csv(path / "phases.csv"), csv(path / "hog.csv")
        for phase in ("idle", "load", "infer", "unloaded"):
            bounds = marks[marks.phase == phase].set_index("edge")
            start, end = bounds.loc["start"], bounds.loc["end"]
            g = hog[hog.t_ns.between(start.t_ns, end.t_ns)]
            seconds = (end.t_ns - start.t_ns) / 1e9
            p50, p99 = g.touch_p50_us.median(), g.touch_p99_us.median()
            assert abs(p50 - summary[phase]["touch_p50_us_median"]) < 1e-8
            assert abs(p99 - summary[phase]["touch_p99_us_median"]) < 1e-8
            disk_bytes = end.get("disk_write_bytes", float("nan")) - start.get("disk_write_bytes", float("nan"))
            h1.append({"run": path.name, "wiring": summary["wired_limit"], "phase": phase,
                       "seconds": seconds, "ticks": len(g), "touch_p50_us": p50,
                       "touch_p99_us": p99, "device_write_bytes": disk_bytes,
                       "device_write_mib_s": disk_bytes / 2**20 / seconds,
                       "swapout_page_equivalent_bytes": (end.swapouts-start.swapouts)*16384,
                       "compressed_max_bytes": g["compressed_bytes"].max() if "compressed_bytes" in g else None,
                       "pressure_max": g.pressure_level.max(),
                       "p50_ratio_to_idle": p50 / summary["idle"]["touch_p50_us_median"],
                       "original_h1_holds": summary["h1_criterion"]["holds"]})
        checks.append({"check": "h1_raw_medians_match_stored_summary", "run": path.name, "passed": True})
    save("h1_phases", h1)
    sensitivity = []
    for run, g in pd.DataFrame(h1).groupby("run"):
        phases = g.set_index("phase")
        for baseline in ("idle", "unloaded"):
            sensitivity.append({"run": run, "baseline_phase": baseline,
                                "infer_excess_mib": (phases.loc["infer", "device_write_mib_s"]
                                  - phases.loc[baseline, "device_write_mib_s"])
                                  * phases.loc["infer", "seconds"],
                                "interpretation": "基準敏感度；非因果歸屬，保留負值"})
    save("device_baseline_sensitivity", sensitivity)

    f4 = ROOT / "results" / "20261030_095411_phase3_f4"
    for kind in ("offline", "live"):
        csv(f4 / f"{kind}.csv").to_csv(out / f"compression_{kind}.csv", index=False)
    f2 = ROOT / "results" / "20261029_235344_f2" / "f2_steps.csv"
    csv(f2).to_csv(out / "release_steps.csv", index=False)

    # 僅檢查固定樣本的欄位覆蓋，不把 assistant 時間戳當成請求抵達時間。
    import pyarrow.parquet as pq
    data = ROOT / "data/wildchat/data/train-00000-of-00014.parquet"
    pf = pq.ParquetFile(data)
    counts, conversations = Counter(), 0
    for batch in pf.iter_batches(batch_size=512, columns=["conversation"]):
        for row in batch.to_pylist():
            conversations += 1
            for m in row["conversation"] or []:
                counts[m.get("role"), m.get("timestamp") is not None] += 1
        if conversations >= 2048:
            break
    save("timestamp_coverage", [{"role": role, "timestamp_present": present, "messages": count,
                                 "sample_conversations": conversations}
                                for (role, present), count in sorted(counts.items())])
    checks.append({"check": "replay_117_pairs_have_equal_prompt_token_counts", "passed": True})
    save("checks", checks)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    t = pd.DataFrame(timing)
    for mode, label in (("recompute", "Recompute"), ("cold", "Cold restore")):
        g = t[(t.run == BASELINE) & (t["mode"] == mode)].sort_values("n")
        axes[0].plot(g.n, g.e2e_first_token_ms_median / 1000, "o-", label=label)
    axes[0].set(yscale="log", xlabel="Prefix tokens", ylabel="TTFT (s, log scale)",
                title="A. Matched baseline (5 reps per point)")
    axes[0].legend()
    h = pd.DataFrame(h1)
    for phase, label, marker in (("infer", "Inference", "o"), ("unloaded", "After unload", "x")):
        g = h[h.phase == phase].sort_values("run")
        axes[1].plot(range(len(g)), g.p50_ratio_to_idle, marker, label=label)
    axes[1].axhline(1, color="gray", lw=.8, ls="--")
    axes[1].set_xticks(range(4), ["00:03\nmax_rec", "00:11\nwire=0", "09:43\nmax_rec", "09:47\nwire=0"])
    axes[1].set(ylabel="Victim touch p50 / own idle", title="B. Individual H1 runs (no wiring average)")
    axes[1].legend()
    r = pd.DataFrame(replay).query("config == 'on'")
    cols = ["gpu_to_cpu_bytes", "cpu_to_gpu_bytes", "secondary_logical_write_bytes", "secondary_logical_read_bytes"]
    values = r[cols].sum().to_numpy() / 2**20
    axes[2].bar(range(4), values, color=["#355c7d", "#8eafba", "#355c7d", "#8eafba"])
    for i, value in enumerate(values):
        axes[2].text(i, value + 80, f"{value:.0f}", ha="center")
    axes[2].set_xticks(range(4), ["GPU to\nCPU", "CPU to\nGPU", "fs logical\nwrite", "fs logical\nread"])
    axes[2].set(ylabel="MiB", ylim=(0, 4700), title="C. Logical transfer counters (not device I/O)")
    fig.savefig(out / "evidence.png", dpi=160)
    plt.close(fig)
    source(__file__)
    metadata = {"timestamp": now.isoformat(), "run_kind": "offline_existing_data_analysis",
                "measurement_methodology_changed": False,
                "timing_filter": "run_class=formal; validity=valid; prep_ok=true",
                "h1_criterion": "沿用原判定；p50 僅列輔助數據，未替換 p99 門檻",
                "counter_semantics": {"tiering_bytes": "邏輯傳輸量；可能包含檔案去重，並非裝置 I/O",
                                      "fs_store_bytes": "磁碟占用量 gauge 的差值",
                                      "swapout_bytes": "Mach 頁數乘頁面大小，並非 NAND 寫入量"},
                "wildchat_sample": {"path": str(data), "size": data.stat().st_size,
                                    "conversations": conversations, "selection": "檔案前 2048 筆"},
                "source_sha256": sources}
    (out / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(out)
    print(f"timing_groups={len(timing)}; h1_phases={len(h1)}; replay_pairs={len(paired)}")


if __name__ == "__main__":
    main()
