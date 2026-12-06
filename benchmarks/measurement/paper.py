"""Paper figures for one run directory (separate from the diagnostic report).

    uv run python -m benchmarks.measurement.paper results/<run_dir> [--width single|double|both]
                                                      [--yscale log|linear|both]

Writes paper_figures/ inside the run directory (source files are never modified):
  latency_<width>_<yscale>.{pdf,png}   time to first generated token vs prefix length
  memory_<width>.{pdf,png}             operations, process footprint, system compressor,
                                       memory pressure on one aligned time axis
  captions.md                          captions + validity table, ready to paste
Widths are layout presets (single ~3.25 in, double ~6.75 in), not an official venue
specification. PNG at 300 dpi, PDF vector with embedded TrueType fonts.

Only rows with validity == valid and prep_ok are plotted. Missing data is never drawn
as zero. Fit curves (benchmarks.measurement.cost_model) are drawn only when a condition has
enough distinct N and no blocking flag; measured points and fits use different marks.
Forced runs are labelled EXPLORATORY in every figure and caption.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

from benchmarks.measurement import cost_model as cm
from benchmarks.measurement import report as rep

# Fixed per-condition identity (color follows the entity, never its rank).
COND = {
    "recompute": ("Recompute", rep.SERIES[0], "o"),
    "recompute_postpurge": ("Recompute after global purge", rep.SERIES[1], "s"),
    "warm": ("Warm restore", rep.SERIES[2], "^"),
    "cold": ("Restore after global purge", rep.SERIES[3], "D"),
}
ORDER = ["recompute", "recompute_postpurge", "warm", "cold"]
WIDTHS = {"single": 3.25, "double": 6.75}
METRIC = "e2e_first_token_ms"
PAPER_RC = {
    "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.minor.visible": False, "ytick.minor.visible": False,
    "axes.grid": True, "axes.grid.which": "major", "grid.linewidth": 0.4,
    "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
}


def _save(fig, out: Path, stem: str) -> list[str]:
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return [f"{stem}.pdf", f"{stem}.png"]


def _exploratory_mark(ax, meta):
    if rep.exploratory(meta):
        ax.text(0.99, 0.02, "EXPLORATORY", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, fontweight="bold", color=rep.STATUS["invalid"])


def fits_for(rows):
    """Fit e2e per condition with the cost-model code; keep only usable fits."""
    out = {}
    for mode in ORDER:
        ok = rows[(rows["mode"] == mode) & rows.usable]
        if ok.empty:
            continue
        form = cm._form(mode)
        res = cm.fit(ok.n, ok[METRIC], form)
        if res["status"] != "ok":
            out[mode] = {"drawn": False, "reason": res["reason"]}
            continue
        lo, hi = min(res["distinct_n"]), max(res["distinct_n"])
        flags = cm.flags_for(res, form, lo, hi)
        blocking = [f for f in flags if not f.startswith("note:")]
        out[mode] = {"drawn": not blocking, "coef": res["coef"], "range": [lo, hi],
                     "form": form, "r2": res["r2"], "flags": flags,
                     "reason": "; ".join(blocking) if blocking else ""}
    return out


def fig_latency(rows, meta, fits, width, yscale, out):
    w = WIDTHS[width]
    fig, ax = plt.subplots(figsize=(w, 2.3 if width == "single" else 2.6))
    ns = sorted(rows.n.unique())
    present = [m for m in ORDER if m in set(rows["mode"])]
    dodge = {m: 2 ** (0.07 * (i - (len(present) - 1) / 2)) for i, m in enumerate(present)}
    for mode in present:
        label, color, marker = COND[mode]
        ok = rows[(rows["mode"] == mode) & rows.usable]
        if ok.empty:
            continue
        x = ok.n * dodge[mode]
        ax.scatter(x, ok[METRIC], s=10, marker=marker, color=color, alpha=0.75,
                   edgecolor="none", zorder=3, label=label)
        med = ok.groupby("n")[METRIC].median()
        half = 2 ** 0.05
        ax.hlines(med.values, med.index * dodge[mode] / half, med.index * dodge[mode] * half,
                  color=color, lw=1.4, zorder=4)
        f = fits.get(mode)
        if f and f["drawn"]:
            g = np.geomspace(f["range"][0], f["range"][1], 200)
            ax.plot(g, np.polyval(f["coef"][::-1], g), color=color, lw=0.9, ls="--", zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlim(min(ns) / 1.6, max(ns) * 1.6)
    ax.set_xlabel("Prefix length (tokens)")
    ax.set_ylabel("Time to first generated\ntoken (ms)" if width == "single"
                  else "Time to first generated token (ms)")
    if yscale == "log":
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        subs = (1.0,) if np.log10(hi / lo) >= 1.5 else (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    else:
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.3", lw=1.4))
    labels.append("Median")
    if any(f.get("drawn") for f in fits.values()):
        handles.append(plt.Line2D([], [], color="0.3", lw=0.9, ls="--"))
        labels.append("Fit (measured range)")
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=2 if width == "single" else 5, frameon=False, handletextpad=0.3,
              columnspacing=0.9, borderaxespad=0.1)
    missing = [COND[m][0] for m in present if not rows[(rows["mode"] == m) & rows.usable].shape[0]]
    if missing:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.6 if yscale == "log" else hi * 1.25)
        ax.text(0.01, 0.98, "No valid samples:\n" + ", ".join(missing), transform=ax.transAxes,
                ha="left", va="top", fontsize=6, color=rep.STATUS["invalid"], linespacing=1.2)
    _exploratory_mark(ax, meta)
    return _save(fig, out, f"latency_{width}_{yscale}")


def fig_memory(rows, samples, meta, width, out):
    w = WIDTHS[width]
    h = 3.6 if width == "single" else 3.2
    fig, axes = plt.subplots(4, 1, figsize=(w, h), sharex=True,
                             gridspec_kw={"height_ratios": [0.9, 1.3, 1.0, 0.6], "hspace": 0.18})
    ax_op, ax_fp, ax_cp, ax_pr = axes
    t00 = samples["t_ns"].min()
    t = (samples["t_ns"] - t00) / 1e9
    page = meta.get("page_size", 16384)
    gib = 2**30
    present = [m for m in ORDER if m in set(rows["mode"])]
    min_w = (t.max() - t.min()) * 0.004  # minimum drawn width so short operations stay visible

    load = meta.get("model_load_window_ns")
    for ax in axes:
        if load:
            ax.axvspan((load[0] - t00) / 1e9, (load[1] - t00) / 1e9, color="0.85", lw=0, zorder=0)
        ax.grid(axis="x", visible=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # Operations raster: one lane per condition, one bar per measured row.
    for lane, mode in enumerate(present):
        label, color, _ = COND[mode]
        sub = rows[rows["mode"] == mode]
        for i, (_, r) in enumerate(sub.iterrows()):
            s, e = (r.t0_ns - t00) / 1e9, (r.t_end_ns - t00) / 1e9
            ax_op.barh(lane, max(e - s, min_w), left=s, height=0.7, color=color, lw=0,
                       label=label if i == 0 else None)
    ax_op.set_yticks([])
    ax_op.set_ylim(-0.6, len(present) - 0.4)
    ax_op.invert_yaxis()
    ax_op.grid(False)
    ax_op.set_ylabel("Operations", fontsize=7)
    handles, labels = ax_op.get_legend_handles_labels()
    if load:
        handles.append(plt.Rectangle((0, 0), 1, 1, color="0.85"))
        labels.append("Model load")
    ax_op.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                 ncol=2 if width == "single" else 5, frameon=False, fontsize=6,
                 handlelength=1.0, handletextpad=0.3, columnspacing=0.8)

    # Process: footprint (continuous) and MLX per-row peak (discrete markers, not summed).
    if "pid_footprint" in samples and (samples["pid_footprint"] >= 0).any():
        ax_fp.plot(t, samples["pid_footprint"] / gib, color=rep.INK, lw=0.9,
                   label="Process footprint (sampled)")
    else:
        ax_fp.text(0.02, 0.5, "process footprint not recorded in this run",
                   transform=ax_fp.transAxes, fontsize=6, color=rep.STATUS["invalid"])
    if "mlx_peak_bytes" in rows:
        ax_fp.scatter((rows.t_end_ns - t00) / 1e9, rows.mlx_peak_bytes / gib, s=6, marker="_",
                      color=rep.SERIES[6] if len(rep.SERIES) > 6 else "#6250d6", lw=1,
                      label="MLX peak (per row)", zorder=3)
    ax_fp.set_ylabel("GiB", fontsize=7)
    tops = [samples[c].max() for c in ("pid_footprint",) if c in samples and (samples[c] >= 0).any()]
    tops += [rows["mlx_peak_bytes"].max()] if "mlx_peak_bytes" in rows else []
    ax_fp.set_ylim(0, (max(tops) / gib * 1.35) if tops else 1)
    if ax_fp.get_legend_handles_labels()[0]:
        ax_fp.legend(loc="lower right", frameon=False, fontsize=6, handletextpad=0.3)

    ax_cp.plot(t, samples["compressor_pages"] * page / gib, color=rep.SERIES[0], lw=0.9)
    ax_cp.set_ylabel("GiB", fontsize=7)
    ax_cp.set_ylim(0, samples["compressor_pages"].max() * page / gib * 1.35)

    ax_pr.step(t, samples["pressure_level"], where="post", color=rep.INK, lw=0.9)
    ax_pr.set_yticks([1, 2, 4], ["normal", "warning", "critical"], fontsize=6)
    ax_pr.set_ylim(0.6, 5.6)
    for ax, txt in ((ax_fp, "Process: benchmark footprint"),
                    (ax_cp, "System: compressor occupancy"),
                    (ax_pr, "System: memory pressure level")):
        ax.text(0.01, 0.97, txt, transform=ax.transAxes, fontsize=6.5, fontweight="bold",
                va="top", ha="left", color=rep.INK2)
    ax_pr.set_xlabel("Time since sampling start (s)")
    for ax in (ax_fp, ax_cp):
        ax.tick_params(labelbottom=False)
    _exploratory_mark(ax_pr, meta)
    fig.align_ylabels(axes)
    return _save(fig, out, f"memory_{width}")


def swap_summary(samples):
    sin = int(samples["swapins"].max() - samples["swapins"].min())
    sout = int(samples["swapouts"].max() - samples["swapouts"].min())
    used = samples["swap_used"]
    return sin, sout, int(used.min()), int(used.max())


def write_captions(run, rows, samples, meta, fits, files):
    ex = rep.exploratory(meta)
    ns = sorted(int(n) for n in rows.n.unique())
    present = [m for m in ORDER if m in set(rows["mode"])]
    ref = meta.get("reference", {})
    kv = sorted({v.get("kv_dtype", "?").replace("mlx.core.", "") for v in ref.values()})
    q = meta.get("config", {}).get("quantization") or {}
    dev = meta.get("device_info", {})
    mem_gb = int(dev.get("memory_size", 0)) / 2**30 if dev.get("memory_size") else None
    setup = (f"{meta.get('model')} (snapshot {Path(meta.get('snapshot', '')).name[:8]}), "
             f"{q.get('bits', '?')}-bit weights (group size {q.get('group_size', '?')}), "
             f"{'/'.join(kv)} KV cache; {dev.get('device_name', '?')}"
             f"{f', {mem_gb:.0f} GB unified memory' if mem_gb else ''}, macOS {meta.get('macos')}; "
             f"MLX {meta.get('mlx')}, mlx_lm {meta.get('mlx_lm')}; "
             f"{meta.get('reps')} timed repetitions per condition and length after "
             f"{meta.get('warmup')} warmup, conditions interleaved within each repetition.")
    drawn = [COND[m][0] for m in present if fits.get(m, {}).get("drawn")]
    fit_txt = (f"Dashed lines: least-squares fits over the measured range only ({', '.join(drawn)}); "
               "recompute a + bN + cN², restore d + eN. No extrapolation." if drawn else
               f"No fitted curves: {len(ns)} measured prefix length(s) "
               f"({', '.join(map(str, ns))}) are too few for a fit; the figure compares "
               "observations only and does not locate a restore/recompute crossover.")
    sin, sout, umin, umax = swap_summary(samples)
    swap_txt = (f"System swap-in and swap-out counters stayed at zero for the whole run "
                f"(swap used {umin / 2**20:.0f}–{umax / 2**20:.0f} MiB)." if sin == 0 and sout == 0
                else f"System swap activity was non-zero during the run ({sin} pages in, "
                     f"{sout} pages out); see the diagnostic report.")
    exp = ("**EXPLORATORY run (preflight failed, forced): not for conclusions.** " if ex else "")
    L = [f"# Figure captions — {run.name}", "",
         f"Files in `paper_figures/`: {', '.join(sorted(set(f.rsplit('.', 1)[0] for f in files)))} "
         "(each as .pdf and .png).", "",
         "## Latency figure (latency_*)", "",
         f"{exp}Time to first generated token versus prefix length. The metric is "
         "`e2e_first_token_ms`: from the start of KV restore or recompute until the first new "
         "token is available on the host, with the same two continuation tokens in every "
         "condition. Hollow markers: individual repetitions; filled markers: medians; only "
         "repetitions that passed validity checks are shown, and missing data is omitted "
         "rather than drawn as zero. *Warm restore* reads a KV file that is fully resident in "
         "the OS page cache (verified with mincore). *Restore after global purge* and "
         "*Recompute after global purge* run after `purge`, which drops the whole unified "
         "buffer cache, so resources other than the KV file (e.g. other file-backed pages) may "
         "also be cold. Latencies exclude the earlier cost of writing the KV file. "
         f"{fit_txt} Setup: {setup}", "",
         "## Memory timeline (memory_*)", "",
         f"{exp}Top: measured operations per condition (short operations drawn at a minimum "
         "visible width). Process: footprint of the benchmark process (phys_footprint, includes "
         "MLX/Metal buffers) sampled at 10 Hz; short horizontal marks are the MLX allocator "
         "peak of each measured row (one value per row, not a continuous signal, not added to "
         "the footprint). Compressor: system-wide memory held by the macOS compressor. "
         "Pressure: kern.memorystatus_vm_pressure_level. Shaded: model load. Gaps between "
         "operations are untimed work: the reference pass and warmup before the first "
         "operation, and purge, warm-up reads and residency checks between operations. "
         f"{swap_txt} System metrics are system-wide and are not attributed to any process; "
         "this figure does not show that other applications were harmed. "
         f"Setup: {setup}", "",
         "## Valid samples (used / total) per prefix length", ""]
    body = []
    for m in present:
        line = [COND[m][0]]
        for n in ns:
            sub = rows[(rows["mode"] == m) & (rows.n == n)]
            line.append(f"{int(sub.usable.sum())}/{len(sub)}")
        body.append(line)
    L += rep.md_table(["Condition"] + [f"N={n}" for n in ns], body)
    excl = rows[~rows.usable]
    reasons = {}
    for _, r in excl.iterrows():
        rs = [x.split("=")[0] for x in str(r.get("invalid_reasons") or "").split(";") if x and x != "nan"]
        if not r["prep_ok"]:
            rs.append("preparation failed")
        for x in rs or ["unspecified"]:
            reasons[x] = reasons.get(x, 0) + 1
    L += ["", f"Excluded rows: {len(excl)} of {len(rows)}"
          + (f" ({', '.join(f'{k}: {v}' for k, v in reasons.items())})." if reasons else "."),
          "Exclusion rules: swap-in during the timed region, memory pressure not normal, "
          "battery power, incomplete monitoring coverage, or failed preparation (warm file not "
          "fully cached; cold file not fully evicted or purge failed).", "",
          f"With {meta.get('reps')} repetitions per point, tail latency (p90/p99) is not "
          "reported. Run class: " + str(meta.get("run_class")) + f"; run directory `{run.name}`."]
    (run / "paper_figures" / "captions.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--width", choices=["single", "double", "both"], default="both")
    ap.add_argument("--yscale", choices=["log", "linear", "both"], default="both")
    args = ap.parse_args(argv)
    run = args.run_dir.resolve()
    meta, _, rows, samples = rep.load(run)
    out = run / "paper_figures"
    out.mkdir(exist_ok=True)
    widths = ["single", "double"] if args.width == "both" else [args.width]
    scales = ["log", "linear"] if args.yscale == "both" else [args.yscale]
    fits = fits_for(rows)
    files = []
    with plt.rc_context(PAPER_RC):
        for w in widths:
            for s in scales:
                files += fig_latency(rows, meta, fits, w, s, out)
            if samples is not None:
                files += fig_memory(rows, samples, meta, w, out)
    write_captions(run, rows, samples, meta, fits, files)
    print(f"wrote {len(files)} files + captions.md to {out}")


if __name__ == "__main__":
    main()
