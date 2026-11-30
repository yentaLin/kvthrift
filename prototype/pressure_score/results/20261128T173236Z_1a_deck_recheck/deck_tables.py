"""Updated 1a deck tables (current labels, cut at the safety stop) as PNG images, plus the
ablation chart (all signals minus one) recomputed under the same labels.

    cd prototype && ../.venv/bin/python <this file> <deck_recheck_dir>

Reads the CSVs written by deck_recompute.py in <deck_recheck_dir>; writes <dir>/deck_tables/.
"""
import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.getcwd())
from pressure_score import dataset  # noqa: E402
from pressure_score.analyze import Study  # noqa: E402
from pressure_score.features import GROUPS  # noqa: E402

src = sys.argv[1]
out = os.path.join(src, "deck_tables")
os.makedirs(out, exist_ok=True)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
INK, MUTED, RULE, BG = (29, 33, 40), (95, 107, 120), (222, 222, 222), (255, 255, 255)
S = 2  # pixel scale


def render(path, title, header, rows, widths, align, bold_rows=(), note=None):
    """rows: list of lists of str; a cell may hold '\n' for a second line."""
    f, fb, ft, fn = (ImageFont.truetype(FONT, 22 * S), ImageFont.truetype(BOLD, 22 * S),
                     ImageFont.truetype(BOLD, 34 * S), ImageFont.truetype(FONT, 17 * S))
    pad_x, line_h, row_pad = 20 * S, 32 * S, 18 * S
    width = sum(widths) * S + 2 * pad_x
    heights = [max(c.count("\n") + 1 for c in r) * line_h + 2 * row_pad for r in rows]
    top = 30 * S + (60 * S if title else 0)
    head_h = line_h + 2 * row_pad
    note_h = (note.count("\n") + 1) * 26 * S + 30 * S if note else 20 * S
    img = Image.new("RGB", (width, top + head_h + sum(heights) + note_h), BG)
    d = ImageDraw.Draw(img)
    if title:
        d.text((pad_x, 24 * S), title, font=ft, fill=INK)

    def cells(y, values, font, color):
        x = pad_x
        for v, w, al in zip(values, widths, align):
            for k, line in enumerate(v.split("\n")):
                tw = d.textlength(line, font=font)
                tx = x + w * S - tw - 10 * S if al == "r" else x
                d.text((tx, y + row_pad + k * line_h), line, font=font, fill=color)
            x += w * S

    cells(top, header, fb, INK)
    y = top + head_h
    d.line([(pad_x, y), (width - pad_x, y)], fill=(170, 170, 170), width=2 * S)
    for i, (r, h) in enumerate(zip(rows, heights)):
        cells(y, r, fb if i in bold_rows else f, INK)
        y += h
        d.line([(pad_x, y), (width - pad_x, y)], fill=RULE, width=S)
    if note:
        d.multiline_text((pad_x, y + 16 * S), note, font=fn, fill=MUTED, spacing=8 * S)
    img.save(path)
    print("wrote", os.path.basename(path))


pct = lambda x: f"{x * 100:.1f}%"
auc = lambda x: f"{x:.3f}"
NOTE = ("Labels cut at each run's safety stop (28 onsets in 40 runs). Held out by pressure shape;\n"
        "thresholds set for 5% false alarms on the training shapes. False-alarm rate is on the held-out shape.")

# slide 6: workloads
w = pd.read_csv(os.path.join(src, "workload.csv")).query("labels == 'new'").set_index("shape")
wl = [("Ramp", "ramp", "Allocate memory in batches over 50 s,\nthen hold for 10 s.",
       "Which signals respond first as available memory\nfalls? Can they warn at least 2 s before a slowdown?"),
      ("Sawtooth", "saw", "Increase memory load over 25 s, release\nit all, then wait 5 s before repeating.",
       "Does the warning score fall when pressure subsides\nand rise in time for the next slowdown?"),
      ("Step", "step", "Start all memory workers at once and\nhold the load.",
       "How much warning time is available when memory\ndemand rises abruptly and stays high?"),
      ("Burst", "burst", "Apply a sudden 6 s memory load every\n20 s.",
       "Can the signals warn in time when pressure\nspikes briefly?"),
      ("CPU-only control", "cpu", "Run one CPU stress worker.",
       "Can CPU load alone slow the test application\nor trigger a memory-pressure alarm?"),
      ("Idle control", "none", "Run the test application and monitor\nwithout an external load.",
       "How much does latency fluctuate at baseline,\nand how often do alarms fire?")]
rows = [[n, how, what, str(int(w.loc[k, "runs"])), str(int(w.loc[k, "events"]))] for n, k, how, what in wl]
rows.append(["Total", "", "", str(int(w["runs"].sum())), str(int(w["events"].sum()))])
render(os.path.join(out, "slide06_workloads.png"), None,
       ["Workload", "How we apply load", "What we want to learn", "Runs analyzed", "Slowdown events"],
       rows, [210, 430, 560, 170, 200], "lllrr", bold_rows=(len(rows) - 1,),
       note="Slowdown events after a run's safety stop are not counted (ramp 9 → 8, burst 8 → 6).")

# slide 13: single signals
names = {"avail": "Available memory (avail)", "free": "Free memory (free)", "swap_used": "Swap used",
         "comp_ratio": "Compression ratio", "pagein": "Page-in rate", "swapin": "Swap-in rate",
         "compressor": "Compressor RAM share", "compress": "Compression rate", "decompress": "Decompression rate",
         "swapout": "Swap-out rate", "level": "macOS pressure level"}
sg = pd.read_csv(os.path.join(src, "single.csv")).query("labels == 'new'")
base = sg[sg.model == "old score (original)"].iloc[0]
sg = sg[sg.model != "old score (original)"].sort_values(["flagged", "auc"], ascending=False)
rows = [[names[r.model], f"{r.flagged}/{r.events} ({pct(r.early_recall)})", pct(r.false_alarm), auc(r.auc)]
        for r in sg.itertuples()]
rows.append(["Original pressure score (baseline)", f"{base.flagged}/{base.events} ({pct(base.early_recall)})",
             pct(base.false_alarm), auc(base.auc)])
render(os.path.join(out, "slide13_single_signals.png"), "Exp 1a — Single Signal Results",
       ["Signal", "Slowdowns flagged 2 s early", "False-alarm rate", "ROC AUC"], rows,
       [520, 380, 260, 220], "lrrr", bold_rows=(0,), note=NOTE)

# slide 14: combined
cb = pd.read_csv(os.path.join(src, "combined.csv")).query("labels == 'new'").reset_index(drop=True)
label = {"avail only": "avail only", "combined (nested validation)": "Combined signals (nested validation)",
         "all 11 signals (logistic)": "All 11 signals (logistic regression)",
         "avail+swap_used+free+swapout (deck's full-data pick)":
             "avail + swap_used + free + swapout\n(previous full-dataset pick)",
         "all 11 signals (trees)": "All 11 signals (tree model)"}
rows = []
for r in cb.itertuples():
    name = label.get(r.model) or ("avail + free + compressor\n(selected on the full dataset; optimistic)"
                                  if r.model.endswith("avail+free+compressor") else r.model)
    rows.append([name, f"{r.flagged}/{r.events} ({pct(r.early_recall)})", pct(r.false_alarm), auc(r.auc)])
render(os.path.join(out, "slide14_combined.png"), "Exp 1a — Combined Signal Results",
       ["Model", "Slowdowns flagged 2 s early", "False-alarm rate", "ROC AUC"], rows,
       [560, 380, 260, 220], "lrrr", bold_rows=(1,), note=NOTE)

# slide 16: avail by shape
sh = pd.read_csv(os.path.join(src, "avail_by_shape.csv")).query("labels == 'new'").set_index("model")
av = sg[sg.model == "avail"].iloc[0]
rows = [[n, f"{int(sh.loc[k, 'flagged'])}/{int(sh.loc[k, 'events'])}", pct(sh.loc[k, "false_alarm"]), auc(sh.loc[k, "auc"])]
        for n, k in [("Ramp — gradual increase", "avail, ramp"), ("Sawtooth — repeated increases\nand releases", "avail, saw"),
                     ("Step — sudden, sustained increase", "avail, step"), ("Burst — short spikes", "avail, burst")]]
rows.append(["Overall, including controls", f"{av.flagged}/{av.events}", pct(av.false_alarm), auc(av.auc)])
render(os.path.join(out, "slide16_avail_by_shape.png"), "More details about exp 1a — avail by pressure pattern",
       ["Pressure pattern", "Slowdowns flagged 2 s early", "False-alarm rate", "ROC AUC"], rows,
       [500, 380, 260, 220], "lrrr", bold_rows=(len(rows) - 1,), note=NOTE)

# slide 17: avail features
fe = pd.read_csv(os.path.join(src, "avail_features.csv")).query("labels == 'new'")
lab = {"current value": "Current value with a single threshold", "1 s change": "Change over the previous 1 s only",
       "3 s change": "Change over the previous 3 s only", "current + 1 s change": "Current value + 1 s change",
       "current + 1 s + 3 s (avail only)": "Current value + 1 s and 3 s changes\n(the avail model above)"}
rows = [[lab[r.model], f"{r.flagged}/{r.events}", pct(r.false_alarm)] for r in fe.itertuples()]
render(os.path.join(out, "slide17_avail_features.png"), "More details about exp 1a — avail features",
       ["avail features", "Slowdowns flagged 2 s early", "False-alarm rate"], rows,
       [640, 380, 260], "lrr", note=NOTE)

# slide 15: all signals minus one, recomputed with the cut labels
a = SimpleNamespace(horizon=3.0, lead=2.0, fa=0.05, far=10.0)
rows_, _ = dataset.load_runs(["pressure_score/results"], include_invalid=False, k=5.0, harm="abs", abs_us=1000.0)
st = Study.from_rows(rows_, a)
groups = list(GROUPS)
full = st.run(groups)[2]
abl = pd.DataFrame([{"dropped": g, **(m := st.run([x for x in groups if x != g])[2]),
                     "drop_early_recall": full["early_recall"] - m["early_recall"]} for g in groups])
abl.to_csv(os.path.join(out, "slide15_ablation.csv"), index=False)
abl = abl.sort_values("drop_early_recall")
fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
ax.barh(abl["dropped"], abl["drop_early_recall"], color="#3A6EA5", height=0.75)
ax.axvline(0, color="#555555", lw=0.8)
ax.set_xlabel("early recall lost when the signal is removed (1 onset = 0.036)")
ax.set_title(f"B. all signals minus one  (all 11: {round(full['early_recall'] * full['events'])}/{full['events']} flagged, "
             f"{full['false_alarm'] * 100:.1f}% false alarms)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(out, "slide15_ablation.png"))
print("wrote slide15_ablation.png")
print(abl[["dropped", "early_recall", "false_alarm", "drop_early_recall"]].round(3).to_string(index=False))
