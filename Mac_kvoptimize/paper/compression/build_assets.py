#!/usr/bin/env python3
"""Rebuild paper assets from frozen F4 CSVs; no model or pressure execution."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

from reportlab.pdfgen import canvas
from reportlab import __file__ as reportlab_file
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


ROOT = Path(__file__).resolve().parent
GIB = 2**30
MIB = 2**20
NAMES = {"kv_fp16": "FP16", "kv_q8": "8-bit", "random": "Random"}
PAYLOADS = list(NAMES)
CODECS = ["lz4", "lzfse", "zlib"]


def read_csv(name):
    with (ROOT / "data" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(name, text):
    (ROOT / "tables" / name).write_text(text, encoding="utf-8")


def make_tables(offline, live):
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Page-wise lossless compression of one KV instance and a random control. Savings are relative to each payload's own size; unchanged is the fraction of pages that do not shrink.}",
        r"\label{tab:kv-lossless}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Payload & Codec & Factor & Saved & Unchanged \\",
        r"\midrule",
    ]
    for payload in PAYLOADS:
        if payload != PAYLOADS[0]:
            lines.append(r"\midrule")
        for row in [r for r in offline if r["payload"] == payload]:
            lines.append(
                f"{NAMES[payload]} & {row['algorithm'].upper()} & "
                f"{float(row['ratio']):.3f}$\\times$ & "
                f"{100 * float(row['saved_frac']):.2f}\\% & "
                f"{100 * float(row['incompressible_frac']):.2f}\\% \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_table("offline.tex", "\n".join(lines) + "\n")

    sizes = {r["payload"]: int(r["bytes"]) for r in offline}
    base = sizes["kv_fp16"]
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Serialized KV payload sizes before lossless compression. The 8-bit payload includes quantization scales and biases; this is a lossy-format size comparison, not a quality or peak-memory result.}",
        r"\label{tab:kv-sizes}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"KV format & MiB & Relative & Saved \\",
        r"\midrule",
    ]
    for payload in ["kv_fp16", "kv_q8"]:
        fraction = sizes[payload] / base
        lines.append(
            f"{NAMES[payload]} & {sizes[payload] / MIB:.0f} & "
            f"{100 * fraction:.3f}\\% & {100 * (1 - fraction):.3f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_table("sizes.tex", "\n".join(lines) + "\n")

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Exploratory pressure windows in execution order. All quantities are system-wide net changes or counter deltas over each window. Ratios are not attributable to the holder alone. Swapout and device writes are different counters and must not be added together.}",
        r"\label{tab:kv-live}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Payload & $\Delta U$ (GiB) & $\Delta C$ (GiB) & $\Delta U/\Delta C$ & Swapout (MiB) & Writes (MiB) & Window (s) \\",
        r"\midrule",
    ]
    for row in live:
        lines.append(
            f"{NAMES[row['payload']]} & "
            f"{int(row['uncompressed_pages_delta']) * 16384 / GIB:.3f} & "
            f"{int(row['compressor_pages_delta']) * 16384 / GIB:.3f} & "
            f"{float(row['live_ratio']):.3f} & "
            f"{int(row['swapout_bytes']) / MIB:.2f} & "
            f"{int(row['disk_write_bytes']) / MIB:.2f} & "
            f"{float(row['seconds']):.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    write_table("live.tex", "\n".join(lines) + "\n")


def draw_figure(offline):
    """Vector bar chart with explicit baselines; labels stay readable at paper width."""
    path = ROOT / "output" / "pdf" / "kv_compression.pdf"
    font_dir = Path(reportlab_file).parent / "fonts"
    pdfmetrics.registerFont(TTFont("PaperSans", str(font_dir / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("PaperSansBold", str(font_dir / "VeraBd.ttf")))
    c = canvas.Canvas(str(path), pagesize=(504, 213))
    c.setTitle("KV-cache compressibility: page-wise lossless savings and raw payload sizes")
    c.setAuthor("KV profiling experiment")
    ink = "#182D3A"
    muted = "#52626D"
    grid = "#DFE5E9"
    palette = {"lz4": "#2D637F", "lzfse": "#459EAA", "zlib": "#B87834"}

    def label(x, y, value, size=8, color=ink, align="left", bold=False):
        c.setFillColor(color)
        c.setFont("PaperSansBold" if bold else "PaperSans", size)
        if align == "right":
            c.drawRightString(x, y, value)
        elif align == "center":
            c.drawCentredString(x, y, value)
        else:
            c.drawString(x, y, value)

    label(5, 198, "(a) Page-wise lossless compression", size=10, bold=True)
    label(326, 198, "(b) Raw KV payload", size=10, bold=True)
    label(5, 184, "Saving relative to each payload's own size", size=7.5, color=muted)
    label(326, 184, "Before lossless compression", size=7.5, color=muted)

    x0, x1, y0, y1 = 65, 287, 30, 163
    for tick in range(0, 9, 2):
        x = x0 + (x1 - x0) * tick / 8
        c.setStrokeColor(grid)
        c.setLineWidth(0.4)
        c.line(x, y0, x, y1)
        label(x, 18, f"{tick}%", size=7, align="center", color=muted)
    legend_x = 65
    for codec in CODECS:
        c.setFillColor(palette[codec])
        c.rect(legend_x, 169, 7, 6, fill=1, stroke=0)
        label(legend_x + 10, 168, codec.upper(), size=7)
        legend_x += 67

    by_key = {(r["payload"], r["algorithm"]): r for r in offline}
    for group, payload in enumerate(PAYLOADS):
        center = 143 - group * 44
        label(57, center - 2, NAMES[payload], align="right")
        for codec_i, codec in enumerate(CODECS):
            saving = 100 * float(by_key[(payload, codec)]["saved_frac"])
            y = center + 10 - codec_i * 11
            width = (x1 - x0) * saving / 8
            c.setFillColor(palette[codec])
            c.rect(x0, y - 3, width, 7, fill=1, stroke=0)
            label(x0 + width + 3, y - 2, f"{saving:.2f}", size=7)

    rx0, rx1, ry0, ry1 = 369, 492, 64, 163
    for tick in [0, 128, 256]:
        x = rx0 + (rx1 - rx0) * tick / 256
        c.setStrokeColor(grid)
        c.line(x, ry0, x, ry1)
        label(x, 52, str(tick), size=7, align="center", color=muted)
    label((rx0 + rx1) / 2, 38, "Serialized size (MiB)", size=7.5, align="center")
    for payload, y, color in [("kv_fp16", 139, "#2D637F"), ("kv_q8", 94, "#459EAA")]:
        size = int(by_key[(payload, "lz4")]["bytes"]) / MIB
        label(363, y + 3, NAMES[payload], size=8, align="right")
        width = (rx1 - rx0) * size / 256
        c.setFillColor(color)
        c.rect(rx0, y, width, 16, fill=1, stroke=0)
        label(rx0 + width - 4, y + 4, f"{size:.0f}", size=8, color="#FFFFFF", align="right", bold=True)
    label(326, 18, "8-bit / FP16 = 53.125%", size=8, bold=True)
    c.showPage()
    c.save()


def verify(offline, live):
    assert len(offline) == 9 and len(live) == 3
    assert {int(r["bytes"]) for r in offline if r["payload"] == "kv_fp16"} == {268435456}
    assert {int(r["bytes"]) for r in offline if r["payload"] == "kv_q8"} == {142606336}
    rows = []
    for r in offline:
        size = int(r["bytes"])
        assert int(r["pages"]) * 16384 == size
        stored = round(size / float(r["ratio"]))
        assert math.isclose(float(r["saved_frac"]), 1 - stored / size, abs_tol=1e-12)
        assert float(r["half_or_better_frac"]) == 0
        rows.append({"payload": r["payload"], "codec": r["algorithm"], "input_bytes": size,
                     "accounted_stored_bytes": stored, "saved_percent": 100 * float(r["saved_frac"])})
    for r in live:
        assert math.isclose(float(r["live_ratio"]),
                            int(r["uncompressed_pages_delta"]) / int(r["compressor_pages_delta"]),
                            rel_tol=1e-12)

    # Reproduce the per-process snapshots used in the appendix.
    holder = read_csv("holder_kv_fp16.csv")
    pressure = read_csv("pressure_kv_fp16.csv")
    start = int(pressure[0]["t_ns"])
    held = [r for r in holder if r["state"] == "hold"]
    before = [r for r in held if int(r["t_ns"]) <= start][-1]
    after = held[-1]
    assert int(before["compressed_bytes"]) == 0
    assert int(after["compressed_bytes"]) == 2412183552
    assert int(after["internal_bytes"]) == 15597568
    assert int(after["compressor_pages"]) - int(before["compressor_pages"]) == int(live[0]["compressor_pages_delta"])
    assert int(after["uncompressed_in_compressor_pages"]) - int(before["uncompressed_in_compressor_pages"]) == int(live[0]["uncompressed_pages_delta"])

    sources = json.loads((ROOT / "evidence" / "manifest.json").read_text())
    for entry in sources["files"]:
        actual = hashlib.sha256((ROOT / entry["bundle_path"]).read_bytes()).hexdigest()
        assert actual == entry["sha256"], entry["bundle_path"]

    # Structural checks supplement, but do not replace, a real TeX compilation.
    tex_files = list(ROOT.glob("*.tex")) + list((ROOT / "tables").glob("*.tex"))
    labels, refs, citations = set(), set(), set()
    bib = (ROOT / "references.bib").read_text()
    for path in tex_files:
        source = "\n".join(line for line in path.read_text().splitlines() if not line.startswith("%"))
        stack = []
        for action, env in re.findall(r"\\(begin|end)\{([^}]+)\}", source):
            if action == "begin":
                stack.append(env)
            else:
                assert stack and stack.pop() == env, str(path)
        assert not stack, str(path)
        labels.update(re.findall(r"\\label\{([^}]+)\}", source))
        refs.update(re.findall(r"\\ref\{([^}]+)\}", source))
        for group in re.findall(r"\\cite\{([^}]+)\}", source):
            citations.update(group.split(","))
        for target in re.findall(r"\\input\{([^}]+)\}", source):
            assert (ROOT / (target + ".tex")).is_file(), target
        for target in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source):
            assert (ROOT / target).is_file(), target
    assert refs <= labels, refs - labels
    assert len(re.findall(r"\\label\{([^}]+)\}", "\n".join(p.read_text() for p in tex_files))) == len(labels)
    assert citations <= set(re.findall(r"@\w+\{([^,]+),", bib))
    result = {
        "offline_pairs": 9, "live_conditions": 3, "independent_inputs": 1,
        "q8_relative_size": 142606336 / 268435456,
        "offline": rows,
        "fp16_holder_before": before, "fp16_holder_after": after,
        "all_bundled_source_hashes_match": True,
        "latex_structural_checks_pass": True,
        "latex_compiled": False,
        "latex_compile_note": "No local LaTeX engine; compile main.tex in Overleaf with pdfLaTeX.",
        "pdf_visual_review": "Recorded separately in visual_review.json after raster inspection.",
    }
    (ROOT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "output" / "pdf").mkdir(parents=True, exist_ok=True)
    offline, live = read_csv("offline.csv"), read_csv("live.csv")
    make_tables(offline, live)
    draw_figure(offline)
    verify(offline, live)
    print("已產生三張表與向量圖；數值、來源雜湊和 LaTeX 結構檢查通過。")


if __name__ == "__main__":
    main()
