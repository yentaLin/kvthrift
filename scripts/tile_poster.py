"""Cut a one-page poster PDF into tiles for printing (vector, no rasterization).

Two modes:

  on small paper (when --paper is given): the poster is printed at --scale (default 100%), or at the
  largest scale that fits in --sheets sheets, and cut into
  as many crops as needed so that each crop fits on the sheet inside --margin-in; each crop is centred
  on its sheet with whitespace around it. The grid and the orientation (portrait or landscape) that use
  the fewest sheets are chosen automatically unless --rows / --cols are given.

  plain grid (no --paper): the poster is cut into --rows x --cols crops, each page the size of its crop.

--overlap-in adds a strip shared with the neighbouring crops (glue margin). Each sheet carries a small
label with its position, so the sheets can be assembled.

    uv run --with pypdf python scripts/tile_poster.py results/LLMSYS_Final_11_KVTHRIFT.pdf --paper tabloid
    uv run --with pypdf python scripts/tile_poster.py poster.pdf --paper tabloid --overlap-in 0.25
    uv run --with pypdf python scripts/tile_poster.py poster.pdf --paper tabloid --sheets 4 --overlap-in 0.25
    uv run --with pypdf python scripts/tile_poster.py poster.pdf --paper tabloid --scale 0.6
    uv run --with pypdf python scripts/tile_poster.py poster.pdf --rows 2 --cols 2

Writes <out>/<name>_r<row>c<col>.pdf (row 1 = top, col 1 = left) and <out>/<name>_tiles.pdf (all
sheets, one per page, in reading order). Default <out>: a <name>_tiles folder next to the input.
"""

import argparse
import math
import os

from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import (DecodedStreamObject, DictionaryObject, NameObject, RectangleObject)

PT_PER_IN = 72.0
PAPERS = {"tabloid": (11.0, 17.0), "letter": (8.5, 11.0), "legal": (8.5, 14.0),
          "a4": (8.27, 11.69), "a3": (11.69, 16.54)}


def tile_boxes(x0, y0, w, h, rows, cols, overlap):
    """(row, col, (left, bottom, right, top)) in PDF points; PDF y grows upward, row 1 is the top row."""
    tw, th = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            left = x0 + c * tw - (overlap if c > 0 else 0)
            right = x0 + (c + 1) * tw + (overlap if c < cols - 1 else 0)
            top = y0 + h - r * th + (overlap if r > 0 else 0)
            bottom = y0 + h - (r + 1) * th - (overlap if r < rows - 1 else 0)
            yield r + 1, c + 1, (left, bottom, right, top)


def grid_for(w, h, pw, ph, overlap, rows=None, cols=None):
    """Fewest crops of a w x h poster (points) that fit a pw x ph area at 100%, overlap included."""
    def need(total, avail, fixed):
        if fixed:
            return fixed
        n = 1
        while total / n + 2 * overlap * (n > 1) > avail + 1e-6:
            n += 1
        return n
    return need(h, ph, rows), need(w, pw, cols)


def label_page(pw, ph, text, x, y):
    """A blank page with one line of small grey text at (x, y), to merge onto a sheet."""
    page = PageObject.create_blank_page(width=pw, height=ph)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/FLbl"): font})})
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"q 0.45 g BT /FLbl 9 Tf {x:.2f} {y:.2f} Td ({safe}) Tj ET Q".encode())
    page[NameObject("/Contents")] = stream
    return page


def set_boxes(page, rect):
    page.mediabox = rect
    page.cropbox = rect
    page.trimbox = rect
    page.bleedbox = rect


def make_sheet(writer, src_page, box, paper, label, scale=1.0):
    """Add one sheet to writer: the page cropped to box. With paper=(w, h) in points, the crop is scaled by
    `scale` and placed in the centre of that sheet (content outside the crop is clipped); without, the page
    is the crop itself."""
    page = writer.add_page(src_page)
    left, bottom, right, top = box
    if paper is None:
        set_boxes(page, RectangleObject([left, bottom, right, top]))
        return page
    pw, ph = paper
    k = scale
    dx = (pw - (right - left) * k) / 2 - left * k
    dy = (ph - (top - bottom) * k) / 2 - bottom * k
    contents = page.get_contents()
    data = contents.get_data() if contents is not None else b""
    head = (f"q {k:.6f} 0 0 {k:.6f} {dx:.3f} {dy:.3f} cm "          # scale, then move the crop to the centre
            f"{left:.3f} {bottom:.3f} {right - left:.3f} {top - bottom:.3f} re W n\n").encode()   # clip to the crop
    stream = DecodedStreamObject()
    stream.set_data(head + data + b"\nQ")
    page[NameObject("/Contents")] = writer._add_object(stream)
    set_boxes(page, RectangleObject([0, 0, pw, ph]))
    if label:
        page.merge_page(label_page(pw, ph, label, left * k + dx, max(bottom * k + dy - 14, 6)))
    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", help="one-page poster PDF")
    ap.add_argument("--paper", default=None, help=f"sheet size: {', '.join(PAPERS)} or WxH in inches (e.g. 11x17)")
    ap.add_argument("--margin-in", type=float, default=0.4, help="unprintable margin on each side of the sheet")
    ap.add_argument("--scale", type=float, default=1.0, help="print scale with --paper (1 = full size)")
    ap.add_argument("--sheets", type=int, default=None,
                    help="with --paper: use at most this many sheets, at the largest scale that fits (max 100%%)")
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--cols", type=int, default=None)
    ap.add_argument("--overlap-in", type=float, default=0.0, help="strip shared with neighbouring crops (inches)")
    ap.add_argument("--no-labels", action="store_true", help="do not print the position label on each sheet")
    ap.add_argument("--out", default=None, help="output folder (default: <name>_tiles next to the input)")
    a = ap.parse_args()

    reader = PdfReader(a.pdf)
    if len(reader.pages) != 1:
        raise SystemExit(f"expected a one-page poster, found {len(reader.pages)} pages")
    src = reader.pages[0]
    box = src.cropbox
    x0, y0, w, h = float(box.left), float(box.bottom), float(box.width), float(box.height)
    overlap = a.overlap_in * PT_PER_IN

    paper, scale = None, 1.0
    if a.paper:
        key = a.paper.lower()
        sw, sh = PAPERS[key] if key in PAPERS else (float(v) for v in key.split("x"))
        m = a.margin_in * PT_PER_IN
        best = None
        for pw_in, ph_in in ((sw, sh), (sh, sw)):                  # portrait, then landscape
            pw_p, ph_p = pw_in * PT_PER_IN - 2 * m, ph_in * PT_PER_IN - 2 * m     # printable area
            if a.sheets:                                            # largest scale that fits in a.sheets sheets
                for rows in range(1, a.sheets + 1):
                    for cols in range(1, a.sheets // rows + 1):
                        k = min((pw_p - 2 * overlap * (cols > 1)) * cols / w,
                                (ph_p - 2 * overlap * (rows > 1)) * rows / h, 1.0)
                        cand = (-k, rows * cols, rows, cols, pw_in, ph_in, k)
                        best = cand if best is None or cand < best else best
            else:                                                   # fixed scale: fewest sheets
                k = a.scale
                rows, cols = grid_for(w * k, h * k, pw_p, ph_p, overlap, a.rows, a.cols)
                cand = (rows * cols, 0, rows, cols, pw_in, ph_in, k)
                best = cand if best is None or cand < best else best
        _, _, rows, cols, pw_in, ph_in, scale = best
        paper = (pw_in * PT_PER_IN, ph_in * PT_PER_IN)
        cw = w * scale / cols + 2 * overlap * (cols > 1)
        ch = h * scale / rows + 2 * overlap * (rows > 1)
        if cw > paper[0] - 2 * m + 1e-6 or ch > paper[1] - 2 * m + 1e-6:
            raise SystemExit("the given --rows/--cols give crops larger than the printable area")
    else:
        rows, cols = a.rows or 2, a.cols or 2

    name = os.path.splitext(os.path.basename(a.pdf))[0]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.pdf)), f"{name}_tiles")
    os.makedirs(out, exist_ok=True)
    print(f"poster: {w / PT_PER_IN:.2f} x {h / PT_PER_IN:.2f} in at {scale:.0%} = {w * scale / PT_PER_IN:.1f} x "
          f"{h * scale / PT_PER_IN:.1f} in -> {rows} rows x {cols} cols = {rows * cols} sheets"
          + (f" (+{a.overlap_in:g} in overlap)" if a.overlap_in else "")
          + (f", {pw_in:g} x {ph_in:g} in {'portrait' if pw_in < ph_in else 'landscape'}" if paper else ""))

    combined = PdfWriter()
    for r, c, b in tile_boxes(x0, y0, w, h, rows, cols, overlap / scale):
        label = None if a.no_labels or paper is None else f"{name}  -  row {r}, col {c}  (of {rows} x {cols}), {scale:.0%}"
        one = PdfWriter()
        make_sheet(one, src, b, paper, label, scale)
        path = os.path.join(out, f"{name}_r{r}c{c}.pdf")
        with open(path, "wb") as f:
            one.write(f)
        make_sheet(combined, src, b, paper, label, scale)
        print(f"  r{r}c{c}: printed {(b[2] - b[0]) * scale / PT_PER_IN:.2f} x {(b[3] - b[1]) * scale / PT_PER_IN:.2f} in -> {path}")
    path = os.path.join(out, f"{name}_tiles.pdf")
    with open(path, "wb") as f:
        combined.write(f)
    print(f"  all sheets: {path}")


if __name__ == "__main__":
    main()
