"""Tippett curves for the journal figure, read back from the vector baseline figure (no re-run).

    python3 tools/tippett_from_pdf.py <baseline tippett.pdf> <journal/generated>

The baseline ../figs/tippett.pdf is byte-identical to runs/compat_r2/figs_en/tippett.pdf in the
main repo, written by model1_reassembly/single_page/forensic_lr.py for the r2 model
(RAW_DIR=runs/robust/edgenet/r2_s0; log runs/compat_r2/forensic_r2.log, results
model1_reassembly/results/forensic_lr_r2.json): same-page proposition, linear map fitted on D3,
D1 and D2 only. matplotlib drew each curve as a polyline over 401 thresholds on [-8, 8]; this
script parses that polyline from the PDF content stream and maps page coordinates back to data
coordinates with the axes box (x in [-8, 8], y in [0, 1.02]). Precision is that of the drawing
(about 1e-4 of the axis range; matplotlib may drop vertices that lie on a straight segment,
which linear interpolation restores). tools/tippett_data.py recomputes the curves exactly from
the scores instead, but needs the score files and run_pool. Standard library only."""
import re
import sys
import zlib
from pathlib import Path

pdf, out = Path(sys.argv[1]), Path(sys.argv[2])
raw = pdf.read_bytes()
streams = [zlib.decompress(m.group(1)) for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S)
           if m.group(1)[:1] == b"x"]
s = max(streams, key=len).decode("latin-1")

# Axes box: the clip rectangle "x0 y0 w h re W n" used for every in-axes drawing.
x0, y0, w, h = map(float, re.search(r"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n", s).groups())
X = lambda v: -8 + 16 * (v - x0) / w
Y = lambda v: 1.02 * (v - y0) / h

BLUE, ORANGE = (0x2A / 255, 0x78 / 255, 0xD6 / 255), (0xEB / 255, 0x68 / 255, 0x34 / 255)
near = lambda c, ref: all(abs(a - b) < 2e-3 for a, b in zip(c, ref))
curves = []  # (colour, dashed, [(x, y), ...]) for every stroked 1.4 pt path
col, lw, pts = None, None, []
tok = s.split()
num = re.compile(r"^-?[\d.]+$")
stack = []
for t in tok:
    if num.match(t):
        stack.append(float(t)); continue
    if t == "RG":
        col = tuple(stack[-3:])
    elif t == "w":
        lw = stack[-1]
    elif t == "m":
        pts = [(stack[-2], stack[-1])]
    elif t == "l":
        pts.append((stack[-2], stack[-1]))
    elif t == "S":
        if lw is not None and abs(lw - 1.4) < 1e-6 and len(pts) > 20:
            curves.append((col, pts))
        pts = []
    stack = []

# Dash state: matplotlib emits "[a b] o d" before a dashed curve and "[] 0 d" before a solid one;
# recover it per curve from the text preceding each curve's first point.
pos = 0
found = []
pat = re.compile(r"(-?[\d.]+) (-?[\d.]+) m")
for col, pts in curves:
    for m in pat.finditer(s, pos):
        if abs(float(m.group(1)) - pts[0][0]) < 1e-6 and abs(float(m.group(2)) - pts[0][1]) < 1e-6:
            pre = s[max(0, m.start() - 400):m.start()]
            dm = list(re.finditer(r"\[([^\]]*)\] [\d.]+ d", pre))
            found.append(bool(dm and dm[-1].group(1).strip()))
            pos = m.end()
            break
    else:
        raise SystemExit("curve start not found")

series = {}
for (col, pts), dsh in zip(curves, found):
    name = ("one" if near(col, BLUE) else "two" if near(col, ORANGE) else None)
    if name is None:
        raise SystemExit(f"unexpected colour {col}")
    series[(name, "h2" if dsh else "h1")] = [(X(a), Y(b)) for a, b in pts]
assert sorted(series) == [("one", "h1"), ("one", "h2"), ("two", "h1"), ("two", "h2")], sorted(series)


def interp(p, x):
    for (xa, ya), (xb, yb) in zip(p, p[1:]):
        if xa - 1e-9 <= x <= xb + 1e-9:
            return ya if xb == xa else ya + (yb - ya) * (x - xa) / (xb - xa)
    return p[0][1] if x < p[0][0] else p[-1][1]


grid = [-8 + 16 * k / 400 for k in range(401)]
for tag in ("one", "two"):
    h1, h2 = series[(tag, "h1")], series[(tag, "h2")]
    with open(out / f"tippett_{tag}.dat", "w") as f:
        f.write("x h1 h2\n")
        for x in grid:
            f.write(f"{x:.3f} {min(1, max(0, interp(h1, x))):.5f} {min(1, max(0, interp(h2, x))):.5f}\n")
    for k in ("h1", "h2"):
        p = series[(tag, k)]
        print(tag, k, len(p), "vertices; at x=0:", round(interp(p, 0.0), 4))
