"""Terminal dashboard for the heap-1 diagnostic controls (fresh_docs/heap1_controls.py).

    python3 tools/watch_controls.py [--every 5] [--once]

Read-only: it reads the pool logs runs/robust/jobs/19_ctl_<i>.txt.log, the per-run logs
runs/robust/logs/diag_<name>_<heap>.log and the folders data/sr_fresh_diag/model1, and redraws every
--every seconds (Ctrl-C quits). Shows the pool's RAM and CPU measures against the cap and the hard
stop, the peak RAM seen while each control ran, its stage, and its score once it has finished.
Run it from the repository root."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pool import cpu_used, ram_used  # noqa: E402   the pool's own measures

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "data/sr_fresh_diag"
JOBS = ROOT / "runs/robust/jobs"
LOGS = ROOT / "runs/robust/logs"
CAP, HARD = 80, 93
# job file index -> (key in heap1_controls.RUNS, diagnostic name, heap, what it tests)
CONTROLS = {4: ("MOneRandZero", "m1_rand", "heap0", "m1 heap 0, 303 random strips out (size, no large sheet)"),
            2: ("HighNoTall", "high_notall", "heap1", "high heap 1, large sheet out"),
            1: ("MOneRand", "m1_rand", "heap1", "m1 heap 1, 303 random strips out (size, sheet kept)"),
            3: ("HighRand", "high_rand", "heap1", "high heap 1, 303 random strips out (size, sheet kept)")}
B, D, G, Y, R, C, X = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[0m"
STAGES = [("sparse.npz", "contour"), ("contour.npz", "rescore"), ("rerank.npz", "solve"), ("solution.json", "score")]
PEAK: dict[int, float] = {}          # highest pool RAM seen while each control ran (this dashboard's view)
SCORES: dict[int, tuple] = {}


def bar(frac: float, width: int = 30, col: str = C, mark: float | None = None) -> str:
    frac = max(0.0, min(1.0, frac))
    cells = []
    for i in range(width):
        on = i < int(frac * width)
        tick = mark is not None and i == min(width - 1, int(mark * width))
        cells.append(f"{R}│{X}" if tick and not on else (f"{col}█{X}" if on else f"{D}░{X}"))
    return "".join(cells)


def gauge(name: str, pct: float, hard: bool) -> str:
    col = G if pct < CAP - 10 else (Y if pct < CAP else R)
    note = f"cap {CAP}%, hard stop {HARD}% at the red mark" if hard else f"pause over {CAP}%"
    return f"{name:4} {bar(pct / 100, 40, col, HARD / 100 if hard else None)} {col}{pct:5.1f}%{X}  {D}({note}){X}"


def events(i: int) -> list[str]:
    """Timed lines of job i's pool log since its last POOL start."""
    try:
        ev = [l for l in (JOBS / f"19_ctl_{i}.txt.log").read_text().splitlines() if re.match(r"\d\d:\d\d:\d\d ", l)]
    except OSError:
        return []
    starts = [k for k, l in enumerate(ev) if "POOL start" in l]
    return ev[starts[-1]:] if starts else ev


def state(i: int, batch: str) -> tuple[str, str, float | None]:
    """(state, label, seconds) from the pool log of job i and the output folder. A pool run that began
    before `batch` (the current batch's first POOL start, of the first job in CONTROLS) is an earlier try."""
    _, name, heap, _ = CONTROLS[i]
    if (DIAG / "model1" / name / heap / "result.json").exists():
        return "done", "done", None
    ev = events(i)
    if not ev or ev[0][:8] < batch:
        return "queued", "queued", None
    starts = [l for l in ev if " START " in l]
    if not starts:
        return "queued", "queued", None
    last = ev[-1]
    if "HARD STOP" in last or ("POOL DONE" in last and any("HARD STOP" in l for l in ev)):
        return "stopped", "HARD STOP", None
    if "POOL DONE" in last:
        return "failed", "ended", None
    t0 = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + starts[-1][:8], "%Y-%m-%d %H:%M:%S"))
    out, stage = DIAG / "model1" / name / heap, "load+edges"
    for suffix, nxt in STAGES:
        if any(out.glob(f"{heap}_*_{suffix}")):
            stage = nxt
    return "running", stage, time.time() - t0


def job_gb(name: str, heap: str) -> float:
    """Resident memory of the processes of one control (the solver and its workers), in GB."""
    ps = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True).stdout
    tag = f"{name}/{heap}"
    return sum(int(l.split(None, 1)[0]) for l in ps.splitlines() if tag in l and "python" in l.lower()) / 2**20


def score(i: int) -> tuple | None:
    if i in SCORES:
        return SCORES[i]
    sys.path.insert(0, str(ROOT / "model1_reassembly/fresh_docs"))
    import heap1_controls as H     # noqa: E402
    import json
    key, name, heap = CONTROLS[i][:3]
    s = H.RUNS[key][1]
    g = json.loads((ROOT / "data/sr_fresh/answers" / s / heap / "ground_truth.json").read_text())
    tall = {p["page_id"] for p in g["pages"].values() if p["height_px"] > 5000}
    kept = {e["id"] for e in json.loads((DIAG / "input" / name / heap / "manifest.json").read_text())["pieces"]}
    E = {p for p in kept if g["pieces"][p]["page_id"] not in tall}
    truth = []
    for page in g["pages"].values():
        ids = [x for x in page["strip_ids"] if x is not None]
        truth += [(a, b) for a, b in zip(ids, ids[1:]) if a in E and b in E]
    base = H.score(H.joins(ROOT / "data/sr_fresh/model1" / s / heap, heap), truth, E)
    new = H.score(H.joins(DIAG / "model1" / name / heap, heap), truth, E)
    SCORES[i] = (base, new)
    return SCORES[i]


def fmt(secs: float | None) -> str:
    if secs is None:
        return "-"
    m = int(secs // 60)
    return f"{m // 60}h{m % 60:02d}" if m >= 60 else f"{m}m{int(secs % 60):02d}s"


def draw() -> str:
    w = min(shutil.get_terminal_size((110, 40)).columns, 110)
    ram, cpu = ram_used(), cpu_used()
    out = [f"{B}Heap-1 controls{X}   {D}{time.strftime('%a %H:%M:%S')}{X}", "─" * w,
           gauge("RAM", ram, True), gauge("CPU", cpu, False), ""]
    first = events(next(iter(CONTROLS)))
    batch = first[0][:8] if first else "99:99:99"
    st = {i: state(i, batch) for i in CONTROLS}
    for i, (s, _, _) in st.items():
        if s == "running":
            PEAK[i] = max(PEAK.get(i, 0.0), ram)
    n_done = sum(v[0] == "done" for v in st.values())
    out.append(f"{B}Controls{X} {bar(n_done / 4, 28, G)} {n_done}/4 done, "
               f"{sum(v[0] == 'running' for v in st.values())} running, "
               f"{sum(v[0] == 'stopped' for v in st.values())} stopped by the hard stop")
    out.append("")
    out.append(f"{B}{'#':2} {'control':55} {'state':>11} {'time':>7} {'mem':>6} {'peak':>5}   "
               f"{'precision':>15} {'found':>15}{X}")
    for i, (key, name, heap, what) in CONTROLS.items():
        s, label, secs = st[i]
        col = {"done": G, "running": C, "stopped": R, "failed": R}.get(s, D)
        mem = f"{job_gb(name, heap):5.1f}G" if s == "running" else "     -"
        peak = f"{PEAK[i]:4.0f}%" if i in PEAK else "    -"
        row = f"{i:<2} {what[:55]:55} {col}{label:>11}{X} {fmt(secs):>7} {mem:>6} {peak:>5}"
        if s == "done":
            try:
                (bp, bf, _), (p, f, _) = score(i)
                row += f"   {100 * bp:5.1f} → {G}{100 * p:5.1f}{X}   {100 * bf:5.1f} → {G}{100 * f:5.1f}{X}"
            except Exception as e:          # noqa: BLE001   show it, keep drawing
                row += f"   {R}score error: {e}{X}"
        out.append(row)
    out.append(f"{D}precision/found: blind run → control, on the same strips (kept, without the large sheet); "
               f"mem = resident memory of the solver processes (GPU memory not included){X}")
    if (DIAG / "model1/m1/heap1/result.json").exists():
        out.append(f"{D}done earlier: m1 heap 1, large sheet out: precision 95.2 → 97.6, found 87.9 → 95.3{X}")
    out += ["", f"{B}Pool events{X}"]
    ev = [(l[:8], i, l[9:]) for i in CONTROLS for l in events(i) if l[:8] >= batch]
    for t, i, e in sorted(ev)[-7:]:
        col = R if "HARD STOP" in e or "BACK OFF" in e else D
        out.append(f"{col}{t} #{i} {e[:w - 13]}{X}")
    out.append(f"{D}disk free {shutil.disk_usage(ROOT).free / 1e9:.0f} GB{X}")
    return "\n".join(out)


def main():
    every = float(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 5.0
    if "--once" in sys.argv:
        print(draw())
        return
    try:
        while True:
            frame = draw()
            sys.stdout.write("\033[H\033[2J" + frame + "\n")
            sys.stdout.flush()
            time.sleep(every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
