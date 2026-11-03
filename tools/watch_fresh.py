"""Terminal dashboard for Model 1 on the blind fresh-document heaps (docs/fresh_docs_test.md).

    python3 tools/watch_fresh.py [--every 5] [--once]

Read-only: it reads the newest runs/robust/jobs/*_fresh_m1*.txt.log, the per-heap logs and the folders
data/sr_fresh/model1 and data/sr_fresh/scores, and redraws every --every seconds (Ctrl-C quits).
Run it from the repository root. Standard library only."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pool import cpu_used, ram_used  # noqa: E402   the pool's own measures

ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "data/sr_fresh"
LOGS = ROOT / "runs/robust/logs"
# the newest fresh_m1 queue's pool log (14_: all heaps; later files re-queue what is left)
POOL_LOG = max((ROOT / "runs/robust/jobs").glob("*_fresh_m1*.txt.log"), key=lambda p: p.stat().st_mtime,
               default=ROOT / "runs/robust/jobs/14_fresh_m1.txt.log")
SETTINGS = ["low", "tuned", "high", "n1", "n2", "n3", "m0", "m1", "m2"]
HEAPS = [f"heap{k}" for k in range(4)]
RUNNING = ""                # ps output, refreshed every frame: a heap runs only while its solve_pile does
CAP = 80
B, D, G, Y, R, C, X = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[0m"
STAGES = [("sparse.npz", "edges"), ("contour.npz", "contour"), ("rerank.npz", "rescore"), ("solution.json", "solve")]


def bar(frac: float, width: int = 28, col: str = C) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return f"{col}{'█' * full}{X}{D}{'░' * (width - full)}{X}"


def gauge(name: str, pct: float) -> str:
    col = G if pct < CAP - 10 else (Y if pct < CAP else R)
    return f"{name:4} {bar(pct / 100, 30, col)} {col}{pct:5.1f}%{X}  {D}(cap {CAP}%){X}"


def birth(p: Path) -> float:
    st = p.stat()
    return getattr(st, "st_birthtime", st.st_mtime)


def heap_state(s: str, h: str) -> tuple[str, str, dict | None, float | None]:
    """(state, label, score, seconds) for one heap."""
    score, log = FRESH / "scores" / s / f"{h}.json", LOGS / f"fresh_m1_{s}_{h}.log"
    if score.exists():
        res = json.loads(score.read_text())
        secs = score.stat().st_mtime - birth(log) if log.exists() else None
        return "done", "done", res, secs
    if not log.exists() or f"input/{s}/{h} " not in RUNNING:
        return "queued", "queued", None, None
    if "Traceback" in log.read_text(errors="replace")[-20000:]:
        return "failed", "FAILED", None, None
    out = FRESH / "model1" / s / h
    stage = "route+edges"
    for suffix, name in STAGES:
        if any(out.glob(f"{h}_*_{suffix}")):
            stage = {"edges": "contour", "contour": "rescore", "rescore": "solve", "solve": "score"}[name]
    return "running", stage, None, time.time() - birth(log)


def pool_lines() -> tuple[list[str], dict, bool]:
    try:
        lines = POOL_LOG.read_text().splitlines()
    except OSError:
        return [], {}, False
    events = [l for l in lines if re.match(r"\d\d:\d\d:\d\d ", l)]
    paused = 0
    for l in events:
        m = re.search(r"(\d+) paused\)", l)
        if m:
            paused = int(m.group(1))
        if "POOL start" in l:
            paused = 0
    counts = {"pauses": sum(" PAUSE " in l for l in events), "back-offs": sum("BACK OFF" in l for l in events),
              "paused now": paused}
    return events[-6:], counts, any("POOL DONE" in l for l in events)


def fmt(secs: float | None) -> str:
    if secs is None:
        return "  -  "
    m = int(secs // 60)
    return f"{m // 60}h{m % 60:02d}" if m >= 60 else f"{m}m"


def draw() -> str:
    global RUNNING
    RUNNING = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True).stdout
    w = shutil.get_terminal_size((100, 40)).columns
    out = [f"{B}Model 1 (r2) on fresh blind heaps{X}   {D}{time.strftime('%a %H:%M:%S')}{X}", "─" * min(w, 100)]
    out += [gauge("RAM", ram_used()), gauge("CPU", cpu_used()), ""]
    states = {(s, h): heap_state(s, h) for s in SETTINGS for h in HEAPS}
    done = [v for v in states.values() if v[0] == "done"]
    n = len(states)
    out.append(f"{B}Heaps{X} {bar(len(done) / n, 40, G)} {len(done)}/{n} done, "
               f"{sum(v[0] == 'running' for v in states.values())} running, "
               f"{sum(v[0] == 'failed' for v in states.values())} failed")
    try:                             # finished solves, from the pool's own END lines (rc 0, not a skip)
        ends = re.findall(r"END rc=0 after (\d+)s", POOL_LOG.read_text())
    except OSError:
        ends = []
    times = [float(x) for x in ends if float(x) > 60]
    par = max(1, sum(v[0] == "running" for v in states.values()) - pool_lines()[1].get("paused now", 0))
    if times and len(done) < n:
        left = (n - len(done)) * (sum(times) / len(times)) / par
        out.append(f"{D}ETA about {fmt(left)} (mean {fmt(sum(times) / len(times))} per heap, {par} active now) "
                   f"-> {time.strftime('%a %H:%M', time.localtime(time.time() + left))}{X}")
    out.append("")
    out.append(f"{B}{'setting':8}" + "".join(f"{h:>14}" for h in HEAPS) + f"   {'precision':>9} {'found':>6} {'rev99.9':>7}{X}")
    for s in SETTINGS:
        row, scored = f"{s:8}", []
        for h in HEAPS:
            st, label, res, secs = states[(s, h)]
            col = {"done": G, "running": C, "failed": R}.get(st, D)
            cell = f"{label} {fmt(secs)}" if st == "running" else label
            row += f"{col}{cell:>14}{X}"
            if res:
                scored.append(res["combined"])
        if scored:
            j = sum(c["joins"] for c in scored)
            prec = sum(c["join_precision"] * c["joins"] for c in scored) / j
            t = sum(c["true_joins"] for c in scored)
            rec = sum(c["true_joins_recovered"] * c["true_joins"] for c in scored) / t
            rev = sum(c["review_999"] * c["joins"] for c in scored) / j
            row += f"   {prec:9.1%} {rec:6.1%} {rev:7.1%}"
        out.append(row)
    out.append(f"{D}precision = right joins / joins made; found = true joins recovered; "
               f"rev99.9 = share to review for 99.9% precision (pooled over finished heaps){X}")
    events, counts, finished = pool_lines()
    out += ["", f"{B}Pool{X} {G + 'DONE' + X if finished else ''}  {D}pause over {CAP}% CPU, stop over {CAP}% RAM; "
            + ", ".join(f"{k}: {v}" for k, v in counts.items()) + X]
    out += [f"{D}{e[:min(w, 100)]}{X}" for e in events]
    free = shutil.disk_usage(ROOT).free / 1e9
    out.append(f"{D}disk free {free:.0f} GB{X}")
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
