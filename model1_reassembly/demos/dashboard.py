"""Terminal dashboard for everything running in this project.

    uv run --with rich python model1_reassembly/demos/dashboard.py          (Ctrl-C to quit)

Read-only: it parses the logs and files the jobs already write and never
touches them. Panels: edge-model training (loss curve, validation, ETA),
running jobs, latest line of every active log, datasets and model files,
system load.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

from rich.console import Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[2]
SPARK = "▁▂▃▄▅▆▇█"


def spark(values: list[float], width: int = 60) -> str:
    if not values:
        return ""
    if len(values) > width:                      # keep the shape, sample evenly
        idx = [round(i * (len(values) - 1) / (width - 1)) for i in range(width)]
        values = [values[i] for i in idx]
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(7, int((v - lo) / span * 7.999))] for v in values)


def ago(t: float) -> str:
    s = int(time.time() - t)
    return f"{s}s" if s < 90 else f"{s // 60}m" if s < 5400 else f"{s // 3600}h"


def processes() -> list[dict]:
    out = subprocess.run(["ps", "-Ao", "pid=,pcpu=,rss=,etime=,args="], capture_output=True, text=True).stdout
    procs = []
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, cpu, rss, etime, args = parts
        if not re.search(r"python.*(strip|scripts/|claude-501)", args) or "dashboard.py" in args:
            continue
        if args.startswith(("uv ", "/bin/zsh", "tail ", "bash ")) or "http.server" in args:
            continue
        procs.append({"pid": pid, "cpu": float(cpu), "rss_mb": int(rss) / 1024, "etime": etime, "args": args})
    return procs


def short_cmd(args: str) -> str:
    args = re.sub(r"\S*/\.venv/bin/python\S*|\S*/bin/python3?\S*", "python", args)
    args = re.sub(r"/private/tmp/\S*/scratchpad/", "<scratch>/", args)
    args = args.replace(str(ROOT) + "/", "")
    return args


TRAIN_STEP = re.compile(r"step (\d+) loss ([\d.]+)(?: acc ([\d.]+))?.*?(\d+)s\s*$")


def training_panel(procs: list[dict]) -> Panel:
    logs = sorted((ROOT / "runs/deep").glob("train*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        return Panel("no training log yet (runs/deep/train*.log)", title="Edge model training")
    parts = []
    for log in logs[:3]:
        lines = log.read_text(errors="replace").splitlines()
        steps, losses, accs, vals, secs = [], [], [], [], 0
        header = next((l for l in lines if l.startswith("train pages")), "")
        for l in lines:
            m = TRAIN_STEP.search(l)
            if m:
                steps.append(int(m[1]))
                losses.append(float(m[2]))
                if m[3]:
                    accs.append(float(m[3]))
                secs = int(m[4])
            elif l.strip().startswith("val"):
                vals.append(l.strip())
        done = "trained in" in "".join(lines[-3:])
        # Match the log to its process: train_a.log is seed 0 (no --seed), train_a_s1.log
        # is "--seed 1". A log written in the last few minutes counts as running even
        # if no process matches (e.g. launched under another name).
        variant = log.stem.replace("train_", "")
        m = re.match(r"(.+)_s(\d+)$", variant)
        arch, seed = (m[1], m[2]) if m else (variant, None)
        total, alive = None, False
        for p in procs:
            if "strip.deep.train" not in p["args"] or not re.search(rf"train {re.escape(arch)}\b", p["args"]):
                continue
            ps = re.search(r"--seed (\d+)", p["args"])
            if (ps[1] if ps else None) == seed or (seed is None and ps and ps[1] == "0"):
                alive = True
                mm = re.search(r"--steps (\d+)", p["args"])
                total = int(mm[1]) if mm else None
        alive = alive or (not done and time.time() - log.stat().st_mtime < 300)
        t = Text()
        t.append(f"{log.name}", style="bold")
        t.append(f"   updated {ago(log.stat().st_mtime)} ago   ", style="dim")
        t.append("finished\n" if done else "running\n" if alive else "stopped?\n",
                 style="green" if done else "cyan" if alive else "yellow")
        if header:
            t.append(header + "\n", style="dim")
        if steps:
            rate = steps[-1] / secs if secs else 0
            t.append(f"step {steps[-1]}" + (f" / {total}" if total else ""))
            if total and rate:
                t.append(f"   {100 * steps[-1] / total:.0f}%   ETA {int((total - steps[-1]) / rate / 60)} min")
            t.append(f"   loss {losses[-1]:.3f} (start {losses[0]:.3f})")
            if accs:
                t.append(f"   acc {accs[-1]:.3f}")
            t.append("\nloss " + spark(losses) + "\n", style="magenta")
        for v in vals[-3:]:
            t.append(v[:150] + "\n", style="green")
        parts.append(t)
    return Panel(Group(*parts), title="Edge model training", border_style="magenta")


def jobs_panel(procs: list[dict]) -> Panel:
    tab = Table(expand=True, show_edge=False, pad_edge=False)
    for col, kw in [("pid", {"width": 6}), ("cpu%", {"justify": "right", "width": 6}),
                    ("mem", {"justify": "right", "width": 7}), ("time", {"width": 9}), ("command", {"ratio": 1})]:
        tab.add_column(col, **kw)
    for p in sorted(procs, key=lambda p: -p["cpu"])[:12]:
        tab.add_row(p["pid"], f"{p['cpu']:.0f}", f"{p['rss_mb']:.0f}M", p["etime"],
                    Text(short_cmd(p["args"]), overflow="ellipsis", no_wrap=True))
    if not procs:
        tab.add_row("", "", "", "", "no project jobs running")
    return Panel(tab, title=f"Jobs ({len(procs)})", border_style="cyan")


def logs_panel() -> Panel:
    logs = [p for p in (ROOT / "runs").rglob("*.log") if time.time() - p.stat().st_mtime < 6 * 3600]
    logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    tab = Table(expand=True, show_edge=False, show_header=False, pad_edge=False)
    tab.add_column(width=34)
    tab.add_column(width=5, justify="right", style="dim")
    tab.add_column(ratio=1)
    for p in logs[:10]:
        last = next((l for l in reversed(p.read_text(errors="replace").splitlines()) if l.strip()), "")
        tab.add_row(str(p.relative_to(ROOT / "runs")), ago(p.stat().st_mtime),
                    Text(last.strip(), overflow="ellipsis", no_wrap=True))
    return Panel(tab, title="Latest log lines (runs/)", border_style="blue")


def manifest_count(d: Path) -> str:
    try:
        return f"{len(json.loads((d / 'manifest.json').read_text())['pieces']):,}"
    except Exception:
        return "–"


def files_panel() -> Panel:
    tab = Table(expand=True, show_edge=False, pad_edge=False)
    tab.add_column("data / model")
    tab.add_column("size", justify="right")
    tab.add_column("age", justify="right", style="dim")
    sets = sorted({*ROOT.glob("data/shred_sr*"), *ROOT.glob("runs/deep/sr_test*")})
    for d in sets:
        if d.is_dir():
            tab.add_row(str(d.relative_to(ROOT)), manifest_count(d) + " strips", ago(d.stat().st_mtime))
    for pat in ["models/deep/*.pt", "runs/compat/*.npz"]:
        for f in sorted(ROOT.glob(pat)):
            tab.add_row(str(f.relative_to(ROOT)), f"{f.stat().st_size / 1e6:.1f} MB", ago(f.stat().st_mtime))
    cal = ROOT / "runs/calibrate_shredder.json"
    if cal.exists():
        try:
            d = json.loads(cal.read_text())
            auc = {k: v for k, v in d.items() if "auc" in k.lower() and isinstance(v, (int, float))}
            if auc:
                tab.add_row("shredder realism AUC (0.5 = indistinguishable)",
                            ", ".join(f"{k} {v:.3f}" for k, v in list(auc.items())[:3]), ago(cal.stat().st_mtime))
        except Exception:
            pass
    pdfs = ROOT / "data/sr_gov_pdfs"
    if pdfs.exists():
        tab.add_row("Serbian corpus: train / test pages",
                    f"{len(list((pdfs / 'train').glob('*.pdf')))} / {len(list((pdfs / 'test').glob('*.pdf')))}", "")
    return Panel(tab, title="Datasets and models", border_style="green")


def system_panel() -> Panel:
    load = os.getloadavg()
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = 16384
    m = re.search(r"page size of (\d+)", vm)
    if m:
        page = int(m[1])
    pages = {k.strip(): int(v.strip(" .")) for k, v in (l.split(":") for l in vm.splitlines()[1:] if ":" in l)}
    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    used = (pages.get("Pages active", 0) + pages.get("Pages wired down", 0)
            + pages.get("Pages occupied by compressor", 0)) * page
    st = os.statvfs(ROOT)
    free_gb = st.f_bavail * st.f_frsize / 1e9
    t = Text(f"load {load[0]:.1f} {load[1]:.1f} {load[2]:.1f} ({os.cpu_count()} cores)   "
             f"memory {used / 1e9:.1f} / {total / 1e9:.0f} GB   disk free {free_gb:.0f} GB   "
             f"{time.strftime('%H:%M:%S')}")
    return Panel(t, title="System", border_style="white")


def render() -> Layout:
    procs = processes()
    lay = Layout()
    lay.split_column(Layout(training_panel(procs), name="train", ratio=2),
                     Layout(name="mid", ratio=4),
                     Layout(system_panel(), size=3))
    lay["mid"].split_row(Layout(name="left", ratio=3), Layout(files_panel(), ratio=2))
    lay["mid"]["left"].split_column(Layout(jobs_panel(procs)), Layout(logs_panel()))
    return lay


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--every", type=float, default=2.0, help="refresh interval in seconds")
    args = ap.parse_args()
    with Live(render(), refresh_per_second=4, screen=True) as live:
        try:
            while True:
                time.sleep(args.every)
                live.update(render())
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
