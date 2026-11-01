"""Terminal dashboard for the Stage 2 training jobs (refreshes every few seconds; q / Ctrl-C quits).

Shows GPU load, memory, the running training processes, and for each log: progress,
recent loss and dev numbers with a sparkline. Read-only: it only reads logs and
system counters.

usage (from repo root):
  uv run --no-project --with rich --with psutil python model2_readable_page/reports/train_dashboard.py
"""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import psutil
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[2]
LOGS = {
    "Gap filler (U-Net)": ROOT / "model2_readable_page/fill_train.log",
    "Text model, no leak (CRNN)": ROOT / "model2_readable_page/train_noleak.log",
}
BLOCKS = "▁▂▃▄▅▆▇█"


def spark(vals: list[float], lower_is_better: bool = True) -> str:
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    return "".join(BLOCKS[int((v - lo) / (hi - lo + 1e-9) * (len(BLOCKS) - 1))] for v in vals[-40:])


def gpu_util() -> int | None:
    try:
        out = subprocess.run(["ioreg", "-r", "-c", "IOAccelerator"], capture_output=True, text=True, timeout=3).stdout
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def jobs() -> list[tuple[int, str, float, float, str]]:
    rows = []
    for p in psutil.process_iter(["pid", "cmdline", "create_time", "memory_info", "status"]):
        cmd = " ".join(p.info["cmdline"] or [])
        m = re.search(r"model2_readable_page/(\w+)\.py", cmd)
        if m and "python" in cmd and "uv run" not in cmd and "dashboard" not in cmd:
            steps = re.search(r"--(steps|epochs) (\d+)", cmd)
            rows.append((p.info["pid"], m.group(1) + (f" ({steps.group(1)} {steps.group(2)})" if steps else ""),
                         time.time() - p.info["create_time"], p.info["memory_info"].rss / 2**30, p.info["status"]))
    return rows


def parse(path: Path) -> dict:
    d = {"exists": path.exists(), "steps": [], "loss": [], "dev": [], "base": None, "total": None, "last": "",
         "elapsed": None, "age": None}
    if not path.exists():
        return d
    d["age"] = time.time() - path.stat().st_mtime
    for line in path.read_text(errors="replace").splitlines():
        if m := re.match(r"step (\d+) loss ([\d.]+) dev zone L1 net ([\d.]+) \(leave gap blank ([\d.]+)\) (\d+)s", line):
            d["steps"].append(int(m[1])); d["loss"].append(float(m[2])); d["dev"].append(float(m[3]))
            d["base"] = float(m[4]); d["elapsed"] = int(m[5]); d["last"] = line
        elif m := re.match(r"ep (\d+) step (\d+)/(\d+) loss ([\d.]+) (\d+)s", line):
            d["steps"].append(int(m[2])); d["total"] = int(m[3]); d["loss"].append(float(m[4]))
            d["elapsed"] = int(m[5]); d["last"] = line
        elif line.startswith("epoch"):
            m = re.search(r"ink ([\d.]+)", line)
            if m:
                d["dev"].append(float(m[1]))
            d["last"] = line
        elif "Traceback" in line or "Error" in line:
            d["last"] = "[red]" + line
    return d


def fmt_t(s: float | None) -> str:
    if s is None:
        return "-"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def panel_for(name: str, d: dict, total_hint: int | None) -> Panel:
    if not d["exists"]:
        return Panel(Text("not started", style="dim"), title=name)
    total = d["total"] or total_hint
    step = d["steps"][-1] if d["steps"] else 0
    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold"); t.add_column()
    if total:
        frac = min(1.0, step / total)
        eta = d["elapsed"] / frac - d["elapsed"] if d["elapsed"] and frac > 0 else None
        t.add_row("progress", Group(ProgressBar(total=total, completed=step, width=40),
                                    Text(f"{step}/{total}  ({frac:.0%})  elapsed {fmt_t(d['elapsed'])}  ETA {fmt_t(eta)}")))
    else:
        t.add_row("progress", f"step {step}  elapsed {fmt_t(d['elapsed'])}")
    if d["loss"]:
        t.add_row("train loss", f"{d['loss'][-1]:.4f}   {spark(d['loss'])}")
    if d["dev"]:
        label = "dev zone error" if d["base"] is not None else "dev line CER (ink)"
        best = min(d["dev"])
        extra = ""
        if d["base"] is not None:
            beat = d["dev"][-1] < d["base"]
            extra = f"   baseline (leave gaps blank) {d['base']:.4f}  " + ("[green]beating it" if beat else "[yellow]not yet")
        t.add_row(label, Text.from_markup(f"{d['dev'][-1]:.4f} (best {best:.4f})   {spark(d['dev'])}{extra}"))
    stale = d["age"] is not None and d["age"] > 600
    t.add_row("last line", Text.from_markup(d["last"][-110:] + (f"   [red](log quiet {fmt_t(d['age'])})" if stale else "")))
    return Panel(t, title=name)


def render() -> Group:
    js = jobs()
    head = Table.grid(padding=(0, 3))
    g = gpu_util()
    vm = psutil.virtual_memory()
    head.add_row(Text.from_markup(f"[bold]GPU[/] {g if g is not None else '?'}%"),
                 Text.from_markup(f"[bold]RAM[/] {vm.used / 2**30:.0f}/{vm.total / 2**30:.0f} GB ({vm.percent:.0f}%)"),
                 Text.from_markup(f"[bold]CPU[/] {psutil.cpu_percent():.0f}%"),
                 Text(time.strftime("%H:%M:%S"), style="dim"))
    pt = Table(title="running jobs", expand=True)
    for c in ("pid", "script", "running", "RSS GB", "state"):
        pt.add_column(c)
    for pid, name, age, rss, st in js:
        pt.add_row(str(pid), name, fmt_t(age), f"{rss:.1f}", "[yellow]paused" if st == "stopped" else st)
    if not js:
        pt.add_row("-", "no training job running", "", "", "")
    hints = {}
    for _, name, *_ in js:
        if m := re.match(r"fill_train \(steps (\d+)\)", name):
            hints["Gap filler (U-Net)"] = int(m[1])
    panels = [panel_for(n, parse(p), hints.get(n)) for n, p in LOGS.items()]
    return Group(Panel(head, title="Stage 2 training"), pt, *panels)


def main():
    with Live(render(), refresh_per_second=1, screen=True) as live:
        try:
            while True:
                time.sleep(3)
                live.update(render())
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
