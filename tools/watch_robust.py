"""Terminal dashboard for the robustness round (model1_reassembly/docs/robustness_plan.md).

    python3 tools/watch_robust.py [--every 5] [--once]

Read-only: it reads the run_pool job logs, the memory log, the build and training logs and the
folders under data/sr_robust and runs/robust, and redraws every --every seconds (Ctrl-C quits).
Run it from the repository root (the worktree the round runs in). Standard library only."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS, DATA = ROOT / "runs/robust", ROOT / "data/sr_robust"
LOGS, JOBS = RUNS / "logs", RUNS / "jobs"
DEV = ["dev_n1", "dev_n2", "dev_n3", "dev_s1", "dev_s2", "dev_s3", "dev_nmulti", "dev_smulti", "dev_mixed"]
B, D, G, Y, R, C, X = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[0m"


def bar(frac: float, width: int = 28) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    part = " ▏▎▍▌▋▊▉"[int((frac * width - full) * 8)] if full < width else ""
    col = G if frac >= 1 else C
    return f"{col}{'█' * full}{part}{X}{' ' * (width - full - len(part))}"


def tail(path: Path, n: int = 4000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def machine() -> list[str]:
    try:
        out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=5).stdout
        ram = 100 - float(re.search(r"free percentage: (\d+)%", out).group(1))
    except Exception:
        ram = float("nan")
    cpu = 100 * os.getloadavg()[0] / os.cpu_count()
    du = shutil.disk_usage(ROOT)
    col = lambda v: R if v > 80 else Y if v > 65 else G
    hist = [l.split() for l in tail(LOGS / "memlog.txt", 2000).splitlines()[-60:] if " ram " in l]
    spark = "".join(" ▁▂▃▄▅▆▇█"[min(8, int(float(h[2]) / 12.5))] for h in hist[-40:] if len(h) > 2)
    peak = max((float(h[2]) for h in hist if len(h) > 2), default=float("nan"))
    return [f"{B}Machine{X}   RAM {col(ram)}{ram:4.0f}%{X} {bar(ram / 100, 20)}   CPU {col(cpu)}{cpu:4.0f}%{X} "
            f"{bar(cpu / 100, 20)}   cap 80 / hard 90",
            f"          RAM last 10 min {D}{spark}{X} peak {peak:.0f}%    disk free {du.free / 2**30:.0f} GB"
            + (f"  {R}(under 40 GB!){X}" if du.free < 40 * 2**30 else "")]


def pool() -> list[str]:
    logs = sorted(JOBS.glob("*.txt.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return [f"{B}Queue{X}     no pool log yet"]
    log = logs[-1]
    lines = tail(log, 200_000).splitlines()
    start = max((i for i, l in enumerate(lines) if "POOL start" in l), default=0)
    ev = [l for l in lines[start:] if re.match(r"\d\d:\d\d:\d\d (START|END|BACK|HARD|POOL|QUEUED)", l)]
    total = int(re.search(r"(\d+) jobs", lines[start]).group(1)) if "POOL start" in lines[start] else 0
    total += sum(int(re.search(r"QUEUED (\d+)", l).group(1)) for l in ev if "QUEUED" in l)
    ends = [l for l in ev if " END " in l]
    ok = sum(" rc=0 " in l for l in ends)
    starts = sum(" START " in l for l in ev)
    backs = sum("BACK OFF" in l for l in ev)
    running = starts - len(ends) - backs
    done = "POOL DONE" in ev[-1] if ev else False
    state = f"{G}done{X}" if done else (f"{R}HARD STOP{X}" if any("HARD" in l for l in ev) else f"{C}running{X}")
    out = [f"{B}Queue{X}     {log.name.replace('.txt.log', '')}: {state}   {bar(len(ends) / max(total, 1), 20)} "
           f"{len(ends)}/{total} finished ({ok} ok, {G if len(ends) == ok else R}{len(ends) - ok} failed{X}), "
           f"{max(running, 0)} running, {backs} paused-and-requeued"]
    for cmd in running_jobs():
        out.append(f"   {C}▶{X} {cmd}")
    recent = [l for l in ev if re.search(r" (END|BACK|HARD)", l)][-3:]
    for l in recent:
        col = R if ("rc=" in l and " rc=0 " not in l) or "BACK" in l or "HARD" in l else D
        msg = re.sub(r"(after \d+s|ram \d+%, cpu \d+%).*", r"\1", l[9:])
        out.append(f"   {col}{l[:8]} {msg}{X}")
    return out


def running_jobs() -> list[str]:
    """The heavy commands running now (the pool's jobs), shortened."""
    ps = subprocess.run(["ps", "-axo", "etime=,command="], capture_output=True, text=True).stdout
    pat = re.compile(r"(make_profile_sets\.py|strip\.deep\.\w+|strip\.feed_net|strip\.scale|pile_\w+\.py|solve_pile\.py|"
                     r"run_pile\.py|eval_seeds\.py|join_cal\.py|edge_pile_cal\.py|sideways_only_cache\.py)(.*)")
    seen, out = set(), []
    for line in ps.splitlines():
        if "/bin/sh" in line or "uv run" in line or "watch_robust" in line:
            continue
        m = pat.search(line)
        if m:
            et = line.split()[0]
            args = re.sub(r"(data/sr_robust/|runs/robust/|models/)", "", m.group(2)).split(" --")[0]
            key = m.group(1) + args
            if key not in seen:
                seen.add(key)
                out.append(f"{m.group(1)}{args[:90]}  {D}({et}){X}")
    return out[:6]


def built(path: Path) -> bool:
    return (path / "ground_truth.json").exists() and not path.name.startswith(".partial")


def phase1() -> list[str]:
    out = [f"{B}Phase 1 data{X}"]
    for feed in ("normal", "sideways"):
        n = sum(built(DATA / f"train_{feed}" / f"c{c:02d}") for c in range(24))
        pools = sum(built(DATA / f"train_{feed}_pool{k}") for k in range(3))
        out.append(f"   training cases {feed:8} {bar(n / 24, 24)} {n:2}/24   pools {pools}/3")
    dv = [d for d in DEV if built(DATA / d)]
    marks = " ".join((G if d in dv else D) + d.replace("dev_", "") + X for d in DEV)
    out.append(f"   dev piles               {bar(len(dv) / 9, 24)} {len(dv)}/9   {marks}")
    for name, log in (("EdgeNet cache sr_r2", "cache_sr_r2.log"), ("sideways cache", "cache_sr_r2_sideways.log")):
        t = tail(LOGS / log)
        m = re.findall(r"(\d+)/(\d+) pages, (\d+)s", t)
        if "done:" in t:
            out.append(f"   {name:23} {bar(1, 24)} done")
        elif m:
            a, b_, s = map(int, m[-1])
            eta = s / max(a, 1) * (b_ - a) / 60
            out.append(f"   {name:23} {bar(a / b_, 24)} {a}/{b_} pages, ~{eta:.0f} min left")
        else:
            out.append(f"   {name:23} {D}not started{X}")
    return out


def edgenet() -> list[str]:
    out = [f"{B}EdgeNet r2 (6000 steps each, run one after another){X}"]
    for s in range(3):
        t = tail(LOGS / f"train_edgenet_r2_s{s}.log", 20_000)
        steps = re.findall(r"step (\d+) loss ([\d.]+) scale [\d.]+ (\d+)s", t)
        vals = re.findall(r"val (\{.*\})", t)
        if (RUNS / f"edgenet/edgenet_r2_s{s}.done").exists():
            state, frac = f"{G}done{X}", 1.0
        elif steps:
            st, loss, sec = int(steps[-1][0]), float(steps[-1][1]), int(steps[-1][2])
            frac = st / 6000
            state = f"step {st}  loss {loss:.3f}"
        else:
            out.append(f"   seed {s}  {D}waiting{X}")
            continue
        v = ""
        if vals:
            try:
                ev = json.loads(vals[-1].replace("'", '"'))
                v = "  val " + " ".join(f"{k} {x:.3f}" for k, x in list(ev.items())[:3] if isinstance(x, float))
            except ValueError:
                v = f"  val {vals[-1][:60]}"
        res = "  (resumed)" if "resumed from" in t else ""
        out.append(f"   seed {s}  {bar(frac, 24)} {state}{v}{res}")
    return out


def refits() -> list[str]:
    m = ROOT / "models"
    items = [("feed_net_r2", m / "feed_net_r2.pt"),
             ("contour cal normal", m / "scale/pile_contour_cal_r2_normal.json"),
             ("contour cal sideways", m / "scale/pile_contour_cal_r2_sideways.json"),
             ("D3 eval v1 seeds", RUNS / "edgenet/v1_s2/bench_s_cdip.json")]
    marks = "   ".join(f"{G}✓{X} {n}" if p.exists() else f"{D}· {n}{X}" for n, p in items)
    return [f"{B}Phase 2{X}     {marks}"]


def main() -> None:
    every = float(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 5.0
    while True:
        lines = [f"{B}Robustness round{X}  {D}{time.strftime('%a %d %b %H:%M:%S')}  ·  {ROOT.name}{X}", ""]
        for part in (machine, pool, phase1, edgenet, refits):
            try:
                lines += part()
            except Exception as e:                      # a half-written log must not stop the screen
                lines.append(f"{R}{part.__name__}: {type(e).__name__}: {e}{X}")
            lines.append("")
        sys.stdout.write("\033[H\033[2J" + "\n".join(lines) + f"{D}Ctrl-C quits · refresh {every:.0f}s{X}\n")
        sys.stdout.flush()
        if "--once" in sys.argv:
            return
        time.sleep(every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
