"""Live terminal view of the sideways work: running jobs, edge-tear tuning, training.

    uv run python model1_reassembly/archive/monitor.py        # Ctrl+C to stop
"""
import json
import re
import subprocess
import time
from pathlib import Path

W = 40
G, Y, R, B, DIM, BOLD, END = "\033[32m", "\033[33m", "\033[31m", "\033[34m", "\033[2m", "\033[1m", "\033[0m"


def bar(frac: float, width: int = W, colour: str = G) -> str:
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    return colour + "█" * full + DIM + "░" * (width - full) + END


def jobs() -> list[str]:
    out = subprocess.run(["ps", "-axo", "pid,etime,pcpu,command"], capture_output=True, text=True).stdout
    keep = re.compile(r"tune_tear|strip\.deep|sideways_eval|sideways_sets|feed_detector|contour_stats")
    return [l for l in out.splitlines() if keep.search(l) and "grep" not in l and "monitor.py" not in l]


def tear() -> list[str]:
    lines = []
    grid = Path("runs/physical/tear_grid.json")
    total = 24                                    # tune_tear.GRIDS: 12 + 8 + 4 settings
    done = len(json.loads(grid.read_text())["grid"]) if grid.exists() else 0
    lines.append(f"{BOLD}Edge-tear tuning{END}  {bar(done / total)}  {done}/{total} settings measured")
    if grid.exists():
        g = json.loads(grid.read_text())
        t = g["target"]
        lines.append(f"  {DIM}correlation of a cut's two edges (σ16): real shreds {t['corr_16']:.2f}, "
                     f"edge roughness {t['rms_16']:.2f} px{END}")
        for r in sorted(g["grid"], key=lambda r: r["loss"])[:5]:
            s = r["stats"]
            p = ", ".join(f"{k.replace('fray_', '')}={v}" for k, v in r["params"].items())
            c = G if abs(s["corr_16"] - t["corr_16"]) < 0.04 else Y
            rr = G if abs(s["rms_16"] / t["rms_16"] - 1) < 0.1 else Y
            lines.append(f"  corr {bar(s['corr_16'] / 0.6, 20, c)} {s['corr_16']:.2f}  "
                         f"rough {bar(s['rms_16'] / 1.5, 14, rr)} {s['rms_16']:.2f}  "
                         f"{DIM}loss {r['loss']:.3f}  {p}{END}")
    return lines


def training() -> list[str]:
    lines = [f"{BOLD}Training{END}"]
    logs = sorted(Path("runs/deep").glob("*.log"), key=lambda f: f.stat().st_mtime, reverse=True)[:2]
    for f in logs:
        txt = f.read_text(errors="replace").splitlines()
        steps = [int(m.group(1)) for l in txt if (m := re.match(r"step (\d+)", l))]
        vals = [l.strip() for l in txt if "val" in l][-1:]
        age = time.time() - f.stat().st_mtime
        state = f"{G}live{END}" if age < 120 else f"{DIM}idle {age / 60:.0f} min{END}"
        total = 5000 if "sidewaysonly" in f.name else 3000
        if steps:
            lines.append(f"  {f.name:<34} {bar(steps[-1] / total, 30, B)} step {steps[-1]}/{total}  {state}")
        else:
            lines.append(f"  {f.name:<34} {DIM}{(txt[-1] if txt else '')[:60]}{END}  {state}")
        for v in vals:
            lines.append(f"    {DIM}{v[:100]}{END}")
    return lines


def results() -> list[str]:
    lines = [f"{BOLD}Sideways results so far{END}  {DIM}(inked single-page accuracy; target 90%){END}"]
    for name, f in [("dev  edge+rhythm", "runs/sideways/dev/eval_so_edge_rhythm.json"),
                    ("test B (frozen)", "runs/sideways/B/eval_so_edge_rhythm.json")]:
        if Path(f).exists():
            a = json.loads(Path(f).read_text())["inked_single_page"]
            lines.append(f"  {name:<18} {bar(a, W, G if a >= 0.9 else Y)} {a:.1%}")
    lines.append(f"  {'target':<18} {bar(0.9, W, R)} 90.0%")
    return lines


def main() -> None:
    try:
        while True:
            out = [f"{BOLD}strip-reconstruct · sideways feed{END}   {DIM}{time.strftime('%H:%M:%S')}{END}", ""]
            j = jobs()
            out.append(f"{BOLD}Running jobs{END} ({len(j)})")
            out += [f"  {DIM}{l[:150]}{END}" for l in j] or [f"  {DIM}none{END}"]
            out += [""] + tear() + [""] + training() + [""] + results()
            print("\033[2J\033[H" + "\n".join(out), flush=True)
            time.sleep(5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
