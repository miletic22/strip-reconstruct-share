"""Run heavy jobs in parallel only while the Mac has room; back off when it does not.

    python3 tools/run_pool.py <jobs.txt> [--cap 75] [--hard 90] [--pause]

jobs.txt: one shell command per line (# comments allowed); a line's commands that depend on
each other are joined with && on that line. Lines appended to the file while the pool runs
are queued after the others (so later work joins the same guarded queue). Every 5 s:
  * RAM used % (100 - memory_pressure's free %) and CPU % (1-minute load / cores);
  * if both are under --cap and no job started in the last 90 s (its memory has to ramp up
    first), the next job starts;
  * if either is over --cap and more than one job runs, the newest job is stopped (whole
    process group) and put back at the front of the queue;
  * if RAM is over --hard with one job left, it is stopped and the pool ends.
With --pause, a job is paused (SIGSTOP) rather than stopped when only CPU is over --cap, and
resumed (SIGCONT, oldest first, before any new job starts) once CPU is 10 points under --cap,
and a new job starts only with RAM 10 points under --cap (a pile solve grows to ~13 GB);
RAM over --cap still stops and requeues the newest job, since a paused job keeps its memory.
Pausing or resuming waits 60 s after the last change, so the 1-minute load can follow.
Several parallel pile runs hung and rebooted this machine on 2026-10-31; this is the guard.
Log: <jobs.txt>.log. Uses only the standard library."""
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

RAMP_S, TICK_S, SETTLE_S = 90, 5, 60


def ram_used() -> float:
    """The larger of memory_pressure's used % and the memory demand: wired + anonymous pages +
    pages held compressed + swap, as % of RAM. The pressure figure alone read 72% on 2 Nov 2026
    while one job had grown to 70 GB and macOS was killing processes (compressor and swap hid it)."""
    out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    pressure = 100.0 - float(m.group(1)) if m else 0.0
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", vm).group(1))
    get = lambda k: int(re.search(rf"{k}:\s+(\d+)", vm).group(1))
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    sm = re.search(r"used = ([\d.]+)M", swap)
    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    demand = (get("Pages wired down") + get("Anonymous pages") + get("Pages stored in compressor")) * page
    demand += float(sm.group(1)) * 2**20 if sm else 0.0
    return max(pressure, 100.0 * demand / total)


def cpu_used() -> float:
    return 100.0 * os.getloadavg()[0] / os.cpu_count()


def main():
    jobs_path = Path(sys.argv[1])
    cap = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 75.0
    hard = float(sys.argv[sys.argv.index("--hard") + 1]) if "--hard" in sys.argv else 90.0
    read = lambda: [l.strip() for l in jobs_path.read_text().splitlines() if l.strip() and not l.strip().startswith("#")]
    queue = read()
    n_read = len(queue)
    log = open(str(jobs_path) + ".log", "a", buffering=1)
    say = lambda s: log.write(f"{time.strftime('%H:%M:%S')} {s}\n")
    pause_mode = "--pause" in sys.argv
    headroom = 10.0 if pause_mode else 0.0      # a new job grows after it starts; leave it room
    running: list[tuple[subprocess.Popen, str, float]] = []
    paused: set[int] = set()
    last_start = last_change = 0.0
    say(f"POOL start: {len(queue)} jobs, cap {cap}%, hard {hard}%{', pause on CPU' if pause_mode else ''}")
    while queue or running:
        new = read()[n_read:]                    # lines appended to the jobs file join the queue
        if new:
            queue += new
            n_read += len(new)
            say(f"QUEUED {len(new)} appended job(s)")
        for p, cmd, t in list(running):
            if p.poll() is not None:
                running.remove((p, cmd, t))
                paused.discard(p.pid)
                say(f"END rc={p.returncode} after {time.time() - t:.0f}s: {cmd[:100]}")
        ram, cpu = ram_used(), cpu_used()
        active = [r for r in running if r[0].pid not in paused]
        settled = time.time() - last_change > SETTLE_S
        if ram > cap and len(running) > 1:
            p, cmd, t = running.pop()
            if p.pid in paused:
                os.killpg(p.pid, signal.SIGCONT)
                paused.discard(p.pid)
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(5)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            queue.insert(0, cmd)
            last_change = time.time()
            say(f"BACK OFF (ram {ram:.0f}%, cpu {cpu:.0f}%): stopped and requeued {cmd[:100]}")
        elif cpu > cap and len(active) > 1 and not pause_mode:
            p, cmd, t = running.pop()
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(5)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            queue.insert(0, cmd)
            say(f"BACK OFF (ram {ram:.0f}%, cpu {cpu:.0f}%): stopped and requeued {cmd[:100]}")
        elif cpu > cap and len(active) > 1 and settled:
            p, cmd, t = active[-1]
            os.killpg(p.pid, signal.SIGSTOP)
            paused.add(p.pid)
            last_change = time.time()
            say(f"PAUSE (ram {ram:.0f}%, cpu {cpu:.0f}%, {len(paused)} paused): {cmd[:100]}")
        elif ram > hard and running:
            p, cmd, _ = running.pop()
            os.killpg(p.pid, signal.SIGKILL)
            say(f"HARD STOP (ram {ram:.0f}%): killed {cmd[:100]}; pool ends")
            break
        elif paused and ram < cap and cpu < cap - 10 and settled:
            p, cmd, t = next(r for r in running if r[0].pid in paused)
            os.killpg(p.pid, signal.SIGCONT)
            paused.discard(p.pid)
            last_change = time.time()
            say(f"RESUME (ram {ram:.0f}%, cpu {cpu:.0f}%, {len(paused)} paused): {cmd[:100]}")
        elif queue and not paused and ram < cap - headroom and cpu < cap and settled and time.time() - last_start > RAMP_S:
            cmd = queue.pop(0)
            p = subprocess.Popen(cmd, shell=True, start_new_session=True,
                                 stdout=log, stderr=subprocess.STDOUT)
            running.append((p, cmd, time.time()))
            last_start = last_change = time.time()
            say(f"START (ram {ram:.0f}%, cpu {cpu:.0f}%, now {len(running)} running): {cmd[:100]}")
        time.sleep(TICK_S)
    say("POOL DONE")


if __name__ == "__main__":
    main()
