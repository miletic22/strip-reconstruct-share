"""Run heavy jobs in parallel only while the Mac has room; back off when it does not.

    python3 tools/run_pool.py <jobs.txt> [--cap 75] [--hard 90]

jobs.txt: one shell command per line (# comments allowed); a line's commands that depend on
each other are joined with && on that line. Lines appended to the file while the pool runs
are queued after the others (so later work joins the same guarded queue). Every 5 s:
  * RAM used % (100 - memory_pressure's free %) and CPU % (1-minute load / cores);
  * if both are under --cap and no job started in the last 90 s (its memory has to ramp up
    first), the next job starts;
  * if either is over --cap and more than one job runs, the newest job is stopped (whole
    process group) and put back at the front of the queue;
  * if RAM is over --hard with one job left, it is stopped and the pool ends.
Several parallel pile runs hung and rebooted this machine on 2026-10-31; this is the guard.
Log: <jobs.txt>.log. Uses only the standard library."""
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

RAMP_S, TICK_S = 90, 5


def ram_used() -> float:
    out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    return 100.0 - float(m.group(1)) if m else 0.0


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
    running: list[tuple[subprocess.Popen, str, float]] = []
    last_start = 0.0
    say(f"POOL start: {len(queue)} jobs, cap {cap}%, hard {hard}%")
    while queue or running:
        new = read()[n_read:]                    # lines appended to the jobs file join the queue
        if new:
            queue += new
            n_read += len(new)
            say(f"QUEUED {len(new)} appended job(s)")
        for p, cmd, t in list(running):
            if p.poll() is not None:
                running.remove((p, cmd, t))
                say(f"END rc={p.returncode} after {time.time() - t:.0f}s: {cmd[:100]}")
        ram, cpu = ram_used(), cpu_used()
        if (ram > cap or cpu > cap) and len(running) > 1:
            p, cmd, t = running.pop()
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(5)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            queue.insert(0, cmd)
            say(f"BACK OFF (ram {ram:.0f}%, cpu {cpu:.0f}%): stopped and requeued {cmd[:100]}")
        elif ram > hard and running:
            p, cmd, _ = running.pop()
            os.killpg(p.pid, signal.SIGKILL)
            say(f"HARD STOP (ram {ram:.0f}%): killed {cmd[:100]}; pool ends")
            break
        elif queue and ram < cap and cpu < cap and time.time() - last_start > RAMP_S:
            cmd = queue.pop(0)
            p = subprocess.Popen(cmd, shell=True, start_new_session=True,
                                 stdout=log, stderr=subprocess.STDOUT)
            running.append((p, cmd, time.time()))
            last_start = time.time()
            say(f"START (ram {ram:.0f}%, cpu {cpu:.0f}%, now {len(running)} running): {cmd[:100]}")
        time.sleep(TICK_S)
    say("POOL DONE")


if __name__ == "__main__":
    main()
