#!/usr/bin/env python3
"""Live progress monitor for the batch2 run. Read-only: it never touches the job.

Usage:  python3 batch2_progress.py [--pid 74346] [--interval 2]
Stop with Ctrl+C.
"""
import argparse
import os
import re
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "batch2_log.txt")
JOBS = os.path.join(HERE, "batch2_jobs.jsonl")
LINE_RE = re.compile(r"^\[(OK|FAIL) (\d+)/(\d+)\](.*)$")
ADDED_RE = re.compile(r"added images=(\d+), clips=(\d+)")
BAR_W = 40
START_DONE = [0]  # jobs already finished when the monitor started


def pid_alive(pid):
    if not pid:
        return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def fmt_age(seconds):
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def read_state():
    ok = fail = images = clips = 0
    total = None
    last_idx = 0
    last_line = ""
    fail_reasons = {}
    try:
        with open(LOG, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except FileNotFoundError:
        lines = []
    for raw in lines:
        line = raw.rstrip("\n")
        m = LINE_RE.match(line)
        if not m:
            continue
        status, idx, tot, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        total = tot
        last_idx = max(last_idx, idx)
        last_line = line
        if status == "OK":
            ok += 1
            a = ADDED_RE.search(rest)
            if a:
                images += int(a.group(1))
                clips += int(a.group(2))
        else:
            fail += 1
            reason = rest.strip().split(":")[0][:60] if ":" in rest else rest.strip()[:60]
            # group by the first meaningful error text
            if "yt-dlp" in rest:
                key = "yt-dlp download failed"
            elif "NotImplementedError" in rest or "conv_forward" in rest:
                key = "Real-ESRGAN conv/backend error"
            else:
                key = (rest.split("failed:")[-1].strip() if "failed:" in rest else reason)[:60] or "unknown"
            fail_reasons[key] = fail_reasons.get(key, 0) + 1
    if total is None:
        total = count_jobs()
    done = ok + fail
    try:
        mtime = os.path.getmtime(LOG)
    except FileNotFoundError:
        mtime = None
    return dict(ok=ok, fail=fail, done=done, total=total, images=images,
                clips=clips, last_idx=last_idx, last_line=last_line,
                mtime=mtime, fail_reasons=fail_reasons)


def count_jobs():
    try:
        with open(JOBS, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except FileNotFoundError:
        return 0


def render(state, pid, started):
    now = time.time()
    s = state
    total = s["total"] or 1
    frac = min(s["done"] / total, 1.0)
    filled = int(BAR_W * frac)
    bar = "#" * filled + "-" * (BAR_W - filled)
    elapsed = now - started

    # rate counts only jobs finished while this monitor has been watching
    new_done = s["done"] - START_DONE[0]
    rate = new_done / elapsed * 60 if elapsed > 0 and new_done > 0 else 0.0
    remaining = s["total"] - s["done"]
    eta = f"~{remaining / rate:.0f} min" if rate > 0 else "n/a"

    stale = (now - s["mtime"]) if s["mtime"] else None
    alive = pid_alive(pid)
    if stale is not None and stale > 600:
        status = f"STALLED? no log update for {fmt_age(stale)}"
    else:
        status = "running" if alive is not False else "process not running"

    lines = []
    lines.append("=" * 72)
    lines.append(" batch2 progress  (" + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + ")")
    lines.append("=" * 72)
    lines.append(f" [{bar}] {s['done']}/{s['total']}  {frac * 100:5.1f}%")
    lines.append("")
    lines.append(f" OK        {s['ok']:>5}")
    lines.append(f" FAILED    {s['fail']:>5}")
    lines.append(f" Remaining {remaining:>5}")
    lines.append(f" Images    {s['images']:>5}   Clips {s['clips']:>5}")
    lines.append("")
    pid_txt = f"pid {pid} " + ("alive" if alive else "gone") if pid else "pid not given"
    lines.append(f" Status    {status}   ({pid_txt})")
    lines.append(f" Last log  {fmt_age(stale) + ' ago' if stale is not None else 'no log file'}")
    lines.append(f" Rate      {rate:.1f} jobs/min   ETA {eta}")
    lines.append("")
    lines.append(" Last line:")
    lines.append("   " + (s["last_line"][:110] or "(none yet)"))
    if s["fail_reasons"]:
        lines.append("")
        lines.append(" Top failure causes:")
        for reason, n in sorted(s["fail_reasons"].items(), key=lambda kv: -kv[1])[:4]:
            lines.append(f"   {n:>3}x  {reason}")
    lines.append("")
    lines.append(" Ctrl+C to stop monitoring (the batch is not affected).")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=8119, help="PID of the running batch")
    ap.add_argument("--log", default=os.path.join(HERE, "batch2_resume57_log.txt"),
                    help="log file the batch writes to")
    ap.add_argument("--jobs", default=os.path.join(HERE, "batch2_jobs_from57_x2.jsonl"),
                    help="job queue file")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between refreshes")
    args = ap.parse_args()
    global LOG, JOBS
    LOG, JOBS = args.log, args.jobs

    started = time.time()
    START_DONE[0] = read_state()["done"]
    try:
        while True:
            state = read_state()
            out = render(state, args.pid, started)
            # clear screen and move cursor home (works in VS Code's terminal)
            sys.stdout.write("\033[2J\033[H" + out + "\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped monitoring.")


if __name__ == "__main__":
    main()
