#!/usr/bin/env python3
"""Waits for the resumed batch2 run to finish, then runs the failed jobs at x2.

Queue order at the back of the list:
  1. the 26 jobs that failed before job 57 in the original run (from the backup queue)
  2. the jobs that failed in the resumed run (batch2_resume57_log.txt)

Both are written to batch2_requeue_x2.jsonl and run with image_video_extractor1.0.py.
"""
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

RESUME_PID = 8119
ORIG_JOBS = "batch2_jobs_backup_20261225_062649.jsonl"
ORIG_LOG = "batch2_log_backup_20261225_062649.txt"
RESUME_JOBS = "batch2_jobs_from57_x2.jsonl"
RESUME_LOG = "batch2_resume57_log.txt"
OUT_QUEUE = "batch2_requeue_x2.jsonl"
OUT_LOG = "batch2_requeue_log.txt"
CUTOFF = 56  # original jobs 1..56; job 57 is already in the resumed queue


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_jobs(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def failed_indices(log_path, total):
    pat = re.compile(rf"^\[FAIL (\d+)/{total}\]")
    out = []
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                out.append(int(m.group(1)))
    return out


def main():
    # 1. wait for the resumed run to finish
    while pid_alive(RESUME_PID):
        time.sleep(30)

    orig_jobs = read_jobs(ORIG_JOBS)
    orig_fails = [i for i in failed_indices(ORIG_LOG, 170) if i <= CUTOFF]

    resume_jobs = read_jobs(RESUME_JOBS)
    resume_fails = failed_indices(RESUME_LOG, len(resume_jobs))

    queue = []
    for i in orig_fails:
        job = dict(orig_jobs[i - 1])
        job["upscale_factor"] = 2
        job["_requeued_from"] = f"original job {i}"
        queue.append(job)
    for i in resume_fails:
        job = dict(resume_jobs[i - 1])
        job["upscale_factor"] = 2
        job["_requeued_from"] = f"resumed job {i} (original {i + 56})"
        queue.append(job)

    with open(OUT_QUEUE, "w", encoding="utf-8") as f:
        for job in queue:
            f.write(json.dumps(job) + "\n")

    with open(OUT_LOG, "w", encoding="utf-8") as log:
        log.write(f"requeue: {len(orig_fails)} original failures + {len(resume_fails)} resumed failures = {len(queue)} jobs\n")
        log.flush()
        if not queue:
            log.write("nothing to requeue\n")
            return
        env = dict(os.environ)
        env["PATH"] = os.path.expanduser("~/.deno/bin") + ":" + env.get("PATH", "")
        env["SOAKINGARRI_S3_BUCKET"] = "meme.images"
        subprocess.run(["caffeinate", "-i", "python3", "image_video_extractor1.0.py", OUT_QUEUE],
                       stdout=log, stderr=subprocess.STDOUT, env=env)


if __name__ == "__main__":
    main()
