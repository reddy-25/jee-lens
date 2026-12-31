"""Run a plan of eval chunks politely on a shared machine.

Each chunk takes the machine-wide heavy-job lock (~/.ai-projects-heavy.lock, created with mkdir), runs one
`jee-lens eval ... --limit N`, releases the lock (also on failure) and pauses so other jobs get a turn.
Runs are resumable by name, so the plan can be restarted at any time.

    python scripts/eval_driver.py scripts/eval_plan.txt
    python scripts/eval_driver.py --hosted scripts/eval_plan_hosted.txt   # gateway models: no lock

A chunk that stops on a provider outage or an exhausted free quota (exit 3) keeps what finished and is left
out of the done file, so rerunning the plan the next day resumes it.
Plan file: one `jee-lens` argument string per line; `#` comments. A line with `--prepare-only` runs once.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

LOCK = Path.home() / ".ai-projects-heavy.lock"
PAUSE_S = 60
POLL_S = 5


def acquire(label: str) -> None:
    last = ""
    while True:
        try:
            LOCK.mkdir()
        except FileExistsError:
            owner = (LOCK / "owner").read_text().strip() if (LOCK / "owner").exists() else "?"
            if owner != last:
                print(f"lock busy ({owner}); waiting", flush=True)
                last = owner
            time.sleep(POLL_S)
            continue
        (LOCK / "owner").write_text(f"jee-lens {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {label}\n")
        return


def release() -> None:
    for p in (LOCK / "owner",):
        p.unlink(missing_ok=True)
    LOCK.rmdir()


def chunk(args: list[str]) -> int:
    """Run one chunk; return the number of items processed (0 = run finished)."""
    proc = subprocess.run(
        [str(Path(sys.executable).parent / "jee-lens"), *args], capture_output=True, text=True
    )
    sys.stdout.write(proc.stdout[-3000:])
    if proc.returncode != 0:
        sys.stdout.write(proc.stderr[-3000:])
        raise RuntimeError(f"jee-lens exited {proc.returncode}")
    for line in proc.stdout.splitlines():
        if line.startswith('{"processed"'):
            return int(json.loads(line)["processed"])
    return 0


def main(plan_path: str, hosted: bool = False) -> None:
    lines = [ln.strip() for ln in Path(plan_path).read_text().splitlines()]
    # Finished lines are recorded so a restarted driver skips them (eval runs also resume by name).
    done_file = Path(plan_path).with_suffix(".done")
    done = set(done_file.read_text().splitlines()) if done_file.exists() else set()
    for line in [ln for ln in lines if ln and not ln.startswith("#")]:
        if line in done:
            continue
        args = shlex.split(line)
        once = "--prepare-only" in args
        limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 0
        failed = False
        while True:
            if not hosted:
                acquire(" ".join(args[:3]))
            try:
                print(f"[{datetime.now():%H:%M}] {line}", flush=True)
                processed = chunk(args)
            except RuntimeError as exc:
                # Leave the line out of the done file (a rerun resumes it) and go on with the plan.
                print(f"FAILED ({exc}): {line}", flush=True)
                failed = True
                break
            finally:
                if not hosted:
                    release()
            # A chunk that did less than its limit has finished the run; no need to come back.
            if once or processed == 0 or (limit and processed < limit):
                break
            time.sleep(PAUSE_S)
        if not failed:
            with done_file.open("a") as f:
                f.write(line + "\n")
        time.sleep(PAUSE_S)


if __name__ == "__main__":
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    main(next(a for a in sys.argv[1:] if not a.startswith("--")), hosted="--hosted" in flags)
