"""Bounded local queue runner.

This process does not spawn another agent, does not call a cloud API, and does
not raise its own spending. Agent launch requires both an explicit
spend_limit_usd in docs/overnight/TASK_QUEUE.json and the Cursor agent CLI on
PATH. Neither is assumed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "docs" / "overnight" / "TASK_QUEUE.json"
LOG_DIR = ROOT / "docs" / "overnight" / "logs"
LOCK_PATH = ROOT / "docs" / "overnight" / "runner.lock"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    import ctypes

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    return False


def acquire_lock() -> None:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.exists():
        try:
            owner = int(LOCK_PATH.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            owner = 0
        if pid_alive(owner):
            raise SystemExit(f"runner already locked by pid {owner}")
        LOCK_PATH.unlink()
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)


def release_lock() -> None:
    if LOCK_PATH.exists():
        LOCK_PATH.unlink()


def load_queue() -> dict:
    return json.loads(QUEUE_PATH.read_text(encoding="utf-8"))


def save_queue(queue: dict) -> None:
    QUEUE_PATH.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")


def agent_cli() -> str | None:
    for name in ("agent", "cursor-agent"):
        found = shutil_which(name)
        if found:
            return found
    return None


def shutil_which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def next_task(queue: dict) -> dict | None:
    done = {task["id"] for task in queue["tasks"] if task["status"] == "done"}
    for task in queue["tasks"]:
        if task["status"] not in {"todo", "failed"}:
            continue
        if task.get("retries", 0) >= queue["limits"]["max_retries"]:
            continue
        if all(dep in done for dep in task.get("depends_on", [])):
            return task
    return None


def run_verify(task: dict, log_path: Path) -> int:
    command = task.get("verify_command")
    if not command:
        return 0
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {command}\n")
        completed = subprocess.run(command, cwd=ROOT, shell=True, text=True, stdout=handle, stderr=subprocess.STDOUT)
        handle.write(f"\nexit {completed.returncode}\n")
        return completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LinuxAI overnight queue locally, one task at a time.")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--once", action="store_true", help="Consider at most one task, then stop.")
    args = parser.parse_args()
    queue = load_queue()
    limits = queue["limits"]
    if args.status:
        counts: dict[str, int] = {}
        for task in queue["tasks"]:
            counts[task["status"]] = counts.get(task["status"], 0) + 1
        print(json.dumps({"counts": counts, "agent_cli": agent_cli(), "spend_limit_usd": limits.get("spend_limit_usd")}, indent=2))
        return
    if limits.get("spend_limit_usd") is None or agent_cli() is None:
        print(
            "Agent orchestration is blocked. spend_limit_usd is unset or the Cursor agent CLI is not on PATH. "
            "This runner will not spawn an agent.",
            file=sys.stderr,
        )
    acquire_lock()
    started = time.monotonic()
    max_seconds = args.max_seconds if args.max_seconds is not None else limits["max_runtime_hours"] * 3600
    iterations = 0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        while iterations < limits["max_iterations"] and (time.monotonic() - started) < max_seconds:
            task = next_task(queue)
            if task is None or not task.get("verify_command"):
                print("no verifiable unblocked task remains")
                break
            iterations += 1
            log_path = LOG_DIR / f"{task['id']}.log"
            code = run_verify(task, log_path)
            if code == 0:
                task["status"] = "done"
                task["evidence"] = str(log_path.relative_to(ROOT))
            else:
                task["retries"] = int(task.get("retries", 0)) + 1
                task["status"] = "failed" if task["retries"] >= limits["max_retries"] else "todo"
                task["evidence"] = f"exit {code}; see {log_path.relative_to(ROOT)}"
            save_queue(queue)
            print(f"{task['id']} -> {task['status']}")
            if args.once:
                break
    finally:
        release_lock()


if __name__ == "__main__":
    main()
