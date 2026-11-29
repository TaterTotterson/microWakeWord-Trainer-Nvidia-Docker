#!/usr/bin/env python3
"""Supervise one watcher job, including workers that create separate sessions."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Process:
    parent: int
    group: int
    started: str


def process_table() -> dict[int, Process]:
    output = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,pgid=,stat=,lstart="], text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    table = {}
    for line in output.splitlines():
        fields = line.split(None, 4)
        if len(fields) == 5 and not fields[3].startswith("Z"):
            pid, parent, group, _, started = fields
            table[int(pid)] = Process(int(parent), int(group), started)
    return table


class JobProcesses:
    def __init__(self, root: int):
        self.root = root
        self.known: dict[int, Process] = {}

    def refresh(self) -> dict[int, Process]:
        table = process_table()
        # Remember detached workers after their immediate parent exits. Start
        # time checks prevent a recycled PID from becoming a shutdown target.
        owned = {
            pid for pid, old in self.known.items()
            if pid in table and table[pid].started == old.started
        }
        # Popen creates a new session for the job, so this group belongs only
        # to that job, even after its root process exits.
        owned.update(pid for pid, item in table.items() if item.group == self.root)
        while True:
            children = {pid for pid, item in table.items() if item.parent in owned}
            if children <= owned:
                break
            owned.update(children)
        self.known = {pid: table[pid] for pid in owned}
        return self.known

    def send(self, signum: int, sent: set[tuple[int, str]] | None = None) -> None:
        # Notify the job shell before terminating its children, so its
        # cancellation trap runs instead of reporting a training failure.
        for pid in sorted(self.known, key=lambda value: (value != self.root, value)):
            identity = (pid, self.known[pid].started)
            if sent is not None and identity in sent:
                continue
            try:
                os.kill(pid, signum)
            except ProcessLookupError:
                pass
            if sent is not None:
                sent.add(identity)


def stop_job(proc: subprocess.Popen, tree: JobProcesses, grace: float) -> None:
    deadline = time.monotonic() + grace
    sent: set[tuple[int, str]] = set()
    while tree.refresh():
        tree.send(signal.SIGTERM, sent)
        proc.poll()
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)

    deadline = time.monotonic() + 2.0
    while tree.refresh():
        tree.send(signal.SIGKILL)
        proc.poll()
        if time.monotonic() >= deadline:
            raise RuntimeError("Could not stop watcher job processes: " + str(sorted(tree.known)))
        time.sleep(0.05)
    proc.wait(timeout=2.0)


def supervise(command: list[str], parent: int, grace: float) -> int:
    cancelled = 0

    def request_stop(signum, _frame):
        nonlocal cancelled
        cancelled = cancelled or signum

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, request_stop)

    # Survive the watcher itself being killed, including its process group.
    # The parent check below then shuts down the job and detached TTS workers.
    if os.getpgrp() != os.getpid():
        os.setsid()
    original_parent = process_table().get(parent)
    if cancelled or os.getppid() != parent or original_parent is None:
        return 128 + (cancelled or signal.SIGTERM)

    proc = subprocess.Popen(command, start_new_session=True)
    tree = JobProcesses(proc.pid)
    try:
        while True:
            tree.refresh()
            current_parent = process_table().get(parent)
            if (os.getppid() != parent or current_parent is None
                    or current_parent.started != original_parent.started):
                cancelled = cancelled or signal.SIGTERM
            if cancelled or proc.poll() is not None:
                break
            time.sleep(0.5)
    finally:
        stop_job(proc, tree, grace)
    if cancelled:
        return 128 + cancelled
    return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode


def stop_grace(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or not 0 <= seconds <= 60:
        raise argparse.ArgumentTypeError("Stop grace must be between 0 and 60 seconds")
    return seconds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--grace-seconds", type=stop_grace, default=5.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A job command is required")
    return supervise(command, args.parent_pid, args.grace_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
