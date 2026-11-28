"""Run independent tasks in child processes while keeping host headroom.

Rules (shared host): keep at least 10 % of RAM available and at least 10 % of CPU
capacity idle. New tasks start only with headroom; under memory pressure the most
recently started child is killed and requeued with one worker fewer. A child that
exceeds its RSS cap or wall-clock limit is killed and reported, never retried
indefinitely.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import traceback


def meminfo_kib():
    try:
        values = {}
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, rest = line.split(":", 1)
                values[key] = int(rest.split()[0])
        return values["MemTotal"], values["MemAvailable"]
    except (OSError, KeyError, ValueError):
        return None


def rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def load_average():
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return 0.0


def headroom(per_task_mib, reserve):
    """True if one more single-threaded task keeps the reserves."""
    info = meminfo_kib()
    if info is not None:
        total, available = info
        if available - per_task_mib * 1024 < reserve * total:
            return False
    cpus = os.cpu_count() or 1
    return load_average() + 1 <= (1 - reserve) * cpus


def memory_pressure(reserve):
    info = meminfo_kib()
    return info is not None and info[1] < reserve * info[0]


def default_workers(per_task_mib=500, reserve=0.10):
    cpus = os.cpu_count() or 1
    by_cpu = int((1 - reserve) * cpus - load_average())
    info = meminfo_kib()
    by_mem = by_cpu if info is None else int((info[1] - reserve * info[0]) / (per_task_mib * 1024))
    return max(1, min(by_cpu, by_mem))


def _child(fn, args, conn):
    try:
        conn.send(("ok", fn(*args)))
    except BaseException as exc:  # noqa: BLE001 - report every failure to the parent
        conn.send(("error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
    finally:
        conn.close()


def run_parallel(fn, tasks, workers, *, per_task_mib=500, rss_cap_mib=3000, reserve=0.10,
                 task_timeout=None, poll=1.0, log=print, max_requeues=2):
    """Map ``fn(*args)`` over ``tasks`` = [(key, args), ...]; returns {key: result}.

    A failed task maps to {"error": text}. Results are returned in completion order.
    """
    context = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    queue = list(tasks)
    requeues = {}
    running, results = {}, {}
    limit = max(1, int(workers))
    last_wait_log = 0.0
    while queue or running:
        while queue and len(running) < limit:
            if running and not headroom(per_task_mib, reserve):
                break
            if not running and not headroom(per_task_mib, reserve):
                if time.monotonic() - last_wait_log > 60:
                    log("waiting for CPU/RAM headroom before starting the next task")
                    last_wait_log = time.monotonic()
                break
            key, args = queue.pop(0)
            parent, child = context.Pipe(duplex=False)
            process = context.Process(target=_child, args=(fn, args, child), daemon=True)
            process.start()
            child.close()
            running[key] = (process, parent, time.monotonic(), args)
            log(f"start {key} (pid {process.pid}, running {len(running)}/{limit})")
        for key in list(running):
            process, conn, started, args = running[key]
            outcome = None
            if conn.poll():
                try:
                    status, value = conn.recv()
                    outcome = value if status == "ok" else {"error": value}
                except EOFError:
                    outcome = {"error": f"child exited without a result (code {process.exitcode})"}
                process.join(timeout=30)
            elif not process.is_alive():
                process.join()
                outcome = {"error": f"child exited without a result (code {process.exitcode})"}
            elif rss_mib(process.pid) > rss_cap_mib:
                process.kill()
                process.join()
                outcome = {"error": f"killed: RSS above {rss_cap_mib} MiB"}
            elif task_timeout is not None and time.monotonic() - started > task_timeout:
                process.kill()
                process.join()
                outcome = {"error": f"killed: wall time above {task_timeout} s"}
            if outcome is not None:
                conn.close()
                del running[key]
                results[key] = outcome
                state = "FAILED" if isinstance(outcome, dict) and "error" in outcome else "done"
                log(f"{state} {key} after {time.monotonic() - started:.1f} s")
        if running and memory_pressure(reserve):
            key = max(running, key=lambda k: running[k][2])
            process, conn, _, args = running.pop(key)
            process.kill()
            process.join()
            conn.close()
            limit = max(1, len(running))
            requeues[key] = requeues.get(key, 0) + 1
            if requeues[key] > max_requeues:
                results[key] = {"error": "killed repeatedly under host memory pressure"}
                log(f"FAILED {key}: memory pressure, requeue limit reached")
            else:
                queue.insert(0, (key, args))
                log(f"memory pressure: killed {key}, requeued; worker limit now {limit}")
        time.sleep(poll)
    return results
