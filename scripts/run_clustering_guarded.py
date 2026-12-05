#!/usr/bin/env python3
"""Run one clustering configuration with memory and elapsed-time safeguards.

Examples (arguments after -- are passed to the selected script):
    py -3.12 scripts/run_clustering_guarded.py --model classical -- --configs kmeans_k5 --n-jobs 2
    py -3.12 scripts/run_clustering_guarded.py --model dec -- --ks 5 --threads 2

The supervisor terminates its own child process tree if available system memory
stays below the threshold or the timeout is reached. It cannot guarantee recovery
from an OS-level kill or prevent every sudden allocation spike. Run one config at
a time; completed earlier configurations are not touched.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

try:
    import psutil
except ImportError:
    sys.exit("Memory guard requires psutil: install it in the active Python environment.")


def stop_tree(process):
    try:
        root = psutil.Process(process.pid)
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    targets = children + [root]
    for child in reversed(targets):
        try:
            child.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(targets, timeout=5)
    for child in alive:
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.wait_procs(alive, timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["classical", "dec"], required=True)
    parser.add_argument("--min-available-mb", type=int, default=512,
                        help="minimum available system memory in MiB (default: 512)")
    parser.add_argument("--timeout-minutes", type=float, default=30,
                        help="maximum wall time for this child run (default: 30 minutes)")
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument("--low-checks", type=int, default=3,
                        help="consecutive low-memory observations before stopping (default: 3)")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="child arguments after --")
    args = parser.parse_args()
    if args.min_available_mb < 1 or args.timeout_minutes <= 0 or args.poll_seconds <= 0 or args.low_checks < 1:
        parser.error("threshold, timeout, poll interval and low-check count must be positive")
    child_args = args.args[1:] if args.args[:1] == ["--"] else args.args
    # Require exactly one configuration/K and seed: an interruption can then
    # affect only the current run, not later independent configurations.
    if args.model == "classical":
        if "--configs" not in child_args:
            parser.error("classical runs require --configs followed by exactly one configuration")
        pos = child_args.index("--configs")
        if pos + 1 >= len(child_args) or child_args[pos + 1].startswith("-") or (pos + 2 < len(child_args) and not child_args[pos + 2].startswith("-")):
            parser.error("pass exactly one configuration after --configs")
    else:
        if "--ks" not in child_args:
            parser.error("DEC runs require --ks followed by exactly one K")
        pos = child_args.index("--ks")
        if pos + 1 >= len(child_args) or child_args[pos + 1].startswith("-") or (pos + 2 < len(child_args) and not child_args[pos + 2].startswith("-")):
            parser.error("pass exactly one K after --ks")
    if "--seeds" in child_args:
        pos = child_args.index("--seeds")
        if pos + 1 >= len(child_args) or child_args[pos + 1].startswith("-") or (pos + 2 < len(child_args) and not child_args[pos + 2].startswith("-")):
            parser.error("pass exactly one seed after --seeds")

    script = Path(__file__).resolve().with_name(
        "26_user_clusters.py" if args.model == "classical" else "27_dec_clusters.py"
    )
    threshold = args.min_available_mb * 1024 * 1024
    available = psutil.virtual_memory().available
    if available < threshold:
        print(f"Not starting: available memory {available / 1024**2:.0f} MiB is below {args.min_available_mb} MiB.", flush=True)
        return 2
    print(f"Starting {script.name}; available memory {available / 1024**2:.0f} MiB; "
          f"stop below {args.min_available_mb} MiB for {args.low_checks} checks; "
          f"timeout {args.timeout_minutes:g} minutes.", flush=True)
    child = subprocess.Popen([sys.executable, "-u", str(script), *child_args])
    started = time.monotonic()
    low = 0
    try:
        while child.poll() is None:
            time.sleep(args.poll_seconds)
            if child.poll() is not None:
                break
            available = psutil.virtual_memory().available
            low = low + 1 if available < threshold else 0
            reason = None
            if low >= args.low_checks:
                reason = f"available memory remained low ({available / 1024**2:.0f} MiB)"
            elif time.monotonic() - started >= args.timeout_minutes * 60:
                reason = f"timeout of {args.timeout_minutes:g} minutes reached"
            if reason:
                print(f"Stopping child: {reason}. Completed earlier outputs are unchanged; inspect current outputs before retrying.", file=sys.stderr, flush=True)
                stop_tree(child)
                return 2
    except KeyboardInterrupt:
        print("Interrupted; stopping the launched child process tree.", file=sys.stderr, flush=True)
        stop_tree(child)
        return 130
    code = child.wait()
    if code:
        print(f"Child exited with code {code}; inspect its output before retrying.", file=sys.stderr, flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
