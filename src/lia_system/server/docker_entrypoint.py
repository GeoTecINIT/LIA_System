"""Docker entrypoint that restarts the server on unexpected failure."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

PIDFILE = "/tmp/server.pid"


def write_pid(pid: int) -> None:
    with open(PIDFILE, "w") as f:
        f.write(str(pid))


def remove_pid() -> None:
    try:
        os.remove(PIDFILE)
    except FileNotFoundError:
        pass


def main() -> None:
    child_proc = None

    def forward_signal(signum: int, _frame) -> None:
        if child_proc is not None:
            child_proc.send_signal(signum)

    signal.signal(signal.SIGINT, forward_signal)
    signal.signal(signal.SIGTERM, forward_signal)

    while True:
        print("Starting server cluster_server...", flush=True)
        child_proc = subprocess.Popen([sys.executable, "-m", "lia_system.server.cluster_server"])
        write_pid(child_proc.pid)
        try:
            exit_code = child_proc.wait()
        except KeyboardInterrupt:
            child_proc.send_signal(signal.SIGINT)
            exit_code = child_proc.wait()
        finally:
            remove_pid()
            child_proc = None

        if exit_code == 0:
            print("Server exited cleanly.", flush=True)
            sys.exit(0)

        print(f"Server exited with code {exit_code}. Restarting in 5s...", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
