"""Docker entrypoint that supervises and restarts the aggregation server.

Container image entry point, not something to run by hand -- start the server
directly with ``python -m lia_system.server.cluster_server`` outside Docker.

It exists for two reasons. First, resilience: a server that dies from a transient
fault (a broker outage that outlasts paho's reconnect, an out-of-memory kill
during training) is restarted after 5 seconds instead of leaving the container
dead. A clean exit is respected and not restarted, so a deliberate shutdown still
stops the container. Second, health checking: it writes the child's PID to
``/tmp/server.pid``, which is what the image's ``HEALTHCHECK`` signals to
determine liveness.

Signals are forwarded to the child so ``docker stop`` reaches the actual
server process and its graceful-shutdown handler runs, rather than killing only
this supervisor.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

# Read by the image's HEALTHCHECK to verify the supervised process is alive.
PIDFILE = "/tmp/server.pid"


def write_pid(pid: int) -> None:
    """Write the supervised child's PID to :data:`PIDFILE` for the healthcheck.

    Args:
        pid: Process id of the running child.
    """
    with open(PIDFILE, "w") as f:
        f.write(str(pid))


def remove_pid() -> None:
    """Delete the PID file, tolerating its absence.

    Called whenever the child exits so the healthcheck fails fast during the
    restart gap instead of reading a stale PID.
    """
    try:
        os.remove(PIDFILE)
    except FileNotFoundError:
        pass


def main() -> None:
    """Run the server in a subprocess, restarting it until it exits cleanly.

    Exit code 0 is treated as an intentional shutdown and propagated, ending the
    container. Any other exit code is treated as a crash and the server is
    restarted after a 5-second pause, which keeps a persistently failing process
    from spinning in a tight loop.
    """
    child_proc = None

    def forward_signal(signum: int, _frame) -> None:
        """Relay a signal to the supervised child so it can shut down cleanly."""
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
