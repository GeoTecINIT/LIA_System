"""Optional ``.env`` file loading for the server and node entry points.

Configuration in LIA_System is read exclusively from environment variables (see
``docs/configuration.md``). This module lets a developer keep those variables in
``.env`` files during local development instead of exporting them by hand, without
making ``python-dotenv`` a hard dependency of the package.
"""
from __future__ import annotations

from pathlib import Path


def load_env_files(component: str) -> None:
    """Load ``.env`` files for a component into the process environment.

    Two files are read, in order: the repository-root ``.env`` followed by
    ``{component}/.env``. Both use ``override=False``, so a variable already
    present in the real environment always wins over the file -- this is what
    makes the Docker Compose ``environment:`` blocks authoritative inside
    containers.

    The whole operation is a no-op when ``python-dotenv`` is not installed. It is
    an optional development convenience, not a runtime requirement, and is
    deliberately absent from ``requirements.txt``.

    Args:
        component: Sub-directory to look for a second ``.env`` in, e.g. ``"server"``
            or ``"node"``.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(".env"), override=False)
        load_dotenv(Path(f"{component}/.env"), override=False)
    except ImportError:
        # python-dotenv is an optional dev-time convenience. In production the
        # variables come from the container environment, so silently doing
        # nothing is the correct behaviour.
        pass
