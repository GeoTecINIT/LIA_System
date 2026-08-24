"""Pytest configuration shared by the whole suite.

Puts ``src/`` on ``sys.path`` so the tests import ``lia_system`` from the working
tree rather than from an installed copy. This duplicates the ``pythonpath``
setting in ``pyproject.toml`` on purpose: the pyproject setting covers ordinary
``pytest`` runs, while this file also covers invocations that bypass the project
configuration (running a single test file from an IDE, for instance).

The suite deliberately requires no fixtures beyond pytest's own ``tmp_path`` and
``monkeypatch``. Nothing here starts a broker, a Docker daemon or a TensorFlow
session.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
