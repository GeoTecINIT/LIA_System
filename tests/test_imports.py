"""Smoke test that the executable entry points import cleanly.

Cheap but valuable: the server and node modules run module-level code at import
time -- ``.env`` loading, logging configuration and the environment-variable reads
in their ``models`` modules -- so an import failure here catches a broken
dependency, a circular import or a malformed default before anything is deployed.
"""
from __future__ import annotations

import importlib


def test_public_module_entrypoints_import() -> None:
    """Every ``python -m`` entry point imports without error."""
    for module_name in [
        "lia_system.node.cluster_node",
        "lia_system.server.cluster_server",
        "lia_system.examples.generate_synthetic_data",
    ]:
        assert importlib.import_module(module_name)
