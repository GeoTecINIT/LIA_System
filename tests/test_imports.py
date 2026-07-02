from __future__ import annotations

import importlib


def test_public_module_entrypoints_import() -> None:
    for module_name in [
        "lia_system.node.cluster_node",
        "lia_system.server.cluster_server",
        "lia_system.examples.generate_synthetic_data",
    ]:
        assert importlib.import_module(module_name)
