from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "third_party/vllm/vllm/distributed/kv_transfer/kv_connector/v1"


def test_observe_skips_connectors_without_prom_metrics() -> None:
    path = CONNECTOR / "multi_connector.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MultiKVConnectorPromMetrics"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "observe"
    )
    namespace = {}
    exec(compile(ast.Module([method], []), str(path), "exec"), namespace)
    collector = Mock()
    metrics = SimpleNamespace(_prom_metrics={"enabled": collector})
    stats = {"ignored": {"bytes": 9}, "enabled": {"bytes": 42}}
    namespace["observe"](metrics, stats, engine_idx=3)
    collector.observe.assert_called_once_with(stats["enabled"], 3)
