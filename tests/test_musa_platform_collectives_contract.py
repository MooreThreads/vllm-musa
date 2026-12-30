# SPDX-License-Identifier: Apache-2.0
"""Contract tests for MUSA platform opt-in to custom-op collectives.

MCCPOD-3464: without `MUSAPlatformBase.use_custom_op_collectives() -> True`,
`GroupCoordinator.all_gather` / `reduce_scatter` take the direct Python path
and Dynamo (mode=3 fullgraph) traces into PyNccl's ctypes calls, failing with
`Unsupported method call ... PyCSimpleType.__new__` for TP>1 MTP draft models.

The source test is GPU-less and runs in normal unit-test environments. The
runtime test runs when the full MUSA stack (torchada/torch_musa/vllm_musa) is
importable, e.g. inside the MUSA image/CI runner.
"""

import ast
import os
import unittest
from pathlib import Path


class TestMusaPlatformCollectivesContract(unittest.TestCase):
    def _platform_path(self) -> Path:
        env = os.environ.get("VLLM_MUSA_PLATFORM_PY")
        if env:
            return Path(env)
        return Path(__file__).resolve().parents[1] / "vllm_musa" / "platform.py"

    def test_source_platform_opts_into_custom_op_collectives(self) -> None:
        """MUSAPlatformBase must override use_custom_op_collectives() -> True."""
        path = self._platform_path()
        self.assertTrue(path.is_file(), f"missing platform file: {path}")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        base = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "MUSAPlatformBase"
            ),
            None,
        )
        self.assertIsNotNone(base, "MUSAPlatformBase class not found")
        fn = next(
            (
                node
                for node in base.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "use_custom_op_collectives"
            ),
            None,
        )
        self.assertIsNotNone(
            fn,
            "MUSAPlatformBase must override use_custom_op_collectives(); "
            "upstream vLLM defaults to False and then TP collectives are not "
            "wrapped in torch.ops.vllm.* custom ops for Dynamo.",
        )
        decorators = [getattr(d, "id", None) for d in fn.decorator_list]
        self.assertIn(
            "classmethod", decorators, "use_custom_op_collectives must be a classmethod"
        )
        returns = [node for node in fn.body if isinstance(node, ast.Return)]
        self.assertEqual(len(returns), 1, "expected a single `return True`")
        self.assertIsInstance(returns[0].value, ast.Constant)
        self.assertIs(returns[0].value.value, True)

    def test_source_keep_custom_allreduce_opt_in(self) -> None:
        """The pre-existing MUSA use_custom_allreduce() opt-in must remain True."""
        path = self._platform_path()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        base = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "MUSAPlatformBase"
            ),
            None,
        )
        self.assertIsNotNone(base, "MUSAPlatformBase class not found")
        fn = next(
            (
                node
                for node in base.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "use_custom_allreduce"
            ),
            None,
        )
        self.assertIsNotNone(fn, "MUSAPlatformBase.use_custom_allreduce not found")
        returns = [node for node in fn.body if isinstance(node, ast.Return)]
        self.assertEqual(len(returns), 1)
        self.assertIsInstance(returns[0].value, ast.Constant)
        self.assertIs(returns[0].value.value, True)

    def test_runtime_platform_opts_in(self) -> None:
        """Both MUSA platform subclasses and current_platform must return True."""
        try:
            import torchada  # noqa: F401
            from vllm.platforms import current_platform

            from vllm_musa.platform import (
                MtmlMUSAPlatform,
                MUSAPlatformBase,
                NonMtmlMUSAPlatform,
            )
        except Exception as exc:  # pragma: no cover - depends on MUSA stack
            self.skipTest(f"MUSA runtime stack unavailable: {exc!r}")
        for cls in (MUSAPlatformBase, MtmlMUSAPlatform, NonMtmlMUSAPlatform):
            self.assertTrue(
                cls.use_custom_op_collectives(),
                f"{cls.__name__}.use_custom_op_collectives() must be True",
            )
        self.assertTrue(current_platform.use_custom_op_collectives())


if __name__ == "__main__":
    unittest.main()
