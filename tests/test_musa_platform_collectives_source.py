# SPDX-License-Identifier: Apache-2.0
"""GPU-less source contract for the MUSA custom-op collective opt-in."""

import ast
import unittest
from pathlib import Path

PLATFORM_PY = Path(__file__).resolve().parents[1] / "vllm_musa" / "platform.py"


class TestMusaPlatformCollectivesContract(unittest.TestCase):
    def test_source_platform_opts_into_custom_op_collectives(self) -> None:
        """MUSAPlatformBase must override use_custom_op_collectives() -> True."""
        self.assertTrue(PLATFORM_PY.is_file(), f"missing platform file: {PLATFORM_PY}")
        tree = ast.parse(
            PLATFORM_PY.read_text(encoding="utf-8"), filename=str(PLATFORM_PY)
        )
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
            "upstream vLLM defaults to False.",
        )
        decorators = [getattr(d, "id", None) for d in fn.decorator_list]
        self.assertIn(
            "classmethod", decorators, "use_custom_op_collectives must be a classmethod"
        )
        returns = [node for node in fn.body if isinstance(node, ast.Return)]
        self.assertEqual(len(returns), 1, "expected a single `return True`")
        self.assertIsInstance(returns[0].value, ast.Constant)
        self.assertIs(returns[0].value.value, True)


if __name__ == "__main__":
    unittest.main()
