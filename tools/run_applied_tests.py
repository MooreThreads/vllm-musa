# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run tests from the applied ``third_party/vllm`` tree on a CPU-only host.

The MUSA series calls ``current_platform.is_musa()`` while importing
``vllm/model_executor/layers/quantization/__init__.py``, and ``Platform``
returns ``None`` for that attribute when no MUSA runtime defines it, so the
applied tree cannot be imported without stubbing it first. Everything else is
plain pytest, so this wrapper forwards its arguments to pytest unchanged:

    python tools/run_applied_tests.py -q \\
        --confcutdir=third_party/vllm/tests/models \\
        third_party/vllm/tests/models/test_deepseek_v4_index_cache.py

``PYTHONPATH`` must contain ``third_party/vllm`` and the repository root: the
applied sources import ``vllm_musa`` while the test module is collected.
"""

import sys

import pytest
import vllm.platforms as platforms


def main(argv: list[str]) -> int:
    platforms.Platform.is_musa = lambda self=None: False
    return int(pytest.main(argv))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
