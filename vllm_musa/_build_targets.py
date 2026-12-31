# SPDX-License-Identifier: Apache-2.0
"""Native targets supported by vllm-musa, independent of new torchada rows."""

from torchada.arch import MusaArch

# torchada owns parsing and features. Targets without a row have no FP8/FP4.
BUILD_TARGETS = (MusaArch(3, 1), MusaArch(2, 2))
