# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def is_current_stream_capturing() -> bool:
    """Treat an unknown capture state as capturing to protect eager-only paths."""
    try:
        return bool(torch.get_device_module().is_current_stream_capturing())
    except Exception:
        return True
