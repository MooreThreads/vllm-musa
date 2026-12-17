# SPDX-License-Identifier: Apache-2.0

import logging
import os

from vllm_musa.distributed.mooncake_compat import configure_transfer_slice_size

SLICE_SIZE_ENV = "MC_SLICE_SIZE"


def test_slice_size_default_is_applied_when_unset(monkeypatch, caplog):
    monkeypatch.delenv(SLICE_SIZE_ENV, raising=False)

    with caplog.at_level(logging.INFO):
        configure_transfer_slice_size()

    assert os.environ[SLICE_SIZE_ENV] == str(1 << 20)
    assert SLICE_SIZE_ENV in caplog.text


def test_explicit_slice_size_is_preserved(monkeypatch, caplog):
    monkeypatch.setenv(SLICE_SIZE_ENV, "65536")

    with caplog.at_level(logging.INFO):
        configure_transfer_slice_size()

    assert os.environ[SLICE_SIZE_ENV] == "65536"
    assert SLICE_SIZE_ENV not in caplog.text


def test_empty_slice_size_is_treated_as_explicit(monkeypatch):
    # Presence, not truthiness: an empty value is the operator's choice and
    # the transfer engine treats it as "keep the built-in default".
    monkeypatch.setenv(SLICE_SIZE_ENV, "")

    configure_transfer_slice_size()

    assert os.environ[SLICE_SIZE_ENV] == ""


def test_default_is_idempotent(monkeypatch):
    monkeypatch.delenv(SLICE_SIZE_ENV, raising=False)

    configure_transfer_slice_size()
    configure_transfer_slice_size()

    assert os.environ[SLICE_SIZE_ENV] == str(1 << 20)


def test_helper_stays_stdlib_only():
    import inspect

    import vllm_musa.distributed.mooncake_compat as compat

    source = inspect.getsource(compat)
    assert "import mooncake" not in source
    assert "from vllm" not in source
    assert "import torch" not in source
