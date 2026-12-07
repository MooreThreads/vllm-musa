# SPDX-License-Identifier: Apache-2.0
"""Fast-tokenizer routing contract test for DeepSeek-OCR."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm.tokenizers.registry import TokenizerRegistry, get_tokenizer


def test_deepseek_ocr_uses_generic_fast_tokenizer(tmp_path: Path) -> None:
    """DeepSeek-OCR must not fall back to slow LlamaTokenizer."""
    fake_tokenizer = MagicMock(is_fast=True)
    with (
        patch(
            "vllm.tokenizers.registry.get_config",
            return_value=SimpleNamespace(model_type="deepseek_ocr"),
        ),
        patch.object(
            TokenizerRegistry,
            "load_tokenizer_cls",
            return_value=SimpleNamespace,
        ),
        patch(
            "transformers.tokenization_utils_tokenizers."
            "TokenizersBackend.from_pretrained",
            return_value=fake_tokenizer,
        ) as load_fast,
        patch("vllm.tokenizers.hf.get_cached_tokenizer", side_effect=lambda x: x),
    ):
        tokenizer = get_tokenizer(tmp_path, tokenizer_mode="hf")

    assert tokenizer is fake_tokenizer
    load_fast.assert_called_once()
