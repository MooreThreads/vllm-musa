import torch
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from vllm_musa.jit_kernel import rotary_embedding
from vllm_musa.optimization_contract import (
    bind_quantized_piecewise_native_route,
    should_use_native_quantized_piecewise_op,
)


@RotaryEmbedding.register_oot
class MusaRotaryEmbedding(RotaryEmbedding):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        bind_quantized_piecewise_native_route(self)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if query.device.type != "musa" or should_use_native_quantized_piecewise_op(
            self
        ):
            return self.forward_native(positions, query, key)

        # do NOT reassign self.cos_sin_cache inside forward.
        # CUDAGraph-aware Dynamo flags `self.cos_sin_cache = ...` as a
        # buffer mutation and refuses to compile (RuntimeError: Assigning
        # / modifying buffers of nn.Module during forward pass is not
        # allowed when using cudagraph). Use a local variable instead;
        # .to() is a no-op when device/dtype already match.
        cos_sin_cache = self.cos_sin_cache.to(query.device, dtype=query.dtype)

        rotary_embedding(
            positions,
            query,
            key,
            self.head_size,
            cos_sin_cache,
            self.is_neox_style,
        )
        return query, key
