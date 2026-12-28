# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MUSA Model Runner V2 extensions loaded by ``vllm_musa.register_out_of_tree``.

vLLM imports this package from inside ``vllm/v1/worker/gpu/model_runner.py``,
so importing ``vllm_musa.v1.worker`` at module scope would re-enter that
partially initialized module. The package keeps the upstream v1 namespace,
while its adapters and worker hooks are installed explicitly and idempotently
by the general plugin.
"""

from vllm.logger import init_logger

logger = init_logger(__name__)

_MRV2_ADAPTERS_REGISTERED = False


def register_mrv2_adapters() -> None:
    """Install idempotent MUSA Model Runner V2 attention and sampler hooks."""
    global _MRV2_ADAPTERS_REGISTERED
    if _MRV2_ADAPTERS_REGISTERED:
        logger.debug("vllm_musa Model Runner V2 adapters already registered; skipping")
        return

    import vllm_musa.v1.attention.backends.mla.flashmla  # noqa: F401
    from vllm_musa.v1.attention.backends import turboquant
    from vllm_musa.v1.attention.backends.mla import common as mla_common
    from vllm_musa.v1.attention.backends.mla import flashmla_sparse
    from vllm_musa.v1.executor import multiproc_executor
    from vllm_musa.v1.sample import topk_topp_sampler, uniform_sample_counts

    adapters = (
        ("mla.common", mla_common),
        ("mla.flashmla_sparse", flashmla_sparse),
        ("turboquant", turboquant),
        ("multiproc_executor", multiproc_executor),
        ("topk_topp_sampler", topk_topp_sampler),
        ("uniform_sample_counts", uniform_sample_counts),
    )
    for name, module in adapters:
        module.install_hooks()
        logger.debug("Installed Model Runner V2 adapter hooks: %s", name)
    _MRV2_ADAPTERS_REGISTERED = True
