from __future__ import annotations

from functools import cache

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from vllm_musa import _custom_ops as musa_ops
from vllm_musa.kernels.sparse_mqa_dispatch import (
    can_select_into,
    use_deep_select,
)

# Logits are BF16, which halves the memory traffic of scoring and selection.
_LOGITS_BYTES = 2
# DeepSelect needs consecutive logits rows 32 bytes apart.
_LOGITS_ROW_ALIGNMENT = 32 // _LOGITS_BYTES

logger = init_logger(__name__)


@cache
def _fused_topk_remap_available() -> bool:
    return hasattr(
        torch.ops._C_musa_ops, "deepseek_v4_sparse_indexer_topk_remap_decode"
    )


@cache
def _mate_deep_gemm():
    try:
        from mate import deep_gemm

        return deep_gemm
    except (ImportError, AttributeError) as exc:
        logger.warning_once("MATE paged MQA unavailable; using Triton: %s", str(exc))
        return None


def _mate_paged_mqa_logits():
    provider = _mate_deep_gemm()
    return None if provider is None else getattr(provider, "fp8_paged_mqa_logits", None)


@triton.jit
def _max_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _candidate_block_scores_kernel(
    logits,
    starts,
    ends,
    scores,
    counts,
    stride_row,
    stride_start,
    stride_end,
    stride_score,
    width,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.minimum(tl.load(ends + row // ROW_REPEAT * stride_end), width)
    count = tl.cdiv(tl.maximum(end - start, 0), BLOCK_SIZE)
    if tl.program_id(1) == 0:
        tl.store(counts + row, count)
    first = tl.program_id(1) * TILE
    if first >= count:
        return
    blocks = first + tl.arange(0, TILE)
    offsets = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    cols = start + blocks[:, None] * BLOCK_SIZE + offsets[None, :]
    values = tl.load(
        logits + row * stride_row + cols,
        (blocks[:, None] < count)
        & (offsets[None, :] < BLOCK_SIZE)
        & (cols >= 0)
        & (cols < end),
        other=-float("inf"),
    ).to(tl.float32)
    reduced = tl.reduce(values, 1, _max_with_nan)
    reduced = tl.where(blocks == count - 1, float("inf"), reduced)
    tl.store(scores + row * stride_score + blocks, reduced, blocks < count)


def _topk(
    logits: torch.Tensor,
    ends: torch.Tensor,
    output: torch.Tensor,
    topk: int,
    topk_backend: str = "auto",
) -> None:
    if use_deep_select(
        topk_backend, logits.shape[1], output.dtype == torch.int32
    ) and can_select_into(logits, output, topk):
        from vllm.model_executor.layers.indexer_topk import get_indexer_topk

        # One int32 length per logits row is the dispatcher's ragged form.
        select = get_indexer_topk(topk_backend)
        select(logits, ends, 1, output, topk, logits.shape[1])
        return
    musa_ops.deepseek_v4_sparse_indexer_topk_decode(logits, ends, output, topk)


def _try_fused_topk_remap(
    logits: torch.Tensor,
    ends: torch.Tensor,
    candidates: torch.Tensor | None,
    candidate_block_size: int,
    output: torch.Tensor,
    topk: int,
) -> bool:
    if not _fused_topk_remap_available():
        return False
    return musa_ops.deepseek_v4_sparse_indexer_topk_remap_decode(
        logits, ends, candidates, candidate_block_size, output, topk
    )


@triton.jit
def _store_candidate_blocks_kernel(
    scores,
    columns,
    counts,
    output,
    stride_score,
    stride_column,
    stride_output_row,
    stride_output_col,
    width,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
):
    """Preserve native short-row order and sort truncated selections."""
    row = tl.program_id(0)
    slots = tl.arange(0, TILE)
    column = tl.load(columns + row * stride_column + slots, slots < TOPK, other=-1)
    valid = (slots < TOPK) & (column >= 0) & (column < width)
    value = tl.load(scores + row * stride_score + column, valid, other=-float("inf"))
    selected = tl.where(valid & (value != -float("inf")), column, 2147483647).to(
        tl.int32
    )
    if tl.load(counts + row) > TOPK:
        selected = tl.sort(selected)
    tl.store(
        output + row * stride_output_row + slots * stride_output_col,
        tl.where(selected != 2147483647, selected, -1),
        slots < TOPK,
    )


def _allocate_mqa_logits(query: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    row_stride = triton.cdiv(width, _LOGITS_ROW_ALIGNMENT) * _LOGITS_ROW_ALIGNMENT
    return torch.empty((rows, row_stride), device=query.device, dtype=torch.bfloat16)[
        :, :width
    ]


def select_candidate_blocks(
    logits: torch.Tensor,
    row_starts: torch.Tensor | None,
    row_ends: torch.Tensor,
    block_size: int,
    output: torch.Tensor,
    row_repeat: int = 1,
    topk_backend: str = "auto",
) -> None:
    """Publish visible blocks in token order, keeping the newest block pinned."""
    rows, width = logits.shape
    num_blocks = triton.cdiv(width, block_size)
    # Align score rows without exposing padding as candidate blocks.
    row_stride = triton.cdiv(num_blocks, _LOGITS_ROW_ALIGNMENT) * _LOGITS_ROW_ALIGNMENT
    scores = torch.empty((rows, row_stride), device=logits.device, dtype=logits.dtype)[
        :, :num_blocks
    ]
    counts = torch.empty((rows,), device=logits.device, dtype=torch.int32)
    _candidate_block_scores_kernel[(rows, triton.cdiv(num_blocks, 32))](
        logits,
        row_starts,
        row_ends,
        scores,
        counts,
        logits.stride(0),
        row_starts.stride(0) if row_starts is not None else 0,
        row_ends.stride(0),
        scores.stride(0),
        width,
        block_size,
        row_starts is not None,
        row_repeat,
        32,
    )
    columns = torch.empty(output.shape, device=output.device, dtype=output.dtype)
    _topk(scores, counts, columns, output.shape[1], topk_backend=topk_backend)
    _store_candidate_blocks_kernel[(rows,)](
        scores,
        columns,
        counts,
        output,
        scores.stride(0),
        columns.stride(0),
        *output.stride(),
        num_blocks,
        output.shape[1],
        triton.next_power_of_2(output.shape[1]),
    )


@triton.jit
def _compact_candidate_blocks_kernel(
    candidates,
    lengths,
    output,
    ends,
    stride_candidate_row,
    stride_candidate_col,
    stride_length,
    NUM_CANDIDATES: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    SORT_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, SORT_SIZE)
    blocks = tl.load(
        candidates + row * stride_candidate_row + slots * stride_candidate_col,
        slots < NUM_CANDIDATES,
        other=-1,
    )
    length = tl.load(lengths + row * stride_length)
    valid = (blocks >= 0) & (blocks < tl.cdiv(length, CANDIDATE_BLOCK))
    ordered = tl.sort(tl.where(valid, blocks, 2147483647).to(tl.int32))
    tl.store(
        output + row * NUM_CANDIDATES + slots,
        ordered,
        slots < NUM_CANDIDATES,
    )
    tl.debug_barrier()
    previous = tl.load(
        output + row * NUM_CANDIDATES + slots - 1,
        (slots > 0) & (slots < NUM_CANDIDATES),
        other=2147483647,
    )
    unique = ((slots == 0) | (ordered != previous)) & (ordered != 2147483647)
    compact = tl.cumsum(unique.to(tl.int32), 0) - 1
    tl.store(ends + row, tl.sum(unique.to(tl.int32), 0) * CANDIDATE_BLOCK)
    tl.debug_barrier()
    tl.store(output + row * NUM_CANDIDATES + slots, -1, slots < NUM_CANDIDATES)
    tl.debug_barrier()
    tl.store(output + row * NUM_CANDIDATES + compact, ordered, unique)


@triton.jit
def _paged_candidate_mqa_kernel(
    query,
    cache,
    weights,
    block_table,
    requests,
    lengths,
    candidates,
    ends,
    logits,
    stride_q_row,
    stride_q_head,
    stride_cache,
    stride_weight,
    stride_weight_head,
    stride_table,
    stride_length,
    stride_end,
    stride_logits,
    request_row_offset,
    REQUEST_REPEAT: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    width,
    CACHE_BLOCK: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    SPARSE: tl.constexpr,
    FUSE_BOUNDS: tl.constexpr,
    TILE: tl.constexpr,
    IDENTITY_WHEN_FULL: tl.constexpr = False,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row * stride_length)
    if SPARSE and FUSE_BOUNDS:
        visible_width = width
        if IDENTITY_WHEN_FULL:
            visible_width = tl.minimum(length, width)
            if tl.program_id(1) == 0:
                tl.store(ends + row * stride_end, visible_width)
        elif tl.program_id(1) == 0:
            slots = tl.arange(0, triton.next_power_of_2(NUM_CANDIDATES))
            blocks = tl.load(
                candidates + row * NUM_CANDIDATES + slots,
                slots < NUM_CANDIDATES,
                other=-1,
            )
            valid = (blocks >= 0) & (blocks < tl.cdiv(length, CANDIDATE_BLOCK))
            tl.store(
                ends + row * stride_end,
                tl.max(tl.where(valid, slots + 1, 0), 0) * CANDIDATE_BLOCK,
            )
    else:
        visible_width = tl.minimum(tl.load(ends + row * stride_end), width)
    if tl.program_id(1) * TILE >= visible_width:
        return
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    if SPARSE:
        block = tl.load(
            candidates + row * NUM_CANDIDATES + cols // CANDIDATE_BLOCK,
            cols < width,
            other=-1,
        )
        token = tl.where(
            block >= 0, block * CANDIDATE_BLOCK + cols % CANDIDATE_BLOCK, -1
        )
    else:
        token = cols
    valid = (cols < width) & (token >= 0) & (token < length)
    valid = valid & (token // CACHE_BLOCK < TABLE_WIDTH)
    result = tl.full((TILE,), -float("inf"), tl.float32)
    if tl.sum(valid.to(tl.int32), 0) > 0:
        if HAS_REQUESTS:
            request = tl.load(requests + row)
        else:
            request = (row + request_row_offset) // REQUEST_REPEAT
        page = tl.load(
            block_table + request * stride_table + token // CACHE_BLOCK,
            valid,
            other=-1,
        )
        valid = valid & (page >= 0) & (page < NUM_PAGES)
        base = cache + tl.where(valid, page, 0).to(tl.int64) * stride_cache
        offset = token % CACHE_BLOCK
        dimensions = tl.arange(0, 128)
        heads = tl.arange(0, 32)
        keys = tl.load(
            base[:, None] + offset[:, None] * 128 + dimensions[None, :],
            valid[:, None],
            other=0,
        ).to(tl.float8e4nv, bitcast=True)
        scales = tl.load(
            (base + CACHE_BLOCK * 128 + offset * 4).to(tl.pointer_type(tl.float32)),
            valid,
            other=0.0,
        )
        queries = tl.load(
            query
            + row * stride_q_row
            + dimensions[:, None]
            + heads[None, :] * stride_q_head,
        )
        score = tl.dot(keys, queries)
        weight = tl.load(weights + row * stride_weight + heads * stride_weight_head)
        result = tl.sum(tl.maximum(score, 0.0) * weight[None, :], 1) * scales
        result = tl.where(valid, result, -float("inf"))
    tl.store(logits + row * stride_logits + cols, result, cols < width)


@triton.jit
def _paged_grouped_mqa_kernel(
    query,
    cache,
    weights,
    block_table,
    request_ends,
    lengths,
    logits,
    stride_q_row,
    stride_q_head,
    stride_cache,
    stride_weight,
    stride_weight_head,
    stride_table_row,
    stride_table_col,
    stride_length,
    stride_logits_row,
    first_request,
    row_offset,
    rows,
    REQUEST_REPEAT: tl.constexpr,
    HAS_VARLEN: tl.constexpr,
    TABLE_IS_EXPANDED: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    width,
    CACHE_BLOCK: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    req = first_request + tl.program_id(0)
    if HAS_VARLEN:
        group_start = tl.load(request_ends + req - 1, req > 0, other=0)
        group_end = tl.load(request_ends + req)
        # A graph bucket can have unused query rows after its last request.
        if req == tl.num_programs(0) - 1:
            cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
            for row in range(tl.maximum(group_end - row_offset, 0), rows):
                tl.store(
                    logits + row * stride_logits_row + cols, -float("inf"), cols < width
                )
    else:
        group_start = req * REQUEST_REPEAT
        group_end = group_start + REQUEST_REPEAT
    # Intersect the device-side request range with this logits tile.
    first = tl.maximum(group_start - row_offset, 0)
    stop = tl.minimum(group_end - row_offset, rows)
    if first >= stop:
        return
    max_len = tl.zeros((), dtype=tl.int32)
    for row in range(first, stop):
        max_len = tl.maximum(max_len, tl.load(lengths + row * stride_length))
    max_len = tl.minimum(max_len, width)
    if tl.program_id(1) * TILE >= max_len:
        return
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = (cols < max_len) & (cols // CACHE_BLOCK < TABLE_WIDTH)
    table_row = group_start if TABLE_IS_EXPANDED else req
    page = tl.load(
        block_table
        + table_row * stride_table_row
        + (cols // CACHE_BLOCK) * stride_table_col,
        valid,
        other=-1,
    )
    valid = valid & (page >= 0) & (page < NUM_PAGES)
    base = cache + tl.where(valid, page, 0).to(tl.int64) * stride_cache
    offset = cols % CACHE_BLOCK
    dimensions = tl.arange(0, HEAD_DIM)
    keys = tl.load(
        base[:, None] + offset[:, None] * HEAD_DIM + dimensions[None, :],
        valid[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    scales = tl.load(
        (base + CACHE_BLOCK * HEAD_DIM + offset * 4).to(tl.pointer_type(tl.float32)),
        valid,
        other=0.0,
    )
    for row in range(first, stop):
        row_len = tl.load(lengths + row * stride_length)
        row_valid = valid & (cols < row_len)
        if NUM_HEADS >= 16:
            heads = tl.arange(0, NUM_HEADS)
            queries = tl.load(
                query
                + row * stride_q_row
                + dimensions[:, None]
                + heads[None, :] * stride_q_head,
            )
            score = tl.dot(keys, queries)
            weight = tl.load(weights + row * stride_weight + heads * stride_weight_head)
            result = tl.sum(tl.maximum(score, 0.0) * weight[None, :], 1)
        else:
            result = tl.zeros((TILE,), tl.float32)
            for head in tl.static_range(NUM_HEADS):
                q = tl.load(
                    query + row * stride_q_row + head * stride_q_head + dimensions
                )
                w = tl.load(weights + row * stride_weight + head * stride_weight_head)
                score = tl.sum(keys.to(tl.float32) * q[None, :].to(tl.float32), 1)
                result += tl.maximum(score, 0.0) * w
        result = tl.where(row_valid, result * scales, -float("inf"))
        tl.store(logits + row * stride_logits_row + cols, result, cols < width)


@triton.jit
def _remap_candidate_topk_kernel(
    candidates,
    logits,
    columns,
    output,
    stride_column,
    stride_output,
    stride_logits,
    width,
    NUM_CANDIDATES: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    SPARSE: tl.constexpr = True,
):
    row = tl.program_id(0)
    slots = tl.arange(0, TILE)
    column = tl.load(columns + row * stride_column + slots, slots < TOPK, other=-1)
    valid = (slots < TOPK) & (column >= 0) & (column < width)
    if SPARSE:
        block = tl.load(
            candidates + row * NUM_CANDIDATES + column // CANDIDATE_BLOCK,
            valid,
            other=-1,
        )
        token = tl.where(
            block >= 0, block * CANDIDATE_BLOCK + column % CANDIDATE_BLOCK, -1
        )
    else:
        token = column
    score = tl.load(
        logits + row * stride_logits + column, valid, other=-float("inf")
    ).to(tl.float32)
    valid = valid & (token >= 0) & (score != -float("inf"))
    count = tl.sum(valid.to(tl.int32), 0)
    if count == TOPK:
        tl.store(output + row * stride_output + slots, token, slots < TOPK)
    else:
        compact = tl.cumsum(valid.to(tl.int32), 0) - 1
        tl.store(output + row * stride_output + compact, token, valid)
        tl.store(
            output + row * stride_output + slots,
            -1,
            (slots < TOPK) & (slots >= count),
        )


def _sparse_width(num_candidates: int, block_size: int, dense_width: int) -> int:
    width = num_candidates * block_size
    return width if width < dense_width else 0


def _resolve_prefill_paged_mqa_schedules(
    device: object,
    paged_mqa_schedules: dict[tuple[object, ...], torch.Tensor] | None,
) -> tuple[dict[tuple[object, ...], torch.Tensor] | None, int]:
    stream = 0
    device_type = getattr(device, "type", device)
    if device_type == "musa" and hasattr(torch, "musa"):
        stream = int(torch.musa.current_stream(device).musa_stream)
    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except Exception:
        return paged_mqa_schedules, stream
    if not is_forward_context_available():
        return paged_mqa_schedules, stream
    context = get_forward_context()
    if getattr(context, "cudagraph_runtime_mode", None) not in (
        None,
        CUDAGraphMode.NONE,
    ):
        return None, stream
    if paged_mqa_schedules is not None:
        return paged_mqa_schedules, stream
    schedules = getattr(context, "_musa_candidate_paged_mqa_schedules", None)
    if schedules is None:
        schedules = {}
        context._musa_candidate_paged_mqa_schedules = schedules
    return schedules, stream


def _try_deepgemm_dense_logits(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor | None,
    lengths: torch.Tensor,
    width: int,
    request_repeat: int,
    request_row_offset: int,
    schedule_metadata: torch.Tensor | None,
    *,
    paged_mqa_schedules: dict[tuple[object, ...], torch.Tensor] | None = None,
    schedule_row_base: int = 0,
) -> torch.Tensor | None:
    rows = query.shape[0]
    if width <= 0 or rows <= 0 or cache.shape[1] != 64:
        return None
    if requests is not None:
        if block_table.ndim != 2 or block_table.shape[0] <= 0 or request_repeat != 1:
            return None
        width = min(width, int(block_table.shape[1]) * 64)
        if width <= 0:
            return None
        device_module = torch.get_device_module(query.device)
        is_capturing = getattr(device_module, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            return None
        provider = _mate_deep_gemm()
        paged_mqa = (
            None
            if provider is None
            else getattr(provider, "fp8_paged_mqa_logits", None)
        )
        get_meta = (
            None
            if provider is None
            else getattr(provider, "get_paged_mqa_logits_metadata", None)
        )
        if paged_mqa is None or get_meta is None:
            return None
        needed_pages = max(1, triton.cdiv(width, 64))
        paged_table = block_table[:, :needed_pages].contiguous()
        single_request_table = paged_table.shape[0] == 1
        get_mps = getattr(
            provider, "get_num_mps", getattr(provider, "get_num_sms", None)
        )
        try:
            num_mps = int(get_mps()) if get_mps is not None else 0
        except Exception:
            num_mps = 0
        schedules, stream = _resolve_prefill_paged_mqa_schedules(
            query.device,
            paged_mqa_schedules,
        )
        row_base = schedule_row_base + request_row_offset
        data_ptr = getattr(block_table, "data_ptr", None)
        table_ptr = int(data_ptr()) if callable(data_ptr) else id(block_table)
        table_key = (table_ptr, int(block_table.shape[0]))
        out = _allocate_mqa_logits(query, rows, width)
        chunk_rows = 512
        try:
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                sub_rows = stop - start
                sub_lens = lengths[start:stop]
                clamp_fn = getattr(sub_lens, "clamp", None)
                if callable(clamp_fn):
                    sub_lens = clamp_fn(min=0, max=width)
                ctx = sub_lens.reshape(sub_rows, 1).to(torch.int32).contiguous()
                meta = None
                if schedules is not None:
                    tile_key = (
                        table_key,
                        row_base + start,
                        row_base + stop,
                        width,
                        64,
                        num_mps,
                        stream,
                    )
                    meta = schedules.get(tile_key)
                if meta is None:
                    meta = get_meta(ctx, 64, num_mps)
                    if schedules is not None:
                        schedules[tile_key] = meta
                if single_request_table:
                    sub_table = paged_table.expand(sub_rows, -1).contiguous()
                else:
                    sub_reqs = requests[start:stop]
                    clamp_reqs = getattr(sub_reqs, "clamp", None)
                    if callable(clamp_reqs):
                        sub_reqs = clamp_reqs(min=0, max=paged_table.shape[0] - 1)
                    long_dtype = getattr(torch, "long", torch.int64)
                    sub_table = paged_table.index_select(
                        0, sub_reqs.to(long_dtype)
                    ).contiguous()
                sub_q = (
                    query[start:stop]
                    .reshape(sub_rows, 1, *query.shape[1:])
                    .contiguous()
                )
                sub_logits = paged_mqa(
                    sub_q,
                    cache.unsqueeze(-2),
                    weights[start:stop].contiguous(),
                    ctx,
                    sub_table,
                    meta,
                    width,
                    False,
                    logits_dtype=torch.bfloat16,
                )
                if (
                    sub_logits.ndim != 2
                    or sub_logits.shape[0] < sub_rows
                    or sub_logits.shape[1] < width
                ):
                    logger.warning_once(
                        "MATE paged MQA logits shape %s, expected at least %s; "
                        "using Triton.",
                        tuple(sub_logits.shape),
                        (sub_rows, width),
                    )
                    return None
                if rows <= chunk_rows and sub_logits.shape == (rows, width):
                    return sub_logits
                if rows <= chunk_rows:
                    return sub_logits[:rows, :width]
                out[start:stop].copy_(sub_logits[:sub_rows, :width])
        except (TypeError, ValueError, NotImplementedError) as exc:
            logger.warning_once(
                "MATE paged MQA call unsupported; using Triton: %s", str(exc)
            )
            return None
        return out

    if (
        schedule_metadata is None
        or cache.shape[1] != 64
        or request_row_offset != 0
        or request_repeat <= 0
        or rows % request_repeat != 0
    ):
        return None
    batch_size = rows // request_repeat
    if block_table.shape[0] < batch_size:
        return None
    paged_mqa = _mate_paged_mqa_logits()
    if paged_mqa is None:
        return None
    try:
        logits = paged_mqa(
            query.reshape(batch_size, request_repeat, *query.shape[1:]).contiguous(),
            cache.unsqueeze(-2),
            weights[:rows].contiguous(),
            lengths[:rows]
            .reshape(batch_size, request_repeat)
            .to(torch.int32)
            .contiguous(),
            block_table[:batch_size].contiguous(),
            schedule_metadata,
            width,
            False,
            logits_dtype=torch.bfloat16,
        )
    except (TypeError, ValueError, NotImplementedError) as exc:
        logger.warning_once(
            "MATE paged MQA call unsupported; using Triton: %s", str(exc)
        )
        return None
    if logits.ndim != 2 or logits.shape[0] < rows or logits.shape[1] < width:
        logger.warning_once(
            "MATE paged MQA logits shape %s, expected at least %s; using Triton.",
            tuple(logits.shape),
            (rows, width),
        )
        return None
    if logits.shape == (rows, width):
        return logits
    return logits[:rows, :width]


def try_grouped_decode_logits(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    lengths: torch.Tensor,
    width: int,
    request_repeat: int,
    per_req_decode_lens: torch.Tensor | None,
    *,
    row_offset: int = 0,
    total_rows: int | None = None,
) -> torch.Tensor | None:
    """Score decode rows sharing a request's KV pages, including partial row tiles."""
    if query.ndim != 3 or cache.ndim != 3 or cache.shape[2] != query.shape[2] + 4:
        return None
    rows = query.shape[0]
    total_rows = rows if total_rows is None else total_rows
    if rows <= 0 or total_rows <= 1 or width <= 0:
        return None

    # A 2-D native decode layout already supplies the uniform request width.
    ragged = per_req_decode_lens is not None and request_repeat == 1
    if ragged:
        num_reqs = per_req_decode_lens.numel()
        first_request, stop_request = 0, num_reqs
    elif 1 < request_repeat <= 8 and total_rows % request_repeat == 0:
        num_reqs = total_rows // request_repeat
        first_request = row_offset // request_repeat
        stop_request = triton.cdiv(row_offset + rows, request_repeat)
    else:
        return None
    if not 0 < num_reqs < total_rows or block_table.shape[0] not in (
        num_reqs,
        total_rows,
    ):
        return None

    request_ends = None
    if ragged:
        # Whole batches launch every request, including any trailing graph
        # padding. A sliced query checks coverage against the original batch.
        split_tile = rows != total_rows
        if split_tile:
            device_module = torch.get_device_module(query.device)
            is_capturing = getattr(device_module, "is_current_stream_capturing", None)
            if is_capturing is None or is_capturing():
                return None
        request_ends = torch.cumsum(per_req_decode_lens, dim=0, dtype=torch.int64)
        if split_tile and request_ends[-1].item() != total_rows:
            return None
    logits = _allocate_mqa_logits(query, rows, width)
    _paged_grouped_mqa_kernel[(stop_request - first_request, triton.cdiv(width, 64))](
        query,
        cache,
        weights,
        block_table,
        request_ends,
        lengths,
        logits,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        *weights.stride(),
        *block_table.stride(),
        lengths.stride(0),
        logits.stride(0),
        first_request,
        row_offset,
        rows,
        REQUEST_REPEAT=request_repeat,
        HAS_VARLEN=ragged,
        TABLE_IS_EXPANDED=block_table.shape[0] == total_rows,
        NUM_PAGES=cache.shape[0],
        TABLE_WIDTH=block_table.shape[1],
        width=width,
        CACHE_BLOCK=cache.shape[1],
        NUM_HEADS=query.shape[1],
        HEAD_DIM=query.shape[2],
        TILE=64,
    )
    return logits


def _score_and_select_rows(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor | None,
    lengths: torch.Tensor,
    candidates: torch.Tensor,
    candidate_block_size: int,
    output: torch.Tensor,
    dense_width: int,
    candidate_write: bool,
    candidates_sorted_unique: bool = False,
    request_repeat: int = 1,
    request_row_offset: int = 0,
    candidates_identity_when_full: bool = False,
    topk_backend: str = "auto",
    *,
    schedule_metadata: torch.Tensor | None = None,
    per_req_decode_lens: torch.Tensor | None = None,
    total_rows: int | None = None,
    paged_mqa_schedules: dict[tuple[object, ...], torch.Tensor] | None = None,
    schedule_row_base: int = 0,
) -> None:
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
    )

    rows = query.shape[0]
    if rows == 0:
        return
    width = _sparse_width(candidates.shape[1], candidate_block_size, dense_width)
    sparse = not candidate_write and width > 0
    width = width if sparse else dense_width
    if width == 0:
        output.fill_(-1)
        if candidate_write:
            candidates.fill_(-1)
        return
    blocks = (
        torch.empty((rows, candidates.shape[1]), device=query.device, dtype=torch.int32)
        if sparse and not candidates_sorted_unique
        else None
    )
    ends = (
        torch.empty((rows,), device=query.device, dtype=torch.int32)
        if sparse
        else lengths
    )
    if sparse:
        if candidates_sorted_unique:
            blocks = candidates.contiguous()
        else:
            _compact_candidate_blocks_kernel[(rows,)](
                candidates,
                lengths,
                blocks,
                ends,
                *candidates.stride(),
                lengths.stride(0),
                candidates.shape[1],
                candidate_block_size,
                triton.next_power_of_2(candidates.shape[1]),
            )
    logits = None
    if not sparse:
        logits = _try_deepgemm_dense_logits(
            query,
            cache,
            weights,
            block_table,
            requests,
            lengths,
            width,
            request_repeat,
            request_row_offset,
            schedule_metadata,
            paged_mqa_schedules=paged_mqa_schedules,
            schedule_row_base=schedule_row_base,
        )
        if logits is None and requests is None:
            logits = try_grouped_decode_logits(
                query,
                cache,
                weights,
                block_table,
                lengths,
                width,
                request_repeat,
                per_req_decode_lens,
                row_offset=request_row_offset,
                total_rows=total_rows,
            )
    if logits is None:
        logits = _allocate_mqa_logits(query, rows, width)
        _paged_candidate_mqa_kernel[(rows, triton.cdiv(width, 64))](
            query,
            cache,
            weights,
            block_table,
            requests,
            lengths,
            blocks,
            ends,
            logits,
            query.stride(0),
            query.stride(1),
            cache.stride(0),
            *weights.stride(),
            block_table.stride(0),
            lengths.stride(0),
            ends.stride(0),
            logits.stride(0),
            request_row_offset,
            request_repeat,
            requests is not None,
            cache.shape[0],
            block_table.shape[1],
            width,
            cache.shape[1],
            candidate_block_size,
            candidates.shape[1],
            sparse,
            candidates_sorted_unique,
            64,
            candidates_identity_when_full,
        )
    if candidate_write:
        select_candidate_blocks(
            logits,
            None,
            lengths,
            candidate_block_size,
            candidates,
            topk_backend=topk_backend,
        )
    elif not sparse:
        apply_candidate_mask(logits, None, lengths, candidates, candidate_block_size)
    if candidate_write:
        _topk(logits, lengths, output, output.shape[1], topk_backend)
        return
    deep_select_eligible = use_deep_select(
        topk_backend,
        logits.shape[1],
        output.dtype == torch.int32,
    ) and can_select_into(logits, output, output.shape[1])
    if not deep_select_eligible and _try_fused_topk_remap(
        logits,
        ends,
        blocks if sparse else None,
        candidate_block_size,
        output,
        output.shape[1],
    ):
        return
    columns = torch.empty_like(output)
    _topk(logits, ends, columns, output.shape[1], topk_backend)
    _remap_candidate_topk_kernel[(rows,)](
        blocks,
        logits,
        columns,
        output,
        columns.stride(0),
        output.stride(0),
        logits.stride(0),
        width,
        candidates.shape[1],
        candidate_block_size,
        output.shape[1],
        triton.next_power_of_2(output.shape[1]),
        sparse,
    )


def _score_and_select(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    requests: torch.Tensor | None,
    lengths: torch.Tensor,
    candidates: torch.Tensor,
    candidate_block_size: int,
    output: torch.Tensor,
    dense_width: int,
    candidate_write: bool,
    candidates_sorted_unique: bool = False,
    request_repeat: int = 1,
    candidates_identity_when_full: bool = False,
    topk_backend: str = "auto",
    *,
    schedule_metadata: torch.Tensor | None = None,
    per_req_decode_lens: torch.Tensor | None = None,
    paged_mqa_schedules: dict[tuple[object, ...], torch.Tensor] | None = None,
    schedule_row_base: int = 0,
) -> None:
    sparse_width = _sparse_width(candidates.shape[1], candidate_block_size, dense_width)
    width = sparse_width if not candidate_write and sparse_width > 0 else dense_width
    tile_rows = max(1, (256 << 20) // max(width * _LOGITS_BYTES, 1))
    single_tile = query.shape[0] <= tile_rows
    for start in range(0, query.shape[0], tile_rows):
        stop = min(start + tile_rows, query.shape[0])
        _score_and_select_rows(
            query[start:stop],
            cache,
            weights[start:stop],
            block_table,
            requests[start:stop] if requests is not None else None,
            lengths[start:stop],
            candidates[start:stop],
            candidate_block_size,
            output[start:stop],
            dense_width,
            candidate_write,
            candidates_sorted_unique,
            request_repeat,
            start,
            candidates_identity_when_full,
            topk_backend,
            schedule_metadata=schedule_metadata if single_tile else None,
            per_req_decode_lens=per_req_decode_lens,
            total_rows=query.shape[0],
            paged_mqa_schedules=paged_mqa_schedules,
            schedule_row_base=schedule_row_base,
        )


def try_candidate_indexer(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    metadata,
    candidates: torch.Tensor,
    candidate_block_size: int,
    output: torch.Tensor,
    max_model_len: int,
    use_fp4_cache: bool,
    candidate_write: bool,
    topk_backend: str = "auto",
    row_shard=None,
) -> bool:
    """Run the FP8 two-level indexer without gathering the full paged K cache."""
    if (
        use_fp4_cache
        or query.ndim != 3
        or query.dtype != torch.float8_e4m3fn
        or query.shape[1:] != (32, 128)
        or query.stride(-1) != 1
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[2] != 132
        or cache.stride(1) != 132
        or cache.stride(2) != 1
        or cache.stride(0) < cache.shape[1] * 132
        or weights.dtype != torch.float32
        or weights.ndim != 2
        or weights.shape[0] < query.shape[0]
        or weights.shape[1] != query.shape[1]
        or output.ndim != 2
        or output.dtype not in (torch.int32, torch.int64)
        or output.shape[0] < query.shape[0]
        or not 0 < output.shape[1] <= 512
        or output.stride(1) != 1
        or candidates.ndim != 2
        or candidates.dtype not in (torch.int32, torch.int64)
        or candidates.stride(1) != 1
        or candidates.stride(0) != candidates.shape[1]
        or candidates.shape[0] < query.shape[0]
        or candidates.shape[1] == 0
        or candidates.shape[1] > 2048
        or candidate_block_size not in (8, 16)
        or max_model_len <= 0
        or (metadata.decode is not None and metadata.decode.requires_padding)
    ):
        return False
    if metadata.num_prefills > 0 and metadata.prefill is not None:
        if candidate_write and not metadata.prefill.chunks:
            prefill_start = metadata.num_decode_tokens
            prefill_stop = prefill_start + metadata.num_prefill_tokens
            candidates[prefill_start:prefill_stop].fill_(-1)
        for chunk in metadata.prefill.chunks:
            if row_shard is not None:
                narrowed = row_shard.narrow(chunk)
                if narrowed is None:
                    continue
                start, stop, row_ks, row_ke = narrowed
            else:
                start, stop = chunk.token_start, chunk.token_end
                row_ks, row_ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
            cumulative = getattr(chunk, "local_cu_seq_lens", None)
            if cumulative is None:
                cumulative = chunk.cu_seq_lens
            requests = torch.searchsorted(
                cumulative[1:], row_ks.contiguous(), right=True
            ).to(torch.int32)
            lengths = (row_ke - row_ks).contiguous()
            paged_mqa_schedules = getattr(chunk, "paged_mqa_schedules", None)
            prefill_kwargs = (
                {
                    "paged_mqa_schedules": paged_mqa_schedules,
                    "schedule_row_base": int(start),
                }
                if paged_mqa_schedules is not None
                else {}
            )
            _score_and_select(
                query[start:stop],
                cache,
                weights[start:stop],
                chunk.block_table,
                requests,
                lengths,
                candidates[start:stop],
                candidate_block_size,
                output[start:stop],
                min(
                    int(chunk.total_seq_lens),
                    chunk.block_table.shape[1] * cache.shape[1],
                ),
                candidate_write,
                candidates_sorted_unique=True,
                topk_backend=topk_backend,
                **prefill_kwargs,
            )
        if row_shard is not None and metadata.prefill.chunks:
            if candidate_write:
                row_shard.exchange_topk(candidates, candidates.shape[1])
            row_shard.exchange_topk(output, output.shape[1])
    if metadata.num_decodes > 0 and metadata.decode is not None:
        rows = metadata.num_decode_tokens
        decode = metadata.decode
        repeat = decode.seq_lens.shape[-1] if decode.seq_lens.ndim == 2 else 1
        schedule_metadata = getattr(decode, "schedule_metadata", None)
        per_req_decode_lens = getattr(decode, "per_req_decode_lens", None)
        score_kwargs = {}
        if schedule_metadata is not None:
            score_kwargs["schedule_metadata"] = schedule_metadata
        if per_req_decode_lens is not None:
            score_kwargs["per_req_decode_lens"] = per_req_decode_lens
        _score_and_select(
            query[:rows],
            cache,
            weights[:rows],
            decode.block_table,
            None,
            decode.seq_lens.reshape(-1)[:rows],
            candidates[:rows],
            candidate_block_size,
            output[:rows],
            min(max_model_len, decode.block_table.shape[1] * cache.shape[1]),
            candidate_write,
            candidates_sorted_unique=True,
            request_repeat=repeat,
            candidates_identity_when_full=True,
            topk_backend=topk_backend,
            **score_kwargs,
        )
    return True
