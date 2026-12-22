# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert a request's single Echo miss list to native HiSparse swap rows."""

from vllm.triton_utils import tl, triton


@triton.jit
def _page_row(
    table,
    owner,
    logical,
    valid,
    BLOCK: tl.constexpr,
    PAGES: tl.constexpr,
    COLUMNS: tl.constexpr,
    STRIDE: tl.constexpr,
    STEP: tl.constexpr,
):
    column = logical // BLOCK
    valid &= (logical >= 0) & (column < COLUMNS)
    page = tl.load(table + owner * STRIDE + column * STEP, mask=valid, other=-1)
    return tl.where(valid & (page >= 0) & (page < PAGES), page * BLOCK + logical % BLOCK, -1)


@triton.jit
def _history_rows(
    tokens,
    slots,
    counts,
    source,
    hot,
    src_rows,
    dst_rows,
    owners,
    ends,
    out_counts,
    BATCH: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    HOST_PAGES: tl.constexpr,
    HOT_PAGES: tl.constexpr,
    SC: tl.constexpr,
    SS: tl.constexpr,
    SX: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
    HX: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    # Echo emits one compact union per request. Split it into 2048-row
    # chunks in the actual (possibly ragged) query span, not req * width.
    req = tl.load(owners + row)
    valid = (req >= 0) & (req < BATCH)
    start = tl.load(ends + req - 1, mask=valid & (req > 0), other=0)
    end = tl.load(ends + req, mask=valid, other=0)
    valid &= (row >= start) & (row < end) & (end - start <= K // 2048)
    first = (row - start) * 2048
    remaining = tl.load(counts + req, mask=valid, other=0) - first
    count = tl.where(valid, tl.minimum(2048, tl.maximum(remaining, 0)), 0)
    tl.store(out_counts + row, count, mask=tl.program_id(1) == 0)
    offset = req * K + first + col
    dst = row * 2048 + col
    live = col < count
    # Echo reserves zero for padding and numbers both tokens and slots from one.
    token = tl.load(tokens + offset, mask=live, other=0) - 1
    slot = tl.load(slots + offset, mask=live, other=0) - 1
    tl.store(src_rows + dst, _page_row(source, req, token, live, BLOCK, HOST_PAGES, SC, SS, SX))
    tl.store(dst_rows + dst, _page_row(hot, req, slot, live, BLOCK, HOT_PAGES, HC, HS, HX))


def publish_history(plan, owners, ends, source, hot, host_blocks, hot_blocks, src_rows, dst_rows, counts):
    """Fill the vLLM shared swap buffers in place, including zero-count padding."""
    n = owners.numel()
    if src_rows.shape != (n, 2048) or dst_rows.shape != src_rows.shape or counts.shape != (n,):
        raise ValueError("Recent pages require one native Top-2048 swap row per query")
    _history_rows[(n, 8)](
        plan.buffers["miss_tokens"],
        plan.buffers["miss_slots"],
        plan.buffers["miss_count"],
        source,
        hot,
        src_rows,
        dst_rows,
        owners,
        ends,
        counts,
        ends.numel(),
        plan.width * 2048,
        128,
        host_blocks,
        hot_blocks,
        source.size(1),
        *source.stride(),
        hot.size(1),
        *hot.stride(),
        256,
    )
