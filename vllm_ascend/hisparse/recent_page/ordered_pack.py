# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse ragged row packing and the inverse mapping for native SFA slot order."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack(
    ids,
    owners,
    ends,
    visible,
    pages,
    encoded,
    packed,
    inverse,
    floor,
    rows: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
    page_columns: tl.constexpr,
    page_stride: tl.constexpr,
    page_step: tl.constexpr,
    host_blocks: tl.constexpr,
    padding: tl.constexpr,
    K: tl.constexpr,
    direct: tl.constexpr,
    capacity: tl.constexpr,
):
    group = tl.program_id(0)
    request = group // width
    start = tl.load(ends + request - 1, mask=request > 0, other=0)
    end = tl.load(ends + request)
    row = start + group % width
    has_row = (row >= 0) & (row < rows) & (row < end) & (end - start <= width)
    real = (tl.load(ids + request) != 0) & has_row
    real &= tl.load(owners + row, mask=has_row, other=-1) == request
    limit = tl.load(visible + row, mask=real, other=-1).to(tl.int32)
    if direct:
        limit += 1
    col = tl.arange(0, K)
    value = tl.load(encoded + row * K + col, mask=real, other=-1)
    pos = value & 0x3FFFFFFF
    page = pos // block
    keep = (value >= 0) & (pos < limit) & (pos < padding - 1) & (page < page_columns)
    physical = tl.load(pages + request * page_stride + page * page_step, mask=keep, other=-1)
    keep &= (physical >= 0) & (physical < host_blocks)
    valid = keep
    if direct:
        # The current verification span and its retained predecessors already live in HBM.
        recent = keep & (pos >= tl.load(floor + request))
        keep = keep & ~recent
    count = tl.cumsum(keep.to(tl.int32), 0)
    packed_col = tl.where(keep, count - 1, tl.sum(keep.to(tl.int32), 0) + col - count)
    tl.store(packed + group * K + packed_col, tl.where(keep, pos, padding))
    # Restore the indexer's original column even when a page was masked.
    strong = (value >= 0) & (value < 0x40000000)
    prefix = tl.cumsum(strong.to(tl.int32), 0)
    native_col = tl.where(strong, prefix - 1, tl.sum(strong.to(tl.int32), 0) + col - prefix)
    lookup = tl.where(keep, packed_col, -1)
    if direct:
        stable = limit - 1 - (row - start)
        bank_slot = capacity + block + start + pos - stable
        recent_slot = tl.where(pos >= stable, bank_slot, capacity + pos % block)
        lookup = tl.where(valid & recent, -2 - recent_slot, lookup)
    tl.store(inverse + group * K + native_col, lookup)


@triton.jit
def _restore(slots, inverse, owners, ends, out, batch: tl.constexpr, width: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    request = tl.load(owners + row)
    valid = (request >= 0) & (request < batch)
    start = tl.load(ends + request - 1, mask=valid & (request > 0), other=0)
    end = tl.load(ends + request, mask=valid, other=0)
    group = request * width + row - start
    valid &= (row >= start) & (row < end) & (end - start <= width)
    col = tl.arange(0, K)
    src = tl.load(inverse + group * K + col, mask=valid, other=-1)
    slot = tl.load(slots + group * K + src, mask=src >= 0, other=0)
    tl.store(out + row * K + col, tl.where(src < -1, -2 - src, slot - 1))


def pack_rows(
    encoded, ids, owners, ends, visible, pages, width, block, host_blocks, padding, *, recent_floor=None, capacity=0
):
    rows, k = encoded.shape
    if k != 2048 or not all(x.is_contiguous() for x in (encoded, ids, owners, ends, visible)):
        raise ValueError("Ordered GLM decode expects contiguous Top-2048 rows and row metadata")
    groups = ids.numel() * width
    packed = encoded.new_empty((groups, k))
    inverse = torch.empty_like(packed)
    _pack[(groups,)](
        ids,
        owners,
        ends,
        visible,
        pages,
        encoded,
        packed,
        inverse,
        ids if recent_floor is None else recent_floor,
        rows,
        width,
        block,
        pages.size(1),
        pages.stride(0),
        pages.stride(1),
        host_blocks,
        padding,
        k,
        recent_floor is not None,
        capacity,
    )
    return packed, inverse


def restore_slots(slots, inverse, owners, ends, width):
    out = slots.new_empty((owners.numel(), slots.size(1)))
    _restore[(out.size(0),)](slots, inverse, owners, ends, out, ends.numel(), width, slots.size(1))
    return out


@triton.jit
def advance_recent(
    ids,
    ends,
    stable_by_row,
    last_ids,
    low,
    previous_end,
    reset,
    batch: tl.constexpr,
    rows: tl.constexpr,
    width: tl.constexpr,
    page: tl.constexpr,
    lanes: tl.constexpr,
):
    i = tl.arange(0, lanes)
    active = i < batch
    start = tl.load(ends + i - 1, mask=active & (i > 0), other=0)
    end = tl.load(ends + i, mask=active, other=0)
    id_now = tl.load(ids + i, mask=active, other=0)
    same = id_now == tl.load(last_ids + i, mask=active, other=0)
    stable = tl.load(stable_by_row + tl.minimum(tl.maximum(start, 0), rows - 1), mask=active, other=0).to(tl.int32)
    old_low = tl.load(low + i, mask=active, other=0)
    old_end = tl.load(previous_end + i, mask=active, other=0)
    contiguous = same & (stable >= old_low) & (stable <= old_end)
    length = tl.where(id_now != 0, tl.minimum(tl.maximum(end - start, 0), width), 0)
    high = stable + length
    floor = tl.maximum(tl.where(contiguous, old_low, stable), high - page)
    tl.store(low + i, floor, mask=active)
    tl.store(previous_end + i, high, mask=active)
    tl.store(reset + i, ~contiguous, mask=active)
    tl.store(last_ids + i, id_now, mask=active)
