# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Echo logical slots on vLLM 0.34 HiSparse paged Hot and packed Host storage."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton


@dataclass
class HistoryRows:
    host_rows: torch.Tensor
    hot_rows: torch.Tensor
    counts: torch.Tensor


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
    part_counts,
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
    PARTS: tl.constexpr,
    PART: tl.constexpr,
):
    req = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    count = tl.load(counts + req)
    offset = req * K + col * PARTS + PART
    live = col * PARTS + PART < count
    if PARTS > 1:
        if tl.program_id(1) == 0:
            tl.store(part_counts + req, (count + PARTS - 1 - PART) // PARTS)
    # Echo reserves zero for padding and numbers both tokens and slots from one.
    token = tl.load(tokens + offset, mask=live, other=0) - 1
    slot = tl.load(slots + offset, mask=live, other=0) - 1
    out = req * (K // PARTS) + col
    tl.store(src_rows + out, _page_row(source, req, token, live, BLOCK, HOST_PAGES, SC, SS, SX))
    tl.store(dst_rows + out, _page_row(hot, req, slot, live, BLOCK, HOT_PAGES, HC, HS, HX))


def history_rows(plan, batch, source_table, hot_table, block, host_blocks, hot_blocks, *, parts=1, part=0):
    counts = plan.buffers["miss_count"][:batch]
    tokens = plan.buffers["miss_tokens"][:batch]
    slots = plan.buffers["miss_slots"][:batch]
    k = tokens.size(1)
    assert parts in (1, 2) and 0 <= part < parts and k % (parts * 256) == 0
    host_rows = tokens.new_empty((batch, k // parts))
    hot_rows = torch.empty_like(host_rows)
    part_counts = counts if parts == 1 else torch.empty_like(counts)
    _history_rows[(batch, k // (parts * 256))](
        tokens,
        slots,
        counts,
        source_table,
        hot_table,
        host_rows,
        hot_rows,
        part_counts,
        k,
        block,
        host_blocks,
        hot_blocks,
        source_table.size(1),
        *source_table.stride(),
        hot_table.size(1),
        *hot_table.stride(),
        256,
        parts,
        part,
    )
    return HistoryRows(host_rows, hot_rows, part_counts)


@triton.jit
def _attention_rows(
    slots,
    owners,
    table,
    out,
    K: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGES: tl.constexpr,
    BATCH: tl.constexpr,
    SC: tl.constexpr,
    SS: tl.constexpr,
    SX: tl.constexpr,
):
    row = tl.program_id(0)
    owner = tl.load(owners + row)
    col = tl.arange(0, K)
    slot = tl.load(slots + row * K + col)
    hist = _page_row(table, owner, slot, (slot < CAP) & (owner >= 0) & (owner < BATCH), BLOCK, PAGES, SC, SS, SX)
    direct = tl.where(slot < CAP + BLOCK, owner * BLOCK + slot - CAP, BATCH * BLOCK + slot - CAP - BLOCK)
    tl.store(out + row * K + col, tl.where(slot >= CAP, PAGES * BLOCK + direct, hist))


def attention_rows(slots, owners, table, capacity, block, hot_blocks, batch_capacity):
    """Virtual rows following the Hot slab address this layer's split recent and T banks."""
    out = torch.empty_like(slots)
    _attention_rows[(slots.size(0),)](
        slots,
        owners,
        table,
        out,
        slots.size(1),
        capacity,
        block,
        hot_blocks,
        batch_capacity,
        table.size(1),
        *table.stride(),
    )
    return out


@triton.jit
def _retain(
    k,
    v,
    owners,
    positions,
    ends,
    ids,
    recent_k,
    recent_v,
    B: tl.constexpr,
    PAGE: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
):
    row = tl.program_id(0)
    owner = tl.load(owners + row)
    valid = (owner >= 0) & (owner < B)
    valid &= row < tl.load(ends + owner, mask=valid, other=0)
    valid &= tl.load(ids + owner, mask=valid, other=0) != 0
    position = tl.load(positions + row)
    if valid & (position >= 0):
        dst = owner * PAGE + position % PAGE
        x = tl.arange(0, KD)
        y = tl.arange(0, VD)
        tl.store(recent_k + dst * KD + x, tl.load(k + row * KD + x))
        tl.store(recent_v + dst * VD + y, tl.load(v + row * VD + y))


@triton.jit
def _pack_selected(
    hot,
    rows,
    direct_k,
    direct_v,
    out_k,
    out_v,
    HOT: tl.constexpr,
    DIRECT: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    index = tl.load(rows + row * K + col)
    h = (index >= 0) & (index < HOT)
    d = (index >= HOT) & (index < HOT + DIRECT)
    base = index.to(tl.int64) // BLOCK * STRIDE + index % BLOCK * (KD + VD)
    x = tl.arange(0, KD)
    y = tl.arange(0, VD)
    dk = tl.load(direct_k + (index - HOT) * KD + x, mask=d, other=0)
    dv = tl.load(direct_v + (index - HOT) * VD + y, mask=d, other=0)
    k = tl.load(hot + base + x, mask=h, other=0)
    v = tl.load(hot + base + KD + y, mask=h, other=0)
    dst = (row * K + col).to(tl.int64)
    tl.store(out_k + dst * KD + x, tl.where(d, dk, k))
    tl.store(out_v + dst * VD + y, tl.where(d, dv, v))


class LayerRows:
    def __init__(self, batch, page, bank_rows, device):
        self.page = page
        self.bank = batch * page
        rows = self.bank + triton.cdiv(bank_rows, page) * page
        self.k = torch.empty((rows, 512), device=device, dtype=torch.bfloat16)
        self.v = torch.empty((rows, 64), device=device, dtype=torch.bfloat16)
        self.local_slots = torch.arange(rows - self.bank, device=device, dtype=torch.int64)

    def retain(self, owners, positions, ends, ids):
        k, v = self.k[self.bank :], self.v[self.bank :]
        _retain[(owners.numel(),)](k, v, owners, positions, ends, ids, self.k, self.v, ends.numel(), self.page, 512, 64)

    def pack(self, hot, rows, out_k, out_v, latent_dim):
        assert latent_dim == 512 and rows.is_contiguous()
        _pack_selected[rows.shape](
            hot,
            rows,
            self.k,
            self.v,
            out_k,
            out_v,
            hot.size(0) * hot.size(1),
            self.k.size(0),
            hot.size(1),
            hot.stride(0),
            rows.size(1),
            512,
            64,
        )
