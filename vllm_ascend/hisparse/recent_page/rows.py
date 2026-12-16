# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Echo logical slots on vLLM 0.34 HiSparse paged Hot and packed Host storage."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES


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
    req = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = req * K + col
    live = col < tl.load(counts + req)
    # Echo reserves zero for padding and numbers both tokens and slots from one.
    token = tl.load(tokens + offset, mask=live, other=0) - 1
    slot = tl.load(slots + offset, mask=live, other=0) - 1
    tl.store(src_rows + offset, _page_row(source, req, token, live, BLOCK, HOST_PAGES, SC, SS, SX))
    tl.store(dst_rows + offset, _page_row(hot, req, slot, live, BLOCK, HOT_PAGES, HC, HS, HX))


def history_rows(plan, batch, source_table, hot_table, block, host_blocks, hot_blocks):
    counts = plan.buffers["miss_count"][:batch]
    tokens = plan.buffers["miss_tokens"][:batch]
    slots = plan.buffers["miss_slots"][:batch]
    host_rows, hot_rows = torch.empty_like(tokens), torch.empty_like(slots)
    k = tokens.size(1)
    _history_rows[(batch, k // 256)](
        tokens,
        slots,
        counts,
        source_table,
        hot_table,
        host_rows,
        hot_rows,
        k,
        block,
        host_blocks,
        hot_blocks,
        source_table.size(1),
        *source_table.stride(),
        hot_table.size(1),
        *hot_table.stride(),
        256,
    )
    return HistoryRows(host_rows, hot_rows, counts)


@triton.jit
def _check_hot_pages(current, previous, request_ids, PAGES: tl.constexpr, STRIDE: tl.constexpr, STEP: tl.constexpr):
    req = tl.program_id(0)
    page = tl.arange(0, PAGES)
    address = previous + req * PAGES + page
    now = tl.load(current + req * STRIDE + page * STEP)
    old = tl.load(address)
    tl.store(address, now)
    changed = tl.max((now != old).to(tl.int32), 0)
    tl.store(request_ids + req, 0, mask=changed != 0)


def check_hot_pages(current, previous, request_ids):
    _check_hot_pages[(current.size(0),)](current, previous, request_ids, current.size(1), *current.stride())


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
    HOT_STRIDE: tl.constexpr,
    DIRECT_BASE: tl.constexpr,
    COMPACT: tl.constexpr,
):
    row = tl.program_id(0)
    owner = tl.load(owners + row)
    col = tl.arange(0, K)
    slot = tl.load(slots + row * K + col)
    hist = _page_row(table, owner, slot, (slot < CAP) & (owner >= 0) & (owner < BATCH), BLOCK, PAGES, SC, SS, SX)
    direct = tl.where(slot < CAP + BLOCK, owner * BLOCK + slot - CAP, BATCH * BLOCK + slot - CAP - BLOCK)
    if HOT_STRIDE != BLOCK:
        hist = tl.where(hist >= 0, hist // BLOCK * HOT_STRIDE + hist % BLOCK, -1)
    direct_valid = (slot >= CAP) & (owner >= 0) & (owner < BATCH)
    physical = tl.where(direct_valid, DIRECT_BASE + direct, hist)
    if COMPACT:
        valid = physical >= 0
        prefix = tl.cumsum(valid.to(tl.int32), 0)
        col = tl.where(valid, prefix - 1, tl.sum(valid.to(tl.int32), 0) + col - prefix)
    tl.store(out + row * K + col, physical)


def attention_rows(
    slots, owners, table, capacity, block, hot_blocks, batch_capacity, *, packed_base=None, hot_stride=None
):
    """Translate Echo slots to BF16 virtual rows or native C8 physical row IDs."""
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
        block if hot_stride is None else hot_stride,
        hot_blocks * block if packed_base is None else packed_base,
        packed_base is not None,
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
def _write_packed_rows(
    packed,
    bank,
    owners,
    positions,
    ends,
    ids,
    resident,
    resident_slots,
    valid_write_rows,
    B: tl.constexpr,
    PAGE: tl.constexpr,
    RING_ROWS: tl.constexpr,
    BYTES: tl.constexpr,
    ROWS: tl.constexpr,
    DECODE_ROWS: tl.constexpr,
    WRITE_ROWS: tl.constexpr,
    RESIDENT_ROWS: tl.constexpr,
    RESIDENT_BLOCK: tl.constexpr,
    RESIDENT_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    owner = tl.load(owners + row)
    valid = (owner >= 0) & (owner < B)
    end = tl.load(ends + owner, mask=valid, other=0)
    valid &= row < end
    valid &= tl.load(ids + owner, mask=valid, other=0) != 0
    start = tl.load(ends + owner - 1, mask=valid & (owner > 0), other=0)
    valid &= row >= start
    position = tl.load(positions + row, mask=valid, other=-1)
    recent = valid & (position >= 0)
    if DECODE_ROWS != ROWS:
        last_position = tl.load(positions + end - 1, mask=valid, other=0)
        recent &= position >= last_position - PAGE + 1
    write_token = valid & (row < DECODE_ROWS)
    slot = tl.load(resident_slots + row, mask=(row < WRITE_ROWS) & (row < tl.load(valid_write_rows)), other=-1)
    write_resident = (slot >= 0) & (slot < RESIDENT_ROWS)
    col = tl.arange(0, TILE)
    payload = tl.load(packed + row * BYTES + col, mask=(recent | write_token | write_resident) & (col < BYTES), other=0)
    recent_row = owner * PAGE + position % PAGE
    tl.store(bank + recent_row * BYTES + col, payload, mask=recent & (col < BYTES))
    tl.store(bank + (RING_ROWS + row) * BYTES + col, payload, mask=write_token & (col < BYTES))
    offset = slot.to(tl.int64) // RESIDENT_BLOCK * RESIDENT_STRIDE + slot % RESIDENT_BLOCK * BYTES
    tl.store(resident + offset + col, payload, mask=write_resident & (col < BYTES))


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


class PackedLayerRows:
    """C8 recent and T banks in the same allocation as the layer's Hot view."""

    def __init__(self, batch, page, bank_rows):
        self.page = page
        self.ring_rows = batch * page
        self.token_rows = triton.cdiv(bank_rows, page) * page
        self.offset: int | None = None
        self.key_length: torch.Tensor | None = None

    @property
    def nbytes(self):
        return (self.ring_rows + self.token_rows) * C8_ROW_BYTES

    def bind(self, cursor, hot_offset, device):
        # QSFA addresses the bank relative to the layer's Hot base in packed rows.
        self.offset = cursor + (hot_offset - cursor) % C8_ROW_BYTES
        end = self.offset + self.nbytes
        rows = (end - hot_offset) // C8_ROW_BYTES
        if rows > torch.iinfo(torch.int32).max:
            raise ValueError("Recent-page C8 physical row IDs must fit int32")
        self.key_length = torch.full((1,), rows, dtype=torch.int32, device=device)
        return end

    def view(self, hot):
        assert self.offset is not None
        return hot.as_strided(
            (self.ring_rows + self.token_rows, C8_ROW_BYTES), (C8_ROW_BYTES, 1), storage_offset=self.offset
        ).view(torch.uint8)

    def write(self, hot, packed, owners, positions, ends, ids, resident, slots, valid_write_rows, *, decode_rows):
        if decode_rows > self.token_rows:
            raise ValueError("decode rows exceed the profiled C8 T bank")
        _write_packed_rows[(owners.numel(),)](
            packed,
            self.view(hot),
            owners,
            positions,
            ends,
            ids,
            resident,
            slots,
            valid_write_rows,
            ends.numel(),
            self.page,
            self.ring_rows,
            C8_ROW_BYTES,
            owners.numel(),
            decode_rows,
            slots.numel(),
            resident.size(0) * resident.size(1),
            resident.size(1),
            resident.stride(0),
            triton.next_power_of_2(C8_ROW_BYTES),
            multibuffer=False,
        )

    def attention_cache(self, hot):
        assert self.offset is not None
        base = (self.offset - hot.storage_offset()) // C8_ROW_BYTES
        rows = base + self.ring_rows + self.token_rows
        view = hot.as_strided((rows, 1, C8_ROW_BYTES), (C8_ROW_BYTES, C8_ROW_BYTES, 1))
        return view, base
