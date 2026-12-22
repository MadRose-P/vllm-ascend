# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.recent_page.ordered_pack import advance_recent
from vllm_ascend.hisparse.recent_page.ordered_rows import order_rows
from vllm_ascend.hisparse.recent_page.rows import (
    PackedLayerRows,
    attention_rows,
    publish_history,
)


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_history_rows_strided_tables():
    tokens = torch.zeros((2, 2048), dtype=torch.int32, device="npu")
    slots = torch.zeros_like(tokens)
    tokens[:, :3] = torch.tensor([[1, 129, 256], [128, 1, 0]], dtype=torch.int32)
    slots[:, :3] = torch.tensor([[129, 1, 256], [1, 129, 0]], dtype=torch.int32)
    counts = tokens.new_tensor([3, 2])
    plan = SimpleNamespace(width=1, buffers={"miss_count": counts, "miss_tokens": tokens, "miss_slots": slots})
    host = tokens.new_tensor([[4, -1, 0, -1], [1, -1, 2, -1]])[:, ::2]
    hot = tokens.new_tensor([[2, -1, 1, -1], [3, -1, 0, -1]])[:, ::2]
    src, dst, published = torch.empty_like(tokens), torch.empty_like(slots), torch.empty_like(counts)
    publish_history(plan, counts.new_tensor([0, 1]), counts.new_tensor([1, 2]), host, hot, 5, 4, src, dst, published)
    assert published.tolist() == [3, 2]
    assert src[:, :4].tolist() == [[512, 0, 127, -1], [255, 128, -1, -1]]
    assert dst[:, :4].tolist() == [[128, 256, 255, -1], [384, 0, -1, -1]]
    assert (dst[:, 4:] == -1).all().item()
    assert (src[:, 4:] == -1).all().item()


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_c8_recent_and_t_rows_share_hot_storage():
    width = C8_ROW_BYTES
    slab = torch.zeros(2048 * width, device="npu", dtype=torch.uint8)
    hot = slab.view(torch.float8_e4m3fn).as_strided((4, 128, width), (256 * width, width, 1), 16)
    bank = PackedLayerRows(2, 128, 4)
    assert bank.bind(1400 * width, hot.storage_offset(), hot.device) <= slab.numel()
    packed = torch.arange(4 * width, device="npu", dtype=torch.int32).to(torch.uint8).view(4, width)
    owners = torch.tensor([0, 0, 1, 1], device="npu", dtype=torch.int32)
    positions = owners.new_tensor([129, 130, 144, -1])
    ends = owners.new_tensor([2, 3])
    ids = owners.new_tensor([7, 0], dtype=torch.int64)
    resident = torch.zeros((4, 128, width), device="npu", dtype=torch.uint8)[::2]
    slots = owners.new_tensor([129, -1, 7, 11], dtype=torch.int64)
    bank.write(hot, packed, owners, positions, ends, ids, resident, slots, owners.new_tensor([3]), decode_rows=4)
    assert torch.equal(resident[1, 1], packed[0])
    assert torch.equal(resident[0, 7], packed[2])
    assert torch.count_nonzero(resident[0, 11]).item() == 0
    retained = bank.view(hot)
    assert torch.equal(retained[bank.ring_rows : bank.ring_rows + 2], packed[:2])
    assert torch.equal(retained[1:3], packed[:2])
    assert torch.count_nonzero(retained[3 : bank.ring_rows]).item() == 0

    view, base = bank.attention_cache(hot)
    assert view.data_ptr() == hot.data_ptr()
    assert bank.key_length.item() == view.shape[0]
    assert torch.equal(view[base + bank.ring_rows : base + bank.ring_rows + 2, 0].view(torch.uint8), packed[:2])
    slots = owners.new_full((4, 2048), -1)
    slots[0, :6] = owners.new_tensor([1, -1, 4097, 4224, 130, 1])
    table = owners.new_tensor([[3, -1, 1, -1], [2, -1, -1, -1]])[:, ::2]
    rows = attention_rows(slots, owners, table, 4096, 128, 4, 2, packed_base=base, hot_stride=256)
    assert rows[0, :6].tolist() == [769, base + 1, base + 256, 258, 769, -1]
    assert (rows[0, 6:] == -1).all().item()
    assert (rows[1:] == -1).all().item()

    prompt = torch.arange(130 * width, device="npu", dtype=torch.int32).to(torch.uint8).view(130, width)
    prompt_owners = torch.zeros(130, device="npu", dtype=torch.int32)
    prompt_positions = torch.arange(130, device="npu", dtype=torch.int32)
    bank.write(
        hot,
        prompt,
        prompt_owners,
        prompt_positions,
        owners.new_tensor([130]),
        owners.new_tensor([9], dtype=torch.int64),
        resident,
        torch.arange(130, device="npu", dtype=torch.int64),
        owners.new_tensor([130]),
        decode_rows=0,
    )
    retained = bank.view(hot)[: bank.ring_rows]
    assert torch.equal(retained[2:128], prompt[2:128])
    assert torch.equal(retained[:2], prompt[128:130])
    assert torch.equal(resident[0], prompt[:128])
    assert torch.equal(resident[1, :2], prompt[128:])


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_hot_page_changes_invalidate_only_affected_requests():
    table = torch.tensor([[4, -1, 6, -1], [1, -1, 2, -1]], device="npu", dtype=torch.int32)[:, ::2]
    previous = table.new_tensor([[4, 6], [1, 3]])
    request_ids = table.new_tensor([11, 12], dtype=torch.int64)
    low = table.new_tensor([124880, 124880])
    end = table.new_tensor([125002, 125002])
    reset = torch.empty(2, device="npu", dtype=torch.uint8)
    advance_recent[(2,)](
        request_ids,
        table.new_tensor([1, 2]),
        table.new_tensor([125000, 125000]),
        request_ids.clone(),
        low,
        end,
        reset,
        table,
        previous,
        2,
        4,
        128,
        2,
        *table.stride(),
    )
    assert reset.tolist() == [0, 1]
    assert low.tolist() == [124880, 125000]
    assert end.tolist() == [125001, 125001]
    torch.testing.assert_close(previous, table)


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_ordered_qli_mixed_cutoff_and_padding():
    indices = torch.arange(2048, dtype=torch.int32).repeat(4, 1)
    indices[2, 145:] = -1
    scores = torch.ones_like(indices, dtype=torch.float32)
    scores[:3, ::2] = 0
    expected = indices.clone()
    expected[0, ::2] |= 1 << 30
    expected[1] = torch.cat((indices[1, 1::2], indices[1, ::2]))
    actual = order_rows(indices.npu(), scores.npu(), 1)
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_native_swap_buffers_ragged_mtp_and_padding():
    # Two requests use respectively one and three of the four possible rows.
    # A request's miss union may span more than one native gather row.
    tokens = torch.arange(1, 8193, dtype=torch.int32, device="npu").repeat(2, 1)
    plan = SimpleNamespace(
        width=4,
        buffers={
            "miss_tokens": tokens,
            "miss_slots": tokens,
            "miss_count": tokens.new_tensor([2, 4097]),
        },
    )
    pages = torch.arange(128, device="npu", dtype=torch.int32).view(2, 64)
    owners = tokens.new_tensor([0, 1, 1, 1, -1])
    ends = tokens.new_tensor([1, 4])
    src = tokens.new_full((5, 2048), -2)
    dst = torch.empty_like(src)
    counts = torch.empty_like(owners)
    publish_history(plan, owners, ends, pages, pages.flip(0), 128, 128, src, dst, counts)
    assert counts.tolist() == [2, 2048, 2048, 1, 0]
    assert src[0, :3].tolist() == [0, 1, -1]
    assert dst[0, :3].tolist() == [8192, 8193, -1]
    assert src[1:4].flatten()[:4097].tolist() == list(range(8192, 8192 + 4097))
    assert dst[1:4].flatten()[:4097].tolist() == list(range(4097))
    assert (src[4] == -1).all().item() and (dst[4] == -1).all().item()
