# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.recent_page.rows import PackedLayerRows, attention_rows, history_rows


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_history_rows_strided_tables():
    tokens = torch.zeros((2, 2048), dtype=torch.int32, device="npu")
    slots = torch.zeros_like(tokens)
    tokens[:, :3] = torch.tensor([[1, 129, 256], [128, 1, 0]], dtype=torch.int32)
    slots[:, :3] = torch.tensor([[129, 1, 256], [1, 129, 0]], dtype=torch.int32)
    counts = tokens.new_tensor([3, 2])
    plan = SimpleNamespace(buffers={"miss_count": counts, "miss_tokens": tokens, "miss_slots": slots})
    host = tokens.new_tensor([[4, -1, 0, -1], [1, -1, 2, -1]])[:, ::2]
    hot = tokens.new_tensor([[2, -1, 1, -1], [3, -1, 0, -1]])[:, ::2]
    desc = history_rows(plan, 2, host, hot, 128, 5, 4)
    assert desc.counts.tolist() == [3, 2]
    assert desc.host_rows[:, :4].tolist() == [[512, 0, 127, -1], [255, 128, -1, -1]]
    assert desc.hot_rows[:, :4].tolist() == [[128, 256, 255, -1], [384, 0, -1, -1]]
    assert (desc.hot_rows[:, 4:] == -1).all().item()
    assert (desc.host_rows[:, 4:] == -1).all().item()


@pytest.mark.skipif(not is_950(), reason="Recent-page decode uses Ascend 950")
def test_c8_recent_and_t_rows_share_hot_storage():
    width = C8_ROW_BYTES
    slab = torch.zeros(2048 * width, device="npu", dtype=torch.uint8)
    hot = slab.view(torch.float8_e4m3fn).as_strided((4, 128, width), (256 * width, width, 1), 16)
    bank = PackedLayerRows(2, 128, 4)
    assert bank.bind(1400 * width, hot.storage_offset()) <= slab.numel()
    packed = torch.arange(4 * width, device="npu", dtype=torch.int32).to(torch.uint8).view(4, width)
    owners = torch.tensor([0, 0, 1, 1], device="npu", dtype=torch.int32)
    positions = owners.new_tensor([129, 130, 144, -1])
    ends = owners.new_tensor([2, 3])
    ids = owners.new_tensor([7, 0], dtype=torch.int64)
    bank.retain(hot, packed, owners, positions, ends, ids)
    retained = bank.view(hot)
    assert torch.equal(retained[bank.ring_rows : bank.ring_rows + 4], packed)
    assert torch.equal(retained[1:3], packed[:2])
    assert torch.count_nonzero(retained[3 : bank.ring_rows]).item() == 0

    view, base = bank.attention_cache(hot)
    assert view.data_ptr() == hot.data_ptr()
    assert torch.equal(view[base + bank.ring_rows : base + bank.ring_rows + 4, 0].view(torch.uint8), packed)
    slots = owners.new_full((4, 2048), -1)
    slots[0, :6] = owners.new_tensor([1, -1, 4097, 4224, 130, 1])
    table = owners.new_tensor([[3, -1, 1, -1], [2, -1, -1, -1]])[:, ::2]
    rows = attention_rows(slots, owners, table, 4096, 128, 4, 2, packed_base=base, hot_stride=256)
    assert rows[0, :6].tolist() == [769, base + 1, base + 256, 258, 769, -1]
    assert (rows[0, 6:] == -1).all().item()
    assert (rows[1:] == -1).all().item()
