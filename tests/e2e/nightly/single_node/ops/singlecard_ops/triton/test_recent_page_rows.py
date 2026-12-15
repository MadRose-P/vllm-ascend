# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.recent_page.rows import history_rows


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

    for part in (0, 1):
        split = history_rows(plan, 2, host, hot, 128, 5, 4, parts=2, part=part)
        torch.testing.assert_close(split.counts, (counts + 1 - part) // 2)
        torch.testing.assert_close(split.host_rows, desc.host_rows[:, part::2])
        torch.testing.assert_close(split.hot_rows, desc.hot_rows[:, part::2])
