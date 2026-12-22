# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the real Echo output and the native swap descriptors without launching Load."""

import argparse

import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.recent_page.plan import TOPK, EchoGroup, EchoPlan


def check(library, width):
    # Two independent requests. The second has a shorter verification span.
    capacity = 4096 if width <= 2 else 8192
    lengths = (width, max(1, width - 1))
    group = EchoGroup(EchoPlan(2, width, 126977, "npu", library, capacity=capacity), 128)
    group.request_ids.copy_(torch.tensor([1, 2], dtype=torch.int64))
    owners = torch.tensor([0] * lengths[0] + [1] * lengths[1] + [-1], dtype=torch.int32, device="npu")
    ends = owners.new_tensor([width, sum(lengths)])
    offsets = [i for size in lengths for i in range(size)] + [0]
    positions = owners.new_tensor(offsets, dtype=torch.long) + 125000
    pages = torch.arange(2 * 978, dtype=torch.int32, device="npu").view(2, -1)
    hot = torch.arange(2 * capacity // 128, dtype=torch.int32, device="npu").view(2, -1)
    base = torch.arange(TOPK, dtype=torch.int32).repeat(len(offsets), 1)
    indices = base.npu()
    slots, src, dst = (torch.empty_like(indices) for _ in range(3))
    counts = torch.empty_like(owners)

    def run():
        group.resolve(indices, owners, ends, positions, pages, hot, pages.numel(), hot.numel(), slots, src, dst, counts)

    def verify(expected):
        start = 0
        for req, size in enumerate(lengths):
            rows = slice(start, start + size)
            n = expected[req]
            assert group.plan.buffers["miss_count"][req].item() == n
            assert counts[rows].tolist() == [min(TOPK, max(0, n - i * TOPK)) for i in range(size)]
            host = src[rows].cpu().flatten()
            device = dst[rows].cpu().flatten()
            # Identity tables with different bases: no aliasing between requests.
            if n:
                token = host[:n] - req * 978 * 128
                dest = device[:n] - req * capacity
                assert sorted(token.tolist()) == list(range(n))
                assert len(set(dest.tolist())) == n and dest.min() >= 0 and dest.max() < capacity
                mapping = torch.empty(n, dtype=torch.int32)
                mapping[token.long()] = dest
                assert torch.equal(slots[rows].cpu(), mapping[indices[rows].cpu().long()])
            assert (host[n:] == -1).all() and (device[n:] == -1).all()
            start += size
        assert counts[-1].item() == 0 and (slots[-1] == -1).all()

    run()
    verify([TOPK, TOPK])
    # Request 0 has P identical rows. Changing execution mode must not clear the LRU.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    group.request_ids.add_(10)
    graph.replay()
    verify([TOPK, TOPK])
    first_slots = slots.clone()
    positions.add_(1)
    graph.replay()
    verify([0, 0])
    assert torch.equal(slots, first_slots)

    # Partial overlap crosses a 2048-entry chunk boundary. No per-query duplication.
    indices.copy_(base + torch.tensor(offsets, dtype=torch.int32)[:, None] * 512)
    group.request_ids.add_(10)
    graph.replay()
    partial = [TOPK + (size - 1) * 512 for size in lengths]
    verify(partial)
    print(
        f"MTP{width - 1} request 0: {width * TOPK} selections, {TOPK} identical-row misses, "
        f"0 warm misses, {partial[0]} partial-overlap misses"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", help="Path to libsimt_vs_echo_ops.so")
    args = parser.parse_args()
    torch.npu.set_device(0)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        for width in range(1, 5):
            check(args.library, width)
