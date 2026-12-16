# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local Echo state for one fixed-batch GLM IndexShare group."""

from pathlib import Path

import torch
from vllm.triton_utils import triton

from .ordered_pack import advance_recent, pack_rows, restore_slots

TOPK, CAPACITY = 2048, 8192


def workspace_elements(batch, width, capacity=CAPACITY):
    # Same int32 upper bound as the measured road2 harness, one block per request.
    topk = TOPK
    elements = batch * (capacity + 5 + width * 3 * topk)
    elements = (elements + 7) & ~7
    elements += batch * (3 * ((capacity + 31) // 32) + 8) + 2 * batch
    elements = (elements + 7) & ~7
    elements += batch * (2 * capacity + 1)
    shard = 4 * (1 << capacity.bit_length()) + 2 * 64 * 256 + 256 + 8192
    return ((elements + 1) & ~1) + batch * shard


def load_echo(library):
    path = Path(library).resolve(strict=True)
    if str(path) in torch.ops.loaded_libraries:
        return
    if hasattr(torch.ops.sparse_kv_plan_op, "echo_lru_qli") or hasattr(torch.ops.sparse_kv_plan_op, "echo_lru"):
        raise RuntimeError(f"another Echo library already registered in this worker; requested {path}")
    torch.ops.load_library(str(path))


class EchoPlan:
    """Persistent across steps. The worker owns one instance per independent group.

    Row r always identifies the same request until reset[r] is asserted for the
    next plan. Buffers, reset and positions must be on the worker's device.
    """

    def __init__(self, batch, width, token_columns, device, library, *, capacity):
        if not (1 <= batch <= 32 and 1 <= width <= 4 and 2 <= token_columns <= 1 << 24):
            raise ValueError("Echo requires B=1..32, P=1..4 and at most 2^24 token columns")
        if not width * TOPK <= capacity <= CAPACITY:
            raise ValueError("Echo capacity must hold all MTP rows and be at most 8192")
        load_echo(library)
        self.capacity = capacity
        self.batch, self.width, self.token_columns = batch, width, token_columns
        i32 = dict(device=device, dtype=torch.int32)
        self.htd = torch.full((batch, token_columns), -1, device=device, dtype=torch.int16)
        self.htd[:, 0] = 0
        self.dth = torch.full((batch, capacity + 1), torch.iinfo(torch.int32).max, **i32)
        self.lru = torch.zeros((batch, capacity + 8), **i32)
        self.free_slots = torch.zeros((batch, capacity + TOPK), **i32)
        self.free_slots[:, :capacity] = torch.arange(capacity, 0, -1, **i32)
        self.avail = torch.full((batch,), capacity, **i32)
        self.fifo = torch.ones((batch,), **i32)
        self.fresh = torch.ones((batch,), device=device, dtype=torch.uint8)
        self.spl = torch.full((batch,), token_columns, **i32)
        self.reset = torch.zeros_like(self.fresh)
        self.current_slots = torch.empty((batch * width, TOPK), **i32)
        self.buffers = dict(
            htd=self.htd,
            dth=self.dth,
            miss_count=torch.empty((batch,), **i32),
            miss_tokens=torch.empty((batch, width * TOPK), **i32),
            miss_slots=torch.empty((batch, width * TOPK), **i32),
        )
        self.workspace = torch.empty(workspace_elements(batch, width, capacity), **i32)

    def run_ordered(self, ordered, batch):
        """Plan a prefix of the allocated request rows in the same resident slots."""
        rows = slice(0, batch)
        out = self.buffers
        torch.ops.sparse_kv_plan_op.echo_lru_qli(
            ordered,
            self.spl[rows],
            self.reset[rows],
            self.htd[rows],
            self.dth[rows],
            self.lru[rows],
            self.free_slots[rows],
            self.avail[rows],
            self.fifo[rows],
            self.fresh[rows],
            self.current_slots[: batch * self.width],
            out["miss_count"][rows],
            out["miss_tokens"][rows],
            out["miss_slots"][rows],
            self.workspace,
            batch,
            False,
        )


class EchoGroup:
    """One position and residency plan shared by the IndexShare layers."""

    def __init__(self, plan, page):
        self.plan = plan
        self.page = page
        self.low = torch.zeros_like(plan.avail)
        self.end = torch.zeros_like(plan.avail)
        self.last_ids = torch.zeros(plan.batch, dtype=torch.long, device=plan.htd.device)
        self.request_ids = torch.zeros_like(self.last_ids)
        self.slots = None
        self.history = {}

    def prepare(self, indices, ids, owners, ends, positions, visible, pages, block, host_blocks):
        plan = self.plan
        batch = ids.numel()
        self.history.clear()
        advance_recent[(1,)](
            ids,
            ends,
            positions,
            self.last_ids,
            self.low,
            self.end,
            plan.reset,
            batch,
            positions.numel(),
            plan.width,
            self.page,
            triton.next_power_of_2(batch),
        )
        ordered, inverse = pack_rows(
            indices.reshape(-1, TOPK),
            ids,
            owners,
            ends,
            visible,
            pages,
            plan.width,
            block,
            host_blocks,
            plan.token_columns,
            recent_floor=self.low[:batch],
            capacity=plan.capacity,
        )
        plan.run_ordered(ordered, batch)
        self.slots = restore_slots(plan.current_slots[: batch * plan.width], inverse, owners, ends, plan.width)
