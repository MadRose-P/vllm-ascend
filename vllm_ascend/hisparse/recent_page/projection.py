# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental projection overlap for vLLM-Ascend 0.34 decode. Bound each copy to an attention projection window."""

import torch

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.hisparse.recent_page.attention import RecentHiSparseImpl


class ProjectionAttention(RecentHiSparseImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = get_ascend_config().recent_page_config.projection_overlap
        group = self.index_group
        if self.index_group_index == 0:
            group.projection_layers = []
            group.projection_stream = torch.npu.Stream(device=self.rows.k.device)
        group.projection_layers.append(self)
        self.ready = torch.npu.Event()
        self.copied = torch.npu.Event()
        self.outgoing = None
        self.incoming = None

    def _submit(self, metadata, parts, part):
        side = self.index_group.projection_stream
        self.ready.record()
        with torch.npu.stream(side):
            side.wait_event(self.ready)
            desc = self._history_descriptors(metadata, parts=parts, part=part)
            self.load_history(self.hisparse_cache.runtime, desc)
            self.copied.record(side)

    def _decode_physical(self, query, rope, logical, m):
        result = super()._decode_physical(query, rope, logical, m)
        layers = self.index_group.projection_layers
        successor = self.index_group_index + 1
        if (
            self.mode != "serial"
            and not self.hisparse_cache.draft_layer
            and not m.num_prefills
            and successor < len(layers)
            and not layers[successor].hisparse_cache.draft_layer
        ):
            self.outgoing = layers[successor], m
        return result

    def _v_up_proj(self, x):
        if self.outgoing is not None:
            following, m = self.outgoing
            parts = 2 if self.mode == "split" else 1
            following._submit(m, parts, 0)
            following.incoming = parts
        return super()._v_up_proj(x)

    def forward(self, *args, **kwargs):
        try:
            return super().forward(*args, **kwargs)
        finally:
            if self.outgoing is not None:
                # Close V-up/O-proj before control returns to the decoder's FFN.
                following, _ = self.outgoing
                torch.npu.current_stream().wait_event(following.copied)
                self.outgoing = None

    def _q_proj_and_k_up_proj(self, x):
        if self.incoming != 2:
            return super()._q_proj_and_k_up_proj(x)
        self._submit(self.active_metadata, 2, 1)
        out = super()._q_proj_and_k_up_proj(x)
        torch.npu.current_stream().wait_event(self.copied)
        self.incoming = 1
        return out

    def _forward_impl(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        self.active_metadata = attn_metadata
        try:
            return super()._forward_impl(layer_name, hidden_states, kv_cache, attn_metadata, output)
        finally:
            self.active_metadata = None

    def _load_current_history(self, metadata):
        if self.incoming is None:
            return super()._load_current_history(metadata)
        if self.incoming != 1:
            raise RuntimeError("The split load did not pass through the Q projection")
        self.incoming = None
