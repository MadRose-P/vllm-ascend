# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serial GLM recent-page decode for vLLM-Ascend v0.34.0rc1."""

import torch

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparseImpl,
    finish_hisparse_kv_update,
    hisparse_write_target,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.hisparse.cache_ops import scatter_packed_kv
from vllm_ascend.hisparse.recent_page.plan import TOPK, EchoGroup, EchoPlan
from vllm_ascend.hisparse.recent_page.rows import LayerRows, attention_rows, history_rows


class RecentHiSparseImpl(AscendHiSparseImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.vllm_config
        torch.ops.load_library(get_ascend_config().recent_page_config.bf16_indexer_library)
        runtime = self.hisparse_cache.runtime
        batch = runtime.max_num_reqs
        width = 1 + getattr(cfg.speculative_config, "num_speculative_tokens", 0)
        capacity = 4096 if width <= 2 else 8192
        if (
            runtime.kv_dtype != torch.bfloat16
            or self.enable_sparse_sfa_c8
            or (self.kv_lora_rank, self.qk_rope_head_dim, self.topk) != (512, 64, TOPK)
            or cfg.cache_config.block_size != 128
            or self.pcp_enabled
            or runtime.region_stride < capacity
            or not runtime.eager_host_mirror
        ):
            raise ValueError(
                "Recent-page decode requires GLM BF16 512+64, Top-2048, page 128, "
                "TP1/PCP1/DCP1, eager Host mirror and sufficient HiSparse Hot rows"
            )
        device = runtime.device
        shared = runtime.index_group
        if runtime.is_group_leader:
            plan = EchoPlan(
                batch,
                width,
                cfg.model_config.max_model_len + 1,
                device,
                get_ascend_config().recent_page_config.echo_library,
                capacity=capacity,
            )
            shared.echo = EchoGroup(plan, 128)
        self.echo = shared.echo
        # Construct before KV-cache memory profiling. Graph padding can exceed B*P.
        bank_rows = max(batch * width, cfg.compilation_config.max_cudagraph_capture_size or 0)
        self.rows = LayerRows(batch, 128, bank_rows, device)
        self.previous_hot_pages = torch.full((batch, capacity // 128), -1, device=device, dtype=torch.int32)
        runtime.echo_hot_pages = self.previous_hot_pages

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata):
        super()._prepare_indexer_metadata(indexer_metadata, attn_metadata)
        indexer_metadata.echo_decode_rows = 0 if self.hisparse_cache.draft_layer else attn_metadata.num_decode_tokens

    def _exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        m = attn_metadata
        # The speculator can run multiple draft forwards per scheduler step.
        # Keep its KV lifecycle on the framework's native draft path.
        if self.hisparse_cache.draft_layer:
            return super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, m)
        n = m.num_decode_tokens
        if m.num_prefills and self.hisparse_cache.runtime.is_group_leader:
            self.echo.last_ids[m.num_decodes : m.num_reqs].zero_()
        if not n:
            return super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, m)
        k = self.rows.k[self.rows.bank :]
        v = self.rows.v[self.rows.bank :]
        if n > k.size(0):
            raise ValueError("decode rows exceed the profiled T bank")
        if m.num_prefills or kv_no_split.size(0) > k.size(0):
            rope, latent = super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, m)
            k[:n].copy_(latent[:n])
            v[:n].copy_(rope[:n])
        else:
            total = kv_no_split.size(0)
            # Same fused RMSNorm/RoPE and rounding as native BF16 HiSparse.
            AscendSFAImpl._exec_kv_local(
                self,
                kv_no_split,
                cos,
                sin,
                (k.view(-1, 128, 1, 512), v.view(-1, 128, 1, 64)),
                self.rows.local_slots[:total],
                m,
            )
            latent, rope = k[:total], v[:total]
            cache = self.hisparse_cache
            dest, mapping, count = hisparse_write_target(cache, m, total, slots.numel())
            scatter_packed_kv(latent[:count], rope[:count], dest, mapping, m.query_start_loc[-1:])
            finish_hisparse_kv_update(cache, m)
        b = m.num_decodes
        self.rows.retain(
            m.req_id_per_token[:n], m.positions[:n], m.query_start_loc[1 : b + 1], self.echo.request_ids[:b]
        )
        return rope, latent

    def _decode_physical(self, query, rope, logical, m):
        cache = self.hisparse_cache
        if cache.draft_layer:
            return super()._decode_physical(query, rope, logical, m)
        rt = cache.runtime
        group = self.echo
        plan = group.plan
        b, n, block = m.num_decodes, m.num_decode_tokens, m.block_size
        owners = m.req_id_per_token[:n].contiguous()
        ends = m.query_start_loc[1 : b + 1].contiguous()
        ids = group.request_ids[:b]
        if rt.is_group_leader:
            pages = cache.source_block_table[:b]
            host_blocks = rt.host_cache.size(0) // block
            # HMA may assign a different Hot page to a live request. All layers
            # share Echo state, so a change in any member invalidates that row.
            for member in cache.index_group_caches:
                member_rt = member.runtime
                previous = member_rt.echo_hot_pages[:b]
                current = member_rt.hot_block_table[:b, : previous.size(1)]
                group.last_ids[:b].masked_fill_((previous != current).any(dim=1), 0)
                previous.copy_(current)
            positions = m.positions[:n].int()
            group.prepare(logical[:n], ids, owners, ends, positions, positions + 1, pages, block, host_blocks)
        hot = rt.hot.cache
        hot_table = rt.hot_block_table[:b]
        self._load_current_history(m)
        physical = attention_rows(group.slots, owners, hot_table, plan.capacity, block, hot.size(0), plan.batch)
        return self._attention_physical(query[:n], rope[:n], hot, physical, pack_rows=self.rows.pack)

    def _load_current_history(self, metadata):
        rt = self.hisparse_cache.runtime
        self.load_history(rt, self._history_descriptors(metadata))

    def _history_descriptors(self, metadata, *, parts=1, part=0):
        cache = self.hisparse_cache
        rt = cache.runtime
        b, block = metadata.num_decodes, metadata.block_size
        return history_rows(
            self.echo.plan,
            b,
            cache.source_block_table[:b],
            rt.hot_block_table[:b],
            block,
            rt.host_cache.size(0) // block,
            rt.hot.cache.size(0),
            parts=parts,
            part=part,
        )

    @staticmethod
    def load_history(runtime, descriptors):
        runtime.cache_ops.hisparse_gather_compact(
            runtime.host_cache, runtime.hot.cache, descriptors.host_rows, descriptors.hot_rows, descriptors.counts
        )


def update_request_ids(worker, request_ids, admitted):
    """Publish a generation per batch row before replay, including recycled state slots."""
    groups = [runtime.index_group.echo for runtime in worker.leader_runtimes if hasattr(runtime.index_group, "echo")]
    if not groups:
        return
    batch = groups[0].plan.batch
    names = list(request_ids or ())
    if len(names) > batch:
        raise ValueError("HiSparse request batch exceeds Echo capacity")
    names.extend([None] * (batch - len(names)))
    previous = getattr(worker, "_echo_names", [None] * batch)
    if names == previous and not admitted:
        return
    epoch = getattr(worker, "_echo_epoch", 0) + 1
    generations = getattr(worker, "_echo_generations", [0] * batch)
    for i, name in enumerate(names):
        if name is None:
            generations[i] = 0
        elif name != previous[i] or name in admitted:
            generations[i] = epoch
    worker._echo_names, worker._echo_generations, worker._echo_epoch = names, generations, epoch
    identity = torch.tensor(generations, dtype=torch.int64, pin_memory=True)
    for group in groups:
        group.request_ids.copy_(identity, non_blocking=True)
