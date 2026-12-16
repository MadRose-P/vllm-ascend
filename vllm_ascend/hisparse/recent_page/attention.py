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
from vllm_ascend.attention.utils import PreprocessType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.hisparse.cache_ops import scatter_packed_kv
from vllm_ascend.hisparse.recent_page.plan import TOPK, EchoGroup, EchoPlan
from vllm_ascend.hisparse.recent_page.rows import (
    LayerRows,
    PackedLayerRows,
    attention_rows,
    check_hot_pages,
    history_rows,
)


class RecentHiSparseImpl(AscendHiSparseImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.vllm_config
        torch.ops.load_library(get_ascend_config().recent_page_config.bf16_indexer_library)
        runtime = self.hisparse_cache.runtime
        batch = runtime.max_num_reqs
        width = 1 + getattr(cfg.speculative_config, "num_speculative_tokens", 0)
        capacity = 4096 if width <= 2 else 8192
        supported_dtype = (
            self.c8_cache_dtype == torch.float8_e4m3fn
            if self.enable_sparse_sfa_c8
            else runtime.kv_dtype == torch.bfloat16
        )
        if (
            not supported_dtype
            or (self.kv_lora_rank, self.qk_rope_head_dim, self.topk) != (512, 64, TOPK)
            or cfg.cache_config.block_size != 128
            or self.pcp_enabled
            or runtime.region_stride < capacity
            or not runtime.eager_host_mirror
        ):
            raise ValueError(
                "Recent-page decode requires GLM BF16 or FP8 512+64, Top-2048, page 128, "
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
        self.rows = (
            PackedLayerRows(batch, 128, bank_rows)
            if self.enable_sparse_sfa_c8
            else LayerRows(batch, 128, bank_rows, device)
        )
        self.previous_hot_pages = torch.full((batch, capacity // 128), -1, device=device, dtype=torch.int32)
        runtime.echo_hot_pages = self.previous_hot_pages

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        if self.enable_sparse_sfa_c8 and self.preprocess_type is PreprocessType.PROLOG_V3:
            self._c8_prolog_workspace()
        return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata):
        super()._prepare_indexer_metadata(indexer_metadata, attn_metadata)
        indexer_metadata.echo_decode_rows = 0 if self.hisparse_cache.draft_layer else attn_metadata.num_decode_tokens

    def _write_and_retain_c8(self, packed, num_slot_rows, m):
        cache = self.hisparse_cache
        resident, slots, _ = hisparse_write_target(cache, m, packed.size(0), num_slot_rows)
        self.rows.write(
            cache.runtime.hot.cache,
            packed,
            m.req_id_per_token[: packed.size(0)],
            m.positions[: packed.size(0)],
            m.query_start_loc[1 : m.num_reqs + 1],
            self.echo.request_ids[: m.num_reqs],
            resident.view(torch.uint8),
            slots,
            getattr(m, "hisparse_num_valid_write_rows", m.query_start_loc[-1:]),
            decode_rows=m.num_decode_tokens,
        )
        finish_hisparse_kv_update(cache, m)

    def _sfa_preprocess_prolog_v3(self, hidden_states, kv_cache, cos, sin, slot_mapping, *, attn_metadata=None):
        m = attn_metadata
        if m is None or self.hisparse_cache.draft_layer:
            return super()._sfa_preprocess_prolog_v3(hidden_states, kv_cache, cos, sin, slot_mapping, attn_metadata=m)
        if m.num_prefills and self.hisparse_cache.runtime.is_group_leader:
            self.echo.last_ids[m.num_decodes : m.num_reqs].zero_()
        # Keep Prolog's projection and quantization while routing the packed
        # output through a dense token-indexed workspace for T and Resident.
        scratch, local_slots = self._c8_prolog_workspace()
        rows = hidden_states.shape[0]
        if rows > local_slots.numel():
            raise ValueError("HiSparse Prolog input exceeds its profiled C8 workspace")
        result = AscendSFAImpl._sfa_preprocess_prolog_v3(
            self, hidden_states, (scratch,), cos, sin, local_slots[:rows], attn_metadata=m
        )
        packed = scratch.view(torch.uint8).view(-1, C8_ROW_BYTES)[:rows]
        self._write_and_retain_c8(packed, slot_mapping.numel(), m)
        return result

    def _exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        m = attn_metadata
        # The speculator can run multiple draft forwards per scheduler step.
        # Keep its KV lifecycle on the framework's native draft path.
        if self.hisparse_cache.draft_layer:
            return super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, m)
        n = m.num_decode_tokens
        if m.num_prefills and self.hisparse_cache.runtime.is_group_leader:
            self.echo.last_ids[m.num_decodes : m.num_reqs].zero_()
        if self.enable_sparse_sfa_c8:
            rope, latent, scales = AscendSFAImpl._exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, m)
            packed = pack_c8_components(latent.contiguous(), rope.contiguous(), scales.contiguous())
            self._write_and_retain_c8(packed, slots.numel(), m)
            return rope, latent, scales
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
        pages = cache.source_block_table[:b]
        host_blocks = rt.host_cache.size(0) // block
        if rt.is_group_leader:
            # HMA may assign a different Hot page to a live request. All layers
            # share Echo state, so a change in any member invalidates that row.
            checked_tables = set()
            for member in cache.index_group_caches:
                member_rt = member.runtime
                previous = member_rt.echo_hot_pages[:b]
                current = member_rt.hot_block_table[:b, : previous.size(1)]
                table = (current.data_ptr(), current.stride())
                if table not in checked_tables:
                    check_hot_pages(current, previous, group.last_ids[:b])
                    checked_tables.add(table)
            positions = m.positions[:n].int()
            group.prepare(logical[:n], ids, owners, ends, positions, positions + 1, pages, block, host_blocks)
        hot = rt.hot.cache
        hot_table = rt.hot_block_table[:b]
        # Layers with the same page tables can share row IDs. Each gather
        # still uses its own Host and Hot tensors and their physical strides.
        layout = (
            pages.data_ptr(),
            pages.shape,
            pages.stride(),
            host_blocks,
            hot_table.data_ptr(),
            hot_table.shape,
            hot_table.stride(),
            hot.size(0),
        )
        desc = group.history.get(layout)
        if desc is None:
            desc = history_rows(plan, b, pages, hot_table, block, host_blocks, hot.size(0))
            group.history[layout] = desc
        self.load_history(rt, desc)
        if self.enable_sparse_sfa_c8:
            view, base = self.rows.attention_cache(hot)
            physical = attention_rows(
                group.slots,
                owners,
                hot_table,
                plan.capacity,
                block,
                hot.size(0),
                plan.batch,
                packed_base=base,
                hot_stride=hot.stride(0) // C8_ROW_BYTES,
            )
            query_lengths, _ = rt.cache_ops.attention_lengths
            return self._c8_physical_attention(
                query[:n],
                rope[:n],
                view,
                physical,
                indices_are_mapped=True,
                lengths=(query_lengths[n : n + 1], self.rows.key_length),
            )
        physical = attention_rows(group.slots, owners, hot_table, plan.capacity, block, hot.size(0), plan.batch)
        return self._attention_physical(query[:n], rope[:n], hot, physical, pack_rows=self.rows.pack)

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
