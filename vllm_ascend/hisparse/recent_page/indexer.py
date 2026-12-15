# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ordered decode indices and native column order for prefill and draft rows."""

import torch
from cann_ops_transformer_gptv2ordered.ops.attention.quant_lightning_indexer_v2_ordered import (
    quant_lightning_indexer_v2_ordered as compute,
)
from cann_ops_transformer_gptv2ordered.ops.attention.quant_lightning_indexer_v2_ordered import (
    quant_lightning_indexer_v2_ordered_metadata as ordered_metadata,
)
from vllm.config import get_current_vllm_config

from vllm_ascend.device.device_op import DeviceOperator

from .ordered_rows import encode_native, native_columns, tag_cutoff


def select(
    q,
    q_scale,
    q_shape,
    weights,
    caches,
    key_slot,
    scale_slot,
    attn,
    q_ends,
    k_lengths,
    c8,
    c4,
    use_native,
    *,
    topk=2048,
):
    if topk != 2048 or c4:
        raise ValueError("GLM ordered decode expects BF16 or FP8 Top-2048")
    n = getattr(attn, "echo_decode_rows", 0)
    mixed_or_prefill = n < attn.num_actual_tokens or n == 0
    ordered_fp8 = c8 and q_scale is not None
    if mixed_or_prefill and not ordered_fp8:
        indices = DeviceOperator.indexer_select_post_process(
            q,
            q_scale,
            q_shape,
            weights,
            caches,
            key_slot,
            scale_slot,
            attn,
            q_ends,
            k_lengths,
            c8,
            c4,
            use_native,
            topk=topk,
        )
        if n:
            return torch.cat((encode_native(indices[:n]), indices[n:]), dim=0)
        return indices
    if not c8 or q_scale is None:
        query = q.view(q_shape) if c8 else q
        return torch.ops.bf16_ordered_indexer.select_dual(
            query, caches[key_slot], weights, q_ends, k_lengths, attn.block_table[: k_lengths.numel()]
        )
    if q_shape is None:
        raise RuntimeError("QLI V2 requires both FP8 key and FP32 scale cache planes")
    query = q.view(q_shape)
    key = caches[key_slot]
    if query.dtype != torch.float8_e4m3fn or key.dtype != query.dtype:
        raise TypeError("QLI V2 requires E4M3 query and key")
    prepared = getattr(attn, "qli_inputs", None)
    layout = dict(layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1, max_seqlen_q=-1)
    if prepared is not None:
        lengths = dict(cu_seqlens_q=prepared.query_start_loc, seqused_k=prepared.seq_lens)
        state = prepared.metadata
    else:
        lengths = dict(cu_seqlens_q=torch.cat((q_ends.new_zeros(1), q_ends)), seqused_k=k_lengths)
        state = ordered_metadata(
            query.size(1),
            key.size(2),
            query.size(2),
            2048,
            1,
            batch_size=k_lengths.numel(),
            max_seqlen_k=get_current_vllm_config().model_config.max_model_len,
            **lengths,
            **layout,
        )
    indices, scores = compute(
        query,
        key,
        weights.float().contiguous(),
        q_scale.view(q_shape[:-1]),
        caches[scale_slot].squeeze(2),
        2048,
        1,
        return_value=1,
        metadata=state,
        block_table=attn.block_table[: k_lengths.numel()],
        **lengths,
        **layout,
    )
    encoded = tag_cutoff(indices, scores)
    if mixed_or_prefill:
        prefill = native_columns(encoded[n:])
        return torch.cat((encoded[:n], prefill), dim=0) if n else prefill
    return encoded
