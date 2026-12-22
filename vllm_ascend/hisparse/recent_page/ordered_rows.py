# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Position-ordered Echo indices carry one bit for SFA's native cutoff-tie order."""

import torch
from vllm.triton_utils import tl, triton

CUTOFF_BIT = 1 << 30


@triton.jit
def _order_rows(indices, scores, result, decode_rows, K: tl.constexpr, BIT: tl.constexpr, MIXED: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    index = tl.load(indices + row * K + col)
    score = tl.load(scores + row * K + col)
    # Short rows have unspecified padding scores and are already in native order.
    full = tl.load(indices + row * K + K - 1) >= 0
    tied = full & (score == tl.min(score, 0))
    if MIXED:
        if row >= decode_rows:
            # Stable partition: higher scores first, then ties, each in token order.
            rank = tl.cumsum(tied.to(tl.int32), 0)
            dest = tl.where(tied, K - tl.sum(tied.to(tl.int32), 0) + rank - 1, col - rank)
            tl.store(result + row * K + dest, index)
            return
    tl.store(result + row * K + col, tl.where(tied, index | BIT, index))


def order_rows(indices, scores, decode_rows):
    """Tag decode rows for Echo and restore native prefill/draft order in one pass."""
    result = torch.empty_like(indices)
    width = indices.size(-1)
    rows = indices.numel() // width
    _order_rows[(rows,)](indices, scores, result, decode_rows, width, CUTOFF_BIT, decode_rows < rows)
    return result


def encode_native(indices):
    """Encode the decode portion of a mixed batch using the native indexer."""
    # Native emits two ascending runs. A boundary that is already ascending
    # needs no marker since restoring the identity yields the same SFA order.
    drop = (indices[..., 1:] < indices[..., :-1]) & (indices[..., 1:] >= 0)
    tail = torch.cat((torch.zeros_like(indices[..., :1]), drop.int().cumsum(-1, dtype=torch.int32)), -1)
    tagged = torch.where((tail != 0) & (indices >= 0), indices.bitwise_or(CUTOFF_BIT), indices)
    _, order = indices.masked_fill(indices < 0, CUTOFF_BIT).sort(-1)
    return tagged.gather(-1, order)
