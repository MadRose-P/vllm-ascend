# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Position-ordered Echo indices carry one bit for SFA's native cutoff-tie order."""

import torch
from vllm.triton_utils import tl, triton

CUTOFF_BIT = 1 << 30


@triton.jit
def _tag_cutoff(indices, scores, result, K: tl.constexpr, BIT: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, K)
    index = tl.load(indices + row * K + col)
    score = tl.load(scores + row * K + col)
    full = tl.load(indices + row * K + K - 1) >= 0
    tags = full & (score == tl.min(score, 0))
    tl.store(result + row * K + col, tl.where(tags, index | BIT, index))


def tag_cutoff(indices, scores):
    # Short rows are returned in identity order. Their unused score slots
    # are unspecified, so suppress all tags if the final index is padding.
    result = torch.empty_like(indices)
    width = indices.size(-1)
    _tag_cutoff[(indices.numel() // width,)](indices, scores, result, width, CUTOFF_BIT)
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


def native_columns(encoded):
    """Stable partition of position-ordered QLI into the native two score groups."""
    columns = torch.arange(encoded.size(-1), dtype=torch.int32, device=encoded.device)
    # A short row has no cutoff tags and keeps its trailing -1 padding.
    keys = columns + (encoded >= CUTOFF_BIT).int() * encoded.size(-1)
    indices = torch.where(encoded >= 0, encoded.bitwise_and(CUTOFF_BIT - 1), -1)
    return indices.gather(-1, keys.float().argsort(dim=-1))
