# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""KV-head replication for grouped-query attention under tensor parallelism.

Grouped-query attention (GQA) gives a model more query heads than key/value
heads. Tensor parallelism (TP) shards the head axis, so the usual requirement is
``num_kv_heads % tp_degree == 0``: every rank owns a whole number of KV heads.

Qwen3.5-9B has 16 query heads and 4 KV heads, so that requirement caps TP at 4.
Raising TP to 8 needs each KV head to be *shared* by two ranks instead of split
across them -- splitting is silently wrong, because a head must be attended to
as a unit.

The transformation here duplicates each KV head ``replication_factor`` times
along the projection's output dim and reports ``num_kv_heads * factor`` as the
new head count. Ordinary colwise sharding then hands every rank exactly one
whole KV head, and the query-to-KV mapping is unchanged:

    original:  q head j  ->  kv head  j // (num_q_heads // num_kv_heads)
    expanded:  q head j  ->  kv head' j // (num_q_heads // num_kv_heads')
               and kv head' m is a copy of kv head m // factor

    at num_q_heads=16, num_kv_heads=4, tp=8 (factor 2):
      q head j -> kv head' j // 2 -> original kv head (j // 2) // 2 == j // 4

which is the original mapping, so attention output is unchanged. The cost is
``factor`` copies of the K and V projection weights.
"""

import torch


def kv_replication_factor(*, num_kv_heads: int, tp_degree: int) -> int:
    """Return how many TP ranks share each KV head.

    Returns 1 when TP shards KV heads in the ordinary way. Raises ValueError for
    a (num_kv_heads, tp_degree) pair that neither shards nor replicates evenly,
    because silently splitting a head produces wrong attention rather than an
    error.

    This checks KV heads only. ``num_q_heads % tp_degree == 0`` is a separate
    requirement that the caller must enforce: tp_degree 12 against 4 KV heads
    passes here (factor 3) and is still unusable for a 16-query-head model.
    """
    if num_kv_heads < 1:
        raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
    if tp_degree < 1:
        raise ValueError(f"tp_degree must be positive, got {tp_degree}")
    if tp_degree <= num_kv_heads:
        if num_kv_heads % tp_degree:
            raise ValueError(
                f"tp_degree ({tp_degree}) must divide num_kv_heads "
                f"({num_kv_heads}) when tp_degree <= num_kv_heads"
            )
        return 1
    if tp_degree % num_kv_heads:
        raise ValueError(
            f"num_kv_heads ({num_kv_heads}) must divide tp_degree "
            f"({tp_degree}) when tp_degree > num_kv_heads, so that a whole "
            f"number of ranks shares each KV head"
        )
    return tp_degree // num_kv_heads


def expand_kv_projection_weight(
    weight_OD: torch.Tensor,
    *,
    num_kv_heads: int,
    replication_factor: int,
) -> torch.Tensor:
    """Duplicate each KV head of a K or V projection weight.

    ``weight_OD`` is ``(num_kv_heads * head_dim, in_features)``, the layout of
    ``k_proj.weight`` and ``v_proj.weight``. Returns
    ``(num_kv_heads * replication_factor * head_dim, in_features)`` with each
    head repeated ``replication_factor`` times in place, so that head ``m`` of
    the result is a copy of head ``m // replication_factor`` of the input.

    A no-op (returns the input unchanged) when ``replication_factor == 1``.
    """
    if replication_factor < 1:
        raise ValueError(
            f"replication_factor must be positive, got {replication_factor}"
        )
    if replication_factor == 1:
        return weight_OD
    out_features = weight_OD.shape[0]
    if out_features % num_kv_heads:
        raise ValueError(
            f"K/V projection out_features ({out_features}) must be divisible "
            f"by num_kv_heads ({num_kv_heads})"
        )
    head_dim = out_features // num_kv_heads
    tail = weight_OD.shape[1:]
    # Group the output dim into heads, copy along a new replica axis, flatten back.
    # The replica axis sits immediately AFTER the head axis, so head m of the result
    # is a copy of head m // factor -- which is what colwise sharding then maps onto
    # rank m. Putting it before the head axis instead would tile (0,1,2,3,0,1,2,3)
    # and give rank m the wrong head; see
    # test_tile_instead_of_interleave_is_detectably_wrong.
    #
    # unsqueeze/expand/reshape rather than repeat_interleave: these are the ops the
    # fused path already runs on Replicate DTensors inside the load hook, so this
    # works on a DTensor as well as a plain tensor.
    grouped = weight_OD.reshape(num_kv_heads, 1, head_dim, *tail)
    expanded = grouped.expand(num_kv_heads, replication_factor, head_dim, *tail)
    return expanded.reshape(num_kv_heads * replication_factor * head_dim, *tail)


def contract_kv_projection_weight(
    weight_OD: torch.Tensor,
    *,
    num_kv_heads: int,
    replication_factor: int,
) -> torch.Tensor:
    """Inverse of :func:`expand_kv_projection_weight`, for the save path.

    ``num_kv_heads`` is the ORIGINAL (contracted) head count, so this is an exact left
    inverse of expansion with the same arguments. One copy of each head is kept and the
    duplicates are discarded, not summed, because they are copies rather than shards.

    Load-bearing for checkpoint compatibility: without this, a tp=8 run would write a
    checkpoint declaring ``num_kv_heads * factor`` KV heads that no tp=4 run could read.
    """
    if replication_factor < 1:
        raise ValueError(
            f"replication_factor must be positive, got {replication_factor}"
        )
    if replication_factor == 1:
        return weight_OD
    out_features = weight_OD.shape[0]
    expected_groups = num_kv_heads * replication_factor
    if out_features % expected_groups:
        raise ValueError(
            f"replicated K/V projection out_features ({out_features}) must be "
            f"divisible by num_kv_heads * replication_factor ({expected_groups})"
        )
    head_dim = out_features // expected_groups
    tail = weight_OD.shape[1:]
    grouped = weight_OD.reshape(num_kv_heads, replication_factor, head_dim, *tail)
    # Every replica of a head is identical by construction, so take the first.
    return grouped[:, 0].reshape(num_kv_heads * head_dim, *tail)


def fused_qkv_heads_per_kv(*, num_q_heads: int, num_kv_heads: int, tp_degree: int) -> int:
    """Return ``heads_per_kv`` for the expanded fused QKV layout.

    ``FusedQKVLinear`` groups its weight by KV head as ``(num_kv_heads, R, head_dim)`` with
    ``R = heads_per_kv + 2`` (the group's query heads, then K, then V). Expanding the KV heads by
    ``factor`` splits each group's query heads across ``factor`` new groups, so

        heads_per_kv' = (num_q_heads / num_kv_heads) / factor = num_q_heads / tp_degree

    which is an integer exactly when ``num_q_heads % tp_degree == 0`` -- the constraint the caller
    already has to enforce. At 16 query heads and tp=8 this is 2, and at tp=16 it is 1.
    """
    if num_q_heads % tp_degree:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by tp_degree ({tp_degree})"
        )
    if num_q_heads % num_kv_heads:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    return num_q_heads // tp_degree


def expand_fused_qkv_weight(
    weight_OD: torch.Tensor,
    *,
    num_kv_heads: int,
    heads_per_kv: int,
    head_dim: int,
    replication_factor: int,
) -> torch.Tensor:
    """Split each fused QKV group into ``replication_factor`` groups, copying K and V.

    Input is the stock fused layout, ``(num_kv_heads * (heads_per_kv + 2) * head_dim, ...)``.
    Each group holds ``[q_0 ... q_{hpk-1}, k, v]``. The result holds ``factor`` groups per original
    group: the query heads are *divided* between them, while K and V are *copied* into each, e.g.
    at factor 2 with 4 query heads per group::

        [q0 q1 q2 q3 k v]  ->  [q0 q1 k v] [q2 q3 k v]

    Query heads are never duplicated, so the weight grows by less than ``factor``: 6144 -> 8192
    features at tp=8 (1.33x), 6144 -> 12288 at tp=16 (2x).

    A no-op (returns the input unchanged) when ``replication_factor == 1``.
    """
    if replication_factor == 1:
        return weight_OD
    if replication_factor < 1:
        raise ValueError(
            f"replication_factor must be positive, got {replication_factor}"
        )
    if heads_per_kv % replication_factor:
        raise ValueError(
            f"heads_per_kv ({heads_per_kv}) must be divisible by replication_factor "
            f"({replication_factor}) so each new group gets a whole number of query heads"
        )
    r_dim = heads_per_kv + 2
    expected = num_kv_heads * r_dim * head_dim
    if weight_OD.shape[0] != expected:
        raise ValueError(
            f"fused QKV out_features ({weight_OD.shape[0]}) does not match "
            f"num_kv_heads * (heads_per_kv + 2) * head_dim ({expected})"
        )
    tail = weight_OD.shape[1:]
    grouped = weight_OD.reshape(num_kv_heads, r_dim, head_dim, *tail)
    q_heads, kv = grouped[:, :heads_per_kv], grouped[:, heads_per_kv:]
    new_heads_per_kv = heads_per_kv // replication_factor
    # Divide the query heads among the new groups, and copy K/V into each of them.
    q_split = q_heads.reshape(
        num_kv_heads, replication_factor, new_heads_per_kv, head_dim, *tail
    )
    kv_copied = kv.unsqueeze(1).expand(
        num_kv_heads, replication_factor, 2, head_dim, *tail
    )
    merged = torch.cat([q_split, kv_copied], dim=2)
    return merged.reshape(
        num_kv_heads * replication_factor * (new_heads_per_kv + 2) * head_dim, *tail
    )


def contract_fused_qkv_weight(
    weight_OD: torch.Tensor,
    *,
    num_kv_heads: int,
    heads_per_kv: int,
    head_dim: int,
    replication_factor: int,
) -> torch.Tensor:
    """Inverse of :func:`expand_fused_qkv_weight`, for the save path.

    ``num_kv_heads`` and ``heads_per_kv`` describe the ORIGINAL (contracted) layout, so this is an
    exact left inverse of expansion with the same arguments. Query heads are rejoined and one copy
    of K/V is kept per original group -- the duplicates are discarded, not summed, because they are
    copies rather than shards.

    Load-bearing for checkpoint compatibility: without this, a tp=8 run would write a checkpoint
    declaring 8 KV heads that no tp=4 run could read.
    """
    if replication_factor == 1:
        return weight_OD
    new_heads_per_kv = heads_per_kv // replication_factor
    r_dim = new_heads_per_kv + 2
    expected = num_kv_heads * replication_factor * r_dim * head_dim
    if weight_OD.shape[0] != expected:
        raise ValueError(
            f"expanded fused QKV out_features ({weight_OD.shape[0]}) does not match "
            f"the expanded layout ({expected})"
        )
    tail = weight_OD.shape[1:]
    grouped = weight_OD.reshape(
        num_kv_heads, replication_factor, r_dim, head_dim, *tail
    )
    q_heads = grouped[:, :, :new_heads_per_kv].reshape(
        num_kv_heads, heads_per_kv, head_dim, *tail
    )
    # Every replica carries the same K/V by construction, so take the first.
    kv = grouped[:, 0, new_heads_per_kv:]
    rejoined = torch.cat([q_heads, kv], dim=1)
    return rejoined.reshape(num_kv_heads * (heads_per_kv + 2) * head_dim, *tail)


def kv_head_for_rank(*, tp_rank: int, replication_factor: int) -> int:
    """Return which original KV head the given TP rank owns after expansion.

    With one expanded head per rank, rank ``r`` owns expanded head ``r``, which
    is a copy of original head ``r // replication_factor``.
    """
    if tp_rank < 0:
        raise ValueError(f"tp_rank must be non-negative, got {tp_rank}")
    if replication_factor < 1:
        raise ValueError(
            f"replication_factor must be positive, got {replication_factor}"
        )
    return tp_rank // replication_factor
