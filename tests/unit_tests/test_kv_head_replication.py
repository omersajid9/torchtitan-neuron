# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Accuracy tests for KV-head replication under tensor parallelism.

The load-bearing claim is that replicating KV heads changes nothing about the
attention output -- it only changes how the heads are laid out across ranks. The
tests below check that claim directly, by computing attention both ways and
comparing, rather than by checking shapes.

Tensor name suffixes in this file:
    B batch, L query length, N query heads, M key/value heads, H head dim,
    O projection output features, D projection input features.
"""

import pytest
import torch
import torch.nn.functional as F

from torchtitan.distributed.kv_head_replication import (
    contract_fused_qkv_weight,
    contract_kv_projection_weight,
    expand_fused_qkv_weight,
    expand_kv_projection_weight,
    fused_qkv_heads_per_kv,
    kv_head_for_rank,
    kv_replication_factor,
)

# Qwen3.5-9B's full-attention shape, which is what motivated this code.
QWEN35_NUM_Q_HEADS = 16
QWEN35_NUM_KV_HEADS = 4
QWEN35_HEAD_DIM = 256


def _gqa_attention(q_BLNH: torch.Tensor, k_BLMH: torch.Tensor, v_BLMH: torch.Tensor):
    """Reference grouped-query attention, with the KV heads expanded by hand.

    Returns ``(B, L, N, H)``. Kept deliberately simple: broadcast each KV head
    across the query heads that share it, then run equal-head attention.
    """
    num_q_heads = q_BLNH.shape[2]
    num_kv_heads = k_BLMH.shape[2]
    group = num_q_heads // num_kv_heads
    k_BLNH = k_BLMH.repeat_interleave(group, dim=2)
    v_BLNH = v_BLMH.repeat_interleave(group, dim=2)
    # scaled_dot_product_attention wants (B, heads, L, H).
    out_BNLH = F.scaled_dot_product_attention(
        q_BLNH.transpose(1, 2), k_BLNH.transpose(1, 2), v_BLNH.transpose(1, 2)
    )
    return out_BNLH.transpose(1, 2)


def _attention_sharded_over_ranks(
    q_BLNH: torch.Tensor,
    k_BLMH: torch.Tensor,
    v_BLMH: torch.Tensor,
    *,
    tp_degree: int,
):
    """Run attention the way TP runs it, and concatenate the per-rank outputs.

    Each rank gets its slice of the query heads and the one expanded KV head
    that colwise sharding would hand it. This is the arrangement under test.
    """
    num_q_heads = q_BLNH.shape[2]
    num_kv_heads = k_BLMH.shape[2]
    factor = kv_replication_factor(num_kv_heads=num_kv_heads, tp_degree=tp_degree)
    q_heads_per_rank = num_q_heads // tp_degree

    outputs = []
    for tp_rank in range(tp_degree):
        q_start = tp_rank * q_heads_per_rank
        local_q_BLNH = q_BLNH[:, :, q_start : q_start + q_heads_per_rank, :]
        if factor == 1:
            kv_per_rank = num_kv_heads // tp_degree
            kv_start = tp_rank * kv_per_rank
            kv_stop = kv_start + kv_per_rank
        else:
            # One whole expanded head per rank; it is a copy of this original head.
            source = kv_head_for_rank(tp_rank=tp_rank, replication_factor=factor)
            kv_start, kv_stop = source, source + 1
        local_k_BLMH = k_BLMH[:, :, kv_start:kv_stop, :]
        local_v_BLMH = v_BLMH[:, :, kv_start:kv_stop, :]
        outputs.append(_gqa_attention(local_q_BLNH, local_k_BLMH, local_v_BLMH))
    # Concatenating on the head axis is what RowwiseParallel's input gather does.
    return torch.cat(outputs, dim=2)


# ---------------------------------------------------------------------------
# The replication factor contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_kv_heads, tp_degree, expected",
    [
        (4, 1, 1),  # no TP
        (4, 2, 1),  # ordinary sharding, 2 heads per rank
        (4, 4, 1),  # ordinary sharding, 1 head per rank
        (4, 8, 2),  # replication: two ranks share each head
        (4, 12, 3),  # replication: three ranks share each head
        (4, 16, 4),  # replication: four ranks share each head
        (8, 16, 2),
    ],
)
def test_replication_factor(num_kv_heads, tp_degree, expected):
    assert (
        kv_replication_factor(num_kv_heads=num_kv_heads, tp_degree=tp_degree)
        == expected
    )


@pytest.mark.parametrize("tp_degree", [3, 6, 10])
def test_replication_factor_rejects_uneven_degrees(tp_degree):
    """A degree that neither shards nor replicates evenly must raise, not round.

    This is the case that would otherwise split a KV head across two ranks and
    produce wrong attention with no error. Note 12 is NOT in this list: 12 is a
    valid KV degree (factor 3) and is rejected instead by the query-head
    constraint, which is the caller's to enforce -- see
    test_query_head_divisibility_is_a_separate_constraint.
    """
    with pytest.raises(ValueError, match="num_kv_heads"):
        kv_replication_factor(num_kv_heads=QWEN35_NUM_KV_HEADS, tp_degree=tp_degree)


@pytest.mark.parametrize("tp_degree", [8, 16])
def test_query_head_divisibility_is_a_separate_constraint(tp_degree):
    """kv_replication_factor owns KV heads only; the caller owns query heads.

    Qwen3.5-9B has 16 query heads, so 8 and 16 both divide and are usable, while
    12 would pass the KV check and fail here. Pinning the split of
    responsibility so a future caller does not assume one check covers both.
    """
    assert QWEN35_NUM_Q_HEADS % tp_degree == 0
    assert kv_replication_factor(
        num_kv_heads=QWEN35_NUM_KV_HEADS, tp_degree=tp_degree
    ) == tp_degree // QWEN35_NUM_KV_HEADS
    # The pair the KV check alone would wrongly admit.
    assert QWEN35_NUM_Q_HEADS % 12 != 0
    assert kv_replication_factor(num_kv_heads=QWEN35_NUM_KV_HEADS, tp_degree=12) == 3


# ---------------------------------------------------------------------------
# The weight transformation
# ---------------------------------------------------------------------------


def test_expand_weight_is_exact_head_duplication():
    """Expanded head m must be bit-identical to original head m // factor."""
    torch.manual_seed(0)
    num_kv_heads, head_dim, in_features = 4, 8, 6
    weight_OD = torch.randn(num_kv_heads * head_dim, in_features)

    expanded_OD = expand_kv_projection_weight(
        weight_OD, num_kv_heads=num_kv_heads, replication_factor=2
    )

    assert expanded_OD.shape == (num_kv_heads * 2 * head_dim, in_features)
    for expanded_head in range(num_kv_heads * 2):
        source_head = kv_head_for_rank(
            tp_rank=expanded_head, replication_factor=2
        )
        got = expanded_OD[expanded_head * head_dim : (expanded_head + 1) * head_dim]
        want = weight_OD[source_head * head_dim : (source_head + 1) * head_dim]
        assert torch.equal(got, want), f"expanded head {expanded_head} is not a copy"


def test_expand_weight_is_a_noop_at_factor_one():
    weight_OD = torch.randn(32, 6)
    out_OD = expand_kv_projection_weight(
        weight_OD, num_kv_heads=4, replication_factor=1
    )
    assert out_OD is weight_OD


@pytest.mark.parametrize("factor", [1, 2, 4])
@pytest.mark.parametrize("ndim", [1, 2])
def test_contract_is_an_exact_left_inverse_of_expand(factor, ndim):
    """save(load(w)) == w, exactly, for a separate K or V projection.

    Both ranks are covered because the hooks run over weights (2-D) and biases (1-D).
    Load-bearing for checkpoint compatibility: a wrong inverse would write a checkpoint
    declaring more KV heads than the model really has, which no tp=4 run could read --
    silently, while training looked healthy.
    """
    torch.manual_seed(0)
    num_kv_heads, head_dim = 4, 8
    shape = (num_kv_heads * head_dim,) + ((6,) if ndim == 2 else ())
    weight_OD = torch.randn(shape)

    kwargs = dict(num_kv_heads=num_kv_heads, replication_factor=factor)
    expanded = expand_kv_projection_weight(weight_OD, **kwargs)
    assert expanded.shape[0] == weight_OD.shape[0] * factor
    round_tripped = contract_kv_projection_weight(expanded, **kwargs)

    assert round_tripped.shape == weight_OD.shape
    torch.testing.assert_close(round_tripped, weight_OD, rtol=0, atol=0)


def test_contract_rejects_an_unexpanded_weight():
    """A mismatched row count means the factor is wrong; that must not reshape silently."""
    with pytest.raises(ValueError, match="out_features"):
        contract_kv_projection_weight(
            torch.randn(33, 6), num_kv_heads=4, replication_factor=2
        )


def test_expand_weight_rejects_indivisible_output_features():
    with pytest.raises(ValueError, match="out_features"):
        expand_kv_projection_weight(
            torch.randn(33, 6), num_kv_heads=4, replication_factor=2
        )


# ---------------------------------------------------------------------------
# The accuracy claim: attention output is unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_degree", [1, 2, 4, 8, 16])
def test_attention_output_matches_unsharded_reference(tp_degree):
    """Sharded-with-replication attention must equal single-rank attention.

    Covers tp <= num_kv_heads (ordinary sharding, factor 1) and
    tp > num_kv_heads (replication, factor 2 and 4) in one comparison, at the
    real Qwen3.5-9B head counts.
    """
    torch.manual_seed(0)
    batch, length, head_dim = 1, 16, QWEN35_HEAD_DIM
    q_BLNH = torch.randn(batch, length, QWEN35_NUM_Q_HEADS, head_dim)
    k_BLMH = torch.randn(batch, length, QWEN35_NUM_KV_HEADS, head_dim)
    v_BLMH = torch.randn(batch, length, QWEN35_NUM_KV_HEADS, head_dim)

    reference_BLNH = _gqa_attention(q_BLNH, k_BLMH, v_BLMH)

    factor = kv_replication_factor(
        num_kv_heads=QWEN35_NUM_KV_HEADS, tp_degree=tp_degree
    )
    if factor > 1:
        # Expand the KV activations the same way the weights are expanded, which
        # is what the expanded projection would produce.
        k_BLMH = k_BLMH.repeat_interleave(factor, dim=2)
        v_BLMH = v_BLMH.repeat_interleave(factor, dim=2)

    sharded_BLNH = _attention_sharded_over_ranks(
        q_BLNH, k_BLMH, v_BLMH, tp_degree=tp_degree
    )

    assert sharded_BLNH.shape == reference_BLNH.shape
    torch.testing.assert_close(sharded_BLNH, reference_BLNH, rtol=0, atol=0)


def test_expanded_weight_reproduces_reference_attention_end_to_end():
    """Drive the comparison through real projection weights, not hand-built heads.

    This is the test that would catch a wrong repeat axis: an interleave/tile
    mix-up leaves shapes correct and output wrong.
    """
    torch.manual_seed(0)
    batch, length, tp_degree = 1, 8, 8
    hidden = 64
    head_dim = 16
    x_BLD = torch.randn(batch, length, hidden)
    wq_OD = torch.randn(QWEN35_NUM_Q_HEADS * head_dim, hidden)
    wk_OD = torch.randn(QWEN35_NUM_KV_HEADS * head_dim, hidden)
    wv_OD = torch.randn(QWEN35_NUM_KV_HEADS * head_dim, hidden)

    def project(x, w, num_heads):
        return F.linear(x, w).reshape(batch, length, num_heads, head_dim)

    reference_BLNH = _gqa_attention(
        project(x_BLD, wq_OD, QWEN35_NUM_Q_HEADS),
        project(x_BLD, wk_OD, QWEN35_NUM_KV_HEADS),
        project(x_BLD, wv_OD, QWEN35_NUM_KV_HEADS),
    )

    factor = kv_replication_factor(
        num_kv_heads=QWEN35_NUM_KV_HEADS, tp_degree=tp_degree
    )
    expanded_heads = QWEN35_NUM_KV_HEADS * factor
    wk_expanded_OD = expand_kv_projection_weight(
        wk_OD, num_kv_heads=QWEN35_NUM_KV_HEADS, replication_factor=factor
    )
    wv_expanded_OD = expand_kv_projection_weight(
        wv_OD, num_kv_heads=QWEN35_NUM_KV_HEADS, replication_factor=factor
    )

    sharded_BLNH = _attention_sharded_over_ranks(
        project(x_BLD, wq_OD, QWEN35_NUM_Q_HEADS),
        project(x_BLD, wk_expanded_OD, expanded_heads),
        project(x_BLD, wv_expanded_OD, expanded_heads),
        tp_degree=tp_degree,
    )

    torch.testing.assert_close(sharded_BLNH, reference_BLNH, rtol=0, atol=0)


def test_tile_instead_of_interleave_is_detectably_wrong():
    """Guard the guard: the wrong repeat must fail the accuracy comparison.

    If this test ever passes, the accuracy test above has stopped being able to
    tell a correct expansion from an incorrect one.
    """
    torch.manual_seed(0)
    batch, length, head_dim, tp_degree = 1, 8, 16, 8
    q_BLNH = torch.randn(batch, length, QWEN35_NUM_Q_HEADS, head_dim)
    k_BLMH = torch.randn(batch, length, QWEN35_NUM_KV_HEADS, head_dim)
    v_BLMH = torch.randn(batch, length, QWEN35_NUM_KV_HEADS, head_dim)

    reference_BLNH = _gqa_attention(q_BLNH, k_BLMH, v_BLMH)
    # repeat (tile) gives head order 0,1,2,3,0,1,2,3 instead of 0,0,1,1,2,2,3,3.
    wrong_k = k_BLMH.repeat(1, 1, 2, 1)
    wrong_v = v_BLMH.repeat(1, 1, 2, 1)
    wrong_BLNH = _attention_sharded_over_ranks(
        q_BLNH, wrong_k, wrong_v, tp_degree=tp_degree
    )

    assert not torch.allclose(wrong_BLNH, reference_BLNH)


# ---------------------------------------------------------------------------
# The fused QKV layout, which is the one the recipe actually uses
# ---------------------------------------------------------------------------


def _fused_reference_groups(num_kv_heads, heads_per_kv, head_dim, in_features):
    """Build a fused QKV weight whose every head is individually identifiable."""
    torch.manual_seed(0)
    r_dim = heads_per_kv + 2
    return torch.randn(num_kv_heads * r_dim * head_dim, in_features)


@pytest.mark.parametrize("tp_degree, factor", [(8, 2), (16, 4)])
def test_expand_fused_divides_queries_and_copies_kv(tp_degree, factor):
    """Query heads are divided between new groups; K and V are copied into each."""
    num_kv_heads, heads_per_kv, head_dim, in_features = 4, 4, 8, 6
    weight_OD = _fused_reference_groups(num_kv_heads, heads_per_kv, head_dim, in_features)

    expanded_OD = expand_fused_qkv_weight(
        weight_OD,
        num_kv_heads=num_kv_heads,
        heads_per_kv=heads_per_kv,
        head_dim=head_dim,
        replication_factor=factor,
    )

    new_hpk = fused_qkv_heads_per_kv(
        num_q_heads=QWEN35_NUM_Q_HEADS, num_kv_heads=num_kv_heads, tp_degree=tp_degree
    )
    assert new_hpk == heads_per_kv // factor
    assert expanded_OD.shape[0] == num_kv_heads * factor * (new_hpk + 2) * head_dim

    src = weight_OD.reshape(num_kv_heads, heads_per_kv + 2, head_dim, in_features)
    dst = expanded_OD.reshape(num_kv_heads, factor, new_hpk + 2, head_dim, in_features)
    for group in range(num_kv_heads):
        for replica in range(factor):
            # K and V must be copies of this group's originals.
            assert torch.equal(dst[group, replica, new_hpk], src[group, heads_per_kv])
            assert torch.equal(dst[group, replica, new_hpk + 1], src[group, heads_per_kv + 1])
            # Query heads must be this replica's distinct slice, never duplicated.
            for local_q in range(new_hpk):
                assert torch.equal(
                    dst[group, replica, local_q], src[group, replica * new_hpk + local_q]
                )


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_fused_expand_contract_round_trips(factor):
    """save(load(w)) == w, exactly.

    Load-bearing for checkpoint compatibility: a wrong inverse would write a checkpoint declaring
    more KV heads than the model really has, which no tp=4 run could read -- and it would do so
    silently, while training looked healthy.
    """
    num_kv_heads, heads_per_kv, head_dim, in_features = 4, 4, 8, 6
    weight_OD = _fused_reference_groups(num_kv_heads, heads_per_kv, head_dim, in_features)

    kwargs = dict(
        num_kv_heads=num_kv_heads,
        heads_per_kv=heads_per_kv,
        head_dim=head_dim,
        replication_factor=factor,
    )
    round_tripped = contract_fused_qkv_weight(
        expand_fused_qkv_weight(weight_OD, **kwargs), **kwargs
    )
    assert round_tripped.shape == weight_OD.shape
    torch.testing.assert_close(round_tripped, weight_OD, rtol=0, atol=0)


def test_fused_expand_rejects_indivisible_query_groups():
    """factor must divide heads_per_kv, or a new group would get a fractional query head."""
    weight_OD = _fused_reference_groups(4, 3, 8, 6)
    with pytest.raises(ValueError, match="heads_per_kv"):
        expand_fused_qkv_weight(
            weight_OD, num_kv_heads=4, heads_per_kv=3, head_dim=8, replication_factor=2
        )


def test_fused_expand_rejects_mismatched_out_features():
    with pytest.raises(ValueError, match="out_features"):
        expand_fused_qkv_weight(
            torch.randn(100, 6),
            num_kv_heads=4,
            heads_per_kv=4,
            head_dim=8,
            replication_factor=2,
        )


def test_fused_growth_is_sublinear_at_recipe_shape():
    """Only K/V duplicate, so the weight grows by less than the replication factor."""
    num_kv_heads, heads_per_kv, head_dim = 4, 4, QWEN35_HEAD_DIM
    weight_OD = _fused_reference_groups(num_kv_heads, heads_per_kv, head_dim, 4096)
    assert weight_OD.shape[0] == 6144

    sizes = {}
    for tp_degree, factor in ((8, 2), (16, 4)):
        sizes[tp_degree] = expand_fused_qkv_weight(
            weight_OD,
            num_kv_heads=num_kv_heads,
            heads_per_kv=heads_per_kv,
            head_dim=head_dim,
            replication_factor=factor,
        ).shape[0]
    assert sizes == {8: 8192, 16: 12288}
    # 1.33x at tp=8, not 2x, because the 16 query heads redistribute rather than copy.
    assert sizes[8] / 6144 < 2
