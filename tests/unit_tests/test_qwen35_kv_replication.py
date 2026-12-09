# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""KV-head replication for Qwen3.5's gated full attention.

``Qwen35Attention`` keeps separate ``wk``/``wv`` projections rather than the fused
``wqkv`` that ``FusedQKVLinear`` replicates (its ``wq`` is 2x wide, producing the
output gate alongside the query), so it takes the separate-projection path:
``replicated_kv_projection_config`` plus the checkpoint hooks.

The load-bearing claims these tests pin:
  1. replication changes the module's head counts and nothing else observable --
     attention output on the same checkpoint is bit-identical;
  2. the on-disk checkpoint keeps the unreplicated KV-head count, so a tp=8 run
     reads and writes exactly what a tp=4 run does.
"""

import pytest
import torch

from torchtitan.models.qwen3_5 import _qwen35_attention_config
from torchtitan.models.qwen3_5.rope import MRoPE

_DIM = 64
_N_HEADS = 4
_N_KV_HEADS = 2
_HEAD_DIM = 16
_ROTARY_DIM = 16
_MAX_SEQ_LEN = 32
_FACTOR = 2


def _attention_config(*, kv_replication_factor: int = 1):
    config = _qwen35_attention_config(
        dim=_DIM,
        n_heads=_N_HEADS,
        n_kv_heads=_N_KV_HEADS,
        head_dim=_HEAD_DIM,
        rotary_dim=_ROTARY_DIM,
        rope=MRoPE.Config(
            dim=_ROTARY_DIM, max_seq_len=_MAX_SEQ_LEN, theta=1000000.0
        ),
        attn_backend="sdpa",
        layer_id=0,
    )
    config.kv_replication_factor = kv_replication_factor
    return config


def _build(*, kv_replication_factor: int = 1):
    module = _attention_config(kv_replication_factor=kv_replication_factor).build()
    # Seeded AFTER build, not before. ``Linear`` subclasses ``nn.Linear``, whose
    # ``__init__`` runs ``reset_parameters`` and so consumes RNG in proportion to the
    # weight's size; those draws are then thrown away by ``init_states``. A wider
    # replicated wk/wv therefore shifts the global stream before any real draw happens.
    # Seeding here isolates the draws that survive, which is what the init comparison
    # below is about.
    torch.manual_seed(0)
    module.init_states()
    return module


def _reference_state_dict(module):
    """Random weights in the UNREPLICATED (checkpoint) layout."""
    generator = torch.Generator().manual_seed(1234)
    state_dict = {}
    for name, tensor in module.state_dict().items():
        state_dict[name] = torch.randn(
            tensor.shape, generator=generator, dtype=tensor.dtype
        )
    return state_dict


def test_module_reports_replicated_head_count_and_grows_only_kv():
    stock = _build()
    replicated = _build(kv_replication_factor=_FACTOR)

    assert stock.n_kv_heads == _N_KV_HEADS
    assert replicated.n_kv_heads == _N_KV_HEADS * _FACTOR
    assert replicated.checkpoint_n_kv_heads == _N_KV_HEADS
    # Query heads redistribute across the larger TP group; they must not duplicate.
    assert replicated.wq.weight.shape == stock.wq.weight.shape
    assert replicated.wo.weight.shape == stock.wo.weight.shape
    for name in ("wk", "wv"):
        stock_rows = getattr(stock, name).weight.shape[0]
        assert getattr(replicated, name).weight.shape[0] == stock_rows * _FACTOR


def test_replicated_attention_output_matches_unreplicated():
    """The whole point: same checkpoint in, bit-identical attention out."""
    stock = _build()
    replicated = _build(kv_replication_factor=_FACTOR)
    reference = _reference_state_dict(stock)
    stock.load_state_dict(reference)
    replicated.load_state_dict(reference)

    torch.manual_seed(7)
    x_BLD = torch.randn(2, _MAX_SEQ_LEN, _DIM)
    positions = torch.arange(_MAX_SEQ_LEN).expand(2, _MAX_SEQ_LEN)

    with torch.no_grad():
        want = stock(x_BLD, None, positions)
        got = replicated(x_BLD, None, positions)

    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_each_replica_holds_the_same_kv_head():
    """Replicas that diverged would make attention wrong rather than different."""
    replicated = _build(kv_replication_factor=_FACTOR)
    replicated.load_state_dict(_reference_state_dict(_build()))

    for name in ("wk", "wv"):
        weight = getattr(replicated, name).weight
        heads = weight.reshape(_N_KV_HEADS, _FACTOR, _HEAD_DIM, _DIM)
        for head in range(_N_KV_HEADS):
            for replica in range(1, _FACTOR):
                assert torch.equal(heads[head, 0], heads[head, replica])


def test_checkpoint_round_trip_is_byte_identical_to_unreplicated():
    """A tp=8 run must write a checkpoint a tp=4 run can read, unchanged."""
    stock = _build()
    replicated = _build(kv_replication_factor=_FACTOR)
    reference = _reference_state_dict(stock)
    replicated.load_state_dict(reference)

    saved = replicated.state_dict()
    assert sorted(saved) == sorted(reference)
    for name, tensor in reference.items():
        assert saved[name].shape == tensor.shape, name
        torch.testing.assert_close(saved[name], tensor, rtol=0, atol=0, msg=name)

    # And the unreplicated module still accepts what the replicated one wrote.
    stock.load_state_dict(saved)


def test_param_init_matches_the_unreplicated_module():
    """Init draws at the stock shape and replicates, so weights do not drift.

    Compared through ``state_dict``, which is the contracted layout, so this also
    checks the replicated K/V heads collapse back to exactly what the unreplicated
    module drew -- not merely to something of the right shape.
    """
    stock = _build()
    replicated = _build(kv_replication_factor=_FACTOR)

    for name, tensor in stock.state_dict().items():
        torch.testing.assert_close(
            replicated.state_dict()[name], tensor, rtol=0, atol=0, msg=name
        )


def test_init_leaves_every_replica_of_a_head_identical():
    """Replicas that diverged at init would make attention wrong, not just different."""
    replicated = _build(kv_replication_factor=_FACTOR)

    for name in ("wk", "wv"):
        heads = getattr(replicated, name).weight.reshape(
            _N_KV_HEADS, _FACTOR, _HEAD_DIM, _DIM
        )
        for replica in range(1, _FACTOR):
            assert torch.equal(heads[:, 0], heads[:, replica])


def test_factor_must_be_positive():
    with pytest.raises(ValueError, match="kv_replication_factor"):
        _attention_config(kv_replication_factor=0).build()
