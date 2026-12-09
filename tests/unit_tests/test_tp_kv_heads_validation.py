# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Unit tests for TP-degree / n_kv_heads divisibility validation in model configs.

Covers Issue #2574: models with GQA (n_kv_heads < n_heads) would crash deep in
the forward pass when tensor_parallel_degree > n_kv_heads. The fix adds an
early ValueError in update_from_config for llama3, qwen3, and gpt_oss.
"""

import unittest
from types import SimpleNamespace

try:
    from torchtitan.config import ParallelismConfig
    from torchtitan.models.common import (
        ComplexRoPE,
        compute_ffn_hidden_dim,
        Embedding,
        Linear,
        RMSNorm,
    )
    from torchtitan.models.llama3 import Llama3Model, Llama3TransformerBlock

    _IMPORTS_OK = True
except Exception:
    _IMPORTS_OK = False

_DIM = 256
_N_LAYERS = 2
_VOCAB_SIZE = 2048


def _make_trainer_config(tp: int, seq_len: int = 2048):
    """Minimal config stub with just the fields update_from_config reads."""
    training = SimpleNamespace(seq_len=seq_len)
    parallelism = ParallelismConfig(
        tensor_parallel_degree=tp,
    )
    return SimpleNamespace(training=training, parallelism=parallelism)


def _make_llama3_config(
    n_heads: int, n_kv_heads: int | None, fuse_qkv: bool = False
) -> "Llama3Model.Config":
    """Build a minimal Llama3Model.Config with the given head counts."""
    from torchtitan.models.common.attention import ScaledDotProductAttention
    from torchtitan.models.common.config_utils import make_ffn_config, make_gqa_config

    _LINEAR_INIT = {"weight": lambda t: t}
    _NORM_INIT = {"weight": lambda t: t}

    layers = []
    for layer_id in range(_N_LAYERS):
        layers.append(
            Llama3TransformerBlock.Config(
                attention_norm=RMSNorm.Config(
                    normalized_shape=_DIM, param_init=_NORM_INIT
                ),
                ffn_norm=RMSNorm.Config(normalized_shape=_DIM, param_init=_NORM_INIT),
                attention=make_gqa_config(
                    dim=_DIM,
                    n_heads=n_heads,
                    n_kv_heads=n_kv_heads,
                    fuse_qkv=fuse_qkv,
                    wqkv_param_init=_LINEAR_INIT,
                    wo_param_init=_LINEAR_INIT,
                    inner_attention=ScaledDotProductAttention.Config(),
                    rope=ComplexRoPE.Config(
                        dim=_DIM // n_heads,
                        max_seq_len=4096,
                        theta=500000,
                        scaling="llama",
                    ),
                ),
                feed_forward=make_ffn_config(
                    dim=_DIM,
                    hidden_dim=compute_ffn_hidden_dim(_DIM, multiple_of=256),
                    w1_param_init=_LINEAR_INIT,
                    w2w3_param_init=_LINEAR_INIT,
                ),
            )
        )

    return Llama3Model.Config(
        dim=_DIM,
        vocab_size=_VOCAB_SIZE,
        tok_embeddings=Embedding.Config(num_embeddings=_VOCAB_SIZE, embedding_dim=_DIM),
        norm=RMSNorm.Config(normalized_shape=_DIM),
        lm_head=Linear.Config(in_features=_DIM, out_features=_VOCAB_SIZE),
        layers=layers,
    )


@unittest.skipUnless(_IMPORTS_OK, "torchtitan model imports not available")
class TestTPKVHeadsValidation(unittest.TestCase):
    """Validate that update_from_config rejects configs where n_heads or
    n_kv_heads are not divisible by tensor_parallel_degree."""

    # ------------------------------------------------------------------
    # n_kv_heads not divisible by TP  ->  should raise
    # ------------------------------------------------------------------

    def test_llama3_kv_heads_not_divisible_raises(self):
        """n_kv_heads=3, tp=4 -> tp neither divides nor is divisible -> ValueError.

        3 is the case no regime handles: sharding needs tp to divide n_kv_heads and
        replication needs n_kv_heads to divide tp, so a rank would get a fraction of a
        head either way. (n_kv_heads=2 at tp=4 is NOT this case any more -- see
        test_llama3_fused_qkv_above_kv_heads_replicates.)
        """
        cfg = _make_llama3_config(n_heads=8, n_kv_heads=3)
        with self.assertRaises(ValueError):
            cfg.update_from_config(config=_make_trainer_config(tp=4))

    def test_llama3_separate_qkv_above_kv_heads_raises(self):
        """tp > n_kv_heads needs replication, which only the fused projection implements."""
        cfg = _make_llama3_config(n_heads=8, n_kv_heads=2, fuse_qkv=False)
        with self.assertRaisesRegex(ValueError, "kv_replication_factor"):
            cfg.update_from_config(config=_make_trainer_config(tp=4))

    # ------------------------------------------------------------------
    # tp > n_kv_heads with a fused projection  ->  KV heads replicate
    # ------------------------------------------------------------------

    def test_llama3_fused_qkv_above_kv_heads_replicates(self):
        """n_kv_heads=2, tp=4 -> each head shared by 2 ranks, factor recorded on the config."""
        cfg = _make_llama3_config(n_heads=8, n_kv_heads=2, fuse_qkv=True)
        cfg.update_from_config(config=_make_trainer_config(tp=4))
        for layer in cfg.layers:
            self.assertEqual(layer.attention.qkv_linear.kv_replication_factor, 2)

    def test_llama3_fused_qkv_at_kv_heads_does_not_replicate(self):
        """tp == n_kv_heads shards one whole head per rank; no replication.

        Pins that the factor is only set when it is needed: a stray factor of 1 would be
        harmless, but a stray factor above 1 would widen the projection for nothing.
        """
        cfg = _make_llama3_config(n_heads=8, n_kv_heads=4, fuse_qkv=True)
        cfg.update_from_config(config=_make_trainer_config(tp=4))
        for layer in cfg.layers:
            self.assertEqual(layer.attention.qkv_linear.kv_replication_factor, 1)

    # ------------------------------------------------------------------
    # n_heads not divisible by TP  →  should raise
    # ------------------------------------------------------------------

    def test_llama3_n_heads_not_divisible_raises(self):
        """n_heads=6, tp=4 → fractional Q heads per rank → ValueError."""
        cfg = _make_llama3_config(n_heads=6, n_kv_heads=6)
        with self.assertRaises(ValueError):
            cfg.update_from_config(config=_make_trainer_config(tp=4))

    # ------------------------------------------------------------------
    # Valid configs  →  should not raise
    # ------------------------------------------------------------------

    def test_llama3_valid_gqa_does_not_raise(self):
        """n_kv_heads=8, n_heads=16, tp=4 → both divisible → no error."""
        cfg = _make_llama3_config(n_heads=16, n_kv_heads=8)
        cfg.update_from_config(config=_make_trainer_config(tp=4))

    def test_llama3_mha_none_kv_heads_does_not_raise(self):
        """n_kv_heads=None (MHA, falls back to n_heads=16), tp=4 → no error."""
        cfg = _make_llama3_config(n_heads=16, n_kv_heads=None)
        cfg.update_from_config(config=_make_trainer_config(tp=4))

    def test_llama3_tp1_skips_check(self):
        """tp=1 → check skipped even with indivisible n_kv_heads."""
        cfg = _make_llama3_config(n_heads=8, n_kv_heads=3)
        cfg.update_from_config(config=_make_trainer_config(tp=1))


if __name__ == "__main__":
    unittest.main()
