# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint interop tests for FusedQKVLinear.

FusedQKVLinear stores a single fused ``wqkv`` parameter but checkpoints in the
stock ``QKVLinear`` layout (``wq.weight`` / ``wk.weight`` / ``wv.weight``) via
state_dict hooks, so its checkpoints round-trip with the non-fused module.

All tests run on CPU.
"""

import unittest

import torch
from torchtitan.models.common.attention import FusedQKVLinear, QKVLinear
from torchtitan.models.common.nn_modules import Linear

_DIM = 16
_N_HEADS = 4
_N_KV_HEADS = 2
_HEAD_DIM = 8
_HPK = _N_HEADS // _N_KV_HEADS  # heads_per_kv = 2
_R_DIM = _HPK + 2  # 4
_WQKV_OUT = (_N_HEADS + 2 * _N_KV_HEADS) * _HEAD_DIM  # 64
_WQ_OUT = _N_HEADS * _HEAD_DIM  # 32
_WK_OUT = _N_KV_HEADS * _HEAD_DIM  # 16


def _build_fused(with_bias: bool = False) -> FusedQKVLinear:
    fused = FusedQKVLinear.Config(
        head_dim=_HEAD_DIM,
        n_heads=_N_HEADS,
        n_kv_heads=_N_KV_HEADS,
        wqkv=Linear.Config(in_features=_DIM, out_features=_WQKV_OUT, bias=with_bias),
    ).build()
    with torch.no_grad():
        fused.wqkv.weight.copy_(torch.randn(_WQKV_OUT, _DIM))
        if with_bias:
            fused.wqkv.bias.copy_(torch.randn(_WQKV_OUT))
    return fused


def _build_stock(with_bias: bool = False) -> QKVLinear:
    stock = QKVLinear.Config(
        head_dim=_HEAD_DIM,
        wq=Linear.Config(in_features=_DIM, out_features=_WQ_OUT, bias=with_bias),
        wkv=Linear.Config(in_features=_DIM, out_features=_WK_OUT, bias=with_bias),
    ).build()
    with torch.no_grad():
        for p in stock.parameters():
            p.copy_(torch.randn_like(p))
    return stock


class TestFusedQKVCheckpointInterop(unittest.TestCase):
    def test_fused_checkpoint_loads_into_stock(self):
        """Fused state_dict loads into stock QKVLinear with correct weights."""
        fused = _build_fused(with_bias=True)
        stock = _build_stock(with_bias=True)
        stock.load_state_dict(fused.state_dict())

        n_kv = _WQKV_OUT // (_R_DIM * _HEAD_DIM)
        wqkv = fused.wqkv.weight.reshape(n_kv, _R_DIM, _HEAD_DIM, _DIM)
        self.assertTrue(torch.equal(stock.wq.weight, wqkv[:, :_HPK].reshape(-1, _DIM)))
        self.assertTrue(torch.equal(stock.wk.weight, wqkv[:, _HPK].reshape(-1, _DIM)))
        self.assertTrue(
            torch.equal(stock.wv.weight, wqkv[:, _HPK + 1].reshape(-1, _DIM))
        )

        b_3d = fused.wqkv.bias.reshape(n_kv, _R_DIM, _HEAD_DIM)
        self.assertTrue(torch.equal(stock.wq.bias, b_3d[:, :_HPK].reshape(-1)))
        self.assertTrue(torch.equal(stock.wk.bias, b_3d[:, _HPK].reshape(-1)))
        self.assertTrue(torch.equal(stock.wv.bias, b_3d[:, _HPK + 1].reshape(-1)))

    def test_stock_checkpoint_loads_into_fused(self):
        """A stock checkpoint loads into FusedQKVLinear."""
        stock = _build_stock(with_bias=True)
        fused = _build_fused(with_bias=True)
        fused.load_state_dict(stock.state_dict())

        n_kv = _WQKV_OUT // (_R_DIM * _HEAD_DIM)
        wqkv = fused.wqkv.weight.reshape(n_kv, _R_DIM, _HEAD_DIM, _DIM)
        self.assertTrue(torch.equal(wqkv[:, :_HPK].reshape(-1, _DIM), stock.wq.weight))
        self.assertTrue(torch.equal(wqkv[:, _HPK].reshape(-1, _DIM), stock.wk.weight))
        self.assertTrue(
            torch.equal(wqkv[:, _HPK + 1].reshape(-1, _DIM), stock.wv.weight)
        )

        wqkv_b = fused.wqkv.bias.reshape(n_kv, _R_DIM, _HEAD_DIM)
        self.assertTrue(torch.equal(wqkv_b[:, :_HPK].reshape(-1), stock.wq.bias))
        self.assertTrue(torch.equal(wqkv_b[:, _HPK].reshape(-1), stock.wk.bias))
        self.assertTrue(torch.equal(wqkv_b[:, _HPK + 1].reshape(-1), stock.wv.bias))

    def test_hf_adapter_roundtrip(self):
        """HF adapter works with FusedQKVLinear's hook-produced wq/wk/wv keys."""
        from torchtitan.models.llama3 import llama3_configs
        from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter
        from torchtitan.models.qwen3 import qwen3_configs
        from torchtitan.models.qwen3.state_dict_adapter import Qwen3StateDictAdapter

        for config_name, configs, adapter_cls in (
            ("llama3", llama3_configs, Llama3StateDictAdapter),
            ("qwen3", qwen3_configs, Qwen3StateDictAdapter),
        ):
            with self.subTest(model=config_name):
                model_config = configs["debugmodel"](attn_backend="flex")
                model = model_config.build()
                model.eval()

                sd_original = model.state_dict()
                adapter = adapter_cls(model_config, hf_assets_path=None)

                hf_sd = adapter.to_hf(sd_original)
                sd_restored = adapter.from_hf(hf_sd)

                model2 = model_config.build()
                model2.load_state_dict(sd_restored)

                sd_after = model2.state_dict()
                self.assertEqual(set(sd_original.keys()), set(sd_after.keys()))
                for k in sd_original:
                    self.assertTrue(torch.equal(sd_original[k], sd_after[k]), k)


class TestFusedQKVForwardContiguity(unittest.TestCase):
    """The forward must emit contiguous, head-major q/k/v.

    Splitting the fused ``wqkv`` output along the R dim leaves xk/xv as strided
    views into the fused buffer. PyTorch ops respect strides, but vLLM's
    attention/KV-cache CUDA kernels index q/k/v by raw ``data_ptr()`` assuming a
    contiguous head-major layout, so the forward must materialize them
    contiguously. These run on CPU.
    """

    def test_forward_outputs_are_contiguous_and_correct(self):
        """q/k/v are contiguous and match an independent per-projection matmul."""
        fused = _build_fused()
        x = torch.randn(2, 3, _DIM)
        xq, xk, xv = fused(x)

        # The fix: all three are contiguous.
        self.assertTrue(xq.is_contiguous())
        self.assertTrue(xk.is_contiguous())
        self.assertTrue(xv.is_contiguous())

        # Correctness: compare against an independent reference computed from the
        # stock-layout weights the state_dict hook produces (wq/wk/wv) via plain
        # matmul -- this does not reuse the fused forward's split logic.
        sd = fused.state_dict()
        ref_q = (x @ sd["wq.weight"].T).view(2, 3, _N_HEADS, _HEAD_DIM)
        ref_k = (x @ sd["wk.weight"].T).view(2, 3, _N_KV_HEADS, _HEAD_DIM)
        ref_v = (x @ sd["wv.weight"].T).view(2, 3, _N_KV_HEADS, _HEAD_DIM)
        torch.testing.assert_close(xq, ref_q)
        torch.testing.assert_close(xk, ref_k)
        torch.testing.assert_close(xv, ref_v)

    def test_raw_pointer_read_needs_contiguous(self):
        """A consumer reading the base pointer with contiguous head-major strides
        (what vLLM's kernels do) gets the wrong bytes from the strided split, and
        the correct bytes only after the forward's ``.contiguous()``.
        """
        fused = _build_fused()
        x = torch.randn(2, 3, _DIM)
        bs, seqlen, _ = x.shape

        # Reconstruct the pre-fix strided split (no .contiguous()).
        qkv = fused.wqkv(x).view(bs, seqlen, _N_KV_HEADS, _R_DIM, _HEAD_DIM)
        _, xk_strided, _ = torch.split(qkv, [_HPK, 1, 1], dim=-2)
        xk_strided = xk_strided.reshape(bs, seqlen, _N_KV_HEADS, _HEAD_DIM)
        self.assertFalse(xk_strided.is_contiguous())  # the bug precondition

        # Strides a contiguous tensor of this shape would have.
        contig_strides = torch.empty(xk_strided.shape).stride()

        # Simulate a raw-pointer kernel: read xk's storage with contiguous
        # strides. Because consecutive KV groups are R*head_dim apart in the
        # fused buffer, this lands on interleaved Q bytes -> wrong values.
        raw = xk_strided.as_strided(
            xk_strided.shape, contig_strides, xk_strided.storage_offset()
        )
        self.assertFalse(torch.equal(raw, xk_strided))

        # The fix: the real forward returns contiguous xk, so the same raw read
        # now lands on the correct values.
        xk_fixed = fused(x)[1]
        self.assertTrue(xk_fixed.is_contiguous())
        raw_fixed = xk_fixed.as_strided(
            xk_fixed.shape, contig_strides, xk_fixed.storage_offset()
        )
        self.assertTrue(torch.equal(raw_fixed, xk_fixed))


if __name__ == "__main__":
    unittest.main()


# KV-head replication lets tensor parallelism exceed n_kv_heads: each KV head is duplicated so
# every rank still owns a whole head. The checkpoint format must not change, so these tests drive
# the real module's state_dict hooks rather than the arithmetic underneath (that is covered by
# tests/unit_tests/test_kv_head_replication.py).
_FACTOR = 2
_REPLICATED_N_KV = _N_KV_HEADS * _FACTOR  # 4
_REPLICATED_HPK = _N_HEADS // _REPLICATED_N_KV  # 1
_REPLICATED_WQKV_OUT = (_N_HEADS + 2 * _REPLICATED_N_KV) * _HEAD_DIM  # 96


def _build_replicated(with_bias: bool = False) -> FusedQKVLinear:
    """A fused projection whose KV heads are replicated, as tp > n_kv_heads requires.

    n_kv_heads stays the CHECKPOINT's count; the factor is what grows the module.
    """
    return FusedQKVLinear.Config(
        head_dim=_HEAD_DIM,
        n_heads=_N_HEADS,
        n_kv_heads=_N_KV_HEADS,
        wqkv=Linear.Config(in_features=_DIM, out_features=_WQKV_OUT, bias=with_bias),
        kv_replication_factor=_FACTOR,
    ).build()


class TestFusedQKVKVReplication(unittest.TestCase):
    def test_module_grows_sublinearly_and_keeps_checkpoint_layout(self):
        replicated = _build_replicated()
        # Only K and V duplicate; the query heads redistribute, so growth is below the factor.
        self.assertEqual(replicated.wqkv.weight.shape[0], _REPLICATED_WQKV_OUT)
        self.assertLess(_REPLICATED_WQKV_OUT / _WQKV_OUT, _FACTOR)
        # In-memory layout.
        self.assertEqual(replicated.n_kv_heads, _REPLICATED_N_KV)
        self.assertEqual(replicated.heads_per_kv, _REPLICATED_HPK)
        self.assertEqual(replicated.r_dim, _REPLICATED_HPK + 2)
        # Checkpoint layout, which the hooks convert at their boundary.
        self.assertEqual(replicated.checkpoint_n_kv_heads, _N_KV_HEADS)
        self.assertEqual(replicated.checkpoint_heads_per_kv, _HPK)

    def test_stock_checkpoint_loads_and_saves_unchanged(self):
        """The whole point: an unreplicated checkpoint round-trips through a replicated module.

        If the save-side inverse were wrong, a tp=8 run would emit more KV heads than the model
        really has and no tp=4 run could read it -- silently, while training looked healthy.
        """
        stock = _build_stock()
        source = {k: v.clone() for k, v in stock.state_dict().items()}

        replicated = _build_replicated()
        replicated.load_state_dict(source)
        saved = replicated.state_dict()

        self.assertEqual(sorted(saved), sorted(source))
        for key, want in source.items():
            self.assertEqual(saved[key].shape, want.shape, key)
            torch.testing.assert_close(saved[key], want, rtol=0, atol=0, msg=key)

    def test_replicated_module_matches_unreplicated_on_the_same_checkpoint(self):
        """Both modules load one checkpoint; every replica must hold the same K/V values."""
        stock = _build_stock()
        source = {k: v.clone() for k, v in stock.state_dict().items()}

        plain = _build_fused()
        plain.load_state_dict({k: v.clone() for k, v in source.items()})
        replicated = _build_replicated()
        replicated.load_state_dict({k: v.clone() for k, v in source.items()})

        plain_w = plain.wqkv.weight.reshape(_N_KV_HEADS, _R_DIM, _HEAD_DIM, _DIM)
        rep_w = replicated.wqkv.weight.reshape(
            _N_KV_HEADS, _FACTOR, _REPLICATED_HPK + 2, _HEAD_DIM, _DIM
        )
        for group in range(_N_KV_HEADS):
            for replica in range(_FACTOR):
                # K and V identical across replicas, and equal to the unreplicated module's.
                torch.testing.assert_close(
                    rep_w[group, replica, _REPLICATED_HPK], plain_w[group, _HPK], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    rep_w[group, replica, _REPLICATED_HPK + 1],
                    plain_w[group, _HPK + 1],
                    rtol=0,
                    atol=0,
                )
                # Query heads partitioned, not duplicated.
                for local_q in range(_REPLICATED_HPK):
                    torch.testing.assert_close(
                        rep_w[group, replica, local_q],
                        plain_w[group, replica * _REPLICATED_HPK + local_q],
                        rtol=0,
                        atol=0,
                    )

    def test_bias_round_trips_too(self):
        stock = _build_stock(with_bias=True)
        source = {k: v.clone() for k, v in stock.state_dict().items()}
        replicated = _build_replicated(with_bias=True)
        replicated.load_state_dict(source)
        saved = replicated.state_dict()
        for key, want in source.items():
            torch.testing.assert_close(saved[key], want, rtol=0, atol=0, msg=key)

    def test_factor_must_divide_the_query_group(self):
        """3 does not divide 2 query heads per group, so refuse rather than round."""
        with self.assertRaisesRegex(ValueError, "kv_replication_factor"):
            FusedQKVLinear.Config(
                head_dim=_HEAD_DIM,
                n_heads=_N_HEADS,
                n_kv_heads=_N_KV_HEADS,
                wqkv=Linear.Config(in_features=_DIM, out_features=_WQKV_OUT),
                kv_replication_factor=3,
            ).build()

    def test_factor_one_is_the_unreplicated_module(self):
        plain = _build_fused()
        explicit = FusedQKVLinear.Config(
            head_dim=_HEAD_DIM,
            n_heads=_N_HEADS,
            n_kv_heads=_N_KV_HEADS,
            wqkv=Linear.Config(in_features=_DIM, out_features=_WQKV_OUT),
            kv_replication_factor=1,
        ).build()
        self.assertEqual(explicit.wqkv.weight.shape, plain.wqkv.weight.shape)
        self.assertEqual(explicit.heads_per_kv, plain.heads_per_kv)
        self.assertEqual(explicit.r_dim, plain.r_dim)
