# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Qwen3.5 hybrid text decoders for training on Trainium."""

import os
from typing import Any, cast

from torchtitan.distributed import ParallelDims
from torchtitan.models.qwen3_5 import (
    model_registry as core_model_registry,
    parallelize_qwen3_5,
)
from torchtitan.models.qwen3_5.model import Qwen35Model
from torchtitan.protocols.model_spec import ModelSpec

from .gdn import NeuronGatedDeltaKernel

#: HF text-config fields that identify each supported checkpoint. A flavor is chosen by matching
#: all of them rather than by trusting a name, because a shape mismatch loads weights silently
#: into the wrong parameters instead of failing.
FLAVOR_SHAPES = {
    "9B": {
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_attention_heads": 16,
        "linear_num_value_heads": 32,
    },
    "27B": {
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_attention_heads": 24,
        "linear_num_value_heads": 48,
    },
}

#: Fields both checkpoints share, so none of them selects a flavor and none may drift.
SHARED_SHAPE = {
    "num_key_value_heads": 4,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "vocab_size": 248320,
    "tie_word_embeddings": False,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
}


def parallelize_qwen38(model, *, parallel_dims: ParallelDims, **kwargs):
    if parallel_dims.tp_enabled and parallel_dims.cp >= 4:
        # The native all_to_all_v kernel requires aligned, contiguous groups.
        # SDPA ring backward permutes equal-sized buffers across strided CP peers.
        os.environ.setdefault("NEURON_USE_NKI_ALLTOALLV", "0")
    return parallelize_qwen3_5(model, parallel_dims=parallel_dims, **kwargs)


def model_registry(flavor: str = "27B", *, attn_backend: str = "sdpa") -> ModelSpec:
    """Build the text decoder from its stock checkpoint layout, without vision or MTP."""
    if flavor not in FLAVOR_SHAPES:
        raise ValueError(
            f"Qwen3.5 hybrid text training supports flavors "
            f"{sorted(FLAVOR_SHAPES)}, not {flavor!r}"
        )
    spec = core_model_registry(flavor, attn_backend=attn_backend)
    spec.name = "qwen3_8"
    spec.parallelize_fn = parallelize_qwen38
    model = cast(Qwen35Model.Config, spec.model)
    model.vision_encoder = None
    for layer in model.layers:
        if layer.delta_net is not None:
            layer.delta_net.kernel = NeuronGatedDeltaKernel.Config()
    return spec


def from_hf_config(config: Any, *, attn_backend: str = "sdpa") -> ModelSpec:
    """Resolve a Qwen3.5 hybrid text checkpoint, 9B or 27B, or a layer prefix of one."""
    text = getattr(config, "text_config", None) or config
    model_type = getattr(text, "model_type", None)
    if model_type != "qwen3_5_text":
        raise ValueError(
            f"Qwen3.5 hybrid training requires HF text model_type='qwen3_5_text', "
            f"got {model_type!r}"
        )
    for field, expected in SHARED_SHAPE.items():
        if getattr(text, field, None) != expected:
            raise ValueError(f"The Qwen3.5 hybrid text decoder requires {field}={expected}")
    rope = getattr(text, "rope_parameters", None) or {}
    if (
        rope.get("rope_type", "default"),
        rope.get("rope_theta"),
        rope.get("partial_rotary_factor", getattr(text, "partial_rotary_factor", None)),
    ) != ("default", 10_000_000, 0.25):
        raise ValueError(
            "The Qwen3.5 text decoder requires default partial RoPE with theta=1e7"
        )
    flavor = next(
        (
            name
            for name, shape in FLAVOR_SHAPES.items()
            if all(getattr(text, field, None) == value for field, value in shape.items())
        ),
        None,
    )
    if flavor is None:
        held = ", ".join(
            f"{field}={getattr(text, field, None)}" for field in sorted(FLAVOR_SHAPES["27B"])
        )
        raise ValueError(
            f"No Qwen3.5 text flavor has this shape ({held}); "
            f"supported flavors are {sorted(FLAVOR_SHAPES)}"
        )
    spec = model_registry(flavor, attn_backend=attn_backend)
    model = cast(Qwen35Model.Config, spec.model)
    layers = text.num_hidden_layers
    if not 4 <= layers <= len(model.layers) or list(text.layer_types) != [
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(layers)
    ]:
        raise ValueError(
            f"Expected a prefix of the {flavor} GDN/full-attention layer layout"
        )
    model.layers = model.layers[:layers]
    return spec
