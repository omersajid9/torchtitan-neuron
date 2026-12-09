# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import CompileConfig
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.qwen3_5.config_registry import qwen35_9b, qwen35_27b
from torchtitan.trainer import Trainer

from . import model_registry


def _neuron_text_recipe(
    config: Trainer.Config, flavor: str, hf_assets_path: str
) -> Trainer.Config:
    """Apply the Neuron overrides shared by every Qwen3.5 hybrid text recipe.

    The stock recipes train the multimodal model from an image-text dataset. On Neuron we train
    the text decoder only, through the NKI GDN kernel, so the model spec, the compile backend,
    the tokenizer and the dataloader all change together. Keeping them in one place means a new
    flavor cannot pick up some of the overrides and miss others.

    The parallelism degrees are deliberately NOT set here: each stock recipe carries a degree
    sized for its own width, and a benchmark or job config overrides it anyway.
    """
    config.model_spec = model_registry(flavor)
    config.compile = CompileConfig(enable=True, backend="neuron")
    config.optimizer.implementation = "for-loop"
    config.parallelism.enable_sequence_parallel = False
    config.parallelism.context_parallel_load_balancer = None
    config.training.local_batch_size = 1
    config.training.seq_len = 512
    config.hf_assets_path = hf_assets_path
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.dataloader = HuggingFaceTextDataLoader.Config(dataset="c4")
    return config


def qwen38_27b() -> Trainer.Config:
    """Text-only TP4 training with the Neuron implementation of GDN."""
    return _neuron_text_recipe(qwen35_27b(), "27B", "./assets/hf/Qwen3.8-27B")


def qwen38_9b() -> Trainer.Config:
    """Text-only training for the 9B hybrid, which is the actor model in the RL recipes.

    Same decoder family as the 27B -- 4 key/value heads at head_dim 256, Gated-Delta-Net on
    three of every four layers -- at 32 layers and width 4096 instead of 64 and 5120.
    """
    return _neuron_text_recipe(qwen35_9b(), "9B", "./assets/hf/Qwen3.5-9B")
