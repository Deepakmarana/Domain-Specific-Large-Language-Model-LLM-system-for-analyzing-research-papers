"""
config.py
=========
Central configuration for the Research LLM System.
All hyper-parameters live here — import this module everywhere.
"""

import os
from dataclasses import dataclass, field
from typing import List


# ─────────────────────────────────────────────────────────────────
def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ─────────────────────────────────────────────────────────────────
@dataclass
class LoRAConfig:
    """Low-Rank Adaptation hyper-parameters."""
    r: int                   = 8      # rank
    alpha: int               = 16     # scaling = alpha / r
    dropout: float           = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["query", "value"]
    )

    @property
    def scaling(self) -> float:
        return self.alpha / self.r


@dataclass
class QuantConfig:
    """INT8 quantisation settings."""
    enabled: bool  = True
    backend: str   = "fbgemm"      # fbgemm (x86) | qnnpack (ARM)


@dataclass
class ClassifierConfig:
    model_name: str       = "bert-base-uncased"
    num_labels: int       = 7
    label_names: List[str] = field(default_factory=lambda: [
        "abstract", "introduction", "methodology",
        "experiments", "results", "discussion", "conclusion",
    ])
    max_length: int       = 256
    batch_size: int       = 8
    lr: float             = 2e-4
    epochs: int           = 8
    warmup_ratio: float   = 0.06
    weight_decay: float   = 0.01


@dataclass
class SummarizerConfig:
    model_name: str       = "t5-small"
    max_src: int          = 512
    max_tgt: int          = 128
    num_beams: int        = 4
    length_penalty: float = 1.2
    lr: float             = 1e-3
    epochs: int           = 5
    num_prefix: int       = 20      # Prefix Tuning virtual tokens


@dataclass
class QAConfig:
    model_name: str       = "google/flan-t5-base"
    mode: str             = "few_shot"   # zero_shot | few_shot | cot
    max_ctx_tokens: int   = 384
    max_ans_tokens: int   = 128
    num_beams: int        = 4
    few_shot_k: int       = 3


@dataclass
class RLHFConfig:
    reward_lr: float      = 1e-5
    reward_epochs: int    = 5
    ppo_lr: float         = 1e-6
    ppo_epochs: int       = 6
    kl_beta: float        = 0.04
    clip_eps: float       = 0.20
    gae_lambda: float     = 0.95
    value_coef: float     = 0.50
    entropy_coef: float   = 0.01
    grad_clip: float      = 1.0
    batch_size: int       = 4


@dataclass
class SystemConfig:
    """Top-level config — instantiate this everywhere."""
    device: str           = field(default_factory=_device)
    seed: int             = 42
    cache_dir: str        = ".cache"
    output_dir: str       = "outputs"

    lora:       LoRAConfig       = field(default_factory=LoRAConfig)
    quant:      QuantConfig      = field(default_factory=QuantConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    summarizer: SummarizerConfig = field(default_factory=SummarizerConfig)
    qa:         QAConfig         = field(default_factory=QAConfig)
    rlhf:       RLHFConfig       = field(default_factory=RLHFConfig)

    def seed_everything(self):
        import random, numpy as np
        random.seed(self.seed)
        np.random.seed(self.seed)
        try:
            import torch
            torch.manual_seed(self.seed)
            if self.device == "cuda":
                torch.cuda.manual_seed_all(self.seed)
        except ImportError:
            pass

    @property
    def label2id(self):
        return {l: i for i, l in enumerate(self.classifier.label_names)}

    @property
    def id2label(self):
        return {i: l for i, l in enumerate(self.classifier.label_names)}
