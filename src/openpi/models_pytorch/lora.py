"""LoRA (Low-Rank Adaptation) for PI0Pytorch.

Usage in a TrainConfig:
    lora=LoraConfig(enabled=True, components=("vision",), target_modules=("q_proj","k_proj","v_proj"))

apply_lora() wraps selected nn.Linear layers with LoRALinear adapters after the base checkpoint
has been loaded. freeze_non_lora_params() then sets requires_grad=False on every parameter that is
not an adapter, which prevents .grad buffers from being allocated and keeps those parameters out of
the AdamW optimizer state.
"""

import dataclasses
import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


# Logical component names and their module containers within PI0Pytorch.
# "projector" is the single multi_modal_projector linear (vision-to-text bridge).
Component = Literal["vision", "projector", "language", "action"]


@dataclasses.dataclass(frozen=True)
class LoraConfig:
    enabled: bool = False
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    # Subset of {"vision", "projector", "language", "action"}. Default: vision only.
    components: tuple[str, ...] = ("vision",)
    # nn.Linear child names to wrap inside each transformer layer of the selected components.
    # Names absent in a given layer are silently skipped.
    #   SigLIP attn:  q_proj, k_proj, v_proj, out_proj
    #   SigLIP MLP:   fc1, fc2
    #   Gemma attn:   q_proj, k_proj, v_proj, o_proj
    #   Gemma MLP:    gate_proj, up_proj, down_proj
    # "projector" ignores target_modules — its single linear is always wrapped.
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj")


class LoRALinear(nn.Module):
    """Drop-in nn.Linear replacement with a low-rank adapter.

    Wraps an existing nn.Linear as base_layer (frozen externally) and adds
    lora_A / lora_B parameters such that the adapter delta starts at zero.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.base_layer = base
        device, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    # Proxy weight/bias so callers that inspect .weight or .bias directly still work.
    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling


def _wrap_linear(parent: nn.Module, name: str, rank: int, alpha: float, dropout: float) -> bool:
    """Wrap parent.name with LoRALinear if it is an nn.Linear. Returns True if wrapped."""
    child = getattr(parent, name, None)
    if not isinstance(child, nn.Linear):
        return False
    setattr(parent, name, LoRALinear(child, rank, alpha, dropout))
    return True


def apply_lora(model: nn.Module, cfg: LoraConfig) -> None:
    """Inject LoRA adapters into the selected components of a PI0Pytorch model.

    Must be called after the base checkpoint has been loaded so that base-linear
    weight keys in the state dict are not affected by the wrapper rename.
    """
    # Obtain the inner model in case it is DDP-wrapped.
    m = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model

    rank, alpha, dropout = cfg.rank, cfg.alpha, cfg.dropout

    for component in cfg.components:
        if component == "vision":
            layers = m.paligemma_with_expert.paligemma.vision_tower.vision_model.encoder.layers
            for layer in layers:
                for name in cfg.target_modules:
                    _wrap_linear(layer.self_attn, name, rank, alpha, dropout)
                    _wrap_linear(layer.mlp, name, rank, alpha, dropout)

        elif component == "projector":
            # multi_modal_projector has a single linear; wrap it unconditionally.
            proj = m.paligemma_with_expert.paligemma.multi_modal_projector
            _wrap_linear(proj, "linear", rank, alpha, dropout)

        elif component == "language":
            layers = m.paligemma_with_expert.paligemma.language_model.layers
            for layer in layers:
                for name in cfg.target_modules:
                    _wrap_linear(layer.self_attn, name, rank, alpha, dropout)
                    _wrap_linear(layer.mlp, name, rank, alpha, dropout)

        elif component == "action":
            layers = m.paligemma_with_expert.gemma_expert.model.layers
            for layer in layers:
                for name in cfg.target_modules:
                    _wrap_linear(layer.self_attn, name, rank, alpha, dropout)
                    _wrap_linear(layer.mlp, name, rank, alpha, dropout)

        else:
            raise ValueError(f"Unknown LoRA component: {component!r}. Valid: vision, projector, language, action")


def freeze_non_lora_params(model: nn.Module) -> None:
    """Freeze every parameter that is NOT a LoRA adapter.

    After this call only lora_A / lora_B parameters have requires_grad=True.
    This prevents .grad buffers from being allocated for frozen weights and
    keeps them out of the AdamW optimizer state (zero moment memory overhead).
    """
    m = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    for name, p in m.named_parameters():
        p.requires_grad_(name.endswith(".lora_A") or name.endswith(".lora_B"))
