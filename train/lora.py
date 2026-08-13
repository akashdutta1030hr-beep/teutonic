"""LoRA / DoRA adapters that bake back into dense weights before merge."""
from __future__ import annotations

import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("train.lora")

_SKIP_SUBSTR = ("embed", "lm_head", "norm", "router", "bias")


class LoRALinear(nn.Module):
    """Drop-in wrapper: frozen base Linear + low-rank (optional DoRA) residual."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dora: bool):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.rank = rank
        self.scale = alpha / rank
        self.dora = dora
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if dora:
            mag = self.base.weight.detach().float().norm(dim=1).to(dtype=base.weight.dtype)
            self.magnitude = nn.Parameter(mag)
        else:
            self.register_parameter("magnitude", None)

    def _delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base.weight + self._delta().to(dtype=self.base.weight.dtype)
        if self.dora and self.magnitude is not None:
            w = self.magnitude.unsqueeze(1) * F.normalize(w.float(), dim=1).to(dtype=w.dtype)
        return F.linear(x, w, self.base.bias)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        w = self.base.weight + self._delta().to(dtype=self.base.weight.dtype)
        if self.dora and self.magnitude is not None:
            w = self.magnitude.unsqueeze(1) * F.normalize(w.float(), dim=1).to(dtype=w.dtype)
        self.base.weight.copy_(w)
        self.base.weight.requires_grad_(True)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)
        return self.base


def _should_wrap(name: str, module: nn.Module, min_features: int = 64) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    n = name.lower()
    if any(s in n for s in _SKIP_SUBSTR):
        return False
    return module.in_features >= min_features and module.out_features >= min_features


def inject_lora(model: nn.Module, rank: int, alpha: float, dora: bool) -> int:
    """Replace qualifying Linear modules in-place. Returns wrapper count."""
    to_wrap = [(name, module) for name, module in model.named_modules() if _should_wrap(name, module)]
    wrapped = 0
    for name, module in to_wrap:
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        child_name = name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(module, rank=rank, alpha=alpha, dora=dora))
        wrapped += 1
    log.info("injected %s adapters on %d Linear layers (rank=%d)", "DoRA" if dora else "LoRA", wrapped, rank)
    return wrapped


def merge_lora_(model: nn.Module) -> None:
    """Bake adapters into dense weights and restore nn.Linear modules."""
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        child_name = name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, module.merge_into_base())
    # Freeze everything except we are about to save; grads no longer needed.
    for p in model.parameters():
        p.requires_grad_(False)
