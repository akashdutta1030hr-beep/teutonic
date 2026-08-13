"""Custom optimizers used as per-GPU personalities.

Implementations are self-contained (no extra pip deps) and keep optimizer
state in fp32 or bf16 so a 10B-scale replica can actually fit next to
activations. Matrix-shaped parameters can be orthogonalized (Muon) or
factored (Adafactor) to cut state size further.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch.optim import Optimizer


def _state_cast(t: torch.Tensor, state_dtype: torch.dtype) -> torch.Tensor:
    return t if t.dtype == state_dtype else t.to(state_dtype)


def _apply_cautious_decay(p: torch.Tensor, update: torch.Tensor, lr: float, wd: float) -> None:
    """Weight-decay only along coordinates where update and weight agree in sign."""
    if wd == 0:
        return
    mask = (p * update) > 0
    p.add_(mask.to(p.dtype) * p, alpha=-lr * wd)


def orthograd_(model: torch.nn.Module) -> None:
    """Project each gradient to be orthogonal to its weights (OrthoGrad)."""
    for p in model.parameters():
        if p.grad is None or p.ndim == 0:
            continue
        g = p.grad
        w = p.data
        w_flat = w.reshape(-1).float()
        g_flat = g.reshape(-1).float()
        denom = torch.dot(w_flat, w_flat).clamp_min(1e-30)
        proj = torch.dot(w_flat, g_flat) / denom
        g.sub_(w, alpha=proj.to(g.dtype))


# ---------------------------------------------------------------------------
# Muon — Newton-Schulz orthogonalized SGD-momentum (Keller Jordan / Kimi)
# ---------------------------------------------------------------------------

@torch.no_grad()
def newton_schulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Zeroth-power / orthogonalize a 2D gradient via quintic NS iteration."""
    if g.ndim != 2 or min(g.shape) == 0:
        return g
    x = g.float()
    x = x / (x.norm() + eps)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def _is_muon_param(name: str, p: torch.Tensor) -> bool:
    if p.ndim < 2 or min(p.shape) < 32:
        return False
    n = name.lower()
    if any(s in n for s in ("embed", "lm_head", "norm", "bias", "router")):
        return False
    return True


class Muon(Optimizer):
    """Muon on 2D weights + AdamW on embeddings / norms / vectors."""

    def __init__(
        self,
        named_params: Iterable[tuple[str, torch.nn.Parameter]],
        lr: float = 2e-4,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        ns_steps: int = 5,
        state_dtype: torch.dtype = torch.float32,
    ):
        muon_params, adam_params = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            (muon_params if _is_muon_param(name, p) else adam_params).append(p)
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, eps=eps)
        super().__init__(
            [
                {"params": muon_params, "kind": "muon"},
                {"params": adam_params, "kind": "adam", "betas": adam_betas},
            ],
            defaults,
        )
        self.ns_steps = ns_steps
        self.state_dtype = state_dtype

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            if group.get("kind") == "muon":
                self._muon_group(group)
            else:
                self._adam_group(group)
        return loss

    def _muon_group(self, group: dict[str, Any]) -> None:
        lr, wd, mu, eps = group["lr"], group["weight_decay"], group["momentum"], group["eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["buf"] = torch.zeros_like(p, dtype=self.state_dtype)
            state["step"] += 1
            buf = state["buf"]
            buf.mul_(mu).add_(_state_cast(grad, self.state_dtype), alpha=1 - mu)
            update = buf
            if p.ndim >= 2:
                flat = update.float().reshape(p.shape[0], -1)
                flat = newton_schulz5(flat, steps=self.ns_steps, eps=eps)
                update = flat.reshape(p.shape).to(dtype=p.dtype)
            else:
                update = update.to(dtype=p.dtype)
            p.mul_(1 - lr * wd)
            p.add_(update, alpha=-lr)

    def _adam_group(self, group: dict[str, Any]) -> None:
        lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
        beta1, beta2 = group.get("betas", (0.9, 0.95))
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["m"] = torch.zeros_like(p, dtype=self.state_dtype)
                state["v"] = torch.zeros_like(p, dtype=self.state_dtype)
            state["step"] += 1
            m, v = state["m"], state["v"]
            g = _state_cast(grad, self.state_dtype)
            m.lerp_(g, 1 - beta1)
            v.lerp_(g * g, 1 - beta2)
            step = state["step"]
            mhat = m / (1 - beta1 ** step)
            vhat = v / (1 - beta2 ** step)
            p.mul_(1 - lr * wd)
            p.add_(mhat.to(p.dtype) / (vhat.sqrt().to(p.dtype) + eps), alpha=-lr)


# ---------------------------------------------------------------------------
# Lion
# ---------------------------------------------------------------------------

class Lion(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.1,
        state_dtype: torch.dtype = torch.float32,
    ):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.state_dtype = state_dtype

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = _state_cast(p.grad, self.state_dtype)
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p, dtype=self.state_dtype)
                m = state["m"]
                update = m.lerp(grad, 1 - b1).sign().to(p.dtype)
                m.lerp_(grad, 1 - b2)
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


# ---------------------------------------------------------------------------
# Sophia-G (Hessian ≈ grad² EMA, clipped)
# ---------------------------------------------------------------------------

class SophiaG(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 6e-5,
        betas: tuple[float, float] = (0.965, 0.99),
        weight_decay: float = 0.1,
        rho: float = 0.04,
        eps: float = 1e-15,
        state_dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            params,
            dict(lr=lr, betas=betas, weight_decay=weight_decay, rho=rho, eps=eps),
        )
        self.state_dtype = state_dtype

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, rho, eps = group["lr"], group["weight_decay"], group["rho"], group["eps"]
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _state_cast(p.grad, self.state_dtype)
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p, dtype=self.state_dtype)
                    state["h"] = torch.zeros_like(p, dtype=self.state_dtype)
                state["step"] += 1
                m, h = state["m"], state["h"]
                m.lerp_(g, 1 - b1)
                h.lerp_(g * g, 1 - b2)
                denom = (rho * h).clamp_min(eps)
                update = (m / denom).clamp(-1.0, 1.0).to(p.dtype)
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


# ---------------------------------------------------------------------------
# Schedule-Free AdamW (Defazio et al., 2024)
# ---------------------------------------------------------------------------

class ScheduleFreeAdamW(Optimizer):
    """Train at interpolated `y`, keep iterate average `x` for eval/save."""

    def __init__(
        self,
        params,
        lr: float = 8e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        eps: float = 1e-8,
        warmup_steps: int = 0,
        state_dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            params,
            dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps, warmup_steps=warmup_steps),
        )
        self.state_dtype = state_dtype
        self._train_mode = True

    def train(self) -> None:
        self._train_mode = True
        self._swap_to_y()

    def eval(self) -> None:
        self._train_mode = False
        self._swap_to_x()

    @torch.no_grad()
    def _swap_to_x(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if state and "x" in state:
                    p.copy_(state["x"].to(p.dtype))

    @torch.no_grad()
    def _swap_to_y(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if state and "y" in state:
                    p.copy_(state["y"].to(p.dtype))

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr0, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            warmup = group["warmup_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _state_cast(p.grad, self.state_dtype)
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["z"] = p.detach().to(self.state_dtype).clone()
                    state["x"] = p.detach().to(self.state_dtype).clone()
                    state["v"] = torch.zeros_like(p, dtype=self.state_dtype)
                state["step"] += 1
                step = state["step"]
                lr = lr0 * min(1.0, step / max(1, warmup)) if warmup else lr0
                z, x, v = state["z"], state["x"], state["v"]
                v.lerp_(g * g, 1 - beta2)
                denom = v.sqrt().add_(eps)
                z.add_(g / denom, alpha=-lr)
                if wd:
                    z.add_(p.detach().to(self.state_dtype), alpha=-lr * wd)
                c = 1.0 / step
                x.lerp_(z, c)
                y = torch.lerp(z, x, beta1)
                state["y"] = y
                p.copy_(y.to(p.dtype))
        return loss


# ---------------------------------------------------------------------------
# Adafactor (factored second moment)
# ---------------------------------------------------------------------------

class Adafactor(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 5e-5,
        beta2: float = 0.99,
        weight_decay: float = 0.1,
        eps: float = 1e-30,
        clip_threshold: float = 1.0,
        state_dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            params,
            dict(lr=lr, beta2=beta2, weight_decay=weight_decay, eps=eps, clip_threshold=clip_threshold),
        )
        self.state_dtype = state_dtype

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, b2, wd = group["lr"], group["beta2"], group["weight_decay"]
            eps, clip = group["eps"], group["clip_threshold"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = _state_cast(p.grad, self.state_dtype)
                state = self.state[p]
                if p.ndim >= 2:
                    if "r" not in state:
                        state["r"] = torch.zeros(p.shape[0], dtype=self.state_dtype, device=p.device)
                        state["c"] = torch.zeros(p.shape[1] if p.ndim == 2 else math.prod(p.shape[1:]),
                                                 dtype=self.state_dtype, device=p.device)
                    g2 = g.reshape(p.shape[0], -1)
                    state["r"].lerp_(g2.pow(2).mean(dim=1), 1 - b2)
                    state["c"].lerp_(g2.pow(2).mean(dim=0), 1 - b2)
                    v = torch.outer(state["r"], state["c"]) / state["r"].mean().clamp_min(eps)
                    update = g2 / v.sqrt().clamp_min(eps)
                    rms = update.pow(2).mean().sqrt().clamp_min(1e-8)
                    update = update * min(1.0, clip / float(rms))
                    update = update.reshape(p.shape).to(p.dtype)
                else:
                    if "v" not in state:
                        state["v"] = torch.zeros_like(p, dtype=self.state_dtype)
                    state["v"].lerp_(g * g, 1 - b2)
                    update = (g / state["v"].sqrt().clamp_min(eps)).to(p.dtype)
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


# ---------------------------------------------------------------------------
# SAM wrapper
# ---------------------------------------------------------------------------

class SAM(Optimizer):
    """Sharpness-Aware Minimization around a base optimizer."""

    def __init__(self, params, base: Optimizer, rho: float = 0.05):
        self.base = base
        self.rho = rho
        self.param_groups = base.param_groups
        self.state = base.state
        self.defaults = base.defaults

    def zero_grad(self, set_to_none: bool = True):
        self.base.zero_grad(set_to_none=set_to_none)

    def _grad_norm(self) -> torch.Tensor:
        norms = [
            p.grad.float().norm()
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not norms:
            return torch.tensor(0.0)
        return torch.linalg.vector_norm(torch.stack(norms), ord=2)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        scale = self.rho / (self._grad_norm() + 1e-12)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p.grad.dtype)
                p.add_(e_w)
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = self.state[p].get("e_w")
                if e_w is not None:
                    p.sub_(e_w)
        self.base.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure: Callable | None = None):
        raise RuntimeError("SAM requires first_step/second_step in the training loop")


def fused_adamw(params, lr: float, betas: tuple[float, float], weight_decay: float, eps: float = 1e-8):
    kwargs: dict[str, Any] = dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps)
    try:
        return torch.optim.AdamW(params, **kwargs, fused=True, foreach=False)
    except TypeError:
        try:
            return torch.optim.AdamW(params, **kwargs, foreach=True)
        except TypeError:
            return torch.optim.AdamW(params, **kwargs)


def build_optimizer(
    model: torch.nn.Module,
    recipe,
    state_dtype: torch.dtype,
    named_trainable: list[tuple[str, torch.nn.Parameter]] | None = None,
) -> Optimizer:
    named = named_trainable or [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    opt_name = recipe.optimizer
    if opt_name == "adamw":
        opt: Optimizer = fused_adamw(params, recipe.lr, recipe.betas, recipe.weight_decay)
    elif opt_name == "muon":
        opt = Muon(
            named,
            lr=recipe.lr,
            weight_decay=recipe.weight_decay,
            adam_betas=recipe.betas,
            ns_steps=recipe.muon_ns_steps,
            state_dtype=state_dtype,
        )
    elif opt_name == "lion":
        opt = Lion(params, lr=recipe.lr, betas=recipe.betas, weight_decay=recipe.weight_decay, state_dtype=state_dtype)
    elif opt_name == "sophia":
        opt = SophiaG(
            params, lr=recipe.lr, weight_decay=recipe.weight_decay,
            rho=recipe.sophia_rho, state_dtype=state_dtype,
        )
    elif opt_name == "schedule_free":
        opt = ScheduleFreeAdamW(
            params, lr=recipe.lr, betas=recipe.betas, weight_decay=recipe.weight_decay,
            state_dtype=state_dtype,
        )
    elif opt_name == "adafactor":
        opt = Adafactor(params, lr=recipe.lr, weight_decay=recipe.weight_decay, state_dtype=state_dtype)
    elif opt_name == "sam_adamw":
        base = fused_adamw(params, recipe.lr, recipe.betas, recipe.weight_decay)
        opt = SAM(params, base, rho=recipe.sam_rho)
    else:
        raise ValueError(f"unknown optimizer {opt_name}")
    return opt


class WarmupStableDecay:
    """WSD schedule: linear warmup → flat → cosine decay. Strong for CPT."""

    def __init__(self, optimizer: Optimizer, steps: int, warmup_frac: float = 0.05, decay_frac: float = 0.15):
        self.optimizer = optimizer
        self.steps = max(1, steps)
        self.warmup = max(1, int(steps * warmup_frac))
        self.decay_start = int(steps * (1.0 - decay_frac))
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._step = 0

    def step(self) -> None:
        self._step += 1
        t = self._step
        for lr0, group in zip(self.base_lrs, self.optimizer.param_groups):
            if t <= self.warmup:
                scale = t / self.warmup
            elif t < self.decay_start:
                scale = 1.0
            else:
                progress = (t - self.decay_start) / max(1, self.steps - self.decay_start)
                scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            group["lr"] = lr0 * scale


class CosineSchedule:
    def __init__(self, optimizer: Optimizer, steps: int, warmup_frac: float = 0.05):
        self.optimizer = optimizer
        self.steps = max(1, steps)
        self.warmup = max(1, int(steps * warmup_frac))
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._step = 0

    def step(self) -> None:
        self._step += 1
        t = self._step
        for lr0, group in zip(self.base_lrs, self.optimizer.param_groups):
            if t <= self.warmup:
                scale = t / self.warmup
            else:
                progress = (t - self.warmup) / max(1, self.steps - self.warmup)
                scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            group["lr"] = lr0 * scale


def build_scheduler(optimizer: Optimizer, recipe, steps: int):
    if recipe.schedule in ("none", "", None) or recipe.optimizer == "schedule_free":
        return None
    if recipe.schedule == "cosine":
        return CosineSchedule(optimizer, steps, recipe.warmup_frac)
    return WarmupStableDecay(optimizer, steps, recipe.warmup_frac)


class WeightEMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v.to(dtype=sd[k].dtype))
