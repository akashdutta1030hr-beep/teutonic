"""Single-GPU expert training process."""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn

from .config import Recipe, TrainConfig
from .data import CUDAPrefetcher, ShardStream, discover_shards
from .lora import inject_lora, merge_lora_
from .optim import (
    SAM,
    ScheduleFreeAdamW,
    WeightEMA,
    build_optimizer,
    build_scheduler,
    orthograd_,
)

log = logging.getLogger("train.worker")


def configure_runtime(device: torch.device) -> None:
    torch.set_float32_matmul_precision("high")
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    except Exception:
        pass
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _copy_sidecar_files(src: Path, dst: Path) -> None:
    skip_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".index"}
    for path in src.iterdir():
        if not path.is_file():
            continue
        if path.suffix in skip_suffixes or path.name.endswith(".index.json"):
            continue
        shutil.copy2(path, dst / path.name)


def _load_king(cfg: TrainConfig, device: torch.device) -> nn.Module:
    if cfg.toy:
        from .toy import TinyCausalLM

        king = Path(cfg.king)
        if (king / "config.json").exists():
            model = TinyCausalLM.from_pretrained(king)
        else:
            model = TinyCausalLM(vocab_size=cfg.vocab_size or 256)
        return model.to(device)

    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import chain_config

    chain_config.load_arch()
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        cfg.king,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        device_map={"": str(device)},
    )
    return model


def _maybe_checkpoint(model: nn.Module, enabled: bool) -> None:
    if not enabled:
        return
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            if hasattr(model, "config"):
                model.config.use_cache = False
            log.info("gradient checkpointing enabled")
            return
        except Exception as exc:
            log.warning("gradient_checkpointing_enable failed: %s", exc)
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = True


def _layer_id(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p in {"layers", "h", "blocks", "layer"} and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return -1


def _apply_layerwise_decay(optimizer, recipe: Recipe, named: list[tuple[str, nn.Parameter]]) -> None:
    if recipe.layerwise_decay >= 1.0 or recipe.optimizer == "muon":
        return
    max_id = max((_layer_id(n) for n, _ in named), default=-1)
    if max_id < 0:
        return
    # Rebuild param groups with scaled LR; skip if optimizer has custom groups.
    if len(optimizer.param_groups) > 2:
        return
    decay = recipe.layerwise_decay
    rebuilt: list[dict] = []
    for group in list(optimizer.param_groups):
        param_set = set(group["params"])
        id_to_params: dict[int, list[nn.Parameter]] = {}
        for n, p in named:
            if p in param_set:
                id_to_params.setdefault(_layer_id(n), []).append(p)
        if not id_to_params:
            rebuilt.append(group)
            continue
        shared = {k: v for k, v in group.items() if k != "params"}
        for lid, ps in id_to_params.items():
            g = dict(shared)
            depth = 0 if lid < 0 else (max_id - lid)
            g["params"] = ps
            g["lr"] = group["lr"] * (decay ** depth)
            rebuilt.append(g)
    optimizer.param_groups[:] = rebuilt


def _maybe_compile(model: nn.Module, enabled: bool) -> nn.Module:
    if not enabled:
        return model
    try:
        compiled = torch.compile(model, mode="default", fullgraph=False)
        log.info("torch.compile enabled")
        return compiled  # type: ignore[return-value]
    except Exception as exc:
        log.warning("torch.compile failed (%s) — continuing eager", exc)
        return model


def _z_loss_from_output(out, coeff: float) -> torch.Tensor | None:
    if coeff <= 0:
        return None
    logits = getattr(out, "logits", None)
    if logits is None:
        return None
    return coeff * logits.float().pow(2).mean()


@torch.no_grad()
def _update_fisher(acc: dict[str, float], counts: dict[str, int], model: nn.Module) -> None:
    for name, p in model.named_parameters():
        if p.grad is None or not p.requires_grad:
            continue
        acc[name] = acc.get(name, 0.0) + float(p.grad.detach().float().pow(2).mean())
        counts[name] = counts.get(name, 0) + 1


def _save_expert(
    model: nn.Module,
    cfg: TrainConfig,
    recipe: Recipe,
    rank: int,
    metrics: dict,
    fisher: dict[str, float] | None,
) -> Path:
    out = cfg.resolved_work_dir() / "experts" / f"gpu{rank}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    if hasattr(raw, "save_pretrained"):
        raw.save_pretrained(out, safe_serialization=True)
    else:
        from safetensors.torch import save_file

        sd = {k: v.detach().cpu().contiguous() for k, v in raw.state_dict().items()}
        save_file(sd, str(out / "model.safetensors"))
    king = Path(cfg.king)
    if king.is_dir():
        _copy_sidecar_files(king, out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2))
    if fisher:
        (out / "fisher.json").write_text(json.dumps(fisher, indent=2))
    log.info("saved expert gpu%d → %s", rank, out)
    return out


def run_worker(rank: int, cfg: TrainConfig, recipe: Recipe, world: int) -> dict:
    gpu_list = cfg.gpus or list(range(world))
    if torch.cuda.is_available() and gpu_list:
        device = torch.device(f"cuda:{gpu_list[rank]}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    configure_runtime(device)
    torch.manual_seed(cfg.seed + recipe.seed_offset + rank * 13)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed + recipe.seed_offset + rank)

    log.info(
        "worker %d/%d on %s recipe=%s opt=%s lr=%g accum=%d",
        rank, world, device, recipe.name, recipe.optimizer, recipe.lr, recipe.accum,
    )

    model = _load_king(cfg, device)
    model.train()
    _maybe_checkpoint(model, cfg.gradient_checkpointing and recipe.lora_rank == 0)

    if recipe.lora_rank > 0:
        inject_lora(model, rank=recipe.lora_rank, alpha=recipe.lora_alpha, dora=recipe.dora)
        for n, p in model.named_parameters():
            if "lora_" not in n and "magnitude" not in n:
                p.requires_grad_(False)

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for _, p in named)
    n_total = sum(p.numel() for p in model.parameters())
    log.info("trainable %.3fM / %.3fM params", n_train / 1e6, n_total / 1e6)

    state_dtype = torch.bfloat16 if recipe.state_dtype == "bf16" else torch.float32
    optimizer = build_optimizer(model, recipe, state_dtype, named)
    _apply_layerwise_decay(optimizer, recipe, named)
    scheduler = build_scheduler(optimizer, recipe, cfg.steps)
    ema = WeightEMA(model, recipe.ema_decay) if recipe.ema_decay > 0 else None

    model = _maybe_compile(model, cfg.compile)

    seq_len = recipe.seq_len or cfg.seq_len
    shards = discover_shards(cfg.data) if cfg.data else []
    vocab = cfg.vocab_size
    if vocab <= 0:
        vocab = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 256)
    stream = ShardStream(
        shards, seq_len=seq_len, batch_size=cfg.batch_size,
        seed=cfg.seed + recipe.seed_offset, rank=rank, world=world, vocab_size=vocab,
    )
    prefetch = CUDAPrefetcher(stream, device)

    use_sam = isinstance(optimizer, SAM)
    use_sf = isinstance(optimizer, ScheduleFreeAdamW)
    fisher_acc: dict[str, float] = {}
    fisher_n: dict[str, int] = {}
    last_loss = 0.0
    val_loss = None
    tokens = 0
    t0 = time.time()
    amp = device.type == "cuda"

    def forward_loss(batch: torch.Tensor) -> torch.Tensor:
        kwargs = {"input_ids": batch, "labels": batch}
        if recipe.label_smoothing > 0:
            kwargs["label_smoothing"] = recipe.label_smoothing  # ignored if unused
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            try:
                out = model(**kwargs)
            except TypeError:
                out = model(input_ids=batch, labels=batch)
            loss = out.loss
            extra = _z_loss_from_output(out, recipe.z_loss)
            if extra is not None:
                loss = loss + extra
        return loss

    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _micro in range(recipe.accum):
            batch = prefetch.next()
            loss = forward_loss(batch) / recipe.accum
            loss.backward()
            loss_sum += float(loss.detach())
            tokens += batch.numel()

        if recipe.orthograd:
            orthograd_(model)

        if recipe.clip > 0:
            torch.nn.utils.clip_grad_norm_([p for _, p in named], recipe.clip)

        if recipe.fisher:
            _update_fisher(fisher_acc, fisher_n, model)

        if use_sam:
            optimizer.first_step(zero_grad=True)
            for _micro in range(recipe.accum):
                batch = prefetch.next()
                loss2 = forward_loss(batch) / recipe.accum
                loss2.backward()
            if recipe.clip > 0:
                torch.nn.utils.clip_grad_norm_([p for _, p in named], recipe.clip)
            optimizer.second_step(zero_grad=True)
        else:
            optimizer.step()

        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)

        last_loss = loss_sum
        if step % cfg.log_every == 0 or step == 1:
            elapsed = max(1e-6, time.time() - t0)
            tps = tokens / elapsed
            lr_now = optimizer.param_groups[0].get("lr", recipe.lr)
            mem = ""
            if device.type == "cuda":
                mem = f" mem={torch.cuda.max_memory_allocated(device) / 1024**3:.1f}GiB"
            log.info(
                "gpu%d %s step %d/%d loss=%.4f lr=%.2e tok/s=%.0f%s",
                rank, recipe.name, step, cfg.steps, last_loss, lr_now, tps, mem,
            )

        if cfg.eval_every > 0 and (step % cfg.eval_every == 0 or step == cfg.steps):
            model.eval()
            if use_sf:
                optimizer.eval()
            losses = []
            with torch.no_grad():
                for _ in range(cfg.eval_batches):
                    batch = prefetch.next()
                    losses.append(float(forward_loss(batch).detach()))
            val_loss = sum(losses) / max(1, len(losses))
            log.info("gpu%d %s val_loss=%.4f", rank, recipe.name, val_loss)
            model.train()
            if use_sf:
                optimizer.train()

    if use_sf:
        optimizer.eval()
    if ema is not None:
        ema.copy_to(model)
    if recipe.lora_rank > 0:
        raw = model._orig_mod if hasattr(model, "_orig_mod") else model
        merge_lora_(raw)

    fisher = None
    if fisher_acc:
        fisher = {k: fisher_acc[k] / max(1, fisher_n[k]) for k in fisher_acc}

    metrics = {
        "rank": rank,
        "recipe": recipe.name,
        "optimizer": recipe.optimizer,
        "train_loss": last_loss,
        "val_loss": val_loss,
        "tokens": tokens,
        "steps": cfg.steps,
        "seconds": time.time() - t0,
        "device": str(device),
        "trainable_params": n_train,
    }
    _save_expert(model, cfg, recipe, rank, metrics, fisher)
    # Free VRAM before merge process on rank 0 reuses the box.
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics
