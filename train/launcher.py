"""Spawn one process per GPU, then merge experts into a challenger."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp

from .config import TrainConfig
from .merge import merge_experts
from .recipes import CATALOG, resolve_recipes
from .worker import run_worker

log = logging.getLogger("train.launcher")


def _worker_entry(rank: int, cfg: TrainConfig, recipes: list, world: int, log_level: int) -> None:
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    run_worker(rank, cfg, recipes[rank], world)


def launch(cfg: TrainConfig) -> Path:
    work = cfg.resolved_work_dir()
    work.mkdir(parents=True, exist_ok=True)
    (work / "train_config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))

    if cfg.gpus:
        gpu_ids = cfg.gpus
    elif cfg.toy:
        gpu_ids = []
        if torch.cuda.is_available() and torch.cuda.device_count() > 0 and not cfg.recipes:
            gpu_ids = list(range(min(2, torch.cuda.device_count())))
    elif torch.cuda.is_available():
        gpu_ids = list(range(torch.cuda.device_count()))
    else:
        gpu_ids = []
    cfg.gpus = gpu_ids
    if cfg.toy:
        world = len(gpu_ids) if gpu_ids else max(1, len(cfg.recipes) or 2)
    else:
        world = max(1, len(gpu_ids))

    recipes = resolve_recipes(cfg.recipes, world)
    log.info(
        "launching %d experts on %s | recipes=%s | steps=%d seq=%d merge=%s",
        world,
        gpu_ids or ["cpu"],
        [r.name for r in recipes],
        cfg.steps,
        cfg.seq_len,
        cfg.merge,
    )
    for i, rec in enumerate(recipes):
        log.info("  gpu slot %d → %s opt=%s lr=%g lora=%d dora=%s",
                 i, rec.name, rec.optimizer, rec.lr, rec.lora_rank, rec.dora)

    t0 = time.time()
    if world == 1:
        run_worker(0, cfg, recipes[0], world)
    else:
        # spawn is required for CUDA. Each child owns one GPU and a distinct optimizer.
        ctx = mp.get_context("spawn")
        processes = []
        for rank in range(world):
            p = ctx.Process(
                target=_worker_entry,
                args=(rank, cfg, recipes, world, logging.getLogger().level or logging.INFO),
                daemon=False,
            )
            p.start()
            processes.append(p)
        failures = []
        for rank, p in enumerate(processes):
            p.join()
            if p.exitcode != 0:
                failures.append((rank, p.exitcode))
        if failures:
            raise RuntimeError(f"expert processes failed: {failures}")

    expert_root = work / "experts"
    expert_dirs = sorted(p for p in expert_root.iterdir() if p.is_dir()) if expert_root.exists() else []
    if not expert_dirs:
        raise RuntimeError(f"no expert checkpoints written under {expert_root}")

    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    report = merge_experts(
        king_dir=cfg.king if Path(cfg.king).is_dir() else expert_dirs[0],
        expert_dirs=expert_dirs,
        output_dir=out,
        method=cfg.merge,
        ties_density=cfg.ties_density,
        dare_drop=cfg.dare_drop,
        max_shard_gb=cfg.max_shard_gb,
        seed=cfg.seed,
    )
    elapsed = time.time() - t0
    log.info("heterogeneous train+merge finished in %.1fs → %s", elapsed, out)
    log.info("merge report: method=%s experts=%s", report.get("method"), report.get("experts"))
    return out


def available_recipes() -> list[str]:
    return list(CATALOG)
