#!/usr/bin/env python3
"""CLI for heterogeneous multi-GPU continued pretraining.

Example::

    python -m train \\
        --king /tmp/teutonic/miner/king \\
        --output /tmp/teutonic/miner/challenger \\
        --data /data/npy_shards \\
        --steps 1000 --seq-len 2048 --batch-size 1 \\
        --gpus 0,1,2,3,4,5,6,7 --merge auto

    python -m train --toy --steps 8 --output /tmp/teutonic-toy-out
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import TrainConfig
from .launcher import available_recipes, launch
from .recipes import DEFAULT_ORDER


def _parse_gpus(raw: str | None) -> list[int]:
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip() != ""]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Train one expert per GPU with a different optimizer "
            "(Muon / Lion / Sophia / Schedule-Free / SAM / DoRA / Adafactor / AdamW-EMA) "
            "then merge with DARE-TIES / soup / Fisher / SLERP."
        )
    )
    p.add_argument("--king", default="", help="Local king checkpoint directory")
    p.add_argument("--output", default="", help="Challenger output directory")
    p.add_argument("--data", default="", help="Directory of uint32 .npy token shards")
    p.add_argument("--work-dir", default="", help="Scratch dir for per-GPU experts")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--vocab-size", type=int, default=0)
    p.add_argument("--gpus", default="", help="Comma-separated GPU ids (default: all)")
    p.add_argument(
        "--recipes",
        default="",
        help=f"Comma-separated recipe names. Default cycle: {','.join(DEFAULT_ORDER)}",
    )
    p.add_argument(
        "--merge",
        default="auto",
        choices=["auto", "dare-ties", "ties", "dare", "soup", "fisher", "slerp"],
    )
    p.add_argument("--ties-density", type=float, default=0.2)
    p.add_argument("--dare-drop", type=float, default=0.5)
    p.add_argument("--max-shard-gb", type=float, default=4.0)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (may fail on FLA)")
    p.add_argument("--toy", action="store_true", help="Tiny model path to validate the pipeline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--list-recipes", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.list_recipes:
        for name in available_recipes():
            print(name)
        return 0
    if not args.output:
        print("--output is required", file=sys.stderr)
        return 2
    if not args.toy and not args.king:
        print("--king is required unless --toy", file=sys.stderr)
        return 2
    if not args.toy and not args.data:
        print("--data (uint32 .npy shard dir) is required unless --toy", file=sys.stderr)
        return 2
    if args.toy and not args.king:
        king_dir = Path(args.output).parent / "toy-king"
        from .toy import TinyCausalLM

        TinyCausalLM().save_pretrained(king_dir)
        args.king = str(king_dir)

    recipes = [x.strip() for x in args.recipes.split(",") if x.strip()]
    cfg = TrainConfig(
        king=args.king,
        output=args.output,
        data=args.data,
        work_dir=args.work_dir,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        vocab_size=args.vocab_size,
        gpus=_parse_gpus(args.gpus),
        recipes=recipes,
        merge=args.merge,
        ties_density=args.ties_density,
        dare_drop=args.dare_drop,
        max_shard_gb=args.max_shard_gb,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        compile=args.compile,
        toy=args.toy,
        seed=args.seed,
        log_every=args.log_every,
    )
    launch(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
