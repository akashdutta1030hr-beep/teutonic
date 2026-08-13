"""Dataclasses for the heterogeneous trainer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class Recipe:
    """One GPU's training personality.

    `optimizer` is one of: adamw, muon, lion, sophia, schedule_free,
    adafactor, sam_adamw.
    """

    name: str
    optimizer: str = "adamw"
    lr: float = 5e-5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_frac: float = 0.05
    schedule: str = "wsd"  # wsd | cosine | constant | none
    clip: float = 1.0
    accum: int = 8
    seq_len: int | None = None
    label_smoothing: float = 0.0
    z_loss: float = 0.0
    orthograd: bool = False
    cautious_wd: bool = False
    lora_rank: int = 0
    dora: bool = False
    lora_alpha: float = 16.0
    layerwise_decay: float = 1.0
    state_dtype: str = "fp32"  # fp32 | bf16
    fisher: bool = False
    ema_decay: float = 0.0
    muon_ns_steps: int = 5
    sophia_rho: float = 0.04
    sam_rho: float = 0.05
    seed_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Recipe":
        valid = {f.name for f in fields(cls)}
        betas = data.get("betas")
        if isinstance(betas, list):
            data = {**data, "betas": tuple(betas)}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class TrainConfig:
    king: str
    output: str
    data: str = ""
    work_dir: str = ""
    steps: int = 500
    seq_len: int = 2048
    batch_size: int = 1
    eval_every: int = 50
    eval_batches: int = 4
    vocab_size: int = 0
    gpus: list[int] = field(default_factory=list)
    recipes: list[str] = field(default_factory=list)
    merge: str = "auto"  # auto | dare-ties | ties | dare | soup | fisher | slerp
    ties_density: float = 0.2
    dare_drop: float = 0.5
    max_shard_gb: float = 4.0
    gradient_checkpointing: bool = True
    compile: bool = False
    cpu_offload_optimizer: bool = False
    num_workers: int = 2
    toy: bool = False
    seed: int = 42
    log_every: int = 10

    def resolved_work_dir(self) -> Path:
        if self.work_dir:
            return Path(self.work_dir)
        return Path(self.output).parent / "train-work"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
