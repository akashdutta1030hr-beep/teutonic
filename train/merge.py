"""Streaming model merge: DARE, TIES, soup, Fisher, SLERP.

Experts are never fully materialized. Each parameter is loaded from every
expert (and the king), merged on CPU in chunks, and written into output
shards. That keeps peak RAM near `n_experts * chunk` rather than
`n_experts * model_size`.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
import struct
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors.torch import save_file

_ST_NBYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}

log = logging.getLogger("train.merge")

SKIP_SUBSTR = ("inv_freq", "_cos_cached", "_sin_cached", "cos_cached", "sin_cached")
CHUNK = 8_388_608  # 8M elements ≈ 256 MiB for 8 fp32 experts
FLOATS = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _read_safetensors_header(path: Path) -> dict[str, dict]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    header.pop("__metadata__", None)
    return header


class SafetensorIndex:
    """key → file map over a HF-style checkpoint directory."""

    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        self.map: dict[str, Path] = {}
        self.nbytes: dict[str, int] = {}
        index = self.dir / "model.safetensors.index.json"
        files: list[Path]
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
            files = []
            for key, fname in weight_map.items():
                self.map[key] = self.dir / fname
            files = sorted(set(self.map.values()))
        else:
            files = sorted(self.dir.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"no safetensors in {self.dir}")
        for path in files:
            header = _read_safetensors_header(path)
            for key, meta in header.items():
                self.map[key] = path
                shape = meta.get("shape") or []
                dt = meta.get("dtype", "F32")
                n = 1
                for d in shape:
                    n *= int(d)
                self.nbytes[key] = n * _ST_NBYTES.get(dt, 2)

    def keys(self) -> list[str]:
        return list(self.map)

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        path = self.map[key]
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            return fh.get_tensor(key)


def _mergeable(name: str, dtype: torch.dtype) -> bool:
    if dtype not in FLOATS:
        return False
    n = name.lower()
    return not any(s in n for s in SKIP_SUBSTR)


def _softmax(xs: list[float], temp: float = 0.05) -> list[float]:
    m = min(xs)
    exps = [math.exp(-(x - m) / max(temp, 1e-6)) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def load_expert_metrics(expert_dir: Path) -> dict[str, Any]:
    path = expert_dir / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_fisher(expert_dir: Path) -> dict[str, float]:
    path = expert_dir / "fisher.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def select_experts(
    expert_dirs: list[Path],
) -> tuple[list[Path], list[float], list[dict[str, Any]]]:
    """Drop collapsed runs; weight survivors by softmax(-val_loss)."""
    metrics = [load_expert_metrics(d) for d in expert_dirs]
    vals = []
    for m in metrics:
        v = m.get("val_loss")
        if v is None:
            v = m.get("train_loss")
        vals.append(float(v) if v is not None else None)
    present = [v for v in vals if v is not None]
    if not present:
        weights = [1.0 / len(expert_dirs)] * len(expert_dirs)
        return expert_dirs, weights, metrics
    best = min(present)
    keep_idx = [i for i, v in enumerate(vals) if v is not None and v <= best + 0.20]
    if not keep_idx:
        keep_idx = list(range(len(expert_dirs)))
    kept_dirs = [expert_dirs[i] for i in keep_idx]
    kept_vals = [vals[i] if vals[i] is not None else best for i in keep_idx]
    weights = _softmax(kept_vals)
    kept_metrics = [metrics[i] for i in keep_idx]
    log.info(
        "keeping %d/%d experts (best val=%.4f) weights=%s",
        len(kept_dirs), len(expert_dirs), best,
        {Path(d).name: f"{w:.3f}" for d, w in zip(kept_dirs, weights)},
    )
    return kept_dirs, weights, kept_metrics


def _chunk_slices(n: int, chunk: int = CHUNK) -> Iterator[tuple[int, int]]:
    for start in range(0, n, chunk):
        yield start, min(start + chunk, n)


def dare_mask(n: int, drop: float, generator: torch.Generator) -> torch.Tensor:
    keep = 1.0 - drop
    mask = torch.bernoulli(torch.full((n,), keep), generator=generator)
    return mask / keep


def soup_chunk(deltas: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    acc = torch.zeros_like(deltas[0])
    for d, w in zip(deltas, weights):
        acc.add_(d, alpha=w)
    return acc


def ties_chunk(deltas: list[torch.Tensor], weights: list[float], density: float) -> torch.Tensor:
    """Trim / elect-sign / disjoint-merge on a 1-D chunk."""
    stacked = torch.stack(deltas)  # E, C
    e, n = stacked.shape
    k = max(1, int(round(density * n)))
    absd = stacked.abs()
    if k >= n:
        trimmed = stacked
    else:
        # kthvalue is 1-indexed; keep values >= k-th largest
        thresh = torch.kthvalue(absd, n - k + 1, dim=1).values.unsqueeze(1)
        trimmed = torch.where(absd >= thresh, stacked, torch.zeros_like(stacked))
    w = torch.tensor(weights, dtype=stacked.dtype).unsqueeze(1)
    elected = (trimmed.sign() * w).sum(0).sign()
    elected = torch.where(elected == 0, torch.ones_like(elected), elected)
    agreed = torch.where(trimmed.sign() == elected.unsqueeze(0), trimmed, torch.zeros_like(trimmed))
    numer = (agreed * w).sum(0)
    denom = ((agreed != 0).to(stacked.dtype) * w).sum(0).clamp_min(1e-8)
    return numer / denom


def slerp_pair(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-8) -> torch.Tensor:
    a_flat, b_flat = a.reshape(-1).float(), b.reshape(-1).float()
    na = torch.linalg.vector_norm(a_flat).clamp_min(eps)
    nb = torch.linalg.vector_norm(b_flat).clamp_min(eps)
    a_n, b_n = a_flat / na, b_flat / nb
    dot = torch.dot(a_n, b_n).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    if float(omega) < 1e-4:
        out = torch.lerp(a_flat, b_flat, t)
    else:
        so = torch.sin(omega)
        out = (torch.sin((1 - t) * omega) * a_flat + torch.sin(t * omega) * b_flat) / so
    return out.reshape_as(a).to(dtype=a.dtype)


def merge_tensor(
    king: torch.Tensor,
    experts: list[torch.Tensor],
    weights: list[float],
    method: str,
    density: float,
    dare_drop: float,
    generator: torch.Generator,
    fisher_w: list[float] | None = None,
) -> torch.Tensor:
    """Merge one parameter. `experts[i]` is the trained tensor (not a delta)."""
    if not experts:
        return king
    dtype = king.dtype
    k_flat = king.float().reshape(-1)
    n = k_flat.numel()
    out = torch.empty_like(k_flat)
    use_fisher = method == "fisher" and fisher_w is not None and sum(fisher_w) > 0
    w = list(fisher_w) if use_fisher else list(weights)
    if use_fisher:
        s = sum(w) or 1.0
        w = [x / s for x in w]

    if method == "slerp":
        acc = experts[0].float()
        mass = weights[0] if weights else 1.0
        for tensor, wi in zip(experts[1:], weights[1:]):
            mass += wi
            acc = slerp_pair(acc, tensor.float(), wi / max(mass, 1e-8))
        return acc.to(dtype=dtype)

    for start, end in _chunk_slices(n):
        k_c = k_flat[start:end]
        deltas = [ex.float().reshape(-1)[start:end] - k_c for ex in experts]
        if method in {"dare", "dare-ties"} and dare_drop > 0:
            deltas = [d * dare_mask(end - start, dare_drop, generator) for d in deltas]
        if method in {"ties", "dare-ties"}:
            merged_delta = ties_chunk(deltas, w, density)
        elif method in {"soup", "dare", "fisher", "auto"}:
            merged_delta = soup_chunk(deltas, w)
        else:
            merged_delta = soup_chunk(deltas, w)
        out[start:end] = k_c + merged_delta
    return out.reshape(king.shape).to(dtype=dtype)


def _shard_plan(index: SafetensorIndex, max_bytes: int) -> list[list[str]]:
    shards: list[list[str]] = [[]]
    size = 0
    for key in index.keys():
        nbytes = index.nbytes.get(key, 0)
        if shards[-1] and size + nbytes > max_bytes:
            shards.append([])
            size = 0
        shards[-1].append(key)
        size += nbytes
    return shards


def _copy_sidecars(src: Path, dst: Path) -> None:
    skip = {".safetensors", ".bin", ".pt", ".pth", ".ckpt"}
    for path in src.iterdir():
        if not path.is_file():
            continue
        if path.suffix in skip or path.name.endswith(".index.json"):
            continue
        shutil.copy2(path, dst / path.name)


def merge_experts(
    king_dir: str | Path,
    expert_dirs: list[str | Path],
    output_dir: str | Path,
    method: str = "auto",
    ties_density: float = 0.2,
    dare_drop: float = 0.5,
    max_shard_gb: float = 4.0,
    seed: int = 42,
) -> dict[str, Any]:
    king_dir = Path(king_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d) for d in expert_dirs]
    if not dirs:
        raise ValueError("no expert checkpoints to merge")

    kept, weights, metrics = select_experts(dirs)
    if method == "auto":
        method = "dare-ties" if len(kept) > 1 else "soup"
        log.info("auto merge selected method=%s", method)

    king_idx = SafetensorIndex(king_dir)
    expert_idx = [SafetensorIndex(d) for d in kept]
    fishers = [load_fisher(d) for d in kept]
    gen = torch.Generator()
    gen.manual_seed(seed)

    max_bytes = int(max_shard_gb * 1024**3)
    plan = _shard_plan(king_idx, max_bytes)
    n_shards = len(plan)
    weight_map: dict[str, str] = {}
    merged_keys = 0
    copied_keys = 0

    for shard_i, keys in enumerate(plan, start=1):
        shard: dict[str, torch.Tensor] = {}
        fname = f"model-{shard_i:05d}-of-{n_shards:05d}.safetensors" if n_shards > 1 else "model.safetensors"
        for key in keys:
            king_t = king_idx.get(key)
            if not _mergeable(key, king_t.dtype):
                shard[key] = king_t
                copied_keys += 1
                continue
            experts = []
            missing = False
            for idx in expert_idx:
                if key not in idx.map:
                    missing = True
                    break
                experts.append(idx.get(key))
            if missing or not experts:
                shard[key] = king_t
                copied_keys += 1
                continue
            fw = [f.get(key, 0.0) for f in fishers] if method == "fisher" else None
            shard[key] = merge_tensor(
                king_t, experts, weights, method, ties_density, dare_drop, gen, fw,
            )
            merged_keys += 1
            del experts, king_t
        save_file(shard, str(output / fname))
        for key in keys:
            weight_map[key] = fname
        log.info("wrote %s (%d tensors)", fname, len(shard))
        del shard

    if n_shards > 1:
        index = {
            "metadata": {"total_size": sum(1 for _ in weight_map)},
            "weight_map": weight_map,
        }
        (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    _copy_sidecars(king_dir, output)
    report = {
        "method": method,
        "ties_density": ties_density,
        "dare_drop": dare_drop,
        "experts": [str(d) for d in kept],
        "weights": weights,
        "metrics": metrics,
        "merged_keys": merged_keys,
        "copied_keys": copied_keys,
        "shards": n_shards,
    }
    (output / "merge_report.json").write_text(json.dumps(report, indent=2))
    log.info(
        "merge complete method=%s merged=%d copied=%d → %s",
        method, merged_keys, copied_keys, output,
    )
    return report
