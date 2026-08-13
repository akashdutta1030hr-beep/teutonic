"""Per-GPU optimization catalog.

Each recipe is a distinct continued-pretraining personality. Diversity is
the point: model soups and TIES merging work best when experts sit in
different basins (Wortsman et al., Yadav et al.). Recipes cycle if there
are more GPUs than entries.
"""
from __future__ import annotations

from .config import Recipe

# Order is the default assignment for GPU 0, 1, 2, ...
CATALOG: dict[str, Recipe] = {
    # Fused AdamW + warmup-stable-decay + EMA. Strong baseline, soup-friendly.
    "adamw_ema": Recipe(
        name="adamw_ema",
        optimizer="adamw",
        lr=4e-5,
        weight_decay=0.1,
        schedule="wsd",
        clip=1.0,
        accum=8,
        ema_decay=0.999,
        fisher=True,
        cautious_wd=True,
    ),
    # Muon: Newton-Schulz orthogonalized momentum on matrices (Jordan / Kimi).
    # Typically wants a higher LR than AdamW. OrthoGrad keeps updates off-weight.
    "muon": Recipe(
        name="muon",
        optimizer="muon",
        lr=2e-4,
        weight_decay=0.1,
        schedule="wsd",
        clip=1.0,
        accum=8,
        orthograd=True,
        muon_ns_steps=5,
        seed_offset=1,
    ),
    # Lion: sign-momentum, one state buffer, more tokens/sec under memory pressure.
    "lion": Recipe(
        name="lion",
        optimizer="lion",
        lr=1e-4,
        weight_decay=0.1,
        betas=(0.9, 0.99),
        schedule="cosine",
        clip=1.0,
        accum=12,
        seed_offset=2,
    ),
    # Sophia-G: Gauss-Newton diagonal preconditioner. Second-order, cheap.
    "sophia": Recipe(
        name="sophia",
        optimizer="sophia",
        lr=6e-5,
        weight_decay=0.1,
        schedule="wsd",
        clip=1.0,
        accum=8,
        sophia_rho=0.04,
        fisher=True,
        seed_offset=3,
    ),
    # Schedule-Free AdamW (Defazio et al.). No LR decay; iterate averaging.
    "schedule_free": Recipe(
        name="schedule_free",
        optimizer="schedule_free",
        lr=8e-5,
        weight_decay=0.1,
        schedule="none",
        clip=1.0,
        accum=8,
        seed_offset=4,
    ),
    # SAM: sharpness-aware minimization → flatter minima that soup better.
    "sam_adamw": Recipe(
        name="sam_adamw",
        optimizer="sam_adamw",
        lr=3e-5,
        weight_decay=0.1,
        schedule="cosine",
        clip=1.0,
        accum=4,
        sam_rho=0.05,
        seed_offset=5,
    ),
    # DoRA: weight-decomposed LoRA. More steps per byte of VRAM, then bake-in.
    "dora": Recipe(
        name="dora",
        optimizer="adamw",
        lr=1e-4,
        weight_decay=0.0,
        schedule="cosine",
        clip=1.0,
        accum=16,
        lora_rank=64,
        dora=True,
        lora_alpha=128.0,
        seed_offset=6,
    ),
    # Adafactor + z-loss + light label smoothing. Factored states, extra stability.
    "adafactor_zloss": Recipe(
        name="adafactor_zloss",
        optimizer="adafactor",
        lr=5e-5,
        weight_decay=0.1,
        schedule="wsd",
        clip=1.0,
        accum=8,
        label_smoothing=0.03,
        z_loss=1e-4,
        state_dtype="bf16",
        layerwise_decay=0.95,
        seed_offset=7,
    ),
}

DEFAULT_ORDER = (
    "adamw_ema",
    "muon",
    "lion",
    "sophia",
    "schedule_free",
    "sam_adamw",
    "dora",
    "adafactor_zloss",
)


def resolve_recipes(names: list[str], n_gpus: int) -> list[Recipe]:
    """Pick `n_gpus` recipes, cycling the catalog and offsetting seeds."""
    if n_gpus <= 0:
        raise ValueError("need at least one GPU (or --toy on CPU)")
    order = names if names else list(DEFAULT_ORDER)
    unknown = [n for n in order if n not in CATALOG]
    if unknown:
        raise ValueError(f"unknown recipes {unknown}; known: {sorted(CATALOG)}")
    out: list[Recipe] = []
    for i in range(n_gpus):
        base = CATALOG[order[i % len(order)]]
        extra_cycle = i // len(order)
        rec = Recipe.from_dict(base.to_dict())
        rec.seed_offset = base.seed_offset + 17 * extra_cycle
        if extra_cycle:
            rec.lr *= 0.85 ** extra_cycle
            rec.name = f"{base.name}_c{extra_cycle}"
        out.append(rec)
    return out
