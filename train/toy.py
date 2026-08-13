"""Tiny causal LM used by `--toy` to exercise the full train→merge path."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.config = {
            "model_type": "tiny-causal",
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "num_hidden_layers": n_layers,
            "architectures": ["TinyCausalLM"],
        }

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_kw):
        x = self.embed(input_ids)
        for block in self.blocks:
            x = x + block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.reshape(-1, self.vocab_size).float(),
                shift_labels.reshape(-1),
            )
        return type("Out", (), {"loss": loss, "logits": logits})()

    def save_pretrained(self, out_dir: str | Path, **_kw) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(out / "model.safetensors"))
        (out / "config.json").write_text(json.dumps(self.config, indent=2))

    @classmethod
    def from_pretrained(cls, path: str | Path, **_kw) -> "TinyCausalLM":
        from safetensors.torch import load_file

        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        model = cls(
            vocab_size=cfg["vocab_size"],
            hidden=cfg["hidden_size"],
            n_layers=cfg["num_hidden_layers"],
        )
        sd = load_file(str(path / "model.safetensors"))
        model.load_state_dict(sd)
        return model
