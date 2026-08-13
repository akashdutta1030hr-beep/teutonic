from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from train.config import TrainConfig
from train.launcher import launch


class ToyPipelineTests(unittest.TestCase):
    def test_cpu_two_recipe_train_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = TrainConfig(
                king="",
                output=str(root / "challenger"),
                work_dir=str(root / "work"),
                steps=3,
                seq_len=16,
                batch_size=2,
                eval_every=2,
                eval_batches=1,
                recipes=["adamw_ema", "lion"],
                merge="soup",
                toy=True,
                seed=0,
                log_every=1,
                gradient_checkpointing=False,
            )
            from train.toy import TinyCausalLM

            king_dir = root / "king"
            TinyCausalLM().save_pretrained(king_dir)
            cfg.king = str(king_dir)
            out = launch(cfg)
            self.assertTrue((out / "model.safetensors").exists() or list(out.glob("model-*.safetensors")))
            self.assertTrue((out / "config.json").exists())
            self.assertTrue((out / "merge_report.json").exists())
            experts = list((root / "work" / "experts").glob("gpu*"))
            self.assertEqual(len(experts), 2)


if __name__ == "__main__":
    unittest.main()
