from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from train.merge import (
    dare_mask,
    merge_experts,
    merge_tensor,
    slerp_pair,
    soup_chunk,
    ties_chunk,
)
from train.optim import Lion, Muon, SophiaG, newton_schulz5
from train.recipes import resolve_recipes
from train.toy import TinyCausalLM


class NewtonSchulzTests(unittest.TestCase):
    def test_orthogonalizes_wide_matrix(self):
        torch.manual_seed(0)
        g = torch.randn(48, 16)
        q = newton_schulz5(g, steps=5).float()
        self.assertEqual(tuple(q.shape), (48, 16))
        self.assertTrue(torch.isfinite(q).all())
        s_in = torch.linalg.svdvals(g.float())
        s_out = torch.linalg.svdvals(q)
        # Polar-like: singular values should cluster nearer to 1 than the raw grad.
        in_spread = float((s_in / s_in.max() - 1).abs().mean())
        out_spread = float((s_out - 1).abs().mean())
        self.assertLess(out_spread, in_spread)
        self.assertGreater(float(s_out.min()), 0.2)
        self.assertLess(float(s_out.max()), 2.0)


class MergeMathTests(unittest.TestCase):
    def test_soup_is_weighted_average_of_deltas(self):
        d0 = torch.tensor([2.0, 0.0, 2.0])
        d1 = torch.tensor([0.0, 2.0, 2.0])
        merged = soup_chunk([d0, d1], [0.5, 0.5])
        self.assertTrue(torch.allclose(merged, torch.tensor([1.0, 1.0, 2.0])))

    def test_ties_elects_majority_sign(self):
        # Two experts agree positive on dim0; dim1 is conflict-trimmed by density=1.
        d0 = torch.tensor([1.0, -0.1, 0.5])
        d1 = torch.tensor([1.0, 0.1, 0.5])
        d2 = torch.tensor([1.0, 0.0, -0.5])
        merged = ties_chunk([d0, d1, d2], [1 / 3, 1 / 3, 1 / 3], density=1.0)
        self.assertGreater(float(merged[0]), 0.5)
        # elected sign on last dim is + (two vs one), so the negative expert is dropped
        self.assertGreater(float(merged[2]), 0.0)

    def test_dare_mask_mean_near_one(self):
        gen = torch.Generator().manual_seed(1)
        mask = dare_mask(50_000, drop=0.5, generator=gen)
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=0.05)

    def test_slerp_endpoints(self):
        a = torch.tensor([1.0, 0.0, 0.0])
        b = torch.tensor([0.0, 1.0, 0.0])
        self.assertTrue(torch.allclose(slerp_pair(a, b, 0.0), a, atol=1e-5))
        self.assertTrue(torch.allclose(slerp_pair(a, b, 1.0), b, atol=1e-5))

    def test_merge_tensor_soup_matches_manual(self):
        king = torch.ones(4)
        e0 = torch.tensor([2.0, 1.0, 1.0, 3.0])
        e1 = torch.tensor([0.0, 1.0, 3.0, 1.0])
        gen = torch.Generator().manual_seed(0)
        out = merge_tensor(king, [e0, e1], [0.5, 0.5], "soup", 0.2, 0.0, gen)
        expected = 0.5 * (e0 + e1)
        self.assertTrue(torch.allclose(out, expected))


class OptimizerSmokeTests(unittest.TestCase):
    def test_lion_and_sophia_step(self):
        p = torch.nn.Parameter(torch.randn(8, 8))
        p.grad = torch.randn_like(p)
        Lion([p], lr=1e-3).step()
        self.assertTrue(torch.isfinite(p).all())

        p2 = torch.nn.Parameter(torch.randn(8, 8))
        p2.grad = torch.randn_like(p2)
        SophiaG([p2], lr=1e-3).step()
        self.assertTrue(torch.isfinite(p2).all())

    def test_muon_steps_matrix_and_vector(self):
        linear = torch.nn.Linear(64, 64)
        bias = torch.nn.Parameter(torch.zeros(4))
        for p in list(linear.parameters()) + [bias]:
            p.grad = torch.randn_like(p)
        opt = Muon([("w", linear.weight), ("b", bias)], lr=1e-3)
        opt.step()
        self.assertTrue(torch.isfinite(linear.weight).all())


class RecipeTests(unittest.TestCase):
    def test_cycles_and_offsets_seeds(self):
        recs = resolve_recipes([], 10)
        self.assertEqual(len(recs), 10)
        self.assertEqual(recs[0].name, "adamw_ema")
        self.assertEqual(recs[8].name, "adamw_ema_c1")
        self.assertNotEqual(recs[0].seed_offset, recs[8].seed_offset)


class EndToEndToyTests(unittest.TestCase):
    def test_two_expert_soup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            king = TinyCausalLM()
            king_dir = root / "king"
            king.save_pretrained(king_dir)
            e0 = TinyCausalLM()
            e0.load_state_dict(king.state_dict())
            with torch.no_grad():
                for p in e0.parameters():
                    p.add_(0.05)
            e1 = TinyCausalLM()
            e1.load_state_dict(king.state_dict())
            with torch.no_grad():
                for p in e1.parameters():
                    p.add_(-0.05)
            d0, d1 = root / "e0", root / "e1"
            e0.save_pretrained(d0)
            e1.save_pretrained(d1)
            (d0 / "metrics.json").write_text('{"val_loss": 1.0}')
            (d1 / "metrics.json").write_text('{"val_loss": 1.0}')
            out = root / "merged"
            report = merge_experts(king_dir, [d0, d1], out, method="soup", dare_drop=0.0)
            self.assertEqual(report["merged_keys"] + report["copied_keys"], len(king.state_dict()))
            merged = TinyCausalLM.from_pretrained(out)
            king_sd = king.state_dict()
            for name, tensor in merged.state_dict().items():
                if tensor.is_floating_point():
                    self.assertTrue(
                        torch.allclose(tensor, king_sd[name], atol=1e-4), name
                    )


if __name__ == "__main__":
    unittest.main()
