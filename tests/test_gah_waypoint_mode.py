"""Check both GAH waypoint paths without importing Habitat or the simulator."""

import ast
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch


POLICY = Path(__file__).resolve().parents[1] / "vlnce_baselines/models/Policy_ViewSelection_ST.py"
FUNCTIONS = {
    "_gah_waypoint_mode",
    "_fuse_gah_waypoint_maps",
    "_normalize_gah_waypoint_map",
}
tree = ast.parse(POLICY.read_text())
selected = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
]
assert {node.name for node in selected} == FUNCTIONS
namespace = {"os": os, "torch": torch, "math": math}
exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
             str(POLICY), "exec"), namespace)


class GahWaypointModeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.values = torch.randn(2, 120, 12)
        self.knowledge = torch.softmax(
            torch.randn(2, 120 * 12), dim=1
        ).reshape(2, 120, 12)
        self.weight = 0.21

    def test_default_additive_matches_current_fusion_and_normalization(self):
        with patch.dict(os.environ, {}, clear=True):
            mode = namespace["_gah_waypoint_mode"]()
        self.assertEqual(mode, "additive")
        fused = namespace["_fuse_gah_waypoint_maps"](
            self.values, self.knowledge, self.weight, mode
        )
        expected_fused = self.knowledge + self.weight * self.values
        torch.testing.assert_close(fused, expected_fused)
        actual = namespace["_normalize_gah_waypoint_map"](fused, mode)
        expected = expected_fused.clamp_min(0)
        expected = expected / expected.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.shape, (2, 120, 12))
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.sum(dim=(1, 2)), torch.ones(2))

    def test_legacy_softmax_matches_author_head_formula(self):
        with patch.dict(os.environ, {"ST_GAH_WAYPOINT_MODE": "legacy_softmax"}):
            mode = namespace["_gah_waypoint_mode"]()
        fused = namespace["_fuse_gah_waypoint_maps"](
            self.values, self.knowledge, self.weight, mode
        )
        expected_fused = self.weight * self.values + (1. - self.weight) * self.knowledge
        torch.testing.assert_close(fused, expected_fused)
        actual = namespace["_normalize_gah_waypoint_map"](fused, mode)
        expected = torch.softmax(expected_fused.reshape(2, 120 * 12), dim=1)
        expected = expected.reshape(2, 120, 12)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.shape, (2, 120, 12))
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.sum(dim=(1, 2)), torch.ones(2))

    def test_modes_are_distinct_and_invalid_setting_fails(self):
        additive = namespace["_normalize_gah_waypoint_map"](
            namespace["_fuse_gah_waypoint_maps"](
                self.values, self.knowledge, self.weight, "additive"
            ), "additive"
        )
        legacy = namespace["_normalize_gah_waypoint_map"](
            namespace["_fuse_gah_waypoint_maps"](
                self.values, self.knowledge, self.weight, "legacy_softmax"
            ), "legacy_softmax"
        )
        self.assertFalse(torch.allclose(additive, legacy))
        with patch.dict(os.environ, {"ST_GAH_WAYPOINT_MODE": "softmax"}):
            with self.assertRaisesRegex(ValueError, "ST_GAH_WAYPOINT_MODE"):
                namespace["_gah_waypoint_mode"]()

    def test_normalized_mix_is_scale_invariant_and_uses_gah(self):
        prior = torch.tensor([[[0.45, 0.40], [0.10, 0.05]]])
        guidance = torch.tensor([[[0.0, 10.0], [0.0, 0.0]]])
        fuse = namespace["_fuse_gah_waypoint_maps"]
        mixed = fuse(guidance, prior, 0.2, "normalized_mix")
        torch.testing.assert_close(
            mixed, fuse(100 * guidance, prior, 0.2, "normalized_mix")
        )
        torch.testing.assert_close(mixed.sum(), torch.tensor(1.0))
        self.assertGreater(mixed[0, 0, 1].item(), mixed[0, 0, 0].item())
        torch.testing.assert_close(
            fuse(torch.zeros_like(guidance), prior, 0.4, "normalized_mix"),
            prior,
        )
        with self.assertRaisesRegex(ValueError, "GAH_WEIGHT"):
            fuse(guidance, prior, 1.1, "normalized_mix")

    def test_bounded_prior_limits_gah_influence(self):
        prior = torch.tensor([[[0.45, 0.40], [0.10, 0.05]]])
        guidance = torch.tensor([[[0.0, 10.0], [0.0, 0.0]]])
        fuse = namespace["_fuse_gah_waypoint_maps"]
        weighted = fuse(guidance, prior, 0.2, "bounded_prior")
        torch.testing.assert_close(
            weighted, fuse(100 * guidance, prior, 0.2, "bounded_prior")
        )
        torch.testing.assert_close(
            weighted, torch.tensor([[[0.45, 0.48], [0.10, 0.05]]])
        )
        self.assertGreater(weighted[0, 0, 1].item(), weighted[0, 0, 0].item())
        torch.testing.assert_close(
            fuse(torch.zeros_like(guidance), prior, 0.2, "bounded_prior"),
            prior,
        )
        with self.assertRaisesRegex(ValueError, "GAH_WEIGHT"):
            fuse(guidance, prior, float("inf"), "bounded_prior")

    def test_agreement_gate_uses_only_aligned_gah_evidence(self):
        prior = torch.tensor([[[0.7, 0.1], [0.1, 0.1]]])
        aligned = torch.tensor([[[10.0, 0.0], [0.0, 0.0]]])
        opposed = torch.tensor([[[0.0, 10.0], [0.0, 0.0]]])
        fuse = namespace["_fuse_gah_waypoint_maps"]
        with patch.dict(os.environ, {"ST_GAH_AGREEMENT_MIN": "0.5"}):
            boosted = fuse(aligned, prior, 1.0, "agreement_gate")
            torch.testing.assert_close(boosted, torch.tensor([[[1.4, 0.1], [0.1, 0.1]]]))
            torch.testing.assert_close(
                boosted, fuse(100*aligned, prior, 1.0, "agreement_gate")
            )
            torch.testing.assert_close(fuse(opposed, prior, 1.0, "agreement_gate"), prior)
            flat = torch.full_like(prior, 0.25)
            torch.testing.assert_close(fuse(aligned, flat, 1.0, "agreement_gate"), flat)
            torch.testing.assert_close(fuse(torch.zeros_like(aligned), prior, 1.0,
                                            "agreement_gate"), prior)
        with patch.dict(os.environ, {"ST_GAH_AGREEMENT_MIN": "nan"}):
            with self.assertRaisesRegex(ValueError, "ST_GAH_AGREEMENT_MIN"):
                fuse(aligned, prior, 1.0, "agreement_gate")
        with self.assertRaisesRegex(ValueError, "GAH_WEIGHT"):
            fuse(aligned, prior, -1.0, "agreement_gate")


if __name__ == "__main__":
    unittest.main()
