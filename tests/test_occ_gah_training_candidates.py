"""CPU checks for occupancy-conditioned GAH training candidates."""

import unittest
from pathlib import Path

import torch

from vlnce_baselines.waypoint_pred.occupancy import (
    fuse_occupancy_mask,
    normalize_probability_rows,
)


class OccupancyConditionedTrainingCandidatesTest(unittest.TestCase):
    def test_regional_rows_condition_probability_and_handle_empty_rows(self):
        rows = torch.tensor(
            [[0.0, 1.0, 3.0], [0.0, 0.0, 0.0], [float("nan"), -1.0, float("inf")]],
            dtype=torch.float64,
        )
        normalized = normalize_probability_rows(rows)
        expected = torch.tensor(
            [[0.0, 0.25, 0.75], [1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(normalized, expected)
        self.assertEqual(normalized.dtype, rows.dtype)

    def test_occ_penalty_changes_training_sector_probability(self):
        base = torch.full((1, 120, 12), 1.0 / 1440.0)
        mask = torch.zeros_like(base)
        mask[0, 0, 0] = -1.0
        fused = fuse_occupancy_mask(base, mask, delta=1.0e-4)
        sector_zero = torch.roll(fused, shifts=5, dims=1).reshape(1, 12, 10, 12)[0, 0]
        conditioned = normalize_probability_rows(sector_zero.reshape(1, -1))
        self.assertLess(conditioned[0, 5 * 12].item(), 1.0 / 120.0)
        self.assertGreater(conditioned[0, 5 * 12 + 1].item(), 1.0 / 120.0)
        torch.testing.assert_close(conditioned.sum(), torch.tensor(1.0))

    def test_value_map_training_uses_fused_map(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "vlnce_baselines/models/Policy_ViewSelection_ST.py"
        ).read_text()
        branch = source.split("elif mode == 'value_map':", 1)[1]
        training = branch.split("if in_train:", 1)[1].split("# for cand", 1)[0]
        self.assertIn("batch_x_norm[:,-HEATMAP_OFFSET:,:]", training)
        self.assertIn("normalize_probability_rows(way_heats_regional)", training)
        self.assertNotIn("F.softmax(way_heats_regional", training)

    def test_frozen_gah_runs_outside_bf16_and_numpy_receives_fp32(self):
        source_root = Path(__file__).resolve().parents[1] / "vlnce_baselines"
        trainer = (source_root / "ss_trainer_ST.py").read_text()
        candidate_branch = trainer.split("waypoint_mode = self.choose_mode()", 1)[1]
        candidate_branch = candidate_branch.split("wp_outputs = self.policy.net(", 1)[0]
        self.assertIn("with torch.no_grad(), autocast(enabled=False):", candidate_branch)
        self.assertIn("all_txt_embeds_vm = self.valuemap_predictor.net(", candidate_branch)
        self.assertIn("value_map, knowledge_map = self.get_value_map(", candidate_branch)

        model = (source_root / "models/booster/vilmodel_cmt.py").read_text()
        self.assertIn("original_matrix = map_logits.float().cpu().numpy()", model)
        self.assertNotIn("original_matrix = map_logits.to('cpu').numpy()", model)


if __name__ == "__main__":
    unittest.main()
