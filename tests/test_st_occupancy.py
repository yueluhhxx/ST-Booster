"""Geometry and probability checks for optional ST-Booster occupancy."""

import importlib.util
from pathlib import Path
import unittest

import torch


module_path = Path(__file__).resolve().parents[1] / "vlnce_baselines/waypoint_pred/occupancy.py"
spec = importlib.util.spec_from_file_location("st_occupancy", str(module_path))
occupancy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(occupancy)


def patches(fill=1.0):
    return [torch.full((1, 1, 360, 1), fill) for _ in range(4)]


class OccupancyTest(unittest.TestCase):
    def test_forward_and_panorama_heading_alignment(self):
        depth = patches()
        for patch_index, range_bin in enumerate((2, 4, 6, 8)):
            # The center of each 90-degree patch is at raw column 180.
            depth[patch_index][:, :, 180:192, :] = (range_bin * 0.25) / 3.0
        mask = occupancy.build_safe_occupancy_mask(depth)
        self.assertEqual(tuple(mask.shape), (1, 120, 12))
        for heading, range_bin in zip((0, 30, 60, 90), (2, 4, 6, 8)):
            torch.testing.assert_close(mask[0, heading, :range_bin], torch.zeros(range_bin))
            torch.testing.assert_close(mask[0, heading, range_bin:], -torch.ones(12 - range_bin))
        torch.testing.assert_close(mask[0, 1], torch.zeros(12))

    def test_max_range_free_and_missing_reading_unknown(self):
        depth = patches()
        depth[0][:, :, 180:192, :] = float("nan")
        mask = occupancy.build_safe_occupancy_mask(depth)
        torch.testing.assert_close(mask[0, 0], -torch.ones(12))
        torch.testing.assert_close(mask[0, 1:], torch.zeros(119, 12))

    def test_soft_fusion_and_empty_mask_fallback(self):
        probs = torch.tensor([[[0.6, 0.4]]])
        mask = torch.tensor([[[-1.0, 0.0]]])
        fused = occupancy.fuse_occupancy_mask(probs, mask, delta=0.1)
        torch.testing.assert_close(fused, torch.tensor([[[0.5 / 0.9, 0.4 / 0.9]]]))
        fallback = occupancy.fuse_occupancy_mask(
            torch.full((1, 2, 2), 0.25), -torch.ones(1, 2, 2), delta=1.0
        )
        torch.testing.assert_close(fallback, torch.full((1, 2, 2), 0.25))

    def test_bad_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            occupancy.build_safe_occupancy_mask(patches()[:3])
        with self.assertRaises(ValueError):
            occupancy.build_safe_occupancy_mask(patches(), heading_offset_bins=15)


if __name__ == "__main__":
    unittest.main()
