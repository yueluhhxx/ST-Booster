"""Exercise geometric and failure cases of reachable GAH peak selection."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from vlnce_baselines.models.booster.gah_peaks import select_reachable_gah_peaks


SOURCE = Path(__file__).resolve().parents[1] / "vlnce_baselines/models/booster/vilmodel_cmt.py"
TREE = ast.parse(SOURCE.read_text())
MODE_FUNCTION = next(
    node for node in TREE.body
    if isinstance(node, ast.FunctionDef) and node.name == "_gah_peak_mode"
)
MODEL_CLASS = next(
    node for node in TREE.body
    if isinstance(node, ast.ClassDef) and node.name == "GlocalTextPathNavCMT"
)
HEATMAP_METHOD = next(
    node for node in MODEL_CLASS.body
    if isinstance(node, ast.FunctionDef) and node.name == "get_heatmap"
)
NAMESPACE = {"os": os, "np": np, "gaussian_filter": gaussian_filter}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[MODE_FUNCTION, HEATMAP_METHOD], type_ignores=[]
)), str(SOURCE), "exec"), NAMESPACE)


class ReachableGahPeaksTest(unittest.TestCase):
    def test_restricts_to_reachable_disk_and_separates_nearby_peaks(self):
        heatmap = np.full((1, 55, 55), -100.0, dtype=np.float32)
        heatmap[0, 27, 52] = 100.0  # 5 m, outside a 3 m waypoint action.
        heatmap[0, 27, 27] = 99.0  # Current pose, below the 0.25 m minimum.
        heatmap[0, 27, 32] = 20.0
        heatmap[0, 27, 33] = 19.0  # Too close to the strongest peak.
        heatmap[0, 32, 27] = 18.0
        heatmap[0, 27, 22] = 17.0

        coords, scores, valid = select_reachable_gah_peaks(heatmap)
        np.testing.assert_array_equal(coords[0], [[27, 32], [32, 27], [27, 22]])
        np.testing.assert_array_equal(scores[0], [20.0, 18.0, 17.0])
        np.testing.assert_array_equal(valid[0], [True, True, True])

    def test_relaxes_separation_for_sparse_finite_reachable_pixels(self):
        heatmap = np.full((1, 55, 55), np.nan, dtype=np.float32)
        heatmap[0, 27, 32] = 3.0
        heatmap[0, 27, 33] = 2.0
        heatmap[0, 27, 34] = 1.0
        coords, scores, valid = select_reachable_gah_peaks(heatmap)
        np.testing.assert_array_equal(coords[0], [[27, 32], [27, 33], [27, 34]])
        np.testing.assert_array_equal(scores[0], [3.0, 2.0, 1.0])
        self.assertTrue(valid.all())

    def test_empty_and_single_peak_have_explicit_invalid_slots(self):
        heatmaps = np.full((2, 55, 55), -np.inf, dtype=np.float32)
        heatmaps[0, 27, 32] = 2.0
        coords, scores, valid = select_reachable_gah_peaks(heatmaps)
        np.testing.assert_array_equal(valid, [[True, False, False], [False, False, False]])
        np.testing.assert_array_equal(coords[0], [[27, 32], [27, 27], [27, 27]])
        np.testing.assert_array_equal(coords[1], [[27, 27]] * 3)
        self.assertEqual(scores[0, 0], 2.0)
        self.assertTrue(np.isneginf(scores[~valid]).all())

    def test_equal_logits_use_row_major_tie_break(self):
        heatmap = np.full((1, 55, 55), -np.inf, dtype=np.float32)
        heatmap[0, 22, 27] = 1.0
        heatmap[0, 27, 22] = 1.0
        heatmap[0, 27, 32] = 1.0
        first = select_reachable_gah_peaks(heatmap)
        second = select_reachable_gah_peaks(heatmap)
        np.testing.assert_array_equal(first[0][0], [[22, 27], [27, 22], [27, 32]])
        np.testing.assert_array_equal(first[0], second[0])

    def test_nms_mode_keeps_far_direction_and_reachable_mode_excludes_it(self):
        heatmap = np.full((1, 55, 55), -100.0, dtype=np.float32)
        heatmap[0, 27, 52] = 30.0  # 5 m; nms projects this bearing to 3 m.
        heatmap[0, 27, 32] = 20.0
        wide, _, _ = select_reachable_gah_peaks(
            heatmap, min_radius_m=0, max_radius_m=11
        )
        reachable, _, _ = select_reachable_gah_peaks(heatmap)
        np.testing.assert_array_equal(wide[0, 0], [27, 52])
        np.testing.assert_array_equal(reachable[0, 0], [27, 32])

    def test_rejects_invalid_inputs(self):
        heatmap = np.ones((1, 55, 55), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "odd_square"):
            select_reachable_gah_peaks(np.ones((1, 54, 55)))
        with self.assertRaisesRegex(ValueError, "top_k"):
            select_reachable_gah_peaks(heatmap, top_k=0)
        with self.assertRaisesRegex(ValueError, "reachability"):
            select_reachable_gah_peaks(heatmap, min_radius_m=3.1)
        with self.assertRaisesRegex(ValueError, "finite"):
            select_reachable_gah_peaks(heatmap, min_separation_m=np.nan)


class GahPeakIntegrationTest(unittest.TestCase):
    def test_mode_defaults_to_exact_legacy_path_and_rejects_unknown_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(NAMESPACE["_gah_peak_mode"](), "legacy")
        for mode in ("nms", "reachable_nms"):
            with patch.dict(os.environ, {"ST_GAH_PEAK_MODE": mode}):
                self.assertEqual(NAMESPACE["_gah_peak_mode"](), mode)
        with patch.dict(os.environ, {"ST_GAH_PEAK_MODE": "invalid"}):
            with self.assertRaisesRegex(ValueError, "ST_GAH_PEAK_MODE"):
                NAMESPACE["_gah_peak_mode"]()

    def test_empty_peak_mask_has_zero_gah_and_no_nan(self):
        fake_model = SimpleNamespace(batch_size=2)
        angle = np.zeros((2, 3), dtype=np.int64)
        distance = np.zeros((2, 3), dtype=np.int64)
        valid = np.array([[False, False, False], [True, False, False]])
        heatmap = NAMESPACE["get_heatmap"](fake_model, angle, distance, valid)
        self.assertEqual(heatmap.shape, (2, 120, 12))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertTrue(np.all(heatmap[0] == 0))
        self.assertAlmostEqual(heatmap[1].max(), 10.0)

    def test_legacy_heatmap_matches_explicit_all_valid_mask(self):
        fake_model = SimpleNamespace(batch_size=1)
        angle = np.array([[0, 30, 60]], dtype=np.int64)
        distance = np.array([[3, 6, 9]], dtype=np.int64)
        legacy = NAMESPACE["get_heatmap"](fake_model, angle, distance)
        masked = NAMESPACE["get_heatmap"](
            fake_model, angle, distance, np.ones((1, 3), dtype=bool)
        )
        np.testing.assert_array_equal(legacy, masked)


if __name__ == "__main__":
    unittest.main()
