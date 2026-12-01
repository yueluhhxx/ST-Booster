"""GAH peak coordinate checks against the navigation map's row-major layout."""

import ast
import importlib.util
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "vlnce_baselines/models/booster/gah_geometry.py"
)
SPEC = importlib.util.spec_from_file_location("gah_geometry", str(MODULE_PATH))
gah_geometry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gah_geometry)
MODEL_PATH = MODULE_PATH.with_name("vilmodel_cmt.py")


class GahGeometryTests(unittest.TestCase):
    def test_cardinal_bearings_round_trip_through_flattened_indices(self):
        size = 55
        center = 27
        resolution = 0.2
        angles = (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
        radius = 1.0
        flat_indices = []
        for angle in angles:
            col = center + round(radius * math.sin(angle) / resolution)
            row = center - round(radius * math.cos(angle) / resolution)
            flat_indices.append(row * size + col)
        rows, cols = np.unravel_index(flat_indices, (size, size))
        rowcol = np.stack((rows, cols), axis=-1)[None, ...]
        result = gah_geometry.rowcol_to_polar(rowcol, size, resolution)
        np.testing.assert_allclose(result[0, :, 0], angles, atol=1e-12)
        np.testing.assert_allclose(result[0, :, 1], radius, atol=1e-12)

    def test_center_and_batch_shape(self):
        positions = np.array([[[27, 27], [22, 32]], [[27, 27], [32, 22]]])
        result = gah_geometry.rowcol_to_polar(positions, 55, 0.2)
        self.assertEqual(result.shape, (2, 2, 2))
        np.testing.assert_allclose(result[:, 0], 0.0)
        self.assertAlmostEqual(result[0, 1, 0], math.pi / 4)
        self.assertAlmostEqual(result[1, 1, 0], 5 * math.pi / 4)

    def test_invalid_inputs_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            gah_geometry.rowcol_to_polar(np.zeros((3, 2)), 55, 0.2)
        with self.assertRaisesRegex(ValueError, "resolution"):
            gah_geometry.rowcol_to_polar(np.zeros((1, 3, 2)), 55, 0.0)
        with self.assertRaisesRegex(ValueError, "finite"):
            gah_geometry.rowcol_to_polar(np.array([[[math.nan, 2]]]), 55, 0.2)

    def test_model_switch_preserves_legacy_default(self):
        # Compile just the actual method to avoid importing Habitat and CUDA
        # dependencies in a CPU-only geometry test.
        source = ast.parse(MODEL_PATH.read_text())
        method = next(
            node for cls in source.body if isinstance(cls, ast.ClassDef)
            for node in cls.body if isinstance(node, ast.FunctionDef)
            and node.name == "_inverse_discretize_polar_relpos"
        )
        module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        namespace = {
            "math": math, "np": np, "os": os,
            "rowcol_to_polar": gah_geometry.rowcol_to_polar,
        }
        exec(compile(module, str(MODEL_PATH), "exec"), namespace)
        inverse = namespace["_inverse_discretize_polar_relpos"]
        dummy = type("Dummy", (), {
            "bev_dim": 11, "bev_detail_dim": 5, "bev_detail_res": 0.2,
        })()
        forward_pixel = np.array([[[22, 27]]])  # row=22, col=27
        with patch.dict(os.environ, {"ST_GAH_CORRECT_POLAR": "0"}):
            legacy = inverse(dummy, forward_pixel)
        with patch.dict(os.environ, {"ST_GAH_CORRECT_POLAR": "1"}):
            corrected = inverse(dummy, forward_pixel)
        self.assertAlmostEqual(legacy[0, 0, 0], 3 * math.pi / 2)
        self.assertAlmostEqual(corrected[0, 0, 0], 0.0)
        self.assertAlmostEqual(corrected[0, 0, 1], 1.0)


if __name__ == "__main__":
    unittest.main()
