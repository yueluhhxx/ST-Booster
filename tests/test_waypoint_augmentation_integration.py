"""Check that sampled sector indices map back to the rolled predictor map."""

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "vlnce_baselines/waypoint_pred/augmentation_geometry.py"
SPEC = importlib.util.spec_from_file_location("augmentation_geometry", MODULE)
geometry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(geometry)


def test_sector_sampling_matches_actual_heatmap_roll():
    # Each predictor heading carries its own ID. The same right-roll and
    # [12, 10, 12] reshape are used by both policy training branches.
    predictor = torch.arange(120).reshape(120, 1).expand(120, 12)
    rolled = torch.cat((predictor[-5:], predictor[:-5]), dim=0)
    sectors = rolled.reshape(12, 10, 12)

    sector_ids = torch.arange(12).repeat_interleave(10)
    local_headings = torch.arange(10).repeat(12)
    samples = local_headings * 12 + 7
    headings, distances = geometry.sector_samples_to_waypoint_bins(
        sector_ids, samples
    )

    expected = sectors[sector_ids, local_headings, 7]
    assert torch.equal(headings, expected)
    assert distances.tolist() == [7] * 120
    assert headings[:10].tolist() == [115, 116, 117, 118, 119, 0, 1, 2, 3, 4]


def test_both_training_branches_use_the_opt_in_fix():
    policy = (ROOT / "vlnce_baselines/models/Policy_ViewSelection_ST.py").read_text()
    assert policy.count("if os.environ.get('ST_FIX_WAYPOINT_AUG', '0') == '1':") == 2
    assert policy.count("sampled_angles, sampled_distances = sector_samples_to_waypoint_bins(") == 2
