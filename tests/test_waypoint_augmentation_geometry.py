"""Regression tests for the panorama sector crossing the 0-degree heading."""

import importlib.util
from pathlib import Path

import torch


MODULE = (
    Path(__file__).resolve().parents[1]
    / "vlnce_baselines"
    / "waypoint_pred"
    / "augmentation_geometry.py"
)
SPEC = importlib.util.spec_from_file_location("augmentation_geometry", MODULE)
augmentation_geometry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(augmentation_geometry)


def test_front_sector_wraps_across_zero_degrees():
    sectors = torch.tensor([0, 0, 0, 0])
    flat_samples = torch.tensor([0, 4 * 12 + 3, 5 * 12 + 7, 9 * 12 + 11])

    headings, distances = augmentation_geometry.sector_samples_to_waypoint_bins(
        sectors, flat_samples
    )

    assert headings.tolist() == [115, 119, 0, 4]
    assert distances.tolist() == [0, 3, 7, 11]


def test_all_sector_headings_form_exactly_one_full_circle():
    sectors = torch.arange(12).repeat_interleave(10)
    local_headings = torch.arange(10).repeat(12)
    flat_samples = local_headings * 12 + 6

    headings, distances = augmentation_geometry.sector_samples_to_waypoint_bins(
        sectors, flat_samples
    )

    assert sorted(headings.tolist()) == list(range(120))
    assert torch.equal(((headings + 5) // 10) % 12, sectors)
    assert distances.tolist() == [6] * 120


def test_rejects_mismatched_sample_shapes():
    try:
        augmentation_geometry.sector_samples_to_waypoint_bins(
            torch.tensor([0, 1]), torch.tensor([0])
        )
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("mismatched sample shapes must fail")
