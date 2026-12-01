"""Goal-free radial occupancy from four current-pose depth observations.

The low-mounted 90-degree views are ordered front, right, back, left.  Each
view contributes 360 horizontal rays; the resulting clockwise scan is reduced
to the waypoint model's 120 headings and 12 ranges.  A zero mask value means
observed free space; minus one means a surface or space beyond a surface.
"""

import math
from typing import Sequence

import torch


def build_safe_occupancy_mask(
    patches: Sequence[torch.Tensor],
    patch_width: int = 360,
    heading_bins: int = 120,
    range_bins: int = 12,
    max_range: float = 3.0,
    is_normalized: bool = True,
    heading_offset_bins: int = -15,
) -> torch.Tensor:
    """Return a ``[batch, heading, range]`` free/blocked mask.

    The sensor-height and heading geometry are fixed by the configuration
    helper.  The raw scan starts at the left edge of the front camera, placing
    forward at raw heading bin 15.  Rolling by -15 aligns model bin zero with
    forward.  Only the current depth observations are read.
    """
    if len(patches) != 4 or patch_width != 360:
        raise ValueError("expected four 360-column depth patches")
    if heading_bins != 120 or range_bins != 12 or heading_offset_bins != -15:
        raise ValueError("ST-Booster occupancy requires 120x12 bins and -15 heading offset")
    if not math.isfinite(float(max_range)) or max_range <= 0:
        raise ValueError("max_range must be finite and positive")

    rows = []
    identity = None
    for index, patch in enumerate(patches):
        if not torch.is_tensor(patch):
            raise TypeError("depth patch {} must be a tensor".format(index))
        if patch.ndim == 4 and patch.shape[-1] == 1:
            patch = patch[..., 0]
        if patch.ndim != 3 or patch.shape[1] < 1 or patch.shape[2] != patch_width:
            raise ValueError("depth patch {} must be [B,H,360,1] or [B,H,360]".format(index))
        current = (patch.shape[0], patch.device, patch.dtype)
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError("depth patches must share batch, device, and dtype")
        rows.append(patch[:, patch.shape[1] // 2, :])

    scan = torch.cat(rows, dim=1).detach().float()
    if is_normalized:
        scan = scan * float(max_range)
    # A missing reading stays unknown.  A return at the sensor's max range
    # marks all represented bins free, following the SafeVLN convention.
    scan = torch.where(torch.isnan(scan), torch.full_like(scan, -1.0), scan)
    rays = scan.reshape(scan.shape[0], heading_bins, -1)
    ranges = torch.quantile(rays, 0.5, dim=-1)
    measurable = ((torch.isfinite(ranges) & (ranges >= 0.0)) | torch.isposinf(ranges))
    beyond_max = measurable & (ranges >= float(max_range))
    safe_ranges = torch.where(torch.isfinite(ranges), ranges, torch.zeros_like(ranges))
    surface_bins = torch.floor(safe_ranges / (float(max_range) / range_bins)).long()
    radial_bins = torch.arange(range_bins, device=scan.device).view(1, 1, range_bins)
    free = measurable.unsqueeze(-1) & (
        beyond_max.unsqueeze(-1) | (radial_bins < surface_bins.unsqueeze(-1))
    )
    mask = torch.where(
        free, torch.zeros_like(free, dtype=torch.float32),
        -torch.ones_like(free, dtype=torch.float32),
    )
    return torch.roll(mask, shifts=heading_offset_bins, dims=1).contiguous()


def fuse_occupancy_mask(
    probabilities: torch.Tensor,
    safe_mask: torch.Tensor,
    delta: float = 1.0e-5,
) -> torch.Tensor:
    """Softly lower blocked-cell mass and renormalize, with a safe fallback."""
    if probabilities.ndim != 3 or safe_mask.shape != probabilities.shape:
        raise ValueError("probability and occupancy maps must have the same [B,H,R] shape")
    if not math.isfinite(float(delta)) or delta < 0:
        raise ValueError("delta must be finite and nonnegative")
    if not bool(torch.all((safe_mask == 0) | (safe_mask == -1)).item()):
        raise ValueError("occupancy mask must contain only 0 or -1")

    clean = torch.where(
        torch.isfinite(probabilities), probabilities,
        torch.zeros_like(probabilities),
    ).clamp_min(0)
    base_total = clean.sum(dim=(1, 2), keepdim=True)
    uniform = torch.full_like(clean, 1.0 / clean.shape[1] / clean.shape[2])
    base = torch.where(base_total > 1e-12, clean / base_total.clamp_min(1e-12), uniform)
    updated = (base + float(delta) * safe_mask.to(base.dtype)).clamp_min(0)
    total = updated.sum(dim=(1, 2), keepdim=True)
    return torch.where(total > 1e-12, updated / total.clamp_min(1e-12), base)


def normalize_probability_rows(probabilities: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Condition nonnegative map probabilities on each panorama sector.

    This follows SafeVLN's regional sampling convention.  Empty or invalid
    rows receive a uniform distribution so sampling remains well defined.
    """
    if not torch.is_tensor(probabilities) or probabilities.ndim != 2:
        raise ValueError("probabilities must be a [rows, classes] tensor")
    if probabilities.shape[1] == 0:
        raise ValueError("probabilities must contain at least one class")
    clean = torch.where(
        torch.isfinite(probabilities), probabilities, torch.zeros_like(probabilities)
    ).clamp_min(0.0)
    totals = clean.sum(dim=1, keepdim=True)
    uniform = torch.full_like(clean, 1.0 / float(clean.shape[1]))
    return torch.where(totals > eps, clean / totals.clamp_min(eps), uniform)
