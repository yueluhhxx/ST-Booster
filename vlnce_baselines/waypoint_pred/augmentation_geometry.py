"""Map sampled panorama sectors back to the waypoint predictor's heading bins.

The 120-heading predictor map is rolled right by five bins before it is split
into twelve panorama sectors.  Sector zero therefore contains headings
115--119 followed by 0--4.  The same geometry applies to the native waypoint
predictor and the GAH-fused map.
"""

import torch


def sector_samples_to_waypoint_bins(
    sector_indices,
    flat_sample_indices,
    *,
    num_sectors=12,
    headings_per_sector=10,
    distance_bins=12,
    heading_offset=5,
):
    """Return heading and distance bins for samples from sector heatmaps.

    ``flat_sample_indices`` indexes a ``[headings_per_sector, distance_bins]``
    sector flattened in row-major order.  Inputs may be CPU or CUDA tensors;
    sector indices may also be a NumPy array or a Python sequence.  The output
    tensors stay on the samples' device and have the samples' shape.
    """
    if min(num_sectors, headings_per_sector, distance_bins) <= 0:
        raise ValueError("sector, heading, and distance counts must be positive")
    if not 0 <= heading_offset < headings_per_sector:
        raise ValueError("heading_offset must be within one panorama sector")

    samples = torch.as_tensor(flat_sample_indices).long()
    sectors = torch.as_tensor(sector_indices, device=samples.device).long()
    if samples.shape != sectors.shape:
        raise ValueError("sector and sample indices must have the same shape")

    local_heading = torch.div(samples, distance_bins, rounding_mode="floor")
    heading_bins = (
        sectors * headings_per_sector + local_heading - heading_offset
    ).remainder(num_sectors * headings_per_sector)
    range_bins = samples.remainder(distance_bins)
    return heading_bins, range_bins
