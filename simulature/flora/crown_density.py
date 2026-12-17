"""Species-calibrated Crown Density, Leaf Area Index (LAI) & Canopy Self-Shading Profiles.

Calibrates botanical bough density (restoring full v16 Ponderosa shoot lushness and
multi-species crown-shyness spacing) directly against real field forestry metrics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CrownDensitySpec:
    species: str
    target_lai: float              # Leaf Area Index (m^2 leaf area / m^2 ground projection)
    pine_main_fascicles: int       # 3-needle fascicles on leader shoot (conifers)
    pine_fork_count: int           # secondary forked twigs per bough prototype
    pine_fork_fascicles: int       # 3-needle fascicles per forked sub-twig
    sprig_forks: int               # woody forks per Ada-OMM broadleaf/cedar bough
    sprigs_per_fork: int           # curved leaf sprigs per fork
    crown_shyness_gap_m: float     # minimum inter-crown canopy gap (meters)
    foliage_density_scale: float   # bough scatter density multiplier


SPECIES_CROWN_SPECS: dict[str, CrownDensitySpec] = {
    "ponderosa_pine": CrownDensitySpec(
        species="ponderosa_pine",
        target_lai=4.6,
        pine_main_fascicles=22,
        pine_fork_count=5,
        pine_fork_fascicles=16,
        sprig_forks=4,
        sprigs_per_fork=3,
        crown_shyness_gap_m=0.85,
        foliage_density_scale=1.25,
    ),
    "incense_cedar": CrownDensitySpec(
        species="incense_cedar",
        target_lai=5.8,
        pine_main_fascicles=18,
        pine_fork_count=4,
        pine_fork_fascicles=14,
        sprig_forks=5,
        sprigs_per_fork=4,
        crown_shyness_gap_m=0.45,
        foliage_density_scale=1.30,
    ),
    "black_oak": CrownDensitySpec(
        species="black_oak",
        target_lai=4.2,
        pine_main_fascicles=18,
        pine_fork_count=4,
        pine_fork_fascicles=14,
        sprig_forks=5,
        sprigs_per_fork=3,
        crown_shyness_gap_m=0.65,
        foliage_density_scale=1.18,
    ),
    "white_alder": CrownDensitySpec(
        species="white_alder",
        target_lai=3.9,
        pine_main_fascicles=18,
        pine_fork_count=4,
        pine_fork_fascicles=14,
        sprig_forks=4,
        sprigs_per_fork=4,
        crown_shyness_gap_m=0.40,
        foliage_density_scale=1.15,
    ),
    "california_fan_palm": CrownDensitySpec(
        species="california_fan_palm",
        target_lai=2.8,
        pine_main_fascicles=12,
        pine_fork_count=3,
        pine_fork_fascicles=10,
        sprig_forks=6,
        sprigs_per_fork=2,
        crown_shyness_gap_m=0.55,
        foliage_density_scale=1.00,
    ),
}


def compute_crown_lai(
    species: str,
    bough_count: int,
    crown_radius_m: float,
    bough_leaf_area_m2: float = 0.62,
    extinction_k: float = 0.52,
) -> dict[str, float]:
    """Compute effective Leaf Area Index (LAI) and Beer-Lambert canopy light transmittance."""
    spec = SPECIES_CROWN_SPECS[species]
    proj_area = max(math.pi * crown_radius_m * crown_radius_m, 0.25)
    lai = (float(max(bough_count, 0)) * bough_leaf_area_m2 * spec.foliage_density_scale) / proj_area
    transmittance = math.exp(-extinction_k * lai)
    return {
        "lai": round(lai, 3),
        "target_lai": spec.target_lai,
        "coverage_ratio": round(lai / max(spec.target_lai, 1e-4), 3),
        "beer_lambert_transmittance": round(transmittance, 4),
    }
