"""Empirical Real-World Physical Reference Calibration Suite (USGS / ASTER / Geophysical Benchmarks).

Validates Simulature's first-principles synthesized PBR material reflectance, roughness, foliage chlorophyll
ratios, water optical Beer-Lambert attenuation, snowpack reflectance, and Cox-Munk sea-surface slope variance
against published real-world empirical measurement bands:
  - Kokaly et al. (2017) USGS Spectral Library Version 7 (granite, basalt, Navajo sandstone, dry soil, asphalt, snow)
  - Jacquemoud & Baret (1990) PROSPECT leaf optical spectra (broadleaf & conifer linear RGB reflectance ratios)
  - Pope & Fry (1997) / Mobley (1994) optical oceanography pure & coastal water attenuation coefficients
  - Cox & Munk (1954) empirical wind-driven ocean mean-square slope relation: `mss = 0.003 + 0.00512 * U10`
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EmpiricalBand:
    """Published real-world measurement interval `[lo, hi]` with citation metadata."""

    key: str
    lo: float
    hi: float
    unit: str
    reference: str


# Published physical linear-reflectance (Y_lin = 0.2126*R + 0.7152*G + 0.0722*B), roughness,
# optical attenuation, and sea-surface slope empirical bounds.
EMPIRICAL_REFERENCE_BANDS: dict[str, EmpiricalBand] = {
    # Geological & architectural linear broadband visible albedo (USGS v7 / ASTER)
    "albedo_fresh_snow":       EmpiricalBand("albedo_fresh_snow",       0.58, 0.96, "lin_refl", "Warren (1982) / USGS snowpack broadband visible reflectance"),
    "albedo_granite_rock":     EmpiricalBand("albedo_granite_rock",     0.12, 0.50, "lin_refl", "USGS v7 Sierra granite / granodiorite visible reflectance"),
    "albedo_basalt_lava":      EmpiricalBand("albedo_basalt_lava",      0.03, 0.22, "lin_refl", "USGS v7 Hawaiian tholeiitic basalt / pahoehoe reflectance"),
    "albedo_red_sandstone":    EmpiricalBand("albedo_red_sandstone",    0.10, 0.42, "lin_refl", "USGS v7 hematite-stained Navajo sandstone reflectance"),
    "albedo_weathered_asphalt": EmpiricalBand("albedo_weathered_asphalt", 0.04, 0.24, "lin_refl", "Levinson & Akbari (2002) weathered asphalt solar/VIS albedo"),
    "albedo_foliage_green":    EmpiricalBand("albedo_foliage_green",    0.03, 0.22, "lin_refl", "PROSPECT-D (Féret et al. 2017) healthy green leaf VIS reflectance"),
    # Chlorophyll green-peak selectivity: healthy green foliage reflects more 550 nm green than 650 nm red & 450 nm blue
    "foliage_green_over_red":  EmpiricalBand("foliage_green_over_red",  1.15, 3.80, "ratio",    "Jacquemoud & Baret (1990) PROSPECT chlorophyll absorption dip"),
    "foliage_green_over_blue": EmpiricalBand("foliage_green_over_blue", 1.25, 5.50, "ratio",    "PROSPECT-D carotenoid/chlorophyll blue absorption band"),
    # Physical microfacet roughness bounds (Beckmann/GGX perceptual roughness)
    "roughness_matte_mineral": EmpiricalBand("roughness_matte_mineral", 0.48, 0.98, "pbr_rgh",  "MERL / RGL natural rock & soil microfacet roughness"),
    "roughness_fresh_water":   EmpiricalBand("roughness_fresh_water",   0.005, 0.08, "pbr_rgh", "Mobley (1994) calm-to-light-breeze refractive water roughness"),
    # Water spectral Beer-Lambert attenuation ordering (red absorbs fastest in pure/clear water: att_R < att_G, att_B)
    "water_clear_blue_over_red": EmpiricalBand("water_clear_blue_over_red", 1.10, 6.00, "ratio", "Pope & Fry (1997) pure water visible absorption spectrum"),
    # Cox-Munk (1954) isotropic wind-wave mean-square slope at U10 = 7 m/s: 0.003 + 0.00512*7 = 0.03884
    "cox_munk_mss_7ms":        EmpiricalBand("cox_munk_mss_7ms",        0.025, 0.058, "rad^2",  "Cox & Munk (1954) sun-glitter sea-surface slope variance"),
}


@dataclass
class CalibrationReport:
    """Quantitative empirical calibration summary."""

    passed: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def srgb_to_linear_luma(rgb_srgb: np.ndarray) -> float:
    """Convert `[0..1]` sRGB image/array to CIE linear luminance `Y_lin`."""
    arr = np.clip(np.asarray(rgb_srgb, dtype=np.float64), 0.0, 1.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    return float(np.mean(0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]))


def cox_munk_mean_square_slope(wind_u10_ms: float) -> float:
    """Cox & Munk (1954) empirical total ocean surface mean-square slope `<s^2>` as a function of `U10 [m/s]`."""
    return 0.003 + 0.00512 * max(0.0, float(wind_u10_ms))


def validate_physical_calibration_bounds(measurements: dict[str, float]) -> CalibrationReport:
    """Validate named physical measurements against `EMPIRICAL_REFERENCE_BANDS`."""
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for key, val in measurements.items():
        v = float(val)
        if key not in EMPIRICAL_REFERENCE_BANDS:
            checks[key] = {"value": v, "passed": False, "reason": "unknown_calibration_band"}
            failures.append(f"{key}: unknown band")
            continue
        band = EMPIRICAL_REFERENCE_BANDS[key]
        ok = np.isfinite(v) and (band.lo <= v <= band.hi)
        checks[key] = {
            "value": round(v, 5),
            "bounds": [band.lo, band.hi],
            "unit": band.unit,
            "reference": band.reference,
            "passed": bool(ok),
        }
        if not ok:
            failures.append(f"{key}={v:.4f} outside [{band.lo}, {band.hi}] {band.unit} ({band.reference})")
    return CalibrationReport(passed=(len(failures) == 0), checks=checks, failures=failures)


__all__ = [
    "EMPIRICAL_REFERENCE_BANDS",
    "CalibrationReport",
    "EmpiricalBand",
    "cox_munk_mean_square_slope",
    "srgb_to_linear_luma",
    "validate_physical_calibration_bounds",
]
