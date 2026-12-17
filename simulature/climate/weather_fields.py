"""Coupled GPU Continuum Climate, Wind, Hydraulic Runoff & Surface Weathering Solver.

Simulates mesoscale environmental forcing over arbitrary terrain heightfields & canopy
cover on CUDA:
  1. Terrain-deflected & canopy-sheltered wind vector field + gust exposure
  2. Multi-step hydraulic rainfall runoff accumulation & standing-water pooling
  3. Multi-year coupled surface weathering (moisture retention, moss colonization,
     coastal salt-spray deposition, solar UV bleaching, hydraulic erosion delta)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ClimateConfig:
    wind_dir_deg: float = 245.0       # prevailing WSW wind (degrees clockwise from +Y)
    wind_speed_ms: float = 6.5        # free-stream 10m wind speed (m/s)
    annual_precip_mm: float = 920.0   # annual precipitation (mm/yr)
    coastal_salinity: float = 0.0     # 0=inland mountain, 1=oceanfront Del Playa spray
    mean_temp_c: float = 11.5         # mean annual temperature (C)
    years: float = 40.0               # weathering / erosion integration horizon
    cell_size_m: float = 0.5          # physical grid spacing (meters/pixel)


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.2:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    c = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (c / sigma) ** 2)
    k = k / k.sum()
    t = x[None, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[0, 0]


def solve_climate_fields(
    height_m: np.ndarray | torch.Tensor,
    cfg: ClimateConfig | None = None,
    canopy_cover: np.ndarray | torch.Tensor | None = None,
    runoff_steps: int = 48,
) -> dict[str, torch.Tensor]:
    """Solve coupled wind, hydraulic runoff, wetness, erosion, and multi-year weathering on GPU."""
    cfg = cfg or ClimateConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    H = torch.as_tensor(height_m, dtype=torch.float32, device=device)
    if H.ndim != 2:
        raise ValueError(f"Expected 2D heightfield, got shape {tuple(H.shape)}")
    ny, nx = H.shape
    if canopy_cover is None:
        C = torch.zeros_like(H)
    else:
        C = torch.as_tensor(canopy_cover, dtype=torch.float32, device=device).clamp(0.0, 1.0)

    dx = max(float(cfg.cell_size_m), 1e-3)
    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    dh_dx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * dx)
    dh_dy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * dx)
    slope = torch.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1e-8)

    # Surface normal (nx, ny, nz) with +Z up
    inv_n = torch.rsqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1.0)
    surf_nx, surf_ny, surf_nz = -dh_dx * inv_n, -dh_dy * inv_n, inv_n

    # 1) Terrain-deflected & canopy-sheltered wind field
    rad = math.radians(cfg.wind_dir_deg)
    u0, v0 = math.sin(rad), math.cos(rad)
    # Upwind ridge sheltering via local elevation above smoothed macro topography
    h_macro = _gauss_blur(H, sigma=max(2.0, 8.0 / dx))
    ridge_rel = (H - h_macro) / max(1.0, float(H.std().item() + 1e-3))
    windward = (-(surf_nx * u0 + surf_ny * v0)).clamp(-1.0, 1.0)
    shelter = torch.sigmoid(ridge_rel * 1.35 + windward * 0.9)
    canopy_drag = 1.0 - 0.62 * _gauss_blur(C, sigma=1.5)
    speed_scale = (0.35 + 0.95 * shelter) * canopy_drag
    # Tangential deflection around steep slopes
    dot_grad = u0 * dh_dx + v0 * dh_dy
    defl = 1.0 / (1.0 + slope * slope)
    wx = (u0 - dot_grad * dh_dx * defl * 0.45) * cfg.wind_speed_ms * speed_scale
    wy = (v0 - dot_grad * dh_dy * defl * 0.45) * cfg.wind_speed_ms * speed_scale
    wind_mag = torch.sqrt(wx * wx + wy * wy + 1e-8)
    gust_exposure = (wind_mag / max(cfg.wind_speed_ms, 0.1)).clamp(0.0, 1.8)

    # 2) Iterative steepest-descent hydraulic runoff & topographic pooling (D4 flux routing on GPU)
    precip_rate = cfg.annual_precip_mm / 1000.0
    water = torch.full_like(H, precip_rate * 0.04)
    flux_acc = torch.zeros_like(H)
    for _ in range(runoff_steps):
        wp = F.pad(water[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        # Positive drop to each 4-neighbor
        dL = (H - Hp[1:-1, :-2]).clamp_min(0.0)
        dR = (H - Hp[1:-1, 2:]).clamp_min(0.0)
        dU = (H - Hp[:-2, 1:-1]).clamp_min(0.0)
        dD = (H - Hp[2:, 1:-1]).clamp_min(0.0)
        d_sum = dL + dR + dU + dD
        can_flow = d_sum > 1e-5
        denom = torch.where(can_flow, d_sum, torch.ones_like(d_sum))
        outflow = torch.where(can_flow, water * 0.72, torch.zeros_like(water))
        # Send proportional flux to downhill neighbors
        fL = outflow * (dL / denom)
        fR = outflow * (dR / denom)
        fU = outflow * (dU / denom)
        fD = outflow * (dD / denom)
        inflow = (
            F.pad(fR[:, :-1], (1, 0, 0, 0))
            + F.pad(fL[:, 1:], (0, 1, 0, 0))
            + F.pad(fD[:-1, :], (0, 0, 1, 0))
            + F.pad(fU[1:, :], (0, 0, 0, 1))
        )
        water = (water - outflow + inflow + precip_rate * 0.008).clamp(0.0, 8.0)
        flux_acc = flux_acc + outflow

    runoff_flux = (flux_acc / max(runoff_steps * precip_rate * 0.04, 1e-5)).clamp(0.0, 5.0)
    # Standing water pools in low-slope depressions with high accumulated water
    depression = (h_macro - H).clamp_min(0.0)
    standing_water = (torch.tanh(water * 0.65) * torch.exp(-slope * 5.5) * (0.35 + 0.65 * torch.tanh(depression * 2.5))).clamp(0.0, 1.0)

    # 3) Multi-year coupled surface weathering & hydraulic erosion
    years_f = math.log1p(max(cfg.years, 0.0) / 10.0) / math.log1p(4.0)
    # South-facing solar exposure (assuming Northern Hemisphere +Y = North)
    solar_aspect = (0.5 - 0.5 * surf_ny) * surf_nz * (1.0 - 0.78 * C)
    evap = (0.35 + 0.65 * solar_aspect) * (0.6 + 0.4 * gust_exposure.clamp(0.0, 1.2)) * max(0.25, (cfg.mean_temp_c + 5.0) / 20.0)
    soil_moisture = torch.tanh((water * 0.55 + standing_water * 0.9 + 0.25 * C) / (evap + 0.28)).clamp(0.0, 1.0)

    # Biological moss colonization prefers shaded, cool, moist surfaces with gentle slope
    moss_colonization = (
        soil_moisture.pow(1.4) * (1.0 - 0.75 * solar_aspect) * torch.exp(-slope * 1.4) * (0.3 + 0.7 * years_f)
    ).clamp(0.0, 1.0)

    # Coastal salt-spray deposition: airborne marine aerosol deposits across exposed flat bluffs & intensifies on windward faces
    salt_corrosion = (
        cfg.coastal_salinity * (0.40 + 0.60 * windward.clamp_min(0.0)) * gust_exposure * (0.35 + 0.65 * years_f)
    ).clamp(0.0, 1.0)

    sun_bleaching = (solar_aspect * (1.0 - 0.55 * soil_moisture) * (0.35 + 0.65 * years_f)).clamp(0.0, 1.0)
    # Stream-power incision erosion estimate (meters over cfg.years)
    erosion_delta_m = (-0.018 * years_f * runoff_flux.pow(0.65) * slope.pow(1.15) * (1.0 - 0.68 * C)).clamp(-1.5, 0.0)

    return {
        "wind_x": wx,
        "wind_y": wy,
        "gust_exposure": gust_exposure,
        "runoff_flux": runoff_flux,
        "standing_water": standing_water,
        "soil_moisture": soil_moisture,
        "moss_colonization": moss_colonization,
        "salt_corrosion": salt_corrosion,
        "sun_bleaching": sun_bleaching,
        "erosion_delta_m": erosion_delta_m,
    }


def save_climate_npz(fields: dict[str, torch.Tensor], out_path: Path, cfg: ClimateConfig | None = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in fields.items()}
    if cfg is not None:
        for k, v in asdict(cfg).items():
            payload[f"cfg_{k}"] = np.array(v)
    np.savez_compressed(out_path, **payload)
    return out_path
