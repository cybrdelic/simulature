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

    # 1) Terrain-deflected, upwind-shadowed & canopy-sheltered wind field
    rad = math.radians(cfg.wind_dir_deg)
    u0, v0 = math.sin(rad), math.cos(rad)
    # Upwind topographic wind-shadow horizon marching (10 steps upwind along (-u0, -v0))
    h_macro = _gauss_blur(H, sigma=max(2.0, 8.0 / dx))
    y_g = torch.arange(ny, device=device, dtype=torch.float32)[:, None]
    x_g = torch.arange(nx, device=device, dtype=torch.float32)[None, :]
    max_up_slope = torch.zeros_like(H)
    for step_k in (1, 2, 4, 6, 9, 13, 18, 24, 32, 42):
        dist_m = float(step_k) * dx
        qx = (x_g - u0 * float(step_k)).clamp(0.0, float(nx - 1)).long()
        qy = (y_g - v0 * float(step_k)).clamp(0.0, float(ny - 1)).long()
        up_slope = (H[qy, qx] - H) / max(dist_m, 0.1)
        max_up_slope = torch.maximum(max_up_slope, up_slope)
    wind_shadow = torch.sigmoid((max_up_slope - 0.18) * 7.5) * (max_up_slope > 0.02).float()
    ridge_rel = (H - h_macro) / max(1.0, float(H.std().item() + 1e-3))
    windward = (-(surf_nx * u0 + surf_ny * v0)).clamp(-1.0, 1.0)
    shelter = (0.35 + 0.65 * torch.sigmoid(ridge_rel * 1.15 + windward * 0.75)) * (1.0 - 0.68 * wind_shadow)
    canopy_drag = 1.0 - 0.62 * _gauss_blur(C, sigma=1.5)
    speed_scale = (0.28 + 1.02 * shelter) * canopy_drag
    # Tangential deflection around steep slopes
    dot_grad = u0 * dh_dx + v0 * dh_dy
    defl = 1.0 / (1.0 + slope * slope)
    wx = (u0 - dot_grad * dh_dx * defl * 0.45) * cfg.wind_speed_ms * speed_scale
    wy = (v0 - dot_grad * dh_dy * defl * 0.45) * cfg.wind_speed_ms * speed_scale
    wind_mag = torch.sqrt(wx * wx + wy * wy + 1e-8)
    gust_exposure = (wind_mag / max(cfg.wind_speed_ms, 0.1)).clamp(0.0, 1.8)

    # 2) Iterative steepest-descent hydraulic runoff & topographic pooling (D8 isotropic flux routing on GPU)
    precip_rate = cfg.annual_precip_mm / 1000.0
    water = torch.full_like(H, precip_rate * 0.04)
    flux_acc = torch.zeros_like(H)
    inv_sqrt2 = 0.70710678
    for _ in range(runoff_steps):
        # Positive slope-weighted drop to all 8 neighbors (cardinals + 1/sqrt(2)-weighted diagonals -> zero diamond creases!)
        dL  = (H - Hp[1:-1, :-2]).clamp_min(0.0)
        dR  = (H - Hp[1:-1, 2:]).clamp_min(0.0)
        dU  = (H - Hp[:-2, 1:-1]).clamp_min(0.0)
        dD  = (H - Hp[2:, 1:-1]).clamp_min(0.0)
        dUL = (H - Hp[:-2, :-2]).clamp_min(0.0) * inv_sqrt2
        dUR = (H - Hp[:-2, 2:]).clamp_min(0.0) * inv_sqrt2
        dDL = (H - Hp[2:, :-2]).clamp_min(0.0) * inv_sqrt2
        dDR = (H - Hp[2:, 2:]).clamp_min(0.0) * inv_sqrt2

        d_sum = dL + dR + dU + dD + dUL + dUR + dDL + dDR
        can_flow = d_sum > 1e-5
        denom = torch.where(can_flow, d_sum, torch.ones_like(d_sum))
        outflow = torch.where(can_flow, water * 0.72, torch.zeros_like(water))

        fL  = outflow * (dL / denom)
        fR  = outflow * (dR / denom)
        fU  = outflow * (dU / denom)
        fD  = outflow * (dD / denom)
        fUL = outflow * (dUL / denom)
        fUR = outflow * (dUR / denom)
        fDL = outflow * (dDL / denom)
        fDR = outflow * (dDR / denom)

        inflow = (
            F.pad(fR[:, :-1], (1, 0, 0, 0))
            + F.pad(fL[:, 1:], (0, 1, 0, 0))
            + F.pad(fD[:-1, :], (0, 0, 1, 0))
            + F.pad(fU[1:, :], (0, 0, 0, 1))
            + F.pad(fDR[:-1, :-1], (1, 0, 1, 0))
            + F.pad(fDL[:-1, 1:], (0, 1, 1, 0))
            + F.pad(fUR[1:, :-1], (1, 0, 0, 1))
            + F.pad(fUL[1:, 1:], (0, 1, 0, 1))
        )
        water = (water - outflow + inflow + precip_rate * 0.008).clamp(0.0, 8.0)
        flux_acc = flux_acc + outflow

    runoff_flux = _gauss_blur(
        (flux_acc / max(runoff_steps * precip_rate * 0.04, 1e-5)).clamp(0.0, 5.0),
        sigma=0.75,
    )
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
    # Freeze-thaw spalling & morning frost/rime accumulation (peaks when cool, damp, and exposed!)
    cold_factor = torch.sigmoid(torch.tensor((4.5 - cfg.mean_temp_c) * 0.45, device=device, dtype=torch.float32))
    freeze_thaw = (cold_factor * soil_moisture.pow(0.85) * (0.35 + 0.65 * (1.0 - C)) * (0.35 + 0.65 * years_f)).clamp(0.0, 1.0)
    frost_rime = (cold_factor * (1.0 - 0.72 * solar_aspect) * (0.45 + 0.55 * soil_moisture) * (0.40 + 0.60 * gust_exposure.clamp(0.0, 1.4))).clamp(0.0, 1.0)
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
        "freeze_thaw": freeze_thaw,
        "frost_rime": frost_rime,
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


def _periodic_weather_fbm(
    H: int, W: int, octaves: list[tuple[int, float]], seed: int, device: torch.device
) -> torch.Tensor:
    """Strictly periodic multi-scale GPU noise in [0, 1] for organic micro-tuft moss & salt breakup."""
    ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / float(H)
    xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / float(W)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    acc = torch.zeros((H, W), device=device, dtype=torch.float32)
    wsum = 0.0
    for idx, (freq, wt) in enumerate(octaves):
        g = torch.Generator(device=device).manual_seed(seed + idx * 131)
        grid = torch.rand((1, 1, freq, freq), generator=g, device=device, dtype=torch.float32)
        gp = F.pad(grid, (2, 2, 2, 2), mode="circular")
        uv = torch.stack(((gx * freq + 2.0) / (freq + 4.0), (gy * freq + 2.0) / (freq + 4.0)), dim=-1)
        layer = F.grid_sample(gp, 2.0 * uv[None] - 1.0, mode="bicubic", align_corners=False)[0, 0]
        acc = acc + wt * layer.clamp(0.0, 1.0)
        wsum += wt
    return (acc / max(wsum, 1e-6)).clamp(0.0, 1.0)


def _simulate_odla_moss_cushions(
    moss_drive: torch.Tensor,
    ao_t: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Desbenoit-inspired reaction-diffusion / ODLA bryophyte cushion morphogenesis on GPU.

    Grows discrete 3D hemispherical velvety moss tuft colonies anchored in damp crevices
    instead of flat 2D airbrushed green fog. Returns (cushion_coverage [0..1], moss_height_mm).
    """
    H, W = moss_drive.shape
    sim_r = min(256, H, W)
    m_low = F.interpolate(moss_drive[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    ao_low = F.interpolate(ao_t[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    crev = (1.22 - 0.72 * ao_low).clamp(0.25, 1.22)

    # Multi-scale spore germination sites biased toward damp crevices
    spores = _periodic_weather_fbm(sim_r, sim_r, [(14, 0.32), (34, 0.38), (78, 0.30)], seed=4101, device=device)
    biomass = ((spores - 0.50) * 4.2 * m_low * crev).clamp(0.0, 1.0)
    nutrient = (m_low * crev).clamp(0.0, 1.2)

    # 18-step Gray-Scott / ODLA colony expansion: tight discrete moss pads with crisp lobed margins!
    for _ in range(18):
        n = torch.roll(biomass, 1, dims=0)
        s = torch.roll(biomass, -1, dims=0)
        w = torch.roll(biomass, 1, dims=1)
        e = torch.roll(biomass, -1, dims=1)
        lap = 0.25 * (n + s + w + e) - biomass
        # Autocatalytic lateral colony budding limited by local moisture/crevice nutrient
        grow = 0.28 * biomass * (1.0 - biomass) * nutrient
        biomass = (biomass + 0.22 * lap + grow - 0.045 * biomass * (1.0 - nutrient).clamp_min(0.0)).clamp(0.0, 1.0)

    # Upsample discrete colony footprints & couple with crisp velvety micro-leaflet gametophyte tufts!
    col_hi = F.interpolate(biomass[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    micro_tuft = _periodic_weather_fbm(H, W, [(48, 0.30), (128, 0.36), (290, 0.34)], seed=4159, device=device)
    fuzz_grain = _periodic_weather_fbm(H, W, [(180, 0.45), (380, 0.55)], seed=4181, device=device)
    # Plump hemispherical cushions (0..4.8 mm) with lobed velvet borders rather than thin green spiderweb veins!
    edge = torch.sigmoid((col_hi + 0.24 * (micro_tuft - 0.45) - 0.16) * 16.0) * (moss_drive > 0.015).float()
    cushion_dome = torch.sqrt(col_hi.clamp_min(1e-5))
    cushion_cov = (edge * (0.58 + 0.42 * cushion_dome)).clamp(0.0, 0.98)
    moss_h_mm = cushion_cov * (2.4 + 2.1 * micro_tuft + 0.75 * fuzz_grain)
    return cushion_cov, moss_h_mm


def apply_climate_weathering(
    albedo_lin: np.ndarray | torch.Tensor,
    roughness: np.ndarray | torch.Tensor,
    ao: np.ndarray | torch.Tensor,
    climate_fields: dict[str, torch.Tensor | np.ndarray],
    *,
    strength: float = 1.0,
    porosity: float = 0.65,
    normal_gl: np.ndarray | torch.Tensor | None = None,
    tile_mm: float = 1200.0,
) -> dict[str, torch.Tensor]:
    """Couple GPU climate weathering fields onto any linear PBR surface with 3D displaced moss & salt relief."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alb = torch.as_tensor(albedo_lin, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    rgh = torch.as_tensor(roughness, dtype=torch.float32, device=device).clamp(0.02, 1.0)
    ao_t = torch.as_tensor(ao, dtype=torch.float32, device=device).clamp(0.05, 1.0)
    H, W = rgh.shape

    def resample(key: str) -> torch.Tensor:
        if key not in climate_fields:
            return torch.zeros((H, W), dtype=torch.float32, device=device)
        t = torch.as_tensor(climate_fields[key], dtype=torch.float32, device=device)
        if t.shape != (H, W):
            t = F.interpolate(t[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        return t.clamp(0.0, 1.0)

    s = float(max(0.0, strength))
    moist = (resample("soil_moisture") + 0.6 * resample("standing_water")).clamp(0.0, 1.0) * s
    water_film = resample("standing_water").clamp(0.0, 1.0) * s
    moss = resample("moss_colonization").clamp(0.0, 1.0) * s
    salt = resample("salt_corrosion").clamp(0.0, 1.0) * s
    bleach = resample("sun_bleaching").clamp(0.0, 1.0) * s

    # 1. Solar UV photo-oxidation bleaching on exposed dry faces
    luma = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).unsqueeze(-1)
    silver_warm = torch.tensor([0.52, 0.49, 0.45], device=device).view(1, 1, 3) ** 2.2
    bleached = torch.lerp(alb, 0.55 * luma + 0.45 * silver_warm, (0.42 * bleach * (1.0 - 0.6 * moist)).clamp(0.0, 0.65).unsqueeze(-1))

    # 2. Porosity-aware moisture darkening + CONCAVE-ONLY puddle menisci (zero uniform obsidian mirror!)
    crev_conc = (1.0 - ao_t).clamp(0.0, 1.0)
    micro_dep = _periodic_weather_fbm(H, W, [(12, 0.45), (36, 0.35), (96, 0.20)], seed=4093, device=device)
    # Standing water puddles pool strictly inside concave troughs with crisp capillary shore rims
    puddle_mask = torch.sigmoid(((water_film * 1.15 + 0.45 * crev_conc - 0.48 * micro_dep) - 0.36) * 14.0) * (water_film > 0.04).float()
    capillary_rim = torch.sigmoid(((water_film * 1.15 + 0.45 * crev_conc - 0.48 * micro_dep) - 0.22) * 10.0) * (1.0 - puddle_mask)
    damp_w = (moist * 0.65 + 0.45 * capillary_rim + 0.65 * puddle_mask).clamp(0.0, 1.0)
    wet_darken = torch.pow(bleached.clamp_min(1e-4), 1.0 + 0.62 * porosity * damp_w.unsqueeze(-1))
    wet_albedo = torch.lerp(bleached, wet_darken * (1.0 - 0.24 * porosity * damp_w.unsqueeze(-1)), damp_w.unsqueeze(-1))

    # 3. Desbenoit ODLA 3D Bryophyte Moss Cushions + Co-Occurring Crustose Lichen Rosettes!
    if float(moss.max().item()) > 1e-4:
        moss_w, moss_h_mm = _simulate_odla_moss_cushions(moss, ao_t, device)
    else:
        moss_w = torch.zeros_like(moss)
        moss_h_mm = torch.zeros_like(moss)
    moss_tip = (moss_h_mm / 4.2).clamp(0.0, 1.0)
    moss_deep = torch.tensor([0.055, 0.110, 0.024], device=device).view(1, 1, 3) ** 2.2   # deep damp peat base
    moss_mid  = torch.tensor([0.165, 0.285, 0.058], device=device).view(1, 1, 3) ** 2.2   # lush chlorophyll cushion
    moss_sun  = torch.tensor([0.395, 0.465, 0.115], device=device).view(1, 1, 3) ** 2.2   # bright sunlit yellow-green tips
    moss_col = torch.where(
        (moss_tip < 0.52)[..., None],
        torch.lerp(moss_deep, moss_mid, (moss_tip / 0.52).clamp(0, 1)[..., None]),
        torch.lerp(moss_mid, moss_sun, ((moss_tip - 0.52) / 0.48).clamp(0, 1)[..., None]),
    )
    # Companion crustose pale-sage / silver-ochre lichen thalli growing on exposed stone shoulders adjacent to moss!
    lich_f = _periodic_weather_fbm(H, W, [(16, 0.40), (48, 0.36), (140, 0.24)], seed=4199, device=device)
    lich_drive = (moss * 1.45 * ao_t * (1.0 - moss_w)).clamp(0.0, 1.0)
    lichen_w = (torch.sigmoid((lich_f - 0.58) * 16.0) * (lich_drive > 0.06).float() * (0.45 + 0.55 * lich_drive)).clamp(0.0, 0.78)
    lichen_rim = torch.exp(-((lich_f - 0.58) / 0.032) ** 2) * (lich_drive > 0.06).float() * 0.42
    c_lich = torch.tensor([0.56, 0.60, 0.46], device=device).view(1, 1, 3) ** 2.2
    c_lrim = torch.tensor([0.18, 0.19, 0.15], device=device).view(1, 1, 3) ** 2.2
    weathered = torch.lerp(wet_albedo, c_lrim, lichen_rim[..., None])
    weathered = torch.lerp(weathered, c_lich, lichen_w[..., None])
    weathered = torch.lerp(weathered, moss_col, moss_w.unsqueeze(-1))

    # 4. Coastal Salt-Spray Subflorescence Blistering, Spalled Mortar, Rainwater Runnels & Fastener Rust Bleed!
    salt_micro = _periodic_weather_fbm(H, W, [(18, 0.28), (56, 0.38), (160, 0.34)], seed=4207, device=device)
    streak_n = _periodic_weather_fbm(H, W, [(24, 0.50), (72, 0.50)], seed=4231, device=device)
    # Vertical gravity drip advection/streaking (anisotropic downward exponential tail along +Y!)
    sig_y = max(8.0, float(H) / 42.0)
    sig_x = 0.8
    rx = max(1, int(math.ceil(3.0 * sig_x)))
    cx_k = torch.arange(-rx, rx + 1, device=device, dtype=streak_n.dtype)
    kx = torch.exp(-0.5 * (cx_k / sig_x) ** 2); kx = kx / kx.sum()
    k_len = max(12, int(math.ceil(2.5 * sig_y)))
    cy_k = torch.arange(k_len, device=device, dtype=streak_n.dtype)
    ky_down = torch.exp(-cy_k / sig_y); ky_down = ky_down / ky_down.sum()
    st_x = F.conv2d(F.pad(streak_n[None, None], (rx, rx, 0, 0), mode="circular"), kx.view(1, 1, 1, -1))
    drip_streak = F.conv2d(F.pad(st_x, (0, 0, k_len - 1, 0), mode="circular"), ky_down.flip(0).view(1, 1, k_len, 1))[0, 0]
    ao_lap = (
        torch.roll(ao_t, 1, dims=0) + torch.roll(ao_t, -1, dims=0)
        + torch.roll(ao_t, 1, dims=1) + torch.roll(ao_t, -1, dims=1) - 4.0 * ao_t
    ).abs()
    pore_rim = (ao_lap * 14.0).clamp(0.0, 1.0)
    cryst_bloom = torch.sigmoid((salt_micro + 0.35 * pore_rim - 0.44) * 8.0)
    salt_w = (salt * (0.38 + 0.62 * ao_t) * (0.35 + 1.15 * cryst_bloom) * 0.72).clamp(0.0, 0.88)
    # Subflorescence crystal expansion blisters & spalls outer plaster/paint, exposing warmer sandy substrate beneath!
    spall_p = torch.sigmoid((salt_micro - 0.66) * 14.0) * (salt > 0.16).float() * salt.clamp(0.0, 1.0)
    drip_stain = (salt * torch.sigmoid((drip_streak - 0.54) * 9.0) * 0.48).clamp(0.0, 0.55)
    salt_h_mm = salt_w * (0.55 + 0.95 * salt_micro) - spall_p * 1.85 + lichen_w * 0.35

    salt_col = torch.tensor([0.91, 0.90, 0.85], device=device).view(1, 1, 3) ** 2.2
    spall_mortar = torch.tensor([0.44, 0.36, 0.27], device=device).view(1, 1, 3) ** 2.2
    rust_runnel = torch.tensor([0.32, 0.16, 0.085], device=device).view(1, 1, 3) ** 2.2
    out_alb = torch.lerp(weathered, spall_mortar, (spall_p * 0.72)[..., None])
    out_alb = torch.lerp(out_alb, rust_runnel, (drip_stain * 0.55)[..., None])
    out_alb = torch.lerp(out_alb, salt_col, (salt_w * (1.0 - 0.6 * spall_p)).unsqueeze(-1)).clamp(0.0, 1.0)

    # 5. Physical 3D Height Displacement -> Tangent Normal Perturbation (RNM) + Cushion Self-Occlusion AO!
    delta_h_mm = moss_h_mm + salt_h_mm
    dx_mm = tile_mm / float(max(H, W))
    dh_dx = (torch.roll(delta_h_mm, -1, dims=1) - torch.roll(delta_h_mm, 1, dims=1)) / (2.0 * dx_mm)
    dh_dy = (torch.roll(delta_h_mm, -1, dims=0) - torch.roll(delta_h_mm, 1, dims=0)) / (2.0 * dx_mm)
    dnx, dny, dnz = -dh_dx, dh_dy, torch.ones_like(dh_dx)
    inv_dn = torch.rsqrt(dnx * dnx + dny * dny + dnz * dnz)
    dn = torch.stack([dnx * inv_dn, dny * inv_dn, dnz * inv_dn], dim=-1)

    if normal_gl is not None:
        base_n = torch.as_tensor(normal_gl, dtype=torch.float32, device=device)
        if base_n.max() > 1.5:
            base_n = base_n / 255.0
        bn = base_n * 2.0 - 1.0
        t = torch.stack([bn[..., 0], bn[..., 1], bn[..., 2] + 1.0], dim=-1)
        u = torch.stack([-dn[..., 0], -dn[..., 1], dn[..., 2]], dim=-1)
        dot_tu = (t * u).sum(dim=-1, keepdim=True)
        rnm = t * (dot_tu / t[..., 2:3].clamp_min(1e-4)) - u
        rnm = torch.lerp(rnm, dn, (moss_w * 0.78).clamp(0.0, 0.84)[..., None])
        # Smooth flat water-surface meniscus normal inside standing puddles ONLY
        flat_n = torch.tensor([0.0, 0.0, 1.0], device=device).view(1, 1, 3)
        rnm = torch.lerp(rnm, flat_n, (puddle_mask * 0.90)[..., None])
        rnm = rnm / torch.linalg.norm(rnm, dim=-1, keepdim=True).clamp_min(1e-5)
        out_nrm = (rnm * 0.5 + 0.5).clamp(0.0, 1.0)
    else:
        out_nrm = (dn * 0.5 + 0.5).clamp(0.0, 1.0)

    # Cushion contact shadow AO: raised moss pads cast real ambient occlusion around their base margins!
    h_blur = _gauss_blur(delta_h_mm, sigma=max(1.5, float(H) / 180.0))
    pad_ao = torch.exp(-(h_blur - delta_h_mm).clamp_min(0.0) * 0.45).clamp(0.38, 1.0)
    out_ao = (ao_t * pad_ao * (1.0 - 0.16 * moss_w * (1.0 - moss_tip))).clamp(0.05, 1.0)

    # Porosity-calibrated wet roughness: merely damp stone stays satin (0.36-0.55); ONLY concave puddles drop to 0.06!
    damp_rgh = torch.lerp(rgh, (rgh * 0.52).clamp(0.24, 0.58), damp_w)
    wet_rgh = torch.lerp(damp_rgh, torch.full_like(rgh, 0.06), puddle_mask)
    out_rgh = torch.lerp(wet_rgh, torch.full_like(rgh, 0.95), moss_w * 0.88)
    out_rgh = torch.lerp(out_rgh, torch.full_like(rgh, 0.92), (salt_w * 0.72 + lichen_w * 0.55).clamp(0.0, 0.92)).clamp(0.05, 0.99)

    return {
        "albedo_lin": out_alb,
        "normal_gl": out_nrm,
        "roughness": out_rgh,
        "ao": out_ao,
        "delta_h_mm": delta_h_mm,
        "moss_mask": moss_w,
        "lichen_mask": lichen_w,
        "salt_mask": salt_w,
        "drip_streak": drip_streak,
        "spall_mask": spall_p,
        "puddle_mask": puddle_mask,
        "wet_mask": damp_w.clamp(0.0, 1.0),
    }


def apply_climate_weathering_to_pack(
    pack_dir: Path,
    out_dir: Path,
    climate_fields: dict[str, torch.Tensor | np.ndarray],
    *,
    strength: float = 1.0,
    porosity: float = 0.65,
) -> dict[str, float]:
    """Load an existing Simulature PBR pack directory, apply 3D-displaced GPU climate weathering, and write maps."""
    from PIL import Image
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    alb_srgb = np.asarray(Image.open(pack_dir / "basecolor.png").convert("RGB"), dtype=np.float32) / 255.0
    alb_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
    rgh = np.asarray(Image.open(pack_dir / "roughness.png").convert("L"), dtype=np.float32) / 255.0
    ao_p = pack_dir / "ao.png"
    ao = np.asarray(Image.open(ao_p).convert("L"), dtype=np.float32) / 255.0 if ao_p.is_file() else np.ones_like(rgh)
    nrm_p = pack_dir / "normalGL.png"
    nrm_in = np.asarray(Image.open(nrm_p).convert("RGB"), dtype=np.float32) / 255.0 if nrm_p.is_file() else None

    res = apply_climate_weathering(
        alb_lin, rgh, ao, climate_fields, strength=strength, porosity=porosity, normal_gl=nrm_in
    )
    alb_out = np.power(np.clip(res["albedo_lin"].detach().cpu().numpy(), 0.0, 1.0), 1.0 / 2.2)
    nrm_out = np.clip(res["normal_gl"].detach().cpu().numpy(), 0.0, 1.0)
    rgh_out = np.clip(res["roughness"].detach().cpu().numpy(), 0.0, 1.0)
    ao_out = np.clip(res["ao"].detach().cpu().numpy(), 0.0, 1.0)

    Image.fromarray((alb_out * 255.0).round().astype(np.uint8), mode="RGB").save(out_dir / "basecolor.png")
    Image.fromarray((nrm_out * 255.0).round().astype(np.uint8), mode="RGB").save(out_dir / "normalGL.png")
    Image.fromarray((rgh_out * 255.0).round().astype(np.uint8), mode="L").save(out_dir / "roughness.png")
    Image.fromarray((ao_out * 255.0).round().astype(np.uint8), mode="L").save(out_dir / "ao.png")

    h16_p = pack_dir / "height16.png"
    if h16_p.is_file():
        h16 = np.asarray(Image.open(h16_p), dtype=np.float32) / 65535.0
        dh = res["delta_h_mm"].detach().cpu().numpy() / 22.0
        h_new = np.clip(h16 + dh, 0.0, 1.0)
        Image.fromarray((h_new * 65535.0).round().astype(np.uint16), mode="I;16").save(out_dir / "height16.png")
    if (pack_dir / "macro_disp16.png").is_file():
        shutil.copy2(pack_dir / "macro_disp16.png", out_dir / "macro_disp16.png")
    return {
        "mean_moss": round(float(res["moss_mask"].mean().item()), 4),
        "mean_salt": round(float(res["salt_mask"].mean().item()), 4),
        "mean_wet": round(float(res["wet_mask"].mean().item()), 4),
        "mean_roughness_before": round(float(rgh.mean()), 4),
        "mean_roughness_after": round(float(rgh_out.mean()), 4),
    }


def simulate_snowpack_accumulation(
    height_m: np.ndarray | torch.Tensor,
    climate_fields: dict[str, torch.Tensor],
    *,
    snow_depth_m: float = 1.25,
    freezing_frac: float = 0.28,
    wind_drift: float = 0.72,
    solar_melt: float = 0.38,
    cell_size_m: float = 0.50,
) -> dict[str, torch.Tensor]:
    """GPU wind-drifted snowpack, avalanche shedding & solar-aspect ablation solver.

    Models elevation lapse-rate freezing line, steep-cliff avalanche sloughing (>38 deg),
    windward scour -> leeward cornice drift advection, and south-slope solar meltwater slush.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(np.ascontiguousarray(height_m, dtype=np.float32) if isinstance(height_m, np.ndarray) else height_m, dtype=torch.float32, device=device)
    ny, nx = H.shape

    def _fit(t: torch.Tensor) -> torch.Tensor:
        t = t.to(device=device, dtype=torch.float32)
        if t.shape != (ny, nx):
            t = F.interpolate(t[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
        return t

    wx = _fit(climate_fields["wind_x"])
    wy = _fit(climate_fields["wind_y"])
    gust = _fit(climate_fields["gust_exposure"])

    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    dh_dx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * max(cell_size_m, 1e-3))
    dh_dy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * max(cell_size_m, 1e-3))
    slope = torch.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1e-8)
    slope_deg = torch.atan(slope) * (180.0 / math.pi)
    # Normal vector for solar aspect insolation (south-facing slopes +Y receive more sun -> faster melt!)
    inv_l = torch.rsqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1.0)
    n_south = (-dh_dy * inv_l).clamp(-1.0, 1.0)

    h_min = H.min()
    h_span = (H.max() - h_min).clamp_min(1e-4)
    h_norm = (H - h_min) / h_span

    # 1. Elevation thermal accumulation factor (temperature drops with altitude -> freezing line at freezing_frac)
    elev_acc = torch.sigmoid((h_norm - freezing_frac) * 10.5)
    # 2. Solar aspect ablation (south-facing slopes melt faster than shaded north couloirs!)
    solar_loss = (solar_melt * (0.55 + 0.45 * n_south) * (1.15 - 0.75 * h_norm)).clamp(0.0, 1.2)
    # Initialize snow strictly from elevation accumulation minus solar melt (NO non-conservative slope zero-clamp!)
    snow_d = (snow_depth_m * elev_acc - snow_depth_m * solar_loss * 0.75).clamp_min(0.0)

    # 3. Strictly mass-conserving wind-drift flux divergence + D8 avalanche redistribution!
    w_mag = torch.sqrt(wx * wx + wy * wy + 1e-6)
    h_sm = _gauss_blur(H, sigma=max(2.0, nx / 40.0))
    concavity = ((h_sm - H) / h_span.clamp_min(0.25) * 6.0).clamp(-1.0, 1.5)
    lee_shelter = (-(wx * dh_dx + wy * dh_dy) / (w_mag * (slope + 0.35))).clamp(-1.0, 1.0)
    # Modulate drift transport speed so snow sweeps off windward crests/gusty zones into lee hollows conservatively
    drift_mobility = (0.55 + 0.45 * gust - 0.35 * lee_shelter - 0.20 * concavity).clamp(0.12, 1.35)
    w_scale = max(float(w_mag.max().item()), 1e-3)
    wx_n = (wx / w_scale).clamp(-1.0, 1.0) * (0.24 * float(max(0.0, min(1.0, wind_drift)))) * drift_mobility
    wy_n = (wy / w_scale).clamp(-1.0, 1.0) * (0.24 * float(max(0.0, min(1.0, wind_drift)))) * drift_mobility
    tan_repose = math.tan(math.radians(38.0)) * cell_size_m
    tan_repose_d = tan_repose * 1.41421356

    # Run 10 conservative upwind wind-drift flux steps (closed zero-flux basin borders!)
    for _ in range(10):
        fx_pos = snow_d[:, :-1] * wx_n[:, :-1].clamp_min(0.0)
        fx_neg = snow_d[:, 1:] * (-wx_n[:, 1:]).clamp_min(0.0)
        net_x = fx_pos - fx_neg  # positive moves i -> i+1
        div_x = torch.zeros_like(snow_d)
        div_x[:, :-1] = div_x[:, :-1] - net_x
        div_x[:, 1:] = div_x[:, 1:] + net_x

        fy_pos = snow_d[:-1, :] * wy_n[:-1, :].clamp_min(0.0)
        fy_neg = snow_d[1:, :] * (-wy_n[1:, :]).clamp_min(0.0)
        net_y = fy_pos - fy_neg  # positive moves j -> j+1
        div_y = torch.zeros_like(snow_d)
        div_y[:-1, :] = div_y[:-1, :] - net_y
        div_y[1:, :] = div_y[1:, :] + net_y

        snow_d = (snow_d + div_x + div_y).clamp_min(0.0)

    # Run 28 strictly mass-conserving D8 avalanche sloughing steps (outflow == inflow!)
    for _ in range(28):
        S = H + snow_d
        # Compute positive excess surface drop over 38-deg repose angle to all 8 neighbors
        exL  = (S[:, 1:]   - S[:, :-1]  - tan_repose).clamp_min(0.0)
        exR  = (S[:, :-1]  - S[:, 1:]   - tan_repose).clamp_min(0.0)
        exU  = (S[1:, :]   - S[:-1, :]  - tan_repose).clamp_min(0.0)
        exD  = (S[:-1, :]  - S[1:, :]   - tan_repose).clamp_min(0.0)
        exUL = (S[1:, 1:]  - S[:-1, :-1] - tan_repose_d).clamp_min(0.0)
        exUR = (S[1:, :-1] - S[:-1, 1:] - tan_repose_d).clamp_min(0.0)
        exDL = (S[:-1, 1:] - S[1:, :-1] - tan_repose_d).clamp_min(0.0)
        exDR = (S[:-1, :-1] - S[1:, 1:] - tan_repose_d).clamp_min(0.0)

        pL  = F.pad(exL,  (1, 0, 0, 0)); pR  = F.pad(exR,  (0, 1, 0, 0))
        pU  = F.pad(exU,  (0, 0, 1, 0)); pD  = F.pad(exD,  (0, 0, 0, 1))
        pUL = F.pad(exUL, (1, 0, 1, 0)); pUR = F.pad(exUR, (0, 1, 1, 0))
        pDL = F.pad(exDL, (1, 0, 0, 1)); pDR = F.pad(exDR, (0, 1, 0, 1))

        ex_sum = pL + pR + pU + pD + pUL + pUR + pDL + pDR
        # Limit outflow to <= 0.45 * local snow_d and <= 0.45 * excess so steep cells never go negative or oscillate
        out_tot = torch.minimum(0.45 * snow_d, 0.25 * ex_sum)
        scale_f = torch.where(ex_sum > 1e-6, out_tot / ex_sum.clamp_min(1e-6), torch.zeros_like(ex_sum))

        fL  = pL  * scale_f; fR  = pR  * scale_f; fU  = pU  * scale_f; fD  = pD  * scale_f
        fUL = pUL * scale_f; fUR = pUR * scale_f; fDL = pDL * scale_f; fDR = pDR * scale_f

        inflow = (
            F.pad(fR[:, :-1], (1, 0, 0, 0))
            + F.pad(fL[:, 1:], (0, 1, 0, 0))
            + F.pad(fD[:-1, :], (0, 0, 1, 0))
            + F.pad(fU[1:, :], (0, 0, 0, 1))
            + F.pad(fDR[:-1, :-1], (1, 0, 1, 0))
            + F.pad(fDL[:-1, 1:], (0, 1, 1, 0))
            + F.pad(fUR[1:, :-1], (1, 0, 0, 1))
            + F.pad(fUL[1:, 1:], (0, 1, 0, 1))
        )
        snow_d = (snow_d - out_tot + inflow).clamp_min(0.0)

    snow_mask = (1.0 - torch.exp(-snow_d / max(0.08, snow_depth_m * 0.16))).clamp(0.0, 1.0)
    # Wind-scoured exposed snow crusts harden into glazed ice; melting fringes produce wet dark slush!
    ice_crust = (snow_mask * torch.sigmoid((gust - 0.42) * 8.0)).clamp(0.0, 1.0)
    slush_melt = (torch.exp(-((snow_mask - 0.32) / 0.22) ** 2) * (solar_melt > 0.15) * (0.4 + 0.6 * solar_loss)).clamp(0.0, 1.0)

    return {
        "snow_depth_m": snow_d,
        "snow_mask": snow_mask,
        "ice_crust_mask": ice_crust,
        "slush_melt_mask": slush_melt,
        "height_with_snow_m": H + snow_d * 0.45,
    }


def synthesize_water_pbr(
    water_depth_m: np.ndarray | torch.Tensor,
    flow_accum: np.ndarray | torch.Tensor,
    height_m: np.ndarray | torch.Tensor,
    cell_dx: float,
    *,
    tex_res: int = 512,
    turbidity: float = 0.18,
    seed: int = 515,
) -> dict[str, np.ndarray]:
    """First-principles shallow-water optical Beer-Lambert absorption, flow ripples & Froude riffle foam PBR."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    WD = torch.as_tensor(np.ascontiguousarray(water_depth_m, dtype=np.float32) if isinstance(water_depth_m, np.ndarray) else water_depth_m, dtype=torch.float32, device=device)
    FL = torch.as_tensor(np.ascontiguousarray(flow_accum, dtype=np.float32) if isinstance(flow_accum, np.ndarray) else flow_accum, dtype=torch.float32, device=device)
    H = torch.as_tensor(np.ascontiguousarray(height_m, dtype=np.float32) if isinstance(height_m, np.ndarray) else height_m, dtype=torch.float32, device=device)

    wd_hi = F.interpolate(WD[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0].clamp_min(0.0)
    fl_hi = F.interpolate(FL[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0].clamp_min(0.0)
    h_hi = F.interpolate(H[None, None], size=(tex_res, tex_res), mode="bicubic", align_corners=False)[0, 0]

    dx_hi = cell_dx * (float(H.shape[1]) / float(tex_res))
    hp = F.pad(h_hi[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * max(dx_hi, 1e-3))
    gy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * max(dx_hi, 1e-3))
    slope = torch.sqrt(gx * gx + gy * gy + 1e-8)

    # Beer-Lambert spectral attenuation: red absorbs 5x faster than blue-cyan in clear alpine snowmelt!
    sigma_rgb = torch.tensor([0.52 + 0.65 * turbidity, 0.16 + 0.42 * turbidity, 0.08 + 0.35 * turbidity], device=device).view(1, 1, 3)
    depth_eff = (wd_hi / wd_hi.quantile(0.98).clamp_min(1e-4)).clamp(0.0, 2.5) * 1.65
    trans = torch.exp(-depth_eff[..., None] * sigma_rgb).clamp(0.04, 1.0)
    c_bed = torch.tensor([0.24, 0.21, 0.17], device=device).view(1, 1, 3) ** 2.2
    c_deep = torch.tensor([0.025, 0.095, 0.145], device=device).view(1, 1, 3) ** 2.2 * (1.0 - 0.35 * turbidity) + torch.tensor([0.09, 0.10, 0.06], device=device).view(1, 1, 3) ** 2.2 * turbidity
    water_alb = c_bed * trans + c_deep * (1.0 - trans)

    # Aerated whitewater riffle foam where fast flow crosses steep rocky steps (proxy for Froude number > 0.7)
    fl_n = fl_hi / fl_hi.quantile(0.97).clamp_min(1e-4)
    rip = _periodic_weather_fbm(tex_res, tex_res, [(22, 0.45), (64, 0.35), (160, 0.20)], seed=seed, device=device)
    foam = (torch.sigmoid((slope * fl_n * 3.8 + 0.45 * rip - 0.82) * 9.0) * (depth_eff > 0.12).float()).clamp(0.0, 0.92)
    c_foam = torch.tensor([0.82, 0.84, 0.86], device=device).view(1, 1, 3) ** 2.2
    water_alb = torch.lerp(water_alb, c_foam, foam[..., None])

    # Capillary flow-aligned ripple normal perturbation
    rp = F.pad(rip[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
    rx = (rp[1:-1, 2:] - rp[1:-1, :-2]) * (0.28 + 0.55 * foam)
    ry = (rp[2:, 1:-1] - rp[:-2, 1:-1]) * (0.28 + 0.55 * foam)
    inv_r = torch.rsqrt(rx * rx + ry * ry + 1.0)
    nrm = (0.5 + 0.5 * torch.stack([-rx * inv_r, ry * inv_r, inv_r], dim=-1)).clamp(0.0, 1.0)
    rgh = (0.05 + 0.52 * foam + 0.06 * rip.clamp(0, 1)).clamp(0.04, 0.72)

    return {
        "albedo_lin": water_alb.detach().cpu().numpy().astype(np.float32),
        "normal_gl": nrm.detach().cpu().numpy().astype(np.float32),
        "roughness": rgh.detach().cpu().numpy().astype(np.float32),
        "foam_mask": foam.detach().cpu().numpy().astype(np.float32),
        "transmission": trans.detach().cpu().numpy().astype(np.float32),
    }
