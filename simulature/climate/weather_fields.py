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

    # Upsample discrete colony footprints & couple with crisp velvety micro-leaflet relief!
    col_hi = F.interpolate(biomass[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    micro_tuft = _periodic_weather_fbm(H, W, [(42, 0.34), (110, 0.38), (240, 0.28)], seed=4159, device=device)
    # Sharp lobed colony edge + plump hemispherical cushion dome (0..3.6 mm) + tiny leafy velvet sprouts
    edge = torch.sigmoid((col_hi + 0.22 * (micro_tuft - 0.5) - 0.22) * 14.0) * (moss_drive > 0.02).float()
    cushion_cov = (edge * (0.45 + 0.55 * torch.sqrt(col_hi.clamp_min(1e-5)))).clamp(0.0, 0.96)
    moss_h_mm = cushion_cov * (1.8 + 1.8 * micro_tuft)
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

    # 2. Porous moisture darkening (Beer-Lambert internal reflections) + water-film gloss drop
    wet_darken = torch.pow(bleached.clamp_min(1e-4), 1.0 + 0.68 * porosity * moist.clamp(0.0, 1.0).unsqueeze(-1))
    wet_albedo = torch.lerp(bleached, wet_darken * (1.0 - 0.28 * porosity * moist.clamp(0.0, 1.0).unsqueeze(-1)), moist.clamp(0.0, 1.0).unsqueeze(-1))

    # 3. Desbenoit ODLA 3D Bryophyte Moss Cushion Growth (real 3D tuft height + velvety color gradient!)
    if float(moss.max().item()) > 1e-4:
        moss_w, moss_h_mm = _simulate_odla_moss_cushions(moss, ao_t, device)
    else:
        moss_w = torch.zeros_like(moss)
        moss_h_mm = torch.zeros_like(moss)
    moss_tip = (moss_h_mm / 3.2).clamp(0.0, 1.0)
    moss_deep = torch.tensor([0.075, 0.145, 0.036], device=device).view(1, 1, 3) ** 2.2   # shadowed cushion base
    moss_mid  = torch.tensor([0.165, 0.265, 0.068], device=device).view(1, 1, 3) ** 2.2   # healthy chlorophyll olive
    moss_sun  = torch.tensor([0.335, 0.390, 0.125], device=device).view(1, 1, 3) ** 2.2   # sunlit velvety moss tips
    moss_col = torch.where(
        (moss_tip < 0.55)[..., None],
        torch.lerp(moss_deep, moss_mid, (moss_tip / 0.55).clamp(0, 1)[..., None]),
        torch.lerp(moss_mid, moss_sun, ((moss_tip - 0.55) / 0.45).clamp(0, 1)[..., None]),
    )
    weathered = torch.lerp(wet_albedo, moss_col, moss_w.unsqueeze(-1))

    # 4. Dorsey Capillary Evaporation Crystalline Salt Efflorescence (nucleates around pores & high-curvature ridges!)
    salt_micro = _periodic_weather_fbm(H, W, [(16, 0.28), (48, 0.38), (128, 0.34)], seed=4207, device=device)
    # Capillary evaporation accelerates along pore rims (local gradient of AO!) and windward exposed ridges
    ao_lap = (
        torch.roll(ao_t, 1, dims=0) + torch.roll(ao_t, -1, dims=0)
        + torch.roll(ao_t, 1, dims=1) + torch.roll(ao_t, -1, dims=1) - 4.0 * ao_t
    ).abs()
    pore_rim = (ao_lap * 14.0).clamp(0.0, 1.0)
    cryst_bloom = torch.sigmoid((salt_micro + 0.35 * pore_rim - 0.44) * 7.5)
    salt_w = (salt * (0.38 + 0.62 * ao_t) * (0.35 + 1.15 * cryst_bloom) * 0.68).clamp(0.0, 0.86)
    salt_h_mm = salt_w * (0.45 + 0.85 * salt_micro)
    salt_col = torch.tensor([0.88, 0.87, 0.83], device=device).view(1, 1, 3) ** 2.2
    out_alb = torch.lerp(weathered, salt_col, salt_w.unsqueeze(-1)).clamp(0.0, 1.0)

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
        # Reoriented Normal Mapping (RNM) combines substrate relief with 3D moss/salt crystal normals!
        t = torch.stack([bn[..., 0], bn[..., 1], bn[..., 2] + 1.0], dim=-1)
        u = torch.stack([-dn[..., 0], -dn[..., 1], dn[..., 2]], dim=-1)
        dot_tu = (t * u).sum(dim=-1, keepdim=True)
        rnm = t * (dot_tu / t[..., 2:3].clamp_min(1e-4)) - u
        # Thick moss cushions blanket underlying stone normals smoothly while thin salt follows substrate
        rnm = torch.lerp(rnm, dn, (moss_w * 0.72).clamp(0.0, 0.80)[..., None])
        rnm = rnm / torch.linalg.norm(rnm, dim=-1, keepdim=True).clamp_min(1e-5)
        out_nrm = (rnm * 0.5 + 0.5).clamp(0.0, 1.0)
    else:
        out_nrm = (dn * 0.5 + 0.5).clamp(0.0, 1.0)

    # Cushion contact shadow AO: raised moss pads cast real ambient occlusion around their base margins!
    h_blur = _gauss_blur(delta_h_mm, sigma=max(1.5, float(H) / 180.0))
    pad_ao = torch.exp(-(h_blur - delta_h_mm).clamp_min(0.0) * 0.42).clamp(0.42, 1.0)
    out_ao = (ao_t * pad_ao * (1.0 - 0.14 * moss_w * (1.0 - moss_tip))).clamp(0.05, 1.0)
    # Couple cushion contact shadow subtly into albedo crevices
    out_alb = (out_alb * (0.76 + 0.24 * pad_ao[..., None])).clamp(0.0, 1.0)

    wet_rgh = torch.lerp(rgh, (rgh * 0.30).clamp(0.04, 0.35), (0.65 * moist + 0.75 * water_film).clamp(0.0, 1.0))
    out_rgh = torch.lerp(wet_rgh, torch.full_like(rgh, 0.94), moss_w * 0.85)
    out_rgh = torch.lerp(out_rgh, torch.full_like(rgh, 0.91), salt_w * 0.72).clamp(0.03, 0.99)

    return {
        "albedo_lin": out_alb,
        "normal_gl": out_nrm,
        "roughness": out_rgh,
        "ao": out_ao,
        "delta_h_mm": delta_h_mm,
        "moss_mask": moss_w,
        "salt_mask": salt_w,
        "wet_mask": moist.clamp(0.0, 1.0),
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
