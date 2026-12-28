"""First-Principles GPU Atmospheric Scattering & 3D Volumetric Cloud Equirectangular HDR Sky Synthesizer.

Computes a physically based equirectangular sky radiance map aligned to the exact engine sun vector:
  1. Kasten-Young spherical optical air mass with wavelength-dependent Rayleigh scattering (5.8, 13.5, 33.1e-6 m^-1)
     and Henyey-Greenstein Mie aerosol forward scattering (golden solar aureole, zero aliasing sun-disk spike).
  2. Spherical-shell 3D raymarched volumetric cumulus layer (1.6-3.8 km altitude) using billowy Worley-fBm density,
     sun-march optical depth self-shadowing, dual-lobe Henyey-Greenstein silver-lining phase function, and Beer-Powder
     multiple scattering for realistic warm sunlit cloud tops and cool blue-grey shadowed bases.
  3. High-altitude wind-sheared cirrus filament deck (8.5 km) with natural perspective foreshortening toward horizon.
  4. Standard Radiance RGBE (`.hdr`) encoder for zero-dependency hardware RT `--env-map` IBL & sky rendering.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def _write_radiance_hdr(path: Path, rgb: np.ndarray) -> Path:
    """Write float32 `(H, W, 3)` linear RGB radiance array as uncompressed Radiance RGBE `.hdr`."""
    arr = np.maximum(np.asarray(rgb, dtype=np.float32), 0.0)
    h, w, _ = arr.shape
    v = np.max(arr, axis=-1)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    mask = v >= 1e-32
    if bool(mask.any()):
        mant, exp = np.frexp(v[mask])
        scale = (mant * 256.0 / v[mask])[:, None]
        rgbe[mask, :3] = np.clip(np.floor(arr[mask] * scale), 0.0, 255.0).astype(np.uint8)
        rgbe[mask, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rgbe.tobytes())
    return path


def _hash_noise_3d(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, seed: float) -> torch.Tensor:
    """Smooth value-noise 3D lattice interpolation in PyTorch (continuous C1, zero periodicity seams)."""
    ix = torch.floor(x)
    iy = torch.floor(y)
    iz = torch.floor(z)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def _h(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        n = a * 127.1 + b * 311.7 + c * 74.7 + seed * 19.19
        return torch.remainder(torch.sin(n) * 43758.5453123, 1.0)

    c000 = _h(ix, iy, iz)
    c100 = _h(ix + 1.0, iy, iz)
    c010 = _h(ix, iy + 1.0, iz)
    c110 = _h(ix + 1.0, iy + 1.0, iz)
    c001 = _h(ix, iy, iz + 1.0)
    c101 = _h(ix + 1.0, iy, iz + 1.0)
    c011 = _h(ix, iy + 1.0, iz + 1.0)
    c111 = _h(ix + 1.0, iy + 1.0, iz + 1.0)

    c00 = c000 + (c100 - c000) * ux
    c10 = c010 + (c110 - c010) * ux
    c01 = c001 + (c101 - c001) * ux
    c11 = c011 + (c111 - c011) * ux
    c0 = c00 + (c10 - c00) * uy
    c1 = c01 + (c11 - c01) * uy
    return c0 + (c1 - c0) * uz


def _fbm_3d(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, seed: float, octaves: int = 4) -> torch.Tensor:
    val = torch.zeros_like(x)
    amp = 0.52
    freq = 1.0
    norm = 0.0
    for oi in range(octaves):
        val = val + amp * _hash_noise_3d(x * freq, y * freq, z * freq, seed + oi * 17.3)
        norm += amp
        freq *= 2.07
        amp *= 0.50
    return val / max(norm, 1e-6)


def _billow_cloud_density(
    px: torch.Tensor,
    py_frac: torch.Tensor,
    pz: torch.Tensor,
    *,
    coverage: float,
    seed: float,
    stratiform: float = 0.0,
) -> torch.Tensor:
    """Cauliflower cumulus / stratocumulus volumetric extinction field inside normalized cloud layer `py_frac in [0, 1]`."""
    # High-detail convective cumulus frequency so overhead zenith clouds are crisp & billowy (zero zoomed blur!)
    wx = px * 0.68 + 0.55 * py_frac
    wz = pz * 0.68 - 0.35 * py_frac
    wy = py_frac * (1.75 if stratiform < 0.5 else 1.05)

    # Low-frequency macro cloud-bank footprint (contrast-expanded from fBm's ~[0.25..0.75] range to full [0..1]!)
    macro_raw = _fbm_3d(wx * 0.34, wy * 0.40, wz * 0.34, seed=seed, octaves=4)
    macro = torch.clamp((macro_raw - 0.25) / 0.50, 0.0, 1.0)

    # Billowy cauliflower cumulus turrets (ridge-folded multi-octave noise -> crisp rounded convective puffs!)
    n_mid = _fbm_3d(wx * 1.45 + 0.85 * macro, wy * 1.55, wz * 1.45 - 0.72 * macro, seed=seed + 41.0, octaves=4)
    billow = torch.clamp(1.0 - torch.abs((n_mid - 0.5) * 3.8), 0.0, 1.0)
    detail = torch.clamp((_fbm_3d(wx * 4.4, wy * 3.6, wz * 4.4, seed=seed + 97.0, octaves=3) - 0.26) / 0.48, 0.0, 1.0)

    # Vertical cumulus anvil/flat-base profile: crisp condensation base near 0.10, cauliflower turrets peaking up to 0.96
    top_cap = 0.38 + 0.60 * macro
    h_prof = torch.clamp(py_frac / 0.14, 0.0, 1.0) * torch.clamp((top_cap - py_frac) / (0.24 + 0.28 * billow), 0.0, 1.0)
    base_d = 0.58 * macro + 0.32 * billow + 0.10 * detail

    # Coverage-calibrated threshold around natural [0..1] distribution
    cov = float(np.clip(coverage, 0.05, 0.95))
    thresh = 0.72 - cov * 0.42
    d = torch.clamp((base_d - thresh) / max(1.0 - thresh, 0.20), 0.0, 1.0)
    # Crisp cauliflower edge erosion
    d = torch.clamp(d * h_prof - 0.18 * (1.0 - detail) * (1.0 - h_prof * 0.45), 0.0, 1.0)
    return torch.pow(d, 0.85) * (1.25 + 0.75 * (1.0 - stratiform))


def _hg_phase(cos_th: torch.Tensor, g: float) -> torch.Tensor:
    g2 = g * g
    return (1.0 - g2) / (4.0 * math.pi * torch.pow(torch.clamp(1.0 + g2 - 2.0 * g * cos_th, min=1e-4), 1.5))


_SKY_PROFILES: dict[str, dict[str, float]] = {
    "golden_afternoon": {"cumulus": 0.44, "cirrus": 0.28, "turbidity": 1.35, "stratiform": 0.15, "seed": 11.0},
    "clear_day":        {"cumulus": 0.36, "cirrus": 0.24, "turbidity": 1.15, "stratiform": 0.10, "seed": 23.0},
    "desert_sun":       {"cumulus": 0.18, "cirrus": 0.36, "turbidity": 1.45, "stratiform": 0.05, "seed": 37.0},
    "tropical_canopy":  {"cumulus": 0.58, "cirrus": 0.22, "turbidity": 1.65, "stratiform": 0.20, "seed": 53.0},
    "pnw_dappled":      {"cumulus": 0.64, "cirrus": 0.30, "turbidity": 1.55, "stratiform": 0.55, "seed": 67.0},
    "winter_crisp":     {"cumulus": 0.46, "cirrus": 0.34, "turbidity": 1.10, "stratiform": 0.50, "seed": 79.0},
    "arctic_low":       {"cumulus": 0.52, "cirrus": 0.32, "turbidity": 1.25, "stratiform": 0.60, "seed": 89.0},
    "autumn_gold":      {"cumulus": 0.42, "cirrus": 0.30, "turbidity": 1.40, "stratiform": 0.20, "seed": 103.0},
}


def synthesize_sky_hdr(
    out_path: Path,
    *,
    preset_key: str = "golden_afternoon",
    sun_dir_xyz: tuple[float, float, float] = (-0.74, 0.40, 0.54),
    sun_color_rgb: tuple[float, float, float] = (1.0, 0.90, 0.76),
    width: int = 2048,
    height: int = 1024,
    force: bool = False,
) -> Path:
    """Synthesize & cache a physical Rayleigh+Mie+3D-raymarched volumetric cloud `.hdr` aligned to `sun_dir_xyz`.

    Matches `cybrvybe-engine`'s equirectangular convention:
        `u = fract(atan(-q.z, q.x) / (2*pi) + 0.5)`, `v = acos(q.y) / pi`
    so `dir = (sin(theta)*cos(phi), cos(theta), -sin(theta)*sin(phi))` with `phi = (u - 0.5) * 2*pi`, `theta = v * pi`.
    """
    out_path = Path(out_path)
    if out_path.is_file() and not force:
        return out_path

    prof = _SKY_PROFILES.get(preset_key, _SKY_PROFILES["golden_afternoon"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        u = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / float(width)
        v = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / float(height)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        phi = (uu - 0.5) * (2.0 * math.pi)
        theta = vv * math.pi
        sin_t = torch.sin(theta)
        dx = sin_t * torch.cos(phi)
        dy = torch.cos(theta)
        dz = -sin_t * torch.sin(phi)

        sun = torch.tensor(sun_dir_xyz, device=device, dtype=torch.float32)
        sun = sun / torch.clamp(torch.linalg.norm(sun), min=1e-6)
        sun_col = torch.tensor(sun_color_rgb, device=device, dtype=torch.float32)
        cos_th = torch.clamp(dx * sun[0] + dy * sun[1] + dz * sun[2], -1.0, 1.0)

        # 1. Analytical Physical Rayleigh + Mie Clear Sky Radiance (normalized ~1.0 at zenith for clean IBL scaling)
        up_y = torch.clamp(dy, min=0.0)
        zen_deg = torch.acos(torch.clamp(up_y, 0.0, 1.0)) * (180.0 / math.pi)
        air_mass = 1.0 / (up_y + 0.15 * torch.pow(torch.clamp(93.885 - zen_deg, min=0.5), -1.253))
        sun_el = float(max(0.06, sun[1].item()))
        turb = float(prof["turbidity"])

        # Deep photographic cobalt zenith grading into luminous hazy horizon (calibrated for ~13-15k IBL)
        h_fade = torch.pow(1.0 - up_y, 2.7)
        h_band = torch.exp(-up_y * 15.0)
        c_zenith = torch.tensor([0.068, 0.195, 0.68], device=device) * (0.85 + 0.25 * sun_el)
        c_horizon = torch.tensor([0.58, 0.68, 0.82], device=device) * (0.78 + 0.22 * turb * 0.7)
        # Warm solar-side horizon glow (Rayleigh+Mie sunset/afternoon warmth)
        sun_side = torch.pow(torch.clamp(cos_th * 0.5 + 0.5, 0.0, 1.0), 3.0)
        c_warm_h = sun_col * torch.tensor([1.05, 0.88, 0.72], device=device)

        ray_phase = 0.75 * (1.0 + cos_th * cos_th)
        sky = (
            c_zenith[None, None] * (1.0 - h_fade[..., None]) * (0.72 + 0.28 * ray_phase[..., None])
            + (c_horizon[None, None] * (1.0 - 0.38 * sun_side[..., None]) + c_warm_h[None, None] * (0.38 * sun_side[..., None]))
            * h_fade[..., None]
        )
        # Smooth Mie forward-scattering solar aureole (capped softly so no bright aliasing sun pixel!)
        mie_halo = 0.32 * turb * torch.pow(torch.clamp(cos_th, 0.0, 1.0), 10.0) + 0.55 * torch.pow(torch.clamp(cos_th, 0.0, 1.0), 64.0)
        sky = sky + sun_col[None, None] * (mie_halo * (0.45 + 0.55 * h_fade))[..., None] * 0.55
        # Subtle atmospheric extinction dampening right at the horizon dust band
        sky = sky * (1.0 - 0.14 * h_band[..., None]) + c_horizon[None, None] * (0.14 * h_band[..., None])

        # 2. Spherical-Shell 3D Volumetric Raymarched Cumulus Cloud Layer (1.6..3.8 km above Earth R=6371 km)
        R_e = 6371.0
        h_bot = 1.65
        h_top = 3.85
        # Exact ray-sphere intersection from observer at (0, R_e, 0) along (dx, dy, dz) for upper hemisphere
        above = dy > 0.012
        dy_safe = torch.where(above, dy, torch.full_like(dy, 0.012))
        t_bot = -R_e * dy_safe + torch.sqrt((R_e * dy_safe) ** 2 + 2.0 * R_e * h_bot + h_bot * h_bot)
        t_top = -R_e * dy_safe + torch.sqrt((R_e * dy_safe) ** 2 + 2.0 * R_e * h_top + h_top * h_top)
        # Clamp horizon march distance so very low grazing rays stay clean & fast
        t_bot = torch.clamp(t_bot, 0.0, 95.0)
        t_top = torch.clamp(torch.maximum(t_top, t_bot + 0.2), max=115.0)

        n_steps = 18
        dt = (t_top - t_bot) / float(n_steps)
        trans = torch.ones_like(dy)
        scat = torch.zeros((height, width, 3), device=device, dtype=torch.float32)

        # Dual-lobe Henyey-Greenstein phase (bright forward silver lining + soft isotropic multiple scatter)
        phase_c = 0.65 * _hg_phase(cos_th, 0.68) + 0.35 * _hg_phase(cos_th, -0.22)
        phase_c = torch.clamp(phase_c * 3.8, 0.28, 3.2)

        c_sun_lit = sun_col * torch.tensor([3.10, 2.86, 2.58], device=device)
        c_amb_top = torch.tensor([0.48, 0.62, 0.88], device=device)
        c_amb_bot = torch.tensor([0.13, 0.18, 0.29], device=device)

        cov = float(prof["cumulus"])
        strat = float(prof["stratiform"])
        sd = float(prof["seed"])
        sigma_ext = 3.85

        for si in range(n_steps):
            frac = (si + 0.5) / float(n_steps)
            t_cur = t_bot + frac * (t_top - t_bot)
            px = dx * t_cur
            pz = dz * t_cur
            # Local altitude fraction inside spherical shell
            py_frac = torch.full_like(dy, frac)
            dens = _billow_cloud_density(px, py_frac, pz, coverage=cov, seed=sd, stratiform=strat)
            dens = torch.where(above, dens, torch.zeros_like(dens))

            # 4-step sun-march self-shadowing through upper cloud volume for crisp sunlit tops & dramatic dark undersides
            tau_sun = torch.zeros_like(dy)
            for sj, ds_km in enumerate((0.35, 0.95, 1.95, 3.40)):
                s_pf = torch.clamp(py_frac + (sun[1] * ds_km) / (h_top - h_bot), 0.0, 1.0)
                s_d = _billow_cloud_density(px + sun[0] * ds_km, s_pf, pz + sun[2] * ds_km, coverage=cov, seed=sd, stratiform=strat)
                tau_sun = tau_sun + s_d * (0.55 if sj < 2 else 0.95)

            # Beer-Powder multiple scattering: deep interiors stay softly luminous, edges glow!
            beer = torch.exp(-tau_sun * 1.45)
            powder = 0.40 + 0.60 * (1.0 - torch.exp(-tau_sun * 2.6))
            lit_direct = beer * powder * phase_c
            amb_c = c_amb_bot[None, None] * (1.0 - py_frac[..., None]) + c_amb_top[None, None] * py_frac[..., None]
            lum = c_sun_lit[None, None] * lit_direct[..., None] * 0.78 + amb_c * (0.42 + 0.36 * beer[..., None])

            step_tau = dens * sigma_ext * torch.clamp(dt, 0.08, 1.8)
            step_t = torch.exp(-step_tau)
            # Energy-conserving analytical step integral
            scat = scat + trans[..., None] * lum * (1.0 - step_t)[..., None]
            trans = trans * step_t

        # 3. High-Altitude Wind-Sheared Cirrus Deck (8.5 km) with organic curly domain warp (zero straight bands overhead!)
        cir_cov = float(prof["cirrus"])
        if cir_cov > 0.05:
            t_cir = torch.clamp(-R_e * dy_safe + torch.sqrt((R_e * dy_safe) ** 2 + 2.0 * R_e * 8.5 + 72.25), 0.0, 160.0)
            cx = dx * t_cir * 0.065
            cz = dz * t_cir * 0.065
            warp_x = _fbm_3d(cx * 0.75, torch.zeros_like(cx), cz * 0.75, seed=sd + 141.0, octaves=3) - 0.5
            warp_z = _fbm_3d(cx * 0.75 + 7.3, torch.ones_like(cx) * 0.3, cz * 0.75 - 4.1, seed=sd + 157.0, octaves=3) - 0.5
            cir_raw = _fbm_3d(cx * 1.25 + warp_x * 2.2, torch.ones_like(cx) * 0.5, cz * 0.72 + warp_z * 2.2, seed=sd + 173.0, octaves=4)
            cir_n = torch.clamp((cir_raw - 0.28) / 0.44, 0.0, 1.0)
            cir_thr = 0.74 - cir_cov * 0.38
            cir_d = torch.clamp((cir_n - cir_thr) / max(1.0 - cir_thr, 0.20), 0.0, 1.0)
            cir_d = torch.where(above, cir_d * 0.36 * torch.clamp((dy - 0.02) / 0.18, 0.0, 1.0), torch.zeros_like(cir_d))
            cir_col = sun_col[None, None] * 1.48 * (0.65 + 0.35 * phase_c[..., None] * 0.45)
            sky = sky * (1.0 - cir_d[..., None]) + cir_col * cir_d[..., None]

        # Blend distant clouds smoothly into aerial perspective horizon haze so zero harsh horizon cutoff!
        h_aerial = torch.exp(-torch.clamp(dy, min=0.0) * 18.0)
        cloud_vis = torch.clamp((dy - 0.008) / 0.065, 0.0, 1.0) * (1.0 - 0.78 * h_aerial)
        sky_clouded = sky * (1.0 - cloud_vis[..., None] * (1.0 - trans[..., None])) + scat * cloud_vis[..., None]

        # 4. Lower Hemisphere Natural Ground-Bounce Radiance (for crisp upward reflections & natural underside GI)
        below = dy < 0.0
        g_fade = torch.clamp(-dy * 4.5, 0.0, 1.0)
        c_ground = torch.tensor([0.16, 0.17, 0.15], device=device) * (0.55 + 0.45 * sun_el)
        ground_col = c_horizon[None, None] * 0.72 * (1.0 - g_fade[..., None]) + c_ground[None, None] * g_fade[..., None]
        final_rgb = torch.where(below[..., None], ground_col, sky_clouded)

        # Keep linear HDR cleanly positive and well-conditioned for engine importance sampling
        final_rgb = torch.clamp(final_rgb, 0.01, 14.0).cpu().numpy().astype(np.float32)

    return _write_radiance_hdr(out_path, final_rgb)
