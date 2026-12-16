"""Simulature Phase 3 — True Cellular (20 um) Wood Anatomy & Microbiological Fungal Spalting.

Simulates wood down to the discrete cellular and microbiological scale on RTX 4060 CUDA:
  1. Discrete biological cell geometry (1.95 um/px over 4x4 mm cross-section):
     - Softwood (Scots Pine): cambial radial tracheid files (26-38 um tangential, seasonal
       earlywood->latewood radial compression & wall thickening 2.4 -> 7.6 um), hollow lumens,
       lignin-rich middle lamella, S2 microfibril angle (MFA), uniseriate rays & resin canals.
     - Hardwood (Sugar Maple / Spalted Maple): discrete vessel pores (65-115 um), thick-walled
       libriform fibers (15-20 um), and cellular multiseriate medullary rays.
  2. Coupled Anisotropic Microbiological PDE Solver (Trametes / Xylaria + Ophiostoma):
     - Multi-genotype competing white-rot colonies growing 6.5x faster through open lumens & rays
       than across dense latewood cell walls.
     - Antagonistic inter-colony black melanin deposition (pseudosclerotial zone lines) plugging
       cell walls at colony boundaries (C_i * C_j > 0).
     - Enzymatic lignin peroxidase white-rot bleaching & cell-wall thinning.
     - Ophiostoma blue-stain colonization preferentially following medullary rays & vessel lumens.
  3. Multi-Scale Macro Homogenization:
     - Couples the 3D virtual trunk fiber tensor T(x,y,z) from wood_physics.py with the living
       anisotropic fungal spalting PDE to generate macro 2K Spalted Maple 6-channel PBR packs.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pbr_io import save_maps
import wood_physics as wp

ROOT = Path(__file__).resolve().parent


def _smoothstep(e0: float | torch.Tensor, e1: float | torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    diff = e1 - e0
    denom = diff.clamp_min(1e-6) if isinstance(diff, torch.Tensor) else max(diff, 1e-6)
    t = torch.clamp((x - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur2d(x: torch.Tensor, sigma: float, circular: bool = False) -> torch.Tensor:
    if sigma <= 0.15:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    c = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (c / sigma) ** 2)
    k = k / k.sum()
    t = x.unsqueeze(0).unsqueeze(0)
    mode = "circular" if circular else "reflect"
    t = F.pad(t, (r, r, 0, 0), mode=mode)
    t = F.conv2d(t, k.view(1, 1, 1, -1))
    t = F.pad(t, (0, 0, r, r), mode=mode)
    t = F.conv2d(t, k.view(1, 1, -1, 1))
    return t[0, 0]


def _noise2d(h: int, w: int, gh: int, gw: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    base = torch.randn((1, 1, max(2, gh), max(2, gw)), generator=gen, device=device, dtype=torch.float32)
    return F.interpolate(base, size=(h, w), mode="bicubic", align_corners=False)[0, 0]


def _voronoi_cells(
    x_mm: torch.Tensor,
    y_mm: torch.Tensor,
    cell_w_mm: float,
    cell_h_mm: float,
    jitter_x: float,
    jitter_y: float,
    gen: torch.Generator,
    seed_w: int = 192,
    seed_h: int = 192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU discrete cellular tessellation returning (edge_dist_mm, center_dist_mm, cell_trait)."""
    device = x_mm.device
    gx = x_mm / cell_w_mm
    gy = y_mm / cell_h_mm
    ix = gx.floor().long()
    iy = gy.floor().long()
    fx = gx - ix.float()
    fy = gy - iy.float()

    # Periodic hash table for cell centers & biological traits
    tbl = torch.rand((3, seed_h, seed_w), device=device, generator=gen)
    d1 = torch.full_like(x_mm, 1e6)
    d2 = torch.full_like(x_mm, 1e6)
    trait = torch.zeros_like(x_mm)
    scale_ratio = cell_h_mm / max(cell_w_mm, 1e-6)

    for oy in (-1, 0, 1):
        ny = (iy + oy).remainder(seed_h)
        for ox in (-1, 0, 1):
            nx = (ix + ox).remainder(seed_w)
            px = ox + 0.5 + (tbl[0, ny, nx] - 0.5) * 2.0 * jitter_x
            py = oy + 0.5 + (tbl[1, ny, nx] - 0.5) * 2.0 * jitter_y
            dx = (fx - px) * cell_w_mm
            dy = (fy - py) * cell_h_mm
            dist = torch.sqrt(dx * dx + dy * dy + 1e-10)
            is_near = dist < d1
            d2 = torch.where(is_near, d1, torch.minimum(d2, dist))
            d1 = torch.where(is_near, dist, d1)
            trait = torch.where(is_near, tbl[2, ny, nx], trait)

    # Approximate signed distance to cell boundary (half Voronoi bisector gap)
    edge_dist_mm = 0.5 * (d2 - d1)
    return edge_dist_mm, d1, trait


def run_fungal_spalting_pde(
    conduct_x: torch.Tensor,
    conduct_y: torch.Tensor,
    wall_density: torch.Tensor,
    ray_mask: torch.Tensor,
    vessel_mask: torch.Tensor,
    n_colonies: int = 5,
    steps: int = 750,
    seed: int = 909,
    sim_res: tuple[int, int] = (256, 256),
) -> dict[str, torch.Tensor]:
    """Coupled anisotropic microbiological PDE for competing white-rot + blue-stain fungi.

    Models:
      - Multi-genotype fungal colonization (Trametes versicolor / Xylaria polymorpha)
        advancing anisotropically along lumens/vessels/rays (conduct_x, conduct_y).
      - Antagonistic inter-colony black melanin secretion (pseudosclerotial zone lines)
        strictly where distinct genotypes collide (C_i * C_j) and deposit insoluble dark pigment
        inside local cell walls.
      - White-rot enzymatic delignification (lignin peroxidase bleaching & wall thinning).
      - Ophiostoma blue-stain fungus preferentially colonizing medullary ray parenchyma & vessels.
    """
    device = wall_density.device
    orig_h, orig_w = wall_density.shape
    sh, sw = sim_res
    rng = np.random.default_rng(seed)

    def down(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t[None, None], size=(sh, sw), mode="bilinear", align_corners=False)[0, 0]

    def up(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t[None, None], size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0]

    kx = down(conduct_x).clamp(0.08, 1.0)
    ky = down(conduct_y).clamp(0.08, 1.0)
    wden = down(wall_density).clamp(0.0, 1.0)
    rays = down(ray_mask).clamp(0.0, 1.0)
    vess = down(vessel_mask).clamp(0.0, 1.0)

    # Organic substrate heterogeneity (moisture & extractives slightly bias growth fronts)
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    moist = 0.65 + 0.45 * torch.tanh(_noise2d(sh, sw, 10, 10, gen, device) * 1.1
                                     + 0.55 * _noise2d(sh, sw, 26, 26, gen, device))
    moist = moist.clamp(0.25, 1.35)

    # Initialize competing white-rot colonies C[k] across the domain so genuine fronts collide
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, sh, device=device),
        torch.linspace(0.0, 1.0, sw, device=device),
        indexing="ij",
    )
    C = torch.zeros((n_colonies, sh, sw), device=device, dtype=torch.float32)
    centers = [
        (0.18 + rng.uniform(-0.05, 0.05), 0.22 + rng.uniform(-0.06, 0.06)),
        (0.54 + rng.uniform(-0.06, 0.06), 0.18 + rng.uniform(-0.05, 0.05)),
        (0.84 + rng.uniform(-0.05, 0.05), 0.34 + rng.uniform(-0.06, 0.06)),
        (0.28 + rng.uniform(-0.06, 0.06), 0.78 + rng.uniform(-0.05, 0.05)),
        (0.74 + rng.uniform(-0.06, 0.06), 0.76 + rng.uniform(-0.05, 0.05)),
        (0.48 + rng.uniform(-0.06, 0.06), 0.54 + rng.uniform(-0.06, 0.06)),
    ]
    for k in range(n_colonies):
        cx, cy = centers[k % len(centers)]
        if k >= len(centers):
            cx, cy = float(rng.uniform(0.12, 0.88)), float(rng.uniform(0.12, 0.88))
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        C[k] = torch.exp(-r2 / (0.045 ** 2))

    # Ophiostoma blue-stain inocula near sapwood edges / rays
    B = torch.zeros((sh, sw), device=device, dtype=torch.float32)
    for _ in range(4):
        bx, by = float(rng.uniform(0.08, 0.92)), float(rng.uniform(0.08, 0.92))
        B = torch.maximum(B, torch.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (0.055 ** 2)))

    nutrient = torch.ones((sh, sw), device=device, dtype=torch.float32)
    melanin = torch.zeros((sh, sw), device=device, dtype=torch.float32)
    decay = torch.zeros((sh, sw), device=device, dtype=torch.float32)

    dt = 0.22
    # Anisotropic Fisher-KPP + antagonistic melanin barrier PDE (explicit stable CFL)
    for _ in range(steps):
        c_sum = C.sum(dim=0)
        c_sq = (C * C).sum(dim=0)
        # Antagonistic overlap strictly > 0 ONLY where >= 2 fungal genotypes collide!
        antag = 0.5 * (c_sum * c_sum - c_sq).clamp_min(0.0)

        # Irreversible melanin pseudosclerotial plate secretion along territory collision fronts
        mel_prod = antag * (1.0 - melanin) * (0.60 + 0.40 * wden) * 2.4
        melanin = (melanin + mel_prod).clamp(0.0, 1.0)

        # Melanin barrier blocks further cross-colony invasion
        barrier = (1.0 - 0.95 * melanin).clamp(0.03, 1.0)
        dx_k = (kx * barrier * moist).clamp(0.02, 1.0)
        dy_k = (ky * barrier * moist).clamp(0.02, 1.0)

        C_pad = F.pad(C.unsqueeze(1), (1, 1, 1, 1), mode="reflect").squeeze(1)
        lap_C = dx_k * (C_pad[:, 1:-1, 2:] + C_pad[:, 1:-1, :-2] - 2.0 * C) + dy_k * (C_pad[:, 2:, 1:-1] + C_pad[:, :-2, 1:-1] - 2.0 * C)

        other_C = c_sum.unsqueeze(0) - C
        growth = 0.34 * C * (1.0 - c_sum.unsqueeze(0)).clamp_min(0.0) * (0.40 + 0.60 * nutrient) * moist
        exclusion = 0.42 * C * other_C
        C = (C + dt * (0.95 * lap_C + growth - exclusion)).clamp(0.0, 1.0)

        # Enzymatic white-rot delignification in colonized cores (excluding melanin barriers)
        mature = (c_sum - 0.35).clamp_min(0.0) * (1.0 - melanin)
        decay = (decay + 0.0055 * mature * moist * (1.0 - decay)).clamp(0.0, 1.0)
        nutrient = (nutrient - 0.0012 * c_sum * nutrient).clamp(0.20, 1.0)

        # Ophiostoma blue-stain fungus preferentially tracks medullary rays & open vessels
        B_pad = F.pad(B[None, None], (1, 1, 1, 1), mode="reflect")[0, 0]
        bx_k = (0.28 + 0.72 * rays + 0.55 * vess) * barrier
        by_k = (0.20 + 0.45 * vess) * barrier
        lap_B = bx_k * (B_pad[1:-1, 2:] + B_pad[1:-1, :-2] - 2.0 * B) + by_k * (B_pad[2:, 1:-1] + B_pad[:-2, 1:-1] - 2.0 * B)
        b_grow = 0.16 * B * (1.0 - B) * (0.35 + 0.90 * rays + 0.70 * vess) * (1.0 - 0.65 * decay)
        B = (B + dt * (0.78 * lap_B + b_grow)).clamp(0.0, 1.0)

    # Extract crisp calligraphic pseudosclerotial zone-line ridge along the true
    # territory boundary where the top-2 competing fungal genotypes equalize (|C_1 - C_2| ~ 0)!
    top2, _ = torch.topk(C, k=2, dim=0)
    boundary_gap = (top2[0] - top2[1]).abs()
    active_front = (top2[0] > 0.10).float() * (top2[1] > 0.015).float()
    # Clean organic ridge modulated by accumulated melanin deposition
    ridge = torch.exp(-((boundary_gap / 0.36) ** 2)) * active_front * _smoothstep(0.015, 0.16, melanin)
    # Sharpen pseudosclerotial melanin plate to crisp organic zone-line ink ribbon (0.8-2.0 mm)
    zone_raw = up(ridge)
    zone_line = _smoothstep(0.05, 0.34, zone_raw)
    white_rot = up(decay)
    blue_stain = up(B) * (1.0 - 0.75 * zone_line)
    colony_id = up(torch.argmax(C, dim=0).float() / max(1, n_colonies - 1))

    return {
        "zone_line": zone_line,
        "white_rot": white_rot,
        "blue_stain": blue_stain,
        "colony_map": colony_id,
    }


def generate_softwood_cellular_4mm(out_dir: Path, res: int = 2048, fov_mm: float = 4.0, seed: int = 747) -> dict:
    """True 1.95 um/px discrete cellular Scots Pine cross-section (tracheids, lumens, rays, resin canals)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)

    # Coordinate grid in millimeters (X = radial growth direction, Y = tangential)
    lin = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / res * fov_mm
    Y_mm, X_mm = torch.meshgrid(lin, lin, indexing="ij")
    um_per_px = (fov_mm * 1000.0) / res

    # Subtle ring curvature + natural biological ring-width waviness (2.3 annual rings in 4.0 mm)
    ring_wobble = 0.085 * _noise2d(res, res, 10, 10, gen, device) + 0.025 * _noise2d(res, res, 28, 28, gen, device)
    ring_period_mm = 1.68
    ring_pos = ((X_mm + ring_wobble + 0.14 * ((Y_mm - 2.0) / 2.0) ** 2) / ring_period_mm)
    ring_phase = ring_pos.remainder(1.0)  # 0 = spring earlywood start, 1 = autumn latewood stop

    # Latewood transition (real Scots Pine: sharp transition around 0.64..0.96, crisp ring boundary at 0.0!)
    latewood = _smoothstep(0.60, 0.92, ring_phase) * (1.0 - _smoothstep(0.965, 1.0, ring_phase))

    # Cambial radial coordinate warp: tracheids compress radially from ~38 um (earlywood) to ~15 um (latewood)!
    # Integrate reciprocal radial cell pitch along X so cell rows truly pack tighter in latewood!
    pitch_rad_mm = 0.038 - 0.022 * latewood  # 38 um -> 16 um
    radial_idx_x = torch.cumsum(fov_mm / res / pitch_rad_mm, dim=1) * 0.030  # warped mm with uniform cell spacing 0.030 mm

    # Tangential coordinate: tracheids stay aligned in disciplined cambial radial files (~31 um tangential width)
    file_wander = 0.018 * _noise2d(res, res, 14, 14, gen, device)
    y_files = Y_mm + file_wander

    # Discrete Voronoi cells on warped cambial coordinates -> authentic aligned softwood tracheid mosaic!
    edge_dist_mm, center_dist_mm, cell_trait = _voronoi_cells(
        radial_idx_x, y_files,
        cell_w_mm=0.030, cell_h_mm=0.031,
        jitter_x=0.19, jitter_y=0.14,
        gen=gen, seed_w=256, seed_h=256,
    )
    # Convert warped edge distance back to real physical micrometers (accounts for radial compression!)
    local_scale = (pitch_rad_mm / 0.030).sqrt()
    edge_um = edge_dist_mm * local_scale * 1000.0

    # Physical cell-wall half-thickness (um): earlywood ~2.3 um, latewood ~6.4 um!
    wall_half_um = (2.25 + 4.35 * latewood) * (0.88 + 0.24 * cell_trait)
    lumen_mask = _smoothstep(wall_half_um - 1.2, wall_half_um + 1.4, edge_um)
    cell_wall = 1.0 - lumen_mask
    # Lignin-rich middle lamella (0.9 um dark seam between every pair of adjacent tracheids)
    middle_lamella = 1.0 - _smoothstep(0.6, 2.2, edge_um)
    # Secondary S2 wall band (inner thickened cellulose layer)
    s2_wall = cell_wall * (1.0 - middle_lamella)

    # Uniseriate medullary rays running radially (along X) every ~210 um tangentially
    ray_y_phase = ((Y_mm + 0.032 * _noise2d(res, res, 8, 16, gen, device)) / 0.225).remainder(1.0)
    ray_dist_um = torch.minimum(ray_y_phase, 1.0 - ray_y_phase) * 225.0
    ray_mask = 1.0 - _smoothstep(5.5, 9.5, ray_dist_um)
    # Ray parenchyma cross-walls every ~45 um radially
    ray_septa = (1.0 - _smoothstep(1.5, 3.5, (X_mm / 0.048).remainder(1.0) * 48.0)) * ray_mask

    # Traumatic / normal longitudinal resin canals (95-135 um cavities surrounded by epithelial cells)
    rng = np.random.default_rng(seed + 55)
    resin_cavity = torch.zeros_like(X_mm)
    resin_rim = torch.zeros_like(X_mm)
    for _ in range(7):
        rx = float(rng.uniform(0.35, fov_mm - 0.35))
        ry = float(rng.uniform(0.35, fov_mm - 0.35))
        rr = float(rng.uniform(0.048, 0.072))  # 96-144 um diameter
        d_r = torch.sqrt((X_mm - rx) ** 2 + (Y_mm - ry) ** 2 + 1e-8)
        resin_cavity = torch.maximum(resin_cavity, 1.0 - _smoothstep(rr - 0.006, rr + 0.006, d_r))
        resin_rim = torch.maximum(resin_rim, torch.exp(-((d_r - rr * 1.15) / 0.018) ** 2))

    # Open cavity = tracheid lumens + resin canal lumens (rays bridge lumens!)
    open_lumen = torch.maximum(lumen_mask * (1.0 - 0.72 * ray_mask), resin_cavity)
    solid_wall = (1.0 - open_lumen).clamp(0.0, 1.0)

    # Sub-cellular micro-fibril texture inside S2 walls
    micro_s2 = _noise2d(res, res, 512, 512, gen, device)

    # Physical microscopy / razor-microtome relief (um -> mm):
    # Open tracheid lumens drop ~18-32 um deep into the hollow tube, latewood walls stand proud!
    lumen_depth_mm = -0.028 * open_lumen * (1.0 - 0.35 * latewood) - 0.042 * resin_cavity
    wall_relief_mm = 0.008 * latewood * solid_wall + 0.0025 * s2_wall - 0.003 * middle_lamella + 0.003 * resin_rim
    ray_relief_mm = -0.005 * ray_mask + 0.003 * ray_septa
    h_mm = lumen_depth_mm + wall_relief_mm + ray_relief_mm + 0.0008 * micro_s2 * solid_wall
    h_mm = _blur2d(h_mm, 0.8)

    # Optical albedo (true biological lignin/cellulose reflectance in linear RGB):
    # Pale honey cellulose S2 walls, darker golden-amber lignin middle lamella, deep dark hollow lumens!
    ew_wall_col = torch.tensor([0.74, 0.56, 0.34], device=device) ** 2.2
    lw_wall_col = torch.tensor([0.52, 0.31, 0.14], device=device) ** 2.2
    lamella_col = torch.tensor([0.36, 0.20, 0.09], device=device) ** 2.2
    ray_col     = torch.tensor([0.62, 0.42, 0.22], device=device) ** 2.2
    lumen_col   = torch.tensor([0.075, 0.042, 0.020], device=device) ** 2.2

    wall_col = torch.lerp(ew_wall_col, lw_wall_col, latewood[..., None])
    wall_col = torch.lerp(wall_col, lamella_col, middle_lamella[..., None] * 0.65)
    wall_col = torch.lerp(wall_col, ray_col, ray_mask[..., None] * 0.68)
    wall_col = wall_col * torch.exp((0.10 * (cell_trait - 0.5) + 0.08 * micro_s2)[..., None])
    albedo_lin = torch.lerp(wall_col, lumen_col, open_lumen[..., None] * 0.92)
    # Amber oleoresin sheen inside resin canal rims
    resin_col = torch.tensor([0.48, 0.22, 0.05], device=device) ** 2.2
    albedo_lin = torch.lerp(albedo_lin, resin_col, resin_rim[..., None] * 0.55)

    # Roughness: glossy dense latewood S2 cellulose walls (0.34) vs velvety dark lumen cavities (0.88)
    roughness = (0.48 - 0.14 * latewood + 0.38 * open_lumen + 0.06 * middle_lamella).clamp(0.24, 0.94)

    # Normals (OpenGL +Y up) & Multi-Scale Cellular AO
    px_per_mm = res / fov_mm
    dh_dy, dh_dx = torch.gradient(h_mm)
    gx, gy = dh_dx * px_per_mm, dh_dy * px_per_mm
    inv_l = torch.rsqrt(gx * gx + gy * gy + 1.0)
    normal_gl = 0.5 + 0.5 * torch.stack([-gx * inv_l, gy * inv_l, inv_l], dim=-1)

    ao = (torch.exp(-torch.clamp((_blur2d(h_mm, 3.0) - h_mm) * 32.0, min=0.0))
          * (1.0 - 0.65 * open_lumen)).clamp(0.12, 1.0)

    # S2 Microfibril Angle (MFA) anisotropy map
    mfa_rad = torch.deg2rad(22.0 - 14.0 * latewood)
    aniso_angle = ((mfa_rad / (2.0 * math.pi)) + 0.25 * ray_mask) % 1.0
    aniso_str = (0.65 * solid_wall * (0.6 + 0.4 * latewood)).clamp(0.0, 0.88)
    aniso_rgb = torch.stack([aniso_angle, aniso_str, open_lumen], dim=-1)

    h_min, h_max = float(h_mm.min().item()), float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-6)
    save_maps(out_dir, albedo_lin, normal_gl, roughness, h_norm, ao, aniso_rgb)

    # Biological quantitative measurements
    ew_mask = latewood < 0.25
    lw_mask = latewood > 0.75
    metrics = {
        "mode": "softwood_cellular_cross_section",
        "species": "Pinus sylvestris (Scots Pine)",
        "fov_mm": fov_mm,
        "resolution": res,
        "pixel_size_um": round(um_per_px, 3),
        "earlywood_cell_wall_fraction": round(float(solid_wall[ew_mask].mean().item()), 4),
        "latewood_cell_wall_fraction": round(float(solid_wall[lw_mask].mean().item()), 4),
        "mean_lumen_porosity": round(float(open_lumen.mean().item()), 4),
        "ray_area_fraction": round(float(ray_mask.mean().item()), 4),
        "height_mm_range": [round(h_min, 5), round(h_max, 5)],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def generate_spalted_hardwood_cellular_4mm(out_dir: Path, res: int = 2048, fov_mm: float = 4.0, seed: int = 812) -> dict:
    """True 1.95 um/px discrete Sugar Maple cellular cross-section + LIVING fungal spalting PDE!"""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)

    lin = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / res * fov_mm
    Y_mm, X_mm = torch.meshgrid(lin, lin, indexing="ij")

    # 1. Growth rings (subtle diffuse-porous maple annual boundaries every 1.95 mm)
    wob = 0.09 * _noise2d(res, res, 10, 10, gen, device)
    ring_phase = ((X_mm + wob) / 1.95).remainder(1.0)
    terminal_band = _smoothstep(0.90, 0.985, ring_phase) * (1.0 - _smoothstep(0.985, 1.0, ring_phase))

    # 2. Dense matrix of 17 um thick-walled libriform wood fibers
    edge_fib_mm, _, fib_trait = _voronoi_cells(
        X_mm, Y_mm, cell_w_mm=0.017, cell_h_mm=0.018, jitter_x=0.34, jitter_y=0.34, gen=gen, seed_w=256, seed_h=256
    )
    edge_fib_um = edge_fib_mm * 1000.0
    fib_lumen = _smoothstep(3.6, 5.2, edge_fib_um)
    fib_wall = 1.0 - fib_lumen

    # 3. Discrete Hardwood Vessel Elements (65-110 um pores scattered diffusely & in radial pairs)
    edge_v_mm, d_v_mm, v_trait = _voronoi_cells(
        X_mm, Y_mm, cell_w_mm=0.22, cell_h_mm=0.22, jitter_x=0.42, jitter_y=0.42, gen=gen, seed_w=64, seed_h=64
    )
    v_radius_mm = (0.032 + 0.022 * v_trait) * (1.0 - 0.30 * terminal_band)  # 64-108 um diameter
    vessel_present = (v_trait > 0.24).float()
    vessel_lumen = (1.0 - _smoothstep(v_radius_mm - 0.004, v_radius_mm + 0.004, d_v_mm)) * vessel_present
    vessel_wall = (torch.exp(-((d_v_mm - v_radius_mm - 0.004) / 0.0055) ** 2)) * vessel_present

    # 4. Multiseriate Medullary Rays (40-65 um radial ribbons every ~380 um tangentially)
    ray_phase = ((Y_mm + 0.04 * _noise2d(res, res, 8, 12, gen, device)) / 0.42).remainder(1.0)
    ray_dist_um = torch.minimum(ray_phase, 1.0 - ray_phase) * 420.0
    ray_mask = 1.0 - _smoothstep(18.0, 26.0, ray_dist_um)

    open_lumen = torch.maximum(vessel_lumen, fib_lumen * (1.0 - 0.65 * ray_mask) * (1.0 - vessel_wall))
    solid_wall = (1.0 - open_lumen).clamp(0.0, 1.0)

    # 5. RUN REAL MICROBIOLOGICAL SPALTING PDE ON THIS CELLULAR CONDUCTIVITY GRAPH!
    # Hyphae travel fastest radially along rays (X) and through open vessel lumens!
    conduct_x = (0.22 + 0.58 * ray_mask + 0.45 * vessel_lumen + 0.15 * fib_lumen - 0.20 * terminal_band).clamp(0.08, 1.0)
    conduct_y = (0.16 + 0.45 * vessel_lumen + 0.18 * fib_lumen - 0.15 * terminal_band).clamp(0.06, 1.0)
    bio = run_fungal_spalting_pde(
        conduct_x, conduct_y, solid_wall, ray_mask, vessel_lumen,
        n_colonies=5, steps=760, seed=seed + 31, sim_res=(256, 256),
    )
    zone_line = bio["zone_line"]
    white_rot = bio["white_rot"]
    blue_stain = bio["blue_stain"]

    # Enzymatic white-rot wall thinning (delignification thins fiber cell walls by up to 28%!)
    thinned_lumen = _smoothstep(3.6 - 1.15 * white_rot, 5.2 - 1.15 * white_rot, edge_fib_um)
    open_lumen_bio = torch.maximum(vessel_lumen, thinned_lumen * (1.0 - 0.60 * ray_mask) * (1.0 - vessel_wall))
    # Inside black pseudosclerotial zone lines, fungal melanin hyphae physically PLUG the cell lumens!
    plugged_lumen = open_lumen_bio * (1.0 - 0.72 * zone_line)
    solid_bio = (1.0 - plugged_lumen).clamp(0.0, 1.0)

    # Cellular + microbial height relief (mm)
    h_mm = (-0.036 * vessel_lumen * (1.0 - 0.55 * zone_line)
            - 0.016 * plugged_lumen
            + 0.005 * vessel_wall
            + 0.004 * zone_line * solid_bio
            - 0.004 * white_rot * solid_bio
            - 0.003 * ray_mask)
    h_mm = _blur2d(h_mm, 0.75)

    # Optical Albedo:
    # Creamy Sugar Maple walls -> bleached bone-ivory white-rot -> slate Ophiostoma blue-stain -> jet-black melanin zone lines!
    maple_col   = torch.tensor([0.84, 0.72, 0.54], device=device) ** 2.2
    ray_col     = torch.tensor([0.74, 0.58, 0.39], device=device) ** 2.2
    bleach_col  = torch.tensor([0.93, 0.89, 0.79], device=device) ** 2.2
    blue_col    = torch.tensor([0.34, 0.39, 0.44], device=device) ** 2.2
    melanin_col = torch.tensor([0.035, 0.028, 0.024], device=device) ** 2.2
    lumen_col   = torch.tensor([0.08, 0.055, 0.035], device=device) ** 2.2

    col = torch.lerp(maple_col, ray_col, ray_mask[..., None] * 0.55)
    col = col * (1.0 - 0.16 * terminal_band[..., None])
    col = torch.lerp(col, bleach_col, (white_rot * 0.72)[..., None])
    col = torch.lerp(col, blue_col, (blue_stain * 0.52)[..., None])
    col = col * torch.exp((0.10 * (fib_trait - 0.5))[..., None])
    col = torch.lerp(col, lumen_col, (plugged_lumen * 0.88)[..., None])
    # Melanin granules intensely darken BOTH walls and plugged lumens along the antagonistic zone line!
    col = torch.lerp(col, melanin_col, (zone_line * 0.94)[..., None])

    roughness = (0.46 + 0.22 * white_rot + 0.36 * plugged_lumen - 0.08 * zone_line).clamp(0.28, 0.96)
    px_per_mm = res / fov_mm
    dh_dy, dh_dx = torch.gradient(h_mm)
    gx, gy = dh_dx * px_per_mm, dh_dy * px_per_mm
    inv_l = torch.rsqrt(gx * gx + gy * gy + 1.0)
    normal_gl = 0.5 + 0.5 * torch.stack([-gx * inv_l, gy * inv_l, inv_l], dim=-1)
    ao = (torch.exp(-torch.clamp((_blur2d(h_mm, 3.0) - h_mm) * 28.0, min=0.0))
          * (1.0 - 0.60 * plugged_lumen)).clamp(0.10, 1.0)

    aniso_rgb = torch.stack([
        (0.25 * ray_mask + 0.08 * fib_trait) % 1.0,
        (0.55 * solid_bio * (1.0 - 0.4 * white_rot)).clamp(0.0, 0.85),
        plugged_lumen,
    ], dim=-1)

    h_min, h_max = float(h_mm.min().item()), float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-6)
    save_maps(out_dir, col, normal_gl, roughness, h_norm, ao, aniso_rgb)

    wall_before = float((1.0 - fib_lumen).mean().item())
    wall_after = float((1.0 - thinned_lumen).mean().item())
    metrics = {
        "mode": "spalted_hardwood_cellular_microbiology",
        "species": "Acer saccharum (Spalted Sugar Maple) + Trametes versicolor / Ophiostoma",
        "fov_mm": fov_mm,
        "resolution": res,
        "pixel_size_um": round((fov_mm * 1000.0) / res, 3),
        "vessel_porosity_fraction": round(float(vessel_lumen.mean().item()), 4),
        "melanin_zone_line_fraction": round(float((zone_line > 0.35).float().mean().item()), 4),
        "white_rot_bleached_fraction": round(float((white_rot > 0.35).float().mean().item()), 4),
        "blue_stain_fraction": round(float((blue_stain > 0.25).float().mean().item()), 4),
        "enzymatic_wall_thinning_pct": round(100.0 * (wall_before - wall_after) / max(wall_before, 1e-6), 2),
        "height_mm_range": [round(h_min, 5), round(h_max, 5)],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def generate_spalted_maple_macro_2k(out_dir: Path, seed: int = 812) -> dict:
    """Macro 240x120 mm Spalted Maple 2K 6-channel PBR pack coupling 3D trunk sawing + fungal spalting PDE!"""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed + 9)

    recipe = wp.WoodRecipe(
        species="white_oak", cut="flat",
        width_mm=240.0, height_mm=120.0, res_x=2048, res_y=1024,
        age_years=95, knots=2, finish="oiled_varnish", wear_level=0.22, drying_checks=0.25, seed=seed,
    )
    H, W = recipe.res_y, recipe.res_x
    px_x, px_y = W / recipe.width_mm, H / recipe.height_mm
    Y2, X2 = torch.meshgrid(
        (torch.arange(H, device=device) + 0.5) / px_y - recipe.height_mm / 2,
        (torch.arange(W, device=device) + 0.5) / px_x, indexing="ij"
    )
    xyz = wp.saw_coordinates(recipe, X2, Y2)
    (density, knot_mask, collar, inclusion, core_flaws, pores, f_fine, f_med, f_coarse,
     f_micro, amber, ray_field, Tx, Ty, Tz, u, v) = wp.anatomy(recipe, *xyz)

    # 12 irregular organic fungal colonies with strong moisture/grain advection -> fine calligraphic spalted maple zone lines!
    conduct_x = (0.86 + 0.14 * (1.0 - density) - 0.78 * knot_mask).clamp(0.04, 1.0)
    conduct_y = (0.16 + 0.24 * (1.0 - density) - 0.12 * knot_mask).clamp(0.03, 0.45)
    # Add sinuous grain-following moisture advection so colonies form organic topography, NOT straight polygons
    adv_warp = 0.42 * torch.sin(X2 * 0.055 + 1.8 * f_coarse) + 0.35 * torch.cos(Y2 * 0.085 - 1.4 * f_med)
    conduct_x = (conduct_x * (0.65 + 0.45 * torch.sigmoid(adv_warp * 1.8))).clamp(0.04, 1.0)
    conduct_y = (conduct_y * (0.65 + 0.45 * torch.sigmoid(-adv_warp * 1.6))).clamp(0.03, 0.55)
    bio = run_fungal_spalting_pde(
        conduct_x, conduct_y, density, (ray_field.clamp(0.0, 1.0) * 0.4), pores.clamp(0.0, 1.0),
        n_colonies=11, steps=620, seed=seed + 77, sim_res=(256, 512),
    )
    zone_line = bio["zone_line"]
    # Dense resinous knots resist fungal decay & bleaching!
    knot_resist = (1.0 - 0.94 * knot_mask).clamp(0.0, 1.0)
    white_rot = bio["white_rot"] * knot_resist
    blue_stain = bio["blue_stain"] * knot_resist

    # Razor-fine calligraphic ink zone lines (0.4-1.6 mm wide) + subtle organic ink bleed along wood fibers
    z_core = _smoothstep(0.46, 0.86, zone_line + 0.09 * f_fine + 0.06 * f_micro)
    z_halo = _smoothstep(0.28, 0.78, zone_line) * 0.28
    zone_ink = torch.maximum(z_core, z_halo) * knot_resist

    # Warm creamy Sugar Maple base albedo with rich dark walnut-amber knots
    ew_col = torch.tensor([0.86, 0.74, 0.56], device=device) ** 2.2
    lw_col = torch.tensor([0.65, 0.48, 0.31], device=device) ** 2.2
    kn_col = torch.tensor([0.28, 0.16, 0.08], device=device) ** 2.2
    bleach_col = torch.tensor([0.94, 0.89, 0.78], device=device) ** 2.2
    blue_col = torch.tensor([0.42, 0.45, 0.48], device=device) ** 2.2
    ink_col = torch.tensor([0.028, 0.022, 0.018], device=device) ** 2.2

    base = torch.lerp(ew_col, lw_col, (density * 0.78).clamp(0.0, 1.0)[..., None])
    base = torch.lerp(base, kn_col * (1.25 - 0.65 * density[..., None]), knot_mask[..., None])
    fvar = 0.15 * f_fine + 0.12 * f_med + 0.08 * f_coarse + 0.17 * f_micro
    base = base * torch.exp(fvar.clamp(-0.6, 0.5)[..., None])
    # Apply living fungal coloration (knots stay rich natural brown while fungal lines skirt their collar!)
    albedo_lin = torch.lerp(base, bleach_col, (white_rot * 0.58)[..., None])
    albedo_lin = torch.lerp(albedo_lin, blue_col, (blue_stain * 0.26)[..., None])
    albedo_lin = torch.lerp(albedo_lin, ink_col, (zone_ink * 0.94)[..., None])
    albedo_lin = albedo_lin * (1.0 - 0.65 * inclusion)[..., None]

    # Relief (mm): softened white-rot pockets abrade slightly deeper during sanding, melanin zone lines stay crisp!
    hardness = (1.0 + 1.2 * density + 1.4 * knot_mask - 0.38 * white_rot).clamp(0.45, 4.0)
    h_mm = (0.014 * f_fine + 0.005 * f_micro - 0.032 * pores) / hardness - 0.06 * inclusion - 0.022 * white_rot + 0.008 * zone_ink
    h_mm = _blur2d(h_mm, 0.6)

    # Satin luthier oil-varnish finish over spalted maple (soft white-rot absorbs more oil -> slightly more matte!)
    roughness = (0.28 + 0.18 * white_rot + 0.14 * pores + 0.05 * zone_ink - 0.06 * density).clamp(0.18, 0.88)

    dh_dy, dh_dx = torch.gradient(h_mm)
    gx, gy = dh_dx * px_x, dh_dy * px_y
    inv_l = torch.rsqrt(gx * gx + gy * gy + 1.0)
    normal_gl = 0.5 + 0.5 * torch.stack([-gx * inv_l, gy * inv_l, inv_l], dim=-1)
    ao = torch.exp(-torch.clamp((_blur2d(h_mm, 3.0) - h_mm) * 10.0, min=0.0)).clamp(0.20, 1.0)

    aniso_angle = (torch.atan2(-Ty, Tx) / (2.0 * math.pi) + 0.5) % 1.0
    aniso_str = ((1.0 - Tz.abs()) * (1.0 - 0.7 * knot_mask) * (0.55 - 0.25 * white_rot)).clamp(0.0, 0.82)
    aniso_rgb = torch.stack([aniso_angle, aniso_str, Tz.abs()], dim=-1)

    h_min, h_max = float(h_mm.min().item()), float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-6)
    save_maps(out_dir, albedo_lin, normal_gl, roughness, h_norm, ao, aniso_rgb)

    metrics = {
        "mode": "spalted_maple_macro_2k",
        "species": "Acer saccharum + Trametes versicolor / Xylaria polymorpha / Ophiostoma",
        "width_mm": recipe.width_mm,
        "height_mm": recipe.height_mm,
        "melanin_zone_line_fraction": round(float((zone_ink > 0.35).float().mean().item()), 4),
        "white_rot_fraction": round(float((white_rot > 0.35).float().mean().item()), 4),
        "blue_stain_fraction": round(float((blue_stain > 0.25).float().mean().item()), 4),
        "height_mm_range": [round(h_min, 5), round(h_max, 5)],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    out_root = ROOT / "out"
    print("=== Simulature Phase 3: Cellular (1.95 um/px) & Microbiological Spalting ===", flush=True)
    m1 = generate_softwood_cellular_4mm(out_root / "cellular_pine_4mm")
    print("1. Softwood Cellular 4mm:", json.dumps(m1, indent=2), flush=True)
    m2 = generate_spalted_hardwood_cellular_4mm(out_root / "spalted_maple_cellular_4mm")
    print("2. Spalted Hardwood Cellular 4mm:", json.dumps(m2, indent=2), flush=True)
    m3 = generate_spalted_maple_macro_2k(out_root / "spalted_maple_macro_2k")
    print("3. Spalted Maple Macro 2K:", json.dumps(m3, indent=2), flush=True)


if __name__ == "__main__":
    main()
