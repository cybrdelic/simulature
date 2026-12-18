"""GPU-Accelerated Mesoscale Architectural PBR Material Synthesizer (Simulature).

Generates seamless, tileable, physically grounded 2K PBR triplets (`_albedo.png`, `_normal.png`, `_mr.png`
where mr = [R: AO, G: Roughness, B: Metallic]) on RTX 4060 CUDA in <1.5 s per pack:
  - asphalt_weathered_2k: multi-scale angular basalt/quartz aggregate in oxidized bitumen + craze cracks
  - concrete_broom_2k: coastal California broom-swept sidewalk slabs + control joints + tannin weathering
  - stucco_2k: sand-float California stucco with sweeping trowel arcs + quartz grit + coastal efflorescence
  - wood_fence_weathered_2k: vertical coastal weathered wood planks driven by Simulature wood_physics.py
  - cedar_shake_2k: overlapping hand-split cedar shakes driven by Simulature wood_physics.py
  - roof_gravel_2k: built-up tar & packed crushed mineral ballast gravel
  - coastal_bark_2k: packed directly from Simulature bark_physics.py (zero-seam ponderosa rhytidome)
  - cast_iron_2k: foundry sand-cast iron with worn specular crests & rust-dusted micro-pits
  - coastal_sand_2k: wind-rippled Pacific quartz/feldspar/shell sand
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from simulature.matter.wood import WoodRecipe, generate_wood_pbr
from simulature.matter.bark import BarkRecipe, generate_bark_pbr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_srgb_u8(lin: torch.Tensor) -> np.ndarray:
    lin = lin.clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin.clamp_min(1e-7) ** (1.0 / 2.4)) - 0.055)
    return (srgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _to_lin_u8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _periodic_value_noise(res: int, freq_x: int, freq_y: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    grid = torch.rand((1, 1, freq_y, freq_x), generator=g, device=DEVICE, dtype=torch.float32)
    # Periodic bilinear/bicubic upsample via 1-cell circular pad
    gp = F.pad(grid, (1, 2, 1, 2), mode="circular")
    ys = (torch.arange(res, device=DEVICE, dtype=torch.float32) + 0.5) / res * freq_y
    xs = (torch.arange(res, device=DEVICE, dtype=torch.float32) + 0.5) / res * freq_x
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    iy = torch.floor(gy).long()
    ix = torch.floor(gx).long()
    fy = gy - iy.float()
    fx = gx - ix.float()
    sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    p = gp[0, 0]
    a = p[iy + 1, ix + 1]
    b = p[iy + 1, ix + 2]
    c = p[iy + 2, ix + 1]
    d = p[iy + 2, ix + 2]
    return torch.lerp(torch.lerp(a, b, sx), torch.lerp(c, d, sx), sy)


def _periodic_fbm(res: int, octaves: list[tuple[int, int, float]], seed: int) -> torch.Tensor:
    acc = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    wsum = 0.0
    for idx, (fx, fy, w) in enumerate(octaves):
        acc = acc + w * _periodic_value_noise(res, fx, fy, seed + idx * 997)
        wsum += w
    return acc / max(wsum, 1e-6)


def _periodic_voronoi(res: int, cells_x: int, cells_y: int, jitter: float, seed: int):
    """Exact seamless periodic Voronoi F1, F2, cell ID hash on GPU."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    px = torch.rand((cells_y, cells_x), generator=g, device=DEVICE) * jitter + 0.5 * (1.0 - jitter)
    py = torch.rand((cells_y, cells_x), generator=g, device=DEVICE) * jitter + 0.5 * (1.0 - jitter)
    cid = torch.rand((cells_y, cells_x), generator=g, device=DEVICE)

    ys = (torch.arange(res, device=DEVICE, dtype=torch.float32) + 0.5) / res * cells_y
    xs = (torch.arange(res, device=DEVICE, dtype=torch.float32) + 0.5) / res * cells_x
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    iy = torch.floor(gy).long()
    ix = torch.floor(gx).long()
    fy = gy - iy.float()
    fx = gx - ix.float()

    f1 = torch.full((res, res), 1e9, device=DEVICE)
    f2 = torch.full((res, res), 1e9, device=DEVICE)
    best_id = torch.zeros((res, res), device=DEVICE)

    for dy in (-1, 0, 1):
        ny = (iy + dy) % cells_y
        for dx in (-1, 0, 1):
            nx = (ix + dx) % cells_x
            rx = (dx + px[ny, nx]) - fx
            ry = (dy + py[ny, nx]) - fy
            d = torch.sqrt(rx * rx + ry * ry + 1e-8)
            closer = d < f1
            f2 = torch.where(closer, f1, torch.minimum(f2, d))
            best_id = torch.where(closer, cid[ny, nx], best_id)
            f1 = torch.where(closer, d, f1)
    return f1, f2, best_id


def _height_to_normal_ao(h_mm: torch.Tensor, tile_mm: float, ao_radius_px: int = 9, ao_gain: float = 0.55):
    """Exact periodic central-difference OpenGL (+Y) tangent normal + multi-scale horizon AO."""
    res = h_mm.shape[0]
    dx_mm = tile_mm / float(res)
    hp = F.pad(h_mm[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
    dh_dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dx_mm)
    dh_dy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx_mm)
    # OpenGL normal (+X right, +Y up in image coords where row increases downward => flip dy sign)
    nx = -dh_dx
    ny = dh_dy
    nz = torch.ones_like(nx)
    inv_len = torch.rsqrt(nx * nx + ny * ny + nz * nz)
    normal = torch.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], dim=-1)

    # Multi-scale circular blur AO (cavities below neighborhood mean occlude sky)
    ao = torch.ones_like(h_mm)
    for k in (ao_radius_px, ao_radius_px * 3):
        pad = k // 2
        kk = pad * 2 + 1
        avg = F.avg_pool2d(F.pad(h_mm[None, None], (pad, pad, pad, pad), mode="circular"), kk, stride=1)[0, 0]
        cavity = (avg - h_mm).clamp_min(0.0)
        ao = ao * torch.exp(-cavity * ao_gain / max(dx_mm * k * 0.12, 0.25))
    return normal, ao.clamp(0.12, 1.0)


def _save_triplet(out_dir: Path, stem: str, albedo_lin: torch.Tensor, normal_gl: torch.Tensor,
                  ao: torch.Tensor, roughness: torch.Tensor, metallic: torch.Tensor):
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_srgb_u8(albedo_lin), mode="RGB").save(out_dir / f"{stem}_albedo.png")
    Image.fromarray(_to_lin_u8(normal_gl), mode="RGB").save(out_dir / f"{stem}_normal.png")
    mr = torch.stack([ao.clamp(0.0, 1.0), roughness.clamp(0.04, 0.98), metallic.clamp(0.0, 1.0)], dim=-1)
    Image.fromarray(_to_lin_u8(mr), mode="RGB").save(out_dir / f"{stem}_mr.png")


def gen_asphalt_weathered(out_dir: Path, res: int = 2048, seed: int = 101):
    """Coastal California weathered asphalt: multi-scale angular basalt/quartz stones + bitumen + craze cracks."""
    t0 = time.perf_counter()
    # Coarse & medium & fine packed stone aggregates (10-16mm, 4-7mm, 1.5-3mm on 2400mm tile)
    f1_a, f2_a, id_a = _periodic_voronoi(res, 118, 118, 0.92, seed + 1)
    f1_b, f2_b, id_b = _periodic_voronoi(res, 210, 210, 0.94, seed + 2)
    micro = _periodic_fbm(res, [(64, 64, 0.45), (160, 160, 0.35), (384, 384, 0.20)], seed + 3)
    macro = _periodic_fbm(res, [(2, 2, 0.45), (5, 5, 0.35), (12, 12, 0.20)], seed + 4)

    # Angular exposed stone crests rising above oxidized bitumen mastic
    stone_a = ((f2_a - f1_a) * 1.45 - 0.14).clamp(0.0, 1.0) ** 0.65
    stone_b = ((f2_b - f1_b) * 1.35 - 0.16).clamp(0.0, 1.0) ** 0.70
    stone_mask = torch.maximum(stone_a * (0.45 + 0.55 * (id_a > 0.35).float()), stone_b * 0.72)

    # Organic meandering coastal asphalt cracks (heavily domain-warped sparse thermal lines, never straight hexes!)
    cf1, cf2, _ = _periodic_voronoi(res, 4, 4, 0.95, seed + 5)
    warp1 = (_periodic_fbm(res, [(6, 6, 0.45), (16, 16, 0.35), (42, 42, 0.20)], seed + 6) - 0.5) * 0.28
    warp2 = (_periodic_fbm(res, [(12, 12, 0.5), (36, 36, 0.5)], seed + 16) - 0.5) * 0.14
    crack_dist = (cf2 - cf1 + warp1 + warp2).abs()
    crack_strength = _periodic_fbm(res, [(2, 2, 0.5), (5, 5, 0.35), (11, 11, 0.15)], seed + 7)
    crack = ((0.0085 - crack_dist) / 0.0085).clamp(0.0, 1.0) * ((crack_strength - 0.56) * 4.5).clamp(0.0, 1.0)
    # Subtle aged bitumen crack-seal ribbon
    tar_seal = ((0.020 - crack_dist) / 0.020).clamp(0.0, 1.0) * ((crack_strength - 0.62) * 4.0).clamp(0.0, 1.0)

    # Wheel-track wear bands (subtle polishing along driving lane)
    xs = (torch.arange(res, device=DEVICE, dtype=torch.float32) / float(res) * (2.0 * math.pi))[None, :]
    track_polish = (0.5 + 0.5 * torch.cos(xs * 2.0 + (macro - 0.5) * 1.2)).clamp(0.0, 1.0) ** 1.8

    # Height (mm) on 2400 mm tile
    h_mm = (stone_a * 2.1 + stone_b * 1.05 + micro * 0.65 + (macro - 0.5) * 1.6
            - crack * 4.8 + tar_seal * 0.55)
    normal, ao = _height_to_normal_ao(h_mm, tile_mm=2400.0, ao_radius_px=7, ao_gain=0.65)

    # Physically calibrated coastal weathered asphalt albedo (sun-bleached warm-cool grey + mineral speckles)
    bitumen_col = torch.tensor([0.072, 0.074, 0.078], device=DEVICE) * (0.82 + 0.34 * macro[..., None])
    # Individual mineral hues: dark basalt, warm granite, pale quartz flecks
    mineral_tint = torch.stack([
        0.13 + 0.14 * id_a + 0.05 * id_b,
        0.125 + 0.13 * id_a + 0.045 * id_b,
        0.12 + 0.12 * id_a + 0.04 * id_b,
    ], dim=-1)
    quartz_fleck = ((id_b > 0.88).float() * stone_b)[..., None] * torch.tensor([0.14, 0.13, 0.11], device=DEVICE)
    albedo = torch.lerp(bitumen_col, mineral_tint, (stone_mask * 0.78)[..., None]) + quartz_fleck
    # Slight tire-track darkening & dust in recesses
    albedo = albedo * (1.0 - 0.14 * track_polish[..., None])
    albedo = torch.lerp(albedo, torch.tensor([0.022, 0.022, 0.024], device=DEVICE), (tar_seal * 0.85)[..., None])
    albedo = albedo * (1.0 - 0.72 * crack[..., None]) * (0.68 + 0.32 * ao[..., None])

    # Roughness: polished aggregate crests (0.48-0.62), dusty bitumen pits (0.82-0.93), glossy tar seal (0.28)
    rough = 0.86 - 0.24 * stone_mask - 0.11 * track_polish + 0.08 * (1.0 - micro)
    rough = torch.lerp(rough, torch.full_like(rough, 0.30), tar_seal * 0.85)
    rough = torch.maximum(rough, crack * 0.94).clamp(0.24, 0.95)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "asphalt_weathered_2k", albedo, normal, ao, rough, metal)
    torch.cuda.synchronize()
    print(f"  asphalt_weathered_2k  {time.perf_counter()-t0:.2f}s")


def gen_concrete_broom(out_dir: Path, res: int = 2048, seed: int = 202):
    """Coastal California broom-finished sidewalk concrete with expansion joint, sand pitting & organic weathering."""
    t0 = time.perf_counter()
    # Directional broom brush streaks across slab (crisp bristle grooves + fine mineral grit)
    broom = _periodic_fbm(res, [(8, 280, 0.42), (18, 512, 0.36), (40, 220, 0.22)], seed + 1)
    sand = _periodic_fbm(res, [(96, 96, 0.42), (256, 256, 0.36), (512, 512, 0.22)], seed + 2)
    blotch = _periodic_fbm(res, [(3, 3, 0.40), (7, 7, 0.34), (17, 17, 0.26)], seed + 3)
    # Fine air-void micro-pits & dark basalt aggregate speckles
    pf1, _, pid = _periodic_voronoi(res, 140, 140, 0.95, seed + 4)
    pits = ((0.20 - pf1) / 0.20).clamp(0.0, 1.0) * (pid > 0.70).float()
    speck_dark = ((0.18 - pf1) / 0.18).clamp(0.0, 1.0) * (pid < 0.18).float()

    # Control-joint groove + beveled trowel border along 1 horizontal & 1 vertical edge (2.0m x 2.0m slabs)
    u = torch.arange(res, device=DEVICE, dtype=torch.float32) / float(res)
    gy, gx = torch.meshgrid(u, u, indexing="ij")
    dx_e = torch.minimum(gx, 1.0 - gx)
    dy_e = torch.minimum(gy, 1.0 - gy)
    e_dist = torch.minimum(dx_e, dy_e)
    # Slight chip jitter along joint lip
    chip = (_periodic_fbm(res, [(48, 48, 0.6), (128, 128, 0.4)], seed + 5) - 0.5) * 0.0028
    joint = ((0.0062 - (e_dist + chip)) / 0.0062).clamp(0.0, 1.0)
    trowel_band = (1.0 - ((e_dist - 0.006) / 0.036).clamp(0.0, 1.0)) * (1.0 - joint)

    h_mm = (broom * (1.0 - 0.78 * trowel_band) * 1.25 + sand * 0.72 + (blotch - 0.5) * 1.45
            - pits * 1.85 - joint * 7.8)
    normal, ao = _height_to_normal_ao(h_mm, tile_mm=2000.0, ao_radius_px=9, ao_gain=0.72)

    # Realistic sun-aged warm coastal concrete with clear broom bristle & aggregate contrast
    base_col = torch.tensor([0.39, 0.37, 0.335], device=DEVICE)
    warm_stain = torch.tensor([0.23, 0.205, 0.165], device=DEVICE)
    tannin = ((blotch - 0.48) * 2.6).clamp(0.0, 1.0)
    albedo = torch.lerp(base_col, warm_stain, (tannin * 0.58)[..., None])
    albedo = albedo * (0.86 + 0.22 * broom[..., None] * (1.0 - 0.7 * trowel_band[..., None])
                       + 0.16 * (sand - 0.5)[..., None] - 0.16 * pits[..., None] - 0.22 * speck_dark[..., None])
    # Slightly darker dusty joint crevice + pale troweled shoulder lip
    albedo = albedo * (1.0 + 0.08 * trowel_band[..., None])
    albedo = torch.lerp(albedo, torch.tensor([0.085, 0.080, 0.072], device=DEVICE), (joint * 0.90)[..., None])
    albedo = albedo * (0.66 + 0.34 * ao[..., None])

    rough = (0.86 - 0.14 * trowel_band - 0.08 * sand + 0.08 * tannin + 0.10 * joint).clamp(0.56, 0.96)
    metal = torch.zeros_like(rough)
    _save_triplet(out_dir, "concrete_broom_2k", albedo, normal, ao, rough, metal)
    torch.cuda.synchronize()
    print(f"  concrete_broom_2k     {time.perf_counter()-t0:.2f}s")


def gen_stucco_california(out_dir: Path, res: int = 2048, seed: int = 303):
    """Authentic Southern California sand-float stucco: sweeping steel-trowel lap arcs, dense quartz grit & micro-pores."""
    t0 = time.perf_counter()
    # Sweeping steel-trowel crescent lap-ridges via warped anisotropic waves + Voronoi trowel passes
    wx = (_periodic_fbm(res, [(4, 4, 0.6), (9, 9, 0.4)], seed + 1) - 0.5) * 0.24
    wy = (_periodic_fbm(res, [(4, 4, 0.6), (9, 9, 0.4)], seed + 2) - 0.5) * 0.24
    u = torch.arange(res, device=DEVICE, dtype=torch.float32) / float(res) * (2.0 * math.pi)
    gy, gx = torch.meshgrid(u, u, indexing="ij")
    arc_phase = 3.0 * (gx + wx * 4.5) + 2.0 * torch.cos(2.0 * (gy + wy * 4.5))
    swirl = torch.sin(arc_phase) * 0.5 + 0.5
    # Crisp asymmetric steel-trowel lift-off lap edge
    lap_edge = (1.0 - torch.abs(torch.cos(arc_phase * 0.5))).pow(4.0)
    trowel_ridge = _periodic_fbm(res, [(5, 5, 0.48), (13, 13, 0.34), (29, 29, 0.18)], seed + 3)

    # Dense sharp quartz-sand float aggregate micro-bumps (1.5-3.5 mm) + tiny air pinholes
    sand_f1, _, sand_id = _periodic_voronoi(res, 196, 196, 0.94, seed + 4)
    grit = (1.0 - sand_f1 * 1.48).clamp(0.0, 1.0)
    pinholes = ((0.16 - sand_f1) / 0.16).clamp(0.0, 1.0) * (sand_id > 0.84).float()
    fine_grit = _periodic_fbm(res, [(96, 96, 0.45), (256, 256, 0.55)], seed + 5)

    # Gravity coastal rain-streaking & warm mineral mottling
    streaks = _periodic_fbm(res, [(16, 3, 0.55), (38, 6, 0.45)], seed + 6)
    mineral_mottle = _periodic_fbm(res, [(4, 4, 0.55), (11, 11, 0.45)], seed + 8)

    # Domain-warped meandering thermal hairline stucco micro-crack (never straight Voronoi polygons!)
    cf1, cf2, _ = _periodic_voronoi(res, 4, 4, 0.92, seed + 7)
    cwarp = (_periodic_fbm(res, [(8, 8, 0.55), (24, 24, 0.45)], seed + 9) - 0.5) * 0.16
    crack_d = (cf2 - cf1 + cwarp).abs()
    hairline = ((0.0085 - crack_d).clamp(0.0, 0.0085) / 0.0085) * ((trowel_ridge - 0.56) * 4.0).clamp(0.0, 1.0)

    h_mm = (swirl * 1.45 + lap_edge * 1.15 + trowel_ridge * 1.65 + grit * 1.55
            + fine_grit * 0.70 - pinholes * 1.40 - hairline * 3.2)
    normal, ao = _height_to_normal_ao(h_mm, tile_mm=1650.0, ao_radius_px=8, ao_gain=0.72)

    # Neutral-warm sand-float stucco base (preserves per-building engine tinting while reading as rich tactile plaster!)
    warm_base = torch.tensor([0.76, 0.74, 0.70], device=DEVICE)
    mineral_cool = torch.tensor([0.65, 0.64, 0.62], device=DEVICE)
    albedo = torch.lerp(mineral_cool, warm_base, mineral_mottle[..., None])
    albedo = albedo * (
        0.88 + 0.14 * grit[..., None] + 0.07 * lap_edge[..., None]
        - 0.11 * streaks[..., None] - 0.16 * pinholes[..., None] - 0.28 * hairline[..., None]
    )
    albedo = albedo * (0.64 + 0.36 * ao[..., None])
    rough = (0.87 - 0.10 * swirl + 0.08 * grit + 0.06 * streaks).clamp(0.66, 0.97)
    metal = torch.zeros_like(rough)
    _save_triplet(out_dir, "stucco_2k", albedo, normal, ao, rough, metal)
    torch.cuda.synchronize()
    print(f"  stucco_2k             {time.perf_counter()-t0:.2f}s")


def gen_wood_fence_and_shakes(out_dir: Path, scratch_dir: Path, res: int = 2048, seed: int = 404):
    """Build weathered coastal cedar fence planks & overlapping hand-split cedar shakes directly from Simulature wood_physics.py."""
    t0 = time.perf_counter()
    # Generate raw weathered pine/cedar board from Simulature's true 3D wood physics engine
    raw_dir = scratch_dir / "wood_raw_for_isla"
    rec = WoodRecipe(
        species="scots_pine", cut="flat", width_mm=240.0, height_mm=120.0,
        res_x=2048, res_y=1024, knots=2, finish="raw",
        wear_level=0.72, drying_checks=0.68, seed=seed,
    )
    generate_wood_pbr(rec, raw_dir)

    bc = torch.from_numpy(np.asarray(Image.open(raw_dir / "basecolor.png").convert("RGB"), dtype=np.float32) / 255.0).to(DEVICE)
    bc_lin = torch.where(bc <= 0.04045, bc / 12.92, ((bc + 0.055) / 1.055) ** 2.4)
    h16 = torch.from_numpy(np.asarray(Image.open(raw_dir / "height16.png"), dtype=np.float32) / 65535.0).to(DEVICE)
    rgh = torch.from_numpy(np.asarray(Image.open(raw_dir / "roughness.png"), dtype=np.float32) / 255.0).to(DEVICE)

    # Rotate 90 deg so grain runs vertically along Y (fence boards & vertical roof shakes)
    bc_v = bc_lin.permute(1, 0, 2)  # (2048, 1024, 3) -> H=2048, W=1024
    h_v = h16.permute(1, 0)         # (2048, 1024)
    r_v = rgh.permute(1, 0)

    # --- 1. Weathered Coastal Wood Fence (12 vertical planks across 2.0m tile) ---
    n_planks = 12
    u = torch.arange(res, device=DEVICE, dtype=torch.float32) / float(res)
    gy, gx = torch.meshgrid(u, u, indexing="ij")
    px_f = gx * n_planks
    p_idx = torch.floor(px_f).long()
    p_loc = px_f - p_idx.float()

    # Deterministic per-plank UV shift & weathering variation (breaks repetition!)
    g = torch.Generator(device=DEVICE).manual_seed(seed + 11)
    y_shift = torch.randint(0, 2048, (n_planks,), generator=g, device=DEVICE)
    x_shift = torch.randint(0, 1024, (n_planks,), generator=g, device=DEVICE)
    plank_silver = 0.25 + 0.50 * torch.rand((n_planks,), generator=g, device=DEVICE)
    plank_val = 0.78 + 0.36 * torch.rand((n_planks,), generator=g, device=DEVICE)

    sy = (torch.arange(res, device=DEVICE)[:, None] + y_shift[p_idx]) % 2048
    sx = ((p_loc * 340.0).long() + x_shift[p_idx]) % 1024
    f_col = bc_v[sy, sx]
    f_h = h_v[sy, sx]
    f_r = r_v[sy, sx]

    # Coastal UV salt-silvering (desaturate toward warm driftwood silver-grey on outer fibers, keep amber inside checks)
    luma = (f_col[..., 0] * 0.299 + f_col[..., 1] * 0.587 + f_col[..., 2] * 0.114)[..., None]
    silver_col = luma * torch.tensor([1.35, 1.30, 1.22], device=DEVICE) * 0.72 + torch.tensor([0.10, 0.095, 0.088], device=DEVICE)
    weath = (plank_silver[p_idx] * (0.65 + 0.35 * f_h)).clamp(0.0, 0.88)[..., None]
    f_col = torch.lerp(f_col, silver_col, weath) * plank_val[p_idx][..., None]

    # Plank gap bevels + recessed shadows + nail heads
    edge = torch.minimum(p_loc, 1.0 - p_loc)
    gap = ((0.032 - edge) / 0.032).clamp(0.0, 1.0)
    bevel = (1.0 - ((edge - 0.032) / 0.045).clamp(0.0, 1.0)) * (1.0 - gap)
    h_fence_mm = (f_h * 2.2 - bevel * 1.4 - gap * 9.5)
    n_fence, ao_fence = _height_to_normal_ao(h_fence_mm, tile_mm=1900.0, ao_radius_px=9, ao_gain=0.65)
    f_col = f_col * (1.0 - 0.82 * gap[..., None]) * (0.72 + 0.28 * ao_fence[..., None])
    f_r = (0.72 + 0.22 * f_r + 0.10 * gap).clamp(0.55, 0.96)
    _save_triplet(out_dir, "wood_fence_weathered_2k", f_col, n_fence, ao_fence, f_r, torch.zeros_like(f_r))

    # --- 2. Hand-Split Coastal Cedar Shakes (8 horizontal courses, staggered shakes) ---
    n_rows = 8
    n_cols = 10
    ry_f = gy * n_rows
    r_idx = torch.floor(ry_f).long()
    r_loc = ry_f - r_idx.float()
    # Stagger alternate rows by half a shake + organic width jitter
    cx_f = gx * n_cols + (r_idx.float() % 2.0) * 0.47
    c_idx = torch.floor(cx_f).long() % n_cols
    c_loc = cx_f - torch.floor(cx_f)
    cell_id = r_idx * n_cols + c_idx

    g2 = torch.Generator(device=DEVICE).manual_seed(seed + 22)
    cy_sh = torch.randint(0, 2048, (n_rows * n_cols,), generator=g2, device=DEVICE)
    cx_sh = torch.randint(0, 1024, (n_rows * n_cols,), generator=g2, device=DEVICE)
    c_tint = 0.72 + 0.48 * torch.rand((n_rows * n_cols,), generator=g2, device=DEVICE)
    c_silv = 0.18 + 0.55 * torch.rand((n_rows * n_cols,), generator=g2, device=DEVICE)

    sy2 = ((r_loc * 512.0).long() + cy_sh[cell_id]) % 2048
    sx2 = ((c_loc * 260.0).long() + cx_sh[cell_id]) % 1024
    s_col = bc_v[sy2, sx2]
    s_h = h_v[sy2, sx2]
    s_r = r_v[sy2, sx2]

    # Cedar warm reddish-brown base with salt-bleached silver upper tips & mossy shadow undercuts
    cedar_warm = s_col * torch.tensor([1.12, 0.88, 0.68], device=DEVICE)
    sluma = (cedar_warm[..., 0] * 0.3 + cedar_warm[..., 1] * 0.59 + cedar_warm[..., 2] * 0.11)[..., None]
    csilver = sluma * torch.tensor([1.15, 1.12, 1.06], device=DEVICE) + torch.tensor([0.07, 0.068, 0.062], device=DEVICE)
    s_col = torch.lerp(cedar_warm, csilver, (c_silv[cell_id] * 0.75)[..., None]) * c_tint[cell_id][..., None]

    # Course overlap shadow & thick split butt edge at bottom of each course (r_loc -> 1.0)
    butt_drop = ((0.06 - (1.0 - r_loc)).clamp(0.0, 0.06) / 0.06)
    undercut_shadow = torch.exp(-r_loc * 16.0)
    v_gap = ((0.038 - torch.minimum(c_loc, 1.0 - c_loc)) / 0.038).clamp(0.0, 1.0)
    h_shake_mm = r_loc * 9.0 + s_h * 2.8 - v_gap * 8.0 - butt_drop * 6.0
    n_shake, ao_shake = _height_to_normal_ao(h_shake_mm, tile_mm=1600.0, ao_radius_px=9, ao_gain=0.62)
    ao_shake = (ao_shake * (1.0 - 0.52 * undercut_shadow) * (1.0 - 0.65 * v_gap)).clamp(0.12, 1.0)
    s_col = s_col * (0.45 + 0.55 * ao_shake[..., None])
    s_r = (0.74 + 0.20 * s_r + 0.08 * undercut_shadow).clamp(0.58, 0.96)
    _save_triplet(out_dir, "cedar_shake_2k", s_col, n_shake, ao_shake, s_r, torch.zeros_like(s_r))
    torch.cuda.synchronize()
    print(f"  wood_fence + cedar_shake  {time.perf_counter()-t0:.2f}s")


def gen_roof_gravel(out_dir: Path, res: int = 2048, seed: int = 505):
    """Built-up coastal tar & crushed mineral ballast gravel roof."""
    t0 = time.perf_counter()
    f1a, f2a, ida = _periodic_voronoi(res, 72, 72, 0.94, seed + 1)
    f1b, f2b, idb = _periodic_voronoi(res, 145, 145, 0.94, seed + 2)
    micro = _periodic_fbm(res, [(96, 96, 0.5), (256, 256, 0.5)], seed + 3)
    peb_a = ((f2a - f1a) * 1.4 - 0.08).clamp(0.0, 1.0) ** 0.55
    peb_b = ((f2b - f1b) * 1.3 - 0.12).clamp(0.0, 1.0) ** 0.60
    h_mm = torch.maximum(peb_a * 11.0, peb_b * 6.2) + micro * 1.2
    normal, ao = _height_to_normal_ao(h_mm, tile_mm=1200.0, ao_radius_px=9, ao_gain=0.58)
    # Multi-mineral sea-gravel colors (cream quartz, warm tan sandstone, slate grey, dark tar pits)
    is_a = (peb_a * 11.0 >= peb_b * 6.2).float()
    cid = torch.where(is_a > 0.5, ida, idb)
    col = torch.stack([
        0.22 + 0.34 * cid + 0.06 * micro,
        0.20 + 0.30 * cid + 0.05 * micro,
        0.18 + 0.25 * cid + 0.04 * micro,
    ], dim=-1)
    tar_pit = (1.0 - (h_mm / 3.5).clamp(0.0, 1.0))
    col = torch.lerp(col, torch.tensor([0.04, 0.04, 0.045], device=DEVICE), (tar_pit * 0.78)[..., None])
    col = col * (0.55 + 0.45 * ao[..., None])
    rough = (0.86 - 0.14 * cid + 0.08 * tar_pit).clamp(0.55, 0.96)
    _save_triplet(out_dir, "roof_gravel_2k", col, normal, ao, rough, torch.zeros_like(rough))
    torch.cuda.synchronize()
    print(f"  roof_gravel_2k        {time.perf_counter()-t0:.2f}s")


def gen_cast_iron(out_dir: Path, res: int = 1024, seed: int = 606):
    """Foundry sand-cast municipal iron for manholes, grates & brackets: worn metallic crests + rust-dusted pits."""
    t0 = time.perf_counter()
    pebble = _periodic_fbm(res, [(64, 64, 0.4), (160, 160, 0.38), (320, 320, 0.22)], seed + 1)
    rust_pat = _periodic_fbm(res, [(5, 5, 0.45), (13, 13, 0.35), (32, 32, 0.20)], seed + 2)
    h_mm = pebble * 1.4 + rust_pat * 0.8
    normal, ao = _height_to_normal_ao(h_mm, tile_mm=350.0, ao_radius_px=7, ao_gain=0.55)
    wear = ((pebble - 0.48) * 3.0).clamp(0.0, 1.0)
    rust = ((rust_pat - 0.50) * 2.6 * (1.0 - 0.7 * wear)).clamp(0.0, 1.0)
    iron_col = torch.tensor([0.16, 0.165, 0.175], device=DEVICE) * (0.75 + 0.65 * wear[..., None])
    rust_col = torch.tensor([0.24, 0.105, 0.048], device=DEVICE)
    albedo = torch.lerp(iron_col, rust_col, (rust * 0.75)[..., None]) * (0.70 + 0.30 * ao[..., None])
    rough = (0.52 - 0.22 * wear + 0.38 * rust).clamp(0.24, 0.92)
    metal = (0.86 - 0.74 * rust).clamp(0.08, 0.92)
    _save_triplet(out_dir, "cast_iron_2k", albedo, normal, ao, rough, metal)
    torch.cuda.synchronize()
    print(f"  cast_iron_2k          {time.perf_counter()-t0:.2f}s")


def gen_coastal_sand(out_dir: Path, res: int = 2048, seed: int = 707):
    """Wind-rippled Pacific coastal quartz/feldspar/shell sand."""
    t0 = time.perf_counter()
    u = torch.arange(res, device=DEVICE, dtype=torch.float32) / float(res) * (2.0 * math.pi)
    gy, gx = torch.meshgrid(u, u, indexing="ij")
    warp = (_periodic_fbm(res, [(4, 4, 0.6), (10, 10, 0.4)], seed + 1) - 0.5) * 1.8
    # Asymmetric wind ripples
    ph = 11.0 * gy + 2.0 * gx + warp
    ripple = 0.5 + 0.42 * torch.sin(ph) + 0.14 * torch.sin(2.0 * ph - 0.6)
    grains = _periodic_fbm(res, [(128, 128, 0.35), (320, 320, 0.35), (640, 640, 0.30)], seed + 2)
    speck = _periodic_value_noise(res, 768, 768, seed + 12)
    macro = _periodic_fbm(res, [(3, 3, 0.5), (9, 9, 0.5)], seed + 3)
    h_mm = ripple * 13.5 + grains * 1.45 + speck * 0.55 + macro * 4.5
    normal, ao = _height_to_normal_ao(h_mm, tile_mm=1800.0, ao_radius_px=9, ao_gain=0.52)
    albedo = torch.tensor([0.50, 0.43, 0.32], device=DEVICE) * (0.82 + 0.24 * macro[..., None] + 0.16 * (grains - 0.5)[..., None] + 0.12 * (speck - 0.5)[..., None])
    albedo = albedo * (0.72 + 0.28 * ao[..., None])
    rough = (0.88 - 0.12 * (grains > 0.78).float()).clamp(0.68, 0.95)
    _save_triplet(out_dir, "coastal_sand_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    torch.cuda.synchronize()
    print(f"  coastal_sand_2k       {time.perf_counter()-t0:.2f}s")


def pack_simulature_bark(simulature_root: Path, out_dir: Path):
    """Pack Simulature's verified zero-seam Ponderosa bark directly into a 2K PBR triplet."""
    t0 = time.perf_counter()
    bark_dir = simulature_root / "out" / "ponderosa_bark"
    if not (bark_dir / "basecolor.png").is_file():
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=2048, flaking=0.55, lichen=0.22, seed=747), bark_dir)
    Image.open(bark_dir / "basecolor.png").convert("RGB").save(out_dir / "coastal_bark_2k_albedo.png")
    Image.open(bark_dir / "normalGL.png").convert("RGB").save(out_dir / "coastal_bark_2k_normal.png")
    ao = np.asarray(Image.open(bark_dir / "ao.png").convert("L"), dtype=np.uint8)
    rgh = np.asarray(Image.open(bark_dir / "roughness.png").convert("L"), dtype=np.uint8)
    met = np.zeros_like(ao)
    Image.fromarray(np.stack([ao, rgh, met], axis=-1), mode="RGB").save(out_dir / "coastal_bark_2k_mr.png")
    print(f"  coastal_bark_2k       {time.perf_counter()-t0:.2f}s (packed from Simulature ponderosa_bark)")


def generate_surface_suite(out_dir: Path, cache_root: Path | None = None):
    """Generate all 9 seamless 2K physics PBR architectural & terrain surface triplets."""
    print(f"[Simulature] Generating 2K physics PBR surface pack -> {out_dir} ({DEVICE})")
    t_all = time.perf_counter()
    cache_base = cache_root if cache_root is not None else (Path(__file__).resolve().parents[2] / "out")
    gen_asphalt_weathered(out_dir)
    gen_concrete_broom(out_dir)
    gen_stucco_california(out_dir)
    gen_wood_fence_and_shakes(out_dir, cache_base)
    gen_roof_gravel(out_dir)
    gen_cast_iron(out_dir)
    gen_coastal_sand(out_dir)
    pack_simulature_bark(cache_base.parent, out_dir)
    print(f"[Simulature] All 9 2K PBR surface packs generated in {time.perf_counter()-t_all:.2f}s!")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generate_surface_suite(root / "out" / "surface_suite_2k", root / "out")
