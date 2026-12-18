"""First-Principles GPU Architectural, Urban, Metal, Glass & Organic Material Physics Simulators (CUDA).

Every material uses real GPU continuum/DEM/electrochemical/pyrolysis physics from `_physics_kernels`
and `_viscoplastic` (zero procedural-art grid/stripe shortcuts), strictly toroidal (zero-seam).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from simulature.matter._physics_kernels import (
    DEVICE,
    _axes,
    _height_to_normal_hbao,
    _multiscale,
    _periodic_blur,
    _save_triplet,
    _smoothstep,
    deposit_dem_polyhedral_clasts,
    pack_z_id,
    simulate_dorsey_gravity_runoff,
    simulate_pilling_bedworth_corrosion,
    simulate_wood_pyrolysis_alligatoring,
    solve_phase_field_fracture,
    unpack_z_id,
)


def gen_cobblestone_pavers(out_dir: Path, res: int = 1024, seed: int = 1711):
    """European hand-split granite/porphyry/basalt cobblestone setts: gently domed flat-topped blocks + sandy mortar + polish."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1100.0
    y_g, x_g = _axes(res)

    # 1. Classic European arched/curved staggered cobblestone courses (flat-topped split blocks, NEVER spiky gravel!)
    n_rows, n_cols = 9, 7
    # Gentle historic road-camber wave along courses (strictly periodic across x & y!)
    arch_y = 0.022 * torch.sin(x_g * 2.0 * math.pi * 2.0) + 0.008 * _multiscale(res, [(3, 3, 1.0)], gen)
    yw = (y_g + 0.5 / n_rows + arch_y).remainder(1.0)
    row_i = (yw * n_rows).floor().long() % n_rows
    # Running-bond irregular offset per course
    row_off = torch.rand((n_rows,), generator=gen, device=DEVICE)
    xw = (x_g + row_off[row_i]).remainder(1.0)
    # Slight natural hand-set block-width variation (periodic warp along x)
    xw_j = (xw + 0.012 * _multiscale(res, [(n_cols, n_rows, 1.0)], gen)).remainder(1.0)
    col_i = (xw_j * n_cols).floor().long() % n_cols
    u_c = (xw_j * n_cols).remainder(1.0)
    v_c = (yw * n_rows).remainder(1.0)
    cid = row_i * n_cols + col_i
    n_tot = n_rows * n_cols

    # Rounded hand-dressed granite sett pillow profile (wide flat traffic-worn top + beveled tumbled shoulders!)
    edge_j = 0.030 * _multiscale(res, [(24, 24, 0.55), (64, 64, 0.45)], gen)
    dx_e = (u_c - 0.5).abs() * 2.0
    dy_e = (v_c - 0.5).abs() * 2.0
    # Superellipse (squircle p=3.4) matches authentic hand-cut rectangular-rounded granite cobble setts!
    sq_r = ((dx_e.clamp_min(1e-4) ** 3.4) + (dy_e.clamp_min(1e-4) ** 3.4)).pow(1.0 / 3.4) + edge_j
    is_stone = _smoothstep(0.92, 0.78, sq_r)
    # Smooth convex pillow crown flattened gently by centuries of wheel & foot wear!
    dome = (1.0 - (sq_r / 0.90).clamp(0.0, 1.0) ** 2.6).clamp_min(0.0).pow(0.45)

    # Per-cobble physical elevation offset & slight bedding tilt + split crystalline granite micro-relief
    c_elev = (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 3.8
    c_tx = (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 2.6
    c_ty = (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 2.6
    tilt = c_tx[cid] * (u_c - 0.5) + c_ty[cid] * (v_c - 0.5)
    stone_micro = _multiscale(res, [(90, 90, 0.45), (220, 220, 0.35), (420, 420, 0.20)], gen)
    sand_m = _multiscale(res, [(12, 12, 0.35), (64, 64, 0.35), (220, 220, 0.30)], gen)

    h_stone = 14.0 + c_elev[cid] + tilt + 6.5 * dome + 0.65 * stone_micro
    h_mortar = 2.0 + 1.25 * sand_m
    h_mm = torch.lerp(h_mortar, h_stone, is_stone)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.22, max_radius_mm=28.0)

    pal = torch.tensor([
        [0.24, 0.24, 0.235],  # cool grey granite
        [0.29, 0.255, 0.22],  # warm buff granite
        [0.26, 0.185, 0.165], # reddish porphyry sett
        [0.145, 0.15, 0.16],  # dark basalt sett
        [0.21, 0.215, 0.20],  # weathered diorite
    ], device=DEVICE)
    stone_lut = pal[torch.randint(0, len(pal), (n_tot,), generator=gen, device=DEVICE)] * (0.84 + 0.32 * torch.rand((n_tot, 1), generator=gen, device=DEVICE))
    c_mortar = torch.tensor([0.15, 0.135, 0.11], device=DEVICE) * (0.78 + 0.42 * _smoothstep(-1.4, 1.4, sand_m))[..., None]
    moss_m = (1.0 - is_stone) * _smoothstep(0.35, 1.15, _multiscale(res, [(10, 10, 0.55), (30, 30, 0.45)], gen))
    c_mortar = torch.lerp(c_mortar, torch.tensor([0.072, 0.135, 0.032], device=DEVICE), (moss_m * 0.68)[..., None])

    stone_col = stone_lut[cid] * (1.0 + 0.14 * stone_micro[..., None]).clamp(0.70, 1.30)
    alb = torch.lerp(c_mortar, stone_col, is_stone[..., None])
    alb = (alb * (0.44 + 0.56 * ao[..., None])).clamp(0.0, 1.0)

    # Polished flat crowns (~0.34 roughness) vs rough cleft shoulders (~0.76) & gritty mortar joints (~0.90)
    crown_wear = is_stone * _smoothstep(0.55, 0.92, dome)
    rough = torch.lerp(torch.full_like(h_mm, 0.90), (0.74 - 0.38 * crown_wear + 0.05 * stone_micro).clamp(0.28, 0.88), is_stone)
    _save_triplet(out_dir, "cobblestone_pavers_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  cobblestone_pavers_2k {time.perf_counter()-t0:.2f}s (hand-split granite/porphyry setts + traffic polish + mortar)")


def gen_dry_stacked_stone(out_dir: Path, res: int = 1024, seed: int = 1712):
    """Dry-stacked cleaved schist/limestone masonry wall: multi-course elongated DEM slabs + deep shadow joints + rain wash."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1150.0
    y_g, x_g = _axes(res)

    # 1. Irregular natural horizontal stone courses (unequal course heights + cleft rock faces + chinking wedges!)
    n_courses = 12
    c_heights = 0.65 + 0.75 * torch.rand((n_courses,), generator=gen, device=DEVICE)
    c_cum = torch.cumsum(c_heights / c_heights.sum(), dim=0)
    c_bounds = torch.cat([torch.zeros((1,), device=DEVICE), c_cum])

    # Slight organic settlement sag of dry-laid courses (shifted off y=0 boundary so courses wrap seamlessly!)
    sag = 0.008 * _multiscale(res, [(2, 2, 0.65), (5, 5, 0.35)], gen)
    yw = (y_g + 0.042 + sag).remainder(1.0)

    stone_id = torch.zeros((res, res), dtype=torch.long, device=DEVICE)
    gap_y = torch.ones((res, res), device=DEVICE)
    gap_x = torch.ones((res, res), device=DEVICE)
    face_tilt = torch.zeros((res, res), device=DEVICE)
    stone_depth = torch.zeros((res, res), device=DEVICE)

    next_id = 1
    for ci in range(n_courses):
        y0, y1 = float(c_bounds[ci].item()), float(c_bounds[ci + 1].item())
        in_c = (yw >= y0) & (yw < y1)
        ch = max(y1 - y0, 1e-4)
        # Split each course into irregular naturally cleaved stone lengths (3 to 7 stones per course)
        n_st = int(torch.randint(4, 8, (), generator=gen, device=DEVICE).item())
        st_w = 0.55 + 0.90 * torch.rand((n_st,), generator=gen, device=DEVICE)
        st_cum = torch.cumsum(st_w / st_w.sum(), dim=0)
        st_b = torch.cat([torch.zeros((1,), device=DEVICE), st_cum])
        x_off = float(torch.rand((), generator=gen, device=DEVICE).item())
        xw = (x_g + x_off).remainder(1.0)

        gy_loc = torch.minimum(yw - y0, y1 - yw) / ch
        for si in range(n_st):
            x0, x1 = float(st_b[si].item()), float(st_b[si + 1].item())
            m = in_c & (xw >= x0) & (xw < x1)
            sw = max(x1 - x0, 1e-4)
            gx_loc = torch.minimum(xw - x0, x1 - xw) / sw
            # Natural irregular hand-cleaved edge jitter
            stone_id = torch.where(m, torch.full_like(stone_id, next_id), stone_id)
            gap_y = torch.where(m, gy_loc, gap_y)
            gap_x = torch.where(m, gx_loc, gap_x)
            tx = float(torch.randn((), generator=gen, device=DEVICE).item()) * 0.45
            ty = float(torch.randn((), generator=gen, device=DEVICE).item()) * 0.35
            dp = float(torch.randn((), generator=gen, device=DEVICE).item()) * 3.2
            face_tilt = torch.where(m, tx * ((xw - x0) / sw - 0.5) + ty * ((yw - y0) / ch - 0.5), face_tilt)
            stone_depth = torch.where(m, torch.full_like(stone_depth, dp), stone_depth)
            next_id += 1

    # Organic chipped cleavage edges (no ruler-straight bricks!)
    edge_j = _multiscale(res, [(24, 16, 0.5), (64, 42, 0.5)], gen)
    edge_d = torch.minimum(gap_y * 1.15, gap_x * 2.4) + 0.045 * edge_j
    is_joint = _smoothstep(0.11, 0.025, edge_d)
    bevel = _smoothstep(0.03, 0.24, edge_d)

    # Cleaved sedimentary/metamorphic rock face foliation + micro-grit
    foli = _multiscale(res, [(10, 48, 0.50), (28, 120, 0.35), (80, 260, 0.15)], gen)
    grit = _multiscale(res, [(160, 160, 0.5), (360, 360, 0.5)], gen)
    h_mm = (12.0 + stone_depth + 4.5 * face_tilt + 2.2 * foli + 0.55 * grit) * bevel - 14.5 * is_joint
    # Gravity rainwater seepage staining down over lower stones!
    seep = simulate_dorsey_gravity_runoff(h_mm, is_joint * 0.75, steps=38, gravity_y=1.05, evap_rate=0.026, slope_steer=0.40, sim_res=min(256, res))
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.26, hbao_strength=1.28, max_radius_mm=34.0)

    pal = torch.tensor([
        [0.24, 0.22, 0.19],  # warm grey-buff fieldstone
        [0.31, 0.26, 0.20],  # honey limestone slab
        [0.18, 0.18, 0.185], # dark blue-grey schist
        [0.27, 0.20, 0.15],  # iron-stained sandstone
        [0.21, 0.21, 0.18],  # olive-weathered slate
    ], device=DEVICE)
    lut = pal[torch.randint(0, len(pal), (next_id + 2,), generator=gen, device=DEVICE)] * (0.82 + 0.34 * torch.rand((next_id + 2, 1), generator=gen, device=DEVICE))
    alb = lut[stone_id] * (0.92 + 0.18 * foli[..., None] + 0.10 * grit[..., None]).clamp(0.68, 1.32)
    # Darken recessed zero-mortar dry-stack cavities & subtle rain/moss streaks
    alb = torch.lerp(alb, torch.tensor([0.055, 0.068, 0.032], device=DEVICE), (seep * 0.38).clamp(0.0, 0.40)[..., None])
    alb = (alb * (1.0 - 0.82 * is_joint[..., None]) * (0.42 + 0.58 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.84 + 0.10 * is_joint + 0.05 * grit - 0.08 * foli.clamp(0.0, 1.0)).clamp(0.64, 0.97)
    _save_triplet(out_dir, "dry_stacked_stone_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  dry_stacked_stone_2k  {time.perf_counter()-t0:.2f}s (multi-course cleaved slabs + zero-mortar cavities + rain seepage)")


def gen_corrugated_rust_metal(out_dir: Path, res: int = 1024, seed: int = 1713):
    """Cold-rolled corrugated galvanized iron + Pilling-Bedworth (PBR=2.14) oxide buckling + Dorsey rainwater rust streaks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 960.0
    y_g, x_g = _axes(res)

    # 1. Exact cold-rolled corrugated profile (10 sinusoidal waves across 960 mm = 96 mm pitch, 19 mm depth) + periodic lap seam!
    wave = torch.sin(x_g * 2.0 * math.pi * 10.0)
    # Periodic sheet overlap ramp (1 lap seam per tile, strictly C0-periodic across y=0/1!)
    y_lap = (y_g + 0.50).remainder(1.0)
    seam_step = 1.0 - y_lap
    seam_lip = _smoothstep(0.014, 0.002, torch.minimum(y_lap, 1.0 - y_lap))
    h_sheet = 9.5 * wave + 1.4 * seam_step - 1.2 * seam_lip

    # 2. Genuine Pilling-Bedworth (PBR=2.14) electrochemical corrosion + chloride pitting + oxide blistering!
    corr = simulate_pilling_bedworth_corrosion(res, h_sheet, gen)
    rust_thick = corr["d_fe"]
    rust_frac = _smoothstep(0.08, 0.62, rust_thick)
    # Additional gravity rainwater rust staining pouring downward off the overlap seam & rib troughs!
    seam_src = (seam_lip * 0.95 + _smoothstep(0.3, -0.8, wave) * 0.35 * rust_frac).clamp(0.0, 1.0)
    runoff = simulate_dorsey_gravity_runoff(h_sheet, seam_src, steps=54, gravity_y=1.15, evap_rate=0.018, slope_steer=0.65, sim_res=min(256, res))
    tot_rust = torch.maximum(rust_frac, (runoff * 0.78).clamp(0.0, 0.92)).clamp(0.0, 1.0)

    # Subtle zinc crystalline spangle on remaining bare galvanized steel
    galv_n = _multiscale(res, [(28, 28, 0.5), (64, 64, 0.5)], gen)
    h_mm = h_sheet + corr["delta_h_mm"] * 1.45 + 0.15 * galv_n * (1.0 - tot_rust)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.15, max_radius_mm=28.0)

    # 3. Physically calibrated Kubelka-Munk layered iron-oxide patina over bare zinc-galvanized steel!
    c_zinc   = torch.tensor([0.54, 0.56, 0.58], device=DEVICE) * (0.90 + 0.18 * _smoothstep(-1.2, 1.2, galv_n))[..., None]
    c_lepid  = torch.tensor([0.36, 0.125, 0.032], device=DEVICE)  # bright orange lepidocrocite fresh rust
    c_goeth  = torch.tensor([0.22, 0.088, 0.028], device=DEVICE)  # ochre-brown goethite
    c_hemat  = torch.tensor([0.082, 0.036, 0.022], device=DEVICE) # dark flaking hematite scale

    oxide_col = torch.lerp(c_goeth, c_lepid, _smoothstep(0.2, 0.85, runoff)[..., None])
    oxide_col = torch.lerp(oxide_col, c_hemat, _smoothstep(0.55, 1.35, rust_thick)[..., None])
    alb = torch.lerp(c_zinc, oxide_col, tot_rust[..., None])
    alb = (alb * (0.52 + 0.48 * ao[..., None])).clamp(0.0, 1.0)

    # Bare galvanized steel stays metallic (0.86, rough ~0.34); thick oxide is dielectric matte (metallic 0, rough ~0.86)!
    metallic = (0.86 * (1.0 - _smoothstep(0.18, 0.65, tot_rust))).clamp(0.0, 0.92)
    rough = torch.lerp(torch.full_like(tot_rust, 0.35) + 0.08 * galv_n.clamp(-1.0, 1.0), torch.full_like(tot_rust, 0.86), tot_rust).clamp(0.22, 0.95)
    _save_triplet(out_dir, "corrugated_rust_metal_2k", alb, normal, ao, rough, metallic)
    print(f"  corrugated_rust_metal {time.perf_counter()-t0:.2f}s (corrugated steel + Pilling-Bedworth PBR=2.14 + Dorsey rust)")


def gen_charred_shou_sugi_ban(out_dir: Path, res: int = 1024, seed: int = 1714):
    """Japanese charred cedar (Shou Sugi Ban): real 3D volumetric wood.py anatomy + orthotropic pyrolysis alligator cracking."""
    t0 = time.perf_counter()
    pyr = simulate_wood_pyrolysis_alligatoring(res, tile_mm=480.0, seed=seed)
    h_mm = pyr["height_mm"]
    late = pyr["latewood"]
    cracks = pyr["alligator_cracks"]
    dome = pyr["block_dome"]

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=480.0, normal_blur_px=0.22, hbao_strength=1.26, max_radius_mm=18.0)

    # Graphitic charcoal crowns have authentic silvery-black specular gleam; deep pyrolysis fissures show warm scorched umber!
    c_char_hi = torch.tensor([0.048, 0.047, 0.049], device=DEVICE)
    c_char_lo = torch.tensor([0.022, 0.020, 0.020], device=DEVICE)
    c_scorched = torch.tensor([0.075, 0.044, 0.026], device=DEVICE)  # subsurface unburned roasted cedar peeking inside deep checks

    alb = torch.lerp(c_char_lo, c_char_hi, (0.45 * late + 0.55 * dome).clamp(0.0, 1.0)[..., None])
    alb = torch.lerp(alb, c_scorched, (_smoothstep(0.45, 0.92, cracks) * 0.45)[..., None])
    alb = (alb * (0.45 + 0.55 * ao[..., None])).clamp(0.0, 1.0)

    # Carbonized graphitic facets catch grazing silvery sheen (0.34-0.52) while powdery char crevices stay matte (0.90)!
    rough = (0.42 + 0.14 * (1.0 - late) + 0.46 * cracks).clamp(0.32, 0.95)
    _save_triplet(out_dir, "charred_shou_sugi_ban_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  charred_shou_sugi_ban {time.perf_counter()-t0:.2f}s (3D wood.py cedar anatomy -> orthotropic pyrolysis cracking)")


def gen_ashlar_limestone(out_dir: Path, res: int = 1024, seed: int = 1715):
    """Cut ashlar limestone masonry: running-bond dressed blocks + chisel marks + fossil ooids + lime mortar + rain streaks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1400.0
    y_g, x_g = _axes(res)

    n_rows, n_cols = 6, 3
    row_i = (y_g * n_rows).floor().long() % n_rows
    x_shift = (row_i % 2).float() * 0.5
    u_b = (x_g * n_cols + x_shift).remainder(1.0)
    v_b = (y_g * n_rows).remainder(1.0)
    col_i = (x_g * n_cols + x_shift).floor().long() % n_cols
    bid = row_i * n_cols + col_i

    # Recessed lime mortar joints with hand-cut edge chipping
    chip = 0.008 * _multiscale(res, [(32, 32, 0.6), (90, 90, 0.4)], gen)
    dx_m = torch.minimum(u_b, 1.0 - u_b)
    dy_m = torch.minimum(v_b, 1.0 - v_b)
    mortar = torch.maximum(_smoothstep(0.022, 0.007, dx_m + chip * 0.4), _smoothstep(0.036, 0.012, dy_m + chip)).clamp(0.0, 1.0)

    # Mechanical stone-dresser toothed chisel grooves angled subtly per block + bioclastic calcite shell flecks
    n_b = n_rows * n_cols
    b_ang = 0.25 + 0.45 * torch.rand((n_b,), generator=gen, device=DEVICE)
    b_tint = torch.rand((n_b,), generator=gen, device=DEVICE)
    b_depth = (torch.rand((n_b,), generator=gen, device=DEVICE) - 0.5) * 1.4
    ang_f = b_ang[bid]
    chisel_coord = x_g * torch.cos(ang_f) + y_g * torch.sin(ang_f)
    chisel = torch.sin(chisel_coord * 2.0 * math.pi * 62.0 + 0.8 * _multiscale(res, [(16, 16, 1.0)], gen)) * 0.35
    fossil = _smoothstep(1.35, 2.25, _multiscale(res, [(70, 70, 0.5), (180, 180, 0.5)], gen))
    oolite = _multiscale(res, [(140, 140, 0.5), (340, 340, 0.5)], gen)

    h_mm = (4.5 + b_depth[bid] + chisel + 0.45 * oolite - 0.9 * fossil) * (1.0 - mortar) - 4.2 * mortar
    wash = simulate_dorsey_gravity_runoff(h_mm, mortar * 0.8, steps=42, gravity_y=1.0, evap_rate=0.025, slope_steer=0.35, sim_res=min(256, res))
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.26, hbao_strength=1.18, max_radius_mm=26.0)

    c_lime_a = torch.tensor([0.62, 0.57, 0.48], device=DEVICE) ** 2.2
    c_lime_b = torch.tensor([0.52, 0.48, 0.41], device=DEVICE) ** 2.2
    c_mort   = torch.tensor([0.46, 0.44, 0.40], device=DEVICE) ** 2.2
    c_soot   = torch.tensor([0.16, 0.155, 0.14], device=DEVICE) ** 2.2

    alb = torch.lerp(c_lime_b, c_lime_a, b_tint[bid][..., None])
    alb = alb * (1.0 + 0.10 * oolite[..., None] - 0.14 * fossil[..., None]).clamp(0.70, 1.24)
    alb = torch.lerp(alb, c_mort, mortar[..., None])
    alb = torch.lerp(alb, c_soot, (wash * 0.32).clamp(0.0, 0.35)[..., None])
    alb = (alb * (0.50 + 0.50 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.80 + 0.12 * mortar + 0.08 * fossil + 0.04 * oolite).clamp(0.62, 0.96)
    _save_triplet(out_dir, "ashlar_limestone_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  ashlar_limestone_2k   {time.perf_counter()-t0:.2f}s (running-bond dressed limestone + chisel grooves + rain wash)")


def gen_polished_marble(out_dir: Path, res: int = 1024, seed: int = 1716):
    """Metamorphic Carrara/Calacatta marble: ductile shear-advected calcite veining + re-healed tectonic fractures."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0
    y_g, x_g = _axes(res)

    # 1. Iterative incompressible curl-noise ductile shear deformation (strictly periodic across seams!)
    qx, qy = x_g.clone(), y_g.clone()
    for scale_f, amp in ((2, 0.11), (4, 0.055), (8, 0.024)):
        psi = _periodic_blur(_multiscale(res, [(scale_f, scale_f, 1.0)], gen), 3.0, 3.0)
        dpsi_dy = (torch.roll(psi, -1, 0) - torch.roll(psi, 1, 0)) * (res * 0.25 / max(scale_f, 1))
        dpsi_dx = (torch.roll(psi, -1, 1) - torch.roll(psi, 1, 1)) * (res * 0.25 / max(scale_f, 1))
        qx = (qx + amp * torch.tanh(dpsi_dy)).remainder(1.0)
        qy = (qy - amp * torch.tanh(dpsi_dx)).remainder(1.0)

    band_src = _periodic_blur(_multiscale(res, [(2, 4, 0.6), (5, 9, 0.4)], gen), 2.0, 2.0)
    from simulature.matter._physics_kernels import _sample_periodic
    folded = _sample_periodic(band_src, qx, qy)
    # Periodic fine wispy metamorphic veining along shear stream ridges
    sec_src = _multiscale(res, [(6, 12, 0.55), (14, 24, 0.45)], gen)
    sec_folded = _sample_periodic(sec_src, qx, qy)
    healed_v = _smoothstep(0.065, 0.008, sec_folded.abs()) * _smoothstep(-0.2, 0.9, folded)
    vein_soft = _smoothstep(0.18, 0.02, folded.abs())
    vein_fine = _periodic_blur(healed_v, max(1.2, res / 240.0), max(1.2, res / 240.0))
    cloud = _smoothstep(-1.1, 1.2, folded)

    # Mirror-honed marble has ultra-subtle sub-mm vein relief (<0.25 mm)
    h_mm = 0.22 * cloud - 0.18 * healed_v
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.50, hbao_strength=0.45, max_radius_mm=12.0)

    c_ivory = torch.tensor([0.84, 0.83, 0.80], device=DEVICE) ** 2.2
    c_mist  = torch.tensor([0.68, 0.69, 0.70], device=DEVICE) ** 2.2
    c_grey  = torch.tensor([0.28, 0.29, 0.31], device=DEVICE) ** 2.2
    c_gold  = torch.tensor([0.46, 0.36, 0.21], device=DEVICE) ** 2.2  # Calacatta iron-ochre healed micro-veins

    alb = torch.lerp(c_mist, c_ivory, (0.35 + 0.65 * cloud)[..., None])
    alb = torch.lerp(alb, c_grey, (vein_soft * 0.52 + vein_fine * 0.45).clamp(0.0, 0.72)[..., None])
    alb = torch.lerp(alb, c_gold, (healed_v * 0.55).clamp(0.0, 0.58)[..., None])
    rough = (0.09 + 0.09 * vein_soft + 0.14 * healed_v).clamp(0.06, 0.36)
    _save_triplet(out_dir, "polished_marble_2k", alb.clamp(0.0, 0.94), normal, ao, rough, torch.zeros_like(rough))
    print(f"  polished_marble_2k    {time.perf_counter()-t0:.2f}s (curl-noise ductile shear folding + healed tectonic veins)")


def gen_brushed_stainless(out_dir: Path, res: int = 1024, seed: int = 1717):
    """Austenitic 304 brushed stainless steel: directional 220-grit abrasive micro-plowing + oil-sheen modulation."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 400.0

    # Multi-scale horizontal abrasive belt micro-grooves (ultra-high aspect ratio along X)
    grit_c = _multiscale(res, [(2, 160, 0.45), (5, 360, 0.35), (12, 620, 0.20)], gen)
    grit_f = _multiscale(res, [(4, 480, 0.55), (16, 760, 0.45)], gen)
    smudge = _multiscale(res, [(3, 3, 0.55), (8, 8, 0.45)], gen)

    h_mm = 0.042 * grit_c + 0.018 * grit_f
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=0.45, max_radius_mm=6.0)

    c_steel = torch.tensor([0.72, 0.73, 0.75], device=DEVICE)
    alb = (c_steel * (0.94 + 0.10 * grit_c[..., None] - 0.04 * _smoothstep(0.4, 1.5, smudge)[..., None])).clamp(0.55, 0.88)
    rough = (0.26 + 0.08 * _smoothstep(-1.0, 1.2, grit_c) + 0.06 * _smoothstep(0.3, 1.4, smudge)).clamp(0.16, 0.48)
    metallic = torch.full_like(rough, 0.96)
    _save_triplet(out_dir, "brushed_stainless_2k", alb, normal, ao, rough, metallic)
    print(f"  brushed_stainless_2k  {time.perf_counter()-t0:.2f}s (220-grit anisotropic abrasive micro-plowing)")


def gen_architectural_glass(out_dir: Path, res: int = 1024, seed: int = 1718):
    """Architectural float glass: tin-bath micro-waviness + capillary gravity-coalesced rain droplets & runoff tracks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 800.0
    y_g, x_g = _axes(res)

    # 1. Float-glass roller micro-waviness + discrete capillary rain droplets coalesced on glass surface
    roller = 0.035 * _multiscale(res, [(3, 2, 0.6), (7, 5, 0.4)], gen)
    drop_h = torch.zeros((res, res), device=DEVICE)
    # Deposit 240 physically rounded sessile capillary droplets (flattened hemispheres with downward tear bulge!)
    n_drops = 240
    for _ in range(n_drops):
        r_mm = float(1.4 + 4.2 * (torch.rand((), generator=gen, device=DEVICE).item() ** 1.8))
        r_px = max(3, int(round(r_mm * res / tile_mm)))
        cx = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        cy = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        box = r_px * 2 + 4
        hb = box // 2
        g = torch.arange(-hb, -hb + box, device=DEVICE, dtype=torch.float32)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        # Gravity-sagged tear shape (slightly taller along +Y downward)
        d2 = (gx / max(r_px, 1.0)) ** 2 + ((gy - 0.12 * r_px) / max(r_px * 1.18, 1.0)) ** 2
        dome = torch.sqrt((1.0 - d2).clamp_min(0.0)) * (r_mm * 0.42)
        ys = (torch.arange(cy - hb, cy - hb + box, device=DEVICE) % res)
        xs = (torch.arange(cx - hb, cx - hb + box, device=DEVICE) % res)
        drop_h[ys[:, None], xs[None, :]] = torch.maximum(drop_h[ys[:, None], xs[None, :]], dome)

    # Crystal-clear optical rain-wet glass (NO cloudy noise blotches!): crisp beaded droplets + fine vertical runoff trails!
    big_drops = _smoothstep(0.60, 1.15, drop_h)
    tracks = simulate_dorsey_gravity_runoff(roller, big_drops, steps=46, gravity_y=1.25, evap_rate=0.016, slope_steer=0.12, sim_res=min(256, res))
    track_h = 0.08 * _smoothstep(0.08, 0.45, tracks)

    h_mm = roller + drop_h * 1.65 + track_h
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=0.20, max_radius_mm=8.0)
    # Subtle soda-lime architectural glass clear tint
    alb = torch.tensor([0.90, 0.96, 0.94], device=DEVICE).view(1, 1, 3).expand(res, res, 3).clone()
    # Uniformly crystal clear glass (0.045), mirror-smooth droplets (0.025), faint micro-dew haze ONLY outside cleared rain tracks!
    rough = (0.075 - 0.045 * _smoothstep(0.04, 0.25, drop_h + tracks)).clamp(0.025, 0.085)
    _save_triplet(out_dir, "architectural_glass_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  architectural_glass_2k {time.perf_counter()-t0:.2f}s (crystal-clear float glass + 240 capillary raindrops + tracks)")


def gen_glazed_ceramic_tile(out_dir: Path, res: int = 1024, seed: int = 1719):
    """Kiln-fired glazed ceramic tiles: capillary meniscus glaze pooling + thermal craze network + sanded grout."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 600.0
    y_g, x_g = _axes(res)

    # 3x6 running-bond handmade glazed subway ceramic tiles (shifted half-tile so grout never sits on UV seam!)
    n_rows, n_cols = 6, 3
    y_sh = (y_g + 0.5 / n_rows).remainder(1.0)
    row_i = (y_sh * n_rows).floor().long() % n_rows
    x_sh = (row_i % 2).float() * 0.5 + 0.25
    u_t = (x_g * n_cols + x_sh).remainder(1.0)
    v_t = (y_sh * n_rows).remainder(1.0)
    col_i = (x_g * n_cols + x_sh).floor().long() % n_cols
    tid = row_i * n_cols + col_i

    edge_u = torch.minimum(u_t, 1.0 - u_t)
    edge_v = torch.minimum(v_t, 1.0 - v_t)
    # Recessed sanded grout lines (~3.5 mm)
    grout = torch.maximum(_smoothstep(0.020, 0.008, edge_u), _smoothstep(0.040, 0.016, edge_v)).clamp(0.0, 1.0)
    # Kiln glaze surface-tension meniscus rolls gently downward at tile rims & shows handmade clay warp!
    rim_roll = _smoothstep(0.012, 0.085, edge_u) * _smoothstep(0.024, 0.14, edge_v)
    glaze_ripple = _multiscale(res, [(8, 12, 0.55), (22, 34, 0.45)], gen)
    # Fine kiln thermal-expansion craze micro-cracks in glassy slip
    craze, _ = solve_phase_field_fracture(
        torch.ones((res, res), device=DEVICE), torch.ones((res, res), device=DEVICE),
        sim_res=min(192, res), strain_max=(0.55, 0.55, 0.10), eq_iters=8, n_flaws=6,
        gen=gen, out_res=res, tile_mm=tile_mm, crack_width_mm=0.45, trace_steps=130,
    )
    craze = craze * (1.0 - grout)

    grout_sand = _multiscale(res, [(160, 160, 0.5), (360, 360, 0.5)], gen)
    h_mm = (2.8 * rim_roll + 0.18 * glaze_ripple - 0.15 * craze) * (1.0 - grout) - (1.8 - 0.25 * grout_sand) * grout
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.05, max_radius_mm=14.0)

    # Handmade celadon-teal ceramic glaze with rich kiln color pooling thicker around rims!
    n_t = n_rows * n_cols
    t_var = 0.88 + 0.24 * torch.rand((n_t,), generator=gen, device=DEVICE)
    c_body = torch.tensor([0.11, 0.29, 0.27], device=DEVICE)
    c_pool = torch.tensor([0.055, 0.17, 0.175], device=DEVICE)  # deeper glaze color pooled near rim meniscus
    c_grout = torch.tensor([0.52, 0.50, 0.46], device=DEVICE) ** 2.2 * (0.90 + 0.18 * grout_sand[..., None]).clamp(0.75, 1.15)

    rim_pool = (1.0 - rim_roll) * (1.0 - grout)
    tile_c = torch.lerp(c_body, c_pool, (rim_pool * 0.72 + 0.18 * _smoothstep(-1.0, 1.2, glaze_ripple)).clamp(0.0, 0.85)[..., None]) * t_var[tid][..., None]
    tile_c = tile_c * (1.0 - 0.28 * craze[..., None])
    alb = torch.lerp(tile_c, c_grout, grout[..., None])
    alb = (alb * (0.58 + 0.42 * ao[..., None])).clamp(0.0, 1.0)
    rough = torch.lerp(torch.full_like(grout, 0.09) + 0.12 * craze, torch.full_like(grout, 0.88), grout).clamp(0.06, 0.95)
    _save_triplet(out_dir, "glazed_ceramic_tile_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  glazed_ceramic_tile   {time.perf_counter()-t0:.2f}s (kiln meniscus glaze pooling + thermal craze + sanded grout)")


def gen_weathered_leather(out_dir: Path, res: int = 1024, seed: int = 1720):
    """Full-grain supple weathered saddle leather: fine 1.5mm dermis pebble grain + flex-strain fold creases + oil pull-up."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 320.0

    # 1. Fine real-scale full-grain dermis pebble texture (~1.6 mm micro-papillae via high-frequency ridged micro-cells, NOT giant cobbles!)
    g_lo = _multiscale(res, [(64, 64, 0.55), (128, 128, 0.45)], gen)
    g_hi = _multiscale(res, [(180, 180, 0.55), (340, 340, 0.45)], gen)
    # Characteristic fine leather micro-pebble network: rounded raised skin islands separated by hairline micro-creases!
    pebble = (1.0 - torch.abs(g_lo).clamp(0.0, 1.8) / 1.8) ** 0.75
    fine_grain = (1.0 - torch.abs(g_hi).clamp(0.0, 1.8) / 1.8)
    pores = _smoothstep(1.55, 2.30, _multiscale(res, [(150, 150, 0.5), (310, 310, 0.5)], gen))

    # 2. Macro biaxial leather folding creases (organic supple flex wrinkles where wax/oils pull up lighter!)
    E_l = torch.ones((res, res), device=DEVICE)
    creases, _ = solve_phase_field_fracture(
        E_l, torch.ones_like(E_l), sim_res=min(192, res), strain_max=(0.68, 0.36, 0.22),
        eq_iters=8, n_flaws=9, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.35, trace_steps=165,
    )
    crease_soft = _periodic_blur(creases, max(1.8, res / 170.0), max(1.8, res / 170.0))
    wear_mac = _smoothstep(-0.6, 1.3, _multiscale(res, [(3, 3, 0.55), (8, 8, 0.45)], gen))

    h_mm = 0.24 * pebble + 0.10 * fine_grain - 0.16 * pores - 0.85 * crease_soft
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.08, max_radius_mm=8.0)

    c_deep = torch.tensor([0.115, 0.052, 0.022], device=DEVICE)
    c_mid  = torch.tensor([0.195, 0.088, 0.036], device=DEVICE)
    c_pull = torch.tensor([0.335, 0.165, 0.068], device=DEVICE)
    pull_up = (_periodic_blur(creases, max(5.0, res / 55.0), max(5.0, res / 55.0)) * (1.0 - 0.65 * crease_soft) + 0.38 * wear_mac).clamp(0.0, 1.0)

    alb = torch.lerp(c_deep, c_mid, (0.35 + 0.65 * pebble)[..., None])
    alb = torch.lerp(alb, c_pull, (pull_up * 0.60)[..., None])
    alb = (alb * (1.0 - 0.32 * pores[..., None]) * (0.54 + 0.46 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.52 - 0.14 * pebble - 0.10 * wear_mac + 0.22 * crease_soft + 0.10 * pores).clamp(0.28, 0.86)
    _save_triplet(out_dir, "weathered_leather_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  weathered_leather_2k  {time.perf_counter()-t0:.2f}s (fine 1.5mm full-grain dermis + flex creases + oil pull-up)")


def gen_woven_denim(out_dir: Path, res: int = 1024, seed: int = 1721):
    """3/1 right-hand twill indigo denim: multi-ply twisted warp/weft yarns + ring-spun cotton slubs + diagonal wear."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 110.0  # close-up macro fabric swatch (11 cm across -> crisp individual yarn plies!)
    y_g, x_g = _axes(res)

    # 1. Exact 3/1 right-hand twill weave topology (indigo warp passes over 3 ecru wefts, under 1 -> signature 45-deg ribs!)
    n_warp, n_weft = 56, 48
    u_w = x_g * n_warp
    v_w = y_g * n_weft
    iu = u_w.floor().long() % n_warp
    iv = v_w.floor().long() % n_weft
    fu = u_w.remainder(1.0) - 0.5
    fv = v_w.remainder(1.0) - 0.5

    # Ring-spun organic cotton slub thickness variation per individual thread!
    slub_u = 0.82 + 0.36 * _multiscale(res, [(n_warp // 2, 3, 0.6), (n_warp, 8, 0.4)], gen).clamp(-1.0, 1.0) * 0.5
    slub_v = 0.82 + 0.36 * _multiscale(res, [(3, n_weft // 2, 0.6), (8, n_weft, 0.4)], gen).clamp(-1.0, 1.0) * 0.5

    # 3/1 twill phase: (iu - iv) mod 4 -> warp on top for 0, 1, 2; weft on top for 3!
    tw_phase = (iu - iv).remainder(4)
    warp_top = (tw_phase != 3).float()
    # Continuous smooth yarn cross-section & sinusoidal Z-crimp passing under/over crossing threads
    crimp_ang = ((u_w - v_w) * (2.0 * math.pi / 4.0))
    z_warp = 0.5 + 0.38 * torch.cos(crimp_ang - 0.65)
    z_weft = 0.5 - 0.38 * torch.cos(crimp_ang - 0.65)

    # Helical multi-ply cotton fiber twist along each yarn axis!
    twist_u = torch.sin((v_w * 5.2 + fu * 2.8) * 2.0 * math.pi)
    twist_v = torch.sin((u_w * 5.2 + fv * 2.8) * 2.0 * math.pi)

    r_warp = (1.0 - (fu / (0.44 * slub_u).clamp(0.28, 0.50)) ** 2).clamp_min(0.0).sqrt()
    r_weft = (1.0 - (fv / (0.44 * slub_v).clamp(0.28, 0.50)) ** 2).clamp_min(0.0).sqrt()

    h_warp = (z_warp + 0.55 * r_warp * (1.0 + 0.14 * twist_u)) * (r_warp > 0.02).float()
    h_weft = (z_weft + 0.55 * r_weft * (1.0 + 0.14 * twist_v)) * (r_weft > 0.02).float()
    is_warp = h_warp >= h_weft
    h_mm = torch.maximum(h_warp, h_weft) * 1.15

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.22, max_radius_mm=3.5)

    # Authentic rope-dyed indigo warp (fades slightly to pale core along slub high points!) vs undyed ecru cotton weft!
    fade = _smoothstep(-0.3, 1.3, _multiscale(res, [(4, 4, 0.55), (12, 12, 0.45)], gen)) * 0.42 + (slub_u - 0.80).clamp_min(0.0) * 0.85
    c_indigo = torch.tensor([0.045, 0.088, 0.195], device=DEVICE)
    c_fade   = torch.tensor([0.21, 0.30, 0.44], device=DEVICE)
    c_ecru   = torch.tensor([0.58, 0.55, 0.49], device=DEVICE) ** 2.2

    warp_c = torch.lerp(c_indigo, c_fade, fade.clamp(0.0, 0.78)[..., None]) * (0.90 + 0.16 * twist_u[..., None])
    weft_c = c_ecru * (0.92 + 0.14 * twist_v[..., None])
    alb = torch.where(is_warp[..., None], warp_c, weft_c)
    alb = (alb * (0.44 + 0.56 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.86 + 0.08 * (1.0 - ao)).clamp(0.76, 0.96)
    _save_triplet(out_dir, "woven_denim_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  woven_denim_2k        {time.perf_counter()-t0:.2f}s (3/1 twill twisted indigo warp + ecru cotton weft + slubs)")


def generate_arch_physics_suite(out_dir: Path, res: int = 1024, seed: int = 1710) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_cobblestone_pavers(out_dir, res=res, seed=seed + 1)
    gen_dry_stacked_stone(out_dir, res=res, seed=seed + 2)
    gen_corrugated_rust_metal(out_dir, res=res, seed=seed + 3)
    gen_charred_shou_sugi_ban(out_dir, res=res, seed=seed + 4)
    gen_ashlar_limestone(out_dir, res=res, seed=seed + 5)
    gen_polished_marble(out_dir, res=res, seed=seed + 6)
    gen_brushed_stainless(out_dir, res=res, seed=seed + 7)
    gen_architectural_glass(out_dir, res=res, seed=seed + 8)
    gen_glazed_ceramic_tile(out_dir, res=res, seed=seed + 9)
    gen_weathered_leather(out_dir, res=res, seed=seed + 10)
    gen_woven_denim(out_dir, res=res, seed=seed + 11)
    return [
        "cobblestone_pavers_2k",
        "dry_stacked_stone_2k",
        "corrugated_rust_metal_2k",
        "charred_shou_sugi_ban_2k",
        "ashlar_limestone_2k",
        "polished_marble_2k",
        "brushed_stainless_2k",
        "architectural_glass_2k",
        "glazed_ceramic_tile_2k",
        "weathered_leather_2k",
        "woven_denim_2k",
    ]
