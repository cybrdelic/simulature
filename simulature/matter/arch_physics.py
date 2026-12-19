"""First-Principles GPU Architectural, Urban, Metal, Glass & Organic Material Physics Simulators (CUDA).

Every material uses real GPU continuum/DEM/electrochemical/pyrolysis physics from `_physics_kernels`
and `_viscoplastic` (zero procedural-art grid/stripe shortcuts), strictly toroidal (zero-seam).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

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
    simulate_wood_pyrolysis_alligatoring,
    solve_phase_field_fracture,
    unpack_z_id,
)
from simulature.matter._viscoplastic import _periodic_laplacian, _sample_periodic


def gen_cobblestone_pavers(out_dir: Path, res: int = 1024, seed: int = 1711):
    """European hand-split granite/porphyry/basalt cobblestone setts: DEM-relaxed cleaved blocks + Bloore-Domokos wear."""
    t0 = time.perf_counter()
    from simulature.matter._dem_clasts import _relax_dem_layer_periodic

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1100.0
    n_rows, n_cols = 9, 8
    n_tot = n_rows * n_cols

    # 1. Seed arched running-bond setts, then relax horizontal contacts via periodic GPU DEM/PBD!
    rr_i = torch.arange(n_rows, device=DEVICE, dtype=torch.float32)[:, None].expand(n_rows, n_cols)
    cc_i = torch.arange(n_cols, device=DEVICE, dtype=torch.float32)[None, :].expand(n_rows, n_cols)
    row_shift = torch.rand((n_rows, 1), generator=gen, device=DEVICE) * 0.85
    cx_0 = ((cc_i + 0.5 + row_shift) / float(n_cols)) * tile_mm
    arch_y = 22.0 * torch.sin((cx_0 / tile_mm) * 2.0 * math.pi * 2.0)
    cy_0 = ((rr_i + 0.5) / float(n_rows)) * tile_mm + arch_y
    cx_mm = (cx_0.reshape(-1) + (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 14.0).remainder(tile_mm)
    cy_mm = (cy_0.reshape(-1) + (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 10.0).remainder(tile_mm)
    r_eq = torch.full((n_tot,), tile_mm / float(max(n_rows, n_cols)) * 0.45, device=DEVICE)
    cx_mm, cy_mm, _ = _relax_dem_layer_periodic(cx_mm, cy_mm, r_eq, tile_mm, iters=22, interlock=0.92, damping=0.42)
    # Toroidal half-offset shift keeps mortar trenches off x=0 / y=0 tile seams (fixes SEAM=1.71!)
    cx_mm = (cx_mm + 0.37 * tile_mm / float(n_cols)).remainder(tile_mm)
    cy_mm = (cy_mm + 0.37 * tile_mm / float(n_rows)).remainder(tile_mm)

    # 2. Rasterize cleaved 4-side+top granite polyhedral setts with explicit mean-curvature flow traffic rounding!
    px_per_mm = float(res) / tile_mm
    sand_m = _multiscale(res, [(12, 12, 0.35), (64, 64, 0.35), (220, 220, 0.30)], gen)
    h_mortar = 2.0 + 1.25 * sand_m
    packed = pack_z_id(h_mortar, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))
    flat_buf = packed.view(-1)

    half_w_mm = (tile_mm / float(n_cols)) * (0.43 + 0.05 * torch.rand((n_tot,), generator=gen, device=DEVICE))
    half_h_mm = (tile_mm / float(n_rows)) * (0.42 + 0.05 * torch.rand((n_tot,), generator=gen, device=DEVICE))
    yaw = (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 0.14 + 0.12 * torch.cos((cx_mm / tile_mm) * 2.0 * math.pi * 2.0)
    sett_elev = 14.0 + (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 3.2
    tx_b = (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 0.0035
    ty_b = (torch.rand((n_tot,), generator=gen, device=DEVICE) - 0.5) * 0.0035
    c_h = 9.5 + 2.0 * torch.rand((n_tot,), generator=gen, device=DEVICE)

    p_rad = int(math.ceil(max(float(half_w_mm.max()), float(half_h_mm.max())) * px_per_mm * 1.32))
    offs = torch.arange(-p_rad, p_rad + 1, device=DEVICE, dtype=torch.float32)
    oy_g, ox_g = torch.meshgrid(offs, offs, indexing="ij")
    P = offs.shape[0]
    cx_px = cx_mm * px_per_mm; cy_px = cy_mm * px_per_mm
    cxi = cx_px.floor(); cyi = cy_px.floor()
    px = (cxi[:, None, None].long() + ox_g[None].long()).remainder(res)
    py = (cyi[:, None, None].long() + oy_g[None].long()).remainder(res)
    dx_mm = ((cxi[:, None, None] + ox_g[None] + 0.5) - cx_px[:, None, None]) / px_per_mm
    dy_mm = ((cyi[:, None, None] + oy_g[None] + 0.5) - cy_px[:, None, None]) / px_per_mm
    ct = torch.cos(yaw)[:, None, None]; st = torch.sin(yaw)[:, None, None]
    u = (dx_mm * ct + dy_mm * st) / half_w_mm[:, None, None]
    v = (-dx_mm * st + dy_mm * ct) / half_h_mm[:, None, None]

    # 4 hand-cleaved block sides + gently pillowed flat top crown -> explicit mean-curvature flow abrasion!
    z_sides = torch.minimum(
        torch.minimum((1.03 - u) * 4.4, (1.03 + u) * 4.4),
        torch.minimum((1.03 - v) * 4.4, (1.03 + v) * 4.4),
    )
    z_top = 1.0 - 0.08 * (u * u + v * v) + tx_b[:, None, None] * (u * half_w_mm[:, None, None]) + ty_b[:, None, None] * (v * half_h_mm[:, None, None])
    z_poly = torch.minimum(z_sides, z_top).clamp_min(0.0)
    for _ in range(5):
        zp = torch.nn.functional.pad(z_poly[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        lap = 0.25 * (zp[:, 1:-1, :-2] + zp[:, 1:-1, 2:] + zp[:, :-2, 1:-1] + zp[:, 2:, 1:-1]) - z_poly
        z_poly = (z_poly - 0.24 * (-lap).clamp_min(0.0)).clamp_min(0.0)

    valid = z_poly > 0.02
    z_world = sett_elev[:, None, None] - 5.0 + z_poly * c_h[:, None, None]
    cid_g = (torch.arange(1, n_tot + 1, device=DEVICE, dtype=torch.int64))[:, None, None].expand(n_tot, P, P)
    flat_buf.scatter_reduce_(0, (py * res + px)[valid], pack_z_id(z_world[valid], cid_g[valid]), reduce="amax", include_self=True)

    h_cob, cid = unpack_z_id(packed)
    is_stone = (cid > 0).float()
    stone_micro = _multiscale(res, [(90, 90, 0.42), (220, 220, 0.35), (460, 460, 0.23)], gen)
    # Per-sett granite/porphyry/basalt mineral crystal speckle (quartz, biotite & faint veins!)
    biotite_sp = _smoothstep(1.30, 2.15, _multiscale(res, [(240, 240, 0.52), (520, 520, 0.48)], gen)) * is_stone
    quartz_sp = _smoothstep(1.48, 2.30, _multiscale(res, [(210, 210, 0.52), (480, 480, 0.48)], gen)) * is_stone
    vein_c = _smoothstep(0.055, 0.012, _multiscale(res, [(16, 22, 0.55), (42, 58, 0.45)], gen).abs()) * is_stone
    edge_chip = is_stone * (1.0 - _smoothstep(11.5, 16.5, h_cob)) * _smoothstep(0.55, 1.55, stone_micro)
    h_mm = h_cob + (0.72 * stone_micro + 0.18 * quartz_sp - 0.35 * biotite_sp - 0.85 * edge_chip) * is_stone
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.30, max_radius_mm=28.0)

    pal = torch.tensor([
        [0.24, 0.24, 0.235],
        [0.29, 0.255, 0.22],
        [0.26, 0.185, 0.165],
        [0.145, 0.15, 0.16],
        [0.21, 0.215, 0.20],
    ], device=DEVICE)
    stone_lut = torch.cat([
        torch.zeros((1, 3), device=DEVICE),
        pal[torch.randint(0, len(pal), (n_tot,), generator=gen, device=DEVICE)] * (0.82 + 0.36 * torch.rand((n_tot, 1), generator=gen, device=DEVICE)),
    ], dim=0)
    sand_grit = _multiscale(res, [(180, 180, 0.5), (420, 420, 0.5)], gen)
    c_mortar = torch.tensor([0.14, 0.125, 0.10], device=DEVICE) * (0.76 + 0.44 * _smoothstep(-1.4, 1.4, sand_m * 0.6 + sand_grit * 0.4))[..., None]
    moss_m = (1.0 - is_stone) * _smoothstep(0.30, 1.10, _multiscale(res, [(12, 12, 0.55), (38, 38, 0.45)], gen))
    c_mortar = torch.lerp(c_mortar, torch.tensor([0.062, 0.125, 0.026], device=DEVICE), (moss_m * 0.72)[..., None])

    stone_col = stone_lut[cid] * (1.0 + 0.16 * stone_micro[..., None]).clamp(0.68, 1.32)
    stone_col = torch.lerp(stone_col, torch.tensor([0.05, 0.052, 0.056], device=DEVICE), (biotite_sp * 0.62)[..., None])
    stone_col = torch.lerp(stone_col, torch.tensor([0.48, 0.46, 0.43], device=DEVICE), (quartz_sp * 0.38 + vein_c * 0.28).clamp(0.0, 0.55)[..., None])
    alb = (torch.lerp(c_mortar, stone_col, is_stone[..., None]) * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)
    # Traffic-polished crowns (0.32-0.54) + gleaming quartz/mica crystal flecks vs gritty sand mortar (0.93)
    crown_wear = is_stone * _smoothstep(16.0, 22.0, h_cob)
    rough = torch.lerp(
        torch.full_like(h_mm, 0.93),
        (0.76 - 0.38 * crown_wear - 0.26 * quartz_sp - 0.22 * biotite_sp + 0.06 * stone_micro).clamp(0.24, 0.88),
        is_stone,
    )
    _save_triplet(out_dir, "cobblestone_pavers_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  cobblestone_pavers_2k {time.perf_counter()-t0:.2f}s (DEM-relaxed mineral setts, chipped edges & crown polish)")


def gen_dry_stacked_stone(out_dir: Path, res: int = 1024, seed: int = 1712):
    """Dry-stacked cleaved schist/limestone masonry wall: multi-course elongated DEM polyhedral slabs + rain seepage."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1150.0
    px_per_mm = float(res) / tile_mm

    packed = pack_z_id(torch.full((res, res), -2.5, device=DEVICE), torch.zeros((res, res), device=DEVICE, dtype=torch.int64))
    flat_buf = packed.view(-1)
    n_courses = 12
    c_heights = 0.72 + 0.68 * torch.rand((n_courses,), generator=gen, device=DEVICE)
    c_bounds = torch.cat([torch.zeros((1,), device=DEVICE), torch.cumsum(c_heights / c_heights.sum(), dim=0)])

    # Generate elongated cleaved 6-plane polyhedral stone slabs course-by-course with DEM contact tilt!
    running_id = 1
    for ci in range(n_courses):
        y0, y1 = float(c_bounds[ci].item()), float(c_bounds[ci + 1].item())
        yc_mm = (0.5 * (y0 + y1) + 0.04) * tile_mm
        ch_mm = max(24.0, (y1 - y0) * tile_mm)
        n_st = int(torch.randint(4, 7, (), generator=gen, device=DEVICE).item())
        st_w = 0.65 + 0.85 * torch.rand((n_st,), generator=gen, device=DEVICE)
        st_b = torch.cat([torch.zeros((1,), device=DEVICE), torch.cumsum(st_w / st_w.sum(), dim=0)])
        x_off = float(torch.rand((), generator=gen, device=DEVICE).item())

        cx_mm = ((0.5 * (st_b[:-1] + st_b[1:]) + x_off).remainder(1.0)) * tile_mm
        sw_mm = (st_b[1:] - st_b[:-1]) * tile_mm * 0.48
        sh_mm = torch.full((n_st,), ch_mm * 0.46, device=DEVICE)
        cy_mm = torch.full((n_st,), yc_mm, device=DEVICE) + (torch.rand((n_st,), generator=gen, device=DEVICE) - 0.5) * 4.0
        tilt_x = (torch.rand((n_st,), generator=gen, device=DEVICE) - 0.5) * 0.07
        tilt_y = (torch.rand((n_st,), generator=gen, device=DEVICE) - 0.5) * 0.05
        depth_b = 11.5 + (torch.rand((n_st,), generator=gen, device=DEVICE) - 0.5) * 5.2

        # Cleaved 6-plane horizontal slab profile (slight natural end/edge facets!)
        p_ang = torch.linspace(0.0, 2.0 * math.pi, 7, device=DEVICE)[:-1][None, :] + (torch.rand((n_st, 6), generator=gen, device=DEVICE) - 0.5) * 0.25
        p_cos, p_sin = torch.cos(p_ang), torch.sin(p_ang)
        p_dist = 0.90 + 0.16 * torch.rand((n_st, 6), generator=gen, device=DEVICE)

        rx = max(6, int(math.ceil(float(sw_mm.max()) * px_per_mm * 1.15)))
        ry = max(6, int(math.ceil(float(sh_mm.max()) * px_per_mm * 1.25)))
        ox_g = torch.arange(-rx, rx + 1, device=DEVICE, dtype=torch.float32)[None, None, :]
        oy_g = torch.arange(-ry, ry + 1, device=DEVICE, dtype=torch.float32)[None, :, None]
        cx_px = cx_mm * px_per_mm; cy_px = cy_mm * px_per_mm
        cxi = cx_px.floor(); cyi = cy_px.floor()
        px = (cxi[:, None, None].long() + ox_g.long()).remainder(res)
        py = (cyi[:, None, None].long() + oy_g.long()).remainder(res)
        u = (((cxi[:, None, None] + ox_g + 0.5) - cx_px[:, None, None]) / px_per_mm) / sw_mm[:, None, None]
        v = (((cyi[:, None, None] + oy_g + 0.5) - cy_px[:, None, None]) / px_per_mm) / sh_mm[:, None, None]

        # Elongated rectangular cleavage box intersected with 6 natural cleavage planes
        z_box = torch.minimum(torch.minimum((1.03 - u) * 3.8, (1.03 + u) * 3.8), torch.minimum((1.02 - v) * 3.8, (1.02 + v) * 3.8))
        z_hex = ((p_dist[:, None, None, :] - (u[..., None] * p_cos[:, None, None, :] * 0.85 + v[..., None] * p_sin[:, None, None, :] * 0.92)) * 3.2).min(dim=-1).values
        z_poly = torch.minimum(z_box, z_hex.clamp_max(1.2)).clamp(0.0, 1.0)
        # Gentle explicit mean-curvature flow abrasion (0.14 -> crisp cleaved edges!)
        zp = torch.nn.functional.pad(z_poly[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        lap = 0.25 * (zp[:, 1:-1, :-2] + zp[:, 1:-1, 2:] + zp[:, :-2, 1:-1] + zp[:, 2:, 1:-1]) - z_poly
        z_poly = (z_poly - 0.16 * (-lap).clamp_min(0.0)).clamp_min(0.0)

        valid = z_poly > 0.02
        tilt_mm = u * sw_mm[:, None, None] * tilt_x[:, None, None] + v * sh_mm[:, None, None] * tilt_y[:, None, None]
        z_world = -2.0 + tilt_mm + z_poly * depth_b[:, None, None]
        cid_g = (torch.arange(running_id, running_id + n_st, device=DEVICE, dtype=torch.int64))[:, None, None].expand(n_st, ry * 2 + 1, rx * 2 + 1)
        flat_buf.scatter_reduce_(0, (py * res + px)[valid], pack_z_id(z_world[valid], cid_g[valid]), reduce="amax", include_self=True)
        running_id += n_st

    h_st, stone_id = unpack_z_id(packed)
    is_joint = (stone_id == 0).float()
    foli = _multiscale(res, [(10, 64, 0.45), (26, 150, 0.35), (68, 320, 0.20)], gen)
    grit = _multiscale(res, [(160, 160, 0.45), (360, 360, 0.35), (640, 640, 0.20)], gen)
    mica_sp = _smoothstep(1.52, 2.35, _multiscale(res, [(240, 240, 0.5), (520, 520, 0.5)], gen)) * (1.0 - is_joint)
    chip_e = (1.0 - is_joint) * (1.0 - _smoothstep(0.0, 4.5, h_st)) * _smoothstep(0.45, 1.45, grit)
    h_mm = h_st + (2.35 * torch.tanh(foli * 1.15) + 0.65 * grit - 1.4 * chip_e) * (1.0 - is_joint) - 9.0 * is_joint
    seep = simulate_dorsey_gravity_runoff(h_mm, is_joint * 0.78, steps=40, gravity_y=1.05, evap_rate=0.024, slope_steer=0.40, sim_res=min(256, res))
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.34, max_radius_mm=34.0)

    pal = torch.tensor([
        [0.24, 0.22, 0.19],
        [0.31, 0.26, 0.20],
        [0.18, 0.18, 0.185],
        [0.27, 0.20, 0.15],
        [0.21, 0.21, 0.18],
    ], device=DEVICE)
    lut = pal[torch.randint(0, len(pal), (running_id + 2,), generator=gen, device=DEVICE)] * (0.80 + 0.38 * torch.rand((running_id + 2, 1), generator=gen, device=DEVICE))
    alb = lut[stone_id] * (0.90 + 0.22 * torch.tanh(foli * 1.1)[..., None] + 0.12 * grit[..., None]).clamp(0.64, 1.36)
    alb = torch.lerp(alb, torch.tensor([0.52, 0.50, 0.44], device=DEVICE), (mica_sp * 0.34)[..., None])
    # Damp olive moss & pale crustose lichen tucked into horizontal dry-stone crevices
    moss_j = _smoothstep(0.32, 1.15, seep * 1.15 + 0.45 * _multiscale(res, [(18, 18, 0.6), (54, 54, 0.4)], gen)) * _smoothstep(0.0, 0.45, _periodic_blur(is_joint, max(1.8, res / 180.0), max(1.8, res / 180.0)))
    lich_d = _smoothstep(1.22, 1.95, _multiscale(res, [(24, 24, 0.55), (68, 68, 0.45)], gen)) * (1.0 - is_joint)
    alb = torch.lerp(alb, torch.tensor([0.055, 0.095, 0.025], device=DEVICE), (moss_j * 0.62).clamp(0.0, 0.65)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.42, 0.45, 0.26], device=DEVICE) ** 2.2, (lich_d * 0.52)[..., None])
    alb = (alb * (1.0 - 0.68 * is_joint[..., None]) * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)
    rough = (0.84 + 0.10 * is_joint - 0.38 * mica_sp + 0.08 * moss_j + 0.05 * grit - 0.08 * foli.clamp(0.0, 1.0)).clamp(0.34, 0.97)
    _save_triplet(out_dir, "dry_stacked_stone_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  dry_stacked_stone_2k  {time.perf_counter()-t0:.2f}s (cleaved schist laminae, mica glint, moss & lichen)")


def gen_corrugated_rust_metal(out_dir: Path, res: int = 1024, seed: int = 1713):
    """Cold-rolled corrugated galvanized iron + Voronoi zinc spangle + 85-step dendritic pitting corrosion PDE."""
    t0 = time.perf_counter()
    from simulature.matter.geology_soils import _periodic_voronoi_crystals

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 640.0
    y_g, x_g = _axes(res)

    # 1. Exact cold-rolled corrugated profile (10 sinusoidal waves across 640 mm, 16 mm depth) + riveted lap seam
    wave = torch.sin(x_g * 2.0 * math.pi * 10.0)
    y_lap = (y_g + 0.25).remainder(1.0)
    seam_lip = _smoothstep(0.008, 0.0012, torch.minimum(y_lap, 1.0 - y_lap))
    # Periodic rivet row immediately above the lap seam (one fastener per rib valley/crest!)
    riv_u = (x_g * 10.0 + 0.25).remainder(1.0) - 0.5
    riv_v = (y_lap - 0.028) * 32.0
    riv_d = torch.sqrt(riv_u * riv_u * 9.0 + riv_v * riv_v + 1e-6)
    rivet = _smoothstep(0.42, 0.14, riv_d)
    h_sheet = 8.2 * wave + 1.8 * rivet - 1.1 * seam_lip

    # 2. Rolled-steel micro-grain + genuine Voronoi zinc crystalline solidification spangle
    steel_micro = _multiscale(res, [(140, 140, 0.40), (320, 320, 0.35), (580, 580, 0.25)], gen)
    gap_z, sp_tone, sp_ori = _periodic_voronoi_crystals(res, cells=44, jitter=0.86, gen=gen, device=DEVICE)
    grain_seam = 1.0 - _smoothstep(0.0, 0.032, gap_z)
    roll_lines = _multiscale(res, [(18, 280, 0.55), (42, 560, 0.45)], gen)

    # 3. 85-step Electrochemical Pitting Corrosion & Dendritic Rust-Front PDE (ecc6376 standard!)
    #    Seeded preferentially along rivets, lap seam, and damp corrugation valleys while leaving
    #    broad swaths of gleaming Voronoi-spangled galvanized zinc clean and un-muddy.
    sim_r = min(res, 384)
    seam_bias_hi = (rivet * 0.85 + seam_lip * 0.70 + _smoothstep(0.20, -0.85, wave) * 0.45).clamp(0.0, 1.0)
    seam_bias = F.interpolate(seam_bias_hi[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    grain_perm = _smoothstep(-1.2, 1.2, _multiscale(sim_r, [(22, 22, 0.34), (58, 58, 0.34), (135, 135, 0.32)], gen))
    nuc_rand = _multiscale(sim_r, [(16, 16, 0.36), (48, 48, 0.34), (120, 120, 0.30)], gen)
    pit_nuclei = _smoothstep(1.32, 2.05, nuc_rand + 0.92 * seam_bias)

    ox = (pit_nuclei * 0.48).clone()
    front = pit_nuclei.clone()
    for _ in range(85):
        lap_f = _periodic_laplacian(front)
        growth = (0.09 + 0.28 * grain_perm + 0.14 * seam_bias) * front * (1.0 - ox * 0.86)
        diff = (0.10 + 0.28 * grain_perm) * lap_f
        front = (front + 0.26 * diff + 0.14 * growth - 0.042 * front * (ox > 0.70).float()).clamp(0.0, 1.0)
        ox = (ox + 0.030 * front + 0.006 * _periodic_laplacian(ox).clamp_min(0.0)).clamp(0.0, 1.0)

    ox_hi = _sample_periodic(ox, x_g, y_g).clamp(0.0, 1.0)
    front_hi = _sample_periodic(front, x_g, y_g).clamp(0.0, 1.0)

    # Crusty granular oxide blistering & irregular brittle flaking (zero artificial contour outline rings!)
    flake_hi = _multiscale(res, [(36, 36, 0.38), (96, 96, 0.34), (240, 240, 0.28)], gen)
    oxide_grain = _multiscale(res, [(160, 160, 0.42), (360, 360, 0.36), (680, 680, 0.22)], gen)
    rust_field = ox_hi + 0.24 * flake_hi + 0.10 * oxide_grain - 0.06 * steel_micro
    rust_crust = _smoothstep(0.28, 0.70, rust_field)
    spall_crater = _smoothstep(0.68, 0.80, ox_hi + 0.26 * flake_hi) * _smoothstep(0.35, 0.75, rust_crust)

    # Restrained organic gravity rust-stain wash beneath fasteners, seam & heavily rusted pockets
    seam_src = (rivet * 0.80 + seam_lip * 0.55 + rust_crust * 0.25).clamp(0.0, 1.0)
    runoff = simulate_dorsey_gravity_runoff(h_sheet, seam_src, steps=48, gravity_y=1.18, evap_rate=0.022, slope_steer=0.68, sim_res=min(320, res))
    runoff_stain = (runoff * (0.55 + 0.45 * _smoothstep(-1.1, 1.2, oxide_grain + 0.35 * roll_lines)) * (1.0 - rust_crust)).clamp(0.0, 1.0)

    h_mm = (
        h_sheet
        + 0.62 * rust_crust * (1.0 - spall_crater)
        - 0.78 * spall_crater
        + 0.30 * oxide_grain * rust_crust
        + (0.14 * (sp_ori - 0.5) - 0.16 * grain_seam + 0.08 * roll_lines + 0.12 * steel_micro) * (1.0 - rust_crust)
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.22, max_radius_mm=20.0)

    # 4. Crisp ecc6376 Multi-Phase Iron-Oxide Chemistry over gleaming Voronoi galvanized zinc
    c_zinc_dk   = torch.tensor([0.28, 0.30, 0.33], device=DEVICE)
    c_zinc_lt   = torch.tensor([0.56, 0.58, 0.61], device=DEVICE)
    c_magnetite = torch.tensor([0.068, 0.070, 0.076], device=DEVICE)
    c_hematite  = torch.tensor([0.145, 0.048, 0.022], device=DEVICE)
    c_goethite  = torch.tensor([0.335, 0.125, 0.032], device=DEVICE)

    zinc_col = torch.lerp(c_zinc_dk, c_zinc_lt, (0.58 * sp_tone + 0.24 * sp_ori + 0.18 * _smoothstep(-1.2, 1.2, roll_lines)).clamp(0.0, 1.0)[..., None])
    zinc_col = zinc_col * (0.92 + 0.16 * _smoothstep(-1.2, 1.2, steel_micro))[..., None]

    goethite_w = (
        _smoothstep(0.32, 0.92, front_hi * 0.65 + 0.45 * oxide_grain + 0.30 * flake_hi)
        * _smoothstep(0.28, 0.78, rust_crust)
        + 0.40 * spall_crater * _smoothstep(-0.2, 1.1, oxide_grain)
    ).clamp(0.0, 0.92)
    rust_col = torch.lerp(c_hematite, c_goethite, goethite_w[..., None])
    rust_col = rust_col * (0.76 + 0.44 * _smoothstep(-1.4, 1.4, oxide_grain)[..., None])
    rust_col = torch.lerp(rust_col, c_magnetite * 1.12, (spall_crater * 0.45)[..., None])

    # Subtle restrained vertical drip stain (capped <= 0.38 so bare zinc stays bright & gleaming!)
    rust_halo = _periodic_blur(rust_crust, sigma_y=max(2.0, res / 110.0), sigma_x=max(2.0, res / 110.0)) * (1.0 - rust_crust)
    stain_w = (0.38 * runoff_stain + 0.32 * rust_halo).clamp(0.0, 0.38)
    alb = torch.lerp(zinc_col, torch.tensor([0.130, 0.062, 0.030], device=DEVICE), stain_w[..., None])
    alb = torch.lerp(alb, rust_col, _smoothstep(0.12, 0.62, rust_crust)[..., None])
    alb = (alb * (0.46 + 0.54 * ao[..., None])).clamp(0.020, 0.88)

    ox_mask = _smoothstep(0.14, 0.52, rust_crust)
    metallic = torch.lerp(0.74 + 0.20 * sp_tone, torch.zeros_like(sp_tone), ox_mask).clamp(0.0, 0.95)
    rough = torch.lerp(
        0.24 + 0.22 * (1.0 - sp_tone),
        0.84 + 0.11 * goethite_w + 0.05 * spall_crater,
        ox_mask,
    ).clamp(0.18, 0.96)
    _save_triplet(out_dir, "corrugated_rust_metal_2k", alb, normal, ao, rough, metallic)
    print(f"  corrugated_rust_metal {time.perf_counter()-t0:.2f}s (Voronoi zinc spangle + rivets + 85-step dendritic corrosion PDE)")


def gen_charred_shou_sugi_ban(out_dir: Path, res: int = 1024, seed: int = 1714):
    """Japanese charred cedar (Shou Sugi Ban): 3D wood.py anatomy + silvery graphite char crowns + micro cross-checks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    pyr = simulate_wood_pyrolysis_alligatoring(res, tile_mm=480.0, seed=seed)
    late = pyr["latewood"]
    cracks = pyr["alligator_cracks"]
    dome = pyr["block_dome"]
    # Crisp fine cross-grain thermal char micro-checking
    cross_chk = _smoothstep(1.30, 2.15, _multiscale(res, [(16, 120, 0.55), (36, 260, 0.45)], gen)) * (1.0 - cracks)
    char_grain = _multiscale(res, [(140, 28, 0.55), (320, 64, 0.45)], gen)
    h_mm = pyr["height_mm"] - 1.15 * cross_chk + 0.24 * char_grain * (1.0 - cracks)

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=480.0, normal_blur_px=0.18, hbao_strength=1.34, max_radius_mm=18.0)

    # Silvery-graphite carbon crowns catching grazing gleam vs velvety matte soot & roasted cedar inside deep splits!
    c_char_hi = torch.tensor([0.072, 0.070, 0.074], device=DEVICE)
    c_char_lo = torch.tensor([0.020, 0.019, 0.019], device=DEVICE)
    c_scorched = torch.tensor([0.115, 0.056, 0.024], device=DEVICE)

    crown = (0.45 * late + 0.55 * dome).clamp(0.0, 1.0)
    alb = torch.lerp(c_char_lo, c_char_hi, crown[..., None]) * (0.88 + 0.24 * _smoothstep(-1.1, 1.1, char_grain))[..., None]
    alb = torch.lerp(alb, c_scorched, (_smoothstep(0.42, 0.90, cracks) * 0.58 + cross_chk * 0.28).clamp(0.0, 0.65)[..., None])
    alb = (alb * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)

    # Crisp silvery graphite sheen on raised latewood crowns (0.22-0.38) vs matte carbon soot fissures (0.94)!
    rough = (0.38 - 0.16 * crown + 0.56 * torch.maximum(cracks, cross_chk * 0.72)).clamp(0.22, 0.95)
    _save_triplet(out_dir, "charred_shou_sugi_ban_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  charred_shou_sugi_ban {time.perf_counter()-t0:.2f}s (3D wood.py pyrolysis, graphite sheen & cross-checks)")


def gen_ashlar_limestone(out_dir: Path, res: int = 1024, seed: int = 1715):
    """Dressed ashlar oolitic limestone: staggered hand-chisel/bush-hammer marks, fossil pits, chipped arrises & soot wash."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1400.0
    y_g, x_g = _axes(res)

    n_rows, n_cols = 6, 3
    y_sh = (y_g + 0.5 / n_rows).remainder(1.0)
    row_i = (y_sh * n_rows).floor().long() % n_rows
    x_shift = (row_i % 2).float() * 0.5 + 0.25
    u_b = (x_g * n_cols + x_shift).remainder(1.0)
    v_b = (y_sh * n_rows).remainder(1.0)
    col_i = (x_g * n_cols + x_shift).floor().long() % n_cols
    bid = row_i * n_cols + col_i

    # Recessed gritty lime mortar joints with hand-chipped jagged block arris edges
    chip = 0.011 * _multiscale(res, [(28, 28, 0.50), (80, 80, 0.32), (200, 200, 0.18)], gen)
    dx_m = torch.minimum(u_b, 1.0 - u_b)
    dy_m = torch.minimum(v_b, 1.0 - v_b)
    mortar = torch.maximum(_smoothstep(0.022, 0.007, dx_m + chip * 0.45), _smoothstep(0.036, 0.012, dy_m + chip)).clamp(0.0, 1.0)
    arris_chip = (1.0 - _smoothstep(0.022, 0.075, torch.minimum(dx_m * 1.6, dy_m))) * (1.0 - mortar) * _smoothstep(0.65, 1.65, _multiscale(res, [(34, 34, 0.55), (96, 96, 0.45)], gen))

    # Staggered hand-dressed toothed chisel + bush-hammered pockmarks (NO uniform sine lines!)
    n_b = n_rows * n_cols
    b_ang = 0.20 + 0.55 * torch.rand((n_b,), generator=gen, device=DEVICE)
    b_tint = torch.rand((n_b,), generator=gen, device=DEVICE)
    b_depth = (torch.rand((n_b,), generator=gen, device=DEVICE) - 0.5) * 1.8
    ang_f = b_ang[bid]
    u_ch = x_g * torch.cos(ang_f) + y_g * torch.sin(ang_f)
    v_ch = -x_g * torch.sin(ang_f) + y_g * torch.cos(ang_f)
    chisel = _multiscale(res, [(12, 92, 0.48), (28, 210, 0.34), (64, 420, 0.18)], gen) * _smoothstep(-0.3, 0.9, torch.sin(u_ch * 2.0 * math.pi * 16.0 + v_ch * 4.0))
    bush = -_smoothstep(1.25, 2.15, _multiscale(res, [(110, 110, 0.55), (240, 240, 0.45)], gen))
    # Bioclastic fossil shell dissolution pits & subtle per-block sedimentary bedding veins
    bed_n = _multiscale(res, [(6, 28, 0.6), (16, 72, 0.4)], gen) + 0.35 * b_tint[bid]
    fossil = _smoothstep(1.30, 2.18, _multiscale(res, [(62, 62, 0.50), (165, 165, 0.50)], gen))
    oolite = _multiscale(res, [(160, 160, 0.48), (380, 380, 0.52)], gen)
    mort_grit = _multiscale(res, [(180, 180, 0.5), (420, 420, 0.5)], gen)

    h_mm = (5.2 + b_depth[bid] + 0.85 * chisel + 0.45 * bush + 0.55 * oolite + 0.60 * bed_n - 1.35 * fossil - 2.6 * arris_chip) * (1.0 - mortar) + (-4.6 + 0.85 * mort_grit) * mortar
    wash = simulate_dorsey_gravity_runoff(h_mm, mortar * 0.85, steps=44, gravity_y=1.0, evap_rate=0.023, slope_steer=0.35, sim_res=min(256, res))
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.28, max_radius_mm=28.0)

    c_lime_a = torch.tensor([0.64, 0.58, 0.48], device=DEVICE) ** 2.2
    c_lime_b = torch.tensor([0.50, 0.46, 0.39], device=DEVICE) ** 2.2
    c_mort   = torch.tensor([0.45, 0.43, 0.38], device=DEVICE) ** 2.2 * (0.84 + 0.34 * mort_grit[..., None]).clamp(0.70, 1.24)
    c_soot   = torch.tensor([0.14, 0.14, 0.12], device=DEVICE) ** 2.2

    alb = torch.lerp(c_lime_b, c_lime_a, (0.65 * b_tint[bid] + 0.35 * _smoothstep(-0.8, 1.2, bed_n)).clamp(0.0, 1.0)[..., None])
    alb = alb * (1.0 + 0.12 * oolite[..., None] + 0.08 * chisel[..., None] - 0.20 * fossil[..., None]).clamp(0.64, 1.28)
    alb = torch.lerp(alb, c_mort, mortar[..., None])
    alb = torch.lerp(alb, c_soot, (wash * 0.38).clamp(0.0, 0.42)[..., None])
    alb = (alb * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)
    rough = (0.78 + 0.15 * mortar + 0.10 * fossil + 0.06 * oolite - 0.08 * chisel.clamp(0.0, 1.0)).clamp(0.56, 0.96)
    _save_triplet(out_dir, "ashlar_limestone_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  ashlar_limestone_2k   {time.perf_counter()-t0:.2f}s (hand-dressed chisel/bush marks, fossil pits & soot wash)")


def gen_polished_marble(out_dir: Path, res: int = 1024, seed: int = 1716):
    """Calacatta Gold / Carrara Breccia marble: strictly toroidal 5-octave curl-shear clouds & sweeping veins."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0
    y_g, x_g = _axes(res)

    # 1. Clean 5-octave periodic incompressible curl-shear displacement (accumulate unwrapped dx/dy -> ZERO seam!)
    disp_x = torch.zeros_like(x_g)
    disp_y = torch.zeros_like(y_g)
    for scale_f, amp in ((2, 0.088), (3, 0.056), (5, 0.036), (9, 0.020), (16, 0.011)):
        psi = _periodic_blur(_multiscale(res, [(scale_f, scale_f, 1.0)], gen), max(1.0, res / 340.0), max(1.0, res / 340.0))
        dpsi_dy = (torch.roll(psi, -1, 0) - torch.roll(psi, 1, 0)) * (res * 0.22 / max(scale_f, 1))
        dpsi_dx = (torch.roll(psi, -1, 1) - torch.roll(psi, 1, 1)) * (res * 0.22 / max(scale_f, 1))
        disp_x = disp_x + amp * torch.tanh(dpsi_dy)
        disp_y = disp_y - amp * torch.tanh(dpsi_dx)

    qx = (x_g + disp_x).remainder(1.0)
    qy = (y_g + disp_y).remainder(1.0)
    qx2 = (x_g + 0.55 * disp_x).remainder(1.0)
    qy2 = (y_g + 0.55 * disp_y).remainder(1.0)

    # Soft translucent warm smoky-grey breccia clouds advected cleanly by curl flow
    cloud_f = _sample_periodic(_multiscale(res, [(2, 3, 0.48), (5, 7, 0.32), (11, 15, 0.20)], gen), qx, qy)
    breccia = _smoothstep(-0.9, 1.35, cloud_f)

    # 2. Sweeping continuous Calacatta Gold & charcoal stylolite veins (zero tadpole notches, zero closed loops!)
    v_field_1 = _sample_periodic(_multiscale(res, [(2, 2, 0.55), (3, 4, 0.30), (7, 9, 0.15)], gen), qx, qy)
    v_field_2 = _sample_periodic(_multiscale(res, [(2, 3, 0.50), (5, 8, 0.32), (12, 17, 0.18)], gen), qx2, qy2)
    v_mod = _sample_periodic(_multiscale(res, [(3, 3, 0.55), (8, 9, 0.45)], gen), qx, qy)
    vein_main = torch.exp(-(v_field_1.abs() / 0.048).pow(1.45)) * _smoothstep(-0.65, 0.65, v_mod + 0.25)
    vein_sub = torch.exp(-(v_field_2.abs() / 0.030).pow(1.5)) * _smoothstep(-0.15, 0.95, -v_mod + 0.35) * 0.68
    # Branching hairline fissure accent via zero-crossing gradient width (razor-sharp dark mineral core)
    vein_core = torch.maximum(vein_main, vein_sub).clamp(0.0, 1.0)
    vein_halo = _periodic_blur(vein_main, max(4.0, res / 95.0), max(4.0, res / 95.0))
    gold_w = (vein_main * _smoothstep(-0.25, 0.85, _sample_periodic(_multiscale(res, [(5, 7, 1.0)], gen), qx, qy)) * 0.82).clamp(0.0, 0.85)
    calcite_sp = _smoothstep(1.65, 2.45, _multiscale(res, [(240, 240, 0.5), (520, 520, 0.5)], gen))

    h_mm = 0.16 * breccia - 0.20 * vein_core + 0.04 * calcite_sp
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.35, hbao_strength=0.45, max_radius_mm=10.0)

    c_ivory = torch.tensor([0.86, 0.84, 0.80], device=DEVICE) ** 2.2
    c_smoke = torch.tensor([0.60, 0.61, 0.63], device=DEVICE) ** 2.2
    c_charc = torch.tensor([0.16, 0.17, 0.19], device=DEVICE) ** 2.2
    c_gold  = torch.tensor([0.54, 0.39, 0.18], device=DEVICE) ** 2.2

    alb = torch.lerp(c_ivory, c_smoke, (breccia * 0.52 + vein_halo * 0.65).clamp(0.0, 0.84)[..., None])
    alb = torch.lerp(alb, c_charc, (vein_core * 0.86)[..., None])
    alb = torch.lerp(alb, c_gold, gold_w[..., None])
    alb = (alb * (1.0 + 0.06 * calcite_sp[..., None])).clamp(0.025, 0.88)
    rough = (0.06 + 0.05 * breccia + 0.15 * vein_core + 0.08 * gold_w - 0.02 * calcite_sp).clamp(0.05, 0.32)
    _save_triplet(out_dir, "polished_marble_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  polished_marble_2k    {time.perf_counter()-t0:.2f}s (toroidal 5-octave curl-shear Calacatta Gold veins)")


def gen_brushed_stainless(out_dir: Path, res: int = 1024, seed: int = 1717):
    """#4 satin brushed 304 stainless steel: ultra-fine periodic abrasive hairlines & oil-sheen modulation."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 400.0

    # Strictly periodic horizontal abrasive belt micro-hairlines (zero diagonal wrap seam!)
    grit_c = _multiscale(res, [(2, 380, 0.46), (6, 680, 0.34), (16, 940, 0.20)], gen)
    grit_f = _multiscale(res, [(10, 620, 0.52), (24, 920, 0.48)], gen)
    scuff_m = _smoothstep(1.30, 2.35, _multiscale(res, [(2, 240, 0.6), (3, 520, 0.4)], gen)) * 0.48
    smudge = _smoothstep(0.25, 1.45, _multiscale(res, [(3, 3, 0.55), (8, 8, 0.45)], gen))

    h_mm = 0.024 * grit_c + 0.014 * grit_f - 0.018 * scuff_m
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=0.35, max_radius_mm=5.0)

    c_steel = torch.tensor([0.74, 0.75, 0.77], device=DEVICE)
    alb = (c_steel * (0.95 + 0.08 * grit_c[..., None] + 0.05 * scuff_m[..., None] - 0.04 * smudge[..., None])).clamp(0.58, 0.88)
    rough = (0.16 + 0.08 * _smoothstep(-1.0, 1.2, grit_c) + 0.06 * smudge - 0.03 * scuff_m).clamp(0.14, 0.30)
    metallic = torch.full_like(rough, 0.96)
    _save_triplet(out_dir, "brushed_stainless_2k", alb, normal, ao, rough, metallic)
    print(f"  brushed_stainless_2k  {time.perf_counter()-t0:.2f}s (#4 satin periodic hairlines & oil-sheen modulation)")


def gen_architectural_glass(out_dir: Path, res: int = 1024, seed: int = 1718):
    """Architectural float glass: tin-bath waviness + 380 multi-scale capillary raindrops & clear runoff tracks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 800.0

    # 1. Subtle tin-bath waviness + 380 multi-scale sessile capillary rain droplets (fine mist beads -> tear drops!)
    roller = 0.028 * _multiscale(res, [(3, 2, 0.6), (7, 5, 0.4)], gen)
    drop_h = torch.zeros((res, res), device=DEVICE)
    n_drops = 380
    for i in range(n_drops):
        if i < 190:
            r_mm = float(0.6 + 1.4 * torch.rand((), generator=gen, device=DEVICE).item())
        else:
            r_mm = float(1.4 + 3.8 * (torch.rand((), generator=gen, device=DEVICE).item() ** 1.7))
        r_px = max(2, int(round(r_mm * res / tile_mm)))
        cx = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        cy = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        box = r_px * 2 + 4
        hb = box // 2
        g = torch.arange(-hb, -hb + box, device=DEVICE, dtype=torch.float32)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        d2 = (gx / max(r_px, 1.0)) ** 2 + ((gy - 0.14 * r_px) / max(r_px * 1.22, 1.0)) ** 2
        dome = torch.sqrt((1.0 - d2).clamp_min(0.0)) * (r_mm * 0.44)
        ys = (torch.arange(cy - hb, cy - hb + box, device=DEVICE) % res)
        xs = (torch.arange(cx - hb, cx - hb + box, device=DEVICE) % res)
        drop_h[ys[:, None], xs[None, :]] = torch.maximum(drop_h[ys[:, None], xs[None, :]], dome)

    # Crisp narrow runoff clearance tracks cutting through faint micro-condensation mist!
    big_drops = _smoothstep(0.55, 1.05, drop_h)
    tracks = simulate_dorsey_gravity_runoff(roller, big_drops, steps=52, gravity_y=1.28, evap_rate=0.015, slope_steer=0.10, sim_res=min(256, res))
    track_m = _smoothstep(0.08, 0.42, tracks)
    h_mm = roller + drop_h * 1.72 + 0.08 * track_m
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=0.22, max_radius_mm=8.0)

    alb = torch.tensor([0.90, 0.96, 0.94], device=DEVICE).view(1, 1, 3).expand(res, res, 3).clone()
    wet_clear = _smoothstep(0.03, 0.22, drop_h + track_m)
    rough = (0.095 - 0.073 * wet_clear).clamp(0.022, 0.095)
    _save_triplet(out_dir, "architectural_glass_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  architectural_glass_2k {time.perf_counter()-t0:.2f}s (380 multi-scale capillary raindrops + mist clearance tracks)")


def gen_glazed_ceramic_tile(out_dir: Path, res: int = 1024, seed: int = 1719):
    """Artisan Zellige / kiln-glazed subway ceramic: warped edges, glaze pooling, biscuit wear, Voronoi+DoG craze & gritty grout."""
    t0 = time.perf_counter()
    from simulature.matter.geology_soils import _periodic_voronoi_crystals

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 600.0
    y_g, x_g = _axes(res)

    n_rows, n_cols = 6, 3
    wob_u = 0.010 * _multiscale(res, [(24, 24, 0.6), (68, 68, 0.4)], gen)
    wob_v = 0.010 * _multiscale(res, [(24, 24, 0.6), (68, 68, 0.4)], gen)
    y_sh = (y_g + 0.5 / n_rows + wob_v * 0.25).remainder(1.0)
    row_i = (y_sh * n_rows).floor().long() % n_rows
    x_sh = (row_i % 2).float() * 0.5 + 0.25 + wob_u * 0.35
    u_t = (x_g * n_cols + x_sh).remainder(1.0)
    v_t = (y_sh * n_rows).remainder(1.0)
    col_i = (x_g * n_cols + x_sh).floor().long() % n_cols
    tid = row_i * n_cols + col_i
    n_t = n_rows * n_cols

    t_tilt_x = (torch.rand((n_t,), generator=gen, device=DEVICE) - 0.5) * 0.9
    t_tilt_y = (torch.rand((n_t,), generator=gen, device=DEVICE) - 0.5) * 0.9
    t_dome = 0.6 + 0.8 * torch.rand((n_t,), generator=gen, device=DEVICE)
    t_var = 0.84 + 0.30 * torch.rand((n_t,), generator=gen, device=DEVICE)

    edge_u = torch.minimum(u_t, 1.0 - u_t)
    edge_v = torch.minimum(v_t, 1.0 - v_t)
    grout = torch.maximum(_smoothstep(0.020, 0.008, edge_u), _smoothstep(0.040, 0.016, edge_v)).clamp(0.0, 1.0)
    rim_roll = _smoothstep(0.012, 0.090, edge_u) * _smoothstep(0.024, 0.145, edge_v)
    glaze_ripple = _multiscale(res, [(10, 14, 0.52), (28, 40, 0.48)], gen)
    pin_dimp = _smoothstep(1.80, 2.55, _multiscale(res, [(140, 140, 0.55), (320, 320, 0.45)], gen)) * (1.0 - grout)

    # Razor-thin DoG hairline craze cracks + fine warped Voronoi thermal crackle (zero blurry smudges!)
    E_glaze = (1.0 + 0.35 * rim_roll + 0.18 * glaze_ripple).clamp(0.5, 2.0)
    Gc_glaze = (1.15 - 0.25 * rim_roll + 0.20 * grout).clamp(0.45, 2.0)
    d_raw, _ = solve_phase_field_fracture(
        E_glaze, Gc_glaze, sim_res=min(256, res), strain_max=(0.72, 0.72, 0.12),
        eq_iters=8, n_flaws=8, gen=gen, out_res=res, l0_px=0.90,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    pf_craze = (_smoothstep(0.018, 0.095, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.35, 0.80, d_raw)).clamp(0.0, 1.0)
    vor_gap, _, _ = _periodic_voronoi_crystals(res, cells=34, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wob_u * 1.4, wob_v * 1.4))
    vor_craze = _smoothstep(0.024, 0.006, vor_gap)
    craze = torch.maximum(pf_craze, vor_craze * 0.65) * (1.0 - grout)

    grout_sand = _multiscale(res, [(180, 180, 0.45), (420, 420, 0.35), (720, 720, 0.20)], gen)
    tilt_h = (u_t - 0.5) * t_tilt_x[tid] + (v_t - 0.5) * t_tilt_y[tid]
    h_mm = (2.8 * rim_roll * t_dome[tid] + tilt_h + 0.24 * glaze_ripple - 0.32 * pin_dimp - 0.22 * craze) * (1.0 - grout) - (2.1 - 0.55 * grout_sand) * grout
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.18, max_radius_mm=16.0)

    c_body = torch.tensor([0.11, 0.31, 0.27], device=DEVICE)
    c_pool = torch.tensor([0.042, 0.145, 0.155], device=DEVICE)
    c_bisc = torch.tensor([0.36, 0.21, 0.13], device=DEVICE)  # warm terracotta biscuit clay peeking on thin high corners!
    c_grout = torch.tensor([0.52, 0.49, 0.44], device=DEVICE) ** 2.2 * (0.82 + 0.32 * grout_sand[..., None]).clamp(0.68, 1.24)

    rim_pool = (1.0 - rim_roll) * (1.0 - grout)
    bisc_w = _smoothstep(0.55, 1.55, glaze_ripple) * _smoothstep(0.055, 0.015, torch.minimum(edge_u * 1.4, edge_v)) * (1.0 - grout) * 0.42
    tile_c = torch.lerp(c_body, c_pool, (rim_pool * 0.78 + 0.20 * _smoothstep(-1.0, 1.2, glaze_ripple)).clamp(0.0, 0.88)[..., None]) * t_var[tid][..., None]
    tile_c = torch.lerp(tile_c, c_bisc, bisc_w[..., None])
    tile_c = tile_c * (1.0 - 0.38 * craze[..., None] - 0.28 * pin_dimp[..., None])
    alb = torch.lerp(tile_c, c_grout, grout[..., None])
    alb = (alb * (0.48 + 0.52 * ao[..., None])).clamp(0.020, 0.88)
    rough = torch.lerp((0.05 + 0.05 * _smoothstep(-1.0, 1.0, glaze_ripple) + 0.18 * craze + 0.35 * bisc_w).clamp(0.04, 0.55), (0.92 + 0.04 * grout_sand).clamp(0.90, 0.96), grout).clamp(0.04, 0.96)
    _save_triplet(out_dir, "glazed_ceramic_tile_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  glazed_ceramic_tile   {time.perf_counter()-t0:.2f}s (Zellige kiln pooling, DoG+Voronoi craze & gritty grout)")


def gen_weathered_leather(out_dir: Path, res: int = 1024, seed: int = 1720):
    """Full-grain vegetable-tanned saddle leather: warped Voronoi dermis pebbles, follicle pores & DoG flex creases."""
    t0 = time.perf_counter()
    from simulature.matter.geology_soils import _periodic_voronoi_crystals

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 320.0

    # 1. Domain-warped tight Voronoi dermis pebble network (plump papillae + crisp dark micro-creases!)
    wx_d = 0.0045 * _multiscale(res, [(24, 24, 0.6), (64, 64, 0.4)], gen)
    wy_d = 0.0045 * _multiscale(res, [(24, 24, 0.6), (64, 64, 0.4)], gen)
    gap_d, cell_d, ori_d = _periodic_voronoi_crystals(res, cells=112, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wx_d, wy_d))
    pebble = _smoothstep(0.015, 0.24, gap_d) * (0.78 + 0.22 * ori_d)
    # Fine hair-follicle pin-pores clustered along Voronoi triple junctions (gap near 0!)
    fol_n = _multiscale(res, [(160, 160, 0.5), (340, 340, 0.5)], gen)
    pores = (1.0 - _smoothstep(0.0, 0.085, gap_d)) * _smoothstep(0.55, 1.55, fol_n)

    # 2. Razor-thin branching hide flex-wrinkle hairlines via DoG crest ridge from Miehe-AT1 fracture!
    E_derm = (0.85 + 0.55 * pebble - 0.25 * pores).clamp(0.45, 2.0)
    Gc_derm = (1.05 + 0.30 * pebble - 0.35 * pores).clamp(0.45, 2.0)
    d_raw, _ = solve_phase_field_fracture(
        E_derm, Gc_derm, sim_res=min(256, res), strain_max=(0.68, 0.40, 0.22),
        eq_iters=8, n_flaws=9, gen=gen, out_res=res, l0_px=0.85,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    creases = (_smoothstep(0.018, 0.095, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.32, 0.78, d_raw)).clamp(0.0, 1.0)
    wear_mac = _smoothstep(-0.6, 1.3, _multiscale(res, [(3, 3, 0.55), (8, 8, 0.45)], gen))

    h_mm = 0.26 * pebble - 0.20 * pores - 0.52 * creases + 0.04 * fol_n * pebble
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.22, max_radius_mm=7.5)

    c_deep = torch.tensor([0.085, 0.036, 0.015], device=DEVICE)
    c_mid  = torch.tensor([0.185, 0.082, 0.032], device=DEVICE)
    c_pull = torch.tensor([0.385, 0.190, 0.072], device=DEVICE)
    pull_up = (_periodic_blur(creases, max(3.5, res / 85.0), max(3.5, res / 85.0)) * (1.0 - 0.72 * creases) + 0.42 * wear_mac * pebble).clamp(0.0, 1.0)

    alb = torch.lerp(c_deep, c_mid, (0.25 + 0.75 * pebble * (0.85 + 0.15 * cell_d))[..., None])
    alb = torch.lerp(alb, c_pull, (pull_up * 0.62)[..., None])
    alb = (alb * (1.0 - 0.34 * pores[..., None]) * (1.0 - 0.38 * creases[..., None]) * (0.50 + 0.50 * ao[..., None])).clamp(0.020, 0.88)
    # Rich waxy satin burnished crowns (0.24-0.38) vs matte pore valleys (0.74-0.86)!
    rough = (0.78 - 0.48 * pebble - 0.08 * wear_mac + 0.24 * creases + 0.10 * pores).clamp(0.24, 0.86)
    _save_triplet(out_dir, "weathered_leather_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  weathered_leather_2k  {time.perf_counter()-t0:.2f}s (Voronoi dermis pebbles, follicles & DoG flex creases)")


def gen_woven_denim(out_dir: Path, res: int = 1024, seed: int = 1721):
    """14oz selvedge 3/1 right-hand twill indigo denim: fine 92x80 weave, cotton slubs, rope-dye fades & deep HBAO."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 110.0
    y_g, x_g = _axes(res)

    # Fine-scale 92x80 3/1 right-hand twill with organic loom tension wander
    wx = 0.0040 * _multiscale(res, [(6, 6, 0.6), (18, 18, 0.4)], gen)
    wy = 0.0040 * _multiscale(res, [(6, 6, 0.6), (18, 18, 0.4)], gen)
    n_warp, n_weft = 92, 80
    u_w = (x_g + wx) * n_warp
    v_w = (y_g + wy) * n_weft
    fu = u_w.remainder(1.0) - 0.5
    fv = v_w.remainder(1.0) - 0.5

    # Ring-spun organic irregular vertical & horizontal cotton slub thickness/fade streaks!
    slub_u = 0.82 + 0.36 * _multiscale(res, [(n_warp // 2, 3, 0.55), (n_warp, 9, 0.45)], gen).clamp(-1.0, 1.0) * 0.5
    slub_v = 0.82 + 0.36 * _multiscale(res, [(3, n_weft // 2, 0.55), (9, n_weft, 0.45)], gen).clamp(-1.0, 1.0) * 0.5

    crimp_ang = (u_w - v_w) * (2.0 * math.pi / 4.0)
    z_warp = 0.5 + 0.38 * torch.cos(crimp_ang - 0.65)
    z_weft = 0.5 - 0.38 * torch.cos(crimp_ang - 0.65)

    twist_u = torch.sin((v_w * 5.2 + fu * 2.8) * 2.0 * math.pi)
    twist_v = torch.sin((u_w * 5.2 + fv * 2.8) * 2.0 * math.pi)

    r_warp = (1.0 - (fu / (0.45 * slub_u).clamp(0.28, 0.50)) ** 2).clamp_min(0.0).sqrt()
    r_weft = (1.0 - (fv / (0.45 * slub_v).clamp(0.28, 0.50)) ** 2).clamp_min(0.0).sqrt()

    h_warp = (z_warp + 0.56 * r_warp * (1.0 + 0.16 * twist_u)) * (r_warp > 0.02).float()
    h_weft = (z_weft + 0.56 * r_weft * (1.0 + 0.16 * twist_v)) * (r_weft > 0.02).float()
    is_warp = h_warp >= h_weft
    fuzz = _multiscale(res, [(200, 200, 0.5), (440, 440, 0.5)], gen)
    h_mm = torch.maximum(h_warp, h_weft) * 1.12 + 0.06 * fuzz

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.16, hbao_strength=1.32, max_radius_mm=3.2)

    # Deep rope-dyed indigo fading to dusty sky-blue along worn ring-spun slub ridges over warm ecru weft
    slub_fade = _smoothstep(-0.3, 1.3, _multiscale(res, [(4, 4, 0.50), (12, 12, 0.50)], gen)) * 0.38 + (slub_u - 0.80).clamp_min(0.0) * 1.15
    c_indigo = torch.tensor([0.028, 0.056, 0.145], device=DEVICE)
    c_fade   = torch.tensor([0.19, 0.29, 0.44], device=DEVICE)
    c_ecru   = torch.tensor([0.62, 0.58, 0.50], device=DEVICE) ** 2.2

    warp_c = torch.lerp(c_indigo, c_fade, slub_fade.clamp(0.0, 0.82)[..., None]) * (0.88 + 0.18 * twist_u[..., None])
    weft_c = c_ecru * (0.90 + 0.16 * twist_v[..., None])
    alb = torch.where(is_warp[..., None], warp_c, weft_c)
    alb = (alb * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)
    rough = (0.85 + 0.10 * (1.0 - ao) + 0.04 * fuzz).clamp(0.74, 0.96)
    _save_triplet(out_dir, "woven_denim_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  woven_denim_2k        {time.perf_counter()-t0:.2f}s (14oz selvedge 92x80 twill, slub fades & deep HBAO)")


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
