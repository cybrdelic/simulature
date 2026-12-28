"""First-Principles GPU Geology, Cryosphere & Forest-Floor Material Physics Simulators (CUDA).

Every material runs a genuine continuum, PDE, fracture, advection, or 3D discrete physical
solver from `simulature.matter._physics_kernels` — ZERO raw sine-stripe or uniform-Voronoi
procedural-art shortcuts. Strictly toroidal (zero-seam) PBR triplets.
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
    _periodic_laplacian,
    _sample_periodic,
    _save_triplet,
    _smoothstep,
    deposit_botanical_litter_3d,
    simulate_dorsey_gravity_runoff,
    simulate_odla_moss_carpet,
    simulate_polydisperse_aeolian_sand,
    simulate_thermal_contraction_columns,
    simulate_travertine_rimstone_pde,
    simulate_viscoplastic_buckling_pde,
    solve_phase_field_fracture,
)


def gen_columnar_basalt(out_dir: Path, res: int = 1024, seed: int = 1701):
    """Cooling-stress relaxed basalt columns: Hookean thermal-contraction polygons + cup/hackle cleavage + gas vesicles."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1200.0

    # 1. Hookean cooling-stress relaxation (natural 5/6/7-sided columns with ~120 deg triple junctions)
    col = simulate_thermal_contraction_columns(res, n_cols=34, relax_iters=22, crack_warp_amp=0.015, gen=gen)
    edge = col["edge_dist"]
    step_h = col["step_h"]
    plane_tilt = col["plane_tilt"]
    cup = col["cup_fracture"]
    hackle = col["hackle"]
    tint = col["col_tint"]

    # Primary cooling joints + spalled brittle column rims
    # Organic jagged fracture joints (narrower & noise-broken so cliffs read as volcanic rock, NOT paving tiles!)
    joint_brk = _smoothstep(-0.35, 0.85, _multiscale(res, [(12, 12, 0.55), (34, 34, 0.45)], gen))
    joint_mask = _smoothstep(0.038, 0.006, edge) * (0.35 + 0.65 * joint_brk)
    rim_chip = _smoothstep(0.11, 0.025, edge) * _smoothstep(0.15, 1.25, _multiscale(res, [(24, 24, 0.6), (60, 60, 0.4)], gen))

    # 2. Secondary cooling cross-fractures via Miehe-AT1 phase-field fracture (DoG hairline crest!)
    E_bas = (1.1 + 0.35 * step_h.clamp(-1.0, 1.0) - 0.55 * joint_mask).clamp(0.4, 2.0)
    Gc_bas = (1.15 - 0.45 * joint_mask).clamp(0.4, 2.0)
    d_raw, _ = solve_phase_field_fracture(
        E_bas, Gc_bas, sim_res=min(256, res), strain_max=(0.58, 0.44, 0.14),
        eq_iters=10, n_flaws=6, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.1, trace_steps=150, l0_px=0.85,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    micro_cracks = (_smoothstep(0.018, 0.095, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.35, 0.80, d_raw)).clamp(0.0, 1.0)

    # 3. Multi-scale volcanic scoria gas vesicles (0.5-4 mm) + conchoidal hackle ledges + aphanitic texture
    ves_sm = _smoothstep(1.42, 2.18, _multiscale(res, [(96, 96, 0.45), (210, 210, 0.35), (420, 420, 0.20)], gen))
    ves_lg = _smoothstep(1.62, 2.32, _multiscale(res, [(34, 34, 0.55), (72, 72, 0.45)], gen))
    vesicles = torch.maximum(ves_sm * 0.82, ves_lg) * (1.0 - joint_mask)
    aphanitic = _multiscale(res, [(160, 160, 0.45), (360, 360, 0.35), (680, 680, 0.20)], gen)
    hackle_ledge = torch.tanh(hackle * 1.45)

    h_mm = (
        7.2 * step_h
        + 4.4 * plane_tilt
        + 2.8 * cup
        + 2.20 * hackle_ledge
        + 1.15 * aphanitic
        - 3.4 * rim_chip
        - 4.2 * vesicles
        - 9.5 * joint_mask
        - 5.4 * micro_cracks
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.34, max_radius_mm=34.0)

    # 4. Rich dark volcanic tholeiitic basalt + iron-oxide weathering + organic highland moss/lichen patches
    c_dark = torch.tensor([0.034, 0.036, 0.042], device=DEVICE)
    c_mid  = torch.tensor([0.078, 0.082, 0.090], device=DEVICE)
    c_rust = torch.tensor([0.195, 0.102, 0.046], device=DEVICE)
    c_lich = torch.tensor([0.22, 0.27, 0.11], device=DEVICE) ** 2.2

    rock = torch.lerp(c_dark, c_mid, (0.25 + 0.65 * tint)[..., None])
    rock = rock * (0.88 + 0.26 * aphanitic[..., None] + 0.10 * hackle_ledge[..., None]).clamp(0.62, 1.36)
    plag = _smoothstep(1.52, 2.32, _multiscale(res, [(240, 240, 0.5), (460, 460, 0.5)], gen))
    rock = torch.lerp(rock, torch.tensor([0.26, 0.26, 0.24], device=DEVICE), (plag * 0.34)[..., None])
    joint_halo = _periodic_blur(torch.maximum(joint_mask, micro_cracks * 0.7), max(1.8, res / 110.0), max(1.8, res / 110.0))
    rock = torch.lerp(rock, c_rust, (joint_halo * 0.58).clamp(0.0, 0.56)[..., None])
    lich_n = _multiscale(res, [(16, 16, 0.45), (46, 46, 0.35), (120, 120, 0.20)], gen)
    lich_m = _smoothstep(1.12, 1.75, lich_n) * _smoothstep(-0.2, 0.7, step_h) * (1.0 - joint_mask)
    lich_rim = _smoothstep(0.95, 1.12, lich_n) * (1.0 - lich_m) * _smoothstep(-0.2, 0.7, step_h) * (1.0 - joint_mask)
    rock = torch.lerp(rock, torch.tensor([0.04, 0.04, 0.03], device=DEVICE), (lich_rim * 0.45)[..., None])
    rock = torch.lerp(rock, c_lich, (lich_m * 0.68)[..., None])

    albedo = (rock * (1.0 - 0.62 * joint_mask[..., None]) * (1.0 - 0.48 * micro_cracks[..., None]) * (1.0 - 0.52 * vesicles[..., None]) * (0.40 + 0.60 * ao[..., None])).clamp(0.020, 0.88)
    rough = (0.74 - 0.24 * plag + 0.18 * vesicles + 0.16 * joint_mask + 0.12 * lich_m + 0.06 * aphanitic).clamp(0.36, 0.96)
    _save_triplet(out_dir, "columnar_basalt_2k", albedo, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    print(f"  columnar_basalt_2k    {time.perf_counter()-t0:.2f}s (Hookean columns, DoG cross-cracks, hackle, vesicles & lichen)")


def gen_fractured_basalt_wall(out_dir: Path, res: int = 1024, seed: int = 1711):
    """Volcanic aphanitic basalt cliff/column wall: brittle hackle cleavage wedges, horizontal chisel-mark striae, scoria vesicles, DoG cooling cracks & Fe-oxide patina (ZERO sidewalk hex grid!)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1150.0
    y_g, x_g = _axes(res)

    # 1. Brittle conchoidal & planar hackle cleavage wedges (authentic Devils Postpile / Svartifoss column walls!)
    w1 = 0.016 * _multiscale(res, [(4, 4, 0.60), (11, 11, 0.40)], gen)
    w2 = 0.016 * _multiscale(res, [(4, 4, 0.60), (11, 11, 0.40)], gen)
    big_w = _cleavage_wedges(res, gen, 42, dirs_deg=(-112.0, -18.0, 68.0, 154.0), slope=(0.06, 0.34), dish=0.22, warp=(w1, w2))
    med_w = _cleavage_wedges(res, gen, 165, dirs_deg=(-105.0, -12.0, 76.0, 162.0), slope=(0.05, 0.30), dish=0.30, warp=(w1 * 0.6, w2 * 0.6))
    shatter = _smoothstep(-0.2, 0.85, _multiscale(res, [(5, 5, 0.55), (14, 14, 0.45)], gen))

    # 2. Horizontal cooling-front chisel-mark striae (aperiodic log-normal advance bands characteristic of basalt columns!)
    chisel_warp = 0.020 * _multiscale(res, [(3, 4, 0.6), (9, 11, 0.4)], gen)
    chisel_y = (y_g + chisel_warp).remainder(1.0)
    chisel_bands = _sample_periodic(torch.randn((28, 3), generator=gen, device=DEVICE), x_g, chisel_y)
    chisel_step = torch.tanh(chisel_bands * 1.15)

    # 3. Miehe-AT1 phase-field cooling cracks (sparse sharp hairlines — NOT a regular paving grid!)
    E_bas = (1.1 + 0.30 * big_w["relief"].clamp(-0.08, 0.08) * 10.0).clamp(0.5, 2.0)
    Gc_bas = (1.15 + 0.25 * chisel_step).clamp(0.5, 2.0)
    d_raw, _ = solve_phase_field_fracture(
        E_bas, Gc_bas, sim_res=min(256, res), strain_max=(0.56, 0.42, 0.16),
        eq_iters=10, n_flaws=5, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.1, trace_steps=145, l0_px=0.85,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    cracks = (_smoothstep(0.020, 0.098, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.36, 0.82, d_raw)).clamp(0.0, 1.0)

    # 4. Volcanic gas vesicles & dense aphanitic micro-crystalline grain
    ves_sm = _smoothstep(1.48, 2.22, _multiscale(res, [(96, 96, 0.45), (220, 220, 0.35), (440, 440, 0.20)], gen))
    ves_lg = _smoothstep(1.68, 2.36, _multiscale(res, [(38, 38, 0.55), (84, 84, 0.45)], gen))
    vesicles = torch.maximum(ves_sm * 0.78, ves_lg) * (1.0 - cracks)
    aphanitic = _multiscale(res, [(160, 160, 0.42), (360, 360, 0.36), (700, 700, 0.22)], gen)
    macro_weath = _multiscale(res, [(2, 2, 0.50), (6, 6, 0.32), (15, 15, 0.18)], gen)

    h_mm = (
        0.72 * tile_mm * (big_w["relief"] + 0.55 * shatter * med_w["relief"])
        + 4.6 * chisel_step
        + 5.0 * macro_weath
        + 1.65 * aphanitic
        - 4.4 * vesicles
        - 9.2 * cracks
    )
    h_mm = _limit_slope(h_mm, tile_mm, 2.35)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.16, hbao_strength=1.82, max_radius_mm=36.0)

    # 5. Authentic deep volcanic charcoal-slate basalt + subtle rusty oxidation & sparse highland crustose lichen
    c_dark = torch.tensor([0.022, 0.025, 0.032], device=DEVICE)
    c_mid  = torch.tensor([0.056, 0.060, 0.068], device=DEVICE)
    c_dust = torch.tensor([0.098, 0.094, 0.088], device=DEVICE)
    c_rust = torch.tensor([0.165, 0.082, 0.038], device=DEVICE)
    c_lich = torch.tensor([0.19, 0.22, 0.11], device=DEVICE) ** 2.2

    rock = torch.lerp(c_dark, c_mid, _smoothstep(-1.1, 1.2, macro_weath * 0.7 + chisel_step * 0.45)[..., None])
    rock = rock * (0.84 + 0.28 * aphanitic[..., None]).clamp(0.62, 1.32)
    # Subtle dusty weathered film on high chisel steps + warm Fe-oxide halo along cracks
    rock = torch.lerp(rock, c_dust, (_smoothstep(0.45, 1.45, macro_weath + 0.4 * chisel_step) * 0.28)[..., None])
    crack_halo = _periodic_blur(cracks, max(2.0, res / 110.0), max(2.0, res / 110.0))
    rock = torch.lerp(rock, c_rust, (crack_halo * 0.48 + _smoothstep(0.65, 1.55, -macro_weath) * 0.14).clamp(0.0, 0.46)[..., None])
    plag = _smoothstep(1.56, 2.34, _multiscale(res, [(240, 240, 0.5), (480, 480, 0.5)], gen))
    rock = torch.lerp(rock, torch.tensor([0.20, 0.20, 0.19], device=DEVICE), (plag * 0.22)[..., None])
    lich_m = _smoothstep(1.26, 1.84, _multiscale(res, [(12, 12, 0.48), (34, 34, 0.34), (96, 96, 0.18)], gen)) * (1.0 - cracks)
    rock = torch.lerp(rock, c_lich, (lich_m * 0.38)[..., None])

    albedo = (rock * (1.0 - 0.56 * cracks[..., None]) * (1.0 - 0.46 * vesicles[..., None]) * (0.36 + 0.64 * ao[..., None])).clamp(0.012, 0.58)
    rough = (0.74 - 0.24 * plag + 0.16 * vesicles + 0.14 * cracks + 0.10 * lich_m + 0.06 * aphanitic).clamp(0.32, 0.96)
    _save_triplet(out_dir, "fractured_basalt_2k", albedo, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    print(f"  fractured_basalt_2k   {time.perf_counter()-t0:.2f}s (deep volcanic aphanitic hackle, chisel-mark striae, DoG cracks & height16)")


def gen_desert_canyon_sand(out_dir: Path, res: int = 1024, seed: int = 1712):
    """Utah/Zion terracotta canyon scree sand: gentle aeolian sand drift + fine hematite quartz grit + small sandstone pebbles (ZERO black granite cracks!)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1100.0

    # Gentle polydisperse windblown sand drift mixed with organic canyon-floor undulation
    sr = min(256, res)
    rip_s, lag_s, _ = simulate_polydisperse_aeolian_sand(sr, gen, steps=70)
    if sr != res:
        y_f, x_f = _axes(res)
        rip_h = _sample_periodic(rip_s, x_f, y_f)
        lag_f = _sample_periodic(lag_s, x_f, y_f).clamp(0.0, 1.0)
    else:
        rip_h, lag_f = rip_s, lag_s
    rip_z = (rip_h - rip_h.mean()) / rip_h.std().clamp_min(1e-3)
    macro_d = _multiscale(res, [(2, 2, 0.50), (5, 6, 0.32), (14, 15, 0.18)], gen)
    # Break periodic ripple continuity with sandy pebble patches & foot-scale scree mounds
    patch_m = _smoothstep(-0.3, 0.9, _multiscale(res, [(4, 4, 0.55), (12, 12, 0.45)], gen))
    peb_n = _smoothstep(1.18, 2.05, _multiscale(res, [(36, 36, 0.45), (84, 84, 0.35), (170, 170, 0.20)], gen))
    sand_grit = _multiscale(res, [(160, 160, 0.42), (380, 380, 0.36), (720, 720, 0.22)], gen)
    q_glint = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.968).float()

    h_mm = (
        1.8 * rip_z * (1.0 - 0.65 * patch_m)
        + 4.2 * macro_d
        + 4.5 * peb_n
        + 0.85 * sand_grit
        + 0.10 * q_glint
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.25, max_radius_mm=24.0)

    c_sand  = torch.tensor([0.38, 0.175, 0.088], device=DEVICE)
    c_buff  = torch.tensor([0.48, 0.285, 0.155], device=DEVICE)
    c_peb   = torch.tensor([0.28, 0.115, 0.060], device=DEVICE)
    c_dark  = torch.tensor([0.20, 0.095, 0.052], device=DEVICE)

    alb = torch.lerp(c_sand, c_buff, (lag_f * 0.48 + _smoothstep(-0.6, 1.1, macro_d) * 0.32).clamp(0.0, 0.72)[..., None])
    alb = torch.lerp(alb, c_peb, (peb_n * 0.68)[..., None])
    alb = torch.lerp(alb, c_dark, (_smoothstep(0.5, 1.5, -macro_d) * 0.25)[..., None])
    alb = (alb * (1.0 + 0.16 * sand_grit[..., None] + 0.12 * q_glint[..., None]).clamp(0.72, 1.28) * (0.46 + 0.54 * ao[..., None])).clamp(0.025, 0.78)
    rough = (0.89 - 0.34 * q_glint - 0.06 * peb_n + 0.05 * sand_grit).clamp(0.38, 0.97)
    _save_triplet(out_dir, "desert_canyon_sand_2k", alb, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    print(f"  desert_canyon_sand_2k {time.perf_counter()-t0:.2f}s (warm terracotta canyon sand, fine quartz grit, pebbles & height16)")


def gen_pahoehoe_lava(out_dir: Path, res: int = 1024, seed: int = 1702):
    """Viscoplastic thin-skin buckling PDE pahoehoe lava: glassy rope striations, DoG quench fissures & trough ash."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 980.0

    # 1. Coupled laminar advection + Fourier biharmonic elastic-plate skin buckling PDE
    buck = simulate_viscoplastic_buckling_pde(res, sim_res=min(256, res), steps=38, gen=gen)
    rope_h = buck["rope_height"]
    lobe = buck["lobe_field"]
    shear = buck["shear_strain"]
    speed = buck["flow_speed"]

    # 2. Quenched basaltic glass tensile micro-cracking (DoG razor-thin hairline crest!)
    E_lava = (1.25 + 0.45 * rope_h.clamp(-1.0, 1.2) - 0.30 * shear.clamp(0.0, 1.0)).clamp(0.5, 2.2)
    Gc_lava = (0.95 - 0.25 * speed).clamp(0.4, 1.6)
    d_raw, _ = solve_phase_field_fracture(
        E_lava, Gc_lava, sim_res=min(256, res), strain_max=(0.52, 0.62, 0.18),
        eq_iters=10, n_flaws=6, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.0, trace_steps=155, l0_px=0.85,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    quench_cracks = (_smoothstep(0.018, 0.095, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.32, 0.78, d_raw)).clamp(0.0, 1.0)

    # Organic pahoehoe glassy flow lobes broken by rough aa-scoria clinker patches (kills corrugated zebra-stripe repeat!)
    clinker_patch = _smoothstep(0.10, 1.05, _multiscale(res, [(4, 4, 0.50), (11, 11, 0.32), (28, 28, 0.18)], gen))
    scoria_mask = torch.maximum(_smoothstep(0.58, 1.38, shear) * _smoothstep(0.90, 0.26, speed), clinker_patch * 0.85)
    ves_fine = _smoothstep(0.92, 1.88, _multiscale(res, [(64, 190, 0.38), (160, 420, 0.34), (340, 680, 0.28)], gen))
    ves = ves_fine * (0.36 + 0.64 * scoria_mask)
    wrinkle = (torch.sin(rope_h * 5.2 + 2.4 * lobe) * 0.5 + 0.5) * (1.0 - 0.72 * clinker_patch)
    clinker_h = _multiscale(res, [(26, 26, 0.40), (74, 74, 0.35), (190, 190, 0.25)], gen) * clinker_patch
    glass_stri = _multiscale(res, [(48, 220, 0.42), (120, 460, 0.36), (260, 740, 0.22)], gen)

    h_mm = 6.4 * rope_h * (1.0 - 0.45 * clinker_patch) + 1.6 * wrinkle + 5.2 * lobe + 3.8 * clinker_h - 4.4 * quench_cracks - 3.4 * ves + 0.95 * glass_stri
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.30, max_radius_mm=26.0)

    # Gleaming bronze-obsidian stretched glass crests vs dusty rusty-ochre/charcoal basaltic ash in deep troughs!
    c_glass = torch.tensor([0.042, 0.045, 0.052], device=DEVICE)
    c_irid  = torch.tensor([0.088, 0.086, 0.094], device=DEVICE)
    c_ash   = torch.tensor([0.135, 0.110, 0.084], device=DEVICE)
    crest = _smoothstep(-0.18, 1.18, rope_h + 0.28 * wrinkle) * (1.0 - scoria_mask)
    trough_ash = _smoothstep(0.30, -0.88, rope_h) * _smoothstep(-0.5, 1.1, glass_stri)

    alb = torch.lerp(c_glass, c_irid, (crest * 0.72)[..., None])
    alb = torch.lerp(alb, c_ash, (trough_ash * 0.58 + scoria_mask * 0.42).clamp(0.0, 0.76)[..., None])
    alb = (alb * (0.84 + 0.32 * _smoothstep(-1.2, 1.2, glass_stri))[..., None] * (1.0 - 0.45 * ves[..., None]) * (1.0 - 0.56 * quench_cracks[..., None]) * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.85)

    # Dramatic glassy-obsidian vs matte volcanic-ash roughness contrast!
    rough = torch.lerp((0.24 - 0.10 * crest + 0.06 * glass_stri.clamp(-0.5, 1.0)).clamp(0.14, 0.44), torch.full_like(rope_h, 0.93), (trough_ash * 0.78 + scoria_mask * 0.82).clamp(0.0, 1.0))
    rough = (rough + 0.18 * ves + 0.16 * quench_cracks).clamp(0.14, 0.96)
    _save_triplet(out_dir, "pahoehoe_lava_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  pahoehoe_lava_2k      {time.perf_counter()-t0:.2f}s (obsidian striations, DoG quench fissures & trough ash)")


def gen_red_slickrock(out_dir: Path, res: int = 1024, seed: int = 1703):
    """Navajo cross-bedded canyon sandstone: aperiodic sedimentary strata stack, planar spall cleavage, quartz sand grain, DoG hairline joints & Dorsey MnO2 varnish (ZERO periodic zebra ripples!)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1450.0
    y_g, x_g = _axes(res)

    # 1. Aperiodic log-normal Navajo sedimentary bed stack with gentle cross-bedding dip (ZERO corrugated wave stripes!)
    dip_macro = _multiscale(res, [(2, 2, 0.65), (4, 3, 0.25), (9, 5, 0.10)], gen)
    rag_bed = _multiscale(res, [(36, 48, 0.55), (110, 140, 0.45)], gen)
    bed_y = (y_g + 0.042 * dip_macro + 0.0014 * rag_bed).remainder(1.0)

    n_bed, n_1d, kx = 26, 2048, 6
    th = torch.exp(0.68 * torch.randn((n_bed,), generator=gen, device=DEVICE))
    tops = torch.cumsum(th / th.sum(), 0)
    s_1d = (torch.arange(n_1d, device=DEVICE, dtype=torch.float32) + 0.5) / n_1d
    b_id = torch.searchsorted(tops, s_1d).clamp(max=n_bed - 1)

    def _bed_field(base_w: float) -> torch.Tensor:
        base = torch.randn((n_bed, 1), generator=gen, device=DEVICE) * base_w
        lat = torch.randn((n_bed, kx), generator=gen, device=DEVICE) * 0.55
        prof = _periodic_blur((base + lat)[b_id], 2.2 * n_1d / 1024.0, 0.0)
        return _sample_periodic(prof, x_g, bed_y)

    bed_tone = _bed_field(0.58)
    bed_hard = _bed_field(0.42)
    fine_lam = (
        0.55 * _sample_periodic(torch.randn((84, 4), generator=gen, device=DEVICE), x_g, bed_y)
        + 0.45 * _sample_periodic(torch.randn((190, 7), generator=gen, device=DEVICE), x_g, bed_y)
    )

    # 2. Brittle planar sandstone spall facets & macro rock undulation (gives genuine 3D cliff relief!)
    w1 = 0.015 * _multiscale(res, [(4, 4, 0.65), (10, 10, 0.35)], gen)
    w2 = 0.015 * _multiscale(res, [(4, 4, 0.65), (10, 10, 0.35)], gen)
    spall = _cleavage_wedges(res, gen, 36, dirs_deg=(-95.0, -5.0, 84.0, 174.0), slope=(0.04, 0.24), dish=0.14, warp=(w1, w2))
    macro_und = _multiscale(res, [(2, 3, 0.52), (5, 7, 0.32), (13, 18, 0.16)], gen)

    # 3. Razor-thin DoG hairline tectonic joint fractures
    E_sr = (1.0 + 0.32 * torch.tanh(bed_hard)).clamp(0.6, 1.8)
    Gc_sr = (1.15 + 0.28 * macro_und).clamp(0.5, 2.0)
    d_raw, _ = solve_phase_field_fracture(
        E_sr, Gc_sr, sim_res=min(256, res), strain_max=(0.64, 0.36, 0.14),
        eq_iters=10, n_flaws=4, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.2, trace_steps=155, l0_px=0.85,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    joints = (_smoothstep(0.018, 0.095, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.35, 0.80, d_raw)).clamp(0.0, 1.0)

    # 4. Packed quartz-sand granular micro-relief + subtle wind-pitted cavities
    quartz_grain = _multiscale(res, [(160, 160, 0.42), (380, 380, 0.36), (720, 720, 0.22)], gen)
    q_glint = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.964).float()
    wind_pit = _smoothstep(1.45, 2.25, -_multiscale(res, [(42, 64, 0.55), (110, 150, 0.45)], gen)) * _smoothstep(0.4, -0.8, bed_hard)
    h_mm = (
        0.42 * tile_mm * spall["relief"]
        + 4.8 * torch.tanh(bed_hard * 1.1)
        + 1.35 * fine_lam
        + 6.4 * macro_und
        - 7.2 * joints
        - 3.4 * wind_pit
        + 1.10 * quartz_grain
        + 0.14 * q_glint
    )
    h_mm = _limit_slope(h_mm, tile_mm, 1.25)

    # 5. Restrained broad-sheet MnO2 desert varnish streaks via Dorsey gravity runoff
    varn_src = _smoothstep(0.65, 1.50, macro_und + 0.35 * bed_hard) * _smoothstep(0.45, 1.35, _multiscale(res, [(5, 2, 0.62), (14, 4, 0.38)], gen))
    varnish = simulate_dorsey_gravity_runoff(h_mm, varn_src, steps=58, gravity_y=1.22, evap_rate=0.014, slope_steer=0.42, sim_res=min(256, res))
    fil_n = _multiscale(res, [(9, 3, 0.60), (24, 7, 0.40)], gen)
    varnish_m = _smoothstep(0.30, 0.90, varnish * (0.76 + 0.36 * _smoothstep(-0.8, 1.2, fil_n)))

    h_mm = h_mm - 0.6 * varnish_m
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.42, max_radius_mm=34.0)

    # Authentic Utah/Zion Navajo sandstone mineral palette (restrained terracotta, burnt sienna, bleached buff & desert varnish)
    c_terra = torch.tensor([0.46, 0.175, 0.082], device=DEVICE)
    c_sienn = torch.tensor([0.29, 0.102, 0.052], device=DEVICE)
    c_buff  = torch.tensor([0.52, 0.33, 0.185], device=DEVICE)
    c_dust  = torch.tensor([0.42, 0.25, 0.145], device=DEVICE)
    c_varn  = torch.tensor([0.075, 0.052, 0.048], device=DEVICE)

    t_bed = bed_tone + 0.28 * fine_lam
    alb = torch.lerp(c_sienn, c_terra, _smoothstep(-0.9, 0.9, t_bed)[..., None])
    alb = torch.lerp(alb, c_buff, (_smoothstep(0.45, 1.55, t_bed) * 0.62)[..., None])
    alb = torch.lerp(alb, c_dust, (_smoothstep(-0.2, 1.1, macro_und) * 0.28)[..., None])
    alb = alb * (1.0 + 0.16 * quartz_grain[..., None] + 0.12 * q_glint[..., None] - 0.15 * wind_pit[..., None]).clamp(0.68, 1.32)
    alb = torch.lerp(alb, c_varn, (varnish_m * 0.42)[..., None])
    alb = (alb * (1.0 - 0.52 * joints[..., None]) * (0.40 + 0.60 * ao[..., None])).clamp(0.022, 0.84)

    rough = (0.87 - 0.05 * torch.tanh(bed_hard) - 0.26 * varnish_m - 0.38 * q_glint + 0.06 * quartz_grain + 0.08 * joints + 0.06 * wind_pit).clamp(0.30, 0.96)
    _save_triplet(out_dir, "red_slickrock_2k", alb, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    print(f"  red_slickrock_2k      {time.perf_counter()-t0:.2f}s (aperiodic Navajo strata, spall cleavage, DoG joints, MnO2 varnish & height16)")


def _periodic_cells(
    u: torch.Tensor, v: torch.Tensor, nx: int, ny: int, gen: torch.Generator, jitter: float = 0.92,
) -> dict[str, torch.Tensor]:
    """Toroidal Voronoi partition with independent x/y cell counts and true bisector distances.

    `u`, `v` must satisfy `u(x+1) = u(x)+1` (any periodic displacement is allowed), which keeps the partition
    seamless. `edge` is the perpendicular distance to the nearest cell wall in cell units, so walls keep a uniform
    width (the usual F2-F1 gap does not). `i1`/`i2` are the owning and facing cell indices, `sx`/`sy` the seeds in [0,1).
    """
    n = nx * ny
    jx = 0.5 + (torch.rand((n,), generator=gen, device=DEVICE) - 0.5) * jitter
    jy = 0.5 + (torch.rand((n,), generator=gen, device=DEVICE) - 0.5) * jitter
    cu, cv = u * nx, v * ny
    iu, iv = cu.floor(), cv.floor()
    fu, fv = cu - iu, cv - iv
    iu, iv = iu.long(), iv.long()

    def _site(dx: int, dy: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = (iv + dy).remainder(ny) * nx + (iu + dx).remainder(nx)
        return dx + jx[k] - fu, dy + jy[k] - fv, k

    best = torch.full_like(u, 1e9)
    bx, by = torch.zeros_like(u), torch.zeros_like(u)
    i1 = torch.zeros_like(iu)
    offs = [(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)]
    for dx, dy in offs:
        rx, ry, k = _site(dx, dy)
        d = rx * rx + ry * ry
        m = d < best
        best = torch.where(m, d, best); bx = torch.where(m, rx, bx); by = torch.where(m, ry, by); i1 = torch.where(m, k, i1)
    edge = torch.full_like(u, 1e9)
    i2 = i1.clone()
    for dx, dy in offs:
        rx, ry, k = _site(dx, dy)
        ex, ey = rx - bx, ry - by
        ln = torch.sqrt(ex * ex + ey * ey)
        d = torch.where(ln > 1e-4, (0.5 * (rx + bx) * ex + 0.5 * (ry + by) * ey) / ln.clamp_min(1e-4), torch.full_like(ln, 1e9))
        m = d < edge
        edge = torch.where(m, d, edge); i2 = torch.where(m, k, i2)
    gx = torch.arange(n, device=DEVICE) % nx
    gy = torch.arange(n, device=DEVICE) // nx
    return {"edge": edge, "i1": i1, "i2": i2, "sx": (gx + jx) / nx, "sy": (gy + jy) / ny}


def _cleavage_wedges(
    res: int, gen: torch.Generator, n: int, *, dirs_deg: tuple[float, ...], slope: tuple[float, float], dish: float,
    warp: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Planar brittle-cleavage relief: lower envelope of `n` open wedges, one cleavage plane per joint family.

    Every wedge is the upper envelope of planes facing the joint directions with random dips, so the surface consists of
    flat faces meeting at equal height in sharp arrises (continuous, no cliffs, no cups). Unequal dips give long raking
    faces against short steep ones. `dish` adds slight conchoidal curvature. All 9 periodic images compete, hence exact
    toroidal continuity. Lengths are fractions of the tile. Returns relief (zero mean), arris distance and impact radius.
    """
    y, x = _axes(res)
    xw, yw = x + warp[0], y + warp[1]
    k_f = len(dirs_deg)
    r = torch.rand((n, 3 + 2 * k_f), generator=gen, device=DEVICE).tolist()
    size = 1.0 / math.sqrt(n)
    h1 = torch.full((res, res), 1e9, device=DEVICE); h2 = h1.clone(); rad = torch.zeros_like(x)
    for row in r:
        z0 = -0.9 * size * slope[1] * row[2] ** 3
        faces = []
        for k, d0 in enumerate(dirs_deg):
            a = math.radians(d0 + 30.0 * (row[3 + 2 * k] - 0.5))
            s = slope[0] + (slope[1] - slope[0]) * row[4 + 2 * k] ** 1.6
            faces.append((math.cos(a) * s, math.sin(a) * s))
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                dx, dy = xw - row[0] - ox, yw - row[1] - oy
                h = torch.stack([fx * dx + fy * dy for fx, fy in faces]).amax(dim=0)
                r2 = dx * dx + dy * dy
                h = h + z0 + dish * r2
                m = h < h1
                h2 = torch.where(m, h1, torch.minimum(h2, h)); h1 = torch.where(m, h, h1)
                rad = torch.where(m, torch.sqrt(r2), rad)
    # Zero mean, so masking a wedge field never embosses the mask outline
    return {"relief": h1 - h1.mean(), "arris": (h2 - h1) / (size * slope[1]), "radius": rad}


def _limit_slope(h_mm: torch.Tensor, tile_mm: float, s_max: float) -> torch.Tensor:
    """Softly bound surface slope and re-integrate (periodic FFT Poisson solve). Overlap cliffs shrink; gentle form survives."""
    res = h_mm.shape[0]
    dx = tile_mm / res
    gx = (torch.roll(h_mm, -1, 1) - h_mm) / dx
    gy = (torch.roll(h_mm, -1, 0) - h_mm) / dx
    k = 1.0 / torch.sqrt(1.0 + (gx * gx + gy * gy) / (s_max * s_max))
    gx, gy = gx * k, gy * k
    div = (gx - torch.roll(gx, 1, 1) + gy - torch.roll(gy, 1, 0)) * dx
    wx = 2.0 * math.pi * torch.fft.rfftfreq(res, device=DEVICE)[None, :]
    wy = 2.0 * math.pi * torch.fft.fftfreq(res, device=DEVICE)[:, None]
    lam = 2.0 * torch.cos(wx) + 2.0 * torch.cos(wy) - 4.0
    lam[0, 0] = 1.0
    spec = torch.fft.rfft2(div) / lam
    spec[0, 0] = 0.0
    return torch.fft.irfft2(spec, s=(res, res))


def gen_glacial_blue_ice(out_dir: Path, res: int = 1024, seed: int = 1704):
    """Glacial blue ice: planar cleavage wedges with slight conchoidal dish, dipping internal fracture sheets, bubble trains & wind rime."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0
    y_g, x_g = _axes(res)

    # 1. Broad raking cleavage faces, locally re-broken into smaller shards
    w1 = 0.010 * _multiscale(res, [(3, 3, 0.7), (8, 8, 0.3)], gen)
    w2 = 0.010 * _multiscale(res, [(3, 3, 0.7), (8, 8, 0.3)], gen)
    big = _cleavage_wedges(res, gen, 128, dirs_deg=(-125.0, -32.0, 52.0, 138.0), slope=(0.07, 0.42), dish=0.25, warp=(w1, w2))
    small = _cleavage_wedges(res, gen, 620, dirs_deg=(-125.0, -32.0, 52.0, 138.0), slope=(0.08, 0.42), dish=0.4, warp=(w1, w2))
    shatter = _smoothstep(0.15, 0.75, _multiscale(res, [(3, 3, 0.6), (7, 7, 0.4)], gen))
    # Wallner/rib lines: aperiodic undulation of the crack front measured from each impact point
    ribs = _sample_periodic(torch.randn((8, 64), generator=gen, device=DEVICE), big["radius"] * 1.1, y_g * 0.0 + 0.5) * _smoothstep(0.1, 0.9, _multiscale(res, [(4, 4, 1.0)], gen))
    aa = max(0.6, res / 1100.0)
    facet_h = tile_mm * _periodic_blur(big["relief"] + shatter * small["relief"], aa, aa)
    arris = torch.maximum(_smoothstep(0.045, 0.0, big["arris"]), shatter * 0.7 * _smoothstep(0.07, 0.0, small["arris"]))

    # 2. Surface-breaking tensile cracks (Miehe-AT1 phase field), reduced to its centre ridge
    d1, _ = solve_phase_field_fracture(
        (1.0 + 6.0 * big["relief"]).clamp(0.6, 1.8), torch.ones_like(x_g), sim_res=min(256, res), strain_max=(0.60, 0.40, 0.26),
        eq_iters=10, n_flaws=5, gen=gen, out_res=res, l0_px=0.85,
    )
    ridge = -_periodic_laplacian(_periodic_blur(d1, res / 420.0, res / 420.0))
    crack = _smoothstep(0.35, 0.90, ridge / ridge.quantile(0.997).clamp_min(1e-6)) * _smoothstep(0.35, 0.70, d1)

    # 3. Internal stress-fracture sheets: planes dipping into the ice. Sharp at the outcrop trace, Beer-Lambert fade
    #    down-dip, and shifted by surface slope (refraction parallax) so they break where they pass under an arris.
    gx = (torch.roll(facet_h, -1, 1) - torch.roll(facet_h, 1, 1)) * 0.5 * res / tile_mm
    gy = (torch.roll(facet_h, -1, 0) - torch.roll(facet_h, 1, 0)) * 0.5 * res / tile_mm
    gx, gy = gx.clamp(-0.6, 0.6), gy.clamp(-0.6, 0.6)
    feather = _multiscale(res, [(24, 24, 0.5), (70, 70, 0.5)], gen)
    sheet = torch.zeros_like(x_g); trace = torch.zeros_like(x_g)
    q = torch.rand((22, 7), generator=gen, device=DEVICE).tolist()
    for cx, cy, a0, ln, dip, br, bend in q:
        ang = math.radians((-34.0, 24.0, 71.0)[int(a0 * 2.999)] + 26.0 * (a0 * 7.0 % 1.0 - 0.5))
        dx = (x_g - cx + 0.5).remainder(1.0) - 0.5
        dy = (y_g - cy + 0.5).remainder(1.0) - 0.5
        half = 0.07 + 0.20 * ln * ln
        fall = 0.012 + 0.055 * dip
        s_par = dx * math.cos(ang) + dy * math.sin(ang)
        s_dip = -dx * math.sin(ang) + dy * math.cos(ang) + (bend - 0.5) * 0.9 * s_par ** 2 + 0.022 * (gx * math.sin(ang) - gy * math.cos(ang))
        ends = _smoothstep(1.0, 0.72, (s_par.abs() + 0.012 * feather) / half) * _smoothstep(0.30, 0.20, s_dip.abs())
        body = torch.exp(-s_dip.clamp_min(0.0) / fall) * _smoothstep(-0.0012, 0.0012, s_dip) * ends
        sheet = 1.0 - (1.0 - sheet) * (1.0 - (0.20 + 0.50 * br) * body)
        trace = torch.maximum(trace, torch.exp(-(s_dip / 0.0013) ** 2) * ends * (0.35 + 0.65 * br))

    # 4. Trapped-air trains stretched along the 45-deg ice flow direction (orthogonal periodic integer lattice -> zero axis bias)
    x_flow = x_g - y_g + 0.035 * _multiscale(res, [(2, 2, 0.7), (5, 5, 0.4)], gen)
    y_flow = y_g + x_g + 0.035 * _multiscale(res, [(2, 2, 0.7), (5, 5, 0.4)], gen)
    def _flow(fx: int, fy: int) -> torch.Tensor:
        return _sample_periodic(torch.randn((fy, fx), generator=gen, device=DEVICE), x_flow, y_flow)
    train = _smoothstep(0.75, 1.9, 0.8 * _flow(5, 26) + 0.6 * _flow(11, 60) + 0.5 * _multiscale(res, [(3, 3, 1.0)], gen))
    bubbles = train * _smoothstep(1.05, 1.75, 0.75 * _flow(170, 400) + 0.65 * _flow(100, 230))
    haze = train * 0.22

    # 5. Wind-scoured rime: diagonal wind-drifted frost streaks caught on lee arrises and cracks
    wind = 0.72 * _sample_periodic(torch.randn((26, 26), generator=gen, device=DEVICE), x_flow, y_flow) + 0.55 * _sample_periodic(torch.randn((78, 78), generator=gen, device=DEVICE), x_flow, y_flow)
    rime_zone = _smoothstep(0.0, 1.2, _multiscale(res, [(5, 6, 0.6), (11, 14, 0.45)], gen))
    grain = _multiscale(res, [(170, 170, 0.5), (380, 380, 0.5)], gen)
    rime = (rime_zone * _smoothstep(0.1, 2.0, wind + 0.55 * grain) + 0.40 * arris * _smoothstep(0.1, 1.0, wind)).clamp(0.0, 1.0)

    h_mm = facet_h + 0.22 * ribs - 1.8 * crack + rime * (0.55 + 0.22 * grain) - 0.25 * bubbles
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.30, hbao_strength=0.80, max_radius_mm=30.0)

    c_abyss = torch.tensor([0.022, 0.115, 0.30], device=DEVICE)
    c_blue  = torch.tensor([0.070, 0.36, 0.60], device=DEVICE)
    c_cyan  = torch.tensor([0.32, 0.70, 0.82], device=DEVICE)
    c_frost = torch.tensor([0.80, 0.87, 0.91], device=DEVICE)
    # Optical depth: thick clean ice absorbs red/green, thin arrises and bubbly ice scatter light back
    depth = 0.62 + 0.16 * _multiscale(res, [(11, 11, 0.45), (27, 27, 0.35), (64, 64, 0.20)], gen) + 0.90 * (gx + 0.8 * gy) - 0.10 * _smoothstep(0.3, 0.0, big["arris"])
    alb = torch.lerp(c_cyan, c_blue, _smoothstep(0.05, 0.50, depth)[..., None])
    alb = torch.lerp(alb, c_abyss, _smoothstep(0.42, 1.05, depth)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.46, 0.76, 0.86], device=DEVICE), (0.85 * sheet + haze).clamp(0.0, 0.85)[..., None])
    alb = torch.lerp(alb, c_frost, (0.55 * trace + 0.60 * bubbles + 0.35 * crack + 0.12 * arris + 0.55 * rime).clamp(0.0, 0.92)[..., None])
    alb = (alb * (0.66 + 0.34 * ao[..., None])).clamp(0.022, 0.86)

    rough = (0.055 + 0.05 * shatter + 0.10 * bubbles + 0.40 * crack + 0.66 * rime + 0.02 * grain.abs()).clamp(0.04, 0.85)
    _save_triplet(out_dir, "glacial_blue_ice_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  glacial_blue_ice_2k   {time.perf_counter()-t0:.2f}s (planar cleavage wedges, dipping fracture sheets, bubble trains & rime)")


def gen_karst_travertine(out_dir: Path, res: int = 1024, seed: int = 1705):
    """Karst travertine: aperiodic sub-horizontal CaCO3 bed stack, bed-controlled angular dissolution vugs & rain streaks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1050.0
    y_g, x_g = _axes(res)

    # 1. Bed coordinate: gentle dip only. Displacement varies along x (and barely with y), so beds can never fold or close.
    dip = _multiscale(res, [(2, 2, 0.80), (4, 2, 0.45), (9, 3, 0.18)], gen)
    rag = _multiscale(res, [(40, 60, 0.6), (130, 170, 0.4)], gen)
    bed_y = y_g + 0.036 * dip + 0.0011 * rag

    # Aperiodic bed stack: log-normal thicknesses; every bed gets its own laterally varying tone / hardness / porosity
    n_bed, n_1d, kx = 38, 4096, 7
    th = torch.exp(0.75 * torch.randn((n_bed,), generator=gen, device=DEVICE))
    tops = torch.cumsum(th / th.sum(), 0)
    s_1d = (torch.arange(n_1d, device=DEVICE, dtype=torch.float32) + 0.5) / n_1d
    b_id = torch.searchsorted(tops, s_1d).clamp(max=n_bed - 1)

    def _bed_field(base_w: float) -> torch.Tensor:
        """Per-bed random value with lateral facies drift, sharp at bed contacts (softened ~1 px)."""
        base = torch.randn((n_bed, 1), generator=gen, device=DEVICE) * base_w
        lat = torch.randn((n_bed, kx), generator=gen, device=DEVICE)
        prof = _periodic_blur((base + lat)[b_id], 1.6 * n_1d / 1024.0, 0.0)
        return _sample_periodic(prof, x_g, bed_y)

    tone, hard, poro = _bed_field(0.45), _bed_field(0.35), _bed_field(0.6)
    lam = (0.60 * _sample_periodic(torch.randn((150, 5), generator=gen, device=DEVICE), x_g, bed_y)
           + 0.55 * _sample_periodic(torch.randn((330, 9), generator=gen, device=DEVICE), x_g, bed_y))

    # 2. Dissolution vugs: angular voids along porous beds (flattened cells opened by local porosity)
    def _vugs(nx: int, ny: int, rate: float, wall: float) -> torch.Tensor:
        wob = 0.30 / ny
        c = _periodic_cells(x_g + 0.25 / nx * _multiscale(res, [(nx, ny, 1.0)], gen), bed_y + wob * _multiscale(res, [(nx * 2, ny, 1.0)], gen), nx, ny, gen)
        p_open = rate * _smoothstep(-0.3, 1.6, poro + 0.55 * cluster)
        draw = torch.rand((nx * ny,), generator=gen, device=DEVICE)
        # Probability is read at the seed so a void opens or stays shut as a whole
        ix = (c["sx"] * res).long().clamp(max=res - 1); iy = (c["sy"] * res).long().clamp(max=res - 1)
        opened = (draw < p_open[iy, ix]).float()
        same = opened[c["i1"]] * opened[c["i2"]]
        return opened[c["i1"]] * torch.maximum(_smoothstep(0.02, wall, c["edge"]), same)

    cluster = _multiscale(res, [(4, 9, 0.6), (9, 22, 0.4)], gen)
    vug_l = _vugs(20, 74, 0.42, 0.22)
    vug_m = _vugs(52, 180, 0.40, 0.26)
    vug_s = _vugs(130, 330, 0.30, 0.34)
    vugs = torch.maximum(vug_l, torch.maximum(0.80 * vug_m, 0.55 * vug_s))

    # 3. Relief: differential erosion of soft beds + rimstone PDE micro-relief + open voids
    tr = simulate_travertine_rimstone_pde(res, sim_res=min(256, res), steps=44, gen=gen)
    grain = _multiscale(res, [(150, 190, 0.45), (380, 420, 0.55)], gen)
    h_mm = 3.0 * torch.tanh(0.8 * hard) + 0.75 * lam + 0.8 * tr["terrace_h"].clamp(-2.0, 2.0) + 0.45 * grain - 10.0 * vug_l - 5.5 * vug_m * (1.0 - vug_l) - 2.4 * vug_s
    src = _smoothstep(0.55, 1.5, _multiscale(res, [(26, 5, 0.6), (60, 8, 0.4)], gen))
    seep = simulate_dorsey_gravity_runoff(h_mm, src, steps=90, gravity_y=1.3, evap_rate=0.014, slope_steer=0.12, sim_res=min(256, res))
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.30, max_radius_mm=24.0)

    c_chalk = torch.tensor([0.66, 0.60, 0.49], device=DEVICE)
    c_warm  = torch.tensor([0.50, 0.40, 0.275], device=DEVICE)
    c_tan   = torch.tensor([0.34, 0.235, 0.135], device=DEVICE)
    c_umber = torch.tensor([0.165, 0.108, 0.062], device=DEVICE)
    t = tone + 0.40 * lam
    alb = torch.lerp(c_warm, c_chalk, _smoothstep(-0.5, 1.1, t)[..., None])
    alb = torch.lerp(alb, c_tan, (0.80 * _smoothstep(-0.5, -1.7, t))[..., None])
    alb = torch.lerp(alb, c_umber, (0.34 * _smoothstep(0.55, 1.25, seep * (0.8 + 0.25 * grain)))[..., None])
    alb = torch.lerp(alb, c_umber, (0.72 * vugs)[..., None])
    alb = (alb * (1.0 + 0.09 * grain[..., None]).clamp(0.75, 1.25) * (0.36 + 0.64 * ao[..., None])).clamp(0.022, 0.84)

    rough = (0.80 - 0.07 * torch.tanh(hard) + 0.10 * vugs + 0.05 * grain - 0.10 * seep.clamp(0.0, 1.0)).clamp(0.52, 0.96)
    _save_triplet(out_dir, "karst_travertine_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  karst_travertine_2k   {time.perf_counter()-t0:.2f}s (aperiodic CaCO3 bed stack, angular vugs & rain streaks)")


def gen_broadleaf_litter(out_dir: Path, res: int = 1024, seed: int = 1706):
    """Forest broadleaf litter: 3D gravity/contact settled veined, serrated, curled oak/maple/beech leaves + twigs."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    # Leaf lengths are 32-88 mm in the settling solver; a 560 mm patch gives each leaf enough texels to read as a leaf
    tile_mm = 560.0
    lit = deposit_botanical_litter_3d(res, tile_mm=tile_mm, n_leaves=620, gen=gen)
    h_raw, rough = lit["height_mm"], lit["roughness"]
    veins, cov = lit["veins"], lit["leaf_cov"]

    # Remove pile-scale mounding (it dominated the relief and read as gravel); keep leaf-scale curl, edges and veins
    sig = 24.0 * res / tile_mm
    # Slopes are bounded near 40 deg: a leaf resting on others leaves a gap, not a sheer wall. Curl and veins survive.
    h_mm = _limit_slope(h_raw, tile_mm, 0.85)
    h_mm = h_mm - _periodic_blur(h_mm, sig, sig)
    h_mm = h_mm + 7.0 * _multiscale(res, [(2, 2, 0.8), (3, 3, 0.5)], gen)  # gentle forest-floor unevenness (< 10 deg)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.45, hbao_strength=1.50, max_radius_mm=14.0)

    # Dry-leaf grade of the solver's damp humus palette: hue is kept, luminance follows a power curve so upper leaves
    # reach measured dry-litter reflectance (~0.15-0.35) while wet lower leaves and humus stay near 0.03
    alb0 = lit["albedo_lin"].clamp_min(1e-4)
    lum = (alb0 * torch.tensor([0.2126, 0.7152, 0.0722], device=DEVICE)).sum(-1, keepdim=True)
    chroma = (alb0 / lum).clamp(0.15, 3.0) ** 1.25
    # Senesced tissue has lost its chlorophyll: bound green and blue below red so nothing grades to live green or mauve
    cr, cg = chroma[..., 0], chroma[..., 1]
    cg = torch.minimum(torch.maximum(cg, 0.36 * cr), 0.60 * cr)
    chroma = torch.stack([cr, cg, torch.minimum(chroma[..., 2], 0.42 * cg)], dim=-1)
    chroma = chroma / (chroma * torch.tensor([0.2126, 0.7152, 0.0722], device=DEVICE)).sum(-1, keepdim=True)
    graded = chroma * 0.30 * (lum / 0.105) ** 1.75
    fine = _multiscale(res, [(120, 120, 0.5), (300, 300, 0.5)], gen)
    graded = graded * (1.0 + 0.10 * fine[..., None]) * (1.0 + 0.16 * (veins * cov)[..., None])
    alb = (graded * (0.12 + 0.88 * ao[..., None])).clamp(0.020, 0.80)

    top = _smoothstep(0.10, 0.24, graded.mean(-1))
    rough_cut = (torch.lerp(rough.clamp(0.74, 0.94), torch.full_like(rough, 0.52), top * cov) + 0.05 * fine).clamp(0.42, 0.96)
    _save_triplet(out_dir, "broadleaf_litter_2k", alb, normal, ao, rough_cut, torch.zeros_like(rough))
    print(f"  broadleaf_litter_2k   {time.perf_counter()-t0:.2f}s (620 settled veined/curled leaves, dry-leaf grade & HBAO)")


def gen_velvet_moss_carpet(out_dir: Path, res: int = 1024, seed: int = 1707):
    """Bryophyte moss carpet: muted dark earthy Sierra *Grimmia*/*Hypnum* olive-umber cushions + strong HBAO."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 480.0

    ms = simulate_odla_moss_carpet(res, tile_mm=tile_mm, n_shoots=2500, gen=gen)
    h_mm = ms["height_mm"] * 1.55 + 5.5 * ms["cushion"].pow(1.4)
    alb = ms["albedo_lin"]
    tips = ms["shoot_tip"]

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=2.05, max_radius_mm=30.0)
    # Desaturate & deepen to true earthy dark Sierra forest bryophyte reflectance (~0.025-0.08 linear, zero lawn green!)
    lum = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2])[..., None]
    earthy_tint = torch.tensor([0.74, 0.72, 0.56], device=DEVICE).view(1, 1, 3)
    alb_muted = torch.lerp(lum.expand_as(alb), alb, 0.58) * earthy_tint
    alb = (alb_muted * (0.16 + 0.84 * ao[..., None])).clamp(0.010, 0.42)
    rough = (0.90 - 0.24 * tips).clamp(0.62, 0.96)
    _save_triplet(out_dir, "velvet_moss_carpet_2k", alb, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    print(f"  velvet_moss_carpet_2k {time.perf_counter()-t0:.2f}s (muted dark earthy Sierra ODLA bryophyte cushions + strong HBAO)")


def generate_geology_physics_suite(out_dir: Path, res: int = 1024, seed: int = 1700) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_columnar_basalt(out_dir, res=res, seed=seed + 1)
    gen_pahoehoe_lava(out_dir, res=res, seed=seed + 2)
    gen_red_slickrock(out_dir, res=res, seed=seed + 3)
    gen_glacial_blue_ice(out_dir, res=res, seed=seed + 4)
    gen_karst_travertine(out_dir, res=res, seed=seed + 5)
    gen_broadleaf_litter(out_dir, res=res, seed=seed + 6)
    gen_velvet_moss_carpet(out_dir, res=res, seed=seed + 7)
    return [
        "columnar_basalt_2k",
        "pahoehoe_lava_2k",
        "red_slickrock_2k",
        "glacial_blue_ice_2k",
        "karst_travertine_2k",
        "broadleaf_litter_2k",
        "velvet_moss_carpet_2k",
    ]
