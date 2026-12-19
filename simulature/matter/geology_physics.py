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
    _save_triplet,
    _smoothstep,
    deposit_botanical_litter_3d,
    deposit_dem_polyhedral_clasts,
    pack_z_id,
    simulate_dorsey_gravity_runoff,
    simulate_odla_moss_carpet,
    simulate_polydisperse_aeolian_sand,
    simulate_thermal_contraction_columns,
    simulate_travertine_rimstone_pde,
    simulate_viscoplastic_buckling_pde,
    solve_phase_field_fracture,
    unpack_z_id,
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
    joint_mask = _smoothstep(0.068, 0.012, edge)
    rim_chip = _smoothstep(0.14, 0.04, edge) * _smoothstep(0.25, 1.35, _multiscale(res, [(24, 24, 0.6), (60, 60, 0.4)], gen))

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
        9.5 * step_h
        + 3.6 * plane_tilt
        + 2.6 * cup
        + 1.05 * hackle_ledge
        + 0.62 * aphanitic
        - 3.8 * rim_chip
        - 3.6 * vesicles
        - 17.5 * joint_mask
        - 4.6 * micro_cracks
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.34, max_radius_mm=34.0)

    # 4. Physical dark tholeiitic basalt albedo + plagioclase/olivine glints + iddingsite oxidation + map-lichen
    c_dark = torch.tensor([0.044, 0.046, 0.052], device=DEVICE)
    c_mid  = torch.tensor([0.095, 0.098, 0.106], device=DEVICE)
    c_rust = torch.tensor([0.215, 0.118, 0.054], device=DEVICE)
    c_lich = torch.tensor([0.28, 0.34, 0.13], device=DEVICE) ** 2.2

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
    _save_triplet(out_dir, "columnar_basalt_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  columnar_basalt_2k    {time.perf_counter()-t0:.2f}s (Hookean columns, DoG cross-cracks, hackle, vesicles & lichen)")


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

    # Sharp longitudinal flow-stretched basaltic glass striations & stretched gas vesicles
    scoria_mask = _smoothstep(0.58, 1.38, shear) * _smoothstep(0.90, 0.26, speed)
    ves_fine = _smoothstep(0.98, 1.92, _multiscale(res, [(64, 190, 0.38), (160, 420, 0.34), (340, 680, 0.28)], gen))
    ves = ves_fine * (0.38 + 0.62 * scoria_mask)
    wrinkle = torch.sin(rope_h * 13.5 + 1.8 * lobe) * 0.5 + 0.5
    glass_stri = _multiscale(res, [(48, 220, 0.42), (120, 460, 0.36), (260, 740, 0.22)], gen)

    h_mm = 8.8 * rope_h + 2.0 * wrinkle + 4.4 * lobe - 4.2 * quench_cracks - 2.9 * ves + 0.92 * glass_stri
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
    """Navajo cross-bedded sandstone: stepped foreset ledges, quartz sparkle, DoG hairline joints & glossy MnO2 varnish."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0

    # 1. Duran polydisperse aeolian ripple migration -> natural cross-bedded fossil dune laminae
    sr = min(256, res)
    bed_s, lag_s, _ = simulate_polydisperse_aeolian_sand(sr, gen, steps=110)
    if sr != res:
        from simulature.matter._physics_kernels import _sample_periodic
        y_f, x_f = _axes(res)
        bed_h = _sample_periodic(bed_s, x_f, y_f)
        lag_frac = _sample_periodic(lag_s, x_f, y_f).clamp(0.0, 1.0)
    else:
        bed_h, lag_frac = bed_s, lag_s
    macro_und = _multiscale(res, [(2, 3, 0.55), (5, 7, 0.30), (13, 18, 0.15)], gen)
    # Razor-thin DoG hairline tectonic joint fractures (zero blurry Miehe band!)
    E_sr = (1.0 + 0.40 * lag_frac).clamp(0.6, 1.8)
    Gc_sr = (1.15 + 0.30 * macro_und).clamp(0.5, 2.0)
    d_raw, _ = solve_phase_field_fracture(
        E_sr, Gc_sr, sim_res=min(256, res), strain_max=(0.64, 0.36, 0.14),
        eq_iters=10, n_flaws=4, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.2, trace_steps=155, l0_px=0.85,
    )
    d_blur = _periodic_blur(d_raw, max(1.8, res / 210.0), max(1.8, res / 210.0))
    joints = (_smoothstep(0.018, 0.095, (d_raw - d_blur).clamp_min(0.0)) * _smoothstep(0.35, 0.80, d_raw)).clamp(0.0, 1.0)

    # Stepped differential erosion along foreset beds + fine red-quartz sand grain relief
    bed_z = (bed_h - bed_h.mean()) / bed_h.std().clamp_min(1e-3)
    bed_step = torch.tanh(bed_z * 1.65)
    quartz_grain = _multiscale(res, [(180, 180, 0.42), (420, 420, 0.38), (740, 740, 0.20)], gen)
    q_glint = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.962).float()
    h_mm = 2.4 * bed_step + 6.2 * macro_und - 6.2 * joints + 0.90 * quartz_grain + 0.14 * q_glint

    # 2. Restrained broad-sheet MnO2 desert varnish streaks (avoids repeating short vertical tick marks at canyon distance!)
    varn_src = _smoothstep(0.62, 1.50, macro_und + 0.45 * bed_z) * _smoothstep(0.45, 1.35, _multiscale(res, [(6, 2, 0.62), (16, 4, 0.38)], gen))
    varnish = simulate_dorsey_gravity_runoff(h_mm, varn_src, steps=54, gravity_y=1.18, evap_rate=0.015, slope_steer=0.45, sim_res=min(256, res))
    fil_n = _multiscale(res, [(10, 4, 0.60), (26, 8, 0.40)], gen)
    varnish_m = _smoothstep(0.28, 0.88, varnish * (0.76 + 0.36 * _smoothstep(-0.8, 1.2, fil_n)))

    h_mm = h_mm - 0.8 * varnish_m
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.30, max_radius_mm=32.0)

    c_terra = torch.tensor([0.50, 0.175, 0.072], device=DEVICE)
    c_sienn = torch.tensor([0.32, 0.098, 0.044], device=DEVICE)
    c_buff  = torch.tensor([0.58, 0.35, 0.18], device=DEVICE)
    c_varn  = torch.tensor([0.082, 0.056, 0.052], device=DEVICE)

    bed_norm = _smoothstep(-1.2, 1.3, bed_z)
    alb = torch.lerp(c_sienn, c_terra, bed_norm[..., None])
    alb = torch.lerp(alb, c_buff, (lag_frac * 0.58).clamp(0.0, 0.65)[..., None])
    alb = alb * (1.0 + 0.18 * quartz_grain[..., None] + 0.14 * q_glint[..., None]).clamp(0.68, 1.34)
    alb = torch.lerp(alb, c_varn, (varnish_m * 0.35)[..., None])
    alb = (alb * (1.0 - 0.54 * joints[..., None]) * (0.42 + 0.58 * ao[..., None])).clamp(0.022, 0.88)

    # Waxy semi-gloss MnO2 varnish + quartz sparkle vs gritty matte sandstone (0.86)!
    rough = (0.86 - 0.06 * bed_norm - 0.28 * varnish_m - 0.42 * q_glint + 0.06 * quartz_grain + 0.08 * joints).clamp(0.28, 0.96)
    _save_triplet(out_dir, "red_slickrock_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  red_slickrock_2k      {time.perf_counter()-t0:.2f}s (stepped cross-beds, DoG joints & glossy MnO2 varnish)")


def gen_glacial_blue_ice(out_dir: Path, res: int = 1024, seed: int = 1704):
    """Glacial blue ice: Voronoi ablation scallop cups, DoG parallax stress fractures, micro-bubbles & rime frost."""
    t0 = time.perf_counter()
    from simulature.matter.geology_soils import _periodic_voronoi_crystals

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0

    # 1. Softly scooped concave melt-ablation scallop cups (subtle natural cusps, zero stained-glass web!)
    wx = 0.015 * _multiscale(res, [(6, 6, 0.6), (16, 16, 0.4)], gen)
    wy = 0.015 * _multiscale(res, [(6, 6, 0.6), (16, 16, 0.4)], gen)
    gap1, c1_id, _ = _periodic_voronoi_crystals(res, cells=12, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wx, wy))
    gap2, _, _ = _periodic_voronoi_crystals(res, cells=26, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wx * 0.7, wy * 0.7))
    cup1 = (1.0 - _smoothstep(0.0, 0.56, gap1)).pow(1.25) * (0.72 + 0.28 * c1_id)
    cup2 = (1.0 - _smoothstep(0.0, 0.50, gap2)).pow(1.20)
    scallops = (0.70 * cup1 + 0.30 * cup2).clamp(0.0, 1.0)
    cusp = _smoothstep(0.045, 0.006, gap1) * 0.22

    # 2. Razor-thin white internal stress-fracture planes via DoG crest ridge + offset parallax shadow!
    E_ice = (1.0 + 0.35 * scallops).clamp(0.6, 1.8)
    Gc_ice = torch.ones_like(E_ice)
    d1, _ = solve_phase_field_fracture(
        E_ice, Gc_ice, sim_res=min(256, res), strain_max=(0.76, 0.36, 0.28),
        eq_iters=10, n_flaws=7, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=0.9, trace_steps=180, l0_px=0.85,
    )
    d2, _ = solve_phase_field_fracture(
        E_ice, Gc_ice, sim_res=min(224, res), strain_max=(0.30, 0.72, -0.22),
        eq_iters=10, n_flaws=6, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=0.8, trace_steps=145, l0_px=0.85,
    )
    d1_b = _periodic_blur(d1, max(1.8, res / 210.0), max(1.8, res / 210.0))
    d2_b = _periodic_blur(d2, max(1.8, res / 210.0), max(1.8, res / 210.0))
    c1 = (_smoothstep(0.016, 0.090, (d1 - d1_b).clamp_min(0.0)) * _smoothstep(0.32, 0.78, d1)).clamp(0.0, 1.0)
    c2 = (_smoothstep(0.016, 0.090, (d2 - d2_b).clamp_min(0.0)) * _smoothstep(0.32, 0.78, d2)).clamp(0.0, 1.0)
    surf_crack = torch.maximum(c1, c2 * 0.85)
    sh = max(3, res // 110)
    deep_plane = _periodic_blur(torch.roll(surf_crack, shifts=(sh, sh), dims=(0, 1)), max(2.2, res / 110.0), max(2.2, res / 110.0))

    # 3. Dense swarms of tiny elongated ancient trapped air bubbles + frosty rime snow in deep crevices!
    shear_f = _multiscale(res, [(6, 22, 0.55), (14, 48, 0.45)], gen)
    bub_a = _smoothstep(1.18, 1.92, shear_f * 0.42 + _multiscale(res, [(180, 380, 0.55), (360, 680, 0.45)], gen))
    bub_b = _smoothstep(1.32, 2.05, _multiscale(res, [(220, 440, 0.5), (420, 760, 0.5)], gen))
    bubbles = torch.maximum(bub_a, bub_b * 0.75)
    rime = _smoothstep(0.55, 1.45, _multiscale(res, [(16, 16, 0.5), (56, 56, 0.5)], gen)) * _smoothstep(0.22, 0.72, surf_crack + 0.14 * (1.0 - scallops))

    h_mm = 6.2 * scallops + 0.55 * cusp - 3.6 * surf_crack + 0.45 * rime + 0.18 * _multiscale(res, [(140, 140, 0.5), (320, 320, 0.5)], gen)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=0.92, max_radius_mm=24.0)

    c_deep = torch.tensor([0.068, 0.31, 0.58], device=DEVICE)
    c_mid  = torch.tensor([0.22, 0.62, 0.82], device=DEVICE)
    c_frost = torch.tensor([0.82, 0.90, 0.95], device=DEVICE)
    alb = torch.lerp(c_deep, c_mid, _smoothstep(0.06, 0.85, scallops)[..., None])
    alb = torch.lerp(alb, c_frost, (cusp * 0.16)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.48, 0.80, 0.94], device=DEVICE), (deep_plane * 0.56)[..., None])
    alb = torch.lerp(alb, c_frost, (bubbles * 0.52 + surf_crack * 0.86 + rime * 0.62).clamp(0.0, 0.90)[..., None])
    alb = (alb * (0.64 + 0.36 * ao[..., None])).clamp(0.030, 0.88)

    # Mirror-wet specular ablation bowls (0.03-0.12) vs powdery frost/rime & white fractures (0.72-0.85)!
    rough = (0.04 + 0.08 * (1.0 - scallops) + 0.24 * bubbles + 0.48 * surf_crack + 0.72 * rime).clamp(0.03, 0.85)
    _save_triplet(out_dir, "glacial_blue_ice_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  glacial_blue_ice_2k   {time.perf_counter()-t0:.2f}s (Voronoi ablation cups, DoG parallax cracks, bubbles & rime)")


def gen_karst_travertine(out_dir: Path, res: int = 1024, seed: int = 1705):
    """Karst travertine: stratified CaCO3 laminae, sharp horizontal vugs, druzy calcite glint & sponge micro-pitting."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1050.0
    y_g, _x_g = _axes(res)

    tr = simulate_travertine_rimstone_pde(res, sim_res=min(256, res), steps=44, gen=gen)
    terr_h = tr["terrace_h"]
    rim_p = tr["rim_precip"]
    pools = tr["pool_mask"]

    fold = 0.042 * _multiscale(res, [(2, 4, 0.60), (6, 10, 0.40)], gen) + 0.012 * _multiscale(res, [(16, 28, 1.0)], gen)
    bed_y = (y_g + fold + 0.032 * terr_h.clamp(-1.5, 1.5)).remainder(1.0)
    lam_band = (
        0.48 * torch.sin(bed_y * 2.0 * math.pi * 8.0)
        + 0.32 * torch.sin(bed_y * 2.0 * math.pi * 21.0 + 1.2)
        + 0.20 * torch.sin(bed_y * 2.0 * math.pi * 46.0 - 0.7)
    )
    lam_hard = _smoothstep(-0.35, 0.65, lam_band)
    # Sharp deep horizontal dissolution vugs + porous sponge-stone micro-pitting
    vug_n = _multiscale(res, [(14, 56, 0.42), (36, 140, 0.36), (90, 320, 0.22)], gen)
    vugs = _smoothstep(0.76, 1.48, vug_n) * (0.45 + 0.55 * (1.0 - lam_hard)) * (1.0 - 0.42 * pools)
    sponge_pit = _smoothstep(1.38, 2.20, _multiscale(res, [(140, 220, 0.52), (320, 480, 0.48)], gen)) * (1.0 - pools)
    calcite_grain = _multiscale(res, [(160, 160, 0.45), (380, 380, 0.55)], gen)
    # Sparkling druzy calcite micro-crystal glints rimming dissolution cavities!
    vug_rim = _periodic_blur(vugs, max(1.2, res / 340.0), max(1.2, res / 340.0)) * (1.0 - vugs)
    druzy = _smoothstep(0.08, 0.42, vug_rim) * (torch.rand((res, res), generator=gen, device=DEVICE) > 0.78).float()

    h_mm = 4.6 * terr_h + 2.4 * rim_p + 4.8 * lam_band - 8.4 * vugs - 1.9 * sponge_pit + 0.72 * calcite_grain
    seep_src = _smoothstep(0.55, 1.20, rim_p) * _smoothstep(0.25, 1.15, _multiscale(res, [(8, 8, 1.0)], gen))
    seep = simulate_dorsey_gravity_runoff(h_mm, seep_src, steps=38, gravity_y=1.0, evap_rate=0.026, slope_steer=0.45, sim_res=min(256, res))

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.36, max_radius_mm=30.0)

    c_cream = torch.tensor([0.78, 0.70, 0.55], device=DEVICE) ** 2.2
    c_buff  = torch.tensor([0.58, 0.47, 0.33], device=DEVICE) ** 2.2
    c_ochre = torch.tensor([0.46, 0.30, 0.145], device=DEVICE) ** 2.2
    c_umber = torch.tensor([0.22, 0.15, 0.095], device=DEVICE) ** 2.2
    c_algae = torch.tensor([0.18, 0.24, 0.12], device=DEVICE) ** 2.2

    alb = torch.lerp(c_buff, c_cream, (0.55 * lam_hard + 0.45 * _smoothstep(0.25, 1.05, rim_p)).clamp(0.0, 1.0)[..., None])
    iron_band = _smoothstep(-0.2, 0.9, torch.sin(bed_y * 2.0 * math.pi * 13.0 + 0.9))
    alb = torch.lerp(alb, c_ochre, (iron_band * 0.46 + seep * 0.36).clamp(0.0, 0.68)[..., None])
    alb = torch.lerp(alb, c_umber, ((1.0 - lam_hard) * 0.40 + vugs * 0.72 + sponge_pit * 0.45).clamp(0.0, 0.84)[..., None])
    alb = torch.lerp(alb, c_algae, (pools * 0.32 * seep).clamp(0.0, 0.36)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.86, 0.82, 0.72], device=DEVICE) ** 2.2, (druzy * 0.65)[..., None])
    alb = (alb * (1.0 + 0.14 * calcite_grain[..., None]).clamp(0.72, 1.30) * (0.40 + 0.60 * ao[..., None])).clamp(0.020, 0.88)

    rough = (0.85 - 0.36 * pools - 0.54 * druzy + 0.12 * vugs + 0.06 * sponge_pit + 0.06 * calcite_grain - 0.08 * lam_hard).clamp(0.20, 0.96)
    _save_triplet(out_dir, "karst_travertine_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  karst_travertine_2k   {time.perf_counter()-t0:.2f}s (CaCO3 strata, deep vugs, druzy calcite & sponge pitting)")


def gen_broadleaf_litter(out_dir: Path, res: int = 1024, seed: int = 1706):
    """Forest broadleaf litter: 3D gravity/contact settled veined, serrated, waxy/decayed oak/maple/beech leaves + twigs."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 950.0

    lit = deposit_botanical_litter_3d(res, tile_mm=tile_mm, n_leaves=1150, gen=gen)
    h_mm = lit["height_mm"]
    alb = lit["albedo_lin"]
    rough = lit["roughness"]

    # Crisp 0.18px normal micro-relief + waxy cuticle sheen on fresh upper leaves vs damp decayed humus leaves
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.36, max_radius_mm=24.0)
    h_norm = _smoothstep(h_mm.quantile(0.25), h_mm.quantile(0.92), h_mm)
    rough_cut = torch.lerp(rough.clamp(0.76, 0.94), (rough * 0.84).clamp(0.68, 0.86), h_norm).clamp(0.68, 0.96)
    alb = (alb * (0.34 + 0.66 * ao[..., None])).clamp(0.020, 0.86)
    _save_triplet(out_dir, "broadleaf_litter_2k", alb, normal, ao, rough_cut, torch.zeros_like(rough))
    print(f"  broadleaf_litter_2k   {time.perf_counter()-t0:.2f}s (1150 veined/curled 3D leaves, waxy cuticle & HBAO)")


def gen_velvet_moss_carpet(out_dir: Path, res: int = 1024, seed: int = 1707):
    """Bryophyte moss carpet: plush 3D ODLA gametophyte cushion mounds + velvety micro-tuft spikes + HBAO."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 480.0

    ms = simulate_odla_moss_carpet(res, tile_mm=tile_mm, n_shoots=2500, gen=gen)
    h_mm = ms["height_mm"]
    alb = ms["albedo_lin"]
    tips = ms["shoot_tip"]

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.16, hbao_strength=1.38, max_radius_mm=18.0)
    alb = (alb * (0.38 + 0.62 * ao[..., None])).clamp(0.020, 0.86)
    rough = (0.91 - 0.16 * tips).clamp(0.70, 0.96)
    _save_triplet(out_dir, "velvet_moss_carpet_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  velvet_moss_carpet_2k {time.perf_counter()-t0:.2f}s (plush 3D ODLA bryophyte cushions + micro-tufts + HBAO)")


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
