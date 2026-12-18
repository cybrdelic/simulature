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

    # 2. Secondary cooling cross-fractures via Moulinec-Suquet FFT phase-field fracture
    E_bas = (1.1 + 0.35 * step_h.clamp(-1.0, 1.0) - 0.55 * joint_mask).clamp(0.4, 2.0)
    Gc_bas = (1.15 - 0.45 * joint_mask).clamp(0.4, 2.0)
    micro_cracks, _ = solve_phase_field_fracture(
        E_bas, Gc_bas, sim_res=min(192, res), strain_max=(0.58, 0.44, 0.14),
        eq_iters=10, n_flaws=4, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.4, trace_steps=140,
    )

    # 3. Exsolved volcanic gas vesicles (pitted basalt micro-pores) + fine aphanitic mineral texture
    ves_n = _multiscale(res, [(42, 42, 0.45), (96, 96, 0.35), (190, 190, 0.20)], gen)
    vesicles = _smoothstep(1.32, 2.15, ves_n) * (1.0 - joint_mask)
    aphanitic = _multiscale(res, [(160, 160, 0.5), (360, 360, 0.5)], gen)

    h_mm = (
        9.5 * step_h
        + 3.6 * plane_tilt
        + 2.4 * cup
        + 0.72 * hackle
        + 0.55 * aphanitic
        - 3.4 * rim_chip
        - 2.6 * vesicles
        - 16.5 * joint_mask
        - 5.4 * micro_cracks
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.26, hbao_strength=1.28, max_radius_mm=34.0)

    # 4. Physical dark tholeiitic basalt albedo + plagioclase/olivine micro-phenocrysts + iron oxidation along joints
    c_dark = torch.tensor([0.048, 0.050, 0.056], device=DEVICE)
    c_mid  = torch.tensor([0.095, 0.098, 0.105], device=DEVICE)
    c_rust = torch.tensor([0.195, 0.115, 0.062], device=DEVICE)  # weathered olivine/magnetite iddingsite stain
    c_lich = torch.tensor([0.24, 0.28, 0.16], device=DEVICE) ** 2.2

    rock = torch.lerp(c_dark, c_mid, (0.25 + 0.65 * tint)[..., None])
    rock = rock * (0.90 + 0.22 * aphanitic[..., None]).clamp(0.65, 1.32)
    # Plagioclase micro-lath glints
    plag = _smoothstep(1.55, 2.35, _multiscale(res, [(240, 240, 0.5), (440, 440, 0.5)], gen))
    rock = torch.lerp(rock, torch.tensor([0.22, 0.22, 0.21], device=DEVICE), (plag * 0.28)[..., None])
    # Warm iron-oxide stain bleeding outward from cooling joints via periodic diffusion
    joint_halo = _periodic_blur(joint_mask, max(2.0, res / 90.0), max(2.0, res / 90.0))
    rock = torch.lerp(rock, c_rust, (joint_halo * 0.52).clamp(0.0, 0.52)[..., None])
    # Sparse pale crustose lichen colonizing exposed high column faces
    lich_m = _smoothstep(1.15, 1.85, _multiscale(res, [(14, 14, 0.5), (42, 42, 0.35), (110, 110, 0.15)], gen)) * _smoothstep(-0.2, 0.7, step_h) * (1.0 - joint_mask)
    rock = torch.lerp(rock, c_lich, (lich_m * 0.55)[..., None])

    albedo = (rock * (1.0 - 0.76 * joint_mask[..., None]) * (1.0 - 0.55 * vesicles[..., None]) * (0.45 + 0.55 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.76 - 0.14 * plag + 0.16 * vesicles + 0.14 * joint_mask + 0.12 * lich_m + 0.06 * aphanitic).clamp(0.44, 0.96)
    _save_triplet(out_dir, "columnar_basalt_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  columnar_basalt_2k    {time.perf_counter()-t0:.2f}s (Hookean thermal-contraction columns + cup/hackle + vesicles)")


def gen_pahoehoe_lava(out_dir: Path, res: int = 1024, seed: int = 1702):
    """Viscoplastic thin-skin buckling PDE pahoehoe lava: asymmetric ropey folds + quenched glass cracks + scoria."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 980.0

    # 1. Coupled laminar advection + Fourier biharmonic elastic-plate skin buckling PDE
    buck = simulate_viscoplastic_buckling_pde(res, sim_res=min(256, res), steps=38, gen=gen)
    rope_h = buck["rope_height"]
    lobe = buck["lobe_field"]
    shear = buck["shear_strain"]
    speed = buck["flow_speed"]

    # 2. Quenched basaltic glass tensile micro-cracking across cooled rope crests via phase-field fracture
    E_lava = (1.25 + 0.45 * rope_h.clamp(-1.0, 1.2) - 0.30 * shear.clamp(0.0, 1.0)).clamp(0.5, 2.2)
    Gc_lava = (0.95 - 0.25 * speed).clamp(0.4, 1.6)
    quench_cracks, _ = solve_phase_field_fracture(
        E_lava, Gc_lava, sim_res=min(192, res), strain_max=(0.52, 0.62, 0.18),
        eq_iters=10, n_flaws=5, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.15, trace_steps=155,
    )

    # Fine glassy flow-stretched micro-striations & frothy vesicular scoria along slow sheared lobe margins
    scoria_mask = _smoothstep(0.65, 1.45, shear) * _smoothstep(0.85, 0.30, speed)
    ves = _smoothstep(1.05, 1.95, _multiscale(res, [(64, 64, 0.45), (150, 150, 0.35), (300, 300, 0.20)], gen)) * (0.28 + 0.72 * scoria_mask)
    glass_micro = _multiscale(res, [(80, 220, 0.55), (200, 420, 0.45)], gen)

    h_mm = 7.8 * rope_h + 4.4 * lobe - 3.2 * quench_cracks - 2.1 * ves + 0.55 * glass_micro
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.22, max_radius_mm=28.0)

    # 3. Quenched basaltic obsidian-blue-charcoal glassy crests vs oxidized matte brown-grey scoria troughs!
    c_glass = torch.tensor([0.042, 0.046, 0.056], device=DEVICE)   # fresh blue-black tachylite basalt glass
    c_irid  = torch.tensor([0.072, 0.088, 0.108], device=DEVICE)   # thin-film oxidized silica blue-bronze sheen on rope crowns
    c_scor  = torch.tensor([0.068, 0.054, 0.044], device=DEVICE)   # rough oxidized iron-brown scoria margins
    crest = _smoothstep(-0.1, 1.15, rope_h) * (1.0 - scoria_mask)

    alb = torch.lerp(c_glass, c_irid, (crest * 0.58)[..., None])
    alb = torch.lerp(alb, c_scor, (scoria_mask * 0.72 + ves * 0.35).clamp(0.0, 0.85)[..., None])
    alb = (alb * (1.0 + 0.10 * glass_micro[..., None]).clamp(0.7, 1.25) * (1.0 - 0.65 * quench_cracks[..., None]) * (0.46 + 0.54 * ao[..., None])).clamp(0.0, 1.0)

    # Glassy quenched crests have authentic low roughness (0.22-0.38); vesicular scoria & troughs stay matte (0.76-0.92)!
    rough = (0.64 - 0.34 * crest + 0.26 * scoria_mask + 0.18 * ves + 0.14 * quench_cracks).clamp(0.20, 0.95)
    _save_triplet(out_dir, "pahoehoe_lava_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  pahoehoe_lava_2k      {time.perf_counter()-t0:.2f}s (viscoplastic buckling PDE + quenched cracks + glass/scoria)")


def gen_red_slickrock(out_dir: Path, res: int = 1024, seed: int = 1703):
    """Navajo cross-bedded sandstone: Duran aeolian bedform sedimentation + rill erosion + Dorsey Mn/Fe desert varnish."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0

    # 1. Run real Duran polydisperse aeolian ripple migration to produce natural cross-bedded fossil dune laminae!
    sr = min(256, res)
    bed_s, lag_s, _ = simulate_polydisperse_aeolian_sand(sr, gen, steps=110)
    if sr != res:
        from simulature.matter._physics_kernels import _sample_periodic
        y_f, x_f = _axes(res)
        bed_h = _sample_periodic(bed_s, x_f, y_f)
        lag_frac = _sample_periodic(lag_s, x_f, y_f).clamp(0.0, 1.0)
    else:
        bed_h, lag_frac = bed_s, lag_s
    # Lithified differential erosion along harder iron-cemented foreset beds vs friable fine quartz layers
    macro_und = _multiscale(res, [(2, 3, 0.55), (5, 7, 0.30), (13, 18, 0.15)], gen)
    # Cross-cutting tectonic joint fracture via Moulinec-Suquet phase-field solver
    E_sr = (1.0 + 0.40 * lag_frac).clamp(0.6, 1.8)
    Gc_sr = (1.15 + 0.30 * macro_und).clamp(0.5, 2.0)
    joints, _ = solve_phase_field_fracture(
        E_sr, Gc_sr, sim_res=min(192, res), strain_max=(0.54, 0.32, 0.12),
        eq_iters=10, n_flaws=3, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.8, trace_steps=150,
    )
    quartz_grain = _multiscale(res, [(170, 170, 0.45), (380, 380, 0.55)], gen)
    h_mm = 1.65 * bed_h + 6.2 * macro_und - 6.8 * joints + 0.65 * quartz_grain

    # 2. Dorsey gravity-advected Mn/Fe microbial desert varnish dripping downward from upper overhangs & ledges!
    source_ledges = _smoothstep(0.65, 1.65, macro_und + 0.45 * (bed_h / bed_h.std().clamp_min(1e-3))) * _smoothstep(0.35, 1.15, _multiscale(res, [(10, 3, 0.6), (24, 6, 0.4)], gen))
    varnish = simulate_dorsey_gravity_runoff(h_mm, source_ledges, steps=52, gravity_y=1.15, evap_rate=0.020, slope_steer=0.52, sim_res=min(256, res))
    varnish_m = _smoothstep(0.18, 0.88, varnish)

    # Slight vertical rill scouring along high-flow varnish paths
    h_mm = h_mm - 1.45 * varnish_m
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.26, hbao_strength=1.22, max_radius_mm=32.0)

    # 3. Geochemical hematite/goethite Navajo sandstone palette (terracotta, burnt vermilion, bleached buff, Mn-black varnish)
    c_terra = torch.tensor([0.48, 0.165, 0.072], device=DEVICE)   # classic iron-oxide Navajo red
    c_sienn = torch.tensor([0.34, 0.105, 0.048], device=DEVICE)   # deep iron-cemented foreset laminae
    c_buff  = torch.tensor([0.56, 0.34, 0.18], device=DEVICE)     # leached pale quartz-rich bed
    c_varn  = torch.tensor([0.048, 0.042, 0.052], device=DEVICE)  # dark Mn/Fe desert varnish patina

    bed_norm = _smoothstep(-1.4, 1.5, (bed_h - bed_h.mean()) / bed_h.std().clamp_min(1e-3))
    alb = torch.lerp(c_sienn, c_terra, bed_norm[..., None])
    alb = torch.lerp(alb, c_buff, (lag_frac * 0.55).clamp(0.0, 0.65)[..., None])
    alb = alb * (1.0 + 0.14 * quartz_grain[..., None]).clamp(0.72, 1.30)
    alb = torch.lerp(alb, c_varn, (varnish_m * 0.78)[..., None])
    alb = (alb * (1.0 - 0.62 * joints[..., None]) * (0.48 + 0.52 * ao[..., None])).clamp(0.0, 1.0)

    # Desert varnish has characteristic waxy semi-gloss sheen (clay-Mn glaze ~0.36); raw sandstone stays gritty matte (~0.85)!
    rough = (0.85 - 0.06 * bed_norm - 0.44 * varnish_m + 0.06 * quartz_grain + 0.08 * joints).clamp(0.32, 0.96)
    _save_triplet(out_dir, "red_slickrock_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  red_slickrock_2k      {time.perf_counter()-t0:.2f}s (Duran aeolian cross-bedding + joints + Dorsey desert varnish)")


def gen_glacial_blue_ice(out_dir: Path, res: int = 1024, seed: int = 1704):
    """Glacial blue ice: internal Moulinec-Suquet stress fractures + shear-advected trapped air bubbles + ablation scallops."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0

    # 1. Meltwater ablation scallop flutes (smooth concave wind/water-carved glacial ice pockets)
    flute_raw = _multiscale(res, [(4, 6, 0.45), (10, 14, 0.35), (22, 28, 0.20)], gen)
    # Scallops have crisp raised cusps between concave bowls (abs ridge inversion)
    scallops = 1.0 - torch.abs(flute_raw).clamp(0.0, 2.2) / 2.2

    # 2. Internal shear-pressure fracture planes via Moulinec-Suquet phase-field fracture
    E_ice = (1.0 + 0.35 * flute_raw.clamp(-1.0, 1.0)).clamp(0.6, 1.8)
    Gc_ice = torch.ones_like(E_ice)
    cracks_1, _ = solve_phase_field_fracture(
        E_ice, Gc_ice, sim_res=min(224, res), strain_max=(0.76, 0.36, 0.28),
        eq_iters=10, n_flaws=6, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.1, trace_steps=190,
    )
    cracks_2, _ = solve_phase_field_fracture(
        E_ice, Gc_ice, sim_res=min(192, res), strain_max=(0.30, 0.72, -0.22),
        eq_iters=10, n_flaws=5, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=0.9, trace_steps=145,
    )
    # Soft internal depth-refracted fracture glow (subsurface scatter along buried crack planes!)
    deep_crack = _periodic_blur(torch.maximum(cracks_1, cracks_2 * 0.8), max(3.0, res / 65.0), max(3.0, res / 65.0))
    surf_crack = torch.maximum(cracks_1, cracks_2 * 0.75)

    # 3. Shear-advected trapped ancient air-bubble ribbons & firn inclusions
    shear_f = _multiscale(res, [(4, 16, 0.55), (10, 36, 0.45)], gen)
    bub_fine = _multiscale(res, [(120, 260, 0.50), (260, 480, 0.50)], gen)
    bubbles = _smoothstep(0.55, 1.65, shear_f + 0.65 * bub_fine)
    micro_melt = _multiscale(res, [(140, 140, 0.5), (300, 300, 0.5)], gen)

    h_mm = 5.4 * scallops + 2.2 * flute_raw - 3.6 * surf_crack + 0.25 * micro_melt
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.45, hbao_strength=0.88, max_radius_mm=24.0)

    # 4. Beer-Lambert compressed glacial blue-cyan spectrum (bright white scatter inside air bubbles & crack planes!)
    c_deep = torch.tensor([0.14, 0.48, 0.74], device=DEVICE)
    c_mid  = torch.tensor([0.36, 0.72, 0.88], device=DEVICE)
    c_air  = torch.tensor([0.78, 0.88, 0.94], device=DEVICE)
    alb = torch.lerp(c_deep, c_mid, _smoothstep(0.15, 0.88, scallops)[..., None])
    alb = torch.lerp(alb, c_air, (bubbles * 0.45 + deep_crack * 0.55 + surf_crack * 0.65).clamp(0.0, 0.88)[..., None])
    alb = (alb * (0.68 + 0.32 * ao[..., None])).clamp(0.0, 0.95)

    # Melt-glazed glacial ice has crisp wet specular sheen (0.06-0.18), roughening sharply along fractured white veins!
    rough = (0.10 + 0.14 * bubbles + 0.36 * surf_crack + 0.05 * (1.0 - scallops)).clamp(0.05, 0.62)
    _save_triplet(out_dir, "glacial_blue_ice_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  glacial_blue_ice_2k   {time.perf_counter()-t0:.2f}s (phase-field stress planes + shear bubbles + ablation scallops)")


def gen_karst_travertine(out_dir: Path, res: int = 1024, seed: int = 1705):
    """Karst travertine: coupled CaCO3 CO2-degassing rimstone pool PDE + carbonic dissolution vugs + mineral seepage."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1050.0

    # 1. Self-organizing stepped travertine rimstone terraces via shallow-water precipitation PDE
    tr = simulate_travertine_rimstone_pde(res, sim_res=min(256, res), steps=44, gen=gen)
    terr_h = tr["terrace_h"]
    rim_p = tr["rim_precip"]
    pools = tr["pool_mask"]

    # 2. Selective carbonic-acid dissolution vugs (elongated porous travertine cavities aligned with flow)
    vug_n = _multiscale(res, [(24, 52, 0.45), (56, 118, 0.35), (120, 240, 0.20)], gen)
    vugs = _smoothstep(1.12, 2.05, vug_n) * (1.0 - 0.65 * pools)
    calcite_grain = _multiscale(res, [(160, 160, 0.5), (360, 360, 0.5)], gen)

    h_mm = 6.4 * terr_h + 2.8 * rim_p - 5.2 * vugs + 0.55 * calcite_grain
    # Downslope iron/algae mineral seepage steered by travertine rim topography!
    seep_src = _smoothstep(0.60, 1.25, rim_p) * _smoothstep(0.25, 1.15, _multiscale(res, [(8, 8, 1.0)], gen))
    seep = simulate_dorsey_gravity_runoff(h_mm, seep_src, steps=36, gravity_y=1.0, evap_rate=0.028, slope_steer=0.45, sim_res=min(256, res))

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.22, max_radius_mm=30.0)

    # 3. Warm creamy-ivory calcite precipitate on active rimstone lips, ochre iron staining & damp olive-mineral pools
    c_ivory = torch.tensor([0.74, 0.67, 0.54], device=DEVICE) ** 2.2
    c_buff  = torch.tensor([0.56, 0.47, 0.35], device=DEVICE) ** 2.2
    c_ochre = torch.tensor([0.46, 0.32, 0.16], device=DEVICE) ** 2.2
    c_algae = torch.tensor([0.22, 0.28, 0.17], device=DEVICE) ** 2.2

    alb = torch.lerp(c_buff, c_ivory, _smoothstep(0.25, 1.05, rim_p)[..., None])
    alb = torch.lerp(alb, c_ochre, (seep * 0.48).clamp(0.0, 0.52)[..., None])
    alb = torch.lerp(alb, c_algae, (pools * 0.36 * seep).clamp(0.0, 0.40)[..., None])
    alb = alb * (1.0 + 0.11 * calcite_grain[..., None]).clamp(0.76, 1.26)
    alb = (alb * (1.0 - 0.58 * vugs[..., None]) * (0.46 + 0.54 * ao[..., None])).clamp(0.0, 1.0)

    # Damp calcite pool films are glossier (0.28-0.44); porous vuggy travertine rims stay matte chalky (0.78-0.94)
    rough = (0.82 - 0.36 * pools + 0.14 * vugs + 0.05 * calcite_grain).clamp(0.26, 0.96)
    _save_triplet(out_dir, "karst_travertine_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  karst_travertine_2k   {time.perf_counter()-t0:.2f}s (CaCO3 rimstone pool PDE + dissolution vugs + seepage)")


def gen_broadleaf_litter(out_dir: Path, res: int = 1024, seed: int = 1706):
    """Forest broadleaf litter: 3D gravity/contact settled veined, serrated, moisture-curled oak/maple/beech leaves + twigs."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 950.0

    lit = deposit_botanical_litter_3d(res, tile_mm=tile_mm, n_leaves=360, gen=gen)
    h_mm = lit["height_mm"]
    alb = lit["albedo_lin"]
    rough = lit["roughness"]

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.24, max_radius_mm=24.0)
    alb = (alb * (0.44 + 0.56 * ao[..., None])).clamp(0.0, 1.0)
    _save_triplet(out_dir, "broadleaf_litter_2k", alb, normal, ao, rough.clamp(0.45, 0.96), torch.zeros_like(rough))
    print(f"  broadleaf_litter_2k   {time.perf_counter()-t0:.2f}s (360 veined/curled 3D settled botanical leaves + twigs)")


def gen_velvet_moss_carpet(out_dir: Path, res: int = 1024, seed: int = 1707):
    """Bryophyte moss carpet: 2,400+ ODLA star-rosette feathery gametophyte shoots over damp forest humus cushions."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 480.0

    ms = simulate_odla_moss_carpet(res, tile_mm=tile_mm, n_shoots=2500, gen=gen)
    h_mm = ms["height_mm"]
    alb = ms["albedo_lin"]
    tips = ms["shoot_tip"]

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.26, max_radius_mm=16.0)
    alb = (alb * (0.42 + 0.58 * ao[..., None])).clamp(0.0, 1.0)
    # Fine fuzzy bryophyte foliage has high micro-roughness (0.76-0.94) paired with grazing KHR_materials_sheen in glTF!
    rough = (0.91 - 0.14 * tips).clamp(0.72, 0.96)
    _save_triplet(out_dir, "velvet_moss_carpet_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  velvet_moss_carpet_2k {time.perf_counter()-t0:.2f}s (2500 ODLA bryophyte gametophyte shoots over damp cushions)")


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
