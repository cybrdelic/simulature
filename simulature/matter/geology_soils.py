"""First-Principles GPU Geology & Soil Material Physics Simulators (CUDA).

Synthesizes 6 physically simulated, strictly toroidal (zero-seam) PBR surface packs:
  1. `gen_sierra_granite`     — Voronoi polymineralic crystal interlocking (quartz/feldspar/biotite) + exfoliation & lichen
  2. `gen_coastal_sandstone`  — Stratified sedimentary bedding + differential salt/wind erosion + Liesegang iron banding
  3. `gen_river_cobbles`      — 3D DEM Bloore-Domokos fluvial-rounded cobbles in wet river sand bedload
  4. `gen_forest_duff`        — Multi-layer GPU fallen pine needles, woody twigs & decomposed dark humus litter
  5. `gen_mudflat_clay`       — Coupled shrinkage phase-field desiccation mud-crack curling plates
  6. `gen_alpine_snow_crust`  — Aeolian sastrugi snow ripples + ice-crystal micro-facet glint + physically bounded albedo
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from simulature.matter._dem_clasts import deposit_dem_polyhedral_clasts, pack_z_id, unpack_z_id
from simulature.matter._viscoplastic import solve_phase_field_fracture
from simulature.matter.architectural import (
    DEVICE,
    _axes,
    _height_to_normal_hbao,
    _multiscale,
    _periodic_blur,
    _save_triplet,
    _smoothstep,
)
from simulature.mechanics.fracture_wear import simulate_anisotropic_fracture


def _periodic_voronoi_crystals(
    res: int, cells: int, jitter: float, gen: torch.Generator, device: torch.device,
    warp_xy: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly periodic Voronoi mineral crystal tessellation -> `(edge_gap, cell_id_norm, cell_rand2)`."""
    px = torch.rand((cells, cells), generator=gen, device=device) * jitter + 0.5 * (1.0 - jitter)
    py = torch.rand((cells, cells), generator=gen, device=device) * jitter + 0.5 * (1.0 - jitter)
    t1 = torch.rand((cells, cells), generator=gen, device=device)
    t2 = torch.rand((cells, cells), generator=gen, device=device)
    y_g, x_g = _axes(res)
    if warp_xy is not None:
        x_w = (x_g + warp_xy[0]).remainder(1.0)
        y_w = (y_g + warp_xy[1]).remainder(1.0)
    else:
        x_w, y_w = x_g, y_g
    u = (x_w * cells + 0.5).remainder(float(cells))
    v = (y_w * cells + 0.5).remainder(float(cells))
    iu, iv = u.floor().long(), v.floor().long()
    fu, fv = u - iu.float(), v - iv.float()
    f1 = torch.full((res, res), 1e9, device=device)
    f2 = torch.full((res, res), 1e9, device=device)
    cid1 = torch.zeros((res, res), device=device)
    cid2 = torch.zeros((res, res), device=device)
    for dy in (-1, 0, 1):
        nv = (iv + dy) % cells
        for dx in (-1, 0, 1):
            nu = (iu + dx) % cells
            rx = dx + px[nv, nu] - fu
            ry = dy + py[nv, nu] - fv
            d = torch.sqrt(rx * rx + ry * ry + 1e-8)
            better = d < f1
            f2 = torch.where(better, f1, torch.minimum(f2, d))
            f1 = torch.where(better, d, f1)
            cid1 = torch.where(better, t1[nv, nu], cid1)
            cid2 = torch.where(better, t2[nv, nu], cid2)
    return (f2 - f1).clamp(0.0, 1.5), cid1, cid2


def gen_sierra_granite(out_dir: Path, res: int = 1024, seed: int = 1101):
    """Sierra Nevada fractured porphyritic granodiorite: angular Voronoi spall facets, organic joint fractures, mineral weathering, lichen & sparkling crystals."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 780.0

    # 1. Macro exfoliation sheeting terraces + broad geological mineral weathering clouds
    macro = _multiscale(res, [(2, 2, 0.44), (5, 5, 0.34), (11, 11, 0.22)], gen)
    sheeting = _multiscale(res, [(3, 2, 0.50), (8, 6, 0.32), (19, 14, 0.18)], gen)
    exfol_step = 0.62 * torch.tanh(sheeting * 2.6) + 0.38 * torch.tanh(_multiscale(res, [(7, 5, 0.55), (17, 13, 0.45)], gen) * 2.2)

    # 2. Meso angular spall-cleavage facets (Voronoi polyhedral fracture blocks -> ZERO regular grid lines!)
    y_g, x_g = _axes(res)
    wx_m = 0.022 * _multiscale(res, [(6, 6, 0.50), (16, 16, 0.32), (38, 38, 0.18)], gen)
    wy_m = 0.022 * _multiscale(res, [(6, 6, 0.50), (16, 16, 0.32), (38, 38, 0.18)], gen)
    gap_sp0, sp0_id, sp0_ori = _periodic_voronoi_crystals(res, cells=7, jitter=0.92, gen=gen, device=DEVICE, warp_xy=(wx_m * 1.4, wy_m * 1.4))
    gap_sp1, sp1_id, sp1_ori = _periodic_voronoi_crystals(res, cells=18, jitter=0.90, gen=gen, device=DEVICE, warp_xy=(wx_m, wy_m))
    gap_sp2, sp2_id, sp2_ori = _periodic_voronoi_crystals(res, cells=44, jitter=0.90, gen=gen, device=DEVICE, warp_xy=(wx_m * 0.65, -wy_m * 0.65))

    # Organic branching granite fracture fissures strictly along warped macro Voronoi joint boundaries!
    joint_crack = (
        (1.0 - _smoothstep(0.0, 0.030, gap_sp0)) * _smoothstep(-0.20, 0.75, macro + 0.4 * sheeting)
        + 0.58 * (1.0 - _smoothstep(0.0, 0.026, gap_sp1)) * _smoothstep(0.15, 0.95, -macro + 0.35 * sheeting)
    ).clamp(0.0, 1.0)

    # Distinct tilted angular fracture planes + stepped spall ledges (survives Vulkan RT mipmapping!)
    spall_tilt = (
        (sp1_ori - 0.5) * torch.sin((x_g * 18.0 + sp1_id * 6.283))
        + (sp2_ori - 0.5) * torch.cos((y_g * 44.0 + sp2_id * 6.283)) * 0.55
    )
    spall_terrace = (
        5.8 * (sp0_id - 0.5) * _smoothstep(0.01, 0.10, gap_sp0)
        + 4.4 * (sp1_id - 0.5) * _smoothstep(0.01, 0.14, gap_sp1)
        + 2.6 * (sp2_id - 0.5) * _smoothstep(0.01, 0.16, gap_sp2)
        + 2.6 * spall_tilt
    )
    spall_edge_groove = (1.0 - _smoothstep(0.0, 0.055, gap_sp1)) * 0.62 + (1.0 - _smoothstep(0.0, 0.070, gap_sp2)) * 0.38

    # 3. Resolved Yosemite porphyritic granodiorite crystals (2.2-6.0 mm feldspar/quartz/biotite -> crisp at macro & mid-range!)
    wx_g = 0.0028 * _multiscale(res, [(48, 48, 0.55), (120, 120, 0.45)], gen)
    wy_g = 0.0028 * _multiscale(res, [(48, 48, 0.55), (120, 120, 0.45)], gen)
    gap_p, min_p, orient_p = _periodic_voronoi_crystals(res, cells=120, jitter=0.92, gen=gen, device=DEVICE, warp_xy=(wx_g, wy_g))
    gap_c, min_c, orient_c = _periodic_voronoi_crystals(res, cells=220, jitter=0.92, gen=gen, device=DEVICE, warp_xy=(wx_g * 0.8, wy_g * 0.8))
    gap_f, min_f, orient_f = _periodic_voronoi_crystals(res, cells=380, jitter=0.93, gen=gen, device=DEVICE, warp_xy=(wx_g * 0.5, wy_g * 0.5))
    micro_grain = _multiscale(res, [(160, 160, 0.40), (360, 360, 0.36), (720, 720, 0.24)], gen)
    cleavage = _multiscale(res, [(75, 200, 0.52), (200, 95, 0.48)], gen)
    fine_biotite_var = _smoothstep(0.55, 1.50, _multiscale(res, [(96, 96, 0.55), (220, 220, 0.45)], gen))

    use_pheno = (min_p > 0.74) | ((min_p < 0.13) & (fine_biotite_var > 0.35))
    min_id = torch.where(use_pheno, min_p, torch.where(gap_c < 0.28, min_f, min_c))
    min_ori = torch.where(use_pheno, orient_p, torch.where(gap_c < 0.28, orient_f, orient_c))
    gap_eff = torch.where(use_pheno, gap_p, gap_c)

    is_biotite = (min_id < 0.145) | ((min_id < 0.185) & (fine_biotite_var > 0.58))
    is_plag = (~is_biotite) & (min_id < 0.40)
    is_feld = (~is_biotite) & (min_id >= 0.40) & (min_id < 0.70)
    is_quartz = (~is_biotite) & (min_id >= 0.70)

    feld_pit = _smoothstep(1.30, 2.15, micro_grain) * (is_feld.float() + 0.4 * is_biotite.float())
    weather_pit = _smoothstep(1.40, 2.25, -_multiscale(res, [(64, 64, 0.52), (160, 160, 0.48)], gen))
    crystal_h = 1.45 * (min_ori - 0.5) + 0.58 * _smoothstep(0.0, 0.18, gap_eff) + 0.48 * cleavage - 0.85 * is_biotite.float() - 0.90 * feld_pit

    h_mm = (
        9.0 * macro
        + 12.5 * exfol_step
        + spall_terrace * 1.55
        - 3.8 * spall_edge_groove
        - 13.0 * joint_crack
        + 2.8 * crystal_h
        - 3.4 * weather_pit
        + 1.15 * micro_grain
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.14, hbao_strength=1.95, max_radius_mm=40.0)

    # Muted authentic weathered Yosemite granodiorite mineral palette (USGS linear reflectance ~0.16-0.30;
    # ~20% natural weathered crystal-to-crystal contrast — ZERO 90% black-and-white TV static!)
    c_quartz = torch.tensor([0.59, 0.575, 0.540], device=DEVICE) ** 2.2
    c_feld = torch.tensor([0.54, 0.515, 0.468], device=DEVICE) ** 2.2
    c_plag = torch.tensor([0.44, 0.435, 0.420], device=DEVICE) ** 2.2
    c_biotite = torch.tensor([0.23, 0.222, 0.212], device=DEVICE) ** 2.2
    c_ochre = torch.tensor([0.46, 0.365, 0.255], device=DEVICE) ** 2.2
    c_lichen = torch.tensor([0.44, 0.455, 0.365], device=DEVICE) ** 2.2
    c_crack = torch.tensor([0.125, 0.115, 0.102], device=DEVICE) ** 2.2

    stone = torch.where(
        is_biotite[..., None], c_biotite,
        torch.where(is_plag[..., None], c_plag, torch.where(is_feld[..., None], c_feld, c_quartz)),
    ) * (0.90 + 0.18 * min_ori[..., None] + 0.08 * cleavage[..., None] * is_quartz.float()[..., None]) * (1.0 + 0.08 * micro_grain[..., None] - 0.14 * feld_pit[..., None] - 0.14 * weather_pit[..., None]).clamp(0.72, 1.18)

    # Broad multi-decimeter weathered mineral clouds, warm dusty ochre oxidation & faint pale aplite veins
    fresh_spall = _smoothstep(0.32, 0.85, sp0_id * 0.55 + sp1_id * 0.45)
    ochre_stain = _smoothstep(0.05, 1.10, macro * 0.68 - sheeting * 0.42) * (1.0 - 0.55 * fresh_spall)
    stone = torch.lerp(stone, c_ochre, (ochre_stain * 0.42)[..., None])
    q_vein = (1.0 - _smoothstep(0.0, 0.022, gap_sp0)) * _smoothstep(0.40, 0.95, sp0_ori) * (1.0 - joint_crack)
    stone = torch.lerp(stone, c_quartz * 1.12, (q_vein * 0.36)[..., None])
    lich_n = _multiscale(res, [(7, 7, 0.52), (19, 19, 0.48)], gen)
    lich_m = _smoothstep(0.95, 1.48, lich_n) * (1.0 - joint_crack) * (1.0 - 0.65 * fresh_spall)
    stone = torch.lerp(stone, c_lichen, (lich_m * 0.44)[..., None])
    stone = torch.lerp(stone, c_crack, (joint_crack * 0.72 + spall_edge_groove * 0.16).clamp(0.0, 0.78)[..., None])

    patina_var = (0.80 + 0.36 * _smoothstep(-1.1, 1.1, macro * 0.55 + (sp0_id - 0.5) * 0.85 + (sp1_id - 0.5) * 0.40))[..., None]
    albedo = (stone * patina_var * (0.30 + 0.70 * ao[..., None])).clamp(0.015, 0.65)

    # Subtle natural crystal micro-glint (0.32-0.94, weathered feldspar stays dry & matte, never metallic disco sparkle!)
    mica_glint = is_biotite.float() * (min_ori > 0.58).float()
    qtz_glint = is_quartz.float() * (min_ori > 0.66).float()
    rough = (
        0.84
        - 0.44 * mica_glint
        - 0.36 * qtz_glint
        - 0.10 * fresh_spall
        + 0.10 * joint_crack
        + 0.08 * lich_m
        + 0.06 * feld_pit
        + 0.05 * weather_pit
    ).clamp(0.32, 0.96)
    _save_triplet(out_dir, "sierra_granite_2k", albedo, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    (out_dir / ".granite_v33_weathered_yosemite").write_text("v33_muted_weathered_yosemite_zero_tv_static", encoding="utf-8")
    print(f"  sierra_granite_2k     {time.perf_counter()-t0:.2f}s (muted weathered Yosemite granodiorite + Voronoi spall + zero TV static)")


def gen_coastal_sandstone(out_dir: Path, res: int = 1024, seed: int = 1102):
    """Stratified California coastal sandstone: crisp horizontal cross-beds, quartz sand, honeycomb tafoni & hairline joints."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1100.0
    y_g, x_g = _axes(res)

    # 1. Crisp gently cross-bedded sedimentary strata (zero tiger-stripe periodicity or fudge swirls!)
    fold = 0.036 * _multiscale(res, [(2, 3, 0.58), (5, 7, 0.42)], gen) + 0.010 * _multiscale(res, [(14, 18, 1.0)], gen)
    bed_y = (y_g + fold).remainder(1.0)
    strata_macro = (
        torch.sin(bed_y * 2.0 * math.pi * 5.0) * 0.45
        + torch.sin(bed_y * 2.0 * math.pi * 13.0 + 1.1) * 0.32
        + torch.sin(bed_y * 2.0 * math.pi * 31.0 - 0.6) * 0.23
    )
    hard_rib = _smoothstep(-0.22, 0.56, strata_macro)
    soft_shale = 1.0 - hard_rib
    bed_step = torch.tanh(strata_macro * 1.55)

    # 2. Broad organic honeycomb tafoni salt-weathering pockets (breaks 1D horizontal autocorrelation!)
    wx_t = 0.016 * _multiscale(res, [(10, 10, 0.55), (28, 28, 0.45)], gen)
    wy_t = 0.014 * _multiscale(res, [(10, 10, 0.55), (28, 28, 0.45)], gen)
    gap_t, t_cid, _ = _periodic_voronoi_crystals(res, cells=18, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wx_t, wy_t))
    taf_cell = _smoothstep(0.05, 0.26, gap_t) * _smoothstep(0.24, 0.72, t_cid) * (0.45 + 0.55 * soft_shale)
    tafoni = taf_cell * _smoothstep(-0.15, 0.90, _multiscale(res, [(14, 12, 0.5), (42, 34, 0.5)], gen))
    # Dense resolved packed quartz-sand granular micro-relief + crystal sparkle!
    sand_grain = _multiscale(res, [(180, 180, 0.40), (420, 420, 0.36), (760, 760, 0.24)], gen)
    q_glint = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.960).float()
    j_raw = -_multiscale(res, [(18, 3, 0.55), (48, 9, 0.45)], gen)
    v_joint = _smoothstep(1.65, 2.25, j_raw) * (0.35 + 0.65 * hard_rib)

    h_mm = 6.2 * bed_step + 2.4 * hard_rib - 9.8 * tafoni - 5.4 * v_joint + 1.05 * sand_grain + 0.16 * q_glint
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.30, max_radius_mm=32.0)

    # 3. Natural coastal bluff sandstone palette (harmonized buff/ochre/sand-shale -> avoids tiger-stripes!)
    iron_b = _smoothstep(-0.2, 0.95, torch.sin(bed_y * 2.0 * math.pi * 11.0 + 1.1 * _multiscale(res, [(5, 5, 1.0)], gen)))
    c_buff = torch.tensor([0.56, 0.46, 0.33], device=DEVICE) ** 2.2
    c_ochre = torch.tensor([0.48, 0.32, 0.18], device=DEVICE) ** 2.2
    c_shale = torch.tensor([0.36, 0.31, 0.25], device=DEVICE) ** 2.2
    c_salt = torch.tensor([0.82, 0.78, 0.70], device=DEVICE) ** 2.2

    alb = torch.lerp(c_shale, c_buff, hard_rib[..., None])
    alb = torch.lerp(alb, c_ochre, (iron_b * 0.42)[..., None])
    alb = alb * (1.0 + 0.18 * sand_grain[..., None] + 0.15 * q_glint[..., None]).clamp(0.62, 1.38)
    # Crisp powdery pale crystalline salt-efflorescence rim encircling tafoni cavities!
    salt_rim = _smoothstep(0.06, 0.26, tafoni) * (1.0 - _smoothstep(0.32, 0.68, tafoni))
    alb = torch.lerp(alb, c_salt, (salt_rim * 0.56)[..., None])
    albedo = (alb * (1.0 - 0.58 * v_joint[..., None]) * (1.0 - 0.42 * tafoni[..., None]) * (0.40 + 0.60 * ao[..., None])).clamp(0.022, 0.88)
    rough = (0.87 + 0.08 * tafoni - 0.42 * q_glint - 0.07 * hard_rib + 0.05 * sand_grain).clamp(0.36, 0.97)
    _save_triplet(out_dir, "coastal_sandstone_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  coastal_sandstone_2k  {time.perf_counter()-t0:.2f}s (crisp strata, quartz sand, honeycomb tafoni & hairlines)")


def gen_river_cobbles(out_dir: Path, res: int = 1024, seed: int = 1103):
    """Fluvial water-tumbled multi-lithology 3D DEM river cobbles matching gen_roof_gravel relief & mineral detail."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 820.0

    # Granular dark wet river-sand & silt bedload beneath tightly packed 3D DEM stone layers
    sand_mac = _multiscale(res, [(6, 6, 0.45), (18, 18, 0.35), (48, 48, 0.20)], gen)
    sand_grit = _multiscale(res, [(120, 120, 0.40), (260, 260, 0.35), (480, 480, 0.25)], gen)
    sand_bed = 1.2 + 0.9 * sand_mac + 0.40 * sand_grit
    packed = pack_z_id(sand_bed, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))

    # 3 dense interlocking 3D DEM strata (higher height_ratio + lower embed_mm + 0.62-0.74 abrasion -> crisp convex 3D stones!)
    packed, mg = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=2200, r_mm_min=4.5, r_mm_max=10.5,
        height_ratio=0.68, n_planes=8, abrasion=0.62, id_offset=1, gen=gen,
        fuller_exp=0.50, embed_mm=1.2, support_mode="bed", dem_iters=14, interlock=0.92, n_layers=1, batch_size=512,
    )
    off0 = 1 + mg["r_mm"].shape[0]
    packed, m0 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=950, r_mm_min=12.0, r_mm_max=25.0,
        height_ratio=0.62, n_planes=9, abrasion=0.68, id_offset=off0, gen=gen,
        fuller_exp=0.48, embed_mm=2.2, support_mode="stack", dem_iters=22, interlock=0.93, n_layers=2, batch_size=256,
    )
    off1 = off0 + m0["r_mm"].shape[0]
    packed, m1 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=520, r_mm_min=21.0, r_mm_max=42.0,
        height_ratio=0.56, n_planes=10, abrasion=0.74, id_offset=off1, gen=gen,
        fuller_exp=0.46, embed_mm=3.2, support_mode="stack", dem_iters=26, interlock=0.94, n_layers=2, batch_size=256,
    )
    h_cob, cid = unpack_z_id(packed)
    ta = torch.cat([torch.zeros(1, device=DEVICE), mg["trait_a"], m0["trait_a"], m1["trait_a"]])
    tb = torch.cat([torch.zeros(1, device=DEVICE), mg["trait_b"], m0["trait_b"], m1["trait_b"]])
    tc = torch.cat([torch.zeros(1, device=DEVICE), mg["trait_c"], m0["trait_c"], m1["trait_c"]])
    cx_t = torch.cat([torch.zeros(1, device=DEVICE), mg["cx"], m0["cx"], m1["cx"]])
    cy_t = torch.cat([torch.zeros(1, device=DEVICE), mg["cy"], m0["cy"], m1["cy"]])
    th_t = torch.cat([torch.zeros(1, device=DEVICE), mg["theta"], m0["theta"], m1["theta"]])

    # Rotated local-frame intra-clast geology (ported from gen_roof_gravel: sedimentary bands, biotite & quartz veins!)
    y_px, x_px = torch.meshgrid(
        torch.arange(res, device=DEVICE, dtype=torch.float32),
        torch.arange(res, device=DEVICE, dtype=torch.float32),
        indexing="ij",
    )
    dlx = (x_px - cx_t[cid] + 0.5 * res).remainder(float(res)) - 0.5 * res
    dly = (y_px - cy_t[cid] + 0.5 * res).remainder(float(res)) - 0.5 * res
    ct_c, st_c = torch.cos(th_t[cid]), torch.sin(th_t[cid])
    lu = (dlx * ct_c + dly * st_c) / max(float(res) / tile_mm, 1e-4)

    rock_micro = _multiscale(res, [(140, 140, 0.40), (320, 320, 0.35), (620, 620, 0.25)], gen)
    sed_band = torch.sin(lu * (0.42 + 0.58 * tc[cid]) + 1.35 * rock_micro + 6.28 * tb[cid])
    biotite = _smoothstep(1.20, 2.00, _multiscale(res, [(240, 240, 0.5), (500, 500, 0.5)], gen))
    vein_n = _multiscale(res, [(28, 12, 0.55), (72, 34, 0.45)], gen)

    h_mm = h_cob + 0.24 * rock_micro * (cid > 0).float()
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.34, max_radius_mm=26.0)

    # Rich natural Sierra river-stone lithology palette (granite, sandstone, quartz, red chert, slate, basalt)
    lith = ta[cid]
    tone = 0.76 + 0.46 * tb[cid]
    c_qtz = torch.tensor([0.50, 0.47, 0.42], device=DEVICE)
    c_snd = torch.tensor([0.36, 0.285, 0.205], device=DEVICE)
    c_grn = torch.tensor([0.285, 0.275, 0.255], device=DEVICE)
    c_cht = torch.tensor([0.24, 0.145, 0.105], device=DEVICE)
    c_slt = torch.tensor([0.195, 0.205, 0.205], device=DEVICE)
    c_bas = torch.tensor([0.075, 0.080, 0.088], device=DEVICE)

    is_qtz = lith < 0.20
    is_snd = (lith >= 0.20) & (lith < 0.42)
    is_grn = (lith >= 0.42) & (lith < 0.66)
    is_cht = (lith >= 0.66) & (lith < 0.76)
    is_slt = (lith >= 0.76) & (lith < 0.89)

    cob_rgb = torch.where(
        is_qtz[..., None], c_qtz,
        torch.where(
            is_snd[..., None], c_snd * (1.0 + 0.16 * sed_band[..., None]),
            torch.where(
                is_grn[..., None], c_grn * (1.0 - 0.56 * biotite[..., None]),
                torch.where(
                    is_cht[..., None], c_cht * (1.0 + 0.15 * sed_band[..., None]),
                    torch.where(is_slt[..., None], c_slt, c_bas),
                ),
            ),
        ),
    ) * tone[..., None] * (1.0 + 0.13 * rock_micro[..., None]).clamp(0.68, 1.32)
    q_vein = _smoothstep(1.38, 1.88, (vein_n + 0.65 * tb[cid]).abs()) * (cid > 0).float()
    cob_rgb = torch.lerp(cob_rgb, torch.tensor([0.52, 0.50, 0.46], device=DEVICE), (q_vein * 0.28)[..., None])

    # Dark wet silt/river-sand crevices + capillary waterline darkening & glossy sheen
    bed_rgb = torch.tensor([0.068, 0.058, 0.044], device=DEVICE) * (0.78 + 0.44 * _smoothstep(-1.1, 1.2, sand_grit)[..., None])
    q_fleck = _smoothstep(1.50, 2.25, sand_grit)
    bed_rgb = torch.lerp(bed_rgb, torch.tensor([0.28, 0.25, 0.20], device=DEVICE), (q_fleck * 0.38)[..., None])
    alb = torch.where((cid > 0)[..., None], cob_rgb, bed_rgb)

    h_wet_line = torch.quantile(h_mm.reshape(-1)[::16], 0.50)
    wet_m = 1.0 - _smoothstep(h_wet_line - 3.5, h_wet_line + 6.5, h_mm)
    algae = wet_m * _smoothstep(0.32, 1.40, _multiscale(res, [(24, 24, 0.6), (68, 68, 0.4)], gen)) * (cid > 0).float()
    alb = torch.lerp(alb, torch.tensor([0.048, 0.068, 0.022], device=DEVICE), (algae * 0.30)[..., None])
    # Single-pass calibrated HBAO for razor-sharp inter-cobble crevice shadows!
    alb = (alb * (1.0 - 0.24 * wet_m[..., None]) * (0.34 + 0.66 * ao[..., None])).clamp(0.020, 0.86)

    rough = torch.lerp(0.46 + 0.24 * tc[cid], torch.full_like(h_mm, 0.12), wet_m * 0.84)
    rough = torch.where(cid > 0, rough, torch.full_like(rough, 0.30)).clamp(0.09, 0.94)
    _save_triplet(out_dir, "river_cobbles_2k", alb, normal, ao, rough, torch.zeros_like(rough), h_mm=h_mm)
    print(f"  river_cobbles_2k      {time.perf_counter()-t0:.2f}s (3-layer 3D DEM cobbles + local-frame geology + HBAO)")


def gen_forest_duff(out_dir: Path, res: int = 1024, seed: int = 1104):
    """Layered GPU forest floor: tapered curved pine needles, ragged bark chips, crooked dark twigs & humus."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 640.0
    px_per_mm = float(res) / tile_mm

    # 1. Deep, rich decomposed organic forest earth, soil clods & damp humus (linear reflectance ~0.035-0.095!)
    #    Provides authentic granular soil substrate UNDER real 3D needles/leaves — ZERO loud painted yellow sticks!
    humus_mac = _multiscale(res, [(3, 3, 0.40), (8, 8, 0.34), (20, 20, 0.26)], gen)
    humus_clod = _multiscale(res, [(16, 16, 0.40), (38, 38, 0.36), (86, 86, 0.24)], gen)
    humus_cr = _multiscale(res, [(76, 76, 0.45), (190, 190, 0.35), (420, 420, 0.20)], gen)
    drift_mask = _smoothstep(-0.25, 0.95, _multiscale(res, [(3, 4, 0.55), (9, 11, 0.45)], gen))
    # Substantial 3D organic soil-clod & root-mold undulations (+/- 8 mm) so ground normals stay crisp!
    h_buf = 2.0 + 5.2 * humus_mac + 4.0 * humus_clod + 1.65 * humus_cr
    c_soil_d = torch.tensor([0.11, 0.082, 0.056], device=DEVICE) ** 2.2
    c_soil_l = torch.tensor([0.27, 0.205, 0.140], device=DEVICE) ** 2.2
    alb = torch.lerp(c_soil_d, c_soil_l, _smoothstep(-1.0, 1.15, humus_mac * 0.48 + humus_clod * 0.32 + humus_cr * 0.20)[..., None])
    grit_sp = _smoothstep(1.32, 2.15, humus_cr)
    alb = torch.lerp(alb, torch.tensor([0.46, 0.42, 0.36], device=DEVICE) ** 2.2, (grit_sp * 0.48)[..., None])
    rgh = torch.full((res, res), 0.90, device=DEVICE)

    # 2. Muted dark decomposed embedded pine-needle mold (blends seamlessly into soil WITHOUT competing with 3D litter!)
    needle_strata = [
        (2400, 26.0, 62.0, 1.30, (0.14, 0.100, 0.062), 1.8, 0.92, 1000),  # dark decayed espresso-umber humus needles
        (1700, 32.0, 74.0, 1.40, (0.24, 0.165, 0.095), 3.6, 0.82, 1000),  # muted weathered brown embedded duff
        (850,  36.0, 82.0, 1.45, (0.34, 0.235, 0.135), 5.2, 0.70, 1000),  # sparse muted russet-tan weathered fragments
    ]
    c_old_tan = torch.tensor((0.40, 0.34, 0.26), device=DEVICE) ** 2.2
    for layer_i, (n_items, l_min, l_max, w_mm, rgb_srgb, z_base, layer_rgh, chunk_sz) in enumerate(needle_strata):
        base_col = torch.tensor(rgb_srgb, device=DEVICE) ** 2.2
        n_pts = max(56, int(round(l_max * px_per_mm * 1.15)))
        ts = torch.linspace(-0.5, 0.5, n_pts, device=DEVICE)[None, :]
        u_t = ts + 0.5
        taper = (1.0 - (2.0 * ts).abs().pow(2.4)).clamp_min(0.15)
        hw = max(0, int(round(w_mm * 0.5 * px_per_mm)))
        layer_h = torch.full((res, res), -1e3, device=DEVICE)
        layer_tone = torch.ones((res, res), device=DEVICE)
        layer_age = torch.zeros((res, res), device=DEVICE)
        lh_f = layer_h.view(-1)
        lt_f = layer_tone.view(-1)
        la_f = layer_age.view(-1)

        for c0 in range(0, n_items, chunk_sz):
            m = min(chunk_sz, n_items - c0)
            cx = torch.rand((m,), generator=gen, device=DEVICE) * float(res)
            cy = torch.rand((m,), generator=gen, device=DEVICE) * float(res)
            ang = torch.rand((m,), generator=gen, device=DEVICE) * (2.0 * math.pi)
            length_px = (l_min + (l_max - l_min) * torch.rand((m,), generator=gen, device=DEVICE)) * px_per_mm
            bend = (torch.rand((m,), generator=gen, device=DEVICE) - 0.5) * 0.36
            tone = 0.62 + 0.62 * torch.rand((m,), generator=gen, device=DEVICE)
            age_mix = (torch.rand((m,), generator=gen, device=DEVICE) > (0.68 if layer_i == 2 else 0.80)).float()
            ph = torch.rand((m, 1), generator=gen, device=DEVICE) * 6.283
            along_mod = (0.78 + 0.34 * torch.sin(u_t * 6.5 + ph)) * (0.76 + 0.24 * taper)
            ca, sa = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
            along = ts * length_px[:, None]
            lat = bend[:, None] * length_px[:, None] * (0.25 - ts * ts)
            px_c = (cx[:, None] + ca * along - sa * lat).round().long()
            py_c = (cy[:, None] + sa * along + ca * lat).round().long()

            z_s = h_buf[py_c[:, 0].remainder(res), px_c[:, 0].remainder(res)]
            z_m = h_buf[py_c[:, n_pts // 2].remainder(res), px_c[:, n_pts // 2].remainder(res)]
            z_e = h_buf[py_c[:, -1].remainder(res), px_c[:, -1].remainder(res)]
            z_lin = z_s[:, None] * (1.0 - u_t) + z_e[:, None] * u_t
            z_arch = torch.maximum(z_lin, z_m[:, None]) + 0.36 * torch.sin(u_t * math.pi) * (0.55 + 0.45 * (layer_i / 2.0))
            z_drape = z_arch + (0.18 + 0.30 * torch.rand((m, 1), generator=gen, device=DEVICE)) + 0.08 * (z_base - 1.6)

            for oy in range(-hw, hw + 1):
                for ox in range(-hw, hw + 1):
                    if hw > 0 and (ox * ox + oy * oy) > (hw + 0.35) ** 2:
                        continue
                    profile = math.sqrt(max(0.0, 1.0 - (ox * ox + oy * oy) / max(float((hw + 1) ** 2), 1.0)))
                    cyl_shade = 0.72 + 0.36 * profile
                    z_val = (z_drape + (w_mm * 0.85) * profile * taper).reshape(-1)
                    t_full = (tone[:, None] * along_mod * cyl_shade).reshape(-1)
                    a_full = age_mix[:, None].expand(m, n_pts).reshape(-1)
                    idx_f = (((py_c + oy).remainder(res)) * res + ((px_c + ox).remainder(res))).reshape(-1)
                    lh_f.scatter_reduce_(0, idx_f, z_val, reduce="amax", include_self=True)
                    lt_f.scatter_(0, idx_f, t_full)
                    la_f.scatter_(0, idx_f, a_full)

        hit = layer_h > h_buf
        h_buf = torch.where(hit, layer_h, h_buf)
        base_mix = torch.lerp(base_col.view(1, 1, 3), c_old_tan.view(1, 1, 3), (layer_age * 0.72)[..., None])
        item_rgb = (base_mix * layer_tone[..., None]).clamp(0.0, 0.88)
        alb = torch.where(hit[..., None], item_rgb, alb)
        rgh = torch.where(hit, torch.full_like(rgh, layer_rgh) + 0.16 * layer_age, rgh)

    # 3. Furrowed conifer bark plates & cone scales (520 ragged ridged flakes + tiny granite soil pebbles!)
    n_chips = 520
    chip_col_base = torch.tensor([0.34, 0.23, 0.155], device=DEVICE) ** 2.2
    chip_h = torch.full((res, res), -1e3, device=DEVICE)
    chip_tone = torch.ones((res, res), device=DEVICE)
    chip_noise = _multiscale(res, [(64, 64, 0.5), (180, 180, 0.5)], gen)
    for _ in range(n_chips):
        cl_mm = 10.0 + 16.0 * float(torch.rand((), generator=gen, device=DEVICE).item())
        cw_mm = 5.0 + 4.5 * float(torch.rand((), generator=gen, device=DEVICE).item())
        ang = float(torch.rand((), generator=gen, device=DEVICE).item() * 2.0 * math.pi)
        cx_i = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        cy_i = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        bh = max(8, int(round(max(cl_mm, cw_mm) * px_per_mm * 0.85)))
        ax = torch.arange(-bh, bh + 1, device=DEVICE, dtype=torch.float32)
        gy, gx = torch.meshgrid(ax, ax, indexing="ij")
        ca, sa = math.cos(ang), math.sin(ang)
        u = (gx * ca + gy * sa) / max(cl_mm * 0.5 * px_per_mm, 1.0)
        v = (-gx * sa + gy * ca) / max(cw_mm * 0.5 * px_per_mm, 1.0)
        p1 = float(torch.rand((), generator=gen, device=DEVICE).item() * 6.283)
        p2 = float(torch.rand((), generator=gen, device=DEVICE).item() * 6.283)
        r_ang = torch.atan2(v, u)
        rad_e = torch.sqrt(u * u + v * v + 1e-6) / (0.82 + 0.22 * torch.sin(r_ang * 3.0 + p1) + 0.14 * torch.cos(r_ang * 5.0 + p2))
        in_c = rad_e < 1.0
        if not bool(in_c.any()):
            continue
        ys = (torch.arange(cy_i - bh, cy_i + bh + 1, device=DEVICE) % res)
        xs = (torch.arange(cx_i - bh, cx_i + bh + 1, device=DEVICE) % res)
        patch_z = h_buf[ys[:, None], xs[None, :]]
        z_base_c = float(patch_z.mean().item())
        cn = chip_noise[ys[:, None], xs[None, :]]
        # Internal longitudinal bark-furrow ridges!
        furrow = 0.72 + 0.28 * torch.sin(v * 9.5 + p1 + cn * 1.4)
        zc = z_base_c + (1.0 - rad_e.clamp(0.0, 1.0)).pow(0.45) * (1.85 * furrow + 0.55 * cn)
        use = in_c & (zc > chip_h[ys[:, None], xs[None, :]])
        t_c = (0.58 + 0.60 * float(torch.rand((), generator=gen, device=DEVICE).item())) * (0.82 + 0.30 * furrow) * (0.86 + 0.24 * cn.clamp(-0.6, 0.8))
        chip_h[ys[:, None], xs[None, :]] = torch.where(use, zc, chip_h[ys[:, None], xs[None, :]])
        chip_tone[ys[:, None], xs[None, :]] = torch.where(use, t_c, chip_tone[ys[:, None], xs[None, :]])
    c_hit = chip_h > h_buf
    h_buf = torch.where(c_hit, chip_h, h_buf)
    alb = torch.where(c_hit[..., None], (chip_col_base.view(1, 1, 3) * chip_tone[..., None]).clamp(0.0, 0.86), alb)
    rgh = torch.where(c_hit, torch.full_like(rgh, 0.86), rgh)
    # Scattered pale Sierra granite gravel pebbles & coarse soil grains visible even at 5-10 m eye-level!
    peb_m = _smoothstep(1.52, 2.22, _multiscale(res, [(46, 46, 0.52), (118, 118, 0.48)], gen)) * (0.45 + 0.55 * (1.0 - drift_mask))
    h_buf = h_buf + 2.2 * peb_m
    alb = torch.lerp(alb, torch.tensor([0.58, 0.55, 0.49], device=DEVICE) ** 2.2, (peb_m * 0.78)[..., None])
    rgh = torch.lerp(rgh, torch.full_like(rgh, 0.62), peb_m * 0.68)

    # 4. Sparse crooked slender dark-weathered twigs (90 twigs, w=2.0-2.8 mm, gnarled sinusoidal spine!)
    n_twigs = 90
    twig_col_base = torch.tensor([0.36, 0.29, 0.215], device=DEVICE) ** 2.2
    tw_h = torch.full((res, res), -1e3, device=DEVICE)
    tw_tone = torch.ones((res, res), device=DEVICE)
    for _ in range(n_twigs):
        tl_mm = 38.0 + 68.0 * float(torch.rand((), generator=gen, device=DEVICE).item())
        tw_mm = 2.0 + 0.8 * float(torch.rand((), generator=gen, device=DEVICE).item())
        ang = float(torch.rand((), generator=gen, device=DEVICE).item() * 2.0 * math.pi)
        cx_i = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        cy_i = int(torch.randint(0, res, (), generator=gen, device=DEVICE).item())
        len_px = tl_mm * px_per_mm
        rad_px = max(1.0, tw_mm * 0.5 * px_per_mm)
        bh = min(res // 3, int(round(len_px * 0.62)) + 6)
        ax = torch.arange(-bh, bh + 1, device=DEVICE, dtype=torch.float32)
        gy, gx = torch.meshgrid(ax, ax, indexing="ij")
        ca, sa = math.cos(ang), math.sin(ang)
        u = (gx * ca + gy * sa) / max(len_px * 0.5, 1.0)
        v_raw = -gx * sa + gy * ca
        p_t = float(torch.rand((), generator=gen, device=DEVICE).item() * 6.283)
        gnarl = (0.09 * len_px * torch.sin(u * 2.8 + p_t) + 0.04 * len_px * torch.cos(u * 5.6 - p_t * 0.7))
        t_tap = (1.0 - u.abs().pow(2.6)).clamp_min(0.28)
        r_loc = (v_raw - gnarl).abs() / (rad_px * t_tap)
        in_t = (u.abs() < 1.0) & (r_loc < 1.0)
        if not bool(in_t.any()):
            continue
        ys = (torch.arange(cy_i - bh, cy_i + bh + 1, device=DEVICE) % res)
        xs = (torch.arange(cx_i - bh, cx_i + bh + 1, device=DEVICE) % res)
        patch_z = h_buf[ys[:, None], xs[None, :]]
        z_sup = float(patch_z.quantile(0.75).item())
        cyl = torch.sqrt((1.0 - r_loc.clamp(0.0, 1.0) ** 2).clamp_min(0.0))
        bark_fib = 0.80 + 0.28 * torch.sin(u * 22.0 + r_loc * 3.0 + p_t)
        zt = z_sup + cyl * (tw_mm * 0.85 * t_tap) + 0.25
        use = in_t & (zt > tw_h[ys[:, None], xs[None, :]])
        t_v = (0.68 + 0.46 * float(torch.rand((), generator=gen, device=DEVICE).item())) * bark_fib * (0.72 + 0.35 * cyl)
        tw_h[ys[:, None], xs[None, :]] = torch.where(use, zt, tw_h[ys[:, None], xs[None, :]])
        tw_tone[ys[:, None], xs[None, :]] = torch.where(use, t_v, tw_tone[ys[:, None], xs[None, :]])
    t_hit = tw_h > h_buf
    h_buf = torch.where(t_hit, tw_h, h_buf)
    alb = torch.where(t_hit[..., None], (twig_col_base.view(1, 1, 3) * tw_tone[..., None]).clamp(0.0, 0.84), alb)
    rgh = torch.where(t_hit, torch.full_like(rgh, 0.88), rgh)

    h_mm = _periodic_blur(h_buf, 0.22, 0.22)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.92, max_radius_mm=24.0)
    moss_s = _smoothstep(0.95, 1.90, _multiscale(res, [(18, 18, 0.55), (52, 52, 0.45)], gen)) * (1.0 - _smoothstep(3.5, 6.2, h_buf))
    alb = torch.lerp(alb, torch.tensor([0.14, 0.19, 0.058], device=DEVICE) ** 2.2, (moss_s * 0.48)[..., None])
    # Strong multi-scale organic patch modulation + deep baked HBAO crevices (critical for Vulkan RT!)
    duff_mac = 0.68 + 0.60 * _smoothstep(-1.1, 1.15, humus_mac * 0.55 + (drift_mask - 0.5) * 0.90)
    albedo = (alb * duff_mac[..., None] * (0.20 + 0.80 * ao[..., None])).clamp(0.016, 0.84)
    _save_triplet(out_dir, "forest_duff_2k", albedo, normal, ao, rgh.clamp(0.76, 0.97), torch.zeros_like(rgh), h_mm=h_mm)
    print(f"  forest_duff_2k        {time.perf_counter()-t0:.2f}s (tapered pine needles + ragged bark chips + gnarled twigs + HBAO)")


def gen_mudflat_clay(out_dir: Path, res: int = 1024, seed: int = 1105):
    """Desiccated mudflat clay: angular/jagged shrinkage saucer plates + upturned rims + deep fissures + HBAO."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0

    # 1. Minimal low-freq warp + high-freq brittle fracture roughness -> authentic angular jagged mud cracks!
    silt_mac = _multiscale(res, [(5, 5, 0.55), (14, 14, 0.45)], gen)
    silt_grit = _multiscale(res, [(90, 90, 0.35), (220, 220, 0.35), (480, 480, 0.30)], gen)
    frac_jag = _multiscale(res, [(48, 48, 0.45), (130, 130, 0.35), (280, 280, 0.20)], gen)
    wx_d = 0.008 * _multiscale(res, [(6, 6, 0.55), (16, 16, 0.45)], gen)
    wy_d = 0.008 * _multiscale(res, [(6, 6, 0.55), (16, 16, 0.45)], gen)

    # Primary shrinkage polygons (cells=12) + secondary sub-cracks (cells=24)
    gap_p, cell_p, _ = _periodic_voronoi_crystals(res, cells=12, jitter=0.86, gen=gen, device=DEVICE, warp_xy=(wx_d, wy_d))
    gap_s, _, _ = _periodic_voronoi_crystals(res, cells=24, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wx_d * 0.7, wy_d * 0.7))

    # Physics-driven desiccation crack modulation (periodically blurred for strict zero seam!)
    base_h = 0.55 * silt_mac + 0.28 * silt_grit
    frac = simulate_anisotropic_fracture(
        base_h, mode="mud_desiccation", load_intensity=0.78, tile_mm=tile_mm, seed=seed
    )
    pf_raw = _periodic_blur(frac["crack_field"], 2.0, 2.0)
    pf_mod = (0.62 + 0.58 * pf_raw).clamp(0.48, 1.32)

    edge_p = (gap_p + 0.022 * frac_jag + 0.006 * silt_mac).clamp_min(0.0)
    edge_s = (gap_s + 0.018 * frac_jag + 0.005 * silt_mac).clamp_min(0.0)
    crack_p = _smoothstep(0.095, 0.032, edge_p) * _smoothstep(-0.20, 0.45, pf_mod - 0.12)
    crack_s = _smoothstep(0.062, 0.018, edge_s) * (0.48 + 0.42 * pf_raw)
    crack = torch.maximum(crack_p, crack_s * 0.78).clamp(0.0, 1.0)

    # True concave upturned saucer curl: plate edges curl +4.5 mm upward while plate centers dish -0.8 mm!
    plate_mask = (1.0 - crack_p).clamp(0.0, 1.0)
    edge_prox = torch.exp(-edge_p / 0.16) * plate_mask
    dish_mid = (1.0 - edge_prox) * plate_mask
    pebble_sp = _smoothstep(1.62, 2.40, _multiscale(res, [(110, 110, 0.50), (260, 260, 0.50)], gen)) * (1.0 - crack)
    h_mm = (
        4.5 * edge_prox * (0.76 + 0.44 * cell_p)
        - 0.8 * dish_mid
        - 12.0 * crack_p
        - 4.8 * crack_s
        + 0.72 * silt_grit
        + 1.0 * pebble_sp
        + 0.35 * _periodic_blur(frac["curl_lift_mm"].clamp(0.0, 2.5), 1.5, 1.5)
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.34, max_radius_mm=26.0)

    # Sun-baked pale silty rims on curled saucer edges vs warm ochre-tan centers vs deep dark fissures
    c_plate_a = torch.tensor([0.39, 0.315, 0.225], device=DEVICE) ** 2.2
    c_plate_b = torch.tensor([0.48, 0.395, 0.285], device=DEVICE) ** 2.2
    c_baked = torch.tensor([0.62, 0.535, 0.415], device=DEVICE) ** 2.2
    c_crack = torch.tensor([0.095, 0.072, 0.048], device=DEVICE) ** 2.2
    c_peb = torch.tensor([0.56, 0.52, 0.45], device=DEVICE) ** 2.2
    alb = torch.lerp(c_plate_a, c_plate_b, cell_p[..., None])
    alb = torch.lerp(alb, c_baked, (edge_prox * 0.68)[..., None])
    alb = alb * (0.88 + 0.24 * _smoothstep(-1.3, 1.3, silt_grit))[..., None]
    alb = torch.lerp(alb, c_peb, (pebble_sp * 0.52)[..., None])
    alb = torch.lerp(alb, c_crack, (crack * 0.90)[..., None])
    # Strong single-pass HBAO inside deep angular desiccation fissures!
    albedo = (alb * (0.36 + 0.64 * ao[..., None])).clamp(0.022, 0.86)
    rough = torch.lerp(0.84 + 0.09 * edge_prox, torch.full_like(crack, 0.58), crack * 0.7).clamp(0.48, 0.96)
    _save_triplet(out_dir, "mudflat_clay_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  mudflat_clay_2k       {time.perf_counter()-t0:.2f}s (angular curled saucer plates + brittle cracks + HBAO)")


def gen_alpine_snow_crust(out_dir: Path, res: int = 1024, seed: int = 1106):
    """Wind-scoured alpine snow crust: crisp physically neutral albedo + multi-scale sastrugi & ice crystals."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1200.0

    # Wind-carved asymmetric sastrugi undercut cornices + dense diamond-dust ice crystal glints
    sast_f = _multiscale(res, [(5, 7, 0.42), (11, 17, 0.34), (23, 31, 0.24)], gen)
    sastrugi = torch.tanh(sast_f * 1.45) * 1.35
    cornice = _smoothstep(0.18, 0.72, sast_f) * _smoothstep(0.88, 0.52, sast_f)
    suncup = -_smoothstep(0.30, 1.50, _multiscale(res, [(16, 16, 0.55), (42, 42, 0.45)], gen))
    sugar = _multiscale(res, [(90, 90, 0.35), (210, 210, 0.35), (420, 420, 0.30)], gen)
    h_mm = 8.4 * sastrugi + 3.2 * cornice + 3.0 * suncup + 2.1 * sugar
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.08, max_radius_mm=30.0)

    # Denser sub-pixel diamond-dust ice-crystal micro-facet normal tilts & sharp specular glints
    sparkle = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.905).float()
    sp_ang = torch.rand((res, res), generator=gen, device=DEVICE) * (2.0 * math.pi)
    n_v = normal * 2.0 - 1.0
    n_v = torch.stack([
        n_v[..., 0] + sparkle * 0.26 * torch.cos(sp_ang),
        n_v[..., 1] + sparkle * 0.26 * torch.sin(sp_ang),
        n_v[..., 2],
    ], dim=-1)
    n_v = n_v / torch.linalg.norm(n_v, dim=-1, keepdim=True).clamp_min(1e-6)
    normal = (0.5 + 0.5 * n_v).clamp(0.0, 1.0)

    c_crest = torch.tensor([0.85, 0.865, 0.88], device=DEVICE)
    c_trough = torch.tensor([0.74, 0.79, 0.84], device=DEVICE)
    crest_w = _smoothstep(-0.65, 0.95, sastrugi * 0.65 + 0.35 * cornice + 0.25 * suncup + 0.45 * sugar)
    alb = (torch.lerp(c_trough, c_crest, crest_w[..., None]) * (0.80 + 0.20 * ao[..., None])).clamp(0.04, 0.87)

    # Crisp wind-glazed crystal facets (0.05-0.12) vs soft matte leeward powder (0.80-0.90)!
    crust_glaze = _smoothstep(0.12, 0.85, sastrugi + 0.35 * cornice)
    rough = torch.lerp(0.86 - 0.14 * crust_glaze + 0.04 * sugar, torch.full_like(sugar, 0.07), sparkle).clamp(0.05, 0.90)
    _save_triplet(out_dir, "alpine_snow_crust_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  alpine_snow_crust_2k  {time.perf_counter()-t0:.2f}s (neutral-albedo sastrugi + crystalline sparkle)")


def generate_geology_soil_suite(out_dir: Path, res: int = 1024):
    """Generate all 6 seamless CUDA geology & soil PBR triplets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_sierra_granite(out_dir, res=res)
    gen_coastal_sandstone(out_dir, res=res)
    gen_river_cobbles(out_dir, res=res)
    gen_forest_duff(out_dir, res=res)
    gen_mudflat_clay(out_dir, res=res)
    gen_alpine_snow_crust(out_dir, res=res)
