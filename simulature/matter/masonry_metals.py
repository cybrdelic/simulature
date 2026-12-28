"""First-Principles GPU Masonry, Coated Timber, Corroded Metals & Woven Fabric Physics (CUDA).

Synthesizes 6 physically simulated, strictly toroidal (zero-seam) PBR material packs:
  1. `gen_weathered_brick`      — Running-bond kiln-fired clay brick + recessed sandy mortar + spalling & efflorescence
  2. `gen_terracotta_tiles`     — Overlapping Spanish barrel roof tiles + weathered clay slip-glaze & trough moss
  3. `gen_peeling_painted_wood` — Multi-layer coating physics: Simulature wood grain -> primer -> blistering peeling paint
  4. `gen_copper_verdigris`     — Electrochemical Cu -> cuprite Cu2O -> gravity-streaked brochantite green patina
  5. `gen_galvanized_steel`     — Nucleation-growth crystallographic Voronoi zinc spangle + directional anisotropy
  6. `gen_woven_canvas`         — Interwoven warp/weft twisted spun yarns + crease wear + micro-fuzz roughness
"""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from simulature.matter._physics_kernels import simulate_dorsey_gravity_runoff
from simulature.matter._viscoplastic import _periodic_laplacian, _sample_periodic
from simulature.matter.architectural import (
    DEVICE,
    _axes,
    _height_to_normal_hbao,
    _multiscale,
    _periodic_blur,
    _save_triplet,
    _smoothstep,
)
from simulature.matter.geology_soils import _periodic_voronoi_crystals
from simulature.matter.wood import WoodRecipe, generate_wood_pbr


def gen_weathered_brick(out_dir: Path, res: int = 1024, seed: int = 1201):
    """Running-bond kiln-fired clay brick: wire-cut striations, clinker vitrification, grog spalling & sandy mortar."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0
    y_g, x_g = _axes(res)

    # Keep exact 14x6 running-bond lattice for Suite 13 FFT masonry inverse compatibility
    n_rows, n_cols = 14, 6
    ry = (y_g * n_rows + 0.5).remainder(float(n_rows))
    r_idx = ry.floor().long()
    r_loc = ry - r_idx.float()
    cx = (x_g * n_cols + 0.25 + (r_idx.float() % 2.0) * 0.5).remainder(float(n_cols))
    c_idx = cx.floor().long() % n_cols
    c_loc = cx - cx.floor()
    bid = r_idx * n_cols + c_idx
    n_b = n_rows * n_cols

    # Per-brick kiln-firing temperature variation, slight mason set-out jitter & clinker flash chance
    b_kiln = torch.rand((n_b,), generator=gen, device=DEVICE)
    b_val = 0.72 + 0.48 * torch.rand((n_b,), generator=gen, device=DEVICE)
    b_proud = (torch.rand((n_b,), generator=gen, device=DEVICE) - 0.5) * 2.8
    b_flash = (torch.rand((n_b,), generator=gen, device=DEVICE) > 0.62).float()

    # Hand-laid mortar joints with jagged micro-irregularities
    wob = _multiscale(res, [(16, 16, 0.55), (48, 48, 0.30), (120, 120, 0.15)], gen)
    spall_n = _multiscale(res, [(24, 24, 0.40), (68, 68, 0.34), (170, 170, 0.26)], gen)
    # Crisp horizontal extruded wire-cut clay drag striations, pin-pores & coarse mineral grog
    clay_drag = _multiscale(res, [(10, 120, 0.50), (24, 300, 0.34), (48, 520, 0.16)], gen)
    clay_grit = _multiscale(res, [(140, 140, 0.42), (340, 340, 0.36), (620, 620, 0.22)], gen)
    pin_pore = _smoothstep(1.65, 2.45, _multiscale(res, [(130, 130, 0.55), (290, 290, 0.45)], gen))
    grog_speck = _smoothstep(1.55, 2.35, _multiscale(res, [(220, 220, 0.5), (480, 480, 0.5)], gen))
    # Coarse sandy lime mortar aggregate grains
    mortar_sand = _multiscale(res, [(180, 180, 0.40), (400, 400, 0.36), (720, 720, 0.24)], gen)

    dy_e = torch.minimum(r_loc, 1.0 - r_loc)
    dx_e = torch.minimum(c_loc, 1.0 - c_loc)
    j_y = (1.0 - _smoothstep(0.055, 0.112, dy_e + 0.015 * wob)).clamp(0.0, 1.0)
    j_x = (1.0 - _smoothstep(0.024, 0.050, dx_e + 0.008 * wob)).clamp(0.0, 1.0)
    mortar = torch.maximum(j_y, j_x)
    brick_m = 1.0 - mortar
    edge_zone = (1.0 - _smoothstep(0.05, 0.23, torch.minimum(dy_e * 1.15, dx_e * 2.5))) * brick_m
    spall = _smoothstep(0.82, 1.62, spall_n + 0.28 * clay_grit) * edge_zone

    # Kiln flash scorch patches across individual bricks (vitrified purple-charcoal semi-gloss sheen!)
    flash_n = _multiscale(res, [(10, 14, 0.55), (28, 36, 0.45)], gen)
    flash_mask = _smoothstep(0.20, 0.95, flash_n + 0.45 * (b_kiln[bid] - 0.5)) * b_flash[bid] * brick_m

    # Deeply recessed gritty lime-sand mortar (-8.5 mm) vs proud wire-cut brick faces + chipped corners
    h_mm = (
        brick_m * (7.2 + b_proud[bid] + 1.15 * clay_drag + 0.65 * clay_grit - 1.3 * pin_pore + 0.35 * grog_speck - 4.8 * spall)
        + mortar * (-1.3 + 1.15 * mortar_sand)
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.34, max_radius_mm=28.0)

    # Rich kiln-fired clay spectrum: pale terracotta -> classic red-rust -> dark smoked clinker + flash vitrification
    c_terra = torch.tensor([0.48, 0.21, 0.12], device=DEVICE) ** 2.2
    c_rust = torch.tensor([0.34, 0.135, 0.080], device=DEVICE) ** 2.2
    c_clink = torch.tensor([0.145, 0.088, 0.072], device=DEVICE) ** 2.2
    c_flash = torch.tensor([0.092, 0.068, 0.074], device=DEVICE) ** 2.2
    bk = b_kiln[bid]
    b_rgb = torch.where(
        (bk < 0.55)[..., None],
        torch.lerp(c_terra, c_rust, (bk / 0.55).clamp(0, 1)[..., None]),
        torch.lerp(c_rust, c_clink, ((bk - 0.55) / 0.45).clamp(0, 1)[..., None]),
    ) * b_val[bid][..., None] * (1.0 + 0.16 * clay_drag[..., None] + 0.12 * clay_grit[..., None]).clamp(0.62, 1.38)
    b_rgb = torch.lerp(b_rgb, c_flash, (flash_mask * 0.72)[..., None])
    b_rgb = torch.lerp(b_rgb, torch.tensor([0.66, 0.56, 0.42], device=DEVICE) ** 2.2, (grog_speck * 0.45)[..., None])
    # Spalled corners expose brighter grog-speckled raw orange-red inner clay core!
    core_col = torch.tensor([0.56, 0.24, 0.125], device=DEVICE) ** 2.2 * (0.90 + 0.28 * grog_speck[..., None])
    b_rgb = torch.lerp(b_rgb, core_col, (spall * 0.78)[..., None])
    b_rgb = b_rgb * (1.0 - 0.42 * pin_pore[..., None])

    # White capillary CaCO3 efflorescence crust blooming near damp mortar joints
    effl = _smoothstep(0.28, 1.35, _multiscale(res, [(8, 8, 0.55), (26, 26, 0.30), (72, 72, 0.15)], gen)) * edge_zone * 0.62
    b_rgb = torch.lerp(b_rgb, torch.tensor([0.78, 0.76, 0.70], device=DEVICE) ** 2.2, effl[..., None])

    # Gritty sandy mortar + sparse dark moss tucked into deep horizontal joints
    c_mortar = torch.tensor([0.50, 0.46, 0.40], device=DEVICE) ** 2.2 * (0.80 + 0.38 * mortar_sand.clamp(-0.8, 1.0)[..., None])
    c_moss = torch.tensor([0.055, 0.115, 0.028], device=DEVICE)
    m_moss = mortar * _smoothstep(0.85, 1.65, _multiscale(res, [(12, 12, 0.55), (36, 36, 0.45)], gen)) * (0.45 + 0.55 * j_y)
    c_mortar = torch.lerp(c_mortar, c_moss, (m_moss * 0.62)[..., None])

    albedo = (torch.lerp(c_mortar, b_rgb, brick_m[..., None]) * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)
    brick_rgh = (0.84 - 0.10 * bk - 0.36 * flash_mask + 0.09 * clay_grit + 0.11 * effl + 0.08 * spall + 0.06 * pin_pore).clamp(0.42, 0.96)
    rough = torch.lerp(torch.full_like(mortar, 0.94) + 0.03 * mortar_sand, brick_rgh, brick_m).clamp(0.42, 0.97)
    _save_triplet(out_dir, "weathered_brick_2k", albedo.clamp(0.0, 1.0), normal, ao, rough, torch.zeros_like(rough))
    print(f"  weathered_brick_2k    {time.perf_counter()-t0:.2f}s (wire-cut clay, flash vitrification, spalls, gritty mortar)")


def gen_terracotta_tiles(out_dir: Path, res: int = 1024, seed: int = 1202):
    """Hand-molded Spanish Mission barrel terracotta tiles: warp, extrusion ribs, chips, soot, granular moss & lichen."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1500.0
    y_g, x_g = _axes(res)

    n_rows, n_cols = 5, 8
    y_sh = (y_g + 0.5 / n_rows).remainder(1.0)
    x_sh = (x_g + 0.5 / n_cols).remainder(1.0)
    ry = (y_sh * n_rows).remainder(float(n_rows))
    r_idx = ry.floor().long() % n_rows
    r_loc = ry - ry.floor()
    cx = (x_sh * n_cols).remainder(float(n_cols))
    c_idx = cx.floor().long() % n_cols
    c_loc = cx - cx.floor()
    tid = r_idx * n_cols + c_idx
    n_t = n_rows * n_cols

    t_hue = torch.rand((n_t,), generator=gen, device=DEVICE)
    t_val = 0.72 + 0.48 * torch.rand((n_t,), generator=gen, device=DEVICE)
    t_warp = (torch.rand((n_t,), generator=gen, device=DEVICE) - 0.5) * 0.06
    t_tilt = (torch.rand((n_t,), generator=gen, device=DEVICE) - 0.5) * 4.2

    # Hand-molded clay arch warp, longitudinal extrusion drag ribs & jagged chipped overlap butt-lips
    m_warp = 0.018 * _multiscale(res, [(10, 16, 0.6), (26, 42, 0.4)], gen)
    barrel = torch.sin(((c_loc + t_warp[tid] * (r_loc - 0.5) + m_warp).clamp(0.0, 1.0)) * math.pi).clamp_min(0.0) ** 0.74
    trough = 1.0 - barrel
    chip_n = _multiscale(res, [(28, 28, 0.55), (84, 84, 0.45)], gen)
    lip_chip = _smoothstep(0.0, 0.095, r_loc - 0.025 * _smoothstep(0.55, 1.65, chip_n))
    overlap_step = lip_chip * (0.62 + 0.38 * r_loc)
    butt_shadow = torch.exp(-r_loc * 14.0)
    drag_rib = _multiscale(res, [(120, 8, 0.55), (280, 18, 0.45)], gen)
    clay_mic = _multiscale(res, [(48, 48, 0.35), (140, 140, 0.35), (340, 340, 0.30)], gen)
    grog = _smoothstep(1.55, 2.35, _multiscale(res, [(220, 220, 0.5), (480, 480, 0.5)], gen))

    # Granular 3D moss cushions growing in damp drainage troughs (+1.4 mm tactile bump!)
    moss_raw = _multiscale(res, [(16, 16, 0.45), (52, 52, 0.35), (140, 140, 0.20)], gen)
    moss_tuft = _multiscale(res, [(120, 120, 0.5), (280, 280, 0.5)], gen)
    moss_trough = _smoothstep(0.20, 1.05, moss_raw) * (trough ** 1.10)
    moss_h = moss_trough * (1.4 + 1.1 * _smoothstep(-0.8, 1.4, moss_tuft))

    h_mm = (26.0 * barrel + 8.5 * overlap_step + t_tilt[tid] * (r_loc - 0.5) + 0.72 * drag_rib + 0.65 * clay_mic + 0.28 * grog + moss_h) - 10.5 * butt_shadow
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.26, hbao_strength=1.32, max_radius_mm=34.0)
    ao = (ao * (1.0 - 0.55 * butt_shadow)).clamp(0.10, 1.0)

    c_bright = torch.tensor([0.66, 0.29, 0.135], device=DEVICE) ** 2.2
    c_aged = torch.tensor([0.36, 0.18, 0.100], device=DEVICE) ** 2.2
    c_lime = torch.tensor([0.68, 0.62, 0.51], device=DEVICE) ** 2.2
    alb = torch.lerp(c_aged, c_bright, t_hue[tid][..., None]) * t_val[tid][..., None]
    mottle_t = _smoothstep(-1.1, 1.3, _multiscale(res, [(8, 8, 0.55), (24, 24, 0.45)], gen))
    alb = alb * (0.80 + 0.34 * mottle_t[..., None] + 0.10 * drag_rib[..., None]).clamp(0.62, 1.34)
    # Sun-baked chalky mineral lime patina on crests + grog mineral specks
    lime_pat = _smoothstep(0.35, 1.45, _multiscale(res, [(12, 12, 0.55), (36, 36, 0.45)], gen)) * (barrel ** 1.4)
    alb = torch.lerp(alb, c_lime, (lime_pat * 0.36)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.72, 0.62, 0.48], device=DEVICE) ** 2.2, (grog * 0.32)[..., None])
    # Exposed bright raw clay inside chipped butt edges + dark rainwater soot drips beneath overlap lips
    chip_rim = _smoothstep(0.55, 1.65, chip_n) * torch.exp(-r_loc * 16.0)
    alb = torch.lerp(alb, torch.tensor([0.70, 0.32, 0.15], device=DEVICE) ** 2.2, (chip_rim * 0.55)[..., None])
    drip_soot = torch.exp(-r_loc * 5.8) * _smoothstep(-0.2, 1.2, _multiscale(res, [(28, 6, 0.6), (72, 14, 0.4)], gen)) * 0.46
    alb = alb * (1.0 - drip_soot[..., None])
    # 3D granular olive moss & crisp golden-ochre Xanthoria crustose lichen rosettes!
    lichen_gold = _smoothstep(1.10, 1.85, _multiscale(res, [(34, 34, 0.55), (96, 96, 0.45)], gen)) * barrel * 0.72
    moss_col = torch.lerp(torch.tensor([0.045, 0.088, 0.018], device=DEVICE), torch.tensor([0.16, 0.23, 0.042], device=DEVICE), _smoothstep(-1.0, 1.2, moss_tuft)[..., None])
    alb = torch.lerp(alb, moss_col, (moss_trough * 0.85)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.74, 0.56, 0.16], device=DEVICE) ** 2.2, (lichen_gold * 0.62)[..., None])
    albedo = (alb * (1.0 + 0.10 * clay_mic[..., None]).clamp(0.7, 1.3) * (0.42 + 0.58 * ao[..., None])).clamp(0.020, 0.88)
    rough = (0.68 - 0.20 * barrel + 0.24 * moss_trough + 0.10 * lichen_gold + 0.08 * lime_pat + 0.06 * clay_mic).clamp(0.40, 0.96)
    _save_triplet(out_dir, "terracotta_tiles_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  terracotta_tiles_2k   {time.perf_counter()-t0:.2f}s (hand-molded clay warp, chips, grog, 3D moss & Xanthoria lichen)")


def gen_peeling_painted_wood(out_dir: Path, res: int = 1024, seed: int = 1203):
    """Coastal clapboard: Simulature pine -> primer -> anisotropic brittle alligatoring paint flakes with curled 3D lips."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0
    y_g, x_g = _axes(res)

    # 1. Real Simulature wood substrate beneath the coating!
    with tempfile.TemporaryDirectory() as td:
        wdir = Path(td) / "sub_wood"
        generate_wood_pbr(
            WoodRecipe(species="scots_pine", cut="flat", res_x=res, res_y=res, knots=1, finish="raw", wear_level=0.65, drying_checks=0.72, seed=seed),
            wdir,
        )
        w_srgb = torch.from_numpy(np.asarray(Image.open(wdir / "basecolor.png").convert("RGB"), np.float32) / 255.0).to(DEVICE)
        w_lin = w_srgb.clamp(0.0, 1.0) ** 2.2
        w_h = torch.from_numpy(np.asarray(Image.open(wdir / "height16.png"), np.float32) / 65535.0).to(DEVICE) * 3.8

    # Overlapping weathered clapboard bevel siding (6 distinct planks, half-board shifted off y=0 seam!)
    n_boards = 6
    y_sh = (y_g + 0.5 / n_boards).remainder(1.0)
    by = (y_sh * n_boards).remainder(1.0)
    b_idx = (y_sh * n_boards).floor().long().clamp(0, n_boards - 1)
    b_shift = torch.rand((n_boards,), generator=gen, device=DEVICE)
    butt_x = (x_g + b_shift[b_idx]).remainder(1.0)
    butt_gap = torch.exp(-torch.minimum(butt_x, 1.0 - butt_x) * 140.0)
    lap_drop = torch.exp(-by * 34.0)
    board_wedge = by * 10.5 - lap_drop * 9.5 - butt_gap * 3.8
    h_board = w_h + board_wedge

    # 2. Anisotropic brittle alligatoring paint flakes (strictly toroidal periodic Voronoi warp!)
    wx_p = 0.014 * _multiscale(res, [(10, 26, 0.55), (28, 70, 0.45)], gen)
    wy_p = 0.008 * _multiscale(res, [(18, 12, 0.55), (48, 30, 0.45)], gen)
    gap_f, cell_id, cell_ori = _periodic_voronoi_crystals(
        res, cells=18, jitter=0.88, gen=gen, device=DEVICE,
        warp_xy=(wx_p, wy_p),
    )
    # Fine horizontal brush-stroke bristle micro-streaks on topcoat
    bristle = _multiscale(res, [(4, 160, 0.55), (10, 380, 0.45)], gen)
    jag_e = _multiscale(res, [(64, 140, 0.55), (160, 340, 0.45)], gen)

    # Moisture concentrations at lower lap edge + dry wood checks trigger sharp per-flake delamination!
    w_norm = (w_h - w_h.mean()) / w_h.std().clamp_min(1e-3)
    edge_moisture = 0.46 * torch.exp(-by * 4.2) + 0.16 * torch.exp(-(1.0 - by) * 9.5)
    flake_stress = 0.52 * cell_id + 0.34 * edge_moisture + 0.24 * w_norm + 0.12 * _multiscale(res, [(4, 12, 1.0)], gen)
    peeled = torch.sigmoid((flake_stress - 0.64 + 0.08 * jag_e) * 42.0)
    # Subtle micro-fissure alligator crazing across intact paint chips (dark hairline shadow, not bright cyan lines!)
    craze = _smoothstep(0.036, 0.009, (gap_f + 0.010 * jag_e).clamp_min(0.0)) * (1.0 - peeled) * 0.72

    # Narrow torn chalky ivory-cream primer ring + sharp upturned 3D curled chip lips (+1.65 mm!)
    peel_blur = _periodic_blur(peeled, max(1.2, res / 310.0), max(1.2, res / 310.0))
    curl_lip = ((peel_blur - peeled).clamp_min(0.0) * 6.0).clamp(0.0, 1.0) * (1.0 - peeled)
    primer_ring = ((peeled - peel_blur).clamp_min(0.0) * 5.2).clamp(0.0, 1.0)
    paint_coat_h = (1.0 - peeled) * (1.35 + 0.14 * bristle + 0.22 * (cell_ori - 0.5) - 0.85 * craze) + curl_lip * 1.65 + primer_ring * 0.32
    h_mm = h_board + paint_coat_h

    c_paint = torch.tensor([0.22, 0.37, 0.38], device=DEVICE) ** 2.2
    c_primer = torch.tensor([0.78, 0.75, 0.67], device=DEVICE) ** 2.2
    paint_var = 0.88 + 0.20 * _smoothstep(-1.2, 1.2, _multiscale(res, [(6, 18, 0.6), (18, 48, 0.4)], gen)) + 0.06 * bristle
    topcoat_lin = (c_paint.view(1, 1, 3) * paint_var[..., None]).clamp(0.0, 1.0)

    w_luma = (0.2126 * w_lin[..., 0] + 0.7152 * w_lin[..., 1] + 0.0722 * w_lin[..., 2])[..., None]
    silver_wood = torch.lerp(w_lin * 0.82, w_luma * torch.tensor([1.05, 0.98, 0.90], device=DEVICE) + 0.032, 0.56)
    albedo = torch.lerp(topcoat_lin, silver_wood, peeled[..., None])
    albedo = torch.lerp(albedo, c_primer.view(1, 1, 3), (primer_ring * 0.82)[..., None])
    albedo = albedo * (1.0 - 0.48 * craze[..., None])
    albedo = torch.lerp(albedo, c_primer.view(1, 1, 3), (curl_lip * 0.28)[..., None])

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.18, hbao_strength=1.34, max_radius_mm=22.0)
    ao = (ao * (1.0 - 0.62 * lap_drop) * (1.0 - 0.45 * butt_gap)).clamp(0.08, 1.0)
    albedo = (albedo * (0.44 + 0.56 * ao[..., None])).clamp(0.020, 0.88)
    paint_rgh = (0.36 + 0.08 * _smoothstep(-1.0, 1.0, bristle) + 0.28 * craze).clamp(0.30, 0.72)
    rough = torch.lerp(paint_rgh, torch.full_like(peeled, 0.91), peeled * 0.92).clamp(0.30, 0.96)
    rough = torch.lerp(rough, torch.full_like(rough, 0.84), primer_ring * 0.75)
    _save_triplet(out_dir, "peeling_painted_wood_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  peeling_painted_wood  {time.perf_counter()-t0:.2f}s (alligatoring brittle paint flakes + curled 3D lips + primer)")


def gen_copper_verdigris(out_dir: Path, res: int = 1024, seed: int = 1204):
    """Architectural copper: riveted lap seam + 85-step dendritic Cu -> Cu2O -> brochantite verdigris corrosion PDE."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 650.0
    y_g, x_g = _axes(res)

    # 1. Rolled/micro-brushed copper sheet + oil-canning waves + subtly weathered lap seam & irregular patina breakup
    wave = _multiscale(res, [(3, 3, 0.60), (8, 8, 0.40)], gen)
    brush = _multiscale(res, [(16, 180, 0.55), (38, 360, 0.45)], gen)
    seam_warp = 0.014 * _multiscale(res, [(4, 2, 0.6), (11, 5, 0.4)], gen)
    seam_y = (y_g + 0.25 + seam_warp).remainder(1.0)
    seam_ridge = _smoothstep(0.0085, 0.0016, torch.minimum(seam_y, 1.0 - seam_y)) * (0.55 + 0.45 * _smoothstep(-0.8, 0.9, wave))
    riv_u = (x_g * 9.0 + 0.25).remainder(1.0) - 0.5
    riv_v = (seam_y - 0.030) * 30.0
    rivet = _smoothstep(0.38, 0.14, torch.sqrt(riv_u * riv_u * 8.0 + riv_v * riv_v + 1e-6))
    h_sheet = 1.2 * wave + 1.8 * seam_ridge + 1.4 * rivet + 0.14 * brush

    # 2. 85-step Electrochemical Dendritic Copper Pitting Corrosion PDE (ecc6376 standard!)
    sim_r = min(res, 384)
    hollows_hi = _smoothstep(-1.1, 1.1, -_multiscale(res, [(4, 4, 0.52), (11, 11, 0.30), (26, 26, 0.18)], gen))
    seam_bias_hi = (rivet * 0.85 + seam_ridge * 0.70 + hollows_hi * 0.45).clamp(0.0, 1.0)
    seam_bias = F.interpolate(seam_bias_hi[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    grain_perm = _smoothstep(-1.2, 1.2, _multiscale(sim_r, [(22, 22, 0.34), (58, 58, 0.34), (135, 135, 0.32)], gen))
    nuc_rand = _multiscale(sim_r, [(16, 16, 0.36), (48, 48, 0.34), (120, 120, 0.30)], gen)
    pit_nuclei = _smoothstep(1.34, 2.08, nuc_rand + 0.86 * seam_bias)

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

    # Crusty raised brochantite/malachite verdigris blisters & spall pits
    flake_hi = _multiscale(res, [(36, 36, 0.38), (96, 96, 0.34), (240, 240, 0.28)], gen)
    pat_grain = _multiscale(res, [(160, 160, 0.42), (360, 360, 0.36), (680, 680, 0.22)], gen)
    verd_field = ox_hi + 0.24 * flake_hi + 0.10 * pat_grain - 0.06 * brush
    verd_crust = _smoothstep(0.30, 0.70, verd_field)
    spall_pit = _smoothstep(0.68, 0.80, ox_hi + 0.26 * flake_hi) * _smoothstep(0.35, 0.75, verd_crust)

    # Restrained organic Dorsey rainwater streaks off rivets & seam (bare copper gleams across ~45-55% of sheet!)
    seam_src = (rivet * 0.85 + seam_ridge * 0.55 + verd_crust * 0.20).clamp(0.0, 1.0)
    runoff = simulate_dorsey_gravity_runoff(h_sheet, seam_src, steps=44, gravity_y=1.18, evap_rate=0.025, slope_steer=0.48, sim_res=min(256, res))
    runoff_streak = (runoff * (0.55 + 0.45 * _smoothstep(-1.1, 1.2, pat_grain)) * (1.0 - verd_crust)).clamp(0.0, 0.65)

    h_mm = h_sheet + 0.58 * verd_crust * (1.0 - spall_pit) - 0.55 * spall_pit + 0.24 * pat_grain * verd_crust
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.20, max_radius_mm=16.0)

    # 3. 4-Phase Copper Oxidation Chemistry: gleaming Cu -> chocolate Cu2O cuprite halo -> powdery brochantite verdigris
    c_copper = torch.tensor([0.92, 0.54, 0.35], device=DEVICE) ** 2.2
    c_cuprite = torch.tensor([0.16, 0.082, 0.048], device=DEVICE) ** 2.2
    c_verd_dk = torch.tensor([0.11, 0.34, 0.28], device=DEVICE) ** 2.2
    c_verd_lt = torch.tensor([0.34, 0.64, 0.52], device=DEVICE) ** 2.2

    cu_col = c_copper.view(1, 1, 3) * (0.90 + 0.18 * _smoothstep(-1.2, 1.2, brush))[..., None]
    halo = _periodic_blur(verd_crust, max(2.2, res / 110.0), max(2.2, res / 110.0)) * (1.0 - verd_crust)
    cuprite_w = (halo * 1.15 + runoff_streak * 0.52).clamp(0.0, 0.78)
    metal_col = torch.lerp(cu_col, c_cuprite.view(1, 1, 3), cuprite_w[..., None])

    bright_v = (
        _smoothstep(0.32, 0.90, front_hi * 0.62 + 0.44 * pat_grain + 0.28 * flake_hi)
        * _smoothstep(0.28, 0.76, verd_crust)
        + 0.34 * spall_pit * _smoothstep(-0.2, 1.1, pat_grain)
    ).clamp(0.0, 0.92)
    verd_col = torch.lerp(c_verd_dk, c_verd_lt, bright_v[..., None]) * (0.78 + 0.42 * _smoothstep(-1.4, 1.4, pat_grain)[..., None])
    verd_col = torch.lerp(verd_col, c_cuprite.view(1, 1, 3), (spall_pit * 0.48)[..., None])

    verd_m = _smoothstep(0.14, 0.56, verd_crust)
    albedo = torch.lerp(metal_col, verd_col, verd_m[..., None])
    albedo = (albedo * (0.48 + 0.52 * ao[..., None])).clamp(0.022, 0.88)

    metallic = torch.lerp(0.95 - 0.58 * cuprite_w, torch.zeros_like(verd_m), verd_m).clamp(0.0, 0.97)
    rough = torch.lerp(
        0.16 + 0.30 * cuprite_w + 0.05 * brush.clamp(-1.0, 1.0),
        0.86 + 0.09 * bright_v + 0.04 * spall_pit,
        verd_m,
    ).clamp(0.15, 0.96)
    _save_triplet(out_dir, "copper_verdigris_2k", albedo, normal, ao, rough, metallic)
    print(f"  copper_verdigris_2k   {time.perf_counter()-t0:.2f}s (riveted seam + 85-step dendritic Cu->Cu2O->verdigris PDE)")


def gen_galvanized_steel(out_dir: Path, res: int = 1024, seed: int = 1205):
    """Hot-dip galvanized steel: 3-tier crystallographic Voronoi zinc spangle + radial dendrites + white-rust PDE."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 380.0
    y_g, x_g = _axes(res)

    # 1. 3-tier irregular zinc crystal nucleation with subtle boundary wobble (crisp polygonal yet organic!)
    wob_x = 0.0022 * _multiscale(res, [(28, 28, 0.6), (72, 72, 0.4)], gen)
    wob_y = 0.0022 * _multiscale(res, [(28, 28, 0.6), (72, 72, 0.4)], gen)
    gap1, sp_tone1, sp_ori1 = _periodic_voronoi_crystals(res, cells=24, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wob_x, wob_y))
    gap2, sp_tone2, sp_ori2 = _periodic_voronoi_crystals(res, cells=48, jitter=0.88, gen=gen, device=DEVICE, warp_xy=(wob_x * 0.7, wob_y * 0.7))
    gap3, sp_tone3, sp_ori3 = _periodic_voronoi_crystals(res, cells=84, jitter=0.86, gen=gen, device=DEVICE)
    use_sub2 = (sp_tone1 < 0.42) & (gap1 > 0.025)
    gap = torch.where(use_sub2, torch.minimum(gap1, gap2), gap1)
    sp_tone = torch.where(use_sub2, sp_tone2, sp_tone1)
    sp_ori = torch.where(use_sub2, sp_ori2, sp_ori1)
    use_sub3 = (sp_tone < 0.28) & (gap > 0.02)
    gap = torch.where(use_sub3, torch.minimum(gap, gap3), gap)
    sp_tone = torch.where(use_sub3, sp_tone3, sp_tone)
    sp_ori = torch.where(use_sub3, sp_ori3, sp_ori)

    # Radial fern-dendrite crystallization needles radiating outward from per-cell nucleation centers!
    n_c = 24.0
    uc = ((x_g + wob_x) * n_c + 0.5).remainder(n_c)
    vc = ((y_g + wob_y) * n_c + 0.5).remainder(n_c)
    dx_c = uc.remainder(1.0) - 0.5
    dy_c = vc.remainder(1.0) - 0.5
    r_c = torch.sqrt(dx_c * dx_c + dy_c * dy_c + 1e-6)
    ang_c = torch.atan2(dy_c, dx_c) + sp_ori * (2.0 * math.pi)
    spokes = torch.cos(ang_c * 6.0) * 0.5 + 0.5
    side_branch = torch.sin((r_c * 34.0 + spokes * 1.4) * 2.0 * math.pi) * 0.5 + 0.5
    dendrite = (0.55 * spokes * (0.45 + 0.55 * side_branch) + 0.45 * torch.sin((x_g * torch.cos(sp_ori * math.pi) + y_g * torch.sin(sp_ori * math.pi)) * 260.0) * 0.5 + 0.225).clamp(0.0, 1.0)
    micro = _multiscale(res, [(120, 120, 0.45), (290, 290, 0.35), (560, 560, 0.20)], gen)

    # 2. Fast 45-step dendritic white-rust Zn5(CO3)2(OH)6 pitting corrosion PDE in sparse damp hollows
    sim_r = min(res, 256)
    grain_perm = _smoothstep(-1.2, 1.2, _multiscale(sim_r, [(20, 20, 0.38), (52, 52, 0.34), (110, 110, 0.28)], gen))
    hollows = _smoothstep(-0.9, 1.2, -_multiscale(sim_r, [(4, 4, 0.55), (10, 10, 0.45)], gen))
    nuc = _smoothstep(1.38, 2.05, _multiscale(sim_r, [(18, 18, 0.5), (48, 48, 0.5)], gen) + 0.55 * hollows)
    ox = (nuc * 0.40).clone()
    front = nuc.clone()
    for _ in range(45):
        lap_f = _periodic_laplacian(front)
        growth = (0.08 + 0.26 * grain_perm + 0.12 * hollows) * front * (1.0 - ox * 0.85)
        front = (front + 0.24 * (0.10 + 0.24 * grain_perm) * lap_f + 0.12 * growth - 0.04 * front * (ox > 0.72).float()).clamp(0.0, 1.0)
        ox = (ox + 0.026 * front).clamp(0.0, 1.0)
    wr_hi = _sample_periodic(ox, x_g, y_g).clamp(0.0, 1.0)
    white_rust = _smoothstep(0.28, 0.68, wr_hi + 0.18 * micro) * 0.88

    grain_seam = 1.0 - _smoothstep(0.0, 0.022, gap)
    h_mm = (0.16 * (sp_ori - 0.5) + 0.12 * dendrite * (0.45 + 0.55 * sp_tone) - 0.24 * grain_seam + 0.08 * micro) * (1.0 - white_rust) + 0.36 * white_rust * (0.75 + 0.25 * micro)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.0, hbao_strength=1.08, max_radius_mm=6.0)
    # Discrete +/-8 deg per-crystal crystallographic basal-plane tilt -> crisp abrupt facet reflections!
    n_v = normal * 2.0 - 1.0
    tilt_x = torch.cos(sp_ori * 2.0 * math.pi) * (0.140 * (1.0 - white_rust))
    tilt_y = torch.sin(sp_ori * 2.0 * math.pi) * (0.140 * (1.0 - white_rust))
    n_t = torch.stack([n_v[..., 0] + tilt_x, n_v[..., 1] + tilt_y, n_v[..., 2]], dim=-1)
    n_t = n_t / torch.linalg.norm(n_t, dim=-1, keepdim=True).clamp_min(1e-6)
    normal = (0.5 + 0.5 * n_t).clamp(0.0, 1.0)

    c_zn_dk = torch.tensor([0.38, 0.41, 0.45], device=DEVICE) ** 2.2
    c_zn_lt = torch.tensor([0.84, 0.86, 0.89], device=DEVICE) ** 2.2
    c_wrust = torch.tensor([0.78, 0.79, 0.76], device=DEVICE) ** 2.2
    zn_col = torch.lerp(c_zn_dk, c_zn_lt, (0.64 * sp_tone + 0.22 * sp_ori + 0.14 * dendrite).clamp(0, 1)[..., None])
    albedo = (torch.lerp(zn_col, c_wrust, (white_rust * 0.78)[..., None]) * (0.78 + 0.22 * ao[..., None])).clamp(0.024, 0.88)

    metallic = torch.lerp(torch.full_like(white_rust, 0.96), torch.full_like(white_rust, 0.08), white_rust).clamp(0.08, 0.97)
    rough = torch.lerp(
        (0.11 + 0.23 * (1.0 - sp_tone) + 0.06 * dendrite + 0.02 * micro).clamp(0.11, 0.36),
        (0.84 + 0.08 * micro.clamp(-0.5, 1.0)).clamp(0.80, 0.94),
        white_rust,
    ).clamp(0.11, 0.94)
    _save_triplet(out_dir, "galvanized_steel_2k", albedo.clamp(0.0, 1.0), normal, ao, rough, metallic)
    print(f"  galvanized_steel_2k   {time.perf_counter()-t0:.2f}s (3-tier Voronoi zinc spangles + radial dendrites + white-rust PDE)")


def gen_woven_canvas(out_dir: Path, res: int = 1024, seed: int = 1206):
    """Heavy 2-ply waxed cotton duck canvas: twisted yarns, ring-spun slubs, deep inter-yarn HBAO & scuffed fold breaks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 180.0
    y_g, x_g = _axes(res)

    # Organic loom tension wander + crisp 54-thread density so 2-ply twist reads clearly at 1024^2
    wx = 0.0055 * _multiscale(res, [(6, 6, 0.6), (18, 18, 0.4)], gen)
    wy = 0.0055 * _multiscale(res, [(6, 6, 0.6), (18, 18, 0.4)], gen)
    n_threads = 54.0
    u = (x_g + wx) * n_threads
    v = (y_g + wy) * n_threads
    iu, iv = u.floor(), v.floor()
    fu, fv = u - iu, v - iv
    parity = ((iu + iv).long() % 2).float()

    # Per-yarn ring-spun cotton slub thickness & tone variation
    slub_u = 0.84 + 0.34 * _multiscale(res, [(27, 4, 0.6), (54, 10, 0.4)], gen).clamp(-1.0, 1.0) * 0.5
    slub_v = 0.84 + 0.34 * _multiscale(res, [(4, 27, 0.6), (10, 54, 0.4)], gen).clamp(-1.0, 1.0) * 0.5

    # Over-under cylindrical 2-ply helical twisted cotton yarns
    pu = ((fu - 0.5) / (0.46 * slub_u).clamp(0.32, 0.50)).clamp(-1.0, 1.0)
    pv = ((fv - 0.5) / (0.46 * slub_v).clamp(0.32, 0.50)).clamp(-1.0, 1.0)
    warp_arch = torch.sqrt((1.0 - pu * pu).clamp_min(0.0)) * (0.48 + 0.52 * torch.sin((fv + 0.5 * parity) * math.pi).clamp_min(0.0))
    weft_arch = torch.sqrt((1.0 - pv * pv).clamp_min(0.0)) * (0.48 + 0.52 * torch.sin((fu + 0.5 * (1.0 - parity)) * math.pi).clamp_min(0.0))
    warp_twist = 0.22 * torch.sin((v * 5.0 + fu * 2.5) * math.pi)
    weft_twist = 0.22 * torch.sin((u * 5.0 + fv * 2.5) * math.pi)

    h_warp = warp_arch * (1.0 + warp_twist)
    h_weft = weft_arch * (1.0 + weft_twist)
    is_warp = h_warp >= h_weft
    yarn_h = torch.maximum(h_warp, h_weft)

    # Sharp angular waxed-canvas fold crease break marks!
    fold_raw = _multiscale(res, [(3, 4, 0.58), (8, 9, 0.42)], gen)
    fold_crease = _smoothstep(0.18, 0.015, fold_raw.abs())
    fuzz = _multiscale(res, [(180, 180, 0.5), (420, 420, 0.5)], gen)
    h_mm = 1.9 * fold_raw + 1.25 * yarn_h + 0.14 * fuzz - 0.45 * fold_crease
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.32, max_radius_mm=6.5)

    # Warm olive-khaki waxed duck canvas with bright pale scuffed crease break marks
    c_warp = torch.tensor([0.45, 0.41, 0.31], device=DEVICE) ** 2.2
    c_weft = torch.tensor([0.39, 0.35, 0.27], device=DEVICE) ** 2.2
    c_scuff = torch.tensor([0.66, 0.61, 0.49], device=DEVICE) ** 2.2
    alb = torch.where(is_warp[..., None], c_warp, c_weft)
    alb = alb * (0.86 + 0.24 * _smoothstep(-1.2, 1.2, fold_raw)[..., None] + 0.12 * (slub_u - 0.84)[..., None] + 0.09 * fuzz[..., None]).clamp(0.68, 1.32)
    alb = torch.lerp(alb, c_scuff, (fold_crease * (0.48 + 0.24 * _smoothstep(-0.6, 1.2, fuzz)))[..., None])
    albedo = (alb * (0.38 + 0.62 * ao[..., None])).clamp(0.020, 0.88)
    rough = (0.88 - 0.14 * yarn_h + 0.07 * fold_crease + 0.05 * fuzz).clamp(0.66, 0.98)
    _save_triplet(out_dir, "woven_canvas_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  woven_canvas_2k       {time.perf_counter()-t0:.2f}s (2-ply twisted cotton duck, slubs & waxed fold creases)")


def generate_masonry_metal_suite(out_dir: Path, res: int = 1024):
    """Generate all 6 seamless CUDA masonry, coating, metal & fabric PBR triplets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_weathered_brick(out_dir, res=res)
    gen_terracotta_tiles(out_dir, res=res)
    gen_peeling_painted_wood(out_dir, res=res)
    gen_copper_verdigris(out_dir, res=res)
    gen_galvanized_steel(out_dir, res=res)
    gen_woven_canvas(out_dir, res=res)
