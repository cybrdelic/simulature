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
from simulature.mechanics.fracture_wear import simulate_progressive_wear


def gen_weathered_brick(out_dir: Path, res: int = 1024, seed: int = 1201):
    """Running-bond kiln-fired weathered clay brick + recessed sandy lime mortar + edge spalling + CaCO3 efflorescence."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0
    y_g, x_g = _axes(res)

    n_rows, n_cols = 14, 6
    ry = (y_g * n_rows + 0.5).remainder(float(n_rows))
    r_idx = ry.floor().long()
    r_loc = ry - r_idx.float()
    cx = (x_g * n_cols + 0.25 + (r_idx.float() % 2.0) * 0.5).remainder(float(n_cols))
    c_idx = cx.floor().long() % n_cols
    c_loc = cx - cx.floor()
    bid = r_idx * n_cols + c_idx
    n_b = n_rows * n_cols

    # Per-brick kiln-firing temperature variation, slight mason set-out jitter & face roughness
    b_kiln = torch.rand((n_b,), generator=gen, device=DEVICE)
    b_val = 0.72 + 0.48 * torch.rand((n_b,), generator=gen, device=DEVICE)
    b_proud = (torch.rand((n_b,), generator=gen, device=DEVICE) - 0.5) * 2.4

    # Slightly wavy organic hand-laid mortar joints
    wob = _multiscale(res, [(16, 16, 0.6), (48, 48, 0.4)], gen)
    spall_n = _multiscale(res, [(24, 24, 0.45), (68, 68, 0.35), (170, 170, 0.20)], gen)
    # Wire-cut horizontal clay drag striations + sandy clay pore pits
    clay_drag = _multiscale(res, [(12, 84, 0.55), (28, 220, 0.45)], gen)
    clay_grit = _multiscale(res, [(140, 140, 0.5), (340, 340, 0.5)], gen)

    dy_e = torch.minimum(r_loc, 1.0 - r_loc)
    dx_e = torch.minimum(c_loc, 1.0 - c_loc)
    j_y = (1.0 - _smoothstep(0.055, 0.115, dy_e + 0.015 * wob)).clamp(0.0, 1.0)
    j_x = (1.0 - _smoothstep(0.024, 0.052, dx_e + 0.008 * wob)).clamp(0.0, 1.0)
    mortar = torch.maximum(j_y, j_x)
    brick_m = 1.0 - mortar
    edge_zone = (1.0 - _smoothstep(0.05, 0.22, torch.minimum(dy_e * 1.1, dx_e * 2.4))) * brick_m
    spall = _smoothstep(0.90, 1.85, spall_n) * edge_zone

    # Recessed sandy mortar joint (-7.5 mm) vs proud wire-cut brick faces + chipped corners
    h_mm = (
        brick_m * (6.5 + b_proud[bid] + 0.95 * clay_drag + 0.55 * clay_grit - 4.2 * spall)
        + mortar * (0.8 + 0.75 * clay_grit)
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.26, max_radius_mm=24.0)

    # Kiln-fired clay color spectrum: pale terracotta -> classic red-rust -> dark smoked clinker brick
    c_terra = torch.tensor([0.46, 0.20, 0.12], device=DEVICE) ** 2.2
    c_rust = torch.tensor([0.34, 0.135, 0.082], device=DEVICE) ** 2.2
    c_clink = torch.tensor([0.16, 0.095, 0.075], device=DEVICE) ** 2.2
    bk = b_kiln[bid]
    b_rgb = torch.where(
        (bk < 0.55)[..., None],
        torch.lerp(c_terra, c_rust, (bk / 0.55).clamp(0, 1)[..., None]),
        torch.lerp(c_rust, c_clink, ((bk - 0.55) / 0.45).clamp(0, 1)[..., None]),
    ) * b_val[bid][..., None] * (1.0 + 0.14 * clay_drag[..., None] + 0.10 * clay_grit[..., None]).clamp(0.65, 1.35)
    # Spalled corners expose brighter raw orange-red inner clay core!
    b_rgb = torch.lerp(b_rgb, torch.tensor([0.52, 0.23, 0.13], device=DEVICE) ** 2.2, (spall * 0.72)[..., None])

    # White capillary CaCO3 efflorescence blooming near damp mortar joints
    effl = _smoothstep(0.35, 1.45, _multiscale(res, [(8, 8, 0.6), (26, 26, 0.4)], gen)) * edge_zone * 0.52
    b_rgb = torch.lerp(b_rgb, torch.tensor([0.74, 0.72, 0.66], device=DEVICE) ** 2.2, effl[..., None])

    c_mortar = torch.tensor([0.48, 0.45, 0.39], device=DEVICE) ** 2.2 * (0.85 + 0.30 * clay_grit.clamp(-0.6, 0.8)[..., None])
    albedo = torch.lerp(c_mortar, b_rgb, brick_m[..., None]) * (0.45 + 0.55 * ao[..., None])
    rough = torch.lerp(torch.full_like(mortar, 0.94), (0.82 - 0.08 * bk + 0.08 * clay_grit + 0.10 * effl), brick_m).clamp(0.62, 0.97)
    _save_triplet(out_dir, "weathered_brick_2k", albedo.clamp(0.0, 1.0), normal, ao, rough, torch.zeros_like(rough))
    print(f"  weathered_brick_2k    {time.perf_counter()-t0:.2f}s (kiln-fired running bond + mortar + spalling + efflorescence)")


def gen_terracotta_tiles(out_dir: Path, res: int = 1024, seed: int = 1202):
    """Overlapping Spanish Mission barrel terracotta roof tiles + weathered clay slip-glaze & trough lichen/moss."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1500.0
    y_g, x_g = _axes(res)

    n_rows, n_cols = 5, 8
    ry = y_g * n_rows
    r_idx = ry.floor().long()
    r_loc = ry - r_idx.float()
    cx = x_g * n_cols
    c_idx = cx.floor().long()
    c_loc = cx - c_idx.float()
    tid = r_idx * n_cols + c_idx
    n_t = n_rows * n_cols

    t_hue = torch.rand((n_t,), generator=gen, device=DEVICE)
    t_val = 0.74 + 0.44 * torch.rand((n_t,), generator=gen, device=DEVICE)

    # Semi-cylindrical Spanish barrel arch + overlapping vertical butt drop + trough drainage channel
    barrel = torch.sin(c_loc * math.pi).clamp_min(0.0) ** 0.72
    trough = 1.0 - barrel
    overlap_step = _smoothstep(0.0, 0.08, r_loc) * (0.65 + 0.35 * r_loc)
    butt_shadow = torch.exp(-r_loc * 14.0)
    clay_mic = _multiscale(res, [(24, 24, 0.4), (96, 96, 0.35), (260, 260, 0.25)], gen)
    h_mm = (26.0 * barrel + 8.5 * overlap_step + 0.65 * clay_mic) - 10.0 * butt_shadow
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.32, hbao_strength=1.28, max_radius_mm=34.0)
    ao = (ao * (1.0 - 0.55 * butt_shadow)).clamp(0.10, 1.0)

    c_bright = torch.tensor([0.64, 0.28, 0.135], device=DEVICE) ** 2.2
    c_aged = torch.tensor([0.38, 0.19, 0.105], device=DEVICE) ** 2.2
    c_sun = torch.tensor([0.58, 0.37, 0.22], device=DEVICE) ** 2.2
    alb = torch.lerp(c_aged, c_bright, t_hue[tid][..., None]) * t_val[tid][..., None]
    # Kiln-fire mottle, smoky rainwater drip stains below overlap lips & lush velvety trough moss + gold crustose lichen!
    mottle_t = _smoothstep(-1.1, 1.3, _multiscale(res, [(8, 8, 0.55), (24, 24, 0.45)], gen))
    alb = alb * (0.82 + 0.32 * mottle_t[..., None])
    alb = torch.lerp(alb, c_sun, (barrel * 0.26)[..., None])
    drip_soot = torch.exp(-r_loc * 6.5) * _smoothstep(-0.2, 1.2, _multiscale(res, [(28, 6, 0.6), (72, 14, 0.4)], gen)) * 0.42
    alb = alb * (1.0 - drip_soot[..., None])
    moss_trough = _smoothstep(0.22, 1.20, _multiscale(res, [(16, 16, 0.55), (52, 52, 0.45)], gen)) * (trough ** 1.15)
    lichen_gold = _smoothstep(1.15, 1.95, _multiscale(res, [(34, 34, 0.55), (96, 96, 0.45)], gen)) * barrel * 0.65
    alb = torch.lerp(alb, torch.tensor([0.16, 0.24, 0.075], device=DEVICE) ** 2.2, (moss_trough * 0.78)[..., None])
    alb = torch.lerp(alb, torch.tensor([0.68, 0.58, 0.24], device=DEVICE) ** 2.2, (lichen_gold * 0.55)[..., None])
    albedo = (alb * (1.0 + 0.10 * clay_mic[..., None]).clamp(0.7, 1.3) * (0.44 + 0.56 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.70 - 0.16 * barrel + 0.22 * moss_trough + 0.08 * lichen_gold + 0.06 * clay_mic).clamp(0.42, 0.96)
    _save_triplet(out_dir, "terracotta_tiles_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  terracotta_tiles_2k   {time.perf_counter()-t0:.2f}s (Spanish barrel geometry + weathered clay slip + trough moss)")


def gen_peeling_painted_wood(out_dir: Path, res: int = 1024, seed: int = 1203):
    """Multi-layer coastal painted clapboard: Simulature wood grain -> primer -> sun-blistered peeling paint along grain."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0
    y_g, x_g = _axes(res)

    # 1. Generate real Simulature wood substrate beneath the paint!
    with tempfile.TemporaryDirectory() as td:
        wdir = Path(td) / "sub_wood"
        generate_wood_pbr(
            WoodRecipe(species="scots_pine", cut="flat", res_x=res, res_y=res, knots=1, finish="raw", wear_level=0.65, drying_checks=0.72, seed=seed),
            wdir,
        )
        w_srgb = torch.from_numpy(np.asarray(Image.open(wdir / "basecolor.png").convert("RGB"), np.float32) / 255.0).to(DEVICE)
        w_lin = w_srgb.clamp(0.0, 1.0) ** 2.2
        w_h = torch.from_numpy(np.asarray(Image.open(wdir / "height16.png"), np.float32) / 65535.0).to(DEVICE) * 3.5

    # Crisp horizontal overlapping weathered clapboard bevel siding (6 distinct planks!)
    n_boards = 6
    by = (y_g * n_boards).remainder(1.0)
    b_idx = (y_g * n_boards).floor().long().clamp(0, n_boards - 1)
    # Per-plank slight tonal & butt-joint variation
    b_shift = torch.rand((n_boards,), generator=gen, device=DEVICE)
    butt_x = (x_g + b_shift[b_idx]).remainder(1.0)
    butt_gap = torch.exp(-torch.minimum(butt_x, 1.0 - butt_x) * 140.0)
    # Sharp lower shadow lip where each upper clapboard overlaps the board below
    lap_drop = torch.exp(-by * 34.0)
    board_wedge = by * 10.5 - lap_drop * 9.5 - butt_gap * 3.8
    h_board = w_h + board_wedge

    # Classic weathered coastal seafoam-teal alkyd paint topcoat over white primer & silvered pine grain
    c_paint = torch.tensor([0.28, 0.47, 0.45], device=DEVICE) ** 2.2
    c_primer = torch.tensor([0.74, 0.72, 0.66], device=DEVICE) ** 2.2
    paint_var = 0.88 + 0.22 * _smoothstep(-1.2, 1.2, _multiscale(res, [(6, 18, 0.6), (18, 48, 0.4)], gen))
    topcoat_lin = (c_paint.view(1, 1, 3) * paint_var[..., None]).clamp(0.0, 1.0)
    topcoat_rgh = torch.full((res, res), 0.44, device=DEVICE)

    # 2. Grain-aligned horizontal paint blistering & crisp raised curling paint-chip boundaries!
    grain_drive = _multiscale(res, [(5, 16, 0.48), (14, 42, 0.34), (42, 110, 0.18)], gen)
    # Moisture concentrates along the lower lap edge of each clapboard -> peels fastest near board bottoms!
    edge_moisture = 0.42 * torch.exp(-by * 4.5) + 0.20 * torch.exp(-(1.0 - by) * 9.0)
    peel_score = grain_drive + edge_moisture + 0.18 * (w_h - w_h.mean()) / w_h.std().clamp_min(1e-3)
    peeled = torch.sigmoid((peel_score - 0.58) * 26.0)
    # Narrow exposed white primer ring + crisp upturned curled paint chip lip (+2.2 mm!) right around tear edges
    peel_blur = _periodic_blur(peeled, max(1.4, res / 260.0), max(1.4, res / 260.0))
    curl_lip = ((peel_blur - peeled).clamp_min(0.0) * 5.2).clamp(0.0, 1.0) * (1.0 - peeled)
    primer_ring = ((peeled - peel_blur).clamp_min(0.0) * 4.5).clamp(0.0, 1.0)
    # Paint film step thickness + lifted curl edges casting sharp micro-AO shadows onto bare wood!
    paint_coat_h = (1.0 - peeled) * 1.45 + curl_lip * 2.35
    h_mm = h_board + paint_coat_h

    w_luma = (0.2126 * w_lin[..., 0] + 0.7152 * w_lin[..., 1] + 0.0722 * w_lin[..., 2])[..., None]
    silver_wood = torch.lerp(w_lin, w_luma * torch.tensor([1.12, 1.08, 1.02], device=DEVICE) + 0.045, 0.52)
    albedo = torch.lerp(topcoat_lin, silver_wood, peeled[..., None])
    albedo = torch.lerp(albedo, c_primer.view(1, 1, 3), (primer_ring * 0.75)[..., None])
    # Subtle chalky bleached highlight right along curled peeling chip rims
    albedo = torch.lerp(albedo, c_primer.view(1, 1, 3), (curl_lip * 0.35)[..., None])

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.20, hbao_strength=1.32, max_radius_mm=22.0)
    ao = (ao * (1.0 - 0.62 * lap_drop) * (1.0 - 0.45 * butt_gap)).clamp(0.08, 1.0)
    albedo = (albedo * (0.46 + 0.54 * ao[..., None])).clamp(0.0, 1.0)
    rough = torch.lerp(topcoat_rgh, torch.full_like(peeled, 0.88), peeled * 0.85).clamp(0.28, 0.96)
    _save_triplet(out_dir, "peeling_painted_wood_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  peeling_painted_wood  {time.perf_counter()-t0:.2f}s (clapboard planks + sharp curled peeling paint + primer)")


def gen_copper_verdigris(out_dir: Path, res: int = 1024, seed: int = 1204):
    """Electrochemical architectural copper oxidation: standing seams -> Cu2O cuprite -> smooth gravity-advected verdigris."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 700.0
    y_g, x_g = _axes(res)

    # Architectural rolled copper sheet with subtle horizontal solder seam + oil-canning waves + micro brush grain
    wave = _multiscale(res, [(3, 3, 0.6), (8, 8, 0.4)], gen)
    brush = _multiscale(res, [(18, 220, 0.55), (42, 460, 0.45)], gen)
    seam_y = (y_g * 2.0 + 0.12).remainder(1.0)
    seam_ridge = torch.exp(-torch.minimum(seam_y, 1.0 - seam_y) * 90.0)

    # Smooth gravity-advected rainwater runoff pooling beneath horizontal seams & sheet ripples (zero noisy pixel clusters!)
    seed_src = (
        _smoothstep(0.25, 1.35, _multiscale(res, [(10, 4, 0.55), (26, 8, 0.45)], gen))
        * (0.35 + 0.65 * torch.exp(-seam_y * 6.5))
    )
    # Asymmetric downward gravity smear along +Y (exponential runoff tail!)
    k_len = max(21, res // 16)
    dy_k = torch.arange(k_len, device=DEVICE, dtype=torch.float32)
    kern_down = torch.exp(-dy_k / max(6.0, k_len * 0.32))
    kern_down = kern_down / kern_down.sum()
    src_pad = F.pad(seed_src[None, None], (0, 0, k_len - 1, 0), mode="circular")
    runoff = F.conv2d(src_pad, kern_down.flip(0).view(1, 1, k_len, 1))[0, 0]
    runoff = _periodic_blur(runoff, max(1.0, res / 340.0), max(2.2, res / 180.0))

    patina_micro = _multiscale(res, [(48, 48, 0.50), (140, 140, 0.50)], gen)
    oxide_drive = _smoothstep(0.08, 0.72, runoff * 1.35 + 0.14 * wave + 0.10 * patina_micro)
    verdigris = _smoothstep(0.36, 0.78, oxide_drive + 0.10 * patina_micro)
    cuprite = (_smoothstep(0.10, 0.58, oxide_drive) * (1.0 - verdigris)).clamp(0.0, 1.0)
    bare_cu = (1.0 - _smoothstep(0.06, 0.44, oxide_drive)).clamp(0.0, 1.0)

    h_mm = 1.5 * wave + 2.4 * seam_ridge + 0.14 * brush + 0.85 * verdigris * (0.72 + 0.28 * patina_micro)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.14, max_radius_mm=16.0)

    c_copper = torch.tensor([0.93, 0.56, 0.37], device=DEVICE) ** 2.2
    c_cuprite = torch.tensor([0.27, 0.135, 0.082], device=DEVICE) ** 2.2
    c_verd_dk = torch.tensor([0.16, 0.44, 0.36], device=DEVICE) ** 2.2
    c_verd_lt = torch.tensor([0.38, 0.69, 0.57], device=DEVICE) ** 2.2

    verd_col = torch.lerp(c_verd_dk, c_verd_lt, _smoothstep(-0.9, 1.1, patina_micro + 0.6 * runoff)[..., None])
    alb = torch.lerp(c_cuprite.view(1, 1, 3), c_copper.view(1, 1, 3) * (0.94 + 0.12 * brush[..., None]), bare_cu[..., None])
    alb = torch.lerp(alb, verd_col, verdigris[..., None])
    albedo = (alb * (0.58 + 0.42 * ao[..., None])).clamp(0.0, 1.0)

    metallic = (0.96 * bare_cu + 0.32 * cuprite * (1.0 - verdigris)).clamp(0.0, 0.97)
    rough = (0.20 * bare_cu + 0.52 * cuprite + 0.88 * verdigris + 0.03 * patina_micro).clamp(0.14, 0.95)
    _save_triplet(out_dir, "copper_verdigris_2k", albedo, normal, ao, rough, metallic)
    print(f"  copper_verdigris_2k   {time.perf_counter()-t0:.2f}s (seamed Cu -> Cu2O -> gravity-advected verdigris runoff)")


def gen_galvanized_steel(out_dir: Path, res: int = 1024, seed: int = 1205):
    """Hot-dip galvanized steel: razor-sharp crystallographic Voronoi zinc spangle + oriented basal facets & dendrites."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 380.0
    y_g, x_g = _axes(res)

    # Sharp polygonal zinc solidification crystals (primary coarse + secondary twin-nucleation spangles!)
    gap1, sp_tone1, sp_ori1 = _periodic_voronoi_crystals(res, cells=20, jitter=0.88, gen=gen, device=DEVICE)
    gap2, sp_tone2, sp_ori2 = _periodic_voronoi_crystals(res, cells=38, jitter=0.86, gen=gen, device=DEVICE)
    use_sub = (sp_tone1 < 0.36) & (gap1 > 0.03)
    gap = torch.where(use_sub, torch.minimum(gap1, gap2), gap1)
    sp_tone = torch.where(use_sub, sp_tone2, sp_tone1)
    sp_ori = torch.where(use_sub, sp_ori2, sp_ori1)

    # Fine parallel dendritic crystallization needles oriented uniquely inside every crystal grain!
    ang = sp_ori * math.pi
    dend_u = (x_g * torch.cos(ang) + y_g * torch.sin(ang)) * 220.0
    dendrite = torch.sin(dend_u) * 0.5 + 0.5
    micro = _multiscale(res, [(90, 90, 0.5), (260, 260, 0.5)], gen)
    # Subtle localized powdery white zinc-carbonate oxidation bloom (kept sparse so metal facets dominate!)
    white_rust = _smoothstep(1.45, 2.25, _multiscale(res, [(12, 12, 0.55), (36, 36, 0.45)], gen)) * 0.65

    # Razor-sharp grain boundary grooves (no blur across crystal edges -> true metallic spangle!)
    grain_seam = 1.0 - _smoothstep(0.0, 0.025, gap)
    h_mm = 0.16 * (sp_ori - 0.5) + 0.11 * dendrite * (0.45 + 0.55 * sp_tone) - 0.22 * grain_seam + 0.18 * white_rust
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.0, hbao_strength=1.04, max_radius_mm=6.0)
    # Discrete +/-7.5 deg per-crystal crystallographic basal-plane tilt -> crisp abrupt facet reflections!
    n_v = normal * 2.0 - 1.0
    tilt_x = torch.cos(sp_ori * 2.0 * math.pi) * (0.132 * (1.0 - white_rust))
    tilt_y = torch.sin(sp_ori * 2.0 * math.pi) * (0.132 * (1.0 - white_rust))
    n_t = torch.stack([n_v[..., 0] + tilt_x, n_v[..., 1] + tilt_y, n_v[..., 2]], dim=-1)
    n_t = n_t / torch.linalg.norm(n_t, dim=-1, keepdim=True).clamp_min(1e-6)
    normal = (0.5 + 0.5 * n_t).clamp(0.0, 1.0)

    c_zn_dk = torch.tensor([0.42, 0.45, 0.49], device=DEVICE) ** 2.2
    c_zn_lt = torch.tensor([0.84, 0.86, 0.89], device=DEVICE) ** 2.2
    c_wrust = torch.tensor([0.78, 0.79, 0.77], device=DEVICE) ** 2.2
    zn_col = torch.lerp(c_zn_dk, c_zn_lt, (0.68 * sp_tone + 0.20 * sp_ori + 0.12 * dendrite).clamp(0, 1)[..., None])
    albedo = torch.lerp(zn_col, c_wrust, (white_rust * 0.65)[..., None]) * (0.86 + 0.14 * ao[..., None])

    metallic = (0.96 - 0.68 * white_rust).clamp(0.20, 0.97)
    rough = (0.12 + 0.34 * (1.0 - sp_tone) + 0.08 * dendrite + 0.58 * white_rust + 0.02 * micro).clamp(0.11, 0.90)
    _save_triplet(out_dir, "galvanized_steel_2k", albedo.clamp(0.0, 1.0), normal, ao, rough, metallic)
    print(f"  galvanized_steel_2k   {time.perf_counter()-t0:.2f}s (sharp Voronoi zinc spangles + basal tilts + dendrites)")


def gen_woven_canvas(out_dir: Path, res: int = 1024, seed: int = 1206):
    """Heavy duck-woven canvas fabric: interwoven warp/weft twisted spun yarns + micro-fuzz & fold wear."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 180.0
    y_g, x_g = _axes(res)

    # Slight organic loom tension wander (never rigid mathematical checkerboard!)
    wx = 0.0045 * _multiscale(res, [(6, 6, 0.6), (18, 18, 0.4)], gen)
    wy = 0.0045 * _multiscale(res, [(6, 6, 0.6), (18, 18, 0.4)], gen)
    n_threads = 68.0
    u = (x_g + wx) * n_threads
    v = (y_g + wy) * n_threads
    iu, iv = u.floor(), v.floor()
    fu, fv = u - iu, v - iv
    parity = ((iu + iv).long() % 2).float()

    # Over-under cylindrical yarn cross-sections with helical spun fiber ply twist!
    warp_arch = torch.sin(fu * math.pi).clamp_min(0.0) * (0.55 + 0.45 * torch.sin((fv + 0.5 * parity) * math.pi).clamp_min(0.0))
    weft_arch = torch.sin(fv * math.pi).clamp_min(0.0) * (0.55 + 0.45 * torch.sin((fu + 0.5 * (1.0 - parity)) * math.pi).clamp_min(0.0))
    warp_twist = 0.14 * torch.sin((v * 5.0 + fu * 2.5) * math.pi)
    weft_twist = 0.14 * torch.sin((u * 5.0 + fv * 2.5) * math.pi)

    h_warp = warp_arch * (1.0 + warp_twist)
    h_weft = weft_arch * (1.0 + weft_twist)
    is_warp = h_warp >= h_weft
    yarn_h = torch.maximum(h_warp, h_weft)
    # Soft macro cloth crease & cotton micro-fuzz
    fold = _multiscale(res, [(3, 4, 0.65), (9, 10, 0.35)], gen)
    fuzz = _multiscale(res, [(180, 180, 0.5), (420, 420, 0.5)], gen)
    h_mm = 1.8 * fold + 1.05 * yarn_h + 0.12 * fuzz
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.22, max_radius_mm=6.0)

    # Warm natural unbleached khaki-olive canvas with subtle warp/weft yarn dye contrast & sun-faded crease ridges
    c_warp = torch.tensor([0.46, 0.42, 0.33], device=DEVICE) ** 2.2
    c_weft = torch.tensor([0.41, 0.37, 0.29], device=DEVICE) ** 2.2
    alb = torch.where(is_warp[..., None], c_warp, c_weft)
    alb = alb * (0.90 + 0.18 * _smoothstep(-1.2, 1.2, fold)[..., None] + 0.08 * fuzz[..., None]).clamp(0.7, 1.28)
    albedo = (alb * (0.48 + 0.52 * ao[..., None])).clamp(0.0, 1.0)
    rough = (0.92 - 0.06 * yarn_h + 0.05 * fuzz).clamp(0.78, 0.98)
    _save_triplet(out_dir, "woven_canvas_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  woven_canvas_2k       {time.perf_counter()-t0:.2f}s (interwoven warp/weft twisted yarns + fold wear)")


def generate_masonry_metal_suite(out_dir: Path, res: int = 1024):
    """Generate all 6 seamless CUDA masonry, coating, metal & fabric PBR triplets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_weathered_brick(out_dir, res=res)
    gen_terracotta_tiles(out_dir, res=res)
    gen_peeling_painted_wood(out_dir, res=res)
    gen_copper_verdigris(out_dir, res=res)
    gen_galvanized_steel(out_dir, res=res)
    gen_woven_canvas(out_dir, res=res)
