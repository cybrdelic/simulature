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

    # Horizontal weathered clapboard lap seams (6 siding boards)
    n_boards = 6
    by = (y_g * n_boards).remainder(1.0)
    lap_drop = torch.exp(-by * 24.0)
    h_board = w_h + by * 5.2 - lap_drop * 4.5

    # Sun-weathered California coastal seafoam-teal alkyd paint topcoat over silvered wood
    c_paint = torch.tensor([0.34, 0.50, 0.48], device=DEVICE) ** 2.2
    paint_var = 0.90 + 0.20 * _smoothstep(-1.2, 1.2, _multiscale(res, [(5, 5, 0.6), (18, 18, 0.4)], gen))
    topcoat_lin = (c_paint.view(1, 1, 3) * paint_var[..., None]).clamp(0.0, 1.0)
    topcoat_rgh = torch.full((res, res), 0.52, device=DEVICE)

    # 2. Run Simulature's GPU progressive paint-peel delamination solver coupled to wood grain & clapboard edge!
    wear = simulate_progressive_wear(
        topcoat_lin, topcoat_rgh, h_board, mode="paint_peel", wear_intensity=0.72, years=22.0, tile_mm=tile_mm, seed=seed + 19
    )
    peeled = wear["wear_mask"]
    # Where paint peeled completely off, reveal the real silver-weathered Simulature wood grain beneath!
    w_luma = (0.2126 * w_lin[..., 0] + 0.7152 * w_lin[..., 1] + 0.0722 * w_lin[..., 2])[..., None]
    silver_wood = torch.lerp(w_lin, w_luma * torch.tensor([1.15, 1.12, 1.05], device=DEVICE) + 0.05, 0.58)
    albedo = torch.lerp(wear["albedo_lin"], silver_wood, (peeled * 0.84)[..., None])
    h_mm = wear["height_mm"]
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.22, max_radius_mm=20.0)
    ao = (ao * (1.0 - 0.52 * lap_drop)).clamp(0.10, 1.0)
    albedo = (albedo * (0.50 + 0.50 * ao[..., None])).clamp(0.0, 1.0)
    rough = torch.lerp(wear["roughness"], torch.full_like(peeled, 0.88), peeled * 0.65).clamp(0.28, 0.96)
    _save_triplet(out_dir, "peeling_painted_wood_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  peeling_painted_wood  {time.perf_counter()-t0:.2f}s (Simulature wood + primer + curled peeling paint)")


def gen_copper_verdigris(out_dir: Path, res: int = 1024, seed: int = 1204):
    """Electrochemical architectural copper oxidation: rolled Cu -> cuprite Cu2O -> gravity-streaked green verdigris."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 600.0

    # Rolled sheet copper subtle oil-canning waves + micro brush grain
    wave = _multiscale(res, [(3, 3, 0.6), (8, 8, 0.4)], gen)
    brush = _multiscale(res, [(18, 220, 0.55), (42, 460, 0.45)], gen)
    # Gravity rainwater wash driving Cu2O -> Cu4SO4(OH)6 brochantite green verdigris streaks!
    streak = _multiscale(res, [(16, 4, 0.45), (42, 9, 0.35), (110, 22, 0.20)], gen)
    patina_micro = _multiscale(res, [(64, 64, 0.45), (190, 190, 0.55)], gen)
    oxide_drive = _smoothstep(-0.25, 1.35, 0.55 * streak + 0.30 * wave + 0.25 * patina_micro)
    verdigris = _smoothstep(0.42, 0.88, oxide_drive + 0.22 * patina_micro)
    cuprite = (_smoothstep(0.12, 0.62, oxide_drive) * (1.0 - verdigris)).clamp(0.0, 1.0)
    bare_cu = (1.0 - _smoothstep(0.08, 0.48, oxide_drive)).clamp(0.0, 1.0)

    h_mm = 1.6 * wave + 0.14 * brush + 0.95 * verdigris * (0.65 + 0.45 * patina_micro)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.12, max_radius_mm=14.0)

    c_copper = torch.tensor([0.92, 0.56, 0.38], device=DEVICE) ** 2.2
    c_cuprite = torch.tensor([0.28, 0.14, 0.085], device=DEVICE) ** 2.2
    c_verd_dk = torch.tensor([0.18, 0.44, 0.36], device=DEVICE) ** 2.2
    c_verd_lt = torch.tensor([0.40, 0.68, 0.56], device=DEVICE) ** 2.2

    verd_col = torch.lerp(c_verd_dk, c_verd_lt, _smoothstep(-1.0, 1.2, patina_micro + 0.4 * streak)[..., None])
    alb = torch.lerp(c_cuprite.view(1, 1, 3), c_copper.view(1, 1, 3) * (0.94 + 0.12 * brush[..., None]), bare_cu[..., None])
    alb = torch.lerp(alb, verd_col, verdigris[..., None])
    albedo = (alb * (0.58 + 0.42 * ao[..., None])).clamp(0.0, 1.0)

    metallic = (0.96 * bare_cu + 0.32 * cuprite * (1.0 - verdigris)).clamp(0.0, 0.97)
    rough = (0.24 * bare_cu + 0.54 * cuprite + 0.88 * verdigris + 0.04 * patina_micro).clamp(0.18, 0.95)
    _save_triplet(out_dir, "copper_verdigris_2k", albedo, normal, ao, rough, metallic)
    print(f"  copper_verdigris_2k   {time.perf_counter()-t0:.2f}s (Cu -> Cu2O cuprite -> gravity verdigris patina)")


def gen_galvanized_steel(out_dir: Path, res: int = 1024, seed: int = 1205):
    """Hot-dip galvanized steel: crystallographic Voronoi zinc spangle + dendritic grain glint + subtle white-rust."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 420.0
    y_g, x_g = _axes(res)

    # Sharp polygonal zinc solidification crystal grains (spangle!)
    gap, sp_tone, sp_ori = _periodic_voronoi_crystals(res, cells=28, jitter=0.86, gen=gen, device=DEVICE)
    # Within each crystal grain, fine parallel dendritic crystallization needles oriented at sp_ori*pi!
    ang = sp_ori * math.pi
    dend_u = (x_g * torch.cos(ang) + y_g * torch.sin(ang)) * 180.0
    dendrite = torch.sin(dend_u) * 0.5 + 0.5
    micro = _multiscale(res, [(90, 90, 0.5), (260, 260, 0.5)], gen)
    # Subtle powdery white zinc-carbonate oxidation bloom
    white_rust = _smoothstep(1.15, 2.05, _multiscale(res, [(12, 12, 0.55), (36, 36, 0.45)], gen))

    # Each zinc crystal has a subtly tilted basal crystallographic plane -> authentic spangle specular flash!
    h_mm = 0.22 * (sp_ori - 0.5) + 0.09 * dendrite * (0.4 + 0.6 * sp_tone) - 0.14 * (1.0 - _smoothstep(0.0, 0.05, gap)) + 0.25 * white_rust
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.02, max_radius_mm=8.0)
    # Apply +/-3.8 deg per-spangle crystallographic basal-plane normal tilt so individual zinc grains flash under raking light!
    n_v = normal * 2.0 - 1.0
    tilt_x = torch.cos(sp_ori * 2.0 * math.pi) * (0.068 * (1.0 - white_rust))
    tilt_y = torch.sin(sp_ori * 2.0 * math.pi) * (0.068 * (1.0 - white_rust))
    n_t = torch.stack([n_v[..., 0] + tilt_x, n_v[..., 1] + tilt_y, n_v[..., 2]], dim=-1)
    n_t = n_t / torch.linalg.norm(n_t, dim=-1, keepdim=True).clamp_min(1e-6)
    normal = (0.5 + 0.5 * n_t).clamp(0.0, 1.0)

    c_zn_dk = torch.tensor([0.46, 0.49, 0.53], device=DEVICE) ** 2.2
    c_zn_lt = torch.tensor([0.78, 0.81, 0.84], device=DEVICE) ** 2.2
    c_wrust = torch.tensor([0.76, 0.77, 0.75], device=DEVICE) ** 2.2
    zn_col = torch.lerp(c_zn_dk, c_zn_lt, (0.65 * sp_tone + 0.25 * sp_ori + 0.10 * dendrite).clamp(0, 1)[..., None])
    albedo = torch.lerp(zn_col, c_wrust, (white_rust * 0.68)[..., None]) * (0.85 + 0.15 * ao[..., None])

    metallic = (0.94 - 0.72 * white_rust).clamp(0.15, 0.96)
    rough = (0.20 + 0.28 * (1.0 - sp_tone) + 0.06 * dendrite + 0.56 * white_rust + 0.03 * micro).clamp(0.16, 0.92)
    _save_triplet(out_dir, "galvanized_steel_2k", albedo.clamp(0.0, 1.0), normal, ao, rough, metallic)
    print(f"  galvanized_steel_2k   {time.perf_counter()-t0:.2f}s (Voronoi crystallographic zinc spangle + dendrites)")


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
