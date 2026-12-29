"""Pure-Code GPU PyTorch CUDA First-Principles PBR & Botanical Synthesis for Biome #2 — Red-Rock Navajo Canyon.

Synthesizes 5 toroidal PBR material packs + 1 2K desert botanical atlas driven by `simulature.physics`:
  1. `navajo_sandstone_strata`  — 1D stochastic stratigraphic differential-erosion column + downward rainwater desert varnish
  2. `desert_wind_sand`         — Luminous golden-peach aeolian desert wind ripples & quartz micro-grains
  3. `arroyo_desert_cobbles`    — Fine-grained wet golden canyon silt & 1-4 cm stream gravel bed (paired with 3,600+ 3D stones!)
  4. `utah_juniper_bark`        — GPU Xia-Hutchinson bonded-cambium shear-lag phase-field + Anisotropic Cahn-Hilliard bark PDE
  5. `single_river_stone`       — Solid single-mineral sandstone/quartzite river stone surface (tinted into 4 mineral hues)
  6. `desert_foliage_atlas`     — Left: Dense golden-olive Utah Juniper scale shoots; Right: Silvery-sage *Artemisia* plumes
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from simulature.foundry.botanical_synth import (
    BotanicalAtlasPack,
    _fbm_2d as _bot_fbm_2d,
    _height_normal_and_ao as _bot_nrm_ao,
    _pack_botanical_atlas,
    _smoothstep as _bot_sstep,
)
from simulature.foundry.material_synth import (
    SynthesizedMaterialPack,
    _axes,
    _get_device,
    _height_to_normal_hbao,
    _multiscale_torus,
    _pack_and_audit,
    _plates_torus,
    _smoothstep,
)
from simulature.physics.continuum_bark import (
    synth_continuum_juniper_bark_pbr,
    synth_stratigraphic_sandstone_pbr,
)


def _fbm_periodic(res: int, bands: list[tuple[int, float]], gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    return _multiscale_torus(res, [(f, f, w) for f, w in bands], gen, dev)


def synth_navajo_sandstone_strata(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 601,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal First-Principles Stratigraphic Differential-Erosion + Rainwater Varnish Navajo Sandstone PBR."""
    return synth_stratigraphic_sandstone_pbr(out_dir=out_dir, res=res, seed=seed, device=device)


def synth_desert_wind_sand(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 602,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal Luminous Sunlit Golden-Peach Aeolian Desert Canyon Sandbank with gentle wind ripples & quartz micro-grains."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 1100.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        meander = _fbm_periodic(R, [(2, 0.55), (5, 0.30), (11, 0.15)], gen, dev)
        dune_s = _fbm_periodic(R, [(3, 0.55), (8, 0.30), (18, 0.15)], gen, dev)
        grains = _fbm_periodic(R, [(150, 0.45), (340, 0.35), (680, 0.20)], gen, dev)
        pebbles = _smoothstep(1.45, 2.25, _fbm_periodic(R, [(52, 0.55), (124, 0.45)], gen, dev))

        # Subtle organic wind-swept desert beach ripples & broad footprint-like dune hollows (ZERO zebra stripes!)
        ph = (x * 4.0 + y * 1.0 + 0.38 * meander) * 2.0 * math.pi
        rip = torch.sin(ph) + 0.18 * torch.sin(2.0 * ph - 0.50)
        rip_crest = _smoothstep(-0.20, 0.95, rip)
        h_mm = 2.6 * rip + 4.4 * dune_s + 1.5 * pebbles + 0.44 * grains

        # Warm sunlit Utah/Zion golden-peach canyon sandbank matching the photo oracle!
        c_trough = torch.tensor((0.645, 0.468, 0.315), device=dev) ** 2.2
        c_crest  = torch.tensor((0.795, 0.625, 0.448), device=dev) ** 2.2
        c_peb    = torch.tensor((0.465, 0.330, 0.232), device=dev) ** 2.2

        alb = torch.lerp(c_trough, c_crest, (0.48 * rip_crest + 0.52 * _smoothstep(-0.9, 1.0, dune_s)).clamp(0, 1)[..., None])
        alb = torch.lerp(alb, c_peb, (pebbles * 0.42)[..., None])
        alb = alb * torch.exp((0.08 * grains + 0.055 * dune_s).clamp(-0.18, 0.18)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.52, normal_gain=0.62, hbao_strength=0.46, max_radius_mm=18.0,
        )
        alb = (alb * (0.90 + 0.10 * ao[..., None])).clamp(0.04, 0.49)
        glint = _smoothstep(1.50, 2.45, grains) * 0.22
        rgh = (0.87 - 0.05 * rip_crest - glint + 0.05 * pebbles).clamp(0.54, 0.96)

    return _pack_and_audit("desert_wind_sand", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_arroyo_desert_cobbles(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 603,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal Fine Wet Canyon Arroyo Streambed Gravel & Golden-Amber Silt (underlies 3,600+ real 3D river stones!)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 1100.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        warp = _fbm_periodic(R, [(8, 0.55), (20, 0.45)], gen, dev)
        micro = _fbm_periodic(R, [(120, 0.50), (280, 0.50)], gen, dev)

        # Fine 1.5-4.5 cm wet river-bed gravel matrix (NEVER giant 30 cm stretched flat pancakes!)
        g1, t1, r1 = _plates_torus(x + 0.014 * warp, y - 0.014 * warp, nx=32, ny=32, gen=gen)
        g2, t2, r2 = _plates_torus(x - 0.010 * warp, y + 0.010 * warp, nx=64, ny=64, gen=gen)

        gr1 = _smoothstep(0.04, 0.24, g1) * (1.0 - (r1 * 0.95).clamp(0.0, 1.0) ** 2.0).clamp_min(0.0).sqrt()
        gr2 = _smoothstep(0.04, 0.22, g2) * (1.0 - (r2 * 0.95).clamp(0.0, 1.0) ** 2.0).clamp_min(0.0).sqrt()
        gr_h = torch.maximum(gr1 * 7.5, gr2 * 4.2)
        is_gravel = _smoothstep(1.4, 3.6, gr_h)
        h_mm = gr_h + 0.9 * micro * is_gravel + 0.65 * warp * (1.0 - is_gravel)

        # Sunlit submerged golden-ochre river silt + warm multi-mineral pea gravel
        c_silt  = torch.tensor((0.465, 0.342, 0.238), device=dev) ** 2.2
        c_rust  = torch.tensor((0.495, 0.305, 0.205), device=dev) ** 2.2
        c_buff  = torch.tensor((0.635, 0.525, 0.395), device=dev) ** 2.2
        c_slate = torch.tensor((0.405, 0.392, 0.375), device=dev) ** 2.2

        trait = torch.where(gr1 * 7.5 >= gr2 * 4.2, t1, t2)
        st_col = torch.lerp(c_rust, c_buff, _smoothstep(0.15, 0.64, trait)[..., None])
        st_col = torch.lerp(st_col, c_slate, _smoothstep(0.65, 0.94, trait)[..., None])
        alb = torch.lerp(c_silt, st_col, (is_gravel * 0.72)[..., None])
        alb = alb * torch.exp((0.10 * micro).clamp(-0.22, 0.22)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.40, normal_gain=0.82, hbao_strength=0.88, max_radius_mm=16.0,
        )
        alb = (alb * (0.78 + 0.22 * ao[..., None])).clamp(0.03, 0.48)
        rgh = (0.34 + 0.26 * (1.0 - is_gravel) + 0.08 * micro).clamp(0.20, 0.72)

    return _pack_and_audit("arroyo_desert_cobbles", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_single_river_stone(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 606,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """1K Toroidal SOLID SINGLE-MINERAL Water-Worn River Sandstone/Quartzite Texture."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 340.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        macro = _fbm_periodic(R, [(3, 0.55), (7, 0.30), (15, 0.15)], gen, dev)
        vein_n = _fbm_periodic(R, [(6, 0.50), (14, 0.35), (28, 0.15)], gen, dev)
        grain = _fbm_periodic(R, [(46, 0.45), (112, 0.35), (240, 0.20)], gen, dev)
        band = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (y * 3.0 + 0.16 * macro))
        vein = torch.exp(-(((vein_n.abs()) / 0.11) ** 2)) * 0.48
        pits = _smoothstep(1.30, 2.25, _fbm_periodic(R, [(24, 0.55), (56, 0.45)], gen, dev))
        h_mm = 2.2 * macro + 1.1 * band - 1.6 * pits + 0.52 * grain

        c_base = torch.tensor((0.70, 0.65, 0.58), device=dev) ** 2.2
        c_band = torch.tensor((0.55, 0.49, 0.43), device=dev) ** 2.2
        c_vein = torch.tensor((0.83, 0.79, 0.73), device=dev) ** 2.2
        alb = torch.lerp(c_band, c_base, band[..., None])
        alb = torch.lerp(alb, c_vein, (vein * 0.45)[..., None])
        alb = alb * torch.exp((0.11 * grain - 0.10 * pits).clamp(-0.22, 0.22)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.45, normal_gain=0.70, hbao_strength=0.64, max_radius_mm=14.0,
        )
        alb = (alb * (0.84 + 0.16 * ao[..., None])).clamp(0.05, 0.68)
        rgh = (0.48 + 0.18 * pits + 0.08 * grain).clamp(0.24, 0.80)

    return _pack_and_audit("single_river_stone", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_utah_juniper_bark(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 604,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal GPU Xia-Hutchinson Shear-Lag Phase-Field + Cahn-Hilliard Shredded Utah Juniper Bark PBR."""
    return synth_continuum_juniper_bark_pbr(out_dir=out_dir, res=res, sim_res=min(256, res // 2), seed=seed, device=device)


def synth_desert_foliage_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 605,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Pure-Code Desert Botanical Atlas (Left: Lush Utah Juniper scale-needle clusters; Right: Silvery Desert Sagebrush)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        micro = _bot_fbm_2d(R, [(180, 0.55), (380, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.62, device=dev, dtype=torch.float32)

        c_twig   = torch.tensor([0.23, 0.17, 0.13], device=dev) ** 2.2
        c_jun_d  = torch.tensor([0.11, 0.14, 0.06], device=dev) ** 2.2  # rich deep olive-pine shadow core
        c_jun_m  = torch.tensor([0.23, 0.27, 0.12], device=dev) ** 2.2  # mid Utah juniper yellow-olive scale
        c_jun_l  = torch.tensor([0.36, 0.39, 0.20], device=dev) ** 2.2  # sunlit golden-olive juniper shoot tips!
        c_sage_d = torch.tensor([0.25, 0.27, 0.22], device=dev) ** 2.2  # shaded silvery-ash sage core
        c_sage_l = torch.tensor([0.55, 0.57, 0.48], device=dev) ** 2.2  # iconic bright dusty silver-sage tips!
        c_gold   = torch.tensor([0.46, 0.41, 0.25], device=dev) ** 2.2

        def _draw_segment(p0, p1, r0, r1, col_t, zd, rgh_v) -> None:
            nonlocal alb, h_mm, alpha, rough
            x0, y0 = p0; x1, y1 = p1
            pad = max(r0, r1) + 0.006
            bx0 = max(0, int((min(x0, x1) - pad) * R)); bx1 = min(R, int((max(x0, x1) + pad) * R) + 1)
            by0 = max(0, int((min(y0, y1) - pad) * R)); by1 = min(R, int((max(y0, y1) + pad) * R) + 1)
            if bx1 <= bx0 or by1 <= by0:
                return
            gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy + 1e-8
            t = (((gx - x0) * dx + (gy - y0) * dy) / l2).clamp(0.0, 1.0)
            px_c, py_c = x0 + t * dx, y0 + t * dy
            dist = torch.sqrt((gx - px_c) ** 2 + (gy - py_c) ** 2 + 1e-10)
            rl = r0 * (1.0 - t) + r1 * t
            cov = _bot_sstep(1.04, 0.80, dist / rl.clamp_min(1e-4))
            if not (cov > 0.06).any():
                return
            prof = (1.0 - (dist / rl.clamp_min(1e-4)).clamp(0, 1) ** 2).sqrt()
            hl = zd + 2.2 * prof + 0.25 * micro[by0:by1, bx0:bx1]
            c_loc = col_t * (0.72 + 0.36 * prof[..., None])
            sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
            upd = (cov > 0.08) & ((sl_a < 0.5) | (hl >= sl_h - 0.1))
            alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
            h_mm[by0:by1, bx0:bx1] = torch.where(upd, hl, sl_h)
            alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, c_loc, cov[..., None]), sl_c)
            rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, rgh_v), sl_r)

        def _paint_spray(u_ctr: float, is_sage: bool, s_seed: int) -> None:
            rng = np.random.default_rng(s_seed)
            pts = [(u_ctr, 0.94)]
            cx, cy = u_ctr, 0.94
            for _ in range(5):
                cx += float(rng.uniform(-0.022, 0.022))
                cy -= float(rng.uniform(0.145, 0.165))
                pts.append((cx, max(0.12, cy)))
            for k in range(len(pts) - 1):
                _draw_segment(pts[k], pts[k + 1], 0.0085 * (1 - 0.50 * k / 5), 0.0085 * (1 - 0.50 * (k + 1) / 5), c_twig, 2.0, 0.90)

            def _juniper_scale_shoot(ox: float, oy: float, ang: float, length: float, depth: int) -> None:
                ang_m = ang + float(rng.uniform(-0.22, 0.22))
                mx = float(np.clip(ox + math.cos(ang_m) * length * 0.52, u_ctr - 0.23, u_ctr + 0.23))
                my = float(np.clip(oy + math.sin(ang_m) * length * 0.52, 0.04, 0.94))
                ex = float(np.clip(mx + math.cos(ang + float(rng.uniform(-0.28, 0.28))) * length * 0.48, u_ctr - 0.23, u_ctr + 0.23))
                ey = float(np.clip(my + math.sin(ang + float(rng.uniform(-0.28, 0.28))) * length * 0.48, 0.04, 0.94))
                shade = float(np.clip(0.20 + 0.28 * (3 - depth) + rng.uniform(-0.14, 0.24), 0.0, 1.0))
                if depth == 3:
                    col = c_twig
                elif shade < 0.5:
                    col = torch.lerp(c_jun_d, c_jun_m, shade * 2.0)
                else:
                    col = torch.lerp(c_jun_m, c_jun_l, (shade - 0.5) * 2.0)
                # Crisp feathery cypress/juniper scale branchlets (balanced 29% atlas coverage -> lush dappled olive clouds!)
                rw0 = 0.0052 if depth == 3 else (0.0048 if depth == 2 else 0.0044)
                rw1 = rw0 * 0.64
                _draw_segment((ox, oy), (mx, my), rw0, (rw0 + rw1) * 0.5, col, 2.2 + (3 - depth) * 1.0, 0.56)
                _draw_segment((mx, my), (ex, ey), (rw0 + rw1) * 0.5, rw1, col, 2.5 + (3 - depth) * 1.0, 0.56)
                if depth <= 0:
                    return
                n_pairs = 3 if depth >= 2 else 3
                for pi in range(n_pairs):
                    tf = float(np.clip(0.18 + 0.76 * (pi / max(1, n_pairs - 1)) + rng.uniform(-0.06, 0.06), 0.12, 0.95))
                    bx = ox + (ex - ox) * tf
                    by = oy + (ey - oy) * tf
                    for sgn in (-1.0, 1.0):
                        if rng.random() < 0.12:
                            continue
                        sub_ang = ang + sgn * float(rng.uniform(0.32, 0.88))
                        sub_len = length * float(rng.uniform(0.46, 0.74)) * (1.06 - 0.24 * tf)
                        _juniper_scale_shoot(bx, by, sub_ang, sub_len, depth - 1)

            def _sage_stem(ox: float, oy: float, ang: float, length: float, depth: int) -> None:
                ex = float(np.clip(ox + math.cos(ang) * length, u_ctr - 0.23, u_ctr + 0.23))
                ey = float(np.clip(oy + math.sin(ang) * length, 0.04, 0.94))
                _draw_segment((ox, oy), (ex, ey), 0.0048 if depth > 1 else 0.0028, 0.0020, c_twig, 2.0, 0.88)
                n_lv = 13 if depth >= 1 else 9
                for li in range(n_lv):
                    tf = 0.10 + 0.88 * (li / max(1, n_lv - 1))
                    lx = ox + (ex - ox) * tf
                    ly = oy + (ey - oy) * tf
                    for sgn in (-1.0, 1.0):
                        lang = ang + sgn * float(rng.uniform(0.22, 0.65))
                        llen = float(rng.uniform(0.022, 0.042))
                        shade = float(np.clip(tf * 0.68 + rng.uniform(-0.14, 0.30), 0.0, 1.0))
                        col = torch.lerp(c_sage_d, c_sage_l, shade)
                        if rng.random() < 0.14:
                            col = torch.lerp(col, c_gold, 0.35)
                        _draw_segment((lx, ly), (lx + math.cos(lang) * llen, ly + math.sin(lang) * llen), 0.0054, 0.0022, col, 2.4 + tf * 2.4, 0.74)
                if depth > 0:
                    for tf_b, sgn in [(0.32, -1.0), (0.54, 1.0), (0.76, -1.0)]:
                        _sage_stem(ox + (ex - ox) * tf_b, oy + (ey - oy) * tf_b, ang + sgn * float(rng.uniform(0.24, 0.54)), length * 0.62, depth - 1)

            if not is_sage:
                for p_i, side in [(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1), (4, -1), (4, 1), (5, 0)]:
                    ox, oy = pts[min(p_i, len(pts) - 1)]
                    ang = -math.pi * 0.5 + side * float(rng.uniform(0.42, 1.02))
                    bl = float(rng.uniform(0.13, 0.20))
                    _juniper_scale_shoot(ox, oy, ang, bl, depth=3 if p_i <= 3 else 2)
            else:
                for p_i, side in [(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1), (4, -1), (4, 1), (5, 0)]:
                    ox, oy = pts[min(p_i, len(pts) - 1)]
                    ang = -math.pi * 0.5 + side * float(rng.uniform(0.20, 0.70))
                    bl = float(rng.uniform(0.15, 0.23))
                    _sage_stem(ox, oy, ang, bl, depth=1)

        _paint_spray(0.25, is_sage=False, s_seed=seed + 13)
        _paint_spray(0.75, is_sage=True,  s_seed=seed + 41)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        nrm_gl, ao = _bot_nrm_ao(h_mm, alpha, tile_mm=420.0, normal_gain=1.12, ao_radius_px=12.0, ao_strength=0.68)
        alb = alb * (0.70 + 0.30 * ao[..., None])

    return _pack_botanical_atlas("desert_foliage_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.114, out_dir=out_dir)


def synthesize_redrock_material_suite(
    out_dir: Path,
    *,
    res: int = 2048,
    seed: int = 601,
    reuse: bool = True,
    device: str | torch.device | None = None,
) -> tuple[dict[str, SynthesizedMaterialPack], BotanicalAtlasPack]:
    """Synthesize or reload all 5 Biome #2 Red-Rock first-principles PBR packs + 2K desert botanical atlas."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("navajo_sandstone_strata", synth_navajo_sandstone_strata, seed, res),
        ("desert_wind_sand",        synth_desert_wind_sand,        seed + 1, res),
        ("arroyo_desert_cobbles",   synth_arroyo_desert_cobbles,   seed + 2, res),
        ("utah_juniper_bark",       synth_utah_juniper_bark,       seed + 3, res),
        ("single_river_stone",      synth_single_river_stone,      seed + 5, min(res, 1024)),
    ]
    packs: dict[str, SynthesizedMaterialPack] = {}
    for name, fn, sd, r_sz in specs:
        req = [out_dir / f"{name}_{t}.png" for t in ("albedo", "normal", "orm", "height16")]
        aud = out_dir / f"{name}_audit.json"
        if reuse and aud.exists() and all(p.exists() for p in req):
            packs[name] = SynthesizedMaterialPack(
                name=name,
                albedo_png=req[0].read_bytes(), normal_png=req[1].read_bytes(),
                orm_png=req[2].read_bytes(), height16_png=req[3].read_bytes(),
                audit=json.loads(aud.read_text(encoding="utf-8")),
                paths={t: str(p) for t, p in zip(("albedo", "normal", "orm", "height16"), req)},
            )
            continue
        t0 = time.perf_counter()
        pk = fn(out_dir=out_dir, res=r_sz, seed=sd, device=device)
        packs[name] = pk
        print(f"  [PhysicsMat] {name:<26s} {r_sz}px in {time.perf_counter()-t0:.2f}s | seam_r={pk.audit['toroidal_seam_ratio']:.2f} | alb={pk.audit['albedo_lin_mean']:.3f}", flush=True)

    bot_req = [out_dir / f"desert_foliage_atlas_{t}.png" for t in ("albedo_rgba", "normal", "orm")]
    bot_aud = out_dir / "desert_foliage_atlas_audit.json"
    if reuse and bot_aud.exists() and all(p.exists() for p in bot_req):
        bot_pack = BotanicalAtlasPack(
            name="desert_foliage_atlas",
            albedo_rgba_png=bot_req[0].read_bytes(),
            normal_png=bot_req[1].read_bytes(),
            orm_png=bot_req[2].read_bytes(),
            audit=json.loads(bot_aud.read_text(encoding="utf-8")),
            paths={t: str(p) for t, p in zip(("albedo_rgba", "normal", "orm"), bot_req)},
        )
    else:
        t0 = time.perf_counter()
        bot_pack = synth_desert_foliage_atlas(out_dir=out_dir, res=res, seed=seed + 4, device=device)
        print(f"  [PhysicsBot] desert_foliage_atlas       {res}px in {time.perf_counter()-t0:.2f}s | cov={bot_pack.audit['alpha_coverage']*100:.1f}% | alb={bot_pack.audit['albedo_lin_mean']:.3f}", flush=True)

    return packs, bot_pack
