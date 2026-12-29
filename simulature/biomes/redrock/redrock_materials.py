"""Pure-Code GPU PyTorch CUDA PBR & Botanical Synthesis for Biome #2 — Southwest Red-Rock Navajo Canyon.

Synthesizes 4 toroidal 2K PBR material packs + 1 2K desert botanical atlas reusing `simulature.foundry`
channel-proof packers (`_pack_and_audit`, `_pack_botanical_atlas`, `_height_to_normal_hbao`):
  1. `navajo_sandstone_strata`  — Cross-bedded aeolian Navajo sandstone strata, desert varnish & tafoni pits
  2. `desert_wind_sand`         — Asymmetric aeolian desert wind ripples & fine quartz sand grains
  3. `arroyo_desert_cobbles`    — Flash-flood tumbled red sandstone & quartzite cobbles in damp canyon silt
  4. `utah_juniper_bark`        — Twisted, shredded fibrous silver-ash & warm cedar Utah Juniper bark
  5. `desert_foliage_atlas`     — Left: Utah Juniper scale-needle plume; Right: Golden-olive Desert Sage/Reed spray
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
    _sample_torus,
    _smoothstep,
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
    """2K Toroidal Cross-Bedded Navajo Sandstone Strata with iron-oxide bands, desert varnish & tafoni cavities."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    width_mm, height_mm = 2200.0, 2200.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        warp_x = _fbm_periodic(R, [(2, 0.60), (5, 0.30), (10, 0.10)], gen, dev)
        warp_y = _fbm_periodic(R, [(2, 0.65), (5, 0.25), (10, 0.10)], gen, dev)
        bed_var = _fbm_periodic(R, [(3, 0.55), (8, 0.30), (18, 0.15)], gen, dev)
        grain = _fbm_periodic(R, [(48, 0.45), (120, 0.35), (260, 0.20)], gen, dev)
        varnish_n = _fbm_periodic(R, [(6, 0.55), (16, 0.45)], gen, dev)

        # TRUE APERIODIC SEDIMENTARY NAVAJO / WINGATE SANDSTONE (varying thick/thin geological strata, ZERO brick-wall grid!)
        y_bed = (y + 0.018 * warp_y).remainder(1.0)
        # Multi-scale incommensurate horizontal strata frequencies (authentic geological beds of varying thickness!)
        s1 = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (y_bed * 2.0 + 0.14 * warp_y))
        s2 = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (y_bed * 5.0 - 0.10 * warp_y + 0.08 * bed_var))
        s3 = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (y_bed * 11.0 + 0.18 * bed_var))
        s4 = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (y_bed * 23.0 - 0.15 * bed_var))
        # Natural geological bedding ledges (uneven horizontal shale partings rather than equal-height bricks!)
        bed_profile = 0.42 * s1 + 0.30 * s2 + 0.18 * s3 + 0.10 * s4
        parting_a = torch.exp(-(((s2 - 0.18) / 0.07) ** 2))
        parting_b = torch.exp(-(((s3 - 0.12) / 0.06) ** 2)) * 0.65
        bed_seam = (parting_a * 0.72 + parting_b * 0.55).clamp(0.0, 1.0)

        # Sparse vertical tectonic cliff fractures (broad irregular cliff blocks — NOT a regular brick pattern!)
        gap_j, blk_trait, _ = _plates_torus(
            x + 0.032 * warp_x, y_bed + 0.014 * warp_y, nx=3, ny=4, gen=gen,
        )
        joint_crack = (1.0 - (gap_j * 16.0).clamp(0.0, 1.0)) ** 3.0

        # Subtle wind-eroded recesses along soft horizontal partings
        tafoni_raw = _fbm_periodic(R, [(14, 0.55), (34, 0.45)], gen, dev)
        tafoni_pit = _smoothstep(0.85, 1.75, tafoni_raw) * (0.35 + 0.65 * bed_seam)

        h_mm = (
            13.5 * bed_profile
            + 3.5 * blk_trait
            + 2.4 * warp_x
            - 7.5 * bed_seam
            - 6.2 * joint_crack
            - 3.2 * tafoni_pit
            + 0.85 * grain
        )

        # Luminous authentic Zion sedimentary mineral palette (rich sunlit Wingate terracotta-rose & weathered buff, zero candy-cane stripes!)
        c_umber   = torch.tensor((0.525, 0.295, 0.205), device=dev) ** 2.2  # Zion warm burnt-terracotta
        c_rose    = torch.tensor((0.635, 0.398, 0.278), device=dev) ** 2.2  # sunlit Wingate sandstone rose-ochre
        c_buff    = torch.tensor((0.715, 0.548, 0.415), device=dev) ** 2.2  # subtle muted sandstone tan-buff bed
        c_varnish = torch.tensor((0.175, 0.132, 0.118), device=dev) ** 2.2  # dark vertical rainwater desert varnish
        c_crack   = torch.tensor((0.215, 0.125, 0.090), device=dev) ** 2.2  # crisp shadowed fracture/bedding crevice

        band_sel = _smoothstep(0.18, 0.84, s1 * 0.45 + s2 * 0.35 + 0.20 * blk_trait)
        alb = torch.lerp(c_umber, c_rose, band_sel[..., None])
        buff_m = _smoothstep(0.70, 0.96, s2 * 0.50 + s3 * 0.50) * 0.34
        alb = torch.lerp(alb, c_buff, buff_m[..., None])

        # Authentic vertical rainwater manganese-iron desert varnish chutes weeping down vertical Wingate cliffs!
        v_col = _sample_torus(torch.randn((28, 6), device=dev, generator=gen), (x + 0.014 * warp_x).remainder(1.0), y)
        v_streak = _smoothstep(0.38, 1.35, v_col + 0.30 * varnish_n) * 0.58
        alb = torch.lerp(alb, c_varnish, v_streak[..., None])
        alb = torch.lerp(alb, c_crack, (bed_seam * 0.36 + joint_crack * 0.50 + tafoni_pit * 0.20).clamp(0.0, 0.62)[..., None])
        alb = alb * torch.exp((0.08 * grain).clamp(-0.18, 0.18)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=width_mm, tile_mm_y=height_mm,
            normal_blur_px=0.58, normal_gain=0.78, hbao_strength=0.82, max_radius_mm=34.0,
        )
        ao = (ao * (1.0 - 0.22 * bed_seam - 0.18 * joint_crack - 0.10 * tafoni_pit)).clamp(0.34, 1.0)
        alb = (alb * (0.78 + 0.22 * ao[..., None])).clamp(0.025, 0.58)
        rgh = (0.89 - 0.22 * v_streak + 0.04 * tafoni_pit + 0.03 * grain).clamp(0.62, 0.97)

    return _pack_and_audit("navajo_sandstone_strata", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_desert_wind_sand(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 602,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal Aeolian Wind-Rippled Red-Gold Canyon Sand with asymmetric ripple crests & quartz micro-grains."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 1200.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        meander = _fbm_periodic(R, [(2, 0.55), (5, 0.30), (12, 0.15)], gen, dev)
        dune_s = _fbm_periodic(R, [(4, 0.60), (9, 0.40)], gen, dev)
        grains = _fbm_periodic(R, [(140, 0.45), (320, 0.35), (640, 0.20)], gen, dev)
        pebbles = _smoothstep(1.35, 2.20, _fbm_periodic(R, [(48, 0.55), (110, 0.45)], gen, dev))

        # Soft pale-tan wind-swept desert sandbank (gentle broad organic swells + fine quartz grain — NO zebra squiggles!)
        ph = (x * 5.0 + y * 1.0 + 0.35 * meander) * 2.0 * math.pi
        rip = torch.sin(ph) + 0.16 * torch.sin(2.0 * ph - 0.45)
        rip_crest = _smoothstep(-0.25, 0.95, rip)
        h_mm = 3.2 * rip + 3.8 * dune_s + 1.6 * pebbles + 0.48 * grains

        c_trough = torch.tensor((0.565, 0.395, 0.258), device=dev) ** 2.2  # warm golden-ochre sand trough
        c_crest  = torch.tensor((0.715, 0.538, 0.368), device=dev) ** 2.2  # rich sunlit Utah golden-tan sand (never bleached!)
        c_peb    = torch.tensor((0.425, 0.295, 0.205), device=dev) ** 2.2

        alb = torch.lerp(c_trough, c_crest, (0.55 * rip_crest + 0.45 * _smoothstep(-0.8, 1.0, dune_s)).clamp(0, 1)[..., None])
        alb = torch.lerp(alb, c_peb, (pebbles * 0.48)[..., None])
        alb = alb * torch.exp((0.09 * grains + 0.06 * dune_s).clamp(-0.20, 0.20)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.55, normal_gain=0.68, hbao_strength=0.52, max_radius_mm=18.0,
        )
        alb = (alb * (0.88 + 0.12 * ao[..., None])).clamp(0.03, 0.62)
        glint = _smoothstep(1.55, 2.45, grains) * 0.20
        rgh = (0.88 - 0.06 * rip_crest - glint + 0.05 * pebbles).clamp(0.56, 0.97)

    return _pack_and_audit("desert_wind_sand", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_arroyo_desert_cobbles(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 603,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal Flash-Flood Sorted Canyon Arroyo Cobbles & Wet Red Silt Streambed."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 1100.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        warp = _fbm_periodic(R, [(6, 0.55), (16, 0.45)], gen, dev)
        micro = _fbm_periodic(R, [(90, 0.50), (220, 0.50)], gen, dev)

        g1, t1, r1 = _plates_torus(x + 0.024 * warp, y - 0.024 * warp, nx=12, ny=12, gen=gen)
        g2, t2, r2 = _plates_torus(x - 0.018 * warp, y + 0.018 * warp, nx=26, ny=26, gen=gen)

        cob1 = _smoothstep(0.035, 0.22, g1) * (1.0 - (r1 * 0.95).clamp(0.0, 1.0) ** 2.0).clamp_min(0.0).sqrt()
        cob2 = _smoothstep(0.03, 0.20, g2) * (1.0 - (r2 * 0.95).clamp(0.0, 1.0) ** 2.0).clamp_min(0.0).sqrt()
        cob_h = torch.maximum(cob1 * 18.0, cob2 * 9.5)
        is_stone = _smoothstep(1.8, 5.2, cob_h)
        h_mm = cob_h + 1.2 * micro * is_stone + 0.8 * warp * (1.0 - is_stone)

        # Natural multi-mineral desert river cobbles (pale buff, weathered river-grey, muted rose-brown & dark wet silt!)
        c_silt  = torch.tensor((0.365, 0.278, 0.215), device=dev) ** 2.2
        c_red   = torch.tensor((0.455, 0.285, 0.215), device=dev) ** 2.2
        c_tan   = torch.tensor((0.615, 0.535, 0.435), device=dev) ** 2.2
        c_slate = torch.tensor((0.405, 0.400, 0.392), device=dev) ** 2.2

        trait = torch.where(cob1 * 18.0 >= cob2 * 9.5, t1, t2)
        st_col = torch.lerp(c_red, c_tan, _smoothstep(0.15, 0.62, trait)[..., None])
        st_col = torch.lerp(st_col, c_slate, _smoothstep(0.64, 0.94, trait)[..., None])
        alb = torch.lerp(c_silt, st_col, is_stone[..., None])
        alb = alb * torch.exp((0.12 * micro).clamp(-0.24, 0.24)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.42, normal_gain=0.88, hbao_strength=0.95, max_radius_mm=24.0,
        )
        alb = (alb * (0.74 + 0.26 * ao[..., None])).clamp(0.020, 0.54)
        rgh = (0.38 + 0.28 * (1.0 - is_stone) + 0.08 * micro).clamp(0.22, 0.78)

    return _pack_and_audit("arroyo_desert_cobbles", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_single_river_stone(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 606,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """1K Toroidal SOLID SINGLE-MINERAL River-Worn Sandstone/Quartzite Texture (NEVER a sheet of mini-pebbles on one stone!)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 380.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        macro = _fbm_periodic(R, [(3, 0.55), (7, 0.30), (15, 0.15)], gen, dev)
        vein_n = _fbm_periodic(R, [(6, 0.50), (14, 0.35), (28, 0.15)], gen, dev)
        grain = _fbm_periodic(R, [(42, 0.45), (104, 0.35), (220, 0.20)], gen, dev)
        # Subtle mineral banding & fine quartz veining inside a single solid river stone
        band = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (y * 3.0 + 0.18 * macro))
        vein = torch.exp(-(((vein_n.abs()) / 0.12) ** 2)) * 0.45
        pits = _smoothstep(1.25, 2.25, _fbm_periodic(R, [(24, 0.55), (56, 0.45)], gen, dev))
        h_mm = 2.4 * macro + 1.2 * band - 1.8 * pits + 0.55 * grain

        # Neutral warm-light mineral base (tinted cleanly per-material into Buff, Terracotta & Weathered River Grey!)
        c_base = torch.tensor((0.68, 0.63, 0.57), device=dev) ** 2.2
        c_band = torch.tensor((0.54, 0.48, 0.43), device=dev) ** 2.2
        c_vein = torch.tensor((0.80, 0.77, 0.72), device=dev) ** 2.2
        alb = torch.lerp(c_band, c_base, band[..., None])
        alb = torch.lerp(alb, c_vein, (vein * 0.45)[..., None])
        alb = alb * torch.exp((0.12 * grain - 0.10 * pits).clamp(-0.24, 0.24)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.45, normal_gain=0.72, hbao_strength=0.65, max_radius_mm=16.0,
        )
        alb = (alb * (0.82 + 0.18 * ao[..., None])).clamp(0.05, 0.68)
        rgh = (0.52 + 0.18 * pits + 0.08 * grain).clamp(0.28, 0.82)

    return _pack_and_audit("single_river_stone", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_utah_juniper_bark(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 604,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """2K Toroidal Shredded Twisted Silver-Ash & Cedar-Brown Desert Utah Juniper Bark."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    width_mm, height_mm = 780.0, 1280.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        # Strictly periodic sinuous helical warp on the [0,1)^2 torus -> 1.00 toroidal seam continuity!
        twist_x = (x + 0.075 * torch.sin(2.0 * math.pi * y) + 0.032 * torch.cos(4.0 * math.pi * y)).remainder(1.0)
        shred1 = _sample_torus(torch.randn((24, 140), device=dev, generator=gen), twist_x, y)
        shred2 = _sample_torus(torch.randn((64, 340), device=dev, generator=gen), twist_x, y)
        fiber  = _sample_torus(torch.randn((160, 720), device=dev, generator=gen), twist_x, y)
        weather = _fbm_periodic(R, [(6, 0.55), (16, 0.45)], gen, dev)

        ridge = (1.0 - shred1.abs().clamp(0.0, 1.0)) ** 1.4
        fiss  = _smoothstep(0.35, 1.35, -shred1 - 0.35 * shred2)
        h_mm = 11.5 * ridge + 4.2 * shred2 + 1.8 * fiber - 14.0 * fiss

        c_silver = torch.tensor((0.545, 0.515, 0.478), device=dev) ** 2.2  # sun-bleached silver desert wood
        c_cedar  = torch.tensor((0.365, 0.238, 0.168), device=dev) ** 2.2  # inner reddish-brown juniper bark
        c_fiss   = torch.tensor((0.068, 0.052, 0.044), device=dev) ** 2.2

        alb = torch.lerp(c_cedar, c_silver, _smoothstep(-0.35, 0.78, ridge * 0.75 + 0.35 * weather)[..., None])
        alb = torch.lerp(alb, c_fiss, (fiss * 0.88)[..., None])
        alb = alb * torch.exp((0.20 * fiber).clamp(-0.40, 0.40)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=width_mm, tile_mm_y=height_mm,
            normal_blur_px=0.20, normal_gain=1.34, hbao_strength=1.32, max_radius_mm=26.0,
        )
        ao = (ao * (1.0 - 0.45 * fiss)).clamp(0.16, 1.0)
        alb = (alb * (0.64 + 0.36 * ao[..., None])).clamp(0.012, 0.55)
        rgh = (0.86 + 0.08 * fiss + 0.05 * fiber).clamp(0.72, 0.98)

    return _pack_and_audit("utah_juniper_bark", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_desert_foliage_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 605,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Pure-Code Desert Botanical Atlas (Left: Utah Juniper scale-needle plumes; Right: Silver-sage & oasis leaves)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        mottle = _bot_fbm_2d(R, [(26, 0.50), (74, 0.50)], gen, dev)
        micro = _bot_fbm_2d(R, [(180, 0.55), (380, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.62, device=dev, dtype=torch.float32)

        c_twig   = torch.tensor([0.24, 0.18, 0.14], device=dev) ** 2.2
        c_jun_d  = torch.tensor([0.13, 0.16, 0.08], device=dev) ** 2.2  # deep olive shadow core (real juniper canopy!)
        c_jun_l  = torch.tensor([0.29, 0.32, 0.16], device=dev) ** 2.2  # dusty sunlit desert olive scale tips
        c_sage_d = torch.tensor([0.24, 0.26, 0.20], device=dev) ** 2.2  # shaded silvery-ash sagebrush core
        c_sage_l = torch.tensor([0.45, 0.47, 0.38], device=dev) ** 2.2  # soft dusty silver-sage tips (never chalk white!)
        c_gold   = torch.tensor([0.42, 0.36, 0.22], device=dev) ** 2.2  # dry desert flower tips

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
            hl = zd + 2.0 * prof + 0.25 * micro[by0:by1, bx0:bx1]
            c_loc = col_t * (0.72 + 0.36 * prof[..., None])
            sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
            upd = (cov > 0.08) & ((sl_a < 0.5) | (hl >= sl_h - 0.1))
            alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
            h_mm[by0:by1, bx0:bx1] = torch.where(upd, hl, sl_h)
            alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, c_loc, cov[..., None]), sl_c)
            rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, rgh_v), sl_r)

        def _paint_spray(u_ctr: float, is_sage: bool, s_seed: int) -> None:
            rng = np.random.default_rng(s_seed)
            # TRUE BOTANICAL ARCHITECTURE:
            # - Left (Utah Juniper): Recursive Y-forked scaly green cypress/juniper frondlets (cohesive botanical sprays, ZERO random confetti!)
            # - Right (Big Sagebrush): Upright slender woody silver stems with dense tiny feathery narrow 3-lobed leaves!
            pts = [(u_ctr, 0.94)]
            cx, cy = u_ctr, 0.94
            for _ in range(5):
                cx += float(rng.uniform(-0.025, 0.025))
                cy -= float(rng.uniform(0.14, 0.165))
                pts.append((cx, max(0.14, cy)))
            # Draw main gnarled dark woody stem
            for k in range(len(pts) - 1):
                _draw_segment(pts[k], pts[k + 1], 0.0085 * (1 - 0.50 * k / 5), 0.0085 * (1 - 0.50 * (k + 1) / 5), c_twig, 2.0, 0.90)

            def _juniper_scale_shoot(ox: float, oy: float, ang: float, length: float, depth: int) -> None:
                # Gently curved organic scaly juniper shoot (NO rigid straight geometric ladder lines!)
                ang_m = ang + float(rng.uniform(-0.22, 0.22))
                mx = float(np.clip(ox + math.cos(ang_m) * length * 0.52, u_ctr - 0.225, u_ctr + 0.225))
                my = float(np.clip(oy + math.sin(ang_m) * length * 0.52, 0.045, 0.94))
                ex = float(np.clip(mx + math.cos(ang + float(rng.uniform(-0.28, 0.28))) * length * 0.48, u_ctr - 0.225, u_ctr + 0.225))
                ey = float(np.clip(my + math.sin(ang + float(rng.uniform(-0.28, 0.28))) * length * 0.48, 0.045, 0.94))
                shade = float(np.clip(0.28 + 0.26 * (3 - depth) + rng.uniform(-0.14, 0.22), 0.0, 1.0))
                col = torch.lerp(c_jun_d, c_jun_l, shade) if depth <= 2 else c_twig
                rw0 = 0.0048 if depth == 3 else (0.0044 if depth == 2 else 0.0038)
                rw1 = rw0 * 0.62
                _draw_segment((ox, oy), (mx, my), rw0, (rw0 + rw1) * 0.5, col, 2.2 + (3 - depth) * 0.9, 0.58)
                _draw_segment((mx, my), (ex, ey), (rw0 + rw1) * 0.5, rw1, col, 2.4 + (3 - depth) * 0.9, 0.58)
                if depth <= 0:
                    return
                n_pairs = 3 if depth >= 2 else 2
                for pi in range(n_pairs):
                    tf = float(np.clip(0.24 + 0.68 * (pi / max(1, n_pairs - 1)) + rng.uniform(-0.08, 0.08), 0.14, 0.94))
                    bx = ox + (ex - ox) * tf
                    by = oy + (ey - oy) * tf
                    for sgn in (-1.0, 1.0):
                        if rng.random() < 0.18:
                            continue
                        sub_ang = ang + sgn * float(rng.uniform(0.35, 0.92))
                        sub_len = length * float(rng.uniform(0.44, 0.72)) * (1.05 - 0.25 * tf)
                        _juniper_scale_shoot(bx, by, sub_ang, sub_len, depth - 1)

            def _sage_stem(ox: float, oy: float, ang: float, length: float, depth: int) -> None:
                ex = float(np.clip(ox + math.cos(ang) * length, u_ctr - 0.225, u_ctr + 0.225))
                ey = float(np.clip(oy + math.sin(ang) * length, 0.045, 0.94))
                _draw_segment((ox, oy), (ex, ey), 0.0042 if depth > 1 else 0.0024, 0.0018, c_twig, 2.0, 0.88)
                # Fine paired narrow silvery wedge-leaves clinging closely along the upright woody sage twig
                n_lv = 11 if depth >= 1 else 7
                for li in range(n_lv):
                    tf = 0.14 + 0.86 * (li / max(1, n_lv - 1))
                    lx = ox + (ex - ox) * tf
                    ly = oy + (ey - oy) * tf
                    for sgn in (-1.0, 1.0):
                        lang = ang + sgn * float(rng.uniform(0.24, 0.68))
                        llen = float(rng.uniform(0.018, 0.036))
                        shade = float(np.clip(tf * 0.65 + rng.uniform(-0.15, 0.30), 0.0, 1.0))
                        col = torch.lerp(c_sage_d, c_sage_l, shade)
                        if rng.random() < 0.16:
                            col = torch.lerp(col, c_gold, 0.38)
                        _draw_segment((lx, ly), (lx + math.cos(lang) * llen, ly + math.sin(lang) * llen), 0.0042, 0.0018, col, 2.4 + tf * 2.2, 0.76)
                if depth > 0:
                    for tf_b, sgn in [(0.35, -1.0), (0.55, 1.0), (0.76, -1.0)]:
                        _sage_stem(ox + (ex - ox) * tf_b, oy + (ey - oy) * tf_b, ang + sgn * float(rng.uniform(0.25, 0.55)), length * 0.58, depth - 1)

            if not is_sage:
                for p_i, side in [(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1), (4, -1), (4, 1), (5, 0)]:
                    ox, oy = pts[min(p_i, len(pts) - 1)]
                    ang = -math.pi * 0.5 + side * float(rng.uniform(0.45, 1.05))
                    bl = float(rng.uniform(0.12, 0.19))
                    _juniper_scale_shoot(ox, oy, ang, bl, depth=3 if p_i <= 3 else 2)
            else:
                for p_i, side in [(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1), (4, 0)]:
                    ox, oy = pts[min(p_i, len(pts) - 1)]
                    ang = -math.pi * 0.5 + side * float(rng.uniform(0.22, 0.72))
                    bl = float(rng.uniform(0.14, 0.22))
                    _sage_stem(ox, oy, ang, bl, depth=1)

        _paint_spray(0.25, is_sage=False, s_seed=seed + 13)
        _paint_spray(0.75, is_sage=True,  s_seed=seed + 41)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        nrm_gl, ao = _bot_nrm_ao(h_mm, alpha, tile_mm=420.0, normal_gain=1.08, ao_radius_px=12.0, ao_strength=0.66)
        alb = alb * (0.72 + 0.28 * ao[..., None])

    return _pack_botanical_atlas("desert_foliage_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.106, out_dir=out_dir)


def synthesize_redrock_material_suite(
    out_dir: Path,
    *,
    res: int = 2048,
    seed: int = 601,
    reuse: bool = True,
    device: str | torch.device | None = None,
) -> tuple[dict[str, SynthesizedMaterialPack], BotanicalAtlasPack]:
    """Synthesize or reload all 5 Biome #2 Red-Rock PBR packs + 2K desert botanical atlas."""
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
        print(f"  [RedRockMat] {name:<26s} {r_sz}px in {time.perf_counter()-t0:.2f}s | seam_r={pk.audit['toroidal_seam_ratio']:.2f} | alb={pk.audit['albedo_lin_mean']:.3f}", flush=True)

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
        print(f"  [RedRockBot] desert_foliage_atlas       {res}px in {time.perf_counter()-t0:.2f}s | cov={bot_pack.audit['alpha_coverage']*100:.1f}% | alb={bot_pack.audit['albedo_lin_mean']:.3f}", flush=True)

    return packs, bot_pack
