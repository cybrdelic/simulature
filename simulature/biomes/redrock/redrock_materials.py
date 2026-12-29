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
        warp_x = _fbm_periodic(R, [(2, 0.55), (5, 0.30), (11, 0.15)], gen, dev)
        warp_y = _fbm_periodic(R, [(2, 0.50), (6, 0.32), (14, 0.18)], gen, dev)
        cross_bed = _fbm_periodic(R, [(3, 0.55), (8, 0.30), (18, 0.15)], gen, dev)
        grain = _fbm_periodic(R, [(64, 0.42), (160, 0.35), (360, 0.23)], gen, dev)
        varnish_n = _fbm_periodic(R, [(10, 0.55), (26, 0.45)], gen, dev)

        # Cross-bedded aeolian sedimentary dune laminae (smooth flowing Zion sandstone beds — no harsh black zig-zags!)
        bed_phase = (y * 12.0 + 0.32 * warp_y + 0.16 * torch.sin(2.0 * math.pi * (x * 2.0 + 0.25 * warp_x))) * 2.0 * math.pi
        fine_bed = (y * 44.0 + 0.72 * cross_bed + 0.24 * warp_y) * 2.0 * math.pi
        strata_major = 0.5 + 0.5 * torch.sin(bed_phase)
        strata_fine = 0.5 + 0.5 * torch.sin(fine_bed)
        ledge_step = (strata_major ** 0.78) * 0.68 + (strata_fine ** 1.15) * 0.32

        # Soft weathered sedimentary fracture seams (warm burnt-umber crevices, never sharp black ink lines!)
        gap_j, blk_trait, _ = _plates_torus(
            x + 0.025 * warp_x, y + 0.018 * warp_y, nx=4, ny=8, gen=gen,
        )
        joint_crack = (1.0 - (gap_j * 11.0).clamp(0.0, 1.0)) ** 3.2

        # Subtle wind-eroded sandstone dimples along softer beds
        tafoni_raw = _fbm_periodic(R, [(18, 0.50), (42, 0.35), (90, 0.15)], gen, dev)
        tafoni_pit = _smoothstep(0.75, 1.65, tafoni_raw) * (1.0 - strata_major * 0.55)

        h_mm = (
            14.5 * ledge_step
            + 3.6 * blk_trait
            + 2.8 * warp_x
            - 7.5 * joint_crack
            - 4.5 * tafoni_pit
            + 1.3 * grain
        )

        # Authentic sunlit Zion / Monument Valley mineral palette (rich terracotta, warm apricot-ochre & cream caprock)
        c_terra   = torch.tensor((0.595, 0.255, 0.148), device=dev) ** 2.2  # rich Wingate/Navajo terracotta red-rock
        c_ochre   = torch.tensor((0.725, 0.425, 0.238), device=dev) ** 2.2  # sunlit apricot-ochre sandstone bed
        c_buff    = torch.tensor((0.795, 0.615, 0.445), device=dev) ** 2.2  # warm cream-buff sandstone band
        c_varnish = torch.tensor((0.235, 0.165, 0.145), device=dev) ** 2.2  # warm manganese desert varnish
        c_crack   = torch.tensor((0.265, 0.125, 0.078), device=dev) ** 2.2  # warm deep sienna shadow crevice (never pitch black)

        band_sel = _smoothstep(0.18, 0.82, strata_major * 0.65 + 0.35 * blk_trait + 0.14 * cross_bed)
        alb = torch.lerp(c_terra, c_ochre, band_sel[..., None])
        buff_m = _smoothstep(0.68, 0.94, strata_fine * 0.55 + strata_major * 0.45) * 0.52
        alb = torch.lerp(alb, c_buff, buff_m[..., None])

        # Subtle manganese desert varnish streaks on vertical faces
        v_streak = _smoothstep(0.55, 1.45, varnish_n + 0.30 * torch.sin(2.0 * math.pi * (x * 6.0 + 0.12 * warp_x))) * 0.36
        alb = torch.lerp(alb, c_varnish, v_streak[..., None])
        alb = torch.lerp(alb, c_crack, (joint_crack * 0.48 + tafoni_pit * 0.30).clamp(0.0, 0.62)[..., None])
        alb = alb * torch.exp((0.14 * grain).clamp(-0.28, 0.28)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=width_mm, tile_mm_y=height_mm,
            normal_blur_px=0.35, normal_gain=1.06, hbao_strength=0.95, max_radius_mm=34.0,
        )
        ao = (ao * (1.0 - 0.22 * joint_crack - 0.15 * tafoni_pit)).clamp(0.32, 1.0)
        alb = (alb * (0.76 + 0.24 * ao[..., None])).clamp(0.025, 0.68)
        rgh = (0.88 - 0.20 * v_streak + 0.04 * tafoni_pit + 0.03 * grain).clamp(0.60, 0.97)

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

        # Silky aeolian desert wind ripples (soft gentle troughs, golden-apricot crests, zero harsh dark cracks!)
        ph = (x * 9.0 + y * 2.0 + 0.28 * meander) * 2.0 * math.pi
        rip = torch.sin(ph) + 0.22 * torch.sin(2.0 * ph - 0.55)
        rip_crest = _smoothstep(-0.15, 0.95, rip)
        h_mm = 5.4 * rip + 2.4 * dune_s + 1.8 * pebbles + 0.55 * grains

        c_trough = torch.tensor((0.665, 0.418, 0.275), device=dev) ** 2.2
        c_crest  = torch.tensor((0.795, 0.578, 0.398), device=dev) ** 2.2
        c_peb    = torch.tensor((0.505, 0.295, 0.195), device=dev) ** 2.2

        alb = torch.lerp(c_trough, c_crest, rip_crest[..., None])
        alb = torch.lerp(alb, c_peb, (pebbles * 0.55)[..., None])
        alb = alb * torch.exp((0.11 * grains + 0.06 * dune_s).clamp(-0.22, 0.22)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.45, normal_gain=0.92, hbao_strength=0.68, max_radius_mm=20.0,
        )
        alb = (alb * (0.86 + 0.14 * ao[..., None])).clamp(0.03, 0.72)
        glint = _smoothstep(1.45, 2.35, grains) * 0.24
        rgh = (0.86 - 0.08 * rip_crest - glint + 0.05 * pebbles).clamp(0.50, 0.96)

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

        c_silt  = torch.tensor((0.445, 0.265, 0.175), device=dev) ** 2.2
        c_red   = torch.tensor((0.505, 0.245, 0.158), device=dev) ** 2.2
        c_tan   = torch.tensor((0.595, 0.445, 0.315), device=dev) ** 2.2
        c_slate = torch.tensor((0.365, 0.345, 0.325), device=dev) ** 2.2

        trait = torch.where(cob1 * 18.0 >= cob2 * 9.5, t1, t2)
        st_col = torch.lerp(c_red, c_tan, _smoothstep(0.15, 0.72, trait)[..., None])
        st_col = torch.lerp(st_col, c_slate, _smoothstep(0.75, 0.96, trait)[..., None])
        alb = torch.lerp(c_silt, st_col, is_stone[..., None])
        alb = alb * torch.exp((0.16 * micro).clamp(-0.30, 0.30)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, tile_mm_y=tile_mm,
            normal_blur_px=0.25, normal_gain=1.22, hbao_strength=1.20, max_radius_mm=28.0,
        )
        alb = (alb * (0.68 + 0.32 * ao[..., None])).clamp(0.015, 0.62)
        rgh = (0.36 + 0.28 * (1.0 - is_stone) + 0.10 * micro).clamp(0.20, 0.78)

    return _pack_and_audit("arroyo_desert_cobbles", alb, normal_gl, ao, rgh, h_mm, out_dir)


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

        c_twig   = torch.tensor([0.34, 0.28, 0.23], device=dev) ** 2.2
        c_jun_d  = torch.tensor([0.16, 0.24, 0.14], device=dev) ** 2.2  # olive-sage desert juniper
        c_jun_l  = torch.tensor([0.28, 0.36, 0.20], device=dev) ** 2.2
        c_sage_d = torch.tensor([0.24, 0.31, 0.24], device=dev) ** 2.2  # silvery-sage desert Artemisia
        c_sage_l = torch.tensor([0.42, 0.48, 0.38], device=dev) ** 2.2
        c_gold   = torch.tensor([0.52, 0.42, 0.20], device=dev) ** 2.2  # warm desert oasis sunlit leaves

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
            cov = _bot_sstep(1.04, 0.82, dist / rl.clamp_min(1e-4))
            if not (cov > 0.06).any():
                return
            prof = (1.0 - (dist / rl.clamp_min(1e-4)).clamp(0, 1) ** 2).sqrt()
            hl = zd + 2.2 * prof + 0.25 * micro[by0:by1, bx0:bx1]
            c_loc = col_t * (0.76 + 0.34 * prof[..., None])
            sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
            upd = (cov > 0.08) & ((sl_a < 0.5) | (hl >= sl_h - 0.1))
            alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
            h_mm[by0:by1, bx0:bx1] = torch.where(upd, hl, sl_h)
            alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, c_loc, cov[..., None]), sl_c)
            rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, rgh_v), sl_r)

        def _paint_spray(u_ctr: float, is_sage: bool, s_seed: int) -> None:
            rng = np.random.default_rng(s_seed)
            # Woody gnarled central stem + 5 asymmetric branches
            pts = [(u_ctr, 0.96)]
            cx, cy = u_ctr, 0.96
            for _ in range(5):
                cx += float(rng.uniform(-0.028, 0.028))
                cy -= float(rng.uniform(0.12, 0.16))
                pts.append((cx, max(0.18, cy)))
            branches = []
            for k in range(len(pts) - 1):
                branches.append((pts[k], pts[k + 1], 0.011 * (1 - 0.45 * k / 5), 0.011 * (1 - 0.45 * (k + 1) / 5)))
            for p_i, side in [(1, -1), (2, 1), (2, -1), (3, 1), (4, -1), (4, 1)]:
                ox, oy = pts[p_i]
                ang = -math.pi * 0.5 + side * float(rng.uniform(0.42, 1.05))
                bl = float(rng.uniform(0.11, 0.19))
                branches.append(((ox, oy), (ox + math.cos(ang) * bl, oy + math.sin(ang) * bl), 0.007, 0.0035))

            for p0, p1, r0, r1 in branches:
                _draw_segment(p0, p1, r0, r1, c_twig, 2.5, 0.86)
                # Dense desert foliage scale-sprays / ovate sage leaves clustering along branchlets
                n_spr = 22 if not is_sage else 16
                for si in range(n_spr):
                    tf = 0.14 + 0.85 * (si / max(1, n_spr - 1))
                    fx = p0[0] + (p1[0] - p0[0]) * tf
                    fy = p0[1] + (p1[1] - p0[1]) * tf
                    tang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                    sgn = -1.0 if (si % 2 == 0) else 1.0
                    lang = tang + sgn * float(rng.uniform(0.25, 0.95))
                    llen = float(rng.uniform(0.055, 0.105)) if not is_sage else float(rng.uniform(0.045, 0.088))
                    lw0 = 0.0065 if not is_sage else 0.0125
                    lw1 = 0.0032 if not is_sage else 0.0055
                    if not is_sage:
                        col = torch.lerp(c_jun_d, c_jun_l, float(rng.uniform(0.15, 0.92)))
                        r_l = 0.46
                    else:
                        col = torch.lerp(c_sage_d, c_sage_l, float(rng.uniform(0.20, 0.90)))
                        if rng.random() < 0.25:
                            col = torch.lerp(col, c_gold, 0.55)
                        r_l = 0.54
                    _draw_segment(
                        (fx, fy), (fx + math.cos(lang) * llen, fy + math.sin(lang) * llen),
                        lw0, lw1, col, float(rng.uniform(1.5, 5.2)), r_l,
                    )

        _paint_spray(0.25, is_sage=False, s_seed=seed + 13)
        _paint_spray(0.75, is_sage=True,  s_seed=seed + 41)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        nrm_gl, ao = _bot_nrm_ao(h_mm, alpha, tile_mm=420.0, normal_gain=1.22, ao_radius_px=16.0, ao_strength=0.68)
        alb = alb * (0.70 + 0.30 * ao[..., None])

    return _pack_botanical_atlas("desert_foliage_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.092, out_dir=out_dir)


def synthesize_redrock_material_suite(
    out_dir: Path,
    *,
    res: int = 2048,
    seed: int = 601,
    reuse: bool = True,
    device: str | torch.device | None = None,
) -> tuple[dict[str, SynthesizedMaterialPack], BotanicalAtlasPack]:
    """Synthesize or reload all 4 Biome #2 Red-Rock PBR packs + 2K desert botanical atlas."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("navajo_sandstone_strata", synth_navajo_sandstone_strata, seed),
        ("desert_wind_sand",        synth_desert_wind_sand,        seed + 1),
        ("arroyo_desert_cobbles",   synth_arroyo_desert_cobbles,   seed + 2),
        ("utah_juniper_bark",       synth_utah_juniper_bark,       seed + 3),
    ]
    packs: dict[str, SynthesizedMaterialPack] = {}
    for name, fn, sd in specs:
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
        pk = fn(out_dir=out_dir, res=res, seed=sd, device=device)
        packs[name] = pk
        print(f"  [RedRockMat] {name:<26s} {res}px in {time.perf_counter()-t0:.2f}s | seam_r={pk.audit['toroidal_seam_ratio']:.2f} | alb={pk.audit['albedo_lin_mean']:.3f}", flush=True)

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
