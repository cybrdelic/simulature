"""Supersampled Procedural Botanical Leaf, Frond & Cactus Cuticle PBR + Normal Atlas Library.

Extends `simulature.flora.foliage._BotanicalCanvas` with 2x supersampled, zero-halo RGB-dilated
RGBA + Tangent-Space Normal atlases for global Hallé-Oldeman tree species AND biophysical
non-woody plants (cacti cuticles, agave wax, wind-torn banana, fenestrated monstera, sagebrush,
bipinnate acacia, palmate Japanese maple, feathery coast redwood, weeping willow, bamboo, mangrove).
"""
from __future__ import annotations

import math
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.flora.foliage import (
    _BotanicalCanvas,
    _build_species_atlas,
    _height_to_normal,
    _lin_to_srgb,
    _png_bytes,
)


# ---------------------------------------------------------------------------
# 1. Global Tree Foliage Atlases (RGBA + Tangent Normal, 1024x1024 2x2)
# ---------------------------------------------------------------------------

def _render_redwood_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024):
    """Coast Redwood (Sequoia sempervirens): 2-ranked flattened linear feathery emerald needle sprays."""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    tone = [0.90, 1.00, 1.08, 0.85][variant]
    c_stem = np.array([0.145, 0.068, 0.032], np.float32)
    c_in = np.array([0.024, 0.075, 0.026], np.float32) * tone
    c_mid = np.array([0.048, 0.132, 0.040], np.float32) * tone
    c_tip = np.array([0.095, 0.195, 0.058], np.float32) * tone

    # Main arching branchlet + 4 paired flat lateral sprays
    b0 = (S * 0.50, S * 0.94)
    b1 = (S * (0.50 + float(rng.uniform(-0.04, 0.04))), S * 0.52)
    b2 = (S * (0.50 + float(rng.uniform(-0.05, 0.05))), S * 0.10)
    shoots = [(b0, b1, b2, 5.2, 1.8, 34, 0.072)]
    for lvl, tf in enumerate((0.24, 0.42, 0.60, 0.76)):
        for sgn in (-1.0, 1.0):
            ox = b0[0] * (1.0 - tf) + b2[0] * tf
            oy = b0[1] * (1.0 - tf) + b2[1] * tf
            slen = S * (0.36 - 0.16 * tf) * float(rng.uniform(0.88, 1.10))
            ang = -math.pi * 0.5 + sgn * float(rng.uniform(0.68, 0.98))
            m = (ox + math.cos(ang) * slen * 0.52, oy + math.sin(ang) * slen * 0.52)
            e = (float(np.clip(ox + math.cos(ang) * slen, S * 0.06, S * 0.94)),
                 float(np.clip(oy + math.sin(ang) * slen, S * 0.07, S * 0.92)))
            shoots.append(((ox, oy), m, e, 3.2, 1.2, max(14, int(26 * (1.0 - 0.4 * tf))), 0.056))

    for p0, p1, p2, w0, w1, n_n, n_scl in shoots:
        cv.draw_curved_stroke(p0, p1, p2, w0, w1, c_stem * 0.85, c_stem * 1.15, h_base=0.42, h_bump=0.14)
        for i in range(n_n):
            t = 0.08 + 0.88 * (i / float(max(1, n_n - 1)))
            omt = 1.0 - t
            bx = omt * omt * p0[0] + 2 * omt * t * p1[0] + t * t * p2[0]
            by = omt * omt * p0[1] + 2 * omt * t * p1[1] + t * t * p2[1]
            tang = math.atan2(2 * omt * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1]),
                              2 * omt * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0]))
            env = math.sin(t * math.pi) ** 0.55
            for sgn in (-1.0, 1.0):
                n_ang = tang + sgn * float(rng.uniform(0.82, 1.12))
                nlen = S * n_scl * (0.42 + 0.72 * env) * float(rng.uniform(0.85, 1.12))
                ex = float(np.clip(bx + math.cos(n_ang) * nlen, S * 0.04, S * 0.96))
                ey = float(np.clip(by + math.sin(n_ang) * nlen, S * 0.04, S * 0.96))
                mx = 0.5 * (bx + ex) - math.sin(n_ang) * nlen * 0.06 * sgn
                my = 0.5 * (by + ey) + math.cos(n_ang) * nlen * 0.06 * sgn
                c0 = c_in * (0.85 + 0.30 * t)
                c1 = c_mid * (1.0 - 0.5 * t) + c_tip * (0.5 * t)
                cv.draw_curved_stroke((bx, by), (mx, my), (ex, ey), 4.2, 1.5, c0, c1, h_base=0.56, h_bump=0.18, shadow_ao=0.12)
    return cv.rgb, cv.alpha, cv.height


def _render_acacia_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024):
    """Savanna Umbrella Acacia (Vachellia tortilis): delicate bipinnate compound feathery leaflet sprays!"""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    tone = [0.92, 1.02, 1.10, 0.86][variant]
    c_twig = np.array([0.13, 0.10, 0.065], np.float32)
    c_in = np.array([0.048, 0.078, 0.022], np.float32) * tone
    c_out = np.array([0.108, 0.145, 0.036], np.float32) * tone

    # 3 radiating compound rachises per quadrant, each with 8 paired pinnae bearing fine feathery micro-leaflets!
    for ri, az_off in enumerate((-0.44, 0.0, 0.44)):
        ox, oy = S * 0.50, S * 0.90
        rlen = S * (0.74 if ri == 1 else 0.62)
        ang = -math.pi * 0.5 + az_off + float(rng.uniform(-0.08, 0.08))
        mx = ox + math.cos(ang) * rlen * 0.52 + float(rng.uniform(-16, 16))
        my = oy + math.sin(ang) * rlen * 0.52
        ex = float(np.clip(ox + math.cos(ang) * rlen, S * 0.12, S * 0.88))
        ey = float(np.clip(oy + math.sin(ang) * rlen, S * 0.10, S * 0.88))
        cv.draw_curved_stroke((ox, oy), (mx, my), (ex, ey), 4.0, 1.5, c_twig, c_twig * 1.2, h_base=0.45, h_bump=0.12)
        n_pin = 7 if ri == 1 else 6
        for pi in range(n_pin):
            tf = 0.20 + 0.76 * (pi / float(max(1, n_pin - 1)))
            omt = 1.0 - tf
            px = omt * omt * ox + 2 * omt * tf * mx + tf * tf * ex
            py = omt * omt * oy + 2 * omt * tf * my + tf * tf * ey
            for sgn in (-1.0, 1.0):
                pang = ang + sgn * float(rng.uniform(0.88, 1.18))
                plen = S * (0.14 + 0.09 * math.sin(tf * math.pi)) * float(rng.uniform(0.85, 1.12))
                pex = float(np.clip(px + math.cos(pang) * plen, S * 0.04, S * 0.96))
                pey = float(np.clip(py + math.sin(pang) * plen, S * 0.04, S * 0.96))
                cv.draw_curved_stroke((px, py), ((px + pex) * 0.5, (py + pey) * 0.5), (pex, pey), 1.8, 1.0, c_twig * 1.1, c_in, h_base=0.48, h_bump=0.08)
                # 8 paired feathery pinnules along each pinna -> genuine airy African acacia lace!
                for li in range(8):
                    lt = 0.14 + 0.82 * (li / 7.0)
                    lx = px + (pex - px) * lt
                    ly = py + (pey - py) * lt
                    llen = S * (0.018 + 0.012 * math.sin(lt * math.pi))
                    for lsgn in (-1.0, 1.0):
                        lang = pang + lsgn * 1.22
                        lex = float(np.clip(lx + math.cos(lang) * llen, S * 0.03, S * 0.97))
                        ley = float(np.clip(ly + math.sin(lang) * llen, S * 0.03, S * 0.97))
                        cv.draw_curved_stroke((lx, ly), ((lx + lex) * 0.5, (ly + ley) * 0.5), (lex, ley), 2.8, 1.6, c_in, c_out, h_base=0.58, h_bump=0.14)
    return cv.rgb, cv.alpha, cv.height


def _draw_custom_leaf(
    cv: _BotanicalCanvas,
    base_xy: tuple[float, float],
    angle_rad: float,
    length_px: float,
    width_px: float,
    shape: str,
    c_base: np.ndarray,
    c_tip: np.ndarray,
    c_vein: np.ndarray,
    h_layer: float,
    rng: np.random.Generator,
) -> None:
    """Render high-detail botanical leaf shapes: `aspen`, `willow`, `maple`, `bamboo`, `mangrove`, `sage`."""
    S = cv.S
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    cx = base_xy[0] + ca * (length_px * 0.5)
    cy = base_xy[1] + sa * (length_px * 0.5)
    rad_bb = math.hypot(length_px * 0.65, width_px * 0.72) + 8.0
    x0 = max(0, int(math.floor(cx - rad_bb)))
    x1 = min(S, int(math.ceil(cx + rad_bb)) + 1)
    y0 = max(0, int(math.floor(cy - rad_bb)))
    y1 = min(S, int(math.ceil(cy + rad_bb)) + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - base_xy[0], yy - base_xy[1]
    v = (dx * ca + dy * sa) / max(length_px, 1.0)
    u = (-dx * sa + dy * ca) / max(width_px * 0.5, 1.0)
    curl = float(rng.uniform(-0.08, 0.08))
    u = u - curl * np.sin(np.clip(v, 0.0, 1.0) * math.pi)
    av = np.clip(v, 0.0, 1.0)
    au = np.abs(u)

    if shape == "maple":
        # 7-lobed palmate Acer palmatum Japanese maple!
        lx = (dx * ca + dy * sa) / max(length_px * 0.55, 1.0) - 0.35
        ly = (-dx * sa + dy * ca) / max(width_px * 0.48, 1.0)
        ang = np.arctan2(ly, lx)
        rad = np.sqrt(lx * lx + ly * ly + 1e-6)
        # 7 radiating pointed palmate lobes spanning -2.4..+2.4 rad
        lobe_r = np.full_like(rad, 0.16)
        for la, ll in ((0.0, 1.12), (0.62, 0.98), (-0.62, 0.98), (1.28, 0.80), (-1.28, 0.80), (1.92, 0.52), (-1.92, 0.52)):
            da = np.abs(np.arctan2(np.sin(ang - la), np.cos(ang - la)))
            lobe_r = np.maximum(lobe_r, ll * np.exp(-((da / 0.22) ** 1.6)) * (0.94 + 0.08 * np.sin(rad * 26.0)))
        signed_px = (rad - lobe_r) * (length_px * 0.45)
        cov = np.clip(0.65 - signed_px / 1.4, 0.0, 1.0)
        vein_mask = np.zeros_like(rad)
        for la, ll in ((0.0, 1.05), (0.62, 0.92), (-0.62, 0.92), (1.28, 0.75), (-1.28, 0.75), (1.92, 0.48), (-1.92, 0.48)):
            da = np.abs(np.arctan2(np.sin(ang - la), np.cos(ang - la)))
            vein_mask = np.maximum(vein_mask, np.exp(-((da / 0.032) ** 2)) * np.clip((ll - rad) * 4.0, 0.0, 1.0))
        p_hgt = h_layer + 0.12 * (1.0 - np.clip(rad / np.maximum(lobe_r, 0.1), 0.0, 1.0)) + 0.09 * vein_mask
        grad_t = np.clip(rad / 1.05, 0.0, 1.0)
    else:
        if shape == "aspen":
            # Broad coin/heart-shaped finely-crenate Populus tremuloides leaf with sharp tip!
            env = np.power(np.maximum(0.0, np.sin(np.power(av, 0.68) * math.pi)), 0.75) * (1.0 + 0.12 * np.exp(-(((av - 0.92) / 0.08) ** 2)))
            serr = 0.045 * np.sin(av * 28.0 * math.pi) * np.clip(av * 5.0, 0.0, 1.0) * np.clip((1.0 - av) * 5.0, 0.0, 1.0)
            half_w = np.where((v > 0.0) & (v < 1.02), env + serr, 0.0)
            v_freq = 7.0
        elif shape in ("willow", "bamboo"):
            # Slender lanceolate curving blade tapering to razor apex!
            env = np.maximum(0.0, np.sin(np.power(av, 0.65) * math.pi)) * (1.0 - 0.25 * av)
            half_w = np.where((v > 0.0) & (v < 1.02), env, 0.0)
            v_freq = 12.0 if shape == "willow" else 0.0
        elif shape == "sage":
            # Desert Artemisia tridentata 3-toothed narrow wedge-shaped sagebrush leaf!
            wedge = np.clip(av * 1.15, 0.0, 1.0) * (0.28 + 0.72 * av)
            tip_notch = np.where(av > 0.80, 0.45 + 0.55 * np.abs(np.cos(u * math.pi * 1.5)), 1.0)
            half_w = np.where((v > 0.0) & (v < 1.0), wedge * tip_notch, 0.0)
            v_freq = 0.0
        else:  # mangrove: glossy thick elliptic leaf
            env = np.maximum(0.0, np.sin(np.power(av, 0.82) * math.pi)) ** 0.72
            half_w = np.where((v > 0.0) & (v < 1.02), env, 0.0)
            v_freq = 8.0

        signed_px = (au - half_w) * (width_px * 0.5)
        signed_px = np.maximum(signed_px, np.maximum(-v * length_px, (v - 1.02) * length_px))
        cov = np.clip(0.65 - signed_px / 1.4, 0.0, 1.0)
        mid_v = np.exp(-((au / np.maximum(0.055 * (1.0 - 0.6 * av), 0.014)) ** 2))
        if v_freq > 0.0:
            vc = (av - au * 0.30) * v_freq
            lat_v = np.exp(-((np.abs(vc - np.round(vc)) / 0.09) ** 2)) * np.clip(1.0 - au * 0.4, 0.0, 1.0)
            vein_mask = np.clip(mid_v + 0.60 * lat_v, 0.0, 1.0)
        else:
            # Parallel monocot veins for bamboo / smooth midrib for sage
            par_v = (0.5 + 0.5 * np.cos(au * math.pi * 6.0)) * 0.35 if shape == "bamboo" else 0.0
            vein_mask = np.clip(mid_v + par_v, 0.0, 1.0)
        cup = 0.14 * (1.0 - np.clip(au / np.maximum(half_w, 0.12), 0.0, 1.0) ** 2)
        p_hgt = h_layer + cup + 0.09 * vein_mask
        grad_t = av

    if not bool((cov > 0.01).any()):
        return
    mottle = 0.92 + 0.14 * np.sin(av * 12.0 + u * 5.0) * np.cos(av * 8.0 - u * 7.0)
    col = (c_base[None, None, :] * (1.0 - grad_t[..., None]) + c_tip[None, None, :] * grad_t[..., None]) * mottle[..., None]
    col = col * (1.0 - 0.48 * vein_mask[..., None]) + c_vein[None, None, :] * (0.48 * vein_mask[..., None])
    cv._blend_patch(y0, y1, x0, x1, cov, np.clip(col, 0.01, 0.94), p_hgt, shadow_ao=0.20)


def _make_broadleaf_quadrant_renderer(
    shape: str,
    c_twig: np.ndarray,
    c_base: np.ndarray,
    c_tip: np.ndarray,
    c_vein: np.ndarray,
    leaf_len_frac: float,
    leaf_wid_frac: float,
    n_leaves: int,
    weeping: bool = False,
):
    def _render(rng: np.random.Generator, variant: int, q_size: int = 1024):
        cv = _BotanicalCanvas(q_size)
        S = float(q_size)
        tone = [0.92, 1.02, 1.12, 0.86][variant]
        # Central twig + 2 forks
        b0 = (S * 0.50, S * (0.10 if weeping else 0.92))
        b1 = (S * (0.50 + float(rng.uniform(-0.05, 0.05))), S * 0.50)
        b2 = (S * (0.50 + float(rng.uniform(-0.06, 0.06))), S * (0.90 if weeping else 0.14))
        twigs = [(b0, b1, b2)]
        if not weeping:
            for sgn in (-1.0, 1.0):
                tf = float(rng.uniform(0.32, 0.55))
                ox = b0[0] * (1.0 - tf) + b2[0] * tf
                oy = b0[1] * (1.0 - tf) + b2[1] * tf
                ang = -math.pi * 0.5 + sgn * float(rng.uniform(0.55, 0.85))
                fl = S * float(rng.uniform(0.28, 0.38))
                ex = float(np.clip(ox + math.cos(ang) * fl, S * 0.14, S * 0.86))
                ey = float(np.clip(oy + math.sin(ang) * fl, S * 0.14, S * 0.86))
                twigs.append(((ox, oy), (0.5 * (ox + ex), 0.5 * (oy + ey)), (ex, ey)))
        else:
            # Gracefully diverging varied-length willow whips curving gently inward toward lower tips (ZERO rigid vertical bars!)
            twigs = [(
                (S * 0.50, S * 0.06),
                (S * (0.50 + float(rng.uniform(-0.08, 0.08))), S * 0.48),
                (S * (0.50 + float(rng.uniform(-0.05, 0.05))), S * 0.94),
            )]
            for sgn, xo_hi, y_end in ((-1.0, 0.14, 0.78), (1.0, 0.16, 0.85), (-1.0, 0.26, 0.64), (1.0, 0.24, 0.68)):
                x0 = S * (0.50 + sgn * xo_hi * float(rng.uniform(0.65, 1.15)))
                xm = x0 + sgn * S * float(rng.uniform(0.03, 0.09))
                x2 = xm - sgn * S * float(rng.uniform(0.04, 0.12))
                y0 = S * float(rng.uniform(0.06, 0.14))
                y2 = S * (y_end + float(rng.uniform(-0.07, 0.06)))
                twigs.append(((x0, y0), (xm, 0.5 * (y0 + y2)), (x2, y2)))

        for p0, p1, p2 in twigs:
            cv.draw_curved_stroke(p0, p1, p2, 4.4, 1.8, c_twig * 0.85, c_twig * 1.15, h_base=0.42, h_bump=0.14)
        for ti, (p0, p1, p2) in enumerate(twigs):
            cnt = n_leaves if ti == 0 else max(6, int(n_leaves * 0.65))
            for li in range(cnt):
                t = 0.14 + 0.82 * (li / float(max(1, cnt - 1)))
                omt = 1.0 - t
                px = omt * omt * p0[0] + 2 * omt * t * p1[0] + t * t * p2[0]
                py = omt * omt * p0[1] + 2 * omt * t * p1[1] + t * t * p2[1]
                tang = math.atan2(2 * omt * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1]),
                                  2 * omt * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0]))
                sgn = -1.0 if (li % 2 == 0) else 1.0
                lang = tang + sgn * float(rng.uniform(0.38, 0.88))
                ll = S * leaf_len_frac * float(rng.uniform(0.80, 1.18))
                lw = S * leaf_wid_frac * float(rng.uniform(0.82, 1.16))
                lv = float(rng.uniform(0.88, 1.14)) * tone
                # Petiole
                pet = ll * 0.16
                bx, by = px + math.cos(lang) * pet, py + math.sin(lang) * pet
                cv.draw_curved_stroke((px, py), (0.5 * (px + bx), 0.5 * (py + by)), (bx, by), 2.0, 1.4, c_twig, c_vein, h_base=0.46, h_bump=0.06)
                _draw_custom_leaf(
                    cv, (bx, by), lang, ll, lw, shape,
                    c_base * lv, c_tip * lv, c_vein * lv,
                    h_layer=0.44 + 0.24 * (li / float(max(1, cnt))), rng=rng,
                )
        return cv.rgb, cv.alpha, cv.height
    return _render


def make_global_tree_atlases(cache_dir: Path | None = None) -> dict[str, tuple[bytes, bytes]]:
    """Build supersampled 1024x1024 RGBA + Tangent Normal foliage atlases for all extended tree species."""
    specs = [
        ("redwood",  _render_redwood_quadrant, 9501, np.array([0.145, 0.068, 0.032], np.float32), 5.8),
        ("acacia",   _render_acacia_quadrant,  9502, np.array([0.13, 0.10, 0.065], np.float32),   5.6),
        ("aspen",    _make_broadleaf_quadrant_renderer(
            "aspen", np.array([0.48, 0.46, 0.42], np.float32),
            np.array([0.075, 0.145, 0.025], np.float32), np.array([0.22, 0.26, 0.040], np.float32),
            np.array([0.18, 0.22, 0.055], np.float32), 0.18, 0.16, 12,
        ), 9503, np.array([0.48, 0.46, 0.42], np.float32), 5.4),
        ("willow",   _make_broadleaf_quadrant_renderer(
            "willow", np.array([0.14, 0.12, 0.06], np.float32),
            np.array([0.055, 0.115, 0.032], np.float32), np.array([0.125, 0.195, 0.058], np.float32),
            np.array([0.16, 0.21, 0.08], np.float32), 0.22, 0.048, 16, weeping=True,
        ), 9504, np.array([0.14, 0.12, 0.06], np.float32), 5.6),
        ("maple",    _make_broadleaf_quadrant_renderer(
            "maple", np.array([0.11, 0.065, 0.055], np.float32),
            np.array([0.24, 0.028, 0.018], np.float32), np.array([0.48, 0.065, 0.028], np.float32),
            np.array([0.36, 0.09, 0.045], np.float32), 0.24, 0.24, 10,
        ), 9505, np.array([0.11, 0.065, 0.055], np.float32), 5.6),
        ("bamboo",   _make_broadleaf_quadrant_renderer(
            "bamboo", np.array([0.11, 0.16, 0.045], np.float32),
            np.array([0.042, 0.115, 0.024], np.float32), np.array([0.098, 0.185, 0.042], np.float32),
            np.array([0.12, 0.20, 0.055], np.float32), 0.24, 0.054, 14,
        ), 9506, np.array([0.11, 0.16, 0.045], np.float32), 5.5),
        ("mangrove", _make_broadleaf_quadrant_renderer(
            "mangrove", np.array([0.12, 0.09, 0.065], np.float32),
            np.array([0.026, 0.085, 0.022], np.float32), np.array([0.062, 0.148, 0.036], np.float32),
            np.array([0.14, 0.21, 0.055], np.float32), 0.21, 0.11, 11,
        ), 9507, np.array([0.12, 0.09, 0.065], np.float32), 5.4),
        ("sagebrush", _make_broadleaf_quadrant_renderer(
            "sage", np.array([0.24, 0.21, 0.17], np.float32),
            np.array([0.135, 0.175, 0.125], np.float32), np.array([0.215, 0.245, 0.185], np.float32),
            np.array([0.23, 0.25, 0.20], np.float32), 0.14, 0.065, 18,
        ), 9508, np.array([0.24, 0.21, 0.17], np.float32), 5.4),
    ]
    out: dict[str, tuple[bytes, bytes]] = {}
    for tag, fn, seed, bcol, nstr in specs:
        if cache_dir is not None:
            pa = cache_dir / f"botanical_ext_v2_{tag}_rgba.png"
            pn = cache_dir / f"botanical_ext_v2_{tag}_nrm.png"
            if pa.is_file() and pn.is_file():
                out[tag] = (pa.read_bytes(), pn.read_bytes())
                continue
        ab, nb = _build_species_atlas(fn, seed, bcol, nstr, None, tag)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"botanical_ext_v2_{tag}_rgba.png").write_bytes(ab)
            (cache_dir / f"botanical_ext_v2_{tag}_nrm.png").write_bytes(nb)
        out[tag] = (ab, nb)
    return out


# ---------------------------------------------------------------------------
# 2. Dedicated Biophysical Plant Cuticle & Giant Tropical Leaf PBR+Normal Maps
# ---------------------------------------------------------------------------

def _pack_surface_pbr(
    alb_lin: np.ndarray,
    height_01: np.ndarray,
    rough_01: np.ndarray,
    alpha_01: np.ndarray | None = None,
    normal_strength: float = 6.0,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Convert float32 linear albedo, height, roughness & optional alpha into `(albedo_img, normal_img, mr_img)`."""
    H, W = height_01.shape
    if alpha_01 is not None:
        nrm = _height_to_normal(height_01, alpha_01, strength=normal_strength)
        srgb = (_lin_to_srgb(alb_lin) * 255.0).round().clip(0, 255).astype(np.uint8)
        au8 = (np.clip(alpha_01, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        alb_im = Image.fromarray(np.dstack([srgb, au8]), mode="RGBA")
    else:
        gx = np.clip((np.roll(height_01, -1, axis=1) - np.roll(height_01, 1, axis=1)) * normal_strength, -1.8, 1.8)
        gy = np.clip((np.roll(height_01, -1, axis=0) - np.roll(height_01, 1, axis=0)) * normal_strength, -1.8, 1.8)
        nx, ny, nz = -gx, gy, np.ones_like(height_01, dtype=np.float32)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
        nrm = np.clip(np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1), 0.0, 1.0)
        alb_im = Image.fromarray((_lin_to_srgb(alb_lin) * 255.0).round().clip(0, 255).astype(np.uint8), mode="RGB")

    nrm_im = Image.fromarray((np.clip(nrm, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    # Micro-cavity AO from height troughs
    ao = np.clip(0.55 + 0.45 * height_01, 0.25, 1.0)
    mr = np.dstack([
        (ao * 255.0).round().astype(np.uint8),
        (np.clip(rough_01, 0.06, 0.96) * 255.0).round().astype(np.uint8),
        np.zeros((H, W), dtype=np.uint8),
    ])
    return alb_im, nrm_im, Image.fromarray(mr, mode="RGB")


def make_cactus_and_plant_pbr_maps(res: int = 512) -> dict[str, tuple[Image.Image, Image.Image, Image.Image]]:
    """Synthesize supersampled procedural cuticle, venation, fenestration & gill PBR+Normal packs for non-woody flora."""
    out: dict[str, tuple[Image.Image, Image.Image, Image.Image]] = {}
    rng = np.random.default_rng(8801)
    y = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, res, dtype=np.float32)[None, :]
    yy, xx = np.broadcast_arrays(y, x)

    # Multi-frequency smooth organic noise helper
    def _n2(fx: int, fy: int) -> np.ndarray:
        g = rng.standard_normal((fy, fx)).astype(np.float32)
        im = Image.fromarray(g).resize((res, res), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.float32)

    # 1. SAGUARO CACTUS CUTICLE (tileable U = circumference across ribs, V = stem height):
    #    Waxy ribbed epidermis + fine stomatal micro-stippling + woody grey-tan sun-scarred lower callus + woolly areole pads!
    n_ribs = 16.0
    rib_phase = xx * n_ribs * 2.0 * math.pi
    # Crisp accordion pleat crest at cos=+1, deep shaded furrow at cos=-1
    rib_crest = (0.5 + 0.5 * np.cos(rib_phase)) ** 1.35
    # Woolly felt areole cushions spaced periodically right along every rib crest!
    ar_u = np.abs(np.mod(xx * n_ribs + 0.5, 1.0) - 0.5) * 2.0
    ar_v = np.abs(np.mod(yy * 22.0 + 0.5 * np.floor(xx * n_ribs), 1.0) - 0.5) * 2.0
    ar_d = np.sqrt((ar_u / 0.14) ** 2 + (ar_v / 0.22) ** 2)
    areole = np.clip(1.0 - ar_d, 0.0, 1.0) ** 1.4
    micro_wax = 0.5 * _n2(48, 48) + 0.5 * _n2(140, 140)
    scar_n = 0.6 * _n2(10, 16) + 0.4 * _n2(28, 44)
    # Natural desert sun-bark callusing near bottom of stem (y > 0.80) + occasional wind-scar patches
    callus = np.clip((yy - 0.78) * 4.2 + 0.28 * scar_n, 0.0, 1.0)
    h_sag = 0.68 * rib_crest + 0.18 * areole + 0.06 * micro_wax + 0.08 * callus * scar_n
    c_fur = np.array([0.036, 0.072, 0.028], np.float32)
    c_cr  = np.array([0.095, 0.165, 0.058], np.float32)  # sunlit olive-sage waxy cactus epidermis
    c_ar  = np.array([0.24, 0.20, 0.15], np.float32)     # fuzzy pale tan-grey areole wool pad
    c_cal = np.array([0.22, 0.18, 0.13], np.float32)     # corky woody basal bark callus
    alb_sag = c_fur * (1.0 - rib_crest[..., None]) + c_cr * rib_crest[..., None]
    alb_sag = alb_sag * (0.90 + 0.18 * np.clip(micro_wax, -1.0, 1.0)[..., None])
    alb_sag = alb_sag * (1.0 - areole[..., None] * 0.85) + c_ar * (areole[..., None] * 0.85)
    alb_sag = alb_sag * (1.0 - callus[..., None] * 0.72) + c_cal * (callus[..., None] * 0.72)
    rgh_sag = np.clip(0.42 + 0.18 * (1.0 - rib_crest) + 0.38 * areole + 0.34 * callus, 0.32, 0.92)
    out["saguaro_cuticle"] = _pack_surface_pbr(alb_sag, h_sag, rgh_sag, normal_strength=7.5)

    # 2. PRICKLY PEAR CLADODE CUTICLE (mottled waxy sage pad + diagonal Fibonacci dimpled areole pits + blush rim!)
    du = np.mod(xx * 9.0 + yy * 4.5, 1.0) - 0.5
    dv = np.mod(yy * 9.0 - xx * 4.5, 1.0) - 0.5
    ad = np.sqrt(du * du + dv * dv)
    ar_pit = np.exp(-((ad / 0.095) ** 2))
    ar_rim = np.exp(-(((ad - 0.11) / 0.045) ** 2))
    wrink = 0.55 * _n2(14, 14) + 0.45 * _n2(42, 42)
    h_pp = 0.55 + 0.10 * wrink + 0.14 * ar_rim - 0.22 * ar_pit
    c_pp0 = np.array([0.075, 0.145, 0.052], np.float32)
    c_pp1 = np.array([0.125, 0.195, 0.072], np.float32)
    c_gloch = np.array([0.28, 0.18, 0.075], np.float32)  # golden-brown glochid areole tuft
    alb_pp = c_pp0 + (c_pp1 - c_pp0) * np.clip(0.5 + 0.45 * wrink, 0.0, 1.0)[..., None]
    alb_pp = alb_pp * (1.0 - ar_pit[..., None] * 0.82) + c_gloch * (ar_pit[..., None] * 0.82)
    rgh_pp = np.clip(0.44 + 0.14 * np.clip(wrink, -0.5, 0.5) + 0.36 * ar_pit, 0.34, 0.90)
    out["prickly_pear_cuticle"] = _pack_surface_pbr(alb_pp, h_pp, rgh_pp, normal_strength=6.5)

    # 3. BLUE AGAVE EPICUTICULAR WAX LEAF PBR (longitudinal fibrous veins + powdery blue-teal wax bloom + bud imprints!)
    fib = 0.55 * _n2(120, 12) + 0.45 * _n2(240, 24)
    bloom = 0.6 * _n2(8, 12) + 0.4 * _n2(22, 30)
    edge_b = np.clip((np.abs(xx - 0.5) * 2.0 - 0.86) * 8.0, 0.0, 1.0)
    h_ag = 0.55 + 0.08 * fib + 0.04 * np.sin(yy * 24.0) - 0.12 * edge_b
    c_ag0 = np.array([0.085, 0.175, 0.165], np.float32)
    c_ag1 = np.array([0.165, 0.275, 0.265], np.float32)  # powdery glaucous blue-silver epicuticular wax!
    c_ag_sp = np.array([0.16, 0.068, 0.036], np.float32) # dark reddish-mahogany marginal border
    alb_ag = c_ag0 + (c_ag1 - c_ag0) * np.clip(0.5 + 0.4 * bloom + 0.15 * fib, 0.0, 1.0)[..., None]
    alb_ag = alb_ag * (1.0 - edge_b[..., None] * 0.78) + c_ag_sp * (edge_b[..., None] * 0.78)
    rgh_ag = np.clip(0.52 + 0.16 * np.clip(bloom, 0.0, 1.0) - 0.18 * edge_b, 0.30, 0.82)
    out["agave_cuticle"] = _pack_surface_pbr(alb_ag, h_ag, rgh_ag, normal_strength=5.2)

    # 4. WIND-TORN TROPICAL BANANA PADDLE LEAF 2x2 MULTI-VARIANT ATLAS (RGBA + Normal: 4 wind-tear variants!)
    q_res = max(32, res // 2)
    full_res = 2 * q_res
    yq = np.linspace(0.0, 1.0, q_res, dtype=np.float32)[:, None]
    xq = np.linspace(0.0, 1.0, q_res, dtype=np.float32)[None, :]
    yq, xq = np.broadcast_arrays(yq, xq)
    u_qc = (xq - 0.5) * 2.0
    au_q = np.abs(u_qc)
    v_qb = 1.0 - yq
    alb_ban_full = np.zeros((full_res, full_res, 3), np.float32)
    h_ban_full = np.zeros((full_res, full_res), np.float32)
    rgh_ban_full = np.zeros((full_res, full_res), np.float32)
    alpha_ban_full = np.zeros((full_res, full_res), np.float32)
    ban_tear_sets = [
        ((0.28, 1.0, 0.36), (0.44, -1.0, 0.28), (0.58, 1.0, 0.24), (0.71, -1.0, 0.34), (0.83, 1.0, 0.42)),
        ((0.22, -1.0, 0.32), (0.38, 1.0, 0.26), (0.52, -1.0, 0.38), (0.67, 1.0, 0.22), (0.80, -1.0, 0.30)),
        ((0.31, 1.0, 0.42), (0.49, 1.0, 0.28), (0.61, -1.0, 0.22), (0.76, -1.0, 0.35)),
        ((0.25, -1.0, 0.26), (0.41, -1.0, 0.34), (0.55, 1.0, 0.30), (0.69, -1.0, 0.24), (0.84, 1.0, 0.36)),
    ]
    c_b0_base = np.array([0.042, 0.148, 0.026], np.float32)
    c_b1_base = np.array([0.115, 0.245, 0.042], np.float32)
    c_mid_base = np.array([0.22, 0.32, 0.078], np.float32)
    for qi, tset in enumerate(ban_tear_sets):
        tone = [0.94, 1.02, 1.08, 0.88][qi]
        half_w_q = 0.88 * (np.maximum(0.0, np.sin(np.clip(v_qb, 0.0, 1.0) ** 0.76 * math.pi)) ** 0.58)
        blade_q = np.clip((half_w_q - au_q) * 38.0, 0.0, 1.0) * np.clip(v_qb * 30.0, 0.0, 1.0) * np.clip((1.0 - v_qb) * 30.0, 0.0, 1.0)
        vein_c_q = v_qb * (24.0 + qi * 1.5) - au_q * 4.5
        tear_q = np.zeros_like(blade_q)
        for t_v, t_side, t_depth in tset:
            in_side = ((u_qc * t_side) > 0.0).astype(np.float32)
            d_vein = np.abs((v_qb - au_q * (4.5 / (24.0 + qi * 1.5))) - t_v)
            t_width = 0.015 + 0.020 * np.clip((au_q - t_depth) / 0.55, 0.0, 1.0)
            tear = in_side * np.clip((t_width - d_vein) * 80.0, 0.0, 1.0) * np.clip((au_q - t_depth) * 16.0, 0.0, 1.0)
            tear_q = np.maximum(tear_q, tear)
        a_q = np.clip(blade_q * (1.0 - tear_q), 0.0, 1.0)
        mid_q = np.exp(-((au_q / np.maximum(0.055 * (1.0 - 0.65 * v_qb), 0.015)) ** 2))
        lat_q = (0.5 + 0.5 * np.cos(vein_c_q * 2.0 * math.pi)) ** 4.0
        h_q = 0.40 + 0.38 * mid_q + 0.14 * lat_q
        te_q = np.clip(tear_q * 2.5, 0.0, 1.0) * (1.0 - tear_q)
        alb_q = (c_b0_base * (1.0 - v_qb[..., None]) + c_b1_base * v_qb[..., None]) * tone
        alb_q = alb_q * (0.90 + 0.16 * lat_q[..., None])
        alb_q = alb_q * (1.0 - 0.65 * mid_q[..., None]) + c_mid_base * tone * (0.65 * mid_q[..., None])
        alb_q = alb_q * (1.0 - 0.55 * te_q[..., None]) + np.array([0.22, 0.14, 0.04], np.float32) * (0.55 * te_q[..., None])
        rgh_q = np.clip(0.32 + 0.14 * (1.0 - lat_q) + 0.25 * te_q, 0.24, 0.78)
        ry0, rx0 = (qi // 2) * q_res, (qi % 2) * q_res
        alb_ban_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = alb_q
        h_ban_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = h_q
        rgh_ban_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = rgh_q
        alpha_ban_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = a_q
    out["banana_leaf"] = _pack_surface_pbr(alb_ban_full, h_ban_full, rgh_ban_full, alpha_01=alpha_ban_full, normal_strength=6.8)

    # 5. MONSTERA DELICIOSA 2x2 MULTI-VARIANT FENESTRATED LEAF ATLAS (4 distinct split/hole patterns!)
    vc_q = (1.0 - yq) * 1.08 - 0.06
    cord_q = np.where(vc_q < 0.22, np.sqrt(np.clip(1.0 - ((vc_q - 0.22) / 0.22) ** 2, 0.0, 1.0)) * (0.65 + 0.35 * np.clip(au_q * 3.5, 0.0, 1.0)), 1.0)
    alb_mon_full = np.zeros((full_res, full_res, 3), np.float32)
    h_mon_full = np.zeros((full_res, full_res), np.float32)
    rgh_mon_full = np.zeros((full_res, full_res), np.float32)
    alpha_mon_full = np.zeros((full_res, full_res), np.float32)
    mon_split_sets = [
        (((0.24, 0.030, 0.34), (0.42, 0.034, 0.26), (0.60, 0.032, 0.24), (0.76, 0.026, 0.28)),
         ((0.33, 0.26, 0.09, 0.042), (0.51, 0.22, 0.085, 0.038), (0.68, 0.18, 0.075, 0.034))),
        (((0.21, 0.034, 0.30), (0.39, 0.030, 0.22), (0.56, 0.038, 0.26), (0.73, 0.028, 0.32)),
         ((0.30, 0.23, 0.08, 0.040), (0.48, 0.25, 0.095, 0.042), (0.66, 0.17, 0.070, 0.032), (0.78, 0.15, 0.060, 0.028))),
        (((0.27, 0.028, 0.38), (0.46, 0.036, 0.28), (0.64, 0.030, 0.22)),
         ((0.36, 0.28, 0.095, 0.044), (0.55, 0.21, 0.080, 0.036), (0.71, 0.19, 0.072, 0.032))),
        (((0.23, 0.032, 0.32), (0.41, 0.036, 0.24), (0.59, 0.028, 0.26), (0.77, 0.030, 0.28)),
         ((0.32, 0.24, 0.085, 0.038), (0.50, 0.20, 0.075, 0.036))),
    ]
    c_m0_base = np.array([0.022, 0.098, 0.024], np.float32)
    c_m1_base = np.array([0.052, 0.168, 0.036], np.float32)
    c_mv_base = np.array([0.125, 0.245, 0.055], np.float32)
    for qi, (splits, holes) in enumerate(mon_split_sets):
        tone = [0.95, 1.03, 1.09, 0.89][qi]
        m_hw_q = 0.90 * (np.maximum(0.0, np.sin(np.clip(vc_q, 0.0, 1.0) ** 0.72 * math.pi)) ** 0.68) * cord_q
        m_bl_q = np.clip((m_hw_q - au_q) * 36.0, 0.0, 1.0) * np.clip(vc_q * 26.0, 0.0, 1.0) * np.clip((1.0 - vc_q) * 26.0, 0.0, 1.0)
        fen_q = np.zeros_like(m_bl_q)
        for fv, fw, f_start in splits:
            d_f = np.abs((vc_q - au_q * 0.24) - fv)
            fen_q = np.maximum(fen_q, np.clip((fw - d_f) * 60.0, 0.0, 1.0) * np.clip((au_q - f_start) * 14.0, 0.0, 1.0))
        for hv, hu, hr_u, hr_v in holes:
            hd = np.sqrt(((au_q - hu) / hr_u) ** 2 + ((vc_q - hv) / hr_v) ** 2)
            fen_q = np.maximum(fen_q, np.clip((1.0 - hd) * 11.0, 0.0, 1.0))
        a_mq = np.clip(m_bl_q * (1.0 - fen_q), 0.0, 1.0)
        m_mid_q = np.exp(-((au_q / 0.042) ** 2))
        m_lat_q = np.zeros_like(m_bl_q)
        for pv in (0.16, 0.33, 0.51, 0.68, 0.83):
            m_lat_q = np.maximum(m_lat_q, np.exp(-(((vc_q - au_q * 0.24 - pv) / 0.018) ** 2)))
        h_mq = 0.45 + 0.30 * m_mid_q + 0.16 * m_lat_q
        alb_mq = (c_m0_base * (1.0 - vc_q[..., None].clip(0, 1)) + c_m1_base * vc_q[..., None].clip(0, 1)) * tone
        v_mx = np.maximum(m_mid_q, m_lat_q)
        alb_mq = alb_mq * (1.0 - 0.55 * v_mx[..., None]) + c_mv_base * tone * (0.55 * v_mx[..., None])
        rgh_mq = np.clip(0.24 + 0.12 * (1.0 - v_mx), 0.18, 0.52)
        ry0, rx0 = (qi // 2) * q_res, (qi % 2) * q_res
        alb_mon_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = alb_mq
        h_mon_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = h_mq
        rgh_mon_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = rgh_mq
        alpha_mon_full[ry0 : ry0 + q_res, rx0 : rx0 + q_res] = a_mq
    out["monstera_leaf"] = _pack_surface_pbr(alb_mon_full, h_mon_full, rgh_mon_full, alpha_01=alpha_mon_full, normal_strength=6.2)

    # 6. ELEPHANT EAR LEAF ATLAS (dramatic pale-veined velvety cordate Alocasia!)
    au = np.abs((xx - 0.5) * 2.0)
    vc = (1.0 - yy) * 1.08 - 0.06
    cordate = np.where(vc < 0.22, np.sqrt(np.clip(1.0 - ((vc - 0.22) / 0.22) ** 2, 0.0, 1.0)) * (0.65 + 0.35 * np.clip(au * 3.5, 0.0, 1.0)), 1.0)
    m_mid = np.exp(-((au / 0.042) ** 2))
    m_lat = np.zeros_like(vc)
    for pv in (0.16, 0.33, 0.51, 0.68, 0.83):
        m_lat = np.maximum(m_lat, np.exp(-(((vc - au * 0.24 - pv) / 0.018) ** 2)))
    ee_hw = 0.94 * (np.maximum(0.0, np.sin(np.clip(vc, 0.0, 1.0) ** 0.65 * math.pi)) ** 0.55) * cordate
    ee_hw = ee_hw * (1.0 + 0.045 * np.sin(vc * 22.0))
    alpha_ee = np.clip((ee_hw - au) * 42.0, 0.0, 1.0) * np.clip(vc * 28.0, 0.0, 1.0) * np.clip((1.0 - vc) * 28.0, 0.0, 1.0)
    ee_v = np.maximum(m_mid, m_lat * 0.90)
    h_ee = 0.42 + 0.32 * m_mid + 0.20 * m_lat
    c_e0 = np.array([0.028, 0.092, 0.022], np.float32)
    c_e1 = np.array([0.072, 0.162, 0.034], np.float32)
    c_ev = np.array([0.28, 0.38, 0.12], np.float32)  # unmistakable pale lime-ivory Alocasia vein ribs!
    alb_ee = (c_e0 * (1.0 - vc[..., None].clip(0, 1)) + c_e1 * vc[..., None].clip(0, 1)) * (1.0 - 0.72 * ee_v[..., None]) + c_ev * (0.72 * ee_v[..., None])
    rgh_ee = np.clip(0.38 + 0.12 * (1.0 - ee_v), 0.28, 0.68)
    out["elephant_ear"] = _pack_surface_pbr(alb_ee, h_ee, rgh_ee, alpha_01=alpha_ee, normal_strength=6.5)

    # 7. PALM FAN FROND SEGMENT PBR (RGBA + Normal: split radiating palmate leaflet fingers + accordion pleats!)
    n_pleats = 18.0
    pleat_u = np.mod(xx * n_pleats, 1.0)
    pleat_v = np.abs(pleat_u - 0.5) * 2.0  # crisp V-folded accordion ridge along each finger centerline
    # Outer 66% of the fan splits cleanly into sharp pointed radiating palmate leaflets (Washingtonia filifera!)
    finger_half_w = np.where(yy < 0.34, 0.52, 0.48 * np.clip(1.0 - (np.maximum(0.0, yy - 0.34) / 0.66) ** 1.35, 0.0, 1.0))
    alpha_pf = np.clip((finger_half_w - np.abs(pleat_u - 0.5)) * 42.0, 0.0, 1.0) * np.clip((1.0 - yy) * 40.0, 0.0, 1.0)
    fib_p = 0.5 * _n2(160, 14) + 0.5 * _n2(320, 28)
    h_pf = 0.25 + 0.65 * (1.0 - pleat_v) + 0.08 * fib_p
    c_pf0 = np.array([0.055, 0.125, 0.028], np.float32)
    c_pf1 = np.array([0.135, 0.215, 0.048], np.float32)
    c_dry = np.array([0.28, 0.21, 0.085], np.float32)
    dry_tip = np.clip((yy - 0.78) * 4.5, 0.0, 1.0)
    alb_pf = (c_pf0 * pleat_v[..., None] + c_pf1 * (1.0 - pleat_v[..., None])) * (0.90 + 0.18 * fib_p[..., None])
    alb_pf = alb_pf * (1.0 - 0.62 * dry_tip[..., None]) + c_dry * (0.62 * dry_tip[..., None])
    rgh_pf = np.clip(0.46 + 0.18 * pleat_v + 0.28 * dry_tip, 0.34, 0.86)
    out["palm_frond"] = _pack_surface_pbr(alb_pf, h_pf, rgh_pf, alpha_01=alpha_pf, normal_strength=7.2)

    # 8. TOADSTOOL MUSHROOM CAP & RADIAL LAMELLAR GILLS (top half = smooth chestnut-amber spotted cap, bottom half = crisp radial gills!)
    ang_m = np.arctan2(yy - 0.25, xx - 0.5)
    rad_c = np.sqrt((xx - 0.5) ** 2 + ((yy - 0.25) * 2.0) ** 2) * 2.0
    ang_g = np.arctan2(yy - 0.75, xx - 0.5)
    rad_g = np.sqrt((xx - 0.5) ** 2 + ((yy - 0.75) * 2.0) ** 2) * 2.0
    gills = (0.5 + 0.5 * np.cos(ang_g * 72.0)) ** 1.8 * np.clip(rad_g * 3.0, 0.0, 1.0)
    # Subtle natural velvety cap pigment gradient (richer chestnut crown fading warmly toward cream rim, ZERO zebra stripes!)
    cap_n = 0.55 * _n2(10, 10) + 0.45 * _n2(28, 28)
    cap_rim = np.clip(rad_c * 0.95, 0.0, 1.0)
    veil_spots = np.clip((_n2(24, 24) - 1.35) * 4.5, 0.0, 1.0) * (1.0 - cap_rim * 0.5)
    h_mu = np.where(yy < 0.5, 0.50 + 0.05 * cap_n + 0.06 * veil_spots, 0.32 + 0.58 * gills)
    c_cap_core = np.array([0.36, 0.115, 0.036], np.float32)  # warm woodland boletus/russula chestnut-russet
    c_cap_rim  = np.array([0.54, 0.29, 0.105], np.float32)
    c_veil     = np.array([0.78, 0.72, 0.58], np.float32)
    c_gill     = np.array([0.66, 0.58, 0.44], np.float32)
    alb_cap = (c_cap_core * (1.0 - cap_rim[..., None]) + c_cap_rim * cap_rim[..., None]) * (0.90 + 0.14 * np.clip(cap_n, -1.0, 1.0)[..., None])
    alb_cap = alb_cap * (1.0 - 0.75 * veil_spots[..., None]) + c_veil * (0.75 * veil_spots[..., None])
    alb_gil = c_gill * (0.54 + 0.46 * gills[..., None])
    alb_mu = np.where((yy < 0.5)[..., None], alb_cap, alb_gil)
    rgh_mu = np.where(yy < 0.5, 0.36 + 0.28 * veil_spots, 0.86).astype(np.float32)
    out["mushroom_cap_gills"] = _pack_surface_pbr(alb_mu, h_mu, rgh_mu, normal_strength=5.8)

    # 9. PINE NEEDLE CUTICLE (bright sage-neutral [0.82..0.94] so COLOR_0 preserves exact 6-tier pine hues!)
    stom = (0.5 + 0.5 * np.cos(xx * 24.0 * math.pi)) ** 2.2
    keel = np.exp(-(((xx - 0.5) / 0.16) ** 2))
    wax_n = 0.5 * _n2(36, 10) + 0.5 * _n2(96, 20)
    h_pn = 0.35 + 0.38 * keel + 0.18 * stom + 0.06 * wax_n
    alb_pn = np.clip(
        np.dstack([
            0.84 + 0.07 * keel + 0.03 * stom + 0.02 * wax_n,
            0.87 + 0.06 * keel + 0.02 * stom + 0.02 * wax_n,
            0.82 + 0.06 * keel + 0.03 * stom + 0.02 * wax_n,
        ]),
        0.78, 0.96,
    ).astype(np.float32)
    rgh_pn = np.clip(0.38 + 0.16 * (1.0 - keel) + 0.08 * np.clip(wax_n, -0.5, 0.5), 0.36, 0.60)
    out["pine_needle_cuticle"] = _pack_surface_pbr(alb_pn, h_pn, rgh_pn, normal_strength=5.2)

    # 10. WILDFLOWER PETAL PBR (bright ivory [0.88..0.96], delicate radiating veins + micro-papillae sheen!)
    pv_u = (xx - 0.5) * 2.0
    p_ang = np.arctan2(np.maximum(yy, 0.04), pv_u)
    p_vein = (0.5 + 0.5 * np.cos(p_ang * 18.0 + 0.4 * np.sin(yy * 6.0))) ** 3.0
    pap = 0.6 * _n2(64, 64) + 0.4 * _n2(128, 128)
    h_pt = 0.45 + 0.30 * p_vein * (1.0 - 0.35 * yy) + 0.10 * pap
    alb_pt = np.clip(
        np.dstack([
            0.90 + 0.05 * p_vein + 0.015 * pap,
            0.89 + 0.05 * p_vein + 0.015 * pap,
            0.88 + 0.05 * p_vein + 0.015 * pap,
        ]),
        0.84, 0.97,
    ).astype(np.float32)
    rgh_pt = np.clip(0.48 + 0.12 * (1.0 - p_vein) + 0.06 * np.clip(pap, -0.5, 0.5), 0.46, 0.66)
    out["wildflower_petal_pbr"] = _pack_surface_pbr(alb_pt, h_pt, rgh_pt, normal_strength=4.5)

    # 11. PLANT STEM PBR (bright neutral fibrous [0.82..0.93], fibro-vascular ridges + subtle nodal rings!)
    fib_s = (0.5 + 0.5 * np.cos(xx * 28.0 * math.pi + 0.8 * _n2(16, 48))) ** 1.8
    node_s = np.exp(-(((np.mod(yy * 3.0, 1.0) - 0.5) / 0.05) ** 2))
    s_n = 0.55 * _n2(48, 16) + 0.45 * _n2(120, 28)
    h_st = 0.38 + 0.32 * fib_s + 0.16 * node_s + 0.08 * s_n
    alb_st = np.clip(
        np.dstack([
            0.84 + 0.06 * fib_s + 0.03 * node_s + 0.02 * s_n,
            0.85 + 0.06 * fib_s + 0.02 * node_s + 0.02 * s_n,
            0.82 + 0.05 * fib_s + 0.02 * node_s + 0.02 * s_n,
        ]),
        0.78, 0.95,
    ).astype(np.float32)
    rgh_st = np.clip(0.52 + 0.18 * (1.0 - fib_s) + 0.08 * node_s, 0.48, 0.76)
    out["plant_stem_pbr"] = _pack_surface_pbr(alb_st, h_st, rgh_st, normal_strength=5.6)

    # 12. CATTAIL VELVET PBR (bright warm-neutral [0.80..0.92], fuzzy Typha seed-down micro-tuft bump!)
    tuft = 0.50 * _n2(96, 96) + 0.50 * _n2(180, 180)
    clump = 0.5 + 0.5 * _n2(24, 32)
    h_ct = 0.50 + 0.28 * np.clip(tuft, -1.2, 1.2) + 0.14 * np.clip(clump, -0.8, 0.8)
    alb_ct = np.clip(
        np.dstack([
            0.84 + 0.06 * np.clip(tuft, -1.0, 1.0) + 0.02 * clump,
            0.82 + 0.06 * np.clip(tuft, -1.0, 1.0) + 0.02 * clump,
            0.79 + 0.05 * np.clip(tuft, -1.0, 1.0) + 0.02 * clump,
        ]),
        0.75, 0.94,
    ).astype(np.float32)
    rgh_ct = np.clip(0.88 + 0.06 * np.clip(tuft, -0.6, 0.6), 0.84, 0.96)
    out["cattail_velvet_pbr"] = _pack_surface_pbr(alb_ct, h_ct, rgh_ct, normal_strength=7.2)

    # 13. FERN FROND CUTICLE (true-pigment deep Sierra bracken/sword-fern emerald + midrib + veins + sori!)
    fu = np.abs(xx - 0.5) * 2.0
    f_mid = np.exp(-((fu / np.maximum(0.085 * (1.0 - 0.6 * yy), 0.02)) ** 2))
    f_lat = (0.5 + 0.5 * np.cos((yy * 18.0 - fu * 5.0) * math.pi)) ** 3.2
    sori_v = np.mod(yy * 11.0, 1.0) - 0.5
    sori_u = np.abs(fu - 0.42)
    sori = np.exp(-((sori_u / 0.12) ** 2 + (sori_v / 0.16) ** 2)) * np.clip(yy * 3.0, 0.0, 1.0) * np.clip((0.92 - yy) * 4.0, 0.0, 1.0)
    f_mic = 0.5 * _n2(48, 48) + 0.5 * _n2(110, 110)
    h_fn = 0.40 + 0.34 * f_mid + 0.18 * f_lat + 0.10 * sori + 0.05 * f_mic
    c_fn0 = np.array([0.036, 0.098, 0.018], np.float32)
    c_fn1 = np.array([0.092, 0.195, 0.032], np.float32)
    c_fnv = np.array([0.145, 0.240, 0.048], np.float32)
    alb_fn = c_fn0 * (1.0 - yy[..., None]) + c_fn1 * yy[..., None]
    alb_fn = alb_fn * (0.88 + 0.20 * f_lat[..., None] + 0.08 * np.clip(f_mic, -1.0, 1.0)[..., None])
    alb_fn = alb_fn * (1.0 - 0.52 * f_mid[..., None]) + c_fnv * (0.52 * f_mid[..., None])
    rgh_fn = np.clip(0.46 + 0.12 * (1.0 - f_mid) + 0.06 * sori, 0.42, 0.64)
    out["fern_frond_cuticle"] = _pack_surface_pbr(alb_fn, h_fn, rgh_fn, normal_strength=6.2)

    # 14. GRASS BLADE CUTICLE (true-pigment crisp parallel monocot ridges + emerald chlorophyll gradient!)
    g_rib = (0.5 + 0.5 * np.cos(xx * 22.0 * math.pi)) ** 2.4
    g_mid = np.exp(-(((xx - 0.5) / 0.10) ** 2))
    g_mic = 0.5 * _n2(64, 16) + 0.5 * _n2(140, 28)
    h_gr = 0.35 + 0.36 * g_rib + 0.22 * g_mid + 0.06 * g_mic
    c_gr0 = np.array([0.11, 0.18, 0.055], np.float32)
    c_gr1 = np.array([0.24, 0.30, 0.095], np.float32)
    alb_gr = (c_gr0 * (1.0 - yy[..., None]) + c_gr1 * yy[..., None]) * (0.86 + 0.22 * g_rib[..., None] + 0.06 * np.clip(g_mic, -1.0, 1.0)[..., None])
    alb_gr = alb_gr + np.array([0.025, 0.032, 0.008], np.float32) * g_mid[..., None]
    rgh_gr = np.clip(0.50 + 0.14 * (1.0 - g_mid) + 0.06 * np.clip(g_mic, -0.5, 0.5), 0.46, 0.70)
    out["grass_blade_cuticle"] = _pack_surface_pbr(alb_gr, h_gr, rgh_gr, normal_strength=5.8)

    # 15. POLYPORE CONK PBR (top half concentric Turkey-Tail rings, bottom half fine porous cream hymenium!)
    r_top = np.clip(yy * 2.0, 0.0, 1.0)
    rad_fib = 0.5 + 0.5 * np.cos(xx * 42.0 * math.pi + 1.2 * _n2(24, 12))
    zone_n = 0.5 * _n2(16, 10) + 0.5 * _n2(36, 20)
    z_band = np.sin(r_top * 22.0 + 0.8 * zone_n)
    c_pc_core = np.array([0.13, 0.058, 0.024], np.float32)
    c_pc_cin  = np.array([0.34, 0.165, 0.062], np.float32)
    c_pc_och  = np.array([0.52, 0.35, 0.16], np.float32)
    c_pc_rim  = np.array([0.70, 0.62, 0.46], np.float32)
    w_cin = np.clip((r_top - 0.18) / 0.28, 0.0, 1.0)
    w_och = np.clip((0.5 + 0.5 * z_band) * np.clip((r_top - 0.25) / 0.45, 0.0, 1.0), 0.0, 1.0)
    w_rim = np.clip((r_top - 0.78) / 0.22, 0.0, 1.0)
    alb_top = c_pc_core * (1.0 - w_cin[..., None]) + c_pc_cin * w_cin[..., None]
    alb_top = alb_top * (1.0 - 0.58 * w_och[..., None]) + c_pc_och * (0.58 * w_och[..., None])
    alb_top = alb_top * (1.0 - w_rim[..., None]) + c_pc_rim * w_rim[..., None]
    alb_top = alb_top * (0.86 + 0.22 * rad_fib[..., None])
    pores = np.clip(0.5 + 0.5 * np.sin(xx * 140.0 * math.pi) * np.sin(yy * 140.0 * math.pi) + 0.35 * _n2(80, 80), 0.0, 1.0)
    alb_bot = np.array([0.58, 0.50, 0.36], np.float32) * (0.72 + 0.32 * pores[..., None])
    is_top_pc = (yy < 0.5)
    alb_pc = np.where(is_top_pc[..., None], alb_top, alb_bot)
    h_pc = np.where(is_top_pc, 0.45 + 0.22 * rad_fib + 0.18 * z_band * 0.5, 0.35 + 0.45 * pores).astype(np.float32)
    rgh_pc = np.where(is_top_pc, 0.60 + 0.18 * (1.0 - w_rim), 0.84 + 0.06 * (1.0 - pores)).astype(np.float32)
    out["polypore_conk_pbr"] = _pack_surface_pbr(alb_pc, h_pc, rgh_pc, normal_strength=6.4)

    # 16. LILY PAD PBR (waxy Nymphaea emerald, radiating dichotomous palmate veins, umbilicus & bronze rim!)
    lx = (xx - 0.5) * 2.0
    ly = (yy - 0.5) * 2.0
    l_rad = np.sqrt(lx * lx + ly * ly + 1e-6)
    l_ang = np.arctan2(ly, lx)
    v_dich = (0.5 + 0.5 * np.cos(l_ang * 14.0 + 0.35 * np.sin(l_rad * 7.0))) ** 5.0
    v_sub = (0.5 + 0.5 * np.cos(l_ang * 28.0 - 0.25 * np.sin(l_rad * 9.0))) ** 6.0 * np.clip((l_rad - 0.32) * 3.0, 0.0, 1.0)
    l_vein = np.maximum(v_dich, v_sub * 0.72) * np.clip(l_rad * 4.5, 0.0, 1.0)
    umb = np.exp(-((l_rad / 0.10) ** 2))
    rim_blush = np.clip((l_rad - 0.76) / 0.22, 0.0, 1.0)
    l_mic = 0.5 * _n2(24, 24) + 0.5 * _n2(72, 72)
    h_lp = 0.42 + 0.34 * l_vein - 0.18 * umb + 0.06 * l_mic
    c_lp0 = np.array([0.042, 0.142, 0.032], np.float32)
    c_lpv = np.array([0.115, 0.225, 0.056], np.float32)
    c_lpr = np.array([0.148, 0.095, 0.058], np.float32)
    alb_lp = c_lp0 * (0.90 + 0.18 * np.clip(l_mic, -1.0, 1.0)[..., None])
    alb_lp = alb_lp * (1.0 - 0.55 * l_vein[..., None]) + c_lpv * (0.55 * l_vein[..., None])
    alb_lp = alb_lp * (1.0 - 0.48 * rim_blush[..., None]) + c_lpr * (0.48 * rim_blush[..., None])
    rgh_lp = np.clip(0.28 + 0.10 * (1.0 - l_vein) + 0.08 * rim_blush, 0.24, 0.46)
    out["lily_pad_pbr"] = _pack_surface_pbr(alb_lp, h_lp, rgh_lp, normal_strength=5.4)

    return out


def build_global_bough_prototypes(
    species_key: str,
    sim_to_yup_fn,
    compute_smooth_normals_fn,
    *,
    seed: int = 7810,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build 3 volumetric curved 3D Ada-OMM foliage bough prototypes for any extended atlas tree species.

    Uses the exact same woody twig + arched/cambered 3x3 curved sprig + volumetric normal blending
    as `simulature.flora.foliage.build_botanical_bough_prototypes()` — ZERO flat cards, ZERO diamonds!
    Returns list of 3 `(P, N, U, I, C)` chunks ready for hardware instancing.
    """
    from simulature.flora.foliage import _add_curved_sprig, _add_woody_twig, _finalize_volumetric_bough

    rng = np.random.default_rng(seed + (zlib.crc32(species_key.encode("utf-8")) % 997))
    palettes = {
        "redwood":  [(np.array([0.56, 0.68, 0.54], np.float32), np.array([0.80, 0.94, 0.70], np.float32)),
                     (np.array([0.64, 0.76, 0.58], np.float32), np.array([0.88, 0.98, 0.74], np.float32)),
                     (np.array([0.56, 0.66, 0.52], np.float32), np.array([0.76, 0.88, 0.66], np.float32))],
        "acacia":   [(np.array([0.72, 0.78, 0.56], np.float32), np.array([0.96, 1.04, 0.72], np.float32)),
                     (np.array([0.78, 0.84, 0.60], np.float32), np.array([1.04, 1.08, 0.76], np.float32)),
                     (np.array([0.68, 0.74, 0.52], np.float32), np.array([0.88, 0.94, 0.66], np.float32))],
        "aspen":    [(np.array([0.76, 0.82, 0.56], np.float32), np.array([1.02, 1.08, 0.66], np.float32)),
                     (np.array([0.88, 0.86, 0.52], np.float32), np.array([1.14, 1.10, 0.62], np.float32)),
                     (np.array([0.72, 0.78, 0.52], np.float32), np.array([0.94, 1.00, 0.62], np.float32))],
        "willow":   [(np.array([0.70, 0.82, 0.60], np.float32), np.array([0.96, 1.04, 0.76], np.float32)),
                     (np.array([0.76, 0.88, 0.64], np.float32), np.array([1.02, 1.06, 0.80], np.float32)),
                     (np.array([0.66, 0.76, 0.56], np.float32), np.array([0.86, 0.96, 0.70], np.float32))],
        "maple":    [(np.array([0.84, 0.42, 0.34], np.float32), np.array([1.10, 0.56, 0.42], np.float32)),
                     (np.array([0.92, 0.48, 0.36], np.float32), np.array([1.18, 0.64, 0.44], np.float32)),
                     (np.array([0.78, 0.36, 0.30], np.float32), np.array([0.98, 0.48, 0.38], np.float32))],
        "bamboo":   [(np.array([0.70, 0.82, 0.58], np.float32), np.array([0.96, 1.02, 0.70], np.float32)),
                     (np.array([0.76, 0.88, 0.62], np.float32), np.array([1.02, 1.04, 0.74], np.float32)),
                     (np.array([0.66, 0.76, 0.54], np.float32), np.array([0.88, 0.96, 0.66], np.float32))],
        "mangrove": [(np.array([0.64, 0.78, 0.56], np.float32), np.array([0.88, 0.96, 0.68], np.float32)),
                     (np.array([0.70, 0.84, 0.60], np.float32), np.array([0.94, 0.98, 0.72], np.float32)),
                     (np.array([0.60, 0.72, 0.52], np.float32), np.array([0.80, 0.90, 0.64], np.float32))],
    }
    tints = palettes.get(species_key, palettes["mangrove"])
    is_weeping = (species_key == "willow")
    is_flat = (species_key in ("acacia", "redwood", "maple"))

    out_protos = []
    for c_in, c_out in tints:
        pts, uvs, cols, tris = [], [], [], []
        if is_weeping:
            # Slender tapering cascading willow whip sprays with top-to-bottom UV orientation (`weeping_uv=True`)!
            for fk in range(5):
                az = fk * (2.0 * math.pi / 5.0) + float(rng.uniform(-0.35, 0.35))
                ox, oy = math.cos(az) * float(rng.uniform(0.04, 0.18)), math.sin(az) * float(rng.uniform(0.04, 0.18))
                fwd = np.array([math.cos(az) * 0.18, math.sin(az) * 0.18, -0.98], np.float32)
                fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
                side = np.array([-math.sin(az), math.cos(az), 0.0], np.float32)
                up = np.cross(side, fwd)
                whip_len = float(rng.uniform(0.75, 1.38))
                w_spr = float(rng.uniform(0.24, 0.30))
                root = np.array([ox, oy, -0.02], np.float32)
                _add_curved_sprig(
                    pts, uvs, cols, tris, root, fwd, side, up,
                    length=whip_len, width=w_spr, arch=0.10, camber=0.06,
                    quad_idx=int(rng.integers(0, 4)), col_root=c_in, col_tip=c_out,
                    flip_u=bool(rng.integers(0, 2)), weeping_uv=True,
                )
                # Offset crossed delicate companion strand for airy 3D drape from every view
                _add_curved_sprig(
                    pts, uvs, cols, tris, root + np.array([0.03 * math.sin(az), -0.03 * math.cos(az), -0.10], np.float32),
                    fwd, up, -side, length=whip_len * 0.86, width=w_spr * 0.88, arch=0.09, camber=0.06,
                    quad_idx=int(rng.integers(0, 4)), col_root=c_in * 0.92, col_tip=c_out * 0.96,
                    flip_u=bool(rng.integers(0, 2)), weeping_uv=True,
                )
        else:
            n_forks = 6 if species_key == "redwood" else (5 if is_flat else 4)
            for fk in range(n_forks):
                az = fk * (2.0 * math.pi / n_forks) + float(rng.uniform(-0.32, 0.32))
                el = float(rng.uniform(-0.06, 0.22)) if is_flat else float(rng.uniform(0.10, 0.55))
                tdir = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)], np.float32)
                tlen = float(rng.uniform(0.32, 0.44))
                _, d, u_a, v_a = _add_woody_twig(pts, uvs, cols, tris, np.zeros(3, np.float32), tdir, tlen, 0.007, 0.0026, rng, np.array([0.52, 0.46, 0.40], np.float32))
                n_spr = 6 if species_key == "redwood" else (5 if species_key == "acacia" else 4)
                for si in range(n_spr):
                    tf = 0.16 + 0.80 * (si / float(max(1, n_spr - 1)))
                    s_root = d * (tlen * tf)
                    yaw = (si - 0.5 * (n_spr - 1)) * float(rng.uniform(0.34, 0.58))
                    roll = float(rng.uniform(-0.55, 0.55)) if is_flat else float(rng.uniform(-0.85, 0.85))
                    dz_bias = -0.04 if species_key == "redwood" else (0.04 if species_key == "acacia" else float(rng.uniform(-0.18, 0.24)))
                    fwd = d * math.cos(yaw) + u_a * math.sin(yaw) + np.array([0.0, 0.0, dz_bias], np.float32)
                    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
                    lat0 = np.cross(fwd, np.array([0.0, 0.0, 1.0], np.float32))
                    lat0 = u_a if float(np.linalg.norm(lat0)) < 1e-4 else lat0 / float(np.linalg.norm(lat0))
                    up0 = np.cross(lat0, fwd)
                    side = lat0 * math.cos(roll) + up0 * math.sin(roll)
                    up = np.cross(side, fwd)
                    s_len = float(rng.uniform(0.24, 0.34)) if species_key == "redwood" else float(rng.uniform(0.36, 0.50))
                    s_wid = s_len * (0.56 if species_key == "redwood" else (0.72 if species_key == "bamboo" else 0.92))
                    _add_curved_sprig(
                        pts, uvs, cols, tris, s_root - fwd * 0.04, fwd, side, up,
                        length=s_len, width=s_wid, arch=0.14 if is_flat else 0.10, camber=0.07,
                        quad_idx=int(rng.integers(0, 4)), col_root=c_in, col_tip=c_out, flip_u=bool(rng.integers(0, 2)),
                    )
        b_rad = 0.36 if species_key == "redwood" else 0.28
        s_bias = 0.28 if species_key == "redwood" else 0.22
        out_protos.append(_finalize_volumetric_bough(pts, uvs, cols, tris, sim_to_yup_fn, compute_smooth_normals_fn, blend_radial=b_rad, sky_bias=s_bias))
    return out_protos
