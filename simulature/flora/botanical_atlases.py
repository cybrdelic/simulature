"""Single-leaf tree atlases and plant cuticle PBR + normal maps.

Tree atlases are 1024x1024, 2x2: every 512x512 quadrant holds ONE leaf (or one compound frond / shootlet), painted
inside `leaf_physics.leaf_uv_window` with its base at the bottom. Willow is the exception: each quadrant is a curtain of
hanging whips. Colors come from `leaf_physics.prospect_d_leaf_optics`, dicot veins from `synthesize_runions_venation`.

`make_cactus_and_plant_pbr_maps` covers the non-woody plants (cacti, agave, banana, monstera, fern, grass, fungi...).
"""
from __future__ import annotations

import math
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.flora.foliage import (
    _BotanicalCanvas,
    _build_species_atlas,
    _height_to_normal,
    _lin_to_srgb,
)
from simulature.flora.leaf_physics import (
    LEAF_FILL,
    SPECIES_LEAF_OPTICS,
    build_3d_phyllotactic_bough,
    crown_light_tints,
    leaf_uv_window,
    prospect_d_leaf_optics,
    synthesize_runions_venation,
)


# ---------------------------------------------------------------------------
# 1. Global Tree Foliage Atlases (RGBA + Tangent Normal, 1024x1024 2x2)
# ---------------------------------------------------------------------------

def _grow_path(
    rng: np.random.Generator, S: float, ox: float, oy: float, ang: float, length: float,
    bend: float, crook: float, n: int = 7, margin: float = 0.045,
) -> np.ndarray:
    """Grow a crooked shoot as an (n, 2) polyline: steady `bend` plus a random-walk heading of size `crook` (rad).

    The whole shoot is shortened until it fits inside the quadrant margin, so growth never piles up on a clamped edge.
    """
    head = ang + bend * np.linspace(0.0, 1.0, n - 1) + crook * np.cumsum(rng.uniform(-1.0, 1.0, n - 1)) / math.sqrt(n - 1)
    steps = np.stack([np.cos(head), np.sin(head)], axis=1) / float(n - 1)
    rel = np.concatenate([np.zeros((1, 2)), np.cumsum(steps, axis=0)], axis=0)
    path = np.array([[ox, oy]]) + rel * length
    # The origin may itself sit in the margin (stem base at the card edge); growth must just not go further out than that
    lo = np.minimum(S * margin, path[0]) - 1e-6
    hi = np.maximum(S * (1.0 - margin), path[0]) + 1e-6
    for _ in range(14):
        if bool((path >= lo).all() and (path <= hi).all()):
            break
        length *= 0.84
        path = np.array([[ox, oy]]) + rel * length
    return path


def _path_len(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _path_at(path: np.ndarray, t: float) -> tuple[float, float, float]:
    """Point and heading (x, y, angle) at arc fraction `t`; the heading is interpolated between node tangents."""
    n = len(path)
    f = min(max(t, 0.0), 1.0) * (n - 1)
    i = min(int(f), n - 2)
    w = f - i
    p = path[i] * (1.0 - w) + path[i + 1] * w
    ta = path[i + 1] - path[max(i - 1, 0)]
    tb = path[min(i + 2, n - 1)] - path[i]
    ta = ta / max(float(np.hypot(ta[0], ta[1])), 1e-6)
    tb = tb / max(float(np.hypot(tb[0], tb[1])), 1e-6)
    tv = ta * (1.0 - w) + tb * w
    return float(p[0]), float(p[1]), math.atan2(float(tv[1]), float(tv[0]))


def _draw_path(
    cv: _BotanicalCanvas, path: np.ndarray, w0: float, w1: float, c0: np.ndarray, c1: np.ndarray,
    h_base: float, h_bump: float, bark_scales: bool = False,
) -> None:
    """Paint a tapering woody shoot along a `_grow_path` polyline (`w0`, `w1` are radii in supersampled px)."""
    n = len(path) - 1
    for i in range(n):
        f0, f1 = i / float(n), (i + 1) / float(n)
        a, b = path[i], path[i + 1]
        cv.draw_curved_stroke(
            (float(a[0]), float(a[1])), (0.5 * float(a[0] + b[0]), 0.5 * float(a[1] + b[1])), (float(b[0]), float(b[1])),
            w0 * (1.0 - f0) + w1 * f0, w0 * (1.0 - f1) + w1 * f1,
            c0 * (1.0 - f0) + c1 * f0, c0 * (1.0 - f1) + c1 * f1,
            h_base=h_base, h_bump=h_bump, bark_scales=bark_scales,
        )


def _draw_needle(
    cv: _BotanicalCanvas, x: float, y: float, ang: float, length: float, r0: float, r1: float, bow: float,
    c0: np.ndarray, c1: np.ndarray, h_base: float, h_bump: float, tilt: tuple[float, float], shadow_ao: float = 0.0,
) -> None:
    """Paint one gently bowed needle carrying its own 3D normal tilt (`draw_curved_stroke` cannot take a tilt)."""
    S = cv.S
    ca, sa = math.cos(ang), math.sin(ang)
    ex, ey = x + ca * length, y + sa * length
    pad = abs(bow) + max(r0, r1) + 3.0
    x0, x1 = max(0, int(min(x, ex) - pad)), min(S, int(max(x, ex) + pad) + 2)
    y0, y1 = max(0, int(min(y, ey) - pad)), min(S, int(max(y, ey) + pad) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - x, yy - y
    v = (dx * ca + dy * sa) / max(length, 1.0)
    av = np.clip(v, 0.0, 1.0)
    off = (-dx * sa + dy * ca) - bow * 4.0 * av * (1.0 - av)
    dist = np.hypot(off, (v - av) * length)
    rad = r0 * (1.0 - av) + r1 * av
    cov = np.clip((rad + 0.625 - dist) / 1.25, 0.0, 1.0)
    cyl = np.sqrt(np.maximum(0.0, 1.0 - np.clip(dist / np.maximum(rad, 0.5), 0.0, 1.0) ** 2))
    col = (c0[None, None, :] * (1.0 - av[..., None]) + c1[None, None, :] * av[..., None]) * (0.84 + 0.24 * cyl)[..., None]
    cv._blend_patch(y0, y1, x0, x1, cov, np.clip(col, 0.005, 0.95), h_base + h_bump * cyl, shadow_ao=shadow_ao, p_tilt=tilt)


def _leaf_frame(variant: int, S: float) -> tuple[float, float, float, float]:
    """Quadrant pixel frame `(cx, half_w, y_base, height)` of `leaf_uv_window`: leaf (u, t) -> (cx + half_w*u, y_base - height*t)."""
    u0, u1, v_top, v_bot = leaf_uv_window(variant)
    qx, qy = (variant % 2) * 0.5, (variant // 2) * 0.5
    x0, x1 = (u0 - qx) * 2.0 * S, (u1 - qx) * 2.0 * S
    y_top, y_bot = (v_top - qy) * 2.0 * S, (v_bot - qy) * 2.0 * S
    return 0.5 * (x0 + x1), 0.5 * (x1 - x0), y_bot, y_bot - y_top


def _leaf_palette(tag: str, variant: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PROSPECT colors `(mature, young, vein, aged)` of one leaf; the variants differ in chlorophyll content."""
    tr = SPECIES_LEAF_OPTICS[tag]
    tr = replace(tr, C_ab=tr.C_ab * (1.00, 0.93, 1.10, 0.96)[variant])
    mature, _, vein, aged = prospect_d_leaf_optics(replace(tr, C_ab=tr.C_ab * 1.12))
    young = prospect_d_leaf_optics(replace(tr, C_ab=tr.C_ab * 0.90))[0]
    return mature, young, vein, aged


def _compound_axis(rng: np.random.Generator, frame: tuple[float, float, float, float], t0: float, t1: float) -> np.ndarray:
    """Gently bowed central axis of a compound frond, as a pixel polyline running base to tip."""
    cx, hw, yb, hh = frame
    t = np.linspace(t0, t1, 9)
    bow = float(rng.uniform(-0.07, 0.07))
    return np.stack([cx + hw * bow * np.sin(t * math.pi), yb - hh * t], axis=1)


def _render_redwood_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024):
    """One Sequoia sempervirens shootlet: an axis with short alternate side shoots, all bearing 2-ranked flat needles."""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    frame = _leaf_frame(variant, S)
    _, hw, _, hh = frame
    mature, young, vein, aged = _leaf_palette("redwood", variant)
    c_stem = 0.5 * (aged + vein)

    axis = _compound_axis(rng, frame, 0.015, 0.90)
    shoots = []  # (path, stem radii, growth position 0 = old .. 1 = new), painted back to front
    side = 1.0 if variant % 2 == 0 else -1.0
    n_lat = (12, 14, 11, 13)[variant]
    for k in range(n_lat):
        side = -side
        f = 0.09 + 0.70 * (k + float(rng.uniform(0.2, 0.8))) / n_lat
        ox, oy, _ = _path_at(axis, f)
        t = 0.015 + 0.885 * f
        # Span limited by the frond envelope and by the mesh outline, which narrows to a point at t = 1
        span = min(0.72 * math.sin((0.18 + 0.78 * t) * math.pi) ** 0.7, (0.92 - t) / 0.65) * float(rng.uniform(0.80, 1.0))
        s = np.linspace(0.0, 1.0, 5)
        path = np.stack([ox + side * hw * span * s, oy - hh * 0.45 * span * (0.75 * s + 0.25 * s * s)], axis=1)
        shoots.append((path, 3.0, 1.3, t))
    shoots.append((axis, 5.0, 2.0, 0.35))

    for path, w0, w1, grow in shoots:
        _draw_path(cv, path, w0, w1, c_stem * 0.85, 0.5 * (c_stem + mature), h_base=0.42, h_bump=0.14)
        n_st = max(6, int(_path_len(path) / (0.0146 * S)))
        for i in range(n_st + 1):
            t = 0.05 + 0.95 * (i / float(n_st))
            bx, by, tang = _path_at(path, t)
            env = 0.55 + 0.45 * math.sin(min(1.0, 0.14 + 0.78 * t) * math.pi) ** 0.7
            g = float(np.clip(0.50 * t + 0.50 * grow, 0.0, 1.0))
            for sgn in (-1.0, 1.0):
                if float(rng.random()) < 0.03:
                    continue
                n_len = S * 0.082 * env * float(rng.uniform(0.84, 1.08))
                n_ang = tang + sgn * (1.04 - 0.50 * t ** 2.2 + float(rng.uniform(-0.09, 0.09)))
                if grow < 0.5 and t < 0.5 and float(rng.random()) < 0.06:
                    c0, c1 = aged * 0.85, aged
                else:
                    c0 = mature * float(rng.uniform(0.90, 1.06))
                    c1 = (mature * (1.0 - g) + young * g) * float(rng.uniform(0.94, 1.08))
                _draw_needle(
                    cv, bx, by, n_ang, n_len, 4.4, 1.5, sgn * n_len * float(rng.uniform(0.02, 0.07)), c0, c1,
                    h_base=0.54, h_bump=0.16, tilt=(0.0, 0.0), shadow_ao=0.10,
                )
    return cv.rgb, cv.alpha, cv.height


def _draw_pinna(
    cv: _BotanicalCanvas, x: float, y: float, ang: float, length: float, half_len: float, n_pairs: int, bend: float,
    c_in: np.ndarray, c_out: np.ndarray, h_base: float, tilt: tuple[float, float],
) -> None:
    """Paint one curved acacia pinna (a rachilla with `n_pairs` pairs of forward-swept pinnules) as a single analytic patch."""
    S = cv.S
    ca, sa = math.cos(ang), math.sin(ang)
    cx, cy = x + ca * length * 0.5, y + sa * length * 0.5
    r_bb = math.hypot(length * 0.5 + 0.5 * half_len, half_len + abs(bend) * length) + 4.0
    x0, x1 = max(0, int(cx - r_bb)), min(S, int(cx + r_bb) + 2)
    y0, y1 = max(0, int(cy - r_bb)), min(S, int(cy + r_bb) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - x, yy - y
    px = dx * ca + dy * sa
    v = px / max(length, 1.0)
    across = (-dx * sa + dy * ca) - bend * length * np.clip(v, 0.0, 1.2) ** 2
    ay = np.abs(across)
    # Pinnules sweep toward the pinna tip with slope 0.42; `st` counts them, offset by half a step between the two ranks
    pitch = length / float(n_pairs)
    st = (px - 0.42 * ay) / pitch + np.where(across > 0.0, 0.18, -0.18)
    k = np.floor(st)
    kv = (k + 0.5) / float(n_pairs)
    present = (k >= 0.0) & (k < n_pairs)
    hl = half_len * (0.42 + 0.58 * np.sin(np.clip(kv, 0.0, 1.0) ** 0.80 * math.pi))
    d_axis = np.abs(st - k - 0.5) * pitch * 0.92
    r_u = np.clip(ay / np.maximum(hl, 1.0), 0.0, 1.0)
    half_w = 0.33 * pitch * np.sqrt(np.maximum(0.0, 1.0 - r_u ** 4))
    sd = np.where(present, np.maximum(d_axis - half_w, ay - hl), 1e3)
    # Hairline rachilla joining the pinnules
    sd_axis = np.maximum(ay - 0.9 * (1.0 - 0.5 * np.clip(v, 0.0, 1.0)), np.maximum(-px, px - 0.97 * length))
    cov = np.clip(0.62 - np.minimum(sd, sd_axis) / 1.25, 0.0, 1.0)
    if not bool((cov > 0.01).any()):
        return
    g = np.clip(0.55 * r_u + 0.45 * np.clip(v, 0.0, 1.0), 0.0, 1.0)[..., None]
    shade = (0.90 + 0.16 * np.sin(k * 2.4))[..., None]
    col = (c_in[None, None, :] * (1.0 - g) + c_out[None, None, :] * g) * shade
    p_hgt = h_base + 0.10 * (1.0 - np.clip(d_axis / np.maximum(half_w, 0.6), 0.0, 1.0) ** 2) - 0.05 * r_u
    cv._blend_patch(y0, y1, x0, x1, cov, np.clip(col, 0.008, 0.92), p_hgt, shadow_ao=0.14, p_tilt=tilt)


def _render_acacia_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024):
    """One Vachellia tortilis bipinnate leaf: a rachis with 10-14 pinna pairs of 18-24 pinnule pairs each."""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    frame = _leaf_frame(variant, S)
    _, hw, _, _ = frame
    mature, young, vein, _ = _leaf_palette("acacia", variant)

    rachis = _compound_axis(rng, frame, 0.015, 0.92)
    _draw_path(cv, rachis, 4.2, 1.6, vein * 0.80, vein, h_base=0.46, h_bump=0.12)
    n_pr = (12, 14, 10, 13)[variant]
    for pk in range(n_pr):
        f = 0.12 + 0.86 * (pk / float(n_pr - 1))
        t = 0.015 + 0.905 * f
        px, py, tang = _path_at(rachis, f)
        for sgn in (-1.0, 1.0):
            # Same two limits as the redwood side shoots, for pinnae leaving at about 62 deg
            span = min(0.80 * math.sin((0.16 + 0.76 * t) * math.pi) ** 0.6, (0.98 - t) / 0.52) * float(rng.uniform(0.90, 1.0))
            ang = 1.08 - 0.25 * f + float(rng.uniform(-0.05, 0.05))
            _draw_pinna(
                cv, px, py, tang + sgn * ang, hw * span / math.sin(ang), S * 0.027 * float(rng.uniform(0.92, 1.08)),
                int(rng.integers(18, 25)), -sgn * float(rng.uniform(0.02, 0.10)),
                mature * float(rng.uniform(0.94, 1.06)), (mature * (1.0 - f) + young * f) * float(rng.uniform(0.96, 1.08)),
                h_base=0.52, tilt=(0.0, 0.0),
            )
    return cv.rgb, cv.alpha, cv.height


def _lamina_sdf(
    tag: str, u: np.ndarray, t: np.ndarray, hw: float, hh: float, rng: np.random.Generator,
) -> tuple[np.ndarray, tuple[float, float], list[tuple[float, float]] | None]:
    """Species outline as an approximate signed distance (px, negative inside), vein hub and palmate vein tips in (u, t)."""
    au = np.abs(u)
    t0, t1, fill = LEAF_FILL.get(tag, (0.09, 0.97, 0.84))
    if tag == "maple":
        # Acer palmatum: 7 acuminate, doubly serrated lobes with a true cordate (indented) base at the petiole!
        hub_t, R = 0.36, 0.55
        lx, ly = (t - hub_t) / R, u * 0.5 / R
        # Compact cordate palm base (notched smoothly at petiole instead of a circular bottom bulge!)
        sd = np.maximum(np.sqrt(lx * lx + ly * ly + 1e-6) - 0.16, -lx - 0.06 + 0.14 * np.exp(-((ly / 0.12) ** 2)))
        tips = []
        for la, ll in ((0.0, 1.04), (0.60, 0.95), (-0.60, 0.95), (1.22, 0.78), (-1.22, 0.78), (1.96, 0.48), (-1.96, 0.48)):
            la += float(rng.uniform(-0.06, 0.06))
            ll *= float(rng.uniform(0.92, 1.05))
            along = lx * math.cos(la) + ly * math.sin(la)
            across = np.abs(-lx * math.sin(la) + ly * math.cos(la))
            q = np.clip(along / ll, 0.0, 1.0)
            blade = 0.421 * ll * (q + 0.05) ** 0.55 * (1.0 - q) ** 1.25
            teeth = (0.030 * (np.mod(q * 8.0, 1.0) - 0.4) + 0.011 * (np.mod(q * 24.0, 1.0) - 0.4)) * np.clip((q - 0.22) * 6.0, 0.0, 1.0) * (1.0 - q)
            sd = np.minimum(sd, np.maximum(across - np.maximum(0.0, blade + teeth), np.maximum(along - ll, -along)))
            tips.append((2.0 * R * ll * math.sin(la), hub_t + R * ll * math.cos(la)))
        return sd * R * hh, (0.0, hub_t), tips

    v = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    if tag == "aspen":  # Populus tremuloides: broad deltoid-orbicular, crenate margin, short acuminate tip
        half = fill * np.maximum(0.0, np.sin(v ** 0.62 * math.pi)) ** 0.62
        half = half * (1.0 - 0.045 * (1.0 - np.abs(np.sin(v * 15.0 * math.pi))))
    elif tag == "bamboo":  # Phyllostachys: lanceolate, widest near the base, long drawn-out tip
        half = fill * np.maximum(0.0, np.sin(v ** 0.60 * math.pi)) ** 0.85
    elif tag == "sagebrush":  # Artemisia tridentata: narrow wedge cut into 3 rounded teeth at the apex
        half = 0.13 + 0.50 * v ** 1.3
        top = 0.84 + 0.14 * np.sqrt(np.abs(np.cos(1.5 * math.pi * np.clip(u / 0.63, -1.0, 1.0))))
        sd = np.maximum((au - half) * hw, np.maximum((t0 - t) * hh, (t - top) * hh))
        return sd, (0.0, t0), None
    else:  # mangrove, Rhizophora mangle: entire elliptic blade
        half = fill * np.maximum(0.0, np.sin(v ** 0.82 * math.pi)) ** 0.72
    return np.maximum((au - half) * hw * 0.8, np.maximum((t0 - t) * hh, (t - t1) * hh)), (0.0, t0), None


def _make_single_leaf_renderer(tag: str):
    """Build a quadrant renderer that paints one leaf of `tag`: PROSPECT color, physical venation, aged margin."""
    def _render(rng: np.random.Generator, variant: int, q_size: int = 1024):
        cv = _BotanicalCanvas(q_size)
        S = float(q_size)
        cx, hw, yb, hh = _leaf_frame(variant, S)
        mature, young, c_vein, aged = _leaf_palette(tag, variant)
        yy, xx = np.mgrid[0:q_size, 0:q_size].astype(np.float32) + 0.5
        t = (yb - yy) / hh
        bow = float(rng.uniform(-0.05, 0.05))
        u = (xx - cx) / hw - bow * np.sin(np.clip(t, 0.0, 1.0) * math.pi)
        sd, hub, tips = _lamina_sdf(tag, u, t, hw, hh, rng)
        cov = np.clip(0.5 - sd / 1.4, 0.0, 1.0)

        def to_px(p: tuple[float, float]) -> tuple[float, float]:
            return cx + hw * (p[0] + bow * math.sin(p[1] * math.pi)), yb - hh * p[1]

        hub_px = to_px(hub)
        if tag == "bamboo":
            # Monocot: parallel veins run the length of the blade; auxin canalization of a dicot blade does not apply
            f = np.clip(np.abs(u) / np.maximum(0.84 * np.sin(np.clip((t - 0.09) / 0.88, 0.0, 1.0) ** 0.60 * math.pi), 0.02), 0.0, 1.0)
            vein = np.maximum(np.exp(-((np.abs(u) / 0.035) ** 2)), 0.40 * (0.5 + 0.5 * np.cos(f * 12.0 * math.pi)) ** 3)
            pillow = 1.0 - vein
        else:
            # Venation is solved at the 512 px output resolution and upsampled to the 2x supersampled canvas
            half_px = lambda p: (0.5 * p[0], 0.5 * p[1])
            v_lo, p_lo = synthesize_runions_venation(
                cov[::2, ::2], half_px(hub_px), primaries=None if tips is None else [half_px(to_px(p)) for p in tips],
                n_sources=220, n_secondary=5 if tag == "maple" else 9, seed=int(rng.integers(0, 2**31)),
            )
            vein, pillow = (
                np.clip(np.asarray(Image.fromarray(a.astype(np.float32)).resize((q_size, q_size), Image.Resampling.BICUBIC)), 0.0, 1.0)
                for a in (v_lo, p_lo)
            )

        noise = Image.fromarray(rng.random((9, 9)).astype(np.float32)).resize((q_size, q_size), Image.Resampling.BICUBIC)
        noise = np.clip(np.asarray(noise), 0.0, 1.0)
        g = np.clip(t, 0.0, 1.0)[..., None]
        col = (mature * (1.0 - g) + young * g) * (0.92 + 0.08 * pillow + 0.08 * noise)[..., None]
        col = col * (1.0 - 0.55 * vein[..., None]) + c_vein * (0.55 * vein[..., None])
        # Senescence starts at the margin, farthest from the vascular supply
        w_age = ((0.12, 0.0, 0.18, 0.42)[variant] * np.exp(np.minimum(sd, 0.0) / (0.03 * S)) * noise)[..., None]
        col = col * (1.0 - w_age) + aged * w_age
        height = 0.40 + 0.10 * pillow + 0.16 * vein

        foot = to_px((0.0, 0.012))
        end = to_px((0.0, hub[1] + 0.02))
        r_pet = S * (0.0055 if tag == "aspen" else 0.0075)
        cv.draw_curved_stroke(foot, (0.5 * (foot[0] + end[0]), 0.5 * (foot[1] + end[1])), end, r_pet, r_pet * 0.8, c_vein * 0.85, c_vein, h_base=0.42, h_bump=0.12)
        cv._blend_patch(0, q_size, 0, q_size, cov, np.clip(col, 0.005, 0.92).astype(np.float32), height.astype(np.float32))
        return cv.rgb, cv.alpha, cv.height
    return _render


def _render_willow_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024):
    """A curtain of 7 hanging Salix babylonica whips with veined lanceolate leaves; attached at the top edge."""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    cx, hw, _, _ = _leaf_frame(variant, S)
    mature, young, c_vein, _ = _leaf_palette("willow", variant)
    tr = SPECIES_LEAF_OPTICS["willow"]
    glaucous = prospect_d_leaf_optics(replace(tr, trichome_reflectance=0.08))[0]  # waxy underside
    c_whip = 0.6 * c_vein

    # One venation template, sampled by every leaf: at ~90 px per leaf separate solutions would be indistinguishable
    tv, tu = np.mgrid[0:256, 0:96].astype(np.float32)
    v_t = 1.0 - (tv + 0.5) / 256.0
    lens = np.abs((tu + 0.5) / 48.0 - 1.0) < np.sin(v_t ** 0.65 * math.pi) * (1.0 - 0.25 * v_t)
    vein_t, _ = synthesize_runions_venation(lens, (48.0, 254.0), n_sources=130, n_secondary=14, seed=int(rng.integers(0, 2**31)))

    def draw_leaf(x: float, y: float, ang: float, length: float, width: float, c0: np.ndarray, c1: np.ndarray, h: float) -> None:
        ca, sa = math.cos(ang), math.sin(ang)
        ex, ey = x + ca * length, y + sa * length
        pad = width + 4.0
        x0, x1 = max(0, int(min(x, ex) - pad)), min(q_size, int(max(x, ex) + pad) + 1)
        y0, y1 = max(0, int(min(y, ey) - pad)), min(q_size, int(max(y, ey) + pad) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - x, yy - y
        v = (dx * ca + dy * sa) / length
        av = np.clip(v, 0.0, 1.0)
        sickle = float(rng.uniform(-0.6, 0.6))
        w = (-dx * sa + dy * ca) / (0.5 * width) - sickle * np.sin(av * math.pi)
        half = np.sin(av ** 0.65 * math.pi) * (1.0 - 0.25 * av)
        sd = np.maximum((np.abs(w) - half) * 0.5 * width, np.maximum(-v, v - 1.0) * length)
        cov = np.clip(0.5 - sd / 1.3, 0.0, 1.0)
        vn = vein_t[np.clip(((1.0 - av) * 256.0).astype(int), 0, 255), np.clip(((w + 1.0) * 48.0).astype(int), 0, 95)]
        g = av[..., None]
        col = (c0 * (1.0 - g) + c1 * g) * (1.0 - 0.5 * vn[..., None]) + c_vein * (0.5 * vn[..., None])
        hgt = h + 0.10 * (1.0 - np.clip(np.abs(w), 0.0, 1.0) ** 2) + 0.08 * vn
        cv._blend_patch(y0, y1, x0, x1, cov, col, hgt, shadow_ao=0.18)

    whips = []
    for xo, y_len in ((-0.31, 0.62), (0.31, 0.66), (-0.21, 0.76), (0.22, 0.80), (-0.10, 0.82), (0.11, 0.84), (0.0, 0.88)):
        whips.append(_grow_path(
            rng, S, cx + 2.0 * hw * xo * float(rng.uniform(0.85, 1.10)), S * float(rng.uniform(0.032, 0.060)),
            0.5 * math.pi - 0.45 * xo + float(rng.uniform(-0.06, 0.06)), S * y_len * float(rng.uniform(0.92, 1.04)),
            0.75 * xo + float(rng.uniform(-0.10, 0.10)), 0.18, n=9, margin=0.032,
        ))
    for path in whips:
        _draw_path(cv, path, 2.2, 0.9, c_whip * 0.85, c_whip * 1.15, h_base=0.40, h_bump=0.14)
    lo_x, hi_x = cx - hw, cx + hw
    for wi, path in enumerate(whips):
        n_l = max(10, int(round(52.0 * _path_len(path) / (0.86 * S))))
        for li in range(n_l):
            f = 0.03 + 0.96 * li / float(n_l - 1)
            px, py, tang = _path_at(path, f)
            ang = tang + (1.0 if li % 2 else -1.0) * float(rng.uniform(0.16, 0.50))
            length = S * 0.088 * float(rng.uniform(0.80, 1.14)) * (1.0 - 0.20 * f)
            # Shorten leaves that would be cut by the UV window; a clipped leaf shows a straight edge
            ex, ey = px + math.cos(ang) * length, py + math.sin(ang) * length
            if not (lo_x + 10.0 < ex < hi_x - 10.0) or ey > 0.965 * S:
                length *= 0.55
            c0, c1 = (glaucous, glaucous) if float(rng.random()) < 0.26 else (mature, young)
            lum = (0.86 + 0.14 * wi / 6.0) * float(rng.uniform(0.92, 1.08))
            draw_leaf(px, py, ang, length, S * 0.0165 * float(rng.uniform(0.88, 1.12)), c0 * lum, c1 * lum, 0.46 + 0.02 * wi)
    return cv.rgb, cv.alpha, cv.height


def make_global_tree_atlases(cache_dir: Path | None = None) -> dict[str, tuple[bytes, bytes]]:
    """Build (or load from cache) the 8 single-leaf 1024x1024 RGBA + tangent-normal atlases."""
    # (tag, quadrant renderer, seed, bark swatch albedo, normal strength)
    specs = [
        ("redwood",   _render_redwood_quadrant,                9501, (0.145, 0.068, 0.032), 5.8),
        ("acacia",    _render_acacia_quadrant,                 9502, (0.088, 0.070, 0.054), 5.6),
        ("aspen",     _make_single_leaf_renderer("aspen"),     9503, (0.480, 0.460, 0.420), 5.4),
        ("willow",    _render_willow_quadrant,                 9504, (0.140, 0.120, 0.060), 5.6),
        ("maple",     _make_single_leaf_renderer("maple"),     9505, (0.082, 0.058, 0.048), 5.6),
        ("bamboo",    _make_single_leaf_renderer("bamboo"),    9506, (0.110, 0.160, 0.045), 5.5),
        ("mangrove",  _make_single_leaf_renderer("mangrove"),  9507, (0.092, 0.052, 0.038), 5.4),
        ("sagebrush", _make_single_leaf_renderer("sagebrush"), 9508, (0.240, 0.210, 0.170), 5.4),
    ]
    out: dict[str, tuple[bytes, bytes]] = {}
    for tag, fn, seed, bark, nstr in specs:
        bcol = np.array(bark, np.float32)
        if cache_dir is not None:
            pa = cache_dir / f"botanical_ext_v7_{tag}_rgba.png"
            pn = cache_dir / f"botanical_ext_v7_{tag}_nrm.png"
            if pa.is_file() and pn.is_file():
                out[tag] = (pa.read_bytes(), pn.read_bytes())
                continue
        ab, nb = _build_species_atlas(fn, seed, bcol, nstr, None, tag)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            pa.write_bytes(ab)
            pn.write_bytes(nb)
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


def make_cactus_and_plant_pbr_maps(res: int = 512, *, winter_dormant: bool = False) -> dict[str, tuple[Image.Image, Image.Image, Image.Image]]:
    """Synthesize supersampled procedural cuticle, venation, fenestration & gill PBR+Normal packs for non-woody flora.

    `winter_dormant` gives grass and fern their senesced pigment (chlorophyll resorbed: bleached straw, russet frond).
    A vertex tint cannot do this, because multiplying a green texture keeps its green/red ratio olive.
    """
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
        # Organic chlorophyll cellular mottling, depressed tertiary venation & waxy rainforest cuticle micro-relief!
        mottle_q = (
            0.50 * np.sin((xq * 11.0 + qi * 1.7) + 0.6 * np.cos(yq * 9.0 - qi)) * np.cos(yq * 13.0 + qi * 0.9)
            + 0.32 * np.sin(xq * 27.0 - yq * 23.0 + qi * 2.3)
            + 0.18 * np.cos(xq * 53.0 + yq * 47.0 - qi * 1.3)
        ).astype(np.float32)
        sec_rib = 0.06 * np.sin((vc_q - au_q * 0.24) * 34.0 * math.pi) * (1.0 - m_mid_q)
        h_mq = 0.45 + 0.30 * m_mid_q + 0.17 * m_lat_q + sec_rib * 0.35 + 0.035 * mottle_q
        alb_mq = (c_m0_base * (1.0 - vc_q[..., None].clip(0, 1)) + c_m1_base * vc_q[..., None].clip(0, 1)) * tone
        alb_mq = alb_mq * (1.0 + 0.16 * mottle_q[..., None] - 0.08 * np.clip(sec_rib, -1, 1)[..., None])
        # Subtle natural margin aging & chlorotic sun-dapple spots (breaks CG plastic look!)
        tip_age = np.clip((vc_q - 0.86) / 0.14, 0.0, 1.0) * np.clip(0.5 + 0.5 * mottle_q, 0.0, 1.0)
        c_russet = np.array([0.14, 0.11, 0.035], np.float32)
        alb_mq = alb_mq * (1.0 - 0.38 * tip_age[..., None]) + c_russet * (0.38 * tip_age[..., None])
        v_mx = np.maximum(m_mid_q, m_lat_q)
        alb_mq = alb_mq * (1.0 - 0.52 * v_mx[..., None]) + c_mv_base * tone * (0.52 * v_mx[..., None])
        # Waxy tropical cuticle gloss on lamina + slightly rougher sunken veins & glistening rain-film variation
        rgh_mq = np.clip(0.18 + 0.16 * (1.0 - v_mx) + 0.08 * mottle_q + 0.14 * tip_age, 0.14, 0.52)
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
    ee_v = np.maximum(m_mid * 0.85, m_lat * 0.65)
    ee_mot = (0.55 * np.sin(xx * 18.0 + 0.7 * np.cos(yy * 14.0)) * np.cos(yy * 16.0) + 0.45 * np.sin(xx * 39.0 - yy * 33.0)).astype(np.float32)
    h_ee = 0.42 + 0.28 * m_mid + 0.18 * m_lat + 0.04 * ee_mot
    c_e0 = np.array([0.018, 0.068, 0.018], np.float32)
    c_e1 = np.array([0.046, 0.125, 0.028], np.float32)
    # Natural subtle translucent sage-jade Alocasia venation (replaces cartoon neon-yellow stripes!)
    c_ev = np.array([0.095, 0.175, 0.052], np.float32)
    alb_ee = (c_e0 * (1.0 - vc[..., None].clip(0, 1)) + c_e1 * vc[..., None].clip(0, 1)) * (1.0 + 0.16 * ee_mot[..., None])
    alb_ee = alb_ee * (1.0 - 0.56 * ee_v[..., None]) + c_ev * (0.56 * ee_v[..., None])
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
    if winter_dormant:
        c_fn0, c_fn1, c_fnv = (np.array(c, np.float32) for c in ((0.13, 0.068, 0.030), (0.29, 0.170, 0.080), (0.34, 0.230, 0.125)))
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
    if winter_dormant:
        c_gr0, c_gr1 = np.array([0.30, 0.235, 0.140], np.float32), np.array([0.50, 0.430, 0.300], np.float32)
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
    snow_frost: float = 0.0,
    seed: int = 7810,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build 3 bough prototypes `(P, N, U, I, C)`: shaded interior, mid-crown, sunlit outer.

    Every species but willow is a phyllotactic shoot of individual leaves (`build_3d_phyllotactic_bough`). Willow is a fan
    of hanging strands. Willow invariant: vertices come in blocks of 9 (one twig or one strand), and within each block V
    increases downward.
    """
    if species_key != "willow":
        return build_3d_phyllotactic_bough(
            species_key, sim_to_yup_fn, compute_smooth_normals_fn, snow_frost=snow_frost, seed=seed,
        )

    from simulature.flora.foliage import _add_curved_sprig, _add_woody_twig, _finalize_volumetric_bough

    rng = np.random.default_rng(seed + (zlib.crc32(species_key.encode("utf-8")) % 997))
    z_axis = np.array([0.0, 0.0, 1.0], np.float32)
    sf = float(max(0.0, min(1.0, snow_frost)))
    frost_tint = np.array([1.14, 1.20, 1.28], np.float32)
    bark_w = np.array([0.72, 0.66, 0.46], np.float32)
    out_protos = []
    for pi, tint in enumerate(crown_light_tints(species_key)):
        c_root = tint * 0.80 * (1.0 - 0.30 * sf) + frost_tint * (0.30 * sf)
        c_tip = tint * (1.0 - 0.60 * sf) + frost_tint * (0.60 * sf)
        pts, uvs, cols, tris = [], [], [], []
        n_str = (10, 9, 11)[pi]
        len_lo, len_hi = ((1.35, 1.90), (1.45, 2.15), (1.65, 2.35))[pi]
        for fk in range(n_str):
            fan = (fk + 0.5) / float(n_str) * 2.0 - 1.0  # -1 .. +1 left to right
            yaw = fan * 1.18 + float(rng.uniform(-0.16, 0.16))
            reach_y = float(rng.uniform(0.08, 0.48))
            reach_x = float(np.clip(math.tan(yaw) * reach_y, -0.42, 0.42)) + 0.06 * fan
            # The twig must fall by more than the +-0.04 m bend `_add_woody_twig` adds, or its V order would invert
            reach = np.array([reach_x, reach_y, -float(rng.uniform(0.10, 0.18))], np.float32)
            tip, _, _, _ = _add_woody_twig(
                pts, uvs, cols, tris, np.zeros(3, np.float32), reach, float(np.linalg.norm(reach)), 0.0046, 0.0018, rng, bark_w,
            )
            out_h = np.array([reach_x, reach_y, 0.0], np.float32)
            out_h /= max(float(np.linalg.norm(out_h)), 1e-6)
            fwd = out_h * float(rng.uniform(0.03, 0.12)) - z_axis
            fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
            tw = float(rng.uniform(-1.15, 1.15))
            face = np.array([out_h[0] * math.cos(tw) - out_h[1] * math.sin(tw), out_h[0] * math.sin(tw) + out_h[1] * math.cos(tw), 0.0], np.float32)
            side = np.cross(fwd, face)
            side /= max(float(np.linalg.norm(side)), 1e-6)
            up = np.cross(side, fwd)
            _add_curved_sprig(
                pts, uvs, cols, tris, tip, fwd, side, up,
                length=float(rng.uniform(len_lo, len_hi)), width=float(rng.uniform(0.36, 0.48)),
                arch=float(rng.uniform(0.10, 0.18)), camber=float(rng.uniform(0.05, 0.09)),
                quad_idx=int(rng.integers(0, 4)), col_root=c_root, col_tip=c_tip,
                flip_u=bool(rng.integers(0, 2)), weeping_uv=True,
            )
        out_protos.append(_finalize_volumetric_bough(
            pts, uvs, cols, tris, sim_to_yup_fn, compute_smooth_normals_fn, blend_radial=0.22, sky_bias=0.20,
        ))
    return out_protos
