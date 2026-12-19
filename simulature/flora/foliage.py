"""Pure-Procedural Mathematical Botanical Foliage Synthesis for Simulature Yosemite Forest.

100% mathematical/procedural botanical anatomy (ZERO photogrammetry scans):
  1. Pinus ponderosa       (Ponderosa Pine)   - woody shoots, papery fascicle sheaths, curved 3-needle rosettes
  2. Calocedrus decurrens  (Incense Cedar)    - recursive 3-order lacy imbricate scale-leaf fan sprays
  3. Quercus kelloggii     (Calif. Black Oak) - crooked twigs + deeply 7-lobed bristle-tipped veined leaves
  4. Alnus rhombifolia     (Riparian Alder)   - arching twigs + doubly-serrated pleated parallel-veined leaves

Outputs:
  - 4x 1024x1024 2x2 RGBA Albedo+Alpha atlases (2x supersampled, 28-pass zero-halo RGB dilation)
  - 4x 1024x1024 tangent-space Normal maps (exact CybrVybe Vulkan/DX -dH/dx, +dH/dy_row convention)
  - True 3D branching twig + cambered multi-plane curved sprig bough prototypes with volumetric crown normals
    designed for Ada Hardware 4-State Opacity Micromaps (VK_EXT_opacity_micromap).
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def _lin_to_srgb(lin: np.ndarray) -> np.ndarray:
    return np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2)


def _dilate_rgba_and_normal(
    rgb: np.ndarray, alpha: np.ndarray, nrm: np.ndarray, passes: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    """Bleed foreground RGB and smoothly relaxed normals outward into transparent pixels (zero harsh edge spikes!)."""
    out_rgb = rgb.copy()
    out_nrm = nrm.copy()
    valid = alpha > 0.25
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    H, W = alpha.shape
    shifts = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    weights = (1.0, 1.0, 1.0, 1.0, 0.707, 0.707, 0.707, 0.707)
    for p_i in range(passes):
        if bool(valid.all()):
            break
        acc_rgb = np.zeros_like(out_rgb)
        acc_nrm = np.zeros_like(out_nrm)
        acc_w = np.zeros((H, W), dtype=np.float32)
        for (dy, dx), w in zip(shifts, weights):
            sy0, sy1 = max(0, -dy), H - max(0, dy)
            sx0, sx1 = max(0, -dx), W - max(0, dx)
            dy0, dy1 = max(0, dy), H - max(0, -dy)
            dx0, dx1 = max(0, dx), W - max(0, -dx)
            wf = valid[sy0:sy1, sx0:sx1].astype(np.float32) * w
            acc_rgb[dy0:dy1, dx0:dx1] += out_rgb[sy0:sy1, sx0:sx1] * wf[..., None]
            acc_nrm[dy0:dy1, dx0:dx1] += out_nrm[sy0:sy1, sx0:sx1] * wf[..., None]
            acc_w[dy0:dy1, dx0:dx1] += wf
        fill = (~valid) & (acc_w > 1e-4)
        if not bool(fill.any()):
            break
        inv = 1.0 / np.maximum(acc_w[fill], 1e-4)
        out_rgb[fill] = acc_rgb[fill] * inv[:, None]
        n_fill = acc_nrm[fill] * inv[:, None]
        # Relax exterior dilated normals gently toward flat +Z beyond 2px so mipmaps stay silky without neon fringes
        relax = min(0.85, max(0.0, (p_i - 1) / 10.0))
        n_fill = n_fill * (1.0 - relax) + flat_n[None, :] * relax
        nv = n_fill * 2.0 - 1.0
        nv /= np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-5)
        out_nrm[fill] = np.clip(nv * 0.5 + 0.5, 0.0, 1.0)
        valid[fill] = True
    return out_rgb, out_nrm


def _height_to_normal(height: np.ndarray, alpha: np.ndarray, strength: float = 5.5) -> np.ndarray:
    """Compute CybrVybe Vulkan/DX tangent-space normal map (-dH/dx, +dH/dy_row, +1) with zero edge cliff artifacts."""
    # Dilate strictly from fully-opaque interior pixels (alpha > 0.72) so anti-aliased fringe pixels never form height cliffs!
    h_pad = height.copy()
    valid = alpha > 0.72
    if not bool(valid.any()):
        valid = alpha > 0.15
    for _ in range(10):
        acc = np.zeros_like(h_pad)
        cnt = np.zeros_like(h_pad)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sh = np.roll(np.roll(h_pad, dy, axis=0), dx, axis=1)
            wf = sv.astype(np.float32)
            acc += sh * wf
            cnt += wf
        m = (~valid) & (cnt > 0.5)
        if not bool(m.any()):
            break
        h_pad[m] = acc[m] / cnt[m]
        valid[m] = True

    gx = np.clip((np.roll(h_pad, -1, axis=1) - np.roll(h_pad, 1, axis=1)) * strength, -1.6, 1.6)
    gy = np.clip((np.roll(h_pad, -1, axis=0) - np.roll(h_pad, 1, axis=0)) * strength, -1.6, 1.6)
    nx, ny, nz = -gx, gy, np.ones_like(h_pad, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    nrm = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1).astype(np.float32)
    return np.clip(nrm, 0.0, 1.0)


def _stamp_bark_swatch(rgb: np.ndarray, alpha: np.ndarray, height: np.ndarray, col_base: np.ndarray, rng: np.random.Generator) -> None:
    """Stamp a tiny 44x44 opaque bark swatch in the bottom-left corner (u=0..0.043, v=0.957..1.0) for 3D woody twigs."""
    H, W = alpha.shape
    sz = max(24, H // 22)
    y0 = H - sz
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    stri = 0.5 + 0.5 * np.sin(xx * 0.65 + np.sin(yy * 0.25) * 2.0)
    grain = 0.85 + 0.30 * stri + rng.uniform(-0.06, 0.06, (sz, sz)).astype(np.float32)
    rgb[y0:H, 0:sz] = np.clip(col_base[None, None, :] * grain[..., None], 0.01, 0.65)
    alpha[y0:H, 0:sz] = 1.0
    height[y0:H, 0:sz] = 0.45 + 0.22 * stri


class _BotanicalCanvas:
    """Fast supersampled float32 canvas for anti-aliased botanical curves, twigs, scale-leaves & lobed leaves."""

    def __init__(self, size: int = 1024) -> None:
        self.S = size
        self.rgb = np.zeros((size, size, 3), dtype=np.float32)
        self.alpha = np.zeros((size, size), dtype=np.float32)
        self.height = np.zeros((size, size), dtype=np.float32)

    def _blend_patch(
        self, y0: int, y1: int, x0: int, x1: int,
        cov: np.ndarray, p_rgb: np.ndarray, p_hgt: np.ndarray, shadow_ao: float = 0.0
    ) -> None:
        cov = np.clip(cov, 0.0, 1.0)
        if shadow_ao > 0.0:
            # Soft contact drop-shadow onto already-painted underlying foliage for real 3D cluster depth!
            sh = 1.0 - shadow_ao * np.clip(cov * 1.4, 0.0, 1.0) * self.alpha[y0:y1, x0:x1]
            self.rgb[y0:y1, x0:x1] *= sh[..., None]
        old_a = self.alpha[y0:y1, x0:x1]
        out_a = cov + old_a * (1.0 - cov)
        inv_a = 1.0 / np.maximum(out_a, 1e-5)
        self.rgb[y0:y1, x0:x1] = (
            p_rgb * cov[..., None] + self.rgb[y0:y1, x0:x1] * (old_a * (1.0 - cov))[..., None]
        ) * inv_a[..., None]
        self.height[y0:y1, x0:x1] = (
            p_hgt * cov + self.height[y0:y1, x0:x1] * (old_a * (1.0 - cov))
        ) * inv_a
        self.alpha[y0:y1, x0:x1] = out_a

    def draw_curved_stroke(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
        w0: float,
        w1: float,
        c0: np.ndarray,
        c1: np.ndarray,
        h_base: float = 0.5,
        h_bump: float = 0.25,
        aa_px: float = 1.25,
        shadow_ao: float = 0.0,
        bark_scales: bool = False,
    ) -> None:
        """Draw an anti-aliased quadratic Bezier botanical needle, shoot, petiole, or twig with cylindrical height."""
        S = self.S
        pad = int(math.ceil(max(w0, w1) + aa_px + 4))
        xs_c = [p0[0], p1[0], p2[0]]
        ys_c = [p0[1], p1[1], p2[1]]
        x0 = max(0, int(math.floor(min(xs_c))) - pad)
        x1 = min(S, int(math.ceil(max(xs_c))) + pad + 1)
        y0 = max(0, int(math.floor(min(ys_c))) - pad)
        y1 = min(S, int(math.ceil(max(ys_c))) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        # Fast adaptive segment count: 1 segment for straight stems/sheaths, 5 for gentle arcs
        mid_err = math.hypot(p1[0] - 0.5 * (p0[0] + p2[0]), p1[1] - 0.5 * (p0[1] + p2[1]))
        chord = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
        n_seg = 1 if (mid_err < 1.2 or chord < 24.0) else (4 if chord < 140.0 else 6)
        ts = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)
        omt = 1.0 - ts
        bx = (omt * omt * p0[0] + 2.0 * omt * ts * p1[0] + ts * ts * p2[0]).astype(np.float32)
        by = (omt * omt * p0[1] + 2.0 * omt * ts * p1[1] + ts * ts * p2[1]).astype(np.float32)

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        best_d2 = np.full(xx.shape, 1e12, dtype=np.float32)
        best_t = np.zeros(xx.shape, dtype=np.float32)
        best_side = np.zeros(xx.shape, dtype=np.float32)
        inv_n = 1.0 / float(n_seg)
        for k in range(n_seg):
            ax, ay = bx[k], by[k]
            dx, dy = bx[k + 1] - ax, by[k + 1] - ay
            len2 = max(dx * dx + dy * dy, 1e-6)
            px, py = xx - ax, yy - ay
            u = np.clip((px * dx + py * dy) / len2, 0.0, 1.0)
            rx, ry = px - u * dx, py - u * dy
            d2 = rx * rx + ry * ry
            m = d2 < best_d2
            if bool(m.any()):
                best_d2 = np.where(m, d2, best_d2)
                best_t = np.where(m, (k + u) * inv_n, best_t)
                s_val = (px * dy - py * dx) / math.sqrt(len2)
                best_side = np.where(m, s_val, best_side)

        dist = np.sqrt(best_d2)
        rad = np.maximum(0.5, w0 * (1.0 - best_t) + w1 * best_t)
        cov = np.clip((rad + 0.5 * aa_px - dist) / aa_px, 0.0, 1.0)
        if not bool((cov > 0.01).any()):
            return
        nr = np.clip(dist / np.maximum(rad, 0.5), 0.0, 1.0)
        cyl = np.sqrt(np.maximum(0.0, 1.0 - nr * nr))
        shade = 0.84 + 0.24 * cyl - 0.08 * np.clip(best_side / np.maximum(rad, 1.0), -1.0, 1.0)
        p_hgt = h_base + h_bump * cyl
        if bark_scales:
            sc = 0.5 + 0.5 * np.sin(best_t * 42.0 + np.abs(best_side) * 0.8)
            shade *= 0.84 + 0.28 * sc
            p_hgt += 0.06 * sc
        p_rgb = (c0[None, None, :] * (1.0 - best_t[..., None]) + c1[None, None, :] * best_t[..., None]) * shade[..., None]
        self._blend_patch(y0, y1, x0, x1, cov, np.clip(p_rgb, 0.005, 0.95), p_hgt, shadow_ao=shadow_ao)

    def draw_botanical_leaf(
        self,
        base_xy: tuple[float, float],
        angle_rad: float,
        length_px: float,
        width_px: float,
        species: str,
        c_base: np.ndarray,
        c_tip: np.ndarray,
        c_vein: np.ndarray,
        h_layer: float,
        rng: np.random.Generator,
        curl: float = 0.08,
    ) -> None:
        """Render a high-detail mathematical Black Oak (7-lobed bristle-tipped) OR White Alder (doubly-serrated pleated) leaf."""
        S = self.S
        ca, sa = math.cos(angle_rad), math.sin(angle_rad)
        # Conservative bounding box in canvas space
        cx = base_xy[0] + ca * (length_px * 0.5)
        cy = base_xy[1] + sa * (length_px * 0.5)
        rad_bb = math.hypot(length_px * 0.62, width_px * 0.72) + 8.0
        x0 = max(0, int(math.floor(cx - rad_bb)))
        x1 = min(S, int(math.ceil(cx + rad_bb)) + 1)
        y0 = max(0, int(math.floor(cy - rad_bb)))
        y1 = min(S, int(math.ceil(cy + rad_bb)) + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - base_xy[0], yy - base_xy[1]
        # Local leaf coordinates: v along midrib [0..1], u across width [-1..1]
        v = (dx * ca + dy * sa) / max(length_px, 1.0)
        u_raw = (-dx * sa + dy * ca) / max(width_px * 0.5, 1.0)
        # Organic curved midrib asymmetry
        u = u_raw - curl * np.sin(v * math.pi)
        av = np.clip(v, 0.0, 1.0)
        au = np.abs(u)

        if species == "oak":
            # Authentic Quercus kelloggii (California Black Oak):
            # 3 pairs of deep bristle-tipped lateral lobes + pointed 3-toothed terminal crown lobe!
            env = np.sin(np.power(np.clip(av, 0.0, 1.0), 0.78) * math.pi)
            # Deep U-sinuses & dramatic pointed lobes (asymmetrical left/right phase shift for natural growth!)
            asym = float(rng.uniform(-0.18, 0.18))
            phase = np.where(u >= 0.0, 0.0, asym)
            # 3 lateral lobe peaks at v ~ 0.24, 0.50, 0.76
            lobe_wave = (
                0.56 * np.exp(-(((av - 0.23 - phase * 0.08) / 0.095) ** 2))
                + 0.88 * np.exp(-(((av - 0.49 + phase * 0.06) / 0.105) ** 2))
                + 0.78 * np.exp(-(((av - 0.74 - phase * 0.05) / 0.095) ** 2))
                + 0.36 * np.exp(-(((av - 0.91) / 0.075) ** 2))
            )
            # Sharp secondary sub-teeth along each lobe tip
            sub_tooth = 0.14 * np.power(np.maximum(0.0, np.sin(av * 28.0 + phase * 3.0)), 2.0) * lobe_wave
            half_w = np.where((v > 0.0) & (v < 1.02), (0.24 * env + 0.78 * lobe_wave + sub_tooth) * np.clip(v * 7.0, 0.0, 1.0) * np.clip((1.02 - v) * 8.0, 0.0, 1.0), 0.0)
            # Crisp SDF distance in pixels
            signed_px = (au - half_w) * (width_px * 0.5)
            # Also clip cleanly past base & tip
            signed_px = np.maximum(signed_px, np.maximum(-v * length_px, (v - 1.02) * length_px))
            cov = np.clip(0.65 - signed_px / 1.45, 0.0, 1.0)

            # Venation: raised midrib + 3 pairs of primary lobe veins angling cleanly into each lobe peak!
            mid_w = 0.055 * (1.0 - 0.65 * av)
            mid_v = np.exp(-((au / np.maximum(mid_w, 0.012)) ** 2)) * np.clip((0.96 - av) * 6.0, 0.0, 1.0)
            lat_v = np.zeros_like(av)
            for lv0 in (0.14, 0.36, 0.60, 0.80):
                # Vein runs diagonally outward from (u=0, v=lv0) toward lobe tip at slope ~0.48
                v_line = lv0 + au * 0.24
                lat_v = np.maximum(lat_v, np.exp(-(((av - v_line) / 0.016) ** 2)) * np.clip(1.0 - au * 0.65, 0.0, 1.0))
            vein_mask = np.clip(mid_v + 0.72 * lat_v, 0.0, 1.0)
            # Gently pillowed lamina + raised veins + subtle cupped curvature
            pillow = 0.08 * np.sin(np.clip(au / np.maximum(half_w, 0.08), 0.0, 1.0) * math.pi)
            cup = 0.14 * (1.0 - np.clip(au / np.maximum(half_w, 0.1), 0.0, 1.0) ** 2)
            p_hgt = h_layer + cup + pillow + 0.11 * vein_mask
        else:
            # Authentic Alnus rhombifolia (Riparian White Alder):
            # Broad ovate doubly-serrated leaf with signature corrugated parallel pinnate veins!
            env = np.sin(np.power(np.clip(av, 0.0, 1.0), 0.72) * math.pi)
            # Doubly-serrated sawtooth edge (9 primary teeth + fine secondary serrations)
            n_veins = 9.0
            tooth_p = np.mod(av * n_veins + (0.0 if True else 0.5), 1.0)
            serr = (0.095 * (1.0 - tooth_p) + 0.032 * np.sin(av * n_veins * 6.283 * 2.0)) * np.clip(av * 4.5, 0.0, 1.0) * np.clip((1.0 - av) * 5.0, 0.0, 1.0)
            half_w = np.where((v > 0.0) & (v < 1.01), (0.94 * env + serr), 0.0)
            signed_px = (au - half_w) * (width_px * 0.5)
            signed_px = np.maximum(signed_px, np.maximum(-v * length_px, (v - 1.01) * length_px))
            cov = np.clip(0.65 - signed_px / 1.45, 0.0, 1.0)

            # Deeply pleated parallel pinnate veins (unmistakable Alder look!)
            mid_w = 0.048 * (1.0 - 0.62 * av)
            mid_v = np.exp(-((au / np.maximum(mid_w, 0.012)) ** 2))
            v_coord = (av - au * 0.34) * n_veins
            v_frac = np.abs(v_coord - np.round(v_coord))
            lat_v = np.exp(-((v_frac / 0.085) ** 2)) * np.clip(1.0 - au * 0.35, 0.0, 1.0) * np.clip(av * 5.0, 0.0, 1.0)
            vein_mask = np.clip(mid_v + 0.78 * lat_v, 0.0, 1.0)
            # Corrugated accordion pleating between parallel veins!
            pleat = 0.11 * np.sin(np.clip(v_frac * 2.0, 0.0, 1.0) * math.pi) * np.clip(1.0 - au * 0.5, 0.1, 1.0)
            cup = 0.12 * (1.0 - np.clip(au / np.maximum(half_w, 0.1), 0.0, 1.0) ** 2)
            p_hgt = h_layer + cup + pleat - 0.06 * lat_v + 0.09 * mid_v

        if not bool((cov > 0.01).any()):
            return

        # Natural botanical color graduation: deeper chlorophyll at base -> sunlit yellow-green apex + subtle sun-scorch/aging!
        edge_prox = np.clip(au / np.maximum(half_w, 0.12), 0.0, 1.0)
        mottle = 0.90 + 0.16 * np.sin(av * 14.0 + u * 6.0) * np.cos(av * 9.0 - u * 8.0)
        leaf_col = (c_base[None, None, :] * (1.0 - av[..., None]) + c_tip[None, None, :] * av[..., None]) * mottle[..., None]
        # Subtle warm sunlit carotenoid rim & occasional dry margin tip scorch (breaks uniform CG green!)
        scorch_prob = float(rng.uniform(0.0, 1.0))
        if scorch_prob > 0.62:
            scorch_m = np.clip((edge_prox - 0.72) * 3.6, 0.0, 1.0) * np.clip((av - 0.35) * 1.8, 0.0, 1.0)
            c_scorch = np.array([0.165, 0.115, 0.028], dtype=np.float32)
            leaf_col = leaf_col * (1.0 - 0.55 * scorch_m[..., None]) + c_scorch[None, None, :] * (0.55 * scorch_m[..., None])
        leaf_col *= (0.91 + 0.22 * (edge_prox ** 2))[..., None]
        # Blend crisp venation color
        leaf_col = leaf_col * (1.0 - 0.52 * vein_mask[..., None]) + c_vein[None, None, :] * (0.52 * vein_mask[..., None])
        self._blend_patch(y0, y1, x0, x1, cov, np.clip(leaf_col, 0.008, 0.92), p_hgt, shadow_ao=0.24)


def _render_ponderosa_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one 1024x1024 supersampled Ponderosa Pine branchlet (fine real-scale 2mm needles, rich Yosemite pine chlorophyll!)."""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    # Authentic Yosemite Pinus ponderosa linear chlorophyll (rich dark Sierra pine green -> sunlit olive tips!)
    tone = [0.92, 1.02, 1.10, 0.86][variant]
    c_inner = np.array([0.022, 0.052, 0.013], np.float32) * tone
    c_mid = np.array([0.044, 0.088, 0.020], np.float32) * tone
    c_tip = np.array([0.078, 0.132, 0.028], np.float32) * tone
    c_aged = np.array([0.165, 0.092, 0.028], np.float32)
    c_sheath = np.array([0.145, 0.100, 0.054], np.float32)
    c_twig = np.array([0.095, 0.056, 0.030], np.float32)

    # 5-shoot branching Ponderosa pine bough safely inside 5% margin!
    base = (S * 0.50, S * 0.93)
    mid = (S * (0.50 + float(rng.uniform(-0.04, 0.04))), S * 0.56)
    tip = (S * (0.50 + float(rng.uniform(-0.05, 0.05))), S * 0.24)
    branches = [(base, mid, tip, 8.5, 3.8, 30)]
    for lvl, (t_lo, t_hi, l_lo, l_hi, ang_lo, ang_hi, nf) in enumerate([
        (0.24, 0.42, 0.26, 0.34, 0.72, 1.05, 18),
        (0.50, 0.68, 0.20, 0.28, 0.52, 0.82, 14),
    ]):
        for sgn in (-1.0, 1.0):
            t_f = float(rng.uniform(t_lo, t_hi))
            fx = base[0] * (1 - t_f) + tip[0] * t_f
            fy = base[1] * (1 - t_f) + tip[1] * t_f
            f_len = S * float(rng.uniform(l_lo, l_hi))
            ang_f = -math.pi * 0.5 + sgn * float(rng.uniform(ang_lo, ang_hi))
            fm = (fx + math.cos(ang_f) * f_len * 0.52, fy + math.sin(ang_f) * f_len * 0.52)
            ft = (float(np.clip(fx + math.cos(ang_f) * f_len, S * 0.14, S * 0.86)),
                  float(np.clip(fy + math.sin(ang_f) * f_len, S * 0.16, S * 0.86)))
            branches.append(((fx, fy), fm, ft, 5.4 if lvl == 0 else 4.2, 2.4, nf))

    def eval_bez(p0, p1, p2, t):
        omt = 1.0 - t
        x = omt * omt * p0[0] + 2 * omt * t * p1[0] + t * t * p2[0]
        y = omt * omt * p0[1] + 2 * omt * t * p1[1] + t * t * p2[1]
        dx = 2 * omt * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0])
        dy = 2 * omt * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1])
        return x, y, math.atan2(dy, dx)

    for pass_layer in (0, 1, 2):
        if pass_layer == 1:
            for p0, p1, p2, w0, w1, _ in branches:
                cv.draw_curved_stroke(p0, p1, p2, w0, w1, c_twig * 0.85, c_twig * 1.12, h_base=0.46, h_bump=0.20, aa_px=1.5, bark_scales=True)
            continue

        is_front = (pass_layer == 2)
        for bi, (p0, p1, p2, _, _, n_fasc) in enumerate(branches):
            for fi in range(n_fasc):
                if ((fi + bi) % 2 == 0) != is_front:
                    continue
                tf = 0.16 + 0.84 * (fi / float(max(1, n_fasc - 1))) ** 0.85
                bx, by, tang = eval_bez(p0, p1, p2, tf)
                sides = (-1.0, 1.0) if tf < 0.86 else (-1.0, 0.0, 1.0)
                for sgn in sides:
                    spread = (1.02 * (1.0 - 0.56 * tf) + float(rng.uniform(-0.22, 0.22))) * sgn
                    if sgn == 0.0:
                        spread = float(rng.uniform(-0.22, 0.22))
                    base_ang = tang + spread
                    sh_len = S * 0.017
                    sx1 = bx + math.cos(base_ang) * sh_len
                    sy1 = by + math.sin(base_ang) * sh_len
                    if is_front:
                        cv.draw_curved_stroke((bx, by), ((bx + sx1) * 0.5, (by + sy1) * 0.5), (sx1, sy1), 2.8, 2.2, c_sheath * 0.85, c_sheath * 1.15, h_base=0.55, h_bump=0.12)
                    is_aged = (rng.random() < (0.09 if variant != 3 else 0.14)) and tf < 0.48
                    for ni in (-1, 0, 1):
                        n_ang = base_ang + ni * float(rng.uniform(0.08, 0.15)) + float(rng.uniform(-0.04, 0.04))
                        n_len = S * float(rng.uniform(0.115, 0.175)) * (0.82 + 0.26 * math.sin(tf * math.pi)) * (0.88 if bi > 0 else 1.0)
                        bend = float(rng.uniform(-0.18, 0.18)) + 0.14 * sgn
                        mx = bx + math.cos(n_ang) * (n_len * 0.54) - math.sin(n_ang) * (n_len * bend * 0.45)
                        my = by + math.sin(n_ang) * (n_len * 0.54) + math.cos(n_ang) * (n_len * bend * 0.45)
                        ex = np.clip(bx + math.cos(n_ang + bend * 0.35) * n_len, S * 0.055, S * 0.945)
                        ey = np.clip(by + math.sin(n_ang + bend * 0.35) * n_len, S * 0.055, S * 0.945)
                        if is_aged:
                            nb = c_aged * float(rng.uniform(0.75, 1.05))
                            nt = c_aged * float(rng.uniform(1.05, 1.25))
                        else:
                            depth_k = 1.04 if is_front else 0.72
                            mix_k = float(rng.uniform(0.25, 0.95)) * (0.65 + 0.35 * tf)
                            nb = (c_inner * (1 - mix_k * 0.45) + c_mid * (mix_k * 0.45)) * depth_k
                            nt = (c_mid * (1 - mix_k) + c_tip * mix_k) * depth_k
                        # Fine razor-sharp 2.8->1.6px needles at 1024px => authentic delicate ~2mm pine needles close AND far!
                        cv.draw_curved_stroke(
                            (bx, by), (mx, my), (float(ex), float(ey)),
                            w0=2.9, w1=1.6, c0=nb, c1=nt,
                            h_base=0.62 if is_front else 0.34, h_bump=0.20, aa_px=1.25,
                            shadow_ao=0.14 if is_front else 0.0,
                        )
    return cv.rgb, cv.alpha, cv.height


def _render_cedar_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one 1024x1024 supersampled Yosemite Incense Cedar delicate lacy scale-leaf fan spray."""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    tone = [0.92, 1.02, 1.10, 0.86][variant]
    c_stem = np.array([0.125, 0.062, 0.028], np.float32)
    c_deep = np.array([0.024, 0.058, 0.013], np.float32) * tone
    c_mid = np.array([0.052, 0.096, 0.020], np.float32) * tone
    c_tip = np.array([0.092, 0.140, 0.030], np.float32) * tone
    c_node = np.array([0.115, 0.158, 0.044], np.float32) * tone

    def draw_scale_spraylet(ox: float, oy: float, ang: float, length: float, width: float, depth_k: float, h_base: float):
        """Vectorized analytical Calocedrus decurrens fine imbricate paired V-scale spraylet."""
        ca, sa = math.cos(ang), math.sin(ang)
        cx = ox + ca * (length * 0.5)
        cy = oy + sa * (length * 0.5)
        rad_bb = math.hypot(length * 0.56, width * 2.4) + 6.0
        x0 = max(0, int(math.floor(cx - rad_bb)))
        x1 = min(q_size, int(math.ceil(cx + rad_bb)) + 1)
        y0 = max(0, int(math.floor(cy - rad_bb)))
        y1 = min(q_size, int(math.ceil(cy + rad_bb)) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xx - ox, yy - oy
        v = (dx * ca + dy * sa) / max(length, 1.0)
        u_raw = (-dx * sa + dy * ca) / max(width * 1.40, 1.0)
        curl = float(rng.uniform(-0.14, 0.14))
        u = u_raw - curl * np.sin(np.clip(v, 0.0, 1.0) * math.pi)
        av = np.clip(v, 0.0, 1.0)
        au = np.abs(u)
        n_nodes = max(5.0, length / 11.5)
        node_f = np.mod(av * n_nodes, 1.0)
        flare = 0.62 + 0.44 * np.power(node_f, 0.72)
        taper = (1.04 - 0.56 * av) * np.clip(av * 10.0, 0.0, 1.0) * np.clip((1.03 - av) * 9.0, 0.0, 1.0)
        half_w = np.where((v > -0.02) & (v < 1.03), taper * flare, 0.0)
        signed_px = (au - half_w) * (width * 1.40)
        signed_px = np.maximum(signed_px, np.maximum(-v * length, (v - 1.03) * length))
        cov = np.clip(0.65 - signed_px / 1.30, 0.0, 1.0)
        if not bool((cov > 0.01).any()):
            return
        v_seam = np.abs(np.mod(av * n_nodes - au * 0.45, 1.0) - 0.88)
        seam_m = np.exp(-((v_seam / 0.10) ** 2))
        ridge = np.sqrt(np.maximum(0.0, 1.0 - np.clip(au / np.maximum(half_w, 0.15), 0.0, 1.0) ** 2))
        p_hgt = h_base + 0.18 * ridge + 0.09 * node_f - 0.05 * seam_m
        col = (c_deep[None, None, :] * (1.0 - av[..., None] * 0.55) + c_mid[None, None, :] * (av[..., None] * 0.55)) * (1.0 - av[..., None] * 0.55) + c_tip[None, None, :] * (av[..., None] * 0.55)
        col = (col * (0.86 + 0.24 * ridge[..., None]) + c_node[None, None, :] * (0.28 * seam_m[..., None])) * depth_k
        cv._blend_patch(y0, y1, x0, x1, cov, np.clip(col, 0.008, 0.92), p_hgt, shadow_ao=0.14)

    p0 = (S * 0.50, S * 0.94)
    p1 = (S * (0.50 + float(rng.uniform(-0.07, 0.07))), S * 0.54)
    p2 = (S * (0.50 + float(rng.uniform(-0.09, 0.09))), S * 0.14)
    cv.draw_curved_stroke(p0, p1, p2, 4.4, 1.4, c_stem * 0.88, c_deep * 1.15, h_base=0.46, h_bump=0.16, bark_scales=True)

    # Lush yet airy Calocedrus decurrens feather-plume branching (~42% rich canopy fill with lacy light-filtering edges!)
    for i in range(14):
        tf = 0.08 + 0.86 * (i / 13.0)
        omt = 1.0 - tf
        bx = omt * omt * p0[0] + 2 * omt * tf * p1[0] + tf * tf * p2[0]
        by = omt * omt * p0[1] + 2 * omt * tf * p1[1] + tf * tf * p2[1]
        dx = 2 * omt * (p1[0] - p0[0]) + 2 * tf * (p2[0] - p1[0])
        dy = 2 * omt * (p1[1] - p0[1]) + 2 * tf * (p2[1] - p1[1])
        tang = math.atan2(dy, dx)
        env = math.sin(tf * math.pi) ** 0.65 * (1.10 - 0.30 * tf)
        for sgn in (-1.0, 1.0):
            lat_len = S * (0.14 + 0.25 * env) * float(rng.uniform(0.86, 1.14))
            ang2 = tang + sgn * float(rng.uniform(0.56, 0.90)) * (1.04 - 0.26 * tf)
            bend = sgn * float(rng.uniform(0.10, 0.22))
            m2 = (bx + math.cos(ang2) * lat_len * 0.52, by + math.sin(ang2) * lat_len * 0.52)
            e2 = (float(np.clip(bx + math.cos(ang2 + bend) * lat_len, S * 0.06, S * 0.94)),
                  float(np.clip(by + math.sin(ang2 + bend) * lat_len, S * 0.06, S * 0.92)))
            cv.draw_curved_stroke((bx, by), m2, e2, 2.5 * (1 - 0.35 * tf), 1.0, c_stem * 0.45 + c_deep * 0.55, c_mid * 1.08, h_base=0.44, h_bump=0.11)
            n_sub = max(4, int(lat_len / 34.0))
            for si in range(n_sub):
                sf = 0.14 + 0.82 * (si / float(max(1, n_sub - 1)))
                sx = bx * (1 - sf) + e2[0] * sf
                sy = by * (1 - sf) + e2[1] * sf
                s_env = (1.0 - 0.38 * sf) * float(rng.uniform(0.84, 1.16))
                for ls in (-1.0, 1.0):
                    a3 = ang2 + bend * sf + ls * float(rng.uniform(0.36, 0.64))
                    l3 = min(lat_len * 0.44 * s_env, S * 0.112)
                    depth_k = 0.84 + 0.28 * (0.5 * tf + 0.5 * sf)
                    draw_scale_spraylet(sx, sy, a3, l3, width=4.3 * (1.0 - 0.18 * tf), depth_k=depth_k, h_base=0.50 + 0.12 * sf)
            draw_scale_spraylet(e2[0] - math.cos(ang2) * 10.0, e2[1] - math.sin(ang2) * 10.0, ang2 + bend, min(lat_len * 0.34, S * 0.105), 3.9, 1.12, 0.64)
    for ls in (-0.38, 0.0, 0.38):
        draw_scale_spraylet(p2[0], p2[1] + 12.0, -math.pi * 0.5 + ls + float(rng.uniform(-0.08, 0.08)), S * 0.115, 4.1, 1.14, 0.66)
    return cv.rgb, cv.alpha, cv.height


def _render_oak_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one 1024x1024 supersampled 3-fork California Black Oak branchlet with 19 real-world-sized (12-15cm) 7-lobed oak leaves!"""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    tone = [0.92, 1.02, 1.10, 0.86][variant]
    c_twig = np.array([0.085, 0.064, 0.046], np.float32)
    c_petiole = np.array([0.088, 0.105, 0.036], np.float32)
    c_base = np.array([0.032, 0.068, 0.015], np.float32) * tone
    c_tip = np.array([0.086, 0.132, 0.028], np.float32) * tone
    c_vein = np.array([0.125, 0.172, 0.046], np.float32) * tone

    # 3-fork gnarled woody oak branchlet (central stem + 2 lateral forks -> dense real-scale canopy cluster!)
    p0 = (S * 0.50, S * 0.94)
    p1 = (S * (0.50 + float(rng.uniform(-0.05, 0.05))), S * 0.60)
    p2 = (S * (0.50 + float(rng.uniform(-0.06, 0.06))), S * 0.25)
    twigs = [(p0, p1, p2, 6.8, 2.8, [
        (0.28, -1.05, 0.19, 0.78, 0.36), (0.36,  1.05, 0.19, 0.82, 0.40),
        (0.56, -0.92, 0.21, 0.92, 0.50), (0.64,  0.90, 0.21, 0.96, 0.54),
        (0.84, -0.62, 0.19, 1.04, 0.64), (0.88,  0.60, 0.19, 1.06, 0.68),
        (0.98,  0.04, 0.19, 1.10, 0.74),
    ])]
    for sgn, t_fork, a_fork in ((-1.0, 0.32, -0.78), (1.0, 0.40, 0.76)):
        fx = p0[0] * (1 - t_fork) + p2[0] * t_fork
        fy = p0[1] * (1 - t_fork) + p2[1] * t_fork
        fl = S * float(rng.uniform(0.30, 0.35))
        ang_f = -math.pi * 0.5 + a_fork + float(rng.uniform(-0.10, 0.10))
        fm = (fx + math.cos(ang_f) * fl * 0.52, fy + math.sin(ang_f) * fl * 0.52)
        ft = (float(np.clip(fx + math.cos(ang_f) * fl, S * 0.20, S * 0.80)),
              float(np.clip(fy + math.sin(ang_f) * fl, S * 0.24, S * 0.80)))
        twigs.append(((fx, fy), fm, ft, 4.6, 2.2, [
            (0.28, -0.95, 0.18, 0.84, 0.42), (0.38,  0.95, 0.18, 0.86, 0.46),
            (0.66, -0.75, 0.19, 0.96, 0.56), (0.74,  0.75, 0.19, 1.00, 0.60),
            (0.96, -0.25, 0.18, 1.06, 0.68), (0.98,  0.30, 0.18, 1.08, 0.72),
        ]))

    for tp0, tp1, tp2, w0, w1, _ in twigs:
        cv.draw_curved_stroke(tp0, tp1, tp2, w0, w1, c_twig * 0.82, c_twig * 1.12, h_base=0.38, h_bump=0.20, bark_scales=True)

    for tp0, tp1, tp2, _, _, plan in twigs:
        for tf, a_off, l_fr, d_tint, h_lay in plan:
            tf_j = float(np.clip(tf + rng.uniform(-0.04, 0.04), 0.16, 0.99))
            omt = 1.0 - tf_j
            bx = omt * omt * tp0[0] + 2 * omt * tf_j * tp1[0] + tf_j * tf_j * tp2[0]
            by = omt * omt * tp0[1] + 2 * omt * tf_j * tp1[1] + tf_j * tf_j * tp2[1]
            dx = 2 * omt * (tp1[0] - tp0[0]) + 2 * tf_j * (tp2[0] - tp1[0])
            dy = 2 * omt * (tp1[1] - tp0[1]) + 2 * tf_j * (tp2[1] - tp1[1])
            tang = math.atan2(dy, dx)
            ang = tang + a_off + float(rng.uniform(-0.18, 0.18))
            pet_l = S * float(rng.uniform(0.022, 0.036))
            lx = bx + math.cos(ang) * pet_l
            ly = by + math.sin(ang) * pet_l
            cv.draw_curved_stroke((bx, by), (0.5 * (bx + lx), 0.5 * (by + ly)), (lx, ly), 2.4, 1.8, c_twig, c_petiole, h_base=h_lay - 0.05, h_bump=0.08)
            leaf_l = S * l_fr * float(rng.uniform(0.88, 1.12))
            leaf_w = leaf_l * float(rng.uniform(0.68, 0.78))
            # Clamp leaf origin so leaf tip never clips quadrant border!
            ex_t = lx + math.cos(ang) * leaf_l
            ey_t = ly + math.sin(ang) * leaf_l
            if ex_t < S * 0.05 or ex_t > S * 0.95 or ey_t < S * 0.05 or ey_t > S * 0.95:
                leaf_l *= 0.78
                leaf_w *= 0.78
            gold_shift = np.array([1.12, 1.03, 0.86], np.float32) if (variant == 2 and d_tint > 1.00) else np.array([1.0, 1.0, 1.0], np.float32)
            lv = float(rng.uniform(0.90, 1.10)) * d_tint
            cv.draw_botanical_leaf(
                (lx, ly), ang, leaf_l, leaf_w, "oak",
                c_base * lv * gold_shift, c_tip * lv * gold_shift, c_vein * lv * gold_shift,
                h_layer=h_lay, rng=rng, curl=float(rng.uniform(-0.12, 0.12)),
            )
    return cv.rgb, cv.alpha, cv.height


def _render_alder_quadrant(rng: np.random.Generator, variant: int, q_size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one 1024x1024 supersampled 3-fork Riparian White Alder branchlet with 25 real-world-sized (7-9cm) pleated serrated leaves!"""
    cv = _BotanicalCanvas(q_size)
    S = float(q_size)
    tone = [0.92, 1.02, 1.10, 0.86][variant]
    c_twig = np.array([0.095, 0.088, 0.066], np.float32)
    c_petiole = np.array([0.082, 0.120, 0.034], np.float32)
    c_base = np.array([0.030, 0.078, 0.017], np.float32) * tone
    c_tip = np.array([0.086, 0.148, 0.030], np.float32) * tone
    c_vein = np.array([0.126, 0.188, 0.050], np.float32) * tone

    p0 = (S * 0.50, S * 0.94)
    p1 = (S * (0.50 + float(rng.uniform(-0.06, 0.06))), S * 0.58)
    p2 = (S * (0.50 + float(rng.uniform(-0.07, 0.07))), S * 0.22)
    twigs = [(p0, p1, p2, 5.4, 2.2, [
        (0.18, -1.08, 0.155, 0.80, 0.34), (0.24,  1.06, 0.155, 0.82, 0.38),
        (0.40, -1.00, 0.170, 0.88, 0.44), (0.46,  0.98, 0.170, 0.92, 0.48),
        (0.62, -0.88, 0.165, 0.98, 0.54), (0.68,  0.86, 0.165, 1.00, 0.58),
        (0.84, -0.60, 0.150, 1.06, 0.66), (0.88,  0.56, 0.148, 1.08, 0.70),
        (0.98,  0.02, 0.148, 1.12, 0.76),
    ])]
    for sgn, t_fork, a_fork in ((-1.0, 0.28, -0.78), (1.0, 0.36, 0.76)):
        fx = p0[0] * (1 - t_fork) + p2[0] * t_fork
        fy = p0[1] * (1 - t_fork) + p2[1] * t_fork
        fl = S * float(rng.uniform(0.32, 0.37))
        ang_f = -math.pi * 0.5 + a_fork + float(rng.uniform(-0.10, 0.10))
        fm = (fx + math.cos(ang_f) * fl * 0.52, fy + math.sin(ang_f) * fl * 0.52)
        ft = (float(np.clip(fx + math.cos(ang_f) * fl, S * 0.18, S * 0.82)),
              float(np.clip(fy + math.sin(ang_f) * fl, S * 0.22, S * 0.82)))
        twigs.append(((fx, fy), fm, ft, 3.8, 1.8, [
            (0.20, -1.00, 0.145, 0.82, 0.38), (0.28,  0.98, 0.145, 0.84, 0.42),
            (0.48, -0.90, 0.155, 0.92, 0.48), (0.56,  0.88, 0.155, 0.95, 0.52),
            (0.76, -0.72, 0.148, 1.02, 0.60), (0.82,  0.70, 0.145, 1.04, 0.64),
            (0.96, -0.25, 0.138, 1.08, 0.70), (0.98,  0.22, 0.138, 1.10, 0.74),
        ]))

    for tp0, tp1, tp2, w0, w1, _ in twigs:
        cv.draw_curved_stroke(tp0, tp1, tp2, w0, w1, c_twig * 0.85, c_twig * 1.15, h_base=0.38, h_bump=0.16, bark_scales=True)

    for tp0, tp1, tp2, _, _, plan in twigs:
        for tf, a_off, l_fr, d_tint, h_lay in plan:
            tf_j = float(np.clip(tf + rng.uniform(-0.03, 0.03), 0.14, 0.99))
            omt = 1.0 - tf_j
            bx = omt * omt * tp0[0] + 2 * omt * tf_j * tp1[0] + tf_j * tf_j * tp2[0]
            by = omt * omt * tp0[1] + 2 * omt * tf_j * tp1[1] + tf_j * tf_j * tp2[1]
            dx = 2 * omt * (tp1[0] - tp0[0]) + 2 * tf_j * (tp2[0] - tp1[0])
            dy = 2 * omt * (tp1[1] - tp0[1]) + 2 * tf_j * (tp2[1] - tp1[1])
            tang = math.atan2(dy, dx)
            ang = tang + a_off + float(rng.uniform(-0.14, 0.14))
            pet_l = S * float(rng.uniform(0.018, 0.028))
            lx = bx + math.cos(ang) * pet_l
            ly = by + math.sin(ang) * pet_l
            cv.draw_curved_stroke((bx, by), (0.5 * (bx + lx), 0.5 * (by + ly)), (lx, ly), 2.0, 1.5, c_twig, c_petiole, h_base=h_lay - 0.05, h_bump=0.07)
            leaf_l = S * l_fr * float(rng.uniform(0.88, 1.12))
            leaf_w = leaf_l * float(rng.uniform(0.60, 0.68))
            ex_t = lx + math.cos(ang) * leaf_l
            ey_t = ly + math.sin(ang) * leaf_l
            if ex_t < S * 0.05 or ex_t > S * 0.95 or ey_t < S * 0.05 or ey_t > S * 0.95:
                leaf_l *= 0.78
                leaf_w *= 0.78
            lv = float(rng.uniform(0.90, 1.10)) * d_tint
            cv.draw_botanical_leaf(
                (lx, ly), ang, leaf_l, leaf_w, "alder",
                c_base * lv, c_tip * lv, c_vein * lv,
                h_layer=h_lay, rng=rng, curl=float(rng.uniform(-0.10, 0.10)),
            )
    return cv.rgb, cv.alpha, cv.height


def _build_species_atlas(
    render_quad_fn, seed: int, bark_col: np.ndarray, normal_strength: float, debug_dir: Path | None, tag: str
) -> tuple[bytes, bytes]:
    """Render 4 supersampled 1024x1024 botanical variants -> 2x2 box-downsample into a crisp 1024x1024 atlas."""
    rng = np.random.default_rng(seed)
    Q = 512
    full_rgb = np.zeros((2 * Q, 2 * Q, 3), dtype=np.float32)
    full_a = np.zeros((2 * Q, 2 * Q), dtype=np.float32)
    full_h = np.zeros((2 * Q, 2 * Q), dtype=np.float32)

    for qi in range(4):
        q_rgb, q_a, q_h = render_quad_fn(rng, qi, q_size=2 * Q)
        # 2x2 premultiplied-alpha box downsample -> silky anti-aliased silhouettes & zero halo bleed!
        a4 = q_a.reshape(Q, 2, Q, 2)
        da = a4.mean(axis=(1, 3))
        prgb = (q_rgb * q_a[..., None]).reshape(Q, 2, Q, 2, 3).mean(axis=(1, 3))
        ph = (q_h * q_a).reshape(Q, 2, Q, 2).mean(axis=(1, 3))
        inv = 1.0 / np.maximum(da, 1e-4)
        drgb = np.where(da[..., None] > 1e-4, prgb * inv[..., None], 0.0)
        dh = np.where(da > 1e-4, ph * inv, 0.0)
        # Compute tangent-space normal & clamped dilation PER-QUADRANT so quadrants never bleed across seam borders!
        dnrm = _height_to_normal(dh, da, strength=normal_strength)
        drgb, dnrm = _dilate_rgba_and_normal(drgb, da, dnrm, passes=24)
        ry, rx = (qi // 2) * Q, (qi % 2) * Q
        full_rgb[ry : ry + Q, rx : rx + Q] = drgb
        full_a[ry : ry + Q, rx : rx + Q] = da
        full_h[ry : ry + Q, rx : rx + Q] = dh
        if qi == 0:
            full_nrm = np.full((2 * Q, 2 * Q, 3), np.array([0.5, 0.5, 1.0], dtype=np.float32), dtype=np.float32)
        full_nrm[ry : ry + Q, rx : rx + Q] = dnrm

    # Stamp tiny opaque woody bark swatch at bottom-left corner (u=0..0.043, v=0.957..1.0) for 3D bough twig skeletons
    _stamp_bark_swatch(full_rgb, full_a, full_h, bark_col, rng)

    srgb_u8 = (_lin_to_srgb(full_rgb) * 255.0).round().clip(0, 255).astype(np.uint8)
    alpha_u8 = (np.clip(full_a, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    rgba_im = Image.fromarray(np.dstack([srgb_u8, alpha_u8]), mode="RGBA")
    nrm_im = Image.fromarray((np.clip(full_nrm, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        rgba_im.save(debug_dir / f"atlas_{tag}_rgba.png")
        nrm_im.save(debug_dir / f"atlas_{tag}_nrm.png")

    return _png_bytes(rgba_im), _png_bytes(nrm_im)


def make_botanical_foliage_atlases(
    debug_dir: Path | None = None, cache_dir: Path | None = None
) -> dict[str, tuple[bytes, bytes]]:
    """Generate (or load from versioned cache) all 4 pure-procedural Yosemite botanical RGBA + Normal map atlases."""
    specs = [
        ("pine",  _render_ponderosa_quadrant, 9101, np.array([0.115, 0.068, 0.036], np.float32), 6.2),
        ("cedar", _render_cedar_quadrant,     9202, np.array([0.140, 0.070, 0.032], np.float32), 5.6),
        ("oak",   _render_oak_quadrant,       9303, np.array([0.095, 0.072, 0.052], np.float32), 5.4),
        ("alder", _render_alder_quadrant,     9404, np.array([0.110, 0.102, 0.076], np.float32), 6.0),
    ]
    out: dict[str, tuple[bytes, bytes]] = {}
    for tag, fn, seed, bark_col, nstr in specs:
        if cache_dir is not None:
            p_alb = cache_dir / f"botanical_v5_{tag}_rgba.png"
            p_nrm = cache_dir / f"botanical_v5_{tag}_nrm.png"
            if p_alb.is_file() and p_nrm.is_file():
                out[tag] = (p_alb.read_bytes(), p_nrm.read_bytes())
                continue
        alb_b, nrm_b = _build_species_atlas(fn, seed, bark_col, nstr, debug_dir, tag)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"botanical_v5_{tag}_rgba.png").write_bytes(alb_b)
            (cache_dir / f"botanical_v5_{tag}_nrm.png").write_bytes(nrm_b)
        out[tag] = (alb_b, nrm_b)
    return out


def _add_woody_twig(
    pts: list, uvs: list, cols: list, tris: list,
    origin: np.ndarray, direction: np.ndarray, length: float, r0: float, r1: float,
    rng: np.random.Generator, tint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Add a 3D curved tapered woody twig mapped cleanly to the opaque bottom-left bark swatch (u=0.01..0.035, v=0.965..0.99)."""
    d = direction / max(float(np.linalg.norm(direction)), 1e-6)
    rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
    u_a = np.cross(d, rf); u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
    v_a = np.cross(d, u_a)
    bu, bv = float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04))
    base_vc = len(pts)
    for s in range(3):
        f = s / 2.0
        c_pt = origin + d * (f * length) + u_a * (bu * f * f) + v_a * (bv * f * f)
        rr = r0 * (1.0 - f) + r1 * f
        for ka, a in enumerate((0.0, 2.0944, 4.1888)):
            pts.append(c_pt + (u_a * math.cos(a) + v_a * math.sin(a)) * rr)
            uvs.append([0.008 + 0.014 * (ka / 2.0), 0.965 + 0.025 * f])
            cols.append([float(tint[0]), float(tint[1]), float(tint[2]), 1.0])
    for s in range(2):
        for k_s in range(3):
            kn = (k_s + 1) % 3
            tris.extend([
                base_vc + s * 3 + k_s, base_vc + s * 3 + kn, base_vc + (s + 1) * 3 + kn,
                base_vc + s * 3 + k_s, base_vc + (s + 1) * 3 + kn, base_vc + (s + 1) * 3 + k_s,
            ])
    tip_pt = origin + d * length + u_a * bu + v_a * bv
    return tip_pt, d, u_a, v_a


def _add_curved_sprig(
    pts: list, uvs: list, cols: list, tris: list,
    root: np.ndarray, fwd: np.ndarray, side: np.ndarray, up: np.ndarray,
    length: float, width: float, arch: float, camber: float,
    quad_idx: int, col_root: np.ndarray, col_tip: np.ndarray, flip_u: bool = False,
    weeping_uv: bool = False,
) -> None:
    """Add a 3x3 curved, arched, cambered 3D botanical sprig (8 tris — NEVER a flat card!)."""
    # Exact UV window inside the 2x2 atlas quadrant (inset slightly from 0.5 borders so bilinear never bleeds across cells!)
    # Quadrant 2 (bottom-left) skips past the 46x46 woody-twig bark swatch (u=0..0.045, v=0.955..1.0) so zero brown corner squares appear!
    qx = (quad_idx % 2) * 0.5
    qy = (quad_idx // 2) * 0.5
    u_min = (qx + 0.056) if (quad_idx == 2) else (qx + 0.015)
    u_max = qx + 0.485
    v_top, v_bot = qy + 0.015, qy + 0.485  # v_bot = stem base, v_top = spray tip (or inverted when weeping_uv=True)!

    base_vc = len(pts)
    # 3 rows along length (t=0, 0.5, 1.0) x 3 cols across width (s=-1, 0, +1) -> 9 verts, 8 tris
    for ti, t in enumerate((0.0, 0.5, 1.0)):
        # Natural botanical forward droop/arch curve (gracefully lifts slightly at mid, bows outward at tip)
        arch_z = arch * (math.sin(t * math.pi) * 0.55 - (t * t) * 0.85)
        if weeping_uv:
            # Delicate tapering hanging willow curtain (top stem attachment at v_top -> fine draped tips at v_bot!)
            w_t = width * (0.28 + 0.72 * math.sin(t * math.pi * 0.85)) * (1.0 - 0.58 * (t ** 1.5))
            v_uv = v_top * (1.0 - t) + v_bot * t
        else:
            w_t = width * (0.72 + 0.28 * math.sin(t * math.pi * 0.85))
            v_uv = v_bot * (1.0 - t) + v_top * t
        c_row = col_root * (1.0 - t) + col_tip * t
        for si, s in enumerate((-1.0, 0.0, 1.0)):
            # Cross-wise V/camber fold so sprig always has 3D thickness & never vanishes edge-on!
            cam_z = -camber * (s * s) * (0.45 + 0.55 * t)
            pos = root + fwd * (t * length) + side * (s * w_t * 0.5) + up * (arch_z + cam_z)
            u_t = (1.0 - (s * 0.5 + 0.5)) if flip_u else (s * 0.5 + 0.5)
            u_uv = u_min * (1.0 - u_t) + u_max * u_t
            pts.append(pos)
            uvs.append([u_uv, v_uv])
            # Gentle ambient occlusion near midrib/base vs brighter sunlit outer edges
            occ = 0.90 + 0.14 * abs(s)
            cols.append([float(c_row[0] * occ), float(c_row[1] * occ), float(c_row[2] * occ), 1.0])

    for ti in range(2):
        for si in range(2):
            v00 = base_vc + ti * 3 + si
            v01 = v00 + 1
            v10 = base_vc + (ti + 1) * 3 + si
            v11 = v10 + 1
            tris.extend([v00, v01, v11, v00, v11, v10])


def _finalize_volumetric_bough(
    pts_sim: list, uvs: list, cols: list, tris: list,
    sim_to_yup_fn, compute_smooth_normals_fn, blend_radial: float = 0.60, sky_bias: float = 0.34,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert to Y-up and blend local curved sprig normals with smooth outward crown-dome volumetric normals!"""
    P_sim = np.asarray(pts_sim, dtype=np.float32)
    P_y = sim_to_yup_fn(P_sim)
    I = np.asarray(tris, dtype=np.uint32)
    U = np.asarray(uvs, dtype=np.float32)
    C = np.clip(np.asarray(cols, dtype=np.float32), 0.15, 1.35)

    N_local = compute_smooth_normals_fn(P_y, I)
    # Ensure local card normals generally face outward from the cluster core (avoids inverted dark back-faces)
    center = P_y.mean(axis=0, keepdims=True)
    center[0, 1] -= 0.18  # Shift dome center slightly lower so upper crown plates tilt softly skyward!
    radial = P_y - center
    radial[:, 1] += sky_bias
    rl = np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-5)
    N_dome = radial / rl

    # Flip any local normal pointing inward relative to dome normal
    dot_nd = np.sum(N_local * N_dome, axis=-1, keepdims=True)
    N_local = np.where(dot_nd < 0.0, -N_local, N_local)

    # Volumetric crown-blended normal: cohesive sunlit crown plates from afar + crisp normal-map detail up close!
    N_blend = N_local * (1.0 - blend_radial) + N_dome * blend_radial
    nl = np.maximum(np.linalg.norm(N_blend, axis=-1, keepdims=True), 1e-6)
    return P_y, (N_blend / nl).astype(np.float32), U, I, C


def build_botanical_bough_prototypes(
    mb_pine_boughs: list,
    mb_cedar_boughs: list,
    mb_oak_boughs: list,
    mb_alder_boughs: list,
    sim_to_yup_fn,
    compute_smooth_normals_fn,
    *,
    crown_density: float = 1.0,
) -> None:
    """Populate all 15 3D botanical bough prototypes:
      - 6 Ponderosa Pine: TRUE 3D opaque Cycles-exact 4-twig forked hairline curving pine needles + cones (ZERO flat cards!)
      - 3 Incense Cedar: TRUE 3D opaque drooping feathered cedar scale-frond sprays (ZERO flat cards!)
      - 3 Black Oak + 3 Riparian Alder: pure-procedural Ada OMM botanical lobed/serrated leaf branchlets
        calibrated to deep natural Sierra woodland reflectance with real leaf-to-leaf shadow depth!
    """
    rng = np.random.default_rng(7709)
    golden_angle = 2.399963229728653

    # =========================================================================
    # A) 6 CYCLES-EXACT TRUE 3D OPAQUE PONDEROSA PINE NEEDLE BOUGH PROTOTYPES
    #    Matches forest_gallery_v16 / step_3547_media_0.jpg hairline needles &
    #    deep velvety interior forest shadows (0% AnyHit shader overhead!).
    # =========================================================================
    pine_palettes = [
        # 0, 1: Deep velvety interior / lower canopy shadow tiers
        (np.array([0.009, 0.028, 0.008], np.float32), np.array([0.026, 0.056, 0.014], np.float32), 0.04, False),
        (np.array([0.012, 0.036, 0.009], np.float32), np.array([0.036, 0.068, 0.017], np.float32), 0.06, False),
        # 2, 3: Mid-crown lush Yosemite Ponderosa pine-emerald tiers
        (np.array([0.016, 0.045, 0.011], np.float32), np.array([0.052, 0.088, 0.022], np.float32), 0.06, False),
        (np.array([0.020, 0.052, 0.013], np.float32), np.array([0.064, 0.100, 0.025], np.float32), 0.08, False),
        # 4: Sun-drenched outer/upper crown tips (warm olive-sage sunlit highlights!)
        (np.array([0.026, 0.060, 0.015], np.float32), np.array([0.088, 0.118, 0.034], np.float32), 0.07, False),
        # 5: Mature cone-bearing outer bough with occasional warm aged russet needles & 3D cones!
        (np.array([0.018, 0.048, 0.012], np.float32), np.array([0.062, 0.096, 0.024], np.float32), 0.16, True),
    ]
    col_twig = np.array([0.058, 0.032, 0.015], np.float32)
    col_sheath = np.array([0.096, 0.062, 0.030], np.float32)
    col_aged = np.array([0.125, 0.072, 0.024], np.float32)
    col_cone = np.array([0.102, 0.050, 0.020], np.float32)

    for pi, (c_lo, c_hi, aged_prob, has_cones) in enumerate(pine_palettes):
        bp, bi, bc, bu = [], [], [], []
        vc = 0

        def add_pine_subtwig(origin: np.ndarray, axis_dir: np.ndarray, length: float, n_fasc: int) -> None:
            nonlocal vc
            d = axis_dir / max(float(np.linalg.norm(axis_dir)), 1e-6)
            ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
            u_a = np.cross(d, ref); u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
            v_a = np.cross(d, u_a); v_a /= max(float(np.linalg.norm(v_a)), 1e-6)
            bend_u = float(rng.uniform(-0.040, 0.040))
            bend_v = float(rng.uniform(-0.032, 0.046))

            # Slender woody brown sub-twig core (3 segments, triangular prism = 18 tris)
            base_vc = vc
            for s in range(4):
                f = s / 3.0
                c_pt = origin + d * (f * length) + u_a * (bend_u * f * f) + v_a * (bend_v * f * f)
                r_tw = 0.0074 * (1.0 - 0.52 * f)
                for ka, a in enumerate((0.0, 2.0944, 4.1888)):
                    bp.append(c_pt + (u_a * math.cos(a) + v_a * math.sin(a)) * r_tw)
                    bc.append([col_twig[0], col_twig[1], col_twig[2], 1.0])
                    bu.append([ka / 2.0, f])
                    vc += 1
            for s in range(3):
                for k_s in range(3):
                    kn = (k_s + 1) % 3
                    a0, a1 = base_vc + s * 3 + k_s, base_vc + s * 3 + kn
                    b0, b1 = base_vc + (s + 1) * 3 + k_s, base_vc + (s + 1) * 3 + kn
                    bi.extend([a0, a1, b1, a0, b1, b0])

            # Spiraling 3-needle Pinus ponderosa fascicles (razor-thin 2.2..3.1mm arching 3D needles!)
            for fi in range(n_fasc):
                tf = 0.18 + 0.82 * (fi / float(max(1, n_fasc - 1))) ** 0.78
                az = fi * golden_angle + float(rng.uniform(-0.24, 0.24))
                b_pt = origin + d * (tf * length) + u_a * (bend_u * tf * tf) + v_a * (bend_v * tf * tf)
                cone_a = math.radians(68.0 * (1.0 - 0.62 * tf) + float(rng.uniform(-12.0, 12.0)))
                rad_c = u_a * math.cos(az) + v_a * math.sin(az)
                fdir = d * math.cos(cone_a) + rad_c * math.sin(cone_a)
                fdir /= max(float(np.linalg.norm(fdir)), 1e-6)

                for ni in range(3):
                    n_az = az + (ni - 1) * float(rng.uniform(0.14, 0.24))
                    n_ca = cone_a + float(rng.uniform(-0.12, 0.12))
                    n_len = float(rng.uniform(0.17, 0.25) * (0.82 + 0.28 * math.sin(tf * math.pi)))
                    rad_dir = u_a * math.cos(n_az) + v_a * math.sin(n_az)
                    ndir = d * math.cos(n_ca) + rad_dir * math.sin(n_ca)
                    ndir /= max(float(np.linalg.norm(ndir)), 1e-6)
                    p_vec = np.cross(ndir, d)
                    pl = float(np.linalg.norm(p_vec))
                    # Half-width 1.6..2.2mm -> true slender 3.2..4.4mm base tapering to 1.8mm mid & razor tip!
                    p_vec = (p_vec / pl if pl > 1e-4 else u_a) * float(rng.uniform(0.0016, 0.0022))

                    # Graceful 2-segment arching needle with slight natural droop at tip
                    p0 = b_pt + fdir * 0.010
                    p1 = p0 + ndir * (n_len * 0.54) + np.array([0.0, 0.0, -0.009], np.float32)
                    p2 = p0 + ndir * n_len + np.array([0.0, 0.0, -0.030], np.float32)

                    bp.extend([p0 - p_vec, p0 + p_vec, p1 + p_vec * 0.55, p1 - p_vec * 0.55, p2])
                    bu.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 0.54], [0.0, 0.54], [0.5, 1.0]])
                    bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3, vc + 3, vc + 2, vc + 4])

                    if rng.random() < aged_prob and tf < 0.55:
                        c_b = col_aged * float(rng.uniform(0.82, 1.15))
                        c_t = c_b * 1.12
                    else:
                        mix_t = float(rng.uniform(0.12, 0.96)) * (0.62 + 0.38 * tf)
                        c_b = c_lo * (1.0 - mix_t * 0.55) + c_hi * (mix_t * 0.55)
                        c_t = c_lo * (1.0 - mix_t) + c_hi * mix_t
                    c_base = c_b * 0.56 + col_sheath * 0.44
                    c_mid = c_b * 0.48 + c_t * 0.52
                    bc.extend([
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_mid[0],  c_mid[1],  c_mid[2],  1.0],
                        [c_mid[0],  c_mid[1],  c_mid[2],  1.0],
                        [c_t[0],    c_t[1],    c_t[2],    1.0],
                    ])
                    vc += 5

        # Main parent shoot + forked sub-twigs scaled by crown_density (1.0 = balanced RT, 1.25+ = dense v16 Ponderosa shoots)
        d_scale = float(max(0.5, min(2.0, crown_density)))
        n_main_fasc = max(10, int(round(18 * d_scale)))
        n_forks = 5 if d_scale >= 1.20 else 4
        n_fork_fasc = max(8, int(round(14 * d_scale)))
        add_pine_subtwig(np.array([0.0, 0.0, 0.0], np.float32), np.array([0.0, 0.0, 1.0], np.float32), 0.38, n_fasc=n_main_fasc)
        for fk in range(n_forks):
            f_az = fk * (2.0 * math.pi / float(n_forks)) + float(rng.uniform(-0.34, 0.34))
            f_z = float(rng.uniform(0.05, 0.18))
            f_sp = math.radians(float(rng.uniform(34.0, 58.0)))
            f_dir = np.array([math.sin(f_sp) * math.cos(f_az), math.sin(f_sp) * math.sin(f_az), math.cos(f_sp)], np.float32)
            add_pine_subtwig(np.array([0.0, 0.0, f_z], np.float32), f_dir, float(rng.uniform(0.25, 0.36)), n_fasc=n_fork_fasc)

        if has_cones:
            for c_i in range(2):
                c_az = c_i * 2.4 + 0.5
                c_orig = np.array([0.036 * math.cos(c_az), 0.036 * math.sin(c_az), 0.08 + 0.05 * c_i], np.float32)
                c_dir = np.array([0.55 * math.cos(c_az), 0.55 * math.sin(c_az), -0.65], np.float32)
                c_dir /= max(float(np.linalg.norm(c_dir)), 1e-6)
                cu = np.cross(c_dir, np.array([0.0, 0.0, 1.0], np.float32))
                cu /= max(float(np.linalg.norm(cu)), 1e-6)
                cv = np.cross(c_dir, cu)
                c_base_vc = vc
                for ri in range(5):
                    rf = ri / 4.0
                    rad = 0.034 * (math.sin(rf * math.pi) ** 0.72) + 0.004
                    cc = c_orig + c_dir * (rf * 0.115)
                    for k_c in range(6):
                        a_c = k_c * (2.0 * math.pi / 6.0)
                        bp.append(cc + (cu * math.cos(a_c) + cv * math.sin(a_c)) * rad)
                        bu.append([k_c / 6.0, rf])
                        shade_c = 0.62 + 0.48 * math.sin(rf * math.pi)
                        bc.append([col_cone[0] * shade_c, col_cone[1] * shade_c, col_cone[2] * shade_c, 1.0])
                        vc += 1
                for ri in range(4):
                    for k_c in range(6):
                        kn = (k_c + 1) % 6
                        a0, a1 = c_base_vc + ri * 6 + k_c, c_base_vc + ri * 6 + kn
                        b0, b1 = c_base_vc + (ri + 1) * 6 + k_c, c_base_vc + (ri + 1) * 6 + kn
                        bi.extend([a0, a1, b1, a0, b1, b0])

        P_b = sim_to_yup_fn(np.array(bp, np.float32))
        I_b = np.array(bi, np.uint32)
        N_b = compute_smooth_normals_fn(P_b, I_b)
        U_b = np.array(bu, np.float32)
        mb_pine_boughs[pi].add_chunk(P_b, N_b, U_b, I_b, np.array(bc, np.float32))

    # =========================================================================
    # B) 3 INCENSE CEDAR LACY V-SCALE FAN BOUGHS (Ada OMM, deep velvety Sierra palette!)
    #    Uses our razor-crisp pure-procedural Calocedrus decurrens V-scale atlas
    #    calibrated to deep natural conifer shadow tones + real leaf-to-leaf depth!
    # =========================================================================
    cedar_tints = [
        # 0: Deep shaded interior weeping cedar emerald
        (np.array([0.22, 0.28, 0.22], np.float32), np.array([0.34, 0.42, 0.32], np.float32)),
        # 1: Mid-crown lush Calocedrus decurrens rich conifer green
        (np.array([0.30, 0.38, 0.28], np.float32), np.array([0.46, 0.56, 0.40], np.float32)),
        # 2: Sunlit outer tips (warm olive-gold conifer highlight!)
        (np.array([0.38, 0.46, 0.32], np.float32), np.array([0.58, 0.66, 0.46], np.float32)),
    ]
    for ci, (c_in, c_out) in enumerate(cedar_tints):
        pts, uvs, cols, tris = [], [], [], []
        for fk in range(5):
            az = fk * (2.0 * math.pi / 5.0) + float(rng.uniform(-0.28, 0.28))
            tdir = np.array([math.cos(az) * 0.88, math.sin(az) * 0.88, float(rng.uniform(0.02, 0.34))], np.float32)
            tlen = float(rng.uniform(0.38, 0.50))
            _, d, u_a, v_a = _add_woody_twig(pts, uvs, cols, tris, np.zeros(3, np.float32), tdir, tlen, 0.0075, 0.0024, rng, np.array([0.52, 0.44, 0.38], np.float32))
            # 6 finer lacy Calocedrus scale-leaf sprays per fork (fixes blocky wide wedge look!)
            for si in range(6):
                tf = 0.14 + 0.82 * (si / 5.0)
                s_root = d * (tlen * tf)
                yaw_off = ((si % 2) * 2 - 1) * float(rng.uniform(0.32, 0.68)) + float(rng.uniform(-0.14, 0.14))
                roll = float(rng.uniform(-0.55, 0.55)) + (0.36 if si % 2 == 1 else -0.32)
                fwd = d * math.cos(yaw_off) + u_a * math.sin(yaw_off) + np.array([0.0, 0.0, -0.24], np.float32)
                fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
                lat0 = np.cross(fwd, np.array([0.0, 0.0, 1.0], np.float32))
                lat0 = u_a if float(np.linalg.norm(lat0)) < 1e-4 else lat0 / float(np.linalg.norm(lat0))
                up0 = np.cross(lat0, fwd)
                side = lat0 * math.cos(roll) + up0 * math.sin(roll)
                up = np.cross(side, fwd)
                s_len = float(rng.uniform(0.25, 0.35))
                s_wid = s_len * float(rng.uniform(0.48, 0.62))
                _add_curved_sprig(
                    pts, uvs, cols, tris, s_root - fwd * 0.04, fwd, side, up,
                    length=s_len, width=s_wid, arch=float(rng.uniform(0.18, 0.30)), camber=float(rng.uniform(0.05, 0.09)),
                    quad_idx=int(rng.integers(0, 4)), col_root=c_in, col_tip=c_out, flip_u=bool(rng.integers(0, 2)),
                )
        for ui in range(3):
            az = ui * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.4, 0.4))
            fwd = np.array([math.cos(az) * 0.64, math.sin(az) * 0.64, 0.76], np.float32)
            side = np.array([-math.sin(az), math.cos(az), 0.16], np.float32); side /= max(float(np.linalg.norm(side)), 1e-6)
            up = np.cross(side, fwd)
            _add_curved_sprig(
                pts, uvs, cols, tris, np.array([0.0, 0.0, 0.05], np.float32), fwd, side, up,
                length=0.26, width=0.16, arch=0.14, camber=0.05,
                quad_idx=int(rng.integers(0, 4)), col_root=c_in * 1.04, col_tip=c_out * 1.08, flip_u=bool(ui % 2),
            )
        P, N, U, I, C = _finalize_volumetric_bough(pts, uvs, cols, tris, sim_to_yup_fn, compute_smooth_normals_fn, blend_radial=0.18, sky_bias=0.14)
        mb_cedar_boughs[ci].add_chunk(P, N, U, I, C)

    # =========================================================================
    # C) 3 CALIFORNIA BLACK OAK BROADLEAF BOUGHS (Ada OMM, deep Sierra palette!)
    #    Calibrated linear tint 0.36..0.60 + blend_radial=0.16 -> real leaf-to-leaf
    #    shadow depth matching forest_gallery_v16 instead of flat bright lime balls!
    # =========================================================================
    oak_tints = [
        (np.array([0.34, 0.40, 0.32], np.float32), np.array([0.52, 0.58, 0.44], np.float32)),
        (np.array([0.40, 0.44, 0.34], np.float32), np.array([0.60, 0.62, 0.46], np.float32)),
        (np.array([0.28, 0.34, 0.28], np.float32), np.array([0.44, 0.50, 0.38], np.float32)),
    ]
    for oi, (c_in, c_out) in enumerate(oak_tints):
        pts, uvs, cols, tris = [], [], [], []
        for fk in range(4):
            az = fk * (math.pi * 0.5) + float(rng.uniform(-0.40, 0.40))
            el = float(rng.uniform(0.28, 0.82))
            tdir = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)], np.float32)
            tlen = float(rng.uniform(0.28, 0.40))
            _, d, u_a, v_a = _add_woody_twig(pts, uvs, cols, tris, np.zeros(3, np.float32), tdir, tlen, 0.008, 0.0035, rng, np.array([0.58, 0.55, 0.50], np.float32))
            for si in range(4):
                tf = 0.20 + 0.76 * (si / 3.0)
                s_root = d * (tlen * tf)
                a_j = (si - 1.5) * float(rng.uniform(0.42, 0.74))
                roll = float(rng.uniform(-0.92, 0.92))
                fwd = d * math.cos(a_j) + u_a * math.sin(a_j) + np.array([0.0, 0.0, float(rng.uniform(-0.18, 0.28))], np.float32)
                fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
                lat0 = np.cross(fwd, np.array([0.0, 0.0, 1.0], np.float32))
                lat0 = u_a if float(np.linalg.norm(lat0)) < 1e-4 else lat0 / float(np.linalg.norm(lat0))
                up0 = np.cross(lat0, fwd)
                side = lat0 * math.cos(roll) + up0 * math.sin(roll)
                up = np.cross(side, fwd)
                s_len = float(rng.uniform(0.38, 0.54))
                s_wid = s_len * float(rng.uniform(0.86, 1.08))
                _add_curved_sprig(
                    pts, uvs, cols, tris, s_root - fwd * 0.04, fwd, side, up,
                    length=s_len, width=s_wid, arch=float(rng.uniform(0.08, 0.16)), camber=float(rng.uniform(0.08, 0.14)),
                    quad_idx=int(rng.integers(0, 4)), col_root=c_in, col_tip=c_out, flip_u=bool(rng.integers(0, 2)),
                )
        for ui in range(2):
            az = ui * math.pi + float(rng.uniform(-0.6, 0.6))
            fwd = np.array([math.cos(az) * 0.72, math.sin(az) * 0.72, 0.68], np.float32)
            side = np.array([-math.sin(az), math.cos(az), 0.14], np.float32); side /= max(float(np.linalg.norm(side)), 1e-6)
            up = np.cross(side, fwd)
            _add_curved_sprig(
                pts, uvs, cols, tris, np.array([0.0, 0.0, 0.12], np.float32), fwd, side, up,
                length=0.44, width=0.40, arch=0.10, camber=0.08,
                quad_idx=int(rng.integers(0, 4)), col_root=c_in * 1.06, col_tip=c_out * 1.08, flip_u=bool(ui),
            )
        P, N, U, I, C = _finalize_volumetric_bough(pts, uvs, cols, tris, sim_to_yup_fn, compute_smooth_normals_fn, blend_radial=0.16, sky_bias=0.12)
        mb_oak_boughs[oi].add_chunk(P, N, U, I, C)

    # =========================================================================
    # D) 3 RIPARIAN WHITE ALDER BOUGHS (Ada OMM, deep natural woodland green!)
    # =========================================================================
    alder_tints = [
        (np.array([0.34, 0.42, 0.34], np.float32), np.array([0.52, 0.60, 0.46], np.float32)),
        (np.array([0.38, 0.46, 0.36], np.float32), np.array([0.58, 0.64, 0.48], np.float32)),
        (np.array([0.28, 0.36, 0.30], np.float32), np.array([0.44, 0.52, 0.40], np.float32)),
    ]
    for ai, (c_in, c_out) in enumerate(alder_tints):
        pts, uvs, cols, tris = [], [], [], []
        for fk in range(4):
            az = fk * (math.pi * 0.5) + float(rng.uniform(-0.38, 0.38))
            el = float(rng.uniform(-0.08, 0.48))
            tdir = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)], np.float32)
            tlen = float(rng.uniform(0.28, 0.38))
            _, d, u_a, v_a = _add_woody_twig(pts, uvs, cols, tris, np.zeros(3, np.float32), tdir, tlen, 0.0065, 0.0028, rng, np.array([0.56, 0.56, 0.50], np.float32))
            for si in range(4):
                tf = 0.20 + 0.76 * (si / 3.0)
                s_root = d * (tlen * tf)
                a_j = (si - 1.5) * float(rng.uniform(0.40, 0.72))
                roll = float(rng.uniform(-0.85, 0.85))
                fwd = d * math.cos(a_j) + u_a * math.sin(a_j) + np.array([0.0, 0.0, float(rng.uniform(-0.24, 0.18))], np.float32)
                fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
                lat0 = np.cross(fwd, np.array([0.0, 0.0, 1.0], np.float32))
                lat0 = u_a if float(np.linalg.norm(lat0)) < 1e-4 else lat0 / float(np.linalg.norm(lat0))
                up0 = np.cross(lat0, fwd)
                side = lat0 * math.cos(roll) + up0 * math.sin(roll)
                up = np.cross(side, fwd)
                s_len = float(rng.uniform(0.38, 0.52))
                s_wid = s_len * float(rng.uniform(0.78, 0.98))
                _add_curved_sprig(
                    pts, uvs, cols, tris, s_root - fwd * 0.04, fwd, side, up,
                    length=s_len, width=s_wid, arch=float(rng.uniform(0.10, 0.20)), camber=float(rng.uniform(0.07, 0.13)),
                    quad_idx=int(rng.integers(0, 4)), col_root=c_in, col_tip=c_out, flip_u=bool(rng.integers(0, 2)),
                )
        P, N, U, I, C = _finalize_volumetric_bough(pts, uvs, cols, tris, sim_to_yup_fn, compute_smooth_normals_fn, blend_radial=0.16, sky_bias=0.12)
        mb_alder_boughs[ai].add_chunk(P, N, U, I, C)


def build_understory_flora_prototypes(
    seed: int = 710,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build pure-3D opaque understory botanical meshes in Y-up meters (ZERO flat cards!).

    Returns dict mapping `'bracken_fern'`, `'bunchgrass'`, `'shelf_fungi'` to
    `(pos, nrm, uv, col, idx)` tuples ready for hardware instancing or GLB export.
    """
    rng = np.random.default_rng(seed)

    def _smooth_n(P: np.ndarray, I: np.ndarray) -> np.ndarray:
        N = np.zeros_like(P, dtype=np.float32)
        t = I.reshape(-1, 3)
        e1 = P[t[:, 1]] - P[t[:, 0]]
        e2 = P[t[:, 2]] - P[t[:, 0]]
        fn = np.cross(e1, e2)
        np.add.at(N, t[:, 0], fn)
        np.add.at(N, t[:, 1], fn)
        np.add.at(N, t[:, 2], fn)
        ln = np.linalg.norm(N, axis=-1, keepdims=True)
        return np.where(ln > 1e-6, N / np.maximum(ln, 1e-6), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    # 1. Sierra Bracken / Sword Fern: slender curved rachis stems + 15 arched, gently V-folded graceful pinna pairs!
    #    Neutral AO/tint vertex colors pair with true-pigment `fern_frond_cuticle` PBR map (zero double-darkening!).
    fp, fc, fu, fi = [], [], [], []
    vc = 0
    for fi_k in range(11):
        az = fi_k * (2.0 * math.pi / 11.0) + float(rng.uniform(-0.24, 0.24))
        ca, sa = math.cos(az), math.sin(az)
        sx, sz = -sa, ca
        flen = float(rng.uniform(0.46, 0.74))
        arch_h = flen * float(rng.uniform(0.42, 0.58))
        # Central slender rachis stem
        n_st = 9
        st_vc = vc
        for si in range(n_st):
            t = si / float(n_st - 1)
            r_c = flen * t
            y_c = arch_h * math.sin(t * math.pi * 0.80) - 0.03 * t * t
            rw = 0.0055 * (1.0 - 0.65 * t)
            c_st = np.array([0.85, 0.78, 0.62, 1.0], np.float32) * (0.85 + 0.15 * t)
            c_st[3] = 1.0
            fp.append([ca * r_c - sx * rw, max(0.0, y_c), sa * r_c - sz * rw]); fc.append(c_st); fu.append([0.45, t])
            fp.append([ca * r_c + sx * rw, max(0.0, y_c), sa * r_c + sz * rw]); fc.append(c_st); fu.append([0.55, t])
            vc += 2
        for si in range(n_st - 1):
            a, b = st_vc + si * 2, st_vc + si * 2 + 1
            fi.extend([a, b, a + 3, a, a + 3, a + 2])
        # 15 graceful arching, subdivided pinna pairs
        n_pin = 15
        for pi in range(n_pin):
            tf = 0.16 + 0.82 * (pi / float(n_pin - 1))
            r_c = flen * tf
            y_c = arch_h * math.sin(tf * math.pi * 0.80) - 0.03 * tf * tf
            pin_l = flen * 0.24 * (math.sin(tf * math.pi) ** 0.72)
            pin_w = max(0.009, pin_l * 0.22)
            for sgn in (-1.0, 1.0):
                dx = ca * 0.30 + sx * sgn * 0.94
                dz = sa * 0.30 + sz * sgn * 0.94
                p0 = np.array([ca * r_c, max(0.0, y_c), sa * r_c], np.float32)
                p1 = p0 + np.array([dx * pin_l * 0.42, 0.018 * (1.0 - 0.4 * tf), dz * pin_l * 0.42], np.float32)
                p2 = p0 + np.array([dx * pin_l * 0.78, 0.010 - 0.022 * tf, dz * pin_l * 0.78], np.float32)
                pt = p0 + np.array([dx * pin_l, -0.018 - 0.028 * tf, dz * pin_l], np.float32)
                side = np.array([ca * pin_w, 0.006, sa * pin_w], np.float32)
                ao_b = 0.78 + 0.14 * tf
                c0 = np.array([ao_b, ao_b, ao_b, 1.0], np.float32)
                cm = np.array([min(1.02, ao_b + 0.09), min(1.04, ao_b + 0.10), min(1.02, ao_b + 0.08), 1.0], np.float32)
                c1 = np.array([1.02, 1.05, 0.98, 1.0], np.float32)
                fp.extend([p0, p1 - side, p1 + side, p2 - side * 0.65, p2 + side * 0.65, pt])
                fu.extend([[0.5, 0.0], [0.05, 0.42], [0.95, 0.42], [0.15, 0.78], [0.85, 0.78], [0.5, 1.0]])
                fc.extend([c0, cm, cm, cm, cm, c1])
                fi.extend([
                    vc, vc + 1, vc + 2,
                    vc + 1, vc + 3, vc + 2, vc + 2, vc + 3, vc + 4,
                    vc + 3, vc + 5, vc + 4,
                ])
                vc += 6
    P_f = np.asarray(fp, np.float32)
    I_f = np.asarray(fi, np.uint32)
    out["bracken_fern"] = (P_f, _smooth_n(P_f, I_f), np.asarray(fu, np.float32), np.asarray(fc, np.float32), I_f)

    # 2. Drooping Sierra Meadow Bunchgrass (44 curved hairline tapering blades paired with `grass_blade_cuticle`)
    gp, gc, gu, gi = [], [], [], []
    vc = 0
    for bi in range(44):
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        r0 = float(rng.uniform(0.0, 0.07))
        ca, sa = math.cos(az), math.sin(az)
        bx0, bz0 = ca * r0, sa * r0
        blen = float(rng.uniform(0.24, 0.48))
        droop = float(rng.uniform(0.55, 1.15))
        bw0 = float(rng.uniform(0.0055, 0.0095))
        is_dry = float(rng.uniform(0.0, 1.0)) > 0.65
        c_rt = np.array([1.10, 0.88, 0.48, 1.0], np.float32) if is_dry else np.array([0.75, 0.78, 0.75, 1.0], np.float32)
        c_tp = np.array([1.25, 0.98, 0.54, 1.0], np.float32) if is_dry else np.array([1.02, 1.04, 0.96, 1.0], np.float32)
        sx, sz = -sa, ca
        seg = 4
        for si in range(seg):
            t = si / float(seg)
            rr = blen * (0.35 * t + 0.65 * (t ** 1.7) * droop)
            yy = blen * (0.95 * t - 0.58 * (t ** 2.1) * droop)
            w = bw0 * (1.0 - 0.85 * t)
            c_cur = c_rt * (1.0 - t) + c_tp * t
            gp.append([bx0 + ca * rr - sx * w, max(0.0, yy), bz0 + sa * rr - sz * w])
            gp.append([bx0 + ca * rr + sx * w, max(0.0, yy), bz0 + sa * rr + sz * w])
            gu.extend([[0.0, t], [1.0, t]])
            gc.extend([c_cur, c_cur])
        # Sharp blade apex tip
        rr_e = blen * (0.35 + 0.65 * droop)
        yy_e = max(0.01, blen * (0.95 - 0.58 * droop))
        gp.append([bx0 + ca * rr_e, yy_e, bz0 + sa * rr_e])
        gu.append([0.5, 1.0])
        gc.append(c_tp)
        for si in range(seg - 1):
            a, b = vc + si * 2, vc + si * 2 + 1
            c, d = a + 2, b + 2
            gi.extend([a, b, d, a, d, c])
        tip_i = vc + seg * 2
        gi.extend([tip_i - 2, tip_i - 1, tip_i])
        vc += seg * 2 + 1
    P_g = np.asarray(gp, np.float32)
    I_g = np.asarray(gi, np.uint32)
    out["bunchgrass"] = (P_g, _smooth_n(P_g, I_g), np.asarray(gu, np.float32), np.asarray(gc, np.float32), I_g)

    # 3. Saprotrophic Bracket / Woody Polypore Cluster (paired with `polypore_conk_pbr` top/bottom halves!)
    mp, mc, mu, mi = [], [], [], []
    vc = 0
    for mk in range(7):
        y_off = mk * 0.026 + float(rng.uniform(-0.014, 0.014))
        z_lat = float(rng.uniform(-0.065, 0.065))
        az0 = float(rng.uniform(-0.55, 0.55))
        rad = float(rng.uniform(0.042, 0.105)) * (1.05 - 0.06 * mk)
        thick = rad * 0.22
        n_arc = 14
        # Neutral AO vertex colors paired with concentric zoned Artist's Conk `polypore_conk_pbr`
        c_core = np.array([0.82, 0.82, 0.82, 1.0], np.float32)
        c_mid = np.array([0.94, 0.94, 0.94, 1.0], np.float32)
        c_rim = np.array([1.02, 1.02, 1.02, 1.0], np.float32)
        c_pore = np.array([0.90, 0.90, 0.88, 1.0], np.float32)

        # Build 3 concentric radial rings (top v in [0.02..0.48], bottom hymenium v in [0.52..0.98])
        c_top = vc; mp.append([0.0, y_off + thick * 0.65, z_lat]); mc.append(c_core); mu.append([0.5, 0.02]); vc += 1
        c_bot = vc; mp.append([0.0, y_off - thick * 0.35, z_lat]); mc.append(c_pore); mu.append([0.5, 0.52]); vc += 1
        ring_starts = []
        ring_specs = [
            (0.42, thick * 0.52, -thick * 0.25, c_core, 0.04),
            (0.76, thick * 0.30, -thick * 0.12, c_mid, 0.10),
            (1.00, thick * 0.06, -thick * 0.04, c_rim, 0.18),
        ]
        for r_f, yt_o, yb_o, r_col, ruf in ring_specs:
            r_start = vc
            ring_starts.append(r_start)
            for ai in range(n_arc + 1):
                af = ai / float(n_arc)
                ang = az0 + (af - 0.5) * 2.75
                fan = math.sin(af * math.pi) ** 0.42
                wob = 1.0 + 0.10 * math.sin(af * math.pi * 6.0 + mk * 1.7)
                rr = rad * r_f * fan * wob
                ruffle_y = ruf * thick * math.sin(af * math.pi * 7.0 + mk * 2.3)
                xx = math.cos(ang) * rr
                zz = z_lat + math.sin(ang) * rr
                mp.append([xx, y_off + yt_o * fan + ruffle_y, zz]); mc.append(r_col); mu.append([af, 0.02 + 0.46 * r_f]); vc += 1
                mp.append([xx, y_off + yb_o * fan + ruffle_y * 0.5, zz]); mc.append(c_pore); mu.append([af, 0.52 + 0.46 * r_f]); vc += 1
        # Stitch inner disk + concentric rings + rounded rim lip
        r0_s = ring_starts[0]
        for ai in range(n_arc):
            mi.extend([c_top, r0_s + ai * 2, r0_s + (ai + 1) * 2])
            mi.extend([c_bot, r0_s + (ai + 1) * 2 + 1, r0_s + ai * 2 + 1])
        for rk in range(len(ring_starts) - 1):
            sa, sb = ring_starts[rk], ring_starts[rk + 1]
            for ai in range(n_arc):
                t00, t01 = sa + ai * 2, sa + (ai + 1) * 2
                t10, t11 = sb + ai * 2, sb + (ai + 1) * 2
                mi.extend([t00, t10, t01, t01, t10, t11])
                b00, b01 = t00 + 1, t01 + 1
                b10, b11 = t10 + 1, t11 + 1
                mi.extend([b00, b01, b10, b01, b11, b10])
        rl = ring_starts[-1]
        for ai in range(n_arc):
            t0, b0 = rl + ai * 2, rl + ai * 2 + 1
            t1, b1 = rl + (ai + 1) * 2, rl + (ai + 1) * 2 + 1
            mi.extend([t0, b0, t1, t1, b0, b1])
    P_m = np.asarray(mp, np.float32)
    I_m = np.asarray(mi, np.uint32)
    out["shelf_fungi"] = (P_m, _smooth_n(P_m, I_m), np.asarray(mu, np.float32), np.asarray(mc, np.float32), I_m)
    return out


def build_understory_flora_variants(
    seed: int = 710,
    n_variants: int = 4,
) -> dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Build `n_variants` distinct real-UV 3D understory meshes per species (`bracken_fern`, `bunchgrass`, `shelf_fungi`)."""
    out: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
        "bracken_fern": [],
        "bunchgrass": [],
        "shelf_fungi": [],
    }
    for vi in range(max(1, int(n_variants))):
        vp = build_understory_flora_prototypes(seed=seed + vi * 37)
        for sp in ("bracken_fern", "bunchgrass", "shelf_fungi"):
            out[sp].append(vp[sp])
    return out


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    dbg = Path(__file__).resolve().parents[2] / "out" / "foliage_preview"
    atlases = make_botanical_foliage_atlases(debug_dir=dbg)
    for k, (ab, nb) in atlases.items():
        print(f"  {k:6s}: rgba={len(ab)/1024:.0f} KB, nrm={len(nb)/1024:.0f} KB")
    print(f"Generated all 4 1024x1024 botanical atlases in {time.perf_counter()-t0:.2f}s")
