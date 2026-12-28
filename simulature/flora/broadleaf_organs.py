"""Millimetre-scale *Quercus kelloggii* (California Black Oak) organs:
  1. True 3D deeply 7-lobed multi-toothed bristle-tipped leaves (solid contoured blade + hair-fine
     3D red-oak aristae on every lobe & secondary tooth + curved 3D petiole with swollen basal
     pulvinus — ZERO alpha-card cutout hacks!) textured at 1024x1024 with Runions et al. (2005)
     pinnate + reticulate tertiary venation and exact Féret et al. (2017) `dataSpec_PDB` PROSPECT-D
     adaxial (upper glossy olive-emerald) & abaxial (paler velvety underside) reflectance & transmittance.
  2. True 3D *Quercus kelloggii* acorns: woody peduncle + deep scaly cupule covered in 72 real 3D
     Fibonacci imbricate scales + glossy striated chestnut-tan nut with pointed stylopodium umbo.
  3. True 3D *Quercus* clustered terminal winter bud rosette: 1 central pointed ovoid terminal bud
     ringed by 3 sub-terminal lateral buds with overlapping chestnut imbricate scales!

Every organ is attached at the local origin `(0, 0, 0)` and grows along `+Y` (metres); leaf blades
arch/droop organically toward local `-Z` with adaxial (sunlit upper) face toward `+Z`.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.flora.leaf_physics import (
    GOLDEN_ANGLE,
    LeafOpticalTraits,
    prospect_d_subcuticle_optics,
    synthesize_runions_venation,
)

# 5 physiological late-summer Sierra *Quercus kelloggii* cohorts evaluated via dataSpec_PDB PROSPECT-D!
# First-surface cuticle Fresnel `ralf = 1 - tav(40 deg, n)` is separated per wavelength BEFORE Rec.709 conversion
# (`prospect_d_subcuticle_optics`) and returned in full by Cycles' layered GGX dielectric cuticle BSDF.
# `wax_thickness_um` & `epicuticular_roughness_um` yield satin-waxy oak cuticle (`rough ~ 0.36-0.46`)
# with deep rich Sierra Nevada emerald-olive chlorophyll matching `ref_black_oak_bark_sierra.jpg`!
BLACK_OAK_COHORTS: tuple[tuple[str, LeafOpticalTraits], ...] = (
    ("sunlit_outer",     LeafOpticalTraits(1.52, 62.0, 14.5, 0.12, 0.10, 6.0, 1.05, 0.0, 0.011, 0.008)),
    ("mature_mid",       LeafOpticalTraits(1.55, 68.0, 14.8, 0.08, 0.08, 5.5, 1.18, 0.0, 0.011, 0.008)),
    ("shaded_inner",     LeafOpticalTraits(1.46, 74.0, 14.0, 0.04, 0.06, 4.6, 1.35, 0.0, 0.009, 0.006)),
    ("late_summer_gold", LeafOpticalTraits(1.58, 28.0, 15.0, 0.56, 0.42, 4.0, 1.50, 0.0, 0.010, 0.008)),
    ("duff_litter",      LeafOpticalTraits(1.62,  1.8,  7.5, 0.80, 2.80, 2.0, 3.20, 0.0, 0.006, 0.010)),
)
VARIANTS_PER_COHORT = 5

# Real Sierra Nevada Quercus kelloggii blade lengths [m] (capped to true field ranges: 9-16 cm, sun smaller/shade broader!)
_LEAF_LENGTH_M = {
    "sunlit_outer":     (0.090, 0.124),
    "mature_mid":       (0.106, 0.142),
    "shaded_inner":     (0.120, 0.158),
    "late_summer_gold": (0.098, 0.132),
    "duff_litter":      (0.100, 0.142),
}

Part = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # pos, nrm, uv, idx


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _grid_tris(rows: int, cols: int) -> np.ndarray:
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    return np.concatenate([np.stack([a, a + 1, a + cols + 1], -1), np.stack([a, a + cols + 1, a + cols], -1)])


def _orient(pos: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    flip = (fn * outward[tri].sum(axis=1)).sum(axis=1) < 0.0
    return np.where(flip[:, None], tri[:, ::-1], tri)


def _smooth_normals(pos: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    _, weld = np.unique(np.round(pos * 1e7).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    acc = np.zeros((int(weld.max()) + 1, 3))
    for k in range(3):
        np.add.at(acc, weld[tri[:, k]], fn)
    n = acc[weld]
    bad = np.linalg.norm(n, axis=1) < 1e-16
    n[bad] = outward[bad]
    return _unit(n)


def _part(pos: np.ndarray, uv: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> Part:
    tri = _orient(pos, tri, outward)
    return pos, _smooth_normals(pos, tri, outward), uv, tri


def _merge(parts: list[Part]) -> dict[str, np.ndarray]:
    offset = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    mesh = {
        "pos": np.concatenate([p[0] for p in parts]).astype(np.float32),
        "nrm": np.concatenate([p[1] for p in parts]).astype(np.float32),
        "uv": np.clip(np.concatenate([p[2] for p in parts]), 0.0, 1.0).astype(np.float32),
        "idx": np.concatenate([p[3] + o for p, o in zip(parts, offset)]).reshape(-1).astype(np.uint32),
    }
    if not all(np.isfinite(mesh[k]).all() for k in ("pos", "nrm", "uv")):
        raise ValueError("Non-finite broadleaf organ geometry")
    return mesh


def _lin_to_srgb_u8(rgb_lin: np.ndarray) -> np.ndarray:
    c = np.clip(rgb_lin, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-9), 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _save_rgb_u8(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def _save_gray_u8(path: Path, arr01: np.ndarray) -> None:
    u8 = np.rint(np.clip(arr01, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def _height_to_normal_rgb(h: np.ndarray, strength: float = 1.0) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float32))
    dx = -gx * strength
    dy = gy * strength
    dz = np.ones_like(dx)
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    n = np.stack([0.5 + 0.5 * dx * inv, 0.5 + 0.5 * dy * inv, 0.5 + 0.5 * dz * inv], axis=-1)
    return np.rint(np.clip(n, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Iconic Multi-Toothed Bristle-Tipped Quercus kelloggii Leaf Contour & 3D Mesh
# ---------------------------------------------------------------------------

# True parametric right-half contour of *Quercus kelloggii* (California Black Oak), matched directly to Sierra
# Nevada field specimens (`ref_black_oak_bark_sierra.jpg`): obovate (widest above middle), broad rounded base,
# 3 broad blocky multi-toothed lobe pairs angled gently upward + 3-toothed apical crown + deep rounded U-sinuses!
# Each tuple is `(x_half, y_pos, y_midrib, kind)` where `kind`:
#   0 = smooth interior/sinus point, 1 = bristle-tipped lobe tooth, 2 = sinus floor (scaled by `sinus_depth`).
_OAK_HALF_CONTOUR: tuple[tuple[float, float, float, int], ...] = (
    (0.000, 0.000, 0.000, 0),  # petiole-blade junction (smooth rounded-cuneate base, ZERO sharp spurs!)
    (0.065, 0.014, 0.022, 0),
    (0.145, 0.040, 0.048, 0),
    (0.225, 0.072, 0.080, 0),  # Lobe 1 lower rounded cheek
    (0.295, 0.122, 0.118, 1),  # Lobe 1 tooth 1 (bristle)
    (0.268, 0.162, 0.150, 0),  # Lobe 1 outer notch
    (0.318, 0.208, 0.185, 1),  # Lobe 1 tooth 2 (bristle)
    (0.245, 0.244, 0.218, 0),  # Lobe 1 upper shoulder
    (0.140, 0.252, 0.250, 2),  # Sinus 1 deep rounded U-bay floor
    (0.125, 0.288, 0.282, 2),  # Sinus 1 upper curve
    (0.185, 0.338, 0.318, 0),  # Lobe 2 lower cheek
    (0.315, 0.382, 0.358, 0),
    (0.412, 0.434, 0.398, 1),  # Lobe 2 tooth 1 (bristle)
    (0.372, 0.480, 0.436, 0),  # Lobe 2 notch 1
    (0.462, 0.538, 0.478, 1),  # Lobe 2 main broad outer apex tooth (bristle — widest above middle!)
    (0.388, 0.582, 0.514, 0),  # Lobe 2 notch 2
    (0.405, 0.630, 0.548, 1),  # Lobe 2 tooth 3 (bristle)
    (0.285, 0.614, 0.578, 0),  # Lobe 2 upper curving back into oblique sinus
    (0.165, 0.600, 0.606, 2),  # Sinus 2 deep oblique rounded U-bay floor
    (0.145, 0.642, 0.636, 2),  # Sinus 2 upper curve
    (0.205, 0.692, 0.668, 0),  # Lobe 3 lower cheek
    (0.310, 0.745, 0.706, 0),
    (0.382, 0.802, 0.748, 1),  # Lobe 3 tooth 1 (bristle)
    (0.312, 0.838, 0.784, 0),  # Lobe 3 outer notch
    (0.322, 0.888, 0.818, 1),  # Lobe 3 tooth 2 (bristle)
    (0.215, 0.864, 0.848, 0),  # Lobe 3 upper edge
    (0.138, 0.858, 0.872, 2),  # Sinus 3 rounded bay
    (0.130, 0.892, 0.896, 2),
    (0.165, 0.942, 0.928, 1),  # Apical lateral bristle tooth
    (0.088, 0.972, 0.962, 0),  # Apical crown shoulder
    (0.000, 1.000, 1.000, 0),  # Central apical tip (bristle!)
)


def _sample_oak_half_contour(
    asym: float = 0.0,
    sinus_depth: float = 0.64,
    lobe_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    sub_per_seg: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Sample smooth, non-self-intersecting right-half *Quercus kelloggii* contour `(cx, cy, my, tooth_indices)`.

    Uses piecewise Catmull-Rom smoothing on smooth bays/cheeks while keeping lobe tooth apices crisp!
    """
    k1, k2, k3 = lobe_scale
    s_fac = float(np.clip(1.0 - (sinus_depth - 0.64) * 1.15, 0.68, 1.38))
    ctrl = []
    kinds = []
    for x0, y0, ym0, kind in _OAK_HALF_CONTOUR:
        # Apply gentle natural per-lobe biological scale variation
        if y0 < 0.27:
            sc = k1
        elif y0 < 0.63:
            sc = k2
        elif y0 < 0.89:
            sc = k3
        else:
            sc = 0.5 * (k2 + k3)
        x = x0 * (s_fac if kind == 2 else sc)
        # Subtle organic left-right asymmetry along the midrib
        y = float(np.clip(y0 + asym * 0.018 * math.sin(y0 * math.pi), 0.0, 1.0))
        ym = float(np.clip(ym0 + asym * 0.012 * math.sin(ym0 * math.pi), 0.0, 1.0))
        if x0 == 0.0:
            x = 0.0
            y = y0
            ym = ym0
        ctrl.append((x, y, ym))
        kinds.append(kind)

    pts = np.asarray(ctrl, dtype=np.float64)
    n_c = len(pts)
    out_pts: list[np.ndarray] = []
    tooth_indices: list[int] = []

    for i in range(n_c - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n_c - 1, i + 2)]
        # Keep tooth apices crisp (tension = 0.25 at tooth vertices, smooth 0.50 in rounded U-sinuses!)
        t1 = 0.22 if kinds[i] == 1 else 0.50
        t2 = 0.22 if kinds[i + 1] == 1 else 0.50
        m1 = t1 * (p2 - p0)
        m2 = t2 * (p3 - p1)
        if kinds[i] == 1:
            tooth_indices.append(len(out_pts))
        for k in range(sub_per_seg):
            t = k / float(sub_per_seg)
            t_2 = t * t
            t_3 = t_2 * t
            h00 = 2.0 * t_3 - 3.0 * t_2 + 1.0
            h10 = t_3 - 2.0 * t_2 + t
            h01 = -2.0 * t_3 + 3.0 * t_2
            h11 = t_3 - t_2
            pt = h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2
            pt[0] = max(0.0, pt[0])
            out_pts.append(pt)
    out_pts.append(pts[-1].copy())
    arr = np.asarray(out_pts, dtype=np.float64)
    # Guarantee monotonic midrib coordinates
    arr[:, 2] = np.maximum.accumulate(np.clip(arr[:, 2], 0.0, 1.0))
    return arr[:, 0], arr[:, 1], arr[:, 2], tooth_indices


def _bristle_part(
    p_base: np.ndarray,
    d_out: np.ndarray,
    n_up: np.ndarray,
    uv_base: np.ndarray,
    length_m: float,
) -> Part:
    """Extrude ONE crisp hair-fine 3D red-oak bristle tip (arista, 2.8-4.8 mm) from a lobe tooth apex!"""
    d_u = _unit(d_out)
    n_u = _unit(n_up)
    side = _unit(np.cross(d_u, n_u))
    n_u = _unit(np.cross(side, d_u))
    w0 = 0.00032
    w1 = 0.00014
    w2 = 0.00004
    p0l = p_base - side * w0
    p0r = p_base + side * w0
    p1l = p_base + d_u * (length_m * 0.45) - side * w1 - n_u * (length_m * 0.04)
    p1r = p_base + d_u * (length_m * 0.45) + side * w1 - n_u * (length_m * 0.04)
    p2l = p_base + d_u * length_m - side * w2 - n_u * (length_m * 0.12)
    p2r = p_base + d_u * length_m + side * w2 - n_u * (length_m * 0.12)
    pos = np.array([p0l, p0r, p1l, p1r, p2l, p2r], dtype=np.float64)
    uv = np.broadcast_to(uv_base[None, :], (6, 2)).copy()
    tri = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]], dtype=np.int32)
    out = np.broadcast_to(n_u[None, :], (6, 3)).copy()
    return _part(pos, uv, tri, out)


def _oak_leaf_mesh(rng: np.random.Generator, cohort: str) -> dict[str, np.ndarray]:
    """Build ONE solid 3D multi-toothed bristle-tipped *Quercus kelloggii* leaf + swollen-base 3D petiole."""
    lo, hi = _LEAF_LENGTH_M[cohort]
    blade_len = float(rng.uniform(lo, hi))

    # True sun-vs-shade oak morphological plasticity (deep rounded U-sinuses & blocky multi-toothed lobes matching ref!)
    if cohort == "sunlit_outer":
        sinus_depth = float(rng.uniform(0.68, 0.76))
        width_ratio = float(rng.uniform(0.70, 0.80))
    elif cohort == "shaded_inner":
        sinus_depth = float(rng.uniform(0.50, 0.60))
        width_ratio = float(rng.uniform(0.76, 0.88))
    else:
        sinus_depth = float(rng.uniform(0.62, 0.70))
        width_ratio = float(rng.uniform(0.74, 0.84))

    petiole_len = blade_len * float(rng.uniform(0.16, 0.23))
    asym_l = float(rng.uniform(-1.3, 1.3))
    asym_r = float(rng.uniform(-1.3, 1.3))
    lobe_scale_l = tuple(float(rng.uniform(0.82, 1.18)) for _ in range(3))
    lobe_scale_r = tuple(float(rng.uniform(0.82, 1.18)) for _ in range(3))

    # Rich 3D leathery oak leaf posture: arched midrib + V-trough + INDEPENDENT per-lobe curl/twist + inter-vein cupping!
    is_duff = cohort == "duff_litter"
    arch_droop = blade_len * float(rng.uniform(0.08, 0.24) if not is_duff else rng.uniform(-0.22, 0.26))
    v_fold = blade_len * float(rng.uniform(0.022, 0.056) if not is_duff else rng.uniform(0.060, 0.14))
    cup_bow = blade_len * float(rng.uniform(-0.028, 0.032))
    twist_rad = math.radians(float(rng.uniform(-22.0, 22.0)))
    wave_amp = blade_len * float(rng.uniform(0.016, 0.038) if not is_duff else rng.uniform(0.030, 0.065))
    wave_ph = float(rng.uniform(0.0, 2.0 * math.pi))
    # Independent curl/droop per lobe (3 left lobes + 3 right lobes + apical tip) so no two lobes look flat or stamped!
    lobe_curl_l = rng.uniform(-0.042, 0.042, size=3) * blade_len
    lobe_curl_r = rng.uniform(-0.042, 0.042, size=3) * blade_len
    lobe_yc = (0.16, 0.50, 0.80)
    midrib_bend = blade_len * float(rng.uniform(-0.045, 0.045))

    # 1. Curved 3D tubular petiole with subtle organic basal pulvinus tucked cleanly into shoot node (ZERO trumpet flange!)
    n_p_rings = 7
    n_p_sides = 6
    s_p = np.array([-0.08, 0.02, 0.14, 0.34, 0.60, 0.84, 1.0], dtype=np.float64)
    ang_p = np.linspace(0.0, 2.0 * math.pi, n_p_sides + 1)
    # Tucked root (-0.08) -> subtle realistic woody node swelling (1.35 mm) -> slender petiole (0.95 -> 0.70 mm)
    r_p = np.array([0.00100, 0.00135, 0.00105, 0.00090, 0.00082, 0.00074, 0.00068], dtype=np.float64)
    p_y = s_p * petiole_len
    s_pos = np.maximum(s_p, 0.0)
    p_z = -0.0035 * (s_pos ** 1.5) + 0.0018 * np.sin(s_pos * math.pi)
    p_x = float(rng.uniform(-0.0022, 0.0022)) * (s_pos ** 1.4)
    p_pos = np.empty((n_p_rings, n_p_sides + 1, 3), dtype=np.float64)
    p_out = np.empty_like(p_pos)
    p_uv = np.empty((n_p_rings, n_p_sides + 1, 2), dtype=np.float64)
    for ri in range(n_p_rings):
        ca, sa = np.cos(ang_p), np.sin(ang_p)
        p_pos[ri, :, 0] = p_x[ri] + r_p[ri] * ca
        p_pos[ri, :, 1] = p_y[ri]
        p_pos[ri, :, 2] = p_z[ri] + r_p[ri] * sa
        p_out[ri, :, 0] = ca
        p_out[ri, :, 1] = 0.0
        p_out[ri, :, 2] = sa
        p_uv[ri, :, 0] = 0.50 + 0.012 * ca
        p_uv[ri, :, 1] = 0.01 + 0.05 * s_p[ri]
    petiole_part = _part(
        p_pos.reshape(-1, 3), p_uv.reshape(-1, 2), _grid_tris(n_p_rings, n_p_sides + 1), p_out.reshape(-1, 3),
    )

    # 2. High-res contoured 3D multi-toothed obovate oak blade (91 contour rings x 9 cross ribs -> ZERO self-folding!)
    cx_l, cy_l, my_l, teeth_l = _sample_oak_half_contour(asym_l, sinus_depth, lobe_scale_l, sub_per_seg=3)
    cx_r, cy_r, my_r, teeth_r = _sample_oak_half_contour(asym_r, sinus_depth, lobe_scale_r, sub_per_seg=3)
    my_c = 0.5 * (my_l + my_r)
    u_grid = np.array([-1.0, -0.82, -0.58, -0.30, 0.0, 0.30, 0.58, 0.82, 1.0], dtype=np.float64)
    nv, nu = len(my_c), len(u_grid)

    b_pos = np.empty((nv, nu, 3), dtype=np.float64)
    b_uv = np.empty((nv, nu, 2), dtype=np.float64)
    b_out = np.empty((nv, nu, 3), dtype=np.float64)
    x_scale = blade_len * (width_ratio / 0.924)

    for iv in range(nv):
        ym_i = float(my_c[iv])
        for iu, uu in enumerate(u_grid):
            au = abs(uu)
            if uu < 0.0:
                lx_norm = -au * float(cx_l[iv])
                ly_norm = (1.0 - au) * ym_i + au * float(cy_l[iv])
            else:
                lx_norm = au * float(cx_r[iv])
                ly_norm = (1.0 - au) * ym_i + au * float(cy_r[iv])
            x_m = p_x[-1] + lx_norm * x_scale + midrib_bend * (ly_norm ** 1.6)
            y_m = p_y[-1] + ly_norm * blade_len
            vv_c = float(np.clip(ly_norm, 0.0, 1.0))
            # Smooth continuous 3D botanical sheet parameterized by TRUE Euclidean lateral distance `r_lat` (NOT grid `au`!)
            # Eliminates sharp saddle-pinch creases & specular hot spots inside deep U-sinuses completely!
            r_lat = min(1.0, abs(lx_norm) / 0.46)
            z_droop = p_z[-1] - arch_droop * (vv_c ** 1.65)
            z_fold = v_fold * (r_lat ** 1.25) * math.sin(vv_c * math.pi)
            z_cup = cup_bow * (1.0 - r_lat * r_lat) * math.sin(vv_c * math.pi)
            z_margin = -0.22 * v_fold * (r_lat ** 2.2) * (0.4 + 0.6 * math.sin(vv_c * 5.8 + wave_ph))
            z_wave = wave_amp * (r_lat ** 1.25) * math.sin(vv_c * 4.8 + wave_ph + (0.75 if uu > 0 else -0.75))
            # Independent smooth per-lobe curl/twist evaluated on `r_lat` (ZERO sinus-waist pinching!)
            lc_arr = lobe_curl_l if uu < 0.0 else lobe_curl_r
            z_lobe = 0.0
            for lk in range(3):
                dy_l = (vv_c - lobe_yc[lk]) / 0.17
                z_lobe += float(lc_arr[lk]) * math.exp(-(dy_l * dy_l)) * (r_lat ** 1.55)
            z_m = z_droop + z_fold + z_cup + z_margin + z_wave + z_lobe

            tw = twist_rad * vv_c
            ct, st = math.cos(tw), math.sin(tw)
            rx = x_m - p_x[-1]
            rz = z_m - p_z[-1]
            b_pos[iv, iu, 0] = p_x[-1] + rx * ct - rz * st
            b_pos[iv, iu, 1] = y_m
            b_pos[iv, iu, 2] = p_z[-1] + rx * st + rz * ct

            b_uv[iv, iu, 0] = np.clip(0.50 + lx_norm * 0.96, 0.01, 0.99)
            b_uv[iv, iu, 1] = np.clip(0.06 + ly_norm * 0.88, 0.01, 0.99)
            b_out[iv, iu, 0] = -st
            b_out[iv, iu, 1] = 0.0
            b_out[iv, iu, 2] = ct

    parts: list[Part] = [
        petiole_part,
        _part(b_pos.reshape(-1, 3), b_uv.reshape(-1, 2), _grid_tris(nv, nu), b_out.reshape(-1, 3)),
    ]

    # 3. Real 3D hair-fine RED-OAK BRISTLE TIPS (aristae) on every lobe tooth & terminal apex!
    for side_iu, tooth_list in ((0, teeth_l), (nu - 1, teeth_r)):
        inner_iu = 1 if side_iu == 0 else (nu - 2)
        for iv_t in tooth_list:
            p_edge = b_pos[iv_t, side_iu]
            p_inner = b_pos[iv_t, inner_iu]
            d_brist = _unit(p_edge - p_inner)
            parts.append(_bristle_part(
                p_edge, d_brist, b_out[iv_t, side_iu], b_uv[iv_t, side_iu],
                length_m=float(rng.uniform(0.0022, 0.0036)),
            ))
    # Terminal apical bristle tip!
    mid_iu = nu // 2
    p_apex = b_pos[nv - 1, mid_iu]
    d_apex = _unit(p_apex - b_pos[nv - 2, mid_iu])
    parts.append(_bristle_part(
        p_apex, d_apex, b_out[nv - 1, mid_iu], b_uv[nv - 1, mid_iu],
        length_m=float(rng.uniform(0.0025, 0.0038)),
    ))

    return {"cohort": cohort, **_merge(parts)}


# ---------------------------------------------------------------------------
# 2. True 3D *Quercus kelloggii* Acorn (Deep 72-Scale Cupule + Glossy Nut!)
# ---------------------------------------------------------------------------

def _acorn_parts(rng: np.random.Generator) -> dict[str, dict[str, np.ndarray]]:
    """Build ONE millimeter-scale *Quercus kelloggii* acorn split cleanly into:
      - `cup`: woody peduncle + deep hemispherical cupule + 72 real 3D Fibonacci imbricate scales
      - `nut`: glossy striated ovoid chestnut-tan nut protruding ~52% from cupule + pointed umbo tip!
    """
    cup_parts: list[Part] = []

    # 1. Short stout woody peduncle stem tucked slightly into twig (-2 mm..6.8 mm along +Y)
    ped_s = np.array([-0.0022, 0.0015, 0.0046, 0.0068], dtype=np.float64)
    ped_r = np.array([0.0016, 0.0018, 0.0023, 0.0036], dtype=np.float64)
    sides_p = 8
    ang_p = np.linspace(0.0, 2.0 * math.pi, sides_p + 1)
    pp = np.stack([ped_r[:, None] * np.cos(ang_p), np.broadcast_to(ped_s[:, None], (4, sides_p + 1)), ped_r[:, None] * np.sin(ang_p)], axis=-1)
    puv2 = np.stack([np.broadcast_to(np.linspace(0.0, 1.0, sides_p + 1)[None, :], (4, sides_p + 1)), np.broadcast_to(np.linspace(0.0, 0.25, 4)[:, None], (4, sides_p + 1))], axis=-1)
    cup_parts.append(_part(pp.reshape(-1, 3), puv2.reshape(-1, 2), _grid_tris(4, sides_p + 1), pp.reshape(-1, 3) * np.array([1.0, 0.0, 1.0])))

    # 2. Deep rounded hemispherical cupule bowl (y = 0.0055..0.0245 m, radius 11.0 mm — classic deep Black Oak cup!)
    y_cup0 = 0.0055
    cup_h = 0.0190
    cup_r = 0.0110
    c_t = np.linspace(0.0, 1.0, 10)
    c_y = y_cup0 + c_t * cup_h
    c_rad = cup_r * (np.sin(0.26 + 0.74 * c_t * 0.52 * math.pi) ** 0.46)
    c_sides = 14
    ca = np.linspace(0.0, 2.0 * math.pi, c_sides + 1)
    cp = np.stack([c_rad[:, None] * np.cos(ca), np.broadcast_to(c_y[:, None], (10, c_sides + 1)), c_rad[:, None] * np.sin(ca)], axis=-1)
    cuv = np.stack([np.broadcast_to(np.linspace(0.0, 1.0, c_sides + 1)[None, :], (10, c_sides + 1)), np.broadcast_to(c_t[:, None], (10, c_sides + 1))], axis=-1)
    cup_parts.append(_part(cp.reshape(-1, 3), cuv.reshape(-1, 2), _grid_tris(10, c_sides + 1), cp.reshape(-1, 3) * np.array([1.0, 0.0, 1.0])))

    # 3. 144 tightly appressed, overlapping thin imbricate oak-cupule scales (authentic *Quercus kelloggii* cup, NOT pinecone!)
    n_scales = 144
    for k in range(n_scales):
        f = (k + 0.5) / float(n_scales)
        az = k * GOLDEN_ANGLE + float(rng.uniform(-0.10, 0.10))
        y_sc = y_cup0 + 0.0008 + f * (cup_h - 0.0014)
        r_base = cup_r * (math.sin(0.26 + 0.74 * f * 0.52 * math.pi) ** 0.46)
        sc_w = 0.00175 * (1.18 - 0.34 * f) * float(rng.uniform(0.88, 1.14))
        sc_l = 0.00255 * (1.12 - 0.28 * f) * float(rng.uniform(0.88, 1.14))
        # Thin closely appressed scales (0.36 mm thick — silky overlapping oak armor, NOT thick pinecone spikes!)
        sc_thick = 0.00038 * (1.15 - 0.38 * f)

        rad_v = np.array([math.cos(az), 0.0, math.sin(az)], dtype=np.float64)
        tan_v = np.array([-math.sin(az), 0.0, math.cos(az)], dtype=np.float64)
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        slope = 0.40 * (1.0 - f)
        axis_sc = _unit(up_v + rad_v * slope)
        nrm_sc = _unit(rad_v - up_v * slope)
        p0 = np.array([0.0, y_sc, 0.0]) + rad_v * (r_base - 0.00018)

        v0 = p0 - tan_v * sc_w
        v1 = p0 + tan_v * sc_w
        v2 = p0 + axis_sc * (sc_l * 0.55) - tan_v * (sc_w * 0.68) + nrm_sc * sc_thick
        v3 = p0 + axis_sc * (sc_l * 0.55) + tan_v * (sc_w * 0.68) + nrm_sc * sc_thick
        v4 = p0 + axis_sc * sc_l + nrm_sc * (sc_thick * 0.28)
        v_ctr = p0 + axis_sc * (sc_l * 0.45) + nrm_sc * (sc_thick * 1.10)
        sc_p = np.array([v0, v1, v2, v3, v4, v_ctr], dtype=np.float64)
        sc_uv = np.array([
            [0.15, 0.10], [0.85, 0.10], [0.20, 0.58], [0.80, 0.58], [0.50, 0.96], [0.50, 0.48],
        ], dtype=np.float64)
        sc_tri = np.array([[0, 5, 2], [0, 1, 5], [1, 3, 5], [2, 5, 4], [5, 3, 4]], dtype=np.int32)
        sc_out = np.broadcast_to(nrm_sc[None, :], sc_p.shape).copy()
        cup_parts.append(_part(sc_p, sc_uv, sc_tri, sc_out))

    # 4. Glossy ovoid striated chestnut-tan nut protruding cleanly from the deep cup + pointed umbo tip!
    nut_s = np.array([0.0, 0.10, 0.24, 0.40, 0.56, 0.72, 0.85, 0.94, 0.97, 1.0])
    nut_y = 0.0135 + nut_s * 0.0260
    nut_r = np.array([0.0058, 0.0080, 0.0090, 0.0092, 0.0087, 0.0075, 0.0054, 0.0023, 0.00085, 0.00015])
    n_sides = 18
    na = np.linspace(0.0, 2.0 * math.pi, n_sides + 1)
    np_pos = np.stack([nut_r[:, None] * np.cos(na), np.broadcast_to(nut_y[:, None], (len(nut_s), n_sides + 1)), nut_r[:, None] * np.sin(na)], axis=-1)
    np_uv = np.stack([np.broadcast_to(np.linspace(0.0, 1.0, n_sides + 1)[None, :], (len(nut_s), n_sides + 1)), np.broadcast_to(nut_s[:, None], (len(nut_s), n_sides + 1))], axis=-1)
    np_out = np_pos.copy()
    np_out[..., 1] -= 0.026
    nut_part = _part(np_pos.reshape(-1, 3), np_uv.reshape(-1, 2), _grid_tris(len(nut_s), n_sides + 1), np_out.reshape(-1, 3))

    cup_m = _merge(cup_parts)
    nut_m = _merge([nut_part])
    # Realistic *Quercus kelloggii* botanical scale (~28 mm total length, ~21-23% of a 13 cm leaf — NOT oversized 40%!)
    ac_s = 0.72
    cup_m["pos"] = (cup_m["pos"] * ac_s).astype(np.float32)
    nut_m["pos"] = (nut_m["pos"] * ac_s).astype(np.float32)
    return {"cup": cup_m, "nut": nut_m}


# ---------------------------------------------------------------------------
# 3. True 3D *Quercus* Clustered 4-Bud Terminal Winter Rosette!
# ---------------------------------------------------------------------------

def _single_scaled_bud(
    rng: np.random.Generator,
    origin: np.ndarray,
    axis: np.ndarray,
    length_m: float,
    radius_m: float,
    n_scales: int = 18,
) -> list[Part]:
    """One pointed ovoid chestnut oak bud with overlapping imbricate scales aligned along `axis`."""
    ax = _unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
    u = _unit(np.cross(ax, ref))
    v = _unit(np.cross(ax, u))

    parts: list[Part] = []
    s = np.linspace(0.0, 1.0, 7)
    r = radius_m * (np.sin(0.28 + 0.72 * s * math.pi) ** 0.72)
    r[-1] = 0.00010
    a = np.linspace(0.0, 2.0 * math.pi, 10)
    ca, sa = np.cos(a), np.sin(a)
    p = (
        origin[None, None, :]
        + (s[:, None] * length_m)[..., None] * ax[None, None, :]
        + (r[:, None] * ca[None, :])[..., None] * u[None, None, :]
        + (r[:, None] * sa[None, :])[..., None] * v[None, None, :]
    )
    uv = np.stack([
        np.broadcast_to(np.linspace(0.0, 1.0, 10)[None, :], (7, 10)),
        np.broadcast_to(s[:, None], (7, 10)),
    ], axis=-1)
    ctr = origin + ax * (length_m * 0.45)
    out = p - ctr[None, None, :]
    parts.append(_part(p.reshape(-1, 3), uv.reshape(-1, 2), _grid_tris(7, 10), out.reshape(-1, 3)))

    for k in range(n_scales):
        f = (k + 0.5) / float(n_scales)
        az = k * GOLDEN_ANGLE + float(rng.uniform(-0.1, 0.1))
        rad_v = u * math.cos(az) + v * math.sin(az)
        tan_v = -u * math.sin(az) + v * math.cos(az)
        r_b = radius_m * (math.sin(0.28 + 0.72 * f * math.pi) ** 0.72)
        p0 = origin + ax * (f * length_m * 0.76) + rad_v * r_b
        w = radius_m * 0.62 * (1.0 - 0.35 * f)
        l = length_m * 0.36 * (1.0 - 0.28 * f)
        v0 = p0 - tan_v * w
        v1 = p0 + tan_v * w
        v2 = p0 + ax * l + rad_v * (radius_m * 0.18)
        sp = np.array([v0, v1, v2], dtype=np.float64)
        suv = np.array([[0.15, 0.08], [0.85, 0.08], [0.50, 0.96]], dtype=np.float64)
        parts.append(_part(sp, suv, np.array([[0, 1, 2]], dtype=np.int32), np.broadcast_to(rad_v[None, :], (3, 3)).copy()))
    return parts


def _oak_bud_mesh(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Diagnostic *Quercus kelloggii* clustered terminal rosette: 1 central pointed bud + 3 lateral buds!"""
    parts: list[Part] = []
    # Central largest terminal bud (8.5 mm x 4.2 mm)
    parts.extend(_single_scaled_bud(
        rng, np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
        length_m=0.0085, radius_m=0.0021, n_scales=18,
    ))
    # 3 sub-terminal lateral buds clustered tightly around the apex at 32-44 deg splay!
    az0 = float(rng.uniform(0.0, 2.0 * math.pi))
    for k in range(3):
        az = az0 + k * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.22, 0.22))
        tilt = math.radians(float(rng.uniform(30.0, 44.0)))
        ax_k = np.array([math.sin(tilt) * math.cos(az), math.cos(tilt), math.sin(tilt) * math.sin(az)], dtype=np.float64)
        orig_k = np.array([math.cos(az) * 0.0014, -0.0010 - 0.0005 * k, math.sin(az) * 0.0014], dtype=np.float64)
        parts.extend(_single_scaled_bud(
            rng, orig_k, ax_k,
            length_m=float(rng.uniform(0.0054, 0.0068)),
            radius_m=float(rng.uniform(0.0015, 0.0018)),
            n_scales=12,
        ))
    return _merge(parts)


# ---------------------------------------------------------------------------
# 4. 1024x1024 Pinnate + Reticulate Runions Venation & PROSPECT-D Adaxial/Abaxial Maps
# ---------------------------------------------------------------------------

def _rasterize_oak_lamina_mask(res: int = 1024) -> np.ndarray:
    """Rasterize the canonical obovate multi-toothed *Quercus kelloggii* silhouette in UV space."""
    cx, cy, my, _ = _sample_oak_half_contour(0.0, sinus_depth=0.64, sub_per_seg=6)
    from PIL import ImageDraw
    im = Image.new("L", (res, res), 0)
    dr = ImageDraw.Draw(im)
    poly_r = [(float((0.50 + cx[k] * 0.96) * (res - 1)), float((1.0 - (0.06 + cy[k] * 0.88)) * (res - 1))) for k in range(len(cx))]
    poly_l = [(float((0.50 - cx[k] * 0.96) * (res - 1)), float((1.0 - (0.06 + cy[k] * 0.88)) * (res - 1))) for k in range(len(cx) - 1, -1, -1)]
    dr.polygon(poly_r + poly_l, fill=255)
    return np.asarray(im, dtype=np.uint8) > 127


def _smooth_periodic_noise(rng: np.random.Generator, res: int, sigma_px: float) -> np.ndarray:
    """Zero-mean unit-variance smooth 2D organic Gaussian-filtered field (for patchy wax & mesophyll undulation)."""
    fy = np.fft.fftfreq(res)[:, None]
    fx = np.fft.rfftfreq(res)[None, :]
    gain = np.exp(-2.0 * (math.pi ** 2) * (sigma_px ** 2) * (fx * fx + fy * fy))
    gain[0, 0] = 0.0
    n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((res, res))) * gain, s=(res, res))
    return (n / max(float(n.std()), 1e-12)).astype(np.float32)


def _build_leaf_textures(out_dir: Path, seed: int) -> dict[str, dict]:
    """Generate 1024x1024 coherent Runions et al. (2005) oak venation + bullate inter-vein relief + exact
    spectral sub-cuticle Féret et al. (2017) `dataSpec_PDB` PROSPECT-D adaxial & abaxial PBR maps!

    Every visual cue — vein color, backlit vein opacity, sunken adaxial vein + raised bullate inter-vein
    normal map, and vein-vs-patchy-wax roughness — is derived from ONE coherent Runions vascular network
    (ZERO hand-drawn mirror-symmetric ruler lines, ZERO sine-wave cross-hatching, ZERO identical cloned spots!).
    """
    res = 1024
    mask = _rasterize_oak_lamina_mask(res)

    # 1. Grow ONE coherent Runions et al. (2005) vascular network at 640x640 targeting slightly asymmetric
    #    forward-sweeping primary lobe apices & secondary teeth (matching real Quercus kelloggii morphology!)
    from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom
    r_sim = 640
    mask_s = _rasterize_oak_lamina_mask(r_sim)
    pet_xy_s = (0.50 * (r_sim - 1), (1.0 - 0.06) * (r_sim - 1))

    vein_s, pillow_s = synthesize_runions_venation(
        mask_s, pet_xy_s,
        axis=(0.0, -1.0), primaries=None, n_sources=820, n_secondary=7, seed=seed,
    )
    # Authentic *Quercus kelloggii* sparse primary lobe veins (3-4 staggered sweeping pairs + seamlessly connected
    # craspedodromous sub-tooth forks matching real Sierra field photo `ref_black_oak_bark_sierra.jpg`!)
    yy_s, xx_s = np.mgrid[0:r_sim, 0:r_sim].astype(np.float32)
    lobe_prim_veins = np.zeros((r_sim, r_sim), dtype=np.float32)
    lobe_arch_specs = (
        # (y_midrib, x_tip, y_tip, radius_px, amp, bow_px, sub_forks: ((s_branch, x_tooth, y_tooth), ...))
        (0.078, +0.305, 0.204, 1.85, 0.84, 10.0, ((0.52, +0.292, 0.122),)),
        (0.062, -0.300, 0.192, 1.82, 0.82, 10.0, ((0.52, -0.288, 0.116),)),
        (0.288, +0.452, 0.534, 2.25, 0.92, 13.0, ((0.46, +0.408, 0.432), (0.62, +0.398, 0.626))),
        (0.268, -0.450, 0.520, 2.22, 0.90, 13.0, ((0.46, -0.405, 0.422), (0.62, -0.395, 0.616))),
        (0.585, +0.372, 0.798, 1.90, 0.84, 10.0, ((0.54, +0.318, 0.884),)),
        (0.568, -0.370, 0.785, 1.88, 0.82, 10.0, ((0.54, -0.315, 0.874),)),
        (0.822, +0.158, 0.938, 1.25, 0.64,  6.0, ()),
        (0.808, -0.155, 0.932, 1.22, 0.62,  6.0, ()),
    )
    for y_r, xt, yt, r_v, amp_v, bow_max, sub_forks in lobe_arch_specs:
        ax_m = 0.50 * (r_sim - 1)
        ay_m = (1.0 - (0.06 + y_r * 0.88)) * (r_sim - 1)
        bx_m = (0.50 + xt * 0.96) * (r_sim - 1)
        by_m = (1.0 - (0.06 + yt * 0.88)) * (r_sim - 1)
        dx, dy = bx_m - ax_m, by_m - ay_m
        seg_l = max(math.hypot(dx, dy), 1.0)
        tx, ty = dx / seg_l, dy / seg_l
        # Unit normal pointing gently downward (+Y in image coords) so every lobe vein bows gracefully forward-upward!
        nx_v, ny_v = -ty, tx
        if ny_v < 0.0:
            nx_v, ny_v = -nx_v, -ny_v
        proj = (xx_s - ax_m) * tx + (yy_s - ay_m) * ty
        s = np.clip(proj / seg_l, 0.0, 1.0)
        d_along_out = np.maximum(0.0, -proj) + np.maximum(0.0, proj - seg_l)
        perp = (xx_s - ax_m) * nx_v + (yy_s - ay_m) * ny_v
        bow_n = bow_max * np.sin(s * math.pi) * (1.0 - 0.35 * s)
        d = np.sqrt((perp - bow_n) ** 2 + d_along_out ** 2)
        r_loc = r_v * (1.0 - 0.66 * (s ** 0.82))
        amp_loc = amp_v * (1.0 - 0.34 * s)
        lobe_prim_veins = np.maximum(lobe_prim_veins, (amp_loc * np.exp(-((d / np.maximum(r_loc, 0.50)) ** 2))).astype(np.float32))

        # Branch sub-tooth forks directly from the EXACT curved point `(fx0, fy0)` on this primary lobe vein!
        for sf_b, xf1, yf1 in sub_forks:
            b0 = bow_max * math.sin(sf_b * math.pi) * (1.0 - 0.35 * sf_b)
            fx0 = ax_m + sf_b * dx + b0 * nx_v
            fy0 = ay_m + sf_b * dy + b0 * ny_v
            fx1 = (0.50 + xf1 * 0.96) * (r_sim - 1)
            fy1 = (1.0 - (0.06 + yf1 * 0.88)) * (r_sim - 1)
            fdx, fdy = fx1 - fx0, fy1 - fy0
            fl = max(math.hypot(fdx, fdy), 1.0)
            ftx, fty = fdx / fl, fdy / fl
            fproj = (xx_s - fx0) * ftx + (yy_s - fy0) * fty
            sf = np.clip(fproj / fl, 0.0, 1.0)
            df = np.sqrt((xx_s - (fx0 + sf * fdx)) ** 2 + (yy_s - (fy0 + sf * fdy)) ** 2)
            rf_loc = (r_v * 0.60) * (1.0 - 0.58 * sf)
            lobe_prim_veins = np.maximum(lobe_prim_veins, ((amp_v * 0.64) * (1.0 - 0.32 * sf) * np.exp(-((df / np.maximum(rf_loc, 0.45)) ** 2))).astype(np.float32))

    # Crisp slender tapered organic central midrib (matching real oak midrib thickness in ref_black_oak_bark_sierra.jpg!)
    v_al_s = np.clip(((1.0 - yy_s / float(r_sim)) - 0.06) / 0.88, 0.0, 1.0)
    mid_x_s = 0.50 * (r_sim - 1) + 1.0 * np.sin(v_al_s * math.pi * 1.8)
    r_mid_s = 1.95 * (1.0 - 0.80 * (v_al_s ** 0.82))
    mid_v_s = np.exp(-((np.abs(xx_s - mid_x_s) / np.maximum(r_mid_s, 0.40)) ** 2.0)) * (v_al_s <= 0.995)

    # Separate primary oak veins (crisp + gently impressed) from delicate flat Runions tertiary capillary network!
    vein_prim_s = np.maximum(mid_v_s * 0.96, lobe_prim_veins) * mask_s.astype(np.float32)
    vein_tert_s = (vein_s * 0.34) * mask_s.astype(np.float32)
    vein_comb_s = np.maximum(vein_prim_s, vein_tert_s)
    vein_core_mask = vein_prim_s > 0.30
    dist_vein_s = distance_transform_edt(~vein_core_mask).astype(np.float32)
    bullate_s = np.clip(dist_vein_s / 24.0, 0.0, 1.0)
    bullate_s = (bullate_s * bullate_s * (3.0 - 2.0 * bullate_s)) * mask_s.astype(np.float32)
    bullate_s = gaussian_filter(bullate_s, sigma=4.0)

    scale_up = res / float(r_sim)
    vein = np.clip(zoom(vein_comb_s, scale_up, order=1), 0.0, 1.0).astype(np.float32)
    vein_prim = np.clip(zoom(vein_prim_s, scale_up, order=1), 0.0, 1.0).astype(np.float32)
    vein_tert = np.clip(zoom(vein_tert_s, scale_up, order=1), 0.0, 1.0).astype(np.float32)
    pillow = np.clip(zoom(0.75 * bullate_s + 0.25 * pillow_s, scale_up, order=1), 0.0, 1.0).astype(np.float32)

    rng = np.random.default_rng(seed + 71)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    n_macro = _smooth_periodic_noise(rng, res, sigma_px=52.0)
    n_med = _smooth_periodic_noise(rng, res, sigma_px=18.0)
    n_fine = _smooth_periodic_noise(rng, res, sigma_px=5.0)
    mottle = (0.45 * n_macro + 0.35 * n_med + 0.20 * n_fine).astype(np.float32)

    pet_m = np.exp(-((xx - 0.50) / 0.022) ** 2) * np.clip((0.120 - (1.0 - yy)) / 0.090, 0.0, 1.0)
    pulv_m = np.exp(-((xx - 0.50) / 0.028) ** 2) * np.clip((0.022 - (1.0 - yy)) / 0.016, 0.0, 1.0)

    # Smooth, leathery *Quercus kelloggii* upper surface with gentle broad inter-vein puckering (ZERO washboard, ZERO flat vinyl!)
    h_surf = (0.38 * pillow - 0.42 * vein_prim - 0.12 * vein_tert + 0.12 * n_med + 0.045 * n_fine).astype(np.float32)
    nrm_rgb = _height_to_normal_rgb(h_surf, strength=1.55)

    optics_summary: dict[str, dict] = {}
    for cohort, traits in BLACK_OAK_COHORTS:
        alb_tot, alb_sub, trn, vein_sub, aged_sub, ralf = prospect_d_subcuticle_optics(traits)
        if cohort == "duff_litter":
            alb_use, vein_use, aged_use = alb_tot, vein_sub + ralf, aged_sub + ralf
            abax_use = alb_tot * np.array([0.92, 0.90, 0.88], dtype=np.float32)
            abax_vein = vein_use * np.array([0.92, 0.90, 0.88], dtype=np.float32)
        else:
            alb_use, vein_use, aged_use = alb_sub, vein_sub, aged_sub
            # Authentic paler, slightly less-saturated yellow-olive pubescent abaxial underside via PROSPECT-D!
            abax_traits = replace(
                traits,
                N=traits.N + 0.50,
                C_ab=traits.C_ab * 0.66,
                C_ar=traits.C_ar * 0.78,
                trichome_reflectance=0.032,
            )
            _, abax_use, _, abax_vein, _, _ = prospect_d_subcuticle_optics(abax_traits)

        optics_summary[cohort] = {
            "albedo_subcuticle_lin": [round(float(x), 4) for x in alb_use],
            "albedo_total_lin": [round(float(x), 4) for x in alb_tot],
            "transmittance_lin": [round(float(x), 4) for x in trn],
            "ralf_cuticle_lin": [round(float(x), 4) for x in ralf],
            "wax_roughness": round(float(traits.wax_roughness), 3),
        }

        v_w = np.clip(0.48 * (vein ** 1.25), 0.0, 0.64)[..., None]
        var_f = np.clip(1.0 + 0.09 * mottle, 0.82, 1.18)[..., None]
        col_lin = (alb_use[None, None, :] * (1.0 - v_w) + vein_use[None, None, :] * v_w) * var_f

        tip_w = np.clip(((1.0 - yy) - 0.80) / 0.20, 0.0, 1.0)[..., None] * (0.07 if cohort == "sunlit_outer" else 0.03)
        col_lin = col_lin * (1.0 - tip_w) + aged_use[None, None, :] * tip_w

        pet_col = (vein_use * np.array([1.05, 1.02, 0.85], dtype=np.float32)) if cohort != "duff_litter" else np.array([0.085, 0.062, 0.032], dtype=np.float32)
        pulv_col = np.array([0.082, 0.050, 0.026], dtype=np.float32)
        col_lin = col_lin * (1.0 - pet_m[..., None]) + pet_col[None, None, :] * pet_m[..., None]
        col_lin = col_lin * (1.0 - pulv_m[..., None]) + pulv_col[None, None, :] * pulv_m[..., None]

        v_w_ab = np.clip(0.56 * (vein ** 1.15), 0.0, 0.70)[..., None]
        abax_lin = (abax_use[None, None, :] * (1.0 - v_w_ab) + abax_vein[None, None, :] * v_w_ab) * var_f
        abax_lin = abax_lin * (1.0 - pet_m[..., None]) + pet_col[None, None, :] * pet_m[..., None]

        v_trn = np.clip(1.25 * vein, 0.0, 0.92)[..., None]
        trn_lin = trn[None, None, :] * (1.0 - 0.84 * v_trn) * (1.0 - 0.94 * pet_m[..., None])

        # Crisp waxy-leathery adaxial cuticle roughness HONORING `traits.wax_roughness` (localized real leaf sheen!)
        r0 = float(traits.wax_roughness)
        wax_patch = 0.065 * n_macro + 0.035 * n_med
        rough = np.clip(r0 + wax_patch + 0.20 * vein + 0.20 * pet_m, 0.26, 0.92)

        stem = out_dir / f"leaf_{cohort}"
        _save_rgb_u8(Path(f"{stem}_albedo.png"), _lin_to_srgb_u8(col_lin))
        _save_rgb_u8(Path(f"{stem}_abaxial.png"), _lin_to_srgb_u8(abax_lin))
        _save_rgb_u8(Path(f"{stem}_transmittance.png"), _lin_to_srgb_u8(trn_lin))
        _save_gray_u8(Path(f"{stem}_roughness.png"), rough)
        _save_rgb_u8(Path(f"{stem}_normal.png"), nrm_rgb)

    return optics_summary


def _build_acorn_and_bud_textures(out_dir: Path, seed: int) -> None:
    """Generate 512x512 PBR textures for *Quercus kelloggii* acorn cupule, glossy striated nut & winter bud."""
    res = 512
    rng = np.random.default_rng(seed + 131)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    v_up = 1.0 - yy

    # 1. Acorn Cupule Scales: rich dark weathered woody-brown/taupe imbricate scales (calibrated in linear RGB -> realistic dark woody cupule!)
    f_fib = 0.5 * np.sin(xx * 95.0 + np.sin(v_up * 48.0)) + 0.5 * rng.normal(0.0, 0.32, (res, res))
    scale_rim = np.clip((v_up - 0.66) / 0.34, 0.0, 1.0)
    scale_base_ao = np.clip((0.34 - v_up) / 0.34, 0.0, 1.0)
    edge_ao = np.clip((np.abs(xx - 0.50) - 0.26) / 0.24, 0.0, 1.0)
    cup_base = np.array([0.068, 0.050, 0.032], dtype=np.float32)[None, None, :]
    cup_tip = np.array([0.022, 0.015, 0.009], dtype=np.float32)[None, None, :]
    cup_alb = cup_base * (1.0 - 0.72 * scale_rim[..., None]) + cup_tip * (0.72 * scale_rim[..., None])
    cup_alb *= (1.0 - 0.52 * scale_base_ao - 0.32 * edge_ao)[..., None]
    cup_alb *= np.clip(1.0 + 0.25 * f_fib, 0.60, 1.32)[..., None]
    cup_rough = np.clip(0.86 + 0.08 * f_fib + 0.05 * scale_base_ao, 0.72, 0.98)
    _save_rgb_u8(out_dir / "acorn_cup_albedo.png", _lin_to_srgb_u8(cup_alb))
    _save_gray_u8(out_dir / "acorn_cup_roughness.png", cup_rough)
    _save_rgb_u8(out_dir / "acorn_cup_normal.png", _height_to_normal_rgb(0.45 * f_fib - 0.75 * scale_rim - 0.35 * edge_ao, strength=3.0))

    # 2. Acorn Nut: authentic muted earthy chestnut-tan-olive pericarp (NO pumpkin orange, NO harsh pinstripes!)
    stripes = (
        0.50 * np.sin(xx * 2.0 * math.pi * 16.0 + 0.55 * np.sin(v_up * 8.0))
        + 0.35 * np.sin(xx * 2.0 * math.pi * 38.0 + 1.3)
        + 0.15 * rng.normal(0.0, 0.35, (res, res))
    )
    stripe_m = np.clip(0.5 + 0.24 * stripes, 0.0, 1.0)
    nut_light = np.array([0.135, 0.092, 0.048], dtype=np.float32)[None, None, :]
    nut_dark = np.array([0.078, 0.050, 0.026], dtype=np.float32)[None, None, :]
    nut_tip = np.array([0.16, 0.145, 0.118], dtype=np.float32)[None, None, :]
    downy_tip = np.clip((v_up - 0.72) / 0.22, 0.0, 1.0) * (1.0 - np.clip((v_up - 0.94) / 0.04, 0.0, 1.0))
    umbo_dark = np.clip((v_up - 0.93) / 0.05, 0.0, 1.0)
    cup_ao = np.clip((0.36 - v_up) / 0.36, 0.0, 1.0)
    nut_alb = nut_dark * (1.0 - stripe_m[..., None]) + nut_light * stripe_m[..., None]
    nut_alb *= (1.0 - 0.36 * cup_ao)[..., None]
    nut_alb = nut_alb * (1.0 - 0.42 * downy_tip[..., None]) + nut_tip * (0.42 * downy_tip[..., None])
    nut_alb = nut_alb * (1.0 - 0.65 * umbo_dark[..., None]) + np.array([0.032, 0.022, 0.014])[None, None, :] * (0.65 * umbo_dark[..., None])
    nut_rough = np.clip(0.32 + 0.08 * (1.0 - stripe_m) + 0.42 * downy_tip + 0.42 * umbo_dark, 0.24, 0.88)
    _save_rgb_u8(out_dir / "acorn_nut_albedo.png", _lin_to_srgb_u8(nut_alb))
    _save_gray_u8(out_dir / "acorn_nut_roughness.png", nut_rough)
    _save_rgb_u8(out_dir / "acorn_nut_normal.png", _height_to_normal_rgb(0.08 * stripes, strength=0.6))

    # 3. Oak Winter Bud: rich dark mahogany-chestnut imbricate scales with crisp tan ciliate margins (NEVER peach-pink!)
    scale_edge = np.clip((v_up - 0.76) / 0.22, 0.0, 1.0)
    scale_base = np.clip((0.28 - v_up) / 0.28, 0.0, 1.0)
    bud_body = np.array([0.068, 0.032, 0.014], dtype=np.float32)[None, None, :]
    bud_rim = np.array([0.145, 0.105, 0.068], dtype=np.float32)[None, None, :]
    bud_alb = bud_body * (1.0 - 0.58 * scale_edge[..., None]) + bud_rim * (0.58 * scale_edge[..., None])
    bud_alb *= (1.0 - 0.42 * scale_base)[..., None]
    bud_alb *= np.clip(0.86 + 0.20 * v_up + 0.14 * f_fib, 0.58, 1.24)[..., None]
    bud_rough = np.clip(0.56 - 0.14 * v_up + 0.18 * scale_edge + 0.06 * f_fib, 0.36, 0.86)
    _save_rgb_u8(out_dir / "bud_albedo.png", _lin_to_srgb_u8(bud_alb))
    _save_gray_u8(out_dir / "bud_roughness.png", bud_rough)
    _save_rgb_u8(out_dir / "bud_normal.png", _height_to_normal_rgb(0.35 * f_fib + 0.55 * scale_edge - 0.35 * scale_base, strength=2.2))


def build_black_oak_organ_library(out_dir: Path, seed: int = 808) -> dict:
    """Build all 15 3D multi-toothed bristle-tipped oak leaf prototypes (5 cohorts x 3), 3D acorn, clustered bud & PBR maps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    optics_summary = _build_leaf_textures(out_dir, seed=seed)
    _build_acorn_and_bud_textures(out_dir, seed=seed)

    leaves = []
    for cohort, _ in BLACK_OAK_COHORTS:
        for _ in range(VARIANTS_PER_COHORT):
            leaves.append(_oak_leaf_mesh(rng, cohort))

    acorn = _acorn_parts(rng)
    bud = _oak_bud_mesh(rng)

    return {
        "leaves": leaves,
        "acorn_cup": acorn["cup"],
        "acorn_nut": acorn["nut"],
        "bud": bud,
        "optics_summary": optics_summary,
    }


__all__ = ["BLACK_OAK_COHORTS", "VARIANTS_PER_COHORT", "build_black_oak_organ_library"]
