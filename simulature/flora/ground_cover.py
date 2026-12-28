"""Biophysical Curvature-Adaptive 3D Ground Cover & Forest-Floor Micro-Clutter Prototypes.

Synthesizes lush, physically grounded, hardware-instanced 3D micro-geometry reusing active
GLB PBR materials (zero extra image overhead):
  1. ``build_grass_hierarchy_prototypes``      — 3-tier curvature-adaptive Sierra fescue (40cm -> 20cm -> rooted tiller)
  2. ``build_herb_hierarchy_prototypes``       — 2-tier trailing woodland herbs with rooted stolons & 4-tri ovate leaves
  3. ``build_fallen_needle_duff_variants``     — Physical 3D fallen pine-needle clusters (40 curving needles each)
  4. ``build_fallen_deadwood_variants``        — Gnarled, crooked 12-station fallen branches with knot bulges & forks
  5. ``build_ground_pebble_cluster_variants``  — Angular cleaved scree & creek pebble clusters (inverse-transpose normals)
  6. ``build_fallen_leaf_mound_variants``      — Curled/tilted fallen leaf mounds
  7. ``fit_minimax_support_pose`` / ``compile_adaptive_ground_placement`` — Exact minimax <= 4 mm grounding compiler
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from simulature.terrain.rockfall import build_cleaved_rock_proto


@dataclass(frozen=True)
class GroundProto:
    name: str
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    col: np.ndarray
    idx: np.ndarray
    support_xz: np.ndarray
    child_offsets_xz: tuple[tuple[float, float], ...]
    radius_m: float


def _smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pos, dtype=np.float32)
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    np.add.at(nrm, tri[:, 0], fn)
    np.add.at(nrm, tri[:, 1], fn)
    np.add.at(nrm, tri[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
    return np.where(ln > 1e-8, nrm / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)


def _merge_parts(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P_l, N_l, U_l, C_l, I_l = [], [], [], [], []
    off = 0
    for p, n, u, c, i in parts:
        P_l.append(p)
        N_l.append(n)
        U_l.append(u)
        C_l.append(c)
        I_l.append(i + np.uint32(off))
        off += len(p)
    return (
        np.concatenate(P_l, axis=0).astype(np.float32),
        np.concatenate(N_l, axis=0).astype(np.float32),
        np.concatenate(U_l, axis=0).astype(np.float32),
        np.concatenate(C_l, axis=0).astype(np.float32),
        np.concatenate(I_l, axis=0).astype(np.uint32),
    )


def _append_curved_grass_tussock(
    P_l: list,
    U_l: list,
    C_l: list,
    I_l: list,
    v_off: int,
    cx: float,
    cz: float,
    n_blades: int,
    rng: np.random.Generator,
    tr: float,
    tg: float,
    tb: float,
    h_lo: float,
    h_hi: float,
    dry_frac: float,
    base_rad_max: float = 0.042,
) -> int:
    """Append one natural multi-species meadow tussock (graceful 4-segment arching blades, curled basal thatch & seed culms)."""
    lean_az = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_mag = float(rng.uniform(0.14, 0.34))
    lean_x, lean_z = math.cos(lean_az) * lean_mag, math.sin(lean_az) * lean_mag
    for bi in range(n_blades):
        az = bi * (2.0 * math.pi / float(max(n_blades, 1))) + float(rng.uniform(-0.52, 0.52))
        rad = float(rng.uniform(0.0, base_rad_max))
        bx = cx + math.cos(az) * rad
        bz = cz + math.sin(az) * rad
        dx_raw, dz_raw = math.cos(az) + lean_x, math.sin(az) + lean_z
        dn = max(math.hypot(dx_raw, dz_raw), 1e-5)
        b_dir_x, b_dir_z = dx_raw / dn, dz_raw / dn
        side_x, side_z = -b_dir_z, b_dir_x

        # Multi-species natural meadow mix: low curled dead basal thatch (20%), arching sedge/fescue (66%), tall seed culms (14%)
        role_r = float(rng.random())
        is_thatch = role_r < 0.20
        is_culm = role_r > 0.86
        if is_thatch:
            bh = float(rng.uniform(h_lo * 0.32, h_lo * 0.72))
            reach = bh * float(rng.uniform(1.35, 2.15))
            bw0 = float(rng.uniform(0.0022, 0.0038))
            droop_k = float(rng.uniform(0.82, 1.15))
        elif is_culm:
            bh = float(rng.uniform(h_hi * 0.95, h_hi * 1.48))
            reach = bh * float(rng.uniform(0.42, 0.78))
            bw0 = float(rng.uniform(0.0018, 0.0030))
            droop_k = float(rng.uniform(0.45, 0.78))
        else:
            bh = float(rng.uniform(h_lo * 0.65, h_hi * 1.15))
            reach = bh * float(rng.uniform(0.68, 1.42))
            bw0 = float(rng.uniform(0.0024, 0.0052))
            droop_k = float(rng.uniform(0.55, 0.98))

        twist = float(rng.uniform(-0.042, 0.042))
        is_dry = is_thatch or (float(rng.random()) < dry_frac)
        is_kinked = (not is_culm) and (float(rng.random()) < 0.26)
        has_brown_tip = (not is_dry) and (float(rng.random()) < 0.38)
        sh = float(rng.uniform(0.70, 1.24))
        if is_dry:
            # Deep shaded basal ochre-brown thatch -> sun-cured golden meadow straw tips
            c_rt = [0.46 * sh * tr, 0.34 * sh * tg, 0.28 * sh * tb, 1.0]
            c_tp = [1.46 * sh * tr, 1.12 * sh * tg, 0.84 * sh * tb, 1.0]
        elif is_culm:
            c_rt = [0.42 * sh * tr, 0.50 * sh * tg, 0.36 * sh * tb, 1.0]
            c_tp = [1.38 * sh * tr, 1.16 * sh * tg, 0.78 * sh * tb, 1.0]
        else:
            # Soil-darkened lower root sheath grading into rich olive-emerald blade (breaks flat uniform green!)
            c_rt = [0.36 * sh * tr, 0.44 * sh * tg, 0.32 * sh * tb, 1.0]
            c_tp = [1.18 * sh * tr, 0.94 * sh * tg, 0.62 * sh * tb, 1.0] if has_brown_tip else [0.92 * sh * tr, 1.08 * sh * tg, 0.84 * sh * tb, 1.0]

        # Graceful 4-segment parabolic arch (9 verts, 7 tris per blade -> silky curving natural meadow silhouette!)
        for ti, t in enumerate((0.0, 0.28, 0.58, 0.82)):
            r_cur = reach * (0.22 * t + 0.78 * (t ** 1.42))
            kink_drop = (0.34 * bh if (is_kinked and ti >= 2) else 0.0)
            y_cur = -0.015 + (bh + 0.015) * (1.38 * t - droop_k * (t ** 2.05)) - kink_drop
            # Subtle nodding seed-head swell near top of tall culms
            w_cur = (bw0 * 1.95 if (is_culm and ti == 3) else bw0 * (1.0 - 0.64 * t))
            tw = twist * (t ** 1.2)
            px_c = bx + b_dir_x * r_cur + side_x * tw
            pz_c = bz + b_dir_z * r_cur + side_z * tw
            c_cur = [c_rt[k] + (c_tp[k] - c_rt[k]) * (t ** 0.85) for k in range(3)] + [1.0]
            P_l.append([px_c - side_x * w_cur, y_cur, pz_c - side_z * w_cur])
            P_l.append([px_c + side_x * w_cur, y_cur, pz_c + side_z * w_cur])
            U_l.append([0.0, t])
            U_l.append([1.0, t])
            C_l.append(c_cur)
            C_l.append(c_cur)
        tip_y = -0.015 + (bh + 0.015) * max(0.08, 1.38 - droop_k) * (0.38 if is_kinked else 0.78)
        P_l.append([bx + b_dir_x * reach + side_x * twist, tip_y, bz + b_dir_z * reach + side_z * twist])
        U_l.append([0.5, 1.0])
        C_l.append(c_tp)
        I_l.extend([
            v_off + 0, v_off + 1, v_off + 2, v_off + 1, v_off + 3, v_off + 2,
            v_off + 2, v_off + 3, v_off + 4, v_off + 3, v_off + 5, v_off + 4,
            v_off + 4, v_off + 5, v_off + 6, v_off + 5, v_off + 7, v_off + 6,
            v_off + 6, v_off + 7, v_off + 8,
        ])
        v_off += 9
    return v_off


def _build_grass_proto(
    name: str,
    tussock_xy: list[tuple[float, float]],
    blades_per_tussock: int,
    seed: int,
    tint_rgb: tuple[float, float, float],
    height_range: tuple[float, float],
    dry_frac: float,
    child_offsets_xz: tuple[tuple[float, float], ...],
) -> GroundProto:
    rng = np.random.default_rng(seed)
    tr, tg, tb = float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2])
    h_lo, h_hi = float(height_range[0]), float(height_range[1])
    P_l, U_l, C_l, I_l = [], [], [], []
    v_off = 0
    for cx, cz in tussock_xy:
        v_off = _append_curved_grass_tussock(
            P_l, U_l, C_l, I_l, v_off, cx, cz, blades_per_tussock,
            rng, tr, tg, tb, h_lo, h_hi, dry_frac,
        )
    P = np.asarray(P_l, dtype=np.float32)
    U = np.asarray(U_l, dtype=np.float32)
    C = np.asarray(C_l, dtype=np.float32)
    I = np.asarray(I_l, dtype=np.uint32)
    N = _smooth_normals(P, I)
    # Soft skyward hemisphere bias so meadows catch open-sky irradiance smoothly
    N = np.where(N[:, 1:2] < 0.0, -N, N)
    N = N * 0.44 + np.array([[0.0, 0.90, 0.0]], dtype=np.float32)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    sup = np.asarray(tussock_xy, dtype=np.float32)
    rad = float(np.hypot(sup[:, 0], sup[:, 1]).max()) if len(sup) else 0.0
    return GroundProto(name, P, N.astype(np.float32), U, C, I, sup, child_offsets_xz, rad)


def build_grass_hierarchy_prototypes(
    seed: int = 810,
    *,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    height_range: tuple[float, float] = (0.12, 0.34),
    dry_frac: float = 0.68,
) -> tuple[list[GroundProto], list[GroundProto], list[GroundProto]]:
    """Return 3 curvature-adaptive grass tiers:
      - tier0: 6 irregular 40x40 cm families (10 tussocks x 18 blades = 180 blades each)
      - tier1: 4 irregular 20x20 cm subfamilies (3 tussocks x 18 blades = 54 blades each)
      - tier2: 4 compact rooted tillers (1 tussock x 18 blades, r <= 0.04 m)
    """
    tier0: list[GroundProto] = []
    for vi in range(6):
        rng = np.random.default_rng(seed + vi * 73)
        t_xy: list[tuple[float, float]] = []
        # 10 irregular jittered tussocks inside ~40x40 cm organic patch (no visible square tile edges)
        for ti in range(10):
            az = ti * 2.399963 + float(rng.uniform(-0.35, 0.35))
            rr = float(0.21 * math.sqrt((ti + 0.35) / 10.0) * rng.uniform(0.76, 1.08))
            t_xy.append((math.cos(az) * rr, math.sin(az) * rr))
        tier0.append(_build_grass_proto(
            f"GrassT0_{vi}", t_xy, 18, seed + vi * 73 + 7, tint_rgb, height_range, dry_frac,
            child_offsets_xz=((-0.10, -0.10), (0.10, -0.10), (-0.10, 0.10), (0.10, 0.10)),
        ))

    tier1: list[GroundProto] = []
    for vi in range(4):
        rng = np.random.default_rng(seed + 400 + vi * 59)
        t_xy = []
        for ti in range(3):
            az = ti * 2.0944 + float(rng.uniform(-0.35, 0.35))
            rr = float(rng.uniform(0.035, 0.095))
            t_xy.append((math.cos(az) * rr, math.sin(az) * rr))
        tier1.append(_build_grass_proto(
            f"GrassT1_{vi}", t_xy, 18, seed + 400 + vi * 59 + 11, tint_rgb, height_range, dry_frac,
            child_offsets_xz=((-0.05, -0.04), (0.05, -0.04), (0.0, 0.055)),
        ))

    tier2: list[GroundProto] = []
    for vi in range(4):
        tier2.append(_build_grass_proto(
            f"GrassT2_{vi}", [(0.0, 0.0)], 18, seed + 800 + vi * 43, tint_rgb, height_range, dry_frac,
            child_offsets_xz=(),
        ))
    return tier0, tier1, tier2


def build_ground_grass_carpet_variants(
    n_variants: int = 5,
    seed: int = 810,
    *,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    height_range: tuple[float, float] = (0.14, 0.42),
    spread_m: float = 1.05,
    dry_frac: float = 0.58,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return lush multi-tussock grass carpet prototypes `(P, N, U, C, I)` (delegates to tier0 geometry)."""
    del spread_m
    t0, _, _ = build_grass_hierarchy_prototypes(seed=seed, tint_rgb=tint_rgb, height_range=height_range, dry_frac=dry_frac)
    out = []
    for vi in range(max(1, int(n_variants))):
        g = t0[vi % len(t0)]
        out.append((g.pos, g.nrm, g.uv, g.col, g.idx))
    return out


def _append_herb_rosette(
    P_l: list,
    U_l: list,
    C_l: list,
    I_l: list,
    v_off: int,
    cx: float,
    cz: float,
    n_leaves: int,
    rng: np.random.Generator,
    tr: float,
    tg: float,
    tb: float,
    h_lo: float,
    h_hi: float,
) -> int:
    """Append one rooted woodland herb rosette of overlapping 4-triangle arched ovate leaves (base Y in [-12..-3] mm)."""
    for li in range(n_leaves):
        az = li * 2.399963 + float(rng.uniform(-0.32, 0.32))
        l_dir_x, l_dir_z = math.cos(az), math.sin(az)
        side_x, side_z = -l_dir_z, l_dir_x
        rad_out = float(rng.uniform(0.0, 0.032))
        llen = float(rng.uniform(0.048, 0.105))
        lwid = llen * float(rng.uniform(0.46, 0.72))
        # Every root base strictly grounded below y=0 (-12..-3 mm)
        y_base = float(rng.uniform(-0.012, -0.003))
        y_arch = float(rng.uniform(h_lo * 0.42, h_hi * 0.68))
        y_tip = y_arch * float(rng.uniform(0.32, 0.72))
        sh = float(rng.uniform(0.76, 1.22))
        tone = float(rng.random())
        if tone < 0.30:
            col_b = [0.68 * sh * tr, 0.76 * sh * tg, 0.62 * sh * tb, 1.0]
            col_t = [1.06 * sh * tr, 1.12 * sh * tg, 0.88 * sh * tb, 1.0]
        else:
            col_b = [0.58 * sh * tr, 0.72 * sh * tg, 0.62 * sh * tb, 1.0]
            col_t = [0.92 * sh * tr, 1.08 * sh * tg, 0.86 * sh * tb, 1.0]

        bx = cx + l_dir_x * rad_out
        bz = cz + l_dir_z * rad_out
        mx = bx + l_dir_x * (llen * 0.52)
        mz = bz + l_dir_z * (llen * 0.52)
        tx = bx + l_dir_x * llen
        tz = bz + l_dir_z * llen
        # 5-vertex gently convex ground-hugging ovate leaf (soft arch, no rigid paper V crease)
        P_l.extend([
            [bx, y_base, bz],
            [mx - side_x * lwid, y_arch - 0.003, mz - side_z * lwid],
            [mx + side_x * lwid, y_arch - 0.003, mz + side_z * lwid],
            [mx, y_arch, mz],
            [tx, y_tip, tz],
        ])
        U_l.extend([[0.5, 0.0], [0.0, 0.52], [1.0, 0.52], [0.5, 0.52], [0.5, 1.0]])
        c_mid = [0.5 * (col_b[k] + col_t[k]) for k in range(3)] + [1.0]
        C_l.extend([col_b, col_t, col_t, c_mid, col_t])
        # All 4 outward +Y triangles per leaf
        I_l.extend([
            v_off + 0, v_off + 3, v_off + 1,
            v_off + 0, v_off + 2, v_off + 3,
            v_off + 1, v_off + 3, v_off + 4,
            v_off + 3, v_off + 2, v_off + 4,
        ])
        v_off += 5
    return v_off


def _build_herb_proto(
    name: str,
    rosette_xy: list[tuple[float, float]],
    leaves_per_rosette: int,
    seed: int,
    tint_rgb: tuple[float, float, float],
    height_range: tuple[float, float],
    child_offsets_xz: tuple[tuple[float, float], ...],
) -> GroundProto:
    rng = np.random.default_rng(seed)
    tr, tg, tb = float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2])
    h_lo, h_hi = float(height_range[0]), float(height_range[1])
    P_l, U_l, C_l, I_l = [], [], [], []
    v_off = 0
    for cx, cz in rosette_xy:
        v_off = _append_herb_rosette(
            P_l, U_l, C_l, I_l, v_off, cx, cz, leaves_per_rosette, rng, tr, tg, tb, h_lo, h_hi,
        )
    P = np.asarray(P_l, dtype=np.float32)
    U = np.asarray(U_l, dtype=np.float32)
    C = np.asarray(C_l, dtype=np.float32)
    I = np.asarray(I_l, dtype=np.uint32)
    N = _smooth_normals(P, I)
    N = np.where(N[:, 1:2] < 0.0, -N, N)
    N = N * 0.42 + np.array([[0.0, 0.90, 0.0]], dtype=np.float32)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    sup = np.asarray(rosette_xy, dtype=np.float32)
    rad = float(np.hypot(sup[:, 0], sup[:, 1]).max()) if len(sup) else 0.0
    return GroundProto(name, P, N.astype(np.float32), U, C, I, sup, child_offsets_xz, rad)


def build_herb_hierarchy_prototypes(
    seed: int = 850,
    *,
    tint_rgb: tuple[float, float, float] = (0.76, 0.90, 0.56),
    height_range: tuple[float, float] = (0.04, 0.14),
) -> tuple[list[GroundProto], list[GroundProto]]:
    """Return 2 curvature-adaptive creeping herb tiers:
      - tier0: 4 variants (~36x36 cm, 4 rooted stolon rosettes x 12 leaves = 48 leaves)
      - tier1: 4 variants (compact single rooted rosette, 14 leaves)
    """
    tier0: list[GroundProto] = []
    for vi in range(4):
        rng = np.random.default_rng(seed + vi * 67)
        r_xy = []
        for ri in range(4):
            az = ri * (0.5 * math.pi) + float(rng.uniform(-0.35, 0.35))
            rr = float(rng.uniform(0.08, 0.17))
            r_xy.append((math.cos(az) * rr, math.sin(az) * rr))
        tier0.append(_build_herb_proto(
            f"HerbT0_{vi}", r_xy, 12, seed + vi * 67 + 5, tint_rgb, height_range,
            child_offsets_xz=tuple(r_xy),
        ))

    tier1: list[GroundProto] = []
    for vi in range(4):
        tier1.append(_build_herb_proto(
            f"HerbT1_{vi}", [(0.0, 0.0)], 14, seed + 500 + vi * 47, tint_rgb, height_range,
            child_offsets_xz=(),
        ))
    return tier0, tier1


def build_creeping_groundcover_mat_variants(
    n_variants: int = 5,
    seed: int = 850,
    *,
    tint_rgb: tuple[float, float, float] = (0.76, 0.90, 0.56),
    height_range: tuple[float, float] = (0.03, 0.13),
    spread_m: float = 1.05,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return lush creeping herb mat prototypes `(P, N, U, C, I)` (delegates to tier0 geometry)."""
    del spread_m
    t0, _ = build_herb_hierarchy_prototypes(seed=seed, tint_rgb=tint_rgb, height_range=height_range)
    out = []
    for vi in range(max(1, int(n_variants))):
        h = t0[vi % len(t0)]
        out.append((h.pos, h.nrm, h.uv, h.col, h.idx))
    return out


def build_fallen_needle_duff_variants(
    n_variants: int = 4,
    seed: int = 845,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 4 compact 46 cm clusters of 40 physical 3D fallen pine needles (warm ochre/cinnamon/umber)."""
    variants = []
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 83)
        P_l, U_l, C_l, I_l = [], [], [], []
        v_off = 0
        for _ in range(40):
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(0.23 * math.sqrt(rng.uniform(0.0, 1.0)))
            ox = math.cos(az) * dist
            oz = math.sin(az) * dist
            n_az = float(rng.uniform(0.0, 2.0 * math.pi))
            dx, dz = math.cos(n_az), math.sin(n_az)
            sx, sz = -dz, dx
            ln = float(rng.uniform(0.16, 0.28))
            hw = float(rng.uniform(0.0018, 0.0028))
            y0 = float(rng.uniform(0.002, 0.012))
            y1 = float(rng.uniform(0.005, 0.022))
            y2 = float(rng.uniform(0.003, 0.018))
            rp = float(rng.random())
            sh = float(rng.uniform(0.80, 1.24))
            if rp < 0.42:
                col_n = [0.28 * sh, 0.19 * sh, 0.095 * sh, 1.0]
            elif rp < 0.78:
                col_n = [0.18 * sh, 0.10 * sh, 0.044 * sh, 1.0]
            else:
                col_n = [0.095 * sh, 0.052 * sh, 0.025 * sh, 1.0]
            col_tip = [min(1.0, col_n[0] * 1.14), min(1.0, col_n[1] * 1.10), min(1.0, col_n[2] * 1.06), 1.0]
            # 2-segment slightly bowed 3D fallen needle (outward +Y winding)
            cx_m = ox + dx * (ln * 0.5)
            cz_m = oz + dz * (ln * 0.5)
            P_l.extend([
                [ox - sx * hw, y0, oz - sz * hw],
                [ox + sx * hw, y0, oz + sz * hw],
                [cx_m + sx * hw * 0.75, y1, cz_m + sz * hw * 0.75],
                [cx_m - sx * hw * 0.75, y1, cz_m - sz * hw * 0.75],
                [ox + dx * ln, y2, oz + dz * ln],
            ])
            U_l.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5], [0.5, 1.0]])
            C_l.extend([col_n, col_n, col_n, col_n, col_tip])
            I_l.extend([v_off + 0, v_off + 1, v_off + 3, v_off + 1, v_off + 2, v_off + 3, v_off + 3, v_off + 2, v_off + 4])
            v_off += 5
        P = np.asarray(P_l, dtype=np.float32)
        U = np.asarray(U_l, dtype=np.float32)
        C = np.asarray(C_l, dtype=np.float32)
        I = np.asarray(I_l, dtype=np.uint32)
        N = _smooth_normals(P, I)
        N = np.where(N[:, 1:2] < 0.0, -N, N)
        N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
        variants.append((P, N.astype(np.float32), U, C, I))
    return variants


def _sweep_branch_tube(
    pts: np.ndarray,
    rads: np.ndarray,
    n_sides: int,
    col_lo: tuple[float, float, float],
    col_hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep a right-handed outward-wound capped branch tube with welded seam normals."""
    k = len(pts)
    P, U, C, I = [], [], [], []
    s_acc = 0.0
    for i in range(k):
        t = i / float(max(k - 1, 1))
        if i > 0:
            s_acc += float(np.linalg.norm(pts[i] - pts[i - 1]))
        if i == 0:
            fwd = pts[1] - pts[0]
        elif i == k - 1:
            fwd = pts[-1] - pts[-2]
        else:
            fwd = pts[i + 1] - pts[i - 1]
        fl = max(float(np.linalg.norm(fwd)), 1e-5)
        fwd = fwd / fl
        ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(float(fwd[1])) < 0.9 else np.array([0.0, 0.0, 1.0], np.float32)
        u_vec = np.cross(fwd, ref)
        u_vec /= max(float(np.linalg.norm(u_vec)), 1e-5)
        v_vec = np.cross(fwd, u_vec)
        v_vec /= max(float(np.linalg.norm(v_vec)), 1e-5)
        r = float(rads[i])
        col_b = [
            col_lo[0] + (col_hi[0] - col_lo[0]) * t,
            col_lo[1] + (col_hi[1] - col_lo[1]) * t,
            col_lo[2] + (col_hi[2] - col_lo[2]) * t,
        ]
        for j in range(n_sides + 1):
            a = (j / float(n_sides)) * 2.0 * math.pi
            d = u_vec * math.cos(a) + v_vec * math.sin(a)
            # Subtle organic mossy top tint on upward-facing deadwood bark
            moss_f = max(0.0, float(d[1]) - 0.35) * 0.42
            col = [
                col_b[0] * (1.0 - moss_f) + 0.16 * moss_f,
                col_b[1] * (1.0 - moss_f) + 0.25 * moss_f,
                col_b[2] * (1.0 - moss_f) + 0.10 * moss_f,
                1.0,
            ]
            P.append((pts[i] + d * r).tolist())
            U.append([j / float(n_sides), s_acc * 1.4])
            C.append(col)
    cols = n_sides + 1
    for i in range(k - 1):
        for j in range(n_sides):
            a, b = i * cols + j, i * cols + j + 1
            c, d = (i + 1) * cols + j, (i + 1) * cols + j + 1
            I.extend([a, b, c, b, d, c])
    # Capped fractured ends
    c0 = len(P)
    P.append(pts[0].tolist()); U.append([0.5, 0.5]); C.append([0.48, 0.36, 0.24, 1.0])
    c1 = len(P)
    P.append(pts[-1].tolist()); U.append([0.5, 0.5]); C.append([0.44, 0.32, 0.20, 1.0])
    for j in range(n_sides):
        I.extend([c0, j + 1, j])
        b1 = (k - 1) * cols + j
        I.extend([c1, b1, b1 + 1])
    Pa = np.asarray(P, np.float32)
    Ia = np.asarray(I, np.uint32)
    Na = _smooth_normals(Pa, Ia)
    n_body = k * cols
    N_g = Na[:n_body].reshape(k, cols, 3)
    sn = N_g[:, 0, :] + N_g[:, n_sides, :]
    sn_l = np.linalg.norm(sn, axis=-1, keepdims=True)
    sn = np.where(sn_l > 1e-7, sn / np.maximum(sn_l, 1e-7), N_g[:, 0, :])
    N_g[:, 0, :] = sn
    N_g[:, n_sides, :] = sn
    Na[:n_body] = N_g.reshape(-1, 3)
    return Pa, Na.astype(np.float32), np.asarray(U, np.float32), np.asarray(C, np.float32), Ia


def build_fallen_deadwood_variants(
    n_variants: int = 4,
    seed: int = 820,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 4 gnarled, crooked 12-station fallen branch prototypes with knot bulges & forks."""
    variants = []
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 61)
        length = float(rng.uniform(0.55, 1.35))
        r0 = float(rng.uniform(0.020, 0.046))
        k = 12
        ts = np.linspace(-0.5, 0.5, k, dtype=np.float32)
        ph1 = float(rng.uniform(0.0, 6.28))
        ph2 = float(rng.uniform(0.0, 6.28))
        # Gnarled multi-harmonic lateral bow + vertical arch touching down near ends
        z_curve = (
            float(rng.uniform(-0.18, 0.18)) * length * (0.25 - ts * ts)
            + float(rng.uniform(0.045, 0.095)) * length * np.sin(ts * 6.8 + ph1)
            + float(rng.uniform(0.016, 0.032)) * length * np.cos(ts * 13.5 + ph2)
        )
        y_arch = float(rng.uniform(0.012, 0.036)) * np.sin((ts + 0.5) * math.pi)
        knot_pos = float(rng.uniform(-0.22, 0.22))
        knot_bulge = 1.0 + 0.28 * np.exp(-((ts - knot_pos) / 0.085) ** 2)
        rads = (r0 * (1.0 - 0.68 * (ts + 0.5)) * knot_bulge * (0.94 + 0.08 * np.sin(ts * 19.0 + ph1))).astype(np.float32)
        rads[-1] = max(0.005, float(rads[-1]) * 0.62)
        pts = np.stack([
            ts * length,
            (rads * 0.62 + y_arch).astype(np.float32),
            z_curve.astype(np.float32),
        ], axis=-1).astype(np.float32)
        chunks = [_sweep_branch_tube(pts, rads, 8, (0.56, 0.48, 0.40), (0.80, 0.72, 0.62))]

        # 1-2 crooked forked sub-twigs emerging organically from knot/bend stations
        n_forks = 2 if vi % 2 == 1 else 1
        for fk in range(n_forks):
            i_b = int(np.clip(3 + fk * 4 + int(rng.integers(-1, 2)), 2, k - 3))
            p_base = pts[i_b].copy()
            side_sgn = -1.0 if fk % 2 == 0 else 1.0
            s_dir = np.array([
                float(rng.uniform(-0.25, 0.65)),
                float(rng.uniform(0.10, 0.40)),
                side_sgn * float(rng.uniform(0.58, 0.96)),
            ], np.float32)
            s_dir /= max(float(np.linalg.norm(s_dir)), 1e-4)
            f_len = length * float(rng.uniform(0.24, 0.44))
            f_ts = np.linspace(0.0, 1.0, 5, dtype=np.float32)
            lat_b = np.array([-s_dir[2], 0.0, s_dir[0]], np.float32)
            lat_b /= max(float(np.linalg.norm(lat_b)), 1e-4)
            f_pts = (
                p_base[None, :]
                + s_dir[None, :] * (f_len * f_ts[:, None])
                + lat_b[None, :] * (0.045 * f_len * np.sin(f_ts * math.pi * 1.4)[:, None])
            ).astype(np.float32)
            f_rads = (float(rads[i_b]) * 0.56 * (1.0 - 0.72 * f_ts)).astype(np.float32)
            chunks.append(_sweep_branch_tube(f_pts, f_rads, 6, (0.54, 0.46, 0.38), (0.76, 0.68, 0.58)))
        variants.append(_merge_parts(chunks))
    return variants


def build_ground_pebble_cluster_variants(
    rock_stem: str,
    n_variants: int = 4,
    seed: int = 830,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 4 compact clusters of 4-6 angular cleaved 5-19 cm pebbles (inverse-transpose outward normals)."""
    variants = []
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 89)
        n_stones = int(rng.integers(4, 7))
        chunks = []
        for si in range(n_stones):
            Pr, Nr, Ur, Ir, Cr = build_cleaved_rock_proto(rock_stem, seed + vi * 101 + si * 19)
            sx = float(rng.uniform(0.055, 0.19))
            sy = sx * float(rng.uniform(0.42, 0.76))
            sz = sx * float(rng.uniform(0.72, 1.28))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            ca, sa = math.cos(yaw), math.sin(yaw)
            ox = float(rng.uniform(-0.24, 0.24)) if si > 0 else 0.0
            oz = float(rng.uniform(-0.24, 0.24)) if si > 0 else 0.0
            scale_v = np.array([[sx, sy, sz]], np.float32)
            Ps = Pr * scale_v
            y_min_p = float(Ps[:, 1].min())
            h_p = max(float(Ps[:, 1].max()) - y_min_p, 1e-4)
            Prot = np.empty_like(Ps)
            Prot[:, 0] = Ps[:, 0] * ca - Ps[:, 2] * sa + ox
            Prot[:, 1] = Ps[:, 1] - y_min_p - 0.28 * h_p  # ~72% emerged visibly, ~28% bedded in soil
            Prot[:, 2] = Ps[:, 0] * sa + Ps[:, 2] * ca + oz
            Ns = Nr / scale_v
            Ns /= np.maximum(np.linalg.norm(Ns, axis=-1, keepdims=True), 1e-6)
            Nrot = np.empty_like(Ns)
            Nrot[:, 0] = Ns[:, 0] * ca - Ns[:, 2] * sa
            Nrot[:, 1] = Ns[:, 1]
            Nrot[:, 2] = Ns[:, 0] * sa + Ns[:, 2] * ca
            Nrot /= np.maximum(np.linalg.norm(Nrot, axis=-1, keepdims=True), 1e-6)
            sh = float(rng.uniform(0.78, 1.08))
            Cs = Cr.copy()
            Cs[:, :3] = np.clip(Cs[:, :3] * sh, 0.0, 1.0)
            chunks.append((Prot.astype(np.float32), Nrot.astype(np.float32), Ur.astype(np.float32), Cs, Ir.astype(np.uint32)))
        variants.append(_merge_parts(chunks))
    return variants


def build_fallen_leaf_mound_variants(
    n_variants: int = 4,
    seed: int = 840,
    *,
    is_atlas: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 4 low 3D mounds of 12 individually curled/tilted fallen leaf & litter cards."""
    variants = []
    pal = [
        (0.56, 0.36, 0.22),
        (0.66, 0.44, 0.24),
        (0.48, 0.32, 0.20),
        (0.72, 0.54, 0.28),
    ]
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 53)
        P_l, U_l, C_l, I_l = [], [], [], []
        v_off = 0
        for li in range(12):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(0.28 * math.sqrt(rng.uniform(0.0, 1.0)))
            cx, cz = math.cos(ang) * dist, math.sin(ang) * dist
            cy = float(rng.uniform(0.008, 0.048)) * (1.0 - dist * 1.4)
            llen = float(rng.uniform(0.07, 0.14))
            lwid = llen * float(rng.uniform(0.58, 0.88))
            curl = float(rng.uniform(0.012, 0.032))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            tilt = float(rng.uniform(-0.34, 0.34))
            ca, sa = math.cos(yaw), math.sin(yaw)
            cr_t = pal[(vi + li) % len(pal)]
            sh = float(rng.uniform(0.78, 1.08))
            col = [cr_t[0] * sh, cr_t[1] * sh, cr_t[2] * sh, 1.0] if is_atlas else [sh, sh * 0.96, sh * 0.90, 1.0]
            if is_atlas:
                q = int((vi + li) % 4)
                u0, v0 = (q % 2) * 0.5 + 0.04, (q // 2) * 0.5 + 0.04
                u1, v1 = u0 + 0.42, v0 + 0.42
            else:
                u0 = float(rng.uniform(0.0, 0.72))
                v0 = float(rng.uniform(0.0, 0.72))
                u1, v1 = u0 + 0.24, v0 + 0.24
            local_pts = [
                (-0.5 * lwid, curl, -0.5 * llen),
                (0.0, 0.0, -0.5 * llen),
                (0.5 * lwid, curl, -0.5 * llen),
                (-0.5 * lwid, curl * 1.15, 0.5 * llen),
                (0.0, 0.004, 0.5 * llen),
                (0.5 * lwid, curl * 1.15, 0.5 * llen),
            ]
            local_uvs = [
                (u0, v0), (0.5 * (u0 + u1), v0), (u1, v0),
                (u0, v1), (0.5 * (u0 + u1), v1), (u1, v1),
            ]
            for (lx, ly, lz), (uu, vv) in zip(local_pts, local_uvs):
                rx = lx * ca - lz * sa + cx
                rz = lx * sa + lz * ca + cz
                ry = max(0.003, cy + ly + lz * math.sin(tilt))
                P_l.append([rx, ry, rz])
                U_l.append([uu, vv])
                C_l.append(col)
            I_l.extend([
                v_off + 0, v_off + 3, v_off + 1, v_off + 1, v_off + 3, v_off + 4,
                v_off + 1, v_off + 4, v_off + 2, v_off + 2, v_off + 4, v_off + 5,
            ])
            v_off += 6
        P = np.asarray(P_l, dtype=np.float32)
        U = np.asarray(U_l, dtype=np.float32)
        C = np.asarray(C_l, dtype=np.float32)
        I = np.asarray(I_l, dtype=np.uint32)
        N = _smooth_normals(P, I)
        flip = N[:, 1] < 0.0
        N[flip] = -N[flip]
        variants.append((P, N.astype(np.float32), U, C, I))
    return variants


# ---------------------------------------------------------------------------
# Curvature-Adaptive Minimax Root-Contact Grounding Compiler (<= 4 mm build)
# ---------------------------------------------------------------------------

def _yaw_tilt_quat(up_nrm: np.ndarray, yaw: float) -> list[float]:
    q_y = np.array([0.0, math.sin(0.5 * yaw), 0.0, math.cos(0.5 * yaw)], dtype=np.float64)
    up = np.asarray(up_nrm, dtype=np.float64)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    dot_u = float(np.clip(up[1], -1.0, 1.0))
    if dot_u > 0.99995:
        return [float(q_y[0]), float(q_y[1]), float(q_y[2]), float(q_y[3])]
    if dot_u < -0.99995:
        return [1.0, 0.0, 0.0, 0.0]
    axis = np.array([up[2], 0.0, -up[0]], dtype=np.float64)
    al = float(np.linalg.norm(axis))
    if al < 1e-8:
        return [float(q_y[0]), float(q_y[1]), float(q_y[2]), float(q_y[3])]
    axis /= al
    ang = math.acos(dot_u)
    s_t, c_t = math.sin(0.5 * ang), math.cos(0.5 * ang)
    q_t = np.array([axis[0] * s_t, axis[1] * s_t, axis[2] * s_t, c_t], dtype=np.float64)
    # Hamilton product q_t * q_y (apply yaw around +Y, then tilt +Y to terrain plane normal)
    q = np.array([
        q_t[3] * q_y[0] + q_t[0] * q_y[3] + q_t[1] * q_y[2] - q_t[2] * q_y[1],
        q_t[3] * q_y[1] - q_t[0] * q_y[2] + q_t[1] * q_y[3] + q_t[2] * q_y[0],
        q_t[3] * q_y[2] + q_t[0] * q_y[1] - q_t[1] * q_y[0] + q_t[2] * q_y[3],
        q_t[3] * q_y[3] - q_t[0] * q_y[0] - q_t[1] * q_y[1] - q_t[2] * q_y[2],
    ], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def fit_minimax_support_pose(
    support_xz: np.ndarray,
    x: float,
    z: float,
    yaw: float,
    scale: float,
    H_hi: np.ndarray,
    extent_m: float,
    sample_batch_fn: Callable[[np.ndarray, float, np.ndarray, np.ndarray], np.ndarray],
) -> tuple[list[float], list[float], float]:
    """Fit rigid pose minimizing max(|err|) across all rotated support points against exact H_hi triangles."""
    sup = np.asarray(support_xz, dtype=np.float64)
    ca, sa = math.cos(yaw), math.sin(yaw)
    # Match glTF Y-up rotation quaternion (0, sin(yaw/2), 0, cos(yaw/2)):
    # x' = x*cos(yaw) + z*sin(yaw), z' = -x*sin(yaw) + z*cos(yaw)
    lx = sup[:, 0] * scale
    lz = sup[:, 1] * scale
    wx = x + lx * ca + lz * sa
    wz = z - lx * sa + lz * ca
    wy_terr = np.asarray(sample_batch_fn(H_hi, extent_m, wx, wz), dtype=np.float64)

    if len(sup) < 3:
        yc = float(wy_terr.mean())
        y_err = float(np.max(np.abs(wy_terr - yc))) if len(wy_terr) else 0.0
        return [float(x), yc, float(z)], _yaw_tilt_quat(np.array([0.0, 1.0, 0.0]), yaw), y_err

    # Least-squares plane y = a*dx + b*dz + c centered at (x, z), then exact minimax Y-shift
    dx = wx - x
    dz = wz - z
    A = np.column_stack([dx, dz, np.ones(len(dx), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, wy_terr, rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    n_vec = np.array([-a, 1.0, -b], dtype=np.float64)
    n_vec /= max(float(np.linalg.norm(n_vec)), 1e-8)
    q = _yaw_tilt_quat(n_vec, yaw)
    # Evaluate exact rotated support heights under quaternion q (so err reflects final serialized transform)
    qx, qy, qz, qw = q
    v_loc = np.column_stack([lx, np.zeros(len(lx), dtype=np.float64), lz])
    q_xyz = np.array([qx, qy, qz], dtype=np.float64)[None, :]
    uv = np.cross(q_xyz, v_loc)
    uuv = np.cross(q_xyz, uv)
    v_rot = v_loc + 2.0 * (qw * uv + uuv)
    wy_at_rot = np.asarray(sample_batch_fn(H_hi, extent_m, x + v_rot[:, 0], z + v_rot[:, 2]), dtype=np.float64)
    res = wy_at_rot - v_rot[:, 1]
    y_minimax = 0.5 * (float(res.min()) + float(res.max()))
    max_err = float(np.max(np.abs(res - y_minimax)))
    return [float(x), float(y_minimax), float(z)], q, max_err


def compile_adaptive_ground_placement(
    tier_protos: list[list[GroundProto]],
    tier_proto_bases: list[int],
    x: float,
    z: float,
    yaw: float,
    scale: float,
    H_hi: np.ndarray,
    extent_m: float,
    sample_batch_fn: Callable[[np.ndarray, float, np.ndarray, np.ndarray], np.ndarray],
    rng: np.random.Generator,
    *,
    max_err_m: float = 0.004,
) -> list[tuple[int, int, list[float], list[float], float, float]]:
    """Recursively fit & split a groundcover family until every root sits within ``max_err_m`` (4 mm).

    Returns list of ``(tier_idx, proto_glb_idx, pos_xyz, quat_xyzw, scale, max_abs_err_m)``.
    """
    out: list[tuple[int, int, list[float], list[float], float, float]] = []
    half_lim = 0.49 * extent_m

    def _visit(tier: int, px: float, pz: float, pyaw: float) -> None:
        if abs(px) > half_lim or abs(pz) > half_lim:
            return
        variants = tier_protos[tier]
        vi = int(rng.integers(0, len(variants)))
        gp = variants[vi]
        pos, quat, err = fit_minimax_support_pose(
            gp.support_xz, px, pz, pyaw, scale, H_hi, extent_m, sample_batch_fn,
        )
        if err <= max_err_m or tier + 1 >= len(tier_protos) or not gp.child_offsets_xz:
            # Final single-root tier always guarantees exact vertex seating (err == 0.0 m)
            if tier + 1 >= len(tier_protos) and len(gp.support_xz) == 1:
                err = 0.0
            out.append((tier, tier_proto_bases[tier] + vi, pos, quat, scale, err))
            return
        ca, sa = math.cos(pyaw), math.sin(pyaw)
        for ox, oz in gp.child_offsets_xz:
            cx = px + (ox * ca + oz * sa) * scale
            cz = pz + (-ox * sa + oz * ca) * scale
            _visit(tier + 1, cx, cz, pyaw + float(rng.uniform(-0.6, 0.6)))

    _visit(0, x, z, yaw)
    return out


def build_3d_fallen_leaf_carpet_variants(
    n_variants: int = 4,
    seed: int = 860,
    patch_radius_m: float = 0.52,
    n_leaves_per_patch: int = 28,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build 3D curved, twisted, overlapping fallen broadleaf & bark-flake patches (`pos, nrm, uv, col, idx`).

    Reuses `mat_terrain` (or bark/leaf material) with zero extra image MB to break up flat 2D forest-floor litter!
    """
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    # Rich natural woodland decay tones: damp dark umber, weathered oak chestnut, muted russet & olive-brown
    palette = np.array([
        [0.42, 0.30, 0.18],
        [0.58, 0.38, 0.20],
        [0.72, 0.48, 0.24],
        [0.84, 0.58, 0.28],
        [0.52, 0.44, 0.24],
        [0.34, 0.25, 0.16],
    ], dtype=np.float32)
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 37)
        P_l, U_l, C_l, I_l = [], [], [], []
        v_off = 0
        for li in range(n_leaves_per_patch):
            # Clumped distribution inside patch disc
            rr = patch_radius_m * (float(rng.random()) ** 0.62)
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            cx, cz = rr * math.cos(az), rr * math.sin(az)
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            ca, sa = math.cos(yaw), math.sin(yaw)
            llen = float(rng.uniform(0.055, 0.125))
            lwid = llen * float(rng.uniform(0.42, 0.78))
            curl_h = float(rng.uniform(0.008, 0.026))
            y0 = 0.004 + float(rng.uniform(0.0, 0.016))
            # 6-vertex curled diamond/ovate 3D fallen leaf (4 tris, curled edges catching raking sun!)
            base_c = palette[int(rng.integers(0, len(palette)))] * float(rng.uniform(0.80, 1.18))
            u0, v0 = float(rng.uniform(0.0, 0.85)), float(rng.uniform(0.0, 0.85))
            loc = [
                (-0.50 * llen, curl_h * 0.85,  0.00 * lwid, u0,        v0 + 0.06),  # stem tip curled up
                (-0.10 * llen, curl_h * 0.25, -0.50 * lwid, u0 + 0.05, v0),         # left lobe curled
                (-0.10 * llen, 0.00,           0.00 * lwid, u0 + 0.05, v0 + 0.06),  # center midrib resting
                (-0.10 * llen, curl_h * 0.30,  0.50 * lwid, u0 + 0.05, v0 + 0.12),  # right lobe curled
                ( 0.22 * llen, curl_h * 0.45, -0.34 * lwid, u0 + 0.10, v0 + 0.02),  # upper left
                ( 0.22 * llen, curl_h * 0.48,  0.34 * lwid, u0 + 0.10, v0 + 0.10),  # upper right
                ( 0.52 * llen, curl_h * 1.05,  0.00 * lwid, u0 + 0.14, v0 + 0.06),  # apex curled up
            ]
            for lx, ly, lz, uu, vv in loc:
                wx = cx + lx * ca - lz * sa
                wz = cz + lx * sa + lz * ca
                P_l.append([wx, y0 + ly, wz])
                U_l.append([uu, vv])
                # Slight rim highlight on curled edges, darker center contact AO
                sh = 0.78 + 0.34 * (ly / max(curl_h, 1e-4))
                C_l.append([float(np.clip(base_c[0] * sh, 0.12, 1.08)), float(np.clip(base_c[1] * sh, 0.10, 1.04)), float(np.clip(base_c[2] * sh, 0.08, 0.98)), 1.0])
            I_l.extend([
                v_off + 0, v_off + 2, v_off + 1,
                v_off + 0, v_off + 3, v_off + 2,
                v_off + 1, v_off + 2, v_off + 4,
                v_off + 2, v_off + 5, v_off + 4,
                v_off + 2, v_off + 3, v_off + 5,
                v_off + 4, v_off + 5, v_off + 6,
            ])
            v_off += 7
        P = np.asarray(P_l, np.float32)
        I = np.asarray(I_l, np.uint32)
        N = _smooth_normals(P, I)
        out.append((P, N, np.asarray(U_l, np.float32), np.asarray(C_l, np.float32), I))
    return out


def build_3d_moss_cushion_variants(
    n_variants: int = 4,
    seed: int = 870,
    radius_m: float = 0.42,
    height_m: float = 0.14,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build plush, organic 3D hemispherical bryophyte moss pillow cushions (`pos, nrm, uv, col, idx`).

    Designed to hug tree root collars, nurse logs, and moist riparian boulders in PNW, Yosemite, and Tropical biomes.
    """
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 53)
        ph = rng.uniform(0.0, 6.283, 6).astype(np.float32)
        nr, ns = 5, 14
        P_l, U_l, C_l, I_l = [], [], [], []
        # Center apex vertex
        P_l.append([0.0, height_m * float(rng.uniform(0.88, 1.15)), 0.0])
        U_l.append([0.5, 0.5])
        C_l.append([0.62, 0.78, 0.34, 1.0])
        for ri in range(1, nr + 1):
            fr = ri / float(nr)
            dome_y = height_m * math.cos(fr * math.pi * 0.52) - (0.025 if ri == nr else 0.0)
            for si in range(ns):
                a = (si / float(ns)) * 2.0 * math.pi
                lobe = 1.0 + 0.24 * math.sin(a * 3.0 + ph[0]) + 0.14 * math.cos(a * 5.0 + ph[1])
                rad = radius_m * fr * lobe
                px, pz = rad * math.cos(a), rad * math.sin(a)
                bump = 0.028 * math.sin(px * 11.0 + ph[2]) * math.cos(pz * 11.0 + ph[3]) * (1.0 - fr * 0.6)
                py = dome_y + bump
                P_l.append([px, py, pz])
                U_l.append([0.5 + px / (radius_m * 1.4), 0.5 + pz / (radius_m * 1.4)])
                # Rich deep emerald-olive moss pillow shading (darker tucked edge, luminous sunlit chartreuse crown)
                top_f = max(0.0, 1.0 - fr * 0.75)
                C_l.append([
                    0.34 + 0.28 * top_f + 0.06 * math.sin(a * 4.0 + ph[4]),
                    0.48 + 0.32 * top_f + 0.06 * math.cos(a * 3.0 + ph[5]),
                    0.20 + 0.14 * top_f,
                    1.0,
                ])
        # Center fan (upward +Y winding)
        for si in range(ns):
            sn = (si + 1) % ns
            I_l.extend([0, 1 + sn, 1 + si])
        for ri in range(1, nr):
            b0 = 1 + (ri - 1) * ns
            b1 = 1 + ri * ns
            for si in range(ns):
                sn = (si + 1) % ns
                I_l.extend([b0 + si, b0 + sn, b1 + sn, b0 + si, b1 + sn, b1 + si])
        P = np.asarray(P_l, np.float32)
        I = np.asarray(I_l, np.uint32)
        N = _smooth_normals(P, I)
        out.append((P, N, np.asarray(U_l, np.float32), np.asarray(C_l, np.float32), I))
    return out
