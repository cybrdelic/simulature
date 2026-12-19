"""Biophysical 3D Ground Cover & Forest-Floor Micro-Clutter Prototypes (Real-UV, Zero-Texture-Overhead).

Synthesizes lightweight hardware-instanced 3D micro-geometry reusing active GLB PBR materials:
  1. `build_ground_grass_carpet_variants`  — Low arched sedge/wood-rush/steppe grass carpet patches
  2. `build_fallen_deadwood_variants`      — Curved tapering fallen twigs, bark slabs & forked branches
  3. `build_ground_pebble_cluster_variants`— Compact clusters of 3-5 cleaved/tumbled scree & creek pebbles
  4. `build_fallen_leaf_mound_variants`    — Low 3D mounds of curled/tilted fallen leaves & debris cards
"""
from __future__ import annotations

import math

import numpy as np

from simulature.terrain.rockfall import build_cleaved_rock_proto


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


def build_ground_grass_carpet_variants(
    n_variants: int = 5,
    seed: int = 810,
    *,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    height_range: tuple[float, float] = (0.14, 0.42),
    spread_m: float = 1.05,
    dry_frac: float = 0.58,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 5 dense multi-tuft ground-cover grass/steppe carpet prototypes `(P, N, U, C, I)`."""
    variants = []
    tr, tg, tb = float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2])
    h_lo, h_hi = float(height_range[0]), float(height_range[1])
    d_fr = float(np.clip(dry_frac, 0.0, 1.0))

    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 73)
        n_blades = int(rng.integers(150, 177))
        n_tufts = 20
        tuft_xy = []
        for ti in range(n_tufts):
            t_az = float(rng.uniform(0.0, 2.0 * math.pi))
            t_r = float(spread_m * math.sqrt(rng.uniform(0.0, 1.0)))
            tuft_xy.append((math.cos(t_az) * t_r, math.sin(t_az) * t_r))

        P_l, U_l, C_l, I_l = [], [], [], []
        v_off = 0
        for bi in range(n_blades):
            tx_c, tz_c = tuft_xy[bi % n_tufts]
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(0.0, 0.14))
            bx, bz = tx_c + math.cos(az) * rad, tz_c + math.sin(az) * rad
            lean_az = az + float(rng.uniform(-0.85, 0.85))
            ca, sa = math.cos(lean_az), math.sin(lean_az)
            sx, sz = -sa, ca
            bh = float(rng.uniform(h_lo, h_hi))
            bend = bh * float(rng.uniform(0.30, 0.92))
            # Slender 5.6..9.2 mm full blade width (half-width 2.8..4.6 mm)
            bw0 = float(rng.uniform(0.0028, 0.0046))
            shade = float(rng.uniform(0.76, 1.08))
            r_col = float(rng.random())
            if r_col < d_fr:
                # Warm golden dry straw vs sun-bleached oat
                oat_m = float(rng.uniform(0.0, 1.0))
                br = 1.28 * (1.0 - oat_m) + 1.22 * oat_m
                bg = 0.98 * (1.0 - oat_m) + 1.06 * oat_m
                bb = 0.46 * (1.0 - oat_m) + 0.64 * oat_m
            else:
                br, bg, bb = tr, tg, tb

            # 3 segments (4 rows) curved arch grounded -2.5 cm below y=0 to pointed tapered tip
            for si in range(4):
                t = si / 3.0
                reach = bend * (t ** 1.55)
                yy = max(-0.025, bh * (t - 0.30 * (t ** 2.4)) - 0.025)
                w = bw0 * (1.0 - 0.88 * (t ** 1.25))
                cx, cz = bx + ca * reach, bz + sa * reach
                ao = 0.50 + 0.56 * t
                col = [min(1.24, shade * ao * br), min(1.18, shade * ao * bg), min(1.08, shade * ao * bb), 1.0]
                P_l.append([cx - sx * w, yy, cz - sz * w])
                P_l.append([cx + sx * w, yy, cz + sz * w])
                U_l.append([0.08, 0.05 + 0.90 * t])
                U_l.append([0.92, 0.05 + 0.90 * t])
                C_l.append(col)
                C_l.append(col)
            for si in range(3):
                a = v_off + si * 2
                I_l.extend([a, a + 1, a + 3, a, a + 3, a + 2])
            v_off += 8

        P = np.asarray(P_l, dtype=np.float32)
        U = np.asarray(U_l, dtype=np.float32)
        C = np.asarray(C_l, dtype=np.float32)
        I = np.asarray(I_l, dtype=np.uint32)
        N = _smooth_normals(P, I)
        # Bias normals upward so low meadow grass catches soft hemisphere skylight naturally
        N = N * 0.48 + np.array([[0.0, 0.88, 0.0]], dtype=np.float32)
        N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
        variants.append((P, N.astype(np.float32), U, C, I))
    return variants


def build_creeping_groundcover_mat_variants(
    n_variants: int = 5,
    seed: int = 850,
    *,
    tint_rgb: tuple[float, float, float] = (0.76, 0.90, 0.56),
    height_range: tuple[float, float] = (0.03, 0.13),
    spread_m: float = 1.05,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 5 grounded dense leafy rosette-cushion creeping herb mat prototypes `(P, N, U, C, I)`."""
    variants = []
    tr, tg, tb = float(tint_rgb[0]), float(tint_rgb[1]), float(tint_rgb[2])
    h_lo, h_hi = float(height_range[0]), float(height_range[1])

    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 67)
        n_rosettes = 16
        n_leaves_per = 12
        P_l, U_l, C_l, I_l = [], [], [], []
        v_off = 0
        for ri in range(n_rosettes):
            c_az = float(rng.uniform(0.0, 2.0 * math.pi))
            c_r = float(spread_m * 0.88 * math.sqrt(rng.uniform(0.0, 1.0)))
            cx0 = math.cos(c_az) * c_r
            cz0 = math.sin(c_az) * c_r
            r_h = float(rng.uniform(h_lo, h_hi))
            y_base = float(rng.uniform(-0.015, min(0.050, max(-0.008, r_h * 0.48))))
            az_base = float(rng.uniform(0.0, 2.0 * math.pi))
            sh_r = float(rng.uniform(0.84, 1.08))

            for li in range(n_leaves_per):
                # Radiating overlapping spiral rosette leaflets springing from shared grounded center
                ring_f = 0.0 if li < 5 else 1.0
                yaw = az_base + li * 2.399963 + float(rng.uniform(-0.22, 0.22))
                ca, sa = math.cos(yaw), math.sin(yaw)
                llen = float(rng.uniform(0.036, 0.068)) * (0.80 if ring_f == 0.0 else 1.08)
                lwid = float(rng.uniform(0.026, 0.048)) * (0.84 if ring_f == 0.0 else 1.08)
                pitch = float(rng.uniform(0.28, 0.56)) if ring_f == 0.0 else float(rng.uniform(0.02, 0.28))
                cp, sp = math.cos(pitch), math.sin(pitch)
                fwd = np.array([ca * cp, sp, sa * cp], np.float32)
                side = np.array([-sa, 0.0, ca], np.float32)
                up = np.cross(side, fwd)
                up /= max(float(np.linalg.norm(up)), 1e-5)

                # Grounded shared center with gentle downward arch hugging earth (zero floating triangles!)
                p0 = np.array([cx0 + ca * 0.006, y_base - 0.004 * ring_f, cz0 + sa * 0.006], np.float32)
                arch_d = llen * (0.16 + 0.14 * ring_f)
                cup = 0.005
                pm_l = p0 + fwd * (0.46 * llen) - side * (0.5 * lwid) + up * cup - np.array([0.0, 0.28 * arch_d, 0.0], np.float32)
                pm_r = p0 + fwd * (0.46 * llen) + side * (0.5 * lwid) + up * cup - np.array([0.0, 0.28 * arch_d, 0.0], np.float32)
                pm_c = p0 + fwd * (0.50 * llen) - up * (cup * 0.3) - np.array([0.0, 0.32 * arch_d, 0.0], np.float32)
                ptip = p0 + fwd * llen - np.array([0.0, arch_d, 0.0], np.float32)
                if ring_f > 0.5:
                    ptip[1] = min(ptip[1], y_base + 0.008)

                ao_b = 0.52 * sh_r
                ao_m = (0.76 + 0.14 * (1.0 - ring_f)) * sh_r
                ao_t = (0.88 + 0.14 * (1.0 - ring_f)) * sh_r
                c_b = [min(1.14, tr * ao_b), min(1.14, tg * ao_b), min(1.08, tb * ao_b), 1.0]
                c_m = [min(1.18, tr * ao_m), min(1.18, tg * ao_m), min(1.12, tb * ao_m), 1.0]
                c_t = [min(1.22, tr * ao_t), min(1.22, tg * ao_t), min(1.14, tb * ao_t), 1.0]

                P_l.extend([p0.tolist(), pm_l.tolist(), pm_r.tolist(), pm_c.tolist(), ptip.tolist()])
                U_l.extend([[0.5, 0.04], [0.08, 0.48], [0.92, 0.48], [0.5, 0.52], [0.5, 0.96]])
                C_l.extend([c_b, c_m, c_m, c_m, c_t])
                I_l.extend([
                    v_off + 0, v_off + 1, v_off + 3,
                    v_off + 0, v_off + 3, v_off + 2,
                    v_off + 1, v_off + 4, v_off + 3,
                ])
                v_off += 5

        P = np.asarray(P_l, dtype=np.float32)
        U = np.asarray(U_l, dtype=np.float32)
        C = np.asarray(C_l, dtype=np.float32)
        I = np.asarray(I_l, dtype=np.uint32)
        N = _smooth_normals(P, I)
        flip = N[:, 1] < 0.0
        N[flip] = -N[flip]
        N = N * 0.42 + np.array([[0.0, 0.91, 0.0]], dtype=np.float32)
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
    k = len(pts)
    P, U, C, I = [], [], [], []
    s_acc = 0.0
    for i in range(k):
        if i > 0:
            s_acc += float(np.linalg.norm(pts[i] - pts[i - 1]))
        t = i / float(max(k - 1, 1))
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
        v_vec = np.cross(u_vec, fwd)
        r = float(rads[i])
        col = [
            col_lo[0] + (col_hi[0] - col_lo[0]) * t,
            col_lo[1] + (col_hi[1] - col_lo[1]) * t,
            col_lo[2] + (col_hi[2] - col_lo[2]) * t,
            1.0,
        ]
        for j in range(n_sides + 1):
            a = (j / float(n_sides)) * 2.0 * math.pi
            d = u_vec * math.cos(a) + v_vec * math.sin(a)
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
    P.append(pts[-1].tolist()); U.append([0.5, 0.5]); C.append([0.45, 0.34, 0.22, 1.0])
    for j in range(n_sides):
        I.extend([c0, j + 1, j])
        b1 = (k - 1) * cols + j
        I.extend([c1, b1, b1 + 1])
    Pa = np.asarray(P, np.float32)
    Ia = np.asarray(I, np.uint32)
    return Pa, _smooth_normals(Pa, Ia), np.asarray(U, np.float32), np.asarray(C, np.float32), Ia


def build_fallen_deadwood_variants(
    n_variants: int = 4,
    seed: int = 820,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 4 curved tapering fallen branch/twig prototypes lying naturally flat on the ground."""
    variants = []
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 61)
        length = float(rng.uniform(0.45, 1.25))
        r0 = float(rng.uniform(0.018, 0.044))
        k = 7
        ts = np.linspace(-0.5, 0.5, k, dtype=np.float32)
        bow_z = float(rng.uniform(-0.14, 0.14)) * length
        wiggle = float(rng.uniform(0.02, 0.06)) * length
        ph = float(rng.uniform(0.0, 6.28))
        pts = np.stack([
            ts * length,
            np.full(k, r0 * 0.42, np.float32) + 0.012 * np.sin((ts + 0.5) * math.pi),
            bow_z * (0.25 - ts * ts) + wiggle * np.sin(ts * 5.0 + ph),
        ], axis=-1).astype(np.float32)
        rads = (r0 * (1.0 - 0.58 * (ts + 0.5))).astype(np.float32)
        chunks = [_sweep_branch_tube(pts, rads, 6, (0.64, 0.58, 0.50), (0.86, 0.80, 0.72))]
        if vi % 2 == 1:
            # Secondary short forked twig stub
            p_base = pts[k // 2].copy()
            s_dir = np.array([float(rng.uniform(-0.4, 0.6)), float(rng.uniform(0.08, 0.32)), float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 0.9))], np.float32)
            s_dir /= max(float(np.linalg.norm(s_dir)), 1e-4)
            f_len = length * float(rng.uniform(0.28, 0.46))
            f_pts = np.stack([p_base, p_base + s_dir * f_len * 0.55, p_base + s_dir * f_len], axis=0)
            f_rads = np.array([r0 * 0.52, r0 * 0.36, r0 * 0.18], np.float32)
            chunks.append(_sweep_branch_tube(f_pts, f_rads, 5, (0.62, 0.56, 0.48), (0.80, 0.74, 0.66)))
        variants.append(_merge_parts(chunks))
    return variants


def build_ground_pebble_cluster_variants(
    rock_stem: str,
    n_variants: int = 4,
    seed: int = 830,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return 4 compact clusters of 3-5 small 6-20 cm cleaved/tumbled pebbles (real triplanar UVs)."""
    variants = []
    for vi in range(n_variants):
        rng = np.random.default_rng(seed + vi * 89)
        n_stones = int(rng.integers(3, 6))
        chunks = []
        for si in range(n_stones):
            Pr, Nr, Ur, Ir, Cr = build_cleaved_rock_proto(rock_stem, seed + vi * 101 + si * 19)
            sx = float(rng.uniform(0.07, 0.21))
            sy = sx * float(rng.uniform(0.42, 0.72))
            sz = sx * float(rng.uniform(0.75, 1.25))
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            ca, sa = math.cos(yaw), math.sin(yaw)
            ox = float(rng.uniform(-0.22, 0.22)) if si > 0 else 0.0
            oz = float(rng.uniform(-0.22, 0.22)) if si > 0 else 0.0
            Ps = Pr * np.array([[sx, sy, sz]], np.float32)
            Prot = np.empty_like(Ps)
            Prot[:, 0] = Ps[:, 0] * ca - Ps[:, 2] * sa + ox
            Prot[:, 1] = Ps[:, 1] - sy * 0.22  # embedded ~35% into soil
            Prot[:, 2] = Ps[:, 0] * sa + Ps[:, 2] * ca + oz
            Nrot = np.empty_like(Nr)
            Nrot[:, 0] = Nr[:, 0] * ca - Nr[:, 2] * sa
            Nrot[:, 1] = Nr[:, 1]
            Nrot[:, 2] = Nr[:, 0] * sa + Nr[:, 2] * ca
            Nrot /= np.maximum(np.linalg.norm(Nrot, axis=-1, keepdims=True), 1e-6)
            sh = float(rng.uniform(0.78, 1.06))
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
            # 3x2 curved saddle card (4 tris per fallen leaf -> crisp 3D edge catchlight at 0.7 m macro!)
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
        P = np.asarray(P_l, np.float32)
        U = np.asarray(U_l, np.float32)
        C = np.asarray(C_l, np.float32)
        I = np.asarray(I_l, np.uint32)
        N = _smooth_normals(P, I)
        # Ensure leaf-card normals face predominantly skyward (+Y) for soft top-lit shadows
        flip = N[:, 1] < 0.0
        N[flip] = -N[flip]
        variants.append((P, N.astype(np.float32), U, C, I))
    return variants
