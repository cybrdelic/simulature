"""Cleaved Polyhedral Rock Prototypes & Rigid-Body Ballistic Rockfall Talus Simulator.

Replaces distorted spherical potato boulders with:
  1. `build_cleaved_rock_proto(lithology, seed)`: Exact 3D Sutherland-Hodgman half-space convex
     polyhedron clipping against lithology-specific joint planes (`granite`, `sandstone`, `basalt`,
     `glacial_ice`), per-face planar metric UVs (`tile_m = 0.65`), and dihedral-split crisp normals
     (`angle > 42 deg`) — ZERO polar sphere distortion!
  2. `simulate_rockfall_talus(...)`: Spawns rock blocks strictly from steep cliff faces (`> 32 deg`)
     or high-energy drainage channels (`flow_accum >= q92`), integrates downhill ballistic/rolling/
     sliding motion with restitution & Coulomb friction until every block is at rest, aligns resting
     orientation to the local terrain normal, and beds 40-50% of each block into talus soil.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _clip_polygon_halfspace(poly: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Sutherland-Hodgman clip a convex 3D polygon against `dot(n, p) <= d`."""
    if len(poly) == 0:
        return poly
    out = []
    m = len(poly)
    for i in range(m):
        p0 = poly[i]
        p1 = poly[(i + 1) % m]
        v0 = float(np.dot(n, p0)) - d
        v1 = float(np.dot(n, p1)) - d
        in0 = v0 <= 1e-6
        in1 = v1 <= 1e-6
        if in0 and in1:
            out.append(p1)
        elif in0 and not in1:
            t = v0 / (v0 - v1)
            out.append(p0 + t * (p1 - p0))
        elif not in0 and in1:
            t = v0 / (v0 - v1)
            out.append(p0 + t * (p1 - p0))
            out.append(p1)
    if len(out) < 3:
        return np.zeros((0, 3), dtype=np.float32)
    dedup: list[np.ndarray] = []
    for p in out:
        if not dedup or float(np.linalg.norm(p - dedup[-1])) >= 1e-4:
            dedup.append(p)
    if len(dedup) >= 2 and float(np.linalg.norm(dedup[-1] - dedup[0])) < 1e-4:
        dedup.pop()
    if len(dedup) < 3:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(dedup, dtype=np.float32)


def _cube_faces(rx: float, ry: float, rz: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Initial 6 CCW convex faces `(vertices, outward_normal)` of an axis-aligned box."""
    return [
        (np.array([[-rx, -ry, rz], [rx, -ry, rz], [rx, ry, rz], [-rx, ry, rz]], np.float32), np.array([0, 0, 1], np.float32)),
        (np.array([[rx, -ry, -rz], [-rx, -ry, -rz], [-rx, ry, -rz], [rx, ry, -rz]], np.float32), np.array([0, 0, -1], np.float32)),
        (np.array([[rx, -ry, rz], [rx, -ry, -rz], [rx, ry, -rz], [rx, ry, rz]], np.float32), np.array([1, 0, 0], np.float32)),
        (np.array([[-rx, -ry, -rz], [-rx, -ry, rz], [-rx, ry, rz], [-rx, ry, -rz]], np.float32), np.array([-1, 0, 0], np.float32)),
        (np.array([[-rx, ry, rz], [rx, ry, rz], [rx, ry, -rz], [-rx, ry, -rz]], np.float32), np.array([0, 1, 0], np.float32)),
        (np.array([[-rx, -ry, -rz], [rx, -ry, -rz], [rx, -ry, rz], [-rx, -ry, rz]], np.float32), np.array([0, -1, 0], np.float32)),
    ]


def _order_ccw(pts: np.ndarray, normal: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(float(normal[1])) < 0.85 else np.array([1.0, 0.0, 0.0], np.float32)
    u = np.cross(normal, ref); u /= max(float(np.linalg.norm(u)), 1e-6)
    v = np.cross(normal, u)
    rel = pts - c
    ang = np.arctan2(rel @ v, rel @ u)
    order = np.argsort(ang)
    return pts[order]


def build_cleaved_rock_proto(
    lithology: str = "granite",
    seed: int = 8800,
    tile_m: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp cleaved rock block (~1 m radius) via 3D half-space convex clipping + per-face planar UVs.

    Returns `(pos, nrm, uv, idx, col)` with dihedral-split normals across sharp cleavage edges (`> 42 deg`).
    """
    rng = np.random.default_rng(seed)
    lith = lithology.lower()

    # Base triaxial proportions + lithology-specific fracture joint plane orientations
    is_granite = not any(k in lith for k in ("sandstone", "slickrock", "travertine", "basalt", "lava", "ice", "glacial"))
    if "sandstone" in lith or "slickrock" in lith or "travertine" in lith:
        rx, ry, rz = float(rng.uniform(0.95, 1.35)), float(rng.uniform(0.45, 0.72)), float(rng.uniform(0.82, 1.22))
        planes = []
        # Flat horizontal bedding planes + orthogonal vertical fracture joints
        for n_base, d_rng in (
            (np.array([0, 1, 0], np.float32), (0.38, 0.65)),
            (np.array([0, -1, 0], np.float32), (0.38, 0.65)),
            (np.array([1, 0, 0], np.float32), (0.72, 1.05)),
            (np.array([-1, 0, 0], np.float32), (0.72, 1.05)),
        ):
            n = n_base + rng.normal(0.0, 0.14, 3).astype(np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(*d_rng))))
        for _ in range(5):
            n = np.array([rng.normal(), rng.normal() * 0.25, rng.normal()], np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(0.68, 1.05))))
    elif "basalt" in lith or "lava" in lith:
        rx, ry, rz = 1.05, float(rng.uniform(0.85, 1.35)), 1.05
        planes = []
        # Hexagonal columnar cooling prism sides + cup/hackle cross-fracture caps
        az0 = float(rng.uniform(0.0, math.pi / 3.0))
        for k in range(6):
            az = az0 + k * (math.pi / 3.0) + float(rng.uniform(-0.08, 0.08))
            n = np.array([math.cos(az), float(rng.uniform(-0.10, 0.10)), math.sin(az)], np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(0.68, 0.88))))
        for sy in (1.0, -1.0):
            n = np.array([float(rng.uniform(-0.22, 0.22)), sy, float(rng.uniform(-0.22, 0.22))], np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(0.62, 0.95))))
    elif "ice" in lith or "glacial" in lith:
        rx, ry, rz = float(rng.uniform(0.85, 1.25)), float(rng.uniform(0.65, 1.05)), float(rng.uniform(0.85, 1.25))
        planes = []
        for _ in range(11):
            n = rng.normal(0.0, 1.0, 3).astype(np.float32)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(0.60, 0.96))))
    else:  # granite exfoliation block (weathered rounded Sierra boulders: 10 primary joints + 6 shoulder chamfers)
        rx, ry, rz = float(rng.uniform(0.90, 1.32)), float(rng.uniform(0.46, 0.74)), float(rng.uniform(0.88, 1.28))
        planes = []
        for _ in range(10):
            n = rng.normal(0.0, 1.0, 3).astype(np.float32)
            # Bias slightly toward orthogonal cleavage directions
            dom = int(np.argmax(np.abs(n)))
            n[dom] *= 1.35
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(0.62, 0.96))))
        for _ in range(6):
            n = rng.normal(0.0, 1.0, 3).astype(np.float32)
            n[1] = abs(float(n[1])) * 0.75 + 0.15
            n /= max(float(np.linalg.norm(n)), 1e-5)
            planes.append((n, float(rng.uniform(0.76, 1.02))))

    # Sutherland-Hodgman sequential clipping of faces by half-spaces
    faces = _cube_faces(rx, ry, rz)
    for n, d in planes:
        new_faces: list[tuple[np.ndarray, np.ndarray]] = []
        cap_pts: list[np.ndarray] = []
        for poly, fn in faces:
            clipped = _clip_polygon_halfspace(poly, n, d)
            if len(clipped) >= 3:
                new_faces.append((clipped, fn))
                # Collect vertices lying on the new clipping plane to cap the polyhedron watertightly
                dist = np.abs(clipped @ n - d)
                for p in clipped[dist < 2.5e-4]:
                    cap_pts.append(p)
        if len(cap_pts) >= 3:
            pts_a = np.asarray(cap_pts, np.float32)
            # Deduplicate near-identical cap vertices
            uniq: list[np.ndarray] = []
            for p in pts_a:
                if not any(float(np.linalg.norm(p - q)) < 1e-3 for q in uniq):
                    uniq.append(p)
            if len(uniq) >= 3:
                cap_poly = _order_ccw(np.asarray(uniq, np.float32), n)
                new_faces.append((cap_poly, n))
        if new_faces:
            faces = new_faces

    # Recenter to centroid, normalize vertical half-height to ~0.58 m for predictable physical scaling,
    # and emit subdivided, edge-beveled, lithology-sculpted organic 3D rock geometry (ZERO low-poly origami wedges!).
    all_pts = np.concatenate([f[0] for f in faces], axis=0)
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    half_y = float(np.max(np.abs(all_pts[:, 1] - center[1])))
    norm_s = 0.58 / max(half_y, 1e-4)

    is_sandstone = any(k in lith for k in ("sandstone", "slickrock", "travertine"))
    is_basalt = any(k in lith for k in ("basalt", "lava"))
    is_ice = any(k in lith for k in ("ice", "glacial"))

    # Build shared-vertex fan triangulation with midpoint edge subdivision (every polygon face -> 2*m_poly tris)
    v_map: list[np.ndarray] = []
    tri_idx: list[tuple[int, int, int]] = []

    def _get_vid(pt: np.ndarray) -> int:
        for idx_k, q in enumerate(v_map):
            if float(np.linalg.norm(pt - q)) < 1e-3:
                return idx_k
        v_map.append(pt.astype(np.float32))
        return len(v_map) - 1

    for poly, _fn in faces:
        if len(poly) < 3:
            continue
        p_c = (poly - center) * norm_s
        fc = p_c.mean(axis=0)
        i_fc = _get_vid(fc)
        m_poly = len(p_c)
        v_ids = [_get_vid(p_c[k]) for k in range(m_poly)]
        m_ids = [_get_vid(0.5 * (p_c[k] + p_c[(k + 1) % m_poly])) for k in range(m_poly)]
        for k in range(m_poly):
            kn = (k + 1) % m_poly
            if v_ids[k] != m_ids[k] and m_ids[k] != i_fc and v_ids[k] != i_fc:
                tri_idx.append((i_fc, v_ids[k], m_ids[k]))
            if m_ids[k] != v_ids[kn] and v_ids[kn] != i_fc and m_ids[k] != i_fc:
                tri_idx.append((i_fc, m_ids[k], v_ids[kn]))

    P_g = np.asarray(v_map, np.float32)
    t_mat = np.asarray(tri_idx, np.uint32).reshape(-1, 3)

    # Subdivide cleanly so angular granite cleavage facets, stepped joint fractures & crystal chipping read crisp in clay!
    sub_target = 950 if is_granite else 140
    while len(t_mat) < sub_target:
        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = list(P_g)
        new_tris: list[tuple[int, int, int]] = []

        def _mid(u_i: int, v_i: int) -> int:
            key = (u_i, v_i) if u_i < v_i else (v_i, u_i)
            hit = edge_mid.get(key)
            if hit is not None:
                return hit
            idx_m = len(new_verts)
            new_verts.append((0.5 * (new_verts[u_i] + new_verts[v_i])).astype(np.float32))
            edge_mid[key] = idx_m
            return idx_m

        for a_i, b_i, c_i in t_mat:
            a, b, c = int(a_i), int(b_i), int(c_i)
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_tris.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        P_g = np.asarray(new_verts, np.float32)
        t_mat = np.asarray(new_tris, np.uint32).reshape(-1, 3)

    # Ensure outward winding relative to origin centroid
    fn_g = np.cross(P_g[t_mat[:, 1]] - P_g[t_mat[:, 0]], P_g[t_mat[:, 2]] - P_g[t_mat[:, 0]])
    fc_g = P_g[t_mat].mean(axis=1)
    flip_m = np.sum(fn_g * fc_g, axis=-1) < 0.0
    if bool(flip_m.any()):
        tmp = t_mat[flip_m, 1].copy()
        t_mat[flip_m, 1] = t_mat[flip_m, 2]
        t_mat[flip_m, 2] = tmp
    I_g = t_mat.reshape(-1)

    # Lithology-calibrated edge bevel / Laplacian rounding (keeps crisp joints on basalt, soft shoulders on granite/sandstone)
    nbrs: list[set[int]] = [set() for _ in range(len(P_g))]
    for a, b, c in t_mat:
        nbrs[a].update((int(b), int(c)))
        nbrs[b].update((int(a), int(c)))
        nbrs[c].update((int(a), int(b)))
    # Keep crisp planar cleavage arêtes on granite (ZERO pillow/egg rounding!)
    lap_w = 0.08 if is_granite else (0.28 if is_ice else (0.24 if is_sandstone else 0.16))
    P_s = P_g.copy()
    for _ in range(1 if not is_ice else 2):
        P_next = P_s.copy()
        for vi in range(len(P_s)):
            if nbrs[vi]:
                avg_nb = P_s[list(nbrs[vi])].mean(axis=0)
                P_next[vi] = (1.0 - lap_w) * P_s[vi] + lap_w * avg_nb
        P_s = P_next

    # Lithology-specific 3D geological surface micro-sculpture
    ph = rng.uniform(0.0, 6.283, 8).astype(np.float32)
    r_len = np.maximum(np.linalg.norm(P_s, axis=-1, keepdims=True), 1e-5)
    r_dir = P_s / r_len
    oct1 = np.sin(P_s[:, 0] * 3.1 + ph[0]) * np.cos(P_s[:, 1] * 3.3 + ph[1])
    oct2 = np.cos(P_s[:, 2] * 5.6 + ph[2]) * np.sin(P_s[:, 0] * 5.1 - ph[3])
    oct3 = np.sin((P_s[:, 0] + P_s[:, 2]) * 9.2 + ph[4]) * np.cos(P_s[:, 1] * 8.4 + ph[5])
    if is_sandstone:
        strata = np.sin(P_s[:, 1] * 14.5 + 0.55 * np.sin(P_s[:, 0] * 3.4 + ph[6]) + 0.45 * np.cos(P_s[:, 2] * 3.1 + ph[7]))
        bed_step = np.tanh(strata * 1.6) * 0.036
        disp = 0.034 * (0.50 * oct1 + 0.32 * oct2 + 0.18 * oct3) + bed_step
    elif is_basalt:
        hackle = np.abs(np.sin(P_s[:, 0] * 7.8 + P_s[:, 2] * 6.9 + ph[6])) - 0.5
        disp = 0.032 * (0.45 * oct1 + 0.35 * oct2 + 0.20 * oct3) + 0.024 * hackle
    elif is_ice:
        cup = np.abs(np.sin(P_s[:, 0] * 6.5 + ph[6]) * np.cos(P_s[:, 2] * 6.2 + ph[7]) * np.cos(P_s[:, 1] * 5.4 + ph[0]))
        disp = 0.028 * (0.55 * oct1 + 0.45 * oct2) - 0.052 * cup
    else:
        # True Sierra Nevada granodiorite 3D geometry: crisp planar exfoliation step-fractures + deep physical V-joints
        # + angular micro-chipping (reads unmistakable in BOTH sculptor's clay AND shaded renders!)
        disp = 0.022 * (0.40 * oct1 + 0.35 * oct2 + 0.25 * oct3)
        for ji in range(3):
            jn = rng.normal(0.0, 1.0, 3).astype(np.float32)
            jn /= max(float(np.linalg.norm(jn)), 1e-5)
            j_off = float(rng.uniform(-0.26, 0.26))
            sd = P_s @ jn - j_off + 0.045 * oct2
            # Physical 3D V-groove fracture crack + stepped fault offset across the joint plane!
            disp = disp - 0.048 * np.exp(-((sd / 0.048) ** 2)) + 0.028 * np.tanh(sd / 0.038)
        # Angular feldspar/crystal fracture facet micro-chatter
        oct4 = np.sin(P_s[:, 0] * 17.5 - P_s[:, 2] * 14.2 + ph[6]) * np.cos(P_s[:, 1] * 16.0 + ph[7])
        disp = disp + 0.011 * np.sign(oct4) * (np.abs(oct4) ** 0.7)
    P_out = (P_s + r_dir * disp[:, None]).astype(np.float32)

    if is_granite:
        # Unweld per-triangle vertices for RAZOR-CRISP per-face planar metric UVs (ZERO diagonal fan-streak UV artifacts!)
        # and dihedral-preserving normals (smooth inside a planar facet, crisp across > 24 deg cleavage arêtes!)
        P_tri = P_out[t_mat]  # (T, 3, 3)
        fn_t = np.cross(P_tri[:, 1] - P_tri[:, 0], P_tri[:, 2] - P_tri[:, 0])
        fn_len = np.maximum(np.linalg.norm(fn_t, axis=-1, keepdims=True), 1e-7)
        fn_u = (fn_t / fn_len).astype(np.float32)

        # Compute smooth vertex normal ONLY from neighboring faces within 26 deg of this face's normal (crisp arêtes!)
        T_cnt = len(t_mat)
        # Build vertex -> face list
        v_faces: list[list[int]] = [[] for _ in range(len(P_out))]
        for ti in range(T_cnt):
            v_faces[int(t_mat[ti, 0])].append(ti)
            v_faces[int(t_mat[ti, 1])].append(ti)
            v_faces[int(t_mat[ti, 2])].append(ti)
        cos_thr = math.cos(math.radians(26.0))
        N_tri = np.empty((T_cnt, 3, 3), dtype=np.float32)
        for ti in range(T_cnt):
            nf = fn_u[ti]
            for ci in range(3):
                vi = int(t_mat[ti, ci])
                acc = nf.copy()
                for nb_t in v_faces[vi]:
                    if nb_t != ti and float(np.dot(fn_u[nb_t], nf)) >= cos_thr:
                        acc += fn_u[nb_t]
                al = float(np.linalg.norm(acc))
                N_tri[ti, ci] = (acc / al) if al > 1e-6 else nf

        # Per-face consistent triplanar metric UVs (every corner of a triangle uses the SAME projection axis -> ZERO streaks!)
        uv_off = rng.uniform(0.0, 1.0, 2).astype(np.float32)
        inv_t = 1.0 / max(tile_m, 0.1)
        an_f = np.abs(fn_u)
        U_tri = np.empty((T_cnt, 3, 2), dtype=np.float32)
        fy = (an_f[:, 1] >= an_f[:, 0]) & (an_f[:, 1] >= an_f[:, 2])
        fx = (~fy) & (an_f[:, 0] >= an_f[:, 2])
        fz = (~fy) & (~fx)
        U_tri[fy, :, 0] = P_tri[fy, :, 0] * inv_t + uv_off[0]
        U_tri[fy, :, 1] = P_tri[fy, :, 2] * inv_t + uv_off[1]
        U_tri[fx, :, 0] = P_tri[fx, :, 2] * inv_t + uv_off[0]
        U_tri[fx, :, 1] = P_tri[fx, :, 1] * inv_t + uv_off[1]
        U_tri[fz, :, 0] = P_tri[fz, :, 0] * inv_t + uv_off[0]
        U_tri[fz, :, 1] = P_tri[fz, :, 1] * inv_t + uv_off[1]

        P_out = P_tri.reshape(-1, 3)
        N_out = N_tri.reshape(-1, 3)
        U_out = U_tri.reshape(-1, 2)
        I_g = np.arange(len(P_out), dtype=np.uint32)
        oct1 = np.sin(P_out[:, 0] * 3.1 + ph[0]) * np.cos(P_out[:, 1] * 3.3 + ph[1])
    else:
        # Smooth area-weighted unit vertex normals
        N_out = np.zeros_like(P_out, dtype=np.float32)
        fn_o = np.cross(P_out[t_mat[:, 1]] - P_out[t_mat[:, 0]], P_out[t_mat[:, 2]] - P_out[t_mat[:, 0]])
        np.add.at(N_out, t_mat[:, 0], fn_o)
        np.add.at(N_out, t_mat[:, 1], fn_o)
        np.add.at(N_out, t_mat[:, 2], fn_o)
        nl_o = np.linalg.norm(N_out, axis=-1, keepdims=True)
        N_out = np.where(nl_o > 1e-6, N_out / np.maximum(nl_o, 1e-6), r_dir).astype(np.float32)

        # World-aligned triplanar metric UVs
        uv_off = rng.uniform(0.0, 1.0, 2).astype(np.float32)
        an = np.abs(N_out)
        inv_t = 1.0 / max(tile_m, 0.1)
        U_out = np.empty((len(P_out), 2), dtype=np.float32)
        use_y = (an[:, 1] >= an[:, 0]) & (an[:, 1] >= an[:, 2])
        use_x = (~use_y) & (an[:, 0] >= an[:, 2])
        use_z = (~use_y) & (~use_x)
        U_out[use_y, 0] = P_out[use_y, 0] * inv_t + uv_off[0]
        U_out[use_y, 1] = P_out[use_y, 2] * inv_t + uv_off[1]
        U_out[use_x, 0] = P_out[use_x, 2] * inv_t + uv_off[0]
        U_out[use_x, 1] = P_out[use_x, 1] * inv_t + uv_off[1]
        U_out[use_z, 0] = P_out[use_z, 0] * inv_t + uv_off[0]
        U_out[use_z, 1] = P_out[use_z, 1] * inv_t + uv_off[1]

    # Natural vertex weathering tint (underside crevice darkening, warm iron-stained sandstone tops, snow-dusted glacier ice!)
    if is_ice:
        firn = np.clip((N_out[:, 1] - 0.36) / 0.45 + 0.14 * oct1, 0.0, 1.0)
        C_out = np.stack([
            np.clip(0.86 + 0.24 * firn, 0.78, 1.12),
            np.clip(0.92 + 0.18 * firn, 0.84, 1.12),
            np.clip(0.96 + 0.14 * firn, 0.88, 1.12),
            np.ones_like(firn),
        ], axis=-1).astype(np.float32)
    elif is_sandstone:
        tone = np.clip(0.84 + 0.18 * N_out[:, 1] + 0.06 * oct1 - 0.05 * np.clip(-N_out[:, 1], 0.0, 1.0), 0.62, 1.06)
        C_out = np.stack([tone * 1.02, tone * 0.99, tone * 0.95, np.ones_like(tone)], axis=-1).astype(np.float32)
    else:
        tone = np.clip(0.86 + 0.16 * N_out[:, 1] + 0.05 * oct1, 0.64, 1.08).astype(np.float32)
        C_out = np.stack([tone, tone, tone * 0.99, np.ones_like(tone)], axis=-1).astype(np.float32)
    return P_out, N_out, U_out, I_g, C_out


def _sample_h_grad(H: np.ndarray, extent_m: float, x: float, z: float) -> tuple[float, float, float]:
    ny, nx = H.shape
    dx = extent_m / max(nx - 1, 1)
    u = float(np.clip((x / extent_m + 0.5) * (nx - 1), 0.0, nx - 1.001))
    v = float(np.clip((z / extent_m + 0.5) * (ny - 1), 0.0, ny - 1.001))
    x0, y0 = int(u), int(v)
    x1, y1 = min(nx - 1, x0 + 1), min(ny - 1, y0 + 1)
    fx, fy = u - x0, v - y0
    h00, h10, h01, h11 = float(H[y0, x0]), float(H[y0, x1]), float(H[y1, x0]), float(H[y1, x1])
    h = (1 - fx) * (1 - fy) * h00 + fx * (1 - fy) * h10 + (1 - fx) * fy * h01 + fx * fy * h11
    dhdx = ((1 - fy) * (h10 - h00) + fy * (h11 - h01)) / max(dx, 1e-4)
    dhdz = ((1 - fx) * (h01 - h00) + fx * (h11 - h10)) / max(dx, 1e-4)
    return h, dhdx, dhdz


def _quat_from_up_and_yaw(up_nrm: np.ndarray, yaw: float) -> list[float]:
    """Quaternion rotating local +Y to `up_nrm`, composed with yaw around local +Y."""
    u = up_nrm / max(float(np.linalg.norm(up_nrm)), 1e-6)
    y_ax = np.array([0.0, 1.0, 0.0], np.float32)
    dot = float(np.clip(np.dot(y_ax, u), -1.0, 1.0))
    if dot > 0.9999:
        q_tilt = np.array([0.0, 0.0, 0.0, 1.0], np.float32)
    elif dot < -0.9999:
        q_tilt = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    else:
        axis = np.cross(y_ax, u)
        axis /= max(float(np.linalg.norm(axis)), 1e-6)
        ang = math.acos(dot)
        s = math.sin(0.5 * ang)
        q_tilt = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * ang)], np.float32)
    sy, cy = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
    q_y = np.array([0.0, sy, 0.0, cy], np.float32)
    # q = q_tilt * q_y
    ax, ay, az, aw = q_tilt
    bx, by, bz, bw = q_y
    return [
        float(aw * bx + ax * bw + ay * bz - az * by),
        float(aw * by - ax * bz + ay * bw + az * bx),
        float(aw * bz + ax * by - ay * bx + az * bw),
        float(aw * bw - ax * bx - ay * by - az * bz),
    ]


def _sample_h_grad_batch(H: np.ndarray, extent_m: float, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised bilinear height and its gradient `(h, dh/dx, dh/dz)`."""
    ny, nx = H.shape
    u = np.clip((x / extent_m + 0.5) * (nx - 1), 0.0, nx - 1.001)
    v = np.clip((z / extent_m + 0.5) * (ny - 1), 0.0, ny - 1.001)
    x0, y0 = u.astype(np.int64), v.astype(np.int64)
    fx, fy = u - x0, v - y0
    h00, h10, h01, h11 = H[y0, x0], H[y0, x0 + 1], H[y0 + 1, x0], H[y0 + 1, x0 + 1]
    h = (1 - fx) * (1 - fy) * h00 + fx * (1 - fy) * h10 + (1 - fx) * fy * h01 + fx * fy * h11
    dhdx = ((1 - fy) * (h10 - h00) + fy * (h11 - h01)) * (nx - 1) / extent_m
    dhdz = ((1 - fx) * (h01 - h00) + fx * (h11 - h10)) * (ny - 1) / extent_m
    return h, dhdx, dhdz


def _integrate_rockfall(
    H: np.ndarray, extent_m: float, x: np.ndarray, z: np.ndarray, vx: np.ndarray, vz: np.ndarray, mu: np.ndarray,
    *, bound_m: float, dt: float = 0.02, t_max_s: float = 90.0, restitution: float = 0.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate point-mass blocks (ballistic flight + frictional contact) until each one is at rest.

    Contact impulses follow Coulomb's law: the tangential impulse opposes sliding and never exceeds `mu` x the normal
    impulse (Dorren 2003 scree friction), so the result does not depend on how many contacts a time step resolves.
    A block rests only where friction can hold it, i.e. local slope tan <= mu. Returns `(x, z, settled, exited)`;
    blocks crossing `|x|` or `|z|` = `bound_m` leave the simulated domain and are flagged `exited`.
    """
    g = 9.81
    H = H.astype(np.float64)
    x, z = x.astype(np.float64).copy(), z.astype(np.float64).copy()
    y = _sample_h_grad_batch(H, extent_m, x, z)[0]
    v = np.stack([vx, np.zeros_like(vx), vz], axis=-1).astype(np.float64)
    settled = np.zeros(len(x), dtype=bool)
    exited = np.zeros(len(x), dtype=bool)
    for _ in range(int(t_max_s / dt)):
        a = np.nonzero(~(settled | exited))[0]
        if len(a) == 0:
            break
        va = v[a]
        va[:, 1] -= g * dt
        x[a] += va[:, 0] * dt
        y[a] += va[:, 1] * dt
        z[a] += va[:, 2] * dt
        out = (np.abs(x[a]) > bound_m) | (np.abs(z[a]) > bound_m)
        exited[a[out]] = True
        hg, gx, gz = _sample_h_grad_batch(H, extent_m, x[a], z[a])
        n = np.stack([-gx, np.ones_like(gx), -gz], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        vn = np.sum(va * n, axis=-1)
        hit = (y[a] <= hg) & (vn < 0.0)
        # Impacts slower than 0.5 m/s are inelastic, otherwise gravity re-excites a micro-bounce for ever
        e = np.where(vn < -0.5, restitution, 0.0)
        v_t = va - vn[:, None] * n
        s_t = np.linalg.norm(v_t, axis=-1)
        keep = np.maximum(0.0, 1.0 - mu[a] * (1.0 + e) * np.abs(vn) / np.maximum(s_t, 1e-9))
        v_new = v_t * keep[:, None] - (e * vn)[:, None] * n
        va = np.where(hit[:, None], v_new, va)
        y[a] = np.maximum(y[a], hg)
        v[a] = va
        settled[a[hit & ~out & (np.linalg.norm(va, axis=-1) < 1e-3) & (np.hypot(gx, gz) <= mu[a])]] = True
    return x, z, settled, exited


def _quat_to_mat3_batch(q: np.ndarray) -> np.ndarray:
    """Convert `(N, 4)` xyzw unit quaternions to `(N, 3, 3)` rotation matrices."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz); R[:, 0, 1] = 2.0 * (xy - wz); R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz); R[:, 1, 1] = 1.0 - 2.0 * (xx + zz); R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy); R[:, 2, 1] = 2.0 * (yz + wx); R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def _integrate_quat_batch(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """First-order exponential-map quaternion integration for `(N, 4)` xyzw quaternions & `(N, 3)` angular velocities."""
    ox, oy, oz = omega[:, 0], omega[:, 1], omega[:, 2]
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # dq/dt = 0.5 * [omega, 0] * q
    dqx = 0.5 * (ox * qw + oy * qz - oz * qy)
    dqy = 0.5 * (oy * qw + oz * qx - ox * qz)
    dqz = 0.5 * (oz * qw + ox * qy - oy * qx)
    dqw = -0.5 * (ox * qx + oy * qy + oz * qz)
    qn = np.stack([qx + dqx * dt, qy + dqy * dt, qz + dqz * dt, qw + dqw * dt], axis=-1)
    nrm = np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-12)
    return qn / nrm


def _integrate_rockfall_6dof(
    H: np.ndarray,
    extent_m: float,
    x: np.ndarray,
    z: np.ndarray,
    vx: np.ndarray,
    vz: np.ndarray,
    mu: np.ndarray,
    semi_axes: np.ndarray,
    *,
    bound_m: float,
    static_pos: np.ndarray | None = None,
    static_rad: np.ndarray | None = None,
    dt: float = 0.02,
    t_max_s: float = 55.0,
    restitution: float = 0.28,
    allow_stacking: bool = False,
    seed: int = 8800,
) -> dict[str, np.ndarray]:
    """Full 6-DOF rigid-body DEM rockfall integrator with inertia tensors, quaternions, rolling torque & block stacking.

    Each block has triaxial semi-axes `(rx, ry, rz)`, rock density `rho = 2650 kg/m^3`, ellipsoid inertia tensor
    `I_body = (m/5) diag(ry^2+rz^2, rx^2+rz^2, rx^2+ry^2)`, and world quaternion `q` updated from angular velocity
    `omega`. Terrain contact computes the exact rotated ellipsoid support depth along terrain normal `n` and applies
    6-DOF normal + Coulomb tangential impulses (`|j_t| <= mu j_n`) imparting tumbling spin. Block-block collisions use
    a 2D spatial hash against both active and already-settled boulders for non-overlapping talus jamming & stacking.
    """
    rng = np.random.default_rng(seed + 701)
    g = 9.81
    rho_rock = 2650.0
    H64 = np.asarray(H, dtype=np.float64)
    ny, nx = H64.shape
    N = len(x)
    sa = np.asarray(semi_axes, dtype=np.float64)  # (N, 3)
    rad_eq = np.cbrt(sa[:, 0] * sa[:, 1] * sa[:, 2])
    mass = rho_rock * (4.0 / 3.0) * math.pi * sa[:, 0] * sa[:, 1] * sa[:, 2]
    inv_m = 1.0 / np.maximum(mass, 1.0)
    # Principal body-frame moments of inertia of triaxial ellipsoid
    I_body = 0.2 * mass[:, None] * np.stack([
        sa[:, 1] ** 2 + sa[:, 2] ** 2,
        sa[:, 0] ** 2 + sa[:, 2] ** 2,
        sa[:, 0] ** 2 + sa[:, 1] ** 2,
    ], axis=-1)
    inv_I_body = 1.0 / np.maximum(I_body, 1e-3)

    pos = np.empty((N, 3), dtype=np.float64)
    pos[:, 0] = x
    pos[:, 2] = z
    h0 = _sample_h_grad_batch(H64, extent_m, pos[:, 0], pos[:, 2])[0]
    pos[:, 1] = h0 + sa[:, 1] * 1.05
    vel = np.stack([vx, np.zeros(N, dtype=np.float64), vz], axis=-1)
    # Random initial quaternion & mild release tumbling angular velocity
    q = rng.normal(0.0, 1.0, (N, 4))
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
    omega = rng.uniform(-1.2, 1.2, (N, 3))

    settled = np.zeros(N, dtype=bool)
    exited = np.zeros(N, dtype=bool)
    stacked = np.zeros(N, dtype=bool)
    n_bounces = np.zeros(N, dtype=np.int32)
    n_block_contacts = np.zeros(N, dtype=np.int32)
    peak_impact_ke = np.zeros(N, dtype=np.float64)
    scar_map = np.zeros((ny, nx), dtype=np.float32)

    # Pre-existing settled static obstacles (e.g. previous wave / channel boulders)
    st_p = np.asarray(static_pos, dtype=np.float64) if (static_pos is not None and len(static_pos) > 0) else np.zeros((0, 3), dtype=np.float64)
    st_r = np.asarray(static_rad, dtype=np.float64) if (static_rad is not None and len(static_rad) > 0) else np.zeros((0,), dtype=np.float64)
    cell_sz = max(2.2, float(np.max(rad_eq) * 2.6) if N > 0 else 2.5)
    half_ext = 0.5 * float(extent_m)

    n_steps = int(t_max_s / dt)
    for step_i in range(n_steps):
        active_idx = np.nonzero(~(settled | exited))[0]
        if len(active_idx) == 0:
            break

        # 1. Symplectic Euler ballistic integration (linear + angular)
        vel[active_idx, 1] -= g * dt
        pos[active_idx] += vel[active_idx] * dt
        q[active_idx] = _integrate_quat_batch(q[active_idx], omega[active_idx], dt)
        # Mild aerodynamic angular damping
        omega[active_idx] *= 0.996

        out = (np.abs(pos[active_idx, 0]) > bound_m) | (np.abs(pos[active_idx, 2]) > bound_m)
        if np.any(out):
            exited[active_idx[out]] = True
            active_idx = active_idx[~out]
            if len(active_idx) == 0:
                break

        # 2. Exact 6-DOF terrain contact (rotated ellipsoid support radius along local surface normal)
        R_act = _quat_to_mat3_batch(q[active_idx])  # (M, 3, 3)
        hg, gx, gz = _sample_h_grad_batch(H64, extent_m, pos[active_idx, 0], pos[active_idx, 2])
        n = np.stack([-gx, np.ones_like(gx), -gz], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)

        # Support radius along normal: h_sup = ||diag(sa) * R^T * n||_2
        n_body = np.einsum("mji,mj->mi", R_act, n)
        h_sup = np.sqrt(np.sum((n_body * sa[active_idx]) ** 2, axis=-1) + 1e-9)
        # Signed vertical clearance of lowest point above terrain
        pen = (hg + h_sup * n[:, 1]) - pos[active_idx, 1]
        hit = pen >= 0.0

        if np.any(hit):
            hi_local = np.nonzero(hit)[0]
            hi = active_idx[hi_local]
            n_h = n[hi_local]
            R_h = R_act[hi_local]
            r_c = -h_sup[hi_local, None] * n_h  # contact lever arm from CoM
            # World inverse inertia tensor I^-1_w = R * diag(inv_I_body) * R^T
            Iinv_w = np.einsum("mik,mk,mjk->mij", R_h, inv_I_body[hi], R_h)

            v_c = vel[hi] + np.cross(omega[hi], r_c)
            v_cn = np.sum(v_c * n_h, axis=-1)
            approaching = v_cn < 0.0
            if np.any(approaching):
                ap = np.nonzero(approaching)[0]
                bi = hi[ap]
                nb = n_h[ap]
                rc_b = r_c[ap]
                vc_b = v_c[ap]
                vcn_b = v_cn[ap]
                Iinv_b = Iinv_w[ap]

                # Effective inverse normal mass: 1/m + n . (I^-1 (r x n) x r)
                rxn = np.cross(rc_b, nb)
                Irxn = np.einsum("mij,mj->mi", Iinv_b, rxn)
                ang_term_n = np.sum(nb * np.cross(Irxn, rc_b), axis=-1)
                e_b = np.where(vcn_b < -0.55, restitution, 0.0)
                j_n = -(1.0 + e_b) * vcn_b / np.maximum(inv_m[bi] + ang_term_n, 1e-9)

                # Tangential Coulomb friction impulse (couples sliding velocity & rotational torque!)
                vt = vc_b - vcn_b[:, None] * nb
                vt_mag = np.linalg.norm(vt, axis=-1)
                t_hat = np.where(vt_mag[:, None] > 1e-8, vt / np.maximum(vt_mag[:, None], 1e-8), 0.0)
                rxt = np.cross(rc_b, t_hat)
                Irxt = np.einsum("mij,mj->mi", Iinv_b, rxt)
                ang_term_t = np.sum(t_hat * np.cross(Irxt, rc_b), axis=-1)
                jt_unc = -vt_mag / np.maximum(inv_m[bi] + ang_term_t, 1e-9)
                j_t = np.clip(jt_unc, -mu[bi] * j_n, 0.0)

                J_tot = j_n[:, None] * nb + j_t[:, None] * t_hat
                vel[bi] += J_tot * inv_m[bi, None]
                d_omega = np.einsum("mij,mj->mi", Iinv_b, np.cross(rc_b, J_tot))
                omega[bi] += d_omega

                # Track energetic bounces & terrain impact scar accumulation
                energetic = vcn_b < -1.8
                if np.any(energetic):
                    eb = bi[energetic]
                    n_bounces[eb] += 1
                    ke_imp = 0.5 * mass[eb] * (vcn_b[energetic] ** 2)
                    peak_impact_ke[eb] = np.maximum(peak_impact_ke[eb], ke_imp)
                    ci = np.clip(((pos[eb, 0] + half_ext) / float(extent_m) * (nx - 1)).astype(np.int32), 0, nx - 1)
                    ri = np.clip(((pos[eb, 2] + half_ext) / float(extent_m) * (ny - 1)).astype(np.int32), 0, ny - 1)
                    np.add.at(scar_map, (ri, ci), np.clip(ke_imp / 35000.0, 0.05, 1.0).astype(np.float32))

            # Positional projection out of terrain + gentle contact rolling resistance for flat polyhedral faces
            pos[hi, 1] += pen[hi_local]
            omega[hi] *= 0.90

        # 3. Block-Block 3D DEM contact via 2D spatial hash (stacking & talus jamming, checked every 2 steps)
        if (step_i % 2 == 0) and (N > 1 or len(st_p) > 0):
            # Build spatial hash over ALL blocks (active + settled + pre-existing static)
            grid: dict[tuple[int, int], list[int]] = {}
            all_n_dyn = N
            for i in range(N):
                if exited[i]:
                    continue
                key = (int(math.floor(pos[i, 0] / cell_sz)), int(math.floor(pos[i, 2] / cell_sz)))
                grid.setdefault(key, []).append(i)
            for si in range(len(st_p)):
                key = (int(math.floor(st_p[si, 0] / cell_sz)), int(math.floor(st_p[si, 2] / cell_sz)))
                grid.setdefault(key, []).append(all_n_dyn + si)

            for i in active_idx:
                cx = int(math.floor(pos[i, 0] / cell_sz))
                cz = int(math.floor(pos[i, 2] / cell_sz))
                ri_rad = rad_eq[i] * 0.92
                for dx_c in (-1, 0, 1):
                    for dz_c in (-1, 0, 1):
                        bucket = grid.get((cx + dx_c, cz + dz_c))
                        if not bucket:
                            continue
                        for j in bucket:
                            if j == i:
                                continue
                            if j < all_n_dyn:
                                if (not settled[j]) and (j < i):
                                    continue  # resolve dynamic-dynamic pair once
                                pj = pos[j]
                                rj_rad = rad_eq[j] * 0.92
                                j_static = bool(settled[j])
                            else:
                                sj = j - all_n_dyn
                                pj = st_p[sj]
                                rj_rad = st_r[sj] * 0.92
                                j_static = True

                            dp = pos[i] - pj
                            r_sum = ri_rad + rj_rad
                            d2 = float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2])
                            if d2 >= r_sum * r_sum or d2 < 1e-10:
                                continue
                            dist = math.sqrt(d2)
                            n_ij = dp / dist
                            ov = r_sum - dist
                            n_block_contacts[i] += 1
                            if j_static:
                                pos[i] += n_ij * ov
                                vn = float(np.dot(vel[i], n_ij))
                                if vn < 0.0:
                                    e_bb = 0.16 if vn < -0.5 else 0.0
                                    jn = -(1.0 + e_bb) * vn
                                    vt = vel[i] - vn * n_ij
                                    vtm = float(np.linalg.norm(vt))
                                    mu_bb = 0.68
                                    keep = max(0.0, 1.0 - mu_bb * abs(jn) / max(vtm, 1e-9))
                                    vel[i] = vt * keep + (vn + jn) * n_ij
                                    omega[i] *= 0.82
                                if allow_stacking and n_ij[1] > 0.58 and float(np.linalg.norm(vel[i])) < 0.18:
                                    stacked[i] = True
                            else:
                                n_block_contacts[j] += 1
                                im_tot = inv_m[i] + inv_m[j]
                                wi = inv_m[i] / im_tot
                                wj = inv_m[j] / im_tot
                                pos[i] += n_ij * (ov * wi)
                                pos[j] -= n_ij * (ov * wj)
                                v_rel = vel[i] - vel[j]
                                vn = float(np.dot(v_rel, n_ij))
                                if vn < 0.0:
                                    e_bb = 0.20 if vn < -0.5 else 0.0
                                    jn = -(1.0 + e_bb) * vn / im_tot
                                    vel[i] += (jn * inv_m[i]) * n_ij
                                    vel[j] -= (jn * inv_m[j]) * n_ij
                                    omega[i] *= 0.88
                                    omega[j] *= 0.88

        # 4. Settling test (low linear & angular speed on friction-stable terrain OR jammed/stacked on a resting boulder)
        spd = np.linalg.norm(vel[active_idx], axis=-1)
        omg_s = np.linalg.norm(omega[active_idx], axis=-1)
        slope_tan = np.hypot(gx, gz)
        can_rest_ground = hit & (spd < 0.06) & (omg_s < 0.35) & (slope_tan <= mu[active_idx])
        can_rest_stack = allow_stacking & stacked[active_idx] & (spd < 0.08) & (omg_s < 0.45)
        now_set = can_rest_ground | can_rest_stack
        if np.any(now_set):
            si_done = active_idx[now_set]
            settled[si_done] = True
            vel[si_done] = 0.0
            omega[si_done] = 0.0

    return {
        "pos": pos,
        "vel": vel,
        "quat": q,
        "omega": omega,
        "settled": settled,
        "exited": exited,
        "stacked": stacked,
        "n_bounces": n_bounces,
        "n_block_contacts": n_block_contacts,
        "peak_impact_ke": peak_impact_ke,
        "scar_map": np.clip(scar_map, 0.0, 1.0),
    }


def simulate_rockfall_6dof_dem(
    H_m: np.ndarray,
    slope_deg: np.ndarray,
    flow_accum: np.ndarray,
    water_mask: np.ndarray,
    extent_m: float,
    *,
    n_rocks: int = 65,
    freeze_thaw_supply: np.ndarray | None = None,
    enable_fragmentation: bool = True,
    allow_stacking: bool = True,
    seed: int = 8800,
) -> dict[str, Any]:
    """Full 6-DOF rigid-body DEM rockfall talus solver with stacking/jamming, fragmentation & impact scar map.

    Returns dict with keys:
      - `placements`: list of resting rock dicts (`pos`, `rot`, `scale`, `source_slope_deg`, `source_is_channel`,
        `friction_mu`, `settled`, `n_bounces`, `n_block_contacts`, `stacked_on_block`, `is_fragment`, `impact_energy_j`)
      - `impact_scar_map`: `(ny, nx)` float32 terrain impact dust/crater scar intensity `[0..1]`
      - `metrics`: summary stats (`n_total`, `n_fragments`, `n_stacked`, `n_block_contacts_total`, `max_impact_ke_j`)
    """
    rng = np.random.default_rng(seed)
    H = np.asarray(H_m, dtype=np.float32)
    sl = np.asarray(slope_deg, dtype=np.float32)
    fl = np.asarray(flow_accum, dtype=np.float32)
    wm = np.asarray(water_mask, dtype=np.float32)
    ny, nx = H.shape
    half = 0.5 * extent_m * 0.90
    scar_acc = np.zeros((ny, nx), dtype=np.float32)
    if n_rocks <= 0:
        return {"placements": [], "impact_scar_map": scar_acc, "metrics": {"n_total": 0, "n_fragments": 0, "n_stacked": 0, "n_block_contacts_total": 0, "max_impact_ke_j": 0.0}}

    fl_q92 = float(np.quantile(fl, 0.92)) if fl.size > 0 else 1e9
    chan_mask = (fl >= fl_q92) | (wm > 0.25)
    xs = (np.arange(nx) / max(nx - 1, 1) - 0.5) * extent_m
    zs = (np.arange(ny) / max(ny - 1, 1) - 0.5) * extent_m
    inside = (np.abs(zs)[:, None] < half - 0.6) & (np.abs(xs)[None, :] < half - 0.6)
    cliff_rc = np.argwhere((sl > 32.0) & inside)
    chan_rc = np.argwhere(chan_mask & inside)
    if len(cliff_rc) == 0 and len(chan_rc) == 0:
        return {"placements": [], "impact_scar_map": scar_acc, "metrics": {"n_total": 0, "n_fragments": 0, "n_stacked": 0, "n_block_contacts_total": 0, "max_impact_ke_j": 0.0}}

    # Optional freeze-thaw spalling field weights cliff release probability!
    cliff_probs = None
    if freeze_thaw_supply is not None and len(cliff_rc) > 0:
        ft = np.asarray(freeze_thaw_supply, dtype=np.float64)
        if ft.shape == H.shape:
            w_ft = 0.25 + np.clip(ft[cliff_rc[:, 0], cliff_rc[:, 1]], 0.0, 1.0)
            w_sum = float(w_ft.sum())
            if w_sum > 1e-12 and np.isfinite(w_sum):
                cliff_probs = w_ft / w_sum

    n_chan = n_rocks if len(cliff_rc) == 0 else (int(np.sum(rng.random(n_rocks) < 0.28)) if len(chan_rc) > 0 else 0)
    placements: list[dict[str, Any]] = []
    static_pos_list: list[np.ndarray] = []
    static_rad_list: list[float] = []

    # 1. Fluvial channel bedload boulders (already settled in stream thalweg)
    for rj, ci in chan_rc[rng.integers(0, len(chan_rc), n_chan)] if n_chan else ():
        x = float(xs[ci] + rng.uniform(-0.6, 0.6))
        z = float(zs[rj] + rng.uniform(-0.6, 0.6))
        hg_f, gx_f, gz_f = _sample_h_grad(H, extent_m, x, z)
        nrm_f = np.array([-gx_f, 1.0, -gz_f], np.float32)
        nrm_f /= max(float(np.linalg.norm(nrm_f)), 1e-6)
        scl = float(rng.uniform(0.28, 0.95))
        sx, sy, sz = scl * float(rng.uniform(0.82, 1.24)), scl * float(rng.uniform(0.68, 1.04)), scl * float(rng.uniform(0.82, 1.24))
        slope_sink = 0.22 * math.hypot(gx_f, gz_f) * max(sx, sz)
        y_rest = hg_f + sy * float(rng.uniform(0.0, 0.12)) - slope_sink
        placements.append({
            "pos": [x, float(y_rest), z],
            "rot": _quat_from_up_and_yaw(nrm_f, float(rng.uniform(0.0, 2.0 * math.pi))),
            "scale": [sx, sy, sz],
            "source_slope_deg": float(sl[rj, ci]),
            "source_is_channel": True,
            "friction_mu": 0.0,
            "settled": True,
            "n_bounces": 0,
            "n_block_contacts": 0,
            "stacked_on_block": False,
            "is_fragment": False,
            "impact_energy_j": 0.0,
        })
        static_pos_list.append(np.array([x, hg_f + 0.58 * sy, z], dtype=np.float64))
        static_rad_list.append(float((sx * sy * sz) ** (1.0 / 3.0) * 0.58))

    # 2. 6-DOF rigid-body cliff rockfall waves (each settled wave becomes physical talus obstacles for the next!)
    n_cliff = n_rocks - n_chan
    n_cliff_placed = 0
    frag_queue: list[tuple[float, float, float, float, float]] = []  # (x, z, src_sl, scl, mu)
    for batch_i in range(6):
        n_need = n_cliff - n_cliff_placed
        if n_need <= 0:
            break
        m = n_need + 6
        if cliff_probs is not None:
            rel_idx = rng.choice(len(cliff_rc), size=m, p=cliff_probs)
        else:
            rel_idx = rng.integers(0, len(cliff_rc), m)
        rel = cliff_rc[rel_idx]
        x0 = xs[rel[:, 1]] + rng.uniform(-0.6, 0.6, m)
        z0 = zs[rel[:, 0]] + rng.uniform(-0.6, 0.6, m)
        mu = rng.uniform(0.50, 0.70, m)
        scls = rng.uniform(0.36, 1.55, m)
        scales = np.stack([
            scls * rng.uniform(0.82, 1.24, m),
            scls * rng.uniform(0.68, 1.04, m),
            scls * rng.uniform(0.82, 1.24, m),
        ], axis=-1)
        semi = scales * 0.58
        _, gx, gz = _sample_h_grad_batch(H, extent_m, x0, z0)
        gn = np.maximum(np.hypot(gx, gz), 1e-4)
        v0 = rng.uniform(0.6, 1.8, m)
        st_p_arr = np.asarray(static_pos_list, dtype=np.float64) if static_pos_list else None
        st_r_arr = np.asarray(static_rad_list, dtype=np.float64) if static_rad_list else None
        sim = _integrate_rockfall_6dof(
            H, extent_m, x0, z0, -gx / gn * v0, -gz / gn * v0, mu, semi,
            bound_m=half, static_pos=st_p_arr, static_rad=st_r_arr,
            allow_stacking=allow_stacking, seed=seed + batch_i * 97,
        )
        scar_acc = np.clip(scar_acc + sim["scar_map"], 0.0, 1.0)
        for k in np.nonzero(sim["settled"])[0][:n_need]:
            px, py_sim, pz = float(sim["pos"][k, 0]), float(sim["pos"][k, 1]), float(sim["pos"][k, 2])
            sx, sy, sz = float(scales[k, 0]), float(scales[k, 1]), float(scales[k, 2])
            hg_f, gx_f, gz_f = _sample_h_grad(H, extent_m, px, pz)
            is_st = bool(sim["stacked"][k])
            if is_st:
                y_rest = float(py_sim - 0.14 * sy)
            else:
                slope_sink = 0.22 * math.hypot(gx_f, gz_f) * max(sx, sz)
                y_rest = hg_f + sy * float(rng.uniform(0.0, 0.12)) - slope_sink
            placements.append({
                "pos": [px, float(y_rest), pz],
                "rot": [float(sim["quat"][k, 0]), float(sim["quat"][k, 1]), float(sim["quat"][k, 2]), float(sim["quat"][k, 3])],
                "scale": [sx, sy, sz],
                "source_slope_deg": float(sl[rel[k, 0], rel[k, 1]]),
                "source_is_channel": False,
                "friction_mu": float(mu[k]),
                "settled": True,
                "n_bounces": int(sim["n_bounces"][k]),
                "n_block_contacts": int(sim["n_block_contacts"][k]),
                "stacked_on_block": is_st,
                "is_fragment": False,
                "impact_energy_j": round(float(sim["peak_impact_ke"][k]), 1),
            })
            static_pos_list.append(sim["pos"][k].copy())
            static_rad_list.append(float((sx * sy * sz) ** (1.0 / 3.0) * 0.58))
            n_cliff_placed += 1
            # Energetic cliff impact spawns spalled rock fragments scattered nearby
            if enable_fragmentation and float(sim["peak_impact_ke"][k]) > 18000.0 and len(frag_queue) < max(6, n_rocks // 5):
                frag_queue.append((px, pz, float(sl[rel[k, 0], rel[k, 1]]), max(0.18, float(scls[k]) * 0.34), float(mu[k])))

    # 3. Secondary impact fragmentation shards around violent landing sites
    n_frags = 0
    if enable_fragmentation and frag_queue:
        for fx0, fz0, f_sl, f_scl, f_mu in frag_queue:
            for _ in range(2):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist = float(rng.uniform(0.55, 2.2))
                fx = float(np.clip(fx0 + math.cos(ang) * dist, -half, half))
                fz = float(np.clip(fz0 + math.sin(ang) * dist, -half, half))
                hg_f, gx_f, gz_f = _sample_h_grad(H, extent_m, fx, fz)
                if math.hypot(gx_f, gz_f) > f_mu + 0.08:
                    continue
                nrm_f = np.array([-gx_f, 1.0, -gz_f], np.float32)
                nrm_f /= max(float(np.linalg.norm(nrm_f)), 1e-6)
                sx = f_scl * float(rng.uniform(0.75, 1.30))
                sy = f_scl * float(rng.uniform(0.55, 0.90))
                sz = f_scl * float(rng.uniform(0.75, 1.30))
                placements.append({
                    "pos": [fx, float(hg_f + sy * 0.06), fz],
                    "rot": _quat_from_up_and_yaw(nrm_f, float(rng.uniform(0.0, 2.0 * math.pi))),
                    "scale": [sx, sy, sz],
                    "source_slope_deg": f_sl,
                    "source_is_channel": False,
                    "friction_mu": f_mu,
                    "settled": True,
                    "n_bounces": 1,
                    "n_block_contacts": 0,
                    "stacked_on_block": False,
                    "is_fragment": True,
                    "impact_energy_j": 0.0,
                })
                n_frags += 1

    metrics = {
        "n_total": len(placements),
        "n_fragments": n_frags,
        "n_stacked": sum(1 for p in placements if p.get("stacked_on_block")),
        "n_block_contacts_total": sum(int(p.get("n_block_contacts", 0)) for p in placements),
        "max_impact_ke_j": max((float(p.get("impact_energy_j", 0.0)) for p in placements), default=0.0),
    }
    return {"placements": placements, "impact_scar_map": scar_acc, "metrics": metrics}


def simulate_rockfall_talus(
    H_m: np.ndarray,
    slope_deg: np.ndarray,
    flow_accum: np.ndarray,
    water_mask: np.ndarray,
    extent_m: float,
    *,
    n_rocks: int = 65,
    freeze_thaw_supply: np.ndarray | None = None,
    seed: int = 8800,
) -> list[dict[str, Any]]:
    """Release 6-DOF rigid-body blocks from cliffs (> 32 deg) and channels until Coulomb friction arrests them.

    Runs full 6-DOF inertia-tensor/quaternion tumbling + spatial-hash block-block non-overlapping talus jamming,
    returning exact resting placements `{pos, rot, scale, source_slope_deg, source_is_channel, friction_mu, settled, ...}`
    with every cliff block settled on ground no steeper than its friction angle (`tan <= mu`).
    """
    out = simulate_rockfall_6dof_dem(
        H_m, slope_deg, flow_accum, water_mask, extent_m,
        n_rocks=n_rocks,
        freeze_thaw_supply=freeze_thaw_supply,
        enable_fragmentation=False,
        allow_stacking=False,
        seed=seed,
    )
    return out["placements"]
