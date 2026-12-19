"""Cleaved Polyhedral Rock Prototypes & Rigid-Body Ballistic Rockfall Talus Simulator.

Replaces distorted spherical potato boulders with:
  1. `build_cleaved_rock_proto(lithology, seed)`: Exact 3D Sutherland-Hodgman half-space convex
     polyhedron clipping against lithology-specific joint planes (`granite`, `sandstone`, `basalt`,
     `glacial_ice`), per-face planar metric UVs (`tile_m = 0.65`), and dihedral-split crisp normals
     (`angle > 42 deg`) — ZERO polar sphere distortion!
  2. `simulate_rockfall_talus(...)`: Spawns rock blocks strictly from steep cliff faces (`> 32 deg`)
     or high-energy drainage channels (`flow_accum >= q92`), integrates downhill ballistic/rolling/
     sliding motion with slope-break restitution & rolling friction stop, aligns resting orientation
     to local terrain normal, and embeds 15-28% into talus soil.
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
    # and emit per-face planar metric UVs + crisp dihedral-split normals (OR subdivided organic weathered granite!)
    all_pts = np.concatenate([f[0] for f in faces], axis=0)
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    half_y = float(np.max(np.abs(all_pts[:, 1] - center[1])))
    norm_s = 0.58 / max(half_y, 1e-4)

    if is_granite:
        # Subdivide face polygon fans into 2x finer shared triangles + smooth 3D multi-frequency granite weathering!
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
        I_g = np.asarray(tri_idx, np.uint32).reshape(-1)
        # Ensure outward winding relative to origin centroid
        t_mat = I_g.reshape(-1, 3)
        fn_g = np.cross(P_g[t_mat[:, 1]] - P_g[t_mat[:, 0]], P_g[t_mat[:, 2]] - P_g[t_mat[:, 0]])
        fc_g = P_g[t_mat].mean(axis=1)
        flip_m = np.sum(fn_g * fc_g, axis=-1) < 0.0
        if bool(flip_m.any()):
            tmp = t_mat[flip_m, 1].copy()
            t_mat[flip_m, 1] = t_mat[flip_m, 2]
            t_mat[flip_m, 2] = tmp
        I_g = t_mat.reshape(-1)

        # Gentle 1-pass Laplacian corner rounding + 3-octave deterministic radial granite weathering (±5.5%)
        P_s = P_g.copy()
        nbrs: list[set[int]] = [set() for _ in range(len(P_g))]
        for a, b, c in t_mat:
            nbrs[a].update((int(b), int(c)))
            nbrs[b].update((int(a), int(c)))
            nbrs[c].update((int(a), int(b)))
        for vi in range(len(P_g)):
            if nbrs[vi]:
                avg_nb = P_g[list(nbrs[vi])].mean(axis=0)
                P_s[vi] = 0.62 * P_g[vi] + 0.38 * avg_nb

        ph = rng.uniform(0.0, 6.283, 6).astype(np.float32)
        r_len = np.maximum(np.linalg.norm(P_s, axis=-1, keepdims=True), 1e-5)
        r_dir = P_s / r_len
        oct1 = np.sin(P_s[:, 0] * 2.9 + ph[0]) * np.cos(P_s[:, 1] * 3.1 + ph[1])
        oct2 = np.cos(P_s[:, 2] * 5.2 + ph[2]) * np.sin(P_s[:, 0] * 4.7 - ph[3])
        oct3 = np.sin((P_s[:, 0] + P_s[:, 2]) * 8.1 + ph[4]) * np.cos(P_s[:, 1] * 7.4 + ph[5])
        disp = 0.055 * (0.55 * oct1 + 0.30 * oct2 + 0.15 * oct3)
        P_out = (P_s + r_dir * disp[:, None]).astype(np.float32)

        # Smooth area-weighted unit vertex normals
        N_out = np.zeros_like(P_out, dtype=np.float32)
        fn_o = np.cross(P_out[t_mat[:, 1]] - P_out[t_mat[:, 0]], P_out[t_mat[:, 2]] - P_out[t_mat[:, 0]])
        np.add.at(N_out, t_mat[:, 0], fn_o)
        np.add.at(N_out, t_mat[:, 1], fn_o)
        np.add.at(N_out, t_mat[:, 2], fn_o)
        nl_o = np.linalg.norm(N_out, axis=-1, keepdims=True)
        N_out = np.where(nl_o > 1e-6, N_out / np.maximum(nl_o, 1e-6), r_dir).astype(np.float32)

        # Triplanar planar-projected UVs (span > 0.5 on both U & V) + subtle top/underside weathering tint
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
        tone = np.clip(0.88 + 0.16 * N_out[:, 1] + 0.04 * oct1, 0.68, 1.08).astype(np.float32)
        C_out = np.stack([tone, tone, tone * 0.99, np.ones_like(tone)], axis=-1).astype(np.float32)
        return P_out, N_out, U_out, I_g, C_out

    P_list, N_list, U_list, C_list, I_list = [], [], [], [], []
    uv_off = rng.uniform(0.0, 1.0, 2).astype(np.float32)
    vc = 0
    for poly, fn in faces:
        if len(poly) < 3:
            continue
        p_c = (poly - center) * norm_s
        ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(float(fn[1])) < 0.85 else np.array([1.0, 0.0, 0.0], np.float32)
        u_ax = np.cross(fn, ref); u_ax /= max(float(np.linalg.norm(u_ax)), 1e-6)
        v_ax = np.cross(fn, u_ax)
        # Subtle natural face luminance variation (top slightly weathered, underside darker crevice)
        tone = 0.90 + 0.14 * float(fn[1])
        for p in p_c:
            P_list.append(p)
            N_list.append(fn)
            U_list.append([float(np.dot(p, u_ax)) / tile_m + float(uv_off[0]), float(np.dot(p, v_ax)) / tile_m + float(uv_off[1])])
            C_list.append([tone, tone, tone, 1.0])
        for k in range(1, len(p_c) - 1):
            I_list.extend([vc, vc + k, vc + k + 1])
        vc += len(p_c)

    P = np.asarray(P_list, np.float32)
    N = np.asarray(N_list, np.float32)
    U = np.asarray(U_list, np.float32)
    C = np.asarray(C_list, np.float32)
    I = np.asarray(I_list, np.uint32)
    # Optional gentle edge-normal averaging ONLY where dihedral angle < 52 deg (soft weathered shoulders, crisp major joints!)
    cos_thr = math.cos(math.radians(52.0))
    N_out = N.copy()
    for i in range(len(P)):
        d_p = np.linalg.norm(P - P[i], axis=-1)
        same = (d_p < 1e-3) & ((N @ N[i]) > cos_thr)
        if int(same.sum()) > 1:
            avg = N[same].mean(axis=0)
            ln = float(np.linalg.norm(avg))
            if ln > 1e-5:
                N_out[i] = avg / ln
    return P, N_out, U, I, C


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


def simulate_rockfall_talus(
    H_m: np.ndarray,
    slope_deg: np.ndarray,
    flow_accum: np.ndarray,
    water_mask: np.ndarray,
    extent_m: float,
    *,
    n_rocks: int = 65,
    seed: int = 8800,
) -> list[dict[str, Any]]:
    """Simulate rigid-body downhill rockfall & rolling talus deposition strictly from cliffs & high-energy channels.

    Returns list of placements `{pos, rot, scale, source_slope_deg, source_is_channel}` grounded & embedded 15-28%.
    """
    rng = np.random.default_rng(seed)
    H = np.asarray(H_m, dtype=np.float32)
    sl = np.asarray(slope_deg, dtype=np.float32)
    fl = np.asarray(flow_accum, dtype=np.float32)
    wm = np.asarray(water_mask, dtype=np.float32)
    ny, nx = H.shape
    half = 0.5 * extent_m * 0.90

    fl_q92 = float(np.quantile(fl, 0.92)) if fl.size > 0 else 1e9
    cliff_mask = sl > 32.0
    chan_mask = (fl >= fl_q92) | (wm > 0.25)
    cliff_rc = np.argwhere(cliff_mask)
    chan_rc = np.argwhere(chan_mask)
    if len(cliff_rc) == 0 and len(chan_rc) == 0:
        return []

    placements: list[dict[str, Any]] = []
    dt = 0.08
    g = 9.81
    for ri in range(n_rocks):
        use_chan = (len(cliff_rc) == 0) or (len(chan_rc) > 0 and rng.random() < 0.28)
        if use_chan:
            rj, ci = chan_rc[int(rng.integers(0, len(chan_rc)))]
        else:
            rj, ci = cliff_rc[int(rng.integers(0, len(cliff_rc)))]
        x = (ci / max(nx - 1, 1) - 0.5) * extent_m + float(rng.uniform(-0.6, 0.6))
        z = (rj / max(ny - 1, 1) - 0.5) * extent_m + float(rng.uniform(-0.6, 0.6))
        y, dhdx, dhdz = _sample_h_grad(H, extent_m, x, z)
        src_sl = float(sl[rj, ci])

        # Initial release velocity nudged gently downhill (or settled directly in high-energy stream bars)
        if use_chan:
            vx, vy, vz = 0.0, 0.0, 0.0
        else:
            gn = max(math.hypot(dhdx, dhdz), 1e-4)
            vx, vz = -(dhdx / gn) * float(rng.uniform(0.6, 1.8)), -(dhdz / gn) * float(rng.uniform(0.6, 1.8))
            vy = 0.2
            # Ballistic / rolling / sliding downhill integration until rolling friction arrests rock
            for _ in range(90):
                vy -= g * dt
                x += vx * dt
                y += vy * dt
                z += vz * dt
                if abs(x) > half or abs(z) > half:
                    x = float(np.clip(x, -half, half))
                    z = float(np.clip(z, -half, half))
                    vx *= -0.25; vz *= -0.25
                hg, gx, gz = _sample_h_grad(H, extent_m, x, z)
                if y <= hg:
                    y = hg
                    nrm = np.array([-gx, 1.0, -gz], np.float32)
                    nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
                    v_vec = np.array([vx, vy, vz], np.float32)
                    vn = float(np.dot(v_vec, nrm))
                    if vn < 0.0:
                        # Restitution e = 0.28 + rolling/sliding Coulomb friction on talus scree
                        v_tan = v_vec - vn * nrm
                        v_vec = v_tan * 0.78 - 0.28 * vn * nrm
                        vx, vy, vz = float(v_vec[0]), float(v_vec[1]), float(v_vec[2])
                    # Stop once kinetic energy settles on gentle talus cone
                    if math.hypot(vx, vz) < 0.32 and abs(vy) < 0.6 and math.hypot(gx, gz) < 0.58:
                        break

        hg_f, gx_f, gz_f = _sample_h_grad(H, extent_m, x, z)
        nrm_f = np.array([-gx_f, 1.0, -gz_f], np.float32)
        nrm_f /= max(float(np.linalg.norm(nrm_f)), 1e-6)
        scl = float(rng.uniform(0.36, 1.55)) if not use_chan else float(rng.uniform(0.28, 0.95))
        sx, sy, sz = scl * float(rng.uniform(0.82, 1.24)), scl * float(rng.uniform(0.68, 1.04)), scl * float(rng.uniform(0.82, 1.24))
        # Embed 16-28% of normalized vertical half-height + extra downhill slope sink so edges never hover!
        embed_frac = float(rng.uniform(0.16, 0.28))
        slope_sink = 0.22 * math.hypot(gx_f, gz_f) * max(sx, sz)
        y_rest = hg_f + sy * (0.28 - embed_frac) - slope_sink
        rot = _quat_from_up_and_yaw(nrm_f, float(rng.uniform(0.0, 2.0 * math.pi)))
        placements.append({
            "pos": [float(x), float(y_rest), float(z)],
            "rot": rot,
            "scale": [float(sx), float(sy), float(sz)],
            "source_slope_deg": src_sl,
            "source_is_channel": bool(use_chan),
        })
    return placements
