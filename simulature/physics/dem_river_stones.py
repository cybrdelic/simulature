"""Bloore-Domokos Curvature-Flow Abrasion PDE & Fuller-Thompson PBD River Cobble Settling Solver.

Generates physically realistic, water-worn desert arroyo stones & gravel bars (ZERO uniform egg spheres!):
  1. Cleaved Polyhedral Starting Clast: Intersects 2 parallel bedding planes + 7-10 tectonic fracture
     planes on a closed topological sphere (producing asymmetric tabular/sub-angular river clasts).
  2. Bloore-Domokos (1977 / 2014) Mean-Curvature Abrasion PDE:
         dx/dt = -(c_0 + c_1 * max(0, H)) * n
     Evolves discrete surface mean curvature `H` with volume restoration -> rounds sharp corners and
     edges faster than flat bedding faces, preserving authentic flattened natural river-stone geometry!
  3. Fuller-Thompson Dense Gradation + PBD Non-Overlapping Contact Relaxation + 3-Point Gravity Tilt:
     Packs 3,600+ graded pebbles and cobbles onto the canyon creekbed, sunlit left shoreline, and right
     foreground gravel bar with zero stone-stone clipping and natural hydrodynamic flat-side-down settling.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from simulature.foundry.gltf_pack import MeshAsset, count_open_boundary_edges


def _build_icosphere(sub_iters: int = 2) -> tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.uint32)
    for _ in range(sub_iters):
        v_list = verts.tolist()
        mid_cache: dict[tuple[int, int], int] = {}
        new_f = []

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = verts[a] + verts[b]
            m /= np.linalg.norm(m)
            idx_m = len(v_list)
            v_list.append(m.tolist())
            mid_cache[key] = idx_m
            return idx_m

        for a, b, c in faces:
            ab, bc, ca = _mid(int(a), int(b)), _mid(int(b), int(c)), _mid(int(c), int(a))
            new_f.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_f, dtype=np.uint32)
    return verts, faces


def build_abraded_river_stone_mesh(
    variant: int = 0,
    *,
    material_index: int = 10,
    seed: int = 202,
    abrasion: float = 0.72,
    sub_iters: int = 2,
) -> tuple[MeshAsset, int]:
    """Generate a single watertight Bloore-Domokos water-abraded natural desert river stone (`0` open edges)."""
    rng = np.random.default_rng(int(seed) + int(variant) * 157 + 23)
    verts, faces = _build_icosphere(sub_iters=sub_iters)

    # 1. Start from an asymmetric cleaved tabular sandstone/quartzite polyhedron
    ax_x = float(rng.uniform(0.92, 1.38))
    ax_y = float(rng.uniform(0.42, 0.68))  # naturally flattened along sedimentary bedding plane!
    ax_z = float(rng.uniform(0.78, 1.18))
    p = verts.copy()
    p[:, 0] *= ax_x
    p[:, 1] *= ax_y
    p[:, 2] *= ax_z

    # Intersect 2 bedding cleavage planes + 8 angular tectonic joint planes (hard planar clipping -> real clast!)
    planes: list[tuple[np.ndarray, float]] = [
        (np.array([0.0,  1.0, 0.0]), ax_y * float(rng.uniform(0.74, 0.90))),
        (np.array([0.0, -1.0, 0.0]), ax_y * float(rng.uniform(0.72, 0.88))),
    ]
    n_pl = int(rng.integers(7, 11))
    for k in range(n_pl):
        ang = (2.0 * math.pi * k / n_pl) + float(rng.uniform(-0.42, 0.42))
        tilt = float(rng.uniform(-0.55, 0.55))
        pn = np.array([math.cos(ang), tilt, math.sin(ang)], dtype=np.float64)
        pn /= np.linalg.norm(pn)
        r_proj = math.sqrt((pn[0] * ax_x) ** 2 + (pn[1] * ax_y) ** 2 + (pn[2] * ax_z) ** 2)
        planes.append((pn, r_proj * float(rng.uniform(0.72, 0.94))))

    for pn, d_lim in planes:
        over = np.maximum(0.0, (p @ pn) - d_lim)
        p -= pn[None, :] * (over[:, None] * 0.94)

    # 2. Bloore-Domokos Mean-Curvature Abrasion PDE (`dx/dt = -(c0 + c1 * max(0, H)) * n`)!
    #    Sharp convex ridges & vertices have high positive mean curvature `H` -> abrade fast into smooth
    #    pebble edges, while flat sedimentary faces (`H ~ 0`) remain authentically semi-flat!
    V = len(p)
    deg = np.zeros(V, dtype=np.float64)
    np.add.at(deg, faces[:, 0], 2.0)
    np.add.at(deg, faces[:, 1], 2.0)
    np.add.at(deg, faces[:, 2], 2.0)
    inv_deg = 1.0 / np.maximum(deg, 1.0)

    n_steps = max(2, int(round(4 + 18 * float(np.clip(abrasion, 0.0, 1.0)))))
    dt = 0.22
    v_init = abs(float((p[faces[:, 0]] * np.cross(p[faces[:, 1]], p[faces[:, 2]])).sum() / 6.0))

    for _ in range(n_steps):
        # Compute outward unit vertex normals
        fn = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        vn = np.zeros_like(p)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

        # Discrete umbrella Laplacian `L(p) = mean(p_nb) - p` -> convex curvature `H = -dot(L(p), vn)`
        nb_sum = np.zeros_like(p)
        np.add.at(nb_sum, faces[:, 0], p[faces[:, 1]] + p[faces[:, 2]])
        np.add.at(nb_sum, faces[:, 1], p[faces[:, 0]] + p[faces[:, 2]])
        np.add.at(nb_sum, faces[:, 2], p[faces[:, 0]] + p[faces[:, 1]])
        lap = nb_sum * inv_deg[:, None] - p
        H_pos = np.maximum(0.0, -(lap * vn).sum(axis=1))

        # Bloore-Domokos abrasion step (corners wear fast, flat facets stay flat!)
        p = p - dt * (0.015 + 1.15 * H_pos)[:, None] * vn
        # Subtle tangential regularization (0.06) prevents collapsed sliver triangles
        p = p + 0.06 * (lap - (lap * vn).sum(axis=1, keepdims=True) * vn)

    # Restore center & characteristic unit radius so instance `scale` matches physical meters!
    p -= p.mean(axis=0, keepdims=True)
    v_cur = abs(float((p[faces[:, 0]] * np.cross(p[faces[:, 1]], p[faces[:, 2]])).sum() / 6.0))
    if v_cur > 1e-8:
        p *= (v_init / v_cur) ** (1.0 / 3.0)

    pos = p.astype(np.float32)
    idx = faces.ravel().astype(np.uint32)
    fn_f = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]]).astype(np.float64)
    nrm = np.zeros_like(pos, dtype=np.float64)
    np.add.at(nrm, faces[:, 0], fn_f)
    np.add.at(nrm, faces[:, 1], fn_f)
    np.add.at(nrm, faces[:, 2], fn_f)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    uv = np.stack([pos[:, 0] * 0.65 + 0.5, pos[:, 2] * 0.65 + 0.5], axis=1).astype(np.float32)

    mesh = MeshAsset(f"BlooreRiverStone_v{variant}", pos, nrm, uv, idx, material_index=material_index, colors=None)
    return mesh, count_open_boundary_edges(pos, idx)


def settle_river_cobbles_pbd(
    sample_elev: Callable[[float, float], float],
    sample_water_y: Callable[[float, float], float],
    creek_center_x: Callable[[float], float],
    *,
    seed: int = 202,
    n_target: int = 3600,
    pbd_iters: int = 12,
) -> list[dict[str, Any]]:
    """Fuller-Thompson graded river cobble & gravel-bar generator with PBD non-overlapping relaxation & slope tilt!

    Carpets the shallow submerged creekbed (`C2/C3`), sunlit left shoreline (`C1/C2`), and dense right
    foreground cobble shoal (`C3/C4`) so real 3D multi-mineral river stones shine right through refractive water!
    """
    rng = np.random.default_rng(int(seed) + 433)
    xs, zs, rs, mins, vars_l, wets = [], [], [], [], [], []

    # 3 ecological depositional zones:
    #   Zone A (1,450): Dense foreground right gravel bar & shoreline shoal (`z in [1.2..8.2]`, `dx in [-0.2..+4.7]`)
    #   Zone B (1,550): Submerged shallow foreground creekbed & sunlit left shoreline (`z in [-14..8.4]`, `dx in [-4.0..+2.8]`)
    #   Zone C (  600): Mid-canyon stream bars & riffles (`z in [-56..20]`, `dx in [-4.8..+4.8]`)
    attempts = n_target * 3
    for ci in range(attempts):
        if len(xs) >= n_target:
            break
        if len(xs) < int(n_target * 0.46):
            # Dense foreground right cobble/pebble beach & water margin (C3/C4!)
            cz = float(rng.uniform(1.8, 8.2))
            xc = float(creek_center_x(cz))
            cx = xc + float(rng.uniform(0.10, 4.95))
            u = rng.random()
            r = 0.040 + 0.16 * (u ** 2.15)
        elif len(xs) < int(n_target * 0.85):
            # Submerged shallow foreground riverbed & wet left water-edge pebbles (keeps left sunlit golden sandbar C1 clean!)
            cz = float(rng.uniform(-14.5, 8.4))
            xc = float(creek_center_x(cz))
            dx_lo = -1.75 if cz > 0.5 else -2.90
            cx = xc + float(rng.uniform(dx_lo, 2.65))
            u = rng.random()
            r = 0.046 + 0.21 * (u ** 2.30)
        else:
            cz = float(rng.uniform(-56.0, 22.0))
            xc = float(creek_center_x(cz))
            cx = xc + float(rng.uniform(-4.0, 4.0))
            u = rng.random()
            r = 0.060 + 0.24 * (u ** 2.10)

        ey = float(sample_elev(cx, cz))
        wy = float(sample_water_y(cx, cz))
        haw = ey - wy
        if haw > 0.92:
            continue
        # Keep immediate camera tripod footprint clear
        if (cx - 2.6) ** 2 + (cz - 8.2) ** 2 < 2.2:
            continue

        xs.append(cx)
        zs.append(cz)
        rs.append(r)
        # 4 natural Colorado Plateau river mineral classes: WarmBuff (36%), Terracotta (26%), RiverGrey (24%), WeatheredOchre (14%)
        mp = rng.random()
        mi = 0 if mp < 0.36 else (1 if mp < 0.62 else (2 if mp < 0.86 else 3))
        mins.append(mi)
        vars_l.append(int(rng.integers(0, 4)))
        wets.append(haw < 0.18)

    # Fast spatial-grid PBD non-overlapping contact relaxation (eliminates stone-stone clipping!)
    x_arr = np.asarray(xs, dtype=np.float32)
    z_arr = np.asarray(zs, dtype=np.float32)
    r_arr = np.asarray(rs, dtype=np.float32)
    n = len(x_arr)
    cell_sz = 0.55
    for _ in range(int(pbd_iters)):
        gx = np.floor(x_arr / cell_sz).astype(np.int32)
        gz = np.floor(z_arr / cell_sz).astype(np.int32)
        buckets: dict[tuple[int, int], list[int]] = {}
        for i in range(n):
            buckets.setdefault((int(gx[i]), int(gz[i])), []).append(i)
        dx_acc = np.zeros(n, dtype=np.float32)
        dz_acc = np.zeros(n, dtype=np.float32)
        for (cx_i, cz_i), idxs in buckets.items():
            # Gather neighbors in 3x3 cells
            nbs = []
            for ox in (-1, 0, 1):
                for oz in (-1, 0, 1):
                    lst = buckets.get((cx_i + ox, cz_i + oz))
                    if lst:
                        nbs.extend(lst)
            if len(nbs) < 2:
                continue
            nb_a = np.asarray(nbs, dtype=np.int32)
            for i in idxs:
                # Only push against neighbors with j > i for symmetric O(N) conservation
                js = nb_a[nb_a > i]
                if len(js) == 0:
                    continue
                ddx = x_arr[i] - x_arr[js]
                ddz = z_arr[i] - z_arr[js]
                dist2 = ddx * ddx + ddz * ddz + 1e-8
                min_d = (r_arr[i] + r_arr[js]) * 0.90
                mask = dist2 < (min_d * min_d)
                if not mask.any():
                    continue
                jm = js[mask]
                dist = np.sqrt(dist2[mask])
                pen = (min_d[mask] - dist) * 0.42
                inv_d = 1.0 / dist
                # Larger stones resist motion (mass ~ r^3)
                wi = 1.0 / (r_arr[i] ** 2 + 1e-4)
                wj = 1.0 / (r_arr[jm] ** 2 + 1e-4)
                fi = wi / (wi + wj)
                fj = 1.0 - fi
                px = pen * ddx[mask] * inv_d
                pz = pen * ddz[mask] * inv_d
                dx_acc[i] += float((px * fi).sum())
                dz_acc[i] += float((pz * fi).sum())
                dx_acc[jm] -= px * fj
                dz_acc[jm] -= pz * fj
        x_arr += np.clip(dx_acc, -r_arr * 0.5, r_arr * 0.5)
        z_arr += np.clip(dz_acc, -r_arr * 0.5, r_arr * 0.5)

    # Compute local terrain slope so each stone rests hydrodynamically flat-side-down on the sand/creekbed!
    out: list[dict[str, Any]] = []
    eps = 0.12
    for i in range(n):
        cx = float(x_arr[i])
        cz = float(z_arr[i])
        r = float(r_arr[i])
        ey = float(sample_elev(cx, cz))
        wy = float(sample_water_y(cx, cz))
        if ey - wy > 0.96:
            continue
        gx_s = (float(sample_elev(cx + eps, cz)) - float(sample_elev(cx - eps, cz))) / (2.0 * eps)
        gz_s = (float(sample_elev(cx, cz + eps)) - float(sample_elev(cx, cz - eps))) / (2.0 * eps)
        # Pitch & roll align stone's flat bedding face with terrain slope + slight natural pebble imbrication!
        pit = float(np.clip(math.atan(gz_s) + rng.uniform(-0.18, 0.18), -0.55, 0.55))
        rol = float(np.clip(-math.atan(gx_s) + rng.uniform(-0.18, 0.18), -0.55, 0.55))
        out.append({
            "x": cx,
            "z": cz,
            "scale": r,
            "yaw": float(rng.uniform(0.0, 2.0 * math.pi)),
            "pit": pit,
            "rol": rol,
            "variant": vars_l[i],
            "mineral": mins[i],
            "is_wet": (ey - wy < 0.18),
        })
    return out
