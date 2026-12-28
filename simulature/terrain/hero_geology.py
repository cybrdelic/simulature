"""Hero 3D Geological Outcrop & Urban Vehicle Mesh Generators (1:1 m Physical Scale).

Eliminates smooth low-resolution heightfield walls and empty liminal streets by providing hardware-instanced,
watertight, triplanar-UV 3D architectural and geological hero assets that reuse active biome PBR packs
(zero extra image megabytes in the GLB):
  1. `build_columnar_basalt_cluster_proto`  — True 3D extruded hexagonal basalt organ-pipe bundles
  2. `build_sandstone_buttress_proto`       — Stratified overhanging Navajo sandstone cliff buttresses
  3. `build_alpine_crag_proto`              — Jagged frost-shattered glacial granite crag outcrops
  4. `build_coastal_driftwood_proto`        — Gnarled, bleached, wave-worn coastal driftwood trunks
  5. `build_urban_parked_vehicle_proto`     — Multi-part sculpted city sedan / SUV / van with visible cabin interior
  6. `build_waterfall_cliff_ledge_proto`    — Sheer 3D overhanging wet basalt waterfall headwall & notched spillway lip
  7. `build_urban_storefront_props_proto`   — Modular storefront signage, awnings, rooftop HVAC/vents & sidewalk café sets
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pos, dtype=np.float32)
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    np.add.at(nrm, tri[:, 0], fn)
    np.add.at(nrm, tri[:, 1], fn)
    np.add.at(nrm, tri[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
    return np.where(ln > 1e-8, nrm / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)


def _triplanar_uv(pos: np.ndarray, nrm: np.ndarray, tile_m: float = 2.0, uv_off: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    an = np.abs(nrm)
    inv_t = 1.0 / max(float(tile_m), 0.1)
    uv = np.empty((len(pos), 2), dtype=np.float32)
    use_y = (an[:, 1] >= an[:, 0]) & (an[:, 1] >= an[:, 2])
    use_x = (~use_y) & (an[:, 0] >= an[:, 2])
    use_z = (~use_y) & (~use_x)
    uv[use_y, 0] = pos[use_y, 0] * inv_t + uv_off[0]
    uv[use_y, 1] = pos[use_y, 2] * inv_t + uv_off[1]
    uv[use_x, 0] = pos[use_x, 2] * inv_t + uv_off[0]
    uv[use_x, 1] = pos[use_x, 1] * inv_t + uv_off[1]
    uv[use_z, 0] = pos[use_z, 0] * inv_t + uv_off[0]
    uv[use_z, 1] = pos[use_z, 1] * inv_t + uv_off[1]
    return uv


def _merge(chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not chunks:
        z3 = np.zeros((0, 3), np.float32)
        return z3, z3, np.zeros((0, 2), np.float32), np.zeros((0,), np.uint32), np.zeros((0, 4), np.float32)
    P_l, N_l, U_l, I_l, C_l = [], [], [], [], []
    off = 0
    for p, n, u, idx, c in chunks:
        P_l.append(p.astype(np.float32))
        N_l.append(n.astype(np.float32))
        U_l.append(u.astype(np.float32))
        I_l.append(idx.astype(np.uint32) + np.uint32(off))
        C_l.append(c.astype(np.float32))
        off += len(p)
    return (
        np.concatenate(P_l, axis=0),
        np.concatenate(N_l, axis=0),
        np.concatenate(U_l, axis=0),
        np.concatenate(I_l, axis=0),
        np.concatenate(C_l, axis=0),
    )


def build_columnar_basalt_cluster_proto(
    seed: int = 9100,
    n_cols: int = 9,
    base_height_m: float = 3.2,
    col_radius_m: float = 0.44,
    tile_m: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a broad, grounded stepped basalt cliff-face buttress fused into a fractured talus scree skirt.

    Instead of isolated vertical toy prisms poking out of smooth soil, interlocking stepped hexagonal basalt
    ribs emerge organically from a wide, sloping, deeply-embedded fractured bedrock mass with dark crevice AO
    and shattered talus shoulder aprons blending cleanly into the surrounding slope.
    """
    rng = np.random.default_rng(seed)
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    ph = rng.uniform(0.0, 6.283, 8).astype(np.float32)

    # 1. Broad sloping fractured basalt bedrock skirt / talus apron (fuses columns organically into cliff slopes!)
    nu_s, nv_s = 22, 11
    us_s = np.linspace(0.0, 2.0 * math.pi, nu_s, endpoint=False, dtype=np.float32)
    vs_s = np.linspace(0.0, 1.0, nv_s, dtype=np.float32)
    rad_skirt = col_radius_m * 5.6
    h_skirt = base_height_m * 0.62
    pts_s = np.zeros((nv_s * nu_s + 1, 3), np.float32)
    pts_s[0] = [0.0, h_skirt * 0.92, 0.0]
    for j, v in enumerate(vs_s):
        # Broad terraced slope descending from fractured basalt shelf down to buried toe (-1.15 m)
        r_f = 0.14 + 0.86 * (float(v) ** 0.82)
        y_f = h_skirt * ((1.0 - float(v)) ** 1.35) - 1.15 * (float(v) ** 2.2)
        for i, u in enumerate(us_s):
            cu, su = math.cos(float(u)), math.sin(float(u))
            asym = 1.0 + 0.24 * math.cos(2.0 * float(u) + ph[0]) + 0.15 * math.sin(3.0 * float(u) + ph[1])
            step_j = 0.22 * math.tanh(2.5 * math.sin(float(v) * 8.5 + cu * 2.0 + ph[2])) * (1.0 - 0.5 * float(v))
            rr = rad_skirt * r_f * asym
            pts_s[1 + j * nu_s + i] = [cu * rr, y_f + step_j, su * rr * 0.82]
    tris_s: list[int] = []
    for i in range(nu_s):
        inext = (i + 1) % nu_s
        tris_s.extend([0, 1 + i, 1 + inext])
    for j in range(nv_s - 1):
        for i in range(nu_s):
            inext = (i + 1) % nu_s
            a, b = 1 + j * nu_s + i, 1 + j * nu_s + inext
            c, d = 1 + (j + 1) * nu_s + inext, 1 + (j + 1) * nu_s + i
            tris_s.extend([a, d, c, a, c, b])
    I_s = np.asarray(tris_s, np.uint32)
    N_s = _smooth_normals(pts_s, I_s)
    if float(np.mean(N_s[:, 1])) < 0.0:
        I_s = I_s.reshape(-1, 3)[:, ::-1].reshape(-1)
        N_s = _smooth_normals(pts_s, I_s)
    U_s = _triplanar_uv(pts_s, N_s, tile_m=tile_m * 1.2)
    ao_s = np.clip(0.56 + 0.36 * np.clip(N_s[:, 1], 0.0, 1.0), 0.44, 0.96)
    C_s = np.stack([ao_s * 0.96, ao_s * 0.97, ao_s * 1.00, np.ones_like(ao_s)], axis=-1).astype(np.float32)
    chunks.append((pts_s, N_s, U_s, I_s, C_s))

    # 2. Interlocking fractured hexagonal basalt ribs stepping down smoothly into the bedrock skirt
    step = col_radius_m * 1.62
    hex_pts = [(0.0, 0.0)]
    for k in range(6):
        a = k * (math.pi / 3.0)
        hex_pts.append((step * math.cos(a), step * math.sin(a)))
    for k in range(6):
        a = k * (math.pi / 3.0) + math.pi / 6.0
        hex_pts.append((step * 1.68 * math.cos(a), step * 1.68 * math.sin(a)))
    rng.shuffle(hex_pts)
    chosen = hex_pts[: max(5, min(n_cols, len(hex_pts)))]

    az0 = float(rng.uniform(0.0, math.pi / 3.0))
    # Shared slight geological dip tilt across the cooling joint face (not rigid vertical pencils!)
    dip_x = float(rng.uniform(-0.14, 0.14))
    dip_z = float(rng.uniform(-0.14, 0.14))
    for ci, (cx, cz) in enumerate(chosen):
        dist = math.hypot(cx, cz)
        # Organic cascading cliff profile: lower stepped outer columns merge smoothly into the bedrock skirt!
        falloff = max(0.24, 1.02 - 0.36 * (dist / max(step, 0.1)))
        h_col = base_height_m * falloff * float(rng.uniform(0.62, 1.06))
        y_bot = -1.05
        r_c = col_radius_m * float(rng.uniform(0.84, 1.18))
        n_sides = 6 if rng.random() < 0.78 else 5
        tilt_x = dip_x + float(rng.uniform(-0.06, 0.06))
        tilt_z = dip_z + float(rng.uniform(-0.06, 0.06))
        cap_nx = float(rng.uniform(-0.34, 0.34))
        cap_nz = float(rng.uniform(-0.34, 0.34))

        n_rings = 5
        verts_side, cols_side, nrms_side, uvs_side, tris = [], [], [], [], []
        ang_jit = [az0 + s * (2.0 * math.pi / n_sides) + float(rng.uniform(-0.12, 0.12)) for s in range(n_sides)]
        rad_jit = [r_c * float(rng.uniform(0.86, 1.14)) for _ in range(n_sides)]

        def _ring_pt(si: int, t: float, bevel: float = 1.0) -> np.ndarray:
            a = ang_jit[si % n_sides]
            r = rad_jit[si % n_sides] * bevel
            y_base = y_bot + t * (h_col - y_bot)
            # Weathered fracture chipping + horizontal cooling cross-joint steps
            flute = 1.0 + 0.065 * math.sin(t * 10.5 + si * 2.1 + ci) + 0.04 * math.cos(t * 19.0 - si)
            px = cx + math.cos(a) * r * flute + tilt_x * (y_base - y_bot)
            pz = cz + math.sin(a) * r * flute + tilt_z * (y_base - y_bot)
            if t > 0.86:
                y_base += cap_nx * (px - cx) + cap_nz * (pz - cz)
            return np.array([px, y_base, pz], np.float32)

        t_vals = (0.0, 0.35, 0.70, 0.92, 1.0)
        bev_vals = (1.14, 1.03, 0.99, 0.95, 0.84)
        vc = 0
        for s in range(n_sides):
            sn = (s + 1) % n_sides
            p00 = _ring_pt(s, 0.5, 1.0)
            p10 = _ring_pt(sn, 0.5, 1.0)
            edge = p10 - p00
            fn = np.array([edge[2], 0.0, -edge[0]], np.float32)
            fn /= max(float(np.linalg.norm(fn)), 1e-6)
            mid_xz = 0.5 * (p00 + p10) - np.array([cx, p00[1], cz], np.float32)
            if float(np.dot(fn, mid_xz)) < 0.0:
                fn = -fn
            face_sh = float(rng.uniform(0.70, 0.98))
            for ri in range(n_rings - 1):
                pa = _ring_pt(s, t_vals[ri], bev_vals[ri])
                pb = _ring_pt(sn, t_vals[ri], bev_vals[ri])
                pc = _ring_pt(sn, t_vals[ri + 1], bev_vals[ri + 1])
                pd = _ring_pt(s, t_vals[ri + 1], bev_vals[ri + 1])
                na = fn if ri < n_rings - 2 else (fn * 0.60 + np.array([0.0, 0.80, 0.0], np.float32))
                na = na / max(float(np.linalg.norm(na)), 1e-6)
                ao_lo = 0.56 + 0.36 * t_vals[ri]
                ao_hi = 0.56 + 0.36 * t_vals[ri + 1]
                for pt, ao_v in ((pa, ao_lo), (pb, ao_lo), (pc, ao_hi), (pd, ao_hi)):
                    verts_side.append(pt)
                    nrms_side.append(na)
                    uvs_side.append([(pt[0] + pt[2]) / tile_m + ci * 0.17, pt[1] / tile_m])
                    c_v = float(np.clip(face_sh * ao_v, 0.38, 1.04))
                    cols_side.append([c_v * 0.97, c_v * 0.98, c_v * 1.02, 1.0])
                cross_v = np.cross(pb - pa, pc - pa)
                if float(np.dot(cross_v, na)) >= 0.0:
                    tris.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                else:
                    tris.extend([vc, vc + 2, vc + 1, vc, vc + 3, vc + 2])
                vc += 4

        top_ring = [_ring_pt(s, 1.0, 0.84) for s in range(n_sides)]
        top_ctr = np.mean(top_ring, axis=0)
        top_ctr[1] += float(rng.uniform(-0.06, 0.05))
        n_top = np.array([-cap_nx, 1.0, -cap_nz], np.float32)
        n_top /= max(float(np.linalg.norm(n_top)), 1e-6)
        top_tone = float(rng.uniform(0.82, 1.06))
        c_idx = vc
        verts_side.append(top_ctr); nrms_side.append(n_top)
        uvs_side.append([top_ctr[0] / tile_m, top_ctr[2] / tile_m])
        cols_side.append([top_tone * 0.96, top_tone * 0.99, top_tone * 0.94, 1.0])
        vc += 1
        for s in range(n_sides):
            pt = top_ring[s]
            verts_side.append(pt); nrms_side.append(n_top)
            uvs_side.append([pt[0] / tile_m, pt[2] / tile_m])
            cols_side.append([top_tone * 0.90, top_tone * 0.93, top_tone * 0.90, 1.0])
        for s in range(n_sides):
            a_i = vc + s
            b_i = vc + (s + 1) % n_sides
            if float(np.dot(np.cross(verts_side[a_i] - top_ctr, verts_side[b_i] - top_ctr), n_top)) >= 0.0:
                tris.extend([c_idx, a_i, b_i])
            else:
                tris.extend([c_idx, b_i, a_i])

        chunks.append((
            np.asarray(verts_side, np.float32),
            np.asarray(nrms_side, np.float32),
            np.asarray(uvs_side, np.float32),
            np.asarray(tris, np.uint32),
            np.asarray(cols_side, np.float32),
        ))

    return _merge(chunks)


def build_sandstone_buttress_proto(
    seed: int = 9200,
    width_m: float = 6.4,
    height_m: float = 2.6,
    depth_m: float = 2.4,
    tile_m: float = 3.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a broad, sweeping, feathered Navajo sandstone cliff fin / alcove ledge (zero blocky cube corners!)."""
    rng = np.random.default_rng(seed)
    nu, nv = 26, 16
    us = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    vs = np.linspace(-0.5 * math.pi + 0.08, 0.5 * math.pi - 0.08, nv, dtype=np.float32)
    ph = rng.uniform(0.0, 6.283, 8).astype(np.float32)

    pts = np.zeros((nv * nu + 2, 3), np.float32)
    pts[0] = [0.0, -0.55 * height_m, 0.0]
    pts[nv * nu + 1] = [float(rng.uniform(-0.4, 0.4)), 0.48 * height_m, 0.0]

    for j, v in enumerate(vs):
        cv = math.cos(float(v))
        sv = math.sin(float(v))
        y_raw = sv * 0.5 * height_m
        # Crisp differential horizontal sandstone caprock overhang + deeply eroded soft shale recesses
        bed = (
            0.24 * math.tanh(2.6 * math.sin(y_raw * 3.4 + ph[0]))
            + 0.12 * math.sin(y_raw * 8.2 + ph[1])
            + (0.22 if sv > 0.22 else -0.10)
        )
        y_shaped = (0.84 * sv + 0.16 * math.tanh(sv * 2.6)) * 0.5 * height_m
        for i, u in enumerate(us):
            cu, su = math.cos(float(u)), math.sin(float(u))
            # Organic sweeping asymmetric fin taper along width so wings feather cleanly into the canyon slope!
            wing_taper = 1.0 - 0.34 * (abs(cu) ** 2.4) * max(0.0, sv + 0.4)
            joint = 1.0 + 0.14 * math.cos(2.0 * float(u) + ph[2]) + 0.09 * math.sin(3.0 * float(u) + ph[3])
            crag = 0.07 * math.sin(cu * 4.8 + y_raw * 2.4 + ph[4]) * math.cos(su * 4.2 - ph[5])
            r_mult = max(0.30, (cv ** 0.68) * (1.0 + bed) * joint + crag)
            px = cu * 0.5 * width_m * r_mult
            pz = su * 0.5 * depth_m * r_mult * (0.72 + 0.28 * (1.0 - abs(cu)))
            py = y_shaped * wing_taper - 0.16 * height_m * (abs(cu) ** 2.2)
            pts[1 + j * nu + i] = [px, py, pz]

    tris = []
    for i in range(nu):
        inext = (i + 1) % nu
        tris.extend([0, 1 + inext, 1 + i])
    for j in range(nv - 1):
        for i in range(nu):
            inext = (i + 1) % nu
            a = 1 + j * nu + i
            b = 1 + j * nu + inext
            c = 1 + (j + 1) * nu + inext
            d = 1 + (j + 1) * nu + i
            tris.extend([a, b, c, a, c, d])
    top_p = nv * nu + 1
    b_top = 1 + (nv - 1) * nu
    for i in range(nu):
        inext = (i + 1) % nu
        tris.extend([top_p, b_top + i, b_top + inext])

    I = np.asarray(tris, np.uint32)
    N = _smooth_normals(pts, I)
    U = _triplanar_uv(pts, N, tile_m=tile_m, uv_off=(float(rng.uniform()), float(rng.uniform())))

    strata_band = 0.5 + 0.5 * np.sin(pts[:, 1] * 3.4 + ph[0])
    varnish = np.clip(np.sin(pts[:, 0] * 1.7 + ph[6]) * np.cos(pts[:, 2] * 1.5 + ph[7]) - 0.22, 0.0, 1.0) * (1.0 - np.abs(N[:, 1]))
    ov_ao = np.clip(0.68 + 0.32 * (0.5 * (N[:, 1] + 1.0)), 0.52, 1.04)
    c_r = np.clip((0.92 + 0.14 * strata_band) * ov_ao * (1.0 - 0.34 * varnish), 0.36, 1.12)
    c_g = np.clip((0.84 + 0.10 * strata_band) * ov_ao * (1.0 - 0.40 * varnish), 0.30, 1.06)
    c_b = np.clip((0.78 + 0.08 * strata_band) * ov_ao * (1.0 - 0.42 * varnish), 0.26, 1.02)
    C = np.stack([c_r, c_g, c_b, np.ones_like(c_r)], axis=-1).astype(np.float32)
    return pts, N, U, I, C


def build_alpine_crag_proto(
    seed: int = 9300,
    width_m: float = 4.6,
    height_m: float = 2.0,
    depth_m: float = 3.4,
    tile_m: float = 2.6,
    snow_dust: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 4 distinct broad, grounded, weathered glacial granite bedrock forms (zero identical shark-tooth pyramids!)."""
    rng = np.random.default_rng(seed)
    variant = int(seed) % 4
    nu, nv = 22, 14
    us = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    vs = np.linspace(-0.48 * math.pi, 0.48 * math.pi, nv, dtype=np.float32)
    ph = rng.uniform(0.0, 6.283, 10).astype(np.float32)

    # Distinct glacial bedrock silhouettes: 0=whaleback slab, 1=stepped bench, 2=asymmetric cliff rib, 3=broad fractured erratic
    w_m = width_m * (1.22 if variant == 0 else (1.12 if variant == 1 else (0.95 if variant == 2 else 1.05)))
    h_m = height_m * (0.72 if variant == 0 else (0.90 if variant == 1 else (1.15 if variant == 2 else 0.85)))
    d_m = depth_m * (0.92 if variant == 0 else (1.08 if variant == 1 else (0.86 if variant == 2 else 1.10)))

    pts = np.zeros((nv * nu + 2, 3), np.float32)
    pts[0] = [0.0, -0.58 * h_m, 0.0]
    pts[nv * nu + 1] = [float(rng.uniform(-0.45, 0.45)), (0.44 if variant in (0, 1) else 0.54) * h_m, float(rng.uniform(-0.35, 0.35))]

    for j, v in enumerate(vs):
        cv = math.cos(float(v))
        sv = math.sin(float(v))
        # Broad grounded base & weathered plateau/whaleback shoulder (NOT a pointy triangular cone!)
        taper = (1.0 - (0.18 if variant in (0, 1) else 0.34) * max(0.0, sv)) * (cv ** 0.56)
        for i, u in enumerate(us):
            cu, su = math.cos(float(u)), math.sin(float(u))
            # Cleaved joint facets & stepped glacial exfoliation benches
            f1 = math.tanh(2.2 * math.cos(2.0 * float(u) + sv * 1.1 + ph[0]))
            f2 = 0.6 * math.sin(3.0 * float(u) - sv * 1.8 + ph[1])
            step_j = (0.18 if variant == 1 else 0.10) * math.tanh(2.8 * math.sin(sv * 5.2 + cu * 1.4 + ph[2]))
            rad = max(0.32, taper * (0.86 + 0.16 * f1 + 0.10 * f2 + step_j))
            # Broad flared scree-hugging base below y=0 so rock merges seamlessly into snow/terrain!
            base_fl = 1.0 + 0.28 * max(0.0, -sv) ** 1.4
            px = cu * 0.5 * w_m * rad * base_fl
            pz = su * 0.5 * d_m * rad * base_fl
            # Asymmetric glacially plucked lee face vs smoothed stoss slope
            stoss = 0.22 * h_m * cu * max(0.0, sv + 0.3) if variant in (0, 2) else 0.0
            py = (0.82 * sv + 0.18 * math.tanh(sv * 2.2)) * 0.50 * h_m + stoss + 0.08 * h_m * f1 * max(0.0, sv)
            pts[1 + j * nu + i] = [px, py, pz]

    tris = []
    for i in range(nu):
        inext = (i + 1) % nu
        tris.extend([0, 1 + inext, 1 + i])
    for j in range(nv - 1):
        for i in range(nu):
            inext = (i + 1) % nu
            a, b = 1 + j * nu + i, 1 + j * nu + inext
            c, d = 1 + (j + 1) * nu + inext, 1 + (j + 1) * nu + i
            tris.extend([a, b, c, a, c, d])
    top_p = nv * nu + 1
    b_top = 1 + (nv - 1) * nu
    for i in range(nu):
        inext = (i + 1) % nu
        tris.extend([top_p, b_top + i, b_top + inext])

    I = np.asarray(tris, np.uint32)
    N = _smooth_normals(pts, I)
    U = _triplanar_uv(pts, N, tile_m=tile_m, uv_off=(float(rng.uniform()), float(rng.uniform())))

    ao = np.clip(0.58 + 0.42 * (0.5 * (N[:, 1] + 1.0)), 0.46, 1.02)
    sn = np.clip((N[:, 1] - 0.52) / 0.32, 0.0, 1.0) * float(np.clip(snow_dust, 0.0, 1.0))
    c_r = ao * 0.90 * (1.0 - sn) + 1.06 * sn
    c_g = ao * 0.91 * (1.0 - sn) + 1.08 * sn
    c_b = ao * 0.94 * (1.0 - sn) + 1.12 * sn
    C = np.stack([c_r, c_g, c_b, np.ones_like(c_r)], axis=-1).astype(np.float32)
    return pts, N, U, I, C


def build_coastal_driftwood_proto(
    seed: int = 9400,
    length_m: float = 3.8,
    radius_m: float = 0.16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a gnarled, salt-bleached coastal driftwood log with crooked limb fork & splintered ends."""
    rng = np.random.default_rng(seed)
    chunks = []

    def _sweep_branch(pts_c: np.ndarray, rads: np.ndarray, ns: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        K = len(pts_c)
        P = np.empty((K * (ns + 1) + 2, 3), np.float32)
        U = np.empty((K * (ns + 1) + 2, 2), np.float32)
        C = np.ones((K * (ns + 1) + 2, 4), np.float32)
        s_acc = 0.0
        for i in range(K):
            if i > 0:
                s_acc += float(np.linalg.norm(pts_c[i] - pts_c[i - 1]))
            tng = pts_c[min(i + 1, K - 1)] - pts_c[max(i - 1, 0)]
            tng /= max(float(np.linalg.norm(tng)), 1e-6)
            ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(float(tng[1])) < 0.85 else np.array([1.0, 0.0, 0.0], np.float32)
            u_ax = np.cross(tng, ref); u_ax /= max(float(np.linalg.norm(u_ax)), 1e-6)
            v_ax = np.cross(tng, u_ax)
            r = float(rads[i])
            for j in range(ns + 1):
                a = (j / float(ns)) * 2.0 * math.pi
                flute = 1.0 + 0.10 * math.sin(a * 4.0 + s_acc * 1.6)
                off = (u_ax * math.cos(a) + v_ax * math.sin(a)) * (r * flute)
                idx = i * (ns + 1) + j
                P[idx] = pts_c[i] + off
                U[idx] = [j / float(ns), s_acc * 0.65]
                # Salt-bleached silver-grey top weathering, damp darker underside
                up_f = max(0.0, float(off[1]) / max(r, 1e-4))
                sh = 0.72 + 0.44 * up_f
                C[idx] = [sh * 1.04, sh * 1.02, sh * 0.98, 1.0]
        c0 = K * (ns + 1)
        c1 = c0 + 1
        P[c0] = pts_c[0]
        P[c1] = pts_c[-1]
        U[c0] = [0.5, 0.0]; U[c1] = [0.5, 1.0]
        C[c0] = [0.68, 0.64, 0.58, 1.0]; C[c1] = [0.68, 0.64, 0.58, 1.0]
        tris = []
        cols = ns + 1
        for i in range(K - 1):
            for j in range(ns):
                a, b = i * cols + j, i * cols + j + 1
                c, d = (i + 1) * cols + j, (i + 1) * cols + j + 1
                tris.extend([a, b, c, b, d, c])
        for j in range(ns):
            tris.extend([c0, j + 1, j])
            b1 = (K - 1) * cols + j
            tris.extend([c1, b1, b1 + 1])
        I = np.asarray(tris, np.uint32)
        return P, _smooth_normals(P, I), U, I, C

    K = 10
    ts = np.linspace(-0.5, 0.5, K, dtype=np.float32)
    bend_z = float(rng.uniform(-0.35, 0.35))
    arch_y = float(rng.uniform(0.04, 0.16))
    main_pts = np.stack([
        ts * length_m,
        radius_m * 0.62 + arch_y * np.cos(ts * math.pi) + 0.04 * np.sin(ts * 9.0),
        bend_z * np.sin(ts * math.pi),
    ], axis=-1).astype(np.float32)
    main_rads = (radius_m * (1.12 - 0.45 * (ts + 0.5))).astype(np.float32)
    chunks.append(_sweep_branch(main_pts, main_rads, ns=10))

    # 1-2 broken weathered root/branch forks jutting organically
    for fi in range(2):
        idx_f = 2 if fi == 0 else 6
        p0 = main_pts[idx_f]
        sgn = 1.0 if fi == 0 else -1.0
        f_len = length_m * float(rng.uniform(0.22, 0.34))
        b_pts = np.array([
            p0,
            p0 + np.array([0.4 * f_len * sgn, 0.18 * f_len, 0.35 * f_len * sgn], np.float32),
            p0 + np.array([0.85 * f_len * sgn, 0.28 * f_len, 0.62 * f_len * sgn], np.float32),
        ], np.float32)
        b_rads = np.array([main_rads[idx_f] * 0.58, main_rads[idx_f] * 0.38, main_rads[idx_f] * 0.14], np.float32)
        chunks.append(_sweep_branch(b_pts, b_rads, ns=7))

    return _merge(chunks)


def build_urban_parked_vehicle_proto(
    style: str = "sedan",
    paint_rgb: tuple[float, float, float] = (0.18, 0.21, 0.26),
    seed: int = 9500,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build a smoothly sculpted 1:1 m multi-part parked city vehicle (`sedan`, `suv`, `van`) facing `+Z`.

    Features curved automotive fenders/hood/roofline across 9 cross-section stations, body-colored A/B/C
    window pillars framing inset tinted glass, beveled 24-sided tires with 5-spoke metallic alloy rims,
    dark wheel-well recesses, grille/bumper trim, door handles, and crisp headlights/taillights.
    Returns dict with keys: `'body'`, `'glass'`, `'metal'`, `'tire'`, `'head_light'`, `'tail_light'`.
    """
    del seed

    def _box(cx: float, y0: float, cz: float, sx: float, sy: float, sz: float, col_rgba: tuple[float, float, float, float], tile: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hx, hz, y1 = 0.5 * sx, 0.5 * sz, y0 + sy
        faces = [
            ([[cx - hx, y0, cz + hz], [cx + hx, y0, cz + hz], [cx + hx, y1, cz + hz], [cx - hx, y1, cz + hz]], [0, 0, 1], sx, sy),
            ([[cx + hx, y0, cz - hz], [cx - hx, y0, cz - hz], [cx - hx, y1, cz - hz], [cx + hx, y1, cz - hz]], [0, 0, -1], sx, sy),
            ([[cx + hx, y0, cz + hz], [cx + hx, y0, cz - hz], [cx + hx, y1, cz - hz], [cx + hx, y1, cz + hz]], [1, 0, 0], sz, sy),
            ([[cx - hx, y0, cz - hz], [cx - hx, y0, cz + hz], [cx - hx, y1, cz + hz], [cx - hx, y1, cz - hz]], [-1, 0, 0], sz, sy),
            ([[cx - hx, y1, cz + hz], [cx + hx, y1, cz + hz], [cx + hx, y1, cz - hz], [cx - hx, y1, cz - hz]], [0, 1, 0], sx, sz),
            ([[cx - hx, y0, cz - hz], [cx + hx, y0, cz - hz], [cx + hx, y0, cz + hz], [cx - hx, y0, cz + hz]], [0, -1, 0], sx, sz),
        ]
        P, N, U, I = [], [], [], []
        for cs, nm, us, vs in faces:
            b = len(P)
            P.extend(cs); N.extend([nm] * 4)
            U.extend([[0, 0], [us / tile, 0], [us / tile, vs / tile], [0, vs / tile]])
            I.extend([b, b + 1, b + 2, b, b + 2, b + 3])
        P_a = np.asarray(P, np.float32)
        C_a = np.tile(np.asarray(col_rgba, np.float32), (len(P_a), 1))
        return P_a, np.asarray(N, np.float32), np.asarray(U, np.float32), np.asarray(I, np.uint32), C_a

    def _pillar(p0: tuple[float, float, float], p1: tuple[float, float, float], rad: float, col_rgba: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a0 = np.asarray(p0, np.float32)
        a1 = np.asarray(p1, np.float32)
        t = a1 - a0
        t /= max(float(np.linalg.norm(t)), 1e-6)
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(float(t[0])) < 0.8 else np.array([0.0, 1.0, 0.0], np.float32)
        u_ax = np.cross(t, ref); u_ax /= max(float(np.linalg.norm(u_ax)), 1e-6)
        v_ax = np.cross(t, u_ax)
        ns = 6
        P, I = [], []
        for base in (a0, a1):
            for i in range(ns):
                ang = i * (2.0 * math.pi / ns)
                P.append(base + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * rad)
        for i in range(ns):
            inext = (i + 1) % ns
            I.extend([i, inext, ns + inext, i, ns + inext, ns + i])
        P_a = np.asarray(P, np.float32)
        I_a = np.asarray(I, np.uint32)
        N_a = _smooth_normals(P_a, I_a)
        U_a = _triplanar_uv(P_a, N_a, tile_m=0.8)
        C_a = np.tile(np.asarray(col_rgba, np.float32), (len(P_a), 1))
        return P_a, N_a, U_a, I_a, C_a

    def _sculpted_shell(
        profile_zy: list[tuple[float, float]],
        half_w: float,
        taper_top: float,
        nose_taper: float,
        col_rgba: tuple[float, float, float, float],
        crown_amp: float = 0.055,
        wheel_arches: tuple[float, float, float] | None = None,  # (wb_z, w_rad, y_floor)
        hood_z_start: float = 99.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """High-resolution smooth automotive body shell with aerodynamic planform, shoulder crease & sculpted wheel arches."""
        raw_p = np.asarray(profile_zy, np.float32)
        # Upsample profile along perimeter so hood/nose/bumpers curve smoothly (no 11-segment PlayStation slab nose!)
        pts_up: list[list[float]] = []
        n_raw = len(raw_p)
        for pi in range(n_raw):
            p0 = raw_p[pi]
            p1 = raw_p[(pi + 1) % n_raw]
            seg_d = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            n_sub = max(1, min(6, int(math.ceil(seg_d / 0.28))))
            for si in range(n_sub):
                t = si / float(n_sub)
                pts_up.append([float(p0[0] + (p1[0] - p0[0]) * t), float(p0[1] + (p1[1] - p0[1]) * t)])
        pts_p = np.asarray(pts_up, np.float32)
        y_min, y_max = float(pts_p[:, 1].min()), float(pts_p[:, 1].max())
        z_min, z_max = float(pts_p[:, 0].min()), float(pts_p[:, 0].max())
        z_mid = 0.5 * (z_min + z_max)
        z_half = max(0.5 * (z_max - z_min), 0.1)
        # 13 X-stations for silky curved automotive hood crown, shoulder crease, tumblehome & rounded bumper corners
        xs_frac = (-1.0, -0.985, -0.94, -0.85, -0.70, -0.42, 0.0, 0.42, 0.70, 0.85, 0.94, 0.985, 1.0)
        m = len(pts_p)
        P_list, I_list = [], []
        for xf in xs_frac:
            ax = abs(xf)
            for z_v, y_v in pts_p:
                yt = (y_v - y_min) / max(y_max - y_min, 1e-4)
                zt = abs(z_v - z_mid) / z_half
                # Smooth aerodynamic wrap-around nose/tail taper (modern rounded front & rear corners!)
                nose_w = nose_taper * (1.28 if z_v > z_mid else 1.0)
                plan_t = 1.0 - nose_w * (max(0.0, zt - 0.52) / 0.48) ** 1.85
                rocker_pinch = 1.0 - 0.075 * (1.0 - min(1.0, yt * 3.8))
                # Subtle modern automotive shoulder/beltline flare around yt ~ 0.72
                belt_flare = 1.0 + 0.028 * math.exp(-((yt - 0.72) / 0.18) ** 2)
                shoulder_round = 1.0 - taper_top * (yt ** 1.50)
                w_cur = half_w * plan_t * rocker_pinch * belt_flare * shoulder_round

                # Sculpted curved wheel-arch cutouts & flared fender eyebrows!
                arch_y_lift = 0.0
                if wheel_arches is not None and ax > 0.72:
                    wb_z_a, w_rad_a, _y_fl = wheel_arches
                    r_arch = w_rad_a * 1.18
                    for sz_a in (-wb_z_a, wb_z_a):
                        dz_a = abs(float(z_v) - sz_a)
                        if dz_a < r_arch * 1.24:
                            # Smooth semicircular fender flare eyebrow around wheel opening
                            arch_h = w_rad_a + math.sqrt(max(0.0, r_arch * r_arch - min(dz_a, r_arch) ** 2))
                            if float(y_v) < arch_h + 0.08:
                                blend_x = (ax - 0.72) / 0.28
                                if dz_a < r_arch * 0.96 and float(y_v) < arch_h:
                                    # Tuck lower rocker edge smoothly UP to form real curved wheel-arch opening!
                                    if yt < 0.22:
                                        arch_y_lift = max(arch_y_lift, (arch_h - float(y_v)) * blend_x * 0.92)
                                    else:
                                        w_cur *= (1.0 - 0.08 * blend_x)
                                # Subtle outward stamped fender eyebrow lip around wheel opening
                                dist_rim = abs(math.hypot(dz_a, max(0.0, float(y_v) - w_rad_a)) - r_arch * 1.04)
                                if dist_rim < 0.10:
                                    w_cur += 0.028 * (1.0 - dist_rim / 0.10) * blend_x

                # Smooth transverse hood/roof curvature + gentle hood power-dome crease + corner drop
                hood_bulge = 0.018 * math.exp(-((ax - 0.56) / 0.18) ** 2) if (z_v > hood_z_start and yt > 0.68) else 0.0
                crown_y = crown_amp * (1.0 - ax * ax) * (0.28 + 0.72 * yt) + hood_bulge - (0.032 if ax > 0.96 and yt > 0.80 else 0.0)
                # Swept rounded wrap-around front bumper & nose curvature!
                corner_z = -0.18 * (ax ** 2.1) * np.sign(z_v - z_mid) * (max(0.0, zt - 0.48) / 0.52)
                P_list.append([xf * w_cur, y_v + crown_y + arch_y_lift, z_v + corner_z])
        for si in range(len(xs_frac) - 1):
            for pi in range(m):
                pn = (pi + 1) % m
                a, b = si * m + pi, si * m + pn
                c, d = (si + 1) * m + pn, (si + 1) * m + pi
                I_list.extend([a, b, c, a, c, d])
        ctr_zy = pts_p.mean(axis=0)
        for side_i, si in ((-1.0, 0), (1.0, len(xs_frac) - 1)):
            c_id = len(P_list)
            yt_c = (ctr_zy[1] - y_min) / max(y_max - y_min, 1e-4)
            P_list.append([side_i * half_w * (1.0 - taper_top * (yt_c ** 1.50)), float(ctr_zy[1]), float(ctr_zy[0])])
            for pi in range(m):
                pn = (pi + 1) % m
                v0, v1 = si * m + pi, si * m + pn
                I_list.extend([c_id, v0, v1] if side_i > 0 else [c_id, v1, v0])
        P_a = np.asarray(P_list, np.float32)
        I_a = np.asarray(I_list, np.uint32)
        tri = I_a.reshape(-1, 3)
        fn = np.cross(P_a[tri[:, 1]] - P_a[tri[:, 0]], P_a[tri[:, 2]] - P_a[tri[:, 0]])
        fc = P_a[tri].mean(axis=1) - np.array([0.0, 0.5 * (y_min + y_max), float(ctr_zy[0])], np.float32)
        flip = np.sum(fn * fc, axis=-1) < 0.0
        if bool(flip.any()):
            tmp = tri[flip, 1].copy()
            tri[flip, 1] = tri[flip, 2]
            tri[flip, 2] = tmp
        I_a = tri.reshape(-1)
        N_a = _smooth_normals(P_a, I_a)
        U_a = _triplanar_uv(P_a, N_a, tile_m=1.4)
        sh = np.clip(0.84 + 0.20 * N_a[:, 1], 0.64, 1.06)
        C_a = np.stack([col_rgba[0] * sh, col_rgba[1] * sh, col_rgba[2] * sh, np.ones_like(sh)], axis=-1).astype(np.float32)
        return P_a, N_a, U_a, I_a, C_a

    def _wheel_assembly(cx: float, cy: float, cz: float, rad: float, width: float, side_sgn: float) -> tuple[list, list]:
        """Beveled 24-sided rubber tire + recessed dark rotor + 5-spoke brushed alloy rim."""
        ns = 24
        hw = 0.5 * width
        # 4-ring beveled rubber tire profile (inner shoulder, outer tread L, outer tread R, outer shoulder)
        rings = [
            (cx - hw, rad * 0.62), (cx - hw, rad * 0.94), (cx - hw * 0.82, rad),
            (cx + hw * 0.82, rad), (cx + hw, rad * 0.94), (cx + hw, rad * 0.62),
        ]
        P, I = [], []
        for rx_c, r_c in rings:
            for i in range(ns):
                a = (i / float(ns)) * 2.0 * math.pi
                P.append([rx_c, cy + r_c * math.sin(a), cz + r_c * math.cos(a)])
        for ri in range(len(rings) - 1):
            for i in range(ns):
                inext = (i + 1) % ns
                a, b = ri * ns + i, ri * ns + inext
                c, d = (ri + 1) * ns + inext, (ri + 1) * ns + i
                I.extend([a, b, c, a, c, d])
        # Close inner hub disc
        c_in = len(P); P.append([cx - side_sgn * hw * 0.35, cy, cz])
        c_out = len(P); P.append([cx + side_sgn * hw * 0.38, cy, cz])
        b_in = 0 if side_sgn > 0 else (len(rings) - 1) * ns
        b_out = (len(rings) - 1) * ns if side_sgn > 0 else 0
        for i in range(ns):
            inext = (i + 1) % ns
            I.extend([c_in, b_in + inext, b_in + i] if side_sgn > 0 else [c_in, b_in + i, b_in + inext])
            I.extend([c_out, b_out + i, b_out + inext] if side_sgn > 0 else [c_out, b_out + inext, b_out + i])
        P_a = np.asarray(P, np.float32)
        I_a = np.asarray(I, np.uint32)
        tri = I_a.reshape(-1, 3)
        fn = np.cross(P_a[tri[:, 1]] - P_a[tri[:, 0]], P_a[tri[:, 2]] - P_a[tri[:, 0]])
        fc = P_a[tri].mean(axis=1) - np.array([cx, cy, cz], np.float32)
        flip = np.sum(fn * fc, axis=-1) < 0.0
        if bool(flip.any()):
            tmp = tri[flip, 1].copy(); tri[flip, 1] = tri[flip, 2]; tri[flip, 2] = tmp
        I_a = tri.reshape(-1)
        N_a = _smooth_normals(P_a, I_a)
        tire_chunk = (P_a, N_a, _triplanar_uv(P_a, N_a, tile_m=0.5), I_a, np.tile(np.array([0.055, 0.056, 0.062, 1.0], np.float32), (len(P_a), 1)))

        # Outer alloy rim barrel + hub cap + 5 crisp radial alloy spokes
        x_face = cx + side_sgn * hw * 0.86
        r_rim = rad * 0.64
        met_chunks = [_box(x_face - side_sgn * 0.02, cy - r_rim * 0.24, cz, 0.05, r_rim * 0.48, r_rim * 0.48, (0.76, 0.78, 0.81, 1.0), tile=0.4)]
        for sk in range(5):
            ang = sk * (2.0 * math.pi / 5.0) + 0.3
            p0 = (x_face - side_sgn * 0.02, cy, cz)
            p1 = (x_face + side_sgn * 0.01, cy + math.sin(ang) * r_rim * 0.92, cz + math.cos(ang) * r_rim * 0.92)
            met_chunks.append(_pillar(p0, p1, rad * 0.075, (0.78, 0.80, 0.84, 1.0)))
        # Rim outer ring segments
        for sk in range(12):
            a0 = sk * (2.0 * math.pi / 12.0)
            a1 = (sk + 1) * (2.0 * math.pi / 12.0)
            p0 = (x_face + side_sgn * 0.015, cy + math.sin(a0) * r_rim, cz + math.cos(a0) * r_rim)
            p1 = (x_face + side_sgn * 0.015, cy + math.sin(a1) * r_rim, cz + math.cos(a1) * r_rim)
            met_chunks.append(_pillar(p0, p1, rad * 0.055, (0.74, 0.77, 0.80, 1.0)))
        return [tire_chunk], met_chunks

    st = style.lower()
    pr, pg, pb = (float(paint_rgb[0]), float(paint_rgb[1]), float(paint_rgb[2]))
    body_c = (pr, pg, pb, 1.0)
    dark_trim = (0.09, 0.095, 0.105, 1.0)

    if st == "suv":
        half_w, w_rad, wb_z = 0.94, 0.37, 1.42
        lower_prof = [
            (-2.22, 0.32), (2.22, 0.32), (2.34, 0.44), (2.35, 0.66), (2.26, 0.90),
            (2.05, 1.02), (1.16, 1.08), (-2.04, 1.10), (-2.26, 1.02), (-2.33, 0.74), (-2.30, 0.46),
        ]
        # Inset dark cabin greenhouse + outer body roof cap & pillars!
        glass_prof = [(-1.90, 1.05), (1.10, 1.05), (0.48, 1.66), (-1.62, 1.66)]
        roof_prof = [(-1.72, 1.63), (0.52, 1.63), (0.44, 1.73), (-1.66, 1.73)]
        pillars = [
            ((1.10, 1.05), (0.48, 1.66), 0.048),    # A-pillar
            ((-0.18, 1.06), (-0.22, 1.66), 0.052),  # B-pillar
            ((-1.10, 1.06), (-1.04, 1.66), 0.056),  # C-pillar
            ((-1.92, 1.06), (-1.66, 1.66), 0.072),  # D-pillar
        ]
        len_f, len_r = 2.34, -2.33
        mirror_yz = (1.08, 0.74)
    elif st == "van":
        half_w, w_rad, wb_z = 0.98, 0.36, 1.56
        lower_prof = [
            (-2.48, 0.30), (2.38, 0.30), (2.50, 0.44), (2.52, 0.74), (2.44, 1.04),
            (2.26, 1.18), (1.66, 1.24), (-2.44, 1.24), (-2.54, 1.12), (-2.56, 0.68), (-2.52, 0.42),
        ]
        glass_prof = [(0.56, 1.20), (1.64, 1.20), (1.08, 1.98), (0.56, 1.98)]
        roof_prof = [(-2.48, 1.20), (0.64, 1.20), (0.64, 2.04), (1.08, 2.04), (1.02, 2.12), (-2.38, 2.12), (-2.50, 1.96)]
        pillars = [
            ((1.62, 1.20), (1.06, 2.00), 0.052),
            ((0.60, 1.20), (0.60, 2.00), 0.060),
        ]
        len_f, len_r = 2.52, -2.56
        mirror_yz = (1.28, 1.28)
    else:  # sleek modern aerodynamic fastback sedan (curved sloping hood & rounded bumper fascia!)
        half_w, w_rad, wb_z = 0.91, 0.33, 1.38
        lower_prof = [
            (-2.14, 0.23), (2.10, 0.23), (2.26, 0.31), (2.34, 0.45), (2.31, 0.60),
            (2.14, 0.72), (1.68, 0.84), (1.04, 0.94), (-1.68, 0.96), (-2.12, 0.90), (-2.28, 0.76), (-2.30, 0.50), (-2.22, 0.32),
        ]
        glass_prof = [(-1.50, 0.91), (0.98, 0.91), (0.30, 1.43), (-0.96, 1.43)]
        roof_prof = [(-1.04, 1.40), (0.36, 1.40), (0.24, 1.48), (-0.96, 1.48)]
        pillars = [
            ((0.98, 0.91), (0.31, 1.43), 0.040),    # sleek raked A-pillar
            ((-0.12, 0.92), (-0.16, 1.43), 0.044),  # B-pillar
            ((-1.50, 0.91), (-0.98, 1.43), 0.062),  # fastback C-pillar
        ]
        len_f, len_r = 2.34, -2.30
        mirror_yz = (0.95, 0.68)

    hood_z0 = 1.02 if st == "sedan" else (1.10 if st == "suv" else 1.62)
    body_chunks = [
        _sculpted_shell(
            lower_prof, half_w, taper_top=0.06, nose_taper=0.18, col_rgba=body_c, crown_amp=0.055,
            wheel_arches=(wb_z, w_rad, lower_prof[0][1]), hood_z_start=hood_z0,
        ),
        _sculpted_shell(roof_prof, half_w * 0.79, taper_top=0.11, nose_taper=0.12, col_rgba=body_c, crown_amp=0.045),
    ]
    # Body-colored A/B/C pillars wrapping cleanly around inset glass cabin!
    for (z0, y0), (z1, y1), prad in pillars:
        for sx in (-1.0, 1.0):
            body_chunks.append(_pillar((sx * half_w * 0.82, y0, z0), (sx * half_w * 0.74, y1, z1), prad, body_c))
    # Side mirrors with angled stalks + subtle door handles + sculpted fender brow ridges
    for sx in (-1.0, 1.0):
        body_chunks.append(_pillar(
            (sx * (half_w * 0.88), mirror_yz[0] - 0.03, mirror_yz[1] + 0.03),
            (sx * (half_w + 0.03), mirror_yz[0] + 0.02, mirror_yz[1]),
            0.022, dark_trim,
        ))
        body_chunks.append(_box(sx * (half_w + 0.075), mirror_yz[0], mirror_yz[1], 0.14, 0.095, 0.14, body_c))
        body_chunks.append(_box(sx * (half_w * 0.96), mirror_yz[0] - 0.12, 0.08, 0.04, 0.035, 0.16, dark_trim))
        if st != "van":
            body_chunks.append(_box(sx * (half_w * 0.96), mirror_yz[0] - 0.12, -0.72, 0.04, 0.035, 0.16, dark_trim))

    # Inset tinted greenhouse glass (slightly narrower than body pillars so pillars frame glass cleanly!)
    glass_chunks = [
        _sculpted_shell(glass_prof, half_w * 0.81, taper_top=0.13, nose_taper=0.08, col_rgba=(0.045, 0.060, 0.078, 1.0), crown_amp=0.035),
    ]
    # Sunken dark radiator grille tucked smoothly into nose contour + slim chrome surround, air splitter, dual exhausts & plates
    gy_lo = 0.42 if st == "sedan" else (0.48 if st == "suv" else 0.58)
    g_w = half_w * 0.86
    metal_chunks = [
        _box(0.0, gy_lo, len_f - 0.07, g_w, 0.18, 0.06, (0.045, 0.048, 0.055, 1.0)),
        # Slim subtle chrome grille surround & 2 fine horizontal louvers tucked flush (NOT thick protruding bars!)
        _box(0.0, gy_lo + 0.175, len_f - 0.05, g_w + 0.03, 0.014, 0.03, (0.72, 0.75, 0.79, 1.0)),
        _box(0.0, gy_lo - 0.005, len_f - 0.05, g_w + 0.03, 0.014, 0.03, (0.72, 0.75, 0.79, 1.0)),
        _box(0.0, gy_lo + 0.062, len_f - 0.045, g_w * 0.92, 0.012, 0.02, (0.28, 0.30, 0.34, 1.0)),
        _box(0.0, gy_lo + 0.118, len_f - 0.045, g_w * 0.94, 0.012, 0.02, (0.28, 0.30, 0.34, 1.0)),
        _box(0.0, gy_lo + 0.088, len_f - 0.036, 0.085, 0.048, 0.018, (0.82, 0.84, 0.88, 1.0)),
        # Lower dark aerodynamic air splitter & rear diffuser skirt
        _box(0.0, 0.24, len_f - 0.09, half_w * 1.24, 0.08, 0.08, dark_trim),
        _box(0.0, 0.24, len_r + 0.06, half_w * 1.38, 0.09, 0.08, dark_trim),
        # Twin brushed-steel rear exhaust tips
        _box(half_w * 0.50, 0.24, len_r + 0.01, 0.10, 0.058, 0.09, (0.62, 0.64, 0.68, 1.0)),
        _box(-half_w * 0.50, 0.24, len_r + 0.01, 0.10, 0.058, 0.09, (0.62, 0.64, 0.68, 1.0)),
        # Rear & front license plates tucked cleanly into bumper recess
        _box(0.0, 0.50 if st != "van" else 0.64, len_r + 0.01, 0.34, 0.15, 0.025, (0.84, 0.84, 0.80, 1.0)),
        _box(0.0, 0.31 if st != "van" else 0.42, len_f - 0.04, 0.31, 0.13, 0.025, (0.84, 0.84, 0.80, 1.0)),
    ]
    # Windshield wiper blades resting at cowl base
    cowl_z = 1.06 if st == "sedan" else (1.14 if st == "suv" else 1.64)
    cowl_y = 0.96 if st == "sedan" else (1.09 if st == "suv" else 1.24)
    metal_chunks.append(_pillar((-0.52, cowl_y + 0.01, cowl_z - 0.02), (0.04, cowl_y + 0.03, cowl_z - 0.05), 0.012, (0.06, 0.06, 0.065, 1.0)))
    metal_chunks.append(_pillar((0.02, cowl_y + 0.01, cowl_z - 0.02), (0.56, cowl_y + 0.03, cowl_z - 0.05), 0.012, (0.06, 0.06, 0.065, 1.0)))
    # Subtle roof rails on SUVs
    if st == "suv":
        for sx in (-1.0, 1.0):
            metal_chunks.append(_box(sx * half_w * 0.68, 1.72, -0.58, 0.05, 0.05, 1.85, (0.24, 0.25, 0.28, 1.0)))

    # 4 beveled 24-sided rubber tires + recessed 5-spoke metallic alloy rims + dark wheel-well backing arches
    tire_chunks = []
    for sx in (-1.0, 1.0):
        for sz in (-wb_z, wb_z):
            t_c, m_c = _wheel_assembly(sx * (half_w - 0.10), w_rad, sz, w_rad, 0.23, sx)
            tire_chunks.extend(t_c)
            metal_chunks.extend(m_c)
            # Dark wheel-well backing liner so wheel sits deep inside shadowed arch
            tire_chunks.append(_box(sx * (half_w - 0.24), w_rad * 0.45, sz, 0.14, w_rad * 1.22, w_rad * 2.15, (0.03, 0.03, 0.035, 1.0)))

    # Recessed 3D cabin interior (visible through tinted glazing: dash, steering wheel, bucket seats, headrests, console)
    int_c = (0.12, 0.125, 0.138, 1.0)
    seat_c = (0.16, 0.165, 0.180, 1.0)
    y_cab_lo = 0.72 if st == "sedan" else (0.84 if st == "suv" else 1.00)
    z_dash = 0.76 if st == "sedan" else (0.84 if st == "suv" else 1.38)
    z_fseat = 0.06 if st == "sedan" else (0.12 if st == "suv" else 0.86)
    # Sculpted dashboard + instrument binnacle + center console
    tire_chunks.append(_box(0.0, y_cab_lo + 0.08, z_dash, half_w * 1.42, 0.24, 0.34, int_c))
    tire_chunks.append(_box(0.32, y_cab_lo + 0.28, z_dash - 0.02, 0.34, 0.09, 0.22, int_c))
    tire_chunks.append(_box(0.0, y_cab_lo - 0.04, z_fseat + 0.20, 0.22, 0.28, 0.82, int_c))
    # Tilted steering column + octagonal steering wheel rim (driver side +X)
    sw_cx, sw_cy, sw_cz = 0.34, y_cab_lo + 0.31, z_dash - 0.22
    tire_chunks.append(_pillar((sw_cx, sw_cy - 0.06, z_dash), (sw_cx, sw_cy, sw_cz), 0.032, int_c))
    r_sw = 0.155
    for k_sw in range(10):
        a0 = k_sw * (2.0 * math.pi / 10.0)
        a1 = (k_sw + 1) * (2.0 * math.pi / 10.0)
        p0 = (sw_cx + math.cos(a0) * r_sw, sw_cy + math.sin(a0) * r_sw * 0.92, sw_cz - math.sin(a0) * r_sw * 0.38)
        p1 = (sw_cx + math.cos(a1) * r_sw, sw_cy + math.sin(a1) * r_sw * 0.92, sw_cz - math.sin(a1) * r_sw * 0.38)
        tire_chunks.append(_pillar(p0, p1, 0.018, (0.08, 0.08, 0.09, 1.0)))
    # Interior rearview mirror suspended from upper windshield header
    y_mir_in = 1.32 if st == "sedan" else (1.55 if st == "suv" else 1.88)
    tire_chunks.append(_box(0.0, y_mir_in, z_dash - 0.18, 0.21, 0.06, 0.04, (0.09, 0.09, 0.10, 1.0)))
    # Front bucket seats + angled seatbacks + raised headrests
    for sx_s in (-0.36, 0.36):
        tire_chunks.append(_box(sx_s, y_cab_lo - 0.04, z_fseat + 0.10, 0.44, 0.12, 0.44, seat_c))
        tire_chunks.append(_box(sx_s, y_cab_lo + 0.06, z_fseat - 0.12, 0.42, 0.46, 0.12, seat_c))
        tire_chunks.append(_box(sx_s, y_cab_lo + 0.54, z_fseat - 0.14, 0.22, 0.16, 0.10, (0.19, 0.195, 0.21, 1.0)))
    # Rear bench + twin headrests on sedans and SUVs
    if st != "van":
        z_rseat = -0.84 if st == "sedan" else -0.96
        tire_chunks.append(_box(0.0, y_cab_lo - 0.02, z_rseat + 0.12, half_w * 1.32, 0.14, 0.44, seat_c))
        tire_chunks.append(_box(0.0, y_cab_lo + 0.08, z_rseat - 0.12, half_w * 1.30, 0.44, 0.13, seat_c))
        for sx_h in (-0.38, 0.38):
            tire_chunks.append(_box(sx_h, y_cab_lo + 0.53, z_rseat - 0.13, 0.21, 0.14, 0.09, (0.19, 0.195, 0.21, 1.0)))

    hy_l = 0.56 if st == "sedan" else (0.74 if st == "suv" else 0.86)
    # Unified sleek contoured headlamp & ruby taillamp housings (wrapped seamlessly onto nose/tail in _dressed_vehicle!)
    head_chunks, tail_chunks = [], []
    for sx_l in (-1.0, 1.0):
        # Shallow flush satin bezel surround + single unified headlamp lens (no disjoint protruding side box!)
        metal_chunks.append(_box(sx_l * half_w * 0.58, hy_l - 0.004, len_f - 0.11, 0.355, 0.080, 0.036, (0.20, 0.22, 0.25, 1.0)))
        head_chunks.append(_box(sx_l * half_w * 0.58, hy_l + 0.002, len_f - 0.09, 0.340, 0.068, 0.032, (0.94, 0.96, 0.98, 1.0)))
        # Unified swept ruby taillamp bezel + lens
        metal_chunks.append(_box(sx_l * half_w * 0.59, hy_l + 0.095, len_r + 0.11, 0.395, 0.088, 0.036, (0.14, 0.035, 0.035, 1.0)))
        tail_chunks.append(_box(sx_l * half_w * 0.59, hy_l + 0.100, len_r + 0.09, 0.378, 0.074, 0.032, (0.74, 0.038, 0.032, 1.0)))
    return {
        "body": _merge(body_chunks),
        "glass": _merge(glass_chunks),
        "metal": _merge(metal_chunks),
        "tire": _merge(tire_chunks),
        "head_light": _merge(head_chunks),
        "tail_light": _merge(tail_chunks),
    }


def build_waterfall_cliff_ledge_proto(
    seed: int = 9600,
    width_m: float = 8.4,
    drop_m: float = 4.6,
    overhang_m: float = 1.35,
    tile_m: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a rugged fractured mossy wet-basalt waterfall headwall & plunge-pool boulder cascade.

    Replaces any thin curved awning/eyebrow sheet with:
      1. A narrow, deeply recessed dark wet basalt backing wall strictly behind the falling water curtain
         (so zero artificial arched hood protrudes past the waterfall flanks), and
      2. Asymmetric stacked fractured mossy volcanic basalt cliff blocks & plunge-pool boulders that lock
         seamlessly into the surrounding terraced basalt canyon wall.
    """
    rng = np.random.default_rng(seed)
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    ph = rng.uniform(0.0, 6.283, 10).astype(np.float32)

    # 1. Narrow recessed wet-basalt spillway backing face strictly behind the falling cascade (zero flanking hood!)
    chute_w = max(2.8, 0.44 * float(width_m))
    nx_g, ny_g = 22, 18
    xs = np.linspace(-0.5 * chute_w, 0.5 * chute_w, nx_g, dtype=np.float32)
    s_vals = np.linspace(0.0, 1.0, ny_g, dtype=np.float32)
    pts_f = np.zeros((ny_g, nx_g, 3), dtype=np.float32)
    cols_f = np.ones((ny_g, nx_g, 4), dtype=np.float32)
    y_bot = -float(drop_m) - 1.45

    for j, sv in enumerate(s_vals):
        if sv <= 0.22:
            t = sv / 0.22
            z_base = -2.4 * (1.0 - t) - 0.35 * t
            y_base = 0.04 * (1.0 - t) - 0.26 * t
        else:
            t = (sv - 0.22) / 0.78
            # Recessed wet fractured basalt wall with natural mid-drop splitting rock step
            mid_shelf = 0.34 * math.exp(-((t - 0.48) / 0.16) ** 2)
            z_base = -0.35 - overhang_m * (0.32 + 0.38 * math.sin(min(1.0, t * 1.15) * math.pi * 0.5)) + mid_shelf + 0.35 * (t ** 2.0)
            y_base = -0.26 + (y_bot + 0.26) * t

        for i, xv in enumerate(xs):
            xf = abs(float(xv)) / max(0.5 * chute_w, 0.1)
            # Tuck side edges cleanly back into the surrounding basalt cliff blocks
            edge_back = -0.65 * (xf ** 2.0)
            split_rib = 0.32 * math.exp(-(((float(xv) + 0.20) / 0.48) ** 2)) * math.exp(-((sv - 0.58) / 0.22) ** 2)
            strata = 0.22 * math.tanh(2.4 * math.sin(y_base * 2.6 + float(xv) * 0.42 + ph[0]))
            crag_z = 0.18 * math.sin(float(xv) * 1.8 + ph[1]) * math.cos(y_base * 1.1 + ph[2])
            pts_f[j, i] = [float(xv), y_base + 0.08 * math.sin(float(xv) * 2.1 + ph[3]), z_base + edge_back + split_rib + strata + crag_z]
            ao = max(0.20, 0.44 - 0.18 * sv)
            cols_f[j, i] = [ao * 0.92, ao * 0.96, ao * 1.02, 1.0]

    P_front = pts_f.reshape(-1, 3)
    C_front = cols_f.reshape(-1, 4)
    tris_f: list[int] = []
    for j in range(ny_g - 1):
        for i in range(nx_g - 1):
            a = j * nx_g + i
            b = a + 1
            c = (j + 1) * nx_g + i + 1
            d = (j + 1) * nx_g + i
            tris_f.extend([a, d, c, a, c, b])
    I_f = np.asarray(tris_f, np.uint32)
    N_f = _smooth_normals(P_front, I_f)
    if float(np.mean(N_f[:, 2])) < 0.0:
        I_f = I_f.reshape(-1, 3)[:, ::-1].reshape(-1)
        N_f = _smooth_normals(P_front, I_f)
    U_f = _triplanar_uv(P_front, N_f, tile_m=tile_m)
    chunks.append((P_front, N_f, U_f, I_f, C_front))

    # 2. Asymmetric stacked fractured volcanic basalt cliff shoulders (blending into canyon wall) + mossy plunge-pool boulders!
    half_c = 0.5 * chute_w
    boulder_specs = [
        # (cx, cy_base, cz, w, h, d, seed_off, moss_tint)
        # Flanking fractured basalt buttress blocks embedded solidly into the cliff walls on both sides of the cascade
        (-half_c - 1.15, -float(drop_m) + 0.85, -0.75, 3.2, 4.4, 3.0, 11, 0.56),
        ( half_c + 1.25, -float(drop_m) + 0.45, -0.65, 3.4, 3.8, 3.1, 23, 0.52),
        (-half_c - 2.35, -float(drop_m) - 0.15, -0.25, 3.4, 3.1, 2.8, 29, 0.62),
        ( half_c + 2.40, -float(drop_m) - 0.25, -0.10, 3.2, 2.7, 2.7, 31, 0.58),
        # Lower wet basalt stepping ledges flanking the splash cavern
        (-half_c - 0.35, -float(drop_m) - 0.15,  0.55, 2.2, 1.85, 1.95, 37, 0.46),
        ( half_c + 0.45, -float(drop_m) - 0.20,  0.70, 2.3, 1.65, 2.00, 43, 0.44),
        # Rounded mossy boulders nestled organically in the plunge pool!
        (-1.65, -float(drop_m) - 0.10, 1.85, 1.85, 1.05, 1.55, 53, 0.44),
        ( 1.55, -float(drop_m) - 0.12, 2.05, 2.05, 1.12, 1.65, 61, 0.46),
        (-0.35, -float(drop_m) - 0.25, 2.65, 1.45, 0.72, 1.25, 67, 0.28),
        ( 0.85, -float(drop_m) - 0.20, 2.45, 1.35, 0.68, 1.15, 79, 0.30),
        (-2.35, -float(drop_m) - 0.14, 2.75, 1.70, 0.88, 1.45, 91, 0.50),
    ]
    for cx_b, cy_b, cz_b, wb, hb, db, so, mw in boulder_specs:
        bp, bn, bu, bi, bc = build_alpine_crag_proto(
            seed=seed + so, width_m=wb, height_m=hb, depth_m=db, tile_m=tile_m * 0.85, snow_dust=0.0,
        )
        bp = bp.copy()
        bp[:, 0] += cx_b
        bp[:, 1] += cy_b
        bp[:, 2] += cz_b
        # Wet dark basalt base with lush mossy olive cap on upper boulder faces
        up_m = np.clip((bn[:, 1] - 0.35) / 0.55, 0.0, 1.0) * mw
        bc = bc.copy()
        bc[:, 0] = bc[:, 0] * 0.46 * (1.0 - up_m) + 0.11 * up_m
        bc[:, 1] = bc[:, 1] * 0.48 * (1.0 - up_m) + 0.24 * up_m
        bc[:, 2] = bc[:, 2] * 0.52 * (1.0 - up_m) + 0.08 * up_m
        chunks.append((bp, bn, bu, bi, bc))

    return _merge(chunks)


def build_urban_storefront_props_proto(
    seed: int = 9700,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build modular 1:1 m urban architectural & sidewalk street-life props (zero extra image textures).

    Returns dict of `(pos, nrm, uv, idx, col)` chunks:
      - `'signage_frame'` : Dark wrought-iron projecting blade-sign bracket + fascia frame
      - `'signage_panel'` : Matte painted shopfront signboard panel (`1.8 x 0.42 m`)
      - `'awning_canopy'` : Sloped pleated fabric storefront awning (`3.6 m` wide, `1.15 m` projection)
      - `'rooftop_hvac'`  : Louvered galvanized sheet-metal rooftop HVAC chiller unit + intake hood
      - `'vent_stack'`    : Cylindrical galvanized rooftop exhaust vent pipe + conical rain cap
      - `'cafe_table'`    : Round bistro café table (`0.72 m` diam, `0.74 m` tall) on weighted pedestal
      - `'cafe_chair'`    : Curved-back sidewalk bistro chair (`0.46 m` seat height)
      - `'planter_box'`   : Chamfered architectural precast-concrete sidewalk planter trough
    """
    del seed

    def _box(cx: float, y0: float, cz: float, sx: float, sy: float, sz: float, rgba: tuple[float, float, float, float], tile: float = 0.8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hx, hz, y1 = 0.5 * sx, 0.5 * sz, y0 + sy
        faces = [
            ([[cx - hx, y0, cz + hz], [cx + hx, y0, cz + hz], [cx + hx, y1, cz + hz], [cx - hx, y1, cz + hz]], [0, 0, 1], sx, sy),
            ([[cx + hx, y0, cz - hz], [cx - hx, y0, cz - hz], [cx - hx, y1, cz - hz], [cx + hx, y1, cz - hz]], [0, 0, -1], sx, sy),
            ([[cx + hx, y0, cz + hz], [cx + hx, y0, cz - hz], [cx + hx, y1, cz - hz], [cx + hx, y1, cz + hz]], [1, 0, 0], sz, sy),
            ([[cx - hx, y0, cz - hz], [cx - hx, y0, cz + hz], [cx - hx, y1, cz + hz], [cx - hx, y1, cz - hz]], [-1, 0, 0], sz, sy),
            ([[cx - hx, y1, cz + hz], [cx + hx, y1, cz + hz], [cx + hx, y1, cz - hz], [cx - hx, y1, cz - hz]], [0, 1, 0], sx, sz),
            ([[cx - hx, y0, cz - hz], [cx + hx, y0, cz - hz], [cx + hx, y0, cz + hz], [cx - hx, y0, cz + hz]], [0, -1, 0], sx, sz),
        ]
        P, N, U, I = [], [], [], []
        for cs, nm, us, vs in faces:
            b = len(P)
            P.extend(cs); N.extend([nm] * 4)
            U.extend([[0, 0], [us / tile, 0], [us / tile, vs / tile], [0, vs / tile]])
            I.extend([b, b + 1, b + 2, b, b + 2, b + 3])
        Pa = np.asarray(P, np.float32)
        return Pa, np.asarray(N, np.float32), np.asarray(U, np.float32), np.asarray(I, np.uint32), np.tile(np.asarray(rgba, np.float32), (len(Pa), 1))

    def _cyl(cx: float, y0: float, cz: float, r0: float, r1: float, h: float, rgba: tuple[float, float, float, float], ns: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        P, I = [], []
        for k in range(ns):
            a = k * (2.0 * math.pi / ns)
            P.append([cx + r0 * math.cos(a), y0, cz + r0 * math.sin(a)])
        for k in range(ns):
            a = k * (2.0 * math.pi / ns)
            P.append([cx + r1 * math.cos(a), y0 + h, cz + r1 * math.sin(a)])
        c_b = len(P); P.append([cx, y0, cz])
        c_t = len(P); P.append([cx, y0 + h, cz])
        for k in range(ns):
            kn = (k + 1) % ns
            I.extend([k, kn, ns + kn, k, ns + kn, ns + k])
            I.extend([c_b, kn, k, c_t, ns + k, ns + kn])
        Pa = np.asarray(P, np.float32)
        Ia = np.asarray(I, np.uint32)
        Na = _smooth_normals(Pa, Ia)
        return Pa, Na, _triplanar_uv(Pa, Na, tile_m=0.6), Ia, np.tile(np.asarray(rgba, np.float32), (len(Pa), 1))

    iron = (0.11, 0.115, 0.125, 1.0)
    galv = (0.52, 0.54, 0.57, 1.0)
    galv_dk = (0.28, 0.30, 0.33, 1.0)
    wood_t = (0.42, 0.27, 0.15, 1.0)

    # 1. Projecting blade signage bracket + fascia sign board
    sign_frame = _merge([
        _box(0.0, 0.0, 0.04, 0.05, 0.54, 0.08, iron),               # wall plate
        _box(0.0, 0.46, 0.44, 0.04, 0.04, 0.84, iron),              # upper bracket arm
        _box(0.0, 0.06, 0.44, 0.04, 0.04, 0.84, iron),              # lower bracket arm
        _box(0.0, 0.08, 0.84, 0.04, 0.40, 0.04, iron),              # outer vertical bar
    ])
    sign_panel = _merge([
        _box(0.0, 0.10, 0.46, 0.035, 0.34, 0.72, (0.86, 0.83, 0.76, 1.0)),
    ])

    # 2. Sloped pleated storefront fabric awning (local +Z projects outward from facade wall, width along X)
    aw_w, aw_d, aw_h = 3.50, 1.12, 0.62
    nx_a = 15
    xs_a = np.linspace(-0.5 * aw_w, 0.5 * aw_w, nx_a, dtype=np.float32)
    P_aw, U_aw, C_aw, I_aw = [], [], [], []
    # Top sloped canopy with subtle scalloped fabric pleat + front vertical valance flap
    rows_aw = [
        (0.0, aw_h, 0.0),
        (aw_d * 0.5, aw_h * 0.54, 0.45),
        (aw_d, 0.18, 0.85),
        (aw_d, 0.0, 1.0),
    ]
    for ri, (zv, yv, vv) in enumerate(rows_aw):
        for xi, xv in enumerate(xs_a):
            pleat = 0.014 * math.sin(xi * math.pi) if ri in (1, 2) else 0.0
            scallop = -0.025 * abs(math.sin(xi * math.pi * 0.5)) if ri == 3 else 0.0
            P_aw.append([float(xv), yv + pleat + scallop, zv])
            U_aw.append([xi / float(nx_a - 1) * 3.0, vv])
            # Alternating woven stripe tonal variation (white vertex base modulated smoothly)
            st_c = 0.94 if (xi % 2 == 0) else 0.72
            C_aw.append([st_c, st_c, st_c, 1.0])
    I_top: list[int] = []
    for ri in range(len(rows_aw) - 1):
        for xi in range(nx_a - 1):
            a = ri * nx_a + xi
            b = a + 1
            c = (ri + 1) * nx_a + xi + 1
            d = (ri + 1) * nx_a + xi
            I_top.extend([a, d, c, a, c, b])
    Pa_top = np.asarray(P_aw, np.float32)
    Ia_top = np.asarray(I_top, np.uint32)
    Na_top = _smooth_normals(Pa_top, Ia_top)
    if float(np.mean(Na_top[:, 1])) < 0.0:
        Ia_top = Ia_top.reshape(-1, 3)[:, ::-1].reshape(-1)
        Na_top = -Na_top
    Ua_top = np.asarray(U_aw, np.float32)
    Ca_top = np.asarray(C_aw, np.float32)
    # Separate bottom fabric face (6 mm offset along -N) with opposite winding so front/back normals never cancel!
    Pa_bot = (Pa_top - Na_top * 0.006).astype(np.float32)
    Na_bot = (-Na_top).astype(np.float32)
    Ia_bot = Ia_top.reshape(-1, 3)[:, ::-1].reshape(-1).astype(np.uint32)
    Ca_bot = Ca_top.copy()
    Ca_bot[:, :3] *= 0.72  # realistic shaded awning underside
    awning = _merge([
        (Pa_top, Na_top, Ua_top, Ia_top, Ca_top),
        (Pa_bot, Na_bot, Ua_top, Ia_bot, Ca_bot),
    ])

    # 3. Rooftop HVAC chiller box + louvered intake grates + exhaust duct elbow
    hvac_parts = [
        _box(0.0, 0.0, 0.0, 1.75, 0.10, 1.25, iron),                 # steel mounting curb
        _box(0.0, 0.10, 0.0, 1.66, 0.92, 1.16, galv),                # main sheet-metal cabinet
        _box(0.0, 1.02, 0.0, 1.72, 0.06, 1.22, (0.44, 0.46, 0.49, 1.0)),  # top weather cap
        _cyl(-0.36, 1.06, 0.0, 0.34, 0.34, 0.14, galv_dk, ns=14),    # top condenser fan shroud 1
        _cyl(0.36, 1.06, 0.0, 0.34, 0.34, 0.14, galv_dk, ns=14),     # top condenser fan shroud 2
        _box(0.0, 0.24, 0.59, 1.24, 0.56, 0.04, galv_dk),            # front intake louver panel
        _box(0.0, 0.24, -0.59, 1.24, 0.56, 0.04, galv_dk),           # rear intake louver panel
    ]
    hvac = _merge(hvac_parts)

    # 4. Rooftop exhaust vent stack + rain hood cone
    vent = _merge([
        _cyl(0.0, 0.0, 0.0, 0.22, 0.20, 0.14, iron, ns=12),
        _cyl(0.0, 0.14, 0.0, 0.15, 0.15, 1.05, galv, ns=12),
        _cyl(0.0, 1.18, 0.0, 0.26, 0.02, 0.18, (0.42, 0.44, 0.47, 1.0), ns=12),
    ])

    # 5. Sidewalk bistro café table (marble/wood tabletop on cast-iron pedestal)
    cafe_table = _merge([
        _cyl(0.0, 0.0, 0.0, 0.24, 0.18, 0.05, iron, ns=12),          # weighted base
        _cyl(0.0, 0.05, 0.0, 0.038, 0.034, 0.66, iron, ns=10),       # column
        _cyl(0.0, 0.71, 0.0, 0.36, 0.36, 0.035, (0.76, 0.72, 0.66, 1.0), ns=16),  # round tabletop
    ])

    # 6. Sidewalk bistro café chair (slim iron legs + wooden seat & backrest)
    cafe_chair = _merge([
        _box(-0.19, 0.0, -0.19, 0.03, 0.45, 0.03, iron),
        _box(0.19, 0.0, -0.19, 0.03, 0.45, 0.03, iron),
        _box(-0.19, 0.0, 0.19, 0.03, 0.84, 0.03, iron),
        _box(0.19, 0.0, 0.19, 0.03, 0.84, 0.03, iron),
        _box(0.0, 0.44, 0.0, 0.42, 0.035, 0.42, wood_t),             # seat
        _box(0.0, 0.66, 0.19, 0.42, 0.17, 0.035, wood_t),            # upper backrest slat
        _box(0.0, 0.53, 0.19, 0.40, 0.08, 0.03, wood_t),             # lower backrest slat
    ])

    # 7. Precast concrete sidewalk planter trough (hollow lip with dark potting soil bed inside)
    planter = _merge([
        _box(0.0, 0.0, 0.0, 1.32, 0.48, 0.56, (0.62, 0.60, 0.56, 1.0)),
        _box(0.0, 0.46, 0.0, 1.38, 0.06, 0.62, (0.68, 0.66, 0.62, 1.0)),
        _box(0.0, 0.49, 0.0, 1.20, 0.04, 0.44, (0.14, 0.10, 0.07, 1.0)),  # soil top
    ])

    return {
        "signage_frame": sign_frame,
        "signage_panel": sign_panel,
        "awning_canopy": awning,
        "rooftop_hvac": hvac,
        "vent_stack": vent,
        "cafe_table": cafe_table,
        "cafe_chair": cafe_chair,
        "planter_box": planter,
    }


__all__ = [
    "build_columnar_basalt_cluster_proto",
    "build_sandstone_buttress_proto",
    "build_alpine_crag_proto",
    "build_coastal_driftwood_proto",
    "build_urban_parked_vehicle_proto",
    "build_waterfall_cliff_ledge_proto",
    "build_urban_storefront_props_proto",
]
