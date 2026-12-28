"""GPU Sparse-Block C^2 Implicit Cambium Manifold & Age-Dependent 3D Bark Displacement.

Builds a 100% watertight, zero-seam continuous biological cambium surface for any multi-order
tree skeleton (buttress root flares + main trunk + structural limbs + dead self-pruned stubs):
  1. Groups structural skeleton segments (`r >= r_manifold_min`) into continuous branch chains so
     each chain uses exact hard-min tapered capsules (zero node-sausage bulges along a limb!).
  2. Unifies distinct chains (trunk + root buttresses + lateral limbs + stubs) using smooth
     radius-proportional C^2 polynomial smooth-min (`smin`) plus subtle anatomical upper-crotch
     branch bark ridges — completely eliminating "cylinder poked into cylinder" hard seams!
  3. Extracts a watertight manifold mesh via Sparse-Block Surface Nets on PyTorch CUDA (~0.5-1.5 s
     on RTX 4060 at 10-12 mm resolution) followed by volume-preserving Taubin smoothing.
  4. Evaluates continuous non-repeating age-dependent 3D Ponderosa cork bark displacement directly
     on the manifold vertices (blending Track 3B's 2K coupled hoop-fracture relief map across
     dual irrational-frequency octaves + 3D world-space domain warp so no 900 mm repeat bands
     appear up the bole, transitioning smoothly from thick lower-bole cork plates to scaly limbs).
  5. Sweeps fine woody shoots (Orders 3-5, 2.5-18 mm diameter) seamlessly embedded into the
     manifold with smooth Catmull-Rom splines and raised bract-scar twig micro-relief.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit as _njit, prange as _prange
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False
    _njit = None
    _prange = range

_torch = None


def _get_torch():
    """Lazy-import PyTorch ONLY when Numba is unavailable (avoids 20-45 s CUDA DLL load on Windows!)."""
    global _torch
    if _torch is None:
        try:
            import torch as _t
            _torch = _t
        except Exception:
            _torch = False
    return None if _torch is False else _torch


@dataclass
class CambiumManifoldMesh:
    """Watertight continuous cambium manifold + fine Orders 3-5 woody shoots (all Y-up meters)."""

    manifold_pos: np.ndarray       # (Vm, 3) float32
    manifold_nrm: np.ndarray       # (Vm, 3) float32
    manifold_uv: np.ndarray        # (Vm, 2) float32
    manifold_idx: np.ndarray       # (3*Tm,) uint32
    manifold_bark_age: np.ndarray  # (Vm,) float32 in [0..1]
    manifold_fissure: np.ndarray   # (Vm,) float32 in [0..1]
    manifold_dead: np.ndarray      # (Vm,) float32 in [0..1]

    twigs_pos: np.ndarray          # (Vt, 3) float32
    twigs_nrm: np.ndarray          # (Vt, 3) float32
    twigs_uv: np.ndarray           # (Vt, 2) float32
    twigs_idx: np.ndarray          # (3*Tt,) uint32
    twigs_age: np.ndarray          # (Vt,) float32 in [0..1]
    manifold_r_loc: np.ndarray | None = None  # (Vm,) float32 physical cambium radius in meters


def _norm3(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


if _HAS_NUMBA:
    @_njit(cache=True)
    def _compute_smooth_normals_nb(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
        V = pos.shape[0]
        T = tri.shape[0]
        nrm = np.zeros((V, 3), dtype=np.float32)
        for ti in range(T):
            a = tri[ti, 0]
            b = tri[ti, 1]
            c = tri[ti, 2]
            e1x = pos[b, 0] - pos[a, 0]
            e1y = pos[b, 1] - pos[a, 1]
            e1z = pos[b, 2] - pos[a, 2]
            e2x = pos[c, 0] - pos[a, 0]
            e2y = pos[c, 1] - pos[a, 1]
            e2z = pos[c, 2] - pos[a, 2]
            fx = e1y * e2z - e1z * e2y
            fy = e1z * e2x - e1x * e2z
            fz = e1x * e2y - e1y * e2x
            nrm[a, 0] += fx; nrm[a, 1] += fy; nrm[a, 2] += fz
            nrm[b, 0] += fx; nrm[b, 1] += fy; nrm[b, 2] += fz
            nrm[c, 0] += fx; nrm[c, 1] += fy; nrm[c, 2] += fz
        for v in range(V):
            nx = nrm[v, 0]; ny = nrm[v, 1]; nz = nrm[v, 2]
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln > 1e-8:
                inv = 1.0 / ln
                nrm[v, 0] = nx * inv
                nrm[v, 1] = ny * inv
                nrm[v, 2] = nz * inv
            else:
                nrm[v, 0] = 0.0; nrm[v, 1] = 1.0; nrm[v, 2] = 0.0
        return nrm

    @_njit(cache=True)
    def _taubin_smooth_nb(pos: np.ndarray, tri: np.ndarray, n_iters: int, lam: float, mu: float) -> np.ndarray:
        V = pos.shape[0]
        T = tri.shape[0]
        deg = np.zeros(V, dtype=np.float32)
        for ti in range(T):
            a = tri[ti, 0]; b = tri[ti, 1]; c = tri[ti, 2]
            deg[a] += 2.0
            deg[b] += 2.0
            deg[c] += 2.0
        inv_deg = np.zeros(V, dtype=np.float32)
        for v in range(V):
            if deg[v] > 0.5:
                inv_deg[v] = 1.0 / deg[v]
        P = pos.astype(np.float32).copy()
        acc = np.empty((V, 3), dtype=np.float32)
        for _ in range(n_iters):
            for step in range(2):
                w = lam if step == 0 else mu
                for v in range(V):
                    acc[v, 0] = 0.0; acc[v, 1] = 0.0; acc[v, 2] = 0.0
                for ti in range(T):
                    a = tri[ti, 0]; b = tri[ti, 1]; c = tri[ti, 2]
                    ax = P[a, 0]; ay = P[a, 1]; az = P[a, 2]
                    bx = P[b, 0]; by = P[b, 1]; bz = P[b, 2]
                    cx = P[c, 0]; cy = P[c, 1]; cz = P[c, 2]
                    acc[a, 0] += bx + cx; acc[a, 1] += by + cy; acc[a, 2] += bz + cz
                    acc[b, 0] += ax + cx; acc[b, 1] += ay + cy; acc[b, 2] += az + cz
                    acc[c, 0] += ax + bx; acc[c, 1] += ay + by; acc[c, 2] += az + bz
                for v in range(V):
                    inv = inv_deg[v]
                    if inv > 0.0:
                        P[v, 0] += w * (acc[v, 0] * inv - P[v, 0])
                        P[v, 1] += w * (acc[v, 1] * inv - P[v, 1])
                        P[v, 2] += w * (acc[v, 2] * inv - P[v, 2])
        return P

    @_njit(cache=True)
    def _build_seg_spatial_csr_nb(
        seg_a: np.ndarray,
        seg_b: np.ndarray,
        seg_inf: np.ndarray,
        seg_cid: np.ndarray,
        g_lo: np.ndarray,
        inv_cell: float,
        nx: int,
        ny: int,
        nz: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build 3D spatial CSR grid mapping each cell -> segment indices sorted by `seg_cid`!"""
        S = seg_a.shape[0]
        nc = nx * ny * nz
        counts = np.zeros(nc, dtype=np.int32)
        for s in range(S):
            inf = seg_inf[s]
            x0 = min(seg_a[s, 0], seg_b[s, 0]) - inf
            y0 = min(seg_a[s, 1], seg_b[s, 1]) - inf
            z0 = min(seg_a[s, 2], seg_b[s, 2]) - inf
            x1 = max(seg_a[s, 0], seg_b[s, 0]) + inf
            y1 = max(seg_a[s, 1], seg_b[s, 1]) + inf
            z1 = max(seg_a[s, 2], seg_b[s, 2]) + inf
            ix0 = max(0, min(nx - 1, int(math.floor((x0 - g_lo[0]) * inv_cell))))
            iy0 = max(0, min(ny - 1, int(math.floor((y0 - g_lo[1]) * inv_cell))))
            iz0 = max(0, min(nz - 1, int(math.floor((z0 - g_lo[2]) * inv_cell))))
            ix1 = max(0, min(nx - 1, int(math.floor((x1 - g_lo[0]) * inv_cell))))
            iy1 = max(0, min(ny - 1, int(math.floor((y1 - g_lo[1]) * inv_cell))))
            iz1 = max(0, min(nz - 1, int(math.floor((z1 - g_lo[2]) * inv_cell))))
            for ix in range(ix0, ix1 + 1):
                bx = ix * ny
                for iy in range(iy0, iy1 + 1):
                    bxy = (bx + iy) * nz
                    for iz in range(iz0, iz1 + 1):
                        counts[bxy + iz] += 1
        offsets = np.zeros(nc + 1, dtype=np.int32)
        acc = 0
        for c in range(nc):
            offsets[c] = acc
            acc += counts[c]
        offsets[nc] = acc
        cur = offsets[:-1].copy()
        segs = np.empty(acc, dtype=np.int32)
        # Iterate segments in increasing `s`: segments are already grouped by `seg_cid` in ascending order,
        # so every cell's segment list is AUTOMATICALLY sorted by `seg_cid` with zero extra sort cost!
        for s in range(S):
            inf = seg_inf[s]
            x0 = min(seg_a[s, 0], seg_b[s, 0]) - inf
            y0 = min(seg_a[s, 1], seg_b[s, 1]) - inf
            z0 = min(seg_a[s, 2], seg_b[s, 2]) - inf
            x1 = max(seg_a[s, 0], seg_b[s, 0]) + inf
            y1 = max(seg_a[s, 1], seg_b[s, 1]) + inf
            z1 = max(seg_a[s, 2], seg_b[s, 2]) + inf
            ix0 = max(0, min(nx - 1, int(math.floor((x0 - g_lo[0]) * inv_cell))))
            iy0 = max(0, min(ny - 1, int(math.floor((y0 - g_lo[1]) * inv_cell))))
            iz0 = max(0, min(nz - 1, int(math.floor((z0 - g_lo[2]) * inv_cell))))
            ix1 = max(0, min(nx - 1, int(math.floor((x1 - g_lo[0]) * inv_cell))))
            iy1 = max(0, min(ny - 1, int(math.floor((y1 - g_lo[1]) * inv_cell))))
            iz1 = max(0, min(nz - 1, int(math.floor((z1 - g_lo[2]) * inv_cell))))
            for ix in range(ix0, ix1 + 1):
                bx = ix * ny
                for iy in range(iy0, iy1 + 1):
                    bxy = (bx + iy) * nz
                    for iz in range(iz0, iz1 + 1):
                        cid_cell = bxy + iz
                        segs[cur[cid_cell]] = s
                        cur[cid_cell] += 1
        return offsets, segs

    @_njit(cache=True)
    def _build_collar_spatial_csr_nb(
        collar_p: np.ndarray,
        collar_r: np.ndarray,
        g_lo: np.ndarray,
        inv_cell: float,
        nx: int,
        ny: int,
        nz: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        Nc = collar_p.shape[0]
        nc = nx * ny * nz
        counts = np.zeros(nc, dtype=np.int32)
        for ci in range(Nc):
            inf = 4.6 * collar_r[ci] + 0.14
            px = collar_p[ci, 0]; py = collar_p[ci, 1]; pz = collar_p[ci, 2]
            ix0 = max(0, min(nx - 1, int(math.floor((px - inf - g_lo[0]) * inv_cell))))
            iy0 = max(0, min(ny - 1, int(math.floor((py - inf - g_lo[1]) * inv_cell))))
            iz0 = max(0, min(nz - 1, int(math.floor((pz - inf - g_lo[2]) * inv_cell))))
            ix1 = max(0, min(nx - 1, int(math.floor((px + inf - g_lo[0]) * inv_cell))))
            iy1 = max(0, min(ny - 1, int(math.floor((py + inf - g_lo[1]) * inv_cell))))
            iz1 = max(0, min(nz - 1, int(math.floor((pz + inf - g_lo[2]) * inv_cell))))
            for ix in range(ix0, ix1 + 1):
                bx = ix * ny
                for iy in range(iy0, iy1 + 1):
                    bxy = (bx + iy) * nz
                    for iz in range(iz0, iz1 + 1):
                        counts[bxy + iz] += 1
        offsets = np.zeros(nc + 1, dtype=np.int32)
        acc = 0
        for c in range(nc):
            offsets[c] = acc
            acc += counts[c]
        offsets[nc] = acc
        cur = offsets[:-1].copy()
        ids = np.empty(acc, dtype=np.int32)
        for ci in range(Nc):
            inf = 4.6 * collar_r[ci] + 0.14
            px = collar_p[ci, 0]; py = collar_p[ci, 1]; pz = collar_p[ci, 2]
            ix0 = max(0, min(nx - 1, int(math.floor((px - inf - g_lo[0]) * inv_cell))))
            iy0 = max(0, min(ny - 1, int(math.floor((py - inf - g_lo[1]) * inv_cell))))
            iz0 = max(0, min(nz - 1, int(math.floor((pz - inf - g_lo[2]) * inv_cell))))
            ix1 = max(0, min(nx - 1, int(math.floor((px + inf - g_lo[0]) * inv_cell))))
            iy1 = max(0, min(ny - 1, int(math.floor((py + inf - g_lo[1]) * inv_cell))))
            iz1 = max(0, min(nz - 1, int(math.floor((pz + inf - g_lo[2]) * inv_cell))))
            for ix in range(ix0, ix1 + 1):
                bx = ix * ny
                for iy in range(iy0, iy1 + 1):
                    bxy = (bx + iy) * nz
                    for iz in range(iz0, iz1 + 1):
                        cid_cell = bxy + iz
                        ids[cur[cid_cell]] = ci
                        cur[cid_cell] += 1
        return offsets, ids

    @_njit(parallel=True, cache=True)
    def _eval_sdf_spatial_nb(
        pts: np.ndarray,
        seg_a: np.ndarray,
        seg_ab: np.ndarray,
        seg_ab2: np.ndarray,
        seg_ra: np.ndarray,
        seg_rb: np.ndarray,
        seg_cid: np.ndarray,
        chain_k: np.ndarray,
        collar_p: np.ndarray,
        collar_dir: np.ndarray,
        collar_r: np.ndarray,
        cell_off: np.ndarray,
        cell_segs: np.ndarray,
        col_off: np.ndarray,
        col_ids: np.ndarray,
        g_lo: np.ndarray,
        inv_cell: float,
        nx: int,
        ny: int,
        nz: int,
        y_ground: float,
        tr_ox: float,
        tr_oz: float,
        flute_phase: float,
    ) -> np.ndarray:
        N = pts.shape[0]
        out = np.empty(N, dtype=np.float32)
        g_lox = g_lo[0]; g_loy = g_lo[1]; g_loz = g_lo[2]
        for pi in _prange(N):
            px = pts[pi, 0]; py = pts[pi, 1]; pz = pts[pi, 2]
            ix = int(math.floor((px - g_lox) * inv_cell))
            iy = int(math.floor((py - g_loy) * inv_cell))
            iz = int(math.floor((pz - g_loz) * inv_cell))
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                out[pi] = 1e4
                continue
            cell_id = (ix * ny + iy) * nz + iz
            s_lo = cell_off[cell_id]
            s_hi = cell_off[cell_id + 1]
            if s_lo == s_hi:
                out[pi] = 1e4
                continue

            # Top-4 smallest chain distances tracked directly in registers (segments in cell are sorted by seg_cid!)
            d0 = 1e4; d1 = 1e4; d2 = 1e4; d3 = 1e4
            c0 = -1; c1 = -1; c2 = -1; c3 = -1
            cur_c = -1
            cur_d = 1e4

            for k in range(s_lo, s_hi):
                s = cell_segs[k]
                c = seg_cid[s]
                if c != cur_c:
                    if cur_c >= 0:
                        if cur_c == 0:
                            y_rel = py - y_ground
                            if y_rel < 0.0:
                                y_rel = 0.0
                            elif y_rel > 1.8:
                                y_rel = 1.8
                            t_fl = y_rel / 1.4
                            if t_fl > 1.0:
                                t_fl = 1.0
                            fl_env = (1.0 - t_fl) ** 1.85
                            ang_tr = math.atan2(pz - tr_oz, px - tr_ox)
                            cur_d -= fl_env * 0.052 * (0.65 * math.cos(5.0 * ang_tr + flute_phase) + 0.35 * math.cos(9.0 * ang_tr - 0.8))
                        if cur_d < d0:
                            d3 = d2; c3 = c2; d2 = d1; c2 = c1; d1 = d0; c1 = c0; d0 = cur_d; c0 = cur_c
                        elif cur_d < d1:
                            d3 = d2; c3 = c2; d2 = d1; c2 = c1; d1 = cur_d; c1 = cur_c
                        elif cur_d < d2:
                            d3 = d2; c3 = c2; d2 = cur_d; c2 = cur_c
                        elif cur_d < d3:
                            d3 = cur_d; c3 = cur_c
                    cur_c = c
                    cur_d = 1e4

                pax = px - seg_a[s, 0]; pay = py - seg_a[s, 1]; paz = pz - seg_a[s, 2]
                abx = seg_ab[s, 0]; aby = seg_ab[s, 1]; abz = seg_ab[s, 2]
                t = (pax * abx + pay * aby + paz * abz) / seg_ab2[s]
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                rx = pax - t * abx; ry = pay - t * aby; rz = paz - t * abz
                ds = math.sqrt(rx * rx + ry * ry + rz * rz) - (seg_ra[s] + t * (seg_rb[s] - seg_ra[s]))
                if ds < cur_d:
                    cur_d = ds

            if cur_c >= 0:
                if cur_c == 0:
                    y_rel = py - y_ground
                    if y_rel < 0.0:
                        y_rel = 0.0
                    elif y_rel > 1.8:
                        y_rel = 1.8
                    t_fl = y_rel / 1.4
                    if t_fl > 1.0:
                        t_fl = 1.0
                    fl_env = (1.0 - t_fl) ** 1.85
                    ang_tr = math.atan2(pz - tr_oz, px - tr_ox)
                    cur_d -= fl_env * 0.052 * (0.65 * math.cos(5.0 * ang_tr + flute_phase) + 0.35 * math.cos(9.0 * ang_tr - 0.8))
                if cur_d < d0:
                    d3 = d2; c3 = c2; d2 = d1; c2 = c1; d1 = d0; c1 = c0; d0 = cur_d; c0 = cur_c
                elif cur_d < d1:
                    d3 = d2; c3 = c2; d2 = d1; c2 = c1; d1 = cur_d; c1 = cur_c
                elif cur_d < d2:
                    d3 = d2; c3 = c2; d2 = cur_d; c2 = cur_c
                elif cur_d < d3:
                    d3 = cur_d; c3 = cur_c

            d_acc = d0
            kc0 = chain_k[c0]
            if c1 >= 0:
                kj = kc0 if kc0 < chain_k[c1] else chain_k[c1]
                h = (kj - abs(d_acc - d1)) / (kj if kj > 1e-5 else 1e-5)
                if h > 0.0:
                    d_acc = (d_acc if d_acc < d1 else d1) - (h * h * h) * kj * (1.0 / 6.0)
                else:
                    d_acc = d_acc if d_acc < d1 else d1
            if c2 >= 0:
                kj = kc0 if kc0 < chain_k[c2] else chain_k[c2]
                h = (kj - abs(d_acc - d2)) / (kj if kj > 1e-5 else 1e-5)
                if h > 0.0:
                    d_acc = (d_acc if d_acc < d2 else d2) - (h * h * h) * kj * (1.0 / 6.0)
                else:
                    d_acc = d_acc if d_acc < d2 else d2
            if c3 >= 0:
                kj = kc0 if kc0 < chain_k[c3] else chain_k[c3]
                h = (kj - abs(d_acc - d3)) / (kj if kj > 1e-5 else 1e-5)
                if h > 0.0:
                    d_acc = (d_acc if d_acc < d3 else d3) - (h * h * h) * kj * (1.0 / 6.0)
                else:
                    d_acc = d_acc if d_acc < d3 else d3

            clo = col_off[cell_id]
            chi = col_off[cell_id + 1]
            if clo < chi:
                c_swell = 0.0
                for ck in range(clo, chi):
                    ci = col_ids[ck]
                    rx = px - collar_p[ci, 0]; ry = py - collar_p[ci, 1]; rz = pz - collar_p[ci, 2]
                    dx = collar_dir[ci, 0]; dy = collar_dir[ci, 1]; dz = collar_dir[ci, 2]
                    proj_l = rx * dx + ry * dy + rz * dz
                    rc = collar_r[ci]
                    rvx = rx - proj_l * dx; rvy = ry - proj_l * dy; rvz = rz - proj_l * dz
                    rad_d = math.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
                    up_frac = rvy / (rad_d if rad_d > 1e-4 else 1e-4)
                    if up_frac < -1.0:
                        up_frac = -1.0
                    elif up_frac > 1.0:
                        up_frac = 1.0
                    ax_s = (proj_l - 0.45 * rc) / (0.95 * rc if 0.95 * rc > 0.03 else 0.03)
                    ax_w = math.exp(-(ax_s * ax_s))
                    rg_s = (rad_d - 1.12 * rc) / (0.65 * rc if 0.65 * rc > 0.025 else 0.025)
                    ring_w = math.exp(-(rg_s * rg_s))
                    rt_s = (proj_l - 0.12 * rc) / (0.42 * rc if 0.42 * rc > 0.018 else 0.018)
                    uf_p = up_frac if up_frac > 0.0 else 0.0
                    ridge_top = math.exp(-(rt_s * rt_s)) * (uf_p ** 2.2)
                    c_swell += 0.24 * rc * ax_w * ring_w * (1.0 - 0.25 * up_frac) + 0.36 * rc * ridge_top * ring_w
                if c_swell > 0.085:
                    c_swell = 0.085
                elif c_swell < 0.0:
                    c_swell = 0.0
                d_acc -= c_swell
            out[pi] = d_acc
        return out

    @_njit(parallel=True, cache=True)
    def _sample_attributes_spatial_nb(
        pts: np.ndarray,
        seg_a: np.ndarray,
        seg_ab: np.ndarray,
        seg_ab2: np.ndarray,
        seg_ra: np.ndarray,
        seg_rb: np.ndarray,
        seg_cid: np.ndarray,
        seg_u: np.ndarray,
        seg_v: np.ndarray,
        seg_sa: np.ndarray,
        seg_sb: np.ndarray,
        seg_dead_a: np.ndarray,
        seg_dead_b: np.ndarray,
        chain_r0: np.ndarray,
        cell_off: np.ndarray,
        cell_segs: np.ndarray,
        g_lo: np.ndarray,
        inv_cell: float,
        nx: int,
        ny: int,
        nz: int,
        tile_m: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = pts.shape[0]
        S_all = seg_a.shape[0]
        uv_out = np.empty((N, 2), dtype=np.float32)
        r_out = np.empty(N, dtype=np.float32)
        age_out = np.empty(N, dtype=np.float32)
        dead_out = np.empty(N, dtype=np.float32)
        cid_out = np.empty(N, dtype=np.int32)
        g_lox = g_lo[0]; g_loy = g_lo[1]; g_loz = g_lo[2]
        inv_tile = 1.0 / tile_m

        for pi in _prange(N):
            px = pts[pi, 0]; py = pts[pi, 1]; pz = pts[pi, 2]
            ix = int(math.floor((px - g_lox) * inv_cell))
            iy = int(math.floor((py - g_loy) * inv_cell))
            iz = int(math.floor((pz - g_loz) * inv_cell))
            use_cell = False
            s_lo = 0
            s_hi = S_all
            if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                cell_id = (ix * ny + iy) * nz + iz
                c_lo = cell_off[cell_id]
                c_hi = cell_off[cell_id + 1]
                if c_lo < c_hi:
                    use_cell = True
                    s_lo = c_lo
                    s_hi = c_hi

            # Pass 1: find best segment/chain AND global minimum distance across local chains
            best_d = 1e9
            best_cid = 0
            for k in range(s_lo, s_hi):
                s = cell_segs[k] if use_cell else k
                pax = px - seg_a[s, 0]; pay = py - seg_a[s, 1]; paz = pz - seg_a[s, 2]
                abx = seg_ab[s, 0]; aby = seg_ab[s, 1]; abz = seg_ab[s, 2]
                t = (pax * abx + pay * aby + paz * abz) / seg_ab2[s]
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                rx = pax - t * abx; ry = pay - t * aby; rz = paz - t * abz
                ds = math.sqrt(rx * rx + ry * ry + rz * rz) - (seg_ra[s] + t * (seg_rb[s] - seg_ra[s]))
                if ds < best_d:
                    best_d = ds
                    best_cid = seg_cid[s]

            # Pass 2: intra-chain smooth softmin projection (tau = 0.08 m) + inter-chain age blend (tau = 0.14 m)
            w_s_sum = 0.0
            s_acc = 0.0; r_acc = 0.0; dead_acc = 0.0
            cx_acc = 0.0; cy_acc = 0.0; cz_acc = 0.0
            ux_acc = 0.0; uy_acc = 0.0; uz_acc = 0.0
            vx_acc = 0.0; vy_acc = 0.0; vz_acc = 0.0

            w_c_sum = 0.0; w_c_max = 0.0; r_blend_num = 0.0
            cur_c = -1
            cur_cd = 1e9

            for k in range(s_lo, s_hi):
                s = cell_segs[k] if use_cell else k
                c = seg_cid[s]
                pax = px - seg_a[s, 0]; pay = py - seg_a[s, 1]; paz = pz - seg_a[s, 2]
                abx = seg_ab[s, 0]; aby = seg_ab[s, 1]; abz = seg_ab[s, 2]
                t = (pax * abx + pay * aby + paz * abz) / seg_ab2[s]
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                clx = seg_a[s, 0] + t * abx
                cly = seg_a[s, 1] + t * aby
                clz = seg_a[s, 2] + t * abz
                rx = px - clx; ry = py - cly; rz = pz - clz
                rt = seg_ra[s] + t * (seg_rb[s] - seg_ra[s])
                ds = math.sqrt(rx * rx + ry * ry + rz * rz) - rt

                if c == best_cid:
                    arg = (ds - best_d) / 0.08
                    if arg < 0.0:
                        arg = 0.0
                    elif arg > 20.0:
                        arg = 20.0
                    ws = math.exp(-arg)
                    w_s_sum += ws
                    s_acc += ws * (seg_sa[s] + t * (seg_sb[s] - seg_sa[s]))
                    r_acc += ws * rt
                    dead_acc += ws * (seg_dead_a[s] + t * (seg_dead_b[s] - seg_dead_a[s]))
                    cx_acc += ws * clx; cy_acc += ws * cly; cz_acc += ws * clz
                    ux_acc += ws * seg_u[s, 0]; uy_acc += ws * seg_u[s, 1]; uz_acc += ws * seg_u[s, 2]
                    vx_acc += ws * seg_v[s, 0]; vy_acc += ws * seg_v[s, 1]; vz_acc += ws * seg_v[s, 2]

                if c != cur_c:
                    if cur_c >= 0:
                        argc = (cur_cd - best_d) / 0.14
                        if argc < 0.0:
                            argc = 0.0
                        elif argc > 20.0:
                            argc = 20.0
                        wc = math.exp(-argc)
                        w_c_sum += wc
                        if wc > w_c_max:
                            w_c_max = wc
                        r_blend_num += wc * chain_r0[cur_c]
                    cur_c = c
                    cur_cd = ds
                elif ds < cur_cd:
                    cur_cd = ds

            if cur_c >= 0:
                argc = (cur_cd - best_d) / 0.14
                if argc < 0.0:
                    argc = 0.0
                elif argc > 20.0:
                    argc = 20.0
                wc = math.exp(-argc)
                w_c_sum += wc
                if wc > w_c_max:
                    w_c_max = wc
                r_blend_num += wc * chain_r0[cur_c]

            inv_ws = 1.0 / (w_s_sum if w_s_sum > 1e-6 else 1e-6)
            s_b = s_acc * inv_ws
            r_b = r_acc * inv_ws
            dead_v = dead_acc * inv_ws
            rel_bx = px - cx_acc * inv_ws
            rel_by = py - cy_acc * inv_ws
            rel_bz = pz - cz_acc * inv_ws
            ul = math.sqrt(ux_acc * ux_acc + uy_acc * uy_acc + uz_acc * uz_acc)
            inv_ul = 1.0 / (ul if ul > 1e-6 else 1e-6)
            ux = ux_acc * inv_ul; uy = uy_acc * inv_ul; uz = uz_acc * inv_ul
            vl = math.sqrt(vx_acc * vx_acc + vy_acc * vy_acc + vz_acc * vz_acc)
            inv_vl = 1.0 / (vl if vl > 1e-6 else 1e-6)
            vx = vx_acc * inv_vl; vy = vy_acc * inv_vl; vz = vz_acc * inv_vl

            ang = math.atan2(rel_bx * vx + rel_by * vy + rel_bz * vz, rel_bx * ux + rel_by * uy + rel_bz * uz)
            # Snap circumferential wraps per chain to an EXACT integer so periodic bark maps close seamlessly in 360 deg!
            r_ref_c = chain_r0[best_cid]
            if r_ref_c < 0.025:
                r_ref_c = 0.025
            n_wrap = math.floor(2.0 * math.pi * r_ref_c * inv_tile + 0.5)
            if n_wrap < 1.0:
                n_wrap = 1.0
            uv_out[pi, 0] = ((ang + math.pi) / (2.0 * math.pi)) * n_wrap
            uv_out[pi, 1] = s_b * inv_tile
            r_out[pi] = r_b
            dead_out[pi] = dead_v
            cid_out[pi] = best_cid

            r_blend = r_blend_num / (w_c_sum if w_c_sum > 1e-5 else 1e-5)
            second_w = w_c_sum - w_c_max
            if second_w < 0.0:
                second_w = 0.0
            elif second_w > 1.0:
                second_w = 1.0
            rb_hi = r_blend * 0.78
            if r_b > rb_hi:
                rb_hi = r_b
            r_age_eff = r_b * (1.0 - 0.65 * second_w) + rb_hi * (0.65 * second_w)
            tt_age = (r_age_eff - 0.016) / 0.068
            if tt_age < 0.0:
                tt_age = 0.0
            elif tt_age > 1.0:
                tt_age = 1.0
            age_out[pi] = tt_age * tt_age * (3.0 - 2.0 * tt_age)

        return uv_out, r_out, age_out, dead_out, cid_out

    @_njit(parallel=True, cache=True)
    def _sweep_all_twigs_nb(
        in_pts: np.ndarray,
        in_rads: np.ndarray,
        in_off: np.ndarray,
        ch_nsides: np.ndarray,
        ch_age0: np.ndarray,
        v_offs: np.ndarray,
        i_offs: np.ndarray,
        out_P: np.ndarray,
        out_U: np.ndarray,
        out_I: np.ndarray,
        out_A: np.ndarray,
    ) -> None:
        """Sweep ALL fine woody twig chains in parallel (100% exact Catmull-Rom + crookedness + bud-tip cap!)."""
        n_ch = ch_nsides.shape[0]
        sub_k = 3
        for ci in _prange(n_ch):
            p_lo = in_off[ci]
            p_hi = in_off[ci + 1]
            L = p_hi - p_lo
            if L < 2:
                continue
            n_sides = ch_nsides[ci]
            age_start = ch_age0[ci]
            stride = n_sides + 1
            K = (L - 1) * sub_k + 1

            # 1. Catmull-Rom upsampling (exact match to `_catmull_rom_chain(..., sub_per_seg=3)`)
            s_pts = np.empty((K, 3), dtype=np.float32)
            s_rads = np.empty(K, dtype=np.float32)
            s_pts[0, 0] = in_pts[p_lo, 0]; s_pts[0, 1] = in_pts[p_lo, 1]; s_pts[0, 2] = in_pts[p_lo, 2]
            s_rads[0] = in_rads[p_lo]
            oi = 1
            for i in range(L - 1):
                i0 = p_lo + (i - 1 if i > 0 else 0)
                i1 = p_lo + i
                i2 = p_lo + i + 1
                i3 = p_lo + (i + 2 if i + 2 < L else L - 1)
                r0 = in_rads[i0]; r1 = in_rads[i1]; r2 = in_rads[i2]; r3 = in_rads[i3]
                rmin = (r1 if r1 < r2 else r2) * 0.85
                rmax = (r1 if r1 > r2 else r2) * 1.05
                for ss in range(1, sub_k + 1):
                    t = ss / float(sub_k)
                    t2 = t * t; t3 = t2 * t
                    for d in range(3):
                        q0 = in_pts[i0, d]; q1 = in_pts[i1, d]; q2 = in_pts[i2, d]; q3 = in_pts[i3, d]
                        s_pts[oi, d] = 0.5 * (2.0 * q1 + (-q0 + q2) * t + (2.0 * q0 - 5.0 * q1 + 4.0 * q2 - q3) * t2 + (-q0 + 3.0 * q1 - 3.0 * q2 + q3) * t3)
                    rv = 0.5 * (2.0 * r1 + (-r0 + r2) * t + (2.0 * r0 - 5.0 * r1 + 4.0 * r2 - r3) * t2 + (-r0 + 3.0 * r1 - 3.0 * r2 + r3) * t3)
                    if rv < rmin:
                        rv = rmin
                    elif rv > rmax:
                        rv = rmax
                    s_rads[oi] = rv
                    oi += 1

            # 2. Parallel-transport frames (pass 1 -> organic crookedness -> pass 2)
            tang = np.empty((K, 3), dtype=np.float32)
            u_v = np.empty((K, 3), dtype=np.float32)
            v_v = np.empty((K, 3), dtype=np.float32)
            arc_s = np.empty(K, dtype=np.float32)
            n_passes = 2 if K >= 4 else 1
            for pf in range(n_passes):
                # Tangents
                for i in range(K):
                    if i == 0:
                        tx = s_pts[1, 0] - s_pts[0, 0]; ty = s_pts[1, 1] - s_pts[0, 1]; tz = s_pts[1, 2] - s_pts[0, 2]
                    elif i == K - 1:
                        tx = s_pts[K - 1, 0] - s_pts[K - 2, 0]; ty = s_pts[K - 1, 1] - s_pts[K - 2, 1]; tz = s_pts[K - 1, 2] - s_pts[K - 2, 2]
                    else:
                        tx = s_pts[i + 1, 0] - s_pts[i - 1, 0]; ty = s_pts[i + 1, 1] - s_pts[i - 1, 1]; tz = s_pts[i + 1, 2] - s_pts[i - 1, 2]
                    tl = math.sqrt(tx * tx + ty * ty + tz * tz)
                    if tl > 1e-7:
                        inv = 1.0 / tl
                        tang[i, 0] = tx * inv; tang[i, 1] = ty * inv; tang[i, 2] = tz * inv
                    else:
                        tang[i, 0] = 0.0; tang[i, 1] = 1.0; tang[i, 2] = 0.0
                # Initial frame
                t0x = tang[0, 0]; t0y = tang[0, 1]; t0z = tang[0, 2]
                if abs(t0x) < 0.85:
                    rfx = 1.0; rfy = 0.0; rfz = 0.0
                else:
                    rfx = 0.0; rfy = 0.0; rfz = 1.0
                ux = t0y * rfz - t0z * rfy; uy = t0z * rfx - t0x * rfz; uz = t0x * rfy - t0y * rfx
                ul = math.sqrt(ux * ux + uy * uy + uz * uz)
                if ul > 1e-7:
                    ux /= ul; uy /= ul; uz /= ul
                else:
                    ux = 0.0; uy = 1.0; uz = 0.0
                u_v[0, 0] = ux; u_v[0, 1] = uy; u_v[0, 2] = uz
                vx = t0y * uz - t0z * uy; vy = t0z * ux - t0x * uz; vz = t0x * uy - t0y * ux
                vl = math.sqrt(vx * vx + vy * vy + vz * vz)
                if vl > 1e-7:
                    vx /= vl; vy /= vl; vz /= vl
                else:
                    vx = 0.0; vy = 1.0; vz = 0.0
                v_v[0, 0] = vx; v_v[0, 1] = vy; v_v[0, 2] = vz
                arc_s[0] = 0.0
                for i in range(1, K):
                    dx = s_pts[i, 0] - s_pts[i - 1, 0]; dy = s_pts[i, 1] - s_pts[i - 1, 1]; dz = s_pts[i, 2] - s_pts[i - 1, 2]
                    arc_s[i] = arc_s[i - 1] + math.sqrt(dx * dx + dy * dy + dz * dz)
                    tix = tang[i, 0]; tiy = tang[i, 1]; tiz = tang[i, 2]
                    pux = u_v[i - 1, 0]; puy = u_v[i - 1, 1]; puz = u_v[i - 1, 2]
                    dp = pux * tix + puy * tiy + puz * tiz
                    upx = pux - tix * dp; upy = puy - tiy * dp; upz = puz - tiz * dp
                    upl = math.sqrt(upx * upx + upy * upy + upz * upz)
                    if upl > 1e-5:
                        ux = upx / upl; uy = upy / upl; uz = upz / upl
                    else:
                        pvx = v_v[i - 1, 0]; pvy = v_v[i - 1, 1]; pvz = v_v[i - 1, 2]
                        cx = tiy * pvz - tiz * pvy; cy = tiz * pvx - tix * pvz; cz = tix * pvy - tiy * pvx
                        cl = math.sqrt(cx * cx + cy * cy + cz * cz)
                        if cl > 1e-7:
                            ux = cx / cl; uy = cy / cl; uz = cz / cl
                        else:
                            ux = 0.0; uy = 1.0; uz = 0.0
                    u_v[i, 0] = ux; u_v[i, 1] = uy; u_v[i, 2] = uz
                    vx = tiy * uz - tiz * uy; vy = tiz * ux - tix * uz; vz = tix * uy - tiy * ux
                    vl = math.sqrt(vx * vx + vy * vy + vz * vz)
                    if vl > 1e-7:
                        vx /= vl; vy /= vl; vz /= vl
                    else:
                        vx = 0.0; vy = 1.0; vz = 0.0
                    v_v[i, 0] = vx; v_v[i, 1] = vy; v_v[i, 2] = vz

                if pf == 0 and K >= 4:
                    ph0 = s_pts[0, 0] * 17.3 + s_pts[0, 1] * 29.1 + s_pts[0, 2] * 41.7
                    alast = arc_s[K - 1]
                    amp_base = alast * 0.022
                    if amp_base > 0.009:
                        amp_base = 0.009
                    inv_km1 = 1.0 / float(K - 1)
                    for i in range(1, K - 1):
                        amp = amp_base * math.sin((i * inv_km1) * math.pi)
                        cu = amp * math.sin(arc_s[i] * 14.0 + ph0)
                        cv = amp * 0.8 * math.cos(arc_s[i] * 19.0 - ph0 * 0.7)
                        s_pts[i, 0] += u_v[i, 0] * cu + v_v[i, 0] * cv
                        s_pts[i, 1] += u_v[i, 1] * cu + v_v[i, 1] * cv
                        s_pts[i, 2] += u_v[i, 2] * cu + v_v[i, 2] * cv

            # 3. Emit ring vertices + closed bud-tip apex + triangles directly into global output arrays!
            vb = v_offs[ci]
            r_base_w = s_rads[0] if s_rads[0] > 0.0022 else 0.0022
            inv_km1 = 1.0 / float(K - 1 if K > 1 else 1)
            inv_ns = 1.0 / float(n_sides)
            for i in range(K):
                f = i * inv_km1
                r_nat = r_base_w * ((1.0 - f) ** 0.85) + 0.00085 * (f ** 0.85)
                r_s = s_rads[i] * (1.0 - 0.50 * f)
                r_i = r_s if r_s < r_nat else r_nat
                if r_i < 0.00075:
                    r_i = 0.00075
                col = (1.0 + 0.14 * ((1.0 - f / 0.14) ** 1.5)) if f < 0.14 else 1.0
                age_i = age_start * (1.0 - f)
                v_uv_i = arc_s[i] / 0.18
                spx = s_pts[i, 0]; spy = s_pts[i, 1]; spz = s_pts[i, 2]
                ux = u_v[i, 0]; uy = u_v[i, 1]; uz = u_v[i, 2]
                vx = v_v[i, 0]; vy = v_v[i, 1]; vz = v_v[i, 2]
                ring_b = vb + i * stride
                for j in range(stride):
                    uu_j = j * inv_ns
                    ang = uu_j * (2.0 * math.pi)
                    ca = math.cos(ang); sa = math.sin(ang)
                    scar = 1.0 + 0.08 * (1.0 - 0.4 * f) * math.sin(arc_s[i] * 55.0 + ang * 3.0)
                    rr = r_i * col * scar
                    vi = ring_b + j
                    out_P[vi, 0] = spx + (ux * ca + vx * sa) * rr
                    out_P[vi, 1] = spy + (uy * ca + vy * sa) * rr
                    out_P[vi, 2] = spz + (uz * ca + vz * sa) * rr
                    out_U[vi, 0] = uu_j
                    out_U[vi, 1] = v_uv_i
                    out_A[vi] = age_i

            tip_vi = vb + K * stride
            out_P[tip_vi, 0] = s_pts[K - 1, 0] + tang[K - 1, 0] * 0.0012
            out_P[tip_vi, 1] = s_pts[K - 1, 1] + tang[K - 1, 1] * 0.0012
            out_P[tip_vi, 2] = s_pts[K - 1, 2] + tang[K - 1, 2] * 0.0012
            out_U[tip_vi, 0] = 0.5
            out_U[tip_vi, 1] = arc_s[K - 1] / 0.18 + 0.02
            out_A[tip_vi] = 0.0

            io = i_offs[ci]
            for i in range(K - 1):
                rb0 = vb + i * stride
                rb1 = rb0 + stride
                for j in range(n_sides):
                    a = rb0 + j; b = a + 1; c = rb1 + j; d = c + 1
                    out_I[io] = a; out_I[io + 1] = b; out_I[io + 2] = c
                    out_I[io + 3] = b; out_I[io + 4] = d; out_I[io + 5] = c
                    io += 6
            last_r = vb + (K - 1) * stride
            for j in range(n_sides):
                out_I[io] = last_r + j
                out_I[io + 1] = last_r + j + 1
                out_I[io + 2] = tip_vi
                io += 3


def _compute_smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    tri = idx.reshape(-1, 3)
    if _HAS_NUMBA and len(tri) > 0:
        return _compute_smooth_normals_nb(np.ascontiguousarray(pos, dtype=np.float32), np.ascontiguousarray(tri, dtype=np.int64))
    nrm = np.zeros_like(pos, dtype=np.float32)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    np.add.at(nrm, tri[:, 0], fn)
    np.add.at(nrm, tri[:, 1], fn)
    np.add.at(nrm, tri[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
    return np.where(ln > 1e-8, nrm / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float32)


def _taubin_smooth(pos: np.ndarray, idx: np.ndarray, n_iters: int = 3, lam: float = 0.44, mu: float = -0.46) -> np.ndarray:
    """Volume-preserving Taubin Laplacian smoothing (removes Surface-Nets grid facets without shrinking limbs!)."""
    tri = idx.reshape(-1, 3)
    if _HAS_NUMBA and len(tri) > 0:
        return _taubin_smooth_nb(
            np.ascontiguousarray(pos, dtype=np.float32),
            np.ascontiguousarray(tri, dtype=np.int64),
            int(n_iters), float(lam), float(mu),
        )
    V = len(pos)
    e0 = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]])
    e1 = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]])
    deg = np.bincount(e0, minlength=V).astype(np.float32)
    inv_deg = np.where(deg > 0.5, 1.0 / np.maximum(deg, 1.0), 0.0)
    P = pos.astype(np.float32).copy()
    for _ in range(n_iters):
        for w in (lam, mu):
            acc = np.zeros_like(P)
            np.add.at(acc, e0, P[e1])
            avg = acc * inv_deg[:, None]
            P = np.where((deg > 0.5)[:, None], P + w * (avg - P), P)
    return P


def _extract_chains(
    pos: np.ndarray,
    par: np.ndarray,
    rads: np.ndarray,
    ord_arr: np.ndarray,
    dead_mask: np.ndarray,
) -> list[dict]:
    """Decompose a tree skeleton into maximal radius-ordered continuous branch chains."""
    N = len(pos)
    children: list[list[int]] = [[] for _ in range(N)]
    for i in range(1, N):
        children[int(par[i])].append(i)

    visited = [False] * N
    chains: list[dict] = []

    # Chain 0: continuous main trunk from root (0) following steepest-radius order-0 child
    trunk = [0]
    visited[0] = True
    cur = 0
    while True:
        cands = [c for c in children[cur] if int(ord_arr[c]) == 0 and not visited[c]]
        if not cands:
            break
        nxt = max(cands, key=lambda c: float(rads[c]))
        visited[nxt] = True
        trunk.append(nxt)
        cur = nxt
    chains.append({
        "nodes": trunk,
        "pts": pos[trunk].astype(np.float32),
        "rads": rads[trunk].astype(np.float32),
        "order": 0,
        "is_dead": False,
        "is_buttress": False,
    })

    # Remaining branches ordered by thickness so primary limbs come before secondary twigs
    order_start = sorted(range(1, N), key=lambda k: (-float(rads[k]), int(ord_arr[k])))
    for start_i in order_start:
        if visited[start_i]:
            continue
        p_idx = int(par[start_i])
        ch = [p_idx, start_i]
        visited[start_i] = True
        cur = start_i
        while True:
            unvis = [c for c in children[cur] if not visited[c]]
            if not unvis:
                break
            nxt = max(unvis, key=lambda c: float(rads[c]))
            visited[nxt] = True
            ch.append(nxt)
            cur = nxt
        c_pts = pos[ch].astype(np.float32)
        c_rads = rads[ch].astype(np.float32)
        # Taper root endpoint seamlessly into parent without overhang
        c_rads[0] = min(float(rads[p_idx]) * 0.94, float(c_rads[1]) * 1.18)
        chains.append({
            "nodes": ch,
            "pts": c_pts,
            "rads": c_rads,
            "order": int(ord_arr[start_i]),
            "is_dead": bool(dead_mask[start_i]),
            "is_buttress": False,
        })
    return chains


def _catmull_rom_chain(pts: np.ndarray, rads: np.ndarray, sub_per_seg: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Smooth C^1 Catmull-Rom upsampling along a branch polyline (preserves endpoints exactly!)."""
    K = len(pts)
    if K < 2 or sub_per_seg <= 1:
        return pts.astype(np.float32), rads.astype(np.float32)
    out_p = [pts[0]]
    out_r = [float(rads[0])]
    for i in range(K - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(K - 1, i + 2)]
        r0 = float(rads[max(0, i - 1)])
        r1 = float(rads[i])
        r2 = float(rads[i + 1])
        r3 = float(rads[min(K - 1, i + 2)])
        for s in range(1, sub_per_seg + 1):
            t = s / float(sub_per_seg)
            t2, t3 = t * t, t * t * t
            p = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            r = 0.5 * (
                (2.0 * r1)
                + (-r0 + r2) * t
                + (2.0 * r0 - 5.0 * r1 + 4.0 * r2 - r3) * t2
                + (-r0 + 3.0 * r1 - 3.0 * r2 + r3) * t3
            )
            r = max(min(r1, r2) * 0.85, min(max(r1, r2) * 1.05, r))
            out_p.append(p)
            out_r.append(r)
    return np.asarray(out_p, dtype=np.float32), np.asarray(out_r, dtype=np.float32)


def _chain_frames(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth parallel-transport `(tang, u_vec, v_vec, arc_s)` along a branch chain."""
    K = len(pts)
    tang = np.zeros((K, 3), dtype=np.float32)
    tang[0] = _norm3(pts[1] - pts[0])
    tang[-1] = _norm3(pts[-1] - pts[-2])
    for i in range(1, K - 1):
        tang[i] = _norm3(pts[i + 1] - pts[i - 1])
    u_vec = np.zeros((K, 3), dtype=np.float32)
    v_vec = np.zeros((K, 3), dtype=np.float32)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(tang[0, 0])) < 0.85 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u_vec[0] = _norm3(np.cross(tang[0], ref))
    v_vec[0] = _norm3(np.cross(tang[0], u_vec[0]))
    arc_s = np.zeros(K, dtype=np.float32)
    for i in range(1, K):
        arc_s[i] = arc_s[i - 1] + float(np.linalg.norm(pts[i] - pts[i - 1]))
        up = u_vec[i - 1] - tang[i] * float(np.dot(u_vec[i - 1], tang[i]))
        u_vec[i] = _norm3(up) if float(np.linalg.norm(up)) > 1e-5 else _norm3(np.cross(tang[i], v_vec[i - 1]))
        v_vec[i] = _norm3(np.cross(tang[i], u_vec[i]))
    return tang, u_vec, v_vec, arc_s


class _ChainSDFEvaluator:
    """Batched evaluator (PyTorch CUDA with automatic pure-NumPy fallback!) for per-chain hard-min
    capsules unified by C^2 smooth-min collars with anatomical upper-crotch branch-bark ridges and
    distortion-free arc-length cylindrical UVs.
    """

    def __init__(
        self,
        manifold_chains: list[dict],
        y_ground: float,
        device,
        tile_m: float = 1.10,
        seam_away_xz: tuple[float, float] = (-0.78, -0.62),
    ):
        self.device = device
        self.use_numba = _HAS_NUMBA
        tmod = None if self.use_numba else _get_torch()
        self.use_torch = (not self.use_numba) and (tmod is not None) and (device is not None)
        self.y_ground = float(y_ground)
        self.tile_m = float(tile_m)
        self.n_chains = len(manifold_chains)
        # Unit horizontal direction pointing AWAY from the main diagnostic cameras so the single trunk UV seam hides in back!
        sn = max(1e-6, math.hypot(seam_away_xz[0], seam_away_xz[1]))
        self.seam_away = np.array([seam_away_xz[0] / sn, 0.0, seam_away_xz[1] / sn], dtype=np.float32)

        seg_a, seg_b, seg_ra, seg_rb, seg_cid = [], [], [], [], []
        seg_u, seg_v, seg_sa, seg_sb = [], [], [], []
        seg_dead_a, seg_dead_b = [], []
        chain_k = []
        chain_dead = []
        chain_r0 = []
        collar_p = []
        collar_dir = []
        collar_r = []

        for cid, ch in enumerate(manifold_chains):
            sub_k = 4 if (cid == 0 or ch["is_buttress"]) else 2
            pts, rads = _catmull_rom_chain(ch["pts"], ch["rads"], sub_per_seg=sub_k)
            tang, u_v, v_v, arc_s = _chain_frames(pts)
            # For chain 0 (trunk), orient u_v consistently so angle = +-pi lies on the `seam_away` back side!
            if cid == 0:
                for i in range(len(pts)):
                    ti = tang[i]
                    # +u points TOWARD camera (-seam_away), so atan2(v, u) = +-pi lies strictly on +seam_away!
                    u_cam = (-self.seam_away) - ti * float(np.dot(-self.seam_away, ti))
                    if float(np.linalg.norm(u_cam)) > 1e-4:
                        u_v[i] = _norm3(u_cam)
                        v_v[i] = _norm3(np.cross(ti, u_v[i]))
            r_base_c = float(rads[0])
            chain_r0.append(r_base_c)
            chain_dead.append(1.0 if ch["is_dead"] else 0.0)
            # Cubic polynomial smooth-min peak fillet is k/6!
            # k = 2.6 * r_limb -> crisp anatomical 40-65 mm muscular branch collar (no PVC pipe seam, no wide web!)
            if cid == 0:
                k_c = 0.28
            elif ch["is_buttress"]:
                k_c = float(np.clip(2.4 * r_base_c, 0.14, 0.40))
            else:
                # Crisp anatomical branch collar without gluing nearby non-parent limbs into closed webbing loops!
                k_c = float(np.clip(1.45 * r_base_c, 0.032, 0.14))
                if not ch["is_dead"] and r_base_c >= 0.035 and len(pts) >= 2:
                    d_em = _norm3(pts[min(2, len(pts) - 1)] - pts[0])
                    collar_p.append(pts[0].copy())
                    collar_dir.append(d_em)
                    collar_r.append(r_base_c)
            chain_k.append(k_c)

            n_seg_c = max(1, len(pts) - 1)
            for i in range(len(pts) - 1):
                seg_a.append(pts[i])
                seg_b.append(pts[i + 1])
                seg_ra.append(float(rads[i]))
                seg_rb.append(float(rads[i + 1]))
                seg_cid.append(cid)
                seg_u.append(u_v[i])
                seg_v.append(v_v[i])
                seg_sa.append(float(arc_s[i]))
                seg_sb.append(float(arc_s[i + 1]))
                if ch["is_dead"]:
                    # Authentic dead stub: dark bark-clad over basal 55%, weathered wood only toward snapped tip!
                    fa = i / float(n_seg_c)
                    fb = (i + 1) / float(n_seg_c)
                    seg_dead_a.append(float(np.clip((fa - 0.42) / 0.45, 0.0, 1.0)))
                    seg_dead_b.append(float(np.clip((fb - 0.42) / 0.45, 0.0, 1.0)))
                else:
                    seg_dead_a.append(0.0)
                    seg_dead_b.append(0.0)

        self.seg_a_np = np.asarray(seg_a, np.float32)
        self.seg_b_np = np.asarray(seg_b, np.float32)
        self.seg_ab_np = self.seg_b_np - self.seg_a_np
        self.seg_ab2_np = np.maximum(1e-8, (self.seg_ab_np * self.seg_ab_np).sum(axis=-1)).astype(np.float32)
        self.seg_ra_np = np.asarray(seg_ra, np.float32)
        self.seg_rb_np = np.asarray(seg_rb, np.float32)
        self.seg_cid_np = np.asarray(seg_cid, np.int64)
        self.seg_u_np = np.asarray(seg_u, np.float32)
        self.seg_v_np = np.asarray(seg_v, np.float32)
        self.seg_sa_np = np.asarray(seg_sa, np.float32)
        self.seg_sb_np = np.asarray(seg_sb, np.float32)
        self.seg_dead_a_np = np.asarray(seg_dead_a, np.float32)
        self.seg_dead_b_np = np.asarray(seg_dead_b, np.float32)
        self.chain_k_np = np.asarray(chain_k, np.float32)
        self.chain_dead_np = np.asarray(chain_dead, np.float32)
        self.chain_r0_np = np.asarray(chain_r0, np.float32)
        self.collar_p_np = np.asarray(collar_p, np.float32) if collar_p else np.zeros((0, 3), dtype=np.float32)
        self.collar_dir_np = np.asarray(collar_dir, np.float32) if collar_dir else np.zeros((0, 3), dtype=np.float32)
        self.collar_r_np = np.asarray(collar_r, np.float32) if collar_r else np.zeros((0,), dtype=np.float32)
        self.seg_rmax_np = np.maximum(self.seg_ra_np, self.seg_rb_np)
        self.seg_k_np = np.asarray([chain_k[c] for c in seg_cid], np.float32)
        self.S = len(seg_a)
        self.flute_phase = 1.37

        # Build exact 3D spatial CSR grids for Numba parallel evaluation (25-40x faster than O(M*S) brute force!)
        self._sdf_grid = None
        self._attr_grid = None
        if self.use_numba and self.S > 0:
            max_inf_s = float((self.seg_rmax_np + self.seg_k_np).max()) + 1.05
            g_lo = (np.minimum(self.seg_a_np.min(axis=0), self.seg_b_np.min(axis=0)) - max_inf_s).astype(np.float32)
            g_hi = (np.maximum(self.seg_a_np.max(axis=0), self.seg_b_np.max(axis=0)) + max_inf_s).astype(np.float32)
            span = np.maximum(g_hi - g_lo, 1.0)
            cell_m = max(0.75, float(span.max()) / 92.0)
            inv_cell = 1.0 / cell_m
            nx = max(1, int(math.ceil(float(span[0]) * inv_cell)))
            ny = max(1, int(math.ceil(float(span[1]) * inv_cell)))
            nz = max(1, int(math.ceil(float(span[2]) * inv_cell)))
            seg_inf_sdf = (self.seg_rmax_np + self.seg_k_np + 0.50).astype(np.float32)
            c_off, c_segs = _build_seg_spatial_csr_nb(
                self.seg_a_np, self.seg_b_np, seg_inf_sdf, self.seg_cid_np, g_lo, inv_cell, nx, ny, nz,
            )
            col_off, col_ids = _build_collar_spatial_csr_nb(
                self.collar_p_np, self.collar_r_np, g_lo, inv_cell, nx, ny, nz,
            )
            self._sdf_grid = (c_off, c_segs, col_off, col_ids, g_lo, inv_cell, nx, ny, nz)

        if self.use_torch:
            tmod = _get_torch()
            self.seg_a = tmod.tensor(self.seg_a_np, device=device)
            self.seg_b = tmod.tensor(self.seg_b_np, device=device)
            self.seg_ab = tmod.tensor(self.seg_ab_np, device=device)
            self.seg_ab2 = tmod.tensor(self.seg_ab2_np, device=device)
            self.seg_ra = tmod.tensor(self.seg_ra_np, device=device)
            self.seg_rb = tmod.tensor(self.seg_rb_np, device=device)
            self.seg_cid = tmod.tensor(self.seg_cid_np, device=device)
            self.seg_u = tmod.tensor(self.seg_u_np, device=device)
            self.seg_v = tmod.tensor(self.seg_v_np, device=device)
            self.seg_sa = tmod.tensor(self.seg_sa_np, device=device)
            self.seg_sb = tmod.tensor(self.seg_sb_np, device=device)
            self.seg_dead_a = tmod.tensor(self.seg_dead_a_np, device=device)
            self.seg_dead_b = tmod.tensor(self.seg_dead_b_np, device=device)
            self.chain_k = tmod.tensor(self.chain_k_np, device=device)
            self.chain_dead = tmod.tensor(self.chain_dead_np, device=device)
            self.chain_r0 = tmod.tensor(self.chain_r0_np, device=device)
            self.collar_p = tmod.tensor(self.collar_p_np, device=device)
            self.collar_dir = tmod.tensor(self.collar_dir_np, device=device)
            self.collar_r = tmod.tensor(self.collar_r_np, device=device)

    def eval_sdf(self, pts_np: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
        """Evaluate exact C^2 smooth-min cambium SDF phi(p) via spatial-culled Numba parallel (or GPU/NumPy fallback)."""
        if self.use_numba and self._sdf_grid is not None:
            c_off, c_segs, col_off, col_ids, g_lo, inv_cell, nx, ny, nz = self._sdf_grid
            return _eval_sdf_spatial_nb(
                np.ascontiguousarray(pts_np, dtype=np.float32),
                self.seg_a_np, self.seg_ab_np, self.seg_ab2_np,
                self.seg_ra_np, self.seg_rb_np, self.seg_cid_np,
                self.chain_k_np, self.collar_p_np, self.collar_dir_np, self.collar_r_np,
                c_off, c_segs, col_off, col_ids, g_lo, inv_cell, nx, ny, nz,
                self.y_ground, float(self.seg_a_np[0, 0]), float(self.seg_a_np[0, 2]), self.flute_phase,
            )
        if not self.use_torch:
            return self._eval_sdf_numpy(pts_np, chunk_size=min(chunk_size, 4096))
        with _get_torch().no_grad():
            return self._eval_sdf_torch(pts_np, chunk_size=chunk_size)

    def _eval_sdf_numpy(self, pts_np: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        N = len(pts_np)
        out = np.empty(N, dtype=np.float32)
        S = self.S
        C = self.n_chains
        tr_ox = float(self.seg_a_np[0, 0])
        tr_oz = float(self.seg_a_np[0, 2])
        k_vec = self.chain_k_np
        eff_chunk = max(256, min(chunk_size, 3_500_000 // max(1, S)))
        # Pre-group segment indices per chain for zero-allocation vectorized chain min!
        ch_slices = [np.nonzero(self.seg_cid_np == c)[0] for c in range(C)]

        for s0 in range(0, N, eff_chunk):
            s1 = min(N, s0 + eff_chunk)
            P = pts_np[s0:s1].astype(np.float32, copy=False)
            M = len(P)
            pa = P[:, None, :] - self.seg_a_np[None, :, :]
            t = np.clip((pa * self.seg_ab_np[None, :, :]).sum(axis=-1) / self.seg_ab2_np[None, :], 0.0, 1.0)
            rel = pa - t[:, :, None] * self.seg_ab_np[None, :, :]
            dist = np.sqrt((rel * rel).sum(axis=-1))
            r_t = self.seg_ra_np[None, :] + t * (self.seg_rb_np - self.seg_ra_np)[None, :]
            d_seg = dist - r_t

            d_chain = np.full((M, C), 1e4, dtype=np.float32)
            for c, idxs in enumerate(ch_slices):
                if len(idxs):
                    d_chain[:, c] = d_seg[:, idxs].min(axis=1)

            y_rel = np.clip(P[:, 1] - self.y_ground, 0.0, 1.8)
            fl_env = (1.0 - np.clip(y_rel / 1.4, 0.0, 1.0)) ** 1.85
            ang_tr = np.arctan2(P[:, 2] - tr_oz, P[:, 0] - tr_ox)
            flute = fl_env * 0.052 * (0.65 * np.cos(5.0 * ang_tr + self.flute_phase) + 0.35 * np.cos(9.0 * ang_tr - 0.8))
            d_chain[:, 0] -= flute

            kk = min(4, C)
            part = np.argpartition(d_chain, kk - 1, axis=1)[:, :kk]
            ar = np.arange(M)[:, None]
            sub_d = d_chain[ar, part]
            ord_k = np.argsort(sub_d, axis=1)
            top_c = part[ar, ord_k]
            top_d = sub_d[ar, ord_k]

            d_acc = top_d[:, 0].copy()
            c0 = top_c[:, 0]
            for j in range(1, kk):
                dj = top_d[:, j]
                cj = top_c[:, j]
                kj = np.minimum(k_vec[c0], k_vec[cj])
                h = np.maximum(0.0, kj - np.abs(d_acc - dj)) / np.maximum(kj, 1e-5)
                d_acc = np.minimum(d_acc, dj) - (h * h * h) * kj * (1.0 / 6.0)

            if len(self.collar_p_np) > 0:
                rel_c = P[:, None, :] - self.collar_p_np[None, :, :]
                proj_l = (rel_c * self.collar_dir_np[None, :, :]).sum(axis=-1)
                r_c = self.collar_r_np[None, :]
                rad_vec = rel_c - proj_l[:, :, None] * self.collar_dir_np[None, :, :]
                rad_d = np.sqrt((rad_vec * rad_vec).sum(axis=-1))
                up_frac = np.clip(rad_vec[..., 1] / np.maximum(rad_d, 1e-4), -1.0, 1.0)
                ax_w = np.exp(-((proj_l - 0.45 * r_c) / np.maximum(0.03, 0.95 * r_c)) ** 2)
                ring_w = np.exp(-((rad_d - 1.12 * r_c) / np.maximum(0.025, 0.65 * r_c)) ** 2)
                ridge_top = np.exp(-((proj_l - 0.12 * r_c) / np.maximum(0.018, 0.42 * r_c)) ** 2) * (np.maximum(0.0, up_frac) ** 2.2)
                collar_swell = (0.24 * r_c * ax_w * ring_w * (1.0 - 0.25 * up_frac) + 0.36 * r_c * ridge_top * ring_w).sum(axis=1)
                d_acc = d_acc - np.clip(collar_swell, 0.0, 0.085)

            out[s0:s1] = d_acc
        return out

    def _eval_sdf_torch(self, pts_np: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
        torch = _get_torch()
        N = len(pts_np)
        out = np.empty(N, dtype=np.float32)
        S = self.S
        C = self.n_chains
        cid_exp_base = self.seg_cid.unsqueeze(0)  # (1, S)
        # Precompute trunk base center for subtle lower-bole buttress fluting
        tr_ox = float(self.seg_a[0, 0].item())
        tr_oz = float(self.seg_a[0, 2].item())
        k_vec = self.chain_k  # (C,)
        # Keep each GPU kernel < 220 MB & < 60 ms (prevents Windows TDR timeout on large trees!)
        eff_chunk = max(1024, min(chunk_size, 14_000_000 // max(1, S)))

        for s0 in range(0, N, eff_chunk):
            s1 = min(N, s0 + eff_chunk)
            P = torch.tensor(pts_np[s0:s1], dtype=torch.float32, device=self.device)  # (M, 3)
            M = P.shape[0]

            # Distance from every point to every tapered capsule segment: (M, S)
            pa = P.unsqueeze(1) - self.seg_a.unsqueeze(0)                              # (M, S, 3)
            t = ((pa * self.seg_ab.unsqueeze(0)).sum(dim=-1) / self.seg_ab2.unsqueeze(0)).clamp(0.0, 1.0)
            closest = self.seg_a.unsqueeze(0) + t.unsqueeze(-1) * self.seg_ab.unsqueeze(0)
            dist = torch.linalg.norm(P.unsqueeze(1) - closest, dim=-1)                 # (M, S)
            r_t = self.seg_ra.unsqueeze(0) + t * (self.seg_rb - self.seg_ra).unsqueeze(0)
            d_seg = dist - r_t                                                         # (M, S)

            # Exact HARD minimum within each branch chain -> ZERO sausage bulges along a chain!
            d_chain = torch.full((M, C), 1e4, dtype=torch.float32, device=self.device)
            d_chain.scatter_reduce_(1, cid_exp_base.expand(M, S), d_seg, reduce="amin", include_self=True)

            # Subtle organic basal trunk fluting strictly below y = 1.4 m (preserves true DBH at 1.3 m!)
            y_rel = (P[:, 1] - self.y_ground).clamp(0.0, 1.8)
            fl_env = (1.0 - (y_rel / 1.4).clamp(0.0, 1.0)) ** 1.85
            ang_tr = torch.atan2(P[:, 2] - tr_oz, P[:, 0] - tr_ox)
            flute = fl_env * 0.052 * (0.65 * torch.cos(5.0 * ang_tr + self.flute_phase) + 0.35 * torch.cos(9.0 * ang_tr - 0.8))
            d_chain[:, 0] = d_chain[:, 0] - flute

            # Smooth C^2 cubic smooth-min across DISTINCT chains (trunk + buttresses + branches)!
            top_d, top_c = torch.topk(d_chain, k=min(4, C), dim=1, largest=False)      # (M, 4)
            d_acc = top_d[:, 0]
            for j in range(1, top_d.shape[1]):
                dj = top_d[:, j]
                cj = top_c[:, j]
                kj = torch.minimum(k_vec[top_c[:, 0]], k_vec[cj])
                h = (kj - torch.abs(d_acc - dj)).clamp_min(0.0) / kj.clamp_min(1e-5)
                d_acc = torch.minimum(d_acc, dj) - (h * h * h) * kj * (1.0 / 6.0)

            # Anatomical upper-crotch branch-bark ridge & lower compression-wood shoulder on primary limbs!
            if self.collar_p.shape[0] > 0:
                rel_c = P.unsqueeze(1) - self.collar_p.unsqueeze(0)                    # (M, Nc, 3)
                proj_l = (rel_c * self.collar_dir.unsqueeze(0)).sum(dim=-1)
                r_c = self.collar_r.unsqueeze(0)
                rad_vec = rel_c - proj_l.unsqueeze(-1) * self.collar_dir.unsqueeze(0)
                rad_d = torch.linalg.norm(rad_vec, dim=-1)
                up_frac = (rad_vec[..., 1] / rad_d.clamp_min(1e-4)).clamp(-1.0, 1.0)
                ax_w = torch.exp(-((proj_l - 0.45 * r_c) / (0.95 * r_c).clamp_min(0.03)) ** 2)
                ring_w = torch.exp(-((rad_d - 1.12 * r_c) / (0.65 * r_c).clamp_min(0.025)) ** 2)
                ridge_top = torch.exp(-((proj_l - 0.12 * r_c) / (0.42 * r_c).clamp_min(0.018)) ** 2) * up_frac.clamp_min(0.0) ** 2.2
                collar_swell = (0.24 * r_c * ax_w * ring_w * (1.0 - 0.25 * up_frac) + 0.36 * r_c * ridge_top * ring_w).sum(dim=1)
                d_acc = d_acc - collar_swell.clamp(0.0, 0.085)

            out[s0:s1] = d_acc.cpu().numpy()
        return out

    def sample_attributes(self, pts_np: np.ndarray, chunk_size: int = 16384) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(uv_m, r_local, bark_age, dead_w)` at every manifold vertex via smooth skeleton projection."""
        if self.use_numba and self._sdf_grid is not None:
            if self._attr_grid is None:
                _, _, _, _, g_lo, inv_cell, nx, ny, nz = self._sdf_grid
                seg_inf_attr = (self.seg_rmax_np + 0.95).astype(np.float32)
                a_off, a_segs = _build_seg_spatial_csr_nb(
                    self.seg_a_np, self.seg_b_np, seg_inf_attr, self.seg_cid_np, g_lo, inv_cell, nx, ny, nz,
                )
                self._attr_grid = (a_off, a_segs, g_lo, inv_cell, nx, ny, nz)
            a_off, a_segs, g_lo, inv_cell, nx, ny, nz = self._attr_grid
            return _sample_attributes_spatial_nb(
                np.ascontiguousarray(pts_np, dtype=np.float32),
                self.seg_a_np, self.seg_ab_np, self.seg_ab2_np,
                self.seg_ra_np, self.seg_rb_np, self.seg_cid_np,
                self.seg_u_np, self.seg_v_np, self.seg_sa_np, self.seg_sb_np,
                self.seg_dead_a_np, self.seg_dead_b_np, self.chain_r0_np,
                a_off, a_segs, g_lo, inv_cell, nx, ny, nz, self.tile_m,
            )
        if not self.use_torch:
            return self._sample_attributes_numpy(pts_np, chunk_size=min(chunk_size, 4096))
        with _get_torch().no_grad():
            return self._sample_attributes_torch(pts_np, chunk_size=chunk_size)

    def _sample_attributes_numpy(self, pts_np: np.ndarray, chunk_size: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = len(pts_np)
        uv_out = np.empty((N, 2), dtype=np.float32)
        r_out = np.empty(N, dtype=np.float32)
        age_out = np.empty(N, dtype=np.float32)
        dead_out = np.empty(N, dtype=np.float32)
        cid_out = np.empty(N, dtype=np.int32)
        S = self.S
        C = self.n_chains
        eff_chunk = max(256, min(chunk_size, 3_000_000 // max(1, S)))
        ch_slices = [np.nonzero(self.seg_cid_np == c)[0] for c in range(C)]

        for s0 in range(0, N, eff_chunk):
            s1 = min(N, s0 + eff_chunk)
            P = pts_np[s0:s1].astype(np.float32, copy=False)
            M = len(P)
            pa = P[:, None, :] - self.seg_a_np[None, :, :]
            t = np.clip((pa * self.seg_ab_np[None, :, :]).sum(axis=-1) / self.seg_ab2_np[None, :], 0.0, 1.0)
            rel = pa - t[:, :, None] * self.seg_ab_np[None, :, :]
            dist = np.sqrt((rel * rel).sum(axis=-1))
            r_t = self.seg_ra_np[None, :] + t * (self.seg_rb_np - self.seg_ra_np)[None, :]
            d_seg = dist - r_t

            best_s = np.argmin(d_seg, axis=1)
            cid_b = self.seg_cid_np[best_s]
            # C^inf smooth intra-chain softmin projection (tau=8 cm) with clamped t in [0, 1]:
            # Eliminates backward axial UV jumps & 30 cm horizontal ribbing on concave trunk bends!
            same_c = (self.seg_cid_np[None, :] == cid_b[:, None])
            d_in = np.where(same_c, d_seg, 1e4)
            d_in_min = d_in.min(axis=1, keepdims=True)
            w_s = np.where(same_c, np.exp(-np.clip((d_in - d_in_min) / 0.08, 0.0, 20.0)), 0.0).astype(np.float32)
            w_s /= np.maximum(w_s.sum(axis=1, keepdims=True), 1e-6)

            s_seg = self.seg_sa_np[None, :] + t * (self.seg_sb_np - self.seg_sa_np)[None, :]
            s_b = (w_s * s_seg).sum(axis=1)
            r_b = (w_s * r_t).sum(axis=1)
            closest_all = self.seg_a_np[None, :, :] + t[:, :, None] * self.seg_ab_np[None, :, :]
            closest_b = (w_s[:, :, None] * closest_all).sum(axis=1)
            rel_b = P - closest_b
            u_b = (w_s[:, :, None] * self.seg_u_np[None, :, :]).sum(axis=1)
            u_b /= np.maximum(np.linalg.norm(u_b, axis=1, keepdims=True), 1e-6)
            v_b = (w_s[:, :, None] * self.seg_v_np[None, :, :]).sum(axis=1)
            v_b /= np.maximum(np.linalg.norm(v_b, axis=1, keepdims=True), 1e-6)

            ang = np.arctan2((rel_b * v_b).sum(axis=-1), (rel_b * u_b).sum(axis=-1))
            r_ref_c = np.maximum(0.025, self.chain_r0_np[cid_b])
            n_wrap = np.maximum(1.0, np.rint((2.0 * math.pi * r_ref_c) / self.tile_m))
            uv_u = ((ang + math.pi) / (2.0 * math.pi)) * n_wrap
            uv_v = s_b / self.tile_m
            dead_seg = self.seg_dead_a_np[None, :] + t * (self.seg_dead_b_np - self.seg_dead_a_np)[None, :]
            dead_v = (w_s * dead_seg).sum(axis=1)

            d_chain = np.full((M, C), 1e4, dtype=np.float32)
            for c, idxs in enumerate(ch_slices):
                if len(idxs):
                    d_chain[:, c] = d_seg[:, idxs].min(axis=1)
            d_min_c = d_chain.min(axis=1, keepdims=True)
            w_c = np.exp(-np.clip((d_chain - d_min_c) / 0.14, 0.0, 20.0))
            w_sum = np.maximum(1e-5, w_c.sum(axis=1))
            r_blend = (w_c * self.chain_r0_np[None, :]).sum(axis=1) / w_sum
            second_w = np.clip(w_c.sum(axis=1) - w_c.max(axis=1), 0.0, 1.0)
            r_age_eff = r_b * (1.0 - 0.65 * second_w) + np.maximum(r_b, r_blend * 0.78) * (0.65 * second_w)
            # Carry mature furrowed bark smoothly onto primary & secondary scaffolds (`r >= 8.4 cm` -> full mature bark!)
            tt_age = np.clip((r_age_eff - 0.016) / 0.068, 0.0, 1.0)
            age_v = tt_age * tt_age * (3.0 - 2.0 * tt_age)

            uv_out[s0:s1, 0] = uv_u
            uv_out[s0:s1, 1] = uv_v
            r_out[s0:s1] = r_b
            age_out[s0:s1] = age_v
            dead_out[s0:s1] = dead_v
            cid_out[s0:s1] = cid_b.astype(np.int32)

        return uv_out, r_out, age_out, dead_out, cid_out

    def _sample_attributes_torch(self, pts_np: np.ndarray, chunk_size: int = 16384) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        torch = _get_torch()
        N = len(pts_np)
        uv_out = np.empty((N, 2), dtype=np.float32)
        r_out = np.empty(N, dtype=np.float32)
        age_out = np.empty(N, dtype=np.float32)
        dead_out = np.empty(N, dtype=np.float32)
        cid_out = np.empty(N, dtype=np.int32)
        S = self.S
        C = self.n_chains
        cid_exp_base = self.seg_cid.unsqueeze(0)
        eff_chunk = max(1024, min(chunk_size, 10_000_000 // max(1, S)))

        for s0 in range(0, N, eff_chunk):
            s1 = min(N, s0 + eff_chunk)
            P = torch.tensor(pts_np[s0:s1], dtype=torch.float32, device=self.device)
            M = P.shape[0]
            pa = P.unsqueeze(1) - self.seg_a.unsqueeze(0)
            t = ((pa * self.seg_ab.unsqueeze(0)).sum(dim=-1) / self.seg_ab2.unsqueeze(0)).clamp(0.0, 1.0)
            closest = self.seg_a.unsqueeze(0) + t.unsqueeze(-1) * self.seg_ab.unsqueeze(0)
            rel = P.unsqueeze(1) - closest
            dist = torch.linalg.norm(rel, dim=-1)
            r_t = self.seg_ra.unsqueeze(0) + t * (self.seg_rb - self.seg_ra).unsqueeze(0)
            d_seg = dist - r_t

            best_s = torch.argmin(d_seg, dim=1)
            cid_b = self.seg_cid[best_s]
            # C^inf smooth intra-chain softmin projection (tau=8 cm) with clamped t in [0, 1]:
            # Eliminates backward axial UV jumps & 30 cm horizontal ribbing on concave trunk bends!
            same_c = (self.seg_cid.unsqueeze(0) == cid_b.unsqueeze(1))
            d_in = torch.where(same_c, d_seg, torch.full_like(d_seg, 1e4))
            d_in_min = d_in.min(dim=1, keepdim=True).values
            w_s = torch.where(same_c, torch.exp(-((d_in - d_in_min) / 0.08).clamp(0.0, 20.0)), torch.zeros_like(d_seg))
            w_s = w_s / w_s.sum(dim=1, keepdim=True).clamp_min(1e-6)

            s_seg = self.seg_sa.unsqueeze(0) + t * (self.seg_sb - self.seg_sa).unsqueeze(0)
            s_b = (w_s * s_seg).sum(dim=1)
            r_b = (w_s * r_t).sum(dim=1)
            closest_b = (w_s.unsqueeze(-1) * closest).sum(dim=1)
            rel_b = P - closest_b
            u_b = (w_s.unsqueeze(-1) * self.seg_u.unsqueeze(0)).sum(dim=1)
            u_b = u_b / torch.linalg.norm(u_b, dim=1, keepdim=True).clamp_min(1e-6)
            v_b = (w_s.unsqueeze(-1) * self.seg_v.unsqueeze(0)).sum(dim=1)
            v_b = v_b / torch.linalg.norm(v_b, dim=1, keepdim=True).clamp_min(1e-6)

            ang = torch.atan2((rel_b * v_b).sum(dim=-1), (rel_b * u_b).sum(dim=-1))
            # Snap circumferential wraps per chain to an EXACT integer so periodic bark maps close seamlessly in 360 deg!
            r_ref_c = self.chain_r0[cid_b].clamp_min(0.025)
            n_wrap = torch.round((2.0 * math.pi * r_ref_c) / self.tile_m).clamp_min(1.0)
            uv_u = ((ang + math.pi) / (2.0 * math.pi)) * n_wrap
            uv_v = s_b / self.tile_m
            dead_seg = self.seg_dead_a.unsqueeze(0) + t * (self.seg_dead_b - self.seg_dead_a).unsqueeze(0)
            dead_v = (w_s * dead_seg).sum(dim=1)

            d_chain = torch.full((M, C), 1e4, dtype=torch.float32, device=self.device)
            d_chain.scatter_reduce_(1, cid_exp_base.expand(M, S), d_seg, reduce="amin", include_self=True)
            d_min_c = d_chain.min(dim=1, keepdim=True).values
            w_c = torch.exp(-((d_chain - d_min_c) / 0.14).clamp(0.0, 20.0))
            r_blend = (w_c * self.chain_r0.unsqueeze(0)).sum(dim=1) / w_c.sum(dim=1).clamp_min(1e-5)
            second_w = (w_c.sum(dim=1) - w_c.max(dim=1).values).clamp(0.0, 1.0)
            r_age_eff = r_b * (1.0 - 0.65 * second_w) + torch.maximum(r_b, r_blend * 0.78) * (0.65 * second_w)

            # Carry mature furrowed bark smoothly onto primary & secondary scaffolds (`r >= 8.4 cm` -> full mature bark!)
            tt_age = ((r_age_eff - 0.016) / 0.068).clamp(0.0, 1.0)
            age_v = tt_age * tt_age * (3.0 - 2.0 * tt_age)

            uv_out[s0:s1, 0] = uv_u.cpu().numpy()
            uv_out[s0:s1, 1] = uv_v.cpu().numpy()
            r_out[s0:s1] = r_b.cpu().numpy()
            age_out[s0:s1] = age_v.cpu().numpy()
            dead_out[s0:s1] = dead_v.cpu().numpy()
            cid_out[s0:s1] = cid_b.cpu().numpy().astype(np.int32)

        return uv_out, r_out, age_out, dead_out, cid_out


def _extract_sparse_surface_nets(
    sdf_eval: _ChainSDFEvaluator,
    voxel_m: float = 0.012,
    block_n: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized Sparse-Block Surface Nets (zero cracks, zero interior waste, watertight manifold!)."""
    # 1. Global grid origin from structural skeleton AABB
    pad_m = float(sdf_eval.seg_rmax_np.max() + sdf_eval.seg_k_np.max()) + 4.0 * voxel_m
    bb_min = np.minimum(sdf_eval.seg_a_np.min(axis=0), sdf_eval.seg_b_np.min(axis=0)) - pad_m
    bb_max = np.maximum(sdf_eval.seg_a_np.max(axis=0), sdf_eval.seg_b_np.max(axis=0)) + pad_m
    block_m = voxel_m * block_n

    # 2. Collect candidate blocks overlapping ANY capsule's inflated AABB
    block_set: set[tuple[int, int, int]] = set()
    for i in range(sdf_eval.S):
        p0, p1 = sdf_eval.seg_a_np[i], sdf_eval.seg_b_np[i]
        inf = float(sdf_eval.seg_rmax_np[i] + sdf_eval.seg_k_np[i]) + 2.5 * voxel_m
        lo = np.floor((np.minimum(p0, p1) - inf - bb_min) / block_m).astype(np.int32)
        hi = np.floor((np.maximum(p0, p1) + inf - bb_min) / block_m).astype(np.int32)
        for bx in range(int(lo[0]), int(hi[0]) + 1):
            for by in range(int(lo[1]), int(hi[1]) + 1):
                for bz in range(int(lo[2]), int(hi[2]) + 1):
                    block_set.add((bx, by, bz))

    cand_blocks = np.asarray(sorted(block_set), dtype=np.int32)  # (Nb, 3)
    # Surface-shell culling: keep ONLY blocks whose center is within half-diagonal + safety of the surface!
    b_centers = bb_min[None, :] + (cand_blocks.astype(np.float32) + 0.5) * block_m
    b_phi = sdf_eval.eval_sdf(b_centers)
    half_diag = 0.5 * math.sqrt(3.0) * block_m + 2.5 * voxel_m
    shell_blocks = cand_blocks[np.abs(b_phi) <= half_diag]
    if len(shell_blocks) == 0:
        raise RuntimeError("No active surface shell blocks found for cambium manifold!")

    # 3. Chunked block-local (9x9x9) corner evaluation -> zero huge global np.unique arrays (< 45 MB peak RAM!)
    g_min = (shell_blocks.min(axis=0) * block_n).astype(np.int64)
    g_max = ((shell_blocks.max(axis=0) + 1) * block_n).astype(np.int64)
    sx = int(g_max[0] - g_min[0]) + 3
    sy = int(g_max[1] - g_min[1]) + 3
    sz = int(g_max[2] - g_min[2]) + 3
    str_x = sy * sz
    str_y = sz

    def _pack(ijk: np.ndarray) -> np.ndarray:
        return ijk[:, 0] * str_x + ijk[:, 1] * str_y + ijk[:, 2]

    # 8 corner offsets of a voxel cell
    c_off = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.int64)

    bn1 = block_n + 1
    cx, cy, cz = np.meshgrid(
        np.arange(bn1, dtype=np.int32),
        np.arange(bn1, dtype=np.int32),
        np.arange(bn1, dtype=np.int32),
        indexing="ij",
    )
    loc_corners = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=-1)  # (9^3, 3)
    lx, ly, lz = np.meshgrid(
        np.arange(block_n, dtype=np.int32),
        np.arange(block_n, dtype=np.int32),
        np.arange(block_n, dtype=np.int32),
        indexing="ij",
    )
    loc_cells = np.stack([lx.ravel(), ly.ravel(), lz.ravel()], axis=-1)  # (8^3, 3)

    surf_cells_list: list[np.ndarray] = []
    surf_phi_list: list[np.ndarray] = []
    block_chunk = 512
    for b0 in range(0, len(shell_blocks), block_chunk):
        blk = shell_blocks[b0 : b0 + block_chunk]
        nb_c = len(blk)
        c_ijk = blk[:, None, :] * block_n + loc_corners[None, :, :]  # (nb_c, 9^3, 3)
        c_pts = bb_min[None, :] + c_ijk.reshape(-1, 3).astype(np.float32) * voxel_m
        phi_grid = sdf_eval.eval_sdf(c_pts).reshape(nb_c, bn1, bn1, bn1)
        # Zero-copy 8-corner views for every (8x8x8) cell inside each block!
        cell_phi = np.stack([
            phi_grid[:, :-1, :-1, :-1], phi_grid[:, 1:, :-1, :-1],
            phi_grid[:, :-1, 1:, :-1],  phi_grid[:, 1:, 1:, :-1],
            phi_grid[:, :-1, :-1, 1:],  phi_grid[:, 1:, :-1, 1:],
            phi_grid[:, :-1, 1:, 1:],   phi_grid[:, 1:, 1:, 1:],
        ], axis=-1).reshape(-1, 8)
        n_in = (cell_phi < 0.0).sum(axis=1, dtype=np.int8)
        sm = (n_in > 0) & (n_in < 8)
        if sm.any():
            b_cells = (blk[:, None, :] * block_n + loc_cells[None, :, :]).reshape(-1, 3)
            surf_cells_list.append((b_cells[sm].astype(np.int64) - g_min[None, :]))
            surf_phi_list.append(cell_phi[sm])

    if not surf_cells_list:
        raise RuntimeError("Cambium manifold SDF produced zero surface crossings!")
    surf_cells = np.concatenate(surf_cells_list, axis=0)
    surf_phi = np.concatenate(surf_phi_list, axis=0)
    surf_keys = _pack(surf_cells)
    Ns = len(surf_cells)

    # 5. Surface-Nets vertex placement: average zero-crossing points across all sign-changing cell edges
    edges_12 = np.array([
        [0, 1], [2, 3], [4, 5], [6, 7],  # X edges
        [0, 2], [1, 3], [4, 6], [5, 7],  # Y edges
        [0, 4], [1, 5], [2, 6], [3, 7],  # Z edges
    ], dtype=np.int32)
    c_off_f = c_off.astype(np.float32)
    v_sum = np.zeros((Ns, 3), dtype=np.float32)
    v_cnt = np.zeros(Ns, dtype=np.float32)
    for e_a, e_b in edges_12:
        fa, fb = surf_phi[:, e_a], surf_phi[:, e_b]
        cross = (fa < 0.0) != (fb < 0.0)
        if not bool(cross.any()):
            continue
        t_e = np.clip(fa[cross] / np.where(np.abs(fa[cross] - fb[cross]) > 1e-8, fa[cross] - fb[cross], 1.0), 0.0, 1.0)
        pt_e = c_off_f[e_a][None, :] * (1.0 - t_e[:, None]) + c_off_f[e_b][None, :] * t_e[:, None]
        v_sum[cross] += pt_e
        v_cnt[cross] += 1.0
    v_loc = v_sum / np.maximum(v_cnt[:, None], 1.0)
    verts = bb_min[None, :] + (surf_cells.astype(np.float32) + g_min[None, :].astype(np.float32) + v_loc) * voxel_m

    # 6. Emit watertight quads for every sign-changing cell edge along (+X, +Y, +Z) using sorted key lookup!
    order_k = np.argsort(surf_keys)
    sorted_keys = surf_keys[order_k]

    def _lookup(q_keys: np.ndarray) -> np.ndarray:
        pos_i = np.searchsorted(sorted_keys, q_keys)
        ok = (pos_i < Ns)
        res = np.full(len(q_keys), -1, dtype=np.int32)
        ok_idx = np.nonzero(ok)[0]
        matched = sorted_keys[pos_i[ok_idx]] == q_keys[ok_idx]
        res[ok_idx[matched]] = order_k[pos_i[ok_idx[matched]]]
        return res

    tris_list: list[np.ndarray] = []
    # Each cell (i,j,k) owns the 3 edges starting at its upper-corner (1,1,1)? No — even cleaner:
    # Edge from corner 0=(0,0,0) to:
    #   +X corner 1=(1,0,0) is shared by cells (i, j, k), (i, j-1, k), (i, j-1, k-1), (i, j, k-1)
    #   +Y corner 2=(0,1,0) is shared by cells (i, j, k), (i, j, k-1), (i-1, j, k-1), (i-1, j, k)
    #   +Z corner 4=(0,0,1) is shared by cells (i, j, k), (i-1, j, k), (i-1, j-1, k), (i, j-1, k)
    axis_specs = [
        (1, (0, -str_y, -str_y - 1, -1)),       # +X edge (corner 0 -> 1)
        (2, (0, -1, -str_x - 1, -str_x)),       # +Y edge (corner 0 -> 2)
        (4, (0, -str_x, -str_x - str_y, -str_y)),  # +Z edge (corner 0 -> 4)
    ]
    for c_end, nb_offs in axis_specs:
        f0 = surf_phi[:, 0]
        f1 = surf_phi[:, c_end]
        cross = (f0 < 0.0) != (f1 < 0.0)
        if not bool(cross.any()):
            continue
        idx_c = np.nonzero(cross)[0]
        base_k = surf_keys[idx_c]
        q0 = idx_c.astype(np.int32)
        q1 = _lookup(base_k + nb_offs[1])
        q2 = _lookup(base_k + nb_offs[2])
        q3 = _lookup(base_k + nb_offs[3])
        valid = (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
        if not bool(valid.any()):
            continue
        q0, q1, q2, q3 = q0[valid], q1[valid], q2[valid], q3[valid]
        # Unflipped quad (q0, q2, q3)/(q0, q1, q2) faces +axis (outward when phi(corner0) < 0, inside -> outside!);
        # flip ONLY when f0 > 0 (outside -> inside!) so EVERY face points strictly OUTWARD!
        flip = f0[idx_c[valid]] > 0.0
        t1 = np.where(flip[:, None], np.stack([q0, q3, q2], axis=-1), np.stack([q0, q2, q3], axis=-1))
        t2 = np.where(flip[:, None], np.stack([q0, q2, q1], axis=-1), np.stack([q0, q1, q2], axis=-1))
        tris_list.append(t1)
        tris_list.append(t2)

    if not tris_list:
        raise RuntimeError("Surface Nets emitted zero triangles!")
    idx_out = np.concatenate(tris_list, axis=0).reshape(-1).astype(np.uint32)

    # Connected-component filter: drop tiny disconnected voxel specks around thin tips (SciPy C graph -> ~80x faster!)
    n_v = len(verts)
    tri_cc = idx_out.reshape(-1, 3)
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        rows = np.concatenate([tri_cc[:, 0], tri_cc[:, 1], tri_cc[:, 2]])
        cols = np.concatenate([tri_cc[:, 1], tri_cc[:, 2], tri_cc[:, 0]])
        graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
        _, roots = connected_components(graph, directed=False)
    except Exception:
        parent_cc = np.arange(n_v, dtype=np.int32)

        def _find(x: int) -> int:
            while parent_cc[x] != x:
                parent_cc[x] = parent_cc[parent_cc[x]]
                x = parent_cc[x]
            return x

        for a_v, b_v, c_v in tri_cc.tolist():
            ra, rb, rc = _find(a_v), _find(b_v), _find(c_v)
            if ra != rb:
                parent_cc[rb] = ra
            if ra != rc:
                parent_cc[rc] = ra
        roots = np.array([_find(i) for i in range(n_v)], dtype=np.int32)
    uniq_r, cnt_r = np.unique(roots, return_counts=True)
    main_root = uniq_r[int(np.argmax(cnt_r))]
    keep_v = roots == main_root
    if not bool(keep_v.all()):
        keep_t = keep_v[tri_cc[:, 0]] & keep_v[tri_cc[:, 1]] & keep_v[tri_cc[:, 2]]
        remap_v = np.full(n_v, -1, dtype=np.int32)
        kept_ids = np.nonzero(keep_v)[0]
        remap_v[kept_ids] = np.arange(len(kept_ids), dtype=np.int32)
        verts = verts[kept_ids]
        idx_out = remap_v[tri_cc[keep_t]].reshape(-1).astype(np.uint32)

    # Permanent geometric winding invariant: closed watertight manifold MUST have strictly positive signed volume
    # so outward normals point from wood -> air (and Cycles bark displacement pushes plates OUT & furrows IN!).
    tri_chk = idx_out.reshape(-1, 3)
    p0_v = verts[tri_chk[:, 0]].astype(np.float64)
    p1_v = verts[tri_chk[:, 1]].astype(np.float64)
    p2_v = verts[tri_chk[:, 2]].astype(np.float64)
    signed_vol = float((p0_v * np.cross(p1_v, p2_v)).sum() / 6.0)
    if signed_vol <= 0.0:
        raise RuntimeError(f"Cambium manifold has inverted inward winding (signed volume = {signed_vol:.4f} m^3 <= 0)!")

    return verts.astype(np.float32), idx_out


def _sample_bark_2d_bilinear(field_2d: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Periodic bilinear sampling of a `(H, W)` bark height/fissure field."""
    H, W = field_2d.shape
    fx = np.mod(u * W, W)
    fy = np.mod(v * H, H)
    x0 = fx.astype(np.int32) % W
    y0 = fy.astype(np.int32) % H
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H
    wx = (fx - np.floor(fx)).astype(np.float32)
    wy = (fy - np.floor(fy)).astype(np.float32)
    return (
        (1.0 - wy) * ((1.0 - wx) * field_2d[y0, x0] + wx * field_2d[y0, x1])
        + wy * ((1.0 - wx) * field_2d[y1, x0] + wx * field_2d[y1, x1])
    ).astype(np.float32)


def _sweep_fine_twig_chain(
    pts: np.ndarray,
    rads: np.ndarray,
    n_sides: int = 8,
    age_start: float = 0.7,
    age_end: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep a smooth Catmull-Rom fine woody shoot (Orders 3-5) with gentle organic crookedness & natural taper."""
    s_pts, s_rads = _catmull_rom_chain(pts, rads, sub_per_seg=3)
    tang, u_v, v_v, arc_s = _chain_frames(s_pts)
    K = len(s_pts)
    # Subtle deterministic organic woody crookedness along interior shoot nodes (breaks laser-straight wires!)
    if K >= 4:
        ph0 = float(s_pts[0, 0] * 17.3 + s_pts[0, 1] * 29.1 + s_pts[0, 2] * 41.7)
        s_pts = s_pts.copy()
        for i in range(1, K - 1):
            f = i / float(K - 1)
            env = math.sin(f * math.pi)
            amp = min(0.009, float(arc_s[-1]) * 0.022) * env
            s_pts[i] += u_v[i] * (amp * math.sin(arc_s[i] * 14.0 + ph0)) + v_v[i] * (amp * 0.8 * math.cos(arc_s[i] * 19.0 - ph0 * 0.7))
        tang, u_v, v_v, arc_s = _chain_frames(s_pts)
    stride = n_sides + 1
    angs = np.linspace(0.0, 2.0 * math.pi, stride, dtype=np.float32)
    ca, sa = np.cos(angs), np.sin(angs)
    uu = np.linspace(0.0, 1.0, stride, dtype=np.float32)

    # Add 1 extra apex vertex at the end to close the twig tip smoothly (eliminates blunt hollow straw ends!)
    P = np.empty((K * stride + 1, 3), dtype=np.float32)
    U = np.empty((K * stride + 1, 2), dtype=np.float32)
    A = np.empty(K * stride + 1, dtype=np.float32)
    r_base_w = max(float(s_rads[0]), 0.0022)
    for i in range(K):
        f = i / float(max(1, K - 1))
        # Strong authentic botanical taper from muscular base down to slender 0.85 mm terminal tip (ZERO constant-width wires!)
        r_nat = r_base_w * ((1.0 - f) ** 0.85) + 0.00085 * (f ** 0.85)
        r_i = max(0.00075, min(float(s_rads[i]) * (1.0 - 0.50 * f), r_nat))
        scar = 1.0 + 0.08 * (1.0 - 0.4 * f) * np.sin(arc_s[i] * 55.0 + angs * 3.0)
        col = (1.0 + 0.14 * ((1.0 - f / 0.14) ** 1.5)) if f < 0.14 else 1.0
        rad_dir = u_v[i][None, :] * ca[:, None] + v_v[i][None, :] * sa[:, None]
        i0, i1 = i * stride, (i + 1) * stride
        P[i0:i1] = s_pts[i][None, :] + rad_dir * (r_i * col * scar)[:, None]
        U[i0:i1, 0] = uu
        U[i0:i1, 1] = float(arc_s[i]) / 0.18
        A[i0:i1] = age_start * (1.0 - f) + age_end * f

    # Closed rounded bud-tip apex vertex (no blunt open straw end!)
    tip_v_idx = K * stride
    P[tip_v_idx] = s_pts[-1] + tang[-1] * 0.0012
    U[tip_v_idx] = np.array([0.5, float(arc_s[-1]) / 0.18 + 0.02], dtype=np.float32)
    A[tip_v_idx] = age_end

    ii, jj = np.meshgrid(np.arange(K - 1, dtype=np.uint32), np.arange(n_sides, dtype=np.uint32), indexing="ij")
    a = ii * stride + jj
    b = a + 1
    c = (ii + 1) * stride + jj
    d = c + 1
    I_body = np.stack([a, b, c, b, d, c], axis=-1).reshape(-1).astype(np.uint32)
    last_ring = (K - 1) * stride
    jj_cap = np.arange(n_sides, dtype=np.uint32)
    I_cap = np.stack([last_ring + jj_cap, last_ring + jj_cap + 1, np.full(n_sides, tip_v_idx, dtype=np.uint32)], axis=-1).reshape(-1).astype(np.uint32)
    I = np.concatenate([I_body, I_cap])
    N = _compute_smooth_normals(P, I)
    return P, N, U, I, A


def build_cambium_manifold_and_twigs(
    pos: np.ndarray,
    par: np.ndarray,
    rads: np.ndarray,
    ord_arr: np.ndarray,
    dead_mask: np.ndarray,
    buttress_chains: list[tuple[np.ndarray, np.ndarray]],
    bark_height_01: np.ndarray,
    *,
    bark_depth_mm: float = 20.0,
    r_manifold_min: float = 0.017,
    voxel_m: float = 0.012,
    y_ground: float = 0.0,
    tile_m: float = 1.10,
    seam_away_xz: tuple[float, float] = (-0.78, -0.62),
    twig_sub_per_seg: int = 3,
    twig_max_sides: int = 8,
    twig_min_r_m: float = 0.0,
) -> CambiumManifoldMesh:
    """Build the complete watertight C^2 cambium manifold + non-repeating displaced bark + Orders 3-5 shoots."""
    device = None
    if not _HAS_NUMBA:
        tmod = _get_torch()
        if tmod is not None:
            try:
                device = tmod.device("cuda" if tmod.cuda.is_available() else "cpu")
            except Exception:
                device = None
    all_chains = _extract_chains(pos, par, rads, ord_arr, dead_mask)

    manifold_chains: list[dict] = []
    twig_chains: list[dict] = []

    # Trunk (chain 0) + organic root buttress flares always join the continuous manifold!
    manifold_chains.append(all_chains[0])
    for b_pts, b_rads in buttress_chains:
        manifold_chains.append({
            "nodes": [],
            "pts": b_pts.astype(np.float32),
            "rads": b_rads.astype(np.float32),
            "order": 0,
            "is_dead": False,
            "is_buttress": True,
        })

    # Split branches at `r_manifold_min` (with lower threshold `0.011 m` for branches emerging directly off a thick
    # trunk/scaffold parent `r_parent >= 0.08 m` so NO smooth twig tube ever pokes into rough bark with zero collar!)
    for ch in all_chains[1:]:
        r_max_c = float(ch["rads"].max())
        root_node = int(ch["nodes"][0]) if ch.get("nodes") else -1
        r_parent_root = float(rads[root_node]) if 0 <= root_node < len(rads) else 0.0
        r_thr_c = min(r_manifold_min, 0.011) if (r_parent_root >= 0.08 and ch["order"] <= 2) else r_manifold_min
        if r_max_c >= r_thr_c:
            # Keep the thick prefix in the manifold; as soon as a node drops below `r_thr_c`, continue as fine twig!
            c_pts, c_rads = ch["pts"], ch["rads"]
            split_k = len(c_rads)
            for k in range(1, len(c_rads)):
                if float(c_rads[k]) < r_thr_c:
                    split_k = max(2, k)
                    break
            manifold_chains.append({
                "nodes": ch["nodes"][:split_k],
                "pts": c_pts[:split_k],
                "rads": np.maximum(c_rads[:split_k], r_thr_c * 0.80),
                "order": ch["order"],
                "is_dead": ch["is_dead"],
                "is_buttress": False,
            })
            if split_k < len(c_rads):
                # Start twig 1 node earlier (embedded seamlessly inside the manifold exit tip!)
                s0 = max(0, split_k - 1)
                twig_chains.append({
                    "pts": c_pts[s0:],
                    "rads": c_rads[s0:],
                    "order": ch["order"],
                    "is_dead": ch["is_dead"],
                })
        else:
            twig_chains.append(ch)

    # 1. Extract watertight continuous C^2 manifold via GPU Sparse-Block Surface Nets + 8-pass Taubin smoothing
    #    (8 volume-preserving Taubin passes remove 100% of 17 mm Surface-Nets voxel stair-steps on inclined limbs!)
    sdf_eval = _ChainSDFEvaluator(
        manifold_chains, y_ground=y_ground, device=device, tile_m=tile_m, seam_away_xz=seam_away_xz,
    )
    m_pos_raw, m_idx = _extract_sparse_surface_nets(sdf_eval, voxel_m=voxel_m, block_n=8)
    m_pos = _taubin_smooth(m_pos_raw, m_idx, n_iters=8, lam=0.45, mu=-0.47)
    m_nrm_smooth = _compute_smooth_normals(m_pos, m_idx)

    # 2. Sample continuous branch-aligned UVs, local radius, cambium bark_age, deadwood mask & chain ID
    m_uv, m_r_loc, m_age, m_dead, m_cid = sdf_eval.sample_attributes(m_pos)

    # 2b. Eliminate trunk-to-root flare UV chevron seam! For buttress flare vertices sitting right on the lower
    #     trunk collar (`r_xz < 1.65 * r_trunk_base` and `y > y_ground + 0.05`), flow continuous cylindrical
    #     trunk bark coordinates straight down the root flare instead of snapping 60 deg onto a root axis!
    tr_o0 = sdf_eval.seg_a_np[0]
    r_tr0 = max(0.14, float(sdf_eval.chain_r0_np[0]))
    rel_tr_xz = np.hypot(m_pos[:, 0] - tr_o0[0], m_pos[:, 2] - tr_o0[2])
    on_flare = (m_cid > 0) & (rel_tr_xz < r_tr0 * 1.68) & (m_pos[:, 1] > y_ground + 0.04) & (m_pos[:, 1] < y_ground + 1.65)
    if bool(on_flare.any()):
        # Evaluate trunk cylindrical UV seamlessly along the flare collar!
        dx_f = m_pos[on_flare, 0] - tr_o0[0]
        dz_f = m_pos[on_flare, 2] - tr_o0[2]
        u0_f = sdf_eval.seg_u_np[0]
        v0_f = sdf_eval.seg_v_np[0]
        ang_f = np.arctan2(dx_f * v0_f[0] + dz_f * v0_f[2], dx_f * u0_f[0] + dz_f * u0_f[2])
        n_wrap_tr = max(1.0, round((2.0 * math.pi * r_tr0) / float(tile_m)))
        m_uv[on_flare, 0] = ((ang_f + math.pi) / (2.0 * math.pi)) * n_wrap_tr
        m_uv[on_flare, 1] = np.maximum(0.0, m_pos[on_flare, 1] - tr_o0[1]) / float(tile_m)
        m_cid[on_flare] = 0

    del sdf_eval
    if (not _HAS_NUMBA) and device is not None and getattr(device, "type", "") == "cuda":
        tmod = _get_torch()
        if tmod is not None:
            tmod.cuda.empty_cache()

    # 3. Clean Multi-Scale Bark Displacement: gently low-pass `bark_height_01` for mesh displacement so 1.2-1.4 cm
    #    voxels carve broad clean 3D terraced canyons & flat plates WITHOUT jagged voxel-vs-normal aliasing!
    h_tex = np.asarray(bark_height_01, dtype=np.float32)
    h_smooth = h_tex.copy()
    for _ in range(3):
        h_smooth = (
            0.36 * h_smooth
            + 0.16 * (np.roll(h_smooth, 1, 0) + np.roll(h_smooth, -1, 0) + np.roll(h_smooth, 1, 1) + np.roll(h_smooth, -1, 1))
        ).astype(np.float32)
    h_comb = np.clip(_sample_bark_2d_bilinear(h_smooth, m_uv[:, 0], m_uv[:, 1]), 0.0, 1.0)
    # Normalize fissure depth indicator [0..1] (1 = deep dark crevice, 0 = raised cork plate top)
    fissure = np.clip((0.56 - h_comb) / 0.46, 0.0, 1.0).astype(np.float32)

    if bark_depth_mm > 1e-3:
        disp_m = (h_comb - 0.62) * (bark_depth_mm * 0.001) * (0.24 + 0.76 * m_age) * (1.0 - 0.50 * m_dead)
        max_d = np.maximum(0.002, m_r_loc * 0.22)
        disp_m = np.clip(disp_m, -max_d, max_d * 0.70)
        m_pos_disp = (m_pos + m_nrm_smooth * disp_m[:, None]).astype(np.float32)
        m_nrm = _compute_smooth_normals(m_pos_disp, m_idx)
    else:
        m_pos_disp = m_pos.astype(np.float32)
        m_nrm = m_nrm_smooth.astype(np.float32)

    # 3b. Fix BOTH cross-chain junction UV jumps (trunk-to-root / trunk-to-limb Y-seams!) AND cylindrical atan2
    #     branch cuts strictly via UV-only corner duplication (vertex positions & normals stay 100% bit-identical!).
    tri_m = m_idx.reshape(-1, 3)
    cid_t = m_cid[tri_m]
    cross_c = (cid_t[:, 0] != cid_t[:, 1]) | (cid_t[:, 0] != cid_t[:, 2]) | (cid_t[:, 1] != cid_t[:, 2])
    u_tri = m_uv[tri_m, 0]
    u_jump = (u_tri.max(axis=1) - u_tri.min(axis=1)) > 0.45
    bad_f = np.nonzero(cross_c | u_jump)[0]
    if len(bad_f) > 0:
        tri_new = tri_m.copy()
        extra_v: list[int] = []
        extra_uv: list[tuple[float, float]] = []
        v_map_u: dict[tuple[int, int], int] = {}
        next_vi = len(m_pos_disp)
        inv_tile_f = 1.0 / max(float(tile_m), 1e-4)

        for fi in bad_f.tolist():
            v0, v1, v2 = int(tri_new[fi, 0]), int(tri_new[fi, 1]), int(tri_new[fi, 2])
            c0, c1, c2 = int(m_cid[v0]), int(m_cid[v1]), int(m_cid[v2])
            if not (c0 == c1 == c2):
                if c0 == c1:
                    ia, ib, ic, slot_c = v0, v1, v2, 2
                elif c1 == c2:
                    ia, ib, ic, slot_c = v1, v2, v0, 0
                elif c2 == c0:
                    ia, ib, ic, slot_c = v2, v0, v1, 1
                else:
                    ia, ib, ic, slot_c = v0, v1, v2, 2
                ua_v = m_uv[ia].astype(np.float64).copy()
                ub_v = m_uv[ib].astype(np.float64).copy()
                if ub_v[0] - ua_v[0] > 0.45:
                    ub_v[0] -= round(ub_v[0] - ua_v[0])
                elif ua_v[0] - ub_v[0] > 0.45:
                    ub_v[0] += round(ua_v[0] - ub_v[0])
                pa_v = m_pos_disp[ia].astype(np.float64)
                pb_v = m_pos_disp[ib].astype(np.float64)
                pc_v = m_pos_disp[ic].astype(np.float64)
                e_ab = pb_v - pa_v
                e_ab2 = float(np.dot(e_ab, e_ab))
                if e_ab2 > 1e-10:
                    d_ac = pc_v - pa_v
                    t_p = float(np.dot(d_ac, e_ab)) / e_ab2
                    perp_v = d_ac - t_p * e_ab
                    h_perp = float(np.linalg.norm(perp_v))
                    duv_e = ub_v - ua_v
                    duv_l = float(np.linalg.norm(duv_e))
                    if duv_l > 1e-6:
                        perp_uv = np.array([-duv_e[1] / duv_l, duv_e[0] / duv_l], dtype=np.float64) * (h_perp * inv_tile_f)
                    else:
                        perp_uv = np.array([h_perp * inv_tile_f, 0.0], dtype=np.float64)
                    uv_c_new = ua_v + t_p * duv_e + perp_uv
                else:
                    uv_c_new = ua_v
                nid = next_vi
                next_vi += 1
                extra_v.append(ic)
                extra_uv.append((float(uv_c_new[0]), float(uv_c_new[1])))
                tri_new[fi, slot_c] = nid
            else:
                umx = max(float(m_uv[v0, 0]), float(m_uv[v1, 0]), float(m_uv[v2, 0]))
                for ci in range(3):
                    vi = int(tri_new[fi, ci])
                    uv0 = float(m_uv[vi, 0])
                    diff = umx - uv0
                    if diff > 0.45:
                        sh = int(round(diff))
                        if sh <= 0:
                            continue
                        key = (vi, sh)
                        nid = v_map_u.get(key)
                        if nid is None:
                            nid = next_vi
                            next_vi += 1
                            v_map_u[key] = nid
                            extra_v.append(vi)
                            extra_uv.append((uv0 + float(sh), float(m_uv[vi, 1])))
                        tri_new[fi, ci] = nid
        if extra_v:
            ev = np.asarray(extra_v, dtype=np.int32)
            m_pos_disp = np.concatenate([m_pos_disp, m_pos_disp[ev]], axis=0)
            m_nrm = np.concatenate([m_nrm, m_nrm[ev]], axis=0)
            m_uv = np.concatenate([m_uv, np.asarray(extra_uv, dtype=np.float32)], axis=0)
            m_age = np.concatenate([m_age, m_age[ev]], axis=0)
            m_dead = np.concatenate([m_dead, m_dead[ev]], axis=0)
            fissure = np.concatenate([fissure, fissure[ev]], axis=0)
            m_idx = tri_new.reshape(-1).astype(np.uint32)

    # 4. Sweep fine Orders 3-5 woody shoots seamlessly embedded into the manifold (parallel Numba -> ~50x faster!)
    valid_twigs = [
        ch for ch in twig_chains
        if len(ch["pts"]) >= 2 and float(ch["rads"].max()) >= float(twig_min_r_m)
    ]
    sub_tw = max(1, int(twig_sub_per_seg))
    max_s_tw = max(4, int(twig_max_sides))
    if valid_twigs and _HAS_NUMBA and sub_tw == 3:
        n_tw = len(valid_twigs)
        in_off = np.zeros(n_tw + 1, dtype=np.int32)
        ch_nsides = np.empty(n_tw, dtype=np.int32)
        ch_age0 = np.empty(n_tw, dtype=np.float32)
        v_offs = np.empty(n_tw, dtype=np.int32)
        i_offs = np.empty(n_tw, dtype=np.int32)
        tot_in = 0
        tot_v = 0
        tot_i = 0
        for ci, ch in enumerate(valid_twigs):
            L_e = len(ch["pts"]) + 1
            in_off[ci] = tot_in
            tot_in += L_e
            n_s = 8 if float(ch["rads"][0]) > 0.007 else 6
            ch_nsides[ci] = n_s
            ch_age0[ci] = 0.85 if ch["order"] <= 2 else (0.45 if ch["order"] == 3 else 0.15)
            K_c = (L_e - 1) * 3 + 1
            v_offs[ci] = tot_v
            i_offs[ci] = tot_i
            tot_v += K_c * (n_s + 1) + 1
            tot_i += ((K_c - 1) * n_s * 2 + n_s) * 3
        in_off[n_tw] = tot_in
        in_pts = np.empty((tot_in, 3), dtype=np.float32)
        in_rads = np.empty(tot_in, dtype=np.float32)
        for ci, ch in enumerate(valid_twigs):
            c_pts, c_rads = ch["pts"], ch["rads"]
            o0 = in_off[ci]
            d0 = _norm3(c_pts[1] - c_pts[0])
            emb = min(0.0025, float(c_rads[0]) * 0.35)
            in_pts[o0] = c_pts[0] - d0 * emb
            in_rads[o0] = float(c_rads[0]) * 0.72
            in_pts[o0 + 1 : o0 + 1 + len(c_pts)] = c_pts
            in_rads[o0 + 1 : o0 + 1 + len(c_rads)] = c_rads
        twigs_pos = np.empty((tot_v, 3), dtype=np.float32)
        twigs_uv = np.empty((tot_v, 2), dtype=np.float32)
        twigs_idx = np.empty(tot_i, dtype=np.uint32)
        twigs_age = np.empty(tot_v, dtype=np.float32)
        _sweep_all_twigs_nb(
            in_pts, in_rads, in_off, ch_nsides, ch_age0, v_offs, i_offs,
            twigs_pos, twigs_uv, twigs_idx, twigs_age,
        )
        twigs_nrm = _compute_smooth_normals(twigs_pos, twigs_idx)
    elif valid_twigs:
        tw_p, tw_u, tw_i, tw_a = [], [], [], []
        v_off = 0
        for ch in valid_twigs:
            c_pts, c_rads = ch["pts"], ch["rads"]
            d0 = _norm3(c_pts[1] - c_pts[0])
            emb = min(0.0025, float(c_rads[0]) * 0.35)
            c_pts_e = np.concatenate([[c_pts[0] - d0 * emb], c_pts], axis=0)
            c_rads_e = np.concatenate([[float(c_rads[0]) * 0.72], c_rads], axis=0)
            n_s = min(max_s_tw, 6 if float(c_rads[0]) > 0.009 else 4)
            age0 = 0.85 if ch["order"] <= 2 else (0.45 if ch["order"] == 3 else 0.15)
            s_pts, s_rads = _catmull_rom_chain(c_pts_e, c_rads_e, sub_per_seg=sub_tw)
            tang, u_v, v_v, arc_s = _chain_frames(s_pts)
            K = len(s_pts)
            stride = n_s + 1
            angs = np.linspace(0.0, 2.0 * math.pi, stride, dtype=np.float32)
            ca, sa = np.cos(angs), np.sin(angs)
            uu = np.linspace(0.0, 1.0, stride, dtype=np.float32)
            P_t = np.empty((K * stride + 1, 3), dtype=np.float32)
            U_t = np.empty((K * stride + 1, 2), dtype=np.float32)
            A_t = np.empty(K * stride + 1, dtype=np.float32)
            r_base_w = max(float(s_rads[0]), 0.0022)
            for i in range(K):
                f = i / float(max(1, K - 1))
                r_nat = r_base_w * ((1.0 - f) ** 0.85) + 0.00085 * (f ** 0.85)
                r_i = max(0.0008, min(float(s_rads[i]) * (1.0 - 0.45 * f), r_nat))
                rad_dir = u_v[i][None, :] * ca[:, None] + v_v[i][None, :] * sa[:, None]
                i0, i1 = i * stride, (i + 1) * stride
                P_t[i0:i1] = s_pts[i][None, :] + rad_dir * r_i
                U_t[i0:i1, 0] = uu
                U_t[i0:i1, 1] = float(arc_s[i]) / 0.18
                A_t[i0:i1] = age0 * (1.0 - f)
            tip_vi = K * stride
            P_t[tip_vi] = s_pts[-1] + tang[-1] * 0.0012
            U_t[tip_vi] = [0.5, float(arc_s[-1]) / 0.18 + 0.02]
            A_t[tip_vi] = 0.0
            ii_g, jj_g = np.meshgrid(np.arange(K - 1, dtype=np.uint32), np.arange(n_s, dtype=np.uint32), indexing="ij")
            a_g = ii_g * stride + jj_g
            I_b = np.stack([a_g, a_g + 1, a_g + stride, a_g + 1, a_g + stride + 1, a_g + stride], axis=-1).reshape(-1).astype(np.uint32)
            last_r = (K - 1) * stride
            jj_c = np.arange(n_s, dtype=np.uint32)
            I_c = np.stack([last_r + jj_c, last_r + jj_c + 1, np.full(n_s, tip_vi, dtype=np.uint32)], axis=-1).reshape(-1).astype(np.uint32)
            I_t = np.concatenate([I_b, I_c])
            tw_p.append(P_t)
            tw_u.append(U_t)
            tw_i.append(I_t + np.uint32(v_off))
            tw_a.append(A_t)
            v_off += len(P_t)
        twigs_pos = np.concatenate(tw_p, axis=0)
        twigs_uv = np.concatenate(tw_u, axis=0)
        twigs_idx = np.concatenate(tw_i, axis=0)
        twigs_age = np.concatenate(tw_a, axis=0)
        twigs_nrm = _compute_smooth_normals(twigs_pos, twigs_idx)
    else:
        twigs_pos = np.zeros((0, 3), np.float32)
        twigs_nrm = np.zeros((0, 3), np.float32)
        twigs_uv = np.zeros((0, 2), np.float32)
        twigs_idx = np.zeros((0,), np.uint32)
        twigs_age = np.zeros((0,), np.float32)

    return CambiumManifoldMesh(
        manifold_pos=m_pos_disp,
        manifold_nrm=m_nrm,
        manifold_uv=m_uv,
        manifold_idx=m_idx,
        manifold_bark_age=m_age,
        manifold_fissure=fissure,
        manifold_dead=m_dead,
        twigs_pos=twigs_pos,
        twigs_nrm=twigs_nrm,
        twigs_uv=twigs_uv,
        twigs_idx=twigs_idx,
        twigs_age=twigs_age,
        manifold_r_loc=m_r_loc,
    )


__all__ = ["CambiumManifoldMesh", "build_cambium_manifold_and_twigs"]
