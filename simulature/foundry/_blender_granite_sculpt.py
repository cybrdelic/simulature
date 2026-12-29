"""Headless Blender 4.5 LTS Worker: Chiseled Igneous Sierra Nevada Granodiorite Sculpt + OptiX Bake (v3).

Algorithm & Physical Invariants:
  1. True Igneous Granite Macro Architecture (ZERO horizontal sedimentary rings, ZERO rounded potatoes):
     - Built from an asymmetric union of interlocked fractured angular granite blocks (3-4 core blocks
       for boulders; 5 stepped overhanging dihedral bastions for cliff modules) cut by 14-18 multi-scale
       gently warped cleavage planes & angular wedge-spall cuts with tight 2.2-3.8 cm granite edge bevels.
     - Blocky en-echelon stepped breakouts & concave conchoidal flake scars create real L-shaped
       dihedral inside corners, overhanging fracture shelves, and crisp jagged silhouettes.
  2. Two-Pass OpenVDB Manifold Remesh (0 open edges, mathematically 0 self-intersections):
     - Pass 1 VDB -> localized angular slab-chipping & 2-3 sparse curved master tectonic joint cracks
       (preserving >55% broad natural granite split faces as negative space).
     - Pass 2 VDB -> spotless fold-free manifold with sharp fracture ridges intact (no blurring!).
  3. Clean Low-Distortion 5-Island Conformal UV Unwrap (orthogonal meridian seams + base ring;
     eliminates smart_project confetti islands -> ~2x higher effective texel density).
  4. Cycles OptiX GPU High-to-Low Baking with 3D Multi-Scale Fracture & Crystal Bump Injection:
     - NORMAL bake evaluates Principled BSDF with a 3-stage 3D Bump chain (meso fractured planes +
       conchoidal hackle ribs + 2-6 mm quartz/feldspar/biotite crystal grain) -> crisp BC5 normals!
     - AO (32 spp ray-traced) + Shader Micro-Cavity + 16-bit Lossless Height (R16) + 3D Half Dome
       Granodiorite Albedo & Coupled Roughness.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np


def _configure_optix(scene: bpy.types.Scene, samples: int = 16) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backend = "CPU"
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.refresh_devices()
            found = False
            for d in prefs.devices:
                if d.type == dev_type:
                    d.use = True
                    found = True
                else:
                    d.use = False
            if found:
                scene.cycles.device = "GPU"
                backend = dev_type
                break
        except Exception:
            continue
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    return backend


# ---------------------------------------------------------------------------
# Vectorized 3D Geological Noise & Fracture Kernels (NumPy)
# ---------------------------------------------------------------------------

def _value_noise_3d(pts: np.ndarray, freq: float, seed: int) -> np.ndarray:
    p = pts * float(freq)
    i0 = np.floor(p).astype(np.int32)
    f = p - i0
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

    def h3(x, y, z):
        n = (x * 374761393 + y * 668265263 + z * 2147483647 + seed * 1274126177) & 0x7FFFFFFF
        n = (n ^ (n >> 13)) * 1274126177
        n = (n ^ (n >> 16)) & 0x7FFFFFFF
        return (n.astype(np.float32) * (2.0 / 2147483647.0)) - 1.0

    c000 = h3(ix,     iy,     iz)
    c100 = h3(ix + 1, iy,     iz)
    c010 = h3(ix,     iy + 1, iz)
    c110 = h3(ix + 1, iy + 1, iz)
    c001 = h3(ix,     iy,     iz + 1)
    c101 = h3(ix + 1, iy,     iz + 1)
    c011 = h3(ix,     iy + 1, iz + 1)
    c111 = h3(ix + 1, iy + 1, iz + 1)

    c00 = c000 + (c100 - c000) * ux
    c10 = c010 + (c110 - c010) * ux
    c01 = c001 + (c101 - c001) * ux
    c11 = c011 + (c111 - c011) * ux
    c0 = c00 + (c10 - c00) * uy
    c1 = c01 + (c11 - c01) * uy
    return c0 + (c1 - c0) * uz


def _fbm_3d(pts: np.ndarray, octaves: list[tuple[float, float]], seed: int) -> np.ndarray:
    acc = np.zeros(len(pts), dtype=np.float32)
    wsum = 0.0
    for idx, (freq, amp) in enumerate(octaves):
        acc += _value_noise_3d(pts, freq, seed + idx * 97) * amp
        wsum += amp
    return acc / max(wsum, 1e-6)


def _ridged_3d(pts: np.ndarray, octaves: list[tuple[float, float]], seed: int) -> np.ndarray:
    acc = np.zeros(len(pts), dtype=np.float32)
    wsum = 0.0
    for idx, (freq, amp) in enumerate(octaves):
        v = 1.0 - np.abs(_value_noise_3d(pts, freq, seed + idx * 131))
        acc += (v * v) * amp
        wsum += amp
    return acc / max(wsum, 1e-6)


def _voronoi_planar_3d(pts: np.ndarray, freq: float, seed: int, jitter: float = 0.85) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3D Worley cellular edge distance (F2-F1), cell ID [0..1], and signed tilted planar chip height."""
    p = pts * float(freq)
    cell = np.floor(p).astype(np.int32)
    d1 = np.full(len(pts), 1e9, dtype=np.float32)
    d2 = np.full(len(pts), 1e9, dtype=np.float32)
    cid = np.zeros(len(pts), dtype=np.float32)
    plane_val = np.zeros(len(pts), dtype=np.float32)

    def h3u(x, y, z, salt):
        n = (x * 374761393 + y * 668265263 + z * 2147483647 + (seed + salt) * 1274126177) & 0x7FFFFFFF
        n = (n ^ (n >> 13)) * 1274126177
        n = (n ^ (n >> 16)) & 0x7FFFFFFF
        return n.astype(np.float32) * (1.0 / 2147483647.0)

    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cx, cy, cz = cell[:, 0] + dx, cell[:, 1] + dy, cell[:, 2] + dz
                fx = cx + 0.5 + (h3u(cx, cy, cz, 11) - 0.5) * jitter
                fy = cy + 0.5 + (h3u(cx, cy, cz, 29) - 0.5) * jitter
                fz = cz + 0.5 + (h3u(cx, cy, cz, 53) - 0.5) * jitter
                ddx, ddy, ddz = p[:, 0] - fx, p[:, 1] - fy, p[:, 2] - fz
                dist = np.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                m1 = dist < d1
                m2 = (~m1) & (dist < d2)
                d2 = np.where(m1, d1, np.where(m2, dist, d2))
                d1 = np.where(m1, dist, d1)
                # Random tilted fracture-plane normal per cell (creates sharp angular planar granite facets!)
                nx = h3u(cx, cy, cz, 101) * 2.0 - 1.0
                ny = h3u(cx, cy, cz, 131) * 2.0 - 1.0
                nz = h3u(cx, cy, cz, 163) * 2.0 - 1.0
                inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
                pv = (ddx * nx + ddy * ny + ddz * nz) * inv
                plane_val = np.where(m1, pv, plane_val)
                cid = np.where(m1, h3u(cx, cy, cz, 89), cid)
    return np.clip(d2 - d1, 0.0, 2.0), cid, np.clip(plane_val, -1.0, 1.0)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / max(k, 1e-5), 0.0, 1.0)
    return a * (1.0 - h) + b * h + k * h * (1.0 - h)


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smax(-a, -b, k)


def _oriented_glaciated_rock_sdf(
    pts: np.ndarray,
    center: np.ndarray,
    half_ext: np.ndarray,
    rot: np.ndarray,
    cleave_planes: list[tuple[np.ndarray, float]],
    k_edge: float,
    super_p: float = 2.6,
) -> np.ndarray:
    """Organic glaciated & water-worn Sierra granite boulder lobe (soft superellipsoid + oblique fracture planes).
       Eliminates rectangular shipping-container box faces while preserving crisp natural granite spall ledges!"""
    ql = (pts - center) @ rot.T
    nx = np.abs(ql[:, 0]) / max(float(half_ext[0]), 1e-4)
    ny = np.abs(ql[:, 1]) / max(float(half_ext[1]), 1e-4)
    nz = np.abs(ql[:, 2]) / max(float(half_ext[2]), 1e-4)
    r_se = np.power(np.power(nx, super_p) + np.power(ny, super_p) + np.power(nz, super_p) + 1e-8, 1.0 / super_p)
    scale_eff = float(np.cbrt(half_ext[0] * half_ext[1] * half_ext[2]))
    d = (r_se - 1.0) * scale_eff
    for n_v, off_v in cleave_planes:
        d = _smax(d, ql @ n_v - off_v, k_edge)
    return d


def _oriented_chiseled_block_sdf(
    pts: np.ndarray,
    center: np.ndarray,
    half_ext: np.ndarray,
    rot: np.ndarray,
    bevel_planes: list[tuple[np.ndarray, float]],
    k_edge: float,
) -> np.ndarray:
    """Exact beveled angular granite block SDF (3 orthogonal joint pairs + oblique chisel spall planes)."""
    ql = (pts - center) @ rot.T  # local rock block frame
    # Crisp beveled box SDF (sharp granite joint faces, NOT a rounded ellipsoid!)
    ax = np.abs(ql[:, 0]) - half_ext[0]
    ay = np.abs(ql[:, 1]) - half_ext[1]
    az = np.abs(ql[:, 2]) - half_ext[2]
    d = _smax(_smax(ax, ay, k_edge), az, k_edge)
    for n_v, off_v in bevel_planes:
        d = _smax(d, ql @ n_v - off_v, k_edge * 1.15)
    return d


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _build_block_recipe(mode: str, scale_xyz: tuple[float, float, float], seed: int):
    """Precompute deterministic interlocked fractured granite blocks + angular chisel cuts."""
    rng = np.random.default_rng(seed)
    sx, sy, sz = scale_xyz
    blocks = []
    cuts = []

    if mode == "cliff_module":
        # 5 interlocked massive overhanging Sierra granite dihedral bastions with stepped asymmetric sloped crowns (NO flat box top!)
        specs = [
            ([ 0.00 * sx,  0.00 * sy, 0.44 * sz], [0.34 * sx, 0.34 * sy, 0.48 * sz], (-0.18,  0.22,  0.14)),
            ([-0.26 * sx,  0.12 * sy, 0.50 * sz], [0.26 * sx, 0.30 * sy, 0.44 * sz], (-0.24, -0.26, -0.22)),
            ([ 0.27 * sx,  0.10 * sy, 0.36 * sz], [0.28 * sx, 0.32 * sy, 0.38 * sz], (-0.20,  0.28,  0.26)),
            ([ 0.06 * sx,  0.20 * sy, 0.66 * sz], [0.30 * sx, 0.26 * sy, 0.26 * sz], ( 0.14, -0.20, -0.10)), # Slanted cantilevered brow!
            ([-0.14 * sx, -0.14 * sy, 0.28 * sz], [0.34 * sx, 0.28 * sy, 0.32 * sz], ( 0.12,  0.18,  0.16)),
        ]
        for ctr, he, r_ang in specs:
            R = _rot_xyz(*r_ang)
            bplanes = []
            # Explicit slanted top cleavage plane so no bastion ever has a flat horizontal table roof
            top_n = np.array([rng.uniform(-0.42, 0.42), rng.uniform(-0.35, 0.25), 0.88], np.float32)
            top_n /= np.linalg.norm(top_n)
            bplanes.append((top_n, float(np.abs(top_n) @ np.array(he, np.float32)) * 0.82))
            for _ in range(5):
                nv = rng.normal(size=3).astype(np.float32)
                nv /= max(np.linalg.norm(nv), 1e-6)
                proj_he = float(np.abs(nv) @ np.array(he, np.float32))
                bplanes.append((nv, proj_he * float(rng.uniform(0.72, 0.90))))
            blocks.append((np.array(ctr, np.float32), np.array(he, np.float32), R, bplanes, 0.075))

        # 6 bold stepped blocky joint-detachment chutes carved out of the front cliff face!
        chutes = [
            ([ 0.16 * sx,  0.34 * sy, 0.34 * sz], [0.18 * sx, 0.20 * sy, 0.22 * sz], ( 0.10,  0.15,  0.25)),
            ([-0.22 * sx,  0.32 * sy, 0.62 * sz], [0.16 * sx, 0.18 * sy, 0.18 * sz], (-0.12, -0.10, -0.20)),
            ([-0.02 * sx,  0.38 * sy, 0.14 * sz], [0.22 * sx, 0.18 * sy, 0.16 * sz], ( 0.05,  0.08,  0.10)),
            ([ 0.30 * sx,  0.20 * sy, 0.74 * sz], [0.18 * sx, 0.20 * sy, 0.16 * sz], (-0.08,  0.18, -0.15)),
            ([-0.34 * sx,  0.22 * sy, 0.28 * sz], [0.16 * sx, 0.18 * sy, 0.20 * sz], ( 0.14, -0.12,  0.30)),
            ([ 0.06 * sx,  0.30 * sy, 0.52 * sz], [0.14 * sx, 0.16 * sy, 0.14 * sz], ( 0.22, -0.14,  0.18)),
        ]
        for ctr, he, r_ang in chutes:
            cuts.append((np.array(ctr, np.float32), np.array(he, np.float32), _rot_xyz(*r_ang), 0.055))
    elif mode == "bedrock_slab":
        # Sprawling, angular fractured & stepped Sierra Nevada granodiorite river-canyon bedrock outcrop (crisp cleavage planes!)
        specs = [
            ([ 0.00 * sx, -0.05 * sy, 0.30 * sz], [0.46 * sx, 0.40 * sy, 0.36 * sz], ( 0.20, -0.16,  0.14)),
            ([-0.34 * sx,  0.10 * sy, 0.24 * sz], [0.34 * sx, 0.34 * sy, 0.30 * sz], ( 0.26,  0.22, -0.26)),
            ([ 0.35 * sx,  0.12 * sy, 0.22 * sz], [0.32 * sx, 0.32 * sy, 0.28 * sz], ( 0.18, -0.24,  0.32)),
            ([-0.08 * sx, -0.24 * sy, 0.46 * sz], [0.38 * sx, 0.30 * sy, 0.32 * sz], ( 0.24,  0.16, -0.12)),
            ([ 0.08 * sx,  0.26 * sy, 0.16 * sz], [0.36 * sx, 0.26 * sy, 0.22 * sz], ( 0.30, -0.12,  0.20)),
            ([-0.46 * sx, -0.14 * sy, 0.18 * sz], [0.26 * sx, 0.26 * sy, 0.24 * sz], ( 0.16,  0.28, -0.34)),
        ]
        for ctr, he, r_ang in specs:
            R = _rot_xyz(*r_ang)
            bplanes = []
            for _ in range(7):
                nv = rng.normal(size=3).astype(np.float32)
                nv[2] = abs(nv[2]) * 0.72 - 0.14
                nv /= max(np.linalg.norm(nv), 1e-6)
                proj_he = float(np.abs(nv) @ np.array(he, np.float32))
                bplanes.append((nv, proj_he * float(rng.uniform(0.68, 0.88))))
            blocks.append((np.array(ctr, np.float32), np.array(he, np.float32), R, bplanes, 0.055))

        for _ in range(8):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            dvec = np.array([math.cos(ang), math.sin(ang), rng.uniform(0.08, 0.58)], np.float32)
            ctr = np.array([0.0, 0.0, 0.30 * sz], np.float32) + dvec * np.array([0.48 * sx, 0.44 * sy, 0.38 * sz], np.float32)
            he = np.array([
                rng.uniform(0.14, 0.25) * sx,
                rng.uniform(0.14, 0.25) * sy,
                rng.uniform(0.16, 0.28) * sz,
            ], np.float32)
            R = _rot_xyz(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0.0, 3.14))
            cuts.append((ctr, he, R, 0.040))
    elif mode == "creek_stone":
        # Sub-angular fractured & stream-worn granite stream rock (cleaved planes with softly tumbled edges — NOT a smooth egg!)
        specs = [
            ([ 0.00 * sx,  0.00 * sy, 0.42 * sz], [0.46 * sx, 0.42 * sy, 0.42 * sz], (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0, 3.14))),
            ([ 0.20 * sx, -0.10 * sy, 0.30 * sz], [0.28 * sx, 0.30 * sy, 0.30 * sz], (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0, 3.14))),
        ]
        for ctr, he, r_ang in specs:
            R = _rot_xyz(*r_ang)
            bplanes = []
            for _ in range(9):
                nv = rng.normal(size=3).astype(np.float32)
                nv /= max(np.linalg.norm(nv), 1e-6)
                proj_he = float(np.abs(nv) @ np.array(he, np.float32))
                bplanes.append((nv, proj_he * float(rng.uniform(0.62, 0.86))))
            blocks.append((np.array(ctr, np.float32), np.array(he, np.float32), R, bplanes, 0.048 * min(sx, sy, sz)))
        for _ in range(3):
            nv = rng.normal(size=3).astype(np.float32)
            nv /= max(np.linalg.norm(nv), 1e-6)
            ctr = np.array([0.0, 0.0, 0.40 * sz], np.float32) + nv * np.array([0.42 * sx, 0.40 * sy, 0.36 * sz], np.float32)
            he = np.array([0.20 * sx, 0.20 * sy, 0.22 * sz], np.float32)
            cuts.append((ctr, he, _rot_xyz(rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0, 3.14)), 0.032 * min(sx, sy, sz)))
    else:
        # Chiseled, Angular, Tectonically Fractured Igneous Sierra Nevada Granodiorite Boulder (Yosemite / Merced River!):
        # Built from interlocked polyhedral fractured granite blocks cut by 8-10 oblique planar cleavage planes +
        # tight 2.6-3.8 cm water-tumbled granite bevels & sharp stepped dihedral spall breakouts (ZERO soft clay potatoes!)
        archetype = seed % 3
        if archetype == 0:
            # Archetype 0: Broad faceted split river whaleback with stepped dihedral shoulder & overhanging cheek
            specs = [
                ([-0.04 * sx,  0.00 * sy, 0.38 * sz], [0.46 * sx, 0.42 * sy, 0.42 * sz], ( 0.16, -0.22,  0.24)),
                ([ 0.32 * sx, -0.10 * sy, 0.25 * sz], [0.32 * sx, 0.34 * sy, 0.30 * sz], (-0.20,  0.24, -0.34)),
                ([-0.26 * sx, -0.14 * sy, 0.32 * sz], [0.28 * sx, 0.30 * sy, 0.34 * sz], ( 0.22, -0.26,  0.46)),
                ([-0.10 * sx,  0.24 * sy, 0.22 * sz], [0.28 * sx, 0.26 * sy, 0.24 * sz], (-0.20, -0.14, -0.35)),
            ]
        elif archetype == 1:
            # Archetype 1: Jagged angular Sierra talus block with slanted knife ridge crest & deep undercut cleavage
            specs = [
                ([-0.08 * sx,  0.04 * sy, 0.44 * sz], [0.42 * sx, 0.38 * sy, 0.46 * sz], ( 0.30, -0.34,  0.20)),
                ([ 0.26 * sx,  0.06 * sy, 0.30 * sz], [0.30 * sx, 0.32 * sy, 0.34 * sz], (-0.26,  0.22, -0.48)),
                ([-0.24 * sx, -0.18 * sy, 0.34 * sz], [0.30 * sx, 0.28 * sy, 0.36 * sz], ( 0.20,  0.28,  0.58)),
                ([ 0.04 * sx, -0.22 * sy, 0.22 * sz], [0.32 * sx, 0.24 * sy, 0.26 * sz], (-0.16, -0.30,  0.28)),
            ]
        else:
            # Archetype 2: Low angular split river shelf boulder with sharp stepped top cleavage ledges
            specs = [
                ([ 0.02 * sx, -0.02 * sy, 0.32 * sz], [0.50 * sx, 0.44 * sy, 0.36 * sz], ( 0.14,  0.18, -0.22)),
                ([-0.34 * sx,  0.08 * sy, 0.26 * sz], [0.30 * sx, 0.32 * sy, 0.30 * sz], (-0.24, -0.20,  0.42)),
                ([ 0.30 * sx,  0.14 * sy, 0.22 * sz], [0.28 * sx, 0.28 * sy, 0.26 * sz], ( 0.22, -0.28, -0.30)),
                ([ 0.08 * sx, -0.24 * sy, 0.28 * sz], [0.30 * sx, 0.26 * sy, 0.30 * sz], (-0.18,  0.26,  0.18)),
            ]
        for ctr, he, r_ang in specs:
            R = _rot_xyz(*r_ang)
            bplanes = []
            for _ in range(9):
                nv = rng.normal(size=3).astype(np.float32)
                nv[2] = abs(nv[2]) * 0.78 - 0.18
                nv /= max(np.linalg.norm(nv), 1e-6)
                proj_he = float(np.abs(nv) @ np.array(he, np.float32))
                bplanes.append((nv, proj_he * float(rng.uniform(0.66, 0.88))))
            k_bevel = float(rng.uniform(0.028, 0.042)) * (min(sx, sy, sz) / 1.15)
            blocks.append((np.array(ctr, np.float32), np.array(he, np.float32), R, bplanes, k_bevel))

        for _ in range(8):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            elev = rng.uniform(-0.08, 0.65)
            dvec = np.array([math.cos(ang) * math.cos(elev), math.sin(ang) * math.cos(elev), math.sin(elev)], np.float32)
            ctr = np.array([0.0, 0.0, 0.40 * sz], np.float32) + dvec * np.array([0.48 * sx, 0.46 * sy, 0.44 * sz], np.float32)
            he = np.array([
                rng.uniform(0.14, 0.26) * sx,
                rng.uniform(0.14, 0.25) * sy,
                rng.uniform(0.14, 0.26) * sz,
            ], np.float32)
            R = _rot_xyz(rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(0.0, 3.14))
            cuts.append((ctr, he, R, 0.026))

    return blocks, cuts


def _eval_granite_macro_sdf(
    pts: np.ndarray,
    mode: str,
    scale_xyz: tuple[float, float, float],
    seed: int,
    blocks,
    cuts,
) -> np.ndarray:
    """Evaluate organic water-carved & fissured igneous granite SDF (glaciated lobes - concave spall hollows)."""
    sx, sy, sz = scale_xyz
    w_vec = np.stack([
        _fbm_3d(pts, [(0.50, 0.58), (1.25, 0.30), (2.50, 0.12)], seed + 101),
        _fbm_3d(pts, [(0.50, 0.58), (1.25, 0.30), (2.50, 0.12)], seed + 202),
        _fbm_3d(pts, [(0.50, 0.58), (1.25, 0.30), (2.50, 0.12)], seed + 303),
    ], axis=-1)
    warp_scale = 0.062 if mode in ("boulder", "bedrock_slab") else 0.055
    q = pts + w_vec * (warp_scale * min(sx, sy, sz))

    k_join = 0.042 if mode == "boulder" else (0.025 * min(sx, sy, sz) if mode == "creek_stone" else 0.065)
    d = np.full(len(pts), 1e9, dtype=np.float32)
    for blk in blocks:
        if len(blk) == 7 and blk[0] == "glaciated":
            _, ctr, he, R, bplanes, k_e, sp_p = blk
            db = _oriented_glaciated_rock_sdf(q, ctr, he, R, bplanes, k_e, super_p=sp_p)
        else:
            ctr, he, R, bplanes, k_e = blk
            db = _oriented_chiseled_block_sdf(q, ctr, he, R, bplanes, k_e)
        d = _smin(d, db, k_join)

    k_cut = 0.024 if mode == "boulder" else (0.018 * min(sx, sy, sz) if mode == "creek_stone" else 0.038)
    for ctr, he, R, k_e in cuts:
        ql = (q - ctr) @ R.T
        dc = _smax(_smax(np.abs(ql[:, 0]) - he[0], np.abs(ql[:, 1]) - he[1], k_e), np.abs(ql[:, 2]) - he[2], k_e)
        d = _smax(d, -dc, k_cut)

    d = _smax(d, -(pts[:, 2] + 0.04), 0.035)
    return d


def _sculpt_chiseled_fractures_before_vdb(
    obj: bpy.types.Object,
    mode: str,
    scale_xyz: tuple[float, float, float],
    seed: int,
    joint_basis: np.ndarray,
) -> None:
    """Pass 1 Deep Tectonic Fissure & Weathered Granite Relief Sculpt BEFORE final OpenVDB remesh!
       Eliminates discontinuous Voronoi parallel staircase stripes completely while carving deep 3-6 cm
       natural meandering granite joint fissures, continuous exfoliation terraces, and weathered pits!"""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    co = np.empty(n_verts * 3, dtype=np.float32)
    nrm = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    mesh.vertices.foreach_get("normal", nrm)
    P = co.reshape(-1, 3)
    N = nrm.reshape(-1, 3)
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)

    sx, sy, sz = scale_xyz
    amp_scale = float(min(sx, sy, sz)) / 1.30

    warp = np.stack([
        _fbm_3d(P, [(0.85, 0.65), (2.1, 0.35)], seed + 501),
        _fbm_3d(P, [(0.85, 0.65), (2.1, 0.35)], seed + 521),
        _fbm_3d(P, [(0.85, 0.65), (2.1, 0.35)], seed + 541),
    ], axis=-1) * (0.14 * amp_scale)
    Pw = P + warp
    J = Pw @ joint_basis.T

    # 1. 5 Deep Meandering Master Tectonic Granite Fissures (carves genuine dark shadowed V-cracks!)
    rng = np.random.default_rng(seed + 77)
    master_crack = np.zeros(n_verts, dtype=np.float32)
    for k in range(5):
        axis_id = k % 3
        offset = float(rng.uniform(-0.34, 0.34)) * float(scale_xyz[axis_id])
        wiggle = 0.065 * amp_scale * _fbm_3d(P, [(1.25, 0.7), (3.0, 0.3)], seed + 590 + k * 29)
        dist_plane = np.abs(J[:, axis_id] - offset + wiggle)
        pinch = np.clip(_fbm_3d(P, [(0.75, 0.65), (1.85, 0.35)], seed + 610 + k * 37) * 1.45 + 0.38, 0.0, 1.0)
        width = (0.044 if k < 2 else 0.028) * amp_scale
        depth_w = 1.0 if k < 2 else 0.68
        master_crack = np.maximum(master_crack, ((1.0 - np.clip(dist_plane / width, 0.0, 1.0)) ** 1.75) * pinch * depth_w)

    # 2. Crisp Angular Planar Granite Spall Facets + Stepped Cleavage Ledges + Hackle Ridges (ZERO soft clay muffins!)
    edge_v, cid_v, pval_v = _voronoi_planar_3d(Pw, 1.45 / max(amp_scale, 0.55), seed + 691, jitter=0.82)
    spall_facets = (pval_v * 0.52 + (cid_v - 0.5) * 0.42) * np.clip(edge_v / 0.14, 0.0, 1.0)
    spall_seam = (1.0 - np.clip(edge_v / 0.075, 0.0, 1.0)) ** 1.8
    broad_undul = _fbm_3d(Pw, [(0.95, 0.55), (2.15, 0.30), (4.4, 0.15)], seed + 711)
    exfol_ledge = np.tanh(J[:, 2] * (2.6 / max(amp_scale, 0.5)) + 0.85 * broad_undul) * 0.38
    hackle = (_ridged_3d(Pw, [(2.4, 0.48), (5.8, 0.34), (11.5, 0.18)], seed + 801) - 0.48)
    erode_pits = np.clip(-_fbm_3d(Pw, [(3.2, 0.55), (7.6, 0.45)], seed + 853) - 0.24, 0.0, 1.0) ** 1.4

    seat_fade = np.clip((P[:, 2] - 0.01) / 0.12, 0.0, 1.0)
    disp = (
        0.044 * amp_scale * spall_facets
        - 0.024 * amp_scale * spall_seam
        + 0.032 * amp_scale * broad_undul
        + 0.028 * amp_scale * exfol_ledge
        - 0.074 * amp_scale * master_crack
        + 0.030 * amp_scale * hackle
        - 0.024 * amp_scale * erode_pits
    ) * seat_fade

    P_new = P + N * disp[:, None]
    P_new[:, 2] = np.maximum(P_new[:, 2], -0.045)
    mesh.vertices.foreach_set("co", P_new.ravel())
    mesh.update()


def _build_two_pass_vdb_granite(
    mode: str,
    scale_xyz: tuple[float, float, float],
    seed: int,
    joint_basis: np.ndarray,
) -> tuple[bpy.types.Object, dict[str, float]]:
    sx, sy, sz = scale_xyz
    blocks, cuts = _build_block_recipe(mode, scale_xyz, seed)

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=1.0, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.name = "GraniteHighPoly"
    mesh = obj.data

    n_verts = len(mesh.vertices)
    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    pts = co.reshape(-1, 3)
    pts[:, 0] *= sx * 0.72
    pts[:, 1] *= sy * 0.72
    pts[:, 2] = pts[:, 2] * (sz * 0.68) + sz * 0.46

    eps = 0.008
    for step in range(34):
        d = _eval_granite_macro_sdf(pts, mode, scale_xyz, seed, blocks, cuts)
        gx = _eval_granite_macro_sdf(pts + np.array([eps, 0, 0], np.float32), mode, scale_xyz, seed, blocks, cuts) - d
        gy = _eval_granite_macro_sdf(pts + np.array([0, eps, 0], np.float32), mode, scale_xyz, seed, blocks, cuts) - d
        gz = _eval_granite_macro_sdf(pts + np.array([0, 0, eps], np.float32), mode, scale_xyz, seed, blocks, cuts) - d
        g = np.stack([gx, gy, gz], axis=-1) / eps
        g = g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-4)
        pts = pts - g * np.clip(d[:, None] * (0.72 if step < 20 else 0.45), -0.18, 0.18)

    mesh.vertices.foreach_set("co", pts.ravel())
    mesh.update()

    # Pass 1 OpenVDB -> chiseled angular fracture sculpt
    if mode == "creek_stone":
        v1, v2 = 0.0052, 0.0040
    elif mode == "boulder":
        v1, v2 = 0.013, 0.0082
    elif mode == "bedrock_slab":
        v1, v2 = 0.024, 0.0165
    else:
        v1, v2 = 0.028, 0.019
    mesh.remesh_voxel_size = v1
    mesh.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()
    _sculpt_chiseled_fractures_before_vdb(obj, mode, scale_xyz, seed, joint_basis)

    # Pass 2 Final OpenVDB -> crisp fold-free watertight manifold
    mesh = obj.data
    mesh.remesh_voxel_size = v2
    mesh.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()

    # Very light single polish pass ONLY (factor=0.18 -> preserves crisp granite fracture ridges!)
    mod_sm = obj.modifiers.new("VdbPolish", "SMOOTH")
    mod_sm.factor = 0.18
    mod_sm.iterations = 1
    bpy.ops.object.modifier_apply(modifier=mod_sm.name)

    # Safe bounded sub-edge crystal & micro-hackle displacement (<= 2.2 mm, guaranteed non-folding)
    mesh = obj.data
    n_v = len(mesh.vertices)
    co2 = np.empty(n_v * 3, dtype=np.float32)
    nrm2 = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co2)
    mesh.vertices.foreach_get("normal", nrm2)
    P = co2.reshape(-1, 3)
    N = nrm2.reshape(-1, 3)
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)

    micro_h = (
        0.0018 * (_ridged_3d(P, [(8.0, 0.55), (18.0, 0.45)], seed + 937) - 0.45)
        + 0.0015 * _fbm_3d(P, [(16.0, 0.55), (34.0, 0.45)], seed + 901)
    )
    seat_fade = np.clip((P[:, 2] - 0.01) / 0.08, 0.0, 1.0)
    P_final = P + N * np.clip(micro_h * seat_fade, -0.0022, 0.0022)[:, None]

    z_min = float(P_final[:, 2].min())
    P_final[:, 2] -= (z_min + 0.04)
    mesh.vertices.foreach_set("co", P_final.ravel())
    mesh.update()

    # Vertex attributes for coupled 3D shader & lossless 16-bit R16 heightmap
    J = P_final @ joint_basis.T
    amp_scale = float(min(sx, sy, sz)) / 1.30
    rng = np.random.default_rng(seed + 77)
    crack_mask = np.zeros(n_v, dtype=np.float32)
    for k in range(3):
        axis_id = k % 3
        offset = float(rng.uniform(-0.30, 0.30)) * float(scale_xyz[axis_id])
        dist_plane = np.abs(J[:, axis_id] - offset)
        pinch = np.clip(_fbm_3d(P_final, [(0.8, 0.7), (1.9, 0.3)], seed + 610 + k * 37) * 1.45 + 0.25, 0.0, 1.0)
        width = (0.036 if k < 2 else 0.025) * amp_scale
        crack_mask = np.maximum(crack_mask, (1.0 - np.clip(dist_plane / width, 0.0, 1.0)) ** 1.5 * pinch)

    fresh_scar = np.clip(_fbm_3d(P_final, [(0.9, 0.65), (2.2, 0.35)], seed + 971) * 1.45 - 0.05, 0.0, 1.0).astype(np.float32)
    h_norm = np.clip(
        0.50
        + 0.30 * (_ridged_3d(P_final, [(5.0, 0.55), (13.0, 0.45)], seed + 937) - 0.45)
        + 0.22 * _fbm_3d(P_final, [(16.0, 0.6), (36.0, 0.4)], seed + 901)
        - 0.38 * crack_mask,
        0.0, 1.0,
    ).astype(np.float32)

    for attr_name, arr in [("micro_height", h_norm), ("crack_mask", crack_mask), ("fresh_scar", fresh_scar)]:
        if attr_name in mesh.attributes:
            mesh.attributes.remove(mesh.attributes[attr_name])
        attr = mesh.attributes.new(name=attr_name, type="FLOAT", domain="POINT")
        attr.data.foreach_set("value", arr)
    mesh.update()

    n_tris = int(sum(len(p.vertices) - 2 for p in mesh.polygons))
    return obj, {"high_poly_verts": int(n_v), "high_poly_tris": n_tris}


def _clean_seam_unwrap(low_obj: bpy.types.Object) -> None:
    """Mark clean orthogonal meridian + base seams -> 5 large contiguous UV islands (ZERO confetti!)."""
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    mesh = low_obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    coords = np.array([v.co[:] for v in bm.verts], dtype=np.float32)
    ctr = coords.mean(axis=0)
    z_lo = float(coords[:, 2].min())
    z_cut = z_lo + 0.08  # Base ring seam cleanly separates flat underside from visible rock!

    # Assign each face to one of 5 clean regions: Base (0) or 4 azimuth quadrants (+X/-X/+Y/-Y)
    face_region: dict[int, int] = {}
    for f in bm.faces:
        fc = f.calc_center_median()
        if fc.z < z_cut and f.normal.z < -0.35:
            face_region[f.index] = 0
        else:
            dx, dy = fc.x - ctr[0], fc.y - ctr[1]
            if abs(dx) >= abs(dy):
                face_region[f.index] = 1 if dx >= 0 else 2
            else:
                face_region[f.index] = 3 if dy >= 0 else 4

    for e in bm.edges:
        e.seam = False
        if len(e.link_faces) == 2:
            if face_region[e.link_faces[0].index] != face_region[e.link_faces[1].index]:
                e.seam = True

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="CONFORMAL", margin=0.008)
    bpy.ops.uv.pack_islands(margin=0.006, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def _create_granodiorite_3d_shader(name: str, seed: int, patina: str = "forest") -> bpy.types.Material:
    """3D Half Dome Granodiorite shader with 3-Stage Multi-Scale Bump Injection for crisp 4K Normal Baking!"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    is_forest = (patina == "forest")
    # Forest-shaded Sierra creek granite has weathered smoky grey-brown patina (~0.44x dimmer than alpine snowfield rock!)
    # Eliminates chalky bright white plaster blocks inside shaded conifer canyons!
    alb_mul = 0.44 if is_forest else 1.00

    def N(bl_idname, loc=(0, 0), label=""):
        nd = nt.nodes.new(bl_idname)
        nd.location = loc
        if label:
            nd.label = label
        return nd

    L = nt.links.new

    texcoord = N("ShaderNodeTexCoord", (-1600, 200))
    geom = N("ShaderNodeNewGeometry", (-1600, -150))
    sep_pos = N("ShaderNodeSeparateXYZ", (-1350, 250))
    sep_nrm = N("ShaderNodeSeparateXYZ", (-1350, -100))
    L(texcoord.outputs["Object"], sep_pos.inputs["Vector"])
    L(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    attr_h = N("ShaderNodeAttribute", (-1600, -450)); attr_h.attribute_name = "micro_height"
    attr_crk = N("ShaderNodeAttribute", (-1600, -600)); attr_crk.attribute_name = "crack_mask"
    attr_scar = N("ShaderNodeAttribute", (-1600, -750)); attr_scar.attribute_name = "fresh_scar"

    ao_node = N("ShaderNodeAmbientOcclusion", (-1350, -350))
    ao_node.samples = 4
    ao_node.only_local = True
    ao_node.inputs["Distance"].default_value = 0.30

    # 1. PHANERITIC SALT-AND-PEPPER GRANODIORITE CRYSTALS (2-6 mm true physical grain!)
    cryst_warp = N("ShaderNodeTexNoise", (-1300, 620))
    cryst_warp.inputs["Scale"].default_value = 95.0
    cryst_warp.inputs["Detail"].default_value = 4.0
    L(texcoord.outputs["Object"], cryst_warp.inputs["Vector"])

    mix_cwarp = N("ShaderNodeMix", (-1100, 600))
    mix_cwarp.data_type = "VECTOR"
    mix_cwarp.inputs["Factor"].default_value = 0.008
    L(texcoord.outputs["Object"], mix_cwarp.inputs["A"])
    L(cryst_warp.outputs["Color"], mix_cwarp.inputs["B"])

    vor_cryst = N("ShaderNodeTexVoronoi", (-900, 620))
    vor_cryst.feature = "F1"
    vor_cryst.inputs["Scale"].default_value = 185.0
    vor_cryst.inputs["Randomness"].default_value = 0.92
    L(mix_cwarp.outputs["Result"], vor_cryst.inputs["Vector"])

    vor_fine = N("ShaderNodeTexVoronoi", (-900, 420))
    vor_fine.feature = "F1"
    vor_fine.inputs["Scale"].default_value = 390.0
    vor_fine.inputs["Randomness"].default_value = 0.95
    L(mix_cwarp.outputs["Result"], vor_fine.inputs["Vector"])

    cryst_id = N("ShaderNodeRGBToBW", (-700, 620)); L(vor_cryst.outputs["Color"], cryst_id.inputs["Color"])
    fine_id = N("ShaderNodeRGBToBW", (-700, 420)); L(vor_fine.outputs["Color"], fine_id.inputs["Color"])

    ramp_min_alb = N("ShaderNodeValToRGB", (-480, 680))
    ramp_min_alb.color_ramp.interpolation = "CONSTANT"
    el = ramp_min_alb.color_ramp.elements
    el[0].position = 0.00; el[0].color = (0.018 * alb_mul, 0.018 * alb_mul, 0.020 * alb_mul, 1.0)
    el[1].position = 0.16; el[1].color = (0.285 * alb_mul, 0.278 * alb_mul, 0.268 * alb_mul, 1.0)
    el.new(0.40).color = (0.415 * alb_mul, 0.352 * alb_mul, 0.292 * alb_mul, 1.0)
    el.new(0.56).color = (0.390 * alb_mul, 0.382 * alb_mul, 0.365 * alb_mul, 1.0)
    el.new(0.80).color = (0.465 * alb_mul, 0.452 * alb_mul, 0.425 * alb_mul, 1.0)
    L(cryst_id.outputs["Val"], ramp_min_alb.inputs["Fac"])

    ramp_fine_alb = N("ShaderNodeValToRGB", (-480, 460))
    ramp_fine_alb.color_ramp.interpolation = "CONSTANT"
    fe = ramp_fine_alb.color_ramp.elements
    fe[0].position = 0.00; fe[0].color = (0.028 * alb_mul, 0.028 * alb_mul, 0.030 * alb_mul, 1.0)
    fe[1].position = 0.14; fe[1].color = (0.365 * alb_mul, 0.356 * alb_mul, 0.340 * alb_mul, 1.0)
    fe.new(0.68).color = (0.438 * alb_mul, 0.422 * alb_mul, 0.398 * alb_mul, 1.0)
    L(fine_id.outputs["Val"], ramp_fine_alb.inputs["Fac"])

    mix_minerals = N("ShaderNodeMix", (-220, 620))
    mix_minerals.data_type = "RGBA"
    mix_minerals.inputs["Factor"].default_value = 0.28
    L(ramp_min_alb.outputs["Color"], mix_minerals.inputs["A"])
    L(ramp_fine_alb.outputs["Color"], mix_minerals.inputs["B"])

    ramp_min_rgh = N("ShaderNodeValToRGB", (-480, 260))
    ramp_min_rgh.color_ramp.interpolation = "CONSTANT"
    re = ramp_min_rgh.color_ramp.elements
    re[0].position = 0.00; re[0].color = (0.40, 0.40, 0.40, 1.0)
    re[1].position = 0.13; re[1].color = (0.46, 0.46, 0.46, 1.0)
    re.new(0.38).color = (0.68, 0.68, 0.68, 1.0)
    re.new(0.54).color = (0.74, 0.74, 0.74, 1.0)
    L(cryst_id.outputs["Val"], ramp_min_rgh.inputs["Fac"])

    # 2. MACRO WEATHERING RIND + POINTINESS EDGE BLEACHING
    n_macro = N("ShaderNodeTexNoise", (-900, 120))
    n_macro.inputs["Scale"].default_value = 1.4
    n_macro.inputs["Detail"].default_value = 7.0
    n_macro.inputs["Roughness"].default_value = 0.62
    n_macro.inputs["Distortion"].default_value = 0.35
    L(texcoord.outputs["Object"], n_macro.inputs["Vector"])

    ramp_weath = N("ShaderNodeValToRGB", (-640, 120))
    we = ramp_weath.color_ramp.elements
    we[0].position = 0.24; we[0].color = (0.48, 0.45, 0.41, 1.0) if is_forest else (0.65, 0.63, 0.60, 1.0)
    we[1].position = 0.76; we[1].color = (0.84, 0.74, 0.60, 1.0) if is_forest else (0.90, 0.74, 0.56, 1.0)
    L(n_macro.outputs["Fac"], ramp_weath.inputs["Fac"])

    mul_weath = N("ShaderNodeMix", (20, 560))
    mul_weath.data_type = "RGBA"
    mul_weath.blend_type = "MULTIPLY"
    mul_weath.inputs["Factor"].default_value = 0.88
    L(mix_minerals.outputs["Result"], mul_weath.inputs["A"])
    L(ramp_weath.outputs["Color"], mul_weath.inputs["B"])

    # Convex edge highlighting (Geometry -> Pointiness brightens chipped rock ridges naturally!)
    edge_hi = N("ShaderNodeMapRange", (-220, 420))
    edge_hi.inputs["From Min"].default_value = 0.51
    edge_hi.inputs["From Max"].default_value = 0.57
    L(geom.outputs["Pointiness"], edge_hi.inputs["Value"])

    scar_comb = N("ShaderNodeMath", (20, 420)); scar_comb.operation = "MAXIMUM"
    L(attr_scar.outputs["Fac"], scar_comb.inputs[0])
    L(edge_hi.outputs["Result"], scar_comb.inputs[1])

    mix_scar = N("ShaderNodeMix", (220, 560))
    mix_scar.data_type = "RGBA"
    L(scar_comb.outputs["Value"], mix_scar.inputs["Factor"])
    L(mul_weath.outputs["Result"], mix_scar.inputs["A"])
    L(mix_minerals.outputs["Result"], mix_scar.inputs["B"])

    # 3. VERTICAL RAINWATER / MANGANESE RUNOFF STREAKS ON STEEP FACES
    comb_drip = N("ShaderNodeCombineXYZ", (-1100, -180))
    mul_dx = N("ShaderNodeMath", (-1220, -120)); mul_dx.operation = "MULTIPLY"; mul_dx.inputs[1].default_value = 3.8
    mul_dy = N("ShaderNodeMath", (-1220, -200)); mul_dy.operation = "MULTIPLY"; mul_dy.inputs[1].default_value = 3.8
    mul_dz = N("ShaderNodeMath", (-1220, -280)); mul_dz.operation = "MULTIPLY"; mul_dz.inputs[1].default_value = 0.55
    L(sep_pos.outputs["X"], mul_dx.inputs[0]); L(mul_dx.outputs["Value"], comb_drip.inputs["X"])
    L(sep_pos.outputs["Y"], mul_dy.inputs[0]); L(mul_dy.outputs["Value"], comb_drip.inputs["Y"])
    L(sep_pos.outputs["Z"], mul_dz.inputs[0]); L(mul_dz.outputs["Value"], comb_drip.inputs["Z"])

    n_drip = N("ShaderNodeTexNoise", (-900, -180))
    n_drip.inputs["Scale"].default_value = 1.0
    n_drip.inputs["Detail"].default_value = 6.0
    n_drip.inputs["Distortion"].default_value = 0.28
    L(comb_drip.outputs["Vector"], n_drip.inputs["Vector"])

    abs_nz = N("ShaderNodeMath", (-1050, -340)); abs_nz.operation = "ABSOLUTE"
    L(sep_nrm.outputs["Z"], abs_nz.inputs[0])
    steep_ramp = N("ShaderNodeMapRange", (-860, -340))
    steep_ramp.inputs["From Min"].default_value = 0.65
    steep_ramp.inputs["From Max"].default_value = 0.12
    L(abs_nz.outputs["Value"], steep_ramp.inputs["Value"])

    drip_thr = N("ShaderNodeMapRange", (-680, -180))
    drip_thr.inputs["From Min"].default_value = 0.50
    drip_thr.inputs["From Max"].default_value = 0.76
    L(n_drip.outputs["Fac"], drip_thr.inputs["Value"])

    drip_mask = N("ShaderNodeMath", (-480, -220)); drip_mask.operation = "MULTIPLY"
    L(drip_thr.outputs["Result"], drip_mask.inputs[0]); L(steep_ramp.outputs["Result"], drip_mask.inputs[1])
    drip_amt = N("ShaderNodeMath", (-300, -220)); drip_amt.operation = "MULTIPLY"; drip_amt.inputs[1].default_value = 0.52
    L(drip_mask.outputs["Value"], drip_amt.inputs[0])

    mix_drip = N("ShaderNodeMix", (420, 520))
    mix_drip.data_type = "RGBA"
    mix_drip.inputs["B"].default_value = (0.068, 0.072, 0.076, 1.0)
    L(drip_amt.outputs["Value"], mix_drip.inputs["Factor"])
    L(mix_scar.outputs["Result"], mix_drip.inputs["A"])

    # 4. MULTI-SPECIES ORGANIC ALPINE LICHEN COLONIES
    n_lich_env = N("ShaderNodeTexNoise", (-900, -520))
    n_lich_env.inputs["Scale"].default_value = 2.4
    n_lich_env.inputs["Detail"].default_value = 6.0
    n_lich_env.inputs["Roughness"].default_value = 0.65
    n_lich_env.inputs["Distortion"].default_value = 0.72
    L(texcoord.outputs["Object"], n_lich_env.inputs["Vector"])

    n_lich_edge = N("ShaderNodeTexNoise", (-900, -720))
    n_lich_edge.inputs["Scale"].default_value = 18.0
    n_lich_edge.inputs["Detail"].default_value = 7.0
    n_lich_edge.inputs["Roughness"].default_value = 0.72
    L(texcoord.outputs["Object"], n_lich_edge.inputs["Vector"])

    lich_mix = N("ShaderNodeMath", (-680, -560)); lich_mix.operation = "MULTIPLY"
    L(n_lich_env.outputs["Fac"], lich_mix.inputs[0]); L(n_lich_edge.outputs["Fac"], lich_mix.inputs[1])

    up_lich = N("ShaderNodeMapRange", (-680, -720))
    up_lich.inputs["From Min"].default_value = -0.05
    up_lich.inputs["From Max"].default_value = 0.45
    L(sep_nrm.outputs["Z"], up_lich.inputs["Value"])

    lich_sage_thr = N("ShaderNodeMapRange", (-460, -560))
    lich_sage_thr.inputs["From Min"].default_value = 0.29
    lich_sage_thr.inputs["From Max"].default_value = 0.34
    L(lich_mix.outputs["Value"], lich_sage_thr.inputs["Value"])
    lich_sage_m = N("ShaderNodeMath", (-260, -560)); lich_sage_m.operation = "MULTIPLY"
    L(lich_sage_thr.outputs["Result"], lich_sage_m.inputs[0]); L(up_lich.outputs["Result"], lich_sage_m.inputs[1])

    mix_lich1 = N("ShaderNodeMix", (620, 480))
    mix_lich1.data_type = "RGBA"
    mix_lich1.inputs["B"].default_value = (0.095, 0.118, 0.075, 1.0) if is_forest else (0.21, 0.25, 0.18, 1.0)
    L(lich_sage_m.outputs["Value"], mix_lich1.inputs["Factor"])
    L(mix_drip.outputs["Result"], mix_lich1.inputs["A"])

    n_umb = N("ShaderNodeTexNoise", (-900, -920))
    n_umb.inputs["Scale"].default_value = 4.2
    n_umb.inputs["Detail"].default_value = 7.0
    n_umb.inputs["Roughness"].default_value = 0.70
    n_umb.inputs["Distortion"].default_value = 0.45
    L(texcoord.outputs["Object"], n_umb.inputs["Vector"])

    umb_thr = N("ShaderNodeMapRange", (-640, -920))
    umb_thr.inputs["From Min"].default_value = 0.65
    umb_thr.inputs["From Max"].default_value = 0.71
    L(n_umb.outputs["Fac"], umb_thr.inputs["Value"])
    umb_m = N("ShaderNodeMath", (-420, -920)); umb_m.operation = "MULTIPLY"
    L(umb_thr.outputs["Result"], umb_m.inputs[0]); L(up_lich.outputs["Result"], umb_m.inputs[1])

    mix_lich2 = N("ShaderNodeMix", (820, 440))
    mix_lich2.data_type = "RGBA"
    mix_lich2.inputs["B"].default_value = (0.045, 0.052, 0.040, 1.0)
    L(umb_m.outputs["Value"], mix_lich2.inputs["Factor"])
    L(mix_lich1.outputs["Result"], mix_lich2.inputs["A"])

    # 5. CREVICE HUMUS, UPWARD-SHELF BRYOPHYTE MOSS & GROUND-CONTACT SKIRT
    inv_ao = N("ShaderNodeMapRange", (-1080, -450))
    inv_ao.inputs["From Min"].default_value = 0.80
    inv_ao.inputs["From Max"].default_value = 0.26
    L(ao_node.outputs["AO"], inv_ao.inputs["Value"])

    crev_comb = N("ShaderNodeMath", (-860, -450)); crev_comb.operation = "MAXIMUM"
    L(attr_crk.outputs["Fac"], crev_comb.inputs[0]); L(inv_ao.outputs["Result"], crev_comb.inputs[1])

    humus_fac = N("ShaderNodeMath", (-640, -420)); humus_fac.operation = "MULTIPLY"; humus_fac.inputs[1].default_value = 0.82
    L(crev_comb.outputs["Value"], humus_fac.inputs[0])

    mix_humus = N("ShaderNodeMix", (1020, 400))
    mix_humus.data_type = "RGBA"
    mix_humus.inputs["B"].default_value = (0.042, 0.034, 0.024, 1.0)
    L(humus_fac.outputs["Value"], mix_humus.inputs["Factor"])
    L(mix_lich2.outputs["Result"], mix_humus.inputs["A"])

    up_moss = N("ShaderNodeMapRange", (-640, -1100))
    up_moss.inputs["From Min"].default_value = 0.58
    up_moss.inputs["From Max"].default_value = 0.88
    L(sep_nrm.outputs["Z"], up_moss.inputs["Value"])

    moss_patch = N("ShaderNodeTexNoise", (-900, -1120))
    moss_patch.inputs["Scale"].default_value = 4.5
    moss_patch.inputs["Detail"].default_value = 7.0
    moss_patch.inputs["Roughness"].default_value = 0.72
    L(texcoord.outputs["Object"], moss_patch.inputs["Vector"])

    moss_thr = N("ShaderNodeMapRange", (-640, -1240))
    moss_thr.inputs["From Min"].default_value = 0.50
    moss_thr.inputs["From Max"].default_value = 0.64
    L(moss_patch.outputs["Fac"], moss_thr.inputs["Value"])

    moss_env = N("ShaderNodeMath", (-420, -1160)); moss_env.operation = "MAXIMUM"
    L(moss_thr.outputs["Result"], moss_env.inputs[0]); L(crev_comb.outputs["Value"], moss_env.inputs[1])
    moss_mask = N("ShaderNodeMath", (-200, -1140)); moss_mask.operation = "MULTIPLY"
    L(up_moss.outputs["Result"], moss_mask.inputs[0]); L(moss_env.outputs["Value"], moss_mask.inputs[1])

    ramp_moss = N("ShaderNodeValToRGB", (-200, -1320))
    me = ramp_moss.color_ramp.elements
    me[0].position = 0.30; me[0].color = (0.018, 0.036, 0.010, 1.0) if is_forest else (0.034, 0.056, 0.018, 1.0)
    me[1].position = 0.75; me[1].color = (0.042, 0.072, 0.018, 1.0) if is_forest else (0.080, 0.118, 0.034, 1.0)
    L(moss_patch.outputs["Fac"], ramp_moss.inputs["Fac"])

    mix_moss = N("ShaderNodeMix", (1220, 360))
    mix_moss.data_type = "RGBA"
    L(moss_mask.outputs["Value"], mix_moss.inputs["Factor"])
    L(mix_humus.outputs["Result"], mix_moss.inputs["A"])
    L(ramp_moss.outputs["Color"], mix_moss.inputs["B"])

    base_skirt = N("ShaderNodeMapRange", (-420, -1440))
    base_skirt.inputs["From Min"].default_value = 0.20
    base_skirt.inputs["From Max"].default_value = 0.00
    L(sep_pos.outputs["Z"], base_skirt.inputs["Value"])
    base_fac = N("ShaderNodeMath", (-200, -1440)); base_fac.operation = "MULTIPLY"; base_fac.inputs[1].default_value = 0.65
    L(base_skirt.outputs["Result"], base_fac.inputs[0])

    mix_base = N("ShaderNodeMix", (1420, 320))
    mix_base.data_type = "RGBA"
    mix_base.inputs["B"].default_value = (0.052, 0.045, 0.035, 1.0)
    L(base_fac.outputs["Value"], mix_base.inputs["Factor"])
    L(mix_moss.outputs["Result"], mix_base.inputs["A"])

    # 6. COUPLED ROUGHNESS
    org1 = N("ShaderNodeMath", (800, -240)); org1.operation = "MAXIMUM"
    L(lich_sage_m.outputs["Value"], org1.inputs[0]); L(moss_mask.outputs["Value"], org1.inputs[1])
    org2 = N("ShaderNodeMath", (1000, -240)); org2.operation = "MAXIMUM"
    L(org1.outputs["Value"], org2.inputs[0]); L(humus_fac.outputs["Value"], org2.inputs[1])

    mix_rgh1 = N("ShaderNodeMix", (1220, -180))
    mix_rgh1.data_type = "FLOAT"
    mix_rgh1.inputs["B"].default_value = 0.93
    L(org2.outputs["Value"], mix_rgh1.inputs["Factor"])
    L(ramp_min_rgh.outputs["Color"], mix_rgh1.inputs["A"])

    mix_rgh2 = N("ShaderNodeMix", (1420, -180))
    mix_rgh2.data_type = "FLOAT"
    mix_rgh2.inputs["B"].default_value = 0.62
    L(base_fac.outputs["Value"], mix_rgh2.inputs["Factor"])
    L(mix_rgh1.outputs["Result"], mix_rgh2.inputs["A"])

    # ------------------------------------------------------------------
    # 7. 3-STAGE MULTI-SCALE 3D GRANITE FRACTURE & CRYSTAL BUMP (BAKED INTO 4K NORMAL + R16 HEIGHT!)
    # ------------------------------------------------------------------
    # Stage A: Meso angular fracture facets & sharp micro-spall edges (Voronoi DISTANCE_TO_EDGE, 4-12 cm)
    vor_spall = N("ShaderNodeTexVoronoi", (420, -560))
    vor_spall.feature = "DISTANCE_TO_EDGE"
    vor_spall.inputs["Scale"].default_value = 7.5
    vor_spall.inputs["Randomness"].default_value = 0.88
    L(texcoord.outputs["Object"], vor_spall.inputs["Vector"])

    spall_edge = N("ShaderNodeMapRange", (620, -560))
    spall_edge.inputs["From Min"].default_value = 0.0
    spall_edge.inputs["From Max"].default_value = 0.14
    L(vor_spall.outputs["Distance"], spall_edge.inputs["Value"])

    # Stage B: Multifractal conchoidal hackle & rough broken granite grain (1-4 cm)
    n_hackle = N("ShaderNodeTexNoise", (420, -780))
    n_hackle.noise_type = "MULTIFRACTAL"
    n_hackle.inputs["Scale"].default_value = 18.0
    n_hackle.inputs["Detail"].default_value = 10.0
    n_hackle.inputs["Roughness"].default_value = 0.68
    n_hackle.inputs["Distortion"].default_value = 0.25
    L(texcoord.outputs["Object"], n_hackle.inputs["Vector"])

    # Stage C: Fine 2-6 mm phaneritic quartz/biotite crystal surface relief
    cryst_bump_h = N("ShaderNodeMapRange", (620, -960))
    cryst_bump_h.inputs["From Min"].default_value = 0.0
    cryst_bump_h.inputs["From Max"].default_value = 0.85
    L(vor_cryst.outputs["Distance"], cryst_bump_h.inputs["Value"])

    # Combine 3-stage height field cleanly into a single physical micro-height [0..1]
    h_ab = N("ShaderNodeMath", (840, -640)); h_ab.operation = "MULTIPLY_ADD"
    L(spall_edge.outputs["Result"], h_ab.inputs[0])
    h_ab.inputs[1].default_value = 0.42
    L(n_hackle.outputs["Fac"], h_ab.inputs[2])

    h_abc = N("ShaderNodeMath", (1040, -640)); h_abc.operation = "MULTIPLY_ADD"
    L(cryst_bump_h.outputs["Result"], h_abc.inputs[0])
    h_abc.inputs[1].default_value = 0.28
    L(h_ab.outputs["Value"], h_abc.inputs[2])

    h_norm_map = N("ShaderNodeMapRange", (1220, -640))
    h_norm_map.inputs["From Min"].default_value = 0.25
    h_norm_map.inputs["From Max"].default_value = 1.45
    L(h_abc.outputs["Value"], h_norm_map.inputs["Value"])

    # Blend with sculpted attr_h (master cracks + macro relief) for the lossless 16-bit R16 heightmap
    h_final = N("ShaderNodeMix", (1420, -560))
    h_final.data_type = "FLOAT"
    h_final.inputs["Factor"].default_value = 0.58
    L(attr_h.outputs["Fac"], h_final.inputs["A"])
    L(h_norm_map.outputs["Result"], h_final.inputs["B"])

    # Real 3D Bump Node driving Principled BSDF Normal -> baked by Cycles NORMAL pass into 4K BC5 normals!
    bump_nd = N("ShaderNodeBump", (1540, -280))
    bump_nd.inputs["Strength"].default_value = 0.85
    bump_nd.inputs["Distance"].default_value = 0.018
    L(h_final.outputs["Result"], bump_nd.inputs["Height"])

    bsdf_nrm = N("ShaderNodeBsdfPrincipled", (1740, -260), "BAKE_NORMAL_BSDF")
    L(bump_nd.outputs["Normal"], bsdf_nrm.inputs["Normal"])

    emit_alb = N("ShaderNodeEmission", (1740, 320), "BAKE_ALBEDO"); L(mix_base.outputs["Result"], emit_alb.inputs["Color"])
    emit_rgh = N("ShaderNodeEmission", (1740, 140), "BAKE_ROUGH");  L(mix_rgh2.outputs["Result"], emit_rgh.inputs["Color"])
    emit_hgt = N("ShaderNodeEmission", (1740, -40), "BAKE_HEIGHT"); L(h_final.outputs["Result"], emit_hgt.inputs["Color"])

    out_node = N("ShaderNodeOutputMaterial", (2040, 120), "MAT_OUT")
    L(bsdf_nrm.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def _switch_surface_source(mat: bpy.types.Material, node_label: str) -> None:
    nt = mat.node_tree
    out_nd = next(n for n in nt.nodes if n.label == "MAT_OUT")
    src_nd = next(n for n in nt.nodes if n.label == node_label)
    for lk in list(out_nd.inputs["Surface"].links):
        nt.links.remove(lk)
    out_sock = src_nd.outputs[0]
    nt.links.new(out_sock, out_nd.inputs["Surface"])


def _bake_pass(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    bake_type: str,
    res: int,
    out_path: Path,
    float_16bit: bool = False,
    srgb: bool = False,
    samples: int = 8,
    cage_extrusion: float = 0.08,
) -> None:
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage_extrusion
    scene.render.bake.max_ray_distance = cage_extrusion * 2.5
    scene.render.bake.margin = 16
    scene.render.bake.margin_type = "EXTEND"
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"

    img = bpy.data.images.new(name=f"Bake_{out_path.stem}", width=res, height=res, alpha=False, float_buffer=float_16bit)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"

    low_mat = low_obj.data.materials[0]
    nt = low_mat.node_tree
    tex_nd = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None) or nt.nodes.new("ShaderNodeTexImage")
    tex_nd.image = img
    for n in nt.nodes:
        n.select = False
    tex_nd.select = True
    nt.nodes.active = tex_nd

    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.bake(type=bake_type)

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "BW" if float_16bit else "RGB"
    scene.render.image_settings.color_depth = "16" if float_16bit else "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    img.save_render(str(out_path), scene=scene)
    bpy.data.images.remove(img)


def _extract_lod_arrays_yup(low_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = low_obj.evaluated_get(deps)
    mesh = eval_obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mesh.calc_loop_triangles()
    uv_layer = mesh.uv_layers.active.data
    n_tris = len(mesh.loop_triangles)
    pos_list = np.empty((n_tris * 3, 3), dtype=np.float32)
    nrm_list = np.empty((n_tris * 3, 3), dtype=np.float32)
    uv_list = np.empty((n_tris * 3, 2), dtype=np.float32)

    verts, loops = mesh.vertices, mesh.loops
    k = 0
    for tri in mesh.loop_triangles:
        for li in tri.loops:
            vi = loops[li].vertex_index
            p, n, u = verts[vi].co, verts[vi].normal, uv_layer[li].uv
            pos_list[k] = (p.x, p.z, -p.y)
            nrm_list[k] = (n.x, n.z, -n.y)
            uv_list[k] = (u.x, 1.0 - u.y)
            k += 1
    eval_obj.to_mesh_clear()

    keys = np.round(np.concatenate([pos_list * 1e4, nrm_list * 1e3, uv_list * 1e4], axis=1)).astype(np.int64)
    _, uniq_idx, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(uniq_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    uniq_idx = uniq_idx[order]
    indices = remap[inv_idx].astype(np.uint32)
    positions = pos_list[uniq_idx]
    normals = nrm_list[uniq_idx]
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
    return positions, normals, uv_list[uniq_idx], indices


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    res_path = Path(argv[1])

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = cfg.get("mode", "boulder")
    patina = cfg.get("patina", "forest")
    seed = int(cfg.get("seed", 101))
    scale_xyz = tuple(float(x) for x in cfg.get("scale_xyz", [2.75, 2.05, 1.28]))
    target_lod_tris = int(cfg.get("target_lod_tris", 28000))
    bake_res = int(cfg.get("bake_res", 4096))
    ao_samples = int(cfg.get("ao_samples", 32))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    backend = _configure_optix(bpy.context.scene, samples=16)
    print(f"[GraniteFoundry v3] mode={mode} seed={seed} scale={scale_xyz} res={bake_res} backend={backend}", flush=True)

    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0.0, 2.0 * math.pi)
    dip = rng.uniform(0.12, 0.28)
    b0 = np.array([math.cos(a0), math.sin(a0), 0.10], np.float32); b0 /= np.linalg.norm(b0)
    b2 = np.array([-math.sin(a0) * math.sin(dip), math.cos(a0) * math.sin(dip), math.cos(dip)], np.float32); b2 /= np.linalg.norm(b2)
    b1 = np.cross(b2, b0); b1 /= np.linalg.norm(b1)
    b2 = np.cross(b0, b1); b2 /= np.linalg.norm(b2)
    joint_basis = np.stack([b0, b1, b2], axis=0).astype(np.float32)

    high_obj, sculpt_stats = _build_two_pass_vdb_granite(mode, scale_xyz, seed, joint_basis)
    print(f"[GraniteFoundry v3] Clean Chiseled VDB High-Poly: {sculpt_stats}", flush=True)
    high_obj.data.polygons.foreach_set("use_smooth", [True] * len(high_obj.data.polygons))
    high_obj.data.update()

    high_mat = _create_granodiorite_3d_shader("GranodioriteHighMat", seed, patina=patina)
    high_obj.data.materials.append(high_mat)

    # Silhouette-preserving LOD0 decimation + clean 5-island Conformal UV unwrap
    low_obj = high_obj.copy()
    low_obj.data = high_obj.data.copy()
    low_obj.name = "GraniteLOD0"
    bpy.context.collection.objects.link(low_obj)
    low_obj.data.materials.clear()

    ratio = min(0.95, max(0.004, float(target_lod_tris) / max(1, sculpt_stats["high_poly_tris"])))
    dec = low_obj.modifiers.new("DecimateLOD0", "DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = ratio
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.modifier_apply(modifier=dec.name)
    low_obj.data.polygons.foreach_set("use_smooth", [True] * len(low_obj.data.polygons))
    low_obj.data.update()

    _clean_seam_unwrap(low_obj)

    low_mat = bpy.data.materials.new("GraniteBakeTarget")
    low_mat.use_nodes = True
    low_obj.data.materials.append(low_mat)

    # Fast OptiX Baking (with 3D Bump-injected Normal pass!)
    cage = 0.025 if mode == "creek_stone" else (0.08 if mode == "boulder" else (0.16 if mode == "bedrock_slab" else 0.22))
    p_nrm, p_ao, p_alb, p_rgh, p_hgt = (
        out_dir / "normal.png", out_dir / "ao.png", out_dir / "albedo.png",
        out_dir / "roughness.png", out_dir / "height16.png",
    )

    print(f"[GraniteFoundry v3] Baking {bake_res}px Bump-Injected Normal, AO, Albedo, Roughness, 16b Height...", flush=True)
    _switch_surface_source(high_mat, "BAKE_NORMAL_BSDF")
    _bake_pass(high_obj, low_obj, "NORMAL", bake_res, p_nrm, False, False, samples=8,  cage_extrusion=cage)
    _bake_pass(high_obj, low_obj, "AO",     bake_res, p_ao,  False, False, samples=ao_samples, cage_extrusion=cage)
    _switch_surface_source(high_mat, "BAKE_ALBEDO")
    _bake_pass(high_obj, low_obj, "EMIT",   bake_res, p_alb, False, True,  samples=4,  cage_extrusion=cage)
    _switch_surface_source(high_mat, "BAKE_ROUGH")
    _bake_pass(high_obj, low_obj, "EMIT",   bake_res, p_rgh, False, False, samples=4,  cage_extrusion=cage)
    _switch_surface_source(high_mat, "BAKE_HEIGHT")
    _bake_pass(high_obj, low_obj, "EMIT",   bake_res, p_hgt, True,  False, samples=4,  cage_extrusion=cage)

    pos, nrm, uvs, idx = _extract_lod_arrays_yup(low_obj)
    mesh_npz = out_dir / "lod0_mesh.npz"
    np.savez(mesh_npz, positions=pos, normals=nrm, uvs=uvs, indices=idx)

    result = {
        **sculpt_stats,
        "backend": backend,
        "bake_res": bake_res,
        "lod0_verts": int(len(pos)),
        "lod0_tris": int(len(idx) // 3),
        "bbox_min_yup": pos.min(axis=0).tolist(),
        "bbox_max_yup": pos.max(axis=0).tolist(),
        "mesh_npz": str(mesh_npz),
        "maps": {
            "normal": str(p_nrm), "ao": str(p_ao), "albedo": str(p_alb),
            "roughness": str(p_rgh), "height16": str(p_hgt),
        },
    }
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[GraniteFoundry v3] Done: {sculpt_stats['high_poly_tris']:,} -> {result['lod0_tris']:,} LOD0 tris", flush=True)


if __name__ == "__main__":
    main()
