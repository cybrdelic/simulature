"""Tier A Old-Growth Sierra Ponderosa Pine (Pinus ponderosa) Foundry.

Combines:
  1. Headless Blender 4.5 OPTIX seamless 3D-sculpted jigsaw-plate bark kit (BC5 normal, R16 height, ORM, albedo)
     + true 3D-modeled & OptiX-baked botanical 3-needle fascicle spray atlas (2048x2048 RGBA + 3D normals + ORM).
  2. Edge-dilated straight-alpha botanical texture post-processing (zero dark mipmap fringe haloing at distance).
  3. Biomechanical old-growth tree architecture (~18.5 m tall, 6 flared subterranean buttress roots seated to -0.45 m,
     dead lower snag stubs, irregular pseudo-whorls of drooping-then-upturned 'J-hook' Order 1-3 boughs, flat-topped
     old-growth dome crown, and ~2,100 curved 3D crossed-cup botanical needle fronds with radial crown-normal blending
     for Ada Hardware OMMs + energy-conserving backlit chlorophyll thinTranslucency).
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from simulature.foundry.blender_runner import run_blender_script
from simulature.foundry.gltf_pack import MeshAsset, PBRMaterialSpec, count_open_boundary_edges, write_glb


_BLENDER_SCRIPT = Path(__file__).with_name("_blender_pine_foundry.py")
_VDB_TREE_SCRIPT = Path(__file__).with_name("_blender_tree_sculpt.py")


@dataclass
class PineKitResult:
    wood_mesh: MeshAsset
    foliage_mesh: MeshAsset
    bark_material: PBRMaterialSpec
    foliage_material: PBRMaterialSpec
    glb_path: Path
    metrics: dict[str, Any]


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _dilate_rgba_edges(rgb: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray:
    """Bleed nearest opaque pixel color into all transparent pixels (eliminates black mip halos on OMM cards!)."""
    valid = alpha_mask > 16
    if not np.any(valid) or np.all(valid):
        return rgb
    _, (idx_y, idx_x) = distance_transform_edt(~valid, return_indices=True)
    out = rgb.copy()
    out[~valid] = rgb[idx_y[~valid], idx_x[~valid]]
    return out


def _make_bark_detail_normal_png(size: int = 512, seed: int = 77) -> bytes:
    """Synthesize a mathematically seamless vertical flaky-bark fiber RNM detail normal map."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    tau = 2.0 * math.pi
    h = np.zeros((size, size), dtype=np.float32)
    # Vertically stretched papery bark splinters & pitted fibers (periodic on [0,1)^2)
    for fx, fy, amp in [(12, 2, 0.42), (26, 5, 0.30), (54, 10, 0.18), (96, 22, 0.10)]:
        for _ in range(4):
            kx = int(rng.integers(-fx, fx + 1)) or fx
            ky = int(rng.integers(-fy, fy + 1))
            ph = float(rng.uniform(0.0, tau))
            h += np.float32(amp * 0.25) * np.cos(tau * (kx * uu + ky * vv) + ph).astype(np.float32)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 4.5
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 4.5
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([
        np.clip((nx / nl * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny / nl * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz / nl * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=2).astype(np.uint8)
    return _png_bytes(Image.fromarray(rgb, mode="RGB"))


def _pack_bark_textures(bark_info: dict[str, str]) -> tuple[bytes, bytes, bytes, bytes]:
    """Pack baked seamless bark textures into albedo PNG, normal PNG, ORM PNG, and 16-bit R16 height PNG."""
    alb_bytes = Path(bark_info["albedo"]).read_bytes()
    nrm_bytes = Path(bark_info["normal"]).read_bytes()
    h16_bytes = Path(bark_info["height16"]).read_bytes()

    ao = np.asarray(Image.open(bark_info["ao"]).convert("L"), dtype=np.float32) / 255.0
    rgh = np.asarray(Image.open(bark_info["roughness"]).convert("L"), dtype=np.float32) / 255.0
    # Slight physical crevice contrast boost on bark AO so fissures read crisp at distance
    ao_final = np.clip(np.power(ao, 1.15), 0.14, 1.0)
    orm = np.zeros((ao.shape[0], ao.shape[1], 3), dtype=np.uint8)
    orm[:, :, 0] = np.clip(ao_final * 255.0, 0, 255).astype(np.uint8)
    orm[:, :, 1] = np.clip(rgh * 255.0, 0, 255).astype(np.uint8)
    orm[:, :, 2] = 0
    return alb_bytes, nrm_bytes, _png_bytes(Image.fromarray(orm, mode="RGB")), h16_bytes


def _pack_needle_atlas(atlas_info: dict[str, str]) -> tuple[bytes, bytes, bytes]:
    """Dilate RGB/Normal/ORM into alpha=0 background & pack crisp OMM-ready RGBA albedo + normal + ORM."""
    alb_im = Image.open(atlas_info["albedo_rgba"]).convert("RGBA")
    alb_arr = np.asarray(alb_im, dtype=np.uint8)
    alpha = alb_arr[:, :, 3]
    # Crisp edge-dilated straight-alpha RGBA albedo (zero dark fringe at mip levels!)
    alb_rgb_dil = _dilate_rgba_edges(alb_arr[:, :, :3], alpha)
    alb_rgba_out = np.concatenate([alb_rgb_dil, alpha[:, :, None]], axis=2)

    # Normal: edge-dilate + blend subtle 14% dome curvature per variant half so shoots catch volumetric wrap lighting
    nrm_arr = np.asarray(Image.open(atlas_info["normal_raw"]).convert("RGB"), dtype=np.uint8)
    nrm_dil = _dilate_rgba_edges(nrm_arr, alpha).astype(np.float32) / 255.0
    nx = nrm_dil[:, :, 0] * 2.0 - 1.0
    ny = nrm_dil[:, :, 1] * 2.0 - 1.0
    nz = np.maximum(nrm_dil[:, :, 2] * 2.0 - 1.0, 0.12)
    h, w = alpha.shape
    u_g = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v_g = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]  # top=1, bottom=0
    # Center of left variant at u=0.25, right variant at u=0.75
    u_rel = np.where(u_g < 0.5, (u_g - 0.25) * 4.0, (u_g - 0.75) * 4.0)
    v_rel = (v_g - 0.52) * 2.0
    nx = nx + u_rel * 0.18
    ny = ny + v_rel * 0.14
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx, ny, nz = nx / n_len, ny / n_len, nz / n_len
    nrm_out = np.stack([
        np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=2).astype(np.uint8)

    ao_raw = np.asarray(Image.open(atlas_info["ao_raw"]).convert("RGB"), dtype=np.uint8)[:, :, 0]
    rgh_raw = np.asarray(Image.open(atlas_info["rough_raw"]).convert("RGB"), dtype=np.uint8)[:, :, 0]
    orm_raw = np.stack([ao_raw, rgh_raw, np.zeros_like(ao_raw)], axis=2)
    orm_dil = _dilate_rgba_edges(orm_raw, alpha)

    return (
        _png_bytes(Image.fromarray(alb_rgba_out, mode="RGBA")),
        _png_bytes(Image.fromarray(nrm_out, mode="RGB")),
        _png_bytes(Image.fromarray(orm_dil, mode="RGB")),
    )


# ==============================================================================
# BIOMECHANICAL OLD-GROWTH SIERRA PONDEROSA SKELETON + FOLIAGE BUILDER
# ==============================================================================

def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


class _MeshBuilder:
    def __init__(self) -> None:
        self.pos: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.v_count = 0

    def add_chunk(self, p: np.ndarray, n: np.ndarray, uv: np.ndarray, idx: np.ndarray) -> None:
        self.pos.append(p.astype(np.float32))
        self.nrm.append(n.astype(np.float32))
        self.uv.append(uv.astype(np.float32))
        self.idx.append(idx.astype(np.uint32) + np.uint32(self.v_count))
        self.v_count += len(p)

    def build(self, name: str, material_index: int) -> MeshAsset:
        return MeshAsset(
            name=name,
            positions=np.concatenate(self.pos, axis=0),
            normals=np.concatenate(self.nrm, axis=0),
            uvs=np.concatenate(self.uv, axis=0),
            indices=np.concatenate(self.idx, axis=0),
            material_index=material_index,
        )


def _add_watertight_bark_tube(
    builder: _MeshBuilder,
    pts: np.ndarray,
    radii: np.ndarray,
    sides: int,
    tile_m: float = 1.60,
    root_flutes: tuple[np.ndarray, np.ndarray] | None = None,
    furrow_amp: float = 0.0,
    twist_rad: float = 0.0,
    cap_base: bool = True,
    cap_tip: bool = True,
) -> None:
    """Append a watertight closed bark tube with physical arc-length UVs, optional root buttresses & furrows."""
    n_rings = len(pts)
    # Parallel-transport orthonormal frames (zero twist singularities!)
    tangs = np.zeros_like(pts)
    tangs[0] = _normalize(pts[1] - pts[0])
    tangs[-1] = _normalize(pts[-1] - pts[-2])
    for i in range(1, n_rings - 1):
        tangs[i] = _normalize(pts[i + 1] - pts[i - 1])

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(tangs[0], ref))) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_vec = _normalize(np.cross(tangs[0], ref))
    v_vec = _normalize(np.cross(tangs[0], u_vec))

    us = np.zeros_like(pts)
    vs = np.zeros_like(pts)
    us[0], vs[0] = u_vec, v_vec
    for i in range(1, n_rings):
        t_prev, t_cur = tangs[i - 1], tangs[i]
        axis = np.cross(t_prev, t_cur)
        sin_a = float(np.linalg.norm(axis))
        if sin_a > 1e-6:
            axis /= sin_a
            cos_a = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
            ang = math.atan2(sin_a, cos_a)
            # Rodrigues rotation of u_vec
            c, s = math.cos(ang), math.sin(ang)
            u_vec = u_vec * c + np.cross(axis, u_vec) * s + axis * (np.dot(axis, u_vec) * (1.0 - c))
        u_vec = _normalize(u_vec - t_cur * np.dot(u_vec, t_cur))
        v_vec = _normalize(np.cross(t_cur, u_vec))
        us[i], vs[i] = u_vec, v_vec

    # Arc length along spine for distortion-free bark UVs
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])

    # Duplicate seam vertex (sides + 1 columns) for clean UV wrap, keeping exact identical 3D positions -> 0 open edges!
    cols = sides + 1
    grid_p = np.zeros((n_rings, cols, 3), dtype=np.float64)
    grid_uv = np.zeros((n_rings, cols, 2), dtype=np.float64)

    for i in range(n_rings):
        r0 = float(radii[i])
        y_world = float(pts[i, 1])
        v_coord = float(arc[i]) / tile_m
        # Scale U repeat to true circumference (quantized >= 1 integer repeat so seam wraps seamlessly!)
        circ_tiles = max(1.0, round(2.0 * math.pi * max(r0, 0.08) / tile_m))
        t_frac = i / max(1, n_rings - 1)
        for j in range(cols):
            # Seam column j == sides uses EXACT angle 0.0 so position is bit-identical to j == 0!
            ang = 0.0 if j == sides else (2.0 * math.pi * j / sides)
            ang_t = ang + twist_rad * t_frac
            r = r0
            # Sculpted basal buttress root flutes (strongest near y <= 1.8 m)
            if root_flutes is not None and y_world < 2.8:
                flute_angles, flute_amps = root_flutes
                h_decay = math.exp(-max(0.0, y_world + 0.25) / 0.85)
                flute_sum = 0.0
                for fa, amp in zip(flute_angles, flute_amps):
                    d_ang = math.atan2(math.sin(ang - fa), math.cos(ang - fa))
                    flute_sum += amp * math.exp(-(d_ang / 0.36) ** 2)
                r *= (1.0 + h_decay * flute_sum)
            # Subtle physical longitudinal bark ridge swells on thick trunk (visible even in Pure Clay!)
            if furrow_amp > 0.0 and y_world < 8.5:
                f_decay = max(0.0, 1.0 - max(0.0, y_world) / 8.5)
                fur = (
                    0.55 * math.sin(11.0 * ang_t + 1.8 * y_world)
                    + 0.30 * math.sin(19.0 * ang_t - 2.6 * y_world)
                    + 0.15 * math.cos(7.0 * ang_t + 0.9 * y_world)
                )
                r += furrow_amp * f_decay * fur
            radial = us[i] * math.cos(ang) + vs[i] * math.sin(ang)
            grid_p[i, j] = pts[i] + radial * r
            grid_uv[i, j] = (circ_tiles * (j / sides), v_coord)

    verts_p = grid_p.reshape(-1, 3)
    verts_uv = grid_uv.reshape(-1, 2)
    tris: list[tuple[int, int, int]] = []
    for i in range(n_rings - 1):
        for j in range(sides):
            a = i * cols + j
            b = a + 1
            c = (i + 1) * cols + j
            d = c + 1
            # CCW outward winding: cross(u, v) = -tang? Let's verify sign:
            # u x v = tang -> wait: v = tang x u => u x v = u x (tang x u) = tang!
            # Going from ang -> ang+da moves along +v; going from i -> i+1 moves along +tang.
            # (+v) x (+tang) = +u (OUTWARD!). So (a, b, d) and (a, d, c) are strictly OUTWARD CCW!
            tris.append((a, b, d))
            tris.append((a, d, c))

    # Closed watertight base & tip center caps
    extra_p = []
    extra_uv = []
    if cap_base:
        c_idx = len(verts_p) + len(extra_p)
        extra_p.append(pts[0])
        extra_uv.append(np.array([0.5, 0.0]))
        for j in range(sides):
            tris.append((c_idx, j + 1, j))
    if cap_tip:
        c_idx = len(verts_p) + len(extra_p)
        extra_p.append(pts[-1])
        extra_uv.append(np.array([0.5, arc[-1] / tile_m]))
        base_r = (n_rings - 1) * cols
        for j in range(sides):
            tris.append((c_idx, base_r + j, base_r + j + 1))

    if extra_p:
        verts_p = np.concatenate([verts_p, np.asarray(extra_p, dtype=np.float64)], axis=0)
        verts_uv = np.concatenate([verts_uv, np.asarray(extra_uv, dtype=np.float64)], axis=0)

    idx_arr = np.asarray(tris, dtype=np.uint32).ravel()

    # Smooth area-weighted vertex normals (averaged across UV seam vertices so zero lighting seam!)
    nrm = np.zeros_like(verts_p)
    t_arr = idx_arr.reshape(-1, 3)
    p0, p1, p2 = verts_p[t_arr[:, 0]], verts_p[t_arr[:, 1]], verts_p[t_arr[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(nrm, t_arr[:, 0], fn)
    np.add.at(nrm, t_arr[:, 1], fn)
    np.add.at(nrm, t_arr[:, 2], fn)
    # Weld seam normal average between j=0 and j=sides on every ring
    for i in range(n_rings):
        s_avg = nrm[i * cols] + nrm[i * cols + sides]
        nrm[i * cols] = s_avg
        nrm[i * cols + sides] = s_avg
    n_lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(n_lens > 1e-8, nrm / np.maximum(n_lens, 1e-8), np.array([0.0, 1.0, 0.0]))

    builder.add_chunk(verts_p, nrm, verts_uv, idx_arr)


def _add_curved_foliage_frond(
    builder: _MeshBuilder,
    origin: np.ndarray,
    forward: np.ndarray,
    up_hint: np.ndarray,
    length: float,
    width: float,
    variant: int,
    crown_center: np.ndarray,
    arch_droop: float = 0.16,
    v_cup: float = 0.14,
) -> None:
    """Append a 3x2 curved, V-cupped botanical needle-spray frond (8 tris) with volumetric radial normal blending."""
    fwd = _normalize(forward)
    side = np.cross(fwd, up_hint)
    if float(np.linalg.norm(side)) < 1e-5:
        side = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
    side = _normalize(side)
    up = _normalize(np.cross(side, fwd))

    # UV sub-rect for Variant 0 (left half) or Variant 1 (right half)
    u0, u1 = (0.008, 0.492) if variant == 0 else (0.508, 0.992)
    v0, v1 = 0.992, 0.008  # glTF UV v=1 at bottom of PNG -> v=0 at top of PNG!

    # 3 columns (left, center spine, right) x 3 rows (base, mid, tip) = 9 verts, 8 tris
    us = [-1.0, 0.0, 1.0]
    ts = [0.0, 0.50, 1.0]
    verts = []
    uvs = []
    for t in ts:
        # Gentle natural arch upward slightly then drooping at tip
        arch = math.sin(math.pi * t) * 0.08 * length - (t * t) * arch_droop * length
        # Slight widening at mid-frond
        w_loc = width * 0.5
        for u in us:
            cup = abs(u) * v_cup * width * (0.45 + 0.55 * t)
            p = origin + fwd * (t * length) + side * (u * w_loc) + up * (arch + cup)
            verts.append(p)
            uu = u0 + (u1 - u0) * (0.5 * u + 0.5)
            vv = v0 + (v1 - v0) * t
            uvs.append([uu, vv])

    p_arr = np.asarray(verts, dtype=np.float64)
    uv_arr = np.asarray(uvs, dtype=np.float64)
    tris = np.array([
        0, 1, 4,  0, 4, 3,
        1, 2, 5,  1, 5, 4,
        3, 4, 7,  3, 7, 6,
        4, 5, 8,  4, 8, 7,
    ], dtype=np.uint32)

    # Geometric normals + 38% outward crown-dome normal blending (AAA SpeedTree / Horizon foliage volume shading!)
    gn = np.zeros_like(p_arr)
    t_m = tris.reshape(-1, 3)
    fn = np.cross(p_arr[t_m[:, 1]] - p_arr[t_m[:, 0]], p_arr[t_m[:, 2]] - p_arr[t_m[:, 0]])
    np.add.at(gn, t_m[:, 0], fn)
    np.add.at(gn, t_m[:, 1], fn)
    np.add.at(gn, t_m[:, 2], fn)
    gn = gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-8)

    out_dir = p_arr - crown_center[None, :]
    out_dir[:, 1] *= 0.65  # emphasize horizontal + upward sky-facing canopy dome
    out_dir[:, 1] += 1.4
    out_dir = out_dir / np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-8)

    # Keep local normal aligned with outward hemisphere before blending
    flip = np.sum(gn * out_dir, axis=1, keepdims=True) < 0.0
    gn_aligned = np.where(flip, -gn, gn)
    nrm = gn_aligned * 0.62 + out_dir * 0.38
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)

    builder.add_chunk(p_arr, nrm, uv_arr, tris)


def _build_old_growth_ponderosa_geometry(
    seed: int = 101,
    height_m: float = 18.5,
    dbh_m: float = 0.88,
    terrain_fn: Callable[[float, float], float] | None = None,
    world_origin_xz: tuple[float, float] = (0.0, 0.0),
    base_y: float = 0.0,
    yaw_rad: float = 0.0,
    base_lean_xz: tuple[float, float] = (0.0, 0.0),
    lod1: bool = False,
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Synthesize crooked, skeletal, open-crowned old-growth Sierra Ponderosa Pine wood skeleton + tiered 3D needle pads.

    When `terrain_fn` is provided, generates 7 meandering, bifurcating surface buttress roots that physically
    conform to the local terrain contour, plus subtle geotropic trunk base sweep and humic root-collar staining.
    When `lod1=True`, generates a lean ~7.5K-tri mid-distance conifer preserving full 3D crooked limbs & open bough tiers.
    """
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()
    foliage = _MeshBuilder()

    ox_w, oz_w = world_origin_xz
    cy_rot, sy_rot = math.cos(yaw_rad), math.sin(yaw_rad)

    def _local_ground_y(lx: float, lz: float) -> float:
        if terrain_fn is None:
            return 0.0
        # Map local tree (lx, lz) rotated by yaw_rad to world (wx, wz)
        wx = ox_w + lx * cy_rot + lz * sy_rot
        wz = oz_w - lx * sy_rot + lz * cy_rot
        return float(terrain_fn(wx, wz)) - base_y

    # 1. Main Trunk Spine (-0.55 m subterranean anchor -> height_m) with crooked organic Sierra sweep
    n_trunk = 18 if lod1 else 36
    y_vals = np.linspace(-0.55, height_m, n_trunk, dtype=np.float64)
    trunk_pts = np.zeros((n_trunk, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_trunk, dtype=np.float64)

    lean_x = float(rng.uniform(-0.42, 0.42)) + base_lean_xz[0]
    lean_z = float(rng.uniform(-0.42, 0.42)) + base_lean_xz[1]
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    r_dbh = dbh_m * 0.5

    for i, y in enumerate(y_vals):
        t = max(0.0, y / height_m)
        # Crooked mountain-wind sweep + organic S-curve trunk character (ZERO straight utility poles!)
        geot = 1.0 - math.exp(-max(0.0, y + 0.2) / 2.8)
        sx = (
            base_lean_xz[0] * 0.72 * geot
            + (lean_x - base_lean_xz[0]) * (t ** 1.25)
            + 0.34 * math.sin(2.4 * math.pi * t + ph1) * (t ** 0.70)
            + 0.11 * math.sin(5.4 * math.pi * t + ph2) * (t ** 0.55)
        )
        sz = (
            base_lean_xz[1] * 0.72 * geot
            + (lean_z - base_lean_xz[1]) * (t ** 1.25)
            + 0.28 * math.cos(2.0 * math.pi * t + ph2) * (t ** 0.70)
            + 0.09 * math.cos(4.9 * math.pi * t + ph1) * (t ** 0.55)
        )
        trunk_pts[i] = [sx, y, sz]
        # Pipe-model taper + bold organic root-collar buttress swell (grounds EVERY trunk!) + knot swells
        flare = 1.0 + 0.78 * math.exp(-max(0.0, y + 0.35) / 0.85)
        burl = 1.0 + 0.06 * math.sin(1.45 * y + ph1) + 0.035 * math.cos(3.10 * y + ph2)
        taper = ((1.0 - 0.88 * (t ** 1.18)) ** 0.92)
        trunk_rad[i] = max(0.055, r_dbh * taper * flare * burl)

    # 7 asymmetric sculpted buttress root flutes on lower trunk (strong even on LOD1 so zero pole-in-mud bases!)
    n_flutes = 5 if lod1 else 7
    flute_angles = np.linspace(0.0, 2.0 * math.pi, n_flutes, endpoint=False) + rng.uniform(-0.26, 0.26, n_flutes)
    flute_amps = rng.uniform(0.36, 0.58, n_flutes)

    _add_watertight_bark_tube(
        wood,
        trunk_pts,
        trunk_rad,
        sides=12 if lod1 else 28,
        tile_m=1.60,
        root_flutes=(flute_angles, flute_amps),
        furrow_amp=0.014 if lod1 else 0.028,
        twist_rad=0.52,
        cap_base=True,
        cap_tip=True,
    )

    # 2. Terrain-Conforming Surface Buttress Roots (skipped on far LOD1 where trunks seat into hillside soil)
    scale_f = dbh_m / 0.88
    if not lod1:
        for r_i, (fa, amp) in enumerate(zip(flute_angles, flute_amps)):
            r_len = float(rng.uniform(1.05, 1.55) if terrain_fn is None else rng.uniform(1.65, 2.85)) * scale_f * (0.85 + 0.45 * amp)
            r_steps = 14
            r_pts = np.zeros((r_steps, 3), dtype=np.float64)
            r_rads = np.zeros(r_steps, dtype=np.float64)
            dir_x, dir_z = math.cos(fa), math.sin(fa)
            perp_x, perp_z = -dir_z, dir_x
            meander_a = float(rng.uniform(-0.38, 0.38))
            meander_b = float(rng.uniform(-0.18, 0.18))
            r0 = (0.26 + 0.10 * amp) * scale_f
            for k in range(r_steps):
                tk = k / (r_steps - 1)
                dist = 0.04 + tk * r_len
                lat = (meander_a * math.sin(math.pi * tk) + meander_b * math.sin(2.0 * math.pi * tk)) * 0.42 * scale_f
                lx = trunk_pts[2, 0] + dir_x * dist + perp_x * lat
                lz = trunk_pts[2, 2] + dir_z * dist + perp_z * lat
                gy = _local_ground_y(lx, lz)
                rad_k = max(0.032 * scale_f, r0 * ((1.0 - 0.86 * tk) ** 0.82))
                collar_lift = 0.30 * scale_f * ((1.0 - tk) ** 2.2)
                if terrain_fn is None:
                    surf_crest = rad_k * 0.18 * math.sin(math.pi * min(1.0, tk * 1.1)) - 0.82 * scale_f * (tk ** 1.30)
                else:
                    surf_crest = rad_k * (0.28 * math.sin(math.pi * min(1.0, tk * 1.15)) - 0.95 * (tk ** 2.8))
                ry = gy + collar_lift + surf_crest
                r_pts[k] = [lx, ry, lz]
                r_rads[k] = rad_k
            _add_watertight_bark_tube(wood, r_pts, r_rads, sides=12, tile_m=1.35, furrow_amp=0.011 * scale_f)

            if terrain_fn is not None and r_i < 5:
                fk = int(r_steps * float(rng.uniform(0.32, 0.52)))
                f_sgn = 1.0 if (r_i % 2 == 0) else -1.0
                f_ang = fa + f_sgn * float(rng.uniform(0.42, 0.78))
                fx_d, fz_d = math.cos(f_ang), math.sin(f_ang)
                f_len = float(rng.uniform(0.85, 1.55)) * scale_f
                f_steps = 8
                f_pts = np.zeros((f_steps, 3), dtype=np.float64)
                f_rads = np.zeros(f_steps, dtype=np.float64)
                fr0 = r_rads[fk] * 0.72
                for j in range(f_steps):
                    tj = j / (f_steps - 1)
                    lx = r_pts[fk, 0] + fx_d * (tj * f_len)
                    lz = r_pts[fk, 2] + fz_d * (tj * f_len)
                    gy = _local_ground_y(lx, lz)
                    rad_j = max(0.020 * scale_f, fr0 * ((1.0 - 0.82 * tj) ** 0.85))
                    ry = r_pts[fk, 1] if j == 0 else (gy + rad_j * (0.42 * (1.0 - tj) - 0.95 * (tj ** 2.4)))
                    f_pts[j] = [lx, ry, lz]
                    f_rads[j] = rad_j
                _add_watertight_bark_tube(wood, f_pts, f_rads, sides=9, tile_m=1.20, furrow_amp=0.006 * scale_f)

    def _sample_trunk(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_trunk))
        i0 = min(n_trunk - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return trunk_pts[i0] * (1.0 - f) + trunk_pts[i0 + 1] * f, float(trunk_rad[i0] * (1.0 - f) + trunk_rad[i0 + 1] * f)

    # 3. Short Naturally Drooping Broken Lower Snag Stubs (ZERO long horizontal coat-rack sticks!)
    n_snags = 3 if lod1 else 7
    for s_i in range(n_snags):
        sh = (2.1 + (s_i / max(1, n_snags - 1)) * 3.8 + float(rng.uniform(-0.22, 0.22))) * (height_m / 18.5)
        origin, tr = _sample_trunk(sh)
        yaw = s_i * 2.39996 + float(rng.uniform(-0.48, 0.48))
        s_len = float(rng.uniform(0.22, 0.62)) * scale_f
        s_steps = 4 if lod1 else 6
        s_pts = np.zeros((s_steps, 3), dtype=np.float64)
        s_rad = np.zeros(s_steps, dtype=np.float64)
        d = _normalize(np.array([math.cos(yaw), float(rng.uniform(-0.74, -0.34)), math.sin(yaw)]))
        cur = origin + np.array([math.cos(yaw), 0.0, math.sin(yaw)]) * (tr * 0.55)
        r0 = float(rng.uniform(0.034, 0.060)) * scale_f
        kink_s = float(rng.uniform(-0.42, 0.42))
        for k in range(s_steps):
            tk = k / (s_steps - 1)
            s_pts[k] = cur
            collar = 1.42 if k == 0 else (1.14 if k == 1 else 1.0)
            s_rad[k] = max(0.011 * scale_f, r0 * collar * (1.0 - 0.68 * tk))
            d = _normalize(d + np.array([kink_s * math.sin(3.4 * tk), -0.22 + 0.12 * (tk ** 2), -kink_s * math.cos(2.8 * tk)]))
            cur = cur + d * (s_len / (s_steps - 1))
        _add_watertight_bark_tube(wood, s_pts, s_rad, sides=5 if lod1 else 6, tile_m=1.1)

    # 4. Fuller Lush Old-Growth Crown: gracefully drooping-then-upturned S-curve boughs + layered volumetric needle sprays!
    h_scale = height_m / 18.5
    crown_base = (3.4 if height_m < 12.0 else 4.3) * h_scale
    crown_top = height_m - 0.25 * h_scale
    crown_center = np.array([trunk_pts[n_trunk // 2, 0], 0.5 * (crown_base + height_m), trunk_pts[n_trunk // 2, 2]])
    n_whorls = (9 if height_m < 12.0 else 12) if lod1 else (12 if height_m < 12.0 else 15)
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))

    bough_count = 0
    sub_bough_count = 0
    frond_count = 0

    def _spawn_frond_pad(tip_pos: np.ndarray, b_dir: np.ndarray, scale: float, count: int) -> None:
        nonlocal frond_count
        horiz = _normalize(np.array([b_dir[0], 0.0, b_dir[2]]))
        if float(np.linalg.norm(horiz)) < 0.1:
            horiz = np.array([1.0, 0.0, 0.0])
        c_eff = max(2, int(round(count * 0.56))) if lod1 else max(3, int(round(count * 1.32)))
        s_boost = 1.62 if lod1 else 0.90
        for c_i in range(c_eff):
            yaw_off = (2.0 * math.pi * c_i / max(1, c_eff)) + float(rng.uniform(-0.52, 0.52))
            ca, sa = math.cos(yaw_off), math.sin(yaw_off)
            # Tighter 3D cupped volumetric Ponderosa shoot rosettes on LOD0 (eliminates giant flat intersecting X-cards!)
            pitch_y = float(rng.uniform(-0.42, 0.55))
            f_dir = _normalize(np.array([horiz[0] * ca - horiz[2] * sa, pitch_y, horiz[0] * sa + horiz[2] * ca]))
            for cross_k in range(2):
                roll = float(rng.uniform(0.38, 0.96)) * (1.0 if cross_k == 0 else -1.0)
                up_h = _normalize(np.array([math.sin(roll) * (-f_dir[2]), math.cos(roll), math.sin(roll) * f_dir[0]]))
                jitter = np.array([
                    float(rng.uniform(-0.20, 0.20)),
                    float(rng.uniform(-0.14, 0.16)),
                    float(rng.uniform(-0.20, 0.20)),
                ]) * scale
                f_len = float(rng.uniform(0.60, 0.94)) * scale * s_boost
                f_wid = f_len * float(rng.uniform(0.62, 0.80))
                variant = int(rng.integers(0, 2))
                _add_curved_foliage_frond(
                    foliage,
                    origin=tip_pos + jitter - f_dir * (f_len * 0.18),
                    forward=f_dir,
                    up_hint=up_h,
                    length=f_len,
                    width=f_wid,
                    variant=variant,
                    crown_center=crown_center,
                    arch_droop=float(rng.uniform(0.18, 0.30)),
                    v_cup=float(rng.uniform(0.24, 0.34)),
                )
                frond_count += 1

    # Windward asymmetric bias so old-growth Sierra trees don't look like symmetrical studio cylinders!
    wind_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    for w_i in range(n_whorls):
        wt = w_i / max(1, n_whorls - 1)
        wh = crown_base + wt * (crown_top - crown_base) + float(rng.uniform(-0.28, 0.28))

        if wt < 0.26:
            reach_env = 0.74 + 0.30 * (wt / 0.26)
        elif wt < 0.78:
            reach_env = 1.04 - 0.34 * ((wt - 0.26) / 0.52)
        else:
            reach_env = 0.70 * (1.0 - 0.48 * ((wt - 0.78) / 0.22))
        max_reach = 3.90 * h_scale * reach_env

        n_limbs = 3 if (wt < 0.10 or wt > 0.90) else int(rng.integers(4, 6))
        base_yaw = w_i * golden_ang * 1.45 + float(rng.uniform(-0.28, 0.28))

        for l_i in range(n_limbs):
            # Subtle 12% natural storm-break gaps -> sky light peeks through lush drooping-upturned bough tiers!
            if w_i > 0 and w_i < n_whorls - 2 and rng.random() < 0.12:
                continue
            yaw = base_yaw + (2.0 * math.pi * l_i / n_limbs) + float(rng.uniform(-0.36, 0.36))
            limb_h = wh + float(rng.uniform(-0.28, 0.28))
            o_limb, tr_l = _sample_trunk(limb_h)
            wind_mod = 0.84 + 0.32 * (0.5 + 0.5 * math.cos(yaw - wind_ang))
            b_len = max_reach * wind_mod * float(rng.uniform(0.76, 1.22))
            b_rad0 = min(tr_l * 0.56, max(0.044, 0.042 + 0.034 * b_len))

            steps = 6 if lod1 else 9
            b_pts = np.zeros((steps, 3), dtype=np.float64)
            b_rads = np.zeros(steps, dtype=np.float64)
            horiz = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
            perp = np.array([-horiz[2], 0.0, horiz[0]], dtype=np.float64)
            # Graceful S-curve sweeping Ponderosa boughs (deep initial droop curving upward into sunlit plumed tips!)
            droop_init = (-0.46 + float(rng.uniform(-0.18, 0.12))) * (1.0 - wt) + 0.18 * wt
            upturn_end = (0.46 + float(rng.uniform(-0.14, 0.22))) * (1.0 - 0.40 * wt) + 0.14
            lat_sway = float(rng.uniform(-0.88, 0.88))
            kink_ph = float(rng.uniform(0.0, 6.28))

            cur = o_limb + horiz * (tr_l * 0.50)
            for k in range(steps):
                tk = k / (steps - 1)
                b_pts[k] = cur
                collar = 1.38 if k == 0 else (1.12 if k == 1 else 1.0)
                b_rads[k] = max(0.015, b_rad0 * collar * ((1.0 - 0.78 * tk) ** 0.88))
                kink_lat = lat_sway * math.sin(math.pi * tk) + 0.38 * math.sin(2.8 * math.pi * tk + kink_ph)
                kink_y = 0.22 * math.cos(2.6 * math.pi * tk + kink_ph)
                slope_y = droop_init * (1.0 - tk) + upturn_end * (tk ** 1.55) + kink_y
                step_dir = _normalize(horiz + perp * kink_lat + np.array([0.0, slope_y, 0.0]))
                cur = cur + step_dir * (b_len / (steps - 1))

            _add_watertight_bark_tube(wood, b_pts, b_rads, sides=5 if lod1 else 8, tile_m=1.35)
            bough_count += 1

            # Rarely skip foliage on lowest bough (only 4% — eliminates bare mid-ground coat-rack arms!)
            if wt < 0.14 and rng.random() < 0.04:
                continue

            # Order 2 Gnarled Lateral Limbs across outer 78% -> feathery drooping foliage + crooked secondary twigs!
            n_sub = max(2, int(round(b_len * (1.10 if lod1 else 1.60))))
            for s_i in range(n_sub):
                sf = 0.22 + 0.74 * (s_i / max(1, n_sub - 1)) + float(rng.uniform(-0.04, 0.04))
                sf = float(np.clip(sf, 0.20, 0.96))
                sf_idx = sf * (steps - 1)
                si = min(steps - 2, int(sf_idx))
                sfr = sf_idx - si
                s_orig = b_pts[si] * (1.0 - sfr) + b_pts[si + 1] * sfr
                b_tang = _normalize(b_pts[si + 1] - b_pts[si])
                side_sgn = 1.0 if (s_i % 2 == 0) else -1.0
                fork_ang = side_sgn * float(rng.uniform(0.45, 1.05))
                ca, sa = math.cos(fork_ang), math.sin(fork_ang)
                s_dir = _normalize(np.array([
                    b_tang[0] * ca - b_tang[2] * sa,
                    max(-0.18, b_tang[1] + float(rng.uniform(-0.14, 0.24))),
                    b_tang[0] * sa + b_tang[2] * ca,
                ]))
                s_len = b_len * (0.30 + 0.24 * (1.0 - sf)) * float(rng.uniform(0.75, 1.28))
                s_r0 = max(0.013, b_rads[si] * 0.58)

                s_steps = 3 if lod1 else 5
                s_pts = np.zeros((s_steps, 3), dtype=np.float64)
                s_rads = np.zeros(s_steps, dtype=np.float64)
                scur = s_orig
                sd = s_dir
                s_kink = float(rng.uniform(-0.36, 0.36))
                for sk in range(s_steps):
                    stk = sk / (s_steps - 1)
                    s_pts[sk] = scur
                    s_rads[sk] = max(0.008, s_r0 * (1.0 - 0.70 * stk))
                    sd = _normalize(sd + np.array([s_kink * math.sin(2.5 * stk), -0.06 + 0.22 * stk, -s_kink * math.cos(2.2 * stk)]))
                    scur = scur + sd * (s_len / (s_steps - 1))
                _add_watertight_bark_tube(wood, s_pts, s_rads, sides=4 if lod1 else 5, tile_m=1.1)
                sub_bough_count += 1

                fr_scl = 0.72 + 0.28 * h_scale
                pad_scale = float(rng.uniform(1.06, 1.42)) * fr_scl * (0.88 + 0.24 * (1.0 - wt * 0.28))
                _spawn_frond_pad(s_pts[-1], sd, scale=pad_scale, count=3)

            tip_dir = _normalize(b_pts[-1] - b_pts[-2])
            fr_scl = 0.72 + 0.28 * h_scale
            _spawn_frond_pad(b_pts[-1], tip_dir, scale=float(rng.uniform(1.18, 1.50)) * fr_scl, count=4)
            _spawn_frond_pad(b_pts[int(steps * 0.62)], tip_dir, scale=float(rng.uniform(1.06, 1.34)) * fr_scl, count=3)
            if (not lod1) and wt > 0.35:
                _spawn_frond_pad(b_pts[int(steps * 0.34)], tip_dir, scale=float(rng.uniform(0.95, 1.20)) * fr_scl, count=2)

    # 5. Old-Growth Flattened Picturesque Crown Cap (gnarled wind-sculpted top limbs + sunlit flat top pads!)
    apex_o, apex_r = _sample_trunk(height_m - 0.45)
    for k in range(5):
        ayaw = (2.0 * math.pi * k / 5.0) + float(rng.uniform(-0.35, 0.35))
        adir = _normalize(np.array([math.cos(ayaw) * 0.85, 0.46, math.sin(ayaw) * 0.85]))
        alen = float(rng.uniform(0.95, 1.60)) * h_scale
        apts = np.array([
            apex_o,
            apex_o + adir * (alen * 0.5) + np.array([0.0, 0.14, 0.0]),
            apex_o + adir * alen + np.array([0.0, 0.18, 0.0]),
        ])
        arads = np.array([max(0.034, apex_r * 0.7), 0.024, 0.012])
        _add_watertight_bark_tube(wood, apts, arads, sides=5, tile_m=1.1)
        _spawn_frond_pad(apts[-1], adir, scale=float(rng.uniform(1.05, 1.32)) * (0.72 + 0.28 * h_scale), count=4)
    _spawn_frond_pad(trunk_pts[-1] + np.array([0.0, 0.10, 0.0]), np.array([0.0, 1.0, 0.0]), scale=1.22 * (0.72 + 0.28 * h_scale), count=4)

    wood_mesh = wood.build("PonderosaPine_Wood", material_index=0)
    foliage_mesh = foliage.build("PonderosaPine_Needles", material_index=1)
    # Apply physical humic soil-collar darkening + smooth mottled dark-olive moss weathering on low root tops (ZERO polygon stripes!)
    wp = wood_mesh.positions
    gy_arr = np.array([_local_ground_y(float(p[0]), float(p[2])) for p in wp], dtype=np.float32) if terrain_fn is not None else np.zeros(len(wp), dtype=np.float32)
    h_above = wp[:, 1] - gy_arr
    collar_t = np.clip((h_above + 0.04) / 0.55, 0.0, 1.0)
    stain = 0.42 + 0.58 * (collar_t ** 0.72)
    under_shade = 0.86 + 0.14 * np.clip(wood_mesh.normals[:, 1] * 0.5 + 0.5, 0.0, 1.0)
    v_shade = np.clip(stain * under_shade, 0.34, 1.0)
    # Soft natural olive-moss tint on low upward-facing root tops (modulated by organic 3D noise)
    moss_n = 0.5 + 0.5 * np.sin(3.4 * wp[:, 0] + 2.7 * wp[:, 2]) * np.cos(2.9 * wp[:, 2] - 3.1 * wp[:, 0])
    low_up = np.clip((0.55 - h_above) / 0.45, 0.0, 1.0) * np.clip((wood_mesh.normals[:, 1] - 0.45) / 0.45, 0.0, 1.0) * moss_n
    r_c = v_shade * (0.96 - 0.30 * low_up)
    g_c = v_shade * (0.99 + 0.04 * low_up)
    b_c = v_shade * (0.91 - 0.36 * low_up)
    wood_mesh.colors = np.stack([r_c, g_c, b_c, np.ones_like(v_shade)], axis=1).astype(np.float32)

    wood_open = count_open_boundary_edges(wood_mesh.positions, wood_mesh.indices)

    metrics = {
        "height_m": round(float(foliage_mesh.positions[:, 1].max()), 2),
        "crown_width_m": round(float(max(
            foliage_mesh.positions[:, 0].max() - foliage_mesh.positions[:, 0].min(),
            foliage_mesh.positions[:, 2].max() - foliage_mesh.positions[:, 2].min(),
        )), 2),
        "wood_tris": int(len(wood_mesh.indices) // 3),
        "foliage_tris": int(len(foliage_mesh.indices) // 3),
        "total_tris": int((len(wood_mesh.indices) + len(foliage_mesh.indices)) // 3),
        "wood_open_edges": wood_open,
        "primary_boughs": bough_count,
        "secondary_boughs": sub_bough_count,
        "foliage_fronds": frond_count,
    }
    return wood_mesh, foliage_mesh, metrics


def synthesize_hero_ponderosa_pine(
    out_dir: Path,
    seed: int = 101,
    bark_res: int = 2048,
    atlas_res: int = 2048,
    height_m: float = 18.5,
    dbh_m: float = 0.88,
    reuse_bake: bool = False,
) -> PineKitResult:
    """Synthesize a complete Hero Old-Growth Sierra Ponderosa Pine kit (.glb + 4K/2K OPTIX PBR maps)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bake_dir = out_dir / "blender_bake"
    cached_res_p = bake_dir / f"{_BLENDER_SCRIPT.stem}_result.json"

    if reuse_bake and cached_res_p.exists():
        blender_res = json.loads(cached_res_p.read_text(encoding="utf-8"))
        blender_res.setdefault("wall_s", 0.0)
    else:
        blender_res = run_blender_script(
            _BLENDER_SCRIPT,
            {
                "out_dir": str(bake_dir),
                "bark_res": bark_res,
                "atlas_res": atlas_res,
                "seed": seed,
            },
            work_dir=bake_dir,
            timeout_s=900,
        )

    bark_alb, bark_nrm, bark_orm, bark_h16 = _pack_bark_textures(blender_res["bark"])
    ndl_alb, ndl_nrm, ndl_orm = _pack_needle_atlas(blender_res["atlas"])

    # Save dilated final needle atlas for visual QA inspection
    (out_dir / "needle_atlas_final_rgba.png").write_bytes(ndl_alb)
    (out_dir / "needle_atlas_final_normal.png").write_bytes(ndl_nrm)
    (out_dir / "needle_atlas_final_orm.png").write_bytes(ndl_orm)
    (out_dir / "bark_final_orm.png").write_bytes(bark_orm)

    bark_mat = PBRMaterialSpec(
        name="SierraPonderosaBark",
        base_color_png=bark_alb,
        normal_png=bark_nrm,
        orm_png=bark_orm,
        height16_png=bark_h16,
        detail_normal_png=_make_bark_detail_normal_png(512, seed=seed + 31),
        roughness_factor=1.0,
        metallic_factor=0.0,
        normal_scale=1.35,
        ao_strength=0.95,
        cybr_surface={
            "pomDepth": 0.030,
            "pomMidlevel": 0.52,
            "pomShadow": True,
            "detailScale": 5.5,
            "detailNormalStrength": 0.52,
            "stochasticTile": True,
            "macroBreakup": True,
            "macroBreakupStrength": 0.26,
            "layerMacroScale": 0.24,
        },
    )

    foliage_mat = PBRMaterialSpec(
        name="SierraPonderosaNeedles",
        base_color_png=ndl_alb,
        normal_png=ndl_nrm,
        orm_png=ndl_orm,
        roughness_factor=1.0,
        metallic_factor=0.0,
        normal_scale=1.10,
        ao_strength=0.82,
        alpha_mode="MASK",
        alpha_cutoff=0.40,
        double_sided=True,
        cybr_surface={
            # cybrvybe-engine bsdf.glsl thinBacklitLeaf (>= 0.18): energy-conserving chlorophyll backlit glow
            # active in BOTH 64-spp Reference PT AND 1-SPP ReSTIR DI/GI!
            "thinTranslucency": 0.26,
        },
    )

    wood_mesh, foliage_mesh, geom_metrics = _build_old_growth_ponderosa_geometry(
        seed=seed, height_m=height_m, dbh_m=dbh_m
    )

    glb_path = out_dir / f"ponderosa_pine_s{seed}.glb"
    pack_stats = write_glb(glb_path, [wood_mesh, foliage_mesh], [bark_mat, foliage_mat])

    metrics = {
        **geom_metrics,
        "seed": seed,
        "bark_res": bark_res,
        "atlas_res": atlas_res,
        "blender_wall_s": blender_res["wall_s"],
        "bark_s": blender_res["bark_s"],
        "atlas_s": blender_res["atlas_s"],
        "bark_hp_tris": blender_res["bark"]["hp_tris"],
        "atlas_3d_tris": blender_res["atlas"]["atlas_tris"],
        "glb_mb": pack_stats["glb_mb"],
    }
    (out_dir / "pine_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return PineKitResult(
        wood_mesh=wood_mesh,
        foliage_mesh=foliage_mesh,
        bark_material=bark_mat,
        foliage_material=foliage_mat,
        glb_path=glb_path,
        metrics=metrics,
    )


def _pack_vdb_bark_material(maps: dict[str, str], name: str, pom_depth: float, detail_scale: float, detail_seed: int, stochastic: bool = False) -> PBRMaterialSpec:
    alb = Path(maps["albedo"]).read_bytes()
    nrm = Path(maps["normal"]).read_bytes()
    h16 = Path(maps["height16"]).read_bytes()
    ao = np.asarray(Image.open(maps["ao"]).convert("L"), dtype=np.float32) / 255.0
    rgh = np.asarray(Image.open(maps["roughness"]).convert("L"), dtype=np.float32) / 255.0
    orm = np.zeros((ao.shape[0], ao.shape[1], 3), dtype=np.uint8)
    orm[:, :, 0] = np.clip(np.power(ao, 1.12) * 255.0, 22, 255).astype(np.uint8)
    orm[:, :, 1] = np.clip(rgh * 255.0, 0, 255).astype(np.uint8)
    orm[:, :, 2] = 0
    surf: dict[str, Any] = {
        "pomDepth": pom_depth,
        "pomMidlevel": 0.50,
        "pomShadow": True,
        "detailScale": detail_scale,
        "detailNormalStrength": 0.70,
    }
    if stochastic:
        surf["stochasticTile"] = True
    return PBRMaterialSpec(
        name=name,
        base_color_png=alb,
        normal_png=nrm,
        orm_png=_png_bytes(Image.fromarray(orm, mode="RGB")),
        height16_png=h16,
        detail_normal_png=_make_bark_detail_normal_png(512, seed=detail_seed),
        normal_scale=1.38,
        ao_strength=0.95,
        cybr_surface=surf,
    )


def _compute_flow_aligned_tree_uvs(
    positions: np.ndarray,
    normals: np.ndarray,
    indices: np.ndarray,
    *,
    dbh_m: float = 0.86,
    base_lean_xz: tuple[float, float] = (0.36, 0.16),
    wrap_tiles: float = 4.0,
    tile_h_m: float = 1.24,
    root_splines_yup: list[list[list[float]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 100% C1-continuous, ZERO-SEAM flow-aligned bark UVs on a 1-piece OpenVDB trunk+roots mesh.

    Eliminates the jagged trunk-to-root herringbone seam completely by keeping the entire trunk + buttress
    flare + roots on ONE continuous azimuthal-radial flow coordinate chart (branch cut strictly on back of
    trunk opposite hero camera!), with smooth continuous s_flow down the trunk and out along every root!
    """
    pos = positions.astype(np.float32)
    nrm = normals.astype(np.float32)
    tris = indices.reshape(-1, 3).astype(np.uint32)

    y = pos[:, 1]
    geot = 1.0 - np.exp(-np.clip(y + 0.25, 0.0, 20.0) / 3.0)
    cx = np.float32(base_lean_xz[0] * 0.65) * geot
    cz = np.float32(base_lean_xz[1] * 0.65) * geot
    dx = pos[:, 0] - cx
    dz = pos[:, 2] - cz
    r_h = np.hypot(dx, dz)
    # Place the single azimuthal UV wrap seam strictly on the rear (-X, -Z) trunk flank away from foreground cameras!
    theta = np.arctan2(-dz, -dx)

    u_base = (theta / (2.0 * math.pi) + 0.5) * float(wrap_tiles)
    r_trunk = (dbh_m * 0.5) * (1.0 + 0.35 * np.exp(-np.clip(y, 0.0, 20.0) / 1.2))
    d_out = np.maximum(0.0, r_h - r_trunk)
    y_root_gate = np.clip((2.2 - y) / 0.90, 0.0, 1.0)
    root_ext = np.sqrt(d_out * d_out + 0.05 * 0.05) - 0.05
    s_flow = y - 1.18 * root_ext * y_root_gate
    u_raw = u_base.copy()
    v_raw = (-s_flow / float(tile_h_m)).astype(np.float32)
    uvs = np.stack([u_raw, v_raw], axis=1).astype(np.float32)

    # Smooth continuous metric outer-root UV mapping (ONLY on separated horizontal outer roots r > 1.08*dbh, y < 0.70m):
    # Uses ONE continuous parallel-transported frame per root spline (ZERO trunk chevron seam, ZERO per-segment jumps!)
    if root_splines_yup:
        spline_data = []
        for sp in root_splines_yup:
            if len(sp) < 2:
                continue
            pts_s = np.array([[p[0], p[1], p[2]] for p in sp], dtype=np.float32)
            rads_s = np.array([p[3] for p in sp], dtype=np.float32)
            # Arc length & continuous vertex tangents along spline
            diffs = pts_s[1:] - pts_s[:-1]
            lens = np.linalg.norm(diffs, axis=1)
            valid_seg = lens > 1e-4
            if not np.any(valid_seg):
                continue
            arcs = np.concatenate([[0.0], np.cumsum(lens)]).astype(np.float32)
            tangs = np.zeros_like(pts_s)
            for k in range(len(pts_s)):
                k0, k1 = max(0, k - 1), min(len(pts_s) - 1, k + 1)
                d = pts_s[k1] - pts_s[k0]
                tangs[k] = d / max(float(np.linalg.norm(d)), 1e-6)
            # Smooth parallel-transported (side, up) frames along the entire root spline -> ZERO per-segment jumps!
            up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            sides = np.zeros_like(pts_s)
            ups = np.zeros_like(pts_s)
            for k in range(len(pts_s)):
                sd = np.cross(tangs[k], up_w)
                sl = float(np.linalg.norm(sd))
                sd = sd / sl if sl > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                if k > 0 and float(np.dot(sd, sides[k - 1])) < 0.0:
                    sd = -sd
                sides[k] = sd
                ul = np.cross(sd, tangs[k])
                ups[k] = ul / max(float(np.linalg.norm(ul)), 1e-6)
            spline_data.append((pts_s, rads_s, arcs, tangs, sides, ups))

        if spline_data:
            tri_c = pos[tris].mean(axis=1)
            tri_r = np.hypot(tri_c[:, 0] - np.interp(tri_c[:, 1], [-1, 10], [0, base_lean_xz[0] * 0.5]), tri_c[:, 2])
            # Smooth longitudinal metric outer-root UVs covering the full flared root knees -> ZERO transverse zebra stretch in B2!
            root_tri_mask = (tri_r > (dbh_m * 0.78)) & (tri_c[:, 1] < 0.85)
            if np.any(root_tri_mask):
                r_tidx = np.nonzero(root_tri_mask)[0]
                tc = tri_c[r_tidx]  # (M, 3)
                # Assign each outer-root triangle to its nearest ROOT SPLINE (not discontinuous discrete segments!)
                best_sp = np.zeros(len(r_tidx), dtype=np.int32)
                best_d2 = np.full(len(r_tidx), 1e12, dtype=np.float32)
                for sp_i, (pts_s, _, _, _, _, _) in enumerate(spline_data):
                    p0 = pts_s[:-1]; p1 = pts_s[1:]
                    ds = p1 - p0
                    l2 = np.sum(ds * ds, axis=1).clip(1e-6)
                    # (M, K-1)
                    rel = tc[:, None, :] - p0[None, :, :]
                    proj = np.clip(np.sum(rel * ds[None, :, :], axis=2) / l2[None, :], 0.0, 1.0)
                    cl = p0[None, :, :] + proj[:, :, None] * ds[None, :, :]
                    d2 = np.min(np.sum((tc[:, None, :] - cl) ** 2, axis=2), axis=1)
                    better = d2 < best_d2
                    best_d2 = np.where(better, d2, best_d2)
                    best_sp = np.where(better, sp_i, best_sp)

                pos_list = pos.tolist()
                nrm_list = nrm.tolist()
                uv_list = uvs.tolist()
                new_tris = tris.copy()

                def _eval_spline_uv(vp: np.ndarray, sp_tuple) -> tuple[float, float, float]:
                    pts_s, rads_s, arcs, tangs, sides, ups = sp_tuple
                    p0 = pts_s[:-1]; p1 = pts_s[1:]
                    ds = p1 - p0
                    l2 = np.sum(ds * ds, axis=1).clip(1e-6)
                    t_seg = np.clip(np.sum((vp[None, :] - p0) * ds, axis=1) / l2, 0.0, 1.0)
                    cl = p0 + t_seg[:, None] * ds
                    k_best = int(np.argmin(np.sum((vp[None, :] - cl) ** 2, axis=1)))
                    tk = float(t_seg[k_best])
                    c_pt = cl[k_best]
                    sd = sides[k_best] * (1.0 - tk) + sides[k_best + 1] * tk
                    sd /= max(float(np.linalg.norm(sd)), 1e-6)
                    ul = ups[k_best] * (1.0 - tk) + ups[k_best + 1] * tk
                    ul /= max(float(np.linalg.norm(ul)), 1e-6)
                    r_loc = max(0.14, float(rads_s[k_best] * (1.0 - tk) + rads_s[k_best + 1] * tk))
                    arc_loc = float(arcs[k_best] * (1.0 - tk) + arcs[k_best + 1] * tk)
                    dv = vp - c_pt
                    lat_x = float(np.dot(dv, sd))
                    lat_y = float(np.dot(dv, ul))
                    phi = math.atan2(lat_x, lat_y)
                    r_eff = max(r_loc * 1.15, float(math.hypot(lat_x, lat_y)))
                    return (phi * r_eff) / 0.86, arc_loc / float(tile_h_m), (2.0 * math.pi * r_eff) / 0.86

                # Smooth vertex-shared cache per (orig_vi, sp_i) so adjacent triangles on the same root share exact UVs!
                vert_cache: dict[tuple[int, int], int] = {}
                for mi, ti in enumerate(r_tidx):
                    sp_i = int(best_sp[mi])
                    sp_t = spline_data[sp_i]
                    u_tri, v_tri, circs = [], [], []
                    for k in range(3):
                        uk, vk, ck = _eval_spline_uv(pos[int(tris[ti, k])], sp_t)
                        u_tri.append(uk); v_tri.append(vk); circs.append(ck)
                    circ_u = float(np.mean(circs))
                    wraps = (max(u_tri) - min(u_tri)) > (0.5 * circ_u)
                    if wraps:
                        u_tri = [uk + circ_u if uk < 0.0 else uk for uk in u_tri]
                    for k in range(3):
                        vi = int(tris[ti, k])
                        if not wraps and (vi, sp_i) in vert_cache:
                            new_tris[ti, k] = np.uint32(vert_cache[(vi, sp_i)])
                        else:
                            nvi = len(pos_list)
                            pos_list.append(pos_list[vi])
                            nrm_list.append(nrm_list[vi])
                            uv_list.append([float(u_tri[k]), float(v_tri[k])])
                            new_tris[ti, k] = np.uint32(nvi)
                            if not wraps:
                                vert_cache[(vi, sp_i)] = nvi

                pos = np.asarray(pos_list, dtype=np.float32)
                nrm = np.asarray(nrm_list, dtype=np.float32)
                uvs = np.asarray(uv_list, dtype=np.float32)
                tris = new_tris
                u_base_ext = np.zeros(len(pos), dtype=np.float32)
                u_base_ext[: len(u_base)] = u_base
                u_base = u_base_ext

    # Split ONLY triangles straddling the single rear azimuthal wrap seam (u_base=0 / u_base=wrap_tiles)
    tri_ub = u_base[tris]
    seam_mask = (tri_ub.max(axis=1) - tri_ub.min(axis=1)) > (0.5 * float(wrap_tiles))
    if np.any(seam_mask):
        pos_list = pos.tolist()
        nrm_list = nrm.tolist()
        uv_list = uvs.tolist()
        new_tris = tris.copy()
        dup_map: dict[int, int] = {}
        half_w = 0.5 * float(wrap_tiles)
        for ti in np.nonzero(seam_mask)[0]:
            for k in range(3):
                vi = int(new_tris[ti, k])
                if u_base[vi] < half_w:
                    nvi = dup_map.get(vi)
                    if nvi is None:
                        nvi = len(pos_list)
                        dup_map[vi] = nvi
                        pos_list.append(pos_list[vi])
                        nrm_list.append(nrm_list[vi])
                        uv_list.append([uv_list[vi][0] + float(wrap_tiles), uv_list[vi][1]])
                    new_tris[ti, k] = np.uint32(nvi)
        pos = np.asarray(pos_list, dtype=np.float32)
        nrm = np.asarray(nrm_list, dtype=np.float32)
        uvs = np.asarray(uv_list, dtype=np.float32)
        tris = new_tris

    return pos, nrm, uvs, tris.ravel().astype(np.uint32)


def _displace_vdb_bark_relief(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    height16_png: bytes,
    *,
    amp_m: float = 0.038,
    trunk_vdb_h: float = 6.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Physically displace real 3D chunky Ponderosa bark plates & deep V-furrows onto the 56K OpenVDB trunk+roots!
       Replaces smooth clay-tube outlines with jagged 3D geometric bark silhouettes at zero extra tri/VRAM cost."""
    h_img = np.asarray(Image.open(io.BytesIO(height16_png)), dtype=np.float32)
    if h_img.ndim == 3:
        h_img = h_img[:, :, 0]
    h_norm = h_img / (65535.0 if h_img.max() > 256.0 else 255.0)
    H, W = h_norm.shape

    u_f = np.mod(uvs[:, 0], 1.0) * (W - 1)
    v_f = np.mod(uvs[:, 1], 1.0) * (H - 1)
    u0 = np.floor(u_f).astype(np.int32)
    v0 = np.floor(v_f).astype(np.int32)
    u1 = (u0 + 1) % W
    v1 = (v0 + 1) % H
    fu = (u_f - u0).astype(np.float32)
    fv = (v_f - v0).astype(np.float32)
    h_val = (
        h_norm[v0, u0] * (1.0 - fu) * (1.0 - fv)
        + h_norm[v0, u1] * fu * (1.0 - fv)
        + h_norm[v1, u0] * (1.0 - fu) * fv
        + h_norm[v1, u1] * fu * fv
    )

    # Smooth taper to 0 at subterranean skirt (y < -0.15) & at top junction (y > trunk_vdb_h - 0.55) so mesh stays watertight!
    y = positions[:, 1]
    bot_t = np.clip((y + 0.15) / 0.25, 0.0, 1.0)
    top_t = np.clip((trunk_vdb_h - 0.15 - y) / 0.60, 0.0, 1.0)
    env = (bot_t * top_t).astype(np.float32)
    disp = ((h_val - 0.50) * float(amp_m) * env).astype(np.float32)
    # Weld displacement vector identically across coincident UV-seam vertices -> mathematically 0 open edges!
    q_key_pre = np.round(positions * 5000.0).astype(np.int64)
    _, inv_pre = np.unique(q_key_pre, axis=0, return_inverse=True)
    n_uniq = int(inv_pre.max()) + 1
    dvec = (normals * disp[:, None]).astype(np.float64)
    d_sum = np.zeros((n_uniq, 3), dtype=np.float64)
    d_cnt = np.zeros((n_uniq, 1), dtype=np.float64)
    np.add.at(d_sum, inv_pre, dvec)
    np.add.at(d_cnt, inv_pre, 1.0)
    new_pos = (positions + (d_sum / np.maximum(d_cnt, 1.0))[inv_pre]).astype(np.float32)

    # Recompute welded smooth area-weighted normals (handling seam-duplicated vertices cleanly by quantizing 0.2mm!)
    tm = indices.reshape(-1, 3)
    fn = np.cross(new_pos[tm[:, 1]] - new_pos[tm[:, 0]], new_pos[tm[:, 2]] - new_pos[tm[:, 0]]).astype(np.float64)
    n_acc = np.zeros_like(new_pos, dtype=np.float64)
    np.add.at(n_acc, tm[:, 0], fn)
    np.add.at(n_acc, tm[:, 1], fn)
    np.add.at(n_acc, tm[:, 2], fn)
    # Weld normal sum across coincident seam vertices so there is ZERO normal seam!
    q_key = np.round(new_pos * 5000.0).astype(np.int64)
    _, inv_idx = np.unique(q_key, axis=0, return_inverse=True)
    w_sum = np.zeros((int(inv_idx.max()) + 1, 3), dtype=np.float64)
    np.add.at(w_sum, inv_idx, n_acc)
    n_welded = w_sum[inv_idx]
    nl = np.linalg.norm(n_welded, axis=1, keepdims=True)
    new_nrm = np.where(nl > 1e-8, n_welded / np.maximum(nl, 1e-8), normals).astype(np.float32)
    return new_pos, new_nrm


def _build_tree_ground_fusion_vcol(
    positions: np.ndarray,
    normals: np.ndarray,
    *,
    terrain_fn: Callable[[float, float], float] | None = None,
    terrain_vec_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    world_origin_xz: tuple[float, float],
    base_y: float,
    yaw_rad: float,
) -> np.ndarray:
    """Compute per-vertex RGBA vcolMasks fusing tree trunk & roots organically into forest duff, humus & bryophyte moss.

      R (layerCavityMaterial) -> Damp humic root-collar staining & crevice peat
      G (layerTopMaterial)    -> Tufted bryophyte moss on damp upward-facing root saddles
      B (layerMacroMaterial)  -> Exact forest-floor pine duff creeping up into bark crevices at the soil skirt!
    """
    ox_w, oz_w = world_origin_xz
    cy_r, sy_r = math.cos(yaw_rad), math.sin(yaw_rad)
    n_v = len(positions)
    if terrain_vec_fn is not None:
        lx, lz = positions[:, 0], positions[:, 2]
        wx = (ox_w + lx * cy_r + lz * sy_r).astype(np.float32)
        wz = (oz_w - lx * sy_r + lz * cy_r).astype(np.float32)
        gy = terrain_vec_fn(wx, wz).astype(np.float32) - np.float32(base_y)
    elif terrain_fn is not None:
        lx, lz = positions[:, 0], positions[:, 2]
        wx = ox_w + lx * cy_r + lz * sy_r
        wz = oz_w - lx * sy_r + lz * cy_r
        gy = np.array([float(terrain_fn(float(x), float(z))) - base_y for x, z in zip(wx, wz)], dtype=np.float32)
    else:
        gy = np.zeros(n_v, dtype=np.float32)

    h_above = positions[:, 1] - gy
    n3 = 0.5 + 0.5 * np.sin(2.9 * positions[:, 0] + 2.3 * positions[:, 2] + 1.1 * positions[:, 1]) * np.cos(2.6 * positions[:, 2] - 2.4 * positions[:, 0])

    # Rich shaded Sierra creek-ravine lower-trunk weathering (kept cleanly low so upper cinnamon Ponderosa plates shine!)
    humus_r = np.clip((0.76 - h_above) / 0.72, 0.0, 1.0) ** 1.35 * (0.50 + 0.40 * n3)
    creek_side = np.clip(0.50 + 0.50 * normals[:, 0], 0.20, 1.0)
    root_top_moss = (
        np.clip((0.68 - h_above) / 0.62, 0.0, 1.0)
        * np.clip((normals[:, 1] - 0.30) / 0.50, 0.0, 1.0)
        * np.clip((n3 - 0.30) * 1.55, 0.0, 1.0)
        * 0.68
    )
    bole_moss = (
        np.clip((1.35 - h_above) / 1.15, 0.0, 1.0) ** 1.6
        * creek_side
        * np.clip((n3 - 0.46) * 1.95, 0.0, 1.0)
        * 0.45
    )
    moss_g = np.clip(np.maximum(root_top_moss, bole_moss), 0.0, 0.76)
    duff_b = np.clip((0.26 - h_above) / 0.24, 0.0, 1.0) ** 1.10 * (0.72 + 0.28 * n3)
    return np.stack([humus_r, moss_g, duff_b, np.ones(n_v, dtype=np.float32)], axis=1).astype(np.float32)


def build_sierra_fir_geometry(
    seed: int = 301,
    height_m: float = 22.0,
    dbh_m: float = 0.62,
    lod1: bool = False,
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Tall, narrow, ragged spire-crowned Sierra White/Red Fir (*Abies concolor/magnifica*) with drooping whorls
    and storm-broken sky gaps — eliminates 'round green broccoli ball' monotony across Sierra hillsides!"""
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()
    foliage = _MeshBuilder()

    n_trunk = 16 if lod1 else 26
    y_vals = np.linspace(-0.55, height_m, n_trunk, dtype=np.float64)
    trunk_pts = np.zeros((n_trunk, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_trunk, dtype=np.float64)
    lean_x, lean_z = float(rng.uniform(-0.28, 0.28)), float(rng.uniform(-0.28, 0.28))
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    r_dbh = dbh_m * 0.5
    for i, y in enumerate(y_vals):
        t = max(0.0, y / height_m)
        trunk_pts[i] = [
            lean_x * (t ** 1.3) + 0.16 * math.sin(2.4 * math.pi * t + ph1) * t,
            y,
            lean_z * (t ** 1.3) + 0.14 * math.cos(2.1 * math.pi * t + ph2) * t,
        ]
        flare = 1.0 + 0.68 * math.exp(-max(0.0, y + 0.35) / 0.85)
        trunk_rad[i] = max(0.030, r_dbh * ((1.0 - 0.93 * (t ** 1.12)) ** 0.90) * flare)

    fl_a = np.linspace(0.0, 2.0 * math.pi, 5, endpoint=False) + rng.uniform(-0.28, 0.28, 5)
    fl_m = rng.uniform(0.32, 0.52, 5)
    _add_watertight_bark_tube(wood, trunk_pts, trunk_rad, sides=10 if lod1 else 16, tile_m=1.55, root_flutes=(fl_a, fl_m), furrow_amp=0.015)

    # Flared sloping buttress root toes anchoring every LOD0 Sierra Fir organically into the hillside!
    if not lod1:
        for fa, fm in zip(fl_a, fl_m):
            r_len = float(rng.uniform(0.68, 1.15)) * (dbh_m / 0.62)
            dx_r, dz_r = math.cos(fa), math.sin(fa)
            r_pts = np.array([
                [trunk_pts[1, 0] + dx_r * 0.08, 0.36, trunk_pts[1, 2] + dz_r * 0.08],
                [trunk_pts[1, 0] + dx_r * (r_len * 0.45), 0.12, trunk_pts[1, 2] + dz_r * (r_len * 0.45)],
                [trunk_pts[1, 0] + dx_r * (r_len * 0.82), -0.14, trunk_pts[1, 2] + dz_r * (r_len * 0.82)],
                [trunk_pts[1, 0] + dx_r * r_len, -0.44, trunk_pts[1, 2] + dz_r * r_len],
            ], dtype=np.float64)
            r_rad = np.array([r_dbh * (0.48 + 0.16 * fm), r_dbh * 0.36, r_dbh * 0.22, 0.032], dtype=np.float64)
            _add_watertight_bark_tube(wood, r_pts, r_rad, sides=8, tile_m=1.2)

    def _sample_t(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_trunk))
        i0 = min(n_trunk - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return trunk_pts[i0] * (1.0 - f) + trunk_pts[i0 + 1] * f, float(trunk_rad[i0] * (1.0 - f) + trunk_rad[i0 + 1] * f)

    h_scale = height_m / 22.0
    crown_base = 2.6 * h_scale
    crown_top = height_m - 0.15
    crown_center = np.array([trunk_pts[n_trunk // 2, 0], 0.52 * height_m, trunk_pts[n_trunk // 2, 2]])
    n_whorls = 21 if lod1 else 25
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))

    # Short naturally drooping lower dead stubs (zero horizontal coat-rack bars!)
    for si in range(4):
        sh = (1.3 + si * 0.35) * h_scale
        o, tr = _sample_t(sh)
        yaw = si * 2.399 + float(rng.uniform(-0.4, 0.4))
        sl = float(rng.uniform(0.26, 0.60)) * h_scale
        d = _normalize(np.array([math.cos(yaw), float(rng.uniform(-0.72, -0.36)), math.sin(yaw)]))
        spts = np.array([o, o + d * (sl * 0.5) + np.array([0, -0.09, 0]), o + d * sl])
        _add_watertight_bark_tube(wood, spts, np.array([tr * 0.28, tr * 0.16, 0.009]), sides=5, tile_m=1.0)

    for w_i in range(n_whorls):
        wt = w_i / max(1, n_whorls - 1)
        wh = crown_base + wt * (crown_top - crown_base) + float(rng.uniform(-0.18, 0.18))
        # Iconic lush ragged narrow Sierra Fir spire silhouette (dense drooping layered tiers, jagged tapering crown!)
        reach_env = (0.86 + 0.16 * math.sin(math.pi * wt)) * ((1.0 - 0.84 * (wt ** 1.12)) ** 0.85)
        max_reach = 2.95 * h_scale * reach_env
        n_limbs = 4 if (wt < 0.76) else 3
        base_yaw = w_i * golden_ang * 1.6 + float(rng.uniform(-0.28, 0.28))

        for l_i in range(n_limbs):
            if 0 < w_i < n_whorls - 3 and rng.random() < 0.20:
                continue
            yaw = base_yaw + (2.0 * math.pi * l_i / n_limbs) + float(rng.uniform(-0.38, 0.38))
            o, tr = _sample_t(wh + float(rng.uniform(-0.20, 0.20)))
            b_len = max(0.42, max_reach * float(rng.uniform(0.72, 1.26)))
            is_dead_bough = (wt < 0.48 and rng.random() < 0.14)
            horiz = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
            droop = (-0.52 if is_dead_bough else -0.40 * (1.0 - 0.72 * wt)) + float(rng.uniform(-0.10, 0.10))
            p0 = o + horiz * (tr * 0.45)
            p1 = p0 + horiz * (b_len * 0.55) + np.array([0.0, droop * b_len * 0.55, 0.0])
            p2 = p0 + horiz * b_len + np.array([0.0, (droop * 0.42 + (0.04 if is_dead_bough else 0.16)) * b_len, 0.0])
            _add_watertight_bark_tube(wood, np.array([p0, p1, p2]), np.array([max(0.026, tr * 0.44), max(0.017, tr * 0.28), 0.010]), sides=5 if lod1 else 6, tile_m=1.1)
            if is_dead_bough:
                continue

            # Compact, deeply-cupped 3D crossed-rosette fir tufts exposing dark inner boughs & sky voids (ZERO flat green paper fans!)
            if lod1:
                stations = [(p2, 3, 0.96), (p1, 2, 0.90), (0.38 * p2 + 0.62 * p0, 1, 0.80)]
            else:
                stations = [(p2, 4, 0.98), (p1, 3, 0.92), (0.38 * p2 + 0.62 * p0, 2, 0.82)]
            for pos_f, f_cnt, f_scl in stations:
                for ci in range(f_cnt):
                    ya = (2.0 * math.pi * ci / max(1, f_cnt)) + float(rng.uniform(-0.58, 0.58))
                    ca, sa = math.cos(ya), math.sin(ya)
                    fd = _normalize(np.array([horiz[0] * ca - horiz[2] * sa, float(rng.uniform(-0.44, 0.38)), horiz[0] * sa + horiz[2] * ca]))
                    for ck in range(2):
                        roll = float(rng.uniform(0.42, 0.96)) * (1.0 if ck == 0 else -1.0)
                        up_h = _normalize(np.array([math.sin(roll) * (-fd[2]), math.cos(roll), math.sin(roll) * fd[0]]))
                        fl = float(rng.uniform(0.66, 0.98)) * f_scl * (1.08 if lod1 else 0.96) * (0.74 + 0.30 * (1.0 - wt * 0.42))
                        _add_curved_foliage_frond(
                            foliage, pos_f - fd * (fl * 0.20), fd, up_h, fl, fl * 0.72,
                            int(rng.integers(0, 2)), crown_center, arch_droop=0.32, v_cup=0.30,
                        )

    # Pointed ragged alpine fir spire apex (tapers cleanly to a narrow natural leader — ZERO flat mushroom cap!)
    for k in range(7):
        ay = 2.0 * math.pi * k / 7.0 + float(rng.uniform(-0.25, 0.25))
        dy_off = 0.08 + 0.42 * (k / 6.0)
        rad_t = 0.24 + 0.48 * (k / 6.0)
        fd = _normalize(np.array([math.cos(ay) * rad_t, 0.88 - 0.18 * (k / 6.0), math.sin(ay) * rad_t]))
        fl_a = (0.58 + 0.52 * (k / 6.0)) * h_scale
        _add_curved_foliage_frond(foliage, trunk_pts[-1] - np.array([0, dy_off, 0]), fd, np.array([0, 1, 0]), fl_a, fl_a * 0.52, k % 2, crown_center, 0.12, 0.16)

    wm = wood.build("SierraWhiteFir_Wood", 0)
    fm = foliage.build("SierraWhiteFir_Needles", 1)
    return wm, fm, {
        "wood_tris": int(len(wm.indices) // 3),
        "foliage_tris": int(len(fm.indices) // 3),
        "wood_open_edges": count_open_boundary_edges(wm.positions, wm.indices),
    }


def build_gnarled_alpine_pine_geometry(
    seed: int = 401,
    height_m: float = 13.0,
    dbh_m: float = 0.54,
    lod1: bool = False,
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Wind-twisted, crooked, sparse Sierra granitic-slope pine (*Pinus contorta / jeffreyi*) exposing 55% dark wood."""
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()
    foliage = _MeshBuilder()

    n_t = 16 if lod1 else 22
    y_vals = np.linspace(-0.55, height_m, n_t, dtype=np.float64)
    trunk_pts = np.zeros((n_t, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_t, dtype=np.float64)
    wind_dir = float(rng.uniform(0.0, 2.0 * math.pi))
    wx, wz = math.cos(wind_dir), math.sin(wind_dir)
    lean = float(rng.uniform(0.85, 1.45))
    ph = float(rng.uniform(0, 6.28))
    r0 = dbh_m * 0.5
    for i, y in enumerate(y_vals):
        t = max(0.0, y / height_m)
        # Dramatic wind-bent crooked trunk sweeping asymmetrically across rocky Sierra slopes!
        s_kink = 0.42 * math.sin(2.8 * math.pi * t + ph) * (t ** 0.75)
        trunk_pts[i] = [
            wx * lean * (t ** 1.2) - wz * s_kink,
            y,
            wz * lean * (t ** 1.2) + wx * s_kink,
        ]
        flare = 1.0 + 0.72 * math.exp(-max(0.0, y + 0.35) / 0.75)
        trunk_rad[i] = max(0.035, r0 * ((1.0 - 0.85 * (t ** 1.1)) ** 0.90) * flare)

    fl_a = np.linspace(0.0, 2.0 * math.pi, 5, endpoint=False) + rng.uniform(-0.30, 0.30, 5)
    fl_m = rng.uniform(0.32, 0.54, 5)
    _add_watertight_bark_tube(wood, trunk_pts, trunk_rad, sides=10 if lod1 else 16, tile_m=1.45, root_flutes=(fl_a, fl_m), furrow_amp=0.018, twist_rad=0.85)

    # Flared sloping buttress root toes gripping granite ledges organically on LOD0!
    if not lod1:
        for fa, fm in zip(fl_a, fl_m):
            r_len = float(rng.uniform(0.65, 1.15)) * (dbh_m / 0.54)
            dx_r, dz_r = math.cos(fa), math.sin(fa)
            r_pts = np.array([
                [trunk_pts[1, 0] + dx_r * 0.08, 0.32, trunk_pts[1, 2] + dz_r * 0.08],
                [trunk_pts[1, 0] + dx_r * (r_len * 0.48), 0.10, trunk_pts[1, 2] + dz_r * (r_len * 0.48)],
                [trunk_pts[1, 0] + dx_r * (r_len * 0.85), -0.16, trunk_pts[1, 2] + dz_r * (r_len * 0.85)],
                [trunk_pts[1, 0] + dx_r * r_len, -0.45, trunk_pts[1, 2] + dz_r * r_len],
            ], dtype=np.float64)
            r_rad = np.array([r0 * (0.50 + 0.16 * fm), r0 * 0.36, r0 * 0.22, 0.028], dtype=np.float64)
            _add_watertight_bark_tube(wood, r_pts, r_rad, sides=8, tile_m=1.2)

    def _sample_t(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_t))
        i0 = min(n_t - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return trunk_pts[i0] * (1.0 - f) + trunk_pts[i0 + 1] * f, float(trunk_rad[i0] * (1.0 - f) + trunk_rad[i0 + 1] * f)

    crown_center = trunk_pts[int(n_t * 0.65)]
    n_limbs = 14 if lod1 else 20
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))
    for li in range(n_limbs):
        lt = li / max(1, n_limbs - 1)
        lh = height_m * (0.24 + 0.72 * lt)
        o, tr = _sample_t(lh)
        # Wind-swept asymmetric spiral whorls with graceful drooping-then-upturned J-hook curves (ZERO straight stick arms!)
        yaw = wind_dir + li * golden_ang * 0.85 + float(rng.uniform(-0.55, 0.55))
        b_len = float(rng.uniform(1.5, 3.3)) * (0.55 + 0.60 * math.sin(math.pi * (0.14 + 0.82 * lt)))
        is_dead_limb = (lt < 0.16 and rng.random() < 0.22)
        if is_dead_limb:
            b_len = float(rng.uniform(0.32, 0.68))
        steps = 5 if lod1 else 8
        b_pts = np.zeros((steps, 3), dtype=np.float64)
        b_rads = np.zeros(steps, dtype=np.float64)
        horiz = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
        perp = np.array([-horiz[2], 0.0, horiz[0]], dtype=np.float64)
        droop_i = (-0.65 if is_dead_limb else (-0.42 * (1.0 - lt) + 0.16 * lt))
        upturn_e = (-0.25 if is_dead_limb else (0.44 * (1.0 - 0.35 * lt) + 0.14))
        sway = float(rng.uniform(-0.58, 0.58))
        kph = float(rng.uniform(0.0, 6.28))
        cur = o + horiz * (tr * 0.42)
        br0 = max(0.024, tr * (0.34 if is_dead_limb else 0.54))
        for k in range(steps):
            tk = k / (steps - 1)
            b_pts[k] = cur
            b_rads[k] = max(0.011, br0 * (1.28 if k == 0 else 1.0) * (1.0 - 0.76 * tk))
            klat = sway * math.sin(math.pi * tk) + 0.24 * math.sin(2.5 * math.pi * tk + kph)
            sy_loc = droop_i * (1.0 - tk) + upturn_e * (tk ** 1.55)
            d = _normalize(horiz + perp * klat + np.array([0.0, sy_loc, 0.0]))
            cur = cur + d * (b_len / (steps - 1))
        _add_watertight_bark_tube(wood, b_pts, b_rads, sides=5 if lod1 else 7, tile_m=1.2)
        if is_dead_limb:
            continue
        # Curved lateral sub-branches on LOD0 so silhouettes read like true branching Sierra pines!
        pad_pts = [(b_pts[-1], 4 if lod1 else 5, 1.18), (b_pts[int(steps * 0.55)], 3 if lod1 else 3, 1.04)]
        if not lod1 and b_len > 1.4:
            for s_k, s_sgn in [(int(steps * 0.45), -1.0), (int(steps * 0.68), 1.0)]:
                btg = _normalize(b_pts[min(steps - 1, s_k + 1)] - b_pts[max(0, s_k - 1)])
                fa = s_sgn * float(rng.uniform(0.50, 0.92))
                ca, sa = math.cos(fa), math.sin(fa)
                sd = _normalize(np.array([btg[0] * ca - btg[2] * sa, max(-0.08, btg[1] + 0.14), btg[0] * sa + btg[2] * ca]))
                slen = b_len * float(rng.uniform(0.32, 0.48))
                spts = np.array([b_pts[s_k], b_pts[s_k] + sd * (slen * 0.5) + np.array([0.0, 0.06, 0.0]), b_pts[s_k] + sd * slen + np.array([0.0, 0.14, 0.0])])
                _add_watertight_bark_tube(wood, spts, np.array([b_rads[s_k] * 0.65, b_rads[s_k] * 0.42, 0.009]), sides=4, tile_m=1.0)
                pad_pts.append((spts[-1], 3, 0.96))
        # Compact deeply-cupped 3D crossed pine needle rosettes exposing gnarled alpine branches!
        for pad_pt, n_f, sc_f in pad_pts:
            for ci in range(n_f):
                ya = (2.0 * math.pi * ci / max(1, n_f)) + float(rng.uniform(-0.55, 0.55))
                fd = _normalize(np.array([math.cos(ya), float(rng.uniform(-0.26, 0.42)), math.sin(ya)]))
                for ck in range(2):
                    roll = float(rng.uniform(0.38, 0.90)) * (1.0 if ck == 0 else -1.0)
                    up_h = _normalize(np.array([math.sin(roll) * (-fd[2]), math.cos(roll), math.sin(roll) * fd[0]]))
                    fl = float(rng.uniform(0.64, 0.96)) * sc_f * (1.02 if lod1 else 0.94)
                    _add_curved_foliage_frond(foliage, pad_pt - fd * 0.16, fd, up_h, fl, fl * 0.70, ci % 2, crown_center, 0.28, 0.30)

    wm = wood.build("GnarledAlpinePine_Wood", 0)
    fm = foliage.build("GnarledAlpinePine_Needles", 1)
    return wm, fm, {
        "wood_tris": int(len(wm.indices) // 3),
        "foliage_tris": int(len(fm.indices) // 3),
        "wood_open_edges": count_open_boundary_edges(wm.positions, wm.indices),
    }


def build_dead_conifer_snag_geometry(
    seed: int = 501,
    height_m: float = 16.5,
    dbh_m: float = 0.68,
) -> tuple[MeshAsset, dict[str, Any]]:
    """Weathered silver-grey lightning-struck standing dead conifer snag (0 foliage — pure sculptural crooked dead wood!)."""
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()

    n_t = 24
    y_vals = np.linspace(-0.65, height_m, n_t, dtype=np.float64)
    trunk_pts = np.zeros((n_t, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_t, dtype=np.float64)
    lx, lz = float(rng.uniform(-0.65, 0.65)), float(rng.uniform(-0.65, 0.65))
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    r0 = dbh_m * 0.5
    for i, y in enumerate(y_vals):
        t = max(0.0, y / height_m)
        trunk_pts[i] = [
            lx * (t ** 1.25) + 0.32 * math.sin(2.6 * math.pi * t + ph1) * (t ** 0.7),
            y,
            lz * (t ** 1.25) + 0.28 * math.cos(2.3 * math.pi * t + ph2) * (t ** 0.7),
        ]
        flare = 1.0 + 0.62 * math.exp(-max(0.0, y + 0.35) / 0.85)
        # Sharp splintered lightning-snapped top taper!
        snap = 1.0 - 0.55 * (max(0.0, (t - 0.84) / 0.16) ** 1.4)
        trunk_rad[i] = max(0.018, r0 * ((1.0 - 0.74 * (t ** 1.05)) ** 0.90) * flare * snap)

    fl_a = np.linspace(0.0, 2.0 * math.pi, 5, endpoint=False) + rng.uniform(-0.3, 0.3, 5)
    fl_m = rng.uniform(0.32, 0.52, 5)
    _add_watertight_bark_tube(wood, trunk_pts, trunk_rad, sides=12, tile_m=1.55, root_flutes=(fl_a, fl_m), furrow_amp=0.022, twist_rad=0.95)
    for fa, fm in zip(fl_a, fl_m):
        r_len = float(rng.uniform(0.70, 1.20)) * (dbh_m / 0.68)
        dx_r, dz_r = math.cos(fa), math.sin(fa)
        r_pts = np.array([
            [trunk_pts[1, 0] + dx_r * 0.08, 0.34, trunk_pts[1, 2] + dz_r * 0.08],
            [trunk_pts[1, 0] + dx_r * (r_len * 0.50), 0.10, trunk_pts[1, 2] + dz_r * (r_len * 0.50)],
            [trunk_pts[1, 0] + dx_r * r_len, -0.45, trunk_pts[1, 2] + dz_r * r_len],
        ], dtype=np.float64)
        _add_watertight_bark_tube(wood, r_pts, np.array([r0 * (0.48 + 0.14 * fm), r0 * 0.32, 0.032]), sides=7, tile_m=1.2)

    def _sample_t(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_t))
        i0 = min(n_t - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return trunk_pts[i0] * (1.0 - f) + trunk_pts[i0 + 1] * f, float(trunk_rad[i0] * (1.0 - f) + trunk_rad[i0 + 1] * f)

    # 16 jagged crooked broken dead limbs & forked antlers radiating up the dead bole!
    for bi in range(16):
        bt = bi / 15.0
        bh = height_m * (0.20 + 0.74 * bt) + float(rng.uniform(-0.3, 0.3))
        o, tr = _sample_t(bh)
        yaw = bi * 2.39996 + float(rng.uniform(-0.45, 0.45))
        b_len = float(rng.uniform(0.75, 2.45)) * (1.0 - 0.42 * bt)
        steps = 6
        b_pts = np.zeros((steps, 3), dtype=np.float64)
        b_rads = np.zeros(steps, dtype=np.float64)
        cur = o
        d = _normalize(np.array([math.cos(yaw), float(rng.uniform(-0.35, 0.45)), math.sin(yaw)]))
        br0 = max(0.025, tr * float(rng.uniform(0.42, 0.65)))
        for k in range(steps):
            tk = k / (steps - 1)
            b_pts[k] = cur
            b_rads[k] = max(0.010, br0 * (1.0 - 0.74 * tk))
            d = _normalize(d + np.array([float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.22, 0.28)), float(rng.uniform(-0.35, 0.35))]))
            cur = cur + d * (b_len / (steps - 1))
        _add_watertight_bark_tube(wood, b_pts, b_rads, sides=6, tile_m=1.1)
        if b_len > 1.15:
            fk = 2
            fd = _normalize(d + np.array([float(rng.uniform(-0.65, 0.65)), float(rng.uniform(0.10, 0.55)), float(rng.uniform(-0.65, 0.65))]))
            flen = b_len * float(rng.uniform(0.35, 0.55))
            fpts = np.array([b_pts[fk], b_pts[fk] + fd * (flen * 0.5), b_pts[fk] + fd * flen])
            _add_watertight_bark_tube(wood, fpts, np.array([b_rads[fk] * 0.72, b_rads[fk] * 0.44, 0.008]), sides=5, tile_m=1.0)

    wm = wood.build("SierraDeadConiferSnag", 0)
    return wm, {
        "wood_tris": int(len(wm.indices) // 3),
        "wood_open_edges": count_open_boundary_edges(wm.positions, wm.indices),
    }


def build_vdb_trunk_and_crown_pine(
    out_dir: Path,
    needle_material: PBRMaterialSpec,
    seed: int = 101,
    height_m: float = 18.2,
    dbh_m: float = 0.86,
    trunk_vdb_h: float = 6.6,
    bake_res: int = 2048,
    tile_res: int = 1024,
    terrain_fn: Callable[[float, float], float] | None = None,
    world_origin_xz: tuple[float, float] = (0.0, 0.0),
    base_y: float = 0.0,
    yaw_rad: float = 0.0,
    base_lean_xz: tuple[float, float] = (0.36, 0.16),
    reuse_bake: bool = False,
    coherent_bark_mat: PBRMaterialSpec | None = None,
) -> tuple[MeshAsset, MeshAsset, MeshAsset, PBRMaterialSpec, PBRMaterialSpec, dict[str, Any]]:
    """Build ONE-PIECE OpenVDB-sculpted trunk+webbed roots (ZERO tube seams!) + seamlessly matched upper crown.

    When `coherent_bark_mat` is supplied (MatSynth / GPU toroidal rhytidome bark), replaces Blender's
    stretched unique-atlas UV unwrap with distortion-free flow-aligned metric cylindrical+root UVs and
    4-layer GPU Height-Lerp ground-contact fusion masks (`COLOR_0`)!
    """
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_p = out_dir / f"{_VDB_TREE_SCRIPT.stem}_result.json"

    # Sample exact 65x65 local terrain heightfield around tree base for OpenVDB root conformity!
    ext_m = 4.5
    grid_npy = out_dir / "local_terrain_grid.npy"
    if terrain_fn is not None:
        ox_w, oz_w = world_origin_xz
        cy_r, sy_r = math.cos(yaw_rad), math.sin(yaw_rad)
        lin = np.linspace(-ext_m, ext_m, 65, dtype=np.float32)
        lx, lz = np.meshgrid(lin, lin, indexing="xy")
        wx = ox_w + lx * cy_r + lz * sy_r
        wz = oz_w - lx * sy_r + lz * cy_r
        t_grid = np.empty_like(lx)
        for iz in range(65):
            for ix in range(65):
                t_grid[iz, ix] = float(terrain_fn(float(wx[iz, ix]), float(wz[iz, ix]))) - base_y
        np.save(grid_npy, t_grid)

    if reuse_bake and cached_p.exists():
        vdb_res = json.loads(cached_p.read_text(encoding="utf-8"))
    else:
        vdb_res = run_blender_script(
            _VDB_TREE_SCRIPT,
            {
                "out_dir": str(out_dir),
                "seed": seed,
                "bake_res": bake_res,
                "tile_res": tile_res,
                "target_lod_tris": 56000 if coherent_bark_mat is not None else 28000,
                "trunk_height_m": trunk_vdb_h,
                "dbh_m": dbh_m,
                "base_lean_xz": list(base_lean_xz),
                "terrain_grid_npy": str(grid_npy) if grid_npy.exists() else "",
                "terrain_extent_m": ext_m,
                "skip_bake": bool(coherent_bark_mat is not None),
            },
            work_dir=out_dir,
            timeout_s=900,
        )

    mdata = np.load(vdb_res["mesh_npz"])
    vdb_pos = mdata["positions"].astype(np.float32)
    vdb_nrm = mdata["normals"].astype(np.float32)
    vdb_uv  = mdata["uvs"].astype(np.float32)
    vdb_idx = mdata["indices"].astype(np.uint32)

    if coherent_bark_mat is not None:
        vdb_pos, vdb_nrm, vdb_uv, vdb_idx = _compute_flow_aligned_tree_uvs(
            vdb_pos, vdb_nrm, vdb_idx, dbh_m=dbh_m, base_lean_xz=base_lean_xz, wrap_tiles=4.0, tile_h_m=1.24,
            root_splines_yup=vdb_res.get("root_splines_yup"),
        )
        # Subtle crisp 1.4cm geometric bark-plate relief on 56K OpenVDB trunk+roots (ZERO bloated clay-sausage ripples!)
        if coherent_bark_mat.height16_png is not None:
            vdb_pos, vdb_nrm = _displace_vdb_bark_relief(
                vdb_pos, vdb_nrm, vdb_uv, vdb_idx, coherent_bark_mat.height16_png,
                amp_m=0.014, trunk_vdb_h=trunk_vdb_h,
            )
        vdb_cols = _build_tree_ground_fusion_vcol(
            vdb_pos, vdb_nrm, terrain_fn=terrain_fn, world_origin_xz=world_origin_xz, base_y=base_y, yaw_rad=yaw_rad,
        )
        vdb_trunk_mat = coherent_bark_mat
        crown_bark_mat = PBRMaterialSpec(
            name="SierraConifer_CrownRhytidome",
            base_color_png=coherent_bark_mat.base_color_png,
            normal_png=coherent_bark_mat.normal_png,
            orm_png=coherent_bark_mat.orm_png,
            height16_png=coherent_bark_mat.height16_png,
            detail_normal_png=coherent_bark_mat.detail_normal_png,
            normal_scale=1.28,
            ao_strength=0.92,
            cybr_surface={
                "pomDepth": 0.024,
                "pomMidlevel": 0.50,
                "pomShadow": True,
                "stochasticTile": False,
                "thinTranslucency": 0.0,
            },
        )
    else:
        vdb_cols = None
        vdb_trunk_mat = _pack_vdb_bark_material(vdb_res["maps"], "SierraConifer_VDBRhytidome", pom_depth=0.022, detail_scale=18.0, detail_seed=seed + 19, stochastic=False)
        crown_bark_mat = _pack_vdb_bark_material(vdb_res["crown_bark_tile"], "SierraConifer_CrownRhytidome", pom_depth=0.020, detail_scale=5.5, detail_seed=seed + 29, stochastic=True)

    vdb_open = count_open_boundary_edges(vdb_pos, vdb_idx, weld_mm=0.25)
    vdb_trunk_mesh = MeshAsset("VDB_OldGrowthTrunkRoots", vdb_pos, vdb_nrm, vdb_uv, vdb_idx, material_index=0, colors=vdb_cols)

    # Build upper crown (y = trunk_vdb_h - 0.55m -> height_m) cleanly nested inside VDB trunk apex!
    rng = np.random.default_rng(seed + 17)
    upper_wood = _MeshBuilder()
    foliage = _MeshBuilder()

    top_c = np.asarray(vdb_res["top_center_yup"], dtype=np.float64)
    top_r = float(vdb_res["top_radius_m"])
    y_start = trunk_vdb_h - 0.55
    n_up = 24
    y_vals = np.linspace(y_start, height_m, n_up, dtype=np.float64)
    t_pts = np.zeros((n_up, 3), dtype=np.float64)
    t_rad = np.zeros(n_up, dtype=np.float64)
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    for i, y in enumerate(y_vals):
        tu = (y - y_start) / max(height_m - y_start, 1e-4)
        t_pts[i] = [
            top_c[0] + 0.16 * math.sin(2.0 * math.pi * tu + ph1) * tu,
            y,
            top_c[2] + 0.14 * math.cos(1.8 * math.pi * tu + ph2) * tu,
        ]
        # Slightly tucked inside VDB top at i==0 so seam is 100% hidden inside VDB trunk + live crown!
        t_rad[i] = max(0.048, top_r * 0.96 * ((1.0 - 0.84 * (tu ** 1.15)) ** 0.92))
    _add_watertight_bark_tube(upper_wood, t_pts, t_rad, sides=18, tile_m=1.60, furrow_amp=0.010, twist_rad=0.25)

    def _sample_up(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_up))
        i0 = min(n_up - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return t_pts[i0] * (1 - f) + t_pts[i0 + 1] * f, float(t_rad[i0] * (1 - f) + t_rad[i0 + 1] * f)

    crown_base = trunk_vdb_h - 0.10
    crown_top = height_m - 0.30
    crown_center = np.array([top_c[0], 0.5 * (crown_base + height_m), top_c[2]])
    h_scale = height_m / 18.5
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))
    n_whorls = 14

    def _spawn_feathered_pad(tip_pos: np.ndarray, b_dir: np.ndarray, scale: float, count: int) -> None:
        horiz = _normalize(np.array([b_dir[0], 0.0, b_dir[2]]))
        if float(np.linalg.norm(horiz)) < 0.1:
            horiz = np.array([1.0, 0.0, 0.0])
        c_n = max(3, int(round(count * 1.25)))
        for c_i in range(c_n):
            yaw_off = (2.0 * math.pi * c_i / c_n) + float(rng.uniform(-0.50, 0.50))
            ca, sa = math.cos(yaw_off), math.sin(yaw_off)
            pitch_y = float(rng.uniform(-0.38, 0.52))
            f_dir = _normalize(np.array([horiz[0] * ca - horiz[2] * sa, pitch_y, horiz[0] * sa + horiz[2] * ca]))
            for cross_k in range(2):
                roll = float(rng.uniform(0.38, 0.94)) * (1.0 if cross_k == 0 else -1.0)
                up_h = _normalize(np.array([math.sin(roll) * (-f_dir[2]), math.cos(roll), math.sin(roll) * f_dir[0]]))
                jitter = rng.uniform(-0.18, 0.18, size=3) * scale
                f_len = float(rng.uniform(0.54, 0.84)) * scale
                _add_curved_foliage_frond(
                    foliage,
                    origin=tip_pos + jitter - f_dir * (f_len * 0.18),
                    forward=f_dir,
                    up_hint=up_h,
                    length=f_len,
                    width=f_len * float(rng.uniform(0.62, 0.80)),
                    variant=int(rng.integers(0, 2)),
                    crown_center=crown_center,
                    arch_droop=float(rng.uniform(0.18, 0.30)),
                    v_cup=float(rng.uniform(0.24, 0.34)),
                )

    for w_i in range(n_whorls):
        wt = w_i / max(1, n_whorls - 1)
        wh = crown_base + wt * (crown_top - crown_base) + float(rng.uniform(-0.22, 0.22))
        reach_env = (0.76 + 0.28 * (wt / 0.24)) if wt < 0.24 else ((1.04 - 0.34 * ((wt - 0.24) / 0.54)) if wt < 0.78 else 0.70 * (1.0 - 0.48 * ((wt - 0.78) / 0.22)))
        max_reach = 4.00 * h_scale * reach_env
        n_limbs = 3 if (wt < 0.15 or wt > 0.88) else int(rng.integers(3, 6))
        base_yaw = w_i * golden_ang * 1.45 + float(rng.uniform(-0.28, 0.28))
        for l_i in range(n_limbs):
            if 0 < w_i < n_whorls - 2 and rng.random() < 0.15:
                continue
            yaw = base_yaw + (2.0 * math.pi * l_i / n_limbs) + float(rng.uniform(-0.36, 0.36))
            o_limb, tr_l = _sample_up(wh + float(rng.uniform(-0.24, 0.24)))
            b_len = max_reach * float(rng.uniform(0.74, 1.20))
            b_rad0 = min(tr_l * 0.58, max(0.048, 0.045 + 0.036 * b_len))
            steps = 9
            b_pts = np.zeros((steps, 3), dtype=np.float64)
            b_rads = np.zeros(steps, dtype=np.float64)
            horiz = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
            perp = np.array([-horiz[2], 0.0, horiz[0]])
            droop_init = (-0.30 + float(rng.uniform(-0.18, 0.18))) * (1 - wt) + 0.22 * wt
            upturn_end = (0.36 + float(rng.uniform(-0.14, 0.20))) * (1 - 0.45 * wt) + 0.12
            lat_sway = float(rng.uniform(-0.62, 0.62))
            kink_ph = float(rng.uniform(0, 6.28))
            cur = o_limb + horiz * (tr_l * 0.48)
            for k in range(steps):
                tk = k / (steps - 1)
                b_pts[k] = cur
                b_rads[k] = max(0.018, b_rad0 * (1.28 if k == 0 else 1.0) * ((1 - 0.76 * tk) ** 0.85))
                kink_lat = lat_sway * math.sin(math.pi * tk) + 0.26 * math.sin(2.5 * math.pi * tk + kink_ph)
                slope_y = droop_init * (1 - tk) + upturn_end * (tk ** 1.55) + 0.14 * math.cos(2.2 * math.pi * tk + kink_ph)
                cur = cur + _normalize(horiz + perp * kink_lat + np.array([0.0, slope_y, 0.0])) * (b_len / (steps - 1))
            _add_watertight_bark_tube(upper_wood, b_pts, b_rads, sides=8, tile_m=1.35)

            n_sub = max(3, int(round(b_len * 1.50)))
            for s_i in range(n_sub):
                sf = float(np.clip(0.26 + 0.70 * (s_i / max(1, n_sub - 1)) + rng.uniform(-0.04, 0.04), 0.24, 0.96))
                si = min(steps - 2, int(sf * (steps - 1)))
                b_tang = _normalize(b_pts[si + 1] - b_pts[si])
                fa = (1.0 if s_i % 2 == 0 else -1.0) * float(rng.uniform(0.48, 0.96))
                ca, sa = math.cos(fa), math.sin(fa)
                sd = _normalize(np.array([b_tang[0] * ca - b_tang[2] * sa, max(0.0, b_tang[1] + float(rng.uniform(-0.04, 0.24))), b_tang[0] * sa + b_tang[2] * ca]))
                s_len = b_len * (0.30 + 0.22 * (1 - sf)) * float(rng.uniform(0.76, 1.24))
                s_pts = np.array([b_pts[si] + sd * (s_len * k / 3.0) + np.array([0.0, 0.06 * (k / 3.0) ** 2, 0.0]) for k in range(4)])
                s_rads = np.linspace(max(0.015, b_rads[si] * 0.62), 0.009, 4)
                _add_watertight_bark_tube(upper_wood, s_pts, s_rads, sides=5, tile_m=1.1)
                _spawn_feathered_pad(s_pts[-1], sd, scale=float(rng.uniform(1.06, 1.40)), count=3)
            tip_d = _normalize(b_pts[-1] - b_pts[-2])
            _spawn_feathered_pad(b_pts[-1], tip_d, scale=float(rng.uniform(1.16, 1.46)), count=4)
            _spawn_feathered_pad(b_pts[int(steps * 0.62)], tip_d, scale=float(rng.uniform(1.02, 1.28)), count=3)

    # Flattened dome crown top
    apex_o, apex_r = _sample_up(height_m - 0.45)
    for k in range(5):
        ayaw = 2.0 * math.pi * k / 5.0 + float(rng.uniform(-0.3, 0.3))
        adir = _normalize(np.array([math.cos(ayaw) * 0.82, 0.52, math.sin(ayaw) * 0.82]))
        apts = np.array([apex_o, apex_o + adir * 0.65 + np.array([0, 0.16, 0]), apex_o + adir * 1.25 + np.array([0, 0.22, 0])])
        _add_watertight_bark_tube(upper_wood, apts, np.array([max(0.032, apex_r * 0.7), 0.022, 0.011]), sides=6, tile_m=1.1)
        _spawn_feathered_pad(apts[-1], adir, scale=1.22, count=4)
    _spawn_feathered_pad(t_pts[-1] + np.array([0, 0.12, 0]), np.array([0, 1.0, 0]), scale=1.25, count=4)

    upper_wood_mesh = upper_wood.build("VDB_UpperCrownWood", material_index=1)
    foliage_mesh = foliage.build("VDB_UpperCrownNeedles", material_index=2)
    upper_open = count_open_boundary_edges(upper_wood_mesh.positions, upper_wood_mesh.indices)

    metrics = {
        "vdb_trunk_hp_tris": vdb_res["high_poly_tris"],
        "vdb_trunk_lod0_tris": int(len(vdb_idx) // 3),
        "vdb_trunk_open_edges": vdb_open,
        "upper_wood_tris": int(len(upper_wood_mesh.indices) // 3),
        "upper_wood_open_edges": upper_open,
        "foliage_tris": int(len(foliage_mesh.indices) // 3),
        "vdb_bake_s": vdb_res["wall_s"],
        "root_splines_yup": vdb_res.get("root_splines_yup", []),
    }
    return vdb_trunk_mesh, upper_wood_mesh, foliage_mesh, vdb_trunk_mat, crown_bark_mat, metrics


# ==============================================================================
# PHOTOGRAPHIC CROOKED SKELETAL SIERRA CONIFERS, RED FIRS, DEAD SNAGS & LOD1
# ==============================================================================

def build_gnarled_sierra_conifer_geometry(
    *,
    species: str = "ponderosa",
    lod: int = 0,
    seed: int = 201,
    height_m: float = 19.2,
    dbh_m: float = 0.72,
    base_lean_xz: tuple[float, float] = (0.35, 0.18),
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Build ragged, crooked, skeletal Sierra Nevada conifers with open storm-gapped asymmetric bough tiers!

    Eliminates symmetric 'broccoli-bush / Christmas-tree' clones:
      - `species == "ponderosa"`: Wind-bent old-growth Ponderosa/Jeffrey pine with high exposed dark lower trunk
        (studded with jagged dead lower branches!), 32% storm-break limb skips, irregular sweeping asymmetric bough
        clusters showing visible dark crooked branches & open blue sky through the crown!
      - `species == "red_fir"`: Tall, narrow, columnar Sierra Red Fir (*Abies magnifica*) with ragged spire-like
        horizontal tiers, crooked windswept leader, and crisp dark blue-spruce silhouette contrast!
      - `species == "creek_pine"`: Twisted leaning riparian young pine reaching gracefully out over the creek!
      - `lod == 1`: Lean ~6-8K-tri mid/far-distance skeletal conifer keeping identical ragged crooked silhouettes
        while cutting instanced BVH/GI triangle budget ~4x for 60+ FPS real-time path tracing!
    """
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()
    foliage = _MeshBuilder()

    is_fir = (species == "red_fir")
    is_creek = (species == "creek_pine")
    is_lod1 = (lod >= 1)

    n_trunk = 16 if is_lod1 else 30
    y_vals = np.linspace(-0.60, height_m, n_trunk, dtype=np.float64)
    trunk_pts = np.zeros((n_trunk, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_trunk, dtype=np.float64)

    r_dbh = dbh_m * 0.5
    h_scale = height_m / 18.5
    scale_f = dbh_m / 0.80
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    # Stronger organic crooked wind-sweep & phototropic S-bend (ZERO vertical telephone poles!)
    crook_amp = 0.52 if is_creek else (0.34 if not is_fir else 0.22)
    lean_x = base_lean_xz[0] + float(rng.uniform(-0.45, 0.45)) * (1.35 if is_creek else 1.0)
    lean_z = base_lean_xz[1] + float(rng.uniform(-0.45, 0.45)) * (1.35 if is_creek else 1.0)

    for i, y in enumerate(y_vals):
        t = max(0.0, y / height_m)
        geot = 1.0 - math.exp(-max(0.0, y + 0.2) / 3.4)
        sx = (
            base_lean_xz[0] * 0.72 * geot
            + (lean_x - base_lean_xz[0]) * (t ** 1.20)
            + crook_amp * math.sin(2.4 * math.pi * t + ph1) * (t ** 0.65)
            + 0.14 * math.sin(5.1 * math.pi * t + ph2) * (t ** 0.80)
        )
        sz = (
            base_lean_xz[1] * 0.72 * geot
            + (lean_z - base_lean_xz[1]) * (t ** 1.20)
            + crook_amp * math.cos(2.0 * math.pi * t + ph2) * (t ** 0.65)
            + 0.12 * math.cos(4.7 * math.pi * t + ph1) * (t ** 0.80)
        )
        trunk_pts[i] = [sx, y, sz]
        flare = 1.0 + 0.58 * math.exp(-max(0.0, y + 0.35) / 0.95)
        taper = ((1.0 - (0.94 if is_fir else 0.88) * (t ** 1.12)) ** 0.90)
        trunk_rad[i] = max(0.032 if is_fir else 0.052, r_dbh * taper * flare)

    n_flutes = 5
    flute_angles = np.linspace(0.0, 2.0 * math.pi, n_flutes, endpoint=False) + rng.uniform(-0.28, 0.28, n_flutes)
    flute_amps = rng.uniform(0.24, 0.42, n_flutes)
    _add_watertight_bark_tube(
        wood, trunk_pts, trunk_rad,
        sides=10 if is_lod1 else 18,
        tile_m=1.60,
        root_flutes=None if is_lod1 else (flute_angles, flute_amps),
        furrow_amp=0.0 if is_lod1 else 0.020,
        twist_rad=0.45,
        cap_base=True, cap_tip=True,
    )

    def _sample_trunk(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_trunk))
        i0 = min(n_trunk - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return trunk_pts[i0] * (1.0 - f) + trunk_pts[i0 + 1] * f, float(trunk_rad[i0] * (1.0 - f) + trunk_rad[i0 + 1] * f)

    # Exposed lower dead skeletal branch stubs (iconic old-growth Sierra forest visual signature!)
    n_snags = (4 if is_lod1 else 10) if not is_creek else (3 if is_lod1 else 6)
    snag_lo = 2.0 * h_scale
    snag_hi = (7.2 if not is_fir else 5.8) * h_scale
    for s_i in range(n_snags):
        sh = snag_lo + (s_i / max(1, n_snags - 1)) * (snag_hi - snag_lo) + float(rng.uniform(-0.35, 0.35))
        origin, tr = _sample_trunk(sh)
        yaw = s_i * 2.39996 + float(rng.uniform(-0.55, 0.55))
        s_len = float(rng.uniform(0.65, 2.15)) * scale_f
        s_steps = 4 if is_lod1 else 6
        s_pts = np.zeros((s_steps, 3), dtype=np.float64)
        s_rad = np.zeros(s_steps, dtype=np.float64)
        d = _normalize(np.array([math.cos(yaw), float(rng.uniform(-0.52, -0.10)), math.sin(yaw)]))
        cur = origin + np.array([math.cos(yaw), 0.0, math.sin(yaw)]) * (tr * 0.45)
        r0 = float(rng.uniform(0.036, 0.072)) * scale_f
        kink_s = float(rng.uniform(-0.48, 0.48))
        for k in range(s_steps):
            tk = k / (s_steps - 1)
            s_pts[k] = cur
            s_rad[k] = max(0.010, r0 * (1.35 if k == 0 else 1.0) * (1.0 - 0.72 * tk))
            d = _normalize(d + np.array([kink_s * math.sin(3.4 * tk), -0.18 + 0.34 * (tk ** 2), -kink_s * math.cos(2.8 * tk)]))
            cur = cur + d * (s_len / (s_steps - 1))
        _add_watertight_bark_tube(wood, s_pts, s_rad, sides=5 if is_lod1 else 6, tile_m=1.1)

    # Open ragged asymmetric tiered live crown (visibly skeletal — NOT a stuffed broccoli sphere!)
    crown_base = (4.2 if is_fir else (6.6 if not is_creek else 3.2)) * h_scale
    crown_top = height_m - (0.20 if is_fir else 0.45) * h_scale
    crown_center = np.array([trunk_pts[n_trunk // 2, 0], 0.52 * (crown_base + height_m), trunk_pts[n_trunk // 2, 2]])
    n_whorls = (11 if is_lod1 else 16) if is_fir else ((8 if is_lod1 else 12) if not is_creek else (7 if is_lod1 else 9))
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))

    # Dominant wind bias bends upper boughs asymmetrically like real alpine conifers!
    wind_dir = _normalize(np.array([lean_x, 0.0, lean_z]) if math.hypot(lean_x, lean_z) > 0.05 else np.array([0.8, 0.0, 0.6]))

    def _spawn_open_pad(tip_pos: np.ndarray, b_dir: np.ndarray, scale: float, count: int) -> None:
        horiz = _normalize(np.array([b_dir[0], 0.0, b_dir[2]]))
        if float(np.linalg.norm(horiz)) < 0.1:
            horiz = np.array([1.0, 0.0, 0.0])
        for c_i in range(count):
            yaw_off = (2.0 * math.pi * c_i / max(1, count)) + float(rng.uniform(-0.58, 0.58))
            ca, sa = math.cos(yaw_off), math.sin(yaw_off)
            pitch_y = float(rng.uniform(-0.34, 0.42) if not is_fir else rng.uniform(-0.28, 0.24))
            f_dir = _normalize(np.array([horiz[0] * ca - horiz[2] * sa, pitch_y, horiz[0] * sa + horiz[2] * ca]))
            n_cross = 2
            for cross_k in range(n_cross):
                roll = float(rng.uniform(0.40, 0.94)) * (1.0 if cross_k == 0 else -1.0)
                up_h = _normalize(np.array([math.sin(roll) * (-f_dir[2]), math.cos(roll), math.sin(roll) * f_dir[0]]))
                jitter = np.array([rng.uniform(-0.16, 0.16), rng.uniform(-0.12, 0.14), rng.uniform(-0.16, 0.16)]) * scale
                f_len = float(rng.uniform(0.56, 0.86) if is_lod1 else rng.uniform(0.50, 0.80)) * scale
                f_wid = f_len * float(rng.uniform(0.58, 0.74))
                _add_curved_foliage_frond(
                    foliage,
                    origin=tip_pos + jitter - f_dir * (f_len * 0.14),
                    forward=f_dir,
                    up_hint=up_h,
                    length=f_len,
                    width=f_wid,
                    variant=int(rng.integers(0, 2)),
                    crown_center=crown_center,
                    arch_droop=float(rng.uniform(0.22, 0.34)),
                    v_cup=float(rng.uniform(0.26, 0.34)),
                )

    for w_i in range(n_whorls):
        wt = w_i / max(1, n_whorls - 1)
        # Irregular whorl spacing (creates layered open horizontal sky gaps between bough shelves!)
        wh = crown_base + wt * (crown_top - crown_base) + float(rng.uniform(-0.42, 0.42)) * h_scale
        wh = float(np.clip(wh, crown_base - 0.3, crown_top + 0.1))

        if is_fir:
            # Narrow ragged spire-like Sierra Red Fir silhouette (max reach ~2.45m tapering sharply to spire!)
            reach_env = (0.85 + 0.25 * math.sin(math.pi * min(1.0, wt * 1.15))) * ((1.0 - 0.86 * (wt ** 1.15)) ** 0.78)
            max_reach = 2.55 * h_scale * max(0.18, reach_env)
            n_limbs = 3 if (wt > 0.78) else int(rng.integers(3, 5))
            skip_p = 0.24
        elif is_creek:
            reach_env = (0.95 - 0.60 * (wt ** 1.25))
            max_reach = 2.75 * h_scale * max(0.28, reach_env)
            n_limbs = int(rng.integers(2, 4))
            skip_p = 0.26
        else:
            # Sparse ragged old-growth Ponderosa/Jeffrey pine (wide asymmetric irregular boughs with clear sky windows!)
            if wt < 0.22:
                reach_env = 0.72 + 0.34 * (wt / 0.22)
            elif wt < 0.76:
                reach_env = 1.06 - 0.34 * ((wt - 0.22) / 0.54)
            else:
                reach_env = 0.72 * (1.0 - 0.45 * ((wt - 0.76) / 0.24))
            max_reach = 3.85 * h_scale * reach_env
            n_limbs = 2 if (wt < 0.16 or wt > 0.88) else int(rng.integers(3, 5))
            skip_p = 0.30

        base_yaw = w_i * golden_ang * 1.55 + float(rng.uniform(-0.35, 0.35))
        for l_i in range(n_limbs):
            if 0 < w_i < n_whorls - 1 and rng.random() < skip_p:
                continue
            yaw = base_yaw + (2.0 * math.pi * l_i / n_limbs) + float(rng.uniform(-0.46, 0.46))
            o_limb, tr_l = _sample_trunk(wh + float(rng.uniform(-0.30, 0.30)))
            horiz = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
            # Wind-asymmetry: downwind limbs grow ~25% longer than upwind storm-sheared limbs!
            wind_boost = 1.0 + 0.22 * float(np.dot(horiz, wind_dir))
            b_len = max_reach * wind_boost * float(rng.uniform(0.62, 1.26))
            b_rad0 = min(tr_l * 0.56, max(0.038, 0.036 + 0.034 * b_len))

            steps = 5 if is_lod1 else 8
            b_pts = np.zeros((steps, 3), dtype=np.float64)
            b_rads = np.zeros(steps, dtype=np.float64)
            perp = np.array([-horiz[2], 0.0, horiz[0]], dtype=np.float64)
            droop_init = (-0.42 if is_fir else -0.34) * (1.0 - wt) + (0.14 if is_fir else 0.22) * wt + float(rng.uniform(-0.18, 0.16))
            upturn_end = (0.18 if is_fir else 0.38) * (1.0 - 0.40 * wt) + float(rng.uniform(-0.12, 0.18))
            lat_sway = float(rng.uniform(-0.68, 0.68))
            kink_ph = float(rng.uniform(0.0, 6.28))

            cur = o_limb + horiz * (tr_l * 0.45)
            for k in range(steps):
                tk = k / (steps - 1)
                b_pts[k] = cur
                b_rads[k] = max(0.014, b_rad0 * (1.25 if k == 0 else 1.0) * ((1.0 - 0.78 * tk) ** 0.85))
                kink_lat = lat_sway * math.sin(math.pi * tk) + 0.28 * math.sin(2.5 * math.pi * tk + kink_ph)
                slope_y = droop_init * (1.0 - tk) + upturn_end * (tk ** 1.50) + 0.14 * math.cos(2.3 * math.pi * tk + kink_ph)
                cur = cur + _normalize(horiz + perp * kink_lat + np.array([0.0, slope_y, 0.0])) * (b_len / (steps - 1))
            _add_watertight_bark_tube(wood, b_pts, b_rads, sides=5 if is_lod1 else 7, tile_m=1.35)

            # Sparse crooked Order 2 sub-boughs ONLY on outer 65% -> exposes dark woody inner skeleton!
            n_sub = (2 if is_lod1 else max(2, int(round(b_len * 1.15))))
            fr_scl = (0.72 + 0.30 * h_scale) * (0.86 if is_fir else 1.0)
            for s_i in range(n_sub):
                sf = float(np.clip(0.36 + 0.60 * (s_i / max(1, n_sub - 1)) + rng.uniform(-0.06, 0.06), 0.32, 0.95))
                si = min(steps - 2, int(sf * (steps - 1)))
                b_tang = _normalize(b_pts[si + 1] - b_pts[si])
                fa = (1.0 if s_i % 2 == 0 else -1.0) * float(rng.uniform(0.50, 1.02))
                ca, sa = math.cos(fa), math.sin(fa)
                sd = _normalize(np.array([b_tang[0] * ca - b_tang[2] * sa, max(-0.10, b_tang[1] + float(rng.uniform(-0.05, 0.22))), b_tang[0] * sa + b_tang[2] * ca]))
                s_len = b_len * (0.28 + 0.22 * (1.0 - sf)) * float(rng.uniform(0.75, 1.20))
                if not is_lod1:
                    s_pts = np.array([b_pts[si] + sd * (s_len * k / 3.0) + np.array([0.0, 0.05 * (k / 3.0) ** 2, 0.0]) for k in range(4)])
                    s_rads = np.linspace(max(0.012, b_rads[si] * 0.58), 0.008, 4)
                    _add_watertight_bark_tube(wood, s_pts, s_rads, sides=5, tile_m=1.1)
                    tip_s = s_pts[-1]
                else:
                    tip_s = b_pts[si] + sd * s_len
                pad_s = float(rng.uniform(1.05, 1.40)) * fr_scl * (1.28 if is_lod1 else 1.0)
                _spawn_open_pad(tip_s, sd, scale=pad_s, count=2 if is_lod1 else 3)

            tip_d = _normalize(b_pts[-1] - b_pts[-2])
            _spawn_open_pad(b_pts[-1], tip_d, scale=float(rng.uniform(1.12, 1.48)) * fr_scl * (1.30 if is_lod1 else 1.0), count=3 if is_lod1 else 4)

    # Crown apex: slender pointed ragged spire for Sierra Red Fir; gnarled asymmetric wind-flat cap for Ponderosa!
    apex_o, apex_r = _sample_trunk(height_m - 0.50)
    if is_fir:
        _spawn_open_pad(trunk_pts[-1] + np.array([0.0, 0.08, 0.0]), np.array([0.0, 1.0, 0.0]), scale=0.88 * h_scale * (1.25 if is_lod1 else 1.0), count=3)
        _spawn_open_pad(trunk_pts[-2], np.array([0.3, 0.8, 0.2]), scale=0.95 * h_scale * (1.25 if is_lod1 else 1.0), count=3)
    else:
        for k in range(3 if is_lod1 else 4):
            ayaw = (2.0 * math.pi * k / (3.0 if is_lod1 else 4.0)) + float(rng.uniform(-0.4, 0.4))
            adir = _normalize(np.array([math.cos(ayaw) * 0.85, 0.45, math.sin(ayaw) * 0.85]))
            alen = float(rng.uniform(0.90, 1.65)) * h_scale
            apts = np.array([apex_o, apex_o + adir * (alen * 0.5) + np.array([0, 0.14, 0]), apex_o + adir * alen + np.array([0, 0.18, 0])])
            _add_watertight_bark_tube(wood, apts, np.array([max(0.028, apex_r * 0.65), 0.020, 0.010]), sides=5, tile_m=1.1)
            _spawn_open_pad(apts[-1], adir, scale=float(rng.uniform(1.05, 1.32)) * (1.22 if is_lod1 else 1.0), count=2 if is_lod1 else 3)

    tag = f"{species.title()}_LOD{lod}"
    wood_mesh = wood.build(f"{tag}_Wood", material_index=0)
    foliage_mesh = foliage.build(f"{tag}_Needles", material_index=1)
    wood_open = count_open_boundary_edges(wood_mesh.positions, wood_mesh.indices)
    metrics = {
        "species": species,
        "lod": lod,
        "wood_tris": int(len(wood_mesh.indices) // 3),
        "foliage_tris": int(len(foliage_mesh.indices) // 3),
        "total_tris": int((len(wood_mesh.indices) + len(foliage_mesh.indices)) // 3),
        "wood_open_edges": wood_open,
    }
    return wood_mesh, foliage_mesh, metrics


def build_dead_silver_snag_geometry(
    *,
    seed: int = 707,
    height_m: float = 16.5,
    dbh_m: float = 0.68,
    base_lean_xz: tuple[float, float] = (0.48, -0.22),
) -> tuple[MeshAsset, dict[str, Any]]:
    """Watertight 100% bare sun-bleached weathered silver-grey lightning-shattered Sierra dead pine snag!

    Breaks up uniform green CGI forest canopies with crooked skeletal ghost silhouettes, jagged splintered
    tops, and twisted bare dead branches jutting starkly against dark conifer walls & alpine blue sky!
    """
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()
    n_trunk = 24
    y_vals = np.linspace(-0.65, height_m, n_trunk, dtype=np.float64)
    trunk_pts = np.zeros((n_trunk, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_trunk, dtype=np.float64)

    r_dbh = dbh_m * 0.5
    h_scale = height_m / 16.5
    scale_f = dbh_m / 0.68
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))

    for i, y in enumerate(y_vals):
        t = max(0.0, y / height_m)
        sx = base_lean_xz[0] * (t ** 1.15) + 0.42 * math.sin(2.3 * math.pi * t + ph1) * (t ** 0.72) + 0.14 * math.sin(5.2 * math.pi * t + ph2) * t
        sz = base_lean_xz[1] * (t ** 1.15) + 0.36 * math.cos(1.9 * math.pi * t + ph2) * (t ** 0.72) + 0.12 * math.cos(4.6 * math.pi * t + ph1) * t
        trunk_pts[i] = [sx, y, sz]
        flare = 1.0 + 0.55 * math.exp(-max(0.0, y + 0.35) / 0.85)
        # Abrupt lightning-shattered splinter taper in top 12% of snag!
        splinter = 1.0 if t < 0.86 else max(0.08, 1.0 - ((t - 0.86) / 0.14) ** 1.4 * 0.92)
        trunk_rad[i] = max(0.014, r_dbh * ((1.0 - 0.68 * t) ** 0.9) * flare * splinter)

    _add_watertight_bark_tube(
        wood, trunk_pts, trunk_rad, sides=14, tile_m=1.45, furrow_amp=0.024, twist_rad=1.35, cap_base=True, cap_tip=True,
    )

    def _sample_t(h: float) -> tuple[np.ndarray, float]:
        idx_f = np.interp(h, y_vals, np.arange(n_trunk))
        i0 = min(n_trunk - 2, max(0, int(idx_f)))
        f = idx_f - i0
        return trunk_pts[i0] * (1.0 - f) + trunk_pts[i0 + 1] * f, float(trunk_rad[i0] * (1.0 - f) + trunk_rad[i0 + 1] * f)

    # 16 crooked skeletal dead branches & broken forks protruding irregularly from 2.4 m to crown splinter!
    n_limbs = 16
    for li in range(n_limbs):
        lt = li / max(1, n_limbs - 1)
        lh = (2.4 + lt * (height_m - 3.6)) + float(rng.uniform(-0.35, 0.35))
        lh = float(np.clip(lh, 2.0, height_m - 0.8))
        orig, tr = _sample_t(lh)
        yaw = li * 2.39996 + float(rng.uniform(-0.52, 0.52))
        b_len = float(rng.uniform(0.85, 2.95)) * h_scale * (1.15 - 0.45 * lt)
        steps = 7
        b_pts = np.zeros((steps, 3), dtype=np.float64)
        b_rads = np.zeros(steps, dtype=np.float64)
        d = _normalize(np.array([math.cos(yaw), float(rng.uniform(-0.42, 0.28)), math.sin(yaw)]))
        cur = orig + np.array([math.cos(yaw), 0.0, math.sin(yaw)]) * (tr * 0.42)
        r0 = min(tr * 0.55, float(rng.uniform(0.042, 0.092)) * scale_f)
        kink_a = float(rng.uniform(-0.55, 0.55))
        for k in range(steps):
            tk = k / (steps - 1)
            b_pts[k] = cur
            b_rads[k] = max(0.010, r0 * (1.28 if k == 0 else 1.0) * (1.0 - 0.78 * tk))
            d = _normalize(d + np.array([kink_a * math.sin(3.8 * tk), -0.15 + 0.42 * (tk ** 1.8), -kink_a * math.cos(3.1 * tk)]))
            cur = cur + d * (b_len / (steps - 1))
        _add_watertight_bark_tube(wood, b_pts, b_rads, sides=6, tile_m=1.15)
        # Jagged dead sub-forks on larger skeletal limbs
        if b_len > 1.35 * h_scale:
            for fk in (2, 4):
                fd = _normalize(d + np.array([float(rng.uniform(-0.75, 0.75)), float(rng.uniform(-0.15, 0.65)), float(rng.uniform(-0.75, 0.75))]))
                flen = float(rng.uniform(0.45, 1.15)) * h_scale
                f_pts = np.array([b_pts[fk], b_pts[fk] + fd * (flen * 0.52), b_pts[fk] + fd * flen])
                f_rads = np.array([b_rads[fk] * 0.68, b_rads[fk] * 0.42, 0.008])
                _add_watertight_bark_tube(wood, f_pts, f_rads, sides=5, tile_m=1.0)

    # Lightning-split twin splinter prongs at the broken crown!
    top_o, top_r = _sample_t(height_m * 0.88)
    for sgn in (-1.0, 1.0):
        sd = _normalize(np.array([sgn * 0.28, 0.92, rng.uniform(-0.22, 0.22)]))
        sp_len = float(rng.uniform(0.95, 2.10)) * h_scale
        sp_pts = np.array([top_o, top_o + sd * (sp_len * 0.55), top_o + sd * sp_len])
        sp_rads = np.array([max(0.025, top_r * 0.58), max(0.015, top_r * 0.30), 0.008])
        _add_watertight_bark_tube(wood, sp_pts, sp_rads, sides=5, tile_m=1.0)

    snag_mesh = wood.build(f"DeadSilverSnag_s{seed}", material_index=0)
    snag_open = count_open_boundary_edges(snag_mesh.positions, snag_mesh.indices)
    return snag_mesh, {"wood_tris": int(len(snag_mesh.indices) // 3), "wood_open_edges": snag_open}
