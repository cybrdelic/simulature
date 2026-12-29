"""Gate 1 Asset #4 — Enclosed Sierra Granite Creek Canyon Ground-Contact Scene (Pure Code Rebuild).

Composes all rebuilt Tier A pure-code hero kits into a genuinely grown, geologically grounded Sierra forest creek:
  - Single-Piece OpenVDB-Sculpted Old-Growth Ponderosa Trunk + 7 Webbed Terrain-Conforming Buttress Roots
    (zero separate sausage tubes, zero Voronoi giraffe lines — true 3D sculpted anastomosing fibrous bark +
    damp root-collar humus + crevice olive moss) + 9 surrounding canyon pines forming a shaded wooded canyon.
  - Low Sprawling Forest-Patina Fractured Granite Bedrock Slabs & Deeply Embedded Boulders (0.14-0.23 linear
    weathered forest granite — zero chalky white plaster blocks!) + world-space capillary waterline wet darkening.
  - 3 Blender-Sculpted Sub-Angular Fractured Creek Stones (zero smooth oval Mentos!) sorted strictly by fluvial physics.
  - 4-Strata Understory: 3D-Baked Broadleaf Sierra Creek Dogwood Shrubs + Velvety Western Sword Ferns +
    Sierra Sedge Tussocks + Mossy Fallen Nurse Log + 55 3D Fallen Weathered Deadwood Branches.
  - Matte 4-Layer GPU Height-Lerp Terrain (Pine-Needle Duff + Moody Forest Moss + Wet Stream Cobbles + Granite Scree)
    carved into a 44m x 44m curving canyon valley with clear IOR 1.333 refractive snowmelt creek water.
"""
from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from simulature.foundry.blender_runner import run_blender_script
from simulature.foundry.botanical_synth import (
    synthesize_sierra_botanical_suite,
)
from simulature.foundry.gltf_pack import (
    MeshAsset,
    MeshInstance,
    PBRMaterialSpec,
    count_open_boundary_edges,
    load_glb_kit,
    write_glb,
)
from simulature.foundry.material_synth import (
    pack_to_pbr_spec,
    synthesize_sierra_material_suite,
)
from simulature.foundry.pine_sculpt import (
    _add_watertight_bark_tube,
    _build_old_growth_ponderosa_geometry,
    _build_tree_ground_fusion_vcol,
    _make_bark_detail_normal_png,
    _MeshBuilder,
    build_vdb_trunk_and_crown_pine,
)


_UNDERSTORY_SCRIPT = Path(__file__).with_name("_blender_understory_foundry.py")


@dataclass
class CreekbankPatchResult:
    meshes: list[MeshAsset]
    materials: list[PBRMaterialSpec]
    instances: list[MeshInstance]
    glb_path: Path
    metrics: dict[str, Any]


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _dilate_rgba(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    valid = alpha > 16
    if not np.any(valid) or np.all(valid):
        return rgb
    _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
    out = rgb.copy()
    out[~valid] = rgb[iy[~valid], ix[~valid]]
    return out


def _quat_from_euler_yxz(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> tuple[float, float, float, float]:
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    x = cy * sp * cr + sy * cp * sr
    y = sy * cp * cr - cy * sp * sr
    z = cy * cp * sr - sy * sp * cr
    w = cy * cp * cr + sy * sp * sr
    return (x, y, z, w)


def _rot_mat_from_quat_xyzw(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_align_to_normal(yaw: float, surf_n: np.ndarray, tilt_blend: float = 0.65) -> tuple[float, float, float, float]:
    """Rotate by yaw around Y, then tilt smoothly to align with local terrain surface normal (zero slope hover!)."""
    q_yaw = _quat_from_euler_yxz(yaw)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tgt = up * (1.0 - tilt_blend) + surf_n.astype(np.float64) * tilt_blend
    tgt /= max(float(np.linalg.norm(tgt)), 1e-6)
    dot = float(np.clip(np.dot(up, tgt), -1.0, 1.0))
    if dot > 0.9995:
        return q_yaw
    axis = np.cross(up, tgt)
    al = float(np.linalg.norm(axis))
    if al < 1e-6:
        return q_yaw
    axis /= al
    ang = math.acos(dot)
    s = math.sin(ang * 0.5)
    q_tilt = (float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(math.cos(ang * 0.5)))
    return _quat_mul(q_tilt, q_yaw)


def _eval_terrain_normal(x: float, z: float, eps: float = 0.14) -> np.ndarray:
    xs = np.array([x - eps, x + eps, x, x], dtype=np.float32)
    zs = np.array([z, z, z - eps, z + eps], dtype=np.float32)
    hs = eval_creekbank_height(xs, zs)
    dhdx = float(hs[1] - hs[0]) / (2.0 * eps)
    dhdz = float(hs[3] - hs[2]) / (2.0 * eps)
    n = np.array([-dhdx, 1.0, -dhdz], dtype=np.float64)
    return n / max(float(np.linalg.norm(n)), 1e-6)


def _calibrate_albedo_png_linear(
    png_bytes: bytes,
    target_lin_lum: float,
    *,
    is_rgba: bool = False,
    max_lin: float = 0.68,
) -> bytes:
    """Physically calibrate baked sRGB albedo PNG to measured USGS/Megascans mean linear luminance.

    Fixes under-exposed Blender vertex-color emission bakes (e.g. 0.006-0.022 linear) so multi-bounce
    path-tracing GI reflects natural light instead of absorbing 98%+ of photons on bounce 1.
    """
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA" if is_rgba else "RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    rgb = arr[:, :, :3]
    lin = np.power(np.clip(rgb, 0.0, 1.0), 2.2)
    if is_rgba:
        mask = arr[:, :, 3] > 0.5
        cur_lum = float((0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2])[mask].mean()) if np.any(mask) else target_lin_lum
    else:
        cur_lum = float((0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]).mean())
    gain = float(np.clip(target_lin_lum / max(cur_lum, 1e-4), 0.5, 22.0))
    lin_cal = np.clip(lin * gain, 0.0, max_lin)
    srgb_cal = np.clip(np.power(np.maximum(lin_cal, 1e-6), 1.0 / 2.2) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    if is_rgba:
        alpha = np.clip(arr[:, :, 3] * 255.0, 0.0, 255.0).round().astype(np.uint8)
        out = np.concatenate([srgb_cal, alpha[:, :, None]], axis=2)
        return _png_bytes(Image.fromarray(out, mode="RGBA"))
    return _png_bytes(Image.fromarray(srgb_cal, mode="RGB"))


def _pack_ground_layer(
    info: dict[str, str],
    name: str,
    pom_depth: float,
    ao_str: float = 0.90,
    normal_scale: float = 1.05,
    extra: dict[str, Any] | None = None,
    target_lin_lum: float | None = None,
) -> PBRMaterialSpec:
    alb = Path(info["albedo"]).read_bytes()
    if target_lin_lum is not None:
        alb = _calibrate_albedo_png_linear(alb, target_lin_lum, is_rgba=False)
    nrm = Path(info["normal"]).read_bytes()
    h16 = Path(info["height16"]).read_bytes()
    ao = np.asarray(Image.open(info["ao"]).convert("L"), dtype=np.uint8)
    rgh = np.asarray(Image.open(info["rough"]).convert("L"), dtype=np.uint8)
    orm = np.stack([ao, rgh, np.zeros_like(ao)], axis=2)
    surf: dict[str, Any] = {
        "pomDepth": pom_depth,
        "pomMidlevel": 0.50,
        "pomShadow": True,
        "stochasticTile": True,
        "thinTranslucency": 0.0,
    }
    if extra:
        surf.update(extra)
    return PBRMaterialSpec(
        name=name,
        base_color_png=alb,
        normal_png=nrm,
        orm_png=_png_bytes(Image.fromarray(orm, mode="RGB")),
        height16_png=h16,
        normal_scale=normal_scale,
        ao_strength=ao_str,
        cybr_surface=surf,
    )


def _pack_atlas_rgba(info: dict[str, str]) -> tuple[bytes, bytes, bytes]:
    alb_arr = np.asarray(Image.open(info["albedo_rgba"]).convert("RGBA"), dtype=np.uint8)
    alpha = alb_arr[:, :, 3]
    alb_dil = _dilate_rgba(alb_arr[:, :, :3], alpha)
    alb_out = np.concatenate([alb_dil, alpha[:, :, None]], axis=2)
    nrm_out = _dilate_rgba(np.asarray(Image.open(info["normal_raw"]).convert("RGB"), dtype=np.uint8), alpha)
    ao = np.asarray(Image.open(info["ao_raw"]).convert("RGB"), dtype=np.uint8)[:, :, 0]
    rgh = np.asarray(Image.open(info["rough_raw"]).convert("RGB"), dtype=np.uint8)[:, :, 0]
    orm_out = _dilate_rgba(np.stack([ao, rgh, np.zeros_like(ao)], axis=2), alpha)
    return (
        _png_bytes(Image.fromarray(alb_out, mode="RGBA")),
        _png_bytes(Image.fromarray(nrm_out, mode="RGB")),
        _png_bytes(Image.fromarray(orm_out, mode="RGB")),
    )


def _make_water_riffle_normal_png(size: int = 512, seed: int = 404) -> bytes:
    """Silky liquid-mirror flow-aligned Sierra snowmelt creek normal map (smooth current lenses, ZERO gritty static!)."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    tau = 2.0 * math.pi
    h = np.zeros((size, size), dtype=np.float32)
    # Predominantly broad silky laminar swells elongated along stream flow (preserves crisp sky & conifer mirror reflections!)
    for fx, fy, amp in [(2, 1, 0.50), (4, 2, 0.30), (7, 4, 0.14), (13, 7, 0.06)]:
        for _ in range(4):
            kx = int(rng.integers(-fx, fx + 1)) or fx
            ky = int(rng.integers(-fy, fy + 1)) or fy
            ph = float(rng.uniform(0.0, tau))
            h += np.float32(amp * 0.25) * np.cos(tau * (kx * uu + ky * vv) + ph).astype(np.float32)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 1.45
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 1.45
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([
        np.clip((nx / nl * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny / nl * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz / nl * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=2).astype(np.uint8)
    return _png_bytes(Image.fromarray(rgb, mode="RGB"))


def _compute_mesh_concavity(positions: np.ndarray, normals: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fast vectorized 3D Laplacian geometric concavity [0, 1] -> automatically drives dark humus/AO into every 3D rock fissure!"""
    n_v = len(positions)
    tm = indices.reshape(-1, 3)
    nbr_sum = np.zeros((n_v, 3), dtype=np.float64)
    nbr_cnt = np.zeros(n_v, dtype=np.float64)
    for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
        u, v = tm[:, a_i], tm[:, b_i]
        np.add.at(nbr_sum, u, positions[v])
        np.add.at(nbr_sum, v, positions[u])
        np.add.at(nbr_cnt, u, 1.0)
        np.add.at(nbr_cnt, v, 1.0)
    nbr_avg = nbr_sum / np.maximum(nbr_cnt[:, None], 1.0)
    lap = nbr_avg - positions
    # Positive dot(lap, normal) == concave valley / carved fissure; negative == convex ridge!
    concav = np.sum(lap * normals, axis=1)
    # Normalize relative to local edge scale (~0.015 m) so every deep 3-6cm V-crack hits [0.6..1.0]!
    return np.clip(concav * 48.0, 0.0, 1.0).astype(np.float64)


def _place_weathered_rock_mesh(
    src: MeshAsset,
    name: str,
    material_index: int,
    translation: tuple[float, float, float],
    rotation_xyzw: tuple[float, float, float, float],
    scale: tuple[float, float, float],
    terrain_fn,
    water_y: float = 0.0,
    is_creek_boulder: bool = False,
) -> MeshAsset:
    """Bake world transform + 3D Geometric Concavity + 4-layer GPU Height-Lerp fusion masks into COLOR_0 (`vcolMasks: True`).

    Eliminates sharp 'placed object' seams AND flat uniform grey granite faces:
      - Computes TRUE 3D Laplacian concavity across every sculpted V-fissure & dihedral hollow -> dark cavity staining!
      - Creek shoreline boulders (`is_creek_boulder=True`):
          R = 3D fissure concavity + basal soil contact + damp underside grime
          G = sparse desaturated forest bryophyte moss strictly in concave dry upper ledges (`y > 0.34m`)
          B = dark soaking-wet glossy capillary stream granite climbing organically 0..0.48m above local water_y!
      - Dry hillside slabs (`is_creek_boulder=False`):
          R = 3D fissure concavity + dark humic crevice grime
          G = patchy desaturated bryophyte moss on concave upward shelves
          B = world-space pine duff creeping up into basal rock cracks -> erases ground seam!
    """
    R = _rot_mat_from_quat_xyzw(rotation_xyzw)
    s_arr = np.asarray(scale, dtype=np.float64)
    t_arr = np.asarray(translation, dtype=np.float64)

    p_world = (src.positions.astype(np.float64) * s_arr[None, :]) @ R.T + t_arr[None, :]
    n_world = (src.normals.astype(np.float64) / np.maximum(s_arr[None, :], 1e-6)) @ R.T
    n_world /= np.maximum(np.linalg.norm(n_world, axis=1, keepdims=True), 1e-8)

    # True 3D sculpted fissure/crevice concavity directly from geometry!
    concav = _compute_mesh_concavity(p_world, n_world, src.indices)

    gy = terrain_fn(p_world[:, 0].astype(np.float32), p_world[:, 2].astype(np.float32)).astype(np.float64)
    h_above_ground = p_world[:, 1] - gy
    h_above_water = p_world[:, 1] - water_y

    nw = (
        0.58 * (0.5 + 0.5 * np.sin(1.85 * p_world[:, 0] + 1.42 * p_world[:, 2]) * np.cos(1.65 * p_world[:, 2] - 1.55 * p_world[:, 0]))
        + 0.42 * (0.5 + 0.5 * np.sin(4.40 * p_world[:, 0] - 3.90 * p_world[:, 2] + 1.1 * p_world[:, 1]))
    )

    soil_skirt = np.clip((0.44 - h_above_ground) / 0.42, 0.0, 1.0) ** 1.15
    # Restrained photographic moss: collects strictly in flat concave shelves (`n.y > 0.58`), NOT side faces!
    up_shelf = np.clip((n_world[:, 1] - 0.56) / 0.36, 0.0, 1.0) * np.clip((nw - 0.36) * 1.85 + 0.45 * concav, 0.0, 1.0)

    if is_creek_boulder:
        dry_zone = np.clip((h_above_water - 0.30) / 0.24, 0.0, 1.0)
        # Organic wave-broken capillary wet splash band climbing 0.00..0.48m above creek surface!
        wet_lim = 0.36 + 0.16 * nw + 0.12 * concav
        macro_b = np.clip((wet_lim - h_above_water) / 0.24, 0.0, 1.0) ** 0.85
        # R -> deep dark crevice/fissure grime + shaded underside + bank contact
        cavity_r = np.clip(
            concav * 0.95
            + soil_skirt * dry_zone * (0.55 + 0.45 * nw)
            + 0.35 * np.clip(-n_world[:, 1] + 0.22, 0.0, 1.0),
            0.0, 1.0,
        )
        # G -> restrained dark olive moss strictly on dry upper ledges
        moss_g = np.clip(up_shelf * dry_zone * 0.78, 0.0, 0.75)
    else:
        macro_b = np.clip(soil_skirt * (0.72 + 0.28 * nw), 0.0, 1.0)
        cavity_r = np.clip(
            concav * 0.95
            + np.clip((0.68 - h_above_ground) / 0.62, 0.0, 1.0) * (0.55 + 0.45 * nw)
            + 0.28 * np.clip(-n_world[:, 1] + 0.15, 0.0, 1.0),
            0.0, 0.96,
        )
        moss_g = np.clip(up_shelf * (0.48 + 0.45 * np.clip((1.35 - h_above_ground) / 1.20, 0.20, 1.0)), 0.0, 0.72)

    cols = np.stack([cavity_r, moss_g, macro_b, np.ones_like(cavity_r)], axis=1).astype(np.float32)

    return MeshAsset(
        name=name,
        positions=p_world.astype(np.float32),
        normals=n_world.astype(np.float32),
        uvs=src.uvs.copy(),
        indices=src.indices.copy(),
        material_index=material_index,
        colors=cols,
    )


# ==============================================================================
# ENCLOSED CURVING SIERRA CANYON TOPOGRAPHY & GEOMORPHIC APRONS
# ==============================================================================

def creek_center_x(z: np.ndarray | float) -> np.ndarray | float:
    """Curving mountain creek winding past the foreground bank then bending left into a shaded pine canyon."""
    z_arr = np.asarray(z, dtype=np.float32)
    bend = -0.14 * np.power(np.clip(-z_arr - 3.5, 0.0, 22.0), 1.32)
    res = 1.95 + 0.75 * np.sin(0.28 * z_arr + 0.38) + bend
    return float(res) if np.ndim(z) == 0 else res


_ROCK_APRONS: list[tuple[float, float, float, float]] = [
    (-0.58, -1.25, 1.60, 0.16),  # Root-hug boulder collar
    ( 0.42,  2.10, 1.45, 0.15),  # Foreground bank-toe boulder apron
    ( 4.35, -1.35, 2.35, 0.26),  # Far-shore boulder apron
    (-4.80, -4.40, 4.20, 0.45),  # Left sprawling bedrock slab shoulder
    (-0.80, -7.80, 4.40, 0.50),  # Upstream bend bedrock outcrop shoulder
]


def eval_creekbank_height(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Evaluate continuous 44m x 44m enclosed curving Sierra creek canyon topography (waterline at y = 0.0 m)."""
    xc = creek_center_x(z)
    dx = x - xc

    # Natural rocky stream channel (bed at -0.46m, slightly wider in foreground riffle)
    ch_w = 1.78 + 0.28 * np.cos(0.45 * z - 0.3)
    ch_t = np.clip(np.abs(dx) / ch_w, 0.0, 1.0)
    trough = -0.46 * (1.0 - (3.0 * ch_t * ch_t - 2.0 * ch_t * ch_t * ch_t))

    # Gentle rolling Sierra forested valley walls (natural ~14-18 deg forest banks, never a 45 deg bare ramp!)
    left_dist = np.clip(-dx - 0.85, 0.0, 28.0)
    left_canyon = 0.19 * np.power(left_dist, 1.02) + 0.0025 * (left_dist ** 2)
    right_dist = np.clip(dx - 0.95, 0.0, 28.0)
    right_canyon = 0.16 * np.power(right_dist, 1.02) + 0.0020 * (right_dist ** 2)

    # Gentle upstream valley gradient rising naturally into the wooded canyon bend (z < -5m)
    upstream_rise = 0.055 * np.clip(-z - 4.5, 0.0, 22.0) * np.clip(np.abs(dx) / 2.2, 0.25, 1.0)

    # Organic forest-floor micro-topography (root hummocks, mossy swells, small erosion rills)
    micro = (
        0.11 * np.sin(0.55 * x + 0.38 * z) * np.cos(0.48 * z - 0.28 * x)
        + 0.055 * np.sin(1.45 * x - 1.15 * z + 0.8)
        + 0.025 * np.cos(2.90 * x + 2.40 * z)
    )
    # Organic humus root-mound pedestal beneath Hero VDB Ponderosa Pine at (-2.05, -0.85)
    pine_mound = 0.22 * np.exp(-((x + 2.05) ** 2 + (z + 0.85) ** 2) / 2.4)

    aprons = np.zeros_like(x, dtype=np.float32)
    for ax, az, ar, ah in _ROCK_APRONS:
        aprons += np.float32(ah) * np.exp(-((x - ax) ** 2 + (z - az) ** 2) / (ar * ar)).astype(np.float32)

    return (trough + left_canyon + right_canyon + upstream_rise + micro + pine_mound + aprons).astype(np.float32)


def _compute_root_heave_offset(
    x: np.ndarray,
    z: np.ndarray,
    root_segs_world: list[tuple[float, float, float, float, float, float]] | None = None,
    tree_mounds: list[tuple[float, float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute true physical root-heave ground uplift (m) + heave-intensity mask [0, 1] from actual 3D root splines.

    Produces genuine old-growth forest root-to-earth physics:
      - Earth physically buckles & ridges UP around and flanking every meandering root spline!
      - Uphill soil & pine duff dam slightly higher behind roots; subtle erosion pockets form on downhill sides.
      - Fine irregular root-cracked soil clods & mossy hummocks break up the heaved root apron.
      - Visible background pines also heave asymmetric 5-flute earthen mounds beneath their buttress flares!
    """
    xf = np.asarray(x, dtype=np.float32)
    zf = np.asarray(z, dtype=np.float32)
    orig_shape = xf.shape
    xr = xf.ravel()
    zr = zf.ravel()
    heave = np.zeros_like(xr, dtype=np.float32)
    hmask = np.zeros_like(xr, dtype=np.float32)

    if root_segs_world:
        # Bounding box fast reject (only evaluate fine spline heave within 5.5m of hero pine!)
        near = ((xr + 2.05) ** 2 + (zr + 0.85) ** 2) < (5.5 ** 2)
        if np.any(near):
            xn = xr[near]
            zn = zr[near]
            best_h = np.zeros_like(xn)
            dam_h = np.zeros_like(xn)
            # Local uphill direction on the left bank points roughly toward (-0.85, -0.52)
            up_x, up_z = -0.85, -0.52
            for x0, z0, x1, z1, r_s, t_f in root_segs_world:
                dx = x1 - x0
                dz = z1 - z0
                l2 = dx * dx + dz * dz + 1e-6
                t = np.clip(((xn - x0) * dx + (zn - z0) * dz) / l2, 0.0, 1.0)
                px = x0 + t * dx
                pz = z0 + t * dz
                ox = xn - px
                oz = zn - pz
                d2 = ox * ox + oz * oz
                # Earth swells smoothly into a buckled ridge width ~2.7x root radius flanking each root!
                w = max(0.24, 2.75 * r_s)
                g = np.exp(-d2 / (w * w))
                # Strong muscular earth heave uplifting soil around & over lower root shoulders
                h_seg = (0.95 * r_s + 0.065) * g * (1.0 - 0.25 * t_f)
                best_h = np.maximum(best_h, h_seg)
                # Uphill pine-duff/earth damming vs subtle downhill erosion hollow!
                side_up = (ox * up_x + oz * up_z) / (w + 1e-4)
                dam_seg = 0.068 * np.tanh(side_up * 1.4) * np.exp(-d2 / ((w * 1.35) ** 2)) * (1.0 - 0.4 * t_f)
                dam_h += dam_seg * 0.28

            # Irregular buckled soil clods & mossy hummocks concentrated where roots heave the earth!
            clod_n = (
                0.55 * np.sin(3.4 * xn + 2.8 * zn + 0.4) * np.cos(2.9 * zn - 3.6 * xn)
                + 0.45 * np.sin(7.2 * xn - 6.4 * zn + 1.1)
            )
            r_collar = np.sqrt((xn + 2.05) ** 2 + (zr[near] + 0.85) ** 2)
            collar_pad = 0.16 * np.exp(-(r_collar / 1.35) ** 2) * (0.78 + 0.22 * clod_n)
            tot_n = np.maximum(best_h, collar_pad) + np.clip(dam_h, -0.055, 0.095) + 0.042 * clod_n * np.clip(best_h / 0.14, 0.0, 1.0)
            heave[near] += tot_n.astype(np.float32)
            hmask[near] = np.clip(best_h / 0.15, 0.0, 1.0).astype(np.float32)

    if tree_mounds:
        for tx, tz, tr, th in tree_mounds:
            dx = xr - tx
            dz = zr - tz
            r2 = dx * dx + dz * dz
            near_t = r2 < ((tr * 2.4) ** 2)
            if np.any(near_t):
                ang = np.arctan2(dz[near_t], dx[near_t])
                # Asymmetric 5-flute radial root-heave earth mound beneath surrounding forest trees!
                flute = 1.0 + 0.34 * np.cos(5.0 * ang + tx * 1.7) + 0.18 * np.sin(3.0 * ang - tz * 1.3)
                m = th * np.exp(-r2[near_t] / ((tr * flute) ** 2))
                heave[near_t] += m.astype(np.float32)
                hmask[near_t] = np.maximum(hmask[near_t], np.clip(m / max(th, 1e-4), 0.0, 1.0))

    return heave.reshape(orig_shape), hmask.reshape(orig_shape)


def _build_creekbank_terrain_mesh(
    size_m: float = 44.0,
    grid_n: int = 260,
    tile_m: float = 0.95,
    material_index: int = 0,
    root_segs_world: list[tuple[float, float, float, float, float, float]] | None = None,
    tree_mounds: list[tuple[float, float, float, float]] | None = None,
) -> MeshAsset:
    """Build contoured 44m x 44m canyon terrain with non-linear foreground concentration (~5cm mesh spacing
    in the hero root-heave & creek zone!) + physical root-heave soil uplift & RGBA ecological vcolMasks."""
    # Smooth strictly-monotone coordinate concentration centered around (-0.6, 0.2): ~5cm vertex spacing in foreground
    # hero root/boulder/creekbank zone, smoothly expanding to ~35cm near +-half boundary (zero degenerate strips!)
    half = size_m * 0.5
    s = np.linspace(-1.0, 1.0, grid_n, dtype=np.float32)
    w = (0.34 * s + 0.66 * np.sign(s) * np.power(np.abs(s), 2.35)).astype(np.float32)
    cx = float(np.clip(-0.6, -half * 0.35, half * 0.35))
    cz = float(np.clip( 0.2, -half * 0.35, half * 0.35))
    xs_1d = np.where(w < 0.0, cx + w * (cx + half), cx + w * (half - cx)).astype(np.float32)
    zs_1d = np.where(w < 0.0, cz + w * (cz + half), cz + w * (half - cz)).astype(np.float32)
    xx, zz = np.meshgrid(xs_1d, zs_1d, indexing="xy")
    yy_base = eval_creekbank_height(xx, zz)
    heave_y, heave_m = _compute_root_heave_offset(xx, zz, root_segs_world=root_segs_world, tree_mounds=tree_mounds)
    yy = (yy_base + heave_y).astype(np.float32)

    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    uv = np.stack([(xx.ravel() + size_m * 0.5) / tile_m, (zz.ravel() + size_m * 0.5) / tile_m], axis=1)

    r = np.arange(grid_n - 1, dtype=np.uint32)
    c = np.arange(grid_n - 1, dtype=np.uint32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * grid_n + cc).ravel()
    t1 = np.stack([v00, v00 + grid_n, v00 + grid_n + 1], axis=1)
    t2 = np.stack([v00, v00 + grid_n + 1, v00 + 1], axis=1)
    idx = np.concatenate([t1, t2], axis=0).ravel().astype(np.uint32)

    nrm = np.zeros_like(pos, dtype=np.float64)
    tm = idx.reshape(-1, 3)
    fn = np.cross(pos[tm[:, 1]] - pos[tm[:, 0]], pos[tm[:, 2]] - pos[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn)
    np.add.at(nrm, tm[:, 1], fn)
    np.add.at(nrm, tm[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    y_f, x_f, z_f = yy.ravel(), xx.ravel(), zz.ravel()
    hm_f = heave_m.ravel()
    noise_m = (
        0.55 * (0.5 + 0.5 * np.sin(1.45 * x_f + 1.05 * z_f) * np.cos(1.18 * z_f - 1.32 * x_f))
        + 0.45 * (0.5 + 0.5 * np.sin(3.60 * x_f - 2.95 * z_f + 0.7) * np.cos(2.80 * x_f + 3.40 * z_f))
    )
    noise_f = 0.5 + 0.5 * np.sin(2.4 * x_f - 1.9 * z_f + 1.1)

    xc_f = creek_center_x(z_f)
    gravel_bar = np.clip((x_f - xc_f - 1.15) / 2.6, 0.0, 1.0) * np.clip((1.1 - y_f) / 0.8, 0.0, 1.0)
    steep_scree = np.clip((0.88 - nrm[:, 1]) / 0.24, 0.0, 1.0) * 0.58 * (1.0 - 0.65 * hm_f)
    root_grit = 0.24 * np.exp(-((x_f + 1.10) ** 2 + (z_f + 0.35) ** 2) / 2.8) * noise_f
    dry_scree_mask = np.clip(np.maximum(gravel_bar * (0.55 + 0.45 * noise_f), steep_scree) + root_grit, 0.0, 1.0)

    # Rich mossy cushions colonizing the uplifted root-heave shoulders + nurse log + damp creek rim!
    bank_damp = np.clip((y_f - 0.08) / 0.20, 0.0, 1.0) * np.clip((1.10 - y_f) / 0.78, 0.08, 1.0)
    near_log = np.exp(-(((x_f + 1.35) ** 2 + (z_f - 1.65) ** 2) / 2.0))
    root_shoulder_moss = hm_f * np.clip((noise_m - 0.26) * 1.75, 0.0, 1.0) * 0.68
    moss_raw = (
        bank_damp * np.clip((noise_m - 0.34) * 1.90, 0.0, 1.0)
        + 0.52 * near_log * (0.45 + 0.55 * noise_m)
        + root_shoulder_moss
    )
    moss_mask = np.clip(moss_raw, 0.0, 0.86)
    wet_mask = np.clip((0.24 - y_f) / 0.22, 0.0, 1.0)

    cols = np.stack([dry_scree_mask, moss_mask, wet_mask, np.ones_like(wet_mask)], axis=1).astype(np.float32)
    return MeshAsset("CreekbankTerrain", pos, nrm, uv.astype(np.float32), idx, material_index=material_index, colors=cols)


def _build_water_surface_mesh(size_m: float = 44.0, material_index: int = 0) -> MeshAsset:
    """Build curving Sierra snowmelt creek water ribbon following creek_center_x(z) at y = 0.0 m."""
    nx, nz = 24, 96
    zs = np.linspace(-size_m * 0.5, size_m * 0.5, nz, dtype=np.float32)
    us = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    pts, uvs = [], []
    half_w = 3.20
    for z in zs:
        xc = float(creek_center_x(z))
        for u in us:
            x = xc + u * half_w
            y = 0.004 * math.sin(2.4 * x + 3.2 * z) * math.cos(1.8 * z)
            pts.append([x, y, z])
            uvs.append([u * 2.5, z * 0.72])
    pos = np.asarray(pts, dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32)
    tris = []
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a = iz * nx + ix
            tris.extend([a, a + nx, a + nx + 1, a, a + nx + 1, a + 1])
    idx = np.asarray(tris, dtype=np.uint32)
    nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(pos), 1))
    return MeshAsset("SierraCreekWater", pos, nrm, uv, idx, material_index=material_index)


def _build_tumbled_cobble_mesh(variant: int, material_index: int, seed: int = 101) -> MeshAsset:
    """Kept for lightweight utility/test compatibility (main creekbank uses Blender OpenVDB sculpted faceted stones!)."""
    rng = np.random.default_rng(seed + variant * 137)
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=np.float64)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    for _ in range(2):
        mid_cache: dict[tuple[int, int], int] = {}
        v_list = verts.tolist()
        new_faces = []
        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in mid_cache:
                m = 0.5 * (np.array(v_list[a]) + np.array(v_list[b]))
                m /= np.linalg.norm(m)
                mid_cache[key] = len(v_list)
                v_list.append(m.tolist())
            return mid_cache[key]
        for f0, f1, f2 in faces:
            m01, m12, m20 = _mid(f0, f1), _mid(f1, f2), _mid(f2, f0)
            new_faces.extend([[f0, m01, m20], [f1, m12, m01], [f2, m20, m12], [m01, m12, m20]])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    ax1, ax2, ax3 = [rng.normal(size=3) for _ in range(3)]
    for ax in (ax1, ax2, ax3):
        ax /= np.linalg.norm(ax)
    p1, p2, p3 = rng.uniform(0, 6.28, 3)
    scales = np.array([1.0, float(rng.uniform(0.48, 0.64)), float(rng.uniform(0.68, 0.92))])
    bump = 1.0 + 0.14 * np.sin(2.5 * (verts @ ax1) + p1) + 0.09 * np.cos(3.8 * (verts @ ax2) + p2) + 0.05 * np.sin(5.2 * (verts @ ax3) + p3)
    pos = (verts * bump[:, None] * scales[None, :]).astype(np.float32)
    pos[:, 1] = np.where(pos[:, 1] < 0.0, pos[:, 1] * 0.72, pos[:, 1])
    idx = faces.ravel().astype(np.uint32)
    nrm = np.zeros_like(pos, dtype=np.float64)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    np.add.at(nrm, faces[:, 0], fn); np.add.at(nrm, faces[:, 1], fn); np.add.at(nrm, faces[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    u = 0.5 + np.arctan2(verts[:, 2], verts[:, 0]) / (2.0 * math.pi)
    v = 0.5 - np.arcsin(np.clip(verts[:, 1], -1.0, 1.0)) / math.pi
    return MeshAsset(f"CreekCobble_v{variant}", pos, nrm, np.stack([u, v], axis=1).astype(np.float32), idx, material_index=material_index)


def _build_nurse_log_mesh(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, material_index: int, seed: int = 101) -> MeshAsset:
    """Watertight weathered fallen conifer nurse log embedded naturally along the bank contour."""
    n_rings, sides = 24, 22
    cols = sides + 1
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    tang = axis / max(length, 1e-6)
    side_v = np.cross(tang, np.array([0.0, 1.0, 0.0])); side_v /= np.linalg.norm(side_v)
    up_v = np.cross(side_v, tang); up_v /= np.linalg.norm(up_v)

    grid_p = np.zeros((n_rings, cols, 3), dtype=np.float64)
    grid_uv = np.zeros((n_rings, cols, 2), dtype=np.float64)
    for i in range(n_rings):
        t = i / (n_rings - 1)
        c = p0 * (1.0 - t) + p1 * t
        gy = float(eval_creekbank_height(np.array([c[0]], np.float32), np.array([c[2]], np.float32))[0])
        rad = r0 * (1.0 - t) + r1 * t
        c[1] = gy + rad * 0.50 + 0.02 * math.sin(math.pi * t)
        for j in range(cols):
            ang = 0.0 if j == sides else (2.0 * math.pi * j / sides)
            fur = 0.015 * math.sin(9.0 * ang + 2.4 * t * length) + 0.008 * math.cos(15.0 * ang - 3.0 * t * length)
            end_j = 1.0 - 0.16 * (t ** 6) * (0.5 + 0.5 * math.sin(5.0 * ang))
            grid_p[i, j] = c + (side_v * math.cos(ang) + up_v * math.sin(ang)) * ((rad + fur) * end_j)
            grid_uv[i, j] = [1.4 * (j / sides), (t * length) / 1.5]

    vp = grid_p.reshape(-1, 3)
    vuv = grid_uv.reshape(-1, 2)
    tris = []
    for i in range(n_rings - 1):
        for j in range(sides):
            a = i * cols + j; b = a + 1; c = (i + 1) * cols + j; d = c + 1
            tris.extend([(a, d, b), (a, c, d)])
    c0_i, c1_i = len(vp), len(vp) + 1
    vp = np.concatenate([vp, [grid_p[0, :sides].mean(axis=0), grid_p[-1, :sides].mean(axis=0)]], axis=0)
    vuv = np.concatenate([vuv, [[0.5, 0.0], [0.5, length / 1.5]]], axis=0)
    for j in range(sides):
        tris.append((c0_i, j, j + 1))
        br = (n_rings - 1) * cols
        tris.append((c1_i, br + j + 1, br + j))

    idx = np.asarray(tris, dtype=np.uint32).ravel()
    tm = idx.reshape(-1, 3)
    nrm = np.zeros_like(vp)
    fn = np.cross(vp[tm[:, 1]] - vp[tm[:, 0]], vp[tm[:, 2]] - vp[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn); np.add.at(nrm, tm[:, 1], fn); np.add.at(nrm, tm[:, 2], fn)
    for i in range(n_rings):
        s_avg = nrm[i * cols] + nrm[i * cols + sides]
        nrm[i * cols] = s_avg; nrm[i * cols + sides] = s_avg
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    return MeshAsset("FallenNurseLog", vp.astype(np.float32), nrm, vuv.astype(np.float32), idx, material_index=material_index)


def _build_deadwood_branch_mesh(variant: int, material_index: int, seed: int = 101) -> MeshAsset:
    """Watertight gnarled fallen weathered pine limb with tapered broken ends & bark ribs (ZERO smooth dowels!)."""
    rng = np.random.default_rng(seed + 1200 + variant * 73)
    b = _MeshBuilder()
    length = float(rng.uniform(0.68, 1.22))
    r0 = float(rng.uniform(0.022, 0.036))
    steps = 10
    pts = np.zeros((steps, 3), dtype=np.float64)
    rads = np.zeros(steps, dtype=np.float64)
    cur = np.array([-length * 0.5, 0.0, 0.0], dtype=np.float64)
    d = np.array([1.0, 0.0, float(rng.uniform(-0.18, 0.18))], dtype=np.float64)
    d /= np.linalg.norm(d)
    for k in range(steps):
        tk = k / (steps - 1)
        pts[k] = cur
        # Taper cleanly at BOTH broken ends so sticks merge naturally into duff (never blunt flat-cut dowels!)
        end_taper = math.sin(math.pi * (0.08 + 0.84 * tk)) ** 0.55
        knuckle = 1.0 + 0.20 * math.sin(5.0 * math.pi * tk + variant)
        rads[k] = max(0.005, r0 * (1.05 - 0.55 * tk) * end_taper * knuckle)
        d = d + np.array([0.0, float(rng.uniform(-0.04, 0.05)), float(rng.uniform(-0.28, 0.28))])
        d /= np.linalg.norm(d)
        cur = cur + d * (length / (steps - 1))
    # Flatten slightly vertically so fallen limbs hug the terrain contour cleanly
    pts[:, 1] *= 0.45
    _add_watertight_bark_tube(b, pts, rads, sides=8, tile_m=0.65, furrow_amp=0.0045)
    for fk in (3, 6):
        fd = np.array([0.62, float(rng.uniform(0.02, 0.16)), (1.0 if fk == 3 else -1.0) * float(rng.uniform(0.50, 0.85))])
        fd /= np.linalg.norm(fd)
        flen = float(rng.uniform(0.18, 0.36))
        fpts = np.array([pts[fk], pts[fk] + fd * flen * 0.5, pts[fk] + fd * flen])
        frads = np.array([rads[fk] * 0.72, rads[fk] * 0.45, 0.004])
        _add_watertight_bark_tube(b, fpts, frads, sides=6, tile_m=0.55, furrow_amp=0.002)
    return b.build(f"DeadwoodBranch_v{variant}", material_index=material_index)


def _build_fallen_pinecone_mesh(material_index: int, seed: int = 101) -> MeshAsset:
    """Watertight 3D sculpted fallen Sierra Ponderosa pinecone (~12cm ovoid with ridged scale tiers)."""
    n_rings, sides = 12, 10
    cols = sides + 1
    length = 0.125
    max_r = 0.044
    grid_p = np.zeros((n_rings, cols, 3), dtype=np.float64)
    grid_uv = np.zeros((n_rings, cols, 2), dtype=np.float64)
    for i in range(n_rings):
        t = i / (n_rings - 1)
        x = (t - 0.5) * length
        env = math.sin(math.pi * (0.04 + 0.92 * t)) ** 0.78 * (1.0 - 0.22 * t)
        for j in range(cols):
            ang = 0.0 if j == sides else (2.0 * math.pi * j / sides)
            # Spiral pinecone scale ridges (Fibonacci-like alternating scales!)
            scale_bump = 1.0 + 0.18 * math.sin(5.0 * ang + 16.0 * t) * math.cos(3.0 * ang - 12.0 * t)
            r = max(0.004, max_r * env * scale_bump)
            grid_p[i, j] = [x, r * math.sin(ang), r * math.cos(ang)]
            grid_uv[i, j] = [j / sides, t * 1.5]
    vp = grid_p.reshape(-1, 3)
    vuv = grid_uv.reshape(-1, 2)
    tris = []
    for i in range(n_rings - 1):
        for j in range(sides):
            a = i * cols + j; b = a + 1; c = (i + 1) * cols + j; d = c + 1
            tris.extend([(a, d, b), (a, c, d)])
    c0_i, c1_i = len(vp), len(vp) + 1
    vp = np.concatenate([vp, [[-length * 0.52, 0.0, 0.0], [length * 0.52, 0.0, 0.0]]], axis=0)
    vuv = np.concatenate([vuv, [[0.5, 0.0], [0.5, 1.5]]], axis=0)
    for j in range(sides):
        tris.append((c0_i, j, j + 1))
        br = (n_rings - 1) * cols
        tris.append((c1_i, br + j + 1, br + j))
    idx = np.asarray(tris, dtype=np.uint32).ravel()
    tm = idx.reshape(-1, 3)
    nrm = np.zeros_like(vp)
    fn = np.cross(vp[tm[:, 1]] - vp[tm[:, 0]], vp[tm[:, 2]] - vp[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn); np.add.at(nrm, tm[:, 1], fn); np.add.at(nrm, tm[:, 2], fn)
    for i in range(n_rings):
        s_avg = nrm[i * cols] + nrm[i * cols + sides]
        nrm[i * cols] = s_avg; nrm[i * cols + sides] = s_avg
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    return MeshAsset("FallenPonderosaCone", vp.astype(np.float32), nrm, vuv.astype(np.float32), idx, material_index=material_index)


def _build_creek_shrub_mesh(material_index: int, seed: int = 101, variant: int = 0) -> MeshAsset:
    """Lush wild multi-stemmed broadleaf Sierra Creek Dogwood shrub (15 varied curved 3D sprays using both atlas halves)."""
    rng = np.random.default_rng(seed + 987 + variant * 131)
    ps, ns, uvs, idxs = [], [], [], []
    v_off = 0
    n_branches = 15
    for b_i in range(n_branches):
        is_inner = b_i < 5
        yaw = (2.0 * math.pi * (b_i % 10) / (5.0 if is_inner else 10.0)) + float(rng.uniform(-0.42, 0.42))
        blen = float(rng.uniform(0.62, 0.96) if is_inner else rng.uniform(0.82, 1.44))
        bwid = blen * float(rng.uniform(0.58, 0.78))
        elev = float(rng.uniform(0.85, 1.28) if is_inner else rng.uniform(0.38, 0.92))
        droop = float(rng.uniform(0.45, 0.85) if is_inner else rng.uniform(0.62, 1.15))
        roll = float(rng.uniform(-0.55, 0.55))

        use_right = (b_i + variant) % 2 == 1
        u0, u1 = (0.51, 0.99) if use_right else (0.01, 0.49)

        dx, dz = math.cos(yaw), math.sin(yaw)
        sx, sz = -dz, dx
        cr, sr = math.cos(roll), math.sin(roll)
        ox_0, oz_0 = dx * float(rng.uniform(-0.04, 0.08)), dz * float(rng.uniform(-0.04, 0.08))

        n_seg = 5
        verts, f_uvs = [], []
        for s_i in range(n_seg + 1):
            t = s_i / n_seg
            rh = blen * (t * math.cos(elev * 0.72) + 0.16 * t * t)
            yh = -0.04 + blen * (t * math.sin(elev) - 0.44 * droop * (t ** 2.05))
            for u_c in (-1.0, 0.0, 1.0):
                loc_s = u_c * bwid * 0.5
                cup = abs(u_c) * 0.055 * bwid
                ox = ox_0 + dx * rh + sx * (loc_s * cr)
                oy = max(-0.05, yh + loc_s * sr + cup)
                oz = oz_0 + dz * rh + sz * (loc_s * cr)
                verts.append([ox, oy, oz])
                f_uvs.append([u0 + (u1 - u0) * (0.5 * u_c + 0.5), 0.99 - 0.98 * t])

        vp = np.asarray(verts, dtype=np.float32)
        tris = []
        for s_i in range(n_seg):
            r0, r1 = s_i * 3, (s_i + 1) * 3
            # Outward/upward CCW winding (fixes dark backface shading in clay audit!)
            tris.extend([r0, r1 + 1, r0 + 1, r0, r1, r1 + 1, r0 + 1, r1 + 2, r0 + 2, r0 + 1, r1 + 1, r1 + 2])
        ti = np.asarray(tris, dtype=np.uint32)
        nrm = vp.copy()
        nrm[:, 1] += 0.65
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        # Strictly align every triangle's geometric winding normal with outward vertex normal (dot(fn,vn) > 0 -> zero backface flip!)
        tm = ti.reshape(-1, 3)
        fn = np.cross(vp[tm[:, 1]] - vp[tm[:, 0]], vp[tm[:, 2]] - vp[tm[:, 0]])
        vn_avg = nrm[tm[:, 0]] + nrm[tm[:, 1]] + nrm[tm[:, 2]]
        flip = np.sum(fn * vn_avg, axis=1) < 0.0
        tm[flip, 1], tm[flip, 2] = tm[flip, 2].copy(), tm[flip, 1].copy()
        ti = tm.ravel()
        ps.append(vp); ns.append(nrm.astype(np.float32)); uvs.append(np.asarray(f_uvs, dtype=np.float32)); idxs.append(ti + np.uint32(v_off))
        v_off += len(vp)

    return MeshAsset(f"SierraCreekDogwoodShrub_v{variant}", np.concatenate(ps), np.concatenate(ns), np.concatenate(uvs), np.concatenate(idxs), material_index=material_index)


def _build_fern_rosette_mesh(material_index: int, seed: int = 101, variant: int = 0) -> MeshAsset:
    """Lush natural 26-frond Western Sword Fern rosette:
       - 6 drooping weathered golden-brown DEAD lower fronds resting on the forest duff skirt (right atlas half!)
       - 13 lush asymmetric arching outer living fronds with subtle lateral twist & S-bend (left atlas half!)
       - 7 upright unfurling inner crown fronds rising organically from the central rhizome pocket!"""
    rng = np.random.default_rng(seed + 901 + variant * 157)
    ps, ns, uvs, idxs = [], [], [], []
    v_off = 0
    v0, v1 = 0.99, 0.01

    specs: list[tuple[bool, float, float, float, float, float]] = []
    # Tier 0: 7 dead golden-russet lower skirt fronds resting visibly ON TOP of the pine duff under the green fronds
    for i in range(7):
        specs.append((
            True,
            (2.0 * math.pi * i / 7.0) + float(rng.uniform(-0.42, 0.42)),
            float(rng.uniform(0.54, 0.82)),
            float(rng.uniform(0.36, 0.56)),
            float(rng.uniform(0.92, 1.32)),
            float(rng.uniform(-0.28, 0.28)),
        ))
    # Tier 1: 13 lush arching outer living fronds (varied asymmetric heights & twists — zero star-coaster regularity!)
    for i in range(13):
        specs.append((
            False,
            (2.0 * math.pi * i / 13.0) + float(rng.uniform(-0.34, 0.34)),
            float(rng.uniform(0.56, 0.94)),
            float(rng.uniform(0.52, 0.92)),
            float(rng.uniform(0.84, 1.30)),
            float(rng.uniform(-0.32, 0.32)),
        ))
    # Tier 2: 9 fuller upright-arching inner crown fronds filling the center rhizome rosette organically!
    for i in range(9):
        specs.append((
            False,
            (2.0 * math.pi * i / 9.0) + float(rng.uniform(-0.36, 0.36)),
            float(rng.uniform(0.34, 0.62)),
            float(rng.uniform(0.76, 1.24)),
            float(rng.uniform(0.45, 0.82)),
            float(rng.uniform(-0.26, 0.26)),
        ))

    for is_dead, yaw, flen, elev0, droop, twist in specs:
        u0, u1 = (0.51, 0.99) if is_dead else (0.01, 0.49)
        fwid = flen * float(rng.uniform(0.36, 0.46))
        dx, dz = math.cos(yaw), math.sin(yaw)
        sx, sz = -dz, dx
        ox_0 = dx * float(rng.uniform(-0.02, 0.05)) + sx * float(rng.uniform(-0.03, 0.03))
        oz_0 = dz * float(rng.uniform(-0.02, 0.05)) + sz * float(rng.uniform(-0.03, 0.03))
        lat_bend = float(rng.uniform(-0.12, 0.12)) * flen

        n_seg = 6
        verts, f_uvs = [], []
        y_base = 0.012 if is_dead else -0.012
        for s_i in range(n_seg + 1):
            t = s_i / float(n_seg)
            rh = flen * (t * math.cos(elev0 * 0.64) + 0.18 * t * t)
            yh = y_base + flen * (t * math.sin(elev0) - 0.52 * droop * (t ** 2.15))
            sbend = lat_bend * (t * t)
            ct, st = math.cos(twist * t), math.sin(twist * t)
            for u_c in (-1.0, 0.0, 1.0):
                loc_s = u_c * fwid * 0.5
                cup = abs(u_c) * 0.030 * fwid
                verts.append([
                    ox_0 + dx * rh + sx * (sbend + loc_s * ct),
                    max(-0.025 if is_dead else -0.045, yh + loc_s * st + cup),
                    oz_0 + dz * rh + sz * (sbend + loc_s * ct),
                ])
                f_uvs.append([u0 + (u1 - u0) * (0.5 * u_c + 0.5), v0 + (v1 - v0) * t])
        vp = np.asarray(verts, dtype=np.float32)
        tris = []
        for s_i in range(n_seg):
            r0, r1 = s_i * 3, (s_i + 1) * 3
            tris.extend([r0, r0 + 1, r1 + 1, r0, r1 + 1, r1, r0 + 1, r0 + 2, r1 + 2, r0 + 1, r1 + 2, r1 + 1])
        ti = np.asarray(tris, dtype=np.uint32)
        gn = np.zeros_like(vp, dtype=np.float64)
        tm = ti.reshape(-1, 3)
        fn = np.cross(vp[tm[:, 1]] - vp[tm[:, 0]], vp[tm[:, 2]] - vp[tm[:, 0]])
        np.add.at(gn, tm[:, 0], fn); np.add.at(gn, tm[:, 1], fn); np.add.at(gn, tm[:, 2], fn)
        gn = np.where(gn[:, 1:2] < 0.0, -gn, gn)
        gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-8)
        nrm = gn * 0.65 + np.array([[0.0, 1.0, 0.0]]) * 0.35
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        # Strictly align every frond triangle winding with upward vertex normal (dot(fn,vn) > 0!)
        vn_avg = nrm[tm[:, 0]] + nrm[tm[:, 1]] + nrm[tm[:, 2]]
        flip = np.sum(fn * vn_avg, axis=1) < 0.0
        tm[flip, 1], tm[flip, 2] = tm[flip, 2].copy(), tm[flip, 1].copy()
        ti = tm.ravel()
        ps.append(vp); ns.append(nrm.astype(np.float32)); uvs.append(np.asarray(f_uvs, dtype=np.float32)); idxs.append(ti + np.uint32(v_off))
        v_off += len(vp)
    return MeshAsset(f"WesternSwordFernRosette_v{variant}", np.concatenate(ps), np.concatenate(ns), np.concatenate(uvs), np.concatenate(idxs), material_index=material_index)


def _build_sedge_tussock_mesh(material_index: int, seed: int = 101, variant: int = 0) -> MeshAsset:
    """6-spray wild drooping Sierra Creekbank Sedge/Bunchgrass clump (uses both atlas halves with natural flare!)."""
    rng = np.random.default_rng(seed + 955 + variant * 109)
    ps, ns, uvs, idxs = [], [], [], []
    v_off = 0
    v0, v1 = 0.99, 0.01
    for c_i in range(6):
        use_right = (c_i + variant) % 2 == 1
        u0, u1 = (0.51, 0.99) if use_right else (0.01, 0.49)
        yaw = c_i * (math.pi / 3.0) + float(rng.uniform(-0.32, 0.32))
        dx, dz = math.cos(yaw), math.sin(yaw)
        nx, nz = -dz, dx
        off_r = float(rng.uniform(0.0, 0.09))
        ox_0, oz_0 = nx * off_r, nz * off_r
        w = float(rng.uniform(0.46, 0.68))
        h = float(rng.uniform(0.42, 0.68))
        lean = float(rng.uniform(0.06, 0.20)) * (1.0 if c_i % 2 == 0 else -1.0)
        verts, f_uvs = [], []
        for s_i in range(5):
            t = s_i / 4.0
            for u_c in (-1.0, 0.0, 1.0):
                flare = 1.0 + 0.22 * (t ** 1.4)
                bend = (t * t) * lean + (1.0 - abs(u_c)) * 0.055 * t
                verts.append([ox_0 + dx * (u_c * w * 0.5 * flare) + nx * bend, t * h - 0.035 - 0.05 * (t ** 2.4), oz_0 + dz * (u_c * w * 0.5 * flare) + nz * bend])
                f_uvs.append([u0 + (u1 - u0) * (0.5 * u_c + 0.5), v0 + (v1 - v0) * t])
        vp = np.asarray(verts, dtype=np.float32)
        tris = []
        for s_i in range(4):
            r0, r1 = s_i * 3, (s_i + 1) * 3
            tris.extend([r0, r1 + 1, r0 + 1, r0, r1, r1 + 1, r0 + 1, r1 + 2, r0 + 2, r0 + 1, r1 + 1, r1 + 2])
        ti = np.asarray(tris, dtype=np.uint32)
        nrm = vp.copy(); nrm[:, 1] += 0.50
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
        tm = ti.reshape(-1, 3)
        fn = np.cross(vp[tm[:, 1]] - vp[tm[:, 0]], vp[tm[:, 2]] - vp[tm[:, 0]])
        vn_avg = nrm[tm[:, 0]] + nrm[tm[:, 1]] + nrm[tm[:, 2]]
        flip = np.sum(fn * vn_avg, axis=1) < 0.0
        tm[flip, 1], tm[flip, 2] = tm[flip, 2].copy(), tm[flip, 1].copy()
        ti = tm.ravel()
        ps.append(vp); ns.append(nrm.astype(np.float32)); uvs.append(np.asarray(f_uvs, dtype=np.float32)); idxs.append(ti + np.uint32(v_off))
        v_off += len(vp)
    return MeshAsset(f"SierraSedgeTussock_v{variant}", np.concatenate(ps), np.concatenate(ns), np.concatenate(uvs), np.concatenate(idxs), material_index=material_index)


def synthesize_gate1_creekbank_patch(
    out_dir: Path,
    boulder_glb: Path,
    cliff_glb: Path,
    pine_glb: Path,
    stone_glbs: list[Path] | None = None,
    seed: int = 101,
    tile_res: int = 1024,
    atlas_res: int = 2048,
    reuse_bake: bool = False,
    reuse_vdb_tree: bool = False,
) -> CreekbankPatchResult:
    """Assemble the rebuilt enclosed Sierra Granite Creek Canyon with VDB-grown hero pine & forest-patina rocks."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1A. Synthesize/load ALL 8 Coherent Pure-Code GPU Toroidal Ground/Rock/Bark Materials (MatSynth standard!)
    #     Replaces ALL legacy low-poly Blender sticker tiles (pine_duff, wet_cobble, granite_gravel) with 2K GPU maps!
    synth_dir = out_dir.parent / "gate1_matsynth_suite"
    mat_packs = synthesize_sierra_material_suite(
        synth_dir, hero_res=2048, ground_res=tile_res, seed=seed, reuse=True,
    )
    # 1B. Synthesize/load ALL 4 Pure-Code GPU 2K Photoreal Botanical Atlases (BotSynth standard — ZERO clip-art!)
    bot_dir = out_dir.parent / "gate1_botsynth_suite"
    bot_packs = synthesize_sierra_botanical_suite(
        bot_dir, atlas_res=atlas_res, seed=seed, reuse=True,
    )
    bake_wall_s = 0.0

    # 2. Pack Ground, Rock, Bark & Botanical Materials with CLEAN names (ZERO 'pine'/'moss'/'bark'/'wood'
    #    substrings on opaque solids -> prevents cybrvybe-engine's gltf_loader foliage/procedural fallback!).
    #    World-space triplanar layer materials share exact 1:1 metric alignment across terrain, rocks & roots!
    mat_bryophyte = pack_to_pbr_spec(
        mat_packs["sierra_bryophyte_moss"], "Terrain_BryophyteMat",
        normal_scale=1.22, ao_strength=0.90, pom_depth=0.018,
        extra={"triplanar": True, "triplanarScale": 1.45, "triplanarSharpness": 4.5, "stochasticTile": True},
    )
    mat_humus = pack_to_pbr_spec(
        mat_packs["forest_humus_cavity"], "Forest_HumusCavity",
        normal_scale=1.12, ao_strength=0.90, pom_depth=0.015,
        extra={"triplanar": True, "triplanarScale": 1.30, "triplanarSharpness": 4.5, "stochasticTile": True},
    )
    mat_wet_granite = pack_to_pbr_spec(
        mat_packs["sierra_wet_granite"], "Granodiorite_WetStream",
        normal_scale=1.18, ao_strength=0.92, pom_depth=0.014,
        extra={"triplanar": True, "triplanarScale": 1.15, "triplanarSharpness": 6.0, "stochasticTile": True},
    )
    mat_wet_cob = pack_to_pbr_spec(
        mat_packs["sierra_wet_streambed"], "Terrain_WetStreamBed",
        normal_scale=1.20, ao_strength=0.90, pom_depth=0.022,
        extra={"stochasticTile": True},
    )
    mat_dry_grv = pack_to_pbr_spec(
        mat_packs["sierra_granite_scree"], "Terrain_GraniteScree",
        normal_scale=1.18, ao_strength=0.88, pom_depth=0.018,
        extra={"stochasticTile": True},
    )
    # World-space triplanar 2K GPU curved pine-needle duff shared 1:1 across terrain, rock bases & VDB root skirt!
    mat_duff_triplanar = pack_to_pbr_spec(
        mat_packs["sierra_pine_duff"], "Soil_ForestDuffTriplanar",
        normal_scale=1.14, ao_strength=0.90, pom_depth=0.018,
        extra={"triplanar": True, "triplanarScale": 1.05, "triplanarSharpness": 4.5, "stochasticTile": True},
    )
    # Base 4-Layer Height-Lerp Creekbank Floor (100% GPU MatSynth: Pine Duff + Bryophyte + Granite Scree + Wet Streambed!)
    mat_duff_terrain = pack_to_pbr_spec(
        mat_packs["sierra_pine_duff"],
        "Terrain_CreekbankFloor",
        normal_scale=1.16,
        ao_strength=0.90,
        pom_depth=0.022,
        extra={
            "stochasticTile": True,
            "vcolMasks": True,
            "heightBlend": True,
            "heightBlendContrast": 0.88,
            "layerTopMaterial": "Terrain_BryophyteMat",
            "layerCavityMaterial": "Terrain_GraniteScree",
            "layerMacroMaterial": "Terrain_WetStreamBed",
            "topSlopeMin": 0.62,
            "topSlopeMax": 0.90,
            "cavityStrength": 0.78,
            "macroBreakup": False,
            "macroBreakupStrength": 0.98,
            "layerMacroScale": 0.24,
        },
    )

    pk_fern = bot_packs["sword_fern_atlas"]
    pk_sedge = bot_packs["sierra_sedge_atlas"]
    pk_shrub = bot_packs["creek_dogwood_atlas"]
    pk_bough = bot_packs["ponderosa_bough_atlas"]

    mat_fern = PBRMaterialSpec(
        name="WesternSwordFern_Fronds",
        base_color_png=pk_fern.albedo_rgba_png, normal_png=pk_fern.normal_png, orm_png=pk_fern.orm_png,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        normal_scale=1.18, ao_strength=0.84,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.36},
    )
    mat_sedge = PBRMaterialSpec(
        name="SierraSedge_Blades",
        base_color_png=pk_sedge.albedo_rgba_png, normal_png=pk_sedge.normal_png, orm_png=pk_sedge.orm_png,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        normal_scale=1.05, ao_strength=0.86,
        alpha_mode="MASK", alpha_cutoff=0.38, double_sided=True,
        cybr_surface={"thinTranslucency": 0.24},
    )
    mat_shrub = PBRMaterialSpec(
        name="SierraCreek_DogwoodFoliage",
        base_color_png=pk_shrub.albedo_rgba_png, normal_png=pk_shrub.normal_png, orm_png=pk_shrub.orm_png,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        normal_scale=1.15, ao_strength=0.84,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.38},
    )
    mat_water = PBRMaterialSpec(
        name="SierraCreek_SnowmeltWater",
        normal_png=_make_water_riffle_normal_png(512, seed=seed + 44),
        base_color_factor=(0.94, 0.98, 0.97, 1.0),
        roughness_factor=0.028, metallic_factor=0.0, normal_scale=0.34,
        transmission=0.97, ior=1.333,
        attenuation_color=(0.70, 0.88, 0.82), attenuation_distance=2.4,
        double_sided=True,
    )

    # Coherent Triplanar Forest Granodiorite Materials (ZERO UV stretching, ZERO cage ray-miss streaks,
    # 4-layer GPU Height-Lerp ground-duff/wet-waterline/bryophyte environmental seam fusion!)
    mat_slab_triplanar = pack_to_pbr_spec(
        mat_packs["sierra_granodiorite_forest"], "Granodiorite_HillsideSlab",
        normal_scale=1.18, ao_strength=0.92, pom_depth=0.020,
        extra={
            "triplanar": True, "triplanarScale": 0.72, "triplanarSharpness": 6.5, "stochasticTile": True,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.86,
            "layerMacroMaterial": "Soil_ForestDuffTriplanar",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.52, "topSlopeMax": 0.88,
            "cavityStrength": 0.55, "macroBreakupStrength": 0.96, "layerMacroScale": 0.35,
        },
    )
    mat_boulder_triplanar = pack_to_pbr_spec(
        mat_packs["sierra_granodiorite_forest"], "Granodiorite_CreekBoulder",
        normal_scale=1.22, ao_strength=0.92, pom_depth=0.018,
        extra={
            "triplanar": True, "triplanarScale": 0.82, "triplanarSharpness": 6.5, "stochasticTile": True,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.84,
            "layerMacroMaterial": "Granodiorite_WetStream",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.58, "topSlopeMax": 0.92,
            "cavityStrength": 0.48, "macroBreakupStrength": 0.98, "layerMacroScale": 0.45,
        },
    )
    # Coherent 2K GPU Bold Old-Growth Ponderosa Rhytidome Bark using CRISP FLOW-ALIGNED METRIC UVs
    # (triplanar=False, stochasticTile=False -> ZERO 9-way ghosted blur, ZERO sideways root projection!
    # Full 3.8cm Steep POM + 6-step directional sun self-shadowing! Ground-fusion moss/humus/duff overlays
    # retain independent world-space triplanar=True for exact 1:1 forest-floor alignment!)
    mat_hero_rhytidome = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "SierraConifer_Rhytidome",
        normal_scale=1.38, ao_strength=0.94, pom_depth=0.038,
        base_color_factor=(0.94, 0.94, 0.96, 1.0),
        extra={
            "triplanar": False, "stochasticTile": False,
            "detailScale": 5.5, "detailNormalStrength": 0.46,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.84,
            "layerMacroMaterial": "Soil_ForestDuffTriplanar",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.22, "topSlopeMax": 0.72,
            "cavityStrength": 0.62, "macroBreakupStrength": 0.96, "layerMacroScale": 0.42,
        },
    )
    mat_hero_rhytidome.detail_normal_png = _make_bark_detail_normal_png(512, seed=seed + 37)
    mat_nurse_log = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "FallenConifer_NurseLog",
        normal_scale=1.24, ao_strength=0.92, pom_depth=0.022,
        base_color_factor=(0.78, 0.76, 0.72, 1.0),
        extra={
            "triplanar": True, "triplanarScale": 1.10, "triplanarSharpness": 5.0, "stochasticTile": True,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.86,
            "layerMacroMaterial": "Soil_ForestDuffTriplanar",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.48, "topSlopeMax": 0.84,
            "cavityStrength": 0.52, "macroBreakupStrength": 0.96, "layerMacroScale": 0.45,
        },
    )
    mat_deadwood = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "WeatheredDrift_Limb",
        normal_scale=1.20, ao_strength=0.90, pom_depth=0.012,
        base_color_factor=(0.62, 0.60, 0.58, 1.0),
        extra={"triplanar": True, "triplanarScale": 1.65, "stochasticTile": True},
    )
    mat_pinecone = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "FallenConifer_SeedCone",
        normal_scale=1.25, ao_strength=0.92, pom_depth=0.008,
        base_color_factor=(0.82, 0.64, 0.46, 1.0),
        extra={"stochasticTile": True},
    )

    materials: list[PBRMaterialSpec] = [
        mat_duff_terrain,      # 0
        mat_bryophyte,         # 1
        mat_wet_cob,           # 2
        mat_dry_grv,           # 3
        mat_fern,              # 4
        mat_sedge,             # 5
        mat_water,             # 6
        mat_shrub,             # 7
        mat_duff_triplanar,    # 8
        mat_humus,             # 9
        mat_wet_granite,       # 10
        mat_slab_triplanar,    # 11
        mat_boulder_triplanar, # 12
        mat_nurse_log,         # 13
        mat_deadwood,          # 14
        mat_pinecone,          # 15
    ]
    mat_boulder_idx = 12
    mat_slab_idx = 11
    mat_nurse_log_idx = 13
    mat_deadwood_idx = 14
    mat_pinecone_idx = 15
    mat_wet_stone_idx = 10
    meshes: list[MeshAsset] = []
    instances: list[MeshInstance] = []

    def _base_ground_y(x: float, z: float) -> float:
        return float(eval_creekbank_height(np.array([x], np.float32), np.array([z], np.float32))[0])

    # 3A. Load Sculpted OpenVDB Granite Geometry Kits & Wire GPU-Synthesized 2K Ponderosa Bough Needles!
    boulder_meshes_src, _ = load_glb_kit(boulder_glb)
    slab_meshes_src, _ = load_glb_kit(cliff_glb)
    pine_ndl_mat = PBRMaterialSpec(
        name="SierraConifer_Needles",
        base_color_png=pk_bough.albedo_rgba_png,
        normal_png=pk_bough.normal_png,
        orm_png=pk_bough.orm_png,
        base_color_factor=(1.08, 1.12, 1.00, 1.0),
        normal_scale=1.14,
        ao_strength=0.68,
        alpha_mode="MASK",
        alpha_cutoff=0.38,
        double_sided=True,
        cybr_surface={"thinTranslucency": 0.56},
    )

    # 3B. SINGLE-PIECE 56K OPENVDB-SCULPTED HERO PONDEROSA PINE (sculpted first so its exact 17 3D root splines
    #     PHYSICALLY HEAVE & UPLIFT the surrounding terrain mesh, moss cushions & pried-up rocks!)
    px, pz = -2.05, -0.85
    py = _base_ground_y(px, pz)
    pine_yaw = 0.35
    vdb_trunk, up_wood, hero_ndl, vdb_bark_mat, crown_bark_mat, vdb_m = build_vdb_trunk_and_crown_pine(
        out_dir=out_dir / "hero_vdb_pine",
        needle_material=pine_ndl_mat,
        seed=seed,
        height_m=18.2,
        dbh_m=0.86,
        trunk_vdb_h=6.6,
        bake_res=2048,
        tile_res=1024,
        terrain_fn=_base_ground_y,
        world_origin_xz=(px, pz),
        base_y=py,
        yaw_rad=pine_yaw,
        base_lean_xz=(0.38, 0.14),
        reuse_bake=reuse_vdb_tree,
        coherent_bark_mat=mat_hero_rhytidome,
    )
    mat_vdb_bark_idx = len(materials); materials.append(vdb_bark_mat)
    mat_crown_bark_idx = len(materials); materials.append(crown_bark_mat)
    mat_pine_ndl_idx = len(materials); materials.append(pine_ndl_mat)

    # Transform exact exported 3D root splines from local tree space -> world space for true physical terrain heave!
    hero_q = _quat_from_euler_yxz(pine_yaw)
    R_hero = _rot_mat_from_quat_xyzw(hero_q)
    root_segs_world: list[tuple[float, float, float, float, float, float]] = []
    for sp in vdb_m.get("root_splines_yup", []):
        if len(sp) < 2:
            continue
        pts_l = np.array([[p[0], p[1], p[2]] for p in sp], dtype=np.float64)
        rads_l = np.array([p[3] for p in sp], dtype=np.float64)
        pts_w = pts_l @ R_hero.T + np.array([px, py, pz], dtype=np.float64)
        n_s = len(pts_w) - 1
        for k in range(n_s):
            root_segs_world.append((
                float(pts_w[k, 0]), float(pts_w[k, 2]),
                float(pts_w[k + 1, 0]), float(pts_w[k + 1, 2]),
                float(0.5 * (rads_l[k] + rads_l[k + 1])),
                float((k + 0.5) / max(1, n_s)),
            ))

    # Radial 5-flute root-heave earth mounds under all visible foreground/midground surrounding pines too!
    bg_tree_mounds = [
        (-5.40,  1.25, 1.15, 0.22), (-7.80, -3.60, 1.25, 0.24), (-4.60, -8.80, 1.30, 0.24),
        ( 5.65, -3.50, 1.20, 0.22), (-4.60,  6.60, 1.25, 0.24), (-8.40,  7.80, 1.30, 0.24),
        (-3.80, 11.40, 1.25, 0.22), (-5.80,  9.20, 0.95, 0.18), (-7.20,  0.20, 0.95, 0.18),
    ]

    def _eval_heaved_terrain(x_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        by = eval_creekbank_height(x_arr, z_arr)
        hy, _ = _compute_root_heave_offset(x_arr, z_arr, root_segs_world=root_segs_world, tree_mounds=bg_tree_mounds)
        return (by + hy).astype(np.float32)

    def _ground_y(x: float, z: float) -> float:
        return float(_eval_heaved_terrain(np.array([x], np.float32), np.array([z], np.float32))[0])

    def _eval_heaved_normal(x: float, z: float, eps: float = 0.10) -> np.ndarray:
        xs = np.array([x - eps, x + eps, x, x], dtype=np.float32)
        zs = np.array([z, z, z - eps, z + eps], dtype=np.float32)
        hs = _eval_heaved_terrain(xs, zs)
        n = np.array([-(float(hs[1] - hs[0]) / (2.0 * eps)), 1.0, -(float(hs[3] - hs[2]) / (2.0 * eps))], dtype=np.float64)
        return n / max(float(np.linalg.norm(n)), 1e-6)

    # Recompute hero VDB trunk+roots ground-fusion vcolMasks against the EXACT UPLIFTED TERRAIN HEIGHT (vectorized!)
    vdb_trunk.colors = _build_tree_ground_fusion_vcol(
        vdb_trunk.positions, vdb_trunk.normals,
        terrain_vec_fn=_eval_heaved_terrain, world_origin_xz=(px, pz), base_y=py, yaw_rad=pine_yaw,
    )
    vdb_trunk.material_index = mat_vdb_bark_idx; vdb_trunk.translation = (px, py, pz); vdb_trunk.rotation = hero_q
    up_wood.material_index = mat_crown_bark_idx; up_wood.translation = (px, py, pz); up_wood.rotation = hero_q
    hero_ndl.material_index = mat_pine_ndl_idx;  hero_ndl.translation = (px, py, pz); hero_ndl.rotation = hero_q

    # 3C. 44m x 44m Concentrated-Foreground Heaved Canyon Terrain (~5cm mesh spacing around hero roots!) & Creek Water
    meshes.append(_build_creekbank_terrain_mesh(
        size_m=44.0, grid_n=260, tile_m=0.95, material_index=0,
        root_segs_world=root_segs_world, tree_mounds=bg_tree_mounds,
    ))
    meshes.append(_build_water_surface_mesh(size_m=44.0, material_index=6))
    meshes.extend([vdb_trunk, up_wood, hero_ndl])

    # 4B. 38 HARDWARE-INSTANCED SURROUNDING CANYON & RIDGE CONIFERS (4 unique gnarled archetypes: 2 tall mature
    #     old-growth pines + 2 bushy mid-story saplings -> builds in ~5s, tiny VRAM BLAS, dense mountain forest!)
    arch_specs = [
        ("MaturePineArch_A", 18.2, 0.74, ( 0.24,  0.14), seed + 201),
        ("MaturePineArch_B", 16.4, 0.66, (-0.22,  0.16), seed + 205),
        ("MidSaplingArch_A",  8.2, 0.31, ( 0.14,  0.10), seed + 210),
        ("MidSaplingArch_B",  7.0, 0.27, (-0.16,  0.08), seed + 213),
    ]
    tree_arch_ids: list[tuple[int, int]] = []
    for aname, ah, adbh, aln, aseed in arch_specs:
        aw, an, _ = _build_old_growth_ponderosa_geometry(
            seed=aseed, height_m=ah, dbh_m=adbh,
            terrain_fn=None, world_origin_xz=(0.0, 0.0), base_y=0.0, yaw_rad=0.0, base_lean_xz=aln,
        )
        aw.name = f"{aname}_Wood"; aw.material_index = mat_vdb_bark_idx
        aw.colors = _build_tree_ground_fusion_vcol(
            aw.positions, aw.normals, terrain_fn=None, world_origin_xz=(0.0, 0.0), base_y=0.0, yaw_rad=0.0,
        )
        aw.translation = (0.0, -50.0, 0.0); aw.scale = (0.001, 0.001, 0.001)
        an.name = f"{aname}_Needles"; an.material_index = mat_pine_ndl_idx
        an.translation = (0.0, -50.0, 0.0); an.scale = (0.001, 0.001, 0.001)
        wi = len(meshes); meshes.append(aw)
        ni = len(meshes); meshes.append(an)
        tree_arch_ids.append((wi, ni))

    # (name, x, z, arch_idx, scale_xz, scale_y, yaw, tilt_x, tilt_z)
    canyon_tree_insts = [
        ("CanyonPine_LeftMid",   -5.40,   1.25, 1, 0.84, 0.84,  1.65,  0.04, -0.02),
        ("CanyonPine_LeftBack",  -7.80,  -3.60, 0, 0.96, 0.96, -0.85,  0.05,  0.03),
        ("CanyonPine_UpstreamL", -4.60,  -8.80, 0, 1.04, 1.05,  2.40,  0.03,  0.04),
        ("CanyonPine_BendCtr",   -1.80, -13.50, 1, 1.08, 1.08,  0.55,  0.02,  0.03),
        ("CanyonPine_BendR",      2.40, -11.20, 1, 1.00, 1.00, -1.90, -0.05,  0.02),
        ("CanyonPine_FarBank1",   5.65,  -3.50, 1, 0.96, 0.96, -1.15, -0.06,  0.02),
        ("CanyonPine_FarBank2",   8.20,   1.80, 0, 1.02, 1.03,  0.90, -0.05, -0.02),
        ("CanyonPine_SunCanopy",  1.90,  11.60, 0, 0.96, 0.96, -0.65, -0.03, -0.04),
        ("CanyonPine_FarRidge",   7.40,  -8.60, 0, 1.10, 1.12,  2.10, -0.04,  0.03),
        ("CanyonPine_LeftRidge", -10.50,  2.20, 0, 1.04, 1.05, -2.50,  0.05, -0.02),
        ("MidConifer_Bend1",     -0.20,  -9.80, 2, 0.92, 0.90,  1.15,  0.03,  0.02),
        ("MidConifer_Bend2",      2.95,  -7.80, 3, 0.96, 0.95, -2.20, -0.04,  0.03),
        ("MidConifer_LeftHill",  -7.20,   0.20, 2, 0.96, 0.96,  0.40,  0.04, -0.01),
        ("MidConifer_RightHill",  6.80,  -0.60, 3, 1.02, 1.02, -0.80, -0.04,  0.02),
        ("CanyonPine_DownL1",    -4.60,   6.60, 1, 1.02, 1.03,  0.75,  0.04, -0.03),
        ("CanyonPine_DownL2",    -8.40,   7.80, 0, 1.06, 1.07, -1.25,  0.05, -0.02),
        ("CanyonPine_DownL3",    -3.80,  11.40, 1, 1.08, 1.10,  2.15,  0.03, -0.03),
        ("CanyonPine_DownL4",    -9.80,  12.20, 0, 1.10, 1.10, -0.45,  0.05, -0.02),
        ("MidConifer_DownL1",    -5.80,   9.20, 2, 1.04, 1.04,  1.45,  0.03, -0.02),
        ("MidConifer_DownL2",   -11.50,   5.80, 3, 1.24, 1.28, -1.90,  0.04, -0.02),
        # Dense deep-forest backdrop clothing EVERY visible hillside ridge in Shots 1 & 2 (ZERO bare Play-Doh slopes!)
        ("RidgePine_Left1",     -12.40,  -6.50, 0, 1.14, 1.15,  1.10,  0.05,  0.02),
        ("RidgePine_Left2",     -14.20,  -1.50, 1, 1.16, 1.18, -0.60,  0.05, -0.02),
        ("RidgePine_Left3",     -10.20, -10.80, 0, 1.12, 1.12,  2.20,  0.04,  0.03),
        ("RidgePine_Left4",     -15.80,  -9.20, 1, 1.20, 1.22, -1.75,  0.05,  0.03),
        ("RidgePine_Left5",     -16.50,  -4.20, 0, 1.18, 1.20,  0.45,  0.06,  0.00),
        ("RidgeSapling_Left1",  -11.40,  -3.20, 2, 1.10, 1.10,  0.35,  0.04,  0.01),
        ("RidgeSapling_Left2",   -8.90,  -6.80, 3, 1.08, 1.08, -1.45,  0.04,  0.02),
        ("RidgeSapling_Left3",  -13.20,   2.80, 2, 1.18, 1.16,  1.85,  0.05, -0.02),
        ("RidgeSapling_Left4",  -14.50,  -6.00, 3, 1.22, 1.25,  2.65,  0.05,  0.02),
        ("RidgeSapling_Left5",  -12.80,  -9.80, 2, 1.15, 1.18, -0.95,  0.04,  0.03),
        ("RidgePine_Right1",     11.50,  -6.20, 0, 1.14, 1.16, -1.30, -0.05,  0.03),
        ("RidgePine_Right2",     13.40,  -2.40, 1, 1.18, 1.18,  0.85, -0.05,  0.01),
        ("RidgeSapling_Right1",   9.80,  -3.50, 3, 1.14, 1.15,  0.75, -0.04,  0.02),
        ("RidgeSapling_Right2",  11.80,  -9.40, 2, 1.18, 1.20, -2.15, -0.04,  0.03),
        ("RidgePine_BackCtr1",   -6.20, -15.50, 0, 1.16, 1.18,  1.35,  0.03,  0.03),
        ("RidgePine_BackCtr2",    1.20, -16.20, 1, 1.18, 1.20, -0.80, -0.02,  0.03),
        ("RidgePine_DownFar1",   -7.50,  15.20, 0, 1.12, 1.12,  0.90,  0.04, -0.03),
        ("RidgeSapling_DownF1",  -5.40,  13.80, 2, 1.06, 1.08, -2.10,  0.03, -0.03),
        # Close far-left downstream bank visible in Shot 2 (Opposite Shore)!
        ("RidgePine_DownFar2",   -3.40,  15.80, 1, 1.14, 1.16, -1.15,  0.03, -0.03),
        ("RidgePine_DownFar3",  -11.80,  14.60, 0, 1.18, 1.20,  1.65,  0.05, -0.02),
        ("RidgeSapling_DownF2",  -8.60,  11.60, 3, 1.16, 1.18,  0.45,  0.04, -0.02),
        ("RidgeSapling_DownF3",  -2.20,  12.60, 2, 1.08, 1.10, -1.85,  0.03, -0.03),
    ]
    for cname, cx_t, cz_t, ai, sxz, sy, cyaw, tx, tz in canyon_tree_insts:
        # Plant at -0.26m onto the heaved 5-flute root-mound earth -> steep buttress roots grip slopes cleanly with zero exposed spikes!
        cy_t = _ground_y(cx_t, cz_t) - 0.26
        wi, ni = tree_arch_ids[ai]
        tq = _quat_from_euler_yxz(cyaw, tx, tz)
        tscl = (sxz, sy, sxz)
        instances.append(MeshInstance(f"{cname}_Wood", wi, translation=(cx_t, cy_t, cz_t), rotation=tq, scale=tscl))
        instances.append(MeshInstance(f"{cname}_Needles", ni, translation=(cx_t, cy_t, cz_t), rotation=tq, scale=tscl))

    # 4C. LOW SPRAWLING TRIPLANAR GRANODIORITE BEDROCK SLABS (embedded obliquely + forest duff creeping up base!)
    slab_src = slab_meshes_src[0]
    slab_placements = [
        ("BedrockSlab_LeftBank",  -4.80, -4.40, -0.74, -0.42,  0.16, -0.18, (1.05, 0.95, 1.02)),
        ("BedrockSlab_Bend",      -0.85, -7.85, -0.82, -1.35,  0.14,  0.16, (1.12, 1.00, 1.08)),
        ("BedrockSlab_RightWall",  6.40, -5.20, -0.80,  2.15, -0.14,  0.20, (0.98, 0.90, 0.96)),
        ("BedrockSlab_LeftRidge", -10.8, -5.20, -0.85,  0.65,  0.12, -0.14, (1.28, 1.15, 1.22)),
    ]
    for sname, sx_p, sz_p, bury, syaw, spit, srol, sscl in slab_placements:
        meshes.append(_place_weathered_rock_mesh(
            slab_src, sname, mat_slab_idx,
            translation=(sx_p, _ground_y(sx_p, sz_p) + bury, sz_p),
            rotation_xyzw=_quat_from_euler_yxz(syaw, spit, srol),
            scale=sscl,
            terrain_fn=_eval_heaved_terrain,
            is_creek_boulder=False,
        ))

    # 4D. DEEPLY EMBEDDED TRIPLANAR GRANODIORITE BOULDERS (hillside boulder tucked cleanly into root cradle!)
    boulder_src = boulder_meshes_src[0]
    boulder_placements = [
        ("Boulder_CreekMid",     1.58,  0.42, -0.38, -0.45,  0.10, -0.12, (0.94, 0.90, 0.94), True),
        ("Boulder_RootHug",     -0.44, -1.28, -0.46,  2.18,  0.14, -0.10, (0.72, 0.68, 0.76), False),
        ("Boulder_BankToe",      0.42,  2.10, -0.56,  1.45, -0.12,  0.16, (0.64, 0.56, 0.66), True),
        ("Boulder_FarBank",      4.35, -1.35, -0.72, -2.08,  0.12,  0.14, (1.12, 0.95, 1.08), True),
        ("Boulder_Upstream",     0.85, -4.10, -0.46, -1.15, -0.10,  0.08, (0.96, 0.84, 0.98), True),
    ]
    for bname, bx, bz, bury, byaw, bpit, brol, bscl, is_crk in boulder_placements:
        meshes.append(_place_weathered_rock_mesh(
            boulder_src, bname, mat_boulder_idx if is_crk else mat_slab_idx,
            translation=(bx, _ground_y(bx, bz) + bury, bz),
            rotation_xyzw=_quat_from_euler_yxz(byaw, bpit, brol),
            scale=bscl,
            terrain_fn=_eval_heaved_terrain,
            is_creek_boulder=is_crk,
        ))

    # 5. Mossy Fallen Ponderosa Nurse Log (2K MatSynth Rhytidome + forest duff burying lower flank + bryophyte top!)
    nurse_log = _build_nurse_log_mesh(
        np.array([-2.85, 0.0, 1.35], dtype=np.float64),
        np.array([ 0.25, 0.0, 1.92], dtype=np.float64),
        r0=0.22, r1=0.14, material_index=mat_nurse_log_idx, seed=seed,
    )
    nl_gy = _eval_heaved_terrain(nurse_log.positions[:, 0], nurse_log.positions[:, 2])
    nl_h = nurse_log.positions[:, 1] - nl_gy
    nl_r = np.clip((0.22 - nl_h) / 0.20, 0.0, 1.0).astype(np.float32)
    nl_g = (np.clip((nurse_log.normals[:, 1] - 0.35) / 0.45, 0.0, 1.0) * 0.92).astype(np.float32)
    nl_b = np.clip((0.16 - nl_h) / 0.16, 0.0, 1.0).astype(np.float32)
    nurse_log.colors = np.stack([nl_r, nl_g, nl_b, np.ones_like(nl_r)], axis=1)
    nurse_open = count_open_boundary_edges(nurse_log.positions, nurse_log.indices)
    meshes.append(nurse_log)

    # 6. Sculpted Faceted Wet Stream Stones (world-space triplanar Granodiorite_WetStream -> zero seams, unique grain!)
    stone_ids: list[int] = []
    if stone_glbs:
        for vi, s_glb in enumerate(stone_glbs):
            sm_list, _ = load_glb_kit(s_glb)
            sm = sm_list[0]
            sm.name = f"FacetedCreekStone_v{vi}"
            sm.material_index = mat_wet_stone_idx
            sm.translation = (0.0, -50.0, 0.0); sm.scale = (0.001, 0.001, 0.001)
            stone_ids.append(len(meshes)); meshes.append(sm)
    else:
        for vi in range(3):
            cm = _build_tumbled_cobble_mesh(vi, material_index=mat_wet_stone_idx, seed=seed + 10)
            cm.translation = (0.0, -50.0, 0.0); cm.scale = (0.001, 0.001, 0.001)
            stone_ids.append(len(meshes)); meshes.append(cm)

    # Dry hillside scree stone archetype (shares Granodiorite_HillsideSlab triplanar mineral grain!)
    dry_scree_ids: list[int] = []
    if stone_glbs:
        for vi, s_glb in enumerate(stone_glbs[:2]):
            sm_list, _ = load_glb_kit(s_glb)
            sm = sm_list[0]
            sm.name = f"DryScreeStone_v{vi}"
            sm.material_index = mat_slab_idx
            sm.colors = np.tile(np.array([[0.35, 0.45, 0.65, 1.0]], dtype=np.float32), (len(sm.positions), 1))
            sm.translation = (0.0, -50.0, 0.0); sm.scale = (0.001, 0.001, 0.001)
            dry_scree_ids.append(len(meshes)); meshes.append(sm)
    else:
        dry_scree_ids = stone_ids[:2]

    deadwood_ids = []
    for vi in range(3):
        dw = _build_deadwood_branch_mesh(vi, material_index=mat_deadwood_idx, seed=seed)
        dw.translation = (0.0, -50.0, 0.0); dw.scale = (0.001, 0.001, 0.001)
        deadwood_ids.append(len(meshes)); meshes.append(dw)

    cone_mesh = _build_fallen_pinecone_mesh(material_index=mat_pinecone_idx, seed=seed)
    cone_mesh.translation = (0.0, -50.0, 0.0); cone_mesh.scale = (0.001, 0.001, 0.001)
    cone_mi = len(meshes); meshes.append(cone_mesh)

    shrub_ids = []
    for vi in range(2):
        sm = _build_creek_shrub_mesh(material_index=7, seed=seed, variant=vi)
        sm.translation = (0.0, -50.0, 0.0); sm.scale = (0.001, 0.001, 0.001)
        shrub_ids.append(len(meshes)); meshes.append(sm)

    fern_ids = []
    for vi in range(3):
        fm = _build_fern_rosette_mesh(material_index=4, seed=seed, variant=vi)
        fm.translation = (0.0, -50.0, 0.0); fm.scale = (0.001, 0.001, 0.001)
        fern_ids.append(len(meshes)); meshes.append(fm)

    sedge_ids = []
    for vi in range(2):
        sgm = _build_sedge_tussock_mesh(material_index=5, seed=seed, variant=vi)
        sgm.translation = (0.0, -50.0, 0.0); sgm.scale = (0.001, 0.001, 0.001)
        sedge_ids.append(len(meshes)); meshes.append(sgm)

    rng = np.random.default_rng(seed + 777)

    # 6A. STRICT FLUVIAL SORTING: 195 sculpted faceted granite stream rocks inside active channel, riffles & boulder eddies (y <= 0.14m!)
    cobble_count = 0
    for i in range(320):
        if cobble_count >= 195:
            break
        cz_c = float(rng.uniform(-7.5, 5.8))
        xc = float(creek_center_x(cz_c))
        if i < 42:
            cx_c = 1.58 + float(rng.uniform(-1.35, 1.15))
            cz_c = 0.42 + float(rng.uniform(-1.25, 1.55))
        elif i < 125:
            cz_c = float(rng.uniform(-3.6, 2.6))
            xc = float(creek_center_x(cz_c))
            cx_c = xc + float(rng.uniform(-1.75, 1.75))
        else:
            cx_c = xc + float(rng.uniform(-1.90, 1.90))
        gy = _ground_y(cx_c, cz_c)
        if gy > 0.14:
            continue
        r_s = float(rng.uniform(0.36, 1.42)) if stone_glbs else float(rng.uniform(0.08, 0.22))
        bury_y = -0.06 * r_s if stone_glbs else r_s * 0.04
        instances.append(MeshInstance(
            name=f"FacetedStreamStone_{cobble_count:03d}",
            mesh_index=stone_ids[cobble_count % len(stone_ids)],
            translation=(cx_c, gy + bury_y, cz_c),
            rotation=_quat_from_euler_yxz(float(rng.uniform(0, 6.28)), float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.22, 0.22))),
            scale=(r_s, r_s * float(rng.uniform(0.66, 1.08)), r_s * float(rng.uniform(0.80, 1.22))),
        ))
        cobble_count += 1

    # 6A2. 28 half-buried mossy granite scree stones & chock-pebbles knitting boulder/root bases into duff!
    scree_anchors = [
        (-0.92, -0.58, 0.36), (-0.72, -0.45, 0.26), (-0.42, -0.62, 0.32), (-1.15, -0.18, 0.24),
        (-0.28, -0.20, 0.22), (-1.35,  0.22, 0.28), (-0.82,  0.35, 0.22), (-0.35,  0.48, 0.26),
        (-1.60,  0.45, 0.32), (-0.08,  0.15, 0.24), (-1.20, -1.35, 0.38), (-0.25, -1.55, 0.30),
        (-2.85,  0.15, 0.34), (-3.15, -1.15, 0.40), (-1.52, -0.52, 0.20), (-1.82,  0.08, 0.22),
        (-0.55,  0.08, 0.18), (-1.05,  0.65, 0.24), (-2.15,  0.72, 0.28), (-0.65,  1.05, 0.26),
        ( 0.15,  1.25, 0.28), (-1.45,  1.45, 0.25), (-2.45,  1.22, 0.32), (-0.95, -0.95, 0.22),
        (-3.65, -2.15, 0.38), (-4.25, -3.20, 0.44), (-2.10, -2.55, 0.36), ( 0.45, -2.20, 0.34),
    ]
    for si_m, (mx, mz, r_s) in enumerate(scree_anchors):
        gy = _ground_y(mx, mz)
        sn = _eval_heaved_normal(mx, mz)
        # Tilted root-pried scree stones tucked directly into heaved root shoulders!
        instances.append(MeshInstance(
            name=f"EmbeddedScreeStone_{si_m:02d}",
            mesh_index=dry_scree_ids[si_m % len(dry_scree_ids)],
            translation=(mx, gy - 0.065 * r_s, mz),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.92),
            scale=(r_s, r_s * 0.52, r_s * float(rng.uniform(0.76, 1.20))),
        ))
        cobble_count += 1

    # 6A3. 14 Root-Heaved Crooked Rocks physically pried upward at tilted angles directly alongside the root ridges!
    if root_segs_world:
        for ri_p in range(14):
            seg = root_segs_world[(ri_p * 11 + 3) % len(root_segs_world)]
            sx0, sz0, sx1, sz1, sr_s, _ = seg
            # Offset just outside the root shoulder so stone looks pried up & wedged by the expanding root!
            dx_r, dz_r = sx1 - sx0, sz1 - sz0
            rl = max(math.hypot(dx_r, dz_r), 1e-4)
            side = 1.0 if (ri_p % 2 == 0) else -1.0
            nx_r, nz_r = -dz_r / rl * side, dx_r / rl * side
            off = sr_s * float(rng.uniform(1.15, 1.95)) + 0.08
            rx_p = 0.5 * (sx0 + sx1) + nx_r * off
            rz_p = 0.5 * (sz0 + sz1) + nz_r * off
            gy = _ground_y(rx_p, rz_p)
            # Tilt stone ~25-40 deg outward away from the heaving root!
            pried_n = np.array([nx_r * 0.45, 0.88, nz_r * 0.45], dtype=np.float64)
            pried_n /= np.linalg.norm(pried_n)
            r_st = float(rng.uniform(0.16, 0.34))
            instances.append(MeshInstance(
                name=f"RootPriedStone_{ri_p:02d}",
                mesh_index=dry_scree_ids[ri_p % len(dry_scree_ids)],
                translation=(rx_p, gy - 0.045 * r_st, rz_p),
                rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), pried_n, tilt_blend=0.95),
                scale=(r_st, r_st * 0.50, r_st * float(rng.uniform(0.78, 1.18))),
            ))
            cobble_count += 1

    # 6B. 46 Wild Arching Broadleaf Sierra Creek Dogwood Shrubs clothing creek boulders, bedrock shelves & background slopes!
    shrub_spots = [
        (-3.25, -2.95, 1.18), (-1.45, -3.45, 1.10), ( 0.35, -3.15, 0.96),
        ( 3.55, -2.65, 1.22), ( 4.85,  0.35, 1.15), ( 3.95,  2.25, 1.05),
        (-3.85,  0.15, 1.14), (-3.55,  2.45, 1.18), (-1.65,  3.15, 1.02),
        (-0.35, -5.85, 1.25), ( 2.85, -5.45, 1.20), (-2.85, -6.45, 1.30),
        ( 4.45, -6.20, 1.25), (-5.85, -1.85, 1.32), ( 5.85, -1.45, 1.28),
        (-2.25, -4.55, 1.12), ( 1.85, -7.20, 1.22), (-4.45,  3.25, 1.18),
        (-6.20,  2.40, 1.38), (-7.40,  1.10, 1.45), (-6.80, -0.60, 1.36), (-8.50,  3.20, 1.50),
        (-5.20,  4.40, 1.30), (-3.20,  5.20, 1.25), ( 0.80, -8.40, 1.42), (-1.90, -8.20, 1.40),
        ( 5.40,  2.40, 1.35), ( 6.90, -3.20, 1.40),
        (-2.40,  6.80, 1.38), (-4.80,  7.60, 1.45), (-7.20,  6.40, 1.48), (-3.60,  9.50, 1.45),
        (-6.80, 10.20, 1.52), (-9.20,  8.60, 1.55),
        # Dense background hillside shrub thickets erasing bare brown Play-Doh slopes!
        (-9.40, -2.40, 1.55), (-10.80, -4.60, 1.62), (-11.60, -0.80, 1.58), (-8.80, -5.80, 1.48),
        (-12.50, -3.20, 1.68), (-10.20,  1.60, 1.52), (-12.20,  4.20, 1.60), (-7.60, -7.80, 1.52),
        ( 8.40, -4.80, 1.55), ( 9.60, -1.80, 1.50), (-6.40, 12.20, 1.60), (-9.80, 11.40, 1.65),
    ]
    shrub_count = 0
    for si, (sx_s, sz_s, sscl) in enumerate(shrub_spots):
        gy = _ground_y(sx_s, sz_s)
        if gy < 0.08:
            continue
        sn = _eval_heaved_normal(sx_s, sz_s)
        instances.append(MeshInstance(
            name=f"CreekDogwood_{si:02d}",
            mesh_index=shrub_ids[si % len(shrub_ids)],
            translation=(sx_s, gy - 0.06, sz_s),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.45),
            scale=(sscl, sscl * float(rng.uniform(0.88, 1.18)), sscl),
        ))
        shrub_count += 1

    # 6C. 92 Lush 26-Frond Western Sword Fern Rosettes (with dead brown skirt fronds!) in clustered organic colonies!
    fern_anchors = [
        # Root pockets keeping clean sightline at (0.35, 1.35) -> (-1.65, -0.65) for macro inspection!
        (-1.25, -0.22, 0.86), (-1.45, -1.85, 1.02), (-2.95, -0.25, 1.16), (-3.15, -1.70, 1.08),
        (-0.15, -1.85, 0.92), (-2.45, -2.05, 1.06), (-2.55,  0.32, 0.95),
        (-2.25,  0.85, 1.12), (-1.45,  0.96, 0.96), (-0.75,  1.25, 1.00), ( 0.05,  1.65, 0.88),
        (-2.05,  2.05, 1.16), (-1.12,  2.30, 1.02), (-0.28,  2.48, 0.94), (-2.75,  1.52, 1.08),
        (-2.95, -3.15, 1.20), (-3.85, -2.65, 1.16), (-2.10, -3.65, 1.10), (-1.15, -3.25, 0.98),
        (-3.75,  0.45, 1.18), (-3.45,  1.75, 1.10), (-2.55,  3.05, 1.04), (-4.95, -1.25, 1.20),
        (-4.85,  2.20, 1.25), (-5.80,  3.10, 1.28), (-6.40,  1.60, 1.24), (-7.20,  2.80, 1.32),
        (-4.20,  4.10, 1.22), (-5.60,  4.80, 1.26), (-6.80,  0.40, 1.22), (-7.80, -1.20, 1.28),
        (-8.60, -2.80, 1.35), (-9.40, -0.40, 1.32), (-8.20,  1.80, 1.30), (-6.20, -3.80, 1.28),
    ]
    fern_count = 0
    for fi, (fx, fz, fscl) in enumerate(fern_anchors):
        gy = _ground_y(fx, fz)
        if gy < 0.14:
            continue
        sn = _eval_heaved_normal(fx, fz)
        instances.append(MeshInstance(
            name=f"SwordFern_{fi:02d}",
            mesh_index=fern_ids[fi % len(fern_ids)],
            translation=(fx, gy - 0.05, fz),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.62),
            scale=(fscl, fscl * float(rng.uniform(0.88, 1.14)), fscl),
        ))
        fern_count += 1
    for fi in range(62):
        fx = float(rng.uniform(-11.2, 7.6))
        fz = float(rng.uniform(-9.5, 6.4))
        gy = _ground_y(fx, fz)
        if gy < 0.18 or ((fx - px) ** 2 + (fz - pz) ** 2 < 0.95) or ((fx - 0.35) ** 2 + (fz - 1.35) ** 2 < 0.65):
            continue
        sn = _eval_heaved_normal(fx, fz)
        fscl = float(rng.uniform(0.68, 1.24))
        instances.append(MeshInstance(
            name=f"SwordFern_Fill_{fi:02d}",
            mesh_index=fern_ids[fern_count % len(fern_ids)],
            translation=(fx, gy - 0.05, fz),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.62),
            scale=(fscl, fscl * float(rng.uniform(0.86, 1.16)), fscl),
        ))
        fern_count += 1

    # 6D. 86 Wild Drooping Sierra Creekbank Sedge Tussocks hugging waterline & boulder crevices (slope-aligned!)
    sedge_count = 0
    for si in range(98):
        sz = float(rng.uniform(-8.5, 5.6))
        xc = float(creek_center_x(sz))
        sx = xc + (float(rng.uniform(-2.6, -1.05)) if si < 52 else float(rng.uniform(1.10, 3.15)))
        gy = _ground_y(sx, sz)
        if gy < 0.02 or gy > 1.35 or ((sx - px) ** 2 + (sz - pz) ** 2 < 0.95):
            continue
        sn = _eval_heaved_normal(sx, sz)
        sscl = float(rng.uniform(0.68, 1.36))
        instances.append(MeshInstance(
            name=f"SierraSedge_{si:02d}",
            mesh_index=sedge_ids[sedge_count % len(sedge_ids)],
            translation=(sx, gy - 0.04, sz),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.52),
            scale=(sscl, sscl * float(rng.uniform(0.84, 1.20)), sscl),
        ))
        sedge_count += 1

    # 6E. Chaotic Multi-Scale Forest Floor Detritus: 75 Half-Buried Weathered Twigs/Limbs + 65 3D Fallen Pinecones!
    deadwood_count = 0
    macro_twigs = [
        (-1.45,  0.42, 0.44), (-0.75,  0.58, 0.52), (-0.28,  0.22, 0.40),
        (-1.72,  0.12, 0.48), (-0.98, -0.35, 0.42), (-1.28,  0.05, 0.34),
        (-0.52, -0.15, 0.36), (-2.18,  0.48, 0.56), (-1.08,  0.86, 0.46),
    ]
    for mi_d, (dx_b, dz_b, dscl) in enumerate(macro_twigs):
        gy = _ground_y(dx_b, dz_b)
        sn = _eval_heaved_normal(dx_b, dz_b)
        instances.append(MeshInstance(
            name=f"MacroTwig_{mi_d:02d}",
            mesh_index=deadwood_ids[mi_d % 3],
            translation=(dx_b, gy - 0.004, dz_b),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.95),
            scale=(dscl, dscl * 0.72, dscl),
        ))
        deadwood_count += 1
    for di in range(74):
        dx_b = float(rng.uniform(-7.5, 6.0))
        dz_b = float(rng.uniform(-7.0, 5.2))
        gy = _ground_y(dx_b, dz_b)
        if gy < 0.14 or ((dx_b - px) ** 2 + (dz_b - pz) ** 2 < 1.10) or ((-1.8 < dx_b < 0.2) and (-0.8 < dz_b < 0.9)):
            continue
        sn = _eval_heaved_normal(dx_b, dz_b)
        dscl = float(rng.uniform(0.32, 1.18))
        instances.append(MeshInstance(
            name=f"Deadwood_{deadwood_count:02d}",
            mesh_index=deadwood_ids[deadwood_count % 3],
            translation=(dx_b, gy - 0.006, dz_b),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.95),
            scale=(dscl, dscl * 0.75, dscl),
        ))
        deadwood_count += 1

    # 65 Sculpted 3D Fallen Ponderosa Pinecones clustered naturally under the pine grove & inside root pockets!
    cone_count = 0
    for ci in range(76):
        if ci < 18:
            # Scattered organically right around the hero pine roots & foreground pine duff!
            ang_c = float(rng.uniform(0, 6.28))
            rad_c = float(rng.uniform(0.75, 2.85))
            cx_p = px + math.cos(ang_c) * rad_c
            cz_p = pz + math.sin(ang_c) * rad_c
        else:
            cx_p = float(rng.uniform(-6.5, 4.8))
            cz_p = float(rng.uniform(-5.5, 4.5))
        gy = _ground_y(cx_p, cz_p)
        if gy < 0.12 or ((cx_p - px) ** 2 + (cz_p - pz) ** 2 < 0.52):
            continue
        sn = _eval_heaved_normal(cx_p, cz_p)
        cscl = float(rng.uniform(0.82, 1.35))
        instances.append(MeshInstance(
            name=f"FallenPinecone_{cone_count:02d}",
            mesh_index=cone_mi,
            translation=(cx_p, gy + 0.022 * cscl, cz_p),
            rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), sn, tilt_blend=0.90),
            scale=(cscl, cscl, cscl),
        ))
        cone_count += 1

    glb_path = out_dir / f"creekbank_patch_s{seed}.glb"
    pack_stats = write_glb(glb_path, meshes, materials, instances=instances)

    metrics = {
        "seed": seed,
        "tile_res": tile_res,
        "atlas_res": atlas_res,
        "blender_wall_s": bake_wall_s,
        "vdb_trunk_open_edges": vdb_m["vdb_trunk_open_edges"],
        "upper_wood_open_edges": vdb_m["upper_wood_open_edges"],
        "nurse_log_open_edges": nurse_open,
        "cobble_instances": cobble_count,
        "shrub_instances": shrub_count,
        "fern_rosettes": fern_count,
        "sedge_tussocks": sedge_count,
        "deadwood_branches": deadwood_count,
        "pinecone_instances": cone_count,
        "total_instances": len(instances),
        "total_triangles": pack_stats["triangles"],
        "materials": pack_stats["materials"],
        "textures": pack_stats["textures"],
        "glb_mb": pack_stats["glb_mb"],
    }
    (out_dir / "creekbank_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return CreekbankPatchResult(meshes=meshes, materials=materials, instances=instances, glb_path=glb_path, metrics=metrics)
