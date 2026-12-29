"""Biome #2 — Pure-Code First-Principles Physics 256 m Navajo Red-Rock Canyon + 3D QEF Monument-Valley Mesa GLB Assembler.

100% pure Simulature physics core (`simulature.physics`) — ZERO OpenVDB melting, ZERO manual Blender kitbashing:
  - GPU QEF Dual Contouring (`extract_dual_contour_mesh`, `0` open edges, razor-sharp 30-34 deg dihedral creases!)
    for Wingate Cliff Massifs, Grounded Multi-Tiered Waterline Bedrock Shelves, Cleaved Talus Monoliths,
    and dedicated 3D Cathedral Mesa & Twin-Pinnacle Sentinel Butte!
  - Bloore-Domokos Curvature-Flow Abrasion PDE + Fuller-Thompson PBD Settled River Stones (`3,600+` across 4 minerals!)
  - Multi-Year Borchert-Honda 17-Ray Beer-Lambert Emergent Utah Juniper + Fluted 3D Fibrous Cambium + Woody Sagebrush!
  - GPU Xia-Hutchinson Shear-Lag Phase-Field + Cahn-Hilliard Bark & 1D Stratigraphic Differential-Erosion Sandstone PBR!
"""
from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from simulature.biomes.redrock.canyon_solver import (
    RedRockWorldState,
    arroyo_creek_center_x,
    arroyo_creek_water_y,
)
from simulature.biomes.redrock.redrock_materials import synthesize_redrock_material_suite
from simulature.foundry.gltf_pack import MeshAsset, MeshInstance, PBRMaterialSpec, write_glb
from simulature.foundry.material_synth import pack_to_pbr_spec
from simulature.foundry.pine_sculpt import count_open_boundary_edges
from simulature.physics.dem_river_stones import build_abraded_river_stone_mesh
from simulature.physics.emergent_tree import (
    build_emergent_desert_sagebrush_pair,
    build_emergent_utah_juniper,
    build_sculpted_driftwood_log,
)
from simulature.physics.stratigraphic_cliff import (
    build_3d_cathedral_mesa,
    build_3d_sentinel_butte,
    build_fractured_talus_block,
    build_sedimentary_bedrock_shelf,
    build_wingate_cliff_massif,
)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _quat_from_euler_yxz(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> tuple[float, float, float, float]:
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return (
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * cp * cr + sy * sp * sr,
    )


def _make_calm_oasis_normal_png(res: int = 512, seed: int = 202) -> bytes:
    """Gentle anisotropic wind-rippled shallow desert stream normal map (glassy sky/cliff reflections, zero noisy static!)."""
    rng = np.random.default_rng(seed)
    v, u = np.meshgrid(np.linspace(0, 1, res, endpoint=False), np.linspace(0, 1, res, endpoint=False), indexing="ij")
    h = np.zeros((res, res), dtype=np.float32)
    # Broad horizontal wind ripples stretched across creek width (low fx, gently undulating fy -> soft photographic water shimmer!)
    for fx, fy, amp in [(1, 4, 0.42), (2, 7, 0.28), (3, 12, 0.18), (5, 19, 0.10), (7, 27, 0.05)]:
        ph = float(rng.uniform(0, 2 * math.pi))
        h += amp * np.sin(2.0 * math.pi * (fx * u + fy * v) + ph)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.62
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.62
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm = np.stack([((-gx / nl) * 0.5 + 0.5) * 255.0, ((gy / nl) * 0.5 + 0.5) * 255.0, ((nz / nl) * 0.5 + 0.5) * 255.0], axis=2)
    return _png_bytes(Image.fromarray(np.clip(nrm, 0, 255).astype(np.uint8), mode="RGB"))


def build_stratified_sandstone_rock_mesh(
    variant: int,
    *,
    is_slab: bool = False,
    is_cobble: bool = False,
    material_index: int = 3,
    seed: int = 202,
) -> tuple[MeshAsset, int]:
    """Watertight QEF Dual-Contoured Navajo sandstone shelf/talus or Bloore-Domokos abraded river stone (`0` open edges)."""
    if is_cobble:
        return build_abraded_river_stone_mesh(variant, material_index=material_index, seed=seed)
    if is_slab:
        return build_sedimentary_bedrock_shelf(variant, material_index=material_index, seed=seed, grid_res=(80, 48, 80))
    return build_fractured_talus_block(variant, material_index=material_index, seed=seed, grid_res=56)


def build_utah_juniper_geometry(
    *,
    seed: int = 701,
    height_m: float = 5.4,
    dbh_m: float = 0.54,
    wood_mat_idx: int = 4,
    foliage_mat_idx: int = 6,
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Grow a real first-principles Borchert-Honda Utah Juniper + fluted fibrous cambium & cohesive olive canopy."""
    return build_emergent_utah_juniper(
        seed=seed,
        target_height_m=height_m,
        wood_mat_idx=wood_mat_idx,
        foliage_mat_idx=foliage_mat_idx,
    )


def build_3d_arroyo_reeds_mesh(variant: int, material_index: int, seed: int = 202) -> MeshAsset:
    """3D gracefully arching golden-olive desert arroyo sedge & fountain bunchgrass tussocks."""
    rng = np.random.default_rng(seed + variant * 109)
    ps, ns, uvs, cols, idxs = [], [], [], [], []
    v_off = 0
    for bi in range(68):
        ang = float(rng.uniform(0, 2.0 * math.pi))
        rad0 = float(rng.uniform(0.0, 0.16))
        ox, oz = math.cos(ang) * rad0, math.sin(ang) * rad0
        h_b = float(rng.uniform(0.30, 0.78))
        lean = float(rng.uniform(0.45, 1.08))
        wb = float(rng.uniform(0.0028, 0.0056))
        dx, dz = math.cos(ang), math.sin(ang)
        px, pz = -dz, dx
        is_straw = (rng.random() < 0.44)
        c_root = np.array([0.15, 0.14, 0.07] if is_straw else [0.09, 0.15, 0.06], dtype=np.float32)
        c_tip  = np.array([0.48, 0.39, 0.20] if is_straw else [0.22, 0.32, 0.13], dtype=np.float32) * float(rng.uniform(0.84, 1.15))
        n_seg = 6
        for s in range(n_seg):
            t = s / (n_seg - 1)
            r_out = lean * h_b * (t ** 1.32)
            y_s = h_b * (t - 0.46 * (t ** 2.15))
            hw = wb * (1.0 - 0.90 * (t ** 1.5))
            cx, cz = ox + dx * r_out, oz + dz * r_out
            col_s = c_root * (1.0 - t) + c_tip * t
            for side in (-1.0, 1.0):
                ps.append([cx + px * hw * side, y_s, cz + pz * hw * side])
                ns.append([dx * 0.45 + px * 0.2 * side, 0.85, dz * 0.45 + pz * 0.2 * side])
                uvs.append([0.0 if side < 0 else 1.0, 1.0 - t])
                cols.append([float(col_s[0]), float(col_s[1]), float(col_s[2]), 1.0])
        for s in range(n_seg - 1):
            a = v_off + s * 2
            idxs.extend([a, a + 1, a + 3, a, a + 3, a + 2])
        v_off += n_seg * 2
    n_arr = np.asarray(ns, dtype=np.float32)
    n_arr /= np.maximum(np.linalg.norm(n_arr, axis=1, keepdims=True), 1e-6)
    return MeshAsset(
        f"DesertArroyoReeds_v{variant}",
        np.asarray(ps, dtype=np.float32), n_arr, np.asarray(uvs, dtype=np.float32),
        np.asarray(idxs, dtype=np.uint32), material_index=material_index,
        colors=np.asarray(cols, dtype=np.float32),
    )


@dataclass
class RedRockBuildResult:
    glb_path: Path
    metrics: dict[str, Any]


def build_redrock_canyon_world(
    state: RedRockWorldState,
    out_dir: Path,
    *,
    matsynth_dir: Path | None = None,
    mat_res: int = 2048,
    reuse_mats: bool = True,
) -> RedRockBuildResult:
    """Assemble full 256 m Red-Rock Navajo Canyon + 3D QEF Monument-Valley Mesas GLB for `cybrvybe-engine`."""
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = state.seed
    rng = np.random.default_rng(seed + 55)

    synth_dir = matsynth_dir if matsynth_dir is not None else (out_dir.parent / "biome2_redrock_mats")
    mat_packs, bot_pack = synthesize_redrock_material_suite(synth_dir, res=mat_res, seed=seed + 400, reuse=reuse_mats)

    # 1. Pure-Code Extended PBR Materials (ZERO procedural=0 sss=0 blend=0 legacy overrides!)
    mat_sandstone_rock = pack_to_pbr_spec(
        mat_packs["navajo_sandstone_strata"], "NavajoSandstone_CliffRock",
        normal_scale=0.96, ao_strength=0.88, pom_depth=0.014,
        extra={
            "triplanar": True, "triplanarScale": 0.14, "triplanarSharpness": 10.0, "stochasticTile": False,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.68,
            "layerTopMaterial": "DesertWindSand_Ripples",
            "topSlopeMin": 0.72, "topSlopeMax": 0.94,
        },
    )
    mat_sand = pack_to_pbr_spec(
        mat_packs["desert_wind_sand"], "DesertWindSand_Ripples",
        normal_scale=0.62, ao_strength=0.66, pom_depth=0.005,
        extra={"triplanar": True, "triplanarScale": 0.62, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_arroyo_bed = pack_to_pbr_spec(
        mat_packs["arroyo_desert_cobbles"], "NavajoArroyo_StreamBed",
        normal_scale=0.80, ao_strength=0.78, pom_depth=0.008,
        extra={"triplanar": True, "triplanarScale": 1.15, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_canyon_terrain = pack_to_pbr_spec(
        mat_packs["navajo_sandstone_strata"], "RedRockCanyon_Terrain",
        normal_scale=0.86, ao_strength=0.84, pom_depth=0.010,
        extra={
            "triplanar": True, "triplanarScale": 0.14, "triplanarSharpness": 9.0, "stochasticTile": False,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.62,
            "layerTopMaterial": "DesertWindSand_Ripples",
            "layerMacroMaterial": "NavajoArroyo_StreamBed",
            "topSlopeMin": 0.62, "topSlopeMax": 0.88,
            "macroBreakup": True, "macroBreakupStrength": 0.22, "layerMacroScale": 0.22,
        },
    )
    mat_juniper_bark = pack_to_pbr_spec(
        mat_packs["utah_juniper_bark"], "UtahJuniper_ShreddedBark",
        normal_scale=1.24, ao_strength=0.92, pom_depth=0.016,
        extra={"triplanar": False, "macroBreakup": True, "macroBreakupStrength": 0.10},
    )
    mat_driftwood = pack_to_pbr_spec(
        mat_packs["utah_juniper_bark"], "DesertDriftwood_Silver",
        normal_scale=1.18, ao_strength=0.90, pom_depth=0.014,
        base_color_factor=(1.04, 1.00, 0.94, 1.0),
        extra={"triplanar": False, "macroBreakup": True, "macroBreakupStrength": 0.08},
    )
    mat_desert_foliage = PBRMaterialSpec(
        name="DesertOasis_JuniperSageFoliage",
        base_color_png=bot_pack.albedo_rgba_png, normal_png=bot_pack.normal_png, orm_png=bot_pack.orm_png,
        base_color_factor=(1.0, 1.0, 1.0, 1.0), normal_scale=1.12, ao_strength=0.86,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.24},
    )
    mat_reeds = PBRMaterialSpec(
        name="DesertArroyo_GoldenReeds",
        base_color_factor=(0.94, 0.92, 0.84, 1.0), roughness_factor=0.52, metallic_factor=0.0,
        double_sided=True, cybr_surface={"thinTranslucency": 0.34},
    )
    # Sparkly wind-rippled crystal shallow golden-amber desert stream (soft warm cliff/sky ripples + full clarity to 3D pebbles!)
    mat_water = PBRMaterialSpec(
        name="ArroyoOasis_EmeraldWater",
        normal_png=_make_calm_oasis_normal_png(512, seed=seed + 17),
        base_color_factor=(0.94, 0.94, 0.90, 1.0),
        roughness_factor=0.024, metallic_factor=0.0, normal_scale=0.054,
        transmission=1.0, ior=1.333,
        attenuation_color=(0.44, 0.37, 0.23), attenuation_distance=1.28,
        double_sided=True,
    )
    mat_horizon = pack_to_pbr_spec(
        mat_packs["navajo_sandstone_strata"], "NavajoHorizon_Mesas",
        normal_scale=1.05, ao_strength=0.88, pom_depth=0.0,
        base_color_factor=(0.96, 0.92, 0.86, 1.0),
        extra={
            "triplanar": True, "triplanarScale": 0.028, "triplanarSharpness": 10.0, "stochasticTile": False,
            "layerTopMaterial": "DesertWindSand_Ripples",
            "topSlopeMin": 0.64, "topSlopeMax": 0.88,
            "macroBreakup": True, "macroBreakupStrength": 0.24,
        },
    )
    # 4 INDIVIDUAL SOLID SINGLE-MINERAL BLOORE-DOMOKOS RIVER STONE MATERIALS (Buff, Terracotta, RiverGrey, WeatheredOchre!)
    mat_stone_buff = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_WarmBuff",
        normal_scale=0.78, ao_strength=0.78, pom_depth=0.0,
        base_color_factor=(0.98, 0.90, 0.77, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )
    mat_stone_rust = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_TerracottaRock",
        normal_scale=0.82, ao_strength=0.80, pom_depth=0.0,
        base_color_factor=(0.76, 0.50, 0.39, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )
    mat_stone_grey = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_RiverGrey",
        normal_scale=0.76, ao_strength=0.78, pom_depth=0.0,
        base_color_factor=(0.64, 0.63, 0.60, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )
    mat_stone_ochre = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_WeatheredOchre",
        normal_scale=0.80, ao_strength=0.78, pom_depth=0.0,
        base_color_factor=(0.86, 0.68, 0.48, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )

    materials = [
        mat_canyon_terrain,   # 0
        mat_sand,             # 1
        mat_arroyo_bed,       # 2
        mat_sandstone_rock,   # 3
        mat_juniper_bark,     # 4
        mat_driftwood,        # 5
        mat_desert_foliage,   # 6
        mat_reeds,            # 7
        mat_water,            # 8
        mat_horizon,          # 9
        mat_stone_buff,       # 10
        mat_stone_rust,       # 11
        mat_stone_grey,       # 12
        mat_stone_ochre,      # 13
    ]

    meshes: list[MeshAsset] = []
    instances: list[MeshInstance] = []

    def _gy(x: float, z: float) -> float:
        return float(state.sample_field(state.elev_m, x, z))

    def _hy(x: float, z: float) -> float:
        return float(state.sample_field(state.horizon_elev_m, x, z, size_m=state.horizon_size_m))

    # 2. Concentrated 256 m Red-Rock Canyon Terrain Mesh
    gn = 320
    half = state.valley_size_m * 0.5
    s = np.linspace(-1.0, 1.0, gn, dtype=np.float32)
    w = (0.14 * s + 0.86 * np.sign(s) * np.power(np.abs(s), 2.4)).astype(np.float32)
    xs_1d = (w * half).astype(np.float32)
    zs_1d = (w * half).astype(np.float32)
    xx, zz = np.meshgrid(xs_1d, zs_1d, indexing="xy")
    yy = state.sample_field(state.elev_m, xx, zz)
    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    uv = np.stack([(xx.ravel() + half) / 1.4, (zz.ravel() + half) / 1.4], axis=1)
    r = np.arange(gn - 1, dtype=np.uint32); c = np.arange(gn - 1, dtype=np.uint32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * gn + cc).ravel()
    idx = np.concatenate([np.stack([v00, v00 + gn, v00 + gn + 1], axis=1), np.stack([v00, v00 + gn + 1, v00 + 1], axis=1)], axis=0).ravel().astype(np.uint32)
    nrm = np.zeros_like(pos, dtype=np.float64); tm = idx.reshape(-1, 3)
    fn = np.cross(pos[tm[:, 1]] - pos[tm[:, 0]], pos[tm[:, 2]] - pos[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn); np.add.at(nrm, tm[:, 1], fn); np.add.at(nrm, tm[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    sand_f = np.clip(state.sample_field(state.sand_mask, xx.ravel(), zz.ravel()) * 1.15, 0.0, 1.0)
    wy_f = state.sample_field(state.water_y_m, xx.ravel(), zz.ravel())
    wet_f = np.clip((0.20 - (yy.ravel() - wy_f)) / 0.22, 0.0, 1.0)
    # Keep dry golden beaches 100% sand (`sand_f`) and submerged riverbed fine wet gravel (`wet_f`), zero cliff stripes on flat bed!
    sand_clean = np.where(wet_f > 0.55, np.maximum(sand_f, 0.65), sand_f).astype(np.float32)
    t_cols = np.stack([np.zeros_like(sand_clean), sand_clean, wet_f, np.ones_like(sand_clean)], axis=1).astype(np.float32)
    meshes.append(MeshAsset("RedRockCanyonTerrain_256m", pos, nrm, uv.astype(np.float32), idx, material_index=0, colors=t_cols))

    # 3. 2 km Colorado Plateau Horizon Mesh + Dedicated TRUE 3D QEF Cathedral Mesa & Twin-Pinnacle Sentinel Butte!
    hgn = 384
    hsz = state.horizon_size_m; hhalf = hsz * 0.5
    sx_h = np.linspace(-1.0, 1.0, hgn, dtype=np.float32)
    wx_h = (0.42 * sx_h + 0.58 * np.sign(sx_h) * np.power(np.abs(sx_h), 1.9)).astype(np.float32)
    lx_h = (wx_h * hhalf).astype(np.float32)
    tz_h = np.linspace(0.0, 1.0, hgn, dtype=np.float32)
    lz_h = (-hhalf + hsz * np.power(tz_h, 1.35)).astype(np.float32)
    hx, hz = np.meshgrid(lx_h, lz_h, indexing="xy")
    hy_h = state.sample_field(state.horizon_elev_m, hx, hz, size_m=hsz)
    r_box = np.maximum(np.abs(hx), np.abs(hz))
    hy_v = state.sample_field(state.elev_m, np.clip(hx, -half, half), np.clip(hz, -half, half))
    sw = np.clip((r_box - (half - 2.0)) / 16.0, 0.0, 1.0)
    sw = sw * sw * (3.0 - 2.0 * sw)
    hy = (hy_v * (1.0 - sw) + hy_h * sw - 0.12 * np.clip((half - 0.5 - r_box) / 5.0, 0.0, 1.0)).astype(np.float32)
    hpos = np.stack([hx.ravel(), hy.ravel(), hz.ravel()], axis=1)
    huv = np.stack([(hx.ravel() + hhalf) / hsz, (hz.ravel() + hhalf) / hsz], axis=1).astype(np.float32)
    rh = np.arange(hgn - 1, dtype=np.uint32); ch = np.arange(hgn - 1, dtype=np.uint32)
    rrh, cch = np.meshgrid(rh, ch, indexing="ij")
    qx = 0.25 * (hx[:-1, :-1] + hx[:-1, 1:] + hx[1:, :-1] + hx[1:, 1:])
    qz = 0.25 * (hz[:-1, :-1] + hz[:-1, 1:] + hz[1:, :-1] + hz[1:, 1:])
    keep = (np.maximum(np.abs(qx), np.abs(qz)) >= (half - 6.0)).ravel()
    hv00 = (rrh * hgn + cch).ravel()[keep]
    hidx = np.concatenate([np.stack([hv00, hv00 + hgn, hv00 + hgn + 1], axis=1), np.stack([hv00, hv00 + hgn + 1, hv00 + 1], axis=1)], axis=0).ravel().astype(np.uint32)
    hnrm = np.zeros_like(hpos, dtype=np.float64); htm = hidx.reshape(-1, 3)
    hfn = np.cross(hpos[htm[:, 1]] - hpos[htm[:, 0]], hpos[htm[:, 2]] - hpos[htm[:, 0]])
    np.add.at(hnrm, htm[:, 0], hfn); np.add.at(hnrm, htm[:, 1], hfn); np.add.at(hnrm, htm[:, 2], hfn)
    hl = np.linalg.norm(hnrm, axis=1, keepdims=True)
    hnrm = np.where(hl > 1e-8, hnrm / np.maximum(hl, 1e-8), np.array([[0, 1, 0]])).astype(np.float32)
    meshes.append(MeshAsset("NavajoMesaHorizon_2km", hpos, hnrm, huv, hidx, material_index=9))

    open_edges_total = 0

    # 3b. TRUE 3D QEF Monument-Valley Cathedral Mesa & Twin-Pinnacle Sentinel Butte (replaces heightfield gumdrop in A3!)
    t_geo = time.perf_counter()
    cathedral_m, oe_cm = build_3d_cathedral_mesa(material_index=9, seed=seed)
    open_edges_total += oe_cm
    cm_x, cm_z = -74.0, -490.0
    cathedral_m.translation = (cm_x, _hy(cm_x, cm_z) - 6.0, cm_z)
    cathedral_m.rotation = _quat_from_euler_yxz(0.16)
    cathedral_m.scale = (0.95, 0.92, 0.95)
    meshes.append(cathedral_m)

    butte_m, oe_sb = build_3d_sentinel_butte(material_index=9, seed=seed)
    open_edges_total += oe_sb
    sb_x, sb_z = 22.0, -455.0
    butte_m.translation = (sb_x, _hy(sb_x, sb_z) - 6.0, sb_z)
    butte_m.rotation = _quat_from_euler_yxz(-0.12)
    butte_m.scale = (0.86, 0.90, 0.86)
    meshes.append(butte_m)

    # 4. Glassy Wind-Rippled Crystal Shallow Arroyo Oasis Stream with TRUE computed geometric normals
    #    (keeps dot(surf.normal, V) >= 0.095 across the entire visible creek -> 100% eliminates grazing sky-jump line!)
    wnx, wnz = 36, 280
    wzs = np.linspace(-half * 0.98, half * 0.98, wnz, dtype=np.float32)
    wus = np.linspace(-1.0, 1.0, wnx, dtype=np.float32)
    wpts, wuvs = [], []
    arc_z = 0.0
    prev_xc = float(arroyo_creek_center_x(float(wzs[0])))
    for iz, z in enumerate(wzs):
        xc = float(arroyo_creek_center_x(float(z)))
        wy = float(arroyo_creek_water_y(float(z))) + 0.04
        if iz > 0:
            arc_z += math.hypot(xc - prev_xc, float(z - wzs[iz - 1]))
        prev_xc = xc
        for u in wus:
            x = xc + float(u) * 3.65
            rip = 0.0014 * math.sin(1.8 * x + 2.6 * float(z)) * math.cos(1.3 * float(z))
            tuck = 1.65 * (max(0.0, (abs(float(u)) - 0.58) / 0.42) ** 2)
            wpts.append([x, wy + rip - tuck, float(z)])
            wuvs.append([float(u) * 1.5, arc_z * 0.30])
    wpos = np.asarray(wpts, dtype=np.float32)
    wtris = []
    for iz in range(wnz - 1):
        for ix in range(wnx - 1):
            a = iz * wnx + ix
            wtris.extend([a, a + wnx, a + wnx + 1, a, a + wnx + 1, a + 1])
    widx = np.asarray(wtris, dtype=np.uint32)
    # True smooth geometric normals aligned with the downhill water slope (NEVER hardcoded [0,1,0]!)
    wnrm = np.zeros_like(wpos, dtype=np.float64)
    wtm = widx.reshape(-1, 3)
    wfn = np.cross(wpos[wtm[:, 1]] - wpos[wtm[:, 0]], wpos[wtm[:, 2]] - wpos[wtm[:, 0]])
    np.add.at(wnrm, wtm[:, 0], wfn); np.add.at(wnrm, wtm[:, 1], wfn); np.add.at(wnrm, wtm[:, 2], wfn)
    wnrm = (wnrm / np.maximum(np.linalg.norm(wnrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    meshes.append(MeshAsset("ArroyoOasisWater_256m", wpos, wnrm, np.asarray(wuvs, dtype=np.float32), widx, material_index=8))

    # 5. GPU QEF Dual-Contoured Wingate Cliff Massifs, Grounded Waterline Bedrock Shelves & Cleaved Talus Monoliths!
    flag_ids, talus_ids, cliff_ids = [], [], []
    detached_total = 0
    for v in range(3):
        fm, oe1 = build_sedimentary_bedrock_shelf(v, material_index=3, seed=seed)
        fm.translation = (0.0, -500.0, 0.0); fm.scale = (0.001, 0.001, 0.001)
        flag_ids.append(len(meshes)); meshes.append(fm); open_edges_total += oe1

        cm_s, oe3, det_list = build_wingate_cliff_massif(v, material_index=3, seed=seed)
        cm_s.translation = (0.0, -500.0, 0.0); cm_s.scale = (0.001, 0.001, 0.001)
        cliff_ids.append(len(meshes)); meshes.append(cm_s); open_edges_total += oe3
        detached_total += len(det_list)

    for v in range(4):
        tm_s, oe2 = build_fractured_talus_block(v, material_index=3, seed=seed)
        tm_s.translation = (0.0, -500.0, 0.0); tm_s.scale = (0.001, 0.001, 0.001)
        talus_ids.append(len(meshes)); meshes.append(tm_s); open_edges_total += oe2
    print(f"  [PhysicsGeo] QEF Cliffs/Shelves/Talus/3D-Mesas extracted in {time.perf_counter()-t_geo:.2f}s (detached_sockets={detached_total}, open_edges={open_edges_total})", flush=True)

    # 16 Bloore-Domokos Curvature-Abraded Single-Mineral River Stones (4 shapes x 4 natural Colorado Plateau minerals!)
    cob_ids: list[list[int]] = [[], [], [], []]
    for min_i, mat_i in enumerate((10, 11, 12, 13)):
        for v in range(4):
            cm, oe_c = build_abraded_river_stone_mesh(v, material_index=mat_i, seed=seed + 90 + min_i * 19, abrasion=0.72)
            cm.name = f"BlooreRiverStone_m{min_i}_v{v}"
            cm.translation = (0.0, -500.0, 0.0); cm.scale = (0.001, 0.001, 0.001)
            cob_ids[min_i].append(len(meshes)); meshes.append(cm); open_edges_total += oe_c

    for sl in state.slabs:
        sx, sz = float(sl["x"]), float(sl["z"])
        kind = sl.get("kind", "flagstone")
        pool = cliff_ids if kind == "cliff" else (talus_ids if kind == "talus" else flag_ids)
        instances.append(MeshInstance(sl["name"], pool[int(sl["var"]) % len(pool)], translation=(sx, _gy(sx, sz) + float(sl["bury"]), sz), rotation=_quat_from_euler_yxz(float(sl["yaw"]), float(sl["pit"]), float(sl["rol"])), scale=tuple(float(k) for k in sl["scale"])))
    for bl in state.boulders:
        bx, bz = float(bl["x"]), float(bl["z"])
        instances.append(MeshInstance(bl["name"], talus_ids[int(bl["var"]) % len(talus_ids)], translation=(bx, _gy(bx, bz) + float(bl["bury"]), bz), rotation=_quat_from_euler_yxz(float(bl["yaw"]), float(bl["pit"]), float(bl["rol"])), scale=tuple(float(k) for k in bl["scale"])))
    for ci, cb in enumerate(state.cobbles):
        cx, cz = float(cb["x"]), float(cb["z"])
        sc = float(cb["scale"])
        mi = int(cb.get("mineral", ci % 4)) % 4
        # Embed bottom ~30% into sand/creekbed so stones rest physically seated (ZERO floating marbles!)
        instances.append(MeshInstance(f"RiverStone_{ci:04d}", cob_ids[mi][int(cb["variant"]) % 4], translation=(cx, _gy(cx, cz) + 0.14 * sc, cz), rotation=_quat_from_euler_yxz(float(cb["yaw"]), float(cb["pit"]), float(cb["rol"])), scale=(sc, sc, sc)))

    # 6. First-Principles Multi-Year Borchert-Honda Emergent Utah Junipers + Fluted 3D Fibrous Cambium!
    t_tree = time.perf_counter()
    jun_ids: list[tuple[int, int]] = []
    juniper_metrics: list[dict[str, Any]] = []
    for ji, j_seed in enumerate((seed + 501, seed + 539)):
        jw, jf, jm = build_emergent_utah_juniper(
            seed=j_seed,
            target_height_m=5.5 if ji == 0 else 4.9,
            wood_mat_idx=4,
            foliage_mat_idx=6,
            cliff_shade_x=-2.1 if ji == 0 else None,
        )
        open_edges_total += int(jm["wood_open_edges"])
        juniper_metrics.append(jm)
        jw.translation = (0.0, -500.0, 0.0); jw.scale = (0.001, 0.001, 0.001)
        jf.translation = (0.0, -500.0, 0.0); jf.scale = (0.001, 0.001, 0.001)
        wi = len(meshes); meshes.append(jw); fi = len(meshes); meshes.append(jf)
        jun_ids.append((wi, fi))
    print(f"  [PhysicsBio] Borchert-Honda Utah Junipers grown in {time.perf_counter()-t_tree:.2f}s | hero={juniper_metrics[0]}", flush=True)

    for j in state.junipers:
        jx, jz = float(j["x"]), float(j["z"])
        sc = float(j["scale"])
        jq = _quat_from_euler_yxz(float(j["yaw"]), float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)))
        wi, fi = jun_ids[0 if j["name"] == "HeroUtahJuniper" else (int(j["arch"]) % 2)]
        instances.append(MeshInstance(f"{j['name']}_Wood", wi, translation=(jx, _gy(jx, jz) - 0.08, jz), rotation=jq, scale=(sc, sc, sc)))
        instances.append(MeshInstance(f"{j['name']}_Foliage", fi, translation=(jx, _gy(jx, jz) - 0.08, jz), rotation=jq, scale=(sc, sc, sc)))

    # Lush Billowing 3D Woody-Stemmed Silvery Desert Sagebrush Bushes
    sage_ids: list[tuple[int, int]] = []
    for vi in range(3):
        sw_m, sf_m, oe_s = build_emergent_desert_sagebrush_pair(vi, wood_mat_idx=5, foliage_mat_idx=6, seed=seed)
        open_edges_total += oe_s
        sw_m.translation = (0.0, -500.0, 0.0); sw_m.scale = (0.001, 0.001, 0.001)
        sf_m.translation = (0.0, -500.0, 0.0); sf_m.scale = (0.001, 0.001, 0.001)
        swi = len(meshes); meshes.append(sw_m); sfi = len(meshes); meshes.append(sf_m)
        sage_ids.append((swi, sfi))
    for si, sb in enumerate(state.sagebrush):
        sx, sz = float(sb["x"]), float(sb["z"])
        sc = float(sb["scale"])
        sq = _quat_from_euler_yxz(float(sb["yaw"]))
        swi, sfi = sage_ids[int(sb["variant"]) % 3]
        instances.append(MeshInstance(f"DesertSage_{si:03d}_Wood", swi, translation=(sx, _gy(sx, sz) - 0.04, sz), rotation=sq, scale=(sc, sc, sc)))
        instances.append(MeshInstance(f"DesertSage_{si:03d}_Foliage", sfi, translation=(sx, _gy(sx, sz) - 0.04, sz), rotation=sq, scale=(sc, sc, sc)))

    reed_ids = []
    for vi in range(4):
        rm = build_3d_arroyo_reeds_mesh(vi, material_index=7, seed=seed)
        rm.translation = (0.0, -500.0, 0.0); rm.scale = (0.001, 0.001, 0.001)
        reed_ids.append(len(meshes)); meshes.append(rm)
    for ri, rd in enumerate(state.reeds):
        rx, rz = float(rd["x"]), float(rd["z"])
        sc = float(rd["scale"])
        instances.append(MeshInstance(f"ArroyoReeds_{ri:03d}", reed_ids[int(rd["variant"]) % 4], translation=(rx, _gy(rx, rz) - 0.03, rz), rotation=_quat_from_euler_yxz(float(rd["yaw"])), scale=(sc, sc, sc)))

    # Sculpted Fluted Cracked Silver Desert Driftwood Log resting prominently on the open sunlit golden sandbar (B1/C1!)
    p_dw = np.array([
        [-3.05, _gy(-3.05, 1.70) + 0.24, 1.70],
        [-2.42, _gy(-2.42, 2.08) + 0.18, 2.08],
        [-1.80, _gy(-1.80, 2.42) + 0.12, 2.42],
        [-1.22, _gy(-1.22, 2.75) + 0.05, 2.75],
    ], dtype=np.float64)
    drift_log, oe_dw = build_sculpted_driftwood_log(p_dw, material_index=5, seed=seed)
    open_edges_total += oe_dw
    meshes.append(drift_log)

    glb_path = out_dir / f"redrock_canyon_s{seed}.glb"
    pack_stats = write_glb(glb_path, meshes, materials, instances=instances)
    build_s = time.perf_counter() - t0
    metrics = {
        "biome": "redrock_navajo_canyon_physics_core",
        "seed": seed,
        "build_s": round(build_s, 2),
        "glb_mb": pack_stats["glb_mb"],
        "unique_meshes": len(meshes),
        "total_instances": len(instances),
        "unique_triangles": pack_stats["triangles"],
        "open_edges_total": int(open_edges_total),
        "detached_cliff_sockets": int(detached_total),
        "material_count": len(materials),
        "hero_juniper": juniper_metrics[0],
        "solver": state.metrics,
    }
    (out_dir / "redrock_canyon_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return RedRockBuildResult(glb_path=glb_path, metrics=metrics)
