"""Pillar 3: True 3D Multi-Lithology Fractured Cliff, 6-DOF Fragmenting Rockfall & Coupled Ecology Scene.

Proves true first-principles 3D geological fracture & mass-conserving rigid-body rockfall across
three major terrestrial lithologies (`granite`, `sandstone`, `basalt`), independent random seeds,
and unconstrained 360-degree + clay cameras (`< 75 MB` GLB, `< 2 s/shot` in `cybrvybe-engine` Vulkan RT):

  1. **True 3D Watertight Fractured Cliff Massif (`build_watertight_fractured_cliff`):**
     Overhanging ledges, undercut alcoves, conjugate joints / sedimentary bedding / hexagonal cooling
     columns, plus physically carved detachment sockets (`0` open edges, fresh mineral scar vs
     centuries-old weathered cliff surface).
  2. **Mass-Conserving Dynamic 6-DOF Polyhedral Rockfall (`simulate_fragmenting_rockfall_6dof`):**
     Exact polyhedral cliff blocks tumble in 3 geological waves, rebound off lower ledges, stack on
     settled peers, dynamically cleave mid-impact into exact complementary mass-conserving child halves
     (tagging fresh cleavage faces!), gouge terrain impact craters, and build a reverse-graded talus
     apron (`30-38 deg` natural repose slope).
  3. **Coupled Talus Ecology & Continuous Valley Context:**
     Emergent conifers/oaks colonizing stable outer talus flanks & cliff rim (`continuum_bark_v7b` +
     PROSPECT-D 3D foliage), fractal-eroded 3D ODLA rock moss on damp north-facing granite/basalt ledges,
     sunlit bunchgrass & clonal bracken ferns, plus 1:1 perimeter-stitched surrounding valley terrain!
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.climate.sky_hdr import synthesize_sky_hdr
from simulature.flora.broadleaf_organs import build_black_oak_organ_library
from simulature.flora.cambium_manifold import build_cambium_manifold_and_twigs
from simulature.flora.conifer_organs import build_ponderosa_organ_library
from simulature.flora.emergent_growth import (
    BLACK_OAK_GENOME,
    INCENSE_CEDAR_GENOME,
    PONDEROSA_GENOME,
    SharedForestLightField,
    _GrowingTree,
)
from simulature.flora.leaf_physics import GOLDEN_ANGLE, LeafOpticalTraits, prospect_d_subcuticle_optics
from simulature.flora.root_hydrology import (
    ForestPatchTerrain,
    SharedForestSoilWaterField,
    apply_root_heave_to_terrain,
)
from simulature.flora.specimen_pine import _quat_from_y_up_axis, _quats_from_y_up_axes
from simulature.flora.specimen_understory import (
    FERN_COHORTS,
    GRASS_COHORTS,
    build_bracken_fern_frond,
    build_sierra_bunchgrass_tussock,
)
from simulature.matter.continuum_bark import solve_continuum_bark_pbr
from simulature.matter.geology_physics import (
    gen_columnar_basalt,
    gen_desert_canyon_sand,
    gen_fractured_basalt_wall,
    gen_red_slickrock,
    gen_velvet_moss_carpet,
)
from simulature.matter.geology_soils import gen_coastal_sandstone, gen_forest_duff, gen_sierra_granite
from simulature.terrain.fractured_cliff import (
    WatertightFracturedCliff,
    _generate_lithology_block_planes,
    build_watertight_fractured_cliff,
)
from simulature.terrain.fragmentation_dem import (
    RockfallSimulationResult,
    build_detailed_polyhedron_render_mesh,
    build_fractured_polyhedron,
    simulate_fragmenting_rockfall_6dof,
)
from simulature.terrain.ground_contact import compute_rock_weathering_fields
from simulature.world.forest_ecosystem import (
    _build_cedar_spray_cluster_protos,
    _build_deadwood_twig_proto,
    _build_oak_rosette_cluster_protos,
    _build_pine_shoot_cluster_protos,
    _load_or_pack_mr,
    _load_rgb,
    _make_solid_pbr_images,
    _norm3,
)
from simulature.world.gltf_io import (
    MeshBuilder,
    ReferenceDaemonSession,
    SKY_ENV_INTENSITY,
    WORLD_LIGHTS,
    compute_smooth_normals,
    load_height16_img,
    register_pbr_material,
    save_multiview_sheet,
    write_glb,
)


@dataclass
class FracturedCliffSceneResult:
    """Complete solved Pillar 3 multi-lithology cliff, 6-DOF fragmenting rockfall & flank ecology state."""

    lithology: str
    seed: int
    rockfall: RockfallSimulationResult
    terrain: ForestPatchTerrain
    tree_snapshots: list[dict]
    fern_sites: list[tuple[np.ndarray, np.ndarray, float, int]]
    grass_sites: list[tuple[np.ndarray, np.ndarray, float, int]]
    water_balance_rel_err: float


def _build_terrain_wrapper_from_H(H: np.ndarray, extent_m: float, seed: int) -> ForestPatchTerrain:
    """Wrap the solved talus-deformed valley heightfield into a `ForestPatchTerrain` for coupled ecology."""
    gn = H.shape[0]
    dx = float(extent_m) / float(gn - 1)
    dz, dx_g = np.gradient(H, dx)
    slope = np.hypot(dx_g, dz).astype(np.float32)
    soil_depth = np.clip(1.35 - 1.45 * slope, 0.18, 1.45).astype(np.float32)
    impedance = np.clip((0.45 - soil_depth) / 0.35, 0.0, 1.0).astype(np.float32)
    slope_deg = np.degrees(np.arctan(slope)).astype(np.float32)
    return ForestPatchTerrain(
        extent_m=float(extent_m),
        grid_n=gn,
        dx=dx,
        height_m=H.astype(np.float32).copy(),
        heaved_height_m=H.astype(np.float32).copy(),
        soil_depth_m=soil_depth,
        bedrock_y_m=(H - soil_depth).astype(np.float32),
        impedance=impedance,
        slope_deg=slope_deg,
        outcrop_sites=[],
    )


def simulate_fractured_cliff_scene(
    *,
    lithology: str = "granite",
    seed: int = 701,
    extent_m: float = 34.0,
    cliff_height_m: float = 10.6,
    n_detached_blocks: int = 28,
    years: int = 72,
) -> FracturedCliffSceneResult:
    """Simulate a complete multi-lithology 3D fractured cliff + 6-DOF fragmenting rockfall + flank ecology!"""
    lith = lithology.lower()
    rng = np.random.default_rng(int(seed) + 1901)

    # 1. Build true 3D watertight fractured cliff massif + physically carved angular detachment sockets!
    cliff = build_watertight_fractured_cliff(
        lithology=lith,
        extent_m=float(extent_m),
        valley_grid_n=128,
        cliff_height_m=float(cliff_height_m),
        cliff_z0=-4.2,
        n_detached_blocks=int(n_detached_blocks),
        voxel_m=0.16,
        seed=int(seed),
    )

    # 2. Run 3-wave 6-DOF rigid-body rockfall + mass-conserving impact fragmentation + graded talus apron!
    rockfall = simulate_fragmenting_rockfall_6dof(
        cliff,
        n_secondary_talus=260,
        n_fine_scree=520,
        seed=int(seed),
    )

    terrain = _build_terrain_wrapper_from_H(rockfall.talus_H, extent_m=float(extent_m), seed=int(seed))
    half = 0.5 * float(extent_m)

    # 3. Grow emergent trees on STABLE talus flanks & outer moraine (strictly outside active cliff SDF & boulder footprints!)
    hero_xz_r = [(float(b.pos[0]), float(b.pos[2]), float(b.poly.bound_radius_m)) for b in rockfall.hero_blocks]

    def _clear_for_tree(tx: float, tz: float, min_cliff_m: float = 2.8) -> bool:
        if abs(tx) > half - 2.6 or tz < cliff.cliff_z0 + 3.2 or tz > half - 2.6:
            return False
        ty = float(terrain.sample_height(tx, tz, heaved=False))
        if float(cliff.eval_sdf(np.array([[tx, ty + 0.5, tz]], np.float32))[0]) < min_cliff_m:
            return False
        if any(math.hypot(tx - bx, tz - bz) < (br + 1.35) for bx, bz, br in hero_xz_r):
            return False
        # Avoid ultra-steep active scree chutes (`slope > 0.58`)
        _, gx_t, gz_t = cliff.sample_valley_height_and_grad(np.array([tx], np.float32), np.array([tz], np.float32))
        if math.hypot(float(gx_t[0]), float(gz_t[0])) > 0.56:
            return False
        return True

    # Species & moisture regime match the lithology biome naturally!
    if lith == "sandstone":
        precip_mm, pet_mm, init_sat = 420.0, 820.0, 0.28
        sp_pool = [PONDEROSA_GENOME, PONDEROSA_GENOME]
        n_target_trees = 3
    elif lith == "basalt":
        precip_mm, pet_mm, init_sat = 1080.0, 560.0, 0.56
        sp_pool = [PONDEROSA_GENOME, INCENSE_CEDAR_GENOME]
        n_target_trees = 4
    else:
        precip_mm, pet_mm, init_sat = 960.0, 640.0, 0.50
        sp_pool = [PONDEROSA_GENOME, BLACK_OAK_GENOME, INCENSE_CEDAR_GENOME]
        n_target_trees = 4

    tree_sites: list[tuple[float, float]] = []
    # Prefer flanking outer talus margins (leaving the central rockfall talus fan clear so cliff & split boulders shine!)
    for _ in range(360):
        if len(tree_sites) >= n_target_trees:
            break
        side = -1.0 if (len(tree_sites) % 2 == 0) else 1.0
        tx = side * float(rng.uniform(5.8, half - 3.2))
        tz = float(rng.uniform(cliff.cliff_z0 + 4.2, half - 3.2))
        if not _clear_for_tree(tx, tz):
            continue
        if any(math.hypot(tx - ox, tz - oz) < 4.5 for ox, oz in tree_sites):
            continue
        tree_sites.append((tx, tz))

    soil_field = SharedForestSoilWaterField(terrain, init_saturation=init_sat, annual_precip_mm=precip_mm, annual_pet_mm=pet_mm)
    trees: list[_GrowingTree] = []
    for ti, (tx, tz) in enumerate(tree_sites):
        ty = float(terrain.sample_height(tx, tz, heaved=False))
        g_sp = sp_pool[ti % len(sp_pool)]
        trees.append(_GrowingTree((tx, tz), g_sp, seed=int(seed * 71 + ti * 137 + 19), plant_year=ti * 4, origin_y=ty, terrain=terrain))

    max_bal_err = 0.0
    if trees:
        y_min_t = float(terrain.height_m.min()) - 0.5
        max_h = float(terrain.height_m.max()) + max(t.genome.max_height_m for t in trees) + 3.0
        light_field = SharedForestLightField(
            bounds_xz=(-half - 4.0, half + 4.0, -half - 4.0, half + 4.0),
            max_height_m=max_h, voxel_m=0.65, y0=y_min_t,
        )
        wind_v = np.array([0.8, 0.0, 0.6], dtype=np.float32)
        for yr in range(1, int(years) + 1):
            pts_all, la_all, tree_la = [], [], []
            for t in trees:
                p_t, la_t = t.foliage_positions_and_areas(yr)
                tree_la.append(float(la_t.sum()) if len(la_t) else 0.0)
                if len(p_t) > 0:
                    pts_all.append(p_t); la_all.append(la_t)
            if pts_all:
                light_field.update(np.concatenate(pts_all, 0), np.concatenate(la_all, 0))
            if yr == 1 or (yr % 3 == 0) or yr == int(years):
                g_par = light_field.sample_ground_par_2d(terrain)
                rlds = [t.root_system.deposit_rld_grid(soil_field) for t in trees]
                dems = [max(0.04, la * t.genome.transpiration_m3_per_m2 * 0.12) for t, la in zip(trees, tree_la)]
                psis = [t.genome.psi_half_m for t in trees]
                w_res = soil_field.step_season(rlds, dems, psis, g_par, substeps=5)
                max_bal_err = max(max_bal_err, soil_field.last_balance_rel_err)
                for t, wr in zip(trees, w_res):
                    t.gs_water = float(wr["gs_water"])
                    t.psi_root_m = float(wr["psi_root_m"])
            for t in trees:
                t.step_year(yr, light_field, wind_v)
                if t.root_system is not None and (yr - t.plant_year) > 0:
                    dbh_e = float(2.0 * t.rads[0]) if t._n > 0 else 0.03
                    t.root_system.step_year(yr, yr - t.plant_year, dbh_e, t.gs_water, t.last_base_moment, soil_field)
        snaps = [t.export_snapshot(int(years)) for t in trees]
        apply_root_heave_to_terrain(terrain, snaps)
    else:
        snaps = []

    # 4. Emergent Understory Ecology on Stable Outer Talus & Rock-Shadow Pockets (ferns in damp granite/basalt, bunchgrass in all!)
    fern_sites: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    grass_sites: list[tuple[np.ndarray, np.ndarray, float, int]] = []

    def _clear_understory(ux: float, uz: float) -> bool:
        if abs(ux) > half - 1.5 or uz < cliff.cliff_z0 + 1.5 or uz > half - 1.5:
            return False
        uy = float(terrain.sample_height(ux, uz, heaved=True))
        if float(cliff.eval_sdf(np.array([[ux, uy + 0.1, uz]], np.float32))[0]) < 0.45:
            return False
        if any(math.hypot(ux - bx, uz - bz) < (br * 0.85 + 0.15) for bx, bz, br in hero_xz_r):
            return False
        return True

    # Clonal bracken ferns in damp granite/basalt boulder-lee hollows & flanking woods (0 in arid red sandstone!)
    if lith in ("granite", "basalt"):
        n_f_patches = 12 if lith == "basalt" else 9
        for _pi in range(n_f_patches):
            # Seed near shaded boulder-lee pockets or flanking tree driplines!
            if rockfall.hero_blocks and float(rng.random()) < 0.65:
                hb = rockfall.hero_blocks[int(rng.integers(0, len(rockfall.hero_blocks)))]
                az_f = float(rng.uniform(0.0, 2.0 * math.pi))
                fcx = float(hb.pos[0]) + math.cos(az_f) * (hb.poly.bound_radius_m + 0.55)
                fcz = float(hb.pos[2]) + math.sin(az_f) * (hb.poly.bound_radius_m + 0.55)
            else:
                fcx = float(rng.uniform(-half + 3.0, half - 3.0))
                fcz = float(rng.uniform(cliff.cliff_z0 + 4.5, half - 3.0))
            for _fr in range(int(rng.integers(4, 9))):
                fx_i = fcx + float(rng.normal(0.0, 0.42))
                fz_i = fcz + float(rng.normal(0.0, 0.42))
                if not _clear_understory(fx_i, fz_i):
                    continue
                fy_i = float(terrain.sample_height(fx_i, fz_i, heaved=True)) - 0.015
                up_n = terrain.sample_normal(fx_i, fz_i, heaved=True)
                az_i = float(rng.uniform(0.0, 2.0 * math.pi))
                fq = np.asarray(_quat_from_y_up_axis(_norm3(np.array([0, 1, 0], np.float32) * 0.8 + up_n * 0.2), np.array([math.cos(az_i), 0, math.sin(az_i)], np.float32)), np.float32)
                fern_sites.append((np.array([fx_i, fy_i, fz_i], np.float32), fq, float(rng.uniform(0.75, 1.32)), len(fern_sites) % 2))

    # Sunlit seed-dispersed bunchgrass tufts in open sandy/mineral talus pockets across ALL 3 lithologies!
    n_g_patches = 14 if lith == "sandstone" else 16
    for _gi in range(n_g_patches):
        gcx = float(rng.uniform(-half + 2.5, half - 2.5))
        gcz = float(rng.uniform(cliff.cliff_z0 + 3.0, half - 2.5))
        for _gt in range(int(rng.integers(4, 8))):
            gx_i = gcx + float(rng.normal(0.0, 0.65))
            gz_i = gcz + float(rng.normal(0.0, 0.65))
            if not _clear_understory(gx_i, gz_i):
                continue
            gy_i = float(terrain.sample_height(gx_i, gz_i, heaved=True)) - 0.012
            up_n = terrain.sample_normal(gx_i, gz_i, heaved=True)
            az_i = float(rng.uniform(0.0, 2.0 * math.pi))
            gq = np.asarray(_quat_from_y_up_axis(_norm3(np.array([0, 1, 0], np.float32) * 0.85 + up_n * 0.15), np.array([math.cos(az_i), 0, math.sin(az_i)], np.float32)), np.float32)
            grass_sites.append((np.array([gx_i, gy_i, gz_i], np.float32), gq, float(rng.uniform(0.70, 1.25)), len(grass_sites) % 2))

    return FracturedCliffSceneResult(
        lithology=lith,
        seed=int(seed),
        rockfall=rockfall,
        terrain=terrain,
        tree_snapshots=snaps,
        fern_sites=fern_sites,
        grass_sites=grass_sites,
        water_balance_rel_err=float(max_bal_err),
    )


# ---------------------------------------------------------------------------
# 2. Multi-Lithology Pillar 3 GLB Assembler (`< 75 MB` Shaded & Clay!)
# ---------------------------------------------------------------------------

def _build_cliff_and_boulder_moss_cushions(
    scene: FracturedCliffSceneResult,
    moss_h01: np.ndarray,
    *,
    clay_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract fractal-eroded 3D ODLA moss cushions strictly on damp shaded granite/basalt cliff benches!"""
    if scene.lithology == "sandstone":
        return None
    cliff = scene.rockfall.cliff
    w_pos = cliff.watertight_pos
    w_tri = cliff.watertight_idx.reshape(-1, 3)
    if len(w_tri) == 0:
        return None
    fn = np.cross(w_pos[w_tri[:, 1]] - w_pos[w_tri[:, 0]], w_pos[w_tri[:, 2]] - w_pos[w_tri[:, 0]])
    vn = np.zeros_like(w_pos, dtype=np.float32)
    np.add.at(vn, w_tri[:, 0], fn); np.add.at(vn, w_tri[:, 1], fn); np.add.at(vn, w_tri[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)

    # Moss colonizes flat/gently-sloped damp cliff ledges (`n.y > 0.62`, NOT fresh detachment scars!)
    h_loc = scene.terrain.sample_height(w_pos[:, 0], w_pos[:, 2], heaved=True)
    hag = w_pos[:, 1] - h_loc
    ph_m = float(scene.seed % 89) * 0.27
    col_n = (
        0.50
        + 0.30 * np.sin(w_pos[:, 0] * 0.65 + w_pos[:, 2] * 0.58 + ph_m) * np.cos(w_pos[:, 1] * 0.52 - w_pos[:, 0] * 0.31)
        + 0.22 * np.cos(w_pos[:, 0] * 1.9 - w_pos[:, 2] * 1.7 + ph_m * 1.7)
    ).astype(np.float32)
    suit = (
        np.clip((vn[:, 1] - 0.58) / 0.32, 0.0, 1.0)
        * np.clip((hag - 0.25) / 0.60, 0.0, 1.0)
        * np.clip((cliff.cliff_height_m - 0.8 - w_pos[:, 1]) / 2.2, 0.25, 1.0)
        * (1.0 - np.clip(cliff.fresh_scar_wt * 2.2, 0.0, 1.0))
        * np.clip((col_n - 0.34) / 0.45, 0.0, 1.0)
    )
    keep_t = w_tri[suit[w_tri].mean(axis=1) > 0.32]
    if len(keep_t) < 6:
        return None

    used = np.unique(keep_t)
    remap = np.full(len(w_pos), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    loc_t = remap[keep_t].astype(np.uint32)
    loc_p = w_pos[used].copy()
    loc_n = vn[used].copy()
    loc_s = suit[used].copy()
    nv_l = len(loc_p)

    # Identify boundary vertices -> tuck flush `-6 mm` into rock!
    e0 = np.stack([loc_t[:, 0], loc_t[:, 1]], axis=1)
    e1 = np.stack([loc_t[:, 1], loc_t[:, 2]], axis=1)
    e2 = np.stack([loc_t[:, 2], loc_t[:, 0]], axis=1)
    ed = np.concatenate([e0, e1, e2], axis=0)
    ed.sort(axis=1)
    ek = ed[:, 0].astype(np.int64) * (nv_l + 1) + ed[:, 1].astype(np.int64)
    uk, uc = np.unique(ek, return_counts=True)
    b_edges = uk[uc == 1]
    is_border = np.zeros(nv_l, dtype=bool)
    if len(b_edges) > 0:
        is_border[(b_edges // (nv_l + 1)).astype(np.int32)] = True
        is_border[(b_edges % (nv_l + 1)).astype(np.int32)] = True

    mh_y, mh_x = moss_h01.shape
    loc_uv = np.stack([loc_p[:, 0] / 0.55, loc_p[:, 2] / 0.55], axis=-1).astype(np.float32)
    h_odla = moss_h01[(np.mod(loc_uv[:, 1], 1.0) * (mh_y - 1)).astype(np.int32) % mh_y, (np.mod(loc_uv[:, 0], 1.0) * (mh_x - 1)).astype(np.int32) % mh_x]
    dome = np.clip((loc_s - 0.30) / 0.42, 0.0, 1.0) ** 1.3
    thick = np.where(is_border, -0.008, 0.006 + dome * (0.018 + 0.024 * h_odla))
    loc_p = (loc_p + loc_n * thick[:, None]).astype(np.float32)
    n_m = compute_smooth_normals(loc_p, loc_t.reshape(-1))
    if clay_mode:
        c_m = np.ones((nv_l, 4), dtype=np.float32)
    else:
        mf = np.where(is_border, 0.36, 0.52 + 0.30 * dome + 0.18 * h_odla).astype(np.float32)
        c_m = np.stack([
            np.clip(mf * 0.66, 0.18, 0.72),
            np.clip(mf * 0.74, 0.22, 0.78),
            np.clip(mf * 0.46, 0.14, 0.50),
            np.ones_like(mf),
        ], axis=-1).astype(np.float32)
    return loc_p, n_m, loc_uv, c_m, loc_t.reshape(-1).astype(np.uint32)


def export_fractured_cliff_glb(
    scene: FracturedCliffSceneResult,
    out_glb: Path,
    asset_cache_dir: Path,
    *,
    clay_mode: bool = False,
    rock_tex_res: int = 1024,
    ground_tex_res: int = 1024,
    bark_tex_res: int = 1024,
) -> dict:
    """Assemble the complete Pillar 3 multi-lithology fractured cliff & rockfall scene into `< 75 MB` `.glb`."""
    t0 = time.perf_counter()
    out_glb = Path(out_glb)
    asset_cache_dir = Path(asset_cache_dir)
    asset_cache_dir.mkdir(parents=True, exist_ok=True)

    lith = scene.lithology
    seed = int(scene.seed)
    rng = np.random.default_rng(seed + 9901)
    cliff = scene.rockfall.cliff
    rf = scene.rockfall
    terrain = scene.terrain
    half = 0.5 * terrain.extent_m

    # 1. Load / generate lithology-specific GPU physics PBR rock (+ 16-bit heightmap!), soil, moss & v7b continuum bark maps!
    if lith == "sandstone":
        rock_dir = asset_cache_dir / f"red_slickrock_v6_{rock_tex_res}"
        if not (rock_dir / "red_slickrock_2k_height16.png").is_file():
            gen_red_slickrock(rock_dir, res=rock_tex_res, seed=seed + 101)
        rock_stem = "red_slickrock_2k"
        # Authentic Utah/Zion warm terracotta canyon sand & scree (ZERO dark cracked granite!)
        ground_dir = asset_cache_dir / f"desert_canyon_sand_v6_{ground_tex_res}"
        if not (ground_dir / "desert_canyon_sand_2k_height16.png").is_file():
            gen_desert_canyon_sand(ground_dir, res=ground_tex_res, seed=seed + 202)
        ground_stem = "desert_canyon_sand_2k"
    elif lith == "basalt":
        rock_dir = asset_cache_dir / f"fractured_basalt_v7_{rock_tex_res}"
        if not (rock_dir / "fractured_basalt_2k_height16.png").is_file():
            gen_fractured_basalt_wall(rock_dir, res=rock_tex_res, seed=seed + 101)
        rock_stem = "fractured_basalt_2k"
        ground_dir = asset_cache_dir / f"forest_duff_v5_{ground_tex_res}"
        if not (ground_dir / "forest_duff_2k_height16.png").is_file():
            gen_forest_duff(ground_dir, res=ground_tex_res, seed=seed + 202)
        ground_stem = "forest_duff_2k"
    else:
        rock_dir = asset_cache_dir / f"sierra_granite_v5_{rock_tex_res}"
        if not (rock_dir / "sierra_granite_2k_height16.png").is_file():
            gen_sierra_granite(rock_dir, res=rock_tex_res, seed=seed + 101)
        rock_stem = "sierra_granite_2k"
        ground_dir = asset_cache_dir / f"forest_duff_v5_{ground_tex_res}"
        if not (ground_dir / "forest_duff_2k_height16.png").is_file():
            gen_forest_duff(ground_dir, res=ground_tex_res, seed=seed + 202)
        ground_stem = "forest_duff_2k"

    moss_dir = asset_cache_dir / "velvet_moss_v5_768"
    if not (moss_dir / "velvet_moss_carpet_2k_albedo.png").is_file():
        gen_velvet_moss_carpet(moss_dir, res=768, seed=seed + 333)
    moss_h16 = np.asarray(Image.open(moss_dir / "velvet_moss_carpet_2k_height16.png"), dtype=np.float32)
    moss_h01 = moss_h16 / (65535.0 if moss_h16.max() > 255.0 else 255.0)

    present_species = sorted(set(s.get("bark_species", "ponderosa_pine") for s in scene.tree_snapshots))
    bark_data: dict[str, dict] = {}
    for sp in present_species:
        sp_dir = asset_cache_dir / f"continuum_bark_v7b_{sp}_s{seed % 997}"
        if (sp_dir / "basecolor.png").is_file() and (sp_dir / "height16.png").is_file():
            h16 = np.asarray(Image.open(sp_dir / "height16.png"), dtype=np.float32)
            bark_data[sp] = {"dir": sp_dir, "height_01": h16 / (65535.0 if h16.max() > 255.0 else 255.0)}
        else:
            res_b = solve_continuum_bark_pbr(sp, sp_dir, res=bark_tex_res, sim_res=288, seed=seed + hash(sp) % 1000)
            bark_data[sp] = {"dir": sp_dir, "height_01": res_b["height_01"]}

    pine_org_dir = asset_cache_dir / "organs_pine"
    pine_lib = build_ponderosa_organ_library(pine_org_dir, seed=seed + 301)
    oak_org_dir = asset_cache_dir / "organs_oak"
    oak_lib = build_black_oak_organ_library(oak_org_dir, seed=seed + 401)

    materials: list[dict] = []
    images_png: list[bytes] = []

    h_rock_img = load_height16_img(rock_dir / f"{rock_stem}_height16.png", rock_tex_res)
    h_ground_img = load_height16_img(ground_dir / f"{ground_stem}_height16.png", ground_tex_res)
    h_moss_img = load_height16_img(moss_dir / "velvet_moss_carpet_2k_height16.png", 768)

    tri_scale_cliff = 0.46 if lith == "granite" else (0.38 if lith == "sandstone" else 0.54)
    tri_scale_bould = 0.64 if lith == "granite" else (0.50 if lith == "sandstone" else 0.72)
    disp_cliff = 0.065 if lith == "granite" else (0.052 if lith == "sandstone" else 0.052)
    disp_bould = 0.056 if lith == "granite" else (0.044 if lith == "sandstone" else 0.048)

    if clay_mode:
        c_alb, c_nrm, c_mr = _make_solid_pbr_images((0.50, 0.50, 0.50), 0.84)
        mat_clay = register_pbr_material(materials, images_png, "NeutralClay", c_alb, c_nrm, c_mr, double_sided=True)
        # True conformal geometric micro-displacement in Clay Audit too (proves real jagged BLAS rock silhouettes!)
        mat_cliff = register_pbr_material(
            materials, images_png, f"NeutralClay_CliffDisplaced_{lith}", c_alb, c_nrm, c_mr,
            double_sided=False, normal_scale=0.0, ao_strength=0.0,
            height_img=h_rock_img,
            cybr_surface={
                "triplanar": True,
                "triplanarScale": tri_scale_cliff,
                "triplanarSharpness": 6.5,
                "displacementScale": disp_cliff,
                "displacementMidlevel": 0.50,
                "subdivideEdgeM": 0.085,
                "maxSubdivTris": 240000,
            },
        )
        mat_boulder = register_pbr_material(
            materials, images_png, f"NeutralClay_BoulderDisplaced_{lith}", c_alb, c_nrm, c_mr,
            double_sided=False, normal_scale=0.0, ao_strength=0.0,
            height_img=h_rock_img,
            cybr_surface={
                "triplanar": True,
                "triplanarScale": tri_scale_bould,
                "triplanarSharpness": 6.5,
                "displacementScale": disp_bould,
                "displacementMidlevel": 0.50,
                "subdivideEdgeM": 0.055,
                "maxSubdivTris": 460000,
            },
        )
        mat_talus = mat_clay
        mat_ground = mat_clay
        mat_moss = mat_clay
        mat_bark = {sp: mat_clay for sp in present_species}
        mat_twig = {sp: mat_clay for sp in present_species}
        mat_pine_fol = mat_oak_fol = mat_cedar_fol = mat_fern_blade = mat_fern_stem = mat_grass_live = mat_grass_dry = mat_clay
    else:
        mat_moss = register_pbr_material(
            materials, images_png, "ODLA_RockLedgeMoss",
            _load_rgb(moss_dir / "velvet_moss_carpet_2k_albedo.png", 768),
            _load_rgb(moss_dir / "velvet_moss_carpet_2k_normal.png", 768),
            _load_rgb(moss_dir / "velvet_moss_carpet_2k_mr.png", 512),
            normal_scale=1.35, ao_strength=0.76,
            sheen_color=[0.28, 0.34, 0.14], sheen_roughness=0.58,
            height_img=h_moss_img,
            cybr_surface={
                "triplanar": True,
                "triplanarScale": 1.85,
                "triplanarSharpness": 5.0,
                "stochasticTile": True,
                "pomDepth": 0.014,
                "pomMidlevel": 0.50,
                "pomShadow": True,
                "detailScale": 4.2,
                "detailNormalStrength": 0.40,
                "subsurfaceColor": [0.18, 0.30, 0.07],
                "subsurfaceWeight": 0.22,
            },
        )
        ground_bcf = [1.0, 1.0, 1.0, 1.0]
        mat_ground = register_pbr_material(
            materials, images_png, f"TalusValleyFloor_{lith}",
            _load_rgb(ground_dir / f"{ground_stem}_albedo.png", ground_tex_res),
            _load_rgb(ground_dir / f"{ground_stem}_normal.png", ground_tex_res),
            _load_rgb(ground_dir / f"{ground_stem}_mr.png", 512),
            normal_scale=1.18 if lith == "sandstone" else 1.32, ao_strength=0.76,
            base_color_factor=ground_bcf,
            height_img=h_ground_img,
            cybr_surface={
                "triplanar": True,
                "triplanarScale": 0.52 if lith == "sandstone" else 0.58,
                "triplanarSharpness": 5.0,
                "stochasticTile": True,
                "pomDepth": 0.018,
                "pomMidlevel": 0.50,
                "pomShadow": True,
                "detailScale": 4.8,
                "detailNormalStrength": 0.40,
                "macroBreakup": True,
                "macroBreakupStrength": 0.30,
                "layerMacroScale": 0.12,
            },
        )
        top_layer_cliff = f"TalusValleyFloor_{lith}" if lith == "sandstone" else "ODLA_RockLedgeMoss"
        rock_alb = _load_rgb(rock_dir / f"{rock_stem}_albedo.png", rock_tex_res)
        rock_nrm = _load_rgb(rock_dir / f"{rock_stem}_normal.png", rock_tex_res)
        rock_mr = _load_rgb(rock_dir / f"{rock_stem}_mr.png", 512)
        mat_cliff = register_pbr_material(
            materials, images_png, f"FracturedCliff_{lith}",
            rock_alb, rock_nrm, rock_mr,
            normal_scale=0.98 if lith == "granite" else (0.94 if lith == "sandstone" else 1.08), ao_strength=0.72,
            height_img=h_rock_img,
            cybr_surface={
                "triplanar": True,
                "triplanarScale": tri_scale_cliff,
                "triplanarSharpness": 6.5,
                "stochasticTile": True,
                "displacementScale": disp_cliff,
                "displacementMidlevel": 0.50,
                "subdivideEdgeM": 0.085,
                "maxSubdivTris": 240000,
                "pomDepth": 0.022,
                "pomMidlevel": 0.50,
                "pomShadow": True,
                "detailScale": 5.2,
                "detailNormalStrength": 0.50,
                "heightBlend": True,
                "heightBlendContrast": 0.86,
                "macroBreakup": True,
                "macroBreakupStrength": 0.34,
                "layerMacroScale": 0.14,
                "layerCavityMaterial": f"TalusValleyFloor_{lith}",
                "cavityStrength": 0.44 if lith != "sandstone" else 0.24,
                "layerTopMaterial": top_layer_cliff,
                "topSlopeMin": 0.80 if lith == "sandstone" else 0.76,
                "topSlopeMax": 0.96,
            },
        )
        boulder_cs = {
            "triplanar": True,
            "triplanarScale": tri_scale_bould,
            "triplanarSharpness": 6.5,
            "stochasticTile": True,
            "displacementScale": disp_bould,
            "displacementMidlevel": 0.50,
            "subdivideEdgeM": 0.055,
            "maxSubdivTris": 460000,
            "pomDepth": 0.018,
            "pomMidlevel": 0.50,
            "pomShadow": True,
            "detailScale": 5.5,
            "detailNormalStrength": 0.52,
            "heightBlend": True,
            "heightBlendContrast": 0.86,
            "macroBreakup": True,
            "macroBreakupStrength": 0.30,
            "layerMacroScale": 0.28,
            "layerCavityMaterial": f"TalusValleyFloor_{lith}",
            "cavityStrength": 0.40 if lith != "sandstone" else 0.22,
        }
        # Only granite boulders get patchy upward-facing alpine moss; sandstone gets subtle windblown red sand
        # strictly in deepest horizontal pits (topSlopeMin=0.88), and basalt boulders stay crisp raw dark volcanic rock!
        if lith == "granite":
            boulder_cs.update({"layerTopMaterial": "ODLA_RockLedgeMoss", "topSlopeMin": 0.80, "topSlopeMax": 0.97})
        elif lith == "sandstone":
            boulder_cs.update({"layerTopMaterial": f"TalusValleyFloor_{lith}", "topSlopeMin": 0.88, "topSlopeMax": 0.99})
        mat_boulder = register_pbr_material(
            materials, images_png, f"RockfallHeroBoulders_{lith}",
            rock_alb, rock_nrm, rock_mr,
            normal_scale=1.02 if lith == "granite" else (0.96 if lith == "sandstone" else 1.12), ao_strength=0.72,
            height_img=h_rock_img,
            cybr_surface=boulder_cs,
        )
        mat_talus = register_pbr_material(
            materials, images_png, f"RockfallTalusClast_{lith}",
            rock_alb, rock_nrm, rock_mr,
            normal_scale=1.24, ao_strength=0.74,
            height_img=h_rock_img,
            cybr_surface={
                "triplanar": True,
                "triplanarScale": 0.95,
                "triplanarSharpness": 6.0,
                "stochasticTile": True,
                "pomDepth": 0.014,
                "pomMidlevel": 0.50,
                "pomShadow": True,
                "detailScale": 5.0,
                "detailNormalStrength": 0.44,
                "heightBlend": True,
                "heightBlendContrast": 0.85,
                "macroBreakup": True,
                "macroBreakupStrength": 0.26,
                "layerMacroScale": 0.40,
                "layerCavityMaterial": f"TalusValleyFloor_{lith}",
                "cavityStrength": 0.38 if lith != "sandstone" else 0.26,
            },
        )
        twig_colors = {"ponderosa_pine": (0.14, 0.088, 0.052), "black_oak": (0.11, 0.100, 0.088), "incense_cedar": (0.16, 0.085, 0.048)}
        mat_bark, mat_twig = {}, {}
        for sp in present_species:
            bd = bark_data[sp]["dir"]
            mat_bark[sp] = register_pbr_material(
                materials, images_png, f"ContinuumBark_{sp}",
                _load_rgb(bd / "basecolor.png", bark_tex_res),
                _load_rgb(bd / "normalGL.png", bark_tex_res),
                _load_or_pack_mr(bd / "ao.png", bd / "roughness.png", 512),
                normal_scale=1.18, ao_strength=0.72,
                height_img=load_height16_img(bd / "height16.png", bark_tex_res),
                cybr_surface={
                    "pomDepth": 0.014,
                    "pomMidlevel": 0.50,
                    "pomShadow": True,
                    "detailScale": 5.0,
                    "detailNormalStrength": 0.42,
                    "macroBreakup": True,
                    "macroBreakupStrength": 0.22,
                    "layerMacroScale": 0.45,
                },
            )
            ta, tn, tmr = _make_solid_pbr_images(twig_colors[sp], 0.86)
            mat_twig[sp] = register_pbr_material(materials, images_png, f"WoodyTwig_{sp}", ta, tn, tmr)

        mat_pine_fol = register_pbr_material(
            materials, images_png, "Shrub_PineNeedle_PROSPECT",
            _load_rgb(pine_org_dir / "needle_yr2_mature_albedo.png", 256),
            _load_rgb(pine_org_dir / "needle_yr2_mature_normal.png", 256),
            _load_or_pack_mr(None, pine_org_dir / "needle_yr2_mature_roughness.png", 256, rough_clamp=(0.42, 0.56)),
            double_sided=True, normal_scale=0.85,
            cybr_surface={"thinTranslucency": 0.36, "subsurfaceColor": [0.18, 0.34, 0.07], "subsurfaceWeight": 0.32},
        )
        mat_oak_fol = register_pbr_material(
            materials, images_png, "Shrub_OakLeaf_PROSPECT",
            _load_rgb(oak_org_dir / "leaf_mature_mid_albedo.png", 512),
            _load_rgb(oak_org_dir / "leaf_mature_mid_normal.png", 512),
            _load_or_pack_mr(None, oak_org_dir / "leaf_mature_mid_roughness.png", 512, rough_clamp=(0.40, 0.54)),
            double_sided=True, normal_scale=0.90,
            cybr_surface={"thinTranslucency": 0.44, "subsurfaceColor": [0.22, 0.40, 0.08], "subsurfaceWeight": 0.38},
        )
        cedar_r, _, _, _, _, _ = prospect_d_subcuticle_optics(LeafOpticalTraits(2.05, 58.0, 14.5, 0.0, 0.04, 5.4, 1.30, 0.0, 0.018, 0.018))
        ca, cn, cmr = _make_solid_pbr_images(tuple(float(v) for v in cedar_r), 0.48)
        mat_cedar_fol = register_pbr_material(
            materials, images_png, "Shrub_CedarSpray_PROSPECT", ca, cn, cmr, double_sided=True,
            cybr_surface={"thinTranslucency": 0.34, "subsurfaceColor": [0.18, 0.34, 0.07], "subsurfaceWeight": 0.28},
        )
        fern_r, _, _, _, _, _ = prospect_d_subcuticle_optics(FERN_COHORTS[1][1])
        fa, fn, fmr = _make_solid_pbr_images(tuple(float(v) for v in fern_r), 0.48)
        mat_fern_blade = register_pbr_material(
            materials, images_png, "Shrub_BrackenFern_PROSPECT", fa, fn, fmr, double_sided=True,
            cybr_surface={"thinTranslucency": 0.50, "subsurfaceColor": [0.24, 0.46, 0.09], "subsurfaceWeight": 0.42},
        )
        fsa, fsn, fsmr = _make_solid_pbr_images((0.11, 0.14, 0.045), 0.72)
        mat_fern_stem = register_pbr_material(materials, images_png, "FernStem_Woody", fsa, fsn, fsmr)
        gr_r, _, _, _, _, _ = prospect_d_subcuticle_optics(GRASS_COHORTS[0][1])
        ga, gn, gmr = _make_solid_pbr_images(tuple(float(v) for v in gr_r), 0.50)
        mat_grass_live = register_pbr_material(
            materials, images_png, "Shrub_Bunchgrass_PROSPECT", ga, gn, gmr, double_sided=True,
            cybr_surface={"thinTranslucency": 0.46, "subsurfaceColor": [0.26, 0.42, 0.10], "subsurfaceWeight": 0.36},
        )
        gd_r, _, _, _, _, _ = prospect_d_subcuticle_optics(GRASS_COHORTS[1][1])
        gda, gdn, gdmr = _make_solid_pbr_images(tuple(float(v) for v in gd_r), 0.78)
        mat_grass_dry = register_pbr_material(materials, images_png, "GrassStraw_Dry", gda, gdn, gdmr, double_sided=True)

    builders: list[MeshBuilder] = []

    # 2. Valley Talus Floor + Exact 1:1 Perimeter-Stitched Outer Foothill Apron (ZERO sky-leak crack!)
    b_ground = MeshBuilder("TalusValleyFloor", mat_ground)
    gn = terrain.grid_n
    ax = np.linspace(-half, half, gn, dtype=np.float32)
    gz, gx = np.meshgrid(ax, ax, indexing="ij")
    H_surf = terrain.heaved_height_m.astype(np.float32)
    t_pos = np.stack([gx, H_surf, gz], axis=-1).reshape(-1, 3).astype(np.float32)
    uv_tile_g = 2.4 if lith == "sandstone" else 1.8
    t_uv = np.stack([(gx + half) / uv_tile_g, (gz + half) / uv_tile_g], axis=-1).reshape(-1, 2).astype(np.float32)
    rr, cc = np.meshgrid(np.arange(gn - 1, dtype=np.uint32), np.arange(gn - 1, dtype=np.uint32), indexing="ij")
    a_t = (rr * gn + cc).ravel()
    t_idx = np.concatenate([np.stack([a_t, a_t + gn, a_t + 1], -1), np.stack([a_t + 1, a_t + gn, a_t + gn + 1], -1)], axis=0).reshape(-1).astype(np.uint32)
    t_nrm = compute_smooth_normals(t_pos, t_idx)

    if clay_mode:
        t_col = np.ones((len(t_pos), 4), dtype=np.float32)
    else:
        scree_w = np.clip(rf.scree_depth_map.ravel() / 1.4, 0.0, 1.0)
        scar_w = rf.impact_scar_map.ravel()
        mottle = (0.85 + 0.15 * np.sin(gx.ravel() * 0.45 + gz.ravel() * 0.38 + seed * 0.11)).astype(np.float32)
        if lith == "sandstone":
            # Terracotta tint is baked into `TalusValleyFloor_sandstone.baseColorFactor`, so vertex color modulates brightness & scree/scars!
            r_c = mottle * (0.98 + 0.10 * scree_w - 0.18 * scar_w)
            g_c = mottle * (0.96 + 0.08 * scree_w - 0.18 * scar_w)
            b_c = mottle * (0.94 + 0.06 * scree_w - 0.16 * scar_w)
        elif lith == "basalt":
            # Dark volcanic basaltic scree earth & damp highland soil
            r_c = mottle * (0.58 - 0.14 * scree_w - 0.12 * scar_w)
            g_c = mottle * (0.56 - 0.12 * scree_w - 0.12 * scar_w)
            b_c = mottle * (0.54 - 0.10 * scree_w - 0.10 * scar_w)
        else:
            # Sierra alpine decomposed-granite scree + dark pine forest humus
            r_c = mottle * (0.76 + 0.16 * scree_w - 0.16 * scar_w)
            g_c = mottle * (0.72 + 0.14 * scree_w - 0.16 * scar_w)
            b_c = mottle * (0.66 + 0.12 * scree_w - 0.14 * scar_w)
        t_col = np.stack([np.clip(r_c, 0.20, 1.08), np.clip(g_c, 0.18, 1.04), np.clip(b_c, 0.16, 1.00), np.ones_like(r_c)], axis=-1).astype(np.float32)
    b_ground.add_chunk(t_pos, t_nrm, t_uv, t_idx, t_col)

    # Exact 1:1 perimeter-stitched outer valley apron extending to +-110 m (rises behind cliff & rolls gently in valley!)
    t_col_grid = t_col.reshape(gn, gn, 4)
    perim_x = np.concatenate([ax[:-1], np.full(gn - 1, half, np.float32), ax[::-1][:-1], np.full(gn - 1, -half, np.float32)])
    perim_z = np.concatenate([np.full(gn - 1, -half, np.float32), ax[:-1], np.full(gn - 1, half, np.float32), ax[::-1][:-1]])
    perim_y = np.concatenate([H_surf[0, :-1], H_surf[:-1, -1], H_surf[-1, ::-1][:-1], H_surf[::-1, 0][:-1]])
    perim_c = np.concatenate([t_col_grid[0, :-1], t_col_grid[:-1, -1], t_col_grid[-1, ::-1][:-1], t_col_grid[::-1, 0][:-1]], axis=0)
    px_s = np.append(perim_x, perim_x[0]); pz_s = np.append(perim_z, perim_z[0]); py_s = np.append(perim_y, perim_y[0])
    pc_s = np.concatenate([perim_c, perim_c[0:1]], axis=0)
    n_ap, n_rings = len(px_s), 14
    r_sc = np.geomspace(1.0, 6.8, n_rings).astype(np.float32)
    AX = r_sc[:, None] * px_s[None, :]
    AZ = r_sc[:, None] * pz_s[None, :]
    f_out = np.clip((r_sc - 1.0) / 5.8, 0.0, 1.0)[:, None]
    # Gentle distant foothills behind cliff (-Z) without bare smooth cones poking right next to cliff shoulders!
    back_rise = np.clip((-AZ - half * 0.85) / 42.0, 0.0, 1.0) * (cliff.cliff_height_m * 0.42)
    hill_roll = (
        2.6 * np.sin(AX * 0.042 + seed * 0.13) * np.cos(AZ * 0.038 - seed * 0.09)
        + 1.3 * np.cos(AX * 0.088 + AZ * 0.072)
        + 1.8 * (f_out ** 1.4)
        + back_rise
    ) * (f_out ** 1.05)
    AY = (py_s[None, :] * (1.0 - 0.18 * f_out) + hill_roll).astype(np.float32)
    a_pos = np.stack([AX, AY, AZ], axis=-1).reshape(-1, 3).astype(np.float32)
    a_uv = np.stack([(AX + half) / uv_tile_g, (AZ + half) / uv_tile_g], axis=-1).reshape(-1, 2).astype(np.float32)
    ri_g, ci_g = np.meshgrid(np.arange(n_rings - 1, dtype=np.uint32), np.arange(n_ap - 1, dtype=np.uint32), indexing="ij")
    aa = (ri_g * n_ap + ci_g).ravel()
    a_idx = np.concatenate([np.stack([aa, aa + 1, aa + n_ap], -1), np.stack([aa + 1, aa + n_ap + 1, aa + n_ap], -1)], axis=0).reshape(-1).astype(np.uint32)
    a_nrm = compute_smooth_normals(a_pos, a_idx)
    if float(a_nrm[:, 1].mean()) < 0.0:
        a_idx = a_idx.reshape(-1, 3)[:, ::-1].reshape(-1)
        a_nrm = compute_smooth_normals(a_pos, a_idx)
    if clay_mode:
        a_col = np.ones((len(a_pos), 4), np.float32)
    else:
        bm = (0.85 + 0.15 * np.sin(AX * 0.14 + AZ * 0.11)).astype(np.float32)
        if lith == "sandstone":
            far_c = np.stack([np.clip(bm * 0.92, 0.35, 1.0), np.clip(bm * 0.90, 0.34, 0.98), np.clip(bm * 0.88, 0.32, 0.96), np.ones_like(bm)], axis=-1)
        elif lith == "basalt":
            far_c = np.stack([np.clip(bm * 0.48, 0.2, 0.65), np.clip(bm * 0.47, 0.2, 0.64), np.clip(bm * 0.46, 0.2, 0.64), np.ones_like(bm)], axis=-1)
        else:
            far_c = np.stack([np.clip(bm * 0.58, 0.22, 0.75), np.clip(bm * 0.55, 0.20, 0.72), np.clip(bm * 0.48, 0.18, 0.64), np.ones_like(bm)], axis=-1)
        bf = np.clip((r_sc - 1.0) / 0.65, 0.0, 1.0)[:, None, None]
        a_col = (pc_s[None, :, :] * (1.0 - bf) + far_c * bf).reshape(-1, 4).astype(np.float32)
    b_ground.add_chunk(a_pos, a_nrm, a_uv, a_idx, a_col)
    builders.append(b_ground)

    # 3. Watertight 3D Multi-Lithology Fractured Cliff Massif (single continuous watertight manifold for crack-free
    #    conformal geometric displacement + world-space triplanar + 3D Curvature Weathering + Fresh Detachment Scars!)
    b_cliff = MeshBuilder(f"WatertightFracturedCliff_{lith}", mat_cliff)
    w_pos_c = cliff.watertight_pos
    w_idx_c = cliff.watertight_idx
    w_tri_c = w_idx_c.reshape(-1, 3)
    w_nrm_c = compute_smooth_normals(w_pos_c, w_idx_c)
    w_uv_c = np.stack([w_pos_c[:, 0] * tri_scale_cliff, w_pos_c[:, 1] * tri_scale_cliff], axis=-1).astype(np.float32)
    if clay_mode:
        c_cl = np.ones((len(w_pos_c), 4), dtype=np.float32)
    else:
        weath = compute_rock_weathering_fields(w_pos_c, w_nrm_c, w_tri_c, terrain)
        cav_ao = weath["cavity_ao"]
        edge_w = weath["edge_wear"]
        rain_s = weath["rain_streak"]
        burial = weath["soil_burial"]
        fresh = np.clip(cliff.fresh_scar_wt, 0.0, 1.0)
        band = cliff.strata_band_wt

        if lith == "sandstone":
            # Stratified Navajo canyon banding + dark vertical MnO2 varnish streaks + bright clean terracotta scars!
            r_v = (0.86 + 0.16 * band) * cav_ao * (1.0 + 0.08 * edge_w) * (1.0 - 0.36 * rain_s * (1.0 - fresh))
            g_v = (0.76 + 0.18 * band) * cav_ao * (1.0 + 0.08 * edge_w) * (1.0 - 0.40 * rain_s * (1.0 - fresh))
            b_v = (0.68 + 0.15 * band) * cav_ao * (1.0 + 0.06 * edge_w) * (1.0 - 0.34 * rain_s * (1.0 - fresh))
            r_v = r_v * (1.0 - 0.55 * fresh) + 1.06 * fresh
            g_v = g_v * (1.0 - 0.55 * fresh) + 0.88 * fresh
            b_v = b_v * (1.0 - 0.55 * fresh) + 0.72 * fresh
            r_v = r_v * (1.0 - 0.55 * burial) + 0.62 * burial
            g_v = g_v * (1.0 - 0.60 * burial) + 0.42 * burial
            b_v = b_v * (1.0 - 0.65 * burial) + 0.28 * burial
        elif lith == "basalt":
            # Column-to-column mineral tint + warm rusty iron-oxide weathering vs dark crisp fresh basalt scars!
            r_v = (0.86 + 0.14 * band) * cav_ao * (1.0 + 0.14 * rain_s * (1.0 - fresh))
            g_v = (0.84 + 0.12 * band) * cav_ao * (1.0 + 0.05 * rain_s * (1.0 - fresh))
            b_v = (0.88 + 0.12 * band) * cav_ao * (1.0 - 0.08 * rain_s * (1.0 - fresh))
            r_v = r_v * (1.0 - 0.45 * fresh) + 0.52 * fresh
            g_v = g_v * (1.0 - 0.45 * fresh) + 0.56 * fresh
            b_v = b_v * (1.0 - 0.45 * fresh) + 0.64 * fresh
            r_v = r_v * (1.0 - 0.58 * burial) + 0.28 * burial
            g_v = g_v * (1.0 - 0.60 * burial) + 0.24 * burial
            b_v = b_v * (1.0 - 0.62 * burial) + 0.20 * burial
        else:
            # Sierra Granodiorite: dusty weathered grey-buff + rain streaks + bright fresh pale granite detachment scars!
            r_v = (0.84 + 0.12 * band) * cav_ao * (1.0 + 0.10 * edge_w) * (1.0 - 0.24 * rain_s * (1.0 - fresh))
            g_v = (0.83 + 0.11 * band) * cav_ao * (1.0 + 0.09 * edge_w) * (1.0 - 0.26 * rain_s * (1.0 - fresh))
            b_v = (0.81 + 0.10 * band) * cav_ao * (1.0 + 0.08 * edge_w) * (1.0 - 0.30 * rain_s * (1.0 - fresh))
            r_v = r_v * (1.0 - 0.55 * fresh) + 1.08 * fresh
            g_v = g_v * (1.0 - 0.55 * fresh) + 1.06 * fresh
            b_v = b_v * (1.0 - 0.55 * fresh) + 1.02 * fresh
            r_v = r_v * (1.0 - 0.65 * burial) + 0.30 * burial
            g_v = g_v * (1.0 - 0.68 * burial) + 0.24 * burial
            b_v = b_v * (1.0 - 0.74 * burial) + 0.18 * burial
        c_cl = np.stack([np.clip(r_v, 0.14, 1.12), np.clip(g_v, 0.12, 1.10), np.clip(b_v, 0.10, 1.08), np.ones_like(r_v)], axis=-1).astype(np.float32)
    b_cliff.add_chunk(w_pos_c, w_nrm_c, w_uv_c, w_idx_c, c_cl)
    builders.append(b_cliff)

    # Note: cliff-ledge moss is now composited cleanly via engine 4-layer height-lerp (`layerTopMaterial`)
    # directly onto the conformally-displaced cliff surface (ZERO undisplaced overlay shell seams in Shaded or Clay!).

    # 4. Exact Subdivided Watertight Hero & Dynamically-Shattered Split Boulders (Fresh Cleavage Faces Highlighted!)
    #    Pass `subdiv_passes=1, creased=False` -> 100% continuous welded base polyhedra so engine conformal
    #    subdivision (`subdivideEdgeM=0.055`, `maxSubdivTris=460000`) displaces ALL boulders crack-free!
    b_hero = MeshBuilder(f"RockfallHeroAndSplitBoulders_{lith}", mat_boulder)
    max_open_boulder = 0
    tile_b = 1.25 if lith == "granite" else (3.40 if lith == "sandstone" else 2.85)
    for hb in rf.hero_blocks:
        rp, rn, ru, ri, r_fresh, op_b = build_detailed_polyhedron_render_mesh(
            hb.poly, seed=seed * 31 + hb.block_id * 17 + 5, subdiv_passes=1, tile_m=tile_b, creased=False,
        )
        max_open_boulder = max(max_open_boulder, op_b)
        # Transform from body-local CoM space into final settled 6-DOF world pose `(hb.pos, hb.quat)`!
        qx, qy, qz, qw = map(float, hb.quat)
        R_b = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
        ], dtype=np.float32)
        wp = (rp @ R_b.T) + hb.pos[None, :]
        wn = (rn @ R_b.T).astype(np.float32)
        if clay_mode:
            wc = np.ones((len(wp), 4), dtype=np.float32)
        else:
            h_g = terrain.sample_height(wp[:, 0], wp[:, 2], heaved=True)
            bur = np.exp(-np.maximum(0.0, wp[:, 1] - h_g) / 0.14).astype(np.float32)
            # Subtle per-block lithological mineral variation
            blk_tone = 0.80 + 0.20 * math.sin(hb.block_id * 2.13 + seed * 0.19)
            if lith == "sandstone":
                # Deep rich weathered Navajo burnt-sienna exterior vs crisp cleaner salmon-ochre split face!
                r_c = blk_tone * (0.86 * (1.0 - 0.42 * r_fresh) + 1.02 * r_fresh)
                g_c = blk_tone * (0.68 * (1.0 - 0.42 * r_fresh) + 0.82 * r_fresh)
                b_c = blk_tone * (0.56 * (1.0 - 0.42 * r_fresh) + 0.68 * r_fresh)
                r_c = r_c * (1.0 - 0.45 * bur) + 0.56 * bur
                g_c = g_c * (1.0 - 0.48 * bur) + 0.38 * bur
                b_c = b_c * (1.0 - 0.52 * bur) + 0.25 * bur
            elif lith == "basalt":
                # Fresh broken basalt faces are darker charcoal-slate vs dusty weathered outer column faces!
                r_c = blk_tone * (0.92 * (1.0 - 0.42 * r_fresh) + 0.54 * r_fresh)
                g_c = blk_tone * (0.90 * (1.0 - 0.42 * r_fresh) + 0.58 * r_fresh)
                b_c = blk_tone * (0.94 * (1.0 - 0.42 * r_fresh) + 0.66 * r_fresh)
                r_c = r_c * (1.0 - 0.50 * bur) + 0.26 * bur
                g_c = g_c * (1.0 - 0.52 * bur) + 0.24 * bur
                b_c = b_c * (1.0 - 0.54 * bur) + 0.22 * bur
            else:
                # Sierra granite: weathered multi-tone grey-buff exterior vs crisp bright fresh split interior face!
                r_c = blk_tone * (0.86 * (1.0 - 0.52 * r_fresh) + 1.14 * r_fresh)
                g_c = blk_tone * (0.85 * (1.0 - 0.52 * r_fresh) + 1.12 * r_fresh)
                b_c = blk_tone * (0.82 * (1.0 - 0.52 * r_fresh) + 1.08 * r_fresh)
                r_c = r_c * (1.0 - 0.56 * bur) + 0.28 * bur
                g_c = g_c * (1.0 - 0.58 * bur) + 0.22 * bur
                b_c = b_c * (1.0 - 0.62 * bur) + 0.16 * bur
            wc = np.stack([np.clip(r_c, 0.16, 1.14), np.clip(g_c, 0.14, 1.12), np.clip(b_c, 0.12, 1.10), np.ones_like(r_c)], axis=-1).astype(np.float32)
        b_hero.add_chunk(wp, wn, ru, ri, wc)
    if b_hero._vcount > 0:
        builders.append(b_hero)

    # 5. Instanced Lithology-Specific Cleaved Talus Cobbles & Fine Shattered Scree (6 prototypes!)
    prototypes: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    instances: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    p_idx_talus: list[int] = []
    for tk in range(6):
        pn_t, pd_t = _generate_lithology_block_planes(lith, 1.0, np.random.default_rng(seed * 29 + tk * 97 + 11))
        poly_t, _ = build_fractured_polyhedron(pn_t, pd_t, lithology=lith)
        if poly_t is None:
            continue
        rp, rn, ru, ri, _, _ = build_detailed_polyhedron_render_mesh(poly_t, seed=seed + tk * 53, subdiv_passes=1, tile_m=2.2)
        # Normalize unit bounding extents cleanly so `rf.talus_scale` controls exact metric size!
        ext_t = np.maximum(np.abs(rp).max(axis=0), 1e-4)
        rp = (rp / ext_t[None, :]).astype(np.float32)
        if clay_mode:
            rc = np.ones((len(rp), 4), dtype=np.float32)
        else:
            bur_t = np.clip((0.15 - rp[:, 1]) / 1.0, 0.0, 1.0)
            tone_t = 0.72 + 0.06 * tk
            if lith == "sandstone":
                rgb_t = (tone_t * 0.88, tone_t * 0.68, tone_t * 0.54)
            elif lith == "basalt":
                rgb_t = (tone_t * 0.86, tone_t * 0.86, tone_t * 0.90)
            else:
                # 6 authentic Sierra granodiorite / hornfels / buff scree tones
                gr_pals = [(0.92, 0.88, 0.82), (0.80, 0.82, 0.84), (0.50, 0.49, 0.50), (0.95, 0.82, 0.70), (0.68, 0.62, 0.54), (0.76, 0.74, 0.70)]
                rgb_t = gr_pals[tk % len(gr_pals)]
            rc = np.stack([
                np.clip(rgb_t[0] * (1.0 - 0.52 * bur_t) + 0.28 * bur_t, 0.16, 1.06),
                np.clip(rgb_t[1] * (1.0 - 0.55 * bur_t) + 0.22 * bur_t, 0.14, 1.04),
                np.clip(rgb_t[2] * (1.0 - 0.60 * bur_t) + 0.16 * bur_t, 0.12, 1.02),
                np.ones_like(bur_t),
            ], axis=-1).astype(np.float32)
        p_idx_talus.append(len(prototypes))
        prototypes.append((f"Proto_TalusClast_{lith}_{tk}", mat_talus, rp, rn, ru, rc, ri))

    for k in range(len(rf.talus_pos)):
        pid = p_idx_talus[int(rf.talus_proto[k]) % len(p_idx_talus)]
        instances.append((pid, rf.talus_pos[k], rf.talus_quat[k], rf.talus_scale[k]))

    # 6. Coupled Flank Trees (`continuum_bark_v7b` + Solid 3D PROSPECT-D Foliage) + Clonal Ferns & Bunchgrass!
    p_idx_pine, p_idx_oak, p_idx_cedar = [], [], []
    if "ponderosa_pine" in present_species:
        for k, pr in enumerate(_build_pine_shoot_cluster_protos(pine_lib, seed)):
            p_idx_pine.append(len(prototypes)); prototypes.append((f"Proto_PineShoot_{k}", mat_pine_fol, *pr))
    if "black_oak" in present_species:
        for k, pr in enumerate(_build_oak_rosette_cluster_protos(oak_lib, seed)):
            p_idx_oak.append(len(prototypes)); prototypes.append((f"Proto_OakRosette_{k}", mat_oak_fol, *pr))
    if "incense_cedar" in present_species:
        for k, pr in enumerate(_build_cedar_spray_cluster_protos(seed)):
            p_idx_cedar.append(len(prototypes)); prototypes.append((f"Proto_CedarSpray_{k}", mat_cedar_fol, *pr))

    bark_builders = {sp: MeshBuilder(f"FlankTrees_{sp}", mat_bark[sp]) for sp in present_species}
    twig_builders = {sp: MeshBuilder(f"FlankTwigs_{sp}", mat_twig[sp]) for sp in present_species}
    for ti, skel in enumerate(scene.tree_snapshots):
        sp = skel.get("bark_species", "ponderosa_pine")
        orig = np.asarray(skel["origin"], dtype=np.float32)
        h_orig = float(terrain.sample_height(float(orig[0]), float(orig[2]), heaved=True))
        cm = build_cambium_manifold_and_twigs(
            skel["pos"], skel["par"], skel["rads"], skel["ord"], skel["dead"], skel["buttress_chains"],
            bark_data[sp]["height_01"], bark_depth_mm=10.5, r_manifold_min=0.028, voxel_m=0.028,
            y_ground=h_orig, tile_m=1.55 if sp == "ponderosa_pine" else 1.08,
            twig_sub_per_seg=1, twig_max_sides=4, twig_min_r_m=0.005,
        )
        m_col = np.ones((len(cm.manifold_pos), 4), np.float32) if clay_mode else np.broadcast_to(np.array([0.88, 0.86, 0.84, 1.0], np.float32), (len(cm.manifold_pos), 4)).copy()
        tw_col = np.ones((len(cm.twigs_pos), 4), np.float32) if clay_mode else np.broadcast_to(np.array([0.82, 0.80, 0.76, 1.0], np.float32), (len(cm.twigs_pos), 4)).copy()
        bark_builders[sp].add_chunk(cm.manifold_pos, cm.manifold_nrm, cm.manifold_uv, cm.manifold_idx, m_col)
        if len(cm.twigs_pos) > 0:
            twig_builders[sp].add_chunk(cm.twigs_pos, cm.twigs_nrm, cm.twigs_uv, cm.twigs_idx, tw_col)

        pos_s, par_s, ord_s, dead_s, par_q, live_s = skel["pos"], skel["par"], skel["ord"], skel["dead"], skel["par_light"], skel["live_mask"]
        cand = np.nonzero((~dead_s) & (par_s >= 0) & (ord_s >= 2) & live_s & (par_q >= 0.08))[0]
        if len(cand) > 1200:
            cand = rng.choice(cand, size=1200, replace=False)
        if len(cand) > 0:
            p_c, p_p = pos_s[cand], pos_s[par_s[cand]]
            dirs = p_c - p_p
            dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-5)
            p_list = p_idx_pine if sp == "ponderosa_pine" else (p_idx_oak if sp == "black_oak" else p_idx_cedar)
            quats = _quats_from_y_up_axes(dirs * 0.75 + np.array([0.0, 0.25, 0.0], np.float32), np.array([0.0, 1.0, 0.0], np.float32))
            scls = rng.uniform(1.0, 1.48, len(cand)).astype(np.float32)
            for k in range(len(cand)):
                att = p_p[k] * 0.3 + p_c[k] * 0.7
                sc = float(scls[k])
                instances.append((p_list[k % len(p_list)], att.astype(np.float32), quats[k], np.array([sc, sc, sc], np.float32)))

    for sp in present_species:
        if bark_builders[sp]._vcount > 0:
            builders.append(bark_builders[sp])
        if twig_builders[sp]._vcount > 0:
            builders.append(twig_builders[sp])

    # Ferns & bunchgrass
    if scene.fern_sites:
        fern_b, fern_s = [], []
        for fk in range(2):
            fm = build_bracken_fern_frond(np.random.default_rng(seed + 8100 + fk), FERN_COHORTS[fk][0])
            fb, fs = fm["blade"], fm["stem"]
            fern_b.append(len(prototypes)); prototypes.append((f"Proto_FernBlade_{fk}", mat_fern_blade, fb["pos"], fb["nrm"], fb["uv"], np.ones((len(fb["pos"]), 4), np.float32), fb["idx"]))
            fern_s.append(len(prototypes)); prototypes.append((f"Proto_FernStem_{fk}", mat_fern_stem, fs["pos"], fs["nrm"], fs["uv"], np.ones((len(fs["pos"]), 4), np.float32), fs["idx"]))
        for fp, fq, fsc, fid in scene.fern_sites:
            sc_v = np.array([fsc, fsc, fsc], np.float32)
            instances.append((fern_b[fid % len(fern_b)], fp, fq, sc_v))
            instances.append((fern_s[fid % len(fern_s)], fp, fq, sc_v))

    if scene.grass_sites:
        gr_l, gr_d = [], []
        for gk in range(2):
            gm = build_sierra_bunchgrass_tussock(np.random.default_rng(seed + 8200 + gk), n_live=28, n_dry=22, n_culms=4)
            gl, gd = gm["live"], gm["dry"]
            gr_l.append(len(prototypes)); prototypes.append((f"Proto_GrassLive_{gk}", mat_grass_live, gl["pos"], gl["nrm"], gl["uv"], np.ones((len(gl["pos"]), 4), np.float32), gl["idx"]))
            gr_d.append(len(prototypes)); prototypes.append((f"Proto_GrassDry_{gk}", mat_grass_dry, gd["pos"], gd["nrm"], gd["uv"], np.ones((len(gd["pos"]), 4), np.float32), gd["idx"]))
        for gp, gq, gsc, gid in scene.grass_sites:
            sc_v = np.array([gsc, gsc, gsc], np.float32)
            instances.append((gr_l[gid % len(gr_l)], gp, gq, sc_v))
            instances.append((gr_d[gid % len(gr_d)], gp, gq, sc_v))

    proto_builders = []
    for pname, pmat, pp, pn, pu, pc, pi in prototypes:
        pb = MeshBuilder(pname, pmat, recenter=False)
        pb.add_chunk(pp, pn, pu, pi, pc)
        proto_builders.append(pb)

    inst_list = [
        (int(pi), [float(v) for v in tr], [float(v) for v in rq], [float(v) for v in sc])
        for (pi, tr, rq, sc) in instances
    ]
    glb_stats = write_glb(builders, proto_builders, inst_list, materials, images_png, out_glb, dedup_images=True, weld_exploded=True)
    glb_stats.update({
        "build_s": round(time.perf_counter() - t0, 2),
        "lithology": lith,
        "cliff_open_edges": int(cliff.open_boundary_edges),
        "cliff_overhang_frac": round(float(cliff.overhang_area_frac), 4),
        "max_boulder_open_edges": int(max_open_boulder),
        "n_initial_blocks": int(rf.n_initial_blocks),
        "n_final_hero_blocks": len(rf.hero_blocks),
        "n_dynamic_splits": int(rf.n_dynamic_splits),
        "n_stacked_blocks": int(rf.n_stacked_blocks),
        "vol_conservation_rel_err": round(float(rf.volume_conservation_rel_err), 6),
        "mean_runout_large_m": round(float(rf.mean_runout_large_m), 2),
        "mean_runout_small_m": round(float(rf.mean_runout_small_m), 2),
        "talus_repose_deg": round(float(rf.talus_repose_deg), 1),
        "hero_p95_clear_mm": round(float(rf.hero_p95_clear_mm), 2),
        "clay_mode": bool(clay_mode),
    })
    return glb_stats


# ---------------------------------------------------------------------------
# 3. Unconstrained Emergent Camera Suite & Fast Vulkan RT Verification Harness
# ---------------------------------------------------------------------------

def compute_fractured_cliff_cameras(scene: FracturedCliffSceneResult) -> dict[str, dict]:
    """Derive 6 unconstrained, line-of-sight-cleared cameras strictly from solved split pairs & carved scars!"""
    rf = scene.rockfall
    cliff = rf.cliff
    terrain = scene.terrain
    half = 0.5 * terrain.extent_m
    tree_xy = [(float(s["origin"][0]), float(s["origin"][2]), float(s["dbh_m"])) for s in scene.tree_snapshots]

    def _clear_cam_los(cand_xyz: list[float], tgt_xyz: np.ndarray) -> float:
        """Return minimum signed clearance of camera & sightline ray from trees, cliff SDF, and large boulders."""
        p0 = np.asarray(cand_xyz, np.float32)
        min_cl = 10.0
        for t_f in (0.0, 0.25, 0.50, 0.75):
            pt = p0 * (1.0 - t_f) + tgt_xyz * t_f
            # Never clip or hide behind ANY flanking tree trunk!
            for tx, tz, tdbh in tree_xy:
                d_tr = math.hypot(float(pt[0]) - tx, float(pt[2]) - tz) - (0.5 * tdbh + (1.4 if t_f == 0.0 else 0.85))
                min_cl = min(min_cl, d_tr)
            if t_f <= 0.5:
                phi_c = float(cliff.eval_sdf(pt[None, :])[0])
                min_cl = min(min_cl, phi_c - 0.8)
        return min_cl

    def _pick_clear_view(tgt_xyz: np.ndarray, base_dx: float, base_dz: float, elev_m: float) -> list[float]:
        best_p = None
        best_sc = -1e9
        for ang_deg in (0.0, -14.0, 14.0, -28.0, 28.0, -42.0, 42.0):
            a = math.radians(ang_deg)
            ca, sa = math.cos(a), math.sin(a)
            dx = base_dx * ca - base_dz * sa
            dz = base_dx * sa + base_dz * ca
            cx = float(np.clip(tgt_xyz[0] + dx, -half + 1.6, half - 1.6))
            cz = float(np.clip(tgt_xyz[2] + dz, cliff.cliff_z0 + 3.2, half - 1.6))
            cy = float(terrain.sample_height(cx, cz, heaved=True)) + elev_m
            cand = [cx, cy, cz]
            cl = _clear_cam_los(cand, tgt_xyz)
            sc = min(cl, 2.5) - abs(ang_deg) * 0.015
            if sc > best_sc:
                best_sc = sc
                best_p = cand
        return best_p if best_p is not None else [float(tgt_xyz[0] + base_dx), float(tgt_xyz[1] + elev_m), float(tgt_xyz[2] + base_dz)]

    # 1. Target A: Largest dynamically shattered complementary split-boulder pair (`split_pair_id > 0`)!
    by_pair: dict[int, list] = {}
    for hb in rf.hero_blocks:
        if hb.poly.split_pair_id > 0:
            by_pair.setdefault(hb.poly.split_pair_id, []).append(hb)
    best_pair = None
    best_score = -1e9
    for pid, grp in by_pair.items():
        if len(grp) >= 2:
            sep = float(np.linalg.norm(grp[0].pos - grp[1].pos))
            vol_s = sum(g.poly.volume_m3 for g in grp)
            sc = vol_s * 3.0 - max(0.0, sep - 2.6) * 0.45
            if sc > best_score:
                best_score = sc
                best_pair = grp
    if best_pair is not None:
        split_tgt = 0.5 * (best_pair[0].pos + best_pair[1].pos)
        sep_d = float(np.linalg.norm(best_pair[0].pos - best_pair[1].pos))
        split_dist = float(np.clip(3.2 + 0.85 * sep_d, 3.6, 6.4))
    elif rf.hero_blocks:
        hb0 = max(rf.hero_blocks, key=lambda h: h.poly.volume_m3)
        split_tgt = hb0.pos.copy()
        split_dist = 4.2
    else:
        split_tgt = np.array([0.0, float(terrain.sample_height(0.0, 2.0)), 2.0], np.float32)
        split_dist = 4.5

    cam_split = _pick_clear_view(split_tgt, -split_dist * 0.42, split_dist * 0.90, 1.85)

    # 2. Target B: Most prominent fresh carved overhang detachment socket (`wave == 2`) on the cliff wall!
    recent = [b for b in cliff.detached_blocks if b.release_wave == 2] or cliff.detached_blocks
    if recent:
        scar_b = min(recent, key=lambda b: abs(float(b.center_xyz[0])) + abs(float(b.center_xyz[1]) - cliff.cliff_height_m * 0.52) * 0.5)
        scar_tgt = scar_b.center_xyz.copy()
    else:
        scar_tgt = np.array([0.0, cliff.cliff_height_m * 0.52, cliff.cliff_z0], np.float32)
    cam_scar = _pick_clear_view(scar_tgt, 3.4, 9.6, 2.5)

    # 3. Overview 1 (Left-3/4 wide) & Overview 4 (Right-3/4 opposite flank) strictly cleared of flanking trunks!
    cliff_mid_tgt = np.array([0.0, float(cliff.cliff_height_m * 0.36), float(cliff.cliff_z0 + 1.4)], np.float32)
    cam_ov1 = _pick_clear_view(cliff_mid_tgt, -8.5, 14.5, 4.2)
    cam_ov2 = _pick_clear_view(cliff_mid_tgt, 9.2, 13.8, 4.4)

    return {
        "01_cliff_talus_overview": {
            "pos": cam_ov1,
            "tgt": [float(cliff_mid_tgt[0]), float(cliff_mid_tgt[1]), float(cliff_mid_tgt[2])],
            "focal_mm": 28.0,
            "label": f"1. 3D Fractured Cliff & Graded Talus ({scene.lithology})",
        },
        "02_split_boulder_impact_macro": {
            "pos": cam_split,
            "tgt": [float(split_tgt[0]), float(split_tgt[1]) + 0.12, float(split_tgt[2])],
            "focal_mm": 38.0,
            "label": "2. Dynamically Shattered Split-Boulder Macro",
        },
        "03_overhang_scar_macro": {
            "pos": cam_scar,
            "tgt": [float(scar_tgt[0]), float(scar_tgt[1]), float(scar_tgt[2])],
            "focal_mm": 36.0,
            "label": "3. 3D Overhang & Fresh Detachment Scar Macro",
        },
        "04_opposite_azimuth_360": {
            "pos": cam_ov2,
            "tgt": [float(cliff_mid_tgt[0]), float(cliff_mid_tgt[1]), float(cliff_mid_tgt[2])],
            "focal_mm": 28.0,
            "label": "4. Opposite Flank View (360 Invariance)",
        },
        "05_clay_cliff_overhang_audit": {
            "pos": cam_scar,
            "tgt": [float(scar_tgt[0]), float(scar_tgt[1]), float(scar_tgt[2])],
            "focal_mm": 36.0,
            "label": "5. Clay Audit: Watertight 3D Overhangs & Scars",
        },
        "06_clay_talus_stacking_audit": {
            "pos": cam_split,
            "tgt": [float(split_tgt[0]), float(split_tgt[1]) + 0.12, float(split_tgt[2])],
            "focal_mm": 38.0,
            "label": "6. Clay Audit: 6-DOF Split & Stacked Polyhedra",
        },
    }


def render_fractured_cliff_rt(
    scene: FracturedCliffSceneResult,
    out_dir: Path,
    asset_cache_dir: Path,
    *,
    width: int = 960,
    height: int = 600,
    spp: int = 48,
    light_key: str = "golden_afternoon",
) -> dict:
    """Export shaded + clay GLBs (`< 75 MB`) and render all 6 views via `cybrvybe-engine` Vulkan RT."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "views"
    raw_dir.mkdir(parents=True, exist_ok=True)

    light = WORLD_LIGHTS[light_key]
    sun_xyz = tuple(float(c) for c in light.sun_dir.split(","))
    sun_rgb = tuple(float(c) for c in light.sun_color.split(","))
    hdr_path = asset_cache_dir / f"sky_{light_key}.hdr"
    if not hdr_path.is_file():
        synthesize_sky_hdr(hdr_path, preset_key=light_key, sun_dir_xyz=sun_xyz, sun_color_rgb=sun_rgb)
    env_int = SKY_ENV_INTENSITY[light_key]

    shaded_glb = out_dir / f"cliff_rockfall_{scene.lithology}_seed{scene.seed}.glb"
    clay_glb = out_dir / f"cliff_rockfall_{scene.lithology}_seed{scene.seed}_clay.glb"

    shaded_stats = export_fractured_cliff_glb(scene, shaded_glb, asset_cache_dir, clay_mode=False)
    clay_stats = export_fractured_cliff_glb(scene, clay_glb, asset_cache_dir, clay_mode=True)
    cams = compute_fractured_cliff_cameras(scene)

    shot_times: dict[str, float] = {}
    panels: list[tuple[str, Path]] = []

    with ReferenceDaemonSession(
        shaded_glb, light, width=width, height=height, env_map_path=hdr_path, env_intensity=env_int,
    ) as sess:
        startup_s = sess.startup_s
        for key in (
            "01_cliff_talus_overview",
            "02_split_boulder_impact_macro",
            "03_overhang_scar_macro",
            "04_opposite_azimuth_360",
        ):
            c = cams[key]
            png_p = raw_dir / f"{key}.png"
            dt_s = sess.render_shot(c["pos"], c["tgt"], c["focal_mm"], png_p, spp)
            shot_times[key] = round(dt_s, 2)
            panels.append((f"{c['label']} ({dt_s:.1f}s)", png_p))
            print(f"  [Vulkan RT] {key}: {dt_s:.2f}s ({width}x{height} @ {spp} spp)", flush=True)

    with ReferenceDaemonSession(
        clay_glb, WORLD_LIGHTS["clear_day"], width=width, height=height, env_map_path=hdr_path, env_intensity=env_int * 1.15,
    ) as sess_c:
        for key in ("05_clay_cliff_overhang_audit", "06_clay_talus_stacking_audit"):
            c = cams[key]
            png_p = raw_dir / f"{key}.png"
            dt_s = sess_c.render_shot(c["pos"], c["tgt"], c["focal_mm"], png_p, spp)
            shot_times[key] = round(dt_s, 2)
            panels.append((f"{c['label']} ({dt_s:.1f}s)", png_p))
            print(f"  [Vulkan RT Clay] {key}: {dt_s:.2f}s", flush=True)

    sheet_path = out_dir / f"cliff_rockfall_{scene.lithology}_seed{scene.seed}_sheet.png"
    banner = (
        f"Simulature Pillar 3: 3D Fracture & 6-DOF Rockfall ({scene.lithology.upper()}, Seed {scene.seed}, "
        f"{shaded_stats['mb']:.1f} MB, open={shaded_stats['cliff_open_edges']}, overhang={shaded_stats['cliff_overhang_frac']*100:.1f}%, "
        f"splits={shaded_stats['n_dynamic_splits']}, vol_err={shaded_stats['vol_conservation_rel_err']:.2e}, "
        f"runout L={shaded_stats['mean_runout_large_m']:.1f}m > S={shaded_stats['mean_runout_small_m']:.1f}m)"
    )
    save_multiview_sheet(panels, sheet_path, cols=3, tile_size=(720, 450), banner=banner)

    report = {
        "lithology": scene.lithology,
        "seed": int(scene.seed),
        "shaded_glb": shaded_stats,
        "clay_glb_mb": clay_stats["mb"],
        "daemon_startup_s": round(startup_s, 2),
        "shot_times_s": shot_times,
        "max_shot_s": max(shot_times.values()),
        "water_balance_rel_err": scene.water_balance_rel_err,
        "sheet_path": str(sheet_path),
    }
    (out_dir / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = [
    "FracturedCliffSceneResult",
    "compute_fractured_cliff_cameras",
    "export_fractured_cliff_glb",
    "render_fractured_cliff_rt",
    "simulate_fractured_cliff_scene",
]
