"""Real-Scale (1:1 m) Living Biome World Assembler & 6-View Vulkan RT Renderer.

Converts any ecologically simulated `BiomeSimState` into a real-scale (80-100 m) glTF 2.0
world with:
  - 2048x2048 height-blended tiled Simulature CUDA terrain materials (crisp even at 0.45 m macro!)
  - Real terrain-following sloped refractive optical water (KHR transmission + IOR 1.333 + Beer-Lambert)
  - Grounded weathered geological boulders & simulated fallen nurse logs
  - Per-individual biomechanically grown 3D trees coupled directly to simulated wind, phototropic
    light gaps, moisture stress, and wildfire snags
  - Hardware-instanced biophysical cacti, succulents, tropicals, ferns, wildflowers & fungi with
    supersampled cuticle/leaf/gill PBR+Normal maps and backlit RT foliage translucency!
"""
from __future__ import annotations

import copy
import dataclasses
import io
import math
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from simulature.climate.weather_fields import synthesize_water_pbr
from simulature.ecology.biome_engine import BiomeSimState, PlantIndividual
from simulature.flora.botanical_atlases import (
    build_global_bough_prototypes,
    make_cactus_and_plant_pbr_maps,
    make_global_tree_atlases,
)
from simulature.flora.botanical_plants import SUPPORTED_BOTANICAL_PLANTS, build_botanical_plant
from simulature.flora.ground_cover import (
    build_3d_fallen_leaf_carpet_variants,
    build_3d_moss_cushion_variants,
    build_fallen_deadwood_variants,
    build_fallen_leaf_mound_variants,
    build_fallen_needle_duff_variants,
    build_grass_hierarchy_prototypes,
    build_ground_pebble_cluster_variants,
    build_herb_hierarchy_prototypes,
    compile_adaptive_ground_placement,
)
from simulature.flora.foliage import (
    build_botanical_bough_prototypes,
    build_understory_flora_variants,
    make_botanical_foliage_atlases,
)
from simulature.flora.tree_builder import (
    SUPPORTED_TREE_SPECIES,
    TREE_MATERIAL_MAP,
    apply_biophysical_crown_shyness_to_trees,
    build_species_tree,
)
from simulature.matter import (
    gen_alpine_snow_crust,
    gen_architectural_glass,
    gen_ashlar_limestone,
    gen_asphalt_weathered,
    gen_broadleaf_litter,
    gen_brushed_stainless,
    gen_cast_iron,
    gen_weathered_brick,
    gen_coastal_sand,
    gen_coastal_sandstone,
    gen_cobblestone_pavers,
    gen_columnar_basalt,
    gen_concrete_broom,
    gen_forest_duff,
    gen_glacial_blue_ice,
    gen_karst_travertine,
    gen_mudflat_clay,
    gen_pahoehoe_lava,
    gen_red_slickrock,
    gen_river_cobbles,
    gen_sierra_granite,
    gen_velvet_moss_carpet,
)
from simulature.matter.bark import BARK_PRESETS, BarkRecipe, generate_bark_pbr
from simulature.terrain import (
    build_alpine_crag_proto,
    build_cleaved_rock_proto,
    build_coastal_driftwood_proto,
    build_columnar_basalt_cluster_proto,
    build_sandstone_buttress_proto,
    build_terrain_water_mesh,
    build_urban_parked_vehicle_proto,
    build_urban_storefront_props_proto,
    build_volumetric_cliff_overhangs,
    build_waterfall_cliff_ledge_proto,
    build_waterfall_column_mesh,
    compute_surf_swash_fields,
    load_material_tile_pack,
    sample_outer_watershed_height,
    simulate_outer_watershed_terrain,
    simulate_rockfall_6dof_dem,
    solve_shallow_water_gpu,
    synthesize_froth_alpha,
    synthesize_terrain_splat_pbr,
    upsample_corner_aligned,
    whitewater_coverage,
)
from simulature.validate import (
    audit_3d_lookdev_render,
    audit_groundcover_root_contacts,
    audit_terrain_pbr_physics,
    audit_world_glb_integrity,
)
from simulature.world.cameras import CameraShot, compute_biome_six_views, sample_height_yup
from simulature.world.gltf_io import (
    SKY_ENV_INTENSITY,
    png_bytes_from_img,
    WORLD_LIGHTS,
    MeshBuilder,
    compute_smooth_normals,
    lin_to_srgb_u8,
    register_pbr_material,
    run_world_rt_shots,
    save_multiview_sheet,
    write_glb,
)


def _sim_to_yup(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


_MATERIAL_GENERATORS = {
    "sierra_granite_2k":       gen_sierra_granite,
    "coastal_sandstone_2k":    gen_coastal_sandstone,
    "river_cobbles_2k":        gen_river_cobbles,
    "forest_duff_2k":          gen_forest_duff,
    "mudflat_clay_2k":         gen_mudflat_clay,
    "alpine_snow_crust_2k":    gen_alpine_snow_crust,
    "coastal_sand_2k":         gen_coastal_sand,
    "asphalt_weathered_2k":    gen_asphalt_weathered,
    "concrete_broom_2k":       gen_concrete_broom,
    "columnar_basalt_2k":      gen_columnar_basalt,
    "pahoehoe_lava_2k":        gen_pahoehoe_lava,
    "red_slickrock_2k":        gen_red_slickrock,
    "glacial_blue_ice_2k":     gen_glacial_blue_ice,
    "karst_travertine_2k":     gen_karst_travertine,
    "broadleaf_litter_2k":     gen_broadleaf_litter,
    "velvet_moss_carpet_2k":   gen_velvet_moss_carpet,
    "cobblestone_pavers_2k":   gen_cobblestone_pavers,
    "ashlar_limestone_2k":     gen_ashlar_limestone,
    "brushed_stainless_2k":    gen_brushed_stainless,
    "architectural_glass_2k":  gen_architectural_glass,
    "weathered_brick_2k":      gen_weathered_brick,
    "cast_iron_2k":            gen_cast_iron,
}


_MAT_CACHE_VER = "v12_wave9_final"
_BARK_CACHE_VER = "v12_rhytidome_bark"


# Materials whose features have a recognisable absolute size are mapped at the physical tile their generator simulated
# (mudflat: 0.9 m, forest duff: 0.95 m, broadleaf litter: 1.05 m); the rest use the layer defaults.
_MATERIAL_TILE_M: dict[str, float] = {
    "mudflat_clay_2k": 0.9,
    "forest_duff_2k": 0.95,
    "broadleaf_litter_2k": 1.05,
}


def ensure_material_pack(cache_dir: Path, stem: str, res: int = 1024) -> Path:
    """Ensure a Simulature CUDA material triplet exists in `cache_dir` (version-stamped against stale caches)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ver_file = cache_dir / ".cache_version"
    cur_ver = ver_file.read_text(encoding="utf-8").strip() if ver_file.is_file() else ""
    if cur_ver != _MAT_CACHE_VER:
        for suf in ("_albedo.png", "_normal.png", "_mr.png"):
            for old_p in cache_dir.glob(f"*{suf}"):
                old_p.unlink(missing_ok=True)
        ver_file.write_text(_MAT_CACHE_VER + "\n", encoding="utf-8")
    if all((cache_dir / f"{stem}{suf}").is_file() for suf in ("_albedo.png", "_normal.png", "_mr.png")):
        return cache_dir
    fn = _MATERIAL_GENERATORS[stem]
    # `architectural.py` generators (`coastal_sand`, `asphalt_weathered`, `concrete_broom`) accept `(out_dir, res=...)`
    fn(cache_dir, res=res)
    return cache_dir


def _stable_seed(key: str, mod: int = 997) -> int:
    return zlib.crc32(key.encode("utf-8")) % mod


# Snow-covered share of each evergreen spray atlas in winter. ~0.25 would match the mean linear albedo of the frosted 3D
# pine needles (0.19, 0.23, 0.18); the values are higher because these cards also transmit light, which adds green.
# Tuned by eye on renders of yosemite_valley (winter).
_WINTER_SNOW_COVER: dict[str, float] = {"cedar": 0.32, "redwood": 0.32}

_SAFE_BARK_GENUS: dict[str, str] = {
    "ponderosa_pine":      "Ponderosa",
    "incense_cedar":       "Calocedrus",
    "black_oak":           "Quercus",
    "white_alder":         "Alnus",
    "coast_redwood":       "Sequoia",
    "quaking_aspen":       "Populus",
    "weeping_willow":      "Salix",
    "japanese_red_maple":  "Acer",
    "savanna_acacia":      "Vachellia",
    "red_mangrove":        "Rhizophora",
    "california_fan_palm": "Washingtonia",
}


# Material names decide how the engine shades a leaf (`gltf_loader.cpp`): "shrub" selects flags 0.25, the backlit chlorophyll
# sheet of `bsdf.glsl:thinBacklitLeaf`; "leaf", "pine", "oak", "maple"... are matched first and select a cloth-like sheet.
# That one keeps the hue of the pigment, which is what a red maple needs: the chlorophyll sheet would turn it green.
_FOLIAGE_MATERIAL: dict[str, str] = {
    "pine": "BotanicalShrub_conifer", "cedar": "BotanicalShrub_cedrus", "oak": "BotanicalShrub_quercus", "alder": "BotanicalShrub_alnus",
    "redwood": "BotanicalShrub_sequoia", "acacia": "BotanicalShrub_vachellia", "aspen": "BotanicalShrub_populus",
    "willow": "BotanicalShrub_salix", "bamboo": "BotanicalShrub_bambusa", "mangrove": "BotanicalShrub_rhizophora",
    "palm": "BotanicalShrub_washingtonia", "sagebrush": "BotanicalShrub_artemisia", "maple": "MapleLeaf_acer",
}
_CUTICLE_ROUGHNESS = (0.42, 0.56)  # waxy leaf cuticle: a broad sheen towards the sky, no mirror and no chalk


def _cuticle_mr(mr: Image.Image) -> Image.Image:
    """Leaf roughness map moved into `_CUTICLE_ROUGHNESS`, keeping the contrast between veins and lamina."""
    a = np.asarray(mr.convert("RGB"), np.float32).copy()
    lo, hi = _CUTICLE_ROUGHNESS
    a[..., 1] = np.clip(255.0 * 0.5 * (lo + hi) + 0.6 * (a[..., 1] - a[..., 1].mean()), 255.0 * lo, 255.0 * hi)
    return Image.fromarray(a.round().astype(np.uint8), "RGB")


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    diff = float(edge1 - edge0)
    if abs(diff) < 1e-6:
        return (x >= edge1).astype(np.float32) if diff >= 0.0 else (x <= edge1).astype(np.float32)
    t = np.clip((x - edge0) / diff, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _value_noise(x: np.ndarray, z: np.ndarray, wavelength_m: float, seed: int) -> np.ndarray:
    """Aperiodic C1 gradient noise in world coordinates, roughly [-1, 1], features `wavelength_m` apart."""
    u, v = np.asarray(x, np.float64) / wavelength_m, np.asarray(z, np.float64) / wavelength_m
    i, j = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - i, v - j

    def corner(di: int, dj: int) -> np.ndarray:
        h = ((i + di) * 374761393 + (j + dj) * 668265263 + seed * 1274126177) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
        a = ((h ^ (h >> 16)) & 0xFFFF) * (2.0 * math.pi / 65536.0)
        return np.cos(a) * (fu - di) + np.sin(a) * (fv - dj)

    su, sv = (t * t * t * (t * (6.0 * t - 15.0) + 10.0) for t in (fu, fv))
    top = corner(0, 0) * (1.0 - su) + corner(1, 0) * su
    bot = corner(0, 1) * (1.0 - su) + corner(1, 1) * su
    return (1.5 * (top * (1.0 - sv) + bot * sv)).astype(np.float32)


def _joint_facets(x: np.ndarray, z: np.ndarray, spacing_m: float, strike_deg: float, seed: int) -> np.ndarray:
    """Rock face cut by joints: every cell of a jittered, strike-aligned lattice is one plane with its own step and dip.

    Returns heights in about [-1, 1]. Cells are elongated 1.7:1 along the strike, as joint-bounded blocks are.
    """
    c, s = math.cos(math.radians(strike_deg)), math.sin(math.radians(strike_deg))
    u = (np.asarray(x, np.float64) * c + np.asarray(z, np.float64) * s) / (1.7 * spacing_m)
    v = (-np.asarray(x, np.float64) * s + np.asarray(z, np.float64) * c) / spacing_m
    i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    best = np.full(u.shape, np.inf)
    out = np.zeros(u.shape)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = i0 + di, j0 + dj
            h = (i * 73856093 ^ j * 19349663 ^ seed * 83492791) & 0xFFFFFFFF
            r = []
            for _ in range(5):
                h = (h * 1664525 + 1013904223) & 0xFFFFFFFF
                r.append(((h >> 8) & 0xFFFF) / 65535.0)
            du, dv = u - (i + 0.15 + 0.7 * r[0]), v - (j + 0.15 + 0.7 * r[1])
            d = np.abs(du) + np.abs(dv)  # diamond metric: straight joints instead of round cells
            near = d < best
            best = np.where(near, d, best)
            out = np.where(near, 1.1 * (r[2] - 0.5) + 1.3 * (r[3] - 0.5) * du + 1.3 * (r[4] - 0.5) * dv, out)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# Fracture relief of exposed rock: (peak amplitude m, joint spacing m, strike deg, bedding thickness m or 0 for massive rock)
_CRAG_RELIEF: dict[str, tuple[float, float, float, float]] = {
    "alpine_cirque":            (0.62, 3.2, 24.0, 0.0),
    "volcanic_basalt_field":    (0.62, 2.0, 61.0, 1.8),
    "red_rock_desert":          (0.66, 3.4, 12.0, 1.7),
    "coastal_bluff":            (0.30, 2.3, 38.0, 0.8),
    "arctic_tundra_fjord":      (0.55, 2.7, 52.0, 0.0),
    "yosemite_valley":          (0.46, 3.6, 31.0, 0.0),
    "tropical_rainforest":      (0.48, 1.9, 47.0, 1.6),
    "pnw_temperate_rainforest": (0.26, 2.4, 17.0, 0.0),
    "mangrove_karst_wetland":   (0.18, 1.8, 43.0, 0.9),
    "savanna_steppe":           (0.34, 2.1, 24.0, 0.0),
}


def _crag_relief(
    H: np.ndarray, X: np.ndarray, Z: np.ndarray, slope_deg: np.ndarray, water: np.ndarray, biome_name: str,
    trees_xz: np.ndarray | None = None, spare_xzr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fracture and bedding relief of the bare rock; returns `(height offset m, unit relief in [-1, 1])`.

    Bedded rock is terraced: inside a bed of thickness b the surface is redistributed into a tread and a riser, which moves
    it by at most 0.35 b and leaves the mean slope as it is. Massive rock is cut into joint planes of two sizes. Narrow clefts
    run through both. Zero below 16 deg, on and next to water, around trunks (0.9 m), inside the discs `spare_xzr`
    `(x, z, radius)` and in the outer 5 m, whose edge slope the outer watershed continues. The height grid resolves ~0.3 m,
    so the finest octave is 1.1 m and a riser is never narrower than two cells on a 40 deg slope.
    """
    if biome_name not in _CRAG_RELIEF:
        return np.zeros_like(H), np.zeros_like(H)
    amp, joint, strike, bed = _CRAG_RELIEF[biome_name]
    seed = _stable_seed(biome_name)
    dx = float(X[0, 1] - X[0, 0])
    wx = X + 0.9 * _value_noise(X, Z, 6.0, seed + 1)
    wz = Z + 0.9 * _value_noise(X, Z, 6.0, seed + 2)
    ridged = np.zeros_like(H)
    for k, (lam, w) in enumerate(((7.0, 0.42), (3.3, 0.30), (1.9, 0.17), (1.1, 0.11))):
        ridged += w * (1.0 - 2.6 * np.abs(_value_noise(wx, wz, lam, seed + 11 + k)))
    facets = _joint_facets(wx, wz, joint, strike, seed)
    chips = _joint_facets(wx, wz, 0.45 * joint, strike + 68.0, seed + 5)
    cleft = np.exp(-((_value_noise(wx, wz, 2.3 * joint, seed + 23) / 0.075) ** 2))
    if bed > 0.0:
        # Resistant beds stand as ledges: risers steepen where the surface climbs through a bed boundary
        t = (H + 0.40 * _value_noise(X, Z, 13.0, seed + 21) + 0.10 * facets) / bed
        f = t - np.floor(t)
        hard = 0.72 + 0.28 * np.sin(2.4 * np.floor(t) + seed)
        unit = hard * bed * (_smoothstep(0.32, 0.68, f) - f) / amp + 0.34 * facets + 0.20 * chips + 0.16 * ridged - 0.34 * cleft
    else:
        unit = 0.24 * ridged + 0.92 * facets + 0.40 * chips - 0.36 * cleft
    unit = np.clip(unit, -1.0, 1.0).astype(np.float32)
    near_water = ndimage.gaussian_filter(ndimage.maximum_filter(water, size=5), 1.5)
    w = _smoothstep(16.0, 25.0, slope_deg) * (1.0 - _smoothstep(0.0, 0.25, near_water)) * (water <= 0.0)
    w = w * _smoothstep(0.0, 5.0, np.maximum(0.0, np.minimum(X.max() - np.abs(X), Z.max() - np.abs(Z)) - dx))
    if trees_xz is not None and len(trees_xz):
        for tx, tz in trees_xz:
            i0, i1 = (int(np.clip((tx + o - X[0, 0]) / dx, 0, H.shape[1])) for o in (-3.0, 3.6))
            j0, j1 = (int(np.clip((tz + o - Z[0, 0]) / dx, 0, H.shape[0])) for o in (-3.0, 3.6))
            r = np.hypot(X[j0:j1, i0:i1] - tx, Z[j0:j1, i0:i1] - tz)
            w[j0:j1, i0:i1] *= _smoothstep(0.9, 2.6, r)
    for sx, sz, r_s in spare_xzr if spare_xzr is not None else ():
        w = w * _smoothstep(r_s, r_s + 2.5, np.hypot(X - sx, Z - sz))
    return (amp * unit * w).astype(np.float32), (unit * w).astype(np.float32)


def _snow_contour_field(snow: np.ndarray, H_smooth: np.ndarray, relief: np.ndarray, X: np.ndarray, Z: np.ndarray, seed: int = 0) -> np.ndarray:
    """Signed snow cover: positive where the pack hides the ground.

    The simulated mask is modulated by what redistributes snow below its grid: gullies trap drift (curvature), wind strips
    ribs and fills ledges (fracture relief), steep faces shed (from ~31 deg, bare by ~47 deg), and scour streaks and
    sastrugi fray the edge at 9 m to 0.8 m.
    """
    dx = float(X[0, 1] - X[0, 0])
    gz, gx = np.gradient(H_smooth, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    hollow = np.clip((ndimage.gaussian_filter(H_smooth, 2.4 / dx) - H_smooth) / 0.35, -1.0, 1.0)
    streak_u, streak_v = 0.83 * X + 0.56 * Z, -0.56 * X + 0.83 * Z
    scour = (
        0.40 * _value_noise(streak_u / 2.2, streak_v, 4.2, seed + 31) + 0.28 * _value_noise(X, Z, 9.0, seed + 32)
        + 0.22 * _value_noise(X, Z, 1.9, seed + 33) + 0.16 * _value_noise(X, Z, 0.9, seed + 34)
    )
    return (snow - 0.42 + 0.34 * hollow + 0.42 * scour - 0.62 * relief - 1.05 * _smoothstep(31.0, 47.0, slope)).astype(np.float32)


_GRASS_LENS_CLEAR_M = 1.3  # tufts reach 0.7 m; ground this close lies below the frame of every ground view


def _clear_of_lenses(xz: np.ndarray, lens_xz: np.ndarray, clear_m: float) -> np.ndarray:
    """Which of the points `(x, z)` stand more than `clear_m` from every lens."""
    return np.hypot(xz[:, None, 0] - lens_xz[None, :, 0], xz[:, None, 1] - lens_xz[None, :, 1]).min(axis=1) > clear_m


class _GroundDrifts:
    """Clustered placement of ground cover: a Thomas process (Gaussian drifts around parents) on a log-Gaussian patch field.

    `density` integrates to 1 over the nodes of the simulation grid, `vigor` in [0, 1] is high in drift cores and low on
    their rims. Both vanish where `eligible` does, so clearings stay bare.
    """

    def __init__(
        self, affinity: np.ndarray, eligible: np.ndarray, extent_m: float, rng: np.random.Generator, *,
        n_drifts: int = 45, sigma_m: tuple[float, float] = (1.2, 4.2), patch_m: float = 11.0, cover: float = 0.34,
        stragglers: float = 0.03,
    ) -> None:
        ny, nx = affinity.shape
        self.extent_m, self.rng = extent_m, rng
        g = np.linspace(-0.5 * extent_m, 0.5 * extent_m, nx)
        X, Z = np.meshgrid(g, np.linspace(-0.5 * extent_m, 0.5 * extent_m, ny))
        inside = np.maximum(np.abs(X), np.abs(Z)) < 0.47 * extent_m
        ok = np.asarray(eligible, bool) & inside
        aff = np.where(ok, np.maximum(affinity, 0.0), 0.0).astype(np.float64)
        self.count_ok = int(ok.sum())
        if aff.sum() <= 0.0:
            self.density = self.vigor = np.zeros_like(aff)
            return
        s0 = int(rng.integers(1 << 20))
        patch = 0.62 * _value_noise(X, Z, patch_m, s0) + 0.30 * _value_noise(X, Z, 0.42 * patch_m, s0 + 1) + 0.16 * _value_noise(X, Z, 0.16 * patch_m, s0 + 2)
        drift = np.zeros_like(aff)
        parents = rng.choice(aff.size, size=n_drifts, p=(aff / aff.sum()).ravel())
        for p in parents:
            j, i = divmod(int(p), nx)
            sg, asp, yaw = float(rng.uniform(*sigma_m)), float(rng.uniform(1.0, 2.3)), float(rng.uniform(0.0, math.pi))
            dx_, dz_ = X - X[j, i], Z - Z[j, i]
            u, v = dx_ * math.cos(yaw) + dz_ * math.sin(yaw), -dx_ * math.sin(yaw) + dz_ * math.cos(yaw)
            drift += float(rng.uniform(0.5, 1.0)) * np.exp(-0.5 * ((u / (sg * asp)) ** 2 + (v / sg) ** 2))
        field = (np.minimum(drift, 1.3) + 0.9 * patch) * (0.35 + 0.65 * aff / aff.max())
        # `cover` is the share of the eligible ground under drifts: the field is cut at that quantile and feathered
        cut = float(np.quantile(field[ok], 1.0 - cover))
        span = max(float(np.quantile(field[ok], 1.0 - 0.12 * cover)) - cut, 1e-3)
        self.vigor = np.where(ok, np.clip((field - cut) / span, 0.0, 1.0), 0.0)
        dens = np.where(ok, _smoothstep(-0.10, 0.45, (field - cut) / span) * (0.25 + 0.75 * aff / aff.max()), 0.0)
        dens = (1.0 - stragglers) * dens / max(dens.sum(), 1e-12) + stragglers * aff / aff.sum()
        self.density = dens / dens.sum()

    def sample(self, n: int) -> np.ndarray:
        """`(x, z, vigor)` rows of up to `n` points, jittered uniformly inside their cell."""
        if n <= 0 or self.density.sum() <= 0.0:
            return np.zeros((0, 3))
        ny, nx = self.density.shape
        idx = self.rng.choice(self.density.size, size=n, p=self.density.ravel())
        j, i = np.divmod(idx, nx)
        jit = self.rng.uniform(-0.5, 0.5, (n, 2))
        lim = 0.48 * self.extent_m
        x = np.clip(((i + jit[:, 0]) / (nx - 1) - 0.5) * self.extent_m, -lim, lim)
        z = np.clip(((j + jit[:, 1]) / (ny - 1) - 0.5) * self.extent_m, -lim, lim)
        return np.column_stack([x, z, self.vigor[j, i]])

    def scales(self, vigor: np.ndarray, lo: float = 0.48, hi: float = 1.72) -> np.ndarray:
        """Size hierarchy: tall clumps in the cores, seedlings on the rims, log-normal spread between neighbours."""
        base = lo + (hi - lo) * (0.12 + 0.62 * np.asarray(vigor) ** 0.9)
        return np.clip(base * self.rng.lognormal(0.0, 0.26, len(vigor)), lo, hi)


def _compact_indexed_mesh(
    P: np.ndarray, N: np.ndarray, U: np.ndarray, C: np.ndarray, tri: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    used, inv = np.unique(tri.reshape(-1), return_inverse=True)
    return P[used].astype(np.float32), N[used].astype(np.float32), U[used].astype(np.float32), inv.astype(np.uint32), C[used].astype(np.float32)


def sample_grid_barycentric_batch(
    H_hi: np.ndarray, extent_m: float, xs: np.ndarray, zs: np.ndarray,
) -> np.ndarray:
    """Exact barycentric height sampling matching ``_build_terrain_multilayer_1to1`` diagonal split (a,c,b) / (b,c,d)."""
    ny, nx = H_hi.shape
    x_arr = np.asarray(xs, dtype=np.float64)
    z_arr = np.asarray(zs, dtype=np.float64)
    u = np.clip((x_arr / extent_m + 0.5) * (nx - 1), 0.0, float(nx - 1))
    v = np.clip((z_arr / extent_m + 0.5) * (ny - 1), 0.0, float(ny - 1))
    ix = np.minimum(np.floor(u).astype(np.int64), nx - 2)
    iz = np.minimum(np.floor(v).astype(np.int64), ny - 2)
    fx = u - ix
    fz = v - iz
    ha = H_hi[iz, ix].astype(np.float64)
    hb = H_hi[iz, ix + 1].astype(np.float64)
    hc = H_hi[iz + 1, ix].astype(np.float64)
    hd = H_hi[iz + 1, ix + 1].astype(np.float64)
    y1 = ha * (1.0 - fx - fz) + hb * fx + hc * fz
    y2 = hb * (1.0 - fz) + hc * (1.0 - fx) + hd * (fx + fz - 1.0)
    return np.where((fx + fz) <= 1.0, y1, y2).astype(np.float32)


def sample_grid_barycentric(
    H_hi: np.ndarray, extent_m: float, x: float, z: float,
) -> tuple[float, np.ndarray]:
    """Return exact ``(y, unit_normal_yup)`` on the triangulated ``H_hi`` surface."""
    ny, nx = H_hi.shape
    dx = extent_m / float(max(nx - 1, 1))
    dz = extent_m / float(max(ny - 1, 1))
    u = float(np.clip((x / extent_m + 0.5) * (nx - 1), 0.0, float(nx - 1)))
    v = float(np.clip((z / extent_m + 0.5) * (ny - 1), 0.0, float(ny - 1)))
    ix = min(int(math.floor(u)), nx - 2)
    iz = min(int(math.floor(v)), ny - 2)
    fx = u - ix
    fz = v - iz
    ha = float(H_hi[iz, ix])
    hb = float(H_hi[iz, ix + 1])
    hc = float(H_hi[iz + 1, ix])
    hd = float(H_hi[iz + 1, ix + 1])
    if (fx + fz) <= 1.0:
        y = ha * (1.0 - fx - fz) + hb * fx + hc * fz
        n = np.array([-(hb - ha) * dz, dx * dz, -(hc - ha) * dx], dtype=np.float32)
    else:
        y = hb * (1.0 - fz) + hc * (1.0 - fx) + hd * (fx + fz - 1.0)
        n = np.array([-(hd - hc) * dz, dx * dz, -(hd - hb) * dx], dtype=np.float32)
    n /= max(float(np.linalg.norm(n)), 1e-8)
    return float(y), n


def _crease_mesh(P: np.ndarray, I: np.ndarray, C: np.ndarray, crease_deg: float, tile_m: float, uv_off: tuple[float, float] = (0.0, 0.0), v_stretch: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Re-shade a closed mesh: edges sharper than `crease_deg` stay hard, and every face gets its own box projection.

    Returns `(pos, nrm, uv, idx, col)` with vertices split only where normal or projection axis differ. `v_stretch` > 1
    lengthens the texture along the height of vertical faces.
    """
    T = np.asarray(I, np.int64).reshape(-1, 3)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).astype(np.float64)
    area = np.linalg.norm(fn, axis=1)
    T, fn, area = T[area > 1e-8], fn[area > 1e-8], area[area > 1e-8]
    unit = fn / area[:, None]
    vid, fid = T.ravel(), np.repeat(np.arange(len(T)), 3)
    order = np.argsort(vid, kind="stable")
    count = np.bincount(vid, minlength=len(P))
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    table = np.full((len(P), int(count.max())), -1, np.int64)
    table[vid[order], np.arange(len(vid)) - start[vid[order]]] = fid[order]
    nb = table[vid]
    near = (nb >= 0) & (np.einsum("ijk,ik->ij", unit[nb], unit[fid]) > math.cos(math.radians(crease_deg)))
    N = np.einsum("ijk,ij->ik", fn[nb], near.astype(np.float64))
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    axis = np.argmax(np.abs(unit), axis=1)[fid]
    key = np.column_stack([vid, axis, np.round(N * 60.0).astype(np.int64)])
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    p, a = P[vid[first]], axis[first]
    u = np.where(a == 0, p[:, 2], p[:, 0]) / tile_m + uv_off[0]
    v = np.where(a == 1, p[:, 2], p[:, 1] / v_stretch) / tile_m + uv_off[1]
    return p.astype(np.float32), N[first].astype(np.float32), np.column_stack([u, v]).astype(np.float32), inv.reshape(-1).astype(np.uint32), np.asarray(C, np.float32)[vid[first]]


def _part_labels(T: np.ndarray, n: int) -> np.ndarray:
    """Number of the connected part each of the `n` vertices belongs to."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]]).astype(np.int64)
    return connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]


def _rooted_parts(chunk: tuple[np.ndarray, ...], H: np.ndarray, extent_m: float, bury_m: float = 0.05, min_tris: int = 24) -> tuple[np.ndarray, ...]:
    """The connected parts of a rock mesh `(pos, nrm, uv, idx, col)` that reach at least `bury_m` into the ground.

    An isosurface at 1 m voxels leaves crumbs hanging in the air wherever its noise closes on itself.
    """
    P, N, U, I, C = chunk
    T = np.asarray(I, np.int64).reshape(-1, 3)
    _, first, weld = np.unique(np.round(np.asarray(P, np.float64), 3), axis=0, return_index=True, return_inverse=True)
    part = _part_labels(weld.reshape(-1)[T], len(first))[weld.reshape(-1)]
    lift = np.asarray(P)[:, 1] - sample_grid_barycentric_batch(H, extent_m, np.asarray(P)[:, 0], np.asarray(P)[:, 2])
    low = np.full(int(part.max()) + 1, np.inf)
    np.minimum.at(low, part, lift)
    ok = (low < -bury_m) & (np.bincount(part[T[:, 0]], minlength=len(low)) >= min_tris)
    p, n, u, i, c = _compact_indexed_mesh(np.asarray(P), np.asarray(N), np.asarray(U), np.asarray(C), T[ok[part[T[:, 0]]]])
    return p, n, u, i, c


def _without_twigs(wood: tuple[np.ndarray, ...], r_min_m: float) -> tuple[np.ndarray, ...]:
    """Tree wood `(pos, nrm, uv, idx, col)` without the tubes thinner than `r_min_m`: below one pixel, and inside the foliage."""
    P, N, U, I, C = (np.asarray(a) for a in wood)
    T = I.astype(np.int64).reshape(-1, 3)
    part = _part_labels(T, len(P))
    area = np.bincount(part[T[:, 0]], 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1), minlength=int(part.max()) + 1)
    lo, hi = np.full((len(area), 3), np.inf), np.full((len(area), 3), -np.inf)
    np.minimum.at(lo, part, P)
    np.maximum.at(hi, part, P)
    ok = area > 2.0 * math.pi * r_min_m * np.linalg.norm(hi - lo, axis=1)
    p, n, u, i, c = _compact_indexed_mesh(P, N, U, C, T[ok[part[T[:, 0]]]])
    return p, n, u, i, c


def _subdivide(P: np.ndarray, I: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split every triangle into four at its (shared) edge midpoints."""
    T = np.asarray(I, np.int64).reshape(-1, 3)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    m = inv.reshape(3, -1) + len(P)
    a, b, c = T.T
    out = np.concatenate([np.stack(t, 1) for t in ((a, m[0], m[2]), (m[0], b, m[1]), (m[2], m[1], c), (m[0], m[1], m[2]))])
    mid = lambda A: np.concatenate([A, 0.5 * (A[uniq[:, 0]] + A[uniq[:, 1]])])
    return mid(P), out.reshape(-1), mid(C)


def _fractured_outcrop(
    proto: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], seed: int, *,
    tile_m: float, bed_m: float = 0.0, joint_tilt_deg: float = 10.0, n_cuts: int = 14, levels: int = 2, rough_m: float = 0.05, cut_q: tuple[float, float] = (0.80, 0.955),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Give a smooth outcrop prototype the surface of broken rock; returns `(pos, nrm, uv, idx, col)`.

    Joints: planes of two conjugate sets cut the body, and what stands proud of a plane is moved onto it, so faces are
    truly flat and meet in sharp edges. Beds (`bed_m` > 0): each layer has its own setback, with a recessed parting at its
    base. The body only ever shrinks, by at most the cut depth, so an embedment computed on the prototype stays valid.
    """
    P0, _, _, I, C = proto
    P, C = np.asarray(P0, np.float64), np.asarray(C, np.float64)
    for _ in range(levels):
        P, I, C = _subdivide(P, I, C)
    rng = np.random.default_rng(seed)
    if bed_m > 0.0:
        y = P[:, 1] + 0.10 * _value_noise(P[:, 0], P[:, 2], 1.9, seed) - P[:, 1].min()
        edges = np.concatenate([[0.0], np.cumsum(bed_m * rng.uniform(0.45, 1.6, 64))])
        k = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, 63)
        f = (y - edges[k]) / (edges[k + 1] - edges[k])
        setback = rng.uniform(0.0, 0.17, 64)[k] + 0.09 * np.exp(-((f / 0.13) ** 2))
        P[:, [0, 2]] *= (1.0 - setback)[:, None]
        tone = rng.uniform(0.80, 1.10, 64)[k] * (1.0 - 0.42 * np.exp(-((f / 0.11) ** 2)))
        C[:, :3] *= tone[:, None]
    strike = float(rng.uniform(0.0, math.pi))
    for i in range(n_cuts):
        az = strike + (0.5 * math.pi if i % 2 else 0.0) + (math.pi if i % 4 >= 2 else 0.0) + math.radians(float(rng.normal(0.0, 13.0)))
        tilt = math.radians(float(rng.normal(0.35 * joint_tilt_deg, joint_tilt_deg)))
        n = np.array([math.cos(az) * math.cos(tilt), math.sin(tilt), math.sin(az) * math.cos(tilt)])
        proj = P @ n
        P -= np.maximum(proj - float(np.quantile(proj, rng.uniform(*cut_q))), 0.0)[:, None] * n
    if rough_m > 0.0:
        ctr = P.mean(axis=0)
        r = P - ctr
        chip = _value_noise(P[:, 0] + 0.7 * P[:, 1], P[:, 2] - 0.6 * P[:, 1], 0.55, seed + 3) + 0.5 * _value_noise(P[:, 0] - P[:, 1], P[:, 2] + 0.8 * P[:, 1], 0.24, seed + 4)
        P -= r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-6) * (rough_m * np.clip(0.6 + 0.7 * chip, 0.0, 1.5))[:, None]
    return _crease_mesh(P, I, C, 26.0, tile_m, (float(rng.random()), float(rng.random())))


def _mean_linear_rgb(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGB").resize((64, 64), Image.Resampling.BOX), np.float32) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).mean(axis=(0, 1))


def _recolour(C: np.ndarray, tex_mean: np.ndarray, target_mean: tuple[float, float, float] | None = None, gain: float = 1.0) -> np.ndarray:
    """Vertex colours that make a borrowed texture show the wanted albedo.

    COLOR_0 multiplies the texture, so the texture's mean is divided out. With `target_mean` the result averages to it;
    otherwise the vertex colours themselves (times `gain`) are taken as the albedo.
    """
    out = np.array(C, np.float32)
    want = out[:, :3] * gain if target_mean is None else out[:, :3] / np.maximum(out[:, :3].mean(axis=0), 1e-4) * np.asarray(target_mean, np.float32)
    out[:, :3] = np.clip(want / np.maximum(tex_mean, 0.02), 0.0, 6.0)
    return out


def _outcrop_masses(
    H: np.ndarray, extent_m: float, weight: np.ndarray, n_total: int, rng: np.random.Generator, *,
    per_mass: int, reach_m: float, scale: tuple[float, float], keep_off: np.ndarray,
) -> list[tuple[float, float, float, tuple[float, float, float], int]]:
    """Outcrops massed into irregular rock faces: `(x, z, yaw, (sx, sy, sz), mass)`, local +z roughly downhill.

    Bedrock surfaces where the soil is thin, as one broken mass with smaller pieces around it, not as a row of equal blocks.
    Every mass has a leading piece at a site drawn with probability `weight`; the others scatter round it, twice as far along
    the contour as down the slope, overlap it and shrink outwards. The number of pieces is geometric, so single ribs stand
    beside whole faces. The three axes are scaled independently. `keep_off` holds `(x, z, radius)` discs to stay clear of.
    """
    ny, nx = H.shape
    dx = extent_m / (nx - 1)
    Hs = ndimage.gaussian_filter(H.astype(np.float64), 1.5 / dx)
    gz, gx = np.gradient(Hs, dx)
    w = np.where(weight > 0.0, weight, 0.0)
    out: list[tuple[float, float, float, tuple[float, float, float], int]] = []
    if w.sum() <= 0.0:
        return out
    prob = (w / w.sum()).ravel()
    node = lambda x, z: (int(np.clip(round((z / extent_m + 0.5) * (ny - 1)), 0, ny - 1)), int(np.clip(round((x / extent_m + 0.5) * (nx - 1)), 0, nx - 1)))

    def _place(x: float, z: float, s: float, mass: int) -> bool:
        if max(abs(x), abs(z)) > 0.46 * extent_m or w[node(x, z)] <= 0.02:
            return False
        if len(keep_off) and bool((np.hypot(keep_off[:, 0] - x, keep_off[:, 1] - z) < keep_off[:, 2] + 0.5 * reach_m * s).any()):
            return False
        for qx, qz, _, qs, qm in out:
            if math.hypot(x - qx, z - qz) < (0.42 * reach_m * max(s, qs[1]) if qm == mass else 2.6 * reach_m):
                return False
        j, i = node(x, z)
        yaw = math.atan2(-gx[j, i], -gz[j, i]) + float(rng.normal(0.0, 0.42))
        out.append((x, z, yaw, (s * float(rng.uniform(0.80, 1.45)), s * float(rng.uniform(0.70, 1.15)), s * float(rng.uniform(0.75, 1.25))), mass))
        return True

    mass = 0
    for _ in range(60 * n_total):
        if len(out) >= n_total:
            break
        j, i = divmod(int(rng.choice(len(prob), p=prob)), nx)
        x0, z0 = (i / (nx - 1) - 0.5) * extent_m, (j / (ny - 1) - 0.5) * extent_m
        s0 = float(rng.uniform(*scale))
        if not _place(x0, z0, s0, mass):
            continue
        g = max(math.hypot(gx[j, i], gz[j, i]), 1e-3)
        ux, uz = -gz[j, i] / g, gx[j, i] / g  # along the contour
        n_more, got = min(int(rng.geometric(1.0 / per_mass)), 2 * per_mass), 0
        for _ in range(8 * n_more):
            if got >= n_more or len(out) >= n_total:
                break
            a, b = float(rng.normal(0.0, 1.25)) * reach_m * s0, float(rng.normal(0.0, 0.62)) * reach_m * s0
            far = math.hypot(a / 1.25, b / 0.62) / (reach_m * s0)
            got += _place(x0 + a * ux - b * uz, z0 + a * uz + b * ux, s0 * float(np.clip(rng.uniform(0.55, 0.95) / (0.8 + 0.35 * far), 0.30, 0.95)), mass)
        mass += 1
    return out


def _lean_quat(yaw: float, slope_x: float, slope_z: float, share: float) -> list[float]:
    """Turn by `yaw`, then lean from the vertical towards the ground normal by `share` of the slope angle (`slope_*` = dH/dx, dH/dz)."""
    g = math.hypot(slope_x, slope_z)
    q = _yaw_quat(yaw)
    if g < 1e-4:
        return q
    a = 0.5 * share * math.atan(g)
    tx, tz, c = -slope_z / g * math.sin(a), slope_x / g * math.sin(a), math.cos(a)
    return [c * q[0] + tx * q[3] - tz * q[1], c * q[1] + tz * q[0] - tx * q[2], c * q[2] + tz * q[3] + tx * q[1], c * q[3] - tx * q[0] - tz * q[2]]


def _quat_rotate(q: list[float], V: np.ndarray) -> np.ndarray:
    v = np.asarray(q[:3], np.float64)
    uv = np.cross(v[None, :], V)
    return V + 2.0 * (q[3] * uv + np.cross(v[None, :], uv))


def _root_outcrop(
    H: np.ndarray, extent_m: float, x: float, z: float, quat: list[float], scale: tuple[float, float, float], P: np.ndarray, sink_m: float,
) -> tuple[float, float]:
    """`(height of the origin, height of the crown above the ground under it)` of prototype `P` grown out of the hill.

    The lowest 30 % of the prototype is its toe: every toe vertex ends at least `sink_m` under the ground right above it, so no
    edge of the skirt can hover, however rough the ground is.
    """
    W = _quat_rotate(quat, np.asarray(P, np.float64) * np.asarray(scale, np.float64))
    ground = sample_grid_barycentric_batch(H, extent_m, x + W[:, 0], z + W[:, 2])
    toe = P[:, 1] <= P[:, 1].min() + 0.30 * float(np.ptp(P[:, 1]))
    y = float((ground - W[:, 1])[toe].min()) - sink_m
    return y, float((y + W[:, 1] - ground).max())


def _lace_froth_alphas(covers: tuple[float, ...], res: int = 512, tile_m: float = 2.6, seed: int = 57) -> list[np.ndarray]:
    """Periodic foam opacity at ~5 mm per texel, one map per coverage, all cut from one field so that they nest.

    Draining foam is a net of films round open cells. Three sizes of cell walls (Voronoi F2 - F1) and a slow patchiness
    are ranked, so each threshold whitens exactly the requested share and a denser map contains every sparser one.
    """
    rng = np.random.default_rng(seed)
    g = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(g, g)
    q0 = np.zeros((res, res))
    for sg, wt in ((res / 14.0, 1.0), (res / 34.0, 0.5)):
        n = ndimage.gaussian_filter(rng.standard_normal((res, res)), sg, mode="wrap")
        q0 += wt * n / n.std()
    wx, wy = (ndimage.gaussian_filter(rng.standard_normal((res, res)), res / 30.0, mode="wrap") for _ in range(2))
    pts_q = np.column_stack([(X + 0.022 * wx / wx.std()).ravel() % 1.0, (Y + 0.022 * wy / wy.std()).ravel() % 1.0])
    field = 0.18 * q0
    for cell_m, wt in ((0.30, 1.05), (0.11, 0.75), (0.040, 0.45)):
        n_c = int((tile_m / cell_m) ** 2)
        d, _ = cKDTree(rng.random((n_c, 2)), boxsize=1.0).query(pts_q, k=2)
        wall = np.exp(-(((d[:, 1] - d[:, 0]) * tile_m / (0.16 * cell_m)) ** 2)).reshape(res, res)
        field += wt * (wall - wall.mean()) / wall.std()
    rank = np.argsort(np.argsort(field, axis=None)).reshape(res, res) / (res * res - 1.0)
    return [np.clip(0.5 + 5.0 * (rank - (1.0 - c)), 0.0, 1.0).astype(np.float32) for c in covers]


def _dust_snow(chunk: tuple[np.ndarray, ...], tex_mean: np.ndarray, cover: float, seed: int, rest: tuple[float, float] = (0.62, 0.84)) -> tuple[np.ndarray, ...]:
    """Whiten the ledges of a rock chunk: snow rests where the normal rises above `rest` (none .. full cover, default from
    ~45 deg on) and leaves the steep joints bare."""
    P, N, U, I, C = chunk
    k = _smoothstep(*rest, N[:, 1] + 0.16 * _value_noise(P[:, 0] + P[:, 1], P[:, 2], 0.7, seed))[:, None] * cover
    C = np.array(C, np.float32)
    C[:, :3] = C[:, :3] * (1.0 - k) + k * np.array([0.80, 0.84, 0.90], np.float32) / np.maximum(tex_mean, 0.05)
    return P, N, U, I, C


def _with_albedo(materials: list[dict], images_png: list[bytes], base: int, name: str, albedo: Image.Image) -> int:
    """Copy of material `base` with its own base colour image; normal and roughness images are shared."""
    m = copy.deepcopy(materials[base])
    m["name"] = name
    m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(images_png)}
    images_png.append(png_bytes_from_img(albedo))
    materials.append(m)
    return len(materials) - 1


def _lace_uv(P: np.ndarray, tile_m: float) -> np.ndarray:
    """World-space UVs for a tiled lace, warped by up to half a tile over ~5 m so that no repeat lines up."""
    x, z = P[:, 0], P[:, 2]
    return np.column_stack([x / tile_m + 0.5 * _value_noise(x, z, 5.3, 401), z / tile_m + 0.5 * _value_noise(x, z, 6.1, 402)]).astype(np.float32)


def _build_terrain_ground_1to1(
    H_m: np.ndarray, extent_m: float, upsample: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Upsampled 1:1 m ground mesh with one UV tile over the whole domain (civil streets: no cliff faces)."""
    ny0, nx0 = H_m.shape
    if upsample > 1:
        nx, ny = nx0 * upsample, ny0 * upsample
        H_hi = upsample_corner_aligned(H_m, ny, nx, cubic=True)
    else:
        nx, ny = nx0, ny0
        H_hi = H_m.astype(np.float32)
    half = 0.5 * extent_m
    xs = np.linspace(-half, half, nx, dtype=np.float32)
    zs = np.linspace(-half, half, ny, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    P_full = np.stack([X, H_hi, Z], axis=-1).reshape(-1, 3)
    U_full = np.stack([(X / extent_m) + 0.5, (Z / extent_m) + 0.5], axis=-1).reshape(-1, 2).astype(np.float32)
    C_full = np.ones((len(P_full), 4), dtype=np.float32)
    jj, ii = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    a = jj * nx + ii; b = a + 1; c = (jj + 1) * nx + ii; d = c + 1
    I_full = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    N_full = compute_smooth_normals(P_full, I_full)
    return P_full, N_full, U_full, I_full, C_full


def _build_terrain_horizon_skirt(
    H_hi: np.ndarray, extent_m: float, tile_m: float = 6.5, ocean_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Outer watershed ring welded to the rendered core surface: ring 0 shares its positions and shading normals."""
    P, U, I, C = simulate_outer_watershed_terrain(H_hi, extent_m, tile_m=tile_m, ocean_y=ocean_y)
    N = compute_smooth_normals(P, I)
    ny, nx = H_hi.shape
    M = 2 * (nx - 1) + 2 * (ny - 1)
    gz, gx = np.gradient(H_hi, extent_m / (ny - 1), extent_m / (nx - 1))
    ix = np.rint((P[:M, 0] / extent_m + 0.5) * (nx - 1)).astype(np.int64)
    iz = np.rint((P[:M, 2] / extent_m + 0.5) * (ny - 1)).astype(np.int64)
    n0 = np.stack([-gx[iz, ix], np.ones(M, np.float32), -gz[iz, ix]], axis=-1)
    N[:M] = n0 / np.linalg.norm(n0, axis=-1, keepdims=True)
    return P, N, U, I, C


def _outer_relief(x: np.ndarray, z: np.ndarray, y: np.ndarray, half_core: float, biome_name: str, ocean_y: float | None) -> np.ndarray:
    """Ridges, joints and ledges (m) of the bare hills outside the core, continuing `_crag_relief` at the coarser ring mesh.

    Zero on the core's border and at the sea; 4 m is the shortest wavelength the subdivided ring resolves.
    """
    joint, strike, bed = _CRAG_RELIEF[biome_name][1:]
    seed = _stable_seed(biome_name) + 300
    r = 0.55 * (1.0 - 2.6 * np.abs(_value_noise(x, z, 17.0, seed))) + 0.30 * (1.0 - 2.6 * np.abs(_value_noise(x, z, 8.0, seed + 1)))
    r = r + 0.55 * _joint_facets(x, z, 2.6 * joint, strike, seed + 2)
    if bed > 0.0:
        t = (y + 0.8 * _value_noise(x, z, 23.0, seed + 3)) / (2.6 * bed)
        f = t - np.floor(t)
        r = 0.7 * r + 1.9 * bed * (0.75 + 0.25 * np.sin(2.4 * np.floor(t))) * (_smoothstep(0.30, 0.70, f) - f)
    w = _smoothstep(0.0, 11.0, np.maximum(np.abs(x), np.abs(z)) - half_core)
    if ocean_y is not None:
        w = w * _smoothstep(0.6, 4.0, y - ocean_y)
    return (1.30 * r * w).astype(np.float32)


def _roughen_outer_watershed(
    chunk: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], half_core: float, biome_name: str, ocean_y: float | None, levels: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide the outer watershed (edge midpoints, watertight) and displace it by `_outer_relief`."""
    P, N, U, I, C = chunk
    tri = I.reshape(-1, 3).astype(np.int64)
    A = np.concatenate([P, N, U, C], axis=1)
    for _ in range(levels):
        e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        ue, inv = np.unique(e, axis=0, return_inverse=True)
        m = (len(A) + inv.reshape(3, -1)).T
        A = np.concatenate([A, 0.5 * (A[ue[:, 0]] + A[ue[:, 1]])])
        tri = np.concatenate([np.column_stack([tri[:, 0], m[:, 0], m[:, 2]]), np.column_stack([m[:, 0], tri[:, 1], m[:, 1]]), np.column_stack([m[:, 2], m[:, 1], tri[:, 2]]), m])
    P = A[:, :3].astype(np.float32)
    P[:, 1] += _outer_relief(P[:, 0], P[:, 2], P[:, 1], half_core, biome_name, ocean_y)
    idx = tri.reshape(-1).astype(np.uint32)
    N1 = compute_smooth_normals(P, idx)
    w = _smoothstep(0.0, 3.0, np.maximum(np.abs(P[:, 0]), np.abs(P[:, 2])) - half_core)[:, None]  # keep the welded border normals
    N1 = N1 * w + A[:, 3:6] * (1.0 - w)
    N1 /= np.maximum(np.linalg.norm(N1, axis=1, keepdims=True), 1e-6)
    return P, N1.astype(np.float32), A[:, 6:8].astype(np.float32), idx, A[:, 8:12].astype(np.float32)


@dataclasses.dataclass(frozen=True)
class _CrownForm:
    """Habit of a distant conifer. Lengths are shares of the tree height, angles are degrees."""

    base: float            # height of the lowest living limb
    reach: float           # radius of the crown where it is widest
    widest: float          # position of the widest level inside the crown, 0 (base) .. 1 (top)
    top: float             # crown radius just below the top, as a share of `reach`: ~0.5 is the flat crown of an old pine
    droop: tuple[float, float]  # limb pitch at the base and at the top of the crown
    limbs: int             # number of primary limbs
    hang: float            # how far foliage hangs below its limb, as a share of the limb length
    ragged: float          # spread of the limb lengths and depth of the bays in the crown


# Old ponderosa pines carry a rounded, open-topped crown on a long bole; redwood and incense cedar are columns of drooping
# plumes; young trees are clothed to the ground.
_CROWN_FORMS: dict[str, tuple[_CrownForm, ...]] = {
    "ponderosa_pine": (
        _CrownForm(0.34, 0.215, 0.34, 0.50, (-20.0, 34.0), 58, 0.05, 0.34),
        _CrownForm(0.07, 0.205, 0.10, 0.24, (-14.0, 48.0), 62, 0.04, 0.24),
        _CrownForm(0.24, 0.190, 0.26, 0.36, (-18.0, 40.0), 60, 0.05, 0.30),
        _CrownForm(0.42, 0.230, 0.46, 0.62, (-16.0, 26.0), 50, 0.05, 0.40),
    ),
    "coast_redwood": (
        _CrownForm(0.22, 0.165, 0.22, 0.34, (-34.0, 16.0), 74, 0.20, 0.30),
        _CrownForm(0.05, 0.185, 0.08, 0.22, (-24.0, 30.0), 66, 0.14, 0.22),
        _CrownForm(0.30, 0.150, 0.34, 0.46, (-36.0, 8.0), 66, 0.22, 0.38),
        _CrownForm(0.14, 0.170, 0.16, 0.28, (-30.0, 22.0), 72, 0.18, 0.26),
    ),
    "incense_cedar": (
        _CrownForm(0.13, 0.175, 0.16, 0.30, (-28.0, 28.0), 70, 0.16, 0.26),
        _CrownForm(0.04, 0.195, 0.08, 0.20, (-20.0, 38.0), 64, 0.12, 0.20),
        _CrownForm(0.20, 0.165, 0.24, 0.42, (-32.0, 18.0), 68, 0.18, 0.34),
        _CrownForm(0.10, 0.180, 0.12, 0.26, (-24.0, 32.0), 68, 0.14, 0.24),
    ),
}


def _crown_radius(form: _CrownForm, t: np.ndarray) -> np.ndarray:
    """Outline of the crown, as a share of the height; `t` runs from the lowest limb (0) to the top (1)."""
    t = np.asarray(t, np.float64)
    below = 0.62 + 0.38 * np.sin(0.5 * math.pi * np.clip(t / form.widest, 0.0, 1.0))
    u = np.clip((t - form.widest) / (1.0 - form.widest), 0.0, 1.0)
    above = 1.0 - (1.0 - form.top) * u**1.25
    close = np.sqrt(np.clip((1.0 - t) / 0.10, 0.0, 1.0))  # the last tenth rounds off to the leader
    return form.reach * np.where(t < form.widest, below, above) * (0.16 + 0.84 * close)


def _stem_axis(h_m: float, seed: int):
    """Horizontal offset `(x, z)` of a stem at height `y`: 0.6-2.6 deg of lean, one sweep and a crook below the top."""
    rng = np.random.default_rng(seed)
    lean, az = math.tan(math.radians(float(rng.uniform(0.6, 2.6)))), float(rng.uniform(0.0, 2.0 * math.pi))
    sweep, az2 = float(rng.uniform(0.006, 0.016)) * h_m, az + float(rng.uniform(1.0, 2.4))
    kink, az3, y3 = float(rng.uniform(0.008, 0.022)) * h_m, float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.66, 0.82))

    def at(y: np.ndarray | float) -> np.ndarray:
        f = np.clip(np.asarray(y, np.float64) / h_m, 0.0, 1.2)
        a, b, c = lean * h_m * f, sweep * np.sin(math.pi * f), kink * _smoothstep(y3, 1.0, f)
        return np.stack([a * math.cos(az) + b * math.cos(az2) + c * math.cos(az3), a * math.sin(az) + b * math.sin(az2) + c * math.sin(az3)], axis=-1)

    return at


def _conifer_crown(form: _CrownForm, h_m: float, seed: int) -> tuple[list[tuple[int, list[float], list[float], float]], np.ndarray]:
    """Boughs `(variant, position, quaternion, scale)` of a distant conifer, and how deep each lies inside the crown (0..1).

    Limbs leave the stem along a golden-angle spiral at jittered heights, so they never line up in rings. Their length follows
    `_crown_radius`, modulated by wind (longer to leeward), by slow bays round the stem and by broken limbs. Each limb is
    covered with overlapping boughs from its tip to the stem, and short boughs close the core: no level of the crown shows a
    bare pole. The top is a leader between two or three rivals.
    """
    rng = np.random.default_rng(seed)
    axis = _stem_axis(h_m, seed)
    wind = float(rng.uniform(0.0, 2.0 * math.pi))
    crown = (1.0 - form.base) * h_m
    out: list[tuple[int, list[float], list[float], float]] = []
    depth: list[float] = []

    def _add(p: np.ndarray, az: float, pitch: float, scale: float, inner: float) -> None:
        yaw = math.atan2(-math.cos(az), -math.sin(az))  # a bough points along its local -z
        sy, cy, sx, cx = math.sin(0.5 * yaw), math.cos(0.5 * yaw), math.sin(0.5 * pitch), math.cos(0.5 * pitch)
        out.append((len(out), [float(c) for c in p], [cy * sx, sy * cx, -sy * sx, cy * cx], scale))
        depth.append(float(np.clip(inner, 0.0, 1.0)))

    bays = [(float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(0.15, 0.8)), float(rng.uniform(0.35, 0.65))) for _ in range(4)]
    for i in range(form.limbs):
        # Limbs crowd towards the base, where they are longest
        t = 1.0 - (1.0 - (i + float(rng.uniform(0.0, 1.0))) / form.limbs) ** 0.80
        az = 2.399963 * i + float(rng.normal(0.0, 0.30))
        reach = float(_crown_radius(form, t)) * h_m
        reach *= 1.0 + 0.20 * math.cos(az - wind)
        for az_b, t_b, w_b in bays:
            d_az = math.remainder(az - az_b, 2.0 * math.pi)
            reach *= 1.0 - form.ragged * math.exp(-((d_az / w_b) ** 2) - ((t - t_b) / 0.13) ** 2)
        limb = reach * float(np.clip(1.0 + 0.5 * form.ragged * rng.normal(), 0.55, 1.22))
        if rng.random() < 0.05:
            limb *= 0.4  # snapped by snow or wind
        pitch = math.radians(form.droop[0] + (form.droop[1] - form.droop[0]) * t**1.5 + float(rng.normal(0.0, 6.0)))
        y0 = form.base * h_m + crown * 0.955 * t
        x0, z0 = axis(y0)
        scale = float(np.clip(0.50 * limb, 0.42, 1.50))
        tip = max(limb - 0.45 * scale * math.cos(pitch), 0.10)
        for q in np.arange(tip, 0.10 * tip, -0.62 * scale) if tip > 0.5 else (tip,):
            f = q / max(tip, 1e-6)
            swing = float(rng.normal(0.0, 0.20)) * q
            # Limbs sag towards mid-length and their tips turn up again
            y = y0 + q * math.tan(pitch) - 0.10 * limb * math.sin(math.pi * f) - form.hang * limb * float(rng.uniform(0.0, 1.0))
            p = np.array([x0 + q * math.cos(az) - swing * math.sin(az), y, z0 + q * math.sin(az) + swing * math.cos(az)])
            _add(p, az + float(rng.normal(0.0, 0.25)), pitch + math.radians(14.0) * f, scale * float(rng.uniform(0.85, 1.15)), 1.0 - f * limb / max(reach, 1e-6))
    # Light-trapping core: short boughs right round the stem
    n_core = int(math.ceil(crown / 0.45))
    for k in range(n_core):
        t = (k + float(rng.uniform(0.0, 1.0))) / n_core
        r = 0.34 * float(_crown_radius(form, t)) * h_m
        y = form.base * h_m + 0.95 * crown * t
        az = 2.399963 * k + 1.3
        _add(np.array([*axis(y), 0.0])[[0, 2, 1]] + np.array([r * math.cos(az), y, r * math.sin(az)]), az, math.radians(form.droop[0]), float(np.clip(1.5 * r, 0.45, 1.35)), 0.9)
    for k in range(3 if form.top > 0.4 else 2):
        y = h_m * (0.985 - 0.035 * k)
        r = 0.0 if k == 0 else 0.55 * form.top * form.reach * h_m * float(rng.uniform(0.5, 1.0))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        _add(np.array([*axis(y), 0.0])[[0, 2, 1]] + np.array([r * math.cos(az), y, r * math.sin(az)]), az, math.radians(78.0), 0.42, 0.0)
    return out, np.asarray(depth)


def _conifer_stem(h_m: float, dbh_m: float, seed: int, crown_base: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stem of `_conifer_crown` with the same `seed`: 8-sided, flared at the root, tapering along the curved axis.

    Above `crown_base` (share of the height) it stands in the shade of its foliage, which the sparse tufts cannot cast.
    """
    f = np.array([-0.03, 0.0, 0.025, 0.10, 0.22, 0.36, 0.50, 0.64, 0.78, 0.90, 0.975])
    rad = 0.5 * dbh_m * np.interp(f, [-0.03, 0.0, 0.025, 0.10, 0.5, 0.9, 0.975], [1.7, 1.55, 1.22, 1.0, 0.66, 0.20, 0.05])
    a = np.linspace(0.0, 2.0 * math.pi, 9)
    c = _stem_axis(h_m, seed)(f * h_m)
    y = np.repeat((f * h_m)[:, None], 9, axis=1)
    P = np.stack([c[:, :1] + rad[:, None] * np.cos(a), y, c[:, 1:] + rad[:, None] * np.sin(a)], axis=-1).reshape(-1, 3)
    N = np.tile(np.column_stack([np.cos(a), np.zeros(9), np.sin(a)]), (len(f), 1))
    U = np.column_stack([np.tile(np.arange(9) / 8.0, len(f)), P[:, 1] / 2.0])
    i, j = np.meshgrid(np.arange(len(f) - 1), np.arange(8), indexing="ij")
    v = (9 * i + j).ravel()
    shade = np.repeat(1.0 - 0.66 * _smoothstep(crown_base - 0.06, crown_base + 0.14, f), 9)[:, None]
    return P, N, U, np.column_stack([v, v + 9, v + 1, v + 1, v + 9, v + 10]).ravel().astype(np.uint32), np.column_stack([np.repeat(shade, 3, axis=1), np.ones(len(P))])


def _needle_tuft_crown(boughs: list, h_m: float, rng: np.random.Generator, snow: float, depth: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pine crown for trees beyond ~15 m from the core: opaque needle blades along the shoots of the real branch skeleton.

    Each bough carries 64 blades, 30-50 cm long and 5 cm wide at the base; one stands for a few fascicles. They are spread
    through the flat cushion of the bough and all sweep forward and up: blades radiating from a few points would read as leaves.
    `depth` (0 at the outline, 1 at the stem) darkens the shaded, sparser foliage inside the crown.
    """
    k = 64
    pos = np.array([b[1] for b in boughs], np.float64)[:, None]
    q = np.array([b[2] for b in boughs], np.float64)
    scl = np.array([b[3] for b in boughs], np.float64)[:, None, None]
    fwd = -np.column_stack([2.0 * (q[:, 0] * q[:, 2] + q[:, 3] * q[:, 1]), 2.0 * (q[:, 1] * q[:, 2] - q[:, 3] * q[:, 0]), 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)])
    side = np.cross(fwd, [0.0, 1.0, 0.0])
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    fwd, side = fwd[:, None], side[:, None]
    n_b = len(pos)
    along = rng.uniform(-0.25, 0.80, (n_b, k, 1))
    # The cushion is widest at a third of its length and thin; its upper face is domed
    half = 0.52 * np.sqrt(np.clip(1.0 - ((along - 0.15) / 0.75) ** 2, 0.05, 1.0))
    across = half * np.clip(rng.normal(0.0, 0.52, (n_b, k, 1)), -1.1, 1.1)
    up = 0.16 * (1.0 - (across / 0.6) ** 2) + rng.normal(0.0, 0.07, (n_b, k, 1))
    y = np.array([0.0, 1.0, 0.0])
    c = pos + scl * (fwd * along + side * across + y * up)
    d = 0.75 * fwd + side * (1.1 * across) + 0.50 * y + rng.normal(0.0, 0.34, (n_b, k, 3))
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    w = np.cross(d, rng.normal(0.0, 1.0, d.shape))
    w /= np.maximum(np.linalg.norm(w, axis=2, keepdims=True), 1e-6)
    ln = rng.uniform(0.32, 0.54, (n_b, k, 1)) * np.clip(scl, 0.55, 1.15)
    tri = np.stack([c - 0.035 * w, c + 0.035 * w, c + ln * d], axis=2).reshape(-1, 3)
    n = np.repeat((0.35 * d + side * (0.8 * across) + 0.65 * y).reshape(-1, 3), 3, axis=0)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    h_f = np.clip(tri[:, 1:2] / h_m, 0.0, 1.0)
    # Bough to bough tone, and sunlit upper blades over a shaded underside
    tone = np.repeat(0.55 * rng.uniform(0.0, 1.0, (n_b, 1, 1)) + 0.45 * np.clip(0.5 + 3.0 * (up - 0.10), 0.0, 1.0), 3, axis=2).reshape(-1, 1)
    col = np.array([0.034, 0.066, 0.025]) + (0.45 * h_f + 0.55 * tone) * np.array([0.060, 0.072, 0.024])
    if depth is not None:
        inner = np.repeat(np.asarray(depth, np.float64), 3 * k)[:, None]
        col = col * (1.0 - 0.58 * inner**0.8)
    if snow > 0.0:
        lay = snow * np.clip((n[:, 1:2] - 0.15) / 0.6, 0.0, 1.0)
        col = col * (1.0 - lay) + np.array([0.72, 0.79, 0.88]) * lay
    uv = np.tile([[0.2, 0.0], [0.8, 0.0], [0.5, 1.0]], (len(tri) // 3, 1))
    return tri, n, uv, np.arange(len(tri), dtype=np.uint32), np.column_stack([col, np.ones(len(tri))])


_OCEAN_WIND_MS = 6.0
_OCEAN_TILE_M = 48.0


def _synthesize_ocean_waves(res: int = 512, tile_m: float = _OCEAN_TILE_M, wind_ms: float = _OCEAN_WIND_MS, seed: int = 41) -> tuple[np.ndarray, np.ndarray, float]:
    """Random-phase directional sea surface; returns `(slope_x, slope_z, unresolved_slope_variance)`.

    Pierson-Moskowitz-type k^-4 variance spectrum with a cos^2 directional spread about the wind (+30 deg from +x).
    Every wavevector of the tile carries its own Rayleigh amplitude and phase, so no wave train repeats inside it. The
    total slope variance is Cox & Munk (1954), 0.003 + 0.00512 U; its k^-2-weighted share is constant per octave, so
    the part between the tile's Nyquist wavelength and the 5 mm capillary cutoff belongs in the microfacet roughness.
    """
    rng = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(res, d=tile_m / res) * 2.0 * math.pi
    kx, kz = np.meshgrid(k1, k1)
    k = np.hypot(kx, kz)
    k_nyq = math.pi * res / tile_m
    k_peak = 0.88 * 9.81 / (wind_ms * wind_ms)
    ang = np.arctan2(kz, kx) - math.radians(30.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where((k > 0.0) & (k < 0.8 * k_nyq), k**-4.0 * np.exp(-1.25 * (k_peak / k) ** 2), 0.0)
    S = S * (0.08 + 0.92 * np.maximum(0.0, np.cos(ang)) ** 2)
    amp = np.sqrt(np.nan_to_num(S)) * (rng.standard_normal((res, res)) + 1j * rng.standard_normal((res, res)))
    sx = np.real(np.fft.ifft2(1j * kx * amp))
    sz = np.real(np.fft.ifft2(1j * kz * amp))
    mss = 0.003 + 0.00512 * wind_ms
    k_cap = 2.0 * math.pi / 0.005
    k_lo = max(k_peak, 2.0 * math.pi / tile_m)
    resolved = math.log(0.8 * k_nyq / k_lo) / math.log(k_cap / k_lo)
    s = math.sqrt(mss * resolved / float(np.mean(sx * sx + sz * sz)))
    return (sx * s).astype(np.float32), (sz * s).astype(np.float32), mss * (1.0 - resolved)


def _roughness_from_slope_variance(mss: float) -> float:
    """glTF perceptual roughness of a GGX lobe with total mean-square slope `mss` (alpha^2 = mss)."""
    return float(math.sqrt(math.sqrt(max(mss, 0.0))))


def _ocean_ring_optics(offshore_m: float, mss_res: float, mss_sub: float, eye_m: float = 12.0) -> tuple[float, float]:
    """(normal-map scale, perceptual roughness) of the sea `offshore_m` metres outside the simulated core.

    Waves grow from the sheltered core water (25 % of open-sea slope) to the full spectrum over ~120 m of fetch. A pixel
    seen from `eye_m` covers d^2 / (eye * 700 px/rad) along the view ray; waves shorter than that cannot be resolved, and
    their share of the slope variance (log-uniform over 0.6..48 m wavelengths) moves from the normal map to roughness.
    """
    d = max(offshore_m, 0.0) + 40.0
    s = min(max(offshore_m, 0.0) / 120.0, 1.0)
    shelter = 0.25 + 0.75 * s * s * (3.0 - 2.0 * s)
    footprint = d * d / (eye_m * 700.0)
    seen = 1.0 - min(max(math.log(footprint / 0.6) / math.log(_OCEAN_TILE_M / 0.6), 0.0), 0.99)
    hidden = 1.0 - seen
    return shelter * math.sqrt(seen), max(0.022, _roughness_from_slope_variance(shelter**2 * hidden * (mss_res + mss_sub)))


# Diffuse albedo of the light that deep clear water sends back up, per open-sea biome
_PELAGIC_ALBEDO: dict[str, tuple[float, float, float]] = {
    "coastal_bluff": (0.008, 0.026, 0.040), "arctic_tundra_fjord": (0.010, 0.024, 0.036), "mangrove_karst_wetland": (0.010, 0.032, 0.028),
}


def _water_leaving_albedo(depth_m: np.ndarray, att_rgb, att_dist_m: float, bed_albedo, pelagic) -> np.ndarray:
    """Diffuse albedo of a sea over a floor `depth_m` below it, for water drawn as an opaque surface.

    Beer-Lambert over 1.2 depths fades the floor into the deep-water colour. The renderer attenuates only the view ray, which
    leaves a floor at a slant; with the same path an opaque sea joins one that is drawn refractive over the same floor.
    """
    T = np.asarray(att_rgb, np.float64) ** (1.2 * np.maximum(np.asarray(depth_m, np.float64), 0.0)[..., None] / float(att_dist_m))
    return np.asarray(bed_albedo, np.float64) * T + np.asarray(pelagic, np.float64) * (1.0 - T)


def _ocean_ring_surface(clear: dict, offshore_m: float, mss_res: float, mss_sub: float, r_max: float, *, opaque: bool, calm: float = 1.0) -> dict:
    """Material of one sea ring, from the refractive water material `clear` and the wave field at its distance.

    The engine blurs refraction in one step at a roughness of 0.03, so a clear ring stays at 0.027 and its glitter comes from
    the normal map alone. An opaque ring has no such limit: its normal map keeps only the swell (16 % of the resolved slope
    variance) and the rest is roughness, or the waves would alias into white dots at these grazing angles. It stops at 0.20,
    short of the sea's real ~0.43: from 0.26 on the engine has no reflection pass for dielectrics and the sea turns to noise.
    `calm` scales the wave slopes of rings that still lie in the lee of the coast.
    """
    m = copy.deepcopy(clear)
    k_n, rough = _ocean_ring_optics(offshore_m, mss_res, mss_sub)
    if opaque:
        rough = _roughness_from_slope_variance(rough**4 + (1.0 - 0.16) * k_n**2 * mss_res)
        k_n *= 0.4
        for ext in ("KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_clearcoat"):
            m["extensions"].pop(ext, None)
    k_n, rough = k_n * calm, rough * math.sqrt(calm)  # roughness^4 = slope variance
    rough = min(rough, 0.20 if opaque else 0.027)
    m["normalTexture"]["scale"] = round(k_n, 4)
    m["pbrMetallicRoughness"]["roughnessFactor"] = round(min(1.0, rough / max(r_max, 1e-4)), 4)
    return m


def _build_ocean_horizon_ring(
    ocean_y: float, r_in: float, r_out: float, wave_tile_m: float = _OCEAN_TILE_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flat sea ring between square half-widths `r_in` and `r_out`, tessellated so its wave UVs never repeat exactly.

    UV = p / tile + a slow warp built from incommensurate wavelengths. The warp gradient stays below 0.2 (wave lengths
    and slopes change < 20 %) while its amplitude reaches a full tile, so neighbouring tiles never line up in rows.
    """
    n_t = 256
    n_r = max(4, int(math.ceil(math.log(r_out / r_in) / math.log(1.12))))
    t = np.linspace(-1.0, 1.0, n_t // 4 + 1)[:-1]
    o = np.ones_like(t)
    sq = np.concatenate([np.stack([t, -o], -1), np.stack([o, t], -1), np.stack([-t, o], -1), np.stack([-o, -t], -1)])
    rad = r_in * (r_out / r_in) ** np.linspace(0.0, 1.0, n_r + 1)
    p = (rad[:, None, None] * sq[None]).reshape(-1, 2)
    m = len(sq)
    x, z = p[:, 0] / wave_tile_m, p[:, 1] / wave_tile_m
    wu = 0.62 * np.sin(0.171 * x + 0.113 * z + 0.7) + 0.38 * np.sin(-0.097 * x + 0.236 * z + 2.1)
    wv = 0.62 * np.sin(-0.131 * x + 0.157 * z + 4.0) + 0.38 * np.sin(0.223 * x + 0.081 * z + 1.3)
    P = np.stack([p[:, 0], np.full(len(p), ocean_y), p[:, 1]], axis=-1).astype(np.float32)
    N = np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (len(P), 1))
    U = np.stack([x + wu, z + wv], axis=-1).astype(np.float32)
    C = np.tile(np.array([[0.92, 0.96, 0.98, 1.0]], np.float32), (len(P), 1))
    i, j = np.meshgrid(np.arange(n_r), np.arange(m), indexing="ij")
    a, b = (i * m + j).ravel(), (i * m + (j + 1) % m).ravel()
    I = np.concatenate([np.stack([a, b, a + m], -1), np.stack([b, b + m, a + m], -1)]).astype(np.uint32).reshape(-1)
    return P, N, U, I, C


def _clear_glazing_maps(res: int = 512, seed: int = 77) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Dry annealed float glass for one 2 m tile: tin-bath waviness (~0.2 mrad slopes) and a faint dust film.

    `architectural_glass_2k` models a rain-covered pane; its 380 droplet lenses are right in rain, but on a dry sunlit
    facade every pixel refracts through several of them and the transmitted image turns into noise. Roughness is that of
    a polished surface and stays below 0.03 everywhere: from there the engine jitters the refracted ray stochastically.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(res) / res * 2.0 * math.pi
    yy, xx = np.meshgrid(t, t, indexing="ij")
    ph = rng.uniform(0.0, 2.0 * math.pi, 6)
    sx = 2.0e-4 * (np.cos(2 * xx + yy + ph[0]) + 0.6 * np.cos(3 * xx - 2 * yy + ph[1]))
    sy = 2.0e-4 * (np.cos(xx + 2 * yy + ph[2]) + 0.6 * np.cos(2 * xx - 3 * yy + ph[3]))
    dust = np.asarray(Image.fromarray(rng.standard_normal((32, 32)).astype(np.float32)).resize((res, res), Image.Resampling.BICUBIC))
    dust = np.clip(0.5 + 0.22 * dust + 0.25 * np.cos(yy + ph[4]), 0.0, 1.0)
    alb = np.dstack([0.885 - 0.05 * dust, 0.940 - 0.05 * dust, 0.920 - 0.05 * dust])
    nrm = np.dstack([0.5 - 0.5 * sx, 0.5 + 0.5 * sy, np.ones_like(sx)])
    mr = np.dstack([np.ones_like(dust), 0.012 + 0.014 * dust, np.zeros_like(dust)])
    return tuple(Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB") for a in (alb, nrm, mr))


def _tinted_window_maps(res: int = 256, seed: int = 78) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Distant windows seen from a sunlit street: dark room behind glass, with blinds lowered by varying amounts.

    One tile holds 4 x 4 windows; box UVs map one window per tile quarter.
    """
    rng = np.random.default_rng(seed)
    c = res // 4
    alb = np.empty((res, res, 3), np.float32)
    rgh = np.full((res, res), 0.06, np.float32)
    for j in range(4):
        for i in range(4):
            cell = np.empty((c, c, 3), np.float32)
            cell[:] = np.array([0.028, 0.034, 0.040], np.float32) * float(rng.uniform(0.7, 1.6))
            n_b = int(c * rng.choice([0.0, 0.0, 0.3, 0.55, 0.9]))
            cell[:n_b] = np.array([0.30, 0.29, 0.26], np.float32) * (0.82 + 0.18 * (np.arange(n_b) % 6 < 4))[:, None, None]
            alb[j * c : (j + 1) * c, i * c : (i + 1) * c] = cell
    nrm = np.zeros((res, res, 3), np.uint8)
    wav = np.sin(np.arange(res) / res * 2.0 * math.pi * 8.0)
    nrm[..., 0] = np.round(127.5 + 1.2 * wav)[None, :]
    nrm[..., 1] = np.round(127.5 + 1.2 * wav)[:, None]
    nrm[..., 2] = 255
    rgh += 0.03 * (alb[..., 0] > 0.15)
    mr = np.dstack([np.full_like(rgh, 255.0), rgh * 255.0, np.zeros_like(rgh)]).round().astype(np.uint8)
    return Image.fromarray(lin_to_srgb_u8(alb), "RGB"), Image.fromarray(nrm, "RGB"), Image.fromarray(mr, "RGB")


def _build_city_context(
    mb_walls: list[tuple[MeshBuilder, float]], mb_win: MeshBuilder, mb_walk: MeshBuilder, mb_iron: MeshBuilder, half_core: float, *, seed: int = 4410,
) -> list[tuple[float, float, float, float, float, float, int]]:
    """Continue the avenue to a closed T-junction: raised sidewalks and street-wall buildings on both sides.

    Returns `(facade x, z, frontage width, roof y, roof centre x, roof depth, side of the street)` of the buildings on the avenue.

    `mb_walls` holds `(builder, texture tile m)` for limestone, brick and precast concrete; each has its own window module
    and trim. Lots are 9-21 m wide and 9-24 m tall with 3.4 m storeys. The street wall starts where the core ends; a second row
    stands behind the courtyard pavilions, so no sightline from the core reaches the bare horizon plane.
    """
    rng = np.random.default_rng(seed)
    y0, storey = 0.02, 3.4
    z_end = half_core + 118.0
    all_faces = ((1, 0), (-1, 0), (0, 1), (0, -1))
    last = [-1]
    lots: list[tuple[float, float, float, float, float, float, int]] = []

    def _building(cx: float, cz: float, sx: float, sz: float, floors: int, faces: tuple[tuple[int, int], ...] = all_faces) -> None:
        # Neighbours never share a material, as lots were built decades apart
        style = int(rng.choice([k for k in range(3) if k != last[0]]))
        last[0] = style
        mb_wall, tile = mb_walls[style]
        bay, hw_up, wh_up, sill_up = ((3.1, 0.85, 1.9, 1.0), (2.45, 0.56, 2.0, 0.85), (3.5, 1.52, 1.75, 1.05))[style]
        h = floors * storey + 1.2
        depth_j = float(rng.uniform(-0.45, 0.0)) if len(faces) == 1 else 0.0  # facades do not line up to the centimetre
        cx += depth_j * faces[0][0]
        if len(faces) == 1 and abs(cx) < 40.0:
            lots.append((cx + 0.5 * sx * faces[0][0], cz, sz, y0 + h, cx, sx, -faces[0][0]))
        _add_box_yup(mb_wall, cx, y0 - 0.3, cz, sx, h + 0.3, sz, uv_tile_m=tile)
        # Crown: deep stone cornice, corbelled brick courses, or a plain precast coping
        if style == 2:
            _add_box_yup(mb_wall, cx, y0 + h, cz, sx + 0.84, 0.30, sz + 0.02, uv_tile_m=tile)
        else:
            for k in range(1 if style == 0 else 3):
                _add_box_yup(mb_wall, cx, y0 + h + 0.22 * k, cz, sx + (1.30 if style == 0 else 0.66 + 0.16 * k), 0.50 if style == 0 else 0.22, sz + 0.02, uv_tile_m=tile)
        p_t = 0.35
        yp = y0 + h + 0.3
        for bx, bz, wx, wz in ((cx, cz + 0.5 * (sz - p_t), sx, p_t), (cx, cz - 0.5 * (sz - p_t), sx, p_t), (cx + 0.5 * (sx - p_t), cz, p_t, sz), (cx - 0.5 * (sx - p_t), cz, p_t, sz)):
            _add_box_yup(mb_wall, bx, yp, bz, wx, 1.0, wz, uv_tile_m=tile)
        # Roofscape: stair bulkhead, air handlers with ducts, and timber-era water tanks on steel legs
        rx, rz = cx + float(rng.uniform(-0.22, 0.22)) * sx, cz + float(rng.uniform(-0.25, 0.25)) * sz
        _add_box_yup(mb_wall, rx, y0 + h, rz, float(rng.uniform(2.6, 4.6)), float(rng.uniform(2.5, 3.4)), float(rng.uniform(2.8, 4.8)), uv_tile_m=tile)
        for _ in range(int(rng.integers(1, 4))):
            ax, az = cx + float(rng.uniform(-0.36, 0.36)) * sx, cz + float(rng.uniform(-0.36, 0.36)) * sz
            _add_box_yup(mb_iron, ax, y0 + h + 0.25, az, float(rng.uniform(1.2, 2.6)), float(rng.uniform(1.0, 1.9)), float(rng.uniform(1.1, 2.2)), uv_tile_m=1.2)
            _add_lathe(mb_iron, (ax + 1.7, y0 + h, az), [(0.16, 0.0), (0.16, 1.9), (0.27, 1.95), (0.27, 2.1), (0.0, 2.3)], sides=10, uv_tile_m=1.0)
        if floors >= 4 and rng.random() < (0.75 if style == 1 else 0.3):
            tx_t, tz_t = cx + float(rng.uniform(-0.25, 0.25)) * sx, cz + float(rng.uniform(-0.25, 0.25)) * sz
            for lx in (-1.0, 1.0):
                for lz in (-1.0, 1.0):
                    _add_box_yup(mb_iron, tx_t + lx, y0 + h, tz_t + lz, 0.16, 3.1, 0.16, uv_tile_m=0.8)
            r_t = float(rng.uniform(1.45, 1.9))
            _add_lathe(mb_iron, (tx_t, y0 + h + 3.0, tz_t), [(0.0, 0.0), (r_t, 0.0), (r_t, 1.0), (r_t + 0.03, 1.02), (r_t + 0.03, 1.10), (r_t, 1.12), (r_t * 0.97, 2.9), (r_t + 0.12, 2.92), (0.0, 3.9)], sides=18, uv_tile_m=1.4)
        if style != 1:
            for fl_band in range(1, floors, 2 if style == 0 else 1):
                _add_box_yup(mb_wall, cx, y0 + fl_band * storey - 0.14, cz, sx + 2.0 * (0.24 if style == 0 else 0.26), 0.22 if style == 0 else 0.42, sz + 0.02, uv_tile_m=tile)
        # Dark metal belt over the shopfronts
        if len(faces) == 1:
            _add_box_yup(mb_iron, cx, y0 + storey - 0.22, cz, sx + 0.44, 0.34, sz - 0.5, uv_tile_m=1.2)
        P, N, U, I = [], [], [], []
        for nx_f, nz_f in faces:
            half_d, width = (0.5 * sx, sz) if nx_f else (0.5 * sz, sx)
            n_b = max(1, int((width - 1.0) // bay))
            tx, tz = float(nz_f), float(-nx_f)  # right-hand direction as seen from outside

            def _bar(s: float, y: float, w: float, hh: float, d: float, mb: MeshBuilder, t: float) -> None:
                """Facade-aligned bar: centre `s` along the face, bottom `y`, width, height, projection."""
                _add_box_yup(mb, cx + nx_f * (half_d + 0.5 * d) + tx * s, y, cz + nz_f * (half_d + 0.5 * d) + tz * s, abs(nx_f) * d + abs(tx) * w, hh, abs(nz_f) * d + abs(tz) * w, uv_tile_m=t)

            # The wall stands in layers: panes at the back, brickwork around them, pilasters in front. Openings are therefore
            # real recesses of 10-25 cm with a jamb, and each bay is framed from the pavement to the crown
            trim = mb_walls[0][0] if style == 1 else mb_wall
            street = len(faces) == 1
            wall_d, pil_d, pil_w = (0.16, 0.30, 0.56) if style == 0 else (0.15, 0.25, 0.46) if style == 1 else (0.20, 0.34, 0.24)
            for b in range(n_b + 1):
                s = (b - 0.5 * n_b) * bay
                lo = -0.5 * width if b == 0 else s - 0.5 * bay + hw_up
                hi = 0.5 * width if b == n_b else s + 0.5 * bay - hw_up
                _bar(0.5 * (lo + hi), y0 + storey, hi - lo, h - storey, wall_d, mb_wall, tile)
                if street:
                    _bar(s, y0 - 0.1, pil_w, h + 0.1, pil_d, mb_wall, tile)
                    if style != 2:
                        _bar(s, y0 - 0.1, pil_w + 0.14, 0.75, pil_d + 0.06, trim, 1.6)
                        _bar(s, y0 + h - 0.42, pil_w + 0.16, 0.42, pil_d + 0.08, trim, 1.6)
            for fl in range(1, floors):
                for b in range(n_b):
                    lo_y = y0 + storey if fl == 1 else y0 + (fl - 1) * storey + sill_up + wh_up
                    _bar((b - 0.5 * (n_b - 1)) * bay, lo_y, 2.0 * hw_up, y0 + fl * storey + sill_up - lo_y, wall_d, mb_wall, tile)
            for b in range(n_b):
                _bar((b - 0.5 * (n_b - 1)) * bay, y0 + (floors - 1) * storey + sill_up + wh_up, 2.0 * hw_up, h - (floors - 1) * storey - sill_up - wh_up, wall_d, mb_wall, tile)
            if street:
                if style == 0:
                    n_d = int(width / 0.62)
                    for k in range(n_d):  # modillions carry the cornice
                        _bar((k - 0.5 * (n_d - 1)) * width / n_d, y0 + h - 0.20, 0.17, 0.22, 0.52, mb_wall, 1.6)
                _add_box_yup(trim, cx + nx_f * (half_d - 0.17), yp + 1.0, cz, 0.56, 0.12, sz, uv_tile_m=1.6)  # weathered coping of the parapet
            for fl in range(floors):
                for b in range(n_b):
                    s = (b - 0.5 * (n_b - 1)) * bay
                    shop = fl == 0
                    wy, wh = y0 + fl * storey + (0.35 if shop else sill_up), (2.65 if shop else wh_up)
                    hw = 0.5 * bay - 0.28 if shop else hw_up
                    if shop:
                        # Shopfront: plinth, frame, two mullions and a transom in dark metal, set around the pane
                        _bar(s, wy - 0.35, 2.0 * hw + 0.2, 0.37, 0.16, mb_wall, tile)
                        for ds in (-hw, -0.34 * hw, 0.34 * hw, hw):
                            _bar(s + ds, wy, 0.07, wh, 0.13, mb_iron, 0.8)
                        _bar(s, wy + wh - 0.62, 2.0 * hw, 0.06, 0.12, mb_iron, 0.8)
                    else:
                        _bar(s, wy - 0.13, 2.0 * hw + 0.24, 0.13, wall_d + 0.13, trim, 1.6)
                        _bar(s, wy + wh, 2.0 * hw + 0.24, 0.20, wall_d + 0.06, trim, 1.6)
                        _bar(s, wy, 0.05, wh, 0.07, mb_iron, 0.8)
                        _bar(s, wy + 0.52 * wh, 2.0 * hw, 0.05, 0.07, mb_iron, 0.8)
                    ox, oz = cx + nx_f * (half_d + 0.04) + tx * s, cz + nz_f * (half_d + 0.04) + tz * s
                    q, r = rng.integers(0, 4, 2) * 0.25
                    k = len(P)
                    for a, v, uu, vv in ((-1, 0, 0.0, 0.25), (1, 0, 0.25, 0.25), (1, 1, 0.25, 0.0), (-1, 1, 0.0, 0.0)):
                        P.append([ox + tx * a * hw, wy + v * wh, oz + tz * a * hw])
                        N.append([nx_f, 0, nz_f])
                        U.append([q + uu, r + vv])
                    I.extend([k, k + 1, k + 2, k, k + 2, k + 3])
            if len(faces) == 1 and rng.random() < 0.6:
                # Flat metal canopy hung on tie rods over the pavement
                cw, cd, cy = width * float(rng.uniform(0.35, 0.8)), float(rng.uniform(1.2, 1.9)), y0 + storey + 0.05
                _bar(0.0, cy, cw, 0.16, cd, mb_iron, 1.0)
                for ds in (-0.45, -0.15, 0.15, 0.45):
                    p0 = np.array([cx + nx_f * half_d + tx * ds * cw, cy + 1.25, cz + nz_f * half_d + tz * ds * cw])
                    _add_tube(mb_iron, np.array([p0, p0 + [nx_f * 0.9 * cd, -1.12, nz_f * 0.9 * cd]]), 0.016, sides=5)
        mb_win.add_chunk(np.asarray(P, np.float32), np.asarray(N, np.float32), np.asarray(U, np.float32), np.asarray(I, np.uint32))

    for side in (-1.0, 1.0):
        for sgn in (-1.0, 1.0):
            z = half_core
            _add_box_yup(mb_walk, side * 14.4, -0.2, sgn * 0.5 * (half_core + z_end), 12.4, 0.36, z_end - half_core, uv_tile_m=2.4)
            z += 1.5
            while z < z_end - 12.0:
                w = float(rng.uniform(9.0, 19.0))
                _building(side * (20.6 + 8.0), sgn * (z + 0.5 * w), 16.0, w, int(rng.integers(3, 7)), ((-int(side), 0),))
                z += w
        z = -half_core - 6.0
        while z < half_core + 6.0:
            w = float(rng.uniform(13.0, 19.0))
            _building(side * 50.0, z + 0.5 * w, 16.0, w, int(rng.integers(4, 8)), ((-int(side), 0),))
            z += w
    for sgn in (-1.0, 1.0):
        for cx in (-46.0, -27.5, -9.0, 9.5, 28.0, 46.5):
            _building(cx, sgn * (z_end + 22.0), 18.2, 18.0, int(rng.integers(4, 8)))
    return lots


def _level_water(water_grid: np.ndarray) -> np.ndarray:
    """Nodes of still water: at least 4 of the 8 neighbours lie at the same level (1 mm). Running water always slopes."""
    p = np.pad(np.where(np.isfinite(water_grid), water_grid, np.nan), 1, constant_values=np.nan)
    ny, nx = water_grid.shape
    same = np.zeros((ny, nx), dtype=int)
    for dj, di in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        same += np.abs(p[1 + dj : ny + 1 + dj, 1 + di : nx + 1 + di] - water_grid) < 1e-3
    return same >= 4


def _snow_laden_atlas(im: Image.Image, cover: float, seed: int, leaf_hue: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Image.Image:
    """Deposit snow clumps on the `cover` share of an evergreen spray atlas (RGBA).

    Snow has to be in the albedo itself: COLOR_0 multiplies the texture, and no tint turns a green texel (linear
    0.06, 0.10, 0.02) white. The bark swatch in the bottom-left corner, used by the twigs, stays bare. `leaf_hue`
    multiplies the texels between the clumps.
    """
    a = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    lin = np.where(a[..., :3] <= 0.04045, a[..., :3] / 12.92, ((a[..., :3] + 0.055) / 1.055) ** 2.4)
    h, w = a.shape[:2]
    rng = np.random.default_rng(seed)
    n = np.zeros((h, w))
    for sg, wt in ((h / 340.0, 0.55), (h / 70.0, 0.45)):
        k = ndimage.gaussian_filter(rng.standard_normal((h, w)), sg, mode="wrap")
        n += wt * k / k.std()
    leaf = a[..., 3] > 0.4
    edge = float(np.quantile(n[leaf], 1.0 - cover))
    snow = 0.92 * np.clip(0.5 + (n - edge) / 0.5, 0.0, 1.0)
    snow[int(0.95 * h) :, : int(0.05 * w)] = 0.0
    lin = lin * np.asarray(leaf_hue, np.float32) * (1.0 - snow[..., None]) + np.array([0.80, 0.84, 0.90], np.float32) * snow[..., None]
    return Image.fromarray(np.dstack([lin_to_srgb_u8(lin), (a[..., 3] * 255.0).round().astype(np.uint8)]), "RGBA")


# Under a closed canopy or on black lava little light comes back: expose for the ground, as a photographer would
_EXPOSURE_GAIN = {"volcanic_basalt_field": 1.28, "yosemite_valley": 1.85, "coastal_bluff": 1.25, "pnw_temperate_rainforest": 1.15, "tropical_rainforest": 1.15}

# Further gain of single views (by the start of their key) under closed crowns, where only a few percent of the daylight arrive
_VIEW_GAIN: dict[str, dict[str, float]] = {
    "yosemite_valley": {"inside_eye_level": 1.7, "ground_macro": 2.0},
    "pnw_temperate_rainforest": {"inside_eye_level": 1.9},
    "tropical_rainforest": {"canopy": 2.95},
    "coastal_bluff": {"canopy": 1.9, "ground_macro": 1.6},
    "alluvial_meander": {"canopy": 2.2},
}

# Fallen-leaf carpets per biome: number of patches, tone of the leaves
_LEAF_CARPET: dict[str, tuple[int, tuple[float, float, float]]] = {
    "yosemite_valley": (1300, (1.0, 0.94, 0.80)),
    "pnw_temperate_rainforest": (1800, (0.92, 0.88, 0.80)),
    "tropical_rainforest": (2000, (0.98, 0.90, 0.74)),
    "alluvial_meander": (1600, (1.05, 1.0, 0.76)),
}
_MOSS_PILLOWS: dict[str, int] = {"pnw_temperate_rainforest": 850, "yosemite_valley": 560, "tropical_rainforest": 600}
_MOSS_ALBEDO = (0.115, 0.155, 0.032)

# Sheltered seas: number of horizon rings that continue the water and the floor of the detailed core
_SHARED_WATER_RINGS = {"mangrove_karst_wetland": 5, "coastal_bluff": 4, "arctic_tundra_fjord": 4}

# Street walls that shade the urban core: (x0, x1, z0, z1, height)
_URBAN_SHADE = ((19.6, 40.0, -60.0, 60.0, 7.0), (-40.0, -19.6, -60.0, 60.0, 7.0))

# Relief below the height grid, on the refined mesh of the rock faces [m], and the most triangles that are refined for it
_CLIFF_REFINED = 36000
_CLIFF_DETAIL_M = {"red_rock_desert": 0.10, "volcanic_basalt_field": 0.12, "tropical_rainforest": 0.10, "alpine_cirque": 0.12, "arctic_tundra_fjord": 0.11, "yosemite_valley": 0.10}

# Hero outcrops per biome: kind, number, least slope [deg], scale range of the largest of a mass, reach of a mass [m], pieces per mass
_OUTCROPS: dict[str, tuple[str, int, float, tuple[float, float], float, int]] = {
    "volcanic_basalt_field": ("columns", 36, 24.0, (0.85, 1.55), 2.6, 9),
    "tropical_rainforest":   ("columns", 20, 26.0, (0.60, 1.10), 2.4, 5),
    "red_rock_desert":       ("buttress", 28, 26.0, (0.85, 1.80), 3.4, 7),
    "coastal_bluff":         ("buttress", 14, 20.0, (0.60, 1.15), 3.2, 5),
    "alpine_cirque":         ("crag", 38, 21.0, (0.80, 2.10), 2.8, 8),
    "yosemite_valley":       ("crag", 18, 22.0, (0.55, 1.40), 2.4, 5),
    "arctic_tundra_fjord":   ("crag", 32, 20.0, (0.75, 1.95), 2.8, 7),
}

_FROTH_CUTOFF = 0.5
_LACE_TILE_M = 1.9
_COLUMN_STRETCH = 4.5  # length / width of the basalt column texture on steep faces


def _waterfall_strands(res: int, seed: int) -> np.ndarray:
    """Periodic field in [0, 1] of the strands of a falling sheet, uniformly distributed: u runs across it, v down it."""
    rng = np.random.default_rng(seed)
    n = np.zeros((res, res))
    # Ropes, threads and torn droplets; all are long along the fall
    for su, sv, w in ((9.0, 150.0, 0.45), (2.6, 60.0, 0.75), (1.0, 20.0, 0.60), (0.8, 4.0, 0.28)):
        k = ndimage.gaussian_filter(rng.standard_normal((res, res)), (sv * res / 512.0, su * res / 512.0), mode="wrap")
        n += w * k / k.std()
    return np.argsort(np.argsort(n, axis=None)).reshape(res, res) / (res * res - 1.0)


def _waterfall_froth_alphas(covers: tuple[float, ...], res: int = 512, seed: int = 31) -> list[np.ndarray]:
    """Froth opacity of a falling sheet per aeration class. All are thresholds of one field, so a denser map contains every
    sparser one and strands run on from class to class. The sheet thins out towards its edges."""
    rank = _waterfall_strands(res, seed)
    u = np.abs(np.linspace(-1.0, 1.0, res))[None, :]
    thin = np.clip((1.02 - u) / 0.45, 0.0, 1.0) ** 0.7
    return [np.clip(0.5 + 4.0 * (rank - (1.0 - c * thin)), 0.0, 1.0).astype(np.float32) for c in covers]


def _waterfall_ripple_normal(res: int = 256, seed: int = 31) -> Image.Image:
    """Tangent-space normals of the clear water under the froth: the ropes of the same sheet, about 5 mm high."""
    h = ndimage.gaussian_filter(_waterfall_strands(res, seed), (3.0, 1.6), mode="wrap")
    hv, hu = (np.roll(h, -1, a) - np.roll(h, 1, a) for a in (0, 1))
    n = np.dstack([-2.4 * hu, 2.4 * hv, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(((0.5 + 0.5 * n) * 255.0).round().astype(np.uint8), "RGB")


def _froth_rgba(alpha: np.ndarray) -> Image.Image:
    """Base colour of froth. Thin rims let some water colour through; thick froth reaches the albedo of dense foam."""
    body = np.clip((alpha - _FROTH_CUTOFF) / (1.0 - _FROTH_CUTOFF), 0.0, 1.0)
    lin = np.dstack([0.56 + 0.28 * body, 0.63 + 0.225 * body, 0.67 + 0.195 * body])
    return Image.fromarray(np.dstack([lin_to_srgb_u8(lin), (alpha * 255.0).round().astype(np.uint8)]), "RGBA")


def _register_froth_material(materials: list[dict], images_png: list[bytes], name: str, alpha: np.ndarray, texel_m: float) -> int:
    """Opaque white froth, cut out at `_FROTH_CUTOFF`. Multiple scattering in the bubbles makes it a bright diffuser."""
    body = np.clip((alpha - _FROTH_CUTOFF) / (1.0 - _FROTH_CUTOFF), 0.0, 1.0)
    hz, hx = np.gradient(ndimage.gaussian_filter(body, 1.0) * 0.008, texel_m)  # 8 mm thick
    n = np.dstack([-hx, hz, np.ones_like(hx)])  # image rows run +z, glTF +Y tangent is -v
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rough = ((0.62 - 0.10 * body) * 255.0).round().astype(np.uint8)
    return register_pbr_material(
        materials, images_png, name, _froth_rgba(alpha),
        Image.fromarray(((0.5 + 0.5 * n) * 255.0).round().astype(np.uint8), "RGB").resize((512, 512), Image.Resampling.LANCZOS),
        Image.fromarray(np.dstack([np.full_like(rough, 255), rough, np.zeros_like(rough)]), "RGB").resize((512, 512), Image.Resampling.BILINEAR),
        normal_scale=0.8, double_sided=True, alpha_mode="MASK", alpha_cutoff=_FROTH_CUTOFF,
    )


def _fall_headwall(H: np.ndarray, extent_m: float, meta: dict) -> np.ndarray:
    """Raise the hill behind a waterfall lip (`meta` of `build_waterfall_column_mesh`) to a bench the stream can come from.

    The free-fall mode puts the lip `drop_m` above the pool, wherever the slope is. This builds the resistant bed it needs: a
    bench just under lip height that dips towards the lip, 0.6 m higher beside the channel, ends in a scarp 0.6-2 m behind the
    lip and tapers off at 29 deg beyond the width of the ledge. Terrain is only ever added, and none in front of the scarp.
    """
    ny, nx = H.shape
    X, Z = np.meshgrid(np.linspace(-0.5, 0.5, nx) * extent_m, np.linspace(-0.5, 0.5, ny) * extent_m)
    (lx, ly, lz), (ux, uz), w = meta["lip_xyz"], meta["dir_xz"], float(meta["width_m"])
    s, t = (X - lx) * ux + (Z - lz) * uz, np.abs((Z - lz) * ux - (X - lx) * uz)
    edge = -2.0 - 1.1 * np.clip(_value_noise(X, Z, 5.0, 717) + 0.3, 0.0, 1.0) * _smoothstep(0.8 * w, 2.0 * w, t)
    bench = ly - 0.15 + 0.10 * np.maximum(-s - 2.2, 0.0) + 0.6 * _smoothstep(0.45 * w, 0.85 * w, t)
    flank = np.maximum(t - max(3.2, 1.2 * w) - 1.8 * np.maximum(_value_noise(X, Z, 4.5, 719), 0.0), 0.0)
    bench = bench + 0.25 * _value_noise(X, Z, 3.2, 720) * _smoothstep(0.5 * w, w, t) - 0.55 * flank * (1.0 + 0.6 * _value_noise(X, Z, 6.0, 718))
    rise = np.clip((-0.6 - s) / np.maximum(-0.6 - edge, 0.3), 0.0, 1.0)
    return (H + rise * np.maximum(bench - H, 0.0)).astype(H.dtype)


def _ledge_transform(P: np.ndarray, N: np.ndarray, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Turn a ledge prototype (flow along +z, lip at the origin) into the flow direction and move its lip under the water."""
    ux, uz = meta["dir_xz"]
    yaw = math.atan2(ux, uz)
    R = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
    return np.asarray(P, np.float64) @ R.T + np.asarray(meta["lip_xyz"]), np.asarray(N, np.float64) @ R.T


def _water_height_grid(water_pos: np.ndarray, ny: int, nx: int, extent_m: float) -> np.ndarray:
    """Water-surface elevation on the `(ny, nx)` terrain nodes from the water mesh vertices (-inf where there is none)."""
    W = np.full((ny, nx), -np.inf, dtype=np.float32)
    ix = np.rint((water_pos[:, 0] / extent_m + 0.5) * (nx - 1)).astype(np.int64)
    iz = np.rint((water_pos[:, 2] / extent_m + 0.5) * (ny - 1)).astype(np.int64)
    W[iz, ix] = water_pos[:, 1]
    return W


def _place_floating_pads(
    want_xz: np.ndarray, W: np.ndarray, H_hi: np.ndarray, extent_m: float, *,
    pad_radius_m: float = 0.55, min_depth_m: float = 0.10, max_depth_m: float = 2.5, spacing_m: float = 1.0, max_cover: float = 0.30, seed: int = 0,
) -> np.ndarray:
    """Positions `(n, 3)` for rooted floating plants, NaN where open water has no room left.

    A plant is placed only where its whole pad disc floats: every sample within `pad_radius_m` has at least
    `min_depth_m` of water over the rendered ground, and the centre is no deeper than its petioles reach. Plants keep the
    position the ecology chose if it qualifies; the others germinate anywhere in the habitat with equal probability
    (moving them to the nearest spot would pile them up along its edge). Pads cover at most `max_cover` of the habitat.
    """
    ny, nx = W.shape
    step = extent_m / (nx - 1)
    n_sub = max(1, int(math.ceil(step / 0.35)))
    g = (np.arange((nx - 1) * n_sub + 1) / ((nx - 1) * n_sub) - 0.5) * extent_m
    X, Z = np.meshgrid(g, g)
    u, v = (X / extent_m + 0.5) * (nx - 1), (Z / extent_m + 0.5) * (ny - 1)
    iu, iv = np.minimum(u.astype(np.int64), nx - 2), np.minimum(v.astype(np.int64), ny - 2)
    fu, fv = u - iu, v - iv
    corners = [W[iv, iu], W[iv, iu + 1], W[iv + 1, iu], W[iv + 1, iu + 1]]
    has = np.isfinite(np.stack(corners)).all(axis=0)
    c = [np.where(has, a, 0.0) for a in corners]
    surf = (1 - fv) * ((1 - fu) * c[0] + fu * c[1]) + fv * ((1 - fu) * c[2] + fu * c[3])
    ground = sample_grid_barycentric_batch(H_hi, extent_m, X.ravel(), Z.ravel()).reshape(X.shape)
    depth = np.where(has, surf - ground, -1.0)
    ok = depth >= min_depth_m
    r_px = int(math.ceil(pad_radius_m / (g[1] - g[0])))
    fits = np.zeros_like(ok)
    core = ok[r_px:-r_px, r_px:-r_px].copy()
    for dj in range(-r_px, r_px + 1):
        for di in range(-r_px, r_px + 1):
            if (dj * dj + di * di) * (g[1] - g[0]) ** 2 <= (pad_radius_m + 1e-6) ** 2:
                core &= ok[r_px + dj : ok.shape[0] - r_px + dj, r_px + di : ok.shape[1] - r_px + di]
    fits[r_px:-r_px, r_px:-r_px] = core
    cand = np.argwhere(fits & (depth <= max_depth_m))
    out = np.full((len(want_xz), 3), np.nan, dtype=np.float64)
    if len(cand) == 0:
        return out
    rng = np.random.default_rng(seed)
    cell = g[1] - g[0]
    cxz = np.stack([g[cand[:, 1]], g[cand[:, 0]]], axis=-1) + rng.uniform(-0.2, 0.2, (len(cand), 2)) * cell
    cy = surf[cand[:, 0], cand[:, 1]]
    n_max = int(max_cover * len(cand) * cell * cell / (math.pi * pad_radius_m**2)) + 1
    free = np.ones(len(cand), dtype=bool)
    n_done = 0
    for k, (wx, wz) in enumerate(want_xz):
        if n_done >= n_max or not free.any():
            break
        d = np.where(free, np.hypot(cxz[:, 0] - wx, cxz[:, 1] - wz), np.inf)
        b = int(np.argmin(d))
        if d[b] > cell:
            b = int(rng.choice(np.nonzero(free)[0]))
        out[k] = (cxz[b, 0], cy[b], cxz[b, 1])
        free &= np.hypot(cxz[:, 0] - cxz[b, 0], cxz[:, 1] - cxz[b, 1]) >= spacing_m
        n_done += 1
    return out


def _build_nurse_log_mesh(
    x: float, z: float, H_m: np.ndarray, extent_m: float, length_m: float, rad_m: float, yaw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a slope-conforming fallen decaying nurse log with capped fractured ends."""
    K, ns = 12, 14
    ca, sa = math.cos(yaw), math.sin(yaw)
    P = np.empty((K * (ns + 1) + 2, 3), np.float32)
    U = np.empty((K * (ns + 1) + 2, 2), np.float32)
    C = np.ones((K * (ns + 1) + 2, 4), np.float32)
    end_centers = []
    for i in range(K):
        t = i / float(K - 1)
        s_off = (t - 0.5) * length_m
        r = rad_m * (1.0 - 0.28 * t) * (0.94 + 0.08 * math.sin(t * 14.0))
        cx, cz = x + ca * s_off, z + sa * s_off
        yg, _ = sample_grid_barycentric(H_m, extent_m, cx, cz)
        cy = yg + r * 0.58  # embedded conformally 42% into slope duff/moss at every station!
        if i == 0 or i == K - 1:
            end_centers.append((cx, cy, cz))
        for j in range(ns + 1):
            a = (j / float(ns)) * 2.0 * math.pi
            rx = -sa * math.cos(a) * r
            ry = math.sin(a) * r
            rz = ca * math.cos(a) * r
            idx = i * (ns + 1) + j
            P[idx] = [cx + rx, cy + ry, cz + rz]
            U[idx] = [j / float(ns), t * length_m * 0.55]
            top_f = max(0.0, math.sin(a))
            C[idx] = [0.68 - 0.14 * top_f, 0.72 + 0.14 * top_f, 0.58 - 0.16 * top_f, 1.0]
    # Fractured end cap centers (zero hollow open cylinders!)
    c0_idx = K * (ns + 1)
    c1_idx = c0_idx + 1
    P[c0_idx] = [end_centers[0][0] - ca * 0.03, end_centers[0][1], end_centers[0][2] - sa * 0.03]
    P[c1_idx] = [end_centers[1][0] + ca * 0.04, end_centers[1][1], end_centers[1][2] + sa * 0.04]
    U[c0_idx] = [0.5, 0.5]; U[c1_idx] = [0.5, 0.5]
    C[c0_idx] = [0.46, 0.34, 0.22, 1.0]; C[c1_idx] = [0.44, 0.32, 0.20, 1.0]
    tris = []
    cols = ns + 1
    for i in range(K - 1):
        for j in range(ns):
            a, b = i * cols + j, i * cols + j + 1
            c, d = (i + 1) * cols + j, (i + 1) * cols + j + 1
            tris.extend([a, b, c, b, d, c])
    # Cap both ends
    for j in range(ns):
        tris.extend([c0_idx, j + 1, j])
        b1 = (K - 1) * cols + j
        tris.extend([c1_idx, b1, b1 + 1])
    I = np.asarray(tris, np.uint32)
    return P, compute_smooth_normals(P, I), U, I, C


# Crowns of one stand differ in leaf age, nitrogen and water status: hue and luminance factors within +-8 % of their mean.
# All are <= 1, as glTF requires of baseColorFactor.
_FOLIAGE_TINTS: tuple[tuple[float, float, float], ...] = (
    (0.93, 0.93, 0.92), (1.00, 0.96, 0.86), (0.86, 0.92, 0.95), (0.99, 1.00, 0.93), (0.86, 0.87, 0.85),
)


def _tinted_material(materials: list[dict], base: int, tint: tuple[float, float, float], cache: dict[tuple[int, tuple[float, float, float]], int]) -> int:
    """Copy of material `base` with its albedo multiplied by `tint`; same name (engine routing) and images (no bytes)."""
    key = (base, tint)
    if key not in cache:
        m = copy.deepcopy(materials[base])
        f = m["pbrMetallicRoughness"].get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        m["pbrMetallicRoughness"]["baseColorFactor"] = [round(float(a) * b, 4) for a, b in zip(f[:3], tint)] + [float(f[3])]
        cache[key] = len(materials)
        materials.append(m)
    return cache[key]


def _yaw_quat(yaw: float) -> list[float]:
    return [0.0, math.sin(0.5 * yaw), 0.0, math.cos(0.5 * yaw)]


def _add_box_yup(
    mb: MeshBuilder, cx: float, y0: float, cz: float, sx: float, sy: float, sz: float, uv_tile_m: float = 2.0,
) -> None:
    """Append a cleanly UV-mapped axis-aligned architectural box `[cx-sx/2..cx+sx/2] x [y0..y0+sy] x [cz-sz/2..cz+sz/2]`."""
    hx, hz = 0.5 * sx, 0.5 * sz
    y1 = y0 + sy
    faces = [
        # (4 corners in CCW order, normal, u-span, v-span)
        ([[cx - hx, y0, cz + hz], [cx + hx, y0, cz + hz], [cx + hx, y1, cz + hz], [cx - hx, y1, cz + hz]], [0, 0, 1], sx, sy),
        ([[cx + hx, y0, cz - hz], [cx - hx, y0, cz - hz], [cx - hx, y1, cz - hz], [cx + hx, y1, cz - hz]], [0, 0, -1], sx, sy),
        ([[cx + hx, y0, cz + hz], [cx + hx, y0, cz - hz], [cx + hx, y1, cz - hz], [cx + hx, y1, cz + hz]], [1, 0, 0], sz, sy),
        ([[cx - hx, y0, cz - hz], [cx - hx, y0, cz + hz], [cx - hx, y1, cz + hz], [cx - hx, y1, cz - hz]], [-1, 0, 0], sz, sy),
        ([[cx - hx, y1, cz + hz], [cx + hx, y1, cz + hz], [cx + hx, y1, cz - hz], [cx - hx, y1, cz - hz]], [0, 1, 0], sx, sz),
    ]
    pts, nrms, uvs, tris = [], [], [], []
    for corners, nrm, us, vs in faces:
        b = len(pts)
        pts.extend(corners)
        nrms.extend([nrm] * 4)
        uvs.extend([[0.0, 0.0], [us / uv_tile_m, 0.0], [us / uv_tile_m, vs / uv_tile_m], [0.0, vs / uv_tile_m]])
        tris.extend([b, b + 1, b + 2, b, b + 2, b + 3])
    mb.add_chunk(
        np.asarray(pts, np.float32), np.asarray(nrms, np.float32),
        np.asarray(uvs, np.float32), np.asarray(tris, np.uint32),
    )


def _add_lathe(mb: MeshBuilder, centre: tuple[float, float, float], profile: list[tuple[float, float]], sides: int = 14, uv_tile_m: float = 0.6) -> None:
    """Append the solid of revolution of `(radius, height)` points about the vertical axis; every ring edge stays sharp."""
    a = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    ca, sa = np.cos(a), np.sin(a)
    P, N, U, I = [], [], [], []
    run = 0.0
    for (r0, y0), (r1, y1) in zip(profile[:-1], profile[1:]):
        dr, dy = r1 - r0, y1 - y0
        ln = max(math.hypot(dr, dy), 1e-6)
        k = sum(len(q) for q in P)
        circ = 2.0 * math.pi * max(r0, r1, 0.02) / uv_tile_m
        for r, y, v in ((r0, y0, run), (r1, y1, run + ln)):
            P.append(np.column_stack([centre[0] + r * ca, np.full(sides + 1, centre[1] + y), centre[2] + r * sa]))
            N.append(np.column_stack([ca * dy / ln, np.full(sides + 1, -dr / ln), sa * dy / ln]))
            U.append(np.column_stack([a / (2.0 * math.pi) * circ, np.full(sides + 1, v / uv_tile_m)]))
        run += ln
        i = k + np.arange(sides)
        I.append(np.column_stack([i, i + sides + 1, i + sides + 2, i, i + sides + 2, i + 1]))
    mb.add_chunk(np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(I).ravel())


def _add_tube(mb: MeshBuilder, path: np.ndarray, radii: np.ndarray | float, sides: int = 10, uv_tile_m: float = 0.6) -> None:
    """Append a round tube swept along `path` (n, 3) with a rotation-minimising frame (no caps)."""
    path = np.asarray(path, np.float64)
    r = np.broadcast_to(np.asarray(radii, np.float64), (len(path),))
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.cross(t[0], [0.0, 0.0, 1.0] if abs(t[0][2]) < 0.9 else [1.0, 0.0, 0.0])
    a = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    P, N, U = [], [], []
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    for k in range(len(path)):
        n = n - t[k] * float(n @ t[k])
        n /= max(float(np.linalg.norm(n)), 1e-9)
        d = np.cos(a)[:, None] * n + np.sin(a)[:, None] * np.cross(t[k], n)
        P.append(path[k] + r[k] * d)
        N.append(d)
        U.append(np.column_stack([a * max(float(r[0]), 0.02) / uv_tile_m, np.full(sides + 1, run[k] / uv_tile_m)]))
    i = (np.arange(len(path) - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    mb.add_chunk(np.concatenate(P), np.concatenate(N), np.concatenate(U), np.column_stack([i, i + 1, i + sides + 2, i, i + sides + 2, i + sides + 1]).ravel())


def _register_vehicle_materials(materials: list[dict], images_png: list[bytes], mat_metal: int, res: int = 128, seed: int = 91) -> dict[str, int]:
    """Automotive finishes on 128 px micro-textures; the vertex colours of a vehicle carry its pigments."""
    rng = np.random.default_rng(seed)

    def _noise(sg: float) -> np.ndarray:
        n = ndimage.gaussian_filter(rng.standard_normal((res, res)), sg, mode="wrap")
        return n / n.std()

    def _reg(name: str, value: np.ndarray, bump: np.ndarray, rough: np.ndarray, metal: float, rgb: tuple[float, float, float] = (1.0, 1.0, 1.0), **kw) -> int:
        alb = np.clip(value[..., None] * np.asarray(rgb), 0.0, 1.0)
        gy, gx = np.gradient(bump)
        n = np.dstack([-gx, gy, np.ones_like(gx)])
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        mr = np.dstack([np.ones_like(rough), np.clip(rough, 0.0, 1.0), np.full_like(rough, metal)])
        return register_pbr_material(
            materials, images_png, name, Image.fromarray(lin_to_srgb_u8(alb), "RGB"),
            *(Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB") for a in (0.5 + 0.5 * n, mr)),
            metallic_factor=1.0 if metal > 0.0 else 0.0, normal_scale=1.0, **kw)

    flake, dirt = _noise(0.6), _noise(9.0)
    film = np.clip(0.90 + 0.035 * flake - 0.05 * np.clip(dirt, 0.0, 2.0), 0.0, 1.0)
    lens = 0.86 + 0.12 * np.sign(np.sin(np.arange(res) * 2.0 * math.pi / 16.0))[None, :] * np.ones((res, 1))
    lamp = lambda name, rgb, strength: _reg(name, lens * 0.9, 0.06 * lens, np.full((res, res), 0.12), 0.0, rgb, clearcoat=1.0, clearcoat_roughness=0.03, emissive_factor=list(rgb), emissive_strength=strength)
    return {
        "body": _reg("AutoPaint", film, 0.012 * flake, 0.34 + 0.05 * np.clip(dirt, -1.0, 2.0), 0.30, clearcoat=0.92, clearcoat_roughness=0.05),
        # Clear glass with a trace of dust; its smoke tint is in the vertex colours. Rougher than 0.03 it would be frosted
        "glass": _reg("AutoTintedGlazing", film, 0.002 * dirt, 0.012 + 0.007 * np.clip(dirt, 0.0, 1.5), 0.0, ior=1.52, transmission=0.92),
        "tire": _reg("AutoRubber", np.clip(0.82 + 0.10 * _noise(1.2), 0.0, 1.0), 0.10 * _noise(1.6), 0.80 + 0.06 * _noise(4.0), 0.0),
        "metal": mat_metal,
        "head_light": lamp("AutoHeadLens", (1.0, 0.96, 0.88), 1.2),
        "tail_light": lamp("AutoTailLens", (1.0, 0.055, 0.035), 1.6),
    }


# Dimensions of `build_urban_parked_vehicle_proto` [m]: half width, rocker and belt height, wheel radius, half wheel base, nose and tail z, shut lines z
_VEHICLE_SECTIONS: dict[str, dict[str, object]] = {
    "sedan": {"hw": 0.91, "low": (0.23, 0.92), "wr": 0.33, "wb": 1.38, "ends": (2.34, -2.30), "doors": (0.84, -0.14, -0.96)},
    "suv":   {"hw": 0.94, "low": (0.32, 1.05), "wr": 0.37, "wb": 1.42, "ends": (2.34, -2.33), "doors": (0.90, -0.20, -1.00)},
    "van":   {"hw": 0.98, "low": (0.30, 1.19), "wr": 0.36, "wb": 1.56, "ends": (2.52, -2.56), "doors": (1.02, 0.02)},
}
_WHEEL_ARCH_CLEARANCE = 1.15  # radius of a wheel arch over that of its tyre


def _mesh_parts(P: np.ndarray, I: np.ndarray, C: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Weld coincident vertices and split a mesh into its connected parts `(P, I, C)`."""
    P, C = np.asarray(P, np.float64), np.asarray(C, np.float64)
    _, first, inv = np.unique(np.round(P, 4), axis=0, return_index=True, return_inverse=True)
    P, C, T = P[first], C[first], inv.reshape(-1)[np.asarray(I, np.int64)].reshape(-1, 3)
    label = _part_labels(T, len(P))
    out = []
    for q in np.unique(label):
        t = T[label[T[:, 0]] == q]
        if len(t):
            used, idx = np.unique(t, return_inverse=True)
            out.append((P[used], idx.reshape(-1), C[used]))
    return out


def _relaxed(P: np.ndarray, I: np.ndarray, rounds: int) -> np.ndarray:
    """Laplacian relaxation: pressed sheet metal has no knife edges."""
    T = np.asarray(I).reshape(-1, 3)
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    deg = np.maximum(np.bincount(e.ravel(), minlength=len(P)), 1)[:, None]
    for _ in range(rounds):
        acc = np.zeros_like(P)
        np.add.at(acc, e[:, 0], P[e[:, 1]])
        np.add.at(acc, e[:, 1], P[e[:, 0]])
        P = 0.55 * P + 0.45 * acc / deg
    return P


def _surface_lookup(uv: np.ndarray, w: np.ndarray):
    """Function `(u, v) -> w` through scattered samples of a sheet: linear inside, nearest sample outside."""
    lin, near = LinearNDInterpolator(uv, w), NearestNDInterpolator(uv, w)

    def _at(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        q = np.column_stack([np.ravel(u), np.ravel(v)])
        r = lin(q)
        return np.where(np.isnan(r), near(q), r)
    return _at


def _panelled(P: np.ndarray, I: np.ndarray, C: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refine a lofted shell twice and give it real side panels; returns `(P, I, C, on_panel)`.

    The prototype closes each side with a fan of triangles from one centre point, which shades as a star. The fan is replaced
    by a triangulation with `cell_m` cells whose x solves Laplace's equation between the fixed rims: the smoothest skin the
    outline allows. The profile outline must be close to convex.
    """
    T = np.asarray(I, np.int64).reshape(-1, 3)
    hubs = np.argsort(-np.bincount(T.ravel(), minlength=len(P)))[:2]  # the two fan centres have by far the highest valence
    fan = np.isin(T, hubs).any(axis=1)
    rim0 = np.zeros((len(P), 2))
    for q, h in enumerate(hubs):
        rim0[np.unique(T[fan & (T == h).any(axis=1)]), q] = 1.0
    A, T = np.column_stack([P, C, rim0]), T[~fan].ravel()
    for _ in range(2):
        A, T, _ = _subdivide(A, T, np.zeros((len(A), 1)))
    e = np.sort(np.concatenate([T.reshape(-1, 3)[:, [0, 1]], T.reshape(-1, 3)[:, [1, 2]], T.reshape(-1, 3)[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    border = np.zeros(len(A), bool)
    border[uniq[cnt == 1]] = True
    tris, on_panel = [T.reshape(-1, 3)], [np.zeros(len(A), bool)]
    n = len(A)
    for q in range(2):
        rim = np.nonzero(border & (A[: len(border), -2 + q] > 0.99))[0]
        zy = A[rim][:, [2, 1]]
        on_panel[0][rim] = True
        gz, gy = np.meshgrid(np.arange(zy[:, 0].min(), zy[:, 0].max(), cell_m), np.arange(zy[:, 1].min(), zy[:, 1].max(), 0.6 * cell_m))
        g = np.column_stack([gz.ravel(), gy.ravel()])
        g = g[(Delaunay(zy).find_simplex(g) >= 0) & (cKDTree(zy).query(g)[0] > 0.4 * cell_m)]
        pts = np.vstack([zy, g])
        t = Delaunay(pts).simplices
        a, b, c = pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]
        t = t[np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) > 1e-7]
        ed = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        W = coo_matrix((np.ones(2 * len(ed)), (ed.ravel(), ed[:, ::-1].ravel())), shape=(len(pts),) * 2).tocsr()
        L = (diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
        k = len(rim)
        x = spsolve(L[k:, k:].tocsc(), -L[k:, :k] @ A[rim, 0])
        s = math.copysign(1.0, float(A[rim, 0].mean()))
        new = np.tile(A[rim].mean(axis=0), (len(g), 1))
        new[:, :3] = np.column_stack([x, g[:, 1], g[:, 0]])
        vid = np.concatenate([rim, n + np.arange(len(g))])
        a, b, c = pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]
        up = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) < 0.0  # outward for +x where this holds
        t[up != (s > 0.0)] = t[up != (s > 0.0)][:, ::-1]
        A, n = np.vstack([A, new]), n + len(g)
        tris.append(vid[t])
        on_panel.append(np.ones(len(g), bool))
    return A[:, :3], np.concatenate(tris).ravel(), A[:, 3 : 3 + C.shape[1]], np.concatenate(on_panel)


def _dressed_vehicle(style: str, paint_rgb: tuple[float, float, float], seed: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Hero vehicle: the prototype with its panels finished as pressed metal and everything mounted on them made flush.

    * Lower shell: the coarse mesh of the prototype turns the arches into notches with straight flanks. The rocker is taken down
      again and circles concentric with the wheels are cut out exactly, each with a rolled lip and a dark liner behind it.
    * Grille, lamps and plates are plane boxes that a curved nose would swallow or leave hanging: they are refined and wrapped on it.
    * Pillars are bands of the greenhouse surface itself instead of tubes along its edges.
    * The glazing has two surfaces 5 mm apart, so light crosses panes and not a solid block.
    Every part is one `(pos, nrm, uv, idx, col)` chunk.
    """
    d = _VEHICLE_SECTIONS[style]
    hw, (y_lo, y_hi), wr, wb = float(d["hw"]), d["low"], float(d["wr"]), float(d["wb"])
    raw = {key: _mesh_parts(P, I, C) for key, (P, _, _, I, C) in build_urban_parked_vehicle_proto(style, paint_rgb, seed).items()}
    out: dict[str, list] = {key: [] for key in raw}
    black = np.array([0.012, 0.012, 0.013, 1.0])
    paint = np.array([*paint_rgb, 1.0])

    def _emit(part: str, P: np.ndarray, I: np.ndarray, C: np.ndarray, crease: float = 35.0) -> None:
        C = np.asarray(C, np.float64)
        out[part].append(_crease_mesh(P, np.asarray(I, np.int64), np.tile(C, (len(P), 1)) if C.ndim == 1 else C, crease, 0.7))

    def _refined(P, I, C, levels):
        for _ in range(levels):
            P, I, C = _subdivide(P, I, C)
        return P, I, C

    def _arch_r(P: np.ndarray) -> np.ndarray:
        return np.hypot(np.abs(P[:, 2]) - wb, P[:, 1] - wr)

    # --- lower shell
    R = _WHEEL_ARCH_CLEARANCE * wr
    shells = sorted((q for q in raw["body"] if len(q[0]) > 60), key=lambda q: q[0][:, 1].min())
    P, I, C = shells[0]
    P = P.copy()
    lifted = (np.abs(P[:, 0]) > 0.66 * hw) & (np.abs(np.abs(P[:, 2]) - wb) < 1.18 * wr) & (P[:, 1] > y_lo + 0.02) & (P[:, 1] < y_hi - 0.12)
    P[lifted, 1] = y_lo
    P, I, C, _ = _panelled(P, I, C, 0.13)
    P = _relaxed(P, I, 3)
    # Flank: a shoulder line under the glass and a shallow scallop along the doors
    N = compute_smooth_normals(P.astype(np.float32), np.asarray(I, np.uint32))
    t_y = (P[:, 1] - y_lo) / (y_hi - y_lo)
    flank = np.clip((np.abs(N[:, 0]) - 0.35) / 0.4, 0.0, 1.0) * (1.0 - _smoothstep(0.80, 0.98, np.abs(P[:, 2]) / abs(float(d["ends"][1]))))
    P[:, 0] += np.sign(P[:, 0]) * flank * (0.030 * np.sin(math.pi * np.clip(t_y, 0.0, 1.0)) + 0.010 * np.exp(-(((t_y - 0.76) / 0.09) ** 2)) - 0.016 * np.exp(-(((t_y - 0.30) / 0.15) ** 2)))
    field = np.maximum(_arch_r(P) - R, 0.56 * hw - np.abs(P[:, 0]))
    n_old = len(P)
    T, A, keep, _ = _cut_triangles_at_level(np.asarray(I, np.int64).reshape(-1, 3), field, np.column_stack([P, C]))
    P, C = A[:, :3], A[:, 3:]
    edge = np.arange(len(P)) >= n_old
    edge &= (np.abs(P[:, 0]) > 0.60 * hw) & (np.abs(_arch_r(P) - R) < 0.05)
    for z0 in (-wb, wb):
        q = edge & (np.abs(P[:, 2] - z0) < 1.6 * R)
        r = np.maximum(np.hypot(P[q, 1] - wr, P[q, 2] - z0), 1e-6)
        P[q, 1], P[q, 2] = wr + (P[q, 1] - wr) * R / r, z0 + (P[q, 2] - z0) * R / r
    used, idx = np.unique(T[keep], return_inverse=True)
    body_P, body_I = P[used], idx.reshape(-1)
    _emit("body", body_P, body_I, C[used], 38.0)
    N = compute_smooth_normals(body_P.astype(np.float32), body_I.astype(np.uint32))
    on_side = {s: _surface_lookup(body_P[m][:, 1:], np.abs(body_P[m][:, 0])) for s in (-1.0, 1.0) for m in [(s * N[:, 0] > 0.45) & (s * body_P[:, 0] > 0.6 * hw)]}
    on_end = {s: _surface_lookup(body_P[m][:, :2], s * body_P[m][:, 2]) for s in (-1.0, 1.0) for m in [(s * N[:, 2] > 0.06) & (s * body_P[:, 2] > 0.55 * abs(float(d["ends"][1])))]}

    for s in (-1.0, 1.0):
        for z0 in (-wb, wb):
            a_lo = math.asin(max((y_lo - wr) / R, -0.9))
            a = np.linspace(a_lo, math.pi - a_lo, 33)
            arc = np.column_stack([np.zeros(33), wr + R * np.sin(a), z0 + R * np.cos(a)])
            arc[:, 0] = s * on_side[s](wr + 1.03 * R * np.sin(a), z0 + 1.03 * R * np.cos(a))
            lip = MeshBuilder("lip", 0)
            _add_tube(lip, arc, 0.011, sides=6)
            Pl, _, _, _, Il = lip.finalize()
            _emit("body", Pl, Il, 0.85 * paint + [0, 0, 0, 0.15], 60.0)
            inner = arc.copy()
            inner[:, 0] = s * 0.55 * hw
            k = np.arange(32)
            liner = np.concatenate([np.column_stack([k, k + 1, k + 34]), np.column_stack([k, k + 34, k + 33])])
            back = np.vstack([[s * 0.55 * hw, wr, z0], inner])
            _emit("tire", np.vstack([arc, inner]), liner, black)
            _emit("tire", back, np.column_stack([np.zeros(32, int), k + 1, k + 2]), black)
        for zd in d["doors"]:  # shut lines: 5 mm gaps that follow the panel
            y = np.linspace(y_lo + 0.09, y_hi - 0.02, 15)
            y = y[np.hypot(abs(zd) - wb, y - wr) > R + 0.03]
            strip = np.concatenate([np.column_stack([s * (on_side[s](y, np.full(len(y), zd + o)) + 0.0015), y, np.full(len(y), zd + o)]) for o in (-0.0025, 0.0025)])
            k = np.arange(len(y) - 1)
            quad = np.concatenate([np.column_stack([k, k + len(y), k + len(y) + 1]), np.column_stack([k, k + len(y) + 1, k + 1])])
            _emit("tire", strip, quad if s < 0.0 else quad[:, ::-1], black)

    # --- greenhouse
    P, I, C = _refined(*shells[1], 2)
    _emit("body", _relaxed(P, I, 3), I, C, 38.0)
    small = [q for q in raw["body"] if len(q[0]) <= 60]
    pillars = [q for q in small if len(q[0]) == 12 and np.ptp(q[0], axis=0).max() > 0.3]
    P, I, _, side_wall = _panelled(*raw["glass"][0], 0.07)
    N = compute_smooth_normals(P.astype(np.float32), np.asarray(I, np.uint32)).astype(np.float64)
    y0, y1 = P[:, 1].min(), P[:, 1].max()
    z_glass = lambda y: np.inf
    rim_e = np.sort(np.asarray(I, np.int64).reshape(-1, 3)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    rim_e = rim_e[side_wall[rim_e].all(axis=1) & (np.abs(N[rim_e, 0]).min(axis=1) < 0.93)]  # where the side walls meet the screens
    rim_p = P[np.unique(rim_e)]
    rim_p = rim_p[(rim_p[:, 1] > y0 + 0.03) & (rim_p[:, 1] < y1 - 0.05)]
    band = np.maximum(P[:, 1] - (y1 - 0.075), np.where(side_wall, 0.058 - cKDTree(rim_p).query(P)[0], -0.05))
    for Pp, _, _ in pillars:
        if Pp[:, 0].mean() < 0.0:
            continue
        order = np.argsort(Pp[:, 1])
        lo, hi = Pp[order[:6]].mean(axis=0)[1:], Pp[order[6:]].mean(axis=0)[1:]
        r_p = 1.3 * float(np.linalg.norm(Pp[order[:6]].mean(axis=0) - Pp[order[0]]))
        u = (hi - lo) / np.linalg.norm(hi - lo)
        dist = np.abs((P[:, 1] - lo[0]) * u[1] - (P[:, 2] - lo[1]) * u[0])
        band = np.maximum(band, np.where(side_wall, r_p - dist, -0.05))  # on the side walls; the screens end at them
        if lo[1] > 0.9:
            z_glass = lambda y, lo=lo, u=u: lo[1] + (y - lo[0]) * u[1] / u[0]
    T_all = np.asarray(I, np.int64).reshape(-1, 3)
    for val, part, rgb, lift in ((band, "body", paint, 0.005), (y0 + 0.055 - P[:, 1], "tire", black, 0.007)):
        T, A, inside, _ = _cut_triangles_at_level(T_all, val, np.column_stack([P, N]))
        if inside.any():
            used, idx = np.unique(T[inside], return_inverse=True)
            _emit(part, A[used, :3] + lift * A[used, 3:], idx.reshape(-1), rgb, 38.0)
    mid = 0.5 * (P.min(axis=0) + P.max(axis=0))
    inner = mid + (P - mid) * (1.0 - 0.010 / np.ptp(P, axis=0))
    T = np.asarray(I, np.int64).reshape(-1, 3)
    _emit("glass", np.concatenate([P, inner]), np.concatenate([T, T[:, ::-1] + len(P)]), np.array([0.61, 0.64, 0.65, 1.0]))

    # --- everything mounted on the panels
    # The outer wall of a tyre of the prototype is at hw + 1.5 cm; it belongs 1.5 cm inside the lip over the wheel
    wheel_in = {s: hw + 0.030 - float(on_side[1.0](np.array([wr + 1.03 * R]), np.array([s * wb]))[0]) for s in (-1.0, 1.0)}
    c_lamp = {s: float(np.mean([0.5 * (P[:, 1].min() + P[:, 1].max()) for P, _, _ in raw[k]])) for s, k in ((1.0, "head_light"), (-1.0, "tail_light"))}
    for key, parts in (("body", small), ("metal", raw["metal"]), ("tire", raw["tire"]), ("head_light", raw["head_light"]), ("tail_light", raw["tail_light"])):
        for P, I, C in parts:
            lo, hi = P.min(axis=0), P.max(axis=0)
            c = 0.5 * (lo + hi)
            sx, sz = math.copysign(1.0, c[0]), math.copysign(1.0, c[2])
            L = abs(float(d["ends"][0 if sz > 0.0 else 1]))
            if any(P is q[0] for q in pillars):
                continue
            if key == "tire":
                C = C * [0.55, 0.55, 0.55, 1.0]  # rubber and cabin plastics
            if key == "body" and len(P) == 8 and C[:, :3].max() > 0.8 * max(paint_rgb):
                P, I, C = _refined(P, I, C, 2)
                P = _relaxed(P, I, 4)  # mirror housings
            if abs(c[0]) > 0.7 * hw and abs(abs(c[2]) - wb) < 1.05 * wr and c[1] < 2.0 * wr and key in ("metal", "tire"):
                P = P - [sx * wheel_in[sz], 0.0, 0.0]  # tyres stand inside the arches, not proud of them
            elif key == "body" and abs(abs(c[0]) - 0.96 * hw) < 0.02 and len(P) == 8:
                P = np.column_stack([sx * (on_side[sx](P[:, 1], P[:, 2]) + 0.5 * (np.abs(P[:, 0]) - 0.96 * hw)), P[:, 1:]])  # door handles
            elif key == "tire" and lo[1] > 0.55 and np.isfinite(z_glass(c[1])):
                over = P[:, 1] > y_hi - 0.05
                P = P.copy()
                P[over, 2] = np.minimum(P[over, 2], z_glass(P[over, 1]) - 0.06 - 0.25 * P[over, 0] ** 2)  # the dashboard stays behind the windscreen
            elif key != "body" and sz * c[2] > L - 0.32 and c[1] < y_hi and hi[1] - lo[1] < 0.25:
                outer = sz * (hi[2] if sz > 0.0 else lo[2])
                is_lamp_trim = (key == "metal" and abs(c[0]) > 0.36 * hw)
                is_lamp = (key in ("head_light", "tail_light")) or is_lamp_trim
                lift = 0.007 if key in ("head_light", "tail_light") else (0.003 if is_lamp_trim else float(np.clip(0.004 + 0.8 * (outer - (L - (0.04 if sz > 0.0 else 0.02))), 0.004, 0.014)))
                P, I, C = _refined(P, I, C, 4 if key == "head_light" else (3 if hi[0] - lo[0] > 0.5 else 2))
                y = P[:, 1] + (y_lo - 0.21 if c[1] < 0.30 else 0.0)
                if key == "metal" and sz > 0.0 and hi[0] - lo[0] > 0.6 and c[1] > 0.36:
                    # Modern subtly tapered hexagonal front grille contour
                    y_grel = (y - c[1]) / max(0.5 * (hi[1] - lo[1]), 0.04)
                    P = np.column_stack([P[:, 0] * (0.80 - 0.07 * (y_grel ** 2)), P[:, 1], P[:, 2]])
                q = np.abs(P[:, 0]) / hw
                if is_lamp:
                    # Sleek tapered almond/cat-eye automotive lamp silhouette hugging the curved fender nose!
                    h_half = 0.036 if key in ("head_light", "tail_light") else 0.041
                    almond = np.clip(1.0 - 0.42 * ((q - 0.58) / 0.22) ** 2, 0.46, 1.0)
                    rel_y = (y - c[1]) / max(0.5 * (hi[1] - lo[1]), 0.02)
                    y = c_lamp[sz] + rel_y * h_half * almond + 0.14 * (q - 0.56) * hw
                    if is_lamp_trim:
                        C = np.tile(np.array([0.16, 0.17, 0.19, 1.0] if sz > 0.0 else [0.18, 0.04, 0.04, 1.0]), (len(P), 1))
                # Shallow flush skin projection onto the curved nose/tail (eliminates blocky box edges!)
                depth_in = np.clip(outer - sz * P[:, 2], 0.0, 0.04)
                P = np.column_stack([P[:, 0], y, sz * (on_end[sz](P[:, 0], y) + lift - 0.32 * depth_in)])
                if key == "head_light":
                    # Smooth level-cut clear automotive optics: satin chrome reflector + crisp LED DRL brow + twin projectors
                    rel = (y - (c_lamp[sz] + 0.14 * (q - 0.56) * hw)) / 0.034
                    glow = np.maximum(
                        np.maximum(
                            0.028 - np.hypot((q - 0.50) * hw, 0.032 * (rel + 0.12)),
                            0.028 - np.hypot((q - 0.64) * hw, 0.032 * (rel + 0.12)),
                        ),
                        0.028 * (rel - 0.52),
                    )
                    T_hl = np.asarray(I, np.int64).reshape(-1, 3)
                    T_c, A_c, inside_c, _ = _cut_triangles_at_level(T_hl, glow, P)
                    if (~inside_c).any():
                        u_r, i_r = np.unique(T_c[~inside_c], return_inverse=True)
                        _emit("metal", A_c[u_r], i_r.reshape(-1), np.array([0.48, 0.51, 0.55, 1.0]), 45.0)
                    if inside_c.any():
                        u_l, i_l = np.unique(T_c[inside_c], return_inverse=True)
                        _emit("head_light", A_c[u_l], i_l.reshape(-1), np.array([0.96, 0.98, 1.00, 1.0]), 45.0)
                    continue
            _emit(key, P, I, C)
    merged = {}
    for key, chunks in out.items():
        off = np.cumsum([0] + [len(c[0]) for c in chunks[:-1]])
        merged[key] = tuple(np.concatenate([c[k] + np.uint32(o) if k == 3 else c[k] for c, o in zip(chunks, off)]) for k in range(5))
    return merged


def _build_streetlamp(mb_iron: MeshBuilder, mb_lens: MeshBuilder) -> None:
    """6.9 m gooseneck lamp standing on y = 0, its arm reaching 1.5 m along +x."""
    _add_lathe(mb_iron, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.21, 0.0), (0.21, 0.05), (0.17, 0.09), (0.15, 0.42), (0.17, 0.46), (0.17, 0.52), (0.115, 0.62), (0.10, 0.98), (0.12, 1.00), (0.12, 1.05), (0.075, 1.10)], sides=16)
    a = np.linspace(0.0, 1.12 * math.pi, 15)
    arm = np.column_stack([0.75 - 0.75 * np.cos(a), 6.15 + 0.75 * np.sin(a), np.zeros(len(a))])
    _add_tube(mb_iron, np.vstack([[[0.0, 1.08, 0.0], [0.0, 3.4, 0.0], [0.0, 5.6, 0.0]], arm]), np.concatenate([[0.075, 0.064, 0.055], np.linspace(0.052, 0.034, len(a))]))
    _add_lathe(mb_iron, (0.0, 0.0, 0.0), [(0.055, 5.52), (0.085, 5.55), (0.085, 5.62), (0.055, 5.66)], sides=12)
    hx, hy = float(arm[-1, 0]), float(arm[-1, 1])
    _add_lathe(mb_iron, (hx, hy - 0.34, 0.0), [(0.265, 0.0), (0.27, 0.02), (0.22, 0.12), (0.11, 0.22), (0.06, 0.27), (0.055, 0.36), (0.0, 0.38)], sides=18)
    _add_lathe(mb_lens, (hx, hy - 0.42, 0.0), [(0.0, 0.0), (0.10, 0.015), (0.17, 0.05), (0.20, 0.09)], sides=14, uv_tile_m=0.9)


def _build_signal_pole(mb_iron: MeshBuilder, mb_green: MeshBuilder, mb_amber: MeshBuilder, mb_red: MeshBuilder, mb_walk: MeshBuilder) -> None:
    """3.6 m signal pole on y = 0: three-lens head facing +z (traffic) and a pedestrian head facing +x (crosswalk)."""
    _add_lathe(mb_iron, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.16, 0.0), (0.16, 0.04), (0.10, 0.12), (0.062, 0.20), (0.055, 3.55), (0.07, 3.57), (0.0, 3.64)])
    _add_box_yup(mb_iron, 0.0, 2.55, 0.16, 0.30, 0.94, 0.17, uv_tile_m=0.6)
    _add_box_yup(mb_iron, 0.0, 2.48, 0.235, 0.44, 1.08, 0.02, uv_tile_m=0.6)
    for k in range(3):
        y = 2.70 + 0.30 * k
        h = np.linspace(-0.10 * math.pi, 1.10 * math.pi, 9)
        ring = np.column_stack([0.115 * np.cos(h), y + 0.115 * np.sin(h)])
        P = np.vstack([np.column_stack([ring, np.full(9, 0.245)]), np.column_stack([ring + [0.0, 0.006], np.full(9, 0.42)])])
        i = np.arange(8)
        hood = np.column_stack([i, i + 1, i + 10, i, i + 10, i + 9, i, i + 10, i + 1, i, i + 9, i + 10]).ravel()
        n = np.column_stack([np.cos(h), np.sin(h), np.zeros(9)])
        mb_iron.add_chunk(P, np.vstack([n, n]), P[:, [0, 2]] / 0.6, hood)
        c = np.linspace(0.0, 2.0 * math.pi, 15)[:-1]
        D = np.vstack([[0.0, y, 0.262], np.column_stack([0.105 * np.cos(c), y + 0.105 * np.sin(c), np.full(14, 0.248)])])
        (mb_green, mb_amber, mb_red)[k].add_chunk(D, np.tile([0.0, 0.0, 1.0], (15, 1)), D[:, :2] * 0.6, np.array([[0, 1 + q, 1 + (q + 1) % 14] for q in range(14)]).ravel())
    _add_box_yup(mb_iron, 0.16, 2.02, 0.0, 0.17, 0.40, 0.38, uv_tile_m=0.6)
    _add_box_yup(mb_walk, 0.25, 2.10, 0.0, 0.012, 0.22, 0.13, uv_tile_m=1.3)
    _add_box_yup(mb_iron, 0.08, 1.02, 0.0, 0.07, 0.20, 0.11, uv_tile_m=0.4)


def _build_cafe_set(mb_iron: MeshBuilder, mb_top: MeshBuilder, mb_canvas: MeshBuilder) -> None:
    """Bistro table with a stone top, two slatted folding chairs along x and a 2.5 m market umbrella, on y = 0."""
    _add_lathe(mb_iron, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.24, 0.0), (0.24, 0.015), (0.05, 0.05), (0.026, 0.09), (0.026, 0.70), (0.13, 0.715), (0.0, 0.72)])
    _add_lathe(mb_top, (0.0, 0.72, 0.0), [(0.0, 0.0), (0.35, 0.0), (0.36, 0.012), (0.35, 0.026), (0.0, 0.026)], sides=28)
    for s in (-1.0, 1.0):
        x0, xb = s * 0.62, s * 0.84
        for k in range(5):
            _add_box_yup(mb_iron, x0 + (k - 2) * 0.082, 0.445, 0.0, 0.066, 0.016, 0.40, uv_tile_m=0.5)
        for zc in (-0.19, 0.19):
            _add_tube(mb_iron, np.array([[x0 - s * 0.20, 0.0, zc], [x0 + s * 0.04, 0.30, zc], [xb, 0.62, zc], [xb + s * 0.05, 0.90, zc]]), 0.011, sides=7)
            _add_tube(mb_iron, np.array([[xb, 0.0, zc], [x0 + s * 0.02, 0.26, zc], [x0 - s * 0.19, 0.45, zc]]), 0.011, sides=7)
        for y in (0.62, 0.70, 0.78, 0.86):
            _add_box_yup(mb_iron, xb + s * (y - 0.62) * 0.18, y, 0.0, 0.014, 0.045, 0.40, uv_tile_m=0.5)
    _add_tube(mb_iron, np.array([[0.0, 0.72, 0.0], [0.0, 1.6, 0.0], [0.0, 2.72, 0.0]]), 0.019, sides=8)
    a = np.linspace(0.0, 2.0 * math.pi, 9)
    for q in range(8):
        # Eight panels of cloth, slack between the ribs, each with a hanging valance
        f, g = np.linspace(0.0, 1.0, 5)[:, None], np.linspace(0.0, 1.0, 5)[None, :]
        ang = a[q] + (a[q + 1] - a[q]) * g
        r = 1.25 * f * (1.0 - 0.055 * np.sin(math.pi * g))
        y = 2.66 - 0.44 * f**1.15 - 0.05 * f * np.sin(math.pi * g)
        P = np.stack([r * np.cos(ang), y, r * np.sin(ang)], -1)
        P = np.concatenate([P, P[-1:] - np.array([0.0, 0.17, 0.0])])
        idx = np.array([[j * 5 + i, j * 5 + i + 1, j * 5 + i + 6, j * 5 + i, j * 5 + i + 6, j * 5 + i + 5] for j in range(5) for i in range(4)])
        V = P.reshape(-1, 3).astype(np.float32)
        N = compute_smooth_normals(V, idx.ravel().astype(np.uint32))
        flip = -1.0 if float(N[:, 1].mean()) < 0.0 else 1.0
        up = idx.reshape(-1, 3) if flip > 0.0 else idx.reshape(-1, 3)[:, ::-1]
        uv = V[:, [0, 2]] / 0.9
        mb_canvas.add_chunk(V, N * flip, uv, up.ravel())
        mb_canvas.add_chunk(V - np.float32(0.004) * N * flip, -N * flip, uv, up[:, ::-1].ravel())


def _build_shop_bay(mb_shelf: MeshBuilder, mb_goods: MeshBuilder, seed: int) -> None:
    """Stocked wall shelving 5.6 m wide along z, facing -x from x = 0, with a counter in front; goods in vertex colours."""
    rng = np.random.default_rng(seed)
    palette = np.array([[0.62, 0.16, 0.08], [0.82, 0.62, 0.30], [0.10, 0.24, 0.34], [0.74, 0.70, 0.62], [0.16, 0.30, 0.18], [0.36, 0.20, 0.11], [0.86, 0.80, 0.70]])

    def _goods(x: float, y: float, z: float, sx: float, sy: float, sz: float) -> None:
        tmp = MeshBuilder("goods", mb_goods.mat_idx)
        _add_box_yup(tmp, x, y, z, sx, sy, sz, uv_tile_m=0.8)
        P, N, U, _, I = tmp.finalize()
        mb_goods.add_chunk(P, N, U, I, np.tile([*(palette[rng.integers(len(palette))] * rng.uniform(1.4, 2.2)), 1.0], (len(P), 1)).astype(np.float32))

    for z in (-2.8, -1.4, 0.0, 1.4, 2.8):
        _add_box_yup(mb_shelf, -0.18, 0.0, z, 0.36, 3.0, 0.05, uv_tile_m=1.0)
    for y in (0.10, 0.62, 1.14, 1.66, 2.18, 2.70):
        _add_box_yup(mb_shelf, -0.18, y, 0.0, 0.38, 0.035, 5.6, uv_tile_m=1.0)
        z = -2.7
        while z < 2.6:
            w, h = float(rng.uniform(0.07, 0.30)), float(rng.uniform(0.12, 0.40))
            if rng.random() < 0.82:
                _goods(-0.20 - 0.04 * float(rng.random()), y + 0.035, z + 0.5 * w, 0.22, h, 0.92 * w)
            z += w + float(rng.choice([0.0, 0.02, 0.12]))
    _add_box_yup(mb_shelf, -2.2, 0.0, 0.3, 0.62, 0.98, 2.6, uv_tile_m=1.0)
    _add_box_yup(mb_shelf, -2.2, 0.98, 0.3, 0.74, 0.05, 2.75, uv_tile_m=1.0)
    for z in (-0.7, -0.2, 0.5, 1.2):
        _goods(-2.2, 1.03, z, 0.26, float(rng.uniform(0.12, 0.42)), 0.30)


def _two_sided(P: np.ndarray, U: np.ndarray, I: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cloth whose front and back share vertices: flat-shaded triangles, each lit by its own side."""
    T = np.asarray(I, np.int64).reshape(-1)
    Pt = np.asarray(P, np.float32)[T]
    fn = np.cross(Pt[1::3] - Pt[0::3], Pt[2::3] - Pt[0::3])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
    return Pt, np.repeat(fn, 3, axis=0).astype(np.float32), np.asarray(U, np.float32)[T], np.arange(len(T), dtype=np.uint32), np.asarray(C, np.float32)[T]


def _cafe_spots(taken_xz: np.ndarray, *, side: float, z_max: float, n: int) -> list[tuple[float, float]]:
    """`n` places for a table group on the pavement of one `side` (-1 or +1), as far from everything in `taken_xz` as possible.

    Groups keep to 10.6 < |x| < 17.6, between the kerb zone and the shopfronts, and leave the crossing (|z| < 4.4 m) free.
    """
    gx, gz = np.meshgrid(np.arange(10.6, 17.61, 0.35), np.arange(-z_max, z_max + 0.01, 0.35))
    cand = np.column_stack([side * gx.ravel(), gz.ravel()])
    cand = cand[np.abs(cand[:, 1]) > 4.4]
    out: list[tuple[float, float]] = []
    taken = np.asarray(taken_xz, np.float64).reshape(-1, 2)
    for _ in range(n):
        free = cKDTree(taken).query(cand)[0]
        if out:
            free = np.minimum(free, 0.5 * cKDTree(np.asarray(out)).query(cand)[0])
        k = int(np.argmax(np.minimum(free, 2.4) - 0.02 * np.abs(cand[:, 1])))
        if free[k] < 1.6:
            break
        out.append((float(cand[k, 0]), float(cand[k, 1])))
    return out


def _build_tree_grate(mb_iron: MeshBuilder, mb_kerb: MeshBuilder, half: float = 0.78, hole: float = 0.30) -> None:
    """Square cast-iron grate of radial-cut slats in two leaves, inside a raised granite kerb collar."""
    w, top = 0.15, 0.115
    for s in (-1.0, 1.0):
        _add_box_yup(mb_kerb, s * (half + 0.5 * w), -0.12, 0.0, w, 0.12 + top, 2.0 * (half + w), uv_tile_m=0.42)
        _add_box_yup(mb_kerb, 0.0, -0.12, s * (half + 0.5 * w), 2.0 * half, 0.12 + top, w, uv_tile_m=0.42)
        _add_box_yup(mb_iron, s * (half - 0.03), 0.0, 0.0, 0.06, 0.05, 2.0 * half, uv_tile_m=0.5)
        _add_box_yup(mb_iron, 0.0, 0.0, s * (half - 0.03), 2.0 * half - 0.12, 0.05, 0.06, uv_tile_m=0.5)
        _add_box_yup(mb_iron, 0.0, 0.004, s * 0.5 * (half + hole), 0.045, 0.047, half - hole, uv_tile_m=0.5)
    _add_box_yup(mb_iron, 0.0, -0.05, 0.0, 2.0 * half, 0.056, 2.0 * half, uv_tile_m=0.5)  # dark bed under the slots
    for x in np.arange(-half + 0.095, half - 0.06, 0.066):
        z0 = math.sqrt(max(hole * hole - x * x, 0.0))
        for s in (-1.0, 1.0):
            _add_box_yup(mb_iron, float(x), 0.006, s * 0.5 * (half - 0.06 + z0), 0.036, 0.040, half - 0.06 - z0, uv_tile_m=0.5)
    _add_lathe(mb_iron, (0.0, 0.0, 0.0), [(hole + 0.035, 0.006), (hole + 0.035, 0.050), (hole, 0.050), (hole, 0.006)], sides=20)


def _build_manhole(mb_iron: MeshBuilder, r: float = 0.36) -> None:
    """Cast cover in its frame, 8 mm proud of the asphalt, with concentric ribs and radial cleats."""
    _add_lathe(mb_iron, (0.0, -0.04, 0.0), [(r + 0.055, 0.0), (r + 0.055, 0.047), (r + 0.012, 0.050), (r + 0.010, 0.038), (r, 0.038), (r, 0.047)] + [q for k in range(4) for q in ((r * (0.92 - 0.24 * k), 0.047), (r * (0.90 - 0.24 * k), 0.040), (r * (0.76 - 0.24 * k), 0.040), (r * (0.74 - 0.24 * k), 0.047))] + [(0.0, 0.047)], sides=28, uv_tile_m=0.5)


def _synthesize_urban_street_pbr(tile_packs: dict[str, dict[str, np.ndarray]], res: int = 2048) -> dict[str, np.ndarray]:
    """Composite crisp 1:1 m weathered asphalt roadway, double-yellow centerline, zebra crosswalk, concrete sidewalks & cobblestone courtyard."""
    def _tile(pack: dict[str, np.ndarray], rep: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        th, tw = pack["albedo_lin"].shape[:2]
        yy = (np.arange(res, dtype=np.float32) / res * rep * th).astype(np.int32) % th
        xx = (np.arange(res, dtype=np.float32) / res * rep * tw).astype(np.int32) % tw
        return (
            pack["albedo_lin"][np.ix_(yy, xx)].astype(np.float32),
            pack["normal_gl"][np.ix_(yy, xx)].astype(np.float32),
            pack["roughness"][np.ix_(yy, xx)].astype(np.float32),
            pack["ao"][np.ix_(yy, xx)].astype(np.float32),
        )

    a_asp, n_asp, r_asp, o_asp = _tile(tile_packs["ground"], 12.0)    # asphalt_weathered_2k
    a_con, n_con, r_con, o_con = _tile(tile_packs["riparian"], 14.0)  # concrete_broom_2k
    a_cob, n_cob, r_cob, o_cob = _tile(tile_packs["talus"], 16.0)     # cobblestone_pavers_2k

    u = np.linspace(-1.0, 1.0, res, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, res, dtype=np.float32)[:, None]
    au = np.abs(u)

    w_side = np.clip((au - 0.335) / 0.012, 0.0, 1.0)
    w_cour = np.clip((au - 0.560) / 0.012, 0.0, 1.0)
    alb = a_asp * (1.0 - w_side[..., None]) + a_con * w_side[..., None]
    nrm = n_asp * (1.0 - w_side[..., None]) + n_con * w_side[..., None]
    rgh = r_asp * (1.0 - w_side) + r_con * w_side
    ao  = o_asp * (1.0 - w_side) + o_con * w_side

    alb = alb * (1.0 - w_cour[..., None]) + a_cob * w_cour[..., None]
    nrm = nrm * (1.0 - w_cour[..., None]) + n_cob * w_cour[..., None]
    rgh = rgh * (1.0 - w_cour) + r_cob * w_cour
    ao  = ao  * (1.0 - w_cour) + o_cob * w_cour

    # Crisp double-yellow centerline + white edge stripes + thermoplastic zebra crosswalk bars on the asphalt!
    dbl_yellow = (((au > 0.006) & (au < 0.016)) & (np.abs(v) > 0.11)).astype(np.float32)
    edge_white = ((au > 0.305) & (au < 0.316) & (np.abs(v) > 0.11)).astype(np.float32)
    # 9 crisp zebra crosswalk bars spanning [-0.28..+0.28] across road at |v| < 0.085
    xwalk_u = np.abs(np.mod((u + 0.30) * 15.0, 1.0) - 0.5) < 0.24
    xwalk = (xwalk_u & (au < 0.285) & (np.abs(v) < 0.082)).astype(np.float32)
    # Concrete sidewalk expansion joints every 2.4 m (u in 0.34..0.56)
    joint_v = (np.abs(np.mod(v * 10.0, 1.0) - 0.5) < 0.016) & (au > 0.345) & (au < 0.555)
    # Weathered thermoplastic paint colors (realistic slight asphalt grit wear!)
    # Paint comes off where tyres scrub it, along cracks and in chips; the domain is 48 m wide
    xm, zm = np.broadcast_to(u * 24.0, (res, res)), np.broadcast_to(v * 24.0, (res, res))
    crack_f = np.abs(_value_noise(xm + 0.5 * _value_noise(xm, zm, 1.3, 811), zm, 2.6, 812))
    crack = np.exp(-((crack_f / 0.012) ** 2)) * _smoothstep(-0.05, 0.35, _value_noise(xm, zm, 7.0, 813)) * (1.0 - w_side)
    craze = np.exp(-((_value_noise(xm, zm, 0.34, 814) / 0.045) ** 2))
    scrub = np.exp(-(((au - 0.105) / 0.034) ** 2)) + np.exp(-(((au - 0.215) / 0.034) ** 2))
    chips = _smoothstep(0.10, 0.55, 0.62 * _value_noise(xm, zm, 0.55, 815) + 0.45 * _value_noise(xm, zm, 0.17, 816) + 0.34 * scrub - 0.10)
    wear = np.clip(0.76 + 0.24 * o_asp, 0.55, 1.0) * (1.0 - 0.80 * chips) * (1.0 - 0.45 * craze) * (1.0 - 0.9 * crack)
    c_yel = np.array([0.74, 0.44, 0.035], np.float32)
    c_wht = np.array([0.76, 0.75, 0.72], np.float32)
    alb = alb * (1.0 - (dbl_yellow * wear * 0.90)[..., None]) + c_yel * (dbl_yellow * wear * 0.90)[..., None]
    w_paint = np.maximum(edge_white, xwalk) * wear * 0.88
    alb = alb * (1.0 - w_paint[..., None]) + c_wht * w_paint[..., None]
    rgh = rgh + (0.46 - rgh) * np.clip(np.maximum(dbl_yellow, np.maximum(edge_white, xwalk)) * wear * 1.2, 0.0, 1.0)
    # Rubber laid down before the crossing, open cracks, and two trench cuts resurfaced with fresher, darker asphalt
    skid = scrub * (1.0 - w_side) * np.exp(-(((np.abs(v) - 0.13) / 0.075) ** 2)) * (0.55 + 0.45 * _value_noise(xm, zm * 0.12, 0.35, 817))
    patch = np.zeros((res, res), np.float32)
    for px0, px1, pz0, pz1 in ((-6.3, -4.7, 6.2, 11.6), (1.4, 5.9, -14.9, -13.3)):
        patch = np.maximum(patch, ((xm > px0) & (xm < px1) & (zm > pz0) & (zm < pz1)).astype(np.float32))
    stain = _smoothstep(0.05, 0.75, _value_noise(xm, zm, 3.6, 818) + 0.5 * _value_noise(xm, zm, 0.9, 819))
    alb = alb * (1.0 - np.clip(0.55 * crack + 0.42 * np.clip(skid, 0.0, 1.0) + 0.34 * patch, 0.0, 0.8))[..., None] * (1.0 - 0.17 * stain)[..., None]
    # Hot-poured crack sealer: glossy black bands ~9 cm wide that wander along the cracks they close
    tar = np.zeros((res, res), np.float32)
    px_m = 48.0 / res
    for wl, sd, gate in ((8.5, 831, -0.10), (5.2, 833, 0.12)):
        f_t = _value_noise(xm + 0.35 * _value_noise(xm, zm, 1.1, sd + 40), zm + 0.35 * _value_noise(xm, zm, 0.9, sd + 41), wl, sd)
        gz_t, gx_t = np.gradient(f_t, px_m)
        d_t = np.abs(f_t) / np.maximum(np.hypot(gx_t, gz_t), 0.02)
        on_t = _smoothstep(gate, gate + 0.06, _value_noise(xm, zm, 9.0, sd + 1))
        tar = np.maximum(tar, (1.0 - _smoothstep(0.035, 0.035 + max(0.02, px_m), d_t)) * on_t)
    tar = tar * (1.0 - w_side)
    alb = alb * (1.0 - 0.90 * tar[..., None]) + 0.90 * tar[..., None] * np.array([0.020, 0.020, 0.022], np.float32)
    rgh = rgh + (0.30 - rgh) * 0.9 * tar
    # Chewing gum and drip spots on the pavements
    gum = _smoothstep(0.62, 0.70, _value_noise(xm, zm, 0.30, 820)) * w_side
    alb = alb * (1.0 - 0.30 * gum[..., None])
    # Light grime stain, realistic tire-track lane oil/polish & gutter wear along the roadway
    curb_sh = np.exp(-((au - 0.340) / 0.008) ** 2) * 0.35 + joint_v.astype(np.float32) * 0.38
    # Dual wheel-track wear & center-lane oil drip strip on both traffic lanes (|u| ~ 0.16)
    tire_track = (
        np.exp(-((au - 0.105) / 0.028) ** 2) + np.exp(-((au - 0.215) / 0.028) ** 2)
    ) * (1.0 - w_side) * (0.65 + 0.35 * np.sin(v * 7.5 + 0.4))
    oil_strip = np.exp(-((au - 0.160) / 0.024) ** 2) * (1.0 - w_side) * np.clip(0.45 + 0.55 * np.cos(v * 11.3 - 0.9), 0.0, 1.0)
    alb = alb * (1.0 - (curb_sh * 0.42 + oil_strip * 0.16)[..., None])
    rgh = np.clip(rgh - tire_track * 0.12 - oil_strip * 0.08, 0.10, 0.96)
    ao = np.clip(ao * (1.0 - curb_sh * 0.65), 0.15, 1.0)
    # Clamp horizontal normal slope & re-normalize so normal_gl[..., 2] >= 0.44 everywhere
    nv = nrm * 2.0 - 1.0
    nxy = np.hypot(nv[..., 0], nv[..., 1])
    sc = np.minimum(1.0, 2.0 / np.maximum(nxy, 2.0))
    nx_f = nv[..., 0] * sc
    ny_f = nv[..., 1] * sc
    nz_f = np.maximum(nv[..., 2], 0.45)
    nlen = np.sqrt(nx_f * nx_f + ny_f * ny_f + nz_f * nz_f)
    nrm_out = np.clip(0.5 + 0.5 * np.dstack([nx_f / nlen, ny_f / nlen, nz_f / nlen]), 0.0, 1.0)
    return {"albedo_lin": np.clip(alb, 0.015, 0.86), "normal_gl": nrm_out.astype(np.float32), "roughness": np.clip(rgh, 0.08, 0.96), "ao": ao}


def _synthesize_aperiodic_ground_pbr(
    mat_cache: Path,
    stem: str,
    biome_name: str,
    res: int = 1024,
    *,
    tint_rgb: tuple[float, float, float] | None = None,
    matte_rough_floor: float | None = None,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Prepare a crisp 1:1 ground PBR pack (zero ghost-blending; engine MacroWeathering breaks macro repeat)."""
    del biome_name

    def _load(suffix: str) -> np.ndarray:
        im = Image.open(mat_cache / f"{stem}_{suffix}.png").convert("RGB")
        if im.size != (res, res):
            filt = Image.Resampling.BILINEAR if suffix == "mr" else Image.Resampling.LANCZOS
            im = im.resize((res, res), filt)
        return np.asarray(im, dtype=np.float32) / 255.0

    alb_s = _load("albedo")
    alb = np.where(alb_s <= 0.04045, alb_s / 12.92, np.power(np.maximum((alb_s + 0.055) / 1.055, 1e-6), 2.4)).astype(np.float32)
    nrm = _load("normal") * 2.0 - 1.0
    mr = _load("mr")

    if tint_rgb is not None:
        alb = alb * np.asarray(tint_rgb, dtype=np.float32).reshape(1, 1, 3)
    alb = np.clip(alb, 0.018, 0.88)
    if matte_rough_floor is not None:
        rf = float(matte_rough_floor)
        mr[..., 1] = np.clip(rf + (0.96 - rf) * np.clip((mr[..., 1] - 0.35) / 0.61, 0.0, 1.0), rf, 0.96)

    nxy = np.hypot(nrm[..., 0], nrm[..., 1])
    sc = np.minimum(1.0, 2.0 / np.maximum(nxy, 2.0))
    nx_f, ny_f = nrm[..., 0] * sc, nrm[..., 1] * sc
    nz_f = np.maximum(nrm[..., 2], 0.45)
    nlen = np.sqrt(nx_f * nx_f + ny_f * ny_f + nz_f * nz_f)
    nrm_u8 = (np.clip(0.5 + 0.5 * np.dstack([nx_f / nlen, ny_f / nlen, nz_f / nlen]), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    mr_u8 = (np.clip(mr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return (
        Image.fromarray(lin_to_srgb_u8(alb), mode="RGB"),
        Image.fromarray(nrm_u8, mode="RGB"),
        Image.fromarray(mr_u8, mode="RGB"),
    )


def _sample_mask_to_grid(mask: np.ndarray | None, ny: int, nx: int) -> np.ndarray:
    if mask is None:
        return np.zeros((ny, nx), dtype=np.float32)
    arr = np.asarray(mask, dtype=np.float32)
    if arr.shape == (ny, nx):
        return arr
    return upsample_corner_aligned(arr, ny, nx)


def _cut_triangles_at_level(
    tri: np.ndarray, vals: np.ndarray, attrs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut a mesh along the zero contour of the vertex field `vals`; returns `(tri, attrs, inside, parent)`.

    Every triangle the contour crosses becomes three, with the new vertices on its edges and shared between neighbours.
    All `attrs` columns are interpolated linearly, so the surface itself is unchanged, winding is kept and there are no
    T-junctions. Cut points stay 5 % of an edge away from its ends, which rules out degenerate slivers.
    """
    s_in = vals > 0.0
    n_in = s_in[tri].sum(axis=1)
    crossed = (n_in == 1) | (n_in == 2)
    whole = np.nonzero(~crossed)[0]
    par = np.nonzero(crossed)[0]
    if len(par) == 0:
        return tri, attrs, n_in == 3, whole
    t = tri[par].astype(np.int64)
    lone_in = n_in[par] == 1  # exactly one corner lies on the other side of the contour: rotate it to the front
    k = np.argmax(s_in[t] == lone_in[:, None], axis=1)
    rows = np.arange(len(t))
    lone, a, b = t[rows, k], t[rows, (k + 1) % 3], t[rows, (k + 2) % 3]
    edges = np.sort(np.concatenate([np.stack([lone, a], 1), np.stack([lone, b], 1)]), axis=1)
    uniq, inv = np.unique(edges, axis=0, return_inverse=True)
    inv = inv.reshape(-1) + len(attrs)
    v0, v1 = vals[uniq[:, 0]].astype(np.float64), vals[uniq[:, 1]].astype(np.float64)
    w = np.clip(v0 / (v0 - v1), 0.05, 0.95)[:, None]
    new = (attrs[uniq[:, 0]] * (1.0 - w) + attrs[uniq[:, 1]] * w).astype(attrs.dtype)
    p, q = inv[: len(t)], inv[len(t) :]
    out = np.concatenate([tri[whole], np.stack([lone, p, q], 1), np.stack([p, a, b], 1), np.stack([p, b, q], 1)])
    inside = np.concatenate([n_in[whole] == 3, lone_in, ~lone_in, ~lone_in])
    return out.astype(tri.dtype), np.concatenate([attrs, new]), inside, np.concatenate([whole, par, par, par])


def _split_marked(A: np.ndarray, T: np.ndarray, marked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the `marked` triangles into four and their neighbours into two to four, so that no T-junction remains (red-green).

    New vertices are the midpoints of the split edges, shared by both sides, with all columns of `A` averaged.
    """
    e = np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1), axis=2)
    uniq, inv = np.unique(e.reshape(-1, 2), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    cut = np.zeros(len(uniq), bool)
    cut[inv[marked]] = True
    vid = np.full(len(uniq), -1, np.int64)
    vid[cut] = len(A) + np.arange(int(cut.sum()))
    A = np.concatenate([A, 0.5 * (A[uniq[cut, 0]] + A[uniq[cut, 1]])])
    m, n = vid[inv], cut[inv].sum(axis=1)
    out = [T[n == 0]]
    t, k = T[n == 3], m[n == 3]
    out += [np.stack(q, 1) for q in ((t[:, 0], k[:, 0], k[:, 2]), (k[:, 0], t[:, 1], k[:, 1]), (k[:, 2], k[:, 1], t[:, 2]), (k[:, 0], k[:, 1], k[:, 2]))]
    for count in (1, 2):
        # Rotate the lone cut (or lone whole) edge to the front: edge 0 runs from corner 0 to corner 1
        q = n == count
        t, k = T[q].astype(np.int64), m[q]
        r = np.argmax((k >= 0) == (count == 1), axis=1)
        rows = np.arange(len(t))
        a, b, c = (t[rows, (r + i) % 3] for i in range(3))
        k0, k1, k2 = (k[rows, (r + i) % 3] for i in range(3))
        out += [np.stack(q, 1) for q in (((a, k0, c), (k0, b, c)) if count == 1 else ((k2, k1, c), (a, b, k1), (a, k1, k2)))]
    return A, np.concatenate(out)


def _refine_cliff(
    P: np.ndarray, tri: np.ndarray, tone: np.ndarray, interior: np.ndarray, detail_m: float, rock: tuple[float, float, float], seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halve the edges of the steepest rock faces and break the rock at 0.3-1 m; returns `(P, tri, tone)`.

    At most a third of the triangles and `_CLIFF_REFINED` are split, steep ones first and those near the middle before those at the edge.

    `rock` is `(joint spacing, strike, bed thickness)`. Offsets follow the face normal and stay within `detail_m`. Vertices that
    other layers share (`interior` false) do not move, and neither do the midpoints between two of them, so the seam stays closed.
    """
    joint, strike, bed = rock
    used, inv = np.unique(tri, return_inverse=True)
    A = np.column_stack([P[used], tone[used], interior[used]]).astype(np.float64)
    T = inv.reshape(-1, 3)
    a, b, c = (A[T[:, k], :3] for k in range(3))
    fn = np.cross(b - a, c - a)
    ctr = (a + b + c) / 3.0
    r = np.maximum(np.abs(ctr[:, 0]), np.abs(ctr[:, 2]))
    score = -np.abs(fn[:, 1]) / np.maximum(np.linalg.norm(fn, axis=1), 1e-12) - 0.35 * (r / r.max()) ** 2
    marked = np.zeros(len(T), bool)
    marked[np.argsort(score)[len(T) - min(_CLIFF_REFINED, len(T) // 3) :]] = True
    A, T = _split_marked(A, T, marked)
    idx = T.reshape(-1)
    Q = A[:, :3].astype(np.float32)
    N = compute_smooth_normals(Q, idx).astype(np.float64)
    across, up = (Q[:, 0] - Q[:, 2]).astype(np.float64), Q[:, 1].astype(np.float64)
    # Joints are planes in space: on a steep face they are read along the face and up it, not in plan
    d = 0.62 * _joint_facets(across + 0.4 * up, up * 1.2 + 0.3 * across, 0.42 * joint, strike, seed + 41)
    d = d + 0.38 * _joint_facets(Q[:, 0] + 0.5 * up, Q[:, 2] - 0.4 * up, 0.24 * joint, strike + 55.0, seed + 42)
    if bed > 0.0:
        t = (up + 0.05 * _value_noise(Q[:, 0], Q[:, 2], 2.6, seed + 43)) / (0.27 * bed)
        part = np.exp(-(((t - np.floor(t) - 0.5) / 0.16) ** 2))  # partings between thin beds are worn back
        d = 0.65 * d - 0.75 * part * (0.6 + 0.4 * np.sin(3.1 * np.floor(t)))
    d = np.clip(d, -1.0, 1.0) * np.clip(A[:, 6], 0.0, 1.0)
    crack = np.clip(1.0 + 0.30 * d, 0.55, 1.2)[:, None]
    return (Q + (detail_m * d)[:, None] * N).astype(np.float32), T, (A[:, 3:6] * crack).astype(np.float32)


def _build_terrain_multilayer_1to1(
    H_m: np.ndarray,
    extent_m: float,
    *,
    water_mask: np.ndarray,
    riparian_mask: np.ndarray,
    snow_mask: np.ndarray | None,
    wildfire_scar: np.ndarray | None,
    tree_xz_dbh: list[tuple[float, float, float]],
    biome_name: str,
    wet_meniscus: np.ndarray | None = None,
    upsample: int = 2,
    strata_period_m: float = 3.2,
    ground_tile_m: float = 3.6,
    rip_tile_m: float = 3.0,
    bed_tile_m: float = 2.6,
    snow_tile_m: float = 4.0,
    cliff_tile_m: float = 9.5,
    emit_rip: bool = True,
    emit_bed: bool = True,
    allow_cliffs: bool = True,
    cliff_detail_m: float = 0.0,
    spare_xzr: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Build compact indexed world-space-tiled opaque terrain shells with physical micro-relief & zero Z-fighting."""
    ny0, nx0 = H_m.shape
    nx, ny = (nx0 * upsample, ny0 * upsample) if upsample > 1 else (nx0, ny0)
    H_hi = upsample_corner_aligned(H_m, ny, nx, cubic=True)
    wm_hi = np.clip(_sample_mask_to_grid(water_mask, ny, nx), 0.0, 1.0)
    rp_hi = np.clip(_sample_mask_to_grid(riparian_mask, ny, nx), 0.0, 1.0)
    sn_hi = np.clip(_sample_mask_to_grid(snow_mask, ny, nx), 0.0, 1.0) if snow_mask is not None else None
    wf_hi = np.clip(_sample_mask_to_grid(wildfire_scar, ny, nx), 0.0, 1.0) if wildfire_scar is not None else None
    wet_hi = np.clip(_sample_mask_to_grid(wet_meniscus, ny, nx), 0.0, 1.0) if wet_meniscus is not None else np.zeros((ny, nx), dtype=np.float32)

    half = 0.5 * extent_m
    xs = np.linspace(-half, half, nx, dtype=np.float32)
    zs = np.linspace(-half, half, ny, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)

    # Physical micro-relief hummocks (+-3.5 cm) + subtle root-collar mounds around living trees (faded on water/cliffs)
    gy0, gx0 = np.gradient(H_hi, extent_m / max(nx - 1, 1), extent_m / max(ny - 1, 1))
    sl0 = np.degrees(np.arctan(np.hypot(gx0, gy0)))
    H_smooth = H_hi
    dry_flat = np.clip(1.0 - wm_hi * 1.4, 0.0, 1.0) * _smoothstep(35.0, 18.0, sl0)
    h_mic = (
        0.52 * np.sin(X * 0.85 + 0.4) * np.cos(Z * 0.78 - 0.6)
        + 0.30 * np.sin(X * 1.95 - Z * 1.62 + 1.1)
        + 0.18 * np.cos(X * 3.70 + Z * 3.25 - 0.3)
    ).astype(np.float32)
    crag_m, crag_u = _crag_relief(H_hi, X, Z, sl0, wm_hi, biome_name, np.asarray([t[:2] for t in tree_xz_dbh], np.float64).reshape(-1, 2), spare_xzr)
    H_hi = H_hi + 0.036 * h_mic * dry_flat + crag_m
    sn_field = None if sn_hi is None else _snow_contour_field(sn_hi, H_smooth, crag_u, X, Z, _stable_seed(biome_name))
    if tree_xz_dbh:
        dx_g = extent_m / float(max(nx - 1, 1))
        for tx, tz, dbh in tree_xz_dbh:
            mr = max(0.85, min(2.4, dbh * 3.2))
            mh = min(0.14, 0.05 + dbh * 0.09)
            ix0 = max(0, int(math.floor((tx - mr * 2.1 + half) / dx_g)))
            ix1 = min(nx - 1, int(math.ceil((tx + mr * 2.1 + half) / dx_g)))
            iy0 = max(0, int(math.floor((tz - mr * 2.1 + half) / dx_g)))
            iy1 = min(ny - 1, int(math.ceil((tz + mr * 2.1 + half) / dx_g)))
            if ix1 < ix0 or iy1 < iy0:
                continue
            rx = X[iy0 : iy1 + 1, ix0 : ix1 + 1] - tx
            rz = Z[iy0 : iy1 + 1, ix0 : ix1 + 1] - tz
            r2 = rx * rx + rz * rz
            H_hi[iy0 : iy1 + 1, ix0 : ix1 + 1] += mh * np.exp(-r2 / (mr * mr)) * dry_flat[iy0 : iy1 + 1, ix0 : ix1 + 1]

    P_full = np.stack([X, H_hi, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    jj, ii = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    a = jj * nx + ii; b = a + 1; c = (jj + 1) * nx + ii; d = c + 1
    I_full = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    N_full = compute_smooth_normals(P_full, I_full)
    sl_deg = np.degrees(np.arccos(np.clip(N_full[:, 1], 0.0, 1.0)))
    tri = I_full.reshape(-1, 3)

    # Layer boundaries follow the contours of the simulated fields; each vertex row is cut and interpolated as a whole
    levels: list[tuple[str, np.ndarray]] = []
    if allow_cliffs:
        # Bedrock follows the landform; lower cliff cut on Navajo canyon slopes prevents stretched planar sand UVs
        rock_thr = 25.0 if biome_name == "red_rock_desert" else 32.0
        rock_level = 0.6 * sl0.reshape(-1) + 0.4 * sl_deg - rock_thr if crag_m.any() else sl_deg - rock_thr
        if biome_name == "savanna_steppe":
            # A tor is bare rock to its summit: soil does not stay on its flat tops
            span = float(np.ptp(H_smooth))
            tor = (H_smooth.reshape(-1) - float(H_smooth.min())) / max(span, 1e-3) - 0.40
            rock_level = np.maximum(rock_level, 60.0 * (tor + 0.05 * crag_u.reshape(-1)))
        levels.append(("cliff", rock_level))
    if sn_field is not None:
        levels.append(("snow", sn_field.reshape(-1)))
    if emit_bed and bool((wm_hi > 0.02).any()):
        levels.append(("bed", wm_hi.reshape(-1) - 0.36))
    if emit_rip:
        if biome_name == "coastal_bluff":
            h_n = (H_hi - float(H_hi.min())) / max(float(H_hi.max() - H_hi.min()), 1e-4)
            w_rip = _smoothstep(0.32, 0.12, h_n).reshape(-1) * (1.0 - _smoothstep(30.0, 36.0, sl_deg))
        else:
            w_rip = rp_hi.reshape(-1) * (1.0 - 0.65 * wm_hi.reshape(-1)) * (1.0 - _smoothstep(26.0, 34.0, sl_deg))
        levels.append(("riparian", w_rip - 0.38))
    wf_v = wf_hi.reshape(-1) if wf_hi is not None else np.zeros(len(P_full), dtype=np.float32)
    sn_v = sn_field.reshape(-1) if sn_field is not None else np.zeros(len(P_full), dtype=np.float32)
    wet_v = wet_hi.reshape(-1)
    n_fix = 14
    V = np.column_stack([P_full, N_full, sl_deg, wm_hi.reshape(-1), rp_hi.reshape(-1), h_mic.reshape(-1), wf_v, sn_v, wet_v, crag_u.reshape(-1)] + [f for _, f in levels]).astype(np.float64)
    inside: dict[str, np.ndarray] = {}
    for li, (layer, _) in enumerate(levels):
        tri, V, ins, parent = _cut_triangles_at_level(tri, V[:, n_fix + li], V)
        inside = {key: m[parent] for key, m in inside.items()} | {layer: ins}
    P_full = V[:, 0:3].astype(np.float32)
    N_full = V[:, 3:6] / np.maximum(np.linalg.norm(V[:, 3:6], axis=1, keepdims=True), 1e-9)
    N_full = N_full.astype(np.float32)
    sl_deg, wm_flat, rp_flat, hm_flat, wf_flat, sn_flat, wet_flat, cr_flat = V[:, 6:n_fix].astype(np.float32).T
    Xv, Zv = P_full[:, 0], P_full[:, 2]

    def _tiled_uv(tile_m: float) -> np.ndarray:
        return (P_full[:, [0, 2]] / max(tile_m, 0.25)).astype(np.float32)

    # Smooth macro vertex modulation + volcanic/PNW mineral chroma breakup + wet-meniscus shoreline darkening!
    mac_wave = (
        0.52 * np.sin(Xv * 0.14 + 0.3) * np.cos(Zv * 0.13 - 0.5)
        + 0.30 * np.sin(Xv * 0.31 - Zv * 0.27 + 0.9)
        + 0.18 * np.cos(Xv * 0.065 + Zv * 0.075 - 1.4)
    )
    mac_amp = 0.22 if biome_name in ("volcanic_basalt_field", "pnw_temperate_rainforest") else 0.12
    mac_tone = 0.94 + mac_amp * mac_wave
    # Wet meniscus from Saint-Venant / coastal swash darkens wet banks, rocks & wet foreshore sand physically!
    wet_tint = 1.0 - 0.22 * np.clip(wm_flat * 1.1 + rp_flat * 0.35 + wet_flat * 0.85, 0.0, 1.0)
    sh_gnd = np.clip(mac_tone * wet_tint, 0.56, 1.14)
    chroma_w = 0.055 * np.sin(Xv * 0.11 - Zv * 0.09 + 0.7) if biome_name in ("volcanic_basalt_field", "pnw_temperate_rainforest") else 0.0
    C_gnd = np.stack([
        np.clip(sh_gnd * (1.0 + chroma_w), 0.45, 1.18),
        np.clip(sh_gnd * (0.99 - 0.4 * chroma_w), 0.45, 1.16),
        np.clip(sh_gnd * (0.97 - chroma_w), 0.45, 1.14),
        np.ones_like(sh_gnd),
    ], axis=-1).astype(np.float32)
    # Outside the snow contour: a dusting that thins over ~0.4 units, then meltwater-darkened scree, then dry rock.
    # COLOR_0 multiplies the texture, so dusted stone needs factors above 1 (granite ~0.3 -> ~0.6 linear).
    snow_edge = np.ones((len(P_full), 3), np.float32)
    if sn_field is not None:
        speck = 0.5 + 0.5 * _value_noise(Xv, Zv, 0.8, 71)
        dust = np.clip(1.0 + sn_flat / 0.40, 0.0, 1.0) ** 1.6 * (0.45 + 0.75 * speck)
        melt = np.exp(-(((sn_flat + 0.52) / 0.20) ** 2)) * (0.4 + 0.6 * speck)
        gain = 1.6 if "alpine" in biome_name or "yosemite" in biome_name else 3.4  # basalt is much darker than granite
        snow_edge = ((1.0 - 0.38 * melt)[:, None] * (1.0 + gain * np.clip(dust, 0.0, 1.0)[:, None] * np.array([0.60, 0.64, 0.70], np.float32))).astype(np.float32)
        C_gnd[:, :3] *= snow_edge
    # Exposed ribs weather pale, the hollows between them hold dust, lichen and damp
    crag_tone = 1.0 + 0.24 * cr_flat[:, None] * np.array([1.0, 0.98, 0.94], np.float32)
    C_gnd[:, :3] *= crag_tone
    if wf_hi is not None:
        ch_w = (wf_flat * (1.0 - wm_flat) * 0.72)[:, None]
        C_gnd[:, :3] = C_gnd[:, :3] * (1.0 - ch_w) + np.array([0.22, 0.20, 0.19], np.float32) * ch_w

    U_gnd = _tiled_uv(ground_tile_m)

    # Disjoint single-surface triangle partitioning on authoritative P_full (zero overlapping blister shells / z-fighting!)
    # Priority order: snow > cliff > bed > riparian > ground (the pack drapes over rock until the face is too steep)
    none = np.zeros(len(tri), dtype=bool)
    snow_tri_mask = inside.get("snow", none)
    cliff_mask = inside.get("cliff", none) & ~snow_tri_mask
    non_cliff = ~cliff_mask
    bed_tri_mask = non_cliff & ~snow_tri_mask & inside.get("bed", none)
    rip_tri_mask = non_cliff & ~snow_tri_mask & ~bed_tri_mask & inside.get("riparian", none)
    gnd_mask = non_cliff & (~snow_tri_mask) & (~bed_tri_mask) & (~rip_tri_mask)

    # 1. Base Ground Soil Partition (exact authoritative P_full!)
    gnd_chunk = _compact_indexed_mesh(P_full, N_full, U_gnd, C_gnd, tri[gnd_mask]) if bool(gnd_mask.any()) else _compact_indexed_mesh(P_full, N_full, U_gnd, C_gnd, tri[:1])

    # 2. Disjoint Riparian / Beach Sand Partition (exact authoritative P_full!)
    rip_chunk = None
    if bool(rip_tri_mask.any()):
        U_rip = _tiled_uv(rip_tile_m)
        C_rip = np.stack([sh_gnd * 1.02, sh_gnd * 1.03, sh_gnd * 0.98, np.ones_like(sh_gnd)], axis=-1).astype(np.float32)
        rip_chunk = _compact_indexed_mesh(P_full, N_full, U_rip, C_rip, tri[rip_tri_mask])

    # 3. Disjoint Riverbed Cobble / Wet Channel Partition (dark glistening wet cobbles in PNW/Yosemite creeks!)
    bed_chunk = None
    if bool(bed_tri_mask.any()):
        U_bed = _tiled_uv(bed_tile_m)
        wet_dark_c = 0.68 if biome_name in ("pnw_temperate_rainforest", "yosemite_valley", "tropical_rainforest") else 0.84
        bt = np.clip(wet_dark_c - 0.16 * np.maximum(wm_flat, wet_flat) + 0.08 * hm_flat, 0.48, 0.94)
        C_bed = np.stack([bt, bt * 0.98, bt * 0.95, np.ones_like(bt)], axis=-1).astype(np.float32)
        bed_chunk = _compact_indexed_mesh(P_full, N_full, U_bed, C_bed, tri[bed_tri_mask])

    # 4. Disjoint Snowpack Partition (feathered drift borders along the perturbed snow contour)
    snow_chunk = None
    if bool(snow_tri_mask.any()):
        U_sn = _tiled_uv(snow_tile_m)
        # Thin edges show the grit under them; wind-packed drift interiors are clean
        sn_edge = np.clip(sn_flat / 0.30, 0.0, 1.0) ** 0.7
        grit = 0.5 + 0.5 * _value_noise(Xv, Zv, 1.3, 72)
        st = np.clip(0.60 + 0.38 * sn_edge - 0.10 * (1.0 - sn_edge) * grit + 0.04 * hm_flat + 0.05 * _value_noise(Xv, Zv, 6.5, 73), 0.46, 1.02)
        C_sn = np.stack([st, st, np.minimum(1.04, st * 1.015), np.ones_like(st)], axis=-1).astype(np.float32)
        snow_chunk = _compact_indexed_mesh(P_full, N_full, U_sn, C_sn, tri[snow_tri_mask])

    # 5. Watertight Triplanar Macro-Cliff Partition (zero offset on vertices shared with non-cliff triangles!)
    cliff_chunk = None
    if bool(cliff_mask.any()):
        tri_cl = tri[cliff_mask]
        is_interior = np.ones(len(P_full), dtype=bool)
        if bool(non_cliff.any()):
            is_interior[tri[non_cliff].reshape(-1)] = False
        is_interior[np.maximum(np.abs(Xv), np.abs(Zv)) > half - 1e-3] = False  # the horizon skirt is welded to these vertices
        t_cl = _smoothstep(32.0, 38.0, sl_deg) * is_interior.astype(np.float32)
        bed_h = 0.5 + 0.5 * np.sin(
            P_full[:, 1] * (2.0 * math.pi / max(strata_period_m, 0.5))
            + 0.40 * np.sin(P_full[:, 0] * 0.23)
            + 0.30 * np.cos(P_full[:, 2] * 0.21)
        )
        buttress_v = 0.5 + 0.5 * np.sin(
            P_full[:, 0] * 0.42 + P_full[:, 2] * 0.37 + 0.65 * np.sin(P_full[:, 1] * 0.28)
        ) * np.cos(P_full[:, 0] * 0.19 - P_full[:, 2] * 0.26)
        disp_cl = t_cl * (0.04 + 0.07 * bed_h + 0.08 * buttress_v)
        P_cl_grid = (P_full + N_full * disp_cl[:, None]).astype(np.float32)
        tone_cl = (crag_tone * snow_edge).astype(np.float32)
        if cliff_detail_m > 0.0:
            P_cl_grid, tri_cl, tone_cl = _refine_cliff(P_cl_grid, tri_cl, tone_cl, is_interior, cliff_detail_m, _CRAG_RELIEF.get(biome_name, (0.0, 2.4, 0.0, 0.0))[1:], _stable_seed(biome_name))
        N_cl_grid = compute_smooth_normals(P_cl_grid, tri_cl.reshape(-1))
        seep_v = 0.88 + 0.12 * np.sin(P_cl_grid[:, 0] * 0.52 + P_cl_grid[:, 2] * 0.48 + 0.35 * np.sin(P_cl_grid[:, 1] * 0.16))
        strata_t = 0.90 + 0.10 * np.sin(P_cl_grid[:, 1] * 0.72 + 0.4 * np.cos(P_cl_grid[:, 0] * 0.14))
        shade_cl = np.clip(seep_v * strata_t, 0.76, 1.04).astype(np.float32)
        C_cl_grid = np.stack([shade_cl, shade_cl * 0.99, shade_cl * 0.97, np.ones_like(shade_cl)], axis=-1).astype(np.float32)
        C_cl_grid[:, :3] *= tone_cl
        # Each face takes the projection it meets most squarely; the treads of ledges are seen from above
        fn_cl = N_cl_grid[tri_cl].mean(axis=1)
        major = np.argmax(np.abs(fn_cl) * np.array([1.0, 0.72, 1.0]), axis=1)
        inv_tile = 1.0 / max(cliff_tile_m, 0.25)
        sub_P, sub_N, sub_U, sub_C, sub_I = [], [], [], [], []
        v_off = 0
        for axis_p, (a_u, a_v) in enumerate(((2, 1), (0, 2), (0, 1))):
            mask_p = major == axis_p
            if not bool(mask_p.any()):
                continue
            t_sub = tri_cl[mask_p]
            U_grid = (P_cl_grid[:, [a_u, a_v]] * inv_tile).astype(np.float32)
            p_s, n_s, u_s, i_s, c_s = _compact_indexed_mesh(P_cl_grid, N_cl_grid, U_grid, C_cl_grid, t_sub)
            sub_P.append(p_s); sub_N.append(n_s); sub_U.append(u_s); sub_C.append(c_s); sub_I.append(i_s + np.uint32(v_off))
            v_off += len(p_s)
        cliff_chunk = (np.concatenate(sub_P), np.concatenate(sub_N), np.concatenate(sub_U), np.concatenate(sub_I), np.concatenate(sub_C))

    return {"ground": gnd_chunk, "riparian": rip_chunk, "bed": bed_chunk, "snow": snow_chunk, "cliff": cliff_chunk, "height_hi": H_hi, "snow_field": sn_field}


def _blend_layer_seams(
    chunks: dict[str, tuple[np.ndarray, ...]], tex_means: dict[str, np.ndarray], band_m: float = 1.5,
) -> tuple[dict[str, tuple[np.ndarray, ...]], np.ndarray]:
    """Let terrain layers `(P, N, U, I, C)` fade into each other's tone across a band around their common edges.

    Layers meet on shared positions but carry different textures and vertex tones. At such a vertex every layer takes the
    geometric mean of `texture mean * vertex colour` over the layers that meet there (at most a factor e away from its own),
    and that correction fades out over half the band on either side. Also returns the foot of the cliffs `(x, z)`: the seam
    vertices from which the rock rises.
    """
    keys = list(chunks)
    pos = np.concatenate([chunks[k][0] for k in keys])
    lay = np.concatenate([np.full(len(chunks[k][0]), i) for i, k in enumerate(keys)])
    tone = np.concatenate([np.log(np.maximum(np.asarray(tex_means[k], np.float64) * chunks[k][4][:, :3], 1e-4)) for k in keys])
    _, node = np.unique(np.rint(pos * 1e4).astype(np.int64), axis=0, return_inverse=True)
    node = node.ravel()
    n_node = int(node.max()) + 1
    met = np.zeros((n_node, len(keys)), bool)
    met[node, lay] = True
    on_seam = met.sum(axis=1)[node] > 1
    count = np.bincount(node, minlength=n_node)
    mean = np.column_stack([np.bincount(node, tone[:, c], n_node) / count for c in range(3)])
    shift = np.clip(mean[node] - tone, -1.0, 1.0)
    out, toe = {}, np.zeros((0, 2))
    for i, k in enumerate(keys):
        P, N, U, I, C = chunks[k]
        mine = lay == i
        seam = on_seam[mine]
        out[k] = chunks[k]
        if not seam.any():
            continue
        near = min(4, int(seam.sum()))
        d, j = cKDTree(P[seam]).query(P, k=near, distance_upper_bound=0.5 * band_m)
        d, j = d.reshape(len(P), near), j.reshape(len(P), near)
        w = np.where(np.isfinite(d), 1.0 / np.maximum(d, 1e-6) ** 2, 0.0)
        s_seam = np.concatenate([shift[mine][seam], np.zeros((1, 3))])  # a missing neighbour has the index one past the end
        corr = (w[..., None] * s_seam[j]).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)[:, None]
        corr *= (1.0 - _smoothstep(0.0, 0.5 * band_m, np.where(np.isfinite(d[:, 0]), d[:, 0], band_m)))[:, None]
        C = np.array(C, np.float32)
        C[:, :3] *= np.exp(corr).astype(np.float32)
        out[k] = (P, N, U, I, C)
        if k == "cliff":
            T = np.asarray(I, np.int64).reshape(-1, 3)
            above = np.bincount(T.ravel(), (P[T, 1].mean(axis=1)[:, None] - P[T, 1]).ravel(), len(P))
            toe = P[seam & (above > 0.0)][:, [0, 2]].astype(np.float64)
    return out, toe


def _synthesize_aperiodic_cliff_pbr(
    mat_cache: Path, rock_stem: str, biome_name: str, res: int = 1024,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Prepare a crisp 1:1 cliff PBR pack (zero 4x/6x ghost-blending; engine MacroWeathering breaks macro repeat)."""
    def _load(suffix: str) -> np.ndarray:
        im = Image.open(mat_cache / f"{rock_stem}_{suffix}.png").convert("RGB")
        if im.size != (res, res):
            im = im.resize((res, res), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

    alb_s = _load("albedo")
    alb = np.where(alb_s <= 0.04045, alb_s / 12.92, np.power(np.maximum((alb_s + 0.055) / 1.055, 1e-6), 2.4)).astype(np.float32)
    nrm = _load("normal") * 2.0 - 1.0
    mr = _load("mr")

    if biome_name == "red_rock_desert":
        alb = np.clip(alb * 0.78 + np.array([0.085, 0.038, 0.020], np.float32), 0.04, 0.88)
    else:
        alb = np.clip(alb, 0.02, 0.88)

    nxy = np.hypot(nrm[..., 0], nrm[..., 1])
    sc = np.minimum(1.0, 2.0 / np.maximum(nxy, 2.0))
    nx_f, ny_f = nrm[..., 0] * sc, nrm[..., 1] * sc
    nz_f = np.maximum(nrm[..., 2], 0.45)
    nlen = np.sqrt(nx_f * nx_f + ny_f * ny_f + nz_f * nz_f)
    nrm_u8 = (np.clip(0.5 + 0.5 * np.dstack([nx_f / nlen, ny_f / nlen, nz_f / nlen]), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    mr_u8 = (np.clip(mr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return (
        Image.fromarray(lin_to_srgb_u8(alb), mode="RGB"),
        Image.fromarray(nrm_u8, mode="RGB"),
        Image.fromarray(mr_u8, mode="RGB"),
    )


def _rig_sky(cache: Path, light) -> Path:
    """Environment map of a lighting rig, cached under its sun vector.

    The sun vector and colour are the rig's own; the cloud deck is the profile that suits the place. Rays below ~20 deg
    cross the cloud layer for tens of kilometres and the raymarch smears it into streaks there, while a real sky loses
    contrast to haze: the clouds fade towards a (nearly) cloudless rendering of the same sky.
    """
    from simulature.climate import sky_hdr

    profile = {"golden_afternoon": "autumn_gold", "clear_day": "desert_sun", "tropical_canopy": "desert_sun", "pnw_dappled": "autumn_gold"}.get(light.key, light.key)
    sun = tuple(float(c) for c in light.sun_dir.split(","))
    out = cache / f"sky_v4_{light.key}_{profile}_{''.join(f'{abs(round(100 * c)):02d}' for c in sun)}_haze2.hdr"
    if out.is_file():
        return out
    sky_hdr._SKY_PROFILES.setdefault("cloudless", {**sky_hdr._SKY_PROFILES[profile], "cumulus": 0.05, "cirrus": 0.0})
    layers = []
    for key in (profile, "cloudless"):
        tmp = sky_hdr.synthesize_sky_hdr(out.with_name(f"{out.stem}_{key}.tmp"), preset_key=key, sun_dir_xyz=sun, sun_color_rgb=tuple(float(c) for c in light.sun_color.split(",")))
        raw = tmp.read_bytes()
        tmp.unlink()
        head = raw.index(b"\n", raw.index(b"-Y")) + 1
        h, w = int(raw[raw.index(b"-Y") :].split()[1]), int(raw[raw.index(b"+X") :].split()[1])
        px = np.frombuffer(raw, np.uint8, offset=head).reshape(h, w, 4).astype(np.float32)
        layers.append(px[..., :3] * np.exp2(px[..., 3:] - 136.0))
    elev = 90.0 - (np.arange(h) + 0.5) * 180.0 / h
    k = (0.12 + 0.88 * _smoothstep(7.0, 24.0, elev))[:, None, None]
    # The raymarch lacks multiple scattering inside the cloud, so its bases go slate-dark: real fair-weather bases stay within
    # a stop of the sky behind them
    floor_k = (0.62 + 0.30 * _smoothstep(60.0, 15.0, elev))[:, None, None]
    lum = lambda a: a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lift = np.maximum(1.0, floor_k[..., 0] * lum(layers[1]) / np.maximum(lum(layers[0]), 1e-4))[..., None]
    glow = 1.0 + 0.30 * np.exp(-np.maximum(elev, 0.0) / 14.0)[:, None, None] * (elev > 0.0)[:, None, None]
    return sky_hdr._write_radiance_hdr(out, (k * layers[0] * lift + (1.0 - k) * layers[1]) * glow)


def assemble_and_render_biome_world(
    state: BiomeSimState,
    out_dir: Path,
    asset_cache_dir: Path,
    *,
    render_size: tuple[int, int] = (1152, 720),
    spp_overview: int = 14,
    spp_inside: int = 18,
    tex_res_terrain: int = 1536,
) -> dict[str, object]:
    """Assemble a real-scale (1:1 m) simulated BiomeSimState into glTF 2.0 & capture all 6 multi-perspective RT views!"""
    t0 = time.perf_counter()
    spec = state.spec
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_cache = asset_cache_dir / f"materials_1k_{_MAT_CACHE_VER.split('_')[0]}"  # a new version never deletes an older cache
    bark_cache = asset_cache_dir / "barks_1k_v4"
    atlas_cache = asset_cache_dir / "atlases"
    rng = np.random.default_rng(7700 + _stable_seed(spec.name + state.season))

    # 1. Ensure required Simulature CUDA surface material packs are cached (1024x1024)
    needed_mats = {spec.ground_mat, spec.rock_mat, spec.talus_mat, spec.riparian_mat, spec.bed_mat, spec.boulder_mat}
    if state.snow_mask is not None:
        needed_mats.add("alpine_snow_crust_2k")
    for stem in sorted(needed_mats):
        ensure_material_pack(mat_cache, stem, res=1024)

    # Load tiled CUDA material packs for crisp 2048x2048 height-blended terrain splatting!
    tile_packs = {
        "ground":   load_material_tile_pack(mat_cache, spec.ground_mat,   tile_res=512),
        "rock":     load_material_tile_pack(mat_cache, spec.rock_mat,     tile_res=512),
        "talus":    load_material_tile_pack(mat_cache, spec.talus_mat,    tile_res=512),
        "riparian": load_material_tile_pack(mat_cache, spec.riparian_mat, tile_res=512),
        "bed":      load_material_tile_pack(mat_cache, spec.bed_mat,      tile_res=512),
    }
    if spec.name == "red_rock_desert":
        # Iron-oxide weathered Navajo sandstone sand grains harmonizing desert floor with red slickrock mesas!
        for k_s in ("ground", "riparian"):
            tile_packs[k_s]["albedo_lin"] = np.clip(tile_packs[k_s]["albedo_lin"] * np.array([1.22, 0.72, 0.46], np.float32), 0.0, 0.92)
        # Soften ultra-dark crevice spots on tiled Navajo cliff walls so 18x tiled canyon faces look smoothly stratified!
        for k_r in ("rock", "talus"):
            tile_packs[k_r]["albedo_lin"] = np.clip(tile_packs[k_r]["albedo_lin"] * 0.78 + np.array([0.085, 0.038, 0.020], np.float32), 0.04, 0.88)
    elif spec.name in ("yosemite_valley", "pnw_temperate_rainforest"):
        # Forested moderate slopes carry rich humus/needle duff rather than exposed grey scree; granite stays on cliffs & boulders!
        tile_packs["talus"] = tile_packs["ground"]
    elif spec.name == "savanna_steppe":
        # Warm golden Serengeti ochre steppe earth harmonizing with umbrella acacias & dry grass!
        for k_s in ("ground", "riparian"):
            tile_packs[k_s]["albedo_lin"] = np.clip(tile_packs[k_s]["albedo_lin"] * np.array([1.22, 0.98, 0.62], np.float32), 0.0, 0.90)
    if state.snow_mask is not None:
        tile_packs["snow"] = load_material_tile_pack(mat_cache, "alpine_snow_crust_2k", tile_res=512)

    dx = state.extent_m / float(max(state.height_m.shape[1] - 1, 1))
    h_min, h_max = float(state.height_m.min()), float(state.height_m.max())
    h_span = max(h_max - h_min, 0.5)
    water_y_ref = h_min + (spec.water_basin_frac or 0.14) * h_span
    is_open_sea = spec.name in ("coastal_bluff", "arctic_tundra_fjord", "mangrove_karst_wetland") and (spec.water_basin_frac is not None)
    is_urban = (spec.name == "urban_street_courtyard")

    # Tributary fall into the plunge pool of the tropical gorge. Its lip hangs in the air above the simulated slope, so the
    # resistant basalt bed that carries it goes into the terrain before anything is built on that
    waterfall: dict | None = None
    fall_xyz = np.zeros((0, 3))  # centreline of the free fall, lip to pool
    if spec.name == "tropical_rainforest":
        waterfall = build_waterfall_column_mesh(
            state.height_m, state.flow_accum, dx, state.extent_m, water_level_m=water_y_ref, ledge_drop_m=4.6, return_meta=True,
        )
    if waterfall is not None:
        fall_meta = waterfall["meta"][0]
        lip, foot = np.array(fall_meta["lip_xyz"]), np.array(fall_meta["impact_xyz"])
        t_f = np.linspace(0.0, 1.0, 9)[:, None]
        fall_xyz = lip + (foot - lip) * np.column_stack([t_f, t_f**2, t_f])
        H_wall = _fall_headwall(state.height_m, state.extent_m, fall_meta)
        built = H_wall - state.height_m > 0.25
        def _stands_in_spray(ind: PlantIndividual) -> bool:
            s_i = (ind.x - lip[0]) * fall_meta["dir_xz"][0] + (ind.z - lip[2]) * fall_meta["dir_xz"][1]
            t_i = abs((ind.z - lip[2]) * fall_meta["dir_xz"][0] - (ind.x - lip[0]) * fall_meta["dir_xz"][1])
            return -4.0 < s_i < 4.5 and t_i < max(3.2, 1.2 * fall_meta["width_m"]) + (0.8 if ind.is_canopy else 0.0)
        kept = [ind for ind in state.individuals if not _stands_in_spray(ind)]
        print(f"  [Waterfall] {fall_meta['drop_m']:.2f} m free fall, headwall up to {float((H_wall - state.height_m).max()):.1f} m, {len(state.individuals) - len(kept)} plants cleared")
        state = dataclasses.replace(
            state, height_m=H_wall, slope_deg=np.degrees(np.arctan(np.hypot(*np.gradient(H_wall, dx)))).astype(state.slope_deg.dtype),
            water_depth_m=np.where(built, 0.0, state.water_depth_m).astype(state.water_depth_m.dtype), water_mask=np.where(built, 0.0, state.water_mask).astype(state.water_mask.dtype),
            individuals=[dataclasses.replace(ind, y_ground=sample_height_yup(H_wall, state.extent_m, ind.x, ind.z)) for ind in kept],
        )

    # Pre-compute 6-DOF rigid-body DEM rockfall talus (freeze-thaw weighted + stacking + fragmentation) BEFORE
    # shallow-water hydraulics so channel boulders physically generate turbulent wakes & whitewater aeration!
    if is_urban:
        rock_placements: list[dict] = []
    else:
        rock_dem = simulate_rockfall_6dof_dem(
            state.height_m, state.slope_deg, state.flow_accum, state.water_mask, state.extent_m,
            n_rocks=135, freeze_thaw_supply=state.freeze_thaw, enable_fragmentation=True, allow_stacking=True, seed=8800,
        )
        rock_placements = rock_dem["placements"]

    wm = build_terrain_water_mesh(
        state.height_m, state.water_depth_m, state.flow_accum,
        center_xz=(0.0, 0.0), width_m=state.extent_m, base_y=h_min, height_scale_m=h_span,
        basin_frac=spec.water_basin_frac, creek_mode=spec.creek_mode, creek_depth_m=spec.creek_depth_m, uv_rep=1.0,
        open_edge_trim=(not is_open_sea),
    )
    water_grid = None if wm is None else _water_height_grid(wm[0], *state.height_m.shape, state.extent_m)

    # Pre-compute shallow-water rapids/wake foam & wet shoreline meniscus OR coastal surf & wet-sand swash!
    froth: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # white fraction of the surface, streak direction (x, z)
    wet_meniscus_field: np.ndarray | None = None
    coastal_surf_out: dict[str, np.ndarray] | None = None
    if spec.name == "coastal_bluff" and spec.water_basin_frac is not None:
        coastal_surf_out = compute_surf_swash_fields(
            state.height_m, water_y_ref, dx, wave_dir_xz=(0.76, 0.65), offshore_amp_m=0.34, t_sec=1.5, seed=2027,
        )
        # Foam lines lie along the crests, i.e. perpendicular to the local wave slope
        froth = (0.55 * coastal_surf_out["surf_foam"], -coastal_surf_out["wave_grad_z"], coastal_surf_out["wave_grad_x"])
        wet_meniscus_field = coastal_surf_out["swash_wetness"]
    elif spec.creek_mode and not is_urban:
        chan_b = [
            [float(rp["pos"][0]), float(rp["pos"][1]), float(rp["pos"][2]), float(max(rp["scale"]) * 0.65)]
            for rp in rock_placements if rp.get("source_is_channel") or float(rp["pos"][1]) < h_min + 0.45 * h_span
        ]
        b_arr = np.asarray(chan_b[:48], dtype=np.float32) if chan_b else None
        # Start from the rendered water surface: pools are then an exact lake at rest and only sloping reaches flow.
        # (A uniform sheet on the bed is not in equilibrium: it sloshes through every pool and reads as rapids there.)
        h_init_sw = np.zeros_like(state.height_m) if water_grid is None else np.maximum(water_grid - state.height_m, 0.0).astype(np.float32)
        if float(h_init_sw.max()) > 0.05:
            sw_res = solve_shallow_water_gpu(
                state.height_m, dx=dx, init_depth_m=h_init_sw,
                steps=28, bc="open", boulders_xyzr=b_arr, extent_m=state.extent_m, enable_sediment=False,
            )
            froth = (whitewater_coverage(sw_res, _level_water(water_grid)), sw_res.vel_x, sw_res.vel_z)
            wet_meniscus_field = sw_res.wet_meniscus

    materials: list[dict] = []
    images_png: list[bytes] = []
    mat_cliff: int | None = None
    mat_rip: int | None = None
    mat_bed: int | None = None
    mat_snow: int | None = None
    rip_chunk = bed_chunk = snow_chunk = cliff_chunk = None
    cliff_toe_xz = np.zeros((0, 2))
    layer_tone: dict[str, np.ndarray] = {}  # mean linear albedo of the texture on each terrain layer
    snow_field_hi: np.ndarray | None = None

    if is_urban:
        splat_res = min(tex_res_terrain, 2048)
        splat = _synthesize_urban_street_pbr(tile_packs, res=splat_res)
        terr_alb_lin = splat["albedo_lin"]
        tex_res_terrain = splat_res
        terr_audit = audit_terrain_pbr_physics(splat)
        terr_alb_im = Image.fromarray(lin_to_srgb_u8(terr_alb_lin), mode="RGB")
        terr_nrm_im = Image.fromarray((np.clip(splat["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
        terr_mr = np.dstack([
            (np.clip(splat["ao"], 0.0, 1.0) * 255.0).round().astype(np.uint8),
            (np.clip(splat["roughness"], 0.06, 0.96) * 255.0).round().astype(np.uint8),
            np.zeros((tex_res_terrain, tex_res_terrain), dtype=np.uint8),
        ])
        mat_terrain = register_pbr_material(materials, images_png, f"TerrainSoil_{spec.name}", terr_alb_im, terr_nrm_im, Image.fromarray(terr_mr, "RGB"), normal_scale=1.0)
        gnd_chunk = _build_terrain_ground_1to1(state.height_m, state.extent_m, upsample=2)
        H_hi = upsample_corner_aligned(state.height_m, state.height_m.shape[0] * 2, state.height_m.shape[1] * 2, cubic=True)
    else:
        # Run fast 384^2 ecological/hydrological splat mask computation & physics audit (ZERO blurry 144 mm/px mega-PNG!)
        splat_rep = 14.0 if spec.name == "red_rock_desert" else 26.0
        splat = synthesize_terrain_splat_pbr(
            state.height_m, state.flow_accum, state.water_depth_m, dx,
            tex_res=384, biome=spec.name, season=state.season,
            snow_mask=state.snow_mask, wildfire_scar=state.wildfire_scar,
            material_tiles=tile_packs, tile_rep=splat_rep, submerged_bed_only=True,
        )
        terr_audit = audit_terrain_pbr_physics(splat)

        living_tree_xz_dbh = [
            (ind.x, ind.z, ind.dbh_m) for ind in state.individuals
            if ind.is_canopy and ind.alive and ind.species not in SUPPORTED_BOTANICAL_PLANTS
        ]
        is_strat_rock = any(k in spec.rock_mat for k in ("sandstone", "slickrock", "travertine"))
        cliff_tile_m = 4.2 if is_strat_rock else 3.6
        ground_tile_m = _MATERIAL_TILE_M.get(spec.ground_mat, 1.7)
        emit_rip = (spec.riparian_mat != spec.ground_mat) or (spec.name == "coastal_bluff")
        emit_bed = (spec.bed_mat != spec.ground_mat)

        snow_land = state.snow_mask
        if snow_land is not None and water_grid is not None:
            # Snow melts where liquid water covers it: a creek runs over its stones, not over a white bed that glows blue
            snow_land = snow_land * (1.0 - _smoothstep(-0.04, 0.03, ndimage.gaussian_filter(np.maximum(water_grid - state.height_m, -0.3), 0.6)))
        t_chunks = _build_terrain_multilayer_1to1(
            state.height_m, state.extent_m,
            water_mask=state.water_mask,
            riparian_mask=splat["riparian_mask"],
            snow_mask=snow_land,
            wildfire_scar=state.wildfire_scar,
            tree_xz_dbh=living_tree_xz_dbh,
            biome_name=spec.name,
            wet_meniscus=wet_meniscus_field,
            upsample=2, strata_period_m=3.2,
            ground_tile_m=ground_tile_m,
            rip_tile_m=_MATERIAL_TILE_M.get(spec.riparian_mat, 1.6), bed_tile_m=_MATERIAL_TILE_M.get(spec.bed_mat, 1.4), snow_tile_m=2.6, cliff_tile_m=cliff_tile_m, cliff_detail_m=_CLIFF_DETAIL_M.get(spec.name, 0.0),
            spare_xzr=(np.column_stack([fall_xyz[:, [0, 2]], np.full(len(fall_xyz), 0.6 * max(6.4, 2.4 * fall_meta["width_m"]))]) if len(fall_xyz) else None),
            emit_rip=emit_rip, emit_bed=emit_bed, allow_cliffs=True,
        )
        gnd_chunk = t_chunks["ground"]
        rip_chunk = t_chunks["riparian"]
        bed_chunk = t_chunks["bed"]
        snow_chunk = t_chunks["snow"]
        cliff_chunk = t_chunks["cliff"]
        H_hi = t_chunks["height_hi"]
        snow_field_hi = t_chunks["snow_field"]

        # Register crisp 1:1 world-space ground/riparian/bed/snow/cliff PBR packs (engine MacroWeathering handles macro variation!)
        is_heavy = (spec.target_canopy_cap >= 110)
        gnd_res = 768 if is_heavy else 1024
        all_layers = all(t_chunks[k] is not None for k in ("riparian", "bed", "snow", "cliff"))  # five packs share the image budget
        sec_res = 640 if is_heavy else (768 if all_layers or spec.name == "volcanic_basalt_field" or len(spec.canopy_species) + len(spec.understory_species) >= 8 else 1024)
        cliff_res = 768 if is_heavy else 1024
        g_tint = (1.22, 0.72, 0.46) if spec.name == "red_rock_desert" else ((1.18, 0.96, 0.68) if spec.name == "savanna_steppe" else ((0.86, 0.81, 0.72) if spec.name == "coastal_bluff" else ((0.44, 0.43, 0.435) if spec.name == "volcanic_basalt_field" else None)))
        if spec.name == "arctic_tundra_fjord":
            g_tint = (1.18, 0.60, 0.72)  # russet-olive moss and dwarf-shrub heath instead of the temperate green carpet
        g_matte = 0.82 if spec.ground_mat not in ("pahoehoe_lava_2k", "glacial_blue_ice_2k", "river_cobbles_2k") else None
        g_alb, g_nrm, g_mr = _synthesize_aperiodic_ground_pbr(mat_cache, spec.ground_mat, spec.name, res=gnd_res, tint_rgb=g_tint, matte_rough_floor=g_matte)
        mat_terrain = register_pbr_material(materials, images_png, f"TerrainGroundSoil_{spec.name}", g_alb, g_nrm, g_mr, normal_scale=1.15)
        if rip_chunk is not None:
            r_stem = spec.bed_mat if spec.name == "coastal_bluff" else spec.riparian_mat
            r_alb, r_nrm, r_mr = _synthesize_aperiodic_ground_pbr(mat_cache, r_stem, spec.name, res=sec_res, tint_rgb=(g_tint if spec.name in ("coastal_bluff", "arctic_tundra_fjord") else None))
            mat_rip = register_pbr_material(materials, images_png, f"TerrainRiparianMulch_{spec.name}", r_alb, r_nrm, r_mr, normal_scale=1.12)
        if bed_chunk is not None:
            is_icy_creek = spec.name == "yosemite_valley" and state.season == "winter"
            # Under snow the creek bed is wet slate-brown granite; its satin sheen would mirror the deep blue zenith
            bed_tint = (0.62, 0.60, 0.58) if is_icy_creek else (0.76, 0.75, 0.72) if spec.name in ("pnw_temperate_rainforest", "yosemite_valley", "tropical_rainforest") else None
            b_alb_t, b_nrm_t, b_mr_t = _synthesize_aperiodic_ground_pbr(mat_cache, spec.bed_mat, spec.name, res=sec_res, tint_rgb=bed_tint)
            if spec.name in ("pnw_temperate_rainforest", "yosemite_valley", "tropical_rainforest"):
                # Glistening wet riparian cobbles: damp satin roughness instead of dry chalky stone!
                mr_arr = np.asarray(b_mr_t, dtype=np.float32).copy()
                mr_arr[..., 1] = np.clip(mr_arr[..., 1] * (0.92 if is_icy_creek else 0.56), 48.0, 220.0 if is_icy_creek else 148.0)
                b_mr_t = Image.fromarray(mr_arr.round().astype(np.uint8), mode="RGB")
            mat_bed = register_pbr_material(materials, images_png, f"TerrainBedCobble_{spec.name}", b_alb_t, b_nrm_t, b_mr_t, normal_scale=1.15)
        if snow_chunk is not None:
            s_alb_t, s_nrm_t, s_mr_t = _synthesize_aperiodic_ground_pbr(mat_cache, "alpine_snow_crust_2k", spec.name, res=sec_res)
            mat_snow = register_pbr_material(materials, images_png, f"TerrainSnowGravel_{spec.name}", s_alb_t, s_nrm_t, s_mr_t, normal_scale=0.95)
        if cliff_chunk is not None:
            cl_alb, cl_nrm, cl_mr = _synthesize_aperiodic_cliff_pbr(mat_cache, spec.rock_mat, spec.name, res=cliff_res)
            # Hematite-cemented sandstone: the pack's mean albedo is that of the bleached facies
            cl_tint = {"red_rock_desert": [0.92, 0.62, 0.48, 1.0], "volcanic_basalt_field": [0.60, 0.585, 0.58, 1.0]}.get(spec.name)
            if spec.rock_mat == spec.ground_mat:
                mat_cliff = mat_terrain  # same stone: one image set for faces and fellfield
            else:
                cl_nsc = 1.18 if spec.name in ("tropical_rainforest", "volcanic_basalt_field", "red_rock_desert") else 1.05
                mat_cliff = register_pbr_material(materials, images_png, f"TerrainCliffStone_{spec.name}", cl_alb, cl_nrm, cl_mr, normal_scale=cl_nsc, base_color_factor=cl_tint)

            if spec.rock_mat == "columnar_basalt_2k":
                # The pack shows column ends. On a face the columns run down it; slopes already draw V out by 1 / sin(slope)
                cliff_chunk[2][:, 1] /= 0.5 * _COLUMN_STRETCH

        layer_tone["ground"] = _mean_linear_rgb(g_alb)
        if rip_chunk is not None:
            layer_tone["riparian"] = _mean_linear_rgb(r_alb)
        if bed_chunk is not None:
            layer_tone["bed"] = _mean_linear_rgb(b_alb_t)
        if snow_chunk is not None:
            layer_tone["snow"] = _mean_linear_rgb(s_alb_t)
        if cliff_chunk is not None:
            layer_tone["cliff"] = layer_tone["ground"] if mat_cliff == mat_terrain else _mean_linear_rgb(cl_alb) * np.array((cl_tint or [1.0, 1.0, 1.0])[:3])
        blended, cliff_toe_xz = _blend_layer_seams({k: t_chunks[k] for k in layer_tone}, layer_tone)
        gnd_chunk = blended["ground"]
        rip_chunk, bed_chunk, snow_chunk, cliff_chunk = (blended.get(k) for k in ("riparian", "bed", "snow", "cliff"))

    # Register Seamless World-Space Tiled Horizon Surround Material (match perimeter valley soil on forested biomes!)
    hor_stem = (
        "alpine_snow_crust_2k"
        if (state.snow_mask is not None and float(state.snow_mask.mean()) > 0.35)
        else (
            spec.rock_mat
            if spec.name in ("red_rock_desert", "alpine_cirque", "volcanic_basalt_field")
            else spec.ground_mat
        )
    )
    if mat_cliff is not None and hor_stem == spec.rock_mat:
        mat_horizon = mat_cliff
        hor_tile_m = cliff_tile_m * 3.0
    elif not is_urban and hor_stem == spec.ground_mat:
        mat_horizon = mat_terrain
        hor_tile_m = ground_tile_m * 1.45
    elif mat_snow is not None and hor_stem == "alpine_snow_crust_2k":
        mat_horizon = mat_snow
        hor_tile_m = 2.6 * 1.4
    else:
        hor_tile_m = 4.5
        h_alb_im = Image.open(mat_cache / f"{hor_stem}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        if spec.name == "red_rock_desert":
            ha = (np.asarray(h_alb_im, np.float32) / 255.0) ** 2.2
            ha = np.clip(ha * 0.78 + np.array([0.085, 0.038, 0.020], np.float32), 0.04, 0.88)
            h_alb_im = Image.fromarray(lin_to_srgb_u8(ha), "RGB")
        elif spec.name == "savanna_steppe":
            ha = (np.asarray(h_alb_im, np.float32) / 255.0) ** 2.2
            ha = np.clip(ha * np.array([1.18, 0.96, 0.68], np.float32), 0.0, 0.90)
            h_alb_im = Image.fromarray(lin_to_srgb_u8(ha), "RGB")
        h_nrm_im = Image.open(mat_cache / f"{hor_stem}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        h_mr_im  = Image.open(mat_cache / f"{hor_stem}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        mat_horizon = register_pbr_material(materials, images_png, f"TerrainHorizonSoil_{spec.name}", h_alb_im, h_nrm_im, h_mr_im, normal_scale=0.85)

    # Register crisp 512x512 boulder rock / translucent bubble-trapped glacial ice material
    mat_boulder: int | None = None
    if rock_placements:
        b_alb = Image.open(mat_cache / f"{spec.boulder_mat}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        b_nrm = Image.open(mat_cache / f"{spec.boulder_mat}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        b_mr  = Image.open(mat_cache / f"{spec.boulder_mat}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        if spec.boulder_mat == "glacial_blue_ice_2k":
            # Keep glacial ice roughness cleanly below 0.03 in specular melt bowls or >= 0.07 in frosted bubbles (zero threshold straddle)
            # Bubbly ice scatters nearly all light: lift the pack's clear-ice albedo to a pale milky blue and soften its crack net
            ice = (np.asarray(b_alb, np.float32) / 255.0) ** 2.2
            b_alb = Image.fromarray(lin_to_srgb_u8(0.35 * ice + 0.65 * np.array([0.66, 0.78, 0.83], np.float32)), "RGB")
            b_opt = {
                # Calved ice is full of air bubbles: milky, pale, and only faintly blue over half a metre
                "ior": 1.309, "transmission": 0.48,
                "volume_attenuation_color": [0.62, 0.84, 0.92],
                "volume_attenuation_distance": 0.45,
                "clearcoat": 0.65, "clearcoat_roughness": 0.12,
            }
        else:
            b_opt = {}
        mat_boulder = register_pbr_material(materials, images_png, f"BoulderStone_{spec.boulder_mat}", b_alb, b_nrm, b_mr, normal_scale=0.95, **b_opt)

    # Collect active tree & plant species from the ACTUAL ecologically simulated inventory!
    is_winter = (state.season == "winter")
    _DECIDUOUS_SET = {"black_oak", "white_alder", "quaking_aspen", "weeping_willow", "japanese_red_maple"}
    active_trees = sorted({ind.species for ind in state.individuals if ind.is_canopy and ind.alive and ind.species in SUPPORTED_TREE_SPECIES})
    has_snags = any(ind.is_canopy and not ind.alive and not ind.is_nurse_log for ind in state.individuals)
    if has_snags and "dead_standing_snag" not in active_trees:
        active_trees.append("dead_standing_snag")
    active_plants = sorted({
        ind.species for ind in state.individuals
        if ind.alive and ind.species in SUPPORTED_BOTANICAL_PLANTS and (not is_winter or ind.species != "wildflower_clusters")
    })
    active_legacy_under = sorted({ind.species for ind in state.individuals if ind.alive and ind.species in ("bracken_fern", "bunchgrass", "shelf_fungi")})

    # Check if lianas will actually connect any pair of living tall trees
    living_canopy_nonplant = [ind for ind in state.individuals if ind.is_canopy and ind.alive and ind.species not in SUPPORTED_BOTANICAL_PLANTS]
    has_active_lianas = False
    if spec.has_lianas and len(living_canopy_nonplant) >= 6:
        for i_t, t_a in enumerate(living_canopy_nonplant):
            for t_b in living_canopy_nonplant[i_t + 1 :]:
                if 4.2 <= math.hypot(t_b.x - t_a.x, t_b.z - t_a.z) <= 10.5:
                    has_active_lianas = True
                    break
            if has_active_lianas:
                break

    # Generate/load CUDA barks ONLY for trees/snags/nurse logs/sagebrush/lianas that actually emit wood geometry!
    active_wood_barks: set[str] = set()
    for ind in state.individuals:
        if not ind.is_canopy:
            continue
        if not ind.alive:
            if ind.is_nurse_log:
                active_wood_barks.add(TREE_MATERIAL_MAP.get(ind.species, ("ponderosa_pine", "none"))[0])
            else:
                active_wood_barks.add(TREE_MATERIAL_MAP["dead_standing_snag"][0])
        elif ind.species not in SUPPORTED_BOTANICAL_PLANTS and ind.species in TREE_MATERIAL_MAP:
            active_wood_barks.add(TREE_MATERIAL_MAP[ind.species][0])
    if "sagebrush" in active_plants and not active_wood_barks:
        active_wood_barks.add("california_fan_palm")
    if has_active_lianas and not active_wood_barks:
        active_wood_barks.add("red_mangrove")
    bark_keys = sorted(active_wood_barks)
    dominant_bark = (
        "ponderosa_pine" if "ponderosa_pine" in bark_keys
        else ("coast_redwood" if "coast_redwood" in bark_keys else (bark_keys[0] if bark_keys else ""))
    )
    is_multi_bark = len(bark_keys) >= 3
    bark_mats: dict[str, int] = {}
    bark_height_maps: dict[str, np.ndarray] = {}
    bark_cache.mkdir(parents=True, exist_ok=True)
    bver_f = bark_cache / ".bark_cache_version"
    cur_bver = bver_f.read_text(encoding="utf-8").strip() if bver_f.is_file() else ""
    if cur_bver != _BARK_CACHE_VER:
        for old_bk in bark_cache.iterdir():
            if old_bk.is_dir():
                for old_png in old_bk.glob("*.png"):
                    old_png.unlink(missing_ok=True)
        bver_f.write_text(_BARK_CACHE_VER + "\n", encoding="utf-8")
    for bk in bark_keys:
        bsub = bark_cache / bk
        if not (bsub / "basecolor.png").is_file() or not (bsub / "macro_disp16.png").is_file():
            generate_bark_pbr(BarkRecipe(species=bk, res=1024, seed=404 + _stable_seed(bk, 97), export_macro_disp=True), bsub)
        alb = Image.open(bsub / "basecolor.png").convert("RGB")
        nrm = Image.open(bsub / "normalGL.png").convert("RGB")
        ao_im = Image.open(bsub / "ao.png").convert("L")
        rgh_im = Image.open(bsub / "roughness.png").convert("L")
        if is_multi_bark:
            tgt_sz = 768 if bk == dominant_bark else 512
            if alb.size != (tgt_sz, tgt_sz):
                alb = alb.resize((tgt_sz, tgt_sz), Image.Resampling.LANCZOS)
                nrm = nrm.resize((tgt_sz, tgt_sz), Image.Resampling.LANCZOS)
                ao_im = ao_im.resize((tgt_sz, tgt_sz), Image.Resampling.BILINEAR)
                rgh_im = rgh_im.resize((tgt_sz, tgt_sz), Image.Resampling.BILINEAR)
        mr = Image.merge("RGB", (ao_im, rgh_im, Image.new("L", alb.size, 0)))
        safe_bark_name = f"Bark_{_SAFE_BARK_GENUS.get(bk, bk.title().replace('_', ''))}"
        bark_mats[bk] = register_pbr_material(materials, images_png, safe_bark_name, alb, nrm, mr, normal_scale=1.35)
        disp_p = bsub / "macro_disp16.png"
        if disp_p.is_file():
            bark_height_maps[bk] = np.asarray(Image.open(disp_p), dtype=np.float32) / 65535.0

    # Load botanical foliage atlases & cuticle PBR maps ONLY for active non-dropped species (zero unused images!)
    # Note: ponderosa_pine needs no alpha atlas: its needles are opaque geometry at every distance.
    all_atl: dict[str, tuple[bytes, bytes]] = {}
    needed_atlas_keys = {
        TREE_MATERIAL_MAP[sp][1]
        for sp in active_trees
        if (not is_winter or sp not in _DECIDUOUS_SET)
        and TREE_MATERIAL_MAP[sp][1] in ("cedar", "oak", "alder", "redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove")
    }
    if "sagebrush" in active_plants:
        needed_atlas_keys.add("sagebrush")
    if has_active_lianas:
        needed_atlas_keys.add("mangrove")
    if needed_atlas_keys & {"cedar", "oak", "alder"}:
        all_atl.update(make_botanical_foliage_atlases(cache_dir=atlas_cache))
    if needed_atlas_keys & {"redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove", "sagebrush"}:
        all_atl.update(make_global_tree_atlases(cache_dir=atlas_cache))

    # Determine exact real PBR keys needed by active trees, legacy understory & botanical plants
    _plant_to_pbr_keys = {
        "bracken_fern":        ("fern_frond_cuticle",),
        "bunchgrass":          ("grass_blade_cuticle",),
        "shelf_fungi":         ("polypore_conk_pbr",),
        "saguaro_cactus":      ("saguaro_cuticle", "plant_stem_pbr"),
        "prickly_pear":        ("prickly_pear_cuticle", "plant_stem_pbr", "wildflower_petal_pbr"),
        "blue_agave":          ("agave_cuticle", "plant_stem_pbr"),
        "desert_joshua_tree":  ("agave_cuticle",),
        "california_fan_palm": ("palm_frond",),
        "banana_plant":        ("banana_leaf", "plant_stem_pbr"),
        "monstera_deliciosa":  ("monstera_leaf", "plant_stem_pbr"),
        "elephant_ear":        ("elephant_ear", "plant_stem_pbr"),
        "cattail_reeds":       ("grass_blade_cuticle", "cattail_velvet_pbr"),
        "water_lily_pads":     ("lily_pad_pbr", "wildflower_petal_pbr"),
        "wildflower_clusters": ("plant_stem_pbr", "wildflower_petal_pbr"),
        "toadstool_mushrooms": ("mushroom_cap_gills", "plant_stem_pbr"),
    }
    needed_plant_pbr: set[str] = set()
    if "ponderosa_pine" in active_trees:
        needed_plant_pbr.add("pine_needle_cuticle")
    for sp_k in list(active_trees) + list(active_legacy_under) + list(active_plants):
        needed_plant_pbr.update(_plant_to_pbr_keys.get(sp_k, ()))
    has_dry_grass_ground = (state.snow_mask is None) or (float(state.snow_mask.mean()) <= 0.65)
    use_ground_grass_carpet = (not is_urban) and (spec.name != "red_rock_desert") and has_dry_grass_ground
    if use_ground_grass_carpet:
        needed_plant_pbr.add("grass_blade_cuticle")
    n_flora_packs = len(bark_keys) + len(needed_atlas_keys) + len(needed_plant_pbr)
    plant_pbr_res = 384 if n_flora_packs >= 8 else 512
    plant_pbr = make_cactus_and_plant_pbr_maps(res=plant_pbr_res, winter_dormant=is_winter) if needed_plant_pbr else {}

    # Seasonal deciduous broadleaf hue tinting (autumn gold/crimson on oaks, alders, aspens!)
    def _season_tint_rgba(im: Image.Image, tag: str) -> Image.Image:
        if is_winter and tag in _WINTER_SNOW_COVER:
            # Background pine cards carry the hue correction of Section 5b in their needles, not in the snow
            return _snow_laden_atlas(im, _WINTER_SNOW_COVER[tag], _stable_seed(tag))
        if state.season != "autumn" or tag not in ("oak", "alder", "aspen", "maple"):
            return im
        arr = np.asarray(im, dtype=np.float32)
        if tag == "oak":
            arr[..., 0] = np.clip(arr[..., 0] * 1.65, 0, 255)
            arr[..., 1] = np.clip(arr[..., 1] * 0.88, 0, 255)
            arr[..., 2] = np.clip(arr[..., 2] * 0.42, 0, 255)
        else:
            arr[..., 0] = np.clip(arr[..., 0] * 1.80, 0, 255)
            arr[..., 1] = np.clip(arr[..., 1] * 1.35, 0, 255)
            arr[..., 2] = np.clip(arr[..., 2] * 0.35, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), mode="RGBA")

    from simulature.flora.leaf_physics import SPECIES_LEAF_OPTICS

    atlas_mats: dict[str, int] = {}
    for tag in sorted(needed_atlas_keys):
        ab, nb = all_atl[tag]
        alb = _season_tint_rgba(Image.open(io.BytesIO(ab)).convert("RGBA"), tag)
        nrm = Image.open(io.BytesIO(nb)).convert("RGB")
        # Physical epicuticular wax microfacet roughness from LeafOpticalTraits (zero magic constants!)
        tr_opt = SPECIES_LEAF_OPTICS.get(tag)
        rgh_v = 186 if is_winter else (int(round(tr_opt.wax_roughness * 255.0)) if tr_opt is not None else 162)
        mr = Image.new("RGB", (64, 64), (240, rgh_v, 0))
        atlas_mats[tag] = register_pbr_material(
            materials, images_png, _FOLIAGE_MATERIAL[tag], alb, nrm, mr,
            normal_scale=0.94, double_sided=True, alpha_mode="MASK", alpha_cutoff=0.40,
        )

    # Register ONLY active real biological cuticle/venation/velvet PBR maps (ZERO _solid flora materials!)
    _translucent_keys = {
        "banana_leaf": "Musa_Shrub",
        "monstera_leaf": "Monstera_Shrub",
        "elephant_ear": "Alocasia_Shrub",
        "palm_frond": _FOLIAGE_MATERIAL["palm"],
        "agave_cuticle": "Yucca_Shrub",
        "pine_needle_cuticle": _FOLIAGE_MATERIAL["pine"],
        "fern_frond_cuticle": "Pteridium_Shrub",
        "grass_blade_cuticle": "MeadowTurf_Shrub",
        "lily_pad_pbr": "Nymphaea_Shrub",
        "wildflower_petal_pbr": "Petal_Shrub",
    }
    plant_mats: dict[str, int] = {}
    for key in sorted(needed_plant_pbr):
        alb, nrm, mr = plant_pbr[key]
        is_alpha = (alb.mode == "RGBA")
        if key == "polypore_conk_pbr":
            mname = "PolyporeConk_Fungi"
        elif key in _translucent_keys:
            mname = _translucent_keys[key]
        else:
            mname = f"Plant_{key}"
        if key in ("palm_frond", "pine_needle_cuticle", "fern_frond_cuticle", "banana_leaf", "elephant_ear") and not is_winter:
            mr = _cuticle_mr(mr)
        plant_mats[key] = register_pbr_material(
            materials, images_png, mname, alb, nrm, mr,
            normal_scale=0.95, double_sided=True,
            alpha_mode=("MASK" if is_alpha else None), alpha_cutoff=(0.40 if is_alpha else None),
            clearcoat=(0.24 if key in ("monstera_leaf", "banana_leaf", "saguaro_cuticle", "lily_pad_pbr") else None),
        )
    if "plant_stem_pbr" in plant_mats:
        for alias in ("cactus_spines", "banana_stem", "tropical_stem", "plant_stem", "mushroom_stipe"):
            plant_mats[alias] = plant_mats["plant_stem_pbr"]
    if "wildflower_petal_pbr" in plant_mats:
        plant_mats["cactus_fruit"] = plant_mats["wildflower_petal_pbr"]
        plant_mats["flower_petals"] = plant_mats["wildflower_petal_pbr"]
    if "grass_blade_cuticle" in plant_mats:
        plant_mats["wetland_foliage"] = plant_mats["grass_blade_cuticle"]
    if "cattail_velvet_pbr" in plant_mats:
        plant_mats["cattail_head"] = plant_mats["cattail_velvet_pbr"]
    if "lily_pad_pbr" in plant_mats:
        plant_mats["lily_pad"] = plant_mats["lily_pad_pbr"]
    if "sagebrush" in active_plants:
        plant_mats["sagebrush_wood"] = bark_mats.get("california_fan_palm", next(iter(bark_mats.values())))
        if "sagebrush" in atlas_mats:
            plant_mats["sagebrush_foliage"] = atlas_mats["sagebrush"]
    if has_active_lianas:
        plant_mats["liana_stem"] = bark_mats.get("red_mangrove", next(iter(bark_mats.values())))
        if "mangrove" in atlas_mats:
            plant_mats["liana_foliage"] = atlas_mats["mangrove"]

    # 2. Build Real-Scale Terrain + True 3D Volumetric Stratified Overhangs + Sloped/Surf Optical Water Mesh
    builders: list[MeshBuilder] = []
    proto_builders: list[MeshBuilder] = []
    instanced_nodes: list[tuple[int, list[float], list[float], float | list[float]]] = []
    foliage_pts: list[tuple[float, float, float, float, float]] = []  # bough position + its trunk (x, z), for the cameras

    mb_terr = MeshBuilder("Terrain_GroundSoil_1to1", mat_terrain)
    mb_terr.add_chunk(*gnd_chunk)
    builders.append(mb_terr)
    if rip_chunk is not None and mat_rip is not None:
        mb_rip = MeshBuilder("Terrain_Riparian_1to1", mat_rip)
        mb_rip.add_chunk(*rip_chunk)
        builders.append(mb_rip)
    if bed_chunk is not None and mat_bed is not None:
        mb_bed = MeshBuilder("Terrain_Riverbed_1to1", mat_bed)
        mb_bed.add_chunk(*bed_chunk)
        builders.append(mb_bed)
    if snow_chunk is not None and mat_snow is not None:
        mb_sn = MeshBuilder("Terrain_Snowpack_1to1", mat_snow)
        mb_sn.add_chunk(*snow_chunk)
        builders.append(mb_sn)
    if cliff_chunk is not None and mat_cliff is not None:
        mb_cl = MeshBuilder("Terrain_Cliffs_1to1", mat_cliff)
        mb_cl.add_chunk(*cliff_chunk)
        # True 3D Surface-Nets stratified volumetric rock overhangs (genuine downward-facing underside ledges!)
        _vol_lith = {
            "red_rock_desert": "navajo_sandstone",
            "savanna_steppe": "granite_kopje",
            "volcanic_basalt_field": "columnar_basalt",
        }.get(spec.name)
        if _vol_lith is not None:
            g_c = np.linspace(-0.5, 0.5, state.height_m.shape[0]) * state.extent_m
            H_rendered = sample_grid_barycentric_batch(H_hi, state.extent_m, *np.meshgrid(g_c, g_c))
            ov_mesh = build_volumetric_cliff_overhangs(
                H_rendered, state.extent_m,
                lithology=_vol_lith, slope_thresh_deg=29.0, overhang_depth_m=1.15,
                strata_period_m=3.2, voxel_m=1.15, tile_m=cliff_tile_m,
            )
            if ov_mesh is not None and len(ov_mesh[3]) >= 30:
                ov_mesh = _rooted_parts(ov_mesh, H_hi, state.extent_m)
                if len(ov_mesh[3]):
                    mb_cl.add_chunk(*ov_mesh)
        builders.append(mb_cl)

    hor_chunk = _build_terrain_horizon_skirt(H_hi, state.extent_m, tile_m=hor_tile_m, ocean_y=(water_y_ref if is_open_sea else None))
    hor_ocean_y = water_y_ref if is_open_sea else None
    rough_hills = spec.name in ("alpine_cirque", "red_rock_desert", "volcanic_basalt_field", "coastal_bluff", "arctic_tundra_fjord")
    hor_mesh = hor_chunk  # what is drawn; the ring grid itself is sampled again for the background forest
    if rough_hills:
        hor_mesh = _roughen_outer_watershed(hor_chunk, 0.5 * state.extent_m, spec.name, hor_ocean_y, levels=1 if spec.name == "coastal_bluff" else 2)
    if spec.name in _SHARED_WATER_RINGS:
        # The sea floor is seen through the water, so it must not change material at the edge of the detailed core
        h_p, h_n, h_u, h_i, h_c = hor_mesh
        h_tri = np.asarray(h_i).reshape(-1, 3)
        under = h_p[h_tri, 1].max(axis=1) < water_y_ref
        if bool(under.any()):
            # Every point carries on with the layer and the tone of the nearest floor vertex on the submerged rim of the core
            rim_xz, rim_col, rim_lay, rim_alb = [], [], [], []
            layers_f = ((bed_chunk, mat_bed, spec.bed_mat, "bed"), (rip_chunk, mat_rip, spec.riparian_mat, "riparian"), (gnd_chunk, mat_terrain, spec.ground_mat, "ground"))
            layers_f = tuple(lf for lf in layers_f if lf[0] is not None and lf[1] is not None)
            for lay, (ch_f, _, _, key_f) in enumerate(layers_f):
                on = (np.maximum(np.abs(ch_f[0][:, 0]), np.abs(ch_f[0][:, 2])) > 0.49 * state.extent_m) & (ch_f[0][:, 1] < water_y_ref)
                rim_xz.append(ch_f[0][on][:, [0, 2]])
                rim_col.append(ch_f[4][on, :3])
                rim_lay.append(np.full(int(on.sum()), lay))
                rim_alb.append(layer_tone[key_f] * ch_f[4][on, :3])
            sea_floor_albedo = np.concatenate(rim_alb).mean(axis=0)
            rim_col, rim_lay, rim_tree = np.concatenate(rim_col), np.concatenate(rim_lay), cKDTree(np.concatenate(rim_xz))
            t_un = h_tri[under]
            lay_t = rim_lay[rim_tree.query(h_p[t_un][:, :, [0, 2]].mean(axis=1))[1]]
            for lay, (_, m_f, stem_f, _) in enumerate(layers_f):
                if not bool((lay_t == lay).any()):
                    continue
                q_p, q_n, _, q_i, q_c = _compact_indexed_mesh(h_p, h_n, h_u, h_c, t_un[lay_t == lay])
                q_c[:, :3] = rim_col[rim_tree.query(q_p[:, [0, 2]])[1]]
                mb_sb = MeshBuilder(f"Terrain_SeaBed{lay}_1to1", m_f)
                mb_sb.add_chunk(q_p, q_n, (q_p[:, [0, 2]] / _MATERIAL_TILE_M.get(stem_f, 1.5)).astype(np.float32), q_i, q_c)
                builders.append(mb_sb)
            k_p, k_n, k_u, k_i, k_c = _compact_indexed_mesh(h_p, h_n, h_u, h_c, h_tri[~under])
            hor_mesh = (k_p, k_n, k_u, k_i, k_c)
    mb_hor = MeshBuilder("Terrain_Horizon_1to1", mat_horizon)
    mb_hor.add_chunk(*hor_mesh)
    builders.append(mb_hor)

    if wm is not None:
        wp_pos, wp_nrm, wp_uv, wp_col, wp_idx = wm[0], wm[1], wm[2], wm[3], wm[4]
        # Apply true 3D dispersive shoaling ocean wave geometry on coastal_bluff!
        if coastal_surf_out is not None:
            ny_w, nx_w = state.height_m.shape
            ix_w = np.clip(np.rint((wp_pos[:, 0] / state.extent_m + 0.5) * (nx_w - 1)).astype(np.int64), 0, nx_w - 1)
            iz_w = np.clip(np.rint((wp_pos[:, 2] / state.extent_m + 0.5) * (ny_w - 1)).astype(np.int64), 0, ny_w - 1)
            # Smoothly taper wave displacement to zero near the outer edge so it stays flush with OceanRing0!
            r_edge = np.maximum(np.abs(wp_pos[:, 0]), np.abs(wp_pos[:, 2])) / (0.5 * state.extent_m)
            edge_fade = np.clip((0.97 - r_edge) / 0.14, 0.0, 1.0)
            wd_loc = np.maximum(water_y_ref - state.height_m[iz_w, ix_w], 0.0)
            shore_fade = np.clip((wd_loc - 0.12) / 0.65, 0.0, 1.0)
            wp_pos = wp_pos.copy()
            wp_pos[:, 1] += coastal_surf_out["wave_disp_y"][iz_w, ix_w] * edge_fade * shore_fade
            wp_nrm = compute_smooth_normals(wp_pos, wp_idx)

        tex_w = 512 if spec.target_canopy_cap >= 110 else (768 if n_flora_packs >= 8 else 1024)
        wpbr = synthesize_water_pbr(
            state.water_depth_m, state.flow_accum, state.height_m, dx, tex_res=tex_w,
            standing_mask=_level_water(water_grid),
        )
        # Ripples of a calm pool are below one step of an 8-bit normal and would turn its mirror into tiles: store the slopes
        # amplified and let the material's normal scale undo it
        wn = np.clip(wpbr["normal_gl"], 0.0, 1.0).astype(np.float64) * 2.0 - 1.0
        w_sl = ndimage.gaussian_filter(wn[..., :2] / np.maximum(wn[..., 2:], 0.2), (0.8, 0.8, 0.0))
        w_gain = float(np.clip(1.6 / max(float(np.quantile(np.abs(w_sl), 0.998)), 1e-4), 1.0, 12.0))
        wn = np.dstack([w_sl * w_gain, np.ones(w_sl.shape[:2])])
        wn /= np.linalg.norm(wn, axis=-1, keepdims=True)
        w_nrm = Image.fromarray(((0.5 + 0.5 * wn) * 255.0).round().astype(np.uint8), "RGB")
        # Clear refractive surface. Foam is NOT painted here: the engine has one transmission factor per material, so a
        # rough texel of this one is frosted glass with (1 - 0.86) of its albedo, i.e. grey milk. Froth is a layer of its own.
        rip_mod = (np.clip(wpbr["normal_gl"][..., 0], 0.0, 1.0) - 0.5) * 0.025
        w_alb = Image.fromarray(np.clip(np.dstack([0.94 + rip_mod, 0.97 + rip_mod, 0.99 + rip_mod * 0.5]) * 255.0, 0, 255).astype(np.uint8), "RGB")
        w_rgh = np.full(rip_mod.shape, 6, dtype=np.uint8)  # 6 / 255 = 0.0235, below the engine's 0.03 clear-refraction limit
        w_mr = Image.fromarray(np.dstack([np.full_like(w_rgh, 255), w_rgh, np.zeros_like(w_rgh)]), "RGB")
        water_kw = dict(
            double_sided=True, ior=1.333, transmission=0.86,
            volume_attenuation_color=list(spec.water_attenuation_rgb),
            volume_attenuation_distance=spec.water_attenuation_dist, volume_thickness=1.2,
            clearcoat=0.75, clearcoat_roughness=0.04,
        )
        mat_water = register_pbr_material(materials, images_png, f"Water_{spec.name}", w_alb, w_nrm, w_mr, normal_scale=round(0.68 / w_gain, 4), **water_kw)
        mb_wat = MeshBuilder("RefractiveWater_1to1", mat_water)
        mb_wat.add_chunk(wp_pos, wp_nrm, wp_uv, wp_idx, wp_col)
        # Opaque white froth, 1.5 cm above the surface, only on the triangles that carry any
        if froth is not None and float(froth[0].max()) > 0.0:
            # Where the foam lies (rafts, streaks along the flow) comes from the hydraulics at ~10 cm; what it looks like is a
            # tiled lace of bubble walls at 5 mm. Each triangle takes the lace whose coverage matches the raft around it.
            raft = synthesize_froth_alpha(*froth, state.extent_m, res=896, lace=(0.55 if is_open_sea else 0.25), seed=_stable_seed(spec.name))
            raft = ndimage.gaussian_filter(raft, 0.16 / state.extent_m * raft.shape[0]) * (0.86 if is_open_sea else 0.95)
            s_pos, s_idx, s_nrm = np.asarray(wp_pos, np.float64), np.asarray(wp_idx, np.int64), np.asarray(wp_nrm, np.float64)
            if not is_open_sea:  # creeks are narrow: finer patches follow their rapids
                s_pos, s_idx, s_nrm = _subdivide(s_pos, s_idx, s_nrm)
            s_nrm /= np.maximum(np.linalg.norm(s_nrm, axis=1, keepdims=True), 1e-9)
            s_tri = s_idx.reshape(-1, 3)
            ctr = s_pos[s_tri].mean(axis=1)
            cov_t = ndimage.map_coordinates(raft, [(ctr[:, a] / state.extent_m + 0.5) * (raft.shape[0] - 1) for a in (2, 0)], order=1, mode="nearest")
            if waterfall is not None:
                # Foam of the plunge pool: the apron of the fall joins the rafts and thins out from its foot, broken into patches
                m_pos, m_nrm, _, m_idx, _ = waterfall["mist"]
                n_u = 49
                m_tri = np.asarray(m_idx, np.int64).reshape(-1, 3)
                n_ap = next(k for k in range(n_u, len(m_pos) + 1, n_u) if bool(((m_tri < k).all(axis=1) | (m_tri >= k).all(axis=1)).all()))  # the first grid
                m_tri = m_tri[(m_tri < n_ap).all(axis=1)]  # the upright wisps behind it would be white paper
                ring = (np.arange(n_ap) // n_u) / (n_ap // n_u - 1.0)
                m_p = np.asarray(m_pos[:n_ap], np.float64)
                m_ctr = m_p[m_tri].mean(axis=1)
                patch = 0.5 + 0.5 * _value_noise(m_ctr[:, 0], m_ctr[:, 2], 0.8, 733)
                m_cov = 0.92 * (1.0 - ring[m_tri].mean(axis=1)) ** 0.9 * (0.45 + 0.75 * patch)
                s_tri, cov_t = np.concatenate([s_tri, m_tri + len(s_pos)]), np.concatenate([cov_t, m_cov])
                s_pos, s_nrm = np.concatenate([s_pos, m_p]), np.concatenate([s_nrm, np.asarray(m_nrm[:n_ap], np.float64)])
            lace_edges, lace_cov = (0.10, 0.26, 0.48, 0.72), (0.10, 0.23, 0.38, 0.55)
            if float(cov_t.max()) >= lace_edges[0]:
                laces = _lace_froth_alphas(lace_cov, res=512 if is_open_sea else 384, tile_m=_LACE_TILE_M)
                cls_t = np.searchsorted(lace_edges, cov_t, side="right") - 1
                used = [k for k in range(len(lace_cov)) if bool((cls_t == k).any())]
                mat_froth = _register_froth_material(materials, images_png, f"WaterFroth{used[-1]}_{spec.name}", laces[used[-1]], _LACE_TILE_M / laces[0].shape[0])
                f_pos = s_pos + np.array([0.0, 0.003 if is_open_sea else 0.006, 0.0])  # flush: a higher skin would cast shadows
                f_uv = _lace_uv(s_pos, _LACE_TILE_M)
                white = np.ones((len(s_pos), 4), np.float32)
                for k in used:
                    mat_k = mat_froth if k == used[-1] else _with_albedo(materials, images_png, mat_froth, f"WaterFroth{k}_{spec.name}", _froth_rgba(laces[k]))
                    mb_fr = MeshBuilder(f"WaterFroth{k}_1to1", mat_k)
                    q_p, q_n, q_u, q_i, q_c = _compact_indexed_mesh(f_pos, s_nrm, f_uv, white, s_tri[cls_t == k])
                    mb_fr.add_chunk(q_p, q_n, q_u, q_i, q_c)
                    builders.append(mb_fr)
        # White water in front of the dark recess of an undercut basalt ledge; a clear film gives the sheet its sparkle
        if waterfall is not None:
            # Two layers. Clear water in ropes slides over the wet rock and stays visible between the strands of the white water
            # 3 cm in front of it, which breaks up on the way down: glassy at the lip, half white at the foot.
            f_pos, f_nrm, f_uv, f_idx, f_col = waterfall["curtain"]
            mat_sheet = register_pbr_material(materials, images_png, f"WaterSheet_{spec.name}", w_alb.resize((64, 64)), _waterfall_ripple_normal(), w_mr.resize((64, 64)), normal_scale=1.0, **{**water_kw, "volume_thickness": 0.05})
            mb_sheet = MeshBuilder("WaterfallSheet_1to1", mat_sheet)
            mb_sheet.add_chunk(f_pos - 0.03 * np.asarray(f_nrm, np.float32), f_nrm, f_uv, f_idx, f_col)
            builders.append(mb_sheet)
            fall_cov = (0.16, 0.32, 0.50)
            strands = _waterfall_froth_alphas(fall_cov)
            f_tri = np.asarray(f_idx, np.int64).reshape(-1, 3)
            f_ctr = np.asarray(f_pos, np.float64)[f_tri].mean(axis=1)
            down = (f_pos[:, 1].max() - f_ctr[:, 1]) / max(float(np.ptp(f_pos[:, 1])), 1e-3)
            cls_f = np.digitize(down + 0.16 * _value_noise(f_ctr[:, 0] + f_ctr[:, 2], f_ctr[:, 1], 0.7, 737), (0.22, 0.66))
            mat_fall = _register_froth_material(materials, images_png, f"WaterfallFroth2_{spec.name}", strands[2], 2.0 / 512.0)
            for k in np.unique(cls_f):
                mb_fall = MeshBuilder(f"WaterfallFroth{k}_1to1", mat_fall if k == 2 else _with_albedo(materials, images_png, mat_fall, f"WaterfallFroth{k}_{spec.name}", _froth_rgba(strands[k])))
                q_p, q_n, q_u, q_i, q_c = _compact_indexed_mesh(np.asarray(f_pos), np.asarray(f_nrm), np.asarray(f_uv), np.asarray(f_col), f_tri[cls_f == k])
                mb_fall.add_chunk(q_p, q_n, q_u, q_i, q_c)
                builders.append(mb_fall)
            wet = copy.deepcopy(materials[mat_cliff])
            wet["name"] = "TerrainCliffStone_SplashZone"
            wet["pbrMetallicRoughness"]["roughnessFactor"] = 0.62  # a film of water fills the pores
            materials.append(wet)
            P, N, _, I, C = build_waterfall_cliff_ledge_proto(seed=9600, width_m=max(6.4, 2.4 * fall_meta["width_m"]), drop_m=fall_meta["drop_m"], overhang_m=1.45)
            P, N, U, I, C = _crease_mesh(np.asarray(P, np.float64), I, C, 38.0, 1.8, (0.0, 0.0), _COLUMN_STRETCH)
            P, N = _ledge_transform(P, N, fall_meta)
            mb_ledge = MeshBuilder("WaterfallLedge_1to1", len(materials) - 1)
            mb_ledge.add_chunk(P, N, U, I, C)
            builders.append(mb_ledge)
        builders.append(mb_wat)
        if is_open_sea:
            # Open-sea surround in graded rings that share one image set and differ only in normal scale and roughness.
            # Sheltered mangrove karst lagoon uses calmer estuarine sea state matching the inner lagoon seamlessly!
            sea_wind = 2.8 if spec.name == "mangrove_karst_wetland" else _OCEAN_WIND_MS
            sl_x, sl_z, mss_sub = _synthesize_ocean_waves(wind_ms=sea_wind)
            mss_res = float(np.mean(sl_x * sl_x + sl_z * sl_z))
            r_max = _roughness_from_slope_variance(mss_sub + mss_res)
            nv = np.dstack([-sl_x, sl_z, np.ones_like(sl_x)])  # image rows run +z, glTF +Y tangent is -v
            nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
            crest = np.clip(0.5 + sl_x / (6.0 * max(float(sl_x.std()), 1e-5)), 0.0, 1.0)
            o_nrm = Image.fromarray(((0.5 + 0.5 * nv) * 255.0).round().astype(np.uint8), "RGB")
            o_base = (240.0, 247.0, 252.0) if spec.name == "mangrove_karst_wetland" else (236.0, 243.0, 249.0)
            o_alb = Image.fromarray(np.dstack([o_base[0] + 6.0 * crest, o_base[1] + 5.0 * crest, o_base[2] + 3.0 * crest]).clip(0, 255).round().astype(np.uint8), "RGB")
            o_rgh = np.clip(r_max * 255.0 * (1.0 + 0.12 * (0.5 - crest)), 0.0, 255.0).round().astype(np.uint8)
            o_mr = Image.fromarray(np.dstack([np.full_like(o_rgh, 255), o_rgh, np.zeros_like(o_rgh)]), "RGB")
            ocean_first = _SHARED_WATER_RINGS.get(spec.name, 0)
            mat_ocean = register_pbr_material(materials, images_png, f"OceanRing{ocean_first}_{spec.name}", o_alb, o_nrm, o_mr, normal_scale=1.0, **water_kw)
            sea_clear = copy.deepcopy(materials[mat_ocean])
            sea_tone = _mean_linear_rgb(o_alb)
            half_c = 0.5 * state.extent_m
            r_edges = [half_c * k for k in (1.0, 1.1, 1.25, 1.5, 1.9, 2.5, 3.4, 4.8, 7.0, 11.0)] + [1400.0]
            for ri, (r_in, r_out) in enumerate(zip(r_edges[:-1], r_edges[1:])):
                if ri < ocean_first:
                    # The water of the core runs on: same material and UV scale, mirrored at the edge so that it joins in phase
                    mb_oc = MeshBuilder(f"OceanHorizonRing{ri}_1to1", mat_water)
                    r_p, r_n, _, r_i, r_c = _build_ocean_horizon_ring(water_y_ref, r_in, r_out)
                    uv_m = np.abs(np.mod(r_p[:, [0, 2]] / state.extent_m + 0.5 + 1.0, 2.0) - 1.0)
                    r_c = np.array(r_c, np.float32)
                    r_c[:, :3] = wp_col[:, :3].mean(axis=0)
                    mb_oc.add_chunk(r_p, r_n, uv_m.astype(np.float32), r_i, r_c)
                    builders.append(mb_oc)
                    continue
                # The open sea is opaque: from here on hardly any light returns from the floor, and only an opaque surface can
                # carry the roughness of its waves. It starts almost as smooth as the last clear ring and in the colour of its floor
                if ri > ocean_first:
                    materials.append(None)
                mat_i = mat_ocean if ri == ocean_first else len(materials) - 1
                materials[mat_i] = _ocean_ring_surface(sea_clear, 0.5 * (r_in + r_out) - half_c, mss_res, mss_sub, r_max, opaque=True, calm=min(1.0, 0.07 * (ri - ocean_first + 1) ** 2))
                materials[mat_i]["name"] = f"OceanRing{ri}_{spec.name}"
                r_p, r_n, r_u, r_i, r_c = _build_ocean_horizon_ring(water_y_ref, r_in, r_out)
                off = np.maximum(np.abs(r_p[:, 0]), np.abs(r_p[:, 2])) - r_edges[ocean_first]
                floor_y = np.array([sample_outer_watershed_height(hor_chunk[0], H_hi.shape, state.extent_m, float(x), float(z)) if o < 110.0 else -np.inf for x, z, o in zip(r_p[:, 0], r_p[:, 2], off)])
                r_c = np.array(r_c, np.float32)
                r_c[:, :3] = _water_leaving_albedo(water_y_ref - floor_y + 0.10 * off + 0.002 * off**2, spec.water_attenuation_rgb, spec.water_attenuation_dist, sea_floor_albedo, _PELAGIC_ALBEDO[spec.name]) / sea_tone
                mb_oc = MeshBuilder(f"OceanHorizonRing{ri}_1to1", mat_i)
                mb_oc.add_chunk(r_p, r_n, r_u, r_i, r_c)
                builders.append(mb_oc)

    # 3. Cleaved Polyhedral Rockfall Talus (simulated downhill from steep cliffs & high-energy channels!)
    boulder_protos: list[int] = []
    clutter_xz: list[tuple[float, float, float]] = []  # (x, z, radius) of solid obstacles; radius 0 marks outline points
    if rock_placements and mat_boulder is not None:
        for bi in range(10):
            boulder_protos.append(len(proto_builders))
            mb_bp = MeshBuilder(f"CleavedRockProto_{bi}", mat_boulder)
            mb_bp.add_chunk(*build_cleaved_rock_proto(spec.boulder_mat, 8800 + bi * 31))
            proto_builders.append(mb_bp)
        for ri, rp in enumerate(rock_placements):
            rx_b, ry_b, rz_b = float(rp["pos"][0]), float(rp["pos"][1]), float(rp["pos"][2])
            dy_b = sample_grid_barycentric(H_hi, state.extent_m, rx_b, rz_b)[0] - sample_height_yup(state.height_m, state.extent_m, rx_b, rz_b)
            instanced_nodes.append((boulder_protos[ri % 10], [rx_b, ry_b + dy_b, rz_b], rp["rot"], rp["scale"]))
            r_b = float(np.max(rp["scale"]))
            if r_b > 0.35:
                # The eye-level cameras weigh boulders by their size (the prototypes reach 1.2 scale units from the centre)
                clutter_xz += [(rx_b, rz_b, 1.2 * r_b if r_b >= 0.70 else 0.0)]
                clutter_xz += [(rx_b + 0.8 * r_b * math.cos(a), rz_b + 0.8 * r_b * math.sin(a), 0.0) for a in np.arange(8) * (math.pi / 4.0)]

    # 3a. Hero outcrops: bedrock that breaks through its slope in irregular masses (borrows the cliff material)
    if spec.name in _OUTCROPS and mat_cliff is not None:
        kind, n_out, slope_min, scl_rng, reach_m, per_mass = _OUTCROPS[spec.name]
        cl_mean = _mean_linear_rgb(cl_alb)
        snowy = state.season == "winter" or spec.name == "alpine_cirque"
        tile_o = cliff_tile_m if kind != "crag" else 2.4
        out_protos: list[tuple[int, np.ndarray]] = []
        for vi in range(4):
            s_v = 9100 + 37 * vi
            if kind == "columns":
                P, _, _, I, C = build_columnar_basalt_cluster_proto(s_v, n_cols=11)
                ch = _crease_mesh(np.asarray(P, np.float64), I, C, 30.0, 1.8, (0.23 * vi, 0.41 * vi), _COLUMN_STRETCH)
            elif kind == "buttress":
                ch = _fractured_outcrop(build_sandstone_buttress_proto(s_v), s_v, tile_m=tile_o, bed_m=0.42, n_cuts=7, cut_q=(0.90, 0.985), levels=2 if spec.name == "red_rock_desert" else 1)
            else:
                ch = _fractured_outcrop(build_alpine_crag_proto(s_v, snow_dust=0.55 if snowy else 0.08), s_v, tile_m=tile_o, joint_tilt_deg=20.0, n_cuts=9, levels=1 if spec.name == "yosemite_valley" else 2, cut_q=(0.86, 0.97))
            if kind == "buttress":
                ch[4][:, :3] *= 1.22  # the terrain faces carry a vertex tone of ~0.95, the prototype ~0.75
            if snowy:
                # Drifts bury the whalebacks of the fjord up to their shoulders; the cirque keeps only its ledges white
                ch = _dust_snow(ch, cl_mean, 0.96 if spec.name == "arctic_tundra_fjord" else 0.9, s_v, (0.40, 0.68) if spec.name == "arctic_tundra_fjord" else (0.62, 0.84))
            out_protos.append((len(proto_builders), ch[0]))
            mb_o = MeshBuilder(f"HeroOutcrop_{kind}_{vi}", mat_cliff)
            mb_o.add_chunk(*ch)
            proto_builders.append(mb_o)
        w_out = _smoothstep(slope_min - 1.0, slope_min + 8.0, state.slope_deg) * (state.slope_deg >= slope_min) * (state.water_mask < 0.35)
        gc_x, gc_z = np.meshgrid(np.linspace(-0.5, 0.5, state.height_m.shape[1]) * state.extent_m, np.linspace(-0.5, 0.5, state.height_m.shape[0]) * state.extent_m)
        if spec.name in ("red_rock_desert", "volcanic_basalt_field"):
            # Rock faces stand out where the light rakes them: favour walls that face the rig's sun
            sun_o = [float(c) for c in WORLD_LIGHTS[spec.light_preset].sun_dir.split(",")]
            gz_o, gx_o = np.gradient(ndimage.gaussian_filter(state.height_m.astype(np.float64), 1.5 / dx), dx)
            face = -(gx_o * sun_o[0] + gz_o * sun_o[2]) / np.maximum(np.hypot(gx_o, gz_o) * math.hypot(sun_o[0], sun_o[2]), 1e-6)
            w_out = w_out * (0.35 + 1.65 * np.clip(face, 0.0, 1.0))
        keep_off = [np.array([(ind.x, ind.z, 0.7 + ind.dbh_m) for ind in state.individuals if ind.is_canopy], np.float64).reshape(-1, 3)]
        if len(fall_xyz):
            # The gorge walls beside the fall come first; the sheet itself stays clear
            d_f = cKDTree(fall_xyz[:, [0, 2]]).query(np.column_stack([gc_x.ravel(), gc_z.ravel()]))[0].reshape(gc_x.shape)
            w_out = w_out * (1.0 + 14.0 * np.exp(-((d_f / 7.0) ** 2)))
            keep_off.append(np.column_stack([fall_xyz[:, [0, 2]], np.full(len(fall_xyz), 0.5 * max(6.4, 2.4 * fall_meta["width_m"]))]))
        rng_o = np.random.default_rng(_stable_seed(spec.name, 9973) + 41)
        keep_xzr = np.concatenate(keep_off)
        gz_f, gx_f = np.gradient(ndimage.gaussian_filter(H_hi.astype(np.float64), 1.2 / (state.extent_m / (H_hi.shape[1] - 1))), state.extent_m / (H_hi.shape[1] - 1))
        lean = {"columns": 0.30, "buttress": 0.22, "crag": 0.75}[kind]
        blocks = boulder_protos if boulder_protos and spec.boulder_mat != "glacial_blue_ice_2k" else [pi for pi, _ in out_protos]
        block_size = 1.0 if blocks is boulder_protos else 0.30  # an outcrop prototype is ~4.6 m wide, a boulder ~1.5 m
        for ox, oz, o_yaw, o_s, _ in _outcrop_masses(state.height_m, state.extent_m, w_out, n_out, rng_o, per_mass=per_mass, reach_m=reach_m, scale=scl_rng, keep_off=keep_xzr):
            pi_o, P_o = out_protos[int(rng_o.integers(4))]
            if spec.name == "coastal_bluff":
                o_s = (o_s[0], 0.62 * o_s[1], o_s[2])
            j_o, i_o = (int(np.clip(round((c / state.extent_m + 0.5) * (n_ax - 1)), 0, n_ax - 1)) for c, n_ax in ((oz, H_hi.shape[0]), (ox, H_hi.shape[1])))
            sx_o, sz_o = float(gx_f[j_o, i_o]), float(gz_f[j_o, i_o])
            quat_o = _lean_quat(o_yaw, sx_o, sz_o, lean)
            oy, crown_o = _root_outcrop(H_hi, state.extent_m, ox, oz, quat_o, o_s, P_o, float(rng_o.uniform(0.06, 0.22)))
            if crown_o < 0.30:
                continue  # drowned in the hill
            instanced_nodes.append((pi_o, [ox, oy, oz], quat_o, list(o_s)))
            r_o = 0.5 * max(float(np.ptp(P_o[:, 0])) * o_s[0], float(np.ptp(P_o[:, 2])) * o_s[2])
            clutter_xz += [(ox, oz, 0.8 * r_o)] + [(ox + 0.8 * r_o * math.cos(a), oz + 0.8 * r_o * math.sin(a), 0.0) for a in np.arange(8) * (math.pi / 4.0)]
            foliage_pts.append((ox, oy + 0.7 * float(P_o[:, 1].max()) * o_s[1], oz, ox, oz))
            # The blocks it has shed lie in a fan below it: many small, few large
            down = math.atan2(-sz_o, -sx_o)
            for _ in range(int(rng_o.integers(5, 11))):
                a_b, d_b = down + float(rng_o.normal(0.0, 0.85)), r_o * float(rng_o.uniform(0.70, 1.55))
                x_b, z_b = ox + d_b * math.cos(a_b), oz + d_b * math.sin(a_b)
                s_b = float(np.clip(0.17 * (1.0 - rng_o.random()) ** (-1.0 / 1.8), 0.17, 0.60 * min(o_s)))
                if max(abs(x_b), abs(z_b)) > 0.47 * state.extent_m or (len(keep_xzr) and bool((np.hypot(keep_xzr[:, 0] - x_b, keep_xzr[:, 1] - z_b) < keep_xzr[:, 2]).any())):
                    continue
                y_b = float(sample_grid_barycentric(H_hi, state.extent_m, x_b, z_b)[0]) - 0.24 * s_b
                instanced_nodes.append((blocks[int(rng_o.integers(len(blocks)))], [x_b, y_b, z_b], _lean_quat(float(rng_o.uniform(0.0, 6.283)), sx_o, sz_o, 0.8), [block_size * s_b * float(rng_o.uniform(0.75, 1.35)) for _ in range(3)]))
    if spec.name == "coastal_bluff" and bark_mats:
        # Drift logs strand along the wrack line, the contour the last storm surge reached
        bk0 = next(iter(bark_mats))
        bark_mean = _mean_linear_rgb(Image.open(bark_cache / bk0 / "basecolor.png"))
        drift: list[int] = []
        for vi in range(3):
            P, N, U, I, C = build_coastal_driftwood_proto(9300 + 19 * vi)
            drift.append(len(proto_builders))
            mb_dl = MeshBuilder(f"HeroDriftwood_{vi}", bark_mats[bk0])
            mb_dl.add_chunk(P, N, U, I, _recolour(C, bark_mean, (0.44, 0.40, 0.345)))
            proto_builders.append(mb_dl)
        gz_w, gx_w = np.gradient(state.height_m, dx)
        lift_w = state.height_m - water_y_ref
        cand_w = np.argwhere((lift_w > 0.15) & (lift_w < 1.1) & (state.slope_deg < 16.0) & (state.water_mask < 0.2))
        rng_w = np.random.default_rng(5150)
        placed_w: list[tuple[float, float]] = []
        for r_w, c_w in cand_w[rng_w.permutation(len(cand_w))]:
            x_w, z_w = (float((q / (n - 1) - 0.5) * state.extent_m) for q, n in ((c_w, state.height_m.shape[1]), (r_w, state.height_m.shape[0])))
            if len(placed_w) >= 20:
                break
            if max(abs(x_w), abs(z_w)) > 0.44 * state.extent_m or any(math.hypot(x_w - a, z_w - b) < 2.6 for a, b in placed_w):
                continue
            s_w = float(rng_w.uniform(0.55, 1.25))
            yaw_w = math.atan2(-float(gx_w[r_w, c_w]), -float(gz_w[r_w, c_w])) + float(rng_w.normal(0.0, 0.35))  # long axis along the contour
            along = np.linspace(-1.8, 1.8, 7) * s_w
            y_w = sample_grid_barycentric_batch(H_hi, state.extent_m, x_w + along * math.cos(yaw_w), z_w - along * math.sin(yaw_w))
            pitch = math.atan(float(np.polyfit(along, y_w, 1)[0]))
            cy, sy, cp, sp = math.cos(0.5 * yaw_w), math.sin(0.5 * yaw_w), math.cos(0.5 * pitch), math.sin(0.5 * pitch)
            instanced_nodes.append((drift[len(placed_w) % 3], [x_w, float(y_w.mean()) - 0.05 * s_w, z_w], [sy * sp, sy * cp, cy * sp, cy * cp], s_w))
            clutter_xz += [(x_w + a * math.cos(yaw_w), z_w - a * math.sin(yaw_w), 0.0) for a in along]
            placed_w.append((x_w, z_w))

    macro_subjects: list[tuple[float, float]] | None = None
    # 3b. Urban Architectural Courtyard Furniture, Limestone Facades, Glass Pavilions & Steel Bollards!
    if spec.name == "urban_street_courtyard":
        for stem_u in ("brushed_stainless_2k", "weathered_brick_2k", "cast_iron_2k"):
            ensure_material_pack(mat_cache, stem_u, res=1024)
        def _reg_arch(stem: str, name: str, metal: float = 0.0, **kw) -> int:
            a = Image.open(mat_cache / f"{stem}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            n = Image.open(mat_cache / f"{stem}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            m = Image.open(mat_cache / f"{stem}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            return register_pbr_material(materials, images_png, name, a, n, m, metallic_factor=metal, normal_scale=0.90, **kw)

        mat_limestone = _reg_arch("ashlar_limestone_2k", "UrbanAshlarLimestone")
        mat_steel     = _reg_arch("brushed_stainless_2k", "UrbanBrushedSteel", metal=1.0, anisotropy_strength=0.65)
        mat_glass     = register_pbr_material(materials, images_png, "UrbanArchGlass", *_clear_glazing_maps(), normal_scale=1.0, ior=1.52, transmission=0.90)
        mat_window    = register_pbr_material(materials, images_png, "UrbanCityWindows", *_tinted_window_maps(), normal_scale=1.0, ior=1.52)
        mat_walk      = _reg_arch(spec.riparian_mat, "UrbanSidewalkConcrete")
        mat_brick     = _reg_arch("weathered_brick_2k", "UrbanFacadeBrick")
        mat_iron      = _reg_arch("cast_iron_2k", "UrbanCastIronBronze", metal=1.0, base_color_factor=[0.34, 0.32, 0.30, 1.0])
        urban_tints: dict[tuple[int, tuple[float, float, float]], int] = {}
        mat_precast   = _tinted_material(materials, mat_walk, (0.54, 0.50, 0.45), urban_tints)
        mat_granite   = _tinted_material(materials, mat_walk, (0.66, 0.66, 0.69), urban_tints)
        mat_paint_w   = mat_walk
        mat_paint_y   = _tinted_material(materials, mat_walk, (1.0, 0.60, 0.07), urban_tints)
        mb_brick   = MeshBuilder("Urban_BrickFacades", mat_brick)
        mb_precast = MeshBuilder("Urban_PrecastFacades", mat_precast)
        mb_iron    = MeshBuilder("Urban_CastIron", mat_iron)
        mb_lime  = MeshBuilder("Urban_Limestone", mat_limestone)
        mb_steel = MeshBuilder("Urban_SteelBollards", mat_steel)
        mb_kerb  = MeshBuilder("Urban_Kerbstones", mat_granite)
        mb_gully = MeshBuilder("Urban_GullyShaft", _tinted_material(materials, mat_walk, (0.02, 0.02, 0.022), urban_tints))
        mb_glass = MeshBuilder("Urban_GlassFacades", mat_glass)

        y_sw = 0.16  # raised sidewalk elevation
        # Ashlar limestone courtyard seating walls + modern colonnade facades flanking both sides of the boulevard
        for side in (-1.0, 1.0):
            for z_bench in (-12.5, -5.5, 5.5, 12.5):
                _add_box_yup(mb_lime, side * 13.8, y_sw - 0.04, z_bench, 0.72, 0.56, 3.6, uv_tile_m=1.8)
                clutter_xz += [(side * 13.8, z_bench + dz_b, 0.0) for dz_b in (-1.6, -0.8, 0.0, 0.8, 1.6)]
            # Brushed stainless street bollards lining the sidewalk curb every 5.2 m
            for z_bol in (-18.0, -12.8, -7.6, -2.8, 2.8, 7.6, 12.8, 18.0):
                _add_box_yup(mb_steel, side * 8.55, y_sw - 0.04, z_bol, 0.16, 0.96, 0.16, uv_tile_m=0.8)
                clutter_xz.append((side * 8.55, z_bol, 0.0))
            mb_front, tile_front = (mb_lime, 2.2) if side < 0.0 else (mb_brick, 1.35)
            # Flanking dressed limestone & curtain-wall glass pavilion storefronts at |x| = 20.8 m
            for z_col in (-19.0, -11.5, -4.0, 4.0, 11.5, 19.0):
                _add_box_yup(mb_front, side * 20.6, y_sw - 0.05, z_col, 1.2, 6.4, 1.4, uv_tile_m=tile_front)
                _add_box_yup(mb_lime, side * 20.6, y_sw - 0.05, z_col, 1.36, 0.55, 1.56, uv_tile_m=2.2)
                _add_box_yup(mb_front, side * 19.86, y_sw + 0.45, z_col, 0.28, 6.1, 0.72, uv_tile_m=tile_front)  # pilaster
                _add_box_yup(mb_lime, side * 19.84, y_sw + 4.98, z_col, 0.44, 0.30, 0.92, uv_tile_m=1.8)  # capital
            _add_box_yup(mb_front, side * 20.6, y_sw + 5.6, 0.0, 1.6, 1.1, 41.0, uv_tile_m=tile_front)
            for k_m in range(66):
                _add_box_yup(mb_lime, side * 19.66, y_sw + 6.44, (k_m - 32.5) * 0.62, 0.34, 0.18, 0.18, uv_tile_m=1.2)  # modillions
            _add_box_yup(mb_front, side * 20.75, y_sw + 6.84, 0.0, 0.40, 0.62, 41.0, uv_tile_m=tile_front)  # parapet and its cap
            _add_box_yup(mb_lime, side * 20.75, y_sw + 7.44, 0.0, 0.58, 0.12, 41.2, uv_tile_m=1.8)
            _add_box_yup(mb_lime, side * 20.6, y_sw + 6.62, 0.0, 2.50, 0.22, 41.3, uv_tile_m=2.4)  # coping
            _add_box_yup(mb_iron, side * 19.72, y_sw + 5.45, 0.0, 0.10, 0.62, 40.2, uv_tile_m=1.4)  # sign band
            # 5 m deep daylit interior: back wall, party walls and roof slab (glass needs a room behind it to look through)
            _add_box_yup(mb_brick, side * 26.2, y_sw - 0.35, 0.0, 0.8, 6.7, 41.0, uv_tile_m=1.35)
            for z_party in (-20.1, 20.1):
                _add_box_yup(mb_lime, side * 23.6, y_sw - 0.35, z_party, 4.4, 6.7, 0.8, uv_tile_m=2.4)
            _add_box_yup(mb_lime, side * 23.7, y_sw + 6.35, 0.0, 5.8, 0.35, 41.0, uv_tile_m=2.4)
            for z_win in (-15.25, -7.75, 0.0, 7.75, 15.25):
                _add_box_yup(mb_glass, side * 20.5, y_sw + 0.45, z_win, 0.12, 4.8, 5.8, uv_tile_m=2.0)
                # 3D architectural curtain-wall steel sill, header, horizontal transom & 3 vertical mullions!
                _add_box_yup(mb_iron, side * 20.42, y_sw + 0.42, z_win, 0.18, 0.12, 6.0, uv_tile_m=1.0)
                _add_box_yup(mb_iron, side * 20.42, y_sw + 5.22, z_win, 0.18, 0.12, 6.0, uv_tile_m=1.0)
                _add_box_yup(mb_iron, side * 20.42, y_sw + 3.45, z_win, 0.16, 0.10, 5.9, uv_tile_m=1.0)
                if abs(z_win) in (0.0, 15.25):
                    # Fabric-depth steel awning over the entrance bays, sloping 0.45 m over 1.5 m
                    aw = np.array([[side * 20.36, y_sw + 4.05, z_win - 2.9], [side * 20.36, y_sw + 4.05, z_win + 2.9], [side * 18.86, y_sw + 3.60, z_win + 2.9], [side * 18.86, y_sw + 3.60, z_win - 2.9]])
                    n_aw = np.array([-side * 0.287, 0.958, 0.0])
                    for flip, off in ((1.0, 0.0), (-1.0, -0.035)):
                        t_aw = [0, 1, 2, 0, 2, 3] if side * flip > 0.0 else [0, 2, 1, 0, 3, 2]
                        mb_iron.add_chunk(aw + n_aw * off, np.tile(n_aw * flip, (4, 1)), aw[:, [2, 0]] / 1.2, np.array(t_aw))
                    _add_box_yup(mb_iron, side * 18.86, y_sw + 3.38, z_win, 0.03, 0.24, 5.8, uv_tile_m=1.0)
                for dz_mul in (-1.90, 0.0, 1.90):
                    _add_box_yup(mb_iron, side * 20.42, y_sw + 0.45, z_win + dz_mul, 0.16, 4.85, 0.09, uv_tile_m=1.0)
                # Recessed 3D lobby structural pillar visible through glazing for real architectural interior depth
                _add_box_yup(mb_lime, side * 23.4, y_sw - 0.10, z_win, 0.55, 6.45, 0.55, uv_tile_m=1.8)
            # Granite kerbstones of 1.2-1.8 m with open joints, dropped to 2 cm at the crossing; storm drains stand in the gutter
            z_k = -0.5 * state.extent_m + 0.1
            rng_k = np.random.default_rng(606 + int(side))
            while z_k < 0.5 * state.extent_m - 0.4:
                l_k = min(float(rng_k.uniform(1.2, 1.8)), 0.5 * state.extent_m - z_k)
                drop = _smoothstep(3.6, 2.2, abs(z_k + 0.5 * l_k)) if abs(z_k + 0.5 * l_k) < 3.6 else 0.0
                _add_box_yup(mb_kerb, side * (8.34 + float(rng_k.uniform(-0.004, 0.004))), -0.12, z_k + 0.5 * l_k, 0.44, 0.12 + 0.150 - 0.075 * float(drop), l_k - 0.014, uv_tile_m=0.9)
                z_k += l_k
            for z_dr in (-14.5, -4.9, 5.6, 14.5):
                _add_box_yup(mb_gully, side * 7.80, -0.05, z_dr, 0.50, 0.062 + 0.004, 0.94, uv_tile_m=0.6)
                for dx_f in (-0.255, 0.255):
                    _add_box_yup(mb_iron, side * 7.80 + dx_f, -0.05, z_dr, 0.05, 0.090, 1.02, uv_tile_m=0.4)
                for dz_f in (-0.485, 0.0, 0.485):
                    _add_box_yup(mb_iron, side * 7.80, -0.05, z_dr + dz_f, 0.46, 0.090, 0.05, uv_tile_m=0.4)
                for q in range(16):
                    if q not in (7, 8):
                        _add_box_yup(mb_iron, side * 7.80, -0.05, z_dr + (q - 7.5) * 0.058, 0.46, 0.084, 0.026, uv_tile_m=0.4)
                _add_box_yup(mb_gully, side * 8.117, 0.045, z_dr, 0.012, 0.075, 0.80, uv_tile_m=0.6)  # throat in the kerb face
        mb_win = MeshBuilder("Urban_CityWindows", mat_window)
        mb_walk = MeshBuilder("Urban_CitySidewalks", mat_walk)
        half_u = 0.5 * state.extent_m
        city_lots = _build_city_context([(mb_lime, 2.4), (mb_brick, 1.35), (mb_precast, 3.0)], mb_win, mb_walk, mb_iron, half_u)
        builders.extend([mb_lime, mb_brick, mb_precast, mb_iron, mb_steel, mb_kerb, mb_gully, mb_glass, mb_win, mb_walk])

        # Repeated street furniture is instanced
        def _furniture(name: str, mats: list[int], build) -> list[int]:
            mbs = [MeshBuilder(f"Urban_{name}_{k}", m) for k, m in enumerate(mats)]
            build(*mbs)
            first = len(proto_builders)
            proto_builders.extend(mbs)
            return list(range(first, first + len(mbs)))

        def _stand(ids: list[int], x: float, y: float, z: float, yaw: float, scale: float = 1.0) -> None:
            for i in ids:
                instanced_nodes.append((i, [x, y, z], _yaw_quat(yaw), scale))

        lamp = _furniture("GooseneckLamp", [mat_iron, mat_walk], _build_streetlamp)
        auto = _register_vehicle_materials(materials, images_png, mat_steel)

        def _lit(base: int, name: str, tint: tuple[float, float, float], factor: tuple[float, float, float], strength: float) -> int:
            m = copy.deepcopy(materials[_tinted_material(materials, base, tint, {})])
            materials.pop()
            m["name"], m["emissiveFactor"] = name, list(factor)
            m.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": strength}
            materials.append(m)
            return len(materials) - 1

        # Traffic holds at red while the crossing shows WALK; the two dark lenses only carry the daylight in their coloured glass
        lens = auto["head_light"]
        signal = _furniture("SignalPole", [mat_iron, _lit(lens, "SignalGo", (0.05, 0.55, 0.30), (0.05, 1.0, 0.55), 0.7), _lit(lens, "SignalAmber", (0.85, 0.42, 0.04), (1.0, 0.45, 0.03), 0.9), _lit(lens, "SignalStop", (0.90, 0.05, 0.03), (1.0, 0.06, 0.03), 60.0), _lit(lens, "SignalWalk", (0.9, 0.9, 0.9), (0.92, 0.97, 1.0), 40.0)], _build_signal_pole)
        grate = _furniture("TreeGrate", [mat_iron, mat_granite], _build_tree_grate)
        manhole = _furniture("ManholeCover", [mat_iron], _build_manhole)
        bin_ = _furniture("LitterBin", [mat_iron], lambda m: _add_lathe(m, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.21, 0.0), (0.21, 0.05), (0.25, 0.07), (0.28, 0.80), (0.30, 0.82), (0.30, 0.88), (0.20, 0.98), (0.12, 0.99), (0.12, 0.90), (0.0, 0.90)], sides=18))
        can = _furniture("SteelReceptacle", [mat_steel, mat_iron], lambda m, f: (
            _add_lathe(m, (0.0, 0.0, 0.0), [(0.0, 0.03), (0.27, 0.03), (0.29, 0.06), (0.29, 0.86), (0.27, 0.90)], sides=22),
            _add_lathe(f, (0.0, 0.0, 0.0), [(0.30, 0.10), (0.305, 0.12), (0.305, 0.16), (0.30, 0.18)], sides=22), _add_lathe(f, (0.0, 0.0, 0.0), [(0.30, 0.78), (0.31, 0.80), (0.31, 0.88), (0.25, 0.97), (0.13, 1.00), (0.13, 0.94), (0.0, 0.93)], sides=22)))
        hydrant = _furniture("Hydrant", [mat_iron], lambda m: (
            _add_lathe(m, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.17, 0.0), (0.17, 0.04), (0.11, 0.06), (0.10, 0.50), (0.135, 0.52), (0.135, 0.56), (0.11, 0.60), (0.07, 0.70), (0.03, 0.72), (0.03, 0.77), (0.0, 0.77)]),
            _add_tube(m, np.array([[-0.19, 0.40, 0.0], [0.19, 0.40, 0.0]]), 0.055), _add_tube(m, np.array([[0.0, 0.40, 0.0], [0.0, 0.40, 0.20]]), 0.07)))
        z_lamps = [8.3 + 14.0 * k for k in range(10) if 8.3 + 14.0 * k < half_u + 116.0]
        for side in (-1.0, 1.0):
            for sgn in (-1.0, 1.0):
                for z_l in z_lamps:
                    _stand(lamp, side * 8.95, y_sw - 0.01, sgn * z_l, math.pi if side > 0.0 else 0.0)
                    if z_l < half_u:
                        clutter_xz.append((side * 8.95, sgn * z_l, 0.0))
                # Signals look up their own approach; pedestrian heads look across the road
                _stand(signal, side * 8.75, y_sw - 0.01, sgn * 3.6, 0.0 if sgn > 0.0 else math.pi)
                clutter_xz.append((side * 8.75, sgn * 3.6, 0.0))
            _stand(bin_, side * 12.6, y_sw - 0.01, side * 3.1, 0.0)
            _stand(bin_, side * 12.7, y_sw - 0.01, -side * 14.9, 0.0)
            for z_b in (-19.6, -4.6, 6.4, 18.9):
                _stand(can, side * 9.55, y_sw - 0.01, side * z_b, 0.0)
                clutter_xz.append((side * 9.55, side * z_b, 0.0))
        _stand(hydrant, -9.0, y_sw - 0.01, 14.6, 0.5 * math.pi)
        _stand(hydrant, 9.0, y_sw - 0.01, -15.4, -0.5 * math.pi)
        # Kerbside parking, traffic side to traffic side. The first six stand in the detailed core, the rest line the avenue
        for k, (style, paint, spots) in enumerate((
            ("sedan", (0.075, 0.080, 0.088), ((1.0, 8.6), (-1.0, 43.0), (1.0, -58.0))),    # metallic charcoal
            ("suv", (0.018, 0.034, 0.085), ((1.0, 15.0), (1.0, -34.0), (-1.0, 66.0))),     # deep navy
            ("van", (0.70, 0.70, 0.68), ((1.0, -11.6), (-1.0, -47.0), (1.0, 72.0))),       # matte white delivery van
            ("sedan", (0.40, 0.415, 0.43), ((-1.0, -8.4), (1.0, 34.0), (-1.0, 58.0))),     # silver grey
            ("suv", (0.085, 0.125, 0.105), ((-1.0, -14.9), (-1.0, 36.0), (1.0, -66.0))),   # slate green
            ("sedan", (0.66, 0.645, 0.60), ((-1.0, 10.8), (-1.0, -32.0), (1.0, 50.0))),    # pearl white
        )):
            chunks = _dressed_vehicle(style, paint, 9500 + 7 * k)
            car = []
            for part, ch in chunks.items():
                car.append(len(proto_builders))
                mb_v = MeshBuilder(f"Vehicle_{k}_{part}", auto[part])
                mb_v.add_chunk(*ch)
                proto_builders.append(mb_v)
            for side, z_v in spots:
                y_v = min(float(sample_grid_barycentric(H_hi, state.extent_m, side * 6.2 + a, z_v + b)[0]) for a in (-0.8, 0.8) for b in (-1.4, 1.4)) if abs(z_v) < half_u else 0.0
                _stand(car, side * 6.2 + 0.05 * math.sin(3.0 * z_v), y_v, z_v, math.pi + 0.012 * math.sin(z_v) if side > 0.0 else 0.012 * math.sin(z_v))
                if abs(z_v) < half_u:
                    clutter_xz += [(side * 6.2, z_v + b, 1.0) for b in (-1.3, 1.3)]
                    clutter_xz += [(side * 6.2 + a, z_v + b, 0.0) for a in (-0.95, 0.95) for b in (-2.3, -1.15, 0.0, 1.15, 2.3)]
        # Lit, stocked shops behind the glazing
        warm = _lit(mat_walk, "UrbanCeilingPanel", (0.95, 0.90, 0.80), (1.0, 0.73, 0.44), 80.0)
        mat_wood = _tinted_material(materials, mat_walk, (0.46, 0.26, 0.13), urban_tints)
        panel = _furniture("CeilingPanel", [warm, mat_iron], lambda m, f: (
            m.add_chunk(np.array([[-0.32, 0.0, -1.2], [0.32, 0.0, -1.2], [0.32, 0.0, 1.2], [-0.32, 0.0, 1.2]]), np.tile([0.0, -1.0, 0.0], (4, 1)), np.array([[0.0, 0.0], [0.4, 0.0], [0.4, 1.5], [0.0, 1.5]]), np.array([0, 1, 2, 0, 2, 3])),
            _add_box_yup(f, 0.0, 0.012, 0.0, 0.70, 0.07, 2.46, uv_tile_m=0.8), [_add_tube(f, np.array([[0.0, 0.08, z], [0.0, 1.0, z], [0.0, 1.9, z]]), 0.008, sides=5) for z in (-0.9, 0.9)]))
        # Pendant globes at head height and a light box over the shelves: the parts of the lighting a passer-by sees
        glow = _lit(mat_walk, "UrbanShopLamp", (0.95, 0.90, 0.80), (1.0, 0.70, 0.40), 45.0)
        pendant = _furniture("ShopPendant", [glow, mat_iron], lambda m, f: (
            _add_lathe(m, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.09, 0.025), (0.13, 0.09), (0.12, 0.17), (0.06, 0.23)], sides=16),
            _add_lathe(f, (0.0, 0.0, 0.0), [(0.07, 0.22), (0.06, 0.27), (0.0, 0.29)], sides=12), _add_tube(f, np.array([[0.0, 0.28, 0.0], [0.0, 1.8, 0.0], [0.0, 3.55, 0.0]]), 0.006, sides=5)))
        lightbox = _furniture("ShopLightBox", [glow, mat_iron], lambda m, f: (_add_box_yup(m, -0.06, 3.12, 0.0, 0.10, 0.42, 5.2, uv_tile_m=1.0), _add_box_yup(f, -0.02, 3.06, 0.0, 0.10, 0.54, 5.32, uv_tile_m=1.0)))
        shops = [_furniture(f"ShopBay{k}", [mat_wood, mat_walk], lambda m, g, k=k: _build_shop_bay(m, g, 640 + k)) for k in range(3)]
        cafe = _furniture("CafeSet", [mat_iron, mat_limestone, _tinted_material(materials, mat_walk, (0.60, 0.085, 0.06), urban_tints)], _build_cafe_set)
        cafe_pale = _furniture("CafeSetPale", [mat_iron, mat_limestone, _tinted_material(materials, mat_walk, (1.5, 1.42, 1.22), urban_tints)], _build_cafe_set)
        rng_u = np.random.default_rng(733)
        for side in (-1.0, 1.0):
            for k, z_win in enumerate((-15.25, -7.75, 0.0, 7.75, 15.25)):
                _stand(shops[(k + (side > 0.0)) % 3], side * 25.78, y_sw, z_win, 0.0 if side > 0.0 else math.pi)
                _stand(lightbox, side * 25.78, y_sw, z_win, 0.0 if side > 0.0 else math.pi)
                for z_c in (-1.9, 0.0, 1.9):
                    _stand(pendant, side * 21.7, y_sw + 2.55, z_win + z_c, 0.0)
                for x_c, z_c in ((21.9, -1.5), (21.9, 1.5), (24.6, -1.5), (24.6, 1.5)):
                    _stand(panel, side * x_c, y_sw + 4.25, z_win + z_c, 0.0)
            for k, z_c in enumerate((-9.6, -6.6, 6.4, 9.5, 16.6) if side > 0.0 else (-16.4, -9.2, -6.2, 7.0, 9.9)):
                x_c = side * (17.0 + 0.35 * float(rng_u.uniform(-1.0, 1.0)))
                _stand(cafe if side > 0.0 else cafe_pale, x_c, sample_grid_barycentric(H_hi, state.extent_m, x_c, z_c)[0], z_c, float(rng_u.uniform(0.0, 6.28)))
                clutter_xz += [(x_c + 0.9 * math.cos(a), z_c + 0.9 * math.sin(a), 0.0) for a in np.arange(6) * (math.pi / 3.0)] + [(x_c, z_c, 0.0)]
        # Street life: blade signs, cloth awnings, roof plant and pavement tables. All borrow existing image sets
        walk_mean = _mean_linear_rgb(Image.open(mat_cache / f"{spec.riparian_mat}_albedo.png"))
        props = build_urban_storefront_props_proto(seed=9700)

        def _prop(key: str, mat: int) -> list[int]:
            return _furniture(f"Street_{key}", [mat], lambda m: m.add_chunk(*props[key]))

        def _paints(key: str, rgbs: tuple[tuple[float, float, float], ...]) -> list[list[int]]:
            ids = [_prop(key, _tinted_material(materials, mat_walk, tuple(round(float(c / m), 3) for c, m in zip(rgb, walk_mean)), urban_tints)) for rgb in rgbs]
            for i in ids[1:]:
                proto_builders[i[0]].geometry_of = proto_builders[ids[0][0]]
            return ids

        forest, burgundy, navy, charcoal = (0.030, 0.085, 0.050), (0.150, 0.022, 0.030), (0.024, 0.042, 0.110), (0.050, 0.051, 0.055)
        awnings = _paints("awning_canopy", (forest, burgundy, navy, charcoal))
        panels = _paints("signage_panel", (navy, (0.42, 0.36, 0.26), forest, burgundy, charcoal))
        sign_frame, table, chair = (_prop(k, auto["tire"]) for k in ("signage_frame", "cafe_table", "cafe_chair"))
        hvac, vent = _prop("rooftop_hvac", mat_steel), _prop("vent_stack", mat_steel)
        planter = _prop("planter_box", mat_walk)
        planters: list[tuple[float, float, float, float]] = []  # x, soil level, z, yaw

        def _stand_scaled(ids: list[int], x: float, y: float, z: float, yaw: float, scale: list[float]) -> None:
            instanced_nodes.extend((i, [x, y, z], _yaw_quat(yaw), scale) for i in ids)

        def _plant_trough(x: float, z: float, yaw: float) -> None:
            y = sample_grid_barycentric(H_hi, state.extent_m, x, z)[0]
            _stand(planter, x, y - 0.01, z, yaw)
            planters.append((x, y + 0.51, z, yaw))
            clutter_xz.extend((x + a * math.cos(yaw), z - a * math.sin(yaw), 0.0) for a in (-0.5, 0.0, 0.5))

        rng_s = np.random.default_rng(9701)
        for side in (-1.0, 1.0):
            out_yaw = -side * 0.5 * math.pi  # the props project along +z; facades look towards the street
            for k, z_s in enumerate((-19.0, -11.5, -4.0, 4.0, 11.5, 19.0)):
                _stand(sign_frame + panels[(k + (side > 0.0) * 2) % 5], side * 20.0, y_sw + 2.95, z_s, out_yaw)
            for k, z_s in enumerate((-7.75, 7.75)):
                _stand_scaled(awnings[2 * (side > 0.0) + k], side * 20.36, y_sw + 3.30, z_s, out_yaw, [1.6, 1.15, 1.30])
            for z_h, x_h in ((-13.5, 24.2), (-1.0, 23.4), (11.5, 24.6)):
                _stand(hvac, side * x_h, y_sw + 6.69, z_h, 0.5 * math.pi, 1.25)
                for dx_v, dz_v in ((-1.3, 2.3), (0.9, 3.1)):
                    _stand(vent, side * (x_h + dx_v), y_sw + 6.69, z_h + dz_v, 0.0, float(rng_s.uniform(0.9, 1.4)))
            for z_s in (-11.5, 11.5):
                _plant_trough(side * 19.3, z_s, 0.5 * math.pi)
        for k, (x_f, z_f, w_f, y_r, x_r, d_r, sd) in enumerate(city_lots):
            out_yaw = -sd * 0.5 * math.pi
            _stand(sign_frame + panels[k % 5], x_f - sd * 0.17, 2.85, z_f + 0.36 * w_f, out_yaw)
            _stand_scaled(awnings[int(rng_s.integers(4))], x_f - sd * 0.06, 2.72, z_f - 0.18 * w_f, out_yaw, [min(1.6, 0.13 * w_f), 1.0, 1.2])
            for _ in range(2):
                _stand(hvac, x_r + float(rng_s.uniform(-0.3, 0.3)) * d_r, y_r, z_f + float(rng_s.uniform(-0.3, 0.3)) * w_f, 0.5 * math.pi * int(rng_s.integers(2)), float(rng_s.uniform(1.1, 1.6)))
                _stand(vent, x_r + float(rng_s.uniform(-0.4, 0.4)) * d_r, y_r, z_f + float(rng_s.uniform(-0.4, 0.4)) * w_f, 0.0, float(rng_s.uniform(1.0, 1.7)))
        # The pavilion on +x shades its own pavement until late in the day, so most tables stand on the other side
        taken = [(float(c[0]), float(c[1])) for c in clutter_xz] + [(ind.x, ind.z) for ind in state.individuals]
        taken += [(sd * 12.6, sd * 3.1) for sd in (-1.0, 1.0)] + [(sd * 12.7, -sd * 14.9) for sd in (-1.0, 1.0)]
        for side, n_t in ((-1.0, 4), (1.0, 2)):
            for x_t, z_t in _cafe_spots(np.array(taken), side=side, z_max=21.0, n=n_t):
                yaw = float(rng_s.uniform(-0.35, 0.35))
                at = lambda a, b: (x_t + a * math.cos(yaw) + b * math.sin(yaw), z_t - a * math.sin(yaw) + b * math.cos(yaw))
                y_t = sample_grid_barycentric(H_hi, state.extent_m, x_t, z_t)[0]
                _stand(table, x_t, y_t, z_t, yaw)
                for b, turn in ((0.66, 0.0), (-0.66, math.pi)):  # a chair looks along -z, its back is behind it
                    xc, zc = at(0.05 * b, b)
                    _stand(chair, xc, y_t, zc, yaw + turn + float(rng_s.uniform(-0.3, 0.3)))
                    clutter_xz.append((xc, zc, 0.0))
                clutter_xz.append((x_t, z_t, 0.0))
                xp, zp = at(-1.15 * side, 0.0)
                _plant_trough(xp, zp, yaw + 0.5 * math.pi)
        # The sun comes from +x and +z: trees shade the kerb on +x, and a car on -x shades the gutter beside and behind it. In
        # front of its nose, leaves, kerb and wheel all lie in raking light: subjects for the ground macro
        macro_subjects = [(-x_m, z_v + dz_m) for z_v in (10.8, -8.4, -14.9) for x_m, dz_m in ((7.35, 1.9), (7.35, 2.5), (6.9, 2.5), (5.4, 1.7))]
        # Autumn leaves blown into the gutters, against the tree grates and around the seating walls
        litter = _furniture("GutterLitter", [mat_walk] * 4, lambda *mbs: [m.add_chunk(P, N, U, I, _recolour(C * np.array([1.12, 0.92, 0.66, 1.0], np.float32), walk_mean, gain=0.62)) for m, (P, N, U, C, I) in zip(mbs, build_3d_fallen_leaf_carpet_variants(4, seed=866, n_leaves_per_patch=24))])
        grates_xz = [(ind.x, ind.z) for ind in state.individuals if ind.is_canopy and ind.alive]
        spots_l = [(s * (7.78 - abs(float(rng_u.normal(0.0, 0.16)))), float(rng_u.uniform(-22.5, 22.5))) for s in (-1.0, 1.0) for _ in range(64)]
        spots_l += [(x + float(rng_u.normal(0.0, 1.2)), z + float(rng_u.normal(0.0, 1.2))) for x, z in grates_xz for _ in range(9)]
        spots_l += [(s * (13.8 + float(rng_u.choice([-0.6, 0.6]))), z + float(rng_u.normal(0.0, 1.0))) for s in (-1.0, 1.0) for z in (-12.5, -5.5, 5.5, 12.5) for _ in range(5)]
        for q, (x_l, z_l) in enumerate(spots_l):
            if max(abs(x_l), abs(z_l)) < 0.48 * state.extent_m:
                _stand([litter[q % 4]], x_l, sample_grid_barycentric(H_hi, state.extent_m, x_l, z_l)[0] + 0.004, z_l, float(rng_u.uniform(0.0, 6.28)), float(rng_u.uniform(0.45, 0.95)))
        for ind in state.individuals:
            if ind.is_canopy and ind.alive:
                _stand(grate, ind.x, sample_grid_barycentric(H_hi, state.extent_m, ind.x, ind.z)[0] + 0.006, ind.z, 0.0)
        for x_m, z_m, sc_m in ((-3.7, 8.4, 1.0), (3.3, -7.2, 1.0), (4.6, 13.5, 0.62), (-2.2, -15.8, 1.0), (-5.9, -4.4, 0.62), (2.1, 19.6, 1.0), (10.9, 2.2, 0.62), (-11.4, -8.1, 0.62), (-3.4, 34.0, 1.0), (3.5, -41.0, 1.0)):
            y_m = sample_grid_barycentric(H_hi, state.extent_m, x_m, z_m)[0] if abs(z_m) < half_u else 0.0
            _stand(manhole, x_m, y_m + 0.002, z_m, 0.7 * x_m, sc_m)
        for x_p, z_p in ((-6.9, 3.9), (6.7, -11.8), (11.8, 9.6), (-12.2, 3.0)):
            _add_box_yup(mb_iron, x_p, sample_grid_barycentric(H_hi, state.extent_m, x_p, z_p)[0] - 0.02, z_p, 0.62, 0.027, 0.42, uv_tile_m=0.32)
        # Lane markings run on past the detailed core, worn into 2-5 m lengths
        mb_pw, mb_py = MeshBuilder("Urban_LanePaintWhite", mat_paint_w), MeshBuilder("Urban_LanePaintYellow", mat_paint_y)
        rng_p = np.random.default_rng(515)
        for sgn in (-1.0, 1.0):
            for x_s, w_s, mb_s in ((-0.264, 0.24, mb_py), (0.264, 0.24, mb_py), (-7.45, 0.26, mb_pw), (7.45, 0.26, mb_pw)):
                z_s = half_u + 0.1
                while z_s < half_u + 110.0:
                    ln_s = float(rng_p.uniform(2.0, 5.0))
                    _add_box_yup(mb_s, x_s, -0.04, sgn * (z_s + 0.5 * ln_s), w_s, 0.048, ln_s, uv_tile_m=2.4)
                    z_s += ln_s + float(rng_p.choice([0.0, 0.06, 0.35]))
        builders.extend([mb_pw, mb_py])

    # 4. Build Shared Tree Bough Prototypes ONLY for active non-dropped species!
    proto_base_idx: dict[str, int] = {}
    if any(sp in active_trees for sp in ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder")):
        mat_pine_geom = plant_mats.get("pine_needle_cuticle", 0)
        mb_p6 = [MeshBuilder(f"PineBough_{k}", mat_pine_geom) for k in range(6)]
        mb_c3 = [MeshBuilder(f"CedarBough_{k}", atlas_mats.get("cedar", mat_pine_geom)) for k in range(3)]
        mb_o3 = [MeshBuilder(f"OakBough_{k}", atlas_mats.get("oak", mat_pine_geom)) for k in range(3)]
        mb_a3 = [MeshBuilder(f"AlderBough_{k}", atlas_mats.get("alder", mat_pine_geom)) for k in range(3)]
        build_botanical_bough_prototypes(
            mb_p6, mb_c3, mb_o3, mb_a3, _sim_to_yup, compute_smooth_normals,
            crown_density=1.15, pine_mode="geometric", snow_frost=(0.82 if is_winter else 0.0),
        )
        for key, sp_name, mbl in (
            ("pine", "ponderosa_pine", mb_p6),
            ("cedar", "incense_cedar", mb_c3),
            ("oak", "black_oak", mb_o3),
            ("alder", "white_alder", mb_a3),
        ):
            if sp_name not in active_trees:
                continue
            if is_winter and sp_name in _DECIDUOUS_SET:
                continue
            proto_base_idx[key] = len(proto_builders)
            proto_builders.extend(mbl)

    active_tree_atlas_tags = {
        TREE_MATERIAL_MAP[sp][1]
        for sp in active_trees
        if (not is_winter or sp not in _DECIDUOUS_SET)
    }
    for tag in ("redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove"):
        if tag in active_tree_atlas_tags and tag in atlas_mats:
            proto_base_idx[tag] = len(proto_builders)
            tag_frost = 0.80 if (is_winter and tag == "redwood") else 0.0
            for pi, (P, N, U, I, C) in enumerate(build_global_bough_prototypes(tag, _sim_to_yup, compute_smooth_normals, snow_frost=tag_frost)):
                mb_g = MeshBuilder(f"Bough_{tag}_{pi}", atlas_mats[tag])
                mb_g.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_g)

    # 5. Per-Individual Ecologically Coupled 3D Trees, Snags & Fallen Nurse Logs!
    #    ZERO floating snow-pillow boulder plates; winter conifers receive real elastic snow_load_kg_m2 sag
    #    plus direct upward-normal snow frosting baked onto evergreen foliage bough vertices!
    wood_builders: dict[str, MeshBuilder] = {bk: MeshBuilder(f"AllWood_{bk}", bark_mats[bk]) for bk in bark_keys}
    extra_fol_builders: dict[str, MeshBuilder] = {}

    if is_winter:
        # Clone frosted winter variants for evergreen bough prototypes (upward N.y > 0.42 dusted with snow)
        def _frost_bough_proto(mb_src: MeshBuilder) -> MeshBuilder:
            mb_dst = MeshBuilder(mb_src.name + "_WinterFrost", mb_src.mat_idx)
            fin = mb_src.finalize()
            if fin is None:
                return mb_dst
            P, N, U, C, I = fin
            Cw = C.copy()
            frost = np.clip((N[:, 1] - 0.50) / 0.42, 0.0, 1.0) ** 1.3
            sn_c = np.array([0.80, 0.84, 0.90], np.float32)
            Cw[:, :3] = Cw[:, :3] * (1.0 - 0.28 * frost[:, None]) + sn_c * (0.28 * frost[:, None])
            mb_dst.add_chunk(P, N, U, I, Cw)
            return mb_dst
        for fk in ("pine", "cedar", "redwood"):
            if fk in proto_base_idx:
                b0 = proto_base_idx[fk]
                cnt = 6 if fk == "pine" else 3
                for k_i in range(cnt):
                    proto_builders[b0 + k_i] = _frost_bough_proto(proto_builders[b0 + k_i])

    # One material per tint over the same bough meshes: a crown takes one of them
    tint_cache: dict[tuple[int, tuple[float, float, float]], int] = {}

    def _tinted_proto(i: int, tint: tuple[float, float, float]) -> int:
        src = proto_builders[i]
        mb_t = MeshBuilder(f"{src.name}_T", _tinted_material(materials, src.mat_idx, tint, tint_cache))
        mb_t.geometry_of = src
        proto_builders.append(mb_t)
        return len(proto_builders) - 1

    tinted_boughs = {
        fk: [[_tinted_proto(b0 + k, tint) for k in range(6 if fk == "pine" else 3)] for tint in _FOLIAGE_TINTS]
        for fk, b0 in proto_base_idx.items()
    }

    # Rank living canopy trees: scale displaced trunk budget for dense forests (>= 140 trees)
    _hero_rank = [
        (ind.dbh_m - 0.008 * math.hypot(ind.x, ind.z), idx_i)
        for idx_i, ind in enumerate(state.individuals)
        if ind.is_canopy and ind.alive and ind.species not in SUPPORTED_BOTANICAL_PLANTS
    ]
    _hero_rank.sort(key=lambda t: t[0], reverse=True)
    _n_hero_cap = 8 if len(_hero_rank) >= 140 else (9 if len(_hero_rank) >= 100 else 16)
    _n_mid_cap = 18 if len(_hero_rank) >= 140 else (22 if len(_hero_rank) >= 100 else 40)
    _hero_tree_ids = {idx_i for _, idx_i in _hero_rank[:_n_hero_cap]}
    _mid_disp_ids = {idx_i for _, idx_i in _hero_rank[_n_hero_cap : _n_hero_cap + _n_mid_cap]}

    living_tall_trees: list[PlantIndividual] = []
    nurse_log_xz: list[tuple[float, float]] = []  # points along the fallen logs, for the litter banked against them
    built_canopy_trees: list[tuple] = []
    gy_h, gx_h = np.gradient(H_hi, state.extent_m / max(H_hi.shape[1] - 1, 1), state.extent_m / max(H_hi.shape[0] - 1, 1))
    for _ind_idx, ind in enumerate(state.individuals):
        if not ind.is_canopy:
            continue
        yg_bary, _ = sample_grid_barycentric(H_hi, state.extent_m, ind.x, ind.z)
        if not ind.alive:
            if ind.is_nurse_log:
                ix_l = int(np.clip((ind.x / state.extent_m + 0.5) * (H_hi.shape[1] - 1), 0, H_hi.shape[1] - 1))
                iz_l = int(np.clip((ind.z / state.extent_m + 0.5) * (H_hi.shape[0] - 1), 0, H_hi.shape[0] - 1))
                # Physical windthrow + downslope fall direction (NEVER random uniform yaw!)
                fall_x = float(ind.local_wind_xz[0]) - float(gx_h[iz_l, ix_l]) * 0.65
                fall_z = float(ind.local_wind_xz[1]) - float(gy_h[iz_l, ix_l]) * 0.65
                yaw_fall = math.atan2(fall_z, fall_x) if math.hypot(fall_x, fall_z) > 1e-4 else float(rng.uniform(0.0, 6.28))
                bk_dead = TREE_MATERIAL_MAP.get(ind.species, ("ponderosa_pine", "none"))[0]
                mb_dead = wood_builders.get(bk_dead, next(iter(wood_builders.values())))
                log_len = min(9.5, ind.height_m * 0.58)
                mb_dead.add_chunk(*_build_nurse_log_mesh(ind.x, ind.z, H_hi, state.extent_m, log_len, max(0.18, ind.dbh_m * 0.55), yaw_fall))
                clutter_xz += [(ind.x + math.cos(yaw_fall) * s, ind.z + math.sin(yaw_fall) * s, 0.0) for s in np.arange(-0.5 * log_len, 0.5 * log_len + 0.2, 0.4)]
                nurse_log_xz += [(ind.x + math.cos(yaw_fall) * s, ind.z + math.sin(yaw_fall) * s) for s in np.arange(-0.5 * log_len, 0.5 * log_len + 0.1, 0.25)]
            else:
                tr_snag = build_species_tree(
                    "dead_standing_snag", height_m=max(3.5, ind.height_m * 0.78), dbh_m=ind.dbh_m,
                    seed=ind.seed, origin_yup=(ind.x, yg_bary - 0.14, ind.z),
                    bark_height_map=bark_height_maps.get("ponderosa_pine"),
                    bark_fissure_mm=float(BARK_PRESETS["ponderosa_pine"]["fissure_mm"]),
                    hero_detail=False,
                    y_ground=yg_bary,
                )
                wood_builders[tr_snag.bark_key].add_chunk(tr_snag.wood_pos, tr_snag.wood_nrm, tr_snag.wood_uv, tr_snag.wood_idx, tr_snag.wood_col)
            continue

        # Canopy non-woody tall species (Saguaro Cactus, Banana Plant) -> build full unique biophysical plant!
        if ind.species in SUPPORTED_BOTANICAL_PLANTS:
            pm = build_botanical_plant(ind.species, scale=max(0.45, ind.height_m / (4.6 if ind.species == "saguaro_cactus" else 3.2)), seed=ind.seed)
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            ca, sa = math.cos(yaw), math.sin(yaw)
            for mkey, P, N, U, C, I in pm.parts:
                if len(I) == 0:
                    continue
                Pr = np.empty_like(P); Nr = np.empty_like(N)
                Pr[:, 0] = P[:, 0] * ca - P[:, 2] * sa + ind.x
                Pr[:, 1] = P[:, 1] + yg_bary
                Pr[:, 2] = P[:, 0] * sa + P[:, 2] * ca + ind.z
                Nr[:, 0] = N[:, 0] * ca - N[:, 2] * sa
                Nr[:, 1] = N[:, 1]
                Nr[:, 2] = N[:, 0] * sa + N[:, 2] * ca
                if mkey not in extra_fol_builders:
                    extra_fol_builders[mkey] = MeshBuilder(f"CanopyPlant_{mkey}", plant_mats[mkey])
                extra_fol_builders[mkey].add_chunk(Pr, Nr, U, I, C)
            continue

        # Living Hallé-Oldeman Tree coupled directly to simulated local wind, phototropic light gap, moisture stress, bark displacement & winter snow load!
        living_tall_trees.append(ind)
        ix_t = int(np.clip((ind.x / state.extent_m + 0.5) * (state.slope_deg.shape[1] - 1), 0, state.slope_deg.shape[1] - 1))
        iz_t = int(np.clip((ind.z / state.extent_m + 0.5) * (state.slope_deg.shape[0] - 1), 0, state.slope_deg.shape[0] - 1))
        sl_loc = min(float(state.slope_deg[iz_t, ix_t]), 34.0)
        y_root_sink = 0.22 + 0.68 * ind.dbh_m * math.tan(math.radians(sl_loc))
        snow_kg = 18.0 if (is_winter and ind.species in ("ponderosa_pine", "incense_cedar", "coast_redwood")) else 0.0
        bk_t = TREE_MATERIAL_MAP[ind.species][0]
        b_fiss = float(BARK_PRESETS.get(bk_t, {}).get("fissure_mm", 0.0))
        moist_at_tree = float(state.soil_moisture_eff[iz_t, ix_t])
        in_mid_box = (abs(ind.x) < 36.0) and (abs(ind.z) < 36.0) and (_ind_idx in _mid_disp_ids)
        is_hero_t = _ind_idx in _hero_tree_ids
        tr = build_species_tree(
            ind.species, height_m=ind.height_m, dbh_m=ind.dbh_m, seed=ind.seed,
            origin_yup=(ind.x, yg_bary - y_root_sink, ind.z),
            wind_vector_yup=(ind.local_wind_xz[0], 0.0, ind.local_wind_xz[1]),
            phototropic_gap_yup=(ind.phototropic_gap_xz[0], 0.0, ind.phototropic_gap_xz[1]),
            moisture_stress=ind.moisture_stress,
            snow_load_kg_m2=snow_kg,
            bark_height_map=(bark_height_maps.get(bk_t) if (is_hero_t or in_mid_box) else None),
            bark_fissure_mm=b_fiss,
            hero_detail=is_hero_t,
            char_h_m=float(ind.char_h_m),
            soil_moisture=moist_at_tree,
            y_ground=yg_bary,
        )
        wood = (tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, tr.wood_col)
        if tr.boughs and not (is_winter and ind.species in _DECIDUOUS_SET) and not is_hero_t and math.hypot(ind.x, ind.z) > 18.0:
            wood = _without_twigs(wood, 0.026)
        wood_builders[tr.bark_key].add_chunk(*wood)
        if tr.fol_pos is not None and len(tr.fol_idx) > 0:
            fk = tr.foliage_key
            if fk not in extra_fol_builders:
                extra_fol_builders[fk] = MeshBuilder(f"Tree3DFol_{fk}", plant_mats[fk])
            fol_col = np.array(tr.fol_col, np.float32)
            fol_col[:, :3] *= np.asarray(_FOLIAGE_TINTS[ind.seed % len(_FOLIAGE_TINTS)], np.float32)
            extra_fol_builders[fk].add_chunk(tr.fol_pos, tr.fol_nrm, tr.fol_uv, tr.fol_idx, fol_col)
        built_canopy_trees.append((ind, tr))

    # Apply antisymmetric serpentine power-diagram Crown Shyness before emitting instanced boughs!
    shy_in = [
        (tr, ind.x, ind.z, ind.y_ground, ind.height_m, max(1.4, ind.height_m * 0.30))
        for ind, tr in built_canopy_trees
    ]
    apply_biophysical_crown_shyness_to_trees(shy_in, gap_pad_m=0.45)

    for ind, tr in built_canopy_trees:
        if tr.boughs and tr.foliage_key in proto_base_idx:
            # 100% winter deciduous leaf drop (ZERO green summer leaves floating on bare winter trees!)
            if is_winter and ind.species in ("black_oak", "white_alder", "quaking_aspen", "weeping_willow", "japanese_red_maple"):
                continue
            boughs_i = tinted_boughs[tr.foliage_key][ind.seed % len(_FOLIAGE_TINTS)]
            n_mod = 6 if tr.foliage_key == "pine" else 3
            bough_boost = 1.0 if tr.foliage_key == "pine" else 0.96
            for loc_i, pos, rot, scl in tr.boughs:
                instanced_nodes.append((boughs_i[loc_i % n_mod], pos, rot, scl * bough_boost))
                foliage_pts.append((float(pos[0]), float(pos[1]), float(pos[2]), float(ind.x), float(ind.z)))

    # 5b. Seamless Background Forest Perimeter + Outer Forested Ridgeline Belt (zero naked distant hills!)
    _bg_species_map = {
        "yosemite_valley":          ("ponderosa_pine",),
        "pnw_temperate_rainforest": ("coast_redwood", "incense_cedar"),
        "tropical_rainforest":      ("black_oak", "white_alder"),
        "alluvial_meander":         ("white_alder", "black_oak"),
        "coastal_bluff":            ("ponderosa_pine", "black_oak"),
        "alpine_cirque":            ("ponderosa_pine",),
        "savanna_steppe":           ("savanna_acacia",),
        "mangrove_karst_wetland":   ("red_mangrove",),
    }
    bg_tree_xzh: list[tuple[float, float, float]] = []
    if spec.name in _bg_species_map and (not is_winter or spec.name in ("alpine_cirque", "yosemite_valley")):
        bg_cands = [
            sp_b for sp_b in _bg_species_map[spec.name]
            if sp_b in active_trees and TREE_MATERIAL_MAP[sp_b][1] in proto_base_idx
            and TREE_MATERIAL_MAP[sp_b][0] in bark_mats
        ]
        if bg_cands:
            def _rot_vec_by_quat(V: np.ndarray, q_xyzw: list[float]) -> np.ndarray:
                qx, qy, qz, qw = float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])
                uv = np.cross(np.array([qx, qy, qz], np.float32)[None, :], V)
                uuv = np.cross(np.array([qx, qy, qz], np.float32)[None, :], uv)
                return (V + 2.0 * (qw * uv + uuv)).astype(np.float32)

            P_hor = hor_chunk[0]
            half_core = 0.5 * state.extent_m

            def _sample_outer_y(px: float, pz: float) -> float:
                # The ring's inner radius is smaller than the core's half diagonal, so some trees stand on core corners
                if max(abs(px), abs(pz)) <= half_core:
                    return sample_grid_barycentric(H_hi, state.extent_m, px, pz)[0]
                y_o = sample_outer_watershed_height(P_hor, H_hi.shape, state.extent_m, px, pz)
                return y_o + (float(_outer_relief(np.array([px]), np.array([pz]), np.array([y_o]), half_core, spec.name, hor_ocean_y)[0]) if rough_hills else 0.0)

            # Prototypes of the background forest. Conifer stands mix habits (`_CROWN_FORMS`) and ages; every second one is a young
            # tree clothed to the ground, which closes the view under the old crowns
            bg_protos: list[tuple[int, int, list[int], str, list]] = []  # wood near and far, tinted far crowns, foliage key, near boughs
            bg_heights: list[float] = []
            mat_far_pine: int | None = None
            all_conifer = all(sp_b in _CROWN_FORMS for sp_b in bg_cands)
            n_forms = 8 if all_conifer and len(bg_cands) > 1 else 4
            for bi in range(n_forms):
                sp_b = bg_cands[bi // 2 % len(bg_cands)] if all_conifer else bg_cands[bi % len(bg_cands)]
                bk_b, fk_b = TREE_MATERIAL_MAP[sp_b]
                b0_idx = proto_base_idx[fk_b]
                is_dark_backer = (bi % 2 == 1)
                if sp_b in ("ponderosa_pine", "incense_cedar", "coast_redwood"):
                    if is_dark_backer and spec.name in ("yosemite_valley", "pnw_temperate_rainforest"):
                        bh_m = float(rng.uniform(6.5, 12.5))
                        bdbh = 0.034 * bh_m
                    else:
                        bh_m = float(rng.uniform(14.0, 20.0)) if is_dark_backer else float(rng.uniform(15.0, 22.0))
                        bdbh = 0.60 if not is_dark_backer else 0.56
                else:
                    bh_m = float(rng.uniform(8.5, 13.5))
                    bdbh = 0.44
                tr_b = build_species_tree(sp_b, height_m=bh_m, dbh_m=bdbh, seed=9400 + bi * 71, origin_yup=(0.0, -0.35, 0.0), lod_bg=True)
                idx_w = len(proto_builders)
                mb_bw = MeshBuilder(f"BgTreeWood_{bi}", bark_mats[bk_b])
                mb_bw.add_chunk(tr_b.wood_pos, tr_b.wood_nrm, tr_b.wood_uv, tr_b.wood_idx, tr_b.wood_col)
                proto_builders.append(mb_bw)

                # Far conifers have a crown of their own on a plain stem; those near the core keep the wood and boughs of the real tree
                far_boughs, far_depth = tr_b.boughs, None
                idx_far = idx_w
                if sp_b in _CROWN_FORMS:
                    young = is_dark_backer and spec.name in ("yosemite_valley", "pnw_temperate_rainforest")
                    form = _CROWN_FORMS[sp_b][1 if young else (0, 2, 3, 0)[bi // 2 % 4]]
                    far_boughs, far_depth = _conifer_crown(form, bh_m, 7100 + bi)
                    idx_far = len(proto_builders)
                    mb_fw = MeshBuilder(f"BgTreeWoodFar_{bi}", bark_mats[bk_b])
                    mb_fw.add_chunk(*_conifer_stem(bh_m, bdbh, 7100 + bi, form.base))
                    proto_builders.append(mb_fw)

                mat_bf = atlas_mats[fk_b] if fk_b in atlas_mats else proto_builders[b0_idx].mat_idx
                if fk_b == "pine":
                    if mat_far_pine is None:
                        # A single needle lets light through, a whole crown does not: blades that stand for fascicles are opaque
                        mat_far_pine = len(materials)
                        materials.append({**copy.deepcopy(materials[proto_builders[b0_idx].mat_idx]), "name": "ConiferCrown_far"})
                    mb_bf = MeshBuilder(f"BgTreeCrown_{bi}", mat_far_pine)
                    mb_bf.add_chunk(*_needle_tuft_crown(far_boughs, bh_m, np.random.default_rng(7300 + bi), 0.62 if is_winter else 0.0, far_depth))
                    proto_builders.append(mb_bf)
                    idx_f = len(proto_builders) - 1
                    bg_protos.append((idx_w, idx_far, [idx_f] + [_tinted_proto(idx_f, t) for t in _FOLIAGE_TINTS[1:]], fk_b, tr_b.boughs))
                    bg_heights.append(bh_m)
                    continue
                mb_bf = MeshBuilder(f"BgTreeCrown_{bi}", mat_bf)
                c_pts, c_nrm, c_uv, c_col, c_idx = [], [], [], [], []
                v_off_bg = 0
                # Build lean LOD-1 leaf-quad subsets directly from the real 3D phyllotactic bough prototypes!
                # Because each atlas quadrant now holds ONE leaf (or shootlet/frond), sampling real 3D leaf
                # geometry at 1.4x-1.75x distant scale preserves authentic scale, UVs & 3D normals (ZERO 0.7m giant leaves!).
                lod_protos: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
                n_leaf_tgt = 13 if sp_b in _CROWN_FORMS else 16
                lod_gain = 1.55 if fk_b in ("redwood", "cedar", "acacia") else 1.92
                for pi_b in range(3):
                    fin = proto_builders[b0_idx + pi_b].finalize()
                    if fin is None:
                        continue
                    Pp, Np, Up, Cp, _ = fin
                    # `build_3d_phyllotactic_bough` writes woody twigs (bark swatch u<0.045, v>0.95) followed by 7-vert leaves.
                    is_twig = (Up[:, 0] < 0.045) & (Up[:, 1] > 0.950)
                    twig_v = int(np.argmax(~is_twig)) if bool((~is_twig).any()) else len(Pp)
                    if len(Pp) > twig_v and (len(Pp) - twig_v) % 7 == 0:
                        n_l = (len(Pp) - twig_v) // 7
                        step_l = max(1, n_l // n_leaf_tgt)
                        sel = np.arange(0, n_l, step_l, dtype=np.int64)[:n_leaf_tgt]
                        offs = twig_v + sel * 7
                        base_v = Pp[offs]
                        tip_v = Pp[offs + 6]
                        ctr_v = 0.5 * (base_v + tip_v)
                        hl_v = 0.5 * (Pp[offs + 1] + Pp[offs + 4]) - ctr_v
                        hr_v = 0.5 * (Pp[offs + 2] + Pp[offs + 5]) - ctr_v
                        ax_v = (tip_v - base_v) * lod_gain
                        hl_g, hr_g = hl_v * lod_gain, hr_v * lod_gain
                        lp = np.stack([base_v + hl_g, base_v + hr_g, base_v + ax_v + hl_g, base_v + ax_v + hr_g], axis=1).reshape(-1, 3).astype(np.float32)
                        ln = np.stack([Np[offs + 1], Np[offs + 2], Np[offs + 4], Np[offs + 5]], axis=1).reshape(-1, 3).astype(np.float32)
                        u0_l, u1_l = Up[offs + 1, 0], Up[offs + 2, 0]
                        vb_l, vt_l = Up[offs, 1], Up[offs + 6, 1]
                        lu = np.stack([
                            np.stack([u0_l, vb_l], axis=-1),
                            np.stack([u1_l, vb_l], axis=-1),
                            np.stack([u0_l, vt_l], axis=-1),
                            np.stack([u1_l, vt_l], axis=-1),
                        ], axis=1).reshape(-1, 2).astype(np.float32)
                        lc = np.stack([Cp[offs], Cp[offs], Cp[offs + 6], Cp[offs + 6]], axis=1).reshape(-1, 4).astype(np.float32)
                        k_arr = (np.arange(len(sel), dtype=np.uint32) * 4)[:, None]
                        li = (k_arr + np.array([[0, 1, 3, 0, 3, 2]], dtype=np.uint32)).reshape(-1)
                        lod_protos.append((lp, ln, lu, lc, li))

                # A conifer crown is complete; a broad crown gets sparse interior fill without hiding the trunk or thickening acacia!
                stations: list[tuple[int, list[float], list[float], float]] = list(far_boughs)
                if sp_b == "savanna_acacia":
                    # Wide thin flat-topped Serengeti umbrella table (y in 0.78..0.98 H -> bare sculptural V-trunk below!)
                    for wi in range(16):
                        wf = wi / 15.0
                        wy_s = (0.78 + 0.19 * wf) * bh_m
                        az_w = wi * 2.399963 + bi * 0.9
                        r_off = float(rng.uniform(0.14, 0.52)) * bh_m
                        stations.append((wi, [math.cos(az_w) * r_off, wy_s, math.sin(az_w) * r_off], _yaw_quat(az_w), 1.35))
                elif sp_b not in _CROWN_FORMS:
                    y_st0 = 0.44 * bh_m
                    y_st1 = 0.94 * bh_m
                    for wi in range(14):
                        wf = wi / 13.0
                        wy_s = y_st0 + (y_st1 - y_st0) * wf
                        az_w = wi * 2.399963 + bi * 0.9
                        r_off = float(rng.uniform(0.08, 0.45)) * bh_m * (0.45 - 0.18 * wf)
                        stations.append((wi, [math.cos(az_w) * r_off, wy_s, math.sin(az_w) * r_off], _yaw_quat(az_w), 1.25 + 0.30 * (1.0 - wf)))

                by_min = 0.02 * bh_m
                by_span = max(0.96 * bh_m, 1.0)
                if lod_protos:
                    for b_k, (loc_i, pos_b, rot_b, scl_b) in enumerate(stations):
                        lp, ln, lu, lc, li = lod_protos[int(loc_i) % len(lod_protos)]
                        p_c = np.asarray(pos_b, np.float32)
                        h_f = float(np.clip((p_c[1] - by_min) / by_span, 0.0, 1.0))
                        st_scl = float(scl_b) * (1.08 if sp_b in _CROWN_FORMS else 1.18)
                        P_w = _rot_vec_by_quat(lp * st_scl, rot_b) + p_c[None, :]
                        N_w = _rot_vec_by_quat(ln, rot_b)
                        nv = P_w.copy()
                        nv[:, 1] -= 0.42 * bh_m
                        nl = np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-5)
                        n_dome = nv / nl * 0.65 + np.array([[0.0, 0.76, 0.0]], np.float32) * 0.35
                        N_out = N_w * 0.65 + n_dome * 0.35
                        N_out /= np.maximum(np.linalg.norm(N_out, axis=-1, keepdims=True), 1e-5)
                        C_w = lc.copy()
                        if sp_b in _CROWN_FORMS and far_depth is not None and b_k < len(far_depth):
                            shade_b = 1.0 - 0.52 * float(far_depth[b_k]) ** 0.8
                            C_w[:, :3] = np.clip(C_w[:, :3] * shade_b, 0.12, 1.35)
                        else:
                            shade_h = 0.76 + 0.28 * h_f
                            C_w[:, :3] = np.clip(C_w[:, :3] * shade_h, 0.14, 1.35)
                        c_pts.append(P_w)
                        c_nrm.append(N_out.astype(np.float32))
                        c_uv.append(lu)
                        c_col.append(C_w)
                        c_idx.append(li + np.uint32(v_off_bg))
                        v_off_bg += len(lp)
                if c_idx:
                    mb_bf.add_chunk(
                        np.concatenate(c_pts, axis=0), np.concatenate(c_nrm, axis=0),
                        np.concatenate(c_uv, axis=0), np.concatenate(c_idx, axis=0),
                        np.concatenate(c_col, axis=0),
                    )
                idx_f = len(proto_builders)
                proto_builders.append(mb_bf)
                bg_protos.append((idx_w, idx_far, [idx_f] + [_tinted_proto(idx_f, t) for t in _FOLIAGE_TINTS[1:]], fk_b, tr_b.boughs))
                bg_heights.append(bh_m)

            bg_order = np.random.default_rng(7200)  # which prototype stands where
            n_bg_tgt = 320 if spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest") else 140
            # Two concentric background belts: dense inner perimeter (0.49..0.98 L) + outer forested mountain/ridgeline belt (0.98..2.30 L)!
            n_outer_tgt = 240 if spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest", "alluvial_meander") else 110
            bg_bough_budget = 4200  # nodes for trees close enough that a stand-in crown would show
            bg_placed: list[tuple] = []
            for ring_tgt, r_lo_f, r_hi_f, scl_lo, scl_hi in (
                (n_bg_tgt,    0.49, 0.98, 0.95, 1.36),
                (n_outer_tgt, 0.98, 2.30, 1.15, 1.65),
            ):
                r_min_bg = r_lo_f * state.extent_m + 0.5
                r_max_bg = r_hi_f * state.extent_m
                placed_bg = 0
                for _ in range(ring_tgt * 5):
                    if placed_bg >= ring_tgt:
                        break
                    az_bg = float(rng.uniform(0.0, 2.0 * math.pi))
                    rad_bg = math.sqrt(float(rng.uniform(r_min_bg * r_min_bg, r_max_bg * r_max_bg)))
                    bx_p = math.cos(az_bg) * rad_bg
                    bz_p = math.sin(az_bg) * rad_bg
                    by_p = _sample_outer_y(bx_p, bz_p)
                    if is_open_sea and by_p <= water_y_ref + (0.15 if spec.name == "mangrove_karst_wetland" else 1.2):
                        continue
                    # Stands and gaps instead of an even palisade
                    if rng.random() > 0.35 + 0.9 * float(_value_noise(np.array([bx_p]), np.array([bz_p]), 19.0, 909)[0] + 0.45):
                        continue
                    k_bg = int(bg_order.integers(len(bg_protos)))
                    tint_p = int(rng.integers(0, len(_FOLIAGE_TINTS)))
                    rot_bg = _yaw_quat(float(rng.uniform(0.0, 6.283)))
                    scl_bg = float(rng.uniform(scl_lo, scl_hi))
                    # No two neighbours repeat: crowns vary in girth and in how round they are, too
                    girth_bg = [scl_bg * float(rng.uniform(0.84, 1.24)), scl_bg, scl_bg * float(rng.uniform(0.84, 1.24))]
                    bg_placed.append((max(abs(bx_p), abs(bz_p)) - half_core, len(bg_placed), k_bg, tint_p, bx_p, by_p, bz_p, rot_bg, scl_bg, girth_bg))
                    bg_tree_xzh.append((bx_p, bz_p, bg_heights[k_bg] * scl_bg))
                    placed_bg += 1
            # The trees nearest to the core get the wood and boughs of the real tree until the budget is spent
            for off_bg, _, k_bg, tint_p, bx_p, by_p, bz_p, rot_bg, scl_bg, girth_bg in sorted(bg_placed):
                iw_p, iw_far, crowns_p, fk_p, boughs_p = bg_protos[k_bg]
                near_core = off_bg < 24.0 and bg_bough_budget >= len(boughs_p) > 0
                instanced_nodes.append((iw_p if near_core else iw_far, [bx_p, by_p - 0.15, bz_p], rot_bg, scl_bg if near_core else girth_bg))
                if not near_core:
                    instanced_nodes.append((crowns_p[tint_p], [bx_p, by_p - 0.15, bz_p], rot_bg, girth_bg))
                    continue
                bg_bough_budget -= len(boughs_p)
                boughs_t = tinted_boughs[fk_p][tint_p]
                for loc_i, pos_b, rot_b, scl_b in boughs_p:
                    p_w = _rot_vec_by_quat(np.asarray(pos_b, np.float32)[None, :], rot_bg)[0] * scl_bg
                    (ya, yw), (qx, qy, qz, qw) = (rot_bg[1], rot_bg[3]), rot_b
                    q_w = [yw * qx + ya * qz, yw * qy + ya * qw, yw * qz - ya * qx, yw * qw - ya * qy]
                    instanced_nodes.append((boughs_t[loc_i % len(boughs_t)], [bx_p + float(p_w[0]), by_p - 0.15 + float(p_w[1]), bz_p + float(p_w[2])], q_w, scl_b * scl_bg))

    # Optional tropical catenary hanging lianas strung between neighboring rainforest canopy trees!
    if has_active_lianas:
        n_lianas = 0
        for i_t, t_a in enumerate(living_tall_trees):
            if n_lianas >= 16:
                break
            for t_b in living_tall_trees[i_t + 1 :]:
                dist = math.hypot(t_b.x - t_a.x, t_b.z - t_a.z)
                if 4.2 <= dist <= 10.5:
                    mx, mz = 0.5 * (t_a.x + t_b.x), 0.5 * (t_a.z + t_b.z)
                    my = min(t_a.y_ground + t_a.height_m * 0.62, t_b.y_ground + t_b.height_m * 0.62)
                    yaw = math.atan2(t_b.z - t_a.z, t_b.x - t_a.x)
                    lm = build_botanical_plant("hanging_lianas", scale=dist / 3.2, seed=9100 + n_lianas)
                    ca, sa = math.cos(yaw), math.sin(yaw)
                    for mkey, P, N, U, C, I in lm.parts:
                        if len(I) == 0 or mkey not in plant_mats:
                            continue
                        Pr = np.empty_like(P); Nr = np.empty_like(N)
                        Pr[:, 0] = P[:, 0] * ca - P[:, 2] * sa + mx
                        Pr[:, 1] = P[:, 1] + my
                        Pr[:, 2] = P[:, 0] * sa + P[:, 2] * ca + mz
                        Nr[:, 0] = N[:, 0] * ca - N[:, 2] * sa; Nr[:, 1] = N[:, 1]; Nr[:, 2] = N[:, 0] * sa + N[:, 2] * ca
                        if mkey not in extra_fol_builders:
                            extra_fol_builders[mkey] = MeshBuilder(f"Liana_{mkey}", plant_mats[mkey])
                        extra_fol_builders[mkey].add_chunk(Pr, Nr, U, I, C)
                    n_lianas += 1
                    break

    builders.extend(wood_builders.values())
    builders.extend(extra_fol_builders.values())

    # 6. Hardware-Instanced Biophysical Understory Flora (Real-UV 4-variant Ferns, Grass, Fungi, Cacti, Wildflowers!)
    legacy_variants = build_understory_flora_variants(seed=710, n_variants=4) if active_legacy_under else {}
    _legacy_mat_map = {
        "bracken_fern": "fern_frond_cuticle",
        "bunchgrass":   "grass_blade_cuticle",
        "shelf_fungi":  "polypore_conk_pbr",
    }
    under_proto_groups: dict[str, list[list[int]]] = {}  # species -> list of variant proto-index-lists
    under_native_h: dict[str, float] = {}                # exact measured native prototype Y-height (m) for true 1:1 m scaling!

    for sp in active_legacy_under:
        mat_u = plant_mats[_legacy_mat_map[sp]]
        variants_sp = []
        max_y_sp = 0.12
        for vi, (P, N, U, C, I) in enumerate(legacy_variants[sp]):
            p_idx = len(proto_builders)
            max_y_sp = max(max_y_sp, float(P[:, 1].max() - min(0.0, float(P[:, 1].min()))))
            C_use = C
            if is_winter and sp in ("bracken_fern", "bunchgrass"):
                # The dormant texture carries the pigment: keep only the shading of the vertex tint, then dust with rime
                C_use = C.copy()
                lum = C[:, :3].mean(axis=1, keepdims=True)
                rime = np.clip((N[:, 1:2] - 0.55) / 0.35, 0.0, 1.0)
                C_use[:, :3] = lum * (1.0 + 0.55 * rime * np.array([0.90, 1.00, 1.25], np.float32))
            mb_u = MeshBuilder(f"Under_{sp}_{vi}", mat_u)
            mb_u.add_chunk(P, N, U, I, C_use)
            proto_builders.append(mb_u)
            variants_sp.append([p_idx])
        under_native_h[sp] = max_y_sp
        under_proto_groups[sp] = variants_sp

    for sp in active_plants:
        if sp in ("saguaro_cactus", "banana_plant", "hanging_lianas"):
            continue
        variants = []
        max_y_sp = 0.35
        for vi in range(3):
            pm = build_botanical_plant(sp, scale=1.0, seed=5500 + _stable_seed(sp, 400) + vi * 23)
            part_ids = []
            for mkey, P, N, U, C, I in pm.parts:
                if len(I) == 0 or mkey not in plant_mats:
                    continue
                max_y_sp = max(max_y_sp, float(P[:, 1].max()))
                part_ids.append(len(proto_builders))
                mb_p = MeshBuilder(f"PlantProto_{sp}_{vi}_{mkey}", plant_mats[mkey])
                mb_p.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_p)
            variants.append(part_ids)
        under_native_h[sp] = max(0.08, max_y_sp)
        under_proto_groups[sp] = variants

    lilies = [ind for ind in state.individuals if ind.alive and ind.species == "water_lily_pads"]
    lily_pos: dict[int, np.ndarray] = {}
    if lilies:
        W_grid = np.full(state.height_m.shape, -np.inf, np.float32) if water_grid is None else water_grid
        pads = _place_floating_pads(np.array([[i.x, i.z] for i in lilies]), W_grid, H_hi, state.extent_m, seed=6400)
        lily_pos = {id(i): p for i, p in zip(lilies, pads) if np.isfinite(p[0])}
    dropped_lilies = {id(i) for i in lilies} - set(lily_pos)

    for ind in state.individuals:
        if ind.is_canopy or not ind.alive or ind.species not in under_proto_groups or id(ind) in dropped_lilies:
            continue
        if is_winter and ind.species == "wildflower_clusters":
            continue
        vars_list = under_proto_groups[ind.species]
        p_ids = vars_list[ind.seed % len(vars_list)]
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        rot = _yaw_quat(yaw)
        if id(ind) in lily_pos:
            ix_w, y_pos, iz_w = (float(c) for c in lily_pos[id(ind)])
            y_pos += 0.006
        else:
            ix_w, iz_w = ind.x, ind.z
            y_pos = sample_grid_barycentric(H_hi, state.extent_m, ix_w, iz_w)[0] - 0.018
        nat_h = under_native_h.get(ind.species, 0.50)
        if ind.species == "water_lily_pads":
            base_scl = float(rng.uniform(0.95, 1.45))
        elif ind.species in ("bracken_fern", "bunchgrass"):
            # Keep faceted fern & grass clumps natural knee-height (0.38..0.64 m) so ground macro looks crisp & delicate!
            base_scl = float(np.clip(min(ind.height_m, 0.62) / nat_h, 0.30 if is_urban else 0.75, 1.85))
        else:
            # Exact 1:1 m physical height scaling against each prototype's measured native mesh height!
            base_scl = float(np.clip(ind.height_m / nat_h, 0.30 if is_urban else 0.55, 2.4))
        for pid in p_ids:
            instanced_nodes.append((pid, [ix_w, y_pos, iz_w], rot, base_scl))

    if is_urban:
        rng_t = np.random.default_rng(9702)
        fill = [g for sp in ("bunchgrass", "wildflower_clusters", "bracken_fern") for g in ([(sp, v) for v in under_proto_groups[sp]] if sp in under_proto_groups else [])]
        for x_p, y_p, z_p, yaw_p in planters:
            for a in np.linspace(-0.46, 0.46, 5) if fill else ():
                sp, p_ids = fill[int(rng_t.integers(len(fill)))]
                b = float(rng_t.uniform(-0.09, 0.09))
                rot, scl = _yaw_quat(float(rng_t.uniform(0.0, 6.28))), float(rng_t.uniform(0.34, 0.50)) / under_native_h[sp]
                instanced_nodes.extend((pid, [x_p + a * math.cos(yaw_p) + b * math.sin(yaw_p), y_p, z_p - a * math.sin(yaw_p) + b * math.cos(yaw_p)], rot, scl) for pid in p_ids)

    # 6a. Collision-free cameras. The ground cover below keeps off their lenses and is densest where the macro view looks
    can_alive = [ind for ind in state.individuals if ind.is_canopy and ind.alive]
    can_dead = [ind for ind in state.individuals if ind.is_canopy and not ind.alive and not ind.is_nurse_log]
    und_alive = [ind for ind in state.individuals if not ind.is_canopy and ind.alive and ind.species != "water_lily_pads"]
    t_xz = np.array([[ind.x, ind.z] for ind in can_alive], np.float32) if can_alive else np.zeros((0, 2), np.float32)
    t_h = np.array([ind.height_m for ind in can_alive], np.float32) if can_alive else np.zeros((0,), np.float32)
    t_dbh = np.array([ind.dbh_m for ind in can_alive], np.float32) if can_alive else np.zeros((0,), np.float32)
    d_xz = np.array([[ind.x, ind.z] for ind in can_dead], np.float32) if can_dead else np.zeros((0, 2), np.float32)
    u_xz = np.array([[ind.x, ind.z] for ind in und_alive], np.float32) if und_alive else np.zeros((0, 2), np.float32)

    # Leaves of these reach the lens from metres away
    tall_u = np.array([
        (ind.x, ind.z, ind.height_m) for ind in state.individuals
        if ind.alive and ind.species in ("monstera_deliciosa", "elephant_ear", "banana_plant", "california_fan_palm", "blue_agave", "cattail_reeds")
    ], np.float32).reshape(-1, 3)
    t_sp = [ind.species for ind in can_alive]
    title_full = f"{spec.title} ({state.season.title()})" if state.season != "summer" else spec.title
    # Select lighting rig (seasonal override for autumn/winter!)
    light_key = "winter_crisp" if state.season == "winter" else ("autumn_gold" if state.season == "autumn" else spec.light_preset)
    light = WORLD_LIGHTS[light_key]
    light = dataclasses.replace(light, exp_comp=round(light.exp_comp * _EXPOSURE_GAIN.get(spec.name, 1.0), 3))
    def _six_views(understory_xz: np.ndarray) -> list[CameraShot]:
        return compute_biome_six_views(
            state.height_m, state.extent_m,
            water_mask=state.water_mask, water_surface_m=water_grid, tree_xz=t_xz, tree_h=t_h, tree_dbh=t_dbh, understory_xz=understory_xz,
            dead_xz=d_xz, background_trees=np.asarray(bg_tree_xzh, np.float32), clutter_xz=np.asarray(clutter_xz, np.float32),
            foliage_pts=np.asarray(foliage_pts, np.float32), tall_understory=tall_u, shade_boxes=(_URBAN_SHADE if is_urban else None), fall_xyz=(fall_xyz if len(fall_xyz) else None), macro_subjects=(None if macro_subjects is None else np.asarray(macro_subjects, np.float32)),
            sun_dir_yup=tuple(float(c) for c in light.sun_dir.split(",")), tree_species=t_sp, par_ground=state.par_ground, biome_title=title_full, spp_overview=spp_overview, spp_inside=spp_inside,
        )

    raw_cams = _six_views(u_xz)
    # Shift camera & target Y cleanly to match rendered barycentric H_hi surface (micro-relief + root mounds)
    cams = []
    for c in raw_cams:
        dp = sample_grid_barycentric(H_hi, state.extent_m, c.pos_yup[0], c.pos_yup[2])[0] - sample_height_yup(state.height_m, state.extent_m, c.pos_yup[0], c.pos_yup[2])
        dt = sample_grid_barycentric(H_hi, state.extent_m, c.target_yup[0], c.target_yup[2])[0] - sample_height_yup(state.height_m, state.extent_m, c.target_yup[0], c.target_yup[2])
        cams.append(CameraShot(
            c.key, c.label,
            (c.pos_yup[0], c.pos_yup[1] + dp, c.pos_yup[2]),
            (c.target_yup[0], c.target_yup[1] + dt, c.target_yup[2]),
            c.focal_mm, c.spp, c.weather_cmd, c.cloud_cover_override,
        ))


    # 6b. Dense Ecologically Grounded 3D Ground Cover & Micro-Clutter (reuses active PBR materials — zero extra image MB!)
    if not is_urban:
        ny_h, nx_h = state.height_m.shape
        half_e = 0.5 * state.extent_m
        fl_q90 = max(float(np.quantile(state.flow_accum, 0.90)), 1e-4)

        def _grid_idx(px: float, pz: float) -> tuple[int, int]:
            return (
                int(np.clip((pz / state.extent_m + 0.5) * (ny_h - 1), 0, ny_h - 1)),
                int(np.clip((px / state.extent_m + 0.5) * (nx_h - 1), 0, nx_h - 1)),
            )

        def _slope_align_quat(px: float, pz: float, yaw: float) -> list[float]:
            iz, ix = _grid_idx(px, pz)
            # Small terrain-tilt pitch/roll aligned with local gradient
            nx_t, nz_t = -float(gx_h[iz, ix]), -float(gy_h[iz, ix])
            up = np.array([nx_t, 1.0, nz_t], np.float32)
            up /= max(float(np.linalg.norm(up)), 1e-5)
            # Compose yaw first then tilt from +Y to up
            q_y = np.array([0.0, math.sin(0.5 * yaw), 0.0, math.cos(0.5 * yaw)], np.float32)
            dot_u = float(np.clip(up[1], -1.0, 1.0))
            if dot_u > 0.9995:
                return q_y.tolist()
            axis = np.array([up[2], 0.0, -up[0]], np.float32)
            al = float(np.linalg.norm(axis))
            if al < 1e-5:
                return q_y.tolist()
            axis /= al
            ang_t = math.acos(dot_u) * 0.85
            s_t, c_t = math.sin(0.5 * ang_t), math.cos(0.5 * ang_t)
            q_t = np.array([axis[0] * s_t, axis[1] * s_t, axis[2] * s_t, c_t], np.float32)
            # q_t * q_y
            return [
                float(q_t[3] * q_y[0] + q_t[0] * q_y[3] + q_t[1] * q_y[2] - q_t[2] * q_y[1]),
                float(q_t[3] * q_y[1] - q_t[0] * q_y[2] + q_t[1] * q_y[3] + q_t[2] * q_y[0]),
                float(q_t[3] * q_y[2] + q_t[0] * q_y[1] - q_t[1] * q_y[0] + q_t[2] * q_y[3]),
                float(q_t[3] * q_y[3] - q_t[0] * q_y[0] - q_t[1] * q_y[1] - q_t[2] * q_y[2]),
            ]

        # Drift fields. Every layer is a clustered process on its own affinity: nothing is scattered uniformly.
        g_ax, g_az = np.linspace(-half_e, half_e, nx_h), np.linspace(-half_e, half_e, ny_h)
        GXs, GZs = np.meshgrid(g_ax, g_az)

        def _halo(pts: np.ndarray, reach_m: np.ndarray | float) -> np.ndarray:
            """1 at the points, exp(-d / reach) away from them, on the simulation grid."""
            if len(pts) == 0:
                return np.zeros((ny_h, nx_h))
            d, k = cKDTree(pts).query(np.column_stack([GXs.ravel(), GZs.ravel()]))
            r = np.broadcast_to(np.asarray(reach_m, np.float64), (len(pts),))[k]
            return np.exp(-d / r).reshape(ny_h, nx_h)

        snow_s = np.full((ny_h, nx_h), -1.0) if snow_field_hi is None else sample_grid_barycentric_batch(snow_field_hi, state.extent_m, GXs, GZs).reshape(ny_h, nx_h)
        slope_r = np.degrees(np.arctan(np.hypot(*np.gradient(sample_grid_barycentric_batch(H_hi, state.extent_m, GXs, GZs).reshape(ny_h, nx_h).astype(np.float64), g_az[1] - g_az[0], g_ax[1] - g_ax[0]))))
        trunks = np.array([(ind.x, ind.z, ind.dbh_m) for ind in state.individuals if ind.is_canopy and not ind.is_nurse_log], np.float64).reshape(-1, 3)
        rocks = np.array([(rp["pos"][0], rp["pos"][2], float(np.max(rp["scale"]))) for rp in rock_placements], np.float64).reshape(-1, 3)
        rocks = rocks[rocks[:, 2] > 0.35]
        near_trunk, near_rock = _halo(trunks[:, :2], 1.6), _halo(rocks[:, :2], 0.6 + 0.9 * rocks[:, 2])
        rooted = (state.slope_deg <= 28.0) & (slope_r <= 40.0) & (state.water_mask <= 0.20) & (state.soil_depth_m >= 0.06)
        flow_n = np.clip(state.flow_accum / fl_q90, 0.0, 1.5)
        toe = ndimage.gaussian_filter(np.clip((state.slope_deg - 26.0) / 14.0, 0.0, 1.0), 2.2) * np.clip((36.0 - state.slope_deg) / 12.0, 0.0, 1.0)
        toe = toe / max(float(toe.max()), 1e-6)
        wash_edge = np.clip(ndimage.gaussian_filter((flow_n > 0.75).astype(np.float64), 1.4) * 2.0, 0.0, 1.0) * (state.water_mask < 0.35)
        rng_gc = np.random.default_rng(_stable_seed(spec.name, 99991) + 606)
        logs_xz = np.asarray(nurse_log_xz, np.float64).reshape(-1, 2)

        lens_xz = np.array([[c.pos_yup[0], c.pos_yup[2]] for c in cams if c.key.startswith("inside") or c.key == "ground_macro"])

        def _seen(xz: np.ndarray) -> np.ndarray:
            """Level of detail: small litter is invisible from afar, so most of its budget goes within ~15 m of a ground view."""
            d = np.hypot(xz[:, None, 0] - lens_xz[None, :, 0], xz[:, None, 1] - lens_xz[None, :, 1]).min(axis=1)
            return 1.0 + 7.0 * np.exp(-((d / 13.0) ** 2))

        def _collar_points(n: int, spread_m: float) -> np.ndarray:
            """`(x, z)` around root flares (two thirds) and along nurse logs (one third): litter piles up against both."""
            out = []
            n_log = n // 3 if len(logs_xz) else 0
            if len(trunks) and n > n_log:
                w_t = (trunks[:, 2] + 0.1) * _seen(trunks[:, :2])
                k = rng_gc.choice(len(trunks), n - n_log, p=w_t / w_t.sum())
                r = 0.62 * trunks[k, 2] + 0.10 + rng_gc.exponential(spread_m, len(k))
                a = rng_gc.uniform(0.0, 2.0 * math.pi, len(k))
                out.append(trunks[k, :2] + np.column_stack([r * np.cos(a), r * np.sin(a)]))
            if n_log:
                out.append(logs_xz[rng_gc.choice(len(logs_xz), n_log, p=_seen(logs_xz) / _seen(logs_xz).sum())] + rng_gc.normal(0.0, 0.22 + 0.6 * spread_m, (n_log, 2)))
            return np.concatenate(out) if out else np.zeros((0, 2))

        def _lay(protos: list[int], pts: np.ndarray, scl: np.ndarray, sink_m: float, *, max_slope: float, max_water: float, on_snow: bool = False) -> int:
            n = 0
            for (px, pz), sc in zip(pts[:, :2], scl):
                if max(abs(px), abs(pz)) > 0.47 * state.extent_m:
                    continue
                iz, ix = _grid_idx(px, pz)
                if state.slope_deg[iz, ix] > max_slope or state.water_mask[iz, ix] > max_water or (snow_s[iz, ix] > 0.0 and not on_snow):
                    continue
                py = sample_grid_barycentric(H_hi, state.extent_m, px, pz)[0]
                instanced_nodes.append((protos[n % len(protos)], [float(px), py - sink_m * float(sc), float(pz)], _slope_align_quat(px, pz, float(rng_gc.uniform(0.0, 6.283))), float(sc)))
                n += 1
            return n

        # A. Curvature-Adaptive 3-Tier Meadow / Steppe Grass Hierarchy (40cm -> 20cm -> rooted tiller, minimax <= 4 mm!)
        gc_root_errors: list[float] = []
        gc_tier_counts = {"grass_t0": 0, "grass_t1": 0, "grass_t2": 0, "herb_t0": 0, "herb_t1": 0}
        if use_ground_grass_carpet and "grass_blade_cuticle" in plant_mats:
            if spec.name == "savanna_steppe":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (1.24, 0.92, 0.50), (0.16, 0.42), 0.86, 6800
            elif is_winter:
                # Dormant sedge: every blade is cured. This tint cancels the straw hue built into `dry` blades, because
                # the winter texture already has the senesced pigment.
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.64, 0.86, 1.16), (0.10, 0.26), 1.0, 750
            elif spec.name == "arctic_tundra_fjord":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.82, 0.72, 0.48), (0.10, 0.26), 0.72, 1500
            elif spec.name == "yosemite_valley":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (1.02, 0.96, 0.50), (0.12, 0.34), 0.68, 4600
            elif spec.name == "alluvial_meander":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.90, 0.98, 0.54), (0.14, 0.40), 0.30, 5600
            elif spec.name in ("pnw_temperate_rainforest", "tropical_rainforest"):
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.82, 1.00, 0.54), (0.14, 0.36), 0.22, 3400
            elif spec.name == "coastal_bluff":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (1.02, 0.94, 0.54), (0.12, 0.32), 0.58, 2900
            else:
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.96, 0.90, 0.58), (0.12, 0.32), 0.52, 1500

            g_t0, g_t1, g_t2 = build_grass_hierarchy_prototypes(seed=810, tint_rgb=g_tint_gc, height_range=g_h_rng, dry_frac=g_dry_gc)
            g_bases: list[int] = []
            for t_list in (g_t0, g_t1, g_t2):
                g_bases.append(len(proto_builders))
                for gp in t_list:
                    mb_gc = MeshBuilder(gp.name, plant_mats["grass_blade_cuticle"])
                    mb_gc.add_chunk(gp.pos, gp.nrm, gp.uv, gp.idx, gp.col)
                    proto_builders.append(mb_gc)

            # Sward affinity: soil water and light, less under closed crowns; the lee of rocks and moist swales hold more
            open_light = np.clip(state.par_ground, 0.0, 1.0) * np.maximum(0.15, 1.0 - state.canopy_lai / 2.4)
            sward = (0.15 + 0.55 * np.clip(state.soil_moisture_eff, 0.0, 1.0) + 0.75 * open_light + 0.35 * near_rock + 0.30 * np.minimum(flow_n, 1.0)) * (1.0 - 0.6 * near_trunk)
            g_cover = {"savanna_steppe": 0.46, "yosemite_valley": 0.40, "alluvial_meander": 0.52, "coastal_bluff": 0.36, "pnw_temperate_rainforest": 0.32,
                       "tropical_rainforest": 0.32, "arctic_tundra_fjord": 0.26}.get(spec.name, 0.16)
            drifts_g = _GroundDrifts(sward, rooted & (snow_s < (0.10 if is_winter else -0.05)), state.extent_m, rng_gc, n_drifts=int(rng_gc.integers(38, 56)), cover=g_cover)
            pts_g = drifts_g.sample(g_target if drifts_g.count_ok > 40 else 0)
            for (gx_p, gz_p, _), scl_g in zip(pts_g, drifts_g.scales(pts_g[:, 2])):
                emitted = compile_adaptive_ground_placement(
                    [g_t0, g_t1, g_t2], g_bases, float(gx_p), float(gz_p), float(rng_gc.uniform(0.0, 6.283)), float(scl_g),
                    H_hi, state.extent_m, sample_grid_barycentric_batch, rng_gc, max_err_m=0.004,
                )
                for tier_i, p_idx, pos_e, quat_e, scl_e, err_e in emitted:
                    if not _clear_of_lenses(np.array([[pos_e[0], pos_e[2]]]), lens_xz, _GRASS_LENS_CLEAR_M)[0]:
                        continue
                    instanced_nodes.append((p_idx, pos_e, quat_e, scl_e))
                    gc_root_errors.append(err_e)
                    gc_tier_counts[f"grass_t{tier_i}"] += 1

        # A2. Curvature-Adaptive 2-Tier Creeping Woodland Herb Mats (reuses grass_blade_cuticle — zero extra image MB!)
        _herb_targets = {
            "yosemite_valley":          1200,
            "coastal_bluff":            1200,
            "savanna_steppe":           950,
        }
        if use_ground_grass_carpet and "grass_blade_cuticle" in plant_mats and spec.name in _herb_targets and not is_winter:
            hb_tint = (0.76, 0.90, 0.56) if spec.name != "savanna_steppe" else (0.90, 0.92, 0.52)
            h_t0, h_t1 = build_herb_hierarchy_prototypes(seed=850, tint_rgb=hb_tint, height_range=(0.04, 0.14))
            h_bases: list[int] = []
            for t_list in (h_t0, h_t1):
                h_bases.append(len(proto_builders))
                for hp in t_list:
                    mb_hb = MeshBuilder(hp.name, plant_mats["grass_blade_cuticle"])
                    mb_hb.add_chunk(hp.pos, hp.nrm, hp.uv, hp.idx, hp.col)
                    proto_builders.append(mb_hb)
            # Creeping herbs hold the damp, half-shaded ground: swales, crown edges and the foot of rocks
            herb_aff = 0.10 + 0.90 * np.clip(state.soil_moisture_eff, 0.0, 1.0) + 0.30 * np.clip(state.par_ground, 0.0, 1.0) + 0.45 * near_trunk + 0.45 * near_rock
            drifts_h = _GroundDrifts(herb_aff, rooted & (snow_s < -0.05), state.extent_m, rng_gc, n_drifts=40, sigma_m=(0.7, 2.4), patch_m=6.5, cover=0.20)
            pts_h = drifts_h.sample(_herb_targets[spec.name])
            for (hx_p, hz_p, _), scl_hb in zip(pts_h, drifts_h.scales(pts_h[:, 2])):
                emitted_h = compile_adaptive_ground_placement(
                    [h_t0, h_t1], h_bases, float(hx_p), float(hz_p), float(rng_gc.uniform(0.0, 6.283)), float(scl_hb),
                    H_hi, state.extent_m, sample_grid_barycentric_batch, rng_gc, max_err_m=0.004,
                )
                for tier_i, p_idx, pos_e, quat_e, scl_e, err_e in emitted_h:
                    instanced_nodes.append((p_idx, pos_e, quat_e, scl_e))
                    gc_root_errors.append(err_e)
                    gc_tier_counts[f"herb_t{tier_i}"] += 1

        # B. Angular Cleaved 3D Scree Pebbles, Embedded Fieldstones & Kopje Boulders (reuses mat_boulder / boulder_protos)
        if mat_boulder is not None:
            pb_base = len(proto_builders)
            # Ice blocks calve into the fjord; the scree on land is frost-shattered bedrock
            land_ice = spec.boulder_mat == "glacial_blue_ice_2k" and mat_cliff is not None
            for vi, (P, N, U, C, I) in enumerate(build_ground_pebble_cluster_variants(spec.rock_mat if land_ice else spec.boulder_mat, 4, seed=830)):
                mb_pb = MeshBuilder(f"GroundPebbles_{vi}", mat_cliff if land_ice else mat_boulder)
                mb_pb.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_pb)
            # Scree lies where it stops: below faces, in the aprons of boulders, along wash margins,
            rocky = spec.name in ("alpine_cirque", "red_rock_desert", "volcanic_basalt_field", "coastal_bluff", "arctic_tundra_fjord")
            n_peb_tgt = 1900 if rocky else 1000
            # and in a band about a metre wide along the line where rock faces meet the soil, which it hides
            stony = 0.03 + 1.10 * np.maximum(toe, 1.3 * _halo(cliff_toe_xz, 0.9)) + 0.95 * near_rock + 0.70 * wash_edge
            drifts_p = _GroundDrifts(stony ** 1.5, (state.slope_deg <= 36.0) & (state.water_mask <= 0.45), state.extent_m, rng_gc, n_drifts=55, sigma_m=(0.6, 2.2), patch_m=5.0, cover=0.15, stragglers=0.05)
            pts_p = drifts_p.sample(n_peb_tgt)
            _lay([pb_base + k for k in range(4)], pts_p, drifts_p.scales(pts_p[:, 2], 0.45, 2.1), 0.004, max_slope=36.0, max_water=0.45)

            if boulder_protos and not land_ice:
                # Weathered fieldstones, sunk 22 % of their size, in the same trains as the scree: few large, many small
                pts_f = drifts_p.sample(110 if rocky else 60)
                _lay(boulder_protos, pts_f, np.clip(0.20 * (1.0 - rng_gc.random(len(pts_f))) ** (-1.0 / 1.9), 0.20, 1.5), 0.22, max_slope=30.0, max_water=0.12)
                # Savanna: 45 larger cleaved granite kopje boulders (1.2-3.4 m) capping tor silhouettes
                if spec.name == "savanna_steppe":
                    # A tor is one jointed outcrop that fell apart: the blocks lean on each other around a few cores
                    tor = np.clip((state.height_m - (h_min + 0.45 * h_span)) / (0.35 * h_span), 0.0, 1.0)
                    drifts_k = _GroundDrifts(tor, tor > 0.0, state.extent_m, rng_gc, n_drifts=9, sigma_m=(1.0, 2.6), patch_m=9.0, cover=0.30, stragglers=0.04)
                    placed_kp = 0
                    for kx_p, kz_p, vig_k in drifts_k.sample(45 * 60):
                        if placed_kp >= 45:
                            break
                        ky_g, _ = sample_grid_barycentric(H_hi, state.extent_m, kx_p, kz_p)
                        scl_kp = float(np.clip((0.7 + 2.0 * vig_k) * rng_gc.lognormal(0.0, 0.30), 0.6, 3.6))
                        # A boulder only stays where the rock carries it: no drop deeper than its embedment under the rim
                        rim = [sample_grid_barycentric(H_hi, state.extent_m, kx_p + 0.42 * scl_kp * math.cos(a), kz_p + 0.42 * scl_kp * math.sin(a))[0] for a in np.linspace(0.0, 2.0 * math.pi, 9)[:-1]]
                        if min(rim) < ky_g - 0.28 * scl_kp:
                            continue
                        instanced_nodes.append((boulder_protos[placed_kp % len(boulder_protos)], [float(kx_p), ky_g - 0.28 * scl_kp, float(kz_p)], _slope_align_quat(kx_p, kz_p, float(rng_gc.uniform(0.0, 6.283))), scl_kp))
                        placed_kp += 1

        # C. Gnarled 3D Fallen Deadwood & Twigs (reuses active bark_mats, clustered near trees/snags/logs!)
        if len(trunks) and bark_mats:
            dw_mat = next(iter(bark_mats.values()))
            dw_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_fallen_deadwood_variants(4, seed=820)):
                mb_dw = MeshBuilder(f"GroundDeadwood_{vi}", dw_mat)
                mb_dw.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_dw)
            is_forest = spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest", "alluvial_meander")
            pts_d = _collar_points(760 if is_forest else 260, 1.7 if is_forest else 1.2)
            _lay([dw_base + k for k in range(4)], pts_d, np.clip(rng_gc.lognormal(-0.10, 0.34, len(pts_d)), 0.40, 1.9), 0.008, max_slope=28.0, max_water=0.30, on_snow=True)

        # D. 3D Fallen Pine-Needle Duff & Leaf-Litter Micro-Clumps beneath Forest Canopies (0 extra image MB!)
        if len(trunks) and spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest", "alluvial_meander", "coastal_bluff"):
            duff_mat = plant_mats.get("grass_blade_cuticle", mat_terrain)
            if "pine_needle_cuticle" in plant_mats:
                # Shed needles are dead and dry: same images, but no living tissue that would glow green
                materials.append({**copy.deepcopy(materials[plant_mats["pine_needle_cuticle"]]), "name": "ConiferLitter_dry"})
                duff_mat = len(materials) - 1
            nd_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_fallen_needle_duff_variants(4, seed=845)):
                mb_nd = MeshBuilder(f"GroundNeedleDuff_{vi}", duff_mat)
                mb_nd.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_nd)
            # 60 % of the litter forms collars round the trunks and logs, the rest drifts under the crowns that shed it
            under_crown = np.clip(state.canopy_lai / 1.4, 0.0, 1.2) + 0.8 * near_trunk + 0.02
            drifts_l = _GroundDrifts(under_crown, (state.slope_deg <= 26.0) & (state.water_mask <= 0.18), state.extent_m, rng_gc, n_drifts=50, sigma_m=(0.8, 2.6), patch_m=6.0, cover=0.30)
            n_nd_tgt = 1700 if spec.name in ("yosemite_valley", "pnw_temperate_rainforest") else 800
            pts_n = np.concatenate([_collar_points(int(0.6 * n_nd_tgt), 0.55), drifts_l.sample(int(0.4 * n_nd_tgt))[:, :2]])
            _lay([nd_base + k for k in range(4)], pts_n, np.clip(rng_gc.lognormal(0.06, 0.28, len(pts_n)), 0.55, 1.9), 0.001, max_slope=30.0, max_water=0.18, on_snow=False)

        # E. Curled 3D leaves, moss pillows and ferns: thick against roots, logs and damp boulders and where View 6 looks
        mac = next(c for c in cams if c.key == "ground_macro")
        mac_xz = np.array([mac.target_yup[0], mac.target_yup[2]])

        def _off_lens(pts: np.ndarray, clear_m: float) -> np.ndarray:
            return pts[_clear_of_lenses(pts, lens_xz, clear_m)]

        def _around_macro(n: int, spread_m: float) -> np.ndarray:
            return mac_xz + rng_gc.normal(0.0, spread_m, (n, 2))

        if len(trunks) and spec.name in _LEAF_CARPET:
            n_lc, tone_lc = _LEAF_CARPET[spec.name]
            g_mean = _mean_linear_rgb(g_alb)
            lc_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_3d_fallen_leaf_carpet_variants(4, seed=860)):
                mb_lc = MeshBuilder(f"GroundLeafCarpet_{vi}", mat_terrain)
                mb_lc.add_chunk(P, N, U, I, _recolour(C * np.array([*tone_lc, 1.0], np.float32), g_mean, gain=0.55))
                proto_builders.append(mb_lc)
            pts_c = np.concatenate([_collar_points(int(0.56 * n_lc), 0.62), drifts_l.sample(int(0.38 * n_lc))[:, :2], _around_macro(int(0.06 * n_lc), 1.1)])
            _lay([lc_base + k for k in range(4)], pts_c, np.clip(rng_gc.lognormal(0.0, 0.26, len(pts_c)), 0.60, 1.6), 0.002, max_slope=32.0, max_water=0.18)
        if len(trunks) and spec.name in _MOSS_PILLOWS and not is_winter:
            moss_mat, moss_im = (mat_rip, r_alb) if mat_rip is not None else (mat_terrain, g_alb)
            moss_mean = _mean_linear_rgb(moss_im)
            ms_base = len(proto_builders)
            for vi, (P, _, U, C, I) in enumerate(build_3d_moss_cushion_variants(4, seed=870)):
                P, I, C = _subdivide(np.asarray(P, np.float64), I, np.asarray(C, np.float64))
                tuft = _value_noise(P[:, 0], P[:, 2], 0.085, 610 + vi)
                P[:, 1] = 1.5 * P[:, 1] + 0.016 * tuft
                C[:, :3] *= (1.0 + 0.24 * tuft)[:, None]
                Pf, If = P.astype(np.float32), np.asarray(I, np.uint32)
                mb_ms = MeshBuilder(f"GroundBryophyte_{vi}", moss_mat)
                mb_ms.add_chunk(Pf, compute_smooth_normals(Pf, If), Pf[:, [0, 2]] / 0.9 + 0.31 * vi, If, _recolour(C, moss_mean, _MOSS_ALBEDO))
                proto_builders.append(mb_ms)
            n_ms = _MOSS_PILLOWS[spec.name]
            on_rock = rocks[rng_gc.integers(0, len(rocks), n_ms // 5)] if len(rocks) else np.zeros((0, 3))
            a_r = rng_gc.uniform(0.0, 2.0 * math.pi, len(on_rock))
            damp = on_rock[:, :2] + (0.55 * on_rock[:, 2])[:, None] * np.column_stack([np.cos(a_r), np.sin(a_r)])
            pts_s = _off_lens(np.concatenate([_collar_points(n_ms - len(damp) - n_ms // 20, 0.34), damp, _around_macro(n_ms // 20, 1.3)]), 0.9)
            _lay([ms_base + k for k in range(4)], pts_s, np.clip(rng_gc.lognormal(-0.22, 0.42, len(pts_s)), 0.35, 1.7), 0.015, max_slope=36.0, max_water=0.30)
        if spec.name == "pnw_temperate_rainforest" and "bracken_fern" in under_proto_groups:
            pts_f = _off_lens(_collar_points(420, 0.95), 2.4)
            _lay([v[0] for v in under_proto_groups["bracken_fern"]], pts_f, np.clip(rng_gc.lognormal(-0.05, 0.28, len(pts_f)), 0.5, 1.6) * 0.62 / under_native_h["bracken_fern"], 0.02, max_slope=34.0, max_water=0.15)

        groundcover_root_audit = audit_groundcover_root_contacts(gc_root_errors, max_allowed_mm=5.0)
        groundcover_root_audit["tier_counts"] = gc_tier_counts
    else:
        groundcover_root_audit = audit_groundcover_root_contacts([], max_allowed_mm=5.0)
        groundcover_root_audit["tier_counts"] = {}

    # 7. Write Real-Scale 1:1 m World GLB & Capture the 6 Views (Including INSIDE Views!)
    tag = f"{spec.name}_{state.season}" if state.season != "summer" else spec.name
    glb_path = out_dir / f"{tag}_world_1to1.glb"
    glb_info = write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)
    glb_audit = audit_world_glb_integrity(glb_path)

    raw_dir = out_dir / f"raw_{tag}"
    shot_tuples = [
        # Only the close-up has a shallow depth of field; at landscape distances an eye sees everything sharp
        (c.key, c.pos_yup, c.target_yup, c.focal_mm, raw_dir / f"{i:02d}_{c.key}.png", c.spp, c.weather_cmd, c.cloud_cover_override, 2.8 if c.key == "ground_macro" else None, next((g for k, g in _VIEW_GAIN.get(spec.name, {}).items() if c.key.startswith(k)), 1.0))
        for i, c in enumerate(cams)
    ]
    sky_hdr_path = _rig_sky(asset_cache_dir / "skies", light)
    run_world_rt_shots(
        glb_path, light, shot_tuples, width=render_size[0], height=render_size[1],
        env_map_path=sky_hdr_path, env_intensity=SKY_ENV_INTENSITY[light.key],
    )

    sheet_path = save_multiview_sheet(
        [(c.label, shot_tuples[i][4]) for i, c in enumerate(cams)],
        out_dir / f"{tag}_6views_3d.png",
        cols=3, tile_size=(840, 525),
        banner=f"Simulature 1:1m Living Biome - {title_full} | {state.metrics['n_canopy_alive']} Trees, {state.metrics['n_understory']} Plants (Vulkan 1.3 RT)",
    )
    aud = audit_3d_lookdev_render(sheet_path, grid_rc=(2, 3))
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    print(
        f"  [Biome '{tag}'] {time.perf_counter()-t0:.1f}s | {glb_info['effective_tris']:,} tris | "
        f"glb={glb_audit['size_mb']:.2f}MB imgs={glb_audit['images_mb']:.2f}MB "
        f"zero_uv={glb_audit['zero_uv_primitives']} flat={glb_audit['solid_flat_materials']} unused={glb_audit['unused_images']} | "
        f"terr_ok={terr_audit['passed']} glb_ok={glb_audit['passed']} render_ok={aud['passed']} "
        f"(blown={aud['clip_hi_pct']:.2f}% crush={aud['crush_lo_pct']:.2f}%)"
    )
    if terr_audit["flags"]:
        print(f"    [Terrain Audit Flags] {terr_audit['flags']}")
    if glb_audit["flags"]:
        print(f"    [GLB Audit Flags]     {glb_audit['flags']}")
    if aud["flags"]:
        print(f"    [Render Audit Flags]  {aud['flags']}")
    return {
        "glb": glb_path, "sheet": sheet_path, "audit": aud,
        "terrain_audit": terr_audit, "glb_audit": glb_audit, "glb_info": glb_info,
        "groundcover_root_audit": groundcover_root_audit,
        "water_mask_mean": round(float(state.water_mask.mean()), 4),
        "splat_water_mask_mean": round(float(splat["water_mask"].mean()), 4) if not is_urban else 0.0,
        "splat_riparian_mask_mean": round(float(splat["riparian_mask"].mean()), 4) if not is_urban else 0.0,
        "metrics": state.metrics, "cameras": cams,
    }
