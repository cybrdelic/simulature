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

import io
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.climate.weather_fields import synthesize_water_pbr
from simulature.ecology.biome_engine import BiomeSimState, PlantIndividual
from simulature.flora.botanical_atlases import (
    build_global_bough_prototypes,
    make_cactus_and_plant_pbr_maps,
    make_global_tree_atlases,
)
from simulature.flora.botanical_plants import SUPPORTED_BOTANICAL_PLANTS, build_botanical_plant
from simulature.flora.foliage import (
    build_botanical_bough_prototypes,
    build_understory_flora_prototypes,
    make_botanical_foliage_atlases,
)
from simulature.flora.tree_builder import SUPPORTED_TREE_SPECIES, TREE_MATERIAL_MAP, build_species_tree
from simulature.matter import (
    gen_alpine_snow_crust,
    gen_ashlar_limestone,
    gen_asphalt_weathered,
    gen_broadleaf_litter,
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
from simulature.matter.bark import BarkRecipe, generate_bark_pbr
from simulature.terrain.uplift_hydrology import (
    build_terrain_water_mesh,
    load_material_tile_pack,
    synthesize_terrain_splat_pbr,
)
from simulature.validate import audit_3d_lookdev_render
from simulature.world.cameras import CameraShot, compute_biome_six_views, sample_height_yup
from simulature.world.gltf_io import (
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
}


def ensure_material_pack(cache_dir: Path, stem: str, res: int = 1024) -> Path:
    """Ensure a Simulature CUDA material triplet exists in `cache_dir` (synthesizing on GPU once and caching)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if (cache_dir / f"{stem}_albedo.png").is_file() and (cache_dir / f"{stem}_normal.png").is_file():
        return cache_dir
    fn = _MATERIAL_GENERATORS[stem]
    # `architectural.py` generators (`coastal_sand`, `asphalt_weathered`, `concrete_broom`) accept `(out_dir, res=...)`
    fn(cache_dir, res=res)
    return cache_dir


def _build_terrain_mesh_1to1(H_m: np.ndarray, extent_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build real-scale (1:1 m) terrain mesh + seamless distant surround horizon skirt (zero floating slab edges inside!)."""
    ny, nx = H_m.shape
    half = 0.5 * extent_m
    xs = np.linspace(-half, half, nx, dtype=np.float32)
    zs = np.linspace(-half, half, ny, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    P_core = np.stack([X, H_m.astype(np.float32), Z], axis=-1).reshape(-1, 3)
    U_core = np.stack([(X / extent_m) + 0.5, (Z / extent_m) + 0.5], axis=-1).reshape(-1, 2).astype(np.float32)
    C_core = np.ones((len(P_core), 4), dtype=np.float32)
    jj, ii = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    a = jj * nx + ii; b = a + 1; c = (jj + 1) * nx + ii; d = c + 1
    I_core = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)

    # Seamless outer horizon skirt extending 110 m beyond perimeter so eye-level inside views never see floating slab edges!
    h_med = float(np.median(H_m))
    ring_pts = []
    ring_uvs = []
    # Trace perimeter counter-clockwise: top (j=0), right (i=nx-1), bottom (j=ny-1), left (i=0)
    perim_rc = (
        [(0, i) for i in range(nx - 1)]
        + [(j, nx - 1) for j in range(ny - 1)]
        + [(ny - 1, i) for i in range(nx - 1, 0, -1)]
        + [(j, 0) for j in range(ny - 1, 0, -1)]
    )
    M = len(perim_rc)
    p_inner = np.empty((M, 3), np.float32)
    p_outer = np.empty((M, 3), np.float32)
    u_inner = np.empty((M, 2), np.float32)
    u_outer = np.empty((M, 2), np.float32)
    for k, (rj, ri) in enumerate(perim_rc):
        x0 = float(xs[ri]); z0 = float(zs[rj]); y0 = float(H_m[rj, ri])
        rlen = max(math.hypot(x0, z0), 1e-4)
        ux, uz = x0 / rlen, z0 / rlen
        p_inner[k] = [x0, y0, z0]
        # Gently rolling distant foothills/horizon beyond simulated basin
        ang = math.atan2(z0, x0)
        y_far = 0.55 * y0 + 0.45 * h_med + 2.4 * math.sin(ang * 5.0 + 0.6) + 1.4 * math.cos(ang * 9.0 - 0.4)
        p_outer[k] = [x0 + ux * 115.0, y_far, z0 + uz * 115.0]
        u_inner[k] = [ri / max(nx - 1, 1), rj / max(ny - 1, 1)]
        u_outer[k] = [float(np.clip(u_inner[k, 0], 0.02, 0.98)), float(np.clip(u_inner[k, 1], 0.02, 0.98))]

    off = len(P_core)
    P_sk = np.concatenate([p_inner, p_outer], axis=0)
    U_sk = np.concatenate([u_inner, u_outer], axis=0)
    C_sk = np.ones((len(P_sk), 4), np.float32)
    C_sk[M:, :3] = 0.82
    I_sk_l = []
    for k in range(M):
        kn = (k + 1) % M
        a0, b0 = off + k, off + kn
        c0, d0 = off + M + k, off + M + kn
        I_sk_l.extend([a0, b0, c0, b0, d0, c0])
    P = np.concatenate([P_core, P_sk], axis=0)
    U = np.concatenate([U_core, U_sk], axis=0)
    C = np.concatenate([C_core, C_sk], axis=0)
    I = np.concatenate([I_core, np.asarray(I_sk_l, np.uint32)], axis=0)
    N = compute_smooth_normals(P, I)
    return P, N, U, I, C


def _build_weathered_boulder_proto(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a faceted natural angular geological boulder (1 m nominal radius) with triplanar-friendly spherical UVs."""
    rng = np.random.default_rng(seed)
    nu, nv = 22, 14
    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    U_g, V_g = np.meshgrid(us, vs)
    phi = U_g * 2.0 * math.pi
    theta = (V_g * 0.96 + 0.02) * math.pi
    dx = np.sin(theta) * np.cos(phi)
    dy = np.cos(theta)
    dz = np.sin(theta) * np.sin(phi)

    # Cleavage plane flattening + natural triaxial blockiness (zero cartoon smooth spheres!)
    rad = np.ones_like(dx, dtype=np.float32)
    for _ in range(7):
        px, py, pz = rng.normal(0.0, 1.0, 3)
        pl = max(math.sqrt(px * px + py * py + pz * pz), 1e-4)
        px /= pl; py /= pl; pz /= pl
        d_pl = dx * px + dy * py + dz * pz
        cut = float(rng.uniform(0.68, 0.90))
        rad = np.minimum(rad, cut / np.maximum(d_pl, 0.35))
    rad = np.clip(rad, 0.52, 1.18)
    # Multi-frequency angular rock roughness
    for k in range(3):
        fx, fy, fz = rng.uniform(2.0, 6.5, 3)
        ph = float(rng.uniform(0, 6.28))
        rad *= 1.0 + 0.075 * np.sin(dx * fx + dy * fy + dz * fz + ph)
    ax_s = rng.uniform(0.75, 1.28, 3).astype(np.float32)
    P = np.stack([dx * rad * ax_s[0], dy * rad * ax_s[1] * 0.72, dz * rad * ax_s[2]], axis=-1).reshape(-1, 3).astype(np.float32)
    UV = np.stack([U_g * 2.0, V_g * 1.5], axis=-1).reshape(-1, 2).astype(np.float32)
    C = np.ones((len(P), 4), dtype=np.float32)
    cols = nu + 1
    jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii; b = a + 1; c = (jj + 1) * cols + ii; d = c + 1
    I = np.concatenate([np.stack([a, b, c], axis=-1).reshape(-1, 3), np.stack([b, d, c], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    return P, compute_smooth_normals(P, I), UV, I, C


def _build_nurse_log_mesh(x: float, y: float, z: float, length_m: float, rad_m: float, yaw: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a fallen decaying mossy nurse log resting conformally on the forest floor."""
    K, ns = 10, 14
    ca, sa = math.cos(yaw), math.sin(yaw)
    P = np.empty((K * (ns + 1), 3), np.float32)
    U = np.empty((K * (ns + 1), 2), np.float32)
    C = np.ones((K * (ns + 1), 4), np.float32)
    for i in range(K):
        t = i / float(K - 1)
        s_off = (t - 0.5) * length_m
        r = rad_m * (1.0 - 0.28 * t) * (0.94 + 0.08 * math.sin(t * 14.0))
        cx, cz = x + ca * s_off, z + sa * s_off
        cy = y + r * 0.62  # embedded cleanly 38% into duff/moss!
        for j in range(ns + 1):
            a = (j / float(ns)) * 2.0 * math.pi
            # Radial cross-section orthogonal to log axis (ca, 0, sa)
            rx = -sa * math.cos(a) * r
            ry = math.sin(a) * r
            rz = ca * math.cos(a) * r
            idx = i * (ns + 1) + j
            P[idx] = [cx + rx, cy + ry, cz + rz]
            U[idx] = [j / float(ns), t * length_m * 0.55]
            # Mossy greenish tint on top face of decaying nurse log, darker wet shadow beneath!
            top_f = max(0.0, math.sin(a))
            C[idx] = [0.68 - 0.14 * top_f, 0.72 + 0.14 * top_f, 0.58 - 0.16 * top_f, 1.0]
    tris = []
    cols = ns + 1
    for i in range(K - 1):
        for j in range(ns):
            a, b = i * cols + j, i * cols + j + 1
            c, d = (i + 1) * cols + j, (i + 1) * cols + j + 1
            tris.extend([a, b, c, b, d, c])
    I = np.asarray(tris, np.uint32)
    return P, compute_smooth_normals(P, I), U, I, C


def _yaw_quat(yaw: float) -> list[float]:
    return [0.0, math.sin(0.5 * yaw), 0.0, math.cos(0.5 * yaw)]


def assemble_and_render_biome_world(
    state: BiomeSimState,
    out_dir: Path,
    asset_cache_dir: Path,
    *,
    render_size: tuple[int, int] = (960, 600),
    spp_overview: int = 14,
    spp_inside: int = 18,
    tex_res_terrain: int = 2048,
) -> dict[str, object]:
    """Assemble a real-scale (1:1 m) simulated BiomeSimState into glTF 2.0 & capture all 6 multi-perspective RT views!"""
    t0 = time.perf_counter()
    spec = state.spec
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_cache = asset_cache_dir / "materials_1k"
    bark_cache = asset_cache_dir / "barks_512"
    atlas_cache = asset_cache_dir / "atlases"
    rng = np.random.default_rng(7700 + abs(hash(spec.name + state.season)) % 997)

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
    if state.snow_mask is not None:
        tile_packs["snow"] = load_material_tile_pack(mat_cache, "alpine_snow_crust_2k", tile_res=512)

    dx = state.extent_m / float(max(state.height_m.shape[1] - 1, 1))
    splat = synthesize_terrain_splat_pbr(
        state.height_m, state.flow_accum, state.water_depth_m, dx,
        tex_res=tex_res_terrain, biome=spec.name, season=state.season,
        snow_mask=state.snow_mask, wildfire_scar=state.wildfire_scar,
        material_tiles=tile_packs, tile_rep=22.0, submerged_bed_only=True,
    )

    # Couple ecological canopy shade & root moisture subtly into ground albedo (darker damp litter right under crowns!)
    lai_im = np.asarray(Image.fromarray(state.canopy_lai).resize((tex_res_terrain, tex_res_terrain), Image.Resampling.BILINEAR), dtype=np.float32)
    shade_duff = np.clip(1.0 - 0.22 * np.clip(lai_im / 3.5, 0.0, 1.0), 0.72, 1.0)
    terr_alb_lin = np.clip(splat["albedo_lin"] * shade_duff[..., None], 0.0, 0.92)

    materials: list[dict] = []
    images_png: list[bytes] = []

    def _solid(name: str, rgb: tuple[int, int, int], rgh: int, double_sided: bool = False) -> int:
        return register_pbr_material(
            materials, images_png, name,
            Image.new("RGB", (32, 32), rgb),
            Image.new("RGB", (32, 32), (128, 128, 255)),
            Image.new("RGB", (32, 32), (255, rgh, 0)),
            normal_scale=0.0, double_sided=double_sided,
        )

    # Register Terrain Material
    terr_alb_im = Image.fromarray(lin_to_srgb_u8(terr_alb_lin), mode="RGB")
    terr_nrm_im = Image.fromarray((np.clip(splat["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    terr_mr = np.dstack([
        (np.clip(splat["ao"], 0.0, 1.0) * 255.0).round().astype(np.uint8),
        (np.clip(splat["roughness"], 0.06, 0.96) * 255.0).round().astype(np.uint8),
        np.zeros((tex_res_terrain, tex_res_terrain), dtype=np.uint8),
    ])
    mat_terrain = register_pbr_material(materials, images_png, f"Terrain_{spec.name}", terr_alb_im, terr_nrm_im, Image.fromarray(terr_mr, "RGB"), normal_scale=1.0)

    # Register Boulder Material (direct Simulature CUDA geology pack!)
    b_alb = Image.open(mat_cache / f"{spec.boulder_mat}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    b_nrm = Image.open(mat_cache / f"{spec.boulder_mat}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    b_mr  = Image.open(mat_cache / f"{spec.boulder_mat}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    b_opt = {"ior": 1.309, "transmission": 0.62, "volume_attenuation_color": [0.58, 0.88, 0.98], "volume_attenuation_distance": 0.9, "clearcoat": 0.55} if spec.boulder_mat == "glacial_blue_ice_2k" else {}
    mat_boulder = register_pbr_material(materials, images_png, f"Boulder_{spec.boulder_mat}", b_alb, b_nrm, b_mr, normal_scale=0.95, **b_opt)

    # Collect active tree & plant species from the ACTUAL ecologically simulated inventory!
    active_trees = sorted({ind.species for ind in state.individuals if ind.is_canopy and ind.alive and ind.species in SUPPORTED_TREE_SPECIES})
    has_snags = any(ind.is_canopy and not ind.alive and not ind.is_nurse_log for ind in state.individuals)
    if has_snags and "dead_standing_snag" not in active_trees:
        active_trees.append("dead_standing_snag")
    active_plants = sorted({ind.species for ind in state.individuals if ind.alive and ind.species in SUPPORTED_BOTANICAL_PLANTS})
    active_legacy_under = sorted({ind.species for ind in state.individuals if ind.alive and ind.species in ("bracken_fern", "bunchgrass", "shelf_fungi")})

    # Generate/load CUDA barks for active trees + nurse logs
    bark_keys = sorted({TREE_MATERIAL_MAP[sp][0] for sp in active_trees} | {"ponderosa_pine"})
    bark_mats: dict[str, int] = {}
    for bk in bark_keys:
        bsub = bark_cache / bk
        if not (bsub / "basecolor.png").is_file():
            generate_bark_pbr(BarkRecipe(species=bk, res=512, seed=404 + abs(hash(bk)) % 97), bsub)
        alb = Image.open(bsub / "basecolor.png").convert("RGB")
        nrm = Image.open(bsub / "normalGL.png").convert("RGB")
        mr = Image.merge("RGB", (Image.open(bsub / "ao.png").convert("L"), Image.open(bsub / "roughness.png").convert("L"), Image.new("L", alb.size, 0)))
        bark_mats[bk] = register_pbr_material(materials, images_png, f"Bark_{bk}", alb, nrm, mr, normal_scale=0.95)

    # Load botanical foliage atlases & cuticle PBR maps ONLY for active species
    sierra_atlases = make_botanical_foliage_atlases(cache_dir=atlas_cache)
    global_atlases = make_global_tree_atlases(cache_dir=atlas_cache)
    plant_pbr = make_cactus_and_plant_pbr_maps(res=512)

    atlas_mats: dict[str, int] = {}
    all_atl = {**sierra_atlases, **global_atlases}
    needed_atlas_keys = {TREE_MATERIAL_MAP[sp][1] for sp in active_trees if TREE_MATERIAL_MAP[sp][1] in all_atl}
    if "sagebrush" in active_plants:
        needed_atlas_keys.add("sagebrush")
    if spec.has_lianas:
        needed_atlas_keys.add("mangrove")

    # Seasonal deciduous broadleaf hue tinting (autumn gold/crimson on oaks, alders, aspens!)
    def _season_tint_rgba(im: Image.Image, tag: str) -> Image.Image:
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

    for tag in sorted(needed_atlas_keys):
        ab, nb = all_atl[tag]
        alb = _season_tint_rgba(Image.open(io.BytesIO(ab)).convert("RGBA"), tag)
        nrm = Image.open(io.BytesIO(nb)).convert("RGB")
        mr = Image.new("RGB", alb.size, (240, 140 if tag == "mangrove" else 164, 0))
        atlas_mats[tag] = register_pbr_material(
            materials, images_png, f"{tag}_LeafFoliage", alb, nrm, mr,
            normal_scale=0.88, double_sided=True, alpha_mode="MASK", alpha_cutoff=0.42,
        )

    # Pine true-3D needle material (vertex-colored opaque needles with backlit foliage keyword!)
    mat_pine_3d = _solid("PonderosaPineLeafFoliage", (255, 255, 255), 148, double_sided=True)
    # Plant cuticle & giant tropical leaf materials
    plant_mats: dict[str, int] = {}
    for key, (alb, nrm, mr) in plant_pbr.items():
        is_alpha = (alb.mode == "RGBA")
        mname = f"{key}_LeafFoliage" if key in ("banana_leaf", "monstera_leaf", "elephant_ear", "palm_frond", "agave_cuticle") else f"Plant_{key}"
        plant_mats[key] = register_pbr_material(
            materials, images_png, mname, alb, nrm, mr,
            normal_scale=0.95, double_sided=True,
            alpha_mode=("MASK" if is_alpha else None), alpha_cutoff=(0.42 if is_alpha else None),
            clearcoat=(0.24 if key in ("monstera_leaf", "banana_leaf", "saguaro_cuticle") else None),
        )
    plant_mats["cactus_spines"]     = _solid("CactusSpines", (245, 240, 225), 145, double_sided=True)
    plant_mats["cactus_fruit"]      = _solid("CactusFruit", (235, 220, 225), 110)
    plant_mats["banana_stem"]       = _solid("BananaStem", (235, 240, 225), 165)
    plant_mats["tropical_stem"]     = _solid("TropicalStem", (235, 245, 230), 150)
    plant_mats["sagebrush_wood"]    = bark_mats.get("california_fan_palm", bark_mats["ponderosa_pine"])
    if "sagebrush" in atlas_mats:
        plant_mats["sagebrush_foliage"] = atlas_mats["sagebrush"]
    plant_mats["liana_stem"]        = bark_mats.get("red_mangrove", bark_mats["ponderosa_pine"])
    if "mangrove" in atlas_mats:
        plant_mats["liana_foliage"] = atlas_mats["mangrove"]
    plant_mats["wetland_foliage"]   = _solid("WetlandLeafFoliage", (245, 248, 240), 148, double_sided=True)
    plant_mats["cattail_head"]      = _solid("CattailHead", (240, 235, 225), 235)
    plant_mats["flower_petals"]     = _solid("FlowerLeafPetals", (250, 250, 250), 165, double_sided=True)
    plant_mats["mushroom_stipe"]    = _solid("MushroomStipe", (245, 242, 235), 175)
    mat_under_legacy = _solid("UnderstoryLeafFoliage", (255, 255, 255), 158, double_sided=True)

    # 2. Build Real-Scale Terrain + Sloped Optical Water Mesh
    builders: list[MeshBuilder] = []
    proto_builders: list[MeshBuilder] = []
    instanced_nodes: list[tuple[int, list[float], list[float], float | list[float]]] = []

    mb_terr = MeshBuilder("Terrain_1to1", mat_terrain)
    mb_terr.add_chunk(*_build_terrain_mesh_1to1(state.height_m, state.extent_m))
    builders.append(mb_terr)

    h_min, h_max = float(state.height_m.min()), float(state.height_m.max())
    h_span = max(h_max - h_min, 0.5)
    wm = build_terrain_water_mesh(
        state.height_m, state.water_depth_m, state.flow_accum,
        center_xz=(0.0, 0.0), width_m=state.extent_m, base_y=h_min, height_scale_m=h_span,
        basin_frac=spec.water_basin_frac, creek_mode=spec.creek_mode, creek_depth_m=spec.creek_depth_m, uv_rep=14.0,
    )
    water_y_ref = h_min + (spec.water_basin_frac or 0.14) * h_span
    if wm is not None:
        wpbr = synthesize_water_pbr(res=512, wind_speed_ms=max(2.5, spec.climate.wind_speed_ms * 0.7))
        w_nrm = Image.fromarray((np.clip(wpbr["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB")
        w_alb = Image.new("RGB", (512, 512), (242, 248, 250))
        w_mr = Image.new("RGB", (512, 512), (255, 16, 0))
        mat_water = register_pbr_material(
            materials, images_png, f"Water_{spec.name}", w_alb, w_nrm, w_mr,
            normal_scale=0.62, double_sided=True, ior=1.333, transmission=0.86,
            volume_attenuation_color=list(spec.water_attenuation_rgb),
            volume_attenuation_distance=spec.water_attenuation_dist, volume_thickness=1.2,
            clearcoat=0.75, clearcoat_roughness=0.04,
        )
        mb_wat = MeshBuilder("RefractiveWater_1to1", mat_water)
        mb_wat.add_chunk(wm[0], wm[1], wm[2], wm[4], wm[3])
        builders.append(mb_wat)

    # 3. Grounded Weathered Geological Boulders (strictly on talus slopes, cliff toes & stream banks!)
    boulder_protos = []
    for bi in range(3):
        boulder_protos.append(len(proto_builders))
        mb_bp = MeshBuilder(f"BoulderProto_{bi}", mat_boulder)
        mb_bp.add_chunk(*_build_weathered_boulder_proto(8800 + bi * 31))
        proto_builders.append(mb_bp)

    n_boulders = 55 if spec.name != "urban_street_courtyard" else 0
    placed_b = 0
    half = 0.5 * state.extent_m
    for _ in range(n_boulders * 8):
        if placed_b >= n_boulders:
            break
        bx = float(rng.uniform(-half * 0.90, half * 0.90))
        bz = float(rng.uniform(-half * 0.90, half * 0.90))
        ix = int(np.clip((bx / state.extent_m + 0.5) * (state.height_m.shape[1] - 1), 0, state.height_m.shape[1] - 1))
        iz = int(np.clip((bz / state.extent_m + 0.5) * (state.height_m.shape[0] - 1), 0, state.height_m.shape[0] - 1))
        sl = float(state.slope_deg[iz, ix])
        fl = float(state.flow_accum[iz, ix])
        # Boulders naturally accumulate at cliff toes (12..34 deg) & high-energy creek cobble bars!
        if sl < 10.0 and state.water_mask[iz, ix] < 0.15 and rng.random() > 0.14:
            continue
        by = sample_height_yup(state.height_m, state.extent_m, bx, bz)
        scl = float(rng.uniform(0.42, 1.85))
        # Sink 38% into ground so ZERO boulders ever float!
        instanced_nodes.append((
            boulder_protos[placed_b % 3],
            [bx, by - scl * 0.18, bz],
            _yaw_quat(float(rng.uniform(0.0, 6.28))),
            [scl * float(rng.uniform(0.85, 1.25)), scl * float(rng.uniform(0.65, 1.05)), scl * float(rng.uniform(0.85, 1.25))],
        ))
        placed_b += 1

    # 4. Build Shared Tree Bough Prototypes (Sierra 3D pine/cedar/oak/alder + Global atlases!)
    proto_base_idx: dict[str, int] = {}
    if any(sp in active_trees for sp in ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder")):
        mb_p6 = [MeshBuilder(f"PineBough_{k}", mat_pine_3d) for k in range(6)]
        mb_c3 = [MeshBuilder(f"CedarBough_{k}", atlas_mats.get("cedar", mat_pine_3d)) for k in range(3)]
        mb_o3 = [MeshBuilder(f"OakBough_{k}", atlas_mats.get("oak", mat_pine_3d)) for k in range(3)]
        mb_a3 = [MeshBuilder(f"AlderBough_{k}", atlas_mats.get("alder", mat_pine_3d)) for k in range(3)]
        build_botanical_bough_prototypes(mb_p6, mb_c3, mb_o3, mb_a3, _sim_to_yup, compute_smooth_normals, crown_density=1.15)
        for key, mbl in (("pine", mb_p6), ("cedar", mb_c3), ("oak", mb_o3), ("alder", mb_a3)):
            proto_base_idx[key] = len(proto_builders)
            proto_builders.extend(mbl)

    for tag in ("redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove"):
        if tag in needed_atlas_keys:
            proto_base_idx[tag] = len(proto_builders)
            for pi, (P, N, U, I, C) in enumerate(build_global_bough_prototypes(tag, _sim_to_yup, compute_smooth_normals)):
                mb_g = MeshBuilder(f"Bough_{tag}_{pi}", atlas_mats[tag])
                mb_g.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_g)

    # 5. Per-Individual Ecologically Coupled 3D Trees, Snags & Fallen Nurse Logs!
    snow_cap_proto_idx: int | None = None
    if state.snow_mask is not None:
        sn_alb = Image.open(mat_cache / "alpine_snow_crust_2k_albedo.png").convert("RGB").resize((256, 256))
        sn_nrm = Image.open(mat_cache / "alpine_snow_crust_2k_normal.png").convert("RGB").resize((256, 256))
        sn_mr  = Image.open(mat_cache / "alpine_snow_crust_2k_mr.png").convert("RGB").resize((256, 256))
        mat_sn_cap = register_pbr_material(materials, images_png, "CanopySnowPillow", sn_alb, sn_nrm, sn_mr, sheen_color=[0.85, 0.90, 0.98], sheen_roughness=0.55)
        # Flattened organic directional top-only snow cushion resting ON TOP of upper conifer boughs!
        sp_p, sp_n, sp_u, sp_i, sp_c = _build_weathered_boulder_proto(9911)
        sp_p[:, 1] = np.maximum(0.0, sp_p[:, 1]) * 0.28 + 0.08
        sp_p[:, 0] *= 0.42; sp_p[:, 2] *= 0.42
        snow_cap_proto_idx = len(proto_builders)
        mb_sc = MeshBuilder("SnowPillowProto", mat_sn_cap)
        mb_sc.add_chunk(sp_p, compute_smooth_normals(sp_p, sp_i), sp_u, sp_i, sp_c)
        proto_builders.append(mb_sc)

    wood_builders: dict[str, MeshBuilder] = {bk: MeshBuilder(f"AllWood_{bk}", bark_mats[bk]) for bk in bark_keys}
    extra_fol_builders: dict[str, MeshBuilder] = {}
    mb_nurse = wood_builders["ponderosa_pine"]

    living_tall_trees: list[PlantIndividual] = []
    for ind in state.individuals:
        if not ind.is_canopy:
            continue
        if not ind.alive:
            if ind.is_nurse_log:
                mb_nurse.add_chunk(*_build_nurse_log_mesh(ind.x, ind.y_ground, ind.z, min(9.5, ind.height_m * 0.58), max(0.18, ind.dbh_m * 0.55), float(rng.uniform(0.0, 6.28))))
            else:
                tr_snag = build_species_tree(
                    "dead_standing_snag", height_m=max(3.5, ind.height_m * 0.78), dbh_m=ind.dbh_m,
                    seed=ind.seed, origin_yup=(ind.x, ind.y_ground, ind.z),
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
                Pr[:, 1] = P[:, 1] + ind.y_ground
                Pr[:, 2] = P[:, 0] * sa + P[:, 2] * ca + ind.z
                Nr[:, 0] = N[:, 0] * ca - N[:, 2] * sa
                Nr[:, 1] = N[:, 1]
                Nr[:, 2] = N[:, 0] * sa + N[:, 2] * ca
                if mkey not in extra_fol_builders:
                    extra_fol_builders[mkey] = MeshBuilder(f"CanopyPlant_{mkey}", plant_mats[mkey])
                extra_fol_builders[mkey].add_chunk(Pr, Nr, U, I, C)
            continue

        # Living Hallé-Oldeman Tree coupled directly to simulated local wind, phototropic light gap & moisture stress!
        living_tall_trees.append(ind)
        tr = build_species_tree(
            ind.species, height_m=ind.height_m, dbh_m=ind.dbh_m, seed=ind.seed,
            origin_yup=(ind.x, ind.y_ground, ind.z),
            wind_vector_yup=(ind.local_wind_xz[0], 0.0, ind.local_wind_xz[1]),
            phototropic_gap_yup=(ind.phototropic_gap_xz[0], 0.0, ind.phototropic_gap_xz[1]),
            moisture_stress=ind.moisture_stress,
        )
        # Apply wildfire char darkening on lower trunk if tree survived fire with scorch height!
        w_col = tr.wood_col.copy()
        if ind.char_h_m > 0.15:
            h_rel = tr.wood_pos[:, 1] - ind.y_ground
            ch_w = np.clip(1.0 - h_rel / max(ind.char_h_m, 0.5), 0.0, 1.0) ** 1.4
            w_col[:, :3] *= (1.0 - 0.80 * ch_w)[:, None]
        wood_builders[tr.bark_key].add_chunk(tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, w_col)
        if tr.fol_pos is not None and len(tr.fol_idx) > 0:
            fk = tr.foliage_key
            if fk not in extra_fol_builders:
                extra_fol_builders[fk] = MeshBuilder(f"Tree3DFol_{fk}", plant_mats[fk])
            extra_fol_builders[fk].add_chunk(tr.fol_pos, tr.fol_nrm, tr.fol_uv, tr.fol_idx, tr.fol_col)
        if tr.boughs and tr.foliage_key in proto_base_idx:
            # In winter, deciduous oaks/alders/aspens drop 82% of leaves!
            drop_prob = 0.82 if (state.season == "winter" and ind.species in ("black_oak", "white_alder", "quaking_aspen", "weeping_willow", "japanese_red_maple")) else 0.0
            base_i = proto_base_idx[tr.foliage_key]
            n_mod = 6 if tr.foliage_key == "pine" else 3
            for loc_i, pos, rot, scl in tr.boughs:
                if drop_prob > 0.0 and rng.random() < drop_prob:
                    continue
                instanced_nodes.append((base_i + (loc_i % n_mod), pos, rot, scl))
                # Directional top-only snow pillows resting on upper conifer boughs in winter!
                if snow_cap_proto_idx is not None and ind.species in ("ponderosa_pine", "incense_cedar", "coast_redwood") and pos[1] > ind.y_ground + ind.height_m * 0.45 and rng.random() < 0.48:
                    instanced_nodes.append((snow_cap_proto_idx, [pos[0], pos[1] + 0.14 * scl, pos[2]], _yaw_quat(float(rng.uniform(0.0, 6.28))), scl * 0.72))

    # Optional tropical catenary hanging lianas strung between neighboring rainforest canopy trees!
    if spec.has_lianas and len(living_tall_trees) >= 6:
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

    # 6. Hardware-Instanced Biophysical Understory Flora (Cacti, Agave, Tropicals, Ferns, Grass, Fungi, Wildflowers!)
    legacy_protos = build_understory_flora_prototypes(seed=710) if active_legacy_under else {}
    under_proto_groups: dict[str, list[list[int]]] = {}  # species -> list of variant proto-index-lists

    for sp in active_legacy_under:
        p_idx = len(proto_builders)
        P, N, U, C, I = legacy_protos[sp]
        mb_u = MeshBuilder(f"Under_{sp}", mat_under_legacy)
        mb_u.add_chunk(P, N, U, I, C)
        proto_builders.append(mb_u)
        under_proto_groups[sp] = [[p_idx]]

    for sp in active_plants:
        if sp in ("saguaro_cactus", "banana_plant", "hanging_lianas"):
            continue
        variants = []
        for vi in range(3):
            pm = build_botanical_plant(sp, scale=1.0, seed=5500 + abs(hash(sp)) % 400 + vi * 23)
            part_ids = []
            for mkey, P, N, U, C, I in pm.parts:
                if len(I) == 0 or mkey not in plant_mats:
                    continue
                part_ids.append(len(proto_builders))
                mb_p = MeshBuilder(f"PlantProto_{sp}_{vi}_{mkey}", plant_mats[mkey])
                mb_p.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_p)
            variants.append(part_ids)
        under_proto_groups[sp] = variants

    for ind in state.individuals:
        if ind.is_canopy or not ind.alive or ind.species not in under_proto_groups:
            continue
        vars_list = under_proto_groups[ind.species]
        p_ids = vars_list[ind.seed % len(vars_list)]
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        rot = _yaw_quat(yaw)
        y_pos = water_y_ref + 0.015 if ind.species == "water_lily_pads" else (ind.y_ground - 0.02)
        base_scl = float(np.clip(ind.height_m / max(0.35, 1.0 if ind.species not in ("toadstool_mushrooms", "wildflower_clusters", "bunchgrass") else 0.45), 0.55, 1.85))
        if ind.species == "bracken_fern":
            base_scl *= 1.55
        elif ind.species == "bunchgrass":
            base_scl *= 1.75
        elif ind.species == "toadstool_mushrooms":
            base_scl *= 1.35
        for pid in p_ids:
            instanced_nodes.append((pid, [ind.x, y_pos, ind.z], rot, base_scl))

    # 7. Write Real-Scale 1:1 m World GLB & Compute Collision-Free 6-Perspective Cameras (Including INSIDE Views!)
    tag = f"{spec.name}_{state.season}" if state.season != "summer" else spec.name
    glb_path = out_dir / f"{tag}_world_1to1.glb"
    glb_info = write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)

    can_alive = [ind for ind in state.individuals if ind.is_canopy and ind.alive]
    und_alive = [ind for ind in state.individuals if not ind.is_canopy and ind.alive]
    t_xz = np.array([[ind.x, ind.z] for ind in can_alive], np.float32) if can_alive else np.zeros((0, 2), np.float32)
    t_h = np.array([ind.height_m for ind in can_alive], np.float32) if can_alive else np.zeros((0,), np.float32)
    t_dbh = np.array([ind.dbh_m for ind in can_alive], np.float32) if can_alive else np.zeros((0,), np.float32)
    u_xz = np.array([[ind.x, ind.z] for ind in und_alive], np.float32) if und_alive else np.zeros((0, 2), np.float32)

    title_full = f"{spec.title} ({state.season.title()})" if state.season != "summer" else spec.title
    cams = compute_biome_six_views(
        state.height_m, state.extent_m,
        water_mask=state.water_mask, tree_xz=t_xz, tree_h=t_h, tree_dbh=t_dbh, understory_xz=u_xz,
        biome_title=title_full, spp_overview=spp_overview, spp_inside=spp_inside,
    )

    # Select lighting rig (seasonal override for autumn/winter!)
    light_key = "winter_crisp" if state.season == "winter" else ("autumn_gold" if state.season == "autumn" else spec.light_preset)
    light = WORLD_LIGHTS[light_key]
    raw_dir = out_dir / f"raw_{tag}"
    shot_tuples = [
        (c.key, c.pos_yup, c.target_yup, c.focal_mm, raw_dir / f"{i:02d}_{c.key}.png", c.spp, c.weather_cmd)
        for i, c in enumerate(cams)
    ]
    run_world_rt_shots(glb_path, light, shot_tuples, width=render_size[0], height=render_size[1])

    sheet_path = save_multiview_sheet(
        [(c.label, shot_tuples[i][4]) for i, c in enumerate(cams)],
        out_dir / f"{tag}_6views_3d.png",
        cols=3, tile_size=(720, 450),
        banner=f"Simulature 1:1m Living Biome - {title_full} | {state.metrics['n_canopy_alive']} Trees, {state.metrics['n_understory']} Plants (Vulkan 1.3 RT)",
    )
    aud = audit_3d_lookdev_render(sheet_path)
    print(
        f"  [Biome '{tag}'] {time.perf_counter()-t0:.1f}s | {glb_info['effective_tris']:,} tris | "
        f"blown={aud['clip_hi_pct']:.2f}% crush={aud['crush_lo_pct']:.2f}% passed={aud['passed']}"
    )
    return {"glb": glb_path, "sheet": sheet_path, "audit": aud, "metrics": state.metrics, "cameras": cams}
