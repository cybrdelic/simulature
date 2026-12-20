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
import zlib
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
from simulature.flora.ground_cover import (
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
    build_cleaved_rock_proto,
    build_terrain_water_mesh,
    load_material_tile_pack,
    simulate_outer_watershed_terrain,
    simulate_rockfall_talus,
    synthesize_terrain_splat_pbr,
)
from simulature.validate import (
    audit_3d_lookdev_render,
    audit_groundcover_root_contacts,
    audit_terrain_pbr_physics,
    audit_world_glb_integrity,
)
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
    "brushed_stainless_2k":    gen_brushed_stainless,
    "architectural_glass_2k":  gen_architectural_glass,
}


_MAT_CACHE_VER = "v9_1_biome_photoreal_matte"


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
    if (cache_dir / f"{stem}_albedo.png").is_file() and (cache_dir / f"{stem}_normal.png").is_file():
        return cache_dir
    fn = _MATERIAL_GENERATORS[stem]
    # `architectural.py` generators (`coastal_sand`, `asphalt_weathered`, `concrete_broom`) accept `(out_dir, res=...)`
    fn(cache_dir, res=res)
    return cache_dir


def _stable_seed(key: str, mod: int = 997) -> int:
    return zlib.crc32(key.encode("utf-8")) % mod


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


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    diff = float(edge1 - edge0)
    if abs(diff) < 1e-6:
        return (x >= edge1).astype(np.float32) if diff >= 0.0 else (x <= edge1).astype(np.float32)
    t = np.clip((x - edge0) / diff, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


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
    dx = extent_m / float(max(nx - 1, 1))
    dz = extent_m / float(max(ny - 1, 1))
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


def _build_terrain_core_split_1to1(
    H_m: np.ndarray,
    extent_m: float,
    upsample: int = 2,
    strata_period_m: float = 3.2,
    cliff_tile_m: float = 3.6,
    allow_cliffs: bool = True,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
]:
    """Split upsampled 1:1 m terrain into watertight `Ground` + triplanar `Cliffs` (zero Z-fighting overlap band!)."""
    ny0, nx0 = H_m.shape
    if upsample > 1:
        nx, ny = nx0 * upsample, ny0 * upsample
        H_hi = np.asarray(Image.fromarray(H_m.astype(np.float32)).resize((nx, ny), Image.Resampling.BICUBIC), dtype=np.float32)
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

    sl_deg = np.degrees(np.arccos(np.clip(N_full[:, 1], 0.0, 1.0)))
    tri = I_full.reshape(-1, 3)
    tri_sl = sl_deg[tri]
    tri_min = tri_sl.min(axis=1)
    tri_max = tri_sl.max(axis=1)
    cliff_mask = (tri_max > 32.0) if allow_cliffs else np.zeros(len(tri), dtype=bool)
    if not bool(cliff_mask.any()):
        return (P_full, N_full, U_full, I_full, C_full), None

    gnd_mask = tri_min <= 36.5
    t_gnd = _smoothstep(32.5, 36.5, sl_deg)
    P_gnd_grid = P_full - N_full * (0.045 * t_gnd[:, None])
    gnd_chunk = _compact_indexed_mesh(P_gnd_grid, N_full, U_full, C_full, tri[gnd_mask])

    tri_cl = tri[cliff_mask]
    t_cl = _smoothstep(32.0, 38.0, sl_deg)
    bed_h = 0.5 + 0.5 * np.sin(
        P_full[:, 1] * (2.0 * math.pi / max(strata_period_m, 0.5))
        + 0.40 * np.sin(P_full[:, 0] * 0.23)
        + 0.30 * np.cos(P_full[:, 2] * 0.21)
    )
    buttress_v = 0.5 + 0.5 * np.sin(
        P_full[:, 0] * 0.42 + P_full[:, 2] * 0.37 + 0.65 * np.sin(P_full[:, 1] * 0.28)
    ) * np.cos(P_full[:, 0] * 0.19 - P_full[:, 2] * 0.26)
    disp_cl = t_cl * (0.05 + 0.08 * bed_h + 0.09 * buttress_v) - (1.0 - t_cl) * 0.035
    P_cl_grid = (P_full + N_full * disp_cl[:, None]).astype(np.float32)
    N_cl_grid = compute_smooth_normals(P_cl_grid, tri_cl.reshape(-1))

    # Subtle world-space macro tonal variation (vertical seepage + elevation strata tint)
    seep_v = 0.88 + 0.12 * np.sin(P_cl_grid[:, 0] * 0.52 + P_cl_grid[:, 2] * 0.48 + 0.35 * np.sin(P_cl_grid[:, 1] * 0.16))
    strata_t = 0.90 + 0.10 * np.sin(P_cl_grid[:, 1] * 0.72 + 0.4 * np.cos(P_cl_grid[:, 0] * 0.14))
    shade_cl = np.clip(seep_v * strata_t, 0.76, 1.04).astype(np.float32)
    C_cl_grid = np.stack([shade_cl, shade_cl * 0.99, shade_cl * 0.97, np.ones_like(shade_cl)], axis=-1).astype(np.float32)

    # Split cliff triangles by dominant horizontal axis into 2 compacted indexed sub-chunks (3x smaller than unshared!)
    fn_cl = N_cl_grid[tri_cl].mean(axis=1)
    use_x = np.abs(fn_cl[:, 0]) > np.abs(fn_cl[:, 2])
    inv_tile = 1.0 / max(cliff_tile_m, 0.25)
    sub_P, sub_N, sub_U, sub_C, sub_I = [], [], [], [], []
    v_off = 0
    for proj_x, mask_p in ((True, use_x), (False, ~use_x)):
        if not bool(mask_p.any()):
            continue
        t_sub = tri_cl[mask_p]
        U_grid = np.empty((len(P_cl_grid), 2), dtype=np.float32)
        U_grid[:, 0] = (P_cl_grid[:, 2] if proj_x else P_cl_grid[:, 0]) * inv_tile
        U_grid[:, 1] = P_cl_grid[:, 1] * inv_tile
        p_s, n_s, u_s, i_s, c_s = _compact_indexed_mesh(P_cl_grid, N_cl_grid, U_grid, C_cl_grid, t_sub)
        sub_P.append(p_s); sub_N.append(n_s); sub_U.append(u_s); sub_C.append(c_s); sub_I.append(i_s + np.uint32(v_off))
        v_off += len(p_s)
    return gnd_chunk, (np.concatenate(sub_P), np.concatenate(sub_N), np.concatenate(sub_U), np.concatenate(sub_I), np.concatenate(sub_C))


def _build_terrain_horizon_skirt(
    H_m: np.ndarray, extent_m: float, tile_m: float = 6.5, ocean_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P, U, I, C = simulate_outer_watershed_terrain(H_m, extent_m, tile_m=tile_m, ocean_y=ocean_y)
    N = compute_smooth_normals(P, I)
    return P, N, U, I, C


def _build_ocean_horizon_ring(extent_m: float, ocean_y: float, outer_r: float = 1400.0, wave_tile_m: float = 42.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight flat outer ocean sheet stitched flush (`0.05 m` overlap) with periodic wave-tiled UVs."""
    h0 = 0.50 * extent_m - 0.05
    xs = [-outer_r, -h0, h0, outer_r]
    zs = [-outer_r, -h0, h0, outer_r]
    pts, uvs, cols, tris = [], [], [], []
    for iz in range(3):
        for ix in range(3):
            if ix == 1 and iz == 1:
                continue
            x0, x1 = xs[ix], xs[ix + 1]
            z0, z1 = zs[iz], zs[iz + 1]
            b = len(pts)
            for px, pz in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
                pts.append([px, ocean_y, pz])
                uvs.append([px / wave_tile_m, pz / wave_tile_m])
                cols.append([0.92, 0.96, 0.98, 1.0])
            tris.extend([b, b + 2, b + 1, b + 1, b + 2, b + 3])
    P = np.asarray(pts, np.float32)
    N = np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (len(P), 1))
    U = np.asarray(uvs, np.float32)
    C = np.asarray(cols, np.float32)
    I = np.asarray(tris, np.uint32)
    return P, N, U, I, C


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
    in_road = (au < 0.33).astype(np.float32)
    not_xwalk = (np.abs(v) > 0.11).astype(np.float32)
    dbl_yellow = (((au > 0.006) & (au < 0.016)) & (np.abs(v) > 0.11)).astype(np.float32)
    edge_white = ((au > 0.305) & (au < 0.316) & (np.abs(v) > 0.11)).astype(np.float32)
    # 9 crisp zebra crosswalk bars spanning [-0.28..+0.28] across road at |v| < 0.085
    xwalk_u = np.abs(np.mod((u + 0.30) * 15.0, 1.0) - 0.5) < 0.24
    xwalk = (xwalk_u & (au < 0.285) & (np.abs(v) < 0.082)).astype(np.float32)
    # Concrete sidewalk expansion joints every 2.4 m (u in 0.34..0.56)
    joint_v = (np.abs(np.mod(v * 10.0, 1.0) - 0.5) < 0.016) & (au > 0.345) & (au < 0.555)
    # Weathered thermoplastic paint colors (realistic slight asphalt grit wear!)
    wear = np.clip(0.76 + 0.24 * o_asp, 0.55, 1.0)
    c_yel = np.array([0.74, 0.44, 0.035], np.float32)
    c_wht = np.array([0.76, 0.75, 0.72], np.float32)
    alb = alb * (1.0 - (dbl_yellow * wear * 0.90)[..., None]) + c_yel * (dbl_yellow * wear * 0.90)[..., None]
    w_paint = np.maximum(edge_white, xwalk) * wear * 0.88
    alb = alb * (1.0 - w_paint[..., None]) + c_wht * w_paint[..., None]
    rgh = np.where((dbl_yellow + edge_white + xwalk) > 0.5, 0.46, rgh)
    # Light grime stain in albedo; full cavity shadow stays in AO channel to avoid double-crushing asphalt!
    curb_sh = np.exp(-((au - 0.340) / 0.008) ** 2) * 0.35 + joint_v.astype(np.float32) * 0.38
    alb = alb * (1.0 - (curb_sh * 0.42)[..., None])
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


def _sample_periodic_rgb(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    H, W = arr.shape[:2]
    x = np.mod(u * W, W)
    y = np.mod(v * H, H)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H
    fx = (x - x0)[..., None].astype(np.float32)
    fy = (y - y0)[..., None].astype(np.float32)
    c00 = arr[y0, x0]
    c10 = arr[y0, x1]
    c01 = arr[y1, x0]
    c11 = arr[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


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
    return np.asarray(Image.fromarray(arr).resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.float32)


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
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Build compact indexed world-space-tiled opaque terrain shells with physical micro-relief & zero Z-fighting."""
    ny0, nx0 = H_m.shape
    nx, ny = (nx0 * upsample, ny0 * upsample) if upsample > 1 else (nx0, ny0)
    H_hi = np.asarray(Image.fromarray(H_m.astype(np.float32)).resize((nx, ny), Image.Resampling.BICUBIC), dtype=np.float32)
    wm_hi = np.clip(_sample_mask_to_grid(water_mask, ny, nx), 0.0, 1.0)
    rp_hi = np.clip(_sample_mask_to_grid(riparian_mask, ny, nx), 0.0, 1.0)
    sn_hi = np.clip(_sample_mask_to_grid(snow_mask, ny, nx), 0.0, 1.0) if snow_mask is not None else None
    wf_hi = np.clip(_sample_mask_to_grid(wildfire_scar, ny, nx), 0.0, 1.0) if wildfire_scar is not None else None

    half = 0.5 * extent_m
    xs = np.linspace(-half, half, nx, dtype=np.float32)
    zs = np.linspace(-half, half, ny, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)

    # Physical micro-relief hummocks (+-3.5 cm) + subtle root-collar mounds around living trees (faded on water/cliffs)
    gy0, gx0 = np.gradient(H_hi, extent_m / max(nx - 1, 1), extent_m / max(ny - 1, 1))
    sl0 = np.degrees(np.arctan(np.hypot(gx0, gy0)))
    dry_flat = np.clip(1.0 - wm_hi * 1.4, 0.0, 1.0) * _smoothstep(35.0, 18.0, sl0)
    h_mic = (
        0.52 * np.sin(X * 0.85 + 0.4) * np.cos(Z * 0.78 - 0.6)
        + 0.30 * np.sin(X * 1.95 - Z * 1.62 + 1.1)
        + 0.18 * np.cos(X * 3.70 + Z * 3.25 - 0.3)
    ).astype(np.float32)
    H_hi = H_hi + 0.036 * h_mic * dry_flat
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
    tri_sl = sl_deg[tri]
    tri_min = tri_sl.min(axis=1)
    tri_max = tri_sl.max(axis=1)

    # Smooth macro vertex modulation (zero double-baked dark shadows — RT handles occlusion!)
    mac_tone = (0.94 + 0.12 * (0.6 * np.sin(X * 0.16 + 0.3) * np.cos(Z * 0.14 - 0.5) + 0.4 * np.sin(X * 0.33 - Z * 0.29 + 0.9))).reshape(-1)
    wf_flat = wf_hi.reshape(-1) if wf_hi is not None else np.zeros(len(P_full), dtype=np.float32)
    wm_flat = wm_hi.reshape(-1)
    rp_flat = rp_hi.reshape(-1)
    hm_flat = h_mic.reshape(-1)
    wet_tint = 1.0 - 0.20 * np.clip(wm_flat * 1.1 + rp_flat * 0.35, 0.0, 1.0)
    sh_gnd = np.clip(mac_tone * wet_tint, 0.66, 1.12)
    C_gnd = np.stack([sh_gnd, sh_gnd * 0.99, sh_gnd * 0.97, np.ones_like(sh_gnd)], axis=-1).astype(np.float32)
    if wf_hi is not None:
        ch_w = (wf_flat * (1.0 - wm_flat) * 0.72)[:, None]
        C_gnd[:, :3] = C_gnd[:, :3] * (1.0 - ch_w) + np.array([0.22, 0.20, 0.19], np.float32) * ch_w

    U_gnd = np.stack([X.reshape(-1) / max(ground_tile_m, 0.25), Z.reshape(-1) / max(ground_tile_m, 0.25)], axis=-1).astype(np.float32)

    # Disjoint single-surface triangle partitioning on authoritative P_full (zero overlapping blister shells / z-fighting!)
    # Priority order: cliff > snow > bed > riparian > ground
    cliff_mask = (tri_max > 32.0) if allow_cliffs else np.zeros(len(tri), dtype=bool)
    non_cliff = ~cliff_mask

    snow_tri_mask = np.zeros(len(tri), dtype=bool)
    if sn_hi is not None:
        w_sn = sn_hi.reshape(-1)
        snow_tri_mask = non_cliff & (w_sn[tri].mean(axis=1) > 0.42)

    bed_tri_mask = np.zeros(len(tri), dtype=bool)
    if emit_bed and bool((wm_flat > 0.02).any()):
        bed_tri_mask = non_cliff & (~snow_tri_mask) & (wm_flat[tri].mean(axis=1) > 0.36)

    rip_tri_mask = np.zeros(len(tri), dtype=bool)
    if emit_rip:
        if biome_name == "coastal_bluff":
            h_n = (H_hi - float(H_hi.min())) / max(float(H_hi.max() - H_hi.min()), 1e-4)
            w_rip = _smoothstep(0.32, 0.12, h_n).reshape(-1) * (1.0 - _smoothstep(30.0, 36.0, sl_deg))
        else:
            w_rip = rp_flat * (1.0 - 0.65 * wm_flat) * (1.0 - _smoothstep(26.0, 34.0, sl_deg))
        rip_tri_mask = non_cliff & (~snow_tri_mask) & (~bed_tri_mask) & (w_rip[tri].mean(axis=1) > 0.38)

    gnd_mask = non_cliff & (~snow_tri_mask) & (~bed_tri_mask) & (~rip_tri_mask)

    # 1. Base Ground Soil Partition (exact authoritative P_full!)
    gnd_chunk = _compact_indexed_mesh(P_full, N_full, U_gnd, C_gnd, tri[gnd_mask]) if bool(gnd_mask.any()) else _compact_indexed_mesh(P_full, N_full, U_gnd, C_gnd, tri[:1])

    # 2. Disjoint Riparian / Beach Sand Partition (exact authoritative P_full!)
    rip_chunk = None
    if bool(rip_tri_mask.any()):
        U_rip = np.stack([X.reshape(-1) / max(rip_tile_m, 0.25), Z.reshape(-1) / max(rip_tile_m, 0.25)], axis=-1).astype(np.float32)
        C_rip = np.stack([sh_gnd * 1.02, sh_gnd * 1.03, sh_gnd * 0.98, np.ones_like(sh_gnd)], axis=-1).astype(np.float32)
        rip_chunk = _compact_indexed_mesh(P_full, N_full, U_rip, C_rip, tri[rip_tri_mask])

    # 3. Disjoint Riverbed Cobble / Wet Channel Partition (exact authoritative P_full!)
    bed_chunk = None
    if bool(bed_tri_mask.any()):
        U_bed = np.stack([X.reshape(-1) / max(bed_tile_m, 0.25), Z.reshape(-1) / max(bed_tile_m, 0.25)], axis=-1).astype(np.float32)
        bt = np.clip(0.84 - 0.12 * wm_flat + 0.08 * hm_flat, 0.68, 0.96)
        C_bed = np.stack([bt, bt * 0.99, bt * 0.97, np.ones_like(bt)], axis=-1).astype(np.float32)
        bed_chunk = _compact_indexed_mesh(P_full, N_full, U_bed, C_bed, tri[bed_tri_mask])

    # 4. Disjoint Snowpack Partition (exact authoritative P_full!)
    snow_chunk = None
    if bool(snow_tri_mask.any()):
        U_sn = np.stack([X.reshape(-1) / max(snow_tile_m, 0.25), Z.reshape(-1) / max(snow_tile_m, 0.25)], axis=-1).astype(np.float32)
        st = np.clip(0.96 + 0.05 * hm_flat, 0.88, 1.02)
        C_sn = np.stack([st, st, np.minimum(1.04, st * 1.01), np.ones_like(st)], axis=-1).astype(np.float32)
        snow_chunk = _compact_indexed_mesh(P_full, N_full, U_sn, C_sn, tri[snow_tri_mask])

    # 5. Watertight Triplanar Macro-Cliff Partition (zero offset on vertices shared with non-cliff triangles!)
    cliff_chunk = None
    if bool(cliff_mask.any()):
        tri_cl = tri[cliff_mask]
        is_interior = np.ones(len(P_full), dtype=bool)
        if bool(non_cliff.any()):
            is_interior[tri[non_cliff].reshape(-1)] = False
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
        N_cl_grid = compute_smooth_normals(P_cl_grid, tri_cl.reshape(-1))
        seep_v = 0.88 + 0.12 * np.sin(P_cl_grid[:, 0] * 0.52 + P_cl_grid[:, 2] * 0.48 + 0.35 * np.sin(P_cl_grid[:, 1] * 0.16))
        strata_t = 0.90 + 0.10 * np.sin(P_cl_grid[:, 1] * 0.72 + 0.4 * np.cos(P_cl_grid[:, 0] * 0.14))
        shade_cl = np.clip(seep_v * strata_t, 0.76, 1.04).astype(np.float32)
        C_cl_grid = np.stack([shade_cl, shade_cl * 0.99, shade_cl * 0.97, np.ones_like(shade_cl)], axis=-1).astype(np.float32)
        fn_cl = N_cl_grid[tri_cl].mean(axis=1)
        use_x = np.abs(fn_cl[:, 0]) > np.abs(fn_cl[:, 2])
        inv_tile = 1.0 / max(cliff_tile_m, 0.25)
        sub_P, sub_N, sub_U, sub_C, sub_I = [], [], [], [], []
        v_off = 0
        for proj_x, mask_p in ((True, use_x), (False, ~use_x)):
            if not bool(mask_p.any()):
                continue
            t_sub = tri_cl[mask_p]
            U_grid = np.empty((len(P_cl_grid), 2), dtype=np.float32)
            U_grid[:, 0] = (P_cl_grid[:, 2] if proj_x else P_cl_grid[:, 0]) * inv_tile
            U_grid[:, 1] = P_cl_grid[:, 1] * inv_tile
            p_s, n_s, u_s, i_s, c_s = _compact_indexed_mesh(P_cl_grid, N_cl_grid, U_grid, C_cl_grid, t_sub)
            sub_P.append(p_s); sub_N.append(n_s); sub_U.append(u_s); sub_C.append(c_s); sub_I.append(i_s + np.uint32(v_off))
            v_off += len(p_s)
        cliff_chunk = (np.concatenate(sub_P), np.concatenate(sub_N), np.concatenate(sub_U), np.concatenate(sub_I), np.concatenate(sub_C))

    return {"ground": gnd_chunk, "riparian": rip_chunk, "bed": bed_chunk, "snow": snow_chunk, "cliff": cliff_chunk, "height_hi": H_hi}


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


def assemble_and_render_biome_world(
    state: BiomeSimState,
    out_dir: Path,
    asset_cache_dir: Path,
    *,
    render_size: tuple[int, int] = (960, 600),
    spp_overview: int = 14,
    spp_inside: int = 18,
    tex_res_terrain: int = 1536,
) -> dict[str, object]:
    """Assemble a real-scale (1:1 m) simulated BiomeSimState into glTF 2.0 & capture all 6 multi-perspective RT views!"""
    t0 = time.perf_counter()
    spec = state.spec
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_cache = asset_cache_dir / "materials_1k"
    bark_cache = asset_cache_dir / "barks_1k_v3"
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
    is_urban = (spec.name == "urban_street_courtyard")
    materials: list[dict] = []
    images_png: list[bytes] = []
    mat_cliff: int | None = None
    mat_rip: int | None = None
    mat_bed: int | None = None
    mat_snow: int | None = None
    rip_chunk = bed_chunk = snow_chunk = cliff_chunk = None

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
        gnd_chunk, cliff_chunk = _build_terrain_core_split_1to1(
            state.height_m, state.extent_m, upsample=2, strata_period_m=3.2, cliff_tile_m=11.0, allow_cliffs=False,
        )
        H_hi = np.asarray(Image.fromarray(state.height_m.astype(np.float32)).resize((state.height_m.shape[1] * 2, state.height_m.shape[0] * 2), Image.Resampling.BICUBIC), dtype=np.float32)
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
        ground_tile_m = 2.0 if spec.name == "savanna_steppe" else 1.7
        emit_rip = (spec.riparian_mat != spec.ground_mat) or (spec.name == "coastal_bluff")
        emit_bed = (spec.bed_mat != spec.ground_mat)

        t_chunks = _build_terrain_multilayer_1to1(
            state.height_m, state.extent_m,
            water_mask=state.water_mask,
            riparian_mask=splat["riparian_mask"],
            snow_mask=state.snow_mask,
            wildfire_scar=state.wildfire_scar,
            tree_xz_dbh=living_tree_xz_dbh,
            biome_name=spec.name,
            upsample=2, strata_period_m=3.2,
            ground_tile_m=ground_tile_m, rip_tile_m=1.6, bed_tile_m=1.4, snow_tile_m=2.6, cliff_tile_m=cliff_tile_m,
            emit_rip=emit_rip, emit_bed=emit_bed, allow_cliffs=True,
        )
        gnd_chunk = t_chunks["ground"]
        rip_chunk = t_chunks["riparian"]
        bed_chunk = t_chunks["bed"]
        snow_chunk = t_chunks["snow"]
        cliff_chunk = t_chunks["cliff"]
        H_hi = t_chunks["height_hi"]

        # Register crisp 1:1 world-space ground/riparian/bed/snow/cliff PBR packs (engine MacroWeathering handles macro variation!)
        is_heavy = (spec.target_canopy_cap >= 110)
        gnd_res = 768 if is_heavy else 1024
        sec_res = 640 if is_heavy else (768 if (len(spec.canopy_species) + len(spec.understory_species) >= 8) else 1024)
        cliff_res = 768 if is_heavy else 1024
        g_tint = (1.22, 0.72, 0.46) if spec.name == "red_rock_desert" else ((1.18, 0.96, 0.68) if spec.name == "savanna_steppe" else None)
        g_matte = 0.82 if spec.ground_mat not in ("pahoehoe_lava_2k", "glacial_blue_ice_2k", "river_cobbles_2k") else None
        g_alb, g_nrm, g_mr = _synthesize_aperiodic_ground_pbr(mat_cache, spec.ground_mat, spec.name, res=gnd_res, tint_rgb=g_tint, matte_rough_floor=g_matte)
        mat_terrain = register_pbr_material(materials, images_png, f"TerrainGroundSoil_{spec.name}", g_alb, g_nrm, g_mr, normal_scale=1.15)
        if rip_chunk is not None:
            r_stem = spec.bed_mat if spec.name == "coastal_bluff" else spec.riparian_mat
            r_alb, r_nrm, r_mr = _synthesize_aperiodic_ground_pbr(mat_cache, r_stem, spec.name, res=sec_res, tint_rgb=(g_tint if spec.name == "coastal_bluff" else None))
            mat_rip = register_pbr_material(materials, images_png, f"TerrainRiparianMulch_{spec.name}", r_alb, r_nrm, r_mr, normal_scale=1.12)
        if bed_chunk is not None:
            b_alb_t, b_nrm_t, b_mr_t = _synthesize_aperiodic_ground_pbr(mat_cache, spec.bed_mat, spec.name, res=sec_res)
            mat_bed = register_pbr_material(materials, images_png, f"TerrainBedCobble_{spec.name}", b_alb_t, b_nrm_t, b_mr_t, normal_scale=1.15)
        if snow_chunk is not None:
            s_alb_t, s_nrm_t, s_mr_t = _synthesize_aperiodic_ground_pbr(mat_cache, "alpine_snow_crust_2k", spec.name, res=sec_res)
            mat_snow = register_pbr_material(materials, images_png, f"TerrainSnowGravel_{spec.name}", s_alb_t, s_nrm_t, s_mr_t, normal_scale=0.95)
        if cliff_chunk is not None:
            cl_alb, cl_nrm, cl_mr = _synthesize_aperiodic_cliff_pbr(mat_cache, spec.rock_mat, spec.name, res=cliff_res)
            mat_cliff = register_pbr_material(materials, images_png, f"TerrainCliffStone_{spec.name}", cl_alb, cl_nrm, cl_mr, normal_scale=1.0)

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

    # Pre-compute rockfall talus placements and register crisp 512x512 boulder rock grain directly
    rock_placements = (
        simulate_rockfall_talus(
            state.height_m, state.slope_deg, state.flow_accum, state.water_mask, state.extent_m,
            n_rocks=135, seed=8800,
        )
        if spec.name != "urban_street_courtyard"
        else []
    )
    mat_boulder: int | None = None
    if rock_placements:
        b_alb = Image.open(mat_cache / f"{spec.boulder_mat}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        b_nrm = Image.open(mat_cache / f"{spec.boulder_mat}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        b_mr  = Image.open(mat_cache / f"{spec.boulder_mat}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        b_opt = {"ior": 1.309, "transmission": 0.62, "volume_attenuation_color": [0.58, 0.88, 0.98], "volume_attenuation_distance": 0.9, "clearcoat": 0.55} if spec.boulder_mat == "glacial_blue_ice_2k" else {}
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
        bark_mats[bk] = register_pbr_material(materials, images_png, safe_bark_name, alb, nrm, mr, normal_scale=1.05)
        disp_p = bsub / "macro_disp16.png"
        if disp_p.is_file():
            bark_height_maps[bk] = np.asarray(Image.open(disp_p), dtype=np.float32) / 65535.0

    # Load botanical foliage atlases & cuticle PBR maps ONLY for active non-dropped species (zero unused images!)
    # Note: ponderosa_pine uses opaque 3D geometric needles (`PonderosaPineNeedles`); only load the `"pine"`
    # alpha atlas when Section 5b BgTreeCrown actually emits background ponderosa pine cards.
    _bg_pine_active = (
        "ponderosa_pine" in active_trees
        and spec.name in ("yosemite_valley", "coastal_bluff", "alpine_cirque")
        and (not is_winter or spec.name == "alpine_cirque")
    )
    all_atl: dict[str, tuple[bytes, bytes]] = {}
    needed_atlas_keys = {
        TREE_MATERIAL_MAP[sp][1]
        for sp in active_trees
        if (not is_winter or sp not in _DECIDUOUS_SET)
        and TREE_MATERIAL_MAP[sp][1] in ("cedar", "oak", "alder", "redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove")
    }
    if _bg_pine_active:
        needed_atlas_keys.add("pine")
    if "sagebrush" in active_plants:
        needed_atlas_keys.add("sagebrush")
    if has_active_lianas:
        needed_atlas_keys.add("mangrove")
    if needed_atlas_keys & {"pine", "cedar", "oak", "alder"}:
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
    plant_pbr = make_cactus_and_plant_pbr_maps(res=plant_pbr_res) if needed_plant_pbr else {}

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

    _SAFE_SHRUB_GENUS = {
        "pine": "Pinus", "cedar": "Calocedrus", "oak": "Quercus", "alder": "Alnus",
        "redwood": "Sequoia", "acacia": "Vachellia", "aspen": "Populus", "willow": "Salix",
        "maple": "Acer", "bamboo": "Phyllostachys", "mangrove": "Rhizophora", "sagebrush": "Artemisia",
    }
    atlas_mats: dict[str, int] = {}
    for tag in sorted(needed_atlas_keys):
        ab, nb = all_atl[tag]
        alb = _season_tint_rgba(Image.open(io.BytesIO(ab)).convert("RGBA"), tag)
        nrm = Image.open(io.BytesIO(nb)).convert("RGB")
        mr = Image.new("RGB", (64, 64), (240, 140 if tag == "mangrove" else 164, 0))
        # Safe genus *_Shrub naming unlocks engine flags=0.25f -> thinBacklitLeaf(0.25) translucency without green-shift!
        atlas_mats[tag] = register_pbr_material(
            materials, images_png, f"Botanical_{_SAFE_SHRUB_GENUS.get(tag, tag.title())}_Shrub", alb, nrm, mr,
            normal_scale=0.88, double_sided=True, alpha_mode="MASK", alpha_cutoff=0.40,
        )

    # Register ONLY active real biological cuticle/venation/velvet PBR maps (ZERO _solid flora materials!)
    _translucent_keys = {
        "banana_leaf": "Musa_Shrub",
        "monstera_leaf": "Monstera_Shrub",
        "elephant_ear": "Alocasia_Shrub",
        "palm_frond": "Washingtonia_Shrub",
        "agave_cuticle": "Yucca_Shrub",
        "pine_needle_cuticle": "PonderosaPineNeedles",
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

    # 2. Build Real-Scale Terrain + Sloped Optical Water Mesh
    builders: list[MeshBuilder] = []
    proto_builders: list[MeshBuilder] = []
    instanced_nodes: list[tuple[int, list[float], list[float], float | list[float]]] = []

    h_min, h_max = float(state.height_m.min()), float(state.height_m.max())
    h_span = max(h_max - h_min, 0.5)
    water_y_ref = h_min + (spec.water_basin_frac or 0.14) * h_span
    is_open_sea = spec.name in ("coastal_bluff", "arctic_tundra_fjord", "mangrove_karst_wetland") and (spec.water_basin_frac is not None)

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
        builders.append(mb_cl)

    hor_chunk = _build_terrain_horizon_skirt(state.height_m, state.extent_m, tile_m=hor_tile_m, ocean_y=(water_y_ref if is_open_sea else None))
    mb_hor = MeshBuilder("Terrain_Horizon_1to1", mat_horizon)
    mb_hor.add_chunk(*hor_chunk)
    builders.append(mb_hor)

    wm = build_terrain_water_mesh(
        state.height_m, state.water_depth_m, state.flow_accum,
        center_xz=(0.0, 0.0), width_m=state.extent_m, base_y=h_min, height_scale_m=h_span,
        basin_frac=spec.water_basin_frac, creek_mode=spec.creek_mode, creek_depth_m=spec.creek_depth_m, uv_rep=1.0,
        open_edge_trim=(not is_open_sea),
    )
    if wm is not None:
        wpbr = synthesize_water_pbr(state.water_depth_m, state.flow_accum, state.height_m, dx, tex_res=(512 if spec.target_canopy_cap >= 110 else (768 if n_flora_packs >= 8 else 1024)))
        w_nrm = Image.fromarray((np.clip(wpbr["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB")
        # Clear refractive optical surface with subtle ripple/depth modulation + Froude riffle foam
        foam = np.clip(wpbr["foam_mask"], 0.0, 1.0)
        rip_mod = (np.clip(wpbr["normal_gl"][..., 0], 0.0, 1.0) - 0.5) * 0.025
        w_alb_arr = np.clip(np.dstack([0.94 + 0.06 * foam + rip_mod, 0.97 + 0.03 * foam + rip_mod, 0.99 + 0.01 * foam + rip_mod * 0.5]) * 255.0, 0, 255).astype(np.uint8)
        w_alb = Image.fromarray(w_alb_arr, "RGB")
        w_rgh = (np.clip(wpbr["roughness"] * 0.65, 0.03, 0.55) * 255.0).round().astype(np.uint8)
        w_mr = Image.fromarray(np.dstack([np.full_like(w_rgh, 255), w_rgh, np.zeros_like(w_rgh)]), "RGB")
        mat_water = register_pbr_material(
            materials, images_png, f"Water_{spec.name}", w_alb, w_nrm, w_mr,
            normal_scale=0.68, double_sided=True, ior=1.333, transmission=0.86,
            volume_attenuation_color=list(spec.water_attenuation_rgb),
            volume_attenuation_distance=spec.water_attenuation_dist, volume_thickness=1.2,
            clearcoat=0.75, clearcoat_roughness=0.04,
        )
        mb_wat = MeshBuilder("RefractiveWater_1to1", mat_water)
        mb_wat.add_chunk(wm[0], wm[1], wm[2], wm[4], wm[3])
        builders.append(mb_wat)
        if is_open_sea:
            # Separate seamless periodic deep-ocean material (ZERO core shoreline foam tiled to the horizon!)
            o_res = 256
            yy_o, xx_o = np.meshgrid(np.linspace(0, 2 * math.pi, o_res, endpoint=False), np.linspace(0, 2 * math.pi, o_res, endpoint=False), indexing="ij")
            o_h = 0.25 * np.sin(xx_o * 3.0 + yy_o * 2.0) + 0.18 * np.cos(xx_o * 5.0 - yy_o * 4.0) + 0.10 * np.sin(xx_o * 9.0 + yy_o * 7.0)
            ox = (np.roll(o_h, -1, 1) - np.roll(o_h, 1, 1)) * 0.22
            oy = (np.roll(o_h, -1, 0) - np.roll(o_h, 1, 0)) * 0.22
            ol = np.sqrt(ox * ox + oy * oy + 1.0)
            o_nrm = Image.fromarray((np.clip(0.5 + 0.5 * np.dstack([-ox / ol, oy / ol, 1.0 / ol]), 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB")
            sw_f = np.clip((o_h + 0.53) / 1.06, 0.0, 1.0)
            o_alb_arr = np.dstack([
                (231.0 + 12.0 * sw_f),
                (237.0 + 8.0 * sw_f),
                (241.0 + 6.0 * sw_f),
            ]).round().clip(231, 247).astype(np.uint8)
            o_alb = Image.fromarray(o_alb_arr, "RGB")
            o_rgh_arr = (16.0 + 8.0 * (1.0 - sw_f)).round().clip(16, 24).astype(np.uint8)
            o_mr = Image.fromarray(np.dstack([np.full_like(o_rgh_arr, 255), o_rgh_arr, np.zeros_like(o_rgh_arr)]), "RGB")
            mat_ocean = register_pbr_material(
                materials, images_png, f"OceanHorizon_{spec.name}", o_alb, o_nrm, o_mr,
                normal_scale=0.34, double_sided=True, ior=1.333, transmission=0.82,
                volume_attenuation_color=list(spec.water_attenuation_rgb),
                volume_attenuation_distance=spec.water_attenuation_dist * 1.4, volume_thickness=2.4,
                clearcoat=0.75, clearcoat_roughness=0.04,
            )
            mb_oc = MeshBuilder("OceanHorizon_1to1", mat_ocean)
            mb_oc.add_chunk(*_build_ocean_horizon_ring(state.extent_m, water_y_ref, outer_r=1400.0, wave_tile_m=42.0))
            builders.append(mb_oc)

    # 3. Cleaved Polyhedral Rockfall Talus (simulated downhill from steep cliffs & high-energy channels!)
    boulder_protos: list[int] = []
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

    # 3b. Urban Architectural Courtyard Furniture, Limestone Facades, Glass Pavilions & Steel Bollards!
    if spec.name == "urban_street_courtyard":
        ensure_material_pack(mat_cache, "brushed_stainless_2k", res=1024)
        ensure_material_pack(mat_cache, "architectural_glass_2k", res=1024)
        def _reg_arch(stem: str, name: str, metal: float = 0.0, **kw) -> int:
            a = Image.open(mat_cache / f"{stem}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            n = Image.open(mat_cache / f"{stem}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            m = Image.open(mat_cache / f"{stem}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            return register_pbr_material(materials, images_png, name, a, n, m, metallic_factor=metal, normal_scale=0.90, **kw)

        mat_limestone = _reg_arch("ashlar_limestone_2k", "UrbanAshlarLimestone")
        mat_steel     = _reg_arch("brushed_stainless_2k", "UrbanBrushedSteel", metal=1.0, anisotropy_strength=0.65)
        mat_glass     = _reg_arch("architectural_glass_2k", "UrbanArchGlass", ior=1.52, transmission=0.82, clearcoat=0.90, clearcoat_roughness=0.04)
        mb_lime  = MeshBuilder("Urban_Limestone", mat_limestone)
        mb_steel = MeshBuilder("Urban_SteelBollards", mat_steel)
        mb_glass = MeshBuilder("Urban_GlassFacades", mat_glass)

        y_sw = 0.16  # raised sidewalk elevation
        # Ashlar limestone courtyard seating walls + modern colonnade facades flanking both sides of the boulevard
        for side in (-1.0, 1.0):
            for z_bench in (-12.5, -5.5, 5.5, 12.5):
                _add_box_yup(mb_lime, side * 13.8, y_sw - 0.04, z_bench, 0.72, 0.56, 3.6, uv_tile_m=1.8)
            # Brushed stainless street bollards lining the sidewalk curb every 5.2 m
            for z_bol in (-18.0, -12.8, -7.6, -2.8, 2.8, 7.6, 12.8, 18.0):
                _add_box_yup(mb_steel, side * 8.55, y_sw - 0.04, z_bol, 0.16, 0.96, 0.16, uv_tile_m=0.8)
            # Flanking dressed limestone & curtain-wall glass pavilion storefronts at |x| = 20.8 m
            for z_col in (-19.0, -11.5, -4.0, 4.0, 11.5, 19.0):
                _add_box_yup(mb_lime, side * 20.6, y_sw - 0.05, z_col, 1.2, 6.4, 1.4, uv_tile_m=2.2)
            _add_box_yup(mb_lime, side * 20.6, y_sw + 5.6, 0.0, 1.6, 1.1, 41.0, uv_tile_m=2.4)  # limestone cornice
            _add_box_yup(mb_lime, side * 21.6, y_sw - 0.05, 0.0, 0.8, 6.4, 41.0, uv_tile_m=2.4)  # interior backing wall
            for z_win in (-15.25, -7.75, 0.0, 7.75, 15.25):
                _add_box_yup(mb_glass, side * 20.5, y_sw + 0.45, z_win, 0.12, 4.8, 5.8, uv_tile_m=2.0)
                _add_box_yup(mb_steel, side * 20.42, y_sw + 0.42, z_win, 0.18, 0.12, 6.0, uv_tile_m=1.0)
                _add_box_yup(mb_steel, side * 20.42, y_sw + 5.22, z_win, 0.18, 0.12, 6.0, uv_tile_m=1.0)
        builders.extend([mb_lime, mb_steel, mb_glass])

    # 4. Build Shared Tree Bough Prototypes ONLY for active non-dropped species!
    proto_base_idx: dict[str, int] = {}
    if any(sp in active_trees for sp in ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder")):
        mat_pine_geom = plant_mats.get("pine_needle_cuticle", atlas_mats.get("pine", 0))
        mat_pine_atl = atlas_mats.get("pine", mat_pine_geom)
        mb_p6 = [MeshBuilder(f"PineBough_{k}", mat_pine_geom) for k in range(6)]
        mb_c3 = [MeshBuilder(f"CedarBough_{k}", atlas_mats.get("cedar", mat_pine_atl)) for k in range(3)]
        mb_o3 = [MeshBuilder(f"OakBough_{k}", atlas_mats.get("oak", mat_pine_atl)) for k in range(3)]
        mb_a3 = [MeshBuilder(f"AlderBough_{k}", atlas_mats.get("alder", mat_pine_atl)) for k in range(3)]
        build_botanical_bough_prototypes(mb_p6, mb_c3, mb_o3, mb_a3, _sim_to_yup, compute_smooth_normals, crown_density=1.15, pine_mode="geometric")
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
            for pi, (P, N, U, I, C) in enumerate(build_global_bough_prototypes(tag, _sim_to_yup, compute_smooth_normals)):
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
            frost = np.clip((N[:, 1] - 0.42) / 0.45, 0.0, 1.0) ** 1.2
            sn_c = np.array([0.78, 0.82, 0.88], np.float32)
            Cw[:, :3] = Cw[:, :3] * (1.0 - 0.68 * frost[:, None]) + sn_c * (0.68 * frost[:, None])
            mb_dst.add_chunk(P, N, U, I, Cw)
            return mb_dst
        for fk in ("pine", "cedar", "redwood"):
            if fk in proto_base_idx:
                b0 = proto_base_idx[fk]
                cnt = 6 if fk == "pine" else 3
                for k_i in range(cnt):
                    proto_builders[b0 + k_i] = _frost_bough_proto(proto_builders[b0 + k_i])

    # Rank living canopy trees so only the top 16 largest/closest foreground trunks get 52x60 hero displacement
    _hero_rank = [
        (ind.dbh_m - 0.008 * math.hypot(ind.x, ind.z), idx_i)
        for idx_i, ind in enumerate(state.individuals)
        if ind.is_canopy and ind.alive and ind.species not in SUPPORTED_BOTANICAL_PLANTS
    ]
    _hero_rank.sort(key=lambda t: t[0], reverse=True)
    _hero_tree_ids = {idx_i for _, idx_i in _hero_rank[:16]}

    living_tall_trees: list[PlantIndividual] = []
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
                mb_dead.add_chunk(*_build_nurse_log_mesh(ind.x, ind.z, H_hi, state.extent_m, min(9.5, ind.height_m * 0.58), max(0.18, ind.dbh_m * 0.55), yaw_fall))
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
        in_mid_box = (abs(ind.x) < 36.0) and (abs(ind.z) < 36.0)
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
        wood_builders[tr.bark_key].add_chunk(tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, tr.wood_col)
        if tr.fol_pos is not None and len(tr.fol_idx) > 0:
            fk = tr.foliage_key
            if fk not in extra_fol_builders:
                extra_fol_builders[fk] = MeshBuilder(f"Tree3DFol_{fk}", plant_mats[fk])
            extra_fol_builders[fk].add_chunk(tr.fol_pos, tr.fol_nrm, tr.fol_uv, tr.fol_idx, tr.fol_col)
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
            base_i = proto_base_idx[tr.foliage_key]
            n_mod = 6 if tr.foliage_key == "pine" else 3
            bough_boost = 1.0 if tr.foliage_key == "pine" else 1.08
            for loc_i, pos, rot, scl in tr.boughs:
                instanced_nodes.append((base_i + (loc_i % n_mod), pos, rot, scl * bough_boost))

    # 5b. Seamless Background Forest Perimeter Ring (2 TLAS nodes per tree via ultra-lightweight crossed-card crown BLAS — zero naked horizon!)
    _bg_species_map = {
        "yosemite_valley":          ("ponderosa_pine",),
        "pnw_temperate_rainforest": ("coast_redwood", "incense_cedar"),
        "tropical_rainforest":      ("black_oak", "white_alder"),
        "alluvial_meander":         ("white_alder", "black_oak"),
        "coastal_bluff":            ("ponderosa_pine", "black_oak"),
        "alpine_cirque":            ("ponderosa_pine",),
        "savanna_steppe":           ("savanna_acacia",),
    }
    if spec.name in _bg_species_map and (not is_winter or spec.name == "alpine_cirque"):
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

            # Build exact sorted radial sampler from hor_chunk (7 rings x M perimeter rays)
            P_hor = hor_chunk[0]
            n_r_h = 7
            M_h = len(P_hor) // n_r_h
            if M_h >= 8 and n_r_h * M_h == len(P_hor):
                P_hr = P_hor.reshape(n_r_h, M_h, 3)
                ang0 = np.arctan2(P_hr[0, :, 2], P_hr[0, :, 0])
                order_a = np.argsort(ang0)
                ang_s = ang0[order_a]
                P_hrs = P_hr[:, order_a, :]
                r_dist_h = np.hypot(P_hrs[:, :, 0], P_hrs[:, :, 2])  # (7, M)
                y_dist_h = P_hrs[:, :, 1]

                def _sample_outer_y(px: float, pz: float) -> float:
                    ang_q = math.atan2(pz, px)
                    r_q = math.hypot(px, pz)
                    ia1 = int(np.searchsorted(ang_s, ang_q)) % M_h
                    ia0 = (ia1 - 1) % M_h
                    a0, a1 = float(ang_s[ia0]), float(ang_s[ia1])
                    if ia1 == 0:
                        a1 += 2.0 * math.pi
                    aq_adj = ang_q + (2.0 * math.pi if ang_q < a0 else 0.0)
                    ta = float(np.clip((aq_adj - a0) / max(a1 - a0, 1e-5), 0.0, 1.0))
                    r_prof = r_dist_h[:, ia0] * (1.0 - ta) + r_dist_h[:, ia1] * ta
                    y_prof = y_dist_h[:, ia0] * (1.0 - ta) + y_dist_h[:, ia1] * ta
                    return float(np.interp(r_q, r_prof, y_prof))

                # Emit 4 dense light-trapping background tree prototypes (crossed 3-card clusters: ~1.2-1.6 MB total!)
                # Odd prototypes add extra dark lower-skirt whorls (0.16..0.42 H) behind proud sunlit front trunks to seal 100% of horizon light!
                bg_protos: list[tuple[int, int]] = []
                for bi in range(4):
                    sp_b = bg_cands[bi % len(bg_cands)]
                    bk_b, fk_b = TREE_MATERIAL_MAP[sp_b]
                    b0_idx = proto_base_idx[fk_b]
                    is_dark_backer = (bi % 2 == 1)
                    if sp_b in ("ponderosa_pine", "incense_cedar", "coast_redwood"):
                        if is_dark_backer and spec.name in ("yosemite_valley", "pnw_temperate_rainforest"):
                            bh_m = float(rng.uniform(7.5, 11.5))
                            bdbh = 0.36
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

                    mat_bf = atlas_mats[fk_b] if fk_b in atlas_mats else proto_builders[b0_idx].mat_idx
                    mb_bf = MeshBuilder(f"BgTreeCrown_{bi}", mat_bf)
                    c_pts, c_nrm, c_uv, c_col, c_idx = [], [], [], [], []
                    v_off_bg = 0
                    # Collect ALL boughs (no stride skipping!) + 18 horizontal trunk-whorl stations respecting species crown start!
                    stations: list[tuple[int, list[float], list[float], float]] = list(tr_b.boughs)
                    if is_dark_backer and spec.name in ("yosemite_valley", "pnw_temperate_rainforest") and sp_b in ("ponderosa_pine", "incense_cedar", "coast_redwood"):
                        y_st0 = 0.20 * bh_m
                    else:
                        y_st0 = (0.34 * bh_m) if sp_b in ("ponderosa_pine", "coast_redwood", "savanna_acacia") else (0.26 * bh_m)
                    y_st1 = 0.94 * bh_m
                    for wi in range(18):
                        wf = wi / 17.0
                        wy_s = y_st0 + (y_st1 - y_st0) * wf
                        az_w = wi * 2.399963 + bi * 0.9
                        # Tight radial offset so zero cards ever appear detached from their trunk
                        r_off = float(rng.uniform(0.06, 0.55)) * (1.15 - 0.55 * wf)
                        w_pos = [math.cos(az_w) * r_off, wy_s, math.sin(az_w) * r_off]
                        w_rot = _yaw_quat(az_w)
                        w_scl = float(1.45 + 0.55 * (1.0 - wf))
                        stations.append((wi, w_pos, w_rot, w_scl))

                    by_min = 0.02 * bh_m
                    by_span = max(0.96 * bh_m, 1.0)
                    for b_k, (loc_i, pos_b, rot_b, scl_b) in enumerate(stations):
                        p_c = np.asarray(pos_b, np.float32)
                        h_f = float(np.clip((p_c[1] - by_min) / by_span, 0.0, 1.0))
                        # Harmonized deep emerald/olive background pine tint matching foreground 3D needles
                        if fk_b == "pine":
                            dark_mul = (0.76 if h_f < 0.30 else 0.88) if is_dark_backer else 1.0
                            t_lo = np.array([0.28 + 0.24 * h_f, 0.36 + 0.28 * h_f, 0.24 + 0.16 * h_f], np.float32) * dark_mul
                            t_hi = np.array([0.42 + 0.24 * h_f, 0.54 + 0.26 * h_f, 0.32 + 0.16 * h_f], np.float32) * dark_mul
                        else:
                            t_lo = np.array([0.44 + 0.28 * h_f, 0.54 + 0.30 * h_f, 0.40 + 0.22 * h_f], np.float32)
                            t_hi = np.array([0.64 + 0.28 * h_f, 0.76 + 0.26 * h_f, 0.52 + 0.20 * h_f], np.float32)
                        cw_cap = 2.65 if (is_dark_backer and h_f < 0.35) else 2.35
                        card_w = float(np.clip((1.62 if (is_dark_backer and h_f < 0.35) else 1.42) * float(scl_b), 1.45, cw_cap))
                        card_l = card_w * 1.08
                        card_h = card_w * 0.16
                        ax_base = _rot_vec_by_quat(np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32), rot_b)
                        fwd_b, side_b, up_b = ax_base[0], ax_base[1], ax_base[2]
                        # 3 crossed arched 3x2 foliage cards (12 tris per station -> thick opaque horizon wall!)
                        for cross_i in range(3):
                            quad_idx = int((loc_i + b_k + cross_i) % 4)
                            qx = (quad_idx % 2) * 0.5
                            qy = (quad_idx // 2) * 0.5
                            u_min = (qx + 0.056) if (quad_idx == 2) else (qx + 0.015)
                            u_max = qx + 0.485
                            v_top, v_bot = qy + 0.015, qy + 0.485
                            if cross_i == 0:
                                f_ax, s_ax, u_ax = fwd_b, side_b, up_b
                            elif cross_i == 1:
                                f_ax, s_ax, u_ax = side_b, up_b, fwd_b
                            else:
                                ca6, sa6 = 0.5, 0.866
                                f_ax = fwd_b * ca6 + side_b * sa6
                                s_ax = -fwd_b * sa6 + side_b * ca6
                                u_ax = up_b
                            for ti, t in enumerate((0.0, 0.5, 1.0)):
                                arch_y = card_h * (math.sin(t * math.pi) * 0.78 - 0.22 * t * t)
                                c_row = t_lo * (1.0 - t) + t_hi * t
                                v_uv = v_bot * (1.0 - t) + v_top * t
                                for si, s in enumerate((-1.0, 1.0)):
                                    pt = p_c + f_ax * ((t - 0.45) * card_l) + s_ax * (s * 0.5 * card_w) + u_ax * arch_y
                                    nv = pt.copy()
                                    nv[1] -= 0.42 * bh_m
                                    nl = max(float(np.linalg.norm(nv)), 1e-5)
                                    n_out = nv / nl * 0.65 + np.array([0.0, 0.76, 0.0], np.float32) * 0.35
                                    n_out /= max(float(np.linalg.norm(n_out)), 1e-5)
                                    c_pts.append(pt)
                                    c_nrm.append(n_out)
                                    c_uv.append([u_min if si == 0 else u_max, v_uv])
                                    c_col.append([float(c_row[0]), float(c_row[1]), float(c_row[2]), 1.0])
                            for ti in range(2):
                                a0 = v_off_bg + ti * 2
                                c_idx.extend([a0, a0 + 1, a0 + 3, a0, a0 + 3, a0 + 2])
                            v_off_bg += 6
                    if c_idx:
                        mb_bf.add_chunk(
                            np.asarray(c_pts, np.float32), np.asarray(c_nrm, np.float32),
                            np.asarray(c_uv, np.float32), np.asarray(c_idx, np.uint32),
                            np.asarray(c_col, np.float32),
                        )
                    idx_f = len(proto_builders)
                    proto_builders.append(mb_bf)
                    bg_protos.append((idx_w, idx_f))

                n_bg_tgt = 320 if spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest") else 120
                r_min_bg = 0.49 * state.extent_m + 0.5
                r_max_bg = 0.98 * state.extent_m
                placed_bg = 0
                for _ in range(n_bg_tgt * 5):
                    if placed_bg >= n_bg_tgt:
                        break
                    az_bg = float(rng.uniform(0.0, 2.0 * math.pi))
                    rad_bg = math.sqrt(float(rng.uniform(r_min_bg * r_min_bg, r_max_bg * r_max_bg)))
                    bx_p = math.cos(az_bg) * rad_bg
                    bz_p = math.sin(az_bg) * rad_bg
                    by_p = _sample_outer_y(bx_p, bz_p)
                    if is_open_sea and by_p <= water_y_ref + 1.2:
                        continue
                    if len(bg_protos) >= 4:
                        iw_p, if_p = bg_protos[(placed_bg % 2) * 2] if rad_bg < 0.56 * state.extent_m else bg_protos[(placed_bg % 2) * 2 + 1]
                    else:
                        iw_p, if_p = bg_protos[placed_bg % len(bg_protos)]
                    rot_bg = _yaw_quat(float(rng.uniform(0.0, 6.283)))
                    scl_bg = float(rng.uniform(0.95, 1.36))
                    instanced_nodes.append((iw_p, [bx_p, by_p - 0.15, bz_p], rot_bg, scl_bg))
                    instanced_nodes.append((if_p, [bx_p, by_p - 0.15, bz_p], rot_bg, scl_bg))
                    placed_bg += 1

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
                C_use = C.copy()
                dorm = np.array([0.54, 0.44, 0.28], np.float32)
                C_use[:, :3] = C_use[:, :3] * (1.0 - 0.58) + dorm * 0.58
                sn_d = np.clip((N[:, 1] - 0.55) / 0.35, 0.0, 1.0)
                C_use[:, :3] = C_use[:, :3] * (1.0 - 0.45 * sn_d[:, None]) + np.array([0.78, 0.82, 0.88], np.float32) * (0.45 * sn_d[:, None])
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

    for ind in state.individuals:
        if ind.is_canopy or not ind.alive or ind.species not in under_proto_groups:
            continue
        if is_winter and ind.species == "wildflower_clusters":
            continue
        vars_list = under_proto_groups[ind.species]
        p_ids = vars_list[ind.seed % len(vars_list)]
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        rot = _yaw_quat(yaw)
        yg_u, _ = sample_grid_barycentric(H_hi, state.extent_m, ind.x, ind.z)
        y_pos = (
            max(water_y_ref, yg_u + (spec.creek_depth_m * 0.65 if spec.creek_mode else 0.0)) + 0.015
            if ind.species == "water_lily_pads"
            else (yg_u - 0.018)
        )
        nat_h = under_native_h.get(ind.species, 0.50)
        if ind.species == "water_lily_pads":
            base_scl = float(rng.uniform(0.95, 1.45))
        elif ind.species in ("bracken_fern", "bunchgrass"):
            # Keep faceted fern & grass clumps natural knee-height (0.38..0.64 m) so ground macro looks crisp & delicate!
            base_scl = float(np.clip(min(ind.height_m, 0.62) / nat_h, 0.75, 1.85))
        else:
            # Exact 1:1 m physical height scaling against each prototype's measured native mesh height!
            base_scl = float(np.clip(ind.height_m / nat_h, 0.55, 2.4))
        for pid in p_ids:
            instanced_nodes.append((pid, [ind.x, y_pos, ind.z], rot, base_scl))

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

        # A. Curvature-Adaptive 3-Tier Meadow / Steppe Grass Hierarchy (40cm -> 20cm -> rooted tiller, minimax <= 4 mm!)
        gc_root_errors: list[float] = []
        gc_tier_counts = {"grass_t0": 0, "grass_t1": 0, "grass_t2": 0, "herb_t0": 0, "herb_t1": 0}
        if use_ground_grass_carpet and "grass_blade_cuticle" in plant_mats:
            if spec.name == "savanna_steppe":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (1.15, 0.94, 0.44), (0.16, 0.42), 0.78, 3600
            elif is_winter or spec.name == "arctic_tundra_fjord":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.82, 0.72, 0.48), (0.10, 0.26), 0.72, 750
            elif spec.name == "yosemite_valley":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (1.02, 0.96, 0.50), (0.12, 0.34), 0.68, 3400
            elif spec.name in ("pnw_temperate_rainforest", "tropical_rainforest", "alluvial_meander"):
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.82, 1.00, 0.54), (0.14, 0.36), 0.22, 2600
            elif spec.name == "coastal_bluff":
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (1.02, 0.94, 0.54), (0.12, 0.32), 0.58, 2000
            else:
                g_tint_gc, g_h_rng, g_dry_gc, g_target = (0.96, 0.90, 0.58), (0.12, 0.32), 0.52, 1200

            g_t0, g_t1, g_t2 = build_grass_hierarchy_prototypes(seed=810, tint_rgb=g_tint_gc, height_range=g_h_rng, dry_frac=g_dry_gc)
            g_bases: list[int] = []
            for t_list in (g_t0, g_t1, g_t2):
                g_bases.append(len(proto_builders))
                for gp in t_list:
                    mb_gc = MeshBuilder(gp.name, plant_mats["grass_blade_cuticle"])
                    mb_gc.add_chunk(gp.pos, gp.nrm, gp.uv, gp.idx, gp.col)
                    proto_builders.append(mb_gc)

            placed_g = 0
            for _ in range(g_target * 10):
                if placed_g >= g_target:
                    break
                gx_p = float(rng.uniform(-half_e * 0.94, half_e * 0.94))
                gz_p = float(rng.uniform(-half_e * 0.94, half_e * 0.94))
                iz, ix = _grid_idx(gx_p, gz_p)
                if state.slope_deg[iz, ix] > 28.0 or state.water_mask[iz, ix] > 0.22 or state.soil_depth_m[iz, ix] < 0.06:
                    continue
                if state.snow_mask is not None and state.snow_mask[iz, ix] > 0.68:
                    continue
                par_v = float(state.par_ground[iz, ix])
                moist_v = float(state.soil_moisture_eff[iz, ix])
                lai_v = float(state.canopy_lai[iz, ix])
                if spec.name == "savanna_steppe":
                    prob = 0.92
                elif spec.name == "yosemite_valley":
                    # Emergent light-driven density: dense golden/olive fescue in sun openings, sparse sedge under deep shade
                    prob = float(np.clip(0.14 + 0.78 * par_v * max(0.12, 1.0 - lai_v / 2.2), 0.08, 0.96))
                else:
                    prob = float(np.clip(0.36 + 0.42 * moist_v + 0.35 * par_v, 0.16, 0.95))
                if rng.random() > prob:
                    continue
                scl_g = float(rng.uniform(0.84, 1.24))
                yaw_g = float(rng.uniform(0.0, 6.283))
                emitted = compile_adaptive_ground_placement(
                    [g_t0, g_t1, g_t2], g_bases, gx_p, gz_p, yaw_g, scl_g,
                    H_hi, state.extent_m, sample_grid_barycentric_batch, rng, max_err_m=0.004,
                )
                for tier_i, p_idx, pos_e, quat_e, scl_e, err_e in emitted:
                    instanced_nodes.append((p_idx, pos_e, quat_e, scl_e))
                    gc_root_errors.append(err_e)
                    gc_tier_counts[f"grass_t{tier_i}"] += 1
                placed_g += 1

        # A2. Curvature-Adaptive 2-Tier Creeping Woodland Herb Mats (reuses grass_blade_cuticle — zero extra image MB!)
        _herb_targets = {
            "yosemite_valley":          1800,
            "pnw_temperate_rainforest": 1500,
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
            n_hb_tgt = _herb_targets[spec.name]
            placed_hb = 0
            for _ in range(n_hb_tgt * 10):
                if placed_hb >= n_hb_tgt:
                    break
                hx_p = float(rng.uniform(-half_e * 0.94, half_e * 0.94))
                hz_p = float(rng.uniform(-half_e * 0.94, half_e * 0.94))
                iz, ix = _grid_idx(hx_p, hz_p)
                if state.slope_deg[iz, ix] > 28.0 or state.water_mask[iz, ix] > 0.20 or state.soil_depth_m[iz, ix] < 0.06:
                    continue
                if state.snow_mask is not None and state.snow_mask[iz, ix] > 0.65:
                    continue
                par_v = float(state.par_ground[iz, ix])
                moist_v = float(state.soil_moisture_eff[iz, ix])
                prob_hb = float(np.clip(0.18 + 0.55 * moist_v + 0.32 * par_v, 0.10, 0.95))
                if rng.random() > prob_hb:
                    continue
                scl_hb = float(rng.uniform(0.85, 1.28))
                yaw_hb = float(rng.uniform(0.0, 6.283))
                emitted_h = compile_adaptive_ground_placement(
                    [h_t0, h_t1], h_bases, hx_p, hz_p, yaw_hb, scl_hb,
                    H_hi, state.extent_m, sample_grid_barycentric_batch, rng, max_err_m=0.004,
                )
                for tier_i, p_idx, pos_e, quat_e, scl_e, err_e in emitted_h:
                    instanced_nodes.append((p_idx, pos_e, quat_e, scl_e))
                    gc_root_errors.append(err_e)
                    gc_tier_counts[f"herb_t{tier_i}"] += 1
                placed_hb += 1

        # B. Angular Cleaved 3D Scree Pebbles, Embedded Fieldstones & Kopje Boulders (reuses mat_boulder / boulder_protos)
        if mat_boulder is not None:
            pb_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_ground_pebble_cluster_variants(spec.boulder_mat, 4, seed=830)):
                mb_pb = MeshBuilder(f"GroundPebbles_{vi}", mat_boulder)
                mb_pb.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_pb)
            n_peb_tgt = 900 if spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "red_rock_desert", "savanna_steppe") else 650
            placed_p = 0
            for _ in range(n_peb_tgt * 5):
                if placed_p >= n_peb_tgt:
                    break
                px_p = float(rng.uniform(-half_e * 0.92, half_e * 0.92))
                pz_p = float(rng.uniform(-half_e * 0.92, half_e * 0.92))
                iz, ix = _grid_idx(px_p, pz_p)
                sl_v = float(state.slope_deg[iz, ix])
                if sl_v > 35.0:
                    continue
                near_cliff = 1.0 if 14.0 <= sl_v <= 35.0 else 0.0
                near_creek = 1.0 if (state.water_mask[iz, ix] > 0.08 or state.flow_accum[iz, ix] > fl_q90 * 0.55) else 0.0
                if rng.random() > (0.18 + 0.55 * near_cliff + 0.55 * near_creek):
                    continue
                py_p, _ = sample_grid_barycentric(H_hi, state.extent_m, px_p, pz_p)
                instanced_nodes.append((pb_base + (placed_p % 4), [px_p, py_p, pz_p], _slope_align_quat(px_p, pz_p, float(rng.uniform(0.0, 6.283))), float(rng.uniform(0.75, 1.55))))
                placed_p += 1

            if boulder_protos:
                # 55 embedded weathered meadow/forest-edge fieldstones (sunk 42% so grass wraps cleanly around them)
                placed_fs = 0
                for _ in range(55 * 10):
                    if placed_fs >= 55:
                        break
                    fx_p = float(rng.uniform(-half_e * 0.88, half_e * 0.88))
                    fz_p = float(rng.uniform(-half_e * 0.88, half_e * 0.88))
                    iz, ix = _grid_idx(fx_p, fz_p)
                    if state.slope_deg[iz, ix] > 24.0 or state.water_mask[iz, ix] > 0.12:
                        continue
                    scl_fs = float(rng.uniform(0.35, 1.35))
                    fy_g, _ = sample_grid_barycentric(H_hi, state.extent_m, fx_p, fz_p)
                    instanced_nodes.append((boulder_protos[placed_fs % len(boulder_protos)], [fx_p, fy_g - 0.22 * scl_fs, fz_p], _slope_align_quat(fx_p, fz_p, float(rng.uniform(0.0, 6.283))), scl_fs))
                    placed_fs += 1
                # Savanna: 45 larger cleaved granite kopje boulders (1.2-3.4 m) capping tor silhouettes
                if spec.name == "savanna_steppe":
                    kopje_thr = h_min + 0.45 * h_span
                    placed_kp = 0
                    for _ in range(45 * 24):
                        if placed_kp >= 45:
                            break
                        kx_p = float(rng.uniform(-half_e * 0.88, half_e * 0.88))
                        kz_p = float(rng.uniform(-half_e * 0.88, half_e * 0.88))
                        ky_g, _ = sample_grid_barycentric(H_hi, state.extent_m, kx_p, kz_p)
                        if ky_g < kopje_thr:
                            continue
                        scl_kp = float(rng.uniform(1.2, 3.4))
                        instanced_nodes.append((boulder_protos[placed_kp % len(boulder_protos)], [kx_p, ky_g - 0.28 * scl_kp, kz_p], _slope_align_quat(kx_p, kz_p, float(rng.uniform(0.0, 6.283))), scl_kp))
                        placed_kp += 1

        # C. Gnarled 3D Fallen Deadwood & Twigs (reuses active bark_mats, clustered near trees/snags/logs!)
        can_pos = [(ind.x, ind.z) for ind in state.individuals if ind.is_canopy]
        if can_pos and bark_mats:
            dw_mat = next(iter(bark_mats.values()))
            dw_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_fallen_deadwood_variants(4, seed=820)):
                mb_dw = MeshBuilder(f"GroundDeadwood_{vi}", dw_mat)
                mb_dw.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_dw)
            is_forest = spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest", "alluvial_meander")
            n_dw_tgt = 620 if is_forest else 200
            placed_dw = 0
            for _ in range(n_dw_tgt * 5):
                if placed_dw >= n_dw_tgt:
                    break
                tx, tz = can_pos[int(rng.integers(0, len(can_pos)))]
                rr = float(rng.exponential(3.8 if is_forest else 3.0)) + 0.8
                az = float(rng.uniform(0.0, 6.283))
                wx_p, wz_p = tx + math.cos(az) * rr, tz + math.sin(az) * rr
                if abs(wx_p) > half_e * 0.92 or abs(wz_p) > half_e * 0.92:
                    continue
                iz, ix = _grid_idx(wx_p, wz_p)
                if state.slope_deg[iz, ix] > 28.0 or state.water_mask[iz, ix] > 0.30:
                    continue
                wy_g, _ = sample_grid_barycentric(H_hi, state.extent_m, wx_p, wz_p)
                instanced_nodes.append((dw_base + (placed_dw % 4), [wx_p, wy_g - 0.008, wz_p], _slope_align_quat(wx_p, wz_p, float(rng.uniform(0.0, 6.283))), float(rng.uniform(0.68, 1.35))))
                placed_dw += 1

        # D. 3D Fallen Pine-Needle Duff & Leaf-Litter Micro-Clumps beneath Forest Canopies (0 extra image MB!)
        if spec.name in ("yosemite_valley", "pnw_temperate_rainforest", "tropical_rainforest", "alluvial_meander"):
            duff_mat = plant_mats.get("pine_needle_cuticle", plant_mats.get("grass_blade_cuticle", mat_terrain))
            nd_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_fallen_needle_duff_variants(4, seed=845)):
                mb_nd = MeshBuilder(f"GroundNeedleDuff_{vi}", duff_mat)
                mb_nd.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_nd)
            placed_nd = 0
            n_nd_tgt = 1400 if spec.name in ("yosemite_valley", "pnw_temperate_rainforest") else 650
            for _ in range(n_nd_tgt * 6):
                if placed_nd >= n_nd_tgt:
                    break
                lx_p = float(rng.uniform(-half_e * 0.90, half_e * 0.90))
                lz_p = float(rng.uniform(-half_e * 0.90, half_e * 0.90))
                iz, ix = _grid_idx(lx_p, lz_p)
                if state.slope_deg[iz, ix] > 26.0 or state.water_mask[iz, ix] > 0.18:
                    continue
                lai_v = float(state.canopy_lai[iz, ix])
                if rng.random() > float(np.clip(lai_v / 1.4, 0.06, 0.98)):
                    continue
                ly_g, _ = sample_grid_barycentric(H_hi, state.extent_m, lx_p, lz_p)
                instanced_nodes.append((nd_base + (placed_nd % 4), [lx_p, ly_g - 0.001, lz_p], _slope_align_quat(lx_p, lz_p, float(rng.uniform(0.0, 6.283))), float(rng.uniform(0.85, 1.45))))
                placed_nd += 1

            lm_base = len(proto_builders)
            for vi, (P, N, U, C, I) in enumerate(build_fallen_leaf_mound_variants(4, seed=840, is_atlas=False)):
                mb_lm = MeshBuilder(f"GroundLeafMound_{vi}", mat_terrain)
                mb_lm.add_chunk(P, N, U, I, C)
                proto_builders.append(mb_lm)
            placed_lm = 0
            n_lm_tgt = 520
            for _ in range(n_lm_tgt * 5):
                if placed_lm >= n_lm_tgt:
                    break
                lx_p = float(rng.uniform(-half_e * 0.90, half_e * 0.90))
                lz_p = float(rng.uniform(-half_e * 0.90, half_e * 0.90))
                iz, ix = _grid_idx(lx_p, lz_p)
                if state.slope_deg[iz, ix] > 26.0 or state.water_mask[iz, ix] > 0.18:
                    continue
                if state.canopy_lai[iz, ix] < 0.12 and rng.random() > 0.25:
                    continue
                ly_g, _ = sample_grid_barycentric(H_hi, state.extent_m, lx_p, lz_p)
                instanced_nodes.append((lm_base + (placed_lm % 4), [lx_p, ly_g - 0.004, lz_p], _slope_align_quat(lx_p, lz_p, float(rng.uniform(0.0, 6.283))), float(rng.uniform(0.80, 1.45))))
                placed_lm += 1

        groundcover_root_audit = audit_groundcover_root_contacts(gc_root_errors, max_allowed_mm=5.0)
        groundcover_root_audit["tier_counts"] = gc_tier_counts
    else:
        groundcover_root_audit = audit_groundcover_root_contacts([], max_allowed_mm=5.0)
        groundcover_root_audit["tier_counts"] = {}

    # 7. Write Real-Scale 1:1 m World GLB & Compute Collision-Free 6-Perspective Cameras (Including INSIDE Views!)
    tag = f"{spec.name}_{state.season}" if state.season != "summer" else spec.name
    glb_path = out_dir / f"{tag}_world_1to1.glb"
    glb_info = write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)
    glb_audit = audit_world_glb_integrity(glb_path)

    can_alive = [ind for ind in state.individuals if ind.is_canopy and ind.alive]
    can_dead = [ind for ind in state.individuals if ind.is_canopy and not ind.alive and not ind.is_nurse_log]
    und_alive = [ind for ind in state.individuals if not ind.is_canopy and ind.alive]
    t_xz = np.array([[ind.x, ind.z] for ind in can_alive], np.float32) if can_alive else np.zeros((0, 2), np.float32)
    t_h = np.array([ind.height_m for ind in can_alive], np.float32) if can_alive else np.zeros((0,), np.float32)
    t_dbh = np.array([ind.dbh_m for ind in can_alive], np.float32) if can_alive else np.zeros((0,), np.float32)
    d_xz = np.array([[ind.x, ind.z] for ind in can_dead], np.float32) if can_dead else np.zeros((0, 2), np.float32)
    u_xz = np.array([[ind.x, ind.z] for ind in und_alive], np.float32) if und_alive else np.zeros((0, 2), np.float32)

    t_sp = [ind.species for ind in can_alive]
    title_full = f"{spec.title} ({state.season.title()})" if state.season != "summer" else spec.title
    raw_cams = compute_biome_six_views(
        state.height_m, state.extent_m,
        water_mask=state.water_mask, tree_xz=t_xz, tree_h=t_h, tree_dbh=t_dbh, understory_xz=u_xz,
        dead_xz=d_xz, tree_species=t_sp, par_ground=state.par_ground, biome_title=title_full, spp_overview=spp_overview, spp_inside=spp_inside,
    )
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

    # Select lighting rig (seasonal override for autumn/winter!)
    light_key = "winter_crisp" if state.season == "winter" else ("autumn_gold" if state.season == "autumn" else spec.light_preset)
    light = WORLD_LIGHTS[light_key]
    raw_dir = out_dir / f"raw_{tag}"
    shot_tuples = [
        (c.key, c.pos_yup, c.target_yup, c.focal_mm, raw_dir / f"{i:02d}_{c.key}.png", c.spp, c.weather_cmd, c.cloud_cover_override)
        for i, c in enumerate(cams)
    ]
    run_world_rt_shots(glb_path, light, shot_tuples, width=render_size[0], height=render_size[1])

    sheet_path = save_multiview_sheet(
        [(c.label, shot_tuples[i][4]) for i, c in enumerate(cams)],
        out_dir / f"{tag}_6views_3d.png",
        cols=3, tile_size=(720, 450),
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
