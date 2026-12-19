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
from simulature.matter.bark import BarkRecipe, generate_bark_pbr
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


def ensure_material_pack(cache_dir: Path, stem: str, res: int = 1024) -> Path:
    """Ensure a Simulature CUDA material triplet exists in `cache_dir` (synthesizing on GPU once and caching)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if (cache_dir / f"{stem}_albedo.png").is_file() and (cache_dir / f"{stem}_normal.png").is_file():
        return cache_dir
    fn = _MATERIAL_GENERATORS[stem]
    # `architectural.py` generators (`coastal_sand`, `asphalt_weathered`, `concrete_broom`) accept `(out_dir, res=...)`
    fn(cache_dir, res=res)
    return cache_dir


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _compact_indexed_mesh(
    P: np.ndarray, N: np.ndarray, U: np.ndarray, C: np.ndarray, tri: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    used, inv = np.unique(tri.reshape(-1), return_inverse=True)
    return P[used].astype(np.float32), N[used].astype(np.float32), U[used].astype(np.float32), inv.astype(np.uint32), C[used].astype(np.float32)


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
        yg = sample_height_yup(H_m, extent_m, cx, cz)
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


def _synthesize_aperiodic_cliff_pbr(
    mat_cache: Path, rock_stem: str, biome_name: str, res: int = 768,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Build a seamless aperiodic macro-cliff PBR pack eliminating small-tile crack-grid wallpaper."""
    def _load(suffix: str) -> np.ndarray:
        return np.asarray(Image.open(mat_cache / f"{rock_stem}_{suffix}.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    alb_s = _load("albedo")
    alb_lin = np.where(alb_s <= 0.04045, alb_s / 12.92, np.power(np.maximum((alb_s + 0.055) / 1.055, 1e-6), 2.4)).astype(np.float32)
    nrm_src = _load("normal") * 2.0 - 1.0
    mr_src = _load("mr")

    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32), indexing="ij")
    ang_x = xx * (2.0 * math.pi)
    ang_y = yy * (2.0 * math.pi)
    is_strat = any(k in rock_stem for k in ("sandstone", "slickrock", "travertine"))

    # Smooth periodic blend mask (breaks any grid alignment!)
    w_raw = 0.5 + 0.34 * np.sin(ang_x * 2.0 + 0.4) * np.cos(ang_y * 3.0 - 0.7) + 0.24 * np.sin(ang_x * 5.0 - ang_y * 4.0 + 1.2)
    w_b = np.clip((w_raw - 0.26) / 0.48, 0.0, 1.0).astype(np.float32)
    w_b = (w_b * w_b * (3.0 - 2.0 * w_b))[..., None]

    if is_strat:
        # Preserve horizontal bedding: blend layer A with X-flipped shifted layer B
        u_a, v_a = xx * 3.0, yy * 3.0
        u_b, v_b = xx * 5.0 + 0.43, yy * 4.0 + 0.29
        alb_b_src = alb_lin[:, ::-1, :]
        nrm_b_src = nrm_src[:, ::-1, :].copy()
        nrm_b_src[..., 0] = -nrm_b_src[..., 0]
        mr_b_src = mr_src[:, ::-1, :]
        alb = _sample_periodic_rgb(alb_lin, u_a, v_a) * (1.0 - w_b) + _sample_periodic_rgb(alb_b_src, u_b, v_b) * w_b
        nrm = _sample_periodic_rgb(nrm_src, u_a, v_a) * (1.0 - w_b) + _sample_periodic_rgb(nrm_b_src, u_b, v_b) * w_b
        mr  = _sample_periodic_rgb(mr_src, u_a, v_a) * (1.0 - w_b) + _sample_periodic_rgb(mr_b_src, u_b, v_b) * w_b
        # Subtle macro horizontal sedimentary color bands (+-12%) + vertical varnish/seepage streaks (-18%)
        band = 1.0 + 0.12 * (0.6 * np.sin(ang_y * 3.0 + 0.35 * np.sin(ang_x * 2.0)) + 0.4 * np.cos(ang_y * 7.0 - 0.5))
        streak_n = np.clip(0.5 + 0.5 * (0.55 * np.sin(ang_x * 9.0 + 0.6) + 0.45 * np.sin(ang_x * 19.0 - 1.1)), 0.0, 1.0)
        streak = 1.0 - 0.18 * (streak_n ** 3.2) * (0.65 + 0.35 * np.cos(ang_y * 2.0 + 0.4))
        alb = alb * (band * streak)[..., None]
        mr[..., 1] = np.clip(mr[..., 1] + 0.05 * (1.0 - streak), 0.12, 0.96)
    else:
        # Massive plutonic/volcanic rock: blend layer A with 90-deg rotated shifted layer B
        u_a, v_a = xx * 4.0, yy * 4.0
        u_b, v_b = xx * 6.0 + 0.37, yy * 6.0 + 0.61
        alb_b_src = np.rot90(alb_lin, k=1)
        nrm_b_src = np.rot90(nrm_src, k=1).copy()
        nx_r = -nrm_b_src[..., 1].copy()
        ny_r = nrm_b_src[..., 0].copy()
        nrm_b_src[..., 0] = nx_r
        nrm_b_src[..., 1] = ny_r
        mr_b_src = np.rot90(mr_src, k=1)
        alb = _sample_periodic_rgb(alb_lin, u_a, v_a) * (1.0 - w_b) + _sample_periodic_rgb(alb_b_src, u_b, v_b) * w_b
        nrm = _sample_periodic_rgb(nrm_src, u_a, v_a) * (1.0 - w_b) + _sample_periodic_rgb(nrm_b_src, u_b, v_b) * w_b
        mr  = _sample_periodic_rgb(mr_src, u_a, v_a) * (1.0 - w_b) + _sample_periodic_rgb(mr_b_src, u_b, v_b) * w_b
        # Vertical dark mineral/water seepage streaks + macro exfoliation/lichen tone variation (+-12%)
        col_n = np.clip(0.5 + 0.5 * (0.45 * np.sin(ang_x * 6.0 + 0.3) + 0.35 * np.sin(ang_x * 13.0 - 0.8) + 0.20 * np.cos(ang_x * 23.0 + 1.5)), 0.0, 1.0)
        seep = 1.0 - 0.24 * (col_n ** 3.0) * (0.55 + 0.45 * np.sin(ang_y * 2.0 + 0.8 * np.sin(ang_x * 3.0)))
        exfol = 1.0 + 0.12 * np.sin(ang_x * 2.0 - ang_y * 3.0 + 0.4) * np.cos(ang_y * 2.0 + 0.6)
        alb = alb * (seep * exfol)[..., None]
        mr[..., 1] = np.clip(mr[..., 1] + 0.06 * (1.0 - seep), 0.16, 0.96)

    if biome_name == "red_rock_desert":
        alb = np.clip(alb * 0.78 + np.array([0.085, 0.038, 0.020], np.float32), 0.04, 0.88)
    else:
        alb = np.clip(alb, 0.02, 0.88)

    nlen = np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    nrm_u8 = (np.clip(nrm / nlen * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8)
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
    if spec.name == "urban_street_courtyard":
        splat_res = min(tex_res_terrain, 2048)
        splat = _synthesize_urban_street_pbr(tile_packs, res=splat_res)
        terr_alb_lin = splat["albedo_lin"]
        tex_res_terrain = splat_res
    else:
        if spec.target_canopy_cap >= 110 or (len(spec.canopy_species) + len(spec.understory_species) >= 9):
            tex_res_terrain = min(tex_res_terrain, 1280)
        splat_rep = 14.0 if spec.name == "red_rock_desert" else 26.0
        splat = synthesize_terrain_splat_pbr(
            state.height_m, state.flow_accum, state.water_depth_m, dx,
            tex_res=tex_res_terrain, biome=spec.name, season=state.season,
            snow_mask=state.snow_mask, wildfire_scar=state.wildfire_scar,
            material_tiles=tile_packs, tile_rep=splat_rep, submerged_bed_only=True,
        )
        # Path-traced Vulkan RT already computes real canopy shadows; avoid double-darkening albedo!
        terr_alb_lin = np.clip(splat["albedo_lin"], 0.0, 0.90)

    terr_audit = audit_terrain_pbr_physics(splat)

    materials: list[dict] = []
    images_png: list[bytes] = []

    # Register Terrain Material
    terr_alb_im = Image.fromarray(lin_to_srgb_u8(terr_alb_lin), mode="RGB")
    terr_nrm_im = Image.fromarray((np.clip(splat["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    terr_mr = np.dstack([
        (np.clip(splat["ao"], 0.0, 1.0) * 255.0).round().astype(np.uint8),
        (np.clip(splat["roughness"], 0.06, 0.96) * 255.0).round().astype(np.uint8),
        np.zeros((tex_res_terrain, tex_res_terrain), dtype=np.uint8),
    ])
    mat_terrain = register_pbr_material(materials, images_png, f"Terrain_{spec.name}", terr_alb_im, terr_nrm_im, Image.fromarray(terr_mr, "RGB"), normal_scale=1.0)

    # Pre-split terrain into Ground + world-space triplanar Cliffs so mat_cliff is registered ONLY when needed
    is_strat_rock = any(k in spec.rock_mat for k in ("sandstone", "slickrock", "travertine"))
    cliff_tile_m = 11.0 if is_strat_rock else 14.0
    gnd_chunk, cliff_chunk = _build_terrain_core_split_1to1(
        state.height_m, state.extent_m, upsample=2, strata_period_m=3.2, cliff_tile_m=cliff_tile_m,
        allow_cliffs=(spec.name != "urban_street_courtyard"),
    )
    mat_cliff: int | None = None
    if cliff_chunk is not None:
        cl_alb, cl_nrm, cl_mr = _synthesize_aperiodic_cliff_pbr(mat_cache, spec.rock_mat, spec.name, res=768)
        mat_cliff = register_pbr_material(materials, images_png, f"TerrainCliffs_{spec.rock_mat}", cl_alb, cl_nrm, cl_mr, normal_scale=0.95)

    # Register Seamless World-Space Tiled Horizon Surround Material (reuse aperiodic mat_cliff when matching!)
    hor_stem = (
        "alpine_snow_crust_2k"
        if (state.snow_mask is not None and float(state.snow_mask.mean()) > 0.35)
        else (
            spec.rock_mat
            if spec.name in ("red_rock_desert", "yosemite_valley", "alpine_cirque", "volcanic_basalt_field", "tropical_rainforest")
            else spec.ground_mat
        )
    )
    if mat_cliff is not None and hor_stem == spec.rock_mat:
        mat_horizon = mat_cliff
        hor_tile_m = cliff_tile_m
    else:
        hor_tile_m = 4.5
        h_alb_im = Image.open(mat_cache / f"{hor_stem}_albedo.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        if spec.name == "red_rock_desert":
            ha = (np.asarray(h_alb_im, np.float32) / 255.0) ** 2.2
            ha = np.clip(ha * 0.78 + np.array([0.085, 0.038, 0.020], np.float32), 0.04, 0.88)
            h_alb_im = Image.fromarray(lin_to_srgb_u8(ha), "RGB")
        elif spec.name == "savanna_steppe":
            ha = (np.asarray(h_alb_im, np.float32) / 255.0) ** 2.2
            ha = np.clip(ha * np.array([1.22, 0.98, 0.62], np.float32), 0.0, 0.90)
            h_alb_im = Image.fromarray(lin_to_srgb_u8(ha), "RGB")
        h_nrm_im = Image.open(mat_cache / f"{hor_stem}_normal.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        h_mr_im  = Image.open(mat_cache / f"{hor_stem}_mr.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        mat_horizon = register_pbr_material(materials, images_png, f"TerrainHorizon_{spec.name}", h_alb_im, h_nrm_im, h_mr_im, normal_scale=0.85)

    # Pre-compute rockfall talus placements and register crisp 512x512 boulder rock grain directly
    rock_placements = (
        simulate_rockfall_talus(
            state.height_m, state.slope_deg, state.flow_accum, state.water_mask, state.extent_m,
            n_rocks=65, seed=8800,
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
        mat_boulder = register_pbr_material(materials, images_png, f"Boulder_{spec.boulder_mat}", b_alb, b_nrm, b_mr, normal_scale=0.95, **b_opt)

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
    bark_mats: dict[str, int] = {}
    for bk in bark_keys:
        bsub = bark_cache / bk
        if not (bsub / "basecolor.png").is_file():
            generate_bark_pbr(BarkRecipe(species=bk, res=512, seed=404 + abs(hash(bk)) % 97), bsub)
        alb = Image.open(bsub / "basecolor.png").convert("RGB")
        nrm = Image.open(bsub / "normalGL.png").convert("RGB")
        mr = Image.merge("RGB", (Image.open(bsub / "ao.png").convert("L"), Image.open(bsub / "roughness.png").convert("L"), Image.new("L", alb.size, 0)))
        bark_mats[bk] = register_pbr_material(materials, images_png, f"Bark_{bk}", alb, nrm, mr, normal_scale=0.95)

    # Load botanical foliage atlases & cuticle PBR maps ONLY for active non-dropped species (zero unused images!)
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
        "ponderosa_pine":      ("pine_needle_cuticle",),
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
    for sp_k in list(active_trees) + list(active_legacy_under) + list(active_plants):
        needed_plant_pbr.update(_plant_to_pbr_keys.get(sp_k, ()))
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

    atlas_mats: dict[str, int] = {}
    for tag in sorted(needed_atlas_keys):
        ab, nb = all_atl[tag]
        alb = _season_tint_rgba(Image.open(io.BytesIO(ab)).convert("RGBA"), tag)
        nrm = Image.open(io.BytesIO(nb)).convert("RGB")
        mr = Image.new("RGB", (64, 64), (240, 140 if tag == "mangrove" else 164, 0))
        atlas_mats[tag] = register_pbr_material(
            materials, images_png, f"{tag}_LeafFoliage", alb, nrm, mr,
            normal_scale=0.88, double_sided=True, alpha_mode="MASK", alpha_cutoff=0.42,
        )

    # Register ONLY active real biological cuticle/venation/velvet PBR maps (ZERO _solid flora materials!)
    _translucent_keys = {
        "banana_leaf", "monstera_leaf", "elephant_ear", "palm_frond", "agave_cuticle",
        "pine_needle_cuticle", "fern_frond_cuticle", "grass_blade_cuticle", "lily_pad_pbr", "wildflower_petal_pbr",
    }
    plant_mats: dict[str, int] = {}
    for key in sorted(needed_plant_pbr):
        alb, nrm, mr = plant_pbr[key]
        is_alpha = (alb.mode == "RGBA")
        if key == "pine_needle_cuticle":
            mname = "PonderosaPineLeafFoliage"
        elif key == "fern_frond_cuticle":
            mname = "BrackenFern_LeafFoliage"
        elif key == "grass_blade_cuticle":
            mname = "Bunchgrass_LeafFoliage"
        elif key == "polypore_conk_pbr":
            mname = "PolyporeConk_Fungi"
        elif key in _translucent_keys:
            mname = f"{key}_LeafFoliage"
        else:
            mname = f"Plant_{key}"
        plant_mats[key] = register_pbr_material(
            materials, images_png, mname, alb, nrm, mr,
            normal_scale=0.95, double_sided=True,
            alpha_mode=("MASK" if is_alpha else None), alpha_cutoff=(0.42 if is_alpha else None),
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

    mb_terr = MeshBuilder("Terrain_Ground_1to1", mat_terrain)
    mb_terr.add_chunk(*gnd_chunk)
    builders.append(mb_terr)
    if cliff_chunk is not None and mat_cliff is not None:
        mb_cl = MeshBuilder("Terrain_Cliffs_1to1", mat_cliff)
        mb_cl.add_chunk(*cliff_chunk)
        builders.append(mb_cl)

    mb_hor = MeshBuilder("Terrain_Horizon_1to1", mat_horizon)
    mb_hor.add_chunk(*_build_terrain_horizon_skirt(state.height_m, state.extent_m, tile_m=hor_tile_m, ocean_y=(water_y_ref if is_open_sea else None)))
    builders.append(mb_hor)

    wm = build_terrain_water_mesh(
        state.height_m, state.water_depth_m, state.flow_accum,
        center_xz=(0.0, 0.0), width_m=state.extent_m, base_y=h_min, height_scale_m=h_span,
        basin_frac=spec.water_basin_frac, creek_mode=spec.creek_mode, creek_depth_m=spec.creek_depth_m, uv_rep=1.0,
        open_edge_trim=(not is_open_sea),
    )
    if wm is not None:
        wpbr = synthesize_water_pbr(state.water_depth_m, state.flow_accum, state.height_m, dx, tex_res=(768 if n_flora_packs >= 8 else 1024))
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
    if rock_placements and mat_boulder is not None:
        boulder_protos = []
        for bi in range(10):
            boulder_protos.append(len(proto_builders))
            mb_bp = MeshBuilder(f"CleavedRockProto_{bi}", mat_boulder)
            mb_bp.add_chunk(*build_cleaved_rock_proto(spec.boulder_mat, 8800 + bi * 31))
            proto_builders.append(mb_bp)
        for ri, rp in enumerate(rock_placements):
            instanced_nodes.append((boulder_protos[ri % 10], rp["pos"], rp["rot"], rp["scale"]))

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
        mat_pine_3d = plant_mats.get("pine_needle_cuticle", 0)
        mb_p6 = [MeshBuilder(f"PineBough_{k}", mat_pine_3d) for k in range(6)]
        mb_c3 = [MeshBuilder(f"CedarBough_{k}", atlas_mats.get("cedar", mat_pine_3d)) for k in range(3)]
        mb_o3 = [MeshBuilder(f"OakBough_{k}", atlas_mats.get("oak", mat_pine_3d)) for k in range(3)]
        mb_a3 = [MeshBuilder(f"AlderBough_{k}", atlas_mats.get("alder", mat_pine_3d)) for k in range(3)]
        build_botanical_bough_prototypes(mb_p6, mb_c3, mb_o3, mb_a3, _sim_to_yup, compute_smooth_normals, crown_density=1.15)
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

    living_tall_trees: list[PlantIndividual] = []
    built_canopy_trees: list[tuple] = []
    gy_h, gx_h = np.gradient(state.height_m, dx, dx)
    for ind in state.individuals:
        if not ind.is_canopy:
            continue
        if not ind.alive:
            if ind.is_nurse_log:
                ix_l = int(np.clip((ind.x / state.extent_m + 0.5) * (state.height_m.shape[1] - 1), 0, state.height_m.shape[1] - 1))
                iz_l = int(np.clip((ind.z / state.extent_m + 0.5) * (state.height_m.shape[0] - 1), 0, state.height_m.shape[0] - 1))
                # Physical windthrow + downslope fall direction (NEVER random uniform yaw!)
                fall_x = float(ind.local_wind_xz[0]) - float(gx_h[iz_l, ix_l]) * 0.65
                fall_z = float(ind.local_wind_xz[1]) - float(gy_h[iz_l, ix_l]) * 0.65
                yaw_fall = math.atan2(fall_z, fall_x) if math.hypot(fall_x, fall_z) > 1e-4 else float(rng.uniform(0.0, 6.28))
                bk_dead = TREE_MATERIAL_MAP.get(ind.species, ("ponderosa_pine", "none"))[0]
                mb_dead = wood_builders.get(bk_dead, next(iter(wood_builders.values())))
                mb_dead.add_chunk(*_build_nurse_log_mesh(ind.x, ind.z, state.height_m, state.extent_m, min(9.5, ind.height_m * 0.58), max(0.18, ind.dbh_m * 0.55), yaw_fall))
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

        # Living Hallé-Oldeman Tree coupled directly to simulated local wind, phototropic light gap, moisture stress & winter snow load!
        living_tall_trees.append(ind)
        ix_t = int(np.clip((ind.x / state.extent_m + 0.5) * (state.slope_deg.shape[1] - 1), 0, state.slope_deg.shape[1] - 1))
        iz_t = int(np.clip((ind.z / state.extent_m + 0.5) * (state.slope_deg.shape[0] - 1), 0, state.slope_deg.shape[0] - 1))
        sl_loc = min(float(state.slope_deg[iz_t, ix_t]), 34.0)
        y_root_sink = 0.22 + 0.68 * ind.dbh_m * math.tan(math.radians(sl_loc))
        snow_kg = 18.0 if (is_winter and ind.species in ("ponderosa_pine", "incense_cedar", "coast_redwood")) else 0.0
        tr = build_species_tree(
            ind.species, height_m=ind.height_m, dbh_m=ind.dbh_m, seed=ind.seed,
            origin_yup=(ind.x, ind.y_ground - y_root_sink, ind.z),
            wind_vector_yup=(ind.local_wind_xz[0], 0.0, ind.local_wind_xz[1]),
            phototropic_gap_yup=(ind.phototropic_gap_xz[0], 0.0, ind.phototropic_gap_xz[1]),
            moisture_stress=ind.moisture_stress,
            snow_load_kg_m2=snow_kg,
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
            bough_boost = 1.32 if tr.foliage_key == "pine" else 1.08
            for loc_i, pos, rot, scl in tr.boughs:
                instanced_nodes.append((base_i + (loc_i % n_mod), pos, rot, scl * bough_boost))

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
            pm = build_botanical_plant(sp, scale=1.0, seed=5500 + abs(hash(sp)) % 400 + vi * 23)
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
        y_pos = (
            max(water_y_ref, ind.y_ground + (spec.creek_depth_m * 0.65 if spec.creek_mode else 0.0)) + 0.015
            if ind.species == "water_lily_pads"
            else (ind.y_ground - 0.04)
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

    # 7. Write Real-Scale 1:1 m World GLB & Compute Collision-Free 6-Perspective Cameras (Including INSIDE Views!)
    tag = f"{spec.name}_{state.season}" if state.season != "summer" else spec.name
    glb_path = out_dir / f"{tag}_world_1to1.glb"
    glb_info = write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)
    glb_audit = audit_world_glb_integrity(glb_path)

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
        "terrain_audit": terr_audit, "glb_audit": glb_audit,
        "metrics": state.metrics, "cameras": cams,
    }
