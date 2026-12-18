"""Example 16 — Living 3D Biome Dioramas & 4-Season Coupled Watershed Gallery (Vulkan 1.3 RT).

Ties ALL core Simulature physics modules together (`terrain` + `climate` + `flora` + `matter` +
`ecology`) across 8 cleanly isolated, tree-populated, boulder-grounded, refractive-water cutaway dioramas
in Vulkan 1.3 Hardware Ray Tracing:

  Bay A (01_four_biomes_3d.png — 4 Living Geomorphological Biomes):
    1. Yosemite Granite Valley     (Ponderosa/Cedar/Oak, grounded boulders, tiled CUDA splat & sloped refractive creek)
    2. Coastal Sandstone Bluff     (wind-sheared krummholz pines, stratified sandstone cliff, golden beach & surf cove)
    3. Alpine Glacial Cirque       (wind-drifted sastrugi snow cornices, snow-pillow conifers & turquoise refractive tarn)
    4. Alluvial Meander Floodplain (refractive oxbow river, point bars, bunchgrass/ferns & riparian Alder/Oak gallery)

  Bay B (02_four_seasons_watershed_3d.png — Identical Watershed Across 4 Physical Seasons):
    5. Spring Snowmelt             (receding ridge snowpack + swollen sloped refractive creek + bright spring canopy)
    6. High Summer Drought         (crystal-clear low cobble creek + warm pine duff + deep summer forest)
    7. Autumn Wildfire & Foliage   (vibrant backlit amber/crimson autumn oaks + standing charred snags in burn scar)
    8. Deep Winter Storm           (88% wind-drifted snowpack + top-only snow-pillow conifers over dark evergreen boughs)
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from examples._rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    add_cutaway_heightfield,
    add_displaced_cubesphere,
    add_greybox_bay_architecture,
    compute_smooth_normals,
    find_engine_exe,
    height_from_normal_gl,
    lin_to_srgb_u8,
    register_pbr_material,
    register_studio_base_materials,
    run_daemon_pass,
    save_lookdev_sheet,
    sim_to_yup,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "biomes_seasons_3d"
# Isolated studio pads spaced 28m apart -> ZERO neighbor diorama bleed into any camera frustum!
ISOLATED_PADS_A = [(-42.0, -42.0), (42.0, -42.0), (-42.0, 42.0), (42.0, 42.0)]
ISOLATED_PADS_B = [(160.0 - 42.0, -42.0), (160.0 + 42.0, -42.0), (160.0 - 42.0, 42.0), (160.0 + 42.0, 42.0)]


def _quat_y(yaw_rad: float, tilt_rad: float = 0.0) -> list[float]:
    """Compose yaw around +Y with optional windward lean tilt around +X."""
    cy, sy = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)
    ct, st = math.cos(tilt_rad * 0.5), math.sin(tilt_rad * 0.5)
    return [cy * st, sy * ct, -sy * st, cy * ct]


def _make_capillary_water_normal(res: int = 256, seed: int = 909) -> Image.Image:
    """Synthesize a crisp strictly periodic fine capillary wave & stream-riffle tangent normal map."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(res)[:, None]
    fx = np.fft.rfftfreq(res)[None, :]
    kr = np.sqrt(fx * fx + fy * fy)
    # Anisotropic capillary ripple spectrum (slightly stretched along flow axis)
    band = np.exp(-((kr - 0.09) / 0.065) ** 2) + 0.55 * np.exp(-((kr - 0.22) / 0.10) ** 2)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=kr.shape)
    h = np.fft.irfft2(band * np.exp(1j * ph), s=(res, res)).astype(np.float32)
    h /= max(float(h.std()), 1e-5)
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.14
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.14
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nrm = np.stack([-gx * inv, gy * inv, inv], axis=-1) * 0.5 + 0.5
    return Image.fromarray((np.clip(nrm, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")


def _make_grounded_boulder_mesh(
    name: str,
    mat_idx: int,
    h01: np.ndarray,
    *,
    radius: float = 0.075,
    disp_m: float = 0.022,
    soil_tint: tuple[float, float, float] = (0.28, 0.20, 0.13),
    moss_tint: tuple[float, float, float] = (0.34, 0.44, 0.24),
    moss_strength: float = 0.35,
) -> MeshBuilder:
    """Build a displaced cubesphere boulder with natural lower dirt/AO contact skirt & subtle upward moss cap."""
    mb_tmp = MeshBuilder(name, mat_idx)
    add_displaced_cubesphere(mb_tmp, (0.0, 0.0, 0.0), radius, h01, disp_m=disp_m, n_sub=18, uv_rep=1.0)
    geo = mb_tmp.finalize()
    assert geo is not None
    P, N, U, C, I = geo
    # Slightly flatten boulder vertically so it rests naturally on slopes like a real glacial erratic!
    P = P.copy()
    P[:, 1] *= 0.72
    N = compute_smooth_normals(P, I)
    yn = np.clip((P[:, 1] / max(radius * 0.72, 1e-4) + 1.0) * 0.5, 0.0, 1.0)
    # Lower collar blends into warm dark soil/duff + contact AO (eliminates floating white snowball look!)
    dirt_w = np.clip(1.0 - yn / 0.48, 0.0, 1.0) ** 1.4
    # Subtle mossy weathering strictly on upward-facing crown
    moss_w = np.clip((N[:, 1] - 0.55) / 0.45, 0.0, 1.0) * moss_strength
    base_c = np.full((len(P), 3), 0.78, dtype=np.float32)  # slightly tone down stark white rock albedo on dark duff
    col_rgb = base_c * (1.0 - dirt_w[:, None] * 0.78) + np.asarray(soil_tint, np.float32)[None, :] * (dirt_w[:, None] * 0.78)
    col_rgb = col_rgb * (1.0 - moss_w[:, None]) + np.asarray(moss_tint, np.float32)[None, :] * moss_w[:, None]
    # Darken very bottom belly for grounded contact AO
    col_rgb *= (0.48 + 0.52 * np.clip(yn * 1.4, 0.0, 1.0))[:, None]
    col4 = np.concatenate([np.clip(col_rgb, 0.04, 1.0), np.ones((len(P), 1), np.float32)], axis=-1).astype(np.float32)
    mb_out = MeshBuilder(name, mat_idx)
    mb_out.add_chunk(P, N, U, I, col4)
    return mb_out


def _build_whole_tree_prototype(
    name: str,
    species: str,
    mat_wood: int,
    mat_fol: int,
    mat_snow_pillow: int | None,
    fol_proto_builders: list[MeshBuilder],
    *,
    height_m: float = 8.5,
    dbh_m: float = 0.42,
    crown_density: float = 1.0,
    foliage_tint: tuple[float, float, float] | None = None,
    snow_pillows: float = 0.0,
    bare_snag: bool = False,
    wind_vector_yup: tuple[float, float, float] = (0.0, 0.0, 0.0),
    seed: int = 101,
) -> tuple[MeshBuilder, MeshBuilder | None, MeshBuilder | None]:
    """Bake a compact diorama-ready whole-tree prototype (wood + foliage + optional top-only 3D snow pillows!)."""
    from simulature.flora import build_species_tree

    tr = build_species_tree(
        species, height_m=height_m, dbh_m=dbh_m, seed=seed,
        crown_density=crown_density, wind_vector_yup=wind_vector_yup,
    )
    mb_w = MeshBuilder(f"{name}_Wood", mat_wood)
    mb_w.add_chunk(tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, tr.wood_col)
    if bare_snag or not tr.boughs:
        return mb_w, None, None

    proto_geo = [pb.finalize() for pb in fol_proto_builders]
    mb_f = MeshBuilder(f"{name}_Fol", mat_fol)
    mb_sn = MeshBuilder(f"{name}_Snow", mat_snow_pillow) if (snow_pillows > 0.05 and mat_snow_pillow is not None) else None
    tint_arr = np.array([*(foliage_tint if foliage_tint is not None else (1.0, 1.0, 1.0)), 1.0], dtype=np.float32)
    rng_sn = np.random.default_rng(seed + 999)

    for b_idx, (lpi, trans, quat, scl) in enumerate(tr.boughs):
        geo = proto_geo[lpi % len(proto_geo)]
        if geo is None:
            continue
        P, N, U, C, I = geo
        qx, qy, qz, qw = quat
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
        ], dtype=np.float32)
        Pw = (P * float(scl)) @ R.T + np.asarray(trans, dtype=np.float32)[None, :]
        Nw = N @ R.T
        Cw = C * tint_arr[None, :]
        # Keep evergreen needles rich dark winter green underneath (zero cotton-candy frosting!)
        mb_f.add_chunk(Pw.astype(np.float32), Nw.astype(np.float32), U, I, np.clip(Cw, 0.0, 1.0).astype(np.float32))

        # Build authentic 3D white snow pillows perched STRICTLY on TOP of outer/upper winter boughs!
        if mb_sn is not None and (b_idx % 2 == 0 or snow_pillows > 0.85):
            p_top = Pw[np.argmax(Pw[:, 1])]
            b_ctr = Pw.mean(axis=0)
            # Keep snow pillows delicate & flatter on pines so dark emerald needle boughs read clearly underneath!
            sp_scale = 0.54 if species == "ponderosa_pine" else 0.78
            rad_xz = float(scl) * sp_scale * (0.24 + 0.10 * snow_pillows) * float(rng_sn.uniform(0.72, 1.18))
            rad_y = rad_xz * 0.24
            c_pt = np.array([b_ctr[0], 0.35 * b_ctr[1] + 0.65 * p_top[1] + rad_y * 0.15, b_ctr[2]], dtype=np.float32)
            # Compact 10x5 dome cushion
            nu, nv = 10, 5
            us = np.linspace(0.0, 2.0 * math.pi, nu + 1, dtype=np.float32)
            vs = np.linspace(0.0, 0.62 * math.pi, nv + 1, dtype=np.float32)
            UU, VV = np.meshgrid(us, vs)
            st, ct = np.sin(VV), np.cos(VV)
            wob = 1.0 + 0.16 * np.sin(UU * 3.0 + b_idx) * st
            px_s = c_pt[0] + rad_xz * wob * st * np.cos(UU)
            py_s = c_pt[1] + rad_y * ct
            pz_s = c_pt[2] + rad_xz * wob * st * np.sin(UU)
            Ps = np.stack([px_s, py_s, pz_s], axis=-1).reshape(-1, 3).astype(np.float32)
            cols = nu + 1
            jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
            a = jj * cols + ii; b = a + 1; c = (jj + 1) * cols + ii; d = c + 1
            Is = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)], 0).reshape(-1).astype(np.uint32)
            Ns = compute_smooth_normals(Ps, Is)
            # Subtle cool-blue underside shadow tint on snow pillow rim
            yn_s = np.clip((ct.reshape(-1) + 0.35) / 1.35, 0.0, 1.0)
            Cs = np.stack([
                0.76 + 0.24 * yn_s,
                0.84 + 0.16 * yn_s,
                0.94 + 0.06 * yn_s,
                np.ones_like(yn_s),
            ], axis=-1).astype(np.float32)
            mb_sn.add_chunk(Ps, Ns, np.zeros((len(Ps), 2), np.float32), Is, Cs)
    return mb_w, mb_f, mb_sn


def _add_refractive_water_surface(
    builders: list[MeshBuilder],
    materials: list[dict],
    images_png: list[bytes],
    name: str,
    H_m: np.ndarray,
    water_depth_m: np.ndarray,
    flow_accum: np.ndarray,
    cx: float,
    cz: float,
    width_m: float,
    base_y: float,
    height_scale_m: float,
    *,
    basin_frac: float | None,
    creek_mode: bool,
    creek_depth_m: float,
    attenuation_color: list[float],
    attenuation_dist: float,
    ripple_nrm_img: Image.Image,
) -> None:
    """Add a terrain-following sloped optical refractive water surface using native Vulkan RT KHR_materials_transmission + volume."""
    from simulature.terrain import build_terrain_water_mesh

    wmesh = build_terrain_water_mesh(
        H_m, water_depth_m, flow_accum,
        center_xz=(cx, cz), width_m=width_m, base_y=base_y, height_scale_m=height_scale_m,
        basin_frac=basin_frac, creek_mode=creek_mode, creek_depth_m=creek_depth_m, uv_rep=6.5,
    )
    if wmesh is None:
        return
    P, N, U, C, I, _foam = wmesh
    # Pure optical refractive water: crisp capillary ripple normals, near-zero diffuse albedo absorption (handled by Beer-Lambert volume!), IOR 1.333!
    sz = ripple_nrm_img.size[0]
    alb_im = Image.fromarray(np.full((64, 64, 3), 245, dtype=np.uint8), mode="RGB")
    mr_im = Image.fromarray(np.stack([
        np.full((64, 64), 255, dtype=np.uint8),
        np.full((64, 64), 10, dtype=np.uint8),   # crystal-smooth 0.04 roughness!
        np.zeros((64, 64), dtype=np.uint8),
    ], axis=-1), mode="RGB")
    m_wat = register_pbr_material(
        materials, images_png, f"RefractiveWater_{name}",
        alb_im, ripple_nrm_img, mr_im,
        normal_scale=0.32,
        ao_strength=0.05,
        ior=1.333,
        transmission=0.95,
        volume_attenuation_color=attenuation_color,
        volume_attenuation_distance=attenuation_dist,
        volume_thickness=0.14,
        dispersion=0.04,
    )
    mb_w = MeshBuilder(f"WaterMesh_{name}", m_wat)
    mb_w.add_chunk(P, N, U, I, C)
    builders.append(mb_w)


def build_biomes_seasons_glb(glb_path: Path, tex_res: int = 1024) -> None:
    from simulature.climate import (
        ClimateConfig,
        simulate_snowpack_accumulation,
        solve_climate_fields,
    )
    from simulature.flora import (
        build_botanical_bough_prototypes,
        build_understory_flora_prototypes,
        make_botanical_foliage_atlases,
    )
    from simulature.matter import (
        BarkRecipe,
        gen_alpine_snow_crust,
        gen_coastal_sand,
        gen_coastal_sandstone,
        gen_forest_duff,
        gen_mudflat_clay,
        gen_river_cobbles,
        gen_sierra_granite,
        generate_bark_pbr,
    )
    from simulature.terrain import (
        generate_biome_terrain,
        load_material_tile_pack,
        synthesize_terrain_splat_pbr,
    )

    t0 = time.perf_counter()
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []
    proto_builders: list[MeshBuilder] = []
    inst_nodes: list[tuple[int, list[float], list[float], float | tuple[float, float, float]]] = []

    base_mats = register_studio_base_materials(materials, images_png)
    mb_floor = MeshBuilder("StudioFloor", base_mats["floor"])
    mb_wall = MeshBuilder("StudioWall", base_mats["wall"])
    mb_plinth = MeshBuilder("StudioPlinth", base_mats["plinth"])
    mb_chrome = MeshBuilder("CalChrome", base_mats["chrome"])
    mb_grey = MeshBuilder("CalGrey", base_mats["grey"])
    mb_white = MeshBuilder("CalWhite", base_mats["white"])
    # Clean isolated studio floor pad per diorama (zero neighboring dioramas visible in any shot!)
    for pad_x, pad_z in ISOLATED_PADS_A + ISOLATED_PADS_B:
        add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, pad_x, pad_z, 18.0, 16.0, with_cal_spheres=False)

    print("[1/4] Synthesizing CUDA Material Tiles + Grounded Boulders + 3D Space-Colonization Trees & Understory...")
    ripple_nrm_img = _make_capillary_water_normal(res=256, seed=909)

    with tempfile.TemporaryDirectory(prefix="sim_bio16_") as td:
        tmp = Path(td)
        # Synthesize crisp first-principles CUDA material libraries for BOTH terrain splat tiling & boulders!
        tile_res = 512
        gen_sierra_granite(tmp, res=tile_res)
        gen_coastal_sandstone(tmp, res=tile_res)
        gen_coastal_sand(tmp, res=tile_res)
        gen_forest_duff(tmp, res=tile_res)
        gen_river_cobbles(tmp, res=tile_res)
        gen_alpine_snow_crust(tmp, res=tile_res)
        gen_mudflat_clay(tmp, res=tile_res)

        cuda_tiles = {
            "granite":   load_material_tile_pack(tmp, "sierra_granite_2k", tile_res=tile_res),
            "sandstone": load_material_tile_pack(tmp, "coastal_sandstone_2k", tile_res=tile_res),
            "sand":      load_material_tile_pack(tmp, "coastal_sand_2k", tile_res=tile_res),
            "duff":      load_material_tile_pack(tmp, "forest_duff_2k", tile_res=tile_res),
            "cobbles":   load_material_tile_pack(tmp, "river_cobbles_2k", tile_res=tile_res),
            "snow":      load_material_tile_pack(tmp, "alpine_snow_crust_2k", tile_res=tile_res),
            "mud":       load_material_tile_pack(tmp, "mudflat_clay_2k", tile_res=tile_res),
        }

        gran_alb = Image.open(tmp / "sierra_granite_2k_albedo.png").convert("RGB")
        gran_nrm = Image.open(tmp / "sierra_granite_2k_normal.png").convert("RGB")
        gran_mr = Image.open(tmp / "sierra_granite_2k_mr.png").convert("RGB")
        gran_h = height_from_normal_gl(np.asarray(gran_nrm, np.float32) / 255.0, macro_sigma_px=1.6)
        mat_gran_rock = register_pbr_material(materials, images_png, "DioramaGraniteRock", gran_alb, gran_nrm, gran_mr, normal_scale=1.10)

        sand_alb = Image.open(tmp / "coastal_sandstone_2k_albedo.png").convert("RGB")
        sand_nrm = Image.open(tmp / "coastal_sandstone_2k_normal.png").convert("RGB")
        sand_mr = Image.open(tmp / "coastal_sandstone_2k_mr.png").convert("RGB")
        sand_h = height_from_normal_gl(np.asarray(sand_nrm, np.float32) / 255.0, macro_sigma_px=1.6)
        mat_sand_rock = register_pbr_material(materials, images_png, "DioramaSandstoneRock", sand_alb, sand_nrm, sand_mr, normal_scale=1.10)

        bark_mats: dict[str, int] = {}
        for sp in ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder"):
            bd = tmp / sp
            generate_bark_pbr(BarkRecipe(species=sp, res=512, seed=404), bd)
            rgh_u8 = np.asarray(Image.open(bd / "roughness.png").convert("L"), np.uint8)
            ao_u8 = np.asarray(Image.open(bd / "ao.png").convert("L"), np.uint8)
            mr_im = Image.fromarray(np.stack([ao_u8, rgh_u8, np.zeros_like(ao_u8)], -1), mode="RGB")
            bark_mats[sp] = register_pbr_material(
                materials, images_png, f"DioramaBark_{sp}",
                Image.open(bd / "basecolor.png").convert("RGB"),
                Image.open(bd / "normalGL.png").convert("RGB"),
                mr_im, normal_scale=1.05,
            )
        mat_snag = len(materials)
        materials.append({"name": "WildfireCharSnag", "pbrMetallicRoughness": {"baseColorFactor": [0.032, 0.028, 0.026, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.78}})

        # Snow-bough pillow material (white sastrugi sheen strictly on top surfaces of winter conifer boughs!)
        mat_snow_pillow = len(materials)
        materials.append({
            "name": "SnowBoughPillow",
            "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.87, 0.91, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.56},
            "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [0.76, 0.88, 1.0], "sheenRoughnessFactor": 0.50}},
        })

        # Vegetation materials named with "Foliage"/"Leaf"/"Grass" -> activates native backlit translucency in cybrvybe_engine!
        atlases = make_botanical_foliage_atlases(cache_dir=EXAMPLES_DIR / "out" / "_flora_cache")
        mat_pine_fol = len(materials)
        materials.append({"name": "DioramaFoliage_pine", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.52}, "doubleSided": True})
        fol_mats = {"ponderosa_pine": mat_pine_fol}
        for sp_f, akey, cut in (("incense_cedar", "cedar", 0.34), ("black_oak", "oak", 0.38), ("white_alder", "alder", 0.38)):
            ab, nb = atlases[akey]
            ia = len(images_png); images_png.append(ab)
            inm = len(images_png); images_png.append(nb)
            fol_mats[sp_f] = len(materials)
            materials.append({
                "name": f"DioramaFoliage_{sp_f}",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": ia}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.48},
                "normalTexture": {"index": inm, "scale": 1.0}, "alphaMode": "MASK", "alphaCutoff": cut, "doubleSided": True,
            })

        # Understory translucent vegetation material
        mat_understory = len(materials)
        materials.append({"name": "DioramaGrassLeaf_Understory", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.58}, "doubleSided": True})

        p_b = [MeshBuilder(f"PB_{k}", mat_pine_fol) for k in range(6)]
        c_b = [MeshBuilder(f"CB_{k}", fol_mats["incense_cedar"]) for k in range(3)]
        o_b = [MeshBuilder(f"OB_{k}", fol_mats["black_oak"]) for k in range(3)]
        a_b = [MeshBuilder(f"AB_{k}", fol_mats["white_alder"]) for k in range(3)]
        build_botanical_bough_prototypes(p_b, c_b, o_b, a_b, sim_to_yup, compute_smooth_normals, crown_density=0.90)
        bough_map = {"ponderosa_pine": p_b, "incense_cedar": c_b, "black_oak": o_b, "white_alder": a_b}

        # Register whole-tree prototype triplets (wood_idx, fol_idx, snow_pillow_idx)
        tree_protos: dict[str, tuple[int, int | None, int | None]] = {}
        proto_specs = [
            ("pine_summer",    "ponderosa_pine", 9.6, 0.46, 0.88, None,               0.00, False, (0.0, 0.0, 0.0), 101),
            ("pine_spring",    "ponderosa_pine", 9.6, 0.46, 0.88, (1.14, 1.28, 0.92), 0.00, False, (0.0, 0.0, 0.0), 101),
            ("pine_krummholz", "ponderosa_pine", 7.8, 0.42, 0.85, (0.94, 1.04, 0.90), 0.00, False, (0.92, 0.0, 0.25), 109),
            ("pine_winter",    "ponderosa_pine", 9.4, 0.45, 0.88, (0.76, 0.88, 0.82), 0.85, False, (0.0, 0.0, 0.0), 102),
            ("cedar_summer",   "incense_cedar",  8.8, 0.44, 0.88, None,               0.00, False, (0.0, 0.0, 0.0), 201),
            ("cedar_winter",   "incense_cedar",  8.8, 0.44, 0.88, (0.80, 0.90, 0.84), 0.90, False, (0.0, 0.0, 0.0), 202),
            ("oak_summer",     "black_oak",      7.6, 0.42, 0.92, None,               0.00, False, (0.0, 0.0, 0.0), 301),
            ("oak_autumn",     "black_oak",      7.6, 0.42, 0.92, (3.60, 1.85, 0.16), 0.00, False, (0.0, 0.0, 0.0), 301),
            ("oak_crimson",    "black_oak",      7.4, 0.40, 0.92, (3.45, 0.65, 0.14), 0.00, False, (0.0, 0.0, 0.0), 305),
            ("alder_summer",   "white_alder",    7.8, 0.34, 0.92, None,               0.00, False, (0.0, 0.0, 0.0), 401),
            ("alder_spring",   "white_alder",    7.8, 0.34, 0.92, (1.22, 1.44, 0.86), 0.00, False, (0.0, 0.0, 0.0), 401),
            ("alder_autumn",   "white_alder",    7.8, 0.34, 0.92, (3.40, 2.35, 0.22), 0.00, False, (0.0, 0.0, 0.0), 401),
            ("charred_snag",   "ponderosa_pine", 8.6, 0.40, 0.55, None,               0.00, True,  (0.0, 0.0, 0.0), 501),
        ]
        for pname, sp, hm, dbh, cd, tint, spw, snag, wv, sd in proto_specs:
            mw, mf, msn = _build_whole_tree_prototype(
                pname, sp, mat_snag if snag else bark_mats[sp], fol_mats[sp], mat_snow_pillow, bough_map[sp],
                height_m=hm, dbh_m=dbh, crown_density=cd, foliage_tint=tint, snow_pillows=spw,
                bare_snag=snag, wind_vector_yup=wv, seed=sd,
            )
            iw = len(proto_builders); proto_builders.append(mw)
            ifl = len(proto_builders) if mf is not None else None
            if mf is not None:
                proto_builders.append(mf)
            isn = len(proto_builders) if msn is not None else None
            if msn is not None:
                proto_builders.append(msn)
            tree_protos[pname] = (iw, ifl, isn)

        # Grounded boulders with dirt/duff lower skirts + subtle moss caps (zero floating white snowballs!)
        idx_rock_g = len(proto_builders)
        proto_builders.append(_make_grounded_boulder_mesh("ProtoRockGranite", mat_gran_rock, gran_h, soil_tint=(0.24, 0.17, 0.11), moss_strength=0.38))
        idx_rock_snow = len(proto_builders)
        proto_builders.append(_make_grounded_boulder_mesh("ProtoRockAlpine", mat_gran_rock, gran_h, soil_tint=(0.30, 0.32, 0.36), moss_tint=(0.86, 0.89, 0.94), moss_strength=0.68))
        idx_rock_s = len(proto_builders)
        proto_builders.append(_make_grounded_boulder_mesh("ProtoRockSandstone", mat_sand_rock, sand_h, soil_tint=(0.34, 0.27, 0.18), moss_tint=(0.42, 0.38, 0.26), moss_strength=0.22))

        # 3D Understory prototypes (bracken fern, bunchgrass, fallen mossy nurse log!)
        und = build_understory_flora_prototypes(seed=711)
        mb_fern = MeshBuilder("ProtoFern", mat_understory)
        mb_fern.add_chunk(und["bracken_fern"][0], und["bracken_fern"][1], und["bracken_fern"][2], und["bracken_fern"][4], und["bracken_fern"][3])
        idx_fern = len(proto_builders); proto_builders.append(mb_fern)

        mb_grass = MeshBuilder("ProtoGrass", mat_understory)
        mb_grass.add_chunk(und["bunchgrass"][0], und["bunchgrass"][1], und["bunchgrass"][2], und["bunchgrass"][4], und["bunchgrass"][3])
        idx_grass = len(proto_builders); proto_builders.append(mb_grass)

        # Compact fallen nurse log cylinder prototype
        mb_log = MeshBuilder("ProtoNurseLog", bark_mats["ponderosa_pine"])
        ns, nl = 10, 6
        us_l = np.linspace(0.0, 1.0, ns + 1, np.float32)
        vs_l = np.linspace(-0.5, 0.5, nl + 1, np.float32)
        UL, VL = np.meshgrid(us_l, vs_l)
        ang_l = UL * 2.0 * math.pi
        rl = 0.024 * (1.0 - 0.18 * VL)
        Pl = np.stack([VL * 0.28, rl * np.sin(ang_l) + rl * 0.55, rl * np.cos(ang_l)], axis=-1).reshape(-1, 3).astype(np.float32)
        cols_l = ns + 1
        jj, ii = np.meshgrid(np.arange(nl, dtype=np.uint32), np.arange(ns, dtype=np.uint32), indexing="ij")
        a = jj * cols_l + ii; b = a + 1; c = (jj + 1) * cols_l + ii; d = c + 1
        Il = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)], 0).reshape(-1).astype(np.uint32)
        mb_log.add_chunk(Pl, compute_smooth_normals(Pl, Il), np.stack([UL * 1.5, (VL + 0.5) * 2.5], -1).reshape(-1, 2).astype(np.float32), Il)
        idx_log = len(proto_builders); proto_builders.append(mb_log)

        def _spawn_tree(pkey: str, wx: float, wy: float, wz: float, scale: float, yaw: float, tilt: float = 0.0) -> None:
            iw, ifl, isn = tree_protos[pkey]
            q = _quat_y(yaw, tilt)
            t = [float(wx), float(wy - 0.015), float(wz)]
            inst_nodes.append((iw, t, q, float(scale)))
            if ifl is not None:
                inst_nodes.append((ifl, t, q, float(scale)))
            if isn is not None:
                inst_nodes.append((isn, t, q, float(scale)))

        def _populate_diorama(
            name: str,
            H_m: np.ndarray,
            ter: dict[str, np.ndarray],
            splat: dict[str, np.ndarray],
            cx: float,
            cz: float,
            *,
            biome: str,
            season: str = "summer",
            width_m: float = 2.90,
            height_scale_m: float = 0.56,
            basin_frac: float | None = None,
            creek_mode: bool = True,
            creek_depth_m: float = 0.016,
            water_att_col: list[float] = [0.24, 0.74, 0.84],
            water_att_dist: float = 0.22,
            burn_mask: np.ndarray | None = None,
            seed: int = 1600,
        ) -> None:
            plinth_h = 0.40
            m_ter = register_pbr_material(
                materials, images_png, f"Biome_{name}",
                Image.fromarray(lin_to_srgb_u8(splat["albedo_lin"]), mode="RGB"),
                Image.fromarray((np.clip(splat["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"),
                Image.fromarray(np.stack([
                    (np.clip(splat["ao"], 0.0, 1.0) * 255.0).round().astype(np.uint8),
                    (np.clip(splat["roughness"], 0.0, 1.0) * 255.0).round().astype(np.uint8),
                    np.zeros((tex_res, tex_res), dtype=np.uint8),
                ], axis=-1), mode="RGB"),
                normal_scale=1.06,
            )
            add_box(mb_plinth, (cx, plinth_h * 0.5, cz), (width_m + 0.16, plinth_h, width_m + 0.16))
            h_min, h_max = float(H_m.min()), float(H_m.max())
            Z_norm = (H_m - h_min) / max(h_max - h_min, 1e-4)
            mb_t = MeshBuilder(f"Diorama_{name}", m_ter)
            add_cutaway_heightfield(mb_t, mb_plinth, (cx, 0.0, cz), width_m, width_m, plinth_h + 0.01, Z_norm * height_scale_m)
            builders.append(mb_t)

            # Terrain-following sloped refractive optical water (KHR_materials_transmission + volume Beer-Lambert!)
            if (basin_frac is not None and basin_frac > 0.0) or creek_mode:
                _add_refractive_water_surface(
                    builders, materials, images_png, name,
                    H_m, ter["water_depth_m"], ter["flow_accum"],
                    cx, cz, width_m, plinth_h + 0.01, height_scale_m,
                    basin_frac=basin_frac, creek_mode=creek_mode, creek_depth_m=creek_depth_m,
                    attenuation_color=water_att_col, attenuation_dist=water_att_dist,
                    ripple_nrm_img=ripple_nrm_img,
                )

            ny_g, nx_g = Z_norm.shape
            dy_z, dx_z = np.gradient(Z_norm * height_scale_m, width_m / ny_g, width_m / nx_g)
            slope_deg = np.degrees(np.arctan(np.hypot(dx_z, dy_z)))
            rng = np.random.default_rng(seed + 41)

            # 1) Grounded boulders embedded 35% into slopes/talus (zero dropped-on cotton balls!)
            placed_xy: list[tuple[float, float]] = []
            rock_idx = idx_rock_s if biome == "coastal_bluff" else (idx_rock_snow if (biome == "alpine_cirque" or season == "winter") else idx_rock_g)
            for _ in range(160):
                if len(placed_xy) >= 22:
                    break
                gx = int(rng.integers(10, nx_g - 10))
                gy = int(rng.integers(10, ny_g - 10))
                zn = float(Z_norm[gy, gx])
                sl = float(slope_deg[gy, gx])
                if sl < 12.0 or sl > 46.0:
                    continue
                wx = cx + (gx / float(nx_g - 1) - 0.5) * width_m
                wz = cz + (gy / float(ny_g - 1) - 0.5) * width_m
                wy = plinth_h + 0.01 + zn * height_scale_m
                if any((wx - px) ** 2 + (wz - pz) ** 2 < 0.032 for px, pz in placed_xy):
                    continue
                placed_xy.append((wx, wz))
                r_sc = float(rng.uniform(0.45, 1.15))
                # Embed 35% deep into terrain so contact looks physically settled
                inst_nodes.append((rock_idx, [wx, wy - 0.014 * r_sc, wz], _quat_y(float(rng.uniform(0, 6.28))), (r_sc, r_sc * float(rng.uniform(0.75, 1.05)), r_sc * float(rng.uniform(0.85, 1.20)))))

            # 2) Habitat-true Space-Colonization Trees!
            tree_xy: list[tuple[float, float]] = []
            target_trees = 18 if biome == "alpine_cirque" else (24 if biome == "coastal_bluff" else 34)
            w_cut = (basin_frac + 0.03) if basin_frac is not None else 0.05
            for _ in range(460):
                if len(tree_xy) >= target_trees:
                    break
                gx = int(rng.integers(14, nx_g - 14))
                gy = int(rng.integers(14, ny_g - 14))
                zn = float(Z_norm[gy, gx])
                sl = float(slope_deg[gy, gx])
                if zn < w_cut or sl > 28.0:
                    continue
                if biome == "alpine_cirque" and zn > 0.44:
                    continue
                if biome == "coastal_bluff" and zn < 0.40:
                    continue  # strictly perched atop the coastal sandstone bluff rim above the sandy cove!
                wx = cx + (gx / float(nx_g - 1) - 0.5) * width_m
                wz = cz + (gy / float(ny_g - 1) - 0.5) * width_m
                if any((wx - px) ** 2 + (wz - pz) ** 2 < 0.052 for px, pz in tree_xy):
                    continue
                tree_xy.append((wx, wz))
                wy = plinth_h + 0.01 + zn * height_scale_m

                is_burned = (burn_mask is not None) and (float(burn_mask[gy, gx]) > 0.32)
                if is_burned:
                    pkey = "charred_snag"
                    sc = float(rng.uniform(0.034, 0.052))
                elif biome == "alpine_cirque":
                    pkey = "pine_winter" if rng.random() < 0.62 else "cedar_winter"
                    sc = float(rng.uniform(0.028, 0.044))
                elif biome == "coastal_bluff":
                    # True wind-sheared krummholz coastal pines sculpted by Pacific onshore wind!
                    pkey = "pine_krummholz" if rng.random() < 0.78 else "oak_summer"
                    sc = float(rng.uniform(0.032, 0.048))
                elif biome == "alluvial_meander":
                    pkey = "alder_summer" if zn < 0.38 else "oak_summer"
                    sc = float(rng.uniform(0.034, 0.052))
                else:
                    if season == "winter":
                        pkey = "pine_winter" if rng.random() < 0.62 else "cedar_winter"
                    elif season == "autumn":
                        r_a = float(rng.random())
                        pkey = "oak_crimson" if r_a < 0.24 else ("oak_autumn" if r_a < 0.52 else ("alder_autumn" if zn < 0.36 else "pine_summer"))
                    elif season == "spring":
                        pkey = "alder_spring" if zn < 0.30 else ("pine_spring" if rng.random() < 0.60 else "cedar_summer")
                    else:
                        pkey = "alder_summer" if zn < 0.28 else ("pine_summer" if rng.random() < 0.48 else ("cedar_summer" if rng.random() < 0.58 else "oak_summer"))
                    sc = float(rng.uniform(0.035, 0.054))

                # On coastal bluff, align krummholz wind-flagging consistently inland (+X/+Z)!
                yaw = float(rng.uniform(-0.28, 0.28)) if pkey == "pine_krummholz" else float(rng.uniform(0.0, 2.0 * math.pi))
                tilt = float(rng.uniform(-0.04, 0.04))
                _spawn_tree(pkey, wx, wy, wz, sc, yaw, tilt=tilt)

            # 3) Rich 3D Forest Floor Understory (bracken ferns, meadow bunchgrass & fallen nurse logs!)
            if season != "winter" and biome != "alpine_cirque":
                n_und = 64 if biome == "alluvial_meander" else 48
                for _ in range(n_und * 3):
                    if n_und <= 0:
                        break
                    gx = int(rng.integers(12, nx_g - 12))
                    gy = int(rng.integers(12, ny_g - 12))
                    zn = float(Z_norm[gy, gx])
                    sl = float(slope_deg[gy, gx])
                    if zn < w_cut + 0.01 or sl > 25.0:
                        continue
                    if biome == "coastal_bluff" and zn < 0.38:
                        continue
                    if burn_mask is not None and float(burn_mask[gy, gx]) > 0.35:
                        continue
                    wx = cx + (gx / float(nx_g - 1) - 0.5) * width_m
                    wz = cz + (gy / float(ny_g - 1) - 0.5) * width_m
                    wy = plinth_h + 0.01 + zn * height_scale_m
                    use_fern = (biome == "yosemite_valley" and rng.random() < 0.55) or (biome == "alluvial_meander" and rng.random() < 0.35)
                    u_idx = idx_fern if use_fern else idx_grass
                    u_sc = float(rng.uniform(0.085, 0.145)) if use_fern else float(rng.uniform(0.11, 0.19))
                    inst_nodes.append((u_idx, [wx, wy - 0.004, wz], _quat_y(float(rng.uniform(0, 6.28))), u_sc))
                    n_und -= 1
                # Scatter 4-6 fallen nurse logs on Yosemite/Alluvial forest floor
                if biome in ("yosemite_valley", "alluvial_meander"):
                    for _ in range(5):
                        gx = int(rng.integers(24, nx_g - 24)); gy = int(rng.integers(24, ny_g - 24))
                        zn = float(Z_norm[gy, gx])
                        if zn > w_cut + 0.04 and float(slope_deg[gy, gx]) < 18.0:
                            wx = cx + (gx / float(nx_g - 1) - 0.5) * width_m
                            wz = cz + (gy / float(ny_g - 1) - 0.5) * width_m
                            wy = plinth_h + 0.01 + zn * height_scale_m
                            inst_nodes.append((idx_log, [wx, wy - 0.005, wz], _quat_y(float(rng.uniform(0, 6.28))), float(rng.uniform(0.75, 1.25))))

        print("[2/4] Simulating 4 Living Geomorphological Biomes (Bay A: Tiled CUDA Splats + Refractive Water + Flora)...")
        grid_n = 200
        extent = 88.0
        dx = extent / float(grid_n)
        biome_specs = [
            ("yosemite_valley",  ISOLATED_PADS_A[0], 0.56, 0.14, True,  0.026, [0.18, 0.78, 0.90], 0.14, 1601,
             {"ground": cuda_tiles["duff"], "rock": cuda_tiles["granite"], "talus": cuda_tiles["granite"], "bed": cuda_tiles["cobbles"]}),
            ("coastal_bluff",    ISOLATED_PADS_A[1], 0.54, 0.22, False, 0.000, [0.14, 0.62, 0.78], 0.24, 1602,
             {"ground": cuda_tiles["sand"], "rock": cuda_tiles["sandstone"], "talus": cuda_tiles["sandstone"], "bed": cuda_tiles["sand"]}),
            ("alpine_cirque",    ISOLATED_PADS_A[2], 0.64, 0.15, False, 0.000, [0.16, 0.76, 0.92], 0.20, 1603,
             {"ground": cuda_tiles["granite"], "rock": cuda_tiles["granite"], "bed": cuda_tiles["cobbles"], "snow": cuda_tiles["snow"]}),
            ("alluvial_meander", ISOLATED_PADS_A[3], 0.34, 0.34, True,  0.020, [0.24, 0.66, 0.56], 0.14, 1604,
             {"ground": cuda_tiles["duff"], "rock": cuda_tiles["mud"], "talus": cuda_tiles["sand"], "bed": cuda_tiles["cobbles"]}),
        ]
        hero_ter = None
        for bname, (ox, oz), h_scl, b_fr, crk, crk_d, wat_c, wat_d, sd, mtiles in biome_specs:
            ter = generate_biome_terrain(bname, nx=grid_n, ny=grid_n, extent_m=extent, erode_steps=75, seed=sd)
            H_m = ter["height_m"]
            snow_m = None
            if bname == "alpine_cirque":
                clim = solve_climate_fields(H_m, ClimateConfig(wind_dir_deg=245.0, wind_speed_ms=12.5, annual_precip_mm=1900.0, mean_temp_c=-1.5, years=40.0, cell_size_m=dx))
                sn = simulate_snowpack_accumulation(H_m, clim, snow_depth_m=2.2, freezing_frac=0.34, wind_drift=0.88, solar_melt=0.28, cell_size_m=dx)
                H_m = sn["height_with_snow_m"].cpu().numpy()
                snow_m = sn["snow_mask"].cpu().numpy()
            if bname == "yosemite_valley":
                hero_ter = ter
            splat = synthesize_terrain_splat_pbr(
                H_m, ter["flow_accum"], ter["water_depth_m"], dx,
                tex_res=tex_res, biome=bname, season="summer", snow_mask=snow_m,
                material_tiles=mtiles, tile_rep=5.5, submerged_bed_only=True, seed=sd,
            )
            _populate_diorama(
                bname, H_m, ter, splat, ox, oz,
                biome=bname, season="summer", height_scale_m=h_scl,
                basin_frac=b_fr, creek_mode=crk, creek_depth_m=crk_d,
                water_att_col=wat_c, water_att_dist=wat_d, seed=sd,
            )
            print(f"  OK Living Biome {bname:18s} relief={float(H_m.max() - H_m.min()):.1f}m")

        print("[3/4] Simulating 4 Coupled Physical Seasons on Living Alpine Watershed (Bay B)...")
        assert hero_ter is not None
        H_ws = hero_ter["height_m"]
        clim_ws = solve_climate_fields(H_ws, ClimateConfig(wind_dir_deg=235.0, wind_speed_ms=10.5, annual_precip_mm=1650.0, mean_temp_c=2.0, years=40.0, cell_size_m=dx))

        yy, xx = np.meshgrid(np.linspace(-1, 1, grid_n, np.float32), np.linspace(-1, 1, grid_n, np.float32), indexing="ij")
        plume = np.exp(-(((xx - 0.24) / 0.42) ** 2 + ((yy + 0.14) / 0.56) ** 2))
        burn_scar = np.clip((plume - 0.22) * 2.2, 0.0, 1.0).astype(np.float32)

        ws_tiles = {"ground": cuda_tiles["duff"], "rock": cuda_tiles["granite"], "talus": cuda_tiles["granite"], "bed": cuda_tiles["cobbles"], "snow": cuda_tiles["snow"]}
        season_specs = [
            ("spring", ISOLATED_PADS_B[0], 1.45, 0.50, 0.72, 0.52, 0.16, True,  0.028, None),
            ("summer", ISOLATED_PADS_B[1], 0.00, 1.20, 0.00, 1.00, 0.13, True,  0.022, None),
            ("autumn", ISOLATED_PADS_B[2], 0.00, 1.20, 0.00, 1.00, 0.12, True,  0.020, burn_scar),
            ("winter", ISOLATED_PADS_B[3], 2.40, 0.04, 0.92, 0.06, None, False, 0.000, None),
        ]
        for sname, (ox, oz), sn_d, frz_f, w_dr, s_mlt, b_fr, crk, crk_d, scar in season_specs:
            H_cur = H_ws
            sn_mask = None
            if sn_d > 0.01:
                sn = simulate_snowpack_accumulation(H_ws, clim_ws, snow_depth_m=sn_d, freezing_frac=frz_f, wind_drift=w_dr, solar_melt=s_mlt, cell_size_m=dx)
                H_cur = sn["height_with_snow_m"].cpu().numpy()
                sn_mask = sn["snow_mask"].cpu().numpy()
            splat_s = synthesize_terrain_splat_pbr(
                H_cur, hero_ter["flow_accum"], hero_ter["water_depth_m"], dx,
                tex_res=tex_res, biome="yosemite_valley", season=sname, snow_mask=sn_mask, wildfire_scar=scar,
                material_tiles=ws_tiles, tile_rep=5.5, submerged_bed_only=True, seed=1610,
            )
            _populate_diorama(
                f"season_{sname}", H_cur, hero_ter, splat_s, ox, oz,
                biome="yosemite_valley", season=sname, height_scale_m=0.58,
                basin_frac=b_fr, creek_mode=crk, creek_depth_m=crk_d,
                water_att_col=[0.22, 0.78, 0.88], water_att_dist=0.20, burn_mask=scar, seed=1610,
            )
            sn_pct = float(sn_mask.mean() * 100.0) if sn_mask is not None else 0.0
            print(f"  OK Living Season {sname:10s} snow_cover={sn_pct:4.1f}%")

    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, proto_builders, inst_nodes, materials, images_png, glb_path)
    print(f"[Living Biomes GLB] Packed 8 isolated living ecosystems ({len(inst_nodes)} instanced flora/boulders) in {time.perf_counter() - t0:.2f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 16 - Living 3D Biome & 4-Season Dioramas (Vulkan 1.3 RT)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tex-res", type=int, default=1024)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"; raw_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "biomes_seasons_3d.glb"

    if args.build_only:
        for stale in args.out_dir.glob("biomes_seasons_3d.glb*.aether*"):
            stale.unlink()
        build_biomes_seasons_glb(glb_path, tex_res=args.tex_res)
        return 0

    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir), "--tex-res", str(args.tex_res), "--build-only"], check=True)

    exe = find_engine_exe()
    spp = args.spp
    raking_shots = []
    biome_panels = []
    season_panels = []

    b_meta = [
        ("yosemite_valley",  ISOLATED_PADS_A[0], "1. Yosemite Granite Valley (Tiled CUDA Duff + Refractive Creek + Flora)"),
        ("coastal_bluff",    ISOLATED_PADS_A[1], "2. Coastal Sandstone Bluff (Krummholz Pines + Stratified Cliff + Cove)"),
        ("alpine_cirque",    ISOLATED_PADS_A[2], "3. Alpine Glacial Cirque (Snow Cornices + Top-Pillow Conifers + Tarn)"),
        ("alluvial_meander", ISOLATED_PADS_A[3], "4. Alluvial Meander Floodplain (Refractive Oxbow + Riparian Gallery)"),
    ]
    for k, (cx, cz), title in b_meta:
        p = raw_dir / f"biome_{k}.png"
        raking_shots.append((f"biome_{k}", (cx + 2.15, 2.25, cz + 2.95), (cx, 0.58, cz), 42.0, p, spp, None))
        biome_panels.append((title, p))

    s_meta = [
        ("spring", ISOLATED_PADS_B[0], "1. Spring Snowmelt (Receding Drift + Swollen Refractive Creek)"),
        ("summer", ISOLATED_PADS_B[1], "2. High Summer Drought (Crystal Cobble Creek + Deep Forest + Ferns)"),
        ("autumn", ISOLATED_PADS_B[2], "3. Autumn Foliage & Wildfire Scar (Vibrant Crimson/Gold Oaks + Snags)"),
        ("winter", ISOLATED_PADS_B[3], "4. Deep Winter Storm (88% Snowpack + Top-Only Snow-Pillow Conifers)"),
    ]
    for k, (cx, cz), title in s_meta:
        p = raw_dir / f"season_{k}.png"
        raking_shots.append((f"season_{k}", (cx + 2.15, 2.25, cz + 2.95), (cx, 0.58, cz), 42.0, p, spp, None))
        season_panels.append((title, p))

    print(f"[4/4] Rendering 8 Isolated Vulkan 1.3 RT 1280x720 Living Biome Shots via {exe.name}...")
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], raking_shots, width=1280, height=720)

    save_lookdev_sheet(biome_panels, args.out_dir / "01_four_biomes_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 16A - 4 Living 3D Biome Dioramas (Tiled CUDA Splats + Refractive Water + Grounded Flora)")
    save_lookdev_sheet(season_panels, args.out_dir / "02_four_seasons_watershed_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 16B - Coupled 4-Season Living Alpine Watershed (Spring / Summer / Autumn Wildfire / Deep Winter)")

    print(f"\n[PASS] 16_biomes_and_seasons_3d completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
