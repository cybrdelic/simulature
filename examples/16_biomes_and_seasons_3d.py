"""Example 16 — Living 3D Biome Dioramas & 4-Season Coupled Watershed Gallery (Vulkan 1.3 RT).

Ties ALL core Simulature physics modules together (`terrain` + `climate` + `flora` + `matter` +
`ecology`) across 8 living, tree-populated, boulder-strewn, water-filled cutaway dioramas in
Vulkan 1.3 Hardware Ray Tracing:

  Bay A (01_four_biomes_3d.png — 4 Living Geomorphological Biomes):
    1. Yosemite Granite Valley     (Ponderosa/Cedar forest, granite boulders & Beer-Lambert creek)
    2. Coastal Sandstone Bluff     (wind-sculpted bluff pines, sandstone cliffs & ocean surf cove)
    3. Alpine Glacial Cirque       (wind-drifted snow cornices, subalpine conifers & turquoise tarn)
    4. Alluvial Meander Floodplain (glossy oxbow river, sandy point bars & lush Alder/Oak gallery)

  Bay B (02_four_seasons_watershed_3d.png — Identical Watershed Across 4 Physical Seasons):
    5. Spring Snowmelt             (receding ridge snowpack + swollen stream + bright spring canopy)
    6. High Summer Drought         (clear low stream + warm duff + lush deep summer forest)
    7. Autumn Wildfire & Foliage   (amber-gold autumn trees + standing charred snags in burn scar)
    8. Deep Winter Storm           (88% wind-drifted snowpack + frosted snow-laden winter conifers)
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
BAY_A = (0.0, 0.0)
BAY_B = (32.0, 0.0)


def _quat_y(yaw_rad: float, tilt_rad: float = 0.0) -> list[float]:
    """Compose yaw around +Y with optional windward lean tilt around +X."""
    cy, sy = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)
    ct, st = math.cos(tilt_rad * 0.5), math.sin(tilt_rad * 0.5)
    # q = q_y * q_x
    qx = cy * st
    qy = sy * ct
    qz = -sy * st
    qw = cy * ct
    return [qx, qy, qz, qw]


def _build_whole_tree_prototype(
    name: str,
    species: str,
    mat_wood: int,
    mat_fol: int,
    fol_proto_builders: list[MeshBuilder],
    *,
    height_m: float = 8.5,
    dbh_m: float = 0.42,
    crown_density: float = 1.0,
    foliage_tint: tuple[float, float, float] | None = None,
    snow_dust: float = 0.0,
    bare_snag: bool = False,
    seed: int = 101,
) -> tuple[MeshBuilder, MeshBuilder | None]:
    """Bake a compact diorama-ready whole-tree prototype (trunk + optional foliage mesh) for fast instancing."""
    from simulature.flora import build_species_tree

    tr = build_species_tree(species, height_m=height_m, dbh_m=dbh_m, seed=seed, crown_density=crown_density)
    mb_w = MeshBuilder(f"{name}_Wood", mat_wood)
    mb_w.add_chunk(tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, tr.wood_col)
    if bare_snag or not tr.boughs:
        return mb_w, None

    # Pre-finalize bough prototype geometry buffers once
    proto_geo = [pb.finalize() for pb in fol_proto_builders]
    mb_f = MeshBuilder(f"{name}_Fol", mat_fol)
    tint_arr = np.array([*(foliage_tint if foliage_tint is not None else (1.0, 1.0, 1.0)), 1.0], dtype=np.float32)

    for lpi, trans, quat, scl in tr.boughs:
        geo = proto_geo[lpi % len(proto_geo)]
        if geo is None:
            continue
        P, N, U, C, I = geo
        qx, qy, qz, qw = quat
        # Quaternion -> 3x3 rotation matrix
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
        ], dtype=np.float32)
        Pw = (P * float(scl)) @ R.T + np.asarray(trans, dtype=np.float32)[None, :]
        Nw = N @ R.T
        Cw = C * tint_arr[None, :]
        if snow_dust > 0.0:
            # Upper sunlit bough tips accumulate crisp white winter snow!
            up_w = np.clip(Nw[:, 1] * 0.65 + 0.35, 0.0, 1.0) * snow_dust
            sn_c = np.array([0.82, 0.85, 0.90, 1.0], dtype=np.float32)
            Cw = Cw * (1.0 - up_w[:, None]) + sn_c[None, :] * up_w[:, None]
        mb_f.add_chunk(Pw.astype(np.float32), Nw.astype(np.float32), U, I, np.clip(Cw, 0.0, 1.0).astype(np.float32))
    return mb_w, mb_f


def _add_water_basin_surface(
    builders: list[MeshBuilder],
    materials: list[dict],
    images_png: list[bytes],
    name: str,
    cx: float,
    cz: float,
    width_m: float,
    water_y: float,
    water_pbr: dict[str, np.ndarray],
) -> None:
    """Add a glossy Beer-Lambert shallow-water plane recessed naturally into the carved river/tarn/cove."""
    res = water_pbr["albedo_lin"].shape[0]
    m_wat = register_pbr_material(
        materials, images_png, f"Water_{name}",
        Image.fromarray(lin_to_srgb_u8(water_pbr["albedo_lin"]), mode="RGB"),
        Image.fromarray((np.clip(water_pbr["normal_gl"], 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"),
        Image.fromarray(np.stack([
            np.full((res, res), 255, dtype=np.uint8),
            (np.clip(water_pbr["roughness"], 0.04, 0.72) * 255.0).round().astype(np.uint8),
            np.zeros((res, res), dtype=np.uint8),
        ], axis=-1), mode="RGB"),
        normal_scale=0.55,
        ao_strength=0.15,
    )
    hw = width_m * 0.495
    P = np.array([
        [cx - hw, water_y, cz + hw],
        [cx + hw, water_y, cz + hw],
        [cx + hw, water_y, cz - hw],
        [cx - hw, water_y, cz - hw],
    ], dtype=np.float32)
    N = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    U = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32)
    I = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    mb_w = MeshBuilder(f"WaterPlane_{name}", m_wat)
    mb_w.add_chunk(P, N, U, I)
    builders.append(mb_w)


def build_biomes_seasons_glb(glb_path: Path, tex_res: int = 1024) -> None:
    from simulature.climate import (
        ClimateConfig,
        simulate_snowpack_accumulation,
        solve_climate_fields,
        synthesize_water_pbr,
    )
    from simulature.flora import (
        build_botanical_bough_prototypes,
        make_botanical_foliage_atlases,
    )
    from simulature.matter import (
        BarkRecipe,
        gen_coastal_sandstone,
        gen_sierra_granite,
        generate_bark_pbr,
    )
    from simulature.terrain import generate_biome_terrain, synthesize_terrain_splat_pbr

    t0 = time.perf_counter()
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []
    proto_builders: list[MeshBuilder] = []
    inst_nodes: list[tuple[int, list[float], list[float], float]] = []

    base_mats = register_studio_base_materials(materials, images_png)
    mb_floor = MeshBuilder("StudioFloor", base_mats["floor"])
    mb_wall = MeshBuilder("StudioWall", base_mats["wall"])
    mb_plinth = MeshBuilder("StudioPlinth", base_mats["plinth"])
    mb_chrome = MeshBuilder("CalChrome", base_mats["chrome"])
    mb_grey = MeshBuilder("CalGrey", base_mats["grey"])
    mb_white = MeshBuilder("CalWhite", base_mats["white"])
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, BAY_A[0], BAY_A[1], 26.0, 20.0)
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, BAY_B[0], BAY_B[1], 26.0, 20.0)

    print("[1/4] Building miniature 3D Space-Colonization Tree & Boulder Prototypes (4 Species x 4 Seasons)...")
    with tempfile.TemporaryDirectory(prefix="sim_bio16_") as td:
        tmp = Path(td)
        # Synthesize bark + granite/sandstone boulder materials
        gen_sierra_granite(tmp, res=512)
        gen_coastal_sandstone(tmp, res=512)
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
        # Charred deadwood snag material for autumn wildfire scar
        mat_snag = len(materials)
        materials.append({"name": "WildfireCharSnag", "pbrMetallicRoughness": {"baseColorFactor": [0.032, 0.028, 0.026, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.76}})

        # Foliage materials (using cached v5 botanical atlases!)
        atlases = make_botanical_foliage_atlases(cache_dir=EXAMPLES_DIR / "out" / "_flora_cache")
        mat_pine_fol = len(materials)
        materials.append({"name": "DioramaPineNeedles", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.54}, "doubleSided": True})
        fol_mats = {"ponderosa_pine": mat_pine_fol}
        for sp_f, akey, cut in (("incense_cedar", "cedar", 0.34), ("black_oak", "oak", 0.40), ("white_alder", "alder", 0.40)):
            ab, nb = atlases[akey]
            ia = len(images_png); images_png.append(ab)
            inm = len(images_png); images_png.append(nb)
            fol_mats[sp_f] = len(materials)
            materials.append({
                "name": f"DioramaFol_{sp_f}",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": ia}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.52},
                "normalTexture": {"index": inm, "scale": 1.0}, "alphaMode": "MASK", "alphaCutoff": cut, "doubleSided": True,
            })

        p_b = [MeshBuilder(f"PB_{k}", mat_pine_fol) for k in range(6)]
        c_b = [MeshBuilder(f"CB_{k}", fol_mats["incense_cedar"]) for k in range(3)]
        o_b = [MeshBuilder(f"OB_{k}", fol_mats["black_oak"]) for k in range(3)]
        a_b = [MeshBuilder(f"AB_{k}", fol_mats["white_alder"]) for k in range(3)]
        build_botanical_bough_prototypes(p_b, c_b, o_b, a_b, sim_to_yup, compute_smooth_normals, crown_density=0.85)
        bough_map = {"ponderosa_pine": p_b, "incense_cedar": c_b, "black_oak": o_b, "white_alder": a_b}

        # Register whole-tree prototype pairs (wood_idx, fol_idx) for instant glTF hardware instancing!
        tree_protos: dict[str, tuple[int, int | None]] = {}
        proto_specs = [
            ("pine_summer",   "ponderosa_pine", 9.6, 0.46, 0.85, None,               0.00, False, 101),
            ("pine_spring",   "ponderosa_pine", 9.6, 0.46, 0.85, (1.12, 1.24, 0.94), 0.00, False, 101),
            ("pine_winter",   "ponderosa_pine", 9.4, 0.45, 0.85, (0.86, 0.92, 0.94), 0.72, False, 102),
            ("cedar_summer",  "incense_cedar",  8.8, 0.44, 0.85, None,               0.00, False, 201),
            ("cedar_winter",  "incense_cedar",  8.8, 0.44, 0.85, (0.85, 0.92, 0.94), 0.78, False, 202),
            ("oak_summer",    "black_oak",      7.6, 0.42, 0.85, None,               0.00, False, 301),
            ("oak_autumn",    "black_oak",      7.6, 0.42, 0.85, (2.35, 1.05, 0.22), 0.00, False, 301),
            ("alder_summer",  "white_alder",    7.8, 0.34, 0.85, None,               0.00, False, 401),
            ("alder_spring",  "white_alder",    7.8, 0.34, 0.85, (1.18, 1.38, 0.88), 0.00, False, 401),
            ("alder_autumn",  "white_alder",    7.8, 0.34, 0.85, (2.20, 1.48, 0.25), 0.00, False, 401),
            ("charred_snag",  "ponderosa_pine", 8.6, 0.40, 0.55, None,               0.00, True,  501),
        ]
        for pname, sp, hm, dbh, cd, tint, sdust, snag, sd in proto_specs:
            mw, mf = _build_whole_tree_prototype(
                pname, sp, mat_snag if snag else bark_mats[sp], fol_mats[sp], bough_map[sp],
                height_m=hm, dbh_m=dbh, crown_density=cd, foliage_tint=tint, snow_dust=sdust, bare_snag=snag, seed=sd,
            )
            iw = len(proto_builders); proto_builders.append(mw)
            if mf is not None:
                ifl = len(proto_builders); proto_builders.append(mf)
            else:
                ifl = None
            tree_protos[pname] = (iw, ifl)

        # Register 2 angular displaced boulder prototypes (granite & sandstone) for instancing!
        mb_rock_g = MeshBuilder("ProtoRockGranite", mat_gran_rock)
        add_displaced_cubesphere(mb_rock_g, (0.0, 0.0, 0.0), 0.075, gran_h, disp_m=0.022, n_sub=18, uv_rep=1.0)
        idx_rock_g = len(proto_builders); proto_builders.append(mb_rock_g)

        mb_rock_s = MeshBuilder("ProtoRockSandstone", mat_sand_rock)
        add_displaced_cubesphere(mb_rock_s, (0.0, 0.0, 0.0), 0.075, sand_h, disp_m=0.020, n_sub=18, uv_rep=1.0)
        idx_rock_s = len(proto_builders); proto_builders.append(mb_rock_s)

        def _spawn_tree(pkey: str, wx: float, wy: float, wz: float, scale: float, yaw: float, tilt: float = 0.0) -> None:
            iw, ifl = tree_protos[pkey]
            q = _quat_y(yaw, tilt)
            t = [float(wx), float(wy - 0.012), float(wz)]
            inst_nodes.append((iw, t, q, float(scale)))
            if ifl is not None:
                inst_nodes.append((ifl, t, q, float(scale)))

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
            water_frac: float | None = None,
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
                normal_scale=1.02,
            )
            add_box(mb_plinth, (cx, plinth_h * 0.5, cz), (width_m + 0.16, plinth_h, width_m + 0.16))
            h_min, h_max = float(H_m.min()), float(H_m.max())
            Z_norm = (H_m - h_min) / max(h_max - h_min, 1e-4)
            mb_t = MeshBuilder(f"Diorama_{name}", m_ter)
            add_cutaway_heightfield(mb_t, mb_plinth, (cx, 0.0, cz), width_m, width_m, plinth_h + 0.01, Z_norm * height_scale_m)
            builders.append(mb_t)

            # Dedicated glossy Beer-Lambert water plane filling carved creek/oxbow/tarn/cove depressions!
            if water_frac is not None and water_frac > 0.0:
                wat_pbr = synthesize_water_pbr(
                    ter["water_depth_m"] + np.maximum(0.0, water_frac - Z_norm) * 4.0,
                    ter["flow_accum"], H_m, 88.0 / float(H_m.shape[1]), tex_res=512,
                    turbidity=0.28 if biome == "alluvial_meander" else 0.10, seed=seed + 7,
                )
                _add_water_basin_surface(builders, materials, images_png, name, cx, cz, width_m, plinth_h + 0.01 + water_frac * height_scale_m, wat_pbr)

            # Ecological placement of miniature 3D Space-Colonization Trees & Boulders on the terrain!
            ny_g, nx_g = Z_norm.shape
            dy_z, dx_z = np.gradient(Z_norm * height_scale_m, width_m / ny_g, width_m / nx_g)
            slope_deg = np.degrees(np.arctan(np.hypot(dx_z, dy_z)))
            rng = np.random.default_rng(seed + 41)

            placed_xy: list[tuple[float, float]] = []
            rock_idx = idx_rock_s if biome == "coastal_bluff" else idx_rock_g

            # 1) Place 18-24 displaced boulders along talus cliffs & riverbanks
            for _ in range(140):
                if len(placed_xy) >= 20:
                    break
                gx = int(rng.integers(10, nx_g - 10))
                gy = int(rng.integers(10, ny_g - 10))
                zn = float(Z_norm[gy, gx])
                sl = float(slope_deg[gy, gx])
                if sl < 14.0 or sl > 46.0:
                    continue
                wx = cx + (gx / float(nx_g - 1) - 0.5) * width_m
                wz = cz + (gy / float(ny_g - 1) - 0.5) * width_m
                wy = plinth_h + 0.01 + zn * height_scale_m
                if any((wx - px) ** 2 + (wz - pz) ** 2 < 0.032 for px, pz in placed_xy):
                    continue
                placed_xy.append((wx, wz))
                r_sc = float(rng.uniform(0.55, 1.35))
                inst_nodes.append((rock_idx, [wx, wy + 0.01 * r_sc, wz], _quat_y(float(rng.uniform(0, 6.28))), r_sc))

            # 2) Place 26-34 habitat-true miniature 3D Space-Colonization Trees!
            tree_xy: list[tuple[float, float]] = []
            target_trees = 18 if biome == "alpine_cirque" else (24 if biome == "coastal_bluff" else 34)
            w_cut = (water_frac + 0.025) if water_frac is not None else 0.04
            for _ in range(420):
                if len(tree_xy) >= target_trees:
                    break
                gx = int(rng.integers(14, nx_g - 14))
                gy = int(rng.integers(14, ny_g - 14))
                zn = float(Z_norm[gy, gx])
                sl = float(slope_deg[gy, gx])
                if zn < w_cut or sl > 28.0:
                    continue
                if biome == "alpine_cirque" and zn > 0.44:
                    continue  # strictly below alpine treeline!
                if biome == "coastal_bluff" and zn < 0.34:
                    continue  # perched on bluff rim above ocean surf!
                wx = cx + (gx / float(nx_g - 1) - 0.5) * width_m
                wz = cz + (gy / float(ny_g - 1) - 0.5) * width_m
                if any((wx - px) ** 2 + (wz - pz) ** 2 < 0.055 for px, pz in tree_xy):
                    continue
                tree_xy.append((wx, wz))
                wy = plinth_h + 0.01 + zn * height_scale_m

                is_burned = (burn_mask is not None) and (float(burn_mask[gy, gx]) > 0.32)
                if is_burned:
                    pkey = "charred_snag"
                    sc = float(rng.uniform(0.034, 0.052))
                elif biome == "alpine_cirque":
                    pkey = "pine_winter" if rng.random() < 0.65 else "cedar_winter"
                    sc = float(rng.uniform(0.028, 0.044))
                elif biome == "coastal_bluff":
                    pkey = "pine_summer" if rng.random() < 0.65 else "oak_summer"
                    sc = float(rng.uniform(0.030, 0.046))
                elif biome == "alluvial_meander":
                    pkey = "alder_summer" if zn < 0.35 else "oak_summer"
                    sc = float(rng.uniform(0.034, 0.052))
                else:  # yosemite_valley across 4 seasons!
                    if season == "winter":
                        pkey = "pine_winter" if rng.random() < 0.65 else "cedar_winter"
                    elif season == "autumn":
                        pkey = "oak_autumn" if rng.random() < 0.42 else ("alder_autumn" if zn < 0.35 else "pine_summer")
                    elif season == "spring":
                        pkey = "alder_spring" if zn < 0.30 else ("pine_spring" if rng.random() < 0.60 else "cedar_summer")
                    else:
                        pkey = "alder_summer" if zn < 0.28 else ("pine_summer" if rng.random() < 0.50 else ("cedar_summer" if rng.random() < 0.60 else "oak_summer"))
                    sc = float(rng.uniform(0.035, 0.054))

                tilt = float(rng.uniform(0.14, 0.26)) if biome == "coastal_bluff" else float(rng.uniform(-0.04, 0.04))
                _spawn_tree(pkey, wx, wy, wz, sc, float(rng.uniform(0.0, 2.0 * math.pi)), tilt=tilt)

        print("[2/4] Simulating 4 Living Geomorphological Biomes (Bay A: Terrain + Water + 3D Trees + Boulders)...")
        grid_n = 200
        extent = 88.0
        dx = extent / float(grid_n)
        biome_specs = [
            ("yosemite_valley",  (-2.15, -2.05), 0.56, 0.14, 1601),
            ("coastal_bluff",    ( 2.15, -2.05), 0.52, 0.16, 1602),
            ("alpine_cirque",    (-2.15,  2.05), 0.64, 0.13, 1603),
            ("alluvial_meander", ( 2.15,  2.05), 0.34, 0.24, 1604),
        ]
        hero_ter = None
        for bname, (ox, oz), h_scl, w_fr, sd in biome_specs:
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
                tex_res=tex_res, biome=bname, season="summer", snow_mask=snow_m, seed=sd,
            )
            _populate_diorama(
                bname, H_m, ter, splat, BAY_A[0] + ox, BAY_A[1] + oz,
                biome=bname, season="summer", height_scale_m=h_scl, water_frac=w_fr, seed=sd,
            )
            print(f"  OK Living Biome {bname:18s} relief={float(H_m.max() - H_m.min()):.1f}m")

        print("[3/4] Simulating 4 Coupled Physical Seasons on Living Alpine Watershed (Bay B)...")
        assert hero_ter is not None
        H_ws = hero_ter["height_m"]
        clim_ws = solve_climate_fields(H_ws, ClimateConfig(wind_dir_deg=235.0, wind_speed_ms=10.5, annual_precip_mm=1650.0, mean_temp_c=2.0, years=40.0, cell_size_m=dx))

        yy, xx = np.meshgrid(np.linspace(-1, 1, grid_n, np.float32), np.linspace(-1, 1, grid_n, np.float32), indexing="ij")
        plume = np.exp(-(((xx - 0.24) / 0.42) ** 2 + ((yy + 0.14) / 0.56) ** 2))
        burn_scar = np.clip((plume - 0.22) * 2.2, 0.0, 1.0).astype(np.float32)

        season_specs = [
            ("spring", (-2.15, -2.05), 1.45, 0.50, 0.72, 0.52, 0.17, None),
            ("summer", ( 2.15, -2.05), 0.00, 1.20, 0.00, 1.00, 0.12, None),
            ("autumn", (-2.15,  2.05), 0.00, 1.20, 0.00, 1.00, 0.11, burn_scar),
            ("winter", ( 2.15,  2.05), 2.40, 0.04, 0.92, 0.06, None, None),
        ]
        for sname, (ox, oz), sn_d, frz_f, w_dr, s_mlt, w_fr, scar in season_specs:
            H_cur = H_ws
            sn_mask = None
            if sn_d > 0.01:
                sn = simulate_snowpack_accumulation(H_ws, clim_ws, snow_depth_m=sn_d, freezing_frac=frz_f, wind_drift=w_dr, solar_melt=s_mlt, cell_size_m=dx)
                H_cur = sn["height_with_snow_m"].cpu().numpy()
                sn_mask = sn["snow_mask"].cpu().numpy()
            splat_s = synthesize_terrain_splat_pbr(
                H_cur, hero_ter["flow_accum"], hero_ter["water_depth_m"], dx,
                tex_res=tex_res, biome="yosemite_valley", season=sname, snow_mask=sn_mask, wildfire_scar=scar, seed=1610,
            )
            _populate_diorama(
                f"season_{sname}", H_cur, hero_ter, splat_s, BAY_B[0] + ox, BAY_B[1] + oz,
                biome="yosemite_valley", season=sname, height_scale_m=0.58, water_frac=w_fr, burn_mask=scar, seed=1610,
            )
            sn_pct = float(sn_mask.mean() * 100.0) if sn_mask is not None else 0.0
            print(f"  OK Living Season {sname:10s} snow_cover={sn_pct:4.1f}%")

    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, proto_builders, inst_nodes, materials, images_png, glb_path)
    print(f"[Living Biomes GLB] Packed 8 living ecosystems ({len(inst_nodes)} instanced trees/boulders) in {time.perf_counter() - t0:.2f}s")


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
        ("yosemite_valley",  (-2.15, -2.05), "1. Yosemite Granite Valley (Ponderosa/Cedar + Beer-Lambert Creek)"),
        ("coastal_bluff",    ( 2.15, -2.05), "2. Coastal Sandstone Bluff (Wind-Bent Pines + Surf Cove)"),
        ("alpine_cirque",    (-2.15,  2.05), "3. Alpine Glacial Cirque (Snow Cornices + Subalpine Conifers + Tarn)"),
        ("alluvial_meander", ( 2.15,  2.05), "4. Alluvial Meander Floodplain (Oxbow River + Riparian Alder/Oak)"),
    ]
    for k, (ox, oz), title in b_meta:
        cx, cz = BAY_A[0] + ox, BAY_A[1] + oz
        p = raw_dir / f"biome_{k}.png"
        raking_shots.append((f"biome_{k}", (cx + 2.15, 2.25, cz + 2.95), (cx, 0.58, cz), 42.0, p, spp, None))
        biome_panels.append((title, p))

    s_meta = [
        ("spring", (-2.15, -2.05), "1. Spring Snowmelt (Receding Drift + Swollen Creek + Bright Canopy)"),
        ("summer", ( 2.15, -2.05), "2. High Summer Drought (Clear Cobble Creek + Deep Sierra Forest)"),
        ("autumn", (-2.15,  2.05), "3. Autumn Foliage & Wildfire Scar (Amber Oaks + Standing Char Snags)"),
        ("winter", ( 2.15,  2.05), "4. Deep Winter Storm (88% Snowpack + Frosted Snow-Laden Conifers)"),
    ]
    for k, (ox, oz), title in s_meta:
        cx, cz = BAY_B[0] + ox, BAY_B[1] + oz
        p = raw_dir / f"season_{k}.png"
        raking_shots.append((f"season_{k}", (cx + 2.15, 2.25, cz + 2.95), (cx, 0.58, cz), 42.0, p, spp, None))
        season_panels.append((title, p))

    print(f"[4/4] Rendering 8 Vulkan 1.3 RT 1280x720 Living Biome Shots via {exe.name}...")
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], raking_shots, width=1280, height=720)

    save_lookdev_sheet(biome_panels, args.out_dir / "01_four_biomes_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 16A - 4 Living 3D Biome Dioramas (Terrain + Optical Water + Space-Colonization Trees + Boulders)")
    save_lookdev_sheet(season_panels, args.out_dir / "02_four_seasons_watershed_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 16B - Coupled 4-Season Living Alpine Watershed (Spring / Summer / Autumn Wildfire / Deep Winter)")

    print(f"\n[PASS] 16_biomes_and_seasons_3d completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
