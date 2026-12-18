"""Example 16 — 4 Physically Simulated Biomes & 4-Season Coupled Watershed Gallery (Vulkan 1.3 RT).

Couples `simulature.terrain` (`generate_biome_terrain` + 8-dir isotropic hydraulic erosion +
`synthesize_terrain_splat_pbr`) with `simulature.climate` (`solve_climate_fields`,
`simulate_snowpack_accumulation` wind-drifted snowpack & solar-aspect ablation, and
Beer-Lambert optical water transmission) across 8 museum cutaway dioramas in Vulkan 1.3 RT:

  Bay A (01_four_biomes_3d.png):
    1. Yosemite Granite Valley     (exfoliating granite cliffs, pine duff & Beer-Lambert snowmelt stream)
    2. Coastal Sandstone Bluff     (Monterey layered sea cliffs, golden coastal scrub & surf beach)
    3. Alpine Glacial Cirque       (wind-drifted snowpack cornices, dark granite arêtes & turquoise tarn)
    4. Alluvial Meander Floodplain (curved oxbow bends, gravel point bars & lush riparian marsh)

  Bay B (02_four_seasons_watershed_3d.png — Identical Watershed Across 4 Physical Seasons):
    5. Spring Snowmelt             (receding high-altitude snowpack + swollen whitewater cascades)
    6. High Summer Drought         (snow-free granite + low clear cobble stream + warm duff)
    7. Autumn Wildfire & Foliage   (amber senescent meadows + charcoal/ash surface wildfire burn scar)
    8. Deep Winter Storm           (heavy wind-drifted snowpack burying lee valleys + cliff shedding)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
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
    add_greybox_bay_architecture,
    find_engine_exe,
    lin_to_srgb_u8,
    register_pbr_material,
    register_studio_base_materials,
    run_daemon_pass,
    save_lookdev_sheet,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "biomes_seasons_3d"
BAY_A = (0.0, 0.0)
BAY_B = (26.0, 0.0)


def _add_terrain_diorama(
    builders: list[MeshBuilder],
    mb_plinth: MeshBuilder,
    materials: list[dict],
    images_png: list[bytes],
    name: str,
    H_m: np.ndarray,
    splat: dict[str, np.ndarray],
    cx: float,
    cz: float,
    *,
    width_m: float = 2.65,
    height_scale_m: float = 0.56,
    plinth_h: float = 0.40,
) -> None:
    tex_res = splat["albedo_lin"].shape[0]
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
    Z_norm = (H_m - H_m.min()) / max(float(H_m.max() - H_m.min()), 1e-4)
    mb_t = MeshBuilder(f"Diorama_{name}", m_ter)
    add_cutaway_heightfield(mb_t, mb_plinth, (cx, 0.0, cz), width_m, width_m, plinth_h + 0.01, Z_norm * height_scale_m)
    builders.append(mb_t)


def build_biomes_seasons_glb(glb_path: Path, tex_res: int = 1024) -> None:
    from simulature.climate import ClimateConfig, simulate_snowpack_accumulation, solve_climate_fields
    from simulature.terrain import generate_biome_terrain, synthesize_terrain_splat_pbr

    t0 = time.perf_counter()
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []

    base_mats = register_studio_base_materials(materials, images_png)
    mb_floor = MeshBuilder("StudioFloor", base_mats["floor"])
    mb_wall = MeshBuilder("StudioWall", base_mats["wall"])
    mb_plinth = MeshBuilder("StudioPlinth", base_mats["plinth"])
    mb_chrome = MeshBuilder("CalChrome", base_mats["chrome"])
    mb_grey = MeshBuilder("CalGrey", base_mats["grey"])
    mb_white = MeshBuilder("CalWhite", base_mats["white"])
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, BAY_A[0], BAY_A[1], 22.0, 18.0)
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, BAY_B[0], BAY_B[1], 22.0, 18.0)

    print("[1/3] Simulating 4 Geomorphological Biomes (8-dir GPU Hydraulic Erosion + Snowpack + Optical Water)...")
    grid_n = 224
    extent = 88.0
    dx = extent / float(grid_n)
    biome_specs = [
        ("yosemite_valley",  (-1.85, -1.75), 0.56, 1601),
        ("coastal_bluff",    ( 1.85, -1.75), 0.52, 1602),
        ("alpine_cirque",    (-1.85,  1.75), 0.64, 1603),
        ("alluvial_meander", ( 1.85,  1.75), 0.34, 1604),
    ]
    hero_ter = None
    for bname, (ox, oz), h_scl, sd in biome_specs:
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
        _add_terrain_diorama(builders, mb_plinth, materials, images_png, bname, H_m, splat, BAY_A[0] + ox, BAY_A[1] + oz, height_scale_m=h_scl)
        print(f"  OK Biome {bname:18s} relief={float(H_m.max() - H_m.min()):.1f}m")

    print("[2/3] Simulating 4 Coupled Physical Seasons on Identical Sierra Alpine Watershed (Bay B)...")
    assert hero_ter is not None
    H_ws = hero_ter["height_m"]
    clim_ws = solve_climate_fields(H_ws, ClimateConfig(wind_dir_deg=235.0, wind_speed_ms=10.5, annual_precip_mm=1650.0, mean_temp_c=2.0, years=40.0, cell_size_m=dx))

    # Realistic wind-driven autumn wildfire burn plume sweeping up the eastern forested ridge
    yy, xx = np.meshgrid(np.linspace(-1, 1, grid_n, np.float32), np.linspace(-1, 1, grid_n, np.float32), indexing="ij")
    plume = np.exp(-(((xx - 0.24) / 0.42) ** 2 + ((yy + 0.14) / 0.56) ** 2))
    burn_scar = np.clip((plume - 0.22) * 2.2, 0.0, 1.0).astype(np.float32)

    season_specs = [
        ("spring", (-1.85, -1.75), 1.45, 0.50, 0.72, 0.52, None),
        ("summer", ( 1.85, -1.75), 0.00, 1.20, 0.00, 1.00, None),
        ("autumn", (-1.85,  1.75), 0.00, 1.20, 0.00, 1.00, burn_scar),
        ("winter", ( 1.85,  1.75), 2.40, 0.04, 0.92, 0.06, None),
    ]
    for sname, (ox, oz), sn_d, frz_f, w_dr, s_mlt, scar in season_specs:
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
        _add_terrain_diorama(builders, mb_plinth, materials, images_png, f"season_{sname}", H_cur, splat_s, BAY_B[0] + ox, BAY_B[1] + oz, height_scale_m=0.58)
        sn_pct = float(sn_mask.mean() * 100.0) if sn_mask is not None else 0.0
        print(f"  OK Season {sname:10s} snow_cover={sn_pct:4.1f}%")

    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, [], [], materials, images_png, glb_path)
    print(f"[Biomes & Seasons GLB] Packed 8 watershed dioramas in {time.perf_counter() - t0:.2f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 16 - 4 Biomes & 4 Seasons Coupled Dioramas (Vulkan 1.3 RT)")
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
        ("yosemite_valley",  (-1.85, -1.75), "1. Yosemite Granite Valley (Beer-Lambert Creek + Cliffs)"),
        ("coastal_bluff",    ( 1.85, -1.75), "2. Coastal Sandstone Bluff (Monterey Cliffs + Surf)"),
        ("alpine_cirque",    (-1.85,  1.75), "3. Alpine Glacial Cirque (Wind-Drifted Snow + Tarn)"),
        ("alluvial_meander", ( 1.85,  1.75), "4. Alluvial Meander Floodplain (Oxbow + Marsh)"),
    ]
    for k, (ox, oz), title in b_meta:
        cx, cz = BAY_A[0] + ox, BAY_A[1] + oz
        p = raw_dir / f"biome_{k}.png"
        raking_shots.append((f"biome_{k}", (cx + 1.85, 2.05, cz + 2.55), (cx, 0.52, cz), 42.0, p, spp, None))
        biome_panels.append((title, p))

    s_meta = [
        ("spring", (-1.85, -1.75), "1. Spring Snowmelt (Receding Drift + Swollen Cascades)"),
        ("summer", ( 1.85, -1.75), "2. High Summer Drought (Clear Cobble Stream + Granite)"),
        ("autumn", (-1.85,  1.75), "3. Autumn Foliage & Wildfire Burn Scar (Char + Ash)"),
        ("winter", ( 1.85,  1.75), "4. Deep Winter Storm (Wind-Drifted Lee Snowpack)"),
    ]
    for k, (ox, oz), title in s_meta:
        cx, cz = BAY_B[0] + ox, BAY_B[1] + oz
        p = raw_dir / f"season_{k}.png"
        raking_shots.append((f"season_{k}", (cx + 1.85, 2.05, cz + 2.55), (cx, 0.52, cz), 42.0, p, spp, None))
        season_panels.append((title, p))

    print(f"[3/3] Rendering 8 Vulkan 1.3 RT 1280x720 Watershed Shots via {exe.name}...")
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], raking_shots, width=1280, height=720)

    save_lookdev_sheet(biome_panels, args.out_dir / "01_four_biomes_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 16A - 4 Physically Simulated Geomorphological Biomes (Vulkan 1.3 Hardware RT)")
    save_lookdev_sheet(season_panels, args.out_dir / "02_four_seasons_watershed_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 16B - Coupled 4-Season Alpine Watershed Evolution (Spring / Summer / Autumn Fire / Winter)")

    print(f"\n[PASS] 16_biomes_and_seasons_3d completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
