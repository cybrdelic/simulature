"""Example 13 — Expanded Material Physics Library: Geology, Soils, Masonry, Metals, Fabric & 3D Spalted Maple (Vulkan 1.3 RT).

Showcases all 12 new first-principles CUDA material simulators PLUS 3D volumetric spalted maple:
  Bay A (Geology & Soils — 6 stations):
    1. Sierra Exfoliating Granite    2. Coastal Stratified Sandstone   3. Wet River Cobbles
    4. Forest-Floor Pine Duff        5. Desiccated Curling Mudflat     6. Alpine Snow Crust
  Bay B (Masonry, Coatings, Metals, Fabric & Spalted Maple — 7 stations):
    7. Weathered Clay Brick          8. Spanish Terracotta Tiles       9. Peeling Painted Wood
   10. Copper Verdigris Patina      11. Galvanized Zinc Spangle Steel 12. Woven Duck Canvas
   13. 3D Volumetric Spalted Maple (corner-matched solid block + turned sphere!)

Renders 1280x720 Vulkan 1.3 Hardware RT macro close-ups -> 2 high-DPI LookDev contact sheets.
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
import torch

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from examples._rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    add_displaced_sphere,
    add_greybox_bay_architecture,
    add_plinth_station,
    add_sphere_collar,
    find_engine_exe,
    lin_to_srgb_u8,
    register_pbr_material,
    register_studio_base_materials,
    register_triplet_pack,
    run_daemon_pass,
    save_lookdev_sheet,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "expanded_materials_3d"
BAY_A = (0.0, 0.0)
BAY_B = (240.0, 0.0)


def _bake_spalted_maple_3d(materials: list[dict], images_png: list[bytes], res: int = 768) -> dict[str, int]:
    """Evaluate 3D corner-matched volumetric spalted sugar maple directly from `wood.anatomy` + `spalt_field_3d`."""
    from simulature.matter.wood import SPECIES_PRESETS, WoodRecipe, anatomy, spalt_field_3d

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recipe = WoodRecipe(species="sugar_maple", cut="flat", width_mm=240.0, height_mm=140.0, age_years=260, knots=1, spalting=0.92, seed=747)
    spec = SPECIES_PRESETS["sugar_maple"]
    ew_col = torch.tensor(spec["earlywood_rgb"], device=device).view(1, 1, 3) ** 2.2
    lw_col = torch.tensor(spec["latewood_rgb"], device=device).view(1, 1, 3) ** 2.2
    pale_rot = torch.tensor([0.82, 0.77, 0.64], device=device).view(1, 1, 3) ** 2.2
    melanin = torch.tensor([0.028, 0.022, 0.020], device=device).view(1, 1, 3) ** 2.2

    def _eval(x3, y3, z3, nx, ny, nz, dx_mm, dy_mm):
        (density, knot_mask, collar, inclusion, core_flaws, pores, f_fine, f_med,
         f_coarse, f_micro, amber, ray_field, Tx, Ty, Tz, _u, _v) = anatomy(recipe, x3, y3, z3)
        end_ang = (Tx * nx + Ty * ny + Tz * nz).abs().clamp(0.0, 1.0)
        zone, bleach = spalt_field_3d(x3, y3, z3, strength=0.92, seed=747)
        lw_mix = (density * 0.85).clamp(0.0, 1.0).unsqueeze(-1)
        base = ew_col * (1.0 - lw_mix) + lw_col * lw_mix
        fvar = (0.16 * f_fine + 0.12 * f_med + 0.20 * f_micro) * (1.0 - 0.3 * knot_mask)
        base = base * torch.exp(fvar.clamp(-0.9, 0.6)[..., None])
        base = torch.lerp(base, pale_rot, (bleach * 0.78)[..., None])
        base = torch.lerp(base, melanin, (zone * 0.94)[..., None])
        base = base * (1.0 - 0.15 * end_ang[..., None])
        h = (0.018 * f_fine - 0.035 * pores - 0.045 * zone + 0.025 * density).detach().cpu().numpy().astype(np.float32)
        gy, gx = np.gradient(h, dy_mm, dx_mm)
        nnx, nny, nnz = -gx * 2.2, +gy * 2.2, np.ones_like(h)
        inv = 1.0 / np.sqrt(nnx * nnx + nny * nny + nnz * nnz + 1e-8)
        nrm_u8 = (np.clip(np.stack([nnx * inv, nny * inv, nnz * inv], -1) * 0.5 + 0.5, 0, 1) * 255).round().astype(np.uint8)
        rgh = (0.32 + 0.22 * (1.0 - density) + 0.22 * bleach + 0.18 * zone + 0.14 * end_ang).clamp(0.20, 0.92).detach().cpu().numpy()
        ao = (1.0 - 0.35 * zone).clamp(0.30, 1.0).detach().cpu().numpy()
        return (
            Image.fromarray(lin_to_srgb_u8(base.detach().cpu().numpy()), mode="RGB"),
            Image.fromarray(nrm_u8, mode="RGB"),
            Image.fromarray(np.stack([(ao * 255).astype(np.uint8), (rgh * 255).astype(np.uint8), np.zeros_like(ao, np.uint8)], -1), mode="RGB"),
        )

    x0, x1, y0, y1, z0, z1 = 40.0, 200.0, -55.0, 55.0, 22.0, 112.0
    u = torch.linspace(0, 1, res, device=device); v = torch.linspace(0, 1, int(res * 0.72), device=device)
    V, U = torch.meshgrid(v, u, indexing="ij")
    out = {}
    out["flat"] = register_pbr_material(materials, images_png, "SpaltMaple_flat", *_eval(x0 + U * (x1 - x0), y0 + V * (y1 - y0), torch.full_like(U, z1), 0, 0, 1, (x1 - x0) / res, (y1 - y0) / len(v)), clearcoat=0.28, clearcoat_roughness=0.16, anisotropy_strength=0.25)
    out["quarter"] = register_pbr_material(materials, images_png, "SpaltMaple_qtr", *_eval(x0 + U * (x1 - x0), torch.full_like(U, y1), z0 + V * (z1 - z0), 0, 1, 0, (x1 - x0) / res, (z1 - z0) / len(v)), clearcoat=0.28, clearcoat_roughness=0.16, anisotropy_strength=0.25)
    ue = torch.linspace(0, 1, len(v), device=device); Ve, Ue = torch.meshgrid(ue, ue, indexing="ij")
    out["end"] = register_pbr_material(materials, images_png, "SpaltMaple_end", *_eval(torch.full_like(Ue, x1), y0 + Ue * (y1 - y0), z0 + Ve * (z1 - z0), 1, 0, 0, (y1 - y0) / len(v), (z1 - z0) / len(v)), clearcoat=0.22, clearcoat_roughness=0.20)
    us = torch.linspace(0, 1, res, device=device); vs = torch.linspace(0, 1, res // 2, device=device)
    Vs, Us = torch.meshgrid(vs, us, indexing="ij")
    phi, th = Us * 2.0 * math.pi, Vs * math.pi
    nx_s, ny_s, nz_s = torch.sin(th) * torch.cos(phi), torch.cos(th), -torch.sin(th) * torch.sin(phi)
    out["sphere"] = register_pbr_material(materials, images_png, "SpaltMaple_sph", *_eval(120.0 + 44.0 * nz_s, 0.0 + 44.0 * nx_s, 66.0 + 44.0 * ny_s, nz_s, nx_s, ny_s, 2.0 * math.pi * 44 / res, math.pi * 44 / (res // 2)), clearcoat=0.32, clearcoat_roughness=0.14, anisotropy_strength=0.28)
    return out


def _add_3cut_block(mb_f: MeshBuilder, mb_q: MeshBuilder, mb_e: MeshBuilder, center: tuple[float, float, float], size: tuple[float, float, float], yaw_deg: float = -26.0):
    cx, cy, cz = center; hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    ang = math.radians(yaw_deg); ca, sa = math.cos(ang), math.sin(ang)
    def ry(v):
        o = v.copy(); o[:, 0] = v[:, 0] * ca + v[:, 2] * sa; o[:, 2] = -v[:, 0] * sa + v[:, 2] * ca
        return o
    def face(mb, n, cs, uvs):
        mb.add_chunk(ry(np.asarray(cs, np.float32)) + np.asarray([cx, cy, cz], np.float32), ry(np.tile(np.asarray(n, np.float32), (4, 1))), np.asarray(uvs, np.float32), np.asarray([0, 1, 2, 0, 2, 3], np.uint32))
    face(mb_f, (0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], [(1, 0), (1, 1), (0, 1), (0, 0)])
    face(mb_f, (0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], [(0, 0), (0, 1), (1, 1), (1, 0)])
    face(mb_q, (1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)], [(1, 0), (0, 0), (0, 1), (1, 1)])
    face(mb_q, (-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)], [(0, 0), (1, 0), (1, 1), (0, 1)])
    face(mb_e, (0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], [(0, 0), (1, 0), (1, 1), (0, 1)])
    face(mb_e, (0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)], [(1, 0), (0, 0), (0, 1), (1, 1)])


def build_expanded_materials_glb(glb_path: Path, tex_res: int = 1024) -> None:
    from simulature.matter import generate_geology_soil_suite, generate_masonry_metal_suite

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

    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, BAY_A[0], BAY_A[1], 20.0, 16.0)
    add_box(mb_wall, (BAY_A[0], 0.14, BAY_A[1] - 0.98), (5.50, 0.28, 1.48), uv_scale=0.5)
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, BAY_B[0], BAY_B[1], 22.0, 16.0)
    add_box(mb_wall, (BAY_B[0], 0.14, BAY_B[1] - 1.02), (7.20, 0.28, 1.48), uv_scale=0.5)

    with tempfile.TemporaryDirectory(prefix="sim_expmat_") as td:
        tmp = Path(td)
        geo_dir = tmp / "geo"; mas_dir = tmp / "mas"
        print(f"[1/3] Synthesizing 6 Geology & Soil CUDA simulators @ {tex_res}^2...")
        generate_geology_soil_suite(geo_dir, res=tex_res)
        print(f"[2/3] Synthesizing 6 Masonry, Coating, Metal & Fabric simulators + 3D Spalted Maple @ {tex_res}^2...")
        generate_masonry_metal_suite(mas_dir, res=tex_res)

        geo_specs = [
            ("sierra_granite_2k",    0, 0, 0.0052, 2.2, "cubesphere", 0.0, {}),
            ("coastal_sandstone_2k", 0, 1, 0.0068, 2.0, "equatorial", 0.0, {}),
            ("river_cobbles_2k",     0, 2, 0.0065, 3.2, "cubesphere", 0.0, {"clearcoat": 0.78, "clearcoat_roughness": 0.07}),
            ("forest_duff_2k",       1, 0, 0.0042, 2.4, "cubesphere", 0.0, {}),
            ("mudflat_clay_2k",      1, 1, 0.0095, 1.8, "cubesphere", 0.0, {}),
            ("alpine_snow_crust_2k", 1, 2, 0.0062, 1.8, "equatorial", 0.0, {"sheen_color": [0.76, 0.88, 1.0], "sheen_roughness": 0.52, "clearcoat": 0.16, "clearcoat_roughness": 0.22}),
        ]
        for stem, row, col, disp_m, sig, smode, met_f, extra_pbr in geo_specs:
            m_idx, h01 = register_triplet_pack(materials, images_png, geo_dir, stem, metallic_factor=met_f, normal_scale=1.08, macro_sigma_px=sig, **extra_pbr)
            px = BAY_A[0] + (col - 1) * 1.78
            pz = BAY_A[1] + (-0.98 if row == 0 else 0.78)
            add_plinth_station(builders, mb_plinth, mb_wall, m_idx, f"Geo_{stem}", h01, px, pz, riser_h=0.28 if row == 0 else 0.0, disp_m=disp_m, sphere_mode=smode)

        mas_specs = [
            ("weathered_brick_2k",      0, 0, 0.0060, 2.0, "arch",       0.0, {}),
            ("terracotta_tiles_2k",     0, 1, 0.0110, 2.2, "arch",       0.0, {"clearcoat": 0.18, "clearcoat_roughness": 0.26}),
            ("peeling_painted_wood_2k", 0, 2, 0.0065, 1.8, "arch",       0.0, {}),
            ("copper_verdigris_2k",     0, 3, 0.0024, 2.0, "cubesphere", 1.0, {"anisotropy_strength": 0.36}),
            ("galvanized_steel_2k",     1, 0, 0.0014, 1.5, "cubesphere", 1.0, {"anisotropy_strength": 0.68}),
            ("woven_canvas_2k",         1, 1, 0.0022, 2.0, "arch",       0.0, {"sheen_color": [0.68, 0.64, 0.56], "sheen_roughness": 0.72}),
        ]
        for stem, row, col, disp_m, sig, smode, met_f, extra_pbr in mas_specs:
            m_idx, h01 = register_triplet_pack(materials, images_png, mas_dir, stem, metallic_factor=met_f, normal_scale=1.08, macro_sigma_px=sig, **extra_pbr)
            px = BAY_B[0] + (col - 1.5) * 1.76
            pz = BAY_B[1] + (-1.02 if row == 0 else 0.78)
            add_plinth_station(builders, mb_plinth, mb_wall, m_idx, f"Mas_{stem}", h01, px, pz, riser_h=0.28 if row == 0 else 0.0, disp_m=disp_m, sphere_mode=smode)

        # Station 13 (Bay B Row 1 Col 2): Corner-Matched 3D Volumetric Spalted Maple Block + Turned Sphere!
        sp_mats = _bake_spalted_maple_3d(materials, images_png, res=768)
        px = BAY_B[0] + (2 - 1.5) * 1.76
        pz = BAY_B[1] + 0.78
        add_box(mb_plinth, (px, 0.18, pz), (1.30, 0.36, 0.94))
        add_box(mb_wall, (px, 0.375, pz), (1.24, 0.03, 0.88))
        y0 = 0.39
        mb_sf = MeshBuilder("Spalt_Flat", sp_mats["flat"]); mb_sq = MeshBuilder("Spalt_Qtr", sp_mats["quarter"])
        mb_se = MeshBuilder("Spalt_End", sp_mats["end"]); mb_ss = MeshBuilder("Spalt_Sph", sp_mats["sphere"])
        _add_3cut_block(mb_sf, mb_sq, mb_se, (px - 0.26, y0 + 0.13, pz - 0.02), (0.31, 0.26, 0.42), yaw_deg=-26.0)
        add_sphere_collar(mb_plinth, (px + 0.29, y0, pz + 0.04), r_outer=0.115, r_inner=0.090, height=0.024)
        add_displaced_sphere(mb_ss, (px + 0.29, y0 + 0.173, pz + 0.04), 0.165, height_01=None, disp_m=0.0, nu=112, nv=56, u_rep=1.0, v_rep=1.0)
        builders.extend([mb_sf, mb_sq, mb_se, mb_ss])

    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, [], [], materials, images_png, glb_path)
    print(f"[Expanded Materials GLB] Packed 13 materials across 2 bays in {time.perf_counter() - t0:.2f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 13 — Geology, Soils, Masonry, Metals & Spalted Maple (Vulkan 1.3 RT)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tex-res", type=int, default=1024)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"
    raw_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "expanded_materials_3d.glb"

    if args.build_only:
        for stale in args.out_dir.glob("expanded_materials_3d.glb*.aether*"):
            stale.unlink()
        build_expanded_materials_glb(glb_path, tex_res=args.tex_res)
        return 0

    rc = subprocess.call([sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir), "--tex-res", str(args.tex_res), "--build-only"])
    if rc != 0:
        raise RuntimeError(f"Expanded materials GLB subprocess failed (exit {rc})")

    exe = find_engine_exe()
    spp = args.spp
    raking_shots = []

    geo_panels = []
    geo_meta = [
        ("sierra_granite_2k",    0, 0, "1. Sierra Exfoliating Granite (Quartz/Feldspar/Biotite)"),
        ("coastal_sandstone_2k", 0, 1, "2. Coastal Stratified Sandstone (Tafoni + Liesegang)"),
        ("river_cobbles_2k",     0, 2, "3. Wet Riverbed Cobbles (Fluvial 3D DEM + Wet Sheen)"),
        ("forest_duff_2k",       1, 0, "4. Forest-Floor Pine Duff (4-Layer Needles & Twigs)"),
        ("mudflat_clay_2k",      1, 1, "5. Desiccated Mudflat Clay (Curled Saucer Plates)"),
        ("alpine_snow_crust_2k", 1, 2, "6. Alpine Snow Crust (Sastrugi + Crystal Sparkle)"),
    ]
    for stem, row, col, title in geo_meta:
        ax = BAY_A[0] + (col - 1) * 1.78
        az = BAY_A[1] + (-0.98 if row == 0 else 0.78)
        ay = (0.28 if row == 0 else 0.0) + 0.61
        p = raw_dir / f"cu_{stem}.png"
        raking_shots.append((stem, (ax + 0.14, ay + 0.44, az + 1.54), (ax - 0.01, ay - 0.01, az), 48.0, p, spp, None))
        geo_panels.append((title, p))

    mas_panels = []
    mas_meta = [
        ("weathered_brick_2k",      0, 0, "7. Weathered Clay Brick (Kiln Bond + Spall + Efflor)"),
        ("terracotta_tiles_2k",     0, 1, "8. Spanish Terracotta Barrel Roof Tiles"),
        ("peeling_painted_wood_2k", 0, 2, "9. Peeling Painted Wood Clapboard (3-Layer)"),
        ("copper_verdigris_2k",     0, 3, "10. Copper Verdigris Patina (Cu -> Cu2O -> Green)"),
        ("galvanized_steel_2k",     1, 0, "11. Galvanized Zinc Spangle Steel (Voronoi Crystals)"),
        ("woven_canvas_2k",         1, 1, "12. Woven Duck Canvas (Twisted Warp/Weft Yarns)"),
        ("spalted_maple_3d",        1, 2, "13. 3D Volumetric Spalted Maple (Zone Lines + Turn)"),
    ]
    for stem, row, col, title in mas_meta:
        ax = BAY_B[0] + (col - 1.5) * 1.76
        az = BAY_B[1] + (-1.02 if row == 0 else 0.78)
        ay = (0.28 if row == 0 else 0.0) + 0.61
        p = raw_dir / f"cu_{stem}.png"
        raking_shots.append((stem, (ax + 0.14, ay + 0.44, az + 1.54), (ax - 0.01, ay - 0.01, az), 48.0, p, spp, None))
        mas_panels.append((title, p))

    p_ov_b = raw_dir / "ov_bay_b.png"
    raking_shots.append(("ov_bay_b", (BAY_B[0] + 4.80, 1.65, BAY_B[1] + 4.95), (BAY_B[0] - 0.10, 0.72, BAY_B[1] - 0.10), 34.0, p_ov_b, spp, None))
    mas_panels.append(("Bay B Studio Overview — Masonry, Metals, Fabric & Spalt", p_ov_b))

    print(f"[3/3] Rendering 14 Vulkan 1.3 RT 1280x720 Shots via {exe.name}...")
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], raking_shots, width=1280, height=720)

    save_lookdev_sheet(geo_panels, args.out_dir / "01_geology_soils_3d.png", cols=3, tile_size=(820, 462), banner="Simulature Example 13A - 6 Geology & Soil CUDA Physics Simulators (Vulkan 1.3 RT | Raking Gold)")
    save_lookdev_sheet(mas_panels, args.out_dir / "02_masonry_metals_spalt_3d.png", cols=4, tile_size=(640, 360), banner="Simulature Example 13B - Masonry, Coatings, Metals, Fabric & 3D Spalted Maple (Vulkan 1.3 RT)")

    print(f"\n[PASS] 13_matter_geology_soils_and_masonry completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
