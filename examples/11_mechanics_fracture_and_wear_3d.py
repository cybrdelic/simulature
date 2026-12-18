"""Example 11 — 3D Continuum Fracture Mechanics & Progressive Wear Study (Vulkan 1.3 RT).

Showcases genuine GPU physics-simulated material failure & multi-stage wear (NOT static heatmaps!):
  Row 1 — 4 Continuum Fracture Studies (`simulature.mechanics.simulate_anisotropic_fracture`):
    1. Orthotropic Scots Pine Wood Splitting (curved along-fiber cracks around knots + raised splinters)
    2. Concrete Alligator Cracking & Freeze-Thaw Aggregate Spalling (exposing buried crushed gravel!)
    3. Mud Desiccation Curling (polygonal shrinkage plates with physically upturned saucer edges!)
    4. Sierra Granite Thermal-Shock Exfoliation (stepped sheeting joints & conchoidal cleavage!)
  Row 2 — 4 Progressive Wear & Decay Studies (`simulate_progressive_wear` + `simulate_tire_rut_wear`):
    5. Multi-Stage Coastal Paint Peeling (wood -> chalky primer -> curled topcoat -> rust bleed)
    6. Traffic-Lane Abrasion Polishing (Archard high-point smoothing + rubber scuffing)
    7. Directional Metal Scratching & Burnishing (micro-grooves + raised burrs exposing bare iron)
    8. Brown/White Fungal Timber Rot (deep cubical cross-grain checking + delignified rot pockets)

Renders 1280x720 Vulkan 1.3 Hardware RT shots -> 2 high-DPI LookDev contact sheets.
"""
from __future__ import annotations

import argparse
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
    add_easel_mounted_slab,
    add_greybox_bay_architecture,
    add_sphere_collar,
    add_displaced_cubesphere,
    find_engine_exe,
    height_from_normal_gl,
    lin_to_srgb_u8,
    register_pbr_material,
    register_studio_base_materials,
    run_daemon_pass,
    save_lookdev_sheet,
    smooth_periodic_2d,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "fracture_wear_3d"


def _load_pack_lin(pack_dir: Path, stem: str | None = None):
    if stem is not None:
        alb_s = np.asarray(Image.open(pack_dir / f"{stem}_albedo.png").convert("RGB"), np.float32) / 255.0
        nrm = np.asarray(Image.open(pack_dir / f"{stem}_normal.png").convert("RGB"), np.float32) / 255.0
        mr = np.asarray(Image.open(pack_dir / f"{stem}_mr.png").convert("RGB"), np.float32) / 255.0
        ao, rgh = mr[..., 0], mr[..., 1]
        h_mm = height_from_normal_gl(nrm, macro_sigma_px=0.5) * 8.0
    else:
        alb_s = np.asarray(Image.open(pack_dir / "basecolor.png").convert("RGB"), np.float32) / 255.0
        nrm = np.asarray(Image.open(pack_dir / "normalGL.png").convert("RGB"), np.float32) / 255.0
        rgh = np.asarray(Image.open(pack_dir / "roughness.png").convert("L"), np.float32) / 255.0
        ao = np.asarray(Image.open(pack_dir / "ao.png").convert("L"), np.float32) / 255.0
        h_mm = np.asarray(Image.open(pack_dir / "height16.png"), np.float32) / 65535.0 * 6.0
    alb_lin = np.power(np.clip(alb_s, 0.0, 1.0), 2.2)
    return alb_lin, nrm, rgh, ao, h_mm


def _pack_imgs(alb_lin: np.ndarray, nrm: np.ndarray, ao: np.ndarray, rgh: np.ndarray, met: np.ndarray | None = None):
    alb_im = Image.fromarray(lin_to_srgb_u8(alb_lin), mode="RGB")
    nrm_im = Image.fromarray((np.clip(nrm, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    ao_u8 = (np.clip(ao, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    rgh_u8 = (np.clip(rgh, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    met_u8 = np.zeros_like(ao_u8) if met is None else (np.clip(met, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    mr_im = Image.fromarray(np.stack([ao_u8, rgh_u8, met_u8], axis=-1), mode="RGB")
    return alb_im, nrm_im, mr_im


def build_fracture_wear_glb(glb_path: Path, tex_res: int = 1024) -> dict[str, tuple[float, float, float]]:
    from simulature.matter import (
        WoodRecipe,
        gen_asphalt_weathered,
        gen_cast_iron,
        gen_concrete_broom,
        gen_sierra_granite,
        generate_wood_pbr,
    )
    from simulature.mechanics import simulate_anisotropic_fracture, simulate_progressive_wear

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

    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, 0.0, 0.0, 22.0, 16.0)
    add_box(mb_wall, (0.0, 0.14, -1.05), (7.40, 0.28, 1.48), uv_scale=0.5)

    anchors: dict[str, tuple[float, float, float]] = {}

    with tempfile.TemporaryDirectory(prefix="sim_fracwear_") as td:
        tmp = Path(td)
        print(f"[1/2] Simulating 4 Continuum Fracture & 4 Progressive Wear Studies @ {tex_res}^2 (CUDA)...")

        # Base substrates from Simulature.matter
        wood_dir = tmp / "scots_pine"
        generate_wood_pbr(WoodRecipe(species="scots_pine", cut="flat", res_x=tex_res, res_y=tex_res, knots=2, finish="raw", wear_level=0.15, drying_checks=0.25, seed=747), wood_dir)
        w_alb, w_nrm, w_rgh, w_ao, w_h = _load_pack_lin(wood_dir)
        aniso_rgb = np.asarray(Image.open(wood_dir / "anisotropy.png").convert("RGB"), np.float32) / 255.0
        fiber_rad = (aniso_rgb[..., 0] - 0.5) * (2.0 * np.pi)

        arch_dir = tmp / "arch"
        arch_dir.mkdir(parents=True, exist_ok=True)
        gen_concrete_broom(arch_dir, res=tex_res, expansion_joint=False, stem="conc_base")
        gen_sierra_granite(arch_dir, res=tex_res)
        gen_asphalt_weathered(arch_dir, res=tex_res)
        gen_cast_iron(arch_dir, res=tex_res)

        c_alb, c_nrm, c_rgh, c_ao, c_h = _load_pack_lin(arch_dir, "conc_base")
        g_alb, g_nrm, g_rgh, g_ao, g_h = _load_pack_lin(arch_dir, "sierra_granite_2k")
        a_alb, a_nrm, a_rgh, a_ao, a_h = _load_pack_lin(arch_dir, "asphalt_weathered_2k")
        i_alb, i_nrm, i_rgh, i_ao, i_h = _load_pack_lin(arch_dir, "cast_iron_2k")
        i_mr = np.asarray(Image.open(arch_dir / "cast_iron_2k_mr.png").convert("RGB"), np.float32) / 255.0
        i_met = i_mr[..., 2]

        stations: list[tuple[str, int, int, Image.Image, Image.Image, Image.Image, np.ndarray, float, float]] = []

        # --- ROW 0: 4 CONTINUUM FRACTURE STUDIES ---
        # 1. Orthotropic Wood Splitting along curved fibers around knots!
        fw = simulate_anisotropic_fracture(w_h, mode="wood_split", fiber_angle_rad=fiber_rad, load_intensity=0.84, tile_mm=240.0, seed=111)
        cr_w = fw["crack_field"].cpu().numpy()
        exp_w = fw["exposed_interior"].cpu().numpy()
        alb1 = w_alb * (1.0 - 0.88 * cr_w[..., None]) + np.array([0.48, 0.34, 0.17], np.float32) * (0.28 * exp_w * (1.0 - cr_w))[..., None]
        rgh1 = np.clip(w_rgh + 0.36 * cr_w + 0.16 * exp_w, 0.15, 0.97)
        h1 = fw["height_fractured_mm"].cpu().numpy()
        h1_01 = smooth_periodic_2d((h1 - h1.min()) / max(float(h1.max() - h1.min()), 1e-4), 1.4)
        stations.append(("wood_split", 0, 0, *_pack_imgs(alb1, fw["normal_gl"].cpu().numpy(), w_ao * fw["ao"].cpu().numpy(), rgh1), h1_01, 0.0085, 0.0))

        # 2. Concrete Alligator Fracture + Aggregate-Exposing Freeze-Thaw Spalling!
        fc = simulate_anisotropic_fracture(c_h, mode="concrete_spall", load_intensity=0.82, tile_mm=600.0, seed=222)
        cr_c = fc["crack_field"].cpu().numpy()
        sp_c = fc["spall_mask"].cpu().numpy()
        # Exposed spalled core shows darker rough crushed grey-ochre stone aggregate!
        core_col = np.array([0.19, 0.175, 0.155], np.float32) * (0.75 + 0.45 * (fc["height_fractured_mm"].cpu().numpy() % 1.0))[..., None]
        alb2 = c_alb * (1.0 - 0.78 * sp_c[..., None]) + core_col * (0.78 * sp_c[..., None])
        alb2 = alb2 * (1.0 - 0.82 * cr_c[..., None])
        rgh2 = np.clip(c_rgh + 0.12 * sp_c + 0.14 * cr_c, 0.45, 0.98)
        h2 = fc["height_fractured_mm"].cpu().numpy()
        h2_01 = smooth_periodic_2d((h2 - h2.min()) / max(float(h2.max() - h2.min()), 1e-4), 1.4)
        stations.append(("concrete_spall", 0, 1, *_pack_imgs(alb2, fc["normal_gl"].cpu().numpy(), c_ao * fc["ao"].cpu().numpy(), rgh2), h2_01, 0.0095, 0.0))

        # 3. Desiccation Mud-Crack Curling (upturned saucer clay plates!)
        base_mud_h = np.zeros((tex_res, tex_res), dtype=np.float32)
        fm = simulate_anisotropic_fracture(base_mud_h, mode="mud_desiccation", load_intensity=0.88, tile_mm=700.0, seed=333)
        cr_m = fm["crack_field"].cpu().numpy()
        curl_m = fm["curl_lift_mm"].cpu().numpy()
        curl_n = np.clip(curl_m / max(float(curl_m.max()), 1e-3), 0.0, 1.0)
        c_clay = np.array([0.33, 0.27, 0.20], np.float32) ** 2.2
        c_rim = np.array([0.56, 0.49, 0.39], np.float32) ** 2.2
        c_gap = np.array([0.04, 0.03, 0.02], np.float32) ** 2.2
        alb3 = c_clay * (1.0 - 0.78 * curl_n[..., None]) + c_rim * (0.78 * curl_n[..., None])
        alb3 = alb3 * (1.0 - 0.92 * cr_m[..., None]) + c_gap * (0.92 * cr_m[..., None])
        rgh3 = np.clip(0.84 + 0.10 * curl_n - 0.24 * cr_m, 0.48, 0.96)
        h3 = fm["height_fractured_mm"].cpu().numpy()
        h3_01 = smooth_periodic_2d((h3 - h3.min()) / max(float(h3.max() - h3.min()), 1e-4), 1.6)
        stations.append(("mud_curling", 0, 2, *_pack_imgs(alb3, fm["normal_gl"].cpu().numpy(), fm["ao"].cpu().numpy(), rgh3), h3_01, 0.0115, 0.0))

        # 4. Sierra Granite Thermal-Shock Exfoliation & Stepped Sheeting Fracture
        fg = simulate_anisotropic_fracture(g_h, mode="rock_exfoliation", load_intensity=0.78, tile_mm=750.0, seed=444)
        sp_g = fg["spall_mask"].cpu().numpy()
        cr_g = fg["crack_field"].cpu().numpy()
        # Freshly spalled unweathered crystalline granite interior is crisper/brighter than aged crust!
        alb4 = g_alb * (1.0 + 0.24 * sp_g[..., None]) * (1.0 - 0.75 * cr_g[..., None])
        rgh4 = np.clip(g_rgh - 0.14 * sp_g + 0.12 * cr_g, 0.24, 0.96)
        h4 = fg["height_fractured_mm"].cpu().numpy()
        h4_01 = smooth_periodic_2d((h4 - h4.min()) / max(float(h4.max() - h4.min()), 1e-4), 1.6)
        stations.append(("rock_exfoliation", 0, 3, *_pack_imgs(alb4, fg["normal_gl"].cpu().numpy(), g_ao * fg["ao"].cpu().numpy(), rgh4), h4_01, 0.0105, 0.0))

        # --- ROW 1: 4 PROGRESSIVE WEAR & DECAY STUDIES ---
        # 5. Multi-Stage Coastal Paint Peeling (seafoam topcoat -> chalky primer -> raw wood -> rust bleed)
        paint_col = np.broadcast_to((np.array([0.24, 0.46, 0.48], np.float32) ** 2.2)[None, None, :], w_alb.shape).copy()
        pw = simulate_progressive_wear(paint_col, np.full_like(w_rgh, 0.44), w_h, mode="paint_peel", wear_intensity=0.78, years=24.0, tile_mm=300.0, seed=555)
        peel_m = pw["wear_mask"].cpu().numpy()
        alb5 = pw["albedo_lin"].cpu().numpy() * (1.0 - 0.65 * peel_m[..., None]) + (w_alb * 0.75) * (0.65 * peel_m[..., None])
        h5 = pw["height_mm"].cpu().numpy()
        h5_01 = smooth_periodic_2d((h5 - h5.min()) / max(float(h5.max() - h5.min()), 1e-4), 1.4)
        stations.append(("paint_peel", 1, 0, *_pack_imgs(alb5, pw["normal_gl"].cpu().numpy(), pw["ao"].cpu().numpy(), pw["roughness"].cpu().numpy()), h5_01, 0.0065, 0.0))

        # 6. Traffic-Lane Abrasion Polishing on Asphalt (Archard wear smoothing + rubber scuffing)
        pt = simulate_progressive_wear(a_alb, a_rgh, a_h, mode="traffic_polish", wear_intensity=0.88, years=18.0, tile_mm=1200.0, seed=666)
        h6 = pt["height_mm"].cpu().numpy()
        h6_01 = smooth_periodic_2d((h6 - h6.min()) / max(float(h6.max() - h6.min()), 1e-4), 1.6)
        stations.append(("traffic_polish", 1, 1, *_pack_imgs(pt["albedo_lin"].cpu().numpy(), pt["normal_gl"].cpu().numpy(), a_ao * pt["ao"].cpu().numpy(), pt["roughness"].cpu().numpy()), h6_01, 0.0038, 0.0))

        # 7. Directional Metal Scratching & Burnishing on Oxidized Cast Iron (exposing bright steel grooves + burrs!)
        pm = simulate_progressive_wear(i_alb, i_rgh, i_h, mode="metal_scratch", wear_intensity=0.86, years=12.0, tile_mm=320.0, seed=777)
        sc_m = pm["wear_mask"].cpu().numpy()
        met7 = np.clip(i_met * (1.0 - sc_m) + 0.96 * sc_m, 0.0, 0.97)
        h7 = pm["height_mm"].cpu().numpy()
        h7_01 = smooth_periodic_2d((h7 - h7.min()) / max(float(h7.max() - h7.min()), 1e-4), 1.4)
        stations.append(("metal_scratch", 1, 2, *_pack_imgs(pm["albedo_lin"].cpu().numpy(), pm["normal_gl"].cpu().numpy(), i_ao * pm["ao"].cpu().numpy(), pm["roughness"].cpu().numpy(), met7), h7_01, 0.0042, 1.0))

        # 8. Brown-Rot Cubical Checking & White-Rot Fungal Decay on Timber
        pr = simulate_progressive_wear(w_alb, w_rgh, w_h, mode="fungal_rot", wear_intensity=0.84, years=30.0, tile_mm=240.0, seed=888)
        h8 = pr["height_mm"].cpu().numpy()
        h8_01 = smooth_periodic_2d((h8 - h8.min()) / max(float(h8.max() - h8.min()), 1e-4), 1.4)
        stations.append(("fungal_rot", 1, 3, *_pack_imgs(pr["albedo_lin"].cpu().numpy(), pr["normal_gl"].cpu().numpy(), w_ao * pr["ao"].cpu().numpy(), pr["roughness"].cpu().numpy()), h8_01, 0.0080, 0.0))

        # Place all 8 stations cleanly in 2 rows x 4 columns (16 cm air gap between sphere & slab!)
        for key, row, col, alb_i, nrm_i, mr_i, h01, disp_m, met_f in stations:
            m_idx = register_pbr_material(materials, images_png, f"Mech_{key}", alb_i, nrm_i, mr_i, metallic_factor=met_f, normal_scale=1.12)
            px = (col - 1.5) * 1.76
            pz = -1.05 if row == 0 else 0.80
            riser_h = 0.28 if row == 0 else 0.0
            plinth_h = 0.36
            top_y = riser_h + plinth_h
            add_box(mb_plinth, (px, riser_h + plinth_h * 0.5, pz), (1.30, plinth_h, 0.94))
            add_box(mb_wall, (px, top_y + 0.015, pz), (1.24, 0.03, 0.88))
            y0 = top_y + 0.03

            sph_x, sph_r = px - 0.31, 0.22
            slb_x, slb_w = px + 0.27, 0.40
            add_sphere_collar(mb_plinth, (sph_x, y0, pz - 0.02), r_outer=0.145, r_inner=0.115, height=0.028)
            mb_s = MeshBuilder(f"Hero_Mech_{key}_Sph", m_idx)
            add_displaced_cubesphere(mb_s, (sph_x, y0 + sph_r + 0.008, pz - 0.02), sph_r, h01, disp_m=disp_m, n_sub=64, uv_rep=1.0)
            mb_b = MeshBuilder(f"Hero_Mech_{key}_Slb", m_idx)
            add_easel_mounted_slab(mb_b, mb_plinth, slb_x, y0, pz + 0.03, slb_w, slb_w, 0.044, h01, disp_m=disp_m, tilt_x_deg=24.0, nx=144, ny=144)
            builders.extend([mb_s, mb_b])
            anchors[key] = (px - 0.01, y0 + 0.22, pz)

    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, [], [], materials, images_png, glb_path)
    print(f"[Fracture/Wear GLB] Packed 8 continuum fracture & wear stations in {time.perf_counter() - t0:.2f}s")
    return anchors


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 11 — 3D Fracture & Progressive Wear Study (Vulkan 1.3 RT)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tex-res", type=int, default=1024)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"
    raw_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "fracture_wear_3d.glb"

    if args.build_only:
        for stale in args.out_dir.glob("fracture_wear_3d.glb*.aether*"):
            stale.unlink()
        build_fracture_wear_glb(glb_path, tex_res=args.tex_res)
        return 0

    rc = subprocess.call([sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir), "--tex-res", str(args.tex_res), "--build-only"])
    if rc != 0:
        raise RuntimeError(f"GLB synthesis subprocess failed (exit {rc})")

    # Deterministic station anchors matching build_fracture_wear_glb
    row0_keys = ["wood_split", "concrete_spall", "mud_curling", "rock_exfoliation"]
    row1_keys = ["paint_peel", "traffic_polish", "metal_scratch", "fungal_rot"]
    anchors = {}
    for row, keys in enumerate((row0_keys, row1_keys)):
        for col, k in enumerate(keys):
            px = (col - 1.5) * 1.76
            pz = -1.05 if row == 0 else 0.80
            y0 = (0.28 if row == 0 else 0.0) + 0.39
            anchors[k] = (px - 0.01, y0 + 0.22, pz)

    exe = find_engine_exe()
    spp = args.spp
    raking_shots = []
    noon_shots = []

    p_ov_rak = raw_dir / "overview_raking.png"
    p_ov_noon = raw_dir / "overview_noon.png"
    raking_shots.append(("overview_raking", (4.85, 1.68, 4.95), (-0.05, 0.72, -0.10), 34.0, p_ov_rak, spp, None))
    noon_shots.append(("overview_noon", (-2.60, 2.75, 5.80), (0.0, 0.70, -0.10), 34.0, p_ov_noon, spp, None))

    frac_panels = [("Studio Overview — 8 Fracture & Wear Specimens (Raking Gold)", p_ov_rak)]
    wear_panels = [("Studio Overview — 8 Fracture & Wear Specimens (Noon Daylight)", p_ov_noon)]

    frac_titles = [
        ("wood_split",       "1. Orthotropic Wood Splitting (Hankinson Fiber Cracks)"),
        ("concrete_spall",   "2. Concrete Alligator Fracture & Aggregate Spalling"),
        ("mud_curling",      "3. Mud Desiccation Curling (Upturned Saucer Plates)"),
        ("rock_exfoliation", "4. Sierra Granite Thermal-Shock Exfoliation"),
    ]
    wear_titles = [
        ("paint_peel",       "5. Coastal Paint Peeling (Substrate -> Primer -> Curl)"),
        ("traffic_polish",   "6. Traffic-Lane Abrasion Polishing (Archard Wear)"),
        ("metal_scratch",    "7. Directional Metal Scratching & Burnished Burrs"),
        ("fungal_rot",       "8. Brown-Rot Cubical Checking & White-Rot Decay"),
    ]

    for key, title in frac_titles:
        ax, ay, az = anchors[key]
        p = raw_dir / f"cu_{key}.png"
        raking_shots.append((key, (ax + 0.14, ay + 0.44, az + 1.54), (ax - 0.01, ay - 0.01, az), 48.0, p, spp, None))
        frac_panels.append((title, p))

    for key, title in wear_titles:
        ax, ay, az = anchors[key]
        p = raw_dir / f"cu_{key}.png"
        raking_shots.append((key, (ax + 0.14, ay + 0.44, az + 1.54), (ax - 0.01, ay - 0.01, az), 48.0, p, spp, None))
        wear_panels.append((title, p))

    print(f"[2/2] Rendering 10 Vulkan 1.3 RT 1280x720 Shots via {exe.name}...")
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], raking_shots, width=1280, height=720)
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["noon"], noon_shots, width=1280, height=720)

    save_lookdev_sheet(frac_panels[1:], args.out_dir / "01_fracture_studies_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Mechanics 01 - Continuum Fracture Studies (Wood Split, Concrete Spall, Mud Curling, Rock Exfoliation)")
    save_lookdev_sheet(wear_panels[1:], args.out_dir / "02_progressive_wear_studies_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Mechanics 02 - Progressive Wear Studies (Paint Peel, Traffic Polish, Metal Scratch, Fungal Rot)")
    save_lookdev_sheet([frac_panels[0], wear_panels[0]], args.out_dir / "00_overview_fracture_wear_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 11 - 3D Continuum Fracture & Progressive Wear Museum Studio (Vulkan 1.3 RT)")

    print(f"\n[PASS] 11_mechanics_fracture_and_wear_3d completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
