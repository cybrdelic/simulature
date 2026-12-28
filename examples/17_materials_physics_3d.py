"""Example 17 — True Physics-Simulated Material Library (18 GPU Solvers, Zero Procedural Art Gate).

Synthesizes 7 geological/cryosphere/organic + 11 architectural/metal/glass/fabric PBR packs
strictly from continuum/DEM/PDE/pyrolysis/ODLA physics (`geology_physics` & `arch_physics`),
runs Gate 4 toroidal seam & spectral audits, and renders macro + raking Vulkan 1.3 RT sheets.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    add_plinth_station,
    find_engine_exe,
    register_pbr_material,
    register_triplet_pack,
    run_daemon_pass,
    save_lookdev_sheet,
    write_glb,
)
from simulature.matter import generate_arch_physics_suite, generate_geology_physics_suite
from simulature.validate import audit_3d_lookdev_render, audit_surface_realism


def main() -> None:
    t0 = time.perf_counter()
    out_dir = EXAMPLES_DIR / "out" / "materials_physics_3d"
    packs_geo = out_dir / "packs_geo"
    packs_arch = out_dir / "packs_arch"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Stage 1] Synthesizing 18 First-Principles Physics Material Packs (1024x1024 CUDA)...")
    geo_stems = generate_geology_physics_suite(packs_geo, res=1024)
    arch_stems = generate_arch_physics_suite(packs_arch, res=1024)

    # Gate 4 Quantitative Seam & Realism Audit on ALL 18 materials
    periodic_arch = {
        "corrugated_rust_metal_2k", "ashlar_limestone_2k", "glazed_ceramic_tile_2k",
        "woven_denim_2k", "cobblestone_pavers_2k", "dry_stacked_stone_2k",
        "charred_shou_sugi_ban_2k",
    }
    aniso_metals = {"brushed_stainless_2k", "charred_shou_sugi_ban_2k"}
    metallic_arch = {"corrugated_rust_metal_2k", "brushed_stainless_2k"}
    print("\n[Gate 4] Toroidal Seam & Anti-Procedural Audit:")
    for d, stems in ((packs_geo, geo_stems), (packs_arch, arch_stems)):
        for st in stems:
            rep = audit_surface_realism(
                st, d / f"{st}_albedo.png", d / f"{st}_normal.png",
                allow_periodic_masonry=(st in periodic_arch),
                allow_anisotropic_rows=(st in aniso_metals),
                is_metallic=(st in metallic_arch),
            )
            flag_s = ",".join(rep.flags) if rep.flags else "OK"
            print(f"  {st:<26s} seam={rep.seam_ratio:.2f}  ac={rep.autocorr_offpeak:.2f}  psd={rep.psd_slope:.2f}  [{flag_s}]")

    # Build Vulkan 1.3 Hardware RT Studio with native KHR optical materials
    materials: list[dict] = []
    images_png: list[bytes] = []

    def _solid(name: str, rgb: tuple[int, int, int], rgh: int) -> int:
        alb = Image.new("RGB", (64, 64), rgb)
        nrm = Image.new("RGB", (64, 64), (128, 128, 255))
        mr = Image.new("RGB", (64, 64), (255, rgh, 0))
        return register_pbr_material(materials, images_png, name, alb, nrm, mr, normal_scale=0.0)

    mat_floor = _solid("StudioFloor", (48, 51, 56), 196)
    mat_plinth = _solid("StudioPlinth", (34, 37, 42), 182)
    mat_wall = _solid("StudioCap", (66, 70, 77), 178)

    mb_floor = MeshBuilder("StudioFloor", mat_floor)
    mb_plinth = MeshBuilder("StudioPlinth", mat_plinth)
    mb_wall = MeshBuilder("StudioCap", mat_wall)
    add_box(mb_floor, (0.0, -0.05, 0.0), (54.0, 0.10, 26.0))
    # Clean neutral backdrop walls behind each row so stations never overlap in background
    add_box(mb_wall, (0.0, 2.2, -5.2), (28.0, 4.4, 0.14))
    add_box(mb_wall, (0.0, 2.2,  2.4), (28.0, 4.4, 0.14))
    builders: list[MeshBuilder] = [mb_floor, mb_plinth, mb_wall]

    # Material LookDev catalog: (pack_dir, stem, label, sphere_mode, disp_m, mat_kwargs)
    specs = [
        (packs_geo, "columnar_basalt_2k",       "Columnar Basalt (Hookean Cooling + Vesicles)",   "cubesphere", 0.008, {}),
        (packs_geo, "pahoehoe_lava_2k",         "Pahoehoe Lava (Viscoplastic Buckling PDE)",      "cubesphere", 0.009, {"clearcoat": 0.22, "clearcoat_roughness": 0.28}),
        (packs_geo, "red_slickrock_2k",         "Red Slickrock (Aeolian + Dorsey Varnish)",       "cubesphere", 0.007, {}),
        (packs_geo, "glacial_blue_ice_2k",      "Glacial Blue Ice (Phase-Field + Refractive IOR)","cubesphere", 0.006, {"ior": 1.309, "transmission": 0.68, "volume_attenuation_color": [0.58, 0.88, 0.98], "volume_attenuation_distance": 0.45, "clearcoat": 0.55, "clearcoat_roughness": 0.08}),
        (packs_geo, "karst_travertine_2k",      "Karst Travertine (CaCO3 Rimstone Pool PDE)",     "cubesphere", 0.007, {}),
        (packs_geo, "broadleaf_litter_2k",      "Broadleaf Litter (3D Veined Curled Leaf-Drop)",  "cubesphere", 0.008, {}),
        (packs_geo, "velvet_moss_carpet_2k",    "Velvet Moss (2500 ODLA Bryophyte Shoots)",       "cubesphere", 0.009, {"sheen_color": [0.34, 0.50, 0.16], "sheen_roughness": 0.72}),
        (packs_arch, "cobblestone_pavers_2k",   "Cobblestone Pavers (3D DEM Settled Setts)",      "cubesphere", 0.009, {}),
        (packs_arch, "dry_stacked_stone_2k",    "Dry-Stacked Stone (Cleaved Slabs + Rain Wash)",  "arch",       0.008, {}),
        (packs_arch, "corrugated_rust_metal_2k","Corrugated Rust (85-Step Dendritic PDE)",    "arch",       0.009, {"metallic_factor": 1.0}),
        (packs_arch, "charred_shou_sugi_ban_2k","Shou Sugi Ban (3D Wood.py Pyrolysis Cracks)",    "arch",       0.007, {}),
        (packs_arch, "ashlar_limestone_2k",     "Ashlar Limestone (Chisel + Lime Mortar)",        "arch",       0.006, {}),
        (packs_arch, "polished_marble_2k",      "Polished Marble (Curl-Shear + Healed Veins)",    "cubesphere", 0.002, {"clearcoat": 0.78, "clearcoat_roughness": 0.05}),
        (packs_arch, "brushed_stainless_2k",    "Brushed 304 Stainless (220-Grit Anisotropic)",   "arch",       0.0015,{"metallic_factor": 1.0, "anisotropy_strength": 0.75}),
        (packs_arch, "architectural_glass_2k",  "Arch Glass (Refractive IOR 1.52 + Raindrops)",   "arch",       0.002, {"ior": 1.52, "transmission": 0.86, "volume_attenuation_color": [0.88, 0.96, 0.93], "volume_attenuation_distance": 1.4, "clearcoat": 0.75, "clearcoat_roughness": 0.04}),
        (packs_arch, "glazed_ceramic_tile_2k",  "Glazed Ceramic (Meniscus Pool + Thermal Craze)", "arch",       0.004, {"clearcoat": 0.82, "clearcoat_roughness": 0.05}),
        (packs_arch, "weathered_leather_2k",    "Weathered Leather (Fine 1.5mm Grain + Pull-Up)", "cubesphere", 0.002, {"sheen_color": [0.42, 0.25, 0.14], "sheen_roughness": 0.62}),
        (packs_arch, "woven_denim_2k",          "Woven 3/1 Twill Denim (Twisted Cotton Yarns)",   "arch",       0.003, {"sheen_color": [0.32, 0.42, 0.62], "sheen_roughness": 0.76}),
    ]

    # Layout in 2 spacious rows (9 per row, 2.2m apart, isolated back-to-back backdrop)
    targets: list[tuple[str, tuple[float, float, float]]] = []
    for idx, (pdir, stem, label, smode, disp, mkw) in enumerate(specs):
        row, col = divmod(idx, 9)
        px = (col - 4.0) * 2.35
        pz = -3.8 if row == 0 else 3.8
        m_idx, h01 = register_triplet_pack(materials, images_png, pdir, stem, macro_sigma_px=1.6, **mkw)
        tgt = add_plinth_station(builders, mb_plinth, mb_wall, m_idx, stem, h01, px, pz, disp_m=disp, sphere_mode=smode)
        targets.append((label, tgt))

    glb_path = out_dir / "materials_physics_studio.glb"
    write_glb(builders, [], [], materials, images_png, glb_path)

    exe = find_engine_exe()
    raw_dir = out_dir / "raw"
    # Render close-up grazing raking-gold lighting (exposes ANY procedural art tell immediately!)
    shots = []
    for idx, (label, (tx, ty, tz)) in enumerate(targets):
        out_p = raw_dir / f"mat_{idx:02d}.png"
        shots.append((label, (tx + 0.06, ty + 0.34, tz + 1.18), (tx, ty - 0.02, tz), 46.0, out_p, 16, None))

    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], shots, width=768, height=512)

    # Assemble 2 crisp contact sheets (Sheet A: 9 Natural/Stone, Sheet B: 9 Built/Metal/Glass/Soft)
    sheet_a = save_lookdev_sheet(
        [(targets[i][0], raw_dir / f"mat_{i:02d}.png") for i in range(9)],
        out_dir / "01_geology_stone_physics_3d.png", cols=3, tile_size=(700, 466),
        banner="Simulature Stage 1A - True Physics Geology, Cryosphere, Organic & Stone (Vulkan 1.3 RT Raking)",
    )
    sheet_b = save_lookdev_sheet(
        [(targets[i][0], raw_dir / f"mat_{i:02d}.png") for i in range(9, 18)],
        out_dir / "02_arch_metals_glass_soft_physics_3d.png", cols=3, tile_size=(700, 466),
        banner="Simulature Stage 1B - True Physics Metals, Pyrolysis Wood, Glass, Ceramic & Soft (Vulkan 1.3 RT)",
    )
    for sh in (sheet_a, sheet_b):
        aud = audit_3d_lookdev_render(sh)
        print(f"  [Render Audit] {sh.name}: blown={aud['clip_hi_pct']:.2f}% crush={aud['crush_lo_pct']:.2f}% passed={aud['passed']}")
    print(f"\n[Stage 1] Completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
