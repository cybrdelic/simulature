"""Example 14 — Multi-Archetype Photo-to-Physics Inverse Recovery & 3D Relighting (Vulkan 1.3 RT).

Tests the upgraded `simulature.inverse.fit_photo_to_physics()` (intrinsic Retinex delighting +
3x3 patch + steerable Gabor SWD + high-frequency detail transfer) across 4 challenging material archetypes:
  1. Fissured Bark (`archetype='fissured'`)
  2. Granular Sierra Granite (`archetype='granular'`)
  3. Masonry Weathered Brick (`archetype='masonry'`)
  4. Corroded Cast Iron (`archetype='corroded'`)

Each input photograph has a simulated raking illumination ramp & vignetting injected first to prove
that intrinsic delighting prevents baked shadows from polluting the recovered seamless 1024^2 PBR pack!
Then renders all 4 recovered materials + Wet/Charred counterfactuals in Vulkan 1.3 Hardware RT.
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

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from examples._common import save_contact_sheet
from examples._rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    add_greybox_bay_architecture,
    add_plinth_station,
    find_engine_exe,
    height_from_normal_gl,
    register_pbr_material,
    register_studio_base_materials,
    run_daemon_pass,
    save_lookdev_sheet,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "inverse_3d"


def _simulate_field_photo(path: Path, out_photo: Path) -> Image.Image:
    """Apply realistic off-axis sunlight ramp + lens vignetting to create a challenging non-uniform photo input."""
    im = Image.open(path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    yy, xx = np.meshgrid(np.linspace(-1, 1, 512, dtype=np.float32), np.linspace(-1, 1, 512, dtype=np.float32), indexing="ij")
    illum = (0.86 + 0.34 * xx - 0.16 * yy) * (1.0 - 0.18 * (xx * xx + yy * yy))
    lit = np.clip(arr * illum[..., None], 0.0, 1.0)
    out_im = Image.fromarray((lit * 255.0).round().astype(np.uint8), mode="RGB")
    out_im.save(out_photo)
    return out_im


def build_inverse_relighting_glb(glb_path: Path, export_res: int = 1024) -> None:
    from simulature.inverse import fit_photo_to_physics
    from simulature.matter import BarkRecipe, gen_cast_iron, gen_sierra_granite, gen_weathered_brick, generate_bark_pbr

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
    add_box(mb_wall, (0.0, 0.14, -1.02), (7.40, 0.28, 1.48), uv_scale=0.5)

    panels_2d: list[tuple[str, Image.Image]] = []

    with tempfile.TemporaryDirectory(prefix="sim_inv14_") as td:
        tmp = Path(td)
        src_dir = tmp / "sources"; src_dir.mkdir()
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=512, seed=747), src_dir / "bark")
        gen_sierra_granite(src_dir, res=512)
        gen_weathered_brick(src_dir, res=512)
        gen_cast_iron(src_dir, res=512)

        cases = [
            ("bark",    "Fissured Bark",    src_dir / "bark" / "basecolor.png",             "fissured", 0.0075, 0.70, 0.25),
            ("granite", "Sierra Granite",   src_dir / "sierra_granite_2k_albedo.png",       "granular", 0.0052, 0.75, 0.00),
            ("brick",   "Weathered Brick",  src_dir / "weathered_brick_2k_albedo.png",      "masonry",  0.0055, 0.65, 0.15),
            ("iron",    "Corroded Iron",    src_dir / "cast_iron_2k_albedo.png",            "corroded", 0.0035, 0.60, 0.30),
        ]

        for col, (key, label, src_p, arch, disp_m, cf_wet, cf_char) in enumerate(cases):
            photo_p = tmp / f"photo_{key}.png"
            photo_im = _simulate_field_photo(src_p, photo_p)
            dry_dir = tmp / f"fit_{key}_dry"
            wet_dir = tmp / f"fit_{key}_cf"

            print(f"  [Inverse {col+1}/4] Fitting '{label}' (archetype={arch}, delight=True)...")
            res_dry = fit_photo_to_physics(photo_p, dry_dir, fit_res=224, export_res=export_res, steps=110, delight=True, archetype=arch, seed=108 + col * 17)
            fit_photo_to_physics(photo_p, wet_dir, fit_res=224, export_res=export_res, steps=110, delight=True, archetype=arch, wetness=cf_wet, char_intensity=cf_char, seed=108 + col * 17)

            alb_d = Image.open(dry_dir / "basecolor.png").convert("RGB")
            nrm_d = Image.open(dry_dir / "normalGL.png").convert("RGB")
            rgh_d = np.asarray(Image.open(dry_dir / "roughness.png").convert("L"), np.uint8)
            ao_d = np.asarray(Image.open(dry_dir / "ao.png").convert("L"), np.uint8)
            met_d = np.asarray(Image.open(dry_dir / "metallic.png").convert("L"), np.uint8) if (dry_dir / "metallic.png").is_file() else np.zeros_like(ao_d)
            mr_d = Image.fromarray(np.stack([ao_d, rgh_d, met_d], -1), mode="RGB")
            h01_d = height_from_normal_gl(np.asarray(nrm_d, np.float32) / 255.0, macro_sigma_px=1.8)

            alb_w = Image.open(wet_dir / "basecolor.png").convert("RGB")
            nrm_w = Image.open(wet_dir / "normalGL.png").convert("RGB")
            rgh_w = np.asarray(Image.open(wet_dir / "roughness.png").convert("L"), np.uint8)
            ao_w = np.asarray(Image.open(wet_dir / "ao.png").convert("L"), np.uint8)
            met_w = np.asarray(Image.open(wet_dir / "metallic.png").convert("L"), np.uint8) if (wet_dir / "metallic.png").is_file() else np.zeros_like(ao_w)
            mr_w = Image.fromarray(np.stack([ao_w, rgh_w, met_w], -1), mode="RGB")

            met_f = 1.0 if float(met_d.mean()) > 4.0 else 0.0
            smode = "equatorial" if arch == "masonry" else "cubesphere"
            m_dry = register_pbr_material(materials, images_png, f"Inv_{key}_dry", alb_d, nrm_d, mr_d, metallic_factor=met_f, normal_scale=1.08)
            m_cf = register_pbr_material(materials, images_png, f"Inv_{key}_cf", alb_w, nrm_w, mr_w, metallic_factor=met_f, normal_scale=1.08)

            px = (col - 1.5) * 1.76
            add_plinth_station(builders, mb_plinth, mb_wall, m_dry, f"InvDry_{key}", h01_d, px, -1.02, riser_h=0.28, disp_m=disp_m, sphere_mode=smode)
            add_plinth_station(builders, mb_plinth, mb_wall, m_cf,  f"InvCF_{key}",  h01_d, px,  0.78, riser_h=0.0,  disp_m=disp_m, sphere_mode=smode)

            panels_2d.append((f"{label}: Lit Input Photo", photo_im))
            panels_2d.append((f"{label}: Delighted Seamless Recovery", alb_d))
            panels_2d.append((f"{label}: Wet/Char Counterfactual", alb_w))

    save_contact_sheet(
        panels_2d, EXAMPLES_DIR / "out" / "14_inverse_multi_archetype.png", cols=3, tile_size=(340, 340),
        banner="Simulature Example 14 - Multi-Archetype Photo-to-Physics (Lit Photo -> Delighted Seamless -> Counterfactual)",
    )
    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, [], [], materials, images_png, glb_path)
    print(f"[Inverse 3D GLB] Synthesized 4 archetypes x 2 states in {time.perf_counter() - t0:.2f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 14 — Multi-Archetype Inverse Photo-to-Physics 3D Relighting")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tex-res", type=int, default=1024)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"; raw_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "inverse_relighting_3d.glb"

    if args.build_only:
        for stale in args.out_dir.glob("inverse_relighting_3d.glb*.aether*"):
            stale.unlink()
        build_inverse_relighting_glb(glb_path, export_res=args.tex_res)
        return 0

    rc = subprocess.call([sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir), "--tex-res", str(args.tex_res), "--build-only"])
    if rc != 0:
        raise RuntimeError(f"Inverse GLB subprocess failed (exit {rc})")

    exe = find_engine_exe()
    spp = args.spp
    raking_shots = []
    panels = []
    labels = [
        ("bark",    "Fissured Bark"),
        ("granite", "Sierra Granite"),
        ("brick",   "Weathered Brick"),
        ("iron",    "Corroded Iron"),
    ]
    for col, (k, lbl) in enumerate(labels):
        px = (col - 1.5) * 1.76
        p_d = raw_dir / f"inv_{k}_dry.png"
        p_c = raw_dir / f"inv_{k}_cf.png"
        raking_shots.append((f"{k}_dry", (px + 0.14, 0.89 + 0.44, -1.02 + 1.54), (px - 0.01, 0.88, -1.02), 48.0, p_d, spp, None))
        raking_shots.append((f"{k}_cf",  (px + 0.14, 0.61 + 0.44,  0.78 + 1.54), (px - 0.01, 0.60,  0.78), 48.0, p_c, spp, None))
        panels.append((f"{lbl} - Recovered Dry (Raking Gold RT)", p_d))
    for col, (k, lbl) in enumerate(labels):
        panels.append((f"{lbl} - Wet/Char Counterfactual (3D RT)", raw_dir / f"inv_{k}_cf.png"))

    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], raking_shots, width=1280, height=720)
    save_lookdev_sheet(panels, args.out_dir / "14_inverse_relighting_3d.png", cols=4, tile_size=(640, 360), banner="Simulature Example 14 - Photo-to-Physics Multi-Archetype 3D Relighting (Top: Dry | Bottom: Wet/Char Counterfactual)")

    print(f"\n[PASS] 14_inverse_real_photo_relighting completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
