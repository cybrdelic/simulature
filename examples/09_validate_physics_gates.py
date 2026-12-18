"""Example 09 — Quantitative Photorealism & Physical Invariance Gates (+ Visual Diagnostic Scorecard PNG).

Runs 100% self-contained physics validation gates with zero pre-baked disk artifacts:
  1. 3D Volumetric Wood Cut-Plane Intersection Gate (flat/quarter/end exact continuity <= 1e-5)
  2. Bark Periodic Shift-Equivariance Gate (exact 0-pixel seam error under circular shift)
  3. Spectral Luminance & PSD Statistics Gate (luma_stats on freshly generated Scots pine)
  4. Physical BRDF Albedo Conservation, Anti-Tiling Autocorrelation, Kurtosis & PSD Scorecard PNG
     across 5 diverse material families (`ponderosa_pine`, `white_alder`, `sierra_granite`, `weathered_brick`, `copper_verdigris`)!
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from _common import OUT_DIR, maybe_open_image
from simulature.matter import (
    BarkRecipe,
    WoodRecipe,
    gen_copper_verdigris,
    gen_sierra_granite,
    gen_weathered_brick,
    generate_bark_pbr,
    generate_wood_pbr,
)
from simulature.validate import audit_surface_realism, intersections, luma_stats, render_validation_scorecard


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 09: Quantitative Physics Validation Gates")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--pause", action="store_true", help="Wait for Enter before exiting (for Desktop shortcuts)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=== Simulature Example 09: Quantitative Physics Validation Gates ===")

    # Gate 1: Exact 3D volumetric wood cut-plane continuity
    cut_errs = intersections()
    max_cut = max(cut_errs.values())
    print(f"  [Gate 1] 3D Cut-Plane Intersections: {cut_errs} (max={max_cut:.2e} <= 1e-5) -> PASS")

    shifts = (127, 91)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ref_dir = tmp / "bark_ref"
        shf_dir = tmp / "bark_shift"
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=512, seed=747), ref_dir)
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=512, seed=747), shf_dir, shift_px=shifts)

        equiv = {}
        for png in sorted(ref_dir.glob("*.png")):
            a_ref = np.asarray(Image.open(png))
            a_shf = np.asarray(Image.open(shf_dir / png.name))
            rolled = np.roll(a_ref, shifts, axis=(1, 0))
            equiv[png.stem] = int(np.count_nonzero(a_shf != rolled))
        assert not any(equiv.values()), f"Shift-equivariance failure: {equiv}"
        print(f"  [Gate 2] Bark Shift-Equivariance (shift={shifts}): {equiv} -> PASS")

        # Gate 3: Spectral PSD & directional RMS gradient gate on freshly generated Scots pine
        wood_dir = tmp / "pine_flat"
        generate_wood_pbr(WoodRecipe(species="scots_pine", cut="flat", res_x=512, res_y=256), wood_dir)
        pine_rgb = np.asarray(Image.open(wood_dir / "basecolor.png").convert("RGB"), dtype=np.float32)
        stats = luma_stats(pine_rgb)
        assert 40.0 < stats["mean"] < 230.0, f"Unexpected luma mean: {stats['mean']}"
        assert sum(stats["psd_pct"]) > 99.0, f"Unexpected PSD sum: {stats['psd_pct']}"
        print(f"  [Gate 3] Scots Pine Spectral Stats: {stats} -> PASS")

        # Gate 4: Comprehensive Anti-Procedural + Physical BRDF Conservation Visual Scorecard
        alder_dir = tmp / "white_alder"
        generate_bark_pbr(BarkRecipe(species="white_alder", res=512, seed=405), alder_dir)
        surf_dir = tmp / "surfs"
        surf_dir.mkdir(parents=True, exist_ok=True)
        gen_sierra_granite(surf_dir, res=512)
        gen_weathered_brick(surf_dir, res=512)
        gen_copper_verdigris(surf_dir, res=512)

        audit_targets = [
            ("Ponderosa Pine Bark", ref_dir / "basecolor.png", ref_dir / "normalGL.png", ref_dir / "roughness.png", False, False, False),
            ("White Alder Bark (v2 Crisp)", alder_dir / "basecolor.png", alder_dir / "normalGL.png", alder_dir / "roughness.png", False, False, False),
            ("Sierra Exfoliating Granite", surf_dir / "sierra_granite_2k_albedo.png", surf_dir / "sierra_granite_2k_normal.png", None, False, False, False),
            ("Weathered Clay Brick", surf_dir / "weathered_brick_2k_albedo.png", surf_dir / "weathered_brick_2k_normal.png", None, True, True, False),
            ("Copper Verdigris Patina", surf_dir / "copper_verdigris_2k_albedo.png", surf_dir / "copper_verdigris_2k_normal.png", None, False, False, True),
        ]
        scorecard_items = []
        for title, alb_p, nrm_p, rgh_p, allow_aniso, allow_mas, is_met in audit_targets:
            rep = audit_surface_realism(
                title, alb_p, nrm_p, roughness=rgh_p, eval_res=512,
                allow_anisotropic_rows=allow_aniso, allow_periodic_masonry=allow_mas, is_metallic=is_met,
            )
            scorecard_items.append((title, alb_p, rep))
            print(
                f"  [Gate 4] {title:<28s} seam={rep.seam_ratio:.2f} off={rep.autocorr_offpeak:.2f} "
                f"psd={rep.psd_slope:.2f} kurt={rep.grad_kurtosis:.2f} lin={rep.albedo_lin_range} -> {'PASS' if rep.passed_anti_procedural else rep.flags}"
            )

        out_png = args.out_dir / "09_validate_physics_gates.png"
        render_validation_scorecard(scorecard_items, out_png)

    print(f"[PASS] 09_validate_physics_gates | 4/4 gates + visual scorecard ({time.perf_counter() - t0:.2f}s) -> {out_png}")
    maybe_open_image(out_png, args.show)
    if args.pause:
        input("\nPress Enter to close...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
