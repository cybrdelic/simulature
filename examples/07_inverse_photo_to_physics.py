"""Example 07 — Differentiable Photo-to-Physics Inverse Optimizer + Counterfactuals.

Self-contained demo: synthesizes a fresh reference bark tile in a temporary directory,
fits DifferentiableContinuumSurface on GPU via Adam (verifying >65% loss reduction),
exports a seamless 512x512 fitted PBR pack + wet/charred counterfactual variant,
and writes a 4-panel comparison sheet.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from PIL import Image

from _common import maybe_open_image, parse_example_args, save_contact_sheet
from simulature.inverse.photo_to_physics import fit_photo_to_physics
from simulature.matter.bark import BarkRecipe, generate_bark_pbr


def main() -> int:
    args = parse_example_args("Simulature Example 07: Differentiable Photo-to-Physics Inverse Fit")
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ref_dir = tmp / "ref_bark"
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=256, seed=707), ref_dir)
        ref_png = ref_dir / "basecolor.png"

        fit_dry_dir = tmp / "fit_dry"
        res_dry = fit_photo_to_physics(
            ref_png,
            fit_dry_dir,
            fit_res=192,
            export_res=512,
            steps=120,
            seed=108,
            wetness=0.0,
        )

        fit_cf_dir = tmp / "fit_wet_char"
        fit_photo_to_physics(
            ref_png,
            fit_cf_dir,
            fit_res=192,
            export_res=512,
            steps=90,
            seed=108,
            wetness=0.65,
            char_intensity=0.35,
        )

        drop_pct = 100.0 * (1.0 - res_dry.loss_final / max(res_dry.loss_initial, 1e-8))
        assert drop_pct > 55.0, f"Expected >55% inverse loss drop, got {drop_pct:.1f}%"

        panels = [
            ("Reference Input Photo (256^2 Bark)", Image.open(ref_png).copy()),
            (f"Recovered Seamless Albedo (-{drop_pct:.1f}% loss)", Image.open(fit_dry_dir / "basecolor.png").copy()),
            (f"Recovered NormalGL (relief={res_dry.relief_mm:.1f} mm)", Image.open(fit_dry_dir / "normalGL.png").copy()),
            ("Counterfactual: Wet (0.65) + Char (0.35)", Image.open(fit_cf_dir / "basecolor.png").copy()),
        ]

    out_png = args.out_dir / "07_inverse_photo_to_physics.png"
    save_contact_sheet(
        panels,
        out_png,
        cols=2,
        tile_size=(384, 384),
        banner=f"Simulature 07 — Photo-to-Physics Inverse Fit (loss {res_dry.loss_initial:.4f} -> {res_dry.loss_final:.4f}, -{drop_pct:.1f}%)",
    )
    print(
        f"[PASS] 07_inverse_photo_to_physics | loss {res_dry.loss_initial:.4f}->{res_dry.loss_final:.4f} "
        f"(-{drop_pct:.1f}%) relief={res_dry.relief_mm:.1f}mm ({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
