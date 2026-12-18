"""Example 01 — simulature.matter: Volumetric Wood & 5 Native Multi-Species Continuum Barks."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from PIL import Image

from simulature.matter import BarkRecipe, WoodRecipe, generate_bark_suite, generate_wood_pbr
from _common import maybe_open_image, parse_example_args, save_contact_sheet


def main() -> None:
    args = parse_example_args(__doc__)
    t0 = time.perf_counter()
    species = ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder", "california_fan_palm")

    with tempfile.TemporaryDirectory(prefix="sim_ex01_") as td:
        tmp = Path(td)
        panels: list[tuple[str, Image.Image]] = []

        # 3 volumetric sawn woods from 3D continuum trunk anatomy
        for sp, cut in (("scots_pine", "flat"), ("white_oak", "quarter"), ("black_walnut", "flat")):
            wdir = tmp / f"{sp}_{cut}"
            generate_wood_pbr(
                WoodRecipe(species=sp, cut=cut, res_x=512, res_y=256, age_years=175, seed=747),
                wdir,
            )
            assert (wdir / "basecolor.png").is_file() and (wdir / "anisotropy.png").is_file()
            panels.append((f"Wood: {sp} ({cut})", Image.open(wdir / "basecolor.png").copy()))

        # All 5 native continuum fracture bark species + macro_disp16
        bark_root = tmp / "barks"
        summary = generate_bark_suite(bark_root, species=species, res=512, seed=404, export_macro_disp=True, export_mechanics=False)
        for sp in species:
            sp_dir = bark_root / sp
            assert (sp_dir / "basecolor.png").is_file() and (sp_dir / "macro_disp16.png").is_file()
            panels.append((f"Bark: {sp}", Image.open(sp_dir / "basecolor.png").copy()))

        # Plus Ponderosa normalGL map to prove tangent-space normal detail
        panels.append(("NormalGL: ponderosa_pine", Image.open(bark_root / "ponderosa_pine" / "normalGL.png").copy()))

    out_png = args.out_dir / "01_matter_wood_and_bark.png"
    save_contact_sheet(
        panels,
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=f"Simulature.matter — 3 Woods + 5 Native Continuum Barks ({time.perf_counter()-t0:.2f}s)",
    )
    print(f"[PASS 01] simulature.matter: 3 woods + 5 barks synthesized in {time.perf_counter()-t0:.2f}s -> {out_png}")
    maybe_open_image(out_png, args.show)


if __name__ == "__main__":
    main()
