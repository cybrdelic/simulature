"""Example 02 — simulature.matter.architectural: Seamless GPU Architectural & Terrain PBR Packs."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from PIL import Image

from simulature.matter import (
    gen_asphalt_weathered,
    gen_cast_iron,
    gen_coastal_sand,
    gen_concrete_broom,
    gen_roof_gravel,
    gen_stucco_california,
)
from _common import maybe_open_image, parse_example_args, save_contact_sheet


def main() -> None:
    args = parse_example_args(__doc__)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="sim_ex02_") as td:
        tmp = Path(td)
        gen_asphalt_weathered(tmp, res=512)
        gen_concrete_broom(tmp, res=512)
        gen_stucco_california(tmp, res=512)
        gen_roof_gravel(tmp, res=512)
        gen_cast_iron(tmp, res=512)
        gen_coastal_sand(tmp, res=512)

        stems = [
            ("Asphalt Weathered", "asphalt_weathered_2k"),
            ("Concrete Broom", "concrete_broom_2k"),
            ("California Stucco", "stucco_2k"),
            ("Roof Gravel Ballast", "roof_gravel_2k"),
            ("Foundry Cast Iron", "cast_iron_2k"),
            ("Pacific Coastal Sand", "coastal_sand_2k"),
        ]
        panels = []
        for label, stem in stems:
            for suf in ("_albedo.png", "_normal.png", "_mr.png"):
                assert (tmp / f"{stem}{suf}").is_file(), f"Missing {stem}{suf}"
            panels.append((label, Image.open(tmp / f"{stem}_albedo.png").copy()))

    out_png = args.out_dir / "02_matter_architectural.png"
    save_contact_sheet(
        panels,
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=f"Simulature.matter.architectural — 6 Seamless GPU PBR Packs ({time.perf_counter()-t0:.2f}s)",
    )
    print(f"[PASS 02] simulature.matter.architectural: 6 PBR triplets verified in {time.perf_counter()-t0:.2f}s -> {out_png}")
    maybe_open_image(out_png, args.show)


if __name__ == "__main__":
    main()
