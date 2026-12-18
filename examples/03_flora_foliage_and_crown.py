"""Example 03 — simulature.flora: Botanical Foliage Atlases, Shoot Geometry & Crown LAI."""
from __future__ import annotations

import io
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.flora import (
    SPECIES_CROWN_SPECS,
    build_botanical_bough_prototypes,
    compute_crown_lai,
    make_botanical_foliage_atlases,
)
from _common import maybe_open_image, parse_example_args, save_contact_sheet


class _MeshCounter:
    def __init__(self) -> None:
        self.tris = 0

    def add_chunk(self, P, N, U, I, C) -> None:
        self.tris += len(I) // 3


def main() -> None:
    args = parse_example_args(__doc__)
    t0 = time.perf_counter()

    def sim_to_yup(pts):
        return np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=-1).astype(np.float32)

    def smooth_nrm(P, I):
        N = np.zeros_like(P, dtype=np.float32)
        N[:, 1] = 1.0
        return N

    tri_counts = {}
    for density in (0.80, 1.00, 1.25):
        p = [_MeshCounter() for _ in range(6)]
        c = [_MeshCounter() for _ in range(3)]
        o = [_MeshCounter() for _ in range(3)]
        a = [_MeshCounter() for _ in range(3)]
        build_botanical_bough_prototypes(p, c, o, a, sim_to_yup, smooth_nrm, crown_density=density)
        tri_counts[density] = sum(m.tris for m in p)
    assert tri_counts[0.80] < tri_counts[1.00] < tri_counts[1.25], tri_counts

    lai = {sp: compute_crown_lai(sp, bough_count=165, crown_radius_m=4.8) for sp in SPECIES_CROWN_SPECS}
    assert 1.5 < lai["ponderosa_pine"]["lai"] < 8.0

    cache_dir = args.out_dir / "_flora_cache"
    atlases = make_botanical_foliage_atlases(cache_dir=cache_dir)
    panels = []
    for sp in ("pine", "cedar", "oak", "alder"):
        alb_b, nrm_b = atlases[sp]
        alb_im = Image.open(io.BytesIO(alb_b)).convert("RGBA")
        bg = Image.new("RGB", alb_im.size, (26, 32, 40))
        bg.paste(alb_im, mask=alb_im.split()[3])
        panels.append((f"{sp.title()} Foliage Albedo", bg))
        panels.append((f"{sp.title()} Foliage Normal", Image.open(io.BytesIO(nrm_b)).convert("RGB")))

    out_png = args.out_dir / "03_flora_foliage_and_crown.png"
    save_contact_sheet(
        panels,
        out_png,
        cols=4,
        tile_size=(320, 320),
        banner=(
            f"Simulature.flora — Ponderosa Shoots 0.8x={tri_counts[0.80]} / 1.0x={tri_counts[1.00]} / "
            f"1.25x={tri_counts[1.25]} tris | LAI={lai['ponderosa_pine']['lai']:.2f}"
        ),
    )
    print(
        f"[PASS 03] simulature.flora: monotonic crown_density {tri_counts}, "
        f"LAI={lai['ponderosa_pine']['lai']:.2f} ({time.perf_counter()-t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)


if __name__ == "__main__":
    main()
