"""Run SamG 4x3 Grid Tile-Diff, 1:1 Pixel Crops, Terrain-Seam & Ecological Clustering QA on Biome #2 Red-Rock Canyon."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulature.biomes.redrock.canyon_solver import solve_redrock_canyon_world
from simulature.qa.spatial_audit import (
    analyze_terrain_sharp_edges,
    compare_render_vs_reference_tiles,
)

BRAIN_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\a3b5d679-32ed-404d-8182-3ee876ee1ce7")
OUT_DIR = Path("out/biome2_redrock_canyon")


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _export_grid_and_crops(render_png: Path, tiles_dir: Path, grid_out: Path, brain_dir: Path) -> None:
    im = Image.open(render_png).convert("RGB")
    W, H = im.size
    cols, rows = 4, 3
    tw, th = W // cols, H // rows
    tiles_dir.mkdir(parents=True, exist_ok=True)
    ann = im.copy()
    dr = ImageDraw.Draw(ann)
    font = _load_font(22, bold=True)
    row_labels = "ABC"
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * tw, r * th
            x1 = (c + 1) * tw if c < cols - 1 else W
            y1 = (r + 1) * th if r < rows - 1 else H
            tid = f"{row_labels[r]}{c + 1}"
            im.crop((x0, y0, x1, y1)).save(tiles_dir / f"{tid}.png")
            dr.rectangle([x0 + 1, y0 + 1, x1 - 2, y1 - 2], outline=(255, 224, 96), width=2)
            dr.rectangle([x0 + 6, y0 + 6, x0 + 58, y0 + 38], fill=(16, 18, 22))
            dr.text((x0 + 12, y0 + 8), tid, fill=(255, 232, 128), font=font)
    ann.save(grid_out)

    # Dedicated 1:1 native pixel crops of the 4 critical visual regions
    crops = {
        "biome2_crop_mesa_a3.png": (int(W * 0.40), int(H * 0.04), int(W * 0.76), int(H * 0.46)),
        "biome2_crop_juniper_a1b1.png": (int(W * 0.04), int(H * 0.14), int(W * 0.42), int(H * 0.66)),
        "biome2_crop_cliff_b4.png": (int(W * 0.60), int(H * 0.18), int(W * 0.99), int(H * 0.72)),
        "biome2_crop_water_cobbles_c2c3.png": (int(W * 0.16), int(H * 0.54), int(W * 0.76), int(H * 0.99)),
    }
    for fname, box in crops.items():
        im.crop(box).save(brain_dir / fname)


def _clark_evans(items: list[dict], max_r: float = 24.0) -> float:
    pts = np.array([[float(it["x"]), float(it["z"])] for it in items if math.hypot(float(it["x"]), float(it["z"])) < max_r], dtype=np.float32)
    n = len(pts)
    if n < 6:
        return 1.0
    dmat = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(dmat, 1e9)
    r_obs = float(dmat.min(axis=1).mean())
    r_exp = 0.5 / math.sqrt(n / (math.pi * max_r * max_r))
    return round(r_obs / max(r_exp, 1e-5), 3)


def _fft_tiling_ratio(render_png: Path) -> float:
    gray = np.asarray(Image.open(render_png).convert("L"), dtype=np.float32) / 255.0
    crop = gray[gray.shape[0] // 2:, :]
    win = np.outer(np.hanning(crop.shape[0]), np.hanning(crop.shape[1])).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2((crop - crop.mean()) * win)))
    cy, cx = mag.shape[0] // 2, mag.shape[1] // 2
    yy, xx = np.ogrid[:mag.shape[0], :mag.shape[1]]
    r = np.hypot(xx - cx, yy - cy)
    band = mag[(r >= 14) & (r <= 90)]
    return round(float(np.percentile(band, 99.9) / max(float(np.median(band)), 1e-5)), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", type=Path, default=BRAIN_DIR / "biome2_redrock_hero.png")
    ap.add_argument("--reference", type=Path, default=BRAIN_DIR / "biome2_photo_oracle.png")
    ap.add_argument("--tile-diff-out", type=Path, default=BRAIN_DIR / "biome2_samg_tile_diff_1080.png")
    ap.add_argument("--grid-out", type=Path, default=BRAIN_DIR / "biome2_hero1080_grid.png")
    ap.add_argument("--tiles-dir", type=Path, default=BRAIN_DIR / "scratch" / "biome2_tiles_1080")
    ap.add_argument("--json-out", type=Path, default=OUT_DIR / "biome2_samg_audit.json")
    args = ap.parse_args()

    state = solve_redrock_canyon_world(seed=202)
    edges = analyze_terrain_sharp_edges(state)
    _export_grid_and_crops(args.render, args.tiles_dir, args.grid_out, BRAIN_DIR)

    tile_diff = None
    if args.reference.exists():
        tile_diff = compare_render_vs_reference_tiles(
            args.render, args.reference, args.tile_diff_out,
            title="Simulature v2 Biome #2 Red-Rock Canyon — SamG 4x3 Tile-Diff Audit (1080p AgX)",
        )

    report = {
        "terrain_edges": {
            "valley": {k: v for k, v in edges["valley"].items() if not k.startswith("_")},
            "horizon": {k: v for k, v in edges["horizon"].items() if not k.startswith("_")},
            "valley_horizon_seam_median_m": edges["valley_horizon_seam_median_m"],
            "valley_horizon_seam_max_m": edges["valley_horizon_seam_max_m"],
        },
        "clustering": {
            "clark_evans_R_junipers": _clark_evans(state.junipers, 36.0),
            "clark_evans_R_sagebrush": _clark_evans(state.sagebrush, 28.0),
            "clark_evans_R_reeds": _clark_evans(state.reeds, 20.0),
            "clark_evans_R_cobbles": _clark_evans(state.cobbles, 18.0),
            "fft_tiling_peak_ratio": _fft_tiling_ratio(args.render),
        },
        "tile_diff": tile_diff,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
