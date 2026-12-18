"""Shared helpers for Simulature standalone module examples."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

EXAMPLES_DIR = Path(__file__).resolve().parent
OUT_DIR = EXAMPLES_DIR / "out"


def parse_example_args(desc: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--show", action="store_true", help="Open the output image after generation")
    return ap.parse_args()


def to_rgb_u8(arr: np.ndarray, *, linear: bool = False) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=-1)
    if linear:
        x = np.power(np.clip(x, 0.0, 1.0), 1.0 / 2.2)
    return (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def colormap_viridis(val: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Dependency-free perceptually uniform viridis-like colormap -> uint8 RGB."""
    x = np.asarray(val, dtype=np.float32)
    lo = float(np.nanmin(x)) if vmin is None else float(vmin)
    hi = float(np.nanmax(x)) if vmax is None else float(vmax)
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    stops = np.array(
        [
            [68, 1, 84],
            [59, 82, 139],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        dtype=np.float32,
    )
    pos = t * (len(stops) - 1)
    idx = np.clip(np.floor(pos).astype(np.int32), 0, len(stops) - 2)
    frac = (pos - idx)[..., None]
    rgb = stops[idx] * (1.0 - frac) + stops[idx + 1] * frac
    return np.clip(rgb, 0.0, 255.0).round().astype(np.uint8)


def save_contact_sheet(
    panels: list[tuple[str, Image.Image | np.ndarray]],
    out_path: Path,
    *,
    cols: int = 3,
    tile_size: tuple[int, int] = (384, 384),
    banner: str | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = tile_size
    pad = 12
    lbl_h = 26
    top_h = 34 if banner else 0
    rows = (len(panels) + cols - 1) // cols
    W = pad + cols * (tw + pad)
    H = top_h + pad + rows * (th + lbl_h + pad)
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    if banner:
        clean_banner = banner.replace("\u2014", "-").replace("\u2013", "-")
        draw.text((pad, 9), clean_banner, fill=(235, 240, 246))

    for i, (label, img_in) in enumerate(panels):
        r, c = divmod(i, cols)
        x0 = pad + c * (tw + pad)
        y0 = top_h + pad + r * (th + lbl_h + pad)
        im = img_in if isinstance(img_in, Image.Image) else Image.fromarray(img_in, mode="RGB")
        im = im.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + lbl_h))
        draw.rectangle([x0, y0, x0 + tw, y0 + lbl_h - 2], fill=(30, 34, 42))
        draw.text((x0 + 8, y0 + 5), label.replace("\u2014", "-").replace("\u2013", "-"), fill=(225, 232, 240))

    canvas.save(out_path)
    return out_path


def maybe_open_image(path: Path, show: bool) -> None:
    if not show or not path.is_file():
        return
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])
