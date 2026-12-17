"""Assemble crisp 3x3 CinemaScope 9-Angle Ecological Forest Portfolio Sheet (Python 3.12 + PIL)."""
from __future__ import annotations

import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
OUT_DIR = ROOT / "out" / "simulature_v10_micro" / "forest_gallery_v17"
QA_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\3995dd2c-3925-4cb1-9b93-0be63586c48a\qa_proofs")

SHOTS = [
    ("forest_01_outside_meadow_wide", "01  OUTSIDE WIDE  |  Yosemite Meadow, Backlit Stand & Morning Mist"),
    ("forest_02_mid_east_mother_tree", "02  MID-DISTANCE EAST  |  Sunlit 28m Mother Tree & Golden Mist Shafts"),
    ("forest_03_mid_west_backlit_glade", "03  MID-DISTANCE WEST  |  Golden Rim-Lit Canopy, Snags & God Rays"),
    ("forest_04_inside_cathedral_floor", "04  INSIDE FOREST (GOD RAYS)  |  Crepuscular Sunbeams, Ferns & CMN Saplings"),
    ("forest_05_inside_deep_grove", "05  DEEP INSIDE GROVE  |  Volumetric Mie Light Shafts Slicing Through Trunks"),
    ("forest_06_inside_looking_up", "06  CROWN SHYNESS (LOOKING UP)  |  Interlocking Serpentine Sky Rivers & Rays"),
    ("forest_07_close_trunk_roots", "07  CLOSE DISTANCE (TRUNK & ROOTS)  |  Jigsaw-Flake Bark, Root Flare & Mist"),
    ("forest_08_close_cones_macro", "08  CLOSE MACRO (CANOPY)  |  88-Scale Woody Pine Cones, Scaly Twigs & Needles"),
    ("forest_09_elevated_canopy_overlook", "09  ELEVATED CROWN SHYNESS  |  Canopy Mosaic, Shyness Channels & Golden Mist"),
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in (
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    tw, th = 960, 408
    pad, gap, hdr = 28, 18, 94
    W = 2 * pad + 3 * tw + 2 * gap
    H = hdr + 3 * (th + 34) + 2 * gap + pad
    canvas = Image.new("RGB", (W, H), (14, 15, 18))
    dr = ImageDraw.Draw(canvas)

    dr.rectangle([0, 0, W, hdr - 6], fill=(20, 22, 27))
    dr.text((pad, 14), "SIMULATURE v17 — 180-YR ECOLOGICAL FOREST: CROWN SHYNESS, VOLUMETRIC GOD RAYS & CMN", fill=(242, 244, 248), font=load_font(34, True))
    dr.text((pad, 56), "253 emergent trees  |  722 mycorrhizal CMN links  |  Biophysical Crown Shyness  |  Mie g=0.80 God Rays  |  3,800-flake Jigsaw Bark", fill=(172, 184, 202), font=load_font(18, False))

    f_c = load_font(16, True)
    for idx, (slug, label) in enumerate(SHOTS):
        r, c = idx // 3, idx % 3
        x0 = pad + c * (tw + gap)
        y0 = hdr + r * (th + 34 + gap)
        dr.rounded_rectangle([x0 - 2, y0 - 2, x0 + tw + 2, y0 + th + 30], radius=6, fill=(22, 24, 30), outline=(52, 58, 70), width=1)
        im = Image.open(OUT_DIR / f"{slug}.png").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0))
        dr.text((x0 + 10, y0 + th + 6), label, fill=(224, 232, 244), font=f_c)

    out_sheet = ROOT / "out" / "simulature_v10_micro" / "SIMULATURE_V17_FOREST_9ANGLES_PORTFOLIO.png"
    canvas.save(out_sheet, compress_level=3)
    shutil.copy2(out_sheet, QA_DIR / "v17_forest_9angles_portfolio.png")
    print(f"Saved: {out_sheet}")


if __name__ == "__main__":
    main()
