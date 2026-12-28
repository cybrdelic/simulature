"""Export & Cycles-OptiX Render True Emergent Growth Progression (Year 15 -> 40 -> 75 -> 110)
AND 3-Tree Shared 3D Beer-Lambert Light Competition!

Produces:
  qa/specimen_01_growth_and_competition_cycles.png
    Top Row:    Same open-grown Pinus ponderosa at Year 15 -> 40 -> 75 -> 110 (matched scale!)
    Bottom Row: 3-Tree Shared Light Competition at Year 40 (shaded), Year 110 (shaded), Year 110 (clay)
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulature.flora.emergent_growth import PONDEROSA_GENOME, simulate_forest_growth
from simulature.flora.specimen_pine import (
    SUN_ELEV_DEG,
    SUN_ROT_DEG,
    export_stand_bundle,
)

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
RENDER_SCRIPT = Path(__file__).resolve().parent / "render_specimen_pine_cycles.py"


def _run_blender_shots(bundle_dir: Path, only_shots: list[str], samples: int = 64) -> None:
    cmd = [
        str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(RENDER_SCRIPT), "--",
        "--specimen-dir", str(bundle_dir.resolve()),
        "--samples", str(samples),
        "--only", *only_shots,
    ]
    print(f"[Cycles OptiX] Rendering {bundle_dir.name} shots={only_shots} ({samples} spp)...", flush=True)
    subprocess.run(cmd, check=True)


def _crop_resize(im: Image.Image, tw: int, th: int) -> Image.Image:
    src_ar = im.width / float(im.height)
    dst_ar = tw / float(th)
    if src_ar > dst_ar:
        nw = int(round(im.height * dst_ar))
        left = (im.width - nw) // 2
        im = im.crop((left, 0, left + nw, im.height))
    else:
        nh = int(round(im.width / dst_ar))
        top = (im.height - nh) // 2
        im = im.crop((0, top, im.width, top + nh))
    return im.resize((tw, th), Image.Resampling.LANCZOS)


def compose_growth_and_competition_sheet(
    specimen_dir: Path,
    growth_dir: Path,
    out_sheet: Path,
    growth_stats: dict[int, dict],
    comp_stats_110: list[dict],
) -> Path:
    bg = (22, 24, 28)
    fg = (232, 234, 238)
    sub = (165, 172, 182)
    accent = (212, 165, 98)

    def _font(sz: int):
        for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, sz)
            except OSError:
                continue
        return ImageFont.load_default()

    f_title = _font(26)
    f_sub = _font(15)
    f_cap = _font(16)

    pad = 22
    hdr_h = 74
    # Top row: 4 portrait growth panels (540 x 675 each) -> total width 2270 px
    top_w, top_h = 540, 675
    W = pad * 5 + top_w * 4
    # Bottom row: 3 wide competition panels filling the exact same width W!
    bot_w = (W - pad * 4) // 3
    bot_h = 680
    H = hdr_h + (top_h + 36) + pad + (bot_h + 36) + pad + 28
    canvas = Image.new("RGB", (W, H), bg)
    dr = ImageDraw.Draw(canvas)

    dr.text(
        (pad, 18),
        "Pinus ponderosa  /  Emergent 110-yr Growth & Multi-Tree Shared 3D Light Competition",
        fill=fg, font=f_title,
    )
    right_lbl = "CYCLES OPTIX  ·  17-RAY BEER-LAMBERT LIGHT FIELD  ·  ZERO CROWN TEMPLATES"
    bbox_r = dr.textbbox((0, 0), right_lbl, font=f_sub)
    dr.text((W - pad - (bbox_r[2] - bbox_r[0]), 24), right_lbl, fill=accent, font=f_sub)
    dr.line([(pad, hdr_h - 10), (W - pad, hdr_h - 10)], fill=(54, 58, 66), width=1)

    # Top row: Year 15 -> 40 -> 75 -> 110 (matched camera scale!)
    y_top = hdr_h
    stage_panels = [
        (15, growth_dir / "yr15" / "raw" / "05_full_tree_shaded.png"),
        (40, growth_dir / "yr40" / "raw" / "05_full_tree_shaded.png"),
        (75, growth_dir / "yr75" / "raw" / "05_full_tree_shaded.png"),
        (110, specimen_dir / "raw" / "05_full_tree_shaded.png"),
    ]
    for ci, (yr, img_p) in enumerate(stage_panels):
        x0 = pad + ci * (top_w + pad)
        st = growth_stats[yr]
        cap = f"Year {yr}  /  H={st['height_m']:.1f} m  DBH={st['dbh_m']*100:.0f} cm  ({st['dead_stubs']} dead stubs)"
        dr.text((x0, y_top), cap, fill=fg, font=f_cap)
        if img_p.is_file():
            im = _crop_resize(Image.open(img_p).convert("RGB"), top_w, top_h)
            canvas.paste(im, (x0, y_top + 28))

    # Bottom row: 3-Tree Shared Light Competition (Year 40 shaded, Year 110 shaded, Year 110 clay)
    y_bot = y_top + top_h + 36 + pad
    t0, t1, t2 = comp_stats_110[0], comp_stats_110[1], comp_stats_110[2]
    bot_panels = [
        (
            "3-Tree Competition · Year 40  (canopies touch + 15-yr understory sapling)",
            growth_dir / "comp_yr40" / "raw" / "05_full_tree_shaded.png",
        ),
        (
            f"3-Tree Competition · Year 110  (asym {t0['asym']:.1f}x / {t1['asym']:.1f}x · suppressed mid H={t2['height_m']:.1f}m)",
            growth_dir / "comp_yr110" / "raw" / "05_full_tree_shaded.png",
        ),
        (
            f"3-Tree Competition · Year 110 Clay  (DBH {t0['dbh_m']*100:.0f} / {t2['dbh_m']*100:.0f} / {t1['dbh_m']*100:.0f} cm + lean)",
            growth_dir / "comp_yr110" / "raw" / "06_full_tree_clay.png",
        ),
    ]
    for ci, (cap, img_p) in enumerate(bot_panels):
        x0 = pad + ci * (bot_w + pad)
        dr.text((x0, y_bot), cap, fill=fg, font=f_cap)
        if img_p.is_file():
            im = _crop_resize(Image.open(img_p).convert("RGB"), bot_w, bot_h)
            canvas.paste(im, (x0, y_bot + 28))

    foot = (
        "All 7 panels grown year-by-year from Year-0 seedlings with identical PONDEROSA_GENOME · "
        "Extended Borchert-Honda vascular allocation · Annual cambial rings · Progressive 5-yr Euler-Bernoulli creep · "
        "Real PROSPECT-D dataSpec_PDB 3-needle fascicles & displaced jigsaw cork bark"
    )
    dr.text((pad, H - 24), foot, fill=sub, font=f_sub)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_sheet, format="PNG")
    print(f"[Growth & Competition Sheet] Saved {out_sheet} ({W}x{H})", flush=True)
    return out_sheet


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Track 3B Cycles growth progression & 3-tree light competition proof.")
    ap.add_argument("--specimen-dir", type=Path, default=Path("qa/specimen_01_pine"))
    ap.add_argument("--growth-dir", type=Path, default=Path("qa/specimen_01_growth"))
    ap.add_argument("--out-sheet", type=Path, default=Path("qa/specimen_01_growth_and_competition_cycles.png"))
    ap.add_argument("--seed", type=int, default=747)
    ap.add_argument("--samples", type=int, default=64)
    args = ap.parse_args()

    t_all = time.perf_counter()
    spec_dir = args.specimen_dir.resolve()
    spec_meta = json.loads((spec_dir / "metadata.json").read_text(encoding="utf-8"))
    matched_cam = spec_meta["cameras"]["full_tree"]

    # 1. Simulate open-grown tree (Years 15, 40, 75, 110) using the exact same seed as Specimen 1!
    snaps_single = simulate_forest_growth(
        [{"origin_xz": (0.0, 0.0), "genome": PONDEROSA_GENOME, "seed": args.seed, "plant_year": 0}],
        years=110, snapshot_years=(15, 40, 75, 110),
    )
    growth_stats: dict[int, dict] = {}
    for yr in (15, 40, 75, 110):
        s = snaps_single[yr][0]
        growth_stats[yr] = {
            "height_m": float(s["height_m"]),
            "dbh_m": float(s["dbh_m"]),
            "dead_stubs": int(s["dead_stub_count"]),
        }

    # Export & render Years 15, 40, 75 at the EXACT matched Year-110 full_tree camera! (Year 110 already rendered!)
    for yr, vox_m, lit_s in ((15, 0.015, 0.12), (40, 0.018, 0.45), (75, 0.019, 0.80)):
        b_dir = args.growth_dir / f"yr{yr}"
        cams = {
            "macro_shoot": matched_cam,
            "crotch": matched_cam,
            "canopy_up": matched_cam,
            "full_tree": matched_cam,
        }
        export_stand_bundle(
            [snaps_single[yr][0]],
            b_dir,
            shared_assets_dir=spec_dir,
            seed=args.seed,
            voxel_m=vox_m,
            litter_scale_per_tree=lit_s,
            cameras_override=cams,
            sun_elevation_deg=SUN_ELEV_DEG,
            sun_rotation_deg=SUN_ROT_DEG,
        )
        gc.collect()
        _run_blender_shots(b_dir, ["05"], samples=args.samples)

    # 2. Simulate 3-Tree Shared 3D Light Competition Stand (2 co-dominants at x=-2,+2 + understory at (0, 1.3) planted Yr 25!)
    snaps_comp = simulate_forest_growth(
        [
            {"origin_xz": (-2.0, 0.0), "genome": PONDEROSA_GENOME, "seed": args.seed, "plant_year": 0},
            {"origin_xz": (+2.0, 0.0), "genome": PONDEROSA_GENOME, "seed": args.seed + 172, "plant_year": 0},
            {"origin_xz": (0.0, 1.3),  "genome": PONDEROSA_GENOME, "seed": args.seed - 244, "plant_year": 25},
        ],
        years=110, snapshot_years=(40, 110),
    )

    # Measure real crown asymmetry on Year-110 competing stand
    comp_stats_110 = []
    for ti, s in enumerate(snaps_comp[110]):
        pos, live, ox = s["pos"], s["live_mask"], float(s["origin"][0])
        lp = pos[live]
        dx = lp[:, 0] - ox
        if ti == 0:
            out_r = float(np.abs(dx[dx < 0]).max()) if (dx < 0).any() else 0.0
            in_r = float(dx[dx > 0].max()) if (dx > 0).any() else 0.1
        elif ti == 1:
            out_r = float(dx[dx > 0].max()) if (dx > 0).any() else 0.0
            in_r = float(np.abs(dx[dx < 0]).max()) if (dx < 0).any() else 0.1
        else:
            out_r = float(np.abs(dx).max()) if len(dx) else 0.0
            in_r = 0.1
        comp_stats_110.append({
            "height_m": float(s["height_m"]),
            "dbh_m": float(s["dbh_m"]),
            "asym": out_r / max(in_r, 0.1),
            "dead_stubs": int(s["dead_stub_count"]),
        })

    # Front-facing camera along -Z looking directly through the crown-shyness gap between Tree 0 (-X) and Tree 1 (+X)!
    # Distance 42 m at 36 mm cleanly frames the full 16 m double-crown width & 24.6 m height even after square panel framing!
    comp_cam = {
        "eye": [0.0, 2.5, 42.0],
        "target": [0.0, 12.2, 0.0],
        "lens_mm": 36.0,
    }
    comp_cams = {
        "macro_shoot": comp_cam,
        "crotch": comp_cam,
        "canopy_up": comp_cam,
        "full_tree": comp_cam,
    }

    for yr, shots_req, lit_s in ((40, ["05"], 0.25), (110, ["05", "06"], 0.45)):
        b_dir = args.growth_dir / f"comp_yr{yr}"
        export_stand_bundle(
            snaps_comp[yr],
            b_dir,
            shared_assets_dir=spec_dir,
            seed=args.seed,
            voxel_m=0.024,
            seam_away_xz=(0.0, -1.0),  # hide trunk UV seams strictly on the back (-Z) away from front (+Z) camera!
            litter_scale_per_tree=lit_s,
            cameras_override=comp_cams,
            sun_elevation_deg=36.0,
            sun_rotation_deg=132.0,
        )
        gc.collect()
        _run_blender_shots(b_dir, shots_req, samples=args.samples)

    compose_growth_and_competition_sheet(spec_dir, args.growth_dir, args.out_sheet, growth_stats, comp_stats_110)
    print(f"[All Done] Total elapsed: {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
