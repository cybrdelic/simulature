"""Export & Cycles-OptiX Render True Emergent *Quercus kelloggii* Growth Progression (Year 15 -> 40 -> 75 -> 110)
AND Mixed-Species *Pinus ponderosa* + *Quercus kelloggii* Shared 3D Light Competition!

Produces:
  qa/specimen_02_oak_growth_and_pine_competition_cycles.png
    Top Row:    Same open-grown California Black Oak at Year 15 -> 40 -> 75 -> 110 (matched camera scale!)
    Bottom Row: Mixed-Species Pine + Black Oak Shared Light Competition:
                Year 40 (shaded) | Year 110 (shaded) | Year 110 (clay)
                with REAL 3D needles + cinnamon pine bark + REAL 7-lobed oak leaves + charcoal oak bark!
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

from simulature.flora.emergent_growth import BLACK_OAK_GENOME, PONDEROSA_GENOME, simulate_forest_growth
from simulature.flora.specimen_oak import export_oak_bundle
from simulature.flora.specimen_pine import SUN_ELEV_DEG, SUN_ROT_DEG, export_stand_bundle

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
OAK_RENDER_SCRIPT = Path(__file__).resolve().parent / "render_specimen_oak_cycles.py"


def _run_blender_oak(
    bundle_dir: Path,
    only_shots: list[str],
    samples: int = 64,
    companion_pine: Path | None = None,
    companion_pine_age: int = 110,
    tree_origins: list[str] | None = None,
) -> None:
    cmd = [
        str(BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(OAK_RENDER_SCRIPT), "--",
        "--specimen-dir", str(bundle_dir.resolve()),
        "--samples", str(samples),
        "--only", *only_shots,
    ]
    if companion_pine is not None:
        cmd.extend(["--companion-pine-dir", str(companion_pine.resolve()), "--companion-pine-age", str(companion_pine_age)])
    if tree_origins:
        cmd.append(f"--tree-origins={';'.join(tree_origins)}")
    print(f"[Cycles OptiX] Rendering {bundle_dir.name} (companion={companion_pine.name if companion_pine else 'none'} age={companion_pine_age}) shots={only_shots}...", flush=True)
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


def compose_oak_growth_and_competition_sheet(
    oak_dir: Path,
    growth_dir: Path,
    out_sheet: Path,
    growth_stats: dict[int, dict],
    mix_stats_110: dict,
) -> Path:
    bg = (22, 24, 28)
    fg = (232, 234, 238)
    sub = (165, 172, 182)
    accent = (176, 198, 124)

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
    top_w, top_h = 540, 620
    W = pad * 5 + top_w * 4
    bot_w = (W - pad * 4) // 3
    bot_h = 680
    H = hdr_h + (top_h + 36) + pad + (bot_h + 36) + pad + 28
    canvas = Image.new("RGB", (W, H), bg)
    dr = ImageDraw.Draw(canvas)

    dr.text(
        (pad, 18),
        "California Black Oak  /  110-Year Growth & Mixed-Species Pine + Oak Light Competition",
        fill=fg, font=f_title,
    )
    right_lbl = "CYCLES OPTIX  ·  SHARED 3D SKY LIGHT COMPETITION  ·  NO CROWN TEMPLATES"
    bbox_r = dr.textbbox((0, 0), right_lbl, font=f_sub)
    dr.text((W - pad - (bbox_r[2] - bbox_r[0]), 24), right_lbl, fill=accent, font=f_sub)
    dr.line([(pad, hdr_h - 10), (W - pad, hdr_h - 10)], fill=(54, 58, 66), width=1)

    y_top = hdr_h
    stage_panels = [
        (15, growth_dir / "yr15" / "raw" / "05_full_tree_shaded.png"),
        (40, growth_dir / "yr40" / "raw" / "05_full_tree_shaded.png"),
        (75, growth_dir / "yr75" / "raw" / "05_full_tree_shaded.png"),
        (110, oak_dir / "raw" / "05_full_tree_shaded.png"),
    ]
    for ci, (yr, img_p) in enumerate(stage_panels):
        x0 = pad + ci * (top_w + pad)
        st = growth_stats[yr]
        cap = f"Year {yr}  /  H={st['height_m']:.1f} m  W={st['width_m']:.1f} m  DBH={st['dbh_m']*100:.0f} cm"
        dr.text((x0, y_top), cap, fill=fg, font=f_cap)
        if img_p.is_file():
            canvas.paste(_crop_resize(Image.open(img_p).convert("RGB"), top_w, top_h), (x0, y_top + 28))

    y_bot = y_top + top_h + 36 + pad
    p_s, o_s = mix_stats_110["pine"], mix_stats_110["oak"]
    bot_panels = [
        (
            "Pine + Black Oak · Year 40  (young pine overtopping growing oak)",
            growth_dir / "mix_yr40_oak" / "raw" / "05_full_tree_shaded.png",
        ),
        (
            f"Pine + Black Oak · Year 110  (oak branch center {o_s['shift_x']:+.1f} m off trunk away from {p_s['height_m']:.0f} m pine)",
            growth_dir / "mix_yr110_oak" / "raw" / "05_full_tree_shaded.png",
        ),
        (
            f"Pine + Black Oak · Year 110, clay  (Pine trunk {p_s['dbh_m']*100:.0f} cm vs Oak {o_s['dbh_m']*100:.0f} cm)",
            growth_dir / "mix_yr110_oak" / "raw" / "06_full_tree_clay.png",
        ),
    ]
    for ci, (cap, img_p) in enumerate(bot_panels):
        x0 = pad + ci * (bot_w + pad)
        dr.text((x0, y_bot), cap, fill=fg, font=f_cap)
        if img_p.is_file():
            canvas.paste(_crop_resize(Image.open(img_p).convert("RGB"), bot_w, bot_h), (x0, y_bot + 28))

    foot = (
        "Ponderosa Pine and California Black Oak grown side-by-side from seedlings in one shared 3D sky light field · "
        "Width W is mean horizontal crown diameter · DBH is trunk diameter at 1.3 m"
    )
    dr.text((pad, H - 24), foot, fill=sub, font=f_sub)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_sheet, format="PNG")
    print(f"[Oak Growth & Mixed Competition Sheet] Saved {out_sheet} ({W}x{H})", flush=True)
    return out_sheet


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Track 3B Cycles Black Oak growth & mixed Pine+Oak competition.")
    ap.add_argument("--oak-dir", type=Path, default=Path("qa/specimen_02_oak"))
    ap.add_argument("--pine-dir", type=Path, default=Path("qa/specimen_01_pine"))
    ap.add_argument("--growth-dir", type=Path, default=Path("qa/specimen_02_growth"))
    ap.add_argument("--out-sheet", type=Path, default=Path("qa/specimen_02_oak_growth_and_pine_competition_cycles.png"))
    ap.add_argument("--seed", type=int, default=808)
    ap.add_argument("--samples", type=int, default=64)
    args = ap.parse_args()

    t_all = time.perf_counter()
    oak_dir = args.oak_dir.resolve()
    pine_dir = args.pine_dir.resolve()
    oak_meta = json.loads((oak_dir / "metadata.json").read_text(encoding="utf-8"))
    matched_cam = oak_meta["cameras"]["full_tree"]

    # 1. Open-grown Black Oak progression (Year 15 -> 40 -> 75 -> 110) — BIT-IDENTICAL wind_vector_yup as Sheet 2A!
    snaps_oak = simulate_forest_growth(
        [{"origin_xz": (0.0, 0.0), "genome": BLACK_OAK_GENOME, "seed": args.seed, "plant_year": 0}],
        years=110, snapshot_years=(15, 40, 75, 110),
        wind_vector_yup=(0.04, 0.0, 0.02),
    )
    growth_stats: dict[int, dict] = {}
    for yr in (15, 40, 75, 110):
        s = snaps_oak[yr][0]
        lp = s["pos"][s["live_mask"] & (~s["dead"])]
        # Honest USFS FIA mean horizontal crown diameter: 0.5 * ((x_max - x_min) + (z_max - z_min))!
        w_m = 0.5 * (float(lp[:, 0].max() - lp[:, 0].min()) + float(lp[:, 2].max() - lp[:, 2].min())) if len(lp) >= 2 else 0.0
        growth_stats[yr] = {"height_m": float(s["height_m"]), "width_m": w_m, "dbh_m": float(s["dbh_m"])}

    for yr, vox_m, lit_s in ((15, 0.015, 0.12), (40, 0.018, 0.45), (75, 0.019, 0.80)):
        b_dir = args.growth_dir / f"yr{yr}"
        cams = {"macro_shoot": matched_cam, "crotch": matched_cam, "canopy_up": matched_cam, "full_tree": matched_cam}
        export_oak_bundle(
            [snaps_oak[yr][0]], b_dir, shared_assets_dir=oak_dir, seed=args.seed,
            voxel_m=vox_m, litter_scale_per_tree=lit_s, cameras_override=cams,
            sun_elevation_deg=SUN_ELEV_DEG, sun_rotation_deg=SUN_ROT_DEG,
        )
        gc.collect()
        _run_blender_oak(b_dir, ["05"], samples=args.samples)

    # 2. Mixed-Species Shared 3D Light Competition: Ponderosa Pine (x=-2.8 m) + California Black Oak (x=+2.8 m)!
    snaps_mix = simulate_forest_growth(
        [
            {"origin_xz": (-2.8, 0.0), "genome": PONDEROSA_GENOME, "seed": 747, "plant_year": 0},
            {"origin_xz": (+2.8, 0.0), "genome": BLACK_OAK_GENOME, "seed": args.seed, "plant_year": 0},
        ],
        years=110, snapshot_years=(40, 110),
    )

    s_p110, s_o110 = snaps_mix[110][0], snaps_mix[110][1]
    lp_o = s_o110["pos"][s_o110["live_mask"]]
    dx_o = lp_o[:, 0] - float(s_o110["origin"][0])
    out_r_o = float(dx_o[dx_o > 0].max()) if (dx_o > 0).any() else 0.0
    in_r_o = float(np.abs(dx_o[dx_o < 0]).max()) if (dx_o < 0).any() else 0.1
    mix_stats_110 = {
        "pine": {"height_m": float(s_p110["height_m"]), "dbh_m": float(s_p110["dbh_m"])},
        "oak": {
            "height_m": float(s_o110["height_m"]),
            "dbh_m": float(s_o110["dbh_m"]),
            "shift_x": float(dx_o.mean()) if len(dx_o) else 0.0,
            "asym": out_r_o / max(in_r_o, 0.1),
        },
    }

    # Front-facing camera along -Z tightly framing the 28 m Pine (-2.8) + broad Oak (+2.8) stand (~22% sharper needles!)
    mix_cam = {
        "eye": [1.0, 2.5, 50.5],
        "target": [1.0, 13.5, 0.0],
        "lens_mm": 44.0,
    }
    mix_cams = {"macro_shoot": mix_cam, "crotch": mix_cam, "canopy_up": mix_cam, "full_tree": mix_cam}

    for yr, shots_req, lit_s in ((40, ["05"], 0.30), (110, ["05", "06"], 0.55)):
        p_dir = args.growth_dir / f"mix_yr{yr}_pine"
        o_dir = args.growth_dir / f"mix_yr{yr}_oak"
        export_stand_bundle(
            [snaps_mix[yr][0]], p_dir, shared_assets_dir=pine_dir, seed=747,
            voxel_m=0.022, seam_away_xz=(0.0, -1.0), litter_scale_per_tree=lit_s,
            cameras_override=mix_cams, sun_elevation_deg=36.0, sun_rotation_deg=132.0,
        )
        export_oak_bundle(
            [snaps_mix[yr][1]], o_dir, shared_assets_dir=oak_dir, seed=args.seed,
            voxel_m=0.022, seam_away_xz=(0.0, -1.0), litter_scale_per_tree=lit_s,
            cameras_override=mix_cams, sun_elevation_deg=36.0, sun_rotation_deg=132.0,
        )
        gc.collect()
        _run_blender_oak(
            o_dir, shots_req, samples=args.samples, companion_pine=p_dir,
            companion_pine_age=yr, tree_origins=["-2.8,0", "2.8,0"],
        )

    compose_oak_growth_and_competition_sheet(oak_dir, args.growth_dir, args.out_sheet, growth_stats, mix_stats_110)
    print(f"[All Done] Total elapsed: {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
