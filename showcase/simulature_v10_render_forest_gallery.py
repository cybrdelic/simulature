"""Simulature v16 — 9-Angle World-Class CinemaScope Ecological Forest Photography Portfolio (Cycles OptiX).

Renders 9 diverse vantage points of the 180-year emergent ecological forest (253 competing trees,
722 mycorrhizal CMN links, 23 emergent nurse logs, 130k gnarled branches, 88-scale woody pine cones,
cross-line-free Gate 3 bark, and patchy Yosemite meadow/fern/duff floor) in a SINGLE persistent OptiX pass:
  01: Outside / Long-Distance Yosemite Meadow Establishing
  02: Mid-Distance East 3/4 Sunlit Mother Tree & Clearing
  03: Mid-Distance West 3/4 Backlit Canopy & Granite Outcrops
  04: Inside Forest — Low Cathedral Understory (Mossy Logs, Ferns & CMN Saplings)
  05: Deep Inside Forest — Interior Grove Trail (Surrounded by Towering Trunks)
  06: Inside Forest — Looking Up Into Canopy Gaps & Self-Pruned Limbs
  07: Close Distance — Massive Furrowed Trunk Base, Root Flare & Mossy Forest Floor
  08: Close Distance — 88mm Macro Sculptural 88-Scale Pine Cones, Scaly Twigs & Needles
  09: Elevated Ridge 3/4 Overview — Undulating Multi-Age Canopy Sea & Light Gaps
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import simulature_v10_render_gate4_tree as g4

OUT_DIR = ROOT / "out" / "simulature_v10_micro" / "forest_gallery_v17"
QA_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\3995dd2c-3925-4cb1-9b93-0be63586c48a\qa_proofs")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    g4.setup_cycles_optix(scene, samples=96)
    scene.render.use_persistent_data = True

    data = np.load(g4.STAND_NPZ)
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 18
    n_tot = int(data["n_total_trees"][0]) if "n_total_trees" in data else 253
    print(f"[Gallery v16] Building {n_tot}-tree ecological forest once (persistent OptiX)...")

    bark_hgt = g4.load_macro_bark_height_np()
    mat_bark = g4.make_gate3_bark_material()
    mat_dead = g4.make_deadwood_material()
    mat_limb = g4.make_gnarled_limb_bark_material()
    mat_needle = g4.make_pine_needle_material()
    mat_twig, mat_cone, mat_sheath = g4.make_twig_and_cone_materials()
    proto_col = g4.build_forked_pine_spray_prototypes(mat_needle, mat_twig, mat_cone, mat_sheath)

    g4.build_sierra_valley_and_mountains(scene, mat_bark, data=data)

    spos, sdir, sscl, svar, stids = (
        data["shoot_pos"], data["shoot_dir"], data["shoot_scl"], data["shoot_var"], data["shoot_tree_ids"]
    )
    for tid in range(n_fg + 1):
        is_batch = (tid == n_fg)
        hi_res = (tid < 6)
        name_w = "DistantUniqueSlopeWood" if is_batch else f"StandTreeWood_{tid}"
        name_n = "DistantUniqueSlopeNeedles" if is_batch else f"StandTreeNeedles_{tid}"
        g4.build_single_tree_wood_mesh(
            data, tid, mat_bark, mat_dead, mat_limb, bark_hgt,
            high_res_trunk=hi_res, is_batch_distant=is_batch, name=name_w
        )
        mask_t = (stids == tid)
        g4.build_gn_instancer(spos[mask_t], sdir[mask_t], sscl[mask_t], svar[mask_t], proto_col, name=name_n)

    print(f"[Gallery v16] Forest built in {time.perf_counter()-t0:.1f}s — rendering 9 CinemaScope angles...")

    # Auto-lock 88mm telephoto macro onto outermost sunlit cone-bearing bough on Mother Tree (tid=0)
    cone_mask = (stids == 0) & (svar == 3)
    if cone_mask.any():
        c_pts = spos[cone_mask]
        score_c = c_pts[:, 1] + 0.12 * np.abs(c_pts[:, 0]) + 0.06 * np.abs(c_pts[:, 2] - 13.5)
        best_c = c_pts[int(np.argmin(score_c))]
        cone_loc = (float(best_c[0] + 0.35), float(best_c[1] - 1.95), float(best_c[2] - 0.14))
        cone_tgt = (float(best_c[0]), float(best_c[1]), float(best_c[2] + 0.02))
    else:
        cone_loc = (4.2, -6.5, 11.8)
        cone_tgt = (0.4, -0.5, 12.8)

    def th(x: float, y: float) -> float:
        return g4.terrain_height(x, y)

    # (slug, label, loc, tgt, lens, fstop, use_dof, samples, exposure)
    shot_specs = [
        (
            "forest_01_outside_meadow_wide",
            "01  OUTSIDE WIDE  |  Yosemite Meadow, Backlit Stand & Morning Mist",
            (-5.0, -44.2, th(-5.0, -44.2) + 2.65), (-1.0, 4.0, th(-1.0, 4.0) + 13.0),
            20.0, 8.0, False, 104, 0.28,
        ),
        (
            "forest_02_mid_east_mother_tree",
            "02  MID-DISTANCE EAST  |  Sunlit 28m Mother Tree & Golden Mist Shafts",
            (18.5, -28.0, th(18.5, -28.0) + 3.2), (0.0, 4.0, th(0.0, 4.0) + 12.2),
            22.0, 8.0, False, 104, 0.30,
        ),
        (
            "forest_03_mid_west_backlit_glade",
            "03  MID-DISTANCE WEST  |  Golden Rim-Lit Canopy, Snags & God Rays",
            (-24.5, -24.5, th(-24.5, -24.5) + 3.0), (2.5, 8.0, th(2.5, 8.0) + 11.5),
            23.0, 8.0, False, 104, 0.32,
        ),
        (
            "forest_04_inside_cathedral_floor",
            "04  INSIDE FOREST (GOD RAYS)  |  Crepuscular Sunbeams, Ferns & CMN Saplings",
            (-11.2, -17.5, th(-11.2, -17.5) + 1.42), (4.5, 16.0, th(4.5, 16.0) + 7.2),
            22.0, 5.6, True, 112, 0.36,
        ),
        (
            "forest_05_inside_deep_grove",
            "05  DEEP INSIDE GROVE  |  Volumetric Mie Light Shafts Slicing Through Trunks",
            (0.9, 2.8, th(0.9, 2.8) + 1.48), (11.5, 22.0, th(11.5, 22.0) + 7.2),
            21.0, 5.6, True, 128, 0.68,
        ),
        (
            "forest_06_inside_looking_up",
            "06  CROWN SHYNESS (LOOKING UP)  |  Interlocking Serpentine Sky Rivers & Rays",
            (-1.2, 9.2, th(-1.2, 9.2) + 1.35), (-0.8, 10.2, th(-0.8, 10.2) + 28.0),
            13.5, 8.0, False, 112, 0.66,
        ),
        (
            "forest_07_close_trunk_roots",
            "07  CLOSE DISTANCE (TRUNK & ROOTS)  |  Jigsaw-Flake Bark, Root Flare & Mist",
            (-3.4, -5.0, th(-3.4, -5.0) + 1.15), (-0.12, 0.33, th(-0.12, 0.33) + 1.15),
            30.0, 4.5, True, 112, 0.50,
        ),
        (
            "forest_08_close_cones_macro",
            "08  CLOSE MACRO (CANOPY)  |  88-Scale Woody Pine Cones, Scaly Twigs & Needles",
            cone_loc, cone_tgt,
            88.0, 5.6, True, 112, 0.24,
        ),
        (
            "forest_09_elevated_canopy_overlook",
            "09  ELEVATED CROWN SHYNESS  |  Canopy Mosaic, Shyness Channels & Golden Mist",
            (6.0, -18.0, th(6.0, -18.0) + 42.0), (0.5, 14.0, th(0.5, 14.0) + 15.0),
            24.0, 8.0, False, 104, 0.16,
        ),
    ]

    cd = bpy.data.cameras.new("CamGallery")
    cd.clip_end = 1000.0
    co = bpy.data.objects.new("CamGallery", cd)
    bpy.context.collection.objects.link(co)
    scene.camera = co

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only_tokens = None
    if "--only" in argv:
        only_tokens = [s.strip() for s in argv[argv.index("--only") + 1].split(",") if s.strip()]

    rendered: list[tuple[str, str, Path]] = []
    for slug, label, loc, tgt, lens, fstop, use_dof, spp, exp in shot_specs:
        if only_tokens and not any(tok in slug for tok in only_tokens):
            continue
        ts = time.perf_counter()
        co.location = loc
        co.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        cd.lens = lens
        cd.dof.use_dof = use_dof
        if use_dof:
            cd.dof.focus_distance = (Vector(tgt) - Vector(loc)).length
            cd.dof.aperture_fstop = fstop
        scene.cycles.samples = spp
        scene.view_settings.exposure = exp
        out_p = OUT_DIR / f"{slug}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        shutil.copy2(out_p, QA_DIR / f"v17_{slug}.png")
        rendered.append((slug, label, out_p))
        print(f"  [{slug}] DONE in {time.perf_counter()-ts:.1f}s -> {out_p.name}", flush=True)

    # Also update canonical Gate 4 stills so master plate picks up latest cross-line-free bark!
    if (OUT_DIR / "forest_01_outside_meadow_wide.png").is_file():
        shutil.copy2(OUT_DIR / "forest_01_outside_meadow_wide.png", g4.OUT_HERO)
    if (OUT_DIR / "forest_08_close_cones_macro.png").is_file():
        shutil.copy2(OUT_DIR / "forest_08_close_cones_macro.png", g4.OUT_CANOPY)
    if (OUT_DIR / "forest_04_inside_cathedral_floor.png").is_file():
        shutil.copy2(OUT_DIR / "forest_04_inside_cathedral_floor.png", g4.OUT_UNDERSTORY)
    print(f"[Gallery v16] DONE ({len(rendered)} shots) in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
