"""Render Simulature v13 CinemaScope (1920x816 @ 24fps) Cycles OptiX trailer beats (Gates 2, 3, 4).

Imports the EXACT verified v13 scene builders from:
  - simulature_v10_render_gate2_spalt.py
  - simulature_v10_render_gate3_bark.py
  - simulature_v10_render_gate4_tree.py

Supports:
  --beat 2|3|4|all
  --preview  (renders start/mid/end keyframes per beat for visual audit before full render!)
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_ROOT = ROOT / "out" / "simulature_v10_micro" / "trailer_v13_frames"
RES_W, RES_H = 1920, 816


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp3(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def configure_optix_cinemascope(scene: bpy.types.Scene, samples: int, exposure: float, look: str) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    try:
        prefs.compute_device_type = "OPTIX"
    except Exception:
        prefs.compute_device_type = "CUDA"
    for d in prefs.devices:
        d.use = d.type in ("OPTIX", "CUDA")

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPTIX"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.sample_clamp_indirect = 8.0

    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = look
    except Exception:
        pass
    scene.view_settings.exposure = exposure


def aim_camera(cam_obj: bpy.types.Object, loc: tuple[float, float, float], target: tuple[float, float, float], lens: float, fstop: float, use_dof: bool = True) -> None:
    cam_obj.location = loc
    cam_obj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.lens = lens
    cam_obj.data.dof.use_dof = use_dof
    if use_dof:
        cam_obj.data.dof.focus_distance = (Vector(target) - Vector(loc)).length
        cam_obj.data.dof.aperture_fstop = fstop


def frame_indices(n_frames: int, preview: bool) -> list[int]:
    if preview:
        return [0, n_frames // 2, n_frames - 1]
    return list(range(n_frames))


def render_beat2(preview: bool) -> None:
    import simulature_v10_render_gate2_spalt as g2

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    g2.setup_cycles_optix(scene, samples=28)
    configure_optix_cinemascope(scene, samples=28, exposure=scene.view_settings.exposure, look=scene.view_settings.look)

    g2.build_craftsman_studio()
    block = g2.build_milled_maple_block()
    block.rotation_euler = (0.0, 0.0, math.radians(11.0))

    cd = bpy.data.cameras.new("CamBeat2")
    co = bpy.data.objects.new("CamBeat2", cd)
    bpy.context.collection.objects.link(co)
    scene.camera = co

    n_frames = 108
    out_dir = OUT_ROOT / ("preview" if preview else "beat2_gate2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Velvety Kino Luthier arc from full spalted sugar maple block right into 1:1 beveled corner macro!
    for idx in frame_indices(n_frames, preview):
        u = smoothstep(idx / max(1, n_frames - 1))
        loc = lerp3((11.6, -12.6, 7.8), (4.6, -5.4, 5.4), u)
        tgt = lerp3((0.15, -0.05, 1.32), (0.76, -0.78, 2.30), u)
        lens = lerp(58.0, 86.0, u)
        fstop = lerp(4.8, 5.2, u)
        aim_camera(co, loc, tgt, lens=lens, fstop=fstop, use_dof=True)
        fname = f"b2_f{idx:04d}.png" if preview else f"f{idx:04d}.png"
        scene.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)

    print(f"[Trailer Beat 2 Gate 2 v14 Kino] DONE ({len(frame_indices(n_frames, preview))} frames) in {time.perf_counter()-t0:.1f}s")


def render_beat3(preview: bool) -> None:
    import simulature_v10_render_gate3_bark as g3

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    g3.setup_cycles_optix(scene, samples=28)
    configure_optix_cinemascope(scene, samples=28, exposure=scene.view_settings.exposure, look=scene.view_settings.look)

    g3.setup_sierra_golden_hour_world(scene)
    trunk = g3.build_physically_displaced_3d_trunk()
    g3.build_kino_forest_context(scene, trunk.data.materials[0])

    cd = bpy.data.cameras.new("CamBeat3")
    co = bpy.data.objects.new("CamBeat3", cd)
    bpy.context.collection.objects.link(co)
    scene.camera = co

    n_frames = 108
    out_dir = OUT_ROOT / ("preview" if preview else "beat3_gate3")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Smooth Kino forest crane + orbit from sunlit non-tiling jigsaw plates -> grazing golden rim silhouette against emerald bokeh!
    for idx in frame_indices(n_frames, preview):
        u = smoothstep(idx / max(1, n_frames - 1))
        loc = lerp3((0.22, -1.56, -0.28), (0.96, -1.48, 0.12), u)
        tgt = lerp3((0.16, -0.32, 0.08), (0.38, -0.02, 0.14), u)
        lens = lerp(62.0, 85.0, u)
        fstop = lerp(4.0, 4.8, u)
        aim_camera(co, loc, tgt, lens=lens, fstop=fstop, use_dof=True)
        fname = f"b3_f{idx:04d}.png" if preview else f"f{idx:04d}.png"
        scene.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)

    print(f"[Trailer Beat 3 Gate 3 v14 Kino] DONE ({len(frame_indices(n_frames, preview))} frames) in {time.perf_counter()-t0:.1f}s")


def render_beat4(preview: bool) -> None:
    import numpy as np
    import simulature_v10_render_gate4_tree as g4

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    g4.setup_cycles_optix(scene, samples=24)
    configure_optix_cinemascope(scene, samples=24, exposure=scene.view_settings.exposure, look=scene.view_settings.look)

    data = np.load(g4.STAND_NPZ)
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 18
    bark_hgt = g4.load_macro_bark_height_np()
    mat_bark = g4.make_gate3_bark_material()
    mat_dead = g4.make_deadwood_material()
    mat_limb = g4.make_gnarled_limb_bark_material()
    mat_needle = g4.make_pine_needle_material()
    mat_twig, mat_cone, mat_sheath = g4.make_twig_and_cone_materials()
    proto_col = g4.build_forked_pine_spray_prototypes(mat_needle, mat_twig, mat_cone, mat_sheath)

    g4.build_sierra_valley_and_mountains(scene, mat_bark, data=data)

    spos, sdir, sscl, svar, stids = (
        data["shoot_pos"],
        data["shoot_dir"],
        data["shoot_scl"],
        data["shoot_var"],
        data["shoot_tree_ids"],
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
        mask_t = stids == tid
        g4.build_gn_instancer(spos[mask_t], sdir[mask_t], sscl[mask_t], svar[mask_t], proto_col, name=name_n)

    cd = bpy.data.cameras.new("CamBeat4")
    cd.clip_end = 1000.0
    co = bpy.data.objects.new("CamBeat4", cd)
    bpy.context.collection.objects.link(co)
    scene.camera = co

    n_frames = 120
    out_dir = OUT_ROOT / ("preview" if preview else "beat4_gate4")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sweeping CinemaScope golden-hour 180-yr Yosemite ecological forest cathedral crane glide (full 28m crown cleanly framed!)
    for idx in frame_indices(n_frames, preview):
        u = smoothstep(idx / max(1, n_frames - 1))
        loc = lerp3((-7.2, -45.5, 2.3), (3.4, -39.5, 6.8), u)
        tgt = lerp3((-1.6, 4.0, 12.6), (-0.8, 4.0, 14.2), u)
        lens = lerp(20.0, 21.0, u)
        aim_camera(co, loc, tgt, lens=lens, fstop=8.0, use_dof=False)
        fname = f"b4_f{idx:04d}.png" if preview else f"f{idx:04d}.png"
        scene.render.filepath = str(out_dir / fname)
        bpy.ops.render.render(write_still=True)

    print(f"[Trailer Beat 4 Gate 4 v15 Ecological Kino] DONE ({len(frame_indices(n_frames, preview))} frames) in {time.perf_counter()-t0:.1f}s")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    beat = "all"
    preview = "--preview" in argv
    if "--beat" in argv:
        beat = argv[argv.index("--beat") + 1]

    if beat in ("2", "all"):
        render_beat2(preview)
    if beat in ("3", "all"):
        render_beat3(preview)
    if beat in ("4", "all"):
        render_beat4(preview)


if __name__ == "__main__":
    main()
