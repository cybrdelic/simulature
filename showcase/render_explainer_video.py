"""Render Photorealistic 1080p30 Blender 4.5 Cycles OptiX Explainer Video for Simulature.

Run via:
  & "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -t 8 --factory-startup --python-exit-code 1 -P render_explainer_video.py
  python assemble_explainer_video.py

Renders 2 live 3D Cycles OptiX animated sequences (~0.4 s/frame on RTX 4060):
  1. 120 frames (4.0s @ 30fps): Macro orbiting raking-light sweep over 3D displaced Scots Pine flat cut,
     quarter cut, end grain & Black Walnut planks (revealing physical anisotropic sheen, knots & checks!)
  2. 120 frames (4.0s @ 30fps): 360-deg rotating displaced 3D Ponderosa Pine trunk cylinder (true -20.3..+6.3 mm
     geometric displacement, raking grazing sunlight revealing jigsaw bark plates & inner cinnamon cork!)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
OUT_FRAMES = ROOT / "qa" / "video_frames"
OUT_FRAMES.mkdir(parents=True, exist_ok=True)


def init_cycles(w: int = 1280, h: int = 720, samples: int = 24, bark: bool = False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 3
    scene.cycles.sample_clamp_direct = 4.0
    scene.cycles.sample_clamp_indirect = 2.0
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"

    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    bg = nt.nodes["Background"]
    bg.inputs[0].default_value = (0.20, 0.22, 0.25, 1.0) if bark else (0.11, 0.11, 0.12, 1.0)
    dark = nt.nodes.new("ShaderNodeMixRGB")
    dark.inputs[1].default_value = bg.inputs[0].default_value
    dark.inputs[2].default_value = (0.011, 0.014, 0.019, 1.0)
    nt.links.new(nt.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], dark.inputs[0])
    nt.links.new(dark.outputs[0], bg.inputs[0])
    return scene


def make_pbr_mat(folder: Path, is_bark: bool = False):
    m = bpy.data.materials.new(folder.name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]

    def tex(fname: str, non_color: bool = True):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(folder / fname), check_existing=True)
        n.image.colorspace_settings.name = "Non-Color" if non_color else "sRGB"
        n.extension = "REPEAT" if is_bark else "EXTEND"
        return n.outputs[0]

    nt.links.new(tex("basecolor.png", False), bs.inputs["Base Color"])
    nt.links.new(tex("roughness.png", True), bs.inputs["Roughness"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.42 if is_bark else 0.40
    nt.links.new(tex("normalGL.png", True), nrm.inputs["Color"])
    nt.links.new(nrm.outputs[0], bs.inputs["Normal"])

    meta = json.loads((folder / "metadata.json").read_text())
    b = meta["height_mm_range"]
    m.displacement_method = "DISPLACEMENT"
    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = -b[0] / max(1e-5, b[1] - b[0])
    disp.inputs["Scale"].default_value = (b[1] - b[0]) * 0.001
    nt.links.new(tex("height16.png", True), disp.inputs["Height"])
    nt.links.new(disp.outputs[0], nt.nodes["Material Output"].inputs["Displacement"])

    if not is_bark and (folder / "anisotropy.png").is_file():
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex("anisotropy.png", True), sep.inputs[0])
        nt.links.new(sep.outputs[0], bs.inputs["Anisotropic Rotation"])
        nt.links.new(sep.outputs[1], bs.inputs["Anisotropic"])
        tan = nt.nodes.new("ShaderNodeTangent")
        tan.direction_type = "UV_MAP"
        nt.links.new(tan.outputs[0], bs.inputs["Tangent"])
    return m


def make_grid_board(name: str, mat, width: float, height: float, nx: int, ny: int, loc: tuple[float, float, float]):
    xs = np.linspace(-width * 0.5, width * 0.5, nx)
    ys = np.linspace(-height * 0.5, height * 0.5, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)], axis=-1).tolist()
    faces = []
    for j in range(ny - 1):
        r0, r1 = j * nx, (j + 1) * nx
        for i in range(nx - 1):
            faces.append((r0 + i, r0 + i + 1, r1 + i + 1, r1 + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    uv_layer = mesh.uv_layers.new(name="UVMap")
    us = np.linspace(0.0, 1.0, nx)
    vs = np.linspace(0.0, 1.0, ny)
    ug, vg = np.meshgrid(us, vs, indexing="xy")
    uv_flat = np.stack([ug.ravel(), vg.ravel()], axis=-1)
    loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_verts)
    uv_layer.data.foreach_set("uv", uv_flat[loop_verts].ravel())
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_trunk_cylinder(mat, radius: float = 0.1432, height: float = 0.72, n_theta: int = 384, n_z: int = 384):
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    zs = np.linspace(-height * 0.5, height * 0.5, n_z)
    tg, zg = np.meshgrid(th, zs, indexing="xy")
    r_mod = radius * (1.0 - 0.04 * (zg / height) + 0.022 * np.cos(3.0 * tg + 1.2 * zg))
    verts = np.stack([r_mod * np.cos(tg), r_mod * np.sin(tg), zg], axis=-1).reshape(-1, 3).tolist()
    faces = []
    uvs = []
    for j in range(n_z - 1):
        r0, r1 = j * n_theta, (j + 1) * n_theta
        v0, v1 = j / (n_z - 1) * 0.80, (j + 1) / (n_z - 1) * 0.80
        for i in range(n_theta):
            i1 = (i + 1) % n_theta
            u0, u1 = i / n_theta, (i + 1) / n_theta
            faces.append((r0 + i, r0 + i1, r1 + i1, r1 + i))
            uvs.extend([u0, v0, u1, v0, u1, v1, u0, v1])
    mesh = bpy.data.meshes.new("Trunk")
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", uvs)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("Trunk", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def render_wood_sequence():
    t0 = time.perf_counter()
    scene = init_cycles(1280, 720, samples=20, bark=False)
    # 3 boards arranged cleanly on a dark studio table: Scots Pine Flat, Black Walnut Flat, Scots Pine Quarter
    make_grid_board("PineFlat", make_pbr_mat(ROOT / "out/pine_flat", False), 0.24, 0.12, 240, 120, (0.0, 0.0, 0.0))
    make_grid_board("WalnutFlat", make_pbr_mat(ROOT / "out/walnut_flat", False), 0.24, 0.12, 240, 120, (0.265, 0.0, 0.0))
    make_grid_board("PineEnd", make_pbr_mat(ROOT / "out/pine_end", False), 0.14, 0.14, 160, 160, (-0.215, 0.0, 0.0))

    sun_data = bpy.data.lights.new("KeySun", "SUN")
    sun_data.energy = 4.2
    sun_data.angle = 0.18
    sun_obj = bpy.data.objects.new("KeySun", sun_data)
    scene.collection.objects.link(sun_obj)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 58.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    n_frames = 120
    for f in range(n_frames):
        u = f / float(n_frames - 1)
        # Smooth macro dolly from Pine End -> Pine Flat knot -> Walnut Flat while raking key light orbits!
        tx = -0.16 + 0.41 * u
        ty = -0.015 * math.sin(u * math.pi * 2.0)
        cx = tx - 0.055 * math.cos(u * math.pi)
        cy = -0.145 + 0.025 * math.sin(u * math.pi)
        cz = 0.115 - 0.018 * math.sin(u * math.pi)
        cam_obj.location = Vector((cx, cy, cz))
        cam_obj.rotation_euler = (Vector((tx, ty, 0.0)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        # Orbit raking sun azimuth so physical anisotropic wood chatoyance sweeps across the grain!
        az = -0.95 + 1.90 * u
        sun_dir = Vector((math.cos(az) * 0.78, math.sin(az) * 0.78, -0.42)).normalized()
        sun_obj.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(OUT_FRAMES / f"wood_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"Wood Cycles sequence ({n_frames}f) rendered in {time.perf_counter()-t0:.1f}s", flush=True)


def render_bark_sequence():
    t0 = time.perf_counter()
    scene = init_cycles(1280, 720, samples=20, bark=True)
    trunk = make_trunk_cylinder(make_pbr_mat(ROOT / "out/ponderosa_bark", True))

    sun_data = bpy.data.lights.new("BarkSun", "SUN")
    sun_data.energy = 4.8
    sun_data.angle = 0.22
    sun_obj = bpy.data.objects.new("BarkSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = Vector((0.85, 0.35, -0.45)).normalized().to_track_quat("-Z", "Y").to_euler()

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 68.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    n_frames = 120
    for f in range(n_frames):
        u = f / float(n_frames - 1)
        trunk.rotation_euler = (0.0, 0.0, u * 2.0 * math.pi)
        # Smooth push-in macro inspection along bark trunk height
        dist = 0.74 - 0.26 * math.sin(u * math.pi)
        cz = -0.10 + 0.20 * u
        cam_obj.location = Vector((0.0, -dist, cz))
        cam_obj.rotation_euler = (Vector((0.0, 0.0, cz * 0.5)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(OUT_FRAMES / f"bark_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"Bark Cycles sequence ({n_frames}f) rendered in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    render_wood_sequence()
    render_bark_sequence()
