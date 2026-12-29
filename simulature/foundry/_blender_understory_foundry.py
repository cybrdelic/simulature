"""Headless Blender 4.5 OPTIX Foundry for Sierra Creekbank Terrain Layers & Botanical Understory Atlas.

Synthesizes in one deterministic OPTIX GPU run:
  1. Four mathematically seamless 3D-baked Sierra creekbank ground PBR kits (Albedo, Normal, ORM, 16-bit R16 Height):
     - pine_duff:   3D fallen Ponderosa pine needles + bark chips + organic humus soil (periodic 3x3 wrapped geometry).
     - moss:        3D plush velvet Sierra cushion moss pillows with micro-gametophyte relief.
     - wet_cobble:  3D river-tumbled wet darkened Sierra granite pebbles embedded in wet stream sand (glossy wet rough).
     - granite_gravel: 3D angular decomposed Sierra granodiorite scree pebbles & coarse quartz/feldspar sand.
  2. True 3D-modeled & OPTIX orthographic-baked Understory Botanical Atlas (2048x2048 RGBA + 3D Normal + ORM):
     - Left half  (u in [0.0, 0.5]): Western Sword Fern (Polystichum munitum) frond with 34 pairs of serrated pinnae.
     - Right half (u in [0.5, 1.0]): Sierra Creekbank Sedge & Bunchgrass clump (olive-green + sunlit golden tips).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


def _enable_optix(scene: bpy.types.Scene) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                scene.cycles.use_denoising = False
                return backend
        except Exception:
            continue
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    return "CPU"


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _periodic_fbm_2d(u: np.ndarray, v: np.ndarray, freqs: list[tuple[int, int, float]], rng: np.random.Generator) -> np.ndarray:
    out = np.zeros_like(u, dtype=np.float32)
    tau = 2.0 * math.pi
    for fx, fy, amp in freqs:
        for _ in range(3):
            kx = int(rng.integers(-fx, fx + 1))
            ky = int(rng.integers(-fy, fy + 1))
            if kx == 0 and ky == 0:
                kx = fx
            ph = float(rng.uniform(0.0, tau))
            out += np.float32(amp / 3.0) * np.cos(tau * (kx * u + ky * v) + ph).astype(np.float32)
    return out


def _ortho_bake_tile_4passes(
    scene: bpy.types.Scene,
    objs: list[bpy.types.Object],
    res: int,
    tile_size_m: float,
    z_min: float,
    z_max: float,
    out_dir: Path,
    prefix: str,
    ao_dist: float = 0.08,
) -> dict[str, str]:
    """Orthographic OPTIX render of a periodic 3D terrain slab into Albedo, 3D Normal, Ray-Traced AO, Rough, 16-bit Height."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_d = bpy.data.cameras.new(f"Cam_{prefix}")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = tile_size_m
    cam_d.clip_start = 0.05
    cam_d.clip_end = 10.0
    cam_o = bpy.data.objects.new(f"Cam_{prefix}", cam_d)
    cam_o.location = (tile_size_m * 0.5, tile_size_m * 0.5, 2.0)
    cam_o.rotation_euler = (0.0, 0.0, 0.0)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    scene.display_settings.display_device = "sRGB"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    def _set_all_mat(mat: bpy.types.Material) -> None:
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(mat)

    def _make_attr_emit(attr_name: str, detail_kind: str = "none") -> bpy.types.Material:
        m = bpy.data.materials.new(f"Emit_{attr_name}_{detail_kind}")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        att = nt.nodes.new("ShaderNodeAttribute")
        att.attribute_name = attr_name
        if detail_kind == "none":
            nt.links.new(att.outputs["Color"], em.inputs["Color"])
        else:
            # Periodic 4D torus noise evaluated per-pixel at full bake resolution -> razor-sharp grain, ZERO tile seams!
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
            tau_s = 2.0 * math.pi / tile_size_m
            freq = 10.0 if detail_kind == "moss" else 14.0
            mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = tau_s * freq
            my = nt.nodes.new("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = tau_s * freq
            nt.links.new(sep.outputs["X"], mx.inputs[0]); nt.links.new(sep.outputs["Y"], my.inputs[0])
            cx = nt.nodes.new("ShaderNodeMath"); cx.operation = "COSINE"; nt.links.new(mx.outputs[0], cx.inputs[0])
            sx = nt.nodes.new("ShaderNodeMath"); sx.operation = "SINE";   nt.links.new(mx.outputs[0], sx.inputs[0])
            cy = nt.nodes.new("ShaderNodeMath"); cy.operation = "COSINE"; nt.links.new(my.outputs[0], cy.inputs[0])
            sy = nt.nodes.new("ShaderNodeMath"); sy.operation = "SINE";   nt.links.new(my.outputs[0], sy.inputs[0])
            comb = nt.nodes.new("ShaderNodeCombineXYZ")
            nt.links.new(cx.outputs[0], comb.inputs["X"]); nt.links.new(sx.outputs[0], comb.inputs["Y"]); nt.links.new(cy.outputs[0], comb.inputs["Z"])

            ns1 = nt.nodes.new("ShaderNodeTexNoise")
            ns1.noise_dimensions = "4D"
            ns1.inputs["Scale"].default_value = 9.0 if detail_kind == "moss" else 12.0
            ns1.inputs["Detail"].default_value = 14.0
            ns1.inputs["Roughness"].default_value = 0.80
            nt.links.new(comb.outputs["Vector"], ns1.inputs["Vector"]); nt.links.new(sy.outputs[0], ns1.inputs["W"])

            vor = nt.nodes.new("ShaderNodeTexVoronoi")
            vor.voronoi_dimensions = "4D"
            vor.inputs["Scale"].default_value = 18.0 if detail_kind == "moss" else 26.0
            nt.links.new(comb.outputs["Vector"], vor.inputs["Vector"]); nt.links.new(sy.outputs[0], vor.inputs["W"])

            mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = True
            mr.inputs["From Min"].default_value = 0.25; mr.inputs["From Max"].default_value = 0.78
            mr.inputs["To Min"].default_value = 0.52 if detail_kind == "moss" else 0.58
            mr.inputs["To Max"].default_value = 1.48 if detail_kind == "moss" else 1.42
            nt.links.new(ns1.outputs["Fac"], mr.inputs["Value"])

            mix1 = nt.nodes.new("ShaderNodeMix"); mix1.data_type = "RGBA"; mix1.blend_type = "MULTIPLY"
            mix1.inputs["Factor"].default_value = 0.75 if detail_kind == "moss" else 0.65
            nt.links.new(att.outputs["Color"], mix1.inputs[6])
            nt.links.new(mr.outputs["Result"], mix1.inputs[7])

            # Fine dark biotite/feldspar crystal flecks (for stone) or tiny shadow tips (for velvet moss!)
            mr2 = nt.nodes.new("ShaderNodeMapRange"); mr2.clamp = True
            mr2.inputs["From Min"].default_value = 0.05; mr2.inputs["From Max"].default_value = 0.42
            mr2.inputs["To Min"].default_value = 0.42 if detail_kind == "stone" else 0.68
            mr2.inputs["To Max"].default_value = 1.18
            nt.links.new(vor.outputs["Distance"], mr2.inputs["Value"])

            mix2 = nt.nodes.new("ShaderNodeMix"); mix2.data_type = "RGBA"; mix2.blend_type = "MULTIPLY"
            mix2.inputs["Factor"].default_value = 0.58 if detail_kind == "stone" else 0.50
            nt.links.new(mix1.outputs[2], mix2.inputs[6])
            nt.links.new(mr2.outputs["Result"], mix2.inputs[7])
            nt.links.new(mix2.outputs[2], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_normal_emit(detail_kind: str = "none") -> bpy.types.Material:
        m = bpy.data.materials.new(f"TileNorm_{detail_kind}")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        n_sock = geom.outputs["Normal"]
        if detail_kind != "none":
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
            tau_s = 2.0 * math.pi / tile_size_m
            freq = 12.0 if detail_kind == "moss" else 16.0
            mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = tau_s * freq
            my = nt.nodes.new("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = tau_s * freq
            nt.links.new(sep.outputs["X"], mx.inputs[0]); nt.links.new(sep.outputs["Y"], my.inputs[0])
            cx = nt.nodes.new("ShaderNodeMath"); cx.operation = "COSINE"; nt.links.new(mx.outputs[0], cx.inputs[0])
            sx = nt.nodes.new("ShaderNodeMath"); sx.operation = "SINE";   nt.links.new(mx.outputs[0], sx.inputs[0])
            cy = nt.nodes.new("ShaderNodeMath"); cy.operation = "COSINE"; nt.links.new(my.outputs[0], cy.inputs[0])
            sy = nt.nodes.new("ShaderNodeMath"); sy.operation = "SINE";   nt.links.new(my.outputs[0], sy.inputs[0])
            comb = nt.nodes.new("ShaderNodeCombineXYZ")
            nt.links.new(cx.outputs[0], comb.inputs["X"]); nt.links.new(sx.outputs[0], comb.inputs["Y"]); nt.links.new(cy.outputs[0], comb.inputs["Z"])

            ns = nt.nodes.new("ShaderNodeTexNoise")
            ns.noise_dimensions = "4D"
            ns.inputs["Scale"].default_value = 14.0 if detail_kind == "moss" else 18.0
            ns.inputs["Detail"].default_value = 14.0
            ns.inputs["Roughness"].default_value = 0.82
            nt.links.new(comb.outputs["Vector"], ns.inputs["Vector"]); nt.links.new(sy.outputs[0], ns.inputs["W"])

            bmp = nt.nodes.new("ShaderNodeBump")
            bmp.inputs["Strength"].default_value = 0.92 if detail_kind == "moss" else 0.72
            bmp.inputs["Distance"].default_value = 0.0085 if detail_kind == "moss" else 0.0045
            nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
            nt.links.new(geom.outputs["Normal"], bmp.inputs["Normal"])
            n_sock = bmp.outputs["Normal"]
        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.inputs["Scale"].default_value = 0.5
        nt.links.new(n_sock, sc.inputs[0])
        ad = nt.nodes.new("ShaderNodeVectorMath")
        ad.operation = "ADD"
        ad.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(sc.outputs["Vector"], ad.inputs[0])
        nt.links.new(ad.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_ao_emit() -> bpy.types.Material:
        m = bpy.data.materials.new("TileAO")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 12
        ao.inputs["Distance"].default_value = ao_dist
        nt.links.new(ao.outputs["AO"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_height_emit() -> bpy.types.Material:
        m = bpy.data.materials.new("TileHgt")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = z_min
        mr.inputs["From Max"].default_value = z_max
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    paths: dict[str, str] = {}
    d_kind = "moss" if prefix == "moss" else ("stone" if prefix in ("wet_cobble", "granite_gravel", "river_rock") else "none")

    # 1. Albedo (sRGB Standard)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    _set_all_mat(_make_attr_emit("SurfCol", d_kind))
    scene.cycles.samples = 8
    p_alb = out_dir / f"{prefix}_albedo.png"
    scene.render.filepath = str(p_alb)
    bpy.ops.render.render(write_still=True)
    paths["albedo"] = str(p_alb)

    # 2. 3D Normal (Raw Linear)
    scene.view_settings.view_transform = "Raw"
    _set_all_mat(_make_normal_emit(d_kind))
    scene.cycles.samples = 8
    p_nrm = out_dir / f"{prefix}_normal.png"
    scene.render.filepath = str(p_nrm)
    bpy.ops.render.render(write_still=True)
    paths["normal"] = str(p_nrm)

    # 3. Ray-Traced AO (Raw Linear)
    _set_all_mat(_make_ao_emit())
    scene.cycles.samples = 6  # 6 * 12 = 72 AO rays/px!
    p_ao = out_dir / f"{prefix}_ao.png"
    scene.render.filepath = str(p_ao)
    bpy.ops.render.render(write_still=True)
    paths["ao"] = str(p_ao)

    # 4. Roughness (Raw Linear)
    _set_all_mat(_make_attr_emit("SurfRough"))
    scene.cycles.samples = 4
    p_rgh = out_dir / f"{prefix}_rough.png"
    scene.render.filepath = str(p_rgh)
    bpy.ops.render.render(write_still=True)
    paths["rough"] = str(p_rgh)

    # 5. 16-bit Height (Raw Linear BW 16-bit PNG!)
    scene.render.image_settings.color_mode = "BW"
    scene.render.image_settings.color_depth = "16"
    _set_all_mat(_make_height_emit())
    scene.cycles.samples = 4
    p_hgt = out_dir / f"{prefix}_height16.png"
    scene.render.filepath = str(p_hgt)
    bpy.ops.render.render(write_still=True)
    paths["height16"] = str(p_hgt)

    return paths


def _make_padded_ground_bed(
    grid_n: int,
    pad: int,
    tile_size_m: float,
    z_field: np.ndarray,
    col_field: np.ndarray,
    rgh_field: np.ndarray,
    name: str,
) -> bpy.types.Object:
    tot = grid_n + 2 * pad
    z_p = np.pad(z_field, ((pad, pad), (pad, pad)), mode="wrap")
    c_p = np.pad(col_field, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    r_p = np.pad(rgh_field, ((pad, pad), (pad, pad)), mode="wrap")

    lin = (np.arange(tot, dtype=np.float32) - pad) / float(grid_n) * tile_size_m
    gx, gy = np.meshgrid(lin, lin, indexing="xy")
    verts = np.stack([gx.ravel(), gy.ravel(), z_p.ravel()], axis=1)
    r = np.arange(tot - 1, dtype=np.int32)
    c = np.arange(tot - 1, dtype=np.int32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * tot + cc).ravel()
    faces = np.stack([v00, v00 + 1, v00 + tot + 1, v00 + tot], axis=1)

    me = bpy.data.meshes.new(name + "Mesh")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    ca = me.color_attributes.new("SurfCol", "FLOAT_COLOR", "POINT")
    ca_rgba = np.concatenate([c_p.reshape(-1, 3), np.ones((tot * tot, 1), dtype=np.float32)], axis=1)
    ca.data.foreach_set("color", ca_rgba.ravel().tolist())
    cr = me.color_attributes.new("SurfRough", "FLOAT_COLOR", "POINT")
    rv = r_p.ravel()
    cr.data.foreach_set("color", np.stack([rv, rv, rv, np.ones_like(rv)], axis=1).ravel().tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _wrap_offsets(x: float, y: float, tile_s: float, margin: float) -> list[tuple[float, float]]:
    """Return periodic tile copies when an object lies near tile borders -> 100% seamless tiling!"""
    xs = [0.0]
    ys = [0.0]
    if x < margin:
        xs.append(tile_s)
    if x > tile_s - margin:
        xs.append(-tile_s)
    if y < margin:
        ys.append(tile_s)
    if y > tile_s - margin:
        ys.append(-tile_s)
    return [(dx, dy) for dx in xs for dy in ys]


def _add_pebble_3d(
    bm: bmesh.types.BMesh,
    col_layer,
    rgh_layer,
    center: mathutils.Vector,
    radii: tuple[float, float, float],
    yaw: float,
    angularity: float,
    col: tuple[float, float, float, float],
    rough: float,
    rng: np.random.Generator,
) -> None:
    """Append a realistic 3D pebble/cobble/bark-chip rock to bmesh with vertex color & roughness."""
    ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    verts = ret["verts"]
    # Random harmonic perturbation for organic pebble facets
    ax1 = mathutils.Vector(rng.normal(size=3)).normalized()
    ax2 = mathutils.Vector(rng.normal(size=3)).normalized()
    p1, p2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    cz, sz = math.cos(yaw), math.sin(yaw)
    rx, ry, rz = radii
    for v in verts:
        n = v.co.normalized()
        bump = 1.0 + angularity * (0.55 * math.sin(3.0 * n.dot(ax1) + p1) + 0.45 * math.cos(4.0 * n.dot(ax2) + p2))
        px, py, pz = n.x * rx * bump, n.y * ry * bump, n.z * rz * bump
        # Slightly flatten underside so pebble sits naturally
        if pz < 0.0:
            pz *= 0.68
        v.co = mathutils.Vector((center.x + px * cz - py * sz, center.y + px * sz + py * cz, center.z + pz))
    r_rgba = (rough, rough, rough, 1.0)
    seen = set()
    for v in verts:
        for f in v.link_faces:
            if f not in seen:
                seen.add(f)
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = col
                    lp[rgh_layer] = r_rgba


def _bake_pine_duff_tile(out_dir: Path, res: int, seed: int, tile_s: float = 1.40) -> dict[str, str]:
    """Layer 0: Real 3D bed of 3,600+ fallen Ponderosa pine needles, bark flakes & humus soil."""
    _clear_scene()
    scene = bpy.context.scene
    _enable_optix(scene)
    rng = np.random.default_rng(seed + 10)

    gn = 192
    lin = np.linspace(0.0, 1.0, gn, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    h_soil = _periodic_fbm_2d(uu, vv, [(2, 2, 0.012), (5, 5, 0.006), (12, 12, 0.0025)], rng)
    t_var = np.clip(_periodic_fbm_2d(uu, vv, [(3, 3, 0.45), (9, 9, 0.30), (20, 20, 0.20)], rng) * 0.5 + 0.5, 0.0, 1.0)
    c_humus = np.array([0.048, 0.032, 0.020], np.float32) * (1.0 - t_var[:, :, None]) + np.array([0.088, 0.056, 0.032], np.float32) * t_var[:, :, None]
    r_humus = np.clip(0.88 + 0.08 * t_var, 0.84, 0.96).astype(np.float32)
    bed = _make_padded_ground_bed(gn, 24, tile_s, h_soil, c_humus, r_humus, "DuffBed")

    # Scatter 3,400 real 3D criss-crossing dry Ponderosa pine needles + 220 bark chips/twigs (wrapped periodically!)
    bm = bmesh.new()
    cl = bm.loops.layers.color.new("SurfCol")
    rl = bm.loops.layers.color.new("SurfRough")

    def _sample_z(x: float, y: float) -> float:
        ix = int((x / tile_s % 1.0) * gn) % gn
        iy = int((y / tile_s % 1.0) * gn) % gn
        return float(h_soil[iy, ix])

    # Fallen pine needles (3 layers deep so needles interlock organically!)
    for i in range(3400):
        x = float(rng.uniform(0.0, tile_s))
        y = float(rng.uniform(0.0, tile_s))
        layer_z = float(rng.uniform(0.002, 0.022))
        z0 = _sample_z(x, y) + layer_z
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        nlen = float(rng.uniform(0.095, 0.165))
        nw = float(rng.uniform(0.0018, 0.0028))
        tilt = float(rng.uniform(-0.08, 0.08))
        bow = float(rng.uniform(0.003, 0.011))
        # Calibrated dry matte fallen Sierra Ponderosa pine duff (high rough 0.90-0.97 -> ZERO glossy blue sky speckles!)
        age = float(rng.uniform(0.0, 1.0))
        if age < 0.45:
            col = (0.145 * (0.85 + 0.3 * age), 0.072 * (0.85 + 0.3 * age), 0.030, 1.0)
            rgh = 0.90
        elif age < 0.85:
            col = (0.098, 0.062, 0.034, 1.0)
            rgh = 0.94
        else:
            col = (0.058, 0.046, 0.034, 1.0)
            rgh = 0.97
        r_rgba = (rgh, rgh, rgh, 1.0)

        dx, dy = math.cos(ang), math.sin(ang)
        px, py = -dy, dx
        for ox, oy in _wrap_offsets(x, y, tile_s, nlen * 0.6):
            cx, cy = x + ox, y + oy
            # 3-segment gently bowed 3D V-ridge needle
            pts_c = []
            pts_l = []
            pts_r = []
            for s_i in range(4):
                st = (s_i / 3.0) - 0.5
                w_s = nw * (1.0 - 0.55 * abs(st * 2.0))
                arch = bow * (1.0 - 4.0 * st * st) + tilt * st * nlen
                bx = cx + dx * st * nlen
                by = cy + dy * st * nlen
                bz = z0 + arch
                pts_l.append(bm.verts.new((bx - px * w_s, by - py * w_s, bz)))
                pts_c.append(bm.verts.new((bx, by, bz + w_s * 0.75)))
                pts_r.append(bm.verts.new((bx + px * w_s, by + py * w_s, bz)))
            for s_i in range(3):
                f1 = bm.faces.new((pts_l[s_i], pts_c[s_i], pts_c[s_i + 1], pts_l[s_i + 1]))
                f2 = bm.faces.new((pts_c[s_i], pts_r[s_i], pts_r[s_i + 1], pts_c[s_i + 1]))
                for f in (f1, f2):
                    f.smooth = True
                    for lp in f.loops:
                        lp[cl] = col
                        lp[rl] = r_rgba

    # 180 scattered flaky bark chips & small forest pebbles poking through needles
    for _ in range(180):
        x = float(rng.uniform(0.0, tile_s))
        y = float(rng.uniform(0.0, tile_s))
        z0 = _sample_z(x, y) + float(rng.uniform(0.008, 0.020))
        yaw = float(rng.uniform(0.0, 6.28))
        is_bark = rng.random() < 0.72
        if is_bark:
            rads = (float(rng.uniform(0.015, 0.042)), float(rng.uniform(0.010, 0.024)), float(rng.uniform(0.004, 0.010)))
            col = (0.145 * float(rng.uniform(0.7, 1.2)), 0.075 * float(rng.uniform(0.7, 1.2)), 0.040, 1.0)
            rgh = 0.86
        else:
            rads = (float(rng.uniform(0.012, 0.028)), float(rng.uniform(0.010, 0.022)), float(rng.uniform(0.008, 0.016)))
            v = float(rng.uniform(0.18, 0.30))
            col = (v, v * 0.96, v * 0.90, 1.0)
            rgh = 0.78
        for ox, oy in _wrap_offsets(x, y, tile_s, 0.05):
            _add_pebble_3d(bm, cl, rl, mathutils.Vector((x + ox, y + oy, z0)), rads, yaw, 0.25, col, rgh, rng)

    me = bpy.data.meshes.new("DuffScatterMesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    sc_obj = bpy.data.objects.new("DuffScatter", me)
    scene.collection.objects.link(sc_obj)

    return _ortho_bake_tile_4passes(scene, [bed, sc_obj], res, tile_s, -0.020, 0.036, out_dir, "pine_duff", ao_dist=0.055)


def _bake_moss_tile(out_dir: Path, res: int, seed: int, tile_s: float = 1.20) -> dict[str, str]:
    """Layer 1: Velvet emerald Sierra cushion moss pillows with micro-tuft gametophyte relief."""
    _clear_scene()
    scene = bpy.context.scene
    _enable_optix(scene)
    rng = np.random.default_rng(seed + 20)

    gn = 256
    lin = np.linspace(0.0, 1.0, gn, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")

    # Periodic cushion-moss pillows (Worley dome cells!) + plush fuzzy micro-tufts
    nx, ny = 8, 8
    pu = ((np.arange(nx * ny) % nx) + 0.15 + rng.uniform(0.0, 0.70, nx * ny)).astype(np.float32) / nx
    pv = ((np.arange(nx * ny) // nx) + 0.15 + rng.uniform(0.0, 0.70, nx * ny)).astype(np.float32) / ny
    d1 = np.full((gn, gn), 1e9, np.float32)
    for i in range(nx * ny):
        du = np.minimum(np.abs(uu - pu[i]), 1.0 - np.abs(uu - pu[i]))
        dv = np.minimum(np.abs(vv - pv[i]), 1.0 - np.abs(vv - pv[i]))
        d1 = np.minimum(d1, np.sqrt(du * du + dv * dv))

    pillows = np.clip(1.0 - (d1 / 0.105) ** 1.65, 0.0, 1.0)
    macro = _periodic_fbm_2d(uu, vv, [(3, 3, 0.55), (7, 7, 0.30), (15, 15, 0.15)], rng) * 0.5 + 0.5
    tufts = _periodic_fbm_2d(uu, vv, [(28, 28, 0.55), (56, 56, 0.32), (96, 96, 0.18)], rng) * 0.5 + 0.5
    z = (0.026 * pillows + 0.010 * macro + 0.0055 * tufts).astype(np.float32)

    # Rich moody deep Sierra forest moss (NEVER bright lawn/astroturf green!)
    t_crown = np.clip(0.58 * pillows + 0.27 * macro + 0.15 * tufts, 0.0, 1.0)[:, :, None]
    c_dark = np.array([0.015, 0.034, 0.008], np.float32)
    c_mid  = np.array([0.030, 0.064, 0.013], np.float32)
    c_tip  = np.array([0.056, 0.098, 0.019], np.float32)
    col = np.where(t_crown < 0.55, c_dark + (c_mid - c_dark) * (t_crown / 0.55), c_mid + (c_tip - c_mid) * ((t_crown - 0.55) / 0.45))
    rgh = np.clip(0.90 + 0.07 * (1.0 - pillows) + 0.03 * tufts, 0.88, 0.98).astype(np.float32)

    bed = _make_padded_ground_bed(gn, 28, tile_s, z, col, rgh, "MossBed")
    return _ortho_bake_tile_4passes(scene, [bed], res, tile_s, 0.0, 0.044, out_dir, "moss", ao_dist=0.065)


def _bake_cobble_or_gravel_tile(
    out_dir: Path,
    res: int,
    seed: int,
    wet: bool,
    tile_s: float = 1.40,
) -> dict[str, str]:
    """Layer 2 (wet stream cobbles) or Layer 3 (dry Sierra decomposed granite gravel)."""
    _clear_scene()
    scene = bpy.context.scene
    _enable_optix(scene)
    rng = np.random.default_rng(seed + (30 if wet else 40))

    gn = 192
    lin = np.linspace(0.0, 1.0, gn, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    h_sand = _periodic_fbm_2d(uu, vv, [(3, 3, 0.008), (8, 8, 0.004), (24, 24, 0.0018)], rng)
    grain = np.clip(_periodic_fbm_2d(uu, vv, [(18, 18, 0.5), (42, 42, 0.35), (78, 78, 0.25)], rng) * 0.5 + 0.5, 0.0, 1.0)
    if wet:
        # Wet dark granitic creek sand (glossy low roughness 0.16-0.28!)
        c_sand = np.array([0.052, 0.048, 0.042], np.float32) * (1.0 - grain[:, :, None]) + np.array([0.115, 0.105, 0.092], np.float32) * grain[:, :, None]
        r_sand = np.clip(0.18 + 0.10 * grain, 0.14, 0.30).astype(np.float32)
    else:
        # Dry pale decomposed Sierra granodiorite grit (feldspar + quartz + biotite speckles)
        c_sand = np.array([0.165, 0.150, 0.132], np.float32) * (1.0 - grain[:, :, None]) + np.array([0.320, 0.295, 0.262], np.float32) * grain[:, :, None]
        r_sand = np.clip(0.76 + 0.14 * grain, 0.72, 0.92).astype(np.float32)
    bed = _make_padded_ground_bed(gn, 24, tile_s, h_sand, c_sand, r_sand, "CobbleSandBed")

    bm = bmesh.new()
    cl = bm.loops.layers.color.new("SurfCol")
    rl = bm.loops.layers.color.new("SurfRough")

    # Place 3D rounded river cobbles (wet) or angular granite scree pebbles (dry)
    n_large = 115 if wet else 95
    n_small = 260 if wet else 340
    for is_large, count in [(True, n_large), (False, n_small)]:
        for _ in range(count):
            x = float(rng.uniform(0.0, tile_s))
            y = float(rng.uniform(0.0, tile_s))
            yaw = float(rng.uniform(0.0, 6.28))
            if is_large:
                rx = float(rng.uniform(0.042, 0.095)) if wet else float(rng.uniform(0.026, 0.064))
                ry = rx * float(rng.uniform(0.62, 0.92))
                rz = rx * float(rng.uniform(0.36, 0.56))
            else:
                rx = float(rng.uniform(0.014, 0.034))
                ry = rx * float(rng.uniform(0.65, 0.95))
                rz = rx * float(rng.uniform(0.42, 0.64))
            z0 = float(h_sand[int((y / tile_s % 1.0) * gn) % gn, int((x / tile_s % 1.0) * gn) % gn]) + rz * 0.25

            # Sierra granite rock palette: pale granodiorite, warm buff-quartz, dark diorite/biotite cobbles
            v = float(rng.uniform(0.08, 0.22)) if wet else float(rng.uniform(0.22, 0.44))
            tint = float(rng.uniform(-0.02, 0.03))
            col = (min(1.0, v + tint), min(1.0, v + tint * 0.4), max(0.02, v - tint * 0.6), 1.0)
            rgh = float(rng.uniform(0.14, 0.28)) if wet else float(rng.uniform(0.66, 0.84))
            ang = 0.14 if wet else 0.30  # river-tumbled smooth vs angular scree

            for ox, oy in _wrap_offsets(x, y, tile_s, rx * 1.25):
                _add_pebble_3d(bm, cl, rl, mathutils.Vector((x + ox, y + oy, z0)), (rx, ry, rz), yaw, ang, col, rgh, rng)

    me = bpy.data.meshes.new("CobblesMesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("CobblesObj", me)
    scene.collection.objects.link(obj)

    prefix = "wet_cobble" if wet else "granite_gravel"
    return _ortho_bake_tile_4passes(scene, [bed, obj], res, tile_s, -0.014, 0.056, out_dir, prefix, ao_dist=0.075)


# ==============================================================================
# PART 2: 3D WESTERN SWORD FERN & SIERRA SEDGE/BUNCHGRASS BOTANICAL ATLAS
# ==============================================================================

def _build_sword_fern_3d(cx: float, cy: float, seed: int) -> bpy.types.Object:
    """True 3D Western Sword Fern (Polystichum munitum) frond with 32 pairs of auricled serrated leaflets."""
    rng = np.random.default_rng(seed + 501)
    bm = bmesh.new()
    cl = bm.loops.layers.color.new("SurfCol")
    rl = bm.loops.layers.color.new("SurfRough")

    frond_len = 0.88
    y0 = cy - 0.45
    # Central scaly woody rachis (stem)
    n_r = 26
    r_rings = []
    for i in range(n_r):
        t = i / (n_r - 1)
        ry = y0 + t * frond_len
        rx = cx + 0.016 * math.sin(math.pi * t * 1.15)
        rz = 0.012 * math.sin(math.pi * t)
        rad = 0.0052 * (1.0 - 0.78 * t)
        ring = []
        for s in range(6):
            a = 2.0 * math.pi * s / 6.0
            ring.append(bm.verts.new((rx + rad * math.cos(a), ry, rz + rad * math.sin(a))))
        r_rings.append(ring)
    r_col = (0.068, 0.095, 0.028, 1.0)
    r_rgh = (0.62, 0.62, 0.62, 1.0)
    for i in range(n_r - 1):
        for s in range(6):
            sn = (s + 1) % 6
            f = bm.faces.new((r_rings[i][s], r_rings[i][sn], r_rings[i + 1][sn], r_rings[i + 1][s]))
            f.smooth = True
            for lp in f.loops:
                lp[cl] = r_col
                lp[rl] = r_rgh

    # 30 pairs of alternating serrated lanceolate pinnae (leaflets) with classic basal "sword hilt" lobe!
    n_pairs = 30
    for p_i in range(n_pairs):
        t = 0.11 + 0.86 * (p_i / (n_pairs - 1))
        # Natural lanceolate frond envelope (widest at t ~ 0.36, gracefully tapering to apex!)
        env = math.sin(math.pi * ((t - 0.06) / 0.94) ** 0.72)
        p_len = 0.185 * max(0.14, env) * float(rng.uniform(0.92, 1.06))
        p_wid = 0.0175 * (0.45 + 0.55 * env)
        base_y = y0 + t * frond_len
        base_x = cx + 0.016 * math.sin(math.pi * t * 1.15)
        base_z = 0.012 * math.sin(math.pi * t)

        for sgn in (-1.0, 1.0):
            # Subtle alternate offset along rachis
            by = base_y + (0.006 if sgn > 0 else 0.0)
            sweep = math.radians(14.0 + 26.0 * t + float(rng.uniform(-3.0, 3.0)))
            dx = sgn * math.cos(sweep)
            dy = math.sin(sweep)
            px, py = -dy * sgn, dx * sgn  # points toward frond apex (+y-ish)

            # Slight richer lush green at mid-frond, brighter young lime-emerald at apex tip
            c_base = (0.028 + 0.020 * t, 0.088 + 0.042 * t, 0.016 + 0.008 * t, 1.0)
            c_tip  = (0.055 + 0.026 * t, 0.135 + 0.046 * t, 0.024 + 0.010 * t, 1.0)
            # Velvety natural botanical sword-fern cuticle (zero bluish plastic sky glare!)
            r_leaf = (0.66, 0.66, 0.66, 1.0)

            segs = 6
            rows = []
            for k in range(segs + 1):
                tk = k / segs
                # Slight forward sickle curve + sword-hilt basal thumb auricle at k == 1!
                dist = tk * p_len
                curve_y = 0.012 * (tk * tk) * p_len
                # Serrated leaflet width modulation
                serr = 1.0 + 0.14 * math.sin(tk * 16.0)
                w_upper = p_wid * (1.0 - 0.85 * (tk ** 1.35)) * serr * (1.55 if k == 1 else 1.0)
                w_lower = p_wid * (1.0 - 0.85 * (tk ** 1.35)) * serr * 0.78
                lx = base_x + dx * dist
                ly = by + dy * dist + curve_y
                lz = base_z + 0.006 * math.sin(math.pi * tk) + 0.004 * (1.0 - tk)
                if k == segs:
                    rows.append((bm.verts.new((lx, ly, lz)),))
                else:
                    # 3D V-trough midrib for realistic cylindrical leaf specular glint!
                    vl = bm.verts.new((lx - px * w_lower, ly - py * w_lower, lz + 0.0022))
                    vc = bm.verts.new((lx, ly, lz - 0.0010))
                    vu = bm.verts.new((lx + px * w_upper, ly + py * w_upper, lz + 0.0022))
                    rows.append((vl, vc, vu))

            for k in range(segs):
                tk0, tk1 = k / segs, (k + 1) / segs
                c0 = tuple(c_base[j] * (1.0 - tk0) + c_tip[j] * tk0 for j in range(4))
                c1 = tuple(c_base[j] * (1.0 - tk1) + c_tip[j] * tk1 for j in range(4))
                if k < segs - 1:
                    l0, m0, u0 = rows[k]
                    l1, m1, u1 = rows[k + 1]
                    for f in (bm.faces.new((l0, m0, m1, l1)), bm.faces.new((m0, u0, u1, m1))):
                        f.smooth = True
                        for lp in f.loops:
                            lp[cl] = c0 if lp.vert in (l0, m0, u0) else c1
                            lp[rl] = r_leaf
                else:
                    l0, m0, u0 = rows[k]
                    vt = rows[k + 1][0]
                    for f in (bm.faces.new((l0, m0, vt)), bm.faces.new((m0, u0, vt))):
                        f.smooth = True
                        for lp in f.loops:
                            lp[cl] = c1 if lp.vert == vt else c0
                            lp[rl] = r_leaf

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("SwordFernMesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("SwordFern3D", me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _build_sierra_sedge_3d(cx: float, cy: float, seed: int) -> bpy.types.Object:
    """True 3D Sierra Creekbank Sedge & Bunchgrass fountain (96 arching slender green & golden blades)."""
    rng = np.random.default_rng(seed + 601)
    bm = bmesh.new()
    cl = bm.loops.layers.color.new("SurfCol")
    rl = bm.loops.layers.color.new("SurfRough")

    y0 = cy - 0.44
    n_blades = 96
    for i in range(n_blades):
        bx = cx + float(rng.uniform(-0.055, 0.055))
        bz = float(rng.uniform(-0.025, 0.025))
        # Fan gracefully outward while staying strictly inside right atlas half [0.02, 0.48]!
        fan = float(rng.uniform(-0.46, 0.46))
        blen = float(rng.uniform(0.42, 0.72)) * (1.0 - 0.25 * abs(fan))
        bwid = float(rng.uniform(0.0040, 0.0068))
        arch = float(rng.uniform(0.22, 0.48)) * (1.0 if fan >= 0 else -1.0)
        is_dry = rng.random() < 0.26
        if is_dry:
            c_base = (0.14, 0.11, 0.045, 1.0)
            c_tip  = (0.28, 0.21, 0.088, 1.0)
            r_b = (0.68, 0.68, 0.68, 1.0)
        else:
            v = float(rng.uniform(0.82, 1.18))
            c_base = (0.036 * v, 0.085 * v, 0.018 * v, 1.0)
            c_tip  = (0.082 * v, 0.145 * v, 0.030 * v, 1.0)
            r_b = (0.46, 0.46, 0.46, 1.0)

        segs = 7
        rows = []
        px, py, pz = bx, y0, bz
        ang = math.pi * 0.5 - fan
        for k in range(segs + 1):
            tk = k / segs
            w = bwid * (1.0 - 0.90 * (tk ** 1.4))
            tx, ty = math.cos(ang), math.sin(ang)
            nx, ny = -ty, tx
            if k == segs:
                rows.append((bm.verts.new((px, py, pz)),))
            else:
                vl = bm.verts.new((px - nx * w, py - ny * w, pz))
                vc = bm.verts.new((px, py, pz + w * 0.65))
                vr = bm.verts.new((px + nx * w, py + ny * w, pz))
                rows.append((vl, vc, vr))
            px += tx * (blen / segs)
            py += ty * (blen / segs)
            pz += 0.004 * math.sin(math.pi * tk)
            ang -= arch * (0.22 + 0.78 * tk) / segs

        for k in range(segs):
            tk0, tk1 = k / segs, (k + 1) / segs
            c0 = tuple(c_base[j] * (1.0 - tk0) + c_tip[j] * tk0 for j in range(4))
            c1 = tuple(c_base[j] * (1.0 - tk1) + c_tip[j] * tk1 for j in range(4))
            if k < segs - 1:
                l0, m0, r0 = rows[k]
                l1, m1, r1 = rows[k + 1]
                for f in (bm.faces.new((l0, m0, m1, l1)), bm.faces.new((m0, r0, r1, m1))):
                    f.smooth = True
                    for lp in f.loops:
                        lp[cl] = c0 if lp.vert in (l0, m0, r0) else c1
                        lp[rl] = r_b
            else:
                l0, m0, r0 = rows[k]
                vt = rows[k + 1][0]
                for f in (bm.faces.new((l0, m0, vt)), bm.faces.new((m0, r0, vt))):
                    f.smooth = True
                    for lp in f.loops:
                        lp[cl] = c1 if lp.vert == vt else c0
                        lp[rl] = r_b

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("SierraSedgeMesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("SierraSedge3D", me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _render_understory_atlas(out_dir: Path, res: int, seed: int) -> dict[str, str]:
    """Orthographic OPTIX render of 3D Western Sword Fern (left) + Sierra Sedge/Bunchgrass (right)."""
    _clear_scene()
    scene = bpy.context.scene
    _enable_optix(scene)
    scene.display_settings.display_device = "sRGB"

    fern = _build_sword_fern_3d(-0.26, 0.0, seed)
    sedge = _build_sierra_sedge_3d(0.26, 0.0, seed)
    objs = [fern, sedge]

    cam_d = bpy.data.cameras.new("UnderstoryCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 1.0
    cam_d.clip_start = 0.05
    cam_d.clip_end = 10.0
    cam_o = bpy.data.objects.new("UnderstoryCam", cam_d)
    cam_o.location = (0.0, 0.0, 2.0)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    def _assign(mat: bpy.types.Material) -> None:
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(mat)

    def _attr_mat(name: str) -> bpy.types.Material:
        m = bpy.data.materials.new(f"UEmit_{name}")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        att = nt.nodes.new("ShaderNodeAttribute")
        att.attribute_name = name
        nt.links.new(att.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _norm_mat() -> bpy.types.Material:
        m = bpy.data.materials.new("UNorm")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        neg = nt.nodes.new("ShaderNodeVectorMath")
        neg.operation = "SCALE"
        neg.inputs["Scale"].default_value = -1.0
        nt.links.new(geom.outputs["Normal"], neg.inputs[0])
        mn = nt.nodes.new("ShaderNodeMix")
        mn.data_type = "VECTOR"
        nt.links.new(geom.outputs["Backfacing"], mn.inputs["Factor"])
        nt.links.new(geom.outputs["Normal"], mn.inputs[4])
        nt.links.new(neg.outputs["Vector"], mn.inputs[5])
        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.inputs["Scale"].default_value = 0.5
        nt.links.new(mn.outputs[1], sc.inputs[0])
        ad = nt.nodes.new("ShaderNodeVectorMath")
        ad.operation = "ADD"
        ad.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(sc.outputs["Vector"], ad.inputs[0])
        nt.links.new(ad.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _ao_mat() -> bpy.types.Material:
        m = bpy.data.materials.new("UAO")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 12
        ao.inputs["Distance"].default_value = 0.14
        nt.links.new(ao.outputs["AO"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {"tris": sum(len(o.data.polygons) for o in objs)}

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    _assign(_attr_mat("SurfCol"))
    scene.cycles.samples = 16
    p_alb = out_dir / "understory_albedo_rgba.png"
    scene.render.filepath = str(p_alb)
    bpy.ops.render.render(write_still=True)
    paths["albedo_rgba"] = str(p_alb)

    scene.view_settings.view_transform = "Raw"
    _assign(_norm_mat())
    scene.cycles.samples = 8
    p_nrm = out_dir / "understory_normal_raw.png"
    scene.render.filepath = str(p_nrm)
    bpy.ops.render.render(write_still=True)
    paths["normal_raw"] = str(p_nrm)

    _assign(_ao_mat())
    scene.cycles.samples = 6
    p_ao = out_dir / "understory_ao_raw.png"
    scene.render.filepath = str(p_ao)
    bpy.ops.render.render(write_still=True)
    paths["ao_raw"] = str(p_ao)

    _assign(_attr_mat("SurfRough"))
    scene.cycles.samples = 4
    p_rgh = out_dir / "understory_rough_raw.png"
    scene.render.filepath = str(p_rgh)
    bpy.ops.render.render(write_still=True)
    paths["rough_raw"] = str(p_rgh)

    return paths


def _bake_river_rock_tile(out_dir: Path, res: int, seed: int, tile_s: float = 0.60) -> dict[str, str]:
    """Bake a seamless wet river-polished Sierra granodiorite surface tile for individual 3D creek cobbles."""
    _clear_scene()
    scene = bpy.context.scene
    _enable_optix(scene)
    rng = np.random.default_rng(seed + 55)
    gn = 192
    lin = np.linspace(0.0, 1.0, gn, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    z = _periodic_fbm_2d(uu, vv, [(3, 3, 0.004), (8, 8, 0.002), (18, 18, 0.001)], rng)
    mottle = np.clip(_periodic_fbm_2d(uu, vv, [(2, 2, 0.45), (6, 6, 0.30), (14, 14, 0.20)], rng) * 0.5 + 0.5, 0.0, 1.0)
    c_dark = np.array([0.072, 0.070, 0.066], np.float32)
    c_mid  = np.array([0.165, 0.158, 0.148], np.float32)
    col = c_dark * (1.0 - mottle[:, :, None]) + c_mid * mottle[:, :, None]
    rgh = np.clip(0.18 + 0.14 * mottle, 0.14, 0.34).astype(np.float32)
    bed = _make_padded_ground_bed(gn, 24, tile_s, z, col, rgh, "RiverRockBed")
    return _ortho_bake_tile_4passes(scene, [bed], res, tile_s, -0.010, 0.012, out_dir, "river_rock", ao_dist=0.04)


def _build_creek_shrub_3d(seed: int) -> bpy.types.Object:
    """True 3D Sierra Creek Dogwood / Red-Osier Broadleaf Shrub Spray (woody fork + ~56 veined 3D oval leaves)."""
    rng = np.random.default_rng(seed + 707)
    bm = bmesh.new()
    cl = bm.loops.layers.color.new("SurfCol")
    rl = bm.loops.layers.color.new("SurfRough")

    def _add_twig(p0, d0, length, bend, r0, r1, steps=8):
        pts, rads = [], []
        cur = mathutils.Vector(p0)
        d = mathutils.Vector(d0).normalized()
        for i in range(steps + 1):
            t = i / steps
            pts.append(cur.copy())
            rads.append(r0 * (1 - t) + r1 * t)
            d = (mathutils.Matrix.Rotation(bend / steps, 3, "Z") @ d).normalized()
            cur = cur + d * (length / steps)
        # Build smooth 6-sided reddish-brown woody twig
        rings = []
        for i in range(len(pts)):
            tang = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            side = tang.cross(mathutils.Vector((0, 0, 1))).normalized()
            up = side.cross(tang).normalized()
            ring = [bm.verts.new(pts[i] + (side * math.cos(a) + up * math.sin(a)) * rads[i])
                    for a in (2 * math.pi * k / 6.0 for k in range(6))]
            rings.append(ring)
        w_col = (0.095, 0.042, 0.028, 1.0)  # classic reddish creek-dogwood stem!
        w_rgh = (0.84, 0.84, 0.84, 1.0)
        for i in range(len(pts) - 1):
            for s in range(6):
                sn = (s + 1) % 6
                f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
                f.smooth = True
                for lp in f.loops:
                    lp[cl] = w_col
                    lp[rl] = w_rgh
        return pts

    def _add_oval_leaf(origin, direction, length, width, col_b, col_t):
        d = direction.normalized()
        side = d.cross(mathutils.Vector((0, 0, 1)))
        if side.length < 1e-4:
            side = mathutils.Vector((1, 0, 0))
        side.normalize()
        up = side.cross(d).normalized()
        segs = 5
        rows = []
        for i in range(segs + 1):
            t = i / segs
            # Pointed oval leaf silhouette (Cornus sericea / Creek Dogwood!)
            w = width * math.sin(math.pi * (t ** 0.78))
            arch = 0.008 * math.sin(math.pi * t) - 0.006 * (t * t)
            c_p = origin + d * (t * length) + up * arch
            if i == 0 or i == segs:
                rows.append((bm.verts.new(c_p),))
            else:
                vl = bm.verts.new(c_p - side * w + up * (0.0035 * w / max(width, 1e-4)))
                vc = bm.verts.new(c_p - up * 0.0018)  # 3D V-midrib trough!
                vr = bm.verts.new(c_p + side * w + up * (0.0035 * w / max(width, 1e-4)))
                rows.append((vl, vc, vr))
        l_rgh = (0.58, 0.58, 0.58, 1.0)
        for i in range(segs):
            c0 = tuple(col_b[j] * (1 - i / segs) + col_t[j] * (i / segs) for j in range(4))
            c1 = tuple(col_b[j] * (1 - (i + 1) / segs) + col_t[j] * ((i + 1) / segs) for j in range(4))
            if i == 0:
                v0 = rows[0][0]
                l1, m1, r1 = rows[1]
                for f in (bm.faces.new((v0, l1, m1)), bm.faces.new((v0, m1, r1))):
                    f.smooth = True
                    for lp in f.loops:
                        lp[cl] = c0 if lp.vert == v0 else c1
                        lp[rl] = l_rgh
            elif i == segs - 1:
                l0, m0, r0 = rows[i]
                vt = rows[i + 1][0]
                for f in (bm.faces.new((l0, vt, m0)), bm.faces.new((m0, vt, r0))):
                    f.smooth = True
                    for lp in f.loops:
                        lp[cl] = c1 if lp.vert == vt else c0
                        lp[rl] = l_rgh
            else:
                l0, m0, r0 = rows[i]
                l1, m1, r1 = rows[i + 1]
                for f in (bm.faces.new((l0, l1, m1, m0)), bm.faces.new((m0, m1, r1, r0))):
                    f.smooth = True
                    for lp in f.loops:
                        lp[cl] = c0 if lp.vert in (l0, m0, r0) else c1
                        lp[rl] = l_rgh

    # Main woody shoot + 6 diverging lateral twigs fitting cleanly inside [-0.46, +0.46]^2
    main_pts = _add_twig((0.0, -0.44, -0.01), (0.02, 1.0, 0.02), 0.72, -0.14, 0.0085, 0.0032, 10)
    all_twigs = [main_pts]
    for frac, yaw, blen in [(0.24, -0.72, 0.34), (0.32, 0.68, 0.35), (0.48, -0.58, 0.30), (0.56, 0.56, 0.28), (0.72, -0.44, 0.22), (0.76, 0.42, 0.20)]:
        idx = min(len(main_pts) - 2, max(1, int(frac * (len(main_pts) - 1))))
        md = (main_pts[idx + 1] - main_pts[idx]).normalized()
        sd = mathutils.Matrix.Rotation(yaw, 3, "Z") @ md
        all_twigs.append(_add_twig(main_pts[idx], sd, blen, yaw * 0.22, 0.0052, 0.0024, 7))

    # Populate opposite pairs of veined broadleaf leaves along all twigs!
    for tw in all_twigs:
        n_pairs = 5 if len(tw) > 8 else 4
        for p_i in range(n_pairs):
            t = 0.28 + 0.68 * (p_i / max(1, n_pairs - 1))
            idx = min(len(tw) - 2, int(t * (len(tw) - 1)))
            pos = tw[idx]
            tang = (tw[idx + 1] - tw[idx]).normalized()
            for sgn in (-1.0, 1.0):
                yaw = sgn * float(rng.uniform(0.55, 1.12))
                ldir = mathutils.Matrix.Rotation(yaw, 3, "Z") @ tang
                ldir.z += float(rng.uniform(-0.14, 0.22))
                llen = float(rng.uniform(0.085, 0.135)) * (1.0 - 0.22 * t)
                lwid = llen * float(rng.uniform(0.28, 0.36))
                # Natural Sierra creek dogwood leaves: deep sunlit forest-green + ~12% subtle warm russet/bronze autumn edge!
                if rng.random() < 0.12:
                    cb = (0.095, 0.085, 0.026, 1.0); ct = (0.165, 0.068, 0.028, 1.0)
                else:
                    v = float(rng.uniform(0.84, 1.18))
                    cb = (0.036 * v, 0.082 * v, 0.018 * v, 1.0)
                    ct = (0.072 * v, 0.135 * v, 0.028 * v, 1.0)
                _add_oval_leaf(pos, ldir, llen, lwid, cb, ct)
        # Terminal leaf at twig tip
        _add_oval_leaf(tw[-1], (tw[-1] - tw[-2]).normalized(), 0.095, 0.032, (0.042, 0.095, 0.020, 1.0), (0.085, 0.152, 0.032, 1.0))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("CreekShrubMesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("CreekShrub3D", me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _render_shrub_atlas(out_dir: Path, res: int, seed: int) -> dict[str, str]:
    """Orthographic OPTIX render of 3D Broadleaf Sierra Creek Dogwood Shrub spray."""
    _clear_scene()
    scene = bpy.context.scene
    _enable_optix(scene)
    scene.display_settings.display_device = "sRGB"

    shrub = _build_creek_shrub_3d(seed)
    cam_d = bpy.data.cameras.new("ShrubCam")
    cam_d.type = "ORTHO"; cam_d.ortho_scale = 1.0; cam_d.clip_start = 0.05; cam_d.clip_end = 10.0
    cam_o = bpy.data.objects.new("ShrubCam", cam_d)
    cam_o.location = (0.0, 0.0, 2.0)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    scene.render.resolution_x = res; scene.render.resolution_y = res; scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"; scene.render.image_settings.color_depth = "8"

    def _assign(m):
        shrub.data.materials.clear()
        shrub.data.materials.append(m)

    def _attr(aname):
        m = bpy.data.materials.new(f"S_{aname}"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
        att = nt.nodes.new("ShaderNodeAttribute"); att.attribute_name = aname
        nt.links.new(att.outputs["Color"], em.inputs["Color"]); nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _nrm():
        m = bpy.data.materials.new("S_Nrm"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission"); geom = nt.nodes.new("ShaderNodeNewGeometry")
        neg = nt.nodes.new("ShaderNodeVectorMath"); neg.operation = "SCALE"; neg.inputs["Scale"].default_value = -1.0
        nt.links.new(geom.outputs["Normal"], neg.inputs[0])
        mn = nt.nodes.new("ShaderNodeMix"); mn.data_type = "VECTOR"
        nt.links.new(geom.outputs["Backfacing"], mn.inputs["Factor"]); nt.links.new(geom.outputs["Normal"], mn.inputs[4]); nt.links.new(neg.outputs["Vector"], mn.inputs[5])
        sc = nt.nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"; sc.inputs["Scale"].default_value = 0.5; nt.links.new(mn.outputs[1], sc.inputs[0])
        ad = nt.nodes.new("ShaderNodeVectorMath"); ad.operation = "ADD"; ad.inputs[1].default_value = (0.5, 0.5, 0.5); nt.links.new(sc.outputs["Vector"], ad.inputs[0])
        nt.links.new(ad.outputs["Vector"], em.inputs["Color"]); nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _ao():
        m = bpy.data.materials.new("S_AO"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.samples = 12; ao.inputs["Distance"].default_value = 0.14
        nt.links.new(ao.outputs["AO"], em.inputs["Color"]); nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {"tris": len(shrub.data.polygons)}
    scene.view_settings.view_transform = "Standard"; scene.view_settings.look = "None"
    _assign(_attr("SurfCol")); scene.cycles.samples = 16
    p_alb = out_dir / "shrub_albedo_rgba.png"; scene.render.filepath = str(p_alb); bpy.ops.render.render(write_still=True); paths["albedo_rgba"] = str(p_alb)
    scene.view_settings.view_transform = "Raw"
    _assign(_nrm()); scene.cycles.samples = 8
    p_nrm = out_dir / "shrub_normal_raw.png"; scene.render.filepath = str(p_nrm); bpy.ops.render.render(write_still=True); paths["normal_raw"] = str(p_nrm)
    _assign(_ao()); scene.cycles.samples = 6
    p_ao = out_dir / "shrub_ao_raw.png"; scene.render.filepath = str(p_ao); bpy.ops.render.render(write_still=True); paths["ao_raw"] = str(p_ao)
    _assign(_attr("SurfRough")); scene.cycles.samples = 4
    p_rgh = out_dir / "shrub_rough_raw.png"; scene.render.filepath = str(p_rgh); bpy.ops.render.render(write_still=True); paths["rough_raw"] = str(p_rgh)
    return paths


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    res_path = Path(argv[1])

    out_dir = Path(cfg["out_dir"])
    tile_res = int(cfg.get("tile_res", 1024))
    atlas_res = int(cfg.get("atlas_res", 2048))
    seed = int(cfg.get("seed", 101))

    t0 = time.perf_counter()
    duff = _bake_pine_duff_tile(out_dir / "tiles", tile_res, seed)
    moss = _bake_moss_tile(out_dir / "tiles", tile_res, seed)
    wet_cob = _bake_cobble_or_gravel_tile(out_dir / "tiles", tile_res, seed, wet=True)
    dry_grv = _bake_cobble_or_gravel_tile(out_dir / "tiles", tile_res, seed, wet=False)
    riv_rck = _bake_river_rock_tile(out_dir / "tiles", tile_res // 2, seed)
    under = _render_understory_atlas(out_dir / "atlas", atlas_res, seed)
    shrub = _render_shrub_atlas(out_dir / "atlas", min(1024, atlas_res), seed)

    res = {
        "seed": seed,
        "tile_res": tile_res,
        "atlas_res": atlas_res,
        "wall_s": round(time.perf_counter() - t0, 2),
        "pine_duff": duff,
        "moss": moss,
        "wet_cobble": wet_cob,
        "granite_gravel": dry_grv,
        "river_rock": riv_rck,
        "understory": under,
        "shrub": shrub,
    }
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
