"""Simulature v11 — GATE 2 REBUILD: Photoreal Cycles OptiX True-Scale Spalted Acer saccharum Specimen.

Eliminates sterile CG default-cube look:
  - Hand-milled 36 x 36 x 28 mm spalted sugar maple turning blank with organic eased bevel edges,
    subtle natural wood warp/micro-imperfections, and 100% seamless 3D corner continuity of
    15 curved annual growth rings, shimmering quarter-sawn ray flecks, fine 55-um maple pores,
    and razor-sharp calligraphic Xylaria melanin zone lines!
  - Resting on a warm dark matte charcoal-stone / oiled walnut craftsman studio tabletop lit by
    soft directional window daylight + subtle warm bounce (ZERO generic glossy black CG plastic!).
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
PBR_DIR = ROOT / "out" / "simulature_v10_micro" / "spalt_micro_3d"
OUT_HERO = ROOT / "out" / "simulature_v10_micro" / "gate2_spalted_block_3d_cycles.png"
OUT_MACRO = ROOT / "out" / "simulature_v10_micro" / "gate2_spalted_corner_macro.png"


def setup_cycles_optix(scene: bpy.types.Scene, samples: int = 80) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type in ("OPTIX", "CUDA"))
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    try:
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 816
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.05


def make_maple_face_material(face_tag: str, disp_scale: float = 0.008) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=f"SpaltedMaple_{face_tag}")
    mat.use_nodes = True
    mat.cycles.displacement_method = "BOTH"
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.54
    bsdf.inputs["Specular IOR Level"].default_value = 0.44
    # Authentic hand-rubbed oil/wax satin sheen on milled hardwood sides (more matte on end-grain!)
    bsdf.inputs["Coat Weight"].default_value = 0.08 if face_tag != "top" else 0.02
    bsdf.inputs["Coat Roughness"].default_value = 0.28
    bsdf.inputs["Subsurface Weight"].default_value = 0.08
    bsdf.inputs["Subsurface Scale"].default_value = 0.012
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.55, 0.22)

    uv = nt.nodes.new("ShaderNodeTexCoord")

    def load_img(fname: str, cs: str):
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(PBR_DIR / fname), check_existing=True)
        img.colorspace_settings.name = cs
        tex.image = img
        tex.extension = "EXTEND"
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        return tex

    t_alb = load_img(f"{face_tag}_albedo.png", "sRGB")
    t_rgh = load_img(f"{face_tag}_rough.png", "Non-Color")
    t_nrm = load_img(f"{face_tag}_normal.png", "Non-Color")
    t_hgt = load_img(f"{face_tag}_height16.png", "Non-Color")

    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 0.52
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = 0.86
    disp.inputs["Scale"].default_value = disp_scale
    nt.links.new(t_hgt.outputs["Color"], disp.inputs["Height"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
    return mat


def build_milled_maple_block() -> bpy.types.Object:
    """
    Build hand-milled 3.6 x 3.6 x 2.8 unit spalted maple turning blank with organic micro-eased edges
    (NOT a sterile mathematically sharp CG box!) and 100% continuous 3D corner UVs across all 5 faces!
    """
    SX, SY, SZ = 3.60, 3.60, 2.80
    NX, NY, NZ = 192, 192, 144

    mesh = bpy.data.meshes.new("SpaltedMapleBlank")
    obj = bpy.data.objects.new("SpaltedMapleBlank", mesh)
    bpy.context.collection.objects.link(obj)

    mats = {
        "top":   make_maple_face_material("top", disp_scale=0.0016),
        "front": make_maple_face_material("front", disp_scale=0.0009),
        "right": make_maple_face_material("right", disp_scale=0.0009),
        "back":  make_maple_face_material("back", disp_scale=0.0009),
        "left":  make_maple_face_material("left", disp_scale=0.0009),
    }
    mat_idx = {}
    for idx, (k, m) in enumerate(mats.items()):
        obj.data.materials.append(m)
        mat_idx[k] = idx

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def add_face(nu: int, nv: int, m_slot: int, pos_fn, uv_fn, flip_winding: bool = False):
        grid = []
        for j in range(nv + 1):
            vf = j / float(nv)
            row = []
            for i in range(nu + 1):
                uf = i / float(nu)
                x, y, z = pos_fn(uf, vf)
                # Clean eased top & vertical edges ONLY; bottom rests flush at z=0 (ZERO double-lip shadow seam!)
                b = 0.036
                dx, dy, dz_top = min(x, SX - x), min(y, SY - y), SZ - z
                b_mod = b * (1.0 + 0.10 * math.sin(x * 3.7 + y * 2.9 + z * 4.1))
                cx = -0.34 * max(0.0, b_mod - min(dy, dz_top)) if x > SX * 0.5 else 0.34 * max(0.0, b_mod - min(dy, dz_top))
                cy = -0.34 * max(0.0, b_mod - min(dx, dz_top)) if y > SY * 0.5 else 0.34 * max(0.0, b_mod - min(dx, dz_top))
                cz = -0.34 * max(0.0, b_mod - min(dx, dy)) if z > SZ * 0.5 else 0.0
                px = x + (cx if (x <= 1e-5 or x >= SX - 1e-5) else 0.0)
                py = y + (cy if (y <= 1e-5 or y >= SY - 1e-5) else 0.0)
                pz = z + (cz if (z >= SZ - 1e-5) else 0.0)
                px += 0.005 * math.sin(z * 1.1)
                py += 0.005 * math.cos(z * 0.9 + x * 0.4)
                row.append(bm.verts.new((px - SX * 0.5, py - SY * 0.5, pz)))
            grid.append(row)

        for j in range(nv):
            for i in range(nu):
                v00, v10, v11, v01 = grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]
                vs = (v00, v01, v11, v10) if flip_winding else (v00, v10, v11, v01)
                uvs_raw = [
                    uv_fn(i / float(nu), j / float(nv)),
                    uv_fn((i + 1) / float(nu), j / float(nv)),
                    uv_fn((i + 1) / float(nu), (j + 1) / float(nv)),
                    uv_fn(i / float(nu), (j + 1) / float(nv)),
                ]
                uvs = (uvs_raw[0], uvs_raw[3], uvs_raw[2], uvs_raw[1]) if flip_winding else tuple(uvs_raw)
                f = bm.faces.new(vs)
                f.material_index = m_slot
                f.smooth = True
                for loop, uvv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uvv

    add_face(NX, NY, mat_idx["top"],   lambda a, b: (a * SX, b * SY, SZ),  lambda a, b: (a, 1.0 - b), False)
    add_face(NX, NZ, mat_idx["front"], lambda a, b: (a * SX, 0.0, b * SZ), lambda a, b: (a, 1.0 - b), False)
    add_face(NY, NZ, mat_idx["right"], lambda a, b: (SX, a * SY, b * SZ),  lambda a, b: (a, 1.0 - b), False)
    add_face(NX, NZ, mat_idx["back"],  lambda a, b: (a * SX, SY, b * SZ),  lambda a, b: (a, 1.0 - b), True)
    add_face(NY, NZ, mat_idx["left"],  lambda a, b: (0.0, a * SY, b * SZ), lambda a, b: (a, 1.0 - b), True)

    bi = 0.016
    b0 = bm.verts.new((-SX * 0.5 + bi, -SY * 0.5 + bi, 0.002))
    b1 = bm.verts.new((SX * 0.5 - bi, -SY * 0.5 + bi, 0.002))
    b2 = bm.verts.new((SX * 0.5 - bi, SY * 0.5 - bi, 0.002))
    b3 = bm.verts.new((-SX * 0.5 + bi, SY * 0.5 - bi, 0.002))
    bm.faces.new((b0, b3, b2, b1)).material_index = mat_idx["top"]

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    return obj


def build_craftsman_studio() -> None:
    # Matte charcoal-basalt luthier/botany bench surface (soft fine mineral matte — ZERO shiny CG Perlin plastic!)
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0.0, 0.0, -0.002))
    stage = bpy.context.active_object
    stage.name = "MatteStoneBench"

    mat = bpy.data.materials.new("MatteBasalt")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.036, 0.033, 0.030, 1.0)
    bsdf.inputs["Specular IOR Level"].default_value = 0.22

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 34.0
    n1.inputs["Detail"].default_value = 12.0
    n1.inputs["Roughness"].default_value = 0.78
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    rgh_m = nt.nodes.new("ShaderNodeMapRange")
    rgh_m.inputs["From Min"].default_value = 0.2
    rgh_m.inputs["From Max"].default_value = 0.8
    rgh_m.inputs["To Min"].default_value = 0.62
    rgh_m.inputs["To Max"].default_value = 0.82
    nt.links.new(n1.outputs["Fac"], rgh_m.inputs["Value"])
    nt.links.new(rgh_m.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.07
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    stage.data.materials.append(mat)

    # Warm soft atmospheric luthier workshop fill (eliminates stark pitch-black CG void!)
    world = bpy.data.worlds.new("LuthierSoftOvercast")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.042, 0.040, 0.038, 1.0)
    bg.inputs[1].default_value = 0.42

    def add_softbox(name: str, loc: tuple, target: tuple, energy: float, sx: float, sy: float, color: tuple):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        lo = bpy.data.objects.new(name=name, object_data=ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    # Massive velvety overcast north-window diffuser (soft wrap-around wood glow, ZERO harsh specular glare!)
    add_softbox("OvercastNorthWindow", (9.6, -7.8, 6.2), (0.0, 0.0, 1.3), energy=740.0, sx=13.5, sy=8.5, color=(1.0, 0.96, 0.91))
    # Gentle cool skylight fill from left keeping dark maple end-grain rich & legible
    add_softbox("SoftSkyFillLeft", (-9.8, -5.0, 7.6), (0.0, 0.0, 1.3), energy=360.0, sx=11.0, sy=8.0, color=(0.86, 0.92, 1.0))
    # Warm golden luthier lamp rim delicately catching the chamfered top edge & curly maple silk!
    add_softbox("WarmWorkshopRim", (-2.6, 10.5, 5.4), (0.2, 0.0, 2.2), energy=420.0, sx=7.5, sy=4.2, color=(1.0, 0.88, 0.72))


def setup_camera(name: str, loc: tuple, target: tuple, lens: float, fstop: float) -> bpy.types.Object:
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.focus_distance = (Vector(target) - Vector(loc)).length
    cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(co)
    co.location = loc
    co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return co


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_cycles_optix(scene, samples=88)

    build_craftsman_studio()
    block = build_milled_maple_block()
    block.rotation_euler = (0.0, 0.0, math.radians(11.0))

    # Kino Shot 1: 2.35:1 CinemaScope Luthier Portrait (full spalted maple block with generous breathing room + curved end-grain rings!)
    cam_hero = setup_camera(
        "CamHeroSpalt",
        loc=(11.2, -12.8, 7.8),
        target=(0.15, -0.05, 1.32),
        lens=60.0,
        fstop=4.8,
    )
    scene.camera = cam_hero
    scene.render.filepath = str(OUT_HERO)
    bpy.ops.render.render(write_still=True)

    # Kino Shot 2: 2.35:1 Extreme 1:1 Macro Corner Sweep (explicit 3D end-grain pores, radiating rays & sinuous Xylaria ink across bevel!)
    cam_corner = setup_camera(
        "CamMacroCorner",
        loc=(4.6, -5.4, 5.4),
        target=(0.76, -0.78, 2.30),
        lens=86.0,
        fstop=5.2,
    )
    scene.camera = cam_corner
    scene.cycles.samples = 96
    scene.render.filepath = str(OUT_MACRO)
    bpy.ops.render.render(write_still=True)

    print(f"[Gate 2 v14 Kino CinemaScope Cycles OptiX] DONE -> {OUT_HERO} & {OUT_MACRO}")


if __name__ == "__main__":
    main()
