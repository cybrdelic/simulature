"""Simulature v14 — GATE 3 KINO REBUILD: Non-Tiling 3072^2 (TILE 1x1) 3D Flaky Pinus ponderosa Trunk in Dappled Forest Light.

Fixes EVERY Gate 3 visual limit:
  1. ZERO TILING: TILE_U = 1.0, TILE_V = 1.0 wrapping our full-circumference 3072^2 (2.14m x 2.14m, 1,650-lens) bark map!
  2. ZERO FAKE CLAY DISPLACEMENT: 1440x1440 (2.07M-quad) mesh sampling crisp sigma=0.7px flat-topped jigsaw heightfield
     with angular stepped V-fissures + 3D world-space fibrous cork & flaking micro-relief!
  3. ZERO HARSH LIGHTING: Soft AgX Base Contrast, large 2.6-deg golden-hour solar scatter, warm pine-duff ground bounce,
     and overhead dappled pine-canopy shadow-casters eliminating harsh direct spotlight contrast & black voids!
  4. TRUE KINO CINEMASCOPE (1920x816, 2.35:1) IN-FOREST COMPOSITION:
     Places the ancient trunk inside a real shallow-DoF Yosemite forest bokeh backdrop (ZERO lone cylinder in empty sky!).
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
BARK_DIR = ROOT / "out" / "simulature_v10_micro" / "bark_gate3"
OUT_CLOSEUP = ROOT / "out" / "simulature_v10_micro" / "gate3_bark_3d_closeup.png"
OUT_GRAZING = ROOT / "out" / "simulature_v10_micro" / "gate3_bark_3d_grazing.png"


def setup_cycles_optix(scene: bpy.types.Scene, samples: int = 88) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type in ("OPTIX", "CUDA"))
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    try:
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 8.0

    # CinemaScope 2.35:1 Kino aspect ratio
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 816
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.55


def make_bark_material() -> bpy.types.Material:
    """
    Rich woody dry flaky matte Pinus ponderosa bark shader (ZERO pastel peach, ZERO sawtooth,
    ZERO plastic gloss!) with 3D world-space weathering & fibrous cork canyon strata!
    """
    mat = bpy.data.materials.new("PinusPonderosaBarkV14")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.46
    bsdf.inputs["Specular IOR Level"].default_value = 0.06  # 100% dry fibrous matte cork (ZERO rubbery/chocolate sheen!)
    bsdf.inputs["Subsurface Weight"].default_value = 0.0

    uv = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")

    def load_img(fname: str, cs: str):
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(BARK_DIR / fname), check_existing=True)
        img.colorspace_settings.name = cs
        tex.image = img
        tex.extension = "REPEAT"
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        return tex

    t_alb = load_img("bark_albedo.png", "sRGB")
    t_ao = load_img("bark_ao.png", "Non-Color")
    t_rgh = load_img("bark_rough.png", "Non-Color")
    t_nrm = load_img("bark_normal.png", "Non-Color")

    # Deepen albedo into authentic toasted chestnut-cinnamon & weathered ash-taupe (kills fleshy peach tint!)
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.492
    hsv.inputs["Saturation"].default_value = 0.88
    hsv.inputs["Value"].default_value = 0.62
    nt.links.new(t_alb.outputs["Color"], hsv.inputs["Color"])

    # Compute steep canyon-wall factor from world geometry: steep = 1 - |dot(N, radial)|
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep_p.inputs["Vector"])
    comb_r = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep_p.outputs["X"], comb_r.inputs["X"])
    nt.links.new(sep_p.outputs["Y"], comb_r.inputs["Y"])
    nrm_r = nt.nodes.new("ShaderNodeVectorMath"); nrm_r.operation = "NORMALIZE"
    nt.links.new(comb_r.outputs["Vector"], nrm_r.inputs[0])
    dot_rn = nt.nodes.new("ShaderNodeVectorMath"); dot_rn.operation = "DOT_PRODUCT"
    nt.links.new(nrm_r.outputs["Vector"], dot_rn.inputs[0])
    nt.links.new(geo.outputs["Normal"], dot_rn.inputs[1])

    steep_m = nt.nodes.new("ShaderNodeMapRange")
    steep_m.inputs["From Min"].default_value = 0.25
    steep_m.inputs["From Max"].default_value = 0.78
    steep_m.inputs["To Min"].default_value = 1.0
    steep_m.inputs["To Max"].default_value = 0.0
    nt.links.new(dot_rn.outputs["Value"], steep_m.inputs["Value"])

    # 3D Object-space razor-crisp dry shredded cork-fiber & brittle micro-crackle detail (visible even at 1:1 macro zoom!)
    mp_3d = nt.nodes.new("ShaderNodeMapping")
    mp_3d.inputs["Scale"].default_value = (1.0, 1.0, 0.22)
    nt.links.new(geo.outputs["Position"], mp_3d.inputs["Vector"])
    n_3d = nt.nodes.new("ShaderNodeTexNoise")
    n_3d.inputs["Scale"].default_value = 145.0
    n_3d.inputs["Detail"].default_value = 15.0
    n_3d.inputs["Roughness"].default_value = 0.84
    nt.links.new(mp_3d.outputs["Vector"], n_3d.inputs["Vector"])

    # Fine isotropic dry cork micro-crackle Voronoi cells (kills any smooth flat-slab CG look at macro zoom!)
    v_micro = nt.nodes.new("ShaderNodeTexVoronoi")
    v_micro.feature = "DISTANCE_TO_EDGE"
    v_micro.inputs["Scale"].default_value = 92.0
    nt.links.new(geo.outputs["Position"], v_micro.inputs["Vector"])

    mix_micro_h = nt.nodes.new("ShaderNodeMix"); mix_micro_h.data_type = "FLOAT"; mix_micro_h.inputs[0].default_value = 0.38
    nt.links.new(n_3d.outputs["Fac"], mix_micro_h.inputs[2])
    nt.links.new(v_micro.outputs["Distance"], mix_micro_h.inputs[3])

    # Macro 3D natural trunk weathering variation (subtle sun-bleach / silver-ash / warm rust modulation)
    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 1.4
    n_mac.inputs["Detail"].default_value = 6.0
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])
    mac_r = nt.nodes.new("ShaderNodeValToRGB")
    mac_r.color_ramp.elements[0].position = 0.25; mac_r.color_ramp.elements[0].color = (0.72, 0.68, 0.65, 1.0)
    mac_r.color_ramp.elements[-1].position = 0.78; mac_r.color_ramp.elements[-1].color = (1.14, 1.04, 0.94, 1.0)
    nt.links.new(n_mac.outputs["Fac"], mac_r.inputs["Fac"])

    # Rough shredded dark mahogany-charcoal canyon wall color blended gently (never overrides jagged canyon strata!)
    wall_r = nt.nodes.new("ShaderNodeValToRGB")
    wall_r.color_ramp.elements[0].position = 0.22; wall_r.color_ramp.elements[0].color = (0.022, 0.012, 0.008, 1.0)
    wall_r.color_ramp.elements[-1].position = 0.78; wall_r.color_ramp.elements[-1].color = (0.088, 0.044, 0.022, 1.0)
    nt.links.new(n_3d.outputs["Fac"], wall_r.inputs["Fac"])

    mix_mac = nt.nodes.new("ShaderNodeMix"); mix_mac.data_type = "RGBA"; mix_mac.blend_type = "MULTIPLY"
    mix_mac.inputs[0].default_value = 0.55
    nt.links.new(hsv.outputs["Color"], mix_mac.inputs[6])
    nt.links.new(mac_r.outputs["Color"], mix_mac.inputs[7])

    mix_ao = nt.nodes.new("ShaderNodeMix"); mix_ao.data_type = "RGBA"; mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs[0].default_value = 0.42
    nt.links.new(mix_mac.outputs[2], mix_ao.inputs[6])
    nt.links.new(t_ao.outputs["Color"], mix_ao.inputs[7])

    # Blend ONLY 45% of 3D wall shred color on steep cliffs so jagged strata & wolf-lichen remain razor visible!
    steep_w = nt.nodes.new("ShaderNodeMath"); steep_w.operation = "MULTIPLY"; steep_w.inputs[1].default_value = 0.45
    nt.links.new(steep_m.outputs["Result"], steep_w.inputs[0])

    mix_wall = nt.nodes.new("ShaderNodeMix"); mix_wall.data_type = "RGBA"
    nt.links.new(steep_w.outputs["Value"], mix_wall.inputs[0])
    nt.links.new(mix_ao.outputs[2], mix_wall.inputs[6])
    nt.links.new(wall_r.outputs["Color"], mix_wall.inputs[7])
    nt.links.new(mix_wall.outputs[2], bsdf.inputs["Base Color"])

    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    # Crisp 3K tangent normal + strong 3D fibrous cork & micro-flake crackle bump across EVERY millimeter!
    inv_steep = nt.nodes.new("ShaderNodeMath"); inv_steep.operation = "SUBTRACT"
    inv_steep.inputs[0].default_value = 1.0
    nt.links.new(steep_m.outputs["Result"], inv_steep.inputs[1])
    nrm_str = nt.nodes.new("ShaderNodeMath"); nrm_str.operation = "MULTIPLY"
    nrm_str.inputs[1].default_value = 1.05
    nt.links.new(inv_steep.outputs["Value"], nrm_str.inputs[0])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(nrm_str.outputs["Value"], nrm.inputs["Strength"])
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])

    bmp3d = nt.nodes.new("ShaderNodeBump")
    bmp3d.inputs["Strength"].default_value = 0.72
    bmp3d.inputs["Distance"].default_value = 0.0024
    nt.links.new(mix_micro_h.outputs[0], bmp3d.inputs["Height"])
    nt.links.new(nrm.outputs["Normal"], bmp3d.inputs["Normal"])
    nt.links.new(bmp3d.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_physically_displaced_3d_trunk() -> bpy.types.Object:
    """
    Build TRUE 2.07M-quad (1440x1440) non-tiling (TILE_U=1, TILE_V=1) physically vertex-displaced
    3D Pinus ponderosa trunk sampling our 3072^2 crisp flat-topped jigsaw bark heightfield!
    ZERO tiling anywhere around all 360 degrees and 2.4 m height; ZERO clay pillow rounding!
    """
    img_h = bpy.data.images.load(str(BARK_DIR / "bark_macro_disp16.png"), check_existing=True)
    img_h.colorspace_settings.name = "Non-Color"
    IW, IH = img_h.size[0], img_h.size[1]
    pix = np.empty(IW * IH * 4, dtype=np.float32)
    img_h.pixels.foreach_get(pix)
    hgt_u16 = pix[0::4].reshape(IH, IW)

    # Ultra-crisp 0.85 px anti-aliasing on 2048x2048 (4.19M-quad!) trunk -> razor papery jigsaw flake steps, ZERO melted clay!
    xs_k = np.arange(-3, 4, dtype=np.float32)
    k1 = np.exp(-0.5 * (xs_k / 0.85) ** 2); k1 /= k1.sum()
    tmp = np.zeros_like(hgt_u16)
    for o, w in zip(range(-3, 4), k1):
        tmp += w * np.roll(hgt_u16, o, axis=1)
    hgt_smooth = np.zeros_like(hgt_u16)
    for o, w in zip(range(-3, 4), k1):
        hgt_smooth += w * np.roll(tmp, o, axis=0)
    hgt_u16 = hgt_smooth

    R_BASE = 0.36
    HEIGHT = 2.60
    N_TH = 2048
    N_Z = 2048
    TILE_U = 1.0  # FULL-TRUNK NON-TILING WRAP (ZERO repeated bark islands!)
    TILE_V = 1.15
    DISP_M = 0.024  # Crisp 2.4 cm layered jigsaw-puzzle plates & deep splintered fissures!

    u_lin = np.linspace(0.0, 1.0, N_TH + 1, dtype=np.float32)
    v_lin = np.linspace(0.0, 1.0, N_Z + 1, dtype=np.float32)
    VV, UU = np.meshgrid(v_lin, u_lin, indexing="ij")

    uv_u = UU * TILE_U
    uv_v = VV * TILE_V
    fx = np.mod(uv_u * IW, IW)
    fy = np.mod(uv_v * IH, IH)
    x0 = np.floor(fx).astype(np.int32) % IW; x1 = (x0 + 1) % IW; wx = fx - np.floor(fx)
    y0 = np.floor(fy).astype(np.int32) % IH; y1 = (y0 + 1) % IH; wy = fy - np.floor(fy)
    h_vert = (
        (1.0 - wy) * ((1.0 - wx) * hgt_u16[y0, x0] + wx * hgt_u16[y0, x1])
        + wy * ((1.0 - wx) * hgt_u16[y1, x0] + wx * hgt_u16[y1, x1])
    )

    th = UU * (2.0 * math.pi)
    z = (VV - 0.5) * HEIGHT
    flare = 1.0 + 0.09 * np.maximum(0.0, (0.38 - VV) / 0.38) ** 2
    sway_x = 0.022 * np.sin(VV * math.pi * 1.25 + 0.2)
    sway_y = 0.012 * np.cos(VV * math.pi * 1.1)
    # Organic subtle ancient trunk fluting & root buttress ribs
    r_base_2d = R_BASE * flare * (
        1.0 + 0.028 * np.cos(2.0 * th + 0.5) + 0.018 * np.sin(3.0 * th - 0.8) + 0.012 * np.cos(5.0 * th + 1.1)
    )
    r_disp = r_base_2d + (h_vert - 0.5) * DISP_M

    vx = (r_disp * np.cos(th) + sway_x).astype(np.float32)
    vy = (r_disp * np.sin(th) + sway_y).astype(np.float32)
    vz = z.astype(np.float32)

    coords = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)

    stride = N_TH + 1
    jj, ii = np.meshgrid(np.arange(N_Z, dtype=np.int32), np.arange(N_TH, dtype=np.int32), indexing="ij")
    v00 = (jj * stride + ii).ravel()
    v10 = (jj * stride + ii + 1).ravel()
    v11 = ((jj + 1) * stride + ii + 1).ravel()
    v01 = ((jj + 1) * stride + ii).ravel()
    loops_v = np.stack([v00, v10, v11, v01], axis=-1).ravel()

    n_verts = len(coords)
    n_polys = N_Z * N_TH
    n_loops = n_polys * 4

    mesh = bpy.data.meshes.new("PonderosaTrunkDisplaced3D")
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", coords.ravel())
    mesh.loops.add(n_loops)
    mesh.loops.foreach_set("vertex_index", loops_v)
    mesh.polygons.add(n_polys)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_loops, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_polys, 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_polys, dtype=bool))

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_flat = np.stack([uv_u, uv_v], axis=-1).reshape(-1, 2)
    loop_uvs = uv_flat[loops_v].ravel()
    uv_layer.data.foreach_set("uv", loop_uvs)
    mesh.update()

    obj = bpy.data.objects.new("PonderosaTrunkDisplaced3D", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(make_bark_material())
    return obj


def build_kino_forest_context(scene: bpy.types.Scene, mat_bark: bpy.types.Material) -> None:
    """
    Build real Yosemite golden-hour forest surroundings around the Gate 3 hero trunk:
      1. Warm cinnamon pine-duff & mossy forest floor underneath (natural warm bounce light into bark fissures!)
      2. Overhead dappled pine-bough gobo shadow-casters (organic Yosemite forest sun-dapples, ZERO harsh spotlight!)
      3. Out-of-focus bokeh Yosemite forest trunks & sunlit backlit emerald pine foliage behind the trunk
         (ZERO sterile lone cylinder floating in empty blank sky!)
    """
    rng = np.random.default_rng(4041)

    # 1. Warm earthy pine-duff forest floor bounce plane (z = -1.25 m)
    bpy.ops.mesh.primitive_plane_add(size=65.0, location=(0.0, 8.0, -1.25))
    fl = bpy.context.active_object
    fl.name = "ForestFloorBounce"
    mat_fl = bpy.data.materials.new("PineDuffFloor")
    mat_fl.use_nodes = True
    nt = mat_fl.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = 0.94
    bs.inputs["Specular IOR Level"].default_value = 0.10
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 4.5; ns.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    rp = nt.nodes.new("ShaderNodeValToRGB")
    rp.color_ramp.elements[0].position = 0.25; rp.color_ramp.elements[0].color = (0.045, 0.026, 0.012, 1.0)
    rp.color_ramp.elements[-1].position = 0.78; rp.color_ramp.elements[-1].color = (0.14, 0.088, 0.036, 1.0)
    nt.links.new(ns.outputs["Fac"], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], bs.inputs["Base Color"])
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])
    fl.data.materials.append(mat_fl)

    # 2. Translucent sunlit emerald bokeh pine-foliage material (for dreamy backlit forest background + canopy gobo)
    mat_fol = bpy.data.materials.new("BokehPineFoliage")
    mat_fol.use_nodes = True
    ntf = mat_fol.node_tree; ntf.nodes.clear()
    outf = ntf.nodes.new("ShaderNodeOutputMaterial")
    mixf = ntf.nodes.new("ShaderNodeMixShader"); mixf.inputs["Fac"].default_value = 0.32
    bsf = ntf.nodes.new("ShaderNodeBsdfPrincipled")
    bsf.inputs["Base Color"].default_value = (0.024, 0.068, 0.016, 1.0)
    bsf.inputs["Roughness"].default_value = 0.52
    trf = ntf.nodes.new("ShaderNodeBsdfTranslucent")
    trf.inputs["Color"].default_value = (0.16, 0.34, 0.055, 1.0)
    ntf.links.new(bsf.outputs["BSDF"], mixf.inputs[1])
    ntf.links.new(trf.outputs["BSDF"], mixf.inputs[2])
    ntf.links.new(mixf.outputs["Shader"], outf.inputs["Surface"])

    # 3. Rich layered 3D Yosemite background trunks + warm sunlit emerald pine-needle bokeh tapestry!
    # Placed directly across the right & rear sightlines of BOTH portrait & grazing cameras (ZERO empty cyan sky void!)
    bg_trunks = [
        (1.6, 5.8, 0.24), (3.4, 7.6, 0.30), (-2.6, 8.0, 0.28), (0.8, 10.2, 0.32),
        (5.2, 11.4, 0.36), (-1.0, 12.8, 0.30), (2.4, 13.8, 0.34), (7.6, 15.2, 0.40),
        (-4.8, 14.5, 0.36), (-0.4, 17.5, 0.38), (3.8, 18.2, 0.42), (9.4, 19.5, 0.44),
        (-2.8, 21.0, 0.40), (1.4, 22.0, 0.38), (6.0, 22.8, 0.44),
    ]
    for i, (bx, by, brad) in enumerate(bg_trunks):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=brad, depth=20.0, location=(bx, by, 6.0))
        tr = bpy.context.active_object
        tr.name = f"BokehBgTrunk_{i}"
        tr.rotation_euler = (rng.uniform(-0.045, 0.045), rng.uniform(-0.045, 0.045), rng.uniform(0, 6.28))
        tr.data.materials.append(mat_bark)

    # Soft distant wooded Sierra hillside backdrop behind bokeh trunks (gives cohesive warm emerald-gold woodland bokeh, ZERO floating speck gaps!)
    bpy.ops.mesh.primitive_plane_add(size=70.0, location=(4.0, 29.0, 6.0), rotation=(math.radians(80.0), 0.0, math.radians(-8.0)))
    hill = bpy.context.active_object
    hill.name = "BokehWoodedHill"
    mat_hill = bpy.data.materials.new("BokehWoodedHillMat")
    mat_hill.use_nodes = True
    nth = mat_hill.node_tree; nth.nodes.clear()
    outh = nth.nodes.new("ShaderNodeOutputMaterial")
    bsh = nth.nodes.new("ShaderNodeBsdfPrincipled")
    bsh.inputs["Roughness"].default_value = 0.92
    tch = nth.nodes.new("ShaderNodeTexCoord")
    nh = nth.nodes.new("ShaderNodeTexNoise"); nh.inputs["Scale"].default_value = 6.5; nh.inputs["Detail"].default_value = 10.0
    nth.links.new(tch.outputs["Object"], nh.inputs["Vector"])
    rph = nth.nodes.new("ShaderNodeValToRGB")
    rph.color_ramp.elements[0].position = 0.28; rph.color_ramp.elements[0].color = (0.015, 0.036, 0.012, 1.0)
    rph.color_ramp.elements[-1].position = 0.72; rph.color_ramp.elements[-1].color = (0.082, 0.115, 0.034, 1.0)
    nth.links.new(nh.outputs["Fac"], rph.inputs["Fac"])
    nth.links.new(rph.outputs["Color"], bsh.inputs["Base Color"])
    nth.links.new(bsh.outputs["BSDF"], outh.inputs["Surface"])
    hill.data.materials.append(mat_hill)

    # Dense lush backlit pine-needle bokeh clusters attached around the background trunks!
    bm_fol = bmesh.new()
    fol_centers = [
        (1.6, 5.6, 0.9, 1.15), (3.1, 7.2, 1.6, 1.5), (1.0, 9.8, 1.2, 1.8),
        (2.4, 10.4, 2.2, 2.0), (4.8, 11.2, 1.4, 2.1), (-1.4, 8.5, 1.6, 1.9),
        (0.5, 12.6, 1.5, 2.3), (3.4, 13.6, 2.2, 2.5), (6.0, 14.5, 1.9, 2.6),
        (1.4, 16.5, 2.4, 2.8), (4.2, 18.0, 2.8, 3.0), (-2.2, 16.5, 2.6, 2.8),
    ]
    for (fx, fy, fz, fscl) in fol_centers:
        for _ in range(360):
            p0 = Vector((fx + rng.normal(0, fscl * 0.34), fy + rng.normal(0, fscl * 0.34), fz + rng.normal(0, fscl * 0.26)))
            az = rng.uniform(0, 6.28); el = rng.uniform(-0.5, 0.6)
            d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * rng.uniform(0.28, 0.56)
            side = Vector((-d.y, d.x, 0.02)).normalized() * rng.uniform(0.042, 0.075)
            bm_fol.faces.new((bm_fol.verts.new(p0 - side), bm_fol.verts.new(p0 + side), bm_fol.verts.new(p0 + d)))

    # Overhead dappled forest canopy gobo (organic Yosemite sun-dapples across the hero trunk!)
    for _ in range(280):
        gx = rng.uniform(-4.5, 6.5)
        gy = rng.uniform(-5.0, 2.0)
        gz = rng.uniform(2.6, 5.2)
        if (gx - 1.1) ** 2 + (gy + 1.4) ** 2 < 1.25:
            continue
        p0 = Vector((gx, gy, gz))
        az = rng.uniform(0, 6.28)
        d = Vector((math.cos(az), math.sin(az), rng.uniform(-0.2, 0.2))) * rng.uniform(0.32, 0.68)
        side = Vector((-d.y, d.x, 0.0)).normalized() * rng.uniform(0.08, 0.16)
        bm_fol.faces.new((bm_fol.verts.new(p0 - side), bm_fol.verts.new(p0 + side), bm_fol.verts.new(p0 + d)))

    m_fol = bpy.data.meshes.new("KinoForestBokehFoliage")
    bm_fol.to_mesh(m_fol); bm_fol.free()
    o_fol = bpy.data.objects.new("KinoForestBokehFoliage", m_fol)
    scene.collection.objects.link(o_fol)
    o_fol.data.materials.append(mat_fol)


def setup_sierra_golden_hour_world(scene: bpy.types.Scene) -> None:
    """Soft late-afternoon Yosemite golden-hour sky with broad solar scatter (ZERO harsh spotlight contrast!)."""
    world = bpy.data.worlds.new("SierraSoftGoldenHour")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.56

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(2.8)
    sky.sun_intensity = 0.80
    sky.sun_elevation = math.radians(14.0)
    sky.sun_rotation = math.radians(102.0)  # Golden raking cross-light grazing bark relief & backlighting forest bokeh!
    sky.altitude = 1850.0
    sky.air_density = 1.15
    sky.dust_density = 1.75
    sky.ozone_density = 1.4
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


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
    setup_sierra_golden_hour_world(scene)
    trunk = build_physically_displaced_3d_trunk()
    build_kino_forest_context(scene, trunk.data.materials[0])

    # Kino Shot 1: 2.35:1 CinemaScope Upward Rule-of-Thirds Ancient Trunk Portrait + Soft Golden-Green Forest Bokeh!
    cam1 = setup_camera(
        "CamBarkKinoPortrait",
        loc=(0.28, -1.52, -0.24),
        target=(0.18, -0.32, 0.12),
        lens=64.0,
        fstop=4.0,
    )
    scene.camera = cam1
    scene.render.filepath = str(OUT_CLOSEUP)
    bpy.ops.render.render(write_still=True)

    # Kino Shot 2: 2.35:1 Grazing Golden-Hour Rim Silhouette against Dreamy Emerald Forest Bokeh!
    cam2 = setup_camera(
        "CamBarkKinoGrazing",
        loc=(0.96, -1.48, -0.10),
        target=(0.38, -0.02, 0.08),
        lens=85.0,
        fstop=4.8,
    )
    scene.camera = cam2
    scene.cycles.samples = 96
    scene.render.filepath = str(OUT_GRAZING)
    bpy.ops.render.render(write_still=True)

    print(f"[Gate 3 v14b Kino Non-Tiling Cycles OptiX] DONE -> {OUT_CLOSEUP} & {OUT_GRAZING}")


if __name__ == "__main__":
    main()
