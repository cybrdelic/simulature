"""Simulature v11 — GATE 4 REBUILD: Photoreal Yosemite/Sierra Nevada Pinus ponderosa Forest (Cycles OptiX).

Fixes EVERY single Gate 4 CG giveaway caught in v10.5:
  1. ZERO CLONE PARKING-LOT TREE ROW:
     12 uniquely grown multi-age trees (2 Old-Growth Giants + 4 Mature + 4 Low-Crown Young Saplings
     + 2 Dead Lightning Snags) + 95 distant trees randomly hardware-instanced from ALL 6 distinct
     tree archetypes climbing up a forested Sierra mountain slope!
  2. TRUE 3D VERTEX-DISPLACED BARK ON HERO & FOREGROUND TRUNKS + VERTICAL WEATHERING GRADIENT:
     Applies our Gate 3 v11 Nyquist-clean 3.4 cm 3D radial displacement directly onto trunk geometry
     (ZERO smooth cardboard-pole silhouettes!), plus dark fire-scarred & lichen-dusted root-base bark!
  3. DRAMATIC SIERRA NEVADA GRANITE MOUNTAIN BACKDROP + SOFT CIRRUS CLOUDS + ATMOSPHERIC HAZE:
     Completely eliminates the bald smooth brown clay hill and empty sterile baby-blue gradient sky!
  4. MULTI-SPECIES YOSEMITE FOREST FLOOR (20,000+ HW-BVH INSTANCES — ZERO HAIR PLUGS OR CLAY PILLOWS!):
     - 7,500 flat layered reddish-brown fallen pine-needle mats & bark litter covering the humus
     - 3,500 real 3D arching bracken fern rosettes & dark-green Sierra manzanita shrubs
     - 8,500 organic varied golden-olive meadow bunchgrasses
     - High-res (subdiv=5) sharp angular Voronoi-fractured speckled dark Sierra granite outcrops
       with golden pine-duff & moss accumulation on upward facets + mossy fallen ponderosa logs!
  5. FORKED 3-TO-4-WAY BOTANICAL PINE-NEEDLE SPRAYS (ZERO SINGLE-STICK SEA-URCHINS!):
     Each prototype branches into 3-4 slender woody sub-shoots with brown basal fascicle sheaths
     and graceful 3-needle curving sprays shading naturally from shaded dark base to sunlit emerald tips!
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
STAND_NPZ = ROOT / "out" / "simulature_v10_micro" / "tree_gate4" / "ponderosa_stand.npz"
BARK_DIR = ROOT / "out" / "simulature_v10_micro" / "bark_gate3"
OUT_HERO = ROOT / "out" / "simulature_v10_micro" / "gate4_whole_tree_hero.png"
OUT_CANOPY = ROOT / "out" / "simulature_v10_micro" / "gate4_canopy_branch_closeup.png"
OUT_UNDERSTORY = ROOT / "out" / "simulature_v10_micro" / "gate4_forest_dynamics_view.png"


def terrain_height(x: float, y: float) -> float:
    z = (
        0.042 * y
        + 0.32 * math.sin(x * 0.065 + 0.4) * math.cos(y * 0.055 - 0.2)
        + 0.14 * math.sin(x * 0.18 - y * 0.15 + 0.9)
    )
    if y > 36.0:
        dy = y - 36.0
        z += 0.12 * (dy ** 1.18) + 2.4 * math.sin(x * 0.038 + 0.7) * math.cos(y * 0.032)
    return z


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
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_bounces = 0          # Pure single-scatter crepuscular god rays -> DEEP rich shadows, ZERO milky fog washout!
    scene.cycles.volume_step_rate = 0.45
    scene.cycles.volume_max_steps = 180
    scene.cycles.sample_clamp_indirect = 8.0
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 816
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.34


# =============================================================================
# MATERIALS: NON-TILING WORLD-BLENDED GATE 3 v14 BARK + VERTICAL BOTANICAL AGING
# =============================================================================
def make_gate3_bark_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Gate3BarkWeatheredV14")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.46
    bsdf.inputs["Specular IOR Level"].default_value = 0.14  # Dry matte cork — ZERO glossy orange glare!

    uv = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep_z.inputs["Vector"])

    # World-space stochastic dual-layer UV breakup so ZERO vertical tiling ever appears even on 24m trunks!
    mp_shift = nt.nodes.new("ShaderNodeMapping")
    mp_shift.inputs["Location"].default_value = (0.43, 0.59, 0.0)
    mp_shift.inputs["Scale"].default_value = (1.07, 0.93, 1.0)
    nt.links.new(uv.outputs["UV"], mp_shift.inputs["Vector"])

    n_brk = nt.nodes.new("ShaderNodeTexNoise")
    n_brk.inputs["Scale"].default_value = 0.24
    n_brk.inputs["Detail"].default_value = 4.0
    nt.links.new(geo.outputs["Position"], n_brk.inputs["Vector"])
    brk_m = nt.nodes.new("ShaderNodeMapRange")
    brk_m.inputs["From Min"].default_value = 0.36
    brk_m.inputs["From Max"].default_value = 0.64
    nt.links.new(n_brk.outputs["Fac"], brk_m.inputs["Value"])

    def load_img_dual(fname: str, cs: str):
        img = bpy.data.images.load(str(BARK_DIR / fname), check_existing=True)
        img.colorspace_settings.name = cs
        t1 = nt.nodes.new("ShaderNodeTexImage"); t1.image = img; t1.extension = "REPEAT"
        t2 = nt.nodes.new("ShaderNodeTexImage"); t2.image = img; t2.extension = "REPEAT"
        nt.links.new(uv.outputs["UV"], t1.inputs["Vector"])
        nt.links.new(mp_shift.outputs["Vector"], t2.inputs["Vector"])
        mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"
        nt.links.new(brk_m.outputs["Result"], mx.inputs[0])
        nt.links.new(t1.outputs["Color"], mx.inputs[6])
        nt.links.new(t2.outputs["Color"], mx.inputs[7])
        return mx

    t_alb = load_img_dual("bark_albedo.png", "sRGB")
    t_ao  = load_img_dual("bark_ao.png", "Non-Color")
    t_rgh = load_img_dual("bark_rough.png", "Non-Color")
    t_nrm = load_img_dual("bark_normal.png", "Non-Color")

    # Match Gate 3 v14 toasted chestnut-cinnamon & silver-ash palette (kills bright orange trunk glare!)
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.494
    hsv.inputs["Saturation"].default_value = 0.88
    hsv.inputs["Value"].default_value = 0.66
    nt.links.new(t_alb.outputs[2], hsv.inputs["Color"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs[0].default_value = 0.42
    nt.links.new(hsv.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(t_ao.outputs[2], mix_ao.inputs[7])

    # Authentic Sierra Nevada base-of-trunk dark wildfire-charred & weathered collar using per-tree UV.y!
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep_uv.inputs["Vector"])

    n_char = nt.nodes.new("ShaderNodeTexNoise")
    n_char.inputs["Scale"].default_value = 1.6
    n_char.inputs["Detail"].default_value = 6.0
    nt.links.new(geo.outputs["Position"], n_char.inputs["Vector"])

    add_ch = nt.nodes.new("ShaderNodeMath"); add_ch.operation = "ADD"
    nt.links.new(sep_uv.outputs["Y"], add_ch.inputs[0])
    mul_ch = nt.nodes.new("ShaderNodeMath"); mul_ch.operation = "MULTIPLY"; mul_ch.inputs[1].default_value = 0.45
    nt.links.new(n_char.outputs["Fac"], mul_ch.inputs[0])
    nt.links.new(mul_ch.outputs["Value"], add_ch.inputs[1])

    base_map = nt.nodes.new("ShaderNodeMapRange")
    base_map.inputs["From Min"].default_value = 0.12
    base_map.inputs["From Max"].default_value = 1.25  # ~2.6 m above ground on 2.14 m/tile scale!
    base_map.inputs["To Min"].default_value = 0.78
    base_map.inputs["To Max"].default_value = 0.0
    nt.links.new(add_ch.outputs["Value"], base_map.inputs["Value"])

    mix_base = nt.nodes.new("ShaderNodeMix")
    mix_base.data_type = "RGBA"
    nt.links.new(base_map.outputs["Result"], mix_base.inputs[0])
    nt.links.new(mix_ao.outputs[2], mix_base.inputs[6])
    mix_base.inputs[7].default_value = (0.022, 0.016, 0.012, 1.0)
    nt.links.new(mix_base.outputs[2], bsdf.inputs["Base Color"])

    nt.links.new(t_rgh.outputs[2], bsdf.inputs["Roughness"])

    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 1.00
    nt.links.new(t_nrm.outputs[2], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_deadwood_material() -> bpy.types.Material:
    """Real rugged charred lightning-struck bark-covered snag using Gate 3 v12 bark normals & darkened charred albedo (ZERO smooth grey pole!)."""
    mat = bpy.data.materials.new("WeatheredCharSnag")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.96
    bsdf.inputs["Specular IOR Level"].default_value = 0.08
    uv = nt.nodes.new("ShaderNodeTexCoord")

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    img_a = bpy.data.images.load(str(BARK_DIR / "bark_albedo.png"), check_existing=True)
    img_a.colorspace_settings.name = "sRGB"; t_alb.image = img_a; t_alb.extension = "REPEAT"
    nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    img_n = bpy.data.images.load(str(BARK_DIR / "bark_normal.png"), check_existing=True)
    img_n.colorspace_settings.name = "Non-Color"; t_nrm.image = img_n; t_nrm.extension = "REPEAT"
    nt.links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"; mix_c.blend_type = "MULTIPLY"
    mix_c.inputs[0].default_value = 1.0
    nt.links.new(t_alb.outputs["Color"], mix_c.inputs[6])
    mix_c.inputs[7].default_value = (0.14, 0.13, 0.12, 1.0)  # Deep weathered charred bark snag!
    nt.links.new(mix_c.outputs[2], bsdf.inputs["Base Color"])

    nrm = nt.nodes.new("ShaderNodeNormalMap"); nrm.inputs["Strength"].default_value = 1.15
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_pine_needle_material() -> bpy.types.Material:
    """
    Gradient botanical pine needles (UV.y = 0 at brown fascicle sheath base -> UV.y = 1 at sunlit emerald tip!)
    with per-shoot color variation & warm backlit translucency (ZERO monotone sea-urchins, ZERO white glare!).
    """
    mat = bpy.data.materials.new("PonderosaPineNeedlesV11")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.18

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.52
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    bsdf.inputs["Coat Weight"].default_value = 0.03
    bsdf.inputs["Subsurface Weight"].default_value = 0.14
    bsdf.inputs["Subsurface Scale"].default_value = 0.010
    bsdf.inputs["Subsurface Radius"].default_value = (0.55, 0.90, 0.16)
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")

    # Per-shoot authentic deep Sierra Nevada Ponderosa pine-emerald variation (toned down from bright lime!)
    oinfo = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.011, 0.036, 0.009, 1.0)
    cr.elements[-1].position = 1.0; cr.elements[-1].color = (0.068, 0.052, 0.016, 1.0)
    e1 = cr.elements.new(0.45); e1.color = (0.022, 0.062, 0.014, 1.0)
    e2 = cr.elements.new(0.86); e2.color = (0.038, 0.082, 0.018, 1.0)
    nt.links.new(oinfo.outputs["Random"], ramp.inputs["Fac"])

    # Along-needle base-to-tip shading via UV.y (0 = dark brown papery fascicle sheath, 0.15..1 = pine green -> bright tip!)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep_uv.inputs["Vector"])

    sheath_m = nt.nodes.new("ShaderNodeMapRange")
    sheath_m.inputs["From Min"].default_value = 0.0
    sheath_m.inputs["From Max"].default_value = 0.14
    sheath_m.inputs["To Min"].default_value = 0.0
    sheath_m.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_uv.outputs["Y"], sheath_m.inputs["Value"])

    # Blend brown basal fascicle sheath -> green needle body
    mix_sheath = nt.nodes.new("ShaderNodeMix"); mix_sheath.data_type = "RGBA"
    nt.links.new(sheath_m.outputs["Result"], mix_sheath.inputs[0])
    mix_sheath.inputs[6].default_value = (0.11, 0.068, 0.032, 1.0)  # Authentic tan-brown papery fascicle sheath!
    nt.links.new(ramp.outputs["Color"], mix_sheath.inputs[7])

    nt.links.new(mix_sheath.outputs[2], bsdf.inputs["Base Color"])

    mix_tr = nt.nodes.new("ShaderNodeMix"); mix_tr.data_type = "RGBA"; mix_tr.blend_type = "MULTIPLY"
    mix_tr.inputs[0].default_value = 1.0
    nt.links.new(mix_sheath.outputs[2], mix_tr.inputs[6])
    mix_tr.inputs[7].default_value = (1.30, 1.50, 0.42, 1.0)
    nt.links.new(mix_tr.outputs[2], trans.inputs["Color"])

    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_gnarled_limb_bark_material() -> bpy.types.Material:
    """
    Dedicated 3D world-space rough scaly dark-umber & chestnut pine-limb bark shader for Order 1/2/3 branches!
    Eliminates blurry stretched trunk-UV tubes -> crisp scaly rough woody fissures, weathered grey-ash crests,
    and subtle Sierra wolf-lichen specks on upward-facing mature boughs even at 1:1 telephoto macro!
    """
    mat = bpy.data.materials.new("GnarledScalyLimbBarkV15")
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = 0.92
    bs.inputs["Specular IOR Level"].default_value = 0.12

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sep_n.inputs["Vector"])

    # World-space diamond pine-branch cork scales (Voronoi F1 + Distance-to-Edge fissures -> NEVER stretches on twigs!)
    v_sc = nt.nodes.new("ShaderNodeTexVoronoi")
    v_sc.feature = "DISTANCE_TO_EDGE"
    v_sc.inputs["Scale"].default_value = 36.0
    nt.links.new(geo.outputs["Position"], v_sc.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 55.0
    n_fine.inputs["Detail"].default_value = 12.0
    n_fine.inputs["Roughness"].default_value = 0.80
    nt.links.new(geo.outputs["Position"], n_fine.inputs["Vector"])

    n_mac = nt.nodes.new("ShaderNodeTexNoise")
    n_mac.inputs["Scale"].default_value = 4.5
    n_mac.inputs["Detail"].default_value = 8.0
    nt.links.new(geo.outputs["Position"], n_mac.inputs["Vector"])

    # Combine crisp dark scale-edge crevices + grainy cork surface
    crev_m = nt.nodes.new("ShaderNodeMapRange")
    crev_m.inputs["From Min"].default_value = 0.02
    crev_m.inputs["From Max"].default_value = 0.24
    nt.links.new(v_sc.outputs["Distance"], crev_m.inputs["Value"])

    mul_h = nt.nodes.new("ShaderNodeMath"); mul_h.operation = "MULTIPLY"
    nt.links.new(crev_m.outputs["Result"], mul_h.inputs[0])
    nt.links.new(n_fine.outputs["Fac"], mul_h.inputs[1])

    # Rich dark charcoal-mahogany crevices -> weathered grey-brown & warm toasted chestnut woody limb scales!
    rp = nt.nodes.new("ShaderNodeValToRGB")
    cr = rp.color_ramp
    cr.elements[0].position = 0.10; cr.elements[0].color = (0.016, 0.011, 0.008, 1.0)
    cr.elements[-1].position = 0.80; cr.elements[-1].color = (0.115, 0.068, 0.040, 1.0)
    e1 = cr.elements.new(0.45); e1.color = (0.062, 0.042, 0.028, 1.0)
    nt.links.new(mul_h.outputs["Value"], rp.inputs["Fac"])

    # Subtle weathered silver-grey & chartreuse Sierra alpine wolf-lichen on upper limb faces
    up_m = nt.nodes.new("ShaderNodeMapRange")
    up_m.inputs["From Min"].default_value = 0.52; up_m.inputs["From Max"].default_value = 0.88
    nt.links.new(sep_n.outputs["Z"], up_m.inputs["Value"])
    lich_m = nt.nodes.new("ShaderNodeMapRange")
    lich_m.inputs["From Min"].default_value = 0.64; lich_m.inputs["From Max"].default_value = 0.82; lich_m.inputs["To Max"].default_value = 0.42
    nt.links.new(n_mac.outputs["Fac"], lich_m.inputs["Value"])
    l_fac = nt.nodes.new("ShaderNodeMath"); l_fac.operation = "MULTIPLY"
    nt.links.new(up_m.outputs["Result"], l_fac.inputs[0])
    nt.links.new(lich_m.outputs["Result"], l_fac.inputs[1])

    mix_l = nt.nodes.new("ShaderNodeMix"); mix_l.data_type = "RGBA"
    nt.links.new(l_fac.outputs["Value"], mix_l.inputs[0])
    nt.links.new(rp.outputs["Color"], mix_l.inputs[6])
    mix_l.inputs[7].default_value = (0.11, 0.145, 0.048, 1.0)
    nt.links.new(mix_l.outputs[2], bs.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.92
    bmp.inputs["Distance"].default_value = 0.009
    nt.links.new(mul_h.outputs["Value"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bs.inputs["Normal"])
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_twig_and_cone_materials() -> tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material]:
    """
    Real rough scaly dark-umber pine-twig bark, UV-shaded woody multi-scaled Pinus ponderosa cones
    (deep dark espresso seed cavities -> rich chestnut apophysis face -> weathered pale-tan tips!),
    and crisp papery dark-tan fascicle sheaths!
    """
    m_twig = bpy.data.materials.new("ScalyPineTwigBark")
    m_twig.use_nodes = True
    nt = m_twig.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = 0.90
    bs.inputs["Specular IOR Level"].default_value = 0.16
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.feature = "DISTANCE_TO_EDGE"; vor.inputs["Scale"].default_value = 240.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 140.0; ns.inputs["Detail"].default_value = 12.0; ns.inputs["Roughness"].default_value = 0.78
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    mix_tw = nt.nodes.new("ShaderNodeMix"); mix_tw.data_type = "FLOAT"; mix_tw.inputs[0].default_value = 0.45
    nt.links.new(ns.outputs["Fac"], mix_tw.inputs[2]); nt.links.new(vor.outputs["Distance"], mix_tw.inputs[3])
    rp = nt.nodes.new("ShaderNodeValToRGB")
    rp.color_ramp.elements[0].position = 0.18; rp.color_ramp.elements[0].color = (0.020, 0.011, 0.007, 1.0)
    rp.color_ramp.elements[-1].position = 0.80; rp.color_ramp.elements[-1].color = (0.095, 0.048, 0.024, 1.0)
    nt.links.new(mix_tw.outputs[0], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], bs.inputs["Base Color"])
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.82; bmp.inputs["Distance"].default_value = 0.0018
    nt.links.new(mix_tw.outputs[0], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bs.inputs["Normal"])
    nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])

    # Woody Pinus ponderosa cone shader: rich dark espresso inner cavity -> deep mahogany scale body -> warm cinnamon-chestnut rounded rim!
    m_cone = bpy.data.materials.new("PonderosaWoodyConeV15")
    m_cone.use_nodes = True
    ntc = m_cone.node_tree; ntc.nodes.clear()
    outc = ntc.nodes.new("ShaderNodeOutputMaterial")
    bc = ntc.nodes.new("ShaderNodeBsdfPrincipled")
    bc.inputs["Roughness"].default_value = 0.72
    bc.inputs["Specular IOR Level"].default_value = 0.24
    tcc = ntc.nodes.new("ShaderNodeTexCoord")
    sep_cu = ntc.nodes.new("ShaderNodeSeparateXYZ")
    ntc.links.new(tcc.outputs["UV"], sep_cu.inputs["Vector"])
    nc = ntc.nodes.new("ShaderNodeTexNoise"); nc.inputs["Scale"].default_value = 260.0; nc.inputs["Detail"].default_value = 12.0; nc.inputs["Roughness"].default_value = 0.75
    ntc.links.new(tcc.outputs["Object"], nc.inputs["Vector"])

    # Modulate scale UV.y gently with fibrous wood grain noise
    mul_n = ntc.nodes.new("ShaderNodeMath"); mul_n.operation = "MULTIPLY"; mul_n.inputs[1].default_value = 0.16
    ntc.links.new(nc.outputs["Fac"], mul_n.inputs[0])
    add_u = ntc.nodes.new("ShaderNodeMath"); add_u.operation = "ADD"
    ntc.links.new(sep_cu.outputs["Y"], add_u.inputs[0])
    ntc.links.new(mul_n.outputs["Value"], add_u.inputs[1])

    rpc = ntc.nodes.new("ShaderNodeValToRGB")
    crc = rpc.color_ramp
    crc.elements[0].position = 0.16; crc.elements[0].color = (0.010, 0.004, 0.002, 1.0)  # Deep dark interior seed pocket!
    crc.elements[-1].position = 0.98; crc.elements[-1].color = (0.175, 0.092, 0.042, 1.0) # Warm weathered cinnamon-umber rounded lip!
    ec1 = crc.elements.new(0.54); ec1.color = (0.072, 0.030, 0.013, 1.0)                 # Rich dark mahogany-chestnut woody body
    ec2 = crc.elements.new(0.78); ec2.color = (0.125, 0.058, 0.025, 1.0)                 # Warm toasted chestnut apophysis face
    ntc.links.new(add_u.outputs["Value"], rpc.inputs["Fac"])
    ntc.links.new(rpc.outputs["Color"], bc.inputs["Base Color"])

    bmpc = ntc.nodes.new("ShaderNodeBump"); bmpc.inputs["Strength"].default_value = 0.65; bmpc.inputs["Distance"].default_value = 0.0018
    ntc.links.new(nc.outputs["Fac"], bmpc.inputs["Height"])
    ntc.links.new(bmpc.outputs["Normal"], bc.inputs["Normal"])
    ntc.links.new(bc.outputs["BSDF"], outc.inputs["Surface"])

    m_sheath = bpy.data.materials.new("FascicleSheath")
    m_sheath.use_nodes = True
    bsh = m_sheath.node_tree.nodes.get("Principled BSDF")
    bsh.inputs["Base Color"].default_value = (0.085, 0.052, 0.028, 1.0)
    bsh.inputs["Roughness"].default_value = 0.90
    return m_twig, m_cone, m_sheath


# =============================================================================
# 4 FORKED 3-TO-4-WAY BOTANICAL PINE-NEEDLE SPRAYS (3-SEG ARCHING NEEDLES + SCALY BUDS & SHEATHS!)
# =============================================================================
def build_forked_pine_spray_prototypes(
    mat_needle: bpy.types.Material, mat_twig: bpy.types.Material,
    mat_cone: bpy.types.Material, mat_sheath: bpy.types.Material
) -> bpy.types.Collection:
    col = bpy.data.collections.new("PineSprayPrototypes")
    bpy.context.scene.collection.children.link(col)
    golden_angle = 2.399963229728653

    for v_idx in range(4):
        rng = np.random.default_rng(7101 + v_idx * 131)
        mesh = bpy.data.meshes.new(f"PineSprayProto_{v_idx}")
        obj = bpy.data.objects.new(f"PineSprayProto_{v_idx}", mesh)
        col.objects.link(obj)
        obj.data.materials.append(mat_needle)  # slot 0
        obj.data.materials.append(mat_twig)    # slot 1
        obj.data.materials.append(mat_cone)    # slot 2
        obj.data.materials.append(mat_sheath)  # slot 3

        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")

        def add_sub_twig(origin: Vector, axis_dir: Vector, length: float, n_fasc: int):
            d = axis_dir.normalized()
            ref = Vector((1, 0, 0)) if abs(d.x) < 0.85 else Vector((0, 1, 0))
            u_a = d.cross(ref).normalized()
            v_a = d.cross(u_a).normalized()

            bend_u, bend_v = float(rng.uniform(-0.040, 0.040)), float(rng.uniform(-0.030, 0.050))
            rings = []
            tip_c = origin
            for s in range(10):
                f = s / 9.0
                wob = 0.0018 * math.sin(f * math.pi * 2.2)
                c = origin + d * (f * length) + u_a * (bend_u * f * f + wob) + v_a * (bend_v * f * f - 0.5 * wob)
                tip_c = c
                r = 0.0072 * (1.0 - 0.46 * f) * (1.0 + 0.05 * math.sin(f * math.pi * 5.0))
                rings.append([bm.verts.new(c + (u_a * math.cos(a) + v_a * math.sin(a)) * (r * (1.0 + 0.04 * math.cos(3.0 * a + f * 4.0))))
                              for a in np.linspace(0, 2.0 * math.pi, 10, endpoint=False)])
            for s in range(9):
                for k in range(10):
                    kn = (k + 1) % 10
                    ft = bm.faces.new((rings[s][k], rings[s][kn], rings[s + 1][kn], rings[s + 1][k]))
                    ft.material_index = 1; ft.smooth = True

            # Authentic reddish-brown conical terminal winter bud / candle right at twig tip!
            bud_tip = bm.verts.new(tip_c + d * 0.022)
            for k in range(10):
                kn = (k + 1) % 10
                fb = bm.faces.new((rings[-1][k], rings[-1][kn], bud_tip))
                fb.material_index = 2; fb.smooth = True

            # Graceful 3-segment arching 3-needle fascicles WITH crisp geometric dark papery basal sheaths!
            for fi in range(n_fasc):
                tf = 0.22 + 0.78 * (fi / float(max(1, n_fasc - 1))) ** 0.78
                az = fi * golden_angle + rng.uniform(-0.22, 0.22)
                b_pt = origin + d * (tf * length) + u_a * (bend_u * tf * tf) + v_a * (bend_v * tf * tf)
                cone_a = math.radians(66.0 * (1.0 - 0.65 * tf) + rng.uniform(-11.0, 11.0))

                # Crisp geometric papery fascicle sheath bract cuff (16 mm long dark-tan collar!)
                rad_c = u_a * math.cos(az) + v_a * math.sin(az)
                fdir = (d * math.cos(cone_a) + rad_c * math.sin(cone_a)).normalized()
                sp_v = (fdir.cross(d) if fdir.cross(d).length > 1e-4 else u_a).normalized() * 0.0032
                s0a, s0b = bm.verts.new(b_pt + sp_v), bm.verts.new(b_pt - sp_v)
                s1a, s1b = bm.verts.new(b_pt + fdir * 0.018 + sp_v * 0.75), bm.verts.new(b_pt + fdir * 0.018 - sp_v * 0.75)
                bm.faces.new((s0a, s0b, s1b, s1a)).material_index = 3

                for ni in range(3):
                    n_az = az + (ni - 1) * rng.uniform(0.13, 0.23)
                    n_ca = cone_a + rng.uniform(-0.12, 0.12)
                    n_len = float(rng.uniform(0.16, 0.23) * (0.82 + 0.28 * math.sin(tf * math.pi)))
                    rad_dir = u_a * math.cos(n_az) + v_a * math.sin(n_az)
                    ndir = (d * math.cos(n_ca) + rad_dir * math.sin(n_ca)).normalized()
                    p_vec = (ndir.cross(d) if ndir.cross(d).length > 1e-4 else u_a).normalized() * 0.0018

                    # Graceful 3-segment arching slender Ponderosa needle!
                    p0 = b_pt + fdir * 0.014
                    p1 = p0 + ndir * (n_len * 0.36) + Vector((0, 0, -0.004))
                    p2 = p0 + ndir * (n_len * 0.70) + Vector((0, 0, -0.016))
                    p3 = p0 + ndir * n_len + Vector((0, 0, -0.036))

                    v0a, v0b = bm.verts.new(p0 + p_vec), bm.verts.new(p0 - p_vec)
                    v1a, v1b = bm.verts.new(p1 + p_vec * 0.85), bm.verts.new(p1 - p_vec * 0.85)
                    v2a, v2b = bm.verts.new(p2 + p_vec * 0.58), bm.verts.new(p2 - p_vec * 0.58)
                    v3 = bm.verts.new(p3)

                    f0 = bm.faces.new((v0a, v0b, v1b, v1a)); f0.material_index = 0; f0.smooth = True
                    f1 = bm.faces.new((v1a, v1b, v2b, v2a)); f1.material_index = 0; f1.smooth = True
                    f2 = bm.faces.new((v2a, v2b, v3)); f2.material_index = 0; f2.smooth = True
                    for lp, uvv in zip(f0.loops, ((0, 0.14), (1, 0.14), (1, 0.44), (0, 0.44))):
                        lp[uv_layer].uv = uvv
                    for lp, uvv in zip(f1.loops, ((0, 0.44), (1, 0.44), (1, 0.74), (0, 0.74))):
                        lp[uv_layer].uv = uvv
                    for lp, uvv in zip(f2.loops, ((0, 0.74), (1, 0.74), (0.5, 1.0))):
                        lp[uv_layer].uv = uvv

        # Main parent stem segment (0 -> 0.18 m along +Z) then FORK into 3-4 diverging sub-shoots!
        add_sub_twig(Vector((0, 0, 0)), Vector((0, 0, 1)), 0.34, n_fasc=26)
        n_forks = 3 if v_idx < 3 else 2
        for fk in range(n_forks):
            f_az = fk * (2.0 * math.pi / n_forks) + rng.uniform(-0.35, 0.35)
            f_z = float(rng.uniform(0.08, 0.18))
            f_sp = math.radians(rng.uniform(32.0, 54.0))
            f_dir = Vector((math.sin(f_sp) * math.cos(f_az), math.sin(f_sp) * math.sin(f_az), math.cos(f_sp)))
            add_sub_twig(Vector((0, 0, f_z)), f_dir, float(rng.uniform(0.24, 0.34)), n_fasc=22)

        # TRUE 3D VOLUMETRIC 76-SCALE SCULPTURAL PINUS PONDEROSA PINE CONES (ZERO acorns or flat triangles!)
        if v_idx == 3:
            for c_i in range(2):
                c_az = c_i * 2.35 + 0.45
                # Hang ponderosa cones slightly lower & proud of needle cluster on curved stalk so full 76-scale sculpture shines!
                c_base = Vector((0.036 * math.cos(c_az), 0.036 * math.sin(c_az), 0.065 + 0.045 * c_i))
                c_dir = Vector((0.64 * math.cos(c_az), 0.64 * math.sin(c_az), -0.62)).normalized()
                u_ax = c_dir.cross(Vector((0, 0, 1))).normalized()
                v_ax = c_dir.cross(u_ax).normalized()
                cone_len = 0.128 if c_i == 0 else 0.106
                # Short dark woody stalk attaching cone to branch axil
                p_stk = c_base - c_dir * 0.015
                for sk_i in range(6):
                    a0, a1 = sk_i * (2.0 * math.pi / 6.0), (sk_i + 1) * (2.0 * math.pi / 6.0)
                    r_st = 0.0046
                    fs = bm.faces.new((
                        bm.verts.new(p_stk + (u_ax * math.cos(a0) + v_ax * math.sin(a0)) * r_st),
                        bm.verts.new(p_stk + (u_ax * math.cos(a1) + v_ax * math.sin(a1)) * r_st),
                        bm.verts.new(c_base + (u_ax * math.cos(a1) + v_ax * math.sin(a1)) * (r_st * 1.35)),
                        bm.verts.new(c_base + (u_ax * math.cos(a0) + v_ax * math.sin(a0)) * (r_st * 1.35)),
                    ))
                    fs.material_index = 1; fs.smooth = True
                # Deeply shadowed dark woody central cone core (UV.y = 0.05 -> near-black seed cavity!)
                c_rings = []
                for cr_i in range(10):
                    cf = cr_i / 9.0
                    crad = 0.015 * (math.sin(cf * math.pi) ** 0.72) + 0.0038
                    cloc = c_base + c_dir * (cf * cone_len)
                    c_rings.append([bm.verts.new(cloc + (u_ax * math.cos(a) + v_ax * math.sin(a)) * crad)
                                    for a in np.linspace(0, 2.0 * math.pi, 10, endpoint=False)])
                for cr_i in range(9):
                    for k in range(10):
                        kn = (k + 1) % 10
                        fc = bm.faces.new((c_rings[cr_i][k], c_rings[cr_i][kn], c_rings[cr_i + 1][kn], c_rings[cr_i + 1][k]))
                        fc.material_index = 2; fc.smooth = True
                        for lp in fc.loops:
                            lp[uv_layer].uv = (0.5, 0.05)

                # 88 TRUE CURVED ROUNDED-LIP SPATULATE WOODY SCALES (8:13 Fibonacci phyllotaxis — ZERO origami triangles!)
                # Each scale is a thick 10-vertex rounded-oval curved wooden spoon/shield with dark recessed petiole,
                # gently upturned spatulate woody blade, broad blunt-rounded chestnut rim, & beveled thick apophysis edge!
                n_scales = 88
                for sc_i in range(n_scales):
                    sf = (sc_i + 0.5) / float(n_scales)
                    sa = sc_i * golden_angle
                    # Authentic elongated ovoid Pinus ponderosa cone envelope (broader near lower third, tapering gracefully to tip)
                    env_s = (math.sin(sf * math.pi) ** 0.64) * (1.16 - 0.36 * sf)
                    r_env = 0.015 * env_s + 0.0042
                    rad_v = u_ax * math.cos(sa) + v_ax * math.sin(sa)
                    tan_v = (-u_ax * math.sin(sa) + v_ax * math.cos(sa))

                    p_root = c_base + c_dir * (sf * cone_len * 0.94) + rad_v * (r_env * 0.48)
                    sc_len = (0.028 * env_s + 0.0085) * (cone_len / 0.125)
                    sc_w   = (0.0094 * env_s + 0.0036) * (cone_len / 0.125)
                    sc_th  = 0.0036 * env_s + 0.0016  # Thick real woody scale lip!

                    # Graceful mature Pinus ponderosa scale flare (~46-58 deg, slightly cupped forward toward apex!)
                    pitch_out = 0.72 - 0.22 * sf
                    pitch_fwd = 0.68 - 0.10 * sf
                    sc_dir = (rad_v * pitch_out + c_dir * pitch_fwd).normalized()
                    sc_up  = (c_dir * pitch_out - rad_v * pitch_fwd).normalized()

                    # Mid blade widens smoothly, outer lip curves gently upward with a broad ROUNDED 3-point wooden edge!
                    p_mid = p_root + sc_dir * (sc_len * 0.55)
                    p_lip = p_root + sc_dir * (sc_len * 0.98) + sc_up * (sc_len * 0.14)

                    vr0 = bm.verts.new(p_root - tan_v * (sc_w * 0.36))
                    vr1 = bm.verts.new(p_root + tan_v * (sc_w * 0.36))
                    vm0 = bm.verts.new(p_mid - tan_v * (sc_w * 0.92) + sc_up * (sc_th * 0.18))
                    vm1 = bm.verts.new(p_mid + tan_v * (sc_w * 0.92) + sc_up * (sc_th * 0.18))

                    # Broad rounded-oval woody top lip (left shoulder, slightly proud rounded center, right shoulder)
                    vtl = bm.verts.new(p_lip - tan_v * (sc_w * 0.74) - sc_dir * (sc_len * 0.10) + sc_up * (sc_th * 0.25))
                    vtc = bm.verts.new(p_lip + sc_dir * (sc_len * 0.06) + sc_up * (sc_th * 0.32))
                    vtr = bm.verts.new(p_lip + tan_v * (sc_w * 0.74) - sc_dir * (sc_len * 0.10) + sc_up * (sc_th * 0.25))

                    # Chiseled thick woody lower apophysis shield (recessed slightly so edge catches warm woody highlights!)
                    vbl = bm.verts.new(p_lip - tan_v * (sc_w * 0.68) - sc_dir * (sc_len * 0.14) - sc_up * (sc_th * 0.78))
                    vbc = bm.verts.new(p_lip - sc_dir * (sc_len * 0.04) - sc_up * (sc_th * 0.92))
                    vbr = bm.verts.new(p_lip + tan_v * (sc_w * 0.68) - sc_dir * (sc_len * 0.14) - sc_up * (sc_th * 0.78))

                    # Upper curved woody spoon face (deep espresso cavity UV.y=0.08 -> mahogany mid 0.48 -> warm rounded lip 0.92!)
                    f1 = bm.faces.new((vr0, vr1, vm1, vm0)); f1.material_index = 2; f1.smooth = True
                    for lp, uvv in zip(f1.loops, ((0, 0.06), (1, 0.06), (1, 0.46), (0, 0.46))):
                        lp[uv_layer].uv = uvv
                    f2 = bm.faces.new((vm0, vm1, vtr, vtc)); f2.material_index = 2; f2.smooth = True
                    for lp, uvv in zip(f2.loops, ((0, 0.46), (1, 0.46), (0.95, 0.86), (0.5, 0.96))):
                        lp[uv_layer].uv = uvv
                    f3 = bm.faces.new((vm0, vtc, vtl)); f3.material_index = 2; f3.smooth = True
                    for lp, uvv in zip(f3.loops, ((0, 0.46), (0.5, 0.96), (0.05, 0.86))):
                        lp[uv_layer].uv = uvv
                    # Rounded woody front apophysis shield faces (thick warm toasted chestnut rim!)
                    f4 = bm.faces.new((vtl, vtc, vbc, vbl)); f4.material_index = 2; f4.smooth = True
                    for lp, uvv in zip(f4.loops, ((0.1, 0.86), (0.5, 0.98), (0.5, 0.64), (0.1, 0.56))):
                        lp[uv_layer].uv = uvv
                    f5 = bm.faces.new((vtc, vtr, vbr, vbc)); f5.material_index = 2; f5.smooth = True
                    for lp, uvv in zip(f5.loops, ((0.5, 0.98), (0.9, 0.86), (0.9, 0.56), (0.5, 0.64))):
                        lp[uv_layer].uv = uvv
                    # Side woody thickness cheeks + shadowed underside
                    f6 = bm.faces.new((vm0, vtl, vbl)); f6.material_index = 2; f6.smooth = True
                    for lp in f6.loops: lp[uv_layer].uv = (0.1, 0.44)
                    f7 = bm.faces.new((vm1, vbr, vtr)); f7.material_index = 2; f7.smooth = True
                    for lp in f7.loops: lp[uv_layer].uv = (0.9, 0.44)
                    f8 = bm.faces.new((vr1, vr0, vbl, vbc)); f8.material_index = 2; f8.smooth = True
                    for lp in f8.loops: lp[uv_layer].uv = (0.5, 0.14)
                    f9 = bm.faces.new((vr1, vbc, vbr)); f9.material_index = 2; f9.smooth = True
                    for lp in f9.loops: lp[uv_layer].uv = (0.5, 0.14)

        bm.to_mesh(mesh); bm.free()

    for o in col.objects:
        o.location = (0, 0, -50.0); o.hide_render = True
    return col


# =============================================================================
# SWEPT WOOD MESH WITH TRUE 3D VERTEX-DISPLACED BARK ON MAIN TRUNKS!
# =============================================================================
def load_macro_bark_height_np() -> np.ndarray:
    img_h = bpy.data.images.load(str(BARK_DIR / "bark_macro_disp16.png"), check_existing=True)
    img_h.colorspace_settings.name = "Non-Color"
    IW, IH = img_h.size[0], img_h.size[1]
    pix = np.empty(IW * IH * 4, dtype=np.float32)
    img_h.pixels.foreach_get(pix)
    h = pix[0::4].reshape(IH, IW)
    xs_k = np.arange(-5, 6, dtype=np.float32)
    k1 = np.exp(-0.5 * (xs_k / 1.55) ** 2); k1 /= k1.sum()
    tmp = np.zeros_like(h)
    for o, w in zip(range(-5, 6), k1):
        tmp += w * np.roll(h, o, axis=1)
    hs = np.zeros_like(h)
    for o, w in zip(range(-5, 6), k1):
        hs += w * np.roll(tmp, o, axis=0)
    return hs


def build_single_tree_wood_mesh(
    data, tid: int, mat_bark: bpy.types.Material, mat_dead: bpy.types.Material, mat_limb: bpy.types.Material,
    bark_hgt: np.ndarray, high_res_trunk: bool = False, is_batch_distant: bool = False,
    name: str = "TreeWood", target_col=None
) -> bpy.types.Object:
    pts_all, rads_all = data["pts"], data["rads"]
    starts, counts, orders, deads, tree_ids = data["br_starts"], data["br_counts"], data["br_orders"], data["br_deads"], data["br_tree_ids"]
    IH, IW = bark_hgt.shape

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (target_col or bpy.context.collection).objects.link(obj)
    obj.data.materials.append(mat_bark)  # slot 0: Gate 3 v14 full-trunk bark (Order 0 trunks)
    obj.data.materials.append(mat_dead)  # slot 1: weathered charred snag deadwood
    obj.data.materials.append(mat_limb)  # slot 2: 3D rough scaly gnarled pine-limb bark (Order 1/2/3!)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    for b_idx in range(len(starts)):
        if int(tree_ids[b_idx]) != tid:
            continue
        s0, k = int(starts[b_idx]), int(counts[b_idx])
        if k < 2:
            continue
        order = int(orders[b_idx])
        is_dead = int(deads[b_idx]) == 1

        p_seq, r_seq = pts_all[s0:s0 + k], rads_all[s0:s0 + k]

        # Subdivide main Hero & foreground trunks cleanly with smooth bilinear bark displacement (ZERO aliasing!)
        do_3d_disp = (order == 0 and high_res_trunk and not is_dead and float(r_seq[0]) > 0.25)
        if do_3d_disp:
            n_sub = 220
            t_old = np.linspace(0.0, 1.0, k)
            t_new = np.linspace(0.0, 1.0, n_sub)
            p_seq = np.stack([np.interp(t_new, t_old, p_seq[:, c]) for c in range(3)], axis=-1).astype(np.float32)
            r_seq = np.interp(t_new, t_old, r_seq).astype(np.float32)
            k = n_sub
            n_sides = 84
        else:
            if is_batch_distant:
                n_sides = (10 if order == 0 else (6 if order == 1 else 4))
            else:
                n_sides = (22 if order == 0 else (12 if order == 1 else (8 if order == 2 else 5)))

        tangents = []
        for i in range(k):
            t = Vector(p_seq[1] - p_seq[0]) if i == 0 else (Vector(p_seq[-1] - p_seq[-2]) if i == k - 1 else Vector(p_seq[i + 1] - p_seq[i - 1]))
            tangents.append(t.normalized() if t.length > 1e-6 else Vector((0, 0, 1)))

        ref = Vector((1, 0, 0)) if abs(tangents[0].x) < 0.85 else Vector((0, 1, 0))
        u_vec = tangents[0].cross(ref).normalized()
        v_vec = tangents[0].cross(u_vec).normalized()

        rings = []
        v0_off = 0.0 if order == 0 else 4.0
        arc_len = 0.0
        v_coords = [v0_off]
        u_tiles = max(1.0, round((2.0 * math.pi * float(r_seq[0])) / 2.14))

        for i in range(k):
            if i > 0:
                arc_len += float(np.linalg.norm(p_seq[i] - p_seq[i - 1]))
                v_coords.append(v0_off + arc_len / 2.14)
                rot_q = tangents[i - 1].rotation_difference(tangents[i])
                u_vec = (rot_q @ u_vec).normalized()
                v_vec = tangents[i].cross(u_vec).normalized()

            c, r = Vector(p_seq[i]), float(r_seq[i])
            vv = v_coords[i]
            ring = []
            for j in range(n_sides):
                uf = j / float(n_sides)
                ang = uf * 2.0 * math.pi
                if order == 0 and i < 18:
                    flute = 1.0 + 0.08 * ((18 - i) / 18.0) * math.cos(5.0 * ang + tid)
                elif order >= 1 and not is_batch_distant:
                    # Organic irregular gnarled woody limb cross-section (ZERO smooth mathematical cylinders!)
                    flute = 1.0 + 0.13 * math.sin(3.0 * ang + i * 1.4 + b_idx) + 0.07 * math.cos(5.0 * ang - i * 2.1)
                else:
                    flute = 1.0
                r_loc = r * flute
                if do_3d_disp:
                    fx = (uf * u_tiles * IW) % IW
                    fy = (vv * IH) % IH
                    x0 = int(fx) % IW; x1 = (x0 + 1) % IW; wx = fx - int(fx)
                    y0 = int(fy) % IH; y1 = (y0 + 1) % IH; wy = fy - int(fy)
                    h_b = (
                        (1.0 - wy) * ((1.0 - wx) * float(bark_hgt[y0, x0]) + wx * float(bark_hgt[y0, x1]))
                        + wy * ((1.0 - wx) * float(bark_hgt[y1, x0]) + wx * float(bark_hgt[y1, x1]))
                    )
                    r_loc += (h_b - 0.5) * min(0.020, r * 0.07)
                ring.append(bm.verts.new(c + (u_vec * math.cos(ang) + v_vec * math.sin(ang)) * r_loc))
            rings.append(ring)

        m_slot = 1 if is_dead else (0 if order == 0 else 2)
        for i in range(k - 1):
            v0, v1 = v_coords[i], v_coords[i + 1]
            for j in range(n_sides):
                jn = (j + 1) % n_sides
                u0, u1 = (j / float(n_sides)) * u_tiles, ((j + 1) / float(n_sides)) * u_tiles
                f = bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
                f.material_index = m_slot
                f.smooth = True
                for loop, uvv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    loop[uv_layer].uv = uvv
        if len(rings[-1]) >= 3:
            bm.faces.new(rings[-1]).material_index = m_slot

    bm.to_mesh(mesh); bm.free()
    return obj


def build_gn_instancer(
    spos: np.ndarray, sdir: np.ndarray, sscl: np.ndarray, svar: np.ndarray,
    proto_col: bpy.types.Collection, name: str, target_col=None
) -> bpy.types.Object | None:
    if len(spos) == 0:
        return None
    mesh = bpy.data.meshes.new(name + "_Pts")
    mesh.from_pydata([tuple(p) for p in spos], [], [])
    mesh.update()
    mesh.attributes.new(name="shoot_dir", type="FLOAT_VECTOR", domain="POINT").data.foreach_set("vector", sdir.astype(np.float32).ravel())
    mesh.attributes.new(name="shoot_scl", type="FLOAT", domain="POINT").data.foreach_set("value", sscl.astype(np.float32).ravel())
    mesh.attributes.new(name="shoot_var", type="INT", domain="POINT").data.foreach_set("value", svar.astype(np.int32).ravel())

    obj = bpy.data.objects.new(name, mesh)
    (target_col or bpy.context.collection).objects.link(obj)

    mod = obj.modifiers.new(name="InstancerGN", type="NODES")
    ng = bpy.data.node_groups.new(name + "_GN", "GeometryNodeTree")
    mod.node_group = ng
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes, links = ng.nodes, ng.links
    n_in, n_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    n_col = nodes.new("GeometryNodeCollectionInfo")
    n_col.inputs["Collection"].default_value = proto_col
    n_col.inputs["Separate Children"].default_value = True
    n_col.inputs["Reset Children"].default_value = True

    n_dir = nodes.new("GeometryNodeInputNamedAttribute"); n_dir.data_type = "FLOAT_VECTOR"; n_dir.inputs["Name"].default_value = "shoot_dir"
    n_scl = nodes.new("GeometryNodeInputNamedAttribute"); n_scl.data_type = "FLOAT"; n_scl.inputs["Name"].default_value = "shoot_scl"
    n_var = nodes.new("GeometryNodeInputNamedAttribute"); n_var.data_type = "INT"; n_var.inputs["Name"].default_value = "shoot_var"

    n_align = nodes.new("FunctionNodeAlignEulerToVector"); n_align.axis = "Z"
    links.new(n_dir.outputs["Attribute"], n_align.inputs["Vector"])

    n_rand = nodes.new("FunctionNodeRandomValue"); n_rand.data_type = "FLOAT"
    n_rand.inputs["Min"].default_value = 0.0; n_rand.inputs["Max"].default_value = 6.2831853

    n_rot_z = nodes.new("FunctionNodeRotateEuler"); n_rot_z.rotation_type = "AXIS_ANGLE"; n_rot_z.space = "LOCAL"
    n_rot_z.inputs["Axis"].default_value = (0.0, 0.0, 1.0)
    links.new(n_align.outputs["Rotation"], n_rot_z.inputs["Rotation"])
    links.new(n_rand.outputs["Value"], n_rot_z.inputs["Angle"])

    n_comb = nodes.new("ShaderNodeCombineXYZ")
    links.new(n_scl.outputs["Attribute"], n_comb.inputs["X"])
    links.new(n_scl.outputs["Attribute"], n_comb.inputs["Y"])
    links.new(n_scl.outputs["Attribute"], n_comb.inputs["Z"])

    n_inst = nodes.new("GeometryNodeInstanceOnPoints"); n_inst.inputs["Pick Instance"].default_value = True
    links.new(n_in.outputs["Geometry"], n_inst.inputs["Points"])
    links.new(n_col.outputs["Instances"], n_inst.inputs["Instance"])
    links.new(n_var.outputs["Attribute"], n_inst.inputs["Instance Index"])
    links.new(n_rot_z.outputs["Rotation"], n_inst.inputs["Rotation"])
    links.new(n_comb.outputs["Vector"], n_inst.inputs["Scale"])
    links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])
    return obj


# =============================================================================
# RICH YOSEMITE / SIERRA NEVADA FOREST FLOOR ECOSYSTEM + GRANITE MOUNTAIN RANGE
# =============================================================================
def build_yosemite_forest_floor_ecosystem(scene: bpy.types.Scene, data=None) -> None:
    """
    Build 5 distinct botanical forest-floor prototypes & scatter 20,000+ instances across the valley:
      0: Real 3D arching Bracken Fern rosette (lush Sierra woodland fern!)
      1: Low woody Sierra Manzanita / Bear-Clover dark-green leafy shrub!
      2: Varied drooping golden-olive Sierra meadow bunchgrass!
      3: Thick flat criss-crossing russet fallen ponderosa pine-needle carpet mat!
      4: Fallen cinnamon bark flake & weathered twig litter cluster!
    """
    col = bpy.data.collections.new("YosemiteFloorPrototypes")
    scene.collection.children.link(col)
    rng = np.random.default_rng(6602)

    def make_simple_mat(name, col_lo, col_hi, rgh=0.72, sss=0.14):
        m = bpy.data.materials.new(name); m.use_nodes = True
        nt = m.node_tree; bs = nt.nodes.get("Principled BSDF")
        bs.inputs["Roughness"].default_value = rgh
        bs.inputs["Subsurface Weight"].default_value = sss
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        rp = nt.nodes.new("ShaderNodeValToRGB")
        rp.color_ramp.elements[0].color = col_lo
        rp.color_ramp.elements[-1].color = col_hi
        nt.links.new(oi.outputs["Random"], rp.inputs["Fac"])
        nt.links.new(rp.outputs["Color"], bs.inputs["Base Color"])
        return m

    m_fern = make_simple_mat("BrackenFern", (0.024, 0.058, 0.011, 1.0), (0.078, 0.095, 0.020, 1.0), 0.62, 0.20)
    m_shrub = make_simple_mat("SierraManzanita", (0.020, 0.044, 0.013, 1.0), (0.042, 0.068, 0.022, 1.0), 0.66, 0.10)
    m_grass = make_simple_mat("SierraFescue", (0.055, 0.064, 0.018, 1.0), (0.165, 0.108, 0.036, 1.0), 0.72, 0.12)
    m_litter = make_simple_mat("FallenNeedleMat", (0.065, 0.030, 0.011, 1.0), (0.145, 0.068, 0.024, 1.0), 0.88, 0.02)

    # IMPORTANT: Prefix prototype names 00_..03_ so Blender CollectionInfo alphabetical order EXACTLY matches index 0..3!
    # Proto 0 (00_BrackenFern): Real 3D arching Bracken Fern rosette (11 pinnate fronds!)
    mesh = bpy.data.meshes.new("00_BrackenFern"); o = bpy.data.objects.new("00_BrackenFern", mesh)
    col.objects.link(o); o.data.materials.append(m_fern); bm = bmesh.new()
    for f_i in range(11):
        az = f_i * (2.0 * math.pi / 11.0) + rng.uniform(-0.2, 0.2)
        flen = rng.uniform(0.50, 0.88)
        h_arc = rng.uniform(0.28, 0.56)
        dx, dy = math.cos(az), math.sin(az)
        px, py = -dy, dx
        for p_k in range(1, 9):
            pf = p_k / 9.0
            cx, cy = dx * pf * flen, dy * pf * flen
            cz = h_arc * math.sin(pf * math.pi * 0.78)
            pin_l = flen * 0.26 * math.sin(pf * math.pi)
            for side in (-1.0, 1.0):
                p0 = Vector((cx, cy, cz))
                p1 = p0 + Vector((px * side * pin_l + dx * 0.03, py * side * pin_l + dy * 0.03, -0.02))
                w = Vector((dx * 0.024, dy * 0.024, 0.0))
                v0, v1, v2, v3 = bm.verts.new(p0 - w), bm.verts.new(p0 + w), bm.verts.new(p1 + w * 0.35), bm.verts.new(p1 - w * 0.35)
                bm.faces.new((v0, v1, v2, v3)).smooth = True
    bm.to_mesh(mesh); bm.free(); o.location = (0, 0, -50); o.hide_render = True

    # Proto 1 (01_SierraShrub): REAL crooked reddish-brown woody Sierra Manzanita stems + evergreen leaves (ZERO parsley dust!)
    m_stem = make_simple_mat("ManzanitaWoodStem", (0.048, 0.018, 0.011, 1.0), (0.088, 0.032, 0.018, 1.0), 0.76, 0.0)
    mesh = bpy.data.meshes.new("01_SierraShrub"); o = bpy.data.objects.new("01_SierraShrub", mesh)
    col.objects.link(o); o.data.materials.append(m_shrub); o.data.materials.append(m_stem); bm = bmesh.new()
    for st_i in range(7):
        s_az = st_i * (2.0 * math.pi / 7.0) + rng.uniform(-0.3, 0.3)
        s_len = rng.uniform(0.36, 0.62)
        cur = Vector((0.0, 0.0, -0.02))
        sdir = Vector((math.cos(s_az) * 0.72, math.sin(s_az) * 0.72, rng.uniform(0.55, 0.85))).normalized()
        for seg in range(4):
            nxt = cur + sdir * (s_len / 4.0)
            pvec = Vector((-sdir.y, sdir.x, 0.0)).normalized() * (0.012 * (1.0 - 0.5 * seg / 4.0))
            fs = bm.faces.new((bm.verts.new(cur - pvec), bm.verts.new(cur + pvec), bm.verts.new(nxt + pvec * 0.75), bm.verts.new(nxt - pvec * 0.75)))
            fs.material_index = 1
            # Cluster of crisp angled evergreen manzanita leaves along distal woody branches!
            if seg >= 1:
                for _ in range(5):
                    lc = cur.lerp(nxt, float(rng.uniform(0.1, 1.0))) + Vector((rng.normal(0, 0.06), rng.normal(0, 0.06), rng.normal(0, 0.04)))
                    la, lp = rng.uniform(0, 6.28), rng.uniform(-0.6, 0.7)
                    d1 = Vector((math.cos(la) * math.cos(lp), math.sin(la) * math.cos(lp), math.sin(lp))) * 0.052
                    d2 = Vector((-math.sin(la), math.cos(la), 0.15)).normalized() * 0.032
                    fl = bm.faces.new((bm.verts.new(lc - d1), bm.verts.new(lc + d2), bm.verts.new(lc + d1), bm.verts.new(lc - d2)))
                    fl.material_index = 0; fl.smooth = True
            cur = nxt
            sdir = (sdir + Vector((rng.normal(0, 0.25), rng.normal(0, 0.25), rng.uniform(-0.1, 0.2)))).normalized()
    bm.to_mesh(mesh); bm.free(); o.location = (0, 0, -50); o.hide_render = True

    # Proto 2 (02_MeadowGrass): Graceful drooping golden-olive Sierra fescue bunchgrass!
    mesh = bpy.data.meshes.new("02_MeadowGrass"); o = bpy.data.objects.new("02_MeadowGrass", mesh)
    col.objects.link(o); o.data.materials.append(m_grass); bm = bmesh.new()
    for b_i in range(38):
        az = rng.uniform(0, 6.28); r0 = rng.uniform(0, 0.16)
        h_bl = rng.uniform(0.16, 0.44); arch = rng.uniform(0.18, 0.44)
        dx, dy = math.cos(az), math.sin(az); px, py = -dy * 0.0055, dx * 0.0055
        p0 = Vector((r0 * dx, r0 * dy, -0.02))
        p1 = p0 + Vector((dx * arch * 0.45, dy * arch * 0.45, h_bl * 0.65))
        p2 = p0 + Vector((dx * arch, dy * arch, h_bl * 0.44))
        v0a, v0b = bm.verts.new(p0 + Vector((px, py, 0))), bm.verts.new(p0 - Vector((px, py, 0)))
        v1a, v1b = bm.verts.new(p1 + Vector((px * 0.6, py * 0.6, 0))), bm.verts.new(p1 - Vector((px * 0.6, py * 0.6, 0)))
        v2 = bm.verts.new(p2)
        bm.faces.new((v0a, v0b, v1b, v1a)).smooth = True; bm.faces.new((v1a, v1b, v2)).smooth = True
    bm.to_mesh(mesh); bm.free(); o.location = (0, 0, -50); o.hide_render = True

    # Proto 3 (03_NeedleMat): Thick layered flat criss-crossing russet fallen ponderosa pine-needle duff!
    mesh = bpy.data.meshes.new("03_NeedleMat"); o = bpy.data.objects.new("03_NeedleMat", mesh)
    col.objects.link(o); o.data.materials.append(m_litter); bm = bmesh.new()
    for n_i in range(85):
        az = rng.uniform(0, 6.28); cx, cy = rng.uniform(-0.65, 0.65), rng.uniform(-0.65, 0.65)
        ln = rng.uniform(0.18, 0.34); dx, dy = math.cos(az), math.sin(az); px, py = -dy * 0.0065, dx * 0.0065
        z0, z1 = rng.uniform(0.005, 0.028), rng.uniform(0.008, 0.044)
        bm.faces.new((bm.verts.new((cx + px, cy + py, z0)), bm.verts.new((cx - px, cy - py, z0)),
                      bm.verts.new((cx + dx * ln - px, cy + dy * ln - py, z1)), bm.verts.new((cx + dx * ln + px, cy + dy * ln + py, z1))))
    bm.to_mesh(mesh); bm.free(); o.location = (0, 0, -50); o.hide_render = True

    # ECOLOGY-COUPLED Yosemite floor: patchy meadow grass & bracken ferns driven by 180-yr soil_W, ground_light & emergent nurse logs!
    has_eco = (data is not None and "soil_W" in data and "ground_light" in data)
    if has_eco:
        soil_W = data["soil_W"]
        g_light = data["ground_light"]
        X0, X1, Y0, Y1 = [float(v) for v in data["eco_bounds"]]
        n_logs = data["nurse_logs"] if "nurse_logs" in data else np.zeros((0, 5), np.float32)

    pts, dirs, scls, vars_i = [], [], [], []
    fern_patches = [
        (-5.5, -16.2), (6.5, -18.5), (-11.0, -10.5), (9.5, -8.5), (-1.5, -10.0),
        (-13.5, 4.0), (11.5, 4.5), (-17.5, -18.0), (14.5, -14.0), (2.5, 8.0),
        (-9.0, 14.0), (13.0, 16.0), (-20.0, 12.0), (18.0, 8.0), (-3.5, 22.0),
        (28.0, -8.0), (34.0, 6.0), (26.0, 18.0), (-30.0, -8.0), (-28.0, 22.0),
        (-18.0, 28.0), (-8.0, 34.0), (14.0, 32.0), (26.0, 28.0), (38.0, 22.0),
        (-36.0, 34.0), (-22.0, 44.0), (-6.0, 48.0), (8.0, 46.0), (24.0, 42.0), (36.0, 36.0),
        (8.2, -14.5), (-7.4, -15.2),
    ]
    if has_eco and len(n_logs) > 0:
        for lg in n_logs:
            if lg[1] < 85.0:
                fern_patches.append((float(lg[0]), float(lg[1])))

    grass_patches = [
        (-8.5, -24.0), (1.5, -26.0), (10.5, -22.0), (20.5, -20.0), (29.0, -16.0),
        (-15.0, -15.0), (4.5, -13.0), (17.5, -10.0), (28.0, -4.0), (36.0, 4.0),
        (-2.5, -5.0), (13.0, -4.0), (-14.0, 0.5), (-6.0, 9.0), (7.0, 11.0),
        (-18.0, 18.0), (16.0, 22.0), (0.0, 28.0), (-12.0, 32.0), (12.0, 35.0),
        (-28.0, 26.0), (26.0, 26.0), (38.0, 18.0), (-6.0, 44.0), (12.0, 48.0),
        (-22.0, 42.0), (-34.0, 36.0), (32.0, 38.0), (-16.0, 56.0), (6.0, 60.0),
    ]

    # 1) 24,000 Fallen Pine-Needle Carpet Mats across FULL width x in [-82..+82] (ZERO bare sandy margin!)
    for _ in range(24000):
        x, y = rng.uniform(-82.0, 82.0), rng.uniform(-38.0, 96.0)
        pts.append([x, y, terrain_height(x, y)])
        dirs.append([rng.normal(0, 0.05), rng.normal(0, 0.05), 1.0])
        scls.append(float(rng.uniform(1.0, 2.55))); vars_i.append(3)

    # 2) 3,200 Patchy Bracken Ferns & Woody Manzanita Shrubs scaling directly with simulated soil moisture W(x,y)!
    for _ in range(3200):
        pcx, pcy = fern_patches[int(rng.integers(0, len(fern_patches)))]
        x, y = pcx + rng.normal(0, 2.9), pcy + rng.normal(0, 2.9)
        scl_m = 1.0
        if has_eco:
            gx = int(np.clip((x - X0) / (X1 - X0) * (soil_W.shape[1] - 1), 0, soil_W.shape[1] - 1))
            gy = int(np.clip((y - Y0) / (Y1 - Y0) * (soil_W.shape[0] - 1), 0, soil_W.shape[0] - 1))
            scl_m = 0.78 + 0.45 * float(np.clip(soil_W[gy, gx], 0.2, 1.1))
        pts.append([x, y, terrain_height(x, y)])
        dirs.append([rng.normal(0, 0.08), rng.normal(0, 0.08), 1.0])
        is_fern = rng.random() < 0.58
        scls.append(float(rng.uniform(0.60, 1.32) * scl_m if is_fern else rng.uniform(0.60, 1.25) * scl_m))
        vars_i.append(0 if is_fern else 1)

    # 3) 7,200 Patchy Golden-Olive Sunlit Meadow Bunchgrasses scaling with simulated ground Beer-Lambert light!
    for _ in range(7200):
        pcx, pcy = grass_patches[int(rng.integers(0, len(grass_patches)))]
        x, y = pcx + rng.normal(0, 4.4), pcy + rng.normal(0, 4.4)
        scl_g = 1.0
        if has_eco:
            lx = int(np.clip((x - X0) / (X1 - X0) * (g_light.shape[1] - 1), 0, g_light.shape[1] - 1))
            ly = int(np.clip((y - Y0) / (Y1 - Y0) * (g_light.shape[0] - 1), 0, g_light.shape[0] - 1))
            scl_g = 0.75 + 0.50 * float(np.clip(g_light[ly, lx], 0.15, 1.0))
        pts.append([x, y, terrain_height(x, y)])
        dirs.append([rng.normal(0, 0.08), rng.normal(0, 0.08), 1.0])
        scls.append(float(rng.uniform(0.55, 1.55) * scl_g)); vars_i.append(2)

    build_gn_instancer(
        np.array(pts, np.float32), np.array(dirs, np.float32),
        np.array(scls, np.float32), np.array(vars_i, np.int32),
        col, name="YosemiteFloorEcosystem"
    )


def build_sierra_valley_and_mountains(scene: bpy.types.Scene, mat_bark: bpy.types.Material, data=None) -> None:
    # 1. Foreground/Mid-ground Sierra Forest Valley Floor (340m wide x 270m deep — extends well past ALL slope trees, ZERO floating trunks!)
    mesh = bpy.data.meshes.new("SierraValleyFloor")
    obj = bpy.data.objects.new("SierraValleyFloor", mesh)
    scene.collection.objects.link(obj)
    bm = bmesh.new()
    NX, NY = 160, 160
    grid = []
    for j in range(NY + 1):
        y = -48.0 + (j / float(NY)) * 270.0
        row = []
        for i in range(NX + 1):
            x = -170.0 + (i / float(NX)) * 340.0
            row.append(bm.verts.new((x, y, terrain_height(x, y))))
        grid.append(row)
    for j in range(NY):
        for i in range(NX):
            bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])).smooth = True
    bm.to_mesh(mesh); bm.free()

    # Deep rich mottled dark Yosemite forest-floor soil/humus/moss/needle shader!
    mat_g = bpy.data.materials.new("YosemiteForestHumus")
    mat_g.use_nodes = True
    nt = mat_g.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.95
    bsdf.inputs["Specular IOR Level"].default_value = 0.12
    tc = nt.nodes.new("ShaderNodeTexCoord")

    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 0.16; n1.inputs["Detail"].default_value = 10.0; n1.inputs["Roughness"].default_value = 0.75
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 2.4; n2.inputs["Detail"].default_value = 12.0; n2.inputs["Roughness"].default_value = 0.80
    n3 = nt.nodes.new("ShaderNodeTexNoise"); n3.inputs["Scale"].default_value = 26.0; n3.inputs["Detail"].default_value = 12.0; n3.inputs["Roughness"].default_value = 0.85
    for nn in (n1, n2, n3):
        nt.links.new(tc.outputs["Object"], nn.inputs["Vector"])

    m1 = nt.nodes.new("ShaderNodeMix"); m1.data_type = "FLOAT"; m1.inputs[0].default_value = 0.48
    nt.links.new(n1.outputs["Fac"], m1.inputs[2]); nt.links.new(n2.outputs["Fac"], m1.inputs[3])
    m2 = nt.nodes.new("ShaderNodeMix"); m2.data_type = "FLOAT"; m2.inputs[0].default_value = 0.36
    nt.links.new(m1.outputs[0], m2.inputs[2]); nt.links.new(n3.outputs["Fac"], m2.inputs[3])

    rp = nt.nodes.new("ShaderNodeValToRGB"); cr = rp.color_ramp
    cr.elements[0].position = 0.30; cr.elements[0].color = (0.018, 0.011, 0.005, 1.0)
    cr.elements[-1].position = 0.72; cr.elements[-1].color = (0.056, 0.044, 0.022, 1.0)
    e1 = cr.elements.new(0.46); e1.color = (0.055, 0.026, 0.010, 1.0)  # Deep cinnamon pine duff
    e2 = cr.elements.new(0.59); e2.color = (0.025, 0.042, 0.012, 1.0)  # Woodland moss & clover
    nt.links.new(m2.outputs[0], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], bsdf.inputs["Base Color"])

    bmp = nt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 1.0; bmp.inputs["Distance"].default_value = 0.16
    nt.links.new(n3.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    obj.data.materials.append(mat_g)

    # 2. Authentic Distant Yosemite / High Sierra Glacial Granite Mountain Range (SMOOTH 320x160 mesh + realistic slopes + fractured rock & timberline — ZERO origami pyramids!)
    m_mtn = bpy.data.meshes.new("SierraGranitePeaks")
    o_mtn = bpy.data.objects.new("SierraGranitePeaks", m_mtn)
    scene.collection.objects.link(o_mtn)
    bm_m = bmesh.new()
    MX, MY = 320, 140
    rng_m = np.random.default_rng(9412)

    def sierra_glacial_range(nx: int, ny: int) -> np.ndarray:
        """Broad glacially carved Yosemite / Sierra granite massif (natural 24-38 deg slopes, rugged ridgeline, ZERO cartoon spikes!)."""
        h = np.zeros((ny + 1, nx + 1), dtype=np.float32)
        u = np.linspace(0.0, 1.0, nx + 1, dtype=np.float32)
        v = np.linspace(0.0, 1.0, ny + 1, dtype=np.float32)
        UU, VV = np.meshgrid(u, v)
        amp = 1.0
        for oct_i, (fx, fy) in enumerate([(3, 2), (7, 4), (15, 8), (31, 16), (63, 30), (120, 56)]):
            g = rng_m.uniform(-1.0, 1.0, size=(fy + 2, fx + 2)).astype(np.float32)
            gx = UU * fx; gy = VV * fy
            ix = np.clip(gx.astype(np.int32), 0, fx); iy = np.clip(gy.astype(np.int32), 0, fy)
            tx = gx - ix; ty = gy - iy
            sx = tx * tx * (3.0 - 2.0 * tx); sy = ty * ty * (3.0 - 2.0 * ty)
            val = ((1 - sx) * (1 - sy) * g[iy, ix] + sx * (1 - sy) * g[iy, ix + 1]
                   + (1 - sx) * sy * g[iy + 1, ix] + sx * sy * g[iy + 1, ix + 1])
            # Blend broad smooth glacial domes (low octaves) with weathered granite ridge crags (high octaves)!
            if oct_i == 0:
                layer = 0.55 + 0.45 * val
            elif oct_i == 1:
                layer = 1.0 - 0.65 * np.abs(val)
            else:
                layer = (1.0 - np.abs(val)) ** 1.35
            h += amp * layer
            amp *= 0.48
        # Normalize cleanly to [0..1]
        h = (h - h.min()) / max(float(h.max() - h.min()), 1e-5)
        return h

    H_mtn = sierra_glacial_range(MX, MY)
    mgrid = []
    for j in range(MY + 1):
        vf = j / float(MY)
        y = 210.0 + vf * 330.0
        # Broad sweeping massif envelope (rises smoothly out of forested foothills and crests gently!)
        env_y = math.sin(vf * math.pi) ** 0.85
        row = []
        for i in range(MX + 1):
            uf = i / float(MX)
            x = -460.0 + uf * 920.0
            # Gentle natural forested Sierra foothill ridgeline behind the valley (ZERO awkward grey sliver poking out at the frame margin!)
            massif = 0.42 + 0.16 * math.exp(-((uf - 0.28) / 0.26) ** 2)
            z = 10.0 + env_y * massif * (38.0 * float(H_mtn[j, i]) + 14.0)
            row.append(bm_m.verts.new((x, y, z)))
        mgrid.append(row)
    for j in range(MY):
        for i in range(MX):
            bm_m.faces.new((mgrid[j][i], mgrid[j][i + 1], mgrid[j + 1][i + 1], mgrid[j + 1][i])).smooth = True
    bm_m.to_mesh(m_mtn); bm_m.free()

    # Photoreal Distant Yosemite Granite Massif & Pine-Forested Timberline Shader!
    mat_mtn = bpy.data.materials.new("SierraAlpineMountain")
    mat_mtn.use_nodes = True
    nt_m = mat_mtn.node_tree; nt_m.nodes.clear()
    out_m = nt_m.nodes.new("ShaderNodeOutputMaterial")
    bs_m = nt_m.nodes.new("ShaderNodeBsdfPrincipled")
    bs_m.inputs["Roughness"].default_value = 0.96
    bs_m.inputs["Specular IOR Level"].default_value = 0.08
    geo_m = nt_m.nodes.new("ShaderNodeNewGeometry")
    sep_mp = nt_m.nodes.new("ShaderNodeSeparateXYZ"); nt_m.links.new(geo_m.outputs["Position"], sep_mp.inputs["Vector"])
    sep_mn = nt_m.nodes.new("ShaderNodeSeparateXYZ"); nt_m.links.new(geo_m.outputs["Normal"], sep_mn.inputs["Vector"])

    # Vertical granite cliff water-streak & exfoliation fracture texture (stretched slightly vertically like Yosemite walls!)
    mp_m = nt_m.nodes.new("ShaderNodeMapping")
    mp_m.inputs["Scale"].default_value = (1.0, 1.0, 0.42)
    nt_m.links.new(geo_m.outputs["Position"], mp_m.inputs["Vector"])

    n_macro = nt_m.nodes.new("ShaderNodeTexNoise"); n_macro.inputs["Scale"].default_value = 0.028; n_macro.inputs["Detail"].default_value = 14.0; n_macro.inputs["Roughness"].default_value = 0.72
    nt_m.links.new(mp_m.outputs["Vector"], n_macro.inputs["Vector"])
    n_micro = nt_m.nodes.new("ShaderNodeTexNoise"); n_micro.inputs["Scale"].default_value = 0.22; n_micro.inputs["Detail"].default_value = 15.0; n_micro.inputs["Roughness"].default_value = 0.82
    nt_m.links.new(geo_m.outputs["Position"], n_micro.inputs["Vector"])
    n_tree = nt_m.nodes.new("ShaderNodeTexNoise"); n_tree.inputs["Scale"].default_value = 0.55; n_tree.inputs["Detail"].default_value = 12.0; n_tree.inputs["Roughness"].default_value = 0.85
    nt_m.links.new(geo_m.outputs["Position"], n_tree.inputs["Vector"])

    # Combine macro & micro rock detail for genuine weathered fractured Sierra granite color!
    mix_rn = nt_m.nodes.new("ShaderNodeMix"); mix_rn.data_type = "FLOAT"; mix_rn.inputs[0].default_value = 0.42
    nt_m.links.new(n_macro.outputs["Fac"], mix_rn.inputs[2]); nt_m.links.new(n_micro.outputs["Fac"], mix_rn.inputs[3])

    rock_r = nt_m.nodes.new("ShaderNodeValToRGB")
    rock_r.color_ramp.elements[0].position = 0.26; rock_r.color_ramp.elements[0].color = (0.032, 0.036, 0.044, 1.0)  # Dark granite fractures & water streaks
    rock_r.color_ramp.elements[-1].position = 0.74; rock_r.color_ramp.elements[-1].color = (0.145, 0.148, 0.156, 1.0)  # Weathered pale Yosemite granite
    e_rm = rock_r.color_ramp.elements.new(0.50); e_rm.color = (0.075, 0.078, 0.086, 1.0)
    nt_m.links.new(mix_rn.outputs[0], rock_r.inputs["Fac"])

    # Mottled dark pine-forest timberline climbing high up lower slopes & flat benches (natural organic tree-line!)
    tree_r = nt_m.nodes.new("ShaderNodeValToRGB")
    tree_r.color_ramp.elements[0].position = 0.30; tree_r.color_ramp.elements[0].color = (0.012, 0.025, 0.014, 1.0)
    tree_r.color_ramp.elements[-1].position = 0.72; tree_r.color_ramp.elements[-1].color = (0.032, 0.052, 0.024, 1.0)
    nt_m.links.new(n_tree.outputs["Fac"], tree_r.inputs["Fac"])

    # Noise-perturbed timberline elevation (52m..82m) + gentler slopes hold forest patches!
    add_tl = nt_m.nodes.new("ShaderNodeMath"); add_tl.operation = "ADD"
    nt_m.links.new(sep_mp.outputs["Z"], add_tl.inputs[0])
    mul_tn = nt_m.nodes.new("ShaderNodeMath"); mul_tn.operation = "MULTIPLY"; mul_tn.inputs[1].default_value = 26.0
    nt_m.links.new(n_macro.outputs["Fac"], mul_tn.inputs[0])
    nt_m.links.new(mul_tn.outputs["Value"], add_tl.inputs[1])

    el_m = nt_m.nodes.new("ShaderNodeMapRange")
    el_m.inputs["From Min"].default_value = 54.0; el_m.inputs["From Max"].default_value = 84.0
    nt_m.links.new(add_tl.outputs["Value"], el_m.inputs["Value"])

    # Steep cliff faces stay bare granite even at lower elevation!
    steep_m = nt_m.nodes.new("ShaderNodeMapRange")
    steep_m.inputs["From Min"].default_value = 0.72; steep_m.inputs["From Max"].default_value = 0.90; steep_m.inputs["To Min"].default_value = 1.0; steep_m.inputs["To Max"].default_value = 0.0
    nt_m.links.new(sep_mn.outputs["Z"], steep_m.inputs["Value"])
    rock_mask = nt_m.nodes.new("ShaderNodeMath"); rock_mask.operation = "MAXIMUM"
    nt_m.links.new(el_m.outputs["Result"], rock_mask.inputs[0]); nt_m.links.new(steep_m.outputs["Result"], rock_mask.inputs[1])

    mix_mc = nt_m.nodes.new("ShaderNodeMix"); mix_mc.data_type = "RGBA"
    nt_m.links.new(rock_mask.outputs["Value"], mix_mc.inputs[0])
    nt_m.links.new(tree_r.outputs["Color"], mix_mc.inputs[6])
    nt_m.links.new(rock_r.outputs["Color"], mix_mc.inputs[7])
    nt_m.links.new(mix_mc.outputs[2], bs_m.inputs["Base Color"])

    bm_mtn = nt_m.nodes.new("ShaderNodeBump"); bm_mtn.inputs["Strength"].default_value = 1.0; bm_mtn.inputs["Distance"].default_value = 4.5
    nt_m.links.new(mix_rn.outputs[0], bm_mtn.inputs["Height"]); nt_m.links.new(bm_mtn.outputs["Normal"], bs_m.inputs["Normal"])
    nt_m.links.new(bs_m.outputs["BSDF"], out_m.inputs["Surface"])
    o_mtn.data.materials.append(mat_mtn)

    # 3. Sharp Angular Craggy Weathered Sierra Granite Outcrops (subdiv=5, ZERO smooth grey pillows!)
    mat_rock = bpy.data.materials.new("CraggySierraGranite")
    mat_rock.use_nodes = True
    nt_r = mat_rock.node_tree; nt_r.nodes.clear()
    out_r = nt_r.nodes.new("ShaderNodeOutputMaterial")
    bs_r = nt_r.nodes.new("ShaderNodeBsdfPrincipled")
    bs_r.inputs["Roughness"].default_value = 0.86; bs_r.inputs["Specular IOR Level"].default_value = 0.24
    tc_r = nt_r.nodes.new("ShaderNodeTexCoord"); geo_r = nt_r.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt_r.nodes.new("ShaderNodeSeparateXYZ"); nt_r.links.new(geo_r.outputs["Normal"], sep_n.inputs["Vector"])
    nr_sp = nt_r.nodes.new("ShaderNodeTexNoise"); nr_sp.inputs["Scale"].default_value = 32.0; nr_sp.inputs["Detail"].default_value = 12.0; nr_sp.inputs["Roughness"].default_value = 0.82
    nt_r.links.new(tc_r.outputs["Object"], nr_sp.inputs["Vector"])
    nr_vor = nt_r.nodes.new("ShaderNodeTexVoronoi"); nr_vor.feature = "DISTANCE_TO_EDGE"; nr_vor.inputs["Scale"].default_value = 5.5
    nt_r.links.new(tc_r.outputs["Object"], nr_vor.inputs["Vector"])

    rr = nt_r.nodes.new("ShaderNodeValToRGB")
    rr.color_ramp.elements[0].position = 0.28; rr.color_ramp.elements[0].color = (0.024, 0.022, 0.021, 1.0)
    rr.color_ramp.elements[-1].position = 0.74; rr.color_ramp.elements[-1].color = (0.082, 0.078, 0.072, 1.0)
    nt_r.links.new(nr_sp.outputs["Fac"], rr.inputs["Fac"])

    moss_m = nt_r.nodes.new("ShaderNodeMapRange")
    moss_m.inputs["From Min"].default_value = 0.44; moss_m.inputs["From Max"].default_value = 0.80; moss_m.inputs["To Max"].default_value = 0.78
    nt_r.links.new(sep_n.outputs["Z"], moss_m.inputs["Value"])
    mix_m = nt_r.nodes.new("ShaderNodeMix"); mix_m.data_type = "RGBA"
    nt_r.links.new(moss_m.outputs["Result"], mix_m.inputs[0])
    nt_r.links.new(rr.outputs["Color"], mix_m.inputs[6])
    mix_m.inputs[7].default_value = (0.042, 0.036, 0.016, 1.0)  # Deep woodland moss & fallen pine duff embedding boulders!
    nt_r.links.new(mix_m.outputs[2], bs_r.inputs["Base Color"])

    br = nt_r.nodes.new("ShaderNodeBump"); br.inputs["Strength"].default_value = 0.88; br.inputs["Distance"].default_value = 0.08
    nt_r.links.new(nr_vor.outputs["Distance"], br.inputs["Height"]); nt_r.links.new(br.outputs["Normal"], bs_r.inputs["Normal"])
    nt_r.links.new(bs_r.outputs["BSDF"], out_r.inputs["Surface"])

    # Larger deeply-buried weathered granite boulder clusters in foreground AND mid-ground hillside (ZERO small white-grey pebbles!)
    rng = np.random.default_rng(8822)
    rock_spots = [
        (-5.2, -16.2, 2.35), (-3.8, -15.4, 1.35), (6.4, -19.2, 1.95), (-11.2, -11.8, 2.45), (9.5, -8.8, 2.15),
        (-15.5, -18.5, 2.30), (12.8, -15.2, 2.10), (3.2, 4.8, 1.95), (-8.2, 7.5, 2.05),
        (14.2, 6.2, 2.25), (-16.5, 7.2, 2.15), (-22.0, 24.0, 2.65), (-10.0, 32.0, 2.40),
        (4.5, 36.0, 2.55), (18.5, 28.0, 2.50), (-30.0, 38.0, 2.85), (26.0, 42.0, 2.75),
    ]
    for b_i, (rx, ry, rad) in enumerate(rock_spots):
        rz = terrain_height(rx, ry) - rad * 0.36
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=rad, location=(rx, ry, rz))
        rock = bpy.context.active_object
        rock.scale = (rng.uniform(1.1, 1.8), rng.uniform(0.9, 1.5), rng.uniform(0.42, 0.72))
        rock.rotation_euler = (rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), rng.uniform(0, 6.28))
        planes = [Vector((rng.normal(), rng.normal(), rng.normal())).normalized() for _ in range(11)]
        for v in rock.data.vertices:
            co = v.co.copy()
            for pl in planes:
                proj = co.dot(pl)
                if proj > rad * 0.50:
                    co -= pl * ((proj - rad * 0.50) * 0.78)
            crag = (1.0
                    + 0.14 * abs(math.sin(co.x * 3.2 + b_i) * math.cos(co.y * 2.9 - b_i))
                    + 0.055 * math.sin(co.z * 8.5 + co.x * 6.7) * math.cos(co.y * 7.3))
            v.co = co * crag
        for p in rock.data.polygons:
            p.use_smooth = False
        rock.data.materials.append(mat_rock)

    # 4. Dark Weathered Moss-Draped Fallen Deadwood Logs (foreground + mid-slope — ZERO pale salmon hotdogs!)
    mat_log = bpy.data.materials.new("FallenMossyDeadwood")
    mat_log.use_nodes = True
    nt_l = mat_log.node_tree; nt_l.nodes.clear()
    out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
    bs_l = nt_l.nodes.new("ShaderNodeBsdfPrincipled")
    bs_l.inputs["Roughness"].default_value = 0.94; bs_l.inputs["Specular IOR Level"].default_value = 0.12
    geo_l = nt_l.nodes.new("ShaderNodeNewGeometry")
    sep_ln = nt_l.nodes.new("ShaderNodeSeparateXYZ"); nt_l.links.new(geo_l.outputs["Normal"], sep_ln.inputs["Vector"])
    n_l = nt_l.nodes.new("ShaderNodeTexNoise"); n_l.inputs["Scale"].default_value = 16.0; n_l.inputs["Detail"].default_value = 12.0; n_l.inputs["Roughness"].default_value = 0.82
    nt_l.links.new(geo_l.outputs["Position"], n_l.inputs["Vector"])
    rl = nt_l.nodes.new("ShaderNodeValToRGB")
    rl.color_ramp.elements[0].position = 0.25; rl.color_ramp.elements[0].color = (0.018, 0.014, 0.011, 1.0)
    rl.color_ramp.elements[-1].position = 0.78; rl.color_ramp.elements[-1].color = (0.068, 0.048, 0.032, 1.0)
    nt_l.links.new(n_l.outputs["Fac"], rl.inputs["Fac"])
    lm_m = nt_l.nodes.new("ShaderNodeMapRange"); lm_m.inputs["From Min"].default_value = 0.45; lm_m.inputs["From Max"].default_value = 0.85; lm_m.inputs["To Max"].default_value = 0.72
    nt_l.links.new(sep_ln.outputs["Z"], lm_m.inputs["Value"])
    mix_lm = nt_l.nodes.new("ShaderNodeMix"); mix_lm.data_type = "RGBA"
    nt_l.links.new(lm_m.outputs["Result"], mix_lm.inputs[0])
    nt_l.links.new(rl.outputs["Color"], mix_lm.inputs[6])
    mix_lm.inputs[7].default_value = (0.036, 0.042, 0.015, 1.0)  # Dark moss & fallen duff coating fallen logs!
    nt_l.links.new(mix_lm.outputs[2], bs_l.inputs["Base Color"])
    bl = nt_l.nodes.new("ShaderNodeBump"); bl.inputs["Strength"].default_value = 0.95; bl.inputs["Distance"].default_value = 0.06
    nt_l.links.new(n_l.outputs["Fac"], bl.inputs["Height"]); nt_l.links.new(bl.outputs["Normal"], bs_l.inputs["Normal"])
    nt_l.links.new(bs_l.outputs["BSDF"], out_l.inputs["Surface"])

    # Combine foreground clearing fallen logs + ALL emergent fallen nurse logs from 180-yr competitive mortality!
    log_specs = [
        (-7.4, -15.2, 5.6, 0.32, 0.52), (8.2, -14.5, 5.0, 0.28, -0.68),
    ]
    if data is not None and "nurse_logs" in data and len(data["nurse_logs"]) > 0:
        for lg in data["nurse_logs"]:
            if lg[1] < 95.0:
                log_specs.append((float(lg[0]), float(lg[1]), float(lg[2]), float(lg[3]), float(lg[4])))
    else:
        log_specs.extend([(-12.2, 1.8, 5.4, 0.28, 1.08), (11.5, 2.2, 4.8, 0.26, 0.32)])

    for l_i, (lx, ly, llen, lrad, lyaw) in enumerate(log_specs):
        m_log = bpy.data.meshes.new(f"FallenLog_{l_i}")
        o_log = bpy.data.objects.new(f"FallenLog_{l_i}", m_log)
        scene.collection.objects.link(o_log)
        bm_l = bmesh.new(); uvl = bm_l.loops.layers.uv.new("UVMap")
        dx, dy = math.cos(lyaw), math.sin(lyaw)
        px, py = -dy, dx
        rings = []
        for si in range(20):
            sf = si / 19.0
            s_m = (sf - 0.5) * llen
            cx = lx + dx * s_m + px * 0.16 * math.sin(sf * math.pi * 1.4 + l_i)
            cy = ly + dy * s_m + py * 0.16 * math.sin(sf * math.pi * 1.4 + l_i)
            r_s = lrad * (1.18 - 0.48 * sf) * (0.35 if si in (0, 19) else 1.0)
            cz = terrain_height(cx, cy) + r_s * 0.24  # Sunk deeply into pine duff!
            ring = []
            for j in range(18):
                ang = (j / 18.0) * 2.0 * math.pi
                rl_v = r_s * (1.0 + 0.15 * math.sin(3 * ang + sf * 6.0) + 0.08 * math.cos(7 * ang - sf * 11.0))
                ring.append(bm_l.verts.new((cx + px * math.cos(ang) * rl_v, cy + py * math.cos(ang) * rl_v, cz + math.sin(ang) * rl_v)))
            rings.append(ring)
        for si in range(19):
            for j in range(18):
                jn = (j + 1) % 18
                f = bm_l.faces.new((rings[si][j], rings[si][jn], rings[si + 1][jn], rings[si + 1][j]))
                f.smooth = True
                for lp, uvv in zip(f.loops, ((j / 6.0, 1.2 + si * 0.14), ((j + 1) / 6.0, 1.2 + si * 0.14), ((j + 1) / 6.0, 1.2 + (si + 1) * 0.14), (j / 6.0, 1.2 + (si + 1) * 0.14))):
                    lp[uvl].uv = uvv
        bm_l.faces.new(rings[0]); bm_l.faces.new(list(reversed(rings[-1])))
        bm_l.to_mesh(m_log); bm_l.free()
        o_log.data.materials.append(mat_log)

    # 5. Rich Ecology-Coupled Multi-Species Yosemite Forest Floor Ecosystem!
    build_yosemite_forest_floor_ecosystem(scene, data=data)

    # 6. Soft Golden-Hour Yosemite Nishita Sky (Cross-Backlight Rim + Velvety Open-Sky Shadow Fill + Wispy Cirrus!)
    world = bpy.data.worlds.new("YosemiteGoldenClouds")
    scene.world = world
    world.use_nodes = True
    nt_w = world.node_tree; nt_w.nodes.clear()
    out_w = nt_w.nodes.new("ShaderNodeOutputWorld")
    bg_w = nt_w.nodes.new("ShaderNodeBackground")
    bg_w.inputs["Strength"].default_value = 0.56

    sky = nt_w.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(1.10)       # Razor-defined crepuscular light shafts!
    sky.sun_intensity = 2.25                # Blazing golden dawn sunbeams punching dramatically through deep velvety shadows!
    sky.sun_elevation = math.radians(18.5)  # Cuts diagonally straight through Crown Shyness channels & trunks!
    sky.sun_rotation = math.radians(146.0)  # Back-side golden dawn raking angle -> blazing Mie forward-scattered rays!
    sky.altitude = 2100.0
    sky.air_density = 1.05
    sky.dust_density = 1.30
    sky.ozone_density = 1.85

    # Procedural wispy high-altitude golden-lit Sierra cirrus clouds projected onto upper sky dome!
    tc_w = nt_w.nodes.new("ShaderNodeTexCoord")
    sep_w = nt_w.nodes.new("ShaderNodeSeparateXYZ")
    nt_w.links.new(tc_w.outputs["Generated"], sep_w.inputs["Vector"])

    div_x = nt_w.nodes.new("ShaderNodeMath"); div_x.operation = "DIVIDE"
    div_y = nt_w.nodes.new("ShaderNodeMath"); div_y.operation = "DIVIDE"
    z_cl = nt_w.nodes.new("ShaderNodeMath"); z_cl.operation = "MAXIMUM"; z_cl.inputs[1].default_value = 0.08
    nt_w.links.new(sep_w.outputs["Z"], z_cl.inputs[0])
    nt_w.links.new(sep_w.outputs["X"], div_x.inputs[0]); nt_w.links.new(z_cl.outputs["Value"], div_x.inputs[1])
    nt_w.links.new(sep_w.outputs["Y"], div_y.inputs[0]); nt_w.links.new(z_cl.outputs["Value"], div_y.inputs[1])

    # Stretch cirrus delicately along wind vector for authentic high-altitude Sierra mare's-tail cirrus!
    mul_cx = nt_w.nodes.new("ShaderNodeMath"); mul_cx.operation = "MULTIPLY"; mul_cx.inputs[1].default_value = 0.45
    nt_w.links.new(div_x.outputs["Value"], mul_cx.inputs[0])
    comb_c = nt_w.nodes.new("ShaderNodeCombineXYZ")
    nt_w.links.new(mul_cx.outputs["Value"], comb_c.inputs["X"])
    nt_w.links.new(div_y.outputs["Value"], comb_c.inputs["Y"])

    n_cl = nt_w.nodes.new("ShaderNodeTexNoise")
    n_cl.inputs["Scale"].default_value = 0.34; n_cl.inputs["Detail"].default_value = 10.0; n_cl.inputs["Roughness"].default_value = 0.64; n_cl.inputs["Distortion"].default_value = 0.95
    nt_w.links.new(comb_c.outputs["Vector"], n_cl.inputs["Vector"])

    cl_m = nt_w.nodes.new("ShaderNodeMapRange")
    cl_m.inputs["From Min"].default_value = 0.50; cl_m.inputs["From Max"].default_value = 0.78; cl_m.inputs["To Max"].default_value = 0.42
    nt_w.links.new(n_cl.outputs["Fac"], cl_m.inputs["Value"])

    hor_m = nt_w.nodes.new("ShaderNodeMapRange")
    hor_m.inputs["From Min"].default_value = 0.08; hor_m.inputs["From Max"].default_value = 0.25
    nt_w.links.new(sep_w.outputs["Z"], hor_m.inputs["Value"])

    cl_fac0 = nt_w.nodes.new("ShaderNodeMath"); cl_fac0.operation = "MULTIPLY"
    nt_w.links.new(cl_m.outputs["Result"], cl_fac0.inputs[0]); nt_w.links.new(hor_m.outputs["Result"], cl_fac0.inputs[1])

    # Apply wispy cirrus strictly to camera rays so physical Nishita sun & sky GI stay 100% physically pure!
    lp_w = nt_w.nodes.new("ShaderNodeLightPath")
    cl_fac = nt_w.nodes.new("ShaderNodeMath"); cl_fac.operation = "MULTIPLY"
    nt_w.links.new(cl_fac0.outputs["Value"], cl_fac.inputs[0]); nt_w.links.new(lp_w.outputs["Is Camera Ray"], cl_fac.inputs[1])

    # Nishita sky outputs physical radiance (~10-20 linear), so luminous sunlit cirrus wisps match physical sky luminance!
    mix_sky = nt_w.nodes.new("ShaderNodeMix"); mix_sky.data_type = "RGBA"
    nt_w.links.new(cl_fac.outputs["Value"], mix_sky.inputs[0])
    nt_w.links.new(sky.outputs["Color"], mix_sky.inputs[6])
    mix_sky.inputs[7].default_value = (11.5, 11.2, 10.6, 1.0)  # Subtle physical-radiance wispy Sierra cirrus!

    nt_w.links.new(mix_sky.outputs[2], bg_w.inputs["Color"])
    nt_w.links.new(bg_w.outputs["Background"], out_w.inputs["Surface"])

    # 7A. TRUE PHYSICAL HETEROGENEOUS FOREST MORNING-MIST VOLUME (Real Mie g=0.80 Crepuscular God Rays!)
    # Envelops the cool shaded forest microclimate (y = -16..158 m, z = -4..32 m) so open meadow stays crisp
    # while golden sunlight slicing through Crown Shyness channels & towering trunks bursts into real 3D god rays!
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 71.0, 14.0))
    mist = bpy.context.active_object
    mist.name = "ForestGodRayMist"
    mist.scale = (210.0, 174.0, 36.0)
    m_mist = bpy.data.materials.new("YosemiteGodRayMist")
    m_mist.use_nodes = True
    nt_v = m_mist.node_tree; nt_v.nodes.clear()
    ov = nt_v.nodes.new("ShaderNodeOutputMaterial")
    vscat = nt_v.nodes.new("ShaderNodeVolumeScatter")
    vscat.inputs["Color"].default_value = (1.0, 0.90, 0.72, 1.0)  # Rich golden-amber pine-terpene mist (ZERO milky grey!)
    vscat.inputs["Anisotropy"].default_value = 0.87                # Tight physical Mie forward scattering -> dramatic laser-crisp golden shafts, rich dark shadows!

    geo_v = nt_v.nodes.new("ShaderNodeNewGeometry")
    sep_v = nt_v.nodes.new("ShaderNodeSeparateXYZ")
    nt_v.links.new(geo_v.outputs["Position"], sep_v.inputs["Vector"])

    # Height falloff: delicate cool mist hugging shaded forest understory (z < 18 m), crystal-clear above crowns!
    h_fall = nt_v.nodes.new("ShaderNodeMapRange")
    h_fall.inputs["From Min"].default_value = 1.0
    h_fall.inputs["From Max"].default_value = 26.0
    h_fall.inputs["To Min"].default_value = 1.0
    h_fall.inputs["To Max"].default_value = 0.04
    nt_v.links.new(sep_v.outputs["Z"], h_fall.inputs["Value"])

    # Soft front-edge feather (y = -12..+2 m) so outside meadow & close trunk shots stay 100% razor-crisp!
    y_feth = nt_v.nodes.new("ShaderNodeMapRange")
    y_feth.inputs["From Min"].default_value = -12.0
    y_feth.inputs["From Max"].default_value = 2.0
    y_feth.inputs["To Min"].default_value = 0.0
    y_feth.inputs["To Max"].default_value = 1.0
    nt_v.links.new(sep_v.outputs["Y"], y_feth.inputs["Value"])

    # Slow wispy 3D drifting morning mist pockets
    n_mist = nt_v.nodes.new("ShaderNodeTexNoise")
    n_mist.inputs["Scale"].default_value = 0.055
    n_mist.inputs["Detail"].default_value = 4.0
    n_mist.inputs["Roughness"].default_value = 0.60
    nt_v.links.new(geo_v.outputs["Position"], n_mist.inputs["Vector"])
    m_mod = nt_v.nodes.new("ShaderNodeMapRange")
    m_mod.inputs["From Min"].default_value = 0.25; m_mod.inputs["From Max"].default_value = 0.78
    m_mod.inputs["To Min"].default_value = 0.50; m_mod.inputs["To Max"].default_value = 1.55
    nt_v.links.new(n_mist.outputs["Fac"], m_mod.inputs["Value"])

    mul_v1 = nt_v.nodes.new("ShaderNodeMath"); mul_v1.operation = "MULTIPLY"
    nt_v.links.new(h_fall.outputs["Result"], mul_v1.inputs[0]); nt_v.links.new(y_feth.outputs["Result"], mul_v1.inputs[1])
    mul_v2 = nt_v.nodes.new("ShaderNodeMath"); mul_v2.operation = "MULTIPLY"
    nt_v.links.new(mul_v1.outputs["Value"], mul_v2.inputs[0]); nt_v.links.new(m_mod.outputs["Result"], mul_v2.inputs[1])
    mul_v3 = nt_v.nodes.new("ShaderNodeMath"); mul_v3.operation = "MULTIPLY"; mul_v3.inputs[1].default_value = 0.0044
    nt_v.links.new(mul_v2.outputs["Value"], mul_v3.inputs[0])
    nt_v.links.new(mul_v3.outputs["Value"], vscat.inputs["Density"])
    nt_v.links.new(vscat.outputs["Volume"], ov.inputs["Volume"])
    mist.data.materials.append(m_mist)

    # 7B. Distant Yosemite Golden-Blue Aerial Perspective behind the mist zone (y = 158..580 m)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 369.0, 95.0))
    haze = bpy.context.active_object
    haze.name = "AlpineMountainHaze"
    haze.scale = (980.0, 422.0, 220.0)
    m_hz = bpy.data.materials.new("AlpineMountainHaze")
    m_hz.use_nodes = True
    nt_h = m_hz.node_tree; nt_h.nodes.clear()
    oh = nt_h.nodes.new("ShaderNodeOutputMaterial")
    vol = nt_h.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = (0.74, 0.80, 0.94, 1.0)
    vol.inputs["Density"].default_value = 0.00085
    vol.inputs["Anisotropy"].default_value = 0.62
    nt_h.links.new(vol.outputs["Volume"], oh.inputs["Volume"])
    haze.data.materials.append(m_hz)


def build_diverse_distant_forest_slope(scene: bpy.types.Scene, template_cols: list[bpy.types.Collection]) -> None:
    """
    Populate 165 REAL simulated trees climbing up the forested Sierra foothill slope (y = 26..158 m)
    by randomly picking from ALL 6 distinct multi-age archetypes (old-growth, mature, saplings, snags)!
    ZERO clone parking-lot rows! ZERO bare brown gap!
    """
    rng = np.random.default_rng(7788)
    n_templates = len(template_cols)
    placed_xy: list[tuple[float, float]] = [
        (0.0, 0.0), (-14.8, 10.2), (15.2, 11.8), (-8.5, 24.5), (7.8, 26.5),
        (-25.5, 16.5), (-10.2, 4.5), (10.4, 4.8), (-5.2, 16.5), (19.5, 18.5),
    ]
    spawned = 0
    for attempt in range(600):
        if spawned >= 245:
            break
        fy = rng.uniform(28.0, 158.0)  # Strictly inside SierraValleyFloor (y <= 222m) -> ZERO floating trees EVER!
        x_span = 46.0 + fy * 0.88
        fx = rng.uniform(-x_span, x_span)
        # Enforce real ecological trunk spacing (>= 5.0 m) so ZERO twin parallel trunks ever spawn!
        if any((fx - px) ** 2 + (fy - py) ** 2 < 25.0 for px, py in placed_xy):
            continue
        placed_xy.append((fx, fy))
        fz = terrain_height(fx, fy)
        t_col = template_cols[int(rng.integers(0, n_templates))]
        scl = rng.uniform(0.74, 1.36)
        inst = bpy.data.objects.new(f"SierraSlopePine_{spawned}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = t_col
        inst.location = (fx, fy, fz - 0.55)  # Deeply rooted below hillside terrain!
        inst.rotation_euler = (rng.uniform(-0.032, 0.032), rng.uniform(-0.032, 0.032), rng.uniform(0.0, 6.283))
        inst.scale = (scl, scl, scl * rng.uniform(0.88, 1.16))
        scene.collection.objects.link(inst)
        spawned += 1


def setup_camera(name: str, loc: tuple, target: tuple, lens: float, fstop: float = 8.0, use_dof: bool = False) -> bpy.types.Object:
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_end = 1000.0
    if use_dof:
        cd.dof.use_dof = True
        cd.dof.focus_distance = (Vector(target) - Vector(loc)).length
        cd.dof.aperture_fstop = fstop
    co = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(co)
    co.location = loc
    co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return co


def main() -> None:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_cycles_optix(scene, samples=80)

    data = np.load(STAND_NPZ)
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 12
    n_tot = int(data["n_total_trees"][0]) if "n_total_trees" in data else 197
    print(f"[Gate 4 v15 Cycles] Loaded {n_tot} emergent unique trees ({n_fg} full-gnarled foreground): {len(data['br_starts']):,} branches, {len(data['shoot_pos']):,} shoots")

    bark_hgt = load_macro_bark_height_np()
    mat_bark = make_gate3_bark_material()
    mat_dead = make_deadwood_material()
    mat_limb = make_gnarled_limb_bark_material()
    mat_needle = make_pine_needle_material()
    mat_twig, mat_cone, mat_sheath = make_twig_and_cone_materials()
    proto_col = build_forked_pine_spray_prototypes(mat_needle, mat_twig, mat_cone, mat_sheath)

    build_sierra_valley_and_mountains(scene, mat_bark, data=data)

    # Build ALL emergent unique trees (tid 0..n_fg-1 full-gnarled foreground + tid n_fg = receding unique watershed trees!)
    spos, sdir, sscl, svar, stids = data["shoot_pos"], data["shoot_dir"], data["shoot_scl"], data["shoot_var"], data["shoot_tree_ids"]

    for tid in range(n_fg + 1):
        is_batch = (tid == n_fg)
        hi_res = (tid < 6)
        name_w = "DistantUniqueSlopeWood" if is_batch else f"StandTreeWood_{tid}"
        name_n = "DistantUniqueSlopeNeedles" if is_batch else f"StandTreeNeedles_{tid}"
        build_single_tree_wood_mesh(
            data, tid, mat_bark, mat_dead, mat_limb, bark_hgt,
            high_res_trunk=hi_res, is_batch_distant=is_batch, name=name_w
        )
        mask_t = (stids == tid)
        build_gn_instancer(spos[mask_t], sdir[mask_t], sscl[mask_t], svar[mask_t], proto_col, name=name_n)

    print(f"[Gate 4 v15 Cycles] {n_tot}-tree 180-yr EMERGENT ecological forest built in {time.perf_counter()-t0:.2f}s — rendering on OptiX GPU...")

    # Kino Shot 1: 2.35:1 CinemaScope Golden-Hour Yosemite Cathedral Establishing (253 emergent competing trees, 6% sky crown breathing room!)
    cam_hero = setup_camera("CamHeroStand", loc=(-5.0, -44.2, 2.65), target=(-1.0, 4.0, 13.0), lens=20.0, fstop=8.0, use_dof=False)
    scene.camera = cam_hero
    scene.render.filepath = str(OUT_HERO)
    bpy.ops.render.render(write_still=True)

    # Kino Shot 2: Lock 85mm Telephoto Macro cleanly OUTSIDE the crown perimeter onto the frontmost sunlit cone-bearing bough!
    cone_mask = (stids == 0) & (svar == 3)
    if cone_mask.any():
        c_pts = spos[cone_mask]
        # Strictly pick the OUTERMOST front-facing cone spray (minimum Y!) so zero foreground needles obstruct the lens!
        score_c = c_pts[:, 1] + 0.12 * np.abs(c_pts[:, 0]) + 0.06 * np.abs(c_pts[:, 2] - 13.5)
        best_c = c_pts[int(np.argmin(score_c))]
        cam_c_loc = (float(best_c[0] + 0.35), float(best_c[1] - 1.95), float(best_c[2] - 0.14))
        cam_c_tgt = (float(best_c[0]), float(best_c[1]), float(best_c[2] + 0.02))
    else:
        cam_c_loc = (4.2, -6.5, 11.8)
        cam_c_tgt = (0.4, -0.5, 12.8)
    cam_canopy = setup_camera("CamCanopyCloseup", loc=cam_c_loc, target=cam_c_tgt, lens=88.0, fstop=5.6, use_dof=True)
    scene.camera = cam_canopy
    scene.cycles.samples = 112
    scene.render.filepath = str(OUT_CANOPY)
    bpy.ops.render.render(write_still=True)

    # Kino Shot 3: Low Forest-Floor Ecological Dynamics View (mossy fallen log, patchy ferns & grass looking up into soaring cathedral trunks!)
    cam_under = setup_camera("CamUnderstoryKino", loc=(-10.2, -21.5, 1.38), target=(0.5, 8.0, 6.8), lens=23.0, fstop=5.6, use_dof=True)
    scene.camera = cam_under
    scene.cycles.samples = 88
    scene.render.filepath = str(OUT_UNDERSTORY)
    bpy.ops.render.render(write_still=True)

    print(f"[Gate 4 v15 Ecological Forest Cycles OptiX] ALL 3 KINO SHOTS DONE in {time.perf_counter()-t0:.2f}s!")


if __name__ == "__main__":
    main()
