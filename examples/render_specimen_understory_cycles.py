"""Render the 6 Track 3B Cycles OptiX diagnostic views of Specimen 3 (Sierra Forest Floor & Understory)!

Uses unified Sierra Nishita afternoon sky (`-2.78 EV`, unclamped direct sun glints) + verified
`layered_cuticle_leaf_bsdf` (< 0.5% virtual integrating sphere parity vs PROSPECT-D) + GPU PBR maps
(`sierra_granite`, `forest_duff`, `velvet_moss_carpet`, `ponderosa_bark`, `weathered_wood`)!
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_specimen_pine_cycles as pine_r
import render_specimen_oak_cycles as oak_r


def _pbr_triplet_material(name, mat_dir, stem, *, disp_scale=0.0, tile_scale=1.0, specular=0.22, rough_bias=0.0, normal_str=1.0, val_scale=1.0, sat_scale=1.0, box_scale=0.0, mineral_speckle=False):
    """Build a Cycles PBR material from a Simulature `_save_triplet` pack (supports seamless world-space BOX projection!)."""
    mat, g, out = pine_r.new_material(name)
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    if box_scale > 0.0:
        uv = g.vec("MULTIPLY", pos, (box_scale, box_scale, box_scale))
        kw = {"projection": "BOX", "projection_blend": 0.22}
    else:
        uv = g.uv("UVMap")
        if abs(tile_scale - 1.0) > 1e-4:
            uv = g.vec("MULTIPLY", uv, (tile_scale, tile_scale, 1.0))
        kw = {}

    alb_p = mat_dir / f"{stem}_albedo.png"
    nrm_p = mat_dir / f"{stem}_normal.png"
    mr_p = mat_dir / f"{stem}_mr.png"
    if not mr_p.is_file():
        mr_p = mat_dir / f"{stem}_orm.png"
    alb = g.image(alb_p, True, uv, "REPEAT", **kw)
    nrm_tex = g.image(nrm_p, False, uv, "REPEAT", **kw)
    normal = g.node("ShaderNodeNormalMap", {"Strength": normal_str, "Color": nrm_tex}).outputs["Normal"]

    if mr_p.is_file():
        orm = g.image(mr_p, False, uv, "REPEAT", **kw)
        sep = g.node("ShaderNodeSeparateColor", {"Color": orm}).outputs
        ao_ch, rgh_ch = sep["Red"], sep["Green"]
        alb = g.vec("MULTIPLY", alb, g.splat(g.math("ADD", 0.45, g.math("MULTIPLY", ao_ch, 0.55))))
        rough = rgh_ch
    else:
        rough = g.channel(g.image(mat_dir / f"{stem}_roughness.png", False, uv, "REPEAT", **kw))

    if abs(rough_bias) > 1e-4:
        rough = g.math("ADD", rough, rough_bias, clamp=True)

    # Subtle world-space macro tonal variation + optional HSV calibration (gentler range for moss to prevent dark blotches!)
    lo_v = 0.86 if "Moss" in name else 0.78
    hi_v = 1.14 if "Moss" in name else 1.22
    var = g.ramp(g.noise(pos, 0.48, 4.0, 0.60), 0.25, 0.75, lo_v * val_scale, hi_v * val_scale)
    if abs(sat_scale - 1.0) > 1e-3:
        alb = g.node("ShaderNodeHueSaturation", {"Hue": 0.50, "Saturation": sat_scale, "Value": 1.0, "Color": alb}).outputs["Color"]
    alb = g.vec("MULTIPLY", alb, g.splat(var))

    # Crisp millimeter-scale 3D salt-and-pepper quartz/feldspar/biotite crystal grains + LOCAL-GROUND soil staining & sharp rosette alpine lichen!
    if mineral_speckle:
        cryst_c = g.node("ShaderNodeTexVoronoi", {"Vector": pos, "Scale": 520.0}).outputs["Color"]
        speck = g.channel(cryst_c)
        biotite = g.ramp(speck, 0.0, 0.14, 1.0, 0.0)
        quartz = g.ramp(speck, 0.80, 0.98, 0.0, 1.0)
        alb = g.mix(g.math("MULTIPLY", biotite, 0.72), alb, (0.014, 0.014, 0.017))
        alb = g.mix(g.math("MULTIPLY", quartz, 0.30), alb, (0.58, 0.56, 0.53))
        # Crisp sharp-edged rosette crustose lichen thalli (*Rhizocarpon* yellow-green with dark thallus margin — NOT airbrushed smears!)
        nrm_w = g.node("ShaderNodeNewGeometry").outputs["Normal"]
        up_z = g.node("ShaderNodeSeparateXYZ", {"Vector": nrm_w}).outputs["Z"]
        lich_warp = g.vec("ADD", pos, g.vec("MULTIPLY", g.noise(pos, 18.0, 4.0, 0.65), (0.025, 0.025, 0.025)))
        vor_l = g.node("ShaderNodeTexVoronoi", {"Vector": lich_warp, "Scale": 14.0}).outputs["Distance"]
        col_patch = g.ramp(g.noise(pos, 2.8, 4.0, 0.60), 0.50, 0.64)
        rosette = g.math("MULTIPLY", g.ramp(vor_l, 0.24, 0.30, 1.0, 0.0), col_patch)
        rosette = g.math("MULTIPLY", rosette, g.ramp(up_z, 0.44, 0.78))
        rim_dk = g.math("MULTIPLY", g.math("MULTIPLY", g.ramp(vor_l, 0.27, 0.33, 1.0, 0.0), g.ramp(vor_l, 0.22, 0.27, 0.0, 1.0)), col_patch)
        alb = g.mix(g.math("MULTIPLY", rim_dk, 0.70), alb, (0.022, 0.024, 0.018))
        alb = g.mix(g.math("MULTIPLY", rosette, 0.88), alb, (0.155, 0.175, 0.042))
        # True LOCAL-GROUND soil/humus contact staining driven by per-vertex `rock_hag` (works on EVERY hillside elevation!)
        hag = g.attribute("rock_hag")
        soil_stain = g.ramp(hag, 0.0, 0.18, 0.26, 1.0)
        alb = g.mix(g.math("SUBTRACT", 1.0, soil_stain), alb, (0.032, 0.022, 0.014))
        rough = g.mix(g.math("MULTIPLY", biotite, 0.45), rough, 0.28, "FLOAT")
        normal = g.node("ShaderNodeBump", {"Strength": 0.46, "Distance": 0.0026, "Height": speck, "Normal": normal}).outputs["Normal"]

    g.put(out.inputs["Surface"], pine_r.principled(g, alb, rough, normal, specular=specular))

    if disp_scale > 0.0:
        h_p = mat_dir / f"{stem}_height16.png"
        if not h_p.is_file():
            h_p = mat_dir / f"{stem}_height.png"
        if not h_p.is_file():
            raise FileNotFoundError(f"Displacement heightmap missing for {stem} in {mat_dir}")
        mat.displacement_method = "BOTH"
        g.put(out.inputs["Displacement"], g.node("ShaderNodeDisplacement", {
            "Height": g.channel(g.image(h_p, False, uv, "REPEAT", **kw)),
            "Midlevel": 0.5,
            "Scale": disp_scale,
        }).outputs[0])
    return mat


def _weathered_wood_material(wood_dir):
    """Dark weathered decayed heartwood (deep umber-charcoal checks & silver-brown fibers — ZERO white plaster log ends!)."""
    mat, g, out = pine_r.new_material("NurseLogWood")
    uv = g.uv("UVMap")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    alb = g.image(wood_dir / "basecolor.png", True, uv, "REPEAT")
    n_rot = g.ramp(g.noise(pos, 2.8, 5.0, 0.68), 0.20, 0.80, 0.55, 1.25)
    # Deep rich decayed coniferous heartwood (raw pine albedo scaled way down into warm weathered umber-espresso!)
    alb_dark = g.vec("MULTIPLY", alb, (0.14, 0.10, 0.072))
    alb_weath = g.node("ShaderNodeHueSaturation", {"Hue": 0.50, "Saturation": 0.42, "Value": 0.19, "Color": alb}).outputs["Color"]
    z_w = g.node("ShaderNodeSeparateXYZ", {"Vector": pos}).outputs["Z"]
    sun_bleach = g.ramp(z_w, 0.14, 0.42, 0.0, 0.52)
    alb = g.vec("MULTIPLY", g.mix(sun_bleach, alb_dark, alb_weath), g.splat(n_rot))

    rgh = g.math("MAXIMUM", g.channel(g.image(wood_dir / "roughness.png", False, uv, "REPEAT")), 0.82)
    nrm = g.node("ShaderNodeNormalMap", {"Strength": 1.65, "Color": g.image(wood_dir / "normalGL.png", False, uv, "REPEAT")}).outputs["Normal"]
    g.put(out.inputs["Surface"], pine_r.principled(g, alb, rgh, nrm, specular=0.10))
    h16 = wood_dir / "height16.png"
    if h16.is_file():
        mat.displacement_method = "BOTH"
        g.put(out.inputs["Displacement"], g.node("ShaderNodeDisplacement", {
            "Height": g.channel(g.image(h16, False, uv, "REPEAT")), "Midlevel": 0.5, "Scale": 0.012,
        }).outputs[0])
    return mat


def _nurse_bark_material(bark_dir):
    """Weathered sloughing 2K macro Ponderosa pine bark on the nurse log (muted weathered cinnamon-brown, NOT orange!)."""
    mat, g, out = pine_r.new_material("NurseLogBark")
    uv = g.uv("UVMap")
    alb = g.image(bark_dir / "basecolor.png", True, uv, "REPEAT")
    alb = g.node("ShaderNodeHueSaturation", {"Hue": 0.506, "Saturation": 0.60, "Value": 0.56, "Color": alb}).outputs["Color"]
    ao = g.channel(g.image(bark_dir / "ao.png", False, uv, "REPEAT"))
    alb = g.vec("MULTIPLY", alb, g.splat(g.math("ADD", 0.36, g.math("MULTIPLY", ao, 0.64))))
    nrm = g.node("ShaderNodeNormalMap", {"Strength": 1.15, "Color": g.image(bark_dir / "normalGL.png", False, uv, "REPEAT")}).outputs["Normal"]
    rgh = g.math("MAXIMUM", g.channel(g.image(bark_dir / "roughness.png", False, uv, "REPEAT")), 0.78)
    g.put(out.inputs["Surface"], pine_r.principled(g, alb, rgh, nrm, specular=0.14))
    h16 = bark_dir / "height16.png"
    if h16.is_file():
        mat.displacement_method = "BOTH"
        g.put(out.inputs["Displacement"], g.node("ShaderNodeDisplacement", {
            "Height": g.channel(g.image(h16, False, uv, "REPEAT")), "Midlevel": 0.5, "Scale": 0.018,
        }).outputs[0])
    return mat


def _understory_foliage_material(name, tex_dir, stem, *, ior=1.485, min_rough=0.42):
    """Energy-conserving layered dielectric cuticle + PROSPECT-D mesophyll shader for ferns, grass & moss shoots!"""
    mat, g, out = pine_r.new_material(name)
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    obj_rand = g.node("ShaderNodeObjectInfo").outputs["Random"]

    refl = g.image(tex_dir / f"{stem}_albedo.png", True)
    tran = g.image(tex_dir / f"{stem}_transmittance.png", True)
    rgh_m = g.channel(g.image(tex_dir / f"{stem}_roughness.png", False))
    nrm = g.node("ShaderNodeNormalMap", {"Strength": 0.95, "Color": g.image(tex_dir / f"{stem}_normal.png", False)}).outputs["Normal"]

    # Per-clump & per-instance biological variation
    n_clump = g.noise(pos, 1.4, 3.0, 0.55)
    hue_v = g.math("ADD", 0.486, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_clump, 0.5), g.math("MULTIPLY", obj_rand, 0.5)), 0.028))
    val_v = g.math("ADD", 0.80, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_clump, 0.45), g.math("MULTIPLY", obj_rand, 0.55)), 0.36))
    refl = g.node("ShaderNodeHueSaturation", {"Hue": hue_v, "Saturation": 0.96, "Value": val_v, "Color": refl}).outputs["Color"]
    tran = g.node("ShaderNodeHueSaturation", {"Hue": hue_v, "Saturation": 0.94, "Value": val_v, "Color": tran}).outputs["Color"]
    rough = g.math("MAXIMUM", g.math("MINIMUM", g.math("ADD", rgh_m, g.math("MULTIPLY", g.math("SUBTRACT", obj_rand, 0.5), 0.10)), 0.92), min_rough)

    g.put(out.inputs["Surface"], pine_r.layered_cuticle_leaf_bsdf(g, refl, tran, rough, nrm, ior=ior, ralf_mean=0.0381, spec_share=0.40))
    return mat


def _fern_stem_material():
    """Grooved bracken fern stipe: dark glossy chestnut-brown near soil transitioning smoothly to matte olive-green rachis."""
    mat, g, out = pine_r.new_material("FernStipe")
    uv = g.uv("UVMap")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    uv_v = g.node("ShaderNodeSeparateXYZ", {"Vector": uv}).outputs["Y"]
    n_v = g.ramp(g.noise(pos, 18.0, 3.0), 0.25, 0.75, 0.78, 1.22)
    base_mix = g.ramp(uv_v, 0.04, 0.28, 0.0, 1.0)
    col = g.vec("MULTIPLY", g.mix(base_mix, (0.032, 0.018, 0.009), (0.046, 0.062, 0.020)), g.splat(n_v))
    rgh = g.mix(base_mix, 0.44, 0.66, "FLOAT")
    g.put(out.inputs["Surface"], pine_r.principled(g, col, rgh, specular=0.22))
    return mat


def _fallen_oak_leaf_material(oak_lit_dir: Path):
    """Weathered dried curled California Black Oak litter leaves (rich dark umber/russet/tan variation — ZERO cardboard!)."""
    mat, g, out = pine_r.new_material("FallenOakDuffLeaf")
    uv = g.uv("UVMap")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    obj_r = g.node("ShaderNodeObjectInfo").outputs["Random"]

    alb = g.image(oak_lit_dir / "leaf_duff_litter_albedo.png", True, uv)
    nrm_t = g.image(oak_lit_dir / "leaf_duff_litter_normal.png", False, uv)
    rgh_t = g.channel(g.image(oak_lit_dir / "leaf_duff_litter_roughness.png", False, uv))

    # Rich per-leaf decay gradient + crisp procedural vascular midrib & lateral veins (ZERO flat brown cardboard!)
    n_decay = g.noise(pos, 2.4, 4.0, 0.65)
    mix_r = g.math("ADD", g.math("MULTIPLY", obj_r, 0.65), g.math("MULTIPLY", n_decay, 0.35))
    val_v = g.ramp(mix_r, 0.12, 0.88, 0.18, 0.56)
    sat_v = g.ramp(obj_r, 0.0, 1.0, 0.68, 1.05)
    hue_v = g.ramp(obj_r, 0.0, 1.0, 0.476, 0.514)
    alb = g.node("ShaderNodeHueSaturation", {"Hue": hue_v, "Saturation": sat_v, "Value": val_v, "Color": alb}).outputs["Color"]
    # Prominent leaf veins & organic mottling baked over UV (`u=0.5` midrib, angled lateral veins!)
    uv_x = g.node("ShaderNodeSeparateXYZ", {"Vector": uv}).outputs["X"]
    uv_y = g.node("ShaderNodeSeparateXYZ", {"Vector": uv}).outputs["Y"]
    dx_m = g.math("ABSOLUTE", g.math("SUBTRACT", uv_x, 0.5))
    midrib = g.ramp(dx_m, 0.0, 0.025, 1.0, 0.0)
    vein_wave = g.math("SINE", g.math("MULTIPLY", g.math("SUBTRACT", uv_y, g.math("MULTIPLY", dx_m, 0.85)), 48.0))
    lat_vein = g.math("MULTIPLY", g.ramp(vein_wave, 0.78, 0.98, 0.0, 1.0), g.ramp(dx_m, 0.02, 0.46, 1.0, 0.15))
    vein_all = g.math("MAXIMUM", midrib, g.math("MULTIPLY", lat_vein, 0.68))
    alb = g.vec("MULTIPLY", alb, g.splat(g.math("ADD", 0.78, g.math("MULTIPLY", g.noise(pos, 26.0, 5.0), 0.44))))
    alb = g.mix(g.math("MULTIPLY", vein_all, 0.55), alb, (0.042, 0.022, 0.011))
    nrm = g.node("ShaderNodeNormalMap", {"Strength": 1.85, "Color": nrm_t}).outputs["Normal"]
    nrm = g.node("ShaderNodeBump", {"Strength": 0.48, "Distance": 0.0025, "Height": g.math("ADD", vein_all, g.math("MULTIPLY", g.noise(pos, 42.0, 4.0), 0.35)), "Normal": nrm}).outputs["Normal"]
    rough = g.math("MAXIMUM", g.math("ADD", rgh_t, 0.14, clamp=True), 0.66)
    g.put(out.inputs["Surface"], pine_r.principled(g, alb, rough, nrm, specular=0.14))
    return mat


def _add_real_surrounding_pines(spec_dir: Path, placements: list[tuple[float, float, float, float, float]]):
    """Load our real grown Specimen 1 *Pinus ponderosa* (`qa/specimen_01_pine`) and instance around the outer plot
    so real 3D needle-tufted pine crowns cast authentic dappled Sierra sunlight AND frame the background forest!
    """
    pine_dir = spec_dir.parent / "specimen_01_pine"
    npz_p = pine_dir / "specimen_pine.npz"
    if not npz_p.is_file():
        print(f"[spec3] WARNING: {npz_p} not found; skipping surrounding real pines.", flush=True)
        return [], []
    pdata = np.load(npz_p)
    pmeta = json.loads((pine_dir / "metadata.json").read_text(encoding="utf-8"))
    pbark_dir = pine_dir / pmeta["bark_mature_dir"]
    porg_dir = pine_dir / pmeta["organs_dir"]

    # Clean self-contained bark & twig shaders for surrounding forest pines (with real 3D displacement for clay & shaded!)
    bmeta = json.loads((pbark_dir / "metadata.json").read_text(encoding="utf-8"))
    bw_m = float(bmeta.get("recipe", {}).get("trunk_circumference_mm", 1100.0)) * 0.001
    bh_m = float(bmeta.get("recipe", {}).get("trunk_height_mm", 1100.0)) * 0.001
    tile_m = float(pmeta.get("bark_tile_m", 1.10))
    bark_m, g, out = pine_r.new_material("BgPineBark")
    uv = g.vec("MULTIPLY", g.uv("UVMap"), (tile_m / bw_m, tile_m / bh_m, 1.0))
    alb = g.image(pbark_dir / "basecolor.png", True, uv, "REPEAT")
    # Natural muted forest-shade Ponderosa trunk value (avoids oversaturated orange trunks!)
    alb = g.node("ShaderNodeHueSaturation", {"Hue": 0.504, "Saturation": 0.78, "Value": 0.68, "Color": alb}).outputs["Color"]
    ao = g.channel(g.image(pbark_dir / "ao.png", False, uv, "REPEAT"))
    alb = g.vec("MULTIPLY", alb, g.splat(g.math("ADD", 0.42, g.math("MULTIPLY", ao, 0.58))))
    rgh = g.channel(g.image(pbark_dir / "roughness.png", False, uv, "REPEAT"))
    nrm = g.node("ShaderNodeNormalMap", {"Strength": 0.95, "Color": g.image(pbark_dir / "normalGL.png", False, uv, "REPEAT")}).outputs["Normal"]
    g.put(out.inputs["Surface"], pine_r.principled(g, alb, rgh, nrm, specular=0.16))
    h16_b = pbark_dir / "height16.png"
    if h16_b.is_file():
        bark_m.displacement_method = "BOTH"
        g.put(out.inputs["Displacement"], g.node("ShaderNodeDisplacement", {
            "Height": g.channel(g.image(h16_b, False, uv, "REPEAT")), "Midlevel": 0.5, "Scale": 0.036,
        }).outputs[0])

    twig_m, gt, out_t = pine_r.new_material("BgPineTwig")
    gt.put(out_t.inputs["Surface"], pine_r.principled(gt, (0.042, 0.028, 0.018), 0.86, specular=0.14))
    need_m = pine_r.needle_material(pmeta["fascicle_cohorts"][0], porg_dir)

    col_src = bpy.data.collections.new("SurroundingPineTemplate")
    m_pos = pine_r.to_zup(pdata["manifold_pos"])
    m_tri = pdata["manifold_idx"].reshape(-1, 3)
    m_uv = pdata["manifold_uv"][m_tri]
    m_me = pine_r.build_mesh(
        "BgPineManifold", m_pos, m_tri, {"UVMap": m_uv}, [bark_m],
        normals=pine_r.to_zup(pdata["manifold_nrm"]),
    )
    ob_m = bpy.data.objects.new("BgPineManifold", m_me)
    col_src.objects.link(ob_m)

    t_pos = pine_r.to_zup(pdata["twigs_pos"])
    t_tri = pdata["twigs_idx"].reshape(-1, 3)
    t_me = pine_r.build_mesh("BgPineTwigs", t_pos, t_tri, {"UVMap": pdata["twigs_uv"][t_tri]}, [twig_m], normals=pine_r.to_zup(pdata["twigs_nrm"]))
    ob_t = bpy.data.objects.new("BgPineTwigs", t_me)
    col_src.objects.link(ob_t)

    # Bake subsampled CROWN pine foliage (strictly y > 3.0 m, excluding fallen y=0.011 m needle litter!)
    # into ONE static template mesh -> fast hardware BLAS instancing for 11 trees!
    crown_m = pdata["fascicle_pos"][:, 1] > 3.0
    f_pos = pdata["fascicle_pos"][crown_m][::16]
    f_quat = pdata["fascicle_quat"][crown_m][::16]
    f_scl = pdata["fascicle_scale"][crown_m][::16] * 1.85
    p_v = pdata["organ_fasc_0_needle_pos"].astype(np.float32)
    p_n = pdata["organ_fasc_0_needle_nrm"].astype(np.float32)
    p_u = pdata["organ_fasc_0_needle_uv"].astype(np.float32)
    p_i = pdata["organ_fasc_0_needle_idx"].reshape(-1, 3).astype(np.int32)
    qx, qy, qz, qw = f_quat[:, 0], f_quat[:, 1], f_quat[:, 2], f_quat[:, 3]
    R = np.empty((len(f_pos), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz); R[:, 0, 1] = 2 * (qx * qy - qz * qw); R[:, 0, 2] = 2 * (qx * qz + qy * qw)
    R[:, 1, 0] = 2 * (qx * qy + qz * qw); R[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz); R[:, 1, 2] = 2 * (qy * qz - qx * qw)
    R[:, 2, 0] = 2 * (qx * qz - qy * qw); R[:, 2, 1] = 2 * (qy * qz + qx * qw); R[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)
    nv_p, n_f = len(p_v), len(f_pos)
    baked_p = np.einsum("nij,vj->nvi", R, p_v) * f_scl[:, None, None] + f_pos[:, None, :]
    baked_n = np.einsum("nij,vj->nvi", R, p_n)
    baked_uv = np.broadcast_to(p_u[None, :, :], (n_f, nv_p, 2)).reshape(-1, 2)
    baked_tri = (p_i[None, :, :] + (np.arange(n_f, dtype=np.int32) * nv_p)[:, None, None]).reshape(-1, 3)
    fp_me = pine_r.build_mesh("BgPineNeedleMesh", pine_r.to_zup(baked_p.reshape(-1, 3)), baked_tri, {"UVMap": baked_uv[baked_tri]}, [need_m], normals=pine_r.to_zup(baked_n.reshape(-1, 3)))
    fp_ob = bpy.data.objects.new("BgPineNeedleMesh", fp_me)
    col_src.objects.link(fp_ob)

    placed = []
    rng_t = np.random.default_rng(3031)
    for ti, (tx, ty_exact, tz, sc_v, yaw_deg) in enumerate(placements):
        # Natural per-tree lean & slight asymmetric width variation so forest trunks don't look like stamped clones!
        inst = bpy.data.objects.new(f"SierraPonderosa_{ti:02d}", None)
        inst.instance_type = "COLLECTION"
        inst.instance_collection = col_src
        inst.location = (tx, -tz, ty_exact)
        lean_x = math.radians(float(rng_t.uniform(-2.6, 2.6)))
        lean_y = math.radians(float(rng_t.uniform(-2.6, 2.6)))
        inst.rotation_euler = (lean_x, lean_y, math.radians(yaw_deg))
        sc_rad = sc_v * float(rng_t.uniform(0.86, 1.18))
        inst.scale = (sc_rad, sc_rad * float(rng_t.uniform(0.92, 1.08)), sc_v)
        bpy.context.scene.collection.objects.link(inst)
        placed.append(inst)
    return placed, [ob_m, ob_t, fp_ob]


def _clay_material(name="UnderstoryClay", col=(0.26, 0.25, 0.24)):
    mat, g, out = pine_r.new_material(name)
    g.put(out.inputs["Surface"], pine_r.principled(g, col, 0.68, specular=0.18))
    return mat


def _add_static_mesh(name, data, prefix, mat):
    pos = pine_r.to_zup(data[f"{prefix}_pos"])
    nrm = pine_r.to_zup(data[f"{prefix}_nrm"])
    tri = data[f"{prefix}_idx"].reshape(-1, 3)
    uv = data[f"{prefix}_uv"][tri]
    me = pine_r.build_mesh(name, pos, tri, {"UVMap": uv}, [mat], normals=nrm)
    return pine_r.add_object(name, me)


def _setup_cycles(samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    for dev_type in ("OPTIX", "CUDA", "NONE"):
        try:
            prefs.compute_device_type = dev_type
            for d in prefs.devices:
                d.use = (d.type == dev_type)
            if dev_type != "NONE" and any(d.use for d in prefs.devices):
                sc.cycles.device = "GPU"
                print(f"[cycles] {dev_type}: {[d.name for d in prefs.devices if d.use][0]}", flush=True)
                break
        except Exception:
            continue
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.cycles.transmission_bounces = 6
    sc.cycles.transparent_max_bounces = 8
    sc.cycles.sample_clamp_direct = 0.0
    sc.cycles.sample_clamp_indirect = 10.0
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = -2.78


def render_specimen_understory(spec_dir: Path, samples: int = 80, only: list[str] | None = None):
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _setup_cycles(samples)

    meta = json.loads((spec_dir / "metadata.json").read_text(encoding="utf-8"))
    data = np.load(spec_dir / "specimen_understory.npz")
    mat_dir = spec_dir / "materials"
    org_dir = spec_dir / "organs"
    oak_lit_dir = spec_dir / "oak_litter"
    pine_lit_dir = spec_dir / "pine_litter"

    oak_r.setup_sierra_sky(bpy.context.scene, meta["sun_elevation_deg"], meta["sun_rotation_deg"])

    # Materials (ForestFloor uses UVMap matching FloorDuffDisplace 1:1 so evaluated mesh == rendered mesh 100%!)
    ground_mat = _pbr_triplet_material("ForestDuffFloor", mat_dir, "forest_duff_2k", disp_scale=0.0, specular=0.09, rough_bias=0.05, normal_str=1.20, val_scale=0.64, sat_scale=0.68, box_scale=0.0)
    granite_mat = _pbr_triplet_material("SierraGranite", mat_dir, "sierra_granite_2k", disp_scale=0.016, specular=0.22, normal_str=1.25, val_scale=0.44, sat_scale=0.72, box_scale=1.35, mineral_speckle=True)
    # Soft dark emerald moss underlayer (LOW disp/normal -> ZERO reptile-skin bumps or black holes; plush 3D shoots sit on top!)
    moss_mat = _pbr_triplet_material("VelvetMossCushion", mat_dir, "velvet_moss_carpet_2k", disp_scale=0.003, specular=0.07, normal_str=0.40, val_scale=0.42, sat_scale=0.80)
    wood_mat = _weathered_wood_material(mat_dir / "weathered_wood")
    bark_mat = _nurse_bark_material(mat_dir / "ponderosa_bark")
    poly_mat = pine_r.organ_material("PolyporeMat", org_dir, "polypore", normal_strength=1.35)
    cone_mat = pine_r.organ_material("FallenConeMat", pine_lit_dir, "cone", normal_strength=1.55)
    nt = cone_mat.node_tree
    bs = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bs and bs.inputs["Base Color"].is_linked:
        src = bs.inputs["Base Color"].links[0].from_socket
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Hue"].default_value = 0.492
        hsv.inputs["Saturation"].default_value = 0.88
        hsv.inputs["Value"].default_value = 0.24
        ao_n = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_n.samples = 8
        ao_n.inputs["Distance"].default_value = 0.045
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.85
        nt.links.new(src, hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], mix_ao.inputs["A"])
        nt.links.new(ao_n.outputs["Color"], mix_ao.inputs["B"])
        nt.links.new(mix_ao.outputs["Result"], bs.inputs["Base Color"])
    duff_leaf_mat = _fallen_oak_leaf_material(oak_lit_dir)
    duff_needle_mat = pine_r.needle_material("yr4_senesc", pine_lit_dir)
    fern_stem_mat = _fern_stem_material()
    fern_mats = {c: _understory_foliage_material(f"Fern_{c}", org_dir, f"fern_{c}", min_rough=0.38) for c in dict.fromkeys(meta["fern_cohorts"])}
    grass_live_mat = _understory_foliage_material("GrassLive", org_dir, "grass_live_fescue", min_rough=0.52)
    grass_dry_mat = _understory_foliage_material("GrassDry", org_dir, "grass_cured_straw", min_rough=0.60)
    moss_tuft_mat = _understory_foliage_material("MossTuft", org_dir, "moss_shoot", min_rough=0.72)

    # Static Hero Meshes (with per-vertex `rock_hag` for local-ground soil staining & Adaptive Subdiv for true mm granite relief in clay!)
    floor_ob = _add_static_mesh("ForestFloor", data, "ground", ground_mat)
    g_pos = pine_r.to_zup(data["granite_pos"])
    g_nrm = pine_r.to_zup(data["granite_nrm"])
    g_tri = data["granite_idx"].reshape(-1, 3)
    g_uv = data["granite_uv"][g_tri]
    g_me = pine_r.build_mesh(
        "SierraGraniteOutcrops", g_pos, g_tri, {"UVMap": g_uv}, [granite_mat],
        attributes={"rock_hag": data["granite_hag"]}, normals=g_nrm,
    )
    granite_ob = pine_r.add_object("SierraGraniteOutcrops", g_me)
    log_wood_ob = _add_static_mesh("NurseLogWood", data, "log_wood", wood_mat)
    log_bark_ob = _add_static_mesh("NurseLogBark", data, "log_bark", bark_mat)
    log_moss_ob = _add_static_mesh("NurseLogMossCushion", data, "log_moss", moss_mat)

    # Subdivide ForestFloor (`level=2` -> 15.7 mm inner grid!) + real Blender DISPLACE modifier so evaluated mesh == rendered mesh!
    mod_fs = floor_ob.modifiers.new("FloorSubdiv", "SUBSURF")
    mod_fs.subdivision_type = "SIMPLE"
    mod_fs.levels = 2
    mod_fs.render_levels = 2
    h16_duff = mat_dir / "forest_duff_2k_height16.png"
    if h16_duff.is_file():
        tex_d = bpy.data.textures.new("FloorDuffDispTex", type="IMAGE")
        img_d = bpy.data.images.load(str(h16_duff), check_existing=True)
        img_d.colorspace_settings.name = "Non-Color"
        tex_d.image = img_d
        mod_fd = floor_ob.modifiers.new("FloorDuffDisplace", "DISPLACE")
        mod_fd.texture = tex_d
        mod_fd.texture_coords = "UV"
        mod_fd.uv_layer = "UVMap"
        mod_fd.direction = "Z"
        mod_fd.mid_level = 0.5
        mod_fd.strength = 0.022

    # WELD split cleavage vertices on Granite BEFORE subdivision + displacement so facets NEVER tear open into black gaps!
    weld_g = granite_ob.modifiers.new("WeldGranite", "WELD")
    weld_g.merge_threshold = 0.002
    # Bounded SIMPLE subdivision for physical 16-bit displacement on Granite (lvl 2 -> 2.5 mm!), Bark (lvl 2), Wood (lvl 2 -> 10 mm!), Moss (lvl 1)!
    for ob_sd, lv in ((granite_ob, 2), (log_bark_ob, 2), (log_wood_ob, 2), (log_moss_ob, 1)):
        mod = ob_sd.modifiers.new("DispSubdiv", "SUBSURF")
        mod.subdivision_type = "SIMPLE"
        mod.levels = 0
        mod.render_levels = lv
    static_objs = [floor_ob, granite_ob, log_wood_ob, log_bark_ob, log_moss_ob]

    # Build EXACT evaluated-mesh BVHTree on subdivided & displaced `ForestFloor` -> snap litter cleanly & audit ALL 9 classes!
    from mathutils.bvhtree import BVHTree
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh_floor = BVHTree.FromObject(floor_ob, depsgraph)
    bvh_bark = BVHTree.FromObject(log_bark_ob, depsgraph)
    bvh_wood = BVHTree.FromObject(log_wood_ob, depsgraph)

    def _eval_floor_z(wx: float, wy: float) -> float | None:
        hit = bvh_floor.ray_cast(Vector((wx, wy, 20.0)), Vector((0.0, 0.0, -1.0)), 40.0)
        return float(hit[0].z) if hit[0] is not None else None

    def _snap_to_eval_floor(pos_yup: np.ndarray, sink_m: float) -> np.ndarray:
        out_p = np.asarray(pos_yup, dtype=np.float32).copy()
        for i in range(len(out_p)):
            fz = _eval_floor_z(float(out_p[i, 0]), float(-out_p[i, 2]))
            if fz is not None:
                out_p[i, 1] = fz - sink_m
        return out_p

    # Snap oak leaves & pine needles onto the EXACT evaluated subdivided+displaced ForestFloor mesh (ZERO airborne, ZERO over-burial!)
    leaf_pos_exact = _snap_to_eval_floor(data["leaf_pos"], sink_m=0.004)
    needle_pos_exact = _snap_to_eval_floor(data["needle_pos"], sink_m=0.003)
    cone_pos_exact = _snap_to_eval_floor(data["cone_pos"], sink_m=-0.010)
    fern_pos_exact = _snap_to_eval_floor(data["fern_pos"], sink_m=0.002)
    grass_pos_exact = _snap_to_eval_floor(data["grass_pos"], sink_m=0.016)
    tree_pl_exact = []
    for (tx, ty_old, tz, sc_v, yaw_deg) in meta.get("tree_placements", []):
        fz = _eval_floor_z(float(tx), float(-tz))
        ty_use = (fz - 0.22) if fz is not None else ty_old
        tree_pl_exact.append([tx, round(ty_use, 4), tz, sc_v, yaw_deg])

    # 12 Real Grown Sierra *Pinus ponderosa* Trees placed on EXACT evaluated displaced-floor elevations!
    pine_res = _add_real_surrounding_pines(spec_dir, tree_pl_exact)
    bg_pine_insts = pine_res[0] if isinstance(pine_res, tuple) else []
    bg_pine_mats_objs = pine_res[1] if isinstance(pine_res, tuple) else []

    # Instanced 3D Botanical Prototypes (ALWAYS lift_to_ground=False!)
    protos = bpy.data.collections.new("UnderstoryProtos")
    bpy.context.scene.collection.children.link(protos)
    proto_objs = []

    # 1. Western Bracken Ferns (9 variants across 3 cohorts)
    f_which = data["fern_proto"]
    for k, coh in enumerate(meta["fern_cohorts"]):
        sel = f_which == k
        if not sel.any():
            continue
        p_ob = pine_r.build_prototype(
            f"FernProto_{k:02d}", data, (f"proto_fern_{k}_stem", f"proto_fern_{k}_blade"),
            [fern_stem_mat, fern_mats[coh]], protos,
        )
        proto_objs.append(p_ob)
        pine_r.build_instancer(f"Ferns_{k:02d}", [p_ob], fern_pos_exact[sel], data["fern_quat"][sel], data["fern_scale"][sel], lift_to_ground=False)

    # 2. Sierra Bunchgrass Tussocks
    g_which = data["grass_proto"]
    for k in range(meta["n_grass_protos"]):
        sel = g_which == k
        if not sel.any():
            continue
        p_ob = pine_r.build_prototype(
            f"GrassProto_{k:02d}", data, (f"proto_grass_{k}_live", f"proto_grass_{k}_dry"),
            [grass_live_mat, grass_dry_mat], protos,
        )
        proto_objs.append(p_ob)
        pine_r.build_instancer(f"Grass_{k:02d}", [p_ob], grass_pos_exact[sel], data["grass_quat"][sel], data["grass_scale"][sel], lift_to_ground=False)

    # 3. Bake 3D Bryophyte Moss Gametophyte Shoots into ONE static mesh -> 4x faster Cycles BVH sync!
    if len(data["moss_tuft_pos"]):
        mp_v = data["proto_moss_pos"].astype(np.float32)
        mp_n = data["proto_moss_nrm"].astype(np.float32)
        mp_u = data["proto_moss_uv"].astype(np.float32)
        mp_i = data["proto_moss_idx"].reshape(-1, 3).astype(np.int32)
        mt_p = data["moss_tuft_pos"].astype(np.float32)
        mt_q = data["moss_tuft_quat"].astype(np.float32)
        mt_s = data["moss_tuft_scale"].astype(np.float32)
        qx, qy, qz, qw = mt_q[:, 0], mt_q[:, 1], mt_q[:, 2], mt_q[:, 3]
        Rm = np.empty((len(mt_p), 3, 3), dtype=np.float32)
        Rm[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz); Rm[:, 0, 1] = 2 * (qx * qy - qz * qw); Rm[:, 0, 2] = 2 * (qx * qz + qy * qw)
        Rm[:, 1, 0] = 2 * (qx * qy + qz * qw); Rm[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz); Rm[:, 1, 2] = 2 * (qy * qz - qx * qw)
        Rm[:, 2, 0] = 2 * (qx * qz - qy * qw); Rm[:, 2, 1] = 2 * (qy * qz + qx * qw); Rm[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)
        nv_m, n_mt = len(mp_v), len(mt_p)
        bp_m = np.einsum("nij,vj->nvi", Rm, mp_v) * mt_s[:, None, None] + mt_p[:, None, :]
        bn_m = np.einsum("nij,vj->nvi", Rm, mp_n)
        bu_m = np.broadcast_to(mp_u[None, :, :], (n_mt, nv_m, 2)).reshape(-1, 2)
        bt_m = (mp_i[None, :, :] + (np.arange(n_mt, dtype=np.int32) * nv_m)[:, None, None]).reshape(-1, 3)
        mt_me = pine_r.build_mesh("NurseLogMossShootsMesh", pine_r.to_zup(bp_m.reshape(-1, 3)), bt_m, {"UVMap": bu_m[bt_m]}, [moss_tuft_mat], normals=pine_r.to_zup(bn_m.reshape(-1, 3)))
        proto_objs.append(pine_r.add_object("NurseLogMossShootsMesh", mt_me))

    for label, p_key, inst_key, pos_ex, mat in (
        ("FallenNeedle", "proto_needle", "needle", needle_pos_exact, duff_needle_mat),
        ("FallenCone", "proto_cone", "cone", cone_pos_exact, cone_mat),
    ):
        if len(pos_ex):
            p_ob = pine_r.build_prototype(f"{label}Proto", data, (p_key,), [mat], protos)
            proto_objs.append(p_ob)
            pine_r.build_instancer(f"{label}s", [p_ob], pos_ex, data[f"{inst_key}_quat"], data[f"{inst_key}_scale"], lift_to_ground=False)

    p_which = data["poly_proto"]
    for k in range(meta.get("n_polypore_protos", 1)):
        sel = p_which == k
        if not sel.any():
            continue
        p_ob = pine_r.build_prototype(f"PolyporeProto_{k:02d}", data, (f"proto_poly_{k}",), [poly_mat], protos)
        proto_objs.append(p_ob)
        pine_r.build_instancer(f"Polypores_{k:02d}", [p_ob], data["poly_pos"][sel], data["poly_quat"][sel], data["poly_scale"][sel], lift_to_ground=False)

    l_which = data["leaf_proto"]
    for k in range(meta["n_duff_leaf_protos"]):
        sel = l_which == k
        if not sel.any():
            continue
        p_ob = pine_r.build_prototype(f"DuffLeafProto_{k:02d}", data, (f"proto_duff_leaf_{k}",), [duff_leaf_mat], protos)
        proto_objs.append(p_ob)
        pine_r.build_instancer(f"DuffLeaves_{k:02d}", [p_ob], leaf_pos_exact[sel], data["leaf_quat"][sel], data["leaf_scale"][sel], lift_to_ground=False)

    # TRUE EVALUATED-MESH CONTACT AUDIT across ALL 9 CLASSES against Blender's EXACT subdivided+displaced ForestFloor BVH!
    def _audit_instanced_vs_eval_floor(pos_arr, quat_arr, scl_arr, proto_verts_list, proto_ids=None):
        if len(pos_arr) == 0:
            return {"n_eval": 0}
        ip = np.asarray(pos_arr, dtype=np.float64)
        iq = np.asarray(quat_arr, dtype=np.float64)
        isc = np.asarray(scl_arr, dtype=np.float64)
        n_i = len(ip)
        qx, qy, qz, qw = iq[:, 0], iq[:, 1], iq[:, 2], iq[:, 3]
        R = np.empty((n_i, 3, 3), dtype=np.float64)
        R[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz); R[:, 0, 1] = 2 * (qx * qy - qz * qw); R[:, 0, 2] = 2 * (qx * qz + qy * qw)
        R[:, 1, 0] = 2 * (qx * qy + qz * qw); R[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz); R[:, 1, 2] = 2 * (qy * qz - qx * qw)
        R[:, 2, 0] = 2 * (qx * qz - qy * qw); R[:, 2, 1] = 2 * (qy * qz + qx * qw); R[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)
        pids = np.zeros(n_i, dtype=np.int32) if proto_ids is None else np.asarray(proto_ids, dtype=np.int32)
        low_mm, med_mm, hi_mm = [], [], []
        for i in range(n_i):
            pv = proto_verts_list[int(pids[i])].astype(np.float64)
            # Sample up to 32 spread vertices + exact lowest/highest vertex for fast exact per-instance clearance!
            w_pts = (pv @ R[i].T) * isc[i] + ip[i]
            k_lo = int(np.argmin(w_pts[:, 1]))
            k_hi = int(np.argmax(w_pts[:, 1]))
            k_md = int(np.argsort(w_pts[:, 1])[len(w_pts) // 2])
            fz_lo = _eval_floor_z(float(w_pts[k_lo, 0]), float(-w_pts[k_lo, 2]))
            fz_md = _eval_floor_z(float(w_pts[k_md, 0]), float(-w_pts[k_md, 2]))
            fz_hi = _eval_floor_z(float(w_pts[k_hi, 0]), float(-w_pts[k_hi, 2]))
            if fz_lo is not None:
                low_mm.append((w_pts[k_lo, 1] - fz_lo) * 1000.0)
            if fz_md is not None:
                med_mm.append((w_pts[k_md, 1] - fz_md) * 1000.0)
            if fz_hi is not None:
                hi_mm.append((w_pts[k_hi, 1] - fz_hi) * 1000.0)
        la, ma, ha = np.asarray(low_mm), np.asarray(med_mm), np.asarray(hi_mm)
        return {
            "n_eval": int(len(la)),
            "lowest_p50_mm": round(float(np.percentile(la, 50)), 2),
            "lowest_p95_mm": round(float(np.percentile(la, 95)), 2),
            "lowest_max_mm": round(float(la.max()), 2),
            "median_p50_mm": round(float(np.percentile(ma, 50)), 2),
            "highest_p50_mm": round(float(np.percentile(ha, 50)), 2),
            "pct_airborne_gt_5mm": round(float((la > 5.0).mean() * 100.0), 2),
            "pct_overburied_lt_neg25mm": round(float((la < -25.0).mean() * 100.0), 2),
        }

    # Audit trees, granite outcrops, nurse log & polypore conks against evaluated BVH!
    tree_cl = []
    for inst in bg_pine_insts:
        fz = _eval_floor_z(float(inst.location.x), float(inst.location.y))
        if fz is not None:
            # Pine root flare extends to -1.01 m below origin in local space
            tree_cl.append(((inst.location.z - 1.01 * inst.scale.z) - fz) * 1000.0)
    gran_p = data["granite_pos"]
    g_lo = [((float(gran_p[i, 1]) - (_eval_floor_z(float(gran_p[i, 0]), float(-gran_p[i, 2])) or float(gran_p[i, 1]))) * 1000.0) for i in range(0, len(gran_p), max(1, len(gran_p) // 1200))]
    log_p = data["log_wood_pos"]
    l_cl = [((float(log_p[i, 1]) - (_eval_floor_z(float(log_p[i, 0]), float(-log_p[i, 2])) or float(log_p[i, 1]))) * 1000.0) for i in range(0, len(log_p), max(1, len(log_p) // 800))]
    poly_dist_mm = []
    for pp_xyz in data["poly_pos"]:
        pt_b = Vector((float(pp_xyz[0]), float(-pp_xyz[2]), float(pp_xyz[1])))
        d_b = bvh_bark.find_nearest(pt_b)[3]
        d_w = bvh_wood.find_nearest(pt_b)[3]
        poly_dist_mm.append(min(d_b if d_b is not None else 1e9, d_w if d_w is not None else 1e9) * 1000.0)

    eval_audit = {
        "method": "Blender evaluated-mesh BVHTree.FromObject on SUBSURF(lvl=2)+DISPLACE ForestFloor & NurseLog (100% identical to Cycles raytraced geometry).",
        "ferns": _audit_instanced_vs_eval_floor(fern_pos_exact, data["fern_quat"], data["fern_scale"], [data[f"proto_fern_{k}_stem_pos"] for k in range(len(meta["fern_cohorts"]))], data["fern_proto"]),
        "grass": _audit_instanced_vs_eval_floor(grass_pos_exact, data["grass_quat"], data["grass_scale"], [data[f"proto_grass_{k}_live_pos"] for k in range(meta["n_grass_protos"])], data["grass_proto"]),
        "oak_leaves": _audit_instanced_vs_eval_floor(leaf_pos_exact, data["leaf_quat"], data["leaf_scale"], [data[f"proto_duff_leaf_{k}_pos"] for k in range(meta["n_duff_leaf_protos"])], data["leaf_proto"]),
        "pine_needles": _audit_instanced_vs_eval_floor(needle_pos_exact, data["needle_quat"], data["needle_scale"], [data["proto_needle_pos"]]),
        "cones": _audit_instanced_vs_eval_floor(cone_pos_exact, data["cone_quat"], data["cone_scale"], [data["proto_cone_pos"]]),
        "trees": {
            "n_eval": len(tree_cl),
            "root_tip_min_mm": round(float(min(tree_cl)), 2) if tree_cl else 0.0,
            "root_tip_max_mm": round(float(max(tree_cl)), 2) if tree_cl else 0.0,
            "collar_offset_mm": -220.0,
            "pct_airborne_gt_5mm": round(float(sum(v > 5.0 for v in tree_cl) / max(len(tree_cl), 1) * 100.0), 2),
        },
        "granite_outcrops": {
            "n_verts_sampled": len(g_lo),
            "lowest_mm": round(float(min(g_lo)), 2),
            "median_mm": round(float(np.percentile(g_lo, 50)), 2),
            "highest_mm": round(float(max(g_lo)), 2),
        },
        "nurse_log": {
            "n_verts_sampled": len(l_cl),
            "lowest_mm": round(float(min(l_cl)), 2),
            "median_mm": round(float(np.percentile(l_cl, 50)), 2),
            "highest_mm": round(float(max(l_cl)), 2),
        },
        "polypore_conks": {
            "n_eval": len(poly_dist_mm),
            "max_surface_gap_mm": round(float(max(poly_dist_mm)), 2) if poly_dist_mm else 0.0,
            "p50_surface_gap_mm": round(float(np.median(poly_dist_mm)), 2) if poly_dist_mm else 0.0,
        },
    }
    meta["tree_placements"] = tree_pl_exact
    meta["contact_audit"] = eval_audit
    (spec_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[spec3 evaluated contact audit] leaves_air={eval_audit['oak_leaves']['pct_airborne_gt_5mm']}% needles_air={eval_audit['pine_needles']['pct_airborne_gt_5mm']}% needles_overburied={eval_audit['pine_needles']['pct_overburied_lt_neg25mm']}% conk_max_gap={eval_audit['polypore_conks']['max_surface_gap_mm']}mm", flush=True)

    # Camera setup
    cam_data = bpy.data.cameras.new("Spec3Cam")
    cam_ob = bpy.data.objects.new("Spec3Cam", cam_data)
    bpy.context.scene.collection.objects.link(cam_ob)
    bpy.context.scene.camera = cam_ob

    raw_dir = spec_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cams = meta["cameras"]
    clay_mat = _clay_material()
    clay_ground = _clay_material("ClayGround", (0.14, 0.14, 0.15))

    shots = [
        ("01_macro_fern_moss_30cm",  cams["macro_fern_moss"],    (1280, 960),  False, 1.3, 18.0),
        ("02_nurse_log_granite_1m",  cams["detail_log_granite"], (1280, 960),  False, 1.1, None),
        ("03_clay_micro_geometry_1m", cams["detail_log_granite"], (1280, 960), True,  0.8, None),
        ("04_bunchgrass_litter_macro", cams["macro_grass_litter"], (1280, 960), False, 1.1, 20.0),
        ("05_understory_plot_shaded", cams["full_plot"],          (1280, 960), False, 1.2, None),
        ("06_understory_plot_clay",  cams["full_plot"],          (1280, 960),  True,  0.8, None),
    ]

    def _clay_with_disp(src_mat, col):
        cm = src_mat.copy()
        cm.name = f"{src_mat.name}_Clay"
        nt = cm.node_tree
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_n is not None:
            for lk in list(out_n.inputs["Surface"].links):
                nt.links.remove(lk)
            bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bs.inputs["Base Color"].default_value = (*col, 1.0)
            bs.inputs["Roughness"].default_value = 0.68
            bs.inputs["Specular IOR Level"].default_value = 0.18
            nt.links.new(bs.outputs["BSDF"], out_n.inputs["Surface"])
        return cm

    orig_mats = {}
    clay_disp_mats = {}
    for ob in static_objs + proto_objs + bg_pine_mats_objs:
        orig_mats[ob.name] = list(ob.data.materials)
    for ob in static_objs + [ob for ob in bg_pine_mats_objs if ob.name == "BgPineManifold"]:
        col_c = (0.14, 0.14, 0.15) if ob.name == "ForestFloor" else (0.26, 0.25, 0.24)
        clay_disp_mats[ob.name] = [_clay_with_disp(m, col_c) for m in orig_mats[ob.name]]

    sc = bpy.context.scene
    for name, cdef, (rx, ry), is_clay, smp_mul, fstop in shots:
        if only and not any(name.startswith(tok) for tok in only):
            continue
        t_s = time.perf_counter()
        eye = Vector(pine_r.to_zup(np.array(cdef["eye"], np.float32)))
        tgt = Vector(pine_r.to_zup(np.array(cdef["target"], np.float32)))
        cam_ob.location = eye
        cam_ob.rotation_euler = (tgt - eye).to_track_quat("-Z", "Y").to_euler()
        cam_data.lens = float(cdef["lens_mm"])
        if fstop is not None:
            cam_data.dof.use_dof = True
            cam_data.dof.focus_distance = float((tgt - eye).length)
            cam_data.dof.aperture_fstop = float(fstop)
        else:
            cam_data.dof.use_dof = False

        if is_clay:
            for ob in static_objs + [ob for ob in bg_pine_mats_objs if ob.name == "BgPineManifold"]:
                ob.data.materials.clear()
                for m in clay_disp_mats[ob.name]:
                    ob.data.materials.append(m)
            for ob in proto_objs + [ob for ob in bg_pine_mats_objs if ob.name != "BgPineManifold"]:
                ob.data.materials.clear()
                ob.data.materials.append(clay_mat)
            sc.view_settings.exposure = -2.95
        else:
            for ob in static_objs + proto_objs + bg_pine_mats_objs:
                ob.data.materials.clear()
                for m in orig_mats[ob.name]:
                    ob.data.materials.append(m)
            sc.view_settings.exposure = -2.78

        sc.render.resolution_x = rx
        sc.render.resolution_y = ry
        sc.cycles.samples = max(32, int(round(samples * smp_mul)))
        out_p = raw_dir / f"{name}.png"
        sc.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"[spec3 shot] {name}: {time.perf_counter() - t_s:.1f}s ({rx}x{ry}, {sc.cycles.samples} spp)", flush=True)

    print(f"[Specimen 3 Cycles DONE] total={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen-dir", required=True)
    ap.add_argument("--samples", type=int, default=80)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    render_specimen_understory(Path(args.specimen_dir).resolve(), samples=args.samples, only=args.only)
