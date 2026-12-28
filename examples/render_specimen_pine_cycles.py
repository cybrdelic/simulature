"""Render the six diagnostic views of a *Pinus ponderosa* specimen in Cycles (Blender 4.5 LTS, no PIL).

    blender -b --factory-startup --python-exit-code 1 -P examples/render_specimen_pine_cycles.py -- \
        --specimen-dir qa/specimen_01_pine --samples 64

Reads `specimen_pine.npz` and `metadata.json` written by `simulature.flora.specimen_pine`. The bundle must hold the smooth
cambium (`bark_depth_mm = 0`): all bark relief is carved here, by adaptive subdivision and true displacement.

Frames: the bundle is Y-up. World data and instance rotations are converted once, by `Q_YUP_TO_ZUP`. Prototype meshes stay
in their local Y-up frame, because the instance rotation already carries that conversion.
"""
import argparse
import gc
import json
import math
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Quaternion, Vector, noise

Q_YUP_TO_ZUP = Quaternion((math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0))
BARK_TILE_M = 1.10
LIMB_UV_SCALE = (1.0, 1.0)
SEAM_RINGS = 3          # tight 3-ring seam blend (keeps branch collars razor-crisp without BOX mush!)
GROUND_NEAR_M = 12.0    # radius of the dense part of the ground grid
GROUND_RADIUS_M = 300.0
LITTER_MAX_Y_M = 0.14   # crown organs all sit far above this
SPECULAR_SHARE = 0.008  # actual specular lobe share of Principled BSDF (Specular=0.25, Roughness~0.42); preserves real PROSPECT-D R!

# file, camera key, (width, height), minimum samples, sample divisor, f-stop, clay, dicing rate (px), max_subdiv, offscreen_scale
SHOTS = (
    ("01_macro_shoot_30cm", "macro_shoot", (960, 720), 128, 1, 22.0, False, 6.0, 0, 16.0),
    ("02_crotch_bark_1m", "crotch", (960, 720), 112, 1, None, False, 1.15, 4, 32.0),
    ("03_crotch_clay_1m", "crotch", (960, 720), 96, 1, None, True, 1.15, 4, 32.0),
    ("04_canopy_upward_sky", "canopy_up", (960, 720), 96, 1, None, False, 2.2, 3, 8.0),
    ("05_full_tree_shaded", "full_tree", (1080, 1350), 128, 1, None, False, 1.8, 3, 6.0),
    ("06_full_tree_clay", "full_tree", (1080, 1350), 64, 1, None, True, 1.8, 3, 6.0),
)


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def to_zup(p):
    p = np.asarray(p, np.float32)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def instance_eulers(quat_xyzw):
    """XYZ Euler angles of `Q_YUP_TO_ZUP @ q`, vectorized. Blender's XYZ order is R = Rz Ry Rx."""
    x, y, z, w = np.asarray(quat_xyzw, np.float64).T
    c = math.sqrt(0.5)
    w, x, y, z = c * (w - x), c * (x + w), c * (y - z), c * (z + y)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    r00, r10 = 1 - 2 * (y * y + z * z), 2 * (x * y + z * w)
    r20 = np.clip(2 * (x * z - y * w), -1.0, 1.0)
    r21, r22 = 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    r11, r12 = 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    cy = np.hypot(r00, r10)
    free = cy > 1e-6
    return np.stack([
        np.where(free, np.arctan2(r21, r22), np.arctan2(-r12, r11)),
        np.arctan2(-r20, cy),
        np.where(free, np.arctan2(r10, r00), 0.0),
    ], -1).astype(np.float32)


def verify_frames(quat_xyzw):
    """Check the axis convention and the vectorized Euler conversion against mathutils."""
    for v in ((0, 1, 0), (0, 0, 1), (0.3, -0.7, 1.1)):
        if (Q_YUP_TO_ZUP @ Vector(v) - Vector(to_zup(v).tolist())).length > 1e-5:
            raise RuntimeError("Y-up to Z-up convention broken")
    sample = np.asarray(quat_xyzw)[:: max(1, len(quat_xyzw) // 64)]
    for q, e in zip(sample, instance_eulers(sample)):
        ref = (Q_YUP_TO_ZUP @ Quaternion((q[3], q[0], q[1], q[2])).normalized()).to_matrix()
        got = Euler(e.tolist(), "XYZ").to_matrix()
        if max((ref.col[k] - got.col[k]).length for k in range(3)) > 1e-3:
            raise RuntimeError("Instance rotation conversion broken")


# ---------------------------------------------------------------------------
# Node graph helper
# ---------------------------------------------------------------------------

class Graph:
    """Thin wrapper: any argument may be a socket (linked) or a constant (default value)."""

    def __init__(self, tree):
        self.tree = tree

    def node(self, idname, inputs=None, **props):
        n = self.tree.nodes.new(idname)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            self.put(n.inputs[k], v)
        return n

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif socket.type == "RGBA" and not isinstance(value, (int, float)) and len(value) == 3:
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    def math(self, op, a, b=0.0, clamp=False):
        return self.node("ShaderNodeMath", {0: a, 1: b}, operation=op, use_clamp=clamp).outputs[0]

    def vec(self, op, a, b=(0.0, 0.0, 0.0)):
        return self.node("ShaderNodeVectorMath", {0: a, 1: b}, operation=op).outputs["Vector"]

    def splat(self, x):
        return self.node("ShaderNodeCombineXYZ", {"X": x, "Y": x, "Z": x}).outputs[0]

    def mix(self, fac, a, b, kind="RGBA", blend="MIX"):
        ia, ib, out = {"FLOAT": (2, 3, 0), "VECTOR": (4, 5, 1), "RGBA": (6, 7, 2)}[kind]
        n = self.node("ShaderNodeMix", data_type=kind)
        if kind == "RGBA":
            n.blend_type = blend
        for i, v in ((0, fac), (ia, a), (ib, b)):
            self.put(n.inputs[i], v)
        return n.outputs[out]

    def ramp(self, x, lo, hi, to_lo=0.0, to_hi=1.0):
        return self.node(
            "ShaderNodeMapRange",
            {"Value": x, "From Min": lo, "From Max": hi, "To Min": to_lo, "To Max": to_hi},
            interpolation_type="SMOOTHSTEP",
        ).outputs["Result"]

    def noise(self, vector, scale, detail=4.0, rough=0.55):
        return self.node(
            "ShaderNodeTexNoise", {"Vector": vector, "Scale": scale, "Detail": detail, "Roughness": rough},
        ).outputs["Fac"]

    def channel(self, color):
        return self.node("ShaderNodeSeparateColor", {"Color": color}).outputs[0]

    def attribute(self, name):
        return self.node("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]

    def uv(self, name):
        return self.node("ShaderNodeUVMap", uv_map=name).outputs["UV"]

    def image(self, path, srgb, vector=None, extension="EXTEND", **props):
        img = bpy.data.images.load(str(path), check_existing=True)
        img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        n = self.node("ShaderNodeTexImage", image=img, extension=extension, **props)
        if vector is not None:
            self.put(n.inputs["Vector"], vector)
        return n.outputs["Color"]


def new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.node_tree.nodes.clear()
    g = Graph(mat.node_tree)
    return mat, g, g.node("ShaderNodeOutputMaterial")


def principled(g, color, roughness, normal=None, specular=0.5):
    inputs = {"Base Color": color, "Roughness": roughness, "IOR": 1.45, "Specular IOR Level": specular}
    if normal is not None:
        inputs["Normal"] = normal
    return g.node("ShaderNodeBsdfPrincipled", inputs).outputs["BSDF"]


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

def organ_material(name, tex_dir, stem, normal_strength=1.0):
    mat, g, out = new_material(name)
    normal = g.node("ShaderNodeNormalMap", {
        "Strength": normal_strength, "Color": g.image(tex_dir / f"{stem}_normal.png", False),
    }).outputs["Normal"]
    bsdf = principled(
        g, g.image(tex_dir / f"{stem}_albedo.png", True), g.image(tex_dir / f"{stem}_roughness.png", False), normal,
    )
    g.put(out.inputs["Surface"], bsdf)
    return mat


def layered_cuticle_leaf_bsdf(g, r_sub, t_tot, rough, normal, ior=1.45, ralf_mean=0.0381, spec_share=0.45):
    """Energy-conserving two-layer physical leaf/needle BSDF (PROSPECT-D mesophyll + calibrated waxy cuticle!).

    - Keeps mesophyll diffuse strictly pure saturated PROSPECT-D `R_sub` (ZERO grey chalk dust mixed into diffuse!).
    - Layers a calibrated TIR-free microfacet rough-Fresnel cuticle (`F0_eff = spec_share * F0`, `graz_gain =
      0.28 * spec_share * (1 - F0) * (1 - rough)^2.6`) over `AddShader(Diffuse, Translucent)` so leaves & needles
      keep rich saturated mid-deep green under direct Nishita sunlight with soft localized waxy sheen (ZERO milky
      white vinyl washout, ZERO pale mint cast, ZERO frosted canopy noise!).
    """
    k_s = float(spec_share)
    f0 = ((float(ior) - 1.0) / (float(ior) + 1.0)) ** 2
    inv_t = 1.0 / max(1.0 - k_s * float(ralf_mean), 0.85)
    r_meso = g.vec("MINIMUM", g.vec("MULTIPLY", r_sub, (inv_t,) * 3), (0.94,) * 3)
    t_meso = g.vec("MINIMUM", g.vec("MULTIPLY", t_tot, (inv_t,) * 3), (0.94,) * 3)

    diff = g.node("ShaderNodeBsdfDiffuse", {"Color": r_meso, "Roughness": 0.0, "Normal": normal}).outputs["BSDF"]
    tran = g.node("ShaderNodeBsdfTranslucent", {"Color": t_meso, "Normal": normal}).outputs["BSDF"]
    meso = g.node("ShaderNodeAddShader", {0: diff, 1: tran}).outputs[0]

    geom = g.node("ShaderNodeNewGeometry")
    dot_nv = g.node("ShaderNodeVectorMath", {0: geom.outputs["Incoming"], 1: normal}, operation="DOT_PRODUCT").outputs["Value"]
    abs_nv = g.math("ABSOLUTE", dot_nv)
    om = g.math("SUBTRACT", 1.0, abs_nv, clamp=True)
    p5 = g.math("POWER", om, 5.0)

    one_m_r = g.math("SUBTRACT", 1.0, rough, clamp=True)
    graz_gain = g.math("MULTIPLY", k_s * 0.28 * (1.0 - f0), g.math("POWER", one_m_r, 2.6))
    f_cut = g.math("ADD", k_s * f0, g.math("MULTIPLY", graz_gain, p5), clamp=True)

    gloss = g.node(
        "ShaderNodeBsdfGlossy",
        {"Color": (0.95, 0.98, 0.92), "Roughness": rough, "Normal": normal},
        distribution="MULTI_GGX",
    ).outputs["BSDF"]
    return g.node("ShaderNodeMixShader", {0: f_cut, 1: meso, 2: gloss}).outputs[0]


def needle_material(cohort, tex_dir):
    """Energy-conserving two-layer cuticle + PROSPECT-D mesophyll shader for *Pinus ponderosa* needles.

    `needle_*_albedo.png` stores exact spectral sub-cuticle mesophyll reflectance `R_sub` (Fresnel subtracted per
    wavelength BEFORE Rec.709 integration), `needle_*_transmittance.png` drives true PROSPECT-D transmission, and
    the full dielectric waxy cuticle (`IOR=1.485`) sits OVER both diffuse & translucent layers with per-fascicle
    and per-shoot continuous biological variation.
    """
    mat, g, out = new_material(f"Needle_{cohort}")
    stem = tex_dir / f"needle_{cohort}"
    geom = g.node("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    obj_rand = g.node("ShaderNodeObjectInfo").outputs["Random"]

    refl_sub = g.image(f"{stem}_albedo.png", True)
    trans = g.image(f"{stem}_transmittance.png", True)
    rough_map = g.channel(g.image(f"{stem}_roughness.png", False))
    normal = g.node("ShaderNodeNormalMap", {"Strength": 0.90, "Color": g.image(f"{stem}_normal.png", False)}).outputs["Normal"]

    # Branch-correlated + per-fascicle physiological chlorophyll & moisture variation (kills flat uniform CG tufts!)
    n_branch = g.noise(pos, 0.55, 3.0, 0.55)
    hue_var = g.math("ADD", 0.486, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_branch, 0.65), g.math("MULTIPLY", obj_rand, 0.35)), 0.026))
    val_var = g.math("ADD", 0.84, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_branch, 0.50), g.math("MULTIPLY", obj_rand, 0.50)), 0.30))
    sat_var = g.math("ADD", 0.92, g.math("MULTIPLY", obj_rand, 0.14))
    refl_sub = g.node("ShaderNodeHueSaturation", {
        "Hue": hue_var, "Saturation": sat_var, "Value": val_var, "Color": refl_sub,
    }).outputs["Color"]

    if cohort == "yr4_senesc":
        # Fallen needles on the forest floor oxidize from golden-senescing to deep rusty-brown pine duff!
        z_world = g.node("ShaderNodeSeparateXYZ", {"Vector": pos}).outputs["Z"]
        on_ground = g.ramp(z_world, 0.10, 0.45, 1.0, 0.0)
        duff_tint = g.vec("MULTIPLY", refl_sub, (0.38, 0.22, 0.12))
        refl_sub = g.mix(on_ground, refl_sub, duff_tint)
        trans = g.mix(on_ground, trans, (0.0, 0.0, 0.0))

    # Closed triangular-prism needle wall attenuation (`0.85 * T_prospect`)
    trans_eff = g.vec("MULTIPLY", trans, (0.85, 0.85, 0.85))
    rough = g.math("ADD", rough_map, g.math("MULTIPLY", g.math("SUBTRACT", obj_rand, 0.5), 0.10), clamp=True)
    rough = g.math("MAXIMUM", g.math("MINIMUM", rough, 0.92), 0.24)
    g.put(out.inputs["Surface"], layered_cuticle_leaf_bsdf(g, refl_sub, trans_eff, rough, normal, ior=1.45, ralf_mean=0.0381, spec_share=0.52))
    return mat


def sheath_material(tex_dir):
    """Weathered papery conifer fascicle sheaths with per-fascicle biological age darkening."""
    mat, g, out = new_material("SheathMat")
    obj_rand = g.node("ShaderNodeObjectInfo").outputs["Random"]
    alb = g.image(tex_dir / "sheath_albedo.png", True)
    val_var = g.math("ADD", 0.65, g.math("MULTIPLY", obj_rand, 0.55))
    alb = g.node("ShaderNodeHueSaturation", {"Hue": 0.50, "Saturation": 0.90, "Value": val_var, "Color": alb}).outputs["Color"]
    normal = g.node("ShaderNodeNormalMap", {
        "Strength": 1.15, "Color": g.image(tex_dir / "sheath_normal.png", False),
    }).outputs["Normal"]
    bsdf = principled(g, alb, g.image(tex_dir / "sheath_roughness.png", False), normal, specular=0.18)
    g.put(out.inputs["Surface"], bsdf)
    return mat


def bark_graph(name, bark_dir, tile_m=BARK_TILE_M):
    """Shared shaded & clay bark graph: aspect-aware 1.1m x 3.3m non-crossing Sierra canyon cork + irregular blackjack limbs."""
    mat, g, out = new_material(name)
    bmeta = json.loads((bark_dir / "metadata.json").read_text(encoding="utf-8"))
    bw_m = float(bmeta.get("recipe", {}).get("trunk_circumference_mm", tile_m * 1000.0)) * 0.001
    bh_m = float(bmeta.get("recipe", {}).get("trunk_height_mm", tile_m * 1000.0)) * 0.001
    uv_raw = g.uv("UV_A")
    # Map exact physical tile dimensions (e.g. 1.10 m wide x 3.30 m tall -> ZERO 1.1 m vertical repeat!)
    uv = g.vec("MULTIPLY", uv_raw, (tile_m / bw_m, tile_m / bh_m, 1.0))
    limb_uv = g.vec("MULTIPLY", uv_raw, (*LIMB_UV_SCALE, 1.0))
    rest = g.node("ShaderNodeAttribute", attribute_name="rest_pos").outputs["Vector"]
    box = g.vec("MULTIPLY", rest, (1.0 / bw_m, 1.0 / bw_m, 1.0 / bh_m))
    seam = g.attribute("uv_seam")
    raw_age, dead = g.attribute("bark_age"), g.attribute("dead_wood")
    bark_rad = g.attribute("bark_radius")
    # Real Pinus ponderosa botany: puzzle-plate cinnamon-ochre bark develops organically on the mature bole
    # (`r > 0.140..0.205 m`) with fractal plate-edge breakup (ZERO smooth geometric halo ring at branch collars!)
    pos_b = g.node("ShaderNodeNewGeometry").outputs["Position"]
    wob = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(pos_b, 7.5, 5.0, 0.68), 0.5), 0.068)
    age = g.ramp(g.math("ADD", bark_rad, wob), 0.138, 0.205)

    def sample(file, srgb=False):
        path = bark_dir / file
        union = g.image(path, srgb, box, "REPEAT", projection="BOX", projection_blend=0.16)
        return [g.mix(seam, g.image(path, srgb, uvs, "REPEAT"), union) for uvs in (limb_uv, uv)]

    # Irregular organic flaky blackjack limb scales (multi-scale size variation -> ZERO tidy brick/masonry courses!):
    # Uses `uv_raw` (1.10 m isotropic arc-length) warped by multi-scale 3D noise + 2 mismatched-scale overlapping flake decks!
    w_big = g.node("ShaderNodeTexNoise", {"Vector": pos_b, "Scale": 8.5, "Detail": 4.0, "Roughness": 0.62}).outputs["Color"]
    w_lim = g.node("ShaderNodeTexNoise", {"Vector": pos_b, "Scale": 24.0, "Detail": 5.0, "Roughness": 0.68}).outputs["Color"]
    uv_limb_a = g.vec("MULTIPLY", uv_raw, (46.0, 22.0, 1.0))
    uv_lw = g.vec("ADD", uv_limb_a, g.vec("ADD",
        g.vec("MULTIPLY", g.vec("SUBTRACT", w_big, (0.5,) * 3), (2.40, 1.85, 0.0)),
        g.vec("MULTIPLY", g.vec("SUBTRACT", w_lim, (0.5,) * 3), (1.35, 1.05, 0.0)),
    ))
    sep_lw = g.node("ShaderNodeSeparateXYZ", {"Vector": uv_lw}).outputs
    col_id = g.math("FLOOR", sep_lw["X"])
    # Pseudo-random per-column stagger & scale-length variation breaks masonry alignment completely!
    col_hash = g.math("FRACT", g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", col_id, 12.9898)), 43758.5))
    col_x_frac = g.math("FRACT", sep_lw["X"])
    side_edge = g.math("MULTIPLY", g.ramp(col_x_frac, 0.0, 0.18, 0.0, 1.0), g.ramp(col_x_frac, 0.82, 1.0, 1.0, 0.0))
    row_jit = g.noise(uv_lw, 0.55, 4.0, 0.68)
    y_var = g.math("MULTIPLY", sep_lw["Y"], g.math("ADD", 0.72, g.math("MULTIPLY", col_hash, 0.62)))
    shingle_v = g.math("FRACT", g.math("ADD", g.math("ADD", y_var, col_hash), g.math("MULTIPLY", row_jit, 1.15)))
    lift_edge = g.math("MULTIPLY", g.ramp(shingle_v, 0.0, 0.10, 0.0, 1.0), g.ramp(shingle_v, 0.10, 0.96, 1.0, 0.10))
    # Secondary mismatched-frequency coarse overlapping bark plates (1.6x wider/taller flakes layered organically over fine!)
    uv_lw2 = g.vec("ADD", g.vec("MULTIPLY", uv_raw, (29.0, 14.5, 1.0)), g.vec("ADD", (11.4, 6.7, 0.0), g.vec("MULTIPLY", g.vec("SUBTRACT", w_big, (0.5,) * 3), (2.6, 2.2, 0.0))))
    sep2 = g.node("ShaderNodeSeparateXYZ", {"Vector": uv_lw2}).outputs
    sh2 = g.math("FRACT", g.math("ADD", sep2["Y"], g.math("MULTIPLY", g.noise(uv_lw2, 0.7, 4.0), 1.05)))
    lift2 = g.math("MULTIPLY", g.ramp(sh2, 0.0, 0.11, 0.0, 1.0), g.ramp(sh2, 0.11, 0.96, 1.0, 0.12))
    side2 = g.math("MULTIPLY", g.ramp(g.math("FRACT", sep2["X"]), 0.0, 0.18, 0.0, 1.0), g.ramp(g.math("FRACT", sep2["X"]), 0.82, 1.0, 1.0, 0.0))
    chip_m = g.ramp(g.noise(pos_b, 56.0, 5.0, 0.74), 0.25, 0.78, 0.65, 1.15)
    limb_disp_01 = g.math("MULTIPLY", g.math("MAXIMUM", g.math("MULTIPLY", lift_edge, side_edge), g.math("MULTIPLY", g.math("MULTIPLY", lift2, side2), 0.88)), chip_m, clamp=True)
    # Seamless 3D flaky fallback strictly on `seam` collar strip
    p_lim3 = g.vec("ADD", pos_b, g.vec("MULTIPLY", g.vec("SUBTRACT", w_lim, (0.5,) * 3), (0.032, 0.032, 0.032)))
    lim3_h = g.math("ADD", g.math("MULTIPLY", g.ramp(g.noise(p_lim3, 42.0, 6.0, 0.76), 0.34, 0.58), 0.70), g.math("MULTIPLY", g.noise(p_lim3, 95.0, 5.0, 0.74), 0.30), clamp=True)
    limb_disp_01 = g.mix(seam, limb_disp_01, lim3_h, "FLOAT")

    lo_mm, hi_mm = bmeta["height_mm_range"]
    if not lo_mm < 0.0 < hi_mm:
        raise ValueError(f"Unusable height_mm_range [{lo_mm}, {hi_mm}] in {bark_dir}")
    # Mature bole carries full continuous canyon + puzzle-wafer displacement; limbs carry crisp 11 mm lifted blackjack shingles!
    trunk_disp_m = g.math("MULTIPLY", g.math("SUBTRACT", g.channel(sample(height_map(bark_dir).name)[1]), -lo_mm / (hi_mm - lo_mm)), (hi_mm - lo_mm) * 0.001)
    limb_disp_m = g.math("MULTIPLY", g.math("SUBTRACT", limb_disp_01, 0.42), 0.0115)
    comb_disp_m = g.mix(age, limb_disp_m, trunk_disp_m, "FLOAT")
    comb_disp_m = g.math("MULTIPLY", comb_disp_m, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", dead, 0.45)))
    mat.displacement_method = "DISPLACEMENT"
    g.put(out.inputs["Displacement"], g.node("ShaderNodeDisplacement", {
        "Height": comb_disp_m,
        "Midlevel": 0.0,
        "Scale": 1.0,
    }).outputs[0])
    return mat, g, out, sample, {"uv": uv, "limb_uv": limb_uv, "seam": seam, "age": age, "dead": dead, "limb_h01": limb_disp_01}


def bark_clay_material(bark_dir, tile_m=BARK_TILE_M):
    """Neutral clay that keeps the carved bark (same albedo and roughness as the Track 3B clay panel)."""
    mat, g, out, _, _ = bark_graph("Bark_Clay", bark_dir, tile_m=tile_m)
    g.put(out.inputs["Surface"], principled(g, (0.34, 0.34, 0.34), 0.76))
    return mat


def bark_material(bark_dir, tile_m=BARK_TILE_M):
    """Shaded mature Sierra Ponderosa bark: direct restored 5a414b6 jigsaw cork plates seamlessly transitioning onto limbs."""
    mat, g, out, sample, f = bark_graph("Bark_Manifold", bark_dir, tile_m=tile_m)
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    age, dead = f["age"], f["dead"]

    # Directional elongated dark flaky "blackjack" limb bark (ZERO Voronoi mud cells — driven by shared shingle relief!)
    scales = f["limb_h01"]
    limb_grain = g.noise(pos, 72.0, 6.0, 0.76)
    limb = g.mix(scales, (0.011, 0.0075, 0.0055), (0.048, 0.031, 0.020))
    # Subtle toasted cinnamon-brown flecks on freshly lifted shingle tips (real Pinus ponderosa blackjack bark!)
    flake_tip = g.ramp(scales, 0.72, 0.94)
    limb = g.mix(g.math("MULTIPLY", flake_tip, 0.45), limb, (0.095, 0.052, 0.026))
    limb = g.vec("MULTIPLY", limb, g.splat(g.ramp(limb_grain, 0.18, 0.82, 0.62, 1.38)))

    # Mature lower/mid trunk: calibrated v4 stepped puzzle-piece scales (`ref_ponderosa_bark_sierra.jpg`!)
    _, cork = sample("basecolor.png", True)
    cork = g.node("ShaderNodeHueSaturation", {
        "Hue": 0.500, "Saturation": 0.98, "Value": 1.00, "Color": cork,
    }).outputs["Color"]
    height_m = g.node("ShaderNodeSeparateXYZ", {"Vector": pos}).outputs["Z"]
    cork = g.vec("MULTIPLY", cork, g.splat(g.ramp(height_m, 0.0, 1.8, 0.74, 1.0)))
    ao = g.math("POWER", g.channel(sample("ao.png")[1]), 1.04)
    cork = g.vec("MULTIPLY", cork, g.splat(g.math("ADD", 0.42, g.math("MULTIPLY", ao, 0.58))))
    value = g.ramp(g.noise(pos, 0.42, 3.0), 0.26, 0.74, 0.86, 1.12)
    color = g.vec("MULTIPLY", g.mix(age, limb, cork), g.splat(value))
    # Weathered silver-charcoal snag wood
    grain_uv = g.node("ShaderNodeMapping", {"Vector": f["uv"], "Scale": (28.0, 5.0, 1.0)}).outputs[0]
    grain = g.ramp(g.noise(grain_uv, 1.0, 6.0, 0.6), 0.32, 0.68)
    color = g.mix(dead, color, g.mix(grain, (0.055, 0.048, 0.042), (0.145, 0.132, 0.118)))

    rough = g.mix(dead, g.mix(age, 0.84, g.channel(sample("roughness.png")[1]), "FLOAT"), 0.88, "FLOAT")

    # Crisp trunk normals + seamless BOX height-bump across UV seams (ZERO smooth sandy collar halo!)
    trunk_tan = g.image(bark_dir / "normalGL.png", False, f["uv"], "REPEAT")
    keep = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, dead), g.math("SUBTRACT", 1.0, f["seam"]))
    trunk_nrm = g.node(
        "ShaderNodeNormalMap", {"Strength": g.math("MULTIPLY", g.math("MULTIPLY", keep, age), 0.70), "Color": trunk_tan}, uv_map="UV_A",
    ).outputs["Normal"]
    seam_h = g.channel(sample(height_map(bark_dir).name)[1])
    seam_nrm = g.node("ShaderNodeBump", {
        "Strength": g.math("MULTIPLY", g.math("MULTIPLY", f["seam"], age), 0.85),
        "Distance": 0.018,
        "Height": seam_h,
        "Normal": trunk_nrm,
    }).outputs["Normal"]
    limb_h = g.math("ADD", g.math("MULTIPLY", scales, 0.0080), g.math("MULTIPLY", limb_grain, 0.0026))
    normal = g.node("ShaderNodeBump", {
        "Strength": g.ramp(age, 0.30, 0.96, 0.95, 0.0),
        "Distance": 1.0,
        "Height": limb_h,
        "Normal": seam_nrm,
    }).outputs["Normal"]
    g.put(out.inputs["Surface"], principled(g, color, rough, normal, specular=0.20))
    return mat


def twig_bump_height(g):
    """Shared fascicle-scar + longitudinal striae micro-relief for shaded and clay twig shoots."""
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    warp = g.node("ShaderNodeTexNoise", {"Vector": pos, "Scale": 110.0}).outputs["Color"]
    warped = g.vec("ADD", pos, g.vec("MULTIPLY", g.vec("SUBTRACT", warp, (0.5,) * 3), (0.003,) * 3))
    cell = g.node("ShaderNodeTexVoronoi", {"Vector": warped, "Scale": 165.0}, feature="F1").outputs["Distance"]
    scar = g.ramp(cell, 0.15, 0.62, 1.0, 0.0)
    along = g.node("ShaderNodeMapping", {"Vector": g.uv("UVMap"), "Scale": (26.0, 12.0, 1.0)}).outputs[0]
    stria = g.noise(along, 1.0, 5.0, 0.6)
    height = g.math("ADD", g.math("MULTIPLY", scar, 0.0014), g.math("MULTIPLY", stria, 0.0004))
    return scar, stria, height


def twig_material():
    """Scaly 1-3 yr shoots: raised fascicle scars (about 6 mm apart) over fine striae along the shoot."""
    mat, g, out = new_material("Twig_Shoots")
    age = g.attribute("twigs_age")
    scar, stria, height = twig_bump_height(g)

    young = g.mix(scar, (0.115, 0.050, 0.024), (0.300, 0.150, 0.072))
    old = g.mix(scar, (0.045, 0.026, 0.017), (0.125, 0.072, 0.044))  # meets the limb bark of `bark_material`
    color = g.vec("MULTIPLY", g.mix(age, young, old), g.splat(g.ramp(stria, 0.3, 0.7, 0.78, 1.18)))
    normal = g.node("ShaderNodeBump", {"Strength": 1.0, "Distance": 1.0, "Height": height}).outputs["Normal"]
    g.put(out.inputs["Surface"], principled(g, color, g.mix(age, 0.62, 0.84, "FLOAT"), normal, specular=0.3))
    return mat


def twig_clay_material():
    """Neutral clay for twigs that preserves scaly fascicle-scar micro-relief (never smooth plastic cylinders!)."""
    mat, g, out = new_material("Twig_Clay")
    _, _, height = twig_bump_height(g)
    normal = g.node("ShaderNodeBump", {"Strength": 1.0, "Distance": 1.2, "Height": height}).outputs["Normal"]
    g.put(out.inputs["Surface"], principled(g, (0.34, 0.34, 0.34), 0.76, normal))
    return mat


def ground_material():
    """Deep matte Sierra pine-needle duff & forest humus clearing (honest Specimen 1 substrate, zero fake grass brooms)."""
    mat, g, out = new_material("Forest_Duff")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    # Anisotropic multi-scale matted needle duff & dark organic forest humus
    fine = g.noise(pos, 18.0, 9.0, 0.80)
    needles_mat = g.noise(pos, 52.0, 8.0, 0.82)
    grit = g.node("ShaderNodeTexVoronoi", {"Vector": pos, "Scale": 38.0}).outputs["Distance"]

    warp = g.node("ShaderNodeTexNoise", {"Vector": pos, "Scale": 0.65, "Detail": 5.0, "Roughness": 0.65}).outputs["Color"]
    warped = g.vec("ADD", pos, g.vec("MULTIPLY", g.vec("SUBTRACT", warp, (0.5,) * 3), (2.8, 2.8, 0.0)))
    duff_mask = g.ramp(g.noise(warped, 0.22, 7.0, 0.65), 0.42, 0.58)
    moss_mask = g.ramp(g.noise(g.vec("ADD", warped, (31.0, -17.0, 4.0)), 0.28, 7.0, 0.65), 0.54, 0.66)

    grain = g.ramp(g.math("ADD", g.math("MULTIPLY", fine, 0.55), g.math("MULTIPLY", needles_mat, 0.45)), 0.30, 0.70)
    # Dark shaded forest humus, dry russet-brown Ponderosa needle duff, and subdued olive-brown Sierra clearing ground
    humus = g.mix(grain, (0.015, 0.010, 0.007), (0.046, 0.028, 0.016))
    duff = g.mix(grain, (0.042, 0.026, 0.014), (0.095, 0.060, 0.032))
    clearing = g.mix(grain, (0.034, 0.033, 0.019), (0.072, 0.064, 0.036))
    color = g.mix(moss_mask, g.mix(duff_mask, humus, duff), clearing)
    # Soft atmospheric perspective toward the distant Sierra ridge horizon
    distance = g.node("ShaderNodeCameraData").outputs["View Distance"]
    color = g.mix(g.ramp(distance, 60.0, 260.0, 0.0, 0.72), color, (0.13, 0.16, 0.20))

    height = g.math("ADD", g.math("MULTIPLY", fine, 0.45), g.math("ADD", g.math("MULTIPLY", needles_mat, 0.35), g.math("MULTIPLY", grit, 0.20)))
    normal = g.node("ShaderNodeBump", {"Strength": 1.0, "Distance": 0.032, "Height": height}).outputs["Normal"]
    g.put(out.inputs["Surface"], principled(g, color, 0.96, normal, specular=0.06))
    return mat


def clay_material():
    """Clay for everything without displacement; same albedo and roughness as `Bark_Clay`."""
    mat, g, out = new_material("ClayMat")
    g.put(out.inputs["Surface"], principled(g, (0.34, 0.34, 0.34), 0.76))
    return mat


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def build_mesh(name, pos, tri, uv_layers, materials, attributes=None, slots=None, normals=None):
    """Triangle mesh from arrays. `uv_layers` maps a layer name to per-corner (T, 3, 2) coordinates."""
    if not np.isfinite(pos).all() or int(tri.max()) >= len(pos):
        raise ValueError(f"{name}: invalid positions or indices")
    n_tri = len(tri)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", pos.astype(np.float32).ravel())
    me.loops.add(3 * n_tri)
    me.loops.foreach_set("vertex_index", tri.astype(np.int32).ravel())
    me.polygons.add(n_tri)
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * n_tri, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(n_tri, dtype=bool))
    for m in materials:
        me.materials.append(m)
    if slots is not None:
        me.polygons.foreach_set("material_index", slots.astype(np.int32))
    me.update(calc_edges=True)
    for layer, uv in uv_layers.items():
        if not np.isfinite(uv).all():
            raise ValueError(f"{name}: non-finite UVs in {layer}")
        me.uv_layers.new(name=layer).data.foreach_set("uv", uv.astype(np.float32).ravel())
    for key, values in (attributes or {}).items():
        me.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", np.asarray(values, np.float32))
    if me.validate():
        print(f"[warn] {name}: Blender removed invalid faces", flush=True)
    if normals is not None:
        me.normals_split_custom_set_from_vertices(normals.astype(np.float32).tolist())
    return me


def add_object(name, mesh, collection=None):
    ob = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def height_map(bark_dir):
    """The bark generator writes `height16.png`; the bundle contract names `height.png`. Accept either."""
    for name in ("height.png", "height16.png"):
        if (bark_dir / name).is_file():
            return bark_dir / name
    raise FileNotFoundError(f"No height.png or height16.png in {bark_dir}")


def bark_coordinates(pos_yup, uv):
    """Slowly warped tile coordinates: step 3 of `cambium_manifold.build_cambium_manifold_and_twigs`. Keep in sync."""
    x, y, z = pos_yup.T
    wx = 0.07 * np.sin(y * 0.79 + x * 1.13) + 0.04 * np.cos(z * 1.47 - y * 0.43)
    wy = 0.08 * np.cos(x * 0.89 - z * 1.19) + 0.05 * np.sin(y * 0.35 + z * 0.73)
    return uv + np.stack([wx, wy], -1)


def bark_v_sign(bark_dir, uv, fissure):
    """Find which way image v runs by correlating the resampled height with the fissure mask stored on the mesh.

    The mask was sampled from an array whose row 0 is the top of the image, while Blender's v = 0 is the bottom, so the
    flipped direction is expected. It is also the default when the mask matches neither direction.
    """
    img = bpy.data.images.load(str(height_map(bark_dir)), check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    field = px.reshape(h, w, img.channels)[..., 0]
    pick = slice(None, None, max(1, len(fissure) // 200_000))

    score = {}
    for sign in (-1.0, 1.0):
        ix = (np.mod(uv[pick, 0], 1.0) * w).astype(int) % w
        iy = (np.mod(sign * uv[pick, 1], 1.0) * h).astype(int) % h
        score[sign] = float(np.nan_to_num(np.corrcoef(1.0 - field[iy, ix], fissure[pick])[0, 1]))
    print(f"[bark] texture/geometry fissure correlation: v flipped {score[-1.0]:.3f}, v direct {score[1.0]:.3f}", flush=True)
    best = max(score, key=score.get)
    if score[best] < 0.5:
        print("[warn] manifold_fissure does not match the single-layer UVs. An older bundle also has carved vertices, "
              "which would be displaced twice: regenerate it. Using v flipped.", flush=True)
        return -1.0
    return best


def granite_material():
    """Weathered Sierra Nevada granodiorite boulders with salt-and-pepper feldspar/biotite & crustose olive lichen."""
    mat, g, out = new_material("Sierra_Granite")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    nrm_z = g.node("ShaderNodeSeparateXYZ", {"Vector": g.node("ShaderNodeNewGeometry").outputs["Normal"]}).outputs["Z"]
    crystal = g.node("ShaderNodeTexVoronoi", {"Vector": pos, "Scale": 140.0}).outputs["Color"]
    speck = g.ramp(g.channel(crystal), 0.18, 0.82)
    macro = g.noise(pos, 1.8, 6.0, 0.65)
    granite = g.mix(speck, (0.09, 0.088, 0.085), (0.34, 0.32, 0.29))
    granite = g.vec("MULTIPLY", granite, g.splat(g.ramp(macro, 0.25, 0.75, 0.75, 1.15)))
    lich_m = g.math("MULTIPLY", g.ramp(nrm_z, 0.45, 0.85), g.ramp(g.noise(pos, 5.2, 5.0, 0.68), 0.50, 0.66))
    color = g.mix(lich_m, granite, (0.14, 0.16, 0.085))
    height = g.math("ADD", g.math("MULTIPLY", g.noise(pos, 14.0, 7.0, 0.72), 0.7), g.math("MULTIPLY", speck, 0.3))
    normal = g.node("ShaderNodeBump", {"Strength": 0.9, "Distance": 0.018, "Height": height}).outputs["Normal"]
    g.put(out.inputs["Surface"], principled(g, color, 0.88, normal, specular=0.18))
    return mat


def seam_weight(pos, tri, corner, tile_m):
    """1 on vertices of triangles whose UVs jump at branch unions/back seam OR collapse/freeze at trunk-end forks!"""
    p = pos[tri]
    longest = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=-1).max(axis=1)
    span = np.ptp(corner, axis=1)
    lim = np.maximum(0.06, 2.4 * longest / tile_m)
    torn = (span[:, 0] > lim) | (span[:, 1] > lim)
    # Detect ONLY genuinely collapsed axial V caps (< 0.12) without turning normal flared trunk forks into BOX bands!
    dy_tri = np.ptp(p[..., 1], axis=1)
    frozen_v = (dy_tri > 0.006) & (span[:, 1] < 0.12 * dy_tri / tile_m)
    bad = torn | frozen_v
    weight = np.zeros(len(pos), np.float32)
    weight[tri[bad]] = 1.0
    for _ in range(SEAM_RINGS):
        grown = weight.copy()
        np.maximum.at(grown, tri.ravel(), np.repeat(weight[tri].max(axis=1), 3) - 1.0 / SEAM_RINGS)
        weight = grown
    return weight, int(bad.sum())


def build_manifold(data, bark_dir, material, tile_m=BARK_TILE_M, collection=None):
    """Smooth cambium with true 1:1 arc-length UVs, diced adaptively at render time for crisp cork displacement."""
    pos, age = data["manifold_pos"], data["manifold_bark_age"]
    tri = data["manifold_idx"].reshape(-1, 3).astype(np.int64)
    uv = data["manifold_uv"].astype(np.float64)
    warped = bark_coordinates(pos.astype(np.float64), uv)
    sign = bark_v_sign(bark_dir, warped, data["manifold_fissure"])

    # True 1:1 arc-length UVs have no integer wrap; ANY triangle crossing a union OR the back seam is blended to BOX!
    corner = uv[tri]
    seam, torn = seam_weight(pos, tri, corner, tile_m)
    print(f"[bark] {len(tri):,} triangles, {torn:,} with UV jumps (unions + back seam), "
          f"{100.0 * float((seam > 0).mean()):.1f}% of vertices blended to box projection", flush=True)

    layer = warped[tri]
    layer[..., 1] *= sign
    rest = to_zup(pos)
    bark_rad = data["manifold_radius"] if "manifold_radius" in data else (0.04 + 0.22 * age).astype(np.float32)
    mesh = build_mesh("PonderosaManifold", rest, tri, {"UV_A": layer}, [material], {
        "bark_age": age, "bark_radius": bark_rad, "dead_wood": data["manifold_dead"], "uv_seam": seam,
    })
    mesh.attributes.new("rest_pos", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", rest.ravel())
    ob = add_object("PonderosaManifold", mesh, collection)

    sub = ob.modifiers.new("AdaptiveDicing", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = sub.render_levels = 0
    sub.show_viewport = False
    ob.cycles.use_adaptive_subdivision = True
    return ob


def build_twigs(data, material, collection=None):
    if len(data["twigs_idx"]) == 0:
        return None
    tri = data["twigs_idx"].reshape(-1, 3)
    mesh = build_mesh(
        "PonderosaTwigs", to_zup(data["twigs_pos"]), tri, {"UVMap": data["twigs_uv"][tri]}, [material],
        {"twigs_age": data["twigs_age"]},
    )
    return add_object("PonderosaTwigs", mesh, collection)


def build_prototype(name, data, prefixes, materials, collection):
    """Merge organ parts into one hidden object, one material slot per part, in the local Y-up frame."""
    pos, nrm, uv, tri, slot, base = [], [], [], [], [], 0
    for k, prefix in enumerate(prefixes):
        t = data[f"{prefix}_idx"].reshape(-1, 3).astype(np.int64)
        pos.append(data[f"{prefix}_pos"])
        nrm.append(data[f"{prefix}_nrm"])
        uv.append(data[f"{prefix}_uv"][t])
        tri.append(t + base)
        slot.append(np.full(len(t), k))
        base += len(pos[-1])
    mesh = build_mesh(
        name, np.concatenate(pos), np.concatenate(tri), {"UVMap": np.concatenate(uv)}, materials,
        slots=np.concatenate(slot), normals=np.concatenate(nrm),
    )
    ob = add_object(name, mesh, collection)
    ob.hide_render = True
    ob.location = (0.0, 0.0, -50.0)  # ignored by Object Info in ORIGINAL space
    return ob


def build_instancer(name, prototypes, pos_yup, quat_xyzw, scale, collection=None, lift_to_ground=True):
    """Point mesh + Geometry Nodes: Instance on Points driven by `inst_rot` (XYZ Euler) and `inst_scl`.

    With several prototypes, point i takes prototype i modulo their number (the default Instance Index).
    When `lift_to_ground=True`, pine-bundle litter laid on y = 0 is lifted onto the pine ground height.
    Specimens with their own pre-seated 3D ground height (Specimens 3 & 4) pass `lift_to_ground=False`.
    """
    co = to_zup(pos_yup)
    if lift_to_ground:
        litter = co[:, 2] < LITTER_MAX_Y_M
        co[litter, 2] += ground_height(co[litter, 0], co[litter, 1])
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", co.ravel())
    me.attributes.new("inst_rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", instance_eulers(quat_xyzw).ravel())
    me.attributes.new("inst_scl", "FLOAT", "POINT").data.foreach_set("value", np.asarray(scale, np.float32))
    me.update()
    ob = add_object(name, me, collection)

    tree = bpy.data.node_groups.new(f"{name}_GN", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    g = Graph(tree)
    infos = [
        g.node("GeometryNodeObjectInfo", {"Object": ob_, "As Instance": True}, transform_space="ORIGINAL").outputs["Geometry"]
        for ob_ in prototypes
    ]
    source = infos[0]
    if len(infos) > 1:
        join = g.node("GeometryNodeJoinGeometry")
        for info in infos:
            tree.links.new(info, join.inputs["Geometry"])
        source = join.outputs["Geometry"]
    rot = g.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    rot.inputs["Name"].default_value = "inst_rot"
    scl = g.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    scl.inputs["Name"].default_value = "inst_scl"
    inst = g.node("GeometryNodeInstanceOnPoints", {
        "Points": g.node("NodeGroupInput").outputs["Geometry"],
        "Instance": source,
        "Pick Instance": len(infos) > 1,
        "Rotation": g.node("FunctionNodeEulerToRotation", {"Euler": rot.outputs["Attribute"]}).outputs["Rotation"],
        "Scale": scl.outputs["Attribute"],
    })
    g.node("NodeGroupOutput", {"Geometry": inst.outputs["Instances"]})
    ob.modifiers.new("Instances", "NODES").node_group = tree
    return ob


def build_organs(data, meta, tex_dir, tree_coll=None):
    """Create every organ instancer. Return the fascicle instancers (hidden in clay views) and the organ count."""
    protos = bpy.data.collections.new("Prototypes")
    bpy.context.scene.collection.children.link(protos)
    sheath = sheath_material(tex_dir)
    needles = {c: needle_material(c, tex_dir) for c in dict.fromkeys(meta["fascicle_cohorts"])}

    which = data["fascicle_proto"]
    if len(which) and not (0 <= which.min() and which.max() < len(meta["fascicle_cohorts"])):
        raise ValueError("fascicle_proto index out of range")
    foliage, expected = [], 0
    for k, cohort in enumerate(meta["fascicle_cohorts"]):
        sel = which == k
        if not sel.any():
            continue
        proto = build_prototype(
            f"FascicleProto_{k:02d}", data, (f"organ_fasc_{k}_needle", f"organ_fasc_{k}_sheath"),
            [needles[cohort], sheath], protos,
        )
        foliage.append(build_instancer(
            f"Fascicles_{k:02d}", [proto], data["fascicle_pos"][sel], data["fascicle_quat"][sel], data["fascicle_scale"][sel],
            collection=tree_coll,
        ))
        expected += int(sel.sum())
    for organ in ("bud", "cone"):
        count = len(data[f"{organ}_pos"])
        if count == 0:
            continue
        mat = organ_material(f"{organ.title()}Mat", tex_dir, organ)
        proto = build_prototype(f"{organ.title()}Proto", data, (f"organ_{organ}",), [mat], protos)
        foliage.append(build_instancer(
            f"{organ.title()}s", [proto], data[f"{organ}_pos"], data[f"{organ}_quat"], data[f"{organ}_scale"],
            collection=tree_coll,
        ))
        expected += count
    return foliage, expected


def build_sierra_granite_boulders(material, seed):
    """Cleaved, angular low Sierra granodiorite rock outcrops deeply embedded in the forest slope (ZERO smooth beanbags!)."""
    rng = np.random.default_rng(seed + 313)
    boulders = []
    # Only 5 natural deeply-embedded angular granite slabs offset organically away from the trunk (shown only in shaded 05!)
    specs = [
        (-5.8, -3.6, 1.45, 0.42, 1.05), (6.4, -4.8, 1.30, 0.36, 0.92),
        (-8.6, 3.8, 1.85, 0.55, 1.35), (4.8, 5.2, 1.15, 0.34, 0.85),
        (-3.2, -5.4, 0.72, 0.22, 0.56),
    ]
    for bi, (bx, by, sx, sy, sz) in enumerate(specs):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0, location=(0.0, 0.0, 0.0))
        ob = bpy.context.active_object
        ob.name = f"SierraBoulder_{bi:02d}"
        me = ob.data
        # Random sharp granite joint cleavage planes (gives real angular crystalline rock faces, NOT marshmallow blobs!)
        planes = []
        for _ in range(7):
            nv = Vector((float(rng.normal()), float(rng.normal()), float(rng.normal(0.35, 0.6)))).normalized()
            planes.append((nv, float(rng.uniform(0.58, 0.88))))
        s_off = float(rng.uniform(0.0, 50.0))
        for v in me.vertices:
            p = v.co.copy()
            # Slice smoothly against granite cleavage planes
            for nv, dist_p in planes:
                over = p.dot(nv) - dist_p
                if over > 0.0:
                    p -= nv * (over * 0.88)
            n1 = noise.noise((p.x * 2.2 + s_off, p.y * 2.2 - s_off, p.z * 2.2))
            n2 = noise.noise((p.x * 6.5 - s_off, p.y * 6.5 + s_off, p.z * 6.5))
            d = 1.0 + 0.14 * n1 + 0.045 * n2
            v.co = Vector((p.x * sx * d, p.y * sz * d, p.z * sy * d))
        for poly in me.polygons:
            poly.use_smooth = False  # crisp granite fracture facets!
        me.materials.append(material)
        gz = float(ground_height(np.array([bx]), np.array([by]))[0])
        ob.location = (bx, by, gz + sy * 0.12)
        ob.rotation_euler = (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(0.0, 6.28)))
        boulders.append(ob)
    return boulders


def build_background_forest(data, seed):
    """Lightweight distant Sierra Ponderosa treeline along the far ridge (70-185 m away, visible ONLY in shot 05).

    Synthesizes ONE compact 3D distant-LOD pine silhouette directly from our hero specimen's actual crown
    envelope & trunk proportions (~2,800 triangles total — ZERO nested 300k needle instances, < 1 MB RAM!),
    then instances it along the far ridge so shot 05 sits in a real Sierra clearing instead of a Mars void.
    """
    rng = np.random.default_rng(seed + 909)
    # Build distant-LOD matte pine foliage & bark materials (calibrated to match hero PROSPECT-D + atmospheric haze)
    mat_b, gb, outb = new_material("BgPine_Bark")
    gb.put(outb.inputs["Surface"], principled(gb, (0.095, 0.062, 0.042), 0.90, specular=0.12))
    mat_f, gf, outf = new_material("BgPine_Foliage")
    pos_f = gf.node("ShaderNodeNewGeometry").outputs["Position"]
    fv = gf.ramp(gf.noise(pos_f, 0.85, 4.0, 0.65), 0.25, 0.75, 0.65, 1.25)
    fcol = gf.vec("MULTIPLY", (0.042, 0.068, 0.024), gf.splat(fv))
    dist_f = gf.node("ShaderNodeCameraData").outputs["View Distance"]
    fcol = gf.mix(gf.ramp(dist_f, 55.0, 220.0, 0.0, 0.58), fcol, (0.14, 0.17, 0.22))
    gf.put(outf.inputs["Surface"], principled(gf, fcol, 0.88, specular=0.10))

    # Build 1 compact distant Ponderosa proxy mesh from actual crown fascicle clusters (k-means-free grid voxels!)
    fp_z = to_zup(data["fascicle_pos"])
    fp_z = fp_z[fp_z[:, 2] > 2.5]
    # Quantize crown into ~160 irregular foliage cloud nodes (0.95 m cells) + tapered trunk cylinder
    vox = np.floor(fp_z / 1.15).astype(np.int32)
    _, uniq_i = np.unique(vox, axis=0, return_index=True)
    centers = fp_z[uniq_i]
    if len(centers) > 140:
        centers = centers[rng.choice(len(centers), size=140, replace=False)]

    # Base icosphere (12 verts, 20 tris) deformed per crown puff for crisp irregular distant pine silhouette
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    ico_v = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float32)
    ico_v /= np.linalg.norm(ico_v, axis=1, keepdims=True)
    ico_t = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)

    pts_l, tri_l, slot_l = [], [], []
    base = 0
    # Tapered trunk (8 sides, 2 rings)
    ang = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    h_top = float(fp_z[:, 2].max()) * 0.92 if len(fp_z) else 20.0
    t_v = np.concatenate([
        np.stack([0.36 * np.cos(ang), 0.36 * np.sin(ang), np.full(8, -0.5)], -1),
        np.stack([0.08 * np.cos(ang), 0.08 * np.sin(ang), np.full(8, h_top)], -1),
    ]).astype(np.float32)
    t_tri = []
    for i in range(8):
        j = (i + 1) % 8
        t_tri += [[i, j, j + 8], [i, j + 8, i + 8]]
    pts_l.append(t_v)
    tri_l.append(np.asarray(t_tri, np.int32))
    slot_l.append(np.zeros(len(t_tri), dtype=np.int32))
    base += len(t_v)

    for c in centers:
        r_xy = float(rng.uniform(0.68, 1.15))
        r_z = float(rng.uniform(0.42, 0.78))
        jitter = rng.uniform(0.75, 1.28, size=(len(ico_v), 1)).astype(np.float32)
        v_c = c[None, :] + ico_v * np.array([r_xy, r_xy, r_z], np.float32)[None, :] * jitter
        pts_l.append(v_c)
        tri_l.append(ico_t + base)
        slot_l.append(np.ones(len(ico_t), dtype=np.int32))
        base += len(v_c)

    pos_all = np.concatenate(pts_l, axis=0)
    tri_all = np.concatenate(tri_l, axis=0)
    uv_all = np.zeros((len(tri_all), 3, 2), dtype=np.float32)
    proxy_me = build_mesh("BgSierraPineProxy", pos_all, tri_all, {"UVMap": uv_all}, [mat_b, mat_f], slots=np.concatenate(slot_l))

    bg_obs = []
    back_az = math.atan2(0.62, -0.78)
    for k in range(28):
        ang_k = back_az + float(rng.uniform(-1.12, 1.12))
        if abs(ang_k - back_az) < 0.22:
            dist = float(rng.uniform(115.0, 185.0))
        else:
            dist = float(rng.uniform(62.0, 165.0))
        tx, ty = dist * math.cos(ang_k), dist * math.sin(ang_k)
        tz = float(ground_height(np.array([tx]), np.array([ty]))[0]) - 0.15
        ob = add_object(f"BgSierraPine_{k:02d}", proxy_me)
        ob.location = (tx, ty, tz)
        scl = float(rng.uniform(0.70, 1.32))
        ob.scale = (scl, scl, scl * float(rng.uniform(0.88, 1.12)))
        ob.rotation_euler = (0.0, 0.0, float(rng.uniform(0.0, 2.0 * math.pi)))
        bg_obs.append(ob)
    return bg_obs


def check_instances(expected):
    found = sum(1 for i in bpy.context.evaluated_depsgraph_get().object_instances if i.is_instance)
    print(f"[instances] {found:,} evaluated, {expected:,} expected", flush=True)
    if found != expected:
        raise RuntimeError("Geometry Nodes instancing did not produce every instance")


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def noise_field(x, y, scale, seed):
    return np.array([noise.noise((px * scale, py * scale, seed)) for px, py in zip(x.tolist(), y.tolist())])


def ground_height(x, y):
    """Organic Sierra clearing floor: subtle root-zone duff mound, micro-undulation & gentle distant forested ridge."""
    r = np.hypot(x, y)
    # Gentle organic root-zone duff mound (+0.26 m) under the spreading root buttresses
    mound = 0.26 * np.exp(-((r / 2.2) ** 2))
    relief = 0.065 * noise_field(x, y, 0.55, 3.1) * (1.0 - smoothstep(12.0, 24.0, r))
    relief += 0.018 * noise_field(x, y, 3.2, 7.7) * (1.0 - smoothstep(8.0, 14.0, r))
    gentle_swell = 0.5 + 0.5 * np.tanh(1.6 * noise_field(x, y, 0.010, 11.3) + 0.5 * noise_field(x, y, 0.025, 5.9))
    far_ridge = (4.5 + 7.5 * gentle_swell) * smoothstep(55.0, GROUND_RADIUS_M, r)
    return mound + relief + far_ridge


def build_ground(material):
    """Polar grid, dense near the trunk and geometric beyond. The centre hole is inside the trunk."""
    radii = np.concatenate([
        np.linspace(0.08 ** 0.5, GROUND_NEAR_M ** 0.5, 110) ** 2,
        np.geomspace(GROUND_NEAR_M, GROUND_RADIUS_M, 81)[1:],
    ])
    sides = 288
    a = np.arange(sides) * (2.0 * math.pi / sides)
    r = np.repeat(radii, sides)
    x, y = r * np.tile(np.cos(a), len(radii)), r * np.tile(np.sin(a), len(radii))
    z = ground_height(x, y)
    i = np.arange((len(radii) - 1) * sides)
    j = (i // sides) * sides + (i + 1) % sides
    tri = np.concatenate([np.stack([i, i + sides, j + sides], -1), np.stack([i, j + sides, j], -1)])
    pos = np.stack([x, y, z], -1)
    add_object("GroundPlinth", build_mesh("GroundPlinth", pos, tri, {"UVMap": pos[tri][..., :2]}, [material]))


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

def setup_cycles(scene, exposure):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue  # backend not compiled into this build
        prefs.refresh_devices()
        for d in prefs.devices:
            d.use = d.type == backend
        names = [d.name for d in prefs.devices if d.use]
        if names:
            print(f"[cycles] {backend}: {', '.join(names)}", flush=True)
            break
    else:
        raise RuntimeError("No OptiX or CUDA device available to Cycles")

    cy = scene.cycles
    cy.device = "GPU"
    # Adaptive dicing needs the experimental feature set. Each shot sets the object's own rate, a multiple of this one.
    cy.feature_set = "EXPERIMENTAL"
    cy.dicing_rate = 1.0
    cy.offscreen_dicing_scale = 4.0
    # No denoiser: it smears sub-pixel needles into a halo
    cy.use_denoising = False
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.015
    # Unclamped direct samples preserve real sunlit waxy leaf & needle specular glints!
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 10.0
    cy.max_bounces = 8
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 4
    cy.transmission_bounces = 6
    cy.transparent_max_bounces = 8

    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    for transform, look in (("AgX", "AgX - Base Contrast"), ("AgX", "None"), ("Filmic", "None")):
        try:
            scene.view_settings.view_transform = transform
            scene.view_settings.look = look
            break
        except TypeError:
            continue
    scene.view_settings.exposure = exposure


def setup_sky(scene, elevation_deg, rotation_deg):
    world = bpy.data.worlds.new("AfternoonSky")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    g = Graph(world.node_tree)
    sky = g.node(
        "ShaderNodeTexSky", sky_type="NISHITA", sun_disc=True, sun_intensity=1.0,
        air_density=0.95, dust_density=0.30, ozone_density=1.40,
        sun_elevation=math.radians(elevation_deg), sun_rotation=math.radians(rotation_deg),
    )
    background = g.node("ShaderNodeBackground", {"Color": sky.outputs[0], "Strength": 1.0})
    g.node("ShaderNodeOutputWorld", {"Surface": background.outputs[0]})


def add_camera(name, spec, fstop):
    eye, target = (Vector(to_zup(spec[k]).tolist()) for k in ("eye", "target"))
    cam = bpy.data.cameras.new(name)
    cam.lens = spec["lens_mm"]  # 36 mm sensor along the longer image side (AUTO fit)
    cam.clip_start, cam.clip_end = 0.01, 1000.0
    if fstop is not None:
        cam.dof.use_dof = True
        cam.dof.focus_distance = (target - eye).length
        cam.dof.aperture_fstop = fstop
    ob = add_object(name, cam)
    ob.location = eye
    ob.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
    return ob


@contextmanager
def clay_view(bark, twig, bark_clay, twig_clay, clay):
    """Swap every material slot to clay, preserving bark displacement AND scaly twig relief."""
    slots = [(me, i, mat) for me in bpy.data.meshes for i, mat in enumerate(me.materials)]
    try:
        for me, i, mat in slots:
            if mat == bark:
                me.materials[i] = bark_clay
            elif twig is not None and mat == twig:
                me.materials[i] = twig_clay
            else:
                me.materials[i] = clay
        yield
    finally:
        for me, i, mat in slots:
            me.materials[i] = mat


def render_shots(scene, cameras, out_dir, samples, manifold, twigs, clay_materials, foliage, bg_forest, only):
    """`foliage` is hidden in clay views. `bg_forest` is shown only in `05_full_tree_shaded`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bark = manifold.data.materials[0]
    twig_mat = twigs.data.materials[0] if (twigs is not None and twigs.data.materials) else None
    for name, key, (w, h), floor, divisor, fstop, is_clay, dicing, max_sub, off_scl in SHOTS:
        if only and name[:2] not in only:
            continue
        scene.camera = add_camera(name, cameras[key], fstop)
        scene.render.resolution_x, scene.render.resolution_y = w, h
        scene.cycles.samples = max(floor, samples // divisor)
        use_adapt = max_sub > 0
        scene.cycles.max_subdivisions = max(1, max_sub)
        scene.cycles.offscreen_dicing_scale = off_scl
        manifold.cycles.use_adaptive_subdivision = use_adapt
        manifold.modifiers["AdaptiveDicing"].show_render = use_adapt
        manifold.cycles.dicing_rate = dicing
        for ob in foliage:
            ob.hide_render = is_clay
        show_bg = (name[:2] == "05")
        for ob in bg_forest:
            ob.hide_render = not show_bg
        path = out_dir / f"{name}.png"
        scene.render.filepath = str(path)
        started = time.time()
        t0 = time.perf_counter()
        with clay_view(bark, twig_mat, *clay_materials) if is_clay else nullcontext():
            bpy.ops.render.render(write_still=True)
        seconds = time.perf_counter() - t0
        if not path.is_file() or path.stat().st_mtime < started - 2.0:
            raise RuntimeError(f"Render did not write {path}")
        print(f"[shot] {name}: {seconds:.2f} s, {w}x{h}, {scene.cycles.samples} spp, dicing {dicing} px (sub {max_sub})", flush=True)


def main():
    p = argparse.ArgumentParser(prog="render_specimen_pine_cycles")
    p.add_argument("--specimen-dir", type=Path, required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--exposure", type=float, default=-2.78)
    p.add_argument("--sun-elevation-deg", type=float, default=None)
    p.add_argument("--sun-rotation-deg", type=float, default=None)
    p.add_argument("--only", nargs="*", default=[], help="Shot numbers to render, e.g. --only 01 03")
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

    root = args.specimen_dir.resolve()
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    tile_m = float(meta.get("bark_tile_m", BARK_TILE_M))
    sun_elev = float(args.sun_elevation_deg if args.sun_elevation_deg is not None else meta.get("sun_elevation_deg", 36.0))
    sun_rot = float(args.sun_rotation_deg if args.sun_rotation_deg is not None else meta.get("sun_rotation_deg", 58.0))
    with np.load(root / "specimen_pine.npz") as npz:
        data = {k: npz[k] for k in npz.files}
    bark_dir, tex_dir = root / meta["bark_mature_dir"], root / meta["organs_dir"]

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_cycles(scene, args.exposure)
    setup_sky(scene, sun_elev, sun_rot)
    verify_frames(data["fascicle_quat"])
    tree_coll = bpy.data.collections.new("HeroPine")
    scene.collection.children.link(tree_coll)
    manifold = build_manifold(data, bark_dir, bark_material(bark_dir, tile_m=tile_m), tile_m=tile_m, collection=tree_coll)
    twigs = build_twigs(data, twig_material(), collection=tree_coll)
    foliage, organs = build_organs(data, meta, tex_dir, tree_coll=tree_coll)
    check_instances(organs)
    build_ground(ground_material())
    bg_forest = []  # Zero low-poly proxy trees or rocks! Real understory & forest are Specimen 3 & Phase 5.
    del data
    gc.collect()
    print(f"[scene] built in {time.perf_counter() - t0:.2f} s (sun elev={sun_elev:.1f} rot={sun_rot:.1f} tile={tile_m:.2f}m)", flush=True)
    clay = bark_clay_material(bark_dir, tile_m=tile_m), twig_clay_material(), clay_material()
    render_shots(scene, meta["cameras"], root / "raw", args.samples, manifold, twigs, clay, foliage, bg_forest, set(args.only))


if __name__ == "__main__":
    main()
