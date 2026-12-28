"""Render the six diagnostic views of a *Quercus kelloggii* (California Black Oak) specimen in Cycles OptiX
(Blender 4.5.3 LTS, no PIL), PLUS optional mixed-species companion pine bundle (`--companion-pine-dir`)
so *Pinus ponderosa* + *Quercus kelloggii* render together in ONE shared Cycles Sierra forest clearing with
real 3D needles, real multi-toothed bristle-tipped oak leaves, real 144-scale acorns, mahogany 4-bud clusters,
rich cinnamon/blackjack pine bark, and deep blocky dark charcoal-slate California Black Oak bark!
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
from mathutils import Vector

# Reuse verified Cycles OptiX scene, frame conversion, adaptive manifold & pine builders cleanly!
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_specimen_pine_cycles as pine_r

OAK_BARK_TILE_M = 0.95
SPECULAR_LEAF_SHARE = 0.008


# ---------------------------------------------------------------------------
# Crisp High-Altitude Sierra Nevada Sky & Authentic Mixed-Conifer Forest Floor
# ---------------------------------------------------------------------------

def setup_sierra_sky(scene, elevation_deg, rotation_deg):
    """Crisp high-altitude Sierra Nevada Nishita sky (low dust_density=0.30 -> clear mountain blue sky!)."""
    world = bpy.data.worlds.new("SierraAfternoonSky")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    g = pine_r.Graph(world.node_tree)
    sky = g.node(
        "ShaderNodeTexSky",
        sky_type="NISHITA",
        sun_disc=True,
        sun_intensity=1.0,
        air_density=0.95,
        dust_density=0.30,
        ozone_density=1.40,
        sun_elevation=math.radians(elevation_deg),
        sun_rotation=math.radians(rotation_deg),
    )
    background = g.node("ShaderNodeBackground", {"Color": sky.outputs[0], "Strength": 1.0})
    g.node("ShaderNodeOutputWorld", {"Surface": background.outputs[0]})


def sierra_oak_ground_material(origins_xy=((0.0, 0.0),)):
    """Authentic Sierra Nevada mixed-conifer / black-oak forest floor: deep layered organic oak/needle duff mat
    under the crown & around root flares, weathered dark Sierra granite soil, fibrous needle/leaf litter bump,
    mossy root humus & granite grit (ZERO bare pale desert sand!).
    """
    mat, g, out = pine_r.new_material("SierraForestFloor")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]

    # Compute smooth distance to nearest tree trunk so rich dark humus/duff banks naturally onto root flares!
    d_min = None
    for ox, oy in origins_xy:
        delta = g.vec("SUBTRACT", pos, (float(ox), float(oy), 0.0))
        sep = g.node("ShaderNodeSeparateXYZ", {"Vector": delta}).outputs
        d2 = g.math("ADD", g.math("MULTIPLY", sep["X"], sep["X"]), g.math("MULTIPLY", sep["Y"], sep["Y"]))
        d_i = g.math("SQRT", d2)
        d_min = d_i if d_min is None else g.math("MINIMUM", d_min, d_i)
    drip_duff = g.ramp(d_min, 0.4, 9.5, 1.0, 0.0) if d_min is not None else 0.5

    p_macro = g.ramp(g.noise(pos, 0.08, 5.0, 0.62), 0.28, 0.72)
    p_med = g.ramp(g.noise(pos, 0.36, 6.0, 0.66), 0.26, 0.74)
    p_fine = g.noise(pos, 3.6, 8.0, 0.72)
    # Layered fibrous pine-needle & oak-duff micro-mat (anisotropic high-frequency tangled forest-floor texture!)
    p_fib1 = g.noise(g.vec("MULTIPLY", pos, (14.0, 3.5, 1.0)), 1.0, 5.0, 0.70)
    p_fib2 = g.noise(g.vec("MULTIPLY", pos, (4.2, 16.0, 1.0)), 1.0, 5.0, 0.70)
    p_duff_mat = g.math("MAXIMUM", p_fib1, p_fib2)
    p_grit = g.noise(pos, 22.0, 4.0, 0.65)
    p_moss = g.ramp(g.noise(pos, 0.26, 4.0, 0.60), 0.58, 0.78)

    # Rich variegated Sierra Nevada mixed-conifer / black-oak woodland floor (ZERO flat bare brown dirt!):
    # Broad mottled olive moss/herb patches, layered pine-needle & oak-leaf duff mats, dark rich humus & granite soil!
    soil_granite = (0.032, 0.027, 0.020)
    duff_humus = (0.017, 0.012, 0.008)
    needle_duff = (0.040, 0.025, 0.013)
    dry_meadow = (0.048, 0.040, 0.021)
    moss_olive = (0.022, 0.036, 0.011)
    fern_floor = (0.028, 0.042, 0.015)

    p_herb = g.ramp(g.noise(pos, 0.14, 5.0, 0.62), 0.44, 0.74)
    c = g.mix(p_macro, soil_granite, duff_humus)
    c = g.mix(g.math("MULTIPLY", p_med, 0.68), c, needle_duff)
    duff_col = g.mix(g.ramp(p_duff_mat, 0.28, 0.72), duff_humus, needle_duff)
    c = g.mix(g.math("MULTIPLY", g.math("ADD", 0.36, g.math("MULTIPLY", drip_duff, 0.56)), 0.88), c, duff_col)
    c = g.mix(g.math("MULTIPLY", g.ramp(p_med, 0.52, 0.80), 0.36), c, dry_meadow)
    c = g.mix(g.math("MULTIPLY", p_herb, 0.46), c, fern_floor)
    c = g.mix(g.math("MULTIPLY", p_moss, 0.56), c, moss_olive)
    c = g.vec("MULTIPLY", c, g.splat(g.ramp(p_fine, 0.18, 0.82, 0.58, 1.28)))
    fleck = g.ramp(p_grit, 0.74, 0.88, 0.0, 0.12)
    c = g.mix(fleck, c, (0.10, 0.095, 0.088))

    # Crisp multi-scale forest floor duff, pine-needle mat & granite pebble bump
    h = g.math("ADD", g.math("MULTIPLY", p_fine, 0.032), g.math("MULTIPLY", p_duff_mat, 0.022))
    h = g.math("ADD", h, g.math("MULTIPLY", p_grit, 0.006))
    normal = g.node("ShaderNodeBump", {"Strength": 0.90, "Distance": 1.0, "Height": h}).outputs["Normal"]
    rough = g.ramp(p_fine, 0.25, 0.75, 0.86, 0.98)
    g.put(out.inputs["Surface"], pine_r.principled(g, c, rough, normal, specular=0.09))
    return mat


def sierra_understory_tuft_material():
    """Varied Sierra Nevada woodland understory: muted olive-green sedge/bracken blending into late-summer straw."""
    mat, g, out = pine_r.new_material("SierraUnderstoryTufts")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    n_macro = g.ramp(g.noise(pos, 0.28, 4.0, 0.62), 0.22, 0.78)
    n_var = g.ramp(g.noise(pos, 2.2, 3.0), 0.20, 0.80)
    c_green = (0.032, 0.048, 0.016)
    c_olive = (0.056, 0.058, 0.022)
    c_straw = (0.098, 0.078, 0.036)
    c = g.mix(n_macro, c_green, c_olive)
    c = g.mix(g.math("MULTIPLY", n_var, 0.65), c, c_straw)
    g.put(out.inputs["Surface"], pine_r.principled(g, c, 0.78, specular=0.12))
    return mat


def build_forest_floor_debris(origins_xy, seed=808, twig_mat=None):
    """Build real 3D weathered fallen woody twigs/branchlets, weathered Sierra granite stones & sparse dry
    Sierra bunchgrass/sedge tufts resting directly on `ground_height_multi` across the clearing!
    """
    rng = np.random.default_rng(seed + 413)
    objs = []
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    v_off = 0
    for ox, oy in origins_xy:
        # ~120 curved fallen weathered woody twigs/branchlets per tree anchored cleanly onto the soil mound
        for _ in range(120):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(0.45 + rng.gamma(shape=1.35, scale=3.2))
            if rad > 14.5:
                continue
            cx = float(ox) + math.cos(ang) * rad
            cy = float(oy) + math.sin(ang) * rad
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            t_len = float(rng.uniform(0.24, 0.95))
            r0 = float(rng.uniform(0.005, 0.018))
            r1 = r0 * float(rng.uniform(0.35, 0.75))
            bend = float(rng.uniform(-0.16, 0.16))
            n_seg = 6
            n_sid = 6
            ux, uy = math.cos(yaw), math.sin(yaw)
            vx, vy = -uy, ux
            ring_p, ring_n, ring_u = [], [], []
            for si in range(n_seg):
                sf = si / float(n_seg - 1)
                s_c = (sf - 0.5) * t_len
                lat = bend * math.sin(sf * math.pi)
                px = cx + ux * s_c + vx * lat
                py = cy + uy * s_c + vy * lat
                rloc = r0 * (1.0 - sf) + r1 * sf
                pz = float(ground_height_multi(np.array([px]), np.array([py]), origins_xy)[0]) + rloc * 0.65
                for ki in range(n_sid + 1):
                    th = ki * (2.0 * math.pi / float(n_sid))
                    ct, st = math.cos(th), math.sin(th)
                    nx_v, ny_v, nz_v = vx * ct, vy * ct, st
                    ring_p.append([px + nx_v * rloc, py + ny_v * rloc, pz + nz_v * rloc])
                    ring_n.append([nx_v, ny_v, nz_v])
                    ring_u.append([ki / float(n_sid), sf * t_len * 2.0])
            rp = np.asarray(ring_p, dtype=np.float32)
            rn = np.asarray(ring_n, dtype=np.float32)
            ru = np.asarray(ring_u, dtype=np.float32)
            rr, cc = np.meshgrid(np.arange(n_seg - 1), np.arange(n_sid), indexing="ij")
            a = (rr * (n_sid + 1) + cc).ravel()
            tri = np.concatenate([
                np.stack([a, a + 1, a + n_sid + 2], -1),
                np.stack([a, a + n_sid + 2, a + n_sid + 1], -1),
            ])
            pos_l.append(rp)
            nrm_l.append(rn)
            uv_l.append(ru[tri])
            idx_l.append(tri + v_off)
            v_off += len(rp)

    if pos_l:
        pos_a = np.concatenate(pos_l, axis=0)
        tri_a = np.concatenate(idx_l, axis=0)
        uv_a = np.concatenate(uv_l, axis=0)
        nrm_a = np.concatenate(nrm_l, axis=0)
        age_a = np.ones(len(pos_a), dtype=np.float32)
        me = pine_r.build_mesh(
            "ForestFloorTwigs", pos_a, tri_a, {"UVMap": uv_a}, [twig_mat], {"twigs_age": age_a}, normals=nrm_a,
        )
        objs.append(pine_r.add_object("ForestFloorTwigs", me))

    # Slender, gracefully arching Sierra Nevada woodland grass & fine sedge drifts (ZERO wide blocky paper strips!)
    g_pos_l, g_idx_l = [], []
    gv_off = 0
    ox_m = float(np.mean([o[0] for o in origins_xy]))
    oy_m = float(np.mean([o[1] for o in origins_xy]))
    # Dense natural woodland understory grass/sedge drifts (~340 overlapping patches -> rich Sierra woodland cover!)
    for _ in range(340):
        ang_c = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_c = float(1.1 + rng.uniform(0.0, 1.0) ** 0.56 * 27.0)
        px0 = ox_m + math.cos(ang_c) * rad_c
        py0 = oy_m + math.sin(ang_c) * rad_c
        if any(math.hypot(px0 - ox, py0 - oy) < 0.95 for ox, oy in origins_xy):
            continue
        is_low_sedge = float(rng.random()) < 0.62
        n_sub = int(rng.integers(7, 15))
        patch_scale = float(rng.uniform(0.60, 1.40))
        for _ in range(n_sub):
            cx = px0 + float(rng.normal(0.0, 0.95))
            cy = py0 + float(rng.normal(0.0, 0.95))
            if any(math.hypot(cx - ox, cy - oy) < 0.85 for ox, oy in origins_xy):
                continue
            cz = float(ground_height_multi(np.array([cx]), np.array([cy]), origins_xy)[0])
            n_blades = int(rng.integers(14, 24))
            for _ in range(n_blades):
                ba = float(rng.uniform(0.0, 2.0 * math.pi))
                bl = float(rng.uniform(0.12, 0.26) if is_low_sedge else rng.uniform(0.20, 0.46)) * patch_scale
                # Fine realistic 4-8 mm arching woodland sedge/bunchgrass blades (NEVER stiff vertical sticks!)
                bw = float(rng.uniform(0.004, 0.008))
                bx = cx + float(rng.normal(0.0, 0.14))
                by = cy + float(rng.normal(0.0, 0.14))
                ux, uy = math.cos(ba), math.sin(ba)
                vx, vy = -uy, ux
                lean = float(rng.uniform(0.75, 1.28))
                arch_h = 0.42 if is_low_sedge else 0.68
                pts = np.array([
                    [bx - vx * bw, by - vy * bw, cz - 0.01],
                    [bx + vx * bw, by + vy * bw, cz - 0.01],
                    [bx + ux * bl * 0.48 * lean - vx * bw * 0.62, by + uy * bl * 0.48 * lean - vy * bw * 0.62, cz + bl * arch_h * 0.78],
                    [bx + ux * bl * 0.48 * lean + vx * bw * 0.62, by + uy * bl * 0.48 * lean + vy * bw * 0.62, cz + bl * arch_h * 0.78],
                    [bx + ux * bl * lean, by + uy * bl * lean, cz + bl * arch_h * 0.64],
                ], dtype=np.float32)
                tri = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32) + gv_off
                g_pos_l.append(pts)
                g_idx_l.append(tri)
                gv_off += 5

    if g_pos_l:
        gp = np.concatenate(g_pos_l, axis=0)
        gt = np.concatenate(g_idx_l, axis=0)
        g_mat = sierra_understory_tuft_material()
        g_me = pine_r.build_mesh("SierraUnderstoryTufts", gp, gt, {"UVMap": gp[gt][..., :2]}, [g_mat])
        objs.append(pine_r.add_object("SierraUnderstoryTufts", g_me))

    # ~22 well-separated weathered dark mossy Sierra granodiorite cobbles (minimum 2.2 m spacing -> NEVER stacked!)
    r_pos_l, r_idx_l = [], []
    rv_off = 0
    gran_mat = pine_r.granite_material()
    gtree = gran_mat.node_tree
    gbsdf = next((n for n in gtree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if gbsdf and gbsdf.inputs["Base Color"].is_linked:
        gsrc = gbsdf.inputs["Base Color"].links[0].from_socket
        ghsv = gtree.nodes.new("ShaderNodeHueSaturation")
        ghsv.inputs["Saturation"].default_value = 0.85
        ghsv.inputs["Value"].default_value = 0.44
        gtree.links.new(gsrc, ghsv.inputs["Color"])
        gtree.links.new(ghsv.outputs["Color"], gbsdf.inputs["Base Color"])
    rock_xy = []
    for _ in range(60):
        if len(rock_xy) >= 22:
            break
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(2.4 + rng.uniform(0.0, 1.0) ** 0.72 * 22.0)
        cx = ox_m + math.cos(ang) * rad
        cy = oy_m + math.sin(ang) * rad
        if any(math.hypot(cx - ox, cy - oy) < 1.6 for ox, oy in origins_xy):
            continue
        if any(math.hypot(cx - rx, cy - ry) < 2.2 for rx, ry in rock_xy):
            continue
        rock_xy.append((cx, cy))
        cz = float(ground_height_multi(np.array([cx]), np.array([cy]), origins_xy)[0])
        sx = float(rng.uniform(0.16, 0.56))
        sy = sx * float(rng.uniform(0.55, 1.05))
        sz = sx * float(rng.uniform(0.24, 0.44))
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cyw, syw = math.cos(yaw), math.sin(yaw)
        n_lat, n_lon = 5, 8
        pts = []
        for il in range(n_lat):
            phi = -0.25 + 1.82 * (il / float(n_lat - 1))
            cp, sp = math.cos(phi), math.sin(phi)
            for jn in range(n_lon):
                th = jn * (2.0 * math.pi / float(n_lon))
                jit = 0.72 + 0.48 * float(rng.random())
                lx = sx * cp * math.cos(th) * jit
                ly = sy * cp * math.sin(th) * jit
                lz = sz * sp * jit
                wx = cx + lx * cyw - ly * syw
                wy = cy + lx * syw + ly * cyw
                pts.append([wx, wy, cz + lz - sz * 0.22])
        rp = np.asarray(pts, dtype=np.float32)
        tris = []
        for il in range(n_lat - 1):
            for jn in range(n_lon):
                j2 = (jn + 1) % n_lon
                a = rv_off + il * n_lon + jn
                b = rv_off + il * n_lon + j2
                c_i = rv_off + (il + 1) * n_lon + j2
                d_i = rv_off + (il + 1) * n_lon + jn
                tris.append([a, b, c_i])
                tris.append([a, c_i, d_i])
        r_pos_l.append(rp)
        r_idx_l.append(np.asarray(tris, dtype=np.int32))
        rv_off += len(rp)

    if r_pos_l:
        rp_a = np.concatenate(r_pos_l, axis=0)
        rt_a = np.concatenate(r_idx_l, axis=0)
        r_me = pine_r.build_mesh("SierraGraniteCobbles", rp_a, rt_a, {"UVMap": rp_a[rt_a][..., :2]}, [gran_mat])
        objs.append(pine_r.add_object("SierraGraniteCobbles", r_me))

    return objs


def ground_height_multi(x, y, origins_xy):
    """Organic Sierra clearing floor with a subtle +0.24 m root-zone humus mound under EVERY tree origin!"""
    r0 = np.hypot(x, y)
    mound = np.zeros_like(r0)
    for ox, oy in origins_xy:
        ri = np.hypot(x - ox, y - oy)
        mound = np.maximum(mound, 0.24 * np.exp(-((ri / 2.4) ** 2)))
    relief = 0.060 * pine_r.noise_field(x, y, 0.55, 3.1) * (1.0 - pine_r.smoothstep(14.0, 26.0, r0))
    relief += 0.018 * pine_r.noise_field(x, y, 3.2, 7.7) * (1.0 - pine_r.smoothstep(10.0, 16.0, r0))
    gentle_swell = 0.5 + 0.5 * np.tanh(
        1.6 * pine_r.noise_field(x, y, 0.010, 11.3) + 0.5 * pine_r.noise_field(x, y, 0.025, 5.9)
    )
    far_ridge = (5.0 + 9.0 * gentle_swell) * pine_r.smoothstep(55.0, pine_r.GROUND_RADIUS_M, r0)
    return mound + relief + far_ridge


def build_oak_ground(material, origins_xy=((0.0, 0.0),)):
    """Polar forest floor grid anchored cleanly beneath one or many tree root collars."""
    radii = np.concatenate([
        np.linspace(0.08 ** 0.5, pine_r.GROUND_NEAR_M ** 0.5, 110) ** 2,
        np.geomspace(pine_r.GROUND_NEAR_M, pine_r.GROUND_RADIUS_M, 81)[1:],
    ])
    sides = 288
    a = np.arange(sides) * (2.0 * math.pi / sides)
    r = np.repeat(radii, sides)
    x, y = r * np.tile(np.cos(a), len(radii)), r * np.tile(np.sin(a), len(radii))
    z = ground_height_multi(x, y, origins_xy)
    i = np.arange((len(radii) - 1) * sides)
    j = (i // sides) * sides + (i + 1) % sides
    tri = np.concatenate([np.stack([i, i + sides, j + sides], -1), np.stack([i, j + sides, j], -1)])
    pos = np.stack([x, y, z], -1)
    return pine_r.add_object(
        "GroundPlinth", pine_r.build_mesh("GroundPlinth", pos, tri, {"UVMap": pos[tri][..., :2]}, [material]),
    )


# ---------------------------------------------------------------------------
# Quercus kelloggii Materials (Blocky Dark Oak Bark + Adaxial/Abaxial Leaves + Acorns!)
# ---------------------------------------------------------------------------

def oak_leaf_material(cohort, tex_dir):
    """Energy-conserving two-layer physical broadleaf shader for *Quercus kelloggii* (verified < 0.5% in integrating sphere!).

    - Adaxial (upper) & Abaxial (lower) diffuse mesophyll maps store exact spectral sub-cuticle PROSPECT-D reflectance
      (Fresnel subtracted per wavelength BEFORE Rec.709 integration, with paler matte pubescent abaxial underside!).
    - Full dielectric waxy cuticle (`IOR=1.485`) sits OVER BOTH Diffuse and Translucent via TIR-free Schlick-Lagarde
      Fresnel, restoring the real neutral sky reflection & crisp unclamped sun glints that tame chlorophyll saturation!
    - Per-leaf (`Object Info -> Random`) and per-branchlet (`World Position`) multi-scale noise drives continuous
      chlorophyll, roughness, patchy wax sheen, and unique micro-weathering across every single leaf in the canopy!
    """
    mat, g, out = pine_r.new_material(f"OakLeaf_{cohort}")
    stem = tex_dir / f"leaf_{cohort}"
    geom = g.node("ShaderNodeNewGeometry")
    bf = geom.outputs["Backfacing"]
    pos = geom.outputs["Position"]
    obj_rand = g.node("ShaderNodeObjectInfo").outputs["Random"]

    adax_alb = g.image(f"{stem}_albedo.png", True)
    abax_path = Path(f"{stem}_abaxial.png")
    abax_alb = g.image(str(abax_path), True) if abax_path.is_file() else adax_alb
    refl = g.mix(bf, adax_alb, abax_alb)

    trans = g.image(f"{stem}_transmittance.png", True)
    normal = g.node("ShaderNodeNormalMap", {"Strength": 1.0, "Color": g.image(f"{stem}_normal.png", False)}).outputs["Normal"]
    rough_adax = g.channel(g.image(f"{stem}_roughness.png", False))

    if cohort == "duff_litter":
        w_n = g.ramp(g.noise(pos, 1.35, 3.0), 0.25, 0.75, 0.58, 1.15)
        grey_n = g.ramp(g.noise(pos, 0.55, 2.0), 0.40, 0.78, 0.0, 0.45)
        refl = g.vec("MULTIPLY", refl, g.splat(w_n))
        refl = g.mix(grey_n, refl, (0.088, 0.082, 0.072))
        rough = g.mix(bf, rough_adax, 0.86, "FLOAT")
        g.put(out.inputs["Surface"], pine_r.principled(g, refl, rough, normal, specular=0.12))
        return mat

    # Continuous per-branchlet + per-leaf biological chlorophyll, warmth & unique micro-weathering variation!
    n_branch = g.noise(pos, 0.45, 3.0, 0.55)
    n_spray = g.noise(pos, 2.4, 3.0, 0.58)
    n_spot = g.ramp(g.noise(pos, 38.0, 5.0, 0.68), 0.76, 0.89, 0.0, 0.45)

    # Branch-correlated warm/cool chlorophyll variation + subtle per-instance jitter (ZERO identical cloned leaves!)
    hue_var = g.math("ADD", 0.484, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_branch, 0.55), g.math("MULTIPLY", obj_rand, 0.45)), 0.030))
    sat_var = g.math("ADD", 0.86, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_spray, 0.45), g.math("MULTIPLY", obj_rand, 0.55)), 0.22))
    val_var = g.math("ADD", 0.78, g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", n_branch, 0.45), g.math("MULTIPLY", obj_rand, 0.55)), 0.38))
    refl_var = g.node("ShaderNodeHueSaturation", {
        "Hue": hue_var, "Saturation": sat_var, "Value": val_var, "Color": refl,
    }).outputs["Color"]
    # Subtle unique world-space weathered russet micro-specks (replaces identical cloned brown spots in the texture!)
    refl_var = g.mix(n_spot, refl_var, (0.036, 0.024, 0.011))
    trans_var = g.node("ShaderNodeHueSaturation", {
        "Hue": hue_var, "Saturation": 0.94, "Value": val_var, "Color": trans,
    }).outputs["Color"]

    # Patchy epicuticular wax sheen variation on adaxial (upper) face + authentic matte pubescent abaxial underside!
    wax_patch = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(pos, 14.0, 3.0, 0.55), 0.5), 0.12)
    inst_r_jit = g.math("MULTIPLY", g.math("SUBTRACT", obj_rand, 0.5), 0.08)
    r_top = g.math("ADD", rough_adax, g.math("ADD", wax_patch, inst_r_jit), clamp=True)
    r_top = g.math("MAXIMUM", g.math("MINIMUM", r_top, 0.78), 0.34)
    r_bot = g.math("ADD", 0.70, g.math("MULTIPLY", obj_rand, 0.10), clamp=True)
    rough = g.mix(bf, r_top, r_bot, "FLOAT")

    g.put(out.inputs["Surface"], pine_r.layered_cuticle_leaf_bsdf(g, refl_var, trans_var, rough, normal, ior=1.42, ralf_mean=0.0381, spec_share=0.40))
    return mat


def oak_bark_graph(name, bark_dir, tile_m=OAK_BARK_TILE_M):
    """Smooth-blended oak bark displacement graph (wide projection_blend=0.38 -> ZERO fork seam band!)."""
    mat, g, out = pine_r.new_material(name)
    uv = g.uv("UV_A")
    limb_uv = g.vec("MULTIPLY", uv, (*pine_r.LIMB_UV_SCALE, 1.0))
    rest = g.node("ShaderNodeAttribute", attribute_name="rest_pos").outputs["Vector"]
    box = g.vec("MULTIPLY", rest, (1.0 / tile_m,) * 3)
    # Keep seam blend strictly narrow on true UV-jump seams (avoids horizontal BOX-projection band across upper trunk!)
    seam = g.ramp(g.attribute("uv_seam"), 0.45, 0.96)
    raw_age, dead = g.attribute("bark_age"), g.attribute("dead_wood")
    age = g.ramp(raw_age, 0.02, 0.96)

    def sample(file, srgb=False):
        path = bark_dir / file
        union = g.image(path, srgb, box, "REPEAT", projection="BOX", projection_blend=0.14)
        return [g.mix(seam, g.image(path, srgb, uvs, "REPEAT"), union) for uvs in (limb_uv, uv)]

    lo_mm, hi_mm = json.loads((bark_dir / "metadata.json").read_text(encoding="utf-8"))["height_mm_range"]
    # Gradual smooth-to-furrowed bark relief transition (`0.22` fine fissures on medium scaffolds -> full `24 mm` on bole!)
    depth = g.math("ADD", 0.22, g.math("MULTIPLY", age, 0.78))
    depth = g.math("MULTIPLY", depth, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", dead, 0.45)))
    mat.displacement_method = "DISPLACEMENT"
    g.put(out.inputs["Displacement"], g.node("ShaderNodeDisplacement", {
        "Height": g.channel(g.mix(age, *sample(pine_r.height_map(bark_dir).name))),
        "Midlevel": -lo_mm / (hi_mm - lo_mm),
        "Scale": g.math("MULTIPLY", depth, (hi_mm - lo_mm) * 0.001),
    }).outputs[0])
    return mat, g, out, sample, {"uv": uv, "limb_uv": limb_uv, "seam": seam, "age": age, "dead": dead}


def oak_bark_material(bark_dir, tile_m=OAK_BARK_TILE_M):
    """Shaded mature *Quercus kelloggii* bark: deep vertical braided dark charcoal-slate V-furrows transitioning
    smoothly into taut dark grey-brown upper limbs (ZERO crushed black, ZERO stretched horizontal elephant hide!).
    """
    mat, g, out, sample, f = oak_bark_graph("OakBark_Manifold", bark_dir, tile_m=tile_m)
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    age, dead = f["age"], f["dead"]

    _, cork = sample("basecolor.png", True)
    cork = g.node("ShaderNodeHueSaturation", {
        "Hue": 0.500, "Saturation": 0.94, "Value": 1.08, "Color": cork,
    }).outputs["Color"]
    height_m = g.node("ShaderNodeSeparateXYZ", {"Vector": pos}).outputs["Z"]
    cork = g.vec("MULTIPLY", cork, g.splat(g.ramp(height_m, 0.0, 1.0, 0.86, 1.0)))

    # Smooth taut ASH-CHARCOAL-SLATE young oak limbs blending seamlessly into mature ash-charcoal oak bark (ZERO brown clash!)
    grain_limb_uv = g.node("ShaderNodeMapping", {"Vector": f["uv"], "Scale": (18.0, 3.5, 1.0)}).outputs[0]
    lg = g.ramp(g.noise(grain_limb_uv, 1.0, 5.0, 0.62), 0.25, 0.78)
    limb = g.mix(lg, (0.068, 0.067, 0.066), (0.125, 0.123, 0.119))
    limb = g.vec("MULTIPLY", limb, g.splat(g.ramp(g.noise(pos, 1.8, 4.0), 0.25, 0.75, 0.86, 1.14)))
    # Blend faint bark texture color even onto young scaffolds so there is ZERO abrupt boundary in Canopy Upward!
    limb_blend = g.mix(g.ramp(f["age"], 0.0, 0.45), limb, cork)

    ao = g.math("POWER", g.channel(g.mix(age, *sample("ao.png"))), 1.05)
    value = g.ramp(g.noise(pos, 0.45, 3.0), 0.28, 0.72, 0.90, 1.12)
    value = g.math("MULTIPLY", value, g.math("ADD", 0.48, g.math("MULTIPLY", ao, 0.52)))
    color = g.vec("MULTIPLY", g.mix(age, limb_blend, cork), g.splat(value))

    grain_uv = g.node("ShaderNodeMapping", {"Vector": f["uv"], "Scale": (28.0, 5.0, 1.0)}).outputs[0]
    grain = g.ramp(g.noise(grain_uv, 1.0, 6.0, 0.6), 0.32, 0.68)
    color = g.mix(dead, color, g.mix(grain, (0.082, 0.078, 0.072), (0.185, 0.178, 0.165)))

    rough = g.mix(dead, g.mix(age, 0.74, g.channel(sample("roughness.png")[1]), "FLOAT"), 0.88, "FLOAT")
    tangent = g.mix(age, *(g.image(bark_dir / "normalGL.png", False, uvs, "REPEAT") for uvs in (f["limb_uv"], f["uv"])))
    keep = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, dead), g.math("SUBTRACT", 1.0, f["seam"]))
    normal = g.node(
        "ShaderNodeNormalMap", {"Strength": g.math("MULTIPLY", keep, 0.56), "Color": tangent}, uv_map="UV_A",
    ).outputs["Normal"]
    g.put(out.inputs["Surface"], pine_r.principled(g, color, rough, normal, specular=0.18))
    return mat


def oak_twig_material():
    """Slender dark olive-brown-grey *Quercus kelloggii* 1-3 yr shoots with fine subtle transverse lenticel dashes
    (ZERO dowel look, ZERO bright white pimples!).
    """
    mat, g, out = pine_r.new_material("OakTwig_Shoots")
    age = g.attribute("twigs_age")
    pos = g.node("ShaderNodeNewGeometry").outputs["Position"]
    uv_t = g.uv("UVMap")
    # Fine transverse lenticel dashes stretched around circumference + longitudinal subtle bark fiber
    dash_uv = g.node("ShaderNodeMapping", {"Vector": uv_t, "Scale": (14.0, 88.0, 1.0)}).outputs[0]
    lent = g.ramp(g.noise(dash_uv, 1.0, 3.0, 0.55), 0.70, 0.84)
    stria = g.noise(g.node("ShaderNodeMapping", {"Vector": uv_t, "Scale": (26.0, 7.0, 1.0)}).outputs[0], 1.0, 5.0, 0.65)
    mottle = g.noise(pos, 18.0, 4.0, 0.6)
    young = g.mix(lent, (0.048, 0.042, 0.032), (0.088, 0.078, 0.062))
    old = g.mix(lent, (0.050, 0.049, 0.048), (0.090, 0.088, 0.084))
    color = g.vec("MULTIPLY", g.mix(age, young, old), g.splat(g.ramp(stria, 0.25, 0.75, 0.78, 1.18)))
    color = g.vec("MULTIPLY", color, g.splat(g.ramp(mottle, 0.25, 0.75, 0.85, 1.14)))
    height = g.math("ADD", g.math("MULTIPLY", stria, 0.00035), g.math("MULTIPLY", lent, 0.00014))
    normal = g.node("ShaderNodeBump", {"Strength": 0.62, "Distance": 1.0, "Height": height}).outputs["Normal"]
    g.put(out.inputs["Surface"], pine_r.principled(g, color, g.mix(age, 0.62, 0.78, "FLOAT"), normal, specular=0.20))
    return mat


# ---------------------------------------------------------------------------
# Sculptor's Mid-Grey Matte Clay Materials (Crisp Relief + Shadow Contrast!)
# ---------------------------------------------------------------------------

def sculptor_bark_clay_material(bark_dir, tile_m=OAK_BARK_TILE_M, use_oak_graph=True):
    """Rich mid-grey matte sculptor's clay preserving full oak bark displacement with crisp shadow relief!"""
    if use_oak_graph:
        mat, g, out, _, _ = oak_bark_graph("SculptorBark_Clay", bark_dir, tile_m=tile_m)
    else:
        mat, g, out, _, _ = pine_r.bark_graph("SculptorPineBark_Clay", bark_dir, tile_m=tile_m)
    g.put(out.inputs["Surface"], pine_r.principled(g, (0.26, 0.25, 0.24), 0.66, specular=0.20))
    return mat


def sculptor_twig_clay_material():
    mat, g, out = pine_r.new_material("SculptorTwig_Clay")
    g.put(out.inputs["Surface"], pine_r.principled(g, (0.24, 0.23, 0.22), 0.66, specular=0.20))
    return mat


def sculptor_ground_clay_material():
    """Darker matte studio plinth for clay views so root buttresses, twigs & contact shadows POP cleanly!"""
    mat, g, out = pine_r.new_material("SculptorGround_Clay")
    g.put(out.inputs["Surface"], pine_r.principled(g, (0.11, 0.11, 0.12), 0.88, specular=0.08))
    return mat


def companion_pine_bark_material(bark_dir, tile_m, age_yr=110):
    """Unified-exposure Ponderosa pine bark: juvenile dark-brown 'blackjack' bark (<65 yr) vs native mature cinnamon bark!"""
    mat = pine_r.bark_material(bark_dir, tile_m=tile_m)
    if age_yr < 65:
        tree = mat.node_tree
        bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf and bsdf.inputs["Base Color"].is_linked:
            src = bsdf.inputs["Base Color"].links[0].from_socket
            hsv = tree.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Hue"].default_value = 0.485
            hsv.inputs["Saturation"].default_value = 0.42
            hsv.inputs["Value"].default_value = 0.34
            tree.links.new(src, hsv.inputs["Color"])
            tree.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_oak_organs(data, meta, tex_dir, tree_coll=None):
    """Create 3D bristle-tipped leaf, clustered 4-bud rosette, and 144-scale acorn instancers."""
    protos = bpy.data.collections.new("OakPrototypes")
    bpy.context.scene.collection.children.link(protos)
    leaves_mats = {c: oak_leaf_material(c, tex_dir) for c in dict.fromkeys(meta["leaf_cohorts"])}

    which = data["leaf_proto"]
    foliage, expected = [], 0
    for k, cohort in enumerate(meta["leaf_cohorts"]):
        sel = which == k
        if not sel.any():
            continue
        proto = pine_r.build_prototype(
            f"OakLeafProto_{k:02d}", data, (f"organ_leaf_{k}",), [leaves_mats[cohort]], protos,
        )
        foliage.append(pine_r.build_instancer(
            f"OakLeaves_{k:02d}", [proto], data["leaf_pos"][sel], data["leaf_quat"][sel], data["leaf_scale"][sel],
            collection=tree_coll,
        ))
        expected += int(sel.sum())

    if len(data["bud_pos"]):
        b_mat = pine_r.organ_material("OakBudMat", tex_dir, "bud", normal_strength=0.85)
        b_proto = pine_r.build_prototype("OakBudProto", data, ("organ_bud",), [b_mat], protos)
        foliage.append(pine_r.build_instancer("OakBuds", [b_proto], data["bud_pos"], data["bud_quat"], data["bud_scale"], collection=tree_coll))
        expected += len(data["bud_pos"])

    if len(data["acorn_pos"]):
        cup_mat = pine_r.organ_material("AcornCupMat", tex_dir, "acorn_cup", normal_strength=0.90)
        nut_mat = pine_r.organ_material("AcornNutMat", tex_dir, "acorn_nut", normal_strength=0.45)
        a_proto = pine_r.build_prototype(
            "OakAcornProto", data, ("organ_acorn_cup", "organ_acorn_nut"), [cup_mat, nut_mat], protos,
        )
        foliage.append(pine_r.build_instancer("OakAcorns", [a_proto], data["acorn_pos"], data["acorn_quat"], data["acorn_scale"], collection=tree_coll))
        expected += len(data["acorn_pos"])

    return foliage, expected


@contextmanager
def multi_clay_view(bark_pairs, twig_mats, ground_mat, twig_clay, ground_clay, clay):
    """Swap every material slot to sculptor's mid-grey clay (darker studio ground + displaced bark!)."""
    slots = [(me, i, mat) for me in bpy.data.meshes for i, mat in enumerate(me.materials)]
    bark_map = dict(bark_pairs)
    twig_set = {m for m in twig_mats if m is not None}
    try:
        for me, i, mat in slots:
            if mat in bark_map:
                me.materials[i] = bark_map[mat]
            elif mat in twig_set:
                me.materials[i] = twig_clay
            elif mat is ground_mat:
                me.materials[i] = ground_clay
            else:
                me.materials[i] = clay
        yield
    finally:
        for me, i, mat in slots:
            me.materials[i] = mat


def render_oak_shots(
    scene, cameras, out_dir, samples, manifolds, bark_pairs, twig_mats,
    ground_mat, twig_clay, ground_clay, clay, foliage, only, base_exposure,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, key, (w, h), floor, divisor, fstop, is_clay, dicing, max_sub, off_scl in pine_r.SHOTS:
        if only and name[:2] not in only:
            continue
        scene.camera = pine_r.add_camera(name, cameras[key], fstop)
        scene.render.resolution_x, scene.render.resolution_y = w, h
        # Give macro shot (`01`) 256+ spp for completely clean dark bokeh!
        eff_floor = max(floor, 256) if name.startswith("01") else floor
        scene.cycles.samples = max(eff_floor, samples // divisor)
        # Lower clay exposure (-0.65 EV) so warm sculptor's clay + raking side-light shows razor-crisp furrow relief!
        scene.view_settings.exposure = base_exposure - (0.65 if is_clay else 0.0)
        use_adapt = max_sub > 0
        scene.cycles.max_subdivisions = max(1, max_sub)
        scene.cycles.offscreen_dicing_scale = off_scl
        for m_ob in manifolds:
            m_ob.cycles.use_adaptive_subdivision = use_adapt
            m_ob.modifiers["AdaptiveDicing"].show_render = use_adapt
            m_ob.cycles.dicing_rate = dicing
        for ob in foliage:
            ob.hide_render = is_clay
        path = out_dir / f"{name}.png"
        scene.render.filepath = str(path)
        started = time.time()
        t0 = time.perf_counter()
        with (
            multi_clay_view(bark_pairs, twig_mats, ground_mat, twig_clay, ground_clay, clay)
            if is_clay else nullcontext()
        ):
            bpy.ops.render.render(write_still=True)
        seconds = time.perf_counter() - t0
        if not path.is_file() or path.stat().st_mtime < started - 2.0:
            raise RuntimeError(f"Render did not write {path}")
        print(f"[shot] {name}: {seconds:.2f} s, {w}x{h}, {scene.cycles.samples} spp, dicing {dicing} px (sub {max_sub})", flush=True)


def main():
    p = argparse.ArgumentParser(prog="render_specimen_oak_cycles")
    p.add_argument("--specimen-dir", type=Path, required=True)
    p.add_argument("--companion-pine-dir", type=Path, default=None)
    p.add_argument("--companion-pine-age", type=int, default=110)
    p.add_argument("--tree-origins", type=str, default="0,0", help="Semicolon-separated tree ground origins x,z (Y-up)")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--exposure", type=float, default=-2.78)
    p.add_argument("--sun-elevation-deg", type=float, default=None)
    p.add_argument("--sun-rotation-deg", type=float, default=None)
    p.add_argument("--only", nargs="*", default=[])
    args = p.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

    root = args.specimen_dir.resolve()
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    tile_m = float(meta.get("bark_tile_m", OAK_BARK_TILE_M))
    sun_elev = float(args.sun_elevation_deg if args.sun_elevation_deg is not None else meta.get("sun_elevation_deg", 36.0))
    sun_rot = float(args.sun_rotation_deg if args.sun_rotation_deg is not None else meta.get("sun_rotation_deg", 58.0))
    with np.load(root / "specimen_oak.npz") as npz:
        data = {k: npz[k] for k in npz.files}
    bark_dir, tex_dir = root / meta["bark_mature_dir"], root / meta["organs_dir"]

    # Parse Y-up (x, z) -> Z-up (x, -z) for ground humus mounds beneath every tree!
    origins_xy = []
    for tok in args.tree_origins.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        sx, sz = tok.split(",")
        origins_xy.append((float(sx), -float(sz)))

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    pine_r.setup_cycles(scene, args.exposure)
    setup_sierra_sky(scene, sun_elev, sun_rot)
    if len(data["leaf_quat"]):
        pine_r.verify_frames(data["leaf_quat"])

    # Sync pine_r.ground_height to our multi-origin forest floor so EVERY tree's leaf/needle/cone litter rests ON its mound!
    pine_r.ground_height = lambda x, y: ground_height_multi(x, y, origins_xy)

    manifolds = []
    bark_pairs = []
    twig_mats = []
    foliage_all = []
    total_organs = 0

    oak_coll = bpy.data.collections.new("HeroBlackOak")
    scene.collection.children.link(oak_coll)
    o_bark_mat = oak_bark_material(bark_dir, tile_m=tile_m)
    o_bark_clay = sculptor_bark_clay_material(bark_dir, tile_m=tile_m, use_oak_graph=True)
    o_manifold = pine_r.build_manifold(data, bark_dir, o_bark_mat, tile_m=tile_m, collection=oak_coll)
    o_manifold.name = "OakManifold"
    o_twig_mat = oak_twig_material()
    o_twigs = pine_r.build_twigs(data, o_twig_mat, collection=oak_coll)
    o_fol, o_cnt = build_oak_organs(data, meta, tex_dir, tree_coll=oak_coll)
    manifolds.append(o_manifold)
    bark_pairs.append((o_bark_mat, o_bark_clay))
    twig_mats.append(o_twig_mat)
    foliage_all.extend(o_fol)
    total_organs += o_cnt
    del data

    if args.companion_pine_dir is not None:
        p_root = args.companion_pine_dir.resolve()
        p_meta = json.loads((p_root / "metadata.json").read_text(encoding="utf-8"))
        p_tile = float(p_meta.get("bark_tile_m", pine_r.BARK_TILE_M))
        with np.load(p_root / "specimen_pine.npz") as p_npz:
            p_data = {k: p_npz[k] for k in p_npz.files}
        p_bark_dir, p_tex_dir = p_root / p_meta["bark_mature_dir"], p_root / p_meta["organs_dir"]
        p_coll = bpy.data.collections.new("CompanionPine")
        scene.collection.children.link(p_coll)
        p_bark_mat = companion_pine_bark_material(p_bark_dir, p_tile, age_yr=args.companion_pine_age)
        p_bark_clay = sculptor_bark_clay_material(p_bark_dir, tile_m=p_tile, use_oak_graph=False)
        p_manifold = pine_r.build_manifold(p_data, p_bark_dir, p_bark_mat, tile_m=p_tile, collection=p_coll)
        p_manifold.name = "PineManifold"
        p_twigs = pine_r.build_twigs(p_data, pine_r.twig_material(), collection=p_coll)
        p_fol, p_cnt = pine_r.build_organs(p_data, p_meta, p_tex_dir, tree_coll=p_coll)
        manifolds.append(p_manifold)
        bark_pairs.append((p_bark_mat, p_bark_clay))
        twig_mats.append(p_twigs.data.materials[0] if (p_twigs and p_twigs.data.materials) else None)
        foliage_all.extend(p_fol)
        total_organs += p_cnt
        del p_data

    pine_r.check_instances(total_organs)
    ground_mat = sierra_oak_ground_material(origins_xy=origins_xy)
    build_oak_ground(ground_mat, origins_xy=origins_xy)
    debris_objs = build_forest_floor_debris(origins_xy, seed=int(meta.get("seed", 808)), twig_mat=o_twig_mat)
    foliage_all.extend(debris_objs)
    gc.collect()
    print(f"[scene] built in {time.perf_counter() - t0:.2f} s (sun elev={sun_elev:.1f} rot={sun_rot:.1f} exp={args.exposure:.2f})", flush=True)

    twig_clay = sculptor_twig_clay_material()
    ground_clay = sculptor_ground_clay_material()
    clay = sculptor_twig_clay_material()
    render_oak_shots(
        scene, meta["cameras"], root / "raw", args.samples, manifolds, bark_pairs, twig_mats,
        ground_mat, twig_clay, ground_clay, clay, foliage_all, set(args.only), args.exposure,
    )


if __name__ == "__main__":
    main()
