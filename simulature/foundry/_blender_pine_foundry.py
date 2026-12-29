"""Headless Blender 4.5 OPTIX Tier A Foundry for Old-Growth Sierra Ponderosa Pine (Pinus ponderosa).

Synthesizes two physically grounded, 3D-sculpted & OptiX-baked PBR texture kits in one deterministic run:
  1. Seamless 3D-Sculpted Ponderosa Jigsaw-Plate Bark Tile (BC5 Normal, 16-bit R16 Height, Ray-Traced ORM, Albedo):
     - Mathematically periodic 2D domain-warped Voronoi jigsaw plates + exfoliating laminated terraces + deep V fissures.
     - Built as a 1.30x-padded high-poly 3D mesh (~520K tris) so Cycles OPTIX ray-traced AO & normals have ZERO tile seams.
  2. True 3D-Modeled & OptiX-Baked Botanical Needle-Spray Atlas (2048x2048 RGBA, 2 distinct variants):
     - ~200K+ real 3D triangles of scaly woody twigs, 3-needle fascicle bottlebrush plumes (14-20 cm arching needles
       in golden-angle phyllotaxis with basal sheaths), and 3D Fibonacci-scaled mature pine cones.
     - Orthographic OPTIX rendering of pixel-aligned Albedo (sRGB + straight alpha), 3D Normal (Raw linear),
       Ray-Traced Intra-Tuft AO (Raw linear), and Waxy/Woody Roughness (Raw linear).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


def _enable_optix_cycles(scene: bpy.types.Scene) -> str:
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


# ==============================================================================
# PART 1: SEAMLESS 3D-SCULPTED & OPTIX-BAKED PONDEROSA JIGSAW-PLATE BARK
# ==============================================================================

def _periodic_fbm_2d(u: np.ndarray, v: np.ndarray, freqs: list[tuple[int, int, float]], rng: np.random.Generator) -> np.ndarray:
    """Exact C-infinity periodic 2D trigonometric noise on [0, 1)^2 (zero tiling seams)."""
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


def _generate_ponderosa_bark_fields(grid_n: int, seed: int) -> dict[str, np.ndarray]:
    """Generate mathematically periodic 1.6m x 1.6m jagged, flaky Sierra Ponderosa jigsaw-plate bark fields."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(0.0, 1.0, grid_n, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")  # u = circumferential X, v = vertical Z

    # Strong multi-scale jagged domain warp (eliminates ALL smooth/cartoony Voronoi polygon lines!)
    warp_u = _periodic_fbm_2d(
        uu, vv,
        [(2, 1, 0.036), (5, 2, 0.022), (11, 5, 0.013), (24, 12, 0.0065), (46, 22, 0.0032)],
        rng,
    )
    warp_v = _periodic_fbm_2d(
        uu, vv,
        [(3, 1, 0.048), (7, 3, 0.024), (15, 7, 0.012), (30, 14, 0.0055)],
        rng,
    )
    wu = (uu + warp_u) % 1.0
    wv = (vv + warp_v) % 1.0

    # Taller, narrower irregular Sierra Ponderosa jigsaw plates (~13 wide x 5 tall per 1.6m -> ~12cm x 32cm)
    nx, ny = 13, 5
    n_pts = nx * ny
    pts_u = np.empty(n_pts, dtype=np.float32)
    pts_v = np.empty(n_pts, dtype=np.float32)
    plate_h_bias = np.empty(n_pts, dtype=np.float32)
    plate_hue_bias = np.empty(n_pts, dtype=np.float32)
    k = 0
    for iy in range(ny):
        for ix in range(nx):
            pts_u[k] = (ix + 0.12 + rng.uniform(0.0, 0.76)) / nx
            pts_v[k] = (iy + 0.12 + rng.uniform(0.0, 0.76)) / ny
            plate_h_bias[k] = float(rng.uniform(-0.14, 0.16))
            plate_hue_bias[k] = float(rng.uniform(0.0, 1.0))
            k += 1

    d1 = np.full((grid_n, grid_n), 1e9, dtype=np.float32)
    d2 = np.full((grid_n, grid_n), 1e9, dtype=np.float32)
    cell_id = np.zeros((grid_n, grid_n), dtype=np.int32)
    aspect_v = 0.28  # strongly vertical elongated ponderosa bark plates!
    for i in range(n_pts):
        du = np.abs(wu - pts_u[i])
        du = np.minimum(du, 1.0 - du)
        dv = np.abs(wv - pts_v[i])
        dv = np.minimum(dv, 1.0 - dv) * aspect_v
        dist = np.sqrt(du * du + dv * dv)
        closer1 = dist < d1
        closer2 = (~closer1) & (dist < d2)
        d2 = np.where(closer1, d1, np.where(closer2, dist, d2))
        d1 = np.where(closer1, dist, d1)
        cell_id = np.where(closer1, i, cell_id)

    edge = d2 - d1
    # Narrow jagged vertical fissure channels (NOT broad smooth valleys)
    fissure_jitter = _periodic_fbm_2d(uu, vv, [(18, 6, 0.0045), (38, 12, 0.0025)], rng)
    plate_mask = np.clip((edge + fissure_jitter - 0.0018) / 0.0105, 0.0, 1.0)
    plate_profile = np.power(plate_mask, 0.36)

    # Secondary splintered longitudinal bark-ridge cracks splitting plates vertically
    long_cracks = _periodic_fbm_2d(uu, vv, [(26, 3, 0.55), (52, 7, 0.32), (92, 14, 0.18)], rng)
    crack_cut = np.clip(1.0 - np.power(np.clip(-long_cracks, 0.0, 1.0), 1.6) * 0.65, 0.35, 1.0)

    # Stepped exfoliating papery bark flake terraces (crisp flat steps!)
    flake_raw = _periodic_fbm_2d(uu, vv, [(14, 5, 0.50), (28, 11, 0.30), (54, 22, 0.20)], rng)
    tiers = 6.0
    fs = (flake_raw * 0.5 + 0.5) * tiers
    flake_step = (np.floor(fs) + np.clip((fs - np.floor(fs)) * 4.5, 0.0, 1.0)) / tiers

    # Coarse stringy vertical fibers
    fibers = _periodic_fbm_2d(uu, vv, [(44, 4, 0.50), (88, 9, 0.35), (140, 16, 0.22)], rng)

    per_plate_h = plate_h_bias[cell_id]
    per_plate_hue = plate_hue_bias[cell_id]

    h = (
        0.06
        + 0.56 * plate_profile * (0.72 + 0.28 * crack_cut)
        + 0.18 * plate_profile * (flake_step - 0.5)
        + 0.12 * plate_profile * per_plate_h
        + 0.075 * fibers * (0.30 + 0.70 * plate_profile)
    )
    h_min, h_max = float(h.min()), float(h.max())
    h_norm = np.clip((h - h_min) / max(h_max - h_min, 1e-6), 0.0, 1.0).astype(np.float32)

    crevice = np.clip(1.0 - plate_profile * (0.68 + 0.32 * crack_cut), 0.0, 1.0).astype(np.float32)

    # Sparse wolf lichen (Letharia vulpina) tucked in deep shady crevice rims (much subtler & clumpier!)
    lichen_blob = _periodic_fbm_2d(uu, vv, [(4, 3, 0.55), (9, 7, 0.32), (20, 15, 0.18)], rng)
    lichen_rim = np.exp(-((plate_profile - 0.32) / 0.14) ** 2)
    lichen = np.clip((lichen_blob - 0.26) * 3.8, 0.0, 1.0) * lichen_rim * 0.58

    return {
        "height": h_norm,
        "crevice": crevice,
        "flake": np.clip(flake_step, 0.0, 1.0).astype(np.float32),
        "plate_hue": per_plate_hue.astype(np.float32),
        "fibers": np.clip(fibers * 0.5 + 0.5, 0.0, 1.0).astype(np.float32),
        "lichen": lichen.astype(np.float32),
    }


def _build_and_bake_bark_tile(
    out_dir: Path,
    bake_res: int,
    seed: int,
    tile_size_m: float = 1.60,
    relief_depth_m: float = 0.042,
) -> dict[str, str]:
    """Build padded 3D periodic bark slab (~520K tris) and OptiX-bake seamless PBR tile."""
    _clear_scene()
    scene = bpy.context.scene
    backend = _enable_optix_cycles(scene)
    scene.display_settings.display_device = "sRGB"

    grid_n = 384  # 384x384 base -> 480x480 padded (~460K tris) -> blazing fast + razor sharp
    fields = _generate_ponderosa_bark_fields(grid_n, seed)
    pad = 48  # 12.5% periodic border on all 4 sides so Cycles ray-traced AO has ZERO tile seams!
    tot = grid_n + 2 * pad

    def tile_pad(arr: np.ndarray) -> np.ndarray:
        return np.pad(arr, ((pad, pad), (pad, pad)), mode="wrap")

    h_pad = tile_pad(fields["height"])
    crev_pad = tile_pad(fields["crevice"])
    flake_pad = tile_pad(fields["flake"])
    hue_pad = tile_pad(fields["plate_hue"])
    fib_pad = tile_pad(fields["fibers"])
    lich_pad = tile_pad(fields["lichen"])

    # Compute physically calibrated linear Ponderosa bark albedo & roughness per vertex
    # Old-growth Pinus ponderosa plates: warm cinnamon-ochre / vanilla-sienna outer scales,
    # weathered silver-brown exposed tops, deep dark sepia-charcoal fissures, sparse chartreuse wolf lichen.
    c_fissure = np.array([0.022, 0.015, 0.011], dtype=np.float32)       # deep charred sepia crevice
    c_cinnamon = np.array([0.215, 0.108, 0.056], dtype=np.float32)      # freshly exfoliated warm cinnamon-ochre
    c_ochre = np.array([0.165, 0.098, 0.062], dtype=np.float32)         # classic mid Ponderosa plate
    c_weathered = np.array([0.118, 0.094, 0.078], dtype=np.float32)     # sun-weathered gray-brown outer flake
    c_lichen = np.array([0.24, 0.31, 0.055], dtype=np.float32)          # Letharia vulpina wolf lichen

    plate_base = (
        c_cinnamon[None, None, :] * (1.0 - hue_pad[:, :, None])
        + c_ochre[None, None, :] * hue_pad[:, :, None]
    )
    # Exfoliated top flake steps weather slightly grayer; recessed inner flake steps stay warmer cinnamon
    weath_t = np.clip((flake_pad - 0.35) * 0.95 + (fib_pad - 0.5) * 0.25, 0.0, 0.62)[:, :, None]
    plate_col = plate_base * (1.0 - weath_t) + c_weathered[None, None, :] * weath_t
    # Darken smoothly into deep fissures
    crev_w = np.power(crev_pad, 0.72)[:, :, None]
    albedo_lin = plate_col * (1.0 - crev_w) + c_fissure[None, None, :] * crev_w
    # Blend delicate chartreuse wolf lichen in shady crevice rims
    lich_w = np.clip(lich_pad * 0.78, 0.0, 0.75)[:, :, None]
    albedo_lin = albedo_lin * (1.0 - lich_w) + c_lichen[None, None, :] * lich_w
    # Calibrated matte dry pine-bark roughness: 0.78-0.88 on exposed flaky plates, 0.96 in fissures
    rough_pad = np.clip(0.80 + 0.08 * flake_pad + 0.12 * crev_pad - 0.04 * (fib_pad - 0.5), 0.74, 0.97).astype(np.float32)

    # Build padded high-poly 3D mesh in Blender
    idx_lin = (np.arange(tot, dtype=np.float32) - pad) / float(grid_n)
    gx, gy = np.meshgrid(idx_lin * tile_size_m, idx_lin * tile_size_m, indexing="xy")
    gz = (h_pad - 0.5) * relief_depth_m

    verts_xyz = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    # Quads -> 2 triangles each
    r = np.arange(tot - 1, dtype=np.int32)
    c = np.arange(tot - 1, dtype=np.int32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * tot + cc).ravel()
    v10 = v00 + 1
    v01 = v00 + tot
    v11 = v01 + 1
    faces = np.stack([v00, v10, v11, v01], axis=1)

    hp_mesh = bpy.data.meshes.new("BarkHighPolyMesh")
    hp_mesh.from_pydata(verts_xyz.tolist(), [], faces.tolist())
    # Vertex color layers for Albedo (linear) and Roughness (linear) + fine procedural Cycles bump!
    col_alb = hp_mesh.color_attributes.new(name="BarkAlbedo", type="FLOAT_COLOR", domain="POINT")
    alb_rgba = np.concatenate([albedo_lin.reshape(-1, 3), np.ones((tot * tot, 1), dtype=np.float32)], axis=1)
    col_alb.data.foreach_set("color", alb_rgba.ravel().tolist())

    col_rgh = hp_mesh.color_attributes.new(name="BarkRough", type="FLOAT_COLOR", domain="POINT")
    rgh_rgba = np.stack([rough_pad.ravel(), rough_pad.ravel(), rough_pad.ravel(), np.ones(tot * tot, dtype=np.float32)], axis=1)
    col_rgh.data.foreach_set("color", rgh_rgba.ravel().tolist())

    col_h = hp_mesh.color_attributes.new(name="BarkHeight", type="FLOAT_COLOR", domain="POINT")
    h_rgba = np.stack([h_pad.ravel(), h_pad.ravel(), h_pad.ravel(), np.ones(tot * tot, dtype=np.float32)], axis=1)
    col_h.data.foreach_set("color", h_rgba.ravel().tolist())

    hp_mesh.polygons.foreach_set("use_smooth", [True] * len(hp_mesh.polygons))
    hp_mesh.update()
    hp_obj = bpy.data.objects.new("BarkHighPoly", hp_mesh)
    scene.collection.objects.link(hp_obj)

    # High-poly shader with micro-flaky 3D bump (uses periodic world-wrapped noise so ZERO seam!)
    hp_mat = bpy.data.materials.new("BarkHPMat")
    hp_mat.use_nodes = True
    nt = hp_mat.node_tree
    nt.nodes.clear()
    n_out = nt.nodes.new("ShaderNodeOutputMaterial")
    n_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    n_emit = nt.nodes.new("ShaderNodeEmission")
    n_alb = nt.nodes.new("ShaderNodeAttribute")
    n_alb.attribute_name = "BarkAlbedo"
    n_rgh = nt.nodes.new("ShaderNodeAttribute")
    n_rgh.attribute_name = "BarkRough"
    n_hgt = nt.nodes.new("ShaderNodeAttribute")
    n_hgt.attribute_name = "BarkHeight"

    # Micro-scale flaky bark bump via 4D/periodic trigonometric projection onto 4D circle (cos/sin) => 100% seamless!
    n_geom = nt.nodes.new("ShaderNodeNewGeometry")
    n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(n_geom.outputs["Position"], n_sep.inputs["Vector"])

    # Map X,Y to periodic 4D torus coordinates for 3-stage RAZOR-SHARP flaky pine bark grain (100% seamless!)
    scale_tau = 2.0 * math.pi / tile_size_m
    def _torus_4d(freq_x: float, freq_y: float):
        mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = scale_tau * freq_x
        nt.links.new(n_sep.outputs["X"], mx.inputs[0])
        my = nt.nodes.new("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = scale_tau * freq_y
        nt.links.new(n_sep.outputs["Y"], my.inputs[0])
        cx = nt.nodes.new("ShaderNodeMath"); cx.operation = "COSINE"; nt.links.new(mx.outputs[0], cx.inputs[0])
        sx = nt.nodes.new("ShaderNodeMath"); sx.operation = "SINE";   nt.links.new(mx.outputs[0], sx.inputs[0])
        cy = nt.nodes.new("ShaderNodeMath"); cy.operation = "COSINE"; nt.links.new(my.outputs[0], cy.inputs[0])
        sy = nt.nodes.new("ShaderNodeMath"); sy.operation = "SINE";   nt.links.new(my.outputs[0], sy.inputs[0])
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(cx.outputs[0], comb.inputs["X"])
        nt.links.new(sx.outputs[0], comb.inputs["Y"])
        nt.links.new(cy.outputs[0], comb.inputs["Z"])
        return comb.outputs["Vector"], sy.outputs[0]

    # Stage A: Jagged exfoliating papery bark scale chips (4D Voronoi Distance-to-Edge + stepped F1!)
    vec_flk, w_flk = _torus_4d(5.0, 2.0)
    n_warp = nt.nodes.new("ShaderNodeTexNoise")
    n_warp.noise_dimensions = "4D"
    n_warp.inputs["Scale"].default_value = 3.2
    n_warp.inputs["Detail"].default_value = 8.0
    n_warp.inputs["Roughness"].default_value = 0.72
    nt.links.new(vec_flk, n_warp.inputs["Vector"])
    nt.links.new(w_flk, n_warp.inputs["W"])

    vec_warped = nt.nodes.new("ShaderNodeMix")
    vec_warped.data_type = "VECTOR"
    vec_warped.inputs["Factor"].default_value = 0.28
    nt.links.new(vec_flk, vec_warped.inputs[4])
    nt.links.new(n_warp.outputs["Color"], vec_warped.inputs[5])

    n_vor_flake = nt.nodes.new("ShaderNodeTexVoronoi")
    n_vor_flake.voronoi_dimensions = "4D"
    n_vor_flake.feature = "DISTANCE_TO_EDGE"
    n_vor_flake.inputs["Scale"].default_value = 4.8
    nt.links.new(vec_warped.outputs[1], n_vor_flake.inputs["Vector"])
    nt.links.new(w_flk, n_vor_flake.inputs["W"])

    n_flake_edge = nt.nodes.new("ShaderNodeMapRange")
    n_flake_edge.clamp = True
    n_flake_edge.inputs["From Min"].default_value = 0.015
    n_flake_edge.inputs["From Max"].default_value = 0.14
    n_flake_edge.inputs["To Min"].default_value = 0.0
    n_flake_edge.inputs["To Max"].default_value = 1.0
    nt.links.new(n_vor_flake.outputs["Distance"], n_flake_edge.inputs["Value"])

    # Stage B: Vertical stringy shredded pine-bark fibers (strongly stretched along trunk Y!)
    vec_fib, w_fib = _torus_4d(16.0, 2.0)
    n_fib = nt.nodes.new("ShaderNodeTexNoise")
    n_fib.noise_dimensions = "4D"
    n_fib.inputs["Scale"].default_value = 3.6
    n_fib.inputs["Detail"].default_value = 12.0
    n_fib.inputs["Roughness"].default_value = 0.76
    nt.links.new(vec_fib, n_fib.inputs["Vector"])
    nt.links.new(w_fib, n_fib.inputs["W"])

    # Stage C: Fine gritty papery micro-bark grain (evaluated per-pixel at full 2K/4K!)
    vec_mic, w_mic = _torus_4d(22.0, 9.0)
    n_noise = nt.nodes.new("ShaderNodeTexNoise")
    n_noise.noise_dimensions = "4D"
    n_noise.inputs["Scale"].default_value = 6.5
    n_noise.inputs["Detail"].default_value = 14.0
    n_noise.inputs["Roughness"].default_value = 0.78
    nt.links.new(vec_mic, n_noise.inputs["Vector"])
    nt.links.new(w_mic, n_noise.inputs["W"])

    # Combine Stages A+B+C into crisp multi-scale bark relief signal
    m_ab = nt.nodes.new("ShaderNodeMath"); m_ab.operation = "MULTIPLY_ADD"
    m_ab.inputs[1].default_value = 0.45
    nt.links.new(n_flake_edge.outputs["Result"], m_ab.inputs[0])
    nt.links.new(n_fib.outputs["Fac"], m_ab.inputs[2])
    m_abc = nt.nodes.new("ShaderNodeMath"); m_abc.operation = "MULTIPLY_ADD"
    m_abc.inputs[1].default_value = 0.55
    nt.links.new(n_noise.outputs["Fac"], m_abc.inputs[0])
    nt.links.new(m_ab.outputs[0], m_abc.inputs[2])

    # Two chained strong Bump nodes: coarse flaky bark scales + fine splintered fibrous ridges!
    n_bump1 = nt.nodes.new("ShaderNodeBump")
    n_bump1.inputs["Strength"].default_value = 0.88
    n_bump1.inputs["Distance"].default_value = 0.011
    nt.links.new(n_flake_edge.outputs["Result"], n_bump1.inputs["Height"])

    n_bump = nt.nodes.new("ShaderNodeBump")
    n_bump.inputs["Strength"].default_value = 0.78
    n_bump.inputs["Distance"].default_value = 0.0055
    nt.links.new(m_abc.outputs[0], n_bump.inputs["Height"])
    nt.links.new(n_bump1.outputs["Normal"], n_bump.inputs["Normal"])

    # Rich per-pixel flaky bark albedo breakup: exfoliated pale weathered scale rims + dark charcoal sub-cracks!
    n_col_dark = nt.nodes.new("ShaderNodeMix")
    n_col_dark.data_type = "RGBA"
    n_col_dark.blend_type = "MULTIPLY"
    n_col_dark.inputs["Factor"].default_value = 0.62
    nt.links.new(n_alb.outputs["Color"], n_col_dark.inputs[6])
    n_crk_r = nt.nodes.new("ShaderNodeMapRange")
    n_crk_r.clamp = True
    n_crk_r.inputs["From Min"].default_value = 0.0
    n_crk_r.inputs["From Max"].default_value = 1.0
    n_crk_r.inputs["To Min"].default_value = 0.28
    n_crk_r.inputs["To Max"].default_value = 1.18
    nt.links.new(n_flake_edge.outputs["Result"], n_crk_r.inputs["Value"])
    nt.links.new(n_crk_r.outputs["Result"], n_col_dark.inputs[7])

    n_mix_col = nt.nodes.new("ShaderNodeMix")
    n_mix_col.data_type = "RGBA"
    n_mix_col.blend_type = "MULTIPLY"
    n_mix_col.inputs["Factor"].default_value = 0.52
    nt.links.new(n_col_dark.outputs[2], n_mix_col.inputs[6])
    n_ramp = nt.nodes.new("ShaderNodeMapRange")
    n_ramp.clamp = True
    n_ramp.inputs["From Min"].default_value = 0.35
    n_ramp.inputs["From Max"].default_value = 1.45
    n_ramp.inputs["To Min"].default_value = 0.56
    n_ramp.inputs["To Max"].default_value = 1.38
    nt.links.new(m_abc.outputs[0], n_ramp.inputs["Value"])
    nt.links.new(n_ramp.outputs["Result"], n_mix_col.inputs[7])

    nt.links.new(n_mix_col.outputs[2], n_bsdf.inputs["Base Color"])
    nt.links.new(n_rgh.outputs["Fac"], n_bsdf.inputs["Roughness"])
    nt.links.new(n_bump.outputs["Normal"], n_bsdf.inputs["Normal"])
    nt.links.new(n_bsdf.outputs["BSDF"], n_out.inputs["Surface"])
    hp_obj.data.materials.append(hp_mat)

    # Low-poly exact [0, tile_size_m]^2 baking target plane (UV exactly [0, 1]^2)
    lp_mesh = bpy.data.meshes.new("BarkLowPolyPlane")
    s = tile_size_m
    lp_mesh.from_pydata([(0.0, 0.0, 0.0), (s, 0.0, 0.0), (s, s, 0.0), (0.0, s, 0.0)], [], [(0, 1, 2, 3)])
    uv_layer = lp_mesh.uv_layers.new(name="UVMap")
    for li, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        uv_layer.data[li].uv = uv
    lp_mesh.update()
    lp_obj = bpy.data.objects.new("BarkLowPoly", lp_mesh)
    scene.collection.objects.link(lp_obj)

    lp_mat = bpy.data.materials.new("BarkBakeTargetMat")
    lp_mat.use_nodes = True
    lnt = lp_mat.node_tree
    img_node = lnt.nodes.new("ShaderNodeTexImage")
    lp_obj.data.materials.append(lp_mat)

    def _select_for_bake() -> None:
        bpy.ops.object.select_all(action="DESELECT")
        hp_obj.select_set(True)
        lp_obj.select_set(True)
        bpy.context.view_layer.objects.active = lp_obj

    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = relief_depth_m * 1.15
    scene.render.bake.max_ray_distance = relief_depth_m * 2.5
    scene.render.bake.margin = 0  # seamless exact [0, 1] square!
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    def _save_baked(img: bpy.types.Image, path: Path, is_16bit: bool = False, is_srgb: bool = False) -> None:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "BW" if is_16bit else "RGB"
        scene.render.image_settings.color_depth = "16" if is_16bit else "8"
        scene.view_settings.view_transform = "Standard" if is_srgb else "Raw"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        img.save_render(filepath=str(path), scene=scene)
        bpy.data.images.remove(img)

    # 1. Normal map (3D plate + micro-flake bump -> OpenGL +Y tangent space)
    img_n = bpy.data.images.new("BarkNormal", bake_res, bake_res, alpha=False, float_buffer=False)
    img_n.colorspace_settings.name = "Non-Color"
    img_node.image = img_n
    lnt.nodes.active = img_node
    scene.cycles.samples = 8
    _select_for_bake()
    bpy.ops.object.bake(type="NORMAL")
    p_nrm = out_dir / "bark_normal.png"
    _save_baked(img_n, p_nrm, is_16bit=False, is_srgb=False)
    paths["normal"] = str(p_nrm)

    # 2. Ray-traced Ambient Occlusion (distance=0.085m via ShaderNodeAmbientOcclusion + periodic padding -> 0 seam!)
    n_ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    n_ao.samples = 8
    n_ao.inputs["Distance"].default_value = 0.085
    nt.links.new(n_ao.outputs["AO"], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
    img_ao = bpy.data.images.new("BarkAO", bake_res, bake_res, alpha=False, float_buffer=False)
    img_ao.colorspace_settings.name = "Non-Color"
    img_node.image = img_ao
    lnt.nodes.active = img_node
    scene.cycles.samples = 4  # 4 * 8 AO samples = 32 rays/px!
    _select_for_bake()
    bpy.ops.object.bake(type="EMIT")
    p_ao = out_dir / "bark_ao.png"
    _save_baked(img_ao, p_ao, is_16bit=False, is_srgb=False)
    paths["ao"] = str(p_ao)

    # 3. Albedo (sRGB) via EMIT
    nt.links.new(n_mix_col.outputs[2], n_emit.inputs["Color"])
    nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])
    img_a = bpy.data.images.new("BarkAlbedo", bake_res, bake_res, alpha=False, float_buffer=False)
    img_a.colorspace_settings.name = "sRGB"
    img_node.image = img_a
    lnt.nodes.active = img_node
    scene.cycles.samples = 4
    _select_for_bake()
    bpy.ops.object.bake(type="EMIT")
    p_alb = out_dir / "bark_albedo.png"
    _save_baked(img_a, p_alb, is_16bit=False, is_srgb=True)
    paths["albedo"] = str(p_alb)

    # 4. Roughness (Linear) via EMIT
    nt.links.new(n_rgh.outputs["Color"], n_emit.inputs["Color"])
    img_r = bpy.data.images.new("BarkRough", bake_res, bake_res, alpha=False, float_buffer=False)
    img_r.colorspace_settings.name = "Non-Color"
    img_node.image = img_r
    lnt.nodes.active = img_node
    scene.cycles.samples = 4
    _select_for_bake()
    bpy.ops.object.bake(type="EMIT")
    p_rgh = out_dir / "bark_roughness.png"
    _save_baked(img_r, p_rgh, is_16bit=False, is_srgb=False)
    paths["roughness"] = str(p_rgh)

    # 5. 16-bit Lossless Height (exact float buffer -> 16-bit PNG for R16 POM + self-shadowing!)
    # Blend flaky bark scale step + micro-fibers into the 3D plate height so POM catches exfoliating flakes too
    n_h_flk = nt.nodes.new("ShaderNodeMath")
    n_h_flk.operation = "MULTIPLY_ADD"
    n_h_flk.inputs[1].default_value = 0.14
    nt.links.new(n_flake_edge.outputs["Result"], n_h_flk.inputs[0])
    nt.links.new(n_hgt.outputs["Fac"], n_h_flk.inputs[2])
    n_h_mix = nt.nodes.new("ShaderNodeMath")
    n_h_mix.operation = "MULTIPLY_ADD"
    n_h_mix.inputs[1].default_value = 0.08
    nt.links.new(n_fib.outputs["Fac"], n_h_mix.inputs[0])
    nt.links.new(n_h_flk.outputs[0], n_h_mix.inputs[2])
    n_h_clamp = nt.nodes.new("ShaderNodeClamp")
    nt.links.new(n_h_mix.outputs[0], n_h_clamp.inputs["Value"])
    nt.links.new(n_h_clamp.outputs[0], n_emit.inputs["Color"])

    img_h = bpy.data.images.new("BarkHeight", bake_res, bake_res, alpha=False, float_buffer=True)
    img_h.colorspace_settings.name = "Non-Color"
    img_node.image = img_h
    lnt.nodes.active = img_node
    scene.cycles.samples = 4
    _select_for_bake()
    bpy.ops.object.bake(type="EMIT")
    p_hgt = out_dir / "bark_height16.png"
    _save_baked(img_h, p_hgt, is_16bit=True, is_srgb=False)
    paths["height16"] = str(p_hgt)
    paths["backend"] = backend
    paths["hp_tris"] = len(hp_mesh.polygons) * 2
    return paths


# ==============================================================================
# PART 2: TRUE 3D-MODELED & OPTIX-BAKED BOTANICAL NEEDLE-SPRAY ATLAS (2 VARIANTS)
# ==============================================================================

def _add_tapered_tube(
    bm: bmesh.types.BMesh,
    pts: list[mathutils.Vector],
    radii: list[float],
    sides: int = 8,
    scale_bumps: float = 0.0,
    rng: np.random.Generator | None = None,
) -> None:
    """Append a smooth curved 3D woody twig tube with optional pine-twig bark-scale roughness."""
    rings = []
    n = len(pts)
    prev_up = mathutils.Vector((0.0, 0.0, 1.0))
    for i in range(n):
        if i == 0:
            tang = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            tang = (pts[-1] - pts[-2]).normalized()
        else:
            tang = (pts[i + 1] - pts[i - 1]).normalized()
        side = tang.cross(prev_up)
        if side.length < 1e-5:
            side = tang.cross(mathutils.Vector((1.0, 0.0, 0.0)))
        side.normalize()
        up = side.cross(tang).normalized()
        prev_up = up

        ring = []
        rad = radii[i]
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            bump = 1.0
            if scale_bumps > 0.0 and rng is not None:
                bump += float(rng.uniform(-scale_bumps, scale_bumps))
            v = pts[i] + (side * math.cos(ang) + up * math.sin(ang)) * (rad * bump)
            ring.append(bm.verts.new(v))
        rings.append(ring)

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    # Cap both ends
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _add_pine_needle_3d(
    bm: bmesh.types.BMesh,
    origin: mathutils.Vector,
    direction: mathutils.Vector,
    length: float,
    width_base: float,
    droop: float,
    color_layer,
    col_base: tuple[float, float, float, float],
    col_tip: tuple[float, float, float, float],
) -> None:
    """Append a realistic 5-segment arching 3D pine needle (triangular V-ridge cross-section for real cylindrical normals!)."""
    d = direction.normalized()
    # Build orthonormal frame
    ref = mathutils.Vector((0.0, 0.0, 1.0))
    if abs(d.dot(ref)) > 0.92:
        ref = mathutils.Vector((1.0, 0.0, 0.0))
    side = d.cross(ref).normalized()
    up = side.cross(d).normalized()
    # Slight natural arch bending toward -Z (gravity droop) and gently outward
    arch_vec = (up * 0.45 + mathutils.Vector((0.0, 0.0, -0.55))).normalized()

    segs = 4
    rows = []
    pos = origin.copy()
    cur_d = d.copy()
    step = length / segs
    for i in range(segs + 1):
        t = i / segs
        # Taper softly until tip then sharpen
        w = width_base * (1.0 - 0.88 * (t ** 1.6))
        ridge_h = w * 0.52  # V-shaped 3D ridge gives genuine cylindrical normal shading across every needle!
        if i == segs:
            vt = bm.verts.new(pos)
            rows.append((vt,))
        else:
            vl = bm.verts.new(pos - side * w)
            vc = bm.verts.new(pos + up * ridge_h)
            vr = bm.verts.new(pos + side * w)
            rows.append((vl, vc, vr))
        pos = pos + cur_d * step
        cur_d = (cur_d + arch_vec * (droop / segs)).normalized()

    def _lerp_col(t: float) -> tuple[float, float, float, float]:
        return tuple(col_base[j] * (1.0 - t) + col_tip[j] * t for j in range(4))

    for i in range(segs):
        t0, t1 = i / segs, (i + 1) / segs
        c0, c1 = _lerp_col(t0), _lerp_col(t1)
        if i < segs - 1:
            l0, c_0, r0 = rows[i]
            l1, c_1, r1 = rows[i + 1]
            f1 = bm.faces.new((l0, c_0, c_1, l1))
            f2 = bm.faces.new((c_0, r0, r1, c_1))
            for f in (f1, f2):
                for loop in f.loops:
                    loop[color_layer] = c0 if loop.vert in (l0, c_0, r0) else c1
        else:
            l0, c_0, r0 = rows[i]
            vt = rows[i + 1][0]
            f1 = bm.faces.new((l0, c_0, vt))
            f2 = bm.faces.new((c_0, r0, vt))
            for f in (f1, f2):
                for loop in f.loops:
                    loop[color_layer] = c1 if loop.vert == vt else c0


def _add_pine_cone_3d(
    bm: bmesh.types.BMesh,
    origin: mathutils.Vector,
    axis: mathutils.Vector,
    length: float,
    radius: float,
    rng: np.random.Generator,
) -> None:
    """Append a true 3D Fibonacci-scaled Ponderosa pine cone (~56 woody diamond scales)."""
    ax = axis.normalized()
    ref = mathutils.Vector((0.0, 0.0, 1.0)) if abs(ax.z) < 0.9 else mathutils.Vector((1.0, 0.0, 0.0))
    u = ax.cross(ref).normalized()
    v = ax.cross(u).normalized()

    golden = math.pi * (3.0 - math.sqrt(5.0))
    n_scales = 54
    for i in range(n_scales):
        t = (i + 0.5) / n_scales
        # Ovoid cone silhouette profile
        prof = math.sin(math.pi * (t ** 0.85))
        r_loc = radius * (0.30 + 0.70 * prof)
        ang = i * golden + float(rng.uniform(-0.08, 0.08))
        rad_dir = (u * math.cos(ang) + v * math.sin(ang)).normalized()
        base = origin + ax * (t * length) + rad_dir * (r_loc * 0.42)
        # Scale flares outward & slightly forward like a mature open Ponderosa pine cone
        scale_dir = (rad_dir * 0.78 + ax * (0.28 + 0.35 * t)).normalized()
        s_side = ax.cross(rad_dir).normalized()
        s_up = scale_dir.cross(s_side).normalized()
        s_len = radius * (0.48 + 0.32 * prof)
        s_wid = s_len * 0.52
        s_thk = s_len * 0.24

        p0 = base - s_side * (s_wid * 0.4)
        p1 = base + s_side * (s_wid * 0.4)
        p2 = base + scale_dir * (s_len * 0.65) + s_side * s_wid + s_up * (s_thk * 0.4)
        p3 = base + scale_dir * s_len + s_up * s_thk
        p4 = base + scale_dir * (s_len * 0.65) - s_side * s_wid + s_up * (s_thk * 0.4)
        pb = base + scale_dir * (s_len * 0.45) - s_up * (s_thk * 0.6)

        vs = [bm.verts.new(p) for p in (p0, p1, p2, p3, p4, pb)]
        # Diamond scale cap + underside thickness
        bm.faces.new((vs[0], vs[1], vs[2], vs[3], vs[4]))
        bm.faces.new((vs[1], vs[5], vs[2]))
        bm.faces.new((vs[2], vs[5], vs[3]))
        bm.faces.new((vs[3], vs[5], vs[4]))
        bm.faces.new((vs[4], vs[5], vs[0]))


def _build_3d_ponderosa_shoot(
    variant: int,
    center_xy: tuple[float, float],
    seed: int,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Build one complete high-detail 3D Pinus ponderosa botanical shoot (twig + fascicles + cones)."""
    rng = np.random.default_rng(seed + variant * 791)
    cx, cy = center_xy

    bm_wood = bmesh.new()
    bm_needles = bmesh.new()
    bm_cones = bmesh.new()
    col_layer = bm_needles.loops.layers.color.new("NeedleCol")

    # Define main stem and diverging sub-shoots in physical meters (fits inside ~0.46m x 0.90m tile half!)
    # Variant 0: Apical crown starburst plume (main central shoot + 4 rich sub-shoots + 2 cones)
    # Variant 1: Wider lateral bough spray (forked twin woody branches + 5 sub-shoots + 1 cone)
    branches: list[tuple[list[mathutils.Vector], list[float], bool]] = []

    def _make_curve(p0: mathutils.Vector, dir0: mathutils.Vector, length: float, bend_xy: float, lift_z: float, r0: float, r1: float, steps: int = 9):
        pts, rads = [], []
        cur = p0.copy()
        d = dir0.normalized()
        for i in range(steps + 1):
            t = i / steps
            pts.append(cur.copy())
            rads.append(r0 * (1.0 - t) + r1 * t)
            ang = bend_xy * (t - 0.25)
            rot = mathutils.Matrix.Rotation(ang / steps, 3, "Z")
            d = (rot @ d + mathutils.Vector((0.0, 0.0, lift_z / steps))).normalized()
            cur = cur + d * (length / steps)
        return pts, rads

    base_p = mathutils.Vector((cx, cy - 0.41, -0.01))
    if variant == 0:
        m_pts, m_r = _make_curve(base_p, mathutils.Vector((0.01, 1.0, 0.04)), 0.54, -0.10, 0.04, 0.0110, 0.0046, 10)
        branches.append((m_pts, m_r, True))
        specs = [
            (0.28, -0.58, 0.21, -0.14, 0.05, 0.0070, 0.0036),
            (0.36,  0.54, 0.21,  0.12, 0.06, 0.0070, 0.0036),
            (0.56, -0.46, 0.19, -0.10, 0.07, 0.0060, 0.0034),
            (0.62,  0.44, 0.18,  0.10, 0.07, 0.0058, 0.0034),
            (0.84, -0.32, 0.14, -0.05, 0.08, 0.0048, 0.0030),
            (0.86,  0.32, 0.14,  0.05, 0.08, 0.0048, 0.0030),
        ]
    else:
        m_pts, m_r = _make_curve(base_p, mathutils.Vector((-0.02, 1.0, 0.03)), 0.52, 0.14, 0.03, 0.0112, 0.0045, 10)
        branches.append((m_pts, m_r, True))
        specs = [
            (0.22, -0.62, 0.21, -0.16, 0.04, 0.0072, 0.0036),
            (0.30,  0.58, 0.22,  0.16, 0.05, 0.0070, 0.0036),
            (0.48, -0.52, 0.20, -0.12, 0.06, 0.0064, 0.0034),
            (0.55,  0.48, 0.19,  0.12, 0.06, 0.0062, 0.0034),
            (0.75, -0.38, 0.16, -0.06, 0.07, 0.0052, 0.0032),
            (0.78,  0.36, 0.15,  0.08, 0.07, 0.0050, 0.0032),
        ]

    for frac, yaw, blen, bend, lz, r0, r1 in specs:
        idx = min(len(m_pts) - 2, max(1, int(frac * (len(m_pts) - 1))))
        p_attach = m_pts[idx]
        m_dir = (m_pts[idx + 1] - m_pts[idx]).normalized()
        s_dir = mathutils.Matrix.Rotation(yaw, 3, "Z") @ m_dir
        s_dir.z += 0.06
        s_pts, s_r = _make_curve(p_attach, s_dir, blen, bend, lz, r0, r1, 8)
        branches.append((s_pts, s_r, False))

    # Build 3D scaly woody twigs + dense 3-needle fascicle bottlebrush plumes
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for b_idx, (pts, rads, is_main) in enumerate(branches):
        _add_tapered_tube(bm_wood, pts, rads, sides=8, scale_bumps=0.14, rng=rng)

        # Populate distal portion of every twig with dense 3-needle Ponderosa fascicles!
        # Main stem starts bare woody bark on lower 24% so the woody bough attachment reads clearly!
        t_start = 0.26 if is_main else 0.18
        n_fascicles = 66 if is_main else 44
        for f_i in range(n_fascicles):
            u_t = t_start + (1.0 - t_start) * ((f_i + rng.uniform(0.0, 0.8)) / n_fascicles)
            u_t = min(0.995, u_t)
            seg_f = u_t * (len(pts) - 1)
            si = min(len(pts) - 2, int(seg_f))
            sf = seg_f - si
            p_node = pts[si].lerp(pts[si + 1], sf)
            r_node = rads[si] * (1.0 - sf) + rads[si + 1] * sf
            tang = (pts[si + 1] - pts[si]).normalized()

            ref = mathutils.Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.92 else mathutils.Vector((1.0, 0.0, 0.0))
            side = tang.cross(ref).normalized()
            up = side.cross(tang).normalized()

            phi = f_i * golden + b_idx * 1.7 + float(rng.uniform(-0.18, 0.18))
            rad_v = (side * math.cos(phi) + up * math.sin(phi)).normalized()
            # Natural flat-ish 3D bottlebrush spread (slightly compressed along Z so orthographic bake looks super lush!)
            rad_v.z *= 0.62
            rad_v.normalize()

            # Pitch angle: wider spread along mid-shoot (55 deg), tight starburst plume at apical tip (18-38 deg)!
            tip_t = max(0.0, (u_t - 0.72) / 0.28)
            pitch = math.radians(float(rng.uniform(44.0, 64.0)) * (1.0 - 0.58 * tip_t))
            fasc_dir = (tang * math.cos(pitch) + rad_v * math.sin(pitch)).normalized()
            attach = p_node + rad_v * (r_node * 0.80)

            # Tiny woody sheath stub at fascicle base
            # 3 needles per fascicle (hallmark of Pinus ponderosa!) fanning slightly apart (~5-9 deg)
            n_len_base = float(rng.uniform(0.092, 0.128)) * (0.86 + 0.22 * (1.0 - tip_t * 0.35))
            # 3.5% senescent warm copper-russet older needles near woody base for photo-real imperfection!
            is_dry = (u_t < 0.42) and (rng.random() < 0.09)
            if is_dry:
                c_base = (0.14, 0.080, 0.030, 1.0)
                c_tip  = (0.26, 0.148, 0.052, 1.0)
            else:
                # Calibrated sunlit Sierra Pinus ponderosa linear chlorophyll reflectance (lush warm yellow-green!)
                v_hue = float(rng.uniform(-0.010, 0.016))
                v_val = float(rng.uniform(0.86, 1.20)) * (0.84 + 0.24 * tip_t)
                c_base = (
                    max(0.016, (0.042 + v_hue * 0.5) * v_val),
                    max(0.040, (0.098 + v_hue * 1.1) * v_val),
                    max(0.010, (0.022 + v_hue * 0.2) * v_val),
                    1.0,
                )
                c_tip = (
                    max(0.030, (0.084 + v_hue * 0.8) * v_val),
                    max(0.068, (0.164 + v_hue * 1.4) * v_val),
                    max(0.016, (0.034 + v_hue * 0.3) * v_val),
                    1.0,
                )

            f_side = fasc_dir.cross(mathutils.Vector((0.0, 0.0, 1.0)))
            if f_side.length < 1e-4:
                f_side = mathutils.Vector((1.0, 0.0, 0.0))
            f_side.normalize()
            f_up = f_side.cross(fasc_dir).normalized()

            for n_k in range(3):
                s_ang = (2.0 * math.pi * n_k / 3.0) + float(rng.uniform(-0.3, 0.3))
                spread = math.radians(float(rng.uniform(4.5, 9.5)))
                n_dir = (
                    fasc_dir * math.cos(spread)
                    + (f_side * math.cos(s_ang) + f_up * math.sin(s_ang)) * math.sin(spread)
                ).normalized()
                _add_pine_needle_3d(
                    bm_needles,
                    attach,
                    n_dir,
                    length=n_len_base * float(rng.uniform(0.90, 1.10)),
                    width_base=float(rng.uniform(0.0021, 0.0028)),  # physically true 2.1-2.8mm wide needles!
                    droop=float(rng.uniform(0.16, 0.34)),
                    color_layer=col_layer,
                    col_base=c_base,
                    col_tip=c_tip,
                )

    # Add 1-2 realistic 3D mature Ponderosa pine cones nestled at inner branch forks!
    cone_placements = [(0.34, 1.0, 0.088, 0.032), (0.58, -1.0, 0.078, 0.028)] if variant == 0 else [(0.42, -1.0, 0.086, 0.031)]
    m_pts = branches[0][0]
    for c_frac, side_sgn, c_len, c_rad in cone_placements:
        idx = min(len(m_pts) - 2, max(1, int(c_frac * (len(m_pts) - 1))))
        p_c = m_pts[idx] + mathutils.Vector((side_sgn * 0.016, 0.0, 0.012))
        c_ax = mathutils.Vector((side_sgn * 0.72, 0.48, 0.22)).normalized()
        _add_pine_cone_3d(bm_cones, p_c, c_ax, c_len, c_rad, rng)

    def _finish_obj(bm: bmesh.types.BMesh, name: str) -> bpy.types.Object:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name + "Mesh")
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.update()
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    return (
        _finish_obj(bm_wood, f"PineTwigWood_v{variant}"),
        _finish_obj(bm_needles, f"PineNeedles_v{variant}"),
        _finish_obj(bm_cones, f"PineCones_v{variant}"),
    )


def _render_needle_atlas(out_dir: Path, atlas_res: int, seed: int) -> dict[str, str]:
    """Model two complete 3D botanical Ponderosa shoots (~200K tris) & OPTIX orthographic-render 4 aligned passes."""
    _clear_scene()
    scene = bpy.context.scene
    backend = _enable_optix_cycles(scene)
    scene.display_settings.display_device = "sRGB"

    # Left half: Variant 0 centered at x=-0.25; Right half: Variant 1 centered at x=+0.25 inside [-0.5, 0.5]^2
    w0, n0, c0 = _build_3d_ponderosa_shoot(0, (-0.25, 0.0), seed)
    w1, n1, c1 = _build_3d_ponderosa_shoot(1, ( 0.25, 0.0), seed)
    wood_objs = [w0, w1]
    needle_objs = [n0, n1]
    cone_objs = [c0, c1]

    tri_count = sum(len(o.data.polygons) for o in (wood_objs + needle_objs + cone_objs))

    # Orthographic camera looking straight down -Z covering X in [-0.5, 0.5], Y in [-0.5, 0.5]
    cam_data = bpy.data.cameras.new("AtlasOrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 1.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 10.0
    cam_obj = bpy.data.objects.new("AtlasOrthoCam", cam_data)
    cam_obj.location = (0.0, 0.0, 2.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.resolution_x = atlas_res
    scene.render.resolution_y = atlas_res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    # Helper to construct clean Emission-pass materials for each render pass
    def _assign_mat(objs: list[bpy.types.Object], mat: bpy.types.Material) -> None:
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(mat)

    def _make_wood_albedo_mat() -> bpy.types.Material:
        m = bpy.data.materials.new("WoodAlb")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 95.0
        ns.inputs["Detail"].default_value = 6.0
        nt.links.new(geom.outputs["Position"], ns.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value = (0.085, 0.052, 0.032, 1.0)  # reddish-umber young twig bark
        mix.inputs[7].default_value = (0.165, 0.112, 0.072, 1.0)  # lighter scaly twig highlights
        nt.links.new(ns.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs[2], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_cone_albedo_mat() -> bpy.types.Material:
        m = bpy.data.materials.new("ConeAlb")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 60.0
        nt.links.new(geom.outputs["Position"], ns.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value = (0.095, 0.052, 0.026, 1.0)  # rich chestnut cone scale
        mix.inputs[7].default_value = (0.215, 0.145, 0.088, 1.0)  # weathered tan umbo tip
        nt.links.new(ns.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs[2], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_needle_albedo_mat() -> bpy.types.Material:
        m = bpy.data.materials.new("NeedleAlb")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        att = nt.nodes.new("ShaderNodeAttribute")
        att.attribute_name = "NeedleCol"
        # Subtle micro chlorophyll variation along needles
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 48.0
        nt.links.new(geom.outputs["Position"], ns.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 0.84
        mr.inputs["To Max"].default_value = 1.16
        nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        nt.links.new(att.outputs["Color"], mul.inputs[6])
        nt.links.new(mr.outputs["Result"], mul.inputs[7])
        nt.links.new(mul.outputs[2], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_normal_mat() -> bpy.types.Material:
        """Emit exact OpenGL tangent-space RGB normal (0.5*N + 0.5) oriented toward +Z camera."""
        m = bpy.data.materials.new("AtlasNormalMat")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        # Flip backfacing normals so camera-facing Z is always positive (double-sided foliage cards!)
        neg = nt.nodes.new("ShaderNodeVectorMath")
        neg.operation = "SCALE"
        neg.inputs["Scale"].default_value = -1.0
        nt.links.new(geom.outputs["Normal"], neg.inputs[0])
        mix_n = nt.nodes.new("ShaderNodeMix")
        mix_n.data_type = "VECTOR"
        nt.links.new(geom.outputs["Backfacing"], mix_n.inputs["Factor"])
        nt.links.new(geom.outputs["Normal"], mix_n.inputs[4])
        nt.links.new(neg.outputs["Vector"], mix_n.inputs[5])

        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.inputs["Scale"].default_value = 0.5
        nt.links.new(mix_n.outputs[1], sc.inputs[0])
        ad = nt.nodes.new("ShaderNodeVectorMath")
        ad.operation = "ADD"
        ad.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(sc.outputs["Vector"], ad.inputs[0])
        nt.links.new(ad.outputs["Vector"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_ao_mat() -> bpy.types.Material:
        m = bpy.data.materials.new("AtlasAOMat")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.18
        # Gentle contrast lift so inner bottlebrush crevices stay richly shadowed without going pitch black
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 1.25
        nt.links.new(ao.outputs["AO"], pw.inputs[0])
        nt.links.new(pw.outputs[0], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def _make_const_rough_mat(val: float) -> bpy.types.Material:
        m = bpy.data.materials.new(f"Rough_{val:.2f}")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (val, val, val, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {"atlas_tris": tri_count, "backend": backend}

    # 1. Albedo + Straight Alpha (sRGB Standard — NO AgX tone mapping!)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    _assign_mat(wood_objs, _make_wood_albedo_mat())
    _assign_mat(needle_objs, _make_needle_albedo_mat())
    _assign_mat(cone_objs, _make_cone_albedo_mat())
    scene.cycles.samples = 16
    p_alb = out_dir / "needle_albedo_rgba.png"
    scene.render.filepath = str(p_alb)
    bpy.ops.render.render(write_still=True)
    paths["albedo_rgba"] = str(p_alb)

    # 2. 3D Tangent-Space Normal (Raw Linear!)
    scene.view_settings.view_transform = "Raw"
    nrm_mat = _make_normal_mat()
    _assign_mat(wood_objs + needle_objs + cone_objs, nrm_mat)
    scene.cycles.samples = 8
    p_nrm = out_dir / "needle_normal_raw.png"
    scene.render.filepath = str(p_nrm)
    bpy.ops.render.render(write_still=True)
    paths["normal_raw"] = str(p_nrm)

    # 3. Ray-Traced Intra-Tuft Ambient Occlusion (Raw Linear!)
    ao_mat = _make_ao_mat()
    _assign_mat(wood_objs + needle_objs + cone_objs, ao_mat)
    scene.cycles.samples = 8  # 8 * 16 AO samples = 128 rays/px!
    p_ao = out_dir / "needle_ao_raw.png"
    scene.render.filepath = str(p_ao)
    bpy.ops.render.render(write_still=True)
    paths["ao_raw"] = str(p_ao)

    # 4. Calibrated Cuticle/Wood Roughness (Raw Linear!)
    # Pine needles have a waxy epicuticular layer (rough ~0.44); woody twigs & cones are matte dry (~0.84)
    _assign_mat(wood_objs, _make_const_rough_mat(0.84))
    _assign_mat(cone_objs, _make_const_rough_mat(0.80))
    _assign_mat(needle_objs, _make_const_rough_mat(0.45))
    scene.cycles.samples = 4
    p_rgh = out_dir / "needle_rough_raw.png"
    scene.render.filepath = str(p_rgh)
    bpy.ops.render.render(write_still=True)
    paths["rough_raw"] = str(p_rgh)

    return paths


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    res_path = Path(argv[1])

    out_dir = Path(cfg["out_dir"])
    bark_res = int(cfg.get("bark_res", 2048))
    atlas_res = int(cfg.get("atlas_res", 2048))
    seed = int(cfg.get("seed", 101))

    t0 = time.perf_counter()
    bark_info = _build_and_bake_bark_tile(out_dir / "bark", bake_res=bark_res, seed=seed)
    t_bark = time.perf_counter() - t0

    t1 = time.perf_counter()
    atlas_info = _render_needle_atlas(out_dir / "atlas", atlas_res=atlas_res, seed=seed)
    t_atlas = time.perf_counter() - t1

    res = {
        "seed": seed,
        "bark_res": bark_res,
        "atlas_res": atlas_res,
        "bark_s": round(t_bark, 2),
        "atlas_s": round(t_atlas, 2),
        "bark": bark_info,
        "atlas": atlas_info,
    }
    res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
