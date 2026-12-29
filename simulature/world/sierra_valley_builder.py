"""Simulature v2 Gate 2 — Coupled Multi-Physics Sierra Valley World Builder.

Assembles the solved 256 m x 256 m Sierra Nevada granite creek canyon + 2,048 m x 2,048 m glaciated
Sierra granite mountain horizon (`SierraWorldState`) with all pure-code Tier A materials, botanical
atlases, OpenVDB hero trunk/roots, 3D foreground ferns, 3D fuzzy moss/oxalis micro-tufts, flowing
snowmelt creek + advected non-shadowing whitewater foam, and gravity-deposited surface micro-litter.
"""
from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from simulature.foundry.botanical_synth import synthesize_sierra_botanical_suite
from simulature.foundry.creekbank_patch import (
    _build_creek_shrub_mesh,
    _build_deadwood_branch_mesh,
    _build_fallen_pinecone_mesh,
    _build_fern_rosette_mesh,
    _build_sedge_tussock_mesh,
    _build_tumbled_cobble_mesh,
    _compute_root_heave_offset,
    _place_weathered_rock_mesh,
    _quat_align_to_normal,
    _quat_from_euler_yxz,
    _rot_mat_from_quat_xyzw,
)
from simulature.foundry.gltf_pack import (
    MeshAsset,
    MeshInstance,
    PBRMaterialSpec,
    count_open_boundary_edges,
    load_glb_kit,
    write_glb,
)
from simulature.foundry.material_synth import (
    pack_to_pbr_spec,
    synthesize_sierra_material_suite,
)
from simulature.foundry.micro_kit import (
    build_3d_moss_oxalis_tuft_mesh,
    build_bracket_fungi_mesh,
    build_distant_ridge_conifer_mesh,
    build_fallen_windthrow_trunk_mesh,
    build_hero_3d_creek_dogwood_mesh,
    build_hero_3d_sedge_tussock_mesh,
    build_hero_3d_sword_fern_mesh,
    build_peeled_bark_slab_mesh,
    build_splintered_stump_mesh,
)
from simulature.foundry.pine_sculpt import (
    _build_old_growth_ponderosa_geometry,
    _build_tree_ground_fusion_vcol,
    _make_bark_detail_normal_png,
    build_dead_conifer_snag_geometry,
    build_gnarled_alpine_pine_geometry,
    build_sierra_fir_geometry,
    build_vdb_trunk_and_crown_pine,
)
from simulature.sim.sierra_world_solver import (
    SierraWorldState,
    valley_creek_center_x,
    valley_creek_water_y,
)


@dataclass
class SierraValleyBuildResult:
    meshes: list[MeshAsset]
    materials: list[PBRMaterialSpec]
    instances: list[MeshInstance]
    glb_path: Path
    metrics: dict[str, Any]


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_bracket_fungi_pbr(name: str = "SierraConk_ShelfFungi") -> PBRMaterialSpec:
    """Pure-code concentric banded Sierra red-belted conk (*Fomitopsis*) PBR texture (mahogany -> russet -> ivory lip)."""
    R = 256
    vv, uu = np.meshgrid(np.linspace(0.0, 1.0, R, dtype=np.float32), np.linspace(0.0, 1.0, R, dtype=np.float32), indexing="ij")
    ring = 0.5 + 0.5 * np.sin(vv * 32.0 + 0.8 * np.sin(uu * 14.0))
    # Concentric biological banding: dark umber base -> glossy russet belt -> creamy pale outer growing margin!
    c_base = np.array([0.10, 0.055, 0.035], dtype=np.float32)
    c_belt = np.array([0.32, 0.115, 0.048], dtype=np.float32)
    c_rim = np.array([0.62, 0.54, 0.42], dtype=np.float32)
    t_belt = np.clip((vv - 0.35) / 0.35, 0.0, 1.0)
    t_rim = np.clip((vv - 0.78) / 0.18, 0.0, 1.0)
    lin = c_base[None, None] * (1.0 - t_belt[..., None]) + c_belt[None, None] * t_belt[..., None]
    lin = lin * (0.84 + 0.28 * ring[..., None])
    lin = lin * (1.0 - t_rim[..., None]) + c_rim[None, None] * t_rim[..., None]
    srgb = np.clip(np.power(np.clip(lin, 1e-6, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)

    gy = np.cos(vv * 32.0 + 0.8 * np.sin(uu * 14.0)) * 0.42
    gx = 0.12 * np.cos(uu * 14.0) * np.cos(vv * 32.0)
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm = np.stack([((-gx / nl) * 0.5 + 0.5) * 255.0, ((gy / nl) * 0.5 + 0.5) * 255.0, ((nz / nl) * 0.5 + 0.5) * 255.0], axis=2).astype(np.uint8)
    rgh = np.clip((0.74 - 0.18 * t_belt + 0.14 * t_rim) * 255.0, 90, 240).astype(np.uint8)
    ao = np.clip((0.78 + 0.22 * ring) * 255.0, 120, 255).astype(np.uint8)
    orm = np.stack([ao, rgh, np.zeros_like(ao)], axis=2)
    return PBRMaterialSpec(
        name=name,
        base_color_png=_png_bytes(Image.fromarray(srgb, mode="RGB")),
        normal_png=_png_bytes(Image.fromarray(nrm, mode="RGB")),
        orm_png=_png_bytes(Image.fromarray(orm, mode="RGB")),
        normal_scale=1.15,
        ao_strength=0.88,
    )


def _make_laminar_creek_normal_png(size: int = 512, seed: int = 444) -> bytes:
    """Firefly-free flow-aligned Sierra snowmelt creek normal map: silky mirror reflection lenses + smooth
    medium-scale current swells (drops harsh high-freq spikes that cause 1-pixel solar firefly noise!)."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    tau = 2.0 * math.pi
    h = np.zeros((size, size), dtype=np.float32)
    # Silky broad calm-pool mirror lenses + gentle current ripples (crisp dark-mirror tree/sky reflection + ZERO fireflies!)
    for fx, fy, amp in [(2, 1, 0.56), (4, 2, 0.28), (7, 4, 0.12), (11, 6, 0.04)]:
        for _ in range(4):
            kx = int(rng.integers(-fx, fx + 1)) or fx
            ky = int(rng.integers(-fy, fy + 1)) or fy
            ph = float(rng.uniform(0.0, tau))
            h += np.float32(amp * 0.25) * np.cos(tau * (kx * uu + ky * vv) + ph).astype(np.float32)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.72
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.72
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([
        np.clip((nx / nl * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny / nl * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz / nl * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=2).astype(np.uint8)
    return _png_bytes(Image.fromarray(rgb, mode="RGB"))


def _make_waxy_blade_pbr(name: str = "SierraSedge_3DBlades") -> PBRMaterialSpec:
    """Pure-code waxy parallel-veined 3D woodland sedge/grass blade PBR (modulated per-blade by COLOR_0!)."""
    R = 256
    vv, uu = np.meshgrid(np.linspace(0.0, 1.0, R, dtype=np.float32), np.linspace(0.0, 1.0, R, dtype=np.float32), indexing="ij")
    ribs = np.sin(uu * 14.0 * math.pi)
    keel = 1.0 - 2.0 * np.abs(uu - 0.5)
    # Neutral bright leaf base so per-blade COLOR_0 drives exact natural woodland green/olive/straw variety!
    alb_val = np.clip(0.56 + 0.14 * ribs * 0.35 + 0.08 * keel - 0.14 * vv, 0.25, 0.85)
    alb_rgb = np.stack([alb_val * 0.94, alb_val * 1.0, alb_val * 0.88], axis=2)
    alb_u8 = np.clip(np.power(alb_rgb, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    gx = 0.28 * np.cos(uu * 14.0 * math.pi)
    gy = np.zeros_like(gx)
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm_u8 = np.stack([((-gx / nl) * 0.5 + 0.5) * 255.0, ((gy / nl) * 0.5 + 0.5) * 255.0, ((nz / nl) * 0.5 + 0.5) * 255.0], axis=2).astype(np.uint8)
    # Waxy natural leaf cuticle (rough 0.34..0.46) catches crisp sky/sun specular glints along curved blades!
    rgh_u8 = np.clip((0.36 + 0.08 * (1.0 - keel) + 0.06 * vv) * 255.0, 75, 160).astype(np.uint8)
    ao_u8 = np.clip((0.78 + 0.22 * (1.0 - vv)) * 255.0, 160, 255).astype(np.uint8)
    orm_u8 = np.stack([ao_u8, rgh_u8, np.zeros_like(ao_u8)], axis=2)
    return PBRMaterialSpec(
        name=name,
        base_color_png=_png_bytes(Image.fromarray(alb_u8, mode="RGB")),
        normal_png=_png_bytes(Image.fromarray(nrm_u8, mode="RGB")),
        orm_png=_png_bytes(Image.fromarray(orm_u8, mode="RGB")),
        normal_scale=1.10, ao_strength=0.80, double_sided=True,
        cybr_surface={"thinTranslucency": 0.42},
    )


def _make_waxy_dogwood_leaf_pbr(name: str = "SierraCreek_3DShrubLeaves") -> PBRMaterialSpec:
    """Pure-code sculpted single ovate-acuminate waxy *Cornus sericea* leaf PBR (MASK alpha + glossy cuticle!)."""
    R = 512
    vv, uu = np.meshgrid(np.linspace(0.0, 1.0, R, dtype=np.float32), np.linspace(0.0, 1.0, R, dtype=np.float32), indexing="ij")
    # vv=0 tip, vv=1 petiole base; uu=0.5 midrib
    dx = (uu - 0.5) * 2.0
    # Sculpted ovate-acuminate leaf outline with subtle organic wavy margin
    t_len = 1.0 - vv  # 0 at base -> 1 at tip
    half_w = np.sin(np.pi * np.power(np.clip(t_len, 0.0, 1.0), 0.78)) * (1.0 - 0.22 * (t_len ** 3))
    wave = 1.0 + 0.04 * np.sin(t_len * 28.0)
    dist_e = np.abs(dx) / np.maximum(half_w * wave * 0.92, 1e-4)
    alpha = np.clip((1.04 - dist_e) / 0.08, 0.0, 1.0) * np.clip((t_len - 0.02) / 0.04, 0.0, 1.0) * np.clip((0.99 - t_len) / 0.03, 0.0, 1.0)
    # Signature arcuate dogwood lateral veins curving gracefully toward leaf tip!
    midrib = np.exp(-((dx / 0.032) ** 2))
    arc_ph = (t_len * 5.2 - np.power(np.abs(dx) + 0.02, 1.35) * 2.6) * math.pi
    veins = np.power(np.clip(np.cos(arc_ph), 0.0, 1.0), 10.0) * np.clip(1.0 - dist_e, 0.0, 1.0)
    # Subtle dappled chlorophyll mottle + pale crisp veins (base luminance modulated by per-leaf COLOR_0!)
    mottle = 0.5 + 0.5 * np.sin(uu * 19.0 + vv * 13.0) * np.cos(uu * 11.0 - vv * 23.0)
    base_l = np.clip(0.50 + 0.14 * mottle + 0.14 * midrib + 0.10 * veins, 0.20, 0.88)
    rgb_lin = np.stack([base_l * 0.90, base_l * 1.02, base_l * 0.84], axis=2)
    alb_srgb = np.clip(np.power(rgb_lin, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    alp_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    rgba = np.concatenate([alb_srgb, alp_u8[:, :, None]], axis=2)

    h_leaf = 0.35 * midrib + 0.22 * veins + 0.18 * (1.0 - np.clip(dist_e, 0.0, 1.0)) ** 0.5
    gx = (np.roll(h_leaf, -1, axis=1) - np.roll(h_leaf, 1, axis=1)) * 12.0
    gy = (np.roll(h_leaf, -1, axis=0) - np.roll(h_leaf, 1, axis=0)) * 12.0
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm_u8 = np.stack([((-gx / nl) * 0.5 + 0.5) * 255.0, ((gy / nl) * 0.5 + 0.5) * 255.0, ((nz / nl) * 0.5 + 0.5) * 255.0], axis=2).astype(np.uint8)
    # Glossy natural broadleaf cuticle (roughness ~0.28..0.38 -> real outdoor sunlit leaf specular sparkle!)
    rgh_u8 = np.clip((0.28 + 0.12 * midrib + 0.08 * veins + 0.06 * mottle) * 255.0, 62, 130).astype(np.uint8)
    ao_u8 = np.clip((0.84 + 0.16 * (1.0 - midrib * 0.5)) * 255.0, 175, 255).astype(np.uint8)
    orm_u8 = np.stack([ao_u8, rgh_u8, np.zeros_like(ao_u8)], axis=2)
    return PBRMaterialSpec(
        name=name,
        base_color_png=_png_bytes(Image.fromarray(rgba, mode="RGBA")),
        normal_png=_png_bytes(Image.fromarray(nrm_u8, mode="RGB")),
        orm_png=_png_bytes(Image.fromarray(orm_u8, mode="RGB")),
        normal_scale=1.18, ao_strength=0.82,
        alpha_mode="MASK", alpha_cutoff=0.42, double_sided=True,
        cybr_surface={"thinTranslucency": 0.48},
    )


def _build_boulder_wake_foam_mesh(
    state: SierraWorldState,
    foam_mat_idx: int,
) -> MeshAsset | None:
    """Delicate lacy physical `MASK` (Ada OMM — ZERO BLEND confetti!) whitewater aeration ribbons hugging
    ONLY the upstream impact lip & trailing V-wake of foreground creek boulders in rushing snowmelt water!"""
    ps, ns, uvs, idxs = [], [], [], []
    v_off = 0
    for bl in state.boulders:
        if not bool(bl.get("is_creek")):
            continue
        bx, bz = float(bl["x"]), float(bl["z"])
        if abs(bx) > 9.5 or abs(bz) > 8.0:
            continue
        rad = float(bl.get("rad", 0.85))
        # Build a curved lacy trailing horseshoe/V-wake hugging upstream bow (-Z) wrapping downstream (+Z)!
        # Water flows from -Z -> +Z!
        n_u, n_v = 9, 14
        verts, v_uvs = [], []
        for iv in range(n_v):
            tv = iv / float(n_v - 1)  # 0 = upstream bow impact -> 1 = trailing wake tail (+Z)
            z_loc = bz - rad * 0.62 + tv * (rad * 2.15)
            xc_z = float(valley_creek_center_x(z_loc))
            wy_z = float(valley_creek_water_y(z_loc))
            # Horseshoe widens slightly around boulder flank then pinches into trailing current thread!
            half_w = rad * (0.48 + 0.52 * math.sin(math.pi * min(1.0, tv * 1.15))) * (1.0 - 0.35 * (tv ** 2))
            for iu in range(n_u):
                tu = iu / float(n_u - 1)  # 0..1 across wake
                u_s = tu * 2.0 - 1.0
                x_loc = bx + u_s * half_w
                # Gently drift wake tail toward creek centerline
                x_loc = x_loc * (1.0 - 0.16 * tv) + xc_z * (0.16 * tv)
                # Slightly raised frothy meniscus crest at upstream bow impact (+9mm) tapering smoothly down to +3mm!
                crest = 0.0085 * math.exp(-((tv - 0.15) / 0.28) ** 2) * (1.0 - 0.45 * abs(u_s))
                verts.append([x_loc, wy_z + 0.0035 + crest, z_loc])
                v_uvs.append([tu * 1.15, tv * 1.65])
        vp = np.asarray(verts, dtype=np.float32)
        tris = []
        for iv in range(n_v - 1):
            for iu in range(n_u - 1):
                a = iv * n_u + iu
                tris.extend([a, a + n_u, a + n_u + 1, a, a + n_u + 1, a + 1])
        ti = np.asarray(tris, dtype=np.uint32)
        nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(vp), 1))
        ps.append(vp); ns.append(nrm); uvs.append(np.asarray(v_uvs, dtype=np.float32)); idxs.append(ti + np.uint32(v_off))
        v_off += len(vp)
    if not ps:
        return None
    return MeshAsset(
        "SierraCreek_BoulderWakeFoam",
        np.concatenate(ps), np.concatenate(ns), np.concatenate(uvs), np.concatenate(idxs),
        material_index=foam_mat_idx,
    )


def _build_3d_needle_twig_clump_mesh(variant: int, material_index: int, seed: int = 101) -> MeshAsset:
    """Watertight 3D forest-floor fallen twig & curved pine-needle/bark litter micro-cluster (breaks smooth terrain in macro!)."""
    rng = np.random.default_rng(seed + variant * 173 + 91)
    verts_list, nrms_list, uvs_list, idx_list = [], [], [], []
    v_off = 0
    # 7 overlapping crooked miniature 3D wood twigs & curled bark slivers resting organically at 1..5 cm height!
    for ti in range(7):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        cx = float(rng.uniform(-0.18, 0.18))
        cz = float(rng.uniform(-0.18, 0.18))
        length = float(rng.uniform(0.14, 0.34))
        rad = float(rng.uniform(0.0045, 0.011))
        arch = float(rng.uniform(0.008, 0.028))
        dx, dz = math.cos(ang), math.sin(ang)
        px, pz = -dz, dx
        n_seg, sides = 5, 5
        pts = []
        for s in range(n_seg):
            t = s / (n_seg - 1)
            kink = 0.025 * math.sin(math.pi * t * 1.6 + ti)
            pts.append(np.array([
                cx + dx * (t - 0.5) * length + px * kink,
                rad * 0.8 + arch * math.sin(math.pi * t),
                cz + dz * (t - 0.5) * length + pz * kink,
            ], dtype=np.float64))
        # Build closed watertight tapered miniature tube
        ring_v = []
        ring_u = []
        for s in range(n_seg):
            t = s / (n_seg - 1)
            r_loc = rad * (1.0 - 0.55 * abs(t - 0.35))
            tang = pts[min(s + 1, n_seg - 1)] - pts[max(s - 1, 0)]
            tang /= max(float(np.linalg.norm(tang)), 1e-6)
            u_ax = np.cross(tang, np.array([0.0, 1.0, 0.0]))
            if float(np.linalg.norm(u_ax)) < 1e-4:
                u_ax = np.array([1.0, 0.0, 0.0])
            u_ax /= float(np.linalg.norm(u_ax))
            v_ax = np.cross(tang, u_ax)
            for j in range(sides):
                a = 2.0 * math.pi * j / sides
                ring_v.append(pts[s] + (u_ax * math.cos(a) + v_ax * math.sin(a)) * r_loc)
                ring_u.append([j / sides, t * 1.5])
        c0 = pts[0]; c1 = pts[-1]
        ring_v.extend([c0, c1]); ring_u.extend([[0.5, 0.0], [0.5, 1.5]])
        vp = np.asarray(ring_v, dtype=np.float32)
        vu = np.asarray(ring_u, dtype=np.float32)
        tris = []
        for s in range(n_seg - 1):
            for j in range(sides):
                jn = (j + 1) % sides
                a = s * sides + j; b = s * sides + jn
                c = (s + 1) * sides + j; d = (s + 1) * sides + jn
                tris.extend([(a, d, b), (a, c, d)])
        i0, i1 = n_seg * sides, n_seg * sides + 1
        for j in range(sides):
            jn = (j + 1) % sides
            tris.append((i0, j, jn))
            br = (n_seg - 1) * sides
            tris.append((i1, br + jn, br + j))
        ia = np.asarray(tris, dtype=np.uint32)
        nrm = np.zeros_like(vp, dtype=np.float64)
        fn = np.cross(vp[ia[:, 1]] - vp[ia[:, 0]], vp[ia[:, 2]] - vp[ia[:, 0]])
        np.add.at(nrm, ia[:, 0], fn); np.add.at(nrm, ia[:, 1], fn); np.add.at(nrm, ia[:, 2], fn)
        nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)).astype(np.float32)
        verts_list.append(vp); nrms_list.append(nrm); uvs_list.append(vu); idx_list.append(ia.ravel() + v_off)
        v_off += len(vp)
    return MeshAsset(
        f"ForestLitterClump_v{variant}",
        np.concatenate(verts_list, axis=0),
        np.concatenate(nrms_list, axis=0),
        np.concatenate(uvs_list, axis=0),
        np.concatenate(idx_list, axis=0),
        material_index=material_index,
    )


def _make_alpine_granite_detail_normal_png(size: int = 512, seed: int = 889) -> bytes:
    """Periodic subtle diagonal granite exfoliation & fracture micro-detail normal for distant mountain cliffs."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size) * size
    fx = np.fft.rfftfreq(size) * size
    acc = np.zeros((size, size), dtype=np.float32)
    for f_y, f_x, w in [(6.0, 10.0, 0.50), (16.0, 22.0, 0.32), (38.0, 44.0, 0.18)]:
        spec = np.fft.rfft2(rng.standard_normal((size, size)).astype(np.float32))
        r2 = (fx[None, :] ** 2) / (f_x * f_x) + (fy[:, None] ** 2) / (f_y * f_y)
        filt = np.exp(-0.5 * r2) * (1.0 - np.exp(-2.5 * r2))
        filt[0, 0] = 0.0
        fld = np.fft.irfft2(spec * filt, s=(size, size)).astype(np.float32)
        fld = (fld - fld.mean()) / max(float(fld.std()), 1e-5)
        acc += w * fld
    gx = (np.roll(acc, -1, axis=1) - np.roll(acc, 1, axis=1)) * 1.45
    gy = (np.roll(acc, -1, axis=0) - np.roll(acc, 1, axis=0)) * 1.45
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm = np.stack([((-gx / nl) * 0.5 + 0.5) * 255.0, ((gy / nl) * 0.5 + 0.5) * 255.0, ((nz / nl) * 0.5 + 0.5) * 255.0], axis=2).astype(np.uint8)
    return _png_bytes(Image.fromarray(nrm, mode="RGB"))


def _synth_world_horizon_massif_pbr(
    state: SierraWorldState,
    name: str = "SierraHorizon_GraniteMassif",
    res: int = 2048,
) -> PBRMaterialSpec:
    """Dedicated 2048x2048 World-Space Geomorphic Sierra Nevada Massif PBR Material synthesized on PyTorch CUDA
    directly from the solved 2 km heightfield!
      - ZERO repeating noisy vertical zebra-static tiles!
      - True geological Yosemite granodiorite exfoliation domes, diagonal tectonic strata, concave snow couloirs,
        feathery dark blue-pine forest treeline below timberline, and physical Beer-Lambert Rayleigh distance blue-haze
        contrast compression (`d = 140m -> 950m`) responding 100% physically to all 6 lighting conditions!
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = int(res)
    sz = float(state.horizon_size_m)
    half = sz * 0.5

    def _sstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
        t = ((x - float(e0)) / max(float(e1) - float(e0), 1e-5)).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    with torch.no_grad():
        elev = F.interpolate(
            torch.from_numpy(state.horizon_elev_m).to(dev)[None, None],
            size=(R, R), mode="bicubic", align_corners=True,
        )[0, 0]
        rock_base = F.interpolate(
            torch.from_numpy(state.horizon_rock_mask).to(dev)[None, None],
            size=(R, R), mode="bilinear", align_corners=True,
        )[0, 0].clamp(0.0, 1.0)
        snow_base = F.interpolate(
            torch.from_numpy(state.horizon_snow_mask).to(dev)[None, None],
            size=(R, R), mode="bilinear", align_corners=True,
        )[0, 0].clamp(0.0, 1.0)

        lin = torch.linspace(-half, half, R, device=dev)
        zz, xx = torch.meshgrid(lin, lin, indexing="ij")  # [row=z, col=x] -> exact 1:1 match to UV (u=x, v=z)!
        dx_m = sz / float(R)

        # World-space slope & concave gully/couloir curvature directly from solved mountain topography!
        ep = F.pad(elev[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        gx_e = (ep[1:-1, 2:] - ep[1:-1, :-2]) / (2.0 * dx_m)
        gz_e = (ep[2:, 1:-1] - ep[:-2, 1:-1]) / (2.0 * dx_m)
        slope = torch.sqrt(gx_e * gx_e + gz_e * gz_e + 1e-6)
        # Concave couloir/cirque curvature (positive in gullies/cirques, negative on exposed convex arêtes!)
        e_blur = F.avg_pool2d(F.pad(elev[None, None], (6, 6, 6, 6), mode="replicate"), 13, stride=1)[0, 0]
        concav = ((e_blur - elev) / 4.0).clamp(-1.5, 2.0)

        # Smooth large-scale geological exfoliation sheets, diagonal tectonic strata & subtle broad water-varnish chutes
        gen = torch.Generator(device=dev).manual_seed(state.seed + 777)
        fy = torch.fft.fftfreq(R, device=dev) * float(R)
        fx = torch.fft.rfftfreq(R, device=dev) * float(R)

        def _f_band(bands: list[tuple[float, float, float]]) -> torch.Tensor:
            acc = torch.zeros((R, R), device=dev)
            ws = 0.0
            for f_y, f_x, w in bands:
                spec = torch.fft.rfft2(torch.randn((R, R), generator=gen, device=dev))
                r2 = (fx[None, :] ** 2) / max(f_x * f_x, 1.0) + (fy[:, None] ** 2) / max(f_y * f_y, 1.0)
                filt = torch.exp(-0.5 * r2) * (1.0 - torch.exp(-2.5 * r2))
                filt[0, 0] = 0.0
                fld = torch.fft.irfft2(spec * filt, s=(R, R))
                fld = (fld - fld.mean()) / fld.std().clamp_min(1e-5)
                acc = acc + w * fld; ws += w * w
            return acc / math.sqrt(max(ws, 1e-5))

        # Broad Yosemite plutonic granodiorite exfoliation domes, fractured crags & crisp vertical/diagonal cliff striations!
        macro_geo = _f_band([(10.0, 12.0, 0.45), (28.0, 34.0, 0.33), (74.0, 86.0, 0.22)])
        # High-frequency fractured Yosemite granite cliff joints & vertical glacial couloir striations (destroys smooth putty peak in A3!)
        cliff_striations = _f_band([(22.0, 85.0, 0.44), (54.0, 185.0, 0.34), (125.0, 340.0, 0.22)])
        crag_raw = _f_band([(24.0, 30.0, 0.42), (64.0, 78.0, 0.34), (150.0, 175.0, 0.24)])
        crag_ridge = (1.0 - crag_raw.abs().clamp(0.0, 1.0)).pow(2.0)
        fracture_lines = (1.0 - cliff_striations.abs().clamp(0.0, 1.0)).pow(3.0) * _sstep(0.45, 1.05, slope)
        varnish = _sstep(0.25, 1.35, _f_band([(16.0, 42.0, 0.52), (38.0, 95.0, 0.48)])) * _sstep(0.50, 1.05, slope)
        canopy_mottle = _f_band([(55.0, 55.0, 0.48), (135.0, 135.0, 0.34), (280.0, 280.0, 0.18)])

        # 1. Deep dark photographic alpine conifer-blanket foothills below timberline (dense Sierra spruce/pine forest!)
        c_for_d = torch.tensor([0.015, 0.028, 0.020], device=dev)  # deep shaded mountain forest hollows
        c_for_l = torch.tensor([0.042, 0.062, 0.040], device=dev)  # sunlit foothill conifer crowns
        c_talus = torch.tensor([0.088, 0.086, 0.086], device=dev)  # weathered granite talus scree fans
        forest_col = torch.lerp(c_for_d, c_for_l, _sstep(-1.1, 1.2, canopy_mottle)[..., None])
        talus_m = _sstep(0.62, 1.05, slope + 0.14 * macro_geo) * (1.0 - rock_base) * 0.45
        forest_col = torch.lerp(forest_col, c_talus, talus_m[..., None])

        # 2. Crisp High-Contrast Fractured Yosemite Granodiorite (bright sunlit ivory granite ribs vs crisp slate-blue clefts!)
        c_gran_hi  = torch.tensor([0.395, 0.388, 0.376], device=dev)
        c_gran_mid = torch.tensor([0.148, 0.155, 0.172], device=dev)
        c_gran_sh  = torch.tensor([0.028, 0.036, 0.056], device=dev)
        rock_col = torch.lerp(c_gran_mid, c_gran_hi, (0.22 + 0.36 * _sstep(-1.0, 1.1, macro_geo) + 0.44 * crag_ridge).clamp(0, 1)[..., None])
        arete_hi = _sstep(-0.04, -0.64, concav)
        couloir_dk = (_sstep(0.06, 0.88, concav) * 0.58 + varnish * 0.54 + fracture_lines * 0.68 + (1.0 - crag_ridge) * 0.28).clamp(0.0, 0.90)
        rock_col = torch.lerp(rock_col, c_gran_hi * 1.16, (arete_hi * 0.48)[..., None])
        rock_col = torch.lerp(rock_col, c_gran_sh, couloir_dk[..., None])

        # Organic rock-vs-forest mask with feathered alpine treeline
        rock_eff = (rock_base + 0.14 * macro_geo + 0.09 * canopy_mottle).clamp(0.0, 1.0)
        rock_eff = _sstep(0.38, 0.72, rock_eff)
        lin_alb = torch.lerp(forest_col, rock_col, rock_eff[..., None])

        # 3. Wind-Scoured Alpine Cirque Snowfields & Feathered Couloir Snowdrifts
        c_snow = torch.tensor([0.88, 0.91, 0.96], device=dev)
        snow_field = (
            snow_base + 0.30 * concav.clamp(-0.6, 1.4)
            + 0.16 * macro_geo + 0.14 * canopy_mottle
            - 0.22 * (1.0 - crag_ridge) * _sstep(0.58, 1.12, slope)
        )
        snow_eff = _sstep(0.34, 0.54, snow_field)
        lin_alb = torch.lerp(lin_alb, c_snow, (snow_eff * 0.95)[..., None])

        # 4. Sky-Matched Alpine Rayleigh Atmospheric Perspective
        dist_m = torch.sqrt(xx * xx + zz * zz + 1e-4)
        haze_t = (1.0 - torch.exp(-0.00072 * (dist_m - 240.0).clamp_min(0.0))).clamp(0.0, 0.42)
        alt_mod = (0.64 + 0.48 * torch.exp(-elev.clamp_min(0.0) / 180.0)).clamp(0.62, 1.12)
        haze_w = (haze_t * alt_mod).clamp(0.0, 0.44)
        c_rayleigh = torch.tensor([0.165, 0.265, 0.435], device=dev)
        lin_alb = torch.lerp(lin_alb, c_rayleigh, haze_w[..., None]).clamp(0.015, 0.90)

        # Crisp fractured cliff normal relief (clamped gently -> ZERO grazing black terminator dots on A3 peak!)
        h_det = (
            0.90 * macro_geo * rock_eff
            + 1.05 * crag_ridge * rock_eff
            - 0.72 * fracture_lines * rock_eff
            - 0.45 * varnish * rock_eff
            + 0.45 * canopy_mottle * (1.0 - rock_eff)
        )
        hp = F.pad(h_det[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        dnx = (-(hp[1:-1, 2:] - hp[1:-1, :-2]) * 0.36).clamp(-0.48, 0.48)
        dny = ( (hp[2:, 1:-1] - hp[:-2, 1:-1]) * 0.36).clamp(-0.48, 0.48)
        dnz = torch.ones_like(dnx)
        inv_l = torch.rsqrt(dnx * dnx + dny * dny + dnz * dnz)
        nrm_gl = torch.stack([dnx * inv_l * 0.5 + 0.5, dny * inv_l * 0.5 + 0.5, dnz * inv_l * 0.5 + 0.5], dim=-1)

        ao = (0.96 - 0.38 * couloir_dk * (1.0 - haze_w * 0.65) - 0.16 * (1.0 - rock_eff) * (1.0 - haze_w * 0.7)).clamp(0.46, 1.0)
        rgh = (0.93 - 0.12 * snow_eff - 0.04 * varnish).clamp(0.76, 0.98)

        alb_srgb = (lin_alb.clamp(1e-6, 1.0).pow(1.0 / 2.2) * 255.0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
        nrm_u8 = (nrm_gl * 255.0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()
        orm_u8 = torch.stack([
            (ao * 255.0).clamp(0.0, 255.0).to(torch.uint8),
            (rgh * 255.0).clamp(0.0, 255.0).to(torch.uint8),
            torch.zeros((R, R), dtype=torch.uint8, device=dev),
        ], dim=-1).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return PBRMaterialSpec(
        name=name,
        base_color_png=_png_bytes(Image.fromarray(alb_srgb, mode="RGB")),
        normal_png=_png_bytes(Image.fromarray(nrm_u8, mode="RGB")),
        orm_png=_png_bytes(Image.fromarray(orm_u8, mode="RGB")),
        detail_normal_png=_make_alpine_granite_detail_normal_png(512, seed=state.seed + 889),
        normal_scale=0.60,
        ao_strength=0.86,
        cybr_surface={
            "detailScale": 96.0,
            "detailNormalStrength": 0.26,
            "thinTranslucency": 0.0,
        },
    )


def _build_valley_terrain_mesh(
    state: SierraWorldState,
    tree_mounds: list[tuple[float, float, float, float]],
    grid_n: int = 360,
    tile_m: float = 0.95,
    material_index: int = 0,
) -> MeshAsset:
    """Build 256 m x 256 m concentrated-foreground valley mesh (~4.6 cm spacing at hero roots!) with solver-driven RGBA masks."""
    size_m = state.valley_size_m
    half = size_m * 0.5
    s = np.linspace(-1.0, 1.0, grid_n, dtype=np.float32)
    # Strictly monotone concentration centered around (-0.6, 0.2): ~4.6 cm foreground vertex spacing!
    w = (0.065 * s + 0.935 * np.sign(s) * np.power(np.abs(s), 3.0)).astype(np.float32)
    cx = float(np.clip(-0.6, -half * 0.25, half * 0.25))
    cz = float(np.clip(0.2, -half * 0.25, half * 0.25))
    xs_1d = np.where(w < 0.0, cx + w * (cx + half), cx + w * (half - cx)).astype(np.float32)
    zs_1d = np.where(w < 0.0, cz + w * (cz + half), cz + w * (half - cz)).astype(np.float32)
    xx, zz = np.meshgrid(xs_1d, zs_1d, indexing="xy")

    yy_base = state.sample_field(state.elev_m, xx, zz)
    heave_y, heave_m = _compute_root_heave_offset(
        xx, zz, root_segs_world=state.root_segs_world, tree_mounds=tree_mounds,
    )
    # Taper fine heave strictly to 0 near boundary so outer perimeter stays 100% C1-stitched to 2km horizon!
    r_edge = np.maximum(np.abs(xx), np.abs(zz))
    edge_calm = np.clip((half - 10.0 - r_edge) / 8.0, 0.0, 1.0)
    yy = (yy_base + heave_y * edge_calm).astype(np.float32)

    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    uv = np.stack([(xx.ravel() + half) / tile_m, (zz.ravel() + half) / tile_m], axis=1)

    r = np.arange(grid_n - 1, dtype=np.uint32)
    c = np.arange(grid_n - 1, dtype=np.uint32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * grid_n + cc).ravel()
    t1 = np.stack([v00, v00 + grid_n, v00 + grid_n + 1], axis=1)
    t2 = np.stack([v00, v00 + grid_n + 1, v00 + 1], axis=1)
    idx = np.concatenate([t1, t2], axis=0).ravel().astype(np.uint32)

    nrm = np.zeros_like(pos, dtype=np.float64)
    tm = idx.reshape(-1, 3)
    fn = np.cross(pos[tm[:, 1]] - pos[tm[:, 0]], pos[tm[:, 2]] - pos[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn)
    np.add.at(nrm, tm[:, 1], fn)
    np.add.at(nrm, tm[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    x_f, y_f, z_f = xx.ravel(), yy.ravel(), zz.ravel()
    hm_f = heave_m.ravel()
    wy_f = state.sample_field(state.water_y_m, x_f, z_f)
    haw_f = y_f - wy_f
    bryo_f = state.sample_field(state.bryophyte_vit, x_f, z_f)
    moist_f = state.sample_field(state.moisture, x_f, z_f)
    xc_f = valley_creek_center_x(z_f)

    noise_f = 0.5 + 0.5 * np.sin(2.4 * x_f - 1.9 * z_f + 1.1)
    noise_m = (
        0.55 * (0.5 + 0.5 * np.sin(1.45 * x_f + 1.05 * z_f) * np.cos(1.18 * z_f - 1.32 * x_f))
        + 0.45 * (0.5 + 0.5 * np.sin(3.60 * x_f - 2.95 * z_f + 0.7) * np.cos(2.80 * x_f + 3.40 * z_f))
    )

    # R = Granite Scree strictly on close creek gravel bars (ZERO bright tan ramps on far canyon walls!)
    r_far = np.hypot(x_f, z_f)
    near_gate = np.clip((14.0 - r_far) / 6.0, 0.0, 1.0)
    gravel_bar = np.clip((x_f - xc_f - 1.20) / 2.8, 0.0, 1.0) * np.clip((1.15 - haw_f) / 0.85, 0.0, 1.0) * near_gate
    steep_scree = np.clip((0.74 - nrm[:, 1]) / 0.22, 0.0, 1.0) * 0.35 * (1.0 - 0.85 * hm_f) * near_gate
    dry_scree_mask = np.clip(np.maximum(gravel_bar * (0.55 + 0.45 * noise_f), steep_scree), 0.0, 1.0)

    # G = Moody Bryophyte Moss in damp root hollows + lush dark mossy forest floor on mid/far hillsides (kills bare tan B3 mound!)
    near_log = np.exp(-(((x_f + 1.35) ** 2 + (z_f - 1.65) ** 2) / 1.8))
    root_shoulder_moss = hm_f * np.clip((noise_m - 0.34) * 1.75, 0.0, 1.0) * 0.58
    far_forest_moss = (1.0 - near_gate) * (0.78 + 0.22 * noise_m)
    moss_mask = np.clip(np.maximum(bryo_f * 0.88 + 0.42 * near_log * (0.40 + 0.60 * noise_m) + root_shoulder_moss, far_forest_moss), 0.0, 0.95)

    # B = Wet Stream Cobbles & Dark Capillary Shoreline Band tracking local downhill water_y_m!
    wet_mask = np.clip((0.30 - haw_f) / 0.26, 0.0, 1.0) * np.clip(0.55 + 0.55 * moist_f, 0.45, 1.0)

    cols = np.stack([dry_scree_mask, moss_mask, wet_mask, np.ones_like(wet_mask)], axis=1).astype(np.float32)
    return MeshAsset("SierraValleyTerrain_256m", pos, nrm, uv.astype(np.float32), idx, material_index=material_index, colors=cols)


def _build_horizon_massif_mesh(
    state: SierraWorldState,
    grid_n: int = 512,
    material_index: int = 0,
) -> MeshAsset:
    """Build 2,048 m x 2,048 m GPU-eroded Yosemite granite massif with dual X/Z peak concentration (~1.4 m on hero peak!)."""
    sz = state.horizon_size_m
    half = sz * 0.5
    # Non-uniform X spacing concentrating vertex density ~3x around x=-45m (the exact hero granite peak in Tile A3!)
    s_x = np.linspace(-1.0, 1.0, grid_n, dtype=np.float32)
    wx = (0.34 * s_x + 0.66 * np.sign(s_x) * np.power(np.abs(s_x), 2.15)).astype(np.float32)
    cx_p = -45.0
    lin_x = np.where(wx < 0.0, cx_p + wx * (cx_p + half), cx_p + wx * (half - cx_p)).astype(np.float32)
    # Non-uniform Z spacing concentrating ~68% of rows on the visible northern/upstream massif (z in [-1024, -100])!
    t_z = np.linspace(0.0, 1.0, grid_n, dtype=np.float32)
    lin_z = (-half + sz * np.power(t_z, 1.38)).astype(np.float32)
    xx, zz = np.meshgrid(lin_x, lin_z, indexing="xy")

    yy_h = state.sample_field(state.horizon_elev_m, xx, zz, size_m=sz)
    rock = state.sample_field(state.horizon_rock_mask, xx, zz, size_m=sz)
    snow = state.sample_field(state.horizon_snow_mask, xx, zz, size_m=sz)

    # Exact seam lock onto fine 256 m valley perimeter (0.00 m continuity!) with smooth C1 blend over 126..142 m
    r_box = np.maximum(np.abs(xx), np.abs(zz))
    vhalf = state.valley_size_m * 0.5
    yy_v = state.sample_field(state.elev_m, np.clip(xx, -vhalf, vhalf), np.clip(zz, -vhalf, vhalf))
    seam_w = np.clip((r_box - (vhalf - 2.0)) / 16.0, 0.0, 1.0)
    seam_w = seam_w * seam_w * (3.0 - 2.0 * seam_w)
    yy = (yy_v * (1.0 - seam_w) + yy_h * seam_w).astype(np.float32)

    # Real 3D fractured Yosemite granite crags, angular cliff ribs, fracture clefts & stepped ledges (1.4m peak mesh!)
    rock_env = np.clip((rock - 0.24) / 0.52, 0.0, 1.0) * seam_w * np.clip((yy - 88.0) / 50.0, 0.0, 1.0)
    r_crag1 = 1.0 - np.abs(np.sin(0.072 * xx + 0.044 * zz + 0.038 * yy) * np.cos(0.056 * zz - 0.078 * xx))
    r_crag2 = 1.0 - np.abs(np.sin(0.185 * xx - 0.125 * zz + 1.3) * np.cos(0.165 * zz + 0.145 * xx - 0.7))
    r_crag3 = 1.0 - np.abs(np.sin(0.390 * xx + 0.260 * zz - 0.4) * np.cos(0.340 * zz - 0.310 * xx + 1.1))
    # Stepped diagonal glacial granite strata benches + crisp vertical rock-joint ledges
    strata_step = np.sin(0.24 * yy + 0.058 * xx - 0.036 * zz)
    strata_bench = np.sign(strata_step) * np.power(np.abs(strata_step), 0.54)
    crag_disp = (4.6 * (r_crag1 - 0.5) + 2.8 * (r_crag2 - 0.5) + 1.45 * (r_crag3 - 0.5) + 2.4 * strata_bench) * rock_env
    yy = (yy + crag_disp).astype(np.float32)

    # Tuck the small 4m overlap apron slightly (-0.12m) strictly inside valley rim -> zero Z-fighting!
    inner_tuck = np.clip((vhalf - 0.5 - r_box) / 5.0, 0.0, 1.0)
    yy = (yy - 0.12 * inner_tuck).astype(np.float32)

    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    # Exact 1:1 world-space UV [0, 1]^2 locked to _synth_world_horizon_massif_pbr (ZERO repeating tiles!)
    uv = np.stack([(xx.ravel() + half) / sz, (zz.ravel() + half) / sz], axis=1)

    # Emit ONLY quads outside the inner cutout (`max(|xc|,|zc|) >= valley_half - 6m`) so valley interior stays clean!
    cut = state.valley_size_m * 0.5 - 6.0
    r = np.arange(grid_n - 1, dtype=np.uint32)
    c = np.arange(grid_n - 1, dtype=np.uint32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    qx = 0.25 * (xx[:-1, :-1] + xx[:-1, 1:] + xx[1:, :-1] + xx[1:, 1:])
    qz = 0.25 * (zz[:-1, :-1] + zz[:-1, 1:] + zz[1:, :-1] + zz[1:, 1:])
    keep = (np.maximum(np.abs(qx), np.abs(qz)) >= cut).ravel()

    v00 = (rr * grid_n + cc).ravel()[keep]
    t1 = np.stack([v00, v00 + grid_n, v00 + grid_n + 1], axis=1)
    t2 = np.stack([v00, v00 + grid_n + 1, v00 + 1], axis=1)
    idx = np.concatenate([t1, t2], axis=0).ravel().astype(np.uint32)

    nrm = np.zeros_like(pos, dtype=np.float64)
    tm = idx.reshape(-1, 3)
    fn = np.cross(pos[tm[:, 1]] - pos[tm[:, 0]], pos[tm[:, 2]] - pos[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn)
    np.add.at(nrm, tm[:, 1], fn)
    np.add.at(nrm, tm[:, 2], fn)
    l = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(l > 1e-8, nrm / np.maximum(l, 1e-8), np.array([[0.0, 1.0, 0.0]])).astype(np.float32)

    return MeshAsset("SierraHorizonMassif_2km", pos, nrm, uv.astype(np.float32), idx, material_index=material_index)


def _build_valley_water_mesh(
    state: SierraWorldState,
    water_mat_idx: int,
) -> MeshAsset:
    """Build mirror-reflective, crystal-clear 256 m sloped snowmelt creek surface with subtle hydraulic boulder wakes
    (ZERO stochastic BLEND confetti sheet -> 100% crisp Fresnel mirror reflections + Snell refraction in REF & RT!)."""
    nx, nz = 40, 320
    zs = np.linspace(-state.valley_size_m * 0.492, state.valley_size_m * 0.492, nz, dtype=np.float32)
    us = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    half_w = 4.35
    pts, uvs = [], []
    arc_z = 0.0
    prev_xc = float(valley_creek_center_x(zs[0]))
    for iz, z in enumerate(zs):
        xc = float(valley_creek_center_x(z))
        wy = float(valley_creek_water_y(z))
        if iz > 0:
            arc_z += math.hypot(xc - prev_xc, float(z - zs[iz - 1]))
        prev_xc = xc
        xs_row = xc + us * half_w
        zs_row = np.full_like(xs_row, z)
        fm_row = state.sample_field(state.foam_field, xs_row, zs_row)
        rk_row = state.sample_field(state.rock_sdf_m, xs_row, zs_row)
        # Calm glassy pools between boulders + gentle sculpted bow-wave & V-wake ripples near boulders!
        wake_env = np.clip(fm_row * 0.65 + np.clip((0.65 - rk_row) / 0.70, 0.0, 1.0) * 0.65, 0.0, 1.0)
        for ix, u in enumerate(us):
            x = float(xs_row[ix])
            wk = float(wake_env[ix])
            # Glassy mirror-calm plunge pools (1.3mm swell) -> gentle sparkling bow ripples (6.5mm) hugging boulders!
            ripple = (
                0.0013 * math.sin(1.4 * x + 2.1 * float(z)) * math.cos(1.1 * float(z))
                + 0.0065 * wk * math.sin(6.4 * x + 4.2 * float(z)) * math.cos(5.0 * float(z) - 3.4 * x)
            )
            # Cleanly tuck the outermost 26% water ribbon edge deep beneath the sloping banks (ZERO visible straight edge seam!)
            edge_tuck = 0.24 * (max(0.0, (abs(float(u)) - 0.72) / 0.28) ** 2)
            pts.append([x, wy + ripple - edge_tuck, float(z)])
            uvs.append([float(u) * 1.85, arc_z * 0.48])
    pos = np.asarray(pts, dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32)
    tris = []
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a = iz * nx + ix
            tris.extend([a, a + nx, a + nx + 1, a, a + nx + 1, a + 1])
    idx = np.asarray(tris, dtype=np.uint32)
    nrm = np.zeros_like(pos, dtype=np.float64)
    tm = idx.reshape(-1, 3)
    fn = np.cross(pos[tm[:, 1]] - pos[tm[:, 0]], pos[tm[:, 2]] - pos[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn); np.add.at(nrm, tm[:, 1], fn); np.add.at(nrm, tm[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    return MeshAsset("SierraCreekWater_256m", pos, nrm, uv, idx, material_index=water_mat_idx)


def _build_valley_nurse_log_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    terrain_fn,
    material_index: int,
    seed: int = 101,
) -> MeshAsset:
    """Watertight weathered fallen conifer nurse log embedded naturally along the solved Sierra valley contour."""
    n_rings, sides = 24, 22
    cols = sides + 1
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    tang = axis / max(length, 1e-6)
    side_v = np.cross(tang, np.array([0.0, 1.0, 0.0]))
    side_v /= np.linalg.norm(side_v)
    up_v = np.cross(side_v, tang)
    up_v /= np.linalg.norm(up_v)

    grid_p = np.zeros((n_rings, cols, 3), dtype=np.float64)
    grid_uv = np.zeros((n_rings, cols, 2), dtype=np.float64)
    for i in range(n_rings):
        t = i / (n_rings - 1)
        c = p0 * (1.0 - t) + p1 * t
        gy = float(terrain_fn(np.array([c[0]], np.float32), np.array([c[2]], np.float32))[0])
        rad = r0 * (1.0 - t) + r1 * t
        c[1] = gy + rad * 0.50 + 0.02 * math.sin(math.pi * t)
        for j in range(cols):
            ang = 0.0 if j == sides else (2.0 * math.pi * j / sides)
            fur = 0.015 * math.sin(9.0 * ang + 2.4 * t * length) + 0.008 * math.cos(15.0 * ang - 3.0 * t * length)
            end_j = 1.0 - 0.16 * (t ** 6) * (0.5 + 0.5 * math.sin(5.0 * ang))
            grid_p[i, j] = c + (side_v * math.cos(ang) + up_v * math.sin(ang)) * ((rad + fur) * end_j)
            grid_uv[i, j] = [1.4 * (j / sides), (t * length) / 1.5]

    vp = grid_p.reshape(-1, 3)
    vuv = grid_uv.reshape(-1, 2)
    tris = []
    for i in range(n_rings - 1):
        for j in range(sides):
            a = i * cols + j; b = a + 1; c = (i + 1) * cols + j; d = c + 1
            tris.extend([(a, d, b), (a, c, d)])
    c0_i, c1_i = len(vp), len(vp) + 1
    vp = np.concatenate([vp, [grid_p[0, :sides].mean(axis=0), grid_p[-1, :sides].mean(axis=0)]], axis=0)
    vuv = np.concatenate([vuv, [[0.5, 0.0], [0.5, length / 1.5]]], axis=0)
    for j in range(sides):
        tris.append((c0_i, j, j + 1))
        br = (n_rings - 1) * cols
        tris.append((c1_i, br + j + 1, br + j))

    idx = np.asarray(tris, dtype=np.uint32).ravel()
    tm = idx.reshape(-1, 3)
    nrm = np.zeros_like(vp)
    fn = np.cross(vp[tm[:, 1]] - vp[tm[:, 0]], vp[tm[:, 2]] - vp[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn); np.add.at(nrm, tm[:, 1], fn); np.add.at(nrm, tm[:, 2], fn)
    for i in range(n_rings):
        s_avg = nrm[i * cols] + nrm[i * cols + sides]
        nrm[i * cols] = s_avg; nrm[i * cols + sides] = s_avg
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    return MeshAsset("FallenNurseLog", vp.astype(np.float32), nrm, vuv.astype(np.float32), idx, material_index=material_index)


def build_sierra_valley_world(
    state: SierraWorldState,
    out_dir: Path,
    *,
    boulder_glb: Path,
    cliff_glb: Path,
    boulder_glbs: list[Path] | None = None,
    stone_glbs: list[Path] | None = None,
    vdb_cache_dir: Path | None = None,
    matsynth_dir: Path | None = None,
    botsynth_dir: Path | None = None,
    tile_res: int = 1024,
    atlas_res: int = 2048,
    reuse_vdb_tree: bool = True,
) -> SierraValleyBuildResult:
    """Assemble the complete Gate 2 Solver-Driven 256 m Sierra Valley + 2 km Mountain Horizon into a real-time GLB."""
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = state.seed
    rng = np.random.default_rng(seed + 909)

    # 1. Load / synthesize pure-code GPU Photoreal Material Suite (8 toroidal PBR mats) & Botanical Suite (6 atlases!)
    synth_dir = matsynth_dir if matsynth_dir is not None else (
        (out_dir.parent / "gate2_matsynth_photoreal")
        if (out_dir.parent / "gate2_matsynth_photoreal").exists()
        else (out_dir.parent / "gate1_matsynth_suite")
    )
    mat_packs = synthesize_sierra_material_suite(
        synth_dir, hero_res=2048, ground_res=tile_res, seed=seed, reuse=True,
    )
    bot_dir = botsynth_dir if botsynth_dir is not None else (
        (out_dir.parent / "gate2_botsynth_photoreal")
        if (out_dir.parent / "gate2_botsynth_photoreal").exists()
        else (out_dir.parent / "gate1_botsynth_suite")
    )
    bot_packs = synthesize_sierra_botanical_suite(
        bot_dir, atlas_res=atlas_res, seed=seed, reuse=True,
    )

    # 2. Construct ALL PBR Materials (ZERO stochasticTile blur on foreground duff/granite -> razor-sharp 2K needles & crystals!)
    mat_bryophyte = pack_to_pbr_spec(
        mat_packs["sierra_bryophyte_moss"], "Terrain_BryophyteMat",
        normal_scale=1.28, ao_strength=0.92, pom_depth=0.022,
        extra={"triplanar": True, "triplanarScale": 1.45, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_humus = pack_to_pbr_spec(
        mat_packs["forest_humus_cavity"], "Forest_HumusCavity",
        normal_scale=1.18, ao_strength=0.92, pom_depth=0.016,
        extra={"triplanar": True, "triplanarScale": 1.30, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_wet_granite = pack_to_pbr_spec(
        mat_packs["sierra_wet_granite"], "Granodiorite_WetStream",
        normal_scale=1.18, ao_strength=0.92, pom_depth=0.016,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        extra={"triplanar": True, "triplanarScale": 1.15, "triplanarSharpness": 6.5, "stochasticTile": False},
    )
    # Glossy wet shoreline meniscus sheen (roughness ~0.16..0.32) + sunlit golden Sierra granite cobble warmth!
    _wg_orm = np.asarray(Image.open(io.BytesIO(mat_wet_granite.orm_png)).convert("RGB"), dtype=np.uint8).copy()
    _wg_orm[:, :, 1] = np.clip((_wg_orm[:, :, 1].astype(np.float32) * 0.78), 38, 125).astype(np.uint8)
    mat_wet_granite.orm_png = _png_bytes(Image.fromarray(_wg_orm, mode="RGB"))
    _wg_im = np.asarray(Image.open(io.BytesIO(mat_wet_granite.base_color_png)).convert("RGB"), dtype=np.float32) / 255.0
    _wg_lin = np.power(np.clip(_wg_im, 1e-6, 1.0), 2.2)
    _wg_warm = np.clip(_wg_lin * np.array([1.95, 1.72, 1.36], dtype=np.float32), 0.0, 0.88)
    mat_wet_granite.base_color_png = _png_bytes(Image.fromarray(np.clip(np.power(_wg_warm, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8), mode="RGB"))
    mat_wet_cob = pack_to_pbr_spec(
        mat_packs["sierra_wet_streambed"], "Terrain_WetStreamBed",
        normal_scale=1.28, ao_strength=0.86, pom_depth=0.024,
        extra={"stochasticTile": False},
    )
    # Warm sunlit amber-gold submerged streambed pebbles shining through crystal snowmelt water (fixes muddy C2/C3!)
    _wc_im = np.asarray(Image.open(io.BytesIO(mat_wet_cob.base_color_png)).convert("RGB"), dtype=np.float32) / 255.0
    _wc_lin = np.power(np.clip(_wc_im, 1e-6, 1.0), 2.2)
    _wc_warm = np.clip(_wc_lin * np.array([2.28, 1.98, 1.52], dtype=np.float32), 0.0, 0.90)
    mat_wet_cob.base_color_png = _png_bytes(Image.fromarray(np.clip(np.power(_wc_warm, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8), mode="RGB"))
    mat_dry_grv = pack_to_pbr_spec(
        mat_packs["sierra_granite_scree"], "Terrain_GraniteScree",
        normal_scale=1.22, ao_strength=0.90, pom_depth=0.018,
        extra={"stochasticTile": False},
    )
    mat_duff_triplanar = pack_to_pbr_spec(
        mat_packs["sierra_pine_duff"], "Soil_ForestDuffTriplanar",
        normal_scale=1.24, ao_strength=0.92, pom_depth=0.022,
        extra={"triplanar": True, "triplanarScale": 1.05, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_duff_terrain = pack_to_pbr_spec(
        mat_packs["sierra_pine_duff"], "Terrain_CreekbankFloor",
        normal_scale=1.28, ao_strength=0.94, pom_depth=0.028,
        extra={
            "stochasticTile": False, "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.56,
            "layerTopMaterial": "Terrain_BryophyteMat",
            "layerCavityMaterial": "Terrain_GraniteScree",
            "layerMacroMaterial": "Terrain_WetStreamBed",
            "topSlopeMin": 0.54, "topSlopeMax": 0.86,
            "cavityStrength": 0.78, "macroBreakup": True, "macroBreakupStrength": 0.28, "layerMacroScale": 0.22,
        },
    )

    # Botanical MASK foliage materials (desaturated photographic forest palette!)
    pk_fern = bot_packs["sword_fern_atlas"]
    pk_sedge = bot_packs["sierra_sedge_atlas"]
    pk_shrub = bot_packs["creek_dogwood_atlas"]
    pk_bough = bot_packs["ponderosa_bough_atlas"]
    pk_moss_tuft = bot_packs["moss_oxalis_tuft_atlas"]

    mat_fern = PBRMaterialSpec(
        name="WesternSwordFern_Fronds",
        base_color_png=pk_fern.albedo_rgba_png, normal_png=pk_fern.normal_png, orm_png=pk_fern.orm_png,
        base_color_factor=(0.98, 1.0, 0.92, 1.0), normal_scale=1.20, ao_strength=0.86,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.45},
    )
    mat_fern_sunlit = PBRMaterialSpec(
        name="WesternSwordFern_SunlitGold",
        base_color_png=pk_fern.albedo_rgba_png, normal_png=pk_fern.normal_png, orm_png=pk_fern.orm_png,
        base_color_factor=(1.0, 0.96, 0.72, 1.0), normal_scale=1.20, ao_strength=0.84,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.48},
    )
    mat_sedge = PBRMaterialSpec(
        name="SierraSedge_Blades",
        base_color_png=pk_sedge.albedo_rgba_png, normal_png=pk_sedge.normal_png, orm_png=pk_sedge.orm_png,
        base_color_factor=(1.0, 0.98, 0.94, 1.0), normal_scale=1.08, ao_strength=0.86,
        alpha_mode="MASK", alpha_cutoff=0.38, double_sided=True,
        cybr_surface={"thinTranslucency": 0.34},
    )
    mat_shrub = PBRMaterialSpec(
        name="SierraCreek_DogwoodFoliage",
        base_color_png=pk_shrub.albedo_rgba_png, normal_png=pk_shrub.normal_png, orm_png=pk_shrub.orm_png,
        base_color_factor=(0.98, 1.0, 0.96, 1.0), normal_scale=1.16, ao_strength=0.86,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.42},
    )
    mat_moss_tuft = PBRMaterialSpec(
        name="SierraBryophyte_OxalisTufts",
        base_color_png=pk_moss_tuft.albedo_rgba_png, normal_png=pk_moss_tuft.normal_png, orm_png=pk_moss_tuft.orm_png,
        base_color_factor=(1.0, 1.0, 0.92, 1.0), normal_scale=1.14, ao_strength=0.84,
        alpha_mode="MASK", alpha_cutoff=0.36, double_sided=True,
        cybr_surface={"thinTranslucency": 0.38},
    )
    # 100% Pure Dielectric Mirror-Reflective Snowmelt Water (crystal clarity showing warm pebbles + silky sky/peak reflections!)
    mat_water = PBRMaterialSpec(
        name="SierraCreek_SnowmeltWater",
        normal_png=_make_laminar_creek_normal_png(512, seed=seed + 44),
        base_color_factor=(0.98, 0.99, 0.99, 1.0),
        roughness_factor=0.015, metallic_factor=0.0, normal_scale=0.072,
        transmission=1.0, ior=1.333,
        attenuation_color=(0.44, 0.78, 0.72), attenuation_distance=2.15,
        double_sided=True,
    )
    # Dedicated pure-code waxy 3D foreground sedge blades, 3D dogwood shrub leaves/stems, MASK wake foam & alpine crags!
    mat_3d_sedge = _make_waxy_blade_pbr("SierraSedge_3DBlades")
    mat_3d_dogwood_leaf = _make_waxy_dogwood_leaf_pbr("SierraCreek_3DShrubLeaves")
    mat_3d_dogwood_stem = PBRMaterialSpec(
        name="SierraCreek_3DShrubStems",
        base_color_factor=(0.18, 0.085, 0.065, 1.0),  # authentic reddish-brown *Cornus sericea* red-osier dogwood canes!
        roughness_factor=0.72, metallic_factor=0.0,
    )
    pk_foam = bot_packs["creek_riffle_foam_atlas"]
    mat_boulder_foam = PBRMaterialSpec(
        name="SierraCreek_BoulderFoamMask",
        base_color_png=pk_foam.albedo_rgba_png, normal_png=pk_foam.normal_png, orm_png=pk_foam.orm_png,
        base_color_factor=(0.94, 0.97, 1.0, 1.0), normal_scale=0.60, ao_strength=0.35,
        alpha_mode="MASK", alpha_cutoff=0.58, double_sided=True,
        cybr_surface={"thinTranslucency": 0.0},
    )
    # Blue-hazed weathered Yosemite granite material for 48 monumental instanced 3D ridge crag bastions!
    mat_alpine_crag = pack_to_pbr_spec(
        mat_packs["sierra_granodiorite_forest"], "SierraAlpine_CragGranite",
        normal_scale=0.85, ao_strength=0.80, pom_depth=0.0,
        base_color_factor=(0.62, 0.70, 0.84, 1.0),
        extra={"triplanar": True, "triplanarScale": 0.055, "triplanarSharpness": 5.5, "stochasticTile": False},
    )

    # Razor-Sharp Crystalline Silvery-Grey Sierra Granodiorite (REMOVED Gaussian blur -> kills cow-print oatmeal in B1/B4!)
    _gran_im = np.asarray(Image.open(io.BytesIO(mat_packs["sierra_granodiorite_forest"].albedo_png)).convert("RGB"), dtype=np.float32) / 255.0
    _gran_lin = np.power(np.clip(_gran_im, 1e-6, 1.0), 2.2)
    _gran_hi = np.clip(_gran_lin * np.array([1.36, 1.40, 1.48], dtype=np.float32), 0.0, 0.90)
    _gran_silver_png = _png_bytes(Image.fromarray(np.clip(np.power(_gran_hi, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8), mode="RGB"))

    # Granodiorite rock & weathered deadwood materials (crisp crystalline Yosemite granite, minimal brown duff blotching!)
    mat_slab_triplanar = pack_to_pbr_spec(
        mat_packs["sierra_granodiorite_forest"], "Granodiorite_HillsideSlab",
        normal_scale=1.22, ao_strength=0.88, pom_depth=0.018,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        extra={
            "triplanar": True, "triplanarScale": 0.95, "triplanarSharpness": 8.0, "stochasticTile": False,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.84,
            "layerMacroMaterial": "Soil_ForestDuffTriplanar",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.72, "topSlopeMax": 0.95,
            "cavityStrength": 0.24, "macroBreakup": True, "macroBreakupStrength": 0.05, "layerMacroScale": 0.30,
        },
    )
    mat_slab_triplanar.base_color_png = _gran_silver_png

    mat_boulder_triplanar = pack_to_pbr_spec(
        mat_packs["sierra_granodiorite_forest"], "Granodiorite_CreekBoulder",
        normal_scale=1.24, ao_strength=0.88, pom_depth=0.018,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        extra={
            "triplanar": True, "triplanarScale": 1.02, "triplanarSharpness": 8.0, "stochasticTile": False,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.84,
            "layerMacroMaterial": "Granodiorite_WetStream",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.72, "topSlopeMax": 0.95,
            "cavityStrength": 0.52, "macroBreakup": True, "macroBreakupStrength": 0.24, "layerMacroScale": 0.36,
        },
    )
    mat_boulder_triplanar.base_color_png = _gran_silver_png

    # Photographic Razor-Crisp Weathered Dry Grey-Brown Yosemite Ponderosa Bark (crisp 2.2cm POM + papery detail!)
    mat_hero_rhytidome = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "SierraConifer_Rhytidome",
        normal_scale=1.26, ao_strength=0.94, pom_depth=0.022,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        extra={
            "triplanar": False, "stochasticTile": False,
            "detailScale": 7.6, "detailNormalStrength": 0.66,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.86,
            "layerMacroMaterial": "Soil_ForestDuffTriplanar",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.42, "topSlopeMax": 0.84,
            "cavityStrength": 0.52, "macroBreakupStrength": 0.55, "layerMacroScale": 0.42,
        },
    )
    mat_hero_rhytidome.detail_normal_png = _make_bark_detail_normal_png(512, seed=seed + 37)

    # Weathered bleached driftwood silver-grey standing dead conifer snag material (glTF-compliant <=1.0 factor, procedural=0!)
    _snag_im = np.asarray(Image.open(io.BytesIO(mat_packs["ponderosa_rhytidome"].albedo_png)).convert("RGB"), dtype=np.float32) / 255.0
    _snag_lum = (0.299 * _snag_im[:, :, 0] + 0.587 * _snag_im[:, :, 1] + 0.114 * _snag_im[:, :, 2])[..., None]
    _snag_silv = np.clip(_snag_lum * np.array([1.28, 1.32, 1.36], dtype=np.float32) + 0.04, 0.0, 0.92)
    mat_dead_snag = PBRMaterialSpec(
        name="SierraDeadSnag_SilverSnag",
        base_color_png=_png_bytes(Image.fromarray(np.clip(_snag_silv * 255.0, 0, 255).astype(np.uint8), mode="RGB")),
        normal_png=mat_packs["ponderosa_rhytidome"].normal_png,
        orm_png=mat_packs["ponderosa_rhytidome"].orm_png,
        height16_png=mat_packs["ponderosa_rhytidome"].height16_png,
        normal_scale=1.28, ao_strength=0.92,
        cybr_surface={"pomDepth": 0.018, "pomMidlevel": 0.50, "pomShadow": True, "thinTranslucency": 0.0},
    )

    mat_nurse_log = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "FallenConifer_NurseLog",
        normal_scale=1.28, ao_strength=0.94, pom_depth=0.024,
        base_color_factor=(0.76, 0.74, 0.70, 1.0),
        extra={
            "triplanar": True, "triplanarScale": 1.10, "triplanarSharpness": 5.0, "stochasticTile": True,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.88,
            "layerMacroMaterial": "Soil_ForestDuffTriplanar",
            "layerCavityMaterial": "Forest_HumusCavity",
            "layerTopMaterial": "Terrain_BryophyteMat",
            "topSlopeMin": 0.56, "topSlopeMax": 0.88,
            "cavityStrength": 0.62, "macroBreakupStrength": 0.96, "layerMacroScale": 0.45,
        },
    )
    mat_deadwood = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "WeatheredDrift_Limb",
        normal_scale=1.22, ao_strength=0.92, pom_depth=0.012,
        base_color_factor=(0.72, 0.70, 0.68, 1.0),
        extra={"triplanar": True, "triplanarScale": 1.65, "stochasticTile": True},
    )
    mat_pinecone = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "FallenConifer_SeedCone",
        normal_scale=1.26, ao_strength=0.92, pom_depth=0.008,
        base_color_factor=(0.82, 0.64, 0.46, 1.0),
        extra={"stochasticTile": True},
    )
    mat_bark_slab = pack_to_pbr_spec(
        mat_packs["ponderosa_rhytidome"], "ShedConifer_RhytidomePlate",
        normal_scale=1.34, ao_strength=0.94, pom_depth=0.015,
        base_color_factor=(0.94, 0.82, 0.70, 1.0),
        extra={"triplanar": False, "stochasticTile": False},
    )
    mat_fungi = _make_bracket_fungi_pbr("SierraConk_ShelfFungi")
    mat_fern_stem = PBRMaterialSpec(
        name="Hero3DFrond_RachisStipe",
        base_color_factor=(0.11, 0.12, 0.07, 1.0),
        roughness_factor=0.80, metallic_factor=0.0,
    )

    # Dedicated 2048x2048 World-Space Geomorphic Sierra Granite Massif PBR with Rayleigh Blue Atmospheric Haze!
    mat_horizon_massif = _synth_world_horizon_massif_pbr(state, "SierraHorizon_GraniteMassif", res=2048)

    # 3 crisp glossy Yosemite conifer foliage tones (balanced thinTranslucency=0.30 opens crushed shadow canopies in A1/A4!)
    pine_ndl_mat_0 = PBRMaterialSpec(
        name="SierraConifer_Needles_BlueOlive",
        base_color_png=pk_bough.albedo_rgba_png, normal_png=pk_bough.normal_png, orm_png=pk_bough.orm_png,
        base_color_factor=(0.76, 0.88, 0.80, 1.0),
        normal_scale=1.18, ao_strength=0.78,
        alpha_mode="MASK", alpha_cutoff=0.42, double_sided=True,
        cybr_surface={"thinTranslucency": 0.30},
    )
    pine_ndl_mat_1 = PBRMaterialSpec(
        name="SierraConifer_Needles_DarkPine",
        base_color_png=pk_bough.albedo_rgba_png, normal_png=pk_bough.normal_png, orm_png=pk_bough.orm_png,
        base_color_factor=(0.86, 0.90, 0.76, 1.0),
        normal_scale=1.18, ao_strength=0.78,
        alpha_mode="MASK", alpha_cutoff=0.42, double_sided=True,
        cybr_surface={"thinTranslucency": 0.30},
    )
    pine_ndl_mat_2 = PBRMaterialSpec(
        name="SierraConifer_Needles_WarmOlive",
        base_color_png=pk_bough.albedo_rgba_png, normal_png=pk_bough.normal_png, orm_png=pk_bough.orm_png,
        base_color_factor=(0.94, 0.90, 0.70, 1.0),
        normal_scale=1.18, ao_strength=0.78,
        alpha_mode="MASK", alpha_cutoff=0.42, double_sided=True,
        cybr_surface={"thinTranslucency": 0.30},
    )
    ridge_ndl_mat = PBRMaterialSpec(
        name="SierraRidge_ConiferLOD2",
        base_color_png=pk_bough.albedo_rgba_png, normal_png=pk_bough.normal_png, orm_png=pk_bough.orm_png,
        base_color_factor=(0.46, 0.56, 0.58, 1.0),  # cool atmospheric blue-slate pine matching hazed mountain flanks!
        normal_scale=1.08, ao_strength=0.78,
        alpha_mode="MASK", alpha_cutoff=0.38, double_sided=True,
        cybr_surface={"thinTranslucency": 0.25},
    )

    materials: list[PBRMaterialSpec] = [
        mat_duff_terrain,       # 0
        mat_bryophyte,          # 1
        mat_wet_cob,            # 2
        mat_dry_grv,            # 3
        mat_fern,               # 4
        mat_sedge,              # 5
        mat_water,              # 6
        mat_shrub,              # 7
        mat_duff_triplanar,     # 8
        mat_humus,              # 9
        mat_wet_granite,        # 10
        mat_slab_triplanar,     # 11
        mat_boulder_triplanar,  # 12
        mat_nurse_log,          # 13
        mat_deadwood,           # 14
        mat_pinecone,           # 15
        mat_moss_tuft,          # 16
        mat_bark_slab,          # 17
        mat_fungi,              # 18
        mat_horizon_massif,     # 19
        mat_fern_stem,          # 20
        mat_dead_snag,          # 21
        mat_3d_sedge,           # 22
        mat_3d_dogwood_leaf,    # 23
        mat_3d_dogwood_stem,    # 24
        mat_boulder_foam,       # 25
        mat_alpine_crag,        # 26
        mat_fern_sunlit,        # 27
    ]
    mat_wet_stone_idx = 10
    mat_slab_idx = 11
    mat_boulder_idx = 12
    mat_nurse_log_idx = 13
    mat_deadwood_idx = 14
    mat_pinecone_idx = 15
    mat_moss_tuft_idx = 16
    mat_bark_slab_idx = 17
    mat_fungi_idx = 18
    mat_horizon_idx = 19
    mat_fern_stem_idx = 20
    mat_dead_snag_idx = 21
    mat_3d_sedge_idx = 22
    mat_3d_dogwood_leaf_idx = 23
    mat_3d_dogwood_stem_idx = 24
    mat_boulder_foam_idx = 25
    mat_alpine_crag_idx = 26
    mat_fern_sunlit_idx = 27

    meshes: list[MeshAsset] = []
    instances: list[MeshInstance] = []

    def _base_ground_y(x: float, z: float) -> float:
        return float(state.sample_field(state.elev_m, x, z))

    # 3. Hero 56K OpenVDB Ponderosa Pine WITH CONSTANT-WIDTH 1:1 METRIC ROOT UVs (#3 FIX!)
    px, pz = state.hero_pine_xz
    py = _base_ground_y(px, pz)
    pine_yaw = state.hero_pine_yaw
    vdb_dir = vdb_cache_dir if (vdb_cache_dir is not None and (vdb_cache_dir / "vdb_trunk_lod0.npz").exists()) else (out_dir / "hero_vdb_pine")
    vdb_trunk, up_wood, hero_ndl, vdb_bark_mat, crown_bark_mat, vdb_m = build_vdb_trunk_and_crown_pine(
        out_dir=vdb_dir,
        needle_material=pine_ndl_mat_1,
        seed=seed,
        height_m=18.2,
        dbh_m=0.86,
        trunk_vdb_h=6.6,
        bake_res=2048,
        tile_res=1024,
        terrain_fn=_base_ground_y,
        world_origin_xz=(px, pz),
        base_y=py,
        yaw_rad=pine_yaw,
        base_lean_xz=(0.38, 0.14),
        reuse_bake=reuse_vdb_tree,
        coherent_bark_mat=mat_hero_rhytidome,
    )
    mat_vdb_bark_idx = len(materials); materials.append(vdb_bark_mat)
    mat_crown_bark_idx = len(materials); materials.append(crown_bark_mat)
    mat_pine_ndl_ids = [len(materials), len(materials) + 1, len(materials) + 2]
    materials.extend([pine_ndl_mat_0, pine_ndl_mat_1, pine_ndl_mat_2])
    mat_ridge_ndl_idx = len(materials); materials.append(ridge_ndl_mat)

    hero_q = _quat_from_euler_yxz(pine_yaw)
    R_hero = _rot_mat_from_quat_xyzw(hero_q)
    # Refresh exact world-space root segments if solver wasn't given splines
    if not state.root_segs_world and vdb_m.get("root_splines_yup"):
        for sp in vdb_m["root_splines_yup"]:
            if len(sp) < 2:
                continue
            pts_l = np.array([[p[0], p[1], p[2]] for p in sp], dtype=np.float64)
            rads_l = np.array([p[3] for p in sp], dtype=np.float64)
            pts_w = pts_l @ R_hero.T + np.array([px, py, pz], dtype=np.float64)
            n_s = len(pts_w) - 1
            for k in range(n_s):
                state.root_segs_world.append((
                    float(pts_w[k, 0]), float(pts_w[k, 2]),
                    float(pts_w[k + 1, 0]), float(pts_w[k + 1, 2]),
                    float(0.5 * (rads_l[k] + rads_l[k + 1])),
                    float((k + 0.5) / max(1, n_s)),
                ))

    # Tree heave mounds under foreground/midground visible conifers
    bg_tree_mounds = [
        (float(t["x"]), float(t["z"]), 1.15 if t["arch"] < 2 else 0.85, 0.22 if t["arch"] < 2 else 0.16)
        for t in state.valley_trees[:18]
    ]

    def _eval_heaved_terrain(x_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        by = state.sample_field(state.elev_m, x_arr, z_arr)
        hy, _ = _compute_root_heave_offset(
            x_arr, z_arr, root_segs_world=state.root_segs_world, tree_mounds=bg_tree_mounds,
        )
        r_e = np.maximum(np.abs(x_arr), np.abs(z_arr))
        ec = np.clip((state.valley_size_m * 0.5 - 10.0 - r_e) / 8.0, 0.0, 1.0)
        return (by + hy * ec).astype(np.float32)

    def _ground_y(x: float, z: float) -> float:
        return float(_eval_heaved_terrain(np.array([x], np.float32), np.array([z], np.float32))[0])

    def _eval_heaved_normal(x: float, z: float, eps: float = 0.10) -> np.ndarray:
        xs = np.array([x - eps, x + eps, x, x], dtype=np.float32)
        zs = np.array([z, z, z - eps, z + eps], dtype=np.float32)
        hs = _eval_heaved_terrain(xs, zs)
        n = np.array([-(float(hs[1] - hs[0]) / (2.0 * eps)), 1.0, -(float(hs[3] - hs[2]) / (2.0 * eps))], dtype=np.float64)
        return n / max(float(np.linalg.norm(n)), 1e-6)

    vdb_trunk.colors = _build_tree_ground_fusion_vcol(
        vdb_trunk.positions, vdb_trunk.normals,
        terrain_vec_fn=_eval_heaved_terrain, world_origin_xz=(px, pz), base_y=py, yaw_rad=pine_yaw,
    )
    vdb_trunk.material_index = mat_vdb_bark_idx; vdb_trunk.translation = (px, py, pz); vdb_trunk.rotation = hero_q
    up_wood.material_index = mat_crown_bark_idx; up_wood.translation = (px, py, pz); up_wood.rotation = hero_q
    hero_ndl.material_index = mat_pine_ndl_ids[1]; hero_ndl.translation = (px, py, pz); hero_ndl.rotation = hero_q

    # 4. World Terrain (256 m valley + 2 km GPU-eroded terraced Yosemite massif) & Firefly-Free Crystal Creek!
    valley_terrain = _build_valley_terrain_mesh(state, bg_tree_mounds, grid_n=360, tile_m=0.82, material_index=0)
    horizon_massif = _build_horizon_massif_mesh(state, grid_n=448, material_index=mat_horizon_idx)
    water_mesh = _build_valley_water_mesh(state, water_mat_idx=6)
    meshes.extend([valley_terrain, horizon_massif, water_mesh, vdb_trunk, up_wood, hero_ndl])

    # 5. Hardware-Instanced Mixed-Species Valley Forest (Crooked Pines + Tall Firs + Gnarled Pines + Dead Snags + LOD1!)
    #    Each species archetype is built in LOD0 (near <= 28m) AND lean LOD1 (~7.5K tris, > 28m) + 3 foliage color variants!
    def _register_tree_pair(name_base: str, aw: MeshAsset, an: MeshAsset, ndl_mat_i: int) -> tuple[int, int]:
        aw.name = f"{name_base}_Wood"; aw.material_index = mat_vdb_bark_idx
        aw.colors = _build_tree_ground_fusion_vcol(
            aw.positions, aw.normals, terrain_fn=None, world_origin_xz=(0.0, 0.0), base_y=0.0, yaw_rad=0.0,
        )
        aw.translation = (0.0, -500.0, 0.0); aw.scale = (0.001, 0.001, 0.001)
        an.name = f"{name_base}_Needles"; an.material_index = ndl_mat_i
        an.translation = (0.0, -500.0, 0.0); an.scale = (0.001, 0.001, 0.001)
        wi = len(meshes); meshes.append(aw)
        ni = len(meshes); meshes.append(an)
        return (wi, ni)

    # Build LOD0 & LOD1 multi-species conifer archetypes (archetype index 0..5 = live trees, 6..7 = standing dead snags!)
    def _build_species_geom(arch_id: int, lod1: bool) -> tuple[MeshAsset, MeshAsset]:
        if arch_id == 0:
            aw, an, _ = _build_old_growth_ponderosa_geometry(seed=seed + 201, height_m=18.4, dbh_m=0.74, base_lean_xz=(0.30, 0.16), lod1=lod1)
            return aw, an
        if arch_id == 1:
            aw, an, _ = _build_old_growth_ponderosa_geometry(seed=seed + 205, height_m=16.6, dbh_m=0.66, base_lean_xz=(-0.28, 0.20), lod1=lod1)
            return aw, an
        if arch_id == 2:
            aw, an, _ = _build_old_growth_ponderosa_geometry(seed=seed + 210, height_m=8.6, dbh_m=0.32, base_lean_xz=(0.18, 0.12), lod1=lod1)
            return aw, an
        if arch_id == 3:
            aw, an, _ = _build_old_growth_ponderosa_geometry(seed=seed + 213, height_m=7.4, dbh_m=0.28, base_lean_xz=(-0.18, 0.10), lod1=lod1)
            return aw, an
        if arch_id == 4:
            aw, an, _ = build_sierra_fir_geometry(seed=seed + 301, height_m=22.4, dbh_m=0.62, lod1=lod1)
            return aw, an
        aw, an, _ = build_gnarled_alpine_pine_geometry(seed=seed + 401, height_m=13.2, dbh_m=0.54, lod1=lod1)
        return aw, an

    # Assign each species archetype a distinct natural needle tone (0=BlueOlive, 1=DarkPine, 2=WarmOlive)!
    arch_default_tone = {0: 1, 1: 2, 2: 1, 3: 2, 4: 0, 5: 0}
    tree_lod0_ids: dict[int, tuple[int, int]] = {}
    tree_lod1_ids: dict[tuple[int, int], tuple[int, int]] = {}  # (arch_id, tone) -> (wi, ni) sharing wood BLAS!
    for aid in range(6):
        aw0, an0 = _build_species_geom(aid, lod1=False)
        tree_lod0_ids[aid] = _register_tree_pair(f"ConiferLOD0_A{aid}", aw0, an0, mat_pine_ndl_ids[arch_default_tone[aid]])
        aw1, an1 = _build_species_geom(aid, lod1=True)
        # Share ONE wood BLAS across 3 needle-tone mesh variants -> massive foliage color diversity at ~0 extra wood cost!
        aw1.name = f"ConiferLOD1_A{aid}_Wood"; aw1.material_index = mat_vdb_bark_idx
        aw1.colors = _build_tree_ground_fusion_vcol(
            aw1.positions, aw1.normals, terrain_fn=None, world_origin_xz=(0.0, 0.0), base_y=0.0, yaw_rad=0.0,
        )
        aw1.translation = (0.0, -500.0, 0.0); aw1.scale = (0.001, 0.001, 0.001)
        wi1 = len(meshes); meshes.append(aw1)
        for tone_i in range(3):
            an_c = MeshAsset(
                f"ConiferLOD1_A{aid}_T{tone_i}_Needles",
                an1.positions, an1.normals, an1.uvs, an1.indices,
                material_index=mat_pine_ndl_ids[tone_i],
                translation=(0.0, -500.0, 0.0), scale=(0.001, 0.001, 0.001),
            )
            ni1 = len(meshes); meshes.append(an_c)
            tree_lod1_ids[(aid, tone_i)] = (wi1, ni1)

    # Standing Weathered Silver-Grey Dead Conifer Snags (0 foliage, 100% sculptural crooked dead wood!)
    snag_ids: list[int] = []
    for si, (sh_m, sdbh, sseed) in enumerate([(17.2, 0.68, seed + 501), (13.4, 0.56, seed + 517)]):
        sw, _ = build_dead_conifer_snag_geometry(seed=sseed, height_m=sh_m, dbh_m=sdbh)
        sw.name = f"DeadConiferSnag_v{si}"; sw.material_index = mat_dead_snag_idx
        sw.translation = (0.0, -500.0, 0.0); sw.scale = (0.001, 0.001, 0.001)
        snag_ids.append(len(meshes)); meshes.append(sw)

    for t in state.valley_trees:
        tx, tz = float(t["x"]), float(t["z"])
        ty = _ground_y(tx, tz) - 0.30
        ai = int(t["arch"])
        tone = int(t.get("tone", arch_default_tone.get(ai, 1))) % 3
        tq = _quat_from_euler_yxz(float(t["yaw"]), float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)))
        tscl = (float(t["sxz"]), float(t["sy"]), float(t["sxz"]))
        if ai >= 6:
            instances.append(MeshInstance(f"{t['name']}_Snag", snag_ids[(ai - 6) % len(snag_ids)], translation=(tx, ty, tz), rotation=tq, scale=tscl))
        else:
            dist_fg = math.hypot(tx, tz)
            wi, ni = tree_lod0_ids[ai] if dist_fg <= 46.0 else tree_lod1_ids[(ai, tone)]
            instances.append(MeshInstance(f"{t['name']}_Wood", wi, translation=(tx, ty, tz), rotation=tq, scale=tscl))
            instances.append(MeshInstance(f"{t['name']}_Needles", ni, translation=(tx, ty, tz), rotation=tq, scale=tscl))

    ridge_conifer = build_distant_ridge_conifer_mesh(material_index=mat_ridge_ndl_idx, seed=seed)
    ridge_conifer.translation = (0.0, -500.0, 0.0); ridge_conifer.scale = (0.001, 0.001, 0.001)
    ridge_mi = len(meshes); meshes.append(ridge_conifer)
    for ri, rt in enumerate(state.ridge_trees):
        sc = float(rt["scale"])
        r_d = float(rt.get("r_dist", math.hypot(float(rt["x"]), float(rt["z"]))))
        if r_d < 185.0:
            # Close mountain foothills (<185m) hardware-instance lean LOD1 3D Fir/Pine/Snag mix -> rich skyline + fast RT!
            if ri % 14 == 0:
                instances.append(MeshInstance(f"FoothillSnag_{ri:03d}", snag_ids[ri % len(snag_ids)], translation=(float(rt["x"]), float(rt["y"]), float(rt["z"])), rotation=_quat_from_euler_yxz(float(rt["yaw"])), scale=(sc, sc, sc)))
            else:
                f_aid = 4 if (ri % 3 == 0) else (0 if (ri % 3 == 1) else 5)
                wi, ni = tree_lod1_ids[(f_aid, ri % 3)]
                tq = _quat_from_euler_yxz(float(rt["yaw"]))
                tsc = (sc * 0.95, sc * 1.05, sc * 0.95)
                instances.append(MeshInstance(f"FoothillConifer_{ri:03d}_W", wi, translation=(float(rt["x"]), float(rt["y"]), float(rt["z"])), rotation=tq, scale=tsc))
                instances.append(MeshInstance(f"FoothillConifer_{ri:03d}_N", ni, translation=(float(rt["x"]), float(rt["y"]), float(rt["z"])), rotation=tq, scale=tsc))
        else:
            instances.append(MeshInstance(
                f"RidgeConifer_{ri:03d}", ridge_mi,
                translation=(float(rt["x"]), float(rt["y"]), float(rt["z"])),
                rotation=_quat_from_euler_yxz(float(rt["yaw"])),
                scale=(sc, sc, sc),
            ))

    # 6. Geomorphic Granodiorite Bedrock Slabs & 3 Distinct Weathered Fissured Fluvial Creek Boulder Archetypes:
    b_paths = list(boulder_glbs) if boulder_glbs else [boulder_glb]
    boulder_srcs = [load_glb_kit(bp)[0][0] for bp in b_paths]
    slab_src = load_glb_kit(cliff_glb)[0][0]

    def _make_instanced_rock_arch(src: MeshAsset, name: str, mat_idx: int) -> int:
        p = src.positions
        n = src.normals
        y_min, y_max = float(p[:, 1].min()), float(p[:, 1].max())
        y_rel = (p[:, 1] - y_min) / max(y_max - y_min, 1e-4)
        cav_r = np.clip((0.40 - y_rel) / 0.38, 0.0, 0.88)
        moss_g = np.clip((n[:, 1] - 0.56) / 0.36, 0.0, 0.60) * np.clip(y_rel * 1.5, 0.0, 1.0)
        duff_b = np.clip((0.36 - y_rel) / 0.34, 0.0, 0.92)
        arch = MeshAsset(
            name, p.copy(), n.copy(), src.uvs.copy(), src.indices.copy(),
            material_index=mat_idx,
            colors=np.stack([cav_r, moss_g, duff_b, np.ones_like(cav_r)], axis=1).astype(np.float32),
            translation=(0.0, -500.0, 0.0), scale=(0.001, 0.001, 0.001),
        )
        idx_m = len(meshes); meshes.append(arch)
        return idx_m

    valley_slab_arch_mi = _make_instanced_rock_arch(slab_src, "ValleyBedrockArch", mat_slab_idx)
    valley_boulder_arch_mis = [_make_instanced_rock_arch(bs, f"ValleyBoulderArch_v{vi}", mat_slab_idx) for vi, bs in enumerate(boulder_srcs)]

    for sl in state.bedrock_slabs:
        sx, sz = float(sl["x"]), float(sl["z"])
        is_hero_rock = (abs(sx) < 12.5 and abs(sz) < 10.5)
        if is_hero_rock:
            meshes.append(_place_weathered_rock_mesh(
                slab_src, sl["name"], mat_slab_idx,
                translation=(sx, _ground_y(sx, sz) + float(sl["bury"]), sz),
                rotation_xyzw=_quat_from_euler_yxz(float(sl["yaw"]), float(sl["pit"]), float(sl["rol"])),
                scale=tuple(float(v) for v in sl["scale"]),
                terrain_fn=_eval_heaved_terrain,
                water_y=float(valley_creek_water_y(sz)),
                is_creek_boulder=False,
            ))
        else:
            instances.append(MeshInstance(
                sl["name"], valley_slab_arch_mi,
                translation=(sx, _ground_y(sx, sz) + float(sl["bury"]) - 0.25, sz),
                rotation=_quat_from_euler_yxz(float(sl["yaw"]), float(sl["pit"]), float(sl["rol"])),
                scale=tuple(float(v) for v in sl["scale"]),
            ))
    for bl in state.boulders:
        bx, bz = float(bl["x"]), float(bl["z"])
        is_crk = bool(bl["is_creek"])
        b_var = int(bl.get("var", 0)) % len(boulder_srcs)
        is_hero_rock = (abs(bx) < 10.0 and abs(bz) < 7.5)
        if is_hero_rock:
            meshes.append(_place_weathered_rock_mesh(
                boulder_srcs[b_var], bl["name"], mat_boulder_idx if is_crk else mat_slab_idx,
                translation=(bx, _ground_y(bx, bz) + float(bl["bury"]), bz),
                rotation_xyzw=_quat_from_euler_yxz(float(bl["yaw"]), float(bl["pit"]), float(bl["rol"])),
                scale=tuple(float(v) for v in bl["scale"]),
                terrain_fn=_eval_heaved_terrain,
                water_y=float(valley_creek_water_y(bz)),
                is_creek_boulder=is_crk,
            ))
        else:
            instances.append(MeshInstance(
                bl["name"], valley_boulder_arch_mis[b_var],
                translation=(bx, _ground_y(bx, bz) + float(bl["bury"]) - 0.18, bz),
                rotation=_quat_from_euler_yxz(float(bl["yaw"]), float(bl["pit"]), float(bl["rol"])),
                scale=tuple(float(v) for v in bl["scale"]),
            ))

    # 7. Mossy Fallen Nurse Logs (main foreground log + 3 extra weathered broken forest logs!) & Bracket Fungi
    nurse_log = _build_valley_nurse_log_mesh(
        np.array([-2.85, 0.0, 1.35], dtype=np.float64),
        np.array([0.25, 0.0, 1.92], dtype=np.float64),
        r0=0.22, r1=0.14, terrain_fn=_eval_heaved_terrain, material_index=mat_nurse_log_idx, seed=seed,
    )
    nl_gy = _eval_heaved_terrain(nurse_log.positions[:, 0], nurse_log.positions[:, 2])
    nl_h = nurse_log.positions[:, 1] - nl_gy
    nl_r = np.clip((0.22 - nl_h) / 0.20, 0.0, 1.0).astype(np.float32)
    nl_g = (np.clip((nurse_log.normals[:, 1] - 0.35) / 0.45, 0.0, 1.0) * 0.92).astype(np.float32)
    nl_b = np.clip((0.16 - nl_h) / 0.16, 0.0, 1.0).astype(np.float32)
    nurse_log.colors = np.stack([nl_r, nl_g, nl_b, np.ones_like(nl_r)], axis=1)
    nurse_open = count_open_boundary_edges(nurse_log.positions, nurse_log.indices)
    meshes.append(nurse_log)

    extra_logs = [
        ("FallenLog_LeftSunlit", (-5.40, 2.85), (-2.15, 4.10), 0.18, 0.11),
        ("FallenLog_UpCorridor", (-3.80, -7.20), (-0.45, -8.35), 0.22, 0.13),
    ]
    for l_i, (lname, lp0, lp1, lr0, lr1) in enumerate(extra_logs):
        elog = _build_valley_nurse_log_mesh(
            np.array([lp0[0], 0.0, lp0[1]], dtype=np.float64),
            np.array([lp1[0], 0.0, lp1[1]], dtype=np.float64),
            r0=lr0, r1=lr1, terrain_fn=_eval_heaved_terrain, material_index=mat_nurse_log_idx, seed=seed + 33 + l_i * 19,
        )
        elog.name = lname
        eg = _eval_heaved_terrain(elog.positions[:, 0], elog.positions[:, 2])
        eh = elog.positions[:, 1] - eg
        er = np.clip((0.22 - eh) / 0.20, 0.0, 1.0).astype(np.float32)
        eg_c = (np.clip((elog.normals[:, 1] - 0.35) / 0.45, 0.0, 1.0) * 0.88).astype(np.float32)
        eb = np.clip((0.16 - eh) / 0.16, 0.0, 1.0).astype(np.float32)
        elog.colors = np.stack([er, eg_c, eb, np.ones_like(er)], axis=1)
        nurse_open += count_open_boundary_edges(elog.positions, elog.indices)
        meshes.append(elog)

    # 7B. DIAGONAL LEADING-LINE WINDTHROW LOG & SPLINTERED STUMP (opens sweeping mirror creek vista straight to Sierra peak!)
    #     Instead of a horizontal black bar blocking the creek, angle a mossy sunlit fallen old-growth Ponderosa diagonally
    #     from the left bank (-4.8, -3.5) dipping gracefully into the creek bend edge (-0.2, -9.2) as a natural leading line!
    br_p0 = np.array([-4.85, _ground_y(-4.85, -3.55) + 0.36, -3.55], dtype=np.float64)
    br_p1 = np.array([ 0.10, float(valley_creek_water_y(-9.20)) + 0.14, -9.20], dtype=np.float64)
    bridge_log = build_fallen_windthrow_trunk_mesh(
        br_p0, br_p1, r0=0.34, r1=0.19, material_index=mat_nurse_log_idx,
        name="FallenBridge_CreekSpan", seed=seed + 701, arch_sag_m=0.14,
        with_rootball=False, with_broken_boughs=True, stub_scale=0.45,
    )
    bg_h = bridge_log.positions[:, 1] - _eval_heaved_terrain(bridge_log.positions[:, 0], bridge_log.positions[:, 2])
    bg_r = np.clip((0.35 - bg_h) / 0.32, 0.0, 0.85).astype(np.float32)
    bg_g = (np.clip((bridge_log.normals[:, 1] - 0.26) / 0.48, 0.0, 1.0) * 0.96).astype(np.float32)
    bg_b = np.clip((0.20 - bg_h) / 0.20, 0.0, 0.80).astype(np.float32)
    bridge_log.colors = np.stack([bg_r, bg_g, bg_b, np.ones_like(bg_r)], axis=1)
    nurse_open += count_open_boundary_edges(bridge_log.positions, bridge_log.indices)
    meshes.append(bridge_log)

    # Knocked-over leaning windthrow conifer resting physically onto CanyonPine_UpstreamL (-7.8, -12.4) (no antler prongs in B1!)
    lw_p0 = np.array([-4.40, _ground_y(-4.40, -6.10) + 0.24, -6.10], dtype=np.float64)
    lw_p1 = np.array([-7.80, _ground_y(-7.80, -12.40) + 4.35, -12.40], dtype=np.float64)
    leaning_trunk = build_fallen_windthrow_trunk_mesh(
        lw_p0, lw_p1, r0=0.26, r1=0.12, material_index=mat_nurse_log_idx,
        name="LeaningWindthrow_MidLeft", seed=seed + 733, arch_sag_m=-0.16,
        with_rootball=False, with_broken_boughs=True, stub_scale=0.55,
    )
    lg_h = leaning_trunk.positions[:, 1] - _eval_heaved_terrain(leaning_trunk.positions[:, 0], leaning_trunk.positions[:, 2])
    lg_r = np.clip((0.40 - lg_h) / 0.38, 0.0, 0.85).astype(np.float32)
    lg_g = (np.clip((leaning_trunk.normals[:, 1] - 0.35) / 0.45, 0.0, 1.0) * 0.82).astype(np.float32)
    lg_b = np.clip((0.22 - lg_h) / 0.22, 0.0, 0.80).astype(np.float32)
    leaning_trunk.colors = np.stack([lg_r, lg_g, lg_b, np.ones_like(lg_r)], axis=1)
    nurse_open += count_open_boundary_edges(leaning_trunk.positions, leaning_trunk.indices)
    meshes.append(leaning_trunk)

    # Splintered lightning-snapped mossy stump beside sunlit left foreground glade
    stump_x, stump_z = -4.95, 2.25
    stump_mesh = build_splintered_stump_mesh(height_m=1.48, radius_m=0.33, material_index=mat_nurse_log_idx, seed=seed + 761)
    stump_y = _ground_y(stump_x, stump_z)
    stump_mesh.translation = (stump_x, stump_y, stump_z)
    stump_mesh.rotation = _quat_from_euler_yxz(0.62, 0.04, -0.03)
    sh_y = stump_mesh.positions[:, 1]
    st_r = np.clip((0.45 - sh_y) / 0.42, 0.0, 0.88).astype(np.float32)
    st_g = (np.clip((stump_mesh.normals[:, 1] - 0.32) / 0.48, 0.0, 1.0) * 0.90).astype(np.float32)
    st_b = np.clip((0.22 - sh_y) / 0.22, 0.0, 0.85).astype(np.float32)
    stump_mesh.colors = np.stack([st_r, st_g, st_b, np.ones_like(st_r)], axis=1)
    nurse_open += count_open_boundary_edges(stump_mesh.positions, stump_mesh.indices)
    meshes.append(stump_mesh)

    fungi_mesh = build_bracket_fungi_mesh(material_index=mat_fungi_idx, seed=seed)
    fungi_open = count_open_boundary_edges(fungi_mesh.positions, fungi_mesh.indices)
    fungi_mesh.translation = (0.0, -500.0, 0.0); fungi_mesh.scale = (0.001, 0.001, 0.001)
    fungi_mi = len(meshes); meshes.append(fungi_mesh)
    # Attach terraced red-belted conks deeply embedded into the mossy Fallen Nurse Log, Bridge Log & Stump!
    fungi_spots = [
        (-1.88, 1.66, 0.14, 0.15, 1.12),
        (-1.12, 1.78, 0.12, 0.12, 0.95),
        (-0.42, 1.90, 0.10, 0.18, 0.85),
        (-2.45, 1.52, 0.16, 0.08, 1.08),
        (-1.74, -0.58, 0.25, 0.65, 0.82),  # embedded deeply inside hero lower trunk bark furrow!
        (-1.66, -1.10, 0.22, 1.45, 0.80),
        (-4.66,  2.42, 0.42, 0.85, 1.05),  # clinging to Splintered Stump!
    ]
    for fi, (fx, fz, fy_off, fyaw, fscl) in enumerate(fungi_spots):
        instances.append(MeshInstance(
            f"BracketFungiCluster_{fi:02d}", fungi_mi,
            translation=(fx, _ground_y(fx, fz) + fy_off, fz),
            rotation=_quat_from_euler_yxz(fyaw, 0.06, -0.04),
            scale=(fscl, fscl, fscl),
        ))
    # Bracket fungi clusters clinging to the sunlit Fallen Creek Bridge flank!
    for bfi, t_bf in enumerate([0.28, 0.56, 0.74]):
        bp_f = br_p0 * (1.0 - t_bf) + br_p1 * t_bf + np.array([0.0, math.sin(math.pi * t_bf) * 0.18, 0.0])
        instances.append(MeshInstance(
            f"BridgeFungiCluster_{bfi:02d}", fungi_mi,
            translation=(float(bp_f[0]), float(bp_f[1]) - 0.04, float(bp_f[2]) + 0.22),
            rotation=_quat_from_euler_yxz(0.35 + bfi * 0.5, 0.05, 0.0),
            scale=(1.25, 1.25, 1.25),
        ))

    # 8. Build ALL Instanced Botanical & Micro-Litter Archetypes (4x 3D Ferns + 5x 3D Sedges + 4x 3D Dogwood incl. Crimson!)
    hero_fern_ids: list[tuple[int, int]] = []
    for vi in range(4):
        f_mat_i = mat_fern_sunlit_idx if (vi == 2) else 4
        st_m, fr_m = build_hero_3d_sword_fern_mesh(mat_fern_stem_idx, f_mat_i, seed=seed, variant=vi)
        st_m.translation = (0.0, -500.0, 0.0); st_m.scale = (0.001, 0.001, 0.001)
        fr_m.translation = (0.0, -500.0, 0.0); fr_m.scale = (0.001, 0.001, 0.001)
        si_m = len(meshes); meshes.append(st_m)
        fi_m = len(meshes); meshes.append(fr_m)
        hero_fern_ids.append((si_m, fi_m))

    lod1_fern_ids: list[int] = []
    for vi in range(3):
        fm = _build_fern_rosette_mesh(material_index=mat_fern_sunlit_idx if (vi == 2) else 4, seed=seed, variant=vi)
        fm.translation = (0.0, -500.0, 0.0); fm.scale = (0.001, 0.001, 0.001)
        lod1_fern_ids.append(len(meshes)); meshes.append(fm)

    moss_tuft_ids: list[int] = []
    oxalis_tuft_ids: list[int] = []
    for vi in range(2):
        mt = build_3d_moss_oxalis_tuft_mesh(mat_moss_tuft_idx, seed=seed, variant=vi, with_oxalis=False)
        mt.translation = (0.0, -500.0, 0.0); mt.scale = (0.001, 0.001, 0.001)
        moss_tuft_ids.append(len(meshes)); meshes.append(mt)
        ot = build_3d_moss_oxalis_tuft_mesh(mat_moss_tuft_idx, seed=seed, variant=vi, with_oxalis=True)
        ot.translation = (0.0, -500.0, 0.0); ot.scale = (0.001, 0.001, 0.001)
        oxalis_tuft_ids.append(len(meshes)); meshes.append(ot)

    hero_3d_sedge_ids: list[int] = []
    for vi in range(5):
        hs = build_hero_3d_sedge_tussock_mesh(material_index=mat_3d_sedge_idx, seed=seed, variant=vi)
        hs.translation = (0.0, -500.0, 0.0); hs.scale = (0.001, 0.001, 0.001)
        hero_3d_sedge_ids.append(len(meshes)); meshes.append(hs)

    sedge_ids: list[int] = []
    for vi in range(2):
        sgm = _build_sedge_tussock_mesh(material_index=5, seed=seed, variant=vi)
        sgm.translation = (0.0, -500.0, 0.0); sgm.scale = (0.001, 0.001, 0.001)
        sedge_ids.append(len(meshes)); meshes.append(sgm)

    hero_3d_dogwood_ids: list[tuple[int, int]] = []
    for vi in range(4):
        ds_m, dl_m = build_hero_3d_creek_dogwood_mesh(mat_3d_dogwood_stem_idx, mat_3d_dogwood_leaf_idx, seed=seed, variant=vi)
        ds_m.translation = (0.0, -500.0, 0.0); ds_m.scale = (0.001, 0.001, 0.001)
        dl_m.translation = (0.0, -500.0, 0.0); dl_m.scale = (0.001, 0.001, 0.001)
        dsi = len(meshes); meshes.append(ds_m)
        dli = len(meshes); meshes.append(dl_m)
        hero_3d_dogwood_ids.append((dsi, dli))

    shrub_ids: list[int] = []
    for vi in range(2):
        shm = _build_creek_shrub_mesh(material_index=7, seed=seed, variant=vi)
        shm.translation = (0.0, -500.0, 0.0); shm.scale = (0.001, 0.001, 0.001)
        shrub_ids.append(len(meshes)); meshes.append(shm)

    stone_ids: list[int] = []
    dry_scree_ids: list[int] = []
    if stone_glbs:
        for vi, s_glb in enumerate(stone_glbs):
            sm = load_glb_kit(s_glb)[0][0]
            sm.name = f"FacetedCreekStone_v{vi}"; sm.material_index = mat_wet_stone_idx
            sm.translation = (0.0, -500.0, 0.0); sm.scale = (0.001, 0.001, 0.001)
            stone_ids.append(len(meshes)); meshes.append(sm)
            if vi < 2:
                dm = load_glb_kit(s_glb)[0][0]
                dm.name = f"DryScreeStone_v{vi}"; dm.material_index = mat_slab_idx
                dm.colors = np.tile(np.array([[0.35, 0.45, 0.65, 1.0]], dtype=np.float32), (len(dm.positions), 1))
                dm.translation = (0.0, -500.0, 0.0); dm.scale = (0.001, 0.001, 0.001)
                dry_scree_ids.append(len(meshes)); meshes.append(dm)
    else:
        for vi in range(3):
            cm = _build_tumbled_cobble_mesh(vi, material_index=mat_wet_stone_idx, seed=seed + 10)
            cm.translation = (0.0, -500.0, 0.0); cm.scale = (0.001, 0.001, 0.001)
            stone_ids.append(len(meshes)); meshes.append(cm)
        dry_scree_ids = stone_ids[:2]

    bark_slab_ids: list[int] = []
    bark_slab_open = 0
    for vi in range(3):
        bs = build_peeled_bark_slab_mesh(vi, material_index=mat_bark_slab_idx, seed=seed)
        bark_slab_open += count_open_boundary_edges(bs.positions, bs.indices)
        bs.translation = (0.0, -500.0, 0.0); bs.scale = (0.001, 0.001, 0.001)
        bark_slab_ids.append(len(meshes)); meshes.append(bs)

    deadwood_ids: list[int] = []
    for vi in range(3):
        dw = _build_deadwood_branch_mesh(vi, material_index=mat_deadwood_idx, seed=seed)
        dw.translation = (0.0, -500.0, 0.0); dw.scale = (0.001, 0.001, 0.001)
        deadwood_ids.append(len(meshes)); meshes.append(dw)

    cone_mesh = _build_fallen_pinecone_mesh(material_index=mat_pinecone_idx, seed=seed)
    cone_mesh.translation = (0.0, -500.0, 0.0); cone_mesh.scale = (0.001, 0.001, 0.001)
    cone_mi = len(meshes); meshes.append(cone_mesh)

    litter_clump_ids: list[int] = []
    for vi in range(3):
        lc = _build_3d_needle_twig_clump_mesh(vi, material_index=mat_bark_slab_idx, seed=seed)
        lc.translation = (0.0, -500.0, 0.0); lc.scale = (0.001, 0.001, 0.001)
        litter_clump_ids.append(len(meshes)); meshes.append(lc)

    # 9. Emit ALL Solver-Driven Ecological & Micro-Litter Instances!
    # 9A. Collision-Free True 3D Geometric Foreground Sword Ferns (#1 FIX!)
    for fi, f in enumerate(state.hero_3d_ferns):
        fx, fz = float(f["x"]), float(f["z"])
        gy = _ground_y(fx, fz)
        sn = _eval_heaved_normal(fx, fz)
        fq = _quat_align_to_normal(float(f["yaw"]), sn, tilt_blend=0.58)
        fs = float(f["scale"])
        fscl = (fs, fs * float(rng.uniform(0.90, 1.12)), fs)
        st_mi, fr_mi = hero_fern_ids[int(f["variant"]) % len(hero_fern_ids)]
        instances.append(MeshInstance(f"Hero3DFern_{fi:02d}_Stems", st_mi, translation=(fx, gy - 0.02, fz), rotation=fq, scale=fscl))
        instances.append(MeshInstance(f"Hero3DFern_{fi:02d}_Pinnae", fr_mi, translation=(fx, gy - 0.02, fz), rotation=fq, scale=fscl))

    # 9B. Mid-Valley LOD1 Ferns
    for fi, f in enumerate(state.lod1_ferns):
        fx, fz = float(f["x"]), float(f["z"])
        gy = _ground_y(fx, fz)
        sn = _eval_heaved_normal(fx, fz)
        fs = float(f["scale"])
        instances.append(MeshInstance(
            f"ValleyFernLOD1_{fi:03d}", lod1_fern_ids[int(f["variant"]) % len(lod1_fern_ids)],
            translation=(fx, gy - 0.03, fz),
            rotation=_quat_align_to_normal(float(f["yaw"]), sn, tilt_blend=0.55),
            scale=(fs, fs * float(rng.uniform(0.88, 1.15)), fs),
        ))

    # 9C. 3D Fuzzy Bryophyte Moss & Wood-Sorrel (*Oxalis*) Micro-Tufts (#2 FIX — broad pillowy moss cushions!)
    for mi, m in enumerate(state.moss_tufts):
        mx, mz = float(m["x"]), float(m["z"])
        gy = _ground_y(mx, mz)
        sn = _eval_heaved_normal(mx, mz)
        ms = float(m["scale"])
        pool = oxalis_tuft_ids if m.get("with_oxalis") else moss_tuft_ids
        instances.append(MeshInstance(
            f"MossOxalisTuft_{mi:03d}", pool[int(m["variant"]) % len(pool)],
            translation=(mx, gy + 0.010, mz),
            rotation=_quat_align_to_normal(float(m["yaw"]), sn, tilt_blend=0.90),
            scale=(ms * 1.25, ms * float(rng.uniform(0.75, 1.05)), ms * 1.25),
        ))
    # Extra plush 3D velvety moss cushions riding directly along the damp top crest of the Fallen Nurse Log!
    log_p0 = np.array([-2.75, 0.0, 1.37], dtype=np.float64)
    log_p1 = np.array([0.12, 0.0, 1.90], dtype=np.float64)
    for lm_i in range(14):
        t_l = (lm_i + 0.5) / 14.0
        lp = log_p0 * (1.0 - t_l) + log_p1 * t_l
        rad_l = 0.22 * (1.0 - t_l) + 0.14 * t_l
        lgy = _ground_y(float(lp[0]), float(lp[2]))
        ms = float(rng.uniform(0.85, 1.25))
        pool = oxalis_tuft_ids if (lm_i % 4 == 1) else moss_tuft_ids
        instances.append(MeshInstance(
            f"LogCrestMossTuft_{lm_i:02d}", pool[lm_i % len(pool)],
            translation=(float(lp[0]), lgy + rad_l * 1.44, float(lp[2])),
            rotation=_quat_from_euler_yxz(float(rng.uniform(0, 6.28)), float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18))),
            scale=(ms, ms * 0.90, ms),
        ))

    # Extra plush 3D velvety moss cushions + epiphytic ferns & crimson dogwood crowning the Hero Fallen Creek Bridge!
    for bm_i in range(24):
        t_b = (bm_i + 0.5) / 24.0
        bp = br_p0 * (1.0 - t_b) + br_p1 * t_b + np.array([0.0, math.sin(math.pi * t_b) * 0.18, 0.0])
        rad_b = 0.34 * (1.0 - t_b) + 0.21 * t_b
        ms = float(rng.uniform(1.10, 1.65))
        pool = oxalis_tuft_ids if (bm_i % 3 == 1) else moss_tuft_ids
        instances.append(MeshInstance(
            f"BridgeCrestMoss_{bm_i:02d}", pool[bm_i % len(pool)],
            translation=(float(bp[0]), float(bp[1]) + rad_b * 0.96, float(bp[2])),
            rotation=_quat_from_euler_yxz(float(rng.uniform(0, 6.28)), float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18))),
            scale=(ms * 1.25, ms * 0.95, ms * 1.25),
        ))
    # 7 sunlit 3D sword ferns sprouting organically along the mossy upper spine of the Fallen Creek Bridge!
    for bf_i, t_bf in enumerate([0.14, 0.26, 0.39, 0.52, 0.65, 0.77, 0.88]):
        bp = br_p0 * (1.0 - t_bf) + br_p1 * t_bf + np.array([0.0, math.sin(math.pi * t_bf) * 0.18, 0.0])
        rad_b = 0.34 * (1.0 - t_bf) + 0.21 * t_bf
        fs = float(rng.uniform(0.62, 0.96))
        st_mi, fr_mi = hero_fern_ids[(bf_i + 2) % len(hero_fern_ids)]
        fq = _quat_from_euler_yxz(float(rng.uniform(0, 6.28)), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12)))
        instances.append(MeshInstance(f"BridgeFern_{bf_i:02d}_Stems", st_mi, translation=(float(bp[0]), float(bp[1]) + rad_b * 0.90, float(bp[2])), rotation=fq, scale=(fs, fs, fs)))
        instances.append(MeshInstance(f"BridgeFern_{bf_i:02d}_Pinnae", fr_mi, translation=(float(bp[0]), float(bp[1]) + rad_b * 0.90, float(bp[2])), rotation=fq, scale=(fs, fs, fs)))

    # 3 subtle Sierra autumn-crimson 3D creek dogwood accent shrubs framing the sunlit left bank & mid-bank cleanly!
    for cdi, (cdx, cdz, cdscl, cdyaw) in enumerate([
        (-5.15,  1.65, 0.96,  0.42),  # sunlit left bank crimson accent (cleanly clear of hero lens & root flare!)
        (-4.20, -4.45, 1.08, -0.85),  # left diagonal windthrow bank crimson accent!
        ( 4.65, -6.95, 1.08,  2.15),  # right sunlit bend bank crimson accent!
    ]):
        cgy = _ground_y(cdx, cdz)
        csn = _eval_heaved_normal(cdx, cdz)
        cq = _quat_align_to_normal(cdyaw, csn, tilt_blend=0.40)
        dsi, dli = hero_3d_dogwood_ids[1]  # variant 1 = Sierra crimson-autumn dogwood!
        instances.append(MeshInstance(f"CrimsonAccentDogwood_{cdi:02d}_Stems", dsi, translation=(cdx, cgy - 0.04, cdz), rotation=cq, scale=(cdscl, cdscl, cdscl)))
        instances.append(MeshInstance(f"CrimsonAccentDogwood_{cdi:02d}_Leaves", dli, translation=(cdx, cgy - 0.04, cdz), rotation=cq, scale=(cdscl, cdscl, cdscl)))

    # 9D. True 3D Foreground Sedges & True 3D Waxy Creek Dogwood Shrubs (< 16m -> ZERO flat billboards near camera!)
    for si, s_item in enumerate(state.sedges):
        sx, sz = float(s_item["x"]), float(s_item["z"])
        gy = _ground_y(sx, sz)
        sn = _eval_heaved_normal(sx, sz)
        sc = float(s_item["scale"])
        is_fg_s = (math.hypot(sx, sz) < 16.0)
        s_mi = hero_3d_sedge_ids[si % len(hero_3d_sedge_ids)] if is_fg_s else sedge_ids[int(s_item["variant"]) % len(sedge_ids)]
        instances.append(MeshInstance(
            f"CreekSedge_{si:03d}", s_mi,
            translation=(sx, gy - 0.025, sz),
            rotation=_quat_align_to_normal(float(s_item["yaw"]), sn, tilt_blend=0.48),
            scale=(sc, sc * float(rng.uniform(0.84, 1.18)), sc),
        ))
    for shi, sh in enumerate(state.shrubs):
        sx, sz = float(sh["x"]), float(sh["z"])
        gy = _ground_y(sx, sz)
        sn = _eval_heaved_normal(sx, sz)
        sc = float(sh["scale"])
        rot_sh = _quat_align_to_normal(float(sh["yaw"]), sn, tilt_blend=0.42)
        scl_sh = (sc, sc * float(rng.uniform(0.88, 1.18)), sc)
        if math.hypot(sx, sz) < 16.5:
            dsi, dli = hero_3d_dogwood_ids[shi % len(hero_3d_dogwood_ids)]
            instances.append(MeshInstance(f"Hero3DDogwood_{shi:03d}_Stems", dsi, translation=(sx, gy - 0.04, sz), rotation=rot_sh, scale=scl_sh))
            instances.append(MeshInstance(f"Hero3DDogwood_{shi:03d}_Leaves", dli, translation=(sx, gy - 0.04, sz), rotation=rot_sh, scale=scl_sh))
        else:
            instances.append(MeshInstance(
                f"CreekDogwood_{shi:03d}", shrub_ids[int(sh["variant"]) % len(shrub_ids)],
                translation=(sx, gy - 0.06, sz),
                rotation=rot_sh,
                scale=scl_sh,
            ))

    # 9E. Fluvial Creek Stones (wet stream bed) + Dry/Damp Bank Granite Talus Cobbles + 14 Root-Pried Scree Stones!
    for ci, st in enumerate(state.stream_stones):
        cx, cz = float(st["x"]), float(st["z"])
        gy = _ground_y(cx, cz)
        r_s = float(st["scale"]) if stone_glbs else float(st["scale"]) * 0.15
        is_wet_s = bool(st.get("is_wet", True))
        pool_s = stone_ids if is_wet_s else dry_scree_ids
        bury_y = (-0.06 if is_wet_s else -0.10) * r_s if stone_glbs else r_s * 0.04
        instances.append(MeshInstance(
            f"FluvialStreamStone_{ci:03d}", pool_s[int(st["variant"]) % len(pool_s)],
            translation=(cx, gy + bury_y, cz),
            rotation=_quat_from_euler_yxz(float(st["yaw"]), float(st["pit"]), float(st["rol"])),
            scale=(r_s, r_s * float(rng.uniform(0.60, 1.02)), r_s * float(rng.uniform(0.78, 1.24))),
        ))
    if state.root_segs_world:
        for ri_p in range(14):
            seg = state.root_segs_world[(ri_p * 11 + 3) % len(state.root_segs_world)]
            sx0, sz0, sx1, sz1, sr_s, _ = seg
            dx_r, dz_r = sx1 - sx0, sz1 - sz0
            rl = max(math.hypot(dx_r, dz_r), 1e-4)
            side = 1.0 if (ri_p % 2 == 0) else -1.0
            nx_r, nz_r = -dz_r / rl * side, dx_r / rl * side
            off = sr_s * float(rng.uniform(1.15, 1.90)) + 0.08
            rx_p = 0.5 * (sx0 + sx1) + nx_r * off
            rz_p = 0.5 * (sz0 + sz1) + nz_r * off
            gy = _ground_y(rx_p, rz_p)
            pried_n = np.array([nx_r * 0.45, 0.88, nz_r * 0.45], dtype=np.float64)
            pried_n /= np.linalg.norm(pried_n)
            r_st = float(rng.uniform(0.16, 0.32))
            instances.append(MeshInstance(
                f"RootPriedStone_{ri_p:02d}", dry_scree_ids[ri_p % len(dry_scree_ids)],
                translation=(rx_p, gy - 0.045 * r_st, rz_p),
                rotation=_quat_align_to_normal(float(rng.uniform(0, 6.28)), pried_n, tilt_blend=0.95),
                scale=(r_st, r_st * 0.50, r_st * float(rng.uniform(0.78, 1.18))),
            ))

    # 9F. Gravity-Deposited Surface Micro-Litter sitting VISIBLY ON TOP OF moss, duff & roots (#6 FIX — NEVER BURIED!)
    for li, lt in enumerate(state.surface_litter):
        lx, lz = float(lt["x"]), float(lt["z"])
        gy = _ground_y(lx, lz)
        sn = _eval_heaved_normal(lx, lz)
        sc = float(lt["scale"])
        kind = lt["kind"]
        if kind == "needle_clump":
            instances.append(MeshInstance(
                f"SurfaceLitterClump_{li:03d}", litter_clump_ids[int(lt["variant"]) % len(litter_clump_ids)],
                translation=(lx, gy + 0.006, lz),
                rotation=_quat_align_to_normal(float(lt["yaw"]), sn, tilt_blend=0.95),
                scale=(sc, sc * 0.85, sc),
            ))
        elif kind == "bark_slab":
            instances.append(MeshInstance(
                f"SurfaceBarkSlab_{li:03d}", bark_slab_ids[int(lt["variant"]) % len(bark_slab_ids)],
                translation=(lx, gy + 0.018, lz),
                rotation=_quat_align_to_normal(float(lt["yaw"]), sn, tilt_blend=0.94),
                scale=(sc * 0.92, sc * 0.52, sc * 0.92),
            ))
        elif kind == "twig":
            instances.append(MeshInstance(
                f"SurfaceTwig_{li:03d}", deadwood_ids[int(lt["variant"]) % len(deadwood_ids)],
                translation=(lx, gy + 0.032, lz),
                rotation=_quat_align_to_normal(float(lt["yaw"]), sn, tilt_blend=0.90),
                scale=(sc, sc * 0.85, sc),
            ))
        else:
            instances.append(MeshInstance(
                f"SurfacePinecone_{li:03d}", cone_mi,
                translation=(lx, gy + 0.036, lz),
                rotation=_quat_align_to_normal(float(lt["yaw"]), sn, tilt_blend=0.88),
                scale=(sc, sc, sc),
            ))

    # Subtle 3D physical peeling bark flake strips hugging the hero trunk silhouette edges (breaks smooth vertical profile!)
    for pf_i in range(12):
        h_pf = 0.72 + (pf_i / 11.0) * 3.15 + float(rng.uniform(-0.10, 0.10))
        # Concentrate on the left/right silhouette limbs visible from the hero camera
        side_ang = (0.28 if pf_i % 2 == 0 else (math.pi + 0.25)) + float(rng.uniform(-0.55, 0.55))
        t_h = h_pf / 18.2
        r_trk = 0.43 * (1.0 + 0.32 * math.exp(-h_pf / 1.15)) * ((1.0 - 0.82 * (t_h ** 1.1)) ** 0.90)
        geot_pf = 1.0 - math.exp(-(h_pf + 0.25) / 2.8)
        cx_pf = px + 0.38 * 0.65 * geot_pf * math.cos(pine_yaw) + 0.14 * 0.65 * geot_pf * math.sin(pine_yaw)
        cz_pf = pz - 0.38 * 0.65 * geot_pf * math.sin(pine_yaw) + 0.14 * 0.65 * geot_pf * math.cos(pine_yaw)
        fx_pf = cx_pf + math.cos(side_ang) * (r_trk - 0.012)
        fz_pf = cz_pf + math.sin(side_ang) * (r_trk - 0.012)
        instances.append(MeshInstance(
            f"HeroTrunkPeelFlake_{pf_i:02d}", bark_slab_ids[pf_i % len(bark_slab_ids)],
            translation=(fx_pf, py + h_pf, fz_pf),
            rotation=_quat_from_euler_yxz(side_ang + math.pi * 0.5, math.pi * 0.5 + float(rng.uniform(0.10, 0.24)), float(rng.uniform(-0.16, 0.16))),
            scale=(float(rng.uniform(0.28, 0.48)), float(rng.uniform(0.14, 0.26)), float(rng.uniform(0.45, 0.82))),
        ))

    glb_path = out_dir / f"sierra_valley_s{seed}.glb"
    pack_stats = write_glb(glb_path, meshes, materials, instances=instances)
    build_s = time.perf_counter() - t0

    metrics = {
        "seed": seed,
        "build_s": round(build_s, 2),
        "solver": state.metrics,
        "glb_mb": pack_stats["glb_mb"],
        "unique_meshes": len(meshes),
        "total_instances": len(instances),
        "unique_triangles": pack_stats["triangles"],
        "foam_triangles": 0,
        "nurse_log_open_edges": int(nurse_open),
        "fungi_open_edges": int(fungi_open),
        "bark_slab_open_edges": int(bark_slab_open),
        "vdb_trunk_open_edges": int(vdb_m.get("open_edges", 0)),
        "material_count": len(materials),
    }
    (out_dir / "sierra_valley_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return SierraValleyBuildResult(meshes=meshes, materials=materials, instances=instances, glb_path=glb_path, metrics=metrics)
