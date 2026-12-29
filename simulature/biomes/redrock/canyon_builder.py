"""Biome #2 — Pure-Code 256 m Navajo Red-Rock Canyon + 2 km Monument-Valley Mesa GLB World Assembler.

Reuses Simulature v2's `gltf_pack`, `material_synth` PBR packing, and watertight 3D procedural builders
to prove zero-rework multi-biome generalization on `cybrvybe-engine` (`procedural=0() sss=0() blend=0()`).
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

from simulature.biomes.redrock.canyon_solver import (
    RedRockWorldState,
    arroyo_creek_center_x,
    arroyo_creek_water_y,
)
from simulature.biomes.redrock.redrock_materials import synthesize_redrock_material_suite
from simulature.foundry.blender_runner import run_blender_script
from simulature.foundry.gltf_pack import MeshAsset, MeshInstance, PBRMaterialSpec, write_glb
from simulature.foundry.material_synth import pack_to_pbr_spec
from simulature.foundry.micro_kit import (
    build_fallen_windthrow_trunk_mesh,
)
from simulature.foundry.pine_sculpt import (
    _MeshBuilder,
    _add_curved_foliage_frond,
    _add_watertight_bark_tube,
    _normalize,
    count_open_boundary_edges,
)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _quat_from_euler_yxz(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> tuple[float, float, float, float]:
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return (
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * cp * cr + sy * sp * sr,
    )


def _make_calm_oasis_normal_png(res: int = 512, seed: int = 202) -> bytes:
    rng = np.random.default_rng(seed)
    v, u = np.meshgrid(np.linspace(0, 1, res, endpoint=False), np.linspace(0, 1, res, endpoint=False), indexing="ij")
    h = np.zeros((res, res), dtype=np.float32)
    for fx, fy, amp in [(2, 3, 0.45), (4, 5, 0.30), (7, 9, 0.16), (11, 13, 0.09)]:
        ph = float(rng.uniform(0, 2 * math.pi))
        h += amp * np.sin(2.0 * math.pi * (fx * u + fy * v) + ph)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 1.15
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 1.15
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm = np.stack([((-gx / nl) * 0.5 + 0.5) * 255.0, ((gy / nl) * 0.5 + 0.5) * 255.0, ((nz / nl) * 0.5 + 0.5) * 255.0], axis=2)
    return _png_bytes(Image.fromarray(np.clip(nrm, 0, 255).astype(np.uint8), mode="RGB"))


def build_stratified_sandstone_rock_mesh(
    variant: int,
    *,
    is_slab: bool = False,
    is_cobble: bool = False,
    material_index: int = 0,
    seed: int = 202,
) -> tuple[MeshAsset, int]:
    """Watertight angular stratified Navajo sandstone boulder/slab or river-smoothed arroyo cobble."""
    rng = np.random.default_rng(seed + variant * 137 + (77 if is_slab else (131 if is_cobble else 19)))
    # Build subdivided icosphere (watertight topology -> mathematically 0 open edges!)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.uint32)

    sub_iters = 2 if is_cobble else 3
    for _ in range(sub_iters):
        v_list = verts.tolist()
        mid_cache: dict[tuple[int, int], int] = {}
        new_f = []
        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = verts[a] + verts[b]
            m /= np.linalg.norm(m)
            idx_m = len(v_list)
            v_list.append(m.tolist())
            mid_cache[key] = idx_m
            return idx_m
        for a, b, c in faces:
            ab, bc, ca = _mid(int(a), int(b)), _mid(int(b), int(c)), _mid(int(c), int(a))
            new_f.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_f, dtype=np.uint32)

    p = verts.copy()
    if is_cobble:
        # Smooth water-tumbled desert sandstone/quartzite river stone (rounded ellipsoid + gentle organic facets)
        p[:, 0] *= float(rng.uniform(0.95, 1.32))
        p[:, 1] *= float(rng.uniform(0.55, 0.78))
        p[:, 2] *= float(rng.uniform(0.85, 1.18))
        wob = 0.06 * np.sin(p[:, 0] * 3.1 + variant) * np.cos(p[:, 2] * 2.7) + 0.04 * np.sin(p[:, 1] * 4.2 + p[:, 0] * 2.2)
        p *= (1.0 + wob[:, None])
    else:
        if is_slab:
            p[:, 0] *= 1.35; p[:, 1] *= 0.68; p[:, 2] *= 1.15
        else:
            p[:, 0] *= float(rng.uniform(0.95, 1.25))
            p[:, 1] *= float(rng.uniform(0.68, 0.96))
            p[:, 2] *= float(rng.uniform(0.88, 1.20))

        # Flat-topped caprock cleavage + steep vertical sandstone joint planes
        planes = [
            (np.array([0.0, 1.0, 0.0]), 0.56 if is_slab else 0.72),
            (np.array([0.0, -1.0, 0.0]), 0.52 if is_slab else 0.68),
        ]
        for _ in range(7):
            ang = float(rng.uniform(0, 2.0 * math.pi))
            tilt = float(rng.uniform(-0.35, 0.35))
            pn = np.array([math.cos(ang), tilt, math.sin(ang)], dtype=np.float64)
            pn /= np.linalg.norm(pn)
            planes.append((pn, float(rng.uniform(0.68, 1.02))))
        for pn, d_lim in planes:
            proj = p @ pn
            over = np.maximum(0.0, proj - d_lim)
            p -= pn[None, :] * (over[:, None] * 0.86)

        # Horizontal sedimentary sandstone strata ribs carved cleanly into rock flanks!
        strata_w = 0.055 * np.sin(p[:, 1] * 18.0 + 1.4 * np.sin(p[:, 0] * 2.5)) + 0.025 * np.sin(p[:, 1] * 42.0)
        r_h = np.hypot(p[:, 0], p[:, 2])[:, None]
        p[:, 0:1] += np.where(r_h > 0.1, (p[:, 0:1] / np.maximum(r_h, 0.1)) * strata_w[:, None], 0.0)
        p[:, 2:3] += np.where(r_h > 0.1, (p[:, 2:3] / np.maximum(r_h, 0.1)) * strata_w[:, None], 0.0)

    pos = p.astype(np.float32)
    idx = faces.ravel().astype(np.uint32)
    nrm = np.zeros_like(pos, dtype=np.float64)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    np.add.at(nrm, faces[:, 0], fn); np.add.at(nrm, faces[:, 1], fn); np.add.at(nrm, faces[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    uv = np.stack([pos[:, 0] * 0.55 + 0.5, pos[:, 2] * 0.55 + 0.5], axis=1).astype(np.float32)

    # IMPORTANT: Only write COLOR_0 layer-blend masks on materials with `vcolMasks=True` (slabs/boulders)!
    # Leaving `colors=None` on cobbles avoids multiplying baseColor by green/black mask RGB!
    cols = None
    if not is_cobble:
        sand_g = np.clip((nrm[:, 1] - 0.62) / 0.30, 0.0, 0.72).astype(np.float32)
        cols = np.stack([np.zeros_like(sand_g), sand_g, np.zeros_like(sand_g), np.ones_like(sand_g)], axis=1)

    tag = f"NavajoSandstone{'Cobble' if is_cobble else ('Slab' if is_slab else 'Boulder')}_v{variant}"
    mesh = MeshAsset(tag, pos, nrm, uv, idx, material_index=material_index, colors=cols)
    return mesh, count_open_boundary_edges(pos, idx)


def build_utah_juniper_geometry(
    *,
    seed: int = 701,
    height_m: float = 5.6,
    dbh_m: float = 0.56,
    wood_mat_idx: int = 0,
    foliage_mat_idx: int = 1,
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Watertight wind-twisted gnarly Desert Utah Juniper (*Juniperus osteosperma*) with multi-forked shredded trunk & lush scale-foliage cushions."""
    rng = np.random.default_rng(seed)
    wood = _MeshBuilder()
    foliage = _MeshBuilder()

    n_t = 18
    y_vals = np.linspace(-0.45, height_m * 0.52, n_t, dtype=np.float64)
    trunk_pts = np.zeros((n_t, 3), dtype=np.float64)
    trunk_rad = np.zeros(n_t, dtype=np.float64)
    r0 = dbh_m * 0.5
    wind_a = float(rng.uniform(0, 2.0 * math.pi))
    wx, wz = math.cos(wind_a), math.sin(wind_a)
    ph = float(rng.uniform(0, 6.28))
    for i, y in enumerate(y_vals):
        t = max(0.0, y / (height_m * 0.52))
        kink = 0.32 * math.sin(2.2 * math.pi * t + ph) * (t ** 0.75)
        trunk_pts[i] = [wx * 0.62 * (t ** 1.1) - wz * kink, y, wz * 0.62 * (t ** 1.1) + wx * kink]
        flare = 1.0 + 0.68 * math.exp(-max(0.0, y + 0.25) / 0.58)
        trunk_rad[i] = max(0.055, r0 * ((1.0 - 0.52 * t) ** 0.85) * flare)

    _add_watertight_bark_tube(wood, trunk_pts, trunk_rad, sides=14, tile_m=1.05, furrow_amp=0.018, twist_rad=0.62)

    # 6 gripping buttressed surface root toes anchoring into the sandstone/sandbank
    for ri in range(6):
        ra = 2.0 * math.pi * ri / 6.0 + float(rng.uniform(-0.28, 0.28))
        rl = float(rng.uniform(0.75, 1.35))
        dx, dz = math.cos(ra), math.sin(ra)
        r_pts = np.array([
            [dx * 0.08, 0.28, dz * 0.08],
            [dx * rl * 0.45, 0.08, dz * rl * 0.45],
            [dx * rl * 0.82, -0.14, dz * rl * 0.82],
            [dx * rl, -0.38, dz * rl],
        ], dtype=np.float64)
        _add_watertight_bark_tube(wood, r_pts, np.array([r0 * 0.52, r0 * 0.36, r0 * 0.20, 0.028]), sides=8, tile_m=0.95)

    # 12 heavily gnarled multi-forked Utah Juniper limbs + secondary crooked sub-branches & dense billowy foliage pads!
    crown_center = np.array([trunk_pts[-1, 0], height_m * 0.68, trunk_pts[-1, 2]])
    for bi in range(12):
        bt = bi / 11.0
        idx_b = min(n_t - 1, max(7, int((0.46 + 0.54 * bt) * (n_t - 1))))
        orig = trunk_pts[idx_b]
        tr = trunk_rad[idx_b]
        yaw = bi * 2.39996 + float(rng.uniform(-0.36, 0.36))
        is_dead = (bi == 7)
        blen = float(rng.uniform(1.45, 2.85)) * (height_m / 5.6) * (0.65 if is_dead else 1.0)
        steps = 7
        b_pts = np.zeros((steps, 3), dtype=np.float64)
        b_rads = np.zeros(steps, dtype=np.float64)
        horiz = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
        perp = np.array([-horiz[2], 0.0, horiz[0]])
        cur = orig + horiz * (tr * 0.52)
        sw = float(rng.uniform(-0.26, 0.26))
        rise0 = 0.44 + 0.28 * bt
        for k in range(steps):
            tk = k / (steps - 1)
            b_pts[k] = cur
            b_rads[k] = max(0.008 if is_dead else 0.015, tr * (0.38 if is_dead else 0.56) * ((1.0 - 0.82 * tk) ** 1.05))
            d = _normalize(horiz + perp * (sw * math.sin(math.pi * tk)) + np.array([0.0, rise0 + 0.34 * tk, 0.0]))
            cur = cur + d * (blen / (steps - 1))
        _add_watertight_bark_tube(wood, b_pts, b_rads, sides=7, tile_m=0.95, twist_rad=1.05)
        if is_dead:
            continue

        # Secondary forked woody sub-branches (4 smooth curved pts -> guaranteed 0 open edges across all seeds!)
        sub_tips = [b_pts[-1], b_pts[-2], b_pts[3]]
        for s_idx, s_orig in [(2, b_pts[2]), (4, b_pts[4])]:
            for side_s in (-1.0, 1.0):
                syaw = yaw + side_s * float(rng.uniform(0.45, 0.92))
                sh = _normalize(np.array([math.cos(syaw), float(rng.uniform(0.22, 0.48)), math.sin(syaw)]))
                slen = blen * float(rng.uniform(0.32, 0.48))
                s_pts = np.array([
                    s_orig,
                    s_orig + sh * (slen * 0.34) + np.array([0.0, 0.05, 0.0]),
                    s_orig + sh * (slen * 0.68) + np.array([0.0, 0.09, 0.0]),
                    s_orig + sh * slen + np.array([0.0, 0.11, 0.0]),
                ], dtype=np.float64)
                _add_watertight_bark_tube(wood, s_pts, np.array([b_rads[s_idx] * 0.68, b_rads[s_idx] * 0.50, b_rads[s_idx] * 0.32, 0.011]), sides=6, tile_m=0.85)
                sub_tips.append(s_pts[-1])
                sub_tips.append(s_pts[2])

        # Compact, tumbled, deeply-cupped 3D juniper scale-foliage micro-clusters (ZERO large flat paper wedges!)
        for tip_i, pad_p in enumerate(sub_tips):
            cnt = 9 if tip_i < 2 else 7
            sc_p = 0.68 if tip_i < 2 else 0.56
            for ci in range(cnt):
                ya = 2.0 * math.pi * ci / cnt + float(rng.uniform(-0.55, 0.55))
                fd = _normalize(np.array([math.cos(ya), float(rng.uniform(-0.32, 0.62)), math.sin(ya)]))
                off_j = np.array([float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.10, 0.14)), float(rng.uniform(-0.18, 0.18))])
                for ck in range(2):
                    roll = float(rng.uniform(0.45, 1.05)) * (1.0 if ck == 0 else -1.0)
                    up_h = _normalize(np.array([math.sin(roll) * (-fd[2]), math.cos(roll), math.sin(roll) * fd[0]]))
                    fl = float(rng.uniform(0.44, 0.72)) * sc_p * (height_m / 5.6)
                    _add_curved_foliage_frond(foliage, pad_p + off_j - fd * 0.10, fd, up_h, fl, fl * 0.86, 0, crown_center, 0.34, 0.42)

    wm = wood.build(f"UtahJuniper_s{seed}_Wood", wood_mat_idx)
    fm = foliage.build(f"UtahJuniper_s{seed}_Foliage", foliage_mat_idx)
    w_open = count_open_boundary_edges(wm.positions, wm.indices)
    return wm, fm, {"wood_tris": len(wm.indices) // 3, "foliage_tris": len(fm.indices) // 3, "wood_open_edges": w_open}


def build_3d_desert_sagebrush_mesh(variant: int, material_index: int, seed: int = 202) -> MeshAsset:
    """Delicate, upright feathery 3D silvery *Artemisia tridentata* sagebrush bush (36 fine narrow sprigs, zero flat paddles!)."""
    rng = np.random.default_rng(seed + variant * 83)
    fol = _MeshBuilder()
    center = np.array([0.0, 0.34, 0.0], dtype=np.float64)
    n_spr = 36
    for i in range(n_spr):
        yaw = 2.0 * math.pi * i / n_spr + float(rng.uniform(-0.35, 0.35))
        pitch = float(rng.uniform(0.35, 1.35))  # upright feathery sagebrush branches!
        fd = _normalize(np.array([math.cos(yaw), pitch, math.sin(yaw)]))
        fl = float(rng.uniform(0.32, 0.56))
        rad_o = float(rng.uniform(0.02, 0.22))
        orig = np.array([math.cos(yaw) * rad_o, float(rng.uniform(0.0, 0.14)), math.sin(yaw) * rad_o])
        for ck in range(2):
            roll = float(rng.uniform(0.38, 0.92)) * (1.0 if ck == 0 else -1.0)
            up_h = _normalize(np.array([math.sin(roll) * (-fd[2]), math.cos(roll), math.sin(roll) * fd[0]]))
            _add_curved_foliage_frond(fol, orig, fd, up_h, fl, fl * 0.62, 1, center, 0.26, 0.34)
    return fol.build(f"DesertSagebrush_v{variant}", material_index)


def build_3d_arroyo_reeds_mesh(variant: int, material_index: int, seed: int = 202) -> MeshAsset:
    """3D gracefully arching golden-olive desert arroyo sedge/rush tufts (dark rooted base -> sunlit golden tips)."""
    rng = np.random.default_rng(seed + variant * 109)
    ps, ns, uvs, cols, idxs = [], [], [], [], []
    v_off = 0
    for bi in range(58):
        ang = float(rng.uniform(0, 2.0 * math.pi))
        rad0 = float(rng.uniform(0.0, 0.14))
        ox, oz = math.cos(ang) * rad0, math.sin(ang) * rad0
        h_b = float(rng.uniform(0.28, 0.72))
        lean = float(rng.uniform(0.45, 1.05))
        wb = float(rng.uniform(0.0028, 0.0054))
        dx, dz = math.cos(ang), math.sin(ang)
        px, pz = -dz, dx
        is_straw = (rng.random() < 0.46)
        c_root = np.array([0.16, 0.15, 0.08] if is_straw else [0.10, 0.16, 0.07], dtype=np.float32)
        c_tip  = np.array([0.46, 0.37, 0.19] if is_straw else [0.22, 0.31, 0.14], dtype=np.float32) * float(rng.uniform(0.84, 1.15))
        n_seg = 6
        for s in range(n_seg):
            t = s / (n_seg - 1)
            r_out = lean * h_b * (t ** 1.32)
            y_s = h_b * (t - 0.46 * (t ** 2.15))
            hw = wb * (1.0 - 0.90 * (t ** 1.5))
            cx, cz = ox + dx * r_out, oz + dz * r_out
            col_s = c_root * (1.0 - t) + c_tip * t
            for side in (-1.0, 1.0):
                ps.append([cx + px * hw * side, y_s, cz + pz * hw * side])
                ns.append([dx * 0.45 + px * 0.2 * side, 0.85, dz * 0.45 + pz * 0.2 * side])
                uvs.append([0.0 if side < 0 else 1.0, 1.0 - t])
                cols.append([float(col_s[0]), float(col_s[1]), float(col_s[2]), 1.0])
        for s in range(n_seg - 1):
            a = v_off + s * 2
            idxs.extend([a, a + 1, a + 3, a, a + 3, a + 2])
        v_off += n_seg * 2
    n_arr = np.asarray(ns, dtype=np.float32)
    n_arr /= np.maximum(np.linalg.norm(n_arr, axis=1, keepdims=True), 1e-6)
    return MeshAsset(
        f"DesertArroyoReeds_v{variant}",
        np.asarray(ps, dtype=np.float32), n_arr, np.asarray(uvs, dtype=np.float32),
        np.asarray(idxs, dtype=np.uint32), material_index=material_index,
        colors=np.asarray(cols, dtype=np.float32),
    )


def _synth_redrock_mesa_horizon_pbr(state: RedRockWorldState, name: str = "NavajoHorizon_Mesas", res: int = 2048) -> PBRMaterialSpec:
    """2K World-Space Stratified Navajo Mesa & Butte PBR with desert varnish, cream caprock & warm Rayleigh haze."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = int(res)
    sz = float(state.horizon_size_m)
    half = sz * 0.5

    def _sstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
        t = ((x - float(e0)) / max(float(e1) - float(e0), 1e-5)).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    with torch.no_grad():
        elev = F.interpolate(torch.from_numpy(state.horizon_elev_m).to(dev)[None, None], size=(R, R), mode="bicubic", align_corners=True)[0, 0]
        cliff = F.interpolate(torch.from_numpy(state.horizon_cliff_mask).to(dev)[None, None], size=(R, R), mode="bilinear", align_corners=True)[0, 0].clamp(0, 1)
        cap = F.interpolate(torch.from_numpy(state.horizon_caprock_mask).to(dev)[None, None], size=(R, R), mode="bilinear", align_corners=True)[0, 0].clamp(0, 1)

        lin = torch.linspace(-half, half, R, device=dev)
        zz, xx = torch.meshgrid(lin, lin, indexing="ij")
        gen = torch.Generator(device=dev).manual_seed(state.seed + 909)
        fy = torch.fft.fftfreq(R, device=dev) * float(R)
        fx = torch.fft.rfftfreq(R, device=dev) * float(R)

        def _f_band(bands):
            acc = torch.zeros((R, R), device=dev); ws = 0.0
            for f_y, f_x, w in bands:
                spec = torch.fft.rfft2(torch.randn((R, R), generator=gen, device=dev))
                r2 = (fx[None, :] ** 2) / max(f_x * f_x, 1.0) + (fy[:, None] ** 2) / max(f_y * f_y, 1.0)
                filt = torch.exp(-0.5 * r2) * (1.0 - torch.exp(-2.5 * r2))
                filt[0, 0] = 0.0
                fld = torch.fft.irfft2(spec * filt, s=(R, R))
                fld = (fld - fld.mean()) / fld.std().clamp_min(1e-5)
                acc = acc + w * fld; ws += w * w
            return acc / math.sqrt(max(ws, 1e-5))

        macro = _f_band([(14.0, 16.0, 0.50), (42.0, 48.0, 0.32), (110.0, 120.0, 0.18)])
        scrub = _f_band([(65.0, 65.0, 0.55), (165.0, 165.0, 0.45)])

        # Rich sun-baked Colorado Plateau stratified geological bands (indexed by true elevation -> zero vertical cliff stretch!)
        strata1 = 0.5 + 0.5 * torch.sin(elev * 0.19 + 0.28 * macro)
        strata2 = 0.5 + 0.5 * torch.sin(elev * 0.58 - 0.18 * macro)
        strata3 = 0.5 + 0.5 * torch.sin(elev * 1.45)

        c_basin = torch.tensor([0.215, 0.098, 0.052], device=dev)   # warm red-earth desert floor
        c_scrub = torch.tensor([0.075, 0.096, 0.055], device=dev)   # arid sage/juniper desert scrub
        c_mahog = torch.tensor([0.195, 0.052, 0.028], device=dev)   # deep Chinle/Wingate mahogany-red cliff band
        c_terra = torch.tensor([0.295, 0.088, 0.042], device=dev)   # iconic Monument Valley vermilion-terracotta
        c_ochre = torch.tensor([0.385, 0.172, 0.078], device=dev)   # sunlit golden-ochre Navajo sandstone band
        c_buff  = torch.tensor([0.445, 0.295, 0.178], device=dev)   # warm sandstone caprock rim (never bleached white!)
        c_varn  = torch.tensor([0.058, 0.036, 0.032], device=dev)   # dark iron-manganese desert varnish streaks

        cliff_col = torch.lerp(c_mahog, c_terra, _sstep(0.15, 0.78, strata1)[..., None])
        cliff_col = torch.lerp(cliff_col, c_ochre, (_sstep(0.45, 0.92, strata2) * 0.72)[..., None])
        cliff_col = torch.lerp(cliff_col, c_buff, (_sstep(0.76, 0.98, strata3) * 0.42)[..., None])
        varnish_m = _sstep(0.55, 1.48, macro) * cliff * 0.46
        cliff_col = torch.lerp(cliff_col, c_varn, varnish_m[..., None])

        basin_col = torch.lerp(c_basin, c_scrub, (_sstep(0.15, 1.25, scrub) * 0.42)[..., None])
        alb = torch.lerp(basin_col, cliff_col, cliff[..., None])
        cap_col = torch.lerp(c_ochre, c_buff, 0.45)
        cap_col = torch.lerp(cap_col, c_scrub, (_sstep(0.35, 1.35, scrub) * 0.26)[..., None])
        alb = torch.lerp(alb, cap_col, (cap * 0.85)[..., None])

        # Light dry-desert aerial perspective ONLY (engine physical sky + fog handles atmospheric depth without washing out red rock!)
        dist_m = torch.sqrt(xx * xx + zz * zz + 1e-4)
        haze_w = (1.0 - torch.exp(-0.00022 * (dist_m - 360.0).clamp_min(0.0))).clamp(0.0, 0.14)
        c_haze = torch.tensor([0.245, 0.195, 0.225], device=dev)
        alb = torch.lerp(alb, c_haze, haze_w[..., None]).clamp(0.015, 0.72)

        h_det = 1.05 * strata1 * cliff + 0.72 * strata2 * cliff + 0.35 * strata3 * cliff + 0.45 * macro
        hp = F.pad(h_det[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        dnx = (-(hp[1:-1, 2:] - hp[1:-1, :-2]) * 0.35).clamp(-0.45, 0.45)
        dny = ( (hp[2:, 1:-1] - hp[:-2, 1:-1]) * 0.35).clamp(-0.45, 0.45)
        dnz = torch.ones_like(dnx)
        il = torch.rsqrt(dnx * dnx + dny * dny + dnz * dnz)
        nrm = torch.stack([dnx * il * 0.5 + 0.5, dny * il * 0.5 + 0.5, dnz * il * 0.5 + 0.5], dim=-1)

        ao = (0.96 - 0.30 * varnish_m).clamp(0.55, 1.0)
        rgh = (0.91 - 0.14 * varnish_m).clamp(0.72, 0.96)

        alb_u8 = (alb.pow(1.0 / 2.2) * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
        nrm_u8 = (nrm * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
        orm_u8 = torch.stack([(ao * 255.0).to(torch.uint8), (rgh * 255.0).to(torch.uint8), torch.zeros((R, R), dtype=torch.uint8, device=dev)], dim=-1).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return PBRMaterialSpec(
        name=name,
        base_color_png=_png_bytes(Image.fromarray(alb_u8, mode="RGB")),
        normal_png=_png_bytes(Image.fromarray(nrm_u8, mode="RGB")),
        orm_png=_png_bytes(Image.fromarray(orm_u8, mode="RGB")),
        normal_scale=0.62, ao_strength=0.84,
    )


def _load_tier_a_sculpt_npz(npz_path: Path, name: str, material_index: int, *, use_vcol: bool = True) -> tuple[MeshAsset, int]:
    d = np.load(npz_path)
    pos = d["positions"].astype(np.float32)
    nrm = d["normals"].astype(np.float32)
    uvs = d["uvs"].astype(np.float32)
    idx = d["indices"].astype(np.uint32)
    cols = d["colors"].astype(np.float32) if (use_vcol and "colors" in d) else None
    oe = count_open_boundary_edges(pos, idx)
    return MeshAsset(name, pos, nrm, uvs, idx, material_index=material_index, colors=cols), oe


def _build_utah_juniper_from_vdb(
    vdb_info: dict[str, Any],
    *,
    variant: int,
    seed: int,
    wood_mat_idx: int,
    foliage_mat_idx: int,
) -> tuple[MeshAsset, MeshAsset, dict[str, Any]]:
    """Combine Blender 4.5 OpenVDB multi-stranded gnarled trunk + 4-level recursive crooked twig filigree + scaly juniper canopy!"""
    rng = np.random.default_rng(seed + variant * 89)
    d = np.load(vdb_info["npz"])
    v_pos = d["positions"].astype(np.float32)
    v_nrm = d["normals"].astype(np.float32)
    v_uv = d["uvs"].astype(np.float32)
    v_idx = d["indices"].astype(np.uint32)

    twigs = _MeshBuilder()
    foliage = _MeshBuilder()
    anchors = vdb_info.get("bough_anchors", [])

    # Estimate crown centroid for natural outward hemispherical leaf-normal shading
    if anchors:
        pts_a = np.array([a["pos_yup"] for a in anchors], dtype=np.float64)
        crown_center = np.mean(pts_a, axis=0) + np.array([0.0, 0.35, 0.0])
    else:
        crown_center = np.array([0.0, 3.4, 0.0])

    def _grow_crooked_limb(
        orig: np.ndarray,
        base_dir: np.ndarray,
        r0: float,
        length: float,
        level: int,
    ) -> None:
        # Smooth organic crooked 4-point limb (monotonic forward progression -> guaranteed 0 open edges!)
        steps = 4
        pts = np.zeros((steps, 3), dtype=np.float64)
        rads = np.zeros(steps, dtype=np.float64)
        cur = orig.copy()
        d_cur = _normalize(base_dir)
        for k in range(steps):
            tk = k / (steps - 1)
            pts[k] = cur
            rads[k] = max(0.0095, r0 * ((1.0 - 0.60 * tk) ** 0.9))
            jitter = np.array([float(rng.uniform(-0.24, 0.24)), float(rng.uniform(-0.04, 0.28)), float(rng.uniform(-0.24, 0.24))])
            d_next = _normalize(d_cur + jitter * 0.42)
            if float(np.dot(d_next, d_cur)) < 0.5:
                d_next = d_cur
            d_cur = d_next
            cur = cur + d_cur * (length / (steps - 1))
        _add_watertight_bark_tube(twigs, pts, rads, sides=6, tile_m=0.80)

        if level > 0:
            n_ch = 2
            for ci in range(n_ch):
                attach = pts[2] if (ci == 0 and level == 2) else pts[-1]
                yaw_off = (-0.65 if ci == 0 else 0.65) + float(rng.uniform(-0.30, 0.30))
                cy, sy = math.cos(yaw_off), math.sin(yaw_off)
                rot_d = np.array([d_cur[0] * cy - d_cur[2] * sy, max(0.10, d_cur[1] + float(rng.uniform(0.0, 0.34))), d_cur[0] * sy + d_cur[2] * cy])
                _grow_crooked_limb(attach, _normalize(rot_d), rads[-1] * 0.85, length * float(rng.uniform(0.56, 0.76)), level - 1)

        # Cohesive, sweeping dappled juniper umbrella foliage woven organically along BOTH mid-limbs (L1) & outer tips (L0)!
        # (Eliminates bare arms holding isolated tip pompoms — gnarled branches weave naturally through sunlit olive foliage!)
        if level <= 1:
            n_cl = 4 if level == 0 else 2
            pads = (pts[-1], pts[2]) if level == 0 else (pts[2],)
            for pad_p in pads:
                for ci in range(n_cl):
                    ya = 2.0 * math.pi * ci / n_cl + float(rng.uniform(-0.50, 0.50))
                    fd = _normalize(np.array([math.cos(ya), float(rng.uniform(-0.18, 0.52)), math.sin(ya)]))
                    off_j = np.array([float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.06, 0.12)), float(rng.uniform(-0.14, 0.14))])
                    for ck in range(2):
                        roll = float(rng.uniform(0.42, 0.96)) * (1.0 if ck == 0 else -1.0)
                        up_h = _normalize(np.array([math.sin(roll) * (-fd[2]), math.cos(roll), math.sin(roll) * fd[0]]))
                        fl = float(rng.uniform(0.42, 0.68)) * (1.04 if level == 0 else 0.92)
                        _add_curved_foliage_frond(foliage, pad_p + off_j - fd * 0.08, fd, up_h, fl, fl * 0.84, 0, crown_center, 0.30, 0.36)

    # Spawn graceful crooked secondary -> tertiary -> fine dark twig filigree from every sculpted VDB bough!
    for anc in anchors:
        p0 = np.array(anc["pos_yup"], dtype=np.float64)
        d0 = _normalize(np.array(anc["dir_yup"], dtype=np.float64))
        rad = float(anc["radius_m"])
        n_fork = 2 if anc.get("is_tip", False) else 1
        for fi in range(n_fork):
            ang = ((fi - 0.5) * 0.85 if n_fork == 2 else float(rng.uniform(-0.55, 0.55))) + float(rng.uniform(-0.25, 0.25))
            ca, sa = math.cos(ang), math.sin(ang)
            fd = _normalize(np.array([d0[0] * ca - d0[2] * sa, max(0.14, d0[1] + float(rng.uniform(0.02, 0.36))), d0[0] * sa + d0[2] * ca]))
            llen = float(rng.uniform(0.68, 1.15)) if anc.get("is_tip", False) else float(rng.uniform(0.55, 0.92))
            _grow_crooked_limb(p0, fd, max(0.020, rad * 0.68), llen, level=2)

    tw_m = twigs.build(f"UtahJuniperVDB_v{variant}_Twigs", wood_mat_idx)
    # Merge VDB sculpted trunk + recursive crooked twig filigree into ONE clean watertight wood mesh!
    off_v = len(v_pos)
    all_p = np.concatenate([v_pos, tw_m.positions], axis=0)
    all_n = np.concatenate([v_nrm, tw_m.normals], axis=0)
    all_u = np.concatenate([v_uv, tw_m.uvs], axis=0)
    all_i = np.concatenate([v_idx, tw_m.indices + np.uint32(off_v)], axis=0)
    wm = MeshAsset(f"UtahJuniperVDB_v{variant}_Wood", all_p, all_n, all_u, all_i, material_index=wood_mat_idx)
    fm = foliage.build(f"UtahJuniperVDB_v{variant}_Foliage", foliage_mat_idx)
    oe = count_open_boundary_edges(wm.positions, wm.indices)
    return wm, fm, {"wood_tris": len(wm.indices) // 3, "foliage_tris": len(fm.indices) // 3, "wood_open_edges": oe}


def build_3d_woody_sagebrush_pair(
    variant: int,
    wood_mat_idx: int,
    foliage_mat_idx: int,
    seed: int = 202,
) -> tuple[MeshAsset, MeshAsset, int]:
    """Real 3D woody-stemmed desert *Artemisia tridentata* sagebrush bush (22 pale-silver gnarled woody stems + 44 feathery sprigs!)."""
    rng = np.random.default_rng(seed + variant * 83)
    wood = _MeshBuilder()
    fol = _MeshBuilder()
    center = np.array([0.0, 0.36, 0.0], dtype=np.float64)

    n_stems = 22
    for i in range(n_stems):
        yaw = 2.0 * math.pi * i / n_stems + float(rng.uniform(-0.28, 0.28))
        pitch = float(rng.uniform(0.38, 1.25))
        dx, dz = math.cos(yaw), math.sin(yaw)
        slen = float(rng.uniform(0.38, 0.72))
        ox, oz = dx * float(rng.uniform(0.02, 0.14)), dz * float(rng.uniform(0.02, 0.14))
        sw = float(rng.uniform(-0.10, 0.10))
        px, pz = -dz, dx
        pts = np.array([
            [ox, -0.04, oz],
            [ox + dx * slen * 0.36 + px * sw, slen * 0.32 * pitch, oz + dz * slen * 0.36 + pz * sw],
            [ox + dx * slen * 0.70 - px * sw * 0.5, slen * 0.64 * pitch, oz + dz * slen * 0.70 - pz * sw * 0.5],
            [ox + dx * slen, slen * 0.92 * pitch, oz + dz * slen],
        ], dtype=np.float64)
        _add_watertight_bark_tube(wood, pts, np.array([0.011, 0.0085, 0.006, 0.0035]), sides=6, tile_m=0.55)
        # Attach dense feathery silver-sage leaf sprigs directly along the real 3D woody branch tips!
        for tip in (pts[2], pts[3]):
            fd = _normalize(np.array([dx + float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.35, 1.15)), dz + float(rng.uniform(-0.35, 0.35))]))
            fl = float(rng.uniform(0.28, 0.46))
            for ck in range(2):
                roll = float(rng.uniform(0.42, 0.95)) * (1.0 if ck == 0 else -1.0)
                up_h = _normalize(np.array([math.sin(roll) * (-fd[2]), math.cos(roll), math.sin(roll) * fd[0]]))
                _add_curved_foliage_frond(fol, tip - fd * 0.05, fd, up_h, fl, fl * 0.62, 1, center, 0.24, 0.30)

    wm = wood.build(f"DesertSagebrush_v{variant}_Wood", wood_mat_idx)
    fm = fol.build(f"DesertSagebrush_v{variant}_Foliage", foliage_mat_idx)
    return wm, fm, count_open_boundary_edges(wm.positions, wm.indices)


@dataclass
class RedRockBuildResult:
    glb_path: Path
    metrics: dict[str, Any]


def build_redrock_canyon_world(
    state: RedRockWorldState,
    out_dir: Path,
    *,
    matsynth_dir: Path | None = None,
    sculpt_dir: Path | None = None,
    mat_res: int = 2048,
) -> RedRockBuildResult:
    """Assemble full 256 m Red-Rock Navajo Canyon + 2 km Monument-Valley Mesa GLB for `cybrvybe-engine`."""
    t0 = time.perf_counter()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = state.seed
    rng = np.random.default_rng(seed + 55)

    synth_dir = matsynth_dir if matsynth_dir is not None else (out_dir.parent / "biome2_redrock_mats")
    mat_packs, bot_pack = synthesize_redrock_material_suite(synth_dir, res=mat_res, seed=seed + 400, reuse=True)

    # Load or auto-sculpt Tier-A Blender 4.5 LTS OpenVDB redrock kits (flagstones, talus, Wingate cliffs & gnarled VDB Utah Juniper!)
    sc_dir = (sculpt_dir if sculpt_dir is not None else (out_dir.parent / "biome2_redrock_sculpts")).resolve()
    sc_json = sc_dir / "_blender_redrock_sculpt_result.json"
    if not sc_json.exists():
        sc_dir.mkdir(parents=True, exist_ok=True)
        run_blender_script(Path(__file__).with_name("_blender_redrock_sculpt.py"), {"out_dir": str(sc_dir), "seed": seed}, sc_dir, timeout_s=300)
    sculpts = json.loads(sc_json.read_text(encoding="utf-8"))

    # 1. Pure-Code Extended PBR Materials (triplanar Wingate sandstone + 3 solid single-mineral river stones + triplanar VDB bark + triplanar mesas!)
    mat_sandstone_rock = pack_to_pbr_spec(
        mat_packs["navajo_sandstone_strata"], "NavajoSandstone_CliffRock",
        normal_scale=0.88, ao_strength=0.86, pom_depth=0.014,
        extra={
            "triplanar": True, "triplanarScale": 0.16, "triplanarSharpness": 8.0, "stochasticTile": False,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.68,
            "layerTopMaterial": "DesertWindSand_Ripples",
            "topSlopeMin": 0.72, "topSlopeMax": 0.94,
        },
    )
    mat_sand = pack_to_pbr_spec(
        mat_packs["desert_wind_sand"], "DesertWindSand_Ripples",
        normal_scale=0.68, ao_strength=0.70, pom_depth=0.006,
        extra={"triplanar": True, "triplanarScale": 0.65, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_arroyo_bed = pack_to_pbr_spec(
        mat_packs["arroyo_desert_cobbles"], "NavajoArroyo_StreamBed",
        normal_scale=0.88, ao_strength=0.82, pom_depth=0.012,
        extra={"triplanar": True, "triplanarScale": 1.35, "triplanarSharpness": 4.5, "stochasticTile": False},
    )
    mat_canyon_terrain = pack_to_pbr_spec(
        mat_packs["navajo_sandstone_strata"], "RedRockCanyon_Terrain",
        normal_scale=0.84, ao_strength=0.84, pom_depth=0.012,
        extra={
            "triplanar": True, "triplanarScale": 0.14, "triplanarSharpness": 8.0, "stochasticTile": False,
            "vcolMasks": True, "heightBlend": True, "heightBlendContrast": 0.64,
            "layerTopMaterial": "DesertWindSand_Ripples",
            "layerMacroMaterial": "NavajoArroyo_StreamBed",
            "topSlopeMin": 0.66, "topSlopeMax": 0.92,
            "macroBreakup": True, "macroBreakupStrength": 0.24, "layerMacroScale": 0.22,
        },
    )
    mat_juniper_bark = pack_to_pbr_spec(
        mat_packs["utah_juniper_bark"], "UtahJuniper_ShreddedBark",
        normal_scale=1.18, ao_strength=0.90, pom_depth=0.016,
        extra={"triplanar": True, "triplanarScale": 1.15, "triplanarSharpness": 5.5, "stochasticTile": False, "macroBreakup": True, "macroBreakupStrength": 0.08},
    )
    mat_driftwood = pack_to_pbr_spec(
        mat_packs["utah_juniper_bark"], "DesertDriftwood_Silver",
        normal_scale=1.10, ao_strength=0.88, pom_depth=0.014,
        base_color_factor=(0.98, 0.96, 0.92, 1.0),
        extra={"triplanar": True, "triplanarScale": 1.25, "stochasticTile": False},
    )
    mat_desert_foliage = PBRMaterialSpec(
        name="DesertOasis_JuniperSageFoliage",
        base_color_png=bot_pack.albedo_rgba_png, normal_png=bot_pack.normal_png, orm_png=bot_pack.orm_png,
        base_color_factor=(1.0, 1.0, 1.0, 1.0), normal_scale=1.10, ao_strength=0.84,
        alpha_mode="MASK", alpha_cutoff=0.40, double_sided=True,
        cybr_surface={"thinTranslucency": 0.26},
    )
    mat_reeds = PBRMaterialSpec(
        name="DesertArroyo_GoldenReeds",
        base_color_factor=(0.94, 0.92, 0.84, 1.0), roughness_factor=0.52, metallic_factor=0.0,
        double_sided=True, cybr_surface={"thinTranslucency": 0.34},
    )
    mat_water = PBRMaterialSpec(
        name="ArroyoOasis_EmeraldWater",
        normal_png=_make_calm_oasis_normal_png(512, seed=seed + 17),
        base_color_factor=(0.94, 0.96, 0.95, 1.0),
        roughness_factor=0.026, metallic_factor=0.0, normal_scale=0.165,
        transmission=1.0, ior=1.333,
        attenuation_color=(0.46, 0.56, 0.42), attenuation_distance=1.65,
        double_sided=True,
    )
    mat_horizon = pack_to_pbr_spec(
        mat_packs["navajo_sandstone_strata"], "NavajoHorizon_Mesas",
        normal_scale=1.02, ao_strength=0.88, pom_depth=0.0,
        base_color_factor=(0.94, 0.90, 0.86, 1.0),
        extra={
            "triplanar": True, "triplanarScale": 0.026, "triplanarSharpness": 8.0, "stochasticTile": False,
            "layerTopMaterial": "DesertWindSand_Ripples",
            "topSlopeMin": 0.62, "topSlopeMax": 0.88,
            "macroBreakup": True, "macroBreakupStrength": 0.26,
        },
    )
    # 3 INDIVIDUAL SOLID SINGLE-MINERAL RIVER STONE MATERIALS (NEVER a multi-pebble sheet on a single cobble!)
    mat_stone_buff = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_WarmBuff",
        normal_scale=0.82, ao_strength=0.78, pom_depth=0.0,
        base_color_factor=(0.96, 0.88, 0.76, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )
    mat_stone_rust = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_TerracottaRock",
        normal_scale=0.86, ao_strength=0.80, pom_depth=0.0,
        base_color_factor=(0.76, 0.52, 0.42, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )
    mat_stone_grey = pack_to_pbr_spec(
        mat_packs["single_river_stone"], "RiverStone_RiverGrey",
        normal_scale=0.80, ao_strength=0.78, pom_depth=0.0,
        base_color_factor=(0.66, 0.65, 0.63, 1.0),
        extra={"triplanar": True, "triplanarScale": 2.4, "triplanarSharpness": 4.0, "stochasticTile": False},
    )

    materials = [
        mat_canyon_terrain,   # 0
        mat_sand,             # 1
        mat_arroyo_bed,       # 2
        mat_sandstone_rock,   # 3
        mat_juniper_bark,     # 4
        mat_driftwood,        # 5
        mat_desert_foliage,   # 6
        mat_reeds,            # 7
        mat_water,            # 8
        mat_horizon,          # 9
        mat_stone_buff,       # 10
        mat_stone_rust,       # 11
        mat_stone_grey,       # 12
    ]

    meshes: list[MeshAsset] = []
    instances: list[MeshInstance] = []

    def _gy(x: float, z: float) -> float:
        return float(state.sample_field(state.elev_m, x, z))

    # 2. Concentrated 256 m Red-Rock Canyon Terrain Mesh
    gn = 320
    half = state.valley_size_m * 0.5
    s = np.linspace(-1.0, 1.0, gn, dtype=np.float32)
    w = (0.14 * s + 0.86 * np.sign(s) * np.power(np.abs(s), 2.4)).astype(np.float32)
    xs_1d = (w * half).astype(np.float32)
    zs_1d = (w * half).astype(np.float32)
    xx, zz = np.meshgrid(xs_1d, zs_1d, indexing="xy")
    yy = state.sample_field(state.elev_m, xx, zz)
    pos = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    uv = np.stack([(xx.ravel() + half) / 1.4, (zz.ravel() + half) / 1.4], axis=1)
    r = np.arange(gn - 1, dtype=np.uint32); c = np.arange(gn - 1, dtype=np.uint32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * gn + cc).ravel()
    idx = np.concatenate([np.stack([v00, v00 + gn, v00 + gn + 1], axis=1), np.stack([v00, v00 + gn + 1, v00 + 1], axis=1)], axis=0).ravel().astype(np.uint32)
    nrm = np.zeros_like(pos, dtype=np.float64); tm = idx.reshape(-1, 3)
    fn = np.cross(pos[tm[:, 1]] - pos[tm[:, 0]], pos[tm[:, 2]] - pos[tm[:, 0]])
    np.add.at(nrm, tm[:, 0], fn); np.add.at(nrm, tm[:, 1], fn); np.add.at(nrm, tm[:, 2], fn)
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    sand_f = state.sample_field(state.sand_mask, xx.ravel(), zz.ravel())
    wy_f = state.sample_field(state.water_y_m, xx.ravel(), zz.ravel())
    wet_f = np.clip((0.32 - (yy.ravel() - wy_f)) / 0.28, 0.0, 1.0)
    t_cols = np.stack([np.zeros_like(sand_f), sand_f, wet_f, np.ones_like(sand_f)], axis=1).astype(np.float32)
    meshes.append(MeshAsset("RedRockCanyonTerrain_256m", pos, nrm, uv.astype(np.float32), idx, material_index=0, colors=t_cols))

    # 3. 2 km Monument-Valley / Zion Stratified Mesa Horizon Mesh (512x512 concentrated on Hero Cathedral Mesa & Sentinel Butte!)
    hgn = 512
    hsz = state.horizon_size_m; hhalf = hsz * 0.5
    sx_h = np.linspace(-1.0, 1.0, hgn, dtype=np.float32)
    wx_h = (0.42 * sx_h + 0.58 * np.sign(sx_h) * np.power(np.abs(sx_h), 1.9)).astype(np.float32)
    lx_h = (wx_h * hhalf).astype(np.float32)
    tz_h = np.linspace(0.0, 1.0, hgn, dtype=np.float32)
    lz_h = (-hhalf + hsz * np.power(tz_h, 1.35)).astype(np.float32)
    hx, hz = np.meshgrid(lx_h, lz_h, indexing="xy")
    hy_h = state.sample_field(state.horizon_elev_m, hx, hz, size_m=hsz)
    r_box = np.maximum(np.abs(hx), np.abs(hz))
    hy_v = state.sample_field(state.elev_m, np.clip(hx, -half, half), np.clip(hz, -half, half))
    sw = np.clip((r_box - (half - 2.0)) / 16.0, 0.0, 1.0)
    sw = sw * sw * (3.0 - 2.0 * sw)
    hy = (hy_v * (1.0 - sw) + hy_h * sw - 0.12 * np.clip((half - 0.5 - r_box) / 5.0, 0.0, 1.0)).astype(np.float32)
    hpos = np.stack([hx.ravel(), hy.ravel(), hz.ravel()], axis=1)
    huv = np.stack([(hx.ravel() + hhalf) / hsz, (hz.ravel() + hhalf) / hsz], axis=1).astype(np.float32)
    rh = np.arange(hgn - 1, dtype=np.uint32); ch = np.arange(hgn - 1, dtype=np.uint32)
    rrh, cch = np.meshgrid(rh, ch, indexing="ij")
    qx = 0.25 * (hx[:-1, :-1] + hx[:-1, 1:] + hx[1:, :-1] + hx[1:, 1:])
    qz = 0.25 * (hz[:-1, :-1] + hz[:-1, 1:] + hz[1:, :-1] + hz[1:, 1:])
    keep = (np.maximum(np.abs(qx), np.abs(qz)) >= (half - 6.0)).ravel()
    hv00 = (rrh * hgn + cch).ravel()[keep]
    hidx = np.concatenate([np.stack([hv00, hv00 + hgn, hv00 + hgn + 1], axis=1), np.stack([hv00, hv00 + hgn + 1, hv00 + 1], axis=1)], axis=0).ravel().astype(np.uint32)
    hnrm = np.zeros_like(hpos, dtype=np.float64); htm = hidx.reshape(-1, 3)
    hfn = np.cross(hpos[htm[:, 1]] - hpos[htm[:, 0]], hpos[htm[:, 2]] - hpos[htm[:, 0]])
    np.add.at(hnrm, htm[:, 0], hfn); np.add.at(hnrm, htm[:, 1], hfn); np.add.at(hnrm, htm[:, 2], hfn)
    hl = np.linalg.norm(hnrm, axis=1, keepdims=True)
    hnrm = np.where(hl > 1e-8, hnrm / np.maximum(hl, 1e-8), np.array([[0, 1, 0]])).astype(np.float32)
    meshes.append(MeshAsset("NavajoMesaHorizon_2km", hpos, hnrm, huv, hidx, material_index=9))

    # 4. Mirror-Reflective Emerald Oasis Water Ribbon (edges tucked deeply under red-rock sandbanks -> zero edge seam!)
    wnx, wnz = 32, 240
    wzs = np.linspace(-half * 0.98, half * 0.98, wnz, dtype=np.float32)
    wus = np.linspace(-1.0, 1.0, wnx, dtype=np.float32)
    wpts, wuvs = [], []
    for z in wzs:
        xc = float(arroyo_creek_center_x(float(z)))
        wy = float(arroyo_creek_water_y(float(z)))
        for u in wus:
            x = xc + float(u) * 3.85
            rip = 0.0014 * math.sin(1.6 * x + 2.2 * float(z)) * math.cos(1.2 * float(z))
            tuck = 1.45 * (max(0.0, (abs(float(u)) - 0.44) / 0.56) ** 2)
            wpts.append([x, wy + rip - tuck, float(z)])
            wuvs.append([float(u) * 1.9, float(z) * 0.45])
    wpos = np.asarray(wpts, dtype=np.float32)
    wtris = []
    for iz in range(wnz - 1):
        for ix in range(wnx - 1):
            a = iz * wnx + ix
            wtris.extend([a, a + wnx, a + wnx + 1, a, a + wnx + 1, a + 1])
    widx = np.asarray(wtris, dtype=np.uint32)
    wnrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(wpos), 1))
    meshes.append(MeshAsset("ArroyoOasisWater_256m", wpos, wnrm, np.asarray(wuvs, dtype=np.float32), widx, material_index=8))

    # 5. Tier-A Blender OpenVDB Flagstones, Talus Monoliths, Wingate Cliff Bastions, Single-Mineral Cobbles, VDB Utah Junipers & 3D Woody Sagebrush!
    open_edges_total = 0
    flag_ids, talus_ids, cliff_ids = [], [], []
    for v in range(3):
        fm, oe1 = _load_tier_a_sculpt_npz(Path(sculpts["flagstones"][v]["npz"]), f"WingateFlagstone_v{v}", material_index=3)
        fm.translation = (0.0, -500.0, 0.0); fm.scale = (0.001, 0.001, 0.001)
        flag_ids.append(len(meshes)); meshes.append(fm); open_edges_total += oe1

        tm_s, oe2 = _load_tier_a_sculpt_npz(Path(sculpts["talus"][v]["npz"]), f"WingateTalus_v{v}", material_index=3)
        tm_s.translation = (0.0, -500.0, 0.0); tm_s.scale = (0.001, 0.001, 0.001)
        talus_ids.append(len(meshes)); meshes.append(tm_s); open_edges_total += oe2

        cm_s, oe3 = _load_tier_a_sculpt_npz(Path(sculpts["cliffs"][v]["npz"]), f"WingateCliffBastion_v{v}", material_index=3)
        cm_s.translation = (0.0, -500.0, 0.0); cm_s.scale = (0.001, 0.001, 0.001)
        cliff_ids.append(len(meshes)); meshes.append(cm_s); open_edges_total += oe3

    # 9 Individual Solid Single-Mineral River Stone Meshes (3 irregular shapes x 3 mineral colors: Buff, Terracotta, RiverGrey!)
    cob_ids: list[list[int]] = [[], [], []]
    for min_i, mat_i in enumerate((10, 11, 12)):
        for v in range(3):
            cm, oe_c = build_stratified_sandstone_rock_mesh(v, is_slab=False, is_cobble=True, material_index=mat_i, seed=seed + 90 + min_i * 17)
            cm.name = f"RiverStone_m{min_i}_v{v}"
            cm.translation = (0.0, -500.0, 0.0); cm.scale = (0.001, 0.001, 0.001)
            cob_ids[min_i].append(len(meshes)); meshes.append(cm); open_edges_total += oe_c

    for sl in state.slabs:
        sx, sz = float(sl["x"]), float(sl["z"])
        kind = sl.get("kind", "flagstone")
        pool = cliff_ids if kind == "cliff" else (talus_ids if kind == "talus" else flag_ids)
        instances.append(MeshInstance(sl["name"], pool[int(sl["var"]) % 3], translation=(sx, _gy(sx, sz) + float(sl["bury"]), sz), rotation=_quat_from_euler_yxz(float(sl["yaw"]), float(sl["pit"]), float(sl["rol"])), scale=tuple(float(k) for k in sl["scale"])))
    for bl in state.boulders:
        bx, bz = float(bl["x"]), float(bl["z"])
        instances.append(MeshInstance(bl["name"], talus_ids[int(bl["var"]) % 3], translation=(bx, _gy(bx, bz) + float(bl["bury"]), bz), rotation=_quat_from_euler_yxz(float(bl["yaw"]), float(bl["pit"]), float(bl["rol"])), scale=tuple(float(k) for k in bl["scale"])))
    for ci, cb in enumerate(state.cobbles):
        cx, cz = float(cb["x"]), float(cb["z"])
        sc = float(cb["scale"])
        mi = int(cb.get("mineral", ci % 3)) % 3
        instances.append(MeshInstance(f"RiverStone_{ci:04d}", cob_ids[mi][int(cb["variant"]) % 3], translation=(cx, _gy(cx, cz) + 0.14 * sc, cz), rotation=_quat_from_euler_yxz(float(cb["yaw"]), float(cb["pit"]), float(cb["rol"])), scale=(sc * 1.05, sc * 0.68, sc * 0.90)))

    # Tier-A Blender OpenVDB Multi-Stranded Twisted Gnarled Utah Junipers + 4-Level Recursive Crooked Twigs!
    jun_ids: list[tuple[int, int]] = []
    for ji in range(2):
        jw, jf, jm = _build_utah_juniper_from_vdb(sculpts["junipers"][ji], variant=ji, seed=seed + 300 + ji * 37, wood_mat_idx=4, foliage_mat_idx=6)
        open_edges_total += int(jm["wood_open_edges"])
        jw.translation = (0.0, -500.0, 0.0); jw.scale = (0.001, 0.001, 0.001)
        jf.translation = (0.0, -500.0, 0.0); jf.scale = (0.001, 0.001, 0.001)
        wi = len(meshes); meshes.append(jw); fi = len(meshes); meshes.append(jf)
        jun_ids.append((wi, fi))
    for j in state.junipers:
        jx, jz = float(j["x"]), float(j["z"])
        sc = float(j["scale"])
        jq = _quat_from_euler_yxz(float(j["yaw"]), float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)))
        wi, fi = jun_ids[0 if j["name"] == "HeroUtahJuniper" else (int(j["arch"]) % 2)]
        instances.append(MeshInstance(f"{j['name']}_Wood", wi, translation=(jx, _gy(jx, jz) - 0.10, jz), rotation=jq, scale=(sc, sc, sc)))
        instances.append(MeshInstance(f"{j['name']}_Foliage", fi, translation=(jx, _gy(jx, jz) - 0.10, jz), rotation=jq, scale=(sc, sc, sc)))

    # Real 3D Woody-Stemmed Desert Sagebrush Bushes (wood skeleton + feathery silver foliage!)
    sage_ids: list[tuple[int, int]] = []
    for vi in range(3):
        sw_m, sf_m, oe_s = build_3d_woody_sagebrush_pair(vi, wood_mat_idx=5, foliage_mat_idx=6, seed=seed)
        open_edges_total += oe_s
        sw_m.translation = (0.0, -500.0, 0.0); sw_m.scale = (0.001, 0.001, 0.001)
        sf_m.translation = (0.0, -500.0, 0.0); sf_m.scale = (0.001, 0.001, 0.001)
        swi = len(meshes); meshes.append(sw_m); sfi = len(meshes); meshes.append(sf_m)
        sage_ids.append((swi, sfi))
    for si, sb in enumerate(state.sagebrush):
        sx, sz = float(sb["x"]), float(sb["z"])
        sc = float(sb["scale"])
        sq = _quat_from_euler_yxz(float(sb["yaw"]))
        swi, sfi = sage_ids[int(sb["variant"]) % 3]
        instances.append(MeshInstance(f"DesertSage_{si:03d}_Wood", swi, translation=(sx, _gy(sx, sz) - 0.03, sz), rotation=sq, scale=(sc, sc, sc)))
        instances.append(MeshInstance(f"DesertSage_{si:03d}_Foliage", sfi, translation=(sx, _gy(sx, sz) - 0.03, sz), rotation=sq, scale=(sc, sc, sc)))

    reed_ids = []
    for vi in range(4):
        rm = build_3d_arroyo_reeds_mesh(vi, material_index=7, seed=seed)
        rm.translation = (0.0, -500.0, 0.0); rm.scale = (0.001, 0.001, 0.001)
        reed_ids.append(len(meshes)); meshes.append(rm)
    for ri, rd in enumerate(state.reeds):
        rx, rz = float(rd["x"]), float(rd["z"])
        sc = float(rd["scale"])
        instances.append(MeshInstance(f"ArroyoReeds_{ri:03d}", reed_ids[int(rd["variant"]) % 4], translation=(rx, _gy(rx, rz) - 0.03, rz), rotation=_quat_from_euler_yxz(float(rd["yaw"])), scale=(sc, sc, sc)))

    # Gnarled Watertight Silver Desert Driftwood Root-Branch resting diagonally beside Hero Utah Juniper (0 open edges!)
    dw_b = _MeshBuilder()
    p_dw = np.array([
        [-2.75, _gy(-2.75, 1.35) + 0.22, 1.35],
        [-2.15, _gy(-2.15, 1.75) + 0.16, 1.75],
        [-1.55, _gy(-1.55, 2.08) + 0.11, 2.08],
        [-0.95, _gy(-0.95, 2.45) + 0.05, 2.45],
    ], dtype=np.float64)
    _add_watertight_bark_tube(dw_b, p_dw, np.array([0.17, 0.13, 0.09, 0.035]), sides=10, tile_m=0.85, furrow_amp=0.012, twist_rad=1.2)
    # Two sun-bleached broken root spurs branching organically from the weathered trunk
    _add_watertight_bark_tube(dw_b, np.array([p_dw[1], p_dw[1] + np.array([-0.25, 0.14, 0.26]), p_dw[1] + np.array([-0.42, 0.24, 0.45])]), np.array([0.075, 0.045, 0.012]), sides=7, tile_m=0.7)
    _add_watertight_bark_tube(dw_b, np.array([p_dw[2], p_dw[2] + np.array([0.24, 0.08, -0.18]), p_dw[2] + np.array([0.44, 0.14, -0.32])]), np.array([0.055, 0.032, 0.010]), sides=7, tile_m=0.7)
    drift_log = dw_b.build("DesertDriftwood_SandbarLog", material_index=5)
    open_edges_total += count_open_boundary_edges(drift_log.positions, drift_log.indices)
    meshes.append(drift_log)

    glb_path = out_dir / f"redrock_canyon_s{seed}.glb"
    pack_stats = write_glb(glb_path, meshes, materials, instances=instances)
    build_s = time.perf_counter() - t0
    metrics = {
        "biome": "redrock_navajo_canyon",
        "seed": seed,
        "build_s": round(build_s, 2),
        "glb_mb": pack_stats["glb_mb"],
        "unique_meshes": len(meshes),
        "total_instances": len(instances),
        "unique_triangles": pack_stats["triangles"],
        "open_edges_total": int(open_edges_total),
        "material_count": len(materials),
        "solver": state.metrics,
    }
    (out_dir / "redrock_canyon_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return RedRockBuildResult(glb_path=glb_path, metrics=metrics)
