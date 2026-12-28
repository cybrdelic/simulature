"""Track 3B Specimen 2: Millimeter-Scale *Quercus kelloggii* (California Black Oak).

First-principles single-tree & multi-tree broadleaf specimen built to Track 3B Cycles OptiX fidelity:
  - 100% year-by-year emergent decurrent morphogenesis (`emergent_growth.py`, `BLACK_OAK_GENOME`)
    inside a shared 17-ray 3D Beer-Lambert sky-dome light field — sinuous dark-barked trunk
    bifurcating sympodially above ~3.1 m into 4-5 gnarled ascending-to-arching codominant
    scaffolds, broad irregular dome, real annual cambial rings, hardwood tension-wood creep.
  - Watertight C^2 smooth-min implicit cambium manifold (`cambium_manifold.py`) uniting flared
    root buttresses, gnarled lower bole, muscular codominant oak crotches & dead snags with
    continuous 1:1 arc-length UVs handed cleanly to Cycles adaptive micropolygon displacement
    driven by `generate_black_oak_oldgrowth_bark_pbr` (2K charcoal cross-checked oak bark).
  - Slender Catmull-Rom Orders 3-4 woody shoots clothed directly in ~32,000-45,000 individually
    placed solid 3D 7-lobed bristle-tipped *Quercus kelloggii* leaves (Runions et al. 2005
    pinnate venation + exact Féret et al. 2017 `dataSpec_PDB` PROSPECT-D reflectance &
    transmittance, ZERO alpha-card hacks!), ovoid scaled winter buds, and real 3D 72-scale
    deep-cupule acorns!
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulature.flora.broadleaf_organs import (
    VARIANTS_PER_COHORT as OAK_VARIANTS,
    build_black_oak_organ_library,
)
from simulature.flora.cambium_manifold import build_cambium_manifold_and_twigs
from simulature.flora.emergent_growth import BLACK_OAK_GENOME, simulate_forest_growth
from simulature.flora.leaf_physics import GOLDEN_ANGLE
from simulature.flora.morphogenesis import _norm3, _ortho_basis
from simulature.flora.specimen_pine import (
    CAM_DIR_YUP_XZ,
    SUN_DIR_YUP,
    SUN_DIR_YUP_XZ,
    SUN_ELEV_DEG,
    SUN_ROT_DEG,
    _quat_from_y_up_axis,
    _quats_from_y_up_axes,
)

OAK_BARK_TILE_M = 0.95


def grow_emergent_black_oak_skeleton(
    *,
    seed: int = 808,
    years: int = 110,
    wind_vector_yup: tuple[float, float, float] = (0.04, 0.0, 0.02),
) -> dict:
    """Grow a *Quercus kelloggii* strictly year-by-year from a Year-0 seedling (ZERO crown templates!)."""
    snaps = simulate_forest_growth(
        [{"origin_xz": (0.0, 0.0), "genome": BLACK_OAK_GENOME, "seed": seed, "plant_year": 0}],
        years=int(years),
        snapshot_years=(int(years),),
        wind_vector_yup=wind_vector_yup,
    )
    return snaps[int(years)][0]


def populate_black_oak_micro_organs(
    skel: dict,
    seed: int = 808,
    *,
    include_litter: bool = True,
    litter_scale: float = 1.0,
) -> dict:
    """Place ~32,000-44,000 individual solid 3D multi-toothed bristle-tipped *Quercus kelloggii* leaves,
    clustered 4-bud terminal rosettes, and ~350 deep-cupule 72-scale acorns evenly through an airy,
    light-driven outer canopy shell (ZERO broccoli pom-pom balls, ZERO combed parallel shingling!).
    """
    rng = np.random.default_rng(seed + 23)
    pos = skel["pos"]
    par = skel["par"]
    ord_arr = skel["ord"]
    age_arr = skel.get("age", np.zeros(len(pos), dtype=np.int32))
    dead = skel["dead"]
    rads = skel["rads"]
    par_q = skel["par_light"]
    live = skel["live_mask"]
    trunk_len = skel["trunk_len"]
    origin = np.asarray(skel.get("origin", np.zeros(3, dtype=np.float32)), dtype=np.float32)
    N = len(pos)

    children: list[list[int]] = [[] for _ in range(N)]
    for i in range(1, N):
        if par[i] >= 0:
            children[int(par[i])].append(i)

    leaf_pos_chunks: list[np.ndarray] = []
    leaf_dir_chunks: list[np.ndarray] = []
    leaf_ref_chunks: list[np.ndarray] = []
    leaf_scl_chunks: list[np.ndarray] = []
    leaf_pro_chunks: list[np.ndarray] = []

    bud_pos: list[list[float]] = []
    bud_dir: list[list[float]] = []
    bud_scl: list[float] = []

    acorn_pos: list[list[float]] = []
    acorn_dir: list[list[float]] = []
    acorn_ref: list[list[float]] = []
    acorn_scl: list[float] = []

    # Candidate sunlit slender outer shoots for the 30 cm botanical macro frame!
    # Pre-collect lightweight O(1) candidates and evaluate ray-occlusion ONLY on top 80 (30x faster, identical winner!)
    macro_pre: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
    macro_candidates: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    covered_seg: set[int] = set()
    tip_nodes = [
        i for i in range(trunk_len, N)
        if len(children[i]) == 0 and bool(live[i]) and (not bool(dead[i])) and float(par_q[i]) >= 0.14
    ]
    # Include slender living sapling leader apex (`r <= 5 mm`) so young Year-15 saplings have leafy leaders (ZERO bare wire!)
    if trunk_len >= 2 and len(children[trunk_len - 1]) == 0 and (not bool(dead[trunk_len - 1])) and float(rads[trunk_len - 1]) <= 0.0055:
        tip_nodes.append(trunk_len - 1)
    # Also include young living 1-3 yr sapling leader segments (`r <= 5.5 mm`) in outer fine_segs!
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # 1. Place clustered 4-bud rosettes & light airy 2-3 leaf terminal clusters at living tips (ZERO pom-pom balls!)
    for tip_i in tip_nodes:
        p_tip = pos[tip_i]
        p_par_i = int(par[tip_i])
        if p_par_i < 0 or bool(dead[p_par_i]):
            continue
        d_tip = _norm3(p_tip - pos[p_par_i])
        r_tip_loc = float(rads[tip_i])

        bud_pos.append(p_tip.tolist())
        bud_dir.append(d_tip.tolist())
        bud_scl.append(float(rng.uniform(0.92, 1.16)))

        q_tip = float(par_q[tip_i])
        u_t, v_t = _ortho_basis(d_tip)

        # Evaluate sunlit slender outer shoots (`r <= 3.0 mm`) for the 30 cm botanical macro frame!
        if p_tip[1] > max(3.6, skel["height_m"] * 0.34) and r_tip_loc <= 0.0032 and float(rads[p_par_i]) <= 0.0055:
            r_h = math.hypot(float(p_tip[0] - origin[0]), float(p_tip[2] - origin[2]))
            out_u = np.array([float(p_tip[0] - origin[0]), 0.0, float(p_tip[2] - origin[2])], dtype=np.float32) / max(r_h, 1e-4)
            sun_facing = float(np.dot(out_u, SUN_DIR_YUP_XZ))
            cam_facing = float(np.dot(out_u, CAM_DIR_YUP_XZ))
            if sun_facing > 0.25 and r_h > 2.0:
                horiz_bonus = 2.0 * (1.0 - abs(float(d_tip[1])))
                base_sc = r_h * 2.4 + sun_facing * 5.0 + cam_facing * 1.8 + horiz_bonus + 2.5 * q_tip
                macro_pre.append((base_sc, tip_i, p_tip.copy(), d_tip.copy(), out_u))

        # Botanical tip-clustered *Quercus kelloggii* spray (4-6 spirally staggered leaves toward shoot apex!)
        # Phototropic leaf posture: high-PAR sun leaves tilt steeper outward/sunward; shade leaves flatten toward sky!
        n_ros = int(rng.integers(4, 7))
        az_r0 = float(rng.uniform(0.0, 2.0 * math.pi))
        seg_tip_l = float(np.linalg.norm(p_tip - pos[p_par_i]))
        out_h = _norm3(np.array([float(p_tip[0] - origin[0]), 0.0, float(p_tip[2] - origin[2])], dtype=np.float32))
        sun_f = float(np.clip((q_tip - 0.26) / 0.48, 0.0, 1.0))
        az_r = az_r0 + np.arange(n_ros, dtype=np.float32) * GOLDEN_ANGLE + rng.uniform(-0.34, 0.34, size=n_ros).astype(np.float32)
        rad_r = u_t[None, :] * np.cos(az_r)[:, None] + v_t[None, :] * np.sin(az_r)[:, None]
        # Steeper sun leaf inclination (~38-66 deg) vs flatter shade leaf splay (~65-88 deg off vertical)
        splay_r = np.radians(rng.uniform(44.0, 86.0, size=n_ros).astype(np.float32))
        l_dir = d_tip[None, :] * np.cos(splay_r)[:, None] + rad_r * np.sin(splay_r)[:, None]
        l_dir[:, 1] += rng.uniform(-0.26, 0.24, size=n_ros).astype(np.float32) - 0.16 * (1.0 - sun_f)
        l_dir /= np.maximum(np.linalg.norm(l_dir, axis=1, keepdims=True), 1e-6)
        # Coherent phototropic blade normal (high-PAR tilts steeply toward outer sky/sun; low-PAR stays flat toward zenith!)
        sky_ref = (
            up_world[None, :] * (1.05 - 0.38 * sun_f)
            + out_h[None, :] * (0.42 * sun_f + 0.12)
            + SUN_DIR_YUP[None, :] * (0.28 * sun_f)
            + rad_r * rng.uniform(-0.32, 0.32, size=(n_ros, 1)).astype(np.float32)
            + rng.normal(0.0, 0.20, size=(n_ros, 3)).astype(np.float32)
        )
        sky_ref /= np.maximum(np.linalg.norm(sky_ref, axis=1, keepdims=True), 1e-6)
        off_tip = np.minimum(seg_tip_l * 0.72, rng.uniform(0.008, 0.068, size=n_ros).astype(np.float32))
        att = p_tip[None, :] - d_tip[None, :] * off_tip[:, None]
        # Branch-correlated late-summer warmth (occasional stressed outer spray, NOT isolated random mustard stickers!)
        is_warm_tip = (q_tip > 0.62) and (float(rng.random()) < 0.012)
        if is_warm_tip:
            coh_r = np.full(n_ros, 3, dtype=np.int32)
        elif q_tip > 0.52:
            coh_r = np.zeros(n_ros, dtype=np.int32)
        elif q_tip > 0.32:
            coh_r = np.where(rng.random(n_ros) < 0.38, 0, 1).astype(np.int32)
        else:
            coh_r = np.full(n_ros, 2, dtype=np.int32)
        leaf_pos_chunks.append(att.astype(np.float32))
        leaf_dir_chunks.append(l_dir.astype(np.float32))
        leaf_ref_chunks.append(sky_ref.astype(np.float32))
        leaf_scl_chunks.append(rng.uniform(0.84, 1.10, size=n_ros).astype(np.float32))
        leaf_pro_chunks.append((coh_r * OAK_VARIANTS + rng.integers(0, OAK_VARIANTS, size=n_ros)).astype(np.int32))

    # Full ray-occlusion + crown-support scoring on top 96 pre-ranked macro candidates (exact winner, ~30x faster!)
    if macro_pre:
        macro_pre.sort(key=lambda x: x[0], reverse=True)
        live_nd = live & (~dead)
        for base_sc, tip_i, p_tip, d_tip, out_u in macro_pre[:96]:
            rel_all = pos - p_tip[None, :]
            d2_all = (rel_all * rel_all).sum(axis=1)
            n_crown_supp = int(((d2_all < 0.45 * 0.45) & live_nd).sum())
            if n_crown_supp < 4:
                continue
            proj_out = rel_all @ out_u
            m_o = (proj_out > 0.05) & (proj_out < 1.50)
            n_occl = int(((d2_all[m_o] - proj_out[m_o] * proj_out[m_o]) < 0.55 * 0.55).sum()) if bool(m_o.any()) else 0
            proj_sun = rel_all @ SUN_DIR_YUP
            m_s = (proj_sun > 0.06) & (proj_sun < 4.0)
            n_sun_occ = int(((d2_all[m_s] - proj_sun[m_s] * proj_sun[m_s]) < 0.52 * 0.52).sum()) if bool(m_s.any()) else 0
            sc_m = base_sc - n_occl * 7.5 - n_sun_occ * 4.5
            macro_candidates.append((sc_m, tip_i, p_tip, d_tip))

    # 2. OUTER-SHELL ONLY FOLIAGE ON SLENDER LIVING TWIGS (r <= 9.5 mm) + REAL 3D SHORT CURRENT-YEAR SPUR TWIGS!
    #    Strict botanical truth: thick structural Order-1/2 limbs (`r > 10 mm`) stay 100% BARE DARK CHARCOAL WOOD
    #    (ZERO foliage sleeves wrapped around thick limbs!), while EVERY living sunlit outer fine shoot (`ord >= 3`,
    #    `r <= 9.5 mm`) AND real 3D short 15-30 cm lateral current-year spur shoots sprouting off sunlit `ord 2/3`
    #    branchlets (`r <= 15.5 mm`, `PAR >= 0.22`) fill the entire outer crown dome into a lush summer oak canopy!
    spur_segs: list[tuple[np.ndarray, np.ndarray, float]] = []
    fine_segs = [
        i for i in range(1, N)
        if (not bool(dead[i]))
        and int(par[i]) >= 0
        and (not bool(dead[int(par[i])]))
        and (
            ((i >= trunk_len) and (int(ord_arr[i]) >= 3) and float(rads[i]) <= 0.0068)
            or ((i >= trunk_len) and (int(ord_arr[i]) >= 1) and float(rads[i]) <= 0.0055 and int(age_arr[i]) <= 5)
            or ((i < trunk_len) and int(age_arr[i]) <= 5 and float(rads[i]) <= 0.0110)
        )
        and float(par_q[i]) >= 0.16
    ]
    total_fine_m = sum(float(np.linalg.norm(pos[i] - pos[int(par[i])])) for i in fine_segs)
    # Keep outer twigs airy with tip-concentrated oak leaf sprays (ZERO ivy-wrapped uniform branches!)
    target_crown_leaves = min(98000.0, max(5000.0, float(skel["height_m"]) ** 2 * 390.0))
    step_base = float(np.clip(total_fine_m / max(target_crown_leaves * 0.55, 1.0), 0.024, 0.058))

    for cur in fine_segs:
        p_cur_par = int(par[cur])
        p_a, p_b = pos[cur], pos[p_cur_par]
        seg_v = p_a - p_b
        seg_l = float(np.linalg.norm(seg_v))
        if seg_l < 0.010:
            continue
        d_shoot = seg_v / seg_l
        u_s, v_s = _ortho_basis(d_shoot)
        q_loc = float(par_q[cur])
        r_a, r_b = float(rads[cur]), float(rads[p_cur_par])
        out_h = _norm3(np.array([float(p_a[0] - origin[0]), 0.0, float(p_a[2] - origin[2])], dtype=np.float32))
        sun_f = float(np.clip((q_loc - 0.26) / 0.48, 0.0, 1.0))

        step_s = step_base * (1.35 if r_a > 0.0045 else 0.92)
        n_l = max(2, int(round(seg_l / step_s)))
        # Concentrate leaves toward distal half of each fine shoot (`kf^1.45` biased toward `p_a`, i.e., `kf -> 0`)!
        kf = ((np.arange(n_l, dtype=np.float32) + rng.uniform(0.15, 0.85, size=n_l).astype(np.float32)) / float(n_l)) ** 1.35
        r_loc = r_a * (1.0 - kf) + r_b * kf
        km = r_loc <= 0.0072
        if bool(km.any()):
            kf = kf[km]
            M_k = len(kf)
            pt_ax = p_a[None, :] - d_shoot[None, :] * (kf[:, None] * seg_l)
            az_steps = GOLDEN_ANGLE + rng.uniform(-0.52, 0.52, size=M_k).astype(np.float32)
            az_arr = float(rng.uniform(0.0, 2.0 * math.pi)) + np.cumsum(az_steps)
            rad_dir = u_s[None, :] * np.cos(az_arr)[:, None] + v_s[None, :] * np.sin(az_arr)[:, None]
            splay = np.radians(rng.uniform(46.0, 98.0, size=M_k).astype(np.float32))
            l_dir = (
                d_shoot[None, :] * np.cos(splay)[:, None]
                + rad_dir * np.sin(splay)[:, None]
                + rng.normal(0.0, 0.20, size=(M_k, 3)).astype(np.float32)
            )
            l_dir[:, 1] -= 0.14 * (1.0 - sun_f)
            l_dir /= np.maximum(np.linalg.norm(l_dir, axis=1, keepdims=True), 1e-6)
            # Phototropic leaf orientation (steep sun leaves vs flat shade leaves — ZERO random sigma=0.68 confetti!)
            sky_ref = (
                up_world[None, :] * (1.05 - 0.36 * sun_f)
                + out_h[None, :] * (0.40 * sun_f + 0.10)
                + SUN_DIR_YUP[None, :] * (0.25 * sun_f)
                + rad_dir * rng.uniform(-0.34, 0.34, size=(M_k, 1)).astype(np.float32)
                + rng.normal(0.0, 0.22, size=(M_k, 3)).astype(np.float32)
            )
            sky_ref /= np.maximum(np.linalg.norm(sky_ref, axis=1, keepdims=True), 1e-6)
            sla_boost = 1.08 if q_loc < 0.36 else 1.0
            ls_arr = (rng.uniform(0.84, 1.08, size=M_k) * sla_boost).astype(np.float32)
            if q_loc > 0.54:
                coh_a = np.zeros(M_k, dtype=np.int32)
            elif q_loc > 0.32:
                coh_a = np.where(rng.random(M_k) < 0.34, 0, 1).astype(np.int32)
            else:
                coh_a = np.full(M_k, 2, dtype=np.int32)
            leaf_pos_chunks.append(pt_ax.astype(np.float32))
            leaf_dir_chunks.append(l_dir.astype(np.float32))
            leaf_ref_chunks.append(sky_ref.astype(np.float32))
            leaf_scl_chunks.append(ls_arr)
            leaf_pro_chunks.append((coh_a * OAK_VARIANTS + rng.integers(0, OAK_VARIANTS, size=M_k)).astype(np.int32))

        # Place paired 3D *Quercus kelloggii* acorns on sunlit 2nd-yr shoots!
        if (
            0.0022 <= r_a <= 0.0065
            and q_loc > 0.38
            and p_a[1] > skel["height_m"] * 0.34
            and float(rng.random()) < 0.045
            and len(acorn_pos) < 360
        ):
            f_a = float(rng.uniform(0.25, 0.75))
            pt_a_ax = p_a - d_shoot * (f_a * seg_l)
            n_pair = 2 if (float(rng.random()) < 0.52 and len(acorn_pos) + 1 < 360) else 1
            sgn0 = float(rng.choice([-1.0, 1.0]))
            for ap_i in range(n_pair):
                sgn_a = sgn0 if ap_i == 0 else -sgn0
                a_side = _norm3(u_s * sgn_a + d_shoot * (0.20 - 0.14 * ap_i) - v_s * 0.12)
                a_dir = _norm3(a_side * 0.52 + np.array([0.0, float(rng.uniform(-0.88, -0.58)), 0.0], np.float32))
                acorn_pos.append(pt_a_ax.tolist())
                acorn_dir.append(a_dir.tolist())
                acorn_ref.append(d_shoot.tolist())
                acorn_scl.append(float(rng.uniform(0.90, 1.15)))

    # 2b. Real 3D short gently-curved 2-segment current-year woody lateral shoots (oak spur twigs, 12-26 cm!)
    #     Restricted strictly to slender outer branchlets (`r <= 11.5 mm`, `PAR >= 0.22`) so thick dark vaulted limbs
    #     in Canopy Upward stay 100% sculptural bare wood with ZERO straight parallel sticks!
    spur_hosts = [
        i for i in range(trunk_len, N)
        if (not bool(dead[i]))
        and int(par[i]) >= 0
        and (not bool(dead[int(par[i])]))
        and int(ord_arr[i]) in (2, 3)
        and 0.0025 <= float(rads[i]) <= 0.0095
        and float(par_q[i]) >= 0.22
    ]
    if spur_hosts:
        n_spur_max = min(5600, max(350, int(round(float(skel["height_m"]) ** 2 * 22.0))))
        if len(spur_hosts) > n_spur_max:
            pick_sh = rng.choice(len(spur_hosts), size=n_spur_max, replace=False)
            spur_hosts = [spur_hosts[k] for k in pick_sh]
        sp_lp, sp_ld, sp_lr, sp_ls, sp_lpro = [], [], [], [], []
        for hi in spur_hosts:
            p_a, p_b = pos[hi], pos[int(par[hi])]
            sv = p_a - p_b
            sl = float(np.linalg.norm(sv))
            if sl < 0.015:
                continue
            d_h = sv / sl
            u_h, v_h = _ortho_basis(d_h)
            q_h = float(par_q[hi])
            n_sp = 2 if (q_h > 0.38 and sl > 0.10 and float(rng.random()) < 0.45) else 1
            az_s0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for ks in range(n_sp):
                # Alternate-phyllotaxis staggered attachment points along host segment (ZERO star hubs radiating from one point!)
                f_h = float(rng.uniform(0.18, 0.44)) if (n_sp == 2 and ks == 0) else (float(rng.uniform(0.58, 0.86)) if n_sp == 2 else float(rng.uniform(0.25, 0.80)))
                p0 = p_a - d_h * (f_h * sl)
                az_s = az_s0 + ks * (math.pi + float(rng.uniform(-0.55, 0.55)))
                rad_s = u_h * math.cos(az_s) + v_h * math.sin(az_s)
                d_sp1 = _norm3(
                    d_h * float(rng.uniform(0.32, 0.68))
                    + rad_s * float(rng.uniform(0.58, 0.90))
                    + up_world * float(rng.uniform(-0.30, 0.30))
                )
                # Natural gently curved 3-segment short current-year oak shoot (`6-12 cm`, slender organic taper — ZERO straight thorny dowels!)
                l_sp = float(rng.uniform(0.06, 0.12))
                p_m1 = p0 + d_sp1 * (l_sp * 0.34)
                d_sp2 = _norm3(d_sp1 + rng.normal(0.0, 0.28, size=3).astype(np.float32) + up_world * float(rng.uniform(-0.14, 0.14)))
                p_m2 = p_m1 + d_sp2 * (l_sp * 0.34)
                d_sp3 = _norm3(d_sp2 + rng.normal(0.0, 0.28, size=3).astype(np.float32) + up_world * float(rng.uniform(-0.14, 0.14)))
                p1 = p_m2 + d_sp3 * (l_sp * 0.32)
                r_sp0 = min(float(rads[hi]) * 0.62, 0.0020)
                spur_segs.append((p0, p_m1, r_sp0, r_sp0 * 0.78))
                spur_segs.append((p_m1, p_m2, r_sp0 * 0.78, r_sp0 * 0.58))
                spur_segs.append((p_m2, p1, r_sp0 * 0.58, r_sp0 * 0.42))
                bud_pos.append(p1.tolist())
                bud_dir.append(d_sp3.tolist())
                bud_scl.append(float(rng.uniform(0.85, 1.08)))
                u_sp, v_sp = _ortho_basis(d_sp2)
                n_lf = int(rng.integers(5, 8))
                # Tip-clustered oak spur spray (concentrated along outer 65% of current-year spur shoot!)
                sf_l = 0.36 + 0.62 * ((np.arange(n_lf, dtype=np.float32) + rng.uniform(0.1, 0.9, size=n_lf).astype(np.float32)) / float(n_lf))
                m1 = sf_l < 0.34
                m2 = (~m1) & (sf_l < 0.68)
                pt_l = np.where(
                    m1[:, None], p0[None, :] + d_sp1[None, :] * (sf_l[:, None] * l_sp),
                    np.where(
                        m2[:, None], p_m1[None, :] + d_sp2[None, :] * ((sf_l[:, None] - 0.34) * l_sp),
                        p_m2[None, :] + d_sp3[None, :] * ((sf_l[:, None] - 0.68) * l_sp),
                    ),
                )
                d_loc_s = np.where(m1[:, None], d_sp1[None, :], np.where(m2[:, None], d_sp2[None, :], d_sp3[None, :]))
                az_l = float(rng.uniform(0.0, 2.0 * math.pi)) + np.cumsum(GOLDEN_ANGLE + rng.uniform(-0.48, 0.48, size=n_lf).astype(np.float32))
                r_ld = u_sp[None, :] * np.cos(az_l)[:, None] + v_sp[None, :] * np.sin(az_l)[:, None]
                splay_l = np.radians(rng.uniform(46.0, 96.0, size=n_lf).astype(np.float32))
                out_sp = _norm3(np.array([float(p1[0] - origin[0]), 0.0, float(p1[2] - origin[2])], dtype=np.float32))
                sun_sp = float(np.clip((q_h - 0.26) / 0.48, 0.0, 1.0))
                l_d = d_loc_s * np.cos(splay_l)[:, None] + r_ld * np.sin(splay_l)[:, None] + rng.normal(0.0, 0.20, size=(n_lf, 3)).astype(np.float32)
                l_d[:, 1] -= 0.14 * (1.0 - sun_sp)
                l_d /= np.maximum(np.linalg.norm(l_d, axis=1, keepdims=True), 1e-6)
                l_r = (
                    up_world[None, :] * (1.04 - 0.36 * sun_sp)
                    + out_sp[None, :] * (0.40 * sun_sp + 0.10)
                    + SUN_DIR_YUP[None, :] * (0.26 * sun_sp)
                    + r_ld * rng.uniform(-0.34, 0.34, size=(n_lf, 1)).astype(np.float32)
                    + rng.normal(0.0, 0.22, size=(n_lf, 3)).astype(np.float32)
                )
                l_r /= np.maximum(np.linalg.norm(l_r, axis=1, keepdims=True), 1e-6)
                # Branchlet-correlated late-summer warmth (WHOLE stressed spur spray, NEVER 1 isolated yellow sticker!)
                warm_sp = (q_h > 0.62) and (float(rng.random()) < 0.010)
                if warm_sp:
                    coh_s = np.full(n_lf, 3, dtype=np.int32)
                elif q_h > 0.54:
                    coh_s = np.zeros(n_lf, dtype=np.int32)
                elif q_h > 0.32:
                    coh_s = np.where(rng.random(n_lf) < 0.36, 0, 1).astype(np.int32)
                else:
                    coh_s = np.full(n_lf, 2, dtype=np.int32)
                leaf_pos_chunks.append(pt_l.astype(np.float32))
                leaf_dir_chunks.append(l_d.astype(np.float32))
                leaf_ref_chunks.append(l_r.astype(np.float32))
                leaf_scl_chunks.append((rng.uniform(0.84, 1.10, size=n_lf) * (1.06 if q_h < 0.38 else 1.0)).astype(np.float32))
                leaf_pro_chunks.append((coh_s * OAK_VARIANTS + rng.integers(0, OAK_VARIANTS, size=n_lf)).astype(np.int32))

    # 3. GUARANTEED UNOBSTRUCTED HERO MACRO SHOOT:
    #    Pick the cleanest sunlit slender terminal twig (`r ~ 1.6-2.8 mm`), mount ONE clean paired 72-scale
    #    acorn cluster hanging toward the camera/sun side ~7 cm behind the 4-bud terminal rosette, and enforce
    #    camera-sightline + blade-to-blade clearance within 28 cm so acorns, buds, swollen petioles, slender
    #    twig, delicate reticulate veins & bristle tips are ALL razor-sharp and NEVER buried or intersecting!
    best_macro = None
    leaf_pos_arr = np.concatenate(leaf_pos_chunks, axis=0) if leaf_pos_chunks else np.zeros((0, 3), np.float32)
    leaf_dir_arr = np.concatenate(leaf_dir_chunks, axis=0) if leaf_dir_chunks else np.zeros((0, 3), np.float32)
    leaf_ref_arr = np.concatenate(leaf_ref_chunks, axis=0) if leaf_ref_chunks else np.zeros((0, 3), np.float32)
    leaf_scl_arr = np.concatenate(leaf_scl_chunks, axis=0) if leaf_scl_chunks else np.zeros((0,), np.float32)
    leaf_pro_arr = np.concatenate(leaf_pro_chunks, axis=0) if leaf_pro_chunks else np.zeros((0,), np.int32)

    if not macro_candidates and tip_nodes:
        best_t = max(tip_nodes, key=lambda k: float(pos[k, 0] + pos[k, 2]) + float(par_q[k]) * 3.0)
        p_t = pos[best_t]
        d_t = _norm3(p_t - pos[int(par[best_t])])
        macro_candidates.append((10.0, best_t, p_t.copy(), d_t.copy()))

    if macro_candidates:
        macro_candidates.sort(key=lambda x: x[0], reverse=True)
        _, m_tip_i, p_tip_m, d_tip_m = macro_candidates[0]
        p_par_m = pos[int(par[m_tip_i])]
        seg_m = p_tip_m - p_par_m
        seg_m_l = max(float(np.linalg.norm(seg_m)), 1e-4)
        d_seg_m = seg_m / seg_m_l

        # Compute exact macro camera direction BEFORE placing hero paired acorns & clearing foreground leaves!
        out_m = _norm3(np.array([float(p_tip_m[0] - origin[0]), 0.0, float(p_tip_m[2] - origin[2])], np.float32))
        side_m = _norm3(np.cross(out_m, up_world))
        if float(np.dot(side_m, SUN_DIR_YUP_XZ)) < 0.0:
            side_m = -side_m
        # Position macro camera with gentle sunlit cross/back-grazing angle so blades show rich depth & transmitted glow!
        cam_m_dir = _norm3(out_m * 0.58 + side_m * 0.62 + SUN_DIR_YUP_XZ * 0.12)

        # Walk exact connected twig centerline for paired acorns & showcase leaves (100% IMPOSSIBLE to float!)
        def _pt_along_chain(dist_m: float) -> tuple[np.ndarray, np.ndarray]:
            rem = dist_m
            ci = m_tip_i
            while ci > 0 and int(par[ci]) >= 0:
                pi = int(par[ci])
                sv = pos[ci] - pos[pi]
                sl = float(np.linalg.norm(sv))
                if rem <= sl and sl > 1e-4:
                    return pos[ci] - (sv / sl) * rem, sv / sl
                rem -= sl
                ci = pi
            return pos[m_tip_i].copy(), d_seg_m

        p_node_ac, d_ac_seg = _pt_along_chain(0.064)
        p_node_ac2, _ = _pt_along_chain(0.080)
        ac_side = _norm3(cam_m_dir - d_ac_seg * float(np.dot(cam_m_dir, d_ac_seg)))
        if float(np.linalg.norm(ac_side)) < 1e-3:
            ac_side = _norm3(np.cross(d_ac_seg, up_world))
        ac_perp = _norm3(np.cross(d_ac_seg, ac_side))
        # Ensure `ac_perp` is broadly horizontal across the macro image plane so paired acorns separate cleanly side-by-side!
        cam_right = _norm3(np.cross(up_world, cam_m_dir))
        if float(np.linalg.norm(cam_right)) < 1e-3:
            cam_right = ac_perp

        # Two paired acorns anchored STRICTLY on the twig centerline, splayed visibly side-by-side (+cam_right / -cam_right)!
        p_ac1 = p_node_ac
        d_ac1 = _norm3(cam_m_dir * 0.28 + cam_right * 0.56 + np.array([0.0, -0.78, 0.0], np.float32))
        p_ac2 = p_node_ac2
        d_ac2 = _norm3(cam_m_dir * 0.24 - cam_right * 0.54 + np.array([0.0, -0.80, 0.0], np.float32))
        acorn_pos.extend([p_ac1.tolist(), p_ac2.tolist()])
        acorn_dir.extend([d_ac1.tolist(), d_ac2.tolist()])
        acorn_ref.extend([d_ac_seg.tolist(), d_ac_seg.tolist()])
        acorn_scl.extend([1.02, 0.94])

        p_ac_ctr = 0.5 * (p_ac1 + p_ac2) + np.array([0.0, -0.014, 0.0], np.float32)
        target_m = 0.44 * p_tip_m + 0.56 * p_ac_ctr
        # Balanced botanical framing (~22 cm across -> paired acorns cleanly visible + glossy adaxial hero leaves!)
        eye_m = target_m + cam_m_dir * 0.47 + np.array([0.0, 0.065, 0.0], np.float32)
        ray_m = _norm3(eye_m - target_m)
        ray_len = float(np.linalg.norm(eye_m - target_m))

        if len(leaf_pos_arr) > 0:
            blade_ctr = leaf_pos_arr + leaf_dir_arr * (0.092 * leaf_scl_arr[:, None])
            rel_t = blade_ctr - target_m[None, :]
            proj_r = rel_t @ ray_m
            perp_r = np.linalg.norm(rel_t - proj_r[:, None] * ray_m[None, :], axis=1)
            blocks_cam = (proj_r > -0.015) & (proj_r < ray_len + 0.16) & (perp_r < 0.115)
            hits_acorn = np.linalg.norm(blade_ctr - p_ac_ctr[None, :], axis=1) < 0.072
            # Also clear ALL existing leaves within 15 cm of the hero twig so ONLY the 4 cleanly attached hero leaves sit on it!
            on_hero_twig = np.linalg.norm(leaf_pos_arr - target_m[None, :], axis=1) < 0.150
            keep = ~(blocks_cam | hits_acorn | on_hero_twig)
            near_idx = np.where(keep & (np.linalg.norm(leaf_pos_arr - target_m[None, :], axis=1) < 0.28))[0]
            kept_ctrs: list[np.ndarray] = []
            for idx_n in near_idx:
                c_n = blade_ctr[idx_n]
                if any(float(np.linalg.norm(c_n - kc)) < 0.072 for kc in kept_ctrs):
                    keep[idx_n] = False
                else:
                    kept_ctrs.append(c_n)
            leaf_pos_arr = leaf_pos_arr[keep]
            leaf_dir_arr = leaf_dir_arr[keep]
            leaf_ref_arr = leaf_ref_arr[keep]
            leaf_scl_arr = leaf_scl_arr[keep]
            leaf_pro_arr = leaf_pro_arr[keep]
        if spur_segs:
            spur_segs = [
                s for s in spur_segs
                if float(np.linalg.norm(0.5 * (s[0] + s[1]) - target_m)) > 0.22
            ]
        # Remove ALL non-hero buds within 22 cm of the hero macro shoot (fixes floating buds from pruned spurs!)
        if bud_pos:
            keep_b = [
                k for k, bp in enumerate(bud_pos)
                if (float(np.linalg.norm(np.asarray(bp, np.float32) - target_m)) > 0.22)
                or (float(np.linalg.norm(np.asarray(bp, np.float32) - p_tip_m)) < 0.012)
            ]
            bud_pos = [bud_pos[k] for k in keep_b]
            bud_dir = [bud_dir[k] for k in keep_b]
            bud_scl = [bud_scl[k] for k in keep_b]

        # 4 non-overlapping showcase leaves anchored STRICTLY at clear unobstructed twig nodes (ZERO sky-avoidance hack!)
        sc_lp, sc_ld, sc_lr, sc_ls, sc_lp_id = [], [], [], [], []
        hero_specs = [
            (0.012, +0.94, -0.18, +0.34, 0.94, 0),
            (0.026, -0.94, -0.18, +0.26, 0.98, 2),
            (0.106, +0.92, -0.22, -0.06, 0.96, OAK_VARIANTS + 1),
            (0.126, -0.90, -0.22, -0.16, 1.00, OAK_VARIANTS + 3),
        ]
        for s_off, c_perp, c_back, c_up, scl_h, pro_h in hero_specs:
            pt_h, d_loc_h = _pt_along_chain(s_off)
            l_dir_h = _norm3(cam_right * c_perp + cam_m_dir * c_back + up_world * c_up + d_loc_h * 0.16)
            # Natural phototropic adaxial face catching real afternoon sky & sun cuticle sheen (NOT tilted away!)
            l_ref_h = _norm3(up_world * 0.72 + cam_m_dir * 0.48 + SUN_DIR_YUP * 0.22)
            sc_lp.append(pt_h)
            sc_ld.append(l_dir_h)
            sc_lr.append(l_ref_h)
            sc_ls.append(scl_h)
            sc_lp_id.append(pro_h)
        leaf_pos_arr = np.concatenate([leaf_pos_arr, np.asarray(sc_lp, np.float32)], axis=0)
        leaf_dir_arr = np.concatenate([leaf_dir_arr, np.asarray(sc_ld, np.float32)], axis=0)
        leaf_ref_arr = np.concatenate([leaf_ref_arr, np.asarray(sc_lr, np.float32)], axis=0)
        leaf_scl_arr = np.concatenate([leaf_scl_arr, np.asarray(sc_ls, np.float32)], axis=0)
        leaf_pro_arr = np.concatenate([leaf_pro_arr, np.asarray(sc_lp_id, np.int32)], axis=0)

        best_macro = (100.0, eye_m.copy(), target_m.copy(), p_ac_ctr.copy())

    # Record exact tree-only crown counts BEFORE appending ground-floor litter (100% honest captions!)
    n_crown_leaves = int(len(leaf_pos_arr))
    n_crown_acorns = int(len(acorn_pos))

    # 4. Authentic layered Sierra Black Oak leaf duff & fallen acorns (muted weathered brown-tan-grey duff,
    #    clustered organically around roots & shallow drift pockets — ZERO sparse bright orange confetti!)
    if include_litter and litter_scale > 0.0:
        r_lit = max(3.6, float(np.hypot(pos[:, 0] - origin[0], pos[:, 2] - origin[2]).max()) * 1.05)
        n_lit_ac = max(14, int(round(85 * litter_scale)))
        for _ in range(n_lit_ac):
            ang_a = float(rng.uniform(0.0, 2.0 * math.pi))
            rad_a = min(12.0, 0.55 + float(rng.exponential(scale=r_lit * 0.42)))
            yaw_a = float(rng.uniform(0.0, 2.0 * math.pi))
            acorn_pos.append([float(origin[0]) + math.cos(ang_a) * rad_a, 0.012, float(origin[2]) + math.sin(ang_a) * rad_a])
            acorn_dir.append(_norm3(np.array([math.cos(yaw_a), float(rng.uniform(0.02, 0.18)), math.sin(yaw_a)], np.float32)).tolist())
            acorn_ref.append(up_world.tolist())
            acorn_scl.append(float(rng.uniform(0.82, 1.12)))

        # Broad organic wind-drifted forest floor leaf litter extending well across clearing (NO neat round disc!)
        n_lit_l = max(1600, int(round(38000 * litter_scale)))
        ang_ll = rng.uniform(0.0, 2.0 * math.pi, size=n_lit_l).astype(np.float32)
        lobe_ll = (
            1.0
            + 0.48 * np.cos(ang_ll - 0.55)
            + 0.34 * np.sin(2.0 * ang_ll + 0.9)
            + 0.24 * np.cos(3.0 * ang_ll - 1.2)
            + 0.16 * np.sin(5.0 * ang_ll + 0.4)
        ).astype(np.float32)
        lobe_ll = np.clip(lobe_ll, 0.45, 2.05)
        rad_ll = (0.20 + rng.gamma(shape=1.35, scale=r_lit * 0.48, size=n_lit_l).astype(np.float32) * lobe_ll)
        lx_try = float(origin[0]) + np.cos(ang_ll) * rad_ll
        lz_try = float(origin[2]) + np.sin(ang_ll) * rad_ll
        pocket = 0.5 + 0.5 * np.sin(lx_try * 0.38 + np.cos(lz_try * 0.34) * 1.6) * np.cos(lz_try * 0.44 - lx_try * 0.28)
        keep_lit = (rad_ll < (r_lit * 2.4)) & (rng.random(n_lit_l) < (0.34 + 0.66 * pocket + 0.48 * np.exp(-rad_ll / 5.5)))
        ang_ll = ang_ll[keep_lit]
        rad_ll = rad_ll[keep_lit]
        n_lit_act = len(rad_ll)
        yaw_ll = rng.uniform(0.0, 2.0 * math.pi, size=n_lit_act).astype(np.float32)
        lit_p = np.stack([
            float(origin[0]) + np.cos(ang_ll) * rad_ll,
            rng.uniform(0.008, 0.022, size=n_lit_act).astype(np.float32),
            float(origin[2]) + np.sin(ang_ll) * rad_ll,
        ], axis=-1)
        lit_d = np.stack([np.cos(yaw_ll), rng.uniform(-0.10, 0.16, size=n_lit_act).astype(np.float32), np.sin(yaw_ll)], axis=-1)
        lit_d /= np.maximum(np.linalg.norm(lit_d, axis=1, keepdims=True), 1e-6)
        lit_ref = np.stack([
            rng.normal(0.0, 0.22, size=n_lit_act).astype(np.float32),
            np.ones(n_lit_act, np.float32),
            rng.normal(0.0, 0.22, size=n_lit_act).astype(np.float32),
        ], axis=-1)
        lit_ref /= np.maximum(np.linalg.norm(lit_ref, axis=1, keepdims=True), 1e-6)
        leaf_pos_arr = np.concatenate([leaf_pos_arr, lit_p], axis=0)
        leaf_dir_arr = np.concatenate([leaf_dir_arr, lit_d], axis=0)
        leaf_ref_arr = np.concatenate([leaf_ref_arr, lit_ref], axis=0)
        leaf_scl_arr = np.concatenate([leaf_scl_arr, rng.uniform(0.72, 1.08, size=n_lit_act).astype(np.float32)], axis=0)
        leaf_pro_arr = np.concatenate([leaf_pro_arr, (4 * OAK_VARIANTS + rng.integers(0, OAK_VARIANTS, size=n_lit_act)).astype(np.int32)], axis=0)

    leaf_quat_arr = _quats_from_y_up_axes(leaf_dir_arr, leaf_ref_arr) if len(leaf_pos_arr) else np.zeros((0, 4), np.float32)

    bud_pos_arr = np.asarray(bud_pos, dtype=np.float32) if bud_pos else np.zeros((0, 3), np.float32)
    bud_quat_arr = _quats_from_y_up_axes(np.asarray(bud_dir, dtype=np.float32), up_world) if bud_dir else np.zeros((0, 4), np.float32)
    acorn_pos_arr = np.asarray(acorn_pos, dtype=np.float32) if acorn_pos else np.zeros((0, 3), np.float32)
    acorn_quat_arr = (
        np.asarray([_quat_from_y_up_axis(np.asarray(d, np.float32), np.asarray(r, np.float32)) for d, r in zip(acorn_dir, acorn_ref)], dtype=np.float32)
        if acorn_dir else np.zeros((0, 4), np.float32)
    )

    return {
        "leaf_pos": leaf_pos_arr,
        "leaf_quat": leaf_quat_arr,
        "leaf_scale": leaf_scl_arr,
        "leaf_proto": leaf_pro_arr,
        "bud_pos": bud_pos_arr,
        "bud_quat": bud_quat_arr,
        "bud_scale": np.asarray(bud_scl, dtype=np.float32) if bud_scl else np.zeros((0,), np.float32),
        "acorn_pos": acorn_pos_arr,
        "acorn_quat": acorn_quat_arr,
        "acorn_scale": np.asarray(acorn_scl, dtype=np.float32) if acorn_scl else np.zeros((0,), np.float32),
        "best_macro_shoot": best_macro,
        "spur_segs": spur_segs,
        "n_crown_leaves": n_crown_leaves,
        "n_crown_acorns": n_crown_acorns,
    }


def _select_oak_diagnostic_cameras(skel: dict, organs_inst: dict) -> dict:
    """Compute exact Y-up diagnostic cameras for *Quercus kelloggii* under unified 36-deg afternoon Nishita sun."""
    pos = skel["pos"]
    par = skel["par"]
    rads = skel["rads"]
    ord_arr = skel["ord"]
    dead = skel["dead"]
    H = float(skel["height_m"])
    r_horiz_max = float(np.hypot(pos[:, 0], pos[:, 2]).max())

    # 1. Macro Shoot (30 cm sunlit bristle-tipped leaves + paired 72-scale acorns + 4-bud rosette!)
    bm = organs_inst["best_macro_shoot"]
    if bm is not None:
        _, eye_m, target_m, _ = bm
    else:
        target_m = np.array([2.5, H * 0.55, 2.5], np.float32)
        eye_m = target_m + SUN_DIR_YUP_XZ * 0.44

    # 2. Sunlit Muscular Black Oak Main Codominant Crotch (checks BOTH wood AND crown leaves along sun rays!)
    p_fork = pos[skel["trunk_len"] - 1]
    sun_az = math.atan2(float(SUN_DIR_YUP_XZ[2]), float(SUN_DIR_YUP_XZ[0]))
    # Subsample actual crown leaves so sun-ray occlusion catches canopy leaf shadow on the trunk (ZERO dark shaded trunk!)
    n_cl = int(organs_inst.get("n_crown_leaves", 0))
    leaf_all = organs_inst.get("leaf_pos")
    leaf_sub = leaf_all[:n_cl:4] if (leaf_all is not None and n_cl > 0) else np.zeros((0, 3), np.float32)
    crotch_cands = []
    # Sweep sunlit viewing directions around the main bole & primary scaffold fork (~+-68 deg off direct afternoon sun)
    for i in range(skel["trunk_len"], len(pos)):
        if int(ord_arr[i]) == 1 and int(ord_arr[int(par[i])]) == 0 and not bool(dead[i]):
            p_j = pos[int(par[i])]
            if float(rads[i]) < 0.080 or float(p_j[1]) < 2.0:
                continue
            d_l = _norm3(pos[i] - p_j)
            r_tr_j = float(rads[int(par[i])])
            for d_az_deg in (-64.0, -52.0, -40.0, -28.0, -16.0, 16.0, 28.0, 40.0, 52.0, 64.0):
                az_v = sun_az + math.radians(d_az_deg)
                cam_dir = np.array([math.cos(az_v), 0.0, math.sin(az_v)], dtype=np.float32)
                sun_align = float(np.dot(cam_dir, SUN_DIR_YUP_XZ))
                if sun_align < 0.42:
                    continue
                # Crisp ~36 deg sunlit raking light -> illuminates fork cleanly while preserving rich plate relief!
                rake_bonus = 6.0 * math.exp(-((abs(d_az_deg) - 36.0) / 18.0) ** 2)
                # Frame cleanly on the muscular codominant fork junction (tight 64 mm lens -> ZERO clipped side-elbow knobs!)
                tgt_try = p_j + np.array([0.0, 0.44, 0.0], np.float32) + d_l * 0.16
                eye_try = tgt_try + cam_dir * (1.72 + r_tr_j * 2.05) + np.array([0.0, -0.10, 0.0], np.float32)
                ray_c = _norm3(eye_try - tgt_try)
                ray_cl = float(np.linalg.norm(eye_try - tgt_try))
                rel_c = pos - tgt_try[None, :]
                proj_c = rel_c @ ray_c
                perp_c = np.linalg.norm(rel_c - proj_c[:, None] * ray_c[None, :], axis=1)
                n_blk = int(((proj_c > 0.18) & (proj_c < ray_cl + 0.45) & (perp_c < 0.85)).sum())
                n_heavy_blk = int(((proj_c > 0.18) & (proj_c < ray_cl + 0.45) & (perp_c < 1.15) & (rads > 0.055)).sum())
                # Also reject dead stubs or stray thin side branches crossing the fork silhouette (ZERO blunt stubs in frame!)
                n_stub_frame = int(((proj_c > -0.35) & (proj_c < ray_cl + 0.25) & (perp_c < 1.05) & dead).sum())
                # Also reject ANY leaves hanging in front of the crotch camera lens (ZERO foreground leaf photobomb!)
                n_leaf_cam = 0
                if len(leaf_sub) > 0:
                    rel_lc = leaf_sub - tgt_try[None, :]
                    proj_lc = rel_lc @ ray_c
                    m_lc = (proj_lc > 0.15) & (proj_lc < ray_cl + 0.35)
                    if bool(m_lc.any()):
                        perp_lc = np.linalg.norm(rel_lc[m_lc] - proj_lc[m_lc, None] * ray_c[None, :], axis=1)
                        n_leaf_cam = int((perp_lc < 1.05).sum())
                # Check BOTH woody branches AND crown foliage along sun rays from 3 points across the visible trunk face!
                n_sun_shd = 0
                n_leaf_shd = 0
                for dy_s in (-0.40, 0.0, +0.40):
                    sun_face_pt = tgt_try + cam_dir * (r_tr_j * 0.95) + np.array([0.0, dy_s, 0.0], np.float32)
                    rel_sun = pos - sun_face_pt[None, :]
                    proj_sun = rel_sun @ SUN_DIR_YUP
                    perp_sun = np.linalg.norm(rel_sun - proj_sun[:, None] * SUN_DIR_YUP[None, :], axis=1)
                    n_sun_shd += int(((proj_sun > 0.28) & (proj_sun < 9.5) & (perp_sun < 0.65) & (rads > 0.015)).sum())
                    if len(leaf_sub) > 0:
                        rel_lf = leaf_sub - sun_face_pt[None, :]
                        proj_lf = rel_lf @ SUN_DIR_YUP
                        m_lf = (proj_lf > 0.25) & (proj_lf < 12.0)
                        if bool(m_lf.any()):
                            perp_lf = np.linalg.norm(rel_lf[m_lf] - proj_lf[m_lf, None] * SUN_DIR_YUP[None, :], axis=1)
                            n_leaf_shd += int((perp_lf < 0.65).sum())
                limb_h = _norm3(np.array([float(d_l[0]), 0.0, float(d_l[2])], np.float32))
                side_view = 1.0 - abs(float(np.dot(limb_h, cam_dir)))
                sc = (
                    float(rads[i]) * 24.0
                    + sun_align * 9.5
                    + rake_bonus
                    + side_view * 4.5
                    - abs(float(p_j[1]) - float(p_fork[1])) * 1.4
                    - n_blk * 35.0
                    - n_heavy_blk * 90.0
                    - n_stub_frame * 28.0
                    - n_leaf_cam * 18.0
                    - n_sun_shd * 10.0
                    - n_leaf_shd * 0.45
                )
                crotch_cands.append((sc, eye_try, tgt_try))
    if crotch_cands:
        crotch_cands.sort(key=lambda x: x[0], reverse=True)
        _, eye_c, target_c = crotch_cands[0]
    else:
        cam_c_dir = _norm3(SUN_DIR_YUP_XZ * 0.85 + CAM_DIR_YUP_XZ * 0.35)
        target_c = p_fork + np.array([0.0, 0.25, 0.0], np.float32)
        eye_c = target_c + cam_c_dir * 2.25 + np.array([0.0, -0.20, 0.0], np.float32)

    # 3. Canopy Upward Against Sky (standing inside the vaulted decurrent oak crown looking up through backlit leaves!)
    up_dir = _norm3(CAM_DIR_YUP_XZ * 0.58 + SUN_DIR_YUP_XZ * 0.42)
    eye_u = np.array([float(up_dir[0]) * 2.4, 1.65, float(up_dir[2]) * 2.4], dtype=np.float32)
    target_u = np.array([float(up_dir[0]) * 0.35, H * 0.72, float(up_dir[2]) * 0.35], dtype=np.float32)

    # 4. Full Mature Tree Portrait (unclipped sky margin on BOTH left & right for broad irregular oak dome!)
    span = max(H * 1.15, r_horiz_max * 2.38)
    dist_f = span * 1.44
    eye_f = np.array([float(CAM_DIR_YUP_XZ[0]) * dist_f, 2.05, float(CAM_DIR_YUP_XZ[2]) * dist_f], dtype=np.float32)
    target_f = np.array([0.0, H * 0.48, 0.0], dtype=np.float32)

    return {
        "macro_shoot": {"eye": eye_m.tolist(), "target": target_m.tolist(), "lens_mm": 78.0},
        "crotch":      {"eye": eye_c.tolist(), "target": target_c.tolist(), "lens_mm": 64.0},
        "canopy_up":   {"eye": eye_u.tolist(), "target": target_u.tolist(), "lens_mm": 28.0},
        "full_tree":   {"eye": eye_f.tolist(), "target": target_f.tolist(), "lens_mm": 38.0},
    }


def export_oak_bundle(
    skels: list[dict],
    out_dir: Path,
    *,
    shared_assets_dir: Path | None = None,
    seed: int = 808,
    voxel_m: float = 0.017,
    r_manifold_min: float = 0.020,
    seam_away_xz: tuple[float, float] | None = None,
    litter_scale_per_tree: float = 1.0,
    cameras_override: dict | None = None,
    sun_elevation_deg: float = SUN_ELEV_DEG,
    sun_rotation_deg: float = SUN_ROT_DEG,
) -> Path:
    """Export 1 or K emergent *Quercus kelloggii* trees into a self-contained Cycles `.npz` + `metadata.json` bundle."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if shared_assets_dir is not None:
        bark_dir = shared_assets_dir / "bark_mature"
        organs_dir = shared_assets_dir / "organs"
        bark_rel = str(bark_dir.resolve())
        organs_rel = str(organs_dir.resolve())
    else:
        bark_dir = out_dir / "bark_mature"
        organs_dir = out_dir / "organs"
        bark_rel = "bark_mature"
        organs_rel = "organs"

    h16_path = bark_dir / "height16.png"
    meta_b_path = bark_dir / "metadata.json"
    need_bark = True
    if meta_b_path.is_file() and h16_path.is_file() and (bark_dir / "basecolor.png").is_file():
        bm = json.loads(meta_b_path.read_text(encoding="utf-8"))
        if bm.get("recipe", {}).get("species") == "black_oak_oldgrowth_v13":
            need_bark = False
    if need_bark:
        from simulature.matter.bark import generate_black_oak_oldgrowth_bark_pbr
        generate_black_oak_oldgrowth_bark_pbr(
            bark_dir, res=2048, seed=seed,
            trunk_circumference_mm=OAK_BARK_TILE_M * 1000.0, trunk_height_mm=OAK_BARK_TILE_M * 1000.0,
        )
    raw_h = np.asarray(Image.open(h16_path), dtype=np.float32)
    bark_h_01 = raw_h / (65535.0 if raw_h.max() > 255.0 else 255.0)
    organ_lib = build_black_oak_organ_library(organs_dir, seed=seed)

    seam_dir = seam_away_xz if seam_away_xz is not None else (-float(CAM_DIR_YUP_XZ[0]), -float(CAM_DIR_YUP_XZ[2]))
    m_pos_l, m_nrm_l, m_uv_l, m_idx_l, m_age_l, m_fis_l, m_dead_l = [], [], [], [], [], [], []
    t_pos_l, t_nrm_l, t_uv_l, t_idx_l, t_age_l = [], [], [], [], []
    l_pos_l, l_q_l, l_s_l, l_p_l = [], [], [], []
    b_pos_l, b_q_l, b_s_l = [], [], []
    a_pos_l, a_q_l, a_s_l = [], [], []
    m_voff, t_voff = 0, 0
    first_inst = None
    total_crown_leaves = 0
    total_crown_acorns = 0

    for ti, skel in enumerate(skels):
        r_m_eff = min(r_manifold_min, max(0.010, float(skel["dbh_m"]) * 0.14))
        mesh = build_cambium_manifold_and_twigs(
            skel["pos"], skel["par"], skel["rads"], skel["ord"], skel["dead"],
            skel["buttress_chains"], bark_h_01,
            bark_depth_mm=0.0, r_manifold_min=r_m_eff, voxel_m=voxel_m, y_ground=0.0,
            tile_m=OAK_BARK_TILE_M, seam_away_xz=seam_dir,
        )
        m_pos_l.append(mesh.manifold_pos)
        m_nrm_l.append(mesh.manifold_nrm)
        m_uv_l.append(mesh.manifold_uv)
        m_idx_l.append(mesh.manifold_idx + np.uint32(m_voff))
        m_age_l.append(mesh.manifold_bark_age)
        m_fis_l.append(mesh.manifold_fissure)
        m_dead_l.append(mesh.manifold_dead)
        m_voff += len(mesh.manifold_pos)

        if len(mesh.twigs_idx) > 0:
            t_pos_l.append(mesh.twigs_pos)
            t_nrm_l.append(mesh.twigs_nrm)
            t_uv_l.append(mesh.twigs_uv)
            t_idx_l.append(mesh.twigs_idx + np.uint32(t_voff))
            t_age_l.append(mesh.twigs_age)
            t_voff += len(mesh.twigs_pos)

        inst = populate_black_oak_micro_organs(
            skel, seed=seed + ti * 37,
            include_litter=(litter_scale_per_tree > 0.0),
            litter_scale=litter_scale_per_tree,
        )
        # Append real 3D woody 1-yr lateral spur shoots into the twigs mesh (ZERO floating leaves!)
        spur_segs = inst.get("spur_segs", [])
        if spur_segs:
            n_sp = len(spur_segs)
            sp_p0 = np.asarray([s[0] for s in spur_segs], dtype=np.float32)
            sp_p1 = np.asarray([s[1] for s in spur_segs], dtype=np.float32)
            sp_r0 = np.asarray([s[2] for s in spur_segs], dtype=np.float32)
            sp_r1 = np.asarray([s[3] for s in spur_segs], dtype=np.float32)
            sp_d = sp_p1 - sp_p0
            sp_l = np.maximum(np.linalg.norm(sp_d, axis=1, keepdims=True), 1e-4)
            sp_u = sp_d / sp_l
            ref = np.where(np.abs(sp_u[:, 1:2]) < 0.85, np.array([0.0, 1.0, 0.0], np.float32), np.array([1.0, 0.0, 0.0], np.float32))
            ax1 = np.cross(sp_u, ref)
            ax1 /= np.maximum(np.linalg.norm(ax1, axis=1, keepdims=True), 1e-5)
            ax2 = np.cross(sp_u, ax1)
            n_sid = 5
            angs = np.linspace(0.0, 2.0 * math.pi, n_sid, endpoint=False, dtype=np.float32)
            ca, sa = np.cos(angs)[None, :, None], np.sin(angs)[None, :, None]
            nrm_ring = ax1[:, None, :] * ca + ax2[:, None, :] * sa
            v_b = sp_p0[:, None, :] + nrm_ring * sp_r0[:, None, None]
            v_t = sp_p1[:, None, :] + nrm_ring * sp_r1[:, None, None]
            sp_pos = np.concatenate([v_b, v_t], axis=1).reshape(-1, 3).astype(np.float32)
            sp_nrm = np.concatenate([nrm_ring, nrm_ring], axis=1).reshape(-1, 3).astype(np.float32)
            uv_b = np.stack([np.broadcast_to(np.linspace(0.0, 1.0, n_sid, endpoint=False)[None, :], (n_sp, n_sid)), np.zeros((n_sp, n_sid))], axis=-1)
            uv_t = np.stack([np.broadcast_to(np.linspace(0.0, 1.0, n_sid, endpoint=False)[None, :], (n_sp, n_sid)), np.broadcast_to(sp_l * 2.0, (n_sp, n_sid))], axis=-1)
            sp_uv = np.concatenate([uv_b, uv_t], axis=1).reshape(-1, 2).astype(np.float32)
            base_v = (np.arange(n_sp, dtype=np.uint32) * np.uint32(2 * n_sid))[:, None]
            ks = np.arange(n_sid, dtype=np.uint32)[None, :]
            kn = (ks + 1) % n_sid
            t1 = np.stack([base_v + ks, base_v + kn, base_v + n_sid + kn], axis=-1)
            t2 = np.stack([base_v + ks, base_v + n_sid + kn, base_v + n_sid + ks], axis=-1)
            sp_idx = np.concatenate([t1, t2], axis=1).reshape(-1).astype(np.uint32) + np.uint32(t_voff)
            t_pos_l.append(sp_pos)
            t_nrm_l.append(sp_nrm)
            t_uv_l.append(sp_uv)
            t_idx_l.append(sp_idx)
            t_age_l.append(np.zeros(len(sp_pos), dtype=np.float32))
            t_voff += len(sp_pos)
        # Strict physical attachment invariant for ALL crown organs (leaves, buds, acorns):
        # Prune ANY crown leaf/bud/acorn > 1.8 cm from meshed wood, AND prune sparse outlier leaves on sub-pixel tips!
        n_cl_i = int(inst.get("n_crown_leaves", len(inst["leaf_pos"])))
        if len(mesh.manifold_pos) > 0 or len(t_pos_l) > 0:
            from scipy.spatial import cKDTree
            wood_parts = [mesh.manifold_pos]
            if len(mesh.twigs_pos) > 0:
                wood_parts.append(mesh.twigs_pos)
            if spur_segs:
                wood_parts.append(sp_pos)
            wood_tree = cKDTree(np.concatenate(wood_parts, axis=0))
            if n_cl_i > 0:
                lp_all = inst["leaf_pos"]
                lp_crown = lp_all[:n_cl_i]
                d_wood, _ = wood_tree.query(lp_crown, workers=-1)
                # Scale neighbor-support radius to tree height (0.14 m on Year-15 sapling -> 0.28 m on mature oaks!)
                r_supp = min(0.28, max(0.14, float(skel["height_m"]) * 0.022))
                k_nb = min(9, len(lp_crown))
                d_nb, _ = cKDTree(lp_crown).query(lp_crown, k=k_nb, workers=-1)
                d_kth = d_nb[:, -1] if k_nb > 1 else np.zeros(len(lp_crown), dtype=np.float32)
                keep_cl = (d_wood <= 0.018) & (d_kth <= r_supp)
                if n_cl_i >= 4 and inst.get("best_macro_shoot") is not None:
                    keep_cl[-4:] = d_wood[-4:] <= 0.025
                if not bool(keep_cl.all()):
                    keep_full = np.ones(len(lp_all), dtype=bool)
                    keep_full[:n_cl_i] = keep_cl
                    inst["leaf_pos"] = inst["leaf_pos"][keep_full]
                    inst["leaf_quat"] = inst["leaf_quat"][keep_full]
                    inst["leaf_scale"] = inst["leaf_scale"][keep_full]
                    inst["leaf_proto"] = inst["leaf_proto"][keep_full]
                    inst["n_crown_leaves"] = int(keep_cl.sum())
            if len(inst["bud_pos"]) > 0:
                d_bud, _ = wood_tree.query(inst["bud_pos"], workers=-1)
                keep_b = d_bud <= 0.018
                if not bool(keep_b.all()):
                    inst["bud_pos"] = inst["bud_pos"][keep_b]
                    inst["bud_quat"] = inst["bud_quat"][keep_b]
                    inst["bud_scale"] = inst["bud_scale"][keep_b]
            n_ca_i = int(inst.get("n_crown_acorns", len(inst["acorn_pos"])))
            if n_ca_i > 0 and len(inst["acorn_pos"]) >= n_ca_i:
                d_ac, _ = wood_tree.query(inst["acorn_pos"][:n_ca_i], workers=-1)
                keep_ac = d_ac <= 0.020
                if not bool(keep_ac.all()):
                    keep_af = np.ones(len(inst["acorn_pos"]), dtype=bool)
                    keep_af[:n_ca_i] = keep_ac
                    inst["acorn_pos"] = inst["acorn_pos"][keep_af]
                    inst["acorn_quat"] = inst["acorn_quat"][keep_af]
                    inst["acorn_scale"] = inst["acorn_scale"][keep_af]
                    inst["n_crown_acorns"] = int(keep_ac.sum())

        if ti == 0:
            first_inst = inst
        total_crown_leaves += int(inst.get("n_crown_leaves", len(inst["leaf_pos"])))
        total_crown_acorns += int(inst.get("n_crown_acorns", len(inst["acorn_pos"])))
        if len(inst["leaf_pos"]):
            l_pos_l.append(inst["leaf_pos"])
            l_q_l.append(inst["leaf_quat"])
            l_s_l.append(inst["leaf_scale"])
            l_p_l.append(inst["leaf_proto"])
        if len(inst["bud_pos"]):
            b_pos_l.append(inst["bud_pos"])
            b_q_l.append(inst["bud_quat"])
            b_s_l.append(inst["bud_scale"])
        if len(inst["acorn_pos"]):
            a_pos_l.append(inst["acorn_pos"])
            a_q_l.append(inst["acorn_quat"])
            a_s_l.append(inst["acorn_scale"])

    arrays: dict[str, np.ndarray] = {
        "manifold_pos": np.concatenate(m_pos_l, axis=0),
        "manifold_nrm": np.concatenate(m_nrm_l, axis=0),
        "manifold_uv": np.concatenate(m_uv_l, axis=0),
        "manifold_idx": np.concatenate(m_idx_l, axis=0),
        "manifold_bark_age": np.concatenate(m_age_l, axis=0),
        "manifold_fissure": np.concatenate(m_fis_l, axis=0),
        "manifold_dead": np.concatenate(m_dead_l, axis=0),
        "twigs_pos": np.concatenate(t_pos_l, axis=0) if t_pos_l else np.zeros((0, 3), np.float32),
        "twigs_nrm": np.concatenate(t_nrm_l, axis=0) if t_nrm_l else np.zeros((0, 3), np.float32),
        "twigs_uv": np.concatenate(t_uv_l, axis=0) if t_uv_l else np.zeros((0, 2), np.float32),
        "twigs_idx": np.concatenate(t_idx_l, axis=0) if t_idx_l else np.zeros((0,), np.uint32),
        "twigs_age": np.concatenate(t_age_l, axis=0) if t_age_l else np.zeros((0,), np.float32),
        "leaf_pos": np.concatenate(l_pos_l, axis=0) if l_pos_l else np.zeros((0, 3), np.float32),
        "leaf_quat": np.concatenate(l_q_l, axis=0) if l_q_l else np.zeros((0, 4), np.float32),
        "leaf_scale": np.concatenate(l_s_l, axis=0) if l_s_l else np.zeros((0,), np.float32),
        "leaf_proto": np.concatenate(l_p_l, axis=0) if l_p_l else np.zeros((0,), np.int32),
        "bud_pos": np.concatenate(b_pos_l, axis=0) if b_pos_l else np.zeros((0, 3), np.float32),
        "bud_quat": np.concatenate(b_q_l, axis=0) if b_q_l else np.zeros((0, 4), np.float32),
        "bud_scale": np.concatenate(b_s_l, axis=0) if b_s_l else np.zeros((0,), np.float32),
        "acorn_pos": np.concatenate(a_pos_l, axis=0) if a_pos_l else np.zeros((0, 3), np.float32),
        "acorn_quat": np.concatenate(a_q_l, axis=0) if a_q_l else np.zeros((0, 4), np.float32),
        "acorn_scale": np.concatenate(a_s_l, axis=0) if a_s_l else np.zeros((0,), np.float32),
        "organ_bud_pos": organ_lib["bud"]["pos"],
        "organ_bud_nrm": organ_lib["bud"]["nrm"],
        "organ_bud_uv": organ_lib["bud"]["uv"],
        "organ_bud_idx": organ_lib["bud"]["idx"],
        "organ_acorn_cup_pos": organ_lib["acorn_cup"]["pos"],
        "organ_acorn_cup_nrm": organ_lib["acorn_cup"]["nrm"],
        "organ_acorn_cup_uv": organ_lib["acorn_cup"]["uv"],
        "organ_acorn_cup_idx": organ_lib["acorn_cup"]["idx"],
        "organ_acorn_nut_pos": organ_lib["acorn_nut"]["pos"],
        "organ_acorn_nut_nrm": organ_lib["acorn_nut"]["nrm"],
        "organ_acorn_nut_uv": organ_lib["acorn_nut"]["uv"],
        "organ_acorn_nut_idx": organ_lib["acorn_nut"]["idx"],
    }
    for k, lp in enumerate(organ_lib["leaves"]):
        arrays[f"organ_leaf_{k}_pos"] = lp["pos"]
        arrays[f"organ_leaf_{k}_nrm"] = lp["nrm"]
        arrays[f"organ_leaf_{k}_uv"] = lp["uv"]
        arrays[f"organ_leaf_{k}_idx"] = lp["idx"]

    np.savez(out_dir / "specimen_oak.npz", **arrays)
    cameras = cameras_override if cameras_override is not None else _select_oak_diagnostic_cameras(skels[0], first_inst)
    meta = {
        "species": "Quercus kelloggii",
        "seed": int(seed),
        "bark_tile_m": float(OAK_BARK_TILE_M),
        "sun_elevation_deg": float(sun_elevation_deg),
        "sun_rotation_deg": float(sun_rotation_deg),
        "cameras": cameras,
        "bark_mature_dir": bark_rel,
        "organs_dir": organs_rel,
        "leaf_cohorts": [lp["cohort"] for lp in organ_lib["leaves"]],
        "optics_summary": organ_lib["optics_summary"],
        "growth_constraints": {
            "soil_plane_floor_m": 0.05,
            "conifer_cambial_stub_occlusion_ratio": 0.24,
            "conifer_aged_bough_radius_deficit": "N/A (deciduous oak; conifer-only rule)",
            "max_ord1_trunk_ratio": float(BLACK_OAK_GENOME.max_ord1_trunk_ratio),
            "dead_stub_count_definition": "trunk-attached dead Order-1 stubs with radius > 5 mm",
            "crown_envelope_template": None,
            "height_band_pruning_cutoff": None,
        },
        "tree_stats": {
            "height_m": round(max(float(s["height_m"]) for s in skels), 2),
            "dbh_m": round(float(skels[0]["dbh_m"]), 3),
            "total_nodes": int(sum(len(s["pos"]) for s in skels)),
            "dead_stubs": int(sum(int(s.get("dead_stub_count", 0)) for s in skels)),
            "manifold_verts": int(len(arrays["manifold_pos"])),
            "manifold_tris": int(len(arrays["manifold_idx"]) // 3),
            "twigs_tris": int(len(arrays["twigs_idx"]) // 3),
            "n_leaves": int(len(arrays["leaf_pos"])),
            "n_crown_leaves": int(total_crown_leaves),
            "n_buds": int(len(arrays["bud_pos"])),
            "n_acorns": int(len(arrays["acorn_pos"])),
            "n_crown_acorns": int(total_crown_acorns),
            "voxel_m": float(voxel_m),
            "build_s": round(time.perf_counter() - t0, 2),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    st = meta["tree_stats"]
    print(
        f"[Specimen 2 · Quercus kelloggii · {out_dir.name}] H={st['height_m']}m DBH={st['dbh_m']}m | "
        f"nodes={st['total_nodes']} | manifold={st['manifold_tris']:,}T twigs={st['twigs_tris']:,}T | "
        f"leaves={st['n_leaves']:,} 3D 7-lobed, buds={st['n_buds']}, acorns={st['n_acorns']} | built in {st['build_s']}s",
        flush=True,
    )
    return out_dir


def compose_oak_proof_sheet(specimen_dir: Path, out_sheet: Path) -> Path:
    """Compose the Track 3B Cycles 6-panel proof sheet for Specimen 2 (*Quercus kelloggii*)."""
    raw_dir = specimen_dir / "raw"
    meta = json.loads((specimen_dir / "metadata.json").read_text(encoding="utf-8"))
    st = meta["tree_stats"]

    bg = (22, 24, 28)
    fg = (232, 234, 238)
    sub = (165, 172, 182)
    accent = (176, 198, 124)

    def _font(sz: int):
        for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, sz)
            except OSError:
                continue
        return ImageFont.load_default()

    f_title = _font(26)
    f_sub = _font(15)
    f_cap = _font(16)

    pad = 24
    hdr_h = 74
    top_w, top_h = 720, 540
    bot_tall_w, bot_tall_h = 540, 675
    W = pad * 4 + top_w * 3
    H = hdr_h + (top_h + 36) + pad + (bot_tall_h + 36) + pad + 26
    canvas = Image.new("RGB", (W, H), bg)
    dr = ImageDraw.Draw(canvas)

    dr.text((pad, 18), "California Black Oak (Quercus kelloggii)  /  110-year open-grown tree, leaves & acorns", fill=fg, font=f_title)
    n_cl = int(st.get("n_crown_leaves", st["n_leaves"]))
    n_ca = int(st.get("n_crown_acorns", st["n_acorns"]))
    right_lbl = f"CYCLES OPTIX  ·  SEED {meta['seed']}  ·  {n_cl:,} CROWN LEAVES"
    bbox_r = dr.textbbox((0, 0), right_lbl, font=f_sub)
    dr.text((W - pad - (bbox_r[2] - bbox_r[0]), 24), right_lbl, fill=accent, font=f_sub)
    dr.line([(pad, hdr_h - 10), (W - pad, hdr_h - 10)], fill=(54, 58, 66), width=1)

    # Compute EXACT physical frame widths from camera distance & 36 mm full-frame lens (100% honest captions!)
    cams_m = meta.get("cameras", {})
    def _frame_w_m(key: str, default_m: float) -> float:
        c = cams_m.get(key)
        if not c:
            return default_m
        d = float(np.linalg.norm(np.asarray(c["eye"], np.float64) - np.asarray(c["target"], np.float64)))
        return d * (36.0 / float(c.get("lens_mm", 50.0)))

    macro_cm = int(round(_frame_w_m("macro_shoot", 0.22) * 100.0))
    crotch_m = _frame_w_m("crotch", 1.8)

    top_items = [
        (f"Macro shoot, ~{macro_cm} cm across (lobed oak leaves, buds & acorn)", "01_macro_shoot_30cm.png"),
        (f"Main fork and bark, ~{crotch_m:.1f} m across (blocky furrowed oak bark)", "02_crotch_bark_1m.png"),
        ("Main fork and bark, clay (geometry only, no color maps)", "03_crotch_clay_1m.png"),
    ]
    y_top = hdr_h
    for ci, (cap, fn) in enumerate(top_items):
        x0 = pad + ci * (top_w + pad)
        dr.text((x0, y_top), cap, fill=fg, font=f_cap)
        p_im = raw_dir / fn
        if p_im.is_file():
            im = Image.open(p_im).convert("RGB").resize((top_w, top_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y_top + 28))

    y_bot = y_top + top_h + 36 + pad
    can_w = W - pad * 4 - bot_tall_w * 2
    bot_specs = [
        ("Canopy upward  /  limbs & backlit oak foliage against clear sky", "04_canopy_upward_sky.png", pad, can_w, bot_tall_h),
        (f"Full tree  /  {st['height_m']} m mature California Black Oak", "05_full_tree_shaded.png", pad * 2 + can_w, bot_tall_w, bot_tall_h),
        ("Full tree, clay  /  trunk, limbs & base", "06_full_tree_clay.png", pad * 3 + can_w + bot_tall_w, bot_tall_w, bot_tall_h),
    ]
    for cap, fn, x0, tw, th in bot_specs:
        dr.text((x0, y_bot), cap, fill=fg, font=f_cap)
        p_im = raw_dir / fn
        if p_im.is_file():
            im = Image.open(p_im).convert("RGB")
            src_ar = im.width / float(im.height)
            dst_ar = tw / float(th)
            if src_ar > dst_ar:
                nw = int(round(im.height * dst_ar))
                left = (im.width - nw) // 2
                im = im.crop((left, 0, left + nw, im.height))
            else:
                nh = int(round(im.width / dst_ar))
                top = (im.height - nh) // 2
                im = im.crop((0, top, im.width, top + nh))
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y_bot + 28))

    foot = (
        f"Height {st['height_m']} m · Trunk diameter at breast height {st['dbh_m']*100:.0f} cm · "
        f"{n_cl:,} tree leaves, {n_ca} tree acorns (+ ground litter) · grown year-by-year from a seedling in 3D sky light"
    )
    dr.text((pad, H - 24), foot, fill=sub, font=f_sub)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_sheet, format="PNG")
    print(f"[Proof Sheet] Saved {out_sheet} ({W}x{H})", flush=True)
    return out_sheet


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build & Cycles-render Track 3B Specimen 2 (Quercus kelloggii).")
    ap.add_argument("--out-dir", type=Path, default=Path("qa/specimen_02_oak"))
    ap.add_argument("--sheet", type=Path, default=Path("qa/specimen_02_black_oak_cycles.png"))
    ap.add_argument("--seed", type=int, default=808)
    ap.add_argument("--voxel-mm", type=float, default=17.0)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    skel = grow_emergent_black_oak_skeleton(seed=args.seed, years=110)
    export_oak_bundle([skel], args.out_dir, seed=args.seed, voxel_m=args.voxel_mm * 0.001)
    import gc
    gc.collect()
    if not args.no_render:
        blender_exe = Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
        script = Path(__file__).resolve().parents[2] / "examples" / "render_specimen_oak_cycles.py"
        cmd = [
            str(blender_exe), "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(script), "--",
            "--specimen-dir", str(args.out_dir.resolve()),
            "--samples", str(args.samples),
        ]
        print(f"[Cycles OptiX] Launching Blender 4.5.3 LTS ({args.samples} spp)...", flush=True)
        subprocess.run(cmd, check=True)
        compose_oak_proof_sheet(args.out_dir, args.sheet)


if __name__ == "__main__":
    main()
