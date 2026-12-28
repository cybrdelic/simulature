"""Track 3B Specimen 1: Millimeter-Scale *Pinus ponderosa* (Sierra Ponderosa Pine).

First-principles single-tree botanical specimen built to Track 3B Cycles OptiX fidelity:
  - High-resolution multi-order (Orders 0 -> 5) self-organizing morphogenesis driven by
    3D voxel Beer-Lambert sky light transport, Borchert-Honda photosynthate allocation,
    emergent shade-induced self-pruning (retaining weathered broken lower bole stubs),
    Leonardo/Murray hydraulic pipe scaling, and multi-order 3D Euler-Bernoulli elastica
    with compression-wood phototropic "J-hook" tip upturn.
  - Watertight C^2 smooth-min implicit cambium manifold (`cambium_manifold.py`) uniting
    flared root buttresses, mature lower bole, primary/secondary limbs & dead stubs with
    continuous age-dependent non-repeating Track 3B cork bark displacement (zero tubes
    poked into tubes, zero 900 mm repeating horizontal bands).
  - Fine Catmull-Rom Orders 3-5 woody shoots clothed directly in ~45,000-60,000 individually
    placed 3-needle *Pinus ponderosa* fascicles (135,000-180,000 real 3D needles with
    papery basal sheaths, stomatal wax rows, exact published Féret et al. 2017 `dataSpec_PDB`
    PROSPECT-D cohort reflectance & transmittance), terminal resinous winter buds, and
    Fibonacci (8, 13) parastichy woody cones (zero stamped bough clumps!).
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulature.flora.cambium_manifold import build_cambium_manifold_and_twigs
from simulature.flora.conifer_organs import (
    VARIANTS_PER_COHORT as PINE_VARIANTS,
    build_ponderosa_organ_library,
)
from simulature.flora.emergent_growth import PONDEROSA_GENOME, simulate_forest_growth
from simulature.flora.leaf_physics import GOLDEN_ANGLE
from simulature.flora.morphogenesis import _norm3, _ortho_basis

# Single authoritative Nishita afternoon sun direction shared with render_specimen_pine_cycles.py!
# Elevation 36 deg, azimuth 58 deg -> Z-up (sin58*cos36, cos58*cos36, sin36) -> Y-up (+0.686, +0.588, -0.429)
SUN_ELEV_DEG = 36.0
SUN_ROT_DEG = 58.0
SUN_DIR_YUP = np.array([
    math.sin(math.radians(SUN_ROT_DEG)) * math.cos(math.radians(SUN_ELEV_DEG)),
    math.sin(math.radians(SUN_ELEV_DEG)),
    -math.cos(math.radians(SUN_ROT_DEG)) * math.cos(math.radians(SUN_ELEV_DEG)),
], dtype=np.float32)
SUN_DIR_YUP_XZ = _norm3(np.array([float(SUN_DIR_YUP[0]), 0.0, float(SUN_DIR_YUP[2])], dtype=np.float32))
CAM_DIR_YUP_XZ = _norm3(np.array([0.78, 0.0, 0.62], dtype=np.float32))
BARK_TILE_M = 1.10


def _quat_from_y_up_axis(axis_y: np.ndarray, ref_z: np.ndarray) -> list[float]:
    """Return right-handed `(qx, qy, qz, qw)` quaternion mapping local `+Y` -> `axis_y`, `+Z` toward `ref_z`."""
    ry = _norm3(axis_y)
    rz_raw = ref_z - ry * float(np.dot(ref_z, ry))
    if float(np.linalg.norm(rz_raw)) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0], np.float32) if abs(float(ry[0])) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
        rz_raw = alt - ry * float(np.dot(alt, ry))
    rz = _norm3(rz_raw)
    rx = _norm3(np.cross(ry, rz))
    rz = _norm3(np.cross(rx, ry))

    r00, r01, r02 = float(rx[0]), float(ry[0]), float(rz[0])
    r10, r11, r12 = float(rx[1]), float(ry[1]), float(rz[1])
    r20, r21, r22 = float(rx[2]), float(ry[2]), float(rz[2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22))
        qw, qx, qy, qz = (r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22))
        qw, qx, qy, qz = (r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11))
        qw, qx, qy, qz = (r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def _quats_from_y_up_axes(axis_y: np.ndarray, ref_z: np.ndarray) -> np.ndarray:
    """Vectorized right-handed `(N, 4)` `(qx, qy, qz, qw)` quaternions mapping `+Y -> axis_y`, `+Z -> ref_z`."""
    ay = np.asarray(axis_y, dtype=np.float64)
    if len(ay) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    ry = ay / np.maximum(np.linalg.norm(ay, axis=1, keepdims=True), 1e-12)
    rz_ref = np.broadcast_to(np.asarray(ref_z, dtype=np.float64), ry.shape).copy()
    dot = (rz_ref * ry).sum(axis=1, keepdims=True)
    rz_raw = rz_ref - ry * dot
    bad = np.linalg.norm(rz_raw, axis=1) < 1e-4
    if bad.any():
        alt = np.where(np.abs(ry[bad, 0:1]) < 0.85, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        rz_raw[bad] = alt - ry[bad] * (alt * ry[bad]).sum(axis=1, keepdims=True)
    rz = rz_raw / np.maximum(np.linalg.norm(rz_raw, axis=1, keepdims=True), 1e-12)
    rx = np.cross(ry, rz)
    rx /= np.maximum(np.linalg.norm(rx, axis=1, keepdims=True), 1e-12)
    rz = np.cross(rx, ry)
    rz /= np.maximum(np.linalg.norm(rz, axis=1, keepdims=True), 1e-12)

    r00, r01, r02 = rx[:, 0], ry[:, 0], rz[:, 0]
    r10, r11, r12 = rx[:, 1], ry[:, 1], rz[:, 1]
    r20, r21, r22 = rx[:, 2], ry[:, 2], rz[:, 2]
    tr = r00 + r11 + r22
    qw = np.empty(len(ay), dtype=np.float64)
    qx = np.empty(len(ay), dtype=np.float64)
    qy = np.empty(len(ay), dtype=np.float64)
    qz = np.empty(len(ay), dtype=np.float64)

    m0 = tr > 0.0
    m1 = (~m0) & (r00 > r11) & (r00 > r22)
    m2 = (~m0) & (~m1) & (r11 > r22)
    m3 = (~m0) & (~m1) & (~m2)
    if m0.any():
        s = np.sqrt(tr[m0] + 1.0) * 2.0
        qw[m0], qx[m0], qy[m0], qz[m0] = 0.25 * s, (r21[m0] - r12[m0]) / s, (r02[m0] - r20[m0]) / s, (r10[m0] - r01[m0]) / s
    if m1.any():
        s = 2.0 * np.sqrt(np.maximum(1e-12, 1.0 + r00[m1] - r11[m1] - r22[m1]))
        qw[m1], qx[m1], qy[m1], qz[m1] = (r21[m1] - r12[m1]) / s, 0.25 * s, (r01[m1] + r10[m1]) / s, (r02[m1] + r20[m1]) / s
    if m2.any():
        s = 2.0 * np.sqrt(np.maximum(1e-12, 1.0 + r11[m2] - r00[m2] - r22[m2]))
        qw[m2], qx[m2], qy[m2], qz[m2] = (r02[m2] - r20[m2]) / s, (r01[m2] + r10[m2]) / s, 0.25 * s, (r12[m2] + r21[m2]) / s
    if m3.any():
        s = 2.0 * np.sqrt(np.maximum(1e-12, 1.0 + r22[m3] - r00[m3] - r11[m3]))
        qw[m3], qx[m3], qy[m3], qz[m3] = (r10[m3] - r01[m3]) / s, (r02[m3] + r20[m3]) / s, (r12[m3] + r21[m3]) / s, 0.25 * s
    q = np.stack([qx, qy, qz, qw], axis=-1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return q.astype(np.float32)


def grow_highres_ponderosa_skeleton(
    *,
    height_m: float = 22.5,
    dbh_m: float = 0.66,
    seed: int = 747,
    years: int = 110,
    wind_vector_yup: tuple[float, float, float] = (0.04, 0.0, 0.02),
    snow_load_kg_m2: float = 0.0,
) -> dict:
    """Grow a *Pinus ponderosa* specimen strictly year-by-year from a Year-0 seedling inside a shared
    17-ray 3D Beer-Lambert sky-dome light field via Extended Borchert-Honda vascular allocation,
    emergent shade-intolerance self-pruning, real annual cambial rings, and progressive 5-year
    Euler-Bernoulli gravity sag + compression-wood recovery (ZERO prescribed `env_r` templates!).
    """
    _ = (height_m, dbh_m, snow_load_kg_m2)  # emergent height & DBH arise naturally from genome + environment
    snaps = simulate_forest_growth(
        [{"origin_xz": (0.0, 0.0), "genome": PONDEROSA_GENOME, "seed": seed, "plant_year": 0}],
        years=int(years),
        snapshot_years=(int(years),),
        wind_vector_yup=wind_vector_yup,
    )
    return snaps[int(years)][0]


def populate_ponderosa_micro_organs(skel: dict, seed: int = 747, *, include_litter: bool = True, litter_scale: float = 1.0) -> dict:
    """Place ~45,000-65,000 individual 3-needle fascicles, ~800 terminal buds & ~55 Fibonacci cones
    strictly along every unique living outer shoot (ZERO stamped bough clumps!).
    """
    rng = np.random.default_rng(seed + 19)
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
        children[int(par[i])].append(i)

    fasc_pos_chunks: list[np.ndarray] = []
    fasc_dir_chunks: list[np.ndarray] = []
    fasc_scl_chunks: list[np.ndarray] = []
    fasc_pro_chunks: list[np.ndarray] = []

    bud_pos: list[list[float]] = []
    bud_dir: list[list[float]] = []
    bud_scl: list[float] = []

    cone_pos: list[list[float]] = []
    cone_dir: list[list[float]] = []
    cone_ref: list[list[float]] = []
    cone_scl: list[float] = []

    # Track sunlit cone-bearing terminal shoots for the 30 cm macro camera!
    macro_candidates: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    covered_seg: set[int] = set()
    tip_nodes = [i for i in range(trunk_len, N) if len(children[i]) == 0 and bool(live[i]) and not bool(dead[i])]
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # First-principles physiological needle retention (ZERO hardcoded crown envelopes!):
    #   1) Every living terminal bud carries a 1-3 yr sunlit apical brush (`0..0.38 m` back from terminal bud).
    #   2) EVERY living sunlit fine branchlet aged <= 5 yrs (Orders 2/3/4 or outer Order-1 tips, r <= 15 mm, PAR >= 0.15)
    #      naturally retains its 18-22 cm 3-needle fascicles (senescing smoothly with shoot age 1->5 yrs & shade!),
    #      clothing the ENTIRE living conifer shoot skeleton into lush, voluminous billowing Sierra Ponderosa clouds!
    for tip_i in tip_nodes:
        p_tip = pos[tip_i]
        p_par_i = int(par[tip_i])
        if p_par_i < 0 or bool(dead[p_par_i]):
            continue
        d_tip = _norm3(p_tip - pos[p_par_i])
        bud_pos.append(p_tip.tolist())
        bud_dir.append(d_tip.tolist())
        bud_scl.append(float(rng.uniform(0.88, 1.18)))

        # Real Pinus ponderosa 4-5 yr physiological needle retention along living terminal shoots (0.44..0.68 m)!
        max_reach = float(rng.uniform(0.44, 0.68))
        shoot_len_scl = float(rng.uniform(0.88, 1.22))
        s_back = 0.0
        cur = tip_i
        az_cur = float(rng.uniform(0.0, 2.0 * math.pi))
        shoot_cone_pos: np.ndarray | None = None

        while cur > 0 and s_back < max_reach and not bool(dead[cur]):
            p_cur_par = int(par[cur])
            if p_cur_par < 0 or bool(dead[p_cur_par]):
                break
            if cur in covered_seg and s_back > 0.14:
                break
            covered_seg.add(cur)

            p_a = pos[cur]
            p_b = pos[p_cur_par]
            seg_v = p_a - p_b
            seg_l = float(np.linalg.norm(seg_v))
            if seg_l < 1e-4:
                break
            d_shoot = seg_v / seg_l
            u_s, v_s = _ortho_basis(d_shoot)
            sky_proj = up_world - d_shoot * float(np.dot(up_world, d_shoot))
            if float(np.linalg.norm(sky_proj)) > 1e-3:
                v_s = _norm3(sky_proj)
                u_s = _norm3(np.cross(d_shoot, v_s))

            # Tip-concentrated Ponderosa needle brushes: tight dense apical tufts thinning cleanly on older 4-5 yr rear wood!
            dense_s = 0.0033 if len(tip_nodes) > 6500 else (0.0029 if len(tip_nodes) > 3500 else 0.0026)
            step_s = dense_s if s_back < 0.26 else (dense_s * 1.55)
            use_l = min(seg_l, max_reach - s_back)
            n_f = max(4, int(round(use_l / step_s)))
            r_a, r_b = float(rads[cur]), float(rads[p_cur_par])
            q_loc = float(par_q[cur])

            ks = (np.arange(n_f, dtype=np.float32) + 0.5) / float(n_f)
            dist_from_bud = s_back + ks * use_l
            keep_m = dist_from_bud >= 0.011
            if keep_m.any():
                ks = ks[keep_m]
                dist_from_bud = dist_from_bud[keep_m]
                M_k = len(ks)
                pt_axis = p_a[None, :] - d_shoot[None, :] * (ks[:, None] * use_l)
                r_loc = r_a * (1.0 - ks * (use_l / seg_l)) + r_b * (ks * (use_l / seg_l))
                az_arr = az_cur + GOLDEN_ANGLE * np.arange(1, M_k + 1, dtype=np.float32)
                az_cur = float(az_arr[-1])
                # Natural upward-phototropic needle bias + organic clump jitter (breaks symmetrical round bottlebrush!)
                az_w = az_arr - 0.24 * np.sin(az_arr - 0.5 * math.pi) + rng.uniform(-0.22, 0.22, size=M_k).astype(np.float32)
                sin_az = np.sin(az_w)
                rad_dir = u_s[None, :] * np.cos(az_w)[:, None] + v_s[None, :] * sin_az[:, None]
                att_p = pt_axis + rad_dir * np.maximum(0.001, r_loc - 0.0008)[:, None]

                t_coh = np.clip(dist_from_bud / max_reach, 0.0, 1.0)
                cone_rad = np.radians(20.0 + 48.0 * (t_coh ** 0.85) + rng.uniform(-10.0, 10.0, size=M_k).astype(np.float32))
                f_dir = d_shoot[None, :] * np.cos(cone_rad)[:, None] + rad_dir * np.sin(cone_rad)[:, None]
                # Asymmetric phototropic crest (+up on top side) + gravity droop (-up on lower side) -> real directional sprays!
                f_dir[:, 1] += np.where(sin_az >= 0.0, 0.22 * (1.0 - 0.4 * t_coh), -0.20 * (0.4 + 0.6 * t_coh))
                f_dir /= np.maximum(np.linalg.norm(f_dir, axis=1, keepdims=True), 1e-6)

                coh_arr = np.where(
                    dist_from_bud < 0.095, 0 if q_loc >= 0.20 else 1,
                    np.where(
                        dist_from_bud < 0.240, 1 if q_loc >= 0.18 else 2,
                        np.where(rng.random(M_k) < 0.10, 3, 2),
                    ),
                ).astype(np.int32)
                pro_arr = coh_arr * PINE_VARIANTS + rng.integers(0, PINE_VARIANTS, size=M_k, dtype=np.int32)
                vigor_len = 0.84 + 0.26 * float(np.clip(q_loc, 0.0, 1.0))
                len_env = 0.86 + 0.20 * np.sin((0.15 + 0.72 * t_coh) * math.pi)
                scl_arr = (shoot_len_scl * vigor_len * len_env * rng.uniform(0.88, 1.12, size=M_k)).astype(np.float32)

                fasc_pos_chunks.append(att_p.astype(np.float32))
                fasc_dir_chunks.append(f_dir.astype(np.float32))
                fasc_scl_chunks.append(scl_arr)
                fasc_pro_chunks.append(pro_arr)

            # Place 3D Fibonacci-scaled Ponderosa pine cones (single or paired!) on sunlit mid/upper 2nd-year shoots!
            seg_s0, seg_s1 = s_back, s_back + use_l
            if (
                shoot_cone_pos is None
                and seg_s0 < 0.28
                and seg_s1 > 0.08
                and p_a[1] > skel["height_m"] * 0.40
                and q_loc > 0.36
                and float(rng.random()) < 0.10
                and len(cone_pos) < 110
            ):
                s_c = float(np.clip(rng.uniform(0.11, 0.24), seg_s0 + 0.015, max(seg_s0 + 0.015, seg_s1 - 0.015)))
                f_c = float(np.clip((s_c - seg_s0) / max(seg_l, 1e-4), 0.05, 0.95))
                pt_c_ax = p_a - d_shoot * (f_c * seg_l)
                r_c = r_a * (1.0 - f_c) + r_b * f_c
                n_pair = 2 if (float(rng.random()) < 0.35 and len(cone_pos) + 1 < 110) else 1
                sgn0 = float(rng.choice([-1.0, 1.0]))
                for cp_i in range(n_pair):
                    sgn_c = sgn0 if cp_i == 0 else -sgn0
                    c_side = _norm3(u_s * sgn_c + d_shoot * (0.28 - 0.14 * cp_i) - v_s * 0.20)
                    c_dir_v = _norm3(c_side * 0.64 + np.array([0.0, -0.76, 0.0], np.float32))
                    c_pt = pt_c_ax + c_side * max(0.005, r_c)
                    cone_pos.append(c_pt.tolist())
                    cone_dir.append(c_dir_v.tolist())
                    cone_ref.append(d_shoot.tolist())
                    cone_scl.append(float(rng.uniform(0.86, 1.16)))
                    if shoot_cone_pos is None:
                        shoot_cone_pos = c_pt.copy()

            s_back += use_l
            cur = p_cur_par

        if shoot_cone_pos is not None and p_tip[1] > skel["height_m"] * 0.42:
            r_h = math.hypot(float(p_tip[0] - origin[0]), float(p_tip[2] - origin[2]))
            out_u = np.array([float(p_tip[0] - origin[0]), 0.0, float(p_tip[2] - origin[2])], dtype=np.float32) / max(r_h, 1e-4)
            sun_facing = float(np.dot(out_u, SUN_DIR_YUP_XZ))
            rel_all = pos - p_tip[None, :]
            proj_out = rel_all @ out_u
            perp_d = np.linalg.norm(rel_all - proj_out[:, None] * out_u[None, :], axis=1)
            n_occl = int(((proj_out > 0.05) & (proj_out < 1.20) & (perp_d < 0.42)).sum())
            proj_sun = rel_all @ SUN_DIR_YUP
            perp_sun = np.linalg.norm(rel_all - proj_sun[:, None] * SUN_DIR_YUP[None, :], axis=1)
            n_sun_occ = int(((proj_sun > 0.06) & (proj_sun < 3.5) & (perp_sun < 0.45)).sum())
            score = r_h * 2.0 + sun_facing * 5.5 - n_occl * 6.0 - n_sun_occ * 4.5 + 2.0 * float(par_q[tip_i])
            macro_candidates.append((score, p_tip.copy(), d_tip.copy(), shoot_cone_pos.copy()))

    # 2. Strict slender-shoot & annual-age needle retention (ZERO needles plastered onto thick 2-4 cm woody limbs!):
    #    Only uncovered slender living outer shoots (Orders 3-4 r <= 9.5 mm, OR recent <= 5 yr shoots r <= 12 mm,
    #    PAR >= 0.12) retain fascicles — builds lush billowing Sierra pine cushions while keeping thick wood open!
    rem_segs = [
        i for i in range(trunk_len, N)
        if (i not in covered_seg)
        and (not bool(dead[i]))
        and int(par[i]) >= 0
        and (not bool(dead[int(par[i])]))
        and (
            (int(ord_arr[i]) >= 3 and float(rads[i]) <= 0.0095)
            or (int(age_arr[i]) <= 5 and int(ord_arr[i]) >= 1 and float(rads[i]) <= 0.0120)
        )
        and float(par_q[i]) >= 0.12
    ]
    max_extra_f = 340000
    if rem_segs and max_extra_f > 0:
        total_rem_m = sum(float(np.linalg.norm(pos[i] - pos[int(par[i])])) for i in rem_segs)
        step_rem_base = max(0.0044, total_rem_m / float(max_extra_f))
        for cur in rem_segs:
            p_cur_par = int(par[cur])
            p_a, p_b = pos[cur], pos[p_cur_par]
            seg_v = p_a - p_b
            seg_l = float(np.linalg.norm(seg_v))
            if seg_l < 0.010:
                continue
            d_shoot = seg_v / seg_l
            u_s, v_s = _ortho_basis(d_shoot)
            sky_proj = up_world - d_shoot * float(np.dot(up_world, d_shoot))
            if float(np.linalg.norm(sky_proj)) > 1e-3:
                v_s = _norm3(sky_proj)
                u_s = _norm3(np.cross(d_shoot, v_s))

            q_loc = float(par_q[cur])
            r_a, r_b = float(rads[cur]), float(rads[p_cur_par])
            cal_sp = 1.0 + 0.65 * float(np.clip((r_a - 0.0035) / 0.007, 0.0, 1.0))
            step_s = step_rem_base * cal_sp
            n_f = max(3, int(round(seg_l / step_s)))
            ks = (np.arange(n_f, dtype=np.float32) + 0.5) / float(n_f)
            pt_axis = p_a[None, :] - d_shoot[None, :] * (ks[:, None] * seg_l)
            r_loc = r_a * (1.0 - ks) + r_b * ks
            az_arr = float(rng.uniform(0.0, 2.0 * math.pi)) + GOLDEN_ANGLE * np.arange(n_f, dtype=np.float32)
            az_w = az_arr - 0.22 * np.sin(az_arr - 0.5 * math.pi) + rng.uniform(-0.22, 0.22, size=n_f).astype(np.float32)
            sin_az = np.sin(az_w)
            rad_dir = u_s[None, :] * np.cos(az_w)[:, None] + v_s[None, :] * sin_az[:, None]
            att_p = pt_axis + rad_dir * np.maximum(0.001, r_loc - 0.0008)[:, None]

            r_f = float(np.clip((r_a - 0.0025) / 0.0085, 0.0, 1.0))
            cone_rad = np.radians(34.0 + 28.0 * r_f + rng.uniform(-10.0, 10.0, size=n_f).astype(np.float32))
            f_dir = d_shoot[None, :] * np.cos(cone_rad)[:, None] + rad_dir * np.sin(cone_rad)[:, None]
            f_dir[:, 1] += np.where(sin_az >= 0.0, 0.18, -0.22)
            f_dir /= np.maximum(np.linalg.norm(f_dir, axis=1, keepdims=True), 1e-6)

            if r_a <= 0.0048 and q_loc >= 0.34:
                coh_val = 0 if float(rng.random()) < 0.32 else 1
            elif q_loc >= 0.24:
                coh_val = 1
            else:
                coh_val = 2
            coh_arr = np.where((r_a > 0.0068) & (rng.random(n_f) < 0.12), 3, coh_val).astype(np.int32)
            pro_arr = coh_arr * PINE_VARIANTS + rng.integers(0, PINE_VARIANTS, size=n_f, dtype=np.int32)
            scl_arr = (rng.uniform(0.84, 1.12, size=n_f) * (0.85 + 0.22 * q_loc)).astype(np.float32)

            fasc_pos_chunks.append(att_p.astype(np.float32))
            fasc_dir_chunks.append(f_dir.astype(np.float32))
            fasc_scl_chunks.append(scl_arr)
            fasc_pro_chunks.append(pro_arr)

    if not macro_candidates and tip_nodes:
        best_t = max(tip_nodes, key=lambda k: float(pos[k, 0] + pos[k, 2]) + float(par_q[k]) * 3.0)
        p_t = pos[best_t]
        p_p = pos[int(par[best_t])]
        d_t = _norm3(p_t - p_p)
        c_pt = p_t - d_t * 0.14
        c_dir_v = _norm3(np.array([float(d_t[0]) * 0.5, -0.82, float(d_t[2]) * 0.5], np.float32))
        cone_pos.append(c_pt.tolist())
        cone_dir.append(c_dir_v.tolist())
        cone_ref.append(d_t.tolist())
        cone_scl.append(1.0)
        macro_candidates.append((10.0, p_t.copy(), d_t.copy(), c_pt.copy()))

    macro_candidates.sort(key=lambda x: x[0], reverse=True)
    best_macro = macro_candidates[0] if macro_candidates else None

    # 3. Natural IRREGULARLY LOBED & EXPONENTIALLY FADING forest-floor litterfall (dense real 3D needle duff + cones!)
    if include_litter and litter_scale > 0.0:
        r_lit = max(2.2, float(np.hypot(pos[:, 0] - origin[0], pos[:, 2] - origin[2]).max()) * 1.35)
        n_cone_clusters = max(4, int(round(28 * litter_scale)))
        for _ in range(n_cone_clusters):
            ang_g = float(rng.uniform(0.0, 2.0 * math.pi))
            lobe_g = 1.0 + 0.35 * math.cos(2.0 * ang_g - 0.7) + 0.25 * math.sin(3.0 * ang_g + 1.1)
            rad_g = float(0.5 + rng.exponential(scale=r_lit * 0.45) * lobe_g)
            rad_g = min(rad_g, 15.0)
            gx, gz = float(origin[0]) + math.cos(ang_g) * rad_g, float(origin[2]) + math.sin(ang_g) * rad_g
            for _ in range(int(rng.integers(2, 5))):
                cx_l = gx + float(rng.normal(0.0, 0.36))
                cz_l = gz + float(rng.normal(0.0, 0.36))
                yaw_l = float(rng.uniform(0.0, 2.0 * math.pi))
                c_dir_v = _norm3(np.array([math.cos(yaw_l), float(rng.uniform(0.04, 0.22)), math.sin(yaw_l)], np.float32))
                cone_pos.append([cx_l, 0.022, cz_l])
                cone_dir.append(c_dir_v.tolist())
                cone_ref.append(up_world.tolist())
                cone_scl.append(float(rng.uniform(0.74, 1.08)))

        n_lit_f = max(500, int(round(28000 * litter_scale)))
        ang_lf = rng.uniform(0.0, 2.0 * math.pi, size=n_lit_f).astype(np.float32)
        lobe_lf = (1.0 + 0.34 * np.cos(2.0 * ang_lf - 0.7) + 0.22 * np.sin(3.0 * ang_lf + 1.1)).astype(np.float32)
        rad_lf = np.minimum(17.5, 0.42 + rng.exponential(scale=r_lit * 0.52, size=n_lit_f).astype(np.float32) * lobe_lf)
        yaw_lf = rng.uniform(0.0, 2.0 * math.pi, size=n_lit_f).astype(np.float32)
        lit_p = np.stack([
            float(origin[0]) + np.cos(ang_lf) * rad_lf,
            np.full(n_lit_f, 0.011, np.float32),
            float(origin[2]) + np.sin(ang_lf) * rad_lf,
        ], axis=-1)
        lit_d = np.stack([np.cos(yaw_lf), rng.uniform(0.01, 0.14, size=n_lit_f).astype(np.float32), np.sin(yaw_lf)], axis=-1)
        lit_d /= np.maximum(np.linalg.norm(lit_d, axis=1, keepdims=True), 1e-6)
        fasc_pos_chunks.append(lit_p)
        fasc_dir_chunks.append(lit_d)
        fasc_scl_chunks.append(rng.uniform(0.70, 1.08, size=n_lit_f).astype(np.float32))
        fasc_pro_chunks.append((3 * PINE_VARIANTS + rng.integers(0, PINE_VARIANTS, size=n_lit_f)).astype(np.int32))

    fasc_pos_arr = np.concatenate(fasc_pos_chunks, axis=0) if fasc_pos_chunks else np.zeros((0, 3), np.float32)
    fasc_dir_arr = np.concatenate(fasc_dir_chunks, axis=0) if fasc_dir_chunks else np.zeros((0, 3), np.float32)
    fasc_quat_arr = _quats_from_y_up_axes(fasc_dir_arr, up_world)
    fasc_scl_arr = np.concatenate(fasc_scl_chunks, axis=0) if fasc_scl_chunks else np.zeros((0,), np.float32)
    fasc_pro_arr = np.concatenate(fasc_pro_chunks, axis=0) if fasc_pro_chunks else np.zeros((0,), np.int32)

    bud_pos_arr = np.asarray(bud_pos, dtype=np.float32) if bud_pos else np.zeros((0, 3), np.float32)
    bud_quat_arr = _quats_from_y_up_axes(np.asarray(bud_dir, dtype=np.float32), up_world) if bud_dir else np.zeros((0, 4), np.float32)
    cone_pos_arr = np.asarray(cone_pos, dtype=np.float32) if cone_pos else np.zeros((0, 3), np.float32)
    cone_quat_arr = (
        np.asarray([_quat_from_y_up_axis(np.asarray(d, np.float32), np.asarray(r, np.float32)) for d, r in zip(cone_dir, cone_ref)], dtype=np.float32)
        if cone_dir else np.zeros((0, 4), np.float32)
    )

    return {
        "fascicle_pos": fasc_pos_arr,
        "fascicle_quat": fasc_quat_arr,
        "fascicle_scale": fasc_scl_arr,
        "fascicle_proto": fasc_pro_arr,
        "bud_pos": bud_pos_arr,
        "bud_quat": bud_quat_arr,
        "bud_scale": np.asarray(bud_scl, dtype=np.float32) if bud_scl else np.zeros((0,), np.float32),
        "cone_pos": cone_pos_arr,
        "cone_quat": cone_quat_arr,
        "cone_scale": np.asarray(cone_scl, dtype=np.float32) if cone_scl else np.zeros((0,), np.float32),
        "best_macro_shoot": best_macro,
    }


def _select_diagnostic_cameras(skel: dict, organs_inst: dict) -> dict:
    """Compute exact Y-up diagnostic cameras using ONE unified Nishita sun direction (`SUN_DIR_YUP_XZ`)."""
    pos = skel["pos"]
    par = skel["par"]
    rads = skel["rads"]
    ord_arr = skel["ord"]
    dead = skel["dead"]
    H = float(skel["height_m"])
    r_horiz_max = float(np.hypot(pos[:, 0], pos[:, 2]).max())

    # 1. Macro Shoot (30 cm close-up on an outermost DIRECT-SUNLIT unobstructed cone-bearing living shoot!)
    bm = organs_inst["best_macro_shoot"]
    if bm is not None:
        _, p_tip, d_tip, p_cone = bm
        target_m = 0.45 * p_tip + 0.55 * p_cone
        out_dir = _norm3(np.array([float(target_m[0]), 0.0, float(target_m[2])], np.float32))
        side_m = _norm3(np.cross(out_dir, np.array([0.0, 1.0, 0.0], np.float32)))
        if float(np.dot(side_m, SUN_DIR_YUP_XZ)) < 0.0:
            side_m = -side_m
        # Stand cleanly on the sunlit side ~0.52 m outside the shoot (bud + cone + sheaths illuminated directly!)
        cam_m = _norm3(out_dir * 0.65 + side_m * 0.45 + SUN_DIR_YUP_XZ * 0.40)
        eye_m = target_m + cam_m * 0.52 + np.array([0.0, -0.06, 0.0], np.float32)
    else:
        target_m = np.array([1.5, H * 0.65, 1.5], np.float32)
        eye_m = target_m + SUN_DIR_YUP_XZ * 0.50

    # 2. Branch Crotch Close-Up (1.2 m frame on a thick sunlit non-horizontal lower-crown mature cork-bark collar!)
    crotch_cands = []
    for i in range(skel["trunk_len"], len(pos)):
        if int(ord_arr[i]) == 1 and int(ord_arr[int(par[i])]) == 0 and not bool(dead[i]):
            p_j = pos[int(par[i])]
            h_f = float(p_j[1]) / max(H, 1.0)
            r_tr = float(rads[int(par[i])])
            if not (0.28 <= h_f <= 0.54) or r_tr < 0.16:
                continue
            d_l = _norm3(pos[i] - p_j)
            limb_h = _norm3(np.array([float(d_l[0]), 0.0, float(d_l[2])], np.float32))
            perp_h = _norm3(np.cross(np.array([0.0, 1.0, 0.0], np.float32), limb_h))
            if float(np.dot(perp_h, SUN_DIR_YUP_XZ)) < 0.0:
                perp_h = -perp_h
            # Stand ~45 deg off the true sun direction so 36 deg sun rakes dramatically across the plates & collar!
            cam_dir = _norm3(perp_h * 0.68 + SUN_DIR_YUP_XZ * 0.68 + limb_h * 0.12)
            # Keep crotch camera on the front hemisphere away from the single back trunk UV seam!
            front_align = float(np.dot(cam_dir, CAM_DIR_YUP_XZ))
            sun_lit_score = float(np.dot(cam_dir, SUN_DIR_YUP_XZ)) + 0.5 * float(np.dot(limb_h, SUN_DIR_YUP_XZ))
            tgt_try = p_j + d_l * 0.22 + np.array([0.0, 0.02, 0.0], np.float32)
            eye_try = tgt_try + cam_dir * (1.25 + r_tr * 2.4) + np.array([0.0, -0.38, 0.0], np.float32)
            v_ct = tgt_try - eye_try
            d_ct = float(np.linalg.norm(v_ct))
            u_ct = v_ct / max(d_ct, 1e-4)
            rel_n = pos - eye_try[None, :]
            proj_n = rel_n @ u_ct
            perp_n = np.linalg.norm(rel_n - proj_n[:, None] * u_ct[None, :], axis=1)
            n_occ = int(((proj_n > 0.12) & (proj_n < d_ct - 0.30) & (perp_n < 0.42) & (ord_arr >= 2)).sum())
            # Direct sun-ray visibility check so `02_crotch_bark_1m` ALWAYS shows mature cinnamon bark in direct raking sunlight!
            rel_sun = pos - tgt_try[None, :]
            proj_sun = rel_sun @ SUN_DIR_YUP
            perp_sun = np.linalg.norm(rel_sun - proj_sun[:, None] * SUN_DIR_YUP[None, :], axis=1)
            n_sun_occ = int(((proj_sun > 0.25) & (proj_sun < 12.0) & (perp_sun < 0.75) & (~dead)).sum())
            h_pref = 1.0 - abs(h_f - 0.34) * 3.0
            # Prefer naturally angled limbs (avoid 90 deg horizontal pipes!)
            slope_bonus = min(1.0, abs(float(d_l[1])) * 3.5) * 2.5
            sc = float(rads[i]) * 26.0 + sun_lit_score * 6.0 + front_align * 3.0 + slope_bonus + h_pref * 2.5 - n_occ * 5.0 - n_sun_occ * 0.45
            crotch_cands.append((sc, eye_try, tgt_try))
    if crotch_cands:
        crotch_cands.sort(key=lambda x: x[0], reverse=True)
        _, eye_c, target_c = crotch_cands[0]
    else:
        target_c = np.array([0.0, H * 0.36, 0.0], np.float32)
        eye_c = np.array([1.8, H * 0.34, 1.2], np.float32)

    # 3. Canopy Upward Against Sky (standing on sunlit side near trunk base looking up into sunlit undersides!)
    up_dir = _norm3(CAM_DIR_YUP_XZ * 0.55 + SUN_DIR_YUP_XZ * 0.45)
    eye_u = np.array([float(up_dir[0]) * 3.1, 1.75, float(up_dir[2]) * 3.1], dtype=np.float32)
    target_u = np.array([float(up_dir[0]) * 0.30, H * 0.72, float(up_dir[2]) * 0.30], dtype=np.float32)

    # 4. Full Mature Tree Portrait — HUMAN EYE LEVEL (y=2.0 m framing full 22.5 m tree + foreground shadow!)
    span = max(H, r_horiz_max * 2.15)
    dist_f = span * 1.48
    eye_f = np.array([float(CAM_DIR_YUP_XZ[0]) * dist_f, 2.05, float(CAM_DIR_YUP_XZ[2]) * dist_f], dtype=np.float32)
    target_f = np.array([0.0, H * 0.49, 0.0], dtype=np.float32)

    return {
        "macro_shoot": {"eye": eye_m.tolist(), "target": target_m.tolist(), "lens_mm": 85.0},
        "crotch":      {"eye": eye_c.tolist(), "target": target_c.tolist(), "lens_mm": 60.0},
        "canopy_up":   {"eye": eye_u.tolist(), "target": target_u.tolist(), "lens_mm": 30.0},
        "full_tree":   {"eye": eye_f.tolist(), "target": target_f.tolist(), "lens_mm": 40.0},
    }


def export_stand_bundle(
    skels: list[dict],
    out_dir: Path,
    *,
    shared_assets_dir: Path | None = None,
    seed: int = 747,
    voxel_m: float = 0.018,
    r_manifold_min: float = 0.022,
    seam_away_xz: tuple[float, float] | None = None,
    litter_scale_per_tree: float = 0.65,
    cameras_override: dict | None = None,
    sun_elevation_deg: float = SUN_ELEV_DEG,
    sun_rotation_deg: float = SUN_ROT_DEG,
) -> Path:
    """Export 1 or K emergent grown trees into ONE self-contained Cycles `.npz` + `metadata.json` bundle."""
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
        if bm.get("recipe", {}).get("species") == "ponderosa_pine_v8_sierra_vertical":
            need_bark = False
    if need_bark:
        from simulature.matter.bark import generate_ponderosa_oldgrowth_bark_pbr
        generate_ponderosa_oldgrowth_bark_pbr(
            bark_dir, res=2048, seed=404,
            trunk_circumference_mm=BARK_TILE_M * 1000.0, trunk_height_mm=BARK_TILE_M * 3000.0,
        )
    raw_h = np.asarray(Image.open(h16_path), dtype=np.float32)
    bark_h_01 = raw_h / (65535.0 if raw_h.max() > 255.0 else 255.0)
    organ_lib = build_ponderosa_organ_library(organs_dir, seed=seed)

    seam_dir = seam_away_xz if seam_away_xz is not None else (-float(CAM_DIR_YUP_XZ[0]), -float(CAM_DIR_YUP_XZ[2]))
    m_pos_l, m_nrm_l, m_uv_l, m_idx_l, m_age_l, m_fis_l, m_dead_l, m_rad_l = [], [], [], [], [], [], [], []
    t_pos_l, t_nrm_l, t_uv_l, t_idx_l, t_age_l = [], [], [], [], []
    f_pos_l, f_q_l, f_s_l, f_p_l = [], [], [], []
    b_pos_l, b_q_l, b_s_l = [], [], []
    c_pos_l, c_q_l, c_s_l = [], [], []
    m_voff, t_voff = 0, 0
    first_inst = None

    for ti, skel in enumerate(skels):
        # Adapt r_manifold_min slightly downward for slender saplings so young trunks stay watertight!
        r_m_eff = min(r_manifold_min, max(0.011, float(skel["dbh_m"]) * 0.14))
        mesh = build_cambium_manifold_and_twigs(
            skel["pos"], skel["par"], skel["rads"], skel["ord"], skel["dead"],
            skel["buttress_chains"], bark_h_01,
            bark_depth_mm=0.0, r_manifold_min=r_m_eff, voxel_m=voxel_m, y_ground=0.0,
            tile_m=BARK_TILE_M, seam_away_xz=seam_dir,
        )
        m_pos_l.append(mesh.manifold_pos)
        m_nrm_l.append(mesh.manifold_nrm)
        m_uv_l.append(mesh.manifold_uv)
        m_idx_l.append(mesh.manifold_idx + np.uint32(m_voff))
        m_age_l.append(mesh.manifold_bark_age)
        m_fis_l.append(mesh.manifold_fissure)
        m_dead_l.append(mesh.manifold_dead)
        m_rad_l.append(mesh.manifold_r_loc if mesh.manifold_r_loc is not None else (0.04 + 0.22 * mesh.manifold_bark_age).astype(np.float32))
        m_voff += len(mesh.manifold_pos)

        if len(mesh.twigs_idx) > 0:
            t_pos_l.append(mesh.twigs_pos)
            t_nrm_l.append(mesh.twigs_nrm)
            t_uv_l.append(mesh.twigs_uv)
            t_idx_l.append(mesh.twigs_idx + np.uint32(t_voff))
            t_age_l.append(mesh.twigs_age)
            t_voff += len(mesh.twigs_pos)

        inst = populate_ponderosa_micro_organs(
            skel, seed=seed + ti * 37,
            include_litter=(litter_scale_per_tree > 0.0),
            litter_scale=litter_scale_per_tree,
        )
        if ti == 0:
            first_inst = inst
        if len(inst["fascicle_pos"]):
            f_pos_l.append(inst["fascicle_pos"])
            f_q_l.append(inst["fascicle_quat"])
            f_s_l.append(inst["fascicle_scale"])
            f_p_l.append(inst["fascicle_proto"])
        if len(inst["bud_pos"]):
            b_pos_l.append(inst["bud_pos"])
            b_q_l.append(inst["bud_quat"])
            b_s_l.append(inst["bud_scale"])
        if len(inst["cone_pos"]):
            c_pos_l.append(inst["cone_pos"])
            c_q_l.append(inst["cone_quat"])
            c_s_l.append(inst["cone_scale"])

    arrays: dict[str, np.ndarray] = {
        "manifold_pos": np.concatenate(m_pos_l, axis=0),
        "manifold_nrm": np.concatenate(m_nrm_l, axis=0),
        "manifold_uv": np.concatenate(m_uv_l, axis=0),
        "manifold_idx": np.concatenate(m_idx_l, axis=0),
        "manifold_bark_age": np.concatenate(m_age_l, axis=0),
        "manifold_fissure": np.concatenate(m_fis_l, axis=0),
        "manifold_dead": np.concatenate(m_dead_l, axis=0),
        "manifold_radius": np.concatenate(m_rad_l, axis=0),
        "twigs_pos": np.concatenate(t_pos_l, axis=0) if t_pos_l else np.zeros((0, 3), np.float32),
        "twigs_nrm": np.concatenate(t_nrm_l, axis=0) if t_nrm_l else np.zeros((0, 3), np.float32),
        "twigs_uv": np.concatenate(t_uv_l, axis=0) if t_uv_l else np.zeros((0, 2), np.float32),
        "twigs_idx": np.concatenate(t_idx_l, axis=0) if t_idx_l else np.zeros((0,), np.uint32),
        "twigs_age": np.concatenate(t_age_l, axis=0) if t_age_l else np.zeros((0,), np.float32),
        "fascicle_pos": np.concatenate(f_pos_l, axis=0) if f_pos_l else np.zeros((0, 3), np.float32),
        "fascicle_quat": np.concatenate(f_q_l, axis=0) if f_q_l else np.zeros((0, 4), np.float32),
        "fascicle_scale": np.concatenate(f_s_l, axis=0) if f_s_l else np.zeros((0,), np.float32),
        "fascicle_proto": np.concatenate(f_p_l, axis=0) if f_p_l else np.zeros((0,), np.int32),
        "bud_pos": np.concatenate(b_pos_l, axis=0) if b_pos_l else np.zeros((0, 3), np.float32),
        "bud_quat": np.concatenate(b_q_l, axis=0) if b_q_l else np.zeros((0, 4), np.float32),
        "bud_scale": np.concatenate(b_s_l, axis=0) if b_s_l else np.zeros((0,), np.float32),
        "cone_pos": np.concatenate(c_pos_l, axis=0) if c_pos_l else np.zeros((0, 3), np.float32),
        "cone_quat": np.concatenate(c_q_l, axis=0) if c_q_l else np.zeros((0, 4), np.float32),
        "cone_scale": np.concatenate(c_s_l, axis=0) if c_s_l else np.zeros((0,), np.float32),
        "organ_bud_pos": organ_lib["bud"]["pos"],
        "organ_bud_nrm": organ_lib["bud"]["nrm"],
        "organ_bud_uv": organ_lib["bud"]["uv"],
        "organ_bud_idx": organ_lib["bud"]["idx"],
        "organ_cone_pos": organ_lib["cone"]["pos"],
        "organ_cone_nrm": organ_lib["cone"]["nrm"],
        "organ_cone_uv": organ_lib["cone"]["uv"],
        "organ_cone_idx": organ_lib["cone"]["idx"],
    }
    for k, fp in enumerate(organ_lib["fascicles"]):
        arrays[f"organ_fasc_{k}_needle_pos"] = fp["needle_pos"]
        arrays[f"organ_fasc_{k}_needle_nrm"] = fp["needle_nrm"]
        arrays[f"organ_fasc_{k}_needle_uv"] = fp["needle_uv"]
        arrays[f"organ_fasc_{k}_needle_idx"] = fp["needle_idx"]
        arrays[f"organ_fasc_{k}_sheath_pos"] = fp["sheath_pos"]
        arrays[f"organ_fasc_{k}_sheath_nrm"] = fp["sheath_nrm"]
        arrays[f"organ_fasc_{k}_sheath_uv"] = fp["sheath_uv"]
        arrays[f"organ_fasc_{k}_sheath_idx"] = fp["sheath_idx"]

    np.savez(out_dir / "specimen_pine.npz", **arrays)
    cameras = cameras_override if cameras_override is not None else _select_diagnostic_cameras(skels[0], first_inst)
    meta = {
        "species": "Pinus ponderosa",
        "seed": int(seed),
        "bark_tile_m": float(BARK_TILE_M),
        "sun_elevation_deg": float(sun_elevation_deg),
        "sun_rotation_deg": float(sun_rotation_deg),
        "cameras": cameras,
        "bark_mature_dir": bark_rel,
        "organs_dir": organs_rel,
        "fascicle_cohorts": [fp["cohort"] for fp in organ_lib["fascicles"]],
        "optics_summary": organ_lib["optics_summary"],
        "growth_constraints": {
            "soil_plane_floor_m": 0.05,
            "conifer_cambial_stub_occlusion_ratio": 0.24,
            "conifer_aged_bough_radius_deficit": "age >= 48 yr and r < max(0.045 m, 0.22 * r_parent)",
            "max_ord1_trunk_ratio": float(PONDEROSA_GENOME.max_ord1_trunk_ratio),
            "dead_stub_count_definition": "trunk-attached dead Order-1 stubs with radius > 5 mm",
            "crown_envelope_template": None,
            "height_band_pruning_cutoff": None,
        },
        "stand_stats": [
            {
                "year": int(s.get("year", 110)),
                "tree_age": int(s.get("tree_age", 110)),
                "height_m": round(float(s["height_m"]), 2),
                "dbh_m": round(float(s["dbh_m"]), 3),
                "dead_stubs": int(s.get("dead_stub_count", 0)),
                "origin": [round(float(x), 2) for x in s.get("origin", [0.0, 0.0, 0.0])],
            }
            for s in skels
        ],
        "tree_stats": {
            "height_m": round(max(float(s["height_m"]) for s in skels), 2),
            "dbh_m": round(float(skels[0]["dbh_m"]), 3),
            "total_nodes": int(sum(len(s["pos"]) for s in skels)),
            "dead_stubs": int(sum(int(s.get("dead_stub_count", 0)) for s in skels)),
            "manifold_verts": int(len(arrays["manifold_pos"])),
            "manifold_tris": int(len(arrays["manifold_idx"]) // 3),
            "twigs_tris": int(len(arrays["twigs_idx"]) // 3),
            "n_fascicles": int(len(arrays["fascicle_pos"])),
            "n_individual_needles": int(len(arrays["fascicle_pos"]) * 3),
            "n_buds": int(len(arrays["bud_pos"])),
            "n_cones": int(len(arrays["cone_pos"])),
            "voxel_m": float(voxel_m),
            "build_s": round(time.perf_counter() - t0, 2),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    st = meta["tree_stats"]
    print(
        f"[Stand Bundle · {out_dir.name}] {len(skels)} tree(s) | H_max={st['height_m']}m DBH0={st['dbh_m']}m | "
        f"manifold={st['manifold_tris']:,}T twigs={st['twigs_tris']:,}T | "
        f"fascicles={st['n_fascicles']:,} ({st['n_individual_needles']:,} needles) | built in {st['build_s']}s",
        flush=True,
    )
    return out_dir


def export_ponderosa_specimen(
    out_dir: Path,
    *,
    height_m: float = 22.5,
    dbh_m: float = 0.66,
    seed: int = 747,
    voxel_m: float = 0.017,
) -> Path:
    """Synthesize and export Track 3B Specimen 1 (*Pinus ponderosa*) bundle ready for Cycles OptiX."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bark_dir = out_dir / "bark_mature"
    organs_dir = out_dir / "organs"

    # 1. Generate restored commit 5a414b6 2K jigsaw cork-terrace mature Ponderosa bark pack (1100 mm mature plates!)
    t_b0 = time.perf_counter()
    h16_path = bark_dir / "height16.png"
    meta_b_path = bark_dir / "metadata.json"
    need_bark = True
    if meta_b_path.is_file() and h16_path.is_file() and (bark_dir / "basecolor.png").is_file():
        bm = json.loads(meta_b_path.read_text(encoding="utf-8"))
        if bm.get("recipe", {}).get("species") == "ponderosa_pine_v8_sierra_vertical":
            need_bark = False
    if need_bark:
        from simulature.matter.bark import generate_ponderosa_oldgrowth_bark_pbr
        generate_ponderosa_oldgrowth_bark_pbr(
            bark_dir, res=2048, seed=404,
            trunk_circumference_mm=BARK_TILE_M * 1000.0, trunk_height_mm=BARK_TILE_M * 3000.0,
        )
    raw_h = np.asarray(Image.open(h16_path), dtype=np.float32)
    bark_h_01 = raw_h / (65535.0 if raw_h.max() > 255.0 else 255.0)
    t_b1 = time.perf_counter()

    # 2. Build millimeter-scale botanical micro-organ prototypes & exact dataSpec_PDB PROSPECT-D textures
    organ_lib = build_ponderosa_organ_library(organs_dir, seed=seed)
    t_o1 = time.perf_counter()

    # 3. Grow mature Sierra Ponderosa Pine skeleton (Orders 0..4, recursively light-pruned, physical taper!)
    skel = grow_highres_ponderosa_skeleton(height_m=height_m, dbh_m=dbh_m, seed=seed)
    t_g1 = time.perf_counter()

    # 4. Build smooth watertight C^2 continuous cambium manifold with real anatomical collars & 1:1 arc-length UVs!
    mesh = build_cambium_manifold_and_twigs(
        skel["pos"], skel["par"], skel["rads"], skel["ord"], skel["dead"],
        skel["buttress_chains"], bark_h_01,
        bark_depth_mm=0.0, r_manifold_min=0.022, voxel_m=voxel_m, y_ground=0.0,
        tile_m=BARK_TILE_M, seam_away_xz=(-float(CAM_DIR_YUP_XZ[0]), -float(CAM_DIR_YUP_XZ[2])),
    )
    t_m1 = time.perf_counter()

    # 5. Populate ~45K-60K individual 3-needle fascicles, ~800 terminal buds & ~55 Fibonacci cones
    inst = populate_ponderosa_micro_organs(skel, seed=seed)
    cameras = _select_diagnostic_cameras(skel, inst)
    t_i1 = time.perf_counter()

    # Pack everything into one self-contained binary `.npz` for instant Blender Cycles loading!
    arrays: dict[str, np.ndarray] = {
        "manifold_pos": mesh.manifold_pos,
        "manifold_nrm": mesh.manifold_nrm,
        "manifold_uv": mesh.manifold_uv,
        "manifold_idx": mesh.manifold_idx,
        "manifold_bark_age": mesh.manifold_bark_age,
        "manifold_fissure": mesh.manifold_fissure,
        "manifold_dead": mesh.manifold_dead,
        "manifold_radius": mesh.manifold_r_loc if mesh.manifold_r_loc is not None else (0.04 + 0.22 * mesh.manifold_bark_age).astype(np.float32),
        "twigs_pos": mesh.twigs_pos,
        "twigs_nrm": mesh.twigs_nrm,
        "twigs_uv": mesh.twigs_uv,
        "twigs_idx": mesh.twigs_idx,
        "twigs_age": mesh.twigs_age,
        "fascicle_pos": inst["fascicle_pos"],
        "fascicle_quat": inst["fascicle_quat"],
        "fascicle_scale": inst["fascicle_scale"],
        "fascicle_proto": inst["fascicle_proto"],
        "bud_pos": inst["bud_pos"],
        "bud_quat": inst["bud_quat"],
        "bud_scale": inst["bud_scale"],
        "cone_pos": inst["cone_pos"],
        "cone_quat": inst["cone_quat"],
        "cone_scale": inst["cone_scale"],
        "organ_bud_pos": organ_lib["bud"]["pos"],
        "organ_bud_nrm": organ_lib["bud"]["nrm"],
        "organ_bud_uv": organ_lib["bud"]["uv"],
        "organ_bud_idx": organ_lib["bud"]["idx"],
        "organ_cone_pos": organ_lib["cone"]["pos"],
        "organ_cone_nrm": organ_lib["cone"]["nrm"],
        "organ_cone_uv": organ_lib["cone"]["uv"],
        "organ_cone_idx": organ_lib["cone"]["idx"],
    }
    for k, fp in enumerate(organ_lib["fascicles"]):
        arrays[f"organ_fasc_{k}_needle_pos"] = fp["needle_pos"]
        arrays[f"organ_fasc_{k}_needle_nrm"] = fp["needle_nrm"]
        arrays[f"organ_fasc_{k}_needle_uv"] = fp["needle_uv"]
        arrays[f"organ_fasc_{k}_needle_idx"] = fp["needle_idx"]
        arrays[f"organ_fasc_{k}_sheath_pos"] = fp["sheath_pos"]
        arrays[f"organ_fasc_{k}_sheath_nrm"] = fp["sheath_nrm"]
        arrays[f"organ_fasc_{k}_sheath_uv"] = fp["sheath_uv"]
        arrays[f"organ_fasc_{k}_sheath_idx"] = fp["sheath_idx"]

    npz_path = out_dir / "specimen_pine.npz"
    np.savez(npz_path, **arrays)

    ord_counts = {f"ord_{o}": int((skel["ord"] == o).sum()) for o in range(5)}
    meta = {
        "species": "Pinus ponderosa",
        "seed": int(seed),
        "bark_tile_m": float(BARK_TILE_M),
        "sun_elevation_deg": float(SUN_ELEV_DEG),
        "sun_rotation_deg": float(SUN_ROT_DEG),
        "cameras": cameras,
        "bark_mature_dir": "bark_mature",
        "organs_dir": "organs",
        "fascicle_cohorts": [fp["cohort"] for fp in organ_lib["fascicles"]],
        "optics_summary": organ_lib["optics_summary"],
        "growth_constraints": {
            "soil_plane_floor_m": 0.05,
            "conifer_cambial_stub_occlusion_ratio": 0.24,
            "conifer_aged_bough_radius_deficit": "age >= 48 yr and r < max(0.045 m, 0.22 * r_parent)",
            "max_ord1_trunk_ratio": float(PONDEROSA_GENOME.max_ord1_trunk_ratio),
            "dead_stub_count_definition": "trunk-attached dead Order-1 stubs with radius > 5 mm",
            "crown_envelope_template": None,
            "height_band_pruning_cutoff": None,
        },
        "tree_stats": {
            "height_m": round(skel["height_m"], 2),
            "dbh_m": round(skel["dbh_m"], 3),
            "total_nodes": int(len(skel["pos"])),
            "order_counts": ord_counts,
            "dead_stubs": int(skel.get("dead_stub_count", 0)),
            "manifold_verts": int(len(mesh.manifold_pos)),
            "manifold_tris": int(len(mesh.manifold_idx) // 3),
            "twigs_tris": int(len(mesh.twigs_idx) // 3),
            "n_fascicles": int(len(inst["fascicle_pos"])),
            "n_individual_needles": int(len(inst["fascicle_pos"]) * 3),
            "n_buds": int(len(inst["bud_pos"])),
            "n_cones": int(len(inst["cone_pos"])),
            "voxel_m": float(voxel_m),
            "timings_s": {
                "bark_2k": round(t_b1 - t_b0, 2),
                "organs": round(t_o1 - t_b1, 2),
                "morphogenesis": round(t_g1 - t_o1, 2),
                "cambium_manifold": round(t_m1 - t_g1, 2),
                "micro_placement": round(t_i1 - t_m1, 2),
                "total": round(time.perf_counter() - t0, 2),
            },
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    st = meta["tree_stats"]
    print(
        f"[Specimen 1 · Pinus ponderosa] H={st['height_m']}m DBH={st['dbh_m']}m | "
        f"nodes={st['total_nodes']} ({ord_counts}) | manifold={st['manifold_tris']:,}T twigs={st['twigs_tris']:,}T | "
        f"fascicles={st['n_fascicles']:,} ({st['n_individual_needles']:,} needles), buds={st['n_buds']}, cones={st['n_cones']} | "
        f"built in {st['timings_s']['total']}s (manifold {st['timings_s']['cambium_manifold']}s)"
    )
    return out_dir


def compose_specimen_proof_sheet(specimen_dir: Path, out_sheet: Path) -> Path:
    """Compose a clean Track 3B Cycles proof sheet matching `qa/bark_trunk_cycles.png` aesthetic."""
    raw_dir = specimen_dir / "raw"
    meta = json.loads((specimen_dir / "metadata.json").read_text(encoding="utf-8"))
    st = meta["tree_stats"]

    bg = (22, 24, 28)
    fg = (232, 234, 238)
    sub = (165, 172, 182)
    accent = (212, 165, 98)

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

    # Layout: Left column = Full tree shaded (720x900) + Full tree clay (720x900) side by side?
    # Clean 2-row Track 3B layout (2280 x 1460):
    #   Top row: [01_macro_shoot_30cm (720x540)] [02_crotch_bark_1m (720x540)] [03_crotch_clay_1m (720x540)]
    #   Bot row: [04_canopy_upward_sky (720x540)] [05_full_tree_shaded (540x675)] [06_full_tree_clay (540x675)]
    pad = 24
    hdr_h = 74
    top_w, top_h = 720, 540
    bot_tall_w, bot_tall_h = 540, 675
    W = pad * 4 + top_w * 3
    H = hdr_h + (top_h + 36) + pad + (bot_tall_h + 36) + pad + 26
    canvas = Image.new("RGB", (W, H), bg)
    dr = ImageDraw.Draw(canvas)

    dr.text((pad, 18), "Pinus ponderosa  /  110-yr emergent growth, cambium manifold & dataSpec_PDB organs", fill=fg, font=f_title)
    right_lbl = f"CYCLES OPTIX  ·  SEED {meta['seed']}  ·  {st['n_individual_needles']:,} NEEDLES  ·  {st['manifold_tris']:,} MANIFOLD TRIS"
    bbox_r = dr.textbbox((0, 0), right_lbl, font=f_sub)
    dr.text((W - pad - (bbox_r[2] - bbox_r[0]), 24), right_lbl, fill=accent, font=f_sub)
    dr.line([(pad, hdr_h - 10), (W - pad, hdr_h - 10)], fill=(54, 58, 66), width=1)

    top_items = [
        ("Macro shoot  /  30 cm (sheaths, 3-needle fascicles, bud & cone)", "01_macro_shoot_30cm.png"),
        ("Branch crotch & bark  /  1.2 m (C^2 collar + displaced cork)", "02_crotch_bark_1m.png"),
        ("Branch crotch clay  /  1.2 m (geometry only, no maps)", "03_crotch_clay_1m.png"),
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
    # Left bottom: Canopy upward (wide 980x675) + right: full tree shaded (560x675) + clay (560x675)
    can_w = W - pad * 4 - bot_tall_w * 2
    bot_specs = [
        ("Canopy upward  /  Orders 0-4 hierarchy & needle tufts", "04_canopy_upward_sky.png", pad, can_w, bot_tall_h),
        (f"Full tree  /  {st['height_m']} m mature specimen", "05_full_tree_shaded.png", pad * 2 + can_w, bot_tall_w, bot_tall_h),
        ("Full tree clay  /  continuous manifold + buttresses", "06_full_tree_clay.png", pad * 3 + can_w + bot_tall_w, bot_tall_w, bot_tall_h),
    ]
    for cap, fn, x0, tw, th in bot_specs:
        dr.text((x0, y_bot), cap, fill=fg, font=f_cap)
        p_im = raw_dir / fn
        if p_im.is_file():
            im = Image.open(p_im).convert("RGB")
            # Aspect-preserving center crop to fill (tw, th) cleanly without distortion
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
        f"Specimen 1 · H={st['height_m']}m DBH={st['dbh_m']}m (measured at 1.3m) · "
        f"Orders 0-4 ({st['total_nodes']} nodes, {st['dead_stubs']} dead stubs) · "
        f"PROSPECT-D dataSpec_PDB (Feret et al. 2017) · voxel={st['voxel_m']*1000:.0f}mm"
    )
    dr.text((pad, H - 24), foot, fill=sub, font=f_sub)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_sheet, format="PNG")
    print(f"[Proof Sheet] Saved {out_sheet} ({W}x{H})")
    return out_sheet


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build & Cycles-render Track 3B Specimen 1 (Pinus ponderosa).")
    ap.add_argument("--out-dir", type=Path, default=Path("qa/specimen_01_pine"))
    ap.add_argument("--sheet", type=Path, default=Path("qa/specimen_01_ponderosa_pine_cycles.png"))
    ap.add_argument("--height", type=float, default=22.5)
    ap.add_argument("--dbh", type=float, default=0.66)
    ap.add_argument("--seed", type=int, default=747)
    ap.add_argument("--voxel-mm", type=float, default=17.0)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    export_ponderosa_specimen(
        args.out_dir, height_m=args.height, dbh_m=args.dbh, seed=args.seed, voxel_m=args.voxel_mm * 0.001,
    )
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if not args.no_render:
        blender_exe = Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
        script = Path(__file__).resolve().parents[2] / "examples" / "render_specimen_pine_cycles.py"
        cmd = [
            str(blender_exe), "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(script), "--",
            "--specimen-dir", str(args.out_dir.resolve()),
            "--samples", str(args.samples),
        ]
        print(f"[Cycles OptiX] Launching Blender 4.5.3 LTS ({args.samples} spp)...")
        subprocess.run(cmd, check=True)
        compose_specimen_proof_sheet(args.out_dir, args.sheet)


if __name__ == "__main__":
    main()
