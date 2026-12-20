"""Recovered & Axis-Aligned Opaque 3D Geometric Ponderosa Pine Shoot Prototypes.

Generates true 3D curving hairline Pinus ponderosa needle fascicles, fanned forked woody
sub-twigs, and drooping 3D cones oriented along local ``+Y_sim`` (which ``_sim_to_yup``
maps to ``-Z_yup``, matching ``_bough_quat_from_dir(fwd)`` so bough pads fan horizontally
outward from branches with gentle upward phototropic tip curl).

Paired with opaque material ``PonderosaPineNeedles`` (zero alpha-test / AnyHit overhead;
engine classifier assigns ``flags=0.32f`` via ``"pine"``).
"""
from __future__ import annotations

import math

import numpy as np


def build_ponderosa_pine_shoot_prototypes(
    mb_pine_boughs: list,
    sim_to_yup_fn,
    compute_smooth_normals_fn,
    *,
    crown_density: float = 1.0,
    seed: int = 7709,
) -> dict[str, int]:
    """Populate 6 opaque 3D Ponderosa pine bough prototypes (shadow -> mid -> sunlit -> cone-bearing).

    Each prototype grows forward along ``+Y_sim`` (``-Z_yup``) with ``+Z_sim`` (``+Y_yup``) up,
    forming a layered horizontal compound Ponderosa bough pad.
    Returns summary counts: ``n_protos``, ``total_verts``, ``total_tris``, ``total_needles``.
    """
    rng = np.random.default_rng(seed)
    golden_angle = 2.399963229728653

    # 6 height/sun-stratified linear chlorophyll palettes calibrated for bright neutral `pine_needle_cuticle` [0.85..0.90]
    pine_palettes = [
        # 0, 1: Deep velvety interior / lower canopy shadow tiers (non-crushing physical pine reflectance)
        (np.array([0.028, 0.066, 0.021], np.float32), np.array([0.058, 0.108, 0.032], np.float32), 0.04, False),
        (np.array([0.036, 0.080, 0.025], np.float32), np.array([0.074, 0.128, 0.038], np.float32), 0.06, False),
        # 2, 3: Mid-crown lush Yosemite Ponderosa pine-emerald tiers
        (np.array([0.046, 0.096, 0.030], np.float32), np.array([0.094, 0.152, 0.046], np.float32), 0.06, False),
        (np.array([0.054, 0.108, 0.034], np.float32), np.array([0.108, 0.168, 0.052], np.float32), 0.08, False),
        # 4: Sun-drenched outer/upper crown tips (warm olive-sage sunlit highlights)
        (np.array([0.068, 0.126, 0.040], np.float32), np.array([0.138, 0.196, 0.062], np.float32), 0.07, False),
        # 5: Mature cone-bearing outer bough with occasional warm aged russet needles & 3D cones
        (np.array([0.050, 0.102, 0.032], np.float32), np.array([0.102, 0.160, 0.048], np.float32), 0.16, True),
    ]
    col_twig = np.array([0.095, 0.056, 0.028], np.float32)
    col_sheath = np.array([0.145, 0.098, 0.048], np.float32)
    col_aged = np.array([0.185, 0.108, 0.038], np.float32)
    col_cone = np.array([0.148, 0.078, 0.034], np.float32)

    total_verts = 0
    total_tris = 0
    total_needles = 0
    d_scale = float(max(0.55, min(1.85, crown_density)))

    for pi, (c_lo, c_hi, aged_prob, has_cones) in enumerate(pine_palettes):
        if pi >= len(mb_pine_boughs):
            break
        bp: list = []
        bi: list = []
        bc: list = []
        bu: list = []
        vc = 0

        def add_pine_subtwig(origin: np.ndarray, axis_dir: np.ndarray, length: float, n_fasc: int, r0: float = 0.0085) -> None:
            nonlocal vc, total_needles
            d = axis_dir / max(float(np.linalg.norm(axis_dir)), 1e-6)
            # Construct right-handed orthonormal frame (u_a, v_a, d) with v_a biased skyward (+Z_sim)
            z_up = np.array([0.0, 0.0, 1.0], np.float32) if abs(float(d[2])) < 0.90 else np.array([1.0, 0.0, 0.0], np.float32)
            u_a = np.cross(z_up, d)
            u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
            v_a = np.cross(d, u_a)
            v_a /= max(float(np.linalg.norm(v_a)), 1e-6)
            bend_u = float(rng.uniform(-0.036, 0.036))
            bend_v = float(rng.uniform(0.012, 0.058))  # subtle upward phototropic tip curl

            # Slender woody brown sub-twig core (3 segments, triangular prism = 18 outward tris)
            base_vc = vc
            for s in range(4):
                f = s / 3.0
                c_pt = origin + d * (f * length) + u_a * (bend_u * f * f) + v_a * (bend_v * f * f)
                r_tw = r0 * (1.0 - 0.56 * f)
                for ka, a in enumerate((0.0, 2.0944, 4.1888)):
                    bp.append(c_pt + (u_a * math.cos(a) + v_a * math.sin(a)) * r_tw)
                    bc.append([col_twig[0], col_twig[1], col_twig[2], 1.0])
                    bu.append([ka / 2.0, f])
                    vc += 1
            for s in range(3):
                for k_s in range(3):
                    kn = (k_s + 1) % 3
                    a0, a1 = base_vc + s * 3 + k_s, base_vc + s * 3 + kn
                    b0, b1 = base_vc + (s + 1) * 3 + k_s, base_vc + (s + 1) * 3 + kn
                    bi.extend([a0, a1, b1, a0, b1, b0])

            # Spiraling 3-needle Pinus ponderosa fascicles (slender 3.0..4.4 mm base width, 18..25 cm arching needles)
            for fi in range(n_fasc):
                tf = 0.14 + 0.86 * (fi / float(max(1, n_fasc - 1))) ** 0.80
                az = fi * golden_angle + float(rng.uniform(-0.22, 0.22))
                b_pt = origin + d * (tf * length) + u_a * (bend_u * tf * tf) + v_a * (bend_v * tf * tf)
                cone_a = math.radians(72.0 * (1.0 - 0.58 * tf) + float(rng.uniform(-11.0, 11.0)))
                rad_c = u_a * math.cos(az) + v_a * math.sin(az)
                fdir = d * math.cos(cone_a) + rad_c * math.sin(cone_a)
                fdir /= max(float(np.linalg.norm(fdir)), 1e-6)

                for ni in range(3):
                    n_az = az + (ni - 1) * float(rng.uniform(0.16, 0.26))
                    n_ca = cone_a + float(rng.uniform(-0.12, 0.12))
                    n_len = float(rng.uniform(0.18, 0.25) * (0.84 + 0.26 * math.sin(tf * math.pi)))
                    rad_dir = u_a * math.cos(n_az) + v_a * math.sin(n_az)
                    ndir = d * math.cos(n_ca) + rad_dir * math.sin(n_ca)
                    ndir /= max(float(np.linalg.norm(ndir)), 1e-6)
                    p_vec = np.cross(ndir, d)
                    pl = float(np.linalg.norm(p_vec))
                    p_vec = (p_vec / pl if pl > 1e-4 else u_a) * float(rng.uniform(0.0020, 0.0028))

                    # Graceful 2-segment arching needle with slight natural gravity droop along -Z_sim
                    p0 = b_pt + fdir * 0.008
                    p1 = p0 + ndir * (n_len * 0.54) + np.array([0.0, 0.0, -0.008], np.float32)
                    p2 = p0 + ndir * n_len + np.array([0.0, 0.0, -0.028], np.float32)

                    bp.extend([p0 - p_vec, p0 + p_vec, p1 + p_vec * 0.58, p1 - p_vec * 0.58, p2])
                    bu.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 0.54], [0.0, 0.54], [0.5, 1.0]])
                    bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3, vc + 3, vc + 2, vc + 4])

                    if rng.random() < aged_prob and tf < 0.52:
                        c_b = col_aged * float(rng.uniform(0.82, 1.15))
                        c_t = c_b * 1.12
                    else:
                        mix_t = float(rng.uniform(0.14, 0.96)) * (0.60 + 0.40 * tf)
                        c_b = c_lo * (1.0 - mix_t * 0.55) + c_hi * (mix_t * 0.55)
                        c_t = c_lo * (1.0 - mix_t) + c_hi * mix_t
                    c_base = c_b * 0.56 + col_sheath * 0.44
                    c_mid = c_b * 0.48 + c_t * 0.52
                    bc.extend([
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_mid[0], c_mid[1], c_mid[2], 1.0],
                        [c_mid[0], c_mid[1], c_mid[2], 1.0],
                        [c_t[0], c_t[1], c_t[2], 1.0],
                    ])
                    vc += 5
                    total_needles += 1

        # Main forward leader along +Y_sim (-Z_yup) with gentle upward phototropic curl (+Z_sim)
        n_main_fasc = max(12, int(round(20 * d_scale)))
        n_fork_fasc = max(10, int(round(14 * d_scale)))
        n_sec_fasc = max(7, int(round(10 * d_scale)))
        add_pine_subtwig(
            np.array([0.0, 0.0, 0.0], np.float32),
            np.array([0.0, 0.96, 0.28], np.float32),
            0.44,
            n_fasc=n_main_fasc,
            r0=0.0105,
        )

        # 6 fanned lateral forked sub-twigs across horizontal azimuth +-26, +-52, +-76 deg from +Y_sim
        for y_orig, az_deg, pitch_deg, l_rng in (
            (0.06, -74.0, 14.0, (0.28, 0.36)),
            (0.07,  74.0, 16.0, (0.28, 0.36)),
            (0.14, -50.0, 18.0, (0.30, 0.38)),
            (0.15,  50.0, 20.0, (0.30, 0.38)),
            (0.22, -26.0, 24.0, (0.26, 0.34)),
            (0.24,  26.0, 22.0, (0.26, 0.34)),
        ):
            az_r = math.radians(az_deg + float(rng.uniform(-6.0, 6.0)))
            pt_r = math.radians(pitch_deg + float(rng.uniform(-4.0, 5.0)))
            f_dir = np.array([
                math.sin(az_r) * math.cos(pt_r),
                math.cos(az_r) * math.cos(pt_r),
                math.sin(pt_r),
            ], np.float32)
            # Attach along the upward-curving main leader spine
            f_main = y_orig / 0.44
            orig = np.array([0.0, y_orig * 0.96, y_orig * 0.28 + 0.03 * f_main * f_main], np.float32)
            add_pine_subtwig(orig, f_dir, float(rng.uniform(*l_rng)), n_fasc=n_fork_fasc, r0=0.0080)

        # 2 secondary upper-lateral tufted sub-twigs (4 when crown_density >= 1.20 for fuller mature rosettes)
        sec_angles = ((-1.0, 0.28), (1.0, 0.30)) if d_scale < 1.20 else ((-1.0, 0.24), (1.0, 0.26), (-1.0, 0.34), (1.0, 0.36))
        for sgn, y_base_s in sec_angles:
            y_orig = float(rng.uniform(y_base_s - 0.02, y_base_s + 0.02))
            az_r = math.radians(sgn * float(rng.uniform(28.0, 50.0)))
            pt_r = math.radians(float(rng.uniform(32.0, 48.0)))
            s_dir = np.array([
                math.sin(az_r) * math.cos(pt_r),
                math.cos(az_r) * math.cos(pt_r),
                math.sin(pt_r),
            ], np.float32)
            f_main = y_orig / 0.44
            orig = np.array([0.0, y_orig * 0.96, y_orig * 0.28 + 0.03 * f_main * f_main], np.float32)
            add_pine_subtwig(orig, s_dir, float(rng.uniform(0.20, 0.27)), n_fasc=n_sec_fasc, r0=0.0068)

        if has_cones:
            # 2 realistic hanging 3D woody Ponderosa cones beneath the horizontal bough pad
            for c_i in range(2):
                sgn_c = -1.0 if c_i == 0 else 1.0
                c_orig = np.array([sgn_c * 0.045, 0.14 + 0.07 * c_i, 0.02], np.float32)
                c_dir = np.array([sgn_c * 0.36, 0.24, -0.88], np.float32)
                c_dir /= max(float(np.linalg.norm(c_dir)), 1e-6)
                cu = np.cross(c_dir, np.array([0.0, 1.0, 0.0], np.float32))
                cu /= max(float(np.linalg.norm(cu)), 1e-6)
                cv = np.cross(c_dir, cu)
                c_base_vc = vc
                for ri in range(5):
                    rf = ri / 4.0
                    rad = 0.034 * (math.sin(rf * math.pi) ** 0.72) + 0.004
                    cc = c_orig + c_dir * (rf * 0.118)
                    for k_c in range(6):
                        a_c = k_c * (2.0 * math.pi / 6.0)
                        bp.append(cc + (cu * math.cos(a_c) + cv * math.sin(a_c)) * rad)
                        bu.append([k_c / 6.0, rf])
                        shade_c = 0.62 + 0.48 * math.sin(rf * math.pi)
                        bc.append([col_cone[0] * shade_c, col_cone[1] * shade_c, col_cone[2] * shade_c, 1.0])
                        vc += 1
                for ri in range(4):
                    for k_c in range(6):
                        kn = (k_c + 1) % 6
                        a0, a1 = c_base_vc + ri * 6 + k_c, c_base_vc + ri * 6 + kn
                        b0, b1 = c_base_vc + (ri + 1) * 6 + k_c, c_base_vc + (ri + 1) * 6 + kn
                        bi.extend([a0, a1, b1, a0, b1, b0])

        P_b = sim_to_yup_fn(np.array(bp, np.float32))
        I_b = np.array(bi, np.uint32)
        N_b = compute_smooth_normals_fn(P_b, I_b)
        U_b = np.array(bu, np.float32)
        C_b = np.array(bc, np.float32)
        mb_pine_boughs[pi].add_chunk(P_b, N_b, U_b, I_b, C_b)
        total_verts += len(P_b)
        total_tris += len(I_b) // 3

    return {
        "n_protos": min(len(pine_palettes), len(mb_pine_boughs)),
        "total_verts": total_verts,
        "total_tris": total_tris,
        "total_needles": total_needles,
    }
