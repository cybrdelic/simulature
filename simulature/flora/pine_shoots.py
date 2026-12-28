"""Opaque 3D Geometric Ponderosa Pine Bough Prototypes.

Generates true 3D curving hairline Pinus ponderosa needle fascicles, crooked forked woody
sub-twigs, and drooping 3D cones oriented along local ``+Y_sim`` (which ``_sim_to_yup``
maps to ``-Z_yup``, matching ``_bough_quat_from_dir(fwd)`` so bough pads fan horizontally
outward from branches with gentle upward phototropic tip curl).

Morphology: ponderosa keeps only its youngest 2-4 needle cohorts, so the inner ~1/3 of every
twig is bare crooked wood and the needles sit in billowing tufts on the outer ~2/3, densest
in the terminal "candle" rosette. Each of the 6 prototypes is a different asymmetric fork
architecture (``_BOUGH_ARCHITECTURES``), not a jittered copy of one symmetric starburst.

Invariant: fascicles per prototype come from a fixed ``crown_density`` budget split across
that prototype's twigs, so the triangle count never depends on the architecture's twig lengths.

Paired with opaque material ``PonderosaPineNeedles`` (zero alpha-test / AnyHit overhead;
engine classifier assigns ``flags=0.32f`` via ``"pine"``).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from simulature.flora.leaf_physics import SPECIES_LEAF_OPTICS, prospect_d_leaf_optics

# One entry per prototype: (lift, twigs). `lift` = upward tip curl as a fraction of twig length.
# Each twig: (parent index, attach fraction on parent, yaw deg from +Y_sim (+ = +X), pitch deg, length m,
#             needle share, bare inner fraction). Twig 0 is the leader, rooted at the bough socket.
_BOUGH_ARCHITECTURES = (
    # 0: crooked left-biased plateau
    (0.10, (
        (-1, 0.00, -13.0, 12.0, 0.52, 1.15, 0.40),
        (0, 0.30, -78.0, 6.0, 0.36, 1.10, 0.36),
        (0, 0.44, -48.0, 10.0, 0.38, 1.20, 0.38),
        (0, 0.52, 58.0, 8.0, 0.24, 0.75, 0.38),
        (0, 0.70, -30.0, 17.0, 0.30, 1.00, 0.34),
        (0, 0.78, 25.0, 14.0, 0.22, 0.80, 0.36),
        (1, 0.55, -42.0, 15.0, 0.22, 0.80, 0.34),
        (2, 0.58, -74.0, 18.0, 0.20, 0.70, 0.34),
    )),
    # 1: elongated forward wind-swept shoot
    (0.12, (
        (-1, 0.00, 7.0, 14.0, 0.68, 1.35, 0.42),
        (0, 0.26, -52.0, 7.0, 0.26, 0.70, 0.40),
        (0, 0.38, 45.0, 11.0, 0.34, 1.00, 0.36),
        (0, 0.54, -24.0, 18.0, 0.34, 1.10, 0.36),
        (0, 0.64, 31.0, 12.0, 0.30, 1.00, 0.34),
        (0, 0.80, -11.0, 25.0, 0.24, 0.90, 0.32),
        (2, 0.60, 16.0, 23.0, 0.22, 0.80, 0.34),
        (3, 0.62, -47.0, 9.0, 0.18, 0.60, 0.34),
    )),
    # 2: compact dark interior fork (two co-dominant limbs)
    (0.10, (
        (-1, 0.00, -5.0, 17.0, 0.38, 0.80, 0.42),
        (0, 0.50, -40.0, 21.0, 0.36, 1.25, 0.34),
        (0, 0.58, 35.0, 12.0, 0.32, 1.15, 0.36),
        (0, 0.30, 73.0, 3.0, 0.26, 0.80, 0.38),
        (0, 0.36, -88.0, 9.0, 0.22, 0.70, 0.38),
        (1, 0.50, -4.0, 34.0, 0.22, 0.90, 0.34),
        (2, 0.55, 67.0, 24.0, 0.20, 0.75, 0.34),
    )),
    # 3: wide irregular double-forked outer pad
    (0.10, (
        (-1, 0.00, 5.0, 11.0, 0.44, 0.90, 0.42),
        (0, 0.42, -56.0, 9.0, 0.44, 1.20, 0.40),
        (0, 0.50, 49.0, 14.0, 0.41, 1.15, 0.38),
        (0, 0.74, 17.0, 22.0, 0.26, 0.90, 0.34),
        (1, 0.46, -19.0, 16.0, 0.28, 0.95, 0.34),
        (1, 0.64, -90.0, 7.0, 0.22, 0.75, 0.34),
        (2, 0.44, 84.0, 5.0, 0.26, 0.80, 0.36),
        (2, 0.62, 20.0, 21.0, 0.26, 0.90, 0.34),
    )),
    # 4: upturned sunlit crown candle-pad
    (0.22, (
        (-1, 0.00, -4.0, 23.0, 0.46, 1.10, 0.40),
        (0, 0.34, -67.0, 25.0, 0.31, 1.00, 0.36),
        (0, 0.42, 59.0, 32.0, 0.32, 1.05, 0.36),
        (0, 0.58, -31.0, 45.0, 0.28, 1.00, 0.34),
        (0, 0.66, 28.0, 37.0, 0.28, 1.00, 0.34),
        (0, 0.80, -8.0, 62.0, 0.20, 0.85, 0.32),
        (1, 0.60, -35.0, 52.0, 0.20, 0.75, 0.32),
        (2, 0.58, 86.0, 48.0, 0.18, 0.65, 0.32),
        (2, 0.74, 32.0, 57.0, 0.17, 0.65, 0.32),
    )),
    # 5: mature cone-bearing bough, drooping under load then upturned at every tip
    (0.32, (
        (-1, 0.00, 6.0, -5.0, 0.58, 1.20, 0.40),
        (0, 0.30, 70.0, -12.0, 0.32, 0.95, 0.38),
        (0, 0.40, -50.0, -15.0, 0.38, 1.15, 0.38),
        (0, 0.60, 34.0, -6.0, 0.32, 1.05, 0.36),
        (0, 0.70, -22.0, 2.0, 0.28, 0.95, 0.34),
        (2, 0.56, -84.0, -8.0, 0.22, 0.75, 0.34),
        (3, 0.58, 72.0, 0.0, 0.20, 0.70, 0.34),
    )),
)


# Needle biochemistry per prototype, relative to SPECIES_LEAF_OPTICS["pine"]:
# (C_ab factor of old/inner needles, C_ab factor of sunlit tips, added C_brown of old needles, inner light level,
#  aged-needle probability, has cones). Shade needles hold more chlorophyll per area than sun needles.
_NEEDLE_TIERS = (
    (1.45, 1.00, 0.10, 0.50, 0.10, False),  # 0, 1: shaded lower / interior crown
    (1.40, 0.90, 0.10, 0.56, 0.12, False),
    (1.30, 0.80, 0.12, 0.62, 0.10, False),  # 2, 3: mid-crown
    (1.20, 0.72, 0.12, 0.68, 0.12, False),
    (1.10, 0.64, 0.10, 0.76, 0.09, False),  # 4: sunlit upper crown
    (1.25, 0.76, 0.35, 0.64, 0.18, True),   # 5: mature cone-bearing bough with more second-year needles
)


def _needle_palettes() -> list[tuple[np.ndarray, np.ndarray, float, bool]]:
    """`(inner color, tip color, aged probability, has cones)` per prototype, from PROSPECT conifer reflectance.

    The inner light level stands for mutual shading inside a fascicle tuft; it is a chosen factor, not a solved irradiance.
    """
    pine = SPECIES_LEAF_OPTICS["pine"]
    out = []
    for k_old, k_tip, brown, light, aged_prob, cones in _NEEDLE_TIERS:
        c_old = prospect_d_leaf_optics(replace(pine, C_ab=pine.C_ab * k_old, C_brown=pine.C_brown + brown))[0]
        c_tip = prospect_d_leaf_optics(replace(pine, C_ab=pine.C_ab * k_tip))[0]
        out.append((c_old * light, c_tip, aged_prob, cones))
    return out


def _fascicle_budget(d_scale: float) -> int:
    """Total fascicles per prototype at a given crown density."""
    n_sec = 2 if d_scale < 1.20 else 4
    return (
        max(16, int(round(26 * d_scale)))
        + 6 * max(13, int(round(19 * d_scale)))
        + n_sec * max(10, int(round(14 * d_scale)))
    )


def _split_budget(total: int, shares: list[float]) -> list[int]:
    """Largest-remainder split: integer counts that sum exactly to `total`."""
    raw = np.asarray(shares, np.float64) * (total / float(sum(shares)))
    n = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - n), kind="stable")[: total - int(n.sum())]:
        n[k] += 1
    return [int(k) for k in n]


def build_ponderosa_pine_shoot_prototypes(
    mb_pine_boughs: list,
    sim_to_yup_fn,
    compute_smooth_normals_fn,
    *,
    crown_density: float = 1.0,
    snow_frost: float = 0.0,
    seed: int = 7709,
) -> dict[str, int]:
    """Populate 6 opaque 3D Ponderosa pine bough prototypes (shadow -> mid -> sunlit -> cone-bearing).

    Each prototype grows forward along ``+Y_sim`` (``-Z_yup``) with ``+Z_sim`` (``+Y_yup``) up,
    forming a layered, asymmetric compound Ponderosa bough pad.
    Returns summary counts: ``n_protos``, ``total_verts``, ``total_tris``, ``total_needles``.
    """
    rng = np.random.default_rng(seed)
    golden_angle = 2.399963229728653

    pine_palettes = _needle_palettes()
    col_twig = np.array([0.095, 0.050, 0.027], np.float32)
    col_sheath = np.array([0.145, 0.098, 0.048], np.float32)
    col_aged = prospect_d_leaf_optics(SPECIES_LEAF_OPTICS["pine"])[3]
    col_cone = np.array([0.148, 0.078, 0.034], np.float32)
    col_snow = np.array([0.72, 0.79, 0.88], np.float32)
    sf = float(max(0.0, min(1.0, snow_frost)))

    total_verts = 0
    total_tris = 0
    total_needles = 0
    n_budget = _fascicle_budget(float(max(0.55, min(1.85, crown_density))))

    for pi, (c_lo, c_hi, aged_prob, has_cones) in enumerate(pine_palettes):
        if pi >= len(mb_pine_boughs):
            break
        bp: list = []
        bi: list = []
        bc: list = []
        bu: list = []
        vc = 0

        def add_pine_subtwig(origin: np.ndarray, axis_dir: np.ndarray, length: float, n_fasc: int, r0: float, tf0: float, lift: float):
            """Add one crooked twig bare over [0, tf0] and tufted over [tf0, 1]; returns its spine function."""
            nonlocal vc, total_needles
            d = axis_dir / max(float(np.linalg.norm(axis_dir)), 1e-6)
            # Construct right-handed orthonormal frame (u_a, v_a, d) with v_a biased skyward (+Z_sim)
            z_up = np.array([0.0, 0.0, 1.0], np.float32) if abs(float(d[2])) < 0.95 else np.array([1.0, 0.0, 0.0], np.float32)
            u_a = np.cross(z_up, d)
            u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
            v_a = np.cross(d, u_a)
            v_a /= max(float(np.linalg.norm(v_a)), 1e-6)
            bend_u = length * float(rng.uniform(-0.12, 0.12))
            bend_v = length * lift * float(rng.uniform(0.75, 1.25))
            kink = length * float(rng.uniform(0.030, 0.060)) * (1.0 if rng.random() < 0.5 else -1.0)

            def spine(f: float) -> np.ndarray:
                # Sideways S-kink (old growth zigzags at each year's node) + phototropic upward curl
                return origin + d * (f * length) + u_a * (bend_u * f * f + kink * math.sin(f * 2.0 * math.pi)) + v_a * (bend_v * f * f)

            # Slender woody reddish-brown sub-twig core (3 segments, triangular prism = 18 outward tris)
            base_vc = vc
            for s in range(4):
                f = s / 3.0
                c_pt = spine(f)
                r_tw = r0 * (1.0 - 0.56 * f)
                shade_w = 0.72 + 0.38 * f
                for ka, a in enumerate((0.0, 2.0944, 4.1888)):
                    bp.append(c_pt + (u_a * math.cos(a) + v_a * math.sin(a)) * r_tw)
                    bc.append([col_twig[0] * shade_w, col_twig[1] * shade_w, col_twig[2] * shade_w, 1.0])
                    bu.append([ka / 2.0, f])
                    vc += 1
            for s in range(3):
                for k_s in range(3):
                    kn = (k_s + 1) % 3
                    a0, a1 = base_vc + s * 3 + k_s, base_vc + s * 3 + kn
                    b0, b1 = base_vc + (s + 1) * 3 + k_s, base_vc + (s + 1) * 3 + kn
                    bi.extend([a0, a1, b1, a0, b1, b0])

            # Spiraling 3-needle Pinus ponderosa fascicles: 45% along the older tuft, 55% in the terminal candle rosette
            az_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            for fi in range(n_fasc):
                q = (fi + 0.5) / float(n_fasc)
                tf = tf0 + (0.72 - tf0) * (q / 0.45) if q < 0.45 else 0.72 + 0.28 * ((q - 0.45) / 0.55)
                s_t = (tf - tf0) / (1.0 - tf0)  # 0 at the oldest retained needles, 1 at the terminal bud
                # Phototropism: warp the golden-angle spiral so fascicles crowd toward the skyward side
                phi = fi * golden_angle + az_phase + float(rng.uniform(-0.22, 0.22))
                az = 0.5 * math.pi + phi - 0.34 * math.sin(phi)
                b_pt = spine(tf)
                cone_a = math.radians(80.0 - 54.0 * s_t + float(rng.uniform(-12.0, 12.0)))
                rad_c = u_a * math.cos(az) + v_a * math.sin(az)
                fdir = d * math.cos(cone_a) + rad_c * math.sin(cone_a)
                fdir /= max(float(np.linalg.norm(fdir)), 1e-6)
                tuft_lift = np.array([0.0, 0.0, 0.05 + 0.20 * s_t], np.float32)

                for ni in range(3):
                    n_az = az + (ni - 1) * float(rng.uniform(0.18, 0.28))
                    n_ca = cone_a + float(rng.uniform(-0.14, 0.14))
                    n_len = float(rng.uniform(0.15, 0.225)) * (0.84 + 0.28 * math.sin((0.15 + 0.70 * s_t) * math.pi))
                    rad_dir = u_a * math.cos(n_az) + v_a * math.sin(n_az)
                    ndir = d * math.cos(n_ca) + rad_dir * math.sin(n_ca) + tuft_lift
                    ndir /= max(float(np.linalg.norm(ndir)), 1e-6)
                    p_vec = np.cross(ndir, d)
                    pl = float(np.linalg.norm(p_vec))
                    # Soft fuller pine fascicle clusters (no prickly thin wire-hedgehog look at mid/far distance)
                    p_vec = (p_vec / pl if pl > 1e-4 else u_a) * float(rng.uniform(0.0032, 0.0048))

                    # Graceful arching needle: rises, then its own weight droops the tip
                    p0 = b_pt + fdir * 0.007
                    p1 = p0 + ndir * (n_len * 0.56) + np.array([0.0, 0.0, 0.010], np.float32)
                    p2 = p0 + ndir * n_len + np.array([0.0, 0.0, -0.018], np.float32)

                    bp.extend([p0 - p_vec, p0 + p_vec, p1 + p_vec * 0.62, p1 - p_vec * 0.62, p2])
                    bu.extend([[0.0, 0.0], [1.0, 0.0], [1.0, 0.54], [0.0, 0.54], [0.5, 1.0]])
                    bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3, vc + 3, vc + 2, vc + 4])

                    # Tuft self-occlusion: shaded where needles meet the wood and on the ground-facing side
                    sky_side = 0.86 + 0.14 * float(np.clip(rad_dir[2], -1.0, 1.0))
                    ao_int = (0.52 + 0.48 * (s_t ** 0.72)) * sky_side
                    if rng.random() < aged_prob * 1.6 and s_t < 0.36:
                        c_b = col_aged * float(rng.uniform(0.76, 1.08)) * ao_int
                        c_t = c_b * 1.15
                    else:
                        mix_t = float(rng.uniform(0.14, 0.96)) * (0.58 + 0.42 * s_t)
                        c_b = (c_lo * (1.0 - mix_t * 0.55) + c_hi * (mix_t * 0.55)) * ao_int
                        c_t = (c_lo * (1.0 - mix_t) + c_hi * mix_t) * (0.76 + 0.30 * s_t) * sky_side
                    c_base = c_b * 0.50 + col_sheath * (0.42 * ao_int)
                    c_mid = c_b * 0.46 + c_t * 0.54
                    if sf > 0.02:
                        # Realistic upper-side snow/rime loading on upward-facing conifer needles
                        up_w = float(max(0.0, min(1.0, (float(ndir[2]) + 0.35) / 0.95))) * (0.45 + 0.55 * tf)
                        w_mid = min(0.88, sf * up_w * 0.62)
                        w_tip = min(0.92, sf * up_w * 0.85)
                        c_mid = c_mid * (1.0 - w_mid) + col_snow * w_mid
                        c_t = c_t * (1.0 - w_tip) + col_snow * w_tip
                    bc.extend([
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_mid[0], c_mid[1], c_mid[2], 1.0],
                        [c_mid[0], c_mid[1], c_mid[2], 1.0],
                        [c_t[0], c_t[1], c_t[2], 1.0],
                    ])
                    vc += 5
                    total_needles += 1
            return spine

        lift, twigs = _BOUGH_ARCHITECTURES[pi]
        n_fascs = _split_budget(n_budget, [t[5] for t in twigs])
        spines: list = []
        radii: list[float] = []
        for (par, t_att, yaw_deg, pitch_deg, t_len, _, tf0), n_fasc in zip(twigs, n_fascs):
            jit = 0.0 if par < 0 else 5.0
            az_r = math.radians(yaw_deg + float(rng.uniform(-jit, jit)))
            pt_r = math.radians(pitch_deg + float(rng.uniform(-0.6 * jit, 0.6 * jit)))
            t_dir = np.array([
                math.sin(az_r) * math.cos(pt_r),
                math.cos(az_r) * math.cos(pt_r),
                math.sin(pt_r),
            ], np.float32)
            if par < 0:
                orig, r0 = np.array([0.0, -0.09, -0.025], np.float32), 0.0135
            else:
                # Attach on the parent's curved spine, never thicker than the parent at that point
                orig = spines[par](t_att)
                r0 = min(0.0082, 0.88 * radii[par] * (1.0 - 0.56 * t_att))
            spines.append(add_pine_subtwig(orig, t_dir, t_len, n_fasc, r0, tf0, lift))
            radii.append(r0)

        if has_cones:
            # 2 realistic hanging 3D woody Ponderosa cones seated on the bare inner wood of the leader and a lateral
            for c_orig, sgn_c in ((spines[0](0.36), 1.0), (spines[2](0.30), -1.0)):
                c_dir = np.array([sgn_c * 0.36, 0.24, -0.88], np.float32)
                c_dir /= max(float(np.linalg.norm(c_dir)), 1e-6)
                cu = np.cross(c_dir, np.array([0.0, 1.0, 0.0], np.float32))
                cu /= max(float(np.linalg.norm(cu)), 1e-6)
                cv = np.cross(c_dir, cu)
                c_base_vc = vc
                for ri in range(5):
                    rf = ri / 4.0
                    rad = 0.034 * (max(0.0, math.sin(rf * math.pi)) ** 0.72) + 0.004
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
