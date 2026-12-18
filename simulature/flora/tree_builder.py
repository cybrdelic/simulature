"""Reusable Parametric Single-Tree Biomechanical Mesh & Foliage Bough Generator.

Produces a complete, zero-clone 3D Sierra Nevada species tree (root-flared fluted trunk,
Order 1 & Order 2 gnarled biomechanical branches with proper bark UVs & smooth normals,
and oriented 3D foliage bough instance transforms calibrated directly to
`simulature.flora.build_botanical_bough_prototypes()` & `make_botanical_foliage_atlases()`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulature.flora.crown_density import SPECIES_CROWN_SPECS

SUPPORTED_TREE_SPECIES = ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder")


@dataclass
class SpeciesTreeMesh:
    """Engine-agnostic Y-up single-tree woody geometry + instanced foliage bough transforms."""

    species: str
    height_m: float
    dbh_m: float
    # Woody skeleton (trunk + Order 1/2 gnarled branches) in Y-up meters
    wood_pos: np.ndarray      # (V, 3) float32
    wood_nrm: np.ndarray      # (V, 3) float32
    wood_uv: np.ndarray       # (V, 2) float32
    wood_col: np.ndarray      # (V, 4) float32 (baked collar/base AO)
    wood_idx: np.ndarray      # (3*T,) uint32
    # Instanced botanical foliage boughs: (proto_local_idx, translation_xyz, quat_xyzw, uniform_scale)
    boughs: list[tuple[int, list[float], list[float], float]]


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _quat_from_basis(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> list[float]:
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


def _bough_quat_from_dir(forward_yup: np.ndarray, rng: np.random.Generator, roll_jitter: float = 0.35) -> list[float]:
    """Align a botanical bough prototype (whose shoot grows along +Y in sim / -Z in Y-up) along `forward_yup`."""
    # `build_botanical_bough_prototypes` builds shoots along +Y in Simulature coords -> (x, z, -y) = -Z in Y-up!
    fwd = _norm(forward_yup)
    rz = -fwd  # so local -Z points along fwd!
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(rz[1])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    rx = _norm(np.cross(up_ref, rz))
    ry = _norm(np.cross(rz, rx))
    # Organic roll around shoot axis
    ang = float(rng.uniform(-roll_jitter, roll_jitter))
    ca, sa = math.cos(ang), math.sin(ang)
    rx2 = rx * ca + ry * sa
    ry2 = -rx * sa + ry * ca
    return _quat_from_basis(rx2, ry2, rz)


def _sweep_tube(
    pts: np.ndarray,
    rads: np.ndarray,
    n_sides: int,
    *,
    uv_u_scale: float = 1.0,
    uv_v_scale: float = 1.0,
    flute_amp: float = 0.0,
    flute_n: float = 5.0,
    flute_phase: float = 0.0,
    ao_base: float = 0.72,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep a smooth parallel-transport circular/fluted tube along a 3D Y-up polyline."""
    K = len(pts)
    assert K >= 2
    tang = np.zeros_like(pts, dtype=np.float32)
    tang[0] = _norm(pts[1] - pts[0])
    tang[-1] = _norm(pts[-1] - pts[-2])
    for i in range(1, K - 1):
        tang[i] = _norm(pts[i + 1] - pts[i - 1])

    # Parallel-transport Bishop frame along curve to avoid twist kinks
    u_vec = np.zeros_like(pts, dtype=np.float32)
    v_vec = np.zeros_like(pts, dtype=np.float32)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(float(tang[0, 0])) < 0.85 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u_vec[0] = _norm(np.cross(tang[0], ref))
    v_vec[0] = _norm(np.cross(tang[0], u_vec[0]))
    for i in range(1, K):
        u_proj = u_vec[i - 1] - tang[i] * float(np.dot(u_vec[i - 1], tang[i]))
        u_vec[i] = _norm(u_proj) if float(np.linalg.norm(u_proj)) > 1e-5 else _norm(np.cross(tang[i], v_vec[i - 1]))
        v_vec[i] = _norm(np.cross(tang[i], u_vec[i]))

    s_len = np.zeros(K, dtype=np.float32)
    for i in range(1, K):
        s_len[i] = s_len[i - 1] + float(np.linalg.norm(pts[i] - pts[i - 1]))

    stride = n_sides + 1
    P = np.empty((K * stride, 3), dtype=np.float32)
    N = np.empty((K * stride, 3), dtype=np.float32)
    U = np.empty((K * stride, 2), dtype=np.float32)
    C = np.ones((K * stride, 4), dtype=np.float32)

    for i in range(K):
        frac = i / float(max(1, K - 1))
        r0 = float(rads[i])
        fl_env = flute_amp * math.exp(-frac * 4.5)
        ao = ao_base + (1.0 - ao_base) * min(1.0, frac * 2.5)
        for s in range(stride):
            uu = s / float(n_sides)
            ang = uu * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            fl = 1.0 + fl_env * math.cos(flute_n * ang + flute_phase)
            radial_dir = u_vec[i] * ca + v_vec[i] * sa
            idx = i * stride + s
            P[idx] = pts[i] + radial_dir * (r0 * fl)
            N[idx] = _norm(radial_dir)
            U[idx] = [uu * uv_u_scale, float(s_len[i]) * uv_v_scale]
            C[idx, :3] = ao

    tris = []
    for i in range(K - 1):
        row0 = i * stride
        row1 = (i + 1) * stride
        for s in range(n_sides):
            a, b = row0 + s, row0 + s + 1
            c, d = row1 + s, row1 + s + 1
            tris.extend([a, c, b, b, c, d])
    I = np.asarray(tris, dtype=np.uint32)
    return P, N, U, C, I


def build_species_tree(
    species: str,
    *,
    height_m: float = 8.5,
    dbh_m: float = 0.42,
    seed: int = 101,
    crown_density: float = 1.0,
    origin_yup: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SpeciesTreeMesh:
    """Build a realistic branching 3D Sierra tree mesh + oriented botanical bough instance list."""
    if species not in SUPPORTED_TREE_SPECIES:
        raise ValueError(f"Unknown tree species={species!r}; expected one of {SUPPORTED_TREE_SPECIES}")

    rng = np.random.default_rng(seed)
    ox, oy, oz = map(float, origin_yup)
    origin = np.array([ox, oy, oz], dtype=np.float32)
    r_base = max(0.06, float(dbh_m) * 0.5)
    H = max(2.5, float(height_m))
    dens = float(np.clip(crown_density, 0.5, 1.8))

    # Species-specific architectural silhouette parameters
    if species == "ponderosa_pine":
        crown_start = 0.42
        n_limbs = int(round(16 * dens))
        n_protos = 6
        bough_scale_base = 0.86 * (H / 8.5) ** 0.55
        trunk_crook = 0.14
        limb_droop = -0.18
        limb_up_tip = 0.24
        flute_amp = 0.11
        crown_rad_f = 0.34
    elif species == "incense_cedar":
        crown_start = 0.22
        n_limbs = int(round(20 * dens))
        n_protos = 3
        bough_scale_base = 0.82 * (H / 8.5) ** 0.55
        trunk_crook = 0.09
        limb_droop = -0.28
        limb_up_tip = 0.20
        flute_amp = 0.16
        crown_rad_f = 0.30
    elif species == "black_oak":
        crown_start = 0.32
        n_limbs = int(round(10 * dens))
        n_protos = 3
        bough_scale_base = 0.92 * (H / 7.5) ** 0.55
        trunk_crook = 0.38
        limb_droop = 0.42
        limb_up_tip = 0.18
        flute_amp = 0.13
        crown_rad_f = 0.46
    else:  # white_alder
        crown_start = 0.28
        n_limbs = int(round(12 * dens))
        n_protos = 3
        bough_scale_base = 0.80 * (H / 7.5) ** 0.55
        trunk_crook = 0.32
        limb_droop = 0.35
        limb_up_tip = 0.12
        flute_amp = 0.08
        crown_rad_f = 0.38

    pos_chunks, nrm_chunks, uv_chunks, col_chunks, idx_chunks = [], [], [], [], []
    v_offset = 0

    def push_tube(P, N, U, C, I):
        nonlocal v_offset
        pos_chunks.append(P)
        nrm_chunks.append(N)
        uv_chunks.append(U)
        col_chunks.append(C)
        idx_chunks.append(I + v_offset)
        v_offset += len(P)

    # 1. Main fluted root-flared trunk (Order 0)
    n_t = 18
    t_pts = np.zeros((n_t, 3), dtype=np.float32)
    t_rads = np.zeros(n_t, dtype=np.float32)
    lean_az = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_x, lean_z = math.cos(lean_az) * trunk_crook, math.sin(lean_az) * trunk_crook
    trunk_top_frac = 0.94 if species in ("ponderosa_pine", "incense_cedar") else 0.72
    for i in range(n_t):
        f = i / float(n_t - 1)
        y = f * H * trunk_top_frac
        sway = math.sin(f * math.pi * 1.45) * trunk_crook * 0.45
        t_pts[i] = origin + np.array([
            lean_x * (f ** 1.3) + sway * math.cos(lean_az + 1.2),
            y,
            lean_z * (f ** 1.3) + sway * math.sin(lean_az + 1.2),
        ], dtype=np.float32)
        root_flare = 1.0 + 0.48 * math.exp(-f * 11.0)
        t_rads[i] = max(0.025, r_base * root_flare * ((1.0 - 0.86 * f) ** 0.85))

    push_tube(*_sweep_tube(
        t_pts, t_rads, n_sides=24,
        uv_u_scale=max(1.0, round(2.0 * math.pi * r_base / 0.65)),
        uv_v_scale=0.58,
        flute_amp=flute_amp, flute_n=float(rng.integers(5, 8)),
        flute_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
        ao_base=0.68,
    ))

    # 2. Gnarled Order 1 primary branches + Order 2 forked twigs + botanical foliage bough anchors
    boughs: list[tuple[int, list[float], list[float], float]] = []
    golden_angle = 2.39996323
    base_az = float(rng.uniform(0.0, 2.0 * math.pi))

    for li in range(n_limbs):
        u_h = li / float(max(1, n_limbs - 1))
        h_frac = crown_start + u_h * (trunk_top_frac - crown_start - 0.04)
        # Interpolate parent point & radius on trunk
        f_idx = h_frac / trunk_top_frac * (n_t - 1)
        i0 = min(n_t - 2, int(f_idx))
        w = f_idx - i0
        p0 = t_pts[i0] * (1.0 - w) + t_pts[i0 + 1] * w
        r_parent = float(t_rads[i0] * (1.0 - w) + t_rads[i0 + 1] * w)

        az = base_az + li * golden_angle + float(rng.uniform(-0.22, 0.22))
        radial = np.array([math.cos(az), 0.0, math.sin(az)], dtype=np.float32)
        side = np.array([-math.sin(az), 0.0, math.cos(az)], dtype=np.float32)

        # Crown silhouette envelope (conical for conifers, broad spreading dome for oak/alder)
        if species in ("ponderosa_pine", "incense_cedar"):
            env = math.sin(max(0.08, (1.0 - u_h) ** 0.72) * math.pi * 0.55)
        else:
            env = 0.62 + 0.45 * math.sin(u_h * math.pi * 0.85)
        limb_len = H * crown_rad_f * env * float(rng.uniform(0.82, 1.18))
        r_limb0 = max(0.024, min(r_parent * 0.58, r_base * (0.34 if species == "black_oak" else 0.24) * (1.05 - 0.45 * u_h)))

        n_seg = 7
        b_pts = np.zeros((n_seg, 3), dtype=np.float32)
        b_rads = np.zeros(n_seg, dtype=np.float32)
        gnarl_s = float(rng.uniform(-0.18, 0.18))
        for si in range(n_seg):
            sf = si / float(n_seg - 1)
            # Elastica droop mid-limb + phototropic upward sweep at tips
            y_off = limb_len * (limb_droop * sf + limb_up_tip * (sf ** 2.2) + (0.28 * u_h * sf))
            s_off = limb_len * gnarl_s * math.sin(sf * math.pi)
            b_pts[si] = p0 + radial * (limb_len * sf) + np.array([0.0, y_off, 0.0], dtype=np.float32) + side * s_off
            collar = 1.0 + 0.35 * math.exp(-sf * 8.0)
            b_rads[si] = max(0.012, r_limb0 * collar * (1.0 - 0.78 * sf))

        push_tube(*_sweep_tube(b_pts, b_rads, n_sides=10, uv_u_scale=1.0, uv_v_scale=0.85, ao_base=0.62))

        # Add 2 forked Order 2 lateral sub-branches & attach botanical foliage boughs along outer 60% of limb
        for sub_i, (sf_att, sgn) in enumerate(((0.46, -1.0), (0.68, 1.0))):
            si0 = min(n_seg - 2, int(sf_att * (n_seg - 1)))
            sp0 = b_pts[si0]
            sub_dir = _norm(radial * 0.72 + side * (sgn * 0.58) + np.array([0.0, 0.26 + 0.15 * u_h, 0.0], dtype=np.float32))
            sub_len = limb_len * float(rng.uniform(0.36, 0.54))
            sub_pts = np.stack([
                sp0,
                sp0 + sub_dir * (sub_len * 0.52) + np.array([0.0, -0.04 * sub_len, 0.0], dtype=np.float32),
                sp0 + sub_dir * sub_len + np.array([0.0, 0.08 * sub_len, 0.0], dtype=np.float32),
            ], axis=0).astype(np.float32)
            sub_rads = np.array([b_rads[si0] * 0.68, b_rads[si0] * 0.44, max(0.008, b_rads[si0] * 0.24)], dtype=np.float32)
            push_tube(*_sweep_tube(sub_pts, sub_rads, n_sides=6, uv_u_scale=1.0, uv_v_scale=1.0, ao_base=0.72))

            # Attach 2 dense botanical foliage boughs near each sub-branch tip
            for k_f in (0.65, 1.0):
                fp = sub_pts[1] * (1.0 - k_f) + sub_pts[2] * k_f if k_f < 1.0 else sub_pts[2]
                b_dir = _norm(sub_dir + np.array([float(rng.uniform(-0.25, 0.25)), float(rng.uniform(0.05, 0.35)), float(rng.uniform(-0.25, 0.25))], dtype=np.float32))
                scl = bough_scale_base * float(rng.uniform(0.82, 1.22)) * (1.0 - 0.18 * u_h)
                boughs.append((int(rng.integers(0, n_protos)), fp.tolist(), _bough_quat_from_dir(b_dir, rng), scl))

        # Terminal tip foliage rosette on primary limb
        tip_dir = _norm(b_pts[-1] - b_pts[-2] + np.array([0.0, 0.15, 0.0], dtype=np.float32))
        boughs.append((
            int(rng.integers(0, n_protos)),
            b_pts[-1].tolist(),
            _bough_quat_from_dir(tip_dir, rng),
            bough_scale_base * float(rng.uniform(0.95, 1.32)) * (1.0 - 0.15 * u_h),
        ))

    # 3. Crown apex leader boughs so tree tops have full sunlit botanical silhouette
    apex = t_pts[-1]
    for k_ap in range(5):
        ap_az = k_ap * golden_angle + base_az
        ap_dir = _norm(np.array([0.45 * math.cos(ap_az), 0.85, 0.45 * math.sin(ap_az)], dtype=np.float32))
        ap_pos = apex + np.array([0.14 * math.cos(ap_az), -0.18 + 0.10 * k_ap, 0.14 * math.sin(ap_az)], dtype=np.float32)
        boughs.append((
            int(rng.integers(0, n_protos)),
            ap_pos.tolist(),
            _bough_quat_from_dir(ap_dir, rng),
            bough_scale_base * float(rng.uniform(0.75, 1.05)),
        ))

    return SpeciesTreeMesh(
        species=species,
        height_m=H,
        dbh_m=dbh_m,
        wood_pos=np.concatenate(pos_chunks, axis=0),
        wood_nrm=np.concatenate(nrm_chunks, axis=0),
        wood_uv=np.concatenate(uv_chunks, axis=0),
        wood_col=np.concatenate(col_chunks, axis=0),
        wood_idx=np.concatenate(idx_chunks, axis=0),
        boughs=boughs,
    )
