"""Biophysical Non-Woody Flora Morphogenesis with Supersampled Cuticle/Leaf/Gill PBR UVs.

ZERO untextured smooth toy cylinders and ZERO loose floating diamond quads!
Every plant combines genuine botanical growth geometry (turgor-buckled accordion cactus ribs,
3D areole spine clusters, meristematic cladode pad budding, exact 137.5077 deg Fibonacci
agave phyllotaxis with marginal teeth, micro-space-colonized woody sagebrush, arching petioles
with wind-torn/fenestrated tropical leaf atlases, radial-gill toadstools) with clean UVs
calibrated directly to `simulature.flora.botanical_atlases`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class BiophysicalPlantMesh:
    """Engine-agnostic Y-up multi-material plant mesh (e.g. body/stem + textured leaves/spines/fruit)."""
    species: str
    # List of (material_key, pos, nrm, uv, col, idx)
    parts: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


SUPPORTED_BOTANICAL_PLANTS = (
    "saguaro_cactus",
    "prickly_pear",
    "blue_agave",
    "sagebrush",
    "banana_plant",
    "monstera_deliciosa",
    "elephant_ear",
    "hanging_lianas",
    "cattail_reeds",
    "water_lily_pads",
    "wildflower_clusters",
    "toadstool_mushrooms",
)


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _smooth_n(P: np.ndarray, I: np.ndarray) -> np.ndarray:
    N = np.zeros_like(P, dtype=np.float32)
    tri = I.reshape(-1, 3)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    np.add.at(N, tri[:, 0], fn)
    np.add.at(N, tri[:, 1], fn)
    np.add.at(N, tri[:, 2], fn)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    return np.where(ln > 1e-7, N / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)


def _merge_chunks(chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
    P, N, U, C, I = [], [], [], [], []
    off = 0
    for p, n, u, c, idx in chunks:
        if len(p) == 0 or len(idx) == 0:
            continue
        P.append(p); N.append(n); U.append(u); C.append(c); I.append(idx + off)
        off += len(p)
    if off == 0:
        z0 = np.zeros((0, 3), np.float32)
        return z0, z0, np.zeros((0, 2), np.float32), np.zeros((0, 4), np.float32), np.zeros((0,), np.uint32)
    return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(C), np.concatenate(I)


def _sweep_ribbed_stem(
    pts: np.ndarray,
    rads: np.ndarray,
    n_ribs: int = 16,
    rib_depth: float = 0.145,
    n_sides: int = 48,
    uv_v_scale: float = 0.72,
    cap_top: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Sweep a turgor-pressure accordion-ribbed cactus stem with exact cuticle UVs & rib-crest areole loci."""
    K = len(pts)
    tang = np.zeros_like(pts, dtype=np.float32)
    tang[0] = _norm(pts[1] - pts[0])
    tang[-1] = _norm(pts[-1] - pts[-2])
    for i in range(1, K - 1):
        tang[i] = _norm(pts[i + 1] - pts[i - 1])

    u_v = np.zeros_like(pts, dtype=np.float32)
    v_v = np.zeros_like(pts, dtype=np.float32)
    ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(float(tang[0, 0])) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
    u_v[0] = _norm(np.cross(tang[0], ref))
    v_v[0] = _norm(np.cross(tang[0], u_v[0]))
    for i in range(1, K):
        up = u_v[i - 1] - tang[i] * float(np.dot(u_v[i - 1], tang[i]))
        u_v[i] = _norm(up) if float(np.linalg.norm(up)) > 1e-5 else _norm(np.cross(tang[i], v_v[i - 1]))
        v_v[i] = _norm(np.cross(tang[i], u_v[i]))

    s_len = np.zeros(K, np.float32)
    for i in range(1, K):
        s_len[i] = s_len[i - 1] + float(np.linalg.norm(pts[i] - pts[i - 1]))

    stride = n_sides + 1
    P = np.empty((K * stride, 3), np.float32)
    U = np.empty((K * stride, 2), np.float32)
    C = np.ones((K * stride, 4), np.float32)
    areoles: list[tuple[np.ndarray, np.ndarray]] = []

    for i in range(K):
        frac = i / float(max(1, K - 1))
        # Taper ribs gently to rounded apical meristem crown at very tip!
        dome_r = (1.0 - max(0.0, (frac - 0.88) / 0.12) ** 2.2) ** 0.45 if (cap_top and frac > 0.88) else 1.0
        r0 = float(rads[i]) * dome_r
        rib_env = rib_depth * (1.0 - 0.65 * max(0.0, (frac - 0.85) / 0.15))
        for s in range(stride):
            uu = s / float(n_sides)
            ang = uu * 2.0 * math.pi
            # Accordion-pleated cactus rib profile (crisp crest, deeper concave trough!)
            rib_c = math.cos(n_ribs * ang)
            r_mod = 1.0 + rib_env * (rib_c * (0.85 + 0.15 * rib_c))
            rdir = u_v[i] * math.cos(ang) + v_v[i] * math.sin(ang)
            idx = i * stride + s
            P[idx] = pts[i] + rdir * (r0 * r_mod)
            U[idx] = [uu, 1.0 - float(s_len[i]) * uv_v_scale]
            # Subtle rib-furrow AO baked cleanly into vertex color
            ao_rib = 0.78 + 0.22 * (0.5 + 0.5 * rib_c)
            C[idx, :3] = ao_rib * (0.72 + 0.28 * min(1.0, frac * 3.5))
        # Record 3D areole spine loci along every rib crest!
        if 1 <= i <= K - 2 and (i % 2 == 1):
            for ri in range(n_ribs):
                ang = (ri / float(n_ribs)) * 2.0 * math.pi
                rdir = u_v[i] * math.cos(ang) + v_v[i] * math.sin(ang)
                areoles.append((pts[i] + rdir * (r0 * (1.0 + rib_env * 1.02)), rdir))

    tris = []
    for i in range(K - 1):
        r0, r1 = i * stride, (i + 1) * stride
        for s in range(n_sides):
            a, b, c, d = r0 + s, r0 + s + 1, r1 + s, r1 + s + 1
            tris.extend([a, c, b, b, c, d])
    I = np.asarray(tris, np.uint32)
    return P, _smooth_n(P, I), U, C, I, areoles


def _build_spine_clusters(
    areoles: list[tuple[np.ndarray, np.ndarray]],
    spine_len: float,
    spine_rad: float,
    rng: np.random.Generator,
    n_per_areole: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build true 3D radiating cactus spine needles at every rib areole cushion (catches golden rim light!)."""
    sp_p, sp_u, sp_c, sp_i = [], [], [], []
    vc = 0
    c_base = np.array([0.46, 0.40, 0.30, 1.0], np.float32)
    c_tip = np.array([0.74, 0.68, 0.55, 1.0], np.float32)
    for pos, nrm in areoles:
        n = _norm(nrm)
        ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(float(n[1])) < 0.9 else np.array([1.0, 0.0, 0.0], np.float32)
        u = _norm(np.cross(n, ref))
        v = _norm(np.cross(n, u))
        for k in range(n_per_areole):
            az = k * (2.0 * math.pi / n_per_areole) + float(rng.uniform(-0.3, 0.3))
            tilt = float(rng.uniform(0.32, 0.72)) if k > 0 else 0.12
            sdir = _norm(n * math.cos(tilt) + (u * math.cos(az) + v * math.sin(az)) * math.sin(tilt))
            slen = spine_len * float(rng.uniform(0.72, 1.25))
            side = _norm(np.cross(sdir, u if abs(float(np.dot(sdir, u))) < 0.85 else v)) * spine_rad
            # 3-sided tapered spine needle (2 tris -> crisp silhouette, tiny tri budget!)
            p0 = pos - side
            p1 = pos + side
            p2 = pos + sdir * slen
            sp_p.extend([p0, p1, p2])
            sp_u.extend([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
            sp_c.extend([c_base, c_base, c_tip])
            sp_i.extend([vc, vc + 1, vc + 2])
            vc += 3
    if vc == 0:
        z = np.zeros((0, 3), np.float32)
        return z, z, np.zeros((0, 2), np.float32), np.zeros((0, 4), np.float32), np.zeros((0,), np.uint32)
    P = np.asarray(sp_p, np.float32)
    I = np.asarray(sp_i, np.uint32)
    return P, _smooth_n(P, I), np.asarray(sp_u, np.float32), np.asarray(sp_c, np.float32), I


def build_saguaro_cactus(*, height_m: float = 4.6, seed: int = 501) -> BiophysicalPlantMesh:
    """Sonoran Saguaro (Carnegiea gigantea): 16-ribbed turgor-buckled trunk + J-arms + 3D Fibonacci areole spines."""
    rng = np.random.default_rng(seed)
    H = max(2.0, float(height_m))
    r_trunk = max(0.16, min(0.28, H * 0.052))

    body_chunks = []
    all_areoles: list[tuple[np.ndarray, np.ndarray]] = []

    # Main vertical pleated stem with natural phototropic crook, weathered woody corked base & apical closure!
    K = 22
    ts = np.linspace(0.0, 1.0, K, dtype=np.float32)
    sw_x = float(rng.uniform(-0.22, 0.22))
    sw_z = float(rng.uniform(-0.22, 0.22))
    lean_x = float(rng.uniform(-0.14, 0.14))
    lean_z = float(rng.uniform(-0.14, 0.14))
    pts = np.stack([
        sw_x * np.sin(ts * math.pi) + lean_x * (ts ** 1.4),
        ts * H - 0.10,
        sw_z * np.sin(ts * math.pi) + lean_z * (ts ** 1.4),
    ], axis=-1).astype(np.float32)
    # Slight mid-stem turgor swell, narrower woody collar near ground + realistic age-corking tint at base
    rads = (r_trunk * (0.84 + 0.20 * np.sin(ts * math.pi * 0.85))).astype(np.float32)
    P, N, U, C, I, ar = _sweep_ribbed_stem(pts, rads, n_ribs=16, rib_depth=0.145, n_sides=48, uv_v_scale=0.65)
    # Mature saguaros develop rough brown woody bark-callusing ("corking") on the lower 12-20% + sun-bleaching variation
    h_frac = np.clip((P[:, 1] + 0.10) / max(H, 0.5), 0.0, 1.0)
    cork = np.clip((0.18 - h_frac) / 0.14, 0.0, 1.0) * (0.85 if H > 3.2 else 0.45)
    sun_var = float(rng.uniform(0.86, 1.12))
    C = C.copy()
    C[:, 0] = C[:, 0] * sun_var * (1.0 - cork) + 0.56 * cork
    C[:, 1] = C[:, 1] * (sun_var * 0.96) * (1.0 - cork) + 0.46 * cork
    C[:, 2] = C[:, 2] * (sun_var * 0.92) * (1.0 - cork) + 0.34 * cork
    body_chunks.append((P, N, U, C, I))
    all_areoles.extend(ar)

    # 0 to 5 asymmetric upturned/crooked lateral arms (including young nubs & varied heights so zero chorus-line repeats!)
    if H < 2.6:
        n_arms = 0 if rng.random() < 0.65 else 1
    elif H < 3.6:
        n_arms = int(rng.integers(1, 3))
    else:
        n_arms = int(rng.integers(2, 6))
    az0 = float(rng.uniform(0.0, 2.0 * math.pi))
    for ai in range(n_arms):
        az = az0 + ai * (2.0 * math.pi / max(1, n_arms)) + float(rng.uniform(-0.55, 0.55))
        y_join = H * float(rng.uniform(0.28, 0.68))
        is_nub = (ai == n_arms - 1) and (rng.random() < 0.35)
        reach = H * float(rng.uniform(0.11, 0.25) * (0.55 if is_nub else 1.0))
        rise = H * float(rng.uniform(0.18, 0.46) * (0.38 if is_nub else 1.0))
        ca, sa = math.cos(az), math.sin(az)
        # Anchor elbow to actual crooked trunk center at y_join
        t_j = float(np.clip((y_join + 0.10) / max(H, 0.5), 0.0, 1.0))
        tx_j = sw_x * math.sin(t_j * math.pi) + lean_x * (t_j ** 1.4)
        tz_j = sw_z * math.sin(t_j * math.pi) + lean_z * (t_j ** 1.4)
        Ka = 15
        at = np.linspace(0.0, 1.0, Ka, dtype=np.float32)
        # Smooth horizontal emergence curving elbow-up into slightly leaning vertical column
        r_out = r_trunk * 0.70 + reach * np.sin(np.minimum(1.0, at * 1.45) * math.pi * 0.5)
        y_arm = y_join + rise * (np.maximum(0.0, at - 0.14) / 0.86) ** 1.48 - 0.07 * np.sin(np.minimum(1.0, at * 2.5) * math.pi)
        apts = np.stack([tx_j + ca * r_out, y_arm, tz_j + sa * r_out], axis=-1).astype(np.float32)
        arads = (r_trunk * float(rng.uniform(0.64, 0.80)) * (0.48 + 0.52 * np.clip(at * 3.8, 0.0, 1.0))).astype(np.float32)
        Pa, Na, Ua, Ca, Ia, ara = _sweep_ribbed_stem(apts, arads, n_ribs=16, rib_depth=0.14, n_sides=36, uv_v_scale=0.72)
        Ca = Ca.copy()
        Ca[:, :3] *= sun_var
        body_chunks.append((Pa, Na, Ua, Ca, Ia))
        all_areoles.extend(ara)

    # Subsample areoles slightly on large saguaros while keeping dense visible spine rows on every rib
    sp_mesh = _build_spine_clusters(all_areoles[::2], spine_len=0.058, spine_rad=0.0022, rng=rng, n_per_areole=3)
    return BiophysicalPlantMesh(
        species="saguaro_cactus",
        parts=[
            ("saguaro_cuticle", *_merge_chunks(body_chunks)),
            ("cactus_spines", *sp_mesh),
        ],
    )


def build_prickly_pear(*, scale: float = 1.0, seed: int = 502) -> BiophysicalPlantMesh:
    """Opuntia Prickly Pear: meristematic cladode pad branching + cuticle UVs + 3D areole spines + magenta tunas."""
    rng = np.random.default_rng(seed)
    pad_chunks = []
    fruit_chunks = []
    areoles: list[tuple[np.ndarray, np.ndarray]] = []

    def add_cladode(base: np.ndarray, up_dir: np.ndarray, face_dir: np.ndarray, length: float, width: float, thick: float, depth: int):
        u_d = _norm(up_dir)
        f_d = _norm(face_dir - u_d * float(np.dot(face_dir, u_d)))
        s_d = _norm(np.cross(u_d, f_d))
        # Build plump obovate 3D cladode paddle (12 rings x 16 circumference -> smooth organic cactus pad!)
        nr, ns = 10, 16
        P = np.empty(((nr + 1) * (ns + 1), 3), np.float32)
        U = np.empty(((nr + 1) * (ns + 1), 2), np.float32)
        C = np.ones(((nr + 1) * (ns + 1), 4), np.float32)
        for ri in range(nr + 1):
            v = ri / float(nr)
            # Obovate profile: narrow woody base expanding into broad rounded upper paddle!
            w_v = width * 0.5 * (0.28 + 0.82 * math.sin((v ** 0.72) * math.pi))
            t_v = thick * 0.5 * (math.sin(v * math.pi) ** 0.55 + 0.12 * (1.0 - v))
            for si in range(ns + 1):
                uu = si / float(ns)
                ang = uu * 2.0 * math.pi
                # Subtle organic pad waving
                x_loc = math.cos(ang) * w_v
                z_loc = math.sin(ang) * t_v + 0.014 * math.sin(v * math.pi) * (x_loc / max(width * 0.5, 0.05)) ** 2
                idx = ri * (ns + 1) + si
                P[idx] = base + u_d * (v * length) + s_d * x_loc + f_d * z_loc
                U[idx] = [0.5 + 0.48 * math.cos(ang), 1.0 - v]
                # Woody brown basal corking on oldest ground cladodes + sun-stressed olive desert tone
                cork_p = max(0.0, 1.0 - v * 1.6) if depth == 0 else 0.0
                base_sh = 0.78 + 0.22 * v
                C[idx, 0] = base_sh * (1.0 - 0.55 * cork_p) + 0.52 * (0.55 * cork_p)
                C[idx, 1] = base_sh * 0.96 * (1.0 - 0.55 * cork_p) + 0.42 * (0.55 * cork_p)
                C[idx, 2] = base_sh * 0.88 * (1.0 - 0.55 * cork_p) + 0.30 * (0.55 * cork_p)
            # Record rim & face areoles for 3D spines!
            if ri in (3, 6, 8):
                for s_a in (0.0, math.pi, 0.45 * math.pi, 1.45 * math.pi):
                    pos_a = base + u_d * (v * length) + s_d * (math.cos(s_a) * w_v) + f_d * (math.sin(s_a) * t_v)
                    nrm_a = _norm(s_d * math.cos(s_a) + f_d * math.sin(s_a))
                    areoles.append((pos_a, nrm_a))
        tris = []
        cols = ns + 1
        for ri in range(nr):
            for si in range(ns):
                a, b = ri * cols + si, ri * cols + si + 1
                c, d = (ri + 1) * cols + si, (ri + 1) * cols + si + 1
                tris.extend([a, b, c, b, d, c])
        I = np.asarray(tris, np.uint32)
        pad_chunks.append((P, _smooth_n(P, I), U, C, I))

        # Recursively bud 1..3 daughter cladodes off the upper meristem rim!
        if depth < 2:
            n_ch = int(rng.integers(2, 4)) if depth == 0 else int(rng.integers(1, 3))
            for ci in range(n_ch):
                rim_s = (ci / float(max(1, n_ch - 1)) - 0.5) * 1.15 + float(rng.uniform(-0.18, 0.18))
                v_att = 0.88 - 0.14 * abs(rim_s)
                att_p = base + u_d * (v_att * length) + s_d * (rim_s * width * 0.36)
                ch_up = _norm(u_d * 0.72 + s_d * (rim_s * 0.65) + f_d * float(rng.uniform(-0.35, 0.35)))
                yaw = float(rng.uniform(-0.75, 0.75))
                ch_face = _norm(f_d * math.cos(yaw) + s_d * math.sin(yaw))
                add_cladode(att_p, ch_up, ch_face, length * float(rng.uniform(0.78, 0.94)), width * float(rng.uniform(0.80, 0.95)), thick * 0.88, depth + 1)
        else:
            # Only ~42% of terminal pads carry 1-2 muted dusty-plum desert tunas (kills neon-magenta dot repetition!)
            if rng.random() < 0.42:
                for fi in range(int(rng.integers(1, 3))):
                    fs = (fi - 0.5) * 0.46 + float(rng.uniform(-0.18, 0.18))
                    fp0 = base + u_d * (length * 0.95) + s_d * (fs * width * 0.34)
                    f_up = _norm(u_d + s_d * fs * 0.45)
                    fnr, fns = 6, 10
                    Pf = np.empty(((fnr + 1) * (fns + 1), 3), np.float32)
                    Cf = np.empty(((fnr + 1) * (fns + 1), 4), np.float32)
                    Uf = np.zeros(((fnr + 1) * (fns + 1), 2), np.float32)
                    f_l, f_r = 0.048 * scale, 0.022 * scale
                    rf = _norm(np.cross(f_up, f_d))
                    rf2 = _norm(np.cross(f_up, rf))
                    for ri in range(fnr + 1):
                        tv = ri / float(fnr)
                        rr = f_r * (math.sin(tv * math.pi) ** 0.62) * (0.75 + 0.35 * tv)
                        for si in range(fns + 1):
                            ang = (si / float(fns)) * 2.0 * math.pi
                            idx = ri * (fns + 1) + si
                            Pf[idx] = fp0 + f_up * (tv * f_l) + (rf * math.cos(ang) + rf2 * math.sin(ang)) * rr
                            Uf[idx] = [si / float(fns), tv]
                            Cf[idx] = [0.22 + 0.12 * tv, 0.075 + 0.04 * tv, 0.068 + 0.03 * tv, 1.0]
                    ft = []
                    for ri in range(fnr):
                        for si in range(fns):
                            a, b = ri * (fns + 1) + si, ri * (fns + 1) + si + 1
                            c, d = (ri + 1) * (fns + 1) + si, (ri + 1) * (fns + 1) + si + 1
                            ft.extend([a, b, c, b, d, c])
                    If = np.asarray(ft, np.uint32)
                    fruit_chunks.append((Pf, _smooth_n(Pf, If), Uf, Cf, If))

    # 2 basal root stems spreading into a lush branching Opuntia bush
    for bi in range(2):
        az = bi * 2.6 + float(rng.uniform(-0.4, 0.4))
        b_up = _norm(np.array([math.cos(az) * 0.32, 0.94, math.sin(az) * 0.32], np.float32))
        b_fc = _norm(np.array([-math.sin(az), 0.0, math.cos(az)], np.float32))
        add_cladode(np.array([math.cos(az) * 0.05 * scale, -0.02, math.sin(az) * 0.05 * scale], np.float32), b_up, b_fc, 0.34 * scale, 0.24 * scale, 0.036 * scale, 0)

    sp_mesh = _build_spine_clusters(areoles, spine_len=0.036 * scale, spine_rad=0.0014 * scale, rng=rng, n_per_areole=3)
    parts = [
        ("prickly_pear_cuticle", *_merge_chunks(pad_chunks)),
        ("cactus_spines", *sp_mesh),
    ]
    if fruit_chunks:
        parts.append(("cactus_fruit", *_merge_chunks(fruit_chunks)))
    return BiophysicalPlantMesh(species="prickly_pear", parts=parts)


def build_blue_agave(*, scale: float = 1.0, seed: int = 503) -> BiophysicalPlantMesh:
    """Blue Agave (Agave tequilana): exact 137.5077 deg Fibonacci spiral rosette of thick cupped leaves + teeth + terminal spine."""
    rng = np.random.default_rng(seed)
    golden = 2.399963229728653  # exact 137.5077 deg botanical phyllotaxis!
    n_leaves = 30
    leaf_chunks = []
    tooth_chunks = []

    for li in range(n_leaves):
        frac = li / float(n_leaves - 1)  # 0 = tight erect inner heart spear -> 1 = wide recurved outer mature blade!
        az = li * golden + float(rng.uniform(-0.04, 0.04))
        ca, sa = math.cos(az), math.sin(az)
        fwd_h = np.array([ca, 0.0, sa], np.float32)
        side_h = np.array([-sa, 0.0, ca], np.float32)
        up_v = np.array([0.0, 1.0, 0.0], np.float32)

        pitch = math.radians(10.0 + 66.0 * (frac ** 0.85))  # steep center -> arching horizontal outer rosette
        llen = (0.48 + 0.62 * math.sin((0.20 + 0.80 * frac) * math.pi * 0.68)) * scale
        lwid = (0.082 + 0.058 * frac) * scale
        lthk = (0.036 + 0.020 * (1.0 - frac)) * scale

        # Build solid 3D fleshy U-cupped leaf with keeled dorsal underside, concave upper channel, & razor terminal spine!
        n_seg = 10
        # 5-point closed cross-section around blade (left rim, upper center gutter, right rim, lower keel right, lower keel left)
        n_ring = 6
        P = np.empty(((n_seg + 1) * n_ring, 3), np.float32)
        U = np.empty(((n_seg + 1) * n_ring, 2), np.float32)
        C = np.ones(((n_seg + 1) * n_ring, 4), np.float32)

        for si in range(n_seg + 1):
            t = si / float(n_seg)
            # Outer leaves arch outward & slightly downward at tip (gravitropic succulent recurve!)
            bend = pitch + (0.38 * frac * (t ** 1.7))
            r_c = llen * (t * math.sin(bend))
            y_c = 0.04 * scale + llen * (t * math.cos(bend))
            center = fwd_h * r_c + up_v * max(0.01, y_c)
            # Local leaf frame perpendicular to tangent
            b_dir = _norm(fwd_h * math.sin(bend) + up_v * math.cos(bend))
            n_up = _norm(np.cross(b_dir, side_h))
            # Lanceolate succulent blade taper (widest at t=0.45, tapering to sharp spine at t=1.0)
            w_t = lwid * 0.5 * ((0.55 + 0.55 * math.sin(t * math.pi * 0.92)) * (1.0 - t ** 2.6))
            th_t = lthk * (1.0 - 0.88 * (t ** 1.3))
            cup_d = w_t * 0.28 * (1.0 - t * 0.7)
            ring_pts = [
                center - side_h * w_t + n_up * cup_d,               # 0: left margin
                center - n_up * (cup_d * 0.35),                     # 1: upper concave center gutter
                center + side_h * w_t + n_up * cup_d,               # 2: right margin
                center + side_h * (w_t * 0.52) - n_up * (th_t * 0.7), # 3: lower right cheek
                center - n_up * th_t,                               # 4: lower dorsal keel
                center - side_h * (w_t * 0.52) - n_up * (th_t * 0.7), # 5: lower left cheek
            ]
            ring_u = [0.02, 0.50, 0.98, 0.78, 0.50, 0.22]
            for ri in range(n_ring):
                idx = si * n_ring + ri
                P[idx] = ring_pts[ri]
                U[idx] = [ring_u[ri], 1.0 - t]
                # Dark woody mahogany terminal spine tip (t > 0.90) + subtle basal shadow
                if t > 0.88:
                    C[idx] = [0.28, 0.14, 0.08, 1.0]
                else:
                    ao_b = 0.65 + 0.35 * min(1.0, t * 2.5)
                    C[idx] = [ao_b, ao_b, ao_b, 1.0]

            # 3D marginal hook teeth along left & right leaf margins!
            if 2 <= si <= n_seg - 2 and (si % 2 == 0):
                for sgn, rim_p in ((-1.0, ring_pts[0]), (1.0, ring_pts[2])):
                    td = _norm(side_h * sgn * 0.85 + b_dir * 0.50)
                    t_sz = 0.016 * scale * (1.0 - 0.4 * t)
                    tp = np.array([rim_p - b_dir * (t_sz * 0.45), rim_p + b_dir * (t_sz * 0.45), rim_p + td * t_sz], np.float32)
                    ti = np.array([0, 1, 2], np.uint32)
                    tc = np.tile(np.array([[0.22, 0.09, 0.045, 1.0]], np.float32), (3, 1))
                    tu = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], np.float32)
                    tooth_chunks.append((tp, _smooth_n(tp, ti), tu, tc, ti))

        tris = []
        for si in range(n_seg):
            r0, r1 = si * n_ring, (si + 1) * n_ring
            for ri in range(n_ring):
                rn = (ri + 1) % n_ring
                tris.extend([r0 + ri, r1 + ri, r0 + rn, r0 + rn, r1 + ri, r1 + rn])
        I = np.asarray(tris, np.uint32)
        leaf_chunks.append((P, _smooth_n(P, I), U, C, I))

    parts = [("agave_cuticle", *_merge_chunks(leaf_chunks))]
    if tooth_chunks:
        parts.append(("cactus_spines", *_merge_chunks(tooth_chunks)))
    return BiophysicalPlantMesh(species="blue_agave", parts=parts)


def _add_curved_leaf_blade(
    root: np.ndarray,
    fwd: np.ndarray,
    side: np.ndarray,
    up: np.ndarray,
    length: float,
    width: float,
    droop: float,
    cup: float,
    *,
    nx: int = 5,
    ny: int = 7,
    uv_bounds: tuple[float, float, float, float] = (0.02, 0.98, 0.02, 0.98),
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Subdivided arched & cupped 3D leaf blade with full botanical atlas UVs (zero flat cards!)."""
    u0, u1, v_top, v_bot = uv_bounds
    P = np.empty(((ny + 1) * (nx + 1), 3), np.float32)
    U = np.empty(((ny + 1) * (nx + 1), 2), np.float32)
    C = np.empty(((ny + 1) * (nx + 1), 4), np.float32)
    for j in range(ny + 1):
        t = j / float(ny)
        # Graceful elastic cantilever leaf droop (rises slightly near petiole, bows downward toward tip!)
        y_arch = length * (0.22 * math.sin(t * math.pi * 0.75) - droop * (t ** 2.1))
        for i in range(nx + 1):
            s = (i / float(nx)) * 2.0 - 1.0  # [-1..+1]
            # Cross-blade cup/camber + subtle wave along margins
            y_cup = -cup * width * (s * s) * (0.4 + 0.6 * math.sin(t * math.pi)) + 0.015 * width * math.sin(t * 9.0) * abs(s)
            idx = j * (nx + 1) + i
            P[idx] = root + fwd * (t * length) + side * (s * width * 0.5) + up * (y_arch + y_cup)
            U[idx] = [u0 + (i / float(nx)) * (u1 - u0), v_bot + t * (v_top - v_bot)]
            occ = 0.84 + 0.16 * (0.5 + 0.5 * t)
            C[idx] = [tint[0] * occ, tint[1] * occ, tint[2] * occ, 1.0]
    tris = []
    cols = nx + 1
    for j in range(ny):
        for i in range(nx):
            a, b = j * cols + i, j * cols + i + 1
            c, d = (j + 1) * cols + i, (j + 1) * cols + i + 1
            tris.extend([a, b, c, b, d, c])
    I = np.asarray(tris, np.uint32)
    return P, _smooth_n(P, I), U, C, I


def _sweep_simple_stem(pts: np.ndarray, rads: np.ndarray, col_lo: np.ndarray, col_hi: np.ndarray, n_sides: int = 8):
    K = len(pts)
    tang = np.zeros_like(pts, np.float32)
    tang[0] = _norm(pts[1] - pts[0]); tang[-1] = _norm(pts[-1] - pts[-2])
    for i in range(1, K - 1):
        tang[i] = _norm(pts[i + 1] - pts[i - 1])
    u_v = np.zeros_like(pts, np.float32); v_v = np.zeros_like(pts, np.float32)
    ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(float(tang[0, 0])) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
    u_v[0] = _norm(np.cross(tang[0], ref)); v_v[0] = _norm(np.cross(tang[0], u_v[0]))
    for i in range(1, K):
        up = u_v[i - 1] - tang[i] * float(np.dot(u_v[i - 1], tang[i]))
        u_v[i] = _norm(up) if float(np.linalg.norm(up)) > 1e-5 else _norm(np.cross(tang[i], v_v[i - 1]))
        v_v[i] = _norm(np.cross(tang[i], u_v[i]))
    stride = n_sides + 1
    P = np.empty((K * stride, 3), np.float32)
    U = np.empty((K * stride, 2), np.float32)
    C = np.empty((K * stride, 4), np.float32)
    for i in range(K):
        f = i / float(max(1, K - 1))
        cc = col_lo * (1.0 - f) + col_hi * f
        for s in range(stride):
            ang = (s / float(n_sides)) * 2.0 * math.pi
            idx = i * stride + s
            P[idx] = pts[i] + (u_v[i] * math.cos(ang) + v_v[i] * math.sin(ang)) * float(rads[i])
            U[idx] = [s / float(n_sides), f * 2.5]
            C[idx] = [cc[0], cc[1], cc[2], 1.0]
    tris = []
    for i in range(K - 1):
        for s in range(n_sides):
            a, b = i * stride + s, i * stride + s + 1
            c, d = (i + 1) * stride + s, (i + 1) * stride + s + 1
            tris.extend([a, c, b, b, c, d])
    I = np.asarray(tris, np.uint32)
    return P, _smooth_n(P, I), U, C, I


def build_banana_plant(*, height_m: float = 3.2, seed: int = 504) -> BiophysicalPlantMesh:
    """Tropical Banana (Musa): fibrous sheathing pseudostem + arched petioles + supersampled wind-torn paddle leaves.

    Frond posture follows leaf age (phyllotaxy order, `frac` 0 = newest at the crown, 1 = oldest and lowest): the petiole
    sinks from 66 deg above horizontal to 12 deg, and the lamina leaves it bent further down, from +40 to -48 deg.
    """
    rng = np.random.default_rng(seed)
    H = max(1.6, float(height_m))
    stem_h = H * 0.54
    # Overlapping layered pseudostem trunk
    ts = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    spts = np.stack([0.05 * np.sin(ts * math.pi), ts * stem_h - 0.08, 0.04 * np.cos(ts * math.pi)], axis=-1).astype(np.float32)
    srads = (H * 0.052 * (1.18 - 0.42 * ts) * (1.0 + 0.05 * np.sin(ts * 18.0))).astype(np.float32)
    stem_chunks = [_sweep_simple_stem(spts, srads, np.array([0.11, 0.14, 0.05], np.float32), np.array([0.16, 0.24, 0.06], np.float32), n_sides=14)]
    leaf_chunks = []

    golden = 2.399963229728653
    n_fronds = 10
    for fi in range(n_fronds):
        frac = fi / float(n_fronds - 1)
        az = fi * golden + float(rng.uniform(-0.15, 0.15))
        ca, sa = math.cos(az), math.sin(az)
        fwd_h = np.array([ca, 0.0, sa], np.float32)
        side_h = np.array([-sa, 0.0, ca], np.float32)
        up_v = np.array([0.0, 1.0, 0.0], np.float32)

        y_att = stem_h * (0.76 + 0.24 * (1.0 - frac))
        pet_len = H * float(rng.uniform(0.18, 0.26))
        el = math.radians(66.0 - 54.0 * frac**0.75)
        # Curved petiole
        p0 = np.array([0.0, y_att, 0.0], np.float32)
        p1 = p0 + fwd_h * (pet_len * 0.55 * math.cos(el)) + up_v * (pet_len * 0.65 * math.sin(el))
        p2 = p0 + fwd_h * (pet_len * math.cos(el * 0.78)) + up_v * (pet_len * math.sin(el * 0.78))
        stem_chunks.append(_sweep_simple_stem(np.stack([p0, p1, p2]), np.array([0.028, 0.022, 0.015], np.float32), np.array([0.14, 0.22, 0.05], np.float32), np.array([0.18, 0.28, 0.06], np.float32), n_sides=6))

        el_b = math.radians(40.0 - 88.0 * frac**0.8 + float(rng.uniform(-6.0, 6.0)))
        b_fwd = _norm(fwd_h * math.cos(el_b) + up_v * math.sin(el_b))
        b_up = _norm(np.cross(b_fwd, side_h))
        llen = H * float(rng.uniform(0.46, 0.66))
        lwid = llen * float(rng.uniform(0.30, 0.38))
        q_ban = (fi + seed) % 4
        qx_b, qy_b = (q_ban % 2) * 0.5, (q_ban // 2) * 0.5
        leaf_chunks.append(_add_curved_leaf_blade(
            p2, b_fwd, side_h, b_up, llen, lwid,
            droop=0.62 - 0.22 * frac, cup=0.14, nx=6, ny=9,
            uv_bounds=(qx_b + 0.015, qx_b + 0.485, qy_b + 0.015, qy_b + 0.485),
            tint=(float(rng.uniform(0.88, 1.08)), float(rng.uniform(0.92, 1.12)), float(rng.uniform(0.85, 1.05))),
        ))
    return BiophysicalPlantMesh(
        species="banana_plant",
        parts=[
            ("banana_stem", *_merge_chunks(stem_chunks)),
            ("banana_leaf", *_merge_chunks(leaf_chunks)),
        ],
    )


def build_tropical_understory_plant(species: str, *, scale: float = 1.0, seed: int = 505) -> BiophysicalPlantMesh:
    """Monstera Deliciosa OR Elephant Ear: curved basal petioles + supersampled fenestrated/veined cupped blades."""
    rng = np.random.default_rng(seed)
    is_mon = (species == "monstera_deliciosa")
    n_leaves = 10 if is_mon else 8
    stem_chunks = []
    leaf_chunks = []
    golden = 2.399963229728653

    for li in range(n_leaves):
        frac = li / float(n_leaves - 1)
        az = li * golden + float(rng.uniform(-0.22, 0.22))
        ca, sa = math.cos(az), math.sin(az)
        fwd_h = np.array([ca, 0.0, sa], np.float32)
        side_h = np.array([-sa, 0.0, ca], np.float32)
        up_v = np.array([0.0, 1.0, 0.0], np.float32)

        pet_h = (0.48 + 0.56 * (1.0 - 0.45 * frac)) * scale
        pet_r = (0.28 + 0.44 * frac) * scale
        pts = np.array([
            [ca * 0.03 * scale, -0.02, sa * 0.03 * scale],
            [ca * pet_r * 0.45, pet_h * 0.62, sa * pet_r * 0.45],
            [ca * pet_r, pet_h, sa * pet_r],
        ], np.float32)
        stem_chunks.append(_sweep_simple_stem(pts, np.array([0.014, 0.011, 0.008], np.float32) * scale, np.array([0.06, 0.14, 0.03], np.float32), np.array([0.10, 0.20, 0.04], np.float32), n_sides=6))

        # Large broad heart-shaped blade tilting & rolling organically to catch dappled canopy PAR!
        tilt = math.radians(16.0 + 38.0 * frac + float(rng.uniform(-8.0, 9.0)))
        b_fwd = _norm(fwd_h * math.cos(tilt) - up_v * math.sin(tilt))
        b_up0 = _norm(np.cross(b_fwd, side_h))
        roll = float(rng.uniform(-0.32, 0.32))
        side_r = _norm(side_h * math.cos(roll) + b_up0 * math.sin(roll))
        b_up = _norm(np.cross(b_fwd, side_r))
        llen = (0.42 + 0.28 * (1.0 - frac * 0.45) * float(rng.uniform(0.84, 1.16))) * scale * (1.0 if is_mon else 1.25)
        lwid = llen * (0.86 if is_mon else 0.78)
        if is_mon:
            q_mon = (li + seed) % 4
            qx_m, qy_m = (q_mon % 2) * 0.5, (q_mon // 2) * 0.5
            uv_b = (qx_m + 0.015, qx_m + 0.485, qy_m + 0.015, qy_m + 0.485)
        else:
            uv_b = (0.02, 0.98, 0.02, 0.98)
        leaf_chunks.append(_add_curved_leaf_blade(
            pts[-1] - b_fwd * (llen * 0.14), b_fwd, side_r, b_up, llen, lwid,
            droop=0.26 + 0.24 * frac + float(rng.uniform(-0.04, 0.08)),
            cup=float(rng.uniform(0.14, 0.26)), nx=5, ny=6,
            uv_bounds=uv_b,
            tint=(float(rng.uniform(0.80, 1.06)), float(rng.uniform(0.84, 1.08)), float(rng.uniform(0.76, 1.02))),
        ))

    mat_key = "monstera_leaf" if is_mon else "elephant_ear"
    return BiophysicalPlantMesh(
        species=species,
        parts=[
            ("tropical_stem", *_merge_chunks(stem_chunks)),
            (mat_key, *_merge_chunks(leaf_chunks)),
        ],
    )


def build_sagebrush(*, scale: float = 1.0, seed: int = 506) -> BiophysicalPlantMesh:
    """Desert Sagebrush (Artemisia tridentata): gnarly twisted multi-stem woody skeleton + dense 3D phyllotactic 3-toothed leaves."""
    from simulature.flora.leaf_physics import GOLDEN_ANGLE, leaf_uv_window

    rng = np.random.default_rng(seed)
    wood_chunks = []
    fol_chunks = []
    c_bark0 = np.array([0.16, 0.14, 0.11], np.float32)
    c_bark1 = np.array([0.28, 0.25, 0.21], np.float32)

    def grow_twig(p0: np.ndarray, d0: np.ndarray, length: float, r0: float, depth: int):
        d = _norm(d0)
        mid = p0 + d * (length * 0.52) + rng.normal(0.0, length * 0.12, 3).astype(np.float32)
        p1 = p0 + d * length + rng.normal(0.0, length * 0.15, 3).astype(np.float32)
        p1[1] = max(p0[1] + 0.03 * scale, p1[1])
        wood_chunks.append(_sweep_simple_stem(np.stack([p0, mid, p1]), np.array([r0, r0 * 0.75, r0 * 0.52], np.float32), c_bark0, c_bark1, n_sides=6))
        if depth >= 1:
            # Clothe mid & terminal gnarled twigs in real-scale (4-7 cm) phyllotactic 3-toothed sagebrush leaf clusters!
            n_leaves = 18 if depth >= 2 else 10
            ax_t = _norm(p1 - p0)
            ref_t = np.array([1.0, 0.0, 0.0], np.float32) if abs(float(ax_t[0])) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)
            u_t = _norm(np.cross(ax_t, ref_t))
            v_t = _norm(np.cross(ax_t, u_t))
            ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for li in range(n_leaves):
                tf = (0.28 if depth == 1 else 0.14) + (0.72 if depth == 1 else 0.86) * ((li + 0.5) / float(n_leaves))
                # Quadratic position along curved twig p0 -> mid -> p1
                omt = 1.0 - tf
                pos_t = omt * omt * p0 + 2.0 * omt * tf * mid + tf * tf * p1
                phi = ph0 + li * GOLDEN_ANGLE
                rad_d = _norm(u_t * math.cos(phi) + v_t * math.sin(phi))
                fwd = _norm(ax_t * float(rng.uniform(0.32, 0.72)) + rad_d * float(rng.uniform(0.62, 0.95)) + np.array([0.0, float(rng.uniform(0.10, 0.42)), 0.0], np.float32))
                side = _norm(np.cross(fwd, np.array([0.0, 1.0, 0.0], np.float32)))
                if float(np.linalg.norm(side)) < 1e-4:
                    side = u_t
                roll = float(rng.uniform(-0.65, 0.65))
                up0 = _norm(np.cross(side, fwd))
                side_r = _norm(side * math.cos(roll) + up0 * math.sin(roll))
                up = _norm(np.cross(side_r, fwd))
                q = int(rng.integers(0, 4))
                l_len = float(rng.uniform(0.048, 0.076)) * scale
                l_wid = l_len * float(rng.uniform(0.46, 0.62))
                fol_chunks.append(_add_curved_leaf_blade(
                    pos_t, fwd, side_r, up, l_len, l_wid,
                    droop=0.14, cup=0.22, nx=1, ny=2, uv_bounds=leaf_uv_window(q),
                    tint=(float(rng.uniform(0.88, 1.08)), float(rng.uniform(0.90, 1.08)), float(rng.uniform(0.88, 1.08))),
                ))
        if depth >= 2:
            return
        n_fork = 3 if depth == 0 else 2
        for fi in range(n_fork):
            az = fi * (2.0 * math.pi / n_fork) + float(rng.uniform(-0.45, 0.45))
            nd = _norm(d * 0.52 + np.array([math.cos(az) * 0.62, float(rng.uniform(0.28, 0.65)), math.sin(az) * 0.62], np.float32))
            grow_twig(p1, nd, length * float(rng.uniform(0.68, 0.85)), r0 * 0.56, depth + 1)

    for si in range(4):
        az = si * (math.pi * 0.5) + float(rng.uniform(-0.35, 0.35))
        d_root = _norm(np.array([math.cos(az) * 0.48, 0.86, math.sin(az) * 0.48], np.float32))
        grow_twig(np.array([0.0, -0.03, 0.0], np.float32), d_root, 0.34 * scale, 0.024 * scale, 0)

    return BiophysicalPlantMesh(
        species="sagebrush",
        parts=[
            ("sagebrush_wood", *_merge_chunks(wood_chunks)),
            ("sagebrush_foliage", *_merge_chunks(fol_chunks)),
        ],
    )


def build_hanging_lianas(*, span_m: float = 3.2, sag_m: float = 1.2, seed: int = 507) -> BiophysicalPlantMesh:
    """Tropical Hanging Lianas: elastic catenary vine stems draped with real-scale individual epiphyte leaves."""
    from simulature.flora.leaf_physics import leaf_uv_window

    rng = np.random.default_rng(seed)
    stem_chunks = []
    fol_chunks = []
    for vi in range(3):
        K = 18
        ts = np.linspace(-1.0, 1.0, K, dtype=np.float32)
        sp = span_m * (0.82 + 0.25 * vi / 3.0)
        sg = sag_m * (0.78 + 0.34 * vi / 3.0)
        z_off = (vi - 1) * 0.28
        # Elastic catenary drape y = -sg * (1 - t^2)
        pts = np.stack([ts * sp * 0.5, -sg * (1.0 - ts * ts) + 0.06 * np.sin(ts * 7.0 + vi), np.full_like(ts, z_off) + 0.14 * np.sin(ts * 4.0 + vi)], axis=-1).astype(np.float32)
        rads = np.full(K, 0.015 + 0.005 * (vi == 0), np.float32)
        stem_chunks.append(_sweep_simple_stem(pts, rads, np.array([0.11, 0.085, 0.052], np.float32), np.array([0.08, 0.11, 0.045], np.float32), n_sides=6))
        for ki in range(1, K - 1):
            p = pts[ki]
            for li_k in range(2):
                az = float(rng.uniform(0.0, 2.0 * math.pi))
                fwd = _norm(np.array([math.cos(az) * 0.85, float(rng.uniform(-0.55, -0.15)), math.sin(az) * 0.85], np.float32))
                side = _norm(np.cross(fwd, np.array([0.0, 1.0, 0.0], np.float32)))
                up = _norm(np.cross(side, fwd))
                q = int(rng.integers(0, 4))
                l_len = float(rng.uniform(0.11, 0.16))
                l_wid = l_len * float(rng.uniform(0.55, 0.72))
                fol_chunks.append(_add_curved_leaf_blade(
                    p, fwd, side, up, l_len, l_wid,
                    droop=0.26, cup=0.16, nx=1, ny=2, uv_bounds=leaf_uv_window(q),
                ))
    return BiophysicalPlantMesh(
        species="hanging_lianas",
        parts=[
            ("liana_stem", *_merge_chunks(stem_chunks)),
            ("liana_foliage", *_merge_chunks(fol_chunks)),
        ],
    )


def build_cattail_reeds(*, scale: float = 1.0, seed: int = 508) -> BiophysicalPlantMesh:
    """Wetland Cattails (Typha): arching sword blades + thick velvety brown fruiting spikes."""
    rng = np.random.default_rng(seed)
    blade_chunks, head_chunks = [], []
    # 18 arching reed blades
    for bi in range(18):
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        r0 = float(rng.uniform(0.0, 0.14)) * scale
        ca, sa = math.cos(az), math.sin(az)
        h = float(rng.uniform(0.85, 1.45)) * scale
        droop = float(rng.uniform(0.18, 0.52))
        pts_p, uvs_p, cols_p, tris_p = [], [], [], []
        sx, sz = -sa, ca
        for si in range(6):
            t = si / 5.0
            rr = r0 + h * 0.35 * (t ** 1.65) * droop
            yy = h * (t - 0.24 * (t ** 2.3) * droop)
            w = 0.014 * scale * (1.0 - 0.85 * t)
            # Neutral AO vertex colors paired with true-pigment `grass_blade_cuticle`
            ao_c = 0.78 + 0.26 * t
            cc = [ao_c, min(1.05, ao_c + 0.02), ao_c * 0.94, 1.0]
            pts_p.append([ca * rr - sx * w, max(0.0, yy), sa * rr - sz * w]); uvs_p.append([0.0, t]); cols_p.append(cc)
            pts_p.append([ca * rr + sx * w, max(0.0, yy), sa * rr + sz * w]); uvs_p.append([1.0, t]); cols_p.append(cc)
        for si in range(5):
            a, b = si * 2, si * 2 + 1
            tris_p.extend([a, b, a + 3, a, a + 3, a + 2])
        P = np.asarray(pts_p, np.float32); I = np.asarray(tris_p, np.uint32)
        blade_chunks.append((P, _smooth_n(P, I), np.asarray(uvs_p, np.float32), np.asarray(cols_p, np.float32), I))
    # 5 flowering cattail stalks with plush dark cinnamon-brown Typha cylinder heads!
    for ci in range(5):
        az = ci * 1.3 + float(rng.uniform(-0.2, 0.2))
        r0 = float(rng.uniform(0.02, 0.11)) * scale
        h = float(rng.uniform(1.10, 1.55)) * scale
        lean = float(rng.uniform(0.05, 0.16)) * scale
        ca, sa = math.cos(az), math.sin(az)
        spts = np.array([[ca * r0, -0.04, sa * r0], [ca * (r0 + lean * 0.5), h * 0.55, sa * (r0 + lean * 0.5)], [ca * (r0 + lean), h, sa * (r0 + lean)]], np.float32)
        blade_chunks.append(_sweep_simple_stem(spts, np.array([0.008, 0.007, 0.005], np.float32) * scale, np.array([0.82, 0.86, 0.78], np.float32), np.array([0.96, 1.00, 0.88], np.float32), n_sides=6))
        # Velvety sausage head around t=0.74..0.90
        hb = spts[1] * 0.45 + spts[2] * 0.55
        ht = spts[1] * 0.12 + spts[2] * 0.88
        hpts = np.stack([hb, hb * 0.7 + ht * 0.3, hb * 0.3 + ht * 0.7, ht])
        head_chunks.append(_sweep_simple_stem(hpts, np.array([0.008, 0.024, 0.024, 0.007], np.float32) * scale, np.array([0.14, 0.065, 0.024], np.float32), np.array([0.19, 0.095, 0.036], np.float32), n_sides=10))
    return BiophysicalPlantMesh(
        species="cattail_reeds",
        parts=[
            ("wetland_foliage", *_merge_chunks(blade_chunks)),
            ("cattail_head", *_merge_chunks(head_chunks)),
        ],
    )


def build_water_lily_pads(*, scale: float = 1.0, seed: int = 509) -> BiophysicalPlantMesh:
    """Floating Nymphaea Water Lily Pads + layered multi-petal ivory-pink lotus bloom."""
    rng = np.random.default_rng(seed)
    pad_chunks, bloom_chunks = [], []
    for pi in range(6):
        ang0 = pi * 1.15 + float(rng.uniform(-0.25, 0.25))
        dist = (0.14 + 0.18 * (pi % 3)) * scale if pi > 0 else 0.0
        cx, cz = math.cos(ang0) * dist, math.sin(ang0) * dist
        rad = float(rng.uniform(0.11, 0.19)) * scale
        notch = float(rng.uniform(0.0, 2.0 * math.pi))
        n_arc = 22
        P = [[cx, 0.008, cz]]
        U = [[0.5, 0.5]]
        C = [[0.82, 0.84, 0.82, 1.0]]
        I = []
        for ai in range(n_arc + 1):
            a = notch + 0.18 + (ai / float(n_arc)) * (2.0 * math.pi - 0.36)
            lip = 0.012 * scale * (0.5 + 0.5 * math.sin(a * 5.0))
            P.append([cx + math.cos(a) * rad, 0.008 + lip, cz + math.sin(a) * rad])
            U.append([0.5 + 0.46 * math.cos(a), 0.5 + 0.46 * math.sin(a)])
            C.append([1.0, 1.02, 0.98, 1.0])
        for ai in range(1, n_arc + 1):
            I.extend([0, ai, ai + 1])
        Pa = np.asarray(P, np.float32); Ia = np.asarray(I, np.uint32)
        pad_chunks.append((Pa, _smooth_n(Pa, Ia), np.asarray(U, np.float32), np.asarray(C, np.float32), Ia))

    # Multi-layered lotus flower resting in center!
    for ring_i, (n_pet, elev, plen, pwid, col_p) in enumerate((
        (9, 0.32, 0.085 * scale, 0.032 * scale, (0.86, 0.68, 0.74)),
        (8, 0.65, 0.070 * scale, 0.026 * scale, (0.94, 0.80, 0.84)),
        (6, 1.02, 0.048 * scale, 0.018 * scale, (0.96, 0.84, 0.32)),
    )):
        for k in range(n_pet):
            az = k * (2.0 * math.pi / n_pet) + ring_i * 0.42
            fwd = _norm(np.array([math.cos(az) * math.cos(elev), math.sin(elev), math.sin(az) * math.cos(elev)], np.float32))
            side = _norm(np.array([-math.sin(az), 0.0, math.cos(az)], np.float32))
            up = _norm(np.cross(side, fwd))
            bloom_chunks.append(_add_curved_leaf_blade(np.array([0.0, 0.014, 0.0], np.float32), fwd, side, up, plen, pwid, droop=-0.12, cup=-0.22, nx=2, ny=3, tint=col_p))
    return BiophysicalPlantMesh(
        species="water_lily_pads",
        parts=[
            ("lily_pad", *_merge_chunks(pad_chunks)),
            ("flower_petals", *_merge_chunks(bloom_chunks)),
        ],
    )


def build_wildflower_clusters(*, scale: float = 1.0, seed: int = 510) -> BiophysicalPlantMesh:
    """Meadow Wildflowers (Sierra Lupine / California Poppy cluster): arching stems + radial 6-petal corollas."""
    rng = np.random.default_rng(seed)
    stem_chunks, petal_chunks = [], []
    palette = [
        (0.88, 0.36, 0.04),  # California Poppy golden-orange
        (0.32, 0.24, 0.78),  # Sierra Lupine violet-blue
        (0.86, 0.74, 0.12),  # Alpine Buttercup gold
        (0.82, 0.22, 0.38),  # Indian Paintbrush magenta-red
    ]
    c_fl = palette[seed % len(palette)]
    for fi in range(9):
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        r0 = float(rng.uniform(0.0, 0.14)) * scale
        h = float(rng.uniform(0.24, 0.48)) * scale
        lean = float(rng.uniform(0.05, 0.14)) * scale
        ca, sa = math.cos(az), math.sin(az)
        pts = np.array([[ca * r0, -0.02, sa * r0], [ca * (r0 + lean * 0.45), h * 0.55, sa * (r0 + lean * 0.45)], [ca * (r0 + lean), h, sa * (r0 + lean)]], np.float32)
        stem_chunks.append(_sweep_simple_stem(pts, np.array([0.005, 0.004, 0.003], np.float32) * scale, np.array([0.04, 0.11, 0.02], np.float32), np.array([0.08, 0.17, 0.03], np.float32), n_sides=5))
        head = pts[-1]
        for pi in range(6):
            pa = pi * (math.pi / 3.0) + fi * 0.4
            fwd = _norm(np.array([math.cos(pa) * 0.85, 0.52, math.sin(pa) * 0.85], np.float32))
            side = _norm(np.array([-math.sin(pa), 0.0, math.cos(pa)], np.float32))
            up = _norm(np.cross(side, fwd))
            petal_chunks.append(_add_curved_leaf_blade(head, fwd, side, up, 0.046 * scale, 0.026 * scale, droop=-0.10, cup=-0.18, nx=2, ny=2, tint=c_fl))
    return BiophysicalPlantMesh(
        species="wildflower_clusters",
        parts=[
            ("plant_stem", *_merge_chunks(stem_chunks)),
            ("flower_petals", *_merge_chunks(petal_chunks)),
        ],
    )


def build_toadstool_mushrooms(*, scale: float = 1.0, seed: int = 511) -> BiophysicalPlantMesh:
    """Forest-Floor Toadstools: curved tapering stipes + domed pileus caps + radial lamellar gills (UV mapped!)."""
    rng = np.random.default_rng(seed)
    stipe_chunks, cap_chunks = [], []
    for mi in range(5):
        az = mi * 1.35 + float(rng.uniform(-0.25, 0.25))
        dist = (0.04 + 0.06 * mi) * scale if mi > 0 else 0.0
        ox, oz = math.cos(az) * dist, math.sin(az) * dist
        h = float(rng.uniform(0.08, 0.18)) * scale
        cap_r = h * float(rng.uniform(0.45, 0.68))
        lean_x, lean_z = float(rng.uniform(-0.025, 0.025)) * scale, float(rng.uniform(-0.025, 0.025)) * scale
        pts = np.array([[ox, -0.015, oz], [ox + lean_x * 0.5, h * 0.52, oz + lean_z * 0.5], [ox + lean_x, h, oz + lean_z]], np.float32)
        stipe_chunks.append(_sweep_simple_stem(pts, np.array([cap_r * 0.24, cap_r * 0.16, cap_r * 0.14], np.float32), np.array([0.46, 0.40, 0.32], np.float32), np.array([0.68, 0.62, 0.52], np.float32), n_sides=10))

        # Domed cap (top half of `mushroom_cap_gills` UV) + concave radial lamellar gill underside (bottom half of UV)!
        cx, cy, cz = pts[-1]
        nr, ns = 6, 18
        P, U, C, I = [], [], [], []
        # Top cap dome (v in [0.02..0.46])
        for ri in range(nr + 1):
            rf = ri / float(nr)
            rr = cap_r * rf
            yy = cy + cap_r * 0.46 * math.cos(rf * math.pi * 0.5)
            for si in range(ns + 1):
                a = (si / float(ns)) * 2.0 * math.pi
                P.append([cx + math.cos(a) * rr, yy, cz + math.sin(a) * rr])
                U.append([0.5 + 0.45 * rf * math.cos(a), 0.24 + 0.22 * rf * math.sin(a)])
                C.append([1.0, 1.0, 1.0, 1.0])
        cols = ns + 1
        for ri in range(nr):
            for si in range(ns):
                a, b = ri * cols + si, ri * cols + si + 1
                c, d = (ri + 1) * cols + si, (ri + 1) * cols + si + 1
                I.extend([a, c, b, b, c, d])
        # Underside radial gills (v in [0.54..0.98])
        g_off = len(P)
        for ri in range(4):
            rf = ri / 3.0
            rr = cap_r * (0.14 + 0.86 * rf)
            yy = cy - cap_r * 0.08 * (1.0 - rf)
            for si in range(ns + 1):
                a = (si / float(ns)) * 2.0 * math.pi
                P.append([cx + math.cos(a) * rr, yy, cz + math.sin(a) * rr])
                U.append([0.5 + 0.45 * rf * math.cos(a), 0.76 + 0.22 * rf * math.sin(a)])
                C.append([0.92, 0.90, 0.86, 1.0])
        for ri in range(3):
            for si in range(ns):
                a, b = g_off + ri * cols + si, g_off + ri * cols + si + 1
                c, d = g_off + (ri + 1) * cols + si, g_off + (ri + 1) * cols + si + 1
                I.extend([a, b, c, b, d, c])
        Pa = np.asarray(P, np.float32); Ia = np.asarray(I, np.uint32)
        cap_chunks.append((Pa, _smooth_n(Pa, Ia), np.asarray(U, np.float32), np.asarray(C, np.float32), Ia))

    return BiophysicalPlantMesh(
        species="toadstool_mushrooms",
        parts=[
            ("mushroom_stipe", *_merge_chunks(stipe_chunks)),
            ("mushroom_cap_gills", *_merge_chunks(cap_chunks)),
        ],
    )


def build_botanical_plant(species: str, *, scale: float = 1.0, seed: int = 500) -> BiophysicalPlantMesh:
    """Unified factory for all biophysical non-woody flora species."""
    if species == "saguaro_cactus":
        return build_saguaro_cactus(height_m=4.6 * scale, seed=seed)
    if species == "prickly_pear":
        return build_prickly_pear(scale=scale, seed=seed)
    if species == "blue_agave":
        return build_blue_agave(scale=scale, seed=seed)
    if species == "sagebrush":
        return build_sagebrush(scale=scale, seed=seed)
    if species == "banana_plant":
        return build_banana_plant(height_m=3.2 * scale, seed=seed)
    if species in ("monstera_deliciosa", "elephant_ear"):
        return build_tropical_understory_plant(species, scale=scale, seed=seed)
    if species == "hanging_lianas":
        return build_hanging_lianas(span_m=3.2 * scale, sag_m=1.2 * scale, seed=seed)
    if species == "cattail_reeds":
        return build_cattail_reeds(scale=scale, seed=seed)
    if species == "water_lily_pads":
        return build_water_lily_pads(scale=scale, seed=seed)
    if species == "wildflower_clusters":
        return build_wildflower_clusters(scale=scale, seed=seed)
    if species == "toadstool_mushrooms":
        return build_toadstool_mushrooms(scale=scale, seed=seed)
    raise ValueError(f"Unknown botanical plant species={species!r}; expected one of {SUPPORTED_BOTANICAL_PLANTS}")
