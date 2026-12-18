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


def _sample_crown_attractors(
    species: str,
    H: float,
    crown_start: float,
    crown_rad: float,
    n_attr: int,
    origin: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample 3D light-competition bud attractors inside species-authentic botanical crown envelopes."""
    pts = []
    y0 = H * crown_start
    y1 = H * 1.02
    tries = 0
    while len(pts) < n_attr and tries < n_attr * 20:
        tries += 1
        u = float(rng.uniform(0.0, 1.0))  # normalized height inside crown [0..1]
        y = y0 + u * (y1 - y0)
        if species == "ponderosa_pine":
            # Tall open irregular tiered pine crown: broader mid-upper dome, open below!
            r_env = crown_rad * (0.25 + 0.85 * math.sin(min(1.0, (1.0 - u) ** 0.65) * math.pi * 0.78))
            # Subtle irregular tiered branch whorls (characteristic mature Sierra Ponderosa!)
            tier_mod = 0.78 + 0.28 * math.sin(u * math.pi * 7.0)
            r_max = r_env * tier_mod
        elif species == "incense_cedar":
            # Lush tapering conical spire extending low on trunk
            r_max = crown_rad * ((1.0 - 0.86 * u) ** 0.75) * (0.85 + 0.25 * math.sin(u * math.pi * 5.0))
        elif species == "black_oak":
            # Wide gnarled spreading deciduous dome (wider than tall crown!)
            r_max = crown_rad * math.sqrt(max(0.05, 1.0 - ((u - 0.45) / 0.62) ** 2))
        else:  # white_alder
            # Slender airy ascending riparian oval crown
            r_max = crown_rad * (0.35 + 0.72 * math.sin(max(0.04, u) * math.pi * 0.92))

        rad = r_max * math.sqrt(float(rng.uniform(0.06, 1.0)))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        # Slight sun-seeking lateral asymmetry (real trees compete for light!)
        pts.append(origin + np.array([rad * math.cos(az), y, rad * math.sin(az)], dtype=np.float32))
    return np.asarray(pts, dtype=np.float32)


def build_species_tree(
    species: str,
    *,
    height_m: float = 8.5,
    dbh_m: float = 0.42,
    seed: int = 101,
    crown_density: float = 1.0,
    origin_yup: tuple[float, float, float] = (0.0, 0.0, 0.0),
    wind_vector_yup: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SpeciesTreeMesh:
    """Build a self-organizing 3D Sierra tree via Palubicki-Runions Space Colonization + Borchert-Honda Pipe Model."""
    if species not in SUPPORTED_TREE_SPECIES:
        raise ValueError(f"Unknown tree species={species!r}; expected one of {SUPPORTED_TREE_SPECIES}")

    rng = np.random.default_rng(seed)
    ox, oy, oz = map(float, origin_yup)
    origin = np.array([ox, oy, oz], dtype=np.float32)
    r_base = max(0.06, float(dbh_m) * 0.5)
    H = max(2.5, float(height_m))
    dens = float(np.clip(crown_density, 0.5, 1.8))

    # Species-specific architectural & phototropic parameters
    if species == "ponderosa_pine":
        crown_start = 0.36
        trunk_top_frac = 0.93
        n_protos = 6
        crown_rad = H * 0.32
        n_attr = int(round(260 * dens))
        step_len = H * 0.048
        d_inf = H * 0.24
        d_kill = H * 0.078
        photo_up = 0.14
        droop_w = -0.10
        flute_amp = 0.11
        bough_scale_base = 1.38 * (H / 8.5) ** 0.52
        trunk_crook = 0.14
    elif species == "incense_cedar":
        crown_start = 0.20
        trunk_top_frac = 0.95
        n_protos = 3
        crown_rad = H * 0.29
        n_attr = int(round(240 * dens))
        step_len = H * 0.048
        d_inf = H * 0.22
        d_kill = H * 0.078
        photo_up = 0.05
        droop_w = -0.20
        flute_amp = 0.18
        bough_scale_base = 1.15 * (H / 8.5) ** 0.52
        trunk_crook = 0.09
    elif species == "black_oak":
        crown_start = 0.30
        trunk_top_frac = 0.44  # decurrent deciduous trunk splits into wide gnarled scaffold limbs!
        n_protos = 3
        crown_rad = H * 0.46
        n_attr = int(round(285 * dens))
        step_len = H * 0.050
        d_inf = H * 0.34
        d_kill = H * 0.088
        photo_up = 0.24
        droop_w = 0.02
        flute_amp = 0.13
        bough_scale_base = 1.12 * (H / 7.5) ** 0.52
        trunk_crook = 0.36
    else:  # white_alder
        crown_start = 0.28
        trunk_top_frac = 0.54
        n_protos = 3
        crown_rad = H * 0.38
        n_attr = int(round(255 * dens))
        step_len = H * 0.048
        d_inf = H * 0.30
        d_kill = H * 0.086
        photo_up = 0.28
        droop_w = 0.0
        flute_amp = 0.08
        bough_scale_base = 1.02 * (H / 7.5) ** 0.52
        trunk_crook = 0.28

    wind_v = np.asarray(wind_vector_yup, dtype=np.float32)
    wind_mag = float(np.linalg.norm(wind_v))

    # 1. Initialize Order-0 Apical Trunk Nodes (excurrent tall leader for conifers, decurrent bole for oak/alder)
    nodes_pos: list[np.ndarray] = []
    nodes_par: list[int] = []
    nodes_dir: list[np.ndarray] = []
    nodes_ord: list[int] = []

    n_trunk = 16 if species in ("ponderosa_pine", "incense_cedar") else 9
    lean_az = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_x, lean_z = math.cos(lean_az) * trunk_crook, math.sin(lean_az) * trunk_crook
    for i in range(n_trunk):
        f = i / float(n_trunk - 1)
        y = f * H * trunk_top_frac
        sway = math.sin(f * math.pi * 1.45) * trunk_crook * 0.45
        p = origin + np.array([
            lean_x * (f ** 1.3) + sway * math.cos(lean_az + 1.2) + wind_v[0] * H * 0.22 * (f ** 1.55),
            y * (1.0 - 0.14 * min(1.0, wind_mag) * f),
            lean_z * (f ** 1.3) + sway * math.sin(lean_az + 1.2) + wind_v[2] * H * 0.22 * (f ** 1.55),
        ], dtype=np.float32)
        nodes_pos.append(p)
        nodes_par.append(i - 1)
        nodes_dir.append(np.array([0.0, 1.0, 0.0], dtype=np.float32) if i == 0 else _norm(p - nodes_pos[i - 1]))
        nodes_ord.append(0)

    # 2. Runions-Palubicki 3D Space Colonization (light-competition branching skeleton + optional coastal wind-flagging!)
    attr = _sample_crown_attractors(species, H, crown_start, crown_rad, n_attr, origin, rng)
    if wind_mag > 1e-3:
        # Authentic Monterey coastal krummholz wind-shearing: crown attractors drift strongly leeward with height!
        hf = np.clip((attr[:, 1] - oy) / max(H, 1.0), 0.0, 1.2)
        attr[:, 0] += wind_v[0] * H * 0.42 * (hf ** 1.35)
        attr[:, 2] += wind_v[2] * H * 0.42 * (hf ** 1.35)
        attr[:, 1] -= 0.12 * min(1.0, wind_mag) * H * hf
    alive_attr = np.ones(len(attr), dtype=bool)

    # For conifers, only trunk nodes above crown_start can bud lateral limbs!
    can_bud = [
        (nodes_pos[i][1] - oy >= H * (crown_start - 0.04)) if species in ("ponderosa_pine", "incense_cedar")
        else (i >= n_trunk - 3)
        for i in range(len(nodes_pos))
    ]

    max_nodes = 460
    for _it in range(42):
        if not np.any(alive_attr) or len(nodes_pos) >= max_nodes:
            break
        n_cur = len(nodes_pos)
        P_nodes = np.asarray(nodes_pos, dtype=np.float32)
        bud_idx = np.nonzero(can_bud)[0]
        if len(bud_idx) == 0:
            break
        P_bud = P_nodes[bud_idx]
        A_act_idx = np.nonzero(alive_attr)[0]
        A_pos = attr[A_act_idx]

        # Vectorized distance matrix (N_attr_active, N_bud_nodes)
        diff = A_pos[:, None, :] - P_bud[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        nearest_local = np.argmin(dist2, axis=1)
        nearest_d = np.sqrt(dist2[np.arange(len(A_pos)), nearest_local])

        # Kill attractors reached by growing shoots
        reached = nearest_d < d_kill
        if np.any(reached):
            alive_attr[A_act_idx[reached]] = False

        # Assign remaining attractors within d_inf to their closest competing node
        in_range = (~reached) & (nearest_d < d_inf)
        if not np.any(in_range):
            break

        # Accumulate average attraction direction per winning node
        pull_sum: dict[int, np.ndarray] = {}
        pull_cnt: dict[int, int] = {}
        act_rows = np.nonzero(in_range)[0]
        for r_i in act_rows:
            g_node = int(bud_idx[nearest_local[r_i]])
            v_dir = _norm(diff[r_i, nearest_local[r_i]])
            if g_node not in pull_sum:
                pull_sum[g_node] = v_dir.copy()
                pull_cnt[g_node] = 1
            else:
                pull_sum[g_node] += v_dir
                pull_cnt[g_node] += 1

        new_added = 0
        for g_node, v_sum in pull_sum.items():
            if len(nodes_pos) >= max_nodes:
                break
            g_dir = _norm(v_sum / float(pull_cnt[g_node]))
            # Biomechanical persistence + phototropism (+Y) + subtle self-weight droop + organic gnarl
            p_dir = nodes_dir[g_node]
            # Lateral distance from trunk increases self-weight gravitropic droop on long conifer limbs
            lat_r = math.hypot(float(nodes_pos[g_node][0] - ox), float(nodes_pos[g_node][2] - oz))
            droop = droop_w * min(1.0, lat_r / max(crown_rad * 0.7, 0.5))
            gnarl = rng.normal(0.0, 0.14, size=3).astype(np.float32)
            step_dir = _norm(
                g_dir * 0.68
                + p_dir * (0.28 if nodes_ord[g_node] > 0 else 0.08)
                + np.array([wind_v[0] * 0.34, photo_up + droop, wind_v[2] * 0.34], dtype=np.float32)
                + gnarl
            )
            new_p = nodes_pos[g_node] + step_dir * step_len
            # Prevent branches from dipping underground
            if new_p[1] < oy + H * 0.16:
                new_p[1] = oy + H * 0.16
            nodes_pos.append(new_p)
            nodes_par.append(g_node)
            nodes_dir.append(step_dir)
            # Increment branch order if emerging from trunk or diverging sharply (>28 deg)
            is_fork = (nodes_ord[g_node] == 0) or (float(np.dot(step_dir, p_dir)) < 0.88)
            nodes_ord.append(min(3, nodes_ord[g_node] + (1 if is_fork else 0)))
            can_bud.append(True)
            new_added += 1

        if new_added == 0:
            break

    # 3. Borchert-Honda Pipe Model (r_parent = (sum(r_child^p))^(1/p), p=2.35) bottom-up!
    N = len(nodes_pos)
    children: list[list[int]] = [[] for _ in range(N)]
    for i in range(1, N):
        children[nodes_par[i]].append(i)

    pipe_exp = 2.35
    r_twig = 0.0085 if species != "black_oak" else 0.011
    rads = np.full(N, r_twig, dtype=np.float32)
    for i in range(N - 1, -1, -1):
        if children[i]:
            s_p = sum(float(rads[c]) ** pipe_exp for c in children[i])
            rads[i] = max(r_twig, s_p ** (1.0 / pipe_exp))
    # Calibrate pipe-model radii strictly to target physical DBH at trunk base + root flare!
    pipe_scale = r_base / max(float(rads[0]), 1e-4)
    rads = np.clip(rads * pipe_scale, 0.008, r_base * 1.15)
    # Apply physical fluted root buttress flare near base of Order-0 trunk
    for i in range(n_trunk):
        f = i / float(max(1, n_trunk - 1))
        flare = 1.0 + 0.62 * math.exp(-f * 8.5)
        rads[i] = max(float(rads[i]), r_base * (1.0 - 0.80 * f) * 0.85) * flare

    # 4. Decompose Tree Graph into Continuous Maximal Polyline Chains & Sweep Smooth Bark-UV Tubes!
    pos_chunks, nrm_chunks, uv_chunks, col_chunks, idx_chunks = [], [], [], [], []
    v_offset = 0

    def push_tube(P, Nm, U, C, I):
        nonlocal v_offset
        pos_chunks.append(P)
        nrm_chunks.append(Nm)
        uv_chunks.append(U)
        col_chunks.append(C)
        idx_chunks.append(I + v_offset)
        v_offset += len(P)

    visited = [False] * N
    # Always trace Order-0 main trunk first as one smooth fluted spline
    trunk_pts = np.asarray(nodes_pos[:n_trunk], dtype=np.float32)
    trunk_r = rads[:n_trunk]
    for i in range(n_trunk):
        visited[i] = True
    push_tube(*_sweep_tube(
        trunk_pts, trunk_r, n_sides=24,
        uv_u_scale=max(1.0, round(2.0 * math.pi * r_base / 0.65)),
        uv_v_scale=0.58,
        flute_amp=flute_amp, flute_n=float(rng.integers(5, 8)),
        flute_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
        ao_base=0.66,
    ))

    # 4b. Gnarled 3D Biomechanical Surface Buttress Root Flares (eliminates "straight pole plugged into box" tell!)
    n_butt = int(rng.integers(4, 7))
    butt_base_az = float(rng.uniform(0.0, 2.0 * math.pi))
    for bi in range(n_butt):
        az = butt_base_az + bi * (2.0 * math.pi / n_butt) + float(rng.uniform(-0.34, 0.34))
        b_len = r_base * float(rng.uniform(2.2, 3.6))
        b_h0 = r_base * float(rng.uniform(1.4, 2.4))
        b_r0 = r_base * float(rng.uniform(0.32, 0.46))
        bend_a = float(rng.uniform(-0.35, 0.35))
        r_pts = []
        r_rads = []
        for s_i in range(6):
            sf = s_i / 5.0
            ang_s = az + bend_a * (sf ** 1.4)
            rad_out = r_base * 0.55 + sf * b_len
            y_r = oy + b_h0 * ((1.0 - sf) ** 1.95) - 0.04 * (sf ** 1.5)
            r_pts.append(np.array([ox + math.cos(ang_s) * rad_out, y_r, oz + math.sin(ang_s) * rad_out], dtype=np.float32))
            r_rads.append(max(0.022, b_r0 * ((1.0 - 0.80 * sf) ** 1.15)))
        push_tube(*_sweep_tube(
            np.asarray(r_pts, dtype=np.float32),
            np.asarray(r_rads, dtype=np.float32),
            n_sides=8, uv_u_scale=1.0, uv_v_scale=0.9, ao_base=0.58,
        ))

    # Extract maximal smooth branch chains (always following thickest child at forks -> continuous wood grain!)
    for start_i in range(1, N):
        if visited[start_i]:
            continue
        chain = [nodes_par[start_i], start_i]
        visited[start_i] = True
        cur = start_i
        while True:
            unvis_c = [c for c in children[cur] if not visited[c]]
            if not unvis_c:
                break
            nxt = max(unvis_c, key=lambda c: float(rads[c]))
            visited[nxt] = True
            chain.append(nxt)
            cur = nxt
        c_pts = np.asarray([nodes_pos[k] for k in chain], dtype=np.float32)
        c_rads = np.asarray([rads[k] for k in chain], dtype=np.float32)
        c_rads[0] = min(c_rads[0], c_rads[1] * 1.25)
        # Chaikin corner-cutting spline pass -> silky smooth natural wood limbs (zero angular polyline kinks!)
        if len(c_pts) >= 3:
            sp = [c_pts[0]]
            sr = [c_rads[0]]
            for ci in range(len(c_pts) - 1):
                p_a, p_b = c_pts[ci], c_pts[ci + 1]
                r_a, r_b = c_rads[ci], c_rads[ci + 1]
                if ci > 0:
                    sp.append(0.75 * p_a + 0.25 * p_b)
                    sr.append(0.75 * r_a + 0.25 * r_b)
                if ci < len(c_pts) - 2:
                    sp.append(0.25 * p_a + 0.75 * p_b)
                    sr.append(0.25 * r_a + 0.75 * r_b)
            sp.append(c_pts[-1])
            sr.append(c_rads[-1])
            c_pts = np.asarray(sp, dtype=np.float32)
            c_rads = np.asarray(sr, dtype=np.float32)
        n_s = 10 if float(c_rads[0]) > 0.055 else (8 if float(c_rads[0]) > 0.025 else 6)
        push_tube(*_sweep_tube(c_pts, c_rads, n_sides=n_s, uv_u_scale=1.0, uv_v_scale=0.88, ao_base=0.64))

    # 5. Dense Sun-Calibrated Botanical Foliage Bough Placement along Colonized Terminal & Mid-Crown Shoots!
    boughs: list[tuple[int, list[float], list[float], float]] = []
    for i in range(n_trunk, N):
        p = nodes_pos[i]
        d = nodes_dir[i]
        h_u = float(np.clip((p[1] - oy - H * crown_start) / max(H * (1.0 - crown_start), 0.5), 0.0, 1.0))
        is_tip = len(children[i]) == 0
        if species == "ponderosa_pine":
            n_cl = 4 if is_tip else (2 if len(children[i]) <= 1 else (1 if (i % 2 == 0) else 0))
            for k_c in range(n_cl):
                j_dir = _norm(d + np.array([float(rng.uniform(-0.62, 0.62)), float(rng.uniform(0.02, 0.48)), float(rng.uniform(-0.62, 0.62))], dtype=np.float32))
                j_pos = p + j_dir * float(rng.uniform(-0.22, 0.26))
                scl = bough_scale_base * 1.16 * float(rng.uniform(0.92, 1.38)) * (1.06 - 0.18 * h_u)
                boughs.append((int(rng.integers(0, n_protos)), j_pos.tolist(), _bough_quat_from_dir(j_dir, rng), scl))
        elif species == "incense_cedar":
            n_cl = 3 if is_tip else (2 if len(children[i]) <= 1 else 1)
            for _ in range(n_cl):
                j_dir = _norm(d + np.array([float(rng.uniform(-0.48, 0.48)), float(rng.uniform(-0.22, 0.18)), float(rng.uniform(-0.48, 0.48))], dtype=np.float32))
                j_pos = p + j_dir * float(rng.uniform(-0.14, 0.18))
                scl = bough_scale_base * float(rng.uniform(0.90, 1.32)) * (1.06 - 0.20 * h_u)
                boughs.append((int(rng.integers(0, n_protos)), j_pos.tolist(), _bough_quat_from_dir(j_dir, rng), scl))
        else:
            n_cl = 1 if (is_tip or (len(children[i]) == 1 and (i % 2 == 0))) else 0
            for _ in range(n_cl):
                j_dir = _norm(d + np.array([float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.0, 0.30)), float(rng.uniform(-0.35, 0.35))], dtype=np.float32))
                scl = bough_scale_base * float(rng.uniform(0.85, 1.25)) * (1.02 - 0.16 * h_u)
                boughs.append((int(rng.integers(0, n_protos)), p.tolist(), _bough_quat_from_dir(j_dir, rng), scl))

    # Apex crown rosette ensuring full top silhouette
    apex = nodes_pos[n_trunk - 1]
    if species in ("ponderosa_pine", "incense_cedar"):
        for k_ap in range(6):
            az = k_ap * 2.39996 + float(rng.uniform(-0.2, 0.2))
            ap_dir = _norm(np.array([0.48 * math.cos(az), 0.84, 0.48 * math.sin(az)], dtype=np.float32))
            ap_p = apex + np.array([0.16 * math.cos(az), -0.22 + 0.12 * k_ap, 0.16 * math.sin(az)], dtype=np.float32)
            boughs.append((int(rng.integers(0, n_protos)), ap_p.tolist(), _bough_quat_from_dir(ap_dir, rng), bough_scale_base * float(rng.uniform(0.80, 1.12))))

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
