"""Unified Biophysical Single-Tree Morphogenesis Engine (14 Hallé-Oldeman Architectural Species).

Produces zero-clone, ecologically coupled 3D trees driven by:
  - Palubicki-Runions 3D Light-Competition Space Colonization
  - Borchert-Honda Hydraulic Pipe Model (`r_parent = (sum r_child^p)^(1/p)`)
  - Euler-Bernoulli Wind-Flagging Krummholz & Gravity Whip Deflection (`wind_vector_yup`)
  - Phototropic Canopy-Gap Leaning (`phototropic_gap_yup`) & Drought Stunting (`moisture_stress`)
  - Dedicated botanical architectures: excurrent buttressed conifers (`coast_redwood`, `ponderosa_pine`,
    `incense_cedar`), decurrent broadleaves (`black_oak`, `white_alder`, `quaking_aspen`,
    `japanese_red_maple`), weeping whip curtains (`weeping_willow`), flat-topped high-sun umbrella
    (`savanna_acacia`), hydrotropic intertidal aerial stilt prop roots (`red_mangrove`),
    segmented nodal elastic cantilever culms (`bamboo_grove`), monopodial origami-pleated fan fronds
    (`california_fan_palm`), dichotomous meristem bifurcation + 3D cupped rosettes (`desert_joshua_tree`),
    and mechanically wind/lightning-snapped standing snags (`dead_standing_snag`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SIERRA_TREE_SPECIES = ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder")
EXTENDED_TREE_SPECIES = (
    "coast_redwood",
    "quaking_aspen",
    "weeping_willow",
    "japanese_red_maple",
    "savanna_acacia",
    "bamboo_grove",
    "red_mangrove",
    "california_fan_palm",
    "desert_joshua_tree",
    "dead_standing_snag",
)
SUPPORTED_TREE_SPECIES = (*SIERRA_TREE_SPECIES, *EXTENDED_TREE_SPECIES)

# Canonical mapping from tree species -> (bark_preset_key, foliage_atlas_key)
TREE_MATERIAL_MAP: dict[str, tuple[str, str]] = {
    "ponderosa_pine":      ("ponderosa_pine",      "pine"),
    "incense_cedar":       ("incense_cedar",       "cedar"),
    "black_oak":           ("black_oak",           "oak"),
    "white_alder":         ("white_alder",         "alder"),
    "coast_redwood":       ("coast_redwood",       "redwood"),
    "quaking_aspen":       ("quaking_aspen",       "aspen"),
    "weeping_willow":      ("weeping_willow",      "willow"),
    "japanese_red_maple":  ("japanese_red_maple",  "maple"),
    "savanna_acacia":      ("savanna_acacia",      "acacia"),
    "bamboo_grove":        ("white_alder",         "bamboo"),
    "red_mangrove":        ("red_mangrove",        "mangrove"),
    "california_fan_palm": ("california_fan_palm", "palm_frond"),
    "desert_joshua_tree":  ("california_fan_palm", "agave_cuticle"),
    "dead_standing_snag":  ("ponderosa_pine",      "none"),
}

# Species wood mechanical constants: (E_L_pa [Pa], green_density_kg_m3)
SPECIES_WOOD_MECH: dict[str, tuple[float, float]] = {
    "ponderosa_pine":      (8.9e9,  450.0),
    "incense_cedar":       (7.2e9,  370.0),
    "black_oak":           (12.5e9, 680.0),
    "white_alder":         (9.5e9,  480.0),
    "coast_redwood":       (9.2e9,  415.0),
    "quaking_aspen":       (8.1e9,  420.0),
    "weeping_willow":      (6.2e9,  420.0),
    "japanese_red_maple":  (11.4e9, 630.0),
    "savanna_acacia":      (13.8e9, 760.0),
    "bamboo_grove":        (18.0e9, 650.0),
    "red_mangrove":        (14.2e9, 820.0),
    "california_fan_palm": (3.8e9,  440.0),
    "desert_joshua_tree":  (2.9e9,  390.0),
    "dead_standing_snag":  (6.5e9,  360.0),
}


@dataclass(frozen=True)
class CrownDensitySpec:
    species: str
    target_lai: float              # Leaf Area Index (m^2 leaf area / m^2 ground projection)
    pine_main_fascicles: int       # 3-needle fascicles on leader shoot (conifers only; 0 for non-conifers)
    pine_fork_count: int           # secondary forked twigs per bough prototype
    pine_fork_fascicles: int       # 3-needle fascicles per forked sub-twig
    sprig_forks: int               # woody forks / fronds per broadleaf/palm bough
    sprigs_per_fork: int           # curved leaf sprigs per fork
    crown_shyness_gap_m: float     # minimum inter-crown canopy gap (meters)
    foliage_density_scale: float   # bough scatter density multiplier


SPECIES_CROWN_SPECS: dict[str, CrownDensitySpec] = {
    "ponderosa_pine":      CrownDensitySpec("ponderosa_pine",      4.6, 22, 5, 16, 4, 3, 0.85, 1.25),
    "incense_cedar":       CrownDensitySpec("incense_cedar",       5.8,  0, 0,  0, 5, 4, 0.45, 1.30),
    "black_oak":           CrownDensitySpec("black_oak",           4.2,  0, 0,  0, 5, 3, 0.65, 1.18),
    "white_alder":         CrownDensitySpec("white_alder",         3.9,  0, 0,  0, 4, 4, 0.40, 1.15),
    "california_fan_palm": CrownDensitySpec("california_fan_palm", 2.8,  0, 0,  0, 22, 1, 0.55, 1.00),
}


def compute_crown_lai(
    species: str,
    bough_count: int,
    crown_radius_m: float,
    bough_leaf_area_m2: float = 0.62,
    extinction_k: float = 0.52,
) -> dict[str, float]:
    """Compute effective Leaf Area Index (LAI) and Beer-Lambert canopy light transmittance."""
    spec = SPECIES_CROWN_SPECS[species]
    proj_area = max(math.pi * crown_radius_m * crown_radius_m, 0.25)
    lai = (float(max(bough_count, 0)) * bough_leaf_area_m2 * spec.foliage_density_scale) / proj_area
    transmittance = math.exp(-extinction_k * lai)
    return {
        "lai": round(lai, 3),
        "target_lai": spec.target_lai,
        "coverage_ratio": round(lai / max(spec.target_lai, 1e-4), 3),
        "beer_lambert_transmittance": round(transmittance, 4),
    }


def _integrate_elastica_trunk(
    origin: np.ndarray,
    H: float,
    trunk_top_frac: float,
    r_base: float,
    n_trunk: int,
    trunk_crook: float,
    lean_az: float,
    wind_v: np.ndarray,
    gap_v: np.ndarray,
    species: str,
    snow_load_kg_m2: float = 0.0,
) -> list[np.ndarray]:
    """Integrate Euler-Bernoulli elastica curvature kappa(s) = M(s) / (E_L * I(s)) along tapered trunk.

    Uses real wood modulus `E_L` and green density `rho` so stiff high-`E_L` oaks bend dramatically
    less than flexible lower-`E_L` willows/pines under identical wind drag moments!
    """
    E_L, rho_wood = SPECIES_WOOD_MECH.get(species, (9.0e9, 480.0))
    y_top = H * trunk_top_frac
    ds = y_top / float(max(1, n_trunk - 1))
    lean_x = math.cos(lean_az) * trunk_crook
    lean_z = math.sin(lean_az) * trunk_crook

    # Wind lateral force density calibrated to real aerodynamic drag + thigmomorphogenetic set
    wx, wz = float(wind_v[0]), float(wind_v[2])
    gx, gz = float(gap_v[0]), float(gap_v[2])
    # Convert dimensionless biome wind cue (~0..1.2) into effective gust pressure (m/s equivalent)
    w_speed = math.hypot(wx, wz) * 14.0
    drag_scale = 0.5 * 1.225 * 0.72 * max(H * 0.35, 1.2)  # aerodynamic area factor * rho_air * Cd
    # Amplify permanent creep/reaction-wood curvature (thigmomorphogenesis integrates decades of storms!)
    thigmo_gain = 140.0
    snow_mult = 1.0 + 0.025 * max(0.0, float(snow_load_kg_m2))

    # Build tapered moment of inertia I(s) = (pi/4) * r(s)^4 and integrate bending moment M(s) top-down
    fx_n = np.zeros(n_trunk, dtype=np.float32)
    fz_n = np.zeros(n_trunk, dtype=np.float32)
    I_s = np.zeros(n_trunk, dtype=np.float32)
    for i in range(n_trunk):
        f = i / float(max(1, n_trunk - 1))
        r_s = max(0.018, r_base * (1.0 - 0.78 * f))
        I_s[i] = max(1e-7, math.pi * 0.25 * (r_s ** 4))
        crown_w = 1.0 if f > 0.30 else 0.25
        # Aerodynamic wind drag F ~ v^2 + slight phototropic growth tropism
        fx_n[i] = (drag_scale * wx * w_speed * crown_w) * thigmo_gain
        fz_n[i] = (drag_scale * wz * w_speed * crown_w) * thigmo_gain

    # Bending moment M(s) = int_s^L (x - s) * f(x) dx
    M_x = np.zeros(n_trunk, dtype=np.float32)
    M_z = np.zeros(n_trunk, dtype=np.float32)
    for i in range(n_trunk):
        s_i = i * ds
        lever = np.arange(i, n_trunk, dtype=np.float32) * ds - s_i
        M_x[i] = float(np.sum(lever * fx_n[i:])) * ds
        M_z[i] = float(np.sum(lever * fz_n[i:])) * ds

    # Double-integrate elastica curvature kappa = M / (E_L * I) -> slope theta -> position (x, y, z)
    th_x = 0.0
    th_z = 0.0
    cx = float(origin[0])
    cy = float(origin[1]) - 0.14
    cz = float(origin[2])
    pts: list[np.ndarray] = [np.array([cx, cy, cz], dtype=np.float32)]
    max_ang = 0.68  # prevent unrealistic upside-down snap
    for i in range(1, n_trunk):
        f = i / float(max(1, n_trunk - 1))
        kap_x = float(M_x[i - 1]) / (E_L * float(I_s[i - 1]))
        kap_z = float(M_z[i - 1]) / (E_L * float(I_s[i - 1]))
        # Self-weight + snow P-delta amplification bends slender loaded stems further!
        p_delta = 1.0 + 0.00018 * rho_wood * (H / max(r_base * 20.0, 1.0)) * snow_mult
        th_x = float(np.clip(th_x + kap_x * ds * p_delta, -max_ang, max_ang))
        th_z = float(np.clip(th_z + kap_z * ds * p_delta, -max_ang, max_ang))
        # Add phototropic apical growth lean (independent of wind elastic stiffness)
        px_tot = th_x + gx * 0.24 * (f ** 1.15)
        pz_tot = th_z + gz * 0.24 * (f ** 1.15)
        # Preserve segment arc length ds -> inextensible elastica drops crown vertically as it bends!
        sl_mag = math.hypot(px_tot, pz_tot)
        t_dir = np.array([px_tot, 1.0, pz_tot], dtype=np.float32)
        t_dir /= max(float(np.linalg.norm(t_dir)), 1e-6)
        cx += float(t_dir[0]) * ds
        cy += float(t_dir[1]) * ds
        cz += float(t_dir[2]) * ds
        sway = math.sin(f * math.pi * 1.45) * trunk_crook * 0.45
        p = np.array([
            cx + lean_x * (f ** 1.3) + sway * math.cos(lean_az + 1.2),
            cy + (0.14 if i > 0 else 0.0),
            cz + lean_z * (f ** 1.3) + sway * math.sin(lean_az + 1.2),
        ], dtype=np.float32)
        # Keep monotonic gentle upward height despite crook
        if p[1] < pts[-1][1] + 0.12 * ds:
            p[1] = pts[-1][1] + 0.12 * ds
        pts.append(p)
        if sl_mag > 0.95:
            th_x *= 0.92; th_z *= 0.92
    return pts


def apply_biophysical_crown_shyness_to_trees(
    placed_trees: list[tuple[SpeciesTreeMesh, float, float, float, float, float]],
    gap_pad_m: float = 0.42,
) -> tuple[int, int]:
    """Exact antisymmetric serpentine power-diagram Crown Shyness in Y-up coordinates (migrated from `tree_biomech.py`).

    Each entry in `placed_trees` is `(tree_mesh, x_yup, z_yup, y_ground, height_m, crown_radius_m)`.
    Carves interlocking blue-sky channels (`wave_ij == -wave_ji`) across overlapping living crowns'
    instanced foliage `boughs` lists in-place. Returns `(n_boughs_abraded, n_pairs_checked)`.
    """
    n = len(placed_trees)
    if n < 2:
        return 0, 0
    abraded = 0
    pairs = 0
    for i in range(n):
        tr_i, xi, zi, yi, hi, ri = placed_trees[i]
        if not tr_i.boughs or hi < 4.5:
            continue
        id_i = i + 1
        planes = []
        for j in range(n):
            if j == i:
                continue
            tr_j, xj, zj, yj, hj, rj = placed_trees[j]
            if not tr_j.boughs or hj < 4.5:
                continue
            dx, dz = xj - xi, zj - zi
            dist = math.hypot(dx, dz)
            if dist < 0.25 or dist > (ri + rj + 3.2):
                continue
            # Check vertical crown band overlap
            if (yj + hj + 0.8) < (yi + hi * 0.25) or (yj + hj * 0.25) > (yi + hi + 0.8):
                continue
            pairs += 1
            id_j = j + 1
            ux, uz = dx / dist, dz / dist
            sgn = 1.0 if id_i < id_j else -1.0
            px_c, pz_c = -uz * sgn, ux * sgn
            phase = ((min(id_i, id_j) * 73856093) ^ (max(id_i, id_j) * 19349663)) % 10000 * 0.0006283
            w_frac = float(np.clip(ri / max(ri + rj, 0.5), 0.38, 0.62))
            mid = dist * w_frac
            planes.append((ux, uz, px_c, pz_c, sgn, phase, mid, yj + hj * 0.20, yj + hj + 1.0))
        if not planes:
            continue
        kept = []
        for b in tr_i.boughs:
            pos = b[1]
            rx, ry, rz = pos[0] - xi, pos[1], pos[2] - zi
            d_own = math.hypot(rx, rz)
            ok = True
            if d_own > 1.1:
                for ux, uz, px_c, pz_c, sgn, phase, mid, yb_j, yt_j in planes:
                    if ry < yb_j or ry > yt_j:
                        continue
                    proj = rx * ux + rz * uz
                    perp = rx * px_c + rz * pz_c
                    wave = sgn * (0.34 * math.sin(perp * 0.85 + phase) + 0.14 * math.cos(perp * 1.9 - ry * 0.16 + phase * 1.7))
                    if proj > (mid + wave - gap_pad_m):
                        ok = False
                        break
            if ok:
                kept.append(b)
        if len(kept) >= max(8, int(0.38 * len(tr_i.boughs))):
            abraded += len(tr_i.boughs) - len(kept)
            tr_i.boughs = kept
    return abraded, pairs


@dataclass
class SpeciesTreeMesh:
    """Engine-agnostic Y-up single-tree woody skeleton + instanced foliage boughs or 3D textured fronds."""

    species: str
    height_m: float
    dbh_m: float
    wood_pos: np.ndarray      # (V, 3) float32
    wood_nrm: np.ndarray      # (V, 3) float32
    wood_uv: np.ndarray       # (V, 2) float32
    wood_col: np.ndarray      # (V, 4) float32
    wood_idx: np.ndarray      # (3*T,) uint32
    # Instanced botanical foliage boughs: (proto_local_idx, translation_xyz, quat_xyzw, uniform_scale)
    boughs: list[tuple[int, list[float], list[float], float]]
    # Optional dedicated 3D UV-mapped foliage mesh (used by origami palm fan fronds & Joshua tree bayonet rosettes!)
    fol_pos: np.ndarray | None = None
    fol_nrm: np.ndarray | None = None
    fol_uv: np.ndarray | None = None
    fol_col: np.ndarray | None = None
    fol_idx: np.ndarray | None = None
    bark_key: str = "ponderosa_pine"
    foliage_key: str = "pine"


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _smooth_n(P: np.ndarray, I: np.ndarray) -> np.ndarray:
    N = np.zeros_like(P, dtype=np.float32)
    tri = I.reshape(-1, 3)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    np.add.at(N, tri[:, 0], fn); np.add.at(N, tri[:, 1], fn); np.add.at(N, tri[:, 2], fn)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    return np.where(ln > 1e-7, N / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)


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
    fwd = _norm(forward_yup)
    rz = -fwd
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(rz[1])) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    rx = _norm(np.cross(up_ref, rz))
    ry = _norm(np.cross(rz, rx))
    ang = float(rng.uniform(-roll_jitter, roll_jitter))
    ca, sa = math.cos(ang), math.sin(ang)
    return _quat_from_basis(rx * ca + ry * sa, -rx * sa + ry * ca, rz)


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
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bark_height_map: np.ndarray | None = None,
    bark_disp_m: float = 0.0,
    n_sub: int = 0,
    root_flare_lobes: bool = False,
    char_h_m: float = 0.0,
    moss_strength: float = 0.0,
    wolf_lichen_strength: float = 0.0,
    y_ground: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep a smooth parallel-transport circular/fluted tube with optional 3D bark height displacement."""
    pts = np.asarray(pts, dtype=np.float32)
    rads = np.asarray(rads, dtype=np.float32)
    K = len(pts)
    assert K >= 2
    if n_sub > K:
        seg_l0 = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
        s0 = np.concatenate([[0.0], np.cumsum(seg_l0)]).astype(np.float32)
        s_tot = max(float(s0[-1]), 1e-5)
        u0 = s0 / s_tot
        u_new = np.linspace(0.0, 1.0, int(n_sub), dtype=np.float32)
        pts = np.stack([np.interp(u_new, u0, pts[:, a]) for a in range(3)], axis=-1).astype(np.float32)
        rads = np.interp(u_new, u0, rads).astype(np.float32)
        K = int(n_sub)

    tang = np.zeros_like(pts, dtype=np.float32)
    tang[0] = _norm(pts[1] - pts[0])
    tang[-1] = _norm(pts[-1] - pts[-2])
    for i in range(1, K - 1):
        tang[i] = _norm(pts[i + 1] - pts[i - 1])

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

    do_disp = bark_height_map is not None and bark_disp_m > 0.0
    if do_disp:
        # Force integer circumferential tile count so periodic UV seam s=0 and s=n_sides sample identical heights
        uv_u_scale = float(max(1, int(round(uv_u_scale))))
        bh = np.asarray(bark_height_map, dtype=np.float32)
        IH, IW = bh.shape
        uu_arr = np.linspace(0.0, 1.0, n_sides + 1, dtype=np.float32)
        fx_arr = (uu_arr * uv_u_scale * IW) % IW
        x0_arr = fx_arr.astype(np.int32) % IW
        x1_arr = (x0_arr + 1) % IW
        wx_arr = fx_arr - np.floor(fx_arr)

    yg_ref = float(pts[0, 1]) if y_ground is None else float(y_ground)
    stride = n_sides + 1
    P = np.empty((K * stride, 3), dtype=np.float32)
    N = np.empty((K * stride, 3), dtype=np.float32)
    U = np.empty((K * stride, 2), dtype=np.float32)
    C = np.ones((K * stride, 4), dtype=np.float32)

    angs = np.linspace(0.0, 2.0 * math.pi, stride, dtype=np.float32)
    ca_arr = np.cos(angs)
    sa_arr = np.sin(angs)
    uu_vals = np.linspace(0.0, 1.0, stride, dtype=np.float32)

    for i in range(K):
        frac = i / float(max(1, K - 1))
        r0 = float(rads[i])
        y_above = float(pts[i, 1]) - yg_ref
        if root_flare_lobes and y_above < 2.6:
            root_t = max(0.0, 1.0 - max(0.0, y_above) / 2.6) ** 1.55
            lobe_wave = np.cos(flute_n * angs + flute_phase)
            fl = 1.0 + root_t * max(flute_amp, 0.14) * (0.45 + 0.55 * np.maximum(-0.35, lobe_wave))
        else:
            fl_env = flute_amp * math.exp(-frac * 4.5)
            fl = 1.0 + fl_env * np.cos(flute_n * angs + flute_phase)
        r_arr = r0 * fl
        vv = float(s_len[i]) * uv_v_scale
        if do_disp:
            fy = (vv * IH) % IH
            y0_i = int(fy) % IH
            y1_i = (y0_i + 1) % IH
            wy = fy - math.floor(fy)
            h_row = (1.0 - wy) * ((1.0 - wx_arr) * bh[y0_i, x0_arr] + wx_arr * bh[y0_i, x1_arr]) + wy * ((1.0 - wx_arr) * bh[y1_i, x0_arr] + wx_arr * bh[y1_i, x1_arr])
            # Clamp displacement relative to local radius to prevent self-intersection near upper taper
            eff_amp = min(float(bark_disp_m), r0 * 0.09)
            r_arr = r_arr + (h_row - 0.5) * eff_amp
        radial_dir = u_vec[i][None, :] * ca_arr[:, None] + v_vec[i][None, :] * sa_arr[:, None]
        i0 = i * stride
        i1 = i0 + stride
        P[i0:i1] = pts[i][None, :] + radial_dir * r_arr[:, None]
        N[i0:i1] = radial_dir
        U[i0:i1, 0] = uu_vals * uv_u_scale
        U[i0:i1, 1] = vv
        ao = ao_base + (1.0 - ao_base) * min(1.0, frac * 2.5)
        C[i0:i1, 0] = ao * tint_rgb[0]
        C[i0:i1, 1] = ao * tint_rgb[1]
        C[i0:i1, 2] = ao * tint_rgb[2]

    ii, jj = np.meshgrid(np.arange(K - 1, dtype=np.uint32), np.arange(n_sides, dtype=np.uint32), indexing="ij")
    a = ii * stride + jj
    b = a + 1
    c = (ii + 1) * stride + jj
    d = c + 1
    I = np.stack([a, b, c, b, d, c], axis=-1).reshape(-1).astype(np.uint32)
    N = _smooth_n(P, I)
    # Weld periodic UV seam normals at s=0 and s=n_sides so cylindrical shading stays seamless (< 0.5 deg).
    N_g = N.reshape(K, stride, 3)
    sn = N_g[:, 0, :] + N_g[:, n_sides, :]
    sn_l = np.linalg.norm(sn, axis=-1, keepdims=True)
    sn = np.where(sn_l > 1e-7, sn / np.maximum(sn_l, 1e-7), N_g[:, 0, :])
    N_g[:, 0, :] = sn
    N_g[:, n_sides, :] = sn
    N_out = N_g.reshape(-1, 3).astype(np.float32)

    # Physical simulation-coupled bark coloration: wildfire char, thin young branch tint, basal moss & wolf lichen
    if char_h_m > 0.15 or moss_strength > 0.01 or wolf_lichen_strength > 0.01 or float(rads.min()) < 0.16:
        y_rel = P[:, 1] - yg_ref
        r_vert = np.repeat(rads, stride)
        # Cooler/darker bark on slender upper branches
        young = np.clip((0.16 - r_vert) / 0.13, 0.0, 1.0)
        C[:, 0] *= (1.0 - 0.18 * young)
        C[:, 1] *= (1.0 - 0.12 * young)
        C[:, 2] *= (1.0 - 0.06 * young)
        if char_h_m > 0.15:
            uphill = np.clip(-N_out[:, 2] * 0.35 + 0.65, 0.30, 1.0)
            ch_eff = np.clip(1.0 - np.maximum(0.0, y_rel) / max(char_h_m * uphill.mean(), 0.45), 0.0, 1.0) ** 1.55
            C[:, :3] *= (1.0 - 0.72 * ch_eff)[:, None]
        if moss_strength > 0.01:
            north_f = np.clip(-N_out[:, 2] * 0.75 + 0.35, 0.0, 1.0)
            basal = np.clip(1.0 - np.maximum(0.0, y_rel) / 0.85, 0.0, 1.0)
            m_b = np.clip(basal * north_f * moss_strength * 0.68, 0.0, 0.55)
            C[:, 0] = C[:, 0] * (1.0 - m_b) + 0.14 * m_b
            C[:, 1] = C[:, 1] * (1.0 - m_b) + 0.24 * m_b
            C[:, 2] = C[:, 2] * (1.0 - m_b) + 0.08 * m_b
        if wolf_lichen_strength > 0.01:
            snow_m = np.clip((y_rel - 2.15) / 1.4, 0.0, 1.0) * np.clip((11.5 - y_rel) / 4.5, 0.25, 1.0)
            north_l = np.clip(-N_out[:, 2] * 0.85 + 0.25, 0.0, 1.0)
            patch_l = np.clip(np.sin(P[:, 0] * 3.1 + P[:, 1] * 2.4) * np.cos(P[:, 2] * 2.9 - P[:, 1] * 1.8), 0.0, 1.0)
            wl = np.clip(snow_m * north_l * (patch_l ** 2.1) * wolf_lichen_strength * 0.55, 0.0, 0.62)
            C[:, 0] = C[:, 0] * (1.0 - wl) + 0.44 * wl
            C[:, 1] = C[:, 1] * (1.0 - wl) + 0.62 * wl
            C[:, 2] = C[:, 2] * (1.0 - wl) + 0.10 * wl

    return P, N_out, U, C, I


# ---------------------------------------------------------------------------
# Specialized Monocot / Dichotomous / Nodal Biophysical Architectures
# ---------------------------------------------------------------------------

def _build_california_fan_palm(
    H: float, dbh: float, origin: np.ndarray, wind_v: np.ndarray, gap_v: np.ndarray, rng: np.random.Generator
) -> SpeciesTreeMesh:
    """Washingtonia filifera: monopodial ringed trunk + thatched dead-frond skirt + true 3D pleated fan fronds!"""
    r_base = max(0.18, dbh * 0.52)
    K = 22
    ts = np.linspace(0.0, 1.0, K, dtype=np.float32)
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    sw = H * 0.085
    pts = np.stack([
        origin[0] + sw * math.cos(az) * (ts ** 1.45) + (wind_v[0] * 0.24 + gap_v[0] * 0.16) * H * (ts ** 1.5),
        origin[1] + ts * H - 0.15,
        origin[2] + sw * math.sin(az) * (ts ** 1.45) + (wind_v[2] * 0.24 + gap_v[2] * 0.16) * H * (ts ** 1.5),
    ], axis=-1).astype(np.float32)
    # Swollen fibrous monocot root bole + ringed constant cylinder + shaggy dried petiole thatch skirt!
    rads = (r_base * (0.95 + 0.42 * np.exp(-ts * 9.0) - 0.12 * ts)).astype(np.float32)
    rads = rads * (1.0 + 0.032 * np.sin(ts * K * 3.8))
    w_chunks = [_sweep_tube(pts, rads, n_sides=20, uv_u_scale=2.0, uv_v_scale=0.65, ao_base=0.64)]

    # Closed curved-trunk-following fibrous petiole thatch beard hugging upper Washingtonia trunk spline!
    crown = pts[-1]
    sk_src = pts[-7:]
    sk_n = len(sk_src)
    t_sk = np.linspace(0.0, 1.0, sk_n, dtype=np.float32)
    # Taper closed cleanly into trunk radius at top and bottom (zero floating hollow open cone!)
    sk_r = r_base * (0.88 + 0.62 * np.maximum(0.0, np.sin(t_sk * math.pi)) ** 0.72) * (1.0 + 0.08 * np.sin(t_sk * 18.0))
    w_chunks.append(_sweep_tube(sk_src, sk_r, n_sides=18, uv_u_scale=2.0, uv_v_scale=1.2, ao_base=0.50, tint_rgb=(0.64, 0.52, 0.34)))
    # Ring of reflexed dried hanging petiole bases tightly clasping crown neck
    for di in range(10):
        az_d = di * (2.0 * math.pi / 10.0) + float(rng.uniform(-0.18, 0.18))
        ca_d, sa_d = math.cos(az_d), math.sin(az_d)
        p_d0 = sk_src[-2] + np.array([ca_d * r_base * 0.9, 0.0, sa_d * r_base * 0.9], np.float32)
        p_d1 = sk_src[-4] + np.array([ca_d * r_base * 1.48, -0.18, sa_d * r_base * 1.48], np.float32)
        p_d2 = sk_src[-6] + np.array([ca_d * r_base * 1.05, -0.45, sa_d * r_base * 1.05], np.float32)
        w_chunks.append(_sweep_tube(np.stack([p_d0, p_d1, p_d2]), np.array([0.048, 0.062, 0.025], np.float32), n_sides=6, tint_rgb=(0.56, 0.44, 0.28)))

    # 22 TRUE 3D elastic origami-pleated palmate fan fronds (curved spiny petiole + 18 folded accordion rays!)
    fol_chunks = []
    golden = 2.399963229728653
    n_fronds = 22
    for fi in range(n_fronds):
        frac = fi / float(n_fronds - 1)  # 0 = erect young crown fronds -> 1 = drooping outer mature fronds!
        az_f = fi * golden + float(rng.uniform(-0.14, 0.14))
        ca, sa = math.cos(az_f), math.sin(az_f)
        fwd_h = np.array([ca, 0.0, sa], np.float32)
        side_h = np.array([-sa, 0.0, ca], np.float32)
        up_v = np.array([0.0, 1.0, 0.0], np.float32)
        # Wind gently sweeps palm fronds leeward!
        w_push = np.array([wind_v[0] * 0.25, 0.0, wind_v[2] * 0.25], np.float32)
        fwd_w = _norm(fwd_h + w_push)
        side_w = _norm(np.cross(up_v, fwd_w))

        el = math.radians(66.0 - 94.0 * (frac ** 0.92))
        pet_len = H * float(rng.uniform(0.13, 0.19))
        p0 = crown + np.array([ca * r_base * 0.55, -0.35 * frac, sa * r_base * 0.55], np.float32)
        p1 = p0 + fwd_w * (pet_len * 0.55 * math.cos(el)) + up_v * (pet_len * 0.62 * math.sin(el))
        p2 = p0 + fwd_w * (pet_len * math.cos(el - 0.16)) + up_v * (pet_len * math.sin(el - 0.16))
        w_chunks.append(_sweep_tube(np.stack([p0, p1, p2]), np.array([0.042, 0.032, 0.024], np.float32), n_sides=6, tint_rgb=(0.65, 0.72, 0.38)))

        # Palmate origami-pleated fan blade (18 radiating V-folded segments springing from hastula `p2`!)
        f_fwd = _norm(p2 - p1)
        f_up = _norm(np.cross(side_w, f_fwd))
        fan_r = H * float(rng.uniform(0.15, 0.21))
        n_rays = 18
        n_rings = 5
        P_f = np.empty(((n_rings + 1) * (n_rays + 1), 3), np.float32)
        U_f = np.empty(((n_rings + 1) * (n_rays + 1), 2), np.float32)
        C_f = np.ones(((n_rings + 1) * (n_rays + 1), 4), np.float32)
        is_aged = frac > 0.84
        for ri in range(n_rings + 1):
            t = ri / float(n_rings)
            for si in range(n_rays + 1):
                sf = si / float(n_rays)
                fan_ang = (sf - 0.5) * 2.35  # 135-deg wide circular fan spread!
                r_dir = _norm(f_fwd * math.cos(fan_ang) + side_w * math.sin(fan_ang))
                # Alternating accordion V-pleats + elastic gravity tip droop on outer frond segments!
                pleat_z = (0.042 if (si % 2 == 0) else -0.042) * math.sin(t * math.pi * 0.88) * fan_r * 0.55
                droop_y = -fan_r * (0.38 + 0.35 * frac) * (t ** 2.2)
                idx = ri * (n_rays + 1) + si
                P_f[idx] = p2 + r_dir * (t * fan_r) + f_up * pleat_z + up_v * droop_y
                U_f[idx] = [sf, t]
                if is_aged:
                    C_f[idx] = [0.76, 0.62, 0.34, 1.0]
                else:
                    sh = 0.78 + 0.24 * (1.0 - abs(sf - 0.5)) * (0.6 + 0.4 * t)
                    C_f[idx] = [sh, sh * 1.04, sh * 0.92, 1.0]
        tris_f = []
        cols = n_rays + 1
        for ri in range(n_rings):
            for si in range(n_rays):
                a, b = ri * cols + si, ri * cols + si + 1
                c, d = (ri + 1) * cols + si, (ri + 1) * cols + si + 1
                tris_f.extend([a, b, c, b, d, c])
        If = np.asarray(tris_f, np.uint32)
        fol_chunks.append((P_f, _smooth_n(P_f, If), U_f, C_f, If))

    def _cat(chunks):
        P, N, U, C, I = [], [], [], [], []
        off = 0
        for p, n, u, c, idx in chunks:
            P.append(p); N.append(n); U.append(u); C.append(c); I.append(idx + off); off += len(p)
        return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(C), np.concatenate(I)

    wp, wn, wu, wc, wi = _cat(w_chunks)
    fp, fn, fu, fc, fi = _cat(fol_chunks)
    return SpeciesTreeMesh(
        species="california_fan_palm", height_m=H, dbh_m=dbh,
        wood_pos=wp, wood_nrm=wn, wood_uv=wu, wood_col=wc, wood_idx=wi, boughs=[],
        fol_pos=fp, fol_nrm=fn, fol_uv=fu, fol_col=fc, fol_idx=fi,
        bark_key="california_fan_palm", foliage_key="palm_frond",
    )


def _build_desert_joshua_tree(
    H: float, dbh: float, origin: np.ndarray, wind_v: np.ndarray, rng: np.random.Generator
) -> SpeciesTreeMesh:
    """Mojave Joshua Tree (Yucca brevifolia): dichotomous meristem bifurcation + 3D cupped fibrous bayonet rosettes!"""
    r_base = max(0.14, dbh * 0.5)
    w_chunks, fol_chunks = [], []
    tips: list[tuple[np.ndarray, np.ndarray]] = []

    def fork_arm(p0: np.ndarray, d0: np.ndarray, length: float, r0: float, depth: int):
        d = _norm(d0)
        K = 7
        pts, rads = [], []
        for i in range(K):
            f = i / float(K - 1)
            # Upward phototropic elbow curve characteristic of Mojave Joshua trees
            cur_d = _norm(d * (1.0 - 0.55 * f) + np.array([wind_v[0] * 0.15, 0.85, wind_v[2] * 0.15], np.float32) * (0.55 * f))
            p = p0 + cur_d * (f * length) if i == 0 else pts[-1] + cur_d * (length / float(K - 1))
            pts.append(p)
            rads.append(max(0.065, r0 * (1.0 - 0.22 * f)))
        w_chunks.append(_sweep_tube(np.asarray(pts, np.float32), np.asarray(rads, np.float32), n_sides=12, uv_u_scale=1.5, uv_v_scale=0.9))
        p_end = pts[-1]
        if depth >= 2 or (depth == 1 and rng.random() < 0.30):
            tips.append((p_end, _norm(pts[-1] - pts[-2])))
            return
        n_f = 2 if rng.random() < 0.72 else 3
        az0 = float(rng.uniform(0.0, 2.0 * math.pi))
        for fi in range(n_f):
            az = az0 + fi * (2.0 * math.pi / n_f) + float(rng.uniform(-0.35, 0.35))
            nd = _norm(np.array([math.cos(az) * 0.68, 0.74, math.sin(az) * 0.68], np.float32))
            fork_arm(p_end - np.array([0.0, 0.04, 0.0], np.float32), nd, length * float(rng.uniform(0.62, 0.82)), rads[-1] * 0.84, depth + 1)

    trunk_h = H * float(rng.uniform(0.36, 0.48))
    fork_arm(origin - np.array([0.0, 0.12, 0.0], np.float32), np.array([float(rng.uniform(-0.08, 0.08)), 1.0, float(rng.uniform(-0.08, 0.08))], np.float32), trunk_h, r_base, 0)

    # Dense lush spiky Mojave Joshua tree pom-pom rosettes (92 long fibrous daggers + shaggy reflexed straw skirt!)
    golden = 2.399963229728653
    for tip_p, tip_d in tips:
        u_a = _norm(np.cross(tip_d, np.array([1.0, 0.0, 0.0], np.float32) if abs(float(tip_d[0])) < 0.85 else np.array([0.0, 0.0, 1.0], np.float32)))
        v_a = _norm(np.cross(tip_d, u_a))
        n_dags = 92
        for di in range(n_dags):
            f = di / float(n_dags - 1)  # 0 = apical green daggers -> 1 = lower dried reflexed straw skirt along arm!
            az = di * golden
            polar = math.radians(10.0 + 148.0 * f)
            ldir = _norm(tip_d * math.cos(polar) + (u_a * math.cos(az) + v_a * math.sin(az)) * math.sin(polar))
            side = _norm(np.cross(ldir, tip_d))
            if float(np.linalg.norm(side)) < 1e-4:
                side = u_a
            up_l = _norm(np.cross(side, ldir))
            llen = float(rng.uniform(0.48, 0.72)) * (H / 5.6) ** 0.45
            lw = 0.036
            p0 = tip_p - tip_d * (0.58 * (f ** 1.15))
            pm = p0 + ldir * (llen * 0.55)
            pt = p0 + ldir * llen
            P = np.array([p0 - side * lw, p0 + up_l * 0.012, p0 + side * lw, pm - side * (lw * 0.65), pm + up_l * 0.008, pm + side * (lw * 0.65), pt], np.float32)
            U = np.array([[0.05, 1.0], [0.5, 1.0], [0.95, 1.0], [0.1, 0.45], [0.5, 0.45], [0.9, 0.45], [0.5, 0.0]], np.float32)
            col = [0.64, 0.52, 0.30, 1.0] if f > 0.66 else [0.74, 0.88, 0.56, 1.0]
            C = np.tile(np.array([col], np.float32), (7, 1))
            I = np.array([0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5, 3, 6, 4, 4, 6, 5], np.uint32)
            fol_chunks.append((P, _smooth_n(P, I), U, C, I))

    def _cat(chunks):
        P, N, U, C, I = [], [], [], [], []
        off = 0
        for p, n, u, c, idx in chunks:
            P.append(p); N.append(n); U.append(u); C.append(c); I.append(idx + off); off += len(p)
        return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(C), np.concatenate(I)

    wp, wn, wu, wc, wi = _cat(w_chunks)
    fp, fn, fu, fc, fi = _cat(fol_chunks)
    return SpeciesTreeMesh(
        species="desert_joshua_tree", height_m=H, dbh_m=dbh,
        wood_pos=wp, wood_nrm=wn, wood_uv=wu, wood_col=wc, wood_idx=wi, boughs=[],
        fol_pos=fp, fol_nrm=fn, fol_uv=fu, fol_col=fc, fol_idx=fi,
        bark_key="california_fan_palm", foliage_key="agave_cuticle",
    )


def _build_bamboo_grove(
    H: float, origin: np.ndarray, wind_v: np.ndarray, rng: np.random.Generator
) -> SpeciesTreeMesh:
    """Clumping Bamboo Grove (Phyllostachys): 9 segmented nodal elastic-cantilever culms + lanceolate leaf boughs!"""
    w_chunks = []
    boughs: list[tuple[int, list[float], list[float], float]] = []
    n_culms = 9
    for ci in range(n_culms):
        az = ci * 2.39996 + float(rng.uniform(-0.25, 0.25))
        r0 = float(rng.uniform(0.06, 0.65))
        ch = H * float(rng.uniform(0.76, 1.12))
        cr = float(rng.uniform(0.028, 0.048))
        # Elastic cantilever outward droop + prevailing wind sway!
        lean = float(rng.uniform(0.20, 0.42)) * ch
        K = 18
        ts = np.linspace(0.0, 1.0, K, dtype=np.float32)
        pts = np.stack([
            origin[0] + math.cos(az) * (r0 + lean * (ts ** 2.2)) + wind_v[0] * ch * 0.24 * (ts ** 1.8),
            origin[1] + ch * (ts - 0.14 * (ts ** 3.0)) - 0.08,
            origin[2] + math.sin(az) * (r0 + lean * (ts ** 2.2)) + wind_v[2] * ch * 0.24 * (ts ** 1.8),
        ], axis=-1).astype(np.float32)
        # Signature raised bamboo culm node rings every ~45 cm!
        nodes = 1.0 + 0.16 * np.exp(-((np.mod(ts * 12.0, 1.0) - 0.5) / 0.09) ** 2)
        rads = (cr * (1.0 - 0.68 * ts) * nodes).astype(np.float32)
        w_chunks.append(_sweep_tube(pts, rads, n_sides=10, uv_u_scale=1.0, uv_v_scale=0.5, tint_rgb=(0.48, 0.66, 0.24)))
        # Attach slender leafy bamboo boughs at upper culm nodes (t > 0.48)
        for ni in range(int(K * 0.48), K, 2):
            p = pts[ni]
            tang = _norm(pts[min(K - 1, ni + 1)] - pts[max(0, ni - 1)])
            for sgn in (-1.0, 1.0):
                baz = az + sgn * 1.1 + float(rng.uniform(-0.4, 0.4))
                bdir = _norm(np.array([math.cos(baz) * 0.85, 0.35, math.sin(baz) * 0.85], np.float32) + tang * 0.25)
                boughs.append((int(rng.integers(0, 3)), p.tolist(), _bough_quat_from_dir(bdir, rng), float(rng.uniform(0.62, 0.92)) * (ch / 7.5) ** 0.45))

    P, N, U, C, I = [], [], [], [], []
    off = 0
    for p, n, u, c, idx in w_chunks:
        P.append(p); N.append(n); U.append(u); C.append(c); I.append(idx + off); off += len(p)
    return SpeciesTreeMesh(
        species="bamboo_grove", height_m=H, dbh_m=0.08,
        wood_pos=np.concatenate(P), wood_nrm=np.concatenate(N), wood_uv=np.concatenate(U),
        wood_col=np.concatenate(C), wood_idx=np.concatenate(I), boughs=boughs,
        bark_key="white_alder", foliage_key="bamboo",
    )


# ---------------------------------------------------------------------------
# Unified Palubicki-Runions Space Colonization + Borchert-Honda Pipe Engine
# ---------------------------------------------------------------------------

def _sample_crown_attractors(
    species: str,
    H: float,
    crown_start: float,
    crown_rad: float,
    n_attr: int,
    origin: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample 3D light-competition bud attractors inside species-authentic Hallé-Oldeman crown envelopes."""
    pts = []
    y0 = H * crown_start
    y1 = H * 1.02
    tries = 0
    while len(pts) < n_attr and tries < n_attr * 22:
        tries += 1
        u = float(rng.uniform(0.0, 1.0))
        y = y0 + u * (y1 - y0)
        if species == "ponderosa_pine":
            r_env = crown_rad * (0.25 + 0.85 * math.sin(min(1.0, (1.0 - u) ** 0.65) * math.pi * 0.78))
            r_max = r_env * (0.78 + 0.28 * math.sin(u * math.pi * 7.0))
        elif species == "incense_cedar":
            r_max = crown_rad * ((1.0 - 0.86 * u) ** 0.75) * (0.85 + 0.25 * math.sin(u * math.pi * 5.0))
        elif species == "coast_redwood":
            # Monumental tall narrow spire extending high above clear massive buttressed trunk!
            r_max = crown_rad * ((1.0 - 0.84 * (u ** 0.88)) ** 0.72) * (0.82 + 0.26 * math.sin(u * math.pi * 9.0))
        elif species == "quaking_aspen":
            # Slender narrow columnar trembling oval spire
            r_max = crown_rad * (0.28 + 0.74 * math.sin(max(0.05, u) * math.pi * 0.96))
        elif species == "savanna_acacia":
            # Iconic African flat-topped high-sun umbrella canopy: ascending V-scaffold limbs opening into wide flat crown table!
            u = 0.38 + 0.62 * (float(rng.uniform(0.0, 1.0)) ** 0.42)
            y = y0 + u * (y1 - y0)
            r_max = crown_rad * (0.28 + 0.78 * ((u - 0.32) / 0.68) ** 0.48)
        elif species == "weeping_willow":
            # Broad arching dome with cascading outer weeping crown skirt
            r_max = crown_rad * (0.48 + 0.62 * math.sin(max(0.05, u) * math.pi * 0.86))
        elif species == "japanese_red_maple":
            # Sculptural layered horizontal umbrella tiers
            tier = 0.65 + 0.40 * math.sin(u * math.pi * 4.5)
            r_max = crown_rad * math.sqrt(max(0.08, 1.0 - ((u - 0.52) / 0.58) ** 2)) * tier
        elif species == "black_oak":
            r_max = crown_rad * math.sqrt(max(0.05, 1.0 - ((u - 0.45) / 0.62) ** 2))
        elif species == "red_mangrove":
            r_max = crown_rad * (0.42 + 0.64 * math.sin(max(0.06, u) * math.pi * 0.90))
        else:  # white_alder / dead_standing_snag
            r_max = crown_rad * (0.35 + 0.72 * math.sin(max(0.04, u) * math.pi * 0.92))

        rad = r_max * math.sqrt(float(rng.uniform(0.06, 1.0)))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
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
    phototropic_gap_yup: tuple[float, float, float] = (0.0, 0.0, 0.0),
    moisture_stress: float = 0.0,
    snow_load_kg_m2: float = 0.0,
    lod_bg: bool = False,
    bark_height_map: np.ndarray | None = None,
    bark_fissure_mm: float = 0.0,
    hero_detail: bool = False,
    char_h_m: float = 0.0,
    soil_moisture: float = 0.5,
    y_ground: float | None = None,
) -> SpeciesTreeMesh:
    """Build any of Simulature's 14 biophysical 3D trees coupled to local wind, light gap & moisture stress."""
    if species not in SUPPORTED_TREE_SPECIES:
        raise ValueError(f"Unknown tree species={species!r}; expected one of {SUPPORTED_TREE_SPECIES}")

    rng = np.random.default_rng(seed)
    ox, oy, oz = map(float, origin_yup)
    origin = np.array([ox, oy, oz], dtype=np.float32)
    wind_v = np.asarray(wind_vector_yup, dtype=np.float32)
    gap_v = np.asarray(phototropic_gap_yup, dtype=np.float32)
    stress = float(np.clip(moisture_stress, 0.0, 1.0))

    # Drought / moisture stress naturally stunts crown size & thins foliage density
    H = max(2.2, float(height_m) * (1.0 - 0.18 * stress))
    r_base = max(0.055, float(dbh_m) * 0.5)
    dens = float(np.clip(crown_density * (1.0 - 0.35 * stress), 0.45, 1.8))

    # Dedicated monocot / dichotomous / nodal species
    if species == "california_fan_palm":
        return _build_california_fan_palm(H, dbh_m, origin, wind_v, gap_v, rng)
    if species == "desert_joshua_tree":
        return _build_desert_joshua_tree(H, dbh_m, origin, wind_v, rng)
    if species == "bamboo_grove":
        return _build_bamboo_grove(H, origin, wind_v, rng)

    bark_key, fol_key = TREE_MATERIAL_MAP[species]

    # Species Hallé-Oldeman architectural parameters
    # (crown_start, trunk_top_frac, n_protos, crown_rad_f, n_attr, photo_up, droop_w, flute_amp, bough_base, trunk_crook, excurrent)
    arch_table = {
        "ponderosa_pine":     (0.40, 0.94, 6, 0.39, 360, 0.12, -0.04, 0.10, 1.34, 0.04, True),
        "incense_cedar":      (0.28, 0.95, 3, 0.29, 240, 0.05, -0.20, 0.18, 1.15, 0.09, True),
        "coast_redwood":      (0.38, 0.96, 3, 0.24, 300, 0.04, -0.22, 0.24, 1.32, 0.06, True),
        "quaking_aspen":      (0.34, 0.88, 3, 0.25, 220, 0.28,  0.02, 0.04, 0.94, 0.10, True),
        "black_oak":          (0.30, 0.44, 3, 0.46, 285, 0.24,  0.02, 0.13, 1.12, 0.36, False),
        "white_alder":        (0.28, 0.54, 3, 0.38, 255, 0.28,  0.00, 0.08, 1.02, 0.28, False),
        "weeping_willow":     (0.28, 0.46, 3, 0.50, 275, 0.16, -0.34, 0.14, 0.78, 0.34, False),
        "japanese_red_maple": (0.24, 0.36, 3, 0.52, 255, 0.18, -0.06, 0.08, 0.98, 0.42, False),
        "savanna_acacia":     (0.42, 0.56, 3, 0.66, 280, 0.28,  0.02, 0.10, 1.24, 0.30, False),
        "red_mangrove":       (0.34, 0.56, 3, 0.44, 230, 0.22, -0.04, 0.10, 1.06, 0.30, False),
        "dead_standing_snag": (0.34, 0.84, 0, 0.26, 130, 0.10, -0.14, 0.14, 0.00, 0.22, True),
    }
    crown_start, trunk_top_frac, n_protos, crad_f, n_attr_b, photo_up, droop_w, flute_amp, bough_base, trunk_crook, excurrent = arch_table[species]
    crown_rad = H * crad_f * (1.0 - 0.16 * stress)
    n_attr = max(60, int(round(n_attr_b * dens)) // 2) if lod_bg else int(round(n_attr_b * dens))
    step_len = H * 0.048
    d_inf = H * (0.24 if excurrent else (0.50 if species == "savanna_acacia" else 0.35))
    d_kill = H * 0.082
    bough_scale_base = bough_base * (min(1.22, (H / 12.0) ** 0.35) if species == "ponderosa_pine" else min(1.42, (H / 8.2) ** 0.42))
    wind_mag = float(np.linalg.norm(wind_v))

    # 1. Order-0 Apical Trunk (bent physically by both local wind_vector_yup AND phototropic_gap_yup!)
    nodes_pos: list[np.ndarray] = []
    nodes_par: list[int] = []
    nodes_dir: list[np.ndarray] = []
    nodes_ord: list[int] = []

    n_trunk = 16 if excurrent else 9
    lean_az = float(rng.uniform(0.0, 2.0 * math.pi))
    trunk_pts = _integrate_elastica_trunk(
        origin, H, trunk_top_frac, r_base, n_trunk, trunk_crook, lean_az, wind_v, gap_v, species,
        snow_load_kg_m2=snow_load_kg_m2,
    )
    for i, p in enumerate(trunk_pts):
        nodes_pos.append(p)
        nodes_par.append(i - 1)
        nodes_dir.append(np.array([0.0, 1.0, 0.0], dtype=np.float32) if i == 0 else _norm(p - nodes_pos[i - 1]))
        nodes_ord.append(0)
    # Real elastic snow-load sag lowers branch droop parameter on conifers!
    E_L_sp, rho_sp = SPECIES_WOOD_MECH.get(species, (9.0e9, 480.0))
    if snow_load_kg_m2 > 0.0:
        droop_w -= min(0.45, (snow_load_kg_m2 * 9.81) / (E_L_sp * 1.2e-7) * 0.08 * (rho_sp / 480.0))

    # 2. Palubicki-Runions 3D Light-Competition Space Colonization
    attr = _sample_crown_attractors(species, H, crown_start, crown_rad, n_attr, origin, rng)
    hf = np.clip((attr[:, 1] - oy) / max(H, 1.0), 0.0, 1.2)
    if wind_mag > 1e-3:
        attr[:, 0] += wind_v[0] * H * 0.42 * (hf ** 1.35)
        attr[:, 2] += wind_v[2] * H * 0.42 * (hf ** 1.35)
        attr[:, 1] -= 0.12 * min(1.0, wind_mag) * H * hf
    if float(np.linalg.norm(gap_v)) > 1e-3:
        # Phototropic canopy reach shifts light buds toward adjacent canopy gap!
        attr[:, 0] += gap_v[0] * H * 0.26 * (hf ** 1.15)
        attr[:, 2] += gap_v[2] * H * 0.26 * (hf ** 1.15)
    alive_attr = np.ones(len(attr), dtype=bool)

    can_bud = [
        (nodes_pos[i][1] - oy >= H * (crown_start - 0.04)) if excurrent else (i >= n_trunk - 3)
        for i in range(len(nodes_pos))
    ]
    max_nodes = 140 if lod_bg else (440 if species != "dead_standing_snag" else 170)
    for _it in range(42):
        if not np.any(alive_attr) or len(nodes_pos) >= max_nodes:
            break
        P_nodes = np.asarray(nodes_pos, dtype=np.float32)
        bud_idx = np.nonzero(can_bud)[0]
        if len(bud_idx) == 0:
            break
        P_bud = P_nodes[bud_idx]
        A_act_idx = np.nonzero(alive_attr)[0]
        A_pos = attr[A_act_idx]

        diff = A_pos[:, None, :] - P_bud[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        nearest_local = np.argmin(dist2, axis=1)
        nearest_d = np.sqrt(dist2[np.arange(len(A_pos)), nearest_local])

        reached = nearest_d < d_kill
        if np.any(reached):
            alive_attr[A_act_idx[reached]] = False
        in_range = (~reached) & (nearest_d < d_inf)
        if not np.any(in_range):
            break

        pull_sum: dict[int, np.ndarray] = {}
        pull_cnt: dict[int, int] = {}
        for r_i in np.nonzero(in_range)[0]:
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
            p_dir = nodes_dir[g_node]
            lat_r = math.hypot(float(nodes_pos[g_node][0] - ox), float(nodes_pos[g_node][2] - oz))
            droop = droop_w * min(1.0, lat_r / max(crown_rad * 0.65, 0.5))
            gnarl = rng.normal(0.0, 0.14 + 0.08 * stress, size=3).astype(np.float32)
            step_dir = _norm(
                g_dir * 0.68
                + p_dir * (0.28 if nodes_ord[g_node] > 0 else 0.08)
                + np.array([wind_v[0] * 0.34 + gap_v[0] * 0.18, photo_up + droop, wind_v[2] * 0.34 + gap_v[2] * 0.18], dtype=np.float32)
                + gnarl
            )
            new_p = nodes_pos[g_node] + step_dir * step_len
            if new_p[1] < oy + H * 0.16:
                new_p[1] = oy + H * 0.16
            nodes_pos.append(new_p)
            nodes_par.append(g_node)
            nodes_dir.append(step_dir)
            is_fork = (nodes_ord[g_node] == 0) or (float(np.dot(step_dir, p_dir)) < 0.88)
            nodes_ord.append(min(3, nodes_ord[g_node] + (1 if is_fork else 0)))
            can_bud.append(True)
            new_added += 1
        if new_added == 0:
            break

    # 3. Borchert-Honda Hydraulic Pipe Model (bottom-up area conservation!)
    N = len(nodes_pos)
    children: list[list[int]] = [[] for _ in range(N)]
    for i in range(1, N):
        children[nodes_par[i]].append(i)

    pipe_exp = 2.35
    r_twig = 0.009 if species != "black_oak" else 0.012
    rads = np.full(N, r_twig, dtype=np.float32)
    for i in range(N - 1, -1, -1):
        if children[i]:
            rads[i] = max(r_twig, sum(float(rads[c]) ** pipe_exp for c in children[i]) ** (1.0 / pipe_exp))
    pipe_scale = r_base / max(float(rads[0]), 1e-4)
    rads = np.clip(rads * pipe_scale, 0.008, r_base * 1.15)
    for i in range(n_trunk):
        f = i / float(max(1, n_trunk - 1))
        flare = 1.0 + (0.95 if species == "coast_redwood" else 0.62) * math.exp(-f * 7.5)
        rads[i] = max(float(rads[i]), r_base * (1.0 - 0.80 * f) * 0.85) * flare
    # Taper blunt terminal wooden sticks into fine twigs (zero chopped pipe ends!)
    tip_cap = 0.005 if species == "dead_standing_snag" else 0.007
    for i in range(n_trunk, N):
        if not children[i]:
            rads[i] = min(float(rads[i]), tip_cap)
            p_idx = nodes_par[i]
            if p_idx >= n_trunk:
                rads[p_idx] = min(float(rads[p_idx]), 0.022)

    # 4. Sweep Smooth Bark-UV Tubes + Root Buttresses (or Hydrotropic Aerial Stilt Prop Roots for Red Mangrove!)
    pos_chunks, nrm_chunks, uv_chunks, col_chunks, idx_chunks = [], [], [], [], []
    v_offset = 0

    def push_tube(P, Nm, U, C, I):
        nonlocal v_offset
        pos_chunks.append(P); nrm_chunks.append(Nm); uv_chunks.append(U); col_chunks.append(C); idx_chunks.append(I + v_offset)
        v_offset += len(P)

    wood_tint = (0.76, 0.75, 0.72) if species == "dead_standing_snag" else (1.0, 1.0, 1.0)
    visited = [False] * N
    for i in range(n_trunk):
        visited[i] = True
    has_disp = (not lod_bg) and (bark_height_map is not None) and (bark_fissure_mm > 0.0)
    trunk_sides = 8 if lod_bg else (52 if (has_disp and hero_detail) else (24 if has_disp else 14))
    trunk_sub = 0 if lod_bg else (60 if (has_disp and hero_detail) else (30 if has_disp else 0))
    trunk_disp_m = (
        min(0.022 if hero_detail else 0.018, r_base * (0.075 if hero_detail else 0.065), (bark_fissure_mm / 1000.0) * (1.05 if hero_detail else 0.85))
        if has_disp
        else 0.0
    )
    moss_str = float(np.clip((soil_moisture - 0.35) * 1.4, 0.0, 0.95)) if (not lod_bg and species != "dead_standing_snag") else 0.0
    lichen_str = 0.72 if (not lod_bg and species in ("ponderosa_pine", "incense_cedar", "dead_standing_snag")) else 0.0
    push_tube(*_sweep_tube(
        np.asarray(nodes_pos[:n_trunk], dtype=np.float32), rads[:n_trunk], n_sides=trunk_sides,
        uv_u_scale=max(1.0, round(2.0 * math.pi * r_base / 0.90)), uv_v_scale=0.58,
        flute_amp=flute_amp, flute_n=float(rng.integers(5, 8)), flute_phase=float(rng.uniform(0.0, 2.0 * math.pi)),
        ao_base=0.66, tint_rgb=wood_tint,
        bark_height_map=(bark_height_map if has_disp else None),
        bark_disp_m=trunk_disp_m,
        n_sub=trunk_sub,
        root_flare_lobes=(not lod_bg),
        char_h_m=float(char_h_m),
        moss_strength=moss_str,
        wolf_lichen_strength=lichen_str,
        y_ground=y_ground,
    ))

    if species == "red_mangrove":
        # Genuine hydrotropic arching intertidal aerial stilt prop roots (Rhizophora mangle)!
        n_prop = 0 if lod_bg else 16
        for pi in range(n_prop):
            az = pi * 2.39996 + float(rng.uniform(-0.22, 0.22))
            att_h = float(rng.uniform(0.55, min(2.1, H * 0.30)))
            reach = att_h * float(rng.uniform(0.85, 1.45)) + r_base * 1.4
            ca, sa = math.cos(az), math.sin(az)
            r_pts = []
            r_rads = []
            for s_i in range(9):
                sf = s_i / 8.0
                rr_out = r_base * 0.65 + reach * math.sin(sf * math.pi * 0.5)
                # Arch outward then plunge vertically into tidal mud/water!
                yy_r = oy + att_h * ((1.0 - sf) ** 1.45) - 0.35 * (sf ** 2.2)
                r_pts.append(np.array([ox + ca * rr_out, yy_r, oz + sa * rr_out], np.float32))
                r_rads.append(max(0.022, r_base * 0.24 * (1.0 - 0.35 * sf)))
            push_tube(*_sweep_tube(np.asarray(r_pts, np.float32), np.asarray(r_rads, np.float32), n_sides=8, uv_u_scale=1.0, uv_v_scale=1.0, ao_base=0.56))
    else:
        # Gnarled 3D surface buttress root flares (dramatic massive buttresses for Coast Redwood!)
        n_butt = 0 if lod_bg else (int(rng.integers(6, 9)) if species == "coast_redwood" else int(rng.integers(4, 7)))
        butt_base_az = float(rng.uniform(0.0, 2.0 * math.pi))
        for bi in range(n_butt):
            az = butt_base_az + bi * (2.0 * math.pi / n_butt) + float(rng.uniform(-0.32, 0.32))
            b_len = r_base * float(rng.uniform(2.8, 4.4) if species == "coast_redwood" else rng.uniform(2.2, 3.6))
            b_h0 = r_base * float(rng.uniform(2.0, 3.2) if species == "coast_redwood" else rng.uniform(1.4, 2.4))
            b_r0 = r_base * float(rng.uniform(0.36, 0.52))
            bend_a = float(rng.uniform(-0.32, 0.32))
            r_pts, r_rads = [], []
            for s_i in range(5):
                sf = s_i / 4.0
                ang_s = az + bend_a * (sf ** 1.4)
                rad_out = r_base * 0.55 + sf * b_len
                y_r = oy + b_h0 * ((1.0 - sf) ** 1.95) - 0.12 * (sf ** 1.5)
                r_pts.append(np.array([ox + math.cos(ang_s) * rad_out, y_r, oz + math.sin(ang_s) * rad_out], dtype=np.float32))
                r_rads.append(max(0.022, b_r0 * ((1.0 - 0.78 * sf) ** 1.15)))
            push_tube(*_sweep_tube(np.asarray(r_pts, np.float32), np.asarray(r_rads, np.float32), n_sides=6, uv_u_scale=1.0, uv_v_scale=0.9, ao_base=0.58, tint_rgb=wood_tint))

    # Extract maximal Chaikin-smoothed branch chains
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
        if (not lod_bg) and len(c_pts) >= 3 and float(c_rads[0]) > 0.032:
            sp, sr = [c_pts[0]], [c_rads[0]]
            for ci in range(len(c_pts) - 1):
                p_a, p_b, r_a, r_b = c_pts[ci], c_pts[ci + 1], c_rads[ci], c_rads[ci + 1]
                if ci > 0:
                    sp.append(0.75 * p_a + 0.25 * p_b); sr.append(0.75 * r_a + 0.25 * r_b)
                if ci < len(c_pts) - 2:
                    sp.append(0.25 * p_a + 0.75 * p_b); sr.append(0.25 * r_a + 0.75 * r_b)
            sp.append(c_pts[-1]); sr.append(c_rads[-1])
            c_pts = np.asarray(sp, dtype=np.float32)
            c_rads = np.asarray(sr, dtype=np.float32)
        n_s = 4 if lod_bg else (7 if float(c_rads[0]) > 0.060 else (5 if float(c_rads[0]) > 0.028 else 4))
        push_tube(*_sweep_tube(c_pts, c_rads, n_sides=n_s, uv_u_scale=1.0, uv_v_scale=0.88, ao_base=0.64, tint_rgb=wood_tint))

    # 5. Botanical Foliage Bough Placement along Colonized Terminal & Mid-Crown Shoots!
    boughs: list[tuple[int, list[float], list[float], float]] = []
    if n_protos > 0:
        for i in range(n_trunk, N):
            p = nodes_pos[i]
            d = nodes_dir[i]
            h_u = float(np.clip((p[1] - oy - H * crown_start) / max(H * (1.0 - crown_start), 0.5), 0.0, 1.0))
            is_tip = len(children[i]) == 0
            if species == "ponderosa_pine":
                n_cl = 2 if is_tip else (1 if len(children[i]) <= 1 else 0)
                # Height-tiered palette selection: deep cool shade inside/low -> bright sunlit olive upper/outer
                if h_u < 0.32:
                    p_lo, p_hi = 0, 2
                elif h_u < 0.70:
                    p_lo, p_hi = 2, 4
                else:
                    p_lo, p_hi = 4, 6
                for ci_b in range(n_cl):
                    j_dir = _norm(np.array([
                        float(d[0]) + float(rng.uniform(-0.62, 0.62)),
                        float(rng.uniform(0.06, 0.24)),
                        float(d[2]) + float(rng.uniform(-0.62, 0.62)),
                    ], np.float32))
                    # Offset companion pads slightly backward/laterally along the horizontal limb plane
                    off_d = -0.26 * ci_b if ci_b > 0 else float(rng.uniform(-0.08, 0.14))
                    j_pos = p + j_dir * off_d
                    scl = bough_scale_base * float(rng.uniform(0.98, 1.42)) * (1.08 - 0.15 * h_u)
                    boughs.append((int(rng.integers(p_lo, p_hi)), j_pos.tolist(), _bough_quat_from_dir(j_dir, rng, roll_jitter=0.22), scl))
            elif species in ("incense_cedar", "coast_redwood"):
                n_cl = 2 if is_tip else (1 if len(children[i]) <= 1 else 0)
                for _ in range(n_cl):
                    j_dir = _norm(d + np.array([float(rng.uniform(-0.48, 0.48)), float(rng.uniform(-0.22, 0.14)), float(rng.uniform(-0.48, 0.48))], np.float32))
                    j_pos = p + j_dir * float(rng.uniform(-0.14, 0.18))
                    scl = bough_scale_base * 1.14 * float(rng.uniform(0.92, 1.30)) * (1.08 - 0.22 * h_u)
                    boughs.append((int(rng.integers(0, n_protos)), j_pos.tolist(), _bough_quat_from_dir(j_dir, rng), scl))
            elif species == "weeping_willow":
                # Hanging curtains drape vertically downward from outer arching crown branches!
                if is_tip or (len(children[i]) == 1 and (i % 2 == 0)):
                    # Keep willow curtain aligned upright (local -Z = horizontal outward, so hanging -Y curtains point straight down!)
                    h_dir = _norm(np.array([d[0] + float(rng.uniform(-0.3, 0.3)), 0.05, d[2] + float(rng.uniform(-0.3, 0.3))], np.float32))
                    scl = bough_scale_base * float(rng.uniform(0.76, 1.18))
                    boughs.append((int(rng.integers(0, n_protos)), p.tolist(), _bough_quat_from_dir(h_dir, rng, roll_jitter=0.12), scl))
            elif species == "savanna_acacia":
                # Flat horizontal umbrella plates strictly across upper table crown!
                if is_tip or (len(children[i]) == 1 and h_u > 0.55):
                    h_dir = _norm(np.array([d[0] + float(rng.uniform(-0.4, 0.4)), 0.08, d[2] + float(rng.uniform(-0.4, 0.4))], np.float32))
                    scl = bough_scale_base * float(rng.uniform(1.05, 1.48))
                    boughs.append((int(rng.integers(0, n_protos)), p.tolist(), _bough_quat_from_dir(h_dir, rng, roll_jitter=0.18), scl))
            else:
                n_cl = 2 if is_tip else (1 if len(children[i]) <= 1 else 0)
                for _ in range(n_cl):
                    j_dir = _norm(d + np.array([float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.0, 0.30)), float(rng.uniform(-0.35, 0.35))], np.float32))
                    scl = bough_scale_base * float(rng.uniform(0.88, 1.28)) * (1.02 - 0.16 * h_u)
                    boughs.append((int(rng.integers(0, n_protos)), p.tolist(), _bough_quat_from_dir(j_dir, rng), scl))

        # Horizontal pine trunk-whorl boughs fill hollow interior trunk gaps while keeping lower 40% bare!
        if species == "ponderosa_pine":
            for wi in range(n_trunk):
                wp = nodes_pos[wi]
                if wp[1] - oy < H * crown_start:
                    continue
                h_u = float(np.clip((wp[1] - oy - H * crown_start) / max(H * (1.0 - crown_start), 0.5), 0.0, 1.0))
                p_lo, p_hi = (0, 2) if h_u < 0.38 else (2, 4)
                for k_w in range(2):
                    az_w = wi * 2.399963 + k_w * math.pi + float(rng.uniform(-0.28, 0.28))
                    w_dir = _norm(np.array([math.cos(az_w), float(rng.uniform(0.04, 0.20)), math.sin(az_w)], np.float32))
                    w_pos = wp + w_dir * float(rng.uniform(0.20, 0.48))
                    w_scl = bough_scale_base * max(0.76, 1.16 - 0.26 * h_u)
                    boughs.append((int(rng.integers(p_lo, p_hi)), w_pos.tolist(), _bough_quat_from_dir(w_dir, rng, roll_jitter=0.20), w_scl))

        # Apex rosette for excurrent conifers
        if species in ("ponderosa_pine", "incense_cedar", "coast_redwood"):
            apex = nodes_pos[n_trunk - 1]
            n_ap = 8 if species == "ponderosa_pine" else 6
            for k_ap in range(n_ap):
                az = k_ap * 2.39996 + float(rng.uniform(-0.2, 0.2))
                ap_dir = _norm(np.array([0.62 * math.cos(az), 0.72, 0.62 * math.sin(az)], np.float32))
                ap_p = apex + np.array([0.16 * math.cos(az), -0.28 + 0.11 * k_ap, 0.16 * math.sin(az)], np.float32)
                boughs.append((int(rng.integers(0, n_protos)), ap_p.tolist(), _bough_quat_from_dir(ap_dir, rng), bough_scale_base * float(rng.uniform(0.85, 1.18))))

    return SpeciesTreeMesh(
        species=species, height_m=H, dbh_m=dbh_m,
        wood_pos=np.concatenate(pos_chunks, axis=0),
        wood_nrm=np.concatenate(nrm_chunks, axis=0),
        wood_uv=np.concatenate(uv_chunks, axis=0),
        wood_col=np.concatenate(col_chunks, axis=0),
        wood_idx=np.concatenate(idx_chunks, axis=0),
        boughs=boughs,
        bark_key=bark_key,
        foliage_key=fol_key,
    )
