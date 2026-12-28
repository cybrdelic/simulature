"""Millimetre-scale *Pinus ponderosa* organs: fascicles, winter bud, ovulate cone, and their PBR maps.

Every organ is attached at the local origin and grows along +Y (metres). Fascicles sag toward local -Z.

Invariants: outward winding, finite unit normals, UVs in [0, 1], v = 0 at the organ base (bottom image row), and
deterministic output for a given seed. Only `build_ponderosa_organ_library` writes files.

Known simplifications
  * A needle is a closed three-sided prism; its curved back is carried by the shading normals, not the silhouette.
  * Real stomata sit about 0.1 mm apart along a row. The maps resolve 0.4 mm along the needle, so wax rows are drawn as
    broken dashes. Map amplitudes (wax, resin, wood colours) are chosen by hand; only the needle base R and T are PROSPECT-D.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from simulature.flora.leaf_physics import (
    GOLDEN_ANGLE,
    LeafOpticalTraits,
    prospect_d_subcuticle_optics,
)

PONDEROSA_COHORTS: tuple[tuple[str, LeafOpticalTraits], ...] = (
    ("yr1_sunlit", LeafOpticalTraits(2.1, 48.0, 11.5, 0.0, 0.02, 6.2, 1.15, 0.0, 0.024, 0.022)),
    ("yr2_mature", LeafOpticalTraits(2.3, 66.0, 14.0, 0.0, 0.06, 5.8, 1.28, 0.0, 0.022, 0.026)),
    ("yr3_shaded", LeafOpticalTraits(2.4, 78.0, 15.5, 0.0, 0.14, 5.4, 1.42, 0.0, 0.020, 0.028)),
    ("yr4_senesc", LeafOpticalTraits(2.4,  8.0,  9.5, 0.0, 1.35, 4.2, 1.85, 0.0, 0.012, 0.028)),
)
VARIANTS_PER_COHORT = 5

_NEEDLE_LENGTH_M = {
    "yr1_sunlit": (0.145, 0.185),
    "yr2_mature": (0.175, 0.220),
    "yr3_shaded": (0.165, 0.210),
    "yr4_senesc": (0.155, 0.195),
}
_SHEATH_LENGTH_M = {
    "yr1_sunlit": (0.0105, 0.0128),
    "yr2_mature": (0.0085, 0.0108),
    "yr3_shaded": (0.0068, 0.0090),
    "yr4_senesc": (0.0055, 0.0074),
}
_NEEDLE_WIDTH = 0.00145          # chord of the abaxial back
_NEEDLE_DEPTH = 0.00084          # keel to back; equals the radius of the 120 deg sector with that chord
_NEEDLE_ROOT_Y = 0.006

_BUD_LENGTH, _BUD_RADIUS, _BUD_SCALES = 0.016, 0.0048, 24
_CONE_LENGTH, _CONE_RADIUS, _CONE_SCALES = 0.098, 0.032, 88

_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])

Part = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # pos, nrm, uv, idx


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _grid_tris(rows: int, cols: int) -> np.ndarray:
    """Triangles of a row-major `rows x cols` vertex grid."""
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    return np.concatenate([np.stack([a, a + 1, a + cols + 1], -1), np.stack([a, a + cols + 1, a + cols], -1)])


def _orient(pos: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> np.ndarray:
    """Flip triangles whose geometric normal opposes the mean `outward` hint of their corners."""
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    flip = (fn * outward[tri].sum(axis=1)).sum(axis=1) < 0.0
    return np.where(flip[:, None], tri[:, ::-1], tri)


def _smooth_normals(pos: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> np.ndarray:
    """Area-weighted normals, shared between coincident vertices so UV seams do not shade."""
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    _, weld = np.unique(np.round(pos * 1e7).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    acc = np.zeros((int(weld.max()) + 1, 3))
    for k in range(3):
        np.add.at(acc, weld[tri[:, k]], fn)
    n = acc[weld]
    bad = np.linalg.norm(n, axis=1) < 1e-16
    n[bad] = outward[bad]
    return _unit(n)


def _part(pos: np.ndarray, uv: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> Part:
    tri = _orient(pos, tri, outward)
    return pos, _smooth_normals(pos, tri, outward), uv, tri


def _merge(parts: list[Part]) -> dict[str, np.ndarray]:
    """Concatenate parts into contract arrays and verify them."""
    offset = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    mesh = {
        "pos": np.concatenate([p[0] for p in parts]).astype(np.float32),
        "nrm": np.concatenate([p[1] for p in parts]).astype(np.float32),
        "uv": np.clip(np.concatenate([p[2] for p in parts]), 0.0, 1.0).astype(np.float32),
        "idx": np.concatenate([p[3] + o for p, o in zip(parts, offset)]).reshape(-1).astype(np.uint32),
    }
    if not all(np.isfinite(mesh[k]).all() for k in ("pos", "nrm", "uv")):
        raise ValueError("Non-finite organ geometry")
    if np.abs(np.linalg.norm(mesh["nrm"], axis=1) - 1.0).max() > 1e-3:
        raise ValueError("Organ normals are not unit length")
    return mesh


# ---------------------------------------------------------------------------
# Fascicle
# ---------------------------------------------------------------------------

def _sheath(rng: np.random.Generator, length: float) -> Part:
    """Papery bract sheath: 10 sides, 5 rings (80 triangles) with one stepped collar below a ragged rim."""
    sides = 10
    frac = np.array([0.0, 0.55, 0.76, 0.84, 1.0])
    radius = np.array([1.12, 1.02, 1.06, 0.94, 0.88]) * 1e-3
    a = np.arange(sides + 1) * (2.0 * math.pi / sides)
    flute = 1.0 + 0.035 * np.where(np.arange(sides + 1) % 2 == 0, 1.0, -1.0)
    ragged = rng.uniform(-0.0014, 0.0002, sides)
    ragged = np.append(ragged, ragged[0])
    y = frac[:, None] * length + (frac == 1.0)[:, None] * ragged
    r = radius[:, None] * flute
    pos = np.stack([r * np.cos(a), y, r * np.sin(a)], -1).reshape(-1, 3)
    uv = np.stack(np.broadcast_arrays(np.arange(sides + 1) / sides, frac[:, None]), -1).reshape(-1, 2)
    return _part(pos, uv, _grid_tris(len(frac), sides + 1), pos * np.array([1.0, 0.0, 1.0]))


def _needle(rng: np.random.Generator, azimuth: float, length: float, sheath_len: float) -> Part:
    """One needle: 6 axial segments of a triangular section plus an apex (39 triangles).

    The axis stays parallel to the sheath until it clears the rim, then splays and sags. Direction is integrated at unit
    speed, so `length` is the true arc length.
    """
    s = np.linspace(0.0, length, 193)
    s_exit = sheath_len - _NEEDLE_ROOT_Y + 0.0005
    free = np.clip((s - s_exit) / (length - s_exit), 0.0, 1.0)
    bend = np.clip((s - s_exit) / (0.12 * length), 0.0, 1.0)
    # Organic real needle splay (6-20 deg), wider gravity sag variation (0.12-0.38), plus gentle lateral bend/sweep!
    splay = math.radians(rng.uniform(6.0, 20.0)) * bend * bend * (3.0 - 2.0 * bend)
    sag = rng.uniform(0.12, 0.38) * (free ** rng.uniform(1.35, 1.85))
    lat_bend = rng.uniform(-0.14, 0.14) * (free ** 1.6)
    radial = math.cos(azimuth) * _X + math.sin(azimuth) * _Z
    tangent_lat = -math.sin(azimuth) * _X + math.cos(azimuth) * _Z
    direction = _unit(
        np.cos(splay)[:, None] * _Y
        + np.sin(splay)[:, None] * radial
        + lat_bend[:, None] * tangent_lat
        - sag[:, None] * _Z
    )

    # The section is centred on its centroid; this offset puts the keels just off the sheath axis
    start = _NEEDLE_ROOT_Y * _Y + radial * (0.85 * 2.0 / 3.0 * _NEEDLE_DEPTH + 0.00006)
    steps = 0.5 * (direction[1:] + direction[:-1]) * (length / (len(s) - 1))
    axis = start + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])

    ring_f = np.array([0.0, s_exit / length, 0.27, 0.47, 0.67, 0.85, 0.96])
    ring_k = np.array([0.85, 0.90, 1.0, 1.0, 0.97, 0.80, 0.42])
    at = np.rint(ring_f * (len(s) - 1)).astype(int)
    twist = math.radians(rng.uniform(15.0, 38.0)) * (1.0 if rng.random() < 0.5 else -1.0) * free[at]

    pos, nrm, uv = [], [], []
    back = radial
    c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
    for i, k, tw in zip(at, ring_k, twist):
        t = direction[i]
        back = _unit(back - t * float(back @ t))  # parallel transport of the untwisted frame
        side = np.cross(t, back)
        b = back * math.cos(tw) + side * math.sin(tw)
        l = np.cross(t, b)
        hw, d = 0.5 * _NEEDLE_WIDTH * k, _NEEDLE_DEPTH * k
        keel = axis[i] - b * (2.0 / 3.0 * d)
        left, right = axis[i] + b * (d / 3.0) - l * hw, axis[i] + b * (d / 3.0) + l * hw
        n_right, n_left = _unit(d * l - hw * b), _unit(-d * l - hw * b)
        pos += [left, right, right, keel, keel, left]
        nrm += [c50 * b - s50 * l, c50 * b + s50 * l, n_right, n_right, n_left, n_left]
        uv += [[u, s[i] / length] for u in (0.0, 0.5, 0.5, 0.75, 0.75, 1.0)]

    rings = len(at)
    tris = []
    for f in range(3):
        for r in range(rings - 1):
            a = 6 * r + 2 * f
            tris += [[a, a + 1, a + 7], [a, a + 7, a + 6]]
        a = 6 * (rings - 1) + 2 * f
        tris.append([a, a + 1, 6 * rings + f])
        pos.append(axis[-1])
        nrm.append(_unit(nrm[a] + nrm[a + 1] + 0.5 * direction[-1]))
        uv.append([0.25 + (0.0, 0.375, 0.625)[f], 1.0])
    pos, nrm, uv, tri = np.array(pos), np.array(nrm), np.array(uv), np.array(tris)
    return pos, nrm, uv, _orient(pos, tri, nrm)


def _fascicle(rng: np.random.Generator, cohort: str) -> dict:
    sheath_len = float(rng.uniform(*_SHEATH_LENGTH_M[cohort]))
    base = float(rng.uniform(*_NEEDLE_LENGTH_M[cohort]))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    lo, hi = 0.135, 0.230
    needles = _merge([
        _needle(rng, phase + k * 2.0 * math.pi / 3.0 + float(rng.uniform(-0.18, 0.18)), float(np.clip(base * rng.uniform(0.93, 1.06), lo, hi)), sheath_len)
        for k in range(3)
    ])
    sheath = _merge([_sheath(rng, sheath_len)])
    return {
        "cohort": cohort,
        **{f"needle_{k}": v for k, v in needles.items()},
        **{f"sheath_{k}": v for k, v in sheath.items()},
    }


# ---------------------------------------------------------------------------
# Winter bud
# ---------------------------------------------------------------------------

def _lathe(y: np.ndarray, r: np.ndarray, sides: int, u: tuple[float, float], v: tuple[float, float]) -> Part:
    a = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    ca, sa = np.cos(a), np.sin(a)
    ca[-1], sa[-1] = ca[0], sa[0]
    pos = np.stack([r[:, None] * ca, np.broadcast_to(y[:, None], (len(y), sides + 1)), r[:, None] * sa], -1).reshape(-1, 3)
    uu = np.broadcast_to(np.linspace(*u, sides + 1), (len(y), sides + 1))
    vv = np.broadcast_to(np.linspace(*v, len(y))[:, None], uu.shape)
    return _part(pos, np.stack([uu, vv], -1).reshape(-1, 2), _grid_tris(len(y), sides + 1), pos * np.array([1.0, 0.0, 1.0]))


def _build_bud(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Ovoid core under 24 imbricate scales.

    Scales follow the genetic spiral with a 0.45 mm rise, for which the 5- and 8-neighbours are the two closest at the
    maximum radius, i.e. (5, 8) contact parastichies.
    """
    knots_t = np.array([0.0, 0.10, 0.22, 0.34, 0.48, 0.62, 0.76, 0.88, 0.96, 1.0])
    knots_r = np.array([2.7, 3.6, 4.05, 4.10, 3.75, 3.05, 2.10, 1.15, 0.45, 0.03]) * 1e-3
    parts = [_lathe(knots_t * _BUD_LENGTH * 0.985, knots_r, 12, (0.32, 0.68), (0.04, 0.28))]

    rows = np.array([0.0, 0.38, 0.74])
    lift = np.array([-0.05, 0.30, 0.50]) * 1e-3
    half = np.array([0.88, 1.0, 0.64])
    tri = np.concatenate([_grid_tris(3, 3), [[6, 7, 9], [7, 8, 9]]])
    for i in range(_BUD_SCALES):
        t0 = 0.012 + i * 0.00045 / _BUD_LENGTH
        span = 0.33 * float(rng.uniform(0.95, 1.0))
        az = i * GOLDEN_ANGLE + float(rng.uniform(-0.04, 0.04))
        ha = math.radians(36.0) * (1.0 + 0.5 * t0) * half
        t = np.append(np.repeat(t0 + rows * span, 3), t0 + span)
        ang = az + np.append((ha[:, None] * np.array([-1.0, 0.0, 1.0])).ravel(), 0.0)
        off = np.append((lift[:, None] - np.array([0.18e-3, 0.0, 0.18e-3])).ravel(), 0.55e-3)
        r = np.interp(t, knots_t, knots_r) + off * np.clip((1.0 - t) / 0.25 + 0.12, 0.0, 1.0)  # scales close over the apex
        pos = np.stack([r * np.cos(ang), t * _BUD_LENGTH, r * np.sin(ang)], -1)
        uv = np.stack([np.append(np.tile([0.0, 0.5, 1.0], 3), 0.5), np.append(np.repeat(rows, 3), 1.0)], -1)
        parts.append(_part(pos, uv, tri, pos * np.array([1.0, 0.0, 1.0]) + 0.001 * _Y))
    return _fit(parts, _BUD_LENGTH, _BUD_RADIUS)


def _fit(parts: list[Part], length: float, radius: float) -> dict[str, np.ndarray]:
    """Scale parts so the top and the widest point meet the stated dimensions, with matching normals."""
    pos = np.concatenate([p[0] for p in parts])
    k_r = radius / float(np.hypot(pos[:, 0], pos[:, 2]).max())
    k = np.array([k_r, length / float(pos[:, 1].max()), k_r])
    return _merge([(p * k, _unit(n / k), uv, tri) for p, n, uv, tri in parts])


# ---------------------------------------------------------------------------
# Ovulate cone
# ---------------------------------------------------------------------------

def _build_cone(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Woody rachis plus 88 separate wedge scales (16 triangles each).

    At the ~1 mm rise per scale and ~25-32 mm radius used here, the nearest lattice neighbours are 8 and 13 steps away
    on the golden-angle spiral, giving (8, 13) contact parastichies through the broad part of the cone.
    """
    core_y = np.array([0.0, 0.006, 0.020, 0.048, 0.076, 0.090])
    core_r = np.array([0.0030, 0.0036, 0.0080, 0.0088, 0.0050, 0.0008])
    parts = [_lathe(core_y, core_r, 8, (0.1, 0.9), (0.02, 0.18))]

    env_t = np.array([0.0, 0.10, 0.22, 0.36, 0.52, 0.68, 0.82, 0.92, 1.0])
    env_r = np.array([19.0, 26.0, 30.5, 32.0, 30.0, 25.0, 18.0, 12.0, 7.5]) * 1e-3
    keel_h, prickle_h = 0.0016, 0.0017

    half_tri = np.array([[0, 3, 2], [3, 4, 2], [4, 5, 2], [5, 1, 2]])  # over left, right, crest, ul, u_crest, ur
    for i in range(_CONE_SCALES):
        t = (i + 0.5) / _CONE_SCALES
        az = i * GOLDEN_ANGLE + float(rng.uniform(-0.025, 0.025))
        elev = math.radians(4.0 + 64.0 * t ** 1.1 + float(rng.uniform(-2.5, 2.5)))
        radial = math.cos(az) * _X + math.sin(az) * _Z
        out = math.cos(elev) * radial + math.sin(elev) * _Y
        up = math.cos(elev) * _Y - math.sin(elev) * radial
        lat = np.cross(up, out)

        r_env = float(np.interp(t, env_t, env_r))
        size = (0.34 + 0.66 * r_env / 0.032) * float(rng.uniform(0.95, 1.05))
        w, h = 0.0076 * size, 0.0044 * size
        r_rim = r_env - (keel_h + prickle_h) * size * math.cos(elev)
        rim = r_rim * radial + (0.010 + 0.080 * t) * _Y
        root_r = 0.0030
        root = root_r * radial + max(float(rim[1]) - (r_rim - root_r) * math.tan(elev), 0.005) * _Y

        left, right, top, bottom = rim - lat * w, rim + lat * w, rim + up * h, rim - up * h
        raised = rim + out * (keel_h * size)
        ul, ur = raised - lat * (0.28 * w), raised + lat * (0.28 * w)
        ut, ub = raised + up * (0.28 * h), raised - up * (0.28 * h)
        tip = raised + out * (prickle_h * size) + up * (0.0004 * size)

        # Smooth curved domed woody apophysis (higher transverse tessellation -> zero faceted wedges at 30 cm macro!)
        mid_l = 0.5 * (left + ul) + out * (0.38 * keel_h * size)
        mid_r = 0.5 * (right + ur) + out * (0.38 * keel_h * size)
        for crest, u_crest, sgn in ((top, ut, 1.0), (bottom, ub, -1.0)):
            mid_c = 0.5 * (crest + u_crest) + out * (0.42 * keel_h * size)
            mid_lc = 0.5 * (left + crest) + out * (0.28 * keel_h * size)
            mid_rc = 0.5 * (right + crest) + out * (0.28 * keel_h * size)
            body = np.stack([root, left, mid_lc, crest, mid_rc, right])
            parts.append(_part(
                body,
                np.array([[0.5, 0.02], [0.0, 0.38], [0.25, 0.44], [0.5, 0.48], [0.75, 0.44], [1.0, 0.38]]),
                np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]]),
                np.tile(sgn * up, (6, 1)),
            ))
            # 3-ring smooth domed apophysis face (outer rim -> mid dome -> umbo ridge)
            face_v = np.stack([left, mid_lc, crest, mid_rc, right, mid_l, mid_c, mid_r, ul, u_crest, ur])
            face_uv = np.array([
                [0.0, 0.75], [0.25, 0.75 + 0.16 * sgn], [0.5, 0.75 + 0.25 * sgn], [0.75, 0.75 + 0.16 * sgn], [1.0, 0.75],
                [0.18, 0.75], [0.5, 0.75 + 0.15 * sgn], [0.82, 0.75],
                [0.36, 0.75], [0.5, 0.75 + 0.07 * sgn], [0.64, 0.75],
            ])
            face_tri = np.array([
                [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 3], [3, 6, 7], [3, 7, 4],
                [5, 8, 6], [8, 9, 6], [6, 9, 10], [6, 10, 7],
            ])
            parts.append(_part(face_v, face_uv, face_tri, np.tile(out, (11, 1))))
        prickle = np.stack([ul, ut, ur, ub, tip])
        parts.append(_part(
            prickle, np.array([[0.36, 0.75], [0.5, 0.82], [0.64, 0.75], [0.5, 0.68], [0.5, 0.75]]),
            np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]), np.tile(out, (5, 1)),
        ))
    return _fit(parts, _CONE_LENGTH, _CONE_RADIUS)


# ---------------------------------------------------------------------------
# Textures. Arrays are indexed [v, u] with v ascending; `_save` flips rows so v = 0 is the bottom of the image.
# ---------------------------------------------------------------------------

def _uv_grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)


def _step(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _noise(rng: np.random.Generator, shape: tuple[int, int], sigma_v: float, sigma_u: float) -> np.ndarray:
    """Periodic Gaussian-filtered white noise (sigma in pixels), zero mean and unit variance."""
    fv = np.fft.fftfreq(shape[0])[:, None]
    fu = np.fft.rfftfreq(shape[1])[None, :]
    gain = np.exp(-2.0 * math.pi ** 2 * ((sigma_v * fv) ** 2 + (sigma_u * fu) ** 2))
    gain[0, 0] = 0.0
    n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * gain, s=shape)
    return n / max(float(n.std()), 1e-12)


def _mix(a: np.ndarray, b, w: np.ndarray) -> np.ndarray:
    return a + (np.asarray(b, np.float64) - a) * w[..., None]


def _normal_map(height_m: np.ndarray, du_m: float, dv_m: float) -> np.ndarray:
    """OpenGL tangent-space normals (+G toward +v) from a height field in metres and its pixel pitch."""
    gu = (np.roll(height_m, -1, axis=1) - np.roll(height_m, 1, axis=1)) / (2.0 * du_m)
    gv = np.gradient(height_m, dv_m, axis=0)
    return 0.5 + 0.5 * _unit(np.stack([-gu, -gv, np.ones_like(gu)], -1))


def _save(path: Path, data: np.ndarray, *, srgb: bool = False) -> None:
    from PIL import Image

    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite texture {path.name}")
    x = np.clip(data, 0.0, 1.0)
    if srgb:
        x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1.0 / 2.4) - 0.055)
    Image.fromarray(np.ascontiguousarray((x * 255.0).round().astype(np.uint8)[::-1])).save(path)


def _needle_maps(rng: np.random.Generator, traits: LeafOpticalTraits, cohort: str) -> dict[str, np.ndarray]:
    """Needle maps with exact spectral sub-cuticle PROSPECT-D reflectance `R_sub` (ZERO double-counted chalk!)."""
    w, h = 256, 512
    u, v = _uv_grid(w, h)
    _, refl_sub, tran, _, _, _ = prospect_d_subcuticle_optics(traits)
    refl = np.asarray(refl_sub, np.float64)
    tran = np.asarray(tran, np.float64)

    # 11 stomatal rows (micro-grooves in normal & roughness, subtle realistic 10% pale-green wax line — NO chalk paint!)
    centres = [0.07, 0.16, 0.25, 0.34, 0.43, 0.555, 0.62, 0.685, 0.815, 0.88, 0.945]
    dashes = _step(-0.55, 0.15, _noise(rng, (h, len(centres)), 1.1, 0.0))
    drift = 0.003 * _noise(rng, (h, len(centres)), 40.0, 0.0)
    row = np.zeros((h, w))
    groove = np.zeros((h, w))
    for k, c in enumerate(centres):
        line = np.exp(-(((u - c - drift[:, k:k + 1]) / 0.0065) ** 2))
        groove = np.maximum(groove, line)
        row = np.maximum(row, line * dashes[:, k:k + 1])
    row *= _step(0.03, 0.10, v) * (1.0 - _step(0.93, 0.98, v))

    margin = np.exp(-((np.minimum(np.minimum(u, 1.0 - u), np.abs(u - 0.5)) / 0.028) ** 2))
    keel = np.exp(-(((u - 0.75) / 0.030) ** 2))
    core = np.exp(-(((u - 0.25) / 0.13) ** 2))
    base = 1.0 - _step(0.02, 0.08, v)
    tip = _step(0.955, 0.985, v)
    mottle = 1.0 + 0.06 * _noise(rng, (h, w), 26.0, 10.0) + 0.035 * _noise(rng, (h, w), 14.0, 0.8)

    albedo = refl * np.clip(mottle, 0.75, 1.25)[..., None]
    # Subtle natural stomatal wax contrast (0.10 instead of chalky 0.42 bright grey paint!)
    albedo = _mix(albedo, (0.11, 0.16, 0.09), 0.10 * row)
    albedo = albedo * (1.0 - base[..., None] * (1.0 - np.array([0.62, 0.46, 0.36])))
    # Only senescing/weathered Year-4 needles get brown tips (eliminates pale fuzzy halo on healthy green tufts!)
    if cohort == "yr4_senesc":
        albedo = _mix(albedo, (0.28, 0.18, 0.08), 0.72 * tip)
    elif cohort == "yr3_shaded":
        albedo = _mix(albedo, (0.16, 0.12, 0.05), 0.22 * tip)

    # Path length: thin at the margins, thick at the keel and mid-back. Mean 1 keeps the map centred on PROSPECT T.
    thin = 1.0 + 0.45 * margin - 0.50 * keel - 0.22 * core
    thin /= thin.mean()
    transmittance = tran * (thin * (1.0 - 0.35 * row) * (1.0 - 0.70 * base))[..., None]
    transmittance = np.minimum(transmittance, np.maximum(0.0, 0.96 - albedo))  # R + T <= 1

    # Honor `traits.wax_roughness` directly (natural glossy conifer wax ~0.40-0.48 with rougher stomatal grooves!)
    smooth = float(traits.wax_roughness)
    rough = smooth + 0.03 * _noise(rng, (h, w), 6.0, 2.0)
    rough = rough + (0.72 - rough) * (0.65 * row)
    rough = np.clip(rough + 0.14 * base + (0.18 * tip if cohort == "yr4_senesc" else 0.0), 0.22, 0.95)

    # Perimeter 3.67 mm over 256 px, about 190 mm over 512 px. Serration is coarser than the real ~0.3 mm teeth.
    teeth = np.where(np.arange(h) % 4 < 2, 1.0, 0.0)[:, None]
    height = -11e-6 * groove + 4e-6 * row + 9e-6 * teeth * (margin + 0.6 * keel) + 1.4e-6 * _noise(rng, (h, w), 20.0, 0.9)
    return {
        "albedo": albedo, "transmittance": transmittance, "roughness": rough,
        "normal": _normal_map(height, 3.67e-3 / w, 0.190 / h),
    }


def _sheath_maps(rng: np.random.Generator) -> dict[str, np.ndarray]:
    n = 256
    u, v = _uv_grid(n, n)
    fray = 0.030 * _noise(rng, (1, n), 0.0, 1.6) + 0.020 * _noise(rng, (1, n), 0.0, 7.0)
    band = 4.0 * (v + 0.5 * fray)
    phase = band - np.floor(band)
    lip = _step(0.80, 0.97, phase)
    stria = 0.65 * _noise(rng, (n, n), 38.0, 0.9) + 0.35 * _noise(rng, (n, n), 12.0, 2.5)
    rim = _step(0.86, 0.95, v + fray)

    albedo = np.array([0.056, 0.036, 0.023]) * np.exp(0.22 * stria)[..., None]
    albedo = albedo * (1.0 - 0.45 * (1.0 - _step(0.0, 0.24, phase)))[..., None]
    albedo = _mix(albedo, (0.095, 0.074, 0.056), 0.42 * lip)
    albedo = _mix(albedo, (0.120, 0.100, 0.082), 0.72 * rim)
    rough = np.clip(0.80 + 0.06 * stria + 0.10 * rim + 0.05 * lip, 0.68, 0.96)
    height = 75e-6 * phase * (1.0 - _step(0.96, 1.0, phase)) + 10e-6 * stria
    return {"albedo": albedo, "roughness": rough, "normal": _normal_map(height, 7.9e-3 / n, 0.016 / n)}


def _bud_maps(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One bud scale fills the tile: resinous centre, pale fringed margin."""
    n = 256
    u, v = _uv_grid(n, n)
    across = np.abs(2.0 * u - 1.0)
    fray = 0.05 * _noise(rng, (n, n), 1.5, 5.0)
    fringe = np.maximum(_step(0.78, 0.94, across + fray), _step(0.88, 0.97, v + fray))
    stria = _noise(rng, (n, n), 24.0, 1.4)
    resin = _step(0.1, 1.1, _noise(rng, (n, n), 16.0, 12.0)) * (1.0 - fringe)

    albedo = _mix(np.broadcast_to(np.array([0.085, 0.030, 0.016]), (n, n, 3)), (0.215, 0.085, 0.036), _step(0.15, 0.85, v))
    albedo = albedo * np.exp(0.16 * stria)[..., None] * (1.0 - 0.18 * resin)[..., None]
    albedo = _mix(albedo, (0.50, 0.43, 0.34), 0.82 * fringe)
    rough = np.clip(0.38 - 0.10 * resin + 0.17 * fringe + 0.02 * stria * (1.0 - resin), 0.28, 0.55)
    height = 70e-6 * np.exp(-((across / 0.22) ** 2)) + 9e-6 * stria * (1.0 - 0.7 * resin) + 14e-6 * resin
    return {"albedo": albedo, "roughness": rough, "normal": _normal_map(height, 4.6e-3 / n, 5.2e-3 / n)}


def _cone_maps(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """v < 0.5: hidden scale blade (dark, fibrous). v > 0.5: rhomboid apophysis centred on the umbo at (0.5, 0.75)."""
    n = 512
    u, v = _uv_grid(n, n)
    p, q = 2.0 * u - 1.0, (v - 0.75) / 0.25
    rho = np.abs(p) + np.abs(q)
    face = _step(0.485, 0.505, v)

    fibre_blade = _noise(rng, (n, n), 42.0, 1.3)
    ring = _noise(rng, (1, 720), 0.0, 1.8)[0]
    angle = (np.arctan2(q, p) / (2.0 * math.pi) + 0.5) * 720.0
    fibre_face = np.interp(angle, np.arange(721), np.append(ring, ring[0])) * _step(0.10, 0.40, rho)
    fibre = fibre_blade * (1.0 - face) + fibre_face * face
    grain = _noise(rng, (n, n), 1.2, 1.2)
    weather = _noise(rng, (n, n), 34.0, 34.0)

    keel = np.exp(-((q / 0.085) ** 2)) * _step(0.24, 0.40, np.abs(p)) * face
    umbo = (1.0 - _step(0.20, 0.32, rho)) * face
    prickle = (1.0 - _step(0.03, 0.08, rho)) * face
    rim = _step(0.86, 1.0, rho) * face

    blade = _mix(np.broadcast_to(np.array([0.045, 0.024, 0.014]), (n, n, 3)), (0.150, 0.076, 0.040), _step(0.10, 0.46, v))
    albedo = _mix(blade, (0.185, 0.092, 0.044), face)
    albedo = albedo * np.exp((0.17 + 0.11 * face) * fibre + 0.05 * grain + 0.10 * weather)[..., None]
    albedo = _mix(albedo, (0.085, 0.048, 0.029), 0.45 * rim)
    albedo = _mix(albedo, (0.240, 0.195, 0.155), 0.62 * keel)
    albedo = _mix(albedo, (0.052, 0.028, 0.017), 0.88 * umbo)
    albedo = _mix(albedo, (0.230, 0.160, 0.100), 0.70 * prickle)
    rough = np.clip(0.70 + 0.04 * fibre + 0.10 * keel - 0.08 * umbo + 0.03 * grain, 0.45, 0.95)
    height = 180e-6 * keel - 220e-6 * umbo + 22e-6 * fibre + 6e-6 * grain
    return {"albedo": albedo, "roughness": rough, "normal": _normal_map(height, 15e-3 / n, 17e-3 / n)}


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

def build_ponderosa_organ_library(out_tex_dir: Path, seed: int = 747) -> dict:
    """Build every organ and write its maps to `out_tex_dir`.

    Returns `fascicles` (12, index = cohort * 3 + variant), `bud`, `cone`, `textures` (stem -> file name) and
    `optics_summary`. `R_lin` / `T_lin` there are the PROSPECT-D values; `albedo_mean_lin` / `transmittance_mean_lin`
    are the means of the painted maps, so the shift caused by wax, base and tip painting is visible.
    """
    out = Path(out_tex_dir)
    out.mkdir(parents=True, exist_ok=True)
    textures: dict[str, str] = {}

    def write(prefix: str, maps: dict[str, np.ndarray]) -> None:
        for kind, data in maps.items():
            name = f"{prefix}_{kind}.png"
            _save(out / name, data, srgb=kind in ("albedo", "transmittance"))
            textures[f"{prefix}_{kind}"] = name

    fascicles, optics = [], {}
    for ci, (cohort, traits) in enumerate(PONDEROSA_COHORTS):
        for vi in range(VARIANTS_PER_COHORT):
            fascicles.append(_fascicle(np.random.default_rng([seed, 1, ci, vi]), cohort))
        maps = _needle_maps(np.random.default_rng([seed, 2, ci]), traits, cohort)
        write(f"needle_{cohort}", maps)
        refl_tot, refl_sub, tran, _, _, ralf = prospect_d_subcuticle_optics(traits)
        optics[cohort] = {
            "R_lin": [float(c) for c in refl_tot],
            "R_subcuticle_lin": [float(c) for c in refl_sub],
            "T_lin": [float(c) for c in tran],
            "ralf_lin": [float(c) for c in ralf],
            "roughness_mean": float(maps["roughness"].mean()),
            "albedo_mean_lin": [float(c) for c in maps["albedo"].mean(axis=(0, 1))],
            "transmittance_mean_lin": [float(c) for c in maps["transmittance"].mean(axis=(0, 1))],
        }
    write("sheath", _sheath_maps(np.random.default_rng([seed, 3])))
    write("bud", _bud_maps(np.random.default_rng([seed, 4])))
    write("cone", _cone_maps(np.random.default_rng([seed, 5])))
    return {
        "fascicles": fascicles,
        "bud": _build_bud(np.random.default_rng([seed, 6])),
        "cone": _build_cone(np.random.default_rng([seed, 7])),
        "textures": textures,
        "optics_summary": optics,
    }


__all__ = ["PONDEROSA_COHORTS", "VARIANTS_PER_COHORT", "build_ponderosa_organ_library"]
