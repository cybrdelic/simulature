"""Collision-Free 6-Perspective Camera Rig Planner for Real-Scale (1:1 m) Living Biomes.

Computes 6 physically grounded cameras directly from the simulated geomorphology, hydrology,
and living plant inventory so every biome is visually audited both at macro watershed scale
AND standing right INSIDE the biome at human eye height (`1.45-1.65 m`) and ground macro (`0.92 m`):
  1. `aerial_overview`   — Macro geomorphology, watershed drainage & ecological zonation
  2. `midslope_vista`    — Elevated mid-slope landscape showing canopy strata & refractive water
  3. `inside_eye_level_a`— Standing INSIDE the biome (`1.45 m`) looking along a clear interior corridor
  4. `inside_eye_level_b`— Standing INSIDE the biome (`1.65 m`) beside the creek/shore/arroyo/feature
  5. `canopy_upward`     — Looking upward (`+35 deg`) from inside the biome into backlit foliage/trunks
  6. `ground_macro`      — Low `0.92 m` close-up auditing root grounding, litter, rock & understory
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraShot:
    key: str
    label: str
    pos_yup: tuple[float, float, float]
    target_yup: tuple[float, float, float]
    focal_mm: float = 34.0
    spp: int = 16
    weather_cmd: str | None = None
    cloud_cover_override: float | None = None


def _sky_hash21_from_scaled_f32(x_scaled: np.float32, y_scaled: np.float32) -> float:
    """Finish `marine_atmosphere.glsl:skyHash21` from pre-scaled `p * vec2(123.34, 456.21)`."""
    lx = np.float32(x_scaled - np.floor(x_scaled))
    ly = np.float32(y_scaled - np.floor(y_scaled))
    dot_v = np.float32(lx * np.float32(lx + np.float32(45.32)) + ly * np.float32(ly + np.float32(45.32)))
    qx = np.float32(lx + dot_v)
    qy = np.float32(ly + dot_v)
    prod = np.float32(qx * qy)
    return float(np.float32(prod - np.floor(prod)))


def _frustum_hits_sky_hash_cliff(
    pos: tuple[float, float, float],
    tgt: tuple[float, float, float],
    focal_mm: float = 26.0,
    aspect: float = 1.6,
    cloud_y_range: tuple[float, float] = (396.0, 510.0),
) -> bool:
    """Detect whether the camera sky frustum crosses any float32 FMA/CSE lattice cliff in `skyHash21`."""
    p = np.asarray(pos, dtype=np.float64)
    fwd = np.asarray(tgt, dtype=np.float64) - p
    fl = float(np.linalg.norm(fwd))
    if fl < 1e-5:
        return False
    fwd /= fl
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    rl = float(np.linalg.norm(right))
    if rl < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rl
    up = np.cross(right, fwd)

    half_h = 12.0 / max(focal_mm, 8.0)  # 24 mm sensor height / (2 * focal_mm)
    half_w = half_h * aspect

    # Sample sky-frustum rays (focusing on upper sky pixels) intersecting cloud layer y in [396, 510]
    qxs, qys = [], []
    for vy in np.linspace(-half_h * 0.25, half_h, 7):
        for vx in np.linspace(-half_w, half_w, 9):
            rd = fwd + right * vx + up * vy
            if rd[1] <= 0.04:
                continue
            for cy_m in (cloud_y_range[0], 0.5 * (cloud_y_range[0] + cloud_y_range[1]), cloud_y_range[1]):
                t_hit = (cy_m - p[1]) / rd[1]
                if t_hit <= 0.0:
                    continue
                hx = p[0] + rd[0] * t_hit
                hz = p[2] + rd[2] * t_hit
                # marineCoord(p): p.xz / 420.0 + (7.2, 8.3)
                qxs.append(hx / 420.0 + 7.2)
                qys.append(hz / 420.0 + 8.3)
    if not qxs:
        return False
    qx_min, qx_max = min(qxs) - 0.12, max(qxs) + 0.12
    qy_min, qy_max = min(qys) - 0.12, max(qys) + 0.12
    c_x = np.float32(123.34)
    c_y = np.float32(456.21)
    c_x64 = np.float64(c_x)
    c_y64 = np.float64(c_y)
    for ix in range(int(math.floor(qx_min)), int(math.ceil(qx_max)) + 1):
        if not (qx_min <= float(ix) <= qx_max):
            continue
        x_dir = np.float32(np.float32(ix) * c_x)
        x_mul_add = np.float32(np.float32(np.float32(ix - 1) * c_x) + c_x)
        x_fma = np.float32(np.float64(ix - 1) * c_x64 + c_x64)
        for iy in range(int(math.floor(qy_min)), int(math.ceil(qy_max)) + 1):
            y_dir = np.float32(np.float32(iy) * c_y)
            h_direct = _sky_hash21_from_scaled_f32(x_dir, y_dir)
            h_mul_add = _sky_hash21_from_scaled_f32(x_mul_add, y_dir)
            h_fma = _sky_hash21_from_scaled_f32(x_fma, y_dir)
            if abs(h_direct - h_mul_add) > 0.05 or abs(h_direct - h_fma) > 0.05:
                return True
    for iy in range(int(math.floor(qy_min)), int(math.ceil(qy_max)) + 1):
        if not (qy_min <= float(iy) <= qy_max):
            continue
        y_dir = np.float32(np.float32(iy) * c_y)
        y_mul_add = np.float32(np.float32(np.float32(iy - 1) * c_y) + c_y)
        y_fma = np.float32(np.float64(iy - 1) * c_y64 + c_y64)
        for ix in range(int(math.floor(qx_min)), int(math.ceil(qx_max)) + 1):
            x_dir = np.float32(np.float32(ix) * c_x)
            h_direct = _sky_hash21_from_scaled_f32(x_dir, y_dir)
            h_mul_add = _sky_hash21_from_scaled_f32(x_dir, y_mul_add)
            h_fma = _sky_hash21_from_scaled_f32(x_dir, y_fma)
            if abs(h_direct - h_mul_add) > 0.05 or abs(h_direct - h_fma) > 0.05:
                return True
    return False


def sample_height_yup(H_m: np.ndarray, extent_m: float, x: float, z: float) -> float:
    """Bilinearly sample terrain elevation (Y-up meters) at world `(x, z)` in `[-extent/2, +extent/2]`."""
    ny, nx = H_m.shape
    u = float(np.clip((x / extent_m + 0.5) * (nx - 1), 0.0, nx - 1.001))
    v = float(np.clip((z / extent_m + 0.5) * (ny - 1), 0.0, ny - 1.001))
    x0, y0 = int(u), int(v)
    x1, y1 = min(nx - 1, x0 + 1), min(ny - 1, y0 + 1)
    fx, fy = u - x0, v - y0
    return float(
        (1.0 - fx) * (1.0 - fy) * H_m[y0, x0]
        + fx * (1.0 - fy) * H_m[y0, x1]
        + (1.0 - fx) * fy * H_m[y1, x0]
        + fx * fy * H_m[y1, x1]
    )


def _ray_clear_of_terrain(
    H_m: np.ndarray,
    extent_m: float,
    pos: np.ndarray,
    tgt: np.ndarray,
    min_margin: float = 0.28,
    n_steps: int = 18,
) -> bool:
    for k in range(1, n_steps):
        f = k / float(n_steps)
        p = pos * (1.0 - f) + tgt * f
        if abs(float(p[0])) < 0.48 * extent_m and abs(float(p[2])) < 0.48 * extent_m:
            h_g = sample_height_yup(H_m, extent_m, float(p[0]), float(p[2]))
            if float(p[1]) < h_g + min_margin:
                return False
    return True


def _clear_of_trunks(
    x: float,
    z: float,
    tree_xz: np.ndarray,
    tree_r: np.ndarray,
) -> float:
    if len(tree_xz) == 0:
        return 99.0
    d = np.hypot(tree_xz[:, 0] - x, tree_xz[:, 1] - z) - tree_r
    return float(d.min())


def ground_sunlight(
    H_m: np.ndarray,
    extent_m: float,
    sun_dir_yup: tuple[float, float, float],
    *,
    shade_boxes: tuple[tuple[float, float, float, float, float], ...] | None = None,
    foliage_pts: np.ndarray | None = None,
) -> np.ndarray:
    """Share of direct sun [0..1] that reaches every node of `H_m`.

    Marches each node towards the sun in 0.5 m steps over the terrain and the buildings `(x0, x1, z0, z1, height)`; every bough
    of `foliage_pts` `(x, y, z, ...)` then dims ~1.2 m of ground where its sun ray lands.
    """
    H = np.asarray(H_m, dtype=np.float32)
    ny, nx = H.shape
    dx = extent_m / max(nx - 1, 1)
    s_h = max(math.hypot(sun_dir_yup[0], sun_dir_yup[2]), 1e-6)
    gX, gZ = np.meshgrid(np.linspace(-0.5, 0.5, nx) * extent_m, np.linspace(-0.5, 0.5, ny) * extent_m)
    sunlit = np.ones((ny, nx), np.float32)
    for s in np.arange(0.5, 0.7 * extent_m, 0.5):
        qx, qz = gX + s * sun_dir_yup[0] / s_h, gZ + s * sun_dir_yup[2] / s_h
        inside = (np.abs(qx) < 0.5 * extent_m) & (np.abs(qz) < 0.5 * extent_m)
        qi = np.clip(np.rint((qx / extent_m + 0.5) * (nx - 1)), 0, nx - 1).astype(int)
        qj = np.clip(np.rint((qz / extent_m + 0.5) * (ny - 1)), 0, ny - 1).astype(int)
        ray_y = H + 0.3 + s * sun_dir_yup[1] / s_h
        sunlit[inside & (H[qj, qi] > ray_y)] = 0.0
        for x0, x1, z0, z1, h_b in shade_boxes or ():
            sunlit[(qx >= x0) & (qx <= x1) & (qz >= z0) & (qz <= z1) & (ray_y - 0.3 < h_b)] = 0.0
    if foliage_pts is None or len(foliage_pts) == 0:
        return sunlit
    from scipy import ndimage

    fol = np.asarray(foliage_pts, np.float32)
    y_g = np.array(np.median(H), np.float32)
    for _ in range(2):  # the ground height at the landing point is not known in advance
        run = np.maximum(fol[:, 1] - y_g, 0.0) / max(float(sun_dir_yup[1]), 0.05)
        lx, lz = fol[:, 0] - run * sun_dir_yup[0], fol[:, 2] - run * sun_dir_yup[2]
        fi = np.clip(np.rint((lx / extent_m + 0.5) * (nx - 1)), 0, nx - 1).astype(int)
        fj = np.clip(np.rint((lz / extent_m + 0.5) * (ny - 1)), 0, ny - 1).astype(int)
        y_g = H[fj, fi]
    on = (np.abs(lx) <= 0.5 * extent_m) & (np.abs(lz) <= 0.5 * extent_m)
    hits = np.zeros((ny, nx), np.float32)
    np.add.at(hits, (fj[on], fi[on]), 1.0)
    hits = ndimage.gaussian_filter(hits, 0.8 / dx) * 2.0 * math.pi * (0.8 / dx) ** 2
    return sunlit * np.exp(-0.45 * hits)


def compute_biome_six_views(
    H_m: np.ndarray,
    extent_m: float,
    *,
    water_mask: np.ndarray | None = None,
    water_surface_m: np.ndarray | None = None,
    tree_xz: np.ndarray | None = None,
    tree_h: np.ndarray | None = None,
    tree_dbh: np.ndarray | None = None,
    understory_xz: np.ndarray | None = None,
    dead_xz: np.ndarray | None = None,
    background_trees: np.ndarray | None = None,
    clutter_xz: np.ndarray | None = None,
    foliage_pts: np.ndarray | None = None,
    tall_understory: np.ndarray | None = None,
    feature_xz: tuple[float, float] | None = None,
    fall_xyz: np.ndarray | None = None,
    macro_subjects: np.ndarray | None = None,
    shade_boxes: tuple[tuple[float, float, float, float, float], ...] | None = None,
    sun_dir_yup: tuple[float, float, float] = (-0.74, 0.40, 0.54),
    tree_species: list[str] | None = None,
    par_ground: np.ndarray | None = None,
    biome_title: str = "Biome",
    spp_overview: int = 14,
    spp_inside: int = 18,
    weather_cmd: str | None = None,
) -> list[CameraShot]:
    """Automatically compute 6 collision-free, ecologically meaningful cameras on a real-scale 1:1 m biome.

    `water_surface_m` is the water elevation on the nodes of `H_m` (-inf where dry). Eye heights are measured from the
    higher of ground and water, so a camera can never be submerged. `background_trees` `(x, z, height)` and `clutter_xz`
    `(x, z)` or `(x, z, radius)` (street furniture, logs, boulders) only obstruct views; `foliage_pts` `(x, y, z, trunk_x, trunk_z)` are the placed boughs (without
    them, crowns are approximated from the tree list); `tall_understory` `(x, z, height)` are large-leaved plants that View A
    keeps out of its foreground; `feature_xz` is a landmark View A should face; `fall_xyz` is the centreline of a waterfall
    from its lip to the pool, which Views 2-4 face from the front wherever terrain and foliage leave it visible;
    `macro_subjects` `(x, z)` are the spots the ground macro may show (default: any understory plant); `shade_boxes`
    `(x0, x1, z0, z1, height)` are buildings that cast shadows; `sun_dir_yup` points towards the rig's sun: Views 3, 4 and 6
    look for ground that its direct light reaches, with the sun behind or beside the camera.
    """
    H = np.asarray(H_m, dtype=np.float32)
    ny, nx = H.shape
    dx = extent_m / max(nx - 1, 1)
    gy, gx = np.gradient(H, dx, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    W = None if water_surface_m is None else np.asarray(water_surface_m, dtype=np.float32)

    def _stand_y(x: float, z: float) -> float:
        """Elevation an observer stands on: terrain, or the water surface where it is higher."""
        y = sample_height_yup(H, extent_m, x, z)
        if W is None:
            return y
        i0 = min(int(np.clip((x / extent_m + 0.5) * (nx - 1), 0, nx - 1)), nx - 2)
        j0 = min(int(np.clip((z / extent_m + 0.5) * (ny - 1), 0, ny - 1)), ny - 2)
        return max(y, float(W[j0 : j0 + 2, i0 : i0 + 2].max()))

    def _open_water_share(x: float, z: float, dir_x: float, dir_z: float) -> float:
        """Share of the ground 3-20 m ahead, within 15 deg of the sightline, that is under at least 8 cm of water."""
        if W is None:
            return 0.0
        d, a = np.meshgrid(np.arange(3.0, 20.1, 1.0), np.radians([-15.0, -7.5, 0.0, 7.5, 15.0]))
        px = x + d * (dir_x * np.cos(a) - dir_z * np.sin(a))
        pz = z + d * (dir_z * np.cos(a) + dir_x * np.sin(a))
        i = np.clip(np.rint((px / extent_m + 0.5) * (nx - 1)), 0, nx - 1).astype(int)
        j = np.clip(np.rint((pz / extent_m + 0.5) * (ny - 1)), 0, ny - 1).astype(int)
        return float(np.mean(W[j, i] - H[j, i] > 0.08))

    h_med = float(np.median(H))
    h_min, h_max = float(H.min()), float(H.max())
    relief = max(1.0, h_max - h_min)

    t_xz = np.zeros((0, 2), np.float32) if tree_xz is None or len(tree_xz) == 0 else np.asarray(tree_xz, np.float32).reshape(-1, 2)
    t_h = np.zeros((0,), np.float32) if tree_h is None or len(tree_h) == 0 else np.asarray(tree_h, np.float32).reshape(-1)
    t_r = (np.zeros((len(t_xz),), np.float32) if tree_dbh is None or len(tree_dbh) == 0 else np.asarray(tree_dbh, np.float32).reshape(-1) * 0.6)
    d_xz = np.zeros((0, 2), np.float32) if dead_xz is None or len(dead_xz) == 0 else np.asarray(dead_xz, np.float32).reshape(-1, 2)
    u_xz = np.zeros((0, 2), np.float32) if understory_xz is None or len(understory_xz) == 0 else np.asarray(understory_xz, np.float32).reshape(-1, 2)
    b_tr = np.zeros((0, 3), np.float32) if background_trees is None or len(background_trees) == 0 else np.asarray(background_trees, np.float32).reshape(-1, 3)
    c_all = np.zeros((0, 3), np.float32) if clutter_xz is None or len(clutter_xz) == 0 else np.asarray(clutter_xz, np.float32)
    c_xz = c_all[:, :2]
    boulders = c_all[c_all[:, 2] > 0.0] if c_all.shape[1] > 2 else np.zeros((0, 3), np.float32)
    near_xz = np.concatenate([u_xz, c_xz])  # everything low that can stand in front of a lens
    # Foliage as points: real boughs where known, else (and for background trees) rings filling the upper 70 % of the crown
    ring_a = np.arange(6) * (math.pi / 3.0)
    def _crown_points(xz: np.ndarray, h: np.ndarray) -> np.ndarray:
        rows = [
            (x + r * math.cos(a), y0 + f * hh, z + r * math.sin(a), x, z)
            for (x, z), hh in zip(xz, h)
            for y0 in (sample_height_yup(H, extent_m, float(x), float(z)),)
            for f, r in ((0.35, 0.18 * hh), (0.5, 0.2 * hh), (0.65, 0.18 * hh), (0.8, 0.13 * hh), (0.95, 0.05 * hh))
            for a in ring_a
        ]
        return np.asarray(rows, np.float32).reshape(-1, 5)

    fol = _crown_points(t_xz, t_h) if foliage_pts is None or len(foliage_pts) == 0 else np.asarray(foliage_pts, np.float32).reshape(-1, 5)
    fol = np.concatenate([fol, _crown_points(b_tr[:, :2], b_tr[:, 2])])

    # Direct sun on the ground, relative to a level spot in full light: slopes that face the sun are brighter
    s_h = max(math.hypot(sun_dir_yup[0], sun_dir_yup[2]), 1e-6)
    facing = (sun_dir_yup[1] - gx * sun_dir_yup[0] - gy * sun_dir_yup[2]) / (np.sqrt(1.0 + gx**2 + gy**2) * max(float(sun_dir_yup[1]), 0.05))
    sunlit = ground_sunlight(H, extent_m, sun_dir_yup, shade_boxes=shade_boxes, foliage_pts=fol)
    sun_ground = sunlit * np.clip(facing, 0.0, 1.3)

    def _sun_share(x: float, z: float, dir_x: float, dir_z: float, reach_m: float) -> float:
        """Mean direct sun on the ground in a 50 deg wedge ahead (1 = level ground in full light)."""
        d, a = np.meshgrid(np.linspace(0.15, 1.0, 8) * reach_m, np.radians([-24.0, -12.0, 0.0, 12.0, 24.0]))
        px = x + d * (dir_x * np.cos(a) - dir_z * np.sin(a))
        pz = z + d * (dir_z * np.cos(a) + dir_x * np.sin(a))
        i = np.clip(np.rint((px / extent_m + 0.5) * (nx - 1)), 0, nx - 1).astype(int)
        j = np.clip(np.rint((pz / extent_m + 0.5) * (ny - 1)), 0, ny - 1).astype(int)
        return float(sun_ground[j, i].mean())

    def _light(x: float, z: float, dir_x: float, dir_z: float, reach_m: float) -> float:
        """Sun on what a camera sees: on the ground ahead, and on the near side of trunks and rock (0.4 of it if backlit)."""
        behind = 0.75 * (1.0 - (dir_x * sun_dir_yup[0] + dir_z * sun_dir_yup[2]) / s_h)
        share = 0.4 * _sun_share(x, z, dir_x, dir_z, min(0.3 * reach_m, 7.0)) + 0.6 * _sun_share(x, z, dir_x, dir_z, reach_m)
        return share * (0.4 + 0.6 * min(behind, 1.0))

    def _foliage_cover(pos, tgt, tan_h: float, tan_v: float, reach_m: float, own_trunk=None) -> tuple[int, float]:
        """(boughs within 2.5 m of the lens, summed solid angle of the boughs in frame / solid angle of the frame).

        Each bough counts as 0.5 m^2 of leaf. Boughs on `own_trunk` are the subject and do not count as cover.
        """
        if len(fol) == 0:
            return 0, 0.0
        rel = fol[:, :3] - np.asarray(pos, np.float32)
        d = np.linalg.norm(rel, axis=1)
        v = np.asarray(tgt, np.float32) - np.asarray(pos, np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-6)
        right = np.array([-v[2], 0.0, v[0]], np.float32) / max(math.hypot(float(v[0]), float(v[2])), 1e-6)
        up = np.cross(right, v)
        fwd = rel @ v
        inside = (fwd > 0.0) & (d < reach_m) & (np.abs(rel @ right) < fwd * tan_h + 0.5) & (np.abs(rel @ up) < fwd * tan_v + 0.5)
        if own_trunk is not None:
            inside &= np.hypot(fol[:, 3] - own_trunk[0], fol[:, 4] - own_trunk[1]) > 0.05
        omega = np.minimum(0.5 / np.maximum(d[inside], 0.5) ** 2, 1.0)
        return int(np.sum(d < 2.5)), float(omega.sum()) / (4.0 * tan_h * tan_v)

    fall = None if fall_xyz is None or len(fall_xyz) < 2 else np.asarray(fall_xyz, np.float64).reshape(-1, 3)
    fall_mid = fall_out = None
    if fall is not None:
        fall_mid = 0.5 * (fall[0] + fall[-1])
        fall_out = (fall[-1] - fall[0])[[0, 2]]
        fall_out /= max(float(np.linalg.norm(fall_out)), 1e-6)
        # Boughs that can stand between the fall and a camera in front of it
        fall_fol = fol[np.hypot(fol[:, 0] - fall_mid[0], fol[:, 2] - fall_mid[2]) < 36.0, :3].astype(np.float64)

    def _fall_seen(pos) -> np.ndarray:
        """Visibility [0..1] of every point of the fall from `pos`: none from behind the lip, through a hill, or past foliage."""
        p = np.asarray(pos, np.float64)
        off = (p - fall_mid)[[0, 2]]
        front = float(off @ fall_out) / max(float(np.linalg.norm(off)), 1e-6)
        if front < 0.4:
            return np.zeros(len(fall))
        seen = np.zeros(len(fall))
        for k, q in enumerate(fall):
            v = q - p
            if not _ray_clear_of_terrain(H, extent_m, p, p + 0.93 * v, min_margin=0.12):
                continue
            t = np.clip((fall_fol - p) @ v / max(float(v @ v), 1e-6), 0.0, 1.0)
            seen[k] = math.exp(-0.5 * float(np.sum((t < 0.95) & (np.linalg.norm(fall_fol - p - t[:, None] * v, axis=1) < 0.6))))
        return seen

    def _fall_in_frame(pos, tgt, tan_h: float, tan_v: float, seen: np.ndarray) -> float:
        """Visible share of the fall inside the frame of a camera at `pos` that looks at `tgt`."""
        p, v = np.asarray(pos, np.float64), np.asarray(tgt, np.float64) - np.asarray(pos, np.float64)
        v /= max(float(np.linalg.norm(v)), 1e-6)
        right = np.array([-v[2], 0.0, v[0]]) / max(math.hypot(v[0], v[2]), 1e-6)
        rel = fall - p
        fwd = rel @ v
        return float(np.mean(seen * ((fwd > 0.0) & (np.abs(rel @ right) < 0.8 * tan_h * fwd) & (np.abs(rel @ np.cross(right, v)) < 0.9 * tan_v * fwd))))

    def _boulder_cover(x: float, z: float, dir_x: float, dir_z: float, tan_h: float, tan_v: float) -> tuple[float, float]:
        """(gap between the lens and the nearest boulder [m], share of the frame that boulders within 16 m hide)."""
        if len(boulders) == 0:
            return math.inf, 0.0
        rx, rz, r = boulders[:, 0] - x, boulders[:, 1] - z, boulders[:, 2]
        d = np.hypot(rx, rz)
        fwd, lat = rx * dir_x + rz * dir_z, np.abs(rz * dir_x - rx * dir_z)
        near = np.maximum(d - 0.5 * r, 0.3)
        seen = (fwd > 0.0) & (d < 16.0) & (lat - r < fwd * tan_h)
        # Visible part of the disc: clipped at the frame edge sideways, about one radius high
        width = np.clip((fwd * tan_h - (lat - r)) / near, 0.0, 2.0 * r / near)
        return float((d - r).min()), float(np.sum((width * np.minimum(r / near, tan_v))[seen])) / (4.0 * tan_h * tan_v)

    tall_u = np.zeros((0, 3), np.float32) if tall_understory is None else np.asarray(tall_understory, np.float32).reshape(-1, 3)
    crags = boulders[boulders[:, 2] > 1.1] if len(boulders) else boulders

    def _leaf_screen(x: float, z: float, dir_x: float, dir_z: float) -> float:
        """Share of a 36 mm frame's width that large-leaved plants within 9 m stand in; 1 if one of them touches the lens."""
        if len(tall_u) == 0:
            return 0.0
        rx, rz = tall_u[:, 0] - x, tall_u[:, 1] - z
        r = 0.30 + 0.38 * tall_u[:, 2]
        d, fwd, lat = np.hypot(rx, rz), rx * dir_x + rz * dir_z, np.abs(rz * dir_x - rx * dir_z)
        if np.any(d < r + 1.0):
            return 1.0
        near = (fwd > 0.0) & (fwd < 9.0) & (lat - r < 0.5 * fwd)
        return float(min(1.0, np.sum(2.0 * r[near] / fwd[near])))

    _high_crown_sp = {"ponderosa_pine", "savanna_acacia", "california_fan_palm"}
    if len(t_xz) > 0:
        if tree_species is not None and len(tree_species) == len(t_xz):
            is_high_crown = np.array([sp in _high_crown_sp for sp in tree_species], dtype=bool)
        else:
            is_high_crown = np.zeros(len(t_xz), dtype=bool)
        crown_clr = np.where(is_high_crown, np.maximum(1.8, t_h * 0.16), np.maximum(3.0, t_h * 0.28)).astype(np.float32)
    else:
        is_high_crown = np.zeros((0,), dtype=bool)
        crown_clr = np.zeros((0,), dtype=np.float32)

    if water_mask is not None:
        wm = np.asarray(water_mask, dtype=np.float32)
        if wm.shape != (ny, nx):
            from PIL import Image
            wm = np.asarray(Image.fromarray(wm).resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        wm = np.zeros((ny, nx), dtype=np.float32)

    if par_ground is not None:
        par_g = np.asarray(par_ground, dtype=np.float32)
        if par_g.shape != (ny, nx):
            from PIL import Image
            par_g = np.asarray(Image.fromarray(par_g).resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        par_g = None

    # 1. Aerial Watershed Overview (elevated oblique framing whole simulated core basin cleanly!)
    aer_dist = extent_m * 0.72
    aer_pos = (0.46 * aer_dist, h_max + extent_m * 0.46, 0.66 * aer_dist)
    aer_tgt = (0.0, h_med + relief * 0.05, -0.02 * extent_m)

    # 2. Mid-Slope Landscape Vista (canopy-cleared panorama framing deep inside simulated canyon/watershed!)
    vis_tgt = (0.04 * extent_m, h_med + relief * 0.10, -0.18 * extent_m)
    vis_cands = [(-0.26, 0.34), (-0.34, 0.36), (0.28, 0.36), (-0.34, 0.22), (0.04, 0.38)]
    best_vis = (vis_cands[0][0] * extent_m, h_max + 0.24 * extent_m, vis_cands[0][1] * extent_m)
    best_vis_key = (math.inf, math.inf)
    for fx_v, fz_v in vis_cands:
        v_x, v_z = fx_v * extent_m, fz_v * extent_m
        v_y0 = _stand_y(v_x, v_z) + max(5.6, relief * 0.32)
        # Lowest viewpoint whose lens is free of boughs and whose first 12 m are not screened by a crown (36 mm lens)
        for v_y in np.arange(v_y0, max(v_y0, h_max + 0.24 * extent_m) + 0.1, 1.5):
            n_lens, cover = _foliage_cover((v_x, v_y, v_z), vis_tgt, 0.5, 0.32, 12.0)
            key = (n_lens + round(max(0.0, cover - 0.1) * 10.0), float(v_y - v_y0))
            if key < best_vis_key:
                best_vis_key = key
                best_vis = (v_x, float(v_y), v_z)
            if key[0] == 0:
                break
    vis_pos = best_vis
    if fall is not None:
        # A waterfall is the landmark of its valley: face it from across the pool, a little above mid-height of the drop
        best_fall = 0.0
        drop = float(fall[0, 1] - fall[-1, 1])
        for dist in np.arange(2.2, 4.3, 0.35) * max(drop, 4.0):
            for az in np.radians(np.arange(-55.0, 56.0, 10.0)):
                v_x = float(fall_mid[0] + dist * (fall_out[0] * math.cos(az) - fall_out[1] * math.sin(az)))
                v_z = float(fall_mid[2] + dist * (fall_out[1] * math.cos(az) + fall_out[0] * math.sin(az)))
                if max(abs(v_x), abs(v_z)) > 0.46 * extent_m:
                    continue
                for v_y in fall_mid[1] + np.array([0.0, 0.3, 0.6, 0.9]) * drop:
                    if v_y < _stand_y(v_x, v_z) + 2.2:
                        continue
                    cand, tgt = (v_x, float(v_y), v_z), (float(fall_mid[0]), float(fall_mid[1]), float(fall_mid[2]))
                    n_lens, cover = _foliage_cover(cand, tgt, 0.5, 0.32, 12.0)
                    if n_lens > 0:
                        continue
                    sc = _fall_in_frame(cand, tgt, 0.5, 0.32, _fall_seen(cand)) * (1.0 - 0.2 * abs(dist / max(drop, 4.0) - 2.9)) - 0.5 * min(cover, 1.0)
                    if sc > best_fall:
                        best_fall, vis_pos, vis_tgt = sc, cand, tgt

    # Candidate interior grid for standing inside the biome (dry, gentle slope, well inside borders)
    xs_g = np.linspace(-0.34 * extent_m, 0.34 * extent_m, 15)
    zs_g = np.linspace(-0.34 * extent_m, 0.34 * extent_m, 15)

    # 3. INSIDE THE BIOME — Eye-Level View A (1.45 m, 36 mm): stand in open meadow looking straight into a wide dense tree wall!
    best_a_score = -1e9
    best_a_pos = (0.0, _stand_y(0.0, 0.0) + 1.45, 0.0)
    best_a_tgt = (0.0, best_a_pos[1] + 1.2, -16.0)
    is_canyon = relief > 12.0 and float((wm > 0.45).mean()) < 1e-3
    # Among large-leaved plants clear standpoints are small: search a finer grid, and climb or wade before accepting a leaf
    g_a = np.linspace(-0.36 * extent_m, 0.36 * extent_m, 29) if len(tall_u) else xs_g
    for req_clr, req_blk, max_rock, max_leaf, max_slope, max_wet in (
        (2.8, 9.5, 0.24, 0.35, 20.0, 0.12), (1.2, 6.5, 0.24, 0.35, 20.0, 0.12), (1.2, 6.5, 0.40, 0.35, 20.0, 0.12), (0.4, 5.0, 0.40, 0.45, 30.0, 1.0), (1.2, 6.5, 0.40, 1.0, 20.0, 0.12),
    ):
        for cx in g_a:
            for cz in g_a:
                ix = int(np.clip((cx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                iz = int(np.clip((cz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                if wm[iz, ix] > max_wet or slope_deg[iz, ix] > max_slope:
                    continue
                if len(t_xz) > 0:
                    clr = float((np.hypot(t_xz[:, 0] - cx, t_xz[:, 1] - cz) - crown_clr).min())
                else:
                    clr = 99.0
                if clr < req_clr:
                    continue
                cy = _stand_y(cx, cz) + 1.45
                azimuths = [az_i * (math.pi / 6.0) + 0.18 for az_i in range(12)]
                seen = None
                if fall is not None and 1.3 * (fall[0, 1] - fall[-1, 1]) < math.hypot(fall_mid[0] - cx, fall_mid[2] - cz) < 30.0:
                    seen = _fall_seen((cx, cy, cz))
                    if seen.any():
                        azimuths.append(math.atan2(fall_mid[2] - cz, fall_mid[0] - cx))
                for az in azimuths:
                    dx_v, dz_v = math.cos(az), math.sin(az)
                    tx, tz = cx + dx_v * 18.0, cz + dz_v * 18.0
                    if abs(tx) > 0.44 * extent_m or abs(tz) > 0.44 * extent_m:
                        continue
                    rock_gap, rock_cover = _boulder_cover(cx, cz, dx_v, dz_v, 0.5, 0.32)
                    if rock_gap < 1.2 or rock_cover > max_rock:
                        continue
                    ty = sample_height_yup(H, extent_m, tx, tz) + 3.2
                    p0 = np.array([cx, cy, cz], np.float32)
                    p1 = np.array([tx, ty, tz], np.float32)
                    if not _ray_clear_of_terrain(H, extent_m, p0, p1, min_margin=0.45):
                        continue
                    leaves = _leaf_screen(cx, cz, dx_v, dz_v)
                    if leaves > max_leaf:
                        continue
                    # An eye-level view looks along the ground, not down from a rim: penalize pitches beyond ~24 deg
                    score = -30.0 * rock_cover - 200.0 * max(0.0, abs(ty - cy) / 18.0 - 0.45) - 40.0 * leaves
                    # The lip of a bluff right in front of the lens shows nothing but its own torn edge
                    lip = [slope_deg[int(np.clip(((cz + dz_v * s) / extent_m + 0.5) * (ny - 1), 0, ny - 1)), int(np.clip(((cx + dx_v * s) / extent_m + 0.5) * (nx - 1), 0, nx - 1))] for s in (1.5, 3.0, 4.5, 6.0)]
                    score -= 2.0 * max(0.0, float(max(lip)) - 24.0)
                    score += 110.0 * _light(cx, cz, dx_v, dz_v, 26.0)
                    if seen is not None:
                        score += 90.0 * _fall_in_frame(p0, p1, 0.5, 0.32, seen)
                    if len(crags):
                        # Rock architecture in the middle distance
                        rc = crags[:, :2] - np.array([cx, cz], np.float32)
                        fc, lc = rc[:, 0] * dx_v + rc[:, 1] * dz_v, np.abs(rc[:, 1] * dx_v - rc[:, 0] * dz_v)
                        score += 3.0 * min(9, int(np.sum((fc > 8.0) & (fc < 34.0) & (lc < 0.48 * fc))))
                    if feature_xz is not None:
                        fx_l, fz_l = feature_xz[0] - cx, feature_xz[1] - cz
                        fd_l = math.hypot(fx_l, fz_l)
                        if 6.0 < fd_l < 30.0 and (fx_l * dx_v + fz_l * dz_v) > 0.93 * fd_l:
                            p_f = np.array([feature_xz[0], _stand_y(*feature_xz) + 0.8, feature_xz[1]], np.float32)
                            if _ray_clear_of_terrain(H, extent_m, p0, p_f, min_margin=0.2):
                                score += 70.0
                    if is_canyon:
                        # Dry canyon: stand on its floor, look level along it, and let the walls make the skyline
                        s_c = np.arange(6.0, 42.0, 2.0)
                        w_c = [sample_height_yup(H, extent_m, cx + dx_v * s, cz + dz_v * s) for s in s_c if max(abs(cx + dx_v * s), abs(cz + dz_v * s)) < 0.49 * extent_m]
                        rise = max((h - cy) / s for h, s in zip(w_c, s_c)) if w_c else 0.0
                        score += 90.0 * min(max(rise, 0.0), 0.5) - 130.0 * (cy - 1.45 - h_min) / relief
                        score -= 2.0 * float(slope_deg[iz, ix]) + 140.0 * max(0.0, (cy - ty) / 18.0)
                    blocked = False
                    if len(t_xz) > 0:
                        rel = t_xz - np.array([cx, cz], np.float32)
                        fwd = rel[:, 0] * dx_v + rel[:, 1] * dz_v
                        lat = -rel[:, 0] * dz_v + rel[:, 1] * dx_v
                        alat = np.abs(lat)
                        if np.any((fwd > -0.8) & (fwd < req_blk) & (alat < crown_clr + np.maximum(0.0, fwd) * 0.56)):
                            blocked = True
                        # Wide horizontal 36mm framing (tan(half-hfov) ~ 0.50 -> include slight edge fill to 0.55)
                        in_view = (fwd > 10.0) & (fwd < 48.0) & (alat < fwd * 0.55)
                        n_in = int(np.sum(in_view))
                        if n_in > 0:
                            frac_l = lat[in_view] / np.maximum(fwd[in_view] * 0.55, 1e-3)
                            thirds = int(np.any(frac_l < -0.30)) + int(np.any((frac_l >= -0.30) & (frac_l <= 0.30))) + int(np.any(frac_l > 0.30))
                            tall_hero = 0.0
                            if tree_species is not None and len(tree_species) == len(t_xz):
                                hero_sp = {"ponderosa_pine", "coast_redwood", "savanna_acacia"}
                                sp_mask = np.array([sp in hero_sp for sp in tree_species], dtype=bool)
                                tall_hero = float(np.sum(in_view & sp_mask & (t_h >= 10.0))) * 2.5
                            score += n_in * 2.2 + float(np.sum(t_h[in_view])) * 0.14 + thirds * 18.0 + tall_hero
                    if blocked:
                        continue
                    if len(d_xz) > 0:
                        rd = d_xz - np.array([cx, cz], np.float32)
                        fd = rd[:, 0] * dx_v + rd[:, 1] * dz_v
                        ld = np.abs(-rd[:, 0] * dz_v + rd[:, 1] * dx_v)
                        if np.any((fd > 0.2) & (fd < req_blk + 1.5) & (ld < 2.2)):
                            continue
                        if np.any((fd > 0.2) & (fd < 26.0) & (ld < np.maximum(2.2, fd * 0.42))):
                            score -= 45.0
                    # Prefer dry sunlit meadow foreground over creek puddles (creek is featured in View 4)
                    fg_wet = 0.0
                    for d_fg in (3.0, 6.0, 9.0):
                        fx_fg, fz_fg = cx + dx_v * d_fg, cz + dz_v * d_fg
                        fix = int(np.clip((fx_fg / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                        fiz = int(np.clip((fz_fg / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                        fg_wet = max(fg_wet, float(wm[fiz, fix]))
                    if fg_wet > 0.08:
                        score -= 35.0
                    if par_g is not None:
                        par_cam = float(par_g[iz, ix])
                        pf_x = cx + dx_v * 4.5
                        pf_z = cz + dz_v * 4.5
                        pfix = int(np.clip((pf_x / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                        pfiz = int(np.clip((pf_z / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                        par_fg = float(par_g[pfiz, pfix])
                        score += 22.0 * (0.5 * par_cam + 0.5 * par_fg)
                    if len(u_xz) > 0:
                        rel_u = u_xz - np.array([cx, cz], np.float32)
                        fwd_u = rel_u[:, 0] * dx_v + rel_u[:, 1] * dz_v
                        lat_u = np.abs(-rel_u[:, 0] * dz_v + rel_u[:, 1] * dx_v)
                        score += float(np.sum((fwd_u > 2.5) & (fwd_u < 18.0) & (lat_u < fwd_u * 0.52))) * 0.65
                    if slope_deg[iz, ix] < 12.0:
                        score += 6.0
                    if math.hypot(tx, tz) < math.hypot(cx, cz) - 4.0:
                        score += 12.0
                    score += min(clr, 9.0) * 1.1
                    score -= 0.45 * math.hypot(tx, tz)
                    if score > best_a_score:
                        best_a_score = score
                        best_a_pos = (float(cx), float(cy), float(cz))
                        best_a_tgt = (float(tx), float(ty), float(tz))
        if best_a_score > -1e8:
            break

    # 4. INSIDE THE BIOME — Eye-Level Feature View B (1.65 m): standing right beside water / creek / dry arroyo / canyon!
    best_b_score = -1e9
    best_b_pos = (-0.18 * extent_m, _stand_y(-0.18 * extent_m, 0.18 * extent_m) + 1.65, 0.18 * extent_m)
    best_b_tgt = (0.12 * extent_m, _stand_y(0.12 * extent_m, -0.12 * extent_m) + 0.85, -0.12 * extent_m)
    wet_pts_rc = np.argwhere(wm > 0.45)
    has_water = len(wet_pts_rc) >= 12
    if has_water:
        # Subsample water points in world XZ
        stride = max(1, len(wet_pts_rc) // 90)
        w_rc = wet_pts_rc[::stride]
        w_xz = np.stack([(w_rc[:, 1] / max(nx - 1, 1) - 0.5) * extent_m, (w_rc[:, 0] / max(ny - 1, 1) - 0.5) * extent_m], axis=-1)
    else:
        # Lowest valley/arroyo drainage points as dry feature target
        low = H <= float(np.quantile(H, 0.18))
        # A pit can lie in the shade all day: then the lowest ground that the sun reaches is the better feature
        for lit_low in (low & (sunlit > 0.5), (H <= float(np.quantile(H, 0.45))) & (sunlit > 0.5)):
            if lit_low.mean() > 0.04:
                low = lit_low
                break
        low_rc = np.argwhere(low)
        stride = max(1, len(low_rc) // 90)
        w_rc = low_rc[::stride]
        w_xz = np.stack([(w_rc[:, 1] / max(nx - 1, 1) - 0.5) * extent_m, (w_rc[:, 0] / max(ny - 1, 1) - 0.5) * extent_m], axis=-1)

    # Rock faces in the sun are subjects of their own. A crag shades its own foot: test the ground 2 m towards the sun
    lit_crags = crags
    if len(crags):
        ci, cj = (np.clip(np.rint(((crags[:, a] + 2.0 * sun_dir_yup[2 * a] / s_h) / extent_m + 0.5) * (n_ax - 1)), 0, n_ax - 1).astype(int) for a, n_ax in ((0, nx), (1, ny)))
        lit_crags = crags[sunlit[cj, ci] > 0.6]

    # Relax the site requirements in order; the last tier wades (eye height is then measured from the water surface)
    for wet_max, slope_max, trunk_clr, shore_max, max_rock in (
        (0.10, 22.0, 1.9, 12.0, 0.16), (0.10, 30.0, 1.4, 20.0, 0.16), (1.0, 30.0, 1.4, 20.0, 0.16), (1.0, 30.0, 1.4, 20.0, 0.30),
    ):
        for cx in xs_g:
            for cz in zs_g:
                ix = int(np.clip((cx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                iz = int(np.clip((cz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                if wm[iz, ix] > wet_max or slope_deg[iz, ix] > slope_max:
                    continue
                if _clear_of_trunks(cx, cz, t_xz, t_r) < trunk_clr:
                    continue
                # Prefer distinct location from View A (>= 10 m away)
                if math.hypot(cx - best_a_pos[0], cz - best_a_pos[2]) < extent_m * 0.14:
                    continue
                d_w = np.hypot(w_xz[:, 0] - cx, w_xz[:, 1] - cz)
                near_w = float(d_w.min()) if len(d_w) > 0 else 99.0
                if near_w > (shore_max if len(lit_crags) == 0 else 30.0) or near_w < 1.2 * (wet_max < 1.0):
                    continue
                # Aim along the stream/feature toward farther points (8..22m away) on the water/arroyo!
                far_cands = np.nonzero((d_w > 7.5) & (d_w < 24.0))[0]
                if len(far_cands) == 0 and len(lit_crags) == 0:
                    continue
                cy = _stand_y(cx, cz) + 1.65
                aims = [(float(w_xz[i, 0]), _stand_y(float(w_xz[i, 0]), float(w_xz[i, 1])) + 0.85, float(w_xz[i, 1])) for i in far_cands[[len(far_cands) // 4, len(far_cands) // 2, (3 * len(far_cands)) // 4][: len(far_cands)]]]
                if len(lit_crags):
                    d_c = np.hypot(lit_crags[:, 0] - cx, lit_crags[:, 1] - cz)
                    in_reach = np.nonzero((d_c > 9.0) & (d_c < 30.0))[0]
                    for k in in_reach[:: max(1, len(in_reach) // 6)]:
                        xc, zc = float(lit_crags[k, 0]), float(lit_crags[k, 1])
                        aims.append((xc, sample_height_yup(H, extent_m, xc, zc) + 1.4, zc))
                seen = None
                if fall is not None and 1.3 * (fall[0, 1] - fall[-1, 1]) < math.hypot(fall_mid[0] - cx, fall_mid[2] - cz) < 24.0:
                    seen = _fall_seen((cx, cy, cz))
                    if seen.any():
                        aims.append(tuple(float(c) for c in fall_mid))
                for tx, ty, tz in aims:
                    p0 = np.array([cx, cy, cz], np.float32)
                    p1 = np.array([tx, ty, tz], np.float32)
                    if not _ray_clear_of_terrain(H, extent_m, p0, p1, min_margin=0.35):
                        continue
                    dx_v, dz_v = tx - cx, tz - cz
                    vl = max(math.hypot(dx_v, dz_v), 1e-4)
                    dx_v /= vl; dz_v /= vl
                    rock_gap, rock_cover = _boulder_cover(cx, cz, dx_v, dz_v, 0.64, 0.40)
                    if rock_gap < 1.2 or rock_cover > max_rock:
                        continue
                    if len(t_xz) > 0:
                        rel = t_xz - np.array([cx, cz], np.float32)
                        fwd = rel[:, 0] * dx_v + rel[:, 1] * dz_v
                        lat = np.abs(-rel[:, 0] * dz_v + rel[:, 1] * dx_v)
                        if np.any((fwd > 0.2) & (fwd < 5.0) & (lat < np.maximum(2.0, t_h * 0.18))):
                            continue
                    # Reward standing close to shoreline/bank (2..6 m) with long open sightline along water + flanking trees
                    score = 10.0 - min(abs(near_w - 3.6) * 1.4, 14.0) + min(18.0, vl) * 0.35 - 180.0 * max(0.0, (cy - ty) / vl - 0.18) - 160.0 * max(0.0, (ty - cy) / vl - 0.08)
                    if len(t_xz) > 0:
                        rel = t_xz - np.array([cx, cz], np.float32)
                        fwd = rel[:, 0] * dx_v + rel[:, 1] * dz_v
                        lat = np.abs(-rel[:, 0] * dz_v + rel[:, 1] * dx_v)
                        score += float(np.sum((fwd > 4.0) & (fwd < 28.0) & (lat > 1.5) & (lat < fwd * 0.65))) * 1.1
                    # Low crowns within 12 m would curtain off the shoreline (28 mm lens)
                    n_lens, cover = _foliage_cover(p0, p1, 0.64, 0.40, 12.0)
                    score -= 3.0 * n_lens + 20.0 * min(cover, 2.0)
                    score -= 25.0 * rock_cover
                    score += 16.0 * _open_water_share(float(cx), float(cz), dx_v, dz_v)
                    if len(near_xz):
                        # Driftwood, boulders and bank plants give the foreground its scale
                        rn = near_xz - np.array([cx, cz], np.float32)
                        fn_b, ln_b = rn[:, 0] * dx_v + rn[:, 1] * dz_v, np.abs(rn[:, 1] * dx_v - rn[:, 0] * dz_v)
                        score += 0.16 * min(50, int(np.sum((fn_b > 3.5) & (fn_b < 15.0) & (ln_b < 0.55 * fn_b))))
                    score += 60.0 * _light(float(cx), float(cz), dx_v, dz_v, 24.0)
                    if seen is not None:
                        score += 60.0 * _fall_in_frame(p0, p1, 0.64, 0.40, seen)
                    if len(lit_crags):
                        rc = lit_crags[:, :2] - np.array([cx, cz], np.float32)
                        fc, lc = rc[:, 0] * dx_v + rc[:, 1] * dz_v, np.abs(rc[:, 1] * dx_v - rc[:, 0] * dz_v)
                        front_lit = min(1.0, 0.75 * (1.0 - (dx_v * sun_dir_yup[0] + dz_v * sun_dir_yup[2]) / s_h))
                        score += 11.0 * front_lit**2 * min(6, int(np.sum((fc > 6.0) & (fc < 32.0) & (lc < 0.55 * fc))))
                    if score > best_b_score:
                        best_b_score = score
                        best_b_pos = (float(cx), float(cy), float(cz))
                        best_b_tgt = (float(tx), float(ty), float(tz))
        if best_b_score > -1e8:
            break

    # 5. INSIDE THE BIOME — Canopy / Skyline Upward View (1.45 m looking +32..42 deg up into sunlit backlit crowns!)
    # Search 24 azimuths around up to 16 tall trees for the most open standpoint. The sky fills this frame, so it is always
    # rendered cloudless: the engine's skyHash21 cloud seams cannot be predicted reliably over such a wide field.
    if len(t_xz) > 0:
        _up_pref = {"ponderosa_pine", "coast_redwood", "savanna_acacia", "black_oak"}
        if tree_species is not None and len(tree_species) == len(t_xz):
            pref_idx = [i for i, sp in enumerate(tree_species) if sp in _up_pref]
        else:
            pref_idx = []
        # Try the tallest preferred trees in turn: a tall crown is useless if every standpoint around it is overhung
        order = sorted(pref_idx, key=lambda i: -float(t_h[i])) or [int(i) for i in np.argsort(-t_h)]
        best_up_sc = -1e9
        for h_rank, hero_i in enumerate(order[:16]):
            hx, hz = float(t_xz[hero_i, 0]), float(t_xz[hero_i, 1])
            hh = float(t_h[hero_i])
            hy_base = sample_height_yup(H, extent_m, hx, hz)
            hero_tgt = (hx, hy_base + max(2.8, hh * 0.76), hz)
            rad_stand = max(7.2, min(12.2, hh * 0.64))
            if h_rank == 0:
                up_tgt = hero_tgt
                up_pos = (hx + rad_stand * 0.7, _stand_y(hx + rad_stand * 0.7, hz + rad_stand * 0.7) + 1.45, hz + rad_stand * 0.7)
            for k_az in range(24):
                ang = k_az * (2.0 * math.pi / 24.0) + 0.13
                ca_a, sa_a = math.cos(ang), math.sin(ang)
                sx, sz = hx + rad_stand * ca_a, hz + rad_stand * sa_a
                if abs(sx) > 0.42 * extent_m or abs(sz) > 0.42 * extent_m:
                    continue
                ix = int(np.clip((sx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                iz = int(np.clip((sz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                if wm[iz, ix] > 0.20:
                    continue
                clr_s = _clear_of_trunks(sx, sz, t_xz, t_r)
                if clr_s < 1.8 or _boulder_cover(sx, sz, -ca_a, -sa_a, 0.69, 0.43)[0] < 1.0:
                    continue
                if len(d_xz) > 0 and float(np.hypot(d_xz[:, 0] - sx, d_xz[:, 1] - sz).min()) < 4.5:
                    continue
                # Also reject any dead snag stub sitting along the first 4.5 m of the upward sightline!
                if len(d_xz) > 0:
                    dv_x, dv_z = hero_tgt[0] - sx, hero_tgt[2] - sz
                    dl = max(math.hypot(dv_x, dv_z), 1e-4)
                    dv_x /= dl; dv_z /= dl
                    rd = d_xz - np.array([sx, sz], np.float32)
                    fd = rd[:, 0] * dv_x + rd[:, 1] * dv_z
                    ld = np.abs(-rd[:, 0] * dv_z + rd[:, 1] * dv_x)
                    if np.any((fd > 0.0) & (fd < min(4.5, dl)) & (ld < 1.8)):
                        continue
                sy = _stand_y(sx, sz) + 1.45
                cand = (float(sx), float(sy), float(sz))
                # Stand on the sunward side, where the visible half of the crown is lit
                sun_h = max(math.hypot(sun_dir_yup[0], sun_dir_yup[2]), 1e-6)
                sun_align = (ca_a * sun_dir_yup[0] + sa_a * sun_dir_yup[2]) / sun_h
                up_sc = min(clr_s, 6.0) * 2.0 + sun_align * 9.0 - 0.8 * h_rank
                # Everything in frame that is not the hero hides the sky behind it or the hero itself (26 mm lens)
                n_lens, cover = _foliage_cover(cand, hero_tgt, 0.69, 0.43, 45.0, own_trunk=(hx, hz))
                up_sc -= 6.0 * n_lens + 40.0 * min(cover, 2.0)
                # A dead stub in the frame's foreground (26 mm lens: half-width 0.69 x distance) hides the crown
                if len(d_xz) > 0:
                    rd = d_xz - np.array([sx, sz], np.float32)
                    fd = -rd[:, 0] * ca_a - rd[:, 1] * sa_a
                    ld = np.abs(rd[:, 0] * sa_a - rd[:, 1] * ca_a)
                    up_sc -= 14.0 * float(np.sum((fd > 0.0) & (fd < 14.0) & (ld < 0.69 * fd + 1.0)))
                if up_sc > best_up_sc:
                    best_up_sc = up_sc
                    up_pos, up_tgt = cand, hero_tgt
    else:
        up_pos = (best_a_pos[0], best_a_pos[1] - 0.15, best_a_pos[2])
        up_tgt = (0.0, h_max + 2.5, -0.15 * extent_m)

    # 6. Ground-Level Macro Close-Up (0.92 m above ground inspecting lush dry understory cluster with GUARANTEED unobstructed sightline!)
    mx, mz = 0.0, 0.0
    subj_xz = u_xz if macro_subjects is None or len(macro_subjects) == 0 else np.asarray(macro_subjects, np.float32).reshape(-1, 2)
    if len(subj_xz) > 0:
        # Flooded biomes may have no plant on dry ground: then accept emergent plants in wadeable water (< 0.6 m)
        dry_u, wade_u = [], []
        for ux, uz in subj_xz:
            if abs(ux) > 0.36 * extent_m or abs(uz) > 0.36 * extent_m:
                continue
            ix = int(np.clip((ux / extent_m + 0.5) * (nx - 1), 0, nx - 1))
            iz = int(np.clip((uz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
            wm_loc = float(wm[max(0, iz - 4) : min(ny, iz + 5), max(0, ix - 4) : min(nx, ix + 5)].max())
            if wm_loc < 0.04 and slope_deg[iz, ix] < 18.0:
                dry_u.append((float(ux), float(uz)))
            elif slope_deg[iz, ix] < 18.0 and _stand_y(float(ux), float(uz)) - sample_height_yup(H, extent_m, float(ux), float(uz)) < 0.6:
                wade_u.append((float(ux), float(uz)))
        wading = not dry_u
        dry_u = dry_u or wade_u
        if dry_u:
            du_arr = np.asarray(dry_u, np.float32)
            # Pick a crisp focal cluster (2..6 plants within 2.0 m) that ALSO has an open vegetation-free camera approach!
            best_m_sc = -1e9
            best_mac_pos = None
            best_mac_tgt = None
            # Prefer dry-background sightlines first, falling back gracefully if water is everywhere behind target
            step_c = max(1, len(du_arr) // 60)
            sun_u = np.asarray(sun_dir_yup, np.float32) / max(float(np.linalg.norm(sun_dir_yup)), 1e-6)
            # Last, look down from 1.25 m past plants that stand closer than a low lens could tolerate
            for req_dry_bg, eye_m in (((False, 0.92), (False, 1.25)) if wading else ((True, 0.92), (False, 0.92), (False, 1.25))):
                for ci in range(0, len(du_arr), step_c):
                    cx_u, cz_u = float(du_arr[ci, 0]), float(du_arr[ci, 1])
                    d_n = np.hypot(du_arr[:, 0] - cx_u, du_arr[:, 1] - cz_u)
                    cnt = int(np.sum((d_n > 0.25) & (d_n < 2.2)))
                    clr_t = _clear_of_trunks(cx_u, cz_u, t_xz, t_r)
                    if clr_t < 1.3:
                        continue
                    cy_u = _stand_y(cx_u, cz_u)
                    # A close-up needs light: count the boughs between the subject and the sun
                    to_fol = fol[:, :3] - np.array([cx_u, cy_u + 0.32, cz_u], np.float32)
                    along = to_fol @ sun_u
                    shade = int(np.sum((along > 0.0) & (np.linalg.norm(to_fol - along[:, None] * sun_u, axis=1) < 0.8)))
                    # Try 16 approach azimuths at 2.85 m distance; strictly require ZERO understory leaves blocking camera or near sightline!
                    for k_az in range(16):
                        ang = k_az * (2.0 * math.pi / 16.0) + 0.2
                        dx_a, dz_a = math.cos(ang), math.sin(ang)
                        sx, sz = cx_u + 2.85 * dx_a, cz_u + 2.85 * dz_a
                        if abs(sx) > 0.42 * extent_m or abs(sz) > 0.42 * extent_m:
                            continue
                        ix = int(np.clip((sx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                        iz = int(np.clip((sz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                        wm_cam = float(wm[max(0, iz - 4) : min(ny, iz + 5), max(0, ix - 4) : min(nx, ix + 5)].max())
                        if wm_cam >= 0.04 and not wading:
                            continue
                        if req_dry_bg:
                            bg_wet = False
                            for bd in (2.0, 5.0, 8.0, 12.0, 16.0, 20.0):
                                bx_bg, bz_bg = cx_u - dx_a * bd, cz_u - dz_a * bd
                                if abs(bx_bg) > 0.47 * extent_m or abs(bz_bg) > 0.47 * extent_m:
                                    break
                                bix = int(np.clip((bx_bg / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                                biz = int(np.clip((bz_bg / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                                if wm[biz, bix] > 0.08:
                                    bg_wet = True
                                    break
                            if bg_wet:
                                continue
                        if _clear_of_trunks(sx, sz, t_xz, t_r) < 1.85:
                            continue
                        # Strict clearance from ALL understory plants around lens AND along the first 2.05 m of sightline!
                        rel_u = near_xz - np.array([sx, sz], np.float32)
                        d_cam_u = np.hypot(rel_u[:, 0], rel_u[:, 1])
                        min_u_cam = float(d_cam_u.min(initial=99.0))
                        if min_u_cam < (1.15 if eye_m < 1.0 else 0.6):
                            continue
                        # Sightline vector from camera (sx, sz) toward target (cx_u, cz_u) is (-dx_a, -dz_a)
                        fwd_u = rel_u[:, 0] * (-dx_a) + rel_u[:, 1] * (-dz_a)
                        lat_u = np.abs(-rel_u[:, 0] * (-dz_a) + rel_u[:, 1] * (-dx_a))
                        # Solid clutter (fallen logs, benches) also may not cover the subject itself or stand right behind it
                        reach = np.where(np.arange(len(near_xz)) < len(u_xz), 2.05 if eye_m < 1.0 else -1.0, 2.85 + 0.8)
                        blocks = (fwd_u > -0.25) & (fwd_u < reach) & (lat_u < 1.10)
                        if macro_subjects is not None:
                            blocks &= np.hypot(near_xz[:, 0] - cx_u, near_xz[:, 1] - cz_u) > 1.4  # the object at a given spot is the subject
                        if np.any(blocks):
                            continue
                        sy = _stand_y(sx, sz) + eye_m
                        if sy < cy_u + 0.35:
                            continue
                        if not _ray_clear_of_terrain(H, extent_m, np.array([sx, sy, sz], np.float32), np.array([cx_u, cy_u + 0.32, cz_u], np.float32), min_margin=0.22):
                            continue
                        # Reward nice cluster of 2..6 plants with clear lens approach & scenic background tree
                        sc = min(cnt, 6) * 2.2 + min(min_u_cam, 2.4) * 3.5 + (2.0 if 2.0 < clr_t < 7.0 else 0.0)
                        sc += 44.0 * _light(float(sx), float(sz), -dx_a, -dz_a, 5.0) + 14.0 * _sun_share(float(sx), float(sz), -dx_a, -dz_a, 12.0)
                        sc -= 2.0 * min(shade, 8) + 12.0 * min(_foliage_cover((sx, sy, sz), (cx_u, cy_u + 0.32, cz_u), 0.45, 0.28, 8.0)[1], 1.0)
                        if sc > best_m_sc:
                            best_m_sc = sc
                            best_mac_pos = (float(sx), float(sy), float(sz))
                            best_mac_tgt = (cx_u, cy_u + 0.32, cz_u)
                if best_mac_pos is not None:
                    break
            if best_mac_pos is not None and best_mac_tgt is not None:
                mac_pos, mac_tgt = best_mac_pos, best_mac_tgt
            else:
                # Fallback: pick the most open-sided dry plant and shoot cleanly from 1.25 m height looking downward!
                k_nn = min(2, len(subj_xz) - 1)
                best_open = int(np.argmax([float(np.partition(np.hypot(subj_xz[:, 0] - ux, subj_xz[:, 1] - uz), k_nn)[k_nn]) for ux, uz in du_arr[:40]]))
                mx, mz = float(du_arr[best_open, 0]), float(du_arr[best_open, 1])
                my = _stand_y(mx, mz)
                mac_pos = (mx + 2.3, max(my, _stand_y(mx + 2.3, mz + 1.6)) + 1.25, mz + 1.6)
                mac_tgt = (mx, my + 0.30, mz)
        else:
            mx, mz = float(subj_xz[0, 0]), float(subj_xz[0, 1])
            my = _stand_y(mx, mz)
            mac_pos = (mx + 2.1, max(my, _stand_y(mx + 2.1, mz + 1.5)) + 0.92, mz + 1.5)
            mac_tgt = (mx, my + 0.30, mz)
    else:
        if len(t_xz) > 0:
            mx, mz = float(t_xz[0, 0]), float(t_xz[0, 1])
        my = _stand_y(mx, mz)
        mac_pos = (mx + 2.2, max(my, _stand_y(mx + 2.2, mz + 1.5)) + 0.92, mz + 1.5)
        mac_tgt = (mx, my + 0.38, mz)

    vis_cloud_ovr = 0.0 if _frustum_hits_sky_hash_cliff(vis_pos, vis_tgt, focal_mm=36.0) else None
    a_cloud_ovr   = 0.0 if _frustum_hits_sky_hash_cliff(best_a_pos, best_a_tgt, focal_mm=36.0) else None
    b_cloud_ovr   = 0.0 if _frustum_hits_sky_hash_cliff(best_b_pos, best_b_tgt, focal_mm=28.0) else None
    feat_lbl = "Inside Shoreline/Creek (1.65m)" if has_water else ("Inside Street/Crosswalk (1.65m)" if "Urban" in biome_title else "Inside Arroyo/Wash (1.65m)")
    return [
        CameraShot("aerial_overview",    f"1. {biome_title} - Aerial Watershed Overview", aer_pos, aer_tgt, focal_mm=34.0, spp=spp_overview, weather_cmd=weather_cmd),
        CameraShot("midslope_vista",     f"2. {biome_title} - Mid-Slope Vista",           vis_pos, vis_tgt, focal_mm=36.0, spp=spp_overview, weather_cmd=weather_cmd, cloud_cover_override=vis_cloud_ovr),
        CameraShot("inside_eye_level_a", f"3. INSIDE BIOME - Interior Eye-Level (1.45m)", best_a_pos, best_a_tgt, focal_mm=36.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=a_cloud_ovr),
        CameraShot("inside_eye_level_b", f"4. INSIDE BIOME - {feat_lbl}",                 best_b_pos, best_b_tgt, focal_mm=28.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=b_cloud_ovr),
        CameraShot("canopy_upward",      f"5. INSIDE BIOME - Canopy Upward Backlit",      up_pos, up_tgt, focal_mm=26.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=0.0),
        CameraShot("ground_macro",       f"6. Ground Macro Close-Up (0.9m)",              mac_pos, mac_tgt, focal_mm=40.0, spp=spp_inside, weather_cmd=weather_cmd),
    ]
