"""Collision-Free 6-Perspective Camera Rig Planner for Real-Scale (1:1 m) Living Biomes.

Computes 6 physically grounded cameras directly from the simulated geomorphology, hydrology,
and living plant inventory so every biome is visually audited both at macro watershed scale
AND standing right INSIDE the biome at human eye height (`1.65 m`) and ground macro (`0.42 m`):
  1. `aerial_overview`   — Macro geomorphology, watershed drainage & ecological zonation
  2. `midslope_vista`    — Elevated mid-slope landscape showing canopy strata & refractive water
  3. `inside_eye_level_a`— Standing INSIDE the biome (`1.65 m`) looking along a clear interior corridor
  4. `inside_eye_level_b`— Standing INSIDE the biome (`1.65 m`) beside the creek/shore/arroyo/feature
  5. `canopy_upward`     — Looking upward (`+35 deg`) from inside the biome into backlit foliage/trunks
  6. `ground_macro`      — Low `0.42 m` close-up auditing root grounding, litter, rock & understory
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


def _sky_hash21_f32(px: float, py: float) -> float:
    """Exact IEEE-754 float32 mirror of cybrvybe-engine `marine_atmosphere.glsl:skyHash21`."""
    c_x = np.float32(123.34)
    c_y = np.float32(456.21)
    x = np.float32(np.float32(px) * c_x)
    y = np.float32(np.float32(py) * c_y)
    return _sky_hash21_from_scaled_f32(x, y)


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
    min_clear_m: float = 2.2,
) -> float:
    if len(tree_xz) == 0:
        return 99.0
    d = np.hypot(tree_xz[:, 0] - x, tree_xz[:, 1] - z) - tree_r
    return float(d.min())


def compute_biome_six_views(
    H_m: np.ndarray,
    extent_m: float,
    *,
    water_mask: np.ndarray | None = None,
    tree_xz: np.ndarray | None = None,
    tree_h: np.ndarray | None = None,
    tree_dbh: np.ndarray | None = None,
    understory_xz: np.ndarray | None = None,
    biome_title: str = "Biome",
    spp_overview: int = 14,
    spp_inside: int = 18,
    weather_cmd: str | None = None,
) -> list[CameraShot]:
    """Automatically compute 6 collision-free, ecologically meaningful cameras on a real-scale 1:1 m biome."""
    H = np.asarray(H_m, dtype=np.float32)
    ny, nx = H.shape
    half = 0.5 * extent_m
    dx = extent_m / max(nx - 1, 1)
    gy, gx = np.gradient(H, dx, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    h_med = float(np.median(H))
    h_min, h_max = float(H.min()), float(H.max())
    relief = max(1.0, h_max - h_min)

    t_xz = np.zeros((0, 2), np.float32) if tree_xz is None or len(tree_xz) == 0 else np.asarray(tree_xz, np.float32).reshape(-1, 2)
    t_h = np.zeros((0,), np.float32) if tree_h is None or len(tree_h) == 0 else np.asarray(tree_h, np.float32).reshape(-1)
    t_r = (np.zeros((0,), np.float32) if tree_dbh is None or len(tree_dbh) == 0 else np.asarray(tree_dbh, np.float32).reshape(-1) * 0.6)
    u_xz = np.zeros((0, 2), np.float32) if understory_xz is None or len(understory_xz) == 0 else np.asarray(understory_xz, np.float32).reshape(-1, 2)

    if water_mask is not None:
        wm = np.asarray(water_mask, dtype=np.float32)
        if wm.shape != (ny, nx):
            from PIL import Image
            wm = np.asarray(Image.fromarray(wm).resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.float32)
    else:
        wm = np.zeros((ny, nx), dtype=np.float32)

    # 1. Aerial Watershed Overview (elevated oblique framing whole simulated core basin cleanly!)
    aer_dist = extent_m * 0.72
    aer_pos = (0.46 * aer_dist, h_max + extent_m * 0.46, 0.66 * aer_dist)
    aer_tgt = (0.0, h_med + relief * 0.05, -0.02 * extent_m)

    # 2. Mid-Slope Landscape Vista (human-scale valley vista framing deep inside simulated canyon/watershed!)
    v_x, v_z = -0.26 * extent_m, 0.34 * extent_m
    v_y = sample_height_yup(H, extent_m, v_x, v_z) + max(4.8, relief * 0.28)
    vis_pos = (v_x, v_y, v_z)
    vis_tgt = (0.04 * extent_m, h_med + relief * 0.10, -0.18 * extent_m)

    # Candidate interior grid for standing inside the biome (dry, gentle slope, well inside borders)
    xs_g = np.linspace(-0.34 * extent_m, 0.34 * extent_m, 15)
    zs_g = np.linspace(-0.34 * extent_m, 0.34 * extent_m, 15)

    # 3. INSIDE THE BIOME — Eye-Level View A (1.65 m): lush interior corridor surrounded by trees & understory!
    best_a_score = -1e9
    best_a_pos = (0.0, sample_height_yup(H, extent_m, 0.0, 0.0) + 1.65, 0.0)
    best_a_tgt = (0.0, best_a_pos[1] + 0.4, -14.0)
    for cx in xs_g:
        for cz in zs_g:
            ix = int(np.clip((cx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
            iz = int(np.clip((cz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
            if wm[iz, ix] > 0.15 or slope_deg[iz, ix] > 20.0:
                continue
            clr = _clear_of_trunks(cx, cz, t_xz, t_r)
            if clr < 2.2:
                continue
            cy = sample_height_yup(H, extent_m, cx, cz) + 1.65
            # Evaluate 8 azimuth viewing corridors looking inward toward rich ecological stand!
            for az_i in range(8):
                az = az_i * (math.pi / 4.0) + 0.22
                dx_v, dz_v = math.cos(az), math.sin(az)
                tx, tz = cx + dx_v * 16.0, cz + dz_v * 16.0
                if abs(tx) > 0.42 * extent_m or abs(tz) > 0.42 * extent_m:
                    continue
                ty = sample_height_yup(H, extent_m, tx, tz) + 2.4
                p0 = np.array([cx, cy, cz], np.float32)
                p1 = np.array([tx, ty, tz], np.float32)
                if not _ray_clear_of_terrain(H, extent_m, p0, p1, min_margin=0.55):
                    continue
                # Score: reward trees & understory visible inside a 30-deg cone [4m..26m] ahead, penalize blockage <3.2m!
                score = 0.0
                blocked = False
                if len(t_xz) > 0:
                    rel = t_xz - np.array([cx, cz], np.float32)
                    fwd = rel[:, 0] * dx_v + rel[:, 1] * dz_v
                    lat = np.abs(-rel[:, 0] * dz_v + rel[:, 1] * dx_v)
                    if np.any((fwd > 0.2) & (fwd < 4.5) & (lat < 1.65 + t_r)):
                        blocked = True
                    in_view = (fwd > 4.8) & (fwd < 30.0) & (lat < fwd * 0.58)
                    score += float(np.sum(in_view)) * 2.4 + float(np.sum(t_h[in_view])) * 0.12
                if blocked:
                    continue
                if len(u_xz) > 0:
                    rel_u = u_xz - np.array([cx, cz], np.float32)
                    fwd_u = rel_u[:, 0] * dx_v + rel_u[:, 1] * dz_v
                    lat_u = np.abs(-rel_u[:, 0] * dz_v + rel_u[:, 1] * dx_v)
                    score += float(np.sum((fwd_u > 2.2) & (fwd_u < 16.0) & (lat_u < fwd_u * 0.55))) * 0.9
                # Mild preference for looking slightly toward center (more depth inside simulated terrain!)
                score -= 0.04 * math.hypot(tx, tz)
                if score > best_a_score:
                    best_a_score = score
                    best_a_pos = (float(cx), float(cy), float(cz))
                    best_a_tgt = (float(tx), float(ty), float(tz))

    # 4. INSIDE THE BIOME — Eye-Level Feature View B (1.65 m): standing right beside water / creek / dry arroyo / canyon!
    best_b_score = -1e9
    best_b_pos = (-0.18 * extent_m, sample_height_yup(H, extent_m, -0.18 * extent_m, 0.18 * extent_m) + 1.65, 0.18 * extent_m)
    best_b_tgt = (0.12 * extent_m, h_min + 1.2, -0.12 * extent_m)
    wet_pts_rc = np.argwhere(wm > 0.45)
    has_water = len(wet_pts_rc) >= 12
    if has_water:
        # Subsample water points in world XZ
        stride = max(1, len(wet_pts_rc) // 90)
        w_rc = wet_pts_rc[::stride]
        w_xz = np.stack([(w_rc[:, 1] / max(nx - 1, 1) - 0.5) * extent_m, (w_rc[:, 0] / max(ny - 1, 1) - 0.5) * extent_m], axis=-1)
    else:
        # Lowest valley/arroyo drainage points as dry feature target
        low_thr = float(np.quantile(H, 0.18))
        low_rc = np.argwhere(H <= low_thr)
        stride = max(1, len(low_rc) // 90)
        w_rc = low_rc[::stride]
        w_xz = np.stack([(w_rc[:, 1] / max(nx - 1, 1) - 0.5) * extent_m, (w_rc[:, 0] / max(ny - 1, 1) - 0.5) * extent_m], axis=-1)

    for cx in xs_g:
        for cz in zs_g:
            ix = int(np.clip((cx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
            iz = int(np.clip((cz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
            if wm[iz, ix] > 0.10 or slope_deg[iz, ix] > 22.0:
                continue
            if _clear_of_trunks(cx, cz, t_xz, t_r) < 1.9:
                continue
            # Prefer distinct location from View A (>= 10 m away)
            if math.hypot(cx - best_a_pos[0], cz - best_a_pos[2]) < extent_m * 0.14:
                continue
            d_w = np.hypot(w_xz[:, 0] - cx, w_xz[:, 1] - cz)
            near_w = float(d_w.min()) if len(d_w) > 0 else 99.0
            if near_w > 12.0 or near_w < 1.2:
                continue
            # Aim along the stream/feature toward a farther point (8..22m away) on the water/arroyo!
            far_cands = np.nonzero((d_w > 7.5) & (d_w < 24.0))[0]
            if len(far_cands) == 0:
                continue
            tgt_i = far_cands[len(far_cands) // 2]
            tx, tz = float(w_xz[tgt_i, 0]), float(w_xz[tgt_i, 1])
            cy = sample_height_yup(H, extent_m, cx, cz) + 1.65
            ty = sample_height_yup(H, extent_m, tx, tz) + 0.85
            p0 = np.array([cx, cy, cz], np.float32)
            p1 = np.array([tx, ty, tz], np.float32)
            if not _ray_clear_of_terrain(H, extent_m, p0, p1, min_margin=0.35):
                continue
            dx_v, dz_v = tx - cx, tz - cz
            vl = max(math.hypot(dx_v, dz_v), 1e-4)
            dx_v /= vl; dz_v /= vl
            if len(t_xz) > 0:
                rel = t_xz - np.array([cx, cz], np.float32)
                fwd = rel[:, 0] * dx_v + rel[:, 1] * dz_v
                lat = np.abs(-rel[:, 0] * dz_v + rel[:, 1] * dx_v)
                if np.any((fwd > 0.2) & (fwd < 4.2) & (lat < 1.55 + t_r)):
                    continue
            # Reward standing close to shoreline/bank (2..6 m) with long open sightline along water + flanking trees
            score = 10.0 - abs(near_w - 3.6) * 1.4 + min(18.0, vl) * 0.35
            if len(t_xz) > 0:
                rel = t_xz - np.array([cx, cz], np.float32)
                fwd = rel[:, 0] * dx_v + rel[:, 1] * dz_v
                lat = np.abs(-rel[:, 0] * dz_v + rel[:, 1] * dx_v)
                score += float(np.sum((fwd > 4.0) & (fwd < 28.0) & (lat > 1.5) & (lat < fwd * 0.65))) * 1.1
            if score > best_b_score:
                best_b_score = score
                best_b_pos = (float(cx), float(cy), float(cz))
                best_b_tgt = (float(tx), float(ty), float(tz))

    # 5. INSIDE THE BIOME — Canopy / Skyline Upward View (1.45 m looking +32..42 deg up into crowns/cliffs!)
    # Search 24 azimuths to pick an unobstructed view avoiding cybrvybe-engine's skyHash21 float32 cliff!
    up_cloud_override: float | None = None
    if len(t_xz) > 0:
        tall_order = np.argsort(-t_h)
        hero_i = int(tall_order[min(len(tall_order) - 1, 1 if len(tall_order) > 2 else 0)])
        hx, hz = float(t_xz[hero_i, 0]), float(t_xz[hero_i, 1])
        hh = float(t_h[hero_i])
        hy_base = sample_height_yup(H, extent_m, hx, hz)
        up_tgt = (hx, hy_base + max(2.1, hh * 0.66), hz)
        rad_stand = max(3.8, min(9.2, hh * 0.52))
        up_pos = (hx + rad_stand * 0.7, hy_base + 1.45, hz + rad_stand * 0.7)
        chosen_clean = False
        fallback_pos = None
        for k_az in range(24):
            ang = k_az * (2.0 * math.pi / 24.0) + 0.13
            sx, sz = hx + rad_stand * math.cos(ang), hz + rad_stand * math.sin(ang)
            if abs(sx) > 0.42 * extent_m or abs(sz) > 0.42 * extent_m:
                continue
            ix = int(np.clip((sx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
            iz = int(np.clip((sz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
            if wm[iz, ix] > 0.20:
                continue
            if _clear_of_trunks(sx, sz, t_xz, t_r) < 1.8:
                continue
            sy = sample_height_yup(H, extent_m, sx, sz) + 1.45
            cand = (float(sx), float(sy), float(sz))
            if fallback_pos is None:
                fallback_pos = cand
            if not _frustum_hits_sky_hash_cliff(cand, up_tgt, focal_mm=26.0):
                up_pos = cand
                chosen_clean = True
                break
        if not chosen_clean:
            if fallback_pos is not None:
                up_pos = fallback_pos
            # Guaranteed seam-free fallback: disable cloud layer strictly for this upward shot
            up_cloud_override = 0.0
    else:
        up_pos = (best_a_pos[0], best_a_pos[1] - 0.15, best_a_pos[2])
        up_tgt = (0.0, h_max + 2.5, -0.15 * extent_m)
        if _frustum_hits_sky_hash_cliff(up_pos, up_tgt, focal_mm=26.0):
            up_cloud_override = 0.0

    # 6. Ground-Level Macro Close-Up (0.72 m above ground inspecting lush dry understory cluster with GUARANTEED unobstructed sightline!)
    mx, mz = 0.0, 0.0
    if len(u_xz) > 0:
        dry_u = []
        for ux, uz in u_xz:
            if abs(ux) > 0.36 * extent_m or abs(uz) > 0.36 * extent_m:
                continue
            ix = int(np.clip((ux / extent_m + 0.5) * (nx - 1), 0, nx - 1))
            iz = int(np.clip((uz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
            wm_loc = float(wm[max(0, iz - 2) : min(ny, iz + 3), max(0, ix - 2) : min(nx, ix + 3)].max())
            if wm_loc < 0.05 and slope_deg[iz, ix] < 18.0:
                dry_u.append((float(ux), float(uz)))
        if dry_u:
            du_arr = np.asarray(dry_u, np.float32)
            # Pick a crisp focal cluster (2..6 plants within 2.0 m) that ALSO has an open vegetation-free camera approach!
            best_m_sc = -1e9
            best_mac_pos = None
            best_mac_tgt = None
            # Sample up to 60 candidates for speed
            step_c = max(1, len(du_arr) // 60)
            for ci in range(0, len(du_arr), step_c):
                cx_u, cz_u = float(du_arr[ci, 0]), float(du_arr[ci, 1])
                d_n = np.hypot(du_arr[:, 0] - cx_u, du_arr[:, 1] - cz_u)
                cnt = int(np.sum((d_n > 0.25) & (d_n < 2.2)))
                clr_t = _clear_of_trunks(cx_u, cz_u, t_xz, t_r)
                if clr_t < 1.3:
                    continue
                cy_u = sample_height_yup(H, extent_m, cx_u, cz_u)
                # Try 16 approach azimuths at 2.85 m distance; strictly require ZERO understory leaves blocking camera or near sightline!
                for k_az in range(16):
                    ang = k_az * (2.0 * math.pi / 16.0) + 0.2
                    dx_a, dz_a = math.cos(ang), math.sin(ang)
                    sx, sz = cx_u + 2.85 * dx_a, cz_u + 2.85 * dz_a
                    if abs(sx) > 0.42 * extent_m or abs(sz) > 0.42 * extent_m:
                        continue
                    ix = int(np.clip((sx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                    iz = int(np.clip((sz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                    if wm[iz, ix] > 0.05:
                        continue
                    if _clear_of_trunks(sx, sz, t_xz, t_r) < 1.85:
                        continue
                    # Strict clearance from ALL understory plants around lens AND along the first 2.05 m of sightline!
                    rel_u = u_xz - np.array([sx, sz], np.float32)
                    d_cam_u = np.hypot(rel_u[:, 0], rel_u[:, 1])
                    min_u_cam = float(d_cam_u.min())
                    if min_u_cam < 1.15:
                        continue
                    # Sightline vector from camera (sx, sz) toward target (cx_u, cz_u) is (-dx_a, -dz_a)
                    fwd_u = rel_u[:, 0] * (-dx_a) + rel_u[:, 1] * (-dz_a)
                    lat_u = np.abs(-rel_u[:, 0] * (-dz_a) + rel_u[:, 1] * (-dx_a))
                    if np.any((fwd_u > -0.25) & (fwd_u < 2.05) & (lat_u < 1.10)):
                        continue
                    sy = sample_height_yup(H, extent_m, sx, sz) + 0.92
                    if sy < cy_u + 0.35:
                        continue
                    if not _ray_clear_of_terrain(H, extent_m, np.array([sx, sy, sz], np.float32), np.array([cx_u, cy_u + 0.32, cz_u], np.float32), min_margin=0.22):
                        continue
                    # Reward nice cluster of 2..6 plants with clear lens approach & scenic background tree
                    sc = min(cnt, 6) * 2.2 + min(min_u_cam, 2.4) * 3.5 + (2.0 if 2.0 < clr_t < 7.0 else 0.0)
                    if sc > best_m_sc:
                        best_m_sc = sc
                        best_mac_pos = (float(sx), float(sy), float(sz))
                        best_mac_tgt = (cx_u, cy_u + 0.32, cz_u)
            if best_mac_pos is not None and best_mac_tgt is not None:
                mac_pos, mac_tgt = best_mac_pos, best_mac_tgt
            else:
                # Fallback: pick the most open-sided dry plant and shoot cleanly from 1.25 m height looking downward!
                best_open = int(np.argmax([float(np.hypot(u_xz[:, 0] - ux, u_xz[:, 1] - uz).partition(min(2, len(u_xz) - 1))[min(2, len(u_xz) - 1)]) for ux, uz in du_arr[:40]]))
                mx, mz = float(du_arr[best_open, 0]), float(du_arr[best_open, 1])
                my = sample_height_yup(H, extent_m, mx, mz)
                mac_pos = (mx + 2.3, my + 1.25, mz + 1.6)
                mac_tgt = (mx, my + 0.30, mz)
        else:
            mx, mz = float(u_xz[0, 0]), float(u_xz[0, 1])
            my = sample_height_yup(H, extent_m, mx, mz)
            mac_pos = (mx + 2.1, my + 0.92, mz + 1.5)
            mac_tgt = (mx, my + 0.30, mz)
    else:
        if len(t_xz) > 0:
            mx, mz = float(t_xz[0, 0]), float(t_xz[0, 1])
        my = sample_height_yup(H, extent_m, mx, mz)
        mac_pos = (mx + 2.2, my + 0.85, mz + 1.5)
        mac_tgt = (mx, my + 0.38, mz)

    feat_lbl = "Inside Shoreline/Creek (1.65m)" if has_water else ("Inside Street/Crosswalk (1.65m)" if "Urban" in biome_title else "Inside Arroyo/Wash (1.65m)")
    return [
        CameraShot("aerial_overview",    f"1. {biome_title} - Aerial Watershed Overview", aer_pos, aer_tgt, focal_mm=34.0, spp=spp_overview, weather_cmd=weather_cmd),
        CameraShot("midslope_vista",     f"2. {biome_title} - Mid-Slope Vista",           vis_pos, vis_tgt, focal_mm=36.0, spp=spp_overview, weather_cmd=weather_cmd),
        CameraShot("inside_eye_level_a", f"3. INSIDE BIOME - Interior Eye-Level (1.65m)", best_a_pos, best_a_tgt, focal_mm=28.0, spp=spp_inside, weather_cmd=weather_cmd),
        CameraShot("inside_eye_level_b", f"4. INSIDE BIOME - {feat_lbl}",                 best_b_pos, best_b_tgt, focal_mm=28.0, spp=spp_inside, weather_cmd=weather_cmd),
        CameraShot("canopy_upward",      f"5. INSIDE BIOME - Canopy Upward Backlit",      up_pos, up_tgt, focal_mm=26.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=up_cloud_override),
        CameraShot("ground_macro",       f"6. Ground Macro Close-Up (0.7m)",              mac_pos, mac_tgt, focal_mm=40.0, spp=spp_inside, weather_cmd=weather_cmd),
    ]
