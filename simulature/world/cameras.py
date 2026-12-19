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
    dead_xz: np.ndarray | None = None,
    tree_species: list[str] | None = None,
    par_ground: np.ndarray | None = None,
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
    d_xz = np.zeros((0, 2), np.float32) if dead_xz is None or len(dead_xz) == 0 else np.asarray(dead_xz, np.float32).reshape(-1, 2)
    u_xz = np.zeros((0, 2), np.float32) if understory_xz is None or len(understory_xz) == 0 else np.asarray(understory_xz, np.float32).reshape(-1, 2)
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
    best_vis = None
    best_vis_key = (999999, 1e9)
    for fx_v, fz_v in vis_cands:
        v_x, v_z = fx_v * extent_m, fz_v * extent_m
        v_y = sample_height_yup(H, extent_m, v_x, v_z) + max(5.6, relief * 0.32)
        n_blk_v = 0
        top_blk_y = v_y
        if len(t_xz) > 0:
            dx_vs, dz_vs = vis_tgt[0] - v_x, vis_tgt[2] - v_z
            vl_vs = max(math.hypot(dx_vs, dz_vs), 1e-4)
            dx_vs /= vl_vs; dz_vs /= vl_vs
            rel_vs = t_xz - np.array([v_x, v_z], np.float32)
            d_cam_vs = np.hypot(rel_vs[:, 0], rel_vs[:, 1])
            fwd_vs = rel_vs[:, 0] * dx_vs + rel_vs[:, 1] * dz_vs
            alat_vs = np.abs(-rel_vs[:, 0] * dz_vs + rel_vs[:, 1] * dx_vs)
            hit_vs = (d_cam_vs < np.maximum(5.5, t_h * 0.42)) | ((fwd_vs > 0.0) & (fwd_vs < 11.0) & (alat_vs < np.maximum(4.0, t_h * 0.36)))
            for hi in np.nonzero(hit_vs)[0]:
                ty_tree = sample_height_yup(H, extent_m, float(t_xz[hi, 0]), float(t_xz[hi, 1])) + float(t_h[hi])
                if ty_tree > v_y - 1.5:
                    n_blk_v += 1
                    top_blk_y = max(top_blk_y, ty_tree)
        if n_blk_v > 0:
            v_y_adj = min(h_max + extent_m * 0.24, max(v_y, top_blk_y + 1.8))
        else:
            v_y_adj = v_y
        cand_key = (n_blk_v, v_y_adj)
        if cand_key < best_vis_key:
            best_vis_key = cand_key
            best_vis = (v_x, v_y_adj, v_z)
    vis_pos = best_vis if best_vis is not None else (-0.26 * extent_m, sample_height_yup(H, extent_m, -0.26 * extent_m, 0.34 * extent_m) + max(5.6, relief * 0.32), 0.34 * extent_m)

    # Candidate interior grid for standing inside the biome (dry, gentle slope, well inside borders)
    xs_g = np.linspace(-0.34 * extent_m, 0.34 * extent_m, 15)
    zs_g = np.linspace(-0.34 * extent_m, 0.34 * extent_m, 15)

    # 3. INSIDE THE BIOME — Eye-Level View A (1.45 m, 36 mm): stand in open meadow looking straight into a wide dense tree wall!
    best_a_score = -1e9
    best_a_pos = (0.0, sample_height_yup(H, extent_m, 0.0, 0.0) + 1.45, 0.0)
    best_a_tgt = (0.0, best_a_pos[1] + 1.2, -16.0)
    for req_clr, req_blk in ((2.8, 9.5), (1.2, 6.5)):
        for cx in xs_g:
            for cz in zs_g:
                ix = int(np.clip((cx / extent_m + 0.5) * (nx - 1), 0, nx - 1))
                iz = int(np.clip((cz / extent_m + 0.5) * (ny - 1), 0, ny - 1))
                if wm[iz, ix] > 0.12 or slope_deg[iz, ix] > 20.0:
                    continue
                if len(t_xz) > 0:
                    clr = float((np.hypot(t_xz[:, 0] - cx, t_xz[:, 1] - cz) - crown_clr).min())
                else:
                    clr = 99.0
                if clr < req_clr:
                    continue
                cy = sample_height_yup(H, extent_m, cx, cz) + 1.45
                for az_i in range(12):
                    az = az_i * (math.pi / 6.0) + 0.18
                    dx_v, dz_v = math.cos(az), math.sin(az)
                    tx, tz = cx + dx_v * 18.0, cz + dz_v * 18.0
                    if abs(tx) > 0.44 * extent_m or abs(tz) > 0.44 * extent_m:
                        continue
                    ty = sample_height_yup(H, extent_m, tx, tz) + 3.2
                    p0 = np.array([cx, cy, cz], np.float32)
                    p1 = np.array([tx, ty, tz], np.float32)
                    if not _ray_clear_of_terrain(H, extent_m, p0, p1, min_margin=0.45):
                        continue
                    score = 0.0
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
                if np.any((fwd > 0.2) & (fwd < 5.0) & (lat < np.maximum(2.0, t_h * 0.18))):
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

    # 5. INSIDE THE BIOME — Canopy / Skyline Upward View (1.45 m looking +32..42 deg up into sunlit backlit crowns!)
    # Search 24 azimuths to pick the brightest open sun-facing backlit crown avoiding skyHash21 float32 cliffs!
    up_cloud_override: float | None = None
    if len(t_xz) > 0:
        _up_pref = {"ponderosa_pine", "coast_redwood", "savanna_acacia", "black_oak"}
        if tree_species is not None and len(tree_species) == len(t_xz):
            pref_idx = [i for i, sp in enumerate(tree_species) if sp in _up_pref]
        else:
            pref_idx = []
        if pref_idx:
            pref_order = sorted(pref_idx, key=lambda i: -float(t_h[i]))
            hero_i = int(pref_order[min(len(pref_order) - 1, 1 if len(pref_order) > 2 else 0)])
        else:
            tall_order = np.argsort(-t_h)
            hero_i = int(tall_order[min(len(tall_order) - 1, 1 if len(tall_order) > 2 else 0)])
        hx, hz = float(t_xz[hero_i, 0]), float(t_xz[hero_i, 1])
        hh = float(t_h[hero_i])
        hy_base = sample_height_yup(H, extent_m, hx, hz)
        up_tgt = (hx, hy_base + max(2.8, hh * 0.76), hz)
        rad_stand = max(7.2, min(12.2, hh * 0.64))
        up_pos = (hx + rad_stand * 0.7, hy_base + 1.45, hz + rad_stand * 0.7)
        chosen_clean = False
        best_up_sc = -1e9
        best_fb_sc = -1e9
        fallback_pos = None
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
            if clr_s < 1.8:
                continue
            if len(d_xz) > 0 and float(np.hypot(d_xz[:, 0] - sx, d_xz[:, 1] - sz).min()) < 4.5:
                continue
            # Also reject any dead snag stub sitting along the first 4.5 m of the upward sightline!
            if len(d_xz) > 0:
                dv_x, dv_z = up_tgt[0] - sx, up_tgt[2] - sz
                dl = max(math.hypot(dv_x, dv_z), 1e-4)
                dv_x /= dl; dv_z /= dl
                rd = d_xz - np.array([sx, sz], np.float32)
                fd = rd[:, 0] * dv_x + rd[:, 1] * dv_z
                ld = np.abs(-rd[:, 0] * dv_z + rd[:, 1] * dv_x)
                if np.any((fd > 0.0) & (fd < min(4.5, dl)) & (ld < 1.8)):
                    continue
            sy = sample_height_yup(H, extent_m, sx, sz) + 1.45
            cand = (float(sx), float(sy), float(sz))
            # Score open sunlit crown side: prefer wider trunk clearance + sun-side hemisphere (-0.74, +0.54)
            sun_align = (ca_a * -0.74 + sa_a * 0.54)
            up_sc = min(clr_s, 6.0) * 2.0 + sun_align * 4.5
            # Penalize dense background trees directly behind hero crown so bright sky peeks through!
            if len(t_xz) > 0:
                to_x, to_z = -ca_a, -sa_a
                rt = t_xz - np.array([hx, hz], np.float32)
                ft = rt[:, 0] * to_x + rt[:, 1] * to_z
                lt = np.abs(-rt[:, 0] * to_z + rt[:, 1] * to_x)
                up_sc -= float(np.sum((ft > 1.5) & (ft < 18.0) & (lt < 5.5))) * 3.0
            if up_sc > best_fb_sc:
                best_fb_sc = up_sc
                fallback_pos = cand
            if not _frustum_hits_sky_hash_cliff(cand, up_tgt, focal_mm=26.0):
                if up_sc > best_up_sc:
                    best_up_sc = up_sc
                    up_pos = cand
                    chosen_clean = True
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
            wm_loc = float(wm[max(0, iz - 4) : min(ny, iz + 5), max(0, ix - 4) : min(nx, ix + 5)].max())
            if wm_loc < 0.04 and slope_deg[iz, ix] < 18.0:
                dry_u.append((float(ux), float(uz)))
        if dry_u:
            du_arr = np.asarray(dry_u, np.float32)
            # Pick a crisp focal cluster (2..6 plants within 2.0 m) that ALSO has an open vegetation-free camera approach!
            best_m_sc = -1e9
            best_mac_pos = None
            best_mac_tgt = None
            # Prefer dry-background sightlines first, falling back gracefully if water is everywhere behind target
            step_c = max(1, len(du_arr) // 60)
            for req_dry_bg in (True, False):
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
                        wm_cam = float(wm[max(0, iz - 4) : min(ny, iz + 5), max(0, ix - 4) : min(nx, ix + 5)].max())
                        if wm_cam >= 0.04:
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
                if best_mac_pos is not None:
                    break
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

    vis_cloud_ovr = 0.0 if _frustum_hits_sky_hash_cliff(vis_pos, vis_tgt, focal_mm=36.0) else None
    a_cloud_ovr   = 0.0 if _frustum_hits_sky_hash_cliff(best_a_pos, best_a_tgt, focal_mm=36.0) else None
    b_cloud_ovr   = 0.0 if _frustum_hits_sky_hash_cliff(best_b_pos, best_b_tgt, focal_mm=28.0) else None
    feat_lbl = "Inside Shoreline/Creek (1.65m)" if has_water else ("Inside Street/Crosswalk (1.65m)" if "Urban" in biome_title else "Inside Arroyo/Wash (1.65m)")
    return [
        CameraShot("aerial_overview",    f"1. {biome_title} - Aerial Watershed Overview", aer_pos, aer_tgt, focal_mm=34.0, spp=spp_overview, weather_cmd=weather_cmd),
        CameraShot("midslope_vista",     f"2. {biome_title} - Mid-Slope Vista",           vis_pos, vis_tgt, focal_mm=36.0, spp=spp_overview, weather_cmd=weather_cmd, cloud_cover_override=vis_cloud_ovr),
        CameraShot("inside_eye_level_a", f"3. INSIDE BIOME - Interior Eye-Level (1.45m)", best_a_pos, best_a_tgt, focal_mm=36.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=a_cloud_ovr),
        CameraShot("inside_eye_level_b", f"4. INSIDE BIOME - {feat_lbl}",                 best_b_pos, best_b_tgt, focal_mm=28.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=b_cloud_ovr),
        CameraShot("canopy_upward",      f"5. INSIDE BIOME - Canopy Upward Backlit",      up_pos, up_tgt, focal_mm=26.0, spp=spp_inside, weather_cmd=weather_cmd, cloud_cover_override=up_cloud_override),
        CameraShot("ground_macro",       f"6. Ground Macro Close-Up (0.7m)",              mac_pos, mac_tgt, focal_mm=40.0, spp=spp_inside, weather_cmd=weather_cmd),
    ]
