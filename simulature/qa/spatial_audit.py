"""SamG / EnglandRPG-Inspired Quantitative Spatial, Terrain-Edge, UV/Repetition & Tile-Diff QA Suite.

Turns subjective "make the scene look more realistic" iteration into hard, measurable spatial & visual
engineering diagnostics:
  1. 50 cm World Coverage Grid Scanner (`scan_50cm_coverage_grid`):
     Rasterizes the camera-visible valley corridor at 0.50 m cells, flags bare uncovered dirt patches
     (> 1.5 m^2) inside the view frustum with exact world (x, z) centroids.
  2. Terrain Slope, Curvature & Sharp-Edge Heatmap (`analyze_terrain_sharp_edges`):
     Computes gradient slope, Laplacian kink energy, and unnatural seam/crease sharpness across both
     the 256 m valley and 2 km alpine mountain massif.
  3. Whole-Scene UV Stretch & Repetition/Clustering Audit (`audit_mesh_uv_stretch`,
     `audit_repetition_and_clustering`):
     Measures per-mesh UV-to-world Jacobian distortion, Clark-Evans ecological clustering index R,
     close identical-archetype clone pairs, and 2D FFT periodicity on rendered tiles.
  4. 4x3 Tile-by-Tile Reference-vs-Render Visual Diff (`compare_render_vs_reference_tiles`):
     Divides engine render and a matched-composition photographic reference into 12 labeled tiles
     (A1..D3), scores per-tile luminance, contrast, warm/cool color balance, and Laplacian micro-detail,
     and renders a color-coded audit sheet highlighting the exact worst failing tiles.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import convolve, label

from simulature.foundry.gltf_pack import MeshAsset
from simulature.sim.sierra_world_solver import SierraWorldState


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    try:
        name = "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"
        return ImageFont.truetype(name, size)
    except Exception:
        return ImageFont.load_default()


def _frustum_mask_xz(
    xx: np.ndarray,
    zz: np.ndarray,
    cam_pos: tuple[float, float, float],
    cam_target: tuple[float, float, float],
    focal_mm: float = 28.0,
    aspect: float = 16.0 / 9.0,
    max_dist_m: float = 34.0,
) -> np.ndarray:
    """Project camera horizontal view cone onto 2D (x, z) grid cells."""
    cx, _, cz = cam_pos
    tx, _, tz = cam_target
    dx, dz = tx - cx, tz - cz
    fl = max(math.hypot(dx, dz), 1e-6)
    fx, fz = dx / fl, dz / fl
    rx, rz = -fz, fx  # horizontal right vector in XZ
    # 36 mm full-frame sensor width -> horizontal half-FOV
    half_hfov = math.atan((36.0 * 0.5) / max(focal_mm, 8.0))
    tan_h = math.tan(half_hfov) * 1.04
    vx = xx - cx
    vz = zz - cz
    fwd = vx * fx + vz * fz
    lat = np.abs(vx * rx + vz * rz)
    return (fwd >= 1.2) & (fwd <= max_dist_m) & (lat <= fwd * tan_h + 0.6)


def scan_50cm_coverage_grid(
    state: SierraWorldState,
    *,
    cam_pos: tuple[float, float, float] = (3.80, 1.62, 5.95),
    cam_target: tuple[float, float, float] = (-0.55, 2.10, -4.60),
    focal_mm: float = 28.0,
    cell_m: float = 0.50,
    x_bounds: tuple[float, float] = (-18.0, 18.0),
    z_bounds: tuple[float, float] = (-28.0, 10.0),
    extra_log_capsules: list[tuple[tuple[float, float], tuple[float, float], float]] | None = None,
) -> dict[str, Any]:
    """Scan the visible Sierra corridor in 50 cm cells to detect bare uncovered terrain patches."""
    xs = np.arange(x_bounds[0] + cell_m * 0.5, x_bounds[1], cell_m, dtype=np.float32)
    zs = np.arange(z_bounds[0] + cell_m * 0.5, z_bounds[1], cell_m, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs, indexing="xy")  # (nz, nx)
    nz, nx = xx.shape

    water_d = state.sample_field(state.water_depth_m, xx, zz)
    root_sdf = state.sample_field(state.root_sdf_m, xx, zz)
    rock_sdf = state.sample_field(state.rock_sdf_m, xx, zz)

    is_water = water_d > 0.025
    cov_rock = (rock_sdf <= 0.14)
    cov_wood = (root_sdf <= 0.18)
    cov_veg = np.zeros((nz, nx), dtype=bool)
    cov_litter = np.zeros((nz, nx), dtype=bool)

    def _stamp_disk(mask: np.ndarray, cx: float, cz: float, rad: float) -> None:
        if cx < x_bounds[0] - rad or cx > x_bounds[1] + rad or cz < z_bounds[0] - rad or cz > z_bounds[1] + rad:
            return
        d2 = (xx - cx) ** 2 + (zz - cz) ** 2
        mask |= (d2 <= rad * rad)

    # Stamp all vegetation, rocks, trees, and micro-litter onto 50 cm cells
    for f in state.hero_3d_ferns:
        _stamp_disk(cov_veg, float(f["x"]), float(f["z"]), 0.62 * float(f["scale"]))
    for f in state.lod1_ferns:
        _stamp_disk(cov_veg, float(f["x"]), float(f["z"]), 0.72 * float(f["scale"]))
    for m in state.moss_tufts:
        _stamp_disk(cov_veg, float(m["x"]), float(m["z"]), 0.34 * float(m["scale"]))
    for s in state.sedges:
        _stamp_disk(cov_veg, float(s["x"]), float(s["z"]), 0.44 * float(s["scale"]))
    for sh in state.shrubs:
        _stamp_disk(cov_veg, float(sh["x"]), float(sh["z"]), 0.85 * float(sh["scale"]))
    for st in state.stream_stones:
        _stamp_disk(cov_rock, float(st["x"]), float(st["z"]), max(0.28, 0.38 * float(st["scale"])))
    for lt in state.surface_litter:
        _stamp_disk(cov_litter, float(lt["x"]), float(lt["z"]), 0.26 * float(lt["scale"]))
    for tr in state.valley_trees:
        _stamp_disk(cov_wood, float(tr["x"]), float(tr["z"]), 0.75 * float(tr.get("sxz", 1.0)))
    _stamp_disk(cov_wood, state.hero_pine_xz[0], state.hero_pine_xz[1], 1.10)

    # Stamp hero fallen nurse logs & fallen creek bridge capsules
    capsules = list(extra_log_capsules or [])
    if not capsules:
        capsules = [
            ((-2.85, 1.35), (0.25, 1.92), 0.32),
            ((-5.40, 2.85), (-2.15, 4.10), 0.28),
            ((4.35, -3.10), (7.45, -1.85), 0.28),
            ((-3.80, -7.20), (-0.45, -8.35), 0.30),
            ((-2.95, -5.45), (4.85, -8.85), 0.45),
            ((-7.30, -3.10), (-2.35, -9.85), 0.36),
        ]
    for (x0, z0), (x1, z1), rad in capsules:
        dx, dz = x1 - x0, z1 - z0
        l2 = dx * dx + dz * dz + 1e-6
        t = np.clip(((xx - x0) * dx + (zz - z0) * dz) / l2, 0.0, 1.0)
        d2 = (xx - (x0 + t * dx)) ** 2 + (zz - (z0 + t * dz)) ** 2
        cov_wood |= (d2 <= rad * rad)

    covered = cov_veg | cov_rock | cov_wood | cov_litter
    in_frustum = _frustum_mask_xz(xx, zz, cam_pos, cam_target, focal_mm=focal_mm, max_dist_m=30.0)
    dry_frustum = in_frustum & (~is_water)
    bare_frustum = dry_frustum & (~covered)

    # Connected-component analysis of uncovered bare terrain patches inside camera frustum
    lbl, n_comp = label(bare_frustum)
    cell_area = cell_m * cell_m
    bare_patches: list[dict[str, Any]] = []
    large_bare_mask = np.zeros_like(bare_frustum)
    for ci in range(1, n_comp + 1):
        cm = (lbl == ci)
        n_cells = int(cm.sum())
        area_m2 = round(n_cells * cell_area, 2)
        if area_m2 >= 1.50:
            large_bare_mask |= cm
            cx_p = float(xx[cm].mean())
            cz_p = float(zz[cm].mean())
            dist_c = math.hypot(cx_p - cam_pos[0], cz_p - cam_pos[2])
            bare_patches.append({
                "area_m2": area_m2,
                "cells": n_cells,
                "centroid_xz": [round(cx_p, 2), round(cz_p, 2)],
                "dist_from_cam_m": round(dist_c, 2),
            })
    bare_patches.sort(key=lambda d: (-d["area_m2"], d["dist_from_cam_m"]))

    n_dry = int(dry_frustum.sum())
    n_cov = int((dry_frustum & covered).sum())
    cov_pct = round(100.0 * n_cov / max(n_dry, 1), 1)
    fg_frustum = _frustum_mask_xz(xx, zz, cam_pos, cam_target, focal_mm=focal_mm, max_dist_m=14.0) & (~is_water)
    fg_cov_pct = round(100.0 * int((fg_frustum & covered).sum()) / max(int(fg_frustum.sum()), 1), 1)

    return {
        "cell_m": cell_m,
        "x_bounds": list(x_bounds),
        "z_bounds": list(z_bounds),
        "dry_frustum_cells": n_dry,
        "coverage_pct_frustum_30m": cov_pct,
        "coverage_pct_fg_14m": fg_cov_pct,
        "bare_patches_gt_1_5m2": len(bare_patches),
        "largest_bare_patch_m2": bare_patches[0]["area_m2"] if bare_patches else 0.0,
        "top_bare_patches": bare_patches[:6],
        # Raw arrays for heatmap rendering (stripped before JSON serialization)
        "_grid": {
            "xx": xx, "zz": zz, "is_water": is_water, "cov_veg": cov_veg,
            "cov_rock": cov_rock, "cov_wood": cov_wood, "cov_litter": cov_litter,
            "in_frustum": in_frustum, "bare_frustum": bare_frustum, "large_bare_mask": large_bare_mask,
        },
    }


def analyze_terrain_sharp_edges(state: SierraWorldState) -> dict[str, Any]:
    """Generate slope & sharp-edge / Laplacian kink heatmaps for both 256 m valley and 2 km mountain massif."""
    def _field_stats(h: np.ndarray, size_m: float, kink_thresh: float) -> dict[str, Any]:
        dx = size_m / max(h.shape[0] - 1, 1)
        gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / (2.0 * dx)
        gz = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) / (2.0 * dx)
        slope_mag = np.sqrt(gx * gx + gz * gz)
        slope_deg = np.degrees(np.arctan(slope_mag))
        lap_k = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        kink = np.abs(convolve(h.astype(np.float32), lap_k, mode="nearest")) / max(dx, 1e-4)
        # Exclude 2-cell border wrap
        sl_in = slope_deg[2:-2, 2:-2]
        kk_in = kink[2:-2, 2:-2]
        sharp_mask = (kink > kink_thresh)
        return {
            "dx_m": round(dx, 3),
            "p50_slope_deg": round(float(np.percentile(sl_in, 50)), 2),
            "p95_slope_deg": round(float(np.percentile(sl_in, 95)), 2),
            "max_slope_deg": round(float(sl_in.max()), 2),
            "p95_kink_ratio": round(float(np.percentile(kk_in, 95)), 4),
            "max_kink_ratio": round(float(kk_in.max()), 4),
            "sharp_edge_pct": round(float(sharp_mask[2:-2, 2:-2].mean() * 100.0), 3),
            "_slope_deg": slope_deg,
            "_kink": kink,
            "_sharp_mask": sharp_mask,
        }

    v_stats = _field_stats(state.elev_m, state.valley_size_m, kink_thresh=0.36)
    h_stats = _field_stats(state.horizon_elev_m, state.horizon_size_m, kink_thresh=0.58)
    # Verify exact C1 horizon stitch error along valley boundary (±124 m)
    pts = np.linspace(-110.0, 110.0, 41, dtype=np.float32)
    errs = []
    for xe, ze in [
        (pts, np.full_like(pts, -124.0)), (pts, np.full_like(pts, 124.0)),
        (np.full_like(pts, -124.0), pts), (np.full_like(pts, 124.0), pts),
    ]:
        hv = state.sample_field(state.elev_m, xe, ze)
        hh = state.sample_field(state.horizon_elev_m, xe, ze, size_m=state.horizon_size_m)
        errs.append(np.abs(hv - hh))
    all_err = np.concatenate(errs)
    return {
        "valley": v_stats,
        "horizon": h_stats,
        "valley_horizon_seam_median_m": round(float(np.median(all_err)), 3),
        "valley_horizon_seam_max_m": round(float(np.max(all_err)), 3),
    }


def audit_mesh_uv_stretch(meshes: list[MeshAsset]) -> dict[str, Any]:
    """Detect UV stretching & texel-density distortion across scene meshes using world-vs-UV triangle Jacobians."""
    per_mesh: list[dict[str, Any]] = []
    flagged: list[str] = []
    for m in meshes:
        if m.uvs is None or len(m.indices) < 3:
            continue
        tm = m.indices.reshape(-1, 3)
        p0, p1, p2 = m.positions[tm[:, 0]], m.positions[tm[:, 1]], m.positions[tm[:, 2]]
        u0, u1, u2 = m.uvs[tm[:, 0]], m.uvs[tm[:, 1]], m.uvs[tm[:, 2]]
        # World triangle area & UV triangle area
        w_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        du1, du2 = u1 - u0, u2 - u0
        uv_area = 0.5 * np.abs(du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
        valid = (w_area > 1e-7) & (uv_area > 1e-10)
        if not np.any(valid):
            continue
        rate = np.sqrt(uv_area[valid] / w_area[valid])  # UV units per meter!
        p05 = float(np.percentile(rate, 5))
        p50 = float(np.percentile(rate, 50))
        p95 = float(np.percentile(rate, 95))
        stretch_ratio = round(p95 / max(p05, 1e-5), 2)
        entry = {
            "name": m.name,
            "tris": int(len(tm)),
            "median_uv_per_m": round(p50, 3),
            "p95_to_p05_stretch": stretch_ratio,
        }
        per_mesh.append(entry)
        # Skip intentionally non-uniform grids (valley terrain & 2km horizon use world-space UVs!) and tiny distant cards
        if stretch_ratio > 6.5 and not any(k in m.name for k in ("Terrain", "Horizon", "Needles", "Pinnae", "Tuft")):
            flagged.append(f"{m.name} ({stretch_ratio}x)")
    per_mesh.sort(key=lambda d: -d["p95_to_p05_stretch"])
    return {
        "meshes_audited": len(per_mesh),
        "flagged_uv_stretch": flagged[:8],
        "top_stretch_meshes": per_mesh[:8],
    }


def audit_repetition_and_clustering(
    state: SierraWorldState,
    render_png: Path | None = None,
) -> dict[str, Any]:
    """Measure ecological clustering (Clark-Evans R), close identical-clone pairs, and rendered FFT texture periodicity."""
    def _clark_evans(pts_xy: np.ndarray, area_m2: float) -> float:
        n = len(pts_xy)
        if n < 6 or area_m2 <= 1.0:
            return 1.0
        dmat = np.hypot(pts_xy[:, None, 0] - pts_xy[None, :, 0], pts_xy[:, None, 1] - pts_xy[None, :, 1])
        np.fill_diagonal(dmat, 1e9)
        r_obs = float(dmat.min(axis=1).mean())
        r_exp = 0.5 / math.sqrt(n / area_m2)
        return round(r_obs / max(r_exp, 1e-5), 3)

    # Check foreground ecological clustering (< 16 m from origin -> area ~804 m^2)
    fg_ferns = np.array([[f["x"], f["z"]] for f in state.hero_3d_ferns if math.hypot(f["x"], f["z"]) < 16.0], dtype=np.float32)
    fg_sedges = np.array([[s["x"], s["z"]] for s in state.sedges if math.hypot(s["x"], s["z"]) < 16.0], dtype=np.float32)
    fg_moss = np.array([[m["x"], m["z"]] for m in state.moss_tufts if math.hypot(m["x"], m["z"]) < 14.0], dtype=np.float32)

    ce_ferns = _clark_evans(fg_ferns, math.pi * 16.0 * 16.0)
    ce_sedges = _clark_evans(fg_sedges, math.pi * 16.0 * 16.0)
    ce_moss = _clark_evans(fg_moss, math.pi * 14.0 * 14.0)

    # Count close identical-archetype clones in foreground (< 14 m, same variant, similar yaw < 0.45 rad, dist < 1.35 m)
    def _clone_pairs(items: list[dict[str, Any]], max_r: float = 14.0, near_d: float = 1.35) -> list[tuple[float, float]]:
        fg = [it for it in items if math.hypot(float(it["x"]), float(it["z"])) < max_r]
        pairs: list[tuple[float, float]] = []
        for i in range(len(fg)):
            for j in range(i + 1, len(fg)):
                if int(fg[i].get("variant", 0)) != int(fg[j].get("variant", 0)):
                    continue
                d = math.hypot(float(fg[i]["x"]) - float(fg[j]["x"]), float(fg[i]["z"]) - float(fg[j]["z"]))
                if d < near_d:
                    dyaw = abs(math.atan2(math.sin(float(fg[i]["yaw"]) - float(fg[j]["yaw"])), math.cos(float(fg[i]["yaw"]) - float(fg[j]["yaw"]))))
                    if dyaw < 0.45:
                        pairs.append((0.5 * (float(fg[i]["x"]) + float(fg[j]["x"])), 0.5 * (float(fg[i]["z"]) + float(fg[j]["z"]))))
        return pairs

    fern_clones = _clone_pairs(state.hero_3d_ferns)
    sedge_clones = _clone_pairs(state.sedges)
    shrub_clones = _clone_pairs(state.shrubs, near_d=2.2)

    # Rendered image 2D FFT periodicity check (high peak-to-median mid-frequency spectral ratio indicates visible tiling!)
    fft_periodicity = None
    if render_png is not None and render_png.exists():
        gray = np.asarray(Image.open(render_png).convert("L"), dtype=np.float32) / 255.0
        # Inspect lower half (terrain, foliage, boulders, creek)
        crop = gray[gray.shape[0] // 2:, :]
        win = np.outer(np.hanning(crop.shape[0]), np.hanning(crop.shape[1])).astype(np.float32)
        mag = np.abs(np.fft.fftshift(np.fft.fft2((crop - crop.mean()) * win)))
        cy, cx = mag.shape[0] // 2, mag.shape[1] // 2
        yy, xx = np.ogrid[:mag.shape[0], :mag.shape[1]]
        r = np.hypot(xx - cx, yy - cy)
        band = mag[(r >= 14) & (r <= 90)]
        fft_periodicity = round(float(np.percentile(band, 99.9) / max(float(np.median(band)), 1e-5)), 2)

    return {
        "clark_evans_R_ferns": ce_ferns,     # < 0.85 = natural clumped guilds; > 1.2 = artificial uniform scatter!
        "clark_evans_R_sedges": ce_sedges,
        "clark_evans_R_moss": ce_moss,
        "fg_clone_pairs_ferns": len(fern_clones),
        "fg_clone_pairs_sedges": len(sedge_clones),
        "fg_clone_pairs_shrubs": len(shrub_clones),
        "fft_tiling_peak_ratio": fft_periodicity,
        "_clone_xy": fern_clones + sedge_clones + shrub_clones,
        "_fg_ferns": fg_ferns,
    }


def compare_render_vs_reference_tiles(
    render_png: Path,
    reference_png: Path,
    out_sheet_path: Path,
    *,
    cols: int = 4,
    rows: int = 3,
    title: str = "Simulature v2 — SamG 4x3 Tile-by-Tile Photographic Reference Diff Audit",
) -> dict[str, Any]:
    """Divide engine render and matched photographic reference into 4x3 tiles (A1..D3), highlighting
    exact per-tile deltas in lighting (luma/contrast), colour (warm-cool & saturation), and detail sharpness."""
    im_ren = Image.open(render_png).convert("RGB")
    W, H = im_ren.size
    im_ref = Image.open(reference_png).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

    arr_ren = np.asarray(im_ren, dtype=np.float32) / 255.0
    arr_ref = np.asarray(im_ref, dtype=np.float32) / 255.0

    def _tile_metrics(rgb: np.ndarray) -> dict[str, float]:
        luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        cmax = rgb.max(axis=2)
        cmin = rgb.min(axis=2)
        sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
        warmth = rgb[:, :, 0] - rgb[:, :, 2]  # warm-vs-cool chromatic axis
        lap_k = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        detail = float(np.std(convolve(luma, lap_k, mode="nearest")))
        return {
            "luma_mean": float(luma.mean()),
            "luma_std": float(luma.std()),
            "crushed_pct": float((luma < 0.03).mean() * 100.0),
            "sat_mean": float(sat.mean()),
            "warmth_mean": float(warmth.mean()),
            "detail_hf": detail,
        }

    row_labels = "ABCDEFGH"
    tw, th = W // cols, H // rows
    tiles_out: list[dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * th, (r + 1) * th if r < rows - 1 else H
            x0, x1 = c * tw, (c + 1) * tw if c < cols - 1 else W
            tid = f"{row_labels[r]}{c + 1}"
            mr = _tile_metrics(arr_ren[y0:y1, x0:x1])
            mf = _tile_metrics(arr_ref[y0:y1, x0:x1])

            d_luma = mr["luma_mean"] - mf["luma_mean"]
            d_std = mr["luma_std"] - mf["luma_std"]
            d_sat = mr["sat_mean"] - mf["sat_mean"]
            d_warm = mr["warmth_mean"] - mf["warmth_mean"]
            det_ratio = mr["detail_hf"] / max(mf["detail_hf"], 1e-4)

            # Measurable weighted discrepancy penalty -> 0..100 match score
            pen = (
                155.0 * abs(d_luma)
                + 135.0 * abs(d_std)
                + 75.0 * abs(d_sat)
                + 95.0 * abs(d_warm)
                + 24.0 * abs(math.log(max(min(det_ratio, 3.0), 0.33)))
            )
            score = round(max(0.0, 100.0 - pen), 1)

            issues: list[str] = []
            if d_luma < -0.075 or mr["crushed_pct"] > 38.0:
                issues.append("TOO_DARK")
            elif d_luma > 0.085:
                issues.append("TOO_BRIGHT")
            if d_std < -0.045:
                issues.append("FLAT_CONTRAST")
            if abs(d_warm) > 0.065:
                issues.append("COOL_SHIFT" if d_warm < 0 else "WARM_SHIFT")
            if d_sat < -0.09:
                issues.append("UNDERSAT")
            if det_ratio < 0.70:
                issues.append("LOW_DETAIL")
            elif det_ratio > 1.65:
                issues.append("NOISY_HF")

            tiles_out.append({
                "tile": tid,
                "bbox": [x0, y0, x1, y1],
                "score": score,
                "d_luma": round(d_luma, 3),
                "d_contrast": round(d_std, 3),
                "d_sat": round(d_sat, 3),
                "d_warmth": round(d_warm, 3),
                "detail_ratio": round(det_ratio, 2),
                "crushed_black_pct": round(mr["crushed_pct"], 1),
                "issues": issues or ["OK"],
            })

    mean_score = round(float(np.mean([t["score"] for t in tiles_out])), 1)
    worst = sorted(tiles_out, key=lambda d: d["score"])[:4]

    # Render annotated side-by-side Tile Audit Contact Sheet
    pad, hdr, top_h, foot_h = 12, 30, 46, 92
    sheet = Image.new("RGB", (W * 2 + pad * 3, top_h + hdr + H + foot_h + pad * 2), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    f_title = _load_font(20, bold=True)
    f_hdr = _load_font(15, bold=True)
    f_tile = _load_font(14, bold=True)
    f_sm = _load_font(12, bold=False)

    draw.text((pad, 10), f"{title}  |  Mean Tile Score: {mean_score}/100", fill=(240, 244, 248), font=f_title)
    draw.rectangle([pad, top_h, pad + W, top_h + hdr], fill=(26, 30, 38))
    draw.text((pad + 8, top_h + 6), "Engine Render (Red < 62 | Amber 62-78 | Green >= 78)", fill=(215, 228, 242), font=f_hdr)
    draw.rectangle([pad * 2 + W, top_h, pad * 2 + W * 2, top_h + hdr], fill=(26, 30, 38))
    draw.text((pad * 2 + W + 8, top_h + 6), "Matched-Composition Photographic QA Target (Oracle Only)", fill=(215, 228, 242), font=f_hdr)

    ren_ann = im_ren.copy()
    ref_ann = im_ref.copy()
    dr_ren = ImageDraw.Draw(ren_ann)
    dr_ref = ImageDraw.Draw(ref_ann)
    for t in tiles_out:
        x0, y0, x1, y1 = t["bbox"]
        sc = t["score"]
        col = (245, 72, 72) if sc < 62.0 else ((245, 188, 66) if sc < 78.0 else (76, 214, 118))
        dr_ren.rectangle([x0 + 1, y0 + 1, x1 - 2, y1 - 2], outline=col, width=3 if sc < 62.0 else 2)
        dr_ref.rectangle([x0 + 1, y0 + 1, x1 - 2, y1 - 2], outline=(160, 175, 195), width=1)
        tag = f"{t['tile']}: {sc:.0f}"
        iss = ",".join(t["issues"][:2])
        dr_ren.rectangle([x0 + 4, y0 + 4, x0 + 128, y0 + 40], fill=(12, 14, 18))
        dr_ren.text((x0 + 8, y0 + 5), tag, fill=col, font=f_tile)
        dr_ren.text((x0 + 8, y0 + 22), iss, fill=(225, 232, 240), font=f_sm)
        dr_ref.rectangle([x0 + 4, y0 + 4, x0 + 44, y0 + 24], fill=(12, 14, 18))
        dr_ref.text((x0 + 8, y0 + 5), t["tile"], fill=(225, 232, 240), font=f_tile)

    sheet.paste(ren_ann, (pad, top_h + hdr))
    sheet.paste(ref_ann, (pad * 2 + W, top_h + hdr))

    # Footer listing top 4 priority tiles to fix with exact numerical deltas
    fy = top_h + hdr + H + 8
    draw.text((pad, fy), "Priority Failing Tiles (Lowest Score -> Exact Deltas vs Photographic Target):", fill=(245, 200, 120), font=f_hdr)
    for idx_w, tw_item in enumerate(worst):
        col_i = idx_w % 2
        row_i = idx_w // 2
        tx_p = pad + col_i * (W + pad)
        ty_p = fy + 24 + row_i * 26
        line = (
            f"Tile {tw_item['tile']} ({tw_item['score']}/100) [{','.join(tw_item['issues'])}]  "
            f"dLuma={tw_item['d_luma']:+.2f}, dCon={tw_item['d_contrast']:+.2f}, "
            f"dWarm={tw_item['d_warmth']:+.2f}, detRatio={tw_item['detail_ratio']:.2f}x"
        )
        draw.text((tx_p, ty_p), line, fill=(230, 236, 244), font=f_sm)

    out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_sheet_path)
    return {
        "mean_tile_score": mean_score,
        "worst_tiles": worst,
        "all_tiles": tiles_out,
        "audit_sheet": str(out_sheet_path),
    }


def render_samg_spatial_audit_sheet(
    cov_res: dict[str, Any],
    edge_res: dict[str, Any],
    rep_res: dict[str, Any],
    out_path: Path,
    cell_px: int = 420,
) -> Path:
    """Render 4-panel SamG quantitative spatial heatmap sheet:
    1) 50cm Coverage & Frustum Bare Patches  2) Valley Slope & Sharp Edges
    3) 2km Horizon Sharp Edges & Cliffs      4) Foreground Ecological Clustering & Clone Map."""
    # Panel 1: 50 cm Coverage Grid
    g = cov_res["_grid"]
    nz, nx = g["xx"].shape
    p1 = np.full((nz, nx, 3), [36, 32, 28], dtype=np.uint8)  # dark pine duff base
    p1[g["cov_litter"]] = [96, 74, 52]
    p1[g["cov_veg"]] = [56, 134, 62]
    p1[g["cov_rock"]] = [126, 128, 134]
    p1[g["cov_wood"]] = [148, 96, 52]
    p1[g["is_water"]] = [40, 124, 178]
    # Dim outside frustum slightly & highlight bare >1.5 m^2 patches inside frustum in bright crimson!
    p1[~g["in_frustum"]] = (p1[~g["in_frustum"]].astype(np.float32) * 0.48).astype(np.uint8)
    p1[g["bare_frustum"]] = [175, 118, 44]      # small bare duff gap (amber)
    p1[g["large_bare_mask"]] = [245, 52, 52]    # > 1.5 m^2 bare patch (crimson alert!)
    im1 = Image.fromarray(p1, mode="RGB").resize((cell_px, cell_px), Image.Resampling.NEAREST)

    # Panel 2 & 3: Slope + Sharp-Edge Kink Heatmaps
    def _edge_img(sub: dict[str, Any]) -> Image.Image:
        sl = np.clip(sub["_slope_deg"] / 52.0, 0.0, 1.0)
        kk = np.clip(sub["_kink"] / 0.60, 0.0, 1.0)
        rgb = np.stack([
            np.clip(sl * 0.85 + kk * 0.65, 0.0, 1.0),
            np.clip((1.0 - np.abs(sl - 0.45) * 1.8) * 0.72, 0.0, 1.0),
            np.clip((1.0 - sl) * 0.70, 0.0, 1.0),
        ], axis=2)
        rgb[sub["_sharp_mask"]] = [1.0, 0.16, 0.16]
        return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").resize((cell_px, cell_px), Image.Resampling.BILINEAR)

    im2 = _edge_img(edge_res["valley"])
    im3 = _edge_img(edge_res["horizon"])

    # Panel 4: Ecological Clustering & Clone-Pair Map ([-16..+16 m])
    im4 = Image.new("RGB", (cell_px, cell_px), (20, 24, 28))
    dr4 = ImageDraw.Draw(im4)
    # Draw subtle 4 m coordinate grid
    for g_m in range(-12, 16, 4):
        gp = int((g_m + 16.0) / 32.0 * cell_px)
        dr4.line([(gp, 0), (gp, cell_px)], fill=(34, 40, 48), width=1)
        dr4.line([(0, gp), (cell_px, gp)], fill=(34, 40, 48), width=1)
    for fx, fz in rep_res["_fg_ferns"]:
        px_i = int((float(fx) + 16.0) / 32.0 * cell_px)
        pz_i = int((float(fz) + 16.0) / 32.0 * cell_px)
        dr4.ellipse([px_i - 4, pz_i - 4, px_i + 4, pz_i + 4], fill=(82, 205, 110))
    for cx_p, cz_p in rep_res["_clone_xy"]:
        px_i = int((cx_p + 16.0) / 32.0 * cell_px)
        pz_i = int((cz_p + 16.0) / 32.0 * cell_px)
        dr4.ellipse([px_i - 7, pz_i - 7, px_i + 7, pz_i + 7], outline=(245, 72, 72), width=2)

    panels = [
        (im1, f"1. 50cm Coverage Grid: fg={cov_res['coverage_pct_fg_14m']}% | 30m={cov_res['coverage_pct_frustum_30m']}% | Bare>1.5m2={cov_res['bare_patches_gt_1_5m2']}"),
        (im2, f"2. Valley Slope/Edge Heatmap: p95={edge_res['valley']['p95_slope_deg']}deg | Sharp={edge_res['valley']['sharp_edge_pct']}%"),
        (im3, f"3. 2km Peak Sharp-Edge Heatmap: p95={edge_res['horizon']['p95_slope_deg']}deg | SeamMed={edge_res['valley_horizon_seam_median_m']}m"),
        (im4, f"4. Clustering & Clones: R_fern={rep_res['clark_evans_R_ferns']} | Clones(F/S/Sh)={rep_res['fg_clone_pairs_ferns']}/{rep_res['fg_clone_pairs_sedges']}/{rep_res['fg_clone_pairs_shrubs']}"),
    ]
    pad, hdr, top_h = 12, 28, 44
    W = cell_px * 2 + pad * 3
    H = top_h + (cell_px + hdr) * 2 + pad * 3
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    f_t = _load_font(19, bold=True)
    f_h = _load_font(13, bold=True)
    draw.text((pad, 11), "Simulature v2 — SamG Quantitative Spatial, Sharp-Edge & Clustering Audit", fill=(238, 244, 250), font=f_t)
    for i, (im, lbl) in enumerate(panels):
        r, c = divmod(i, 2)
        x = pad + c * (cell_px + pad)
        y = top_h + pad + r * (cell_px + hdr + pad)
        draw.rectangle([x, y, x + cell_px, y + hdr], fill=(26, 30, 38))
        draw.text((x + 6, y + 6), lbl, fill=(215, 228, 242), font=f_h)
        sheet.paste(im, (x, y + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def run_full_spatial_audit(
    state: SierraWorldState,
    meshes: list[MeshAsset] | None = None,
    *,
    cam_pos: tuple[float, float, float] = (3.80, 1.62, 5.95),
    cam_target: tuple[float, float, float] = (-0.55, 2.10, -4.60),
    focal_mm: float = 28.0,
    render_png: Path | None = None,
    reference_png: Path | None = None,
    heatmap_out: Path | None = None,
    tile_diff_out: Path | None = None,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run all 4 SamG quantitative diagnostics in one call and write clean JSON + visual heatmaps."""
    cov = scan_50cm_coverage_grid(state, cam_pos=cam_pos, cam_target=cam_target, focal_mm=focal_mm)
    edges = analyze_terrain_sharp_edges(state)
    uv = audit_mesh_uv_stretch(meshes) if meshes else {"meshes_audited": 0, "flagged_uv_stretch": [], "top_stretch_meshes": []}
    rep = audit_repetition_and_clustering(state, render_png=render_png)

    if heatmap_out is not None:
        render_samg_spatial_audit_sheet(cov, edges, rep, heatmap_out)

    tile_diff = None
    if render_png is not None and reference_png is not None and tile_diff_out is not None and render_png.exists() and reference_png.exists():
        tile_diff = compare_render_vs_reference_tiles(render_png, reference_png, tile_diff_out)

    report = {
        "coverage_50cm": {k: v for k, v in cov.items() if not k.startswith("_")},
        "terrain_edges": {
            "valley": {k: v for k, v in edges["valley"].items() if not k.startswith("_")},
            "horizon": {k: v for k, v in edges["horizon"].items() if not k.startswith("_")},
            "valley_horizon_seam_median_m": edges["valley_horizon_seam_median_m"],
            "valley_horizon_seam_max_m": edges["valley_horizon_seam_max_m"],
        },
        "uv_stretch": uv,
        "repetition_clustering": {k: v for k, v in rep.items() if not k.startswith("_")},
        "tile_diff": tile_diff,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
