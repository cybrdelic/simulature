"""Track 3B Specimen 3: Millimeter-Scale Sierra Nevada Mixed-Conifer Forest Floor & Understory.

100% solid 3D botanical & geological micro-geometry + published PROSPECT-D (`dataSpec_PDB`) optics
+ GPU continuum PBR maps (ZERO alpha-card billboards, ZERO flat planes, ZERO smooth clay blobs!):
  1. Western Bracken Fern (*Pteridium aquilinum*): true 3D solid grooved stipe, arching rachis,
     triangular deltoid bipinnate/tripinnate pinnae & individually modeled curved 3D pinnules
     (3 late-summer physiological PROSPECT-D cohorts: `fresh_shade`, `mature_olive`, `autumn_bronze`).
  2. Sierra Bunchgrass & Pinegrass (*Festuca idahoensis* / *Calamagrostis rubescens*): dense
     radiating basal tussocks of solid 3D V-folded arching blades + curled dead basal thatch +
     nodding feathery panicle seed culms (PROSPECT-D graminoid optics).
  3. Bryophyte Feather/Cushion Moss (*Dicranum* / *Hypnum*): conformal 3D pillow cushions draped
     onto damp shaded nurse-log bark & granite crevices (GPU ODLA bryophyte PBR) topped with
     thousands of 3D feathery gametophyte shoots & slender golden sporophyte capsules.
  4. Decayed *Pinus ponderosa* Nurse Log: tapered bowed trunk embedded 35% into humus with
     splintered hollow break, sloughing mature Ponderosa bark, deeply checked weathered heartwood
     (volumetric wood anatomy), and layered 3D Red-Belted Conk (*Fomitopsis pinicola*) shelf fungi!
  5. Cleaved Sierra Granodiorite Outcrops: Sutherland-Hodgman half-space cleaved angular granite
     blocks + GPU Voronoi polymineralic crystal & phase-field fracture PBR + scree cobbles.
  6. Forest-Floor Litter: real 3D fallen oak leaves, fallen pine needle fascicles, weathered pine
     cones & crooked woody twigs distributed strictly by emergent shade/moisture/slope ecology!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.flora.broadleaf_organs import build_black_oak_organ_library
from simulature.flora.conifer_organs import build_ponderosa_organ_library
from simulature.flora.leaf_physics import (
    GOLDEN_ANGLE,
    LeafOpticalTraits,
    prospect_d_subcuticle_optics,
)
from simulature.terrain.rockfall import build_cleaved_rock_proto

SUN_ELEV_DEG = 30.0
SUN_ROT_DEG = 148.0

# Published PROSPECT-D cohorts for Sierra Nevada understory foliage (vibrant sunlit forest bracken green + olive + autumn bronze)
FERN_COHORTS: tuple[tuple[str, LeafOpticalTraits], ...] = (
    ("fresh_shade",   LeafOpticalTraits(1.26, 22.0,  5.2, 0.00, 0.01, 3.6, 1.40, 0.0, 0.008, 0.006)),
    ("mature_olive",  LeafOpticalTraits(1.34, 24.0,  7.5, 0.03, 0.06, 4.2, 1.46, 0.0, 0.009, 0.007)),
    ("autumn_bronze", LeafOpticalTraits(1.50, 12.0, 12.5, 0.42, 0.98, 3.6, 1.86, 0.0, 0.007, 0.008)),
)
GRASS_COHORTS: tuple[tuple[str, LeafOpticalTraits], ...] = (
    ("live_fescue",   LeafOpticalTraits(1.48, 46.0, 12.0, 0.08, 0.14, 4.6, 1.52, 0.0, 0.010, 0.008)),
    ("cured_straw",   LeafOpticalTraits(1.60,  6.5,  9.5, 0.30, 1.65, 3.0, 2.25, 0.0, 0.006, 0.009)),
)
MOSS_TRAITS = LeafOpticalTraits(1.68, 62.0, 16.0, 0.06, 0.18, 2.2, 2.60, 0.0, 0.014, 0.007)

Part = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # pos, nrm, uv, idx


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _grid_tris(rows: int, cols: int) -> np.ndarray:
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    return np.concatenate([np.stack([a, a + 1, a + cols + 1], -1), np.stack([a, a + cols + 1, a + cols], -1)])


def _orient(pos: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    flip = (fn * outward[tri].sum(axis=1)).sum(axis=1) < 0.0
    return np.where(flip[:, None], tri[:, ::-1], tri)


def _smooth_normals(pos: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    acc = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(acc, tri[:, k], fn)
    bad = np.linalg.norm(acc, axis=1) < 1e-16
    acc[bad] = outward[bad]
    return _unit(acc)


def _part(pos: np.ndarray, uv: np.ndarray, tri: np.ndarray, outward: np.ndarray) -> Part:
    tri = _orient(pos, tri, outward)
    return pos, _smooth_normals(pos, tri, outward), uv, tri


def _merge(parts: list[Part]) -> dict[str, np.ndarray]:
    if not parts:
        return {
            "pos": np.zeros((0, 3), np.float32),
            "nrm": np.zeros((0, 3), np.float32),
            "uv": np.zeros((0, 2), np.float32),
            "idx": np.zeros((0,), np.uint32),
        }
    off = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return {
        "pos": np.concatenate([p[0] for p in parts]).astype(np.float32),
        "nrm": np.concatenate([p[1] for p in parts]).astype(np.float32),
        "uv": np.concatenate([p[2] for p in parts]).astype(np.float32),
        "idx": np.concatenate([p[3] + o for p, o in zip(parts, off)]).reshape(-1).astype(np.uint32),
    }


def _quat_from_y_up(axis_y: np.ndarray, ref_z: np.ndarray) -> np.ndarray:
    ry = _unit(axis_y.astype(np.float64))
    rz_raw = ref_z.astype(np.float64) - ry * float(np.dot(ref_z, ry))
    if np.linalg.norm(rz_raw) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0]) if abs(ry[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
        rz_raw = alt - ry * float(np.dot(alt, ry))
    rz = _unit(rz_raw)
    rx = _unit(np.cross(ry, rz))
    rz = _unit(np.cross(rx, ry))
    R = np.stack([rx, ry, rz], axis=1)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])
    return (q / max(float(np.linalg.norm(q)), 1e-12)).astype(np.float32)


def _lin_to_srgb_u8(rgb_lin: np.ndarray) -> np.ndarray:
    c = np.clip(rgb_lin, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-9), 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _save_rgb(path: Path, arr_lin: np.ndarray) -> None:
    Image.fromarray(_lin_to_srgb_u8(arr_lin), mode="RGB").save(path)


def _save_gray(path: Path, arr01: np.ndarray) -> None:
    Image.fromarray(np.rint(np.clip(arr01, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(path)


def _height_to_normal(h: np.ndarray, strength: float = 1.2) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float32))
    dx, dy, dz = -gx * strength, gy * strength, np.ones_like(gx)
    inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    n = np.stack([0.5 + 0.5 * dx * inv, 0.5 + 0.5 * dy * inv, 0.5 + 0.5 * dz * inv], axis=-1)
    return np.rint(np.clip(n, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Forest Floor Micro-Topography & Emergent Shade/Moisture Ecology Field
# ---------------------------------------------------------------------------

def plot_ground_height(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Continuous Sierra forest floor relief: high-detail plot (`[-7, 7] m`) blending seamlessly into surrounding hills."""
    x_a = np.asarray(x, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)
    # Gentle hillside slope rising smoothly toward north (-Z) + multi-angle forest floor hummocks
    slope = -0.075 * z_a + 0.025 * x_a
    # Subtle distant forested hill rise behind the plot (z < -6 m) to frame horizon organically
    back_rise = 0.095 * np.maximum(0.0, -z_a - 6.0) + 0.0022 * np.maximum(0.0, -z_a - 6.0) ** 2
    r_outer = np.hypot(x_a, z_a)
    inner_w = np.clip((10.0 - r_outer) / 4.5, 0.0, 1.0)
    inner_w = inner_w * inner_w * (3.0 - 2.0 * inner_w)
    h_detail = (
        0.13 * np.sin(x_a * 0.62 + 0.4) * np.cos(z_a * 0.58 - 0.3)
        + 0.065 * np.sin(x_a * 1.45 - z_a * 1.15 + 0.9)
        + 0.028 * np.cos(x_a * 3.1 + z_a * 2.7 - 0.5)
        + 0.012 * np.sin(x_a * 6.4 - z_a * 5.8 + 1.2)
    ) * inner_w
    h_macro = (
        0.48 * np.sin(x_a * 0.14 + 0.7) * np.cos(z_a * 0.12 - 0.4)
        + 0.24 * np.cos(x_a * 0.28 - z_a * 0.22 + 1.1)
    ) * (1.0 - inner_w)
    # Soft humus bank tucked beneath the nurse log spine along x in [-1.9, +1.9], z ~ -0.15 + 0.14*sin(0.85*x)
    z_log = -0.15 + 0.14 * np.sin(x_a * 0.85)
    along_m = np.exp(-((np.maximum(0.0, np.abs(x_a) - 1.65)) / 0.65) ** 2)
    bank = 0.085 * np.exp(-(((z_a - z_log) / 0.55) ** 2)) * along_m
    return (slope + back_rise + h_detail + h_macro + bank).astype(np.float32)


def _floor_y(xv: float, zv: float) -> float:
    return float(plot_ground_height(np.array([xv]), np.array([zv]))[0])


def _build_continuous_forest_floor() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build ONE unified continuous Sierra forest floor mesh (224x224 inner plot + stitched 68 m outer apron)
    AND return exact lookup grids so EVERY botanical instance & contact audit evaluates the EXACT rendered surface!
    """
    g_n = 224
    half_in = 7.0
    gx_1d = np.linspace(-half_in, half_in, g_n, dtype=np.float64)
    gz_1d = np.linspace(-half_in, half_in, g_n, dtype=np.float64)
    GX, GZ = np.meshgrid(gx_1d, gz_1d, indexing="xy")
    GY = plot_ground_height(GX, GZ).astype(np.float64)
    g_pos = np.stack([GX, GY, GZ], axis=-1).reshape(-1, 3)
    g_uv = np.stack([GX * 1.45, -GZ * 1.45], axis=-1).reshape(-1, 2)
    g_tri = _grid_tris(g_n, g_n)
    g_out = np.broadcast_to(np.array([[0.0, 1.0, 0.0]]), g_pos.shape).copy()

    perim_x = np.concatenate([gx_1d[:-1], np.full(g_n - 1, half_in), gx_1d[::-1][:-1], np.full(g_n - 1, -half_in)])
    perim_z = np.concatenate([np.full(g_n - 1, -half_in), gz_1d[:-1], np.full(g_n - 1, half_in), gz_1d[::-1][:-1]])
    perim_x = np.append(perim_x, perim_x[0])
    perim_z = np.append(perim_z, perim_z[0])
    n_p = len(perim_x)
    # 44 geometric outer apron rings extending seamlessly out to 68 m
    n_rings = 44
    scales = np.geomspace(1.0, 9.8, n_rings)
    RX = scales[:, None] * perim_x[None, :]
    RZ = scales[:, None] * perim_z[None, :]
    RY = plot_ground_height(RX, RZ).astype(np.float64)
    r_pos = np.stack([RX, RY, RZ], axis=-1).reshape(-1, 3)
    r_uv = np.stack([RX * 1.45, -RZ * 1.45], axis=-1).reshape(-1, 2)
    r_tri = _grid_tris(n_rings, n_p)
    r_out = np.broadcast_to(np.array([[0.0, 1.0, 0.0]]), r_pos.shape).copy()
    grid_info = {"g_n": g_n, "half_in": half_in, "GY": GY, "scales": scales, "RY": RY, "n_p_side": g_n - 1}
    return _merge([_part(g_pos, g_uv, g_tri, g_out), _part(r_pos, r_uv, r_tri, r_out)]), grid_info


def _make_displaced_floor_sampler(grid_info: dict, duff_h16_path: Path, box_scale: float = 1.45, disp_scale: float = 0.022):
    """Build exact vectorized evaluator returning triangulated `ForestFloor` height PLUS Cycles 16-bit duff displacement!"""
    g_n = int(grid_info["g_n"])
    half_in = float(grid_info["half_in"])
    GY = grid_info["GY"]
    scales = grid_info["scales"]
    RY = grid_info["RY"]
    side_m = int(grid_info["n_p_side"])

    h_raw = np.asarray(Image.open(duff_h16_path), dtype=np.float64)
    h01 = h_raw / (65535.0 if h_raw.max() > 255.0 else 255.0)
    h_res_y, h_res_x = h01.shape

    def _sample(x_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        xa = np.asarray(x_arr, dtype=np.float64)
        za = np.asarray(z_arr, dtype=np.float64)
        out_y = np.empty_like(xa)
        in_m = (np.abs(xa) <= half_in) & (np.abs(za) <= half_in)
        if np.any(in_m):
            fx = np.clip((xa[in_m] + half_in) / (2.0 * half_in) * (g_n - 1), 0.0, g_n - 1.0001)
            fz = np.clip((za[in_m] + half_in) / (2.0 * half_in) * (g_n - 1), 0.0, g_n - 1.0001)
            ix, iz = fx.astype(np.int32), fz.astype(np.int32)
            ax, az = fx - ix, fz - iz
            # Exact triangle interpolation matching `_grid_tris`: diagonal splits (0,0)-(1,1)
            y00, y10 = GY[iz, ix], GY[iz, ix + 1]
            y01, y11 = GY[iz + 1, ix], GY[iz + 1, ix + 1]
            out_y[in_m] = np.where(ax >= az, y00 + ax * (y10 - y00) + az * (y11 - y10), y00 + az * (y01 - y00) + ax * (y11 - y01))
        out_m = ~in_m
        if np.any(out_m):
            xo, zo = xa[out_m], za[out_m]
            sc_v = np.clip(np.maximum(np.abs(xo), np.abs(zo)) / half_in, 1.0, float(scales[-1]) - 1e-5)
            ri = np.clip(np.searchsorted(scales, sc_v) - 1, 0, len(scales) - 2)
            ar = (sc_v - scales[ri]) / np.maximum(scales[ri + 1] - scales[ri], 1e-9)
            # Project onto [-half_in, half_in] perimeter parameter `pf in [0, 4*side_m)`
            px, pz = xo / sc_v, zo / sc_v
            pf = np.empty_like(px)
            m_top = (np.abs(pz + half_in) <= np.abs(px - half_in)) & (pz <= 0) & (np.abs(pz) >= np.abs(px))
            m_rgt = (px >= 0) & (np.abs(px) >= np.abs(pz)) & (~m_top)
            m_bot = (pz >= 0) & (np.abs(pz) >= np.abs(px)) & (~m_top) & (~m_rgt)
            m_lft = (~m_top) & (~m_rgt) & (~m_bot)
            pf[m_top] = (px[m_top] + half_in) / (2.0 * half_in) * side_m
            pf[m_rgt] = side_m + (pz[m_rgt] + half_in) / (2.0 * half_in) * side_m
            pf[m_bot] = 2 * side_m + (half_in - px[m_bot]) / (2.0 * half_in) * side_m
            pf[m_lft] = 3 * side_m + (half_in - pz[m_lft]) / (2.0 * half_in) * side_m
            pf = np.clip(pf, 0.0, 4 * side_m - 1e-4)
            ip = pf.astype(np.int32)
            ap = pf - ip
            r00, r01 = RY[ri, ip], RY[ri, ip + 1]
            r10, r11 = RY[ri + 1, ip], RY[ri + 1, ip + 1]
            out_y[out_m] = (1 - ar) * ((1 - ap) * r00 + ap * r01) + ar * ((1 - ap) * r10 + ap * r11)

        # Add exact Cycles BOX-projected 16-bit duff heightmap displacement (`pos_blender = (x, -z)`)!
        u_b = np.mod(xa * box_scale, 1.0)
        v_b = np.mod(-za * box_scale, 1.0)
        tx = u_b * (h_res_x - 1)
        ty = (1.0 - v_b) * (h_res_y - 1)
        ixh = np.floor(tx).astype(np.int32) % h_res_x
        iyh = np.floor(ty).astype(np.int32) % h_res_y
        ixh1 = (ixh + 1) % h_res_x
        iyh1 = (iyh + 1) % h_res_y
        axh, ayh = tx - np.floor(tx), ty - np.floor(ty)
        h_s = (
            h01[iyh, ixh] * (1 - axh) * (1 - ayh)
            + h01[iyh, ixh1] * axh * (1 - ayh)
            + h01[iyh1, ixh] * (1 - axh) * ayh
            + h01[iyh1, ixh1] * axh * ayh
        )
        return out_y + (h_s - 0.5) * disp_scale

    return _sample


def _nurse_log_centerline(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parametric spine of the decayed 3.9 m *Pinus ponderosa* nurse log (`s in [-1, 1]`), embedded 35% in humus."""
    x = s * 1.95
    z = -0.15 + 0.14 * np.sin(x * 0.85)
    r = 0.245 - 0.045 * (0.5 * (s + 1.0)) + 0.012 * np.sin(s * 5.0)
    y_g = plot_ground_height(x, z)
    # Center sits at `y_g + 0.32 * r` -> underside embedded ~34% into forest floor humus!
    y = y_g + 0.32 * r
    return np.stack([x, y, z], axis=-1).astype(np.float32), r.astype(np.float32), y_g.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Track 3B Solid 3D Western Bracken Fern (*Pteridium aquilinum*) Fronds!
# ---------------------------------------------------------------------------

def _tube_part(pts: np.ndarray, rads: np.ndarray, sides: int = 6) -> Part:
    """Swept 3D organic stem/rachis tube with smooth parallel-transport frame."""
    K = len(pts)
    tang = np.zeros_like(pts, dtype=np.float64)
    tang[0] = _unit(pts[1] - pts[0])
    tang[-1] = _unit(pts[-1] - pts[-2])
    for i in range(1, K - 1):
        tang[i] = _unit(pts[i + 1] - pts[i - 1])
    u = np.zeros_like(pts, dtype=np.float64)
    v = np.zeros_like(pts, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(tang[0, 0]) < 0.85 else np.array([0.0, 0.0, 1.0])
    u[0] = _unit(np.cross(tang[0], ref))
    v[0] = _unit(np.cross(tang[0], u[0]))
    for i in range(1, K):
        up = u[i - 1] - tang[i] * float(np.dot(u[i - 1], tang[i]))
        u[i] = _unit(up) if np.linalg.norm(up) > 1e-5 else _unit(np.cross(tang[i], v[i - 1]))
        v[i] = _unit(np.cross(tang[i], u[i]))

    ang = np.linspace(0.0, 2.0 * math.pi, sides + 1)
    ca, sa = np.cos(ang), np.sin(ang)
    pos = np.empty((K, sides + 1, 3), dtype=np.float64)
    out = np.empty_like(pos)
    uv = np.empty((K, sides + 1, 2), dtype=np.float64)
    for i in range(K):
        rd = u[i][None, :] * ca[:, None] + v[i][None, :] * sa[:, None]
        pos[i] = pts[i][None, :] + rd * rads[i]
        out[i] = rd
        uv[i, :, 0] = np.linspace(0.0, 0.12, sides + 1)
        uv[i, :, 1] = i / float(max(1, K - 1))
    return _part(pos.reshape(-1, 3), uv.reshape(-1, 2), _grid_tris(K, sides + 1), out.reshape(-1, 3))


def _pinnule_part(
    p0: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    d_up: np.ndarray,
    length: float,
    width: float,
    droop: float,
    uv_v0: float,
) -> Part:
    """ONE solid 3D curved deeply-lobed bracken pinnule leaflet (6 axial x 3 cross-section -> scalloped lobes + rolled margin!)."""
    s = np.array([0.0, 0.18, 0.38, 0.58, 0.78, 1.0])
    # Subtle pinnatifid scalloping along the pinnule margin matching real Pteridium aquilinum!
    w_env = np.array([0.62, 1.04, 0.86, 0.96, 0.62, 0.06]) * width
    u_g = np.array([-1.0, 0.0, 1.0])
    pos = np.empty((6, 3, 3), dtype=np.float64)
    uv = np.empty((6, 3, 2), dtype=np.float64)
    out = np.empty((6, 3, 3), dtype=np.float64)
    for is_i, sv in enumerate(s):
        c_p = p0 + d_ax * (sv * length) - d_up * (droop * length * (sv ** 1.65))
        for iu, uu in enumerate(u_g):
            # Classic Pteridium revolute (downward-curled) margins + central midrib groove!
            z_rev = (-0.16 * width if abs(uu) > 0.5 else 0.05 * width) * (1.0 - 0.55 * sv)
            pos[is_i, iu] = c_p + d_lat * (uu * w_env[is_i]) + d_up * z_rev
            uv[is_i, iu, 0] = 0.50 + 0.38 * uu
            uv[is_i, iu, 1] = np.clip(uv_v0 + 0.18 * sv, 0.02, 0.98)
            out[is_i, iu] = d_up
    return _part(pos.reshape(-1, 3), uv.reshape(-1, 2), _grid_tris(6, 3), out.reshape(-1, 3))


def build_bracken_fern_frond(rng: np.random.Generator, cohort: str) -> dict[str, np.ndarray]:
    """Build ONE solid 3D tripinnate arching *Pteridium aquilinum* (Western Bracken Fern) frond (`0.42..0.72 m` tall!).

    Continuous C1-smooth arching stipe/rachis (ZERO kink!), 13 pairs of closely-spaced feathery
    pinnatifid pinnae tapering cleanly into a delicate tip (ZERO stray apical paddle!).
    """
    stipe_h = float(rng.uniform(0.18, 0.28))
    blade_l = float(rng.uniform(0.34, 0.52))
    blade_w = blade_l * float(rng.uniform(0.86, 1.06))
    arch_pitch = math.radians(float(rng.uniform(56.0, 72.0)))
    lean_x = float(rng.uniform(-0.06, 0.06))

    # 1. Single continuous C2-smooth Bezier-like arching stipe + central rachis spine (ZERO kink!)
    n_st = 20
    t_s = np.linspace(0.0, 1.0, n_st)
    pts_r = np.zeros((n_st, 3), dtype=np.float64)
    rad_r = np.zeros(n_st, dtype=np.float64)
    p0 = np.array([0.0, -0.025, 0.0])
    p1 = np.array([lean_x * 0.25, stipe_h * 1.15, 0.06])
    p2 = np.array([lean_x * 0.70, stipe_h + blade_l * 0.36, 0.10 + blade_l * 0.52 * math.sin(arch_pitch)])
    p3 = np.array([lean_x, stipe_h + blade_l * 0.05, 0.10 + blade_l * 1.02 * math.sin(arch_pitch)])
    for i, t in enumerate(t_s):
        omt = 1.0 - t
        pts_r[i] = (omt ** 3) * p0 + 3.0 * (omt ** 2) * t * p1 + 3.0 * omt * (t ** 2) * p2 + (t ** 3) * p3
        pts_r[i, 0] += 0.008 * math.sin(t * math.pi * 1.5)
        rad_r[i] = 0.0038 * ((1.0 - 0.88 * t) ** 0.85)

    stem_parts: list[Part] = [_tube_part(pts_r, rad_r, sides=6)]
    blade_parts: list[Part] = []

    # 2. 13 pairs of sub-opposite sweeping feathery pinnae tapering cleanly to apex!
    n_pairs = 13
    for ip in range(n_pairs):
        fp = (ip + 0.10) / float(n_pairs)
        tf = 0.30 + 0.68 * fp
        idx_f = tf * (n_st - 1)
        i0 = min(n_st - 2, int(idx_f))
        al = idx_f - i0
        p_att = pts_r[i0] * (1.0 - al) + pts_r[i0 + 1] * al
        t_rach = _unit(pts_r[i0 + 1] - pts_r[i0])
        side_x = _unit(np.cross(np.array([0.0, 1.0, 0.0]), t_rach))
        if np.linalg.norm(side_x) < 1e-4:
            side_x = np.array([1.0, 0.0, 0.0])
        up_r = _unit(np.cross(t_rach, side_x))

        pin_len = 0.52 * blade_w * ((1.0 - 0.94 * fp) ** 0.90) * float(rng.uniform(0.93, 1.07))
        if pin_len < 0.014:
            continue
        # Distinct separated rounded pinnules with crisp 4+ mm daylight gaps matching real Pteridium aquilinum!
        n_pinnules = max(4, int(round(pin_len / 0.0118)))

        for sgn in (-1.0, 1.0):
            stag = t_rach * (0.006 * sgn * (1.0 - 0.5 * fp))
            p0_pin = p_att + stag
            sweep_fwd = 0.28 + 0.34 * fp + float(rng.uniform(-0.04, 0.04))
            d_pin0 = _unit(side_x * sgn + t_rach * sweep_fwd + up_r * float(rng.uniform(0.08, 0.20)))
            sp_t = np.linspace(0.0, 1.0, 7)
            pin_pts = np.empty((7, 3), dtype=np.float64)
            pin_rads = np.empty(7, dtype=np.float64)
            # Natural organic drooping & gentle wind-twist along each pinna (matching real wild Pteridium aquilinum!)
            droop_p = float(rng.uniform(0.24, 0.42))
            sway_p = float(rng.uniform(-0.14, 0.14))
            twist_p = float(rng.uniform(-0.36, 0.36))
            for ki, stv in enumerate(sp_t):
                pin_pts[ki] = (
                    p0_pin
                    + d_pin0 * (stv * pin_len)
                    + t_rach * (sway_p * pin_len * (stv ** 1.6))
                    - np.array([0.0, droop_p * pin_len * (stv ** 1.80), 0.0])
                )
                pin_rads[ki] = max(0.00028, 0.00125 * (1.0 - 0.45 * fp) * (1.0 - 0.80 * stv))
            stem_parts.append(_tube_part(pin_pts, pin_rads, sides=4))

            for jp in range(n_pinnules):
                fj = (jp + 0.28) / float(n_pinnules)
                k_f = fj * 6.0
                k0 = min(5, int(k_f))
                ka = k_f - k0
                p_j = pin_pts[k0] * (1.0 - ka) + pin_pts[k0 + 1] * ka
                t_pin = _unit(pin_pts[k0 + 1] - pin_pts[k0])
                up_p0 = _unit(np.array([0.0, 1.0, 0.0]) - t_pin * float(t_pin[1]))
                lat_p0 = _unit(np.cross(up_p0, t_pin))
                ct_p, st_p = math.cos(twist_p * fj), math.sin(twist_p * fj)
                lat_p = lat_p0 * ct_p + up_p0 * st_p
                up_p = _unit(np.cross(t_pin, lat_p))
                if up_p[1] < 0.0:
                    up_p = -up_p

                pl_l = pin_len * 0.22 * ((1.0 - 0.78 * fj) ** 0.82) * (0.88 + 0.24 * (1.0 - fp))
                pl_l = float(np.clip(pl_l, 0.0065, 0.033))
                # Broadly-based separated pinnules matching real Pteridium aquilinum
                pl_w = min(pl_l * 0.20, 0.0038)
                for lsgn in (-1.0, 1.0):
                    d_pl = _unit(lat_p * lsgn + t_pin * 0.34 + up_p * float(rng.uniform(-0.14, 0.08)))
                    d_pl_lat = _unit(np.cross(up_p, d_pl))
                    d_pl_up = _unit(np.cross(d_pl, d_pl_lat))
                    if d_pl_up[1] < 0.0:
                        d_pl_up = -d_pl_up
                    blade_parts.append(_pinnule_part(
                        p_j, d_pl, d_pl_lat, d_pl_up,
                        length=pl_l, width=pl_w,
                        droop=float(rng.uniform(0.16, 0.32)),
                        uv_v0=0.14 + 0.68 * fp,
                    ))

    # Fine delicate tapered terminal apex (tiny 9 mm leaflet pair instead of oversized 28 mm paddle!)
    p_end = pts_r[-1]
    t_end = _unit(pts_r[-1] - pts_r[-2])
    s_end = _unit(np.cross(np.array([0.0, 1.0, 0.0]), t_end))
    u_end = _unit(np.cross(t_end, s_end))
    blade_parts.append(_pinnule_part(p_end, t_end, s_end, u_end, 0.009, 0.0024, 0.16, 0.84))

    return {"cohort": cohort, "stem": _merge(stem_parts), "blade": _merge(blade_parts)}


# ---------------------------------------------------------------------------
# 3. Track 3B Solid 3D V-Folded Sierra Bunchgrass & Panicle Seed Culms!
# ---------------------------------------------------------------------------

def build_sierra_bunchgrass_tussock(rng: np.random.Generator, n_live: int = 52, n_dry: int = 38, n_culms: int = 6) -> dict[str, dict[str, np.ndarray]]:
    """Build ONE radiating *Festuca idahoensis* Sierra bunchgrass tussock with fine 1-2 mm 11-station V-folded blades & branched spikelet panicles!"""
    live_parts: list[Part] = []
    dry_parts: list[Part] = []
    lean_az = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_v = np.array([math.cos(lean_az) * 0.16, 0.0, math.sin(lean_az) * 0.16])

    def _add_v_blade(parts: list[Part], az: float, rad0: float, height: float, reach: float, w0: float, droop: float, is_culm: bool = False):
        bx, bz = math.cos(az) * rad0, math.sin(az) * rad0
        d_h = _unit(np.array([math.cos(az), 0.0, math.sin(az)]) + lean_v)
        side = np.array([-d_h[2], 0.0, d_h[0]])
        n_st = 11
        s = np.linspace(0.0, 1.0, n_st)
        u_g = np.array([-1.0, 0.0, 1.0])
        pos = np.empty((n_st, 3, 3), dtype=np.float64)
        uv = np.empty((n_st, 3, 2), dtype=np.float64)
        out = np.empty((n_st, 3, 3), dtype=np.float64)
        tw_tot = float(rng.uniform(-0.42, 0.42))
        c_pts = np.empty((n_st, 3), dtype=np.float64)
        for ii, sv in enumerate(s):
            rr = reach * (0.18 * sv + 0.82 * (sv ** 1.42))
            yy = -0.015 + (height + 0.015) * (1.38 * sv - droop * (sv ** 2.05))
            ww = w0 * (1.0 - 0.88 * (sv ** 1.15))
            c_p = np.array([bx + d_h[0] * rr, yy, bz + d_h[2] * rr])
            c_pts[ii] = c_p
            ct, st = math.cos(tw_tot * sv), math.sin(tw_tot * sv)
            sd_loc = side * ct + np.array([0.0, st, 0.0])
            up_loc = _unit(np.cross(sd_loc, d_h))
            if up_loc[1] < 0.0:
                up_loc = -up_loc
            for iu, uu in enumerate(u_g):
                v_depth = (0.42 * ww if abs(uu) > 0.5 else -0.26 * ww) * (1.0 - 0.7 * sv)
                pos[ii, iu] = c_p + sd_loc * (uu * ww) + up_loc * v_depth
                uv[ii, iu] = [0.5 + 0.45 * uu, sv]
                out[ii, iu] = up_loc
        parts.append(_part(pos.reshape(-1, 3), uv.reshape(-1, 2), _grid_tris(n_st, 3), out.reshape(-1, 3)))

        # Real branched delicate panicle spikelet seed head on upper 30% of mature seed culms!
        if is_culm:
            for ki in range(6, n_st - 1):
                p_n = c_pts[ki]
                t_c = _unit(c_pts[min(n_st - 1, ki + 1)] - c_pts[max(0, ki - 1)])
                for sp_i in range(3):
                    az_sp = (ki * 2.4 + sp_i * 2.1) + az
                    d_sp = _unit(t_c * 0.72 + np.array([math.cos(az_sp) * 0.55, 0.15, math.sin(az_sp) * 0.55]))
                    lat_sp = _unit(np.cross(d_sp, np.array([0.0, 1.0, 0.0])))
                    if np.linalg.norm(lat_sp) < 1e-4:
                        lat_sp = side
                    n_sp = _unit(np.cross(d_sp, lat_sp))
                    gl_l = float(rng.uniform(0.009, 0.016))
                    gl_w = float(rng.uniform(0.00055, 0.00095))
                    p_gl = np.array([
                        p_n,
                        p_n + d_sp * (gl_l * 0.45) - lat_sp * gl_w,
                        p_n + d_sp * (gl_l * 0.45) + lat_sp * gl_w,
                        p_n + d_sp * gl_l,
                    ], dtype=np.float64)
                    uv_gl = np.array([[0.5, 0.85], [0.1, 0.92], [0.9, 0.92], [0.5, 1.0]], dtype=np.float64)
                    tri_gl = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
                    parts.append(_part(p_gl, uv_gl, tri_gl, np.broadcast_to(n_sp[None, :], (4, 3)).copy()))

    for k in range(n_live):
        az = k * GOLDEN_ANGLE + float(rng.uniform(-0.25, 0.25))
        bh = float(rng.uniform(0.16, 0.34))
        # Fine authentic 1.3-2.4 mm wide Idaho fescue blades (half-width w0 = 0.00065..0.00120 m!)
        _add_v_blade(live_parts, az, float(rng.uniform(0.0, 0.040)), bh, bh * float(rng.uniform(0.75, 1.35)), float(rng.uniform(0.00065, 0.00120)), float(rng.uniform(0.62, 1.00)))
    for k in range(n_dry):
        az = k * GOLDEN_ANGLE + 1.1 + float(rng.uniform(-0.30, 0.30))
        bh = float(rng.uniform(0.10, 0.25))
        _add_v_blade(dry_parts, az, float(rng.uniform(0.012, 0.055)), bh, bh * float(rng.uniform(1.10, 1.80)), float(rng.uniform(0.00060, 0.00105)), float(rng.uniform(0.86, 1.22)))
    for k in range(n_culms):
        az = k * (2.0 * math.pi / max(1, n_culms)) + float(rng.uniform(-0.4, 0.4))
        bh = float(rng.uniform(0.34, 0.52))
        _add_v_blade(dry_parts, az, float(rng.uniform(0.0, 0.022)), bh, bh * float(rng.uniform(0.42, 0.72)), float(rng.uniform(0.00055, 0.00085)), float(rng.uniform(0.46, 0.74)), is_culm=True)

    return {"live": _merge(live_parts), "dry": _merge(dry_parts)}


# ---------------------------------------------------------------------------
# 4. Track 3B Moss Cushion, Bryophyte Shoot Tufts & Red-Belted Conk Polypores!
# ---------------------------------------------------------------------------

def build_moss_gametophyte_tuft(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Build ONE dense feathery 3D bryophyte gametophyte cluster (32 arching leafy 3-7 mm micro-shoots with whorl leaflets!)."""
    parts: list[Part] = []
    for k in range(32):
        az = k * GOLDEN_ANGLE + float(rng.uniform(-0.30, 0.30))
        r0 = float(rng.uniform(0.0, 0.015))
        h = float(rng.uniform(0.0035, 0.0075))
        tilt = float(rng.uniform(0.28, 0.88))
        bx, bz = math.cos(az) * r0, math.sin(az) * r0
        d_s = _unit(np.array([math.cos(az) * tilt, 1.0, math.sin(az) * tilt]))
        u_s = _unit(np.cross(d_s, np.array([1.0, 0.0, 0.0]) if abs(d_s[0]) < 0.8 else np.array([0.0, 0.0, 1.0])))
        v_s = _unit(np.cross(d_s, u_s))
        # 3 tiered spreading micro-phyllids along each tiny feathery shoot stem (reads as soft plush moss, NOT grass spikes!)
        for tier_i, (fh, w_sc) in enumerate(((0.38, 1.0), (0.68, 0.82), (0.98, 0.56))):
            p_base = np.array([bx, -0.002, bz]) + d_s * (h * max(0.0, fh - 0.30))
            ang_b = tier_i * 2.1 + az
            lat = u_s * math.cos(ang_b) + v_s * math.sin(ang_b)
            out_l = _unit(d_s * 0.55 + (u_s * -math.sin(ang_b) + v_s * math.cos(ang_b)) * 0.84)
            n_b = _unit(np.cross(out_l, lat))
            if n_b[1] < 0.0:
                n_b = -n_b
            ll = h * 0.42 * w_sc
            lw = float(rng.uniform(0.00055, 0.00088)) * w_sc
            p = np.array([
                p_base - lat * (lw * 0.45),
                p_base + lat * (lw * 0.45),
                p_base + out_l * (ll * 0.52) - lat * lw,
                p_base + out_l * (ll * 0.52) + lat * lw,
                p_base + out_l * ll,
            ], dtype=np.float64)
            uv = np.array([[0.2, fh * 0.6], [0.8, fh * 0.6], [0.1, fh * 0.85], [0.9, fh * 0.85], [0.5, min(1.0, fh)]], dtype=np.float64)
            tri = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32)
            out = np.broadcast_to(n_b[None, :], (5, 3)).copy()
            parts.append(_part(p, uv, tri, out))
    return _merge(parts)


def build_polypore_conk_cluster(rng: np.random.Generator, variant: int = 0) -> dict[str, np.ndarray]:
    """Build ONE tall bulbous terraced *Fomitopsis pinicola* (Red-Belted Conk) matching `ref_polypore_conk.jpg`!

    Tall smooth bulbous upper umbo (`height/width ~ 0.72`) stepping cleanly down into 3 distinct concentric annual
    growth terraces (ZERO radial crumpling, ZERO abrupt lateral wall!), narrow amber belt, TRUE 4.5 mm thin matte
    cream lip, and broad smooth cream finely-pored hymenophore underside!
    """
    parts: list[Part] = []
    if variant == 0:
        specs = [
            (0.000, 0.000, 0.000, 0.072, 0.062, 0.056),
            (-0.046, -0.020, 0.002, 0.044, 0.038, 0.032),
        ]
    elif variant == 1:
        specs = [
            (0.000, 0.000, 0.000, 0.078, 0.066, 0.062),
            (0.038, 0.026, -0.004, 0.038, 0.032, 0.028),
        ]
    else:
        specs = [
            (-0.010, 0.006, 0.000, 0.066, 0.056, 0.050),
            (0.042, -0.018, 0.003, 0.046, 0.040, 0.034),
            (-0.040, 0.026, -0.002, 0.036, 0.030, 0.026),
        ]
    nu, nv = 52, 32
    for ox, oy, oz, rx, rz, thick in specs:
        pos = np.empty((nv, nu, 3), dtype=np.float64)
        uv = np.empty((nv, nu, 2), dtype=np.float64)
        out = np.empty((nv, nu, 3), dtype=np.float64)
        ph1 = float(rng.uniform(0.0, 6.28))
        ph2 = float(rng.uniform(0.0, 6.28))
        for iv in range(nv):
            fv = iv / float(nv - 1)
            for iu in range(nu):
                fu = iu / float(nu - 1)
                # Wrap smoothly ±0.64*pi right back INTO the nurse-log bark -> ZERO abrupt right-edge vertical wall!
                ang = -0.64 * math.pi + fu * 1.28 * math.pi
                edge_tuck = math.sin(fu * math.pi) ** 0.35
                lobe = (
                    1.0
                    + 0.065 * math.sin(fu * 3.0 * math.pi + ph1) * edge_tuck
                    + 0.032 * math.cos(fu * 5.0 * math.pi + ph2) * edge_tuck
                )
                if fv <= 0.68:
                    # Smooth bulbous upper umbo + 3 clean purely-CONCENTRIC annual growth terraces (ZERO radial crumpling!)
                    rt = fv / 0.68
                    umbo = thick * 0.64 * math.exp(-((rt / 0.45) ** 2.2))
                    shelf = thick * 0.42 * math.pow(max(0.0, 1.0 - (rt ** 2.1)), 0.58)
                    # Clean concentric terrace shelves with only gentle 0.9 mm low-frequency organic undulation
                    terr = 0.0042 * math.sin(rt * 6.0 * math.pi + 0.14 * math.sin(fu * 3.0 * math.pi + ph1)) * (rt * (1.0 - 0.25 * rt))
                    rr = (0.04 + 0.96 * rt) * lobe + 0.014 * math.sin(rt * 6.0 * math.pi) * (rt * (1.0 - rt))
                    y_loc = 0.0022 + (umbo + shelf + terr) * (0.28 + 0.72 * edge_tuck)
                    n_v = np.array([math.sin(ang) * 0.60 * rt, max(0.35, 1.0 - 0.55 * rt), math.cos(ang) * 0.60 * rt])
                elif fv <= 0.74:
                    # TRUE 4.4 mm thin smooth matte-cream growing rim (`lip_half_h = 0.0022 m`)
                    rl = (fv - 0.68) / 0.06
                    lip_ang = (rl - 0.5) * math.pi
                    wavy_y = 0.0010 * math.sin(fu * 5.0 * math.pi + ph2) * edge_tuck
                    rr = (1.00 + 0.022 * math.cos(lip_ang)) * lobe
                    y_loc = wavy_y - 0.0022 * math.sin(lip_ang)
                    n_v = np.array([math.sin(ang) * math.cos(lip_ang), -math.sin(lip_ang), math.cos(ang) * math.cos(lip_ang)])
                else:
                    # Broad gently-sloped finely-pored cream hymenophore underside curving deeply into the bark
                    rb = (fv - 0.74) / 0.26
                    rr = (0.99 * (1.0 - 0.94 * rb)) * lobe
                    y_loc = -0.0022 - 0.020 * math.sin(rb * math.pi * 0.85) * (1.0 - 0.20 * rb) * (0.4 + 0.6 * edge_tuck)
                    n_v = np.array([math.sin(ang) * 0.15, -1.0, math.cos(ang) * 0.15])
                px = ox + math.sin(ang) * rx * rr
                pz = oz - 0.028 + math.cos(ang) * rz * rr
                py = oy + y_loc
                pos[iv, iu] = [px, py, pz]
                uv[iv, iu] = [fu, fv]
                out[iv, iu] = _unit(n_v)
        parts.append(_part(pos.reshape(-1, 3), uv.reshape(-1, 2), _grid_tris(nv, nu), out.reshape(-1, 3)))
    return _merge(parts)


def _log_surface_fields(sv: float, th: float, r0: float) -> tuple[float, bool, float, float]:
    """Exact shared nurse-log cross-section profile -> `(rw, has_bark, b_thick, m_env)` for log meshes & conk seating!"""
    check1 = -0.022 * max(0.0, math.sin(th * 5.0 + sv * 1.4) - 0.65) / 0.35
    check2 = -0.014 * max(0.0, math.cos(th * 9.0 - sv * 2.2) - 0.70) / 0.30
    knot_sw = 0.024 * math.exp(-((sv + 0.22) / 0.14) ** 2 - ((th - 0.7) / 0.45) ** 2)
    rw = r0 * (1.0 + 0.045 * math.cos(2.0 * th - 0.3)) + check1 + check2 + knot_sw
    slough_f = (
        math.cos(th - 0.20) * 0.52
        + 0.42 * math.sin(sv * 3.8 + 0.6)
        + 0.28 * math.cos(th * 3.0 - sv * 5.2)
    )
    has_bark = (slough_f < 0.44) and (sv > -0.88) and (sv < 0.74)
    b_thick = 0.018 + 0.005 * math.sin(th * 7.0 + sv * 8.0)
    north_damp = math.cos(th + 0.55)
    m_blob = (
        north_damp
        + 0.34 * math.sin(sv * 5.4 + 0.9)
        + 0.24 * math.cos(sv * 11.2 - th * 2.0)
        + 0.12 * math.sin(sv * 19.0 + th * 4.0)
    )
    m_env = max(0.0, (m_blob - 0.32) / 0.92) * (1.0 if (-0.80 < sv < 0.70) else 0.0)
    return rw, has_bark, b_thick, m_env


# ---------------------------------------------------------------------------
# 5. Decayed *Pinus ponderosa* Nurse Log + Draped 3D Moss Blankets!
# ---------------------------------------------------------------------------

def build_nurse_log_meshes(rng: np.random.Generator) -> dict[str, dict[str, np.ndarray]]:
    """Build ONE 3.9 m decayed fallen Sierra Ponderosa nurse log split cleanly into:
      - `bark`: remaining outer laminated cork bark shell (partially sloughed off top & broken ends!)
      - `wood`: exposed checked, splintered dark weathered heartwood core + hollow ragged end break
      - `moss`: smooth high-res (`96x64`) feathered 3D bryophyte moss blankets tucked organically into bark fissures!
    """
    n_len = 96
    n_ang = 64
    s_vals = np.linspace(-1.0, 1.0, n_len)
    spine, rads, _ = _nurse_log_centerline(s_vals)

    tang = np.zeros_like(spine, dtype=np.float64)
    tang[0] = _unit(spine[1] - spine[0])
    tang[-1] = _unit(spine[-1] - spine[-2])
    for i in range(1, n_len - 1):
        tang[i] = _unit(spine[i + 1] - spine[i - 1])

    ang = np.linspace(0.0, 2.0 * math.pi, n_ang + 1)
    w_pos = np.empty((n_len, n_ang + 1, 3), dtype=np.float64)
    w_uv = np.empty((n_len, n_ang + 1, 2), dtype=np.float64)
    w_out = np.empty_like(w_pos)

    b_pos = np.empty_like(w_pos)
    b_uv = np.empty_like(w_uv)
    b_out = np.empty_like(w_out)
    bark_keep = np.zeros((n_len, n_ang + 1), dtype=bool)

    m_pos = np.empty_like(w_pos)
    m_uv = np.empty_like(w_uv)
    m_out = np.empty_like(w_out)
    m_env_g = np.zeros((n_len, n_ang + 1), dtype=np.float64)

    # Deep jagged splinters & ragged decay fracture on both broken ends (eliminates smooth tube end!)
    splint_l = 0.14 * np.sin(ang * 3.0 + 0.4) + 0.09 * np.cos(ang * 7.0 - 0.9) + 0.05 * np.sin(ang * 13.0)
    splint_r = 0.18 * np.cos(ang * 4.0 - 0.7) + 0.11 * np.sin(ang * 9.0 + 1.2) + 0.06 * np.cos(ang * 15.0)
    s_arc = np.zeros(n_len)
    for i in range(1, n_len):
        s_arc[i] = s_arc[i - 1] + float(np.linalg.norm(spine[i] - spine[i - 1]))

    for i in range(n_len):
        t_v = tang[i]
        u_v = _unit(np.cross(t_v, np.array([0.0, 1.0, 0.0])))
        if u_v[2] < 0.0:
            u_v = -u_v
        v_v = _unit(np.cross(u_v, t_v))
        if v_v[1] < 0.0:
            v_v = -v_v
        sv = float(s_vals[i])
        r0 = float(rads[i])
        end_l = max(0.0, (-0.72 - sv) / 0.28)
        end_r = max(0.0, (sv - 0.68) / 0.32)
        for j, th in enumerate(ang):
            rad_dir = v_v * math.cos(th) + u_v * math.sin(th)
            rw, has_bark, b_thick, m_env = _log_surface_fields(sv, float(th), r0)
            # Carve deep decayed longitudinal heartwood gouges & ragged splinters on exposed ends
            end_rot = max(end_l, end_r)
            rot_split = -0.042 * (end_rot ** 1.2) * (0.5 + 0.5 * math.sin(th * 6.0 + sv * 3.2))
            axial_off = splint_l[j] * (end_l ** 1.1) - splint_r[j] * (end_r ** 1.1)
            rw = max(0.06, rw + rot_split)
            if end_l > 0.35:
                rw *= (1.0 - 0.30 * (end_l - 0.35))
            if end_r > 0.35:
                rw *= (1.0 - 0.34 * (end_r - 0.35))
            p_w = spine[i] + t_v * axial_off + rad_dir * rw
            w_pos[i, j] = p_w
            w_out[i, j] = rad_dir
            # Seamless folded longitudinal wood UVs at true log scale (`1.80 m` per tile = `0.88 mm/texel`! Fold hidden under mid-log bark!)
            u_fold = 1.0 - abs(2.0 * ((s_arc[i] / 3.60) % 1.0) - 1.0)
            w_uv[i, j] = [0.02 + 0.96 * u_fold, (th * r0) / 0.90]

            # Ragged organically tapering bark slough edge (tapers cleanly to 0 mm at broken bark borders!)
            slough_f = (
                math.cos(th - 0.20) * 0.52
                + 0.42 * math.sin(sv * 3.8 + 0.6)
                + 0.28 * math.cos(th * 3.0 - sv * 5.2)
                + 0.14 * math.sin(th * 8.0 + sv * 14.0)
            )
            bark_w = max(0.0, min(1.0, (0.48 - slough_f) / 0.14)) * max(0.0, min(1.0, (sv + 0.88) / 0.12)) * max(0.0, min(1.0, (0.76 - sv) / 0.14))
            bark_keep[i, j] = bark_w > 0.04
            b_pos[i, j] = p_w + rad_dir * (-0.008 + (b_thick + 0.008) * bark_w)
            b_out[i, j] = rad_dir
            # Razor-sharp 0.30 mm/texel macro bark UV (2048x2048 over 0.62m x 0.62m -> crisp Ponderosa plates in 01!)
            b_uv[i, j] = [(th * r0) / 0.62, s_arc[i] / 0.62]

            m_env_g[i, j] = m_env
            base_r = b_thick if has_bark else 0.002
            # Smooth C1 pillow tucking DEEP `-18 mm` inside bark/wood across outer border (ZERO open black gap in clay 03!)
            smooth_m = m_env * m_env * (3.0 - 2.0 * min(1.0, m_env)) if m_env < 1.0 else m_env
            feather_r = -0.018 + 0.044 * smooth_m
            m_h = base_r + feather_r + 0.004 * math.sin(sv * 24.0 + th * 9.0) * smooth_m
            m_pos[i, j] = p_w + rad_dir * m_h
            m_out[i, j] = rad_dir
            m_uv[i, j] = [(th * r0) / 0.42, s_arc[i] / 0.42]

    # Expand kept moss mask by 3 grid rings around m_env > 0.02 so boundary plunges cleanly inside bark (ZERO slab/gap!)
    from scipy.ndimage import binary_dilation
    moss_core = m_env_g > 0.02
    moss_keep = binary_dilation(moss_core, iterations=3)
    bark_keep_dil = binary_dilation(bark_keep, iterations=1)

    all_tris = _grid_tris(n_len, n_ang + 1)

    def _filtered_part(pos_g, uv_g, out_g, keep_g) -> Part:
        kf = keep_g.reshape(-1)
        valid = kf[all_tris].all(axis=1)
        t_use = all_tris[valid]
        if len(t_use) == 0:
            return _part(pos_g.reshape(-1, 3)[:3], uv_g.reshape(-1, 2)[:3], np.array([[0, 1, 2]], np.int32), out_g.reshape(-1, 3)[:3])
        return _part(pos_g.reshape(-1, 3), uv_g.reshape(-1, 2), t_use, out_g.reshape(-1, 3))

    wood_parts: list[Part] = [_part(w_pos.reshape(-1, 3), w_uv.reshape(-1, 2), all_tris, w_out.reshape(-1, 3))]
    for end_i, sgn_e in ((0, -1.0), (n_len - 1, 1.0)):
        ring = w_pos[end_i, :-1]
        ctr = spine[end_i] + tang[end_i] * (0.04 * sgn_e)
        p_cap = np.vstack([ctr[None, :], ring])
        uv_cap = np.vstack([[0.5, 0.5], np.stack([0.5 + 0.45 * np.cos(ang[:-1]), 0.5 + 0.45 * np.sin(ang[:-1])], axis=-1)])
        t_cap = np.array([[0, 1 + k, 1 + ((k + 1) % n_ang)] for k in range(n_ang)], dtype=np.int32)
        out_cap = np.broadcast_to((tang[end_i] * sgn_e)[None, :], p_cap.shape).copy()
        wood_parts.append(_part(p_cap, uv_cap, t_cap, out_cap))

    # Extract dense moss cushion attachment points & normals ONLY where cushion actually sits ABOVE bark (`m_env > 0.14`)
    m_pts, m_nrms = [], []
    for i in range(4, n_len - 4):
        for j in range(0, n_ang, 2):
            if m_env_g[i, j] > 0.14 and float(m_out[i, j, 1]) > 0.18:
                m_pts.append(m_pos[i, j])
                m_nrms.append(m_out[i, j])

    return {
        "wood": _merge(wood_parts),
        "bark": _merge([_filtered_part(b_pos, b_uv, b_out, bark_keep_dil)]),
        "moss": _merge([_filtered_part(m_pos, m_uv, m_out, moss_keep)]),
        "moss_loci_pos": np.asarray(m_pts, dtype=np.float32) if m_pts else np.zeros((0, 3), np.float32),
        "moss_loci_nrm": np.asarray(m_nrms, dtype=np.float32) if m_nrms else np.zeros((0, 3), np.float32),
    }


# ---------------------------------------------------------------------------
# 6. Understory PBR Maps (PROSPECT-D Ferns/Grass/Moss + Conk Polypore!)
# ---------------------------------------------------------------------------

def _build_understory_textures(tex_dir: Path, seed: int) -> dict:
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 91)
    res = 512
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    v_up = 1.0 - yy

    optics_summary = {}

    # 1. PROSPECT-D Bracken Fern Pinnule PBR Maps (delicate central costa + parallel pinnule micro-veins!)
    costa = np.exp(-(((xx - 0.50) / 0.032) ** 2))
    lat_v = 0.5 + 0.5 * np.sin((v_up * 26.0 - np.abs(xx - 0.50) * 18.0) * math.pi)
    vein_f = np.maximum(costa * 0.90, 0.22 * lat_v * np.clip(1.0 - 1.6 * np.abs(xx - 0.50), 0.0, 1.0))
    mottle_f = rng.normal(0.0, 0.08, (res, res)).astype(np.float32)
    from scipy.ndimage import gaussian_filter
    mottle_f = gaussian_filter(mottle_f, sigma=10.0)
    nrm_f = _height_to_normal(0.28 * (1.0 - costa) - 0.14 * vein_f + 0.08 * mottle_f, strength=1.15)
    for coh, tr in FERN_COHORTS:
        alb_tot, alb_sub, trn, vein_sub, aged_sub, ralf = prospect_d_subcuticle_optics(tr)
        optics_summary[f"fern_{coh}"] = {
            "R_tot": [round(float(c), 4) for c in alb_tot],
            "R_sub": [round(float(c), 4) for c in alb_sub],
            "T_tot": [round(float(c), 4) for c in trn],
            "wax_roughness": round(float(tr.wax_roughness), 3),
        }
        vw = np.clip(0.38 * vein_f, 0.0, 0.55)[..., None]
        col = (alb_sub[None, None, :] * (1.0 - vw) + vein_sub[None, None, :] * vw) * np.clip(1.0 + 1.2 * mottle_f, 0.82, 1.18)[..., None]
        tip_br = np.clip((v_up - 0.78) / 0.22, 0.0, 1.0)[..., None] * (0.28 if coh == "mature_olive" else (0.55 if coh == "autumn_bronze" else 0.05))
        col = col * (1.0 - tip_br) + aged_sub[None, None, :] * tip_br
        trn_m = trn[None, None, :] * (1.0 - 0.72 * costa[..., None])
        rgh = np.clip(float(tr.wax_roughness) + 0.14 * costa + 0.35 * mottle_f, 0.42, 0.90)
        _save_rgb(tex_dir / f"fern_{coh}_albedo.png", col)
        _save_rgb(tex_dir / f"fern_{coh}_transmittance.png", trn_m)
        _save_gray(tex_dir / f"fern_{coh}_roughness.png", rgh)
        Image.fromarray(nrm_f, mode="RGB").save(tex_dir / f"fern_{coh}_normal.png")

    # 2. PROSPECT-D Sierra Bunchgrass Blade PBR Maps (fine parallel vascular striations!)
    stri = 0.5 + 0.5 * np.sin(xx * 2.0 * math.pi * 14.0)
    base_sh = np.clip((0.18 - v_up) / 0.18, 0.0, 1.0)[..., None]
    nrm_g = _height_to_normal(0.18 * stri + 0.06 * mottle_f, strength=0.95)
    for coh, tr in GRASS_COHORTS:
        alb_tot, alb_sub, trn, vein_sub, aged_sub, _ = prospect_d_subcuticle_optics(tr)
        optics_summary[f"grass_{coh}"] = {
            "R_tot": [round(float(c), 4) for c in alb_tot],
            "R_sub": [round(float(c), 4) for c in alb_sub],
            "T_tot": [round(float(c), 4) for c in trn],
            "wax_roughness": round(float(tr.wax_roughness), 3),
        }
        col = (alb_sub[None, None, :] * (0.86 + 0.24 * stri[..., None])) * (1.0 - 0.45 * base_sh) + aged_sub[None, None, :] * (0.45 * base_sh)
        tip_g = np.clip((v_up - 0.80) / 0.20, 0.0, 1.0)[..., None] * (0.28 if coh == "live_fescue" else 0.12)
        col = col * (1.0 - tip_g) + aged_sub[None, None, :] * tip_g
        rgh = np.clip(float(tr.wax_roughness) + 0.08 * (1.0 - stri), 0.44, 0.92)
        _save_rgb(tex_dir / f"grass_{coh}_albedo.png", col)
        _save_rgb(tex_dir / f"grass_{coh}_transmittance.png", trn[None, None, :] * (1.0 - 0.6 * base_sh))
        _save_gray(tex_dir / f"grass_{coh}_roughness.png", rgh)
        Image.fromarray(nrm_g, mode="RGB").save(tex_dir / f"grass_{coh}_normal.png")

    # 3. PROSPECT-D Moss Shoot Maps
    _, m_sub, m_trn, _, m_aged, _ = prospect_d_subcuticle_optics(MOSS_TRAITS)
    m_col = m_aged[None, None, :] * (1.0 - v_up[..., None]) * 0.55 + m_sub[None, None, :] * (0.45 + 0.75 * v_up[..., None])
    _save_rgb(tex_dir / "moss_shoot_albedo.png", m_col)
    _save_rgb(tex_dir / "moss_shoot_transmittance.png", m_trn[None, None, :] * (0.4 + 0.6 * v_up[..., None]))
    _save_gray(tex_dir / "moss_shoot_roughness.png", np.full((res, res), 0.78, np.float32))
    Image.fromarray(_height_to_normal(0.15 * mottle_f, strength=0.7), mode="RGB").save(tex_dir / "moss_shoot_normal.png")

    # 4. *Fomitopsis pinicola* (Red-Belted Conk) calibrated 1:1 to `ref_polypore_conk.jpg`!
    #    uv.y: 0..0.60 smooth resinous mahogany-red/chestnut crust with dusty bloom & concentric grooves ->
    #          0.60..0.68 narrow warm amber-ochre belt -> 0.68..0.73 thin matte pale-cream lip ->
    #          0.73..1.0 uniform pale-cream hymenophore with subtle micro-pores (ZERO harsh B&W noise!)
    fv = v_up
    mott_coarse = gaussian_filter(rng.standard_normal((res, res)).astype(np.float32), sigma=12.0)
    mott_coarse = np.clip(0.5 + mott_coarse * 1.9, 0.0, 1.0)
    mott_fine = gaussian_filter(rng.standard_normal((res, res)).astype(np.float32), sigma=3.5)
    mott_fine = np.clip(0.5 + mott_fine * 1.6, 0.0, 1.0)
    fv_wavy = fv + 0.012 * (mott_coarse - 0.5)
    ring_w = 0.5 + 0.5 * np.sin(fv_wavy * 46.0 + 0.8 * np.sin(xx * 6.283))
    c_crust_dark = np.array([0.058, 0.017, 0.011], np.float32)[None, None, :]   # rich mahogany-red resinous crust
    c_crust_dust = np.array([0.110, 0.062, 0.052], np.float32)[None, None, :]   # subtle dusty mauve-grey bloom
    c_amber = np.array([0.26, 0.125, 0.038], np.float32)[None, None, :]         # warm amber-ochre growing belt
    c_cream = np.array([0.40, 0.37, 0.31], np.float32)[None, None, :]           # thin matte pale-cream lip
    c_pore = np.array([0.38, 0.36, 0.30], np.float32)[None, None, :]            # uniform cream hymenophore underside
    w_amb = np.clip((fv_wavy - 0.60) / 0.04, 0.0, 1.0) * (1.0 - np.clip((fv_wavy - 0.68) / 0.022, 0.0, 1.0))
    w_rim = np.clip((fv_wavy - 0.675) / 0.018, 0.0, 1.0) * (1.0 - np.clip((fv_wavy - 0.735) / 0.016, 0.0, 1.0))
    w_por = np.clip((fv - 0.73) / 0.02, 0.0, 1.0)
    crust_base = c_crust_dark * (1.0 - 0.36 * mott_coarse[..., None]) + c_crust_dust * (0.36 * mott_coarse[..., None])
    col_c = crust_base * (0.72 + 0.44 * ring_w[..., None]) * (0.86 + 0.26 * mott_fine[..., None])
    col_c = col_c * (1.0 - w_amb[..., None]) + (c_amber * (0.84 + 0.24 * mott_fine[..., None])) * w_amb[..., None]
    col_c = col_c * (1.0 - w_rim[..., None]) + (c_cream * (0.92 + 0.12 * mott_fine[..., None])) * w_rim[..., None]
    # Ultra-fine subtle pores matching `ref_polypore_conk.jpg` (almost uniform pale cream, low-contrast micro-stipple!)
    pores_fine = rng.standard_normal((res, res)).astype(np.float32)
    pore_dots = np.clip(gaussian_filter(pores_fine, sigma=0.55) * 1.9, -1.0, 1.0)
    pore_pit = (pore_dots < -0.52).astype(np.float32)
    col_c = col_c * (1.0 - w_por[..., None]) + (c_pore * (1.0 - 0.14 * pore_pit[..., None])) * w_por[..., None]
    rgh_c = np.clip(0.30 + 0.14 * (1.0 - ring_w) + 0.10 * mott_coarse + 0.54 * w_rim + 0.58 * w_por, 0.26, 0.94)
    h_c = (0.42 * ring_w + 0.24 * mott_fine) * (1.0 - w_por) - 0.16 * pore_pit * w_por
    _save_rgb(tex_dir / "polypore_albedo.png", col_c)
    _save_gray(tex_dir / "polypore_roughness.png", rgh_c)
    Image.fromarray(_height_to_normal(h_c, strength=1.55), mode="RGB").save(tex_dir / "polypore_normal.png")

    return optics_summary


# ---------------------------------------------------------------------------
# 7. Master Specimen 3 Exporter (All 3D Understory Organs + GPU Material Packs!)
# ---------------------------------------------------------------------------

def export_sierra_understory_specimen(out_dir: Path, *, seed: int = 303) -> Path:
    """Synthesize and export Track 3B Specimen 3 (Sierra Forest Floor & Understory) bundle for Cycles OptiX!"""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Generate GPU first-principles material packs (granite, moss carpet, forest duff, weathered nurse-log wood, pine bark!)
    mat_dir = out_dir / "materials"
    mat_dir.mkdir(parents=True, exist_ok=True)
    from simulature.matter.bark import generate_ponderosa_oldgrowth_bark_pbr
    from simulature.matter.geology_physics import gen_velvet_moss_carpet
    from simulature.matter.geology_soils import gen_forest_duff, gen_sierra_granite
    from simulature.matter.wood import WoodRecipe, generate_wood_pbr

    # Always refresh sierra_granite_2k (zero baked repeating cracks, 1.5-3.5 mm crystals) & 2K macro nurse-log bark!
    gen_sierra_granite(mat_dir, res=1024, seed=1101)
    if not (mat_dir / "forest_duff_2k_height16.png").is_file():
        gen_forest_duff(mat_dir, res=1024, seed=1104)
    if not (mat_dir / "velvet_moss_carpet_2k_height16.png").is_file():
        gen_velvet_moss_carpet(mat_dir, res=1024, seed=1707)
    bark_dir = mat_dir / "ponderosa_bark"
    # Macro flaky 2048x2048 over 0.62 m x 0.62 m (`0.30 mm/texel`) with ZERO periodic contour lines!
    generate_ponderosa_oldgrowth_bark_pbr(bark_dir, res=2048, seed=404, trunk_circumference_mm=620.0, trunk_height_mm=620.0, macro_flaky=True)
    wood_dir = mat_dir / "weathered_wood"
    # True log-scale weathered conifer heartwood: 1800 x 900 mm at 2048 x 1024 (`0.88 mm/texel` — 5x sharper than before!)
    generate_wood_pbr(WoodRecipe(species="scots_pine", width_mm=1800.0, height_mm=900.0, finish="raw", wear_level=0.88, drying_checks=0.94, spalting=0.36, res_x=2048, res_y=1024, seed=303), wood_dir)

    # 2. Build millimeter-scale 3D botanical organ prototypes + PROSPECT-D maps
    org_dir = out_dir / "organs"
    optics_summary = _build_understory_textures(org_dir, seed=seed)

    oak_lit_dir = out_dir / "oak_litter"
    pine_lit_dir = out_dir / "pine_litter"
    oak_lib = build_black_oak_organ_library(oak_lit_dir, seed=808)
    pine_lib = build_ponderosa_organ_library(pine_lit_dir, seed=747)

    fern_protos = []
    for coh, _ in FERN_COHORTS:
        for _ in range(3):
            fern_protos.append(build_bracken_fern_frond(rng, coh))
    grass_protos = [build_sierra_bunchgrass_tussock(rng) for _ in range(4)]
    moss_tuft_proto = build_moss_gametophyte_tuft(rng)
    polypore_protos = [build_polypore_conk_cluster(rng, variant=v) for v in range(3)]

    # 3. Build ONE continuous seamless forest floor + EXACT displaced-triangle surface sampler!
    ground_m, ground_grid_info = _build_continuous_forest_floor()
    sample_floor_disp = _make_displaced_floor_sampler(ground_grid_info, mat_dir / "forest_duff_2k_height16.png", box_scale=1.45, disp_scale=0.022)

    def _floor_disp_scalar(xv: float, zv: float) -> float:
        return float(sample_floor_disp(np.array([xv]), np.array([zv]))[0])

    # 4. Build decayed Ponderosa Nurse Log (wood + bark + draped 3D moss cushions!)
    log_m = build_nurse_log_meshes(rng)

    # 5. Build Cleaved Sierra Granodiorite Outcrops (5 half-buried angular outcrops + 42 granite scree cobbles!)
    granite_parts: list[Part] = []
    rock_specs = [
        (-1.75, -1.55, 0.92, 0.56, 0.78, 0.42),   # Hero north-west fractured Sierra granite outcrop!
        (-0.82, -1.88, 0.68, 0.40, 0.62, 1.65),   # Adjacent stepping granite shoulder
        (1.65, -1.25, 0.74, 0.42, 0.64, -0.78),   # East granodiorite boulder framing the nurse log!
        (-2.35, 0.85, 0.55, 0.28, 0.48, 2.15),    # Low foreground left bedrock shelf
        (2.15, 1.15, 0.48, 0.24, 0.44, 0.95),     # Right-side mossy granite block
    ]
    rock_centers = []
    rock_seeds = (seed + 50, seed + 63, seed + 76, seed + 89, seed + 117)  # Clean convex seeds (eliminates pinched pit on rock #5!)
    for ri, (rx, rz, sx, sy, sz, yaw) in enumerate(rock_specs):
        rp, rn, ru, ridx, _ = build_cleaved_rock_proto("granite", seed=rock_seeds[ri], tile_m=0.78)
        cyw, syw = math.cos(yaw), math.sin(yaw)
        p_sc = np.stack([rp[:, 0] * sx, rp[:, 1] * sy, rp[:, 2] * sz], axis=-1)
        p_rot = np.stack([p_sc[:, 0] * cyw - p_sc[:, 2] * syw, p_sc[:, 1], p_sc[:, 0] * syw + p_sc[:, 2] * cyw], axis=-1)
        gy_c = float(plot_ground_height(np.array([rx]), np.array([rz]))[0])
        p_rot[:, 0] += rx
        p_rot[:, 2] += rz
        # Bed 38% below ground surface so granite emerges organically from soil (ZERO sitting-on-top balls!)
        p_rot[:, 1] += gy_c + sy * 0.14
        n_rot = np.stack([rn[:, 0] * cyw - rn[:, 2] * syw, rn[:, 1], rn[:, 0] * syw + rn[:, 2] * cyw], axis=-1)
        granite_parts.append((p_rot.astype(np.float64), _unit(n_rot.astype(np.float64)), ru.astype(np.float64), ridx.reshape(-1, 3).astype(np.int32)))
        rock_centers.append((rx, rz, max(sx, sz) * 0.88))

    # 38 smaller angular granite scree cobbles scattered around the main outcrop talus zones
    for ci in range(38):
        host_x, host_z, host_r = rock_centers[ci % len(rock_centers)]
        ang_c = float(rng.uniform(0.0, 2.0 * math.pi))
        rad_c = host_r * float(rng.uniform(0.75, 2.35))
        cx, cz = host_x + math.cos(ang_c) * rad_c, host_z + math.sin(ang_c) * rad_c
        if abs(cx) > 3.6 or abs(cz) > 3.6:
            continue
        rp, rn, ru, ridx, _ = build_cleaved_rock_proto("granite", seed=seed + 200 + ci * 7, tile_m=0.55)
        sc = float(rng.uniform(0.055, 0.19))
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cyw, syw = math.cos(yaw), math.sin(yaw)
        p_sc = rp * np.array([sc * rng.uniform(0.8, 1.3), sc * rng.uniform(0.5, 0.9), sc * rng.uniform(0.8, 1.3)], np.float32)
        p_rot = np.stack([p_sc[:, 0] * cyw - p_sc[:, 2] * syw, p_sc[:, 1], p_sc[:, 0] * syw + p_sc[:, 2] * cyw], axis=-1)
        gy_c = float(plot_ground_height(np.array([cx]), np.array([cz]))[0])
        p_rot[:, 0] += cx; p_rot[:, 2] += cz; p_rot[:, 1] += gy_c + sc * 0.10
        n_rot = np.stack([rn[:, 0] * cyw - rn[:, 2] * syw, rn[:, 1], rn[:, 0] * syw + rn[:, 2] * cyw], axis=-1)
        granite_parts.append((p_rot.astype(np.float64), _unit(n_rot.astype(np.float64)), ru.astype(np.float64), ridx.reshape(-1, 3).astype(np.int32)))

    granite_m = _merge(granite_parts)
    # Exact per-vertex height above local forest floor (`rock_hag`) for genuine soil-contact humus staining on EVERY rock!
    gp_all = granite_m["pos"]
    rock_hag = np.maximum(0.0, gp_all[:, 1] - sample_floor_disp(gp_all[:, 0], gp_all[:, 2])).astype(np.float32)

    # 6. Emergent Moisture/Shade Ecological Placement of Understory Species!
    up_w = np.array([0.0, 1.0, 0.0], np.float32)
    def _dist_to_log(x: float, z: float) -> float:
        zl = -0.15 + 0.14 * math.sin(x * 0.85)
        dx_end = max(0.0, abs(x) - 1.92)
        return math.hypot(dx_end, z - zl)

    def _in_rock(x: float, z: float, pad: float = 0.0) -> bool:
        return any(math.hypot(x - rx, z - rz) < (rr + pad) for rx, rz, rr in rock_centers)

    # Build EXACT 3D mesh collision trees for log + granite so ZERO grass/ferns/litter can EVER pierce bark or rock!
    from scipy.spatial import cKDTree
    log_all_xz = np.concatenate([log_m["wood"]["pos"][:, [0, 2]], log_m["bark"]["pos"][:, [0, 2]], log_m["moss"]["pos"][:, [0, 2]]], axis=0)
    granite_xz = granite_m["pos"][:, [0, 2]]
    log_tree_xz = cKDTree(log_all_xz)
    rock_tree_xz = cKDTree(granite_xz)

    def _clear_of_log_rock(x: float, z: float, log_pad: float, rock_pad: float) -> bool:
        d_l, _ = log_tree_xz.query([x, z])
        if d_l < log_pad:
            return False
        d_r, _ = rock_tree_xz.query([x, z])
        return d_r >= rock_pad

    # 6a. Red-Belted Conk Polypore clusters (3 distinct variants!) fused directly INTO exact local bark/wood surface!
    poly_pos, poly_quat, poly_scl, poly_pro = [], [], [], []
    s_poly = [-0.55, -0.10, 0.34, 0.62]
    for pi_k, sp_v in enumerate(s_poly):
        pt_c, r_c, _ = _nurse_log_centerline(np.array([sp_v]))
        pt_n, _, _ = _nurse_log_centerline(np.array([sp_v + 0.05]))
        t_v = _unit((pt_n[0] - pt_c[0]).astype(np.float64))
        u_v = _unit(np.cross(t_v, np.array([0.0, 1.0, 0.0])))
        if u_v[2] < 0.0:
            u_v = -u_v
        v_v = _unit(np.cross(u_v, t_v))
        if v_v[1] < 0.0:
            v_v = -v_v
        th = float(rng.uniform(0.92, 1.20)) if pi_k in (0, 1, 2) else float(rng.uniform(-1.30, -0.95))
        r_dir = v_v * math.cos(th) + u_v * math.sin(th)
        rw_loc, has_b_loc, b_th_loc, _ = _log_surface_fields(sp_v, th, float(r_c[0]))
        r_outer = rw_loc + (b_th_loc if has_b_loc else 0.0)
        # Slight upward tilt on hero conk sibling (`+10 deg`) + natural horizontal bracket shelf so underside pores peek out!
        p_att = pt_c[0] + r_dir * (r_outer - 0.008)
        poly_pos.append(p_att.astype(np.float32))
        out_h = _unit(np.array([r_dir[0], 0.14 if pi_k == 1 else 0.0, r_dir[2]]))
        poly_quat.append(_quat_from_y_up(_unit(np.array([-0.14 * r_dir[0], 1.0, -0.14 * r_dir[2]]) if pi_k == 1 else np.array([0.0, 1.0, 0.0])), out_h))
        poly_scl.append(float(rng.uniform(0.92, 1.12)))
        poly_pro.append(pi_k % len(polypore_protos))

    # 6b. Western Bracken Fern (*Pteridium aquilinum*) clonal drifts + COMPLETE UNCROPPED BRACKEN PINNA IN PANEL 01!
    p_log_mid = poly_pos[1] if len(poly_pos) > 1 else np.array([-0.15, 0.24, 0.25], np.float32)
    macro_eye = p_log_mid + np.array([0.21, 0.095, 0.62], np.float32)  # crisp ~42 cm macro framing full pinna + bulbous conk + bark + moss!
    macro_tgt = p_log_mid + np.array([-0.08, 0.020, 0.01], np.float32)

    fern_pos, fern_quat, fern_scl, fern_pro = [], [], [], []
    # Compute exact local blade centroid of `fern_protos[0]` so ONE COMPLETE pinna (rachis to tip!) sits cleanly inside panel 01!
    hb_v = fern_protos[0]["blade"]["pos"]
    hb_ctr = hb_v.mean(axis=0)
    p_want = macro_tgt + np.array([-0.075, 0.045, 0.14], np.float32)
    d_fwd_h = _unit(np.array([0.88, 0.0, -0.47], dtype=np.float64))
    h_scl = 0.76
    hf_x = float(p_want[0] - d_fwd_h[0] * (float(hb_ctr[2]) * h_scl))
    hf_z = float(p_want[2] - d_fwd_h[2] * (float(hb_ctr[2]) * h_scl))
    hf_y = _floor_disp_scalar(hf_x, hf_z)
    h_scl = float(np.clip((float(p_want[1]) - hf_y) / max(float(hb_ctr[1]), 0.16), 0.58, 1.08))
    hf_x = float(p_want[0] - d_fwd_h[0] * (float(hb_ctr[2]) * h_scl))
    hf_z = float(p_want[2] - d_fwd_h[2] * (float(hb_ctr[2]) * h_scl))
    hf_y = _floor_disp_scalar(hf_x, hf_z)
    fern_pos.append([hf_x, hf_y, hf_z])
    fern_quat.append(_quat_from_y_up(np.array([0.0, 1.0, 0.0]), d_fwd_h))
    fern_scl.append(h_scl)
    fern_pro.append(0)

    fern_clumps = [
        (-0.95, 0.48, 7), (0.55, 0.56, 8), (-1.45, -0.82, 6), (1.15, -0.68, 7),
        (-0.18, -0.95, 6), (1.85, 0.25, 6), (-2.15, -0.25, 5), (-1.10, 1.55, 5),
        (-2.8, -3.2, 6), (2.4, -3.8, 6), (-0.4, -4.5, 6), (-3.8, -5.2, 6),
        (-5.8, -6.5, 7), (-4.6, -8.8, 7), (-6.8, -10.5, 6), (-2.6, -9.2, 6),  # Fill upper-left slope in `05`!
    ]
    for ci, (fx0, fz0, n_fr) in enumerate(fern_clumps):
        for kf in range(n_fr):
            fx = fx0 + float(rng.normal(0.0, 0.26))
            fz = fz0 + float(rng.normal(0.0, 0.26))
            if not _clear_of_log_rock(fx, fz, log_pad=0.22, rock_pad=0.20):
                continue
            # Keep clear sightlines for BOTH panel 01 macro AND panel 04 grass/litter macro!
            if (float(p_log_mid[0]) - 0.28 < fx < float(p_log_mid[0]) + 0.50) and (float(p_log_mid[2]) - 0.05 < fz < float(p_log_mid[2]) + 0.85):
                continue
            if (0.45 < fx < 1.55) and (1.10 < fz < 2.25):
                continue
            fy = _floor_disp_scalar(fx, fz)
            yaw = kf * GOLDEN_ANGLE + float(rng.uniform(-0.3, 0.3))
            ref_z = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
            tilt_axis = _unit(np.array([rng.normal(0, 0.06), 1.0, rng.normal(0, 0.06)]))
            d_log = _dist_to_log(fx, fz)
            if d_log < 0.85 and float(rng.random()) < 0.65:
                coh_i = 0
            elif float(rng.random()) < 0.20:
                coh_i = 2
            else:
                coh_i = 1
            fern_pos.append([fx, fy, fz])
            fern_quat.append(_quat_from_y_up(tilt_axis, ref_z))
            fern_scl.append(float(rng.uniform(0.76, 1.22)))
            fern_pro.append(coh_i * 3 + int(rng.integers(0, 3)))

    # 6c. Sierra Bunchgrass seated on EXACT displaced floor (`-18 mm` rooted -> 0.0% airborne!), covering upper-left slope too!
    grass_pos, grass_quat, grass_scl, grass_pro = [], [], [], []
    for hgx, hgz, hgs in ((0.76, 1.38, 1.02), (0.58, 1.22, 0.92), (0.98, 1.24, 1.08), (0.70, 1.56, 0.86)):
        grass_pos.append([hgx, _floor_disp_scalar(hgx, hgz) - 0.018, hgz])
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        grass_quat.append(_quat_from_y_up(up_w, np.array([math.sin(yaw), 0.0, math.cos(yaw)])))
        grass_scl.append(hgs)
        grass_pro.append(int(rng.integers(0, len(grass_protos))))

    for _ in range(1150):
        r_g = float(rng.uniform(0.0, 1.0) ** 0.72) * 15.5
        ang_g = float(rng.uniform(0.0, 2.0 * math.pi))
        gx, gz = math.cos(ang_g) * r_g - 1.2, math.sin(ang_g) * r_g - 2.6
        if gz > 5.8:
            continue
        if not _clear_of_log_rock(gx, gz, log_pad=0.38, rock_pad=0.36):
            continue
        if (float(p_log_mid[0]) - 0.25 < gx < float(p_log_mid[0]) + 0.58) and (float(p_log_mid[2]) - 0.15 < gz < float(p_log_mid[2]) + 0.88):
            continue
        gy = _floor_disp_scalar(gx, gz) - 0.018
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        grass_pos.append([gx, gy, gz])
        grass_quat.append(_quat_from_y_up(up_w, np.array([math.sin(yaw), 0.0, math.cos(yaw)])))
        grass_scl.append(float(rng.uniform(0.68, 1.12)))
        grass_pro.append(int(rng.integers(0, len(grass_protos))))

    # 6d. Dense plush feathery 3D Bryophyte Moss Gametophyte Shoots (`~9,000` tufts covering 100% of moss cushion!)
    mt_pos, mt_quat, mt_scl = [], [], []
    for mp, mn in zip(log_m["moss_loci_pos"], log_m["moss_loci_nrm"]):
        if float(mn[1]) < 0.15 or _in_rock(float(mp[0]), float(mp[2]), pad=0.18):
            continue
        t1 = _unit(np.cross(mn, np.array([0.0, 0.0, 1.0]) if abs(mn[2]) < 0.8 else np.array([1.0, 0.0, 0.0])))
        t2 = _unit(np.cross(mn, t1))
        for _ in range(11):
            p_m = mp + t1 * float(rng.uniform(-0.022, 0.022)) + t2 * float(rng.uniform(-0.022, 0.022)) - mn * 0.0015
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            mt_pos.append(p_m)
            mt_quat.append(_quat_from_y_up(mn, np.array([math.sin(yaw), 0.0, math.cos(yaw)])))
            mt_scl.append(float(rng.uniform(0.95, 1.48)))

    # 6e. Curled, Cupped 3D Fallen Oak Leaves, Fallen Pine Needles & Weathered Cones seated on EXACT displaced floor!
    duff_leaves_raw = [lf for lf in oak_lib["leaves"] if lf["cohort"] == "duff_litter"][:5]
    duff_leaves = []
    for k_dl, dl in enumerate(duff_leaves_raw):
        lp = dl["pos"].copy().astype(np.float64)
        lx_loc, ly_len, lz_thk = lp[:, 0], lp[:, 1], lp[:, 2]
        l_span = max(float(ly_len.max() - ly_len.min()), 0.05)
        w_span = max(float(np.abs(lx_loc).max()), 0.02)
        s_norm = (ly_len - ly_len.min()) / l_span
        u_norm = lx_loc / w_span
        curl_amp = 0.014 + 0.004 * (k_dl % 3)
        cup_y = curl_amp * (u_norm ** 2) + 0.011 * np.sin(s_norm * math.pi * 1.35 + k_dl * 0.9) * (0.4 + 0.6 * np.abs(u_norm)) + lz_thk
        cup_y -= float(cup_y.min())
        p_curled = np.stack([lx_loc, cup_y, ly_len - 0.5 * l_span], axis=-1)
        tri_dl = dl["idx"].reshape(-1, 3).astype(np.int32)
        out_dl = np.broadcast_to(np.array([[0.0, 1.0, 0.0]]), p_curled.shape).copy()
        p_c, n_c, uv_c, t_c = _part(p_curled, dl["uv"].astype(np.float64), tri_dl, out_dl)
        duff_leaves.append({
            "pos": p_c.astype(np.float32), "nrm": n_c.astype(np.float32),
            "uv": uv_c.astype(np.float32), "idx": t_c.reshape(-1).astype(np.uint32),
        })

    def _floor_normal(xv: float, zv: float) -> np.ndarray:
        eps = 0.06
        dhdx = (_floor_disp_scalar(xv + eps, zv) - _floor_disp_scalar(xv - eps, zv)) / (2.0 * eps)
        dhdz = (_floor_disp_scalar(xv, zv + eps) - _floor_disp_scalar(xv, zv - eps)) / (2.0 * eps)
        return _unit(np.array([-dhdx, 1.0, -dhdz], dtype=np.float64))

    leaf_pos, leaf_quat, leaf_scl, leaf_pro = [], [], [], []
    for _ in range(5200):
        r_l = float(rng.uniform(0.0, 1.0) ** 0.68) * 15.0
        ang_l = float(rng.uniform(0.0, 2.0 * math.pi))
        lx, lz = math.cos(ang_l) * r_l - 1.0, math.sin(ang_l) * r_l - 2.2
        if lz > 5.6 or not _clear_of_log_rock(lx, lz, log_pad=0.14, rock_pad=0.10):
            continue
        ly = _floor_disp_scalar(lx, lz) - 0.009
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        fn = _floor_normal(lx, lz)
        ref_z = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float64)
        leaf_pos.append([lx, ly, lz])
        leaf_quat.append(_quat_from_y_up(fn, ref_z))
        leaf_scl.append(float(rng.uniform(0.66, 1.04)))
        leaf_pro.append(int(rng.integers(0, len(duff_leaves))))

    need_pos, need_quat, need_scl = [], [], []
    for _ in range(13500):
        r_n = float(rng.uniform(0.0, 1.0) ** 0.68) * 15.0
        ang_n = float(rng.uniform(0.0, 2.0 * math.pi))
        nx, nz = math.cos(ang_n) * r_n - 1.0, math.sin(ang_n) * r_n - 2.2
        if nz > 5.6 or not _clear_of_log_rock(nx, nz, log_pad=0.10, rock_pad=0.06):
            continue
        ny = _floor_disp_scalar(nx, nz) - 0.008
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        fn_n = _floor_normal(nx, nz)
        # Align pine needle fascicle tangent to the exact local displaced forest-floor slope!
        t_flat = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float64)
        ax_n = _unit(t_flat - fn_n * float(np.dot(t_flat, fn_n)))
        need_pos.append([nx, ny, nz])
        need_quat.append(_quat_from_y_up(ax_n, fn_n))
        need_scl.append(float(rng.uniform(0.68, 1.08)))

    cone_pos, cone_quat, cone_scl = [], [], []
    cone_seeds = [(0.92, 1.48), (-0.42, 0.85)]
    for cx, cz in cone_seeds:
        cy = _floor_disp_scalar(cx, cz) + 0.010
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cone_pos.append([cx, cy, cz])
        cone_quat.append(_quat_from_y_up(np.array([math.cos(yaw), 0.06, math.sin(yaw)]), up_w))
        cone_scl.append(0.90)
    for _ in range(28):
        cx, cz = float(rng.uniform(-3.6, 3.6)), float(rng.uniform(-4.0, 3.0))
        if not _clear_of_log_rock(cx, cz, log_pad=0.22, rock_pad=0.16):
            continue
        cy = _floor_disp_scalar(cx, cz) + 0.010
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cone_pos.append([cx, cy, cz])
        cone_quat.append(_quat_from_y_up(np.array([math.cos(yaw), 0.08, math.sin(yaw)]), up_w))
        cone_scl.append(float(rng.uniform(0.76, 1.06)))

    # Export exact grounded surrounding Ponderosa pine placements `(tx, exact_floor_y - sink, tz, scale, yaw_deg)`!
    raw_trees = [
        (-4.6, -6.2, 0.88, 25.0, 0.22),
        (1.4,  -7.8, 1.00, 140.0, 0.22),
        (5.8,  -5.2, 0.84, 235.0, 0.22),
        (-7.4, -3.4, 0.92, 85.0, 0.22),
        (-2.2, -12.5, 0.96, 175.0, 0.24),
        (4.5,  -13.2, 1.05, 55.0, 0.24),
        (-8.8, -11.4, 0.90, 290.0, 0.24),
        (9.2,  -10.0, 0.94, 15.0, 0.24),
        (-5.6, -15.5, 1.02, 210.0, 0.24),
        (-0.8, -19.5, 1.10, 110.0, 0.26),
        (7.2,   8.8, 0.96, 310.0, 0.20),
        (11.5,  5.2, 0.90, 195.0, 0.20),
    ]
    tree_placements = [
        [tx, round(_floor_disp_scalar(tx, tz) - sink_m, 4), tz, sc_v, yaw_deg]
        for (tx, tz, sc_v, yaw_deg, sink_m) in raw_trees
    ]

    # EXACT FULL-VERTEX, FULL-INSTANCE CONTACT AUDIT against the displaced triangulated `ForestFloor` surface!
    def _measure_exact_clearance(inst_pos, inst_quat, inst_scl, proto_verts_list, proto_idx_arr=None):
        if len(inst_pos) == 0:
            return {"n_eval": 0, "p50_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "pct_airborne_gt_5mm": 0.0}
        ip = np.asarray(inst_pos, dtype=np.float64)
        iq = np.asarray(inst_quat, dtype=np.float64)
        isc = np.asarray(inst_scl, dtype=np.float64)
        n_i = len(ip)
        qx, qy, qz, qw = iq[:, 0], iq[:, 1], iq[:, 2], iq[:, 3]
        R = np.empty((n_i, 3, 3), dtype=np.float64)
        R[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz); R[:, 0, 1] = 2 * (qx * qy - qz * qw); R[:, 0, 2] = 2 * (qx * qz + qy * qw)
        R[:, 1, 0] = 2 * (qx * qy + qz * qw); R[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz); R[:, 1, 2] = 2 * (qy * qz - qx * qw)
        R[:, 2, 0] = 2 * (qx * qz - qy * qw); R[:, 2, 1] = 2 * (qy * qz + qx * qw); R[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)

        min_xyz = np.empty((n_i, 3), dtype=np.float64)
        p_ids = np.zeros(n_i, dtype=np.int32) if proto_idx_arr is None else np.asarray(proto_idx_arr, dtype=np.int32)
        for pk, pv in enumerate(proto_verts_list):
            sel = np.nonzero(p_ids == pk)[0]
            if len(sel) == 0:
                continue
            pv64 = pv.astype(np.float64)
            # Chunk to keep RAM modest while checking EVERY vertex of EVERY instance!
            for c0 in range(0, len(sel), 512):
                sl = sel[c0:c0 + 512]
                # World Y = R[:, 1, :] @ pv.T * scale + ip[:, 1]
                wy = np.einsum("nj,vj->nv", R[sl, 1, :], pv64) * isc[sl, None] + ip[sl, 1:2]
                k_min = np.argmin(wy, axis=1)
                v_best = pv64[k_min]
                wx = np.einsum("nj,nj->n", R[sl, 0, :], v_best) * isc[sl] + ip[sl, 0]
                wz = np.einsum("nj,nj->n", R[sl, 2, :], v_best) * isc[sl] + ip[sl, 2]
                min_xyz[sl, 0] = wx
                min_xyz[sl, 1] = wy[np.arange(len(sl)), k_min]
                min_xyz[sl, 2] = wz

        floor_y_eval = sample_floor_disp(min_xyz[:, 0], min_xyz[:, 2])
        ga = (min_xyz[:, 1] - floor_y_eval) * 1000.0
        return {
            "n_eval": int(n_i),
            "p50_mm": round(float(np.percentile(ga, 50)), 2),
            "p95_mm": round(float(np.percentile(ga, 95)), 2),
            "max_mm": round(float(ga.max()), 2),
            "pct_airborne_gt_5mm": round(float((ga > 5.0).mean() * 100.0), 2),
        }

    contact_audit = {
        "ferns": _measure_exact_clearance(fern_pos, fern_quat, fern_scl, [fp["stem"]["pos"] for fp in fern_protos], fern_pro),
        "grass": _measure_exact_clearance(grass_pos, grass_quat, grass_scl, [gp["live"]["pos"] for gp in grass_protos], grass_pro),
        "oak_leaves": _measure_exact_clearance(leaf_pos, leaf_quat, leaf_scl, [dl["pos"] for dl in duff_leaves], leaf_pro),
        "pine_needles": _measure_exact_clearance(need_pos, need_quat, need_scl, [pine_lib["fascicles"][-1]["needle_pos"]]),
        "cones": _measure_exact_clearance(cone_pos, cone_quat, cone_scl, [pine_lib["cone"]["pos"]]),
        "note": "Exact full-vertex, full-instance clearance against triangulated ForestFloor + 16-bit duff displacement (negative = rooted/bedded into humus).",
    }

    # 7. Pack everything into ONE self-contained `.npz` + `metadata.json`!
    arrays: dict[str, np.ndarray] = {
        "ground_pos": ground_m["pos"], "ground_nrm": ground_m["nrm"], "ground_uv": ground_m["uv"], "ground_idx": ground_m["idx"],
        "granite_pos": granite_m["pos"], "granite_nrm": granite_m["nrm"], "granite_uv": granite_m["uv"], "granite_idx": granite_m["idx"],
        "granite_hag": rock_hag,
        "log_wood_pos": log_m["wood"]["pos"], "log_wood_nrm": log_m["wood"]["nrm"], "log_wood_uv": log_m["wood"]["uv"], "log_wood_idx": log_m["wood"]["idx"],
        "log_bark_pos": log_m["bark"]["pos"], "log_bark_nrm": log_m["bark"]["nrm"], "log_bark_uv": log_m["bark"]["uv"], "log_bark_idx": log_m["bark"]["idx"],
        "log_moss_pos": log_m["moss"]["pos"], "log_moss_nrm": log_m["moss"]["nrm"], "log_moss_uv": log_m["moss"]["uv"], "log_moss_idx": log_m["moss"]["idx"],
        "proto_moss_pos": moss_tuft_proto["pos"], "proto_moss_nrm": moss_tuft_proto["nrm"], "proto_moss_uv": moss_tuft_proto["uv"], "proto_moss_idx": moss_tuft_proto["idx"],
        "proto_cone_pos": pine_lib["cone"]["pos"], "proto_cone_nrm": pine_lib["cone"]["nrm"], "proto_cone_uv": pine_lib["cone"]["uv"], "proto_cone_idx": pine_lib["cone"]["idx"],
        "proto_needle_pos": pine_lib["fascicles"][-1]["needle_pos"], "proto_needle_nrm": pine_lib["fascicles"][-1]["needle_nrm"],
        "proto_needle_uv": pine_lib["fascicles"][-1]["needle_uv"], "proto_needle_idx": pine_lib["fascicles"][-1]["needle_idx"],
        "fern_pos": np.asarray(fern_pos, np.float32), "fern_quat": np.asarray(fern_quat, np.float32),
        "fern_scale": np.asarray(fern_scl, np.float32), "fern_proto": np.asarray(fern_pro, np.int32),
        "grass_pos": np.asarray(grass_pos, np.float32), "grass_quat": np.asarray(grass_quat, np.float32),
        "grass_scale": np.asarray(grass_scl, np.float32), "grass_proto": np.asarray(grass_pro, np.int32),
        "moss_tuft_pos": np.asarray(mt_pos, np.float32), "moss_tuft_quat": np.asarray(mt_quat, np.float32), "moss_tuft_scale": np.asarray(mt_scl, np.float32),
        "poly_pos": np.asarray(poly_pos, np.float32), "poly_quat": np.asarray(poly_quat, np.float32),
        "poly_scale": np.asarray(poly_scl, np.float32), "poly_proto": np.asarray(poly_pro, np.int32),
        "leaf_pos": np.asarray(leaf_pos, np.float32), "leaf_quat": np.asarray(leaf_quat, np.float32),
        "leaf_scale": np.asarray(leaf_scl, np.float32), "leaf_proto": np.asarray(leaf_pro, np.int32),
        "needle_pos": np.asarray(need_pos, np.float32), "needle_quat": np.asarray(need_quat, np.float32), "needle_scale": np.asarray(need_scl, np.float32),
        "cone_pos": np.asarray(cone_pos, np.float32), "cone_quat": np.asarray(cone_quat, np.float32), "cone_scale": np.asarray(cone_scl, np.float32),
    }
    for k, pp in enumerate(polypore_protos):
        for arr_k in ("pos", "nrm", "uv", "idx"):
            arrays[f"proto_poly_{k}_{arr_k}"] = pp[arr_k]
    for k, fp in enumerate(fern_protos):
        for part_k in ("stem", "blade"):
            for arr_k in ("pos", "nrm", "uv", "idx"):
                arrays[f"proto_fern_{k}_{part_k}_{arr_k}"] = fp[part_k][arr_k]
    for k, gp in enumerate(grass_protos):
        for part_k in ("live", "dry"):
            for arr_k in ("pos", "nrm", "uv", "idx"):
                arrays[f"proto_grass_{k}_{part_k}_{arr_k}"] = gp[part_k][arr_k]
    for k, dl in enumerate(duff_leaves):
        for arr_k in ("pos", "nrm", "uv", "idx"):
            arrays[f"proto_duff_leaf_{k}_{arr_k}"] = dl[arr_k]

    np.savez(out_dir / "specimen_understory.npz", **arrays)

    # Diagnostic cameras (Y-up -> converted to Z-up inside Blender renderer!)
    # Unobstructed hero macro framing: sunlit bracken pinna + gnarled Red-Belted Conk fused in bark + velvet moss shoots!
    grass_y_tgt = _floor_y(0.76, 1.38)
    cameras = {
        "macro_fern_moss": {
            "eye": macro_eye.tolist(),
            "target": macro_tgt.tolist(),
            "lens_mm": 56.0,
        },
        "detail_log_granite": {
            "eye": [-0.15, 0.90, 2.05],
            "target": [-0.55, 0.22, -0.35],
            "lens_mm": 52.0,
        },
        "macro_grass_litter": {
            "eye": [1.34, grass_y_tgt + 0.34, 2.08],
            "target": [0.78, grass_y_tgt + 0.08, 1.38],
            "lens_mm": 62.0,
        },
        "full_plot": {
            "eye": [2.05, 1.48, 3.95],
            "target": [-0.20, 0.26, -0.55],
            "lens_mm": 42.0,
        },
    }
    meta = {
        "specimen": "Specimen 3: Sierra Nevada Mixed-Conifer Forest Floor & Understory",
        "seed": int(seed),
        "sun_elevation_deg": float(SUN_ELEV_DEG),
        "sun_rotation_deg": float(SUN_ROT_DEG),
        "fern_cohorts": [fp["cohort"] for fp in fern_protos],
        "n_grass_protos": len(grass_protos),
        "n_polypore_protos": len(polypore_protos),
        "n_duff_leaf_protos": len(duff_leaves),
        "tree_placements": tree_placements,
        "cameras": cameras,
        "optics_summary": optics_summary,
        "contact_audit": contact_audit,
        "stats": {
            "n_fern_fronds": len(fern_pos),
            "n_grass_tussocks": len(grass_pos),
            "n_moss_tufts": len(mt_pos),
            "n_polypore_clusters": len(poly_pos),
            "n_fallen_oak_leaves": len(leaf_pos),
            "n_fallen_pine_fascicles": len(need_pos),
            "n_fallen_cones": len(cone_pos),
            "granite_tris": int(len(granite_m["idx"]) // 3),
            "nurse_log_tris": int((len(log_m["wood"]["idx"]) + len(log_m["bark"]["idx"]) + len(log_m["moss"]["idx"])) // 3),
            "build_s": round(time.perf_counter() - t0, 2),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    st = meta["stats"]
    print(
        f"[Specimen 3 · Sierra Understory] ferns={st['n_fern_fronds']} fronds, grass={st['n_grass_tussocks']} tussocks, "
        f"moss_tufts={st['n_moss_tufts']}, polypores={st['n_polypore_clusters']}, leaves={st['n_fallen_oak_leaves']}, "
        f"needles={st['n_fallen_pine_fascicles']*3:,} | built in {st['build_s']}s",
        flush=True,
    )
    return out_dir


__all__ = ["export_sierra_understory_specimen", "FERN_COHORTS", "GRASS_COHORTS"]
