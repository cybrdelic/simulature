"""3D Volumetric Stratigraphic Sandstone Differential Erosion, Conjugate Jointing, Physical Block Detachment
& 3D Monument-Valley Cathedral Mesa / Sentinel Butte Solver (GPU PyTorch + QEF Dual Contouring).

100% pure-code geological physics — ZERO OpenVDB voxel melting, ZERO manual stacked-cube kitbashing:
  - Alternating resistant Wingate/Navajo quartz-sandstone beds & recessed Kayenta/Chinle shale undercuts
  - Planar orthogonal & conjugate tectonic unloading joint planes
  - Physical brow block detachment carving exact convex polyhedral sockets (`phi_final = max(phi_raw, -phi_blk)`)
    with `fresh_scar` interior mineral exposure
  - Crisp 3D QEF Dual Contouring extraction (`extract_dual_contour_mesh`, `0` open edges, 32-deg dihedral creases)
  - Dedicated 3D watertight Cathedral Mesa & Twin-Pinnacle Sentinel Butte (vertical dihedral flutes + flat caprock!)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from simulature.foundry.gltf_pack import MeshAsset
from simulature.physics.dual_contour import DualContourMesh, extract_dual_contour_mesh


def _dev(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _smax(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    if k <= 1e-6:
        return torch.maximum(a, b)
    h = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0)
    return a * h + b * (1.0 - h) + k * h * (1.0 - h)


def _smin(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    return -_smax(-a, -b, k)


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - float(e0)) / max(float(e1) - float(e0), 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _tri_crag(
    X: torch.Tensor,
    Y: torch.Tensor,
    Z: torch.Tensor,
    freqs: list[tuple[float, float]],
    rng: np.random.Generator,
) -> torch.Tensor:
    """Crisp angular 3D spall/fracture micro-facet field (abs-ridged planes, NEVER mushy sine blobs)."""
    acc = torch.zeros_like(X)
    for k_f, amp in freqs:
        # Random unit fracture wavevectors
        d = rng.normal(size=3)
        d /= max(float(np.linalg.norm(d)), 1e-6)
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        w = torch.sin((X * float(d[0]) + Y * float(d[1]) + Z * float(d[2])) * float(k_f) + ph)
        # Sharp triangular/ridged facet waveform (`1 - 2|w|`) keeps rock faces crisp and chiseled!
        acc = acc + float(amp) * (0.5 - w.abs())
    return acc


def _sandstone_vcol_mask(
    dc: DualContourMesh,
    *,
    sand_slope_min: float = 0.68,
    sand_slope_max: float = 0.92,
    sand_cap: float = 0.72,
    scar_wt: np.ndarray | None = None,
) -> np.ndarray:
    """Compute RGBA vertex-color layer blend mask for `vcolMasks=True` sandstone materials.
    R = fresh fracture scar / crevice, G = wind-blown desert sand settling on flat shelves, B = wet/varnish.
    """
    ny = dc.nrm[:, 1]
    sand_g = np.clip((ny - sand_slope_min) / max(sand_slope_max - sand_slope_min, 1e-4), 0.0, 1.0) * sand_cap
    r_ch = np.zeros_like(sand_g, dtype=np.float32)
    if scar_wt is not None:
        r_ch = np.clip(scar_wt[dc.render_to_wt], 0.0, 1.0).astype(np.float32)
    b_ch = np.zeros_like(sand_g, dtype=np.float32)
    return np.stack([r_ch, sand_g.astype(np.float32), b_ch, np.ones_like(sand_g, dtype=np.float32)], axis=1)


@dataclass
class DetachedBlockRecord:
    """Physical polyhedral sandstone block carved out of a Wingate cliff socket."""

    block_id: int
    center_xyz: tuple[float, float, float]
    approx_radius_m: float
    planes_n: np.ndarray
    planes_d: np.ndarray


def build_wingate_cliff_massif(
    variant: int = 0,
    *,
    material_index: int = 3,
    seed: int = 202,
    grid_res: tuple[int, int, int] = (120, 144, 96),
    device: str | torch.device | None = None,
) -> tuple[MeshAsset, int, list[DetachedBlockRecord]]:
    """Build a razor-sharp 3D Stratified Wingate Sandstone Cliff Bastion with carved detachment sockets!

    Local coordinate frame:
      - Width along X: `[-3.8, +3.8]` m (`7.6 m` wide cliff face section)
      - Height along Y: `[-1.0, +9.8]` m (`10.8 m` towering vertical headwall; grounded `-1 m` below toe)
      - Depth along Z: `[-2.8, +2.6]` m (exposed front cliff face faces `+Z`!)
    Scaled onto canyon walls in `canyon_builder.py` so front `+Z` faces into the canyon!
    """
    dev = _dev(device)
    rng = np.random.default_rng(int(seed) + int(variant) * 313 + 17)
    nx, ny, nz = grid_res
    x_lo, x_hi = -3.85, 3.85
    y_lo, y_hi = -1.05, 9.85
    z_lo, z_hi = -2.85, 2.75
    sx = (x_hi - x_lo) / float(nx - 1)
    sy = (y_hi - y_lo) / float(ny - 1)
    sz = (z_hi - z_lo) / float(nz - 1)

    with torch.no_grad():
        xs = torch.linspace(x_lo, x_hi, nx, device=dev)
        ys = torch.linspace(y_lo, y_hi, ny, device=dev)
        zs = torch.linspace(z_lo, z_hi, nz, device=dev)
        Z3, Y3, X3 = torch.meshgrid(zs, ys, xs, indexing="ij")

        # Gentle authentic 2.5-deg tectonic bedding dip across the canyon wall
        dip_x = float(rng.uniform(-0.045, 0.045))
        dip_z = float(rng.uniform(-0.025, 0.025))
        y_bed = Y3 + dip_x * X3 + dip_z * Z3

        # 1. TRUE STRATIGRAPHIC DIFFERENTIAL EROSION PROFILE (sheer vertical Zion/Wingate cliff faces with
        #    subtle crisp 12-34 cm bedding ledges & recessed horizontal shale partings — ZERO Minecraft staircases!)
        n_beds = 16
        bed_edges = np.linspace(-0.6, 9.5, n_beds + 1, dtype=np.float32)
        bed_edges[1:-1] += rng.uniform(-0.16, 0.16, n_beds - 1).astype(np.float32)
        bed_edges = np.sort(bed_edges)
        protrude = np.zeros(n_beds, dtype=np.float32)
        for bi in range(n_beds):
            if bi in (3, 7, 11):
                protrude[bi] = float(rng.uniform(-0.34, -0.14))  # crisp realistic recessed shale parting
            elif bi in (0, 4, 8, 12):
                protrude[bi] = float(rng.uniform(0.10, 0.32))    # proud Wingate sandstone bed
            else:
                protrude[bi] = float(rng.uniform(-0.08, 0.14))

        dz_strata = torch.full_like(Y3, float(protrude[0]))
        parting_cut = torch.zeros_like(Y3)
        for bi in range(n_beds - 1):
            yc = float(bed_edges[bi + 1])
            w = _smoothstep(yc - 0.055, yc + 0.055, y_bed)
            dz_strata = dz_strata * (1.0 - w) + float(protrude[bi + 1]) * w
            parting_cut = parting_cut + float(rng.uniform(0.06, 0.16)) * torch.exp(-(((y_bed - yc) / 0.065) ** 2))

        # 2. SHEER VERTICAL PLANAR BUTTRESS FACES & CONJUGATE UNLOADING JOINTS (monumental Zion Wingate headwall!)
        z_front = torch.full_like(X3, -0.35)
        for bk in range(4):
            bx = -2.65 + bk * 1.78 + float(rng.uniform(-0.28, 0.28))
            bw = float(rng.uniform(0.95, 1.48))
            z_adv = float(rng.uniform(0.28, 1.15))
            ang_b = math.radians(float(rng.uniform(-22.0, 22.0)))
            lx = (X3 - bx) * math.cos(ang_b)
            butt_w = _smoothstep(bw + 0.12, bw - 0.06, lx.abs())
            tilt_f = float(rng.uniform(-0.14, 0.14)) * (X3 - bx)
            z_front = torch.maximum(z_front, -0.25 + (z_adv + tilt_f) * butt_w)

        # Slice 6 razor-sharp vertical / steep conjugate unloading joint clefts cleanly from top to bottom!
        joint_cleft = torch.zeros_like(X3)
        for jk in range(6):
            jx = float(np.linspace(-3.0, 3.0, 6)[jk] + rng.uniform(-0.34, 0.34))
            dip_j = math.radians(float(rng.uniform(-8.0, 8.0)))
            yaw_j = math.radians(float(rng.uniform(-16.0, 16.0)))
            dj = ((X3 - jx) * math.cos(dip_j) * math.cos(yaw_j) + (Y3 - 4.5) * math.sin(dip_j) + Z3 * math.sin(yaw_j)).abs()
            jw = float(rng.uniform(0.08, 0.20))
            jdepth = float(rng.uniform(0.42, 0.92))
            joint_cleft = joint_cleft + jdepth * ((1.0 - (dj / jw).clamp(0.0, 1.0)) ** 2)

        micro_crag = _tri_crag(X3, Y3, Z3, [(2.2, 0.095), (5.0, 0.048), (9.5, 0.022)], rng)
        fine_bed = 0.035 * torch.tanh(torch.sin(y_bed * 8.2 + float(rng.uniform(0, 6.28))) * 2.8)

        # Natural grounded talus-skirt rock toe sloping forward at the base (eliminates overhanging balcony gaps!)
        base_step = 1.05 * _smoothstep(3.2, -0.4, Y3)
        y_top = 8.65 + 0.65 * _smoothstep(-0.3, 0.3, X3 + float(rng.uniform(-0.9, 0.9))) - 0.55 * _smoothstep(1.2, 2.2, X3.abs())

        d_front = Z3 - (z_front + dz_strata + base_step - parting_cut - joint_cleft + fine_bed + micro_crag)
        d_top = Y3 - (y_top + 0.18 * micro_crag)
        # Close back/sides/bottom cleanly as a solid monolithic rock block (`0` open edges!)
        d_back = (z_lo + 0.25) - Z3
        d_sides = X3.abs() - (x_hi - 0.28)
        d_bot = (y_lo + 0.18) - Y3

        phi = _smax(_smax(_smax(_smax(d_front, d_top, 0.03), d_back, 0.05), d_sides, 0.05), d_bot, 0.05)

        # 3. PHYSICAL BLOCK DETACHMENT: Carve 5 exact convex polyhedral brow sockets (`phi = max(phi, -phi_blk)`)!
        scar_grid = torch.zeros_like(phi)
        detached: list[DetachedBlockRecord] = []
        for bi in range(5):
            bx = float(np.linspace(-2.4, 2.4, 5)[bi] + rng.uniform(-0.28, 0.28))
            by = float(rng.uniform(1.8, 7.6))
            # Find actual cliff front z at (bx, by)
            ix0 = int(np.clip(round((bx - x_lo) / sx), 2, nx - 3))
            iy0 = int(np.clip(round((by - y_lo) / sy), 2, ny - 3))
            col_phi = phi[:, iy0, ix0].cpu().numpy()
            inside_z = np.nonzero(col_phi < 0.0)[0]
            if len(inside_z) == 0:
                continue
            bz_surf = z_lo + float(inside_z[-1]) * sz
            rad_b = float(rng.uniform(0.42, 0.86))
            # Position block protruding slightly outward so carving leaves a crisp angular step scar (never a round cave!)
            cx, cy, cz = bx, by, bz_surf + rad_b * 0.28

            # Generate exact sandstone cleavage planes (horizontal top/bottom bedding + 4-5 vertical joints)
            p_n = [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
            p_d = [rad_b * float(rng.uniform(0.55, 0.82)), rad_b * float(rng.uniform(0.55, 0.82))]
            for k in range(5):
                ang = (2.0 * math.pi * k / 5.0) + float(rng.uniform(-0.32, 0.32))
                tilt = float(rng.uniform(-0.14, 0.14))
                v = np.array([math.cos(ang), tilt, math.sin(ang)], dtype=np.float32)
                v /= max(float(np.linalg.norm(v)), 1e-6)
                p_n.append(v.tolist())
                p_d.append(rad_b * float(rng.uniform(0.62, 0.96)))
            pn_np = np.asarray(p_n, dtype=np.float32)
            pd_np = np.asarray(p_d, dtype=np.float32)

            pn_t = torch.from_numpy(pn_np).to(dev)
            pd_t = torch.from_numpy(pd_np).to(dev)
            # Evaluate convex polyhedron SDF in local bounding box only (fast!)
            rx = X3 - cx; ry = Y3 - cy; rz = Z3 - cz
            phi_blk = rx * pn_t[0, 0] + ry * pn_t[0, 1] + rz * pn_t[0, 2] - pd_t[0]
            for pk in range(1, len(p_n)):
                d_pl = rx * pn_t[pk, 0] + ry * pn_t[pk, 1] + rz * pn_t[pk, 2] - pd_t[pk]
                phi_blk = _smax(phi_blk, d_pl, 0.02)

            phi = _smax(phi, -phi_blk, 0.025)
            scar_grid = torch.maximum(scar_grid, torch.exp(-((phi_blk / 0.16) ** 2)))
            detached.append(DetachedBlockRecord(bi, (cx, cy, cz), rad_b, pn_np, pd_np))

        dc = extract_dual_contour_mesh(
            phi, (x_lo, y_lo, z_lo), (sx, sy, sz),
            qef_reg=0.055, cell_clamp_margin=0.08, crease_deg=32.0, tile_m=2.8, device=dev,
        )
        # Sample fresh scar weights at watertight vertex positions
        fx = np.clip((dc.watertight_pos[:, 0] - x_lo) / sx, 0.0, nx - 1.001).astype(np.int32)
        fy = np.clip((dc.watertight_pos[:, 1] - y_lo) / sy, 0.0, ny - 1.001).astype(np.int32)
        fz = np.clip((dc.watertight_pos[:, 2] - z_lo) / sz, 0.0, nz - 1.001).astype(np.int32)
        scar_wt = scar_grid.cpu().numpy()[fz, fy, fx]

    cols = _sandstone_vcol_mask(dc, sand_slope_min=0.72, sand_slope_max=0.92, sand_cap=0.68, scar_wt=scar_wt)
    mesh = dc.to_mesh_asset(f"WingateCliffQEF_v{variant}", material_index=material_index, colors=cols)
    return mesh, dc.open_boundary_edges, detached


def build_sedimentary_bedrock_shelf(
    variant: int = 0,
    *,
    material_index: int = 3,
    seed: int = 202,
    grid_res: tuple[int, int, int] = (112, 64, 112),
    device: str | torch.device | None = None,
) -> tuple[MeshAsset, int]:
    """Build broad, grounded, multi-tiered horizontal Navajo sedimentary waterline bedrock shelves!

    Replaces hovering flat concrete pavers completely:
      - Deeply grounded solid skirt extending down to `y = -1.05 m` (ZERO hovering shadow gap underneath!)
      - 3 crisp stepped horizontal sedimentary tiers (`18-32 cm` natural terrace risers stepping smoothly down!)
      - Irregular orthogonal & diagonal fractured joint outlines (natural broken sandstone shoreline!)
      - Razor-sharp QEF Dual Contouring edges (`crease_deg=30 deg`, `0` open edges).
    """
    dev = _dev(device)
    rng = np.random.default_rng(int(seed) + int(variant) * 197 + 41)
    nx, ny, nz = grid_res
    x_lo, x_hi = -2.25, 2.25
    y_lo, y_hi = -1.15, 0.92
    z_lo, z_hi = -2.15, 2.15
    sx = (x_hi - x_lo) / float(nx - 1)
    sy = (y_hi - y_lo) / float(ny - 1)
    sz = (z_hi - z_lo) / float(nz - 1)

    with torch.no_grad():
        xs = torch.linspace(x_lo, x_hi, nx, device=dev)
        ys = torch.linspace(y_lo, y_hi, ny, device=dev)
        zs = torch.linspace(z_lo, z_hi, nz, device=dev)
        Z3, Y3, X3 = torch.meshgrid(zs, ys, xs, indexing="ij")

        # Build 3 broad overlapping stepped horizontal sandstone beds that widen toward the bottom (grounded pyramid!)
        tier_specs = [
            # (cy_top, radius_x, radius_z, offset_x, offset_z, n_planes)
            (0.06, 1.85, 1.78,  0.00,  0.00, 8),  # Broad lower waterline shelf emerging right out of creekbed
            (0.32, 1.48, 1.42,  0.22, -0.14, 7),  # Mid stepped flat sedimentary terrace
            (0.58, 1.05, 1.08,  0.42, -0.26, 7),  # Upper bank-side sandstone cap bench
        ]
        phi = torch.full_like(X3, 10.0)
        for ti, (y_top, rx_t, rz_t, ox_t, oz_t, n_pl) in enumerate(tier_specs):
            # Polygonal joint-bounded horizontal slab from deep y_lo up to crisp flat bedding top y_top
            lx = X3 - ox_t
            lz = Z3 - oz_t
            # Gentle flat-top sedimentary micro-dishing (shallow wind-sand pockets!)
            dish = 0.028 * torch.sin(lx * 1.9 + ti) * torch.cos(lz * 1.7 - ti * 1.3)
            slab_top = Y3 - (y_top + dish)
            slab_bot = (y_lo + 0.14) - Y3
            d_slab = _smax(slab_top, slab_bot, 0.015)

            for pk in range(n_pl):
                ang = (2.0 * math.pi * pk / n_pl) + float(rng.uniform(-0.26, 0.26))
                # Nearly vertical cleavage walls with tiny natural ledge batter (wider at bottom -> ZERO overhang gap!)
                ca, sa = math.cos(ang), math.sin(ang)
                r_lim = math.sqrt((ca * rx_t) ** 2 + (sa * rz_t) ** 2) * float(rng.uniform(0.84, 1.06))
                batter = 0.12 * (y_top - Y3).clamp_min(0.0)
                d_wall = lx * ca + lz * sa - (r_lim + batter)
                d_slab = _smax(d_slab, d_wall, 0.018)

            phi = _smin(phi, d_slab, 0.025)

        # Carve 3 fine horizontal bedding seam grooves along vertical riser edges + 2 hairline top joint cracks
        for y_seam in (-0.12, 0.12, 0.40):
            phi = phi + 0.055 * torch.exp(-(((Y3 - y_seam) / 0.032) ** 2))
        for jk in range(2):
            ang_j = float(rng.uniform(0.0, math.pi))
            off_j = float(rng.uniform(-0.65, 0.65))
            dj = ((X3 * math.cos(ang_j) + Z3 * math.sin(ang_j)) - off_j).abs()
            crack_top = _smoothstep(-0.2, 0.1, Y3)
            phi = phi + 0.048 * ((1.0 - (dj / 0.055).clamp(0.0, 1.0)) ** 2) * crack_top

        # Crisp fine sandstone surface texture micro-facets
        phi = phi + _tri_crag(X3, Y3, Z3, [(3.5, 0.032), (7.8, 0.016)], rng)

        dc = extract_dual_contour_mesh(
            phi, (x_lo, y_lo, z_lo), (sx, sy, sz),
            qef_reg=0.05, cell_clamp_margin=0.08, crease_deg=30.0, tile_m=2.1, device=dev,
        )

    cols = _sandstone_vcol_mask(dc, sand_slope_min=0.76, sand_slope_max=0.94, sand_cap=0.58)
    mesh = dc.to_mesh_asset(f"SedimentaryBedrockShelfQEF_v{variant}", material_index=material_index, colors=cols)
    return mesh, dc.open_boundary_edges


def build_fractured_talus_block(
    variant: int = 0,
    *,
    material_index: int = 3,
    seed: int = 202,
    grid_res: int = 68,
    device: str | torch.device | None = None,
) -> tuple[MeshAsset, int]:
    """Build a razor-sharp cleaved Navajo sandstone talus monolith / angular scree boulder via QEF Dual Contouring.

    Variant 0 produces the iconic flat-faced rectangular fractured slab block (like the tilted monolith on B4 scree!).
    """
    dev = _dev(device)
    rng = np.random.default_rng(int(seed) + int(variant) * 233 + 79)
    n = int(grid_res)
    lo, hi = -1.45, 1.45
    s = (hi - lo) / float(n - 1)

    with torch.no_grad():
        ax = torch.linspace(lo, hi, n, device=dev)
        Z3, Y3, X3 = torch.meshgrid(ax, ax, ax, indexing="ij")

        # Exact planar sandstone cleavage half-spaces: crisp parallel bedding top/bottom + steep orthogonal joints!
        if variant == 0:
            # Iconic rectangular tilted tabular monolith (sharp planar top & sides!)
            planes = [
                ([0.0,  1.0, 0.0], 0.52),
                ([0.0, -1.0, 0.0], 0.48),
                ([ 1.0, 0.08,  0.04], 0.98),
                ([-1.0, 0.06, -0.05], 0.94),
                ([ 0.05, 0.04,  1.0], 0.72),
                ([-0.06, -0.05, -1.0], 0.68),
                ([ 0.72, 0.35,  0.60], 1.02),  # chipped fracture corner bevel!
            ]
        else:
            rx = float(rng.uniform(0.75, 1.08))
            ry = float(rng.uniform(0.52, 0.84))
            rz = float(rng.uniform(0.70, 1.02))
            planes = [
                ([0.0,  1.0, 0.0], ry),
                ([0.0, -1.0, 0.0], ry * float(rng.uniform(0.85, 1.05))),
            ]
            n_side = int(rng.integers(5, 8))
            for k in range(n_side):
                ang = (2.0 * math.pi * k / n_side) + float(rng.uniform(-0.34, 0.34))
                tilt = float(rng.uniform(-0.26, 0.32))
                v = np.array([math.cos(ang), tilt, math.sin(ang)], dtype=np.float64)
                v /= max(float(np.linalg.norm(v)), 1e-6)
                r_lim = math.sqrt((v[0] * rx) ** 2 + (v[1] * ry) ** 2 + (v[2] * rz) ** 2) * float(rng.uniform(0.78, 0.98))
                planes.append((v.tolist(), r_lim))

        p0_n, p0_d = planes[0]
        phi = X3 * p0_n[0] + Y3 * p0_n[1] + Z3 * p0_n[2] - p0_d
        for pn, pd in planes[1:]:
            d_pl = X3 * pn[0] + Y3 * pn[1] + Z3 * pn[2] - pd
            phi = _smax(phi, d_pl, 0.025)

        # Horizontal sedimentary strata step grooves + crisp mineral spall facets
        strata_notch = 0.032 * torch.tanh(torch.sin(Y3 * 11.5 + float(rng.uniform(0, 6.28))) * 2.8)
        crag = _tri_crag(X3, Y3, Z3, [(3.2, 0.042), (7.4, 0.020)], rng)
        phi = phi + strata_notch + crag

        dc = extract_dual_contour_mesh(
            phi, (lo, lo, lo), (s, s, s),
            qef_reg=0.05, cell_clamp_margin=0.08, crease_deg=30.0, tile_m=1.8, device=dev,
        )

    cols = _sandstone_vcol_mask(dc, sand_slope_min=0.72, sand_slope_max=0.92, sand_cap=0.52)
    mesh = dc.to_mesh_asset(f"FracturedTalusBlockQEF_v{variant}", material_index=material_index, colors=cols)
    return mesh, dc.open_boundary_edges


def build_3d_cathedral_mesa(
    *,
    material_index: int = 9,
    seed: int = 202,
    grid_res: tuple[int, int, int] = (160, 120, 128),
    device: str | torch.device | None = None,
) -> tuple[MeshAsset, int]:
    """Build the Hero 3D Monument-Valley / Zion Cathedral Mesa via GPU QEF Dual Contouring!

    True 3D architectural geology (replaces the smooth heightfield gumdrop in `A3`!):
      - `~220 m` wide x `138 m` tall x `160 m` deep monolithic flat-topped mesa
      - Sweeping gullied red-earth talus apron (`y = 0..54 m`) with crisp radial erosion rills
      - Distinct terraced mid-cliff Kayenta ledge (`y = 54..78 m`)
      - Towering sheer Wingate vertical fluted cliff crown (`y = 78..134 m`) carved by 18 sharp vertical
        dihedral buttress fins & deep vertical shadow chimneys
      - Crisp eroded flat-topped horizontal caprock plateau (`y = 134..138 m`)!
    """
    dev = _dev(device)
    rng = np.random.default_rng(int(seed) + 911)
    nx, ny, nz = grid_res
    x_lo, x_hi = -132.0, 132.0
    y_lo, y_hi = -16.0, 146.0
    z_lo, z_hi = -98.0, 98.0
    sx = (x_hi - x_lo) / float(nx - 1)
    sy = (y_hi - y_lo) / float(ny - 1)
    sz = (z_hi - z_lo) / float(nz - 1)

    with torch.no_grad():
        xs = torch.linspace(x_lo, x_hi, nx, device=dev)
        ys = torch.linspace(y_lo, y_hi, ny, device=dev)
        zs = torch.linspace(z_lo, z_hi, nz, device=dev)
        Z3, Y3, X3 = torch.meshgrid(zs, ys, xs, indexing="ij")

        # Stepped radial footprint profile: broad talus skirt -> mid Kayenta cliff -> sheer fluted Wingate headwall!
        # Asymmetric Zion Temple silhouette: taller blocky main cathedral on right-center (`x = +10`), stepped west shoulder (`x = -68`)
        r_ang = torch.atan2(Z3, X3)
        # 18 sharp vertical dihedral buttress flutes & recessed vertical shadow canyons!
        flutes = (
            0.068 * (0.5 - torch.sin(r_ang * 11.0 + 0.4).abs())
            + 0.048 * (0.5 - torch.sin(r_ang * 19.0 - 1.1).abs())
            + 0.032 * (0.5 - torch.sin(r_ang * 31.0 + 2.3).abs())
        )
        # Radial talus erosion gullies cutting down the lower skirt
        gullies = (
            0.062 * (0.5 - torch.sin(r_ang * 23.0 + 0.8 + 0.025 * Y3).abs())
            + 0.034 * (0.5 - torch.sin(r_ang * 41.0 - 0.5).abs())
        ) * _smoothstep(86.0, 26.0, Y3)

        # Piecewise-stepped elevation radius multiplier (sharp horizontal benches!)
        yn = Y3.clamp(-10.0, 145.0)
        rad_prof = (
            1.42
            - 0.36 * _smoothstep(4.0, 48.0, yn)      # broad sweeping talus skirt
            - 0.14 * _smoothstep(50.0, 56.0, yn)     # crisp mid-cliff Kayenta step!
            - 0.05 * _smoothstep(74.0, 82.0, yn)     # recessed shale bench before upper Wingate headwall!
            + 0.04 * _smoothstep(94.0, 102.0, yn)    # proud Wingate caprock cornice overhang!
            - 0.06 * _smoothstep(126.0, 134.0, yn)   # stepped summit rim
        )

        # Main Cathedral Blocky Superellipse (p = 3.8 -> flat architectural walls & crisp corners!)
        rx_m, rz_m = 74.0, 52.0
        d_main = (((X3 / rx_m).abs() ** 3.8 + (Z3 / rz_m).abs() ** 3.8 + 1e-6) ** (1.0 / 3.8))
        # Subtle west-wing terrace bastion (`x ~ -58`) stepping slightly lower for classic Zion/Monument profile
        d_west = ((((X3 + 56.0) / 48.0).abs() ** 3.6 + ((Z3 + 10.0) / 38.0).abs() ** 3.6 + 1e-6) ** (1.0 / 3.6))

        cliff_flute_w = _smoothstep(38.0, 72.0, yn)
        r_eff = rad_prof + flutes * cliff_flute_w + gullies
        phi_main = (d_main - r_eff) * 58.0
        # Flat eroded caprock mesa top (`y = 134 m` main table, `114 m` west wing)
        y_top_main = 134.0 + 2.8 * torch.sin(X3 * 0.045) * torch.cos(Z3 * 0.055)
        phi_main = _smax(phi_main, Y3 - y_top_main, 1.4)

        phi_west = (d_west - (r_eff * 0.96)) * 46.0
        phi_west = _smax(phi_west, Y3 - 114.0, 1.4)

        phi = _smin(phi_main, phi_west, 2.2)

        # Horizontal sedimentary strata ledges wrapping cleanly around the entire 3D mesa!
        for y_bed_m, amp_m, w_m in [(62.0, 2.4, 2.0), (84.0, 3.2, 2.2), (108.0, 2.8, 2.0), (124.0, 2.0, 1.6)]:
            phi = phi + amp_m * torch.exp(-(((Y3 - y_bed_m) / w_m) ** 2))
        phi = phi + 1.15 * torch.tanh(torch.sin(Y3 * 0.42) * 2.6) * cliff_flute_w
        phi = phi + _tri_crag(X3, Y3, Z3, [(0.085, 2.2), (0.19, 0.95)], rng)

        # Clean flat base closing
        phi = _smax(phi, (y_lo + 2.0) - Y3, 1.2)

        dc = extract_dual_contour_mesh(
            phi, (x_lo, y_lo, z_lo), (sx, sy, sz),
            qef_reg=0.06, cell_clamp_margin=0.08, crease_deg=34.0, tile_m=32.0, device=dev,
        )

    mesh = dc.to_mesh_asset("CathedralMesa3D_QEF", material_index=material_index, colors=None)
    return mesh, dc.open_boundary_edges


def build_3d_sentinel_butte(
    *,
    material_index: int = 9,
    seed: int = 202,
    grid_res: tuple[int, int, int] = (112, 136, 104),
    device: str | torch.device | None = None,
) -> tuple[MeshAsset, int]:
    """Build the iconic 3D Twin-Pinnacle Monument-Valley Sentinel Butte via GPU QEF Dual Contouring!

    Matches the dramatic notched twin-chimney spire standing right beside Cathedral Mesa in `A3`!
    """
    dev = _dev(device)
    rng = np.random.default_rng(int(seed) + 977)
    nx, ny, nz = grid_res
    x_lo, x_hi = -66.0, 66.0
    y_lo, y_hi = -16.0, 134.0
    z_lo, z_hi = -62.0, 62.0
    sx = (x_hi - x_lo) / float(nx - 1)
    sy = (y_hi - y_lo) / float(ny - 1)
    sz = (z_hi - z_lo) / float(nz - 1)

    with torch.no_grad():
        xs = torch.linspace(x_lo, x_hi, nx, device=dev)
        ys = torch.linspace(y_lo, y_hi, ny, device=dev)
        zs = torch.linspace(z_lo, z_hi, nz, device=dev)
        Z3, Y3, X3 = torch.meshgrid(zs, ys, xs, indexing="ij")

        yn = Y3.clamp(-10.0, 132.0)
        r_ang = torch.atan2(Z3, X3)
        flutes = 0.08 * (0.5 - torch.sin(r_ang * 10.0 + 0.7).abs()) + 0.045 * (0.5 - torch.sin(r_ang * 18.0 - 0.9).abs())

        # Broad furrowed conical talus pedestal (`y = 0..64 m`) + stepped mid-cliff collar
        r_base = 1.48 - 0.56 * _smoothstep(4.0, 60.0, yn) - 0.14 * _smoothstep(62.0, 70.0, yn)
        d_ped = (((X3 / 36.0).abs() ** 3.2 + (Z3 / 32.0).abs() ** 3.2 + 1e-6) ** (1.0 / 3.2))
        phi_ped = _smax((d_ped - (r_base + flutes * 0.75)) * 32.0, Y3 - 78.0, 1.4)

        # Twin jagged rectangular sandstone chimney towers rising from the pedestal (`y = 66..126 m`)!
        # Left taller chimney tower (`x = -8.5`, top `124 m`) + Right twin pinnacle (`x = +10.5`, top `116 m`)
        # with an unmistakable crisp sky notch between them!
        d_tw1 = ((((X3 + 8.5) / 9.8).abs() ** 4.0 + ((Z3 + 1.5) / 10.5).abs() ** 4.0 + 1e-6) ** (1.0 / 4.0))
        phi_tw1 = _smax((d_tw1 - (1.02 + 0.06 * flutes)) * 12.0, Y3 - 124.0, 0.9)

        d_tw2 = ((((X3 - 10.5) / 8.8).abs() ** 4.0 + ((Z3 - 2.0) / 9.8).abs() ** 4.0 + 1e-6) ** (1.0 / 4.0))
        phi_tw2 = _smax((d_tw2 - (1.00 + 0.06 * flutes)) * 12.0, Y3 - 117.0, 0.9)

        # Connecting rock saddle (`y < 101 m`) so the twin pinnacles split cleanly at the top!
        d_sad = ((((X3 - 1.0) / 16.5).abs() ** 4.0 + (Z3 / 9.2).abs() ** 4.0 + 1e-6) ** (1.0 / 4.0))
        phi_sad = _smax((d_sad - 1.0) * 14.0, Y3 - 101.0, 1.0)

        phi = _smin(_smin(_smin(phi_ped, phi_tw1, 1.4), phi_tw2, 1.4), phi_sad, 1.2)

        # Crisp horizontal strata bands & angular cliff spalls
        for yb, amp, wm in [(58.0, 2.2, 1.8), (82.0, 2.6, 1.8), (104.0, 1.8, 1.5)]:
            phi = phi + amp * torch.exp(-(((Y3 - yb) / wm) ** 2))
        phi = phi + 0.90 * torch.tanh(torch.sin(Y3 * 0.48) * 2.5) * _smoothstep(45.0, 75.0, yn)
        phi = phi + _tri_crag(X3, Y3, Z3, [(0.11, 1.6), (0.24, 0.72)], rng)
        phi = _smax(phi, (y_lo + 2.0) - Y3, 1.0)

        dc = extract_dual_contour_mesh(
            phi, (x_lo, y_lo, z_lo), (sx, sy, sz),
            qef_reg=0.055, cell_clamp_margin=0.08, crease_deg=32.0, tile_m=28.0, device=dev,
        )

    mesh = dc.to_mesh_asset("SentinelButte3D_QEF", material_index=material_index, colors=None)
    return mesh, dc.open_boundary_edges
