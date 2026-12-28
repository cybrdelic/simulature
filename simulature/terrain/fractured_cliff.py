"""Pillar 3: True 3D Multi-Lithology Volumetric Tectonic-Joint Fractured Cliff & Block Detachment Engine.

Transcends 2.5D heightfields by constructing a 100% closed, watertight 3D rock massif SDF
`phi(x, y, z)` (`0` open boundary edges) from crisp piecewise-planar geological structures
(ZERO sinusoidal blobs, ZERO melted Swiss-cheese holes!):

  1. **`granite` (Sierra Granodiorite Batholith):**
     Interlocking planar conjugate-joint granite bastions (exact half-space polyhedral cliff blocks
     unioned with crisp dihedral bevels) + stepped exfoliation overhangs + angular corner detachment scars.
  2. **`sandstone` (Stratified Canyon Caprock):**
     Crisp flat-topped, vertical-walled sedimentary strata benches alternating resistant caprock shelves
     with recessed horizontal shale/mudstone undercut alcoves + sharp orthogonal vertical unloading joints.
  3. **`basalt` (Columnar Cooling Escarpment):**
     Exact 3D extruded polygonal 5/6/7-sided Voronoi basalt cooling columns (`0.85-1.35 m` wide) with
     crisp planar prism walls, stepped horizontal cross-joint tiers, and recessed undercut colonnade.

Physically detects unstable overhanging & joint-bounded edge blocks along the cliff brows, **carves
each detached polyhedron's exact convex socket off the cliff face** (`phi_final = max(phi_raw, -phi_blk)`),
and tags `fresh_scar_wt` so newly exposed interior mineral faces contrast visibly against weathered rock!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from simulature.terrain.ground_contact import (
    _smax,
    _smin,
    _taubin_smooth_watertight,
    count_open_boundary_edges,
)
from simulature.terrain.volumetric_strata import extract_surface_nets_mesh


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return (v / np.maximum(n, 1e-8)).astype(np.float32)


@dataclass
class DetachedBlockSpec:
    """Exact 3D polyhedral rock block physically carved off a cliff ledge/brow socket."""

    block_id: int
    center_xyz: np.ndarray        # (3,) world initial detachment center [m]
    outward_normal: np.ndarray    # (3,) cliff face outward push normal
    planes_n: np.ndarray          # (P, 3) outward half-space plane normals in local space
    planes_d: np.ndarray          # (P,) half-space plane offsets in local space [m]
    approx_radius_m: float        # characteristic equivalent radius [m]
    lithology: str
    release_wave: int             # 0=early talus builder, 1=mid rockfall, 2=recent fresh scar!


@dataclass
class WatertightFracturedCliff:
    """Closed 3D multi-lithology fractured cliff massif with carved detachment scars & exact 3D SDF."""

    lithology: str
    seed: int
    extent_m: float
    cliff_z0: float
    cliff_height_m: float
    sdf_grid: np.ndarray = field(repr=False)
    grid_origin: np.ndarray = field(repr=False)
    grid_spacing: np.ndarray = field(repr=False)
    valley_H: np.ndarray = field(repr=False)
    valley_dx: float
    watertight_pos: np.ndarray = field(repr=False)
    watertight_idx: np.ndarray = field(repr=False)
    pos: np.ndarray = field(repr=False)
    nrm: np.ndarray = field(repr=False)
    uv: np.ndarray = field(repr=False)
    idx: np.ndarray = field(repr=False)
    render_to_wt: np.ndarray = field(repr=False)
    fresh_scar_wt: np.ndarray = field(repr=False)
    strata_band_wt: np.ndarray = field(repr=False)
    detached_blocks: list[DetachedBlockSpec] = field(default_factory=list, repr=False)
    open_boundary_edges: int = 0
    overhang_area_frac: float = 0.0
    signed_volume_m3: float = 0.0

    def eval_sdf(self, pts_world: np.ndarray) -> np.ndarray:
        """Fast vectorized trilinear lookup into the solved 3D cliff SDF (`< 0` inside solid cliff rock)."""
        p = np.asarray(pts_world, dtype=np.float32)
        orig_shape = p.shape[:-1]
        pf = p.reshape(-1, 3)
        nz, ny, nx = self.sdf_grid.shape
        fx = (pf[:, 0] - self.grid_origin[0]) / self.grid_spacing[0]
        fy = (pf[:, 1] - self.grid_origin[1]) / self.grid_spacing[1]
        fz = (pf[:, 2] - self.grid_origin[2]) / self.grid_spacing[2]
        gx_c = np.clip(fx, 0.0, nx - 1.001)
        gy_c = np.clip(fy, 0.0, ny - 1.001)
        gz_c = np.clip(fz, 0.0, nz - 1.001)
        dx_out = np.maximum(0.0, np.maximum(-fx, fx - (nx - 1))) * self.grid_spacing[0]
        dy_out = np.maximum(0.0, np.maximum(-fy, fy - (ny - 1))) * self.grid_spacing[1]
        dz_out = np.maximum(0.0, np.maximum(-fz, fz - (nz - 1))) * self.grid_spacing[2]
        out_dist = np.sqrt(dx_out * dx_out + dy_out * dy_out + dz_out * dz_out)

        ix = np.floor(gx_c).astype(np.int32)
        iy = np.floor(gy_c).astype(np.int32)
        iz = np.floor(gz_c).astype(np.int32)
        tx = gx_c - ix
        ty = gy_c - iy
        tz = gz_c - iz

        G = self.sdf_grid
        c000 = G[iz, iy, ix];     c001 = G[iz, iy, ix + 1]
        c010 = G[iz, iy + 1, ix]; c011 = G[iz, iy + 1, ix + 1]
        c100 = G[iz + 1, iy, ix]; c101 = G[iz + 1, iy, ix + 1]
        c110 = G[iz + 1, iy + 1, ix]; c111 = G[iz + 1, iy + 1, ix + 1]
        c00 = c000 * (1.0 - tx) + c001 * tx
        c01 = c010 * (1.0 - tx) + c011 * tx
        c10 = c100 * (1.0 - tx) + c101 * tx
        c11 = c110 * (1.0 - tx) + c111 * tx
        c0 = c00 * (1.0 - ty) + c01 * ty
        c1 = c10 * (1.0 - ty) + c11 * ty
        val = c0 * (1.0 - tz) + c1 * tz
        val = np.where(out_dist > 0.0, np.maximum(val, 0.0) + out_dist, val).astype(np.float32)
        return val.reshape(orig_shape)

    def eval_sdf_and_grad(self, pts_world: np.ndarray, eps: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(pts_world, dtype=np.float32).reshape(-1, 3)
        f0 = self.eval_sdf(p)
        ex = np.array([eps, 0.0, 0.0], np.float32)
        ey = np.array([0.0, eps, 0.0], np.float32)
        ez = np.array([0.0, 0.0, eps], np.float32)
        gx = (self.eval_sdf(p + ex) - self.eval_sdf(p - ex)) / (2.0 * eps)
        gy = (self.eval_sdf(p + ey) - self.eval_sdf(p - ey)) / (2.0 * eps)
        gz = (self.eval_sdf(p + ez) - self.eval_sdf(p - ez)) / (2.0 * eps)
        n = _unit(np.stack([gx, gy, gz], axis=-1))
        return f0, n

    def sample_valley_height_and_grad(self, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        H = self.valley_H
        gn = H.shape[0]
        half = 0.5 * self.extent_m
        inv_dx = (gn - 1) / self.extent_m
        fx = np.clip((np.asarray(x, np.float32) + half) * inv_dx, 0.0, gn - 1.001)
        fz = np.clip((np.asarray(z, np.float32) + half) * inv_dx, 0.0, gn - 1.001)
        ix = np.floor(fx).astype(np.int32)
        iz = np.floor(fz).astype(np.int32)
        tx = fx - ix
        tz = fz - iz
        h00 = H[iz, ix]; h01 = H[iz, ix + 1]
        h10 = H[iz + 1, ix]; h11 = H[iz + 1, ix + 1]
        h = (h00 * (1.0 - tx) + h01 * tx) * (1.0 - tz) + (h10 * (1.0 - tx) + h11 * tx) * tz
        gx = ((h01 - h00) * (1.0 - tz) + (h11 - h10) * tz) * inv_dx
        gz = ((h10 - h00) * (1.0 - tx) + (h11 - h01) * tx) * inv_dx
        return h.astype(np.float32), gx.astype(np.float32), gz.astype(np.float32)


def _generate_lithology_block_planes(
    lithology: str,
    radius_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate lithology-faithful convex half-space cleavage planes for one detachable cliff block."""
    lith = lithology.lower()
    planes_n: list[np.ndarray] = []
    planes_d: list[float] = []

    if lith == "sandstone":
        # Authentic flat-bedded angular sandstone slabs (orthogonal bedding + joint cleavage, NEVER hexagonal drums!)
        rx = radius_m * float(rng.uniform(1.15, 1.55))
        ry = radius_m * float(rng.uniform(0.32, 0.54))
        rz = radius_m * float(rng.uniform(0.85, 1.28))
        for nb, r_ax, jit in [
            ([0, 1, 0], ry, 0.04), ([0, -1, 0], ry, 0.04),
            ([1, 0, 0], rx, 0.12), ([-1, 0, 0], rx, 0.12),
            ([0, 0, 1], rz, 0.12), ([0, 0, -1], rz, 0.12),
        ]:
            nj = _unit(np.asarray(nb, np.float32) + rng.normal(0.0, jit, 3).astype(np.float32))
            planes_n.append(nj)
            planes_d.append(r_ax * float(rng.uniform(0.86, 1.04)))
        # Only 3-4 irregular corner-chip fracture planes (keeps slabs blocky/angular instead of regular hexagons!)
        for _ in range(4):
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            el = math.radians(float(rng.uniform(-24.0, 26.0)))
            nj = _unit(np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)], np.float32))
            rs = math.sqrt((nj[0] * rx) ** 2 + (nj[1] * ry) ** 2 + (nj[2] * rz) ** 2)
            planes_n.append(nj)
            planes_d.append(rs * float(rng.uniform(0.84, 0.99)))
    elif lith == "basalt":
        n_sides = int(rng.choice([5, 6, 6, 7]))
        r_col = radius_m * float(rng.uniform(0.68, 0.92))
        h_col = radius_m * float(rng.uniform(0.92, 1.50))
        az0 = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(n_sides):
            az = az0 + k * (2.0 * math.pi / float(n_sides)) + float(rng.uniform(-0.08, 0.08))
            nj = _unit(np.array([math.cos(az), float(rng.uniform(-0.06, 0.06)), math.sin(az)], np.float32))
            planes_n.append(nj)
            planes_d.append(r_col * float(rng.uniform(0.88, 1.06)))
        for sy in (1.0, -1.0):
            nj = _unit(np.array([float(rng.uniform(-0.18, 0.18)), sy, float(rng.uniform(-0.18, 0.18))], np.float32))
            planes_n.append(nj)
            planes_d.append(h_col * float(rng.uniform(0.76, 1.02)))
        for _ in range(3):
            az = float(rng.uniform(0.0, 2.0 * math.pi))
            el = math.radians(float(rng.choice([-46.0, 46.0]) + rng.uniform(-10.0, 10.0)))
            nj = _unit(np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)], np.float32))
            rs = math.sqrt((nj[0] * r_col) ** 2 + (nj[1] * h_col) ** 2 + (nj[2] * r_col) ** 2)
            planes_n.append(nj)
            planes_d.append(rs * float(rng.uniform(0.84, 0.96)))
    else:
        rx = radius_m * float(rng.uniform(0.88, 1.24))
        ry = radius_m * float(rng.uniform(0.70, 1.04))
        rz = radius_m * float(rng.uniform(0.84, 1.18))
        for nb, r_ax in [
            ([1, 0, 0], rx), ([-1, 0, 0], rx),
            ([0, 1, 0], ry), ([0, -1, 0], ry),
            ([0, 0, 1], rz), ([0, 0, -1], rz),
        ]:
            nj = _unit(np.asarray(nb, np.float32) + rng.normal(0.0, 0.24, 3).astype(np.float32))
            planes_n.append(nj)
            planes_d.append(r_ax * float(rng.uniform(0.74, 0.96)))
        for k in range(9):
            az = k * (2.0 * math.pi / 9.0) + float(rng.uniform(-0.34, 0.34))
            el = math.radians(float(rng.uniform(-46.0, 54.0)))
            nj = _unit(np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)], np.float32))
            rs = math.sqrt((nj[0] * rx) ** 2 + (nj[1] * ry) ** 2 + (nj[2] * rz) ** 2)
            planes_n.append(nj)
            planes_d.append(rs * float(rng.uniform(0.72, 0.94)))

    yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    tx = math.radians(float(rng.uniform(-12.0, 12.0))) if lith != "sandstone" else math.radians(float(rng.uniform(-3.0, 3.0)))
    tz = math.radians(float(rng.uniform(-12.0, 12.0))) if lith != "sandstone" else math.radians(float(rng.uniform(-3.0, 3.0)))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(tx), math.sin(tx)
    cz, sz = math.cos(tz), math.sin(tz)
    R = (
        np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]], np.float32)
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
        @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    )
    pn = (np.asarray(planes_n, dtype=np.float32) @ R.T).astype(np.float32)
    pd = np.asarray(planes_d, dtype=np.float32)
    return pn, pd


def _eval_convex_poly_sdf(pts: np.ndarray, center: np.ndarray, planes_n: np.ndarray, planes_d: np.ndarray, bevel: float = 0.03) -> np.ndarray:
    rel = pts - center[None, :]
    dots = rel @ planes_n.T - planes_d[None, :]
    phi = dots[:, 0].copy()
    for k in range(1, dots.shape[1]):
        phi = _smax(phi, dots[:, k], bevel)
    return phi.astype(np.float32)


def _eval_box_prism_sdf(
    X3: np.ndarray, Y3: np.ndarray, Z3: np.ndarray,
    cx: float, cy: float, cz: float,
    hx: float, hy: float, hz: float,
    yaw_rad: float = 0.0, pitch_rad: float = 0.0, bevel: float = 0.08,
) -> np.ndarray:
    """Crisp oriented geological bastion / rock block SDF (`< 0` inside solid rock)."""
    dx = X3 - cx
    dy = Y3 - cy
    dz = Z3 - cz
    cyw, syw = math.cos(yaw_rad), math.sin(yaw_rad)
    rx = dx * cyw + dz * syw
    rz = -dx * syw + dz * cyw
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    ry = dy * cp - rz * sp
    rz2 = dy * sp + rz * cp
    qx = np.abs(rx) - hx
    qy = np.abs(ry) - hy
    qz = np.abs(rz2) - hz
    return _smax(_smax(qx, qy, bevel), qz, bevel).astype(np.float32)


def build_watertight_fractured_cliff(
    *,
    lithology: str = "granite",
    extent_m: float = 34.0,
    valley_grid_n: int = 128,
    cliff_height_m: float = 10.5,
    cliff_z0: float = -4.2,
    n_detached_blocks: int = 24,
    voxel_m: float = 0.16,
    seed: int = 701,
) -> WatertightFracturedCliff:
    """Build a crisp 100% watertight 3D multi-lithology fractured cliff escarpment + angular carved scars!

    Constructed from true planar conjugate-joint rock bastions (granite), sharp stepped sedimentary strata
    & horizontal shale alcove undercuts (sandstone), or exact extruded 3D Voronoi polygonal columns (basalt).
    ZERO melted Swiss-cheese holes and ZERO blobby sine-wave walls!
    """
    lith = lithology.lower()
    rng = np.random.default_rng(int(seed))
    half = 0.5 * float(extent_m)

    # 1. Undulating valley floor heightfield gently sloping away from the cliff toward +Z
    gn = int(valley_grid_n)
    ax = np.linspace(-half, half, gn, dtype=np.float32)
    gz, gx = np.meshgrid(ax, ax, indexing="ij")
    ph_v = rng.uniform(0.0, 2.0 * math.pi, 6).astype(np.float32)
    slope_z = float(rng.uniform(0.20, 0.25))
    H_val = (
        -slope_z * (gz - cliff_z0)
        + 0.58 * np.sin(gx * 0.20 + ph_v[0]) * np.cos(gz * 0.15 + ph_v[1])
        + 0.28 * np.cos(gx * 0.42 - gz * 0.29 + ph_v[2])
        + 0.12 * np.sin(gx * 0.85 + gz * 0.68 + ph_v[3])
    ).astype(np.float32)
    under_cliff = np.clip((cliff_z0 + 1.4 - gz) / 3.8, 0.0, 1.0)
    H_val += (0.48 * under_cliff * under_cliff).astype(np.float32)
    H_val -= float(H_val[gn // 2, gn // 2]) - 1.0

    # 2. Wide 3D Cliff Escarpment Grid spanning almost the full valley width (`+-half*0.98`) so cliff reads as a
    #    continuous geological escarpment (never an isolated small lump on a bare dune!)
    x_lo, x_hi = -half * 0.98, half * 0.98
    z_lo, z_hi = -half * 0.94, cliff_z0 + 4.4
    y_lo = float(H_val.min()) - 2.2
    y_hi = float(H_val.max()) + float(cliff_height_m) + 2.6

    nx = int(np.clip(round((x_hi - x_lo) / voxel_m) + 1, 90, 196))
    ny = int(np.clip(round((y_hi - y_lo) / voxel_m) + 1, 56, 118))
    nz = int(np.clip(round((z_hi - z_lo) / voxel_m) + 1, 64, 128))
    sx = (x_hi - x_lo) / float(nx - 1)
    sy = (y_hi - y_lo) / float(ny - 1)
    sz = (z_hi - z_lo) / float(nz - 1)

    xs = np.linspace(x_lo, x_hi, nx, dtype=np.float32)
    ys = np.linspace(y_lo, y_hi, ny, dtype=np.float32)
    zs = np.linspace(z_lo, z_hi, nz, dtype=np.float32)
    Z3, Y3, X3 = np.meshgrid(zs, ys, xs, indexing="ij")

    ph_c = rng.uniform(0.0, 2.0 * math.pi, 10).astype(np.float32)
    strata_field = np.zeros_like(X3, dtype=np.float32)

    # 3. Crisp Piecewise-Planar Lithology-Specific 3D Cliff Architecture!
    if lith == "sandstone":
        # TRUE STRATIFIED CANYON CAPROCK: sharp flat-bedded horizontal rock tiers with crisp vertical faces,
        # alternating hard overhanging sandstone benches & deeply recessed flat-roofed shale undercuts!
        bed_dip = 0.055 * X3 + 0.03 * Z3
        y_bed = Y3 + bed_dip
        # 6 discrete horizontal sedimentary rock strata (`y_lo..y_top`) with sharp rectangular step profiles!
        layer_edges = np.array([-4.0, 1.4, 2.9, 4.6, 6.5, 8.2, 12.5], dtype=np.float32)
        # Alternating overhanging resistant caprock (+) vs recessed soft mudstone alcove (-)
        layer_protrude = np.array([0.85, -1.35, 1.25, -1.65, 1.55, 0.70], dtype=np.float32)
        layer_tone = np.array([-0.4, -0.85, 0.75, -0.70, 0.90, 0.35], dtype=np.float32)

        # Evaluate sharp piecewise-stepped strata profile via steep smoothstep transitions (18 cm crisp bed seams!)
        dz_beds = np.full_like(Y3, layer_protrude[0])
        st_beds = np.full_like(Y3, layer_tone[0])
        for li in range(len(layer_protrude) - 1):
            y_cut = float(layer_edges[li + 1]) + float(rng.uniform(-0.22, 0.22))
            t_b = np.clip((y_bed - (y_cut - 0.16)) / 0.32, 0.0, 1.0)
            w_b = t_b * t_b * (3.0 - 2.0 * t_b)
            dz_beds = dz_beds * (1.0 - w_b) + float(layer_protrude[li + 1]) * w_b
            st_beds = st_beds * (1.0 - w_b) + float(layer_tone[li + 1]) * w_b
        strata_field = st_beds

        # Sweeping natural Moab/Zion canyon bays & angular joint-bounded sandstone buttresses
        z_plan = (
            cliff_z0
            + 2.15 * np.sin(X3 * 0.18 + ph_c[0])
            + 1.15 * np.cos(X3 * 0.42 - ph_c[1])
            + 0.55 * np.tanh(np.sin(X3 * 0.78 + ph_c[2]) * 2.4)
        ).astype(np.float32)
        # Sharp orthogonal vertical unloading joints (`11` uneven-spaced planar canyon clefts!)
        j_cut = np.zeros_like(X3, dtype=np.float32)
        for jk in range(11):
            jx = float(rng.uniform(x_lo + 3.0, x_hi - 3.0))
            ang_j = math.radians(float(rng.uniform(-14.0, 14.0)))
            dj = np.abs((X3 - jx) * math.cos(ang_j) + (Z3 - cliff_z0) * math.sin(ang_j) + 0.14 * np.sin(Y3 * 0.55 + jk))
            jw = float(rng.uniform(0.16, 0.30))
            j_cut += (float(rng.uniform(0.45, 0.88)) * np.clip(1.0 - dj / jw, 0.0, 1.0) ** 2).astype(np.float32)

        # Crisp fractured bedding ledges + angular spall steps (breaks smooth pancake-dough look!)
        fine_step = (
            0.14 * np.tanh(np.sin(y_bed * 5.2 + ph_c[0]) * 2.4)
            + 0.12 * np.sin(X3 * 1.35 + Y3 * 1.1 + ph_c[1]) * np.cos(Z3 * 1.4 - X3 * 0.9)
        )
        y_top = (
            float(cliff_height_m)
            + 1.65 * np.tanh(np.sin(X3 * 0.21 + ph_c[2]) * 2.2)
            + 0.85 * np.cos(X3 * 0.46 + ph_c[3])
        ).astype(np.float32)
        d_front = Z3 - (z_plan + dz_beds - j_cut + fine_step)
        d_top = Y3 - y_top
        phi_raw = _smax(d_front, d_top, 0.06)

    elif lith == "basalt":
        # TRUE 3D STEPPED ORGAN-PIPE BASALT COLONNADE (Devils Postpile / Svartifoss / Giant's Causeway)!
        # Continuous 3D union of staggered 5/6/7-sided Voronoi cooling prism columns + fractured entablature brow.
        # ZERO rectangular bunker doorways AND ZERO discontinuous `np.where` SDF jumps that flip vertex normals!
        gx_c = np.linspace(x_lo + 0.4, x_hi - 0.4, 22)
        gz_c = np.linspace(z_lo + 0.6, cliff_z0 + 3.0, 8)
        CZZ, CXX = np.meshgrid(gz_c, gx_c, indexing="ij")
        CXX = CXX + (np.arange(len(gz_c))[:, None] % 2) * 0.78
        col_x = (CXX.ravel() + rng.uniform(-0.34, 0.34, CXX.size)).astype(np.float32)
        col_z = (CZZ.ravel() + rng.uniform(-0.32, 0.32, CZZ.size)).astype(np.float32)
        n_cols = len(col_x)

        z_line = cliff_z0 + 1.55 * np.sin(col_x * 0.20 + ph_c[0]) + 0.85 * np.cos(col_x * 0.46 - ph_c[1])
        dist_front = z_line - col_z  # positive behind cliff face, negative protruding forward
        # Natural stepped organ-pipe terraces: front-most columns step DOWN organically toward the talus!
        col_active = dist_front > -1.85
        # Smooth multi-column cluster heights (no isolated single missing column creating a doorway!)
        cluster_wave = 1.65 * np.sin(col_x * 0.38 + ph_c[2]) + 0.95 * np.cos(col_x * 0.82 - ph_c[3])
        # Front tier steps down cleanly (2.4..6.5m), mid tier (6.0..9.2m), rear tier full cliff height!
        tier_drop = np.clip((1.65 - dist_front) / 3.4, 0.0, 1.0)
        col_h = (
            float(cliff_height_m)
            - tier_drop * (5.2 + 1.4 * np.sin(col_x * 0.55 + ph_c[4]))
            + cluster_wave * 0.55
            + rng.uniform(-0.85, 0.85, n_cols)
        ).astype(np.float32)
        col_h = np.where(col_active, np.clip(col_h, 1.6, float(cliff_height_m) + 1.2), -20.0).astype(np.float32)
        col_tint = rng.uniform(-1.0, 1.0, n_cols).astype(np.float32)

        # Compute exact 2D Voronoi membership & exact continuous distance to nearest polygonal wall!
        XZ_z = zs[:, None, None]
        XZ_x = xs[None, :, None]
        d2 = (XZ_x - col_x[None, None, :]) ** 2 + (XZ_z - col_z[None, None, :]) ** 2
        idx2 = np.argpartition(d2, 2, axis=-1)
        i1 = idx2[:, :, 0]
        i2 = idx2[:, :, 1]
        p1x, p1z = col_x[i1], col_z[i1]
        p2x, p2z = col_x[i2], col_z[i2]
        mid_x, mid_z = 0.5 * (p1x + p2x), 0.5 * (p1z + p2z)
        nx_b = p2x - p1x; nz_b = p2z - p1z
        nlen_b = np.sqrt(nx_b * nx_b + nz_b * nz_b + 1e-8)
        wall_dist = ((mid_x - xs[None, :]) * nx_b + (mid_z - zs[:, None]) * nz_b) / nlen_b  # (nz, nx)

        c_act_xz = col_active[i1]
        c_h_xz = col_h[i1]
        c_tint_xz = col_tint[i1]
        strata_field = np.broadcast_to(c_tint_xz[:, None, :], (nz, ny, nx)).copy()

        # Continuous distance outside active colonnade (strictly continuous C0 SDF across active boundary!)
        d2_act = np.where(col_active[None, None, :], d2, 1e9)
        d_out_act = np.sqrt(np.min(d2_act, axis=-1) + 1e-6) - 0.72
        wall_3 = np.broadcast_to(wall_dist[:, None, :], (nz, ny, nx))
        ch_3 = np.broadcast_to(c_h_xz[:, None, :], (nz, ny, nx))
        act_3 = np.broadcast_to(c_act_xz[:, None, :], (nz, ny, nx))
        d_out_3 = np.broadcast_to(d_out_act[:, None, :], (nz, ny, nx))

        # Subtle crisp 4.5 cm vertical cooling-joint grooves + horizontal cross-joint fracture notches
        gap_joint = 0.045
        cross_j = 0.065 * np.exp(-((np.mod(Y3 + 0.55 * strata_field, 1.75) - 0.88) / 0.11) ** 2)
        in_col_sdf = _smax(Y3 - ch_3, -(wall_3 - gap_joint - cross_j), 0.04)
        # Continuous signed distance outside active colonnade using exact distance to nearest active column cell
        col_sdf = np.where(act_3, in_col_sdf, np.maximum(d_out_3, 0.04)).astype(np.float32)

        # Natural Svartifoss-style undercut hanging basalt colonnade overhang along upper entablature:
        # Columns above `y = 5.8 m` overhang cleanly forward OVER stepped lower columns,
        # while the backing cliff core stays BEHIND the colonnade (NEVER protruding as a flat grey lintel wall!).
        z_line_3d = (cliff_z0 + 1.55 * np.sin(X3 * 0.20 + ph_c[0]) + 0.85 * np.cos(X3 * 0.46 - ph_c[1])).astype(np.float32)
        z_back_core = z_line_3d - 1.55
        core_sdf = _smax(Z3 - z_back_core, Y3 - (float(cliff_height_m) + 0.4), 0.12)

        # Upper overhanging fractured basalt caprock brow (`y > 5.8 m`) cantilevers cleanly above stepped lower columns
        entab_z = z_line_3d + 0.55 + 0.52 * np.sin(X3 * 0.48 + ph_c[5]) - 0.16 * np.abs(np.sin(X3 * 1.45 + ph_c[6]))
        entab_bot = 5.8 + 0.75 * np.sin(X3 * 0.34 + ph_c[7])
        entab_sdf = _smax(_smax(Z3 - entab_z, Y3 - (float(cliff_height_m) + 0.25), 0.08), entab_bot - Y3, 0.08)
        # Carve vertical cooling-joint grooves into the entablature too so it blends seamlessly with the columns!
        entab_sdf = (entab_sdf + 0.18 * np.clip(1.0 - wall_3 / 0.20, 0.0, 1.0) ** 2).astype(np.float32)

        phi_raw = _smin(_smin(col_sdf, core_sdf, 0.08), entab_sdf, 0.09)
        # Trim any lone toothpick spires above `cliff_height_m + 0.4` cleanly
        phi_raw = _smax(phi_raw, Y3 - (float(cliff_height_m) + 0.45 + 0.55 * np.sin(X3 * 0.22 + ph_c[2])), 0.10)
        # Subtle organic basalt roughness (prevents flat smooth voxel bands)
        crag_b = (0.06 * np.sin(X3 * 2.1 + Y3 * 1.7 + ph_c[3]) * np.cos(Z3 * 1.9 - Y3 * 1.5 + ph_c[4])).astype(np.float32)
        phi_raw = (phi_raw + crag_b * np.exp(-np.abs(phi_raw) * 1.4)).astype(np.float32)

    else:
        # TRUE SIERRA GRANODIORITE BATHOLITH: Union of 26 angled conjugate-joint granite wedges & buttresses
        # (varied yaw ±46 deg, dip ±22 deg -> authentic Yosemite dihedral facets, ZERO rectangular bunker cubby-holes!)
        z_base_g = cliff_z0 - 0.6 + 1.8 * np.sin(X3 * 0.18 + ph_c[0]) + 0.9 * np.cos(X3 * 0.41 - ph_c[1])
        # Natural overhanging exfoliation brow (`y > 4.0 m` leans forward over lower recessed apron!)
        brow_lean = 1.55 * np.clip((Y3 - 3.8) / 3.6, 0.0, 1.0) - 0.50 * np.exp(-((Y3 - 1.8) / 1.3) ** 2)
        y_top_g = float(cliff_height_m) + 1.2 * np.cos(X3 * 0.16 + ph_c[2])
        phi_raw = _smax(Z3 - (z_base_g + brow_lean), Y3 - y_top_g, 0.14)

        # Union 26 overlapping angled granite buttresses (staggered vertically & rotated diagonally to eliminate square niches!)
        for bi in range(26):
            bx = float(np.linspace(x_lo + 1.8, x_hi - 1.8, 26)[bi] + rng.uniform(-0.7, 0.7))
            tier_hi = (bi % 2 == 1)
            by = float(rng.uniform(4.2, cliff_height_m - 1.2) if tier_hi else rng.uniform(0.6, 5.2))
            zb_loc = cliff_z0 - 0.6 + 1.8 * math.sin(bx * 0.18 + float(ph_c[0])) + 0.9 * math.cos(bx * 0.41 - float(ph_c[1]))
            bz = zb_loc + (float(rng.uniform(0.35, 1.45)) if tier_hi else float(rng.uniform(-0.20, 1.05)))
            hx = float(rng.uniform(1.65, 3.15))
            hy = float(rng.uniform(2.10, 4.10))
            hz = float(rng.uniform(1.65, 2.95))
            yaw_b = math.radians(float(rng.uniform(-46.0, 46.0)))
            pitch_b = math.radians(float(rng.uniform(-22.0, 18.0)))
            b_sdf = _eval_box_prism_sdf(X3, Y3, Z3, bx, by, bz, hx, hy, hz, yaw_b, pitch_b, bevel=0.12)
            in_b = b_sdf < phi_raw + 0.15
            strata_field = np.where(in_b, float(rng.uniform(-0.85, 0.85)), strata_field).astype(np.float32)
            phi_raw = _smin(phi_raw, b_sdf, 0.12)

        # Slice 8 crisp planar conjugate tectonic joint clefts cleanly across the granite headwall!
        for jk in range(8):
            jx = float(rng.uniform(x_lo + 4.0, x_hi - 4.0))
            dip = math.radians(float(rng.choice([-26.0, 24.0]) + rng.uniform(-10.0, 10.0)))
            n_j = _unit(np.array([math.cos(dip), math.sin(dip), float(rng.uniform(-0.25, 0.25))], np.float32))
            d_pl = np.abs((X3 - jx) * n_j[0] + (Y3 - 5.0) * n_j[1] + (Z3 - cliff_z0) * n_j[2])
            near_f = np.exp(-np.maximum(0.0, -phi_raw) / 1.4)
            phi_raw = (phi_raw + 0.32 * np.clip(1.0 - d_pl / 0.22, 0.0, 1.0) ** 2 * near_f).astype(np.float32)

        # Subtle natural 3D crystalline granite crag micro-roughness (10-14 cm, NEVER blobby!)
        crag_g = (0.12 * np.sin(X3 * 1.9 + Y3 * 1.6 + ph_c[3]) * np.cos(Z3 * 1.8 - Y3 * 1.4 + ph_c[4])).astype(np.float32)
        phi_raw = (phi_raw + crag_g * np.exp(-np.abs(phi_raw) * 1.2)).astype(np.float32)

    # Close massif cleanly on back, sides, and deep bedrock floor so it is 100% watertight (`open_edges == 0`)!
    phi_raw = _smax(phi_raw, (z_lo + 1.0) - Z3, 0.20)
    phi_raw = _smax(phi_raw, np.abs(X3) - (x_hi - 0.9), 0.20)
    phi_raw = _smax(phi_raw, (y_lo + 0.8) - Y3, 0.20)

    # 4. Crisp Shallow Angular Block Detachment along Protruding Cliff Brows & Edges!
    #    Blocks detach cleanly OFF protruding ledges/corners (`p_blk = p_surf + 0.10 * n_out` -> shallow angular
    #    stepped notch scars, NEVER deep dark circular cave-eye sockets inside a wall!)
    gy_f, gx_f = np.gradient(phi_raw, sy, sx, axis=(1, 2))
    gz_f = np.gradient(phi_raw, sz, axis=0)
    gn_len = np.sqrt(gx_f * gx_f + gy_f * gy_f + gz_f * gz_f + 1e-8)
    ny_f = gy_f / gn_len
    nz_f = gz_f / gn_len

    cand_mask = (
        (np.abs(phi_raw) < 0.26)
        & (nz_f > 0.36)
        & (ny_f < 0.42)
        & (Y3 > 2.6)
        & (Y3 < cliff_height_m - 0.5)
        & (np.abs(X3) < half * 0.62)
    )
    cand_ijk = np.argwhere(cand_mask)
    if len(cand_ijk) == 0:
        cand_ijk = np.argwhere((np.abs(phi_raw) < 0.45) & (nz_f > 0.22) & (Y3 > 2.0) & (np.abs(X3) < half * 0.65))

    c_iz, c_iy, c_ix = cand_ijk[:, 0], cand_ijk[:, 1], cand_ijk[:, 2]
    # Prefer protruding forward ledges (`Z3` high) and steep/overhanging brows (`ny_f < 0`)!
    instab_score = (0.45 - ny_f[c_iz, c_iy, c_ix]) * 1.8 + 0.45 * zs[c_iz] + 0.14 * ys[c_iy] + rng.uniform(0.0, 0.8, len(cand_ijk))
    order_c = np.argsort(instab_score)[::-1]

    detached_blocks: list[DetachedBlockSpec] = []
    phi_carved = phi_raw.copy()
    scar_grid = np.zeros_like(phi_raw, dtype=np.float32)

    for idx_ord in order_c:
        if len(detached_blocks) >= int(n_detached_blocks):
            break
        iz_c, iy_c, ix_c = int(c_iz[idx_ord]), int(c_iy[idx_ord]), int(c_ix[idx_ord])
        p_surf = np.array([xs[ix_c], ys[iy_c], zs[iz_c]], dtype=np.float32)
        n_out = _unit(np.array([gx_f[iz_c, iy_c, ix_c], gy_f[iz_c, iy_c, ix_c], gz_f[iz_c, iy_c, ix_c]], np.float32))
        rad_b = float(rng.uniform(0.52, 1.18))
        # Position block protruding slightly outward so carving creates a crisp STEPPED SHELF SCAR (not a deep round hole!)
        p_blk = p_surf + n_out * (rad_b * 0.14)
        if any(float(np.linalg.norm(p_blk - b.center_xyz)) < (rad_b + b.approx_radius_m) * 0.85 for b in detached_blocks):
            continue

        pn_b, pd_b = _generate_lithology_block_planes(lith, rad_b, rng)
        wave = 0 if len(detached_blocks) < int(n_detached_blocks * 0.45) else (1 if len(detached_blocks) < int(n_detached_blocks * 0.78) else 2)
        blk = DetachedBlockSpec(
            block_id=len(detached_blocks),
            center_xyz=p_blk.astype(np.float32),
            outward_normal=n_out,
            planes_n=pn_b,
            planes_d=pd_b,
            approx_radius_m=rad_b,
            lithology=lith,
            release_wave=wave,
        )
        detached_blocks.append(blk)

        # Physically carve OPEN STEPPED DIHEDRAL DETACHMENT SCARS (NEVER closed square cubbies or thin loops!):
        # Carve recent rockfall waves (`wave >= 1`) plus a few early-wave blocks so fresh mineral scars (`fresh_w=1.0`)
        # match the youngest boulders while keeping the cliff clean (zero Swiss-cheese wall!).
        do_carve = (wave >= 1) or (len(detached_blocks) <= (3 if lith == "basalt" else 5))
        if do_carve:
            r_pad = rad_b * 1.45 + 0.40
            ix0 = max(1, int(math.floor((p_blk[0] - r_pad - x_lo) / sx)))
            ix1 = min(nx - 2, int(math.ceil((p_blk[0] + r_pad - x_lo) / sx)))
            iy0 = max(1, int(math.floor((p_blk[1] - r_pad - y_lo) / sy)))
            iy1 = min(ny - 2, int(math.ceil((p_blk[1] + r_pad * 2.8 - y_lo) / sy)))
            iz0 = max(1, int(math.floor((p_blk[2] - r_pad - z_lo) / sz)))
            iz1 = min(nz - 2, int(math.ceil((p_blk[2] + r_pad * 1.6 - z_lo) / sz)))
            if ix1 > ix0 and iy1 > iy0 and iz1 > iz0:
                sub_pts = np.stack([
                    X3[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1],
                    Y3[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1],
                    Z3[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1],
                ], axis=-1).reshape(-1, 3)
                keep_pl = (pn_b[:, 2] < 0.22) & (pn_b[:, 1] < 0.12)
                if int(keep_pl.sum()) >= 3:
                    pn_carve, pd_carve = pn_b[keep_pl], pd_b[keep_pl]
                else:
                    pn_carve = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, -0.2], [-1.0, 0.0, -0.2]], np.float32)
                    pd_carve = np.array([rad_b * 0.65, rad_b * 0.55, rad_b * 0.80, rad_b * 0.80], np.float32)
                # Shallow stepped shelf shave off protruding brow (ZERO deep rectangular holes!)
                p_carve_c = p_blk + n_out * (rad_b * 0.52)
                phi_blk = _eval_convex_poly_sdf(sub_pts, p_carve_c, pn_carve, pd_carve, bevel=0.06).reshape(
                    iz1 - iz0 + 1, iy1 - iy0 + 1, ix1 - ix0 + 1
                )
                sub_old = phi_carved[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1]
                sub_new = _smax(sub_old, -phi_blk, 0.05)
                fresh_w = 1.0 if wave == 2 else (0.72 if wave == 1 else 0.45)
                newly_cut = np.clip((sub_new - sub_old) / 0.12, 0.0, 1.0) * fresh_w
                scar_grid[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1] = np.maximum(
                    scar_grid[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1],
                    newly_cut.astype(np.float32),
                )
                phi_carved[iz0:iz1 + 1, iy0:iy1 + 1, ix0:ix1 + 1] = sub_new

    # Guarantee strictly positive outer boundary box so Surface Nets emits 0 open boundary edges!
    phi_carved[0, :, :] = np.maximum(phi_carved[0, :, :], 0.25)
    phi_carved[-1, :, :] = np.maximum(phi_carved[-1, :, :], 0.25)
    phi_carved[:, 0, :] = np.maximum(phi_carved[:, 0, :], 0.25)
    phi_carved[:, -1, :] = np.maximum(phi_carved[:, -1, :], 0.25)
    phi_carved[:, :, 0] = np.maximum(phi_carved[:, :, 0], 0.25)
    phi_carved[:, :, -1] = np.maximum(phi_carved[:, :, -1], 0.25)

    ext = extract_surface_nets_mesh(
        phi_carved,
        origin_xyz=(x_lo, y_lo, z_lo),
        spacing_xyz=(sx, sy, sz),
        tile_m=2.4,
        smooth_iters=0,
    )
    if ext is None:
        raise RuntimeError(f"Failed to extract watertight 3D fractured cliff mesh for {lithology}")
    w_pos, _, _, w_idx, _ = ext
    w_tri = w_idx.reshape(-1, 3)

    # Prune any tiny disconnected floating 1-voxel specks carved off column tips (keep only main massif component!)
    n_v = len(w_pos)
    parent = np.arange(n_v, dtype=np.int32)
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a_i, b_i, c_i in w_tri.tolist():
        ra, rb, rc = _find(a_i), _find(b_i), _find(c_i)
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    roots = np.array([_find(i) for i in range(n_v)], dtype=np.int32)
    u_r, u_cnt = np.unique(roots, return_counts=True)
    if len(u_r) > 1:
        main_root = int(u_r[int(np.argmax(u_cnt))])
        keep_tri = (roots[w_tri[:, 0]] == main_root)
        w_tri = w_tri[keep_tri]
        used_v = np.unique(w_tri)
        rm_v = np.full(n_v, -1, dtype=np.int32)
        rm_v[used_v] = np.arange(len(used_v), dtype=np.int32)
        w_pos = w_pos[used_v]
        w_tri = rm_v[w_tri].astype(np.uint32)
        w_idx = w_tri.reshape(-1)

    # 1 light Taubin pass removes voxel stairsteps while keeping razor-sharp planar rock facets & basalt columns!
    w_pos = _taubin_smooth_watertight(w_pos, w_tri, iters=1, lam=0.22, mu=-0.23)

    cliff_tmp = WatertightFracturedCliff(
        lithology=lith,
        seed=int(seed),
        extent_m=float(extent_m),
        cliff_z0=float(cliff_z0),
        cliff_height_m=float(cliff_height_m),
        sdf_grid=phi_carved.astype(np.float32),
        grid_origin=np.array([x_lo, y_lo, z_lo], dtype=np.float32),
        grid_spacing=np.array([sx, sy, sz], dtype=np.float32),
        valley_H=H_val,
        valley_dx=float(extent_m) / float(gn - 1),
        watertight_pos=w_pos,
        watertight_idx=w_idx.astype(np.uint32),
        pos=w_pos,
        nrm=np.zeros_like(w_pos),
        uv=np.zeros((len(w_pos), 2), np.float32),
        idx=w_idx.astype(np.uint32),
        render_to_wt=np.arange(len(w_pos), dtype=np.int32),
        fresh_scar_wt=np.zeros(len(w_pos), dtype=np.float32),
        strata_band_wt=np.zeros(len(w_pos), dtype=np.float32),
        detached_blocks=detached_blocks,
    )

    for _ in range(2):
        f_v, g_n = cliff_tmp.eval_sdf_and_grad(w_pos, eps=0.05)
        w_pos = (w_pos - np.clip(f_v[:, None], -0.12, 0.12) * g_n).astype(np.float32)
    _, w_nrm_sdf = cliff_tmp.eval_sdf_and_grad(w_pos, eps=0.04)

    p0_v = w_pos[w_tri[:, 0]].astype(np.float64)
    p1_v = w_pos[w_tri[:, 1]].astype(np.float64)
    p2_v = w_pos[w_tri[:, 2]].astype(np.float64)
    signed_vol = float((p0_v * np.cross(p1_v, p2_v)).sum() / 6.0)
    if signed_vol < 0.0:
        w_tri = w_tri[:, ::-1]
        w_idx = w_tri.reshape(-1)
        signed_vol = -signed_vol
    open_edges = count_open_boundary_edges(w_tri)

    # Guard against SDF-gradient flips on thin/sharp column seams by blending toward smooth mesh normals wherever dot < 0.35!
    fn_w = np.cross(w_pos[w_tri[:, 1]] - w_pos[w_tri[:, 0]], w_pos[w_tri[:, 2]] - w_pos[w_tri[:, 0]])
    v_mesh_n = np.zeros_like(w_pos, dtype=np.float32)
    np.add.at(v_mesh_n, w_tri[:, 0], fn_w)
    np.add.at(v_mesh_n, w_tri[:, 1], fn_w)
    np.add.at(v_mesh_n, w_tri[:, 2], fn_w)
    v_mesh_n = _unit(v_mesh_n)
    n_agree = (w_nrm_sdf * v_mesh_n).sum(axis=-1)
    w_nrm_sdf = np.where((n_agree < 0.35)[:, None], v_mesh_n, w_nrm_sdf).astype(np.float32)

    # Quantify true 3D overhanging area fraction (`face normal y < -0.15` on exposed valley-facing cliff!)
    f_area = 0.5 * np.linalg.norm(fn_w, axis=-1)
    fn_u = fn_w / np.maximum(2.0 * f_area[:, None], 1e-8)
    f_ctr = (w_pos[w_tri[:, 0]] + w_pos[w_tri[:, 1]] + w_pos[w_tri[:, 2]]) / 3.0
    exposed_front = (f_ctr[:, 2] > z_lo + 2.5) & (f_ctr[:, 1] > y_lo + 2.0) & (fn_u[:, 2] > 0.15)
    overhang_m = exposed_front & (fn_u[:, 1] < -0.15)
    overhang_frac = float(f_area[overhang_m].sum() / max(float(f_area[exposed_front].sum()), 1e-5))

    fx_w = np.clip((w_pos[:, 0] - x_lo) / sx, 0.0, nx - 1.001)
    fy_w = np.clip((w_pos[:, 1] - y_lo) / sy, 0.0, ny - 1.001)
    fz_w = np.clip((w_pos[:, 2] - z_lo) / sz, 0.0, nz - 1.001)
    ix_w, iy_w, iz_w = fx_w.astype(np.int32), fy_w.astype(np.int32), fz_w.astype(np.int32)
    fresh_scar_wt = scar_grid[iz_w, iy_w, ix_w].astype(np.float32)
    strata_band_wt = strata_field[iz_w, iy_w, ix_w].astype(np.float32)

    # Per-triangle dominant-axis metric triplanar UVs calibrated to real geological scale!
    fan = np.abs(fn_w)
    f_axis = np.where((fan[:, 0] >= fan[:, 1]) & (fan[:, 0] >= fan[:, 2]), 0, np.where(fan[:, 1] >= fan[:, 2], 1, 2)).astype(np.int64)
    flat_v = w_tri.reshape(-1).astype(np.int64)
    flat_ax = np.repeat(f_axis, 3)
    pair_key = flat_v * 4 + flat_ax
    _, first_u, inv_u = np.unique(pair_key, return_index=True, return_inverse=True)
    uv_v = flat_v[first_u]
    uv_ax = flat_ax[first_u]
    r_pos = w_pos[uv_v].astype(np.float32)
    r_nrm = w_nrm_sdf[uv_v].astype(np.float32)
    tile_m = 2.2 if lith == "granite" else (3.6 if lith == "sandstone" else 2.8)
    inv_t = 1.0 / tile_m
    r_uv = np.empty((len(r_pos), 2), dtype=np.float32)
    mx_a = uv_ax == 0
    my_a = uv_ax == 1
    mz_a = uv_ax == 2
    r_uv[mx_a, 0] = r_pos[mx_a, 2] * inv_t; r_uv[mx_a, 1] = r_pos[mx_a, 1] * inv_t
    r_uv[my_a, 0] = r_pos[my_a, 0] * inv_t; r_uv[my_a, 1] = r_pos[my_a, 2] * inv_t
    r_uv[mz_a, 0] = r_pos[mz_a, 0] * inv_t; r_uv[mz_a, 1] = r_pos[mz_a, 1] * inv_t
    r_idx = inv_u.astype(np.uint32)

    cliff_tmp.watertight_pos = w_pos
    cliff_tmp.watertight_idx = w_idx.astype(np.uint32)
    cliff_tmp.pos = r_pos
    cliff_tmp.nrm = r_nrm
    cliff_tmp.uv = r_uv
    cliff_tmp.idx = r_idx
    cliff_tmp.render_to_wt = uv_v.astype(np.int32)
    cliff_tmp.fresh_scar_wt = fresh_scar_wt
    cliff_tmp.strata_band_wt = strata_band_wt
    cliff_tmp.open_boundary_edges = int(open_edges)
    cliff_tmp.overhang_area_frac = float(overhang_frac)
    cliff_tmp.signed_volume_m3 = float(signed_vol)
    return cliff_tmp


__all__ = [
    "DetachedBlockSpec",
    "WatertightFracturedCliff",
    "build_watertight_fractured_cliff",
]
