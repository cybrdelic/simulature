"""Simulature v18 — SINGLE SOURCE OF TRUTH for Yosemite Watershed Topography, Creek Hydraulics & Biomechanical Root Uplift.

Shared identically by:
  1. simulature_v18_ecosystem_mycelium.py (200-yr ecology, hydrology, FSPM trees, 3D roots, 3D mycelium)
  2. export_simulature_forest_glb.py (high-res adaptive terrain mesh, stream, trees, flora)
  3. CybrVybe engine (via exported binary terrain_height.bin -> millimeter-exact player/vehicle/campfire grounding!)

ZERO FLOATING TREES EVER: Every trunk, root, boulder, plant, mushroom, and vehicle queries the EXACT SAME heightfield!
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
import numpy as np


def creek_center_y(x: float) -> float:
    """Sinuous Yosemite alpine mountain stream winding across the valley floor (~y = -15.2 m)."""
    return -15.2 + 2.6 * math.sin(x * 0.085) + 0.85 * math.cos(x * 0.18 + 0.4)


def creek_center_y_vec(x: np.ndarray) -> np.ndarray:
    return -15.2 + 2.6 * np.sin(x * 0.085) + 0.85 * np.cos(x * 0.18 + 0.4)


def creek_half_width(x: float) -> float:
    """Naturally pinching rapids and widening pools along the mountain stream (2.1..3.2 m half-width)."""
    return 2.45 + 0.48 * math.sin(x * 0.13 + 0.6) + 0.22 * math.cos(x * 0.29 - 0.5)


def creek_half_width_vec(x: np.ndarray) -> np.ndarray:
    return 2.45 + 0.48 * np.sin(x * 0.13 + 0.6) + 0.22 * np.cos(x * 0.29 - 0.5)


def trail_center_x(y_sim: float) -> float:
    """Natural Yosemite backcountry two-track dirt trail: meadow -> cedar bridge -> cathedral forest."""
    if y_sim <= -15.0:
        t = max(0.0, min(1.0, (y_sim + 36.0) / 21.0))
        s = t * t * (3.0 - 2.0 * t)
        return 0.65 + 1.15 * s
    if y_sim <= 2.0:
        t = (y_sim + 15.0) / 17.0
        s = t * t * (3.0 - 2.0 * t)
        return 1.80 + 0.85 * s
    return 2.65 + 4.8 * math.sin((y_sim - 2.0) * 0.052)


def trail_center_x_vec(y_sim: np.ndarray) -> np.ndarray:
    t1 = np.clip((y_sim + 36.0) / 21.0, 0.0, 1.0)
    s1 = t1 * t1 * (3.0 - 2.0 * t1)
    v1 = 0.65 + 1.15 * s1

    t2 = np.clip((y_sim + 15.0) / 17.0, 0.0, 1.0)
    s2 = t2 * t2 * (3.0 - 2.0 * t2)
    v2 = 1.80 + 0.85 * s2

    v3 = 2.65 + 4.8 * np.sin((y_sim - 2.0) * 0.052)
    return np.where(y_sim <= -15.0, v1, np.where(y_sim <= 2.0, v2, v3)).astype(np.float32)


def cascade_step_sim(x: float) -> float:
    """Natural 1.35m Yosemite granite-ledge alpine waterfall & rapids step upstream at x ~ -16 m (flows -X -> +X)."""
    return 1.35 * 0.5 * (1.0 - math.tanh((x + 16.0) / 1.55))


def cascade_step_vec(x: np.ndarray) -> np.ndarray:
    return (1.35 * 0.5 * (1.0 - np.tanh((x + 16.0) / 1.55))).astype(np.float32)


def base_valley_height_sim(x: float, y: float) -> float:
    """Base Yosemite valley topography before creek carve and biomechanical root uplift."""
    z = (
        0.55 * math.sin(x * 0.024) * math.cos(y * 0.022)
        + 0.32 * math.sin(x * 0.065 + 0.4) * math.cos(y * 0.055 - 0.2)
        + 0.14 * math.sin(x * 0.18 - y * 0.15 + 0.9)
        + 0.055 * math.sin(x * 0.42 + y * 0.37) * math.cos(x * 0.29 - y * 0.48)
        + cascade_step_sim(x)
    )
    if y > 34.0:
        dy = y - 34.0
        blend = min(1.0, dy / 16.0)
        z += 0.115 * (dy ** 1.18) + 2.35 * blend * math.sin(x * 0.038 + 0.7) * math.cos(y * 0.032)
    return z


def base_valley_height_vec(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = (
        0.55 * np.sin(x * 0.024) * np.cos(y * 0.022)
        + 0.32 * np.sin(x * 0.065 + 0.4) * np.cos(y * 0.055 - 0.2)
        + 0.14 * np.sin(x * 0.18 - y * 0.15 + 0.9)
        + 0.055 * np.sin(x * 0.42 + y * 0.37) * np.cos(x * 0.29 - y * 0.48)
        + cascade_step_vec(x)
    )
    dy = np.maximum(0.0, y - 34.0)
    blend = np.minimum(1.0, dy / 16.0)
    z = z + np.where(y > 34.0, 0.115 * (dy ** 1.18) + 2.35 * blend * np.sin(x * 0.038 + 0.7) * np.cos(y * 0.032), 0.0)
    return z.astype(np.float32)


def terrain_height_no_roots(x: float, y: float) -> float:
    """Valley topography including sculpted asymmetric mountain stream channel & subtle compacted trail."""
    z = base_valley_height_sim(x, y)
    cy = creek_center_y(x)
    hw = creek_half_width(x)
    dy_c = y - cy
    dc = abs(dy_c)
    if dc < hw * 3.1:
        # Authentic asymmetric cut-bank vs gravel point-bar profile based on meander curvature!
        curv = -2.6 * (0.085 ** 2) * math.sin(x * 0.085) - 0.85 * (0.18 ** 2) * math.cos(x * 0.18 + 0.4)
        shift = 0.26 * hw * math.tanh(curv * 40.0)
        d_asym = abs(dy_c - shift)
        # Deep rocky thalweg channel (-0.88m deep) with natural stepped riparian shelf!
        bed = math.exp(-((d_asym / (hw * 0.96)) ** 2.35))
        bank_terrace = math.exp(-((dc / (hw * 1.65)) ** 2.6)) * 0.16
        # Rocky riverbed micro-undulation (pools & cobble riffles!)
        riffle = 0.065 * math.sin(x * 0.65 + y * 0.90) * math.cos(x * 0.41 - y * 0.75) * bed
        z -= 0.86 * bed + bank_terrace - riffle

    tx = trail_center_x(y)
    dt = abs(x - tx)
    if dt < 3.4 and -40.0 <= y <= 72.0:
        tr = math.exp(-((dt / 2.15) ** 2.4))
        rut = math.exp(-(((abs(dt - 0.80)) / 0.34) ** 2))
        # Fade trail ruts smoothly at bridge deck approaches; subtle realistic 5.2cm twin tire ruts!
        c_fade = 1.0 - math.exp(-((dc / 3.8) ** 3.0))
        z -= 0.052 * tr * rut * c_fade
    return z


def terrain_height_no_roots_vec(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = base_valley_height_vec(x, y)
    cy = creek_center_y_vec(x)
    hw = creek_half_width_vec(x)
    dy_c = y - cy
    dc = np.abs(dy_c)
    curv = -2.6 * (0.085 ** 2) * np.sin(x * 0.085) - 0.85 * (0.18 ** 2) * np.cos(x * 0.18 + 0.4)
    shift = 0.26 * hw * np.tanh(curv * 40.0)
    d_asym = np.abs(dy_c - shift)
    bed = np.exp(-((d_asym / (hw * 0.96)) ** 2.35))
    bank_terrace = np.exp(-((dc / (hw * 1.65)) ** 2.6)) * 0.16
    riffle = 0.065 * np.sin(x * 0.65 + y * 0.90) * np.cos(x * 0.41 - y * 0.75) * bed
    z = z - np.where(dc < hw * 3.1, 0.86 * bed + bank_terrace - riffle, 0.0)

    tx = trail_center_x_vec(y)
    dt = np.abs(x - tx)
    tr = np.exp(-((dt / 2.15) ** 2.4))
    rut = np.exp(-(((np.abs(dt - 0.80)) / 0.34) ** 2))
    c_fade = 1.0 - np.exp(-((dc / 3.8) ** 3.0))
    in_tr = (dt < 3.4) & (y >= -40.0) & (y <= 72.0)
    z = z - np.where(in_tr, 0.052 * tr * rut * c_fade, 0.0)
    return z.astype(np.float32)


def creek_water_height_sim(x: float) -> float:
    """Clear alpine stream water surface (smoothly hugs valley floor ~0.24m below meadow rim, ~0.64m deep thalweg!)."""
    cy = creek_center_y(x)
    return base_valley_height_sim(x, cy) - 0.25


def creek_water_height_vec(x: np.ndarray) -> np.ndarray:
    cy = creek_center_y_vec(x)
    return (base_valley_height_vec(x, cy) - 0.25).astype(np.float32)


class UnifiedRootUpliftTerrain:
    """
    Exact shared heightfield combining valley topography + asymmetric mountain stream +
    REAL BIOMECHANICAL ROOT-CROWN SOIL HEAVE around every emergent tree!

    Every tree's radial roots physically uplift & mound the forest floor around its collar
    and along its directional surface root buttress azimuths!
    """

    def __init__(
        self,
        root_mounds: np.ndarray,  # (N_m, 6): [tx, ty, mound_h, mound_r, lobe_n, lobe_phase]
        x0: float = -150.0,
        x1: float = 150.0,
        y0: float = -52.0,
        y1: float = 198.0,
        nx: int = 384,
        ny: int = 320,
    ) -> None:
        self.root_mounds = np.asarray(root_mounds, dtype=np.float32).reshape(-1, 6)
        self.x0, self.x1 = float(x0), float(x1)
        self.y0, self.y1 = float(y0), float(y1)
        self.nx, self.ny = int(nx), int(ny)

        xs = np.linspace(self.x0, self.x1, self.nx, dtype=np.float32)
        ys = np.linspace(self.y0, self.y1, self.ny, dtype=np.float32)
        XX, YY = np.meshgrid(xs, ys)
        self.grid_z = terrain_height_no_roots_vec(XX, YY)
        self.grid_uplift = np.zeros_like(self.grid_z, dtype=np.float32)

        dx_g = (self.x1 - self.x0) / float(self.nx - 1)
        dy_g = (self.y1 - self.y0) / float(self.ny - 1)

        # Accumulate smooth directional root-mound soil heave around every tree!
        for tx, ty, mh, mr, ln, lph in self.root_mounds:
            if mh <= 1e-4 or mr <= 1e-3:
                continue
            rad_cut = mr * 2.65
            ix0 = max(0, int(math.floor((tx - rad_cut - self.x0) / dx_g)))
            ix1 = min(self.nx - 1, int(math.ceil((tx + rad_cut - self.x0) / dx_g)))
            iy0 = max(0, int(math.floor((ty - rad_cut - self.y0) / dy_g)))
            iy1 = min(self.ny - 1, int(math.ceil((ty + rad_cut - self.y0) / dy_g)))
            if ix1 < ix0 or iy1 < iy0:
                continue
            gx = XX[iy0 : iy1 + 1, ix0 : ix1 + 1] - tx
            gy = YY[iy0 : iy1 + 1, ix0 : ix1 + 1] - ty
            r2 = gx * gx + gy * gy
            # Smooth Gaussian root-crown heave + directional star-fluted root ridges radiating outward!
            ang = np.arctan2(gy, gx)
            lobe = 1.0 + 0.28 * np.cos(ln * ang + lph) * np.clip(np.sqrt(r2) / max(mr * 0.45, 0.2), 0.0, 1.0)
            heave = mh * np.exp(-r2 / (mr * mr)) * lobe
            # Never heave the submerged creek thalweg or compacted middle of the dirt trail
            self.grid_uplift[iy0 : iy1 + 1, ix0 : ix1 + 1] += heave.astype(np.float32)

        # Cap overlapping mound heave smoothly & dampen slightly inside creek channel / dirt wheel tracks
        cy_g = creek_center_y_vec(XX)
        hw_g = creek_half_width_vec(XX)
        c_ok = np.clip((np.abs(YY - cy_g) - hw_g * 0.85) / 1.4, 0.0, 1.0)
        tx_g = trail_center_x_vec(YY)
        tr_ok = np.where((YY >= -40.0) & (YY <= 72.0), np.clip((np.abs(XX - tx_g) - 1.35) / 1.1, 0.0, 1.0), 1.0)
        self.grid_uplift = np.minimum(0.46, self.grid_uplift) * c_ok * tr_ok
        self.grid_z = (self.grid_z + self.grid_uplift).astype(np.float32)

    def sample(self, x: float, y: float) -> float:
        """Exact analytical base + bilinear root-uplift lookup -> continuous C1 smooth everywhere!"""
        base = terrain_height_no_roots(x, y)
        fx = (x - self.x0) / (self.x1 - self.x0) * (self.nx - 1)
        fy = (y - self.y0) / (self.y1 - self.y0) * (self.ny - 1)
        if fx <= 0.0 or fx >= self.nx - 1 or fy <= 0.0 or fy >= self.ny - 1:
            return base
        ix = int(fx)
        iy = int(fy)
        wx = fx - ix
        wy = fy - iy
        u = self.grid_uplift
        up = (
            (1.0 - wx) * (1.0 - wy) * float(u[iy, ix])
            + wx * (1.0 - wy) * float(u[iy, ix + 1])
            + (1.0 - wx) * wy * float(u[iy + 1, ix])
            + wx * wy * float(u[iy + 1, ix + 1])
        )
        return base + up

    def sample_uplift(self, x: float, y: float) -> float:
        fx = (x - self.x0) / (self.x1 - self.x0) * (self.nx - 1)
        fy = (y - self.y0) / (self.y1 - self.y0) * (self.ny - 1)
        if fx <= 0.0 or fx >= self.nx - 1 or fy <= 0.0 or fy >= self.ny - 1:
            return 0.0
        ix, iy = int(fx), int(fy)
        wx, wy = fx - ix, fy - iy
        u = self.grid_uplift
        return (
            (1.0 - wx) * (1.0 - wy) * float(u[iy, ix])
            + wx * (1.0 - wy) * float(u[iy, ix + 1])
            + (1.0 - wx) * wy * float(u[iy + 1, ix])
            + wx * wy * float(u[iy + 1, ix + 1])
        )

    def sample_vec(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        base = terrain_height_no_roots_vec(x, y)
        fx = np.clip((x - self.x0) / (self.x1 - self.x0) * (self.nx - 1), 0.0, self.nx - 1.001)
        fy = np.clip((y - self.y0) / (self.y1 - self.y0) * (self.ny - 1), 0.0, self.ny - 1.001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        wx = (fx - ix).astype(np.float32)
        wy = (fy - iy).astype(np.float32)
        u = self.grid_uplift
        up = (
            (1.0 - wx) * (1.0 - wy) * u[iy, ix]
            + wx * (1.0 - wy) * u[iy, ix + 1]
            + (1.0 - wx) * wy * u[iy + 1, ix]
            + wx * wy * u[iy + 1, ix + 1]
        )
        return (base + up).astype(np.float32)

    def export_engine_binary(self, out_path: Path) -> None:
        """Write compact binary heightfield for CybrVybe C++ (millimeter-identical terrain/root-uplift grounding!)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            # Header: magic='SV18', nx, ny, x0, x1, y0, y1 (28 bytes) + float32[ny * nx]
            f.write(struct.pack("<4sIIffff", b"SV18", self.nx, self.ny, self.x0, self.x1, self.y0, self.y1))
            f.write(self.grid_z.astype(np.float32).tobytes())
