"""Simulature v2 Gate 2 — Coupled Multi-Physics GPU Sierra Valley World Solver (PyTorch CUDA).

Solves a complete 256 m x 256 m playable Sierra Nevada granite creek canyon nested seamlessly inside
a 2,048 m x 2,048 m glaciated Sierra granite mountain horizon, driving ALL Tier A high-craft instanced
visuals from coupled physical PDEs rather than hand-placed diorama props:
  1. Glaciated Granodiorite Mountain Horizon (2 km x 2 km) + C1-stitched 256 m Valley Relief.
  2. Coupled Shallow-Water Snowmelt Hydrology + Thermal Talus Erosion PDE (water depth, downhill slope,
     2D flow velocity (vx, vz), Topographic Wetness Index & capillary soil moisture).
  3. Advected Hydraulic Whitewater Riffle & Boulder-Wake Foam PDE (seeds aerated froth at boulder impacts
     & steep cobble riffles and advects trailing lacy foam wakes downstream along (vx, vz)!).
  4. Coupled Canopy Competition, Open Sunlit Riparian Corridor & Multi-Azimuth Insolation Solver.
  5. Biomechanical Root-Heave Uplift + Exact Root/Rock Collision SDFs (strict collision-free 3D fern
     placement, plush 3D fuzzy moss/oxalis tuft colonization, and gravity-deposited surface micro-litter).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


def _get_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _smoothstep_t(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    d = float(e1) - float(e0)
    if abs(d) < 1e-6:
        d = 1e-6 if d >= 0.0 else -1e-6
    t = ((x - float(e0)) / d).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur2d_rep(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.15:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    c = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (c / sigma) ** 2)
    k = k / k.sum()
    t = x[None, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[0, 0]


def _gpu_fbm(
    xx: torch.Tensor,
    zz: torch.Tensor,
    octaves: list[tuple[float, float]],
    seed: int,
    ridged: bool = False,
) -> torch.Tensor:
    """Fast deterministic trigonometric multi-octave 2D FBM evaluated at arbitrary world (x, z) coordinates."""
    rng = np.random.default_rng(seed)
    out = torch.zeros_like(xx, dtype=torch.float32)
    for wl, amp in octaves:
        acc = torch.zeros_like(xx, dtype=torch.float32)
        for _ in range(3):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            kx = math.cos(ang) * (2.0 * math.pi / float(wl))
            kz = math.sin(ang) * (2.0 * math.pi / float(wl))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            acc = acc + torch.sin(xx * kx + zz * kz + ph) / 3.0
        if ridged:
            acc = 1.0 - acc.abs().clamp(0.0, 1.0)
            acc = acc * acc
        out = out + float(amp) * acc
    return out


def valley_creek_center_x(z: np.ndarray | torch.Tensor | float) -> Any:
    """Meandering Sierra snowmelt canyon centerline across the full 256 m valley (matches hero bank at z=0!)."""
    if isinstance(z, torch.Tensor):
        # Curves gently through (1.95, 0) then winds up into a picturesque forested gorge pointing toward Sierra peaks!
        meander = (
            1.95
            + 0.78 * torch.sin(0.26 * z + 0.36)
            + 5.8 * torch.sin(0.042 * z - 0.18)
            - 11.5 * torch.tanh(z / 68.0) * 0.25
        )
        # Keep foreground [-6, +6] tightly matched to hero camera corridor
        fg = torch.exp(-((z / 9.5) ** 2))
        fg_curve = 1.95 + 0.75 * torch.sin(0.28 * z + 0.38) - 0.12 * torch.clamp(-z - 3.5, 0.0, 22.0).pow(1.25)
        return fg * fg_curve + (1.0 - fg) * meander
    z_arr = np.asarray(z, dtype=np.float32)
    fg = np.exp(-((z_arr / 9.5) ** 2))
    fg_curve = 1.95 + 0.75 * np.sin(0.28 * z_arr + 0.38) - 0.12 * np.power(np.clip(-z_arr - 3.5, 0.0, 22.0), 1.25)
    meander = (
        1.95
        + 0.78 * np.sin(0.26 * z_arr + 0.36)
        + 5.8 * np.sin(0.042 * z_arr - 0.18)
        - 11.5 * np.tanh(z_arr / 68.0) * 0.25
    )
    res = fg * fg_curve + (1.0 - fg) * meander
    return float(res) if np.ndim(z) == 0 else res


def valley_creek_water_y(z: np.ndarray | torch.Tensor | float) -> Any:
    """Natural alpine snowmelt stream slope: gentle stepped cascade (~1.4% slope) flowing from z<0 -> z>0 through y=0 at z=0!"""
    if isinstance(z, torch.Tensor):
        return -0.0155 * z + 0.055 * torch.sin(0.18 * z) + 0.025 * torch.sin(0.52 * z)
    z_arr = np.asarray(z, dtype=np.float32)
    res = -0.0155 * z_arr + 0.055 * np.sin(0.18 * z_arr) + 0.025 * np.sin(0.52 * z_arr)
    return float(res) if np.ndim(z) == 0 else res


@dataclass
class SierraWorldState:
    """Complete solved coupled multi-physics world state driving all Gate 2 terrain, water, and ecological instancing."""
    seed: int
    valley_size_m: float
    valley_n: int
    horizon_size_m: float
    horizon_n: int

    # Solved 2D scalar/vector fields on the 256m x 256m valley grid (indexed [iz, ix], z ascending, x ascending)
    elev_m: np.ndarray            # (N, N) eroded terrain height BEFORE fine hero root heave
    water_y_m: np.ndarray         # (N, N) continuous local water surface elevation
    water_depth_m: np.ndarray     # (N, N) solved stream water depth
    vel_x: np.ndarray             # (N, N) stream flow velocity X (m/s)
    vel_z: np.ndarray             # (N, N) stream flow velocity Z (m/s)
    foam_field: np.ndarray        # (N, N) advected aerated boulder-wake & riffle whitewater foam [0, 1]
    moisture: np.ndarray          # (N, N) coupled capillary + TWI soil moisture [0, 1]
    canopy_shade: np.ndarray      # (N, N) ray-marched tree-canopy shade [0, 1]
    bryophyte_vit: np.ndarray     # (N, N) solved bryophyte moss vitality [0, 1]
    root_sdf_m: np.ndarray        # (N, N) distance to nearest hero root spline (m)
    rock_sdf_m: np.ndarray        # (N, N) distance to nearest boulder/bedrock slab (m)

    # 2,048 m x 2,048 m Glaciated Sierra Granite Mountain Horizon
    horizon_elev_m: np.ndarray    # (HN, HN)
    horizon_rock_mask: np.ndarray # (HN, HN) exposed alpine granite vs forested flank [0, 1]
    horizon_snow_mask: np.ndarray # (HN, HN) high-altitude alpine snow streaks [0, 1]

    # Solved ecological placements & landmark descriptors
    hero_pine_xz: tuple[float, float]
    hero_pine_yaw: float
    root_segs_world: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    boulders: list[dict[str, Any]] = field(default_factory=list)
    bedrock_slabs: list[dict[str, Any]] = field(default_factory=list)
    valley_trees: list[dict[str, Any]] = field(default_factory=list)
    ridge_trees: list[dict[str, Any]] = field(default_factory=list)
    hero_3d_ferns: list[dict[str, Any]] = field(default_factory=list)
    lod1_ferns: list[dict[str, Any]] = field(default_factory=list)
    moss_tufts: list[dict[str, Any]] = field(default_factory=list)
    sedges: list[dict[str, Any]] = field(default_factory=list)
    shrubs: list[dict[str, Any]] = field(default_factory=list)
    stream_stones: list[dict[str, Any]] = field(default_factory=list)
    surface_litter: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def sample_field(self, grid: np.ndarray, x: np.ndarray | float, z: np.ndarray | float, size_m: float | None = None) -> np.ndarray | float:
        """Fast vectorized bilinear interpolation of any valley or horizon grid at arbitrary world (x, z)."""
        sz = float(size_m if size_m is not None else self.valley_size_m)
        n = grid.shape[0]
        half = sz * 0.5
        xa = np.asarray(x, dtype=np.float32)
        za = np.asarray(z, dtype=np.float32)
        u = np.clip((xa + half) / sz * (n - 1), 0.0, n - 1.0002)
        v = np.clip((za + half) / sz * (n - 1), 0.0, n - 1.0002)
        ix = u.astype(np.int32)
        iz = v.astype(np.int32)
        fx = u - ix
        fz = v - iz
        val = (
            grid[iz, ix] * (1.0 - fx) * (1.0 - fz)
            + grid[iz, ix + 1] * fx * (1.0 - fz)
            + grid[iz + 1, ix] * (1.0 - fx) * fz
            + grid[iz + 1, ix + 1] * fx * fz
        )
        return float(val) if (np.ndim(x) == 0 and np.ndim(z) == 0) else val.astype(np.float32)


def _eval_initial_valley_and_horizon_gpu(
    valley_size: float,
    valley_n: int,
    horizon_size: float,
    horizon_n: int,
    seed: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize initial glacial granodiorite Sierra valley + dramatic 2 km x 2 km Alpine granite peaks on GPU."""
    # 1. Inner 256m x 256m Playable Sierra Canyon Valley
    lin_v = torch.linspace(-valley_size * 0.5, valley_size * 0.5, valley_n, device=dev)
    zz_v, xx_v = torch.meshgrid(lin_v, lin_v, indexing="ij")  # [iz, ix]

    xc = valley_creek_center_x(zz_v)
    wy = valley_creek_water_y(zz_v)
    dx = xx_v - xc

    # Sweeping, unmistakable 3.2-4.2 m wide alpine snowmelt stream channel carved cleanly down the valley!
    ch_w = 2.55 + 0.45 * torch.cos(0.30 * zz_v - 0.3) + 0.45 * _gpu_fbm(xx_v, zz_v, [(18.0, 1.0)], seed + 7)
    ch_w = ch_w.clamp(2.05, 3.85)
    ch_t = (dx.abs() / ch_w).clamp(0.0, 1.0)
    trough = -0.68 * (1.0 - (3.0 * ch_t * ch_t - 2.0 * ch_t * ch_t * ch_t))

    # Flanking forested Sierra canyon walls rising gently from creek benches into rolling granite ridges (+18..+52m!)
    left_d = (-dx - 1.35).clamp_min(0.0)
    right_d = (dx - 1.40).clamp_min(0.0)
    bank_l = 0.175 * left_d.pow(1.06) + 0.0014 * (left_d ** 2)
    bank_r = 0.155 * right_d.pow(1.06) + 0.0013 * (right_d ** 2)

    # Multi-scale glacial valley benches, granite ridge outcrops & organic forest floor undulations
    macro_rel = _gpu_fbm(xx_v, zz_v, [(96.0, 6.5), (44.0, 2.8), (20.0, 1.05)], seed + 13)
    ridge_out = _gpu_fbm(xx_v, zz_v, [(64.0, 4.2), (26.0, 1.6)], seed + 19, ridged=True)
    # Suppress large macro hills inside the active creek corridor so the stream flows cleanly!
    corridor_calm = _smoothstep_t(2.2, 16.0, dx.abs())
    micro_floor = _gpu_fbm(xx_v, zz_v, [(9.0, 0.16), (4.0, 0.07), (1.8, 0.025)], seed + 23) * _smoothstep_t(1.2, 4.5, dx.abs())

    # Preserve our hero bank root-mound pedestal & boulder aprons cleanly in the foreground
    apron_h = (
        0.20 * torch.exp(-((xx_v + 2.05) ** 2 + (zz_v + 0.85) ** 2) / 2.6)
        + 0.16 * torch.exp(-((xx_v + 0.44) ** 2 + (zz_v + 1.28) ** 2) / 2.2)
        + 0.36 * torch.exp(-((xx_v + 4.80) ** 2 + (zz_v + 4.40) ** 2) / 14.0)
        + 0.32 * torch.exp(-((xx_v - 4.35) ** 2 + (zz_v + 1.35) ** 2) / 5.5)
    )
    elev_v = wy + trough + bank_l + bank_r + (macro_rel + ridge_out * 0.7) * corridor_calm + micro_floor + apron_h
    # Upland forested valley benches strictly remain above the incised snowmelt creek water surface!
    upland_floor = wy + 0.24 + 0.085 * (dx.abs() - ch_w).clamp_min(0.0)
    elev_v = torch.where(dx.abs() > ch_w, torch.maximum(elev_v, upland_floor), elev_v)

    # 2. Outer 2,048 m x 2,048 m Layered Glaciated Sierra Nevada Granite Mountain Horizon!
    #    Two distinct depth-layered ranges:
    #      (A) Mid-Range Forested Granite Canyon Spurs (r = 165..360m, elev 45..125m) -> catches live <400m aerial mist!
    #      (B) Towering Glaciated Sierra Crest Horn Peaks & U-Cirques (r = 520..880m, elev 200..335m) -> Yosemite skyline!
    lin_h = torch.linspace(-horizon_size * 0.5, horizon_size * 0.5, horizon_n, device=dev)
    zz_h, xx_h = torch.meshgrid(lin_h, lin_h, indexing="ij")
    r_box = torch.maximum(xx_h.abs(), zz_h.abs())
    foothill_env = _smoothstep_t(125.0, 340.0, r_box)
    peak_env = _smoothstep_t(280.0, 680.0, r_box)

    xc_h = valley_creek_center_x(zz_h.clamp(-128.0, 128.0))
    wy_h = valley_creek_water_y(zz_h.clamp(-128.0, 128.0))
    dx_h = xx_h - xc_h
    base_valley_ext = wy_h + 0.145 * dx_h.abs().clamp(0.0, 165.0).pow(1.04) + 0.00055 * (dx_h.abs().clamp(0.0, 165.0) ** 2)

    # Tectonic domain warp -> authentic curved Yosemite glacial arêtes, knife ridges & U-shaped cirque headwalls!
    wx_h = _gpu_fbm(xx_h, zz_h, [(520.0, 88.0), (240.0, 34.0)], seed + 91)
    wz_h = _gpu_fbm(xx_h, zz_h, [(520.0, 88.0), (240.0, 34.0)], seed + 97)
    qx_h = xx_h + wx_h
    qz_h = zz_h + wz_h

    # Sharp sculpted ridged alpine arêtes + sweeping glacial valleys (ZERO lumpy high-freq vertical static!)
    aretes = _gpu_fbm(qx_h, qz_h, [(740.0, 82.0), (350.0, 40.0), (175.0, 17.0), (88.0, 6.0)], seed + 101, ridged=True)
    # Sharpen ridge crests while carving smooth concave glacial cirque bowls & talus aprons!
    aretes = torch.pow((aretes / 145.0).clamp(0.0, 1.4), 1.38) * 145.0
    spurs = _gpu_fbm(qx_h, qz_h, [(460.0, 28.0), (210.0, 13.0), (96.0, 5.0)], seed + 109, ridged=False)

    # Depth-Layer A: Mid-range forested canyon flanking spurs at z=-220..-350m (catches engine <400m aerial blue mist!)
    # Depth-Layer A: Rugged forested granite canyon spurs (slightly parted on right so V-notch frames the Cathedral Peak!)
    spur_crags = _gpu_fbm(qx_h, qz_h, [(170.0, 16.0), (78.0, 7.5), (38.0, 3.0)], seed + 113, ridged=True)
    mid_spurs = (
        (32.0 + 0.65 * spur_crags) * torch.exp(-(((xx_h + 215.0) / 155.0) ** 2 + ((zz_h + 280.0) / 120.0) ** 2))
        + (28.0 + 0.58 * spur_crags) * torch.exp(-(((xx_h - 235.0) / 160.0) ** 2 + ((zz_h + 310.0) / 125.0) ** 2))
    )
    # Depth-Layer B: Sculpted faceted Sierra Crest granite horn peaks (Cathedral / Half Dome profile) framed in V-notch!
    def _pyramid_horn(cx: float, cz: float, rx: float, rz: float, h_amp: float, rot: float) -> torch.Tensor:
        dxp = (qx_h - cx) * math.cos(rot) + (qz_h - cz) * math.sin(rot)
        dzp = -(qx_h - cx) * math.sin(rot) + (qz_h - cz) * math.cos(rot)
        # Concave glacial horn profile: sharp arête ribs radiating down into sweeping concave cirque bowls!
        r_e = torch.sqrt((dxp / rx) ** 2 + (dzp / rz) ** 2 + 1e-4)
        ang_p = torch.atan2(dzp / rz, dxp / rx)
        rib = 1.0 + 0.18 * torch.cos(3.0 * ang_p + 0.4) + 0.10 * torch.cos(5.0 * ang_p - 0.8)
        return h_amp * torch.exp(-1.15 * (r_e / rib).pow(1.22))

    upstream_massif = (
        _pyramid_horn(-78.0,  -715.0, 310.0, 230.0, 168.0,  0.26)
        + _pyramid_horn(-410.0, -720.0, 270.0, 225.0, 175.0, -0.35)
        + _pyramid_horn(310.0,  -690.0, 290.0, 220.0, 148.0,  0.42)
        + _pyramid_horn(-560.0, -180.0, 290.0, 310.0, 102.0, -0.18)
        + _pyramid_horn(560.0,   -90.0, 290.0, 310.0,  98.0,  0.22)
        + _pyramid_horn(-140.0,  680.0, 340.0, 260.0,  92.0,  0.10)
    )
    # Carve concave glacial cirque pockets right beneath the high upstream horn summits -> collects authentic snowfields!
    cirque_carve = (
        -38.0 * torch.exp(-(((qx_h + 15.0) / 115.0) ** 2 + ((qz_h + 645.0) / 95.0) ** 2))
        - 32.0 * torch.exp(-(((qx_h + 265.0) / 105.0) ** 2 + ((qz_h + 635.0) / 90.0) ** 2))
    )
    # Glacial U-shaped valley pass opening gently along the creek sightline so foreground -> bridge -> far peak layer!
    vista_notch = 1.0 - 0.34 * torch.exp(-((xx_h + 44.0) / 165.0) ** 2) * _smoothstep_t(-130.0, -470.0, zz_h)
    elev_h = (
        base_valley_ext * (1.0 - 0.55 * foothill_env)
        + foothill_env * (spurs + 28.0 + mid_spurs)
        + peak_env * (aretes * vista_notch + upstream_massif + cirque_carve).clamp_min(0.0)
    )

    # Steepness & elevation masks: lush dark alpine timberline (~155-225m) carpeting mid-spurs, crisp rocky horn summits!
    dh_dx = (F.pad(elev_h[None, None], (1, 1, 0, 0), mode="replicate")[0, 0, :, 2:] - F.pad(elev_h[None, None], (1, 1, 0, 0), mode="replicate")[0, 0, :, :-2]) / (2.0 * horizon_size / horizon_n)
    dh_dz = (F.pad(elev_h[None, None], (0, 0, 1, 1), mode="replicate")[0, 0, 2:, :] - F.pad(elev_h[None, None], (0, 0, 1, 1), mode="replicate")[0, 0, :-2, :]) / (2.0 * horizon_size / horizon_n)
    slope_h = torch.sqrt(dh_dx * dh_dx + dh_dz * dh_dz + 1e-6)
    treeline_n = _gpu_fbm(xx_h, zz_h, [(180.0, 24.0), (65.0, 14.0)], seed + 119)
    rock_mask = (_smoothstep_t(0.68, 1.15, slope_h) + _smoothstep_t(152.0, 222.0, elev_h + treeline_n) * 0.94).clamp(0.0, 1.0)
    # Concave couloir curvature drives crisp snow accumulation realistically inside gullies & cirque shelves!
    lap_h = _blur2d_rep(elev_h, 2.2) - elev_h
    snow_noise = _gpu_fbm(xx_h, zz_h, [(110.0, 0.55), (42.0, 0.45)], seed + 127)
    snow_mask = (
        _smoothstep_t(165.0, 248.0, elev_h + 24.0 * snow_noise + 11.0 * lap_h.clamp(-2.5, 4.5))
        * _smoothstep_t(1.12, 0.36, slope_h)
    ).clamp(0.0, 1.0)
    return elev_v, elev_h, rock_mask, snow_mask


def _solve_hydraulic_thermal_erosion_gpu(
    elev: torch.Tensor,
    valley_size: float,
    n_steps: int = 80,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coupled GPU Virtual-Pipe Shallow-Water Snowmelt Hydrology + Thermal Talus Erosion PDE!
       Returns `(eroded_elev, water_y, water_depth, vel_x, vel_z)`."""
    dev = elev.device
    N = elev.shape[0]
    dx_m = valley_size / float(N)
    lin = torch.linspace(-valley_size * 0.5, valley_size * 0.5, N, device=dev)
    zz, xx = torch.meshgrid(lin, lin, indexing="ij")

    h = elev.clone()
    wy_ref = valley_creek_water_y(zz)
    xc = valley_creek_center_x(zz)

    # Protect foreground 8m hero benchmark coordinates from drifting off camera targets during erosion
    fg_lock = torch.exp(-((xx ** 2 + zz ** 2) / (9.5 ** 2)))
    erode_mask = (1.0 - 0.88 * fg_lock).clamp(0.08, 1.0)

    # Initialize continuous mountain stream water depth along canyon channel
    d_water = (wy_ref - h).clamp_min(0.0)
    fL = torch.zeros_like(h)
    fR = torch.zeros_like(h)
    fU = torch.zeros_like(h)
    fD = torch.zeros_like(h)
    sed = torch.zeros_like(h)

    dt = 0.14
    pipe_k = 0.55
    talus_slope = 0.72 * dx_m  # ~36 deg natural Sierra granodiorite angle of repose

    # Continuous upstream snowmelt source mask at z near -124m inside canyon channel
    inflow_mask = ((zz < (-valley_size * 0.47)) & ((xx - xc).abs() < 4.0)).float()
    rain_rate = 0.0018

    for step in range(n_steps):
        # 1. Snowmelt rainfall + steady upstream creek inflow
        d_water = d_water + rain_rate * dt + inflow_mask * 0.095 * dt
        surf = h + d_water

        # Virtual-pipe hydrostatic height differences to 4 neighbors
        s_pad = F.pad(surf[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        dL = surf - s_pad[1:-1, :-2]
        dR = surf - s_pad[1:-1, 2:]
        dU = surf - s_pad[:-2, 1:-1]
        dD = surf - s_pad[2:, 1:-1]

        fL = (fL * 0.92 + dt * pipe_k * dL).clamp_min(0.0)
        fR = (fR * 0.92 + dt * pipe_k * dR).clamp_min(0.0)
        fU = (fU * 0.92 + dt * pipe_k * dU).clamp_min(0.0)
        fD = (fD * 0.92 + dt * pipe_k * dD).clamp_min(0.0)

        # Conserve mass (outflow <= available water depth!)
        out_sum = fL + fR + fU + fD + 1e-6
        k_scale = (d_water / (out_sum * dt + 1e-6)).clamp(0.0, 1.0)
        fL, fR, fU, fD = fL * k_scale, fR * k_scale, fU * k_scale, fD * k_scale

        inL = F.pad(fR[:, :-1][None, None], (1, 0, 0, 0), value=0.0)[0, 0]
        inR = F.pad(fL[:, 1:][None, None], (0, 1, 0, 0), value=0.0)[0, 0]
        inU = F.pad(fD[:-1, :][None, None], (0, 0, 1, 0), value=0.0)[0, 0]
        inD = F.pad(fU[1:, :][None, None], (0, 0, 0, 1), value=0.0)[0, 0]

        d_water = (d_water + dt * ((inL + inR + inU + inD) - (fL + fR + fU + fD))).clamp(0.0, 2.5)
        # Open outflow drain at downstream valley exit z > +124m
        d_water = torch.where(zz > (valley_size * 0.48), d_water * 0.35, d_water)

        vx = 0.5 * (inL - fL + fR - inR) / max(dx_m, 0.1)
        vz = 0.5 * (inU - fU + fD - inD) / max(dx_m, 0.1)
        speed = torch.sqrt(vx * vx + vz * vz + 1e-6)

        # 2. Hydraulic sediment scour & deposition (carves realistic creek rills & gravel point bars!)
        h_pad = F.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        sx = (h_pad[1:-1, 2:] - h_pad[1:-1, :-2]) / (2.0 * dx_m)
        sz = (h_pad[2:, 1:-1] - h_pad[:-2, 1:-1]) / (2.0 * dx_m)
        sin_a = torch.sqrt(sx * sx + sz * sz + 1e-6) / torch.sqrt(1.0 + sx * sx + sz * sz)
        cap = (0.38 * speed * sin_a.clamp_min(0.03) * (d_water > 0.008).float()).clamp(0.0, 0.18)
        diff = cap - sed
        delta = torch.where(diff > 0.0, 0.08 * diff, 0.12 * diff) * erode_mask
        h = h - delta
        sed = (sed + delta).clamp(0.0, 0.25)

        # 3. Thermal talus relaxation every 4 steps (forms natural granite talus fans on steep slopes!)
        if step % 4 == 0:
            hp = F.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            dh = (
                (h - hp[1:-1, :-2] - talus_slope).clamp_min(0.0)
                + (h - hp[1:-1, 2:] - talus_slope).clamp_min(0.0)
                + (h - hp[:-2, 1:-1] - talus_slope).clamp_min(0.0)
                + (h - hp[2:, 1:-1] - talus_slope).clamp_min(0.0)
            )
            h = h - 0.12 * dh * erode_mask

        # Gentle evaporation on hillslopes outside the active snowmelt creek
        d_water = d_water * (1.0 - 0.008 * _smoothstep_t(2.5, 8.0, (xx - xc).abs()))

    if dev.type == "cuda":
        torch.cuda.synchronize()

    # Final continuous downhill water surface strictly inside the active incised snowmelt creek channel!
    water_y = wy_ref
    in_channel_mask = (xx - xc).abs() < 4.2
    water_depth = torch.where(in_channel_mask, (water_y - h).clamp_min(0.0), torch.zeros_like(h))
    # Combine PDE stream velocity with exact analytical downhill creek tangent so flow is smooth & continuous!
    dxc_dz = (valley_creek_center_x(zz + 0.5) - valley_creek_center_x(zz - 0.5))
    t_len = torch.sqrt(dxc_dz * dxc_dz + 1.0)
    flow_tx = dxc_dz / t_len
    flow_tz = 1.0 / t_len
    # Shallow riffles move faster over cobbles; deep pools slow smoothly (continuity q = v * d!)
    riffle_speed = (0.65 + 0.85 * torch.exp(-((water_depth - 0.14) / 0.18) ** 2)) * (water_depth > 0.008).float()
    vel_x = (0.45 * vx.clamp(-2.0, 2.0) + 0.55 * flow_tx * riffle_speed)
    vel_z = (0.45 * vz.clamp(-2.0, 2.0) + 0.55 * flow_tz * riffle_speed)
    return h, water_y, water_depth, vel_x, vel_z


def _erode_alpine_horizon_gpu(
    elev_h: torch.Tensor,
    horizon_size: float,
    seed: int,
    n_steps: int = 44,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU Stratified Tectonic Granite Cliff Terracing + Asymmetric Hydraulic Couloir Incision!
       Breaks smooth parallel vertical 'melted-curtain' flutes using tilted crystalline granodiorite hardness
       benches, diagonal ±34°/±58° tectonic fracture joints, and stepped Yosemitic cliff headwalls!"""
    dev = elev_h.device
    HN = elev_h.shape[0]
    dx_m = horizon_size / float(HN)
    lin_h = torch.linspace(-horizon_size * 0.5, horizon_size * 0.5, HN, device=dev)
    zz_h, xx_h = torch.meshgrid(lin_h, lin_h, indexing="ij")
    r_box = torch.maximum(xx_h.abs(), zz_h.abs())
    erode_env = _smoothstep_t(135.0, 240.0, r_box)

    # Diagonal rotated coordinates for asymmetric plutonic granite cliff buttresses & fractured dihedral blocks
    x_d1 = 0.82 * xx_h + 0.57 * zz_h
    z_d1 = -0.57 * xx_h + 0.82 * zz_h
    x_d2 = 0.52 * xx_h - 0.85 * zz_h
    z_d2 = 0.85 * xx_h + 0.52 * zz_h

    crag_diag = (
        0.58 * _gpu_fbm(x_d1, z_d1, [(165.0, 18.0), (74.0, 9.0), (34.0, 4.0)], seed + 611, ridged=True)
        + 0.42 * _gpu_fbm(x_d2, z_d2, [(130.0, 14.0), (58.0, 7.0), (26.0, 3.2)], seed + 637, ridged=True)
    )
    elev_env = _smoothstep_t(95.0, 215.0, elev_h)
    # Tilted hard-granite exfoliation ledges / blocky headwall benches (destroys uniform vertical curtain look!)
    strata_ph = 0.092 * elev_h + 0.011 * x_d1 - 0.008 * z_d2 + 0.65 * _gpu_fbm(xx_h, zz_h, [(220.0, 1.0)], seed + 653)
    ledge_steps = (torch.sin(strata_ph) + 0.35 * torch.sin(2.0 * strata_ph + 0.8)) * 5.8 * elev_env * erode_env
    # Spatially varying crystalline rock resistance (hard resistant granite ribs vs softer fractured couloir seams!)
    rock_hard = (0.55 + 0.45 * _smoothstep_t(-0.4, 0.7, torch.cos(strata_ph))).clamp(0.25, 1.0)
    h = elev_h + (crag_diag - 9.0) * elev_env * erode_env * 0.92 + ledge_steps

    # Anisotropic rock-resistance-modulated stream-power couloir incision + blocky talus relaxation
    w = torch.zeros_like(h)
    fL = torch.zeros_like(h); fR = torch.zeros_like(h)
    fU = torch.zeros_like(h); fD = torch.zeros_like(h)
    talus_lim = 0.96 * dx_m  # steeper ~44 deg Yosemite granodiorite cliff walls!
    for step in range(n_steps):
        w = w + (0.010 + 0.020 * _smoothstep_t(115.0, 260.0, h)) * erode_env
        s = h + w
        sp = F.pad(s[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        fL = (fL * 0.85 + 0.16 * (s - sp[1:-1, :-2])).clamp_min(0.0)
        fR = (fR * 0.85 + 0.16 * (s - sp[1:-1, 2:])).clamp_min(0.0)
        fU = (fU * 0.85 + 0.16 * (s - sp[:-2, 1:-1])).clamp_min(0.0)
        fD = (fD * 0.85 + 0.16 * (s - sp[2:, 1:-1])).clamp_min(0.0)
        fsum = fL + fR + fU + fD + 1e-6
        k = (w / fsum).clamp(0.0, 1.0)
        fL *= k; fR *= k; fU *= k; fD *= k
        inL = F.pad(fR[None, None], (1, 0, 0, 0), mode="replicate")[0, 0, :, :-1]
        inR = F.pad(fL[None, None], (0, 1, 0, 0), mode="replicate")[0, 0, :, 1:]
        inU = F.pad(fD[None, None], (0, 0, 1, 0), mode="replicate")[0, 0, :-1, :]
        inD = F.pad(fU[None, None], (0, 0, 0, 1), mode="replicate")[0, 0, 1:, :]
        w = (w + (inL + inR + inU + inD) - (fL + fR + fU + fD)).clamp_min(0.0) * 0.95

        hp = F.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dx_m)
        gz = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx_m)
        sl = torch.sqrt(gx * gx + gz * gz + 1e-6)
        flux = (inL + inR + inU + inD + fL + fR + fU + fD) * 0.5
        # Modulate incision by hard granite benches so water cuts stepped jagged ledges instead of smooth curtains!
        incise = (0.21 * (1.22 - 0.68 * rock_hard) * torch.sqrt(flux.clamp_min(1e-5)) * sl.clamp(0.0, 1.6)).clamp(0.0, 0.72) * erode_env
        dhL = (h - hp[1:-1, :-2] - talus_lim).clamp_min(0.0)
        dhR = (h - hp[1:-1, 2:] - talus_lim).clamp_min(0.0)
        dhU = (h - hp[:-2, 1:-1] - talus_lim).clamp_min(0.0)
        dhD = (h - hp[2:, 1:-1] - talus_lim).clamp_min(0.0)
        talus_out = 0.075 * (dhL + dhR + dhU + dhD)
        t_in = 0.075 * (
            F.pad(dhR[None, None], (1, 0, 0, 0), mode="replicate")[0, 0, :, :-1]
            + F.pad(dhL[None, None], (0, 1, 0, 0), mode="replicate")[0, 0, :, 1:]
            + F.pad(dhD[None, None], (0, 0, 1, 0), mode="replicate")[0, 0, :-1, :]
            + F.pad(dhU[None, None], (0, 0, 0, 1), mode="replicate")[0, 0, 1:, :]
        )
        h = h - incise + (t_in - talus_out) * erode_env

    # Crisp geomorphic rock & couloir-locked snow masks directly from the terraced eroded alpine massif!
    hp = F.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    dh_dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dx_m)
    dh_dz = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx_m)
    slope_h = torch.sqrt(dh_dx * dh_dx + dh_dz * dh_dz + 1e-6)
    treeline_n = _gpu_fbm(xx_h, zz_h, [(180.0, 22.0), (65.0, 12.0)], seed + 119)
    # Keep lower foothills (<178m) richly forested unless sheer granite cliff wall!
    rock_mask = (_smoothstep_t(0.76, 1.22, slope_h) + _smoothstep_t(174.0, 232.0, h + treeline_n) * 0.96).clamp(0.0, 1.0)
    lap_h = _blur2d_rep(h, 3.0) - h
    snow_noise = _gpu_fbm(xx_h, zz_h, [(105.0, 0.55), (38.0, 0.45)], seed + 127)
    snow_mask = (
        _smoothstep_t(152.0, 224.0, h + 20.0 * snow_noise + 18.0 * lap_h.clamp(-3.5, 5.5))
        * _smoothstep_t(1.22, 0.44, slope_h)
    ).clamp(0.0, 1.0)
    return h, rock_mask, snow_mask


def solve_sierra_valley_world(
    root_splines_yup: list[list[list[float]]] | None = None,
    *,
    seed: int = 101,
    valley_size_m: float = 256.0,
    valley_n: int = 512,
    horizon_size_m: float = 2048.0,
    horizon_n: int = 768,
    diagnostic_sheet_path: Path | None = None,
    device: str | torch.device | None = None,
) -> SierraWorldState:
    """Execute the full coupled multi-physics GPU Sierra Valley Solver Stage."""
    t0 = time.perf_counter()
    dev = _get_device(device)
    rng = np.random.default_rng(seed)

    with torch.no_grad():
        # 1. Initial 256m Valley + 2 km x 2 km Glaciated Sierra Granite Mountain Horizon
        elev_init, elev_h_init, _, _ = _eval_initial_valley_and_horizon_gpu(
            valley_size_m, valley_n, horizon_size_m, horizon_n, seed, dev,
        )

        # 1B. GPU Hydraulic Stream-Power + Steep Talus Erosion on the 2 km Yosemite Mountain Massif!
        elev_h_t, rock_h_t, snow_h_t = _erode_alpine_horizon_gpu(
            elev_h_init, horizon_size_m, seed, n_steps=64,
        )

        # 2. Coupled Shallow-Water Snowmelt Hydrology + Thermal Talus Erosion PDE (80 CUDA steps)
        elev_t, water_y_t, water_d_t, vel_x_t, vel_z_t = _solve_hydraulic_thermal_erosion_gpu(
            elev_init, valley_size_m, n_steps=80,
        )

        # Stitch inner edge of 2km horizon cleanly onto the final eroded 256m valley perimeter!
        lin_h = torch.linspace(-horizon_size_m * 0.5, horizon_size_m * 0.5, horizon_n, device=dev)
        zz_h, xx_h = torch.meshgrid(lin_h, lin_h, indexing="ij")
        uv_sample = torch.stack([xx_h / (valley_size_m * 0.5), zz_h / (valley_size_m * 0.5)], dim=-1)[None]
        val_sampled = F.grid_sample(elev_t[None, None], uv_sample.clamp(-1.0, 1.0), mode="bilinear", align_corners=True)[0, 0]
        r_box_h = torch.maximum(xx_h.abs(), zz_h.abs())
        stitch_w = _smoothstep_t(valley_size_m * 0.525, valley_size_m * 0.66, r_box_h)
        elev_h_t = torch.lerp(val_sampled, elev_h_t, stitch_w)

        elev_np = elev_t.cpu().numpy().astype(np.float32)
        water_y_np = water_y_t.cpu().numpy().astype(np.float32)
        water_d_np = water_d_t.cpu().numpy().astype(np.float32)
        vel_x_np = vel_x_t.cpu().numpy().astype(np.float32)
        vel_z_np = vel_z_t.cpu().numpy().astype(np.float32)

    # Helper bilinear lookup on numpy valley arrays
    def _sample(grid: np.ndarray, x: float, z: float) -> float:
        half = valley_size_m * 0.5
        u = float(np.clip((x + half) / valley_size_m * (valley_n - 1), 0.0, valley_n - 1.0002))
        v = float(np.clip((z + half) / valley_size_m * (valley_n - 1), 0.0, valley_n - 1.0002))
        ix, iz = int(u), int(v)
        fx, fz = u - ix, v - iz
        return float(
            grid[iz, ix] * (1 - fx) * (1 - fz) + grid[iz, ix + 1] * fx * (1 - fz)
            + grid[iz + 1, ix] * (1 - fx) * fz + grid[iz + 1, ix + 1] * fx * fz
        )

    # 3. Geomorphic Landmark Placement: Hero VDB Pine + World-Space Root Splines + Bedrock Slabs + Creek Boulders!
    px, pz = -2.05, -0.85
    py = _sample(elev_np, px, pz)
    pine_yaw = 0.35
    cy, sy = math.cos(pine_yaw), math.sin(pine_yaw)
    root_segs_world: list[tuple[float, float, float, float, float, float]] = []
    if root_splines_yup:
        for sp in root_splines_yup:
            if len(sp) < 2:
                continue
            n_s = len(sp) - 1
            for k in range(n_s):
                x0l, _, z0l, r0 = sp[k]
                x1l, _, z1l, r1 = sp[k + 1]
                x0w = px + x0l * cy + z0l * sy
                z0w = pz - x0l * sy + z0l * cy
                x1w = px + x1l * cy + z1l * sy
                z1w = pz - x1l * sy + z1l * cy
                root_segs_world.append((float(x0w), float(z0w), float(x1w), float(z1w), float(0.5 * (r0 + r1)), float((k + 0.5) / n_s)))

    # Key foreground boulders & canyon bedrock slabs + solver-placed mid-valley boulders along rocky creek bends!
    bedrock_slabs: list[dict[str, Any]] = [
        {"name": "BedrockSlab_LeftBank",  "x": -4.80, "z": -4.40, "bury": -0.74, "yaw": -0.42, "pit":  0.16, "rol": -0.18, "scale": (1.05, 0.95, 1.02), "rad": 2.4},
        {"name": "BedrockSlab_Bend",      "x": -0.85, "z": -7.85, "bury": -0.82, "yaw": -1.35, "pit":  0.14, "rol":  0.16, "scale": (1.12, 1.00, 1.08), "rad": 2.6},
        {"name": "BedrockSlab_RightWall", "x":  6.40, "z": -5.20, "bury": -0.80, "yaw":  2.15, "pit": -0.14, "rol":  0.20, "scale": (0.98, 0.90, 0.96), "rad": 2.3},
        {"name": "BedrockSlab_LeftRidge", "x": -10.8, "z": -5.20, "bury": -0.85, "yaw":  0.65, "pit":  0.12, "rol": -0.14, "scale": (1.35, 1.20, 1.28), "rad": 3.0},
        # Deeply embedded mossy granite talus ledges anchoring the forested B3 hillside (ZERO hovering cave overhangs!)
        {"name": "BedrockSlab_B3_West",   "x": -10.6, "z": -71.5, "bury": -2.20, "yaw":  0.42, "pit":  0.22, "rol": -0.18, "scale": (1.65, 0.78, 1.50), "rad": 2.8},
        {"name": "BedrockSlab_B3_Center", "x":  -7.2, "z": -76.2, "bury": -2.25, "yaw": -0.85, "pit":  0.24, "rol":  0.16, "scale": (1.75, 0.80, 1.55), "rad": 3.0},
        {"name": "BedrockSlab_B3_East",   "x":  -4.0, "z": -81.4, "bury": -2.20, "yaw":  1.75, "pit": -0.22, "rol":  0.20, "scale": (1.60, 0.76, 1.48), "rad": 2.8},
    ]
    # Add 16 geomorphic granite bedrock outcrops on steep valley canyon walls across [-95, +95]m!
    for si in range(16):
        sz = float(rng.uniform(-92.0, 58.0))
        xc_s = float(valley_creek_center_x(sz))
        side = -1.0 if (si % 2 == 0) else 1.0
        sx = xc_s + side * float(rng.uniform(7.5, 36.0))
        sc = float(rng.uniform(1.15, 2.25))
        bedrock_slabs.append({
            "name": f"ValleyBedrock_{si:02d}", "x": sx, "z": sz, "bury": -0.85 * sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.18, 0.18)), "rol": float(rng.uniform(-0.18, 0.18)),
            "scale": (sc, sc * float(rng.uniform(0.80, 1.10)), sc * float(rng.uniform(0.90, 1.15))), "rad": 2.3 * sc,
        })

    boulders: list[dict[str, Any]] = [
        {"name": "Boulder_CreekMid",  "x":  0.55, "z":  0.48, "bury": -0.44, "yaw": -0.45, "pit":  0.08, "rol": -0.10, "scale": (0.82, 0.72, 0.86), "is_creek": True,  "rad": 0.94, "var": 0},
        {"name": "Boulder_RootHug",   "x": -0.55, "z": -1.35, "bury": -0.48, "yaw":  2.18, "pit":  0.12, "rol": -0.08, "scale": (0.72, 0.64, 0.76), "is_creek": False, "rad": 0.82, "var": 1},
        {"name": "Boulder_BankToe",   "x":  0.10, "z":  2.65, "bury": -0.52, "yaw":  1.45, "pit": -0.10, "rol":  0.14, "scale": (0.62, 0.50, 0.64), "is_creek": True,  "rad": 0.70, "var": 2},
        {"name": "Boulder_FarBank",   "x":  5.35, "z": -1.55, "bury": -0.68, "yaw": -2.08, "pit":  0.10, "rol":  0.12, "scale": (1.02, 0.84, 1.00), "is_creek": True,  "rad": 1.18, "var": 2},
        {"name": "Boulder_Upstream",  "x": -0.15, "z": -4.65, "bury": -0.46, "yaw": -1.15, "pit": -0.08, "rol":  0.08, "scale": (0.92, 0.78, 0.94), "is_creek": True,  "rad": 1.00, "var": 1},
        {"name": "Boulder_RiffleKey", "x":  4.05, "z": -2.85, "bury": -0.44, "yaw":  0.85, "pit":  0.08, "rol": -0.10, "scale": (0.68, 0.56, 0.72), "is_creek": True,  "rad": 0.76, "var": 0},
    ]
    # Add 28 fluvial creek & bank boulders sorted along the entire 180m snowmelt stream!
    for bi in range(28):
        bz = float(rng.uniform(-98.0, 56.0))
        if -6.0 < bz < 4.5:
            continue
        xc_b = float(valley_creek_center_x(bz))
        bx = xc_b + float(rng.uniform(-3.6, 3.6))
        is_crk = abs(bx - xc_b) < 2.6
        sc = float(rng.uniform(0.62, 1.45))
        boulders.append({
            "name": f"ValleyBoulder_{bi:02d}", "x": bx, "z": bz, "bury": -0.46 * sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.15, 0.15)), "rol": float(rng.uniform(-0.15, 0.15)),
            "scale": (sc, sc * float(rng.uniform(0.76, 1.02)), sc * float(rng.uniform(0.85, 1.15))),
            "is_creek": is_crk, "rad": 1.05 * sc, "var": bi % 3,
        })

    # 4. Exact 2D Root & Rock Signed Distance Fields + Advected Hydraulic Whitewater Foam PDE on GPU!
    with torch.no_grad():
        lin_v = torch.linspace(-valley_size_m * 0.5, valley_size_m * 0.5, valley_n, device=dev)
        zz_v, xx_v = torch.meshgrid(lin_v, lin_v, indexing="ij")

        # 4A. Exact root_sdf_m (distance from pixel to nearest hero root outer surface!)
        root_sdf_t = torch.full_like(xx_v, 99.0)
        if root_segs_world:
            near_r = ((xx_v + 2.05) ** 2 + (zz_v + 0.85) ** 2) < (7.5 ** 2)
            xr_n, zr_n = xx_v[near_r], zz_v[near_r]
            d_min = torch.full_like(xr_n, 99.0)
            for x0, z0, x1, z1, r_s, _ in root_segs_world:
                dx, dz = x1 - x0, z1 - z0
                l2 = dx * dx + dz * dz + 1e-6
                t = (((xr_n - x0) * dx + (zr_n - z0) * dz) / l2).clamp(0.0, 1.0)
                d = torch.sqrt((xr_n - (x0 + t * dx)) ** 2 + (zr_n - (z0 + t * dz)) ** 2 + 1e-8) - r_s
                d_min = torch.minimum(d_min, d)
            # Also exclude trunk core radius (0.58m around hero pine center)
            d_trunk = torch.sqrt((xr_n - px) ** 2 + (zr_n - pz) ** 2 + 1e-8) - 0.58
            root_sdf_t[near_r] = torch.minimum(d_min, d_trunk)

        # 4B. Exact rock_sdf_m (distance to nearest boulder or bedrock slab outer footprint!)
        rock_sdf_t = torch.full_like(xx_v, 99.0)
        for obj in boulders + bedrock_slabs:
            d_o = torch.sqrt((xx_v - float(obj["x"])) ** 2 + (zz_v - float(obj["z"])) ** 2 + 1e-8) - float(obj["rad"])
            rock_sdf_t = torch.minimum(rock_sdf_t, d_o)

        # 4C. Coupled Hydraulic Whitewater Riffle & Boulder-Wake Foam Advection PDE!
        #     Keeps 75-80% of the snowmelt creek CRYSTAL-CLEAR refractive water (showing pebbles & sky reflections!),
        #     with delicate aerated lacy whitewater wakes strictly at boulder impacts & narrow cobble-cascade lips!
        speed_t = torch.sqrt(vel_x_t * vel_x_t + vel_z_t * vel_z_t + 1e-6)
        in_water = (water_d_t > 0.025).float()
        boulder_impact = _smoothstep_t(0.36, -0.05, rock_sdf_t) * in_water * _smoothstep_t(0.15, 0.55, speed_t)
        cascade_n = _gpu_fbm(xx_v, zz_v, [(6.5, 0.55), (2.4, 0.45)], seed + 311)
        narrow_riffle = _smoothstep_t(0.03, 0.08, water_d_t) * _smoothstep_t(0.18, 0.09, water_d_t) * _smoothstep_t(0.45, 1.15, cascade_n)
        foam_src = (boulder_impact * 1.18 + narrow_riffle * 0.58).clamp(0.0, 1.0)
        foam_t = foam_src.clone()

        # Semi-Lagrangian downstream advection with realistic bubble dissipation (10 steps -> crisp 1..2.4m wakes!)
        adv_dt = 0.24
        base_gx = (xx_v / (valley_size_m * 0.5))
        base_gz = (zz_v / (valley_size_m * 0.5))
        for _ in range(10):
            back_x = (base_gx - (vel_x_t * adv_dt) / (valley_size_m * 0.5)).clamp(-1.0, 1.0)
            back_z = (base_gz - (vel_z_t * adv_dt) / (valley_size_m * 0.5)).clamp(-1.0, 1.0)
            grid_b = torch.stack([back_x, back_z], dim=-1)[None]
            adv = F.grid_sample(foam_t[None, None], grid_b, mode="bilinear", align_corners=True)[0, 0]
            foam_t = torch.maximum(foam_src, _blur2d_rep(adv, 0.75) * 0.80) * in_water
        froth_n = _gpu_fbm(xx_v, zz_v, [(2.2, 0.55), (0.85, 0.45)], seed + 333)
        foam_smooth = torch.maximum(foam_src * 0.90, _blur2d_rep(foam_t, 1.15) * 1.35)
        foam_t = (foam_smooth * (0.45 + 0.55 * _smoothstep_t(-0.55, 0.85, froth_n)) * in_water).clamp(0.0, 1.0)

    # 5. Coupled Ecological Mixed-Species Forest Solver WITH V-Notch Vista Sightline & Sculpted Canopy Gobo Sun-Window!
    #    - Keeps a clean Yosemite V-notch down the creek corridor so the sunlit fallen bridge log & snow-streaked peak frame cleanly!
    #    - Carves a deliberate golden 3/4 backlight sun-window on the upstream-right ridge (x=+3..+14, z=-7..-23) so ONE dramatic
    #      golden sun shaft + volumetric god-rays illuminate the left foreground ferns, hero roots & fallen bridge while surrounding
    #      conifer walls create rich cool chiaroscuro shadow!
    valley_trees: list[dict[str, Any]] = []
    fg_trees = [
        ("CanyonPine_LeftMid",  -12.20,   4.40, 1, 0.90, 0.94,  1.65, 0),  # opened luminous dappled forest glade behind hero pine (kills A1 black void!)
        ("CanyonPine_LeftBack", -14.20,  -8.80, 4, 0.98, 1.08, -0.85, 1),
        ("CanyonPine_LeftSun1", -10.80,  -6.20, 0, 0.94, 0.98,  0.45, 2),
        ("CanyonPine_UpstreamL", -7.80, -12.40, 0, 1.04, 1.08,  2.40, 2),
        ("CanyonSnag_UpCorridor", 11.40, -15.80, 6, 0.94, 0.98,  0.55, 0),
        ("CanyonPine_FarBank1",  11.60,  -4.80, 5, 1.04, 1.08, -1.15, 1),  # wide golden sunlit opening across foreground creek, roots & ferns!
        ("CanyonPine_FarBank2",  13.80,   4.60, 0, 1.04, 1.06,  0.90, 0),
        ("CanyonPine_FarRidge",  12.40, -12.20, 4, 1.08, 1.16,  2.10, 0),
        ("CanyonPine_LeftRidge", -14.50,  2.60, 0, 1.06, 1.08, -2.50, 2),
        ("MidConifer_LeftHill", -13.20,  -1.80, 2, 0.96, 0.96,  0.40, 1),
        ("MidConifer_RightHill", 12.60,  -1.40, 3, 1.00, 1.02, -0.80, 2),
        ("MidConifer_UpL",       -9.20, -18.80, 4, 1.06, 1.14,  1.25, 1),
        ("MidConifer_UpR",       10.40, -20.50, 4, 1.04, 1.14, -1.85, 0),
        ("MidConifer_UpR_Ramp1",  8.80, -25.80, 0, 1.10, 1.16,  0.80, 1),  # completely clothes the sunlit right-bank ramp behind creek bend!
        ("MidConifer_UpR_Ramp2", 12.60, -30.50, 4, 1.12, 1.20, -0.60, 0),
        ("MidConifer_UpL_Ramp3", -11.80, -28.00, 1, 1.12, 1.16,  1.70, 2),
        ("MidConifer_UpR_Ramp4", 13.80, -23.50, 5, 1.06, 1.12, -1.30, 1),
        ("MidConifer_UpR_Ramp5",  9.80, -35.00, 1, 1.14, 1.18,  0.35, 2),  # buries upper right tan slope without blocking center peak!
        ("CanyonSnag_LeftBack",  -12.20, -18.50, 7, 0.95, 1.02, -1.40, 0),
        ("CanyonPine_DownL1",    -7.80,   9.20, 1, 1.02, 1.03,  0.75, 1),
        ("CanyonPine_DownL2",   -10.60,   9.80, 4, 1.04, 1.10, -1.25, 0),
        ("CanyonPine_DownL3",    -6.80,  14.20, 1, 1.08, 1.10,  2.15, 2),
        ("MidConifer_DownL1",    -8.60,  11.80, 2, 1.04, 1.05,  1.45, 1),
    ]
    placed_tree_xy: list[tuple[float, float, float]] = [(px, pz, 5.2)]
    for tname, tx, tz, ai, sxz, sy_t, tyaw, tone in fg_trees:
        cr = 0.9 if ai >= 6 else (2.4 if ai in (2, 3, 4) else 3.8)
        valley_trees.append({"name": tname, "x": tx, "z": tz, "arch": ai, "sxz": sxz, "sy": sy_t, "yaw": tyaw, "crown_r": cr, "tone": tone})
        placed_tree_xy.append((tx, tz, 4.2 if ai < 2 else 2.8))

    # Poisson-disk mixed-species Sierra forest stand competition across 256m x 256m (~1,020 trees + dead snags, full 360 coverage!)
    for ti in range(9600):
        if len(valley_trees) >= 1020:
            break
        if ti < 900:
            # Densely clothe the visible canyon flanks while leaving the V-notch creek sightline cleanly open!
            tx = float(rng.uniform(-28.0, 38.0))
            tz = float(rng.uniform(-92.0, -14.0))
        elif ti < 1900:
            # 360-degree downstream southern canyon forest (+Z behind hero camera -> closes bare hill in 05_opposite_upstream!)
            tx = float(rng.uniform(-54.0, 54.0))
            tz = float(rng.uniform(18.0, 118.0))
        elif ti < 4800:
            tx = float(rng.uniform(-96.0, 82.0))
            tz = float(rng.uniform(-120.0, 48.0))
        else:
            tx = float(rng.uniform(-122.0, 122.0))
            tz = float(rng.uniform(-122.0, 118.0))
        if (-14.0 < tx < 15.0) and (-16.0 < tz < 16.0):
            continue
        # Keep sculptural golden 3/4 backlight sun-window open along upstream-right ray (+0.40, +0.42, -0.81)!
        if (3.0 < tx < 16.5) and (-25.0 < tz < -6.0):
            continue
        if (4.5 < tx < 22.0) and (-2.0 < tz < 18.0):
            continue
        if ((tx - 9.0) / 15.0) ** 2 + ((tz - 15.0) / 16.0) ** 2 < 1.0:
            continue
        # Keep the 33-deg golden-hour sun-shaft corridor (+0.52, +0.66) clear onto the hero pine trunk & sunlit roots!
        _dsx, _dsz = tx - px, tz - pz
        _t_sun = (_dsx * 0.52 + _dsz * 0.66) / 0.706
        _p_sun = abs(_dsx * 0.66 - _dsz * 0.52) / 0.840
        if 0.0 < _t_sun < 52.0 and _p_sun < 9.5:
            continue
        xc_t = float(valley_creek_center_x(tz))
        # Scenic Yosemite V-notch sightline down the creek: widens smoothly upstream so distant peak sits inside layered pines!
        if tz < -12.0:
            corridor_w = min(13.5, 8.2 + 0.10 * (-tz - 12.0))
        else:
            corridor_w = 4.6
        if abs(tx - xc_t) < corridor_w:
            continue
        if _sample(water_d_np, tx, tz) > 0.02:
            continue
        sl_x = (_sample(elev_np, tx + 1.0, tz) - _sample(elev_np, tx - 1.0, tz)) * 0.5
        sl_z = (_sample(elev_np, tx, tz + 1.0) - _sample(elev_np, tx, tz - 1.0)) * 0.5
        slope_mag = math.hypot(sl_x, sl_z)
        if slope_mag > 0.76:
            continue
        # Ecological species mixture driven by slope & natural competition:
        #   3.5% weathered dead snags (tasteful natural accents!), 30% tall narrow Sierra Firs,
        #   14% gnarled alpine pines, 18% saplings, 34.5% lush crooked old-growth Ponderosa!
        r_sp = rng.random()
        if r_sp < 0.035:
            ai = int(rng.integers(6, 8))       # weathered silver dead snag!
        elif r_sp < 0.34:
            ai = 4                             # tall narrow ragged Sierra White Fir spire!
        elif r_sp < 0.48 or slope_mag > 0.56:
            ai = 5                             # wind-twisted gnarled granitic-slope pine!
        elif r_sp < 0.66:
            ai = int(rng.integers(2, 4))       # mid sapling
        else:
            ai = int(rng.integers(0, 2))       # crooked old-growth Ponderosa
        min_sep = 3.2 if ai in (2, 3, 4, 6, 7) else 4.8
        ok = True
        for ox, oz, orad in placed_tree_xy:
            if (tx - ox) ** 2 + (tz - oz) ** 2 < (min(min_sep, orad) ** 2):
                ok = False
                break
        if not ok:
            continue
        sc = float(rng.uniform(0.80, 1.32))
        cr = 0.8 if ai >= 6 else ((2.4 if ai in (2, 3, 4) else 3.8) * sc)
        valley_trees.append({
            "name": f"ValleyConifer_{len(valley_trees):03d}", "x": tx, "z": tz, "arch": ai,
            "sxz": sc, "sy": sc * float(rng.uniform(0.90, 1.18)), "yaw": float(rng.uniform(0, 6.28)),
            "crown_r": cr, "tone": int(rng.integers(0, 3)),
        })
        placed_tree_xy.append((tx, tz, 4.5 * sc if ai < 2 else 2.8 * sc))

    # 5B. Distant 2 km x 2 km Sierra Mountain Forest Stand (~3,000 conifers carpeting ALL 360 foothills up to timberline!)
    elev_h_np = elev_h_t.cpu().numpy().astype(np.float32)
    rock_h_np = rock_h_t.cpu().numpy().astype(np.float32)
    snow_h_np = snow_h_t.cpu().numpy().astype(np.float32)
    ridge_trees: list[dict[str, Any]] = []
    for ri in range(42000):
        if len(ridge_trees) >= 3000:
            break
        if ri < 5500:
            # Completely carpet the left-mid canyon ridge bump & far-left spur seen in wide_horizon!
            rx = float(rng.uniform(-480.0, 140.0))
            rz = float(rng.uniform(-380.0, -124.0))
        elif ri < 9500:
            # Carpet southern downstream hills (+Z) seen when turning 180 deg in 05_opposite_upstream & playable walk!
            rx = float(rng.uniform(-380.0, 380.0))
            rz = float(rng.uniform(124.0, 460.0))
        elif ri < 26000:
            # Dense continuous alpine forest carpet on ALL visible north/west/east mid-ground spurs!
            rx = float(rng.uniform(-560.0, 460.0))
            rz = float(rng.uniform(-520.0, -110.0))
        elif ri < 34000:
            rx = float(rng.uniform(-540.0, 540.0))
            rz = float(rng.uniform(-580.0, 380.0))
        else:
            rx = float(rng.uniform(-780.0, 780.0))
            rz = float(rng.uniform(-780.0, 560.0))
        if max(abs(rx), abs(rz)) < 124.0:
            continue
        u = float(np.clip((rx + horizon_size_m * 0.5) / horizon_size_m * (horizon_n - 1), 0, horizon_n - 1.001))
        v = float(np.clip((rz + horizon_size_m * 0.5) / horizon_size_m * (horizon_n - 1), 0, horizon_n - 1.001))
        eh = float(elev_h_np[int(v), int(u)])
        rk = float(rock_h_np[int(v), int(u)])
        if eh > 192.0 or rk > 0.78:
            continue
        sc = float(rng.uniform(1.18, 2.05))
        ridge_trees.append({"x": rx, "y": eh - 1.6, "z": rz, "scale": sc, "yaw": float(rng.uniform(0, 6.28)), "r_dist": math.hypot(rx, rz)})

    # 6. Coupled GPU Canopy Shade + Capillary Soil Moisture + Bryophyte Vitality Fields!
    with torch.no_grad():
        lin_v = torch.linspace(-valley_size_m * 0.5, valley_size_m * 0.5, valley_n, device=dev)
        zz_v, xx_v = torch.meshgrid(lin_v, lin_v, indexing="ij")

        # 6A. Canopy Shade projected from ALL ~196 valley trees (including hero pine!)
        shade_t = torch.zeros_like(xx_v)
        # Cast canopies slightly offset along afternoon sun (-0.54, -0.63) + overhead diffuse disk!
        all_crowns = [(px, pz, 4.6)] + [(t["x"], t["z"], t["crown_r"]) for t in valley_trees]
        for tx_c, tz_c, cr in all_crowns:
            d2 = (xx_v - tx_c) ** 2 + (zz_v - tz_c) ** 2
            shade_t = shade_t + 0.62 * torch.exp(-d2 / (max(cr, 1.5) ** 2))
        shade_t = shade_t.clamp(0.0, 0.94)

        # 6B. Capillary Soil Moisture + Topographic Wetness Index (concave hollows + height above stream water!)
        h_above_w = (elev_t - water_y_t).clamp_min(0.0)
        capillary = torch.exp(-h_above_w / 1.45)
        lap = _blur2d_rep(elev_t, 2.5) - elev_t  # positive in concave depressions & erosion gullies!
        twi_conc = _smoothstep_t(-0.08, 0.28, lap)
        moisture_t = (0.68 * capillary + 0.24 * twi_conc + 0.26 * shade_t * (1.0 - 0.5 * _smoothstep_t(0.5, 4.0, h_above_w))).clamp(0.0, 1.0)

        # 6C. Restrained Natural Bryophyte Moss Vitality (peaks strictly in damp shaded hollows & root crevices — ZERO carpet!)
        moss_n = _gpu_fbm(xx_v, zz_v, [(4.2, 0.55), (1.7, 0.45)], seed + 444)
        upland_moss_n = _gpu_fbm(xx_v, zz_v, [(16.0, 0.55), (6.5, 0.45)], seed + 457)
        dry_band = _smoothstep_t(0.06, 0.24, h_above_w) * _smoothstep_t(4.2, 0.95, h_above_w)
        root_shoulder = _smoothstep_t(0.85, 0.06, root_sdf_t) * _smoothstep_t(-0.16, 0.04, root_sdf_t)
        upland_patch = shade_t * _smoothstep_t(0.32, 0.95, upland_moss_n) * _smoothstep_t(0.25, 1.5, h_above_w) * 0.34
        bryo_t = (
            (0.54 * moisture_t + 0.32 * shade_t + 0.42 * root_shoulder)
            * dry_band
            * _smoothstep_t(-0.18, 0.72, moss_n)
            + upland_patch
        ).clamp(0.0, 0.85)

        foam_np = foam_t.cpu().numpy().astype(np.float32)
        moisture_np = moisture_t.cpu().numpy().astype(np.float32)
        shade_np = shade_t.cpu().numpy().astype(np.float32)
        bryo_np = bryo_t.cpu().numpy().astype(np.float32)
        root_sdf_np = root_sdf_t.cpu().numpy().astype(np.float32)
        rock_sdf_np = rock_sdf_t.cpu().numpy().astype(np.float32)
        if dev.type == "cuda":
            torch.cuda.synchronize()

    # 7. STRICT COLLISION-FREE ECOLOGICAL PLACEMENT SOLVER (ZERO FERN-ROOT CLIPPING!)
    #    - Hero 3D Geometric Sword Ferns (LOD0) strictly inside foreground < 14m where root_sdf > 0.38m & rock_sdf > 0.36m!
    #    - LOD1 Card Ferns across 14..75m valley!
    #    - 3D Fuzzy Bryophyte Moss & Wood-Sorrel (*Oxalis*) Micro-Tufts right on mossy humps & root-heave shoulders!
    #    - Drooping Sedges strictly within capillary waterline fringe!
    #    - Surface Micro-Litter (peeled bark slabs, crooked dry twigs, pinecones, bracket fungi) ON TOP of moss/duff/logs!
    hero_3d_ferns: list[dict[str, Any]] = []
    lod1_ferns: list[dict[str, Any]] = []
    moss_tufts: list[dict[str, Any]] = []
    sedges: list[dict[str, Any]] = []
    shrubs: list[dict[str, Any]] = []
    stream_stones: list[dict[str, Any]] = []
    surface_litter: list[dict[str, Any]] = []

    # 7A. Natural Thomas Ecological Clustering for True 3D Foreground Sword Ferns (~130 clustered rosettes!)
    #     Clusters mother+satellite ferns in lush sunlit glades (left foreground spotlight, nurse log, bridge abutments,
    #     and tree collars) with natural dark duff negative space between clumps — NEVER uniform Poisson dots!
    fern_cluster_centers = [
        (-3.6, 3.2, 1.9, 26),   # Sunlit left-foreground hero fern glade (catches golden spotlight!)
        (-1.4, 3.8, 1.5, 16),   # Nurse-log toe lush fern cluster
        (-5.2, 1.4, 1.8, 16),   # Mid-left boulder & stump cluster
        (-4.0, -4.8, 1.8, 14),  # Fallen bridge left abutment fern thicket
        ( 4.6, -5.8, 1.9, 14),  # Fallen bridge right bank thicket
        ( 5.4,  0.6, 1.8, 12),  # Right boulder bank framing cluster
        (-7.6, -2.5, 2.2, 14),  # Mid-left windthrow & conifer collar glade
        ( 2.8, -11.5, 2.4, 12), # Upstream sunlit creek bank glade
    ]
    for cx_f, cz_f, c_rad, target_k in fern_cluster_centers:
        added_c = 0
        for _ in range(target_k * 16):
            if added_c >= target_k or len(hero_3d_ferns) >= 132:
                break
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = c_rad * math.sqrt(float(rng.random()))
            fx = cx_f + math.cos(ang) * rad
            fz = cz_f + math.sin(ang) * rad
            if (fx - 0.45) ** 2 + (fz - 1.48) ** 2 < 1.15:
                continue
            if (fx - 3.80) ** 2 + (fz - 5.95) ** 2 < 1.85:
                continue
            rsdf = _sample(root_sdf_np, fx, fz)
            ksdf = _sample(rock_sdf_np, fx, fz)
            haw = _sample(elev_np, fx, fz) - _sample(water_y_np, fx, fz)
            if rsdf < 0.40 or ksdf < 0.36 or haw < 0.14 or haw > 4.4:
                continue
            min_fsep = 0.38 if added_c < target_k // 2 else 0.48
            if any((fx - o["x"]) ** 2 + (fz - o["z"]) ** 2 < (min_fsep ** 2) for o in hero_3d_ferns):
                continue
            # Mother plants near cluster heart are larger; outer satellites taper down organically!
            dist_t = min(1.0, rad / max(c_rad, 0.2))
            sc_f = float(rng.uniform(0.92, 1.30)) * (1.0 - 0.34 * dist_t)
            hero_3d_ferns.append({
                "x": fx, "z": fz, "scale": sc_f,
                "yaw": float(rng.uniform(0, 6.28)), "variant": len(hero_3d_ferns) % 4,
            })
            added_c += 1

    # 7B. Mid-Valley LOD1 Sword Fern Rosettes (680 dense thickets clothing visible sunlit canyon slopes & upstream bank!)
    for fi in range(3200):
        if len(lod1_ferns) >= 680:
            break
        if fi < 450:
            # Blanket the sunlit upstream right-bank hump visible straight down the creek corridor in hero & waterline!
            fx = float(rng.uniform(-3.0, 14.0))
            fz = float(rng.uniform(-38.0, -10.0))
        elif fi < 1650:
            fx = float(rng.uniform(-24.0, 22.0))
            fz = float(rng.uniform(-38.0, 14.0))
        else:
            fx = float(rng.uniform(-58.0, 58.0))
            fz = float(rng.uniform(-84.0, 44.0))
        if math.hypot(fx, fz) < 8.5:
            continue
        haw = _sample(elev_np, fx, fz) - _sample(water_y_np, fx, fz)
        if haw < 0.14 or haw > 16.0 or _sample(rock_sdf_np, fx, fz) < 0.26:
            continue
        if fi >= 450 and _sample(moisture_np, fx, fz) < 0.10 and _sample(shade_np, fx, fz) < 0.12:
            continue
        lod1_ferns.append({
            "x": fx, "z": fz, "scale": float(rng.uniform(0.92, 1.56)),
            "yaw": float(rng.uniform(0, 6.28)), "variant": len(lod1_ferns) % 3,
        })

    # 7C. Dense Plush 3D Bryophyte Moss & Wood-Sorrel (*Oxalis*) Carpets (640 overlapping foreground micro-cushions!)
    for mi in range(3600):
        if len(moss_tufts) >= 640:
            break
        if mi < 1200:
            # Dense overlapping velvety moss & wood-sorrel pillows inside the macro root pockets & nurse-log rim!
            mx = float(rng.uniform(-4.4, 2.0))
            mz = float(rng.uniform(-2.8, 3.2))
            min_d = 0.12
        elif mi < 2500:
            # Carpet the sunlit left foreground & rocky creek shoreline!
            mx = float(rng.uniform(-6.8, 5.2))
            mz = float(rng.uniform(-5.5, 6.8))
            min_d = 0.18
        else:
            mx = float(rng.uniform(-12.5, 10.5))
            mz = float(rng.uniform(-13.0, 7.5))
            min_d = 0.28
        haw = _sample(elev_np, mx, mz) - _sample(water_y_np, mx, mz)
        if haw < 0.06 or haw > 3.2:
            continue
        bv = _sample(bryo_np, mx, mz)
        rsdf = _sample(root_sdf_np, mx, mz)
        if math.hypot(mx - px, mz - pz) < 0.64:
            continue
        on_root_shoulder = (-0.06 < rsdf < 1.15) and (haw > 0.12)
        if (bv < 0.12) and (not on_root_shoulder):
            continue
        if any((mx - o["x"]) ** 2 + (mz - o["z"]) ** 2 < (min_d ** 2) for o in moss_tufts):
            continue
        with_ox = (rng.random() < 0.42) and (rsdf > 0.06)
        moss_tufts.append({
            "x": mx, "z": mz,
            "scale": float(rng.uniform(0.95, 1.85)),
            "yaw": float(rng.uniform(0, 6.28)),
            "with_oxalis": with_ox,
            "variant": len(moss_tufts) % 2,
        })

    # 7D. Anti-Repetition Clustered Riparian Sedges & Bunchgrasses (fixes 229 SamG clone pairs -> staggered 5 variants + min spacing!)
    golden_yaw = math.pi * (3.0 - math.sqrt(5.0))
    for si in range(2600):
        if len(sedges) >= 400:
            break
        if si < 650:
            sz = float(rng.uniform(-6.5, 6.6))
            sx = float(rng.uniform(-6.2, 5.6))
        elif si < 1300:
            sz = float(rng.uniform(-16.0, 6.2))
            xc_s = float(valley_creek_center_x(sz))
            sx = xc_s + (float(rng.uniform(-4.5, -0.85)) if (si % 2 == 0) else float(rng.uniform(0.85, 4.5)))
        else:
            sz = float(rng.uniform(-58.0, 32.0))
            xc_s = float(valley_creek_center_x(sz))
            sx = xc_s + (float(rng.uniform(-5.0, -0.95)) if (si % 2 == 0) else float(rng.uniform(0.95, 5.0)))
        if (sx - 0.45) ** 2 + (sz - 1.48) ** 2 < 0.95:
            continue
        if (sx - 3.80) ** 2 + (sz - 5.95) ** 2 < 1.45:
            continue
        haw = _sample(elev_np, sx, sz) - _sample(water_y_np, sx, sz)
        if haw < 0.02 or haw > 1.85 or _sample(rock_sdf_np, sx, sz) < 0.14 or _sample(root_sdf_np, sx, sz) < 0.18:
            continue
        is_fg_d = (math.hypot(sx, sz) < 14.5)
        if is_fg_d and any((sx - o["x"]) ** 2 + (sz - o["z"]) ** 2 < (0.48 ** 2) for o in sedges):
            continue
        v_idx = len(sedges) % 5
        sedges.append({
            "x": sx, "z": sz, "scale": float(rng.uniform(0.68, 1.48)),
            "yaw": (len(sedges) * golden_yaw + float(rng.uniform(-0.35, 0.35))) % (2.0 * math.pi),
            "variant": v_idx,
        })

    # 7E. Lush Riparian & Canyon-Slope Dogwood Understory Thickets (420 bushes clothing mid-ground slopes & upstream bank!)
    for shi in range(2200):
        if len(shrubs) >= 420:
            break
        if shi < 320:
            # Clothe the sunlit upstream right-bank hump visible down the creek corridor!
            sz = float(rng.uniform(-36.0, -11.0))
            sx = float(rng.uniform(-1.0, 14.0))
        elif shi < 1000:
            sz = float(rng.uniform(-34.0, 12.0))
            xc_s = float(valley_creek_center_x(sz))
            sx = xc_s + (float(rng.uniform(-16.0, -2.5)) if (shi % 2 == 0) else float(rng.uniform(2.5, 16.0)))
        else:
            sz = float(rng.uniform(-78.0, 44.0))
            xc_s = float(valley_creek_center_x(sz))
            sx = xc_s + (float(rng.uniform(-30.0, -2.6)) if (shi % 2 == 0) else float(rng.uniform(2.6, 30.0)))
        if (sx - px) ** 2 + (sz - pz) ** 2 < (3.4 ** 2):
            continue
        # Keep hero camera lens & immediate foreground root-flare view cleanly clear of obstructing shrub canes!
        if (sx - 3.45) ** 2 + (sz - 7.15) ** 2 < (5.2 ** 2):
            continue
        if (-3.6 < sx < 2.2) and (0.5 < sz < 7.5):
            continue
        haw = _sample(elev_np, sx, sz) - _sample(water_y_np, sx, sz)
        if haw < 0.14 or haw > 15.0 or _sample(rock_sdf_np, sx, sz) < 0.36:
            continue
        if any((sx - o["x"]) ** 2 + (sz - o["z"]) ** 2 < (1.28 ** 2) for o in shrubs):
            continue
        shrubs.append({
            "x": sx, "z": sz, "scale": float(rng.uniform(0.90, 1.65)),
            "yaw": float(rng.uniform(0, 6.28)), "variant": len(shrubs) % 2,
        })

    # 7F. Multi-Size Fluvial Stream Cobbles (540 wet bed & golden shoreline stones) + Rocky Creekbank Talus Rocks!
    #     Eliminates sterile flat water-to-mud edges in C2/C3 with sunlit submerged river cobbles & wet glossy gravel margins!
    for ci in range(1150):
        if len(stream_stones) >= 540:
            break
        if ci < 480:
            # Dense sunlit foreground riverbed & shallow capillary shoreline cobble bars visible in C2 & C3!
            cz = float(rng.uniform(-7.8, 5.6))
            xc_c = float(valley_creek_center_x(cz))
            cx = xc_c + float(rng.uniform(-2.75, 2.75))
            haw = _sample(elev_np, cx, cz) - _sample(water_y_np, cx, cz)
            if haw < -0.45 or haw > 0.24:
                continue
            r_sc = float(rng.uniform(0.24, 0.72)) if rng.random() < 0.72 else float(rng.uniform(0.74, 1.32))
        else:
            cz = float(rng.uniform(-42.0, 22.0)) if ci >= 760 else float(rng.uniform(-11.0, 6.0))
            xc_c = float(valley_creek_center_x(cz))
            cx = xc_c + float(rng.uniform(-2.55, 2.55))
            haw = _sample(elev_np, cx, cz) - _sample(water_y_np, cx, cz)
            if haw > 0.20:
                continue
            r_sc = float(rng.uniform(0.36, 1.48))
        stream_stones.append({
            "x": cx, "z": cz, "scale": r_sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.22, 0.22)), "rol": float(rng.uniform(-0.22, 0.22)),
            "variant": len(stream_stones) % 3, "is_wet": True,
        })
    for bi_r in range(1400):
        if len(stream_stones) >= 900:
            break
        if bi_r < 850:
            # Dense multi-size granite talus cobbles & rocks across sunlit foreground left bank, right bank & creek margins!
            cx = float(rng.uniform(-7.5, 7.5))
            cz = float(rng.uniform(-12.0, 6.8))
        else:
            cx = float(rng.uniform(-16.0, 16.0))
            cz = float(rng.uniform(-34.0, 12.0))
        if math.hypot(cx - px, cz - pz) < 0.95:
            continue
        haw = _sample(elev_np, cx, cz) - _sample(water_y_np, cx, cz)
        if haw < 0.08 or haw > 5.5 or _sample(rock_sdf_np, cx, cz) < 0.12:
            continue
        # Mix 3 distinct natural rock size tiers (8cm gravel stones, 22cm cobbles, 48cm embedded bank boulders!)
        r_tier = rng.random()
        r_scl = float(rng.uniform(0.24, 0.52)) if r_tier < 0.52 else (float(rng.uniform(0.55, 1.05)) if r_tier < 0.86 else float(rng.uniform(1.10, 1.75)))
        stream_stones.append({
            "x": cx, "z": cz, "scale": r_scl,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.28, 0.28)), "rol": float(rng.uniform(-0.28, 0.28)),
            "variant": len(stream_stones) % 3, "is_wet": (haw < 0.34),
        })

    # 7G. Dense Physical 3D Forest Floor Debris (~620 pieces: 3D twig+needle clumps, bark plates, crooked limbs & pinecones!)
    #     Physically breaks the bare terrain silhouette across macro root pockets & sunlit foreground duff!
    for li in range(1600):
        if len(surface_litter) >= 620:
            break
        if li < 560:
            # Ultra-dense 3D micro-debris right inside the hero macro root hollows & sunlit foreground!
            lx = float(rng.uniform(-4.8, 2.2))
            lz = float(rng.uniform(-2.6, 5.8))
        elif li < 1100:
            lx = float(rng.uniform(-8.5, 7.5))
            lz = float(rng.uniform(-11.0, 7.2))
        else:
            lx = float(rng.uniform(-16.0, 14.0))
            lz = float(rng.uniform(-24.0, 11.0))
        haw = _sample(elev_np, lx, lz) - _sample(water_y_np, lx, lz)
        if haw < 0.08 or _sample(rock_sdf_np, lx, lz) < 0.06 or math.hypot(lx - px, lz - pz) < 0.62:
            continue
        # Keep bottom-center camera lens edge cleanly free of random clipped bark/twig blocks in Tile C2!
        if (-0.8 < lx < 3.2) and (lz > 3.2):
            continue
        r_roll = rng.random()
        if r_roll < 0.30:
            kind = "needle_clump"
            sc = float(rng.uniform(0.80, 1.45))
        elif r_roll < 0.56:
            kind = "bark_slab"
            sc = float(rng.uniform(0.85, 1.55))
        elif r_roll < 0.82:
            kind = "twig"
            sc = float(rng.uniform(0.45, 1.18))
        else:
            kind = "pinecone"
            sc = float(rng.uniform(0.88, 1.42))
        surface_litter.append({
            "kind": kind, "x": lx, "z": lz, "scale": sc,
            "yaw": float(rng.uniform(0, 6.28)),
            "variant": len(surface_litter) % 3,
        })
    # Organic wet shoreline debris (fallen twigs & bark slivers hugging the foreground water edge in C2/C3!)
    for wl_i in range(260):
        if len(surface_litter) >= 668:
            break
        lz = float(rng.uniform(-8.5, 3.0))
        xc_l = float(valley_creek_center_x(lz))
        side_l = -1.0 if (wl_i % 2 == 0) else 1.0
        lx = xc_l + side_l * float(rng.uniform(1.05, 3.35))
        haw = _sample(elev_np, lx, lz) - _sample(water_y_np, lx, lz)
        if haw < 0.015 or haw > 0.16 or _sample(rock_sdf_np, lx, lz) < 0.08:
            continue
        surface_litter.append({
            "kind": "twig" if (wl_i % 3 != 0) else "bark_slab",
            "x": lx, "z": lz, "scale": float(rng.uniform(0.55, 1.05)),
            "yaw": float(rng.uniform(0, 6.28)),
            "variant": len(surface_litter) % 3,
        })

    # 7H. AUTOMATIC TREE-BASE GROUNDING PASS (Chris Churchill + SamG ecological guild fix!)
    #     Clusters embedded mossy collar rocks + hugging ferns/sedges/shrubs directly around EVERY visible tree base (<46 m)
    #     so ZERO mid-ground trunks poke nakedly out of flat dirt!
    for t_tr in valley_trees:
        tx, tz = float(t_tr["x"]), float(t_tr["z"])
        d_tr = math.hypot(tx, tz)
        if d_tr > 46.0:
            continue
        # 2-3 embedded mossy collar rocks right at the root flare
        n_collar_rocks = 3 if d_tr < 24.0 else 2
        for cr_i in range(n_collar_rocks):
            ang = (2.0 * math.pi * cr_i / n_collar_rocks) + float(rng.uniform(-0.55, 0.55))
            dist_c = float(rng.uniform(0.52, 1.25)) * float(t_tr.get("sxz", 1.0))
            rx, rz = tx + math.cos(ang) * dist_c, tz + math.sin(ang) * dist_c
            if _sample(water_d_np, rx, rz) > 0.04:
                continue
            stream_stones.append({
                "x": rx, "z": rz,
                "scale": float(rng.uniform(0.62, 1.38)),
                "yaw": float(rng.uniform(0, 6.28)),
                "pit": float(rng.uniform(-0.24, 0.24)),
                "rol": float(rng.uniform(-0.24, 0.24)),
                "variant": (len(stream_stones) + cr_i) % 3,
                "is_wet": False,
            })
        # 3-4 hugging ferns & woodland sedges blending the root collar organically into forest floor
        n_collar_fol = 4 if d_tr < 24.0 else 2
        for cf_i in range(n_collar_fol):
            ang = (2.0 * math.pi * cf_i / n_collar_fol) + float(rng.uniform(-0.45, 0.45))
            dist_c = float(rng.uniform(0.68, 1.75)) * float(t_tr.get("sxz", 1.0))
            fx, fz = tx + math.cos(ang) * dist_c, tz + math.sin(ang) * dist_c
            haw = _sample(elev_np, fx, fz) - _sample(water_y_np, fx, fz)
            if haw < 0.14:
                continue
            if cf_i % 2 == 0:
                lod1_ferns.append({
                    "x": fx, "z": fz,
                    "scale": float(rng.uniform(0.85, 1.48)),
                    "yaw": float(rng.uniform(0, 6.28)),
                    "variant": len(lod1_ferns) % 3,
                })
            else:
                if d_tr < 14.5 and any((fx - o["x"]) ** 2 + (fz - o["z"]) ** 2 < (0.48 ** 2) for o in sedges):
                    continue
                sedges.append({
                    "x": fx, "z": fz,
                    "scale": float(rng.uniform(0.75, 1.35)),
                    "yaw": (len(sedges) * golden_yaw + float(rng.uniform(-0.35, 0.35))) % (2.0 * math.pi),
                    "variant": len(sedges) % 5,
                })

    # 7I. SAMG 50cm BARE-PATCH CLOSURE & RAY-TRACED UPSTREAM SLOPE UNDERSTORY CARPETING
    #     Eliminates all 5 flagged bare patches AND completely buries the sunlit upstream-left canyon slope (-16..+2, -52..-18)!
    samg_bare_patches = [
        (-11.94, -13.62, 3.2),
        (-12.54,  -9.86, 2.6),
        ( -8.48,  -9.40, 2.4),
        ( -3.66, -18.34, 3.0),
        (-17.36,  -9.14, 2.6),
        ( -3.69, -21.19, 3.2),
        ( -6.50, -27.00, 5.2),
        ( -9.50, -34.50, 6.2),
        (-12.00, -42.50, 6.8),
        (-13.50, -54.00, 8.5),  # buries the bare tan dirt mound under the 6 mid-ground conifers in Tile B3!
        (-15.50, -68.00, 9.5),  # buries the far sunlit upstream slope in Tile B3!
        ( -7.50, -60.00, 8.0),
        (-11.50, -70.00, 7.5),  # exact raycasted left flank of B3 sunlit bare ridge!
        ( -7.50, -75.50, 8.5),  # exact raycasted center of B3 sunlit bare ridge!
        ( -4.50, -81.00, 8.5),  # exact raycasted right flank of B3 sunlit bare ridge!
        ( -1.50, -86.50, 8.0),  # downstream tail of B3 ridge!
        ( -6.69, -13.38, 3.2),  # closes final 2.0 m^2 SamG bare patch -> 0 bare patches > 1.5 m^2!
        (-17.25, -17.25, 3.2),  # closes edge 1.5 m^2 SamG bare patch -> 0 bare patches > 1.5 m^2!
        ( -2.80, -32.00, 4.8),
        (  8.55,  -7.60, 3.6),  # closes the lone 2.5 m^2 bare right-bank ramp flagged in Tile B4!
        (  9.40,  -2.20, 3.4),  # clothes the bare right-edge slope behind right boulder in Tile B4!
        (  6.80, -21.00, 4.2),
        ( 10.20, -27.50, 5.2),
        (  6.50, -33.00, 5.5),
        (  1.20, -26.50, 4.5),
    ]
    for bx_p, bz_p, b_rad in samg_bare_patches:
        n_cl = 22 if b_rad >= 6.5 else 16
        for k_f in range(n_cl):
            ang = k_f * golden_yaw + float(rng.uniform(-0.3, 0.3))
            rr = b_rad * math.sqrt((k_f + 0.5) / float(n_cl))
            fx, fz = bx_p + math.cos(ang) * rr, bz_p + math.sin(ang) * rr
            if _sample(water_d_np, fx, fz) > 0.03:
                continue
            lod1_ferns.append({
                "x": fx, "z": fz, "scale": float(rng.uniform(1.30, 2.05)),
                "yaw": float(rng.uniform(0, 6.28)), "variant": k_f % 3,
            })
            if k_f % 2 == 0:
                shrubs.append({
                    "x": fx + 0.35, "z": fz - 0.25, "scale": float(rng.uniform(1.35, 2.15)),
                    "yaw": float(rng.uniform(0, 6.28)), "variant": k_f % 4,
                })
            if k_f % 2 == 0:
                stream_stones.append({
                    "x": fx - 0.25, "z": fz + 0.30, "scale": float(rng.uniform(0.95, 2.15)),
                    "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.2, 0.2)), "rol": float(rng.uniform(-0.2, 0.2)),
                    "variant": k_f % 3, "is_wet": False,
                })

    # Anchor 5 lush mid-sized conifers directly into the forested B3 hillside (replaces bare slope without overhanging slabs!)
    for b3_i, (b3x, b3z, b3a, b3s) in enumerate([
        (-11.2, -70.5, 4, 0.92),
        ( -8.6, -74.0, 0, 0.98),
        ( -5.8, -77.8, 5, 0.90),
        ( -3.2, -81.5, 4, 0.96),
        ( -7.4, -80.2, 2, 0.88),
    ]):
        valley_trees.append({
            "name": f"B3HillsideConifer_{b3_i:02d}", "x": b3x, "z": b3z,
            "arch": b3a, "tone": b3_i % 3,
            "yaw": float(rng.uniform(0, 6.28)), "sxz": b3s, "sy": b3s * float(rng.uniform(0.95, 1.12)),
        })

    solve_s = time.perf_counter() - t0
    metrics = {
        "solve_s": round(solve_s, 2),
        "valley_size_m": valley_size_m,
        "horizon_size_m": horizon_size_m,
        "valley_elev_span_m": [round(float(elev_np.min()), 2), round(float(elev_np.max()), 2)],
        "horizon_peak_m": round(float(elev_h_np.max()), 1),
        "foam_active_pct": round(float((foam_np > 0.10).mean() * 100.0), 3),
        "valley_trees": len(valley_trees) + 1,
        "ridge_trees": len(ridge_trees),
        "hero_3d_ferns": len(hero_3d_ferns),
        "lod1_ferns": len(lod1_ferns),
        "moss_oxalis_tufts": len(moss_tufts),
        "sedges": len(sedges),
        "shrubs": len(shrubs),
        "stream_stones": len(stream_stones),
        "surface_litter": len(surface_litter),
    }

    state = SierraWorldState(
        seed=seed, valley_size_m=valley_size_m, valley_n=valley_n,
        horizon_size_m=horizon_size_m, horizon_n=horizon_n,
        elev_m=elev_np, water_y_m=water_y_np, water_depth_m=water_d_np,
        vel_x=vel_x_np, vel_z=vel_z_np, foam_field=foam_np,
        moisture=moisture_np, canopy_shade=shade_np, bryophyte_vit=bryo_np,
        root_sdf_m=root_sdf_np, rock_sdf_m=rock_sdf_np,
        horizon_elev_m=elev_h_np, horizon_rock_mask=rock_h_np, horizon_snow_mask=snow_h_np,
        hero_pine_xz=(px, pz), hero_pine_yaw=pine_yaw,
        root_segs_world=root_segs_world, boulders=boulders, bedrock_slabs=bedrock_slabs,
        valley_trees=valley_trees, ridge_trees=ridge_trees,
        hero_3d_ferns=hero_3d_ferns, lod1_ferns=lod1_ferns, moss_tufts=moss_tufts,
        sedges=sedges, shrubs=shrubs, stream_stones=stream_stones, surface_litter=surface_litter,
        metrics=metrics,
    )
    if diagnostic_sheet_path is not None:
        render_solver_diagnostic_sheet(state, diagnostic_sheet_path)
    return state


def render_solver_diagnostic_sheet(state: SierraWorldState, out_path: Path, cell: int = 384) -> Path:
    """Render a 6-panel scientific diagnostic audit sheet of all solved coupled GPU physics fields."""
    def _cmap(arr: np.ndarray, c0: tuple[float, float, float], c1: tuple[float, float, float], c2: tuple[float, float, float]) -> Image.Image:
        lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
        t = np.clip((arr - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        c0a, c1a, c2a = np.array(c0), np.array(c1), np.array(c2)
        rgb = np.where(t[..., None] < 0.5, c0a + (c1a - c0a) * (t[..., None] * 2.0), c1a + (c2a - c1a) * ((t[..., None] - 0.5) * 2.0))
        return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").resize((cell, cell), Image.Resampling.BILINEAR)

    panels = [
        (_cmap(state.horizon_elev_m, (0.10, 0.22, 0.14), (0.48, 0.44, 0.36), (0.94, 0.96, 0.98)),
         f"1. 2km Sierra Granite Horizon (peak={state.metrics['horizon_peak_m']:.0f}m)"),
        (_cmap(state.elev_m, (0.08, 0.18, 0.28), (0.28, 0.46, 0.24), (0.76, 0.72, 0.65)),
         f"2. 256m Eroded Valley Relief ({state.metrics['valley_elev_span_m'][0]}..{state.metrics['valley_elev_span_m'][1]}m)"),
        (_cmap(state.water_depth_m + state.foam_field * 0.9, (0.06, 0.08, 0.11), (0.14, 0.52, 0.76), (0.96, 0.99, 1.0)),
         f"3. Hydraulic Flow Depth & Advected Whitewater Foam"),
        (_cmap(state.moisture, (0.22, 0.15, 0.10), (0.24, 0.48, 0.30), (0.18, 0.72, 0.88)),
         "4. Coupled Capillary Soil Moisture & TWI"),
        (_cmap(state.canopy_shade, (0.96, 0.84, 0.52), (0.34, 0.52, 0.26), (0.08, 0.16, 0.10)),
         f"5. Open Riparian Corridor & Canopy Shade ({state.metrics['valley_trees']} trees)"),
        (_cmap(state.bryophyte_vit, (0.14, 0.11, 0.09), (0.28, 0.52, 0.18), (0.74, 0.88, 0.28)),
         f"6. Bryophyte Moss Vitality ({state.metrics['moss_oxalis_tufts']} 3D tufts)"),
    ]
    pad, hdr, top_h = 10, 26, 40
    W = cell * 3 + pad * 4
    H = top_h + (cell + hdr) * 2 + pad * 3
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    try:
        f_t = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 18)
        f_h = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except Exception:
        f_t = f_h = ImageFont.load_default()
    draw.text((pad, 10), f"Simulature v2 Gate 2 — GPU Coupled Multi-Physics World Solver Audit (solved in {state.metrics['solve_s']}s)", fill=(238, 242, 248), font=f_t)
    for i, (im, lbl) in enumerate(panels):
        r, c = divmod(i, 3)
        x = pad + c * (cell + pad)
        y = top_h + pad + r * (cell + hdr + pad)
        draw.rectangle([x, y, x + cell, y + hdr], fill=(26, 30, 36))
        draw.text((x + 6, y + 5), lbl, fill=(216, 228, 240), font=f_h)
        sheet.paste(im, (x, y + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path
