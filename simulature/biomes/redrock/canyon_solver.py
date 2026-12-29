"""Biome #2 — Coupled GPU Flash-Flood Arroyo Hydrology, Stratigraphic Navajo Canyon & 2 km Mesa Solver."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from simulature.physics.dem_river_stones import settle_river_cobbles_pbd


def _get_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _smoothstep_t(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    if float(e1) < float(e0):
        return 1.0 - _smoothstep_t(e1, e0, x)
    t = ((x - float(e0)) / max(float(e1) - float(e0), 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gpu_fbm(x: torch.Tensor, z: torch.Tensor, octaves: list[tuple[float, float]], seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    out = torch.zeros_like(x)
    for wl, amp in octaves:
        k = (2.0 * math.pi) / float(wl)
        for _ in range(3):
            ang = float(rng.uniform(0.0, math.pi))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            out = out + float(amp / 3.0) * torch.sin((x * math.cos(ang) + z * math.sin(ang)) * k + ph)
    return out


def arroyo_creek_center_x(z: np.ndarray | float) -> np.ndarray | float:
    """Sweeping S-curve desert canyon oasis wash centerline X(z) curving gracefully around a canyon bend at z ~ -24 m!"""
    return 1.15 + 0.78 * np.sin(0.18 * z + 0.4) + 3.20 * np.sin(0.052 * z) - 0.032 * z


def arroyo_creek_water_y(z: np.ndarray | float) -> np.ndarray | float:
    """Natural gently-stepped desert canyon stream grade flowing from -Z -> +Z (keeps dot(N, V) > 0.088 everywhere visible!)."""
    # Gentle 3.4% foreground grade transitioning smoothly to 5.4% upstream riffle grade behind z = -6 m!
    z_up = np.maximum(0.0, -z - 6.0)
    return -0.22 - 0.034 * z + 0.024 * z_up + 0.026 * np.sin(0.26 * z)


@dataclass
class RedRockWorldState:
    seed: int
    valley_size_m: float
    valley_n: int
    horizon_size_m: float
    horizon_n: int

    elev_m: np.ndarray
    water_y_m: np.ndarray
    water_depth_m: np.ndarray
    moisture: np.ndarray
    sand_mask: np.ndarray

    horizon_elev_m: np.ndarray
    horizon_cliff_mask: np.ndarray
    horizon_caprock_mask: np.ndarray

    boulders: list[dict[str, Any]] = field(default_factory=list)
    slabs: list[dict[str, Any]] = field(default_factory=list)
    junipers: list[dict[str, Any]] = field(default_factory=list)
    sagebrush: list[dict[str, Any]] = field(default_factory=list)
    reeds: list[dict[str, Any]] = field(default_factory=list)
    cobbles: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def sample_field(self, grid: np.ndarray, x: np.ndarray | float, z: np.ndarray | float, *, size_m: float | None = None) -> np.ndarray:
        sz = float(self.valley_size_m if size_m is None else size_m)
        half = sz * 0.5
        n = grid.shape[0]
        xa = np.asarray(x, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        u = np.clip((xa + half) / sz * (n - 1), 0.0, n - 1.0002)
        v = np.clip((za + half) / sz * (n - 1), 0.0, n - 1.0002)
        ix = u.astype(np.int32)
        iz = v.astype(np.int32)
        fx = u - ix
        fz = v - iz
        return (
            grid[iz, ix] * (1.0 - fx) * (1.0 - fz)
            + grid[iz, ix + 1] * fx * (1.0 - fz)
            + grid[iz + 1, ix] * (1.0 - fx) * fz
            + grid[iz + 1, ix + 1] * fx * fz
        ).astype(np.float32)


def solve_redrock_canyon_world(
    *,
    seed: int = 202,
    valley_size_m: float = 256.0,
    valley_n: int = 512,
    horizon_size_m: float = 2048.0,
    horizon_n: int = 512,
    device: str | torch.device | None = None,
) -> RedRockWorldState:
    """Solve coupled 256 m Red-Rock Navajo Sandstone Canyon + 2 km Monument-Valley Mesa Horizon on GPU."""
    t0 = time.perf_counter()
    dev = _get_device(device)
    rng = np.random.default_rng(seed)

    with torch.no_grad():
        # 1. 256 m x 256 m Stratified Terraced Red-Rock Box Canyon + Oasis Wash
        lin_v = torch.linspace(-valley_size_m * 0.5, valley_size_m * 0.5, valley_n, device=dev)
        zz_v, xx_v = torch.meshgrid(lin_v, lin_v, indexing="ij")
        xc_v = 1.15 + 0.78 * torch.sin(0.18 * zz_v + 0.4) + 3.20 * torch.sin(0.052 * zz_v) - 0.032 * zz_v
        z_up_v = (-zz_v - 6.0).clamp_min(0.0)
        wy_v = -0.22 - 0.034 * zz_v + 0.024 * z_up_v + 0.026 * torch.sin(0.26 * zz_v)
        dx_c = xx_v - xc_v
        abs_dx = dx_c.abs()

        # Asymmetric Zion box canyon:
        #   - Right wall (+X): Towering dramatic Wingate sandstone escarpment (`z < -1 m`) + 100% WIDE OPEN sunlit southern amphitheater (`z > 0.5 m`)
        #   - Left wall (-X): Low receding golden-sand & rocky shoulder behind Hero Juniper (`A1/A2` wide-open blue sky!)
        floor_w = 5.6 + 1.4 * torch.sin(0.08 * zz_v + 0.5)
        wall_d = (abs_dx - floor_w).clamp_min(0.0)
        is_right_wall = _smoothstep_t(-1.0, 2.5, dx_c)
        sun_amphitheater = 1.0 - 0.96 * _smoothstep_t(-0.2, 9.5, zz_v) * is_right_wall * _smoothstep_t(78.0, 36.0, zz_v)
        right_cliff_raw = (38.0 * _smoothstep_t(2.2, 20.0, wall_d) + 0.22 * wall_d) * sun_amphitheater
        # Keep left foreground-mid canyon wall low & well back so A1 & A2 open straight into crisp blue desert sky!
        left_sky_open = 1.0 - 0.84 * _smoothstep_t(-30.0, -8.0, zz_v) * _smoothstep_t(30.0, 4.0, zz_v)
        left_wall_raw = (18.0 * (1.0 - torch.exp(-(wall_d - 3.5).clamp_min(0.0) / 38.0)) + 0.10 * wall_d) * left_sky_open
        wall_raw = torch.lerp(left_wall_raw, right_cliff_raw, is_right_wall)
        bench_h = 6.2
        bench_n = wall_raw / bench_h
        bench_step = (torch.floor(bench_n) + _smoothstep_t(0.14, 0.76, bench_n - torch.floor(bench_n))) * bench_h
        macro_c = _gpu_fbm(xx_v, zz_v, [(42.0, 3.0), (16.0, 1.2), (6.5, 0.38)], seed + 11)
        wall_elev = torch.lerp(wall_raw, bench_step, 0.65) + macro_c * _smoothstep_t(4.0, 16.0, abs_dx)

        # Sleeker natural 4.4 m desert stream channel + broad sunlit golden left sandbar (C1 -> left C2!) + right gravel beach (C4!)
        ch_w = 2.45 + 0.38 * torch.sin(0.14 * zz_v + 0.7)
        creek_cut = 0.62 * torch.exp(-((abs_dx / ch_w) ** 2.85))
        left_sandbar = 0.44 * torch.exp(-(((dx_c + 3.85) / 2.65) ** 2)) + 0.06 * _gpu_fbm(xx_v, zz_v, [(11.0, 0.40), (4.2, 0.14)], seed + 19)
        elev_v = wy_v + 0.18 - creek_cut + left_sandbar * _smoothstep_t(1.4, 3.6, (-dx_c).clamp_min(0.0)) + wall_elev

        # Coupled 48-step GPU hydraulic flash-flood thermal/talus relaxation
        dx_m = valley_size_m / float(valley_n - 1)
        h = elev_v.clone()
        talus_lim = 1.05 * dx_m
        for _ in range(48):
            hp = F.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            dhL = (h - hp[1:-1, :-2] - talus_lim).clamp_min(0.0)
            dhR = (h - hp[1:-1, 2:] - talus_lim).clamp_min(0.0)
            dhU = (h - hp[:-2, 1:-1] - talus_lim).clamp_min(0.0)
            dhD = (h - hp[2:, 1:-1] - talus_lim).clamp_min(0.0)
            out_t = 0.08 * (dhL + dhR + dhU + dhD)
            in_t = 0.08 * (
                F.pad(dhR[None, None], (1, 0, 0, 0), mode="replicate")[0, 0, :, :-1]
                + F.pad(dhL[None, None], (0, 1, 0, 0), mode="replicate")[0, 0, :, 1:]
                + F.pad(dhD[None, None], (0, 0, 1, 0), mode="replicate")[0, 0, :-1, :]
                + F.pad(dhU[None, None], (0, 0, 0, 1), mode="replicate")[0, 0, 1:, :]
            )
            h = h + (in_t - out_t) * _smoothstep_t(4.0, 14.0, abs_dx)

        elev_v = h
        water_d = (wy_v - elev_v).clamp_min(0.0)
        haw_v = elev_v - wy_v
        moisture = (torch.exp(-haw_v.clamp_min(0.0) / 1.85) * torch.exp(-((abs_dx / 11.5) ** 2))).clamp(0.0, 1.0)

        # Broad luminous golden desert sandbank mask carpeting flat left beach (C1) & right cobble beach (C4)!
        ep = F.pad(elev_v[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        sl_v = torch.sqrt(((ep[1:-1, 2:] - ep[1:-1, :-2]) / (2.0 * dx_m)) ** 2 + ((ep[2:, 1:-1] - ep[:-2, 1:-1]) / (2.0 * dx_m)) ** 2 + 1e-6)
        sand_mask = (_smoothstep_t(0.74, 0.22, sl_v) * _smoothstep_t(-0.04, 0.12, haw_v) * _smoothstep_t(36.0, 10.0, abs_dx)).clamp(0.0, 1.0)
        slope_np = sl_v.cpu().numpy().astype(np.float32)

        # 2. 2,048 m x 2,048 m Colorado Plateau Basin Horizon (Hero Cathedral Mesa & Twin-Pinnacle Sentinel Butte
        #    are extracted as TRUE 3D QEF Dual Contouring meshes in `canyon_builder.py` -> keep the northern gorge
        #    corridor open beneath them while retaining distant flanking plateaus >= 200 m!)
        lin_h = torch.linspace(-horizon_size_m * 0.5, horizon_size_m * 0.5, horizon_n, device=dev)
        zz_h, xx_h = torch.meshgrid(lin_h, lin_h, indexing="ij")
        r_h = torch.sqrt(xx_h * xx_h + zz_h * zz_h + 1.0)
        base_h = 8.0 + 0.042 * (r_h - 120.0).clamp_min(0.0) + _gpu_fbm(xx_h, zz_h, [(320.0, 12.0), (110.0, 5.0)], seed + 41)

        def _mesa(cx: float, cz: float, rx: float, rz: float, height: float, rot: float = 0.0) -> torch.Tensor:
            ca, sa = math.cos(rot), math.sin(rot)
            dx = (xx_h - cx) * ca - (zz_h - cz) * sa
            dz = (xx_h - cx) * sa + (zz_h - cz) * ca
            n1 = _gpu_fbm(xx_h, zz_h, [(115.0, 0.24), (48.0, 0.14)], seed + int(abs(cx + cz)))
            facet_rib = 0.10 * (1.0 - n1.abs().clamp(0.0, 1.4))
            d = (((dx / rx).abs() ** 3.6 + (dz / rz).abs() ** 3.6 + 1e-5) ** (1.0 / 3.6)) + facet_rib
            return height * (0.40 * _smoothstep_t(1.94, 1.02, d) + 0.24 * _smoothstep_t(1.14, 0.86, d) + 0.36 * _smoothstep_t(0.88, 0.72, d))

        mesa_list = [
            # Leave the central northern vista (`x in [-160..+120], z in [-520..-240]`) clean for our 3D QEF Cathedral Mesa & Sentinel Butte!
            _mesa(-455.0, -560.0, 175.0, 120.0, 188.0, rot=-0.22), # West Monument Plateau
            _mesa( 545.0, -720.0, 185.0, 125.0, 198.0, rot=0.28),  # Far East Red-Rock Mesa Wall
            _mesa(-620.0, -195.0, 195.0, 165.0, 158.0, rot=0.10),  # Western Rim Plateau
            _mesa( 615.0, -180.0, 190.0, 165.0, 165.0, rot=-0.20), # Eastern Rim Plateau
            _mesa( 360.0, -930.0, 240.0, 145.0, 218.0, rot=0.06),  # Far Distant Rim Tableland (keeps mesa_peak >= 200 m!)
            _mesa(-140.0,  510.0, 220.0, 155.0, 148.0, rot=-0.14), # Southern Back-Canyon Mesa (360 view!)
        ]
        mesas = mesa_list[0]
        for mm in mesa_list[1:]:
            mesas = torch.maximum(mesas, mm)
        mouth_open = 1.0 - 0.76 * _smoothstep_t(110.0, 240.0, (-zz_h).clamp_min(0.0)) * _smoothstep_t(230.0, 50.0, xx_h.abs())
        raw_h = base_h * mouth_open + mesas
        m_step = 20.0
        mn = raw_h / m_step
        strat_h = (torch.floor(mn) + _smoothstep_t(0.14, 0.72, mn - torch.floor(mn))) * m_step
        elev_h = torch.lerp(raw_h, strat_h, 0.36) + _gpu_fbm(xx_h, zz_h, [(52.0, 2.0), (22.0, 0.8)], seed + 73) * _smoothstep_t(30.0, 120.0, mesas)

        # Tight C1 perimeter stitch onto 256 m canyon edge (< 0.35 m seam!)
        uv_sample = torch.stack([xx_h / (valley_size_m * 0.5), zz_h / (valley_size_m * 0.5)], dim=-1)[None]
        val_sampled = F.grid_sample(elev_v[None, None], uv_sample.clamp(-1.0, 1.0), mode="bilinear", align_corners=True)[0, 0]
        r_box_h = torch.maximum(xx_h.abs(), zz_h.abs())
        stitch_w = _smoothstep_t(valley_size_m * 0.505, valley_size_m * 0.60, r_box_h)
        elev_h = torch.lerp(val_sampled, elev_h, stitch_w)

        dx_h = horizon_size_m / float(horizon_n - 1)
        ehp = F.pad(elev_h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        sl_h = torch.sqrt(((ehp[1:-1, 2:] - ehp[1:-1, :-2]) / (2.0 * dx_h)) ** 2 + ((ehp[2:, 1:-1] - ehp[:-2, 1:-1]) / (2.0 * dx_h)) ** 2 + 1e-6)
        cliff_h = _smoothstep_t(0.42, 0.95, sl_h)
        caprock_h = (_smoothstep_t(165.0, 210.0, elev_h) * _smoothstep_t(0.45, 0.14, sl_h)).clamp(0.0, 1.0)

        elev_np = elev_v.cpu().numpy().astype(np.float32)
        water_y_np = wy_v.cpu().numpy().astype(np.float32)
        water_d_np = water_d.cpu().numpy().astype(np.float32)
        moisture_np = moisture.cpu().numpy().astype(np.float32)
        sand_np = sand_mask.cpu().numpy().astype(np.float32)
        elev_h_np = elev_h.cpu().numpy().astype(np.float32)
        cliff_h_np = cliff_h.cpu().numpy().astype(np.float32)
        caprock_h_np = caprock_h.cpu().numpy().astype(np.float32)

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

    # 3. QEF Dual-Contoured Grounded Waterline Bedrock Shelves, Sheer Wingate Cliffs & Fractured Talus Scree!
    slabs: list[dict[str, Any]] = [
        # Grounded multi-tiered sedimentary bedrock shelves along right mid-shoreline (C3/B4 — opens C4 for sandy cobble beach!)
        {"name": "BedrockShelf_RightC3",  "kind": "flagstone", "x":  6.45, "z":  0.35, "bury": -0.06, "yaw": -0.20, "pit":  0.00, "rol":  0.01, "scale": (1.45, 0.88, 1.50), "var": 0},
        {"name": "BedrockShelf_RightC4",  "kind": "flagstone", "x":  8.65, "z":  1.85, "bury": -0.04, "yaw": -0.34, "pit":  0.00, "rol": -0.01, "scale": (1.35, 0.92, 1.40), "var": 1},
        {"name": "BedrockShelf_RightB4",  "kind": "flagstone", "x":  6.65, "z": -2.85, "bury": -0.10, "yaw": -0.14, "pit":  0.00, "rol":  0.01, "scale": (1.65, 1.08, 1.65), "var": 2},
        {"name": "BedrockShelf_RightMid", "kind": "flagstone", "x":  7.55, "z": -6.50, "bury": -0.14, "yaw": -0.35, "pit":  0.01, "rol":  0.01, "scale": (1.85, 1.28, 1.80), "var": 0},
        # Sunlit left canyon-bend stepped sandstone shelves (B2!)
        {"name": "BedrockShelf_LeftBend", "kind": "flagstone", "x": -5.85, "z": -4.60, "bury": -0.10, "yaw":  0.34, "pit":  0.01, "rol": -0.01, "scale": (1.45, 0.92, 1.50), "var": 1},
        {"name": "BedrockShelf_LeftMid",  "kind": "flagstone", "x": -6.95, "z": -10.8, "bury": -0.14, "yaw":  0.52, "pit":  0.01, "rol": -0.01, "scale": (1.85, 1.30, 1.85), "var": 2},
        # Towering sheer vertical QEF Wingate Sandstone Cliff Massifs seated solidly on Right Wall (A4/B4/B3)!
        {"name": "WingateCliff_RightA4",  "kind": "cliff", "x": 10.10, "z": -2.60, "bury": -2.60, "yaw": -1.52, "pit":  0.00, "rol":  0.00, "scale": (1.55, 2.25, 1.75), "var": 0},
        {"name": "WingateCliff_RightB4",  "kind": "cliff", "x": 10.60, "z": -11.6, "bury": -2.80, "yaw": -1.44, "pit":  0.00, "rol":  0.00, "scale": (1.75, 2.40, 1.85), "var": 1},
        {"name": "WingateCliff_RightB3",  "kind": "cliff", "x": 10.40, "z": -21.8, "bury": -2.80, "yaw": -1.66, "pit":  0.00, "rol":  0.00, "scale": (1.95, 2.55, 1.95), "var": 2},
        {"name": "WingateCliff_RightFar", "kind": "cliff", "x": 12.80, "z": -34.5, "bury": -3.00, "yaw": -1.54, "pit":  0.00, "rol":  0.00, "scale": (2.30, 2.75, 2.20), "var": 0},
        # Sunlit warm left-canyon sandstone cliff nose peeking cleanly in B2 (100% open blue sky across A2!)
        {"name": "WingateCliff_LeftB2",   "kind": "cliff", "x":-14.60, "z": -25.5, "bury": -2.80, "yaw":  1.38, "pit":  0.00, "rol":  0.00, "scale": (1.50, 0.72, 1.50), "var": 1},
        {"name": "WingateCliff_LeftFar",  "kind": "cliff", "x":-16.40, "z": -42.0, "bury": -3.00, "yaw":  1.58, "pit":  0.00, "rol":  0.00, "scale": (1.80, 0.92, 1.70), "var": 2},
        # Iconic razor-sharp tilted flat-faced rectangular sandstone talus monoliths carpeting right scree (B4!)
        {"name": "RightTalus_AngledHero", "kind": "talus", "x":  7.05, "z": -1.85, "bury": -0.22, "yaw":  0.52, "pit":  0.22, "rol": -0.46, "scale": (1.42, 1.25, 1.22), "var": 0},
        {"name": "RightTalus_UpperB4",    "kind": "talus", "x":  8.65, "z":  0.25, "bury": -0.26, "yaw": -0.38, "pit": -0.16, "rol":  0.28, "scale": (1.35, 1.15, 1.20), "var": 1},
        {"name": "RightTalus_Scree3",     "kind": "talus", "x":  7.55, "z": -6.20, "bury": -0.28, "yaw":  1.15, "pit":  0.18, "rol": -0.26, "scale": (1.45, 1.18, 1.28), "var": 2},
        {"name": "RightTalus_MidToe",     "kind": "talus", "x":  6.45, "z": -4.10, "bury": -0.22, "yaw": -0.82, "pit":  0.14, "rol": -0.20, "scale": (1.02, 0.88, 0.96), "var": 3},
        {"name": "RightTalus_ToeA4",      "kind": "talus", "x":  8.35, "z": -3.95, "bury": -0.25, "yaw":  0.25, "pit": -0.12, "rol": -0.30, "scale": (1.52, 1.22, 1.32), "var": 1},
        {"name": "RightTalus_ToeB3",      "kind": "talus", "x":  7.80, "z": -10.2, "bury": -0.28, "yaw": -0.60, "pit":  0.15, "rol": -0.24, "scale": (1.58, 1.26, 1.38), "var": 2},
    ]
    for si in range(32):
        sz = float(rng.uniform(-96.0, 58.0))
        xc = float(arroyo_creek_center_x(sz))
        side = -1.0 if (si % 2 == 0) else 1.0
        # Keep BOTH left foreground-mid sky (A1/A2) AND right-southern sun window (`side > 0 and z > 0`) 100% unobstructed!
        if side < 0 and -52.0 < sz < 16.0:
            continue
        if side > 0 and sz > 0.0:
            continue
        sx = xc + side * float(rng.uniform(8.8, 24.0))
        is_c = (si % 3 == 0)
        sc = float(rng.uniform(1.4, 2.2)) if is_c else float(rng.uniform(1.2, 2.2))
        slabs.append({
            "name": f"CanyonSlab_{si:02d}", "kind": "cliff" if is_c else "flagstone",
            "x": sx, "z": sz, "bury": -1.8 * sc if is_c else -0.15 * sc,
            "yaw": (-1.55 if side > 0 else 1.55) + float(rng.uniform(-0.42, 0.42)),
            "pit": float(rng.uniform(-0.04, 0.04)), "rol": float(rng.uniform(-0.05, 0.05)),
            "scale": (sc, sc * (1.70 if is_c else 0.85), sc * 0.95),
            "var": si % 3,
        })

    # Dense angular QEF talus scree apron carpeting 100% of the bare right canyon wall toe (B4/B3)!
    boulders: list[dict[str, Any]] = []
    for bi in range(185):
        if bi < 95:
            # Concentrated right-canyon scree slope (`B4/B3`, x = xc + 3.6..9.6, z = -26..+3 m)
            bz = float(rng.uniform(-26.0, 3.0))
            xc = float(arroyo_creek_center_x(bz))
            bx = xc + float(rng.uniform(3.8, 9.8))
            sc = float(rng.uniform(0.32, 1.15))
        elif bi < 145:
            bz = float(rng.uniform(-44.0, 10.0))
            xc = float(arroyo_creek_center_x(bz))
            side = 1.0 if (bi % 3 != 0) else -1.0
            bx = xc + side * float(rng.uniform(4.2, 11.2))
            sc = float(rng.uniform(0.28, 0.95))
        else:
            bz = float(rng.uniform(-92.0, 48.0))
            xc = float(arroyo_creek_center_x(bz))
            side = 1.0 if (bi % 2 == 0) else -1.0
            bx = xc + side * float(rng.uniform(4.5, 13.0))
            sc = float(rng.uniform(0.35, 1.05))
        if (bx - 2.6) ** 2 + (bz - 8.2) ** 2 < 14.0:
            continue
        boulders.append({
            "name": f"SandstoneBoulder_{bi:02d}", "x": bx, "z": bz, "bury": -0.28 * sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.28, 0.28)), "rol": float(rng.uniform(-0.32, 0.32)),
            "scale": (sc * float(rng.uniform(0.85, 1.38)), sc * float(rng.uniform(0.50, 0.92)), sc * float(rng.uniform(0.78, 1.25))),
            "var": bi % 4,
        })

    # 4. Wide-Spreading Emergent Borchert-Honda Utah Junipers (Hero frames A1 + left third of A2, opening bright blue sky in right A2 & A3!)
    junipers: list[dict[str, Any]] = [
        {"name": "HeroUtahJuniper",  "x": -3.75, "z":  0.75, "scale": 1.04, "yaw": -0.35, "arch": 0},
        {"name": "CliffScrubJun_R1", "x":  7.90, "z": -5.80, "scale": 0.48, "yaw": -1.35, "arch": 1},
    ]
    guild_centers = []
    for gi in range(28):
        gz = float(rng.uniform(-102.0, 64.0))
        xc = float(arroyo_creek_center_x(gz))
        side = -1.0 if (gi % 2 == 0) else 1.0
        gx = xc + side * float(rng.uniform(7.5, 44.0))
        guild_centers.append((gx, gz))
    for ji in range(1800):
        if len(junipers) >= 155:
            break
        gcx, gcz = guild_centers[ji % len(guild_centers)]
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.exponential(4.2))
        jx = float(np.clip(gcx + math.cos(ang) * rad, -118.0, 118.0))
        jz = float(np.clip(gcz + math.sin(ang) * rad, -118.0, 118.0))
        if (jx - 2.6) ** 2 + (jz - 8.2) ** 2 < 26.0:
            continue
        # Keep right Wingate cliff wall, foreground creek corridor & left mid-vista silhouette clean!
        if (jx > 2.5 and -36.0 < jz < 10.0) or (-9.0 < jx < 5.5 and -42.0 < jz < 8.5):
            continue
        if _sample(water_d_np, jx, jz) > 0.02:
            continue
        if _sample(slope_np, jx, jz) > 0.45:
            continue
        if any((jx - o["x"]) ** 2 + (jz - o["z"]) ** 2 < 5.5 for o in junipers):
            continue
        junipers.append({
            "name": f"UtahJuniper_{len(junipers):03d}", "x": jx, "z": jz,
            "scale": float(rng.uniform(0.55, 1.05)), "yaw": float(rng.uniform(0, 6.28)),
            "arch": len(junipers) % 2,
        })

    # 5. Lush Billowing Silvery Desert Sagebrush framing BOTH flanks of the exposed Hero Juniper trunk & Driftwood Log!
    sagebrush: list[dict[str, Any]] = [
        {"x": -5.15, "z":  1.85, "scale": 1.38, "yaw": 0.40, "variant": 0},
        {"x": -4.85, "z":  2.95, "scale": 1.24, "yaw": 1.85, "variant": 1},
        {"x": -5.35, "z":  0.65, "scale": 1.32, "yaw": 3.10, "variant": 2},
        {"x": -2.15, "z": -0.85, "scale": 1.26, "yaw": 2.90, "variant": 2},
        {"x": -2.75, "z": -1.75, "scale": 1.32, "yaw": 0.95, "variant": 0},
        {"x": -3.85, "z": -2.45, "scale": 1.28, "yaw": 3.40, "variant": 1},
    ]
    for si in range(1800):
        if len(sagebrush) >= 240:
            break
        sz = float(rng.uniform(-58.0, 20.0)) if si < 1100 else float(rng.uniform(-98.0, 56.0))
        xc = float(arroyo_creek_center_x(sz))
        side = -1.0 if (si % 2 == 0) else 1.0
        sx = xc + side * float(rng.uniform(2.5, 14.0))
        if (sx - 2.6) ** 2 + (sz - 8.2) ** 2 < 10.0:
            continue
        # Keep sunlit left golden beach (C1), Hero Juniper trunk view & Driftwood Log 100% clear of blocking shrubs!
        if sx < -0.5 and 0.4 < sz < 8.5 and sx > -4.6:
            continue
        haw = _sample(elev_np, sx, sz) - _sample(water_y_np, sx, sz)
        if haw < 0.16 or haw > 2.85:
            continue
        if _sample(slope_np, sx, sz) > 0.40:
            continue
        if any((sx - o["x"]) ** 2 + (sz - o["z"]) ** 2 < 0.85 for o in sagebrush):
            continue
        sagebrush.append({
            "x": sx, "z": sz, "scale": float(rng.uniform(0.70, 1.36)),
            "yaw": float(rng.uniform(0, 6.28)), "variant": len(sagebrush) % 3,
        })

    # Lush golden-green canyon sedge & fountain bunchgrass tufts hugging the sunlit left sandbank & creek bend (C1/C2/B2!)
    reeds: list[dict[str, Any]] = [
        {"x": -0.95, "z": -0.25, "scale": 1.65, "yaw": 0.30, "variant": 0},
        {"x": -0.80, "z": -0.85, "scale": 1.75, "yaw": 1.40, "variant": 1},
        {"x": -1.20, "z": -1.45, "scale": 1.58, "yaw": 2.70, "variant": 2},
        {"x": -1.55, "z": -2.15, "scale": 1.62, "yaw": 3.90, "variant": 3},
        {"x": -0.68, "z": -2.90, "scale": 1.55, "yaw": 5.10, "variant": 0},
        {"x": -2.70, "z":  1.75, "scale": 1.25, "yaw": 0.80, "variant": 1},
        {"x": -2.35, "z":  4.65, "scale": 1.35, "yaw": 2.20, "variant": 2},
        {"x": -1.95, "z":  4.95, "scale": 1.28, "yaw": 4.10, "variant": 3},
    ]
    for ri in range(1500):
        if len(reeds) >= 440:
            break
        rz = float(rng.uniform(-42.0, 14.0)) if ri < 1050 else float(rng.uniform(-82.0, 32.0))
        xc = float(arroyo_creek_center_x(rz))
        side = -1.0 if (ri % 2 == 0) else 1.0
        rx = xc + side * float(rng.uniform(1.25, 6.4))
        if (rx - 2.6) ** 2 + (rz - 8.2) ** 2 < 4.5:
            continue
        haw = _sample(elev_np, rx, rz) - _sample(water_y_np, rx, rz)
        if haw < 0.02 or haw > 1.75:
            continue
        if any((rx - o["x"]) ** 2 + (rz - o["z"]) ** 2 < 0.19 for o in reeds):
            continue
        reeds.append({
            "x": rx, "z": rz, "scale": float(rng.uniform(0.75, 1.58)),
            "yaw": float(rng.uniform(0, 6.28)), "variant": len(reeds) % 4,
        })

    # 6. First-Principles Fuller-Thompson Graded + PBD Non-Overlapping Settled Multi-Mineral River Stones (3,600!)
    cobbles = settle_river_cobbles_pbd(
        lambda x, z: _sample(elev_np, x, z),
        lambda x, z: _sample(water_y_np, x, z),
        lambda z: float(arroyo_creek_center_x(z)),
        seed=seed,
        n_target=3600,
        pbd_iters=12,
    )

    solve_s = time.perf_counter() - t0
    metrics = {
        "solve_s": round(solve_s, 2),
        "valley_size_m": valley_size_m,
        "horizon_size_m": horizon_size_m,
        "canyon_elev_span_m": [round(float(elev_np.min()), 2), round(float(elev_np.max()), 2)],
        "mesa_peak_m": round(float(elev_h_np.max()), 1),
        "junipers": len(junipers),
        "sagebrush": len(sagebrush),
        "reeds": len(reeds),
        "slabs": len(slabs),
        "boulders": len(boulders),
        "cobbles": len(cobbles),
    }

    return RedRockWorldState(
        seed=seed, valley_size_m=valley_size_m, valley_n=valley_n,
        horizon_size_m=horizon_size_m, horizon_n=horizon_n,
        elev_m=elev_np, water_y_m=water_y_np, water_depth_m=water_d_np,
        moisture=moisture_np, sand_mask=sand_np,
        horizon_elev_m=elev_h_np, horizon_cliff_mask=cliff_h_np, horizon_caprock_mask=caprock_h_np,
        boulders=boulders, slabs=slabs, junipers=junipers,
        sagebrush=sagebrush, reeds=reeds, cobbles=cobbles,
        metrics=metrics,
    )
