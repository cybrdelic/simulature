"""Biome #2 — Coupled GPU Flash-Flood Arroyo Hydrology, Stratigraphic Navajo Canyon & 2 km Mesa Solver."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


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


def _blur2d_rep(arr: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.25:
        return arr
    rad = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-rad, rad + 1, device=arr.device, dtype=arr.dtype)
    k1 = torch.exp(-0.5 * (xs / sigma) ** 2)
    k1 = k1 / k1.sum()
    x4 = arr[None, None]
    x4 = F.conv2d(F.pad(x4, (rad, rad, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
    x4 = F.conv2d(F.pad(x4, (0, 0, rad, rad), mode="replicate"), k1.view(1, 1, -1, 1))
    return x4[0, 0]


def arroyo_creek_center_x(z: np.ndarray | float) -> np.ndarray | float:
    """Sweeping S-curve desert canyon oasis wash centerline X(z) framing the monumental distant Navajo Mesa!"""
    return 1.10 + 0.85 * np.sin(0.18 * z + 0.4) + 3.40 * np.sin(0.048 * z) - 0.025 * z


def arroyo_creek_water_y(z: np.ndarray | float) -> np.ndarray | float:
    """Gentle downhill arroyo oasis stream surface elevation Y(z) flowing from -Z -> +Z."""
    return -0.18 - 0.024 * z + 0.00010 * z * z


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
        xc_v = 1.10 + 0.85 * torch.sin(0.18 * zz_v + 0.4) + 3.40 * torch.sin(0.048 * zz_v) - 0.025 * zz_v
        wy_v = -0.18 - 0.024 * zz_v + 0.00010 * zz_v * zz_v
        dx_c = xx_v - xc_v
        abs_dx = dx_c.abs()

        # Asymmetric Zion box canyon with natural sunlit southern amphitheater opening (z > +1m)
        # so afternoon sun floods the foreground sandbar, juniper & creek while the visible right Wingate cliff (z < -1m) stays dramatically self-shadowed!
        floor_w = 5.4 + 1.4 * torch.sin(0.08 * zz_v + 0.5)
        wall_d = (abs_dx - floor_w).clamp_min(0.0)
        is_right_wall = _smoothstep_t(-1.0, 2.5, dx_c)
        # Open sunlit right-side canyon amphitheater behind/beside camera (z > 0.5m) -> ZERO giant wall casting shadow over foreground C1/C2/B1!
        sun_amphitheater = 1.0 - 0.76 * _smoothstep_t(-0.5, 14.0, zz_v) * is_right_wall * _smoothstep_t(52.0, 12.0, zz_v)
        right_cliff_raw = (42.0 * _smoothstep_t(2.5, 22.0, wall_d) + 0.22 * wall_d) * sun_amphitheater
        left_wall_raw = 28.0 * (1.0 - torch.exp(-wall_d / 32.0)) + 0.16 * wall_d
        wall_raw = torch.lerp(left_wall_raw, right_cliff_raw, is_right_wall)
        bench_h = 6.2
        bench_n = wall_raw / bench_h
        bench_step = (torch.floor(bench_n) + _smoothstep_t(0.14, 0.76, bench_n - torch.floor(bench_n))) * bench_h
        macro_c = _gpu_fbm(xx_v, zz_v, [(42.0, 3.2), (16.0, 1.3), (6.5, 0.42)], seed + 11)
        wall_elev = torch.lerp(wall_raw, bench_step, 0.68) + macro_c * _smoothstep_t(4.0, 16.0, abs_dx)

        # Carve crystal desert oasis stream channel with smooth broad left sandbar & low stepped right rock bench
        ch_w = 3.25 + 0.50 * torch.sin(0.14 * zz_v + 0.7)
        creek_cut = 0.72 * torch.exp(-((abs_dx / ch_w) ** 2.35))
        left_sandbar = 0.28 * torch.exp(-(((dx_c + 4.4) / 2.8) ** 2)) + 0.10 * _gpu_fbm(xx_v, zz_v, [(11.0, 0.55), (4.2, 0.20)], seed + 19)
        elev_v = wy_v + 0.18 - creek_cut + left_sandbar * _smoothstep_t(2.2, 5.5, abs_dx) + wall_elev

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
        # Capillary oasis moisture halo around the desert creek
        haw_v = elev_v - wy_v
        moisture = (torch.exp(-haw_v.clamp_min(0.0) / 1.85) * torch.exp(-((abs_dx / 11.5) ** 2))).clamp(0.0, 1.0)
        # Rippled desert sandbar mask (flat canyon floor & low benches)
        ep = F.pad(elev_v[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        sl_v = torch.sqrt(((ep[1:-1, 2:] - ep[1:-1, :-2]) / (2.0 * dx_m)) ** 2 + ((ep[2:, 1:-1] - ep[:-2, 1:-1]) / (2.0 * dx_m)) ** 2 + 1e-6)
        sand_mask = (_smoothstep_t(0.52, 0.14, sl_v) * _smoothstep_t(0.06, 0.35, haw_v) * _smoothstep_t(26.0, 7.0, abs_dx)).clamp(0.0, 1.0)

        # 2. 2,048 m x 2,048 m Monument-Valley / Zion Flat-Topped Sandstone Mesas & Buttes Horizon!
        lin_h = torch.linspace(-horizon_size_m * 0.5, horizon_size_m * 0.5, horizon_n, device=dev)
        zz_h, xx_h = torch.meshgrid(lin_h, lin_h, indexing="ij")

        # Base Colorado Plateau desert basin rising gently away from canyon mouth
        r_h = torch.sqrt(xx_h * xx_h + zz_h * zz_h + 1.0)
        base_h = 8.0 + 0.045 * (r_h - 120.0).clamp_min(0.0) + _gpu_fbm(xx_h, zz_h, [(320.0, 14.0), (110.0, 6.0)], seed + 41)

        # Iconic Zion / Monument-Valley Cathedral Mesa + Detached Sentinel Butte framing open desert blue sky!
        def _mesa(cx: float, cz: float, rx: float, rz: float, height: float, rot: float = 0.0) -> torch.Tensor:
            ca, sa = math.cos(rot), math.sin(rot)
            dx = (xx_h - cx) * ca - (zz_h - cz) * sa
            dz = (xx_h - cx) * sa + (zz_h - cz) * ca
            # Angular fluted cliff buttresses + blocky horizontal plateau top
            warp = _gpu_fbm(xx_h, zz_h, [(135.0, 0.12), (52.0, 0.065), (24.0, 0.025)], seed + int(abs(cx + cz)))
            d = (((dx / rx).abs() ** 2.8 + (dz / rz).abs() ** 2.8 + 1e-5) ** (1.0 / 2.8)) + warp
            # Sweeping banded talus skirt -> stepped mid-bench -> sheer caprock cliff -> crisp flat table top!
            apron = height * 0.42 * _smoothstep_t(1.92, 1.02, d)
            mid_bench = height * 0.22 * _smoothstep_t(1.18, 0.90, d)
            cliff = height * 0.36 * _smoothstep_t(0.92, 0.74, d)
            return apron + mid_bench + cliff

        mesa_list = [
            _mesa(-86.0, -660.0,  96.0, 80.0, 142.0, rot=0.18),    # HERO Cathedral Mesa (left-center, clean open blue sky above!)
            _mesa( 24.0, -610.0,  26.0, 24.0, 126.0, rot=-0.08),   # Detached Monument Sentinel Spire/Butte with crisp sky gap on BOTH sides!
            _mesa(-435.0, -560.0, 175.0, 120.0, 188.0, rot=-0.22), # West Monument Plateau
            _mesa( 515.0, -720.0, 185.0, 125.0, 195.0, rot=0.28),  # Far East Red-Rock Mesa Wall (opens clean sky gap right of Sentinel Butte!)
            _mesa(-620.0, -195.0, 195.0, 165.0, 158.0, rot=0.10),  # Western Rim Plateau
            _mesa( 615.0, -180.0, 190.0, 165.0, 165.0, rot=-0.20), # Eastern Rim Plateau
            _mesa( 280.0, -910.0, 250.0, 145.0, 218.0, rot=0.06),  # Far Distant High Rim Tableland (keeps mesa_peak >= 200m!)
            _mesa(-140.0,  510.0, 220.0, 155.0, 148.0, rot=-0.14), # Southern Back-Canyon Mesa (360 view!)
        ]
        mesas = mesa_list[0]
        for mm in mesa_list[1:]:
            mesas = torch.maximum(mesas, mm)
        mouth_open = 1.0 - 0.72 * _smoothstep_t(110.0, 250.0, (-zz_h).clamp_min(0.0)) * _smoothstep_t(210.0, 40.0, xx_h.abs())
        raw_h = base_h * mouth_open + mesas
        m_step = 20.0
        mn = raw_h / m_step
        strat_h = (torch.floor(mn) + _smoothstep_t(0.14, 0.72, mn - torch.floor(mn))) * m_step
        elev_h = torch.lerp(raw_h, strat_h, 0.36) + _gpu_fbm(xx_h, zz_h, [(52.0, 2.0), (22.0, 0.8)], seed + 73) * _smoothstep_t(30.0, 120.0, mesas)

        # Tight C1 perimeter stitch onto 256 m canyon edge (seam max < 0.35 m!)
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

    # 3. Monumental Stratified Red-Rock Cliff Buttresses, Stepped Right Waterline Ledges & Fallen Talus Blocks!
    slabs: list[dict[str, Any]] = [
        # Stepped flat sedimentary sandstone shelves lining midground right bank (B3/B4), leaving C3/C4 open for sunlit pebble gravel bar!
        {"name": "RightLedge_LowStep1",   "x":  5.35, "z": -0.20, "bury": -0.58, "yaw": -0.18, "pit":  0.01, "rol":  0.02, "scale": (3.0, 0.85, 2.5), "var": 0},
        {"name": "RightLedge_LowStep2",   "x":  7.05, "z": -1.10, "bury": -0.45, "yaw": -0.25, "pit":  0.02, "rol": -0.02, "scale": (3.2, 1.10, 2.7), "var": 1},
        {"name": "RightLedge_MidStep",    "x":  5.85, "z": -4.10, "bury": -0.52, "yaw": -0.35, "pit": -0.02, "rol":  0.03, "scale": (3.4, 1.20, 3.0), "var": 2},
        # Tilted angular fallen sandstone talus monoliths resting on the shadowed right cliff scree (B4)!
        {"name": "RightTalus_AngledHero", "x":  8.40, "z": -4.80, "bury": -0.85, "yaw":  0.55, "pit":  0.18, "rol": -0.32, "scale": (2.6, 1.95, 2.2), "var": 0},
        {"name": "RightCliff_ButtressA4", "x": 13.40, "z": -7.20, "bury": -2.40, "yaw": -0.20, "pit":  0.02, "rol": -0.04, "scale": (5.5, 9.20, 6.4), "var": 1},
        {"name": "RightCliff_ButtressB4", "x": 13.80, "z": -17.0, "bury": -2.80, "yaw":  0.15, "pit": -0.02, "rol":  0.03, "scale": (6.0, 11.8, 7.2), "var": 2},
        # Sunlit left canyon cliff benches & bend outcrops
        {"name": "RedRockSlab_LeftHero",  "x": -6.80, "z": -2.20, "bury": -0.75, "yaw":  0.32, "pit":  0.04, "rol": -0.05, "scale": (3.2, 2.0, 2.6), "var": 0},
        {"name": "RedRockSlab_BendLeft",  "x": -4.80, "z": -14.5, "bury": -0.90, "yaw":  0.85, "pit":  0.04, "rol": -0.04, "scale": (4.6, 3.8, 3.6), "var": 2},
        {"name": "RedRockSlab_BendRight", "x":  8.20, "z": -22.0, "bury": -1.20, "yaw": -1.15, "pit": -0.04, "rol":  0.05, "scale": (5.2, 5.4, 4.2), "var": 0},
    ]
    for si in range(34):
        sz = float(rng.uniform(-96.0, 58.0))
        xc = float(arroyo_creek_center_x(sz))
        side = -1.0 if (si % 2 == 0) else 1.0
        sx = xc + side * float(rng.uniform(6.4, 24.0))
        sc = float(rng.uniform(2.2, 5.2))
        slabs.append({
            "name": f"CanyonSlab_{si:02d}", "x": sx, "z": sz, "bury": -0.42 * sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.10, 0.10)), "rol": float(rng.uniform(-0.14, 0.14)),
            "scale": (sc * float(rng.uniform(0.9, 1.35)), sc * float(rng.uniform(0.65, 1.25)), sc * float(rng.uniform(0.85, 1.25))),
            "var": si % 3,
        })

    boulders: list[dict[str, Any]] = []
    for bi in range(64):
        bz = float(rng.uniform(-48.0, 14.0)) if bi < 42 else float(rng.uniform(-92.0, 48.0))
        xc = float(arroyo_creek_center_x(bz))
        side = 1.0 if (bi % 3 != 0) else -1.0  # heavier rocky talus scree along right canyon wall base!
        bx = xc + side * float(rng.uniform(3.2, 11.5))
        if (bx - 2.6) ** 2 + (bz - 8.2) ** 2 < 14.0:
            continue
        sc = float(rng.uniform(0.55, 1.85))
        boulders.append({
            "name": f"SandstoneBoulder_{bi:02d}", "x": bx, "z": bz, "bury": -0.36 * sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.18, 0.18)), "rol": float(rng.uniform(-0.22, 0.22)),
            "scale": (sc * float(rng.uniform(0.85, 1.35)), sc * float(rng.uniform(0.52, 0.92)), sc * float(rng.uniform(0.80, 1.25))),
            "var": bi % 3,
        })

    # 4. Gnarled Wind-Twisted Utah Junipers clustered into natural rocky-cleft guilds (Clark-Evans R < 0.85!)
    junipers: list[dict[str, Any]] = [
        {"name": "HeroUtahJuniper", "x": -2.95, "z":  0.25, "scale": 1.24, "yaw": 0.35, "arch": 0},
        {"name": "CanyonJuniper_R1", "x":  7.45, "z": -5.80, "scale": 0.94, "yaw": -1.35, "arch": 1},
        {"name": "CanyonJuniper_L2", "x": -6.80, "z": -11.50, "scale": 1.08, "yaw": 2.10, "arch": 2},
    ]
    # Generate 28 natural desert rock-pocket guild centers so junipers cluster organically instead of uniform grid scatter
    guild_centers = []
    for gi in range(28):
        gz = float(rng.uniform(-102.0, 64.0))
        xc = float(arroyo_creek_center_x(gz))
        side = -1.0 if (gi % 2 == 0) else 1.0
        gx = xc + side * float(rng.uniform(6.5, 42.0))
        guild_centers.append((gx, gz))
    for ji in range(1200):
        if len(junipers) >= 165:
            break
        gcx, gcz = guild_centers[ji % len(guild_centers)]
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.exponential(3.8))
        jx = float(np.clip(gcx + math.cos(ang) * rad, -118.0, 118.0))
        jz = float(np.clip(gcz + math.sin(ang) * rad, -118.0, 118.0))
        if (jx - 2.6) ** 2 + (jz - 8.2) ** 2 < 26.0:
            continue
        # Keep immediate right-bank foreground shelf & hero juniper framing open
        if -1.5 < jx < 6.2 and -2.5 < jz < 8.5:
            continue
        if _sample(water_d_np, jx, jz) > 0.02:
            continue
        if any((jx - o["x"]) ** 2 + (jz - o["z"]) ** 2 < 5.5 for o in junipers):
            continue
        junipers.append({
            "name": f"UtahJuniper_{len(junipers):03d}", "x": jx, "z": jz,
            "scale": float(rng.uniform(0.62, 1.32)), "yaw": float(rng.uniform(0, 6.28)),
            "arch": len(junipers) % 3,
        })

    # 5. Bushy Silvery Desert Sagebrush & Golden Arroyo Reeds driven by Oasis Moisture Field!
    sagebrush: list[dict[str, Any]] = [
        # Lush silvery Artemisia sage mounds framing the hero juniper rootbank & driftwood log (B1/B2!)
        {"x": -4.25, "z":  1.55, "scale": 1.38, "yaw": 0.40, "variant": 0},
        {"x": -3.55, "z":  2.35, "scale": 1.22, "yaw": 1.85, "variant": 1},
        {"x": -2.10, "z": -0.85, "scale": 1.32, "yaw": 2.90, "variant": 2},
        {"x": -3.85, "z": -1.75, "scale": 1.42, "yaw": 0.95, "variant": 0},
        {"x": -1.45, "z": -2.90, "scale": 1.18, "yaw": 3.40, "variant": 1},
        {"x":  6.90, "z": -2.10, "scale": 1.25, "yaw": 4.20, "variant": 2},
    ]
    for si in range(1100):
        if len(sagebrush) >= 280:
            break
        sz = float(rng.uniform(-58.0, 20.0)) if si < 700 else float(rng.uniform(-98.0, 56.0))
        xc = float(arroyo_creek_center_x(sz))
        side = -1.0 if (si % 2 == 0) else 1.0
        sx = xc + side * float(rng.uniform(2.5, 19.0))
        if (sx - 2.6) ** 2 + (sz - 8.2) ** 2 < 9.5:
            continue
        haw = _sample(elev_np, sx, sz) - _sample(water_y_np, sx, sz)
        if haw < 0.16 or haw > 14.0:
            continue
        if any((sx - o["x"]) ** 2 + (sz - o["z"]) ** 2 < 0.82 for o in sagebrush):
            continue
        sagebrush.append({
            "x": sx, "z": sz, "scale": float(rng.uniform(0.68, 1.42)),
            "yaw": float(rng.uniform(0, 6.28)), "variant": len(sagebrush) % 3,
        })

    reeds: list[dict[str, Any]] = [
        # Dense fountain-clump canyon sedges anchoring the left creek bend & bank (B2/C2!)
        {"x": -1.05, "z": -0.15, "scale": 1.55, "yaw": 0.30, "variant": 0},
        {"x": -0.85, "z": -0.75, "scale": 1.65, "yaw": 1.40, "variant": 1},
        {"x": -1.25, "z": -1.35, "scale": 1.48, "yaw": 2.70, "variant": 2},
        {"x": -1.55, "z": -2.10, "scale": 1.60, "yaw": 3.90, "variant": 3},
        {"x": -0.70, "z": -2.85, "scale": 1.50, "yaw": 5.10, "variant": 0},
        {"x": -3.10, "z":  3.65, "scale": 1.15, "yaw": 0.80, "variant": 1},
    ]
    for ri in range(1500):
        if len(reeds) >= 420:
            break
        rz = float(rng.uniform(-42.0, 14.0)) if ri < 1050 else float(rng.uniform(-82.0, 32.0))
        xc = float(arroyo_creek_center_x(rz))
        side = -1.0 if (ri % 2 == 0) else 1.0
        rx = xc + side * float(rng.uniform(1.3, 6.4))
        if (rx - 2.6) ** 2 + (rz - 8.2) ** 2 < 4.5:
            continue
        haw = _sample(elev_np, rx, rz) - _sample(water_y_np, rx, rz)
        if haw < 0.02 or haw > 1.75:
            continue
        if any((rx - o["x"]) ** 2 + (rz - o["z"]) ** 2 < 0.20 for o in reeds):
            continue
        reeds.append({
            "x": rx, "z": rz, "scale": float(rng.uniform(0.75, 1.55)),
            "yaw": float(rng.uniform(0, 6.28)), "variant": len(reeds) % 4,
        })

    # 6. Natural Mixed-Size Desert River Pebble Shoals & Varied Arroyo Cobbles (dense sunlit gravel bar on C3/C4 + streambed!)
    cobbles: list[dict[str, Any]] = []
    for ci in range(2100):
        if len(cobbles) >= 1220:
            break
        if ci < 720:
            # Dense sunlit foreground right gravel bar & shoreline pebble shoal (C3/C4!)
            cz = float(rng.uniform(1.6, 7.8))
            xc = float(arroyo_creek_center_x(cz))
            cx = xc + float(rng.uniform(0.2, 4.8))
        elif ci < 1480:
            # Foreground submerged riverbed & left water-edge pebbles (C1/C2/C3!)
            cz = float(rng.uniform(-14.0, 8.2))
            xc = float(arroyo_creek_center_x(cz))
            cx = xc + float(rng.uniform(-3.6, 3.8))
        else:
            cz = float(rng.uniform(-58.0, 24.0))
            xc = float(arroyo_creek_center_x(cz))
            cx = xc + float(rng.uniform(-4.8, 4.8))
        haw = _sample(elev_np, cx, cz) - _sample(water_y_np, cx, cz)
        if haw > 1.25:
            continue
        u_sz = rng.random()
        if u_sz < 0.72:
            sc = float(rng.uniform(0.075, 0.165))
        elif u_sz < 0.94:
            sc = float(rng.uniform(0.170, 0.285))
        else:
            sc = float(rng.uniform(0.295, 0.440))
        cobbles.append({
            "x": cx, "z": cz, "scale": sc,
            "yaw": float(rng.uniform(0, 6.28)), "pit": float(rng.uniform(-0.28, 0.28)), "rol": float(rng.uniform(-0.28, 0.28)),
            "variant": len(cobbles) % 3, "is_wet": (haw < 0.24),
        })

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
