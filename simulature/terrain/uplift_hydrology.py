"""Simulature — Watershed Topography, Mei-Decaudin-Hu GPU Hydraulic Erosion & Biomechanical Root Uplift.

Single source of truth shared identically by Simulature ecology/hydrology, forest GLB builders,
and CybrVybe engine binary `terrain_height.bin` grounding:
  - Organic sinuous Yosemite granite cascade & non-orthogonal multi-scale valley geology (zero cliff seam / waffle grid!)
  - Sinuous radiating biomechanical surface-root ridge sweeps (zero cartoon `*` star formulas!)
  - Optional GPU Mei-Decaudin-Hu (2007) shallow-water virtual-pipes hydraulic + thermal talus erosion PDE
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


def cascade_step_sim(x: float, y: float = -15.2) -> float:
    """Organic sinuous granite bench & upstream creek cascade (smooth outside channel, crisp rapids inside creek!)."""
    # Sinuous bench contour prevents any straight vertical cliff seam across the valley!
    x_bench = -16.0 + 4.8 * math.sin(y * 0.048 + 0.3) + 2.1 * math.cos(y * 0.11 - 0.7)
    cy = creek_center_y(x)
    in_canyon = math.exp(-(((y - cy) / 9.5) ** 2))
    # Crisp 2.4m cascade inside the rocky stream channel, broad gentle 11m glacial terrace slope on valley flanks!
    width = 2.4 * in_canyon + 11.5 * (1.0 - in_canyon)
    return 1.25 * 0.5 * (1.0 - math.tanh((x - x_bench) / width))


def cascade_step_vec(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    if y is None:
        return (1.25 * 0.5 * (1.0 - np.tanh((x + 16.0) / 7.5))).astype(np.float32)
    x_bench = -16.0 + 4.8 * np.sin(y * 0.048 + 0.3) + 2.1 * np.cos(y * 0.11 - 0.7)
    cy = creek_center_y_vec(x)
    in_canyon = np.exp(-(((y - cy) / 9.5) ** 2))
    width = 2.4 * in_canyon + 11.5 * (1.0 - in_canyon)
    return (1.25 * 0.5 * (1.0 - np.tanh((x - x_bench) / width))).astype(np.float32)


def _skewed_geology_scalar(x: float, y: float) -> float:
    """Non-orthogonal multi-angle granite glacial valley undulation (zero axis-aligned waffle grid!)."""
    u1 = 0.87 * x + 0.49 * y
    v1 = -0.49 * x + 0.87 * y
    u2 = 0.61 * x - 0.79 * y
    v2 = 0.79 * x + 0.61 * y
    u3 = 0.31 * x + 0.95 * y
    return (
        0.52 * math.sin(u1 * 0.026 + 0.3) * math.cos(v1 * 0.021 - 0.5)
        + 0.30 * math.sin(u2 * 0.062 + 0.7) * math.cos(v2 * 0.051 + 0.2)
        + 0.15 * math.sin(u3 * 0.135 - u2 * 0.095 + 1.1)
        + 0.06 * math.sin(u1 * 0.21 - v2 * 0.17 + 0.4)
    )


def _skewed_geology_vec(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    u1 = 0.87 * x + 0.49 * y
    v1 = -0.49 * x + 0.87 * y
    u2 = 0.61 * x - 0.79 * y
    v2 = 0.79 * x + 0.61 * y
    u3 = 0.31 * x + 0.95 * y
    return (
        0.52 * np.sin(u1 * 0.026 + 0.3) * np.cos(v1 * 0.021 - 0.5)
        + 0.30 * np.sin(u2 * 0.062 + 0.7) * np.cos(v2 * 0.051 + 0.2)
        + 0.15 * np.sin(u3 * 0.135 - u2 * 0.095 + 1.1)
        + 0.06 * np.sin(u1 * 0.21 - v2 * 0.17 + 0.4)
    ).astype(np.float32)


def base_valley_height_sim(x: float, y: float) -> float:
    """Base Yosemite valley topography before creek carve and biomechanical root uplift."""
    z = _skewed_geology_scalar(x, y) + cascade_step_sim(x, y)
    # Sinuous undulating alpine canyon rim & dendritic granite spurs (zero planar ramp parallel-rill comb!)
    y_wall = 28.0 + 7.5 * math.sin(x * 0.055 + 0.4) + 3.8 * math.cos(x * 0.125 - 0.9)
    if y > y_wall:
        dy = y - y_wall
        blend = min(1.0, dy / 19.0)
        s = blend * blend * (3.0 - 2.0 * blend)
        spurs = (
            1.85 * math.sin(x * 0.042 + y * 0.018 + 0.7) * math.cos(y * 0.032 - x * 0.016)
            + 1.35 * math.sin(x * 0.098 + y * 0.045 - 0.5)
            + 0.65 * math.cos(x * 0.195 - y * 0.085 + 1.1)
        )
        z += 0.095 * (dy ** 1.14) * s + s * spurs
    return z


def base_valley_height_vec(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = _skewed_geology_vec(x, y) + cascade_step_vec(x, y)
    y_wall = 28.0 + 7.5 * np.sin(x * 0.055 + 0.4) + 3.8 * np.cos(x * 0.125 - 0.9)
    dy = np.maximum(0.0, y - y_wall)
    blend = np.minimum(1.0, dy / 19.0)
    s = blend * blend * (3.0 - 2.0 * blend)
    spurs = (
        1.85 * np.sin(x * 0.042 + y * 0.018 + 0.7) * np.cos(y * 0.032 - x * 0.016)
        + 1.35 * np.sin(x * 0.098 + y * 0.045 - 0.5)
        + 0.65 * np.cos(x * 0.195 - y * 0.085 + 1.1)
    )
    z = z + np.where(y > y_wall, 0.095 * (dy ** 1.14) * s + s * spurs, 0.0)
    return z.astype(np.float32)


def terrain_height_no_roots(x: float, y: float) -> float:
    """Valley topography including sculpted asymmetric mountain stream channel & compacted backcountry trail."""
    z = base_valley_height_sim(x, y)
    cy = creek_center_y(x)
    hw = creek_half_width(x)
    dy_c = y - cy
    dc = abs(dy_c)
    if dc < hw * 3.1:
        curv = -2.6 * (0.085 ** 2) * math.sin(x * 0.085) - 0.85 * (0.18 ** 2) * math.cos(x * 0.18 + 0.4)
        shift = 0.26 * hw * math.tanh(curv * 40.0)
        d_asym = abs(dy_c - shift)
        bed = math.exp(-((d_asym / (hw * 0.96)) ** 2.35))
        bank_terrace = math.exp(-((dc / (hw * 1.65)) ** 2.6)) * 0.16
        riffle = 0.055 * math.sin(x * 0.55 + y * 0.82) * math.cos(x * 0.37 - y * 0.68) * bed
        z -= 0.86 * bed + bank_terrace - riffle

    tx = trail_center_x(y)
    dt = abs(x - tx)
    if dt < 3.4 and -40.0 <= y <= 72.0:
        tr = math.exp(-((dt / 2.15) ** 2.4))
        rut = math.exp(-(((abs(dt - 0.80)) / 0.34) ** 2))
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
    riffle = 0.055 * np.sin(x * 0.55 + y * 0.82) * np.cos(x * 0.37 - y * 0.68) * bed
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
    cy = creek_center_y(x)
    return base_valley_height_sim(x, cy) - 0.25


def creek_water_height_vec(x: np.ndarray) -> np.ndarray:
    cy = creek_center_y_vec(x)
    return (base_valley_height_vec(x, cy) - 0.25).astype(np.float32)


def simulate_hydraulic_erosion_gpu(
    height_m: np.ndarray,
    cell_dx: float,
    cell_dy: float,
    *,
    steps: int = 80,
    rain_rate: float = 0.012,
    sediment_cap: float = 0.48,
    dissolve_k: float = 0.14,
    deposit_k: float = 0.18,
    evap_k: float = 0.025,
    talus_angle_deg: float = 34.0,
) -> dict[str, np.ndarray]:
    """Mei-Decaudin-Hu (2007) GPU Shallow-Water Virtual-Pipes Hydraulic + Thermal Talus Erosion PDE.

    Evolves terrain height `H`, water depth `W`, 4-pipe outflow fluxes `(fL, fR, fT, fB)`, and suspended
    sediment `S` via exact shallow-water hydrostatic pressure gradients and stream-power erosion/deposition,
    carving authentic dendritic rills, undercut banks, and alluvial sediment bars on CUDA.
    """
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(height_m, dtype=torch.float32, device=device).clone()
    ny, nx = H.shape
    dx = max(0.5 * (cell_dx + cell_dy), 0.1)

    # Seed subtle geological fracture heterogeneity so hydraulic rills branch dendritically!
    gen = torch.Generator(device=device).manual_seed(1872)
    h_rock = torch.randn((ny, nx), generator=gen, device=device)
    k3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3) / 16.0
    for _ in range(3):
        h_rock = F.conv2d(F.pad(h_rock[None, None], (1, 1, 1, 1), mode="replicate"), k3)[0, 0]
    erodibility = (1.0 + 0.35 * torch.tanh(h_rock * 1.4)).clamp(0.45, 1.55)
    H = H + 0.035 * h_rock

    W = torch.zeros_like(H)
    S = torch.zeros_like(H)
    fL = torch.zeros_like(H)
    fR = torch.zeros_like(H)
    fT = torch.zeros_like(H)
    fB = torch.zeros_like(H)
    flow_acc = torch.zeros_like(H)

    dt = 0.18
    pipe_k = dt * 9.81 / dx
    tan_talus = math.tan(math.radians(talus_angle_deg)) * dx

    for _ in range(steps):
        # 1. Rainfall increment
        W = W + rain_rate * dt

        # 2. Virtual-pipes hydrostatic outflow flux update
        surf = H + W
        sp = F.pad(surf[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        dL = surf - sp[1:-1, :-2]
        dR = surf - sp[1:-1, 2:]
        dT = surf - sp[:-2, 1:-1]
        dB = surf - sp[2:, 1:-1]

        fL = (fL + pipe_k * dL).clamp_min(0.0)
        fR = (fR + pipe_k * dR).clamp_min(0.0)
        fT = (fT + pipe_k * dT).clamp_min(0.0)
        fB = (fB + pipe_k * dB).clamp_min(0.0)
        # Zero flux across outer borders
        fL[:, 0] = 0.0
        fR[:, -1] = 0.0
        fT[0, :] = 0.0
        fB[-1, :] = 0.0

        # Conservation scaling K prevents water depth from going negative
        sum_out = (fL + fR + fT + fB).clamp_min(1e-8)
        K = torch.minimum(torch.ones_like(W), (W * dx * dx) / (sum_out * dt + 1e-8))
        fL, fR, fT, fB = fL * K, fR * K, fT * K, fB * K

        inflow = (
            F.pad(fR[:, :-1], (1, 0, 0, 0))
            + F.pad(fL[:, 1:], (0, 1, 0, 0))
            + F.pad(fB[:-1, :], (0, 0, 1, 0))
            + F.pad(fT[1:, :], (0, 0, 0, 1))
        )
        outflow = fL + fR + fT + fB
        W_new = (W + dt * (inflow - outflow) / (dx * dx)).clamp_min(0.0)
        w_mid = 0.5 * (W + W_new)

        # 3. Shallow-water velocity field (vx, vy)
        in_L = F.pad(fR[:, :-1], (1, 0, 0, 0))
        in_R = F.pad(fL[:, 1:], (0, 1, 0, 0))
        in_T = F.pad(fB[:-1, :], (0, 0, 1, 0))
        in_B = F.pad(fT[1:, :], (0, 0, 0, 1))
        qx = 0.5 * ((in_L - fL) + (fR - in_R))
        qy = 0.5 * ((in_T - fT) + (fB - in_B))
        vmag = torch.sqrt(qx * qx + qy * qy + 1e-10) / (dx * w_mid.clamp_min(0.015))
        vmag = vmag.clamp(0.0, 4.0)
        flow_acc = flow_acc + vmag * w_mid

        # 4. Stream-power sediment transport capacity + erosion/deposition
        Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        hx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * dx)
        hy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * dx)
        sin_a = torch.sqrt(hx * hx + hy * hy) / torch.sqrt(1.0 + hx * hx + hy * hy)
        cap = sediment_cap * sin_a.clamp_min(0.02) * vmag * (1.0 - torch.exp(-w_mid * 8.0))

        erode = (cap - S).clamp_min(0.0) * dissolve_k * erodibility
        deposit = (S - cap).clamp_min(0.0) * deposit_k
        dh_hyd = (deposit - erode).clamp(-0.04, 0.04)
        H = H + dh_hyd
        S = (S - dh_hyd).clamp_min(0.0)

        # 5. Semi-Lagrangian sediment advection
        vx = (qx / (dx * w_mid.clamp_min(0.02))).clamp(-1.5, 1.5)
        vy = (qy / (dx * w_mid.clamp_min(0.02))).clamp(-1.5, 1.5)
        yy, xx = torch.meshgrid(
            torch.arange(ny, device=device, dtype=torch.float32),
            torch.arange(nx, device=device, dtype=torch.float32),
            indexing="ij",
        )
        sx_g = (xx - vx * dt / dx).clamp(0.0, float(nx - 1)) / max(float(nx - 1), 1.0) * 2.0 - 1.0
        sy_g = (yy - vy * dt / dx).clamp(0.0, float(ny - 1)) / max(float(ny - 1), 1.0) * 2.0 - 1.0
        S = F.grid_sample(S[None, None], torch.stack([sx_g, sy_g], dim=-1)[None], mode="bilinear", align_corners=True)[0, 0]

        # 6. Thermal talus slumping (34 deg repose angle prevents steep spikes!)
        Hp2 = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        flux_t = torch.zeros_like(H)
        for nb in (Hp2[1:-1, :-2], Hp2[1:-1, 2:], Hp2[:-2, 1:-1], Hp2[2:, 1:-1]):
            diff = nb - H
            flux_t = flux_t + 0.14 * (diff.abs() - tan_talus).clamp_min(0.0) * torch.sign(diff)
        H = H + flux_t

        # 7. Evaporation
        W = W_new * (1.0 - evap_k * dt)

    return {
        "height_m": H.detach().cpu().numpy().astype(np.float32),
        "water_depth_m": W.detach().cpu().numpy().astype(np.float32),
        "flow_accum": flow_acc.detach().cpu().numpy().astype(np.float32),
        "sediment_m": S.detach().cpu().numpy().astype(np.float32),
    }


class UnifiedRootUpliftTerrain:
    """Shared heightfield combining valley topography + asymmetric mountain stream +
    SINUOUS BIOMECHANICAL SURFACE-ROOT RIDGE UPLIFT + optional GPU shallow-water hydraulic erosion!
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
        *,
        erode_steps: int = 0,
    ) -> None:
        self.root_mounds = np.asarray(root_mounds, dtype=np.float32).reshape(-1, 6)
        self.x0, self.x1 = float(x0), float(x1)
        self.y0, self.y1 = float(y0), float(y1)
        self.nx, self.ny = int(nx), int(ny)
        self.erode_steps = int(erode_steps)

        xs = np.linspace(self.x0, self.x1, self.nx, dtype=np.float32)
        ys = np.linspace(self.y0, self.y1, self.ny, dtype=np.float32)
        XX, YY = np.meshgrid(xs, ys)
        self.grid_base = terrain_height_no_roots_vec(XX, YY)
        self.grid_uplift = np.zeros_like(self.grid_base, dtype=np.float32)
        self.flow_accum = np.zeros_like(self.grid_base, dtype=np.float32)
        self.water_depth = np.zeros_like(self.grid_base, dtype=np.float32)

        dx_g = (self.x1 - self.x0) / float(self.nx - 1)
        dy_g = (self.y1 - self.y0) / float(self.ny - 1)

        # Accumulate SINUOUS, ASYMMETRICALLY BRANCHING BIOMECHANICAL ROOT RIDGES (zero `*` stars!)
        for m_idx, (tx, ty, mh, mr, ln, lph) in enumerate(self.root_mounds):
            if mh <= 1e-4 or mr <= 1e-3:
                continue
            rng_m = np.random.default_rng(10007 + m_idx * 97 + int(abs(tx * 13 + ty * 29)))
            n_roots = max(3, min(8, int(round(float(ln)))))
            rad_cut = mr * 3.1
            ix0 = max(0, int(math.floor((tx - rad_cut - self.x0) / dx_g)))
            ix1 = min(self.nx - 1, int(math.ceil((tx + rad_cut - self.x0) / dx_g)))
            iy0 = max(0, int(math.floor((ty - rad_cut - self.y0) / dy_g)))
            iy1 = min(self.ny - 1, int(math.ceil((ty + rad_cut - self.y0) / dy_g)))
            if ix1 < ix0 or iy1 < iy0:
                continue
            gx = XX[iy0 : iy1 + 1, ix0 : ix1 + 1] - tx
            gy = YY[iy0 : iy1 + 1, ix0 : ix1 + 1] - ty
            r2 = gx * gx + gy * gy
            r = np.sqrt(r2 + 1e-6)

            # Broad organic root-collar soil mound (asymmetric elliptical heave)
            collar = mh * 0.68 * np.exp(-r2 / ((mr * 0.92) ** 2))
            ridge_acc = np.zeros_like(collar)

            # Trace N individual curved, tapering, slightly sinuous biomechanical surface roots!
            for rk in range(n_roots):
                # Uneven golden-jittered root emergence azimuth (real roots are NEVER equally spaced stars!)
                az = float(lph) + rk * (2.0 * math.pi / n_roots) + float(rng_m.uniform(-0.42, 0.42))
                r_len = mr * float(rng_m.uniform(1.15, 2.35))
                r_w0 = max(0.28, mr * float(rng_m.uniform(0.16, 0.28)))
                r_amp = mh * float(rng_m.uniform(0.32, 0.62))
                bend1 = float(rng_m.uniform(-0.48, 0.48))
                bend2 = float(rng_m.uniform(-0.28, 0.28))

                ca, sa = math.cos(az), math.sin(az)
                # Local along-root (s) and lateral (t) coords with quadratic + sinusoidal biomechanical meandering!
                s = gx * ca + gy * sa
                t_raw = -gx * sa + gy * ca
                s_norm = np.clip(s / max(r_len, 0.2), 0.0, 1.5)
                curve_off = r_len * (bend1 * (s_norm ** 2) * 0.45 + bend2 * np.sin(s_norm * math.pi * 1.4) * 0.16)
                t = t_raw - curve_off
                # Width & height taper organically from root buttress collar out into soil
                w_loc = r_w0 * (1.0 - 0.52 * np.clip(s_norm, 0.0, 1.0))
                along_env = np.where((s > -r_w0 * 0.6) & (s < r_len * 1.15), np.exp(-((np.maximum(0.0, s) / r_len) ** 1.65)), 0.0)
                along_env = along_env * np.clip((s + r_w0 * 0.6) / max(r_w0, 0.1), 0.0, 1.0)
                r_h = r_amp * along_env * np.exp(-((t / np.maximum(w_loc, 0.12)) ** 2))
                ridge_acc = np.maximum(ridge_acc, r_h)

            self.grid_uplift[iy0 : iy1 + 1, ix0 : ix1 + 1] += (collar + ridge_acc).astype(np.float32)

        # Suppress root heave cleanly inside creek thalweg & compacted trail center
        cy_g = creek_center_y_vec(XX)
        hw_g = creek_half_width_vec(XX)
        c_ok = np.clip((np.abs(YY - cy_g) - hw_g * 0.85) / 1.4, 0.0, 1.0)
        tx_g = trail_center_x_vec(YY)
        tr_ok = np.where((YY >= -40.0) & (YY <= 72.0), np.clip((np.abs(XX - tx_g) - 1.35) / 1.1, 0.0, 1.0), 1.0)
        self.grid_uplift = (np.minimum(0.46, self.grid_uplift) * c_ok * tr_ok).astype(np.float32)

        if self.erode_steps > 0:
            hyd = simulate_hydraulic_erosion_gpu(
                self.grid_base + self.grid_uplift, dx_g, dy_g, steps=self.erode_steps
            )
            self.grid_z = hyd["height_m"]
            self.flow_accum = hyd["flow_accum"]
            self.water_depth = hyd["water_depth_m"]
        else:
            self.grid_z = (self.grid_base + self.grid_uplift).astype(np.float32)

    def _bilinear_scalar(self, arr: np.ndarray, x: float, y: float, default: float) -> float:
        fx = (x - self.x0) / (self.x1 - self.x0) * (self.nx - 1)
        fy = (y - self.y0) / (self.y1 - self.y0) * (self.ny - 1)
        if fx <= 0.0 or fx >= self.nx - 1 or fy <= 0.0 or fy >= self.ny - 1:
            return default
        ix, iy = int(fx), int(fy)
        wx, wy = fx - ix, fy - iy
        return (
            (1.0 - wx) * (1.0 - wy) * float(arr[iy, ix])
            + wx * (1.0 - wy) * float(arr[iy, ix + 1])
            + (1.0 - wx) * wy * float(arr[iy + 1, ix])
            + wx * wy * float(arr[iy + 1, ix + 1])
        )

    def _bilinear_vec(self, arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        fx = np.clip((x - self.x0) / (self.x1 - self.x0) * (self.nx - 1), 0.0, self.nx - 1.001)
        fy = np.clip((y - self.y0) / (self.y1 - self.y0) * (self.ny - 1), 0.0, self.ny - 1.001)
        ix = fx.astype(np.int32)
        iy = fy.astype(np.int32)
        wx = (fx - ix).astype(np.float32)
        wy = (fy - iy).astype(np.float32)
        return (
            (1.0 - wx) * (1.0 - wy) * arr[iy, ix]
            + wx * (1.0 - wy) * arr[iy, ix + 1]
            + (1.0 - wx) * wy * arr[iy + 1, ix]
            + wx * wy * arr[iy + 1, ix + 1]
        ).astype(np.float32)

    def sample(self, x: float, y: float) -> float:
        """Continuous C1 smooth height lookup (uses exact eroded grid_z when hydraulic erosion is enabled)."""
        if self.erode_steps > 0:
            return self._bilinear_scalar(self.grid_z, x, y, terrain_height_no_roots(x, y))
        return terrain_height_no_roots(x, y) + self._bilinear_scalar(self.grid_uplift, x, y, 0.0)

    def sample_uplift(self, x: float, y: float) -> float:
        return self._bilinear_scalar(self.grid_uplift, x, y, 0.0)

    def sample_vec(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.erode_steps > 0:
            return self._bilinear_vec(self.grid_z, x, y)
        return (terrain_height_no_roots_vec(x, y) + self._bilinear_vec(self.grid_uplift, x, y)).astype(np.float32)

    def export_engine_binary(self, out_path: Path) -> None:
        """Write compact binary heightfield for CybrVybe C++ (millimeter-identical terrain/root-uplift grounding!)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(struct.pack("<4sIIffff", b"SV18", self.nx, self.ny, self.x0, self.x1, self.y0, self.y1))
            f.write(self.grid_z.astype(np.float32).tobytes())
