"""Simulature — Watershed Topography, Mei-Decaudin-Hu GPU Hydraulic Erosion & Biomechanical Root Uplift.

Single source of truth shared identically by Simulature ecology/hydrology, forest GLB builders,
and CybrVybe engine binary `terrain_height.bin` grounding:
  - Organic sinuous Yosemite granite cascade & non-orthogonal multi-scale valley geology (zero cliff seam / waffle grid!)
  - Sinuous radiating biomechanical surface-root ridge sweeps (zero cartoon `*` star formulas!)
  - Optional GPU Mei-Decaudin-Hu (2007) shallow-water virtual-pipes hydraulic + thermal talus erosion PDE
"""
from __future__ import annotations

import heapq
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
    bedrock_m: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Mei-Decaudin-Hu (2007) GPU Shallow-Water Virtual-Pipes Hydraulic + Thermal Talus Erosion PDE.

    `bedrock_m` (same datum as `height_m`) is an unerodible floor: only the regolith above it can be entrained or slump.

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

    # Seed stratified geological fracture & lithology hardness so rills branch dendritically (zero sawtooth bank comb!)
    gen = torch.Generator(device=device).manual_seed(1872)
    h_rock = torch.randn((ny, nx), generator=gen, device=device)
    k3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3) / 16.0
    for _ in range(4):
        h_rock = F.conv2d(F.pad(h_rock[None, None], (1, 1, 1, 1), mode="replicate"), k3)[0, 0]
    # Horizontal geological strata bands + fracture toughness modulate erodibility realistically
    strata = torch.sin(H * 2.1 + 1.4 * h_rock)
    erodibility = (0.95 + 0.30 * torch.tanh(h_rock * 1.4) + 0.18 * strata).clamp(0.38, 1.55)
    H = H + 0.025 * h_rock
    bed = None if bedrock_m is None else torch.as_tensor(np.ascontiguousarray(bedrock_m, dtype=np.float32), device=device)
    if bed is not None:
        H = torch.maximum(H, bed)

    W = torch.zeros_like(H)
    S = torch.zeros_like(H)
    # 8-Direction Isotropic Virtual Pipes (4 cardinals + 4 1/sqrt(2)-weighted diagonals -> zero axis-aligned bank comb!)
    fL = torch.zeros_like(H); fR = torch.zeros_like(H)
    fT = torch.zeros_like(H); fB = torch.zeros_like(H)
    fTL = torch.zeros_like(H); fTR = torch.zeros_like(H)
    fBL = torch.zeros_like(H); fBR = torch.zeros_like(H)
    flow_acc = torch.zeros_like(H)

    dt = 0.16
    inv_sqrt2 = 0.70710678
    pipe_k = dt * 9.81 / dx
    pipe_kd = pipe_k * inv_sqrt2
    tan_talus = math.tan(math.radians(talus_angle_deg)) * dx
    tan_talus_d = tan_talus * 1.41421356
    yy_g, xx_g = torch.meshgrid(
        torch.arange(ny, device=device, dtype=torch.float32),
        torch.arange(nx, device=device, dtype=torch.float32),
        indexing="ij",
    )

    for _ in range(steps):
        # 1. Rainfall increment
        W = W + rain_rate * dt

        # 2. 8-Pipe isotropic hydrostatic outflow flux update
        surf = H + W
        sp = F.pad(surf[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        dL  = surf - sp[1:-1, :-2]; dR  = surf - sp[1:-1, 2:]
        dT  = surf - sp[:-2, 1:-1]; dB  = surf - sp[2:, 1:-1]
        dTL = surf - sp[:-2, :-2];  dTR = surf - sp[:-2, 2:]
        dBL = surf - sp[2:, :-2];   dBR = surf - sp[2:, 2:]

        fL  = (fL  + pipe_k  * dL).clamp_min(0.0);  fR  = (fR  + pipe_k  * dR).clamp_min(0.0)
        fT  = (fT  + pipe_k  * dT).clamp_min(0.0);  fB  = (fB  + pipe_k  * dB).clamp_min(0.0)
        fTL = (fTL + pipe_kd * dTL).clamp_min(0.0); fTR = (fTR + pipe_kd * dTR).clamp_min(0.0)
        fBL = (fBL + pipe_kd * dBL).clamp_min(0.0); fBR = (fBR + pipe_kd * dBR).clamp_min(0.0)
        # Zero flux across outer borders
        fL[:, 0] = 0.0; fTL[:, 0] = 0.0; fBL[:, 0] = 0.0
        fR[:, -1] = 0.0; fTR[:, -1] = 0.0; fBR[:, -1] = 0.0
        fT[0, :] = 0.0; fTL[0, :] = 0.0; fTR[0, :] = 0.0
        fB[-1, :] = 0.0; fBL[-1, :] = 0.0; fBR[-1, :] = 0.0

        sum_out = (fL + fR + fT + fB + fTL + fTR + fBL + fBR).clamp_min(1e-8)
        K = torch.minimum(torch.ones_like(W), (W * dx * dx) / (sum_out * dt + 1e-8))
        fL, fR, fT, fB = fL * K, fR * K, fT * K, fB * K
        fTL, fTR, fBL, fBR = fTL * K, fTR * K, fBL * K, fBR * K

        in_L  = F.pad(fR[:, :-1], (1, 0, 0, 0))
        in_R  = F.pad(fL[:, 1:], (0, 1, 0, 0))
        in_T  = F.pad(fB[:-1, :], (0, 0, 1, 0))
        in_B  = F.pad(fT[1:, :], (0, 0, 0, 1))
        in_TL = F.pad(fBR[:-1, :-1], (1, 0, 1, 0))
        in_TR = F.pad(fBL[:-1, 1:], (0, 1, 1, 0))
        in_BL = F.pad(fTR[1:, :-1], (1, 0, 0, 1))
        in_BR = F.pad(fTL[1:, 1:], (0, 1, 0, 1))

        inflow = in_L + in_R + in_T + in_B + in_TL + in_TR + in_BL + in_BR
        outflow = fL + fR + fT + fB + fTL + fTR + fBL + fBR
        W_new = (W + dt * (inflow - outflow) / (dx * dx)).clamp_min(0.0)
        w_mid = 0.5 * (W + W_new)

        # 3. Isotropic 8-pipe shallow-water velocity field (vx, vy)
        qx = 0.5 * ((in_L - fL) + (fR - in_R)) + 0.35355 * ((in_TL - fTL) + (in_BL - fBL) + (fTR - in_TR) + (fBR - in_BR))
        qy = 0.5 * ((in_T - fT) + (fB - in_B)) + 0.35355 * ((in_TL - fTL) + (in_TR - fTR) + (fBL - in_BL) + (fBR - in_BR))
        vmag = (torch.sqrt(qx * qx + qy * qy + 1e-10) / (dx * w_mid.clamp_min(0.015))).clamp(0.0, 4.0)
        flow_acc = flow_acc + vmag * w_mid

        # 4. Stream-power sediment transport capacity + bedrock-moderated erosion/deposition
        Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        hx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * dx)
        hy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * dx)
        sin_a = torch.sqrt(hx * hx + hy * hy) / torch.sqrt(1.0 + hx * hx + hy * hy)
        cap = sediment_cap * sin_a.clamp_min(0.02) * vmag * (1.0 - torch.exp(-w_mid * 8.0))

        erode = (cap - S).clamp_min(0.0) * dissolve_k * erodibility
        deposit = (S - cap).clamp_min(0.0) * deposit_k
        dh_hyd = (deposit - erode).clamp(-0.032, 0.032)
        if bed is not None:
            dh_hyd = torch.maximum(dh_hyd, bed - H)
        H = H + dh_hyd
        S = (S - dh_hyd).clamp_min(0.0)

        # 5. Semi-Lagrangian sediment advection
        vx = (qx / (dx * w_mid.clamp_min(0.02))).clamp(-1.5, 1.5)
        vy = (qy / (dx * w_mid.clamp_min(0.02))).clamp(-1.5, 1.5)
        sx_g = (xx_g - vx * dt / dx).clamp(0.0, float(nx - 1)) / max(float(nx - 1), 1.0) * 2.0 - 1.0
        sy_g = (yy_g - vy * dt / dx).clamp(0.0, float(ny - 1)) / max(float(ny - 1), 1.0) * 2.0 - 1.0
        S = F.grid_sample(S[None, None], torch.stack([sx_g, sy_g], dim=-1)[None], mode="bilinear", align_corners=True)[0, 0]

        # 6. 8-Neighbor isotropic thermal talus slumping (34 deg repose angle eliminates steep bank sawtooth!)
        Hp2 = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        full, lo, hi = slice(1, -1), slice(None, -2), slice(2, None)
        pipes = [(0.11, tan_talus, nb) for nb in ((full, lo), (full, hi), (lo, full), (hi, full))]
        pipes += [(0.078, tan_talus_d, nb) for nb in ((lo, lo), (lo, hi), (hi, lo), (hi, hi))]
        # Scale each donor's total outflux to the regolith it holds: mass is conserved and bare rock sheds none
        lim = torch.ones_like(H)
        if bed is not None:
            shed = sum(rate * (H - Hp2[nb] - tan_t).clamp_min(0.0) for rate, tan_t, nb in pipes)
            lim = ((H - bed).clamp_min(0.0) / shed.clamp_min(1e-9)).clamp_max(1.0)
        Lp = F.pad(lim[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        flux_t = torch.zeros_like(H)
        for rate, tan_t, nb in pipes:
            diff = Hp2[nb] - H
            flux_t = flux_t + rate * torch.where(diff > 0.0, Lp[nb], lim) * (diff.abs() - tan_t).clamp_min(0.0) * torch.sign(diff)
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

            # Broad organic root-collar soil mound + subtle windthrow pit-and-mound hummock (zero cartoon starfish!)
            ell_ang = float(rng_m.uniform(0.0, math.pi))
            ce, se = math.cos(ell_ang), math.sin(ell_ang)
            ex = gx * ce + gy * se
            ey = -gx * se + gy * ce
            collar = mh * 0.72 * np.exp(-(ex * ex / ((mr * 1.18) ** 2) + ey * ey / ((mr * 0.88) ** 2)))
            # Subtle leeward pit depression adjacent to older root mounds (authentic forest pit-and-mound micro-relief)
            pit = -mh * 0.16 * np.exp(-(((ex - mr * 1.15) ** 2 + (ey * 1.2) ** 2) / ((mr * 0.85) ** 2)))
            ridge_acc = np.zeros_like(collar)

            # Trace N individual curved, tapering, slightly sinuous biomechanical surface roots!
            for rk in range(n_roots):
                az = float(lph) + rk * (2.0 * math.pi / n_roots) + float(rng_m.uniform(-0.48, 0.48))
                r_len = mr * float(rng_m.uniform(1.10, 2.25))
                r_w0 = max(0.36, mr * float(rng_m.uniform(0.24, 0.38)))
                r_amp = mh * float(rng_m.uniform(0.22, 0.44))
                bend1 = float(rng_m.uniform(-0.55, 0.55))
                bend2 = float(rng_m.uniform(-0.32, 0.32))

                ca, sa = math.cos(az), math.sin(az)
                s = gx * ca + gy * sa
                t_raw = -gx * sa + gy * ca
                s_norm = np.clip(s / max(r_len, 0.2), 0.0, 1.5)
                curve_off = r_len * (bend1 * (s_norm ** 2) * 0.48 + bend2 * np.sin(s_norm * math.pi * 1.5) * 0.18)
                t = t_raw - curve_off
                w_loc = r_w0 * (1.0 - 0.45 * np.clip(s_norm, 0.0, 1.0))
                along_env = np.where((s > -r_w0 * 0.6) & (s < r_len * 1.15), np.exp(-((np.maximum(0.0, s) / r_len) ** 1.55)), 0.0)
                along_env = along_env * np.clip((s + r_w0 * 0.6) / max(r_w0, 0.1), 0.0, 1.0)
                r_h = r_amp * along_env * np.exp(-((t / np.maximum(w_loc, 0.14)) ** 2))
                ridge_acc = np.maximum(ridge_acc, r_h)

            self.grid_uplift[iy0 : iy1 + 1, ix0 : ix1 + 1] += (collar + pit + ridge_acc).astype(np.float32)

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


def generate_biome_terrain(
    biome: str = "yosemite_valley",
    *,
    nx: int = 256,
    ny: int = 256,
    extent_m: float = 120.0,
    erode_steps: int = 85,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Biome-agnostic CUDA geomorphology generator (`yosemite_valley`, `coastal_bluff`, `alpine_cirque`, `alluvial_meander`)."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(-0.5 * extent_m, 0.5 * extent_m, nx, dtype=np.float32)
    ys = np.linspace(-0.5 * extent_m, 0.5 * extent_m, ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Multi-octave spectral tectonic fBm
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    kr = np.sqrt(fx * fx + fy * fy)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=kr.shape)
    spec = np.exp(1j * ph) / np.maximum(kr, 1e-3) ** 1.68
    spec[0, 0] = 0.0
    fbm = np.fft.irfft2(spec, s=(ny, nx)).astype(np.float32)
    fbm /= max(float(fbm.std()), 1e-5)

    if biome == "coastal_bluff":
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, extent_m, beta=2.20, relief_m=9.5, fault_throw_m=2.8, fault_az_deg=90.0, seed=seed)
        H0 = simulate_coastal_wave_cut_pde_gpu(H_cr, extent_m / float(max(nx - 1, 1)), sea_level_m=2.8, wave_dir=(0.0, 1.0), steps=40)
    elif biome == "alpine_cirque":
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, extent_m, beta=2.12, relief_m=12.0, seed=seed)
        H0 = simulate_glacial_cirque_fjord_pde_gpu(H_cr, extent_m / float(max(nx - 1, 1)), mode="cirque", ice_flux=1.05, steps=40, seed=seed)
    elif biome == "alluvial_meander":
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, extent_m, beta=2.30, relief_m=5.5, seed=seed)
        H0 = simulate_alluvial_meander_pde_gpu(H_cr, extent_m / float(max(nx - 1, 1)), steps=45, seed=seed)
    else:  # yosemite_valley
        H0 = terrain_height_no_roots_vec(X, Y + 12.0) + 0.42 * fbm

    dx = extent_m / float(max(nx - 1, 1))
    if erode_steps > 0:
        hyd = simulate_hydraulic_erosion_gpu(H0.astype(np.float32), dx, dx, steps=erode_steps)
    else:
        H_flat = H0.astype(np.float32)
        hyd = {
            "height_m": H_flat,
            "water_depth_m": np.zeros_like(H_flat),
            "flow_accum": np.zeros_like(H_flat),
            "sediment_m": np.zeros_like(H_flat),
        }
    hyd["biome"] = np.array(biome)
    hyd["cell_dx"] = np.array(dx, dtype=np.float32)
    return hyd


def load_material_tile_pack(pack_dir: Path, stem: str, *, tile_res: int = 512) -> dict[str, np.ndarray]:
    """Load a Simulature `*_albedo/_normal/_mr` CUDA triplet into linear float32 arrays for tiled terrain splatting."""
    from PIL import Image

    pack_dir = Path(pack_dir)
    alb_im = Image.open(pack_dir / f"{stem}_albedo.png").convert("RGB").resize((tile_res, tile_res), Image.Resampling.LANCZOS)
    nrm_im = Image.open(pack_dir / f"{stem}_normal.png").convert("RGB").resize((tile_res, tile_res), Image.Resampling.LANCZOS)
    mr_im = Image.open(pack_dir / f"{stem}_mr.png").convert("RGB").resize((tile_res, tile_res), Image.Resampling.LANCZOS)

    alb_s = np.asarray(alb_im, dtype=np.float32) / 255.0
    alb_lin = np.power(np.clip(alb_s, 0.0, 1.0), 2.2).astype(np.float32)
    nrm_gl = (np.asarray(nrm_im, dtype=np.float32) / 255.0).astype(np.float32)
    mr = np.asarray(mr_im, dtype=np.float32) / 255.0
    ao = mr[..., 0].astype(np.float32)
    rough = mr[..., 1].astype(np.float32)
    # Lightweight height proxy from AO & luminance contrast for crisp height-blending
    luma = 0.2126 * alb_lin[..., 0] + 0.7152 * alb_lin[..., 1] + 0.0722 * alb_lin[..., 2]
    h_proxy = np.clip(0.65 * ao + 0.35 * (luma / max(float(luma.mean()), 0.08) * 0.5), 0.0, 1.0).astype(np.float32)
    return {
        "albedo_lin": alb_lin,
        "normal_gl": nrm_gl,
        "roughness": rough,
        "ao": ao,
        "height": h_proxy,
    }


def _tile_cuda_layer(
    tile_pack: dict[str, np.ndarray],
    tex_res: int,
    tile_rep: float,
    device,
    warp_xy: tuple | None = None,
) -> tuple:
    """Toroidally tile a loaded CUDA material pack onto `(tex_res, tex_res)` in ONE batched grid_sample call."""
    import torch
    import torch.nn.functional as F

    ys = (torch.arange(tex_res, device=device, dtype=torch.float32) + 0.5) / float(tex_res)
    xs = (torch.arange(tex_res, device=device, dtype=torch.float32) + 0.5) / float(tex_res)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    u = (gx * tile_rep + (warp_xy[0] if warp_xy is not None else 0.0)).remainder(1.0)
    v = (gy * tile_rep + (warp_xy[1] if warp_xy is not None else 0.0)).remainder(1.0)
    del gy, gx, ys, xs

    alb_t = torch.as_tensor(np.ascontiguousarray(tile_pack["albedo_lin"], dtype=np.float32), device=device).permute(2, 0, 1)
    nrm_t = torch.as_tensor(np.ascontiguousarray(tile_pack["normal_gl"], dtype=np.float32), device=device).permute(2, 0, 1)
    rgh_t = torch.as_tensor(np.ascontiguousarray(tile_pack["roughness"], dtype=np.float32), device=device)[None]
    ao_t = torch.as_tensor(np.ascontiguousarray(tile_pack["ao"], dtype=np.float32), device=device)[None]
    h_t = torch.as_tensor(np.ascontiguousarray(tile_pack["height"], dtype=np.float32), device=device)[None]
    th, tw = alb_t.shape[1], alb_t.shape[2]
    t9 = torch.cat([alb_t, nrm_t, rgh_t, ao_t, h_t], dim=0)[None]
    del alb_t, nrm_t, rgh_t, ao_t, h_t

    pad = 2
    ug = (u * float(tw) + float(pad)) / float(tw + 2 * pad)
    vg = (v * float(th) + float(pad)) / float(th + 2 * pad)
    del u, v
    grid_c = torch.stack([ug * 2.0 - 1.0, vg * 2.0 - 1.0], dim=-1)[None]
    del ug, vg

    t9_pad = F.pad(t9, (pad, pad, pad, pad), mode="circular")
    del t9
    out9 = F.grid_sample(t9_pad, grid_c, mode="bilinear", padding_mode="border", align_corners=False)[0]
    del t9_pad, grid_c

    return (
        out9[0:3].permute(1, 2, 0).contiguous(),
        out9[3:6].permute(1, 2, 0).contiguous(),
        out9[6].contiguous(),
        out9[7].contiguous(),
        out9[8].contiguous(),
    )


def _smooth_binomial(a: np.ndarray, passes: int) -> np.ndarray:
    """Repeated 3x3 binomial smoothing with replicated borders."""
    cur = np.asarray(a, dtype=np.float32)
    for _ in range(passes):
        p = np.pad(cur, 1, mode="edge")
        cur = 0.25 * cur + 0.125 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) + 0.0625 * (
            p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]
        )
    return cur


def _fill_depressions(H: np.ndarray) -> np.ndarray:
    """Priority-flood (Barnes et al. 2014): lowest surface >= H from which every cell drains to the border (8 neighbours)."""
    ny, nx = H.shape
    filled = np.full((ny, nx), np.inf)
    filled[[0, -1], :] = H[[0, -1], :]
    filled[:, [0, -1]] = H[:, [0, -1]]
    heap = [(float(filled[j, i]), int(j), int(i)) for j, i in np.argwhere(np.isfinite(filled))]
    heapq.heapify(heap)
    while heap:
        z, j, i = heapq.heappop(heap)
        for a in range(max(j - 1, 0), min(j + 2, ny)):
            for b in range(max(i - 1, 0), min(i + 2, nx)):
                if filled[a, b] == np.inf:
                    filled[a, b] = max(z, float(H[a, b]))
                    heapq.heappush(heap, (float(filled[a, b]), a, b))
    return filled


def _label_components(mask: np.ndarray) -> list[np.ndarray]:
    """8-connected components of a boolean grid as `(n, 2)` arrays of (row, col)."""
    ny, nx = mask.shape
    todo = mask.copy()
    out = []
    for j0, i0 in np.argwhere(mask):
        if not todo[j0, i0]:
            continue
        todo[j0, i0] = False
        cells = [(int(j0), int(i0))]
        for j, i in cells:  # grows while iterating
            for a in range(max(j - 1, 0), min(j + 2, ny)):
                for b in range(max(i - 1, 0), min(i + 2, nx)):
                    if todo[a, b]:
                        todo[a, b] = False
                        cells.append((a, b))
        out.append(np.asarray(cells))
    return out


def channels_and_pools(
    H: np.ndarray, flow_accum: np.ndarray, water_depth: np.ndarray, slope_deg: np.ndarray,
    *, speck_cells: int = 40, min_pool_depth_m: float = 0.30, freeboard_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Running-water cells and the level of still pools (-inf elsewhere); the one definition of inland water.

    The routed fields alternate from cell to cell on flat ground, so they are smoothed before thresholding. Wet specks
    below `speck_cells`, or a quarter of the largest stream where all streams are short, are not streams. A wet area
    that lies mostly in one closed depression is a pond (an oxbow, a kettle): it is replaced by the depression filled
    level to `freeboard_m` below its spill point, so the shoreline is the contour of the terrain and no film clings to
    the slopes around it.
    """
    H = np.asarray(H, dtype=np.float64)
    fl = _smooth_binomial(flow_accum / max(float(np.quantile(flow_accum, 0.94)), 1e-4), 3)
    wd = _smooth_binomial(water_depth / max(float(np.quantile(water_depth, 0.96)), 1e-4), 3)
    h_norm = (H - H.min()) / max(float(H.max() - H.min()), 1e-4)
    chan = ((fl > 0.72) | (wd > 0.76)) & (h_norm < 0.46) & (slope_deg < 20.0)
    level = np.full(H.shape, -np.inf)
    wet_areas = _label_components(chan)
    min_cells = min(speck_cells, max((len(c) for c in wet_areas), default=0) // 4)
    for cells in wet_areas:
        if len(cells) < min_cells:
            chan[cells[:, 0], cells[:, 1]] = False
    filled = _fill_depressions(H)
    for pool in _label_components(filled - H > freeboard_m):
        r, c = pool[:, 0], pool[:, 1]
        if len(pool) < speck_cells or float((filled - H)[r, c].max()) < min_pool_depth_m:
            continue
        in_pool = np.zeros(H.shape, dtype=bool)
        in_pool[r, c] = True
        for cells in wet_areas:
            if len(cells) >= min_cells and in_pool[cells[:, 0], cells[:, 1]].mean() > 0.5:
                chan[cells[:, 0], cells[:, 1]] = False
                level[r, c] = filled[r, c] - freeboard_m
    return chan, level


def build_terrain_water_mesh(
    H_m: np.ndarray,
    water_depth_m: np.ndarray,
    flow_accum: np.ndarray,
    *,
    center_xz: tuple[float, float] = (0.0, 0.0),
    width_m: float = 2.90,
    base_y: float = 0.41,
    height_scale_m: float = 0.56,
    basin_frac: float | None = None,
    creek_mode: bool = True,
    creek_depth_m: float = 0.016,
    uv_rep: float = 5.0,
    open_edge_trim: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Synthesize a smooth terrain-following sloped optical water surface mesh + shoreline foam weights.

    Unlike a constant-Y flat plane, this follows mountain streams downhill along carved drainage thalwegs
    while remaining dead-flat over basins, tarns, oxbows, and coastal coves — ready for native Vulkan RT
    `KHR_materials_transmission` + `KHR_materials_ior (1.333)` + `KHR_materials_volume` Beer-Lambert rendering!

    Returns `(pos, nrm, uv, col, idx, foam_mask_grid)` or `None` if no active water cells exist.
    """
    H = np.ascontiguousarray(H_m, dtype=np.float32)
    ny, nx = H.shape
    h_min, h_max = float(H.min()), float(H.max())
    h_rng = max(h_max - h_min, 1e-4)
    Z_norm = (H - h_min) / h_rng
    Y_ter = base_y + Z_norm * height_scale_m

    FL = np.ascontiguousarray(flow_accum, dtype=np.float32)
    WD = np.ascontiguousarray(water_depth_m, dtype=np.float32)
    if FL.shape != (ny, nx):
        from PIL import Image
        FL = np.asarray(Image.fromarray(FL).resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.float32)
        WD = np.asarray(Image.fromarray(WD).resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.float32)

    Y_wat = np.full((ny, nx), base_y - 1.0, dtype=np.float32)
    active = np.zeros((ny, nx), dtype=bool)

    if basin_frac is not None and basin_frac > 0.0:
        basin_y = base_y + float(basin_frac) * height_scale_m
        Y_wat = np.maximum(Y_wat, basin_y)
        active |= (Y_ter < basin_y + 0.008)

    if creek_mode:
        dy_t, dx_t = np.gradient(Y_ter, width_m / max(ny - 1, 1), width_m / max(nx - 1, 1))
        is_chan, pool_h = channels_and_pools(H, FL, WD, np.degrees(np.arctan(np.hypot(dx_t, dy_t))))
        Y_pool = base_y + (pool_h - h_min) / h_rng * height_scale_m
        active |= np.isfinite(pool_h)
        fl_n = _smooth_binomial(FL / max(float(np.quantile(FL, 0.94)), 1e-4), 3)
        if bool(is_chan.any()):
            # Expand thalweg slightly so water edge tucks smoothly into sloped riverbanks
            ch_dil = _smooth_binomial(is_chan.astype(np.float32), passes=3) > 0.18
            # Smooth downhill water surface riding cleanly inside recessed riverbed
            y_bed_smooth = _smooth_binomial(Y_ter, passes=5)
            y_creek = np.minimum(y_bed_smooth, Y_ter + float(creek_depth_m) * 0.55) + float(creek_depth_m) * (0.28 + 0.26 * np.clip(fl_n, 0.0, 1.3))
            Y_wat = np.where(ch_dil, np.maximum(Y_wat, y_creek), Y_wat)
            active |= ch_dil & (Y_wat > Y_ter + 0.012)

    if not bool(active.any()):
        return None

    # Standing water is dead flat and continues under the bank, so the shoreline is the exact terrain intersection.
    # Only running water (creek cells and their immediate neighbours) follows the sloped, smoothed creek profile, whose
    # dry neighbours dip 5 cm below ground so the surface edge is tucked into the bank.
    has_basin = basin_frac is not None and basin_frac > 0.0
    basin_y = base_y + float(basin_frac) * height_scale_m if has_basin else -np.inf
    if creek_mode:
        Y_creek = _smooth_binomial(np.where(active, Y_wat, Y_ter - 0.08), passes=3)
        Y_creek = np.where(active, Y_creek, np.minimum(Y_creek, Y_ter - 0.05))
        near = active & (Y_wat > basin_y + 1e-4)
        p = np.pad(near, 1, mode="edge")
        near = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        Y_wat_sm = np.where(near, np.maximum(Y_creek, basin_y), basin_y) if has_basin else Y_creek
        # Pools stay level one cell under their banks (every cell bordering a pool is higher than its surface)
        p = np.pad(Y_pool, 1, constant_values=-np.inf)
        Y_rim = np.max([p[1 + dj : ny + 1 + dj, 1 + di : nx + 1 + di] for dj in (-1, 0, 1) for di in (-1, 0, 1)], axis=0)
        Y_wat_sm = np.where(np.isfinite(Y_rim), np.maximum(Y_rim, basin_y), Y_wat_sm)
    else:
        Y_wat_sm = np.full((ny, nx), basin_y)
    Y_wat_sm = Y_wat_sm.astype(np.float32)

    depth_vis = np.maximum(0.0, Y_wat_sm - Y_ter)
    # Mask quads that have genuine visible water (at least 1 corner submerged or immediately touching bank)
    cx, cz = float(center_xz[0]), float(center_xz[1])
    xs = np.linspace(-0.5 * width_m, 0.5 * width_m, nx, dtype=np.float32)
    zs = np.linspace(-0.5 * width_m, 0.5 * width_m, ny, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)

    # Subtle shoreline/riffle foam weight (1 near very shallow bank/rapids, 0 in deep calm water)
    dy_w, dx_w = np.gradient(Y_wat_sm, width_m / max(ny - 1, 1), width_m / max(nx - 1, 1))
    w_slope = np.hypot(dx_w, dy_w)
    shore_foam = np.clip(1.0 - depth_vis / 0.011, 0.0, 1.0) * (depth_vis > 0.0004)
    rapid_foam = np.clip((w_slope - 0.12) * 3.8, 0.0, 1.0) * (depth_vis > 0.002)
    foam_grid = np.clip(0.55 * shore_foam + 0.75 * rapid_foam, 0.0, 1.0).astype(np.float32)

    cell_wet = (
        (depth_vis[:-1, :-1] > 0.0005) | (depth_vis[:-1, 1:] > 0.0005)
        | (depth_vis[1:, :-1] > 0.0005) | (depth_vis[1:, 1:] > 0.0005)
    )
    if has_basin:
        # Continue the sheet landward: open sea 4 cells under the beach, lakes 1 cell under the bank
        for _ in range(4 if (not creek_mode and not open_edge_trim) else 1):
            p = np.pad(cell_wet, 1, mode="edge")
            cell_wet = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[1:-1, 1:-1]
    if open_edge_trim:
        # Trim exact outer 1-cell border so inland water never pokes out past plinth cutaway skirt!
        cell_wet[0, :] = False; cell_wet[-1, :] = False; cell_wet[:, 0] = False; cell_wet[:, -1] = False
    if not bool(cell_wet.any()):
        return None

    jj, ii = np.nonzero(cell_wet)
    a = jj * nx + ii; b = a + 1; c = (jj + 1) * nx + ii; d = c + 1
    idx_raw = np.concatenate([np.stack([a, c, b], axis=-1), np.stack([b, c, d], axis=-1)], axis=0).reshape(-1)
    uniq_v, inv_idx = np.unique(idx_raw, return_inverse=True)

    P_full = np.stack([cx + X, Y_wat_sm, cz + Z], axis=-1).reshape(-1, 3).astype(np.float32)
    U_full = np.stack([(X / width_m + 0.5) * uv_rep, (Z / width_m + 0.5) * uv_rep], axis=-1).reshape(-1, 2).astype(np.float32)
    # Vertex color subtly brightens shallow shoreline meniscus while deep water stays clear optical white for Beer-Lambert volume!
    fm_flat = foam_grid.reshape(-1)
    C_full = np.stack([
        0.92 + 0.08 * fm_flat,
        0.96 + 0.04 * fm_flat,
        0.98 + 0.02 * fm_flat,
        np.ones_like(fm_flat),
    ], axis=-1).astype(np.float32)

    P = P_full[uniq_v]
    U = U_full[uniq_v]
    C = C_full[uniq_v]
    I = inv_idx.astype(np.uint32)

    # Smooth water surface normals pointing gently perpendicular to downhill creek slope
    N = np.zeros_like(P, dtype=np.float32)
    tri = I.reshape(-1, 3)
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    np.add.at(N, tri[:, 0], fn); np.add.at(N, tri[:, 1], fn); np.add.at(N, tri[:, 2], fn)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(ln > 1e-8, N / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)
    return P, N, U, C, I, foam_grid


def synthesize_terrain_splat_pbr(
    height_m: np.ndarray,
    flow_accum: np.ndarray,
    water_depth: np.ndarray,
    cell_dx: float,
    *,
    tex_res: int = 1024,
    biome: str = "yosemite_valley",
    season: str = "summer",                 # spring | summer | autumn | winter
    snow_mask: np.ndarray | None = None,
    wildfire_scar: np.ndarray | None = None,
    material_tiles: dict[str, dict[str, np.ndarray]] | None = None,
    tile_rep: float = 5.5,
    submerged_bed_only: bool = False,
    seed: int = 2027,
) -> dict[str, np.ndarray]:
    """Physically splat multi-lithology geology, scree/talus, forest duff, Beer-Lambert stream water, snow & seasonal states.

    When `material_tiles` is provided (mapping optional keys `'ground'`, `'rock'`, `'talus'`, `'riparian'`, `'bed'`, `'snow'`
    to packs loaded via `load_material_tile_pack()`), composites those high-res first-principles CUDA materials via
    height-blending & Reoriented Normal Mapping (RNM) for crisp close-up micro-detail!
    """
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        return _synthesize_terrain_splat_pbr_impl(
            height_m, flow_accum, water_depth, cell_dx,
            tex_res=tex_res, biome=biome, season=season,
            snow_mask=snow_mask, wildfire_scar=wildfire_scar,
            material_tiles=material_tiles, tile_rep=tile_rep,
            submerged_bed_only=submerged_bed_only, seed=seed,
            device=device, torch=torch, F=F,
        )


def _synthesize_terrain_splat_pbr_impl(
    height_m: np.ndarray,
    flow_accum: np.ndarray,
    water_depth: np.ndarray,
    cell_dx: float,
    *,
    tex_res: int,
    biome: str,
    season: str,
    snow_mask: np.ndarray | None,
    wildfire_scar: np.ndarray | None,
    material_tiles: dict[str, dict[str, np.ndarray]] | None,
    tile_rep: float,
    submerged_bed_only: bool,
    seed: int,
    device,
    torch,
    F,
) -> dict[str, np.ndarray]:
    H = torch.as_tensor(np.ascontiguousarray(height_m, dtype=np.float32), dtype=torch.float32, device=device)
    FL = torch.as_tensor(np.ascontiguousarray(flow_accum, dtype=np.float32), dtype=torch.float32, device=device)
    WD = torch.as_tensor(np.ascontiguousarray(water_depth, dtype=np.float32), dtype=torch.float32, device=device)

    H_hi = F.interpolate(H[None, None], size=(tex_res, tex_res), mode="bicubic", align_corners=False)[0, 0]
    FL_hi = F.interpolate(FL[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0]
    WD_hi = F.interpolate(WD[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0]
    del FL, WD

    dx_hi = cell_dx * (float(H.shape[1]) / float(tex_res))
    Hp = F.pad(H_hi[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    gx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * max(dx_hi, 1e-3))
    gy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * max(dx_hi, 1e-3))
    del Hp
    slope = torch.sqrt(gx * gx + gy * gy + 1e-8)
    slope_deg = torch.atan(slope) * (180.0 / math.pi)
    del gx, gy, slope

    # Macro-scale elevation & smoothed slope (prevents tiny 30 cm root mounds from turning into bright cliff rock!)
    H_mac = F.avg_pool2d(F.pad(H_hi[None, None], (16, 16, 16, 16), mode="replicate"), 33, stride=1)[0, 0]
    H_mp = F.pad(H_mac[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    del H_mac
    mgx = (H_mp[1:-1, 2:] - H_mp[1:-1, :-2]) / (2.0 * max(dx_hi, 1e-3))
    mgy = (H_mp[2:, 1:-1] - H_mp[:-2, 1:-1]) / (2.0 * max(dx_hi, 1e-3))
    del H_mp
    macro_slope_deg = torch.atan(torch.sqrt(mgx * mgx + mgy * mgy + 1e-8)) * (180.0 / math.pi)
    del mgx, mgy
    h_norm = (H_hi - H_hi.min()) / (H_hi.max() - H_hi.min()).clamp_min(1e-4)

    # Multi-scale geological grain noise on GPU
    gen = torch.Generator(device=device).manual_seed(seed)
    def _n(f: int) -> torch.Tensor:
        g = torch.randn((1, 1, f, f), generator=gen, device=device)
        return F.interpolate(g, size=(tex_res, tex_res), mode="bicubic", align_corners=False)[0, 0]

    n_mac = 0.55 * _n(12) + 0.45 * _n(28)
    n_med = 0.50 * _n(64) + 0.50 * _n(140)
    n_mic = 0.55 * _n(280) + 0.45 * _n(512)
    strata = torch.sin(H_hi * 3.8 + 0.85 * n_mac + 0.35 * n_med)

    def _ss(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
        diff = float(e1 - e0)
        if abs(diff) < 1e-5:
            return (x >= e1).float() if diff >= 0.0 else (x <= e1).float()
        t = ((x - e0) / diff).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Physical geomorphological material weights (strided quantile avoids 16.7M-element GPU sort spikes at 4K!)
    FL_sm = F.avg_pool2d(F.pad(FL_hi[None, None], (3, 3, 3, 3), mode="replicate"), 7, stride=1)[0, 0]
    WD_sm = F.avg_pool2d(F.pad(WD_hi[None, None], (3, 3, 3, 3), mode="replicate"), 7, stride=1)[0, 0]
    del FL_hi, WD_hi
    fl_norm = FL_sm / (FL_sm[::4, ::4].quantile(0.96).clamp_min(1e-4))
    wd_norm = WD_sm / (WD_sm[::4, ::4].quantile(0.97).clamp_min(1e-4))
    del FL_sm, WD_sm
    # Spring snowmelt swells rivers; summer drought drops waterlines cleanly
    water_boost = 1.40 if season == "spring" else (0.78 if season == "summer" else 1.0)
    # Continuous water ONLY inside genuine valley/basin bottoms or major incised drainage thalwegs (never dry ridges!)
    valley_gate = _ss(0.36, 0.12, h_norm)
    chan_flow = (_ss(0.75, 1.85, fl_norm) * _ss(0.58, 0.25, h_norm)).clamp(0.0, 1.0)
    hyd_pres = _ss(0.30, 0.95, wd_norm + 0.55 * fl_norm)
    low_chan = _ss(0.16, 0.04, h_norm) * _ss(14.0, 4.0, macro_slope_deg) * hyd_pres
    water_drive = ((wd_norm * 0.90 + 0.55 * fl_norm) * valley_gate + chan_flow * 0.95 + low_chan * 0.85) * water_boost
    del valley_gate, chan_flow, hyd_pres
    water_mask = (_ss(0.76, 1.32, water_drive) * _ss(18.0, 6.0, macro_slope_deg)).clamp(0.0, 1.0)
    riparian = (_ss(0.32, 0.84, water_drive * 1.05) * (1.0 - 0.82 * water_mask) * _ss(24.0, 10.0, macro_slope_deg)).clamp(0.0, 1.0)
    if biome == "red_rock_desert":
        water_mask = torch.zeros_like(water_mask)
        riparian = torch.zeros_like(riparian)
    # Require BOTH steep local face AND macro landform prominence (so root mounds stay forest duff!)
    eff_cliff_slope = 0.62 * macro_slope_deg + 0.38 * slope_deg
    cliff_rock = _ss(17.5, 30.0, eff_cliff_slope + 3.5 * n_mac) * _ss(0.14, 0.36, h_norm)
    scree_talus = (_ss(11.0, 22.0, eff_cliff_slope + 2.5 * n_med) * (1.0 - cliff_rock) * _ss(0.12, 0.32, h_norm)).clamp(0.0, 1.0)
    del eff_cliff_slope, macro_slope_deg

    if biome == "coastal_bluff":
        c_duff  = torch.tensor([0.52, 0.46, 0.31], device=device) ** 2.2   # sun-cured golden coastal bluff grass & loam
        c_rock  = torch.tensor([0.66, 0.56, 0.42], device=device) ** 2.2   # stratified Monterey sandstone cliff
        c_talus = torch.tensor([0.58, 0.50, 0.38], device=device) ** 2.2   # crumbled sandstone scree
        c_rip   = torch.tensor([0.32, 0.42, 0.22], device=device) ** 2.2   # coastal sage & wet intertidal kelp/scrub
        c_water_deep = torch.tensor([0.08, 0.28, 0.38], device=device) ** 2.2
    elif biome == "alpine_cirque":
        c_duff  = torch.tensor([0.42, 0.45, 0.31], device=device) ** 2.2   # high-alpine tundra & sedge
        c_rock  = torch.tensor([0.56, 0.57, 0.59], device=device) ** 2.2   # glacial-carved granite arêtes
        c_talus = torch.tensor([0.48, 0.48, 0.49], device=device) ** 2.2   # angular moraine boulder scree
        c_rip   = torch.tensor([0.28, 0.44, 0.24], device=device) ** 2.2   # wet alpine tarn moss
        c_water_deep = torch.tensor([0.10, 0.34, 0.46], device=device) ** 2.2  # glacial-flour turquoise tarn!
    elif biome == "alluvial_meander":
        c_duff  = torch.tensor([0.38, 0.46, 0.24], device=device) ** 2.2   # fertile green alluvial floodplain meadow
        c_rock  = torch.tensor([0.52, 0.47, 0.39], device=device) ** 2.2   # cutbank silt/clay terrace
        c_talus = torch.tensor([0.62, 0.56, 0.44], device=device) ** 2.2   # sandy gravel point bars
        c_rip   = torch.tensor([0.26, 0.44, 0.20], device=device) ** 2.2   # lush marsh willow/sedge wetlands
        c_water_deep = torch.tensor([0.14, 0.28, 0.26], device=device) ** 2.2
    else:  # yosemite_valley
        c_duff  = torch.tensor([0.45, 0.35, 0.24], device=device) ** 2.2   # warm Sierra pine-needle duff & humus
        c_rock  = torch.tensor([0.66, 0.65, 0.62], device=device) ** 2.2   # bright Sierra exfoliating granite domes!
        c_talus = torch.tensor([0.54, 0.51, 0.46], device=device) ** 2.2   # granitic grus scree & angular talus
        c_rip   = torch.tensor([0.30, 0.46, 0.19], device=device) ** 2.2   # emerald streamside moss & sedge meadow
        c_water_deep = torch.tensor([0.10, 0.30, 0.40], device=device) ** 2.2

    # Seasonal chlorophyll & meadow tint shifts
    if season == "spring":
        c_rip = torch.tensor([0.32, 0.52, 0.20], device=device) ** 2.2
    elif season == "autumn":
        c_rip = torch.tensor([0.64, 0.44, 0.18], device=device) ** 2.2    # golden-amber autumn sedge & oak leaf carpet!
        c_duff = torch.tensor([0.52, 0.36, 0.20], device=device) ** 2.2
    elif season == "winter":
        c_rip = torch.tensor([0.38, 0.36, 0.28], device=device) ** 2.2     # dormant winter marsh grass

    c_cobble = torch.tensor([0.42, 0.40, 0.37], device=device) ** 2.2

    # Compose layered geological albedo, micro-normals & roughness SEQUENTIALLY to cap peak 4K VRAM!
    warp_xy = (0.045 * n_mac, 0.045 * _n(16))
    mt = material_tiles or {}
    mac_mod = (0.88 + 0.24 * _ss(-1.4, 1.4, n_mac))[..., None]

    def _get_tiled(slot: str, fallback_rgb_fn, fallback_rgh: float, rep_mul: float = 1.0):
        if slot in mt:
            return _tile_cuda_layer(mt[slot], tex_res, tile_rep * rep_mul, device, warp_xy=warp_xy)
        return (
            fallback_rgb_fn(),
            None,
            torch.full((tex_res, tex_res), fallback_rgh, device=device),
            torch.ones((tex_res, tex_res), device=device),
            (0.5 + 0.25 * n_mic).clamp(0.0, 1.0),
        )

    def _blend_n(acc_xy, n_tex, w):
        if n_tex is None:
            return acc_xy
        return torch.lerp(acc_xy, n_tex[..., :2] * 2.0 - 1.0, w[..., None])

    # Layer 1: ground base
    alb, g_nrm, tile_rgh_acc, tile_ao_acc, g_h = _get_tiled(
        "ground",
        lambda: c_duff.view(1, 1, 3) * (0.84 + 0.32 * _ss(-1.4, 1.4, n_mac + 0.5 * n_med)[..., None]) * (1.0 + 0.16 * n_mic[..., None]).clamp(0.55, 1.38),
        0.90, rep_mul=1.15,
    )
    if "ground" in mt:
        if season == "autumn":
            alb = alb * torch.tensor([1.22, 0.96, 0.72], device=device).view(1, 1, 3)
        alb = (alb * mac_mod).clamp(0.0, 0.92)
    tile_nrm_acc = (g_nrm[..., :2] * 2.0 - 1.0) if g_nrm is not None else torch.zeros((tex_res, tex_res, 2), device=device)
    del g_nrm

    # Layer 2: talus scree (height-blended, then immediately freed)
    t_alb, t_nrm, t_rgh, t_ao, t_h = _get_tiled(
        "talus",
        lambda: c_talus.view(1, 1, 3) * (0.80 + 0.38 * _ss(-1.2, 1.2, n_med + 0.65 * n_mic)[..., None]),
        0.86, rep_mul=1.0,
    )
    if "talus" in mt:
        t_alb = (t_alb * mac_mod).clamp(0.0, 0.92)
    w_talus = _ss(0.15, 0.85, scree_talus + 0.28 * (t_h - g_h) * (scree_talus > 0.05).float())
    del t_h
    alb = torch.lerp(alb, t_alb, w_talus[..., None])
    tile_rgh_acc = torch.lerp(tile_rgh_acc, t_rgh, w_talus)
    tile_ao_acc = torch.lerp(tile_ao_acc, t_ao, w_talus)
    tile_nrm_acc = _blend_n(tile_nrm_acc, t_nrm, w_talus)
    del t_alb, t_nrm, t_rgh, t_ao, w_talus

    # Layer 3: rock cliffs (keep r_h only if snow blending needs it)
    r_alb, r_nrm, r_rgh, r_ao, r_h = _get_tiled(
        "rock",
        lambda: c_rock.view(1, 1, 3) * (0.82 + 0.22 * strata[..., None] + 0.18 * n_mic[..., None]).clamp(0.45, 1.38),
        0.78, rep_mul=0.85,
    )
    if "rock" in mt:
        r_alb = (r_alb * (0.86 + 0.18 * strata[..., None]) * mac_mod).clamp(0.0, 0.92)
    w_rock = _ss(0.18, 0.82, cliff_rock + 0.30 * (r_h - g_h) * (cliff_rock > 0.05).float())
    alb = torch.lerp(alb, r_alb, w_rock[..., None])
    tile_rgh_acc = torch.lerp(tile_rgh_acc, r_rgh, w_rock)
    tile_ao_acc = torch.lerp(tile_ao_acc, r_ao, w_rock)
    tile_nrm_acc = _blend_n(tile_nrm_acc, r_nrm, w_rock)
    del r_alb, r_nrm, r_rgh, r_ao
    if snow_mask is None:
        del r_h
        r_h = None

    # Layer 4: riparian zone
    rip_alb, rip_nrm, rip_rgh, rip_ao, rip_h = _get_tiled(
        "riparian",
        lambda: c_rip.view(1, 1, 3) * (0.80 + 0.38 * _ss(-1.1, 1.1, n_med + 0.4 * n_mic)[..., None]),
        0.88, rep_mul=1.2,
    )
    w_rip = (_ss(0.15, 0.85, riparian + 0.24 * (rip_h - g_h) * (riparian > 0.05).float()) * 0.86).clamp(0.0, 0.92)
    del rip_h, g_h
    alb = torch.lerp(alb, rip_alb, w_rip[..., None])
    tile_rgh_acc = torch.lerp(tile_rgh_acc, rip_rgh, w_rip)
    tile_ao_acc = torch.lerp(tile_ao_acc, rip_ao, w_rip)
    tile_nrm_acc = _blend_n(tile_nrm_acc, rip_nrm, w_rip)
    del rip_alb, rip_nrm, rip_rgh, rip_ao, w_rip, mac_mod

    # Layer 5: riverbed cobbles/sand + capillary wet bank darkening (skip wet darkening on arid dry desert washes!)
    wet_bank = _ss(0.10, 0.52, water_drive + 0.45 * low_chan) * (0.0 if biome == "red_rock_desert" else 1.0)
    del water_drive, low_chan
    need_bed = (biome == "coastal_bluff") or (not submerged_bed_only) or bool((water_mask > 1e-4).any())
    bed_alb = bed_nrm = bed_rgh = bed_ao = None
    if need_bed:
        bed_alb, bed_nrm, bed_rgh, bed_ao, _ = _get_tiled(
            "bed",
            lambda: c_cobble.view(1, 1, 3) * (0.72 + 0.52 * _ss(-1.2, 1.2, n_med * 0.6 + n_mic * 0.8)[..., None]),
            0.52, rep_mul=1.35,
        )
    # In coastal_bluff, paint golden sandy beach cove beneath the cliff line!
    if biome == "coastal_bluff" and bed_alb is not None:
        beach_m = _ss(0.32, 0.14, h_norm) * (1.0 - w_rock)
        alb = torch.lerp(alb, bed_alb, beach_m[..., None])
        tile_rgh_acc = torch.lerp(tile_rgh_acc, bed_rgh, beach_m)
        tile_nrm_acc = _blend_n(tile_nrm_acc, bed_nrm, beach_m)
        del beach_m
    del w_rock, h_norm
    alb = alb * (1.0 - 0.34 * wet_bank[..., None])

    # Whitewater riffles ONLY where high-discharge channel water plunges over steep rocky steps!
    riffle_foam = (water_mask * _ss(0.70, 1.65, fl_norm) * _ss(7.5, 16.5, slope_deg) * _ss(-0.1, 1.1, n_mic)).clamp(0.0, 0.80)
    del fl_norm, slope_deg
    if submerged_bed_only:
        if bed_alb is not None:
            alb = torch.lerp(alb, (bed_alb * 0.76).clamp(0.0, 0.9), water_mask[..., None])
            tile_rgh_acc = torch.lerp(tile_rgh_acc, (bed_rgh * 0.42).clamp(0.08, 0.55), water_mask)
            tile_nrm_acc = _blend_n(tile_nrm_acc, bed_nrm, water_mask)
            tile_ao_acc = torch.lerp(tile_ao_acc, bed_ao, water_mask)
    else:
        depth_opt = (water_mask * (0.35 + 1.45 * wd_norm.clamp(0.0, 2.0))).clamp(0.0, 2.5)
        sigma_w = torch.tensor([0.58, 0.18, 0.09], device=device).view(1, 1, 3)
        trans_w = torch.exp(-depth_opt[..., None] * sigma_w).clamp(0.08, 1.0)
        water_col = bed_alb * trans_w + c_water_deep.view(1, 1, 3) * (1.0 - trans_w)
        c_foam = torch.tensor([0.82, 0.85, 0.87], device=device).view(1, 1, 3) ** 2.2
        water_col = torch.lerp(water_col, c_foam, riffle_foam[..., None])
        alb = torch.lerp(alb, water_col, water_mask[..., None])
        del depth_opt, trans_w, water_col
    del bed_alb, bed_nrm, bed_rgh, bed_ao, wd_norm

    # Optional wildfire burn-scar charcoal & wood-ash overlay (e.g., Autumn post-fire season!)
    if wildfire_scar is not None:
        wf = torch.as_tensor(np.ascontiguousarray(wildfire_scar, dtype=np.float32), dtype=torch.float32, device=device)
        if wf.shape != (tex_res, tex_res):
            wf = F.interpolate(wf[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0]
        wf = (wf * (1.0 - water_mask)).clamp(0.0, 1.0)
        c_char = torch.tensor([0.025, 0.023, 0.022], device=device).view(1, 1, 3)
        c_ash = torch.tensor([0.44, 0.43, 0.41], device=device).view(1, 1, 3) ** 2.2
        ash_w = (_ss(0.55, 1.35, n_med + 0.5 * n_mic) * wf * 0.55).clamp(0.0, 0.65)
        alb = torch.lerp(alb, c_char, (wf * 0.88)[..., None])
        alb = torch.lerp(alb, c_ash, ash_w[..., None])
        del wf, ash_w

    # Optional GPU wind-drifted snowpack with tiled alpine sastrugi micro-detail & Beer-Lambert glacier-blue shadows!
    sn_hi = torch.zeros((tex_res, tex_res), device=device)
    if snow_mask is not None:
        sn = torch.as_tensor(np.ascontiguousarray(snow_mask, dtype=np.float32), dtype=torch.float32, device=device)
        if sn.shape != (tex_res, tex_res):
            sn = F.interpolate(sn[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0]
        sn_hi = sn.clamp(0.0, 1.0)
        del sn
        c_sn_hi = torch.tensor([0.82, 0.84, 0.865], device=device).view(1, 1, 3)
        c_sn_sh = torch.tensor([0.46, 0.64, 0.84], device=device).view(1, 1, 3)
        sn_alb, sn_nrm, sn_rgh, sn_ao, sn_h = _get_tiled(
            "snow",
            lambda: torch.lerp(c_sn_sh, c_sn_hi, _ss(-0.8, 1.1, n_mac * 0.6 + n_med * 0.4)[..., None]),
            0.58, rep_mul=0.90,
        )
        # Height-blend snow so rocky protrusions poke crisply through thin snow margins!
        sn_blend = _ss(0.12, 0.82, sn_hi + 0.22 * (sn_h - r_h) * (sn_hi > 0.04).float() * (sn_hi < 0.95).float())
        alb = torch.lerp(alb, sn_alb, sn_blend[..., None])
        tile_rgh_acc = torch.lerp(tile_rgh_acc, sn_rgh, sn_blend)
        tile_nrm_acc = _blend_n(tile_nrm_acc, sn_nrm, sn_blend)
        tile_ao_acc = torch.lerp(tile_ao_acc, sn_ao, sn_blend)
        del sn_alb, sn_nrm, sn_rgh, sn_ao, sn_h, r_h
        sn_hi = sn_blend
    del n_mac, warp_xy

    # Micro-detail height perturbation ONLY -> tangent normal & terrain cavity AO!
    # NEVER add macro H_hi here: Terrain_Core vertices already carry grad(H_hi), so adding it
    # double-rotates steep cliff normals past 90 deg into RT terminator blackout!
    dh_micro = (
        0.032 * cliff_rock * (0.6 * strata + 0.4 * n_mic)
        + 0.022 * scree_talus * n_mic
        + 0.016 * (1.0 - water_mask) * (1.0 - 0.7 * sn_hi) * n_mic
        + 0.012 * sn_hi * n_med
    )
    del strata
    htp = F.pad(dh_micro[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    del dh_micro
    tx = (htp[1:-1, 2:] - htp[1:-1, :-2]) / (2.0 * max(dx_hi, 1e-3))
    ty = (htp[2:, 1:-1] - htp[:-2, 1:-1]) / (2.0 * max(dx_hi, 1e-3))
    del htp
    if not submerged_bed_only:
        tx = torch.lerp(tx, (0.04 + 0.14 * riffle_foam) * n_mic, water_mask)
        ty = torch.lerp(ty, (0.04 + 0.14 * riffle_foam) * n_med, water_mask)
    del n_mic, n_med
    # Fuse crisp high-res tiled CUDA micro-normals and clamp slope so normal_gl.z >= 0.41 everywhere!
    n_micro_w = 0.72 if mt else 0.0
    nx_f = -tx + n_micro_w * tile_nrm_acc[..., 0]
    ny_f = +ty + n_micro_w * tile_nrm_acc[..., 1]
    del tx, ty, tile_nrm_acc
    n_xy_mag = torch.sqrt(nx_f * nx_f + ny_f * ny_f + 1e-10)
    clamp_s = torch.clamp(2.2 / n_xy_mag.clamp_min(2.2), max=1.0)
    nx_f = nx_f * clamp_s
    ny_f = ny_f * clamp_s
    inv_l = torch.rsqrt(nx_f * nx_f + ny_f * ny_f + 1.0)
    normal_gl = (0.5 + 0.5 * torch.stack([nx_f * inv_l, ny_f * inv_l, inv_l], dim=-1)).clamp(0.0, 1.0)
    del nx_f, ny_f, n_xy_mag, clamp_s, inv_l

    k5 = torch.ones((1, 1, 5, 5), device=device) / 25.0
    h_sm = F.conv2d(F.pad(H_hi[None, None], (2, 2, 2, 2), mode="replicate"), k5)[0, 0]
    ao_macro = torch.exp(-(h_sm - H_hi).clamp_min(0.0) * 1.1).clamp(0.45, 1.0)
    del h_sm, H_hi, H
    # Store AO strictly in occlusionTexture channel — NEVER crush albedo with double/triple-baked AO!
    ao = (ao_macro * (0.55 + 0.45 * tile_ao_acc)).clamp(0.35, 1.0)
    del ao_macro, tile_ao_acc
    alb = alb.clamp(0.015, 0.88)

    if mt:
        rough = (tile_rgh_acc * (1.0 - 0.28 * wet_bank * (1.0 - water_mask))).clamp(0.08, 0.96)
    else:
        rough = (0.91 - 0.14 * cliff_rock - 0.26 * wet_bank * (1.0 - water_mask)).clamp(0.38, 0.96)
    del tile_rgh_acc, wet_bank, scree_talus
    if not submerged_bed_only:
        rough = torch.lerp(rough, 0.06 + 0.48 * riffle_foam, water_mask)
    del riffle_foam
    if snow_mask is not None and "snow" not in mt:
        ice_sparkle = (torch.rand((tex_res, tex_res), generator=gen, device=device) > 0.965).float()
        snow_rgh = (0.62 - 0.50 * ice_sparkle).clamp(0.10, 0.78)
        rough = torch.lerp(rough, snow_rgh, sn_hi)
        del ice_sparkle, snow_rgh
    del sn_hi
    rough = rough.clamp(0.05, 0.96)

    out = {
        "albedo_lin": alb.detach().cpu().numpy().astype(np.float32),
        "normal_gl": normal_gl.detach().cpu().numpy().astype(np.float32),
        "roughness": rough.detach().cpu().numpy().astype(np.float32),
        "ao": ao.detach().cpu().numpy().astype(np.float32),
        "water_mask": water_mask.detach().cpu().numpy().astype(np.float32),
        "cliff_mask": cliff_rock.detach().cpu().numpy().astype(np.float32),
        "riparian_mask": riparian.detach().cpu().numpy().astype(np.float32),
    }
    del alb, normal_gl, rough, ao, water_mask, cliff_rock, riparian
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Phase C: Tectonic, Glacial, Stratified-Mesa, Coastal & Outer-Watershed PDEs
# ---------------------------------------------------------------------------

def generate_tectonic_crust_gpu(
    nx: int,
    ny: int,
    extent_m: float,
    *,
    beta: float = 2.15,
    relief_m: float = 14.0,
    fault_throw_m: float = 0.0,
    fault_az_deg: float = 0.0,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize tectonic crustal elevation via FFT 1/f^beta spectrum + optional fault throw + lithological hardness."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        ky = torch.fft.fftfreq(ny, device=device)[:, None] * float(ny)
        kx = torch.fft.rfftfreq(nx, device=device)[None, :] * float(nx)
        kr = torch.sqrt(kx * kx + ky * ky).clamp_min(1.0)
        k_cut = max(3.5, 0.06 * float(min(nx, ny)))
        amp = kr.pow(-0.5 * (float(beta) + 1.0)) * torch.exp(-((kr / k_cut) ** 2))
        amp[0, 0] = 0.0
        phase_r = torch.randn((ny, kx.shape[1]), generator=gen, device=device)
        phase_i = torch.randn((ny, kx.shape[1]), generator=gen, device=device)
        spec = torch.complex(phase_r, phase_i) * amp
        H = torch.fft.irfft2(spec, s=(ny, nx))
        H = (H - H.mean()) / H.std().clamp_min(1e-4) * (float(relief_m) * 0.16)

        ys = torch.linspace(-0.5 * extent_m, 0.5 * extent_m, ny, device=device)
        xs = torch.linspace(-0.5 * extent_m, 0.5 * extent_m, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        if abs(fault_throw_m) > 1e-3:
            az = math.radians(fault_az_deg)
            dist = X * math.cos(az) + Y * math.sin(az)
            H = H + float(fault_throw_m) * torch.sigmoid(dist / max(extent_m * 0.08, 2.0))

        # 3D lithological hardness variations (dipping sedimentary/metamorphic resistance strata)
        dip = 0.08 * X - 0.05 * Y
        strata = 0.5 + 0.5 * torch.sin((H + dip) * 1.15 + 0.4 * torch.sin(X * 0.14))
        hardness = (0.45 + 0.55 * strata).clamp(0.25, 1.0)
        H = H - H.min()
    return H.cpu().numpy().astype(np.float32), hardness.cpu().numpy().astype(np.float32)


def simulate_glacial_uvalley_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    ice_flux: float = 1.0,
    steps: int = 35,
    channel_axis: str = "z",
) -> np.ndarray:
    """Glen's Flow Law (n=3) glacial valley ice-sheet abrasion carving parabolic U-valleys & steep granite walls."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        # Gently sinuous tectonic valley trunk line seeded by existing crustal lows
        if channel_axis == "z":
            c_line = 0.14 * torch.sin(Y * 2.4 + 0.35) - 0.06 * torch.cos(Y * 4.5 - 0.2)
            d_axis = (X - c_line).abs()
            slope_tilt = 0.08 * (-Y)
        else:
            c_line = 0.14 * torch.sin(X * 2.4 + 0.35)
            d_axis = (Y - c_line).abs()
            slope_tilt = 0.08 * (-X)

        # Deterministic FFT multi-scale rock-spur/buttress modulation field (k in [3..16], beta=2.4)
        # so the back-west granite headwall carves into craggy 3D spurs, ribs & chutes!
        b_gen = torch.Generator(device=device).manual_seed(4049)
        ky_b = torch.fft.fftfreq(ny, device=device)[:, None] * float(ny)
        kx_b = torch.fft.rfftfreq(nx, device=device)[None, :] * float(nx)
        kr_b = torch.sqrt(kx_b * kx_b + ky_b * ky_b).clamp_min(1.0)
        b_band = ((kr_b >= 3.0) & (kr_b <= 16.0)).float()
        amp_b = kr_b.pow(-0.5 * (2.4 + 1.0)) * b_band
        br = torch.randn((ny, kx_b.shape[1]), generator=b_gen, device=device)
        bi = torch.randn((ny, kx_b.shape[1]), generator=b_gen, device=device)
        b_fld = torch.fft.irfft2(torch.complex(br, bi) * amp_b, s=(ny, nx))
        b_min, b_max = b_fld.min(), b_fld.max()
        buttress = ((b_fld - b_min) / (b_max - b_min).clamp_min(1e-5)).clamp(0.0, 1.0)

        # Broad, gently undulating valley meadow & forested benchlands (~68% < 18 deg soil-mantled ground!)
        # backed by a dramatic craggy granite cliff headwall along the back-west flank.
        x_back = (-X - 0.32 + 0.14 * torch.sin(Y * 2.2)) if channel_axis == "z" else (-Y - 0.32 + 0.14 * torch.sin(X * 2.2))
        meadow_und = 1.65 * (H - H.min()) / (H.max() - H.min()).clamp_min(1.0)
        H = meadow_und + 0.95 * buttress

        # Accumulate glacier ice depth in trunk trough (Glen n=3 basal velocity u_b ~ h_ice^3 * |grad S|^2)
        h_max_ice = 12.0 * float(ice_flux)
        valley_well = torch.exp(-(d_axis / 0.44).pow(2.2))
        back_wall_m = torch.sigmoid((x_back - 0.22) / 0.085) * ((x_back - 0.10).clamp_min(0.0) / 0.58).clamp(0.0, 1.25).pow(1.05)
        for _ in range(max(1, int(steps))):
            S_bed = H + slope_tilt * 16.0
            h_ice = (h_max_ice * valley_well * (1.0 - 0.35 * (H - H.min()) / (H.max() - H.min()).clamp_min(1.0))).clamp_min(0.0)
            S_surf = S_bed + h_ice
            Sp = F.pad(S_surf[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gx = (Sp[1:-1, 2:] - Sp[1:-1, :-2]) / (2.0 * max(dx, 0.05))
            gy = (Sp[2:, 1:-1] - Sp[:-2, 1:-1]) / (2.0 * max(dx, 0.05))
            gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            abr = (0.0020 * (h_ice / max(h_max_ice, 1.0)).pow(1.6) * (0.30 + gmag.pow(1.10))).clamp(0.0, 0.14)
            H_sm = F.avg_pool2d(F.pad(H[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            H = H - abr * (1.0 + 0.6 * valley_well) + 0.06 * (H_sm - H) * (1.0 - 0.75 * back_wall_m.clamp(0.0, 1.0))
            H = H + 0.39 * back_wall_m * (0.72 + 0.52 * buttress) * float(ice_flux)
            H = _apply_thermal_talus_cap_gpu(H, dx, repose_deg=48.5, rate=0.14)

        # Gentle meandering shallow glacial meltwater creek along valley bench edge
        thal = -0.90 * torch.exp(-(d_axis / 0.085).pow(2.2))
        H = H + thal
        H = (H - H.min()).clamp_min(0.0)
    return H.cpu().numpy().astype(np.float32)


def simulate_stratified_cliff_retreat_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    strata_period_m: float = 3.2,
    caprock_ratio: float = 3.5,
    steps: int = 45,
) -> np.ndarray:
    """Differential caprock/mudstone scarp retreat + talus apron deposition (stepped Navajo mesas/buttes)."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        # Seed central dry arroyo & opposing mesa plateaus from tectonic block + crustal dips
        arroyo_c = 0.15 * torch.sin(Y * 2.7 + 0.3) - 0.07 * torch.cos(Y * 4.9)
        d_arr = (X - arroyo_c).abs()
        plateau = ((d_arr - 0.26) / 0.44).clamp(0.0, 1.0).pow(1.25)
        H = H * (0.35 + 0.40 * plateau) + 14.5 * plateau - 1.2 * torch.exp(-(d_arr / 0.11).pow(2.2))

        talus = torch.zeros_like(H)
        period = max(1.0, float(strata_period_m))
        tan_repose = math.tan(math.radians(33.0)) * dx
        for _ in range(max(1, int(steps))):
            # Horizontal-dipping sedimentary strata hardness: resistant sandstone caprock vs soft recessed mudstone
            dip_z = 0.45 * X - 0.30 * Y
            st_phase = torch.sin(((H + dip_z) * (2.0 * math.pi / period)))
            is_cap = torch.sigmoid(st_phase * 4.0)
            erodibility = 1.0 / (1.0 + (float(caprock_ratio) - 1.0) * is_cap)

            Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * max(dx, 0.05))
            gy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * max(dx, 0.05))
            slope = torch.sqrt(gx * gx + gy * gy + 1e-6)
            # Soft mudstone retreats rapidly on steep faces, undercutting resistant caprock ledges!
            retreat = (0.095 * erodibility * slope.clamp(0.0, 2.5)).clamp(0.0, 0.28)
            H = H - retreat
            # Eroded debris sloughs downhill conservatively into smooth talus aprons below 33 deg repose
            talus = talus + retreat * 0.45
            S = H + talus
            Sp = F.pad(S[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            nb_min = torch.minimum(
                torch.minimum(Sp[1:-1, :-2], Sp[1:-1, 2:]),
                torch.minimum(Sp[:-2, 1:-1], Sp[2:, 1:-1]),
            )
            excess = (S - nb_min - tan_repose).clamp_min(0.0)
            shed = torch.minimum(talus * 0.45, excess * 0.22)
            talus = talus - shed
            shed_nb = F.avg_pool2d(F.pad(shed[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            talus = talus + shed_nb * 0.92
        H_out = H + talus
        H_out = (H_out - H_out.min()).clamp_min(0.0)
    return H_out.cpu().numpy().astype(np.float32)


def simulate_coastal_wave_cut_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    sea_level_m: float = 2.5,
    wave_dir: tuple[float, float] = (0.0, 1.0),
    steps: int = 40,
) -> np.ndarray:
    """Wave-energy refraction, headland cliff-toe notching & pocket-cove sand deposition PDE."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        # Gently curving headland coastline from tectonic crust + sea-level drop toward -Y ocean side
        shore_curve = 0.08 + 0.14 * torch.sin(X * 2.5 + 0.4) - 0.06 * torch.cos(X * 5.2)
        d_cl = Y - shore_curve
        bluff = 11.8 * torch.sigmoid(d_cl / 0.085)
        H = H * 0.42 + bluff + 2.4 * ((d_cl + 0.45) / 0.55).clamp(-0.6, 1.0) * (1.0 - torch.sigmoid(d_cl / 0.085))

        # Wave energy focuses on seaward-facing headlands & deposits suspended sand in sheltered pocket coves
        wl = max(math.hypot(wave_dir[0], wave_dir[1]), 1e-4)
        wx, wy = float(wave_dir[0]) / wl, float(wave_dir[1]) / wl
        for _ in range(max(1, int(steps))):
            Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * max(dx, 0.05))
            gy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * max(dx, 0.05))
            # Wave-facing shore band around sea_level_m
            near_sea = torch.exp(-((H - sea_level_m) / 2.2).pow(2))
            face_wave = (-(gx * wx + gy * wy) / torch.sqrt(gx * gx + gy * gy + 0.15)).clamp(0.0, 1.0)
            H_sm = F.avg_pool2d(F.pad(H[None, None], (3, 3, 3, 3), mode="replicate"), 7, stride=1)[0, 0]
            headland = ((H - H_sm) / 1.8).clamp(0.0, 1.0)
            cove = ((H_sm - H) / 1.8).clamp(0.0, 1.0)
            notch = 0.065 * near_sea * (0.35 + 0.65 * face_wave) * (0.45 + 0.85 * headland)
            dep = 0.042 * near_sea * cove
            H = H - notch + dep
            # Wave-cut submerged platform grading smoothly seaward
            subm = torch.sigmoid((sea_level_m - H) * 0.9)
            H_sub = F.avg_pool2d(F.pad(H[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            H = H + 0.08 * subm * (H_sub - H)

        H = (H - H.min()).clamp_min(0.0)
    return H.cpu().numpy().astype(np.float32)


def _fft_band_field_gpu(
    ny: int,
    nx: int,
    device,
    *,
    seed: int,
    k_lo: float = 3.0,
    k_hi: float = 14.0,
    beta: float = 2.4,
):
    """Deterministic band-limited isotropic FFT modulation field normalized to [0, 1]."""
    import torch

    gen = torch.Generator(device=device).manual_seed(int(seed))
    ky = torch.fft.fftfreq(ny, device=device)[:, None] * float(ny)
    kx = torch.fft.rfftfreq(nx, device=device)[None, :] * float(nx)
    kr = torch.sqrt(kx * kx + ky * ky).clamp_min(1.0)
    band = ((kr >= float(k_lo)) & (kr <= float(k_hi))).float()
    amp = kr.pow(-0.5 * (float(beta) + 1.0)) * band
    re = torch.randn((ny, kx.shape[1]), generator=gen, device=device)
    im = torch.randn((ny, kx.shape[1]), generator=gen, device=device)
    fld = torch.fft.irfft2(torch.complex(re, im) * amp, s=(ny, nx))
    f_min, f_max = fld.min(), fld.max()
    return ((fld - f_min) / (f_max - f_min).clamp_min(1e-5)).clamp(0.0, 1.0)


def _apply_thermal_talus_cap_gpu(H, dx: float, repose_deg: float = 42.0, rate: float = 0.14):
    """One isotropic 8-neighbor thermal talus relaxation step limiting cliff slopes to repose_deg."""
    import torch
    import torch.nn.functional as F

    tan_r = math.tan(math.radians(repose_deg)) * max(dx, 0.05)
    tan_rd = tan_r * 1.41421356
    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    flux = torch.zeros_like(H)
    for nb in (Hp[1:-1, :-2], Hp[1:-1, 2:], Hp[:-2, 1:-1], Hp[2:, 1:-1]):
        diff = nb - H
        flux = flux + rate * (diff.abs() - tan_r).clamp_min(0.0) * torch.sign(diff)
    for nb in (Hp[:-2, :-2], Hp[:-2, 2:], Hp[2:, :-2], Hp[2:, 2:]):
        diff = nb - H
        flux = flux + (rate * 0.7071) * (diff.abs() - tan_rd).clamp_min(0.0) * torch.sign(diff)
    return H + flux


def simulate_fluvial_gorge_knickpoint_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    waterfall_drops: int = 2,
    gorge_depth_m: float = 9.2,
    terrace_width: float = 0.30,
    steps: int = 45,
    seed: int = 301,
) -> np.ndarray:
    """Stream-power fluvial incision + differential basalt sill knickpoint waterfalls / wide alluvial terraces.

    When waterfall_drops > 0 (`tropical_rainforest`): resistant basalt sills (3.5x harder) hold stepped
    knickpoint ledges plunging into a low-slope overdeepened plunge pool flanked by FFT-buttressed gorge walls.
    When waterfall_drops == 0 (`pnw_temperate_rainforest`): wide lateral planation yields broad soil-mantled
    alluvial redwood terraces flanking a meandering incised salmon creek.
    """
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H_cr = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H_cr.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        buttress = _fft_band_field_gpu(ny, nx, device, seed=seed + 17, k_lo=3.0, k_hi=14.0, beta=2.4)

        # Gently sinuous tectonic drainage axis aligned along Z (Y index)
        c_line = 0.16 * torch.sin(Y * 2.5 - 0.3) + 0.05 * torch.cos(Y * 4.8 + 0.5) * (0.5 + 0.5 * buttress)
        d_ch = (X - c_line).abs()
        tw = max(0.16, float(terrace_width))

        if waterfall_drops > 0:
            # Stepped resistant basalt sill knickpoint ledges descending -Y -> +Y into a calm plunge pool
            ledge_1 = 3.8 * (1.0 - torch.sigmoid((Y + 0.32 - 0.07 * (buttress - 0.5)) / 0.075))
            ledge_2 = (2.6 * (1.0 - torch.sigmoid((Y + 0.02 + 0.06 * (buttress - 0.5)) / 0.085))
                       if waterfall_drops >= 2 else torch.zeros_like(Y))
            gorge_wall = float(gorge_depth_m) * ((d_ch - tw) / max(0.68, 1.0 - tw)).clamp(0.0, 1.0).pow(1.22)
            # Broad low-slope plunge pool basin at v in [0.22..0.56]
            plunge = torch.exp(-(((X - c_line).abs() / 0.25).pow(2.2) + ((Y - 0.36).abs() / 0.22).pow(2.2)))
            H = H_cr * (0.28 + 0.50 * torch.sigmoid((d_ch - tw * 0.9) / 0.10)) + ledge_1 + ledge_2 + gorge_wall * (0.78 + 0.42 * buttress) - 2.6 * plunge
            # Basalt sill hardness (3.5x lower erodibility near knickpoint crests)
            sill_band = torch.exp(-((Y + 0.34) / 0.08).pow(2)) + (torch.exp(-((Y + 0.04) / 0.08).pow(2)) if waterfall_drops >= 2 else 0.0)
            hardness = (0.45 + 0.55 * sill_band.clamp(0.0, 1.0) + 0.25 * buttress).clamp(0.35, 1.5)
            repose_deg = 44.0
        else:
            # Wide alluvial redwood terrace valley with gentle soil-mantled benches flanking a meandering salmon creek
            wall_ramp = ((d_ch - tw) / max(0.62, 1.0 - tw)).clamp(0.0, 1.0).pow(1.38)
            slope_tilt = 1.6 * (-Y)
            creek_incise = -2.2 * torch.exp(-(d_ch / 0.11).pow(2.2))
            H = H_cr * (0.26 + 0.46 * torch.sigmoid((d_ch - tw) / 0.14)) + float(gorge_depth_m) * wall_ramp * (0.80 + 0.36 * buttress) + slope_tilt + creek_incise
            hardness = (0.65 + 0.35 * buttress).clamp(0.45, 1.2)
            repose_deg = 36.0

        # Effective upstream drainage area proxy A_eff concentrated in trunk valley & downstream plunge
        A_eff = (0.25 + 1.8 * torch.exp(-(d_ch / (tw * 0.85)).pow(2.0))) * ((Y + 1.35) * 0.55).clamp(0.25, 1.5)
        erod = 1.0 / (1.0 + 2.5 * (hardness - 0.45).clamp_min(0.0))

        for _ in range(max(1, int(steps))):
            Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * max(dx, 0.05))
            gy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * max(dx, 0.05))
            gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            # Stream-power incision + diffusive hillslope creep
            incise = (0.042 * erod * A_eff.sqrt() * gmag.clamp(0.0, 2.0)).clamp(0.0, 0.16)
            H_sm = F.avg_pool2d(F.pad(H[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            H = H - incise + (0.055 if waterfall_drops > 0 else 0.09) * (H_sm - H)
            H = _apply_thermal_talus_cap_gpu(H, dx, repose_deg=repose_deg, rate=0.14)

        if waterfall_drops > 0:
            # Keep plunge-pool bed calm and low-slope (< 8 deg) for water lilies & emerald basin optics
            plunge_m = torch.exp(-(((X - c_line).abs() / 0.22).pow(2.4) + ((Y - 0.36).abs() / 0.20).pow(2.4)))
            p_base = H.min() + 0.18
            H = H * (1.0 - 0.85 * plunge_m) + p_base * (0.85 * plunge_m)
        else:
            # Smooth gentle alluvial floor along salmon creek for aquatic/riparian habitat
            fl_m = torch.exp(-(d_ch / 0.12).pow(2.4))
            H_fl = F.avg_pool2d(F.pad(H[None, None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0, 0]
            H = H + 0.30 * fl_m * (H_fl - H)

        H = (H - H.min()).clamp_min(0.0)
    return H.cpu().numpy().astype(np.float32)


def simulate_glacial_cirque_fjord_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    mode: str = "cirque",
    ice_flux: float = 1.05,
    steps: int = 40,
    seed: int = 409,
) -> np.ndarray:
    """Glen's Flow Law (n=3) glacial amphitheater cirque tarn or tidewater calving fjord PDE."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H_cr = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H_cr.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        arete = _fft_band_field_gpu(ny, nx, device, seed=seed + 29, k_lo=3.0, k_hi=14.0, beta=2.3)

        if mode == "fjord":
            # Tidewater outlet glacier flowing from calving headwall (-Z) toward open sea (+Z mouth < 0.20*relief)
            c_line = 0.08 * torch.sin(Y * 2.4 + 0.25)
            d_axis = (X - c_line).abs()
            head_wall = torch.sigmoid((-Y - 0.36 + 0.08 * (arete - 0.5)) / 0.10)
            flank = torch.sigmoid((d_axis - 0.36) / 0.115)
            sea_open = torch.sigmoid((Y + 0.42) / 0.14)
            H = H_cr * (0.20 + 0.45 * flank) + 7.8 * flank * (0.76 + 0.40 * arete) + 9.4 * head_wall * (0.80 + 0.36 * arete)
            trough = torch.exp(-(d_axis / 0.31).pow(2.4)) * sea_open
            h_max_ice = 12.0 * float(ice_flux)
            repose_deg = 40.5
        else:
            # Rotational alpine cirque amphitheater surrounding an overdeepened flat tarn basin
            rx = X * 0.96
            ry = (Y - 0.24) * 0.92
            r_c = torch.sqrt(rx * rx + ry * ry + 1e-6)
            # Open lip slightly toward +Y threshold sill so the cirque forms a 3-sided horseshoe amphitheater
            head_wt = (0.42 + 0.58 * torch.sigmoid((-Y + 0.45) / 0.28))
            rim = ((r_c - 0.30) / 0.62).clamp(0.0, 1.25).pow(1.22) * head_wt
            H = H_cr * (0.20 + 0.48 * rim.clamp(0.0, 1.0)) + 11.4 * rim * (0.76 + 0.42 * arete)
            trough = torch.exp(-(r_c / 0.31).pow(2.4))
            h_max_ice = 11.5 * float(ice_flux)
            repose_deg = 40.5

        for _ in range(max(1, int(steps))):
            h_ice = (h_max_ice * trough * (1.0 - 0.35 * (H - H.min()) / (H.max() - H.min()).clamp_min(1.0))).clamp_min(0.0)
            S_surf = H + h_ice
            Sp = F.pad(S_surf[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gx = (Sp[1:-1, 2:] - Sp[1:-1, :-2]) / (2.0 * max(dx, 0.05))
            gy = (Sp[2:, 1:-1] - Sp[:-2, 1:-1]) / (2.0 * max(dx, 0.05))
            gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            # Glen n=3 basal abrasion carving flat-bottomed trough & steepened rock walls
            abr = (0.0032 * (h_ice / max(h_max_ice, 1.0)).pow(1.7) * (0.35 + gmag.pow(1.15))).clamp(0.0, 0.22)
            H_sm = F.avg_pool2d(F.pad(H[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            H = H - abr * (1.0 + 0.9 * trough) + 0.045 * (H_sm - H)
            H = _apply_thermal_talus_cap_gpu(H, dx, repose_deg=repose_deg, rate=0.14)

        if mode == "fjord":
            # Ensure clean open submarine fjord channel reaching v=+1 edge (< 0.20 * relief)
            sea_floor_mask = torch.exp(-(d_axis / 0.28).pow(2.8)) * torch.sigmoid((Y + 0.32) / 0.12)
            H = H * (1.0 - 0.88 * sea_floor_mask)
            H = (H - H.min()).clamp_min(0.0)
            # Slight downward grade into outer sea at +Z mouth so water_mask covers the whole fjord exit
            mouth_dep = 0.08 * (H.max() - H.min()) * torch.sigmoid((Y - 0.55) / 0.14) * torch.exp(-(d_axis / 0.30).pow(2.4))
            H = (H - mouth_dep).clamp_min(0.0)
        else:
            # Smooth flat overdeepened tarn basin (h_norm < 0.18, slope < 6 deg)
            tarn_m = torch.exp(-((X * 0.96).pow(2) + ((Y - 0.24) * 0.92).pow(2)) / (0.28 ** 2))
            H = H * (1.0 - 0.82 * tarn_m)
            H = (H - H.min()).clamp_min(0.0)
    return H.cpu().numpy().astype(np.float32)


def kopje_bedrock_surface(ny: int, nx: int, dx: float, *, seed: int = 509) -> tuple[np.ndarray, np.ndarray]:
    """Sound-granite surface of three jointed tors; returns `(elevation_m, rho)`.

    Two steep joint sets (24 deg from the grid, 2.4-6.0 m and 2.0-4.6 m apart, cross joints offset between slabs) cut
    each tor into blocks. A block's top is one plane, stepped in 1.5 m exfoliation sheets under a convex bornhardt
    envelope, and its corners are weathered to a 0.65 m radius. Elevation is -50 m where no rock is exposed; `rho` is
    the normalised distance to the nearest tor (1 at its nominal foot).
    """
    rng = np.random.default_rng(int(seed) + 97)
    Lx, Ly = dx * (nx - 1), dx * (ny - 1)
    X, Z = np.meshgrid(np.linspace(-0.5 * Lx, 0.5 * Lx, nx), np.linspace(-0.5 * Ly, 0.5 * Ly, ny))
    ph = rng.uniform(0.0, 2.0 * math.pi, 4)
    c, s = math.cos(math.radians(24.0)), math.sin(math.radians(24.0))
    # Joints are gently curved: +-0.35 m over tens of metres
    p = X * c + Z * s + 0.35 * np.sin(0.16 * Z + ph[0]) * np.cos(0.11 * X + ph[1])
    q = -X * s + Z * c + 0.35 * np.sin(0.14 * X + ph[2]) * np.cos(0.13 * Z + ph[3])
    span = 0.5 * math.hypot(Lx, Ly) + 8.0

    def _joints(lo: float, hi: float) -> np.ndarray:
        return -span - rng.uniform(0.0, hi) + np.concatenate([[0.0], np.cumsum(rng.uniform(lo, hi, int(2.0 * span / lo) + 8))])

    tors = ((-0.40, -0.32, 0.26, 0.22, 10.4), (-0.12, -0.41, 0.19, 0.17, 8.0), (-0.50, -0.05, 0.18, 0.16, 7.2))
    hx, hz, sheet, r_c = 0.5 * Lx, 0.5 * Ly, 1.5, 0.65
    rho = np.min([np.hypot((X / hx - tx) / rx, (Z / hz - tz) / rz) for tx, tz, rx, rz, _ in tors], axis=0)
    bp = _joints(2.4, 6.0)
    ip = np.searchsorted(bp, p, side="right") - 1
    H = np.full((ny, nx), -50.0)
    for i in np.unique(ip):
        m = ip == i
        bq = _joints(2.0, 4.6)
        iq = np.searchsorted(bq, q[m], side="right") - 1
        w_p, w_q = bp[i + 1] - bp[i], bq[iq + 1] - bq[iq]
        cp, cq = 0.5 * (bp[i + 1] + bp[i]), 0.5 * (bq[iq + 1] + bq[iq])
        cx, cz = (cp * c - cq * s) / hx, (cp * s + cq * c) / hz
        r1, r2, r3 = rng.random((3, len(bq)))[:, iq]
        top = np.zeros(len(iq))
        for tx, tz, rx, rz, cap in tors:
            r_b = np.hypot((cx - tx) / rx, (cz - tz) / rz) + 0.42 * (r1 - 0.5)
            top = np.maximum(top, cap * (1.0 - np.clip(r_b, 0.0, 1.0) ** 2.4))
        top = np.floor(top / sheet) * sheet
        fp, fq = (p[m] - cp) / w_p, (q[m] - cq) / w_q
        tilt = 0.7 * (r2 - 0.5) + 0.55 * (r3 - 0.5) * fp + 0.45 * (r2 - 0.5) * fq
        edge = np.minimum(w_p * (0.5 - np.abs(fp)), w_q * (0.5 - np.abs(fq)))
        shoulder = r_c * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - (1.0 - np.clip(edge, 0.0, r_c) / r_c) ** 2)))
        H[m] = np.where(top > 0.0, 1.9 + top + tilt - shoulder, -50.0)
    return H.astype(np.float32), rho.astype(np.float32)


def simulate_differential_weathering_basin_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    mode: str = "kopje",
    steps: int = 42,
    seed: int = 509,
) -> np.ndarray:
    """Saprolite etchplain kopje stripping (`savanna_steppe`) or CaCO3 karst lagoon dissolution (`mangrove_karst_wetland`)."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H_cr = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H_cr.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        joint = _fft_band_field_gpu(ny, nx, device, seed=seed + 37, k_lo=3.0, k_hi=13.0, beta=2.4)

        if mode == "karst":
            # Sinuous intertidal lagoon channel opening cleanly at both +Z and -Z seaward boundaries
            lag_c = 0.09 * torch.sin(Y * 2.8 + 0.3) - 0.05 * torch.cos(Y * 5.2)
            d_lag = (X - lag_c).abs()
            karst_rim = ((d_lag - 0.50) / 0.44).clamp(0.0, 1.0).pow(1.22)
            hardness = (0.12 + 0.88 * karst_rim * (0.72 + 0.42 * joint)).clamp(0.1, 1.0)
            H = H_cr * (0.18 + 0.35 * karst_rim) + 8.6 * karst_rim * (0.76 + 0.42 * joint)
            w_sat = torch.sigmoid((0.52 - d_lag) / 0.09)
            for _ in range(max(1, int(steps))):
                # Carbonate CaCO3 dissolution strips soft lagoon floor while resistant stepped travertine ledges persist
                diss = 0.065 * w_sat * (1.0 - hardness)
                H = H - diss
                # Tidal-flat smoothing across submerged mudflat shoals
                H_sm = F.avg_pool2d(F.pad(H[None, None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0, 0]
                H = H + 0.14 * w_sat * (H_sm - H)
                # Subtle stepped travertine rim benches
                step_p = torch.sin(H * 2.4)
                H = H - 0.015 * karst_rim * (1.0 - torch.sigmoid(step_p * 3.5))
                H = _apply_thermal_talus_cap_gpu(H, dx, repose_deg=39.0, rate=0.12)
            # Keep lagoon floor cleanly below 0.24 * relief across seaward mouths (v = +-1)
            lag_m = torch.exp(-(d_lag / 0.39).pow(2.8))
            H = H * (1.0 - 0.82 * lag_m)
            H = (H - H.min()).clamp_min(0.0)
        else:
            # Etchplain stripping: weathered saprolite (soft, relaxes to repose) is lowered around sound granite (hard,
            # keeps its joint-bounded faces). The exposed surface is the higher of the two.
            rock_np, rho_np = kopje_bedrock_surface(ny, nx, float(dx), seed=seed)
            rock = torch.as_tensor(rock_np, device=device)
            rho = torch.as_tensor(rho_np, device=device)
            pan = torch.exp(-(((X - 0.28) / 0.24).pow(2) + ((Y - 0.26) / 0.21).pow(2)))
            pediment = 1.3 * torch.exp(-(rho / 1.1).pow(4.0)) * (0.8 + 0.4 * joint)
            S = H_cr * 0.16 + 1.85 + 0.55 * (X * 0.28 - Y * 0.32) - 2.6 * pan + pediment
            for _ in range(max(1, int(steps))):
                S_sm = F.avg_pool2d(F.pad(S[None, None], (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0, 0]
                S = S + 0.22 * (S_sm - S) - 0.014 * (1.0 - pan)
                S = _apply_thermal_talus_cap_gpu(S, dx, repose_deg=33.0, rate=0.14)
            # Pan deflation and the datum act on the saprolite only: the bedrock keeps its absolute elevation
            S = S * (1.0 - 0.78 * pan)
            H = torch.maximum(S - S.min(), rock)
    return H.cpu().numpy().astype(np.float32)


def simulate_volcanic_caldera_lava_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    steps: int = 45,
    seed: int = 607,
) -> np.ndarray:
    """Asymmetric ring-fault piston caldera collapse + Bingham viscoplastic pahoehoe lava terrace PDE."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H_cr = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H_cr.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        spire = _fft_band_field_gpu(ny, nx, device, seed=seed + 43, k_lo=3.0, k_hi=14.0, beta=2.2)

        # Asymmetric ring-fault caldera rim (perturbed radius + breached SE spillway -> non-circular!)
        dx_c = X * 0.96 - 0.04
        dy_c = (Y + 0.06) * 0.94
        r_raw = torch.sqrt(dx_c * dx_c + dy_c * dy_c + 1e-6)
        r_cal = (r_raw + 0.09 * (spire - 0.5)).clamp_min(0.0)
        ang = torch.atan2(dy_c, dx_c)
        breach = 1.0 - 0.50 * torch.exp(-((ang - 0.72) / 0.44).pow(2))
        # Steep craggy inner caldera fault scarp + gentle outer basalt shield slope (pahoehoe apron!)
        w_rim = torch.where(r_cal < 0.62, torch.full_like(r_cal, 0.22), torch.full_like(r_cal, 0.46))
        rim = torch.exp(-(((r_cal - 0.62) / w_rim).pow(2))) * breach
        crater = torch.exp(-(r_cal / 0.34).pow(2.5))
        H = H_cr * 0.28 + 11.2 * rim * (0.76 + 0.42 * spire) - 2.4 * crater

        # Bingham viscoplastic lava flow from flank vents: flows only where h_lava * |grad S| > tau_y!
        v1 = torch.exp(-(((X + 0.52) / 0.16).pow(2) + ((Y + 0.44) / 0.16).pow(2)))
        v2 = torch.exp(-(((X - 0.48) / 0.15).pow(2) + ((Y + 0.36) / 0.15).pow(2)))
        lava = (v1 + 0.85 * v2) * 1.15
        tau_y = 0.085
        for _ in range(max(1, int(steps))):
            S = H + lava
            Sp = F.pad(S[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            nb_avg = F.avg_pool2d(Sp[None, None], 3, stride=1)[0, 0]
            gx = (Sp[1:-1, 2:] - Sp[1:-1, :-2]) / (2.0 * max(dx, 0.05))
            gy = (Sp[2:, 1:-1] - Sp[:-2, 1:-1]) / (2.0 * max(dx, 0.05))
            gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            shear = lava * gmag
            mobile = (shear > tau_y).float() * ((shear - tau_y) / (shear + 0.05)).clamp(0.0, 1.0)
            # Flow downslope toward lower neighbors and freeze into lobate terrace benches
            d_flow = (0.28 * mobile * (S - nb_avg)).clamp(-0.18, 0.18)
            lava_new = (lava - d_flow * 0.55).clamp_min(0.0)
            lava_nb = F.avg_pool2d(F.pad(d_flow.clamp_min(0.0)[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            lava = (lava_new + lava_nb * 0.55).clamp(0.0, 2.2)
            # Ring-fault scarp steepening & talus capping
            H = _apply_thermal_talus_cap_gpu(H, dx, repose_deg=39.5, rate=0.14)

        H_out = H + lava
        for _ in range(8):
            H_out = _apply_thermal_talus_cap_gpu(H_out, dx, repose_deg=39.5, rate=0.14)
        # Ensure flat calm crater lake floor inside central subsided basin
        lake_m = torch.exp(-(r_cal / 0.30).pow(2.8))
        H_out = H_out * (1.0 - 0.86 * lake_m)
        H_out = (H_out - H_out.min()).clamp_min(0.0)
    return H_out.cpu().numpy().astype(np.float32)


def simulate_alluvial_meander_pde_gpu(
    H0: np.ndarray,
    dx: float,
    *,
    steps: int = 45,
    seed: int = 709,
) -> np.ndarray:
    """Ikeda-Parker-Sawai (1981) curvature-driven lateral bend migration + cut-bank / point-bar / oxbow PDE."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        H_cr = torch.as_tensor(np.ascontiguousarray(H0, dtype=np.float32), device=device)
        ny, nx = H_cr.shape
        ys = torch.linspace(-1.0, 1.0, ny, device=device)
        xs = torch.linspace(-1.0, 1.0, nx, device=device)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        scroll = _fft_band_field_gpu(ny, nx, device, seed=seed + 53, k_lo=4.0, k_hi=12.0, beta=2.5)

        # 1. Explicit 1D centerline bend migration (Ikeda-Parker-Sawai upstream-lagged curvature C_eff!)
        ns = 128
        u_s = np.linspace(-1.05, 1.05, ns, dtype=np.float32)
        ds = float(u_s[1] - u_s[0])
        v_c = (0.14 * np.sin(u_s * 3.1 + 0.35) + 0.04 * np.cos(u_s * 5.8 - 0.4)).astype(np.float32)
        E0 = 0.0042
        chi_lag = 0.62
        for _ in range(max(1, int(steps))):
            dv = np.gradient(v_c, ds)
            d2v = np.gradient(dv, ds)
            curv = d2v / np.power(1.0 + dv * dv, 1.5)
            c_eff = np.zeros_like(curv)
            c_eff[0] = curv[0]
            for i in range(1, ns):
                c_eff[i] = (1.0 - chi_lag * ds * 6.0) * c_eff[i - 1] + (chi_lag * ds * 6.0) * curv[i]
            # Smooth lateral migration with pinned outer valley walls
            v_c = v_c + E0 * np.clip(c_eff, -4.0, 4.0) * (1.0 - np.clip(np.abs(u_s) - 0.72, 0.0, 1.0) * 2.5)
            v_c = np.clip(v_c, -0.44, 0.44)
        # Recompute final signed curvature for asymmetric outer cut-bank vs inner point-bar!
        dv = np.gradient(v_c, ds)
        curv_f = np.gradient(dv, ds) / np.power(1.0 + dv * dv, 1.5)

        # Interpolate migrated centerline & curvature onto GPU grid columns X
        idx_f = np.clip((xs.cpu().numpy() - u_s[0]) / max(u_s[-1] - u_s[0], 1e-4) * (ns - 1), 0.0, ns - 1.001)
        vc_x = torch.as_tensor(np.interp(idx_f, np.arange(ns), v_c).astype(np.float32), device=device)[None, :].expand(ny, nx)
        cf_x = torch.as_tensor(np.interp(idx_f, np.arange(ns), curv_f).astype(np.float32), device=device)[None, :].expand(ny, nx)

        signed_d = Y - vc_x
        d_ch = signed_d.abs()
        # Outer concave bank: sign(signed_d) == -sign(curv) steepens; inner convex bank builds gentle point-bar!
        outer_mask = ((-torch.sign(cf_x) * signed_d) / 0.14).clamp(0.0, 1.0)
        curv_mag = cf_x.abs().clamp(0.0, 3.5) / 3.5
        half_w = 0.115
        thalweg_shift = -0.040 * torch.tanh(cf_x * 1.4)
        d_asym = (signed_d - thalweg_shift).abs()

        # Broad gentle floodplain + asymmetric channel bathymetry + outer cut-bank bluff + inner point-bar scrolls
        valley_bluff = 4.2 * ((Y.abs() - 0.62) / 0.38).clamp(0.0, 1.0).pow(1.45) * (0.85 + 0.30 * scroll)
        channel = -3.10 * torch.exp(-(d_asym / (half_w * 1.25)).pow(2.8))
        cut_bank = 1.65 * curv_mag * outer_mask * torch.exp(-((d_ch - half_w * 1.50) / 0.080).pow(2))
        point_bar = 0.45 * curv_mag * (1.0 - outer_mask) * torch.exp(-((d_ch - half_w * 1.25) / 0.16).pow(2)) * (0.65 + 0.35 * scroll)
        # Calm abandoned cutoff oxbow depression on the southern bend side
        oxbow = -2.85 * torch.exp(-(((X + 0.34) / 0.27).pow(2) + ((Y + 0.42) / 0.19).pow(2)).pow(1.25))

        H = H_cr * 0.12 + valley_bluff + channel + cut_bank + point_bar + oxbow
        # Light diffusive smoothing to preserve gentle floodplain slopes while retaining asymmetric banks
        for _ in range(18):
            H_sm = F.avg_pool2d(F.pad(H[None, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0, 0]
            H = H + 0.14 * (H_sm - H) * (1.0 - 0.72 * cut_bank.clamp(0.0, 1.0))
        H = (H - H.min()).clamp_min(0.0)
    return H.cpu().numpy().astype(np.float32)


def upsample_corner_aligned(a: np.ndarray, ny: int, nx: int, *, cubic: bool = False) -> np.ndarray:
    """Resample a vertex grid whose first/last samples sit exactly ON the domain edges (`linspace(-L/2, L/2, n)`).

    Image resizers treat samples as pixel centres, which shifts vertex data by up to half a coarse cell towards the
    border. Corner alignment maps node 0 -> 0 and node n-1 -> m-1. Both kernels reproduce a linear field exactly up to
    the edge: the cubic one is Catmull-Rom (torch's a = -0.75 bicubic ripples on slopes) with linear ghost nodes.
    """
    out = np.asarray(a, dtype=np.float64)
    if out.shape == (ny, nx):
        return out.astype(np.float32)
    for axis, m in ((0, ny), (1, nx)):
        v = np.moveaxis(out, axis, 0)
        n = v.shape[0]
        t = np.linspace(0.0, n - 1.0, m)
        i = np.minimum(t.astype(np.int64), n - 2)
        s = (t - i)[:, None]
        if cubic:
            g = np.concatenate([2.0 * v[:1] - v[1:2], v, 2.0 * v[-1:] - v[-2:-1]])
            p0, p1, p2, p3 = g[i], g[i + 1], g[i + 2], g[i + 3]
            r = p1 + 0.5 * s * (p2 - p0 + s * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + s * (3.0 * (p1 - p2) + p3 - p0)))
        else:
            r = v[i] * (1.0 - s) + v[i + 1] * s
        out = np.moveaxis(r, 0, axis)
    return np.ascontiguousarray(out, dtype=np.float32)


_OUTER_RING_DIST_M = (1.2, 3.0, 6.0, 10.0, 15.0, 22.0, 31.0, 43.0, 60.0, 85.0, 125.0, 190.0, 290.0)
_OUTER_RING_DIST_SEA_M = (480.0, 850.0, 1500.0)
_OUTER_PERIM_STRIDE = 4


def _perimeter_rc(ny: int, nx: int) -> np.ndarray:
    """Closed (row, col) walk around a vertex grid: top, right, bottom, left."""
    return np.array(
        [(0, i) for i in range(nx - 1)]
        + [(j, nx - 1) for j in range(ny - 1)]
        + [(ny - 1, i) for i in range(nx - 1, 0, -1)]
        + [(j, 0) for j in range(ny - 1, 0, -1)],
        dtype=np.int64,
    )


def _outer_kept_rays(ny: int, nx: int) -> np.ndarray:
    """Perimeter-walk indices that continue outward: every `_OUTER_PERIM_STRIDE`-th vertex per side, always the corners."""
    starts = np.cumsum([0, nx - 1, ny - 1, nx - 1])
    return np.concatenate([s + np.arange(0, n, _OUTER_PERIM_STRIDE) for s, n in zip(starts, (nx - 1, ny - 1, nx - 1, ny - 1))])


def _extend_heightfield_c1(
    H: np.ndarray, extent_m: float, px: np.ndarray, pz: np.ndarray, *, ocean_y: float | None, grad_len_m: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extend a square heightfield beyond its perimeter with matching height AND slope; returns `(height, sea_weight)`.

    Transfinite Hermite interpolation: every perimeter sample b_i votes with weight ds / |p - b_i|^3 for its own tangent
    plane `y_i + exp(-r/grad_len) * grad H_i . (p - b_i)`. The kernel is singular on the perimeter, so value and normal
    slope are reproduced there (C1 join), and it is analytic everywhere outside, so the square's diagonals cannot crease.
    Far away it relaxes to the perimeter mean.
    """
    import torch

    ny, nx = H.shape
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rc = _perimeter_rc(ny, nx)
    dz, dx = extent_m / (ny - 1), extent_m / (nx - 1)
    gz, gx = np.gradient(H.astype(np.float64), dz, dx)

    def _t(a) -> "torch.Tensor":
        return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)

    r_i, c_i = rc[:, 0], rc[:, 1]
    bx, bz = _t(c_i * dx - 0.5 * extent_m), _t(r_i * dz - 0.5 * extent_m)
    by, bgx, bgz = _t(H[r_i, c_i]), _t(gx[r_i, c_i]), _t(gz[r_i, c_i])
    if ocean_y is None:
        b_sea = torch.zeros_like(by)
    else:
        s = ((float(ocean_y) + 0.5 - by) / 0.8).clamp(0.0, 1.0)
        b_sea = s * s * (3.0 - 2.0 * s)
    qx, qz = _t(px).reshape(-1), _t(pz).reshape(-1)
    out_h, out_s = [], []
    for q0 in range(0, len(qx), 2048):
        ddx = qx[q0 : q0 + 2048, None] - bx[None]
        ddz = qz[q0 : q0 + 2048, None] - bz[None]
        r = torch.sqrt(ddx * ddx + ddz * ddz).clamp_min(1e-6)
        w = r.pow(-3.0)
        w = w / w.sum(dim=1, keepdim=True)
        plane = by[None] + torch.exp(-r / grad_len_m) * (bgx[None] * ddx + bgz[None] * ddz)
        out_h.append((w * plane).sum(dim=1))
        out_s.append((w * b_sea[None]).sum(dim=1))
    return torch.cat(out_h).cpu().numpy().reshape(np.shape(px)), torch.cat(out_s).cpu().numpy().reshape(np.shape(px))


def simulate_outer_watershed_terrain(
    H_core: np.ndarray,
    extent_m: float,
    *,
    outer_scale: float = 5.5,
    outer_grid: int = 96,
    tile_m: float = 6.5,
    ocean_y: float | None = None,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Outer watershed ring stitched vertex-for-vertex to the `H_core` perimeter; returns `(pos, uv, idx, col)`.

    Height = C1 extension of the core (`_extend_heightfield_c1`) + an independent tectonic crust that fades in with zero
    value and zero slope at the join. Seaward sectors are lowered smoothly to -18 m by a continuous sea weight.
    Vertex layout: ring 0 = the full perimeter walk (`_perimeter_rc`), then one ring per distance on the
    `_outer_kept_rays` (see `sample_outer_watershed_height`).
    """
    H_c = np.asarray(H_core, dtype=np.float32)
    ny, nx = H_c.shape
    outer_ext = extent_m * float(outer_scale)
    core_relief = float(H_c.max() - H_c.min())
    if core_relief < 1.0:
        H_out_raw = np.zeros((outer_grid, outer_grid), dtype=np.float32)
    else:
        H_out_raw, _ = generate_tectonic_crust_gpu(outer_grid, outer_grid, outer_ext, beta=2.2, relief_m=max(6.0, core_relief * 0.85), seed=seed + 503)
        H_out_raw = H_out_raw - float(np.median(H_out_raw))
    H_out = upsample_corner_aligned(H_out_raw, outer_grid * 6, outer_grid * 6, cubic=True)

    half = 0.5 * extent_m
    rc = _perimeter_rc(ny, nx)
    M = len(rc)
    bx = -half + rc[:, 1] * (extent_m / (nx - 1))
    bz = -half + rc[:, 0] * (extent_m / (ny - 1))
    keep = _outer_kept_rays(ny, nx)
    Mo = len(keep)
    rings = np.asarray(_OUTER_RING_DIST_M + (_OUTER_RING_DIST_SEA_M if ocean_y is not None else ()), dtype=np.float64)
    rl = np.hypot(bx[keep], bz[keep])
    px = bx[keep][None] * (1.0 + rings[:, None] / rl[None])
    pz = bz[keep][None] * (1.0 + rings[:, None] / rl[None])

    def _fade(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Euclidean distance to the core square (not ray length, which jumps in slope across the diagonals)
    d = np.hypot(np.maximum(np.abs(px) - half, 0.0), np.maximum(np.abs(pz) - half, 0.0))
    h_ext, sea = _extend_heightfield_c1(H_c, extent_m, px, pz, ocean_y=ocean_y)
    n_o = H_out.shape[0]
    uo = np.clip((px / outer_ext + 0.5) * (n_o - 1), 0.0, n_o - 1.001)
    vo = np.clip((pz / outer_ext + 0.5) * (n_o - 1), 0.0, n_o - 1.001)
    iu, iv = uo.astype(np.int64), vo.astype(np.int64)
    fu, fv = uo - iu, vo - iv
    tect = (1 - fv) * ((1 - fu) * H_out[iv, iu] + fu * H_out[iv, iu + 1]) + fv * ((1 - fu) * H_out[iv + 1, iu] + fu * H_out[iv + 1, iu + 1])
    tect = tect * _fade(d / 48.0) * (0.78 + 0.48 * _fade(d / 210.0)) * (1.0 - _fade((d - 290.0) / 300.0))
    y_o = h_ext + tect * (1.0 - sea) - sea * 18.0 * _fade(d / 220.0)

    n_r = len(rings)
    P = np.empty((M + n_r * Mo, 3), np.float32)
    P[:M] = np.stack([bx, H_c[rc[:, 0], rc[:, 1]], bz], axis=-1)
    P[M:] = np.stack([px, y_o, pz], axis=-1).reshape(-1, 3)
    U = (P[:, [0, 2]] / max(float(tile_m), 0.1)).astype(np.float32)
    sh = 0.94 - 0.14 * np.concatenate([np.zeros(M), _fade(d / 290.0).reshape(-1)])
    C = np.stack([sh, sh, sh, np.ones_like(sh)], axis=-1).astype(np.float32)

    # Ring 0 -> ring 1: fan each group of perimeter edges onto its kept ray, then one triangle to the next kept ray
    k = np.arange(M)
    j = np.searchsorted(keep, k, side="right") - 1
    fan = np.stack([k, (k + 1) % M, M + j], axis=-1)
    jo = np.arange(Mo)
    k_next = keep[(jo + 1) % Mo]
    bridge = np.stack([k_next, M + (jo + 1) % Mo, M + jo], axis=-1)
    tris = [fan, bridge]
    for r_k in range(n_r - 1):
        b0, b1 = M + r_k * Mo, M + (r_k + 1) * Mo
        jn = (jo + 1) % Mo
        tris += [np.stack([b0 + jo, b0 + jn, b1 + jo], axis=-1), np.stack([b0 + jn, b1 + jn, b1 + jo], axis=-1)]
    return P, U, np.concatenate(tris).astype(np.uint32).reshape(-1), C


def sample_outer_watershed_height(P: np.ndarray, grid_shape: tuple[int, int], extent_m: float, x: float, z: float) -> float:
    """Height of the `simulate_outer_watershed_terrain` mesh at `(x, z)` outside the core square."""
    ny, nx = grid_shape
    M = 2 * (nx - 1) + 2 * (ny - 1)
    keep = _outer_kept_rays(ny, nx)
    Mo = len(keep)
    half = 0.5 * extent_m
    c = half / max(abs(x), abs(z), 1e-9)
    bx, bz = x * c, z * c
    dist = max(0.0, math.hypot(x, z) - math.hypot(bx, bz))
    u, v = (bx / extent_m + 0.5) * (nx - 1), (bz / extent_m + 0.5) * (ny - 1)
    if abs(z) >= abs(x):
        k = u if z < 0.0 else (nx - 1) + (ny - 1) + (nx - 1 - u)
    else:
        k = (nx - 1) + v if x > 0.0 else 2 * (nx - 1) + (ny - 1) + (ny - 1 - v)
    k = k % M
    k0 = int(k)
    y0 = float(P[k0, 1]) * (1.0 - (k - k0)) + float(P[(k0 + 1) % M, 1]) * (k - k0)
    j0 = int(np.searchsorted(keep, k0, side="right")) - 1
    k_end = int(keep[j0 + 1]) if j0 + 1 < Mo else M
    tj = (k - int(keep[j0])) / (k_end - int(keep[j0]))
    ring_y = P[M:, 1].reshape(-1, Mo)
    prof = ring_y[:, j0] * (1.0 - tj) + ring_y[:, (j0 + 1) % Mo] * tj
    rings = (_OUTER_RING_DIST_M + _OUTER_RING_DIST_SEA_M)[: len(prof)]
    return float(np.interp(dist, (0.0,) + rings, np.concatenate([[y0], prof])))
