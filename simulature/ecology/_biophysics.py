"""Unified First-Principles GPU Ecology Biophysics Solvers (CUDA).

Consolidates the genuine 3D physics solvers across Simulature into ONE clean module:
  1. Coupled Heimsath bedrock-weathering & Roering nonlinear slope-creep Regolith PDE
  2. 3D voxel Beer-Lambert canopy irradiance & phototropic light-gap gradient solver
  3. Rothermel/cellular fuel-moisture-wind wildfire propagation PDE
  4. Hydrotropic subsurface roots (`+grad(W) + 0.7*grad(N)`) + 3D Kirchhoff/Poiseuille
     adaptive Physarum mycelium network solver (used by both `biome_engine` and `forest_ecology`)
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def solve_regolith_creep_pde_gpu(
    height_m: np.ndarray,
    sediment_m: np.ndarray,
    dx: float,
    annual_precip_mm: float,
    *,
    steps: int = 40,
    s_crit_deg: float = 38.0,
    bedrock_p0_scale: float = 1.0,
    soil_cap_m: float = 2.2,
    hard_zero_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Evolve regolith soil depth via Heimsath weathering production minus Roering nonlinear creep divergence.

    d(h_s)/dt = P_0(precip) * exp(-h_s / 0.55) - div( -K * grad(H) / (1 - min(0.92, (|grad(H)| / S_c)^2)) )
    Note: Steep cliffs (slope > 38 deg) experience accelerating downslope stripping -> bare bedrock (~0 m),
    while concave benches and valley floors accumulate deep colluvial & alluvial soil.
    """
    H = torch.as_tensor(np.ascontiguousarray(height_m, dtype=np.float32), device=DEVICE)
    sed = torch.as_tensor(np.ascontiguousarray(sediment_m, dtype=np.float32), device=DEVICE)
    ny, nx = H.shape
    dx_f = max(float(dx), 0.1)

    precip_w = float(np.clip(annual_precip_mm / 1000.0, 0.16, 2.2))
    p0 = 0.022 * precip_w * float(bedrock_p0_scale)
    s_crit = math.tan(math.radians(s_crit_deg))
    k_creep = 0.018 * (0.45 + 0.55 * precip_w)

    # Match `np.gradient` (central interior + 1-sided border differences) so cliff stripping aligns 1:1 with `slope_deg`
    dh_dx = torch.empty_like(H)
    dh_dx[:, 1:-1] = (H[:, 2:] - H[:, :-2]) / (2.0 * dx_f)
    dh_dx[:, 0] = (H[:, 1] - H[:, 0]) / dx_f
    dh_dx[:, -1] = (H[:, -1] - H[:, -2]) / dx_f
    dh_dz = torch.empty_like(H)
    dh_dz[1:-1, :] = (H[2:, :] - H[:-2, :]) / (2.0 * dx_f)
    dh_dz[0, :] = (H[1, :] - H[0, :]) / dx_f
    dh_dz[-1, :] = (H[-1, :] - H[-2, :]) / dx_f
    slope2 = dh_dx * dh_dx + dh_dz * dh_dz
    slope = torch.sqrt(slope2 + 1e-8)

    # Roering nonlinear hillslope transport diffusivity coefficient
    denom = (1.0 - torch.clamp(slope2 / (s_crit * s_crit), 0.0, 0.90)).clamp_min(0.10)
    qx = -k_creep * dh_dx / denom
    qz = -k_creep * dh_dz / denom
    qxp = F.pad(qx[None, None], (1, 1, 0, 0), mode="replicate")[0, 0]
    qzp = F.pad(qz[None, None], (0, 0, 1, 1), mode="replicate")[0, 0]
    # Note: creep flux divergence -div(q) removes soil from convex crests and deposits in concavities
    div_q = (qxp[:, 2:] - qxp[:, :-2]) / (2.0 * dx_f) + (qzp[2:, :] - qzp[:-2, :]) / (2.0 * dx_f)
    # Physical steep-cliff stripping rate (bedrock exposed where downslope transport > local production!)
    strip_rate = 0.024 * torch.sigmoid((torch.atan(slope) * (180.0 / math.pi) - 29.0) * 0.42)

    sed_q = max(float(torch.quantile(sed.reshape(-1)[:: max(1, sed.numel() // 4096)], 0.95).item()), 1e-4)
    sed_src = (sed / sed_q).clamp(0.0, 1.5) * 0.012

    h_s = torch.full((ny, nx), 0.25 * precip_w * float(bedrock_p0_scale), device=DEVICE, dtype=torch.float32)
    dt = 0.85
    for _ in range(steps):
        prod = p0 * torch.exp(-h_s / 0.55)
        # Soil transport scales with available soil mantle (cannot strip below 0!)
        mob = (h_s / 0.14).clamp(0.0, 1.0)
        dh = prod + sed_src - div_q * mob * 0.55 - strip_rate * (0.45 + 0.55 * mob)
        h_s = (h_s + dt * dh).clamp(0.0, soil_cap_m)
        # Gentle lateral soil creep diffusion proportional to mantle depth
        h_p = F.pad(h_s[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        lap = 0.25 * (h_p[1:-1, 2:] + h_p[1:-1, :-2] + h_p[2:, 1:-1] + h_p[:-2, 1:-1]) - h_s
        h_s = (h_s + 0.08 * lap * (1.0 - (slope > s_crit * 0.85).float())).clamp(0.0, soil_cap_m)

    # Hard zero regolith on true cliff rock faces above repose threshold (> 38 deg)
    cliff_deg = torch.atan(slope) * (180.0 / math.pi)
    h_s = h_s * (1.0 - torch.sigmoid((cliff_deg - 36.5) * 0.65))
    h_s = torch.where(cliff_deg > 40.0, torch.minimum(h_s, torch.full_like(h_s, 0.03)), h_s)

    if hard_zero_mask is not None:
        mz = torch.as_tensor(hard_zero_mask, device=DEVICE, dtype=torch.bool)
        h_s = torch.where(mz, torch.zeros_like(h_s), h_s)
    return h_s.detach().cpu().numpy().astype(np.float32)


def solve_3d_voxel_irradiance_gpu(
    alive_rows: Sequence[Sequence[float]],
    canopy_pool: Sequence[object],
    extent_m: float,
    sun_dir_yup: tuple[float, float, float],
    *,
    lx: int = 64,
    lz: int = 64,
    ly: int = 24,
    z_max_m: float = 34.0,
    ext_k: float = 0.42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """3D volumetric Beer-Lambert canopy irradiance solver on GPU (migrated from `tree_biomech.py`).

    Deposits living tree crowns into a `(ly, lz, lx)` leaf-area-density voxel grid (Y=height!),
    integrates zenith + oblique `sun_dir_yup` optical depths, and returns:
      `(irrad_3d [ly, lz, lx], par_ground_2d [lz, lx], lai_2d [lz, lx])`
    """
    half = 0.5 * extent_m
    lad = torch.zeros((ly, lz, lx), device=DEVICE, dtype=torch.float32)
    cell_xz = extent_m / float(max(lx - 1, 1))
    cell_y = z_max_m / float(max(ly - 1, 1))

    if alive_rows:
        y_idx_g = torch.arange(ly, device=DEVICE, dtype=torch.float32) * cell_y
        for row in alive_rows:
            px, pz, sp_i, ph = float(row[0]), float(row[1]), int(row[2]), float(row[3])
            tr = canopy_pool[sp_i]
            cx = (px + half) / extent_m * (lx - 1)
            cz = (pz + half) / extent_m * (lz - 1)
            cr_m = float(tr.crown_r_ratio) * ph + 0.45
            r_vx = max(1.0, cr_m / cell_xz)
            y_bot = ph * 0.28
            y_top = ph
            ix0, ix1 = max(0, int(cx - r_vx)), min(lx, int(cx + r_vx) + 2)
            iz0, iz1 = max(0, int(cz - r_vx)), min(lz, int(cz + r_vx) + 2)
            iy0 = max(0, int(y_bot / cell_y))
            iy1 = min(ly, int(y_top / cell_y) + 2)
            if ix1 <= ix0 or iz1 <= iz0 or iy1 <= iy0:
                continue
            dx2 = ((torch.arange(ix0, ix1, device=DEVICE, dtype=torch.float32) - cx) / r_vx) ** 2
            dz2 = ((torch.arange(iz0, iz1, device=DEVICE, dtype=torch.float32) - cz) / r_vx) ** 2
            r2 = dz2[:, None] + dx2[None, :]
            mask2d = (1.0 - r2).clamp_min(0.0)
            # Crown leaf density concentrates in upper-mid canopy (sin profile along height)
            yv = y_idx_g[iy0:iy1]
            yf = ((yv - y_bot) / max(y_top - y_bot, 0.5)).clamp(0.0, 1.0)
            v_prof = torch.sin(yf * math.pi).clamp_min(0.0).pow(0.55)
            # Normalize vertical integral so summed LAD matches species peak LAI
            v_norm = v_prof / (v_prof.sum().clamp_min(1e-4))
            dens = float(tr.lai_peak) * (0.45 + 0.55 * min(1.2, ph / 10.0)) * mask2d[None] * v_norm[:, None, None]
            lad[iy0:iy1, iz0:iz1, ix0:ix1] += dens

    # Zenith optical depth (integrated top-down along -Y)
    tau_zen = torch.cumsum(lad.flip(0), dim=0).flip(0) * ext_k

    # Oblique ray-shifted solar optical depth along `sun_dir_yup`
    sx, sy, sz = sun_dir_yup
    sy_c = max(0.22, float(sy))
    step_x = (float(sx) / sy_c) * (cell_y / cell_xz)
    step_z = (float(sz) / sy_c) * (cell_y / cell_xz)

    tau_sun = torch.zeros_like(tau_zen)
    acc = torch.zeros((lz, lx), device=DEVICE, dtype=torch.float32)
    gx_base = torch.arange(lx, device=DEVICE, dtype=torch.float32)[None, :].expand(lz, lx)
    gz_base = torch.arange(lz, device=DEVICE, dtype=torch.float32)[:, None].expand(lz, lx)
    for ky in range(ly - 1, -1, -1):
        # Sample previous accumulated optical depth upwind toward the sun
        src_x = ((gx_base + step_x).clamp(0.0, float(lx - 1)) / max(float(lx - 1), 1.0)) * 2.0 - 1.0
        src_z = ((gz_base + step_z).clamp(0.0, float(lz - 1)) / max(float(lz - 1), 1.0)) * 2.0 - 1.0
        grid = torch.stack([src_x, src_z], dim=-1)[None]
        acc_s = F.grid_sample(acc[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
        acc = acc_s + lad[ky] * ext_k
        tau_sun[ky] = acc

    irrad_3d = (0.48 * torch.exp(-tau_zen) + 0.52 * torch.exp(-tau_sun)).clamp(0.03, 1.0)
    lai_2d = lad.sum(dim=0)
    return irrad_3d, irrad_3d[0], lai_2d


def solve_rothermel_wildfire_gpu(
    height_m: np.ndarray,
    dx: float,
    moist_eff: np.ndarray,
    fuel_load: np.ndarray,
    wind_x: np.ndarray,
    wind_z: np.ndarray,
    water_mask: np.ndarray,
    soil_depth_m: np.ndarray,
    *,
    steps: int = 58,
    seed: int = 2027,
) -> np.ndarray:
    """GPU Rothermel-inspired cellular fuel-moisture-wind wildfire propagation PDE.

    Ignites at the driest exposed vegetated cell and propagates outward across connected fuel beds:
      R(dir) = R_0 * fuel * moisture_damp * (1 + phi_wind(dot(dir, wind)) + phi_slope(max(0, slope_up)))
    Strictly blocked by open water (`water_mask > 0.30`) and bare rock (`soil_depth < 0.05`).
    """
    H = torch.as_tensor(np.ascontiguousarray(height_m, np.float32), device=DEVICE)
    M = torch.as_tensor(np.ascontiguousarray(moist_eff, np.float32), device=DEVICE)
    Fu = torch.as_tensor(np.ascontiguousarray(fuel_load, np.float32), device=DEVICE)
    wx = torch.as_tensor(np.ascontiguousarray(wind_x, np.float32), device=DEVICE)
    wz = torch.as_tensor(np.ascontiguousarray(wind_z, np.float32), device=DEVICE)
    wm = torch.as_tensor(np.ascontiguousarray(water_mask, np.float32), device=DEVICE)
    sd = torch.as_tensor(np.ascontiguousarray(soil_depth_m, np.float32), device=DEVICE)
    ny, nx = H.shape
    dx_f = max(float(dx), 0.1)

    burnable = (wm <= 0.30) & (sd >= 0.05) & (Fu > 0.05)
    # Moisture damping (dead fine fuel moisture of extinction ~ 0.62)
    moist_damp = torch.clamp(1.0 - (M / 0.68).pow(1.6), 0.0, 1.0)
    # Pick ignition at the driest exposed burnable cell away from borders
    score = moist_damp * (0.4 + 0.6 * Fu) * burnable.float()
    border = torch.zeros_like(score)
    border[8 : ny - 8, 8 : nx - 8] = 1.0
    score_int = score * border
    if float(score_int.max().item()) < 0.05:
        return np.zeros((ny, nx), dtype=np.float32)

    # Start ignition near top-10% driest fuel patch (seeded deterministically)
    flat_s = score_int.reshape(-1)
    k_top = min(64, int((flat_s > 0.05).sum().item()))
    top_idx = torch.topk(flat_s, k=max(1, k_top)).indices
    rng = np.random.default_rng(seed + 881)
    ign_i = int(top_idx[int(rng.integers(0, len(top_idx)))].item())
    iy0, ix0 = divmod(ign_i, nx)

    burn = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    burn[max(0, iy0 - 2) : min(ny, iy0 + 3), max(0, ix0 - 2) : min(nx, ix0 + 3)] = 0.85
    intensity = burn.clone()

    # 8 neighbor offsets (dy, dx, unit_dist)
    offs = (
        (0, -1, 1.0), (0, 1, 1.0), (-1, 0, 1.0), (1, 0, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
    )
    burnable_f = burnable.float()
    base_r = 0.34
    for _ in range(steps):
        bp = F.pad(burn[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        in_heat = torch.zeros_like(burn)
        for dy, dx_o, dist_n in offs:
            nb_b = bp[1 + dy : 1 + dy + ny, 1 + dx_o : 1 + dx_o + nx]
            nb_h = hp[1 + dy : 1 + dy + ny, 1 + dx_o : 1 + dx_o + nx]
            # Direction FROM burning neighbor TO current cell is (-dx_o, -dy)
            ux, uz = -float(dx_o) / dist_n, -float(dy) / dist_n
            w_proj = ((wx * ux + wz * uz) / 8.0).clamp(-0.65, 2.2)
            phi_wind = torch.clamp(w_proj, min=0.0) * 1.15
            # Uphill spread preheats unburned fuel ahead of the flame front
            slope_up = ((H - nb_h) / (dist_n * dx_f)).clamp(0.0, 1.5)
            phi_slope = 2.4 * slope_up * slope_up
            spread = (nb_b / dist_n) * (1.0 + phi_wind + phi_slope)
            in_heat = torch.maximum(in_heat, spread)

        growth = base_r * (0.35 + 0.65 * Fu) * moist_damp * in_heat * burnable_f
        burn = (burn + growth).clamp(0.0, 1.0) * burnable_f
        intensity = torch.maximum(intensity, burn * (0.45 + 0.55 * Fu) * (0.35 + 0.65 * moist_damp))

    return (intensity * burnable_f).detach().cpu().numpy().astype(np.float32)


def solve_3d_kirchhoff_mycelium_gpu(
    nodes_xyz: np.ndarray,
    c_src_np: np.ndarray,
    np_src_np: np.ndarray,
    node_guild_np: np.ndarray,
    extent_m: float,
    grid_xz: int,
    *,
    iters: int = 52,
    k_nn: int = 9,
    max_edge_m: float = 11.0,
    max_cords: int = 2400,
) -> dict[str, np.ndarray]:
    """Unified CUDA 3D Kirchhoff/Poiseuille Adaptive Physarum Mycelium Solver (migrated from `mycelium.py`).

    Solves coupled Carbon (sunlit trees -> fungi -> shaded saplings) and N/P (logs/soil -> fungi -> hosts)
    nodal potentials with Tero-Kobayashi conductance reinforcement `dD/dt = f(|Q|) - gamma * D`.
    """
    N_nodes = len(nodes_xyz)
    if N_nodes < 6:
        z2 = np.zeros((grid_xz, grid_xz), dtype=np.float32)
        return {
            "cords_p0": np.zeros((0, 3), np.float32),
            "cords_p1": np.zeros((0, 3), np.float32),
            "cords_rad": np.zeros((0,), np.float32),
            "cords_flux_c": np.zeros((0,), np.float32),
            "cords_flux_np": np.zeros((0,), np.float32),
            "cords_guild": np.zeros((0,), np.int8),
            "M_ecto_2d": z2,
            "M_sapro_2d": z2,
        }

    P_np = np.asarray(nodes_xyz, dtype=np.float32)
    P_t = torch.from_numpy(P_np).to(DEVICE)
    c_src = torch.as_tensor(c_src_np, device=DEVICE, dtype=torch.float32)
    np_src = torch.as_tensor(np_src_np, device=DEVICE, dtype=torch.float32)
    c_src = c_src - c_src.mean()
    np_src = np_src - np_src.mean()

    # Anisotropic metric favors horizontal spreading through shallow organic humus layers
    P_met = P_t.clone()
    P_met[:, 1] *= 2.4  # Y-up vertical axis weighted 2.4x
    dmat = torch.cdist(P_met, P_met)
    dmat.fill_diagonal_(1e9)
    kk = min(k_nn, N_nodes - 1)
    vals, idxs = torch.topk(dmat, k=kk, dim=1, largest=False)

    u_all = torch.arange(N_nodes, device=DEVICE)[:, None].expand(-1, kk).reshape(-1)
    v_all = idxs.reshape(-1)
    l_all = vals.reshape(-1)
    keep_e = (u_all < v_all) & (l_all < max_edge_m)
    eu, ev = u_all[keep_e], v_all[keep_e]
    if eu.numel() == 0:
        z2 = np.zeros((grid_xz, grid_xz), dtype=np.float32)
        return {
            "cords_p0": np.zeros((0, 3), np.float32),
            "cords_p1": np.zeros((0, 3), np.float32),
            "cords_rad": np.zeros((0,), np.float32),
            "cords_flux_c": np.zeros((0,), np.float32),
            "cords_flux_np": np.zeros((0,), np.float32),
            "cords_guild": np.zeros((0,), np.int8),
            "M_ecto_2d": z2,
            "M_sapro_2d": z2,
        }

    el = torch.norm(P_t[eu] - P_t[ev], dim=-1).clamp_min(0.18)
    E = eu.shape[0]
    D = torch.full((E,), 0.45, device=DEVICE, dtype=torch.float32)
    phi_c = torch.zeros(N_nodes, device=DEVICE, dtype=torch.float32)
    phi_n = torch.zeros(N_nodes, device=DEVICE, dtype=torch.float32)

    for _ in range(iters):
        cond = D / el
        deg = torch.zeros(N_nodes, device=DEVICE, dtype=torch.float32)
        deg.index_add_(0, eu, cond)
        deg.index_add_(0, ev, cond)
        deg = deg.clamp_min(1e-4)

        for _ in range(6):
            num_c = c_src.clone()
            num_c.index_add_(0, eu, cond * phi_c[ev])
            num_c.index_add_(0, ev, cond * phi_c[eu])
            phi_c = 0.35 * phi_c + 0.65 * (num_c / deg)
            phi_c = phi_c - phi_c.mean()

            num_n = np_src.clone()
            num_n.index_add_(0, eu, cond * phi_n[ev])
            num_n.index_add_(0, ev, cond * phi_n[eu])
            phi_n = 0.35 * phi_n + 0.65 * (num_n / deg)
            phi_n = phi_n - phi_n.mean()

        q_c = (cond * (phi_c[eu] - phi_c[ev])).abs()
        q_n = (cond * (phi_n[eu] - phi_n[ev])).abs()
        q_tot = (q_c * 1.15 + q_n * 0.95) * 9.5
        reinf = (q_tot ** 1.32) / (0.35 + (q_tot ** 1.32))
        D = (D + 0.18 * (reinf - 0.56 * D)).clamp(0.002, 3.2)

    cond = D / el
    q_c_np = (cond * (phi_c[eu] - phi_c[ev])).abs().detach().cpu().numpy()
    q_n_np = (cond * (phi_n[eu] - phi_n[ev])).abs().detach().cpu().numpy()
    D_np = D.detach().cpu().numpy()
    eu_np = eu.detach().cpu().numpy()
    ev_np = ev.detach().cpu().numpy()

    score = D_np * (0.4 + 2.5 * (q_c_np + q_n_np))
    thr = float(np.percentile(score, max(10.0, 100.0 * (1.0 - float(max_cords) / max(1, E)))))
    live = score >= thr
    eu_l, ev_l = eu_np[live], ev_np[live]
    D_l, qc_l, qn_l = D_np[live], q_c_np[live], q_n_np[live]

    cords_p0 = P_np[eu_l]
    cords_p1 = P_np[ev_l]
    d_max = max(float(D_l.max()) if len(D_l) else 1.0, 1e-5)
    cords_rad = np.clip(0.014 + 0.032 * (D_l / d_max) ** 0.72, 0.014, 0.052).astype(np.float32)
    cords_guild = np.zeros(len(eu_l), dtype=np.int8)
    for k in range(len(eu_l)):
        ga, gb = int(node_guild_np[eu_l[k]]), int(node_guild_np[ev_l[k]])
        if ga == 3 or gb == 3:
            cords_guild[k] = 2
        elif ga == 1 or gb == 1 or qn_l[k] > qc_l[k] * 1.45:
            cords_guild[k] = 1
        else:
            cords_guild[k] = 0

    half = 0.5 * extent_m
    M_ecto = torch.zeros((grid_xz, grid_xz), device=DEVICE, dtype=torch.float32)
    M_sapro = torch.zeros((grid_xz, grid_xz), device=DEVICE, dtype=torch.float32)
    if len(cords_p0) > 0:
        mids = 0.5 * (cords_p0 + cords_p1)
        ix = np.clip(((mids[:, 0] + half) / extent_m * (grid_xz - 1)).astype(np.int64), 0, grid_xz - 1)
        iz = np.clip(((mids[:, 2] + half) / extent_m * (grid_xz - 1)).astype(np.int64), 0, grid_xz - 1)
        w_val = (D_l * (0.4 + (qc_l + qn_l) * 4.0)).astype(np.float32)
        for m_k, target_g in ((0, M_ecto), (2, M_ecto), (1, M_sapro)):
            sel = cords_guild == m_k
            if np.any(sel):
                flat_i = torch.from_numpy((iz[sel] * grid_xz + ix[sel])).to(DEVICE)
                target_g.view(-1).index_add_(0, flat_i, torch.from_numpy(w_val[sel]).to(DEVICE))

    k3 = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=DEVICE).view(1, 1, 3, 3) / 16.0
    for _ in range(4):
        M_ecto = F.conv2d(F.pad(M_ecto[None, None], (1, 1, 1, 1), mode="replicate"), k3)[0, 0]
        M_sapro = F.conv2d(F.pad(M_sapro[None, None], (1, 1, 1, 1), mode="replicate"), k3)[0, 0]

    def _norm_q96(t: torch.Tensor) -> np.ndarray:
        pos = t[t > 1e-6]
        if pos.numel() > 0:
            q = float(torch.quantile(pos, 0.96).item())
            t = (t / max(q, 1e-5)).clamp(0.0, 1.0)
        return t.detach().cpu().numpy().astype(np.float32)

    return {
        "cords_p0": cords_p0,
        "cords_p1": cords_p1,
        "cords_rad": cords_rad,
        "cords_flux_c": qc_l.astype(np.float32),
        "cords_flux_np": qn_l.astype(np.float32),
        "cords_guild": cords_guild,
        "M_ecto_2d": _norm_q96(M_ecto),
        "M_sapro_2d": _norm_q96(M_sapro),
    }


def generate_hydrotropic_roots_and_solve_mycelium(
    individuals: Sequence[object],
    height_m: np.ndarray,
    soil_W: np.ndarray,
    soil_N: np.ndarray,
    water_mask: np.ndarray,
    extent_m: float,
    seed: int = 2027,
) -> dict[str, np.ndarray]:
    """Generate 3D hydrotropic lateral feeder roots (`+grad(W) + 0.7*grad(N)`) + solve 3D Kirchhoff mycelium."""
    rng = np.random.default_rng(seed + 419)
    ny, nx = height_m.shape
    half = 0.5 * extent_m

    def _samp(arr: np.ndarray, x: float, z: float) -> float:
        ix = int(np.clip((x + half) / extent_m * (nx - 1), 0, nx - 1))
        iz = int(np.clip((z + half) / extent_m * (ny - 1), 0, ny - 1))
        return float(arr[iz, ix])

    def _grad_wn(x: float, z: float) -> tuple[float, float]:
        ix = int(np.clip((x + half) / extent_m * (nx - 1), 1, nx - 2))
        iz = int(np.clip((z + half) / extent_m * (ny - 1), 1, ny - 2))
        gx = float((soil_W[iz, ix + 1] - soil_W[iz, ix - 1]) + 0.7 * (soil_N[iz, ix + 1] - soil_N[iz, ix - 1]))
        gz = float((soil_W[iz + 1, ix] - soil_W[iz - 1, ix]) + 0.7 * (soil_N[iz + 1, ix] - soil_N[iz - 1, ix]))
        return gx, gz

    nodes_xyz: list[list[float]] = []
    c_src: list[float] = []
    np_src: list[float] = []
    guild: list[int] = []

    for ind in individuals:
        if not getattr(ind, "is_canopy", False):
            continue
        tx, tz = float(ind.x), float(ind.z)
        h_m = float(ind.height_m)
        alive = bool(ind.alive)
        if not alive:
            # Saprotrophic deadwood hub nodes along fallen nurse logs / standing snags
            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            for frac in (-0.35, 0.0, 0.35):
                px = float(np.clip(tx + math.cos(yaw) * min(5.0, h_m * 0.4) * frac, -half * 0.94, half * 0.94))
                pz = float(np.clip(tz + math.sin(yaw) * min(5.0, h_m * 0.4) * frac, -half * 0.94, half * 0.94))
                py = _samp(height_m, px, pz) - float(rng.uniform(0.14, 0.36))
                nodes_xyz.append([px, py, pz])
                c_src.append(0.0)
                np_src.append(1.25)
                guild.append(1)
            continue

        # Living tree: 5 hydrotropic lateral feeder roots steering toward +grad(W) + 0.7*grad(N)
        c_net = (float(ind.light_received) - 0.32) * (0.45 + 0.55 * min(1.0, h_m / 18.0))
        stress = float(ind.moisture_stress)
        for ri in range(5):
            az = ri * (2.0 * math.pi / 5.0) + float(rng.uniform(-0.32, 0.32))
            dx_r, dz_r = math.cos(az), math.sin(az)
            r_len = float(rng.uniform(2.2, 5.8)) * (0.55 + 0.65 * min(1.0, h_m / 20.0))
            cx, cz = tx, tz
            depth = 0.22
            for _ in range(4):
                gx, gz = _grad_wn(cx, cz)
                gn = math.hypot(gx, gz)
                if gn > 1e-4:
                    dx_r += (gx / gn) * 0.42
                    dz_r += (gz / gn) * 0.42
                dx_r += float(rng.normal(0.0, 0.18))
                dz_r += float(rng.normal(0.0, 0.18))
                dl = max(math.hypot(dx_r, dz_r), 1e-5)
                dx_r /= dl; dz_r /= dl
                cx = float(np.clip(cx + dx_r * (r_len / 4.0), -half * 0.94, half * 0.94))
                cz = float(np.clip(cz + dz_r * (r_len / 4.0), -half * 0.94, half * 0.94))
                depth = min(1.75, depth + float(rng.uniform(0.08, 0.24)))
            py = _samp(height_m, cx, cz) - depth
            nodes_xyz.append([cx, py, cz])
            if stress > 0.55:
                c_src.append(max(-0.45, c_net * 0.4))
                np_src.append(-0.35)
                guild.append(3)
            else:
                c_src.append(float(np.clip(c_net * 1.4, -0.85, 1.35)))
                np_src.append(float(-0.45 * (0.5 + 0.5 * max(0.0, c_net))))
                guild.append(0)

    # Humus relay lattice nodes (concentrated in moist upper organic soil horizon)
    for _ in range(380):
        px = float(rng.uniform(-half * 0.92, half * 0.92))
        pz = float(rng.uniform(-half * 0.92, half * 0.92))
        if _samp(water_mask, px, pz) > 0.45 and rng.random() < 0.85:
            continue
        depth = min(1.75, float(rng.exponential(0.42) + 0.14))
        py = _samp(height_m, px, pz) - depth
        w_l = _samp(soil_W, px, pz)
        n_l = _samp(soil_N, px, pz)
        nodes_xyz.append([px, py, pz])
        c_src.append(-0.025)
        np_src.append(0.18 * n_l * min(1.0, w_l))
        guild.append(2)

    return solve_3d_kirchhoff_mycelium_gpu(
        np.asarray(nodes_xyz, dtype=np.float32),
        np.asarray(c_src, dtype=np.float32),
        np.asarray(np_src, dtype=np.float32),
        np.asarray(guild, dtype=np.int32),
        extent_m=extent_m,
        grid_xz=nx,
        iters=50,
    )
