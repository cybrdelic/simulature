"""Conservative GPU 2D Saint-Venant Shallow-Water, Sediment Transport, Coastal Surf & 3D Waterfall Solver.

Replaces purely static routed-flow water masks with momentum-conserving free-surface hydraulics:
  1. `solve_shallow_water_gpu`: Well-balanced hydrostatic-reconstruction (Audusse et al.) finite-volume
     Local Lax-Friedrichs (Rusanov) 2D Saint-Venant solver on CUDA/CPU with:
       - Strict positivity preservation (h >= 0) & exact lake-at-rest equilibrium
       - Adaptive CFL timestepping & semi-implicit Manning bed friction
       - Boulder/obstacle drag & flow deflection (generating wakes, bow waves & aeration)
       - Coupled Meyer-Peter-Müller bedload + Rouse suspended sediment + conservative Exner bed update
       - Froude aeration foam & capillary/splash wet-meniscus rock/shore margins
  2. `compute_surf_swash_fields`: Shoaling dispersive directional ocean waves (omega^2 = g*k*tanh(k*h)),
     Miche/McCowan breaking surf foam (H_b / h > 0.78), and Hunt wet-sand swash runup darkening.
  3. `build_waterfall_column_mesh`: Tributary cascades / free falls into a plunge pool: each filament is ballistic
     where the bed drops away and slides on the rock where it does not, plus the boil at the plunge point.
  4. `whitewater_coverage` / `synthesize_froth_alpha`: where running water entrains air, and the flow-aligned
     streak pattern in which that fraction of the surface is white.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

GRAVITY = 9.80665


@dataclass
class ShallowWaterResult:
    """Outputs from the conservative 2D Saint-Venant shallow-water & sediment transport solver."""

    depth_m: np.ndarray                  # (ny, nx) solved water depth h >= 0 [m]
    surface_y_m: np.ndarray              # (ny, nx) free-surface elevation b + h [m]
    vel_x: np.ndarray                    # (ny, nx) x-velocity u [m/s]
    vel_z: np.ndarray                    # (ny, nx) z-velocity v [m/s]
    speed_ms: np.ndarray                 # (ny, nx) flow speed |u| [m/s]
    froude: np.ndarray                   # (ny, nx) local Froude number |u| / sqrt(g*h)
    foam_aeration: np.ndarray            # (ny, nx) [0..1] whitewater / hydraulic jump / wake foam
    wake_aeration: np.ndarray            # (ny, nx) boulder-wake part of foam_aeration [0..1]
    wet_meniscus: np.ndarray             # (ny, nx) [0..1] capillary & splash rock/bank wetting margin
    bedload_flux: np.ndarray             # (ny, nx) Meyer-Peter-Müller volumetric bedload flux [m^2/s]
    suspended_conc: np.ndarray           # (ny, nx) dimensionless suspended sediment concentration
    bed_delta_m: np.ndarray              # (ny, nx) conservative Exner bed elevation change [m]
    mass_conservation_rel_err: float     # relative global water volume conservation error
    bed_conservation_rel_err: float      # relative global sediment mass conservation error
    momentum_norm: float                 # L2 norm of depth-integrated momentum (h*u, h*v)
    steps_run: int
    sim_time_s: float
    face_flux_east_m3s: float = 0.0
    face_flux_west_m3s: float = 0.0
    face_flux_north_m3s: float = 0.0
    face_flux_south_m3s: float = 0.0
    steady_window_max_rel_diff: float = 0.0
    steady_window_duration_s: float = 0.0
    volume_history: list[tuple[float, float, float]] = field(default_factory=list)


def _rasterize_boulder_drag(
    ny: int,
    nx: int,
    extent_m: float,
    boulders_xyzr: np.ndarray | list[tuple[float, float, float, float]] | None,
    device: torch.device,
) -> torch.Tensor:
    """Rasterize rock/boulder footprints onto the shallow-water grid as local aerodynamic/form drag."""
    drag = torch.zeros((ny, nx), dtype=torch.float32, device=device)
    if boulders_xyzr is None or len(boulders_xyzr) == 0:
        return drag
    arr = np.asarray(boulders_xyzr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return drag
    half = 0.5 * float(extent_m)
    xs = torch.linspace(-half, half, nx, device=device)
    zs = torch.linspace(-half, half, ny, device=device)
    Z, X = torch.meshgrid(zs, xs, indexing="ij")
    for row in arr:
        bx, _by, bz, br = float(row[0]), float(row[1]), float(row[2]), max(float(row[3]), 0.15)
        r2 = (X - bx).square() + (Z - bz).square()
        # Smooth super-Gaussian drag footprint peaking inside the boulder radius
        footprint = torch.exp(-(r2 / (br * br)).pow(2.0))
        drag = torch.maximum(drag, footprint)
    return drag


def solve_shallow_water_gpu(
    bed_m: np.ndarray,
    dx: float,
    *,
    init_depth_m: np.ndarray | None = None,
    inflow_rate_ms: np.ndarray | float = 0.0,
    steps: int = 80,
    cfl: float = 0.40,
    dt_max: float = 0.12,
    manning_n: float = 0.035,
    bc: str = "closed",
    boulders_xyzr: np.ndarray | list[tuple[float, float, float, float]] | None = None,
    extent_m: float | None = None,
    enable_sediment: bool = True,
    d50_m: float = 0.004,
    bed_mobility: float = 0.15,
    device: torch.device | str | None = None,
    use_float32: bool = False,
    steady_tol: float | None = None,
    steady_hold_s: float = 25.0,
) -> ShallowWaterResult:
    """Solve conservative 2D Saint-Venant shallow-water equations on GPU/CPU.

    Uses Audusse hydrostatic reconstruction + Rusanov (Local Lax-Friedrichs) finite-volume fluxes:
      - Preserves exact lake-at-rest equilibrium (eta = b + h = const => zero spurious velocity)
      - Strictly positivity-preserving (h >= 0) with conservative wetting/drying
      - Exact global volume accounting for both `bc="closed"` (reflective walls) and `bc="open"` (transmissive)
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dx_f = max(float(dx), 1e-3)
    b0_np = np.ascontiguousarray(bed_m, dtype=np.float32)
    ny, nx = b0_np.shape
    ext = float(extent_m) if extent_m is not None else dx_f * max(nx - 1, 1)

    work_dtype = torch.float32 if use_float32 else torch.float64
    with torch.no_grad():
        b = torch.as_tensor(b0_np, dtype=work_dtype, device=dev)
        b_init = b.clone()
        if init_depth_m is not None:
            h = torch.as_tensor(np.ascontiguousarray(init_depth_m, dtype=np.float32), dtype=work_dtype, device=dev).clamp_min(0.0)
        else:
            h = torch.zeros_like(b)
        hu = torch.zeros_like(b)
        hv = torch.zeros_like(b)

        if isinstance(inflow_rate_ms, (int, float)):
            rain = torch.full_like(b, float(inflow_rate_ms))
        else:
            rain = torch.as_tensor(np.ascontiguousarray(inflow_rate_ms, dtype=np.float32), dtype=work_dtype, device=dev).clamp_min(0.0)

        boulder_drag = _rasterize_boulder_drag(ny, nx, ext, boulders_xyzr, dev).to(work_dtype)

        init_vol = float(h.double().sum().item()) * (dx_f * dx_f)
        rain_vol_rate = float(rain.double().sum().item()) * (dx_f * dx_f)
        added_vol = 0.0
        outflow_vol_t = torch.zeros((), dtype=torch.float64, device=dev)
        sim_t = 0.0
        eps_h = 1e-5 if use_float32 else 1e-6
        dry_tol = 1e-4
        closed_bc = (bc.lower() == "closed")

        def _pad_bc(t_h: torch.Tensor, t_hu: torch.Tensor, t_hv: torch.Tensor, t_b: torch.Tensor):
            # Pad 1 ghost cell on all 4 sides: [ny+2, nx+2]
            pb = F.pad(t_b[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            ph = F.pad(t_h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            phu = F.pad(t_hu[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            phv = F.pad(t_hv[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            if closed_bc:
                # Reflective solid walls: normal momentum flips sign so normal wall flux == 0
                phu[:, 0] = -phu[:, 1]
                phu[:, -1] = -phu[:, -2]
                phv[0, :] = -phv[1, :]
                phv[-1, :] = -phv[-2, :]
            return ph, phu, phv, pb

        def _rusanov_flux_x(
            hL: torch.Tensor, huL: torch.Tensor, hvL: torch.Tensor, bL: torch.Tensor,
            hR: torch.Tensor, huR: torch.Tensor, hvR: torch.Tensor, bR: torch.Tensor,
        ):
            # Audusse hydrostatic reconstruction at cell interface i+1/2
            b_star = torch.maximum(bL, bR)
            hLs = (hL + bL - b_star).clamp_min(0.0)
            hRs = (hR + bR - b_star).clamp_min(0.0)

            # Desingularized velocities (Kurganov-Petrova)
            invL = torch.where(hL > dry_tol, hL / (hL * hL + eps_h * eps_h), torch.zeros_like(hL))
            invR = torch.where(hR > dry_tol, hR / (hR * hR + eps_h * eps_h), torch.zeros_like(hR))
            uL, vL = huL * invL, hvL * invL
            uR, vR = huR * invR, hvR * invR

            huLs, hvLs = hLs * uL, hLs * vL
            huRs, hvRs = hRs * uR, hRs * vR

            cL = torch.sqrt(GRAVITY * hLs)
            cR = torch.sqrt(GRAVITY * hRs)
            s_max = torch.maximum(uL.abs() + cL, uR.abs() + cR)

            # Physical fluxes F(U) = [hu, hu*u + 0.5*g*h^2, hu*v]
            f0L = huLs
            f1L = huLs * uL + 0.5 * GRAVITY * hLs * hLs
            f2L = huLs * vL

            f0R = huRs
            f1R = huRs * uR + 0.5 * GRAVITY * hRs * hRs
            f2R = huRs * vR

            F0 = 0.5 * (f0L + f0R) - 0.5 * s_max * (hRs - hLs)
            F1 = 0.5 * (f1L + f1R) - 0.5 * s_max * (huRs - huLs)
            F2 = 0.5 * (f2L + f2R) - 0.5 * s_max * (hvRs - hvLs)
            return F0, F1, F2, hLs, hRs

        def _rusanov_flux_z(
            hB: torch.Tensor, huB: torch.Tensor, hvB: torch.Tensor, bB: torch.Tensor,
            hT: torch.Tensor, huT: torch.Tensor, hvT: torch.Tensor, bT: torch.Tensor,
        ):
            b_star = torch.maximum(bB, bT)
            hBs = (hB + bB - b_star).clamp_min(0.0)
            hTs = (hT + bT - b_star).clamp_min(0.0)

            invB = torch.where(hB > dry_tol, hB / (hB * hB + eps_h * eps_h), torch.zeros_like(hB))
            invT = torch.where(hT > dry_tol, hT / (hT * hT + eps_h * eps_h), torch.zeros_like(hT))
            uB, vB = huB * invB, hvB * invB
            uT, vT = huT * invT, hvT * invT

            huBs, hvBs = hBs * uB, hBs * vB
            huTs, hvTs = hTs * uT, hTs * vT

            cB = torch.sqrt(GRAVITY * hBs)
            cT = torch.sqrt(GRAVITY * hTs)
            s_max = torch.maximum(vB.abs() + cB, vT.abs() + cT)

            g0B = hvBs
            g1B = hvBs * uB
            g2B = hvBs * vB + 0.5 * GRAVITY * hBs * hBs

            g0T = hvTs
            g1T = hvTs * uT
            g2T = hvTs * vT + 0.5 * GRAVITY * hTs * hTs

            G0 = 0.5 * (g0B + g0T) - 0.5 * s_max * (hTs - hBs)
            G1 = 0.5 * (g1B + g1T) - 0.5 * s_max * (huTs - huBs)
            G2 = 0.5 * (g2B + g2T) - 0.5 * s_max * (hvTs - hvBs)
            return G0, G1, G2, hBs, hTs

        n_steps = max(1, int(steps))
        dt = float(dt_max)
        actual_steps = 0
        q_e_last = q_w_last = q_n_last = q_s_last = 0.0
        vol_history: list[tuple[float, float, float]] = []
        recent_diffs: list[tuple[float, float]] = []
        steady_start_t: float | None = None
        next_log_t = 0.0

        for step_i in range(n_steps):
            # Adaptive CFL timestep from maximum wave speed |u| + sqrt(g*h)
            if (not use_float32) or (step_i < 160) or (step_i % 4 == 0):
                inv_h = torch.where(h > dry_tol, h / (h * h + eps_h * eps_h), torch.zeros_like(h))
                u_cur = hu * inv_h
                v_cur = hv * inv_h
                c_cur = torch.sqrt(GRAVITY * h.clamp_min(0.0))
                max_sig = float(torch.maximum(u_cur.abs() + c_cur, v_cur.abs() + c_cur).max().item())
                cfl_eff = float(cfl) * (0.94 if use_float32 else 1.0)
                dt = min(float(dt_max), cfl_eff * dx_f / max(max_sig, 0.5))

            ph, phu, phv, pb = _pad_bc(h, hu, hv, b)

            # X-interfaces: (ny, nx + 1)
            F0, F1, F2, hLx, hRx = _rusanov_flux_x(
                ph[1:-1, :-1], phu[1:-1, :-1], phv[1:-1, :-1], pb[1:-1, :-1],
                ph[1:-1, 1:],  phu[1:-1, 1:],  phv[1:-1, 1:],  pb[1:-1, 1:],
            )
            # Z-interfaces: (ny + 1, nx)
            G0, G1, G2, hBz, hTz = _rusanov_flux_z(
                ph[:-1, 1:-1], phu[:-1, 1:-1], phv[:-1, 1:-1], pb[:-1, 1:-1],
                ph[1:, 1:-1],  phu[1:, 1:-1],  phv[1:, 1:-1],  pb[1:, 1:-1],
            )

            if closed_bc:
                # Enforce exact zero mass flux through domain walls
                F0[:, 0] = 0.0
                F0[:, -1] = 0.0
                G0[0, :] = 0.0
                G0[-1, :] = 0.0
            else:
                # Track exact boundary volume leaving/entering the domain on GPU (zero per-step sync stall!)
                flux_out = (
                    F0[:, -1].double().sum() - F0[:, 0].double().sum()
                    + G0[-1, :].double().sum() - G0[0, :].double().sum()
                )
                outflow_vol_t = outflow_vol_t + flux_out * (dt * dx_f)

            # Hydrostatic-balanced bed slope source terms (Audusse et al. 2004, eq. 2.13)
            # S_x = 0.5*g*(h_{i+1/2,-}^2 - h_{i-1/2,+}^2) / dx
            Sx = 0.5 * GRAVITY * (hLx[:, 1:].square() - hRx[:, :-1].square()) / dx_f
            Sz = 0.5 * GRAVITY * (hBz[1:, :].square() - hTz[:-1, :].square()) / dx_f

            dh = -(dt / dx_f) * ((F0[:, 1:] - F0[:, :-1]) + (G0[1:, :] - G0[:-1, :])) + rain * dt
            dhu = -(dt / dx_f) * ((F1[:, 1:] - F1[:, :-1]) + (G1[1:, :] - G1[:-1, :])) + dt * Sx
            dhv = -(dt / dx_f) * ((F2[:, 1:] - F2[:, :-1]) + (G2[1:, :] - G2[:-1, :])) + dt * Sz

            added_vol += rain_vol_rate * dt

            h_new = h + dh
            # Preserve exact non-negativity (if tiny rounding undershoot occurs, clamp cleanly)
            h_new = h_new.clamp_min(0.0)
            hu_new = hu + dhu
            hv_new = hv + dhv

            # Semi-implicit Manning bed friction + boulder form drag (unconditionally stable!)
            inv_new = torch.where(h_new > dry_tol, h_new / (h_new * h_new + eps_h * eps_h), torch.zeros_like(h_new))
            u_tmp = hu_new * inv_new
            v_tmp = hv_new * inv_new
            spd_tmp = torch.hypot(u_tmp, v_tmp)
            h_pow = h_new.clamp_min(1e-3).pow(4.0 / 3.0)
            cf_manning = GRAVITY * (manning_n * manning_n) * spd_tmp / h_pow
            cf_boulder = 8.5 * boulder_drag * (0.25 + spd_tmp)
            damp = 1.0 / (1.0 + dt * (cf_manning + cf_boulder))
            wet_mask = (h_new > dry_tol).to(work_dtype)
            hu = hu_new * damp * wet_mask
            hv = hv_new * damp * wet_mask
            h = h_new
            sim_t += dt
            actual_steps = step_i + 1

            # Sample exact solver boundary face fluxes & stored water volume over time (and check sustained steady state!)
            is_last = (step_i == n_steps - 1)
            if (not closed_bc) and (is_last or ((steady_tol is not None) and (step_i % 120 == 119))):
                q_e_last = float(F0[:, -1].double().sum().item()) * dx_f
                q_w_last = float(-F0[:, 0].double().sum().item()) * dx_f
                q_s_last = float(G0[-1, :].double().sum().item()) * dx_f
                q_n_last = float(-G0[0, :].double().sum().item()) * dx_f
                q_out_now = q_e_last + q_w_last + q_s_last + q_n_last
                if sim_t >= next_log_t or is_last:
                    v_now = float(h.double().sum().item()) * (dx_f * dx_f)
                    vol_history.append((round(sim_t, 2), round(v_now, 3), round(q_out_now, 4)))
                    next_log_t = sim_t + 5.0
                if steady_tol is not None and rain_vol_rate > 1e-6:
                    rel_d = abs(q_out_now - rain_vol_rate) / rain_vol_rate
                    recent_diffs.append((sim_t, rel_d))
                    if rel_d <= float(steady_tol):
                        if steady_start_t is None:
                            steady_start_t = sim_t
                        elif (sim_t - steady_start_t) >= float(steady_hold_s):
                            # Record final exact volume sample on convergence and break!
                            v_now = float(h.double().sum().item()) * (dx_f * dx_f)
                            if not vol_history or vol_history[-1][0] < sim_t - 0.1:
                                vol_history.append((round(sim_t, 2), round(v_now, 3), round(q_out_now, 4)))
                            break
                    else:
                        steady_start_t = None

        outflow_vol = float(outflow_vol_t.item())
        steady_dur = (sim_t - steady_start_t) if (steady_start_t is not None) else 0.0
        win_diffs = [d for (ts, d) in recent_diffs if ts >= sim_t - max(float(steady_hold_s), 1.0)]
        steady_win_max = max(win_diffs) if win_diffs else (
            abs((q_e_last + q_w_last + q_n_last + q_s_last) - rain_vol_rate) / max(rain_vol_rate, 1e-6)
            if (not closed_bc and rain_vol_rate > 1e-6) else 0.0
        )

        # Final velocities & diagnostics
        inv_f = torch.where(h > dry_tol, h / (h * h + eps_h * eps_h), torch.zeros_like(h))
        u = hu * inv_f
        v = hv * inv_f
        speed = torch.hypot(u, v)
        froude = torch.where(h > dry_tol, speed / torch.sqrt(GRAVITY * h.clamp_min(1e-4)), torch.zeros_like(h))

        # --- Coupled Meyer-Peter-Müller bedload + Rouse suspended sediment + conservative Exner update ---
        rho_w, rho_s = 1000.0, 2650.0
        s_rel = (rho_s - rho_w) / rho_w  # 1.65
        d50 = max(float(d50_m), 1e-4)
        # Dimensionless Shields shear stress tau_* = (n^2 * u^2) / (s_rel * d50 * h^(1/3))
        tau_star = torch.where(
            h > dry_tol,
            (manning_n * manning_n) * (speed * speed) / (s_rel * d50 * h.clamp_min(1e-3).pow(1.0 / 3.0)),
            torch.zeros_like(h),
        )
        tau_crit = 0.047
        excess_tau = (tau_star - tau_crit).clamp_min(0.0)
        qb_scale = 8.0 * math.sqrt(s_rel * GRAVITY * (d50 ** 3))
        qb_mag = qb_scale * excess_tau.pow(1.5)
        u_dir = torch.where(speed > 1e-5, u / speed.clamp_min(1e-5), torch.zeros_like(u))
        v_dir = torch.where(speed > 1e-5, v / speed.clamp_min(1e-5), torch.zeros_like(v))
        qbx = qb_mag * u_dir
        qbz = qb_mag * v_dir

        # Suspended sediment concentration via shear velocity / settling velocity ratio (Rouse proxy)
        u_star = torch.sqrt((tau_star * s_rel * GRAVITY * d50).clamp_min(0.0))
        w_fall = math.sqrt((4.0 / 3.0) * s_rel * GRAVITY * d50 / 1.1)  # turbulent quartz grain fall speed
        susp_conc = (0.015 * ((u_star / max(w_fall, 1e-3)) - 0.8).clamp_min(0.0).pow(1.5)).clamp(0.0, 0.25)

        if enable_sediment and bed_mobility > 0.0:
            # Conservative finite-volume Exner flux divergence (zero flux on boundary => sum(db) == 0!)
            pqx = F.pad(qbx[None, None], (1, 1, 0, 0), mode="constant", value=0.0)[0, 0]
            pqz = F.pad(qbz[None, None], (0, 0, 1, 1), mode="constant", value=0.0)[0, 0]
            fx_s = 0.5 * (pqx[:, 1:] + pqx[:, :-1])
            fz_s = 0.5 * (pqz[1:, :] + pqz[:-1, :])
            fx_s[:, 0] = 0.0
            fx_s[:, -1] = 0.0
            fz_s[0, :] = 0.0
            fz_s[-1, :] = 0.0
            porosity = 0.38
            div_qb = ((fx_s[:, 1:] - fx_s[:, :-1]) + (fz_s[1:, :] - fz_s[:-1, :])) / dx_f
            bed_delta = (-(bed_mobility * max(sim_t, 0.5) / (1.0 - porosity)) * div_qb).clamp(-0.35, 0.35)
            # Re-zero tiny clamped residual if clamping fired, preserving global sediment mass
            bed_delta = bed_delta - bed_delta.mean()
            b = b_init + bed_delta
        else:
            bed_delta = torch.zeros_like(b)

        # --- Whitewater aeration foam (hydraulic jumps + high Froude + boulder wake shear) ---
        du_dx = (F.pad(u[None, None], (1, 1, 0, 0), mode="replicate")[0, 0, :, 2:] - F.pad(u[None, None], (1, 1, 0, 0), mode="replicate")[0, 0, :, :-2]) / (2.0 * dx_f)
        dv_dz = (F.pad(v[None, None], (0, 0, 1, 1), mode="replicate")[0, 0, 2:, :] - F.pad(v[None, None], (0, 0, 1, 1), mode="replicate")[0, 0, :-2, :]) / (2.0 * dx_f)
        dv_dx = (F.pad(v[None, None], (1, 1, 0, 0), mode="replicate")[0, 0, :, 2:] - F.pad(v[None, None], (1, 1, 0, 0), mode="replicate")[0, 0, :, :-2]) / (2.0 * dx_f)
        du_dz = (F.pad(u[None, None], (0, 0, 1, 1), mode="replicate")[0, 0, 2:, :] - F.pad(u[None, None], (0, 0, 1, 1), mode="replicate")[0, 0, :-2, :]) / (2.0 * dx_f)
        div_u = du_dx + dv_dz
        vorticity = (dv_dx - du_dz).abs()

        # Hydraulic jump compression + supercritical aeration + boulder wake turbulence
        jump_foam = ((-div_u).clamp_min(0.0) * 0.45 * (froude - 0.35).clamp_min(0.0)).clamp(0.0, 1.0)
        riffle_foam = ((froude - 0.55) / 0.85).clamp(0.0, 1.0) * ((speed - 0.35) / 1.2).clamp(0.0, 1.0)
        boulder_halo = F.avg_pool2d(boulder_drag[None, None], 5, stride=1, padding=2)[0, 0]
        wake_foam = (boulder_halo * (0.65 * speed + 0.35 * vorticity)).clamp(0.0, 1.0)
        wet_f = (h > 0.015).to(work_dtype)
        foam = (torch.maximum(torch.maximum(jump_foam, riffle_foam), wake_foam) * wet_f).clamp(0.0, 1.0)

        # --- Capillary & splash wet-meniscus band above waterline ---
        eta = b + h
        wet_zone = (h > 0.01).to(work_dtype)
        # Propagate nearby water surface elevation onto adjacent dry bank/rock cells
        eta_wet = torch.where(wet_zone > 0.5, eta, torch.full_like(eta, -1e6))
        eta_near = F.max_pool2d(eta_wet[None, None], 7, stride=1, padding=3)[0, 0]
        spd_near = F.max_pool2d((speed * wet_zone)[None, None], 7, stride=1, padding=3)[0, 0]
        height_above_water = (b - eta_near).clamp_min(0.0)
        # Capillary rise (~0.12 m) + kinetic splash height (v^2 / 2g)
        cap_scale = 0.14 + 0.55 * (spd_near * spd_near) / (2.0 * GRAVITY)
        has_near_water = (eta_near > -1e5).to(work_dtype)
        meniscus = torch.where(
            wet_zone > 0.5,
            torch.ones_like(b),
            has_near_water * torch.exp(-height_above_water / cap_scale.clamp_min(0.05)),
        ).clamp(0.0, 1.0)

        # Exact conservation residuals
        final_vol = float(h.double().sum().item()) * (dx_f * dx_f)
        expected_vol = init_vol + added_vol - outflow_vol
        denom_v = max(abs(expected_vol), init_vol, added_vol, 1e-6)
        mass_err = abs(final_vol - expected_vol) / denom_v
        bed_err = abs(float(bed_delta.sum().item())) / max(float(bed_delta.abs().sum().item()), 1e-6)
        mom_norm = float(torch.hypot(hu, hv).pow(2).sum().sqrt().item()) * (dx_f * dx_f)

        return ShallowWaterResult(
            depth_m=h.float().cpu().numpy(),
            surface_y_m=eta.float().cpu().numpy(),
            vel_x=u.float().cpu().numpy(),
            vel_z=v.float().cpu().numpy(),
            speed_ms=speed.float().cpu().numpy(),
            froude=froude.float().cpu().numpy(),
            foam_aeration=foam.float().cpu().numpy(),
            wake_aeration=(wake_foam * wet_f).float().cpu().numpy(),
            wet_meniscus=meniscus.float().cpu().numpy(),
            bedload_flux=qb_mag.float().cpu().numpy(),
            suspended_conc=susp_conc.float().cpu().numpy(),
            bed_delta_m=bed_delta.float().cpu().numpy(),
            mass_conservation_rel_err=float(mass_err),
            bed_conservation_rel_err=float(bed_err),
            momentum_norm=float(mom_norm),
            steps_run=actual_steps,
            sim_time_s=float(sim_t),
            face_flux_east_m3s=float(q_e_last),
            face_flux_west_m3s=float(q_w_last),
            face_flux_north_m3s=float(q_n_last),
            face_flux_south_m3s=float(q_s_last),
            steady_window_max_rel_diff=float(steady_win_max),
            steady_window_duration_s=float(steady_dur),
            volume_history=vol_history,
        )


def _ray_phase(k: np.ndarray, X: np.ndarray, Z: np.ndarray, dx: float, cx: float, cz: float) -> np.ndarray:
    """Phase `int k ds` along straight rays of direction `(cx, cz)`; exactly `k (cx X + cz Z)` for constant `k`.

    Upwind marching from the inflow edges: phi(p) = phi(p - s d) + s k, with `s` the distance to the previous grid line
    along the dominant axis and linear interpolation on that line.
    """
    if abs(cz) >= abs(cx):
        K, A, B, ca, cb = k, X, Z, cx, cz
    else:
        K, A, B, ca, cb = k.T, Z.T, X.T, cz, cx
    K, A, B = K.astype(np.float64), A.astype(np.float64), B.astype(np.float64)
    if cb < 0.0:
        K, A, B = K[::-1], A[::-1], B[::-1]
    n_b, n_a = K.shape
    step = float(dx) / abs(cb)
    src = np.arange(n_a) - ca * step / float(dx)
    inflow = (src < 0.0) | (src > n_a - 1)
    phi = np.empty_like(K)
    phi[0] = K[0] * (ca * A[0] + cb * B[0])
    for j in range(1, n_b):
        k_mid = 0.5 * (K[j] + np.interp(src, np.arange(n_a), K[j - 1]))
        # Rays that enter through a side edge start from the plane-wave phase with their local wavenumber
        phi[j] = np.where(inflow, K[j] * (ca * A[j] + cb * B[j]), np.interp(src, np.arange(n_a), phi[j - 1]) + k_mid * step)
    if cb < 0.0:
        phi = phi[::-1]
    return (phi if abs(cz) >= abs(cx) else phi.T).astype(np.float32)


def compute_surf_swash_fields(
    bed_m: np.ndarray,
    sea_level_m: float,
    dx: float,
    *,
    wave_dir_xz: tuple[float, float] = (0.0, 1.0),
    offshore_amp_m: float = 0.42,
    t_sec: float = 0.0,
    seed: int = 2027,
) -> dict[str, np.ndarray]:
    """Compute shoaling 3D ocean wave displacement, breaking shorebreak foam, and glossy wet-sand swash zone.

    Uses linear dispersive shoaling (omega^2 = g * k * tanh(k * h)), Miche/McCowan breaking criterion
    (H_wave / h > 0.78), and Hunt swash runup up the dry foreshore slope.
    """
    H = np.asarray(bed_m, dtype=np.float32)
    ny, nx = H.shape
    half_x = 0.5 * dx * max(nx - 1, 1)
    half_z = 0.5 * dx * max(ny - 1, 1)
    xs = np.linspace(-half_x, half_x, nx, dtype=np.float32)
    zs = np.linspace(-half_z, half_z, ny, dtype=np.float32)
    Z, X = np.meshgrid(zs, xs, indexing="ij")

    water_depth = np.maximum(float(sea_level_m) - H, 0.0)
    dry_elev = np.maximum(H - float(sea_level_m), 0.0)

    # Aperiodic 7-component directional Gerstner/Airy spectrum with depth-coupled wavenumber shoaling
    rng = np.random.default_rng(int(seed) + 413)
    wx0, wz0 = float(wave_dir_xz[0]), float(wave_dir_xz[1])
    wlen = max(math.hypot(wx0, wz0), 1e-6)
    base_ang = math.atan2(wz0 / wlen, wx0 / wlen)

    # Non-harmonic irrational-ratio wavelengths (meters) for zero periodic reflection bands
    wavelengths = np.array([29.3, 18.7, 11.4, 7.1, 4.3, 2.6, 1.55], dtype=np.float32)
    weights = np.array([0.34, 0.24, 0.16, 0.11, 0.07, 0.05, 0.03], dtype=np.float32)
    angles = base_ang + rng.uniform(-0.55, 0.55, size=len(wavelengths)).astype(np.float32)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=len(wavelengths)).astype(np.float32)

    eta = np.zeros_like(H)
    deta_dx = np.zeros_like(H)
    deta_dz = np.zeros_like(H)
    h_eff = np.maximum(water_depth, 0.08)

    var = np.zeros_like(H)
    for wl, wt, ang, ph in zip(wavelengths, weights, angles, phases):
        k0 = 2.0 * math.pi / float(wl)
        # Shallow-water dispersion approximation: k_local ~ k0 / sqrt(tanh(k0 * h))
        th = np.tanh(np.clip(k0 * h_eff, 0.04, 10.0))
        k_loc = k0 / np.sqrt(np.maximum(th, 0.04))
        omega = math.sqrt(GRAVITY * k0)
        # Green's law shoaling amplification bounded before breaking
        shoal = np.clip((np.maximum(water_depth, 0.25) / 4.0) ** (-0.25), 0.5, 1.45)
        # Waves shorter than ~4 cells cannot be carried by this grid: fade them out before they alias (Nyquist: k dx = pi)
        resolved = np.clip((math.pi - k_loc * dx) / (0.5 * math.pi), 0.0, 1.0)
        amp = float(offshore_amp_m) * float(wt) * shoal * resolved * np.clip(water_depth / 0.35, 0.0, 1.0)
        kx = np.cos(ang) * k_loc
        kz = np.sin(ang) * k_loc
        # The phase of a wave over varying depth is the path integral of k, not k(h) * x: the latter adds x * grad(k)
        arg = _ray_phase(k_loc, X, Z, dx, float(np.cos(ang)), float(np.sin(ang))) - omega * float(t_sec) + float(ph)
        eta += amp * np.sin(arg)
        deta_dx += amp * np.cos(arg) * kx
        deta_dz += amp * np.cos(arg) * kz
        var += 0.5 * amp * amp

    # McCowan breaking criterion for the significant wave height Hs = 4 sigma: breaks where Hs > 0.78 h
    sigma = np.sqrt(var)
    breaker_ratio = np.where(water_depth > 0.04, 4.0 * sigma / np.maximum(water_depth, 0.08), 0.0)
    breaking = np.clip((breaker_ratio - 0.62) / 0.32, 0.0, 1.0)
    # Air is entrained at the crest only: troughs and the water between breakers stay clear
    crest = np.clip((eta / np.maximum(sigma, 1e-4) - 0.55) / 0.75, 0.0, 1.0)
    # Swash bore: a thin line where the last few centimetres of water run up the beach
    shorebreak = np.clip((water_depth - 0.01) / 0.03, 0.0, 1.0) * np.clip((0.16 - water_depth) / 0.08, 0.0, 1.0)
    # Offshore whitecaps need a steep front as well (a k > 0.3)
    whitecap = np.clip((np.hypot(deta_dx, deta_dz) - 0.30) / 0.20, 0.0, 1.0) * (water_depth > 0.05)
    surf_foam = np.clip(np.maximum(crest * np.maximum(breaking, whitecap), 0.85 * shorebreak), 0.0, 1.0)

    # Hunt swash runup zone on dry foreshore above sea level
    gz, gx = np.gradient(H, dx)
    beach_slope = np.clip(np.hypot(gx, gz), 0.02, 0.60)
    runup_m = 0.55 + 1.15 * float(offshore_amp_m) * np.sqrt(beach_slope)
    # Only wet sand connected near the shoreline (within ~12 cells of water)
    with torch.no_grad():
        wet_t = torch.as_tensor((water_depth > 0.02).astype(np.float32))[None, None]
        near_shore = (F.max_pool2d(wet_t, 15, stride=1, padding=7)[0, 0].numpy() > 0.5)
    swash_wet = np.where(
        water_depth > 0.02,
        1.0,
        np.where(near_shore, np.exp(-dry_elev / np.maximum(runup_m, 0.15)), 0.0),
    ).astype(np.float32)

    return {
        "wave_disp_y": (eta * (water_depth > 0.02)).astype(np.float32),
        "wave_grad_x": (deta_dx * (water_depth > 0.02)).astype(np.float32),
        "wave_grad_z": (deta_dz * (water_depth > 0.02)).astype(np.float32),
        "surf_foam": surf_foam.astype(np.float32),
        "swash_wetness": np.clip(swash_wet, 0.0, 1.0).astype(np.float32),
    }


def whitewater_coverage(sw: ShallowWaterResult, standing_mask: np.ndarray) -> np.ndarray:
    """Fraction of the water surface that is white with entrained air, on the solver grid.

    Two sources, both zero on standing water: supercritical rapids (fast AND shallow AND actually aerated) and the wakes
    of boulders. Moderate riffles entrain no visible air, so they stay clear.
    """
    def ss(lo: float, hi: float, v: np.ndarray) -> np.ndarray:
        t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    rapids = ss(1.25, 1.85, sw.froude) * ss(1.3, 2.3, sw.speed_ms) * ss(0.45, 0.95, sw.foam_aeration)
    wakes = ss(0.30, 0.75, sw.wake_aeration)
    # The bilinear upsampling of the coverage must not reach into a pool: also clear the cells that touch one
    st = np.pad(np.asarray(standing_mask, dtype=bool), 1, mode="edge")
    ny, nx = sw.froude.shape
    near = np.zeros((ny, nx), dtype=bool)
    for dj in (0, 1, 2):
        for di in (0, 1, 2):
            near |= st[dj : dj + ny, di : di + nx]
    return np.where(near | (sw.depth_m < 0.015), 0.0, np.maximum(0.62 * rapids, 0.80 * wakes)).astype(np.float32)


def synthesize_froth_alpha(
    coverage: np.ndarray, dir_x: np.ndarray, dir_z: np.ndarray, extent_m: float,
    *, res: int = 1024, streak_m: float = 1.1, lace: float = 0.35, seed: int = 0,
) -> np.ndarray:
    """Opacity map `(res, res)` whose 0.5 contour encloses white froth: streaks along the flow covering `coverage`.

    Noise is averaged along the streamlines (line integral convolution) and turned into a uniform rank, so thresholding
    the rank at `1 - coverage` whitens exactly that share of the surface. Zero coverage gives exactly zero opacity.
    `lace` (0..1) mixes in the network of thin filaments that draining foam forms around open cells: low in a chute,
    high in the slack foam behind a breaker.
    """
    from simulature.terrain.uplift_hydrology import upsample_corner_aligned

    cov = np.clip(upsample_corner_aligned(coverage, res, res), 0.0, 1.0)
    if float(cov.max()) <= 0.0:
        return np.zeros((res, res), dtype=np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        d = torch.as_tensor(np.stack([upsample_corner_aligned(dir_x, res, res), upsample_corner_aligned(dir_z, res, res)]), device=dev)
        d = d / torch.hypot(d[0], d[1]).clamp_min(1e-4)
        rng = np.random.default_rng(int(seed) + 77)
        px = float(extent_m) / res
        # Two octaves: ~0.45 m froth rafts and ~2 texel filaments
        noise = torch.zeros((1, 1, res, res), device=dev)
        for cell_m, w in ((max(0.45, 4.0 * px), 0.6), (2.0 * px, 0.4)):
            m = max(8, int(round(float(extent_m) / cell_m)))
            nz = torch.as_tensor(rng.standard_normal((1, 1, m, m)).astype(np.float32), device=dev)
            noise += w * F.interpolate(nz, size=(res, res), mode="bicubic", align_corners=True)
        g = torch.linspace(-1.0, 1.0, res, device=dev)
        gz, gx = torch.meshgrid(g, g, indexing="ij")
        n_step = 12
        h = 2.0 * float(streak_m) / float(extent_m) / n_step  # in normalized [-1, 1] units
        lic = torch.zeros((res, res), device=dev)
        for k in range(n_step):
            s = (k - 0.5 * (n_step - 1)) * h
            lic += F.grid_sample(noise, torch.stack([gx + s * d[0], gz + s * d[1]], dim=-1)[None], mode="bilinear", padding_mode="reflection", align_corners=True)[0, 0]
        # Zero contours of a smooth random field are closed loops: ridges along them give the filament network
        net = torch.zeros((res, res), device=dev)
        for cell_m, w in ((max(0.34, 5.0 * px), 0.6), (max(0.20, 3.2 * px), 0.4)):
            m = max(8, int(round(float(extent_m) / cell_m)))
            nz = torch.as_tensor(rng.standard_normal((1, 1, m, m)).astype(np.float32), device=dev)
            net -= w * F.interpolate(nz, size=(res, res), mode="bicubic", align_corners=True)[0, 0].abs()
        white = cov > 1e-3
        on = torch.as_tensor(white, device=dev)
        mix = sum(w * (v - v[on].mean()) / v[on].std().clamp_min(1e-6) for v, w in ((lic, 1.0 - float(lace)), (net, float(lace))))
        # Exact uniform rank within the white-water area
        vals = mix[on]
        rank = np.zeros((res, res), dtype=np.float32)
        rank[white] = (torch.argsort(torch.argsort(vals)).float() / max(len(vals) - 1, 1)).cpu().numpy()
    alpha = np.where(white, np.clip(0.5 + 3.5 * (rank - (1.0 - cov)), 0.0, 1.0), 0.0).astype(np.float32)
    # Thresholding leaves isolated specks; a raft smaller than 0.05 m^2 collapses within a second
    lab, n_lab = ndimage.label(alpha >= 0.5)
    small = np.bincount(lab.ravel(), minlength=n_lab + 1) * px * px < 0.05
    small[0] = False
    alpha[small[lab]] = 0.0
    return alpha


def _grid_mesh(P: np.ndarray, UV: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(pos, nrm, uv, idx, col)` of a `(rows, cols, 3)` vertex sheet whose faces point towards `up_hint`."""
    nr, nc = P.shape[:2]
    j, i = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing="ij")
    a = (j * nc + i).ravel()
    T = np.concatenate([np.stack([a, a + nc, a + 1], -1), np.stack([a + 1, a + nc, a + nc + 1], -1)])
    V = P.reshape(-1, 3).astype(np.float64)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    if float((fn @ up_hint).sum()) < 0.0:
        T, fn = T[:, ::-1], -fn
    N = np.zeros_like(V)
    for c in range(3):
        np.add.at(N, T[:, c], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(ln > 1e-10, N / np.maximum(ln, 1e-10), up_hint)
    return V.astype(np.float32), N.astype(np.float32), UV.reshape(-1, 2).astype(np.float32), T.reshape(-1).astype(np.uint32), np.ones((len(V), 4), np.float32)


def build_waterfall_column_mesh(
    bed_m: np.ndarray,
    flow_accum: np.ndarray,
    dx: float,
    extent_m: float,
    *,
    water_level_m: float,
    surface_m: np.ndarray | None = None,
    min_drop_m: float = 1.6,
    run_m: float = 14.0,
    max_falls: int = 1,
    ledge_drop_m: float | None = None,
    return_meta: bool = False,
    seed: int = 2027,
) -> dict[str, Any] | None:
    """Tributary falls that end in the plunge pool (the largest water body below `water_level_m`).

    From every shore cell the drainage line is followed upstream; the fall with the largest `discharge * drop` wins, so
    the water always comes out of a channel and always lands in the pool. Each of the lateral filaments then moves
    downstream as a free projectile that cannot enter the rock: over a cliff it falls freely, on a slope it slides.
    When `ledge_drop_m` is set (e.g. `4.6` m for a sheer basalt overhang ledge), the cascade launches off an elevated
    free-fall spillway lip into a parabolic multi-ribbon curtain with billowing 3D plunge-pool mist plumes, and when
    `return_meta=True`, returns `"meta"` with exact `[lip_xyz, dir_xz, width_m, drop_m, impact_xyz]` so callers can
    align `build_waterfall_cliff_ledge_proto` directly beneath the water lip.
    """
    H = np.asarray(bed_m, dtype=np.float64)
    fl = np.asarray(flow_accum, dtype=np.float64)
    ny, nx = H.shape
    ground = H if surface_m is None else np.asarray(surface_m, dtype=np.float64)

    def _sample(G: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        gy, gx = G.shape
        return ndimage.map_coordinates(G, [(z / extent_m + 0.5) * (gy - 1), (x / extent_m + 0.5) * (gx - 1)], order=1, mode="nearest")

    lab, n_lab = ndimage.label(H < float(water_level_m))
    if n_lab == 0:
        return None
    pool = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    rim = ndimage.binary_dilation(pool) & ~pool

    cands: list[tuple[float, float, np.ndarray]] = []
    for r, c in np.argwhere(rim):
        path, length = [(int(r), int(c))], 0.0
        while length < run_m:
            r0, c0 = path[-1]
            up = [
                (r0 + dr, c0 + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if 4 <= r0 + dr < ny - 4 and 4 <= c0 + dc < nx - 4 and H[r0 + dr, c0 + dc] > H[r0, c0]
            ]
            if not up:
                break
            nxt = max(up, key=lambda q: fl[q])
            length += math.hypot(nxt[0] - r0, nxt[1] - c0) * dx
            path.append(nxt)
        P = np.asarray(path)
        drop = float(H[P[-1, 0], P[-1, 1]]) - float(water_level_m)
        if drop >= min_drop_m and len(P) >= 4:
            cands.append((float(np.median(fl[P[:, 0], P[:, 1]])) * drop, drop, P[::-1]))
    cands.sort(key=lambda t: -t[0])

    falls: list[tuple[float, np.ndarray]] = []
    for _, drop, P in cands:
        if len(falls) >= max_falls:
            break
        if all(math.hypot(*(P[-1] - Q[-1])) * dx > 9.0 for _, Q in falls):
            falls.append((drop, P))
    if not falls:
        return None

    rng = np.random.default_rng(int(seed) + 909)
    out: dict[str, list] = {"curtain": [], "mist": []}
    meta_list: list[dict[str, Any]] = []
    nu = 19
    us = np.linspace(-1.0, 1.0, nu)
    for drop, P in falls:
        # Smooth centreline from the source to 1.6 m inside the pool, resampled every 12 cm
        xz = np.stack([P[:, 1] / (nx - 1) - 0.5, P[:, 0] / (ny - 1) - 0.5], axis=-1) * float(extent_m)
        end = xz[-1] - xz[max(0, len(xz) - 5)]
        end = end / max(float(np.linalg.norm(end)), 1e-6)
        xz = np.concatenate([xz, xz[-1] + end * np.linspace(0.4, 1.6, 4)[:, None]])
        xz = ndimage.gaussian_filter1d(xz, 1.6, axis=0, mode="nearest")
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])
        ns = max(24, int(s[-1] / 0.12))
        si = np.linspace(0.0, s[-1], ns)
        cl = np.stack([np.interp(si, s, xz[:, a]) for a in (0, 1)], axis=-1)
        tan = np.gradient(cl, si, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
        phase = rng.uniform(0.0, 2.0 * math.pi, 3)

        if ledge_drop_m is not None and float(ledge_drop_m) > 1.2:
            # Sheer overhanging waterfall lip mode: free-falling parabolic multi-ribbon curtain + billowing 3D spray plumes!
            eff_drop = max(float(ledge_drop_m), float(drop))
            # Place spillway lip ~1.8 m upslope of pool shore so ballistic jet plunges cleanly into deep pool water
            shore_pt = xz[-5]
            flow_d = end / max(float(np.linalg.norm(end)), 1e-6)
            side_d = np.array([-flow_d[1], flow_d[0]], dtype=np.float64)
            lip_xz = shore_pt - flow_d * 0.55
            lip_y = float(water_level_m) + eff_drop
            w_lip = float(np.clip(1.85 + 0.18 * eff_drop, 2.1, 3.4))

            # Ballistic free-fall trajectory: 2.2 m approach apron on top rock shelf -> parabolic free plunge into pool!
            t_fall = math.sqrt(2.0 * (eff_drop + 0.28) / GRAVITY)
            v_h0 = 2.05
            n_apron, n_air = 12, 30
            s_ap = np.linspace(-2.2, 0.0, n_apron)
            t_air = np.linspace(0.0, t_fall, n_air)[1:]
            # Combine upper spillway sheet + plunging parabolic curtain
            s_along = np.concatenate([s_ap, v_h0 * t_air])
            y_base = np.concatenate([
                lip_y - 0.10 + 0.12 * np.maximum(0.0, -s_ap / 2.2),
                lip_y - 0.10 - 0.5 * GRAVITY * (t_air ** 2),
            ])
            f_dn = np.clip((lip_y - y_base) / max(eff_drop, 0.5), 0.0, 1.15)
            # Curtain widens slightly as air resistance breaks the jet into feathery outer ribbons
            w_half_s = (0.5 * w_lip) * (0.78 + 0.42 * f_dn) * (1.0 + 0.09 * np.sin(f_dn * 7.5 + phase[0]))
            X = lip_xz[0] + flow_d[0] * s_along[:, None] + side_d[0] * us[None, :] * w_half_s[:, None]
            Z = lip_xz[1] + flow_d[1] * s_along[:, None] + side_d[1] * us[None, :] * w_half_s[:, None]
            # Natural hydraulic ribbing (thick aerated water braids + slight lateral velocity spread)
            rib_fwd = (0.14 * np.cos(us[None, :] * 5.2 + phase[1]) + 0.07 * np.sin(us[None, :] * 11.0 - f_dn[:, None] * 6.0)) * np.clip(f_dn[:, None] * 1.4, 0.0, 1.0)
            X = X + flow_d[0] * rib_fwd
            Z = Z + flow_d[1] * rib_fwd
            Y = y_base[:, None] - 0.08 * (us[None, :] ** 2) * (1.0 - 0.5 * f_dn[:, None])
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(s_along), np.diff(y_base)))])
            UV = np.stack([np.broadcast_to(0.5 + 0.5 * us, X.shape), np.broadcast_to(arc[:, None] * 0.48, X.shape)], axis=-1)
            out["curtain"].append(_grid_mesh(np.stack([X, Y, Z], axis=-1), UV, np.array([flow_d[0], 0.35, flow_d[1]])))

            # Secondary flanking split-stream ribbon plunging just beside the primary sheet for layered natural look
            for sgn_r, w_frac, v_mult in ((-1.0, 0.24, 0.84), (1.0, 0.20, 0.78)):
                s_r = np.concatenate([np.linspace(-1.4, 0.0, 8), (v_h0 * v_mult) * t_air])
                y_r = np.concatenate([
                    lip_y - 0.04 + 0.10 * np.maximum(0.0, -np.linspace(-1.4, 0.0, 8) / 1.4),
                    lip_y - 0.04 - 0.5 * GRAVITY * (t_air ** 2),
                ])
                lat_off = sgn_r * (0.58 * w_lip + 0.25 * np.clip((lip_y - y_r) / max(eff_drop, 0.5), 0.0, 1.0))
                wh_r = (0.5 * w_lip * w_frac) * (0.8 + 0.5 * np.clip((lip_y - y_r) / max(eff_drop, 0.5), 0.0, 1.0))
                u_s = np.linspace(-1.0, 1.0, 9)
                Xr = lip_xz[0] + flow_d[0] * s_r[:, None] + side_d[0] * (lat_off[:, None] + u_s[None, :] * wh_r[:, None])
                Zr = lip_xz[1] + flow_d[1] * s_r[:, None] + side_d[1] * (lat_off[:, None] + u_s[None, :] * wh_r[:, None])
                Yr = np.broadcast_to(y_r[:, None], Xr.shape)
                arc_r = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(s_r), np.diff(y_r)))])
                UVr = np.stack([np.broadcast_to(0.5 + 0.5 * u_s, Xr.shape), np.broadcast_to(arc_r[:, None] * 0.52, Xr.shape)], axis=-1)
                out["curtain"].append(_grid_mesh(np.stack([Xr, Yr, Zr], axis=-1), UVr, np.array([flow_d[0], 0.35, flow_d[1]])))

            # Impact zone: low organic irregular plunge-pool foam apron tucked around boulders (ZERO floating plastic rings!)
            imp_xz = lip_xz + flow_d * (v_h0 * t_fall)
            rf = np.linspace(0.0, 1.0, 12)[:, None]
            an = np.linspace(0.0, 2.0 * math.pi, 49)[None, :]
            # Asymmetric downstream-elongated turbulent boil drifting outward into the pool along flow_d
            cos_f = np.cos(an) * flow_d[0] + np.sin(an) * flow_d[1]
            elong = 1.0 + 0.42 * np.maximum(0.0, cos_f) + 0.16 * np.sin(3.0 * an + phase[0]) + 0.11 * np.cos(5.0 * an + phase[1]) + 0.07 * np.sin(9.0 * an + phase[2])
            rad = rf * (w_lip * 0.88 + 1.35) * elong
            # Tucked flush onto pool surface (+1.5..14 cm central boil) so it never hovers like a white plastic halo!
            y_m = np.broadcast_to(float(water_level_m) + 0.012 + 0.14 * np.exp(-((rf * 2.5) ** 2)), rad.shape)
            M = np.stack([imp_xz[0] + rad * np.cos(an), y_m, imp_xz[1] + rad * np.sin(an)], axis=-1)
            # Radial UV maps dense frothy center (u=0.52) fading into lacy airy outer edges (u=0.98)
            MUV = np.stack([np.broadcast_to(0.52 + 0.46 * (rf ** 0.85), rad.shape), np.broadcast_to(an * (3.5 / (2.0 * math.pi)), rad.shape)], axis=-1)
            out["mist"].append(_grid_mesh(M, MUV, np.array([0.0, 1.0, 0.0])))

            # 4 scattered subtle asymmetric frothy spray wisps rising softly near impact (replaces solid donut wall!)
            for wi_s in range(4):
                w_off = (wi_s - 1.5) * (w_lip * 0.34)
                w_fwd = float(rng.uniform(-0.25, 0.45))
                p_w0 = imp_xz + side_d * w_off + flow_d * w_fwd
                ws = np.linspace(-1.0, 1.0, 7)[None, :]
                wh = np.linspace(0.0, 1.0, 6)[:, None]
                ww = (0.42 + 0.48 * wh) * float(rng.uniform(0.75, 1.15))
                wy = float(water_level_m) + 0.02 + wh * float(rng.uniform(0.55, 0.95))
                wx = p_w0[0] + side_d[0] * ws * ww + flow_d[0] * (0.28 * wh)
                wz = p_w0[1] + side_d[1] * ws * ww + flow_d[1] * (0.28 * wh)
                Mw = np.stack([wx, np.broadcast_to(wy, wx.shape), wz], axis=-1)
                MwUV = np.stack([np.broadcast_to(0.68 + 0.30 * np.maximum(np.abs(ws), wh), wx.shape), np.broadcast_to(wh * 1.4, wx.shape)], axis=-1)
                out["mist"].append(_grid_mesh(Mw, MwUV, np.array([flow_d[0], 0.4, flow_d[1]])))

            meta_list.append({
                "lip_xyz": [float(lip_xz[0]), float(lip_y), float(lip_xz[1])],
                "dir_xz": [float(flow_d[0]), float(flow_d[1])],
                "width_m": float(w_lip),
                "drop_m": float(eff_drop),
                "impact_xyz": [float(imp_xz[0]), float(water_level_m), float(imp_xz[1])],
            })
            continue

        f = si / si[-1]
        # The stream collects water and spreads on the way down
        w_half = 0.5 * float(np.clip(1.4 + 0.28 * drop, 1.6, 3.6)) * (0.30 + 0.70 * f)
        w_half = w_half * (1.0 + 0.14 * np.sin(si * 1.9 + phase[0]) + 0.08 * np.sin(si * 4.3 + phase[1]))
        X = cl[:, :1] - tan[:, 1:] * us * w_half[:, None]
        Z = cl[:, 1:] + tan[:, :1] * us * w_half[:, None]
        g = _sample(ground, X.ravel(), Z.ravel()).reshape(X.shape)
        # Film over the rock: thickest in the middle, edges tucked under the ground so that no rim floats
        film = 0.17 * (1.0 - us**4) - 0.06 * us**4 + 0.025 * np.sin(us * 9.0 + phase[2])
        floor = np.maximum(g, float(water_level_m) - 0.10) + film
        Y = np.empty_like(floor)
        Y[0] = floor[0]
        v_h = 1.8  # horizontal jet speed [m/s]: critical flow over a lip ~0.33 m deep
        v_y = np.zeros(nu)
        for i in range(1, ns):
            dt = (si[i] - si[i - 1]) / v_h
            y_free = Y[i - 1] + v_y * dt - 0.5 * GRAVITY * dt * dt
            on_rock = y_free <= floor[i]
            Y[i] = np.where(on_rock, floor[i], y_free)
            v_y = np.where(on_rock, np.minimum((floor[i] - floor[i - 1]) / dt, 0.0), v_y - GRAVITY * dt)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(si), np.diff(Y[:, nu // 2])))])
        UV = np.stack([np.broadcast_to(0.5 + 0.5 * us, X.shape), np.broadcast_to(arc[:, None] * 0.5, X.shape)], axis=-1)
        out["curtain"].append(_grid_mesh(np.stack([X, Y, Z], axis=-1), UV, np.array([tan[-1, 0] * 0.3, 1.0, tan[-1, 1] * 0.3])))

        # Boil: a low mound of froth that thins out radially (u runs from the dense middle of the sheet to its open edge)
        hit = int(np.argmax(Y[:, nu // 2] <= float(water_level_m) + 0.25))
        ctr = cl[hit if hit > 0 else -1] + tan[-1] * 0.7
        rf = np.linspace(0.0, 1.0, 9)[:, None]
        an = np.linspace(0.0, 2.0 * math.pi, 41)[None, :]
        rad = rf * (float(w_half[-1]) + 1.1) * (1.0 + 0.16 * np.sin(3.0 * an + phase[0]) + 0.10 * np.sin(7.0 * an + phase[1]))
        y_m = np.broadcast_to(float(water_level_m) + 0.015 + 0.16 * np.exp(-((rf * 2.4) ** 2)), rad.shape)
        M = np.stack([ctr[0] + rad * np.cos(an), y_m, ctr[1] + rad * np.sin(an)], axis=-1)
        MUV = np.stack([np.broadcast_to(0.5 + 0.5 * rf, rad.shape), np.broadcast_to(an * (3.0 / (2.0 * math.pi)), rad.shape)], axis=-1)
        out["mist"].append(_grid_mesh(M, MUV, np.array([0.0, 1.0, 0.0])))
        meta_list.append({
            "lip_xyz": [float(cl[0, 0]), float(Y[0, nu // 2]), float(cl[0, 1])],
            "dir_xz": [float(tan[-1, 0]), float(tan[-1, 1])],
            "width_m": float(2.0 * w_half[0]),
            "drop_m": float(drop),
            "impact_xyz": [float(ctr[0]), float(water_level_m), float(ctr[1])],
        })

    def _merge(chunks):
        off = np.cumsum([0] + [len(c[0]) for c in chunks[:-1]])
        return tuple(
            np.concatenate([c[k] + np.uint32(o) if k == 3 else c[k] for c, o in zip(chunks, off)]) for k in range(5)
        )

    res: dict[str, Any] = {k: _merge(v) for k, v in out.items()}
    if return_meta:
        res["meta"] = meta_list
    return res
