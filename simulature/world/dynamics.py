"""Temporal Multi-Frame Dynamics Engine: Wind-Elastica Canopy Sway, Advected Water/Surf & Evaporation.

Moves Simulature beyond frozen static snapshots by synthesizing physically coupled time trajectories:
  1. Davenport turbulent wind-gust spectrum driving damped Euler-Bernoulli canopy sway displacements.
  2. Time-stepped dispersive coastal surf & advected shallow-water free-surface states.
  3. Diurnal Penman-Monteith surface wet-to-dry evaporation & roughness recovery curves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulature.terrain.shallow_water import compute_surf_swash_fields


@dataclass
class TemporalFrameState:
    """Single synchronized physical snapshot at timestamp `t_sec`."""

    frame_idx: int
    t_sec: float
    wind_gust_xz: tuple[float, float]
    canopy_sway_xz: np.ndarray          # (N_trees, 2) crown-tip elastic sway displacement [m]
    wave_disp_y: np.ndarray | None      # (ny, nx) time-evolving water surface elevation [m]
    surf_foam: np.ndarray | None        # (ny, nx) time-evolving breaking surf foam [0..1]
    surface_wetness: np.ndarray         # (ny, nx) evaporating moisture field [0..1]
    surface_roughness: np.ndarray       # (ny, nx) moisture-coupled effective PBR roughness


def simulate_temporal_dynamics(
    bed_m: np.ndarray,
    dx: float,
    *,
    tree_heights_m: np.ndarray | None = None,
    tree_dbh_m: np.ndarray | None = None,
    tree_xy: np.ndarray | None = None,
    mean_wind_xz: tuple[float, float] = (5.5, 1.5),
    init_wetness: np.ndarray | None = None,
    dry_roughness: np.ndarray | None = None,
    sea_level_m: float | None = None,
    solar_wm2: float = 650.0,
    n_frames: int = 12,
    dt_sec: float = 0.5,
    evap_dt_hours: float = 0.25,
    seed: int = 2027,
) -> list[TemporalFrameState]:
    """Generate a physically coupled temporal sequence of wind sway, advected waves & wet-to-dry evaporation."""
    H = np.asarray(bed_m, dtype=np.float32)
    ny, nx = H.shape
    rng = np.random.default_rng(int(seed) + 331)

    n_trees = 0 if tree_heights_m is None else len(tree_heights_m)
    th = np.asarray(tree_heights_m, dtype=np.float32) if n_trees else np.zeros(0, np.float32)
    td = np.asarray(tree_dbh_m, dtype=np.float32) if (tree_dbh_m is not None and n_trees) else np.maximum(th * 0.04, 0.08)
    txy = np.asarray(tree_xy, dtype=np.float32) if (tree_xy is not None and n_trees) else np.zeros((n_trees, 2), np.float32)

    # Natural first-mode cantilever eigenfrequency f_n ~ 0.85 * (DBH / H^2) * sqrt(E / rho) (Hz)
    if n_trees > 0:
        omega_n = 2.0 * math.pi * np.clip(0.35 * (td / np.maximum(th * th, 1.0)) * 38.0, 0.18, 2.4)
        stiff_k = np.maximum(td ** 4 / np.maximum(th ** 3, 1.0), 1e-5)
    else:
        omega_n = np.zeros(0, np.float32)
        stiff_k = np.ones(0, np.float32)

    # Multi-frequency turbulent gust modes (Davenport-like wind spectrum)
    gust_freqs = np.array([0.14, 0.31, 0.67, 1.23], dtype=np.float32)
    gust_amps = np.array([0.42, 0.26, 0.14, 0.07], dtype=np.float32)
    gust_phases = rng.uniform(0.0, 2.0 * math.pi, size=(2, len(gust_freqs))).astype(np.float32)
    w_mean = np.array([float(mean_wind_xz[0]), float(mean_wind_xz[1])], dtype=np.float32)
    w_mag = max(float(np.linalg.norm(w_mean)), 0.5)

    # 2nd-order damped oscillator state per tree: x'' + 2*zeta*wn*x' + wn^2*x = F_wind(t) / m_eff
    sway_pos = np.zeros((n_trees, 2), dtype=np.float32)
    sway_vel = np.zeros((n_trees, 2), dtype=np.float32)
    zeta = 0.22  # aerodynamic + structural foliage damping ratio

    wet = (
        np.clip(np.asarray(init_wetness, dtype=np.float32), 0.0, 1.0).copy()
        if init_wetness is not None
        else np.full((ny, nx), 0.65, dtype=np.float32)
    )
    rgh_dry = (
        np.clip(np.asarray(dry_roughness, dtype=np.float32), 0.04, 0.98)
        if dry_roughness is not None
        else np.full((ny, nx), 0.78, dtype=np.float32)
    )

    frames: list[TemporalFrameState] = []
    sub_n = 8
    sub_dt = float(dt_sec) / sub_n

    # Penman-Monteith-inspired evaporation rate per hour driven by solar + wind speed
    evap_rate_hr = (0.04 + 0.14 * (float(solar_wm2) / 1000.0) + 0.015 * w_mag)

    for fi in range(max(1, int(n_frames))):
        t_cur = fi * float(dt_sec)
        # Integrate tree elastic sway across substeps for unconditionally crisp damped dynamics
        gust_cur = w_mean.copy()
        for si in range(sub_n):
            t_s = t_cur + si * sub_dt
            g_mod = np.array([
                float(np.sum(gust_amps * np.sin(2.0 * math.pi * gust_freqs * t_s + gust_phases[0]))),
                float(np.sum(gust_amps * np.sin(2.0 * math.pi * gust_freqs * t_s + gust_phases[1]))),
            ], dtype=np.float32)
            gust_cur = w_mean * (1.0 + 0.55 * g_mod[0]) + np.array([-w_mean[1], w_mean[0]], np.float32) * (0.28 * g_mod[1])
            if n_trees > 0:
                # Spatial gust advection phase lag across trees along mean wind vector
                adv_lag = (txy[:, 0] * w_mean[0] + txy[:, 1] * w_mean[1]) / max(w_mag * w_mag, 1.0)
                loc_mod = 1.0 + 0.35 * np.sin(2.0 * math.pi * 0.28 * (t_s - adv_lag))
                u_loc = gust_cur[None, :] * loc_mod[:, None]
                u_spd = np.linalg.norm(u_loc, axis=-1, keepdims=True)
                # Aerodynamic crown drag force proportional to |u|*u * crown_area
                f_drag = 0.00045 * u_spd * u_loc * (th[:, None] ** 1.4)
                x_eq = np.clip(f_drag / stiff_k[:, None], -th[:, None] * 0.16, th[:, None] * 0.16)
                acc = (omega_n[:, None] ** 2) * (x_eq - sway_pos) - 2.0 * zeta * omega_n[:, None] * sway_vel
                sway_vel = sway_vel + acc * sub_dt
                sway_pos = sway_pos + sway_vel * sub_dt

        wave_disp = None
        surf_foam = None
        if sea_level_m is not None:
            sw = compute_surf_swash_fields(
                H, float(sea_level_m), dx,
                wave_dir_xz=(float(w_mean[0]), float(w_mean[1])),
                offshore_amp_m=float(np.clip(0.18 + 0.04 * w_mag, 0.18, 0.65)),
                t_sec=t_cur,
                seed=seed,
            )
            wave_disp = sw["wave_disp_y"]
            surf_foam = sw["surf_foam"]

        # Moisture-dependent effective PBR roughness (wet darkening & glossy water-film smoothing)
        rgh_eff = np.clip(rgh_dry * (1.0 - 0.62 * (wet ** 1.35)), 0.04, 0.98).astype(np.float32)

        frames.append(TemporalFrameState(
            frame_idx=fi,
            t_sec=t_cur,
            wind_gust_xz=(float(gust_cur[0]), float(gust_cur[1])),
            canopy_sway_xz=sway_pos.copy(),
            wave_disp_y=wave_disp,
            surf_foam=surf_foam,
            surface_wetness=wet.copy(),
            surface_roughness=rgh_eff,
        ))

        # Advance surface evaporation between frames (keeps submerged/coastal pools saturated)
        if sea_level_m is not None:
            submerged = H <= float(sea_level_m) + 0.03
            wet = np.where(submerged, 1.0, wet * math.exp(-evap_rate_hr * float(evap_dt_hours))).astype(np.float32)
        else:
            wet = (wet * math.exp(-evap_rate_hr * float(evap_dt_hours))).astype(np.float32)

    return frames
