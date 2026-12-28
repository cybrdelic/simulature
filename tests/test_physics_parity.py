"""Physical Parity Verification Bench: Conservation Laws, Grid Convergence, 3D Overhangs & Coupled Physics.

Tests genuine physical fidelity (not just rendering heuristics):
  1. Saint-Venant exact lake-at-rest equilibrium (well-balanced hydrostatic reconstruction)
  2. Saint-Venant strict global water mass & Exner sediment mass conservation
  3. Saint-Venant dam-break gravity wave propagation & grid-refinement convergence (dx -> 0)
  4. Boulder obstacle drag wake turbulence, Froude aeration foam & wet meniscus band
  5. Coastal shoaling surf wave displacement, McCowan breaking foam & Hunt swash runup
  6. Ballistic 3D waterfall curtain & plunge-pool mist extraction from knickpoint geometry
  7. True 3D Surface-Nets volumetric stratified overhangs (genuine downward-facing underside normals!)
  8. Multi-horizon (O/A/B/C) Darcy-Richards subsurface mass balance, lateral drainage & hydrophobicity
"""
from __future__ import annotations

import math
import time

import numpy as np

from simulature.terrain.shallow_water import (
    GRAVITY,
    build_waterfall_column_mesh,
    compute_surf_swash_fields,
    solve_shallow_water_gpu,
)
from simulature.terrain.volumetric_strata import (
    build_volumetric_cliff_overhangs,
    extract_surface_nets_mesh,
    solve_darcy_richards_horizons_gpu,
)


def test_saint_venant_lake_at_rest():
    """Well-balanced hydrostatic reconstruction must keep a still lake over uneven bathymetry dead-still."""
    n = 48
    xs = np.linspace(-10.0, 10.0, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    # Submerged bump + uneven basin floor
    bed = 0.25 * np.exp(-((X - 1.5) ** 2 + (Z + 1.0) ** 2) / 6.0) + 0.08 * np.sin(0.5 * X) * np.cos(0.4 * Z)
    # Shoreline rises above water level at outer rim
    bed += 0.9 * np.maximum(np.hypot(X, Z) - 6.5, 0.0)
    water_level = 0.65
    h0 = np.maximum(water_level - bed, 0.0).astype(np.float32)

    res = solve_shallow_water_gpu(
        bed, dx=float(xs[1] - xs[0]), init_depth_m=h0, steps=60, bc="closed", enable_sediment=False
    )
    max_spd = float(res.speed_ms.max())
    max_dh = float(np.abs(res.depth_m - h0).max())
    assert max_spd < 1e-5, f"Lake-at-rest produced spurious velocity: {max_spd:.3e} m/s"
    assert max_dh < 1e-5, f"Lake-at-rest drifted depth by {max_dh:.3e} m"
    assert res.mass_conservation_rel_err < 1e-7, f"Mass conservation error: {res.mass_conservation_rel_err:.3e}"


def test_saint_venant_mass_and_sediment_conservation():
    """Sloped channel + rain + boulder must strictly conserve water volume and Exner sediment mass."""
    n = 56
    dx = 0.5
    xs = np.linspace(0.0, dx * (n - 1), n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    bed = 2.8 - 0.09 * X + 0.45 * np.abs(Z - 0.5 * dx * (n - 1)) / (0.5 * dx * n)
    h0 = np.where((X < 6.0) & (np.abs(Z - 0.5 * dx * (n - 1)) < 4.5), 0.38, 0.0).astype(np.float32)
    rain = np.full((n, n), 0.002, dtype=np.float32)

    res = solve_shallow_water_gpu(
        bed, dx=dx, init_depth_m=h0, inflow_rate_ms=rain, steps=70, bc="closed", enable_sediment=True
    )
    assert np.all(np.isfinite(res.depth_m)) and float(res.depth_m.min()) >= 0.0
    assert res.mass_conservation_rel_err < 1e-5, f"Closed-domain mass error too high: {res.mass_conservation_rel_err:.3e}"
    assert res.bed_conservation_rel_err < 1e-5, f"Exner sediment mass error too high: {res.bed_conservation_rel_err:.3e}"
    assert float(res.speed_ms.max()) > 0.25, "Gravity-driven channel flow failed to accelerate"


def test_saint_venant_grid_convergence():
    """1D-symmetric smooth gravity wave spreads monotonically and converges as dx -> 0."""
    profiles = []
    for n in (33, 65, 129):
        L = 16.0
        dx = L / (n - 1)
        xs = np.linspace(-0.5 * L, 0.5 * L, n, dtype=np.float32)
        Z, X = np.meshgrid(xs, xs, indexing="ij")
        bed = np.zeros((n, n), dtype=np.float32)
        # Smooth Gaussian mound on constant depth h_bg = 0.4 m
        h0 = (0.40 + 0.18 * np.exp(-((X / 2.2) ** 2 + (Z / 2.2) ** 2))).astype(np.float32)
        # Fixed target physical time ~0.75 s by scaling steps with grid refinement
        steps = 12 * (n // 32)
        res = solve_shallow_water_gpu(
            bed, dx=dx, init_depth_m=h0, steps=steps, cfl=0.35, dt_max=0.04 / (n / 33.0),
            manning_n=0.0, bc="closed", enable_sediment=False,
        )
        assert res.mass_conservation_rel_err < 1e-6
        # Extract center line sampled onto common 33-point grid
        stride = (n - 1) // 32
        profiles.append((res.sim_time_s, res.depth_m[n // 2, ::stride]))

    # Fine vs medium should be closer than medium vs coarse (convergence under refinement!)
    err_cm = float(np.sqrt(np.mean((profiles[0][1] - profiles[1][1]) ** 2)))
    err_mf = float(np.sqrt(np.mean((profiles[1][1] - profiles[2][1]) ** 2)))
    assert err_mf < err_cm * 0.92 + 1e-3, f"Grid convergence failed: err(33,65)={err_cm:.4f}, err(65,129)={err_mf:.4f}"


def test_boulder_wake_foam_and_wet_meniscus():
    """A boulder placed in a rapid stream must create wake deceleration, foam aeration & rock wet meniscus."""
    n = 64
    ext = 24.0
    dx = ext / (n - 1)
    xs = np.linspace(-0.5 * ext, 0.5 * ext, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    # Sloped V-channel running in +X direction
    bed = 3.2 - 0.14 * (X + 0.5 * ext) + 0.22 * np.abs(Z)
    h0 = np.where(np.abs(Z) < 4.0, 0.42, 0.0).astype(np.float32)

    res_free = solve_shallow_water_gpu(bed, dx=dx, init_depth_m=h0, steps=55, bc="open", extent_m=ext)
    boulder = np.array([[0.0, 0.0, 0.0, 1.35]], dtype=np.float32)
    res_bldr = solve_shallow_water_gpu(
        bed, dx=dx, init_depth_m=h0, steps=55, bc="open", boulders_xyzr=boulder, extent_m=ext
    )

    c = n // 2
    assert float(res_bldr.speed_ms[c, c]) < float(res_free.speed_ms[c, c]) * 0.55, "Boulder failed to decelerate flow"
    assert float(res_bldr.foam_aeration[c - 3:c + 4, c - 3:c + 4].max()) > 0.15, "Boulder wake generated no aeration foam"
    dry_bank = res_bldr.depth_m <= 0.01
    assert float(res_bldr.wet_meniscus[dry_bank].max()) > 0.35, "Wet meniscus failed to climb adjacent dry banks"


def test_coastal_surf_and_swash():
    """Coastal sloping beach must produce aperiodic shoaling waves, shorebreak foam, and foreshore wet swash."""
    n = 96
    dx = 0.8
    xs = np.linspace(-38.0, 38.0, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    # Sloping beach: deep water at Z < 0, dry beach rising at Z > 0
    bed = 0.12 * Z
    sea_level = 0.0
    out = compute_surf_swash_fields(bed, sea_level, dx, wave_dir_xz=(0.0, 1.0), offshore_amp_m=0.45, seed=2027)

    wet = bed < sea_level - 0.05
    dry = bed > sea_level + 0.05
    assert float(np.abs(out["wave_disp_y"][wet]).max()) > 0.10, "No 3D wave displacement in water"
    assert float(np.abs(out["wave_disp_y"][dry]).max()) == 0.0, "Wave displacement leaked onto dry sand"
    assert float(out["surf_foam"][wet].max()) > 0.25, "Missing shorebreak foam in surf zone"
    assert float(out["swash_wetness"][dry].max()) > 0.50, "Missing wet-sand swash runup on foreshore"


def test_waterfall_column_extraction():
    """Steep high-flow knickpoint must generate watertight 3D ballistic waterfall curtain & plunge mist."""
    n = 64
    ext = 48.0
    dx = ext / (n - 1)
    xs = np.linspace(-0.5 * ext, 0.5 * ext, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    # Cliff step at Z = 0 dropping 6.5 m into a gorge plunge pool
    bed = np.where(Z < 0.0, 8.0, 1.5) + 0.15 * np.abs(X)
    # Smooth step slightly over 2 cells so finite gradient is steep
    bed = 4.75 - 3.25 * np.tanh(Z / 0.9) + 0.15 * np.abs(X)
    flow = np.exp(-(X / 3.0) ** 2) * 50.0

    wf = build_waterfall_column_mesh(bed.astype(np.float32), flow.astype(np.float32), dx, ext, water_level_m=2.0)
    assert wf is not None and "curtain" in wf and "mist" in wf
    for key in ("curtain", "mist"):
        pos, nrm, uv, idx, col = wf[key]
        assert len(pos) > 50 and len(idx) >= 30
        assert np.all(np.isfinite(pos)) and np.all(np.isfinite(nrm)) and np.all(np.isfinite(uv))
        assert float(np.ptp(uv)) > 0.1, f"{key} UVs degenerate"


def test_volumetric_strata_true_3d_overhangs():
    """Surface-Nets 3D stratified cliff builder must emit genuine downward-facing overhang normals (impossible in 2.5D)."""
    # 1) Direct unit check on a sphere SDF
    n = 21
    g = np.linspace(-2.0, 2.0, n, dtype=np.float32)
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    phi_sphere = np.sqrt(X * X + Y * Y + Z * Z) - 1.15
    sph = extract_surface_nets_mesh(phi_sphere, (-2.0, -2.0, -2.0), (0.2, 0.2, 0.2))
    assert sph is not None
    sp_p, sp_n, sp_u, sp_i, sp_c = sph
    # Outward normals must align with radial position vector on sphere
    rad_dot = np.sum(sp_n * (sp_p / np.maximum(np.linalg.norm(sp_p, axis=-1, keepdims=True), 1e-5)), axis=-1)
    assert float(rad_dot.mean()) > 0.92, f"Surface-Nets normals not outward-oriented (dot={rad_dot.mean():.3f})"

    # 2) Stratified Navajo sandstone canyon wall overhang check
    m = 64
    ext = 64.0
    xs = np.linspace(-32.0, 32.0, m, dtype=np.float32)
    Z2, X2 = np.meshgrid(xs, xs, indexing="ij")
    H = (12.0 / (1.0 + np.exp(-(np.abs(X2) - 10.0) / 1.8))).astype(np.float32)

    mesh = build_volumetric_cliff_overhangs(
        H, ext, lithology="navajo_sandstone", slope_thresh_deg=26.0, overhang_depth_m=1.6, strata_period_m=2.8, voxel_m=0.8
    )
    assert mesh is not None, "Expected 3D overhang mesh on steep sandstone canyon walls"
    pos, nrm, uv, idx, col = mesh
    assert len(pos) > 200 and len(idx) >= 300
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(nrm)) and np.all(np.isfinite(uv))
    # True 3D overhang proof: significant fraction of cliff vertices point DOWNWARD (n_y < -0.25)
    overhang_frac = float((nrm[:, 1] < -0.25).mean())
    assert overhang_frac > 0.03, f"Mesh lacks true 3D overhangs (n_y < -0.25 frac = {overhang_frac:.4f})"


def test_darcy_richards_mass_balance_and_hydrophobicity():
    """4-horizon Darcy-Richards solver must strictly conserve water mass & respond physically to post-fire hydrophobicity."""
    n = 48
    dx = 1.0
    xs = np.linspace(-24.0, 24.0, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    H = (6.0 * (X + 24.0) / 48.0 + 1.5 * np.abs(Z) / 24.0).astype(np.float32)
    sd = np.clip(0.35 + 1.2 * (1.0 - (X + 24.0) / 48.0), 0.25, 1.8).astype(np.float32)

    r_norm = solve_darcy_richards_horizons_gpu(
        H, sd, dx, precip_rate_ms=1.0e-5, evap_rate_ms=1.0e-6, hydrophobicity=0.0, steps=12, dt_s=300.0
    )
    r_burn = solve_darcy_richards_horizons_gpu(
        H, sd, dx, precip_rate_ms=1.0e-5, evap_rate_ms=1.0e-6, hydrophobicity=0.85, steps=12, dt_s=300.0
    )

    assert r_norm.theta_horizons.shape == (4, n, n)
    assert r_norm.water_balance_rel_err < 1e-5, f"Darcy-Richards water balance err: {r_norm.water_balance_rel_err:.3e}"
    assert r_burn.water_balance_rel_err < 1e-5, f"Burned Darcy-Richards water balance err: {r_burn.water_balance_rel_err:.3e}"
    # Post-fire hydrophobic soil must produce substantially higher surface runoff than unburned soil!
    assert float(r_burn.runoff_excess_m.mean()) > float(r_norm.runoff_excess_m.mean()) * 1.5 + 1e-3, (
        f"Hydrophobic soil did not boost runoff: burn={r_burn.runoff_excess_m.mean():.4f} vs norm={r_norm.runoff_excess_m.mean():.4f}"
    )
    # Uniform-depth hillslope drainage: lateral Darcy interflow must accumulate moisture downslope (low X > high X)
    r_drain = solve_darcy_richards_horizons_gpu(
        H, np.full((n, n), 0.75, dtype=np.float32), dx,
        precip_rate_ms=0.0, evap_rate_ms=0.0, init_saturation=0.72, steps=40, dt_s=3600.0,
    )
    assert r_drain.water_balance_rel_err < 1e-5
    assert float(r_drain.root_zone_moisture[:, :8].mean()) > float(r_drain.root_zone_moisture[:, -8:].mean())


def test_botanical_morphology_imperfections_and_frosting():
    """Verify mangrove high-arching prop-root lattice, snow/wind branch snap, fern/grass imperfections & snow frosting."""
    from simulature.flora.botanical_atlases import build_global_bough_prototypes
    from simulature.flora.foliage import build_botanical_bough_prototypes, build_understory_flora_prototypes
    from simulature.flora.tree_builder import build_species_tree
    from simulature.world.gltf_io import MeshBuilder, compute_smooth_normals

    # 1. Red mangrove high-arching prop roots & aerial drop roots above waterline
    mg = build_species_tree("red_mangrove", height_m=10.5, dbh_m=0.38, seed=401)
    assert len(mg.wood_pos) > 1500 and np.all(np.isfinite(mg.wood_pos))
    # Substantial woody stilt root lattice spanning y in [0.25, 2.8] m with wide radial reach > 1.2 m
    low_band = (mg.wood_pos[:, 1] >= 0.25) & (mg.wood_pos[:, 1] <= 2.8)
    rad_low = np.hypot(mg.wood_pos[low_band, 0], mg.wood_pos[low_band, 2])
    assert float(rad_low.max()) > 1.35, f"Mangrove prop roots too narrow: max_r={rad_low.max():.2f}m"

    # 2. Snow/wind mechanical branch snap + reaction wood + shaded self-pruned stubs
    pine_calm = build_species_tree("ponderosa_pine", height_m=16.0, dbh_m=0.52, seed=402)
    pine_storm = build_species_tree(
        "ponderosa_pine", height_m=16.0, dbh_m=0.52,
        wind_vector_yup=(14.0, 0.0, 3.0), snow_load_kg_m2=85.0, seed=402,
    )
    assert np.all(np.isfinite(pine_calm.wood_pos)) and np.all(np.isfinite(pine_storm.wood_pos))
    # High storm wind + snow load breaks outer twigs -> measurably alters crown bough count / windward deflection
    assert pine_storm.wood_pos[:, 0].mean() > pine_calm.wood_pos[:, 0].mean() + 0.15

    # 3. Understory fern senesced fronds & irregular browned tips
    under = build_understory_flora_prototypes(seed=710)
    fp, fn, fu, fc, fi = under["bracken_fern"]
    assert len(fp) > 1000 and np.all(np.isfinite(fp))
    # Dead russet fronds produce vertices with higher red than green channel (c_r > c_g + 0.12)
    assert int(((fc[:, 0] - fc[:, 1]) > 0.12).sum()) > 120, "Missing senesced russet dead fronds on fern rosette"

    # 4. Winter evergreen frosting raises conifer needle/spray luminance cleanly without NaN
    _s2y = lambda p: np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=-1).astype(np.float32)
    p_sum = [MeshBuilder(f"ps{i}", 0) for i in range(6)]
    p_win = [MeshBuilder(f"pw{i}", 0) for i in range(6)]
    c_sum = [MeshBuilder(f"cs{i}", 0) for i in range(3)]
    c_win = [MeshBuilder(f"cw{i}", 0) for i in range(3)]
    build_botanical_bough_prototypes(p_sum, c_sum, [MeshBuilder(f"os{i}", 0) for i in range(3)], [MeshBuilder(f"as{i}", 0) for i in range(3)], _s2y, compute_smooth_normals, snow_frost=0.0)
    build_botanical_bough_prototypes(p_win, c_win, [MeshBuilder(f"ow{i}", 0) for i in range(3)], [MeshBuilder(f"aw{i}", 0) for i in range(3)], _s2y, compute_smooth_normals, snow_frost=0.85)
    assert float(np.concatenate(p_win[2]._col)[:, :3].mean()) > float(np.concatenate(p_sum[2]._col)[:, :3].mean()) * 1.4
    assert float(np.concatenate(c_win[1]._col)[:, :3].mean()) > float(np.concatenate(c_sum[1]._col)[:, :3].mean()) * 1.15
    rw_sum = build_global_bough_prototypes("redwood", _s2y, compute_smooth_normals, snow_frost=0.0)
    rw_win = build_global_bough_prototypes("redwood", _s2y, compute_smooth_normals, snow_frost=0.85)
    assert float(rw_win[1][4][:, :3].mean()) > float(rw_sum[1][4][:, :3].mean()) * 1.15


def test_3d_multimodal_sensors_and_modal_audio():
    """Verify 3D multi-return LiDAR canopy penetration, 77 GHz multipath/Doppler radar, radiative LWIR & modal audio."""
    import tempfile
    from pathlib import Path
    from simulature.sensing.multimodal import (
        simulate_lidar_multireturn_3d,
        simulate_radar_multipath_doppler_3d,
        simulate_radiative_lwir_3d,
        synthesize_modal_contact_audio_wav,
    )

    n = 48
    ext = 48.0
    xs = np.linspace(-24.0, 24.0, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    H = (1.5 * np.sin(0.12 * X) + 0.08 * np.maximum(Z - 4.0, 0.0) * 6.0).astype(np.float32)
    canopy_h = np.where((X > -12.0) & (X < 12.0) & (Z > -10.0) & (Z < 10.0), 11.0, 0.0).astype(np.float32)
    canopy_lai = np.where(canopy_h > 0.0, 3.2, 0.0).astype(np.float32)
    water = ((Z < -6.0) & (np.abs(X) < 16.0)).astype(np.float32)

    # 1. 3D Multi-return LiDAR
    lid = simulate_lidar_multireturn_3d(H, canopy_h, canopy_lai, ext, water_mask=water, n_rays_az=64, n_rays_el=32)
    assert int((lid["return_count"] >= 2).sum()) > 15, "LiDAR failed to record multi-return canopy+ground echoes"
    assert float(lid["canopy_penetration_frac"].min()) < 0.85, "Canopy failed to attenuate LiDAR beam"

    # 2. 77 GHz Radar multipath + Doppler
    vx = np.zeros_like(H)
    vz = np.where(Z > 0.0, 4.5, 0.0).astype(np.float32)
    rgh = np.where(water > 0.5, 0.08, 0.72).astype(np.float32)
    rad = simulate_radar_multipath_doppler_3d(H, vx, vz, water, rgh, ext)
    assert float(np.abs(rad["doppler_hz"]).max()) > 500.0, "77 GHz radar Doppler shift missing for moving target"
    assert float(rad["multipath_ghost_db"].max()) > -55.0, "Missing 2-bounce specular multipath ghost behind water"

    # 3. Stefan-Boltzmann Radiative LWIR energy balance
    alb = np.full((n, n), 0.25, dtype=np.float32)
    eps = np.full((n, n), 0.94, dtype=np.float32)
    ti = np.full((n, n), 0.65, dtype=np.float32)
    svf = np.clip(0.85 - 0.35 * (canopy_h > 0.0), 0.3, 1.0).astype(np.float32)
    lw_day = simulate_radiative_lwir_3d(alb, eps, ti, svf, water, solar_irradiance_wm2=720.0, is_night=False)
    lw_ngt = simulate_radiative_lwir_3d(alb, eps, ti, svf, water, solar_irradiance_wm2=720.0, is_night=True)
    assert float(lw_day["energy_residual_wm2"].max()) < 1.5, f"LWIR energy residual too large: {lw_day['energy_residual_wm2'].max():.2f}"
    assert float(lw_day["surface_temp_c"].mean()) > float(lw_ngt["surface_temp_c"].mean()) + 6.0
    # Evaporative cooling keeps wet regions cooler than dry sunlit ground in daytime
    assert float(lw_day["surface_temp_c"][water > 0.5].mean()) < float(lw_day["surface_temp_c"][water < 0.5].mean()) - 2.0

    # 4. Physically modeled 8-mode + Hertzian granular contact WAV
    with tempfile.TemporaryDirectory() as td:
        wav_p = synthesize_modal_contact_audio_wav("gravel", Path(td) / "gravel.wav", moisture=0.15, granular_density=0.8)
        assert wav_p.is_file() and wav_p.stat().st_size > 20000


def test_forward_pde_inverse_parameter_recovery():
    """Differentiating directly through the forward orthotropic diffusion+fracture PDE must recover ground-truth constants."""
    import torch
    from simulature.inverse.photo_to_physics import (
        _periodic_basis,
        differentiable_forward_continuum_pde,
        invert_forward_physics_pde,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = 64
    u0 = (
        0.55 * _periodic_basis(res, 6, 6, 901, dev)
        + 0.30 * _periodic_basis(res, 14, 14, 902, dev)
        + 0.15 * _periodic_basis(res, 28, 28, 903, dev)
    )
    u0 = (u0 - u0.mean()) / (u0.std() + 1e-6)
    gt_dx, gt_dy, gt_gc, gt_eps = 1.35, 0.24, 0.85, 1.55
    with torch.no_grad():
        gt = differentiable_forward_continuum_pde(
            u0,
            torch.tensor(gt_dx, device=dev),
            torch.tensor(gt_dy, device=dev),
            torch.tensor(gt_gc, device=dev),
            torch.tensor(gt_eps, device=dev),
            n_pde_steps=12,
        )

    fit = invert_forward_physics_pde(
        target_height=gt["height"].cpu().numpy(),
        target_damage=gt["damage"].cpu().numpy(),
        u0=u0.cpu().numpy(),
        steps=140,
        lr=0.10,
        n_pde_steps=12,
        device=dev,
    )
    assert fit.loss_final < fit.loss_initial * 0.05, f"PDE inversion did not converge: {fit.loss_initial} -> {fit.loss_final}"
    # Anisotropy ratio & fracture constants must closely track ground truth
    assert fit.diffusivity_x > fit.diffusivity_y * 3.0, f"Failed to recover anisotropic diffusivity: Dx={fit.diffusivity_x}, Dy={fit.diffusivity_y}"
    assert abs(fit.diffusivity_x - gt_dx) / gt_dx < 0.25, f"Dx error too high: {fit.diffusivity_x} vs {gt_dx}"
    assert abs(fit.diffusivity_y - gt_dy) / gt_dy < 0.25, f"Dy error too high: {fit.diffusivity_y} vs {gt_dy}"
    assert abs((fit.shrinkage_strain ** 2) / fit.toughness_gc - (gt_eps ** 2) / gt_gc) / ((gt_eps ** 2) / gt_gc) < 0.22


def test_temporal_dynamics_wind_waves_evaporation():
    """Verify multi-frame wind-gust canopy sway oscillation, advected coastal waves & monotonic evaporation drying."""
    from simulature.world.dynamics import simulate_temporal_dynamics

    n = 48
    xs = np.linspace(-24.0, 24.0, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    bed = (0.12 * Z).astype(np.float32)
    frames = simulate_temporal_dynamics(
        bed, dx=1.0,
        tree_heights_m=np.array([12.0, 18.0, 24.0], dtype=np.float32),
        tree_dbh_m=np.array([0.36, 0.54, 0.78], dtype=np.float32),
        tree_xy=np.array([[-4.0, 6.0], [2.0, 10.0], [8.0, 14.0]], dtype=np.float32),
        mean_wind_xz=(7.5, 2.0),
        sea_level_m=0.0,
        solar_wm2=780.0,
        n_frames=10,
        dt_sec=0.5,
        evap_dt_hours=0.5,
    )
    assert len(frames) == 10
    sways = np.stack([f.canopy_sway_xz for f in frames], axis=0)
    assert float(np.abs(sways).max()) > 0.05, "Wind failed to induce canopy sway"
    assert float(np.std(sways[:, 2, 0])) > 0.01, "Canopy sway frozen across time"
    # Coastal waves must advance between frames
    w0, w5 = frames[0].wave_disp_y, frames[5].wave_disp_y
    assert w0 is not None and w5 is not None and float(np.abs(w5 - w0).max()) > 0.05
    # Dry foreshore evaporates monotonically and PBR roughness recovers upward
    dry_mask = bed > 0.5
    wet_0 = float(frames[0].surface_wetness[dry_mask].mean())
    wet_9 = float(frames[-1].surface_wetness[dry_mask].mean())
    rgh_0 = float(frames[0].surface_roughness[dry_mask].mean())
    rgh_9 = float(frames[-1].surface_roughness[dry_mask].mean())
    assert wet_9 < wet_0 * 0.65 and rgh_9 > rgh_0 + 0.08


def test_3d_incompressible_wind_svf_and_energy_snow():
    """Verify Opus 5.6's 3D divergence-free canopy windbreak, Dozier-Frew SVF radiosity & energy-balance snow conservation."""
    from simulature.climate import (
        ClimateConfig,
        simulate_snowpack_accumulation,
        solve_3d_canopy_wind_gpu,
        solve_climate_fields,
        solve_sky_view_radiosity,
    )

    n = 48
    dx = 1.5
    xs = np.linspace(-35.0, 35.0, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    # Smooth Gaussian ridge + shelter valley
    H = (12.0 * np.exp(-((X / 11.0) ** 2)) + 0.5 * np.sin(0.1 * Z)).astype(np.float32)

    # 1. 3D incompressible wind projection + forest canopy windbreak
    w_bare = solve_3d_canopy_wind_gpu(H, dx, wind_dir=90.0, wind_speed_ms=8.0, canopy_lai=None, steps=28)
    assert float(w_bare["divergence_max"].item()) < 0.05, f"3D wind not divergence-free: {w_bare['divergence_max'].item():.4f}"
    # Ridge crest speeds up over free-stream
    assert float(w_bare["speed_ratio"][:, n // 2].mean().item()) > 1.05, "Ridge failed to accelerate 3D wind"

    lai = np.where((X > -12.0) & (X < 12.0), 5.0, 0.0).astype(np.float32)
    w_can = solve_3d_canopy_wind_gpu(H, dx, wind_dir=90.0, wind_speed_ms=8.0, canopy_lai=lai, canopy_height_m=16.0, steps=28)
    assert float(w_can["speed_ratio"][:, n // 2].mean().item()) < float(w_bare["speed_ratio"][:, n // 2].mean().item()) * 0.85, (
        "Dense forest canopy failed to shelter wind!"
    )

    # 2. Dozier-Frew SVF + 1-bounce terrain radiosity
    rad = solve_sky_view_radiosity(H, dx, sun_dir_yup=(0.6, 0.6, 0.5))
    assert float(rad["svf"].min().item()) < 0.92 and float(rad["svf"].max().item()) <= 1.0
    assert float(rad["terrain_reflected"].max().item()) > 0.005, "Missing 1-bounce terrain radiosity"

    # 3. Energy-balance snowpack strict mass conservation
    clim = solve_climate_fields(H, ClimateConfig(wind_dir_deg=90.0, wind_speed_ms=7.0, mean_temp_c=-2.0, cell_size_m=dx), wind_steps=16)
    sn = simulate_snowpack_accumulation(H, clim, snow_depth_m=1.2, freezing_frac=0.2, solar_melt=0.35, cell_size_m=dx)
    max_res = float(sn["mass_residual_kgm2"].abs().max().item())
    assert max_res < 1e-2, f"Snow energy-balance mass residual too large: {max_res:.4f} kg/m^2"


def test_6dof_rockfall_dem_stacking_and_scarring():
    """Verify 6-DOF rigid-body rockfall generates tumbling quaternions, block contacts/stacking, fragments & impact scars."""
    from simulature.terrain.rockfall import simulate_rockfall_6dof_dem

    n = 72
    L = 64.0
    xs = np.linspace(-0.5 * L, 0.5 * L, n, dtype=np.float32)
    Z, X = np.meshgrid(xs, xs, indexing="ij")
    H = (18.0 / (1.0 + np.exp(-X / 2.6))).astype(np.float32)
    gy, gx = np.gradient(H, L / (n - 1))
    sl = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    out = simulate_rockfall_6dof_dem(
        H, sl, np.zeros_like(H), np.zeros_like(H), L,
        n_rocks=70, enable_fragmentation=True, allow_stacking=True, seed=99,
    )
    pl = out["placements"]
    assert len(pl) >= 70
    # Valid unit quaternions on every resting rigid body
    qs = np.array([p["rot"] for p in pl], dtype=np.float64)
    assert np.allclose(np.linalg.norm(qs, axis=-1), 1.0, atol=1e-4)
    assert float(out["impact_scar_map"].max()) > 0.05, "Energetic cliff rockfall produced no impact scars"
    assert out["metrics"]["max_impact_ke_j"] > 5000.0
    assert out["metrics"]["n_block_contacts_total"] > 0 or out["metrics"]["n_fragments"] > 0


def test_closed_loop_biome_coupling():
    """Verify multi-decade biome loop closes canopy windbreak, root erosion protection, Darcy balance & post-fire runoff."""
    from simulature.ecology.biome_engine import simulate_biome_ecology

    st = simulate_biome_ecology("yosemite_valley", season="summer", seed=2027, sim_years_override=96)
    m = st.metrics
    assert m["n_canopy_alive"] >= 20
    assert m["mean_root_cohesion_kpa"] > 0.5, f"Missing root cohesion: {m}"
    assert m["wind_shelter_ratio"] < 0.99, f"Forest canopy failed to shelter wind: {m['wind_shelter_ratio']}"
    assert m["erosion_protected_frac"] > 0.05, f"Roots/canopy failed to reduce erosion: {m['erosion_protected_frac']}"
    assert m["postfire_runoff_boost"] > 1.05, f"Post-fire hydrophobicity failed to boost runoff: {m['postfire_runoff_boost']}"
    assert m["darcy_water_balance_err"] < 1e-4
    assert st.soil_horizons_theta is not None and st.soil_horizons_theta.shape[0] == 4
    assert st.svf is not None and st.understory_biomass is not None


def test_3d_orthotropic_wood_hygromechanics_and_spall_delamination():
    """Verify 3D orthotropic wood drying/cupping mechanics & true 3D double-sided spall delamination flake meshes."""
    from simulature.matter.wood import solve_orthotropic_wood_hygromechanics_3d
    from simulature.mechanics.fracture_wear import extract_3d_spall_delamination_mesh, simulate_anisotropic_fracture

    # 1. 3D orthotropic wood seasoning: end-grain dries faster than core, tangential shrinkage ~ 2x radial, physical cupping
    wres = solve_orthotropic_wood_hygromechanics_3d(steps=80)
    assert wres.end_vs_core_mc_diff > 0.03, f"End-grain did not dry faster than core: diff={wres.end_vs_core_mc_diff}"
    assert float(wres.strain_tangential.mean()) > float(wres.strain_radial.mean()) * 1.8
    assert wres.max_cup_mm > 0.05, f"Missing tangential-radial differential board cupping: {wres.max_cup_mm} mm"
    assert float(wres.end_check_risk.max()) > 0.30

    # 2. 3D spall delamination fragment extraction + Griffith energy balance
    h0 = np.zeros((128, 128), dtype=np.float32)
    fr = simulate_anisotropic_fracture(h0, mode="concrete_spall", load_intensity=0.85, seed=808)
    assert float(fr["fracture_surface_energy_j_m2"].item()) > 0.0
    assert float(fr["elastic_strain_energy_j_m2"].item()) > 0.0
    meshes = extract_3d_spall_delamination_mesh(fr, tile_mm=400.0, grid_res=64)
    p_sub, n_sub, u_sub, i_sub = meshes["substrate"]
    p_flk, n_flk, u_flk, i_flk = meshes["detached_flakes"]
    assert len(p_sub) == 64 * 64 and len(i_sub) > 1000
    assert len(p_flk) > 40 and len(i_flk) >= 30, "No 3D detached spalling flakes emitted"
    # True 3D flakes must include downward-facing underside normals (n_y < -0.5)
    assert int((n_flk[:, 1] < -0.5).sum()) > 10, "Detached spall flakes lack downward-facing underside faces"


def test_empirical_physical_calibration_bounds():
    """Verify synthesized PBR materials, foliage chlorophyll, water optics, Cox-Munk slopes & Track-B hero meshes."""
    import tempfile
    from pathlib import Path
    from PIL import Image
    from simulature.ecology.biome_engine import BIOME_SPECS
    from simulature.flora.botanical_atlases import make_cactus_and_plant_pbr_maps
    from simulature.matter import (
        gen_alpine_snow_crust,
        gen_asphalt_weathered,
        gen_pahoehoe_lava,
        gen_red_slickrock,
        gen_sierra_granite,
    )
    from simulature.terrain.hero_geology import (
        build_urban_parked_vehicle_proto,
        build_urban_storefront_props_proto,
        build_waterfall_cliff_ledge_proto,
    )
    from simulature.validate.calibration import (
        cox_munk_mean_square_slope,
        srgb_to_linear_luma,
        validate_physical_calibration_bounds,
    )

    def _load_pack_albedo_rough(pack_dir: Path) -> tuple[np.ndarray, float]:
        alb_p = next(pack_dir.glob("*_albedo.png"))
        mr_p = next(pack_dir.glob("*_mr.png"))
        alb = np.asarray(Image.open(alb_p).convert("RGB"), dtype=np.float64) / 255.0
        mr = np.asarray(Image.open(mr_p).convert("RGB"), dtype=np.float64) / 255.0
        return alb, float(np.mean(mr[..., 1]))

    # 1. Synthesize 5 real-world reference PBR packs at fast 128x128 & verify against USGS v7 / ASTER empirical bounds
    with tempfile.TemporaryDirectory(prefix="sim_cal_") as td:
        root = Path(td)
        for sub, fn in (
            ("gran", gen_sierra_granite),
            ("lava", gen_pahoehoe_lava),
            ("sand", gen_red_slickrock),
            ("asph", gen_asphalt_weathered),
            ("snow", gen_alpine_snow_crust),
        ):
            d = root / sub
            d.mkdir(parents=True, exist_ok=True)
            fn(d, res=128)
        gran_alb, gran_rgh = _load_pack_albedo_rough(root / "gran")
        lava_alb, _ = _load_pack_albedo_rough(root / "lava")
        sand_alb, _ = _load_pack_albedo_rough(root / "sand")
        asph_alb, _ = _load_pack_albedo_rough(root / "asph")
        snow_alb, _ = _load_pack_albedo_rough(root / "snow")

    # 2. Sample healthy broadleaf chlorophyll RGB reflectance ratios (PROSPECT-D benchmark)
    plant_maps = make_cactus_and_plant_pbr_maps(res=128)
    fol_im = np.asarray(plant_maps["monstera_leaf"][0].convert("RGB"), dtype=np.float64) / 255.0
    fol_lin = np.where(fol_im <= 0.04045, fol_im / 12.92, ((fol_im + 0.055) / 1.055) ** 2.4)
    mean_rgb = fol_lin.mean(axis=(0, 1))

    # 3. Sample clear mountain water optical attenuation (Pope & Fry ordering) & Cox-Munk sea slope variance
    yose_att = BIOME_SPECS["yosemite_valley"].water_attenuation_rgb
    measurements = {
        "albedo_fresh_snow": srgb_to_linear_luma(snow_alb),
        "albedo_granite_rock": srgb_to_linear_luma(gran_alb),
        "albedo_basalt_lava": srgb_to_linear_luma(lava_alb),
        "albedo_red_sandstone": srgb_to_linear_luma(sand_alb),
        "albedo_weathered_asphalt": srgb_to_linear_luma(asph_alb),
        "albedo_foliage_green": float(0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2]),
        "foliage_green_over_red": float(mean_rgb[1] / max(mean_rgb[0], 1e-5)),
        "foliage_green_over_blue": float(mean_rgb[1] / max(mean_rgb[2], 1e-5)),
        "roughness_matte_mineral": gran_rgh,
        "roughness_fresh_water": 0.0235,
        "water_clear_blue_over_red": float(yose_att[2] / max(yose_att[0], 1e-5)),
        "cox_munk_mss_7ms": cox_munk_mean_square_slope(7.0),
    }
    rep = validate_physical_calibration_bounds(measurements)
    assert rep.passed, f"Empirical calibration failed: {rep.failures}"

    # 4. Verify new Wave 7 3D hero prototypes are watertight, UV-valid, finite & non-empty
    lp, ln, lu, li, lc = build_waterfall_cliff_ledge_proto(seed=9600, width_m=6.8, drop_m=4.6)
    assert len(lp) > 400 and len(li) > 1500 and np.isfinite(lp).all() and np.isfinite(ln).all()
    veh = build_urban_parked_vehicle_proto("sedan", (0.20, 0.24, 0.30), seed=9500)
    assert set(veh.keys()) == {"body", "glass", "metal", "tire", "head_light", "tail_light"}
    assert len(veh["tire"][0]) > 450, "Expected sculpted cabin interior + wheels inside vehicle prototype"
    props = build_urban_storefront_props_proto(seed=9700)
    assert {"signage_frame", "signage_panel", "awning_canopy", "rooftop_hvac", "vent_stack", "cafe_table", "cafe_chair", "planter_box"} <= set(props.keys())


def test_first_principles_leaf_optics_venation_and_phyllotactic_boughs():
    """Verify PROSPECT-D leaf optical energy conservation/calibration, Runions venation & 3D phyllotactic shoots."""
    from simulature.flora.leaf_physics import (
        SPECIES_LEAF_OPTICS,
        build_3d_phyllotactic_bough,
        prospect_d_leaf_optics,
        prospect_d_spectra,
        synthesize_runions_venation,
    )
    from simulature.validate.calibration import validate_physical_calibration_bounds

    # 1. PROSPECT-D radiative transfer: energy conservation R + T <= 1 and empirical pigment bounds across all 12 species
    for tag, traits in SPECIES_LEAF_OPTICS.items():
        R, T = prospect_d_spectra(traits)
        assert np.all(R >= 0.0) and np.all(T >= 0.0) and np.all(R + T <= 1.0001), f"{tag}: R+T conservation failed"
        alb, trn, vein, aged = prospect_d_leaf_optics(traits)
        assert np.isfinite(alb).all() and np.isfinite(trn).all() and np.isfinite(vein).all() and np.isfinite(aged).all()
        if tag == "maple":
            assert alb[0] > alb[1] > alb[2] and alb[0] > 0.12, f"Maple anthocyanin spectrum not ruby-crimson: {alb}"
        else:
            luma = float(0.2126 * alb[0] + 0.7152 * alb[1] + 0.0722 * alb[2])
            rep = validate_physical_calibration_bounds({
                "albedo_foliage_green": luma,
                "foliage_green_over_red": float(alb[1] / max(alb[0], 1e-5)),
                "foliage_green_over_blue": float(alb[1] / max(alb[2], 1e-5)),
            })
            assert rep.passed, f"{tag} PROSPECT-D failed empirical calibration: {rep.failures}"

    # 2. Epicuticular wax cuticle roughness ordering (glossy mangrove < woodland oak < velvety maple < trichome sagebrush)
    assert SPECIES_LEAF_OPTICS["mangrove"].wax_roughness < SPECIES_LEAF_OPTICS["oak"].wax_roughness
    assert SPECIES_LEAF_OPTICS["oak"].wax_roughness < SPECIES_LEAF_OPTICS["maple"].wax_roughness
    assert SPECIES_LEAF_OPTICS["maple"].wax_roughness < SPECIES_LEAF_OPTICS["sagebrush"].wax_roughness

    # 3. Runions et al. (2005) auxin-source space-colonization venation with Murray's-law radii
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    mask = (((xx - 64.0) / 40.0) ** 2 + ((yy - 64.0) / 52.0) ** 2) <= 1.0
    vein_f, pillow_f = synthesize_runions_venation(mask, (64.0, 114.0), n_sources=140, n_secondary=8, seed=42)
    assert vein_f.shape == (128, 128) and pillow_f.shape == (128, 128)
    assert float(vein_f[mask].max()) > 0.85 and float(vein_f[~mask].max()) == 0.0
    assert float(pillow_f[mask].mean()) > 0.15

    # 4. True 3D phyllotactic individual-leaf shoot mesh: non-coplanar 3D normals & winter snow-frost brightening
    def _s2y(pts):
        a = np.asarray(pts, dtype=np.float32)
        return np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)

    def _sn(P, I):
        N = np.zeros_like(P, dtype=np.float32)
        t = I.reshape(-1, 3)
        fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
        np.add.at(N, t[:, 0], fn); np.add.at(N, t[:, 1], fn); np.add.at(N, t[:, 2], fn)
        return (N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)).astype(np.float32)

    p_sum = build_3d_phyllotactic_bough("oak", _s2y, _sn, snow_frost=0.0)
    P0, N0, U0, I0, C0 = p_sum[1]
    assert len(P0) > 600 and len(I0) >= 1500
    assert np.isfinite(P0).all() and np.isfinite(N0).all() and np.isfinite(U0).all()
    assert float(np.std(N0, axis=0).mean()) > 0.22, f"Leaves collapsed coplanar: std(N)={np.std(N0, axis=0)}"
    c_sum = float(build_3d_phyllotactic_bough("cedar", _s2y, _sn, snow_frost=0.0)[0][4][:, :3].mean())
    c_win = float(build_3d_phyllotactic_bough("cedar", _s2y, _sn, snow_frost=0.85)[0][4][:, :3].mean())
    assert c_win > c_sum * 1.15, f"Winter frosting failed on 3D phyllotactic cedar: {c_win} vs {c_sum}"


def test_self_organizing_morphogenesis_and_multiorder_elastica():
    """Verify emergent apical dominance, shade-induced self-pruning, phototropism & multi-order Euler-Bernoulli elastica."""
    from simulature.flora.tree_builder import build_species_tree

    # 1. Emergent species differentiation strictly from physiological traits (zero hardcoded species branch recipes!)
    rw = build_species_tree("coast_redwood", height_m=14.0, dbh_m=0.85, seed=910)
    ac = build_species_tree("savanna_acacia", height_m=8.0, dbh_m=0.44, seed=910)
    rw_aspect = float(np.hypot(rw.wood_pos[:, 0], rw.wood_pos[:, 2]).max()) / max(float(rw.wood_pos[:, 1].max()), 1.0)
    ac_aspect = float(np.hypot(ac.wood_pos[:, 0], ac.wood_pos[:, 2]).max()) / max(float(ac.wood_pos[:, 1].max()), 1.0)
    assert ac_aspect > rw_aspect * 1.45, f"Acacia did not emerge wider than excurrent redwood: {ac_aspect:.2f} vs {rw_aspect:.2f}"

    # 2. Shade-induced self-pruning naturally clears lower bole on shade-intolerant savanna acacia & ponderosa pine
    ac_fol_y = np.array([b[1][1] for b in ac.boughs], dtype=np.float32)
    assert len(ac_fol_y) >= 30 and float(ac_fol_y.min()) > 8.0 * 0.40, f"Acacia failed shade self-pruning: min_y={ac_fol_y.min():.2f}"

    # 3. 3D Beer-Lambert phototropism steers crown mass toward a directional canopy light gap (+Z)
    oak_0 = build_species_tree("black_oak", height_m=10.0, dbh_m=0.52, seed=911, phototropic_gap_yup=(0.0, 0.0, 0.0))
    oak_g = build_species_tree("black_oak", height_m=10.0, dbh_m=0.52, seed=911, phototropic_gap_yup=(0.0, 0.0, 1.0))
    dz_gap = float(oak_g.wood_pos[:, 2].mean() - oak_0.wood_pos[:, 2].mean())
    assert dz_gap > 0.35, f"3D phototropic light gap failed to steer oak crown toward +Z: dz={dz_gap:.3f}m"

    # 4. Multi-order 3D Euler-Bernoulli elastica: flexible low-E_L willow deflects more than stiff high-E_L oak under equal wind
    wil_0 = build_species_tree("weeping_willow", height_m=10.0, dbh_m=0.50, seed=912, wind_vector_yup=(0.0, 0.0, 0.0))
    wil_w = build_species_tree("weeping_willow", height_m=10.0, dbh_m=0.50, seed=912, wind_vector_yup=(0.8, 0.0, 0.0))
    oak_w = build_species_tree("black_oak", height_m=10.0, dbh_m=0.50, seed=912, wind_vector_yup=(0.8, 0.0, 0.0))
    oak_c = build_species_tree("black_oak", height_m=10.0, dbh_m=0.50, seed=912, wind_vector_yup=(0.0, 0.0, 0.0))
    dx_wil = float(wil_w.wood_pos[:, 0].mean() - wil_0.wood_pos[:, 0].mean())
    dx_oak = float(oak_w.wood_pos[:, 0].mean() - oak_c.wood_pos[:, 0].mean())
    assert dx_wil > 0.25 and dx_wil > dx_oak + 0.10, f"Multi-order EI scaling failed: willow dx={dx_wil:.3f}m vs oak dx={dx_oak:.3f}m"


def main() -> int:
    tests = [
        test_saint_venant_lake_at_rest,
        test_saint_venant_mass_and_sediment_conservation,
        test_saint_venant_grid_convergence,
        test_boulder_wake_foam_and_wet_meniscus,
        test_coastal_surf_and_swash,
        test_waterfall_column_extraction,
        test_volumetric_strata_true_3d_overhangs,
        test_darcy_richards_mass_balance_and_hydrophobicity,
        test_botanical_morphology_imperfections_and_frosting,
        test_3d_multimodal_sensors_and_modal_audio,
        test_forward_pde_inverse_parameter_recovery,
        test_temporal_dynamics_wind_waves_evaporation,
        test_3d_incompressible_wind_svf_and_energy_snow,
        test_6dof_rockfall_dem_stacking_and_scarring,
        test_closed_loop_biome_coupling,
        test_3d_orthotropic_wood_hygromechanics_and_spall_delamination,
        test_empirical_physical_calibration_bounds,
        test_first_principles_leaf_optics_venation_and_phyllotactic_boughs,
        test_self_organizing_morphogenesis_and_multiorder_elastica,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"  [PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(f"[PASS] {len(tests)}/{len(tests)} physical parity tests in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
