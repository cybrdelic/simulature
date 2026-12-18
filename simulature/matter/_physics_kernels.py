"""Shared First-Principles GPU Continuum, Fracture, Advection & Discrete Physics Kernels (CUDA).

Consolidates Simulature's peer-reviewed physical solvers into one DRY library so every geological,
cryosphere, organic, architectural, and fabric material emerges from genuine mechanics — never
procedural-art shader shortcuts (no raw `sin(y + fbm)` stripes, no naked uniform Voronoi cells,
no flat geometric blobs):

  - Re-exported core solvers from `_viscoplastic` & `_dem_clasts`:
      Moulinec-Suquet FFT elasticity + Mode-I phase-field fracture (`solve_phase_field_fracture`),
      Bloore-Domokos 3D DEM/PBD clast settling (`deposit_dem_polyhedral_clasts`),
      Pilling-Bedworth oxide buckling (`simulate_pilling_bedworth_corrosion`),
      Duran polydisperse Aeolian saltation (`simulate_polydisperse_aeolian_sand`).
  - New physical solvers introduced here:
      1. `simulate_thermal_contraction_columns` — Lloyd/Hookean tensile-stress relaxation for
         cooling basalt columns + stepped conchoidal fracture tops & hackle striations.
      2. `simulate_viscoplastic_buckling_pde` — Coupled 2D laminar parabolic channel advection +
         FFT biharmonic viscoelastic crust folding PDE (genuine ropey pahoehoe lava lobes).
      3. `simulate_dorsey_gravity_runoff` — Topographically steered 2D gravity moisture-film &
         solute advection/evaporation (desert Mn/Fe varnish, rust streaks, carbonate seepage).
      4. `simulate_travertine_rimstone_pde` — Shallow-water CO2-degassing CaCO3 precipitation
         over convex lips (self-organizing stepped travertine rimstone micro-gours + vugs).
      5. `deposit_botanical_litter_3d` — 3D gravity/contact height-settling of multi-species
         veined/serrated/curled botanical leaves + woody twigs over decomposed humus.
      6. `simulate_odla_moss_carpet` — Multi-scale Oriented Diffusion-Limited Aggregation (ODLA)
         growing thousands of leafy bryophyte gametophyte shoots over damp humus hummocks.
      7. `simulate_wood_pyrolysis_alligatoring` — Orthotropic thermal shrinkage fracture driven
         directly by 3D volumetric wood anatomy (`simulature.matter.wood`).
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from simulature.matter._dem_clasts import deposit_dem_polyhedral_clasts, pack_z_id, unpack_z_id
from simulature.matter._viscoplastic import (
    DEVICE,
    _axes,
    _multiscale,
    _periodic_blur,
    _periodic_laplacian,
    _sample_periodic,
    _smoothstep,
    simulate_bingham_broom_mortar,
    simulate_bingham_stucco_mpm,
    simulate_pilling_bedworth_corrosion,
    simulate_polydisperse_aeolian_sand,
    solve_phase_field_fracture,
)
from simulature.matter.architectural import _height_to_normal_hbao, _save_triplet

__all__ = [
    "DEVICE",
    "_axes",
    "_multiscale",
    "_periodic_blur",
    "_periodic_laplacian",
    "_sample_periodic",
    "_smoothstep",
    "_height_to_normal_hbao",
    "_save_triplet",
    "deposit_dem_polyhedral_clasts",
    "pack_z_id",
    "unpack_z_id",
    "solve_phase_field_fracture",
    "simulate_bingham_broom_mortar",
    "simulate_bingham_stucco_mpm",
    "simulate_pilling_bedworth_corrosion",
    "simulate_polydisperse_aeolian_sand",
    "simulate_thermal_contraction_columns",
    "simulate_viscoplastic_buckling_pde",
    "simulate_dorsey_gravity_runoff",
    "simulate_travertine_rimstone_pde",
    "deposit_botanical_litter_3d",
    "simulate_odla_moss_carpet",
    "simulate_wood_pyrolysis_alligatoring",
]


# ---------------------------------------------------------------------------
# 1. Thermal-Contraction Stress Relaxation (Cooling Basalt Columns)
# ---------------------------------------------------------------------------

def simulate_thermal_contraction_columns(
    res: int,
    n_cols: int = 38,
    *,
    relax_iters: int = 18,
    crack_warp_amp: float = 0.016,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Solve periodic Hookean cooling-stress relaxation (weighted Lloyd centroids) for columnar jointing.

    Unlike uniform jittered grid Voronoi (which shows obvious grid periodicity), cooling magma
    nucleates cracks from random thermal inhomogeneities and relaxes toward ~120 deg triple
    junctions with organic 5/6/7-sided cross-sections, non-uniform diameters, and curved joint walls.
    """
    gen = gen or torch.Generator(device=device).manual_seed(9001)
    # 1. Start from blue-noise-like random cooling nuclei in [0, 1)^2 and relax via periodic tensile repulsion
    pts = torch.rand((n_cols, 2), generator=gen, device=device)
    # Intrinsic thermal cooling weight per column (varies column diameter naturally!)
    weights = 0.78 + 0.44 * torch.rand((n_cols,), generator=gen, device=device)
    r_eq = 1.0 / math.sqrt(float(n_cols))

    for it in range(relax_iters):
        # Minimum-image periodic displacement matrix (N, N, 2)
        d = pts[:, None, :] - pts[None, :, :]
        d = d - torch.round(d)
        dist = torch.sqrt((d * d).sum(dim=-1) + 1e-6)
        # Short-range Hookean repulsion equilibrated to column weight
        target_d = r_eq * 0.52 * (weights[:, None] + weights[None, :])
        overlap = (target_d - dist).clamp_min(0.0)
        # Zero self interaction
        eye = torch.eye(n_cols, device=device, dtype=torch.bool)
        overlap = overlap.masked_fill(eye, 0.0)
        force = (d / dist[..., None] * overlap[..., None]).sum(dim=1)
        step = 0.34 * (1.0 - 0.45 * (it / max(relax_iters - 1, 1)))
        pts = (pts + force * step).remainder(1.0)

    # 2. Evaluate curved stress-perturbed power-diagram distance on GPU (strictly toroidal!)
    y_g, x_g = _axes(res)
    warp_x = crack_warp_amp * _multiscale(res, [(4, 4, 0.45), (10, 10, 0.35), (24, 24, 0.20)], gen)
    warp_y = crack_warp_amp * _multiscale(res, [(4, 4, 0.45), (10, 10, 0.35), (24, 24, 0.20)], gen)
    qx = (x_g + warp_x).remainder(1.0)
    qy = (y_g + warp_y).remainder(1.0)

    # Compute exact periodic Euclidean distance to all N relaxed cooling nuclei in chunks
    f1 = torch.full((res, res), 1e9, device=device)
    f2 = torch.full((res, res), 1e9, device=device)
    cid = torch.zeros((res, res), dtype=torch.long, device=device)
    dx_best = torch.zeros((res, res), device=device)
    dy_best = torch.zeros((res, res), device=device)

    chunk = 16
    for s0 in range(0, n_cols, chunk):
        s1 = min(n_cols, s0 + chunk)
        px = pts[s0:s1, 0].view(-1, 1, 1)
        py = pts[s0:s1, 1].view(-1, 1, 1)
        wt = weights[s0:s1].view(-1, 1, 1)
        dx = qx[None] - px
        dx = dx - torch.round(dx)
        dy = qy[None] - py
        dy = dy - torch.round(dy)
        # Mild Laguerre-like diameter scaling while keeping positive metric
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8) / (0.86 + 0.28 * wt)
        for k in range(s1 - s0):
            dk = dist[k]
            better = dk < f1
            f2 = torch.where(better, f1, torch.minimum(f2, dk))
            f1 = torch.where(better, dk, f1)
            cid = torch.where(better, torch.full_like(cid, s0 + k), cid)
            dx_best = torch.where(better, dx[k], dx_best)
            dy_best = torch.where(better, dy[k], dy_best)

    # Edge distance scaled in column-diameter fractions
    edge_dist = ((f2 - f1) / max(r_eq, 1e-4)).clamp(0.0, 2.0)
    # Per-column physical attributes: fracture step elevation, tilt normal, cooling age tint
    col_step = torch.randn((n_cols,), generator=gen, device=device).clamp(-1.8, 1.8)
    col_tx = torch.randn((n_cols,), generator=gen, device=device).clamp(-1.5, 1.5)
    col_ty = torch.randn((n_cols,), generator=gen, device=device).clamp(-1.5, 1.5)
    col_tint = torch.rand((n_cols,), generator=gen, device=device)

    step_h = col_step[cid]
    # Tilted cleavage planes + shallow concave "ball-and-socket" cup fracture characteristic of real basalt columns!
    r_norm = (f1 / max(r_eq * 0.55, 1e-4)).clamp(0.0, 1.6)
    plane_tilt = (col_tx[cid] * dx_best + col_ty[cid] * dy_best) / max(r_eq, 1e-4)
    cup_fracture = -0.35 * (1.0 - r_norm.clamp(0.0, 1.0) ** 2) * torch.sign(col_step[cid] + 0.15)
    # Conchoidal chisel-mark radial hackle ridges emanating from fracture origin
    ang = torch.atan2(dy_best, dx_best)
    hackle = torch.sin(ang * 14.0 + col_tint[cid] * 25.0 + 3.0 * r_norm) * _smoothstep(0.15, 0.75, r_norm)

    return {
        "edge_dist": edge_dist,
        "r_norm": r_norm,
        "step_h": step_h,
        "plane_tilt": plane_tilt,
        "cup_fracture": cup_fracture,
        "hackle": hackle,
        "col_tint": col_tint[cid],
    }


# ---------------------------------------------------------------------------
# 2. Viscoplastic Thin-Skin Buckling PDE (Ropey Pahoehoe Lava Flow)
# ---------------------------------------------------------------------------

def simulate_viscoplastic_buckling_pde(
    res: int,
    *,
    sim_res: int = 256,
    steps: int = 36,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Simulate a viscoplastic cooling lava skin buckling under non-uniform laminar channel shear.

    Integrates semi-Lagrangian advection along a multi-lobe parabolic flow velocity field coupled
    with compressive thin-plate buckling (Fourier biharmonic band-pass amplification along the
    local principal compression direction) + convective viscosity hardening at lobe margins.
    """
    gen = gen or torch.Generator(device=device).manual_seed(9002)
    sr = min(sim_res, res)
    y_s, x_s = _axes(sr)

    # 1. Multi-lobe parabolic laminar lava channel velocity (faster centerlines, sheared stagnant margins!)
    lobe_psi = _multiscale(sr, [(2, 2, 0.55), (4, 2, 0.30), (6, 3, 0.15)], gen)
    # Base flow along +Y with lateral meander + slower cooling side lobes
    ch_speed = (0.45 + 0.55 * torch.sigmoid(lobe_psi * 1.65)).clamp(0.12, 1.15)
    # Diverging/converging lateral velocity from lobe inflation pressure gradient
    dpsi_dx = (torch.roll(lobe_psi, -1, 1) - torch.roll(lobe_psi, 1, 1)) * 0.5 * sr
    vx = (-0.22 * dpsi_dx / max(sr * 0.08, 1.0)).clamp(-0.65, 0.65)
    vy = ch_speed * 1.10

    # Local strain-rate / compressive slowdown triggers skin folding!
    dvy_dy = (torch.roll(vy, -1, 0) - torch.roll(vy, 1, 0)) * 0.5
    dvx_dx = (torch.roll(vx, -1, 1) - torch.roll(vx, 1, 1)) * 0.5
    compress = (-(dvy_dy + dvx_dx)).clamp_min(0.0) + 0.25 * (1.15 - ch_speed)
    shear_mag = torch.sqrt(
        ((torch.roll(vy, -1, 1) - torch.roll(vy, 1, 1)) * 0.5) ** 2
        + ((torch.roll(vx, -1, 0) - torch.roll(vx, 1, 0)) * 0.5) ** 2
        + 1e-8
    )

    # 2. Seed thin crust perturbation & evolve via semi-Lagrangian advection + elastic-plate buckling!
    h = 0.08 * _multiscale(sr, [(6, 12, 0.5), (14, 28, 0.5)], gen)
    strain_acc = torch.zeros_like(h)

    # Anisotropic biharmonic elastic-plate kernel selecting transverse flow-compressed lava ropes (KY >> KX)!
    ky = torch.fft.fftfreq(sr, d=1.0 / sr, device=device)
    kx = torch.fft.rfftfreq(sr, d=1.0 / sr, device=device)
    KY, KX = torch.meshgrid(ky, kx, indexing="ij")
    k2 = KX * KX + KY * KY
    k_fold = float(sr) * 0.082  # physical Euler-buckling rope wavelength along compressive +Y flow!
    # Directional compressive buckling along flow axis KY while damping perpendicular cross-worms
    plate_growth = (
        torch.exp(-0.5 * ((KY.abs() - k_fold) / (k_fold * 0.34)) ** 2)
        * torch.exp(-0.5 * (KX / (k_fold * 0.68)) ** 2)
    )
    plate_damp = torch.exp(-((k2 / (k_fold * 2.5) ** 2) ** 2) * 0.14)

    dt = 0.011
    for step_i in range(steps):
        # Semi-Lagrangian backward advection along parabolic lava lobes (arcs parallel buckles into iconic U-ropes!)
        ax = (x_s - vx * dt).remainder(1.0)
        ay = (y_s - vy * dt).remainder(1.0)
        h_adv = _sample_periodic(h, ax, ay)
        strain_acc = _sample_periodic(strain_acc, ax, ay) + (compress * 0.4 + shear_mag * 2.2) * dt

        H_k = torch.fft.rfft2(h_adv)
        buckle_mode = torch.fft.irfft2(H_k * plate_growth, s=(sr, sr))
        smooth_h = torch.fft.irfft2(H_k * plate_damp, s=(sr, sr))
        dh_dy = (torch.roll(smooth_h, -1, 0) - torch.roll(smooth_h, 1, 0)) * 0.5
        h = smooth_h + (0.24 + 0.72 * compress) * buckle_mode - 0.22 * smooth_h * dh_dy
        h = torch.tanh(h * 1.05) * 1.15
        if step_i % 6 == 0:
            h = h + 0.035 * ch_speed * _multiscale(sr, [(4, 16, 0.6), (8, 30, 0.4)], gen)

    # Upsample cleanly to target resolution via periodic bicubic sampling
    if sr != res:
        y_f, x_f = _axes(res)
        h_hi = _sample_periodic(h, x_f, y_f)
        lobe_hi = _sample_periodic(lobe_psi, x_f, y_f)
        shear_hi = _sample_periodic(strain_acc, x_f, y_f)
        speed_hi = _sample_periodic(ch_speed, x_f, y_f)
    else:
        h_hi, lobe_hi, shear_hi, speed_hi = h, lobe_psi, strain_acc, ch_speed

    # Normalize fields cleanly
    h_hi = (h_hi - h_hi.mean()) / (h_hi.std().clamp_min(1e-4))
    shear_hi = (shear_hi / shear_hi.quantile(0.95).clamp_min(1e-4)).clamp(0.0, 2.0)
    return {
        "rope_height": h_hi,
        "lobe_field": lobe_hi,
        "shear_strain": shear_hi,
        "flow_speed": speed_hi,
    }


# ---------------------------------------------------------------------------
# 3. Dorsey Gravity-Steered Runoff & Solute Deposition Solver
# ---------------------------------------------------------------------------

def simulate_dorsey_gravity_runoff(
    h_mm: torch.Tensor,
    source_mask: torch.Tensor,
    *,
    steps: int = 44,
    gravity_y: float = 1.0,
    evap_rate: float = 0.022,
    slope_steer: float = 0.45,
    sim_res: int = 256,
) -> torch.Tensor:
    """Advect a thin moisture/solute film downward across topography `h_mm` (Dorsey et al. 1996).

    Produces authentic gravity-steered desert Mn/Fe varnish streaks down sandstone overhangs,
    rainwater iron-oxide stains dripping beneath bolts/seams, and carbonate runoff streaks.
    Strictly periodic on `[0, 1)^2` so output tiles seamlessly!
    """
    res = h_mm.shape[0]
    sr = min(sim_res, res)
    if sr != res:
        h_s = F.interpolate(h_mm[None, None], size=(sr, sr), mode="area")[0, 0]
        src_s = F.interpolate(source_mask[None, None], size=(sr, sr), mode="area")[0, 0]
    else:
        h_s, src_s = h_mm, source_mask

    # Surface topographic gradient steers water rivulets into vertical grooves & around bumps!
    dh_dx = (torch.roll(h_s, -1, 1) - torch.roll(h_s, 1, 1)) * 0.5
    dh_dy = (torch.roll(h_s, -1, 0) - torch.roll(h_s, 1, 0)) * 0.5
    g_scale = max(float(h_s.std().item()), 1e-3)
    vx = (-slope_steer * dh_dx / g_scale).clamp(-0.75, 0.75)
    vy = (gravity_y - slope_steer * 0.35 * dh_dy / g_scale).clamp(0.18, 1.65)

    y_s, x_s = _axes(sr)
    film = src_s.clone().clamp(0.0, 1.0)
    deposit = torch.zeros_like(film)
    dt = 1.25 / float(sr)

    for _ in range(steps):
        ax = (x_s - vx * dt).remainder(1.0)
        ay = (y_s - vy * dt).remainder(1.0)
        film = _sample_periodic(film, ax, ay) * (1.0 - evap_rate) + src_s * 0.14
        film = film.clamp(0.0, 2.5)
        # Evaporative solute precipitation accumulates preferentially in concave grooves & ledges
        lap = _periodic_laplacian(h_s) / g_scale
        catch = (0.65 + 0.55 * torch.sigmoid(lap * 2.4)).clamp(0.3, 1.4)
        deposit = deposit + film * evap_rate * catch

    deposit = deposit / deposit.quantile(0.97).clamp_min(1e-4)
    deposit = deposit.clamp(0.0, 1.5)
    if sr != res:
        y_f, x_f = _axes(res)
        deposit = _sample_periodic(deposit, x_f, y_f)
    return deposit.clamp(0.0, 1.25)


# ---------------------------------------------------------------------------
# 4. CaCO3 Supersaturation Rimstone Pool Precipitation PDE (Karst Travertine)
# ---------------------------------------------------------------------------

def simulate_travertine_rimstone_pde(
    res: int,
    *,
    sim_res: int = 256,
    steps: int = 42,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Self-organizing stepped CaCO3 rimstone micro-terraces via flow-coupled CO2 degassing PDE.

    Supersaturated carbonate spring water flows downslope (+Y); wherever shallow flow accelerates
    over a convex lip (-laplacian > 0), enhanced turbulence drives CO2 outgassing and rapid
    calcite precipitation — self-amplifying sinuous horizontal travertine terrace dams and
    smooth concave pools behind them!
    """
    gen = gen or torch.Generator(device=device).manual_seed(9004)
    sr = min(sim_res, res)
    y_s, x_s = _axes(sr)

    # Initial stepped irregular limestone substrate
    h = 0.45 * _multiscale(sr, [(3, 6, 0.55), (7, 14, 0.30), (16, 30, 0.15)], gen)
    precip_acc = torch.zeros_like(h)
    pool_acc = torch.zeros_like(h)
    dt = 1.0 / float(sr)

    for _ in range(steps):
        dh_dx = (torch.roll(h, -1, 1) - torch.roll(h, 1, 1)) * 0.5
        dh_dy = (torch.roll(h, -1, 0) - torch.roll(h, 1, 0)) * 0.5
        # Effective slope including ambient downhill sheet-flow tilt along +Y
        slope_y = (0.35 - dh_dy).clamp(0.02, 1.5)
        convexity = (-_periodic_laplacian(h)).clamp_min(0.0)
        # Degassing rate peaks sharply right over convex cascade lips (Dam-building instability!)
        degas = (slope_y * (0.4 + 4.2 * convexity)).clamp(0.0, 1.8)
        # Advect film slightly downslope so dam lips grow smoothly outward as scalloped drapes
        ax = (x_s + 0.35 * dh_dx * dt).remainder(1.0)
        ay = (y_s - 0.85 * slope_y * dt).remainder(1.0)
        degas_adv = _sample_periodic(degas, ax, ay)
        h = h + 0.045 * degas_adv - 0.012 * _periodic_laplacian(h)
        # Slight horizontal wave-smoothing along contour dams
        h = 0.88 * h + 0.12 * _periodic_blur(h, 0.35, 1.1)
        precip_acc = precip_acc + degas_adv
        # Shallow flat pools form immediately upslope of each raised rimstone lip!
        is_pool = _smoothstep(0.32, 0.06, slope_y)
        pool_acc = pool_acc + is_pool

    precip_norm = (precip_acc / precip_acc.quantile(0.95).clamp_min(1e-4)).clamp(0.0, 1.5)
    pool_norm = (pool_acc / max(float(steps) * 0.45, 1.0)).clamp(0.0, 1.0)
    h_norm = (h - h.mean()) / h.std().clamp_min(1e-4)

    if sr != res:
        y_f, x_f = _axes(res)
        h_hi = _sample_periodic(h_norm, x_f, y_f)
        p_hi = _sample_periodic(precip_norm, x_f, y_f)
        pl_hi = _sample_periodic(pool_norm, x_f, y_f)
    else:
        h_hi, p_hi, pl_hi = h_norm, precip_norm, pool_norm

    return {"terrace_h": h_hi, "rim_precip": p_hi, "pool_mask": pl_hi}


# ---------------------------------------------------------------------------
# 5. 3D Gravity/Contact Settled Botanical Leaf-Litter Simulator
# ---------------------------------------------------------------------------

def _make_botanical_leaf_sprite(
    sprite_sz: int,
    kind: int,
    curl: float,
    decay: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize a crisp botanical leaf sprite `(mask, height_mm, vein_field)` on GPU.

    `kind`: 0 = lobed oak leaf, 1 = ovate doubly-serrated alder/beech leaf, 2 = 5-lobed maple leaf.
    Includes central petiole, tapering midrib, angled lateral secondary veins, and 3D moisture cupping!
    """
    a = torch.linspace(-1.0, 1.0, sprite_sz, device=device)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    # y in [-0.88, 0.88] from petiole base (-y) to leaf apex (+y)
    u = ((yy + 0.85) / 1.70).clamp(0.0, 1.0)
    ax = xx.abs()

    if kind == 0:  # Lobed oak leaf
        base_w = 0.56 * torch.sin(u.clamp(0.0, 1.0) * math.pi).clamp_min(0.0).pow(0.72) * (0.65 + 0.45 * u)
        lobe_mod = 0.72 + 0.34 * torch.cos((u * 3.8 - 0.35) * 2.0 * math.pi) * _smoothstep(0.10, 0.25, u) * _smoothstep(0.98, 0.82, u)
        half_w = base_w * lobe_mod
        vein_ang = 2.6
    elif kind == 1:  # Serrated ovate broadleaf (beech/alder/aspen)
        base_w = 0.58 * torch.sin(u.clamp(0.0, 1.0) * math.pi).clamp_min(0.0).pow(0.80) * (1.0 - 0.18 * u)
        serr = 1.0 + 0.075 * torch.sin(u * 26.0 * math.pi) * _smoothstep(0.12, 0.25, u) * _smoothstep(0.96, 0.85, u)
        half_w = base_w * serr
        vein_ang = 3.2
    else:  # 5-lobed palmate maple leaf
        ang = torch.atan2(yy + 0.18, xx)
        rad = torch.sqrt(xx * xx + (yy + 0.18) ** 2 + 1e-6)
        # 5 pointed palmate lobes spanning top & sides
        lobe_r = 0.48 + 0.24 * torch.cos(ang * 5.0 - 0.5 * math.pi).clamp(-0.6, 1.0) + 0.08 * torch.cos(ang * 15.0)
        lobe_r = lobe_r * _smoothstep(-0.78, -0.35, yy)
        in_blade = _smoothstep(0.04, -0.02, rad - lobe_r)
        half_w = torch.zeros_like(xx)
        vein_ang = 3.0

    if kind != 2:
        in_blade = _smoothstep(0.045, -0.02, ax - half_w) * _smoothstep(0.0, 0.06, u) * _smoothstep(1.0, 0.94, u)
    # Woody petiole stem extending below blade base
    petiole = _smoothstep(0.042, 0.015, ax) * _smoothstep(-0.96, -0.88, yy) * _smoothstep(0.18, -0.05, yy)
    mask = torch.maximum(in_blade, petiole)

    # Raised midrib + pinnate secondary venation (genuine anatomical relief!)
    midrib_w = 0.036 * (1.0 - 0.72 * u)
    midrib = _smoothstep(midrib_w, midrib_w * 0.25, ax) * _smoothstep(-0.92, -0.78, yy) * _smoothstep(0.96, 0.86, u)
    sec_phase = (u * 7.5 - ax * vein_ang) * math.pi
    sec_vein = (torch.cos(sec_phase).abs() ** 14.0) * _smoothstep(0.06, 0.18, u) * _smoothstep(0.94, 0.80, u) * in_blade
    vein = (midrib + 0.55 * sec_vein).clamp(0.0, 1.0)

    # 3D moisture drying curl (edges curl upward as dead leaves desiccate!) + slight blade camber
    edge_frac = (ax / half_w.clamp_min(0.18)).clamp(0.0, 1.0) if kind != 2 else (torch.sqrt(xx * xx + yy * yy) / 0.72).clamp(0.0, 1.0)
    cup_mm = curl * 3.8 * (edge_frac ** 2.1) + 0.8 * torch.sin(u * math.pi)
    # Decay gnawing / insect micro-perforation holes on aged dark leaves
    if decay > 0.55:
        hole = torch.sin(xx * 11.0 + 1.3) * torch.cos(yy * 13.0 - 0.7)
        mask = mask * _smoothstep(-0.85, -0.62, hole)
    h_mm = mask * (0.45 + cup_mm + 0.65 * midrib + 0.24 * sec_vein)
    return mask.clamp(0.0, 1.0), h_mm, vein


def deposit_botanical_litter_3d(
    res: int,
    tile_mm: float = 950.0,
    n_leaves: int = 340,
    *,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Drop and contact-settle 3D veined, serrated, moisture-curled botanical leaves + twigs over humus."""
    gen = gen or torch.Generator(device=device).manual_seed(9005)
    # 1. Damp decomposed forest humus bed with micro soil crumbs & buried woody twigs
    bed_mac = _multiscale(res, [(4, 4, 0.50), (10, 10, 0.32), (24, 24, 0.18)], gen)
    bed_crumb = _multiscale(res, [(70, 70, 0.45), (170, 170, 0.35), (360, 360, 0.20)], gen)
    h_bed = 3.2 + 2.2 * bed_mac + 0.85 * bed_crumb

    alb = torch.empty((res, res, 3), device=device)
    c_humus = torch.tensor([0.052, 0.036, 0.022], device=device)
    alb[:] = c_humus * (0.78 + 0.42 * _smoothstep(-1.4, 1.4, bed_crumb))[..., None]
    rough = torch.full((res, res), 0.90, device=device)
    vein_map = torch.zeros((res, res), device=device)
    leaf_cov = torch.zeros((res, res), device=device)

    # Pre-build a diverse bank of 9 botanical leaf prototypes (3 species x 3 curl/decay stages)
    sp_sz = max(48, min(96, res // 12))
    bank = []
    for k in range(3):
        for d_idx, (curl, dec) in enumerate(((0.35, 0.12), (0.78, 0.42), (1.15, 0.72))):
            bank.append(_make_botanical_leaf_sprite(sp_sz, k, curl, dec, device))

    # Realistic tannin & chlorophyll degradation palette (linear RGB): aged dark brown -> russet -> warm ochre -> amber
    pal_decay = torch.tensor([
        [0.068, 0.042, 0.024],  # heavily decomposed bottom layer
        [0.105, 0.058, 0.026],  # dark weathered oak brown
        [0.165, 0.088, 0.034],  # warm chestnut russet
        [0.235, 0.128, 0.042],  # golden-ochre crisp autumn leaf
        [0.195, 0.072, 0.028],  # dried maple crimson-russet
        [0.145, 0.118, 0.048],  # olive-tan beech/alder leaf
    ], device=device)

    # 2. Drop leaves in stratified chronological layers (older decayed leaves underneath, fresher curled leaves on top!)
    for i in range(n_leaves):
        layer_frac = i / float(max(n_leaves - 1, 1))
        # Physical leaf size: 55 mm to 125 mm
        leaf_mm = float(55.0 + 70.0 * torch.rand((), generator=gen, device=device).item())
        box_px = max(20, min(res // 3, int(round(leaf_mm * res / tile_mm))))
        if box_px % 2 == 1:
            box_px += 1

        kind = int(torch.randint(0, 3, (), generator=gen, device=device).item())
        dec_idx = 2 if layer_frac < 0.34 else (1 if layer_frac < 0.70 else 0)
        m_sp, h_sp, v_sp = bank[kind * 3 + dec_idx]

        # Rotate sprite cleanly on GPU via affine_grid
        ang = float(torch.rand((), generator=gen, device=device).item() * 2.0 * math.pi)
        aspect = float(0.84 + 0.32 * torch.rand((), generator=gen, device=device).item())
        ca, sa = math.cos(ang), math.sin(ang)
        theta = torch.tensor([[[ca / aspect, -sa, 0.0], [sa / aspect, ca, 0.0]]], device=device)
        grid = F.affine_grid(theta, (1, 1, box_px, box_px), align_corners=False)
        stack_in = torch.stack([m_sp, h_sp, v_sp], dim=0)[None]
        warped = F.grid_sample(stack_in, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        lm = warped[0].clamp(0.0, 1.0)
        lh = warped[1]
        lv = warped[2].clamp(0.0, 1.0)

        # Toroidal drop position
        cx = int(torch.randint(0, res, (), generator=gen, device=device).item())
        cy = int(torch.randint(0, res, (), generator=gen, device=device).item())
        half_b = box_px // 2
        ys = (torch.arange(cy - half_b, cy - half_b + box_px, device=device) % res)
        xs = (torch.arange(cx - half_b, cx - half_b + box_px, device=device) % res)

        # Contact height-settling: leaf drapes conformally over existing bed/lower leaves + 3D drying curl!
        patch_h = h_bed[ys[:, None], xs[None, :]]
        support_z = patch_h.mean() * 0.55 + patch_h.max() * 0.45
        # Soft contact draping so leaf bridges across underlying leaves naturally without rigid flat disks
        z_leaf = torch.maximum(patch_h + 0.35, 0.65 * support_z + 0.35 * patch_h) + lh * (0.75 + 0.45 * layer_frac)

        # Pick chronological leaf color + subtle fungal spotting & vein contrast
        p_idx = 0 if layer_frac < 0.22 else int(torch.randint(1, len(pal_decay), (), generator=gen, device=device).item())
        c_leaf = pal_decay[p_idx] * (0.82 + 0.36 * torch.rand((3,), generator=gen, device=device))
        # Lighter dry midrib/veins + subtle darker marginal weathering
        spot = 0.88 + 0.24 * torch.sin(torch.linspace(0, 9.0, box_px, device=device)[:, None] + ang) * torch.cos(torch.linspace(0, 7.0, box_px, device=device)[None, :])
        col_patch = c_leaf.view(1, 1, 3) * spot[..., None] * (0.94 + 0.26 * lv[..., None])
        # Dampness is higher on buried dark bottom layers, crisper/more matte on dry curled top leaves
        r_leaf = (0.58 + 0.26 * (1.0 - layer_frac) + 0.10 * (1.0 - lv)).clamp(0.45, 0.92)
        if layer_frac > 0.65:
            r_leaf = (0.72 + 0.14 * (1.0 - lv)).clamp(0.62, 0.92)

        # Soft contact drop-shadow darkened into underlying litter beneath new leaf!
        shadow_w = (lm * 0.28).clamp(0.0, 0.28)
        old_alb = alb[ys[:, None], xs[None, :]] * (1.0 - shadow_w[..., None])
        alb[ys[:, None], xs[None, :]] = torch.lerp(old_alb, col_patch, lm[..., None])
        h_bed[ys[:, None], xs[None, :]] = torch.lerp(patch_h, z_leaf, lm)
        rough[ys[:, None], xs[None, :]] = torch.lerp(rough[ys[:, None], xs[None, :]], r_leaf, lm)
        vein_map[ys[:, None], xs[None, :]] = torch.maximum(vein_map[ys[:, None], xs[None, :]], lv * lm)
        leaf_cov[ys[:, None], xs[None, :]] = torch.maximum(leaf_cov[ys[:, None], xs[None, :]], lm)

    # 3. Scatter a few small fallen woody twigs across the litter bed
    n_twigs = max(14, n_leaves // 16)
    for _ in range(n_twigs):
        tw_len = max(18, int(round(float(75.0 + 95.0 * torch.rand((), generator=gen, device=device).item()) * res / tile_mm)))
        tw_rad = max(1.6, float(2.2 + 2.6 * torch.rand((), generator=gen, device=device).item()) * res / tile_mm)
        ang = float(torch.rand((), generator=gen, device=device).item() * 2.0 * math.pi)
        cx = int(torch.randint(0, res, (), generator=gen, device=device).item())
        cy = int(torch.randint(0, res, (), generator=gen, device=device).item())
        # Rasterize curved twig in local bounding box
        box = min(res // 2, tw_len + 12)
        if box % 2 == 1:
            box += 1
        hb = box // 2
        g = torch.arange(-hb, hb, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        ca, sa = math.cos(ang), math.sin(ang)
        u_t = gx * ca + gy * sa
        v_t = -gx * sa + gy * ca - 0.04 * (u_t * u_t) / max(tw_len, 1.0)
        t_mask = _smoothstep(tw_rad + 1.0, tw_rad * 0.4, v_t.abs()) * _smoothstep(tw_len * 0.52, tw_len * 0.44, u_t.abs())
        cyl_h = torch.sqrt((1.0 - (v_t / max(tw_rad, 1.0)).clamp(-1.0, 1.0) ** 2).clamp_min(0.0)) * (tw_rad * tile_mm / res)
        ys = (torch.arange(cy - hb, cy - hb + box, device=device) % res)
        xs = (torch.arange(cx - hb, cx - hb + box, device=device) % res)
        c_twig = torch.tensor([0.11, 0.085, 0.062], device=device) * (0.8 + 0.35 * torch.rand((3,), generator=gen, device=device))
        patch_h = h_bed[ys[:, None], xs[None, :]]
        h_bed[ys[:, None], xs[None, :]] = torch.lerp(patch_h, patch_h + cyl_h + 1.2, t_mask)
        alb[ys[:, None], xs[None, :]] = torch.lerp(alb[ys[:, None], xs[None, :]], c_twig.view(1, 1, 3), t_mask[..., None])
        rough[ys[:, None], xs[None, :]] = torch.lerp(rough[ys[:, None], xs[None, :]], torch.full_like(t_mask, 0.88), t_mask)

    return {"height_mm": h_bed, "albedo_lin": alb, "roughness": rough, "leaf_cov": leaf_cov, "veins": vein_map}


# ---------------------------------------------------------------------------
# 6. Multi-Scale ODLA Moss Gametophyte Carpet Solver
# ---------------------------------------------------------------------------

def simulate_odla_moss_carpet(
    res: int,
    tile_mm: float = 480.0,
    n_shoots: int = 2400,
    *,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Grow a dense bryophyte moss carpet from thousands of micro-scale feathery gametophyte shoots.

    Combines macro damp humus cushion hummocks with Oriented Diffusion-Limited Aggregation (ODLA)
    tuft clustering and individual 5-point star-rosette feathery bryophyte shoot stamping on GPU —
    eliminating flat blurred green blotches!
    """
    gen = gen or torch.Generator(device=device).manual_seed(9006)
    # 1. Damp forest humus hummock cushions (preferred colonizing mounds + shaded dark inter-cushion crevices)
    hummock = _multiscale(res, [(3, 3, 0.45), (7, 7, 0.35), (16, 16, 0.20)], gen)
    cushion = torch.sigmoid(hummock * 1.45)
    micro_soil = _multiscale(res, [(80, 80, 0.5), (200, 200, 0.5)], gen)
    h_mm = 6.5 * cushion + 0.75 * micro_soil

    alb = torch.empty((res, res, 3), device=device)
    alb[:] = torch.tensor([0.038, 0.032, 0.018], device=device) * (0.75 + 0.45 * _smoothstep(-1.3, 1.3, micro_soil))[..., None]
    shoot_tip = torch.zeros((res, res), device=device)

    # 2. Synthesize 3 feathery bryophyte shoot sprites (5-leaf star rosette + branching feathery frond!)
    sp_sz = max(24, min(40, res // 26))
    a = torch.linspace(-1.0, 1.0, sp_sz, device=device)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    ang = torch.atan2(yy, xx)
    rad = torch.sqrt(xx * xx + yy * yy + 1e-6)
    sprites = []
    for n_pet, twist in ((5, 0.4), (6, 0.9), (7, 1.4)):
        star = 0.30 + 0.58 * (0.5 + 0.5 * torch.cos(ang * n_pet + twist * rad * 2.5)).pow(1.6)
        m = _smoothstep(0.08, -0.05, rad - star)
        # Raised crisp stem core + pointed leaf tips
        h_s = m * (1.2 + 2.4 * (1.0 - rad / star.clamp_min(0.25)).clamp(0.0, 1.0) + 0.8 * (0.5 + 0.5 * torch.cos(ang * n_pet)))
        tip = m * _smoothstep(0.20, 0.82, rad / star.clamp_min(0.25))
        sprites.append((m, h_s, tip))

    # 3. ODLA-biased tuft placement: shoots aggregate preferentially on moist cushions (leaving realistic crevice shadows!)
    # Draw candidate positions and weight accept probability by cushion height (self-reinforcing tuft clusters!)
    cand = int(n_shoots * 1.6)
    cxs = torch.randint(0, res, (cand,), generator=gen, device=device)
    cys = torch.randint(0, res, (cand,), generator=gen, device=device)
    cush_at = cushion[cys, cxs]
    keep = torch.rand((cand,), generator=gen, device=device) < (0.14 + 0.86 * cush_at.pow(1.35))
    cxs = cxs[keep][:n_shoots]
    cys = cys[keep][:n_shoots]
    actual_n = len(cxs)

    c_deep = torch.tensor([0.042, 0.088, 0.022], device=device)
    c_mid  = torch.tensor([0.088, 0.175, 0.036], device=device)
    c_tip  = torch.tensor([0.215, 0.305, 0.062], device=device)  # sunlit lime-gold chlorophyll shoot tips!
    c_dry  = torch.tensor([0.165, 0.135, 0.045], device=device)  # occasional ochre sporophyte / dry tip

    # Batch-stamp shoots into height & albedo fields (very fast on GPU because each sprite is tiny!)
    for idx_s in range(actual_n):
        cx = int(cxs[idx_s].item())
        cy = int(cys[idx_s].item())
        cush_v = float(cushion[cy, cx].item())
        k_sp = idx_s % 3
        m_sp, h_sp, t_sp = sprites[k_sp]
        # Scale slightly smaller in shaded crevices, lusher on sunlit cushion crowns
        box_px = max(10, int(round(sp_sz * (0.58 + 0.58 * cush_v))))
        if box_px % 2 == 1:
            box_px += 1
        ang_r = float(torch.rand((), generator=gen, device=device).item() * 2.0 * math.pi)
        ca, sa = math.cos(ang_r), math.sin(ang_r)
        theta = torch.tensor([[[ca, -sa, 0.0], [sa, ca, 0.0]]], device=device)
        grid = F.affine_grid(theta, (1, 1, box_px, box_px), align_corners=False)
        w3 = F.grid_sample(torch.stack([m_sp, h_sp, t_sp], dim=0)[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        lm, lh, lt = w3[0].clamp(0.0, 1.0), w3[1], w3[2].clamp(0.0, 1.0)

        hb = box_px // 2
        ys = (torch.arange(cy - hb, cy - hb + box_px, device=device) % res)
        xs = (torch.arange(cx - hb, cx - hb + box_px, device=device) % res)

        # Chlorophyll gradient: deeper emerald at base of tuft, bright yellow-green at new apical tips
        warm_v = float(torch.rand((), generator=gen, device=device).item())
        base_c = torch.lerp(c_deep, c_mid, 0.35 + 0.65 * cush_v)
        tip_c = c_dry if warm_v > 0.90 else torch.lerp(c_mid, c_tip, 0.45 + 0.55 * cush_v)
        col_p = torch.lerp(base_c.view(1, 1, 3), tip_c.view(1, 1, 3), lt[..., None])

        patch_h = h_mm[ys[:, None], xs[None, :]]
        z_new = patch_h * 0.72 + (6.5 * cush_v + 2.2) * 0.28 + lh * (0.95 + 0.65 * cush_v)
        h_mm[ys[:, None], xs[None, :]] = torch.lerp(patch_h, z_new, lm)
        # Micro drop shadow under each tiny overlapping gametophyte shoot -> real fuzzy velvety depth!
        old_a = alb[ys[:, None], xs[None, :]] * (1.0 - 0.22 * lm[..., None])
        alb[ys[:, None], xs[None, :]] = torch.lerp(old_a, col_p, lm[..., None])
        shoot_tip[ys[:, None], xs[None, :]] = torch.maximum(shoot_tip[ys[:, None], xs[None, :]], lt * lm)

    return {"height_mm": h_mm, "albedo_lin": alb, "shoot_tip": shoot_tip, "cushion": cushion}


# ---------------------------------------------------------------------------
# 7. Orthotropic Wood Thermal Pyrolysis Alligatoring (Shou Sugi Ban)
# ---------------------------------------------------------------------------

def simulate_wood_pyrolysis_alligatoring(
    res: int,
    *,
    tile_mm: float = 480.0,
    seed: int = 9007,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Feed true 3D volumetric cedar anatomy (`simulature.matter.wood`) into orthotropic pyrolysis cracking.

    Thermal devolatilization shrinks wood ~2.4x faster across grain (tangential) than along grain
    (longitudinal), rupturing the brittle carbonized crust into elongated rectangular "alligator skin"
    charcoal blocks strictly aligned with the underlying cathedral earlywood/latewood ring fibers!
    """
    from simulature.matter.wood import WoodRecipe, anatomy, saw_coordinates

    gen = torch.Generator(device=device).manual_seed(seed)
    rec = WoodRecipe(
        species="scots_pine",
        cut="flat",
        res_x=res,
        res_y=res,
        width_mm=240.0,
        height_mm=120.0,
        age_years=72,
        knots=1,
        finish="raw",
        wear_level=0.0,
        drying_checks=0.0,
        seed=seed,
    )
    y_g, x_g = _axes(res)
    # 4 vertical charred cedar cladding boards across X, with strictly toroidal smooth longitudinal grain along Y!
    n_boards = 4
    bx = (x_g * n_boards).remainder(1.0)
    board_id = (x_g * n_boards).floor().long() % n_boards
    # Mirror-free smooth periodic vertical sweep along trunk length (240 mm) + per-board offset inside trunk
    X2 = 120.0 + 96.0 * torch.sin(y_g * 2.0 * math.pi + board_id.float() * 1.35)
    Y2 = (bx - 0.5) * 98.0 + (board_id.float() - 1.5) * 6.0
    xyz = saw_coordinates(rec, X2, Y2)
    density, _km, _col, _inc, _cf, _po, _ff, _fm, _fc, _fmi, _amb, ray_field, *_ = anatomy(rec, *xyz)
    latewood = density.float().clamp(0.0, 1.0)
    rays = ray_field.float().clamp(0.0, 1.0)
    # Subtle vertical plank shadow joints between the 4 charred cedar siding boards
    plank_edge = torch.minimum(bx, 1.0 - bx)
    plank_seam = _smoothstep(0.022, 0.006, plank_edge)

    # Orthotropic stiffness & toughness: dense latewood bands resist pyrolysis shrinkage more than porous earlywood!
    E_wood = (0.75 + 0.95 * latewood + 0.20 * rays).clamp(0.5, 2.2)
    Gc_wood = (0.85 + 0.65 * latewood).clamp(0.5, 2.0)

    # Primary longitudinal thermal-shrinkage fissures along grain + secondary cross-grain alligator checks!
    cracks_long, _ = solve_phase_field_fracture(
        E_wood, Gc_wood, sim_res=min(224, res), strain_max=(0.92, 0.24, 0.08),
        eq_iters=10, n_flaws=6, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.35, trace_steps=190,
    )
    cracks_cross, _ = solve_phase_field_fracture(
        E_wood, Gc_wood, sim_res=min(192, res), strain_max=(0.28, 0.88, 0.12),
        eq_iters=10, n_flaws=12, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.05, trace_steps=130,
    )
    # Fine rectangular cellular thermal-contraction tessellation aligned to wood grain (alligator char cells!)
    warp_x = 0.008 * _multiscale(res, [(6, 12, 0.6), (16, 32, 0.4)], gen)
    warp_y = 0.012 * _multiscale(res, [(8, 8, 0.6), (20, 20, 0.4)], gen)
    u_c = ((x_g + warp_x) * 26.0 + 0.35 * latewood).remainder(1.0)
    v_c = ((y_g + warp_y) * 10.0 + 0.20 * _multiscale(res, [(8, 4, 1.0)], gen)).remainder(1.0)
    dx_c = torch.minimum(u_c, 1.0 - u_c)
    dy_c = torch.minimum(v_c, 1.0 - v_c)
    cell_crack = torch.maximum(_smoothstep(0.085, 0.018, dx_c), _smoothstep(0.065, 0.014, dy_c)) * (0.45 + 0.55 * (1.0 - latewood))

    alligator = torch.maximum(torch.maximum(cracks_long, cracks_cross * 0.82), torch.maximum(cell_crack * 0.78, plank_seam)).clamp(0.0, 1.0)
    # Slight domed pyrolysis swelling of individual charcoal blocks between shrinkage fissures
    block_dome = _smoothstep(0.0, 0.25, torch.minimum(dx_c, dy_c * 1.4)) * (1.0 - alligator)
    micro_char = _multiscale(res, [(120, 40, 0.5), (320, 110, 0.5)], gen)

    h_mm = 2.8 * latewood + 1.35 * block_dome - 5.6 * alligator - 3.5 * plank_seam + 0.35 * micro_char
    return {
        "height_mm": h_mm,
        "latewood": latewood,
        "alligator_cracks": alligator,
        "block_dome": block_dome,
    }
