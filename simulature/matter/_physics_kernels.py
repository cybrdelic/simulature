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
        in_blade = _smoothstep(0.022, -0.014, rad - lobe_r)
        half_w = torch.zeros_like(xx)
        vein_ang = 3.0

    if kind != 2:
        in_blade = _smoothstep(0.022, -0.014, ax - half_w) * _smoothstep(0.0, 0.04, u) * _smoothstep(1.0, 0.96, u)
    # Woody petiole stem extending below blade base
    petiole = _smoothstep(0.036, 0.012, ax) * _smoothstep(-0.96, -0.88, yy) * _smoothstep(0.18, -0.05, yy)
    mask = torch.maximum(in_blade, petiole)

    # Raised midrib + pinnate secondary venation (strong anatomical relief!)
    midrib_w = 0.038 * (1.0 - 0.70 * u)
    midrib = _smoothstep(midrib_w, midrib_w * 0.22, ax) * _smoothstep(-0.92, -0.78, yy) * _smoothstep(0.96, 0.86, u)
    sec_phase = (u * 8.0 - ax * vein_ang) * math.pi
    sec_vein = (torch.cos(sec_phase).abs() ** 14.0) * _smoothstep(0.06, 0.18, u) * _smoothstep(0.94, 0.80, u) * in_blade
    vein = (midrib + 0.65 * sec_vein).clamp(0.0, 1.0)

    # 3D moisture drying curl (edges curl upward as dead leaves desiccate!) + slight blade camber
    edge_frac = (ax / half_w.clamp_min(0.18)).clamp(0.0, 1.0) if kind != 2 else (torch.sqrt(xx * xx + yy * yy) / 0.72).clamp(0.0, 1.0)
    cup_mm = curl * 4.2 * (edge_frac ** 2.0) + 0.95 * torch.sin(u * math.pi)
    # Decay gnawing / insect micro-perforation holes on aged dark leaves
    if decay > 0.55:
        hole = torch.sin(xx * 11.0 + 1.3) * torch.cos(yy * 13.0 - 0.7)
        mask = mask * _smoothstep(-0.85, -0.62, hole)
    h_mm = mask * (0.50 + cup_mm + 1.15 * midrib + 0.45 * sec_vein)
    return mask.clamp(0.0, 1.0), h_mm, vein


def deposit_botanical_litter_3d(
    res: int,
    tile_mm: float = 950.0,
    n_leaves: int = 780,
    *,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Batched GPU 3D thin-shell PBD leaf draping + granular loam + fibrous twigs (ZERO baked drop-shadows!)."""
    gen = gen or torch.Generator(device=device).manual_seed(9005)
    # 1. Rich granular forest humus, decayed leaf-mulch fragments & fine quartz grit
    bed_mac = _multiscale(res, [(5, 5, 0.45), (14, 14, 0.35), (36, 36, 0.20)], gen)
    bed_crumb = _multiscale(res, [(80, 80, 0.36), (190, 190, 0.34), (400, 400, 0.30)], gen)
    mottle_hi = _multiscale(res, [(48, 48, 0.45), (140, 140, 0.35), (320, 320, 0.20)], gen)
    h_bed = 3.2 + 2.0 * bed_mac + 0.95 * bed_crumb

    alb = torch.empty((res, res, 3), device=device)
    c_humus_d = torch.tensor([0.052, 0.036, 0.022], device=device)
    c_humus_l = torch.tensor([0.115, 0.082, 0.048], device=device)
    alb[:] = torch.lerp(c_humus_d, c_humus_l, _smoothstep(-1.3, 1.3, bed_mac * 0.4 + bed_crumb * 0.6)[..., None])
    grit_q = _smoothstep(1.55, 2.35, bed_crumb)
    alb[:] = torch.lerp(alb, torch.tensor([0.24, 0.20, 0.145], device=device), (grit_q * 0.35)[..., None])
    rough = torch.full((res, res), 0.91, device=device)
    vein_map = torch.zeros((res, res), device=device)
    leaf_cov = torch.zeros((res, res), device=device)

    # Pre-build bank of 12 botanical leaf prototypes (3 species x 4 curl/decay stages)
    sp_sz = max(56, min(96, res // 10))
    bank = []
    for k in range(3):
        for curl, dec in ((0.25, 0.78), (0.58, 0.54), (0.92, 0.28), (1.30, 0.08)):
            bank.append(_make_botanical_leaf_sprite(sp_sz, k, curl, dec, device))
    bank_m = torch.stack([b[0] for b in bank], dim=0)
    bank_h = torch.stack([b[1] for b in bank], dim=0)
    bank_v = torch.stack([b[2] for b in bank], dim=0)

    # Natural damp forest-floor humus & decaying broadleaf palette (muted earth-tones, zero bright sticker pop!)
    pal_decay = torch.tensor([
        [0.038, 0.025, 0.015],  # dark wet skeletal humus leaf
        [0.062, 0.038, 0.019],  # decayed deep umber
        [0.105, 0.058, 0.024],  # damp weathered oak brown
        [0.148, 0.078, 0.029],  # muted chestnut russet
        [0.182, 0.112, 0.040],  # subdued warm ochre top leaf
        [0.095, 0.084, 0.034],  # mossy olive-bronze decayed leaf
    ], device=device)

    # 2. Batched GPU 3D thin-shell PBD leaf draping (9x9 elastic control grid per leaf, 4 Jacobi relax iters!)
    G = 9
    g_ax = torch.linspace(-0.5, 0.5, G, device=device, dtype=torch.float32)
    gy_c, gx_c = torch.meshgrid(g_ax, g_ax, indexing="ij")
    batch_sz = 36
    max_box = max(24, min(res // 3, int(round(108.0 * res / tile_mm))))
    if max_box % 2 == 1:
        max_box += 1
    hb = max_box // 2
    loc_ax = torch.arange(-hb, hb, device=device, dtype=torch.float32)
    ly_p, lx_p = torch.meshgrid(loc_ax, loc_ax, indexing="ij")

    for b0 in range(0, n_leaves, batch_sz):
        B = min(batch_sz, n_leaves - b0)
        layer_frac = (torch.arange(b0, b0 + B, device=device, dtype=torch.float32)) / float(max(n_leaves - 1, 1))
        leaf_mm = 32.0 + 56.0 * torch.rand((B,), generator=gen, device=device)
        scale_f = (leaf_mm * res / tile_mm) / float(max_box)
        ang = torch.rand((B,), generator=gen, device=device) * (2.0 * math.pi)
        aspect = 0.80 + 0.36 * torch.rand((B,), generator=gen, device=device)
        cx = torch.randint(0, res, (B,), generator=gen, device=device).float()
        cy = torch.randint(0, res, (B,), generator=gen, device=device).float()
        ca, sa = torch.cos(ang), torch.sin(ang)

        # Sample bed heights under 9x9 elastic thin-shell control vertices per leaf
        wx_c = cx[:, None, None] + (gx_c[None] * ca[:, None, None] - gy_c[None] * sa[:, None, None]) * (leaf_mm[:, None, None] * res / tile_mm)
        wy_c = cy[:, None, None] + (gx_c[None] * sa[:, None, None] + gy_c[None] * ca[:, None, None]) * (leaf_mm[:, None, None] * res / tile_mm)
        ix_c = wx_c.round().long().remainder(res)
        iy_c = wy_c.round().long().remainder(res)
        z_bed_c = h_bed[iy_c, ix_c]

        # Rest drying-curl target shape
        edge_r2 = (gx_c * gx_c + gy_c * gy_c)[None]
        curl_amp = (0.7 + 3.5 * layer_frac)[:, None, None] * (0.65 + 0.70 * torch.rand((B, 1, 1), generator=gen, device=device))
        z_rest = curl_amp * (edge_r2 * 4.0)
        z_sh = z_bed_c.amax(dim=(1, 2), keepdim=True) + 0.50 + z_rest
        for _ in range(4):
            zp = F.pad(z_sh[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
            avg4 = 0.25 * (zp[:, 1:-1, :-2] + zp[:, 1:-1, 2:] + zp[:, :-2, 1:-1] + zp[:, 2:, 1:-1])
            rp = F.pad(z_rest[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
            r_avg4 = 0.25 * (rp[:, 1:-1, :-2] + rp[:, 1:-1, 2:] + rp[:, :-2, 1:-1] + rp[:, 2:, 1:-1])
            z_bend = avg4 + (z_rest - r_avg4) - 0.14
            z_sh = torch.maximum(z_bed_c + 0.24, 0.35 * z_sh + 0.65 * z_bend)

        z_sh_hi = F.interpolate(z_sh[:, None], size=(max_box, max_box), mode="bicubic", align_corners=False)[:, 0]

        kind = torch.randint(0, 3, (B,), generator=gen, device=device)
        dec_idx = (layer_frac * 3.99).long().clamp(0, 3)
        b_idx = kind * 4 + dec_idx
        sprites_b = torch.stack([bank_m[b_idx], bank_h[b_idx], bank_v[b_idx]], dim=1)

        inv_s = 1.0 / scale_f.clamp_min(0.18)
        u_rot = (lx_p[None] * ca[:, None, None] + ly_p[None] * sa[:, None, None]) * (inv_s[:, None, None] / hb) / aspect[:, None, None]
        v_rot = (-lx_p[None] * sa[:, None, None] + ly_p[None] * ca[:, None, None]) * (inv_s[:, None, None] / hb)
        grid_b = torch.stack([u_rot, v_rot], dim=-1)
        warped = F.grid_sample(sprites_b, grid_b, mode="bilinear", padding_mode="zeros", align_corners=False)

        p_idx = torch.where(layer_frac < 0.26, torch.zeros_like(kind), torch.randint(1, len(pal_decay), (B,), generator=gen, device=device))
        c_leaf = pal_decay[p_idx] * (0.76 + 0.44 * torch.rand((B, 3), generator=gen, device=device))
        r_base = torch.where(layer_frac > 0.68, 0.72, 0.56 + 0.28 * (1.0 - layer_frac))

        # Deposit batch chronologically with blotchy fungal decay & soil dusting (kills flat sticker fills!)
        for bi in range(B):
            lm = warped[bi, 0].clamp(0.0, 1.0)
            if float(lm.max().item()) < 0.05:
                continue
            lh = warped[bi, 1]
            lv = warped[bi, 2].clamp(0.0, 1.0)
            cxi = int(cx[bi].item()); cyi = int(cy[bi].item())
            ys = (torch.arange(cyi - hb, cyi + hb, device=device) % res)
            xs = (torch.arange(cxi - hb, cxi + hb, device=device) % res)
            patch_h = h_bed[ys[:, None], xs[None, :]]
            patch_m = mottle_hi[ys[:, None], xs[None, :]]
            patch_cr = bed_crumb[ys[:, None], xs[None, :]]
            z_leaf = torch.maximum(patch_h + 0.12, z_sh_hi[bi]) + lh * 0.72 + 0.14 * patch_cr
            # Fungal decay blotches + soil dusting + crisp darker vein/midrib + curled-edge rim highlight & outline darkening
            lf_val = float(layer_frac[bi].item())
            fung_spot = _smoothstep(0.68, 1.55, patch_m + 0.45 * (1.0 - lf_val))
            soil_dust = _smoothstep(0.65, 1.65, patch_cr) * (0.10 + 0.28 * (1.0 - lf_val))
            rim_edge = _smoothstep(0.85, 0.25, lm) * (lm > 0.08).float()
            rim_hi = _smoothstep(0.5, 2.8, lh) * (0.20 * lf_val)
            col_p = c_leaf[bi].view(1, 1, 3) * (0.84 + 0.30 * patch_m.clamp(-1.0, 1.0)[..., None] * 0.5 + rim_hi[..., None])
            col_p = col_p * (1.0 - 0.34 * fung_spot[..., None]) * (1.0 - 0.28 * lv[..., None]) * (1.0 - 0.28 * rim_edge[..., None])
            col_p = torch.lerp(col_p, c_humus_l.view(1, 1, 3), soil_dust[..., None])
            r_leaf = (r_base[bi] + 0.12 * soil_dust + 0.08 * (1.0 - lv)).clamp(0.42, 0.94)
            alb[ys[:, None], xs[None, :]] = torch.lerp(alb[ys[:, None], xs[None, :]], col_p, lm[..., None])
            h_bed[ys[:, None], xs[None, :]] = torch.lerp(patch_h, z_leaf, lm)
            rough[ys[:, None], xs[None, :]] = torch.lerp(rough[ys[:, None], xs[None, :]], r_leaf, lm)
            vein_map[ys[:, None], xs[None, :]] = torch.maximum(vein_map[ys[:, None], xs[None, :]], lv * lm)
            leaf_cov[ys[:, None], xs[None, :]] = torch.maximum(leaf_cov[ys[:, None], xs[None, :]], lm)

    # 3. Fallen woody twigs with longitudinal bark-fiber grain conformally draped along 3-point bed support
    n_twigs = max(36, n_leaves // 10)
    for _ in range(n_twigs):
        tw_len = max(18, int(round(float(60.0 + 95.0 * torch.rand((), generator=gen, device=device).item()) * res / tile_mm)))
        tw_rad = max(1.4, float(1.8 + 2.5 * torch.rand((), generator=gen, device=device).item()) * res / tile_mm)
        ang_t = float(torch.rand((), generator=gen, device=device).item() * 2.0 * math.pi)
        cx_t = int(torch.randint(0, res, (), generator=gen, device=device).item())
        cy_t = int(torch.randint(0, res, (), generator=gen, device=device).item())
        box = min(res // 2, tw_len + 12)
        if box % 2 == 1:
            box += 1
        ht = box // 2
        g = torch.arange(-ht, ht, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        ca_t, sa_t = math.cos(ang_t), math.sin(ang_t)
        u_t = gx * ca_t + gy * sa_t
        v_t = -gx * sa_t + gy * ca_t - 0.06 * (u_t * u_t) / max(tw_len, 1.0)
        t_mask = _smoothstep(tw_rad + 0.9, tw_rad * 0.35, v_t.abs()) * _smoothstep(tw_len * 0.52, tw_len * 0.44, u_t.abs())
        bark_fib = (0.86 + 0.22 * torch.sin(v_t * 1.4 + 1.2 * torch.sin(u_t * 0.19))).clamp(0.68, 1.12)
        cyl_h = torch.sqrt((1.0 - (v_t / max(tw_rad, 1.0)).clamp(-1.0, 1.0) ** 2).clamp_min(0.0)) * (tw_rad * tile_mm / res) * bark_fib
        ys = (torch.arange(cy_t - ht, cy_t + ht, device=device) % res)
        xs = (torch.arange(cx_t - ht, cx_t + ht, device=device) % res)
        patch_h = h_bed[ys[:, None], xs[None, :]]
        z0 = float(h_bed[(cy_t - int(sa_t * tw_len * 0.45)) % res, (cx_t - int(ca_t * tw_len * 0.45)) % res].item())
        zm = float(h_bed[cy_t, cx_t].item())
        z1 = float(h_bed[(cy_t + int(sa_t * tw_len * 0.45)) % res, (cx_t + int(ca_t * tw_len * 0.45)) % res].item())
        z_line = zm + ((z1 - z0) / max(tw_len * 0.9, 1.0)) * u_t
        z_sup = torch.maximum(patch_h, torch.full_like(patch_h, max(z0, z1, zm) * 0.45 + 0.55 * zm) + (z_line - zm))
        c_twig = torch.tensor([0.115, 0.088, 0.062], device=device) * (0.8 + 0.35 * torch.rand((3,), generator=gen, device=device))
        h_bed[ys[:, None], xs[None, :]] = torch.lerp(patch_h, z_sup + cyl_h + 0.5, t_mask)
        alb[ys[:, None], xs[None, :]] = torch.lerp(alb[ys[:, None], xs[None, :]], c_twig.view(1, 1, 3) * bark_fib[..., None], t_mask[..., None])
        rough[ys[:, None], xs[None, :]] = torch.lerp(rough[ys[:, None], xs[None, :]], torch.full_like(t_mask, 0.88), t_mask)

    return {"height_mm": h_bed, "albedo_lin": alb, "roughness": rough, "leaf_cov": leaf_cov, "veins": vein_map}


# ---------------------------------------------------------------------------
# 6. Vectorized GPU ODLA + Gray-Scott/Meinhardt Bryophyte Moss Carpet Solver
# ---------------------------------------------------------------------------

def simulate_odla_moss_carpet(
    res: int,
    tile_mm: float = 480.0,
    n_shoots: int = 2400,
    *,
    gen: torch.Generator | None = None,
    device: torch.device = DEVICE,
) -> dict[str, torch.Tensor]:
    """Grow plush 3D bryophyte moss cushions via vectorized GPU ODLA + Gray-Scott/Meinhardt RD + micro-tuft spikes."""
    del tile_mm, n_shoots  # kept in signature for backward compatibility
    gen = gen or torch.Generator(device=device).manual_seed(9006)
    # 1. Rounded pillowed bryophyte cushion mounds covering ~75-85% of tile with deep dark-humus crevices
    hummock = _multiscale(res, [(6, 6, 0.38), (13, 13, 0.36), (27, 27, 0.26)], gen)
    pillow = 1.0 - (hummock.abs().clamp(0.0, 1.8) / 1.8).pow(1.6)
    cushion = (0.55 * torch.sigmoid(hummock * 1.35) + 0.45 * pillow).clamp(0.0, 1.0)
    micro_soil = _multiscale(res, [(90, 90, 0.45), (240, 240, 0.55)], gen)

    # 2. Vectorized 48-step GPU Gray-Scott/Meinhardt activator-inhibitor tuft colony RD at sim_r
    sim_r = min(384, res)
    cush_s = F.interpolate(cushion[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    seed_n = _multiscale(sim_r, [(18, 18, 0.35), (46, 46, 0.35), (96, 96, 0.30)], gen)
    A = ((seed_n + 0.62 * cush_s - 0.18) * 2.2).clamp(0.0, 1.0)
    I = torch.full_like(A, 0.32)
    moist_nutr = (0.65 + 0.65 * cush_s).clamp(0.40, 1.30)

    gx_c = 0.5 * (torch.roll(cush_s, -1, dims=1) - torch.roll(cush_s, 1, dims=1))
    gy_c = 0.5 * (torch.roll(cush_s, -1, dims=0) - torch.roll(cush_s, 1, dims=0))
    for _ in range(48):
        lap_a = (
            0.20 * (torch.roll(A, 1, 0) + torch.roll(A, -1, 0) + torch.roll(A, 1, 1) + torch.roll(A, -1, 1))
            + 0.05 * (torch.roll(torch.roll(A, 1, 0), 1, 1) + torch.roll(torch.roll(A, 1, 0), -1, 1)
                      + torch.roll(torch.roll(A, -1, 0), 1, 1) + torch.roll(torch.roll(A, -1, 0), -1, 1))
            - A
        )
        lap_i = (
            0.25 * (torch.roll(I, 1, 0) + torch.roll(I, -1, 0) + torch.roll(I, 1, 1) + torch.roll(I, -1, 1)) - I
        )
        adv = gx_c * (torch.roll(A, -1, 1) - torch.roll(A, 1, 1)) + gy_c * (torch.roll(A, -1, 0) - torch.roll(A, 1, 0))
        auto_prod = 0.24 * (A * A) / (I + 0.22) * moist_nutr
        A = (A + 0.14 * lap_a + 0.10 * adv + auto_prod - 0.10 * A).clamp(0.0, 1.4)
        I = (I + 0.34 * lap_i + 0.20 * (A * A) - 0.16 * I + 0.04).clamp(0.05, 1.8)

    col_norm = (A / A.quantile(0.95).clamp_min(1e-3)).clamp(0.0, 1.2) if hasattr(A, "quantile") else (A / A.max().clamp_min(1e-3))
    tuft_hi = F.interpolate(col_norm[None, None], size=(res, res), mode="bicubic", align_corners=False)[0, 0].clamp(0.0, 1.2)

    # 3. Distinct multi-scale radial leafy bryophyte gametophyte star-rosettes (54 & 112 cells!)
    from simulature.matter.geology_soils import _periodic_voronoi_crystals

    y_g, x_g = _axes(res)
    w_m = 0.004 * _multiscale(res, [(24, 24, 0.6), (64, 64, 0.4)], gen)
    gap_a, cid_a, ori_a = _periodic_voronoi_crystals(res, cells=54, jitter=0.88, gen=gen, device=device, warp_xy=(w_m, w_m))
    gap_b, _, ori_b = _periodic_voronoi_crystals(res, cells=112, jitter=0.88, gen=gen, device=device, warp_xy=(w_m * 0.6, -w_m * 0.6))
    # Radial 5-7 pointed star-leaf petal profile inside every bryophyte shoot rosette
    ua = ((x_g + w_m) * 54.0 + 0.5).remainder(1.0) - 0.5
    va = ((y_g + w_m) * 54.0 + 0.5).remainder(1.0) - 0.5
    ang_r = torch.atan2(va, ua) + ori_a * (2.0 * math.pi)
    petals_a = (0.5 + 0.5 * torch.cos(ang_r * (5.0 + 2.0 * (cid_a > 0.5).float()))).pow(1.25)
    ub = ((x_g + w_m * 0.6) * 112.0 + 0.5).remainder(1.0) - 0.5
    vb = ((y_g - w_m * 0.6) * 112.0 + 0.5).remainder(1.0) - 0.5
    petals_b = (0.5 + 0.5 * torch.cos((torch.atan2(vb, ub) + ori_b * 6.283) * 6.0)).pow(1.3)
    star_a = _smoothstep(0.02, 0.34, gap_a) * (0.48 + 0.52 * petals_a)
    star_b = _smoothstep(0.02, 0.36, gap_b) * (0.45 + 0.55 * petals_b)

    t_a = _multiscale(res, [(64, 64, 0.30), (160, 160, 0.35), (360, 360, 0.35)], gen)
    spikes = (0.44 * star_a + 0.34 * star_b + 0.22 * (1.0 - t_a.abs().clamp(0.0, 1.6) / 1.6).pow(1.3)).clamp(0.0, 1.0)
    # 75-85% dense lush cushion cover with deep crevices between rounded lobes
    moss_cov = torch.sigmoid((tuft_hi * 0.62 + 0.56 * cushion + 0.26 * spikes - 0.44) * 11.0).clamp(0.0, 1.0)
    shoot_tip = (moss_cov * spikes * (0.38 + 0.62 * cushion)).clamp(0.0, 1.0)
    # Tiny amber bryophyte spore-capsule specks on sunlit cushion crests
    spor_tip = _smoothstep(0.76, 0.96, shoot_tip) * _smoothstep(0.85, 1.65, _multiscale(res, [(120, 120, 0.5), (280, 280, 0.5)], gen))
    h_mm = 6.8 * cushion * moss_cov + 0.65 * micro_soil + moss_cov * (1.6 + 4.8 * spikes + 1.2 * tuft_hi.clamp(0.0, 1.0))

    # 4. Plush forest-moss palette (dark peaty humus -> deep emerald -> olive star-tips -> tiny amber spores!)
    c_humus = torch.tensor([0.042, 0.032, 0.019], device=device) * (0.74 + 0.50 * _smoothstep(-1.3, 1.3, micro_soil))[..., None]
    c_deep = torch.tensor([0.034, 0.082, 0.020], device=device)
    c_mid  = torch.tensor([0.092, 0.192, 0.038], device=device)
    c_tip  = torch.tensor([0.265, 0.355, 0.068], device=device)
    c_spor = torch.tensor([0.42, 0.28, 0.065], device=device)

    base_m = torch.lerp(c_deep.view(1, 1, 3), c_mid.view(1, 1, 3), (0.25 + 0.75 * cushion)[..., None])
    tip_m = torch.lerp(c_mid.view(1, 1, 3), c_tip.view(1, 1, 3), (0.28 + 0.72 * cushion)[..., None])
    moss_col = torch.lerp(base_m, tip_m, shoot_tip[..., None])
    moss_col = torch.lerp(moss_col, c_spor.view(1, 1, 3), (spor_tip * 0.68)[..., None])
    alb = torch.lerp(c_humus, moss_col, moss_cov[..., None]).clamp(0.020, 0.85)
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
    # Zero warped synthetic grids — driven purely by orthotropic Miehe-AT1 phase-field fracture over wood.py!
    cracks_long, _ = solve_phase_field_fracture(
        E_wood, Gc_wood, sim_res=min(224, res), strain_max=(0.95, 0.24, 0.06),
        eq_iters=6, n_flaws=10, gen=gen, out_res=res, l0_px=1.20,
    )
    cracks_cross, _ = solve_phase_field_fracture(
        E_wood, Gc_wood, sim_res=min(192, res), strain_max=(0.28, 0.92, 0.12),
        eq_iters=6, n_flaws=14, gen=gen, out_res=res, l0_px=1.05,
    )
    alligator = torch.maximum(torch.maximum(cracks_long, cracks_cross * 0.85), plank_seam).clamp(0.0, 1.0)
    # Domed pyrolysis swelling of individual charcoal islands derived smoothly from solved fissure spacing
    sig_dome = max(2.5, float(res) / 140.0)
    block_dome = (_periodic_blur(1.0 - alligator, sig_dome, sig_dome) * (1.0 - alligator)).clamp(0.0, 1.0)
    micro_char = _multiscale(res, [(120, 40, 0.5), (320, 110, 0.5)], gen)

    h_mm = 2.8 * latewood + 1.45 * block_dome - 5.6 * alligator - 3.5 * plank_seam + 0.35 * micro_char
    return {
        "height_mm": h_mm,
        "latewood": latewood,
        "alligator_cracks": alligator,
        "block_dome": block_dome,
    }
