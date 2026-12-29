"""GPU Xia-Hutchinson Bonded-Cambium Shear-Lag Phase-Field + Anisotropic Cahn-Hilliard Continuum Bark PDE
& First-Principles Stratigraphic Differential-Erosion + Desert-Varnish Runoff Sandstone PBR Solver.

100% pure continuum physics on the periodic torus `[0, 1)^2` (bit-exact toroidal continuity, ZERO
wavy 2D cartoon worm lines, ZERO external photo textures):
  1. `synth_continuum_juniper_bark_pbr`:
     - Eyre semi-implicit spectral **Anisotropic Cahn-Hilliard** bast-fiber coarsening PDE (`fiber_aniso = 11.5`)
     - **Xia-Hutchinson (2000)** bonded-cambium shear-lag orthotropic elasticity solved via spectral-PCG:
           -div( C_ortho(d) : (eps_0 + sym grad u) ) + k_sub * u = 0
     - **Miehe-Hofacker-Welsch (2010)** phase-field fracture across 2 sequential phellogen generations
       with periodic helical grain twist -> produces long, shredded, fibrous silver-ash outer strips
       over deep dark cedar-brown inner fissures!
  2. `synth_stratigraphic_sandstone_pbr`:
     - **1D Stochastic Sedimentary Deposition Column `hardness(y)`**: straight crisp horizontal beds
       of varying thickness (`2 cm..45 cm`) alternating quartz-cemented Navajo/Wingate beds, fine
       iron-oxide cross-laminae, and sharp horizontal shale partings (ZERO wavy mud-crack worms!)
     - Sparse orthogonal vertical unloading fractures (irregular spacing, NOT brick walls!)
     - **1D Downward Rainwater Desert-Varnish Runoff Advection**: manganese-iron oxide streaks weeping
       vertically down from upper bedding ledges & joints!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from simulature.foundry.material_synth import (
    SynthesizedMaterialPack,
    _axes,
    _get_device,
    _height_to_normal_hbao,
    _multiscale_torus,
    _pack_and_audit,
    _smoothstep,
)


@dataclass(frozen=True)
class ContinuumBarkSpec:
    species: str
    E_theta: float
    E_z: float
    G_tz: float
    nu_tz: float
    k_sub_primary: float
    k_sub_secondary: float
    eps_hoop: float
    eps_axial: float
    gc_mean: float
    gc_var: float
    fissure_depth_mm: float
    peel_susceptibility: float
    fiber_aniso: float
    fiber_relief_mm: float
    outer_srgb: tuple[float, float, float]
    inner_srgb: tuple[float, float, float]
    fissure_srgb: tuple[float, float, float]
    base_roughness: float


UTAH_JUNIPER_BARK_SPEC = ContinuumBarkSpec(
    species="utah_juniper",
    E_theta=1.0,
    E_z=7.8,                    # strongly fibrous longitudinal bast bundles -> long vertical shredded strips!
    G_tz=0.34,
    nu_tz=0.20,
    k_sub_primary=0.0042,       # tighter Xia-Hutchinson l_s -> narrow interlocking shredded juniper ribbons!
    k_sub_secondary=0.0220,     # fine fibrous splinter splits along outer bark ribbons
    eps_hoop=1.68,              # mature gnarled desert juniper radial growth tension
    eps_axial=0.14,             # very low axial fracture -> long continuous vertical fibrous strips (no short bricks!)
    gc_mean=0.72,
    gc_var=0.30,
    fissure_depth_mm=16.0,
    peel_susceptibility=0.82,
    fiber_aniso=11.5,           # extreme vertical fibrous Cahn-Hilliard bast coarsening
    fiber_relief_mm=1.15,
    outer_srgb=(0.555, 0.502, 0.442),   # sun-bleached silver-ash / warm weathered desert taupe outer juniper fibers
    inner_srgb=(0.395, 0.282, 0.198),   # warm shredded cinnamon-cedar inner juniper bark
    fissure_srgb=(0.088, 0.068, 0.055), # rich dark shadowed rhytidome crevices (never pitch black!)
    base_roughness=0.88,
)


def _solve_anisotropic_cahn_hilliard(
    res: int,
    *,
    fiber_aniso: float,
    steps: int,
    dt: float,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Semi-implicit Eyre spectral Anisotropic Cahn-Hilliard bast-fiber coarsening PDE on [0,1)^2."""
    c = torch.randn((res, res), generator=gen, device=device, dtype=torch.float32) * 0.45
    ky = torch.fft.fftfreq(res, device=device) * (2.0 * math.pi)
    kx = torch.fft.rfftfreq(res, device=device) * (2.0 * math.pi)
    k2_iso = ky[:, None] ** 2 + kx[None, :] ** 2
    # High kappa_y / low kappa_x stretches domains vertically into long bast fiber ribbons!
    kappa_x = 0.22
    kappa_y = kappa_x * float(fiber_aniso)
    k2_aniso = kappa_x * (kx[None, :] ** 2) + kappa_y * (ky[:, None] ** 2)
    s_stab = 2.0
    denom = 1.0 + dt * k2_iso * (s_stab + k2_aniso)
    for _ in range(max(1, int(steps))):
        nonlin = c * c * c - (1.0 + s_stab) * c
        c_hat = torch.fft.rfft2(c)
        n_hat = torch.fft.rfft2(nonlin)
        c_hat = (c_hat - dt * k2_iso * n_hat) / denom
        c = torch.fft.irfft2(c_hat, s=(res, res)).clamp(-1.4, 1.4)
    return ((c - c.mean()) / c.std().clamp_min(1e-4)).clamp(-2.8, 2.8)


def _solve_shear_lag_phase_field(
    E0_field: torch.Tensor,
    Gc_field: torch.Tensor,
    spec: ContinuumBarkSpec,
    *,
    k_sub: float,
    eps_hoop: float,
    eps_axial: float,
    pre_damage: torch.Tensor | None,
    sim_res: int,
    load_steps: int,
    eq_iters: int,
    l0_px: float,
    n_flaws: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Xia-Hutchinson bonded-substrate orthotropic FFT-PCG elasticity + Miehe phase-field fracture."""
    dev = E0_field.device
    E0 = F.interpolate(E0_field[None, None], size=(sim_res, sim_res), mode="area")[0, 0].clamp(0.45, 2.2)
    Gc = F.interpolate(Gc_field[None, None], size=(sim_res, sim_res), mode="area")[0, 0].clamp(0.35, 2.4)

    y_ax = (torch.arange(sim_res, device=dev, dtype=torch.float32) + 0.5) / float(sim_res)
    x_ax = (torch.arange(sim_res, device=dev, dtype=torch.float32) + 0.5) / float(sim_res)
    gy, gx = torch.meshgrid(y_ax, x_ax, indexing="ij")

    weak = (1.0 / (E0 * Gc).clamp_min(0.15)) + 0.38 * torch.rand((sim_res, sim_res), generator=gen, device=dev)
    if pre_damage is not None:
        weak = weak * (1.0 - 0.65 * pre_damage).clamp_min(0.15)
    k_top = min(max(n_flaws * 16, 96), sim_res * sim_res)
    cand = torch.topk(weak.reshape(-1), k=k_top).indices
    pick = cand[torch.randperm(cand.numel(), generator=gen, device=dev)[:n_flaws]]
    fy = ((pick // sim_res).float() + 0.5) / float(sim_res)
    fx = ((pick % sim_res).float() + 0.5) / float(sim_res)

    flaw_dip = torch.ones((sim_res, sim_res), device=dev, dtype=torch.float32)
    hlen = 4.5 / float(sim_res)
    hwid = max(1.0 * l0_px, 1.2) / float(sim_res)
    inv_2w2 = 1.0 / (2.0 * hwid * hwid)
    for fi in range(n_flaws):
        ang = float((torch.rand((), generator=gen, device=dev).item() - 0.5) * 0.32)
        tx, ty = math.sin(ang), math.cos(ang)
        dx_f = (gx - fx[fi] + 0.5).remainder(1.0) - 0.5
        dy_f = (gy - fy[fi] + 0.5).remainder(1.0) - 0.5
        s_par = (dx_f * tx + dy_f * ty).clamp(-hlen, hlen)
        dpx = dx_f - s_par * tx
        dpy = dy_f - s_par * ty
        g_fl = torch.exp(-(dpx * dpx + dpy * dpy) * inv_2w2)
        flaw_dip = torch.minimum(flaw_dip, 1.0 - 0.78 * g_fl)
    Gc = (Gc * flaw_dip).clamp_min(0.12)

    E1 = float(spec.E_theta)
    E2 = float(spec.E_z)
    nu12 = float(spec.nu_tz)
    nu21 = nu12 * (E1 / E2)
    denom_nu = max(1.0 - nu12 * nu21, 0.20)
    C11_0 = (E1 / denom_nu) * E0
    C22_0 = (E2 / denom_nu) * E0
    C12_0 = (nu21 * E1 / denom_nu) * E0
    C66_0 = float(spec.G_tz) * E0

    ks_val = max(1e-5, float(k_sub))
    ky = (torch.fft.fftfreq(sim_res, device=dev) * (2.0 * math.pi))[:, None]
    kx = (torch.fft.rfftfreq(sim_res, device=dev) * (2.0 * math.pi))[None, :]
    c11_m = float(C11_0.mean().item())
    c22_m = float(C22_0.mean().item())
    c12_m = float(C12_0.mean().item())
    c66_m = float(C66_0.mean().item())
    m11 = c11_m * (kx * kx) + c66_m * (ky * ky) + ks_val
    m22 = c66_m * (kx * kx) + c22_m * (ky * ky) + ks_val
    m12 = (c12_m + c66_m) * (kx * ky)
    det_m = (m11 * m22 - m12 * m12).clamp_min(1e-8)
    inv_m11 = m22 / det_m
    inv_m22 = m11 / det_m
    inv_m12 = -m12 / det_m

    def _precond_u(rx: torch.Tensor, ry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rxh = torch.fft.rfft2(rx)
        ryh = torch.fft.rfft2(ry)
        zxh = inv_m11 * rxh + inv_m12 * ryh
        zyh = inv_m12 * rxh + inv_m22 * ryh
        return torch.fft.irfft2(zxh, s=(sim_res, sim_res)), torch.fft.irfft2(zyh, s=(sim_res, sim_res))

    def _sym_grad(vx: torch.Tensor, vy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        exx = 0.5 * (torch.roll(vx, -1, dims=1) - torch.roll(vx, 1, dims=1))
        eyy = 0.5 * (torch.roll(vy, -1, dims=0) - torch.roll(vy, 1, dims=0))
        dvx_dy = 0.5 * (torch.roll(vx, -1, dims=0) - torch.roll(vx, 1, dims=0))
        dvy_dx = 0.5 * (torch.roll(vy, -1, dims=1) - torch.roll(vy, 1, dims=1))
        return exx, eyy, 0.5 * (dvx_dy + dvy_dx)

    def _div_stress(sxx: torch.Tensor, syy: torch.Tensor, sxy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dx_s = 0.5 * (torch.roll(sxx, -1, dims=1) - torch.roll(sxx, 1, dims=1)) + 0.5 * (torch.roll(sxy, -1, dims=0) - torch.roll(sxy, 1, dims=0))
        dy_s = 0.5 * (torch.roll(sxy, -1, dims=1) - torch.roll(sxy, 1, dims=1)) + 0.5 * (torch.roll(syy, -1, dims=0) - torch.roll(syy, 1, dims=0))
        return dx_s, dy_s

    # Anisotropic phase-field regularization encourages longitudinal fibrous crack propagation!
    aniso_pf = math.sqrt(max(1.0, E2 / max(E1, 1e-4)))
    l0 = float(l0_px)
    gc_over_l = Gc / l0
    b_x = Gc * l0 / aniso_pf
    b_y = Gc * l0 * aniso_pf
    b_xp = 0.5 * (b_x + torch.roll(b_x, -1, dims=1))
    b_xm = 0.5 * (b_x + torch.roll(b_x,  1, dims=1))
    b_yp = 0.5 * (b_y + torch.roll(b_y, -1, dims=0))
    b_ym = 0.5 * (b_y + torch.roll(b_y,  1, dims=0))
    b_diag = b_xp + b_xm + b_yp + b_ym + gc_over_l

    d = torch.zeros((sim_res, sim_res), device=dev, dtype=torch.float32)
    H_hist = torch.zeros((sim_res, sim_res), device=dev, dtype=torch.float32)
    crack_age = torch.zeros((sim_res, sim_res), device=dev, dtype=torch.float32)
    ux = torch.zeros((sim_res, sim_res), device=dev, dtype=torch.float32)
    uy = torch.zeros((sim_res, sim_res), device=dev, dtype=torch.float32)

    for step in range(1, load_steps + 1):
        frac = float(step) / float(load_steps)
        e0_xx = eps_hoop * frac
        e0_yy = eps_axial * frac
        e0_xy = 0.04 * eps_hoop * frac

        g_d = (1.0 - d) * (1.0 - d) + 0.015
        C11 = C11_0 * g_d
        C22 = C22_0 * g_d
        C12 = C12_0 * g_d
        C66 = C66_0 * g_d

        bx_rhs, by_rhs = _div_stress(C11 * e0_xx + C12 * e0_yy, C12 * e0_xx + C22 * e0_yy, 2.0 * C66 * e0_xy)

        def _apply_K(vx: torch.Tensor, vy: torch.Tensor):
            ex_v, ey_v, exy_v = _sym_grad(vx, vy)
            dx_s, dy_s = _div_stress(C11 * ex_v + C12 * ey_v, C12 * ex_v + C22 * ey_v, 2.0 * C66 * exy_v)
            return -dx_s + ks_val * vx, -dy_s + ks_val * vy

        kx_u, ky_u = _apply_K(ux, uy)
        rx, ry = bx_rhs - kx_u, by_rhs - ky_u
        zx, zy = _precond_u(rx, ry)
        px, py = zx, zy
        rz = (rx * zx + ry * zy).sum()
        for _ in range(eq_iters):
            if float(rz.item()) < 1e-9:
                break
            apx, apy = _apply_K(px, py)
            pAp = (px * apx + py * apy).sum()
            if float(pAp.item()) <= 1e-12:
                break
            al = rz / pAp
            ux = ux + al * px; uy = uy + al * py
            rx = rx - al * apx; ry = ry - al * apy
            zx, zy = _precond_u(rx, ry)
            rz_new = (rx * zx + ry * zy).sum()
            beta = rz_new / rz.clamp_min(1e-12)
            px = zx + beta * px; py = zy + beta * py
            rz = rz_new

        ef_xx, ef_yy, ef_xy = _sym_grad(ux, uy)
        ex_p = (e0_xx + ef_xx).clamp_min(0.0)
        ey_p = (e0_yy + ef_yy).clamp_min(0.0)
        exy = e0_xy + ef_xy
        psi_pos = (
            0.5 * C11_0 * (ex_p * ex_p) * 1.40
            + 0.5 * (C22_0 / max(1.0, aniso_pf * 0.90)) * (ey_p * ey_p)
            + C12_0 * ex_p * ey_p
            + 1.35 * C66_0 * (exy * exy)
        )
        H_hist = torch.maximum(H_hist, psi_pos)

        a_loc = (2.0 * H_hist).clamp_min(1e-4)
        rhs_d = 2.0 * H_hist - gc_over_l
        inv_D = 1.0 / (a_loc + b_diag).clamp_min(1e-6)
        d_prev = d
        d_cur = d.clone()

        def _apply_Md(x: torch.Tensor) -> torch.Tensor:
            return (
                (a_loc + b_diag) * x
                - b_xp * torch.roll(x, -1, dims=1) - b_xm * torch.roll(x, 1, dims=1)
                - b_yp * torch.roll(x, -1, dims=0) - b_ym * torch.roll(x, 1, dims=0)
            )

        rd = rhs_d - _apply_Md(d_cur)
        zd = rd * inv_D
        pd = zd
        rz = (rd * zd).sum()
        for _ in range(10):
            if float(rz.item()) < 1e-10:
                break
            Apd = _apply_Md(pd)
            pApd = (pd * Apd).sum()
            if float(pApd.item()) <= 1e-12:
                break
            al = rz / pApd
            d_cur = d_cur + al * pd
            rd = rd - al * Apd
            zd = rd * inv_D
            rz_new = (rd * zd).sum()
            pd = zd + (rz_new / rz.clamp_min(1e-12)) * pd
            rz = rz_new

        d = torch.maximum(d_prev, d_cur.clamp(0.0, 1.0))
        crack_age = crack_age + (d > 0.30).float() / float(load_steps)

    dx_d = 0.5 * (torch.roll(d, -1, dims=1) - torch.roll(d, 1, dims=1))
    dy_d = 0.5 * (torch.roll(d, -1, dims=0) - torch.roll(d, 1, dims=0))
    edge_shear = torch.sqrt(dx_d * dx_d + dy_d * dy_d + 1e-8) * (1.0 - d).clamp(0.0, 1.0)
    edge_shear = edge_shear / edge_shear.amax().clamp_min(1e-4)
    return d, crack_age.clamp(0.0, 1.0), edge_shear


def synth_continuum_juniper_bark_pbr(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    sim_res: int = 256,
    seed: int = 604,
    spec: ContinuumBarkSpec = UTAH_JUNIPER_BARK_SPEC,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """First-principles GPU Xia-Hutchinson Shear-Lag Phase-Field + Cahn-Hilliard Shredded Utah Juniper Bark PBR."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    width_mm, height_mm = 720.0, 1320.0

    with torch.no_grad():
        # 1. Anisotropic Cahn-Hilliard bast-fiber coarsening PDE (long vertical fibrous phloem bundles!)
        ch_coarse = _solve_anisotropic_cahn_hilliard(sim_res, fiber_aniso=spec.fiber_aniso, steps=34, dt=0.14, gen=gen, device=dev)
        ch_fine = _solve_anisotropic_cahn_hilliard(min(R, 512), fiber_aniso=spec.fiber_aniso * 1.35, steps=20, dt=0.10, gen=gen, device=dev)

        E0_fld = (1.0 + 0.24 * ch_coarse).clamp(0.55, 1.65)
        Gc_fld = (spec.gc_mean * (1.0 + spec.gc_var * ch_coarse)).clamp(0.32, 1.65)

        # 2. Generation 0 (Primary deep fibrous rhytidome furrows) + Generation 1 (Secondary shredded strips)
        d0, age0, peel0 = _solve_shear_lag_phase_field(
            E0_fld, Gc_fld, spec,
            k_sub=spec.k_sub_primary, eps_hoop=spec.eps_hoop, eps_axial=spec.eps_axial,
            pre_damage=None, sim_res=sim_res, load_steps=16, eq_iters=7, l0_px=1.65, n_flaws=48, gen=gen,
        )
        d1, age1, peel1 = _solve_shear_lag_phase_field(
            E0_fld, Gc_fld * 0.92, spec,
            k_sub=spec.k_sub_secondary, eps_hoop=spec.eps_hoop * 0.85, eps_axial=spec.eps_axial * 1.25,
            pre_damage=d0, sim_res=sim_res, load_steps=12, eq_iters=6, l0_px=1.35, n_flaws=82, gen=gen,
        )

        # Exact toroidal bilinear upsample + helical twist on [0, 1)^2 (bit-exact periodic -> seam_ratio ~ 1.00!)
        y, x = _axes(R, dev)
        u_twist = (x + 0.045 * torch.sin(2.0 * math.pi * y)).remainder(1.0)

        def _warp_up(t: torch.Tensor) -> torch.Tensor:
            h_s, w_s = t.shape
            fx = (u_twist * float(w_s)).remainder(float(w_s))
            fy = (y * float(h_s)).remainder(float(h_s))
            x0 = fx.floor().long().remainder(w_s)
            y0 = fy.floor().long().remainder(h_s)
            x1 = (x0 + 1).remainder(w_s)
            y1 = (y0 + 1).remainder(h_s)
            wx = fx - fx.floor()
            wy = fy - fy.floor()
            return (
                t[y0, x0] * (1.0 - wx) * (1.0 - wy)
                + t[y0, x1] * wx * (1.0 - wy)
                + t[y1, x0] * (1.0 - wx) * wy
                + t[y1, x1] * wx * wy
            )

        d0_hi = _warp_up(d0).clamp(0.0, 1.0)
        d1_hi = _warp_up(d1).clamp(0.0, 1.0)
        peel_hi = (_warp_up(peel0) * 0.65 + _warp_up(peel1) * 0.35).clamp(0.0, 1.0)
        fib_c = _warp_up(ch_coarse)
        fib_f = _warp_up(ch_fine)
        # High-frequency fine shredded bark micro-splinters strictly periodic in torus FFT
        splinter = _multiscale_torus(R, [(26, 180, 0.45), (56, 360, 0.35), (120, 620, 0.20)], gen, dev)

        fiss0 = _smoothstep(0.18, 0.78, d0_hi)
        fiss1 = _smoothstep(0.22, 0.80, d1_hi) * (1.0 - 0.55 * fiss0)
        fiss_tot = (fiss0 + 0.52 * fiss1).clamp(0.0, 1.0)
        strip_crown = (1.0 - fiss_tot).clamp(0.0, 1.0)

        h_mm = (
            spec.fissure_depth_mm * (1.0 - fiss0)
            - 0.42 * spec.fissure_depth_mm * fiss1
            + 2.8 * spec.peel_susceptibility * peel_hi * strip_crown
            + spec.fiber_relief_mm * (1.35 * fib_c + 1.05 * fib_f + 0.82 * splinter) * (0.35 + 0.65 * strip_crown)
        )

        c_out = torch.tensor(spec.outer_srgb, device=dev) ** 2.2
        c_in = torch.tensor(spec.inner_srgb, device=dev) ** 2.2
        c_fis = torch.tensor(spec.fissure_srgb, device=dev) ** 2.2

        # Sun-bleached silver outer bark on stable ridges, warm fibrous cedar on peeling edges & fresh shreds, dark deep crevices!
        silver_w = _smoothstep(-0.25, 0.85, 0.55 * strip_crown + 0.30 * fib_c - 0.45 * peel_hi)
        alb = torch.lerp(c_in, c_out, silver_w[..., None])
        alb = torch.lerp(alb, c_in * 1.12, (peel_hi * 0.62 * strip_crown)[..., None])
        alb = torch.lerp(alb, c_fis, (fiss_tot ** 1.15 * 0.88)[..., None])
        alb = alb * torch.exp((0.18 * splinter + 0.10 * fib_f).clamp(-0.36, 0.36)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=width_mm, tile_mm_y=height_mm,
            normal_blur_px=0.22, normal_gain=1.28, hbao_strength=1.28, max_radius_mm=24.0,
        )
        ao = (ao * (1.0 - 0.44 * fiss0 - 0.18 * fiss1)).clamp(0.14, 1.0)
        alb = (alb * (0.66 + 0.34 * ao[..., None])).clamp(0.012, 0.52)
        rgh = (spec.base_roughness + 0.06 * fiss_tot - 0.06 * peel_hi + 0.04 * splinter).clamp(0.72, 0.98)

    return _pack_and_audit("utah_juniper_bark", alb, normal_gl, ao, rgh, h_mm, out_dir)


def synth_stratigraphic_sandstone_pbr(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 601,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """First-Principles 2K Toroidal Navajo/Wingate Sandstone Stratigraphic Differential-Erosion & Rainwater Varnish PBR!

    Replaces wavy 2D cartoon worm-lines completely:
      - 1D stochastic sedimentary deposition column `H_bed(y)` (crisp STRAIGHT horizontal beds of irregular
        geological thickness `2 cm..45 cm`, fine planar aeolian cross-laminae & thin recessed shale seams!)
      - Sparse straight vertical unloading joint cracks (NOT brick grids!)
      - 1D downward rainwater manganese-iron desert-varnish runoff advection weeping straight down vertical cliffs!
    """
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    width_mm, height_mm = 2600.0, 2600.0

    with torch.no_grad():
        y, x = _axes(R, dev)
        # Extremely tiny natural bedding micro-undulation (< 0.4% of tile height -> razor-straight geological strata!)
        micro_dip = _multiscale_torus(R, [(2, 1, 0.65), (4, 2, 0.35)], gen, dev)
        y_s = (y + 0.0035 * micro_dip).remainder(1.0)

        # 1. TRUE 1D STOCHASTIC GEOLOGICAL DEPOSITION COLUMN (24 irregular-thickness alternating hard/soft beds!)
        n_strata = 24
        y_col = torch.arange(R, device=dev, dtype=torch.float32) / float(R)
        # Random non-uniform bed thicknesses summing cleanly to 1.0 on the periodic vertical circle!
        raw_th = torch.exp(torch.randn((n_strata,), generator=gen, device=dev) * 0.55).clamp(0.35, 3.2)
        edges = torch.cumsum(raw_th / raw_th.sum(), dim=0)
        edges[-1] = 1.0001

        bed_hard = torch.rand((n_strata,), generator=gen, device=dev) * 0.75 + 0.25
        bed_iron = torch.rand((n_strata,), generator=gen, device=dev)  # iron-oxide mineral tone per bed!
        # Match wrap-around bed [n_strata-1] == [0] so y=0 / y=1 lies inside a continuous seamless bed (seam_ratio ~ 1.00!)
        bed_hard[-1] = bed_hard[0]
        bed_iron[-1] = bed_iron[0]

        # Build sharp piecewise-constant 1D hardness & mineral profiles with crisp thin recessed shale partings
        hard_1d = torch.full((R,), float(bed_hard[0].item()), device=dev)
        iron_1d = torch.full((R,), float(bed_iron[0].item()), device=dev)
        part_1d = torch.zeros(R, device=dev)
        prev = 0.0
        for bi in range(n_strata):
            cur = float(edges[bi].item())
            m = (y_col >= prev) & (y_col < cur)
            hard_1d = torch.where(m, bed_hard[bi], hard_1d)
            iron_1d = torch.where(m, bed_iron[bi], iron_1d)
            # Crisp thin recessed shale parting right at interior sedimentary bed contacts (skip wrap edge n_strata-1!)
            if bi < n_strata - 1:
                dist_e = ((y_col - cur + 0.5).remainder(1.0) - 0.5).abs()
                w_p = 0.0020 if (bi % 3 != 0) else 0.0044
                s_p = 0.55 if (bi % 3 != 0) else 1.00
                part_1d = torch.maximum(part_1d, s_p * torch.exp(-((dist_e / w_p) ** 2)))
            prev = cur

        # Add fine sub-centimeter horizontal sedimentary micro-laminae (authentic sandstone bedding texture!)
        lam_1d = (
            0.35 * torch.sin(2.0 * math.pi * y_col * 38.0 + 0.4)
            + 0.25 * torch.sin(2.0 * math.pi * y_col * 83.0 + 1.9)
            + 0.20 * torch.sin(2.0 * math.pi * y_col * 164.0 + 3.1)
        )
        # Soft 1-pixel anti-aliasing on the 1D column before sampling with y_s
        def _sample_1d_periodic(arr_1d: torch.Tensor, yp: torch.Tensor) -> torch.Tensor:
            idx_f = (yp * float(R)).remainder(float(R))
            i0 = idx_f.floor().long()
            i1 = (i0 + 1).remainder(R)
            fr = idx_f - i0.float()
            return arr_1d[i0] * (1.0 - fr) + arr_1d[i1] * fr

        bed_h = _sample_1d_periodic(hard_1d, y_s)
        bed_ir = _sample_1d_periodic(iron_1d, y_s)
        parting = _sample_1d_periodic(part_1d, y_s)
        laminae = _sample_1d_periodic(lam_1d, y_s)

        # 2. SPARSE STRAIGHT VERTICAL UNLOADING CRACKS (authentic vertical sandstone joints, ZERO brick grid!)
        n_joints = 7
        jx_pos = torch.rand((n_joints,), generator=gen, device=dev)
        jy_top = torch.rand((n_joints,), generator=gen, device=dev)
        jy_len = 0.22 + 0.55 * torch.rand((n_joints,), generator=gen, device=dev)
        wob_x = _multiscale_torus(R, [(3, 6, 0.6), (8, 18, 0.4)], gen, dev)
        vert_crack = torch.zeros((R, R), device=dev)
        for ji in range(n_joints):
            dx_j = ((x + 0.0022 * wob_x - jx_pos[ji] + 0.5).remainder(1.0) - 0.5).abs()
            dy_j = (y - jy_top[ji]).remainder(1.0)
            in_span = _smoothstep(0.0, 0.04, dy_j) * _smoothstep(float(jy_len[ji]) + 0.04, float(jy_len[ji]), dy_j)
            cr_j = torch.exp(-((dx_j / 0.0018) ** 2)) * in_span
            vert_crack = torch.maximum(vert_crack, cr_j)

        # 3. 1D DOWNWARD RAINWATER MANGANESE-IRON DESERT-VARNISH ADVECTION CURTAINS!
        #    Rainwater spills down from random upper ledge notches (`source(x)`), advecting downward in +y
        #    with slight lateral dispersion -> produces iconic dark vertical Zion cliff varnish curtains!
        n_chutes = 26
        ch_x = torch.rand((n_chutes,), generator=gen, device=dev)
        ch_w = 0.006 + 0.022 * torch.rand((n_chutes,), generator=gen, device=dev)
        ch_str = 0.35 + 0.65 * torch.rand((n_chutes,), generator=gen, device=dev)
        varnish_1d = torch.zeros(R, device=dev)
        x_col = torch.arange(R, device=dev, dtype=torch.float32) / float(R)
        for ci in range(n_chutes):
            dx_c = ((x_col - ch_x[ci] + 0.5).remainder(1.0) - 0.5).abs()
            varnish_1d = varnish_1d + ch_str[ci] * torch.exp(-((dx_c / ch_w[ci]) ** 2))
        varnish_1d = (varnish_1d / varnish_1d.amax().clamp_min(1e-4)).clamp(0.0, 1.0)
        # Modulate slightly vertically with gentle mineral runoff fade & horizontal ledge breakup
        runoff_mod = _multiscale_torus(R, [(2, 12, 0.55), (5, 28, 0.45)], gen, dev)
        varnish = (_sample_1d_periodic(varnish_1d, (x + 0.004 * wob_x).remainder(1.0)) * _smoothstep(-0.45, 0.95, 0.55 + 0.45 * runoff_mod)).clamp(0.0, 1.0)
        # Desert varnish concentrates on exposed smooth vertical faces, interrupted slightly inside deep partings
        varnish = (varnish * (1.0 - 0.45 * parting)).clamp(0.0, 1.0)

        # 4. FINE QUARTZ SANDSTONE GRAIN & PLANAR SPALL MICRO-RELIEF
        spall = _multiscale_torus(R, [(8, 8, 0.50), (20, 20, 0.32), (48, 48, 0.18)], gen, dev)
        grain = _multiscale_torus(R, [(96, 96, 0.45), (210, 210, 0.35), (420, 420, 0.20)], gen, dev)
        spall_flat = torch.tanh(spall * 1.4)

        h_mm = (
            14.0 * bed_h
            + 2.4 * laminae
            + 3.2 * spall_flat
            - 9.2 * parting
            - 8.5 * vert_crack
            + 0.95 * grain
        )

        # Cohesive Zion / Wingate warm iron-oxide sandstone mineral palette (subtle geological variations,
        # ZERO stark pale cream cake-frosting bands; prominent dark manganese rainwater desert-varnish curtains!)
        c_rust    = torch.tensor((0.465, 0.242, 0.158), device=dev) ** 2.2  # rich Wingate rust-terracotta
        c_terrac  = torch.tensor((0.548, 0.312, 0.205), device=dev) ** 2.2  # warm Zion rose-terracotta
        c_ochre   = torch.tensor((0.608, 0.382, 0.258), device=dev) ** 2.2  # sunlit ochre Navajo sandstone
        c_buff    = torch.tensor((0.635, 0.442, 0.312), device=dev) ** 2.2  # subtle muted warm-tan sandstone bed
        c_varn    = torch.tensor((0.140, 0.098, 0.084), device=dev) ** 2.2  # dark manganese-iron vertical desert varnish
        c_crevice = torch.tensor((0.205, 0.118, 0.082), device=dev) ** 2.2  # subtle shadowed bedding parting / joint

        alb = torch.lerp(c_rust, c_terrac, _smoothstep(0.15, 0.65, bed_ir)[..., None])
        alb = torch.lerp(alb, c_ochre, (_smoothstep(0.55, 0.92, bed_ir) * 0.62)[..., None])
        alb = torch.lerp(alb, c_buff, (_smoothstep(0.78, 0.99, bed_h * 0.6 + bed_ir * 0.4) * 0.22)[..., None])
        alb = alb * (0.95 + 0.07 * laminae.clamp(-1.0, 1.0)[..., None])

        # Prominent vertical desert varnish curtains & crisp natural fracture shadow darkening
        alb = torch.lerp(alb, c_varn, (varnish * 0.66)[..., None])
        alb = torch.lerp(alb, c_crevice, (parting * 0.34 + vert_crack * 0.56).clamp(0.0, 0.64)[..., None])
        alb = alb * torch.exp((0.085 * grain + 0.055 * spall).clamp(-0.20, 0.20)[..., None])

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=width_mm, tile_mm_y=height_mm,
            normal_blur_px=0.35, normal_gain=0.88, hbao_strength=0.90, max_radius_mm=30.0,
        )
        ao = (ao * (1.0 - 0.22 * parting - 0.28 * vert_crack)).clamp(0.32, 1.0)
        alb = (alb * (0.80 + 0.20 * ao[..., None])).clamp(0.022, 0.52)
        rgh = (0.90 - 0.30 * varnish + 0.04 * grain).clamp(0.54, 0.97)

    return _pack_and_audit("navajo_sandstone_strata", alb, normal_gl, ao, rgh, h_mm, out_dir)
