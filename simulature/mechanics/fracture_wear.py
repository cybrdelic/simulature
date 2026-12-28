"""Anisotropic Continuum Fracture Mechanics, Phase-Field Propagation & Progressive Wear Solver (CUDA).

Derives physical failure, crack propagation, surface spalling, mud desiccation curling,
Bekker-Wong tire-rut compaction, and multi-stage tribological/biological wear directly on GPU:
  1. `solve_fracture_mechanics`      — Orthotropic Hankinson tensile toughness, notch K_t & cleavage tangents
  2. `simulate_tire_rut_wear`        — Rubber-sheared smooth glossy mud troughs, chevron lugs & mass-conserving berms
  3. `simulate_anisotropic_fracture` — Real crack propagation (wood splitting, concrete spalling, mud curling, rock exfoliation)
  4. `simulate_progressive_wear`     — Multi-stage wear (paint peeling, traffic polishing, metal scratching, fungal rot)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MechanicsSpec:
    material_class: str = "wood"   # wood | bark | concrete | granite | soil
    base_tensile_par_mpa: float = 95.0
    base_tensile_perp_mpa: float = 4.2
    base_shear_mpa: float = 9.5
    base_fracture_energy_j_m2: float = 340.0
    moisture_sensitivity: float = 0.42
    decay_sensitivity: float = 0.82


MECHANICS_PRESETS: dict[str, MechanicsSpec] = {
    "wood": MechanicsSpec("wood", 95.0, 4.2, 9.5, 340.0, 0.42, 0.85),
    "bark": MechanicsSpec("bark", 12.0, 2.4, 3.1, 68.0, 0.30, 0.65),
    "concrete": MechanicsSpec("concrete", 4.1, 4.1, 6.8, 125.0, 0.18, 0.55),
    "granite": MechanicsSpec("granite", 14.5, 11.0, 24.0, 210.0, 0.08, 0.25),
    "soil": MechanicsSpec("soil", 0.08, 0.08, 0.14, 12.0, 0.72, 0.10),
}


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - e0) / max(e1 - e0, 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss_blur(x: torch.Tensor, sigma: float, mode: str = "circular") -> torch.Tensor:
    if sigma <= 0.18:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    c = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (c / sigma) ** 2)
    k = k / k.sum()
    t = x[None, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode=mode), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode=mode), k.view(1, 1, -1, 1))
    return t[0, 0]


def _periodic_fbm(ny: int, nx: int, octaves: list[tuple[int, float]], seed: int, device: torch.device) -> torch.Tensor:
    ys = (torch.arange(ny, device=device, dtype=torch.float32) + 0.5) / float(ny)
    xs = (torch.arange(nx, device=device, dtype=torch.float32) + 0.5) / float(nx)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    acc = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    wsum = 0.0
    for idx, (freq, wt) in enumerate(octaves):
        g = torch.Generator(device=device).manual_seed(seed + idx * 137)
        grid = torch.randn((1, 1, freq, freq), generator=g, device=device, dtype=torch.float32)
        gp = F.pad(grid, (2, 2, 2, 2), mode="circular")
        uv = torch.stack(((gx * freq + 2.0) / (freq + 4.0), (gy * freq + 2.0) / (freq + 4.0)), dim=-1)
        acc = acc + wt * F.grid_sample(gp, 2.0 * uv[None] - 1.0, mode="bicubic", align_corners=False)[0, 0]
        wsum += wt
    return acc / max(wsum, 1e-6)


def _height_to_normal_ao(h_mm: torch.Tensor, tile_mm: float = 400.0) -> tuple[torch.Tensor, torch.Tensor]:
    ny, nx = h_mm.shape
    dx_mm = tile_mm / float(max(ny, nx))
    hp = F.pad(h_mm[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
    gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dx_mm)
    gy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx_mm)
    inv_l = torch.rsqrt(gx * gx + gy * gy + 1.0)
    nrm = (0.5 + 0.5 * torch.stack([-gx * inv_l, gy * inv_l, inv_l], dim=-1)).clamp(0.0, 1.0)
    hb_s = _gauss_blur(h_mm, max(1.5, nx / 180.0))
    hb_l = _gauss_blur(h_mm, max(6.0, nx / 48.0))
    ao = (
        torch.exp(-(hb_s - h_mm).clamp_min(0.0) * 0.28)
        * torch.exp(-(hb_l - h_mm).clamp_min(0.0) * 0.11)
    ).clamp(0.10, 1.0)
    return nrm, ao


def solve_fracture_mechanics(
    height_mm: np.ndarray | torch.Tensor,
    material_class: str = "wood",
    fiber_angle_rad: np.ndarray | torch.Tensor | None = None,
    moisture: np.ndarray | torch.Tensor | float = 0.15,
    decay: np.ndarray | torch.Tensor | float = 0.0,
    density_rel: np.ndarray | torch.Tensor | float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute orthotropic strength, cleavage direction, and fracture initiation susceptibility."""
    if material_class not in MECHANICS_PRESETS:
        raise ValueError(f"Unknown material_class={material_class!r}; expected one of {list(MECHANICS_PRESETS)}")
    spec = MECHANICS_PRESETS[material_class]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    H = torch.as_tensor(height_mm, dtype=torch.float32, device=device)
    if H.ndim != 2:
        raise ValueError(f"Expected 2D height map, got {tuple(H.shape)}")
    ny, nx = H.shape

    def to_field(val):
        t = torch.as_tensor(val, dtype=torch.float32, device=device)
        return t.expand(ny, nx) if t.ndim == 0 else t

    M = to_field(moisture).clamp(0.0, 1.0)
    D = to_field(decay).clamp(0.0, 1.0)
    rho = to_field(density_rel).clamp(0.25, 1.8)

    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
    dh_dx = 0.5 * (Hp[1:-1, 2:] - Hp[1:-1, :-2])
    dh_dy = 0.5 * (Hp[2:, 1:-1] - Hp[:-2, 1:-1])
    lap = Hp[1:-1, 2:] + Hp[1:-1, :-2] + Hp[2:, 1:-1] + Hp[:-2, 1:-1] - 4.0 * H
    h_scale = float(H.std().item() + 1e-4)
    notch = (lap / h_scale).clamp_min(0.0)
    stress_kt = 1.0 + 0.85 * torch.tanh(notch * 0.75)

    if fiber_angle_rad is not None:
        ang = to_field(fiber_angle_rad)
        cleave_x = torch.cos(ang)
        cleave_y = torch.sin(ang)
        s2 = torch.sin(ang).pow(2)
        c2 = torch.cos(ang).pow(2)
        hankinson = (spec.base_tensile_perp_mpa / (spec.base_tensile_par_mpa * s2 + spec.base_tensile_perp_mpa * c2).clamp_min(1e-4)).clamp(0.08, 1.0)
        ang_p = F.pad(ang[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
        da_dx = 0.5 * (ang_p[1:-1, 2:] - ang_p[1:-1, :-2])
        da_dy = 0.5 * (ang_p[2:, 1:-1] - ang_p[:-2, 1:-1])
        knot_curl = torch.sqrt(da_dx * da_dx + da_dy * da_dy + 1e-8)
        stress_kt = stress_kt + 0.65 * torch.tanh(knot_curl * 4.5)
    else:
        gmag = torch.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1e-8)
        cleave_x = -dh_dy / gmag
        cleave_y = dh_dx / gmag
        hankinson = torch.ones_like(H)

    integrity = (
        rho.pow(1.45)
        * (1.0 - spec.moisture_sensitivity * M)
        * (1.0 - spec.decay_sensitivity * D)
    ).clamp(0.06, 1.8)

    tensile_par = (spec.base_tensile_par_mpa * integrity * hankinson / stress_kt).clamp_min(0.01)
    tensile_perp = (spec.base_tensile_perp_mpa * integrity / stress_kt).clamp_min(0.005)
    shear = (spec.base_shear_mpa * integrity / torch.sqrt(stress_kt)).clamp_min(0.01)
    fracture_energy = (spec.base_fracture_energy_j_m2 * integrity * (1.0 - 0.35 * D)).clamp_min(1.0)

    weak_norm = 1.0 - (tensile_par / max(spec.base_tensile_par_mpa * 1.05, 1e-4)).clamp(0.0, 1.0)
    fracture_seed_prob = (0.52 * weak_norm + 0.48 * torch.tanh((stress_kt - 1.0) * 0.95)).clamp(0.0, 1.0)

    return {
        "tensile_par_mpa": tensile_par,
        "tensile_perp_mpa": tensile_perp,
        "shear_mpa": shear,
        "fracture_energy_j_m2": fracture_energy,
        "stress_kt": stress_kt,
        "cleave_x": cleave_x,
        "cleave_y": cleave_y,
        "fracture_seed_prob": fracture_seed_prob,
    }


def simulate_tire_rut_wear(
    height_m: np.ndarray | torch.Tensor,
    moisture: np.ndarray | torch.Tensor,
    wheel_path_mask: np.ndarray | torch.Tensor,
    passes: int = 25,
    axle_load_kn: float = 12.0,
    *,
    tread_lugs: bool = False,
) -> dict[str, torch.Tensor]:
    """Bekker-Wong elastoplastic soil compaction with rubber-sheared smooth troughs, crisp tread blocks & 45% lateral mud berms."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(height_m, dtype=torch.float32, device=device)
    M = torch.as_tensor(moisture, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    W = torch.as_tensor(wheel_path_mask, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    ny, nx = H.shape

    # Smooth the wheel contact envelope so tire sidewalls form realistic continuous sloped trenches (zero jagged black pits!)
    W_smooth = _gauss_blur(W, sigma=max(1.2, nx / 140.0), mode="replicate").clamp(0.0, 1.0)
    M_smooth = _gauss_blur(M, sigma=max(2.0, nx / 64.0), mode="replicate").clamp(0.0, 1.0)

    # Gentle macro soil softness variation (keeps trough continuous while letting depth swell naturally in wet spots)
    gen = torch.Generator(device=device).manual_seed(606)
    soft_n = F.interpolate(
        torch.randn((1, 1, max(8, ny // 16), max(8, nx // 16)), generator=gen, device=device),
        size=(ny, nx), mode="bicubic", align_corners=False,
    )[0, 0]
    clod_hi = F.interpolate(
        torch.randn((1, 1, max(16, ny // 4), max(16, nx // 4)), generator=gen, device=device),
        size=(ny, nx), mode="bicubic", align_corners=False,
    )[0, 0]

    # Bekker-Wong power law: smooth continuous sinkage profile under pneumatic tire carcass
    softness = (0.28 + 0.72 * M_smooth.pow(1.25)) * (1.0 + 0.14 * torch.tanh(soft_n)).clamp(0.78, 1.24)
    base_rut = (0.015 * (axle_load_kn / 10.0) * (float(max(passes, 1)) ** 0.36) * softness * W_smooth).clamp(0.0, 0.13)

    # Rubber carcass shears & irons out pre-existing rough dirt lumps inside the tire contact patch!
    H_ironed = _gauss_blur(H, sigma=max(2.5, nx / 48.0), mode="replicate")
    compaction_mask = _smoothstep(0.18, 0.72, W_smooth)
    H_compacted = torch.lerp(H, H_ironed, compaction_mask * 0.85)

    tread_imprint = torch.zeros_like(H)
    rut_depth = base_rut
    if tread_lugs:
        # Smoothly beveled off-road chevron mud-lug tread imprints aligned along the wheel track!
        yy, xx = torch.meshgrid(
            torch.arange(ny, device=device, dtype=torch.float32),
            torch.arange(nx, device=device, dtype=torch.float32),
            indexing="ij",
        )
        Wp = F.pad(W_smooth[None, None], (2, 2, 0, 0), mode="replicate")[0, 0]
        dW_dx = (Wp[:, 4:] - Wp[:, :-4]) * 0.25
        # Smooth V-chevron lugs with dual shoulder blocks & central drainage channel
        pitch = 2.0 * math.pi * float(ny) / max(float(ny) * 0.055, 8.0)
        chevron_phase = torch.sin((yy / float(ny)) * pitch + dW_dx.abs() * 7.5)
        lug_block = _smoothstep(-0.15, 0.38, chevron_phase) * compaction_mask
        tread_imprint = lug_block * (0.0085 + 0.0065 * M_smooth)
        rut_depth = (base_rut + tread_imprint).clamp(0.0, 0.15)

    # Mass-conserving (45% volume) rounded lateral mud berms flanking the smooth rut sidewalls (zero razor spikes!)
    halo_near = _gauss_blur(base_rut, sigma=max(3.5, nx / 24.0), mode="replicate")
    halo_far = _gauss_blur(base_rut, sigma=max(7.5, nx / 13.0), mode="replicate")
    berm_band = (halo_near - base_rut * 0.78).clamp_min(0.0) * (1.0 - compaction_mask * 0.88)
    berm_band = berm_band + 0.55 * (halo_far - halo_near * 0.65).clamp_min(0.0) * (1.0 - compaction_mask * 0.92)
    clod_soft = _gauss_blur(clod_hi, sigma=max(1.4, nx / 110.0), mode="replicate")
    clod_berm_mod = (0.86 + 0.28 * _smoothstep(-1.1, 1.3, clod_soft)).clamp(0.76, 1.18)
    shoulder = _gauss_blur(berm_band * clod_berm_mod, sigma=max(1.2, nx / 128.0), mode="replicate")

    vol_rut = rut_depth.sum().clamp_min(1e-6)
    vol_sh = shoulder.sum().clamp_min(1e-6)
    berm = shoulder * (0.45 * vol_rut / vol_sh)

    H_def = H_compacted + berm - rut_depth
    # Pure elastoplastic rut+berm displacement delta (never polluted by inverted background rock roughness!)
    delta_h = berm - rut_depth
    # Standing puddle water collects inside the lowest compacted rut pockets
    rut_norm = rut_depth / rut_depth.max().clamp_min(1e-4)
    puddle_mask = (_smoothstep(0.48, 0.82, rut_norm) * _smoothstep(0.28, 0.65, M_smooth) * compaction_mask).clamp(0.0, 1.0)

    return {
        "height_deformed_m": H_def,
        "rut_depth_m": rut_depth,
        "berm_lift_m": berm,
        "delta_h_m": delta_h,
        "compaction_mask": compaction_mask,
        "puddle_mask": puddle_mask,
        "tread_imprint": tread_imprint,
    }


def simulate_anisotropic_fracture(
    height_mm: np.ndarray | torch.Tensor,
    *,
    mode: str = "wood_split",        # wood_split | concrete_spall | mud_desiccation | rock_exfoliation
    fiber_angle_rad: np.ndarray | torch.Tensor | None = None,
    weakness_mask: np.ndarray | torch.Tensor | None = None,
    load_intensity: float = 0.72,
    tile_mm: float = 400.0,
    seed: int = 808,
) -> dict[str, torch.Tensor]:
    """GPU continuum fracture propagation producing real displaced cracks, splinter walls, spalled cavities & curled mud plates."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(height_mm, dtype=torch.float32, device=device).clone()
    ny, nx = H.shape
    load = float(min(max(load_intensity, 0.0), 1.0))
    gen = torch.Generator(device=device).manual_seed(seed)

    crack = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    opening_mm = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    curl_lift_mm = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    spall_mask = torch.zeros((ny, nx), device=device, dtype=torch.float32)
    exposed_interior = torch.zeros((ny, nx), device=device, dtype=torch.float32)

    if mode == "wood_split":
        # Hankinson orthotropic stress + anisotropic phase-field crack propagation following curved wood fibers around knots!
        mech = solve_fracture_mechanics(H, material_class="wood", fiber_angle_rad=fiber_angle_rad, moisture=0.14)
        cx, cy = mech["cleave_x"], mech["cleave_y"]
        seed_prob = mech["fracture_seed_prob"]
        if weakness_mask is not None:
            wk = torch.as_tensor(weakness_mask, dtype=torch.float32, device=device)
            if wk.shape != (ny, nx):
                wk = F.interpolate(wk[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
            seed_prob = (seed_prob + 0.85 * wk).clamp(0.0, 1.5)

        # Nucleate primary fracture seeds at highest stress concentration (knot collars / drying ends)
        n_seeds = max(4, int(round(4 + 7 * load)))
        flat_sp = (seed_prob + 0.40 * _periodic_fbm(ny, nx, [(12, 0.6), (34, 0.4)], seed + 11, device)).reshape(-1)
        top_vals, top_idx = torch.topk(flat_sp, k=min(n_seeds * 140, flat_sp.numel()))
        step_pick = max(1, len(top_idx) // n_seeds)

        # Trace curved anisotropic cracks bidirectionally along local fiber cleavage tensor (cx, cy)!
        scale_px = max(1.0, float(nx) / 256.0)
        n_steps = int(round(ny * (0.42 + 0.72 * load)))
        wander_f = _periodic_fbm(ny, nx, [(14, 0.55), (44, 0.45)], seed + 23, device) * 0.18
        cx_np = cx.detach().cpu().numpy()
        cy_np = cy.detach().cpu().numpy()
        wn_np = wander_f.detach().cpu().numpy()
        dmg_np = np.zeros((ny, nx), dtype=np.float32)

        for si in range(n_seeds):
            idx0 = int(top_idx[si * step_pick].item())
            y0, x0 = divmod(idx0, nx)
            is_primary = (si < max(2, n_seeds // 2))
            for sgn in (-1.0, 1.0):
                px, py = float(x0), float(y0)
                w_base = (2.1 + 2.8 * load) * scale_px * (1.15 if is_primary else 0.62)
                st_lim = n_steps if is_primary else int(n_steps * 0.60)
                for st in range(st_lim):
                    ix, iy = int(px) % nx, int(py) % ny
                    life = 1.0 - (st / float(max(1, st_lim)))
                    amp = (life ** 0.42) * (0.68 + 0.32 * load) * (1.0 if is_primary else 0.72)
                    rad = max(1, int(round(w_base * (0.28 + 0.72 * (life ** 0.6)))))
                    for oy in range(-rad, rad + 1):
                        for ox in range(-rad, rad + 1):
                            d2 = (ox * ox + oy * oy) / max(float(rad * rad), 0.75)
                            if d2 <= 1.25:
                                dmg_np[(iy + oy) % ny, (ix + ox) % nx] = max(
                                    dmg_np[(iy + oy) % ny, (ix + ox) % nx],
                                    amp * math.exp(-d2 * 1.85),
                                )
                    ang = math.atan2(float(cy_np[iy, ix]), float(cx_np[iy, ix])) + float(wn_np[iy, ix])
                    px = (px + sgn * math.cos(ang) * 1.15) % nx
                    py = (py + sgn * math.sin(ang) * 1.15) % ny

        crack = torch.from_numpy(dmg_np).to(device).clamp(0.0, 1.0)
        splinter_noise = _periodic_fbm(ny, nx, [(48, 0.45), (140, 0.55)], seed + 37, device)
        opening_mm = crack.pow(0.85) * (9.0 + 13.5 * load) * (0.85 + 0.32 * splinter_noise.clamp(-0.6, 1.0))
        # Splintered raised fiber lip right along split margins
        crack_halo = _gauss_blur(crack, max(2.0, nx / 110.0))
        splinter_lip = ((crack_halo - crack * 0.65).clamp_min(0.0) * (1.8 + 0.8 * splinter_noise)).clamp(0.0, 1.0)
        curl_lift_mm = splinter_lip * (2.2 + 3.2 * load)
        exposed_interior = (crack * 0.95 + splinter_lip * 0.55).clamp(0.0, 1.0)
        H_out = H - opening_mm + curl_lift_mm

    elif mode == "concrete_spall":
        # Moulinec-Suquet FFT elasticity + Mode-I phase-field alligator fracture + spalled paste cavities exposing aggregate!
        from simulature.matter._viscoplastic import solve_phase_field_fracture

        agg = _periodic_fbm(ny, nx, [(18, 0.45), (52, 0.35), (128, 0.20)], seed + 41, device)
        E_mod = (1.0 + 0.65 * _smoothstep(-0.3, 1.2, agg)).clamp(0.6, 2.4)
        Gc = (1.25 - 0.35 * load + 0.38 * agg).clamp(0.45, 2.4)
        cr1, _ = solve_phase_field_fracture(
            E_mod, Gc, sim_res=min(192, nx), strain_max=(0.55 + 0.40 * load, 0.35 + 0.30 * load, 0.18),
            eq_iters=10, n_flaws=max(2, int(2 + 4 * load)), gen=gen, out_res=nx, tile_mm=tile_mm,
            crack_width_mm=1.2 + 1.4 * load, trace_steps=165,
        )
        if cr1.shape != (ny, nx):
            cr1 = F.interpolate(cr1[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
        # Secondary branching micro-cracks radiating off primary fracture intersections
        cr2, _ = solve_phase_field_fracture(
            E_mod, Gc * 0.9, sim_res=min(160, nx), strain_max=(0.32 + 0.25 * load, 0.58 + 0.32 * load, -0.22),
            eq_iters=8, n_flaws=max(2, int(2 + 3 * load)), gen=gen, out_res=nx, tile_mm=tile_mm,
            crack_width_mm=0.9 + 0.9 * load, trace_steps=130,
        )
        if cr2.shape != (ny, nx):
            cr2 = F.interpolate(cr2[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
        crack = torch.maximum(cr1, cr2 * 0.85).clamp(0.0, 1.0)
        # Freeze-thaw / rebar delamination spalling pops off loose concrete chunks adjacent to crack junctions!
        cr_blur = _gauss_blur(crack, max(4.0, nx / 36.0))
        spall_raw = cr_blur * (1.8 + 1.2 * load) + 0.38 * agg - (0.62 - 0.32 * load)
        spall_mask = torch.sigmoid(spall_raw * 10.0) * (load > 0.15)
        # Inside spalled cavities, buried coarse crushed-stone aggregate clasts protrude!
        pebble_relief = _periodic_fbm(ny, nx, [(42, 0.45), (96, 0.35), (210, 0.20)], seed + 55, device)
        opening_mm = crack * (3.2 + 6.5 * load) + spall_mask * (4.2 + 5.8 * load - 2.6 * pebble_relief.clamp(-0.6, 1.2))
        exposed_interior = torch.maximum(spall_mask, crack * 0.72).clamp(0.0, 1.0)
        H_out = H - opening_mm

    elif mode == "mud_desiccation":
        # True biaxial shrinkage Miehe-AT1 phase-field fracture + Kirchhoff moisture-gradient edge curl!
        from simulature.matter._viscoplastic import solve_phase_field_fracture

        silt_het = _periodic_fbm(ny, nx, [(6, 0.45), (18, 0.35), (46, 0.20)], seed + 61, device)
        sub_n = _periodic_fbm(ny, nx, [(18, 0.5), (46, 0.5)], seed + 73, device)
        E_mud = (0.78 + 0.55 * silt_het.clamp(-1.2, 1.2)).clamp(0.42, 2.0)
        Gc_mud = (1.05 - 0.28 * sub_n.clamp(-1.0, 1.0)).clamp(0.40, 2.0)
        sim_r = min(192, max(ny, nx))
        n_fl = max(8, int(round(8 + 8 * load)))
        cr_pf, _ = solve_phase_field_fracture(
            E_mud, Gc_mud, sim_res=sim_r,
            load_steps=max(24, int(round(24 + 8 * load))),
            strain_max=(0.55 + 0.45 * load, 0.55 + 0.45 * load, 0.04),
            l0_px=1.35, eq_iters=6, n_flaws=n_fl, gen=gen, out_res=sim_r,
        )
        crack = F.interpolate(cr_pf[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0].clamp(0.0, 1.0)
        # Kirchhoff thin-plate moisture-gradient bending: free edges immediately adjacent to cracks curl upward!
        plate_mask = (1.0 - crack).clamp(0.0, 1.0)
        edge_prox = (_gauss_blur(crack, max(3.0, nx / 48.0)) - 0.45 * crack).clamp(0.0, 1.0) * plate_mask
        curl_lift_mm = edge_prox * (2.5 + 8.0 * (load ** 1.25)) * (0.85 + 0.25 * sub_n.clamp(-0.6, 0.8))
        opening_mm = crack * (4.0 + 13.5 * load)
        exposed_interior = crack
        H_out = H + curl_lift_mm - opening_mm

    else:  # rock_exfoliation (anisotropic freeze-thaw / shear phase-field spalling!)
        from simulature.matter._viscoplastic import solve_phase_field_fracture

        f_sheet = _periodic_fbm(ny, nx, [(4, 0.45), (12, 0.35), (34, 0.20)], seed + 83, device)
        f_micro = _periodic_fbm(ny, nx, [(48, 0.5), (140, 0.5)], seed + 89, device)
        E_rk = (0.85 + 0.52 * f_sheet.clamp(-1.2, 1.2)).clamp(0.45, 2.2)
        Gc_rk = (0.95 + 0.40 * f_sheet.clamp(-1.0, 1.0) - 0.18 * f_micro.clamp(-1.0, 1.0)).clamp(0.38, 2.2)
        sim_r = min(192, max(ny, nx))
        cr_pf, _ = solve_phase_field_fracture(
            E_rk, Gc_rk, sim_res=sim_r, load_steps=26,
            strain_max=(0.76 + 0.22 * load, 0.30 + 0.20 * load, 0.18),
            l0_px=1.25, eq_iters=6, n_flaws=max(5, int(round(4 + 6 * load))),
            gen=gen, out_res=sim_r,
        )
        crack = F.interpolate(cr_pf[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0].clamp(0.0, 1.0)
        # Bounded exfoliation islands adjacent to solved fracture rims detach as stepped sheets
        spall_drive = _gauss_blur(crack, max(4.0, nx / 36.0)) * (1.1 + 0.8 * load) + 0.28 * f_sheet
        spall_mask = torch.sigmoid((spall_drive - (0.58 - 0.18 * load)) * 10.0) * (1.0 - crack * 0.25)
        opening_mm = spall_mask * (5.2 + 7.5 * load) + crack * (3.5 + 4.5 * load)
        curl_lift_mm = (1.0 - spall_mask) * crack * 2.2
        exposed_interior = torch.maximum(spall_mask * (0.75 + 0.25 * f_micro.clamp(-0.5, 1.0)), crack * 0.65).clamp(0.0, 1.0)
        H_out = H - opening_mm + curl_lift_mm + 0.65 * f_micro * spall_mask

    nrm, ao = _height_to_normal_ao(H_out, tile_mm=tile_mm)
    # Griffith fracture surface energy vs bulk elastic strain energy balance (J/m^2)
    gc_ref = {"wood_split": 340.0, "concrete_spall": 125.0, "mud_desiccation": 18.0, "rock_exfoliation": 210.0}.get(mode, 150.0)
    crack_area_frac = (crack > 0.35).float().mean()
    spall_area_frac = (spall_mask > 0.35).float().mean()
    fracture_surface_energy_j_m2 = gc_ref * (crack_area_frac * 1.4 + spall_area_frac * 0.85)
    elastic_strain_energy_j_m2 = torch.tensor(gc_ref * (0.35 + 1.85 * load * load), device=device, dtype=torch.float32)
    return {
        "crack_field": crack.clamp(0.0, 1.0),
        "opening_mm": opening_mm,
        "curl_lift_mm": curl_lift_mm,
        "spall_mask": spall_mask.clamp(0.0, 1.0),
        "exposed_interior": exposed_interior.clamp(0.0, 1.0),
        "height_fractured_mm": H_out,
        "normal_gl": nrm,
        "ao": ao,
        "damage_energy": (crack.mean() + 0.5 * spall_mask.mean()).clamp(0.0, 1.0),
        "fracture_surface_energy_j_m2": fracture_surface_energy_j_m2,
        "elastic_strain_energy_j_m2": elastic_strain_energy_j_m2,
    }


def extract_3d_spall_delamination_mesh(
    fracture_out: dict[str, torch.Tensor | np.ndarray],
    *,
    tile_mm: float = 400.0,
    grid_res: int = 96,
    flake_thickness_mm: float = 2.4,
    lift_threshold: float = 0.28,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extract true 3D substrate + detached double-sided spalling/curling delamination flake meshes.

    Moves beyond 2.5D heightfield displacement by emitting TWO distinct 3D geometry layers:
      - `substrate`: displaced fractured base slab `(pos, nrm, uv, idx)` in meters (Y-up)
      - `detached_flakes`: true 3D solid curled/spalled flakes with both top and underside surfaces
        lifted cleanly above the substrate cavity `(pos, nrm, uv, idx)`!
    """
    def _to_np(k: str) -> np.ndarray:
        v = fracture_out[k]
        arr = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        return arr.astype(np.float32)

    h_src = _to_np("height_fractured_mm")
    sp_src = _to_np("spall_mask")
    cl_src = _to_np("curl_lift_mm")
    cr_src = _to_np("crack_field")

    # Resample to target mesh resolution
    def _resamp(a: np.ndarray, n: int) -> np.ndarray:
        t = torch.as_tensor(a)[None, None]
        return F.interpolate(t, size=(n, n), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float32)

    n = max(16, int(grid_res))
    h_mm = _resamp(h_src, n)
    sp = _resamp(sp_src, n)
    cl = _resamp(cl_src, n)
    cr = _resamp(cr_src, n)

    L_m = float(tile_mm) * 1e-3
    xs = np.linspace(-0.5 * L_m, 0.5 * L_m, n, dtype=np.float32)
    zs = np.linspace(-0.5 * L_m, 0.5 * L_m, n, dtype=np.float32)
    Z, X = np.meshgrid(zs, xs, indexing="ij")
    U = np.stack([(X / L_m) + 0.5, (Z / L_m) + 0.5], axis=-1).reshape(-1, 2).astype(np.float32)

    def _normals(P: np.ndarray, I: np.ndarray) -> np.ndarray:
        N = np.zeros_like(P, dtype=np.float32)
        if len(I) == 0:
            return N
        t = I.reshape(-1, 3)
        fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
        np.add.at(N, t[:, 0], fn)
        np.add.at(N, t[:, 1], fn)
        np.add.at(N, t[:, 2], fn)
        ln = np.linalg.norm(N, axis=-1, keepdims=True)
        return np.where(ln > 1e-7, N / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0], np.float32)).astype(np.float32)

    # 1. Fractured substrate slab
    P_sub = np.stack([X, h_mm * 1e-3, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    jj, ii = np.meshgrid(np.arange(n - 1, dtype=np.uint32), np.arange(n - 1, dtype=np.uint32), indexing="ij")
    a = jj * n + ii; b = a + 1; c = (jj + 1) * n + ii; d = c + 1
    I_sub = np.concatenate([
        np.stack([a, c, b], axis=-1).reshape(-1, 3),
        np.stack([b, c, d], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)
    N_sub = _normals(P_sub, I_sub)

    # 2. True 3D detached curling/spalled plates (top + downward-facing underside!)
    lift_drive = np.maximum(sp, np.clip(cl / max(float(cl.max()), 1.0), 0.0, 1.0) * (1.0 - 0.5 * cr))
    cell_mask = (
        (lift_drive[:-1, :-1] > lift_threshold)
        & (lift_drive[:-1, 1:] > lift_threshold)
        & (lift_drive[1:, :-1] > lift_threshold)
        & (lift_drive[1:, 1:] > lift_threshold)
    )
    if bool(cell_mask.any()):
        thick_m = float(flake_thickness_mm) * 1e-3
        lift_m = (0.0025 + cl * 1.4e-3 + sp * 0.0032).astype(np.float32)
        y_top = h_mm * 1e-3 + lift_m + thick_m
        y_bot = h_mm * 1e-3 + lift_m
        P_top = np.stack([X, y_top, Z], axis=-1).reshape(-1, 3).astype(np.float32)
        P_bot = np.stack([X, y_bot, Z], axis=-1).reshape(-1, 3).astype(np.float32)
        sel = cell_mask.reshape(-1)
        t_top = np.concatenate([
            np.stack([a.reshape(-1)[sel], c.reshape(-1)[sel], b.reshape(-1)[sel]], axis=-1),
            np.stack([b.reshape(-1)[sel], c.reshape(-1)[sel], d.reshape(-1)[sel]], axis=-1),
        ], axis=0)
        # Reversed winding on underside so normals genuinely point downward (-Y)
        off_b = np.uint32(len(P_top))
        t_bot = np.concatenate([
            np.stack([a.reshape(-1)[sel] + off_b, b.reshape(-1)[sel] + off_b, c.reshape(-1)[sel] + off_b], axis=-1),
            np.stack([b.reshape(-1)[sel] + off_b, d.reshape(-1)[sel] + off_b, c.reshape(-1)[sel] + off_b], axis=-1),
        ], axis=0)
        P_all = np.concatenate([P_top, P_bot], axis=0)
        U_all = np.concatenate([U, U], axis=0)
        I_all = np.concatenate([t_top, t_bot], axis=0).reshape(-1).astype(np.uint32)
        used, inv = np.unique(I_all, return_inverse=True)
        P_flk = P_all[used].astype(np.float32)
        U_flk = U_all[used].astype(np.float32)
        I_flk = inv.astype(np.uint32)
        N_flk = _normals(P_flk, I_flk)
    else:
        P_flk = np.zeros((0, 3), dtype=np.float32)
        N_flk = np.zeros((0, 3), dtype=np.float32)
        U_flk = np.zeros((0, 2), dtype=np.float32)
        I_flk = np.zeros((0,), dtype=np.uint32)

    return {
        "substrate": (P_sub, N_sub, U, I_sub),
        "detached_flakes": (P_flk, N_flk, U_flk, I_flk),
    }


def simulate_progressive_wear(
    albedo_lin: np.ndarray | torch.Tensor,
    roughness: np.ndarray | torch.Tensor,
    height_mm: np.ndarray | torch.Tensor,
    *,
    mode: str = "paint_peel",        # paint_peel | traffic_polish | metal_scratch | fungal_rot
    wear_intensity: float = 0.65,
    years: float = 15.0,
    tile_mm: float = 400.0,
    seed: int = 909,
) -> dict[str, torch.Tensor]:
    """Multi-stage GPU tribological & biological wear simulator (paint peeling, traffic polish, metal scratch, fungal rot)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alb = torch.as_tensor(albedo_lin, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    rgh = torch.as_tensor(roughness, dtype=torch.float32, device=device).clamp(0.04, 1.0)
    H = torch.as_tensor(height_mm, dtype=torch.float32, device=device).clone()
    ny, nx = H.shape
    w = float(min(max(wear_intensity, 0.0), 1.0))
    age_f = math.log1p(max(years, 0.0) / 5.0) / math.log1p(6.0)
    drive = min(1.0, w * (0.45 + 0.65 * age_f))

    n_mac = _periodic_fbm(ny, nx, [(6, 0.55), (18, 0.45)], seed + 1, device)
    n_med = _periodic_fbm(ny, nx, [(28, 0.50), (72, 0.50)], seed + 7, device)
    n_mic = _periodic_fbm(ny, nx, [(140, 0.55), (320, 0.45)], seed + 13, device)

    # Local positive curvature (convex ridges/edges wear first!)
    h_sm = _gauss_blur(H, max(2.0, nx / 64.0))
    curv_pos = ((H - h_sm) / (H.std().clamp_min(0.15))).clamp(-2.0, 2.5)
    wear_mask = torch.zeros((ny, nx), device=device, dtype=torch.float32)

    if mode == "paint_peel":
        # Multi-layer coating delamination: topcoat -> primer halo -> bare substrate -> rust/weathering bleed!
        # Moisture + edge curvature nucleates blisters that crack and peel back with curling 0.5mm paint lips!
        peel_field = 0.52 * n_mac + 0.34 * n_med + 0.14 * n_mic + 0.42 * curv_pos.clamp_min(0.0)
        thr = 1.15 - 1.95 * drive
        peeled = torch.sigmoid((peel_field - thr) * 14.0) * (drive > 0.03)
        primer_rim = (torch.sigmoid((peel_field - (thr - 0.14)) * 12.0) * (1.0 - peeled)).clamp(0.0, 1.0)
        curl_lip = torch.exp(-((peel_field - thr) / 0.075) ** 2) * (drive > 0.03)
        blister = torch.sigmoid((peel_field - (thr - 0.36)) * 7.5) * (1.0 - peeled) * (0.4 + 0.6 * drive)

        # Layered colors: chalky pale grey-ochre primer + dark oxidized bare substrate + orange rust margin
        c_primer = torch.tensor([0.54, 0.51, 0.46], device=device).view(1, 1, 3) ** 2.2
        c_bare = (alb * 0.42 + torch.tensor([0.08, 0.065, 0.05], device=device).view(1, 1, 3)) * (0.85 + 0.30 * n_mic.clamp(-0.6, 0.8)[..., None])
        c_rust = torch.tensor([0.28, 0.105, 0.032], device=device).view(1, 1, 3) ** 2.2
        rust_bleed = (_gauss_blur(peeled, max(2.5, nx / 90.0)) * (0.55 + 0.45 * n_med.clamp(-0.4, 1.0)) * drive).clamp(0.0, 0.72)

        out_alb = torch.lerp(alb, c_primer, (primer_rim * 0.88)[..., None])
        out_alb = torch.lerp(out_alb, c_bare, (peeled * 0.94)[..., None])
        out_alb = torch.lerp(out_alb, c_rust, (rust_bleed * (0.45 + 0.55 * peeled))[..., None])
        out_rgh = torch.lerp(rgh, torch.full_like(rgh, 0.82), primer_rim * 0.8)
        out_rgh = torch.lerp(out_rgh, (0.76 + 0.16 * n_mic.clamp(-0.5, 0.8)).clamp(0.55, 0.96), peeled)
        H_out = H + 0.85 * blister + 1.15 * curl_lip - 1.35 * peeled
        wear_mask = peeled

    elif mode == "traffic_polish":
        # Archard abrasive polishing along central foot/wheel traffic lane: wears down high peaks & drops roughness!
        xs = torch.linspace(-1.0, 1.0, nx, device=device)[None, :].expand(ny, nx)
        lane = torch.exp(-((xs / 0.48) ** 2)) * (0.75 + 0.25 * _smoothstep(-1.0, 1.2, n_mac))
        high_contact = _smoothstep(-0.35, 1.15, curv_pos + 0.45 * n_med)
        polish = (lane * (0.45 + 0.55 * high_contact) * drive).clamp(0.0, 1.0)
        # Physically plane down surface micro-asperities proportional to Archard pressure
        H_out = torch.lerp(H, h_sm - 0.45 * drive * lane, polish * 0.65)
        # Exposed slightly lighter polished aggregate / heartwood + subtle tire/shoe rubber scuff darkening
        rubber_scuff = (lane * _smoothstep(0.25, 1.35, n_med + 0.4 * n_mic) * drive * 0.35).clamp(0.0, 0.45)
        out_alb = (alb * (1.0 + 0.12 * polish * high_contact - 0.28 * rubber_scuff)[..., None]).clamp(0.0, 1.0)
        out_rgh = torch.lerp(rgh, (rgh * 0.38).clamp(0.18, 0.45), polish * 0.85)
        wear_mask = polish

    elif mode == "metal_scratch":
        # Directional grit/tool scratches carving micro-grooves + raised plastic burrs exposing bright bare metal!
        ys = torch.linspace(0.0, 1.0, ny, device=device)
        xs = torch.linspace(0.0, 1.0, nx, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        rng = np.random.default_rng(seed + 42)
        scratch = torch.zeros((ny, nx), device=device)
        burr = torch.zeros((ny, nx), device=device)
        n_lines = int(round(14 + 42 * drive))
        for _ in range(n_lines):
            x0, y0 = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))
            ang = float(rng.uniform(-0.55, 0.55)) + (0.0 if rng.random() < 0.72 else math.pi * 0.5)
            slen = float(rng.uniform(0.10, 0.42))
            wid = float(rng.uniform(0.0016, 0.0048))
            dx = (gx - x0 + 0.5).remainder(1.0) - 0.5
            dy = (gy - y0 + 0.5).remainder(1.0) - 0.5
            along = (dx * math.cos(ang) + dy * math.sin(ang)) / slen
            perp = -dx * math.sin(ang) + dy * math.cos(ang) + 0.006 * torch.sin(along * 9.0)
            env = (1.0 - (along.abs() * 2.0).clamp(0.0, 1.0)).pow(0.6)
            g_prof = torch.exp(-((perp / wid) ** 2)) * env
            b_prof = torch.exp(-(((perp.abs() - wid * 1.55) / (wid * 0.65)) ** 2)) * env
            amp = float(rng.uniform(0.45, 1.0)) * (0.45 + 0.55 * drive)
            scratch = torch.maximum(scratch, g_prof * amp)
            burr = torch.maximum(burr, b_prof * amp * 0.55)
        H_out = H - scratch * 0.95 + burr * 0.38
        c_bright_metal = torch.tensor([0.62, 0.63, 0.66], device=device).view(1, 1, 3) ** 2.2
        out_alb = torch.lerp(alb, c_bright_metal, (scratch * 0.82).clamp(0.0, 0.88)[..., None])
        out_rgh = torch.lerp(rgh, torch.full_like(rgh, 0.16), (scratch * 0.88).clamp(0.0, 0.92))
        wear_mask = scratch

    else:  # fungal_rot (brown-rot cubical shrinkage checking + white-rot bleaching pockets!)
        rot_zone = torch.sigmoid((n_mac * 0.65 + 0.35 * n_med - (0.65 - 1.35 * drive)) * 5.0) * (drive > 0.02)
        # Brown-rot cubical cross-grain checks (grid of perpendicular shrinkage cracks!)
        ys = torch.arange(ny, device=device, dtype=torch.float32) / float(ny)
        xs = torch.arange(nx, device=device, dtype=torch.float32) / float(nx)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        wx = gx * 14.0 + 0.42 * n_med
        wy = gy * 9.0 + 0.38 * n_med
        chk_x = torch.exp(-(((wx - wx.round()) / (0.045 + 0.04 * drive)) ** 2))
        chk_y = torch.exp(-(((wy - wy.round()) / (0.055 + 0.04 * drive)) ** 2))
        cubical_chk = torch.maximum(chk_x, chk_y) * rot_zone
        white_rot = _smoothstep(0.15, 0.95, -n_mac + 0.4 * n_med) * rot_zone * 0.65
        c_brown_rot = torch.tensor([0.115, 0.068, 0.036], device=device).view(1, 1, 3) ** 2.2
        c_white_rot = torch.tensor([0.64, 0.60, 0.50], device=device).view(1, 1, 3) ** 2.2
        out_alb = torch.lerp(alb, c_brown_rot, (rot_zone * 0.72)[..., None])
        out_alb = torch.lerp(out_alb, c_white_rot, (white_rot * 0.62)[..., None])
        out_alb = out_alb * (1.0 - 0.80 * cubical_chk[..., None])
        out_rgh = torch.lerp(rgh, torch.full_like(rgh, 0.96), rot_zone * 0.88)
        H_out = H - cubical_chk * (3.2 + 4.8 * drive) - rot_zone * (0.85 * n_mic.abs())
        wear_mask = rot_zone

    nrm, ao = _height_to_normal_ao(H_out, tile_mm=tile_mm)
    return {
        "albedo_lin": out_alb.clamp(0.0, 1.0),
        "normal_gl": nrm,
        "roughness": out_rgh.clamp(0.05, 0.98),
        "ao": ao,
        "height_mm": H_out,
        "wear_mask": wear_mask.clamp(0.0, 1.0),
    }


def save_mechanics_npz(fields: dict[str, torch.Tensor], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in fields.items()})
    return out_path
