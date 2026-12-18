"""Anisotropic Continuum Fracture Toughness, Fungal Decay & Wear Mechanics Solver.

Derives mechanical failure fields directly from physical material structure on GPU:
  - Wood & bark: orthotropic tensile strength parallel vs. perpendicular to local fiber
    tangent, weakened by fiber-grain deviation (knots), moisture, and fungal rot decay.
  - Concrete / mineral / asphalt: isotropic-to-layered tensile toughness degraded by
    micro-cracks, freeze-thaw / salt spalling, and wheel-load rut fatigue.
  - Outputs engine-ready fracture initiation masks, cleavage directions, and strength maps.
"""
from __future__ import annotations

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

    # Local curvature & notch stress concentration from surface micro-relief / fissures
    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
    dh_dx = 0.5 * (Hp[1:-1, 2:] - Hp[1:-1, :-2])
    dh_dy = 0.5 * (Hp[2:, 1:-1] - Hp[:-2, 1:-1])
    lap = Hp[1:-1, 2:] + Hp[1:-1, :-2] + Hp[2:, 1:-1] + Hp[:-2, 1:-1] - 4.0 * H
    # Positive Laplacian = concave valley/fissure notch => stress concentration factor K_t >= 1
    h_scale = float(H.std().item() + 1e-4)
    notch = (lap / h_scale).clamp_min(0.0)
    stress_kt = 1.0 + 0.85 * torch.tanh(notch * 0.75)

    # Preferred cleavage plane direction & Hankinson's orthotropic grain-angle weakening (knots & swirled fibers!)
    if fiber_angle_rad is not None:
        ang = to_field(fiber_angle_rad)
        cleave_x = torch.cos(ang)
        cleave_y = torch.sin(ang)
        # Hankinson's formula: local longitudinal load axis strength drops sharply wherever fiber swirls around knots!
        s2 = torch.sin(ang).pow(2)
        c2 = torch.cos(ang).pow(2)
        hankinson = (spec.base_tensile_perp_mpa / (spec.base_tensile_par_mpa * s2 + spec.base_tensile_perp_mpa * c2).clamp_min(1e-4)).clamp(0.08, 1.0)
        # Local fiber divergence (high around branch knots) elevates stress concentration K_t!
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

    # Degradation factor from moisture softening, fungal/chemical decay, and relative density (Gibson-Ashby ~ rho^1.5)
    integrity = (
        rho.pow(1.45)
        * (1.0 - spec.moisture_sensitivity * M)
        * (1.0 - spec.decay_sensitivity * D)
    ).clamp(0.06, 1.8)

    tensile_par = (spec.base_tensile_par_mpa * integrity * hankinson / stress_kt).clamp_min(0.01)
    tensile_perp = (spec.base_tensile_perp_mpa * integrity / stress_kt).clamp_min(0.005)
    shear = (spec.base_shear_mpa * integrity / torch.sqrt(stress_kt)).clamp_min(0.01)
    fracture_energy = (spec.base_fracture_energy_j_m2 * integrity * (1.0 - 0.35 * D)).clamp_min(1.0)

    # Normalized fracture initiation probability map [0..1] (peaks around swirled knots, drying checks & rot pockets!)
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
    """Bekker-Wong elastoplastic soil compaction + lateral mud-berm extrusion (+ optional chevron tread-lug imprint)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(height_m, dtype=torch.float32, device=device)
    M = torch.as_tensor(moisture, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    W = torch.as_tensor(wheel_path_mask, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    ny, nx = H.shape

    # Soil clod heterogeneity modulates sinkage naturally (no sterile analytic ribbon!)
    gen = torch.Generator(device=device).manual_seed(606)
    clod = torch.randn((1, 1, max(8, ny // 4), max(8, nx // 4)), generator=gen, device=device)
    clod_hi = F.interpolate(clod, size=(ny, nx), mode="bicubic", align_corners=False)[0, 0]
    clod_mod = (1.0 + 0.14 * torch.tanh(clod_hi)).clamp(0.75, 1.25)

    # Bekker-Wong power law: deeper in saturated soft soil, saturating logarithmically with passes
    softness = 0.18 + 0.82 * M.pow(1.6)
    rut_depth = (0.014 * (axle_load_kn / 10.0) * (float(max(passes, 1)) ** 0.38) * softness * W * clod_mod).clamp(0.0, 0.18)

    if tread_lugs:
        # Physical off-road chevron mud-lug tread imprints aligned along the wheel track!
        yy, xx = torch.meshgrid(
            torch.arange(ny, device=device, dtype=torch.float32),
            torch.arange(nx, device=device, dtype=torch.float32),
            indexing="ij",
        )
        # Estimate local track centerline lateral offset via gradient of W
        Wp = F.pad(W[None, None], (2, 2, 0, 0), mode="replicate")[0, 0]
        dW_dx = (Wp[:, 4:] - Wp[:, :-4]) * 0.25
        chevron = torch.sin(yy * 0.95 + dW_dx.abs() * 6.5) * 0.5 + 0.5
        lug = (chevron > 0.42).float()
        rut_depth = (rut_depth * (0.86 + 0.26 * lug * M)).clamp(0.0, 0.19)

    # Displaced mud pushes outward into irregular shoulder berms beside wheel tracks (strictly mass-conserving 45%!)
    k = torch.ones((1, 1, 7, 7), device=device, dtype=torch.float32) / 49.0
    halo = F.conv2d(F.pad(rut_depth[None, None], (3, 3, 3, 3), mode="replicate"), k)[0, 0]
    shoulder = (halo - rut_depth * 0.65).clamp_min(0.0) * (1.0 - W) * (0.78 + 0.42 * (clod_mod - 0.75) / 0.50)
    vol_rut = rut_depth.sum().clamp_min(1e-6)
    vol_sh = shoulder.sum().clamp_min(1e-6)
    berm = shoulder * (0.45 * vol_rut / vol_sh)
    delta_h = berm - rut_depth

    return {
        "height_deformed_m": H + delta_h,
        "rut_depth_m": rut_depth,
        "berm_lift_m": berm,
        "delta_h_m": delta_h,
    }


def save_mechanics_npz(fields: dict[str, torch.Tensor], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in fields.items()})
    return out_path
