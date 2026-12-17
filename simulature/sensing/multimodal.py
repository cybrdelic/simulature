"""Multi-Modal Physical & Sensor Field Synthesizer (Sim-to-Real / Audio / Robotics).

Derives non-visual physical ground-truth fields directly from a Simulature material's
micro-relief, roughness, albedo, material class, and moisture state:
  - Mechanical: static & kinetic friction coefficients (mu_s, mu_k), surface compliance
  - Acoustic: broadband sound absorption, impact spectral centroid (Hz)
  - Sensor: 905 nm LiDAR return intensity, LWIR thermal emissivity, semantic class ID
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class ClassSensorPriors:
    semantic_id: int
    mu_dry: float
    mu_wet_scale: float
    youngs_gpa: float
    acoustic_abs_dry: float
    impact_hz: float
    lidar_905_reflectance: float
    lwir_emissivity: float


SENSOR_PRIORS: dict[str, ClassSensorPriors] = {
    "wood": ClassSensorPriors(1, 0.56, 0.62, 11.5, 0.14, 1650.0, 0.54, 0.91),
    "bark": ClassSensorPriors(2, 0.78, 0.74, 2.2, 0.28, 780.0, 0.42, 0.95),
    "foliage": ClassSensorPriors(3, 0.45, 0.55, 0.08, 0.48, 340.0, 0.68, 0.97),
    "soil": ClassSensorPriors(4, 0.66, 0.46, 0.06, 0.58, 420.0, 0.36, 0.94),
    "granite": ClassSensorPriors(5, 0.74, 0.64, 52.0, 0.04, 3400.0, 0.58, 0.89),
    "asphalt": ClassSensorPriors(6, 0.84, 0.58, 8.5, 0.06, 2600.0, 0.24, 0.93),
    "concrete": ClassSensorPriors(7, 0.76, 0.60, 30.0, 0.05, 2950.0, 0.49, 0.92),
    "water": ClassSensorPriors(8, 0.04, 1.00, 2.2, 0.02, 520.0, 0.06, 0.98),
}


def synthesize_multimodal_fields(
    basecolor_lin: np.ndarray | torch.Tensor,
    roughness: np.ndarray | torch.Tensor,
    material_class: str,
    moisture: np.ndarray | torch.Tensor | float = 0.0,
    height_mm: np.ndarray | torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Generate coupled mechanical, acoustic, LiDAR, thermal & semantic fields on GPU."""
    if material_class not in SENSOR_PRIORS:
        raise ValueError(f"Unknown material_class={material_class!r}; expected one of {list(SENSOR_PRIORS)}")
    p = SENSOR_PRIORS[material_class]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb = torch.as_tensor(basecolor_lin, dtype=torch.float32, device=device)
    rgh = torch.as_tensor(roughness, dtype=torch.float32, device=device).clamp(0.02, 1.0)
    ny, nx = rgh.shape
    M = torch.as_tensor(moisture, dtype=torch.float32, device=device)
    M = M.expand(ny, nx).clamp(0.0, 1.0) if M.ndim == 0 else M.clamp(0.0, 1.0)

    luma = (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722).clamp(0.0, 1.0)
    micro_grip = 0.82 + 0.34 * rgh

    # Mechanical friction & stiffness
    wet_factor = 1.0 - (1.0 - p.mu_wet_scale) * M
    mu_static = (p.mu_dry * micro_grip * wet_factor).clamp(0.02, 1.35)
    mu_kinetic = (mu_static * 0.84).clamp(0.02, 1.20)
    youngs_gpa = torch.full((ny, nx), p.youngs_gpa, device=device) * (1.0 - 0.35 * M)

    # Acoustic properties (higher roughness & moisture damp high-frequency impact clicks)
    acoustic_abs = (p.acoustic_abs_dry * (0.75 + 0.50 * rgh) + 0.14 * M).clamp(0.01, 0.98)
    impact_hz = (p.impact_hz * (1.12 - 0.28 * rgh) * (1.0 - 0.22 * M)).clamp(120.0, 6000.0)

    # 905 nm LiDAR reflectance (water absorbs strongly at 905 nm; bright vegetation reflects strongly in NIR!)
    nir_mod = 0.72 + 0.56 * luma
    lidar_905 = (p.lidar_905_reflectance * nir_mod * (1.0 - 0.42 * M)).clamp(0.01, 0.98)
    lwir_emissivity = (p.lwir_emissivity + (0.985 - p.lwir_emissivity) * M).clamp(0.75, 0.995)

    out = {
        "mu_static": mu_static,
        "mu_kinetic": mu_kinetic,
        "youngs_gpa": youngs_gpa,
        "acoustic_absorption": acoustic_abs,
        "impact_centroid_hz": impact_hz,
        "lidar_intensity_905nm": lidar_905,
        "lwir_emissivity": lwir_emissivity,
        "semantic_id": torch.full((ny, nx), float(p.semantic_id), device=device),
    }
    if height_mm is not None:
        H = torch.as_tensor(height_mm, dtype=torch.float32, device=device)
        out["height_mm"] = H
    return out


def save_multimodal_pack(fields: dict[str, torch.Tensor], material_class: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{material_class}_multimodal.npz"
    np.savez_compressed(npz_path, **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in fields.items()})
    summary = {
        "material_class": material_class,
        "priors": asdict(SENSOR_PRIORS[material_class]),
        "means": {k: round(float(v.mean().item()), 4) for k, v in fields.items()},
    }
    (out_dir / f"{material_class}_multimodal.json").write_text(json.dumps(summary, indent=2))
    return npz_path
