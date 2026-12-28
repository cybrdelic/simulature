"""Multi-Modal Physical & Sensor Field Synthesizer (Sim-to-Real / Robotics / AV / Acoustics).

Derives coupled non-visual physical ground-truth fields directly from Simulature material physics,
micro-relief, roughness, albedo, material class, puddle/moisture state, and incidence geometry:
  - Mechanical: static & kinetic friction (mu_s, mu_k), Young's modulus
  - LiDAR (905 nm & 1550 nm): grazing-angle Fresnel specular dropouts on puddles + foliage canopy multi-return probability
  - Radar (77 GHz automotive): surface roughness + dielectric/metallic RCS backscatter (dBsm/m^2)
  - Thermal (LWIR 8-14 um): emissivity + diurnal solar heating, thermal inertia & evaporative puddle cooling (day vs night)
  - Acoustic: broadband absorption, impact spectral centroid (Hz), and physical contact `.wav` audio synthesizer
"""
from __future__ import annotations

import json
import math
import wave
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
    lidar_1550_reflectance: float
    lwir_emissivity: float
    thermal_inertia: float         # J m^-2 K^-1 s^-1/2 (normalized 0..1; granite/concrete high, wood/snow low)
    radar_77ghz_rcs_db: float      # typical backscatter sigma0 (dB) at 45 deg incidence


SENSOR_PRIORS: dict[str, ClassSensorPriors] = {
    "wood":        ClassSensorPriors(1,  0.56, 0.62, 11.5, 0.14, 1650.0, 0.54, 0.44, 0.91, 0.24, -14.0),
    "bark":        ClassSensorPriors(2,  0.78, 0.74,  2.2, 0.28,  780.0, 0.42, 0.36, 0.95, 0.20, -11.5),
    "foliage":     ClassSensorPriors(3,  0.45, 0.55, 0.08, 0.48,  340.0, 0.68, 0.32, 0.97, 0.14,  -9.0),
    "soil":        ClassSensorPriors(4,  0.66, 0.46, 0.06, 0.58,  420.0, 0.36, 0.30, 0.94, 0.34, -12.5),
    "granite":     ClassSensorPriors(5,  0.74, 0.64, 52.0, 0.04, 3400.0, 0.58, 0.54, 0.89, 0.88,  -7.5),
    "asphalt":     ClassSensorPriors(6,  0.84, 0.58,  8.5, 0.06, 2600.0, 0.24, 0.21, 0.93, 0.76, -15.5),
    "concrete":    ClassSensorPriors(7,  0.76, 0.60, 30.0, 0.05, 2950.0, 0.49, 0.44, 0.92, 0.82, -11.0),
    "water":       ClassSensorPriors(8,  0.04, 1.00,  2.2, 0.02,  520.0, 0.04, 0.01, 0.98, 0.96, -24.0),
    "metal":       ClassSensorPriors(9,  0.42, 0.52,195.0, 0.01, 4600.0, 0.72, 0.76, 0.24, 0.98,  +4.5),
    "rust":        ClassSensorPriors(10, 0.72, 0.64, 48.0, 0.08, 2850.0, 0.34, 0.30, 0.82, 0.66,  -5.0),
    "glass":       ClassSensorPriors(11, 0.36, 0.38, 70.0, 0.02, 5200.0, 0.09, 0.08, 0.92, 0.64, -18.0),
    "brick":       ClassSensorPriors(12, 0.78, 0.62, 18.0, 0.07, 2750.0, 0.46, 0.42, 0.93, 0.68,  -9.5),
    "stucco":      ClassSensorPriors(13, 0.80, 0.64, 14.0, 0.09, 2400.0, 0.62, 0.56, 0.91, 0.58, -10.5),
    "sand":        ClassSensorPriors(14, 0.58, 0.72, 0.12, 0.46,  620.0, 0.54, 0.48, 0.91, 0.30, -14.5),
    "gravel":      ClassSensorPriors(15, 0.70, 0.66,  1.4, 0.34, 1450.0, 0.44, 0.40, 0.92, 0.44,  -8.5),
    "snow":        ClassSensorPriors(16, 0.24, 0.55, 0.04, 0.72,  260.0, 0.74, 0.09, 0.98, 0.16, -16.5),
    "fabric":      ClassSensorPriors(17, 0.64, 0.70, 0.05, 0.66,  310.0, 0.52, 0.42, 0.94, 0.12, -19.0),
    "road_paint":  ClassSensorPriors(18, 0.62, 0.44,  4.2, 0.05, 2500.0, 0.92, 0.86, 0.90, 0.52, -13.0),
    "basalt":      ClassSensorPriors(19, 0.76, 0.62, 68.0, 0.04, 3600.0, 0.28, 0.25, 0.92, 0.90,  -8.0),
    "ice":         ClassSensorPriors(20, 0.08, 0.85,  9.2, 0.03, 4100.0, 0.34, 0.04, 0.97, 0.48, -20.5),
    "moss":        ClassSensorPriors(21, 0.52, 0.58, 0.02, 0.78,  240.0, 0.62, 0.28, 0.98, 0.16, -15.0),
    "leather":     ClassSensorPriors(22, 0.58, 0.66, 0.14, 0.42,  680.0, 0.44, 0.38, 0.93, 0.20, -17.5),
    "ceramic":     ClassSensorPriors(23, 0.48, 0.40, 75.0, 0.02, 4900.0, 0.56, 0.50, 0.90, 0.74, -12.0),
}


def synthesize_multimodal_fields(
    basecolor_lin: np.ndarray | torch.Tensor,
    roughness: np.ndarray | torch.Tensor,
    material_class: str,
    moisture: np.ndarray | torch.Tensor | float = 0.0,
    height_mm: np.ndarray | torch.Tensor | None = None,
    *,
    puddle_mask: np.ndarray | torch.Tensor | None = None,
    incidence_deg: float = 42.0,
    ambient_temp_c: float = 18.0,
    solar_irradiance_w_m2: float = 720.0,
    is_night: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate coupled mechanical, acoustic, LiDAR (905/1550nm), 77GHz Radar & diurnal LWIR thermal fields on GPU."""
    if material_class not in SENSOR_PRIORS:
        raise ValueError(f"Unknown material_class={material_class!r}; expected one of {list(SENSOR_PRIORS)}")
    p = SENSOR_PRIORS[material_class]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb = torch.as_tensor(np.array(basecolor_lin, dtype=np.float32, copy=True) if isinstance(basecolor_lin, np.ndarray) else basecolor_lin, dtype=torch.float32, device=device)
    rgh = torch.as_tensor(np.array(roughness, dtype=np.float32, copy=True) if isinstance(roughness, np.ndarray) else roughness, dtype=torch.float32, device=device).clamp(0.02, 1.0)
    ny, nx = rgh.shape

    def _to_2d(val) -> torch.Tensor:
        if isinstance(val, np.ndarray):
            val = np.array(val, dtype=np.float32, copy=True)
        t = torch.as_tensor(val, dtype=torch.float32, device=device)
        return t.expand(ny, nx).clamp(0.0, 1.0) if t.ndim == 0 else t.clamp(0.0, 1.0)

    M = _to_2d(moisture)
    PUD = _to_2d(puddle_mask) if puddle_mask is not None else ((M - 0.68) * 3.4).clamp(0.0, 1.0)

    luma = (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722).clamp(0.0, 1.0)
    micro_grip = 0.82 + 0.34 * rgh

    # 1. Mechanical friction & hydroplaning puddle drop
    wet_factor = 1.0 - (1.0 - p.mu_wet_scale) * M
    mu_static = (p.mu_dry * micro_grip * wet_factor * (1.0 - 0.58 * PUD)).clamp(0.02, 1.35)
    mu_kinetic = (mu_static * (0.84 - 0.14 * PUD)).clamp(0.02, 1.20)
    youngs_gpa = torch.full((ny, nx), p.youngs_gpa, device=device) * (1.0 - 0.35 * M)

    # 2. Acoustic absorption & impact spectral centroid
    acoustic_abs = (p.acoustic_abs_dry * (0.75 + 0.50 * rgh) + 0.14 * M - 0.12 * PUD).clamp(0.01, 0.98)
    impact_hz = (p.impact_hz * (1.12 - 0.28 * rgh) * (1.0 - 0.22 * M) * (1.0 - 0.38 * PUD)).clamp(120.0, 6000.0)

    # 3. 905 nm & 1550 nm LiDAR (water absorbs strongly at 1550 nm; grazing puddles cause Fresnel specular dropouts!)
    cos_inc = max(0.08, math.cos(math.radians(float(incidence_deg))))
    grazing_spec_loss = (1.0 - 0.88 * PUD * (1.0 - cos_inc ** 1.8)).clamp(0.02, 1.0)
    nir_mod = 0.72 + 0.56 * luma
    lidar_905 = (p.lidar_905_reflectance * nir_mod * (1.0 - 0.38 * M) * grazing_spec_loss * (cos_inc ** 0.55)).clamp(0.005, 0.98)
    lidar_1550 = (p.lidar_1550_reflectance * nir_mod * (1.0 - 0.62 * M) * grazing_spec_loss * (cos_inc ** 0.60)).clamp(0.002, 0.98)
    # Multi-return probability peaks on porous foliage/gravel & drops to zero on solid flat surfaces
    lidar_dropout_prob = (PUD * (1.0 - 0.55 * cos_inc) * 0.92 + (1.0 - lidar_905).pow(3.0) * 0.18).clamp(0.0, 0.98)

    # 4. 77 GHz Automotive Radar backscatter RCS (dBsm/m^2): rough wet surfaces scatter more except smooth puddles!
    radar_77_db = (
        torch.full((ny, nx), p.radar_77ghz_rcs_db, device=device)
        + 6.5 * (rgh - 0.5)
        + 3.2 * M * (1.0 - PUD)
        - 11.5 * PUD
    ).clamp(-32.0, 12.0)

    # 5. Diurnal LWIR (8-14 um) Thermal Emissivity & Surface Temperature (C): solar absorption + thermal inertia + evaporation!
    lwir_emissivity = (p.lwir_emissivity + (0.985 - p.lwir_emissivity) * M).clamp(0.20, 0.995)
    solar_abs = (1.0 - luma).clamp(0.12, 0.96)
    if not is_night:
        # Daytime: dark low-albedo dry asphalt/granite heats up strongly; wet puddles & damp soil cool via evaporation!
        dT_solar = (solar_irradiance_w_m2 / 1000.0) * (24.0 * solar_abs * (1.15 - 0.35 * p.thermal_inertia))
        dT_evap = -(6.8 * M + 4.5 * PUD)
        temp_c = ambient_temp_c + dT_solar + dT_evap
    else:
        # Nighttime: high thermal inertia (granite/asphalt/water) stays WARMER while wood/soil/foliage radiate cold!
        temp_c = (ambient_temp_c - 6.5) + 7.2 * p.thermal_inertia + 3.2 * PUD - 2.4 * (1.0 - p.thermal_inertia) * rgh

    out = {
        "mu_static": mu_static,
        "mu_kinetic": mu_kinetic,
        "youngs_gpa": youngs_gpa,
        "acoustic_absorption": acoustic_abs,
        "impact_centroid_hz": impact_hz,
        "lidar_intensity_905nm": lidar_905,
        "lidar_intensity_1550nm": lidar_1550,
        "lidar_dropout_prob": lidar_dropout_prob,
        "radar_77ghz_rcs_db": radar_77_db,
        "lwir_emissivity": lwir_emissivity,
        "surface_temp_c": temp_c,
        "semantic_id": torch.full((ny, nx), float(p.semantic_id), device=device),
    }
    if height_mm is not None:
        out["height_mm"] = torch.as_tensor(height_mm, dtype=torch.float32, device=device)
    return out


def synthesize_contact_audio_wav(
    fields: dict[str, torch.Tensor],
    out_wav: Path,
    *,
    event: str = "footstep",          # footstep | tire_roll | pebble_impact
    duration_s: float = 1.6,
    sample_rate: int = 24000,
    seed: int = 1501,
) -> Path:
    """Synthesize a physical 16-bit PCM contact audio waveform directly from Simulature's modal centroid, damping & wetness."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)

    f0 = float(fields["impact_centroid_hz"].mean().item())
    damp = float(fields["acoustic_absorption"].mean().item())
    mu = float(fields["mu_static"].mean().item())
    wet = float(fields.get("lidar_dropout_prob", torch.zeros(1)).mean().item())

    sig = np.zeros(n, dtype=np.float32)
    if event == "tire_roll":
        # Continuous stochastic road-texture excitation filtered around contact cavity + tread pitch + water hiss!
        white = rng.standard_normal(n).astype(np.float32)
        # FFT bandpass shaping driven by impact_centroid_hz & wet splash high-frequency hiss
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
        spec = np.fft.rfft(white)
        low_rumble = np.exp(-((freqs - max(95.0, f0 * 0.14)) / 140.0) ** 2) * (1.2 - 0.5 * damp)
        tread_band = np.exp(-((freqs - min(1800.0, f0 * 0.55)) / 360.0) ** 2) * (0.45 + 0.45 * mu)
        wet_hiss = np.exp(-((freqs - 3800.0) / 1900.0) ** 2) * (wet * 1.45)
        sig = np.fft.irfft(spec * (low_rumble + tread_band + wet_hiss), n=n).astype(np.float32)
        # Subtle speed-dependent tire pitch amplitude envelope
        sig *= 0.82 + 0.18 * np.sin(2.0 * math.pi * 11.5 * t)
    else:
        # Discrete footstep / impact modal impulses + granular crunch/splash tail!
        hits = (0.15, 0.65, 1.15) if event == "footstep" else (0.12, 0.42, 0.78, 1.08)
        for h_t in hits:
            i0 = int(h_t * sample_rate)
            dt_len = min(n - i0, int(0.32 * sample_rate))
            if dt_len <= 16:
                continue
            tl = np.arange(dt_len, dtype=np.float32) / float(sample_rate)
            decay = 16.0 + 48.0 * damp
            # 3 inharmonic surface structural modes + granular scuff noise
            burst = (
                0.55 * np.sin(2.0 * math.pi * (f0 * 0.35) * tl) * np.exp(-decay * 0.65 * tl)
                + 0.30 * np.sin(2.0 * math.pi * (f0 * 0.78) * tl) * np.exp(-decay * 1.15 * tl)
                + 0.22 * rng.standard_normal(dt_len).astype(np.float32) * np.exp(-(10.0 + 28.0 * (1.0 - wet)) * tl)
            )
            sig[i0 : i0 + dt_len] += burst * (0.85 + 0.30 * rng.random())

    peak = max(float(np.abs(sig).max()), 1e-5)
    pcm = np.clip(sig / peak * 0.85, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).round().astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out_wav


def synthesize_urban_biome_av_groundtruth(
    grid_n: int = 256,
    *,
    wetness: float = 0.45,
    is_night: bool = False,
    seed: int = 1501,
) -> dict[str, np.ndarray]:
    """Generate synchronized multi-modal AV sensor ground truth directly on Simulature's `urban_street_courtyard` biome.

    Composites weathered asphalt roadbed, retroreflective thermoplastic crosswalk markings, raised broom-concrete
    curbs/sidewalks, cast-iron storm-drain grates, and rain-gutter hydroplaning puddles into pixel-aligned
    height, semantic ID, 905/1550 nm LiDAR, 77 GHz Radar RCS, LWIR thermal, and tire-friction maps.
    """
    xs = np.linspace(-1.0, 1.0, grid_n, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, grid_n, dtype=np.float32)
    U, V = np.meshgrid(xs, ys)

    # Physical urban street geometry: 2% crowned asphalt roadbed, 16 cm raised concrete curbs & sidewalks, recessed storm drains
    in_road = np.abs(U) <= 0.34
    is_sidewalk = ~in_road
    road_crown = 0.08 * np.maximum(0.0, 1.0 - (U / 0.34) ** 2) * in_road
    curb_step = 0.16 * (0.5 * (1.0 + np.tanh((np.abs(U) - 0.34) / 0.012)))
    H = (road_crown + curb_step).astype(np.float32)

    # Zebra crosswalk stripes across road at V in [0.22, 0.44]
    stripe_band = (V >= 0.22) & (V <= 0.44) & (np.abs(U) <= 0.30)
    is_crosswalk = stripe_band & (np.sin(U * 38.0) > 0.15)
    # Double-yellow centerlines
    is_yellow = (np.abs(np.abs(U) - 0.016) < 0.008) & (V < 0.16)
    is_paint = is_crosswalk | is_yellow
    # Cast-iron storm-drain grates recessed along road gutters
    is_grate = (
        ((np.abs(U + 0.31) < 0.032) & (np.abs(V - 0.05) < 0.055))
        | ((np.abs(U - 0.31) < 0.032) & (np.abs(V + 0.35) < 0.055))
    )
    H = np.where(is_grate, H - 0.035, H)
    # Wet curb-gutter puddles pooling right next to the 16 cm curbs!
    gutter_dist = np.abs(np.abs(U) - 0.30)
    puddle = np.clip((1.0 - gutter_dist / 0.075) * wetness * (0.6 + 0.4 * np.sin(V * 9.0 + 0.5)), 0.0, 1.0) * in_road
    moist = np.clip(wetness * 0.55 + puddle * 0.65, 0.0, 1.0).astype(np.float32)

    # Synthesize class-accurate fields and composite cleanly!
    alb = np.full((grid_n, grid_n, 3), 0.065, dtype=np.float32)
    rgh = np.full((grid_n, grid_n), 0.78, dtype=np.float32)
    alb[is_sidewalk] = np.array([0.36, 0.35, 0.32], np.float32)
    rgh[is_sidewalk] = 0.84
    alb[is_paint] = np.array([0.74, 0.72, 0.66], np.float32)
    rgh[is_paint] = 0.56
    alb[is_grate] = np.array([0.14, 0.12, 0.11], np.float32)
    rgh[is_grate] = 0.42

    f_asph = synthesize_multimodal_fields(alb, rgh, "asphalt", moisture=moist, puddle_mask=puddle, is_night=is_night)
    f_conc = synthesize_multimodal_fields(alb, rgh, "concrete", moisture=moist * 0.6, puddle_mask=np.zeros_like(puddle), is_night=is_night)
    f_pnt  = synthesize_multimodal_fields(alb, rgh, "road_paint", moisture=moist * 0.7, puddle_mask=puddle * 0.5, is_night=is_night)
    f_met  = synthesize_multimodal_fields(alb, rgh, "metal", moisture=moist, puddle_mask=puddle * 0.4, is_night=is_night)

    out: dict[str, np.ndarray] = {"height_m": H.astype(np.float32), "puddle_mask": puddle.astype(np.float32)}
    sem = np.full((grid_n, grid_n), SENSOR_PRIORS["asphalt"].semantic_id, dtype=np.int32)
    sem[is_sidewalk] = SENSOR_PRIORS["concrete"].semantic_id
    sem[is_paint] = SENSOR_PRIORS["road_paint"].semantic_id
    sem[is_grate] = SENSOR_PRIORS["metal"].semantic_id
    out["semantic_id"] = sem

    for key in (
        "lidar_intensity_905nm",
        "lidar_intensity_1550nm",
        "lidar_dropout_prob",
        "radar_77ghz_rcs_db",
        "surface_temp_c",
        "mu_static",
    ):
        arr = f_asph[key].detach().cpu().numpy().copy()
        arr[is_sidewalk] = f_conc[key].detach().cpu().numpy()[is_sidewalk]
        arr[is_paint] = f_pnt[key].detach().cpu().numpy()[is_paint]
        arr[is_grate] = f_met[key].detach().cpu().numpy()[is_grate]
        out[key] = arr.astype(np.float32)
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


# ---------------------------------------------------------------------------
# True 3D Multi-Bounce / Volumetric Sensor Physics (LiDAR, Radar, LWIR, Modal Audio)
# ---------------------------------------------------------------------------

def simulate_lidar_multireturn_3d(
    H: np.ndarray,
    canopy_height_m: np.ndarray,
    canopy_lai: np.ndarray,
    extent_m: float,
    *,
    sensor_pos_xyz: tuple[float, float, float] = (0.0, 22.0, -35.0),
    water_mask: np.ndarray | None = None,
    beam_div_mrad: float = 1.8,
    n_rays_az: int = 96,
    n_rays_el: int = 48,
) -> dict[str, np.ndarray]:
    """3D beam-divergence multi-return LiDAR ray-marching through Beer-Lambert canopy foliage onto terrain.

    Computes physical first-return (canopy crown top), last-return (ground beneath penetrable foliage),
    discrete return count (1..3), canopy penetration fraction, and dual-wavelength 905/1550 nm intensities
    including grazing-angle Fresnel specular dropout on standing water!
    """
    H_np = np.asarray(H, dtype=np.float32)
    ch_np = np.asarray(canopy_height_m, dtype=np.float32)
    lai_np = np.asarray(canopy_lai, dtype=np.float32)
    ny, nx = H_np.shape
    half = 0.5 * float(extent_m)
    dx = float(extent_m) / max(nx - 1, 1)
    wm_np = np.asarray(water_mask, dtype=np.float32) if water_mask is not None else np.zeros_like(H_np)

    sx, sy, sz = map(float, sensor_pos_xyz)
    # Cast a structured fan of rays spanning the terrain basin footprint
    az_grid = np.linspace(-0.62, 0.62, n_rays_az, dtype=np.float32)
    el_grid = np.linspace(-0.68, -0.08, n_rays_el, dtype=np.float32)
    EL, AZ = np.meshgrid(el_grid, az_grid, indexing="ij")

    # Ray directions oriented from sensor toward basin center (0, mean(H), 0)
    to_c = np.array([-sx, float(H_np.mean()) - sy, -sz], dtype=np.float32)
    base_yaw = math.atan2(float(to_c[0]), float(to_c[2]))
    yaw = base_yaw + AZ
    dx_r = np.cos(EL) * np.sin(yaw)
    dy_r = np.sin(EL)
    dz_r = np.cos(EL) * np.cos(yaw)

    first_range = np.full((n_rays_el, n_rays_az), np.nan, dtype=np.float32)
    last_range = np.full((n_rays_el, n_rays_az), np.nan, dtype=np.float32)
    return_count = np.zeros((n_rays_el, n_rays_az), dtype=np.int32)
    canopy_pen = np.ones((n_rays_el, n_rays_az), dtype=np.float32)
    int_905 = np.zeros((n_rays_el, n_rays_az), dtype=np.float32)
    int_1550 = np.zeros((n_rays_el, n_rays_az), dtype=np.float32)

    # Vectorized ray march (160 steps across domain diagonal)
    max_dist = float(extent_m) * 1.65
    t_steps = np.linspace(1.0, max_dist, 160, dtype=np.float32)
    dt_step = float(t_steps[1] - t_steps[0])
    trans = np.ones((n_rays_el, n_rays_az), dtype=np.float32)
    hit_canopy = np.zeros((n_rays_el, n_rays_az), dtype=bool)
    hit_ground = np.zeros((n_rays_el, n_rays_az), dtype=bool)

    gz, gx = np.gradient(H_np, dx)
    for t_cur in t_steps:
        active = ~hit_ground
        if not np.any(active):
            break
        px = sx + dx_r * t_cur
        py = sy + dy_r * t_cur
        pz = sz + dz_r * t_cur

        in_dom = active & (np.abs(px) <= half) & (np.abs(pz) <= half)
        if not np.any(in_dom):
            continue

        ci = np.clip(((px + half) / float(extent_m) * (nx - 1)).astype(np.int32), 0, nx - 1)
        ri = np.clip(((pz + half) / float(extent_m) * (ny - 1)).astype(np.int32), 0, ny - 1)
        h_g = H_np[ri, ci]
        c_h = ch_np[ri, ci]
        c_lai = lai_np[ri, ci]

        # Volumetric canopy intersection (Beer-Lambert extinction k_ext = 0.52 * LAI / crown_thickness)
        in_crown = in_dom & (c_h > 0.35) & (py > h_g + 0.25) & (py <= h_g + c_h)
        if np.any(in_crown):
            # Beam footprint radius increases with divergence -> averages partial interception
            foot_r = t_cur * (beam_div_mrad * 1e-3)
            k_vol = (0.52 * c_lai / np.maximum(c_h, 0.8)) * (1.0 / (1.0 + 0.15 * foot_r))
            att = np.exp(-k_vol * dt_step)
            new_first = in_crown & (~hit_canopy) & (c_lai > 0.25)
            first_range = np.where(new_first, t_cur, first_range)
            return_count = np.where(new_first, return_count + 1, return_count)
            # Mid-crown secondary return if optical depth crosses 50%
            mid_hit = in_crown & hit_canopy & (return_count == 1) & (trans < 0.65) & (trans > 0.18)
            return_count = np.where(mid_hit, return_count + 1, return_count)
            hit_canopy = hit_canopy | new_first
            trans = np.where(in_crown, trans * att, trans)

        # Ground intersection
        g_hit = in_dom & (py <= h_g)
        if np.any(g_hit):
            # Surface normal & incidence angle cosine
            nx_g = -gx[ri, ci]; nz_g = -gz[ri, ci]
            n_len = np.sqrt(nx_g * nx_g + 1.0 + nz_g * nz_g)
            cos_i = np.clip(-(dx_r * (nx_g / n_len) + dy_r * (1.0 / n_len) + dz_r * (nz_g / n_len)), 0.02, 1.0)
            is_wet = wm_np[ri, ci] > 0.35
            # Fresnel specular dropout at grazing water incidence
            fresnel_keep = np.where(is_wet, np.clip((cos_i - 0.35) / 0.55, 0.01, 0.35), 1.0)
            # 1/R^2 range attenuation (normalized at 20 m)
            r_att = np.clip((20.0 / np.maximum(t_cur, 2.0)) ** 2, 0.05, 4.0)
            g_ret_905 = trans * cos_i * fresnel_keep * r_att * np.where(is_wet, 0.08, 0.45)
            g_ret_1550 = trans * cos_i * fresnel_keep * r_att * np.where(is_wet, 0.015, 0.36)
            detected = g_hit & (g_ret_905 > 0.015)

            first_range = np.where(detected & np.isnan(first_range), t_cur, first_range)
            last_range = np.where(detected, t_cur, last_range)
            return_count = np.where(detected, return_count + 1, return_count)
            canopy_pen = np.where(g_hit, trans, canopy_pen)
            # Combined intensity includes canopy return if ground was attenuated
            can_int905 = np.where(hit_canopy, (1.0 - trans) * 0.62 * np.clip((20.0 / np.maximum(np.nan_to_num(first_range, nan=t_cur), 2.0)) ** 2, 0.05, 4.0), 0.0)
            can_int1550 = np.where(hit_canopy, (1.0 - trans) * 0.28 * np.clip((20.0 / np.maximum(np.nan_to_num(first_range, nan=t_cur), 2.0)) ** 2, 0.05, 4.0), 0.0)
            int_905 = np.where(g_hit, np.clip(g_ret_905 + can_int905, 0.0, 1.0), int_905)
            int_1550 = np.where(g_hit, np.clip(g_ret_1550 + can_int1550, 0.0, 1.0), int_1550)
            hit_ground = hit_ground | g_hit

    return {
        "first_return_range_m": first_range,
        "last_return_range_m": last_range,
        "return_count": return_count,
        "canopy_penetration_frac": canopy_pen,
        "intensity_905nm": int_905,
        "intensity_1550nm": int_1550,
    }


def simulate_radar_multipath_doppler_3d(
    H: np.ndarray,
    vel_x: np.ndarray,
    vel_z: np.ndarray,
    water_mask: np.ndarray,
    roughness: np.ndarray,
    extent_m: float,
    *,
    sensor_pos_xyz: tuple[float, float, float] = (0.0, 2.0, -30.0),
    carrier_ghz: float = 77.0,
) -> dict[str, np.ndarray]:
    """77 GHz FMCW radar equation with Bragg rough scatter, 2-bounce specular ground multipath ghosts & radial Doppler."""
    H_np = np.asarray(H, dtype=np.float32)
    vx = np.asarray(vel_x, dtype=np.float32)
    vz = np.asarray(vel_z, dtype=np.float32)
    wm = np.asarray(water_mask, dtype=np.float32)
    rgh = np.asarray(roughness, dtype=np.float32)
    ny, nx = H_np.shape
    half = 0.5 * float(extent_m)
    xs = np.linspace(-half, half, nx, dtype=np.float32)
    zs = np.linspace(-half, half, ny, dtype=np.float32)
    Z, X = np.meshgrid(zs, xs, indexing="ij")

    sx, sy, sz = map(float, sensor_pos_xyz)
    rx, ry, rz = X - sx, H_np - sy, Z - sz
    R = np.sqrt(rx * rx + ry * ry + rz * rz + 1e-4)
    ux, uy, uz = rx / R, ry / R, rz / R

    # Direct monostatic Bragg rough-surface backscatter + 1/R^4 radar equation (normalized at 15 m)
    sigma0_db = -14.0 + 9.0 * (rgh - 0.5) - 12.0 * np.clip(wm, 0.0, 1.0)
    range_loss_db = -40.0 * np.log10(np.maximum(R / 15.0, 0.25))
    direct_rx_db = np.clip(sigma0_db + range_loss_db, -65.0, 15.0)

    # 2-bounce wet-surface multipath ghosting: specular reflection off smooth water/wet pavement hits elevated targets
    gz, gx = np.gradient(H_np, float(extent_m) / max(nx - 1, 1))
    slope_facing = np.clip(-(gx * ux + gz * uz), 0.0, 2.0)
    # Check smooth reflective foreground apron (water or glossy low-roughness surface)
    spec_ground = np.clip(np.maximum(wm, (0.30 - rgh) / 0.25), 0.0, 1.0)
    # Multipath ghost strength peaks where steep vertical reflectors sit behind smooth specular foreground
    with torch.no_grad():
        sg_t = torch.as_tensor(spec_ground)[None, None]
        fg_spec = torch.nn.functional.avg_pool2d(sg_t, 9, stride=1, padding=4)[0, 0].numpy()
    ghost_power = fg_spec * np.clip(slope_facing, 0.0, 1.5) * np.exp(-np.maximum(R - 18.0, 0.0) / 35.0)
    ghost_rcs_db = np.where(ghost_power > 0.02, -18.0 + 14.0 * np.log10(np.maximum(ghost_power, 1e-3)), -65.0)

    # Radial Doppler shift f_D = -2 * v_radial / lambda (lambda ~ 3.89 mm at 77 GHz)
    lam_m = 2.99792458e8 / (float(carrier_ghz) * 1e9)
    v_rad = vx * ux + vz * uz
    doppler_hz = (-2.0 * v_rad / lam_m).astype(np.float32)

    return {
        "range_m": R.astype(np.float32),
        "direct_rx_db": direct_rx_db.astype(np.float32),
        "multipath_ghost_db": ghost_rcs_db.astype(np.float32),
        "doppler_hz": doppler_hz,
    }


def simulate_radiative_lwir_3d(
    albedo_luma: np.ndarray,
    emissivity: np.ndarray,
    thermal_inertia: np.ndarray,
    sky_view_factor: np.ndarray,
    moisture: np.ndarray,
    *,
    solar_irradiance_wm2: np.ndarray | float = 680.0,
    air_temp_c: float = 18.0,
    sky_temp_c: float = -12.0,
    wind_speed_ms: float = 2.5,
    is_night: bool = False,
    iters: int = 24,
) -> dict[str, np.ndarray]:
    """Solve Stefan-Boltzmann radiative + convective + evaporative surface energy balance for LWIR ground truth."""
    sigma = 5.670374419e-8
    alb = np.clip(np.asarray(albedo_luma, dtype=np.float64), 0.02, 0.95)
    eps = np.clip(np.asarray(emissivity, dtype=np.float64), 0.20, 0.995)
    ti = np.clip(np.asarray(thermal_inertia, dtype=np.float64), 0.05, 1.0)
    svf = np.clip(np.asarray(sky_view_factor, dtype=np.float64), 0.05, 1.0)
    moist = np.clip(np.asarray(moisture, dtype=np.float64), 0.0, 1.0)

    I_sol = np.zeros_like(alb) if is_night else np.broadcast_to(np.asarray(solar_irradiance_wm2, dtype=np.float64), alb.shape)
    T_air = float(air_temp_c) + 273.15
    T_sky = float(sky_temp_c) + 273.15
    h_conv = 5.8 + 3.9 * max(float(wind_speed_ms), 0.1)  # W/(m^2 K) forced+free convection

    # Ground/subsurface storage temperature lags air temperature via thermal inertia
    T_sub = T_air + (4.5 * ti if is_night else -2.5 * ti)
    g_sub = 3.5 + 14.0 * ti  # substrate conduction coupling W/(m^2 K)

    T = np.full_like(alb, T_air)
    for _ in range(max(4, int(iters))):
        # 1-bounce terrain-to-terrain neighborhood radiative temperature
        with torch.no_grad():
            t4_nbr = torch.nn.functional.avg_pool2d(torch.as_tensor(T ** 4)[None, None], 7, stride=1, padding=3)[0, 0].numpy()
        q_sw = (1.0 - alb) * I_sol
        q_lw_in = eps * sigma * (svf * (T_sky ** 4) + (1.0 - svf) * t4_nbr)
        # Evaporative latent heat cooling proportional to moisture & vapor deficit
        q_evap = moist * (28.0 + 0.22 * q_sw)
        # Newton step on residual R(T) = eps*sigma*T^4 + h_conv*(T - T_air) + g_sub*(T - T_sub) + q_evap - q_sw - q_lw_in = 0
        res = eps * sigma * (T ** 4) + h_conv * (T - T_air) + g_sub * (T - T_sub) + q_evap - q_sw - q_lw_in
        dres = 4.0 * eps * sigma * (T ** 3) + h_conv + g_sub
        T = np.clip(T - 0.75 * res / np.maximum(dres, 1e-3), 210.0, 365.0)

    radiance_wm2 = eps * sigma * (T ** 4)
    return {
        "surface_temp_c": (T - 273.15).astype(np.float32),
        "lwir_radiance_wm2": radiance_wm2.astype(np.float32),
        "energy_residual_wm2": np.abs(res).astype(np.float32),
    }


def synthesize_modal_contact_audio_wav(
    material_class: str,
    out_wav: Path,
    *,
    moisture: float = 0.0,
    impact_velocity_ms: float = 1.4,
    granular_density: float = 0.5,
    duration_s: float = 1.6,
    sample_rate: int = 24000,
    seed: int = 1509,
) -> Path:
    """Physically modeled 8-mode damped plate/Helmholtz resonator + Hertzian granular contact micro-impacts."""
    if material_class not in SENSOR_PRIORS:
        raise ValueError(f"Unknown material_class={material_class!r}")
    p = SENSOR_PRIORS[material_class]
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    n = int(round(duration_s * sample_rate))
    sig = np.zeros(n, dtype=np.float32)
    f0 = p.impact_hz * (1.0 - 0.18 * float(np.clip(moisture, 0.0, 1.0)))
    # Inharmonic Kirchhoff plate / rock eigenfrequency ratios
    mode_ratios = np.array([1.0, 1.59, 2.14, 2.65, 3.16, 3.82, 4.49, 5.21], dtype=np.float32)
    mode_amps = np.array([1.0, 0.72, 0.54, 0.41, 0.30, 0.22, 0.15, 0.10], dtype=np.float32)
    base_decay = 14.0 + 62.0 * p.acoustic_abs_dry * (1.0 + 0.45 * moisture)

    # Primary impacts + Poisson train of Hertzian granular grain-grain clicks (gravel/sand/snow/soil)
    n_micro = int(12 + 48 * float(np.clip(granular_density, 0.0, 1.0)) * (1.0 if p.youngs_gpa < 15.0 else 0.25))
    events = [(0.12, 1.0), (0.62, 0.92), (1.12, 0.96)]
    for t_main, _ in list(events):
        for _ in range(n_micro // 3):
            dt_g = float(rng.exponential(0.045))
            if t_main + dt_g < duration_s - 0.05:
                events.append((t_main + dt_g, float(rng.uniform(0.08, 0.28))))

    for ev_t, amp_scale in events:
        i0 = int(ev_t * sample_rate)
        seg_n = min(n - i0, int(0.28 * sample_rate))
        if seg_n <= 16:
            continue
        tl = np.arange(seg_n, dtype=np.float32) / float(sample_rate)
        # Hertzian contact pulse duration scales with E^(-2/5) * v^(-1/5)
        tau_h = max(0.00025, 0.0022 * ((max(p.youngs_gpa, 0.02) / 10.0) ** -0.4) * (max(impact_velocity_ms, 0.2) ** -0.2))
        pulse = np.sin(np.minimum(tl / tau_h, 1.0) * math.pi) * (tl <= tau_h)
        burst = 0.35 * pulse.astype(np.float32)
        for mr, ma in zip(mode_ratios, mode_amps):
            fm = min(f0 * float(mr) * float(rng.uniform(0.96, 1.04)), sample_rate * 0.44)
            dm = base_decay * (0.65 + 0.38 * float(mr))
            burst += (float(ma) * np.sin(2.0 * math.pi * fm * tl) * np.exp(-dm * tl)).astype(np.float32)
        if moisture > 0.25:
            burst += (0.28 * moisture * rng.standard_normal(seg_n).astype(np.float32) * np.exp(-18.0 * tl))
        sig[i0 : i0 + seg_n] += burst * float(amp_scale * impact_velocity_ms)

    peak = max(float(np.abs(sig).max()), 1e-5)
    pcm16 = (np.clip(sig / peak * 0.85, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out_wav
