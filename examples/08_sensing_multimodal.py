"""Example 08 — Multi-Modal Robotics & Sensor Ground-Truth Fields (Climate-Coupled).

Couples `simulature.matter` (weathered asphalt) + `simulature.climate` (GPU hydraulic runoff
& concave puddle pooling — ZERO artificial circular blobs!) + `simulature.sensing` to generate:
  - Static/kinetic tire friction (mu_s) with puddle hydroplaning drop
  - 905 nm LiDAR return intensity (grazing Fresnel puddle dropouts!)
  - 77 GHz automotive radar RCS (dBsm/m^2)
  - Daytime vs. Nighttime LWIR Thermal (8-14 um) inertia & evaporative cooling contrast
  - Synthesized physical tire-roll contact audio waveform (`.wav`)
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from _common import colormap_viridis, maybe_open_image, parse_example_args, save_contact_sheet, to_rgb_u8
from simulature.climate import ClimateConfig, solve_climate_fields
from simulature.matter.architectural import gen_asphalt_weathered
from simulature.sensing import synthesize_contact_audio_wav, synthesize_multimodal_fields


def main() -> int:
    args = parse_example_args("Simulature Example 08: Multi-Modal Robotics & Sensor Fields")
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as td:
        pack = Path(td)
        gen_asphalt_weathered(pack, res=512, seed=808)
        alb_srgb = np.asarray(Image.open(pack / "asphalt_weathered_2k_albedo.png").convert("RGB"), dtype=np.float32) / 255.0
        alb_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
        mr = np.asarray(Image.open(pack / "asphalt_weathered_2k_mr.png").convert("RGB"), dtype=np.float32) / 255.0
        rgh = mr[..., 1]

    # Real GPU hydraulic runoff & standing-water pooling over subtly crowned asphalt road micro-topography!
    ny, nx = rgh.shape
    ys, xs = np.meshgrid(np.linspace(-1, 1, ny, dtype=np.float32), np.linspace(-1, 1, nx, dtype=np.float32), indexing="ij")
    rng = np.random.default_rng(808)
    fy = np.fft.fftfreq(ny)[:, None]; fx = np.fft.rfftfreq(nx)[None, :]
    kr = np.sqrt(fx * fx + fy * fy)
    undul = np.fft.irfft2(np.where(kr > 0.005, 1.0 / np.maximum(kr, 1e-4) ** 2.1, 0.0) * np.exp(-((kr / 0.06) ** 2)) * np.exp(1j * rng.uniform(0, 2 * np.pi, kr.shape)), s=(ny, nx)).astype(np.float32)
    undul = undul / max(float(undul.std()), 1e-5) * 0.14
    H_road = (0.28 * (xs - 0.15) ** 2 - 0.34 * np.exp(-((xs - 0.25) ** 2 + (ys - 0.12) ** 2) / 0.22) + undul).astype(np.float32)
    clim = solve_climate_fields(H_road, ClimateConfig(annual_precip_mm=1350.0, wind_speed_ms=5.0, years=10.0, cell_size_m=0.05))
    moisture = clim["soil_moisture"].cpu().numpy().astype(np.float32)
    puddle = clim["standing_water"].cpu().numpy().astype(np.float32)

    day_f = synthesize_multimodal_fields(alb_lin, rgh, "asphalt", moisture=moisture, puddle_mask=puddle, incidence_deg=48.0, is_night=False)
    night_f = synthesize_multimodal_fields(alb_lin, rgh, "asphalt", moisture=moisture, puddle_mask=puddle, incidence_deg=48.0, is_night=True)

    mu_s = day_f["mu_static"].cpu().numpy()
    lidar = day_f["lidar_intensity_905nm"].cpu().numpy()
    radar = day_f["radar_77ghz_rcs_db"].cpu().numpy()
    t_day = day_f["surface_temp_c"].cpu().numpy()
    t_ngt = night_f["surface_temp_c"].cpu().numpy()

    # Physical invariants: climate-routed wet puddles drop friction, LiDAR return, and daytime temperature!
    q_lo, q_hi = np.quantile(puddle, 0.15), np.quantile(puddle, 0.90)
    dry_m = puddle <= max(q_lo, 0.05)
    wet_m = puddle >= max(q_hi, 0.35)
    assert mu_s[wet_m].mean() < mu_s[dry_m].mean() * 0.78
    assert lidar[wet_m].mean() < lidar[dry_m].mean() * 0.75
    assert t_day[wet_m].mean() < t_day[dry_m].mean() - 1.5

    wav_p = args.out_dir / "08_tire_wet_asphalt.wav"
    synthesize_contact_audio_wav(day_f, wav_p, event="tire_roll", duration_s=1.4)

    out_png = args.out_dir / "08_sensing_multimodal.png"
    wet_vis = alb_srgb * (1.0 - 0.38 * moisture[..., None] - 0.18 * puddle[..., None]) + np.array([0.08, 0.11, 0.15], np.float32) * (0.35 * puddle[..., None])
    save_contact_sheet(
        [
            ("Aged Asphalt + Climate Hydraulic Puddles", to_rgb_u8(wet_vis)),
            (f"Static Friction mu_s ({mu_s.min():.2f}..{mu_s.max():.2f})", colormap_viridis(mu_s)),
            (f"905nm LiDAR Return (Puddle Dropouts)", colormap_viridis(lidar)),
            (f"77GHz Radar RCS ({radar.min():.1f}..{radar.max():.1f} dB)", colormap_viridis(radar)),
            (f"Daytime LWIR Temp ({t_day.min():.1f}..{t_day.max():.1f} C)", colormap_viridis(t_day)),
            (f"Nighttime LWIR Temp ({t_ngt.min():.1f}..{t_ngt.max():.1f} C)", colormap_viridis(t_ngt)),
        ],
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=f"Simulature 08 - Climate-Coupled Multi-Modal Sensors (dry mu={mu_s[dry_m].mean():.2f} vs puddle mu={mu_s[wet_m].mean():.2f})",
    )
    print(
        f"[PASS] 08_sensing_multimodal | mu_s dry={mu_s[dry_m].mean():.3f} puddle={mu_s[wet_m].mean():.3f} "
        f"day_T={t_day[dry_m].mean():.1f}->{t_day[wet_m].mean():.1f}C | wav={wav_p.name} "
        f"({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
