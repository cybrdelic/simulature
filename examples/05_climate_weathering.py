"""Example 05 — GPU Coupled Climate & Surface Weathering (Sierra vs Coastal Bluff).

Runs solve_climate_fields() on a synthetic ridge-and-valley heightfield under two
contrasting climates (Sierra alpine moss vs Del Playa oceanfront salt-spray), couples
both fields onto a live 512x512 Simulature stucco/concrete surface via
apply_climate_weathering(), verifies physical trends, and exports a 6-panel sheet.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from _common import colormap_viridis, maybe_open_image, parse_example_args, save_contact_sheet, to_rgb_u8
from simulature.climate.weather_fields import ClimateConfig, apply_climate_weathering, solve_climate_fields
from simulature.matter.architectural import gen_stucco_california


def _make_bluff_heightfield(n: int = 256) -> np.ndarray:
    """Realistic multi-octave coastal bluff ridge + meandering drainage gully (zero synthetic sin*cos grid)."""
    rng = np.random.default_rng(2026)
    xs = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    # Asymmetric coastal bluff ridge + meandering incised arroyo channel + broad mossy valley basin
    gully_x = 0.22 + 0.14 * np.sin(Y * 2.4 + 0.5) + 0.05 * np.cos(Y * 5.3 - 0.8)
    gully_dist = X - gully_x
    ridge = 6.4 * np.exp(-((X + 0.30) ** 2) / 0.24 - ((Y - 0.14) ** 2) / 0.52)
    arroyo = -2.2 * np.exp(-(gully_dist ** 2) / 0.065) * (0.70 + 0.30 * (0.5 - Y * 0.5))
    basin = -2.9 * np.exp(-((X - 0.28) ** 2 + (Y + 0.22) ** 2) / 0.18)
    # Multi-octave geological terrain roughness (smooth meter-scale bluff relief, zero checkerboard grid)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    k = np.sqrt(fx * fx + fy * fy)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=k.shape)
    amp = np.where(k > 0.012, 1.0 / np.maximum(k, 1e-4) ** 2.1, 0.0) * np.exp(-((k / 0.075) ** 2))
    spec = amp * (np.cos(phase) + 1j * np.sin(phase))
    micro = np.fft.irfft2(spec, s=(n, n)).astype(np.float32)
    micro = (micro / max(float(micro.std()), 1e-5)) * 0.30
    return (ridge + arroyo + basin + micro + 3.6).astype(np.float32)


def main() -> int:
    args = parse_example_args("Simulature Example 05: Coupled Climate & Surface Weathering")
    t0 = time.perf_counter()

    H = _make_bluff_heightfield(256)
    sierra = solve_climate_fields(
        H,
        ClimateConfig(
            wind_dir_deg=230.0,
            wind_speed_ms=5.8,
            annual_precip_mm=1250.0,
            coastal_salinity=0.0,
            mean_temp_c=8.5,
            years=50.0,
        ),
    )
    coastal = solve_climate_fields(
        H,
        ClimateConfig(
            wind_dir_deg=255.0,
            wind_speed_ms=11.0,
            annual_precip_mm=410.0,
            coastal_salinity=0.92,
            mean_temp_c=16.5,
            years=40.0,
        ),
    )

    with tempfile.TemporaryDirectory() as td:
        pack = Path(td)
        gen_stucco_california(pack, res=512, seed=405)
        alb_srgb = np.asarray(Image.open(pack / "stucco_2k_albedo.png").convert("RGB"), dtype=np.float32) / 255.0
        alb_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
        nrm_u = np.asarray(Image.open(pack / "stucco_2k_normal.png").convert("RGB"), dtype=np.float32) / 255.0
        mr = np.asarray(Image.open(pack / "stucco_2k_mr.png").convert("RGB"), dtype=np.float32) / 255.0
        ao = mr[..., 0]
        rgh = mr[..., 1]

    w_sierra = apply_climate_weathering(alb_lin, rgh, ao, sierra, strength=1.0, porosity=0.68, normal_gl=nrm_u)
    w_coastal = apply_climate_weathering(alb_lin, rgh, ao, coastal, strength=1.0, porosity=0.68, normal_gl=nrm_u)

    def _shade_lit(a_lin: np.ndarray, n_gl: np.ndarray, a_occ: np.ndarray, r_val: np.ndarray) -> np.ndarray:
        N = n_gl * 2.0 - 1.0
        N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
        L = np.array([0.62, 0.44, 0.65], dtype=np.float32)
        L /= np.linalg.norm(L)
        H = L + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        H /= np.linalg.norm(H)
        ndl = np.clip(np.sum(N * L[None, None, :], axis=-1, keepdims=True), 0.0, 1.0)
        ndh = np.clip(np.sum(N * H[None, None, :], axis=-1, keepdims=True), 0.0, 1.0)
        spec = np.power(ndh, 2.0 + 42.0 * (1.0 - r_val[..., None]) ** 2) * (0.04 + 0.14 * (1.0 - r_val[..., None]))
        lit = a_lin * (1.45 * ndl * (0.35 + 0.65 * a_occ[..., None]) + 0.36 * a_occ[..., None]) + spec * ndl
        x = np.maximum(lit, 0.0)
        tm = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
        return to_rgb_u8(tm, linear=True)

    sierra_moss = float(w_sierra["moss_mask"].mean().item())
    sierra_salt = float(w_sierra["salt_mask"].mean().item())
    coastal_salt = float(w_coastal["salt_mask"].mean().item())
    assert sierra_salt < 1e-4, f"Inland climate should have zero salt, got {sierra_salt}"
    assert coastal_salt > 0.10, f"Coastal climate should produce salt crust, got {coastal_salt}"
    assert sierra_moss > 0.03, f"Sierra climate should grow moss, got {sierra_moss}"

    out_png = args.out_dir / "05_climate_weathering.png"
    save_contact_sheet(
        [
            ("Base Surface (Unweathered Stucco PBR)", _shade_lit(alb_lin, nrm_u, ao, rgh)),
            (f"Sierra 3D Moss Cushions (moss={sierra_moss:.2f})", _shade_lit(
                w_sierra["albedo_lin"].cpu().numpy(), w_sierra["normal_gl"].cpu().numpy(),
                w_sierra["ao"].cpu().numpy(), w_sierra["roughness"].cpu().numpy(),
            )),
            (f"Coastal 3D Salt Crust (salt={coastal_salt:.2f})", _shade_lit(
                w_coastal["albedo_lin"].cpu().numpy(), w_coastal["normal_gl"].cpu().numpy(),
                w_coastal["ao"].cpu().numpy(), w_coastal["roughness"].cpu().numpy(),
            )),
            ("Sierra Hydraulic Runoff Flux", colormap_viridis(sierra["runoff_flux"].cpu().numpy())),
            ("Sierra Moss Colonization Mask", colormap_viridis(sierra["moss_colonization"].cpu().numpy(), 0.0, 1.0)),
            ("Coastal Salt-Spray Deposition", colormap_viridis(coastal["salt_corrosion"].cpu().numpy(), 0.0, 1.0)),
        ],
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=f"Simulature 05 — GPU Climate & Weathering (sierra_moss={sierra_moss:.3f}, coastal_salt={coastal_salt:.3f})",
    )
    print(
        f"[PASS] 05_climate_weathering | sierra_moss={sierra_moss:.3f} "
        f"coastal_salt={coastal_salt:.3f} ({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
