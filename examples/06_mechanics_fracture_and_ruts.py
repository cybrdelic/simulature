"""Example 06 — Orthotropic Wood-Knot Fracture Mechanics & Elastoplastic Tire-Lug Rutting.

Runs solve_fracture_mechanics() directly on a LIVE synthesized 3D Simulature `scots_pine` sawn plank
(with real branch knots, 3D deflected fiber-angle field `anisotropy.png`, drying checks, and fungal rot)
using Hankinson's orthotropic strength law, and runs Bekker-Wong chevron-lug tire rut compaction over a
real GPU hydraulic-climate soil moisture field (ZERO 1D sine-wave toy inputs!).
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from _common import colormap_viridis, maybe_open_image, parse_example_args, save_contact_sheet, to_rgb_u8
from simulature.climate.weather_fields import ClimateConfig, solve_climate_fields
from simulature.matter.wood import WoodRecipe, generate_wood_pbr
from simulature.mechanics.fracture_wear import simulate_tire_rut_wear, solve_fracture_mechanics


def main() -> int:
    args = parse_example_args("Simulature Example 06: Wood-Knot Orthotropic Fracture & Elastoplastic Tire Ruts")
    t0 = time.perf_counter()

    # 1. Live 3D volumetric Scots Pine sawn plank with real knots, swirled grain & drying checks!
    with tempfile.TemporaryDirectory(prefix="sim_ex06_") as td:
        wdir = Path(td)
        generate_wood_pbr(
            WoodRecipe(
                species="scots_pine", cut="flat", width_mm=240.0, height_mm=240.0,
                res_x=512, res_y=512, age_years=175, knots=2, drying_checks=0.72, wear_level=0.35, seed=747,
            ),
            wdir,
        )
        wood_rgb = np.asarray(Image.open(wdir / "basecolor.png").convert("RGB"), dtype=np.uint8)
        h_mm = (np.asarray(Image.open(wdir / "height16.png"), dtype=np.float32) / 65535.0) * 4.5
        # Decode physical fiber angle from exported anisotropy map [0..255] -> [-pi/2..pi/2]
        aniso_u = np.asarray(Image.open(wdir / "anisotropy.png").convert("L"), dtype=np.float32) / 255.0
        fiber_ang = (aniso_u - 0.5) * np.pi

    # Fungal heart-rot pocket spreading preferentially along moist porous earlywood near one end of the plank
    n = h_mm.shape[0]
    xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, n, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    rng = np.random.default_rng(606)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    k = np.sqrt(fx * fx + fy * fy)
    rot_n = np.fft.irfft2(
        np.exp(-((k / 0.045) ** 2)) * np.exp(1j * rng.uniform(0, 2 * np.pi, k.shape)), s=(n, n)
    ).astype(np.float32)
    rot_n = (rot_n - rot_n.min()) / max(float(rot_n.max() - rot_n.min()), 1e-5)
    decay = np.clip(np.exp(-((X - 0.72) ** 2 + (Y - 0.48) ** 2) / 0.085) * (0.45 + 0.85 * rot_n), 0.0, 0.90).astype(np.float32)

    frac_sound = solve_fracture_mechanics(h_mm, material_class="wood", fiber_angle_rad=fiber_ang, moisture=0.14, decay=0.0)
    frac_rot = solve_fracture_mechanics(h_mm, material_class="wood", fiber_angle_rad=fiber_ang, moisture=0.26, decay=decay)

    t_par = float(frac_rot["tensile_par_mpa"].mean().item())
    t_perp = float(frac_rot["tensile_perp_mpa"].mean().item())
    t_sound = float(frac_sound["tensile_par_mpa"].mean().item())
    assert t_par > 5.0 * t_perp, f"Expected strong orthotropy (par >> perp), got {t_par:.2f} vs {t_perp:.2f}"
    assert t_par < t_sound * 0.92, "Expected moisture + fungal rot to weaken tensile strength"

    # 2. Real GPU Climate-Solved Wet Forest Trail Topography + Chevron-Lug Bekker-Wong Tire Rutting!
    m = 256
    xm = np.linspace(-1.0, 1.0, m, dtype=np.float32)
    ym = np.linspace(-1.0, 1.0, m, dtype=np.float32)
    Xm, Ym = np.meshgrid(xm, ym)
    fym = np.fft.fftfreq(m)[:, None]
    fxm = np.fft.rfftfreq(m)[None, :]
    km = np.sqrt(fxm * fxm + fym * fym)
    rock_m = np.fft.irfft2(
        np.where(km > 0.012, 1.0 / np.maximum(km, 1e-4) ** 1.9, 0.0)
        * np.exp(-((km / 0.14) ** 2))
        * np.exp(1j * rng.uniform(0, 2 * np.pi, km.shape)),
        s=(m, m),
    ).astype(np.float32)
    rock_m = rock_m / max(float(rock_m.std()), 1e-5) * 0.35
    # Valley trail depression with wet mud swale in mid-basin
    H_soil = (1.6 * np.exp(-((Xm + 0.55) ** 2) / 0.25) - 1.2 * np.exp(-((Ym - 0.08) ** 2 + (Xm - 0.05) ** 2) / 0.22) + rock_m).astype(np.float32)
    clim = solve_climate_fields(H_soil, ClimateConfig(annual_precip_mm=1450.0, wind_speed_ms=4.0, years=20.0))
    moist = clim["soil_moisture"].cpu().numpy().astype(np.float32)

    track_cx = 0.04 + 0.16 * np.sin(Ym * np.pi * 1.15 + 0.3) + 0.05 * np.cos(Ym * np.pi * 2.4)
    w_left = np.exp(-((Xm - (track_cx - 0.26)) ** 2) / 0.0045)
    w_right = np.exp(-((Xm - (track_cx + 0.26)) ** 2) / 0.0045)
    wheel_mask = np.clip(w_left + w_right, 0.0, 1.0).astype(np.float32)

    ruts = simulate_tire_rut_wear(H_soil, moist, wheel_mask, passes=32, axle_load_kn=14.0, tread_lugs=True)
    rut_vol = float(ruts["rut_depth_m"].sum().item())
    berm_vol = float(ruts["berm_lift_m"].sum().item())
    berm_ratio = berm_vol / max(rut_vol, 1e-6)
    max_rut_cm = float(ruts["rut_depth_m"].max().item()) * 100.0
    assert abs(berm_ratio - 0.45) < 0.02, f"Expected ~45% berm conservation ratio, got {berm_ratio:.4f}"
    assert max_rut_cm > 3.0, f"Expected > 3 cm rut in wet swale, got {max_rut_cm:.2f} cm"

    # Compute NW hillshade of deformed muddy wheel-track soil so chevron tread lugs & mud berms are unmistakably visible!
    H_def = ruts["height_deformed_m"].cpu().numpy()
    dy_d, dx_d = np.gradient(H_def, 0.06, 0.06)
    nx_d, ny_d, nz_d = -dx_d, -dy_d, np.ones_like(H_def)
    inv_d = 1.0 / np.sqrt(nx_d * nx_d + ny_d * ny_d + nz_d * nz_d)
    sh_mud = np.clip((-0.58 * nx_d + 0.48 * ny_d + 0.66 * nz_d) * inv_d, 0.0, 1.0)
    # Wet mud darkens in saturated depressions & tracks
    mud_col = np.stack([0.42 - 0.22 * moist, 0.34 - 0.19 * moist, 0.24 - 0.14 * moist], axis=-1) * (0.35 + 0.85 * sh_mud[..., None])

    out_png = args.out_dir / "06_mechanics_fracture_and_ruts.png"
    save_contact_sheet(
        [
            ("3D Volumetric Scots Pine (Knots + Checks)", wood_rgb),
            (f"Hankinson Stress K_t (max {float(frac_rot['stress_kt'].max()):.2f}x)", colormap_viridis(frac_rot["stress_kt"].cpu().numpy())),
            ("Knot/Check/Rot Fracture Initiation", colormap_viridis(frac_rot["fracture_seed_prob"].cpu().numpy(), 0.0, 1.0)),
            ("GPU Hydraulic Trail Soil Moisture", colormap_viridis(moist, 0.0, 1.0)),
            (f"Deformed Mud Trail + Tread Lugs (rut {max_rut_cm:.1f} cm)", to_rgb_u8(mud_col)),
            (f"Delta-H: Rut (-) & Berm (+) ({berm_ratio*100:.0f}% vol)", colormap_viridis(ruts["delta_h_m"].cpu().numpy())),
        ],
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=f"Simulature 06 - Wood-Knot Hankinson Fracture (par={t_par:.1f} vs perp={t_perp:.2f} MPa) & Tread-Lug Ruts ({max_rut_cm:.1f} cm)",
    )
    print(
        f"[PASS] 06_mechanics_fracture_and_ruts | par={t_par:.1f}MPa perp={t_perp:.2f}MPa "
        f"max_rut={max_rut_cm:.1f}cm berm_ratio={berm_ratio:.2f} ({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
