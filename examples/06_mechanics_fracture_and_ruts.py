"""Example 06 — Orthotropic Fracture Toughness, Fungal Rot & Mass-Conserving Tire Ruts.

Computes orthotropic wood/bark fracture mechanics (parallel vs perpendicular tensile
strength, notch stress concentration K_t, and fungal decay weakening) alongside
Bekker-Wong plastic tire-rut compaction + lateral berm displacement on wet trail soil.
"""
from __future__ import annotations

import time

import numpy as np

from _common import colormap_viridis, maybe_open_image, parse_example_args, save_contact_sheet
from simulature.mechanics.fracture_wear import simulate_tire_rut_wear, solve_fracture_mechanics


def main() -> int:
    args = parse_example_args("Simulature Example 06: Anisotropic Fracture & Tire Rut Wear")
    t0 = time.perf_counter()

    n = 256
    xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, n, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Synthetic fluted timber surface with a central diagonal check/fissure notch + fungal rot pocket
    fissure = -6.5 * np.exp(-(((X - 0.5) * 0.8 + (Y - 0.5) * 0.6) ** 2) / 0.0014)
    grain = 1.4 * np.sin(X * 28.0 * np.pi) + 0.6 * np.cos(Y * 10.0 * np.pi)
    h_mm = (10.0 + grain + fissure).astype(np.float32)
    decay = np.exp(-((X - 0.68) ** 2 + (Y - 0.34) ** 2) / 0.045).astype(np.float32) * 0.85

    frac_sound = solve_fracture_mechanics(h_mm, material_class="wood", moisture=0.14, decay=0.0)
    frac_rot = solve_fracture_mechanics(h_mm, material_class="wood", moisture=0.28, decay=decay)

    t_par = float(frac_rot["tensile_par_mpa"].mean().item())
    t_perp = float(frac_rot["tensile_perp_mpa"].mean().item())
    t_sound = float(frac_sound["tensile_par_mpa"].mean().item())
    assert t_par > 10.0 * t_perp, f"Expected strong orthotropy (par >> perp), got {t_par:.2f} vs {t_perp:.2f}"
    assert t_par < t_sound * 0.90, "Expected moisture + fungal rot to weaken tensile strength"

    # Off-road dual wheel tracks across a wet bog pocket
    H_soil = (0.15 * np.sin(X * 6.0) * np.cos(Y * 5.0)).astype(np.float32)
    moist = np.clip(0.25 + 0.72 * np.exp(-((Y - 0.52) ** 2) / 0.06), 0.0, 1.0).astype(np.float32)
    track_cx = 0.5 + 0.09 * np.sin(Y * np.pi * 2.0)
    w_left = np.exp(-((X - (track_cx - 0.14)) ** 2) / 0.0012)
    w_right = np.exp(-((X - (track_cx + 0.14)) ** 2) / 0.0012)
    wheel_mask = np.clip(w_left + w_right, 0.0, 1.0).astype(np.float32)

    ruts = simulate_tire_rut_wear(H_soil, moist, wheel_mask, passes=30, axle_load_kn=14.0)
    rut_vol = float(ruts["rut_depth_m"].sum().item())
    berm_vol = float(ruts["berm_lift_m"].sum().item())
    berm_ratio = berm_vol / max(rut_vol, 1e-6)
    max_rut_cm = float(ruts["rut_depth_m"].max().item()) * 100.0
    assert abs(berm_ratio - 0.45) < 0.02, f"Expected ~45% berm conservation ratio, got {berm_ratio:.4f}"
    assert max_rut_cm > 3.0, f"Expected > 3 cm rut in wet bog, got {max_rut_cm:.2f} cm"

    out_png = args.out_dir / "06_mechanics_fracture_and_ruts.png"
    save_contact_sheet(
        [
            ("Timber Relief + Notch (mm)", colormap_viridis(h_mm)),
            (f"Notch Stress K_t (max {float(frac_rot['stress_kt'].max()):.2f}x)", colormap_viridis(frac_rot["stress_kt"].cpu().numpy())),
            ("Fracture Initiation Probability", colormap_viridis(frac_rot["fracture_seed_prob"].cpu().numpy(), 0.0, 1.0)),
            ("Trail Soil Moisture Map", colormap_viridis(moist, 0.0, 1.0)),
            (f"Tire Rut Depth (max {max_rut_cm:.1f} cm)", colormap_viridis(ruts["rut_depth_m"].cpu().numpy())),
            (f"Delta-H: Rut (-) & Berm (+) ({berm_ratio*100:.0f}% vol)", colormap_viridis(ruts["delta_h_m"].cpu().numpy())),
        ],
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=f"Simulature 06 — Fracture (par={t_par:.1f} vs perp={t_perp:.2f} MPa) & Tire Ruts ({max_rut_cm:.1f} cm)",
    )
    print(
        f"[PASS] 06_mechanics_fracture_and_ruts | par={t_par:.1f}MPa perp={t_perp:.2f}MPa "
        f"max_rut={max_rut_cm:.1f}cm berm_ratio={berm_ratio:.2f} ({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
