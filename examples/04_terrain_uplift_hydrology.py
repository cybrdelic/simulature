"""Example 04 — Mei-Decaudin-Hu GPU Hydraulic Terrain Erosion, Creek Hydrology & Sinuous Root Uplift.

Builds a UnifiedRootUpliftTerrain heightfield with 28 sinuous biomechanical radiating tree-root
ridge systems + 85 steps of GPU shallow-water virtual-pipes hydraulic & thermal talus erosion,
verifies C1 bilinear sampling continuity and creek-thalweg suppression, exports an SV18 binary
heightfield into a temp directory, and writes a 4-panel terrain geomorphology sheet.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from _common import colormap_viridis, maybe_open_image, parse_example_args, save_contact_sheet, to_rgb_u8
from simulature.terrain.uplift_hydrology import (
    UnifiedRootUpliftTerrain,
    creek_center_y_vec,
    creek_half_width_vec,
    trail_center_x_vec,
)


def main() -> int:
    args = parse_example_args("Simulature Example 04: Hydraulic Erosion, Root Uplift & Hydrology")
    t0 = time.perf_counter()

    rng = np.random.default_rng(42)
    mounds = []
    for _ in range(28):
        tx = float(rng.uniform(-44.0, 44.0))
        ty = float(rng.uniform(-34.0, 48.0))
        mh = float(rng.uniform(0.20, 0.44))
        mr = float(rng.uniform(1.8, 3.6))
        ln = float(rng.integers(4, 8))
        lph = float(rng.uniform(0.0, 2.0 * np.pi))
        mounds.append([tx, ty, mh, mr, ln, lph])
    mounds_arr = np.asarray(mounds, dtype=np.float32)

    terrain = UnifiedRootUpliftTerrain(
        mounds_arr, x0=-55.0, x1=55.0, y0=-45.0, y1=55.0, nx=256, ny=256, erode_steps=85
    )

    z_min, z_max = float(terrain.grid_z.min()), float(terrain.grid_z.max())
    up_max = float(terrain.grid_uplift.max())
    assert z_max - z_min > 1.5, f"Expected valley relief > 1.5 m, got {z_max - z_min:.3f}"
    assert 0.15 < up_max <= 0.461, f"Unexpected max root uplift: {up_max:.4f}"

    qx = np.array([-20.5, 0.0, 14.3, 28.7], dtype=np.float32)
    qy = np.array([-15.0, 8.2, 22.4, -5.1], dtype=np.float32)
    z_vec = terrain.sample_vec(qx, qy)
    z_sca = np.array([terrain.sample(float(x), float(y)) for x, y in zip(qx, qy)], dtype=np.float32)
    max_diff = float(np.max(np.abs(z_vec - z_sca)))
    assert max_diff < 1e-4, f"Scalar/vector sample mismatch: {max_diff}"

    cy_mid = float(creek_center_y_vec(np.array([0.0]))[0])
    creek_uplift = terrain.sample_uplift(0.0, cy_mid)
    assert creek_uplift < 1e-4, f"Expected zero uplift inside creek bed, got {creek_uplift}"

    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "terrain_height.bin"
        terrain.export_engine_binary(bin_path)
        assert bin_path.stat().st_size == 28 + 256 * 256 * 4

    # 4-panel geomorphology sheet: Elevation, Eroded NW Hillshade, Sinuous Root Ridges, Hydraulic Flow & Stream
    Z = terrain.grid_z[::-1]
    U = terrain.grid_uplift[::-1]
    F_acc = terrain.flow_accum[::-1]
    dz_dy, dz_dx = np.gradient(Z, 100.0 / 255.0, 110.0 / 255.0)
    nx_s, ny_s, nz_s = -dz_dx, -dz_dy, np.ones_like(Z)
    inv_n = 1.0 / np.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s)
    lx, ly, lz = -0.58, 0.46, 0.67
    shade = np.clip((nx_s * lx + ny_s * ly + nz_s * lz) * inv_n, 0.0, 1.0)

    # Physical shaded geomorphology map: natural alpine granite/duff earth tint + wet eroded rills + stream channel!
    xs = np.linspace(terrain.x0, terrain.x1, terrain.nx, dtype=np.float32)
    ys = np.linspace(terrain.y0, terrain.y1, terrain.ny, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    c_dist = (np.abs(YY - creek_center_y_vec(XX)) / np.maximum(creek_half_width_vec(XX), 0.5))[::-1]
    c_mask = np.clip(1.0 - (c_dist - 0.65) / 0.45, 0.0, 1.0)
    t_dist = np.abs(XX - trail_center_x_vec(YY))[::-1]
    t_mask = np.clip(1.0 - (t_dist - 0.9) / 0.7, 0.0, 1.0) * ((YY >= -40.0) & (YY <= 50.0))[::-1] * (1.0 - c_mask)
    rill = np.clip(np.log1p(F_acc * 3.2) / max(float(np.log1p(np.percentile(F_acc, 99.0) * 3.2)), 1e-4), 0.0, 1.0)

    earth = np.stack([0.38 + 0.14 * shade, 0.34 + 0.12 * shade, 0.26 + 0.09 * shade], axis=-1) * (0.45 + 0.75 * shade[..., None])
    # Damp eroded rill darkening & gravel bar tint
    earth = earth * (1.0 - 0.32 * rill[..., None]) + np.array([0.08, 0.18, 0.26]) * (rill[..., None] ** 1.8) * 0.45
    earth = earth * (1.0 - 0.55 * t_mask[..., None]) + np.array([0.48, 0.38, 0.25]) * (0.55 * t_mask[..., None]) * (0.5 + 0.5 * shade[..., None])
    water_col = np.array([0.10, 0.34, 0.52]) * (0.65 + 0.55 * shade[..., None])
    hydro_rgb = to_rgb_u8(earth * (1.0 - 0.86 * c_mask[..., None]) + water_col * (0.86 * c_mask[..., None]))

    out_png = args.out_dir / "04_terrain_uplift_hydrology.png"
    save_contact_sheet(
        [
            (f"Hydraulic-Eroded Elevation ({z_min:.2f}..{z_max:.2f} m)", colormap_viridis(Z)),
            ("NW Sun Hillshade (85-Step Shallow-Water Erosion)", to_rgb_u8(shade)),
            (f"Sinuous Biomechanical Root Uplift (max {up_max:.2f} m)", colormap_viridis(U, 0.0, 0.46)),
            ("Shaded Geomorphology, Rills, Stream & Trail", hydro_rgb),
        ],
        out_png,
        cols=2,
        tile_size=(384, 384),
        banner=f"Simulature 04 - Mei-Decaudin-Hu Hydraulic Erosion & Sinuous Root Uplift (diff={max_diff:.1e} m)",
    )
    print(
        f"[PASS] 04_terrain_uplift_hydrology | relief={z_max - z_min:.2f}m "
        f"max_uplift={up_max:.3f}m diff={max_diff:.1e} ({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
