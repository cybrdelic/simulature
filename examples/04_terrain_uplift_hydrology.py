"""Example 04 — Terrain Geomorphology, Creek Hydrology & Biomechanical Root Uplift.

Builds a UnifiedRootUpliftTerrain heightfield with 18 star-fluted tree root mounds,
verifies C1 bilinear sampling continuity and creek-thalweg suppression, exports an
SV18 binary heightfield into a temp directory, and writes a 4-panel terrain contact sheet.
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
    args = parse_example_args("Simulature Example 04: Terrain Uplift & Hydrology")
    t0 = time.perf_counter()

    rng = np.random.default_rng(42)
    mounds = []
    for _ in range(28):
        tx = float(rng.uniform(-44.0, 44.0))
        ty = float(rng.uniform(-34.0, 48.0))
        mh = float(rng.uniform(0.18, 0.44))
        mr = float(rng.uniform(1.8, 3.6))
        ln = float(rng.integers(4, 8))
        lph = float(rng.uniform(0.0, 2.0 * np.pi))
        mounds.append([tx, ty, mh, mr, ln, lph])
    mounds_arr = np.asarray(mounds, dtype=np.float32)

    terrain = UnifiedRootUpliftTerrain(
        mounds_arr, x0=-55.0, x1=55.0, y0=-45.0, y1=55.0, nx=256, ny=256
    )

    # Quantitative verification: creek carving, mound uplift, and SV18 binary export
    z_min, z_max = float(terrain.grid_z.min()), float(terrain.grid_z.max())
    up_max = float(terrain.grid_uplift.max())
    assert z_max - z_min > 1.5, f"Expected valley relief > 1.5 m, got {z_max - z_min:.3f}"
    assert 0.15 < up_max <= 0.461, f"Unexpected max root uplift: {up_max:.4f}"

    # Verify scalar vs vectorized sampling agreement
    qx = np.array([-20.5, 0.0, 14.3, 28.7], dtype=np.float32)
    qy = np.array([-15.0, 8.2, 22.4, -5.1], dtype=np.float32)
    z_vec = terrain.sample_vec(qx, qy)
    z_sca = np.array([terrain.sample(float(x), float(y)) for x, y in zip(qx, qy)], dtype=np.float32)
    max_diff = float(np.max(np.abs(z_vec - z_sca)))
    assert max_diff < 1e-4, f"Scalar/vector sample mismatch: {max_diff}"

    # Verify creek thalweg suppresses root heave
    cy_mid = float(creek_center_y_vec(np.array([0.0]))[0])
    creek_uplift = terrain.sample_uplift(0.0, cy_mid)
    assert creek_uplift < 1e-4, f"Expected zero uplift inside creek bed, got {creek_uplift}"

    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "terrain_height.bin"
        terrain.export_engine_binary(bin_path)
        expected_bytes = 28 + 256 * 256 * 4
        assert bin_path.stat().st_size == expected_bytes

    # Build 4-panel visual sheet: Elevation, Hillshade, Root Uplift, Creek+Trail Hydrology Mask
    Z = terrain.grid_z[::-1]
    U = terrain.grid_uplift[::-1]
    dz_dy, dz_dx = np.gradient(Z, 100.0 / 255.0, 110.0 / 255.0)
    # Lambertian hillshade from NW sun
    nx_s, ny_s, nz_s = -dz_dx, -dz_dy, np.ones_like(Z)
    inv_n = 1.0 / np.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s)
    lx, ly, lz = -0.55, 0.45, 0.70
    shade = np.clip((nx_s * lx + ny_s * ly + nz_s * lz) * inv_n, 0.0, 1.0)

    xs = np.linspace(terrain.x0, terrain.x1, terrain.nx, dtype=np.float32)
    ys = np.linspace(terrain.y0, terrain.y1, terrain.ny, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    in_creek = (np.abs(YY - creek_center_y_vec(XX)) <= creek_half_width_vec(XX))[::-1]
    in_trail = ((np.abs(XX - trail_center_x_vec(YY)) <= 1.4) & (YY >= -40.0) & (YY <= 50.0))[::-1]
    hydro_rgb = to_rgb_u8(shade * 0.72 + 0.15)
    hydro_rgb[in_creek] = np.array([38, 138, 224], dtype=np.uint8)
    hydro_rgb[in_trail] = np.array([214, 168, 104], dtype=np.uint8)

    out_png = args.out_dir / "04_terrain_uplift_hydrology.png"
    save_contact_sheet(
        [
            (f"Valley Elevation ({z_min:.2f}..{z_max:.2f} m)", colormap_viridis(Z)),
            ("NW Sun Hillshade (Creek + Cascade)", to_rgb_u8(shade)),
            (f"Star-Fluted Root Uplift (max {up_max:.2f} m)", colormap_viridis(U, 0.0, 0.46)),
            ("Hydrology: Stream (blue) & Trail (tan)", hydro_rgb),
        ],
        out_png,
        cols=2,
        tile_size=(384, 384),
        banner=f"Simulature 04 — UnifiedRootUpliftTerrain (256x256, 28 mounds, diff={max_diff:.1e} m)",
    )
    print(
        f"[PASS] 04_terrain_uplift_hydrology | relief={z_max - z_min:.2f}m "
        f"max_uplift={up_max:.3f}m diff={max_diff:.1e} ({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
