"""Example 08 — Multi-Modal Robotics & Sensor Ground-Truth Fields.

Generates a live seamless bark/soil PBR surface, imposes a spatially varying moisture
puddle gradient, and synthesizes coupled static/kinetic friction, Young's modulus,
broadband acoustic absorption, impact centroid Hz, 905 nm LiDAR return intensity, and
LWIR thermal emissivity on GPU.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from _common import colormap_viridis, maybe_open_image, parse_example_args, save_contact_sheet, to_rgb_u8
from simulature.matter.architectural import gen_asphalt_weathered
from simulature.sensing.multimodal import synthesize_multimodal_fields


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

    # Diagonal wet puddle across the road surface (dry upper-left -> saturated lower-right)
    ny, nx = rgh.shape
    xs = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    moisture = np.clip(0.95 * np.exp(-((X - 0.68) ** 2 + (Y - 0.62) ** 2) / 0.14), 0.0, 1.0).astype(np.float32)

    fields = synthesize_multimodal_fields(alb_lin, rgh, material_class="asphalt", moisture=moisture)
    mu_s = fields["mu_static"].cpu().numpy()
    lidar = fields["lidar_intensity_905nm"].cpu().numpy()
    lwir = fields["lwir_emissivity"].cpu().numpy()
    hz = fields["impact_centroid_hz"].cpu().numpy()
    abs_ac = fields["acoustic_absorption"].cpu().numpy()

    # Physical invariants: wet puddle drops static friction & 905 nm LiDAR return, raises LWIR emissivity
    dry_mask = moisture < 0.05
    wet_mask = moisture > 0.75
    assert mu_s[wet_mask].mean() < mu_s[dry_mask].mean() * 0.75
    assert lidar[wet_mask].mean() < lidar[dry_mask].mean() * 0.75
    assert lwir[wet_mask].mean() > lwir[dry_mask].mean() + 0.02

    out_png = args.out_dir / "08_sensing_multimodal.png"
    save_contact_sheet(
        [
            ("Aged Asphalt Albedo + Wet Zone", to_rgb_u8(alb_srgb * (1.0 - 0.35 * moisture[..., None]))),
            (f"Static Friction mu_s ({mu_s.min():.2f}..{mu_s.max():.2f})", colormap_viridis(mu_s)),
            (f"905 nm LiDAR Return ({lidar.min():.2f}..{lidar.max():.2f})", colormap_viridis(lidar)),
            (f"LWIR Emissivity ({lwir.min():.3f}..{lwir.max():.3f})", colormap_viridis(lwir)),
            (f"Impact Centroid ({hz.min():.0f}..{hz.max():.0f} Hz)", colormap_viridis(hz)),
            (f"Acoustic Absorption ({abs_ac.min():.2f}..{abs_ac.max():.2f})", colormap_viridis(abs_ac)),
        ],
        out_png,
        cols=3,
        tile_size=(340, 340),
        banner=(
            f"Simulature 08 — Multi-Modal Sensor Fields (dry mu={mu_s[dry_mask].mean():.2f} "
            f"vs wet mu={mu_s[wet_mask].mean():.2f})"
        ),
    )
    print(
        f"[PASS] 08_sensing_multimodal | mu_s dry={mu_s[dry_mask].mean():.3f} wet={mu_s[wet_mask].mean():.3f} "
        f"lidar_drop={(1.0 - lidar[wet_mask].mean()/lidar[dry_mask].mean())*100:.1f}% "
        f"({time.perf_counter() - t0:.2f}s) -> {out_png}"
    )
    maybe_open_image(out_png, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
