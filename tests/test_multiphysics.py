"""GPU & CPU Verification Suite for Simulature's Modular Multi-Physics Package."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import simulature
from simulature.matter import BarkRecipe, BARK_PRESETS, generate_bark_pbr
from simulature.climate import ClimateConfig, solve_climate_fields
from simulature.mechanics import solve_fracture_mechanics, simulate_tire_rut_wear
from simulature.inverse import fit_photo_to_physics
from simulature.sensing import synthesize_multimodal_fields, save_multimodal_pack


def test_matter_new_species():
    print("[1/5] Testing native multi-species bark physics (incense_cedar + white_alder)...")
    with tempfile.TemporaryDirectory() as td:
        for sp in ("incense_cedar", "white_alder"):
            assert sp in BARK_PRESETS
            out = Path(td) / sp
            info = generate_bark_pbr(BarkRecipe(species=sp, res=512, seed=42), out)
            for fname in ("basecolor.png", "normalGL.png", "roughness.png", "height16.png", "ao.png"):
                assert (out / fname).is_file(), f"Missing {fname} for {sp}"
            print(f"      OK {sp}: {info['elapsed_sec']:.3f}s, relief={info['height_mm_range']}")


def test_climate_solver():
    print("[2/5] Testing GPU coupled climate/wind/runoff/weathering solver...")
    t0 = time.perf_counter()
    y, x = np.meshgrid(np.linspace(-20, 20, 256), np.linspace(-20, 20, 256), indexing="ij")
    # Valley with central creek depression + uphill ridge
    H = (0.14 * y + 2.4 * np.exp(-((x - 4.0) / 8.0) ** 2) - 1.2 * np.exp(-((x + 3.0) / 3.5) ** 2)).astype(np.float32)
    canopy = (0.8 * np.exp(-((x - 5.0) ** 2 + (y - 3.0) ** 2) / 50.0)).astype(np.float32)
    fields = solve_climate_fields(
        H,
        ClimateConfig(wind_speed_ms=8.0, annual_precip_mm=1100.0, coastal_salinity=0.65, years=40.0),
        canopy_cover=canopy,
    )
    assert set(fields.keys()) >= {
        "wind_x", "wind_y", "gust_exposure", "runoff_flux", "standing_water",
        "soil_moisture", "moss_colonization", "salt_corrosion", "sun_bleaching", "erosion_delta_m",
    }
    assert float(fields["standing_water"].max()) > 0.05
    assert float(fields["salt_corrosion"].max()) > 0.20
    assert float(fields["erosion_delta_m"].min()) < 0.0
    print(
        f"      OK climate (256x256 in {time.perf_counter()-t0:.3f}s): "
        f"max_water={float(fields['standing_water'].max()):.3f}, "
        f"max_moss={float(fields['moss_colonization'].max()):.3f}, "
        f"max_salt={float(fields['salt_corrosion'].max()):.3f}"
    )


def test_mechanics_solver():
    print("[3/5] Testing anisotropic fracture toughness, decay & tire rut mechanics...")
    y, x = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256), indexing="ij")
    h_mm = (8.0 * np.sin(x * 16.0 * np.pi) ** 2 + 2.0 * np.cos(y * 6.0 * np.pi)).astype(np.float32)
    decay = np.clip(x * 0.85, 0.0, 1.0).astype(np.float32)
    mech = solve_fracture_mechanics(h_mm, material_class="wood", moisture=0.22, decay=decay)
    # Decayed right side (x > 0.7) must be significantly weaker than sound left side (x < 0.2)
    sound_s = float(mech["tensile_par_mpa"][:, :50].mean())
    rot_s = float(mech["tensile_par_mpa"][:, 200:].mean())
    assert sound_s > rot_s * 1.8, (sound_s, rot_s)

    # Mass-conserving tire rut test
    H_soil = np.zeros((128, 128), dtype=np.float32)
    moist = np.full((128, 128), 0.72, dtype=np.float32)
    track = ((np.abs(np.linspace(-1, 1, 128)[None, :] - 0.0) < 0.12)).astype(np.float32) * np.ones((128, 1), dtype=np.float32)
    rut = simulate_tire_rut_wear(H_soil, moist, track, passes=30, axle_load_kn=14.0)
    assert float(rut["rut_depth_m"].max()) > 0.02
    assert float(rut["berm_lift_m"].max()) > 0.002
    print(f"      OK mechanics: sound={sound_s:.1f} MPa vs rot={rot_s:.1f} MPa | max_rut={float(rut['rut_depth_m'].max())*100:.1f} cm")


def test_inverse_photo_to_physics():
    print("[4/5] Testing Differentiable PyTorch CUDA Photo-to-Physics inverse solver...")
    repo_root = Path(__file__).resolve().parents[1]
    ref = repo_root / "out" / "simulature_v10_micro" / "bark_gate3" / "bark_albedo.png"
    if not ref.is_file():
        ref = repo_root / "qa" / "bark_trunk_cycles.png"
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "fitted_bark"
        res = fit_photo_to_physics(ref, out_dir, fit_res=192, export_res=512, steps=120, wetness=0.25)
        assert res.loss_final < res.loss_initial * 0.45, f"Did not converge: {res.loss_initial} -> {res.loss_final}"
        assert (out_dir / "basecolor.png").is_file()
        assert (out_dir / "inverse_recipe.json").is_file()
        print(
            f"      OK inverse fit ({res.elapsed_s:.2f}s): loss {res.loss_initial:.5f} -> {res.loss_final:.5f} "
            f"(reduction {(1.0 - res.loss_final/res.loss_initial)*100:.1f}%, relief={res.relief_mm:.1f}mm)"
        )


def test_multimodal_sensing():
    print("[5/5] Testing Multi-Modal Sensing synthesizer (friction, acoustics, LiDAR, LWIR)...")
    rgb = np.full((128, 128, 3), [0.32, 0.24, 0.16], dtype=np.float32)
    rgh = np.full((128, 128), 0.78, dtype=np.float32)
    dry = synthesize_multimodal_fields(rgb, rgh, "soil", moisture=0.05)
    wet = synthesize_multimodal_fields(rgb, rgh, "soil", moisture=0.90)
    # Wet soil must be slipperier (lower friction) and absorb more 905nm LiDAR!
    assert float(wet["mu_static"].mean()) < float(dry["mu_static"].mean()) * 0.75
    assert float(wet["lidar_intensity_905nm"].mean()) < float(dry["lidar_intensity_905nm"].mean()) * 0.80
    with tempfile.TemporaryDirectory() as td:
        p = save_multimodal_pack(wet, "soil", Path(td))
        assert p.is_file() and (Path(td) / "soil_multimodal.json").is_file()
    print(
        f"      OK sensing: soil mu_static dry={float(dry['mu_static'].mean()):.3f} -> wet={float(wet['mu_static'].mean()):.3f}, "
        f"LiDAR905 dry={float(dry['lidar_intensity_905nm'].mean()):.3f} -> wet={float(wet['lidar_intensity_905nm'].mean()):.3f}"
    )


if __name__ == "__main__":
    print(f"Simulature v{simulature.__version__} on {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    test_matter_new_species()
    test_climate_solver()
    test_mechanics_solver()
    test_inverse_photo_to_physics()
    test_multimodal_sensing()
    print("ALL 5 MULTI-PHYSICS VERIFICATION SUITES PASSED!")
