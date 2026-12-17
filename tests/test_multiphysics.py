"""GPU & CPU Verification Suite for Simulature v0.3.0 Modular Multi-Physics Package."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import simulature
from simulature.matter import BarkRecipe, BARK_PRESETS, generate_bark_pbr, generate_bark_suite
from simulature.climate import (
    ClimateConfig,
    solve_climate_fields,
    apply_climate_weathering,
    apply_climate_weathering_to_pack,
)
from simulature.mechanics import solve_fracture_mechanics, simulate_tire_rut_wear
from simulature.inverse import fit_photo_to_physics
from simulature.sensing import synthesize_multimodal_fields, save_multimodal_pack
from simulature.flora import (
    SPECIES_CROWN_SPECS,
    compute_crown_lai,
    build_botanical_bough_prototypes,
)


class _DummyMeshCollector:
    def __init__(self):
        self.vert_count = 0
        self.tri_count = 0

    def add_chunk(self, P, N, U, I, C):
        self.vert_count += len(P)
        self.tri_count += len(I) // 3


def test_matter_five_species_and_mechanics():
    print("[1/7] Testing 5 native multi-species barks + macro_disp16 + fracture mechanics...")
    species = ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder", "california_fan_palm")
    with tempfile.TemporaryDirectory() as td:
        summary = generate_bark_suite(
            Path(td),
            species=species,
            res=512,
            seed=42,
            export_macro_disp=True,
            export_mechanics=True,
        )
        assert (Path(td) / "bark_suite_manifest.json").is_file()
        for sp in species:
            assert sp in BARK_PRESETS and sp in summary
            out = Path(td) / sp
            for fname in ("basecolor.png", "normalGL.png", "roughness.png", "height16.png", "ao.png", "macro_disp16.png", "mechanics.npz"):
                assert (out / fname).is_file(), f"Missing {fname} for {sp}"
            with np.load(out / "mechanics.npz") as mech:
                assert float(mech["tensile_par_mpa"].mean()) > float(mech["tensile_perp_mpa"].mean()) * 2.0
            print(f"      OK {sp:20s}: {summary[sp]['elapsed_sec']:.3f}s, relief={summary[sp]['height_mm_range']}")


def test_climate_solver():
    print("[2/7] Testing GPU coupled climate/wind/runoff/weathering solver...")
    t0 = time.perf_counter()
    y, x = np.meshgrid(np.linspace(-20, 20, 256), np.linspace(-20, 20, 256), indexing="ij")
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


def test_climate_coupled_surface_weathering():
    print("[3/7] Testing GPU climate-coupled surface weathering (coastal salt + moss + wet gloss)...")
    y, x = np.meshgrid(np.linspace(-20, 20, 128), np.linspace(-20, 20, 128), indexing="ij")
    H = (0.10 * y - 0.8 * np.exp(-((x) / 5.0) ** 2)).astype(np.float32)
    coastal = solve_climate_fields(H, ClimateConfig(wind_speed_ms=9.5, annual_precip_mm=650.0, coastal_salinity=0.95, years=50.0))
    wet_mountain = solve_climate_fields(H, ClimateConfig(wind_speed_ms=4.0, annual_precip_mm=1800.0, coastal_salinity=0.0, years=60.0))

    base_alb = np.full((256, 256, 3), [0.38, 0.31, 0.24], dtype=np.float32)
    base_rgh = np.full((256, 256), 0.84, dtype=np.float32)
    base_ao = np.ones((256, 256), dtype=np.float32)

    w_coast = apply_climate_weathering(base_alb, base_rgh, base_ao, coastal)
    w_mtn = apply_climate_weathering(base_alb, base_rgh, base_ao, wet_mountain)
    assert float(w_coast["salt_mask"].mean()) > 0.12
    assert float(w_mtn["wet_mask"].mean()) > 0.25
    assert float(w_mtn["roughness"].mean()) < float(base_rgh.mean())
    with tempfile.TemporaryDirectory() as td:
        pack = Path(td) / "bark_in"
        out_w = Path(td) / "bark_weathered"
        generate_bark_pbr(BarkRecipe(species="california_fan_palm", res=256, seed=7), pack)
        stats = apply_climate_weathering_to_pack(pack, out_w, coastal, strength=1.0)
        for fname in ("basecolor.png", "normalGL.png", "roughness.png", "height16.png", "ao.png"):
            assert (out_w / fname).is_file()
        print(f"      OK weathering pack: salt={stats['mean_salt']:.3f}, wet={stats['mean_wet']:.3f}, rgh {stats['mean_roughness_before']:.3f}->{stats['mean_roughness_after']:.3f}")


def test_mechanics_solver():
    print("[4/7] Testing anisotropic fracture toughness, decay & tire rut mechanics...")
    y, x = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256), indexing="ij")
    h_mm = (8.0 * np.sin(x * 16.0 * np.pi) ** 2 + 2.0 * np.cos(y * 6.0 * np.pi)).astype(np.float32)
    decay = np.clip(x * 0.85, 0.0, 1.0).astype(np.float32)
    mech = solve_fracture_mechanics(h_mm, material_class="wood", moisture=0.22, decay=decay)
    sound_s = float(mech["tensile_par_mpa"][:, :50].mean())
    rot_s = float(mech["tensile_par_mpa"][:, 200:].mean())
    assert sound_s > rot_s * 1.8, (sound_s, rot_s)

    H_soil = np.zeros((128, 128), dtype=np.float32)
    moist = np.full((128, 128), 0.72, dtype=np.float32)
    track = ((np.abs(np.linspace(-1, 1, 128)[None, :] - 0.0) < 0.12)).astype(np.float32) * np.ones((128, 1), dtype=np.float32)
    rut = simulate_tire_rut_wear(H_soil, moist, track, passes=30, axle_load_kn=14.0)
    assert float(rut["rut_depth_m"].max()) > 0.02
    assert float(rut["berm_lift_m"].max()) > 0.002
    print(f"      OK mechanics: sound={sound_s:.1f} MPa vs rot={rot_s:.1f} MPa | max_rut={float(rut['rut_depth_m'].max())*100:.1f} cm")


def test_inverse_photo_to_physics():
    print("[5/7] Testing Differentiable PyTorch CUDA Photo-to-Physics inverse solver...")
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
    print("[6/7] Testing Multi-Modal Sensing synthesizer (friction, acoustics, LiDAR, LWIR)...")
    rgb = np.full((128, 128, 3), [0.32, 0.24, 0.16], dtype=np.float32)
    rgh = np.full((128, 128), 0.78, dtype=np.float32)
    dry = synthesize_multimodal_fields(rgb, rgh, "soil", moisture=0.05)
    wet = synthesize_multimodal_fields(rgb, rgh, "soil", moisture=0.90)
    assert float(wet["mu_static"].mean()) < float(dry["mu_static"].mean()) * 0.75
    assert float(wet["lidar_intensity_905nm"].mean()) < float(dry["lidar_intensity_905nm"].mean()) * 0.80
    with tempfile.TemporaryDirectory() as td:
        p = save_multimodal_pack(wet, "soil", Path(td))
        assert p.is_file() and (Path(td) / "soil_multimodal.json").is_file()
    print(
        f"      OK sensing: soil mu_static dry={float(dry['mu_static'].mean()):.3f} -> wet={float(wet['mu_static'].mean()):.3f}, "
        f"LiDAR905 dry={float(dry['lidar_intensity_905nm'].mean()):.3f} -> wet={float(wet['lidar_intensity_905nm'].mean()):.3f}"
    )


def test_flora_crown_density():
    print("[7/7] Testing Flora Crown Density (v16 Ponderosa shoot calibration + LAI)...")
    assert set(SPECIES_CROWN_SPECS.keys()) >= {"ponderosa_pine", "incense_cedar", "black_oak", "white_alder", "california_fan_palm"}
    lai_info = compute_crown_lai("ponderosa_pine", bough_count=165, crown_radius_m=4.8)
    assert 1.5 < lai_info["lai"] < 8.0 and 0.01 < lai_info["beer_lambert_transmittance"] < 0.6

    def sim_to_yup(pts):
        return np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=-1).astype(np.float32)

    def smooth_nrm(P, I):
        N = np.zeros_like(P, dtype=np.float32)
        N[:, 1] = 1.0
        return N

    p_std = [_DummyMeshCollector() for _ in range(6)]
    p_v16 = [_DummyMeshCollector() for _ in range(6)]
    c_std = [_DummyMeshCollector() for _ in range(3)]
    o_std = [_DummyMeshCollector() for _ in range(3)]
    a_std = [_DummyMeshCollector() for _ in range(3)]
    build_botanical_bough_prototypes(p_std, c_std, o_std, a_std, sim_to_yup, smooth_nrm, crown_density=1.0)
    build_botanical_bough_prototypes(
        p_v16, [_DummyMeshCollector() for _ in range(3)], [_DummyMeshCollector() for _ in range(3)], [_DummyMeshCollector() for _ in range(3)],
        sim_to_yup, smooth_nrm, crown_density=SPECIES_CROWN_SPECS["ponderosa_pine"].foliage_density_scale,
    )
    tris_std = sum(m.tri_count for m in p_std)
    tris_v16 = sum(m.tri_count for m in p_v16)
    assert tris_v16 > tris_std * 1.25, (tris_std, tris_v16)
    print(f"      OK crown density: Ponderosa boughs std={tris_std} tris -> v16_dense={tris_v16} tris | LAI={lai_info['lai']:.2f} (T={lai_info['beer_lambert_transmittance']:.3f})")


if __name__ == "__main__":
    print(f"Simulature v{simulature.__version__} on {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    test_matter_five_species_and_mechanics()
    test_climate_solver()
    test_climate_coupled_surface_weathering()
    test_mechanics_solver()
    test_inverse_photo_to_physics()
    test_multimodal_sensing()
    test_flora_crown_density()
    print("ALL 7 MULTI-PHYSICS VERIFICATION SUITES PASSED!")
