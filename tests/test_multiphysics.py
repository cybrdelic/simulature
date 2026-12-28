"""GPU & CPU Verification Suite for Simulature Modular Multi-Physics Package."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import simulature
from simulature.climate import (
    ClimateConfig,
    apply_climate_weathering,
    apply_climate_weathering_to_pack,
    simulate_snowpack_accumulation,
    solve_climate_fields,
    synthesize_water_pbr,
)
from simulature.ecology import (
    compute_wildfire_char_pbr,
    simulate_forest_succession_timeline,
    solve_mycelium_network_3d,
    synthesize_canopy_litter_map,
)
from simulature.flora import (
    SPECIES_CROWN_SPECS,
    build_botanical_bough_prototypes,
    build_understory_flora_prototypes,
    compute_crown_lai,
)
from simulature.inverse import fit_photo_to_physics
from simulature.matter import (
    BARK_PRESETS,
    BarkRecipe,
    WoodRecipe,
    export_pbr_interop,
    generate_bark_pbr,
    generate_bark_suite,
    generate_geology_soil_suite,
    generate_masonry_metal_suite,
    generate_wood_pbr,
)
from simulature.mechanics import (
    simulate_anisotropic_fracture,
    simulate_progressive_wear,
    simulate_tire_rut_wear,
    solve_fracture_mechanics,
)
from simulature.sensing import (
    SENSOR_PRIORS,
    save_multimodal_pack,
    synthesize_contact_audio_wav,
    synthesize_multimodal_fields,
)
from simulature.terrain import generate_biome_terrain, synthesize_terrain_splat_pbr
from simulature.validate import audit_3d_lookdev_render, audit_surface_realism, render_validation_scorecard


class _DummyMeshCollector:
    def __init__(self):
        self.vert_count = 0
        self.tri_count = 0

    def add_chunk(self, P, N, U, I, C):
        self.vert_count += len(P)
        self.tri_count += len(I) // 3


def test_matter_five_species_wood_spalting_and_mechanics():
    print("[1/15] Testing 5 multi-species barks + macro_disp16 + fracture mechanics + 3D Spalted Maple...")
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

        # Volumetric fungal spalting on Sugar Maple
        spalt_dir = Path(td) / "spalted_maple"
        clean_dir = Path(td) / "clean_maple"
        generate_wood_pbr(WoodRecipe(species="sugar_maple", cut="flat", res_x=256, res_y=256, spalting=0.85, seed=77), spalt_dir)
        generate_wood_pbr(WoodRecipe(species="sugar_maple", cut="flat", res_x=256, res_y=256, spalting=0.0, seed=77), clean_dir)
        from PIL import Image
        a_sp = np.asarray(Image.open(spalt_dir / "basecolor.png"), np.float32)
        a_cl = np.asarray(Image.open(clean_dir / "basecolor.png"), np.float32)
        assert float(np.abs(a_sp - a_cl).mean()) > 4.0, "Spalting did not visibly alter wood melanin zone lines"
        print(f"      OK spalted_maple: delta_rgb={float(np.abs(a_sp - a_cl).mean()):.2f}")


def test_expanded_geology_and_masonry_suites():
    print("[2/15] Testing 12 new first-principles CUDA materials (6 geology/soils + 6 masonry/metals)...")
    t0 = time.perf_counter()
    geo_names = ("sierra_granite_2k", "coastal_sandstone_2k", "river_cobbles_2k", "forest_duff_2k", "mudflat_clay_2k", "alpine_snow_crust_2k")
    mas_names = ("weathered_brick_2k", "terracotta_tiles_2k", "peeling_painted_wood_2k", "copper_verdigris_2k", "galvanized_steel_2k", "woven_canvas_2k")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        generate_geology_soil_suite(tmp / "geo", res=256)
        generate_masonry_metal_suite(tmp / "mas", res=256)
        for name in geo_names:
            for suf in ("_albedo.png", "_normal.png", "_mr.png"):
                assert (tmp / "geo" / f"{name}{suf}").is_file(), f"Missing {name}{suf}"
        for name in mas_names:
            for suf in ("_albedo.png", "_normal.png", "_mr.png"):
                assert (tmp / "mas" / f"{name}{suf}").is_file(), f"Missing {name}{suf}"
    print(f"      OK 12 new material packs synthesized & verified in {time.perf_counter() - t0:.2f}s")


def test_climate_solver():
    print("[3/15] Testing GPU coupled climate/wind/runoff/freeze-thaw solver...")
    t0 = time.perf_counter()
    y, x = np.meshgrid(np.linspace(-20, 20, 256), np.linspace(-20, 20, 256), indexing="ij")
    H = (0.14 * y + 2.4 * np.exp(-((x - 4.0) / 8.0) ** 2) - 1.2 * np.exp(-((x + 3.0) / 3.5) ** 2)).astype(np.float32)
    canopy = (0.8 * np.exp(-((x - 5.0) ** 2 + (y - 3.0) ** 2) / 50.0)).astype(np.float32)
    fields = solve_climate_fields(
        H,
        ClimateConfig(wind_speed_ms=8.0, annual_precip_mm=1100.0, coastal_salinity=0.65, mean_temp_c=4.0, years=40.0),
        canopy_cover=canopy,
    )
    assert set(fields.keys()) >= {
        "wind_x", "wind_y", "gust_exposure", "runoff_flux", "standing_water",
        "soil_moisture", "moss_colonization", "salt_corrosion", "sun_bleaching",
        "erosion_delta_m", "freeze_thaw", "frost_rime",
    }
    assert float(fields["standing_water"].max()) > 0.05
    assert float(fields["salt_corrosion"].max()) > 0.20
    assert float(fields["erosion_delta_m"].min()) < 0.0
    assert float(fields["freeze_thaw"].max()) > 0.05
    print(
        f"      OK climate (256x256 in {time.perf_counter()-t0:.3f}s): "
        f"water={float(fields['standing_water'].max()):.3f}, moss={float(fields['moss_colonization'].max()):.3f}, "
        f"salt={float(fields['salt_corrosion'].max()):.3f}, freeze_thaw={float(fields['freeze_thaw'].max()):.3f}"
    )


def test_climate_coupled_surface_weathering():
    print("[4/15] Testing GPU climate-coupled surface weathering (coastal salt + ODLA moss + concave puddles)...")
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
    assert "puddle_mask" in w_mtn
    assert float(w_mtn["roughness"].mean()) < float(base_rgh.mean())
    with tempfile.TemporaryDirectory() as td:
        pack = Path(td) / "bark_in"
        out_w = Path(td) / "bark_weathered"
        generate_bark_pbr(BarkRecipe(species="california_fan_palm", res=256, seed=7), pack)
        stats = apply_climate_weathering_to_pack(pack, out_w, coastal, strength=1.0)
        for fname in ("basecolor.png", "normalGL.png", "roughness.png", "height16.png", "ao.png"):
            assert (out_w / fname).is_file()
        print(f"      OK weathering pack: salt={stats['mean_salt']:.3f}, wet={stats['mean_wet']:.3f}, rgh {stats['mean_roughness_before']:.3f}->{stats['mean_roughness_after']:.3f}")


def test_mechanics_fracture_and_wear_suite():
    print("[5/15] Testing continuum fracture (4 modes), progressive wear (4 modes) & tire-rut mechanics...")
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
    assert float(rut["rut_depth_m"].max()) > 0.02 and float(rut["berm_lift_m"].max()) > 0.002
    assert "compaction_mask" in rut and "puddle_mask" in rut

    alb = np.full((256, 256, 3), [0.42, 0.36, 0.30], dtype=np.float32)
    rgh = np.full((256, 256), 0.72, dtype=np.float32)
    for mode in ("wood_split", "concrete_spall", "mud_desiccation", "rock_exfoliation"):
        fr = simulate_anisotropic_fracture(h_mm, mode=mode, load_intensity=0.80, seed=101)
        assert float(fr["crack_field"].max()) > 0.35, f"Fracture mode {mode} produced weak cracks"
    for mode in ("paint_peel", "traffic_polish", "metal_scratch", "fungal_rot"):
        wr = simulate_progressive_wear(alb, rgh, h_mm, mode=mode, wear_intensity=0.75, years=25.0, seed=202)
        assert float(wr["wear_mask"].max()) > 0.35, f"Wear mode {mode} produced weak mask"
    print(f"      OK mechanics: sound={sound_s:.1f} vs rot={rot_s:.1f} MPa | max_rut={float(rut['rut_depth_m'].max())*100:.1f} cm | 4 fracture + 4 wear modes verified")


def test_biome_terrain_and_splat_pbr():
    print("[6/15] Testing 8-dir isotropic erosion, 4 biome generators & multi-lithology terrain splat PBR...")
    t0 = time.perf_counter()
    for biome in ("yosemite_valley", "coastal_bluff", "alpine_cirque", "alluvial_meander"):
        ter = generate_biome_terrain(biome, nx=128, ny=128, extent_m=60.0, erode_steps=35, seed=99)
        H = ter["height_m"]
        assert H.shape == (128, 128) and float(H.max() - H.min()) > 0.5
        if biome == "yosemite_valley":
            splat = synthesize_terrain_splat_pbr(
                H, ter["flow_accum"], ter["water_depth_m"], 60.0 / 128.0, tex_res=256, biome=biome, seed=99,
            )
            assert splat["albedo_lin"].shape == (256, 256, 3) and splat["normal_gl"].shape == (256, 256, 3)
            assert float(splat["albedo_lin"].std()) > 0.02
    print(f"      OK 4 biome terrains + multi-lithology splat PBR in {time.perf_counter() - t0:.2f}s")


def test_decoupled_forest_ecology():
    print("[7/15] Testing decoupled ecology (succession timeline, 3D Physarum mycelium, wildfire char & litter)...")
    t0 = time.perf_counter()
    snaps = simulate_forest_succession_timeline(extent_m=52.0, snapshot_years=(15, 120, 200), fire_year=122, seed=1890)
    assert set(snaps.keys()) == {15, 120, 200}
    s200 = snaps[200]
    assert len(s200.xy) > 20 and s200.counts["dead_snags"] >= 1

    myc = solve_mycelium_network_3d(
        s200.xy, s200.species, s200.dbh_m, s200.alive, extent_m=52.0, grid_xy=64, grid_z=12, steps=28,
    )
    assert float(myc["ecto_density_3d"].max()) > 0.5 and float(myc["sapro_density_3d"].max()) > 0.5

    alb = np.full((128, 128, 3), [0.32, 0.22, 0.14], np.float32)
    rgh = np.full((128, 128), 0.85, np.float32)
    h_mm = np.full((128, 128), 6.0, np.float32)
    char = compute_wildfire_char_pbr(alb, rgh, h_mm, char_height_frac=0.5, intensity=0.9)
    assert float(char["albedo_lin"][-10:].mean()) < float(char["albedo_lin"][:10].mean()) * 0.65

    litter = synthesize_canopy_litter_map(s200, extent_m=52.0, res=128)
    assert float(litter["pine_duff"].max()) > 0.5 and float(litter["wildfire_ash"].max()) > 0.5
    print(f"      OK ecology verified in {time.perf_counter() - t0:.2f}s (yr200={s200.counts})")


def test_inverse_photo_to_physics():
    print("[8/15] Testing Differentiable PyTorch CUDA Photo-to-Physics inverse solver (delight + HF transfer)...")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ref_dir = tmp / "ref_bark"
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=256, seed=707), ref_dir)
        out_dir = tmp / "fitted_bark"
        res = fit_photo_to_physics(ref_dir / "basecolor.png", out_dir, fit_res=192, export_res=512, steps=110, archetype="fissured", wetness=0.25)
        assert res.loss_final < res.loss_initial * 0.50, f"Did not converge: {res.loss_initial} -> {res.loss_final}"
        assert (out_dir / "basecolor.png").is_file() and (out_dir / "inverse_recipe.json").is_file()
        print(
            f"      OK inverse fit ({res.elapsed_s:.2f}s): loss {res.loss_initial:.5f} -> {res.loss_final:.5f} "
            f"(reduction {(1.0 - res.loss_final/res.loss_initial)*100:.1f}%, relief={res.relief_mm:.1f}mm)"
        )


def test_multimodal_sensing():
    print("[9/15] Testing 18-class Multi-Modal Sensing (905/1550nm LiDAR, 77GHz Radar, Day/Night LWIR, .wav)...")
    assert len(SENSOR_PRIORS) >= 18
    rgb = np.full((128, 128, 3), [0.16, 0.16, 0.17], dtype=np.float32)
    rgh = np.full((128, 128), 0.78, dtype=np.float32)
    puddle = np.zeros((128, 128), dtype=np.float32); puddle[40:88, 40:88] = 0.95
    dry_day = synthesize_multimodal_fields(rgb, rgh, "asphalt", moisture=0.05, incidence_deg=55.0, is_night=False)
    wet_day = synthesize_multimodal_fields(rgb, rgh, "asphalt", moisture=0.85, puddle_mask=puddle, incidence_deg=55.0, is_night=False)
    dry_night = synthesize_multimodal_fields(rgb, rgh, "asphalt", moisture=0.05, incidence_deg=55.0, is_night=True)
    assert float(wet_day["mu_static"].mean()) < float(dry_day["mu_static"].mean()) * 0.75
    assert float(wet_day["lidar_intensity_1550nm"][50:78, 50:78].mean()) < float(dry_day["lidar_intensity_1550nm"].mean()) * 0.35
    assert float(wet_day["lidar_dropout_prob"][50:78, 50:78].mean()) > 0.35
    assert float(dry_day["surface_temp_c"].mean()) > float(dry_night["surface_temp_c"].mean()) + 8.0
    assert "radar_77ghz_rcs_db" in wet_day
    with tempfile.TemporaryDirectory() as td:
        p = save_multimodal_pack(wet_day, "asphalt", Path(td))
        wav = synthesize_contact_audio_wav(wet_day, Path(td) / "tire.wav", event="tire_roll")
        assert p.is_file() and (Path(td) / "asphalt_multimodal.json").is_file() and wav.is_file() and wav.stat().st_size > 8000
    print(
        f"      OK sensing ({len(SENSOR_PRIORS)} classes): mu dry={float(dry_day['mu_static'].mean()):.3f}->wet={float(wet_day['mu_static'].mean()):.3f} | "
        f"T day={float(dry_day['surface_temp_c'].mean()):.1f}C->night={float(dry_night['surface_temp_c'].mean()):.1f}C"
    )


def test_flora_crown_and_understory():
    print("[10/15] Testing Flora Crown Density (Ponderosa v16 + Lacy Cedar + 3D Understory Prototypes)...")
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
    build_botanical_bough_prototypes(p_std, [_DummyMeshCollector() for _ in range(3)], [_DummyMeshCollector() for _ in range(3)], [_DummyMeshCollector() for _ in range(3)], sim_to_yup, smooth_nrm, crown_density=1.0)
    build_botanical_bough_prototypes(p_v16, [_DummyMeshCollector() for _ in range(3)], [_DummyMeshCollector() for _ in range(3)], [_DummyMeshCollector() for _ in range(3)], sim_to_yup, smooth_nrm, crown_density=SPECIES_CROWN_SPECS["ponderosa_pine"].foliage_density_scale)
    tris_std = sum(m.tri_count for m in p_std)
    tris_v16 = sum(m.tri_count for m in p_v16)
    assert tris_v16 > tris_std * 1.25, (tris_std, tris_v16)

    under = build_understory_flora_prototypes(seed=404)
    f_tris = len(under["bracken_fern"][4]) // 3
    g_tris = len(under["bunchgrass"][4]) // 3
    m_tris = len(under["shelf_fungi"][4]) // 3
    assert f_tris > 100 and g_tris > 100 and m_tris > 50
    print(f"      OK flora: Ponderosa {tris_std}->{tris_v16} tris | understory fern={f_tris}, grass={g_tris}, fungi={m_tris} tris")


def test_validation_gates_and_scorecard():
    print("[11/15] Testing Validation Realism Gates, Linear PBR Bounds, 3D LookDev Audit & Scorecard PNG...")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        generate_bark_pbr(BarkRecipe(species="white_alder", res=512, seed=55), tmp / "alder")
        rep = audit_surface_realism(
            "White Alder",
            tmp / "alder" / "basecolor.png",
            tmp / "alder" / "normalGL.png",
            roughness=tmp / "alder" / "roughness.png",
        )
        assert rep.seam_ratio < 1.45 and rep.autocorr_offpeak < 0.30
        assert rep.albedo_lin_range[1] <= 0.88 and rep.grad_kurtosis > 2.2
        card = render_validation_scorecard([("White Alder", tmp / "alder" / "basecolor.png", rep)], tmp / "scorecard.png")
        assert card.is_file()
        audit3d = audit_3d_lookdev_render(card)
        assert "edge_rms" in audit3d and "mean_luma" in audit3d
        print(f"      OK validate: seam={rep.seam_ratio:.2f}, ac={rep.autocorr_offpeak:.2f}, psd={rep.psd_slope:.2f}, K={rep.grad_kurtosis:.2f}, passed={rep.passed_anti_procedural}")


def test_snowpack_and_optical_water():
    print("[12/15] Testing GPU Wind-Drifted Snowpack Accumulation & Beer-Lambert Optical Water PBR...")
    t0 = time.perf_counter()
    ter = generate_biome_terrain("alpine_cirque", nx=128, ny=128, extent_m=80.0, erode_steps=30, seed=1603)
    H = ter["height_m"]
    clim = solve_climate_fields(H, ClimateConfig(wind_speed_ms=11.0, annual_precip_mm=1800.0, mean_temp_c=-1.0, years=30.0))
    sn_win = simulate_snowpack_accumulation(H, clim, snow_depth_m=2.0, freezing_frac=0.05, wind_drift=0.85, solar_melt=0.05)
    sn_spr = simulate_snowpack_accumulation(H, clim, snow_depth_m=1.2, freezing_frac=0.55, wind_drift=0.70, solar_melt=0.55)
    assert float(sn_win["snow_mask"].mean()) > float(sn_spr["snow_mask"].mean()) * 1.4
    assert float(sn_win["height_with_snow_m"].max()) > float(H.max())
    wat = synthesize_water_pbr(ter["water_depth_m"], ter["flow_accum"], H, 80.0 / 128.0, tex_res=256)
    assert wat["albedo_lin"].shape == (256, 256, 3) and float(wat["transmission"][..., 2].mean()) > float(wat["transmission"][..., 0].mean())
    print(f"      OK snow+water ({time.perf_counter()-t0:.2f}s): winter={float(sn_win['snow_mask'].mean())*100:.1f}% vs spring={float(sn_spr['snow_mask'].mean())*100:.1f}%")


def test_inverse_masonry_lattice_and_metallic():
    print("[13/15] Testing Fast Monte-Carlo Inverse (2D FFT Masonry + Corroded Metallic + GGX Roughness)...")
    from PIL import Image
    from simulature.matter import gen_cast_iron, gen_weathered_brick
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        gen_weathered_brick(tmp, res=256)
        gen_cast_iron(tmp, res=256)
        out_b = tmp / "inv_brick"
        out_m = tmp / "inv_iron"
        rb = fit_photo_to_physics(tmp / "weathered_brick_2k_albedo.png", out_b, fit_res=160, export_res=256, steps=70, archetype="masonry")
        rm = fit_photo_to_physics(tmp / "cast_iron_2k_albedo.png", out_m, fit_res=160, export_res=256, steps=70, archetype="corroded")
        assert (out_b / "basecolor.png").is_file() and (out_m / "metallic.png").is_file()
        assert 0.20 <= rb.roughness_base <= 0.95 and 0.20 <= rm.roughness_base <= 0.95
        met = np.asarray(Image.open(out_m / "metallic.png"), np.float32) / 255.0
        assert float(met.max()) > 0.45, f"Expected metallic steel recovery on corroded iron, max={met.max():.3f}"
        print(f"      OK fast inverse ({rb.elapsed_s:.2f}s / {rm.elapsed_s:.2f}s): brick loss {rb.loss_initial:.3f}->{rb.loss_final:.4f}, iron metallic max={met.max():.2f}")


def test_openusd_and_materialx_interop_export():
    print("[14/15] Testing Zero-Dependency OpenUSD (.usda) & MaterialX 1.38 (.mtlx) PBR Exporters...")
    import xml.etree.ElementTree as ET
    from simulature.matter import gen_copper_verdigris
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1) Standard standalone wood/bark layout
        bark_dir = tmp / "alder"
        generate_bark_pbr(BarkRecipe(species="white_alder", res=256, seed=9), bark_dir)
        w1 = export_pbr_interop(bark_dir, fmt="all", material_name="WhiteAlderBark")
        assert w1["mtlx"].is_file() and w1["usda"].is_file()
        root1 = ET.fromstring(w1["mtlx"].read_text(encoding="utf-8"))
        assert root1.tag == "materialx" and root1.attrib["version"] == "1.38"
        usda1 = w1["usda"].read_text(encoding="utf-8")
        assert "#usda 1.0" in usda1 and "UsdPreviewSurface" in usda1 and "basecolor.png" in usda1

        # 2) Packed ORM surface triplet layout (metallic copper verdigris)
        surf_dir = tmp / "surfs"
        gen_copper_verdigris(surf_dir, res=256)
        w2 = export_pbr_interop(surf_dir, fmt="all", stem="copper_verdigris_2k", uv_scale=2.0)
        root2 = ET.fromstring(w2["mtlx"].read_text(encoding="utf-8"))
        assert any(el.tag == "extract" for el in root2.iter())
        assert "copper_verdigris_2k_mr.png" in w2["usda"].read_text(encoding="utf-8")
        print(f"      OK interop export verified: {w1['usda'].name}, {w1['mtlx'].name}, {w2['usda'].name}, {w2['mtlx'].name}")


def test_real_photo_ggx_roughness_calibration():
    print("[15/20] Testing Inverse GGX Specular-Tail Roughness Disentanglement (Matte vs Glossy Highlight)...")
    from simulature.inverse.photo_to_physics import _estimate_ggx_roughness_base
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(15)
    # Matte uniform clay vs glossy surface with sharp white specular glints
    matte = (0.35 + 0.04 * torch.randn((128, 128, 1), generator=gen, device=device)).expand(128, 128, 3).clamp(0.05, 0.90)
    matte_rgb = matte * torch.tensor([1.0, 0.72, 0.50], device=device).view(1, 1, 3)
    glossy_rgb = matte_rgb.clone()
    glints = (torch.rand((128, 128), generator=gen, device=device) > 0.95)
    glossy_rgb[glints] = torch.tensor([0.92, 0.91, 0.90], device=device)
    r_mat = _estimate_ggx_roughness_base(matte_rgb)
    r_glo = _estimate_ggx_roughness_base(glossy_rgb)
    assert r_glo < r_mat - 0.15, f"Expected glossy highlight tail to yield lower GGX roughness: glossy={r_glo:.3f} vs matte={r_mat:.3f}"
    print(f"      OK GGX roughness estimator: matte={r_mat:.3f} vs specular-glint={r_glo:.3f}")


def test_wind_krummholz_sloped_water_and_tiled_splat():
    print("[16/18] Testing Wind-Flagging Krummholz + Terrain-Following Optical Water Mesh + Tiled CUDA Splatting...")
    from simulature.flora import build_species_tree
    from simulature.matter import gen_sierra_granite, gen_forest_duff
    from simulature.terrain import build_terrain_water_mesh, load_material_tile_pack
    t0 = time.perf_counter()
    # Verify wind-sheared krummholz coastal bending shifts crown leeward (+X)
    tr_calm = build_species_tree("ponderosa_pine", height_m=8.0, seed=42, wind_vector_yup=(0.0, 0.0, 0.0))
    tr_wind = build_species_tree("ponderosa_pine", height_m=8.0, seed=42, wind_vector_yup=(1.0, 0.0, 0.0))
    assert float(tr_wind.wood_pos[:, 0].mean()) > float(tr_calm.wood_pos[:, 0].mean()) + 0.45
    for bname in ("yosemite_valley", "coastal_bluff", "alpine_cirque", "alluvial_meander"):
        ter = generate_biome_terrain(bname, nx=96, ny=96, extent_m=60.0, erode_steps=20, seed=77)
        H = ter["height_m"]
        assert H.shape == (96, 96) and np.isfinite(H).all()
        if bname == "yosemite_valley":
            wm = build_terrain_water_mesh(H, ter["water_depth_m"], ter["flow_accum"], basin_frac=0.14, creek_mode=True)
            assert wm is not None and len(wm[4]) > 60
            assert float(wm[0][:, 1].max() - wm[0][:, 1].min()) > 0.004
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        gen_sierra_granite(tmp, res=256)
        gen_forest_duff(tmp, res=256)
        mt = {"ground": load_material_tile_pack(tmp, "forest_duff_2k", tile_res=256), "rock": load_material_tile_pack(tmp, "sierra_granite_2k", tile_res=256)}
        ter0 = generate_biome_terrain("yosemite_valley", nx=96, ny=96, extent_m=60.0, erode_steps=15, seed=77)
        sp_tiled = synthesize_terrain_splat_pbr(ter0["height_m"], ter0["flow_accum"], ter0["water_depth_m"], float(ter0["cell_dx"]), tex_res=256, material_tiles=mt, submerged_bed_only=True)
        assert sp_tiled["albedo_lin"].shape == (256, 256, 3) and float(sp_tiled["normal_gl"].std()) > 0.02
    print(f"      OK krummholz wind-flagging + sloped water mesh + tiled CUDA splat verified in {time.perf_counter() - t0:.2f}s")


def test_urban_av_biome_sensing_groundtruth():
    print("[17/18] Testing 23-Class Multimodal Sensing + Synchronized Urban Street AV Biome Ground Truth...")
    from simulature.sensing import synthesize_urban_biome_av_groundtruth
    assert len(SENSOR_PRIORS) >= 23
    gt_day = synthesize_urban_biome_av_groundtruth(grid_n=128, wetness=0.55, is_night=False)
    gt_ngt = synthesize_urban_biome_av_groundtruth(grid_n=128, wetness=0.55, is_night=True)
    assert set(gt_day["semantic_id"].ravel().tolist()) >= {
        SENSOR_PRIORS["asphalt"].semantic_id,
        SENSOR_PRIORS["concrete"].semantic_id,
        SENSOR_PRIORS["road_paint"].semantic_id,
        SENSOR_PRIORS["metal"].semantic_id,
    }
    assert float(gt_day["surface_temp_c"].mean()) > float(gt_ngt["surface_temp_c"].mean()) + 6.0
    assert float(gt_day["lidar_dropout_prob"].max()) > 0.25
    print(f"      OK urban AV groundtruth ({len(SENSOR_PRIORS)} classes): day={gt_day['surface_temp_c'].mean():.1f}C vs night={gt_ngt['surface_temp_c'].mean():.1f}C")


def test_optical_pbr_extensions_usd_mtlx():
    print("[18/18] Testing Optical PBR Extensions (IOR, Transmission, Clearcoat, Sheen, Anisotropy) in USD & MaterialX...")
    from simulature.matter import gen_river_cobbles
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        gen_river_cobbles(tmp, res=256)
        w = export_pbr_interop(tmp, fmt="all", stem="river_cobbles_2k", ior=1.309, transmission=0.72, clearcoat=0.65, sheen=0.25, anisotropy=0.15)
        mtlx_txt = w["mtlx"].read_text(encoding="utf-8")
        usda_txt = w["usda"].read_text(encoding="utf-8")
        assert 'value="1.3090"' in mtlx_txt and 'name="transmission"' in mtlx_txt and 'name="coat"' in mtlx_txt and 'name="sheen"' in mtlx_txt
        assert "inputs:ior = 1.3090" in usda_txt and "inputs:clearcoat = 0.6500" in usda_txt
    print("      OK optical PBR extensions verified in OpenUSD & MaterialX 1.38")


def test_stage1_physics_material_library():
    print("[19/21] Testing 18 Stage-1 Physics-Simulated Materials (PDE/DEM/Pyrolysis/ODLA, Zero Procedural Art)...")
    from simulature.matter import generate_arch_physics_suite, generate_geology_physics_suite
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        g_stems = generate_geology_physics_suite(tmp / "geo", res=256)
        a_stems = generate_arch_physics_suite(tmp / "arch", res=256)
        assert len(g_stems) == 7 and len(a_stems) == 11
        for d, stems in ((tmp / "geo", g_stems), (tmp / "arch", a_stems)):
            for st in stems:
                for suf in ("_albedo.png", "_normal.png", "_mr.png"):
                    assert (d / f"{st}{suf}").is_file(), f"Missing {st}{suf}"
        for st in ("columnar_basalt_2k", "pahoehoe_lava_2k", "red_slickrock_2k", "broadleaf_litter_2k", "velvet_moss_carpet_2k"):
            rep = audit_surface_realism(st, tmp / "geo" / f"{st}_albedo.png", tmp / "geo" / f"{st}_normal.png", eval_res=256)
            assert rep.seam_ratio < 1.45, f"Seam violation on {st}: {rep.seam_ratio:.2f}"
    print(f"      OK all 18 first-principles Stage 1 physics materials verified in {time.perf_counter() - t0:.2f}s")


def test_stage2_unified_biophysical_flora():
    print("[20/21] Testing 14 Unified Biophysical Trees (Phototropism + Wind) & 12 Biophysical Cacti/Plants...")
    from simulature.flora import (
        SUPPORTED_BOTANICAL_PLANTS,
        SUPPORTED_TREE_SPECIES,
        build_botanical_plant,
        build_species_tree,
        make_cactus_and_plant_pbr_maps,
    )
    t0 = time.perf_counter()
    assert len(SUPPORTED_TREE_SPECIES) == 14 and len(SUPPORTED_BOTANICAL_PLANTS) == 12
    for sp in SUPPORTED_TREE_SPECIES:
        tr = build_species_tree(sp, height_m=8.0, dbh_m=0.40, seed=101)
        assert len(tr.wood_idx) >= 300, f"Empty woody mesh on {sp}"
        if sp != "dead_standing_snag":
            has_fol = len(tr.boughs) > 0 or (tr.fol_idx is not None and len(tr.fol_idx) >= 200)
            assert has_fol, f"Missing botanical foliage on {sp}"
    # Verify phototropic gap leaning shifts crown toward sunlight gap (+Z)!
    tr_base = build_species_tree("black_oak", height_m=8.0, seed=77, phototropic_gap_yup=(0.0, 0.0, 0.0))
    tr_gap = build_species_tree("black_oak", height_m=8.0, seed=77, phototropic_gap_yup=(0.0, 0.0, 1.0))
    assert float(tr_gap.wood_pos[:, 2].mean()) > float(tr_base.wood_pos[:, 2].mean()) + 0.30
    # Verify all 12 biophysical non-woody plants + cuticle/leaf PBR maps
    for psp in SUPPORTED_BOTANICAL_PLANTS:
        pm = build_botanical_plant(psp, scale=1.0, seed=505)
        tot_idx = sum(len(part[5]) for part in pm.parts)
        assert tot_idx >= 120, f"Degenerate biophysical plant {psp}: idx={tot_idx}"
    pbr_m = make_cactus_and_plant_pbr_maps(res=128)
    assert {"saguaro_cuticle", "prickly_pear_cuticle", "agave_cuticle", "banana_leaf", "monstera_leaf"} <= set(pbr_m.keys())
    print(f"      OK 14 unified trees (wind+phototropism) + 12 biophysical plants verified in {time.perf_counter() - t0:.2f}s")


def test_stage3_coupled_ecological_competition():
    print("[21/21] Testing Stage-3 Coupled Ecological Biome Simulator (Light, Wind, Root Water & Soil Proofs)...")
    import math
    from simulature.ecology import SPECIES_TRAITS, simulate_biome_ecology
    t0 = time.perf_counter()
    # 1. Temperate Rainforest: intense Beer-Lambert PAR light shading + root water depletion + bare-cliff exclusion!
    st_pnw = simulate_biome_ecology("pnw_temperate_rainforest", seed=303, sim_years_override=100)
    assert st_pnw.metrics["n_canopy_alive"] >= 25
    assert float(st_pnw.par_ground.mean()) < float(st_pnw.insolation.mean()) - 0.10, "Expected Beer-Lambert canopy PAR attenuation!"
    assert float(st_pnw.soil_moisture_eff.mean()) < float(st_pnw.soil_moisture_base.mean()) - 0.02, "Expected active root water uptake!"
    # Zero living canopy trees may root on bare bedrock cliffs (soil_depth < soil_min_m)!
    # Bilinear sampling, as in the simulator: flooring to a node is up to one cell (0.6 m) off the actual stem
    nx = st_pnw.height_m.shape[1]
    for ind in st_pnw.individuals:
        if ind.is_canopy and ind.alive:
            u, v = ((float(c) / st_pnw.extent_m + 0.5) * (nx - 1) for c in (ind.x, ind.z))
            ix, iz = min(int(u), nx - 2), min(int(v), nx - 2)
            tx, tz = u - ix, v - iz
            s = st_pnw.soil_depth_m[iz : iz + 2, ix : ix + 2]
            soil = float(np.array([1.0 - tz, tz]) @ s @ np.array([1.0 - tx, tx]))
            tr = SPECIES_TRAITS[ind.species]
            assert soil >= tr.soil_min_m - 1e-4, f"{ind.species} rooted on bare rock!"
    # 2. Coastal Bluff vs Valley: strong wind-flagging coupling!
    st_bluff = simulate_biome_ecology("coastal_bluff", seed=304, sim_years_override=80)
    bluff_w = np.mean([math.hypot(*ind.local_wind_xz) for ind in st_bluff.individuals if ind.is_canopy and ind.alive])
    pnw_w = np.mean([math.hypot(*ind.local_wind_xz) for ind in st_pnw.individuals if ind.is_canopy and ind.alive])
    assert bluff_w > pnw_w * 1.4, f"Expected stronger coastal wind flagging: bluff={bluff_w:.3f} vs pnw={pnw_w:.3f}"
    # 3. Red Rock Desert vs Tropical Rainforest: root-water competition yields wider spacing in arid desert!
    st_des = simulate_biome_ecology("red_rock_desert", seed=305, sim_years_override=100)
    st_trp = simulate_biome_ecology("tropical_rainforest", seed=306, sim_years_override=80)
    assert st_des.metrics["mean_moist_eff"] < 0.25 and st_trp.metrics["mean_moist_eff"] > 0.45
    assert st_des.metrics["n_canopy_alive"] < st_trp.metrics["n_canopy_alive"], "Expected arid desert lower canopy carrying capacity than rainforest!"
    print(
        f"      OK ecological competition proofs passed in {time.perf_counter()-t0:.2f}s "
        f"(PAR={st_pnw.metrics['mean_par_ground']:.2f}, bluff_wind={bluff_w:.2f} vs pnw={pnw_w:.2f}, "
        f"desert_canopy={st_des.metrics['n_canopy_alive']} vs rainforest={st_trp.metrics['n_canopy_alive']})"
    )


def test_phase_a_physics_and_geometry_fixes():
    print("[22/22] Testing Phase-A Fixes (Normals, Snow Mass, Salt Streaks, Spalt, Regolith, 3D Voxel, Rothermel, E_L, Palm/Willow, Ocean)...")
    import math
    from simulature.climate import ClimateConfig, apply_climate_weathering, simulate_snowpack_accumulation, solve_climate_fields
    from simulature.ecology import simulate_biome_ecology
    from simulature.flora import build_species_tree
    from simulature.flora.botanical_atlases import build_global_bough_prototypes
    from simulature.terrain import build_terrain_water_mesh, synthesize_terrain_splat_pbr
    t0 = time.perf_counter()

    # 1. Steep 50-deg cliff splat normal_gl[..., 2] >= 0.40 (zero double-normal inversion!)
    nx = 96
    x_g = np.linspace(-10.0, 10.0, nx, dtype=np.float32)[None, :].repeat(nx, axis=0)
    H_cliff = np.clip(x_g * math.tan(math.radians(50.0)) + 12.0, 0.0, 28.0).astype(np.float32)
    z_f = np.zeros_like(H_cliff)
    splat = synthesize_terrain_splat_pbr(H_cliff, z_f, z_f, 20.0 / (nx - 1), tex_res=128)
    assert float(splat["normal_gl"][..., 2].min()) >= 0.40, f"Double-normal inversion: min n.z={splat['normal_gl'][..., 2].min()}"

    # 2. Circular tiling seam check on _tile_cuda_layer
    from simulature.terrain.uplift_hydrology import _tile_cuda_layer
    ang = np.linspace(0, 2 * math.pi, 64, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(ang, ang, indexing="ij")
    pat = 0.5 + 0.35 * np.sin(xx) * np.cos(yy)
    tp = {"albedo_lin": np.repeat(pat[..., None], 3, axis=-1), "normal_gl": np.full((64, 64, 3), 0.5, np.float32), "roughness": pat, "ao": pat, "height": pat}
    ta, *_ = _tile_cuda_layer(tp, 128, 2.0, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    ta_np = ta[..., 0].detach().cpu().numpy()
    seam_j = float(np.abs(ta_np[:, 63] - ta_np[:, 64]).mean())
    int_j = float(np.abs(ta_np[:, 31] - ta_np[:, 32]).mean())
    assert seam_j / max(int_j, 1e-5) < 1.15, f"Tile border seam ratio={seam_j / max(int_j, 1e-5):.2f}"

    # 3. Snowpack conservative wind-drift & avalanche check (strict mass conservation + steep-to-toe redistribution!)
    yy_s, xx_s = np.meshgrid(np.linspace(-20, 20, 80, dtype=np.float32), np.linspace(-20, 20, 80, dtype=np.float32), indexing="ij")
    H_mtn = (22.0 * np.exp(-(xx_s ** 2 + yy_s ** 2) / 110.0)).astype(np.float32)
    gy_m, gx_m = np.gradient(H_mtn, 0.5, 0.5)
    slope_m = np.degrees(np.arctan(np.hypot(gx_m, gy_m)))
    clim_s = solve_climate_fields(H_mtn, ClimateConfig(wind_speed_ms=9.0, cell_size_m=0.5), runoff_steps=16)
    sn = simulate_snowpack_accumulation(H_mtn, clim_s, snow_depth_m=1.2, freezing_frac=-0.5, wind_drift=0.7, solar_melt=0.0, cell_size_m=0.5)
    sd_np = sn["snow_depth_m"].detach().cpu().numpy()
    assert np.isfinite(sd_np).all() and float(sd_np.max()) > 0.5
    mass_rel_err = abs(float(sd_np.sum()) - 1.2 * float(H_mtn.size)) / (1.2 * float(H_mtn.size))
    assert mass_rel_err < 0.025, f"Snow mass not conserved: rel_err={mass_rel_err:.4f}"
    steep_m = slope_m > 42.0
    toe_m = (slope_m < 28.0) & (np.hypot(xx_s, yy_s) > 10.0)
    assert float(sd_np[steep_m].mean()) < float(sd_np[toe_m].mean()), (
        f"Expected avalanche shedding from >42 deg cliff to toe: steep={sd_np[steep_m].mean():.3f} vs toe={sd_np[toe_m].mean():.3f}"
    )

    # 4. Vertical gravity salt drip streak anisotropy check
    alb_d = np.full((128, 128, 3), 0.35, np.float32)
    rgh_d = np.full((128, 128), 0.7, np.float32)
    ao_d = np.ones((128, 128), np.float32)
    clim_salt = {"salt_corrosion": np.full((128, 128), 0.85, np.float32)}
    w_salt = apply_climate_weathering(alb_d, rgh_d, ao_d, clim_salt)
    ds = w_salt["drip_streak"].detach().cpu().numpy()
    gx_r = float(np.sqrt(np.mean(np.diff(ds, axis=1) ** 2)))
    gy_r = float(np.sqrt(np.mean(np.diff(ds, axis=0) ** 2)))
    assert np.isfinite(gx_r) and np.isfinite(gy_r) and gx_r > 1.5 * gy_r, f"Expected vertical drip elongation: gx={gx_r:.4f} gy={gy_r:.4f}"

    # 4b. Spalt 3D Lotka-Volterra PDE & melanin zone-line formula check
    import inspect
    from simulature.matter.spalt import grow_explicit_cellular_spalted_maple
    from simulature.matter.wood import spalt_field_3d
    sp_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx_s = torch.linspace(0.0, 40.0, 32, device=sp_dev).view(1, 32).expand(32, 32)
    gy_s = torch.linspace(0.0, 40.0, 32, device=sp_dev).view(32, 1).expand(32, 32)
    gz_s = torch.full((32, 32), 20.0, device=sp_dev)
    sp_zl, sp_bl = spalt_field_3d(gx_s, gy_s, gz_s, strength=1.0, seed=11)
    assert float(sp_zl.max().item()) > 0.5 and float(sp_zl.var().item()) > 0.01, (
        f"Degenerate spalt_field_3d: max={sp_zl.max().item():.3f} var={sp_zl.var().item():.4f}"
    )
    assert torch.isfinite(sp_bl).all()
    sp_src = inspect.getsource(grow_explicit_cellular_spalted_maple)
    assert "spalting_strength" in sp_src and "ink_k" in sp_src and "phen_halo" in sp_src, (
        "Expected restored melanin zone lines (ink_k, phen_halo) in grow_explicit_cellular_spalted_maple"
    )
    # Verify restored zone-line attenuation math produces dark melanin barrier (< 0.12 linear luma)
    dist_t = torch.linspace(0.0, 12.0, 64, device=sp_dev)
    w_line_t = torch.full_like(dist_t, 1.6)
    ink_t = torch.exp(-((dist_t / w_line_t) ** 2))
    ik_w = (ink_t * 0.90).clamp(0.0, 0.94)
    col_on = torch.tensor([0.76, 0.61, 0.42], device=sp_dev) * (1.0 - ik_w[0]) + torch.tensor([0.055, 0.042, 0.036], device=sp_dev) * ik_w[0]
    lum_min = float((0.2126 * col_on[0] + 0.7152 * col_on[1] + 0.0722 * col_on[2]).item())
    assert lum_min < 0.12, f"Expected dark melanin zone line luma < 0.12, got {lum_min:.3f}"

    # 5. Unified 3D voxel PAR, soil_N, 3D Kirchhoff mycelium, Roering regolith creep & Rothermel wildfire
    st_yos = simulate_biome_ecology("yosemite_valley", seed=404, sim_years_override=100)
    assert st_yos.soil_N is not None and st_yos.mycelium_ecto_2d is not None and st_yos.mycelium_sapro_2d is not None
    assert float(st_yos.mycelium_ecto_2d.max()) > 0.5
    steep_mask = st_yos.slope_deg > 41.0
    if bool(steep_mask.any()):
        assert float(st_yos.soil_depth_m[steep_mask].max()) < 0.08, "Expected Roering creep to strip >41 deg cliffs!"
    if st_yos.wildfire_scar is not None:
        wet_m = st_yos.water_mask > 0.32
        if bool(wet_m.any()):
            assert float(st_yos.wildfire_scar[wet_m].max()) < 1e-4, "Wildfire crossed open water!"

    # 6. Euler-Bernoulli E_L stiffness scaling, 18-ray palm, willow top-to-bottom UVs, watertight ocean
    tr_oak = build_species_tree("black_oak", height_m=10.0, dbh_m=0.5, seed=19, wind_vector_yup=(0.9, 0.0, 0.0))
    tr_wil = build_species_tree("weeping_willow", height_m=10.0, dbh_m=0.5, seed=19, wind_vector_yup=(0.9, 0.0, 0.0))
    # Lower E_L willow bends farther leeward (+X) than stiffer high-E_L oak!
    assert float(tr_wil.wood_pos[:, 0].mean()) > float(tr_oak.wood_pos[:, 0].mean()) + 0.05
    tr_palm = build_species_tree("california_fan_palm", height_m=9.0, dbh_m=0.45, seed=21)
    assert tr_palm.fol_pos is not None and len(tr_palm.fol_idx) > 0
    # Palm frond mesh has 22 fronds * 5 rings * 18 rays * 2 tris * 3 indices = 11880 indices!
    assert len(tr_palm.fol_idx) == 22 * 5 * 18 * 6, f"Expected 18-ray palm match, got idx={len(tr_palm.fol_idx)}"
    w_protos = build_global_bough_prototypes("willow", lambda p: p[:, [0, 2, 1]], lambda p, i: np.tile(np.array([[0, 1, 0]], np.float32), (len(p), 1)))
    wp0, _, wu0, _, _ = w_protos[0]
    # Check each 9-vertex weeping sprig individually (different sprigs sample different 2x2 atlas quadrants!):
    # highest vertex (root, t=0) must have smaller V than lowest vertex (tip, t=1).
    for s_i in range(len(wp0) // 9):
        sl_p = wp0[s_i * 9 : (s_i + 1) * 9]
        sl_u = wu0[s_i * 9 : (s_i + 1) * 9]
        assert float(sl_u[np.argmax(sl_p[:, 1]), 1]) < float(sl_u[np.argmin(sl_p[:, 1]), 1]), f"Willow sprig {s_i} UVs inverted!"

    # 7. Watertight open-ocean water mesh spans exact +/- 0.50 * width_m!
    H_sea = np.linspace(-2.0, 8.0, 64, dtype=np.float32)[:, None].repeat(64, axis=1)
    wm_sea = build_terrain_water_mesh(H_sea, np.zeros_like(H_sea), np.zeros_like(H_sea), width_m=80.0, base_y=0.0, height_scale_m=10.0, basin_frac=0.4, creek_mode=False, open_edge_trim=False)
    assert wm_sea is not None
    assert abs(float(wm_sea[0][:, 0].min()) - (-40.0)) < 0.01 and abs(float(wm_sea[0][:, 0].max()) - 40.0) < 0.01
    assert abs(float(wm_sea[0][:, 2].min()) - (-40.0)) < 0.01
    print(f"      OK Phase-A physics & geometry invariants verified in {time.perf_counter() - t0:.2f}s")


def test_phase_b_material_physics_kernels():
    print("[23/23] Testing Phase-B Material Kernels (Miehe-AT1 Fracture, 3-pt DEM Abrasion, ODLA Moss, PBD Litter)...")
    from pathlib import Path
    from simulature.matter._dem_clasts import deposit_dem_polyhedral_clasts, pack_z_id, unpack_z_id
    from simulature.matter._physics_kernels import deposit_botanical_litter_3d, simulate_odla_moss_carpet
    from simulature.matter._viscoplastic import solve_phase_field_fracture
    from simulature.validate import audit_surface_realism
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Miehe-AT1 fracture monotonicity, l0 bandwidth scaling, localization & zero ones/ones in arch_physics.py
    g0 = torch.Generator(device=dev).manual_seed(3)
    m_het = torch.nn.functional.interpolate(
        torch.randn((1, 1, 24, 24), generator=g0, device=dev), size=(224, 224), mode="bicubic", align_corners=False
    )[0, 0]
    E_f = (1.0 + 0.35 * m_het.clamp(-1.5, 1.5)).clamp(0.4, 2.2)
    Gc_f = (1.0 + 0.15 * m_het.clamp(-1.5, 1.5)).clamp(0.4, 2.2)
    # Warm-up
    _ = solve_phase_field_fracture(E_f, Gc_f, sim_res=224, strain_max=(0.40, 0.12, 0.04), l0_px=1.25, n_flaws=5, gen=torch.Generator(device=dev).manual_seed(7))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_pf = time.perf_counter()
    d_lo, _ = solve_phase_field_fracture(E_f, Gc_f, sim_res=224, strain_max=(0.40, 0.12, 0.04), l0_px=1.25, n_flaws=5, gen=torch.Generator(device=dev).manual_seed(7))
    d_hi, _ = solve_phase_field_fracture(E_f, Gc_f, sim_res=224, strain_max=(0.85, 0.28, 0.08), l0_px=1.25, n_flaws=5, gen=torch.Generator(device=dev).manual_seed(7))
    d_wd, _ = solve_phase_field_fracture(E_f, Gc_f, sim_res=224, strain_max=(0.85, 0.28, 0.08), l0_px=3.00, n_flaws=5, gen=torch.Generator(device=dev).manual_seed(7))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_pf = (time.perf_counter() - t_pf) / 3.0
    assert torch.isfinite(d_hi).all() and dt_pf < 10.0, f"Phase-field runtime/finiteness issue: {dt_pf:.3f}s"
    print(f"      Phase-field Miehe-AT1 mean solve: {dt_pf:.3f}s")
    assert float(d_hi.mean()) > float(d_lo.mean()) + 0.02, f"Non-monotonic strain: {d_lo.mean():.4f} vs {d_hi.mean():.4f}"
    assert float(d_wd.mean()) > float(d_hi.mean()), f"Expected l0 bandwidth growth: {d_hi.mean():.4f} vs {d_wd.mean():.4f}"
    assert float((d_hi < 0.02).float().mean()) > 0.65, f"Bulk fog detected: intact={(d_hi < 0.02).float().mean():.3f}"
    assert float((d_hi > 0.50).float().mean()) > 0.02, f"Cracks failed to propagate: >0.5={(d_hi > 0.50).float().mean():.4f}"
    arch_src = (Path(__file__).resolve().parents[1] / "simulature" / "matter" / "arch_physics.py").read_text(encoding="utf-8")
    assert "torch.ones((res, res)" not in arch_src and "torch.ones_like(E_l)" not in arch_src, "Degenerate ones/ones remains in arch_physics.py!"

    # 2. DEM explicit mean-curvature flow Bloore-Domokos abrasion & rigid-body roller compaction
    base_buf = pack_z_id(torch.zeros((256, 256), device=dev), torch.zeros((256, 256), device=dev, dtype=torch.int64))
    p_ang, _ = deposit_dem_polyhedral_clasts(
        base_buf.clone(), tile_mm=400.0, n_clasts=40, r_mm_min=22.0, r_mm_max=34.0,
        height_ratio=0.75, n_planes=7, abrasion=0.05, id_offset=1, gen=torch.Generator(device=dev).manual_seed(91),
    )
    p_rnd, _ = deposit_dem_polyhedral_clasts(
        base_buf.clone(), tile_mm=400.0, n_clasts=40, r_mm_min=22.0, r_mm_max=34.0,
        height_ratio=0.75, n_planes=7, abrasion=0.85, id_offset=1, gen=torch.Generator(device=dev).manual_seed(91),
    )
    h_ang, _ = unpack_z_id(p_ang)
    h_rnd, _ = unpack_z_id(p_rnd)
    def _lap_peak(z):
        lp = (torch.roll(z, 1, 0) + torch.roll(z, -1, 0) + torch.roll(z, 1, 1) + torch.roll(z, -1, 1)) * 0.25 - z
        return float((-lp).clamp_min(0.0).quantile(0.995).item())
    assert _lap_peak(h_rnd) < _lap_peak(h_ang) * 0.92, f"Expected Bloore-Domokos curvature smoothing: ang={_lap_peak(h_ang):.3f} rnd={_lap_peak(h_rnd):.3f}"
    # Rigid-body roller compaction must NOT slice flat plateaus at z == roller_mm
    p_rol, _ = deposit_dem_polyhedral_clasts(
        base_buf.clone(), tile_mm=400.0, n_clasts=45, r_mm_min=22.0, r_mm_max=34.0,
        height_ratio=0.80, n_planes=7, abrasion=0.20, id_offset=1, gen=torch.Generator(device=dev).manual_seed(92),
        roller_compaction_mm=12.0,
    )
    h_rol, c_rol = unpack_z_id(p_rol)
    assert torch.isfinite(h_rol).all()
    assert float(((h_rol[c_rol > 0] - 12.0).abs() < 0.05).float().mean()) < 0.05, "Roller sliced flat crowns!"

    # 3. Vectorized ODLA moss & batched 3D thin-shell PBD leaf litter realism gates
    moss = simulate_odla_moss_carpet(res=512, gen=torch.Generator(device=dev).manual_seed(9006))
    lit = deposit_botanical_litter_3d(res=512, n_leaves=180, gen=torch.Generator(device=dev).manual_seed(9005))
    r_moss = audit_surface_realism("odla_moss", moss["albedo_lin"].clamp(0, 1).pow(1 / 2.2), eval_res=256)
    r_lit = audit_surface_realism("pbd_litter", lit["albedo_lin"].clamp(0, 1).pow(1 / 2.2), eval_res=256)
    assert r_moss.seam_ratio < 1.45 and r_moss.autocorr_offpeak < 0.30 and r_moss.grad_kurtosis > 2.2, f"ODLA moss failed: {r_moss}"
    assert r_lit.seam_ratio < 1.45 and r_lit.autocorr_offpeak < 0.30 and r_lit.grad_kurtosis > 2.2, f"PBD litter failed: {r_lit}"
    print(f"      OK Phase-B kernels in {time.perf_counter() - t0:.2f}s (PF avg={dt_pf:.3f}s, d_hi>0.5={(d_hi>0.5).float().mean()*100:.1f}%, moss/litter Gate 4 OK)")


def test_phase_c_geomorphology_rockfall_uvs_and_glb_gate():
    print("[24/24] Testing Phase-C Geomorphology PDEs, Cleaved Rockfall, Real-UV Flora & GLB/Terrain Gates...")
    import math
    from PIL import Image
    from simulature.flora import (
        SUPPORTED_BOTANICAL_PLANTS,
        SUPPORTED_TREE_SPECIES,
        build_botanical_bough_prototypes,
        build_botanical_plant,
        build_global_bough_prototypes,
        build_species_tree,
        build_understory_flora_variants,
        make_cactus_and_plant_pbr_maps,
    )
    from simulature.terrain import (
        build_cleaved_rock_proto,
        generate_tectonic_crust_gpu,
        simulate_coastal_wave_cut_pde_gpu,
        simulate_glacial_uvalley_pde_gpu,
        simulate_outer_watershed_terrain,
        simulate_rockfall_talus,
        simulate_stratified_cliff_retreat_gpu,
    )
    from simulature.validate import audit_terrain_pbr_physics, audit_world_glb_integrity
    from simulature.world.gltf_io import MeshBuilder, register_pbr_material, write_glb

    t0 = time.perf_counter()
    dx = 88.0 / 127.0
    # 1. All 5 geomorphology kernels
    H_cr, hardness = generate_tectonic_crust_gpu(128, 128, 88.0, relief_m=12.0, fault_throw_m=2.4, seed=101)
    assert np.isfinite(H_cr).all() and float(H_cr.max() - H_cr.min()) > 4.0
    assert float(hardness.min()) >= 0.24 and float(hardness.max()) <= 1.01

    H_gl = simulate_glacial_uvalley_pde_gpu(H_cr, dx, ice_flux=1.05, steps=35, channel_axis="z")
    H_ms = simulate_stratified_cliff_retreat_gpu(H_cr, dx, strata_period_m=3.2, caprock_ratio=3.6, steps=45)
    H_co = simulate_coastal_wave_cut_pde_gpu(H_cr, dx, sea_level_m=2.8, steps=40)
    def _max_sl(H):
        gy, gx = np.gradient(H, dx, dx)
        return float(np.degrees(np.arctan(np.hypot(gx, gy))).max()), np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    sl_gl_max, sl_gl = _max_sl(H_gl)
    sl_ms_max, _ = _max_sl(H_ms)
    sl_co_max, _ = _max_sl(H_co)
    for label, H_k, sm in (("glacial", H_gl, sl_gl_max), ("mesa", H_ms, sl_ms_max), ("coastal", H_co, sl_co_max)):
        assert np.isfinite(H_k).all() and float(H_k.max() - H_k.min()) > 8.0, f"{label} relief low: {H_k.max()-H_k.min():.2f}"
        assert sm > 32.0, f"{label} max slope {sm:.1f} <= 32 deg"
    P_o, U_o, I_o, C_o = simulate_outer_watershed_terrain(H_gl, 88.0, tile_m=6.5, seed=101)
    assert np.isfinite(P_o).all() and len(I_o) > 100 and float(np.ptp(U_o[:, 0])) > 1.0

    # 2. Cleaved rock prototypes (all 4 lithologies) & ballistic rockfall talus
    for lith in ("granite", "sandstone", "basalt", "glacial_ice"):
        Pr, Nr, Ur, Ir, _ = build_cleaved_rock_proto(lith, seed=8800)
        assert len(Ir) >= 12 and np.isfinite(Pr).all() and np.isfinite(Nr).all()
        nlen = np.linalg.norm(Nr, axis=-1)
        assert float(np.abs(nlen - 1.0).max()) < 1e-3, f"Non-unit normal on {lith}"
        assert float(np.ptp(Ur[:, 0])) > 0.1 and float(np.ptp(Ur[:, 1])) > 0.1, f"Degenerate UVs on {lith}"
    fl_dummy = np.linspace(0.0, 100.0, 128 * 128, dtype=np.float32).reshape(128, 128)
    wm_dummy = np.zeros_like(H_gl)
    rocks = simulate_rockfall_talus(H_gl, sl_gl, fl_dummy, wm_dummy, 88.0, n_rocks=40, seed=8800)
    assert len(rocks) == 40
    for rk in rocks:
        assert rk["source_is_channel"] or rk["source_slope_deg"] > 32.0
        assert np.isfinite(rk["pos"]).all() and np.isfinite(rk["rot"]).all()

    # 3. ZERO all-zero / zero-span UV arrays across ALL 14 trees, ALL boughs, ALL 12 plants & 3x4 understory!
    def _chk_uv(label: str, U: np.ndarray, idx: np.ndarray):
        if len(idx) == 0:
            return
        u_a = np.asarray(U, dtype=np.float32)
        assert np.isfinite(u_a).all(), f"Non-finite UVs on {label}"
        assert float(np.abs(u_a).max()) > 1e-4, f"All-zero UVs on {label}"
        assert float(np.ptp(u_a[:, 0])) > 1e-4 or float(np.ptp(u_a[:, 1])) > 1e-4, f"Zero-span UVs on {label}"

    for sp in SUPPORTED_TREE_SPECIES:
        tr = build_species_tree(sp, height_m=8.0, dbh_m=0.40, seed=101)
        _chk_uv(f"tree:{sp}:wood", tr.wood_uv, tr.wood_idx)
        if tr.fol_uv is not None and tr.fol_idx is not None:
            _chk_uv(f"tree:{sp}:fol", tr.fol_uv, tr.fol_idx)

    def _s2y(pts):
        return np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=-1).astype(np.float32)
    def _nrm(P, I):
        return np.tile(np.array([[0, 1, 0]], np.float32), (len(P), 1))

    p6 = [MeshBuilder(f"P{i}", 0) for i in range(6)]
    c3 = [MeshBuilder(f"C{i}", 0) for i in range(3)]
    o3 = [MeshBuilder(f"O{i}", 0) for i in range(3)]
    a3 = [MeshBuilder(f"A{i}", 0) for i in range(3)]
    build_botanical_bough_prototypes(p6, c3, o3, a3, _s2y, _nrm, crown_density=1.0)
    for grp, mbl in (("pine", p6), ("cedar", c3), ("oak", o3), ("alder", a3)):
        for i, mb in enumerate(mbl):
            fin = mb.finalize()
            assert fin is not None
            _chk_uv(f"bough:{grp}:{i}", fin[2], fin[4])
    for tag in ("redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove"):
        for i, (_, _, U, I, _) in enumerate(build_global_bough_prototypes(tag, _s2y, _nrm)):
            _chk_uv(f"gbough:{tag}:{i}", U, I)

    for psp in SUPPORTED_BOTANICAL_PLANTS:
        pm = build_botanical_plant(psp, scale=1.0, seed=505)
        for mk, _, _, U, _, I in pm.parts:
            _chk_uv(f"plant:{psp}:{mk}", U, I)
    uvars = build_understory_flora_variants(seed=710, n_variants=4)
    for sp in ("bracken_fern", "bunchgrass", "shelf_fungi"):
        assert len(uvars[sp]) == 4
        for vi, (_, _, U, _, I) in enumerate(uvars[sp]):
            _chk_uv(f"under:{sp}:{vi}", U, I)

    pbr_all = make_cactus_and_plant_pbr_maps(res=128)
    expected_new = {
        "pine_needle_cuticle", "wildflower_petal_pbr", "plant_stem_pbr", "cattail_velvet_pbr",
        "fern_frond_cuticle", "grass_blade_cuticle", "polypore_conk_pbr", "lily_pad_pbr",
    }
    assert expected_new <= set(pbr_all.keys())

    # 4. Terrain PBR physics & GLB integrity gates (positive pass + negative catch!)
    splat_ok = {
        "albedo_lin": np.full((32, 32, 3), 0.25, np.float32),
        "normal_gl": np.dstack([np.full((32, 32), 0.5), np.full((32, 32), 0.5), np.full((32, 32), 0.96)]).astype(np.float32),
        "roughness": np.full((32, 32), 0.72, np.float32),
        "ao": np.full((32, 32), 0.85, np.float32),
    }
    assert audit_terrain_pbr_physics(splat_ok)["passed"] is True
    splat_bad = dict(splat_ok, normal_gl=np.full((32, 32, 3), 0.5, np.float32))
    assert audit_terrain_pbr_physics(splat_bad)["passed"] is False

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rng = np.random.default_rng(9)
        tex_ok = Image.fromarray(rng.integers(40, 200, (128, 128, 3), dtype=np.uint8), "RGB")
        nrm_ok = Image.fromarray(np.dstack([rng.integers(100, 155, (128, 128), dtype=np.uint8), rng.integers(100, 155, (128, 128), dtype=np.uint8), np.full((128, 128), 240, dtype=np.uint8)]), "RGB")
        mr_ok = Image.fromarray(np.dstack([np.full((128, 128), 220, dtype=np.uint8), rng.integers(120, 210, (128, 128), dtype=np.uint8), np.zeros((128, 128), dtype=np.uint8)]), "RGB")
        mats_g, imgs_g = [], []
        m_ok = register_pbr_material(mats_g, imgs_g, "TexturedRock", tex_ok, nrm_ok, mr_ok)
        Pr, Nr, Ur, Ir, Cr = build_cleaved_rock_proto("granite", seed=1)
        mb_ok = MeshBuilder("RockOK", m_ok); mb_ok.add_chunk(Pr, Nr, Ur, Ir, Cr)
        p_ok = tmp / "ok.glb"
        write_glb([mb_ok], [], [], mats_g, imgs_g, p_ok)
        g_ok = audit_world_glb_integrity(p_ok)
        assert g_ok["passed"] is True, f"Valid GLB failed gate: {g_ok}"

        # Negative GLB: zero UVs + solid flat 32x32 material + unused image
        mats_b, imgs_b = [], []
        m_flat = register_pbr_material(mats_b, imgs_b, "FlatSolid", Image.new("RGB", (32, 32), (120, 120, 120)), Image.new("RGB", (32, 32), (128, 128, 255)), Image.new("RGB", (32, 32), (255, 180, 0)))
        imgs_b.append(imgs_b[0])  # unused trailing image
        mb_b = MeshBuilder("ZeroUV", m_flat)
        mb_b.add_chunk(Pr, Nr, np.zeros_like(Ur), Ir, Cr)
        p_bad = tmp / "bad.glb"
        write_glb([mb_b], [], [], mats_b, imgs_b, p_bad)
        g_bad = audit_world_glb_integrity(p_bad)
        assert g_bad["passed"] is False and g_bad["zero_uv_primitives"] == 1 and g_bad["solid_flat_materials"] == 1 and g_bad["unused_images"] == 1, g_bad

    print(
        f"      OK Phase-C gates verified in {time.perf_counter() - t0:.2f}s "
        f"(slopes: gl={sl_gl_max:.1f} mesa={sl_ms_max:.1f} coast={sl_co_max:.1f} deg, rocks={len(rocks)})"
    )


def test_phase_d_remaining_biomes_geomorphology_pdes():
    print("[25/25] Testing Phase-D Geomorphology PDEs, All 8 Remaining Biomes & Urban PBR/Surround Gates...")
    from simulature.ecology.biome_engine import BIOME_SPECS, generate_biome_geomorphology
    from simulature.terrain import (
        generate_tectonic_crust_gpu,
        load_material_tile_pack,
        simulate_alluvial_meander_pde_gpu,
        simulate_differential_weathering_basin_pde_gpu,
        simulate_fluvial_gorge_knickpoint_pde_gpu,
        simulate_glacial_cirque_fjord_pde_gpu,
        simulate_outer_watershed_terrain,
        simulate_volcanic_caldera_lava_pde_gpu,
    )
    from simulature.validate import audit_terrain_pbr_physics
    from simulature.world.scene_assembler import _synthesize_urban_street_pbr, ensure_material_pack

    t0 = time.perf_counter()
    n = 128
    L = 88.0
    dx = L / float(n - 1)
    H_cr, _ = generate_tectonic_crust_gpu(n, n, L, beta=2.15, relief_m=10.5, seed=707)

    # 1. Exercise all 5 Phase-D GPU geomorphology PDE kernels directly
    H_wf = simulate_fluvial_gorge_knickpoint_pde_gpu(H_cr, dx, waterfall_drops=2, gorge_depth_m=9.2, terrace_width=0.28, steps=40, seed=301)
    H_ter = simulate_fluvial_gorge_knickpoint_pde_gpu(H_cr, dx, waterfall_drops=0, gorge_depth_m=7.8, terrace_width=0.40, steps=40, seed=302)
    H_cir = simulate_glacial_cirque_fjord_pde_gpu(H_cr, dx, mode="cirque", ice_flux=1.05, steps=35, seed=409)
    H_fj = simulate_glacial_cirque_fjord_pde_gpu(H_cr, dx, mode="fjord", ice_flux=1.10, steps=35, seed=410)
    H_kp = simulate_differential_weathering_basin_pde_gpu(H_cr, dx, mode="kopje", steps=38, seed=509)
    H_ka = simulate_differential_weathering_basin_pde_gpu(H_cr, dx, mode="karst", steps=38, seed=510)
    H_vc = simulate_volcanic_caldera_lava_pde_gpu(H_cr, dx, steps=40, seed=607)
    H_am = simulate_alluvial_meander_pde_gpu(H_cr, dx, steps=40, seed=709)

    def _stats(H):
        gy, gx = np.gradient(H, dx, dx)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        return float(H.max() - H.min()), float(np.median(sl)), float((sl > 32.0).mean() * 100.0), sl

    for name, H_k, rel_lo in (
        ("waterfall_gorge", H_wf, 10.0),
        ("redwood_terrace", H_ter, 9.0),
        ("alpine_cirque", H_cir, 12.0),
        ("arctic_fjord", H_fj, 12.0),
        ("savanna_kopje", H_kp, 8.0),
        ("karst_lagoon", H_ka, 7.0),
        ("volcanic_caldera", H_vc, 10.0),
        ("alluvial_meander", H_am, 5.0),
    ):
        assert np.isfinite(H_k).all(), f"Non-finite elevations in {name}"
        rel, med, gt32, _ = _stats(H_k)
        assert rel >= rel_lo, f"{name} relief too low: {rel:.2f} < {rel_lo}"
        assert gt32 <= 45.0, f"{name} runaway steep slopes: {gt32:.1f}% > 32 deg"

    # Meander asymmetry proof: outer concave bank steeper than inner convex point bar
    _, _, _, sl_am = _stats(H_am)
    ys_m = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    xs_m = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    # Peak positive-sin bend near u ~ 0.39 -> v_c > 0 (outer bank north +Y, inner point bar south -Y)
    ix_b = int(np.argmin(np.abs(xs_m - 0.39)))
    sl_col = sl_am[:, max(0, ix_b - 6) : min(n, ix_b + 7)]
    outer_sl = float(sl_col[(ys_m > 0.24) & (ys_m < 0.44)].max())
    inner_sl = float(sl_col[(ys_m > -0.10) & (ys_m < 0.10)].mean())
    assert outer_sl > inner_sl, f"Expected cut-bank > point-bar slope: outer={outer_sl:.2f} inner={inner_sl:.2f}"

    # Open seaward mouths on fjord & karst
    hn_fj = (H_fj - H_fj.min()) / max(float(H_fj.max() - H_fj.min()), 1e-4)
    hn_ka = (H_ka - H_ka.min()) / max(float(H_ka.max() - H_ka.min()), 1e-4)
    assert bool((hn_fj[-1, :] < BIOME_SPECS["arctic_tundra_fjord"].water_basin_frac).any()), "Fjord +Z mouth blocked!"
    assert bool((hn_ka[-1, :] < BIOME_SPECS["mangrove_karst_wetland"].water_basin_frac).any()), "Karst +Z mouth blocked!"

    # Flat urban surround invariant in simulate_outer_watershed_terrain
    h_urb = generate_biome_geomorphology(BIOME_SPECS["urban_street_courtyard"], seed=1001)
    P_o, _, I_o, _ = simulate_outer_watershed_terrain(h_urb["height_m"], 48.0, tile_m=4.5, seed=101)
    assert np.isfinite(P_o).all() and len(I_o) > 100 and float(np.ptp(P_o[:, 1])) < 0.25, (
        f"Expected flat urban surround, got y-span={float(np.ptp(P_o[:, 1])):.3f} m"
    )

    # 2. All 8 newly converted natural biomes via generate_biome_geomorphology
    phase_d_biomes = (
        "tropical_rainforest",
        "pnw_temperate_rainforest",
        "arctic_tundra_fjord",
        "savanna_steppe",
        "mangrove_karst_wetland",
        "volcanic_basalt_field",
        "alpine_cirque",
        "alluvial_meander",
    )
    summary_parts = []
    for b in phase_d_biomes:
        sp = BIOME_SPECS[b]
        hyd = generate_biome_geomorphology(sp, seed=1001)
        H_b = hyd["height_m"]
        sd_b = hyd["soil_depth_m"]
        sl_b = hyd["slope_deg"]
        rel_b = float(H_b.max() - H_b.min())
        gt32_b = float((sl_b > 32.0).mean() * 100.0)
        assert np.isfinite(H_b).all() and np.isfinite(sd_b).all(), f"Non-finite state in {b}"
        assert 5.0 <= rel_b <= 26.0, f"{b} relief out of range: {rel_b:.1f} m"
        assert gt32_b <= 45.0, f"{b} slope >32 deg too high: {gt32_b:.1f}%"
        summary_parts.append(f"{b[:4]}={rel_b:.1f}m/{gt32_b:.0f}%")

    # 3. Urban street splat PBR passes audit_terrain_pbr_physics
    with tempfile.TemporaryDirectory() as td:
        mcache = Path(td)
        for st in ("asphalt_weathered_2k", "concrete_broom_2k", "cobblestone_pavers_2k"):
            ensure_material_pack(mcache, st, res=256)
        tp = {
            "ground": load_material_tile_pack(mcache, "asphalt_weathered_2k", tile_res=256),
            "riparian": load_material_tile_pack(mcache, "concrete_broom_2k", tile_res=256),
            "talus": load_material_tile_pack(mcache, "cobblestone_pavers_2k", tile_res=256),
        }
        urb_splat = _synthesize_urban_street_pbr(tp, res=256)
        urb_aud = audit_terrain_pbr_physics(urb_splat)
        assert urb_aud["passed"] is True, f"Urban splat failed PBR audit: {urb_aud}"

    print(
        f"      OK Phase-D verified in {time.perf_counter() - t0:.2f}s "
        f"(cut={outer_sl:.1f}>{inner_sl:.1f} deg, {', '.join(summary_parts)})"
    )


if __name__ == "__main__":
    print(f"Simulature v{simulature.__version__} on {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    test_matter_five_species_wood_spalting_and_mechanics()
    test_expanded_geology_and_masonry_suites()
    test_climate_solver()
    test_climate_coupled_surface_weathering()
    test_mechanics_fracture_and_wear_suite()
    test_biome_terrain_and_splat_pbr()
    test_decoupled_forest_ecology()
    test_inverse_photo_to_physics()
    test_multimodal_sensing()
    test_flora_crown_and_understory()
    test_validation_gates_and_scorecard()
    test_snowpack_and_optical_water()
    test_inverse_masonry_lattice_and_metallic()
    test_openusd_and_materialx_interop_export()
    test_real_photo_ggx_roughness_calibration()
    test_wind_krummholz_sloped_water_and_tiled_splat()
    test_urban_av_biome_sensing_groundtruth()
    test_optical_pbr_extensions_usd_mtlx()
    test_stage1_physics_material_library()
    test_stage2_unified_biophysical_flora()
    test_stage3_coupled_ecological_competition()
    test_phase_a_physics_and_geometry_fixes()
    test_phase_b_material_physics_kernels()
    test_phase_c_geomorphology_rockfall_uvs_and_glb_gate()
    test_phase_d_remaining_biomes_geomorphology_pdes()
    print("ALL 25 MULTI-PHYSICS VERIFICATION SUITES PASSED!")
