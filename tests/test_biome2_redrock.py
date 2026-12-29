"""Automated Gate 1/2 structural, channel-proof, solver & watertightness tests for Biome #2 (Red-Rock Canyon)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simulature.biomes.redrock import (
    build_redrock_canyon_world,
    solve_redrock_canyon_world,
    synth_arroyo_desert_cobbles,
    synth_desert_foliage_atlas,
    synth_desert_wind_sand,
    synth_navajo_sandstone_strata,
    synth_utah_juniper_bark,
)
from simulature.biomes.redrock.canyon_builder import (
    build_stratified_sandstone_rock_mesh,
    build_utah_juniper_geometry,
)


def test_biome2_redrock_materials_and_botanical_channel_proofs(tmp_path: Path) -> None:
    """Verify all 4 Biome #2 GPU PBR packs + desert botanical atlas pass MatSynth/BotSynth invariants."""
    for fn, sd in [
        (synth_navajo_sandstone_strata, 601),
        (synth_desert_wind_sand, 602),
        (synth_arroyo_desert_cobbles, 603),
        (synth_utah_juniper_bark, 604),
    ]:
        pk = fn(out_dir=tmp_path, res=512, seed=sd)
        a = pk.audit
        assert a["finite"] is True
        assert a["normal_unit_err"] <= 0.02
        assert a["toroidal_seam_ratio"] <= 1.8
        assert 0.03 <= a["albedo_lin_mean"] <= 0.50

    bp = synth_desert_foliage_atlas(out_dir=tmp_path, res=512, seed=605)
    assert bp.audit["finite"] is True
    assert 0.12 <= bp.audit["alpha_coverage"] <= 0.75
    assert bp.audit["normal_nz_min"] >= 0.25


def test_biome2_watertight_rocks_and_utah_juniper() -> None:
    """Verify stratified Navajo sandstone slabs/boulders and twisted 3D Utah Junipers have 0 open edges."""
    for v in range(3):
        _, oe_s = build_stratified_sandstone_rock_mesh(v, is_slab=True, seed=202)
        _, oe_b = build_stratified_sandstone_rock_mesh(v, is_slab=False, seed=252)
        assert oe_s == 0, f"Sandstone slab v{v} must be watertight"
        assert oe_b == 0, f"Sandstone boulder v{v} must be watertight"
    _, _, jm = build_utah_juniper_geometry(seed=701)
    assert jm["wood_open_edges"] == 0, "Utah Juniper wooden skeleton must be watertight"
    assert jm["foliage_tris"] >= 100


def test_biome2_coupled_canyon_solver_seam_and_ecology() -> None:
    """Verify coupled GPU Red-Rock canyon solver produces finite fields, C1 mesa stitch & dry juniper placement."""
    st = solve_redrock_canyon_world(seed=202, valley_n=256, horizon_n=256)
    for arr in (st.elev_m, st.water_y_m, st.water_depth_m, st.moisture, st.horizon_elev_m):
        assert np.isfinite(arr).all()
    assert st.metrics["mesa_peak_m"] >= 180.0
    assert len(st.junipers) >= 120
    assert len(st.sagebrush) >= 150
    assert len(st.reeds) >= 200
    for j in st.junipers:
        wd = float(st.sample_field(st.water_depth_m, float(j["x"]), float(j["z"])))
        assert wd <= 0.05, f"Juniper {j['name']} planted inside oasis water (depth={wd:.2f}m)"

    # Verify valley-to-horizon C1 perimeter stitch (< 0.5 m median)
    edge = np.linspace(-124.0, 124.0, 64, dtype=np.float32)
    ex = np.concatenate([edge, edge, np.full_like(edge, -124.0), np.full_like(edge, 124.0)])
    ez = np.concatenate([np.full_like(edge, -124.0), np.full_like(edge, 124.0), edge, edge])
    ev = st.sample_field(st.elev_m, ex, ez)
    eh = st.sample_field(st.horizon_elev_m, ex, ez, size_m=st.horizon_size_m)
    assert float(np.median(np.abs(ev - eh))) <= 0.50
