"""Automated verification suite for SamG-inspired Spatial, Terrain-Edge, UV/Repetition & Tile-Diff QA."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from simulature.foundry.gltf_pack import count_open_boundary_edges
from simulature.foundry.micro_kit import (
    build_fallen_windthrow_trunk_mesh,
    build_hero_3d_creek_dogwood_mesh,
    build_hero_3d_sedge_tussock_mesh,
    build_hero_3d_sword_fern_mesh,
    build_splintered_stump_mesh,
)
from simulature.qa.spatial_audit import (
    analyze_terrain_sharp_edges,
    audit_mesh_uv_stretch,
    audit_repetition_and_clustering,
    compare_render_vs_reference_tiles,
    render_samg_spatial_audit_sheet,
    scan_50cm_coverage_grid,
)
from simulature.sim.sierra_world_solver import solve_sierra_valley_world


def test_windthrow_and_multi_archetype_variety_watertight() -> None:
    """Verify new fallen windthrow bridge, leaning trunk, splintered stump & 4x/5x foreground botanical archetypes."""
    bridge = build_fallen_windthrow_trunk_mesh(
        np.array([-2.5, 0.4, -5.0]), np.array([4.5, 0.3, -8.5]),
        r0=0.34, r1=0.20, material_index=0, with_rootball=True, with_broken_boughs=True,
    )
    assert count_open_boundary_edges(bridge.positions, bridge.indices) == 0
    assert len(bridge.indices) // 3 >= 1500

    stump = build_splintered_stump_mesh(1.5, 0.33, material_index=0)
    assert count_open_boundary_edges(stump.positions, stump.indices) == 0

    for v in range(4):
        st, fr = build_hero_3d_sword_fern_mesh(0, 1, seed=101, variant=v)
        assert count_open_boundary_edges(st.positions, st.indices) == 0
        assert len(fr.indices) // 3 >= 900

    for v in range(5):
        sg = build_hero_3d_sedge_tussock_mesh(0, seed=101, variant=v)
        assert sg.colors is not None and len(sg.indices) // 3 >= 800

    for v in range(4):
        ds, dl = build_hero_3d_creek_dogwood_mesh(0, 1, seed=101, variant=v)
        assert count_open_boundary_edges(ds.positions, ds.indices) == 0
        assert dl.colors is not None


def test_samg_spatial_audit_and_tile_diff_suite(tmp_path: Path) -> None:
    """Verify 50cm coverage scanner, terrain sharp-edge heatmaps, UV stretch, clustering R, and 4x3 tile-diff sheet."""
    state = solve_sierra_valley_world(
        root_splines_yup=[[[0.0, 0.4, 0.0, 0.22], [1.4, 0.1, 0.5, 0.12]]],
        seed=101, valley_size_m=256.0, valley_n=256, horizon_size_m=2048.0, horizon_n=192,
    )
    cov = scan_50cm_coverage_grid(state)
    assert cov["dry_frustum_cells"] > 100
    assert cov["coverage_pct_fg_14m"] >= 60.0

    edges = analyze_terrain_sharp_edges(state)
    assert edges["valley_horizon_seam_median_m"] < 0.45
    assert edges["valley"]["p95_slope_deg"] > 5.0
    assert edges["horizon"]["p95_slope_deg"] > 10.0

    bridge = build_fallen_windthrow_trunk_mesh(
        np.array([0.0, 0.0, 0.0]), np.array([5.0, 0.0, 0.0]),
        r0=0.30, r1=0.20, material_index=0, with_rootball=False, with_broken_boughs=False,
    )
    uv = audit_mesh_uv_stretch([bridge])
    assert uv["meshes_audited"] == 1
    assert uv["flagged_uv_stretch"] == []

    rep = audit_repetition_and_clustering(state)
    # Thomas ecological clustering should produce R < 0.90 (genuinely clumped rather than uniform grid!)
    assert rep["clark_evans_R_ferns"] < 0.90

    hm_out = tmp_path / "samg_spatial_heatmap.png"
    render_samg_spatial_audit_sheet(cov, edges, rep, hm_out)
    assert hm_out.exists() and hm_out.stat().st_size > 15_000

    # Verify 4x3 Tile-by-Tile Reference-vs-Render Visual Diff detects known lighting/contrast shift cleanly!
    ren_p = tmp_path / "ren.png"
    ref_p = tmp_path / "ref.png"
    rng = np.random.default_rng(7)
    base = np.clip(rng.normal(0.45, 0.14, (360, 640, 3)), 0.02, 0.98)
    Image.fromarray((base * 255).astype(np.uint8)).save(ref_p)
    ren_arr = base.copy()
    ren_arr[:120, :160] *= 0.15  # Make Tile A1 deliberately crushed dark!
    Image.fromarray((ren_arr * 255).astype(np.uint8)).save(ren_p)

    td_sheet = tmp_path / "tile_diff.png"
    td = compare_render_vs_reference_tiles(ren_p, ref_p, td_sheet)
    assert td_sheet.exists() and td_sheet.stat().st_size > 15_000
    assert td["worst_tiles"][0]["tile"] == "A1"
    assert "TOO_DARK" in td["worst_tiles"][0]["issues"]
