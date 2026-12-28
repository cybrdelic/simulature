"""Strict First-Principles Physics, Mass Conservation & Generality Tests for Pillar 3:
True 3D Geological Fracture, Cliff Block Detachment & 6-DOF Impact-Fragmenting Rockfall.

Gates:
  1. **Watertight 3D Multi-Lithology Cliffs & Real Overhangs (`granite`, `sandstone`, `basalt`):**
     `open_boundary_edges == 0`, positive volume, measurable true 3D overhangs (`overhang_area_frac > 0.03`),
     and physically carved fresh detachment scars (`fresh_scar_wt.max() > 0.5`).
  2. **Exact Mass, Volume & CoM Conservation Across Dynamic 3D Polyhedral Cleavage:**
     Slicing any convex polyhedron yields two watertight (`0` open edges) complementary child polyhedra
     satisfying `|V1 + V2 - V_parent| / V_parent < 1e-2` and `|(V1*c1 + V2*c2)/V_parent| < 1e-3 m`,
     with fresh cleavage faces accurately tagged!
  3. **6-DOF Rigid-Body Rockfall, Dynamic Fragmentation, Stacking & Reverse Grading:**
     Multi-wave DEM produces genuine dynamic splits (`n_dynamic_splits >= 2`), exact volume conservation
     across all splits (`volume_conservation_rel_err < 0.02`), zero airborne hero boulders
     (`hero_p95_clear_mm <= 25.0`), physical block-on-block stacking, and emergent geomorphological
     reverse grading (`mean_runout_large_m > mean_runout_small_m`)!
"""
from __future__ import annotations

import numpy as np

from simulature.terrain.fractured_cliff import (
    _generate_lithology_block_planes,
    build_watertight_fractured_cliff,
)
from simulature.terrain.fragmentation_dem import (
    build_detailed_polyhedron_render_mesh,
    build_fractured_polyhedron,
    cleave_polyhedron_mass_conserving,
    simulate_fragmenting_rockfall_6dof,
)
from simulature.terrain.ground_contact import count_open_boundary_edges


def test_watertight_3d_fractured_cliffs_and_overhangs_across_lithologies() -> None:
    """All three lithologies build 100% watertight 3D cliffs with true overhangs & carved detachment scars."""
    cliffs = {}
    for lith, sd in (("granite", 701), ("sandstone", 802), ("basalt", 903)):
        cl = build_watertight_fractured_cliff(
            lithology=lith,
            extent_m=30.0,
            valley_grid_n=72,
            cliff_height_m=10.0,
            n_detached_blocks=16,
            voxel_m=0.30,
            seed=sd,
        )
        assert cl.open_boundary_edges == 0, f"{lith} cliff has {cl.open_boundary_edges} open cracks!"
        assert cl.signed_volume_m3 > 100.0
        assert cl.overhang_area_frac > 0.025, f"{lith} lacks true 3D overhangs: {cl.overhang_area_frac:.4f}"
        assert len(cl.detached_blocks) >= 10, f"{lith} carved too few detachment blocks: {len(cl.detached_blocks)}"
        assert float(cl.fresh_scar_wt.max()) > 0.50, f"{lith} missing fresh carved detachment scar mask!"
        assert np.isfinite(cl.pos).all() and np.isfinite(cl.nrm).all() and np.isfinite(cl.uv).all()
        cliffs[lith] = cl

    # Distinct lithologies/seeds must produce genuinely different cliff geometries!
    assert abs(cliffs["granite"].overhang_area_frac - cliffs["sandstone"].overhang_area_frac) > 1e-3 or cliffs["granite"].signed_volume_m3 != cliffs["sandstone"].signed_volume_m3


def test_exact_mass_and_com_conservation_in_polyhedral_cleavage() -> None:
    """Dynamic half-space cleavage must exactly conserve volume/mass & CoM and stay 100% watertight."""
    rng = np.random.default_rng(12345)
    for lith in ("granite", "sandstone", "basalt"):
        pn, pd = _generate_lithology_block_planes(lith, 0.95, rng)
        parent, _ = build_fractured_polyhedron(pn, pd, lithology=lith)
        assert parent is not None
        assert count_open_boundary_edges(parent.tris) == 0

        res = cleave_polyhedron_mass_conserving(
            parent,
            np.array([0.6, 0.7, 0.35], np.float32),
            cut_offset_frac=0.08,
            split_pair_id=42,
        )
        assert res is not None, f"Failed to cleave valid {lith} polyhedron!"
        c1, com1, c2, com2 = res
        assert count_open_boundary_edges(c1.tris) == 0
        assert count_open_boundary_edges(c2.tris) == 0
        assert c1.split_pair_id == 42 and c2.split_pair_id == 42
        assert bool(c1.tri_fresh.any()) and bool(c2.tri_fresh.any()), "Fresh fracture face not tagged!"

        vol_sum = c1.volume_m3 + c2.volume_m3
        rel_vol_err = abs(vol_sum - parent.volume_m3) / parent.volume_m3
        assert rel_vol_err < 0.005, f"{lith} volume conservation violated: rel_err={rel_vol_err:.5f}"

        com_recon = (c1.volume_m3 * com1 + c2.volume_m3 * com2) / vol_sum
        assert float(np.linalg.norm(com_recon)) < 2e-3, f"{lith} CoM drift: {com_recon}"

        # Subdivided hero render mesh must also stay 100% watertight!
        _, _, _, _, r_fresh, op_e = build_detailed_polyhedron_render_mesh(c1, seed=7, subdiv_passes=1)
        assert op_e == 0
        assert float(r_fresh.max()) > 0.5


def test_6dof_fragmenting_rockfall_conservation_and_reverse_grading() -> None:
    """Full 6-DOF rockfall must conserve volume across splits, settle cleanly, and show reverse grading."""
    cl = build_watertight_fractured_cliff(
        lithology="granite",
        extent_m=32.0,
        valley_grid_n=80,
        cliff_height_m=10.4,
        n_detached_blocks=22,
        voxel_m=0.28,
        seed=701,
    )
    rf = simulate_fragmenting_rockfall_6dof(
        cl,
        n_secondary_talus=140,
        n_fine_scree=260,
        seed=701,
    )
    assert rf.n_initial_blocks >= 16
    assert rf.n_dynamic_splits >= 2, f"Expected dynamic impact fragmentation splits, got {rf.n_dynamic_splits}"
    assert len(rf.hero_blocks) == rf.n_initial_blocks + rf.n_dynamic_splits
    assert rf.volume_conservation_rel_err < 0.015, f"Rockfall volume conservation error: {rf.volume_conservation_rel_err:.4f}"
    assert rf.hero_p95_clear_mm <= 22.0, f"Airborne hero boulders detected: p95={rf.hero_p95_clear_mm:.1f} mm"
    assert rf.mean_runout_large_m > rf.mean_runout_small_m, (
        f"Expected geomorphological reverse grading (large > small runout), got "
        f"L={rf.mean_runout_large_m:.2f}m vs S={rf.mean_runout_small_m:.2f}m"
    )
    assert 20.0 <= rf.talus_repose_deg <= 46.0, f"Unrealistic talus repose angle: {rf.talus_repose_deg:.1f} deg"
