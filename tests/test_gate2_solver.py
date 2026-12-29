"""Gate 2 Solver Stage Automated Verification Suite (Coupled GPU World Solver + Micro-Kit + Metric Root UVs)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from simulature.foundry.botanical_synth import (
    synth_creek_riffle_foam_atlas,
    synth_moss_oxalis_tuft_atlas,
)
from simulature.foundry.gltf_pack import count_open_boundary_edges
from simulature.foundry.micro_kit import (
    build_3d_moss_oxalis_tuft_mesh,
    build_bracket_fungi_mesh,
    build_distant_ridge_conifer_mesh,
    build_hero_3d_sword_fern_mesh,
    build_peeled_bark_slab_mesh,
)
from simulature.foundry.pine_sculpt import (
    _build_old_growth_ponderosa_geometry,
    _compute_flow_aligned_tree_uvs,
    build_dead_conifer_snag_geometry,
    build_gnarled_alpine_pine_geometry,
    build_sierra_fir_geometry,
)
from simulature.sim.sierra_world_solver import (
    solve_sierra_valley_world,
    valley_creek_center_x,
    valley_creek_water_y,
)


def test_micro_kit_watertight_and_foliage_winding() -> None:
    """Verify every Gate 2 solid micro-kit mesh is strictly watertight (0 open edges) and every foliage card faces outward."""
    for v in range(2):
        stems, pinnae = build_hero_3d_sword_fern_mesh(0, 1, seed=101, variant=v)
        assert count_open_boundary_edges(stems.positions, stems.indices) == 0, "Hero 3D fern stems must be watertight"
        assert len(pinnae.indices) // 3 >= 1200, "Hero 3D fern must have true multi-pinna 3D geometry"
        # Every foliage pinna triangle must have dot(geomN, vertN) >= 0 (no backface shading inversion!)
        tm = pinnae.indices.reshape(-1, 3)
        fn = np.cross(pinnae.positions[tm[:, 1]] - pinnae.positions[tm[:, 0]], pinnae.positions[tm[:, 2]] - pinnae.positions[tm[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
        vn = pinnae.normals[tm[:, 0]] + pinnae.normals[tm[:, 1]] + pinnae.normals[tm[:, 2]]
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
        assert float(np.sum(fn * vn, axis=1).min()) >= -1e-4

    for with_ox in (False, True):
        tuft = build_3d_moss_oxalis_tuft_mesh(0, seed=101, variant=0, with_oxalis=with_ox)
        tm = tuft.indices.reshape(-1, 3)
        fn = np.cross(tuft.positions[tm[:, 1]] - tuft.positions[tm[:, 0]], tuft.positions[tm[:, 2]] - tuft.positions[tm[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
        vn = tuft.normals[tm[:, 0]] + tuft.normals[tm[:, 1]] + tuft.normals[tm[:, 2]]
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
        assert float(np.sum(fn * vn, axis=1).min()) >= -1e-4

    for v in range(3):
        slab = build_peeled_bark_slab_mesh(v, material_index=0, seed=101)
        assert count_open_boundary_edges(slab.positions, slab.indices) == 0, "Peeled bark slab must be watertight"

    fungi = build_bracket_fungi_mesh(material_index=0, seed=101)
    assert count_open_boundary_edges(fungi.positions, fungi.indices) == 0, "Bracket fungi must be watertight"

    ridge = build_distant_ridge_conifer_mesh(material_index=0, seed=101)
    assert len(ridge.indices) // 3 == 18, "Distant ridge conifer should stay ultra-lean (18 tris)"


def test_metric_root_uvs_prevent_outer_root_stretch() -> None:
    """Verify _compute_flow_aligned_tree_uvs with root_splines_yup gives ~1:1 metric bark scale on horizontal roots."""
    # Construct a synthetic horizontal cylinder root extending from x=0.5..3.0m along +X at y=0.25m, radius=0.14m
    n_u, n_v = 12, 16
    xs = np.linspace(0.5, 3.0, n_v, dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False, dtype=np.float32)
    pts, nrms = [], []
    rad = 0.14
    for x in xs:
        for a in angs:
            ny, nz = math.sin(a), math.cos(a)
            pts.append([x, 0.25 + rad * ny, rad * nz])
            nrms.append([0.0, ny, nz])
    pos = np.asarray(pts, dtype=np.float32)
    nrm = np.asarray(nrms, dtype=np.float32)
    tris = []
    for iv in range(n_v - 1):
        for iu in range(n_u):
            inext = (iu + 1) % n_u
            a = iv * n_u + iu; b = iv * n_u + inext; c = (iv + 1) * n_u + iu; d = (iv + 1) * n_u + inext
            tris.extend([a, c, d, a, d, b])
    idx = np.asarray(tris, dtype=np.uint32)
    spline = [[[float(x), 0.25, 0.0, rad] for x in np.linspace(0.3, 3.1, 10)]]

    p_out, _, uv_out, i_out = _compute_flow_aligned_tree_uvs(pos, nrm, idx, dbh_m=0.86, root_splines_yup=spline)
    assert np.isfinite(uv_out).all()
    # Measure UV stretch ratio on outer root top triangles (x > 1.8m, y > 0.30m):
    # Without metric root UVs, dU/dZ shrinks by 4x-6x on outer roots -> massive sideways bark stretch!
    tm = i_out.reshape(-1, 3)
    top_u_rates = []
    for t in tm:
        p0, p1, p2 = p_out[t[0]], p_out[t[1]], p_out[t[2]]
        if min(p0[0], p1[0], p2[0]) > 1.8 and min(p0[1], p1[1], p2[1]) > 0.32:
            # Circumferential edge (mostly Z) vs UV delta U
            for (pa, pb, ua, ub) in [(p0, p1, uv_out[t[0]], uv_out[t[1]]), (p1, p2, uv_out[t[1]], uv_out[t[2]])]:
                dz = abs(float(pb[2] - pa[2]))
                dx = abs(float(pb[0] - pa[0]))
                if dz > 0.02 and dx < 0.01:
                    top_u_rates.append(abs(float(ub[0] - ua[0])) / dz)
    assert top_u_rates, "Expected outer-root top circumferential edges"
    med_rate = float(np.median(top_u_rates))
    # Target ~1.0 / 0.96 = 1.04 UV units per meter (within 0.65..1.55 guarantees crisp non-stretched bark!)
    assert 0.65 <= med_rate <= 1.55, f"Outer root U rate={med_rate:.3f} UV/m drifted off 1:1 metric scale!"


def test_gate2_botanical_moss_and_foam_atlases(tmp_path: Path) -> None:
    """Verify new Gate 2 moss/oxalis tuft and aerated whitewater foam GPU atlases pass strict channel proofs."""
    pk_m = synth_moss_oxalis_tuft_atlas(tmp_path, res=512, seed=305)
    assert pk_m.audit["finite"]
    assert 0.12 <= pk_m.audit["alpha_coverage"] <= 0.65
    assert pk_m.audit["normal_nz_min"] >= 0.25
    assert pk_m.audit["normal_unit_err"] < 0.03

    pk_f = synth_creek_riffle_foam_atlas(tmp_path, res=512, seed=306)
    assert pk_f.audit["finite"]
    assert 0.12 <= pk_f.audit["alpha_coverage"] <= 0.70
    assert pk_f.audit["albedo_lin_mean"] >= 0.55, "Whitewater foam should be bright aerated snowmelt froth"


def test_coupled_sierra_world_solver_invariants(tmp_path: Path) -> None:
    """Verify coupled GPU Sierra Valley solver fields, C1 horizon stitch, foam wakes & collision-free fern placement."""
    # Provide realistic root splines matching hero pine so root_sdf is tested strictly!
    mock_splines = [
        [[0.0, 0.4, 0.0, 0.22], [1.1, 0.1, 0.4, 0.14], [2.4, -0.1, 0.9, 0.08]],
        [[0.0, 0.4, 0.0, 0.22], [-0.9, 0.15, 1.1, 0.15], [-1.9, -0.1, 2.2, 0.08]],
    ]
    diag = tmp_path / "solver_diag.png"
    state = solve_sierra_valley_world(
        root_splines_yup=mock_splines,
        seed=101,
        valley_size_m=256.0,
        valley_n=256,
        horizon_size_m=2048.0,
        horizon_n=192,
        diagnostic_sheet_path=diag,
    )
    assert diag.exists() and diag.stat().st_size > 10_000
    for name, arr in [
        ("elev_m", state.elev_m), ("water_y_m", state.water_y_m), ("water_depth_m", state.water_depth_m),
        ("foam_field", state.foam_field), ("moisture", state.moisture), ("canopy_shade", state.canopy_shade),
        ("bryophyte_vit", state.bryophyte_vit), ("horizon_elev_m", state.horizon_elev_m),
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values in solver field {name}"

    # 1. Glaciated Sierra Nevada mountain horizon rises dramatically above valley floor!
    assert float(state.horizon_elev_m.max()) >= 180.0
    assert float(state.horizon_snow_mask.max()) >= 0.35

    # 2. Flowing downhill snowmelt creek slope (upstream z=-80m is strictly higher than downstream z=+80m!)
    assert valley_creek_water_y(-80.0) > valley_creek_water_y(80.0) + 1.5

    # 3. C1 horizon stitching continuity at the 256 m valley perimeter (max |x| or |z| == 124 m)
    pts_edge = np.linspace(-110.0, 110.0, 25, dtype=np.float32)
    for x_e, z_e in [(pts_edge, np.full_like(pts_edge, -124.0)), (np.full_like(pts_edge, 124.0), pts_edge)]:
        hv = state.sample_field(state.elev_m, x_e, z_e)
        hh = state.sample_field(state.horizon_elev_m, x_e, z_e, size_m=state.horizon_size_m)
        diff = np.abs(hv - hh)
        assert float(np.median(diff)) < 0.45, f"Valley-to-horizon median stitch error too large ({np.median(diff):.2f}m)!"
        assert float(np.max(diff)) < 2.25, f"Valley-to-horizon max stitch error too large ({np.max(diff):.2f}m)!"

    # 4. Advected whitewater foam must actively form around boulders WITHOUT blanketing 100% of the stream!
    assert float(state.foam_field.max()) >= 0.45
    assert 0.04 <= state.metrics["foam_active_pct"] <= 0.55

    # 5. STRICT COLLISION-FREE PLACEMENT: zero hero 3D ferns clipping inside hero root_sdf or rock_sdf!
    assert len(state.hero_3d_ferns) >= 16
    for f in state.hero_3d_ferns:
        rs = state.sample_field(state.root_sdf_m, f["x"], f["z"])
        ks = state.sample_field(state.rock_sdf_m, f["x"], f["z"])
        assert rs >= 0.38, f"Hero 3D fern at ({f['x']:.2f},{f['z']:.2f}) clips root (root_sdf={rs:.2f}m)!"
        assert ks >= 0.34, f"Hero 3D fern at ({f['x']:.2f},{f['z']:.2f}) clips rock (rock_sdf={ks:.2f}m)!"

    # 6. Open sunlit riparian corridor (no valley trees planted inside active water!)
    for t in state.valley_trees:
        wd = state.sample_field(state.water_depth_m, t["x"], t["z"])
        assert wd <= 0.05, f"Valley tree {t['name']} planted inside creek water (depth={wd:.2f}m)!"

    # 7. Ecological abundance sanity + mixed species / standing dead snags
    assert len(state.moss_tufts) >= 80
    assert len(state.surface_litter) >= 60
    assert len(state.ridge_trees) >= 150
    assert any(t["arch"] == 4 for t in state.valley_trees), "Expected tall Sierra Fir conifers in valley stand"
    assert any(t["arch"] >= 6 for t in state.valley_trees), "Expected weathered standing dead snags in valley stand"


def test_mixed_species_conifers_and_dead_snags_watertight() -> None:
    """Verify new Sierra Fir, Gnarled Alpine Pine, Dead Snags, and lean LOD1 conifers are 100% watertight."""
    for lod1 in (False, True):
        pw, pf, pm = _build_old_growth_ponderosa_geometry(seed=101, lod1=lod1)
        assert pm["wood_open_edges"] == 0
        if lod1:
            assert (len(pw.indices) + len(pf.indices)) // 3 < 15000

        fw, ff, fm = build_sierra_fir_geometry(seed=301, lod1=lod1)
        assert fm["wood_open_edges"] == 0
        assert len(ff.indices) > 0

        gw, gf, gm = build_gnarled_alpine_pine_geometry(seed=401, lod1=lod1)
        assert gm["wood_open_edges"] == 0
        assert len(gf.indices) > 0

    sw, sm = build_dead_conifer_snag_geometry(seed=501)
    assert sm["wood_open_edges"] == 0
    assert sm["wood_tris"] >= 400
