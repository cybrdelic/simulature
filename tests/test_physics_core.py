"""Automated unit tests for Simulature's First-Principles GPU/Numba Physics Core (`simulature/physics/`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from simulature.physics import (
    UTAH_JUNIPER_GENOME,
    build_3d_cathedral_mesa,
    build_3d_sentinel_butte,
    build_abraded_river_stone_mesh,
    build_emergent_utah_juniper,
    build_fractured_talus_block,
    build_sedimentary_bedrock_shelf,
    build_wingate_cliff_massif,
    extract_dual_contour_mesh,
    grow_emergent_tree,
    synth_continuum_juniper_bark_pbr,
    synth_stratigraphic_sandstone_pbr,
)


def test_qef_dual_contouring_preserves_sharp_90deg_box_corners() -> None:
    """Verify GPU QEF Dual Contouring snaps cleanly onto 90-deg box corners with 0 open edges."""
    n = 36
    lo, hi = -1.6, 1.6
    s = (hi - lo) / float(n - 1)
    ax = torch.linspace(lo, hi, n)
    Z3, Y3, X3 = torch.meshgrid(ax, ax, ax, indexing="ij")
    # Exact sharp unit cube [-0.85, +0.85]^3
    h = 0.85
    phi = torch.maximum(torch.maximum(X3.abs() - h, Y3.abs() - h), Z3.abs() - h)

    dc = extract_dual_contour_mesh(phi, (lo, lo, lo), (s, s, s), crease_deg=35.0)
    assert dc.open_boundary_edges == 0, "QEF Dual Contouring must be watertight"
    assert dc.signed_volume_m3 > 4.0, f"Unexpected cube volume {dc.signed_volume_m3}"
    # Verify sharp corner preservation: max vertex coord approaches 0.85 closely (unlike VDB/Marching-Cubes rounding!)
    corner_dist = float(np.linalg.norm(dc.watertight_pos, axis=1).max())
    exact_corner = math.sqrt(3.0) * h
    assert abs(corner_dist - exact_corner) < 0.08, f"Corner melted: {corner_dist:.3f} vs {exact_corner:.3f}"


def test_stratigraphic_cliff_detachment_and_3d_mesas_watertight() -> None:
    """Verify Wingate cliffs, grounded bedrock shelves, talus & 3D Cathedral Mesa/Butte have 0 open edges."""
    cm, oe_c, det = build_wingate_cliff_massif(0, seed=202, grid_res=(64, 72, 52))
    assert oe_c == 0 and len(det) >= 3
    sh, oe_s = build_sedimentary_bedrock_shelf(0, seed=202, grid_res=(64, 40, 64))
    assert oe_s == 0
    tb, oe_t = build_fractured_talus_block(0, seed=202, grid_res=48)
    assert oe_t == 0
    mesa, oe_m = build_3d_cathedral_mesa(seed=202, grid_res=(72, 56, 60))
    assert oe_m == 0 and len(mesa.indices) // 3 > 1000
    butte, oe_b = build_3d_sentinel_butte(seed=202, grid_res=(60, 72, 56))
    assert oe_b == 0 and len(butte.indices) // 3 > 1000


def test_bloore_domokos_river_stone_and_continuum_pbr(tmp_path: Path) -> None:
    """Verify Bloore-Domokos river stone abrasion & Xia-Hutchinson / stratigraphic PBR invariants."""
    st_mesh, oe = build_abraded_river_stone_mesh(0, seed=202, abrasion=0.72)
    assert oe == 0 and np.isfinite(st_mesh.positions).all()

    for fn, sd in [(synth_continuum_juniper_bark_pbr, 604), (synth_stratigraphic_sandstone_pbr, 601)]:
        pk = fn(out_dir=tmp_path, res=512, seed=sd)
        a = pk.audit
        assert a["finite"] is True
        assert a["normal_unit_err"] <= 0.02
        assert a["toroidal_seam_ratio"] <= 1.85


def test_emergent_borchert_honda_utah_juniper() -> None:
    """Verify multi-year 17-ray Beer-Lambert Borchert-Honda juniper grows multi-order branches & 0 open edges."""
    skel = grow_emergent_tree(UTAH_JUNIPER_GENOME, years=48, seed=701, cliff_shade_x=-2.1)
    assert skel.metrics["nodes"] >= 60
    assert skel.metrics["ord_counts"][1] >= 4
    assert skel.metrics["ord_counts"][2] >= 6
    # Cliff shade on -X must drive phototropic crown center toward +X!
    assert float(skel.pos[:, 0].mean()) > 0.05

    wm, fm, m = build_emergent_utah_juniper(seed=701, target_height_m=5.2)
    assert m["wood_open_edges"] == 0
    assert m["foliage_tris"] >= 400
    assert np.isfinite(wm.positions).all() and np.isfinite(fm.positions).all()


import math  # noqa: E402
