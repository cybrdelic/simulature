"""Gate 1 Foundry structural, watertightness, and glTF 2.0 round-trip invariants."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from simulature.foundry.botanical_synth import (
    synth_creek_dogwood_atlas,
    synth_sword_fern_atlas,
)
from simulature.foundry.creekbank_patch import (
    _build_creek_shrub_mesh,
    _build_creekbank_terrain_mesh,
    _build_deadwood_branch_mesh,
    _build_fallen_pinecone_mesh,
    _build_fern_rosette_mesh,
    _build_nurse_log_mesh,
    _build_sedge_tussock_mesh,
    _build_tumbled_cobble_mesh,
    _compute_root_heave_offset,
    eval_creekbank_height,
)
from simulature.foundry.gltf_pack import (
    MeshAsset,
    MeshInstance,
    PBRMaterialSpec,
    count_open_boundary_edges,
    load_glb_kit,
    write_glb,
)
from simulature.foundry.material_synth import synth_bryophyte_moss, synth_sierra_granodiorite
from simulature.foundry.pine_sculpt import (
    _add_watertight_bark_tube,
    _build_old_growth_ponderosa_geometry,
    _compute_flow_aligned_tree_uvs,
    _MeshBuilder,
)


def _assert_mesh_valid(mesh: MeshAsset) -> None:
    assert len(mesh.positions) > 0
    assert len(mesh.indices) > 0 and len(mesh.indices) % 3 == 0
    assert np.all(np.isfinite(mesh.positions))
    assert np.all(np.isfinite(mesh.normals))
    assert np.all(np.isfinite(mesh.uvs))
    n_lens = np.linalg.norm(mesh.normals, axis=1)
    assert np.all((n_lens > 0.95) & (n_lens < 1.05)), f"Non-unit normals in {mesh.name}"
    assert int(mesh.indices.max()) < len(mesh.positions)


def test_ponderosa_pine_skeleton_watertight_and_grounded() -> None:
    wood, foliage, metrics = _build_old_growth_ponderosa_geometry(seed=101, height_m=18.5, dbh_m=0.88)
    _assert_mesh_valid(wood)
    _assert_mesh_valid(foliage)
    assert metrics["wood_open_edges"] == 0, "Ponderosa pine woody skeleton must be strictly watertight!"
    # Root collar extends below y=0 so sloped terrain seating never floats
    assert float(wood.positions[:, 1].min()) <= -0.35
    assert 16.5 <= metrics["height_m"] <= 21.5
    assert 4.0 <= metrics["crown_width_m"] <= 13.5

    # Verify terrain-grown roots conform to a sloped hill while remaining strictly watertight
    slope_fn = lambda wx, wz: 0.25 * wx - 0.15 * wz + 1.0
    wood_g, _, m_g = _build_old_growth_ponderosa_geometry(
        seed=101,
        height_m=17.5,
        dbh_m=0.84,
        terrain_fn=slope_fn,
        world_origin_xz=(0.0, 0.0),
        base_y=1.0,
        base_lean_xz=(0.35, 0.15),
    )
    _assert_mesh_valid(wood_g)
    assert m_g["wood_open_edges"] == 0
    assert wood_g.colors is not None and wood_g.colors.shape == (len(wood_g.positions), 4)
    # Roots radiate outward > 1.5 m across the sloped bank
    radial_dist = np.hypot(wood_g.positions[:, 0], wood_g.positions[:, 2])
    low_verts = wood_g.positions[:, 1] < 1.2
    assert float(radial_dist[low_verts].max()) > 1.5


def test_creekbank_cobbles_and_nurse_log_watertight() -> None:
    for v in range(3):
        cob = _build_tumbled_cobble_mesh(v, material_index=0, seed=101)
        _assert_mesh_valid(cob)
        assert count_open_boundary_edges(cob.positions, cob.indices) == 0

    log = _build_nurse_log_mesh(
        np.array([-2.5, 0.0, 1.1], dtype=np.float64),
        np.array([0.4, 0.0, 1.8], dtype=np.float64),
        r0=0.22,
        r1=0.16,
        material_index=0,
        seed=101,
    )
    _assert_mesh_valid(log)
    assert count_open_boundary_edges(log.positions, log.indices) == 0

    for v in range(3):
        dw = _build_deadwood_branch_mesh(v, material_index=0, seed=101)
        _assert_mesh_valid(dw)
        assert count_open_boundary_edges(dw.positions, dw.indices) == 0

    shrub = _build_creek_shrub_mesh(material_index=0, seed=101)
    _assert_mesh_valid(shrub)
    for fm, min_mean in (
        (shrub, 0.50),
        (_build_fern_rosette_mesh(material_index=0, seed=101), 0.70),
        (_build_sedge_tussock_mesh(material_index=0, seed=101), 0.12),
    ):
        _assert_mesh_valid(fm)
        tm = fm.indices.reshape(-1, 3)
        fn = np.cross(fm.positions[tm[:, 1]] - fm.positions[tm[:, 0]], fm.positions[tm[:, 2]] - fm.positions[tm[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
        vn = fm.normals[tm[:, 0]] + fm.normals[tm[:, 1]] + fm.normals[tm[:, 2]]
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
        dots = np.sum(fn * vn, axis=1)
        assert float(dots.min()) >= -1e-4, f"Inverted backface triangle in {fm.name}!"
        assert float(dots.mean()) > min_mean, f"Low normal alignment in {fm.name}: {dots.mean():.3f}"

    cone = _build_fallen_pinecone_mesh(material_index=0, seed=101)
    _assert_mesh_valid(cone)
    assert count_open_boundary_edges(cone.positions, cone.indices) == 0


def test_creekbank_terrain_has_channel_and_vcol_masks() -> None:
    terr = _build_creekbank_terrain_mesh(size_m=16.0, grid_n=48, material_index=0)
    _assert_mesh_valid(terr)
    assert terr.colors is not None and terr.colors.shape == (len(terr.positions), 4)
    assert np.all((terr.colors >= 0.0) & (terr.colors <= 1.0))
    # Channel dips below y=0 waterline while mossy left bank rises above y=+0.5 m
    assert float(terr.positions[:, 1].min()) < -0.25
    assert float(terr.positions[:, 1].max()) > 0.50
    # Verify physical root-heave terrain uplift directly raises earth along root splines
    segs = [(-2.05, -0.85, -0.65, 0.25, 0.22, 0.25)]
    h_on, m_on = _compute_root_heave_offset(np.array([-1.35]), np.array([-0.30]), root_segs_world=segs)
    h_far, _ = _compute_root_heave_offset(np.array([5.0]), np.array([5.0]), root_segs_world=segs)
    assert float(h_on[0]) > 0.15 and float(m_on[0]) > 0.60
    assert abs(float(h_far[0])) < 1e-5


def test_glb_roundtrip_preserves_cybr_surface_and_extensions(tmp_path: Path) -> None:
    cob = _build_tumbled_cobble_mesh(0, material_index=0, seed=42)
    dummy_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
    mat0 = PBRMaterialSpec(
        name="TestFoliage",
        base_color_png=dummy_png,
        alpha_mode="MASK",
        alpha_cutoff=0.42,
        double_sided=True,
        cybr_surface={"thinTranslucency": 0.26, "pomDepth": 0.02},
    )
    mat1 = PBRMaterialSpec(
        name="TestWater",
        transmission=0.96,
        ior=1.333,
        attenuation_color=(0.72, 0.88, 0.84),
        attenuation_distance=2.5,
    )
    glb = tmp_path / "roundtrip.glb"
    stats = write_glb(glb, [cob], [mat0, mat1], instances=[MeshInstance("Inst1", 0, translation=(1.0, 2.0, 3.0))])
    assert stats["materials"] == 2
    assert stats["triangles"] == 2 * (len(cob.indices) // 3)

    r_meshes, r_mats = load_glb_kit(glb)
    assert len(r_meshes) == 1
    assert len(r_mats) == 2
    assert np.allclose(r_meshes[0].positions, cob.positions)
    assert r_mats[0].alpha_mode == "MASK"
    assert abs(r_mats[0].alpha_cutoff - 0.42) < 1e-5
    assert r_mats[0].double_sided is True
    assert r_mats[0].base_color_png == dummy_png
    assert abs(r_mats[0].cybr_surface["thinTranslucency"] - 0.26) < 1e-5
    assert abs(r_mats[1].transmission - 0.96) < 1e-5
    assert abs((r_mats[1].ior or 0.0) - 1.333) < 1e-5
    assert r_mats[1].attenuation_distance == 2.5


def test_flow_aligned_tree_uv_wrap_watertight_and_no_seam_stretch() -> None:
    b = _MeshBuilder()
    y = np.linspace(-0.4, 6.0, 20, dtype=np.float64)
    pts = np.stack([np.zeros_like(y), y, np.zeros_like(y)], axis=1)
    rads = 0.42 * (1.0 + 0.5 * np.exp(-np.clip(y, 0.0, 10.0)))
    _add_watertight_bark_tube(b, pts, rads, sides=24, tile_m=1.2, cap_base=True, cap_tip=True)
    trunk = b.build("TestTrunk", material_index=0)
    pos, nrm, uvs, idx = _compute_flow_aligned_tree_uvs(
        trunk.positions, trunk.normals, trunk.indices, dbh_m=0.84, base_lean_xz=(0.0, 0.0), wrap_tiles=3.0, tile_h_m=1.28,
    )
    assert count_open_boundary_edges(pos, idx, weld_mm=0.25) == 0
    assert np.all(np.isfinite(uvs))
    tris = idx.reshape(-1, 3)
    tri_r = np.hypot(pos[tris, 0], pos[tris, 2]).min(axis=1)
    side_tris = tris[tri_r > 0.05]
    tri_u = uvs[side_tris, 0]
    assert float((tri_u.max(axis=1) - tri_u.min(axis=1)).max()) <= 0.35


def test_matsynth_coherent_toroidal_channel_proofs() -> None:
    for pk in (
        synth_sierra_granodiorite(res=128, seed=101, wet_stream=False, device="cpu"),
        synth_bryophyte_moss(res=128, seed=102, device="cpu"),
    ):
        a = pk.audit
        assert a["finite"] is True
        assert a["normal_unit_err"] < 0.02
        assert a["toroidal_seam_ratio"] < 1.8
        assert 0.01 < a["albedo_lin_mean"] < 0.50
        assert a["roughness_std"] > 0.005


def test_botsynth_photoreal_botanical_zero_inverted_normals() -> None:
    for pk in (
        synth_sword_fern_atlas(res=256, seed=101, device="cpu"),
        synth_creek_dogwood_atlas(res=256, seed=102, device="cpu"),
    ):
        a = pk.audit
        assert a["finite"] is True
        assert 0.12 <= a["alpha_coverage"] <= 0.72
        assert a["normal_nz_min"] > 0.15, f"{pk.name} has inverted normals!"
        assert a["normal_nz_mean"] > 0.65
        assert a["normal_unit_err"] < 0.02
        assert 0.04 <= a["albedo_lin_mean"] <= 0.14
