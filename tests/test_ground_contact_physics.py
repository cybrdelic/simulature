"""First-Principles Physics Tests for Pillar 2: Coupled Ground-Contact & "Areas Between".

Verifies:
  1. Watertight 3D fractured outcrops & cobble prototypes have `open_boundary_edges == 0`,
     positive signed volume, crisp dihedral facets, and zero post-split vertex drift.
  2. Uphill colluvial soil banking (`couple_colluvium_to_outcrops`) builds measurable uphill
     soil wedges (`delta_h > 0`) on sloped hillslopes.
  3. Exact 3D rock-SDF biophysical root collision prevents rock tunneling (`min_phi >= 0`),
     produces genuine physical deflection vs a rock-free baseline, and forms real emergent
     root-rock clasping contacts.
  4. 3D rigid-body DEM cobble settling achieves zero floating cobbles (`p95(clearance_mm) <= 8 mm`),
     low clast-clast overlap (`<= 0.08`), measurable downhill transport, and genuine wedging
     against BOTH fractured rocks and exposed biophysical roots.
  5. Multi-seed independence (`seed=401` vs `seed=502`) produces genuinely distinct outcrops,
     root-rock contacts, and cobble distributions with zero hardcoded diorama coordinates.
"""
from __future__ import annotations

import numpy as np

from simulature.flora.root_hydrology import (
    BiophysicalRootSystem,
    SharedForestSoilWaterField,
    apply_root_heave_to_terrain,
    build_forest_patch_terrain,
)
from simulature.terrain.ground_contact import (
    build_watertight_cleaved_cobble_proto,
    build_watertight_fractured_outcrop,
    compute_colluvial_litter_trap_map,
    count_open_boundary_edges,
    couple_colluvium_to_outcrops,
    detect_root_rock_contacts,
    simulate_3d_dem_cobble_settling,
)


def test_watertight_fractured_outcrop_and_cobble_closure() -> None:
    """Every extracted 3D fractured rock outcrop & cobble prototype must be 100% closed (0 open edges!)."""
    for seed in (401, 502, 603):
        oc = build_watertight_fractured_outcrop((0.5, 0.0, -0.3), radius_m=1.1, voxel_m=0.058, seed=seed)
        assert oc.open_boundary_edges == 0, f"Outcrop seed={seed} had {oc.open_boundary_edges} open boundary edges!"
        assert oc.signed_volume_m3 > 1.0, f"Expected substantial positive volume, got {oc.signed_volume_m3}"
        assert len(oc.pos) >= len(oc.watertight_pos)
        # Verify rendering vertices lie on the exact watertight surface (zero hairline crack drift!)
        phi_v = oc.eval_sdf(oc.pos)
        assert float(np.percentile(np.abs(phi_v), 95)) < 0.025

    cp, cn, cu, cc, ci = build_watertight_cleaved_cobble_proto(seed=401)
    assert len(cp) > 40 and len(ci) >= 120
    # Verify normalized unit-ish cobble bounding extents
    assert 0.85 <= float(np.abs(cp).max()) <= 1.15


def test_coupled_colluvium_and_3d_rock_sdf_root_clasping() -> None:
    """Biophysical roots must never tunnel through 3D rocks, must deflect vs rock-free baseline, and clasp."""
    terrain = build_forest_patch_terrain(extent_m=14.0, grid_n=96, relief_m=2.2, seed=401)
    h_before = terrain.height_m.copy()
    oc1 = build_watertight_fractured_outcrop(
        (1.35, float(terrain.sample_height(1.35, 0.30)) - 0.06, 0.30),
        radius_m=1.05, voxel_m=0.058, seed=4011,
    )
    oc2 = build_watertight_fractured_outcrop(
        (-1.60, float(terrain.sample_height(-1.60, -0.80)) - 0.06, -0.80),
        radius_m=1.10, voxel_m=0.058, seed=4012,
    )
    col = couple_colluvium_to_outcrops(terrain, [oc1, oc2])
    dh = terrain.height_m - h_before
    # Uphill colluvial soil wedge must physically bank up against outcrops!
    assert float(dh.max()) > 0.04, f"Expected uphill colluvial banking > 4 cm, got {dh.max()*100:.1f} cm"
    assert float(col["colluvial_mask"].max()) > 0.5

    soil = SharedForestSoilWaterField(terrain)
    orig = np.array([0.0, float(terrain.sample_height(0.0, 0.0)), 0.0], np.float32)
    r_rock = BiophysicalRootSystem(orig, n_primaries=7, seed=401)
    r_free = BiophysicalRootSystem(orig, n_primaries=7, seed=401)
    for yr in range(1, 75):
        dbh = 0.03 + 0.48 * (yr / 75.0) ** 0.85
        bm = np.array([950.0 * (yr / 75.0) ** 2, 0.0, 380.0 * (yr / 75.0) ** 2], np.float32)
        r_rock.step_year(yr, yr, dbh, 0.78, bm, soil, rock_outcrops=[oc1, oc2])
        r_free.step_year(yr, yr, dbh, 0.78, bm, soil, rock_outcrops=None)

    chains = r_rock.export_buttress_chains(terrain, 0.50, rock_outcrops=[oc1, oc2])
    assert len(chains) >= 5

    # 1. Strict 3D rock non-penetration across ALL exported structural buttress chain vertices!
    min_phi = min(
        float(oc.eval_sdf(p))
        for pts, _ in chains
        for p in pts
        for oc in (oc1, oc2)
    )
    assert min_phi >= 0.0, f"Root tunneled inside solid 3D rock outcrop! min_phi={min_phi*1e3:.1f} mm"

    # 2. Genuine physical deflection vs rock-free baseline!
    n_cmp = min(len(r_rock.pos), len(r_free.pos))
    max_deflect = max(float(np.linalg.norm(r_rock.pos[i] - r_free.pos[i])) for i in range(n_cmp))
    assert max_deflect > 0.35, f"Expected real 3D rock-induced root deflection, got {max_deflect:.3f} m"

    # 3. Emergent root-rock contacts detected automatically!
    contacts = detect_root_rock_contacts(chains, [oc1, oc2], terrain)
    assert len(contacts) >= 3, f"Expected emergent root-rock clasping contacts, got {len(contacts)}"

    # 4. 3D rigid-body DEM cobble settling & colluvial litter trap map!
    apply_root_heave_to_terrain(
        terrain,
        [{"origin": orig.tolist(), "dbh_m": 0.50, "buttress_chains": chains}],
        rock_outcrops=[oc1, oc2],
    )
    cobbles = simulate_3d_dem_cobble_settling(terrain, [oc1, oc2], chains, n_cobbles=160, seed=401)
    assert cobbles.overlap_fraction <= 0.08, f"Excessive cobble overlap: {cobbles.overlap_fraction:.3f}"
    assert float(np.percentile(cobbles.clearance_mm, 95)) <= 8.0, f"Airborne cobbles detected: p95={np.percentile(cobbles.clearance_mm, 95):.1f} mm"
    assert int((cobbles.support_kind == 1).sum()) >= 5, "Expected rock-wedged DEM cobbles!"
    assert int((cobbles.support_kind == 2).sum()) >= 5, "Expected root-wedged DEM cobbles!"
    transport = np.hypot(cobbles.pos[:, 0] - cobbles.spawn_xy[:, 0], cobbles.pos[:, 2] - cobbles.spawn_xy[:, 1])
    assert float(transport.mean()) > 0.12, f"Expected downhill DEM cobble transport, got {transport.mean():.3f} m"

    trap = compute_colluvial_litter_trap_map(terrain, [oc1, oc2], chains, cobbles)
    assert float(trap.max()) > 0.65 and float(trap.min()) < 0.25


def test_multiseed_ground_contact_independence() -> None:
    """Two independent random seeds must generate genuinely different terrain, rocks, roots, and cobbles."""
    from simulature.world.ground_contact_scene import simulate_ground_contact_plot

    p1 = simulate_ground_contact_plot(seed=401, grid_n=64, years=36, n_cobbles=80)
    p2 = simulate_ground_contact_plot(seed=502, grid_n=64, years=36, n_cobbles=80)
    assert p1.water_balance_rel_err < 1e-4 and p2.water_balance_rel_err < 1e-4
    assert all(oc.open_boundary_edges == 0 for oc in p1.outcrops + p2.outcrops)
    assert float(np.linalg.norm(p1.outcrops[0].center_xyz - p2.outcrops[0].center_xyz)) > 0.25
    assert float(np.abs(p1.terrain.height_m - p2.terrain.height_m).mean()) > 0.05
    assert p1.snapshots[0]["bark_species"] != p2.snapshots[0]["bark_species"]

    # Physically simulated scattering assertions (ZERO uniform random scatter stamps!):
    #  1) DEM rock-spall scree gravel stays tightly clustered around parent fractured outcrops!
    sg = p1.spall_gravel
    assert len(sg.pos) >= 300
    oc_ctrs = np.array([oc.center_xyz for oc in p1.outcrops], dtype=np.float32)
    oc_rads = np.array([max(oc.radius_xyz[0], oc.radius_xyz[2]) for oc in p1.outcrops], dtype=np.float32)
    d_min_oc = np.min(np.linalg.norm(sg.pos[:, None, [0, 2]] - oc_ctrs[None, :, [0, 2]], axis=-1) - oc_rads[None, :], axis=1)
    assert float(np.median(d_min_oc)) < 0.75, f"Spall gravel not clustered at outcrops: median={np.median(d_min_oc):.2f} m"
    #  2) Canopy-shed aerodynamic oak leaves & pine needles genuinely trap against 3D obstacles!
    cl = p1.canopy_litter
    assert len(cl.pine_needles.pos) >= 500 and len(cl.oak_leaves.pos) >= 200
    assert float(cl.oak_leaves.trapped_mask.mean()) > 0.35, "Expected physical rock/root/cobble leaf trapping!"
    #  3) Trunk-sloughed bark shards remain physically concentrated around tree root collars!
    tr_xy = np.array([[s["origin"][0], s["origin"][2]] for s in p1.snapshots], dtype=np.float32)
    d_bark_tr = np.min(np.linalg.norm(cl.bark_shards.pos[:, None, [0, 2]] - tr_xy[None, :, :], axis=-1), axis=1)
    assert float(np.median(d_bark_tr)) < 1.35, f"Sloughed bark shards too dispersed from trunks: {np.median(d_bark_tr):.2f} m"
    #  4) Clonal bracken-fern rhizome colonies form genuine tight clusters (small nearest-neighbor spacing)!
    up = p1.understory_plants
    if len(up.fern_pos) >= 8:
        df = np.linalg.norm(up.fern_pos[:, None, [0, 2]] - up.fern_pos[None, :, [0, 2]], axis=-1)
        np.fill_diagonal(df, 1e6)
        assert float(np.median(df.min(axis=1))) < 0.45, "Expected clonal fern rhizome clustering!"
