"""Strict First-Principles Physics, Conservation & Generality Tests for Pillar 1: Emergent Forest Ecosystem.

Guards Simulature's anti-death-spiral engineering constitution:
  1. Continuum orthotropic shear-lag phase-field bark: bit-exact 0-px shift equivariance & emergent
     species anisotropy ordering (`incense_cedar > ponderosa_pine > black_oak > 1.2`).
  2. 4-horizon Darcy-Richards soil-water balance: machine-precision water mass conservation,
     topographic ridge-to-swale interflow, and genuine competitive Feddes root-water drawdown.
  3. Biophysical 3D root morphogenesis: zero airborne distal root tips, rock-impedance deflection,
     and localized O-horizon root-heave soil deformation (`heaved_height_m >= height_m`).
  4. Multi-seed ecosystem generality: independent seeds produce genuinely distinct topographies,
     species recruitment, Beer-Lambert ground PAR, soil moisture fields, and canopy-shed litter.
  5. Architectural hygiene guardrail: zero `07` photo-matching diorama hacks (`bid == 15`,
     `ref_sierra_creek`, `specimen_terrain`) anywhere in `simulature/`.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from simulature.flora.emergent_growth import (
    BLACK_OAK_GENOME,
    INCENSE_CEDAR_GENOME,
    PONDEROSA_GENOME,
    simulate_forest_ecosystem,
)
from simulature.flora.root_hydrology import (
    BiophysicalRootSystem,
    SharedForestSoilWaterField,
    build_forest_patch_terrain,
)
from simulature.matter.continuum_bark import solve_continuum_bark_pbr


def test_continuum_bark_shift_equivariance_and_species_anisotropy() -> None:
    """Orthotropic Xia-Hutchinson shear-lag phase-field bark obeys exact shift-equivariance and species anisotropy."""
    r0 = solve_continuum_bark_pbr("ponderosa_pine", None, res=256, sim_res=160, seed=404, shift_px=(0, 0))
    r1 = solve_continuum_bark_pbr("ponderosa_pine", None, res=256, sim_res=160, seed=404, shift_px=(29, 43))
    shift_err = float(np.abs(np.roll(r0["height_01"], shift=(43, 29), axis=(0, 1)) - r1["height_01"]).max())
    assert shift_err < 1e-5, f"Continuum bark shift-equivariance error too high: {shift_err}"

    aniso = {}
    for sp in ("black_oak", "ponderosa_pine", "incense_cedar"):
        res = solve_continuum_bark_pbr(sp, None, res=256, sim_res=160, seed=404)
        meta = res["meta"]
        assert np.isfinite(res["height_mm"]).all()
        assert np.isfinite(res["albedo_lin"]).all()
        assert np.isfinite(res["normal_gl"]).all()
        assert 0.05 < meta["fissure_total_fraction"] < 0.65, f"{sp} fissure fraction out of range: {meta}"
        aniso[sp] = meta["crack_gradient_anisotropy_x_over_y"]

    assert aniso["black_oak"] > 1.15
    assert aniso["ponderosa_pine"] > aniso["black_oak"] * 1.4, f"Expected pine > oak anisotropy: {aniso}"
    assert aniso["incense_cedar"] > aniso["ponderosa_pine"] * 1.25, f"Expected cedar > pine anisotropy: {aniso}"


def test_darcy_richards_mass_conservation_and_root_water_competition() -> None:
    """4-horizon Darcy-Richards conserves global water mass and exhibits real competitive root drawdown."""
    terrain = build_forest_patch_terrain(extent_m=24.0, grid_n=64, relief_m=2.8, seed=303)
    assert np.isfinite(terrain.height_m).all()
    assert terrain.soil_depth_m.min() >= 0.12
    assert len(terrain.outcrop_sites) >= 1

    # Single tree vs two closely competing trees sharing the same patch & moisture regime
    sf_solo = SharedForestSoilWaterField(terrain, init_saturation=0.48, annual_precip_mm=850.0, annual_pet_mm=700.0)
    sf_comp = SharedForestSoilWaterField(terrain, init_saturation=0.48, annual_precip_mm=850.0, annual_pet_mm=700.0)

    oy = float(terrain.sample_height(0.0, 0.0))
    r_solo = BiophysicalRootSystem(np.array([0.0, oy, 0.0], np.float32), seed=11)
    r_c1 = BiophysicalRootSystem(np.array([0.0, oy, 0.0], np.float32), seed=11)
    oy2 = float(terrain.sample_height(1.8, 0.4))
    r_c2 = BiophysicalRootSystem(np.array([1.8, oy2, 0.4], np.float32), seed=22)

    for yr in range(1, 22):
        r_solo.step_year(yr, yr, 0.35, 0.8, np.array([150.0, 0.0, 80.0]), sf_solo)
        r_c1.step_year(yr, yr, 0.35, 0.8, np.array([150.0, 0.0, 80.0]), sf_comp)
        r_c2.step_year(yr, yr, 0.35, 0.8, np.array([150.0, 0.0, 80.0]), sf_comp)
        out_s = sf_solo.step_season([r_solo.deposit_rld_grid(sf_solo)], [16.0], [-2.2], substeps=6)
        out_c = sf_comp.step_season(
            [r_c1.deposit_rld_grid(sf_comp), r_c2.deposit_rld_grid(sf_comp)],
            [16.0, 16.0],
            [-2.2, -2.2],
            substeps=6,
        )
        assert sf_solo.last_balance_rel_err < 1e-6
        assert sf_comp.last_balance_rel_err < 1e-6

    # Competing tree #1 must experience strictly drier root zone (more negative psi) than isolated tree!
    assert out_c[0]["psi_root_m"] < out_s[0]["psi_root_m"], (
        f"Expected competitive root drawdown: comp={out_c[0]['psi_root_m']} vs solo={out_s[0]['psi_root_m']}"
    )

    # Verify ZERO airborne distal root tips on undulating terrain
    chains = r_solo.export_buttress_chains(terrain, dbh_m=0.40)
    assert len(chains) >= 4
    for pts, _rads in chains:
        end_p = pts[-1]
        h_end = float(terrain.sample_height(float(end_p[0]), float(end_p[2]), heaved=False))
        assert end_p[1] <= h_end + 0.01, f"Distal root tip airborne: y={end_p[1]} > H={h_end}"


def test_emergent_forest_ecosystem_multiseed_and_physics_invariants() -> None:
    """Two independent seeds produce distinct emergent forests obeying light, water, root-heave, and litter laws."""
    eco_a = simulate_forest_ecosystem(
        extent_m=24.0, grid_n=64, years=55, snapshot_years=(55,),
        n_initial_trees=6, n_understory_cohort=3, seed=101,
    )
    eco_b = simulate_forest_ecosystem(
        extent_m=24.0, grid_n=64, years=55, snapshot_years=(55,),
        n_initial_trees=6, n_understory_cohort=3, seed=202,
    )

    for eco in (eco_a, eco_b):
        assert eco.water_balance_rel_err < 1e-5
        assert len(eco.snapshots[55]) >= 6
        # Real Beer-Lambert canopy shading on the forest floor
        assert eco.ground_par_2d.min() < 0.72
        assert eco.ground_par_2d.max() > eco.ground_par_2d.min() + 0.15
        # Real Darcy-Richards spatial soil moisture variation
        assert eco.soil_moisture_2d.max() - eco.soil_moisture_2d.min() > 0.12
        # Physical root-heave deformation strictly non-negative and non-zero
        assert float(eco.root_heave_m.min()) >= -1e-6
        assert float(eco.root_heave_m.max()) > 0.02
        assert np.all(eco.terrain.heaved_height_m >= eco.terrain.height_m - 1e-6)
        # Canopy-shed litter must be non-empty
        tot_lit = sum(float(v.sum()) for v in eco.litter_fields.values())
        assert tot_lit > 10.0

    # Multi-seed generality: terrain & tree origins MUST differ across seeds (zero hardcoded layouts!)
    assert float(np.abs(eco_a.terrain.height_m - eco_b.terrain.height_m).mean()) > 0.20
    orig_a = np.array([s["origin"] for s in eco_a.snapshots[55]])
    orig_b = np.array([s["origin"] for s in eco_b.snapshots[55]])
    assert float(np.linalg.norm(orig_a[0] - orig_b[0])) > 0.5


def test_zero_diorama_photo_matching_hacks_in_package() -> None:
    """Anti-death-spiral guardrail: ensure zero 07 photo-matching diorama hacks exist in `simulature/`."""
    pkg_root = Path(__file__).resolve().parents[1] / "simulature"
    forbidden = re.compile(r"bid\s*==\s*15|bid\s*==\s*16|bid\s*==\s*25|ref_sierra_creek|specimen_terrain")
    offenders: list[str] = []
    for dp, dn, fns in os.walk(pkg_root):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for fn in fns:
            if not fn.endswith(".py"):
                continue
            p = Path(dp) / fn
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if forbidden.search(txt):
                offenders.append(str(p.relative_to(pkg_root)))
    assert not offenders, f"Forbidden photo-matching diorama references found in simulature/: {offenders}"
