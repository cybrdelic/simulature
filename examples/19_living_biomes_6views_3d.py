"""Example 19 — Real-Scale (1:1 m) Ecologically Simulated Living Biomes (6 Views Including Inside Views!).

Runs Simulature's coupled Geomorphology + Regolith Soil-Depth PDE -> Microclimate (Wind, Rain,
Insolation, Moisture, Snow) -> Multi-Decade Ecological Competition (3D Beer-Lambert PAR Light
Shading, Root Water Depletion, Wind-Advected Seed Dispersal, Nurse Logs & Wildfire) ->
Per-Individual Biophysical Morphogenesis -> 6-View Vulkan 1.3 RT Capture (Aerial, Mid-Slope Vista,
Inside Eye-Level A, Inside Eye-Level B, Canopy Upward Backlit, Ground Macro 0.9 m).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from simulature.ecology import BIOME_SPECS, simulate_biome_ecology
from simulature.world import assemble_and_render_biome_world, simulate_temporal_dynamics

WAVES: dict[str, list[tuple[str, str]]] = {
    "1": [
        ("yosemite_valley",          "summer"),
        ("yosemite_valley",          "winter"),
        ("red_rock_desert",          "summer"),
        ("tropical_rainforest",      "summer"),
        ("pnw_temperate_rainforest", "summer"),
    ],
    "2": [
        ("coastal_bluff",            "summer"),
        ("arctic_tundra_fjord",      "winter"),
        ("savanna_steppe",           "summer"),
        ("mangrove_karst_wetland",   "summer"),
    ],
    "3": [
        ("volcanic_basalt_field",    "summer"),
        ("alpine_cirque",            "summer"),
        ("alluvial_meander",         "summer"),
        ("urban_street_courtyard",   "summer"),
    ],
}


def _json_default(o: object) -> object:
    """Audits mix Python and NumPy scalars/arrays."""
    return o.tolist() if hasattr(o, "tolist") else str(o)


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate & render real-scale 1:1m living biomes from 6 views.")
    ap.add_argument("--wave", choices=["1", "2", "3", "all"], default="1")
    ap.add_argument("--biome", choices=list(BIOME_SPECS), default=None)
    ap.add_argument("--season", choices=["spring", "summer", "autumn", "winter"], default="summer")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--dynamics-frames", type=int, default=0,
        help="Optional coupled temporal dynamics simulation frames (Davenport canopy sway, coastal waves, Penman-Monteith drying).",
    )
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parent / "out" / "living_biomes_6views_3d"
    asset_cache = out_dir / "_asset_cache"
    # Reuse example 18's foliage atlases (their file names carry a version). Material and bark packs are never copied
    # in from other examples: that would bypass the assembler's cache version and render stale materials.
    import shutil
    atlas_src = Path(__file__).resolve().parent / "out" / "biophysical_flora_3d" / "atlas_cache"
    if atlas_src.is_dir():
        (asset_cache / "atlases").mkdir(parents=True, exist_ok=True)
        for f in atlas_src.glob("*.png"):
            if not (asset_cache / "atlases" / f.name).is_file():
                shutil.copy2(f, asset_cache / "atlases" / f.name)

    if args.biome:
        jobs = [(args.biome, args.season)]
    elif args.wave == "all":
        jobs = WAVES["1"] + WAVES["2"] + WAVES["3"]
    else:
        jobs = WAVES[args.wave]

    t_all = time.perf_counter()
    failed: list[str] = []
    for idx, (bname, season) in enumerate(jobs):
        print(f"\n=== [{idx + 1}/{len(jobs)}] Ecological Simulation: {bname} ({season}) ===")
        ts = time.perf_counter()
        state = simulate_biome_ecology(bname, season=season, seed=args.seed)  # independent of batch position, so any run is reproducible alone
        m = state.metrics
        print(
            f"  [Ecology {time.perf_counter()-ts:.2f}s] canopy={m['n_canopy_alive']} snags/logs={m['n_dead_snags_logs']} "
            f"understory={m['n_understory']} | PAR={m['mean_par_ground']:.2f} LAI={m['mean_lai']:.2f} "
            f"moist={m['mean_moist_base']:.2f}->{m['mean_moist_eff']:.2f} | deaths(L/D/W/F)="
            f"{m['mortality_light']}/{m['mortality_drought']}/{m['mortality_wind']}/{m['mortality_fire']}"
        )
        res = assemble_and_render_biome_world(state, out_dir, asset_cache)
        tag = bname if season == "summer" else f"{bname}_{season}"
        audits = {
            "glb_audit": res["glb_audit"], "terrain_audit": res["terrain_audit"],
            "groundcover_root_audit": res["groundcover_root_audit"], "render_audit": res["audit"],
        }
        rec = {
            "biome": bname, "season": season, "seed": args.seed, "seconds": round(time.perf_counter() - ts, 1),
            **audits, "ecology": m, "effective_tris": res["glb_info"]["effective_tris"],
            "cameras": [{"key": c.key, "pos": c.pos_yup, "target": c.target_yup} for c in res["cameras"]],
        }
        (out_dir / "proofs").mkdir(parents=True, exist_ok=True)
        if int(args.dynamics_frames) > 0:
            import math
            import numpy as np
            dx_b = state.extent_m / max(1, state.height_m.shape[1] - 1)
            alive_t = [t for t in state.individuals if t.is_canopy and t.alive]
            th_a = np.array([t.height_m for t in alive_t], dtype=np.float32) if alive_t else None
            td_a = np.array([t.dbh_m for t in alive_t], dtype=np.float32) if alive_t else None
            txy_a = np.array([[t.x, t.z] for t in alive_t], dtype=np.float32) if alive_t else None
            w_xz = (float(state.wind_x.mean()), float(state.wind_z.mean()))
            sea_lvl = float(np.median(state.height_m[state.water_depth_m > 0.05] + state.water_depth_m[state.water_depth_m > 0.05])) if bool((state.water_depth_m > 0.05).any()) else None
            dyn_frames = simulate_temporal_dynamics(
                state.height_m, dx_b,
                tree_heights_m=th_a, tree_dbh_m=td_a, tree_xy=txy_a,
                mean_wind_xz=w_xz,
                init_wetness=np.clip(state.soil_moisture_eff, 0.0, 1.0),
                sea_level_m=sea_lvl,
                solar_wm2=float(np.clip(state.insolation.mean() * 900.0, 120.0, 950.0)),
                n_frames=int(args.dynamics_frames),
                dt_sec=0.5,
                evap_dt_hours=0.25,
                seed=args.seed,
            )
            sway_arr = np.stack([f.canopy_sway_xz for f in dyn_frames], axis=0)
            wet_arr = np.stack([f.surface_wetness for f in dyn_frames], axis=0)
            rgh_arr = np.stack([f.surface_roughness for f in dyn_frames], axis=0)
            npz_kw: dict[str, object] = {
                "t_sec": np.array([f.t_sec for f in dyn_frames], dtype=np.float32),
                "wind_gust_xz": np.array([f.wind_gust_xz for f in dyn_frames], dtype=np.float32),
                "canopy_sway_xz": sway_arr,
                "surface_wetness": wet_arr,
                "surface_roughness": rgh_arr,
            }
            if dyn_frames[0].wave_disp_y is not None:
                npz_kw["wave_disp_y"] = np.stack([f.wave_disp_y for f in dyn_frames], axis=0)
                npz_kw["surf_foam"] = np.stack([f.surf_foam for f in dyn_frames], axis=0)
            dyn_path = out_dir / "proofs" / f"{tag}_dynamics.npz"
            np.savez_compressed(dyn_path, **npz_kw)
            rec["temporal_dynamics"] = {
                "n_frames": len(dyn_frames),
                "max_sway_m": round(float(np.abs(sway_arr).max()) if sway_arr.size else 0.0, 4),
                "wetness_start_end": [round(float(wet_arr[0].mean()), 4), round(float(wet_arr[-1].mean()), 4)],
                "roughness_start_end": [round(float(rgh_arr[0].mean()), 4), round(float(rgh_arr[-1].mean()), 4)],
                "has_waves": dyn_frames[0].wave_disp_y is not None,
                "npz": str(dyn_path.name),
            }
            print(
                f"  [Temporal Dynamics] {len(dyn_frames)} frames -> {dyn_path.name} "
                f"(max_sway={rec['temporal_dynamics']['max_sway_m']:.3f}m, "
                f"wet={rec['temporal_dynamics']['wetness_start_end'][0]:.3f}->{rec['temporal_dynamics']['wetness_start_end'][1]:.3f})"
            )
        (out_dir / "proofs" / f"{tag}_metrics.json").write_text(json.dumps(rec, indent=2, default=_json_default) + "\n", encoding="utf-8")
        bad = [f"{k}: {a.get('flags', '')}" for k, a in audits.items() if not a["passed"]]
        if bad:
            failed.append(tag)
            print(f"  [FAIL] {tag}: {'; '.join(bad)}")

    print(f"\n[Living Biomes] Completed {len(jobs)} real-scale 6-view biomes in {time.perf_counter() - t_all:.1f}s")
    if failed:
        raise SystemExit(f"Audit failures: {', '.join(failed)}")


if __name__ == "__main__":
    main()
