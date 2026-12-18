"""Example 19 — Real-Scale (1:1 m) Ecologically Simulated Living Biomes (6 Views Including Inside Views!).

Runs Simulature's coupled Geomorphology + Regolith Soil-Depth PDE -> Microclimate (Wind, Rain,
Insolation, Moisture, Snow) -> Multi-Decade Ecological Competition (3D Beer-Lambert PAR Light
Shading, Root Water Depletion, Wind-Advected Seed Dispersal, Nurse Logs & Wildfire) ->
Per-Individual Biophysical Morphogenesis -> 6-View Vulkan 1.3 RT Capture (Aerial, Mid-Slope Vista,
Inside Eye-Level A, Inside Eye-Level B, Canopy Upward Backlit, Ground Macro 0.5 m).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from simulature.ecology import BIOME_SPECS, simulate_biome_ecology
from simulature.world import assemble_and_render_biome_world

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


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate & render real-scale 1:1m living biomes from 6 views.")
    ap.add_argument("--wave", choices=["1", "2", "3", "all"], default="1")
    ap.add_argument("--biome", choices=list(BIOME_SPECS), default=None)
    ap.add_argument("--season", choices=["spring", "summer", "autumn", "winter"], default="summer")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parent / "out" / "living_biomes_6views_3d"
    asset_cache = out_dir / "_asset_cache"
    # Pre-seed shared cache from Stage 1 & Stage 2 outputs if present (avoids regenerating identical CUDA packs/atlases!)
    import shutil
    examples_out = Path(__file__).resolve().parent / "out"
    for src_d, dst_sub in (
        (examples_out / "materials_physics_3d" / "packs_geo",  asset_cache / "materials_1k"),
        (examples_out / "materials_physics_3d" / "packs_arch", asset_cache / "materials_1k"),
        (examples_out / "biophysical_flora_3d" / "atlas_cache", asset_cache / "atlases"),
    ):
        if src_d.is_dir():
            dst_sub.mkdir(parents=True, exist_ok=True)
            for f in src_d.glob("*.png"):
                if not (dst_sub / f.name).is_file():
                    shutil.copy2(f, dst_sub / f.name)
    src_barks = examples_out / "biophysical_flora_3d" / "barks"
    if src_barks.is_dir():
        for bsub in src_barks.iterdir():
            if bsub.is_dir():
                dst_b = asset_cache / "barks_512" / bsub.name
                if not (dst_b / "basecolor.png").is_file():
                    shutil.copytree(bsub, dst_b, dirs_exist_ok=True)

    if args.biome:
        jobs = [(args.biome, args.season)]
    elif args.wave == "all":
        jobs = WAVES["1"] + WAVES["2"] + WAVES["3"]
    else:
        jobs = WAVES[args.wave]

    t_all = time.perf_counter()
    for idx, (bname, season) in enumerate(jobs):
        print(f"\n=== [{idx + 1}/{len(jobs)}] Ecological Simulation: {bname} ({season}) ===")
        ts = time.perf_counter()
        state = simulate_biome_ecology(bname, season=season, seed=args.seed + idx * 37)
        m = state.metrics
        print(
            f"  [Ecology {time.perf_counter()-ts:.2f}s] canopy={m['n_canopy_alive']} snags/logs={m['n_dead_snags_logs']} "
            f"understory={m['n_understory']} | PAR={m['mean_par_ground']:.2f} LAI={m['mean_lai']:.2f} "
            f"moist={m['mean_moist_base']:.2f}->{m['mean_moist_eff']:.2f} | deaths(L/D/W/F)="
            f"{m['mortality_light']}/{m['mortality_drought']}/{m['mortality_wind']}/{m['mortality_fire']}"
        )
        assemble_and_render_biome_world(state, out_dir, asset_cache)

    print(f"\n[Living Biomes] Completed {len(jobs)} real-scale 6-view biomes in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
