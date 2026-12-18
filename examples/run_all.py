"""Run Simulature standalone module examples (`01`..`09`, plus optional `--with-3d` for `10`..`15`)."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent
SCRIPTS_CORE = [
    "01_matter_wood_and_bark.py",
    "02_matter_architectural.py",
    "03_flora_foliage_and_crown.py",
    "04_terrain_uplift_hydrology.py",
    "05_climate_weathering.py",
    "06_mechanics_fracture_and_ruts.py",
    "07_inverse_photo_to_physics.py",
    "08_sensing_multimodal.py",
    "09_validate_physics_gates.py",
]
SCRIPTS_3D_RT = [
    "10_greybox_3d_lookdev.py",
    "11_mechanics_fracture_and_wear_3d.py",
    "12_ecology_mycelium_and_wildfire.py",
    "13_matter_geology_soils_and_masonry.py",
    "14_inverse_real_photo_relighting.py",
    "15_sensing_robotics_av_suite.py",
    "16_biomes_and_seasons_3d.py",
    "17_materials_physics_3d.py",
    "18_biophysical_flora_3d.py",
    "19_living_biomes_6views_3d.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Simulature standalone module examples")
    ap.add_argument("--with-3d", action="store_true", help="Also run Vulkan 1.3 Hardware RT 3D examples (10..15)")
    ap.add_argument("--pause", action="store_true", help="Wait for Enter before exiting")
    args = ap.parse_args()

    scripts = SCRIPTS_CORE + (SCRIPTS_3D_RT if args.with_3d else [])
    t_all = time.perf_counter()
    results: list[tuple[str, bool, float]] = []
    for name in scripts:
        script = EXAMPLES_DIR / name
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script)], cwd=str(EXAMPLES_DIR))
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        results.append((name, ok, dt))

    print("\n=== Simulature Examples Summary ===")
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, dt in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<42s} {dt:6.2f}s")
    print(f"Total: {passed}/{len(results)} passed in {time.perf_counter() - t_all:.2f}s")
    print(f"Outputs: {EXAMPLES_DIR / 'out'}")

    if args.pause:
        input("\nPress Enter to close...")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
