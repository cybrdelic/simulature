"""Run all 9 Simulature standalone module examples and print a summary table."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent
SCRIPTS = [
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all Simulature standalone module examples")
    ap.add_argument("--pause", action="store_true", help="Wait for Enter before exiting")
    args = ap.parse_args()

    t_all = time.perf_counter()
    results: list[tuple[str, bool, float]] = []
    for name in SCRIPTS:
        script = EXAMPLES_DIR / name
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script)], cwd=str(EXAMPLES_DIR))
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        results.append((name, ok, dt))

    print("\n=== Simulature Examples Summary ===")
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, dt in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<36s} {dt:6.2f}s")
    print(f"Total: {passed}/{len(results)} passed in {time.perf_counter() - t_all:.2f}s")
    print(f"Outputs: {EXAMPLES_DIR / 'out'}")

    if args.pause:
        input("\nPress Enter to close...")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
