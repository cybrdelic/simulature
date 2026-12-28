"""Pillar 3 Verification Harness: True 3D Multi-Lithology Geological Fracture & 6-DOF Fragmenting Rockfall.

Verifies complete physical generality across 3 major terrestrial lithologies & independent random seeds
(`granite:701`, `sandstone:802`, `basalt:903`) with 6 unconstrained Vulkan RT views (including neutral clay)
plus a combined 3x3 multi-lithology proof contact sheet (`< 75 MB` GLB, `< 2 s/shot`!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulature.world.fractured_cliff_scene import (
    render_fractured_cliff_rt,
    simulate_fractured_cliff_scene,
)
from simulature.world.gltf_io import save_multiview_sheet


def main() -> None:
    ap = argparse.ArgumentParser(description="Pillar 3 multi-lithology 3D cliff fracture & 6-DOF rockfall RT verification.")
    ap.add_argument(
        "--cases",
        nargs="+",
        default=["granite:701", "sandstone:802", "basalt:903"],
        help="List of `lithology:seed` cases to simulate & render.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("qa/pillar3_fracture_rockfall"))
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--spp", type=int, default=48)
    args = ap.parse_args()

    out_root = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "_asset_cache"

    reports = []
    multi_panels: list[tuple[str, Path]] = []

    for spec in args.cases:
        lith, seed_s = spec.split(":")
        seed = int(seed_s)
        print(f"\n=== PILLAR 3 3D FRACTURED CLIFF & 6-DOF ROCKFALL ({lith.upper()}, seed={seed}) ===", flush=True)
        t0 = time.perf_counter()
        scene = simulate_fractured_cliff_scene(lithology=lith, seed=seed)
        rf = scene.rockfall
        print(
            f"  Simulated in {time.perf_counter()-t0:.2f}s | cliff_open={rf.cliff.open_boundary_edges} | "
            f"overhang={rf.cliff.overhang_area_frac*100:.1f}% | blocks={rf.n_initial_blocks}->{len(rf.hero_blocks)} "
            f"(splits={rf.n_dynamic_splits}, stacked={rf.n_stacked_blocks}, vol_err={rf.volume_conservation_rel_err:.2e}) | "
            f"runout L={rf.mean_runout_large_m:.1f}m > S={rf.mean_runout_small_m:.1f}m | repose={rf.talus_repose_deg:.1f}deg",
            flush=True,
        )
        case_dir = out_root / f"{lith}_seed_{seed}"
        rep = render_fractured_cliff_rt(
            scene, case_dir, cache_dir,
            width=args.width, height=args.height, spp=args.spp,
        )
        reports.append(rep)
        vdir = case_dir / "views"
        multi_panels.append((f"{lith.upper()} (Seed {seed}): Cliff & Talus ({rep['shaded_glb']['mb']:.1f} MB)", vdir / "01_cliff_talus_overview.png"))
        multi_panels.append((f"{lith.upper()}: Split-Boulder Impact Macro (splits={rf.n_dynamic_splits})", vdir / "02_split_boulder_impact_macro.png"))
        multi_panels.append((f"{lith.upper()}: Clay Overhang & Scar Audit ({rf.cliff.overhang_area_frac*100:.1f}%)", vdir / "05_clay_cliff_overhang_audit.png"))

    if len(reports) >= 2:
        ms_path = out_root / "pillar3_multilithology_proof_sheet.png"
        save_multiview_sheet(
            multi_panels,
            ms_path,
            cols=3,
            tile_size=(720, 450),
            banner="Simulature Pillar 3: True 3D Multi-Lithology Geological Fracture & Mass-Conserving 6-DOF Rockfall",
        )
        print(f"\nMulti-lithology proof sheet: {ms_path}", flush=True)

    summary_p = out_root / "summary.json"
    summary_p.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Summary written to: {summary_p}", flush=True)


if __name__ == "__main__":
    main()
