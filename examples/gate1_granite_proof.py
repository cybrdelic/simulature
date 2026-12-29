"""Gate 1 Proof #1 & #2: Hero Sierra Nevada Granodiorite Boulder & Fractured Cliff Module.

Builds each hero asset via headless Blender 4.5 high-poly volumetric sculpting + OptiX 4K baking,
verifies watertightness (0 open edges), and renders a calibrated 6-view + Clay + Real-Time 1-SPP
LookDev proof sheet in cybrvybe-engine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulature.foundry.granite_sculpt import build_granite_asset
from simulature.lookdev.turntable import render_asset_turntable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["boulder", "cliff_module", "both"], default="boulder")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--bake-res", type=int, default=4096)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=Path("out/gate1_granite"))
    ap.add_argument("--sheet-dir", type=Path, default=None)
    args = ap.parse_args()

    modes = ["boulder", "cliff_module"] if args.mode == "both" else [args.mode]
    sheet_dir = args.sheet_dir or args.out_dir

    summary = {}
    for m in modes:
        sub = args.out_dir / f"{m}_s{args.seed}"
        print(f"\n=== Gate 1 Granite Foundry: {m} (seed={args.seed}, {args.bake_res}px OptiX bake) ===", flush=True)
        mesh, mat, stats = build_granite_asset(
            out_dir=sub,
            mode=m,
            seed=args.seed,
            target_lod_tris=28000 if m == "boulder" else 42000,
            bake_res=args.bake_res,
            ao_samples=48,
            pom_depth_m=0.022 if m == "boulder" else 0.036,
        )
        print(f"  HighPoly: {stats['high_poly_tris']:,} tris -> LOD0: {stats['lod0_tris']:,} tris "
              f"(open_edges={stats['open_boundary_edges']}, bake={stats['wall_s']}s, kit={stats['kit_glb']['glb_mb']} MB)",
              flush=True)

        sheet_path = sheet_dir / f"gate1_granite_{m}_s{args.seed}_lookdev.png"
        title = (f"Simulature v2 Gate 1 — Sierra Granodiorite {m.replace('_', ' ').title()} "
                 f"(100% Pure Code | {stats['high_poly_tris']//1000}K-> {stats['lod0_tris']//1000}K LOD0 | "
                 f"{args.bake_res}px OptiX BC5/R16/ORM | 0 Open Edges={stats['open_boundary_edges'] == 0})")
        rt_stats = render_asset_turntable(
            mesh, mat,
            out_dir=sub / "lookdev",
            sheet_path=sheet_path,
            title=title,
            spp=args.spp,
        )
        print(f"  LookDev Sheet: {sheet_path} (rendered in {rt_stats['render_s']}s)", flush=True)
        summary[m] = {"foundry": stats, "lookdev": rt_stats}

    (args.out_dir / "gate1_granite_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
