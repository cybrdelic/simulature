"""Gate 1 Asset #3 Proof Runner — Hero Old-Growth Sierra Ponderosa Pine (Pinus ponderosa)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulature.foundry.pine_sculpt import synthesize_hero_ponderosa_pine
from simulature.lookdev.turntable import TurntableShot, render_scene_turntable


def make_pine_lookdev_shots(height_m: float, spp: int = 64) -> tuple[list[TurntableShot], TurntableShot]:
    """6 custom camera angles engineered to expose every real-world tree failure mode."""
    h = height_m
    shots = [
        TurntableShot(
            "01_hero_full",
            "1. Hero 3/4 Full Silhouette & Cast Shadow (64 spp REF)",
            (16.5, 6.2, 18.5), (0.0, h * 0.46, 0.0), 32.0, True, spp,
        ),
        TurntableShot(
            "02_backlit_crown",
            "2. Backlit Opposite +180 deg (Crown Translucency & Gaps)",
            (-14.5, 5.2, -16.5), (0.0, h * 0.50, 0.0), 34.0, True, spp,
        ),
        TurntableShot(
            "03_cathedral_lookup",
            "3. Eye-Level Cathedral Look-Up (Boughs & Backlit Needles)",
            (-3.4, 1.75, -3.8), (0.2, h * 0.62, 0.2), 26.0, True, spp,
        ),
        TurntableShot(
            "04_bark_root_macro",
            "4. Sub-Meter Bark & Root-Flare Macro (Flaky Plates & POM)",
            (2.05, 0.96, 2.15), (0.0, 0.72, 0.0), 40.0, True, spp,
        ),
        TurntableShot(
            "05_realtime_1spp",
            "5. Live Real-Time 1-SPP ReSTIR DI/GI + Ada OMM Parity",
            (16.5, 6.2, 18.5), (0.0, h * 0.46, 0.0), 32.0, False, 1,
        ),
    ]
    clay_shot = TurntableShot(
        "06_clay_geometry",
        "6. Pure Clay Geometry & Alpha-Mask Silhouette Audit (Zero Maps)",
        (16.5, 6.2, 18.5), (0.0, h * 0.46, 0.0), 32.0, True, max(32, spp // 2),
    )
    return shots, clay_shot


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 1 Asset #3: Hero Old-Growth Sierra Ponderosa Pine")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--bark-res", type=int, default=2048)
    ap.add_argument("--atlas-res", type=int, default=2048)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=Path("out/gate1_pine"))
    ap.add_argument("--sheet-dir", type=Path, default=Path("out/gate1_pine"))
    ap.add_argument("--reuse-bake", action="store_true")
    args = ap.parse_args()

    print(f"\n=== Gate 1 Ponderosa Pine Foundry (seed={args.seed}, bark={args.bark_res}px, atlas={args.atlas_res}px) ===", flush=True)
    kit = synthesize_hero_ponderosa_pine(
        out_dir=args.out_dir,
        seed=args.seed,
        bark_res=args.bark_res,
        atlas_res=args.atlas_res,
        reuse_bake=args.reuse_bake,
    )
    m = kit.metrics
    print(
        f"  Wood: {m['wood_tris']:,} tris (open_edges={m['wood_open_edges']}) | "
        f"Foliage: {m['foliage_tris']:,} tris ({m['foliage_fronds']} curved fronds) | "
        f"Total: {m['total_tris']:,} tris | Bake: {m['blender_wall_s']}s | GLB: {m['glb_mb']} MB",
        flush=True,
    )

    shots, clay_shot = make_pine_lookdev_shots(m["height_m"], spp=args.spp)
    sheet_path = args.sheet_dir / f"gate1_ponderosa_pine_s{args.seed}_lookdev.png"
    title = (
        f"Simulature v2 Gate 1 — Old-Growth Sierra Ponderosa Pine (100% Pure Code | "
        f"{m['height_m']}m | {m['total_tris'] // 1000}K Tris | {args.bark_res}px POM Bark + "
        f"{args.atlas_res}px 3D-Baked OMM Needles | Wood Open Edges={m['wood_open_edges']})"
    )
    lookdev = render_scene_turntable(
        meshes=[kit.wood_mesh, kit.foliage_mesh],
        materials=[kit.bark_material, kit.foliage_material],
        out_dir=args.out_dir / "lookdev",
        sheet_path=sheet_path,
        title=title,
        shots=shots,
        clay_shot=clay_shot,
        include_ground=True,
        ground_size_m=90.0,
        spp=args.spp,
        sun_dir="0.68,0.44,0.58",
    )
    print(f"  LookDev Sheet: {sheet_path} (rendered in {lookdev['render_s']}s)", flush=True)
    summary = {"metrics": m, "lookdev": lookdev}
    (args.out_dir / "gate1_pine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
