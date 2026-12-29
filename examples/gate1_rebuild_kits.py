"""Bake & visually verify the rebuilt pure-code Gate 1 kits:
  1. Forest-patina low sprawling granite bedrock_slab + weathered forest boulder + 3 faceted creek_stones.
  2. Single-piece OpenVDB webbed old-growth pine trunk+roots with non-Voronoi fibrous bark (macro + clay audit!).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulature.foundry.gltf_pack import load_glb_kit
from simulature.foundry.granite_sculpt import build_granite_asset
from simulature.foundry.pine_sculpt import build_vdb_trunk_and_crown_pine
from simulature.lookdev.turntable import TurntableShot, render_scene_turntable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out-dir", type=Path, default=Path("out/gate1_v2_kits"))
    ap.add_argument("--sheet-dir", type=Path, default=Path("out/gate1_v2_kits"))
    ap.add_argument("--pine-glb", type=Path, default=Path("out/gate1_pine/ponderosa_pine_s101.glb"))
    ap.add_argument("--skip-granite", action="store_true")
    ap.add_argument("--skip-vdb-tree", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    sheet_dir = args.sheet_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    if not args.skip_granite:
        print("\n=== [1/3] Sculpting Forest-Patina Sprawling Bedrock Slab (2048px OPTIX) ===", flush=True)
        m_slab, mat_slab, st_slab = build_granite_asset(
            out_dir / f"bedrock_slab_s{args.seed}",
            mode="bedrock_slab",
            seed=args.seed,
            target_lod_tris=34000,
            bake_res=2048,
            ao_samples=32,
            pom_depth_m=0.028,
            patina="forest",
        )
        print(f"  Slab: {st_slab['high_poly_tris']:,} -> {st_slab['lod0_tris']:,} tris (open={st_slab['open_boundary_edges']}, {st_slab['wall_s']}s)", flush=True)
        summary["bedrock_slab"] = st_slab

        print("\n=== [2/3] Sculpting Forest-Patina Creek Boulder (2048px OPTIX) ===", flush=True)
        m_bld, mat_bld, st_bld = build_granite_asset(
            out_dir / f"forest_boulder_s{args.seed}",
            mode="boulder",
            seed=args.seed + 7,
            target_lod_tris=26000,
            bake_res=2048,
            ao_samples=32,
            pom_depth_m=0.022,
            patina="forest",
        )
        print(f"  Boulder: {st_bld['high_poly_tris']:,} -> {st_bld['lod0_tris']:,} tris (open={st_bld['open_boundary_edges']}, {st_bld['wall_s']}s)", flush=True)
        summary["forest_boulder"] = st_bld

        print("\n=== [3/3] Sculpting 3 Sub-Angular Fractured Creek Stones (1024px OPTIX) ===", flush=True)
        summary["creek_stones"] = []
        for vi in range(3):
            _, _, st_s = build_granite_asset(
                out_dir / f"creek_stone_v{vi}",
                mode="creek_stone",
                seed=args.seed + 30 + vi * 19,
                target_lod_tris=1800,
                bake_res=1024,
                ao_samples=24,
                pom_depth_m=0.008,
                patina="forest",
            )
            print(f"  Stone v{vi}: {st_s['high_poly_tris']:,} -> {st_s['lod0_tris']:,} tris (open={st_s['open_boundary_edges']}, {st_s['wall_s']}s)", flush=True)
            summary["creek_stones"].append(st_s)

        # Quick audit sheet of the new low sprawling weathered bedrock slab!
        render_scene_turntable(
            meshes=[m_slab],
            materials=[mat_slab],
            out_dir=out_dir / "slab_lookdev",
            sheet_path=sheet_dir / "gate1_v2_bedrock_slab_audit.png",
            title=f"Rebuilt Forest-Patina Bedrock Slab ({st_slab['lod0_tris']//1000}K LOD0 | Open Edges={st_slab['open_boundary_edges']})",
            spp=32,
            sun_dir="0.76,0.34,0.55",
        )

    if not args.skip_vdb_tree:
        print("\n=== Sculpting Single-Piece OpenVDB Webbed Trunk + Roots (2048px OPTIX) ===", flush=True)
        _, pine_mats = load_glb_kit(args.pine_glb)
        ndl_mat = pine_mats[1]
        vdb_trunk, up_wood, fol, vdb_mat, crown_mat, st_t = build_vdb_trunk_and_crown_pine(
            out_dir=out_dir / f"vdb_pine_s{args.seed}",
            needle_material=ndl_mat,
            seed=args.seed,
            height_m=18.2,
            dbh_m=0.86,
            trunk_vdb_h=6.6,
            bake_res=2048,
            tile_res=1024,
            base_lean_xz=(0.32, 0.14),
        )
        print(
            f"  VDB Trunk+Roots: {st_t['vdb_trunk_hp_tris']:,} -> {st_t['vdb_trunk_lod0_tris']:,} tris "
            f"(open={st_t['vdb_trunk_open_edges']}, bake={st_t['vdb_bake_s']}s) | Upper: {st_t['upper_wood_tris']:,} tris",
            flush=True,
        )
        summary["vdb_pine"] = st_t

        # Macro + Root-Web + Full Silhouette + Pure Clay Audit of the single-piece VDB trunk!
        shots = [
            TurntableShot("01_root_web_front", "1. VDB Webbed Root Collar Front (48 spp REF)", (2.55, 1.05, 2.75), (0.0, 0.65, 0.0), 36.0, True, 48),
            TurntableShot("02_root_web_side",  "2. VDB Webbed Root Collar Side +110 deg",       (-2.25, 0.95, 2.55), (0.0, 0.60, 0.0), 36.0, True, 48),
            TurntableShot("03_bark_macro",     "3. Sub-Meter Non-Voronoi Fibrous Bark Macro",   (1.25, 1.75, 1.35), (0.0, 1.65, 0.0), 46.0, True, 48),
            TurntableShot("04_full_tree",      "4. Full 18.2m Tree & Feathered Crown",          (16.0, 5.5, 18.0),  (0.0, 8.2, 0.0),  32.0, True, 48),
            TurntableShot("05_realtime_1spp",  "5. Live Real-Time 1-SPP Root Web Parity",       (2.55, 1.05, 2.75), (0.0, 0.65, 0.0), 36.0, False, 1),
        ]
        clay = TurntableShot("06_clay_roots", "6. Pure Clay Root-Web Audit (Zero Maps — Single VDB Mesh!)", (2.55, 1.05, 2.75), (0.0, 0.65, 0.0), 36.0, True, 32)
        render_scene_turntable(
            meshes=[vdb_trunk, up_wood, fol],
            materials=[vdb_mat, crown_mat, ndl_mat],
            out_dir=out_dir / "vdb_pine_lookdev",
            sheet_path=sheet_dir / "gate1_v2_vdb_pine_audit.png",
            title=f"Rebuilt Single-Piece OpenVDB Webbed Trunk & Non-Voronoi Bark (Open Edges={st_t['vdb_trunk_open_edges']})",
            shots=shots,
            clay_shot=clay,
            include_ground=True,
            ground_size_m=60.0,
            spp=48,
            sun_dir="0.76,0.34,0.55",
        )

    (out_dir / "rebuild_kits_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Rebuilt Kits Audit Complete ===", flush=True)


if __name__ == "__main__":
    main()
