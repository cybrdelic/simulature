"""Gate 1 Asset #4 Proof Runner — Enclosed Sierra Granite Creek Canyon Ground-Contact Scene (Pure Code Rebuild)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulature.foundry.creekbank_patch import synthesize_gate1_creekbank_patch
from simulature.lookdev.turntable import TurntableShot, render_scene_turntable


def make_creekbank_shots(spp: int = 64) -> tuple[list[TurntableShot], TurntableShot]:
    """6 standardized cameras exposing VDB root webs, forest-patina rocks, broadleaf shrubs, creek & 1-SPP RT parity."""
    shots = [
        TurntableShot(
            "01_hero_creekbank",
            "1. Hero Eye-Level Sierra Creek Canyon & VDB Pine Grove (64 spp REF)",
            (3.95, 1.55, 5.75), (-1.15, 1.65, -1.65), 26.0, True, spp,
        ),
        TurntableShot(
            "02_opposite_shore",
            "2. Upstream Opposite Shore Looking Down Creek Bend",
            (4.75, 2.15, -4.35), (-0.95, 1.35, 0.45), 28.0, True, spp,
        ),
        TurntableShot(
            "03_waterline_contact",
            "3. Low Waterline Contact (Wet Weathered Boulder, Faceted Stones & Creek)",
            (2.90, 0.58, 3.10), (0.65, 0.16, -0.15), 34.0, True, spp,
        ),
        TurntableShot(
            "04_ground_contact_macro",
            "4. Sub-Meter VDB Webbed Root-Collar & Rock Contact Macro",
            (0.35, 1.18, 1.35), (-1.65, 0.58, -0.65), 35.0, True, spp,
        ),
        TurntableShot(
            "05_realtime_1spp",
            "5. Live Real-Time 1-SPP ReSTIR DI/GI + Ada OMM Parity",
            (3.95, 1.55, 5.75), (-1.15, 1.65, -1.65), 26.0, False, 1,
        ),
    ]
    clay_shot = TurntableShot(
        "06_clay_geometry",
        "6. Pure Clay Geometry & Ground-Contact Audit (Zero Maps)",
        (3.95, 1.55, 5.75), (-1.15, 1.65, -1.65), 26.0, True, max(32, spp // 2),
    )
    return shots, clay_shot


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 1 Asset #4: Rebuilt Enclosed Sierra Creek Canyon")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--tile-res", type=int, default=1024)
    ap.add_argument("--atlas-res", type=int, default=2048)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--boulder-glb", type=Path, default=Path("out/gate1_v2_kits/forest_boulder_s101/sierra_granite_boulder_s108.glb"))
    ap.add_argument("--cliff-glb", type=Path, default=Path("out/gate1_v2_kits/bedrock_slab_s101/sierra_granite_bedrock_slab_s101.glb"))
    ap.add_argument("--pine-glb", type=Path, default=Path("out/gate1_pine/ponderosa_pine_s101.glb"))
    ap.add_argument("--stone-dir", type=Path, default=Path("out/gate1_v2_kits"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/gate1_creekbank_v2"))
    ap.add_argument("--sheet-dir", type=Path, default=Path("out/gate1_creekbank_v2"))
    ap.add_argument("--reuse-bake", action="store_true")
    ap.add_argument("--reuse-vdb-tree", action="store_true")
    args = ap.parse_args()

    stone_glbs = sorted(args.stone_dir.glob("creek_stone_v*/sierra_granite_creek_stone_*.glb"))
    print(f"\n=== Gate 1 Rebuilt Sierra Creek Canyon (seed={args.seed}, sculpted_stones={len(stone_glbs)}) ===", flush=True)
    patch = synthesize_gate1_creekbank_patch(
        out_dir=args.out_dir,
        boulder_glb=args.boulder_glb,
        cliff_glb=args.cliff_glb,
        pine_glb=args.pine_glb,
        stone_glbs=stone_glbs or None,
        seed=args.seed,
        tile_res=args.tile_res,
        atlas_res=args.atlas_res,
        reuse_bake=args.reuse_bake,
        reuse_vdb_tree=args.reuse_vdb_tree,
    )
    m = patch.metrics
    print(
        f"  Tris: {m['total_triangles']:,} | Instances: {m['total_instances']} "
        f"(stones={m['cobble_instances']}, shrubs={m['shrub_instances']}, ferns={m['fern_rosettes']}, "
        f"sedges={m['sedge_tussocks']}, deadwood={m['deadwood_branches']}) | "
        f"VDB Open Edges={m['vdb_trunk_open_edges']} | GLB: {m['glb_mb']} MB",
        flush=True,
    )

    shots, clay_shot = make_creekbank_shots(spp=args.spp)
    sheet_path = args.sheet_dir / f"gate1_creekbank_patch_s{args.seed}_lookdev.png"
    title = (
        f"Simulature v2 Gate 1 — Rebuilt Enclosed Sierra Creek Canyon (100% Pure Code | "
        f"{m['total_triangles'] // 1000}K Tris | Single-Piece VDB Webbed Pine + Forest-Patina Slabs/Stones + Dogwood Shrubs)"
    )
    # Warm Sierra afternoon sun (~34 deg elevation) raking across the canyon corridor & conifer crowns
    # with balanced sky-bounce fill (sky_exposure=1.08) so forest shadows & backlit needles read natural and rich!
    lookdev = render_scene_turntable(
        meshes=patch.meshes,
        materials=patch.materials,
        instances=patch.instances,
        out_dir=args.out_dir / "lookdev",
        sheet_path=sheet_path,
        title=title,
        shots=shots,
        clay_shot=clay_shot,
        include_ground=False,
        spp=args.spp,
        sun_dir="0.54,0.56,0.63",
        sky_exposure=1.24,
        exp_comp=0.62,
    )
    print(f"  LookDev Sheet: {sheet_path} (rendered in {lookdev['render_s']}s)", flush=True)
    summary = {"metrics": m, "lookdev": lookdev}
    (args.out_dir / "gate1_creekbank_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
