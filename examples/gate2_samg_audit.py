"""Run SamG Quantitative Spatial, Terrain-Edge, UV-Stretch, Clustering & 4x3 Tile-Diff QA on Gate 2 Valley."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from simulature.foundry.gltf_pack import load_glb_kit
from simulature.qa.spatial_audit import run_full_spatial_audit
from simulature.sim.sierra_world_solver import solve_sierra_valley_world

BRAIN_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\a3b5d679-32ed-404d-8182-3ee876ee1ce7")
OUT_DIR = Path("out/gate2_photoreal_valley")
VDB_CACHE = Path("out/gate1_creekbank_v2/hero_vdb_pine")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", type=Path, default=BRAIN_DIR / "gate2_valley_hero.png")
    ap.add_argument("--reference", type=Path, default=BRAIN_DIR / "gate2_hero_photo_oracle.png")
    ap.add_argument("--heatmap-out", type=Path, default=BRAIN_DIR / "gate2_samg_spatial_heatmap.png")
    ap.add_argument("--tile-diff-out", type=Path, default=BRAIN_DIR / "gate2_samg_tile_diff_audit.png")
    ap.add_argument("--json-out", type=Path, default=OUT_DIR / "samg_spatial_audit.json")
    ap.add_argument("--skip-glb-uv", action="store_true")
    args = ap.parse_args()

    vdb_json = VDB_CACHE / "_blender_tree_sculpt_result.json"
    root_splines = json.loads(vdb_json.read_text(encoding="utf-8")).get("root_splines_yup") if vdb_json.exists() else None

    state = solve_sierra_valley_world(
        root_splines_yup=root_splines,
        seed=101,
        valley_size_m=256.0,
        valley_n=512,
        horizon_size_m=2048.0,
        horizon_n=768,
        diagnostic_sheet_path=None,
    )

    meshes = None
    glb_p = OUT_DIR / "sierra_valley_s101.glb"
    if (not args.skip_glb_uv) and glb_p.exists():
        meshes, _ = load_glb_kit(glb_p)

    report = run_full_spatial_audit(
        state,
        meshes=meshes,
        cam_pos=(3.45, 1.68, 7.15),
        cam_target=(-0.50, 1.85, -7.50),
        focal_mm=27.0,
        render_png=args.render,
        reference_png=args.reference if args.reference.exists() else None,
        heatmap_out=args.heatmap_out,
        tile_diff_out=args.tile_diff_out,
        json_out=args.json_out,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
