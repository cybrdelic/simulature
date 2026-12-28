"""Simulature Unified CLI — Matter, Surfaces, Inverse Photo-to-Physics & Validation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from simulature.matter.wood import WoodRecipe, generate_wood_pbr, SPECIES_PRESETS
from simulature.matter.bark import BarkRecipe, generate_bark_pbr, generate_bark_suite, BARK_PRESETS
from simulature.matter.architectural import generate_surface_suite
from simulature.matter.geology_soils import generate_geology_soil_suite
from simulature.matter.masonry_metals import generate_masonry_metal_suite
from simulature.matter.geology_physics import generate_geology_physics_suite
from simulature.matter.arch_physics import generate_arch_physics_suite
from simulature.matter.export_interop import export_pbr_interop
from simulature.ecology import BIOME_SPECS, simulate_biome_ecology
from simulature.terrain import synthesize_terrain_splat_pbr
from simulature.flora import (
    SUPPORTED_BOTANICAL_PLANTS,
    SUPPORTED_TREE_SPECIES,
    build_botanical_plant,
    build_species_tree,
)
from simulature.climate.weather_fields import ClimateConfig, solve_climate_fields, apply_climate_weathering_to_pack
from simulature.inverse.photo_to_physics import fit_photo_to_physics
from simulature.validate.verify import audit


def _run_matter(args) -> None:
    if args.res < 128 or args.res % 2 or args.knots < 0 or args.benchmark < 0:
        raise SystemExit("Use even resolution >=128 and nonnegative counts")
    if any(not 0 <= a <= 1 for a in [args.checks, args.wear, args.lichen, args.flaking]):
        raise SystemExit("Use levels between zero and one")
    if args.material == "suite" and args.species:
        raise SystemExit("Suite has fixed species")
    jobs = []

    def wood(name, species, cut):
        if species not in SPECIES_PRESETS:
            raise SystemExit(f"Unknown wood species: {species}")
        end = cut == "end"
        rec = WoodRecipe(
            species=species,
            cut=cut,
            res_x=args.res,
            res_y=args.res if end else args.res // 2,
            height_mm=240 if end else 120,
            knots=args.knots,
            finish=args.finish,
            wear_level=args.wear,
            drying_checks=args.checks,
            spalting=args.spalting,
            seed=args.seed,
        )
        jobs.append((name, generate_wood_pbr, rec))

    if args.material == "suite":
        for cut in ("flat", "quarter", "end"):
            wood("pine_" + cut, "scots_pine", cut)
        wood("walnut_flat", "black_walnut", "flat")
    elif args.material == "wood":
        wood("", args.species or "scots_pine", args.cut)
    if args.material != "wood":
        species = args.species or "ponderosa_pine"
        if species == "all":
            if args.benchmark:
                raise SystemExit("Use a single species with --benchmark")
            summary = generate_bark_suite(
                args.out,
                res=args.res,
                seed=args.seed,
                export_macro_disp=args.macro_disp,
                export_mechanics=args.mechanics,
            )
            print(json.dumps({k: v["elapsed_sec"] for k, v in summary.items()}, indent=2), flush=True)
            return
        if species not in BARK_PRESETS:
            raise SystemExit(f"Unknown bark species: {species} (choices: {list(BARK_PRESETS)} or 'all')")
        jobs.append(
            (
                "ponderosa_bark" if args.material == "suite" else "",
                generate_bark_pbr,
                BarkRecipe(
                    species=species,
                    res=args.res,
                    flaking=args.flaking,
                    lichen=args.lichen,
                    seed=args.seed,
                    export_macro_disp=args.macro_disp,
                    export_mechanics=args.mechanics,
                ),
            )
        )

    timings = {
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "torch": str(torch.__version__),
        "warmups": 1,
        "seconds": {},
    }
    for name, generate, rec in jobs:
        path = args.out / name
        runs = []
        for _ in range(args.benchmark + 1):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            info = generate(rec, path)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            runs.append(round(time.perf_counter() - start, 4))
        if args.benchmark:
            median, p95 = np.percentile(runs[1:], [50, 95])
            record = dict(warmup=runs[0], runs=runs[1:], median=median, p95=p95)
            timings["seconds"][name or path.name] = record
            print(name, record, flush=True)
        else:
            print(path, info["elapsed_sec"], info["height_mm_range"], flush=True)
    if args.benchmark:
        (args.out / "timings.json").write_text(json.dumps(timings, indent=2))


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backwards-compatible invocation: `python -m simulature --material suite --out out`
    if argv and argv[0].startswith("--"):
        argv = ["matter", *argv]

    p = argparse.ArgumentParser(prog="simulature", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("matter", help="Synthesize continuum wood & multi-species bark PBR packs")
    pm.add_argument("--material", choices=["wood", "bark", "suite"], required=True)
    pm.add_argument("--species")
    pm.add_argument("--cut", choices=["flat", "quarter", "rift", "end"], default="flat")
    pm.add_argument("--finish", choices=["raw", "oiled_varnish", "heavy_lacquer"], default="oiled_varnish")
    pm.add_argument("--wear", type=float, default=0.45)
    pm.add_argument("--checks", type=float, default=0.5)
    pm.add_argument("--spalting", type=float, default=0.0, help="Volumetric fungal spalting intensity [0..1]")
    pm.add_argument("--knots", type=int, default=2)
    pm.add_argument("--flaking", type=float, default=0.55)
    pm.add_argument("--lichen", type=float, default=0.22)
    pm.add_argument("--res", type=int, default=2048)
    pm.add_argument("--seed", type=int, default=747)
    pm.add_argument("--macro-disp", action="store_true", help="Export 16-bit macro silhouette displacement map")
    pm.add_argument("--mechanics", action="store_true", help="Export continuum fracture mechanics fields (mechanics.npz)")
    pm.add_argument("--out", type=Path, required=True)
    pm.add_argument("--benchmark", type=int, default=0)

    pw = sub.add_parser("weather", help="Apply GPU climate-coupled coastal/mountain weathering to a PBR pack")
    pw.add_argument("--pack", type=Path, required=True)
    pw.add_argument("--out", type=Path, required=True)
    pw.add_argument("--salinity", type=float, default=0.0)
    pw.add_argument("--precip-mm", type=float, default=920.0)
    pw.add_argument("--years", type=float, default=40.0)
    pw.add_argument("--strength", type=float, default=1.0)

    ps = sub.add_parser("surfaces", help="Generate first-principles CUDA surface suites (arch, geology, masonry, geology_physics, arch_physics, or all)")
    ps.add_argument("--out", type=Path, required=True)
    ps.add_argument("--suite", choices=["arch", "geology", "masonry", "geology_physics", "arch_physics", "all"], default="arch")
    ps.add_argument("--res", type=int, default=2048)

    pb = sub.add_parser("biome", help="Run coupled ecological competition & geomorphology simulation for any of 12 biomes")
    pb.add_argument("--name", choices=list(BIOME_SPECS), default="yosemite_valley")
    pb.add_argument("--res", type=int, default=1024)
    pb.add_argument("--season", choices=["spring", "summer", "autumn", "winter"], default="summer")
    pb.add_argument("--seed", type=int, default=2027)
    pb.add_argument("--out", type=Path, required=True)

    pf = sub.add_parser("flora", help="Inspect or synthesize Simulature's 14 unified 3D tree & 12 biophysical plant species")
    pf.add_argument("--list", action="store_true", help="List all supported 3D trees and biophysical plants")
    pf.add_argument("--species", choices=[*SUPPORTED_TREE_SPECIES, *SUPPORTED_BOTANICAL_PLANTS], default=None)
    pf.add_argument("--seed", type=int, default=101)

    pi = sub.add_parser("inverse", help="Differentiable Photo-to-Physics inverse material fit")
    pi.add_argument("--photo", type=Path, required=True)
    pi.add_argument("--out", type=Path, required=True)
    pi.add_argument("--steps", type=int, default=140)
    pi.add_argument("--res", type=int, default=1024)
    pi.add_argument("--archetype", choices=["auto", "fissured", "granular", "masonry", "fibrous", "corroded"], default="auto")
    pi.add_argument("--wetness", type=float, default=0.0)
    pi.add_argument("--aging", type=float, default=0.0)
    pi.add_argument("--char", type=float, default=0.0)

    pe = sub.add_parser("export", help="Export any Simulature PBR pack to OpenUSD (.usda) & MaterialX 1.38 (.mtlx)")
    pe.add_argument("--pack", type=Path, required=True, help="Directory containing PBR textures")
    pe.add_argument("--out", type=Path, default=None, help="Output directory (defaults to --pack)")
    pe.add_argument("--format", choices=["all", "usd", "mtlx"], default="all")
    pe.add_argument("--stem", default=None, help="Optional triplet stem (e.g. sierra_granite_2k)")
    pe.add_argument("--name", default=None, help="Material prim/node name")
    pe.add_argument("--uv-scale", type=float, default=1.0)
    pe.add_argument("--ior", type=float, default=1.5)
    pe.add_argument("--transmission", type=float, default=0.0)
    pe.add_argument("--clearcoat", type=float, default=0.0)
    pe.add_argument("--sheen", type=float, default=0.0)
    pe.add_argument("--anisotropy", type=float, default=0.0)

    sub.add_parser("validate", help="Run quantitative PBR seam/cut/scan validation gates")

    args = p.parse_args(argv)
    if getattr(args, "res", 128) < 128:
        raise SystemExit("Use --res >= 128")
    if args.cmd == "matter":
        _run_matter(args)
    elif args.cmd == "surfaces":
        if args.suite in ("arch", "all"):
            generate_surface_suite(args.out, res=args.res)
        if args.suite in ("geology", "all"):
            generate_geology_soil_suite(args.out, res=args.res)
        if args.suite in ("masonry", "all"):
            generate_masonry_metal_suite(args.out, res=args.res)
        if args.suite in ("geology_physics", "all"):
            generate_geology_physics_suite(args.out, res=args.res)
        if args.suite in ("arch_physics", "all"):
            generate_arch_physics_suite(args.out, res=args.res)
    elif args.cmd == "biome":
        from PIL import Image
        from simulature.world.gltf_io import lin_to_srgb_u8

        def _u8(a: np.ndarray) -> np.ndarray:
            return (np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8)

        args.out.mkdir(parents=True, exist_ok=True)
        state = simulate_biome_ecology(args.name, season=args.season, seed=args.seed)
        dx = state.extent_m / float(max(state.height_m.shape[1] - 1, 1))
        splat = synthesize_terrain_splat_pbr(
            state.height_m, state.flow_accum, state.water_depth_m, dx,
            tex_res=args.res, biome=args.name, season=args.season,
            snow_mask=state.snow_mask, wildfire_scar=state.wildfire_scar,
        )
        Image.fromarray(lin_to_srgb_u8(splat["albedo_lin"])).save(args.out / f"{args.name}_albedo.png")
        Image.fromarray(_u8(splat["normal_gl"])).save(args.out / f"{args.name}_normal.png")
        rough = _u8(splat["roughness"])
        mr = np.stack([_u8(splat["ao"]), rough, np.zeros_like(rough)], axis=-1)
        Image.fromarray(mr).save(args.out / f"{args.name}_mr.png")
        print(json.dumps({"biome": args.name, "season": args.season, "extent_m": state.extent_m, "ecology": state.metrics, "out": str(args.out)}, indent=2))
    elif args.cmd == "flora":
        if args.list or args.species is None:
            print(json.dumps({"trees_14": list(SUPPORTED_TREE_SPECIES), "biophysical_plants_12": list(SUPPORTED_BOTANICAL_PLANTS)}, indent=2))
        elif args.species in SUPPORTED_TREE_SPECIES:
            tr = build_species_tree(args.species, seed=args.seed)
            print(json.dumps({"species": tr.species, "height_m": tr.height_m, "wood_tris": len(tr.wood_idx) // 3, "bough_instances": len(tr.boughs), "fol3d_tris": 0 if tr.fol_idx is None else len(tr.fol_idx) // 3}, indent=2))
        else:
            pm = build_botanical_plant(args.species, seed=args.seed)
            print(json.dumps({"species": pm.species, "parts": len(pm.parts), "total_tris": sum(len(p[5]) // 3 for p in pm.parts)}, indent=2))
    elif args.cmd == "weather":
        ax_m = np.linspace(-10.0, 10.0, 256)  # 20 m demo slope
        yy, xx = np.meshgrid(ax_m, ax_m, indexing="ij")
        h_demo = (0.12 * yy + 0.6 * np.sin(xx * 0.45) * np.cos(yy * 0.35)).astype(np.float32)
        fields = solve_climate_fields(
            h_demo,
            ClimateConfig(
                annual_precip_mm=args.precip_mm, coastal_salinity=args.salinity, years=args.years,
                cell_size_m=float(ax_m[1] - ax_m[0]),
            ),
        )
        stats = apply_climate_weathering_to_pack(args.pack, args.out, fields, strength=args.strength)
        print(json.dumps(stats, indent=2), flush=True)
    elif args.cmd == "inverse":
        res = fit_photo_to_physics(
            args.photo,
            args.out,
            export_res=args.res,
            steps=args.steps,
            archetype=args.archetype,
            wetness=args.wetness,
            aging=args.aging,
            char_intensity=args.char,
        )
        print(json.dumps(res.__dict__, indent=2))
    elif args.cmd == "export":
        written = export_pbr_interop(
            args.pack, args.out, fmt=args.format, material_name=args.name, stem=args.stem, uv_scale=args.uv_scale,
            ior=args.ior, transmission=args.transmission, clearcoat=args.clearcoat, sheen=args.sheen, anisotropy=args.anisotropy,
        )
        print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
    elif args.cmd == "validate":
        audit()


if __name__ == "__main__":
    main()
