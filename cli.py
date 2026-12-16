"""Generate single packs or the complete Track 3B set."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from wood_physics import WoodRecipe, generate_wood_pbr, SPECIES_PRESETS
from bark_physics import BarkRecipe, generate_bark_pbr, BARK_PRESETS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--material", choices=["wood", "bark", "suite"], required=True)
    p.add_argument("--species")
    p.add_argument("--cut", choices=["flat", "quarter", "rift", "end"], default="flat")
    p.add_argument("--finish", choices=["raw", "oiled_varnish", "heavy_lacquer"], default="oiled_varnish")
    p.add_argument("--wear", type=float, default=.45)
    p.add_argument("--checks", type=float, default=.5)
    p.add_argument("--knots", type=int, default=2)
    p.add_argument("--flaking", type=float, default=.55)
    p.add_argument("--lichen", type=float, default=.22)
    p.add_argument("--res", type=int, default=2048)
    p.add_argument("--seed", type=int, default=747)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--benchmark", type=int, default=0, help="Measured runs after one warm-up")
    args = p.parse_args()
    if args.res < 128 or args.res % 2 or args.knots < 0 or args.benchmark < 0:
        p.error("Use even resolution >=128 and nonnegative counts")
    if any(not 0 <= a <= 1 for a in [args.checks,args.wear,args.lichen,args.flaking]):
        p.error("Use levels between zero and one")
    if args.material == "suite" and args.species:
        p.error("Suite has fixed species")
    jobs = []
    def wood(name, species, cut):
        if species not in SPECIES_PRESETS:
            p.error("Unknown wood species")
        end = cut == "end"
        rec = WoodRecipe(species=species, cut=cut, res_x=args.res,
                         res_y=args.res if end else args.res//2, height_mm=240 if end else 120,
                         knots=args.knots, finish=args.finish, wear_level=args.wear,
                         drying_checks=args.checks, seed=args.seed)
        jobs.append((name,generate_wood_pbr,rec))

    if args.material == "suite":
        for cut in ("flat","quarter","end"):
            wood("pine_"+cut,"scots_pine",cut)
        wood("walnut_flat","black_walnut","flat")
    elif args.material == "wood":
        wood("",args.species or "scots_pine",args.cut)
    if args.material != "wood":
        species = args.species or "ponderosa_pine"
        if species not in BARK_PRESETS:
            p.error("Unknown bark species")
        jobs.append(("ponderosa_bark" if args.material == "suite" else "",generate_bark_pbr,
                     BarkRecipe(species=species,res=args.res,flaking=args.flaking,
                                lichen=args.lichen,seed=args.seed)))

    timings = {"device":torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
               "torch":str(torch.__version__), "warmups":1, "seconds":{}}
    for name,generate,rec in jobs:
        path = args.out/name
        runs = []
        for _ in range(args.benchmark+1):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            info = generate(rec,path)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            runs.append(round(time.perf_counter()-start,4))
        if args.benchmark:
            median,p95 = np.percentile(runs[1:],[50,95])
            record = dict(warmup=runs[0],runs=runs[1:],median=median,p95=p95)
            timings["seconds"][name or path.name] = record
            print(name,record,flush=True)
        else:
            print(path, info["elapsed_sec"],info["height_mm_range"],flush=True)
    if args.benchmark:
        (args.out/"timings.json").write_text(json.dumps(timings,indent=2))


if __name__ == "__main__":
    main()
