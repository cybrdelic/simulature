"""Audit the 2K suite against the native scan crop and common trunk lines."""
import json
import shutil
from uuid import uuid4
from simulature.matter.bark import BarkRecipe, generate_bark_pbr
from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
import torch

from simulature.matter.wood import WoodRecipe, anatomy, saw_coordinates

REPO_ROOT = Path(__file__).resolve().parents[2]
root = REPO_ROOT / "out"
qa = REPO_ROOT / "qa"


def luma_stats(rgb):
    y = rgb @ [.2126,.7152,.0722]
    h,w = y.shape
    window = np.outer(np.hanning(h),np.hanning(w))
    power = np.abs(np.fft.fft2((y-(y*window).sum()/window.sum())*window))**2
    fy,fx = np.meshgrid(np.fft.fftfreq(h,240/w),np.fft.fftfreq(w,240/w),indexing="ij")
    f = np.hypot(fx,fy)
    edges = (.025,.10,.5,1.35)
    bands = np.array([power[(f>=lo)&(f<hi)].sum() for lo,hi in zip(edges,edges[1:])])
    return dict(rgb=rgb.mean((0,1)).round(2).tolist(),mean=round(y.mean(),3),std=round(y.std(),3),
                psd_pct=(bands/bands.sum()*100).round(2).tolist(),
                rms_gradient_xy=[round(np.sqrt(np.mean(np.diff(y,axis=i)**2)),3) for i in (1,0)])


def intersections():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.arange(961,device=device)[None,:]/4
    zero = t*0
    def sample(cut,x,y):
        rec = replace(WoodRecipe(),cut=cut,height_mm=240 if cut=="end" else 120)
        return torch.stack(anatomy(rec,*saw_coordinates(rec,x,y)))
    pairs = [
        ("flat-quarter",("flat",t,zero+4),("quarter",t,zero-6)),
        ("flat-end",("flat",zero+120,t/2-60),("end",t/2+60,zero+54)),
        ("quarter-end",("quarter",zero+120,t/2-60),("end",zero+124,t/2))]
    errors = {}
    for name,a,b in pairs:
        errors[name] = (sample(*a)-sample(*b)).abs().max().item()
        assert errors[name] <= 1e-5
    return errors


def check_angles():
    # Sample the exported red channel independently of the packing code.
    errors = {}
    for name in ("pine_flat","pine_quarter","pine_end","walnut_flat"):
        folder = root/name
        recipe = WoodRecipe(**json.loads((folder/"metadata.json").read_text())["recipe"])
        angle = cv2.imread(str(folder/"anisotropy.png"))[::17,::17,2].astype(float)/255*(2*np.pi)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        row,col = torch.meshgrid(torch.arange(0,recipe.res_y,17,device=device),
                                 torch.arange(0,recipe.res_x,17,device=device),indexing="ij")
        xy = (col+.5)*240/2048,(row+.5)*240/2048-recipe.height_mm/2
        tx,ty,tz = anatomy(recipe,*saw_coordinates(recipe,*xy))[12:15]
        dx = ty if recipe.cut=="end" else tx
        dy = ty if recipe.cut=="flat" else tz
        ref = np.arctan2(-dy.cpu().numpy(),dx.cpu().numpy())
        err = np.abs(np.sin(angle-ref))
        assert err.max() < .0124, (name,err.max())
        errors[name] = round(float(np.degrees(np.arcsin(err.max()))),4)
    return errors


def audit():
    needed = ("pine_flat","pine_quarter","pine_end","walnut_flat","ponderosa_bark")
    missing = [n for n in needed if not (root/n/"basecolor.png").is_file()]
    if missing:
        raise SystemExit(f"Missing packs in {root}: {', '.join(missing)}. "
                         "Run `simulature matter --material suite --out out` first.")
    scan_path = REPO_ROOT.parent / "genesis01" / "scan-crop.png"
    full_path = REPO_ROOT.parent / "genesis01" / "reference.jpg"
    has_scan = scan_path.is_file() and full_path.is_file()
    if has_scan:
        scan = cv2.imread(str(scan_path))[:, :, ::-1]
        full = cv2.imread(str(full_path))[:, :, ::-1]
        assert np.array_equal(scan, full[230:479, 1100:1764])
    # Move original seams into the interior before any full-resolution
    # morphology, filtering or derivatives. Compare every encoded channel.
    shifts = (719,513)
    equivariance = {}
    tmp = qa/uuid4().hex
    tmp.mkdir()
    try:
        # Both windows come from the current solver: a pack left in out/ by an older version is not a reference.
        ref_dir, shift_dir = tmp/"ref", tmp/"shift"
        generate_bark_pbr(BarkRecipe(seed=747),ref_dir)
        generate_bark_pbr(BarkRecipe(seed=747),shift_dir,shift_px=shifts)
        for png in shift_dir.glob("*.png"):
            test = cv2.imread(str(png),-1)
            ref = cv2.imread(str(ref_dir/png.name),-1)
            equivariance[png.stem] = int(np.count_nonzero(test!=np.roll(ref,shifts,(1,0))))
    finally:
        shutil.rmtree(tmp)
    assert not any(equivariance.values()),equivariance
    stats = {"max_angle_error_deg":check_angles(),"shift_errors":equivariance,"intersections":intersections(),"maps":{},"seams":{}}
    flat = cv2.imread(str(root / "pine_flat" / "basecolor.png"))[128:896,:,::-1]
    flat = cv2.resize(flat,(664,249),interpolation=cv2.INTER_AREA)
    stats["pine"] = luma_stats(flat)
    if has_scan:
        stats["scan"] = luma_stats(scan)
    for name in ("pine_flat","pine_quarter","pine_end","walnut_flat","ponderosa_bark"):
        folder = root/name
        bark = name == "ponderosa_bark"
        dims = (2048 if bark or name=="pine_end" else 1024,2048)
        for key in ["basecolor","normalGL","roughness","height16","ao"]+([] if bark else ["anisotropy"]):
            a = cv2.imread(str(folder/(key+".png")),cv2.IMREAD_UNCHANGED)
            assert a.shape[:2]==dims and a.dtype==(np.uint16 if key=="height16" else np.uint8)
            if key == "roughness":
                stats["maps"][name] = dict(rough_mean=round(a.mean()/255,4),rough_std=round(a.std()/255,4))
            if bark:
                ratios = []
                for axis in (1,0):
                    diff = np.abs(a.astype('f')-np.roll(a.astype('f'),1,axis=axis))
                    crossing = np.moveaxis(diff,axis,0).reshape(dims[0],-1).mean(1)
                    ratios.append(round(float(crossing[0]/crossing[1:].mean()),4))
                    assert crossing[0] < np.percentile(crossing[1:],99.9), (key,axis)
                stats["seams"][key] = ratios
    (qa/"metrics.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    audit()
