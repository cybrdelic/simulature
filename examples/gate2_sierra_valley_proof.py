"""Gate 2 Solver-Stage Proof — 256 m Coupled Sierra Valley + 2 km Granite Horizon + Real-Time 1-SPP & 6-Lighting Audit."""
from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from simulature.lookdev.turntable import (
    DEFAULT_ENGINE_EXE,
    TurntableShot,
    render_scene_turntable,
)


BRAIN_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\a3b5d679-32ed-404d-8182-3ee876ee1ce7")
OUT_DIR = Path("out/gate2_photoreal_valley")
VDB_CACHE = Path("out/gate1_creekbank_v2/hero_vdb_pine")
KIT_DIR = Path("out/gate1_v2_kits")
PHOTOREAL_KIT_DIR = Path("out/gate2_photoreal_kits")


def _run_1080p_realtime_benchmark(glb_path: Path, out_png: Path, cam_pos: tuple[float, float, float], cam_tgt: tuple[float, float, float], focal_mm: float) -> dict:
    """Measure verified 1920x1080 real-time 1-SPP ReSTIR DI/GI + DLSS 4.5 RR GPU ms / FPS / VRAM on RTX 4060 Laptop."""
    glb_path = glb_path.resolve()
    out_png = out_png.resolve()
    aether_cache = glb_path.with_name(glb_path.name + ".aether")
    if aether_cache.exists():
        aether_cache.unlink()
    p = f"{cam_pos[0]:.4f},{cam_pos[1]:.4f},{cam_pos[2]:.4f}"
    t = f"{cam_tgt[0]:.4f},{cam_tgt[1]:.4f},{cam_tgt[2]:.4f}"
    cmd = [
        str(DEFAULT_ENGINE_EXE), "--headless",
        "--gltf", str(glb_path),
        "--width", "1920", "--height", "1080",
        "--dlss", "rr", "--scale", "0.67",
        "--cam-pos", p, "--cam-target", t, "--focal", f"{focal_mm:.2f}",
        "--sun-dir", "0.52,0.54,0.66", "--sun-intensity", "185000",
        "--sun-color", "1.0,0.77,0.42", "--sky-exposure", "1.36",
        "--cloud-cover", "0.26", "--fog", "0.0052", "--caustics", "1.35",
        "--tone-mapper", "agx", "--contrast", "1.08", "--saturation", "1.06",
        "--exp-comp", "1.22",
        "--frames", "60", "--render-frame", str(out_png),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DEFAULT_ENGINE_EXE.parent.parent))
    wall_s = time.perf_counter() - t0
    if aether_cache.exists():
        aether_cache.unlink()
    log = (res.stdout or "") + "\n" + (res.stderr or "")
    (out_png.parent / "rt_1080p_bench.log").write_text(log, encoding="utf-8")
    # Parse GPU timing / FPS / VRAM / BLAS lines if present in engine log
    info: dict = {"rc": res.returncode, "wall_s": round(wall_s, 2), "out_png": str(out_png)}
    for pat, key in [
        (r"([0-9]+\.[0-9]+)\s*FPS", "fps_matches"),
        (r"([0-9]+\.[0-9]+)\s*ms", "ms_matches"),
        (r"([0-9,]+)\s*MiB", "vram_mib_matches"),
    ]:
        m = re.findall(pat, log)
        if m:
            info[key] = m[-6:]
    # Also extract summary lines containing FPS / VRAM / BLAS / Scene / Render
    summary_lines = [ln.strip() for ln in log.splitlines() if any(k in ln for k in ("FPS", "VRAM", "BLAS", "MiB", "Triangles", "Render", "DLSS", "OMM", "avg", "frame"))]
    info["summary_lines"] = summary_lines[-20:]
    return info


def _run_6_lighting_audit(glb_path: Path, out_dir: Path, sheet_path: Path, cam_pos: tuple[float, float, float], cam_tgt: tuple[float, float, float], focal_mm: float, spp: int = 48) -> dict:
    """Render 6 distinct physical lighting conditions on the full 256 m Sierra Valley + 2 km Horizon."""
    glb_path = glb_path.resolve()
    out_dir = out_dir.resolve()
    sheet_path = sheet_path.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    aether_cache = glb_path.with_name(glb_path.name + ".aether")
    if aether_cache.exists():
        aether_cache.unlink()

    conds = [
        ("01_golden_hour",  "1. Golden Hour Raking Sun (33 deg + AgX Filmic HDR)",   "0.52,0.54,0.66", "185000", "1.0,0.77,0.42",  "1.36", "0.26", "0.0052", "1.22"),
        ("02_backlit_gold", "2. V-Notch Backlit God-Rays (37 deg Down Canyon)",       "0.24,0.60,-0.76","188000", "1.0,0.80,0.46",  "1.32", "0.26", "0.0056", "1.32"),
        ("03_high_noon",    "3. High-Noon Overhead Sun (68 deg + Bright Stream)",     "0.22,0.93,0.30", "140000", "1.0,0.97,0.90",  "1.26", "0.24", "0.0032", "0.92"),
        ("04_raking_side",  "4. Dramatic Cross-Side Raking Sun (Long Shadows)",       "0.68,0.46,0.56", "186000", "1.0,0.75,0.40",  "1.24", "0.28", "0.0052", "1.24"),
        ("05_overcast",     "5. Soft Alpine Overcast (Zero Direct Shadows)",          "0.20,0.82,0.54", "24000",  "0.92,0.95,1.0",  "1.85", "0.78", "0.0048", "1.72"),
        ("06_blue_hour",    "6. Sierra Twilight / Blue Hour (Deep Alpine Mist)",      "-0.68,0.18,-0.71","22000", "1.0,0.68,0.42",  "1.55", "0.28", "0.0056", "2.65"),
    ]
    W, H = 960, 540
    p = f"{cam_pos[0]:.4f},{cam_pos[1]:.4f},{cam_pos[2]:.4f}"
    t = f"{cam_tgt[0]:.4f},{cam_tgt[1]:.4f},{cam_tgt[2]:.4f}"
    imgs: list[tuple[Path, str]] = []
    for slug, lbl, sdir, sint, scol, skye, cld, fog, exp in conds:
        op = out_dir / f"{slug}.png"
        cmd = [
            str(DEFAULT_ENGINE_EXE), "--daemon", "--reference",
            "--gltf", str(glb_path),
            "--width", str(W), "--height", str(H),
            "--sun-dir", sdir, "--sun-intensity", sint,
            "--sun-color", scol, "--sky-exposure", skye,
            "--cloud-cover", cld, "--fog", fog, "--caustics", "1.35",
            "--tone-mapper", "agx", "--contrast", "1.06", "--saturation", "1.05",
            "--exp-comp", exp,
        ]
        script = f"cam {p} {t} {focal_mm:.2f}\npng {op.as_posix()} {spp}\nquit\n"
        res = subprocess.run(cmd, input=script, capture_output=True, text=True, cwd=str(DEFAULT_ENGINE_EXE.parent.parent))
        if res.returncode != 0 or not op.exists():
            raise RuntimeError(f"Lighting shot {slug} failed (rc={res.returncode}): {res.stderr[-800:]}")
        imgs.append((op, lbl))

    if aether_cache.exists():
        aether_cache.unlink()

    pad, hdr, top_h = 12, 32, 48
    sheet = Image.new("RGB", (W * 3 + pad * 4, top_h + (H + hdr) * 2 + pad * 3), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 22)
        f_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 15)
    except Exception:
        f_title = f_hdr = ImageFont.load_default()
    draw.text((pad, 11), "Simulature v2 Gate 2 — 6-Condition Physical Lighting Audit (256 m Coupled Valley + 2 km Sierra Peaks)", fill=(240, 244, 248), font=f_title)
    for i, (im_p, lbl) in enumerate(imgs):
        r, c = divmod(i, 3)
        x = pad + c * (W + pad)
        y = top_h + pad + r * (H + hdr + pad)
        draw.rectangle([x, y, x + W, y + hdr], fill=(26, 30, 36))
        draw.text((x + 8, y + 7), lbl, fill=(215, 228, 240), font=f_hdr)
        sheet.paste(Image.open(im_p).convert("RGB"), (x, y + hdr))
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path)
    return {"lighting_sheet": str(sheet_path)}


def _build_world() -> dict:
    """Phase A: Run coupled GPU solver + assemble GLB in an isolated process so PyTorch RAM/VRAM is fully freed before rendering."""
    import torch
    from simulature.sim.sierra_world_solver import solve_sierra_valley_world
    from simulature.world.sierra_valley_builder import build_sierra_valley_world

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cached Hero VDB Pine root splines (so solver computes EXACT 2D root_sdf_m before placing 3D ferns & moss!)
    vdb_json = VDB_CACHE / "_blender_tree_sculpt_result.json"
    root_splines = json.loads(vdb_json.read_text(encoding="utf-8")).get("root_splines_yup") if vdb_json.exists() else None
    print(f"[Gate2] Loaded {len(root_splines) if root_splines else 0} hero VDB root splines from cache.", flush=True)

    # 2. Run Coupled GPU Multi-Physics Sierra Valley Solver!
    diag_path = BRAIN_DIR / "gate2_solver_fields_audit.png"
    state = solve_sierra_valley_world(
        root_splines_yup=root_splines,
        seed=101,
        valley_size_m=256.0,
        valley_n=512,
        horizon_size_m=2048.0,
        horizon_n=768,
        diagnostic_sheet_path=diag_path,
    )
    print(f"[Gate2] Solver complete: {json.dumps(state.metrics)}", flush=True)

    # 3. Assemble Full 256 m Valley + 2 km Sierra Granite Mountain Horizon GLB with 3 Re-Sculpted Weathered Boulders!
    pr_boulders = [
        PHOTOREAL_KIT_DIR / "boulder_v0/sierra_granite_boulder_s108.glb",
        PHOTOREAL_KIT_DIR / "boulder_v1/sierra_granite_boulder_s217.glb",
        PHOTOREAL_KIT_DIR / "boulder_v2/sierra_granite_boulder_s331.glb",
    ]
    boulder_glbs = pr_boulders if all(p.exists() for p in pr_boulders) else [KIT_DIR / "forest_boulder_s101/sierra_granite_boulder_s108.glb"]
    pr_slab = PHOTOREAL_KIT_DIR / "bedrock_slab_v0/sierra_granite_bedrock_slab_s101.glb"
    cliff_glb = pr_slab if pr_slab.exists() else (KIT_DIR / "bedrock_slab_s101/sierra_granite_bedrock_slab_s101.glb")
    stone_glbs = [
        KIT_DIR / "creek_stone_v0/sierra_granite_creek_stone_s131.glb",
        KIT_DIR / "creek_stone_v1/sierra_granite_creek_stone_s150.glb",
        KIT_DIR / "creek_stone_v2/sierra_granite_creek_stone_s169.glb",
    ]
    res = build_sierra_valley_world(
        state, OUT_DIR,
        boulder_glb=boulder_glbs[0],
        boulder_glbs=boulder_glbs,
        cliff_glb=cliff_glb,
        stone_glbs=stone_glbs,
        vdb_cache_dir=VDB_CACHE,
        matsynth_dir=Path("out/gate2_matsynth_photoreal"),
        botsynth_dir=Path("out/gate2_botsynth_photoreal"),
        reuse_vdb_tree=True,
    )
    print(f"[Gate2] World GLB assembled: {json.dumps(res.metrics)}", flush=True)

    meta = {
        "glb_path": str(res.glb_path),
        "gy_root": float(state.sample_field(state.elev_m, -1.60, -0.60)),
        "gy_up": float(state.sample_field(state.elev_m, 3.55, -7.80)),
        "build_metrics": res.metrics,
    }
    (OUT_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del state, res
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def _render_world(meta: dict, skip_lighting: bool = False) -> None:
    """Phase B: Render LookDev + 1080p RT + 6-Lighting Audit in a clean zero-PyTorch process."""
    glb_path = Path(meta["glb_path"])
    gy_root = float(meta["gy_root"])
    gy_up = float(meta["gy_up"])
    build_metrics = meta["build_metrics"]

    # 4. Render 6-Panel Gate 2 Valley LookDev Sheet (NATIVE 1920x1080 Full HD, sharp landscape focus on wide vista!)
    shots = [
        TurntableShot(
            "01_hero_vista_peaks",
            "1. Hero Creekbank 1080p -> Flaky Bark, Crisp Glossy Foliage, Clear Creek & Craggy Peak (256 spp)",
            (3.45, 1.68, 7.15), (-0.50, 1.85, -7.50), 27.0, True, 256,
            dof=False,
        ),
        TurntableShot(
            "02_macro_roots_3dferns_moss",
            "2. Sub-Meter Macro 1080p: Dry Flaky Jigsaw Bark, Seamless Roots & Slender 3D Sedges (44mm f/3.2)",
            (0.45, gy_root + 0.72, 1.48), (-1.58, gy_root + 0.16, -0.58), 44.0, True, 64,
            dof=True, fstop=3.2, focus_m=2.85,
        ),
        TurntableShot(
            "03_waterline_whitewater_foam",
            "3. Low Waterline 1080p: Silky Mirror Creek & Golden Submerged Cobbles (30mm)",
            (2.35, 0.72, 5.45), (0.05, 1.45, -7.50), 30.0, True, 64,
            dof=False,
        ),
        TurntableShot(
            "04_wide_valley_2km_horizon",
            "4. Wide Alpine Vista 1080p: Sunlit Terraced Yosemite Peaks & Misty Forest Canopy",
            (26.0, 34.0, 52.0), (-18.0, 26.0, -145.0), 26.0, True, 48,
        ),
        TurntableShot(
            "05_opposite_upstream_corridor",
            "5. Upstream Bank Looking Down Sunlit Forested Creek Corridor (360 Audit)",
            (3.65, gy_up + 1.55, -7.80), (-1.10, 1.30, 0.85), 32.0, True, 48,
        ),
        TurntableShot(
            "06_realtime_1spp_restir",
            "6. Live Real-Time 1-SPP ReSTIR DI/GI + Ada OMM + DLSS 4.5 RR Parity",
            (3.45, 1.68, 7.15), (-0.50, 1.85, -7.50), 27.0, False, 1,
        ),
    ]
    lookdev_dir = OUT_DIR / "lookdev"
    sheet_path = BRAIN_DIR / "gate2_sierra_valley_lookdev.png"
    ld_stats = render_scene_turntable(
        meshes=[],
        materials=[],
        instances=None,
        prebuilt_glb=glb_path,
        out_dir=lookdev_dir,
        sheet_path=sheet_path,
        title="Simulature v2 Gate 2 — Native 1080p Full-HD Golden-Hour Sierra Creek Composition",
        shots=shots,
        include_ground=False,
        include_clay=False,
        width=1920,
        height=1080,
        sun_dir="0.52,0.54,0.66",
        sun_intensity=185000.0,
        sun_color="1.0,0.77,0.42",
        sky_exposure=1.36,
        exp_comp=1.22,
        fog_density=0.0052,
        cloud_cover=0.26,
        tone_mapper="agx",
        contrast=1.08,
        saturation=1.06,
        caustics=1.35,
    )
    print(f"[Gate2] LookDev sheet rendered in {ld_stats['render_s']}s -> {sheet_path}", flush=True)

    # Copy individual full-res key views directly into Brain artifacts dir for high-res pixel QA
    for slug, dst_name in [
        ("01_hero_vista_peaks", "gate2_valley_hero.png"),
        ("02_macro_roots_3dferns_moss", "gate2_valley_macro.png"),
        ("03_waterline_whitewater_foam", "gate2_valley_waterline.png"),
        ("04_wide_valley_2km_horizon", "gate2_valley_wide_horizon.png"),
        ("06_realtime_1spp_restir", "gate2_valley_realtime_1spp.png"),
    ]:
        src = Path(ld_stats["panels"][slug])
        if src.exists():
            shutil.copy2(src, BRAIN_DIR / dst_name)

    # 5. Live 1920x1080 Real-Time 1-SPP FPS & VRAM Benchmark on RTX 4060 Laptop (DLSS 4.5 RR Quality 0.67x)!
    rt_bench = _run_1080p_realtime_benchmark(
        glb_path,
        BRAIN_DIR / "gate2_valley_1080p_rt.png",
        (3.45, 1.68, 7.15), (-0.50, 1.85, -7.50), 27.0,
    )
    print(f"[Gate2] 1080p RT Benchmark: {json.dumps(rt_bench, indent=2)}", flush=True)

    # 6. 6-Condition Physical Multi-Lighting Audit on the Full Solver Valley!
    lt_stats = {}
    if not skip_lighting:
        lt_stats = _run_6_lighting_audit(
            glb_path,
            OUT_DIR / "lighting_6cond",
            BRAIN_DIR / "gate2_lighting_hero_6cond.png",
            (3.45, 1.68, 7.15), (-0.50, 1.85, -7.50), 27.0,
            spp=48,
        )
        print(f"[Gate2] 6-Lighting Audit complete: {lt_stats}", flush=True)

    summary = {"build": build_metrics, "lookdev_s": ld_stats["render_s"], "rt_1080p": rt_bench, "lighting": lt_stats}
    (OUT_DIR / "gate2_proof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--lighting-only", action="store_true")
    ap.add_argument("--skip-lighting", action="store_true")
    args = ap.parse_args()

    if args.lighting_only:
        meta = json.loads((OUT_DIR / "build_meta.json").read_text(encoding="utf-8"))
        lt_stats = _run_6_lighting_audit(
            Path(meta["glb_path"]),
            OUT_DIR / "lighting_6cond",
            BRAIN_DIR / "gate2_lighting_hero_6cond.png",
            (3.45, 1.68, 7.15), (-0.50, 1.85, -7.50), 27.0,
            spp=48,
        )
        print(f"[Gate2] 6-Lighting Audit complete: {lt_stats}", flush=True)
    elif args.render_only:
        meta = json.loads((OUT_DIR / "build_meta.json").read_text(encoding="utf-8"))
        _render_world(meta, skip_lighting=args.skip_lighting)
    elif args.build_only:
        _build_world()
    else:
        meta = _build_world()
        _render_world(meta, skip_lighting=args.skip_lighting)


if __name__ == "__main__":
    main()
