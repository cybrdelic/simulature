"""Biome #2 Proof Runner — 256 m Red-Rock Navajo Sandstone Canyon + 2 km Monument-Valley Mesa Horizon (AgX 1080p)."""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import time
from pathlib import Path

from simulature.lookdev.turntable import DEFAULT_ENGINE_EXE, TurntableShot, render_scene_turntable

BRAIN_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\a3b5d679-32ed-404d-8182-3ee876ee1ce7")
OUT_DIR = Path("out/biome2_redrock_canyon")


def _build() -> dict:
    import torch
    from simulature.biomes.redrock import build_redrock_canyon_world, solve_redrock_canyon_world

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = solve_redrock_canyon_world(seed=202)
    print(f"[Biome2] Solver complete: {json.dumps(state.metrics)}", flush=True)
    res = build_redrock_canyon_world(state, OUT_DIR, matsynth_dir=Path("out/biome2_redrock_mats"))
    print(f"[Biome2] GLB assembled: {json.dumps(res.metrics)}", flush=True)
    meta = {
        "glb_path": str(res.glb_path),
        "gy_jun": float(state.sample_field(state.elev_m, -3.15, -0.45)),
        "build_metrics": res.metrics,
    }
    (OUT_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del state, res
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def _render(meta: dict) -> None:
    glb_path = Path(meta["glb_path"])
    gy_jun = float(meta["gy_jun"])

    shots = [
        TurntableShot(
            "01_redrock_hero_canyon",
            "1. Navajo Sandstone Canyon & Emerald Oasis Wash -> Hero Mesa Horizon (128 spp AgX)",
            (2.60, 1.85, 8.20), (-0.40, 2.25, -10.0), 26.0, True, 128, dof=False,
        ),
        TurntableShot(
            "02_redrock_macro_juniper",
            "2. Sub-Meter Macro: Stratified Red Sandstone, Shredded Juniper Bark & Wind Sand (44mm f/3.2)",
            (-0.35, gy_jun + 0.92, 2.45), (-3.15, gy_jun + 0.45, -0.45), 44.0, True, 64,
            dof=True, fstop=3.2, focus_m=3.9,
        ),
        TurntableShot(
            "03_redrock_waterline_oasis",
            "3. Low Arroyo Waterline: Mirror Emerald Wash Reflecting Red Cliffs & Mesa (30mm)",
            (1.95, 0.68, 5.80), (0.10, 1.80, -10.5), 30.0, True, 64, dof=False,
        ),
        TurntableShot(
            "04_redrock_wide_mesas",
            "4. Wide Colorado Plateau Vista: 256 m Terraced Box Canyon & 2 km Flat-Topped Mesas",
            (24.0, 32.0, 56.0), (-10.0, 28.0, -165.0), 26.0, True, 48,
        ),
        TurntableShot(
            "05_redrock_upstream_360",
            "5. Upstream Bank Looking South Down Red-Rock Canyon (360 Verification)",
            (3.20, 2.20, -9.50), (-1.20, 1.65, 4.50), 30.0, True, 48,
        ),
        TurntableShot(
            "06_redrock_realtime_1spp",
            "6. Live Real-Time 1-SPP ReSTIR DI/GI + Ada OMM + DLSS 4.5 RR Parity",
            (2.60, 1.85, 8.20), (-0.40, 2.25, -10.0), 26.0, False, 1,
        ),
    ]
    sheet_path = BRAIN_DIR / "biome2_redrock_canyon_lookdev.png"
    ld = render_scene_turntable(
        meshes=[], materials=[], instances=None,
        prebuilt_glb=glb_path, out_dir=OUT_DIR / "lookdev", sheet_path=sheet_path,
        title="Simulature v2 Biome #2 — Red-Rock Navajo Sandstone Canyon & 2 km Mesa Horizon (Pure-Code AgX 1080p)",
        shots=shots, include_ground=False, include_clay=False,
        width=1920, height=1080,
        sun_dir="0.46,0.56,0.69", sun_intensity=185000.0, sun_color="1.0,0.80,0.48",
        sky_exposure=1.30, exp_comp=1.10, fog_density=0.0015, cloud_cover=0.18,
        tone_mapper="agx", contrast=1.10, saturation=1.08, caustics=1.35,
    )
    print(f"[Biome2] LookDev rendered in {ld['render_s']}s -> {sheet_path}", flush=True)
    for slug, dst in [
        ("01_redrock_hero_canyon", "biome2_redrock_hero.png"),
        ("02_redrock_macro_juniper", "biome2_redrock_macro.png"),
        ("03_redrock_waterline_oasis", "biome2_redrock_waterline.png"),
        ("04_redrock_wide_mesas", "biome2_redrock_wide_mesas.png"),
    ]:
        src = Path(ld["panels"][slug])
        if src.exists():
            shutil.copy2(src, BRAIN_DIR / dst)

    # Live 1080p 0.67x DLSS RR Real-Time Parity Capture
    rt_png = BRAIN_DIR / "biome2_redrock_1080p_rt.png"
    cmd = [
        str(DEFAULT_ENGINE_EXE), "--headless", "--gltf", str(glb_path.resolve()),
        "--width", "1920", "--height", "1080", "--dlss", "rr", "--scale", "0.67",
        "--cam-pos", "2.60,1.85,8.20", "--cam-target", "-0.40,2.25,-10.0", "--focal", "26.0",
        "--sun-dir", "0.46,0.56,0.69", "--sun-intensity", "185000", "--sun-color", "1.0,0.80,0.48",
        "--sky-exposure", "1.30", "--cloud-cover", "0.18", "--fog", "0.0015", "--caustics", "1.35",
        "--tone-mapper", "agx", "--contrast", "1.10", "--saturation", "1.08", "--exp-comp", "1.10",
        "--frames", "60", "--render-frame", str(rt_png),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(DEFAULT_ENGINE_EXE.parent.parent))
    assert res.returncode == 0 and rt_png.exists(), f"1080p RT capture failed: {res.stderr[-500:]}"
    for ln in ((res.stdout or "") + "\n" + (res.stderr or "")).splitlines():
        if any(k in ln for k in ("Loaded ", "VRAM", "OMM", "Scene active material")):
            print("  " + ln.strip(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()
    if args.build_only:
        _build()
    elif args.render_only:
        meta = json.loads((OUT_DIR / "build_meta.json").read_text(encoding="utf-8"))
        _render(meta)
    else:
        meta = _build()
        _render(meta)


if __name__ == "__main__":
    main()
