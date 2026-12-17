"""Assemble 1080p30 Photorealistic Explainer Video for Simulature from live Cycles OptiX frames + QA proofs."""
from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "qa" / "video_frames"
OUT_MP4 = ROOT / "qa" / "Simulature_Explainer_1080p.mp4"

W, H = 1920, 1080
FPS = 30
BG = (14, 17, 22)
WHITE = (240, 243, 246)
AMBER = (242, 186, 98)
MINT = (118, 228, 206)
MUTED = (148, 162, 176)


def _font(sz: int, bold: bool = False):
    return ImageFont.truetype(f"C:/Windows/Fonts/{'segoeuib' if bold else 'segoeui'}.ttf", sz)


F_TITLE = _font(68, True)
F_SUB = _font(28, False)
F_H2 = _font(36, True)
F_HUD = _font(22, True)
F_SMALL = _font(19, False)


def fit_box(img: Image.Image, bw: int, bh: int) -> Image.Image:
    s = min(bw / img.width, bh / img.height)
    nw, nh = max(1, int(img.width * s)), max(1, int(img.height * s))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def main() -> None:
    t0 = time.perf_counter()
    wood_pngs = sorted(FRAMES.glob("wood_*.png"))
    bark_pngs = sorted(FRAMES.glob("bark_*.png"))
    assert wood_pngs and bark_pngs, "Run Blender render_explainer_video.py first!"

    scan_img = Image.open(ROOT / "qa/wood_vs_scan_cycles.png").convert("RGB")
    maps_img = Image.open(ROOT / "qa/pbr_maps_sheet.png").convert("RGB")
    bark_sheet = Image.open(ROOT / "qa/bark_trunk_cycles.png").convert("RGB")

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    def put(im: Image.Image):
        proc.stdin.write(im.tobytes())

    # 1. Title Card (0 - 3.0s = 90f) with live bark & wood hero frames
    hero_w = Image.open(wood_pngs[len(wood_pngs) // 2]).convert("RGB").resize((820, 460), Image.Resampling.LANCZOS)
    hero_b = Image.open(bark_pngs[len(bark_pngs) // 3]).convert("RGB").resize((820, 460), Image.Resampling.LANCZOS)
    for f in range(90):
        im = Image.new("RGB", (W, H), BG)
        im.paste(hero_w, (1020, 64))
        im.paste(hero_b, (1020, 554))
        d = ImageDraw.Draw(im)
        d.text((100, 230), "SIMULATURE", font=F_TITLE, fill=WHITE)
        d.text((100, 318), "GPU Continuum & Mesoscale Physics PBR Synthesizer", font=F_SUB, fill=AMBER)
        d.line((100, 376, 940, 376), fill=(52, 64, 78), width=2)
        items = [
            ("Real Physical Scale", "3D growth rings, potential-flow knot deflection, Fickian checking, Darcy stain"),
            ("Sub-Second RTX 4060 CUDA", "Pine 0.26s  •  Walnut 0.37s  •  End-Grain 0.94s  •  Bark 1.34s (2K packs)"),
            ("3D Cross-Cut Continuity", "0.0 mismatch across flat / quarter / end cuts  •  0.71° max fiber error"),
            ("Engine-Ready 6-Channel PBR", "BaseColor, NormalGL, Roughness, Height16, AO, Anisotropy + Blender Cycles QA"),
        ]
        for idx, (k, v) in enumerate(items):
            y = 420 + idx * 102
            d.text((100, y), k, font=F_HUD, fill=MINT)
            d.text((100, y + 32), v, font=F_SMALL, fill=MUTED)
        put(im)

    # 2. Live Cycles OptiX Animated Wood Flyover + Orbiting Raking Light (4.0s = 120f)
    for i, fp in enumerate(wood_pngs):
        raw = Image.open(fp).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(raw)
        d.rectangle((0, 0, W, 92), fill=(12, 15, 20))
        d.text((56, 22), "01  /  LIVE BLENDER 4.5 CYCLES OPTIX  —  3D VIRTUAL SAWING & ANISOTROPIC LIGHT SWEEP", font=F_HUD, fill=AMBER)
        d.text((W - 56, 24), "END GRAIN  →  SCOTS PINE FLAT  →  BLACK WALNUT", font=F_SMALL, fill=MINT, anchor="ra")
        d.rectangle((56, H - 72, W - 56, H - 24), fill=(14, 18, 24))
        d.text((W // 2, H - 58), "Real 16-bit Displacement  •  Physical Fiber Anisotropy Map  •  Zero Procedural Noise Shortcuts  •  0.26–0.94 s / 2K Pack", font=F_SMALL, fill=WHITE, anchor="ma")
        put(raw)

    # 3. Live Cycles OptiX Rotating Displaced 3D Ponderosa Pine Trunk (4.0s = 120f)
    for i, fp in enumerate(bark_pngs):
        raw = Image.open(fp).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(raw)
        d.rectangle((0, 0, W, 92), fill=(12, 15, 20))
        d.text((56, 22), "02  /  LIVE BLENDER 4.5 CYCLES OPTIX  —  HOOP-STRESS RHYTIDOME BARK FRACTURE (360° DISPLACED TRUNK)", font=F_HUD, fill=AMBER)
        d.text((W - 56, 24), "-20.3 to +6.3 mm TRUE DISPLACEMENT  •  0 WRAP MISMATCHES", font=F_SMALL, fill=MINT, anchor="ra")
        d.rectangle((56, H - 72, W - 56, H - 24), fill=(14, 18, 24))
        d.text((W // 2, H - 58), "Irreversible Hoop-Tension Fracture  •  Interlocking Angular Cork Plates  •  Flake Delamination & Lichen  •  1.34 s / 2K Pack", font=F_SMALL, fill=WHITE, anchor="ma")
        put(raw)

    # 4. Scan Calibration & 6-Channel PBR Proof Showcase (5.0s = 150f)
    sc_fit = fit_box(scan_img, 880, 880)
    mp_fit = fit_box(maps_img, 880, 880)
    for f in range(150):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((64, 32), "03  /  CALIBRATED SCAN VALIDATION & 6-CHANNEL PBR PACKS", font=F_HUD, fill=WHITE)
        d.text((W - 64, 34), "POLY HAVEN COATED PINE RGB: 89.36 vs 89.29  •  LUMA: 53.76 vs 53.78", font=F_SMALL, fill=MINT, anchor="ra")
        d.line((64, 88, W - 64, 88), fill=(48, 62, 76), width=2)
        im.paste(sc_fit, (64 + (880 - sc_fit.width) // 2, 108 + (880 - sc_fit.height) // 2))
        im.paste(mp_fit, (976 + (880 - mp_fit.width) // 2, 108 + (880 - mp_fit.height) // 2))
        d.text((W // 2, H - 44), "Now powering CybrVybe Isla Vista (Asphalt, Concrete, Stucco, Weathered Cedar Fences, Shakes, Cast Iron & Coastal Bark)", font=F_HUD, fill=AMBER, anchor="ma")
        put(im)

    proc.stdin.close()
    rc = proc.wait()
    print(f"Finished {OUT_MP4} (rc={rc}, {OUT_MP4.stat().st_size / 1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
