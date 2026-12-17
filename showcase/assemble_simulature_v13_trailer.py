"""Assemble Simulature v14 Kino CinemaScope 4-Scale Showcase Trailer (1920x816 @ 24fps).

Generates Beat 1 (Gate 1 optical microscope zoom on pinus_v10_zeiss_2k.png), adds crisp
minimal film lower-thirds + seamless crossfades across Beats 1->2->3->4, and encodes
H.264 CinemaScope MP4 via FFmpeg.
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
OUT = ROOT / "out" / "simulature_v10_micro"
FRAMES_ROOT = OUT / "trailer_v13_frames"
MP4_OUT = OUT / "SIMULATURE_V15_KINO_SHOWCASE_CINEMASCOPE.mp4"
FFMPEG = r"C:\Users\alexf\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe"

W, H = 1920, 816
FPS = 24
XFADE = 14  # 0.58s smooth film dissolve between beats


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for p in (
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def generate_beat1_frames(n_frames: int = 108) -> list[Image.Image]:
    """Smooth Zeiss optical microscope zoom from full circular stem cross-section into staggered xylem tracheids."""
    src = Image.open(OUT / "pinus_v10_zeiss_2k.png").convert("RGB")
    # Pad square slide smoothly into 2.35:1 slide glass so full circular stem sits gracefully on start frame
    sw, sh = src.size
    canvas_w = int(round(sh * (W / H)))  # ~4818 px wide
    slide = Image.new("RGB", (canvas_w, sh), (235, 237, 236))
    x_off = (canvas_w - sw) // 2
    slide.paste(src, (x_off, 0))

    # Start: full stem centered; End: 3.3x macro zoom into lignified rose-magenta xylem tracheids, resin canals & cambium
    cx0, cy0, w0 = canvas_w * 0.5, sh * 0.50, float(canvas_w)
    cx1, cy1, w1 = x_off + sw * 0.67, sh * 0.46, float(canvas_w) / 3.35

    frames = []
    for i in range(n_frames):
        u = smoothstep(i / max(1, n_frames - 1))
        cx = cx0 + (cx1 - cx0) * u
        cy = cy0 + (cy1 - cy0) * u
        cw = w0 + (w1 - w0) * u
        ch = cw * (H / W)
        x0 = max(0.0, min(canvas_w - cw, cx - cw * 0.5))
        y0 = max(0.0, min(sh - ch, cy - ch * 0.5))
        crop = slide.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.LANCZOS)
        frames.append(crop)
    return frames


def overlay_lower_third(img: Image.Image, gate_tag: str, title: str, detail: str, alpha_scale: float, light_bg: bool = False) -> Image.Image:
    if alpha_scale <= 0.01:
        return img
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    # Subtle bottom-left cinema scrim
    scrim_a = int(round((175 if light_bg else 155) * alpha_scale))
    dr.rounded_rectangle([46, H - 128, 860, H - 36], radius=8, fill=(14, 16, 20, scrim_a))
    dr.rectangle([46, H - 128, 52, H - 36], fill=(228, 174, 96, int(round(240 * alpha_scale))))

    f_tag = load_font(16, bold=True)
    f_tit = load_font(25, bold=True)
    f_det = load_font(16, bold=False)

    ta = int(round(245 * alpha_scale))
    da = int(round(205 * alpha_scale))
    dr.text((70, H - 120), gate_tag, fill=(232, 186, 114, ta), font=f_tag)
    dr.text((70, H - 96), title, fill=(246, 248, 252, ta), font=f_tit)
    dr.text((70, H - 62), detail, fill=(196, 206, 222, da), font=f_det)
    return Image.alpha_composite(rgba, ov).convert("RGB")


def load_beat_frames(subdir: str) -> list[Image.Image]:
    d = FRAMES_ROOT / subdir
    paths = sorted(d.glob("f*.png"))
    if not paths:
        raise FileNotFoundError(f"No rendered frames found in {d}")
    return [Image.open(p).convert("RGB") for p in paths]


def crossfade(a: Image.Image, b: Image.Image, t: float) -> Image.Image:
    return Image.blend(a, b, smoothstep(t))


def main() -> None:
    print("[Assemble v14 Kino Trailer] Generating Beat 1 (Gate 1 Zeiss Microscope Zoom)...")
    b1 = generate_beat1_frames(96)
    print("[Assemble v14 Kino Trailer] Loading Cycles OptiX Beats 2, 3, 4...")
    b2 = load_beat_frames("beat2_gate2")
    b3 = load_beat_frames("beat3_gate3")
    b4 = load_beat_frames("beat4_gate4")

    npz = np.load(OUT / "tree_gate4" / "ponderosa_stand.npz")
    n_trees = int(npz["n_total_trees"][0]) if "n_total_trees" in npz else 253
    n_cmn = int(npz["n_cmn_edges"][0]) if "n_cmn_edges" in npz else 722
    n_branches = int(npz["br_starts"].shape[0])
    n_shoots = int(npz["shoot_pos"].shape[0])

    beats = [
        (b1, "GATE 1  |  um -> mm", "Cellular Pinus Histology & Gibson-Ashby Homogenization", "52,624 polygonal cells  |  phi=0.330  ->  E_L=10.23 GPa, rho=495.1 kg/m3", True),
        (b2, "GATE 2  |  mm -> 36 mm", "Explicit 3D Maple Vessels, Rays & Melanin Spalt PDE", "14,000 3D vessel tubes + 26,000 ray ribbons  |  420-step 10-species 3D PDE", False),
        (b3, "GATE 3  |  mm -> 48 cm", "Non-Tiling 3D Howard (1971) Squamiform Rhytidome Bark", "1,650 3D periderm shells  |  3072^2 full-trunk wrap (ZERO tiling)  |  2.56M-quad Cycles", False),
        (b4, "GATE 4  |  cm -> 28 m", "180-Year Ecological Yosemite Forest (Light + Soil N + Mycorrhizal CMN)", f"{n_trees} emergent trees  |  {n_cmn} CMN hyphal links  |  {n_branches:,} branches  |  {n_shoots:,} shoots", False),
    ]

    # Apply subtle fade-in/out lower-thirds to each beat
    labeled: list[list[Image.Image]] = []
    for frames, tag, title, detail, light_bg in beats:
        n = len(frames)
        out_b = []
        for i, im in enumerate(frames):
            fade_in = min(1.0, max(0.0, (i - 8) / 14.0))
            fade_out = min(1.0, max(0.0, (n - 10 - i) / 14.0))
            a = min(fade_in, fade_out)
            out_b.append(overlay_lower_third(im, tag, title, detail, a, light_bg=light_bg))
        labeled.append(out_b)

    # Stitch with smooth XFADE dissolves + clean 0.6s opening fade-from-black & ending fade-to-black
    timeline: list[Image.Image] = []
    black = Image.new("RGB", (W, H), (8, 9, 11))

    for bi, seq in enumerate(labeled):
        if bi == 0:
            timeline.extend(seq)
        else:
            # Dissolve last XFADE frames of timeline into first XFADE frames of seq
            for k in range(XFADE):
                t = (k + 1) / float(XFADE + 1)
                idx_prev = len(timeline) - XFADE + k
                timeline[idx_prev] = crossfade(timeline[idx_prev], seq[k], t)
            timeline.extend(seq[XFADE:])

    # Subtle 12-frame fade in & 18-frame fade out
    for i in range(12):
        timeline[i] = crossfade(black, timeline[i], (i + 1) / 12.0)
    for i in range(18):
        idx = len(timeline) - 18 + i
        timeline[idx] = crossfade(timeline[idx], black, (i + 1) / 18.0)

    # Save 2x2 QA contact sheet of labeled mid-beat trailer frames for visual verification
    qa_sheet = Image.new("RGB", (W, H), (10, 11, 14))
    sample_idx = [48, 96 - XFADE + 54, 96 + 108 - 2 * XFADE + 54, len(timeline) - 54]
    for si, fi in enumerate(sample_idx):
        fi_c = max(0, min(len(timeline) - 1, fi))
        thumb = timeline[fi_c].resize((W // 2, H // 2), Image.Resampling.LANCZOS)
        qa_sheet.paste(thumb, ((si % 2) * (W // 2), (si // 2) * (H // 2)))
    qa_path = Path(r"C:\Users\alexf\.gemini\antigravity\brain\3995dd2c-3925-4cb1-9b93-0be63586c48a\qa_proofs\v15_simulature_trailer_frames_qa.png")
    qa_sheet.save(qa_path)
    print(f"[Assemble v14 Kino Trailer] Saved QA sheet -> {qa_path}")

    # Stream raw RGB24 straight to FFmpeg (zero temp PNG disk bloat!)
    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(MP4_OUT),
    ]
    print(f"[Assemble v14 Kino Trailer] Encoding {len(timeline)} frames ({len(timeline)/FPS:.2f}s @ {FPS}fps) -> {MP4_OUT}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for im in timeline:
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed with exit code {ret}")
    print(f"[Assemble v14 Kino Trailer] DONE -> {MP4_OUT} ({MP4_OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
