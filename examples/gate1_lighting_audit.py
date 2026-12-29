"""Multi-Lighting Stress Test for Gate 1 Rebuilt Sierra Creek Canyon (6 Lighting Regimes + Detail Truth Test)."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from simulature.lookdev.turntable import DEFAULT_ENGINE_EXE


@dataclass(frozen=True)
class LightRig:
    slug: str
    label: str
    sun_dir: str
    sun_intensity: float
    sun_color: str
    sky_exposure: float
    cloud_cover: float
    exp_comp: float = 0.55


RIGS: list[LightRig] = [
    LightRig("01_golden_hour",  "1. Golden Hour Low Warm Rake (+0.6 EV)",            "0.82,0.22,0.52",  95000.0, "1.0,0.70,0.42", 1.15, 0.15, 0.65),
    LightRig("02_high_noon",    "2. Crisp High-Noon Sierra Sun (+0.4 EV)",           "0.22,0.92,0.32", 115000.0, "1.0,0.98,0.96", 1.35, 0.05, 0.45),
    LightRig("03_overcast",     "3. Bright Mountain Overcast (+1.5 EV Diffuse)",     "0.35,0.65,0.65",  24000.0, "0.92,0.96,1.0", 2.80, 0.62, 1.50),
    LightRig("04_backlit",      "4. Dramatic Backlit Morning (+0.9 EV Rim)",         "-0.38,0.36,-0.85", 110000.0, "1.0,0.86,0.64", 1.65, 0.18, 0.90),
    LightRig("05_blue_hour",    "5. Cool Blue-Hour Dusk (+1.7 EV Twilight)",         "-0.78,0.16,0.60",  48000.0, "1.0,0.62,0.38", 1.85, 0.25, 1.75),
    LightRig("06_opposite_side","6. Opposite Side-Rake Light (+0.7 EV Cross-Lit)",   "-0.76,0.48,0.44", 110000.0, "1.0,0.94,0.84", 1.55, 0.10, 0.70),
]

HERO_CAM = ("3.95,1.55,5.75", "-1.15,1.65,-1.65", 26.0)
DETAIL_CAMS = [
    ("opposite",  "Opposite Shore",      "4.75,2.15,-4.35", "-0.95,1.35,0.45", 28.0),
    ("waterline", "Waterline Contact",   "2.90,0.58,3.10",   "0.65,0.16,-0.15", 34.0),
    ("macro",     "Root-Collar Macro",   "0.35,1.18,1.35",  "-1.65,0.58,-0.65", 35.0),
]


def _render_batch(
    glb_path: Path,
    rig: LightRig,
    cams: list[tuple[Path, str, str, float]],
    width: int = 960,
    height: int = 540,
    spp: int = 48,
) -> None:
    cmd = [
        str(DEFAULT_ENGINE_EXE), "--daemon", "--reference",
        "--gltf", str(glb_path),
        "--width", str(width), "--height", str(height),
        "--sun-dir", rig.sun_dir,
        "--sun-intensity", f"{rig.sun_intensity:.0f}",
        "--sun-color", rig.sun_color,
        "--sky-exposure", f"{rig.sky_exposure:.2f}",
        "--cloud-cover", f"{rig.cloud_cover:.2f}",
        "--exp-comp", f"{rig.exp_comp:.2f}",
    ]
    lines = []
    for out_p, pos, tgt, focal in cams:
        lines.append(f"cam {pos} {tgt} {focal:.2f}")
        lines.append(f"png {out_p.as_posix()} {spp}")
    lines.append("quit")
    res = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, cwd=str(DEFAULT_ENGINE_EXE.parent.parent))
    if res.returncode != 0 or any(not c[0].exists() for c in cams):
        raise RuntimeError(f"Daemon failed for {rig.slug} (rc={res.returncode}):\n{res.stdout[-1200:]}\n{res.stderr[-1200:]}")


def _assemble_sheet(panels: list[tuple[Path, str]], out_path: Path, title: str, width: int = 960, height: int = 540) -> None:
    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 22)
        f_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 15)
    except Exception:
        f_title = f_hdr = ImageFont.load_default()
    pad, hdr, top_h = 12, 32, 48
    sheet = Image.new("RGB", (width * 3 + pad * 4, top_h + (height + hdr) * 2 + pad * 3), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 11), title, fill=(240, 244, 248), font=f_title)
    for i, (img_p, lbl) in enumerate(panels):
        r, c = divmod(i, 3)
        x = pad + c * (width + pad)
        y = top_h + pad + r * (height + hdr + pad)
        draw.rectangle([x, y, x + width, y + hdr], fill=(26, 30, 36))
        draw.text((x + 8, y + 7), lbl, fill=(215, 228, 240), font=f_hdr)
        sheet.paste(Image.open(img_p).convert("RGB"), (x, y + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    glb = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature\out\gate1_creekbank_v2\creekbank_patch_s101.glb")
    out_dir = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature\out\gate1_creekbank_v2\lighting_audit")
    brain_dir = Path(r"C:\Users\alexf\.gemini\antigravity\brain\2ac5233a-cba9-48ac-bdb7-acef2b174e5e")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    hero_panels: list[tuple[Path, str]] = []
    detail_panels: list[tuple[Path, str]] = []

    for rig in RIGS:
        t_r = time.perf_counter()
        hp = out_dir / f"hero_{rig.slug}.png"
        cams: list[tuple[Path, str, str, float]] = [(hp, HERO_CAM[0], HERO_CAM[1], HERO_CAM[2])]
        hero_panels.append((hp, rig.label))
        if rig.slug in ("02_high_noon", "03_overcast"):
            tag = "High-Noon Sun" if rig.slug == "02_high_noon" else "Cool Overcast"
            for dslug, dlbl, dp, dt, df in DETAIL_CAMS:
                out_d = out_dir / f"{rig.slug}_{dslug}.png"
                cams.append((out_d, dp, dt, df))
                detail_panels.append((out_d, f"{tag} — {dlbl}"))
        _render_batch(glb, rig, cams, width=960, height=540, spp=48)
        print(f"  Rendered {rig.slug} ({len(cams)} views) in {time.perf_counter() - t_r:.1f}s", flush=True)

    sheet_hero = brain_dir / "gate1_lighting_hero_6cond.png"
    sheet_det = brain_dir / "gate1_lighting_details_6panel.png"
    _assemble_sheet(
        hero_panels, sheet_hero,
        "Simulature v2 Gate 1 — Multi-Lighting Stress Test (6 Light Rigs | 48 spp Reference Path Tracing)",
    )
    _assemble_sheet(
        detail_panels, sheet_det,
        "Simulature v2 Gate 1 — Detail Lighting Truth Test (Top: High-Noon Sun | Bottom: Cool Overcast Diffuse)",
    )
    aether_cache = Path(str(glb) + ".aether")
    if aether_cache.exists():
        aether_cache.unlink()
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {sheet_hero} & {sheet_det}", flush=True)


if __name__ == "__main__":
    main()
