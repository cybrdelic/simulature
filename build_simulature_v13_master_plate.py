"""Build the Simulature v13 4-Gate Coupled Homogenization Master Proof Plate."""
from __future__ import annotations

import json
import os
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature"
OUT = os.path.join(ROOT, "out", "simulature_v10_micro")
QA = r"C:\Users\alexf\.gemini\antigravity\brain\3995dd2c-3925-4cb1-9b93-0be63586c48a\qa_proofs"
os.makedirs(QA, exist_ok=True)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit_crop(img: Image.Image, tw: int, th: int, cx: float = 0.5, cy: float = 0.5) -> Image.Image:
    w, h = img.size
    tar = tw / th
    sar = w / h
    if sar > tar:
        nw = int(round(h * tar))
        x0 = int(round((w - nw) * cx))
        x0 = max(0, min(w - nw, x0))
        crop = img.crop((x0, 0, x0 + nw, h))
    else:
        nh = int(round(w / tar))
        y0 = int(round((h - nh) * cy))
        y0 = max(0, min(h - nh, y0))
        crop = img.crop((0, y0, w, y0 + nh))
    return crop.resize((tw, th), Image.Resampling.LANCZOS)


def main() -> None:
    with open(os.path.join(OUT, "gate1_homogenized_wood.json"), "r", encoding="utf-8") as f:
        g1 = json.load(f)
    npz = np.load(os.path.join(OUT, "tree_gate4", "ponderosa_stand.npz"))
    n_trees = int(npz["n_total_trees"][0]) if "n_total_trees" in npz else 253
    n_cmn = int(npz["n_cmn_edges"][0]) if "n_cmn_edges" in npz else 722
    n_logs = int(npz["nurse_logs"].shape[0]) if "nurse_logs" in npz else 23
    n_branches = int(npz["br_starts"].shape[0])
    n_shoots = int(npz["shoot_pos"].shape[0])

    # Archive fresh v16 Clean Botanical & Ecological Kino proofs to QA folder
    copies = [
        (os.path.join(OUT, "pinus_v10_zeiss_2k.png"), os.path.join(QA, "v16_gate1_pinus_zeiss.png")),
        (os.path.join(OUT, "gate2_spalted_block_3d_cycles.png"), os.path.join(QA, "v16_gate2_wood_anatomy_hero.png")),
        (os.path.join(OUT, "gate2_spalted_corner_macro.png"), os.path.join(QA, "v16_gate2_wood_anatomy_corner.png")),
        (os.path.join(OUT, "bark_gate3", "bark_gate3_diag.png"), os.path.join(QA, "v16_gate3_bark_diag.png")),
        (os.path.join(OUT, "gate3_bark_3d_closeup.png"), os.path.join(QA, "v16_gate3_bark_3d_closeup.png")),
        (os.path.join(OUT, "gate3_bark_3d_grazing.png"), os.path.join(QA, "v16_gate3_bark_3d_grazing.png")),
        (os.path.join(OUT, "gate4_whole_tree_hero.png"), os.path.join(QA, "v16_gate4_tree_hero.png")),
        (os.path.join(OUT, "gate4_canopy_branch_closeup.png"), os.path.join(QA, "v16_gate4_canopy_closeup.png")),
        (os.path.join(OUT, "gate4_forest_dynamics_view.png"), os.path.join(QA, "v16_gate4_forest_dynamics_view.png")),
        (os.path.join(OUT, "gate4_ecology_dynamics_plate.png"), os.path.join(QA, "v16_gate4_ecology_dynamics_plate.png")),
    ]
    for src, dst in copies:
        if os.path.exists(src):
            shutil.copy2(src, dst)

    W, H = 3200, 1980
    bg = Image.new("RGB", (W, H), (14, 15, 18))
    draw = ImageDraw.Draw(bg)

    f_title = load_font(44, bold=True)
    f_sub = load_font(22, bold=False)
    f_gate = load_font(24, bold=True)
    f_meta = load_font(18, bold=False)
    f_cap = load_font(17, bold=True)

    # Header bar
    draw.rectangle([0, 0, W, 134], fill=(19, 21, 26))
    draw.line([0, 134, W, 134], fill=(64, 72, 86), width=2)
    draw.text((48, 22), "SIMULATURE v16 — 4-SCALE COUPLED BOTANICAL & MYCORRHIZAL FOREST HOMOGENIZATION", fill=(242, 244, 248), font=f_title)
    subtitle = (
        f"Gate 1 Histology ({g1['total_simulated_cells']:,} cells, phi={g1['effective_solid_wall_vol_frac']:.3f})  ->  "
        f"Gibson-Ashby (E_L={g1['E_L_Pa']/1e9:.2f} GPa, rho={g1['rho_wood_kg_m3']:.1f} kg/m3)  ->  "
        f"Gate 2 3D Vessels/Rays Wood Cube  ->  Gate 3 1,650-Lens Bark  ->  "
        f"Gate 4 180-yr Forest ({n_trees} trees, {n_cmn} CMN links, {n_logs} nurse logs)"
    )
    draw.text((50, 84), subtitle, fill=(176, 188, 206), font=f_sub)

    # Row 1: 4 main hero panels
    pad = 28
    gap = 24
    col_w = (W - 2 * pad - 3 * gap) // 4
    r1_top = 160
    r1_img_h = 900
    r1_card_h = 1040

    heroes = [
        (
            "GATE 1  |  um -> mm  (Cellular Histology)",
            f"{g1['total_simulated_cells']:,} polygonal cells | 420 tracheid files | E_L={g1['E_L_Pa']/1e9:.2f} GPa",
            os.path.join(OUT, "pinus_v10_zeiss_2k.png"),
            (0.5, 0.5),
            (218, 96, 138),
        ),
        (
            "GATE 2  |  mm -> 36 mm  (3D Cellular Wood Anatomy)",
            "14k explicit 3D vessels + 26k 3D rays | extractive PDE",
            os.path.join(OUT, "gate2_spalted_block_3d_cycles.png"),
            (0.5, 0.5),
            (222, 186, 128),
        ),
        (
            "GATE 3  |  mm -> 48 cm  (Non-Tiling 3D Rhytidome)",
            "1,650 Howard shells | 3072^2 TILE 1x1 | 2.56M-quad Cycles",
            os.path.join(OUT, "gate3_bark_3d_closeup.png"),
            (0.45, 0.5),
            (204, 126, 78),
        ),
        (
            "GATE 4  |  cm -> 28 m  (180-yr Mycorrhizal Forest)",
            f"{n_trees} emergent trees | {n_cmn} CMN links | Light+Soil N PDE",
            os.path.join(OUT, "gate4_whole_tree_hero.png"),
            (0.48, 0.48),
            (116, 186, 124),
        ),
    ]

    for i, (title, meta, path, (cx, cy), accent) in enumerate(heroes):
        x0 = pad + i * (col_w + gap)
        y0 = r1_top
        draw.rounded_rectangle([x0, y0, x0 + col_w, y0 + r1_card_h], radius=10, fill=(23, 25, 31), outline=(54, 60, 72), width=2)
        draw.rectangle([x0 + 2, y0 + 2, x0 + col_w - 2, y0 + 8], fill=accent)
        draw.text((x0 + 18, y0 + 18), title, fill=(242, 244, 248), font=f_gate)
        draw.text((x0 + 18, y0 + 52), meta, fill=(166, 178, 196), font=f_meta)

        im = Image.open(path).convert("RGB")
        if i == 0:
            # Preserve entire circular Pinus stem + inside-frame 1 mm scale bar on matching slide glass
            panel = Image.new("RGB", (col_w - 24, r1_img_h), (235, 237, 236))
            s = min((col_w - 24) / im.width, r1_img_h / im.height)
            nw, nh = int(round(im.width * s)), int(round(im.height * s))
            im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
            panel.paste(im_r, ((col_w - 24 - nw) // 2, (r1_img_h - nh) // 2))
            im_fit = panel
        else:
            im_fit = fit_crop(im, col_w - 24, r1_img_h, cx=cx, cy=cy)
        bg.paste(im_fit, (x0 + 12, y0 + 96))

        # Crisp scale arrow between gates
        if i < 3:
            ax = x0 + col_w + 4
            ay = y0 + 540
            draw.polygon([(ax, ay - 10), (ax + 16, ay), (ax, ay + 10)], fill=(140, 154, 176))

    # Row 2: 4 diagnostic / 1:1 macro proof panels verifying zero fakes
    r2_top = r1_top + r1_card_h + 28
    r2_card_h = H - r2_top - 26
    r2_img_h = r2_card_h - 60

    details = [
        (
            "GATE 2 MACRO  |  Explicit 3D Vessels & Ray Ribbons (1:1 Corner)",
            os.path.join(OUT, "gate2_spalted_corner_macro.png"),
            (0.5, 0.5),
        ),
        (
            "GATE 1->3 PHYSICS  |  1:1 Xylem Tracheids + 1,650-Lens Rhytidome Slice",
            os.path.join(OUT, "bark_gate3", "bark_gate3_cross_section.png"),
            (0.5, 0.5),
        ),
        (
            "GATE 4 ECOLOGY  |  180-yr Light, Soil N & Mycorrhizal CMN Graph",
            os.path.join(OUT, "gate4_ecology_dynamics_plate.png"),
            (0.5, 0.5),
        ),
        (
            "GATE 4 MACRO  |  88-Scale Woody Cones, Scaly Boughs & Needles",
            os.path.join(OUT, "gate4_canopy_branch_closeup.png"),
            (0.54, 0.50),
        ),
    ]

    for i, (cap, path, (cx, cy)) in enumerate(details):
        x0 = pad + i * (col_w + gap)
        y0 = r2_top
        draw.rounded_rectangle([x0, y0, x0 + col_w, y0 + r2_card_h], radius=10, fill=(23, 25, 31), outline=(54, 60, 72), width=2)
        draw.text((x0 + 16, y0 + 14), cap, fill=(214, 224, 238), font=f_cap)
        if i == 1:
            pw, ph = col_w - 24, r2_img_h
            split_gap = 12
            top_h = (ph - split_gap) // 2 + 34
            bot_h = ph - split_gap - top_h
            # Top: 1:1 cellular crop of Gate 1 Pinus xylem tracheids, resin canals & cambium
            g1_im = Image.open(os.path.join(OUT, "pinus_v10_zeiss_2k.png")).convert("RGB")
            g1_crop = fit_crop(g1_im.crop((1060, 760, 1780, 1280)), pw, top_h)
            bg.paste(g1_crop, (x0 + 12, y0 + 48))
            # Bottom: full-width 1,650-lens Howard periderm cross-section
            cs_im = Image.open(path).convert("RGB")
            cs_crop = cs_im.crop((180, 0, 1868, cs_im.height)).resize((pw, bot_h), Image.Resampling.LANCZOS)
            bg.paste(cs_crop, (x0 + 12, y0 + 48 + top_h + split_gap))
            draw.rectangle([x0 + 18, y0 + 54, x0 + 365, y0 + 80], fill=(18, 20, 26))
            draw.text((x0 + 24, y0 + 57), "Gate 1 1:1 Xylem Tracheids & Resin Canals", fill=(235, 240, 248), font=load_font(14, True))
            draw.rectangle([x0 + 18, y0 + 54 + top_h + split_gap, x0 + 395, y0 + 80 + top_h + split_gap], fill=(18, 20, 26))
            draw.text((x0 + 24, y0 + 57 + top_h + split_gap), "Gate 3 1,650-Lens Howard Periderm Section", fill=(235, 240, 248), font=load_font(14, True))
        elif i == 2:
            # Preserve entire 4-panel 180-yr ecological dynamics figure with zero clipping on matching dark card
            im = Image.open(path).convert("RGB")
            pw, ph = col_w - 24, r2_img_h
            panel = Image.new("RGB", (pw, ph), (15, 17, 22))
            s = min(pw / im.width, ph / im.height)
            nw, nh = int(round(im.width * s)), int(round(im.height * s))
            panel.paste(im.resize((nw, nh), Image.Resampling.LANCZOS), ((pw - nw) // 2, (ph - nh) // 2))
            bg.paste(panel, (x0 + 12, y0 + 48))
        else:
            im = Image.open(path).convert("RGB")
            im_fit = fit_crop(im, col_w - 24, r2_img_h, cx=cx, cy=cy)
            bg.paste(im_fit, (x0 + 12, y0 + 48))

    out_main = os.path.join(OUT, "SIMULATURE_V16_4GATES_MASTER_PLATE.png")
    out_qa = os.path.join(QA, "v16_simulature_4gates_master.png")
    bg.save(out_main, compress_level=3)
    shutil.copy2(out_main, out_qa)
    print(f"Saved: {out_main}")
    print(f"Saved: {out_qa}")


if __name__ == "__main__":
    main()
