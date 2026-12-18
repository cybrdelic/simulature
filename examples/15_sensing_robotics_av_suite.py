"""Example 15 — Coupled Robotics & Autonomous-Vehicle Multi-Modal Digital Twin Suite (Vulkan 1.3 RT + Audio).

Couples `simulature.terrain` (`generate_biome_terrain('coastal_bluff')`) + `simulature.climate`
(hydraulic runoff & standing-water puddle routing) + `simulature.matter` (weathered asphalt +
coastal sandstone) + `simulature.sensing` to produce a synchronized 6-modality sensor suite:
  1. Path-Traced 3D RGB Camera (Vulkan 1.3 Hardware RT cutaway coastal roadway!)
  2. 905 nm LiDAR Return Intensity (grazing-angle Fresnel specular puddle dropouts!)
  3. 1550 nm LiDAR Return Intensity (strong optical water absorption contrast)
  4. 77 GHz Automotive Radar Backscatter RCS (dBsm/m^2)
  5. Daytime vs. Nighttime LWIR Thermal (8-14 um) demonstrating physical thermal-inertia inversion
  6. Tire Static Friction (mu_s) Hydroplaning Hazard Map + 3 real playable contact audio `.wav` files!
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from examples._common import colormap_viridis
from examples._rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    add_cutaway_heightfield,
    add_greybox_bay_architecture,
    find_engine_exe,
    lin_to_srgb_u8,
    normal_ao_from_height_2d,
    register_pbr_material,
    register_studio_base_materials,
    run_daemon_pass,
    save_lookdev_sheet,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "sensing_av_suite"


def _render_waveform_card(wavs: list[tuple[str, Path]], size: tuple[int, int] = (640, 360)) -> Image.Image:
    im = Image.new("RGB", size, (16, 20, 26))
    draw = ImageDraw.Draw(im)
    W, H = size
    row_h = H // max(len(wavs), 1)
    colors = [(110, 205, 255), (95, 232, 165), (250, 185, 95)]
    for i, (lbl, wp) in enumerate(wavs):
        y0 = i * row_h
        ym = y0 + row_h // 2 + 8
        draw.rectangle([10, y0 + 6, W - 10, y0 + row_h - 6], fill=(22, 26, 34), outline=(44, 52, 66))
        draw.text((18, y0 + 10), f"{lbl} ({wp.name})", fill=(225, 235, 245))
        with wave.open(str(wp), "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        step = max(1, len(raw) // (W - 36))
        col = colors[i % len(colors)]
        for px in range(W - 36):
            seg = raw[px * step : (px + 1) * step]
            if len(seg) == 0:
                break
            lo, hi = float(seg.min()), float(seg.max())
            amp = row_h * 0.34
            draw.line([(18 + px, int(ym - hi * amp)), (18 + px, int(ym - lo * amp))], fill=col)
    return im


def _build_all(out_dir: Path) -> None:
    from simulature.climate import ClimateConfig, solve_climate_fields
    from simulature.matter import gen_asphalt_weathered, gen_coastal_sandstone, gen_river_cobbles
    from simulature.sensing import synthesize_contact_audio_wav, synthesize_multimodal_fields
    from simulature.terrain import generate_biome_terrain

    print("[1/3] Running coupled Coastal Bluff Terrain + Hydraulic Puddle Climate + Multi-Material Sensing (CUDA)...")
    ter = generate_biome_terrain("coastal_bluff", nx=256, ny=256, extent_m=48.0, erode_steps=65, seed=1515)
    H_m = ter["height_m"]
    clim = solve_climate_fields(H_m, ClimateConfig(wind_speed_ms=9.5, annual_precip_mm=1420.0, coastal_salinity=0.85, years=30.0, cell_size_m=0.18))
    moist = clim["soil_moisture"].cpu().numpy().astype(np.float32)
    puddle = clim["standing_water"].cpu().numpy().astype(np.float32)

    # Synthesize material packs for roadway corridor (center), sandstone bluff, and cobble verge
    res = 512
    with tempfile.TemporaryDirectory(prefix="sim_av15_") as td:
        tmp = Path(td)
        gen_asphalt_weathered(tmp, res=res, seed=151)
        gen_coastal_sandstone(tmp, res=res, seed=152)
        gen_river_cobbles(tmp, res=res, seed=153)
        a_alb = np.power(np.asarray(Image.open(tmp / "asphalt_weathered_2k_albedo.png").convert("RGB"), np.float32) / 255.0, 2.2)
        a_rgh = np.asarray(Image.open(tmp / "asphalt_weathered_2k_mr.png").convert("RGB"), np.float32)[..., 1] / 255.0
        s_alb = np.power(np.asarray(Image.open(tmp / "coastal_sandstone_2k_albedo.png").convert("RGB"), np.float32) / 255.0, 2.2)
        s_rgh = np.asarray(Image.open(tmp / "coastal_sandstone_2k_mr.png").convert("RGB"), np.float32)[..., 1] / 255.0
        c_alb = np.power(np.asarray(Image.open(tmp / "river_cobbles_2k_albedo.png").convert("RGB"), np.float32) / 255.0, 2.2)
        c_rgh = np.asarray(Image.open(tmp / "river_cobbles_2k_mr.png").convert("RGB"), np.float32)[..., 1] / 255.0

    # Upsample climate fields to 512x512 & define a coastal road stripe + painted lane lines across the bluff terrace
    mo_hi = np.asarray(Image.fromarray(moist).resize((res, res), Image.Resampling.BILINEAR), np.float32)
    pd_hi = np.asarray(Image.fromarray(puddle).resize((res, res), Image.Resampling.BILINEAR), np.float32)

    yy, xx = np.meshgrid(np.linspace(-1, 1, res, np.float32), np.linspace(-1, 1, res, np.float32), indexing="ij")
    road_c = 0.08 * np.sin(xx * 2.6 + 0.4) - 0.18
    d_road = np.abs(yy - road_c)
    is_road = d_road < 0.24
    is_stripe = (np.abs(d_road - 0.012) < 0.016) & ((np.sin(xx * 24.0) > 0.15))
    is_gravel = (~is_road) & (d_road < 0.36)

    # Evaluate multi-modal sensor fields per semantic material class and composite accurately!
    f_asph_d = synthesize_multimodal_fields(a_alb, a_rgh, "asphalt", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=False)
    f_asph_n = synthesize_multimodal_fields(a_alb, a_rgh, "asphalt", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=True)
    f_paint_d = synthesize_multimodal_fields(np.full_like(a_alb, 0.72), np.full_like(a_rgh, 0.42), "road_paint", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=False)
    f_grav_d = synthesize_multimodal_fields(c_alb, c_rgh, "gravel", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=False)
    f_grav_n = synthesize_multimodal_fields(c_alb, c_rgh, "gravel", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=True)
    f_sand_d = synthesize_multimodal_fields(s_alb, s_rgh, "granite", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=False)
    f_sand_n = synthesize_multimodal_fields(s_alb, s_rgh, "granite", moisture=mo_hi, puddle_mask=pd_hi, incidence_deg=55.0, is_night=True)

    def _comp(key: str, night: bool = False) -> np.ndarray:
        fa = (f_asph_n if night else f_asph_d)[key].cpu().numpy()
        fg = (f_grav_n if night else f_grav_d)[key].cpu().numpy()
        fs = (f_sand_n if night else f_sand_d)[key].cpu().numpy()
        out = np.where(is_road, fa, np.where(is_gravel, fg, fs))
        if not night and key in f_paint_d:
            out = np.where(is_stripe, f_paint_d[key].cpu().numpy(), out)
        return out

    np.savez_compressed(
        out_dir / "_sensor_fields.npz",
        lidar_905=_comp("lidar_intensity_905nm"),
        lidar_1550=_comp("lidar_intensity_1550nm"),
        radar_77=_comp("radar_77ghz_rcs_db"),
        mu_static=_comp("mu_static"),
        temp_day=_comp("surface_temp_c", night=False),
        temp_night=_comp("surface_temp_c", night=True),
    )

    # Synthesize 3 real playable contact audio .wav files directly from surface physics!
    synthesize_contact_audio_wav(synthesize_multimodal_fields(a_alb, a_rgh, "asphalt", moisture=0.05), out_dir / "tire_dry_asphalt.wav", event="tire_roll")
    synthesize_contact_audio_wav(f_asph_d, out_dir / "tire_wet_puddle.wav", event="tire_roll")
    synthesize_contact_audio_wav(f_grav_d, out_dir / "footstep_cobble_gravel.wav", event="footstep")

    # Build 3D Vulkan RT cutaway diorama of the exact same coastal bluff roadway + puddles!
    print("[2/3] Building 3D Vulkan RT Coastal Roadway Cutaway GLB...")
    alb_comp = np.where(is_road[..., None], a_alb, np.where(is_gravel[..., None], c_alb, s_alb))
    alb_comp = np.where(is_stripe[..., None], np.array([0.78, 0.66, 0.16], np.float32) ** 2.2, alb_comp)
    alb_comp = alb_comp * (1.0 - 0.36 * mo_hi[..., None] - 0.18 * pd_hi[..., None])
    rgh_comp = np.where(is_road, a_rgh, np.where(is_gravel, c_rgh, s_rgh))
    rgh_comp = np.clip(rgh_comp * (1.0 - 0.45 * mo_hi) * (1.0 - 0.88 * pd_hi), 0.06, 0.96)
    Z_norm = (H_m - H_m.min()) / max(float(H_m.max() - H_m.min()), 1e-4)
    # Flatten road corridor smoothly along the bluff terrace
    road_256 = np.asarray(Image.fromarray(is_road.astype(np.float32)).resize((256, 256), Image.Resampling.BILINEAR), np.float32)
    Z_vis = (Z_norm * (1.0 - 0.45 * road_256) + 0.34 * 0.45 * road_256) * 0.42
    nrm_c, ao_c = normal_ao_from_height_2d(np.asarray(Image.fromarray(Z_vis).resize((res, res), Image.Resampling.BICUBIC), np.float32), dx_m=3.2 / res, strength=0.85)
    nrm_c = nrm_c * (1.0 - 0.88 * pd_hi[..., None]) + np.array([0.5, 0.5, 1.0], np.float32) * (0.88 * pd_hi[..., None])

    images_png: list[bytes] = []
    materials: list[dict] = []
    base_mats = register_studio_base_materials(materials, images_png)
    mb_floor = MeshBuilder("StudioFloor", base_mats["floor"])
    mb_wall = MeshBuilder("StudioWall", base_mats["wall"])
    mb_plinth = MeshBuilder("StudioPlinth", base_mats["plinth"])
    mb_chrome = MeshBuilder("CalChrome", base_mats["chrome"])
    mb_grey = MeshBuilder("CalGrey", base_mats["grey"])
    mb_white = MeshBuilder("CalWhite", base_mats["white"])
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, 0.0, 0.0, 18.0, 16.0, with_cal_spheres=False)

    m_road = register_pbr_material(
        materials, images_png, "AV_CoastalRoadPBR",
        Image.fromarray(lin_to_srgb_u8(alb_comp), mode="RGB"),
        Image.fromarray((np.clip(nrm_c, 0, 1) * 255).round().astype(np.uint8), mode="RGB"),
        Image.fromarray(np.stack([(ao_c * 255).round().astype(np.uint8), (rgh_comp * 255).round().astype(np.uint8), np.zeros((res, res), np.uint8)], -1), mode="RGB"),
        normal_scale=0.95,
    )
    add_box(mb_plinth, (0.0, 0.20, 0.0), (3.36, 0.40, 3.36))
    mb_av = MeshBuilder("AV_CoastalRoadDiorama", m_road)
    add_cutaway_heightfield(mb_av, mb_plinth, (0.0, 0.0, 0.0), 3.20, 3.20, 0.41, Z_vis)

    glb_path = out_dir / "sensing_av_diorama.glb"
    for stale in out_dir.glob("sensing_av_diorama.glb*.aether*"):
        stale.unlink()
    write_glb([mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white, mb_av], [], [], materials, images_png, glb_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 15 — Coupled Robotics/AV Multi-Modal Digital Twin")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"; raw_dir.mkdir(parents=True, exist_ok=True)

    if args.build_only:
        _build_all(args.out_dir)
        return 0

    # Isolate CUDA synthesis in child subprocess so GPU VRAM is 100% freed before Vulkan 1.3 RT daemon
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--build-only", "--out-dir", str(args.out_dir)], check=True)

    glb_path = args.out_dir / "sensing_av_diorama.glb"
    exe = find_engine_exe()
    p_rgb = raw_dir / "av_rgb_raking.png"
    print(f"[3/3] Rendering 3D Vulkan RT RGB Camera via {exe.name} & assembling 8-modality Digital Twin Sheet...")
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], [
        ("av_rgb_raking", (2.15, 2.05, 3.15), (0.0, 0.48, 0.0), 42.0, p_rgb, args.spp, None),
    ], width=1280, height=720)

    with np.load(args.out_dir / "_sensor_fields.npz") as sf:
        lidar_905 = sf["lidar_905"]
        lidar_1550 = sf["lidar_1550"]
        radar_77 = sf["radar_77"]
        mu_static = sf["mu_static"]
        temp_day = sf["temp_day"]
        temp_night = sf["temp_night"]

    wav_img = _render_waveform_card([
        ("Tire Roll - Dry Asphalt", args.out_dir / "tire_dry_asphalt.wav"),
        ("Tire Roll - Wet Puddle Splash", args.out_dir / "tire_wet_puddle.wav"),
        ("Footstep - Cobble Shoulder", args.out_dir / "footstep_cobble_gravel.wav"),
    ])

    panels = [
        ("1. Path-Traced RGB 3D Coastal Roadway (Vulkan 1.3 RT)", p_rgb),
        ("2. 905 nm LiDAR Return (Retroreflective Stripes + Puddle Dropouts)", Image.fromarray(colormap_viridis(lidar_905))),
        ("3. 1550 nm LiDAR Return (Strong Water Absorption)", Image.fromarray(colormap_viridis(lidar_1550))),
        (f"4. 77 GHz Automotive Radar RCS ({radar_77.min():.1f}..{radar_77.max():.1f} dB)", Image.fromarray(colormap_viridis(radar_77))),
        (f"5. Daytime LWIR Thermal ({temp_day.min():.1f}..{temp_day.max():.1f} C | Evap Cooling)", Image.fromarray(colormap_viridis(temp_day))),
        (f"6. Nighttime LWIR Thermal ({temp_night.min():.1f}..{temp_night.max():.1f} C | Inertia Inversion)", Image.fromarray(colormap_viridis(temp_night))),
        (f"7. Tire Static Friction mu_s ({mu_static.min():.2f}..{mu_static.max():.2f} | Hydroplane)", Image.fromarray(colormap_viridis(mu_static))),
        ("8. Physical Synthesized Contact Audio Waveforms (16-bit PCM .wav)", wav_img),
    ]
    out_sheet = args.out_dir / "15_sensing_robotics_av_suite.png"
    save_lookdev_sheet(panels, out_sheet, cols=4, tile_size=(640, 360), banner="Simulature Example 15 - Synchronized 8-Modality Robotics & AV Digital Twin (RGB RT + LiDAR + Radar + Day/Night LWIR + Audio)")

    print(f"\n[PASS] 15_sensing_robotics_av_suite completed in {time.perf_counter() - t_all:.2f}s -> {out_sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
