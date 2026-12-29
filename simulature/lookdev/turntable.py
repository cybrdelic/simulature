"""Standardized 6-view + Clay + Real-Time 1-SPP LookDev turntable in cybrvybe-engine."""
from __future__ import annotations

import io
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulature.foundry.gltf_pack import MeshAsset, MeshInstance, PBRMaterialSpec, write_glb


DEFAULT_ENGINE_EXE = Path(
    os.environ.get(
        "CYBRVYBE_ENGINE_EXE",
        r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-engine\build-fast\cybrvybe_engine.exe",
    )
)


@dataclass
class TurntableShot:
    slug: str
    label: str
    cam_pos: tuple[float, float, float]
    cam_target: tuple[float, float, float]
    focal_mm: float = 35.0
    reference: bool = True
    spp: int = 64
    dof: bool = False
    fstop: float = 4.0
    focus_m: float = 0.0


def make_calibrated_ground_plane(size_m: float = 36.0, y: float = 0.0) -> tuple[MeshAsset, PBRMaterialSpec]:
    """Neutral dark-neutral calibrated soil/gravel LookDev ground (linear albedo ~0.13, matte rough=0.88)."""
    s = size_m * 0.5
    pos = np.array([[-s, y, -s], [s, y, -s], [s, y, s], [-s, y, s]], dtype=np.float32)
    nrm = np.array([[0, 1, 0]] * 4, dtype=np.float32)
    uv = np.array([[0, 0], [16, 0], [16, 16], [0, 16]], dtype=np.float32)
    idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)
    mesh = MeshAsset("LookDevGround", pos, nrm, uv, idx, material_index=1)
    mat = PBRMaterialSpec(
        name="LookDevGroundMat",
        base_color_factor=(0.13, 0.12, 0.105, 1.0),
        roughness_factor=0.90,
        metallic_factor=0.0,
    )
    return mesh, mat


def make_turntable_shots(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    spp: int = 64,
) -> list[TurntableShot]:
    """Build 5 standardized shaded shots (3/4 hero, +180 back, low grazing, 0.5m macro, 1-SPP RT)."""
    center = 0.5 * (bbox_min + bbox_max)
    ext = bbox_max - bbox_min
    rad = float(np.linalg.norm(ext) * 0.5)
    d = max(rad * 2.55, 1.8)
    cy = float(center[1])
    # Macro target: aim squarely at the sunlit front-upper boulder face (~35% from front toward center)
    macro_tgt = (float(center[0] + ext[0] * 0.10), float(center[1] + ext[1] * 0.14), float(bbox_max[2] - ext[2] * 0.25))
    macro_pos = (macro_tgt[0] + rad * 0.35, macro_tgt[1] + rad * 0.20, float(bbox_max[2] + max(rad * 0.62, 0.55)))

    return [
        TurntableShot(
            "01_hero_raking", "1. Hero 3/4 Raking Sun (64 spp REF)",
            (float(center[0] + d * 0.68), float(cy + d * 0.42), float(center[2] + d * 0.72)),
            (float(center[0]), cy, float(center[2])), 36.0, True, spp,
        ),
        TurntableShot(
            "02_back_180", "2. Opposite +180 deg Azimuth (360 Invariance)",
            (float(center[0] - d * 0.68), float(cy + d * 0.40), float(center[2] - d * 0.72)),
            (float(center[0]), cy, float(center[2])), 36.0, True, spp,
        ),
        TurntableShot(
            "03_low_silhouette", "3. Low Eye-Level Silhouette & Ground Contact",
            (float(center[0] - d * 0.88), float(bbox_min[1] + ext[1] * 0.36), float(center[2] + d * 0.46)),
            (float(center[0]), float(cy + ext[1] * 0.06), float(center[2])), 38.0, True, spp,
        ),
        TurntableShot(
            "04_macro_detail", "4. Sub-Meter Macro (Crystal Grain, POM & Lichen)",
            macro_pos, macro_tgt, 48.0, True, spp,
        ),
        TurntableShot(
            "05_realtime_1spp", "5. Live Real-Time 1-SPP ReSTIR DI/GI Parity",
            (float(center[0] + d * 0.68), float(cy + d * 0.42), float(center[2] + d * 0.72)),
            (float(center[0]), cy, float(center[2])), 36.0, False, 1,
        ),
    ]


def _run_engine_daemon(
    glb_path: Path,
    shots: list[TurntableShot],
    out_dir: Path,
    width: int = 960,
    height: int = 540,
    sun_dir: str = "0.66,0.42,0.62",
    sky_exposure: float = 0.68,
    exp_comp: float = 0.0,
    fog_density: float = 0.0,
    cloud_cover: float = 0.0,
    sun_intensity: float = 88000.0,
    sun_color: str = "1.0,0.95,0.88",
    tone_mapper: str | None = None,
    contrast: float | None = None,
    saturation: float | None = None,
    caustics: float | None = None,
    engine_exe: Path = DEFAULT_ENGINE_EXE,
    rt_stdout_out: list[str] | None = None,
) -> list[Path]:
    glb_path = glb_path.resolve()
    out_dir = out_dir.resolve()
    aether_cache = glb_path.with_name(glb_path.name + ".aether")
    if aether_cache.exists():
        aether_cache.unlink()

    ref_shots = [s for s in shots if s.reference]
    rt_shots = [s for s in shots if not s.reference]
    out_map: dict[str, Path] = {}
    atmo_flags = ["--cloud-cover", f"{cloud_cover:.2f}"]
    if fog_density > 0.0:
        atmo_flags.extend(["--fog", f"{fog_density:.5f}"])
    if tone_mapper:
        atmo_flags.extend(["--tone-mapper", tone_mapper])
    if contrast is not None:
        atmo_flags.extend(["--contrast", f"{contrast:.2f}"])
    if saturation is not None:
        atmo_flags.extend(["--saturation", f"{saturation:.2f}"])
    if caustics is not None:
        atmo_flags.extend(["--caustics", f"{caustics:.2f}"])

    if ref_shots:
        # Group REF shots by optical aperture (dof, fstop) so DoF shots lock physical thin-lens optics cleanly!
        groups: dict[tuple[bool, float], list[TurntableShot]] = {}
        for s in ref_shots:
            key = (bool(s.dof), round(float(s.fstop), 2) if s.dof else 9.5)
            groups.setdefault(key, []).append(s)
        for (use_dof, fstop_v), g_shots in groups.items():
            dof_flags = ["--dof", "--fstop", f"{fstop_v:.2f}"] if use_dof else []
            cmd = [
                str(engine_exe), "--daemon", "--reference",
                "--gltf", str(glb_path),
                "--width", str(width), "--height", str(height),
                "--sun-dir", sun_dir, "--sun-intensity", f"{sun_intensity:.0f}",
                "--sun-color", sun_color, "--sky-exposure", f"{sky_exposure:.2f}",
                *atmo_flags,
                *dof_flags,
                "--exp-comp", f"{exp_comp:.2f}",
            ]
            lines = []
            for s in g_shots:
                op = out_dir / f"{s.slug}.png"
                out_map[s.slug] = op
                cp = np.array(s.cam_pos, dtype=np.float64)
                ct = np.array(s.cam_target, dtype=np.float64)
                if use_dof and s.focus_m > 0.25:
                    # Place cam_target along exact same sightline at exact optical focus distance!
                    v_dir = ct - cp
                    v_len = float(np.linalg.norm(v_dir))
                    if v_len > 1e-5:
                        ct = cp + (v_dir / v_len) * float(s.focus_m)
                p = f"{cp[0]:.4f},{cp[1]:.4f},{cp[2]:.4f}"
                t = f"{ct[0]:.4f},{ct[1]:.4f},{ct[2]:.4f}"
                lines.append(f"cam {p} {t} {s.focal_mm:.2f}")
                lines.append(f"png {op.as_posix()} {s.spp}")
            lines.append("quit")
            res = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True,
                                 cwd=str(engine_exe.parent.parent))
            if res.returncode != 0 or any(not out_map[s.slug].exists() for s in g_shots):
                raise RuntimeError(f"REF daemon failed (rc={res.returncode}):\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")

    for s in rt_shots:
        op = out_dir / f"{s.slug}.png"
        out_map[s.slug] = op
        p = f"{s.cam_pos[0]:.4f},{s.cam_pos[1]:.4f},{s.cam_pos[2]:.4f}"
        t = f"{s.cam_target[0]:.4f},{s.cam_target[1]:.4f},{s.cam_target[2]:.4f}"
        cmd = [
            str(engine_exe), "--headless",
            "--gltf", str(glb_path),
            "--width", str(width), "--height", str(height),
            "--cam-pos", p, "--cam-target", t, "--focal", f"{s.focal_mm:.2f}",
            "--sun-dir", sun_dir, "--sun-intensity", f"{sun_intensity:.0f}",
            "--sun-color", sun_color, "--sky-exposure", f"{sky_exposure:.2f}",
            *atmo_flags,
            "--exp-comp", f"{exp_comp:.2f}",
            "--frames", "18", "--render-frame", str(op),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(engine_exe.parent.parent))
        if rt_stdout_out is not None:
            rt_stdout_out.append(res.stdout + "\n" + res.stderr)
        if res.returncode != 0 or not op.exists():
            raise RuntimeError(f"RT render failed (rc={res.returncode}):\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")

    if aether_cache.exists():
        aether_cache.unlink()
    return [out_map[s.slug] for s in shots]


def _make_clay_material(mat: PBRMaterialSpec, idx: int) -> PBRMaterialSpec:
    """Create a pure neutral-gray clay audit material, preserving alpha masks for foliage cards."""
    if mat.alpha_mode == "MASK" and mat.base_color_png is not None:
        img = Image.open(io.BytesIO(mat.base_color_png)).convert("RGBA")
        arr = np.asarray(img, dtype=np.uint8).copy()
        # Neutral 0.68 linear -> ~214 sRGB gray, preserving exact alpha mask for silhouette audit
        arr[:, :, 0] = 214
        arr[:, :, 1] = 214
        arr[:, :, 2] = 214
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        return PBRMaterialSpec(
            name=f"ClayMaskMat_{idx}",
            base_color_png=buf.getvalue(),
            base_color_factor=(1.0, 1.0, 1.0, 1.0),
            roughness_factor=0.75,
            metallic_factor=0.0,
            alpha_mode="MASK",
            alpha_cutoff=mat.alpha_cutoff,
            double_sided=mat.double_sided,
        )
    clay_surf = {"vcolMasks": True} if mat.cybr_surface.get("vcolMasks") else {}
    return PBRMaterialSpec(
        name=f"ClayAuditMat_{idx}",
        base_color_factor=(0.68, 0.68, 0.68, 1.0),
        roughness_factor=0.72,
        metallic_factor=0.0,
        double_sided=mat.double_sided,
        cybr_surface=clay_surf,
    )


def render_scene_turntable(
    meshes: list[MeshAsset],
    materials: list[PBRMaterialSpec],
    out_dir: Path,
    sheet_path: Path,
    title: str,
    shots: list[TurntableShot] | None = None,
    clay_shot: TurntableShot | None = None,
    include_ground: bool = True,
    ground_size_m: float = 36.0,
    width: int = 960,
    height: int = 540,
    spp: int = 64,
    sun_dir: str = "0.66,0.42,0.62",
    sky_exposure: float = 0.68,
    exp_comp: float = 0.0,
    fog_density: float = 0.0,
    cloud_cover: float = 0.0,
    sun_intensity: float = 88000.0,
    sun_color: str = "1.0,0.95,0.88",
    tone_mapper: str | None = None,
    contrast: float | None = None,
    saturation: float | None = None,
    caustics: float | None = None,
    include_clay: bool = True,
    instances: list[MeshInstance] | None = None,
    prebuilt_glb: Path | None = None,
) -> dict:
    """Render standardized 6-panel LookDev proof sheet for multi-mesh/multi-material scenes."""
    out_dir = out_dir.resolve()
    sheet_path = sheet_path.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if prebuilt_glb is not None and not include_clay and not include_ground:
        shaded_glb = prebuilt_glb.resolve()
        stats: dict = {"glb_path": str(shaded_glb), "glb_mb": round(shaded_glb.stat().st_size / 1e6, 2)}
        clay_glb = out_dir / "lookdev_clay.glb"
    else:
        scene_meshes = list(meshes)
        scene_mats = list(materials)
        clay_mats = [_make_clay_material(m, i) for i, m in enumerate(materials)] if include_clay else []
        if include_ground:
            g_idx = len(scene_mats)
            ground_mesh, ground_mat = make_calibrated_ground_plane(ground_size_m, y=0.0)
            ground_mesh.material_index = g_idx
            scene_meshes.append(ground_mesh)
            scene_mats.append(ground_mat)
            if include_clay:
                clay_mats.append(ground_mat)

        shaded_glb = out_dir / "lookdev_shaded.glb"
        stats = write_glb(shaded_glb, scene_meshes, scene_mats, instances=instances)

        clay_glb = out_dir / "lookdev_clay.glb"
        if include_clay:
            write_glb(clay_glb, scene_meshes, clay_mats, instances=instances)

    if shots is None:
        all_pos = np.concatenate([m.positions for m in meshes], axis=0)
        bmin = all_pos.min(axis=0)
        bmax = all_pos.max(axis=0)
        shots = make_turntable_shots(bmin, bmax, spp=spp)
    if include_clay and clay_shot is None:
        clay_shot = TurntableShot(
            "06_clay_geometry", "6. Pure Clay Geometry Audit (Zero Maps — True Silhouette)",
            shots[0].cam_pos, shots[0].cam_target, shots[0].focal_mm, True, max(32, spp // 2),
        )

    t0 = time.perf_counter()
    rt_logs: list[str] = []
    shaded_pngs = _run_engine_daemon(
        shaded_glb, shots, out_dir, width, height,
        sun_dir=sun_dir, sky_exposure=sky_exposure, exp_comp=exp_comp,
        fog_density=fog_density, cloud_cover=cloud_cover,
        sun_intensity=sun_intensity, sun_color=sun_color,
        tone_mapper=tone_mapper, contrast=contrast, saturation=saturation, caustics=caustics,
        rt_stdout_out=rt_logs,
    )
    if include_clay and clay_shot is not None:
        clay_png = _run_engine_daemon(
            clay_glb, [clay_shot], out_dir, width, height,
            sun_dir=sun_dir, sky_exposure=sky_exposure, exp_comp=exp_comp,
            fog_density=fog_density, cloud_cover=cloud_cover,
            sun_intensity=sun_intensity, sun_color=sun_color,
            tone_mapper=tone_mapper, contrast=contrast, saturation=saturation,
        )[0]
        panels = [
            (shaded_pngs[0], shots[0].label),
            (shaded_pngs[1], shots[1].label),
            (shaded_pngs[2], shots[2].label),
            (shaded_pngs[3], shots[3].label),
            (clay_png,       clay_shot.label),
            (shaded_pngs[4], shots[4].label),
        ]
        panel_map = {s.slug: str(p) for s, p in zip(shots + [clay_shot], shaded_pngs + [clay_png])}
    else:
        panels = [(p, s.label) for p, s in zip(shaded_pngs, shots)]
        panel_map = {s.slug: str(p) for s, p in zip(shots, shaded_pngs)}
    render_s = time.perf_counter() - t0

    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 22)
        f_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 15)
    except Exception:
        f_title = f_hdr = ImageFont.load_default()

    pad, hdr, top_h = 12, 32, 48
    n_cols = 3
    n_rows = max(1, (len(panels) + n_cols - 1) // n_cols)
    sheet = Image.new("RGB", (width * n_cols + pad * (n_cols + 1), top_h + (height + hdr) * n_rows + pad * (n_rows + 1)), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 11), title, fill=(240, 244, 248), font=f_title)
    for i, (img_p, lbl) in enumerate(panels):
        r, c = divmod(i, n_cols)
        x = pad + c * (width + pad)
        y = top_h + pad + r * (height + hdr + pad)
        draw.rectangle([x, y, x + width, y + hdr], fill=(26, 30, 36))
        draw.text((x + 8, y + 7), lbl, fill=(215, 228, 240), font=f_hdr)
        sheet.paste(Image.open(img_p).convert("RGB"), (x, y + hdr))

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path)
    stats["render_s"] = round(render_s, 2)
    stats["sheet_path"] = str(sheet_path)
    stats["panels"] = panel_map
    if rt_logs:
        stats["rt_logs"] = rt_logs
    return stats


def render_asset_turntable(
    asset_mesh: MeshAsset,
    asset_mat: PBRMaterialSpec,
    out_dir: Path,
    sheet_path: Path,
    title: str,
    width: int = 960,
    height: int = 540,
    spp: int = 64,
    sun_dir: str = "0.66,0.42,0.62",
) -> dict:
    """Render standardized 6-panel LookDev proof sheet for a single mesh/material asset."""
    return render_scene_turntable(
        meshes=[asset_mesh],
        materials=[asset_mat],
        out_dir=out_dir,
        sheet_path=sheet_path,
        title=title,
        width=width,
        height=height,
        spp=spp,
        sun_dir=sun_dir,
    )
