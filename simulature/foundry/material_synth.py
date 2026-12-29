"""Coherent Pure-Code GPU Toroidal PBR Material Synthesis Foundry (MatSynth / cybr-mats Standard).

Every material derives Albedo, Tangent Normal (OpenGL +Y), 8-Direction Horizon-Based AO (HBAO),
Roughness, and Lossless 16-bit Height COHERENTLY from ONE shared physical morphology field on a
strictly periodic torus (0-px wrap seams, zero decorative uncoupled TV-static noise, zero external
scans or pretrained weights).

Includes MatSynth / cybr-mats-style deterministic channel proof checks (opposite-edge toroidal
continuity, unit normal length, non-collapsed roughness/AO variance, physical reflectance bounds)
and labeled 5-channel contact sheet export for direct visual QA.
"""
from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from simulature.foundry.gltf_pack import PBRMaterialSpec


def _get_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    d = float(e1) - float(e0)
    if abs(d) < 1e-6:
        d = 1e-6 if d >= 0.0 else -1e-6
    t = ((x - float(e0)) / d).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _periodic_blur(x: torch.Tensor, sigma_y: float, sigma_x: float) -> torch.Tensor:
    t = x[None, None]
    if sigma_x > 0.15:
        rx = max(1, int(math.ceil(3.0 * sigma_x)))
        cx = torch.arange(-rx, rx + 1, device=x.device, dtype=torch.float32)
        kx = torch.exp(-0.5 * (cx / sigma_x) ** 2)
        kx = (kx / kx.sum()).view(1, 1, 1, -1)
        t = F.conv2d(F.pad(t, (rx, rx, 0, 0), mode="circular"), kx)
    if sigma_y > 0.15:
        ry = max(1, int(math.ceil(3.0 * sigma_y)))
        cy = torch.arange(-ry, ry + 1, device=x.device, dtype=torch.float32)
        ky = torch.exp(-0.5 * (cy / sigma_y) ** 2)
        ky = (ky / ky.sum()).view(1, 1, -1, 1)
        t = F.conv2d(F.pad(t, (0, 0, ry, ry), mode="circular"), ky)
    return t[0, 0]


def _axes(res: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    a = (torch.arange(res, device=dev, dtype=torch.float32) + 0.5) / float(res)
    return torch.meshgrid(a, a, indexing="ij")


def _multiscale_torus(
    res: int,
    bands: list[tuple[int, int, float]],
    gen: torch.Generator,
    dev: torch.device,
) -> torch.Tensor:
    """Strictly periodic zero-mean unit-variance band-limited Gaussian Fourier field."""
    fy = torch.fft.fftfreq(res, device=dev) * float(res)
    fx = torch.fft.rfftfreq(res, device=dev) * float(res)
    fy2 = fy[:, None] ** 2
    fx2 = fx[None, :] ** 2
    acc = torch.zeros((res, res), device=dev, dtype=torch.float32)
    w_sum = 0.0
    for cy_f, cx_f, w in bands:
        raw = torch.randn((res, res), generator=gen, device=dev, dtype=torch.float32)
        spec = torch.fft.rfft2(raw)
        # Bandpass around (cx_f, cy_f) with smooth isotropic/anisotropic Gaussian envelope
        r2 = fx2 / max(float(cx_f * cx_f), 1.0) + fy2 / max(float(cy_f * cy_f), 1.0)
        filt = torch.exp(-0.5 * r2) * (1.0 - torch.exp(-2.5 * r2))
        filt[0, 0] = 0.0
        field = torch.fft.irfft2(spec * filt, s=(res, res))
        field = (field - field.mean()) / field.std().clamp_min(1e-5)
        acc = acc + float(w) * field
        w_sum += float(w) * float(w)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return acc / max(math.sqrt(w_sum), 1e-5)


def _periodic_voronoi_crystals(
    res: int,
    cells: int,
    jitter: float,
    gen: torch.Generator,
    dev: torch.device,
    warp_xy: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly periodic Voronoi tessellation -> (edge_gap, cell_id_norm, cell_rand2)."""
    px = torch.rand((cells, cells), generator=gen, device=dev) * jitter + 0.5 * (1.0 - jitter)
    py = torch.rand((cells, cells), generator=gen, device=dev) * jitter + 0.5 * (1.0 - jitter)
    t1 = torch.rand((cells, cells), generator=gen, device=dev)
    t2 = torch.rand((cells, cells), generator=gen, device=dev)
    y_g, x_g = _axes(res, dev)
    if warp_xy is not None:
        x_w = (x_g + warp_xy[0]).remainder(1.0)
        y_w = (y_g + warp_xy[1]).remainder(1.0)
    else:
        x_w, y_w = x_g, y_g
    u = (x_w * cells + 0.5).remainder(float(cells))
    v = (y_w * cells + 0.5).remainder(float(cells))
    iu, iv = u.floor().long(), v.floor().long()
    fu, fv = u - iu.float(), v - iv.float()
    f1 = torch.full((res, res), 1e9, device=dev)
    f2 = torch.full((res, res), 1e9, device=dev)
    cid1 = torch.zeros((res, res), device=dev)
    cid2 = torch.zeros((res, res), device=dev)
    for dy in (-1, 0, 1):
        nv = (iv + dy) % cells
        for dx in (-1, 0, 1):
            nu = (iu + dx) % cells
            rx = dx + px[nv, nu] - fu
            ry = dy + py[nv, nu] - fv
            d = torch.sqrt(rx * rx + ry * ry + 1e-8)
            better = d < f1
            f2 = torch.where(better, f1, torch.minimum(f2, d))
            f1 = torch.where(better, d, f1)
            cid1 = torch.where(better, t1[nv, nu], cid1)
            cid2 = torch.where(better, t2[nv, nu], cid2)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (f2 - f1).clamp(0.0, 1.5), cid1, cid2


def _height_to_normal_hbao(
    h_mm: torch.Tensor,
    tile_mm_x: float,
    tile_mm_y: float | None = None,
    *,
    normal_blur_px: float = 0.28,
    normal_gain: float = 1.0,
    hbao_strength: float = 1.35,
    max_radius_mm: float = 32.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact periodic OpenGL (+Y) tangent normal + 8-direction toroidal HBAO from shared height h_mm."""
    res = h_mm.shape[0]
    dx_mm = float(tile_mm_x) / float(res)
    dy_mm = float(tile_mm_y if tile_mm_y is not None else tile_mm_x) / float(res)
    h_nrm = _periodic_blur(h_mm, normal_blur_px, normal_blur_px) if normal_blur_px > 0.15 else h_mm

    dh_dx = (torch.roll(h_nrm, -1, dims=1) - torch.roll(h_nrm, 1, dims=1)) / (2.0 * dx_mm) * float(normal_gain)
    dh_dy = (torch.roll(h_nrm, -1, dims=0) - torch.roll(h_nrm, 1, dims=0)) / (2.0 * dy_mm) * float(normal_gain)
    nx = -dh_dx
    ny = dh_dy
    nz = torch.ones_like(nx)
    inv_len = torch.rsqrt(nx * nx + ny * ny + nz * nz)
    normal = torch.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], dim=-1)

    d_avg = 0.5 * (dx_mm + dy_mm)
    max_r_px = max(4, min(res // 6, int(round(max_radius_mm / d_avg))))
    radii = sorted(set(
        max(1, min(max_r_px, int(round(max_r_px * ((k + 1) / 6.0) ** 1.65))))
        for k in range(6)
    ))
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
    vis_acc = torch.zeros_like(h_mm)
    for dy_d, dx_d in dirs:
        step_scale = math.hypot(dx_d * dx_mm, dy_d * dy_mm)
        max_slope = torch.zeros_like(h_mm)
        for r in radii:
            shifted = torch.roll(h_mm, shifts=(-dy_d * r, -dx_d * r), dims=(0, 1))
            slope = (shifted - h_mm) / (float(r) * step_scale)
            atten = 1.0 / (1.0 + 0.35 * (float(r) / float(max_r_px)) ** 2)
            max_slope = torch.maximum(max_slope, slope * atten)
        s_eff = max_slope * hbao_strength
        sin_h = s_eff * torch.rsqrt(1.0 + s_eff * s_eff)
        vis_acc = vis_acc + (1.0 - sin_h)

    ao_horizon = vis_acc / float(len(dirs))
    h_loc = _periodic_blur(h_mm, max(1.2, res / 450.0), max(1.2, res / 450.0))
    micro_cav = torch.exp(-(h_loc - h_mm).clamp_min(0.0) * (0.14 * hbao_strength / max(d_avg, 0.25)))
    ao = (ao_horizon * (0.65 + 0.35 * micro_cav)).clamp(0.12, 1.0)
    return normal, ao


@dataclass
class SynthesizedMaterialPack:
    name: str
    albedo_png: bytes
    normal_png: bytes
    orm_png: bytes
    height16_png: bytes
    audit: dict[str, Any]
    paths: dict[str, str]


def _pack_and_audit(
    name: str,
    albedo_lin: torch.Tensor,
    normal_gl: torch.Tensor,
    ao: torch.Tensor,
    roughness: torch.Tensor,
    h_mm: torch.Tensor,
    out_dir: Path | None = None,
) -> SynthesizedMaterialPack:
    """Quantize, encode lossless PNGs (sRGB Albedo, OpenGL Normal, packed ORM, 16-bit R16 Height) & run MatSynth proofs."""
    alb_lin_np = albedo_lin.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    alb_srgb = np.clip(np.power(np.maximum(alb_lin_np, 1e-6), 1.0 / 2.2) * 255.0, 0, 255).round().astype(np.uint8)
    nrm_f = normal_gl.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    nrm_u8 = np.clip(nrm_f * 255.0, 0, 255).round().astype(np.uint8)
    ao_f = ao.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    rgh_f = roughness.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    h_f = h_mm.detach().cpu().numpy().astype(np.float32)
    h_lo, h_hi = float(np.percentile(h_f, 0.5)), float(np.percentile(h_f, 99.5))
    h_norm = np.clip((h_f - h_lo) / max(h_hi - h_lo, 1e-4), 0.0, 1.0)
    h16_u16 = np.clip(h_norm * 65535.0, 0, 65535).round().astype(np.uint16)

    orm_u8 = np.zeros((ao_f.shape[0], ao_f.shape[1], 3), dtype=np.uint8)
    orm_u8[:, :, 0] = np.clip(ao_f * 255.0, 0, 255).round().astype(np.uint8)
    orm_u8[:, :, 1] = np.clip(rgh_f * 255.0, 0, 255).round().astype(np.uint8)
    orm_u8[:, :, 2] = 0

    # MatSynth / cybr-mats deterministic channel proofs (seam_ratio ~1.0 == indistinguishable from interior pixels!)
    n_vec = nrm_f * 2.0 - 1.0
    n_len = np.linalg.norm(n_vec, axis=-1)
    seam_x = float(np.mean(np.abs(h_norm[:, 0] - h_norm[:, -1])))
    int_x = max(1e-5, float(np.mean(np.abs(h_norm[:, 1] - h_norm[:, 0]))))
    seam_y = float(np.mean(np.abs(h_norm[0, :] - h_norm[-1, :])))
    int_y = max(1e-5, float(np.mean(np.abs(h_norm[1, :] - h_norm[0, :]))))
    seam_ratio = max(seam_x / int_x, seam_y / int_y)
    audit = {
        "res": int(alb_srgb.shape[0]),
        "finite": bool(np.isfinite(alb_lin_np).all() and np.isfinite(n_vec).all() and np.isfinite(h_f).all()),
        "albedo_lin_mean": round(float(alb_lin_np.mean()), 4),
        "albedo_lin_p95": round(float(np.percentile(alb_lin_np, 95)), 4),
        "roughness_mean": round(float(rgh_f.mean()), 4),
        "roughness_std": round(float(rgh_f.std()), 4),
        "ao_mean": round(float(ao_f.mean()), 4),
        "ao_p05": round(float(np.percentile(ao_f, 5)), 4),
        "normal_unit_err": round(float(np.max(np.abs(n_len - 1.0))), 5),
        "height_span_mm": round(float(h_hi - h_lo), 2),
        "toroidal_seam_ratio": round(seam_ratio, 3),
    }

    alb_b = _png_bytes(Image.fromarray(alb_srgb, mode="RGB"))
    nrm_b = _png_bytes(Image.fromarray(nrm_u8, mode="RGB"))
    orm_b = _png_bytes(Image.fromarray(orm_u8, mode="RGB"))
    h16_b = _png_bytes(Image.fromarray(h16_u16))

    paths: dict[str, str] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for tag, blob in [("albedo", alb_b), ("normal", nrm_b), ("orm", orm_b), ("height16", h16_b)]:
            p = out_dir / f"{name}_{tag}.png"
            p.write_bytes(blob)
            paths[tag] = str(p)
        (out_dir / f"{name}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return SynthesizedMaterialPack(
        name=name,
        albedo_png=alb_b,
        normal_png=nrm_b,
        orm_png=orm_b,
        height16_png=h16_b,
        audit=audit,
        paths=paths,
    )


# ==============================================================================
# 1. COHERENT HOOP-EXPANSION FRACTURE FRONT PONDEROSA PINE RHYTIDOME BARK (2K)
# ==============================================================================

def _sample_torus(g: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    h, w = g.shape
    padded = F.pad(g[None, None], (2, 2, 2, 2), mode="circular")
    uv = torch.stack(((x.remainder(1.0) * w + 2.0) / (w + 4.0), (y.remainder(1.0) * h + 2.0) / (h + 4.0)), -1)
    return F.grid_sample(padded, 2.0 * uv[None] - 1.0, mode="bicubic", align_corners=False)[0, 0]


def _plates_torus(x: torch.Tensor, y: torch.Tensor, nx: int, ny: int, gen: torch.Generator):
    """Strictly periodic anisotropic competing fracture fronts on a torus -> (edge_gap, plate_trait, cell_radius)."""
    seeds = torch.rand((3, nx * ny), device=x.device, generator=gen)
    xu, yv = x.remainder(1.0) * nx, y.remainder(1.0) * ny
    ix, iy = xu.floor().int(), yv.floor().int()
    fx, fy = xu - ix, yv - iy
    first = torch.full_like(fx, 100.0)
    second = torch.full_like(fx, 100.0)
    label = torch.zeros_like(ix)
    for j in range(-2, 3):
        for i in range(-2, 3):
            idx = (iy + j).remainder(ny) * nx + (ix + i).remainder(nx)
            dx = fx - i - 0.11 - 0.78 * seeds[0, idx]
            dy = fy - j - 0.11 - 0.78 * seeds[1, idx]
            dist = dx * dx + dy * dy
            better = dist < first
            label = torch.where(better, idx, label)
            second = torch.minimum(second, torch.maximum(first, dist))
            first = torch.minimum(first, dist)
    if x.device.type == "cuda":
        torch.cuda.synchronize()
    return (second.sqrt() - first.sqrt()) * 0.5, seeds[2, label], first.sqrt()


def synth_ponderosa_rhytidome(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 404,
    flaking: float = 0.72,
    lichen: float = 0.28,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Coherent 2K Old-Growth Sierra Ponderosa Pine Rhytidome Bark:
    Bold chunky interlocking jigsaw bark plates (~10-16cm wide, ~30-48cm tall) separated by deep
    34mm dark shadowy braided V-furrows, layered exfoliating warm cinnamon-umber & weathered
    charcoal-brown cork scales, peeling silver-grey lips, vertical fibrous grain & crustose lichen.
    Designed for crisp 1:1 flow-UV + Steep POM rendering (ZERO triplanar/stochastic blur!)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    width, height = 960.0, 1280.0
    aniso = 3.85          # elongated irregular vertical Yosemite Ponderosa bark ridges (ZERO cobblestone hexagons!)
    plate_scale = 6.8
    fissure_mm = 26.0

    def _hetero(x: torch.Tensor, y: torch.Tensor, fx: int, fy: int) -> torch.Tensor:
        return _sample_torus(torch.randn((fy, fx), device=dev, generator=gen), x, y)

    with torch.no_grad():
        # 1. Hoop-expansion stress-shadow & crack-tip propagation PDE on periodic torus -> fissure_age
        sim_r = 256
        sy, sx = _axes(sim_r, dev)
        toughness = 1.0 + 0.24 * _hetero(sx, sy, 16, 6) + 0.14 * _hetero(sx, sy, 64, 22)
        damage = torch.zeros((sim_r, sim_r), device=dev, dtype=torch.float32)
        fissure_age = torch.zeros((sim_r, sim_r), device=dev, dtype=torch.float32)
        for step in range(44):
            frac = (step + 1) / 44.0
            shadow = _periodic_blur(damage, sigma_y=3.8, sigma_x=14.0)
            tip_boost = _periodic_blur(damage, sigma_y=11.0, sigma_x=1.4) - _periodic_blur(damage, sigma_y=2.2, sigma_x=1.4)
            hoop_stress = (0.72 + 1.08 * frac) * (1.0 - 0.90 * shadow).clamp(0.05, 1.0) + 0.60 * tip_boost.clamp(0.0, 1.0)
            new_crack = ((hoop_stress - toughness).clamp_min(0.0) * 2.8).clamp(0.0, 1.0)
            damage = (damage + new_crack * (1.0 - damage * 0.74)).clamp(0.0, 1.0)
            fissure_age = fissure_age + (damage > 0.24).float() / 44.0

        y, x = _axes(R, dev)
        def strands(fx: int, fy: int) -> torch.Tensor:
            return _hetero(x, y, fx, fy)

        age = _sample_torus(fissure_age, x, y).clamp(0.0, 1.0)
        weather = strands(14, 7)
        shred_coarse = strands(240, 36)
        fib = strands(680, 96)
        splinter = strands(1080, 320)
        cork_fine = strands(760, 960)
        chips = strands(142, 240)
        dust = strands(1240, 940)

        # Bold organic meandering warp -> unmistakable interlocking jigsaw bark plates (ZERO geometric straight lines!)
        warp = 13.5 * strands(16, 7) + 6.4 * strands(44, 20) + 2.8 * strands(108, 64) + 1.20 * chips + 0.60 * shred_coarse + 0.32 * cork_fine
        shear = 19.0 * strands(14, 8) + 8.0 * strands(42, 28) + 3.0 * strands(112, 86) + 1.15 * chips + 0.55 * splinter
        X, Y = x + warp / width, y + shear / height

        # Scale 1: Bold chunky primary Ponderosa jigsaw bark plates & wide deep braided V-furrows
        nx = max(6, round(plate_scale * 1.25))
        ny = max(3, round(nx / aniso))
        gap, patina, radius = _plates_torus(X, Y, nx, ny, gen)
        dist = gap * width / float(nx)
        aperture = (4.2 + 12.5 * age + 2.2 * weather + 1.1 * shred_coarse).clamp(2.2, 22.0)
        deep_fissure = (1.0 - dist / aperture).clamp(0.0, 1.0)
        shoulder = torch.exp(-dist / (aperture * 1.65))
        plate_mask = (1.0 - deep_fissure).clamp(0.0, 1.0)

        # Scale 2: Secondary cross-checks & horizontal/diagonal jigsaw plate fractures
        nx2 = max(14, round(nx * 1.95))
        ny2 = max(5, round(nx2 / max(1.4, aniso * 0.72)))
        gap2, oxidation, _ = _plates_torus(X + 0.34 * warp / width, Y + 0.25 * shear / height, nx2, ny2, gen)
        arrest = _smoothstep(-0.65, 0.78, weather * 0.52 + strands(34, 19) * 0.48 + age)
        split = (1.0 - gap2 * width / float(nx2) / 3.8).clamp(0.0, 1.0) * arrest

        # Scale 3 & 4: Flaking jigsaw cork scales (Signature Ponderosa puzzle-piece laminar flakes!)
        gap3, scale, tip = _plates_torus(
            x + (0.32 * warp + 0.32 * chips) / width,
            y + (0.45 * shear + 0.50 * chips + 0.26 * dust) / height,
            34, 78, gen,
        )
        gap4, chip, _ = _plates_torus(
            x + (0.22 * warp + 0.38 * splinter) / width,
            y + (0.26 * shear + 0.40 * dust) / height,
            88, 165, gen,
        )
        strata = (y * 96.0 + 0.58 * scale + 0.10 * shear + 0.062 * chips + 0.030 * dust).remainder(1.0)
        detach = _smoothstep(0.14, 0.80, scale + 0.24 * weather) * plate_mask * flaking
        terrace = (strata - 0.5) * detach
        peel = torch.exp(-((strata - 0.91) / 0.075) ** 2) * detach
        curl = torch.exp(-gap3 * 9.5) * _smoothstep(0.12, 0.68, scale) * tip
        lip = torch.exp(-gap4 * 12.0) * chip

        loss = 0.34 * patina + 0.26 * oxidation + 0.28 * scale + 0.12 * chip + 0.08 * weather + 0.14 * shoulder
        layer1 = _smoothstep(0.24, 0.30, 1.0 - loss + 0.24 * (0.72 - flaking))
        layer2 = _smoothstep(0.48, 0.54, 1.0 - loss + 0.29 * (0.72 - flaking))
        exposed_inner = (1.0 - 0.50 * layer1 - 0.50 * layer2 + 0.22 * shoulder).clamp(0.0, 1.0)
        pits = (-dust - 0.45 * splinter - 1.05).clamp(0.0, 1.0)
        fiss_fibers = 0.42 * shred_coarse + 0.32 * fib + 0.16 * splinter + 0.10 * cork_fine

        # Razor-crisp flat-topped papery Yosemite jigsaw bark flakes & deep dark shadow fissures (ZERO soft bump-cylinder look!)
        crown_flat = (1.0 - 0.14 * shoulder) * plate_mask
        relief = (
            1.15 * crown_flat
            + 2.1 * patina + 1.6 * oxidation + flaking * (5.4 * scale + 3.6 * chip + 3.6 * curl + 2.4 * lip)
            + 4.4 * terrace + 2.8 * peel + 2.8 * layer1 + 2.1 * layer2 + 0.55 * weather - 0.30 * radius
            + 1.35 * shred_coarse
        )
        fiss_prof = _smoothstep(0.06, 0.82, deep_fissure)
        h_mm = (
            relief * plate_mask
            - fissure_mm * (0.84 * (fiss_prof ** 1.38) + 0.10 * shoulder) * (0.78 + 0.44 * age)
            + 0.95 * fiss_fibers * fiss_prof
            - 7.6 * split
            + 0.62 * chips + 0.48 * cork_fine + 0.68 * fib + 0.52 * splinter - 0.72 * pits
        )

        # Photographic weathered dry Yosemite Ponderosa bark: crisp dry silver-ash papery flake rims,
        # warm taupe-grey weathered plates & deep pitch-dark charcoal V-fissures (ZERO soft muddy midtones!)
        c_outer  = torch.tensor((0.405, 0.365, 0.328), device=dev) ** 2.2
        c_silver = torch.tensor((0.605, 0.575, 0.535), device=dev) ** 2.2
        c_inner  = torch.tensor((0.425, 0.325, 0.248), device=dev) ** 2.2
        c_fiss   = torch.tensor((0.048, 0.040, 0.036), device=dev) ** 2.2

        plate_col = torch.lerp(c_outer, c_inner, (exposed_inner * 0.52)[..., None])
        bleach = (curl * 0.56 + lip * 0.46 + peel * 0.42 + _smoothstep(0.30, 1.30, weather + 0.48 * shred_coarse) * 0.32).clamp(0.0, 0.74)
        plate_col = torch.lerp(plate_col, c_silver, bleach[..., None])
        # High-frequency crispy dry flake & vertical splinter contrast
        value = (
            0.34 * (patina - 0.5) + 0.28 * (oxidation - 0.5) + 0.40 * (scale - 0.5) + 0.30 * (chip - 0.5)
            + 0.18 * weather + 0.28 * shred_coarse + 0.26 * chips + 0.28 * cork_fine + 0.34 * fib
            + 0.32 * splinter + 0.22 * dust - 0.58 * pits + 0.48 * curl + 0.42 * lip + 0.46 * terrace + 0.44 * peel
        )
        plate_col = plate_col * torch.exp(value.clamp(-1.02, 0.76)[..., None])
        fiss_col = c_fiss * torch.exp((0.30 * fiss_fibers).clamp(-0.50, 0.50)[..., None])
        fiss_mix = (fiss_prof * 0.92 + 0.12 * shoulder + 0.56 * split).clamp(0.0, 0.96)
        albedo_lin = torch.lerp(plate_col, fiss_col, fiss_mix[..., None])

        # Authentic crustose pale sage-grey & mossy lichen flecks on raised bark ridges
        if lichen > 0.01:
            lich_n = 0.44 * strands(28, 16) + 0.32 * chips + 0.24 * dust
            ledge_up = (torch.roll(h_mm, -1, dims=0) - h_mm).clamp_min(0.0)
            ledge_b = _smoothstep(0.04, 0.48, ledge_up)
            lich_thr = 0.82 - 0.50 * lichen
            lichen_mask = torch.sigmoid((lich_n + 0.28 * ledge_b - lich_thr) * 8.5) * plate_mask * (0.45 + 0.55 * layer1)
            c_lich_grey = torch.tensor((0.365, 0.388, 0.325), device=dev).view(1, 1, 3) ** 2.2
            c_lich_wolf = torch.tensor((0.355, 0.415, 0.195), device=dev).view(1, 1, 3) ** 2.2
            wolf_sel = _smoothstep(0.35, 1.25, strands(38, 24))[..., None]
            lichen_col = torch.lerp(c_lich_grey, c_lich_wolf, wolf_sel * 0.42)
            albedo_lin = torch.lerp(albedo_lin, lichen_col, (0.50 * lichen_mask)[..., None])
        else:
            lichen_mask = torch.zeros_like(h_mm)

        normal_gl, ao = _height_to_normal_hbao(
            h_mm, tile_mm_x=width, tile_mm_y=height,
            normal_blur_px=0.14, normal_gain=1.42, hbao_strength=1.48, max_radius_mm=34.0,
        )
        ao = (ao.pow(0.96) * (1.0 - 0.52 * deep_fissure)).clamp(0.14, 1.0)
        albedo_lin = (albedo_lin * (0.60 + 0.40 * ao[..., None])).clamp(0.010, 0.54)
        roughness = (0.86 + 0.10 * deep_fissure + 0.05 * lichen_mask - 0.10 * layer2 - 0.08 * peel + 0.06 * cork_fine + 0.04 * pits).clamp(0.64, 0.98)

    return _pack_and_audit("ponderosa_rhytidome", albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


# ==============================================================================
# 2. COHERENT POLYMINERALIC FOREST SIERRA GRANODIORITE (DRY & WET STREAM VARIANTS)
# ==============================================================================

def synth_sierra_granodiorite(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 1101,
    wet_stream: bool = False,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Coherent 2K Yosemite Polymineralic Granodiorite (Voronoi spall-cleavage + resolved quartz/feldspar/biotite)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 920.0

    with torch.no_grad():
        macro = _multiscale_torus(R, [(2, 2, 0.44), (5, 5, 0.34), (11, 11, 0.22)], gen, dev)
        sheeting = _multiscale_torus(R, [(3, 2, 0.50), (8, 6, 0.32), (19, 14, 0.18)], gen, dev)
        exfol_step = 0.62 * torch.tanh(sheeting * 2.5) + 0.38 * torch.tanh(_multiscale_torus(R, [(7, 5, 0.55), (17, 13, 0.45)], gen, dev) * 2.1)

        y_g, x_g = _axes(R, dev)
        wx_m = 0.022 * _multiscale_torus(R, [(6, 6, 0.50), (16, 16, 0.32), (38, 38, 0.18)], gen, dev)
        wy_m = 0.022 * _multiscale_torus(R, [(6, 6, 0.50), (16, 16, 0.32), (38, 38, 0.18)], gen, dev)
        gap_sp0, sp0_id, sp0_ori = _periodic_voronoi_crystals(R, 7, 0.92, gen, dev, (wx_m * 1.4, wy_m * 1.4))
        gap_sp1, sp1_id, sp1_ori = _periodic_voronoi_crystals(R, 18, 0.90, gen, dev, (wx_m, wy_m))
        gap_sp2, sp2_id, sp2_ori = _periodic_voronoi_crystals(R, 44, 0.90, gen, dev, (wx_m * 0.65, -wy_m * 0.65))

        joint_crack = (
            (1.0 - _smoothstep(0.0, 0.044, gap_sp0)) * _smoothstep(-0.35, 0.65, macro + 0.4 * sheeting)
            + 0.72 * (1.0 - _smoothstep(0.0, 0.036, gap_sp1)) * _smoothstep(-0.05, 0.85, -macro + 0.35 * sheeting)
        ).clamp(0.0, 1.0)

        spall_tilt = (sp1_ori - 0.5) * torch.sin(x_g * 18.0 + sp1_id * 6.283) + (sp2_ori - 0.5) * torch.cos(y_g * 44.0 + sp2_id * 6.283) * 0.55
        spall_terrace = (
            8.2 * (sp0_id - 0.5) * _smoothstep(0.01, 0.10, gap_sp0)
            + 5.8 * (sp1_id - 0.5) * _smoothstep(0.01, 0.14, gap_sp1)
            + 3.2 * (sp2_id - 0.5) * _smoothstep(0.01, 0.16, gap_sp2)
            + 3.0 * spall_tilt
        )
        spall_edge_groove = (1.0 - _smoothstep(0.0, 0.072, gap_sp1)) * 0.76 + (1.0 - _smoothstep(0.0, 0.085, gap_sp2)) * 0.48

        wx_g = 0.0025 * _multiscale_torus(R, [(48, 48, 0.55), (120, 120, 0.45)], gen, dev)
        wy_g = 0.0025 * _multiscale_torus(R, [(48, 48, 0.55), (120, 120, 0.45)], gen, dev)
        gap_p, min_p, ori_p = _periodic_voronoi_crystals(R, 110, 0.92, gen, dev, (wx_g, wy_g))
        gap_c, min_c, ori_c = _periodic_voronoi_crystals(R, 210, 0.92, gen, dev, (wx_g * 0.8, wy_g * 0.8))
        micro_grain = _multiscale_torus(R, [(150, 150, 0.45), (320, 320, 0.35), (540, 540, 0.20)], gen, dev)
        cleavage = _multiscale_torus(R, [(75, 190, 0.52), (190, 90, 0.48)], gen, dev)
        fine_var = _smoothstep(0.55, 1.50, _multiscale_torus(R, [(96, 96, 0.55), (210, 210, 0.45)], gen, dev))

        use_pheno = (min_p > 0.74) | ((min_p < 0.13) & (fine_var > 0.35))
        min_id = torch.where(use_pheno, min_p, min_c)
        min_ori = torch.where(use_pheno, ori_p, ori_c)
        gap_eff = torch.where(use_pheno, gap_p, gap_c)

        is_biotite = (min_id < 0.175) | ((min_id < 0.220) & (fine_var > 0.54))
        is_plag = (~is_biotite) & (min_id < 0.46)
        is_feld = (~is_biotite) & (min_id >= 0.46) & (min_id < 0.76)
        is_quartz = (~is_biotite) & (min_id >= 0.76)

        feld_pit = _smoothstep(1.15, 2.05, micro_grain) * (is_feld.float() + 0.4 * is_biotite.float())
        weather_pit = _smoothstep(1.15, 2.10, -_multiscale_torus(R, [(52, 52, 0.52), (135, 135, 0.48)], gen, dev))
        crystal_h = 1.65 * (min_ori - 0.5) + 0.65 * _smoothstep(0.0, 0.18, gap_eff) + 0.52 * cleavage - 1.05 * is_biotite.float() - 1.05 * feld_pit

        h_mm = (
            11.0 * macro + 16.5 * exfol_step + spall_terrace * 1.65
            - 5.8 * spall_edge_groove - 24.0 * joint_crack
            + 2.8 * crystal_h - 4.4 * weather_pit + 1.05 * micro_grain
        )
        normal_gl, ao_raw = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, normal_blur_px=0.28, normal_gain=1.18, hbao_strength=1.18, max_radius_mm=42.0,
        )
        ao = (ao_raw.pow(0.95) * (1.0 - 0.48 * joint_crack - 0.18 * spall_edge_groove)).clamp(0.14, 1.0)

        # True physical photographic Sierra granodiorite (weathered salt-and-pepper ~0.155 lin dry, dark glossy ~0.060 lin wet!):
        c_quartz  = torch.tensor([0.620, 0.608, 0.586], device=dev) ** 2.2
        c_feld    = torch.tensor([0.558, 0.534, 0.498], device=dev) ** 2.2
        c_plag    = torch.tensor([0.482, 0.474, 0.462], device=dev) ** 2.2
        c_biotite = torch.tensor([0.235, 0.228, 0.220], device=dev) ** 2.2
        c_ochre   = torch.tensor([0.465, 0.382, 0.285], device=dev) ** 2.2
        c_varnish = torch.tensor([0.268, 0.258, 0.250], device=dev) ** 2.2
        c_lichen  = torch.tensor([0.385, 0.408, 0.332], device=dev) ** 2.2  # desaturated sage-grey alpine crustose lichen!
        c_crack   = torch.tensor([0.135, 0.126, 0.118], device=dev) ** 2.2

        stone = (
            is_quartz.float()[..., None] * c_quartz
            + is_feld.float()[..., None] * c_feld
            + is_plag.float()[..., None] * c_plag
            + is_biotite.float()[..., None] * c_biotite
        )
        stone = stone * (0.86 + 0.28 * min_ori[..., None])
        fresh_spall = _smoothstep(0.58, 0.92, sp0_id * 0.55 + sp1_id * 0.45)
        ochre_stain = _smoothstep(0.15, 1.35, _multiscale_torus(R, [(4, 4, 0.55), (12, 12, 0.45)], gen, dev)) * (1.0 - 0.55 * fresh_spall)
        varnish_streak = _smoothstep(0.18, 1.30, _multiscale_torus(R, [(2, 9, 0.58), (6, 22, 0.42)], gen, dev)) * (1.0 - 0.45 * fresh_spall)
        stone = torch.lerp(stone, c_ochre, (ochre_stain * 0.46)[..., None])
        stone = torch.lerp(stone, c_varnish, (varnish_streak * 0.58)[..., None])
        q_vein = (1.0 - _smoothstep(0.0, 0.022, gap_sp0)) * _smoothstep(0.45, 0.95, sp0_ori) * (1.0 - joint_crack)
        stone = torch.lerp(stone, c_quartz * 1.18, (q_vein * 0.34)[..., None])

        if not wet_stream:
            lich_m = _smoothstep(0.92, 1.48, _multiscale_torus(R, [(7, 7, 0.52), (19, 19, 0.48)], gen, dev)) * (1.0 - joint_crack) * (1.0 - 0.65 * fresh_spall)
            stone = torch.lerp(stone, c_lichen, (lich_m * 0.36)[..., None])
        else:
            lich_m = torch.zeros_like(macro)
            # Dark glossy riverine manganese + deep olive-charcoal biofilm inside submerged/splashed granite crevices!
            biofilm = _smoothstep(0.25, 1.25, -macro + 0.45 * sheeting) * (0.35 + 0.65 * (1.0 - ao))
            c_bio = torch.tensor([0.110, 0.128, 0.088], device=dev) ** 2.2
            stone = torch.lerp(stone, c_bio, (biofilm * 0.62)[..., None])

        stone = torch.lerp(stone, c_crack, (joint_crack * 0.82 + spall_edge_groove * 0.28).clamp(0.0, 0.88)[..., None])
        patina_var = (0.76 + 0.44 * _smoothstep(-1.1, 1.1, macro * 0.55 + (sp0_id - 0.5) * 0.90 + (sp1_id - 0.5) * 0.45))[..., None]
        albedo_lin = (stone * patina_var * (0.58 + 0.42 * ao[..., None])).clamp(0.015, 0.52)

        mica_glint = is_biotite.float() * (min_ori > 0.56).float()
        qtz_glint = is_quartz.float() * (min_ori > 0.64).float()
        roughness = (
            0.84 - 0.34 * mica_glint - 0.28 * qtz_glint - 0.10 * fresh_spall
            + 0.12 * joint_crack + 0.08 * lich_m + 0.07 * feld_pit + 0.06 * weather_pit - 0.08 * varnish_streak
        ).clamp(0.38, 0.96)

        if wet_stream:
            # Physical porous creek granite saturation: dark wet slate (~0.060 lin mean) + glossy wet Fresnel sheen!
            albedo_lin = (torch.pow(albedo_lin.clamp_min(1e-4), 1.08) * 0.46).clamp(0.014, 0.22)
            roughness = (roughness * 0.26 - 0.04 * (1.0 - joint_crack) + 0.14 * joint_crack).clamp(0.09, 0.36)

    tag = "sierra_wet_granite" if wet_stream else "sierra_granodiorite_forest"
    return _pack_and_audit(tag, albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


# ==============================================================================
# 3. COHERENT MULTI-SCALE BRYOPHYTE CUSHION MOSS (ZERO SMOOTH GREEN FELT!)
# ==============================================================================

def synth_bryophyte_moss(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 1707,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Coherent velvety Sierra *Hypnum*/*Dicranum* bryophyte moss cushions + 3,200 branching micro-frond tufts."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 520.0

    with torch.no_grad():
        # Soft organic pillowy hummocks (ZERO sharp Voronoi worm-maze outlines!)
        mound_mac = _multiscale_torus(R, [(3, 3, 0.50), (7, 7, 0.32), (16, 16, 0.18)], gen, dev)
        mound_med = _multiscale_torus(R, [(18, 18, 0.48), (42, 42, 0.34), (92, 92, 0.18)], gen, dev)
        cushions = _smoothstep(-1.05, 1.30, mound_mac * 0.68 + mound_med * 0.32)
        valley_humus = _smoothstep(0.42, 0.08, cushions) * _smoothstep(-0.45, 0.80, -mound_med)

        # Deposit 3,600 overlapping miniature branching bryophyte moss fronds/star-tufts on the torus!
        tuft_h = torch.zeros((R, R), device=dev, dtype=torch.float32)
        tuft_tip = torch.zeros((R, R), device=dev, dtype=torch.float32)
        n_shoots = 3600
        sx = torch.rand((n_shoots,), generator=gen, device=dev) * float(R)
        sy = torch.rand((n_shoots,), generator=gen, device=dev) * float(R)
        ang = torch.rand((n_shoots,), generator=gen, device=dev) * (2.0 * math.pi)
        slen = 7.0 + 13.0 * torch.rand((n_shoots,), generator=gen, device=dev)
        swid = 1.6 + 1.8 * torch.rand((n_shoots,), generator=gen, device=dev)
        amp = 0.65 + 0.65 * torch.rand((n_shoots,), generator=gen, device=dev)

        rad = 15
        ox = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
        oy = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
        oy_g, ox_g = torch.meshgrid(oy, ox, indexing="ij")
        fh = tuft_h.view(-1)
        ft = tuft_tip.view(-1)
        for b0 in range(0, n_shoots, 300):
            b1 = min(n_shoots, b0 + 300)
            ca = torch.cos(ang[b0:b1])[:, None, None]
            sa = torch.sin(ang[b0:b1])[:, None, None]
            u = ox_g[None] * ca + oy_g[None] * sa
            v = -ox_g[None] * sa + oy_g[None] * ca
            L = slen[b0:b1, None, None]
            W = swid[b0:b1, None, None]
            # Feathered fern-like bryophyte frond silhouette (tapered stem + serrated leaflet ribs!)
            t_along = (u / L).clamp(-1.0, 1.0)
            env_u = (1.0 - t_along * t_along).clamp_min(0.0)
            rib = 0.72 + 0.28 * torch.cos(u * 1.45)
            body = torch.exp(-((v / (W * (0.45 + 0.55 * env_u) * rib).clamp_min(0.35)) ** 2)) * env_u * (u.abs() < L).float()
            h_s = body * amp[b0:b1, None, None]
            tip_s = body * _smoothstep(-0.2, 0.85, t_along) * amp[b0:b1, None, None]
            px = (sx[b0:b1, None, None].long() + ox_g[None].long()).remainder(R)
            py = (sy[b0:b1, None, None].long() + oy_g[None].long()).remainder(R)
            fidx = (py * R + px).reshape(-1)
            fh.scatter_reduce_(0, fidx, h_s.reshape(-1), reduce="amax", include_self=True)
            ft.scatter_reduce_(0, fidx, tip_s.reshape(-1), reduce="amax", include_self=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        micro_velvet = _multiscale_torus(R, [(120, 120, 0.52), (280, 280, 0.48)], gen, dev)
        h_mm = (
            15.0 * cushions
            + 7.5 * tuft_h * (0.30 + 0.70 * cushions)
            + 1.05 * micro_velvet
            - 6.5 * valley_humus
        )
        normal_gl, ao_raw = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, normal_blur_px=0.24, normal_gain=1.22, hbao_strength=1.35, max_radius_mm=30.0,
        )
        ao = ao_raw.pow(0.92).clamp(0.18, 1.0)

        # Desaturated photographic Sierra olive-umber bryophyte moss (~0.066 lin mean, ZERO neon lawn-green, ZERO black mud!)
        c_deep_olive = torch.tensor([0.275, 0.312, 0.188], device=dev) ** 2.2
        c_mid_moss   = torch.tensor([0.365, 0.405, 0.242], device=dev) ** 2.2
        c_gold_tip   = torch.tensor([0.455, 0.462, 0.282], device=dev) ** 2.2
        c_humus      = torch.tensor([0.250, 0.195, 0.145], device=dev) ** 2.2
        c_litter     = torch.tensor([0.425, 0.322, 0.222], device=dev) ** 2.2  # dry brown pine-needle bits woven in moss!

        moss_col = torch.lerp(c_deep_olive, c_mid_moss, (0.20 + 0.55 * cushions + 0.25 * tuft_h.clamp(0, 1)).clamp(0, 1)[..., None])
        moss_col = torch.lerp(moss_col, c_gold_tip, (tuft_tip.clamp(0, 1) * 0.38)[..., None])
        litter_bits = _smoothstep(1.15, 1.95, micro_velvet + 0.5 * mound_med) * cushions
        moss_col = torch.lerp(moss_col, c_litter, (litter_bits * 0.45)[..., None])
        moss_col = torch.lerp(moss_col, c_humus, (valley_humus * 0.85)[..., None])
        albedo_lin = (moss_col * (0.62 + 0.38 * ao[..., None])).clamp(0.018, 0.30)
        roughness = (0.93 - 0.12 * tuft_tip.clamp(0, 1) + 0.05 * valley_humus - 0.06 * litter_bits).clamp(0.76, 0.98)

    return _pack_and_audit("sierra_bryophyte_moss", albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


# ==============================================================================
# 4. COHERENT DARK FOREST HUMUS & GRANITE GRIT CAVITY LAYER (SEAM FUSION LAYER!)
# ==============================================================================

def synth_forest_humus_cavity(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 1808,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Damp decomposed conifer humus, root-collar peat, and dark mineral grit for ground-contact crevice fusion."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 650.0

    with torch.no_grad():
        macro = _multiscale_torus(R, [(3, 3, 0.50), (9, 9, 0.32), (24, 24, 0.18)], gen, dev)
        clumps = _multiscale_torus(R, [(22, 22, 0.48), (58, 58, 0.34), (140, 140, 0.18)], gen, dev)
        gap_g, cid_g, ori_g = _periodic_voronoi_crystals(R, 96, 0.92, gen, dev)
        grit = _smoothstep(0.0, 0.16, gap_g) * (cid_g > 0.72).float()
        h_mm = 6.5 * macro + 3.8 * clumps + 2.2 * grit
        normal_gl, ao_raw = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, normal_blur_px=0.28, normal_gain=0.95, hbao_strength=0.80, max_radius_mm=24.0,
        )
        ao = ao_raw.pow(0.88).clamp(0.20, 1.0)
        c_peat = torch.tensor([0.225, 0.185, 0.148], device=dev) ** 2.2
        c_duff = torch.tensor([0.305, 0.242, 0.182], device=dev) ** 2.2
        c_grit = torch.tensor([0.435, 0.418, 0.392], device=dev) ** 2.2
        col = torch.lerp(c_peat, c_duff, _smoothstep(-1.0, 1.0, macro * 0.6 + clumps * 0.4)[..., None])
        col = torch.lerp(col, c_grit, (grit * 0.45)[..., None])
        albedo_lin = (col * (0.64 + 0.36 * ao[..., None])).clamp(0.016, 0.30)
        roughness = (0.92 - 0.10 * grit + 0.05 * (1.0 - ao)).clamp(0.80, 0.98)

    return _pack_and_audit("forest_humus_cavity", albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


# ==============================================================================
# 5. COHERENT MULTI-LAYER SIERRA PINE-NEEDLE DUFF & FOREST LITTER (2K TOROIDAL!)
# ==============================================================================

def synth_sierra_pine_duff(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 1909,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Coherent 2K Sierra Ponderosa Forest Floor Duff: dark crumbly humic peat + 9,000 full-scale curved
    fallen Ponderosa pine needles (10-20cm physical length, layered across 6 depth strata from dark matted decay
    up to warm cinnamon/russet/ochre/silver curled needles) + flaky bark chips & tiny grit. ZERO straight black sticks!"""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 900.0
    scale_px = float(R) / 2048.0

    with torch.no_grad():
        # 1. Rich crumbly dark humic forest loam + fine organic micro-crumb & subtle tiny quartz dust
        soil_mac = _multiscale_torus(R, [(3, 3, 0.48), (9, 9, 0.34), (24, 24, 0.18)], gen, dev)
        soil_crb = _multiscale_torus(R, [(38, 38, 0.46), (104, 104, 0.34), (260, 260, 0.20)], gen, dev)
        soil_fin = _multiscale_torus(R, [(260, 260, 0.52), (620, 620, 0.48)], gen, dev)
        # Subtle sparse fine quartz sand specks (NOT giant mosaic tiles!)
        sand_speck = _smoothstep(1.65, 2.25, soil_fin + 0.35 * soil_crb)

        h_soil = 3.2 * soil_mac + 1.6 * soil_crb + 0.55 * soil_fin
        h_mm = h_soil.clone()
        c_soil_d = torch.tensor([0.215, 0.172, 0.132], device=dev) ** 2.2
        c_soil_m = torch.tensor([0.305, 0.238, 0.175], device=dev) ** 2.2
        c_grit   = torch.tensor([0.485, 0.462, 0.425], device=dev) ** 2.2
        alb = torch.lerp(c_soil_d, c_soil_m, _smoothstep(-1.2, 1.2, soil_mac * 0.45 + soil_crb * 0.55)[..., None])
        alb = torch.lerp(alb, c_grit, (sand_speck * 0.55)[..., None])
        rough = (0.95 - 0.08 * sand_speck + 0.03 * soil_fin).clamp(0.82, 0.98)

        # 2. Fast GPU multi-stratum curved Ponderosa pine needle mat (real 10-20cm curved needles = 110-230px half-len!)
        #    Rasterized via dense parametric curve samples along each curved needle (O(N * S) -> blazing fast at 2K!)
        def _deposit_curved_needle_stratum(
            n_count: int,
            len_px_rng: tuple[float, float],
            wid_px_rng: tuple[float, float],
            z_add: float,
            palette: list[tuple[float, float, float]],
            rgh_val: float,
            dark_damp: float = 1.0,
        ) -> None:
            nonlocal h_mm, alb, rough
            n_eff = max(180, int(n_count * (scale_px * scale_px)))
            pal = torch.tensor(palette, device=dev, dtype=torch.float32) ** 2.2

            sx = torch.rand((n_eff,), generator=gen, device=dev) * float(R)
            sy = torch.rand((n_eff,), generator=gen, device=dev) * float(R)
            ang = torch.rand((n_eff,), generator=gen, device=dev) * (2.0 * math.pi)
            # Real gentle curved pine needle arc (bend deflection 6..26px perpendicular to chord!)
            nlen = (len_px_rng[0] + (len_px_rng[1] - len_px_rng[0]) * torch.rand((n_eff,), generator=gen, device=dev)) * scale_px
            bend = (torch.rand((n_eff,), generator=gen, device=dev) * 2.0 - 1.0) * (0.14 * nlen)
            nwid = (wid_px_rng[0] + (wid_px_rng[1] - wid_px_rng[0]) * torch.rand((n_eff,), generator=gen, device=dev)) * scale_px
            col_i = torch.randint(0, len(palette), (n_eff,), generator=gen, device=dev)
            bright = (0.76 + 0.48 * torch.rand((n_eff,), generator=gen, device=dev)) * dark_damp
            n_col = pal[col_i] * bright[:, None]
            z_rnd = z_add + 2.2 * torch.rand((n_eff,), generator=gen, device=dev)

            # Stamp each curved needle as dense overlapping rounded cross-section beads along its parabolic arc!
            n_steps = max(48, int(round(len_px_rng[1] * scale_px * 0.78)))
            ts = torch.linspace(-1.0, 1.0, n_steps, device=dev, dtype=torch.float32)  # (S,)
            # Cross-section offsets perpendicular to needle tangent (-3..+3 px)
            max_w = max(2, int(math.ceil(wid_px_rng[1] * scale_px)))
            ws = torch.arange(-max_w, max_w + 1, device=dev, dtype=torch.float32)  # (W,)

            lay_h = torch.full((R, R), -1e4, device=dev, dtype=torch.float32)
            lay_w = torch.zeros((R, R), device=dev, dtype=torch.float32)
            lay_c_buf = torch.zeros((3, R * R), device=dev, dtype=torch.float32)
            fh = lay_h.view(-1)
            fw = lay_w.view(-1)
            fc0, fc1, fc2 = lay_c_buf[0], lay_c_buf[1], lay_c_buf[2]

            tip_shift = torch.tensor([1.14, 1.05, 0.92], device=dev)
            batch = 320
            for b0 in range(0, n_eff, batch):
                b1 = min(n_eff, b0 + batch)
                ca = torch.cos(ang[b0:b1])[:, None]   # (B,1)
                sa = torch.sin(ang[b0:b1])[:, None]
                L = nlen[b0:b1, None] * 0.5           # half-length
                B_curv = bend[b0:b1, None]
                # Parabolic curve u(t) = L*t, v(t) = B_curv*(1 - t^2)
                u_s = L * ts[None, :]                 # (B,S)
                v_s = B_curv * (1.0 - ts[None, :] ** 2)
                # Local tangent -> perpendicular normal
                du = L
                dv = -2.0 * B_curv * ts[None, :]
                tl = torch.sqrt(du * du + dv * dv + 1e-6)
                nx_l = -dv / tl
                ny_l = du / tl
                # Rotate to image coordinates
                cx = sx[b0:b1, None] + u_s * ca - v_s * sa     # (B,S)
                cy = sy[b0:b1, None] + u_s * sa + v_s * ca
                px_d = nx_l * ca - ny_l * sa
                py_d = nx_l * sa + ny_l * ca

                # Expand across perpendicular width W
                px = (cx[:, :, None] + px_d[:, :, None] * ws[None, None, :]).round().long().remainder(R)
                py = (cy[:, :, None] + py_d[:, :, None] * ws[None, None, :]).round().long().remainder(R)

                w_loc = (nwid[b0:b1, None, None] * (1.0 - 0.55 * (ts[None, :, None] ** 2))).clamp_min(0.65)
                r2 = (ws[None, None, :] / w_loc) ** 2
                prof = (1.0 - r2).clamp_min(0.0).sqrt()
                # Smoothly fade ends of needle
                end_f = _smoothstep(1.0, 0.88, ts.abs())[None, :, None]
                prof = prof * end_f
                valid = prof > 0.04
                h_s = torch.where(valid, z_rnd[b0:b1, None, None] + 2.4 * prof, torch.full_like(prof, -1e4))
                w_s = prof * torch.exp((z_rnd[b0:b1, None, None] - z_add) * 0.65)

                # Base-to-tip warmth + cylindrical ridge highlight
                c_b = n_col[b0:b1, None, None, :] * (0.82 + 0.28 * prof[..., None])
                c_b = c_b * torch.lerp(torch.ones(3, device=dev), tip_shift, (0.5 + 0.5 * ts[None, :, None])[..., None])

                fidx = (py * R + px).reshape(-1)
                fh.scatter_reduce_(0, fidx, h_s.reshape(-1), reduce="amax", include_self=True)
                fw.scatter_add_(0, fidx, w_s.reshape(-1))
                fc0.scatter_add_(0, fidx, (w_s * c_b[:, :, :, 0]).reshape(-1))
                fc1.scatter_add_(0, fidx, (w_s * c_b[:, :, :, 1]).reshape(-1))
                fc2.scatter_add_(0, fidx, (w_s * c_b[:, :, :, 2]).reshape(-1))
            if dev.type == "cuda":
                torch.cuda.synchronize()

            cov = lay_w > 0.08
            lay_c = lay_c_buf.view(3, R, R).permute(1, 2, 0)
            c_norm = lay_c / lay_w.clamp_min(1e-5)[..., None]
            blend = _smoothstep(0.08, 0.45, lay_w)
            # Strictly stack needles ON TOP OF underlying terrain soil height h_soil!
            h_new = h_soil + lay_h
            h_mm = torch.where(cov, torch.maximum(h_mm, h_new), h_mm)
            alb = torch.lerp(alb, c_norm, blend[..., None])
            rough = torch.lerp(rough, torch.full_like(rough, rgh_val), blend * 0.85)

        # 5 dense photographic needle-litter strata (deep damp espresso-umber decay -> muted russet/grey-brown/silver top needles!)
        _deposit_curved_needle_stratum(
            2400, (95.0, 175.0), (2.2, 3.3), z_add=1.2,
            palette=[(0.19, 0.15, 0.11), (0.23, 0.17, 0.12), (0.17, 0.14, 0.11), (0.25, 0.19, 0.14)],
            rgh_val=0.92, dark_damp=0.88,
        )
        _deposit_curved_needle_stratum(
            2600, (115.0, 210.0), (2.0, 3.0), z_add=3.4,
            palette=[(0.28, 0.21, 0.15), (0.33, 0.24, 0.16), (0.27, 0.22, 0.18), (0.35, 0.27, 0.19)],
            rgh_val=0.88, dark_damp=0.94,
        )
        _deposit_curved_needle_stratum(
            2400, (130.0, 240.0), (1.8, 2.8), z_add=5.6,
            palette=[
                (0.38, 0.28, 0.19), (0.43, 0.33, 0.22), (0.35, 0.29, 0.24),
                (0.45, 0.38, 0.28), (0.40, 0.38, 0.35), (0.31, 0.23, 0.16),
            ],
            rgh_val=0.84, dark_damp=0.98,
        )
        _deposit_curved_needle_stratum(
            1800, (140.0, 255.0), (1.7, 2.6), z_add=7.8,
            palette=[
                (0.44, 0.33, 0.22), (0.48, 0.39, 0.28), (0.46, 0.43, 0.39),
                (0.38, 0.28, 0.19), (0.30, 0.29, 0.21), (0.45, 0.36, 0.25),
            ],
            rgh_val=0.80, dark_damp=1.00,
        )

        # 3. Irregular flaky fallen bark chips, dried twig splinters & tiny embedded granite chips on top of the needle mat!
        n_chips = max(40, int(190 * (scale_px * scale_px)))
        cx = torch.rand((n_chips,), generator=gen, device=dev) * float(R)
        cy = torch.rand((n_chips,), generator=gen, device=dev) * float(R)
        cang = torch.rand((n_chips,), generator=gen, device=dev) * (2.0 * math.pi)
        crx = (8.0 + 20.0 * torch.rand((n_chips,), generator=gen, device=dev)) * scale_px
        cry = (4.5 + 12.0 * torch.rand((n_chips,), generator=gen, device=dev)) * scale_px
        is_peb = torch.rand((n_chips,), generator=gen, device=dev) < 0.22
        ch_rad = max(10, int(28 * scale_px))
        ox = torch.arange(-ch_rad, ch_rad + 1, device=dev, dtype=torch.float32)
        oy_g, ox_g = torch.meshgrid(ox, ox, indexing="ij")
        c_bark = torch.tensor([0.35, 0.25, 0.18], device=dev) ** 2.2
        c_peb  = torch.tensor([0.38, 0.36, 0.33], device=dev) ** 2.2
        c_chip_var = 0.72 + 0.56 * torch.rand((n_chips,), generator=gen, device=dev)

        chip_h = torch.full((R, R), -1e4, device=dev, dtype=torch.float32)
        chip_w = torch.zeros((R, R), device=dev, dtype=torch.float32)
        chip_c_buf = torch.zeros((3, R * R), device=dev, dtype=torch.float32)
        for b0 in range(0, n_chips, 96):
            b1 = min(n_chips, b0 + 96)
            ca = torch.cos(cang[b0:b1])[:, None, None]
            sa = torch.sin(cang[b0:b1])[:, None, None]
            u = ox_g[None] * ca + oy_g[None] * sa
            v = -ox_g[None] * sa + oy_g[None] * ca
            ang_loc = torch.atan2(v, u)
            jag = 1.0 + 0.18 * torch.sin(3.0 * ang_loc + b0) + 0.12 * torch.cos(5.0 * ang_loc - b0 * 0.7)
            r2 = (u / (crx[b0:b1, None, None] * jag)) ** 2 + (v / (cry[b0:b1, None, None] * jag)) ** 2
            prof = (1.0 - r2).clamp_min(0.0).pow(0.45)
            inside = r2 < 1.0
            h_s = torch.where(inside, 9.2 + 5.2 * prof, torch.full_like(prof, -1e4))
            base_c = torch.where(is_peb[b0:b1, None, None, None], c_peb, c_bark) * c_chip_var[b0:b1, None, None, None]
            px = (cx[b0:b1, None, None].long() + ox_g[None].long()).remainder(R)
            py = (cy[b0:b1, None, None].long() + oy_g[None].long()).remainder(R)
            fidx = (py * R + px).reshape(-1)
            chip_h.view(-1).scatter_reduce_(0, fidx, h_s.reshape(-1), reduce="amax", include_self=True)
            chip_w.view(-1).scatter_add_(0, fidx, prof.reshape(-1))
            for ch in range(3):
                chip_c_buf[ch].scatter_add_(0, fidx, (prof * base_c[:, :, :, ch]).reshape(-1))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        chip_c = chip_c_buf.view(3, R, R).permute(1, 2, 0)
        cmask = _smoothstep(0.08, 0.35, chip_w)
        h_mm = torch.where(cmask > 0.05, torch.maximum(h_mm, h_soil + chip_h), h_mm)
        c_tex = chip_c / chip_w.clamp_min(1e-5)[..., None] * (0.76 + 0.48 * _smoothstep(-1.5, 1.5, soil_fin)[..., None])
        alb = torch.lerp(alb, c_tex, cmask[..., None])

        alb = alb * (0.86 + 0.28 * _smoothstep(-1.5, 1.5, soil_fin)[..., None])
        normal_gl, ao_raw = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, normal_blur_px=0.28, normal_gain=1.18, hbao_strength=1.22, max_radius_mm=24.0,
        )
        ao = ao_raw.pow(0.92).clamp(0.18, 1.0)
        albedo_lin = (alb * (0.62 + 0.38 * ao[..., None])).clamp(0.016, 0.46)
        cur_lum = (0.2126 * albedo_lin[:, :, 0] + 0.7152 * albedo_lin[:, :, 1] + 0.0722 * albedo_lin[:, :, 2]).mean().clamp_min(1e-4)
        albedo_lin = (albedo_lin * (0.095 / cur_lum)).clamp(0.014, 0.46)
        roughness = (rough + 0.05 * (1.0 - ao) + 0.03 * soil_fin).clamp(0.76, 0.98)

    return _pack_and_audit("sierra_pine_duff", albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


# ==============================================================================
# 6. COHERENT MULTI-SCALE WET GRANODIORITE STREAMBED COBBLES & SAND (TOROIDAL!)
# ==============================================================================

def synth_sierra_wet_streambed(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 2020,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Coherent Wet Sierra Streambed: wet crystalline granite sand & silt + 850 imbricated polymineralic
    rounded/sub-angular river pebbles & cobbles (EVERY stone has real internal crystal grain — ZERO flat polygons!)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 760.0
    scale_px = float(R) / 1024.0

    with torch.no_grad():
        # Base bed: wet coarse decomposed granodiorite stream sand + flow silt ripples
        sand_mac = _multiscale_torus(R, [(3, 5, 0.52), (8, 14, 0.30), (20, 32, 0.18)], gen, dev)
        gap_s, min_s, ori_s = _periodic_voronoi_crystals(R, max(64, int(260 * scale_px)), 0.92, gen, dev)
        sand_fin = _multiscale_torus(R, [(150, 150, 0.50), (340, 340, 0.50)], gen, dev)
        # Fine sub-mm polymineralic granite salt-and-pepper speckle (NO giant camo leopard spots!)
        crystal_spec = (
            0.84 + 0.30 * _smoothstep(-1.4, 1.4, sand_fin)
            + 0.16 * (min_s - 0.5)
            - 0.22 * (min_s < 0.14).float()
        ).clamp(0.45, 1.32)

        h_mm = 3.2 * sand_mac + 1.1 * _smoothstep(0.0, 0.22, gap_s) + 0.55 * sand_fin
        c_sand_d = torch.tensor([0.24, 0.22, 0.19], device=dev) ** 2.2
        c_sand_l = torch.tensor([0.39, 0.36, 0.31], device=dev) ** 2.2
        alb = torch.lerp(c_sand_d, c_sand_l, (0.35 + 0.45 * min_s + 0.20 * _smoothstep(-1.0, 1.0, sand_mac)).clamp(0, 1)[..., None])
        rough = (0.48 + 0.12 * _smoothstep(-1.0, 1.0, sand_fin)).clamp(0.32, 0.68)

        # Deposit 3 dense imbricated dark-wet alpine river stone tiers (deep wet slate, charcoal basalt, ochre granite!)
        rock_pal = torch.tensor([
            [0.31, 0.30, 0.29],  # wet Sierra granodiorite
            [0.22, 0.22, 0.23],  # dark wet diorite/biotite granite
            [0.39, 0.37, 0.35],  # pale quartz-feldspar granite
            [0.16, 0.17, 0.18],  # dark wet basalt/slate river pebble
            [0.34, 0.28, 0.22],  # iron-stained muted ochre granite
            [0.24, 0.26, 0.22],  # dark olive-biofilm stream stone
        ], device=dev, dtype=torch.float32) ** 2.2

        tiers = [
            (720, (5.5, 13.0),  (4.0, 9.5),  3.0, 7.5,  15),   # dense fine river gravel
            (380, (12.5, 25.0), (9.0, 18.5), 5.5, 13.5, 28),   # medium pebbles
            (150, (23.0, 44.0), (16.0, 32.0), 9.0, 21.0, 48),  # imbricated river cobbles
        ]
        for n_raw, rx_rng, ry_rng, z0, zh, rad_base in tiers:
            n_st = max(24, int(n_raw * (scale_px * scale_px)))
            rad = max(6, int(rad_base * scale_px))
            ox = torch.arange(-rad, rad + 1, device=dev, dtype=torch.float32)
            oy_g, ox_g = torch.meshgrid(ox, ox, indexing="ij")

            sx = torch.rand((n_st,), generator=gen, device=dev) * float(R)
            sy = torch.rand((n_st,), generator=gen, device=dev) * float(R)
            ang = torch.rand((n_st,), generator=gen, device=dev) * (2.0 * math.pi)
            rx = (rx_rng[0] + (rx_rng[1] - rx_rng[0]) * torch.rand((n_st,), generator=gen, device=dev)) * scale_px
            ry = (ry_rng[0] + (ry_rng[1] - ry_rng[0]) * torch.rand((n_st,), generator=gen, device=dev)) * scale_px
            p_i = torch.randint(0, len(rock_pal), (n_st,), generator=gen, device=dev)
            b_v = 0.78 + 0.44 * torch.rand((n_st,), generator=gen, device=dev)
            ph3 = torch.rand((n_st,), generator=gen, device=dev) * 6.283
            ph5 = torch.rand((n_st,), generator=gen, device=dev) * 6.283
            flat_f = 0.35 + 0.25 * torch.rand((n_st,), generator=gen, device=dev)
            st_rgh = 0.19 + 0.18 * torch.rand((n_st,), generator=gen, device=dev)
            st_col = rock_pal[p_i] * b_v[:, None]

            h_lay = torch.full((R, R), -1e4, device=dev, dtype=torch.float32)
            w_lay = torch.zeros((R, R), device=dev, dtype=torch.float32)
            c_lay_buf = torch.zeros((3, R * R), device=dev, dtype=torch.float32)
            r_lay = torch.zeros((R, R), device=dev, dtype=torch.float32)

            for b0 in range(0, n_st, 64):
                b1 = min(n_st, b0 + 64)
                ca = torch.cos(ang[b0:b1])[:, None, None]
                sa = torch.sin(ang[b0:b1])[:, None, None]
                u = ox_g[None] * ca + oy_g[None] * sa
                v = -ox_g[None] * sa + oy_g[None] * ca
                al = torch.atan2(v, u)
                # Sub-angular water-tumbled organic rock contour (asymmetric 2/3/5-lobe harmonics!)
                shape_mod = (
                    1.0
                    + 0.11 * torch.cos(2.0 * al + ph3[b0:b1, None, None])
                    + 0.08 * torch.sin(3.0 * al + ph3[b0:b1, None, None] * 1.4)
                    + 0.05 * torch.cos(5.0 * al + ph5[b0:b1, None, None])
                )
                r2 = (u / (rx[b0:b1, None, None] * shape_mod)) ** 2 + (v / (ry[b0:b1, None, None] * shape_mod)) ** 2
                inside = r2 < 1.0
                # Smoothly beveled flat-topped water-worn river stone dome profile!
                dome = (1.0 - r2).clamp_min(0.0).pow(flat_f[b0:b1, None, None])
                # Slight internal bevel facet + micro-variation
                h_s = torch.where(inside, z0 + zh * dome, torch.full_like(dome, -1e4))
                w_s = dome.pow(1.4) * torch.exp(h_s.clamp(-10.0, 30.0) * 0.18)

                px = (sx[b0:b1, None, None].long() + ox_g[None].long()).remainder(R)
                py = (sy[b0:b1, None, None].long() + oy_g[None].long()).remainder(R)
                fidx = (py * R + px).reshape(-1)
                h_lay.view(-1).scatter_reduce_(0, fidx, h_s.reshape(-1), reduce="amax", include_self=True)
                w_lay.view(-1).scatter_add_(0, fidx, w_s.reshape(-1))
                r_lay.view(-1).scatter_add_(0, fidx, (w_s * st_rgh[b0:b1, None, None]).reshape(-1))
                for ch in range(3):
                    c_lay_buf[ch].scatter_add_(0, fidx, (w_s * st_col[b0:b1, None, None, ch]).reshape(-1))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            c_lay = c_lay_buf.view(3, R, R).permute(1, 2, 0)

            cov = (w_lay > 0.02) & (h_lay > h_mm - 0.5)
            blend = (_smoothstep(0.02, 0.25, w_lay) * _smoothstep(-1.2, 1.4, h_lay - h_mm)).clamp(0.0, 1.0)
            # Modulate EVERY stone with real polymineralic crystal speckles + fine granite relief!
            stone_alb = (c_lay / w_lay.clamp_min(1e-5)[..., None]) * crystal_spec[..., None]
            stone_rgh = (r_lay / w_lay.clamp_min(1e-5)).clamp(0.16, 0.44)
            h_mm = torch.where(cov, torch.maximum(h_mm, h_lay + 0.65 * sand_fin), h_mm)
            alb = torch.lerp(alb, stone_alb, blend[..., None])
            rough = torch.lerp(rough, stone_rgh, blend)

        normal_gl, ao_raw = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, normal_blur_px=0.28, normal_gain=1.20, hbao_strength=1.22, max_radius_mm=34.0,
        )
        ao = ao_raw.pow(0.88).clamp(0.18, 1.0)
        albedo_lin = (alb * (0.58 + 0.42 * ao[..., None])).clamp(0.014, 0.34)
        cur_lum = (0.2126 * albedo_lin[:, :, 0] + 0.7152 * albedo_lin[:, :, 1] + 0.0722 * albedo_lin[:, :, 2]).mean().clamp_min(1e-4)
        albedo_lin = (albedo_lin * (0.076 / cur_lum)).clamp(0.014, 0.34)
        roughness = (rough * 0.72 + 0.14 * (1.0 - ao)).clamp(0.12, 0.48)

    return _pack_and_audit("sierra_wet_streambed", albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


# ==============================================================================
# 7. COHERENT DECOMPOSED SIERRA GRANITE SCREE / GRUS (DRY MATTE TOROIDAL!)
# ==============================================================================

def synth_sierra_granite_scree(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 2121,
    device: str | torch.device | None = None,
) -> SynthesizedMaterialPack:
    """Coherent Dry Decomposed Sierra Granodiorite Grus: coarse angular feldspar/quartz chips & dusty mountain grit."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    tile_mm = 720.0

    with torch.no_grad():
        mac = _multiscale_torus(R, [(3, 3, 0.48), (9, 9, 0.34), (24, 24, 0.18)], gen, dev)
        wx = 0.008 * _multiscale_torus(R, [(18, 18, 0.55), (48, 48, 0.45)], gen, dev)
        wy = 0.008 * _multiscale_torus(R, [(18, 18, 0.55), (48, 48, 0.45)], gen, dev)
        gap1, id1, ori1 = _periodic_voronoi_crystals(R, 88, 0.92, gen, dev, (wx, wy))
        gap2, id2, ori2 = _periodic_voronoi_crystals(R, 210, 0.92, gen, dev, (wx * 0.5, wy * 0.5))
        fin = _multiscale_torus(R, [(160, 160, 0.50), (360, 360, 0.50)], gen, dev)

        chip1 = _smoothstep(0.0, 0.16, gap1) * (id1 > 0.66).float()
        chip2 = _smoothstep(0.0, 0.18, gap2) * (id2 > 0.40).float()
        h_mm = 6.0 * mac + 5.2 * chip1 * (0.5 + 0.5 * ori1) + 2.4 * chip2 + 1.05 * fin
        normal_gl, ao_raw = _height_to_normal_hbao(
            h_mm, tile_mm_x=tile_mm, normal_blur_px=0.28, normal_gain=1.08, hbao_strength=0.88, max_radius_mm=24.0,
        )
        ao = ao_raw.pow(0.82).clamp(0.22, 1.0)
        c_dust  = torch.tensor([0.39, 0.36, 0.31], device=dev) ** 2.2
        c_feld  = torch.tensor([0.50, 0.47, 0.44], device=dev) ** 2.2
        c_qtz   = torch.tensor([0.57, 0.56, 0.52], device=dev) ** 2.2
        c_dark  = torch.tensor([0.25, 0.24, 0.22], device=dev) ** 2.2
        col = torch.lerp(c_dust, c_feld, (0.35 + 0.40 * chip2 + 0.15 * _smoothstep(-1.0, 1.0, mac)).clamp(0, 1)[..., None])
        col = torch.lerp(col, torch.where((ori1 > 0.55)[..., None], c_qtz, c_dark), (chip1 * 0.58)[..., None])
        albedo_lin = (col * (0.82 + 0.36 * _smoothstep(-1.5, 1.5, fin)[..., None]) * (0.64 + 0.36 * ao[..., None])).clamp(0.030, 0.46)
        roughness = (0.89 - 0.12 * chip1 * (ori1 > 0.65).float() + 0.05 * (1.0 - ao)).clamp(0.70, 0.97)

    return _pack_and_audit("sierra_granite_scree", albedo_lin, normal_gl, ao, roughness, h_mm, out_dir)


def render_material_contact_sheet(packs: list[SynthesizedMaterialPack], out_path: Path, cell: int = 384) -> Path:
    """Render a MatSynth/cybr-mats-style 5-channel diagnostic contact sheet (Albedo | Normal | AO | Rough | Height16)."""
    cols = 5
    rows = len(packs)
    pad, hdr, top_h = 8, 24, 38
    W = cols * cell + (cols + 1) * pad
    H = top_h + rows * (cell + hdr + pad) + pad
    sheet = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 18)
        f_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except Exception:
        f_title = f_hdr = ImageFont.load_default()
    draw.text((pad, 9), "Simulature v2 — Coherent GPU Toroidal Material Synth Audit (Albedo | Normal | HBAO | Roughness | Height16)", fill=(238, 242, 248), font=f_title)

    for r_i, pk in enumerate(packs):
        alb = Image.open(io.BytesIO(pk.albedo_png)).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        nrm = Image.open(io.BytesIO(pk.normal_png)).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        orm = np.asarray(Image.open(io.BytesIO(pk.orm_png)).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS))
        ao_i = Image.fromarray(orm[:, :, 0], mode="L").convert("RGB")
        rgh_i = Image.fromarray(orm[:, :, 1], mode="L").convert("RGB")
        h16 = np.asarray(Image.open(io.BytesIO(pk.height16_png)).resize((cell, cell), Image.Resampling.BILINEAR), dtype=np.float32) / 65535.0
        h_i = Image.fromarray(np.clip(h16 * 255.0, 0, 255).astype(np.uint8), mode="L").convert("RGB")

        a = pk.audit
        labels = [
            f"{pk.name} | Albedo (lin={a['albedo_lin_mean']:.3f})",
            f"Normal (err={a['normal_unit_err']:.4f})",
            f"HBAO (mean={a['ao_mean']:.2f})",
            f"Rough (mean={a['roughness_mean']:.2f}, sd={a['roughness_std']:.2f})",
            f"Height16 ({a['height_span_mm']:.1f}mm, seam_r={a['toroidal_seam_ratio']:.2f})",
        ]
        for c_i, (im, lbl) in enumerate(zip([alb, nrm, ao_i, rgh_i, h_i], labels)):
            x = pad + c_i * (cell + pad)
            y = top_h + pad + r_i * (cell + hdr + pad)
            draw.rectangle([x, y, x + cell, y + hdr], fill=(26, 30, 36))
            draw.text((x + 6, y + 4), lbl, fill=(215, 226, 238), font=f_hdr)
            sheet.paste(im, (x, y + hdr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def synthesize_sierra_material_suite(
    out_dir: Path,
    *,
    hero_res: int = 2048,
    ground_res: int = 1024,
    seed: int = 101,
    reuse: bool = False,
    contact_sheet_path: Path | None = None,
) -> dict[str, SynthesizedMaterialPack]:
    """Synthesize or load the full coherent pure-code GPU Sierra forest PBR material suite."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("ponderosa_rhytidome", lambda: synth_ponderosa_rhytidome(out_dir, res=hero_res, seed=seed + 303)),
        ("sierra_pine_duff", lambda: synth_sierra_pine_duff(out_dir, res=hero_res, seed=seed + 1808)),
        ("sierra_wet_streambed", lambda: synth_sierra_wet_streambed(out_dir, res=ground_res, seed=seed + 1909)),
        ("sierra_granite_scree", lambda: synth_sierra_granite_scree(out_dir, res=ground_res, seed=seed + 2020)),
        ("sierra_granodiorite_forest", lambda: synth_sierra_granodiorite(out_dir, res=hero_res, seed=seed + 1000, wet_stream=False)),
        ("sierra_wet_granite", lambda: synth_sierra_granodiorite(out_dir, res=hero_res, seed=seed + 1009, wet_stream=True)),
        ("sierra_bryophyte_moss", lambda: synth_bryophyte_moss(out_dir, res=ground_res, seed=seed + 1606)),
        ("forest_humus_cavity", lambda: synth_forest_humus_cavity(out_dir, res=ground_res, seed=seed + 1707)),
    ]
    packs: dict[str, SynthesizedMaterialPack] = {}
    for name, fn in specs:
        p_alb = out_dir / f"{name}_albedo.png"
        p_nrm = out_dir / f"{name}_normal.png"
        p_orm = out_dir / f"{name}_orm.png"
        p_h16 = out_dir / f"{name}_height16.png"
        p_aud = out_dir / f"{name}_audit.json"
        if reuse and p_alb.exists() and p_nrm.exists() and p_orm.exists() and p_h16.exists() and p_aud.exists():
            packs[name] = SynthesizedMaterialPack(
                name=name,
                albedo_png=p_alb.read_bytes(),
                normal_png=p_nrm.read_bytes(),
                orm_png=p_orm.read_bytes(),
                height16_png=p_h16.read_bytes(),
                audit=json.loads(p_aud.read_text(encoding="utf-8")),
                paths={"albedo": str(p_alb), "normal": str(p_nrm), "orm": str(p_orm), "height16": str(p_h16)},
            )
        else:
            t0 = time.perf_counter()
            pk = fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            print(f"  [MatSynth] {name:28s} {pk.audit['res']}px in {time.perf_counter() - t0:.2f}s | seam_r={pk.audit['toroidal_seam_ratio']:.2f} | alb={pk.audit['albedo_lin_mean']:.3f}", flush=True)
            packs[name] = pk

    if contact_sheet_path is not None:
        render_material_contact_sheet(list(packs.values()), contact_sheet_path)
    return packs


def pack_to_pbr_spec(
    pack: SynthesizedMaterialPack,
    mat_name: str,
    *,
    normal_scale: float = 1.15,
    ao_strength: float = 0.92,
    pom_depth: float = 0.022,
    pom_shadow: bool = True,
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    roughness_factor: float = 1.0,
    extra: dict[str, Any] | None = None,
) -> PBRMaterialSpec:
    """Convert a coherent SynthesizedMaterialPack into a cybrvybe-engine PBRMaterialSpec."""
    surf: dict[str, Any] = {
        "pomDepth": pom_depth,
        "pomMidlevel": 0.50,
        "pomShadow": pom_shadow,
        "thinTranslucency": 0.0,  # explicit opaque guard!
    }
    if extra:
        surf.update(extra)
    return PBRMaterialSpec(
        name=mat_name,
        base_color_png=pack.albedo_png,
        normal_png=pack.normal_png,
        orm_png=pack.orm_png,
        height16_png=pack.height16_png,
        base_color_factor=base_color_factor,
        roughness_factor=roughness_factor,
        metallic_factor=0.0,
        normal_scale=normal_scale,
        ao_strength=ao_strength,
        cybr_surface=surf,
    )


if __name__ == "__main__":
    suite_dir = Path("out/gate1_matsynth_suite")
    sheet = Path(r"C:\Users\alexf\.gemini\antigravity\brain\2ac5233a-cba9-48ac-bdb7-acef2b174e5e\gate1_matsynth_contact_sheet.png")
    synthesize_sierra_material_suite(suite_dir, hero_res=2048, ground_res=1024, seed=101, reuse=False, contact_sheet_path=sheet)
    print(f"Contact sheet written: {sheet}")
