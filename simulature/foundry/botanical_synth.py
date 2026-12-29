"""Pure-Code GPU Photoreal Botanical Atlas Synthesizer (Zero Flat Clip-Art, Zero Inverted Normals!).

Synthesizes 2048x2048 alpha-masked botanical texture atlases directly on PyTorch CUDA from
physical botanical morphology equations:
  1. `sword_fern_atlas` — Left: Living *Polystichum munitum* Western Sword Fern frond (curved scaly
     rachis, 54 alternating auricled serrated pinnae, pinnate lateral venation, V-folded 3D normals,
     earthy mottled olive-forest chlorophyll + browned/nibbled imperfect tips). Right: Aging curled
     golden-russet & weathered brown dead lower fern frond for natural forest rosette skirts!
  2. `sierra_sedge_atlas` — Left & Right: 150+ organically curving, drooping V-keeled creekbank sedge
     & woodland bunchgrass blades emerging from tangled fibrous brown thatch with parallel leaf ribs,
     dried straw tips, and woven golden dead blades (matte fibrous roughness >= 0.74!).
  3. `creek_dogwood_atlas` — Left & Right: Gnarled reddish-brown woody branching twigs with lenticels
     and 65 sculpted ovate-acuminate broadleaf *Cornus sericea* leaves per spray featuring deeply
     embossed arcuate dogwood venation, wavy margins, subtle russet blush, insect nibbles & self-AO.
  4. `ponderosa_bough_atlas` — Left & Right: Asymmetric scaly woody pine twigs + 260 curving 3-needle
     fascicle sprays emerging from papery tan basal sheaths with sunlit olive tips & ~14% tangled
     russet dead needles + depth-sorted self-AO.

Every atlas enforces strict automated botanical channel proofs:
  - Straight-alpha edge dilation (zero dark mipmap halo fringes on Ada OMMs)
  - Strictly upward-facing (+Z) unit tangent-space OpenGL normals (`nz_mean > 0.72`, `nz_min > 0.10`)
  - Physically calibrated USGS leaf/needle linear reflectance (`0.055..0.105`)
  - Labeled 5-column QA contact sheet (`Albedo | Alpha | Normal | AO | Roughness`)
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
from scipy.ndimage import distance_transform_edt


def _get_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _smoothstep(e0: float | torch.Tensor, e1: float | torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if isinstance(e0, torch.Tensor) or isinstance(e1, torch.Tensor):
        d = e1 - e0
        d = torch.where(d.abs() < 1e-6, torch.where(d >= 0.0, torch.full_like(d, 1e-6), torch.full_like(d, -1e-6)), d)
        t = ((x - e0) / d).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    d = float(e1) - float(e0)
    if abs(d) < 1e-6:
        d = 1e-6 if d >= 0.0 else -1e-6
    t = ((x - float(e0)) / d).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.15:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    c = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (c / sigma) ** 2)
    k = k / k.sum()
    t = x[None, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[0, 0]


def _fbm_2d(res: int, bands: list[tuple[int, float]], gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    """Fast GPU multi-octave Gaussian Fourier noise field on [0,1)^2."""
    fy = torch.fft.fftfreq(res, device=dev) * float(res)
    fx = torch.fft.rfftfreq(res, device=dev) * float(res)
    r2_base = fy[:, None] ** 2 + fx[None, :] ** 2
    acc = torch.zeros((res, res), device=dev, dtype=torch.float32)
    w_sum = 0.0
    for f, w in bands:
        raw = torch.randn((res, res), generator=gen, device=dev, dtype=torch.float32)
        spec = torch.fft.rfft2(raw)
        r2 = r2_base / max(float(f * f), 1.0)
        filt = torch.exp(-0.5 * r2) * (1.0 - torch.exp(-2.5 * r2))
        filt[0, 0] = 0.0
        fld = torch.fft.irfft2(spec * filt, s=(res, res))
        fld = (fld - fld.mean()) / fld.std().clamp_min(1e-5)
        acc = acc + float(w) * fld
        w_sum += float(w * w)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return acc / max(math.sqrt(w_sum), 1e-5)


def _dilate_rgb(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    valid = alpha > 16
    if not np.any(valid) or np.all(valid):
        return rgb
    _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
    out = rgb.copy()
    out[~valid] = rgb[iy[~valid], ix[~valid]]
    return out


def _height_normal_and_ao(
    h_mm: torch.Tensor,
    alpha: torch.Tensor,
    tile_mm: float,
    *,
    normal_gain: float = 1.0,
    ao_radius_px: float = 14.0,
    ao_strength: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Guaranteed upward-facing (+Z > 0.15) OpenGL tangent normal + soft depth-based self-AO for botanical atlases."""
    R = h_mm.shape[0]
    dx = tile_mm / float(R)
    # Mask background height smoothly to median leaf height so silhouette borders don't create false cliff spikes
    fg = alpha > 0.35
    h_bg = h_mm[fg].mean() if fg.any() else torch.tensor(0.0, device=h_mm.device)
    h_clean = torch.where(fg, h_mm, h_bg)
    h_sm = _blur2d(h_clean, 0.65)
    h_p = F.pad(h_sm[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    gx = (h_p[1:-1, 2:] - h_p[1:-1, :-2]) / (2.0 * dx) * normal_gain
    gy = (h_p[2:, 1:-1] - h_p[:-2, 1:-1]) / (2.0 * dx) * normal_gain
    # Clamp slope so normals NEVER invert or become extreme grazing artifacts
    gx = gx.clamp(-2.2, 2.2)
    gy = gy.clamp(-2.2, 2.2)
    nx = -gx
    ny = gy
    nz = torch.ones_like(nx)
    inv_l = torch.rsqrt(nx * nx + ny * ny + nz * nz)
    nrm_gl = torch.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], dim=-1)

    # Local self-occlusion: lower overlapping leaves/needles shadowed by upper ones!
    h_env = _blur2d(torch.where(fg, h_mm, h_mm.min()), ao_radius_px * (float(R) / 2048.0))
    cov_env = _blur2d(alpha, ao_radius_px * 0.75 * (float(R) / 2048.0))
    depth_occ = (h_env - h_mm).clamp_min(0.0) / max(float((h_mm[fg].max() - h_mm[fg].min()).clamp_min(1.0)) if fg.any() else 5.0, 1.0)
    ao = (1.0 - ao_strength * depth_occ.clamp(0.0, 1.0) * (0.45 + 0.55 * cov_env)).clamp(0.32, 1.0)
    return nrm_gl, ao


@dataclass
class BotanicalAtlasPack:
    name: str
    albedo_rgba_png: bytes
    normal_png: bytes
    orm_png: bytes
    audit: dict[str, Any]
    paths: dict[str, str]


def _pack_botanical_atlas(
    name: str,
    albedo_lin: torch.Tensor,
    alpha: torch.Tensor,
    normal_gl: torch.Tensor,
    ao: torch.Tensor,
    roughness: torch.Tensor,
    target_lin_lum: float | None = None,
    out_dir: Path | None = None,
) -> BotanicalAtlasPack:
    """Edge-dilate, calibrate physical linear reflectance, encode RGBA+Normal+ORM PNGs & prove zero inverted normals."""
    alb_np = albedo_lin.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    alp_f = alpha.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    nrm_f = normal_gl.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    ao_f = ao.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    rgh_f = roughness.clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)

    fg = alp_f > 0.45
    if target_lin_lum is not None and np.any(fg):
        lum = 0.2126 * alb_np[:, :, 0] + 0.7152 * alb_np[:, :, 1] + 0.0722 * alb_np[:, :, 2]
        cur = float(lum[fg].mean())
        gain = float(np.clip(target_lin_lum / max(cur, 1e-4), 0.35, 3.5))
        alb_np = np.clip(alb_np * gain, 0.0, 0.65)

    alp_u8 = np.clip(alp_f * 255.0, 0, 255).round().astype(np.uint8)
    alb_srgb = np.clip(np.power(np.maximum(alb_np, 1e-6), 1.0 / 2.2) * 255.0, 0, 255).round().astype(np.uint8)
    nrm_u8 = np.clip(nrm_f * 255.0, 0, 255).round().astype(np.uint8)
    orm_u8 = np.stack([
        np.clip(ao_f * 255.0, 0, 255).round().astype(np.uint8),
        np.clip(rgh_f * 255.0, 0, 255).round().astype(np.uint8),
        np.zeros_like(alp_u8),
    ], axis=2)

    # Straight-alpha edge dilation eliminates black mipmap borders completely!
    alb_dil = _dilate_rgb(alb_srgb, alp_u8)
    nrm_dil = _dilate_rgb(nrm_u8, alp_u8)
    orm_dil = _dilate_rgb(orm_u8, alp_u8)
    alb_rgba = np.concatenate([alb_dil, alp_u8[:, :, None]], axis=2)

    # Strict Botanical Channel Proof (zero inverted normals!)
    n_vec = (nrm_dil.astype(np.float32) / 255.0) * 2.0 - 1.0
    n_len = np.linalg.norm(n_vec, axis=-1)
    fg_n = n_vec[fg] if np.any(fg) else n_vec.reshape(-1, 3)
    fg_lum = (0.2126 * alb_np[:, :, 0] + 0.7152 * alb_np[:, :, 1] + 0.0722 * alb_np[:, :, 2])[fg] if np.any(fg) else np.array([0.0])

    audit = {
        "res": int(alp_u8.shape[0]),
        "finite": bool(np.isfinite(alb_np).all() and np.isfinite(n_vec).all()),
        "alpha_coverage": round(float(fg.mean()), 4),
        "albedo_lin_mean": round(float(fg_lum.mean()), 4),
        "roughness_mean": round(float(rgh_f[fg].mean()) if np.any(fg) else 0.5, 4),
        "ao_mean": round(float(ao_f[fg].mean()) if np.any(fg) else 1.0, 4),
        "normal_nz_mean": round(float(fg_n[:, 2].mean()), 4),
        "normal_nz_min": round(float(fg_n[:, 2].min()), 4),
        "normal_unit_err": round(float(np.max(np.abs(n_len - 1.0))), 5),
    }

    alb_b = _png_bytes(Image.fromarray(alb_rgba, mode="RGBA"))
    nrm_b = _png_bytes(Image.fromarray(nrm_dil, mode="RGB"))
    orm_b = _png_bytes(Image.fromarray(orm_dil, mode="RGB"))

    paths: dict[str, str] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for tag, blob in [("albedo_rgba", alb_b), ("normal", nrm_b), ("orm", orm_b)]:
            p = out_dir / f"{name}_{tag}.png"
            p.write_bytes(blob)
            paths[tag] = str(p)
        (out_dir / f"{name}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    return BotanicalAtlasPack(name=name, albedo_rgba_png=alb_b, normal_png=nrm_b, orm_png=orm_b, audit=audit, paths=paths)


# ==============================================================================
# 1. WESTERN SWORD FERN ATLAS (LEFT: LUSH LIVING FROND | RIGHT: DEAD BROWN FROND)
# ==============================================================================

def synth_sword_fern_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 301,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Photoreal *Polystichum munitum* Western Sword Fern Atlas:
       Left half  (u in 0.0..0.5): Living dark olive-emerald frond with basal thumb-lobe auricles, serrated teeth,
                                   pinnate venation, scaly brown rachis, V-folded 3D normals & natural browned tips.
       Right half (u in 0.5..1.0): Weathered curled golden-russet/umber dead lower frond for authentic rosette skirts!
    """
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),  # y=0 top (tip), y=1 bottom (stem base)
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        mottle = _fbm_2d(R, [(14, 0.45), (38, 0.35), (96, 0.20)], gen, dev)
        micro  = _fbm_2d(R, [(120, 0.55), (280, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.52, device=dev, dtype=torch.float32)

        def _render_frond(u_center: float, is_dead: bool, f_seed: int) -> None:
            nonlocal alb, h_mm, alpha, rough
            rng = np.random.default_rng(f_seed)
            # Frond coordinates: t_stem = 0 at base (y=0.97), 1 at tip (y=0.04)
            t_stem = (0.97 - yy) / 0.93
            # Organic subtle lateral S-sway of central rachis
            sway = (0.014 if is_dead else 0.008) * torch.sin(t_stem * 4.2 + (1.2 if is_dead else 0.3))
            cx_stem = u_center + sway
            dx_stem = xx - cx_stem

            # 1. Central woody scaly rachis (stem) with chaffy brown ramenta scales near base!
            stem_w = (0.0068 * (1.0 - 0.78 * t_stem.clamp(0.0, 1.0)) + 0.0010).clamp(0.0009, 0.009)
            stem_in = (t_stem >= -0.01) & (t_stem <= 0.99) & (dx_stem.abs() <= stem_w * 1.45)
            stem_prof = (1.0 - (dx_stem / stem_w).clamp(-1.0, 1.0) ** 2).clamp_min(0.0).sqrt()
            stem_cov = _smoothstep(1.08, 0.72, (dx_stem.abs() / stem_w)) * _smoothstep(-0.01, 0.01, t_stem) * _smoothstep(1.0, 0.97, t_stem)
            c_st_base = torch.tensor([0.28, 0.20, 0.12] if not is_dead else [0.24, 0.16, 0.10], device=dev) ** 2.2
            c_st_tip  = torch.tensor([0.33, 0.38, 0.18] if not is_dead else [0.34, 0.24, 0.14], device=dev) ** 2.2
            stem_col = torch.lerp(c_st_base, c_st_tip, _smoothstep(0.10, 0.75, t_stem)[..., None])
            # Papery russet ramenta chaff scales clinging along lower rachis
            chaff = _smoothstep(0.55, 1.35, micro + 0.4 * mottle) * (1.0 - t_stem.clamp(0, 1))
            c_chaff = torch.tensor([0.46, 0.30, 0.17], device=dev) ** 2.2
            stem_col = torch.lerp(stem_col, c_chaff, (chaff * 0.65)[..., None])

            h_stem = 2.6 * stem_prof * (1.0 - 0.55 * t_stem.clamp(0, 1)) + 0.45 * chaff
            use_st = stem_cov > 0.05
            alpha = torch.maximum(alpha, stem_cov)
            h_mm = torch.where(use_st, torch.maximum(h_mm, h_stem), h_mm)
            alb = torch.where(use_st[..., None], torch.lerp(alb, stem_col, stem_cov[..., None]), alb)
            rough = torch.where(use_st, torch.full_like(rough, 0.74 if not is_dead else 0.86), rough)

            # 2. 54 Alternating Sculpted Sword-Shaped Pinnae with Auricle Thumb-Lobe, Serrations & Pinnate Veins!
            n_pairs = 27
            # Photographic desaturated cool Sierra/PNW dark hunter-olive fern palette (ZERO neon/chartreuse green!)
            if not is_dead:
                # Glossy waxy *Polystichum munitum* dark hunter-emerald lamina with crisp high-contrast pale midvein!
                c_mid_dark = torch.tensor([0.115, 0.188, 0.095], device=dev) ** 2.2
                c_lamina   = torch.tensor([0.175, 0.268, 0.128], device=dev) ** 2.2
                c_young    = torch.tensor([0.228, 0.318, 0.148], device=dev) ** 2.2
                c_vein     = torch.tensor([0.275, 0.348, 0.172], device=dev) ** 2.2
                c_brown    = torch.tensor([0.315, 0.222, 0.142], device=dev) ** 2.2
            else:
                c_mid_dark = torch.tensor([0.215, 0.155, 0.105], device=dev) ** 2.2
                c_lamina   = torch.tensor([0.320, 0.228, 0.145], device=dev) ** 2.2
                c_young    = torch.tensor([0.375, 0.290, 0.195], device=dev) ** 2.2
                c_vein     = torch.tensor([0.265, 0.195, 0.128], device=dev) ** 2.2
                c_brown    = torch.tensor([0.185, 0.135, 0.098], device=dev) ** 2.2

            for p_i in range(n_pairs):
                for side in (-1.0, 1.0):
                    # Natural slight alternation between left and right pinnae
                    tf = 0.095 + (p_i + (0.45 if side > 0 else 0.0)) / float(n_pairs) * 0.875
                    if tf > 0.985:
                        continue
                    # Realistic occasional missing/broken pinna on dead frond (and rare natural break on live)
                    if is_dead and rng.random() < 0.08:
                        continue
                    if (not is_dead) and p_i < 3 and rng.random() < 0.05:
                        continue

                    # Lanceolate sword-fern silhouette envelope: crisp separated slender sword pinnae with airy gaps!
                    env = math.sin(math.pi * (tf ** 0.78)) ** 0.80 * (1.0 - 0.12 * tf)
                    plen = (0.202 * env + 0.014) * float(rng.uniform(0.92, 1.07))
                    if is_dead:
                        plen *= float(rng.uniform(0.80, 0.97))
                    pwid = plen * (0.098 + 0.028 * (1.0 - tf)) * float(rng.uniform(0.90, 1.08))
                    if is_dead:
                        pwid *= 0.82

                    # Base attachment on curved rachis
                    y0 = 0.97 - 0.93 * tf
                    x0 = u_center + (0.014 if is_dead else 0.008) * math.sin(tf * 4.2 + (1.2 if is_dead else 0.3))
                    # Pinna sweeps gently upward toward frond tip (more swept near apex)
                    ang_up = 0.16 + 0.42 * (tf ** 1.35) + float(rng.uniform(-0.07, 0.07))
                    if is_dead:
                        ang_up += float(rng.uniform(-0.22, 0.18))
                    ca, sa = math.cos(ang_up), math.sin(ang_up)
                    # Local pinna bbox slice (fast! only touches pixels inside this pinna!)
                    ux_dir, uy_dir = side * ca, -sa
                    vx_dir, vy_dir = side * sa, ca  # +v points toward frond base; -v points toward frond tip!

                    pad_x = plen + pwid * 2.2
                    pad_y = plen * abs(sa) + pwid * 3.0 + 0.022
                    ix0 = max(0, int((min(x0, x0 + ux_dir * plen) - pad_x * 0.35) * R))
                    ix1 = min(R, int((max(x0, x0 + ux_dir * plen) + pad_x * 0.35) * R) + 1)
                    iy0 = max(0, int((min(y0, y0 + uy_dir * plen) - pad_y) * R))
                    iy1 = min(R, int((max(y0, y0 + uy_dir * plen) + pad_y) * R) + 1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue

                    dx_l = xx[iy0:iy1, ix0:ix1] - x0
                    dy_l = yy[iy0:iy1, ix0:ix1] - y0
                    u = dx_l * ux_dir + dy_l * uy_dir
                    v = dx_l * vx_dir + dy_l * vy_dir

                    s = (u / max(plen, 1e-4)).clamp(-0.1, 1.15)
                    # Graceful sword-curve arching gently toward frond tip (-v)
                    curve_amt = float(rng.uniform(0.05, 0.14)) * plen * (1.4 if is_dead else 1.0)
                    v_c = v + curve_amt * (s.clamp(0.0, 1.0) ** 1.8)
                    # Acroscopic basal thumb-lobe (signature *Polystichum munitum* sword-hilt auricle pointing toward tip!)
                    auricle = 0.58 * torch.exp(-((s - 0.11) / 0.085) ** 2) * (v_c < 0.0).float()
                    # Tapered sword blade width + fine marginal serration teeth (~18-28 tiny teeth along edge!)
                    n_teeth = max(8.0, 26.0 * env)
                    teeth = 0.11 * (0.5 + 0.5 * torch.sin(s * n_teeth * 2.0 * math.pi)) * _smoothstep(0.06, 0.22, s) * _smoothstep(0.98, 0.80, s)
                    base_w = pwid * (0.58 + 0.42 * _smoothstep(0.0, 0.12, s)) * (1.0 - s.clamp(0.0, 1.0) ** 1.35).clamp_min(0.0) ** 0.72
                    w_up = base_w * (1.0 + auricle + teeth)
                    w_dn = base_w * (0.86 + teeth)
                    w_edge = torch.where(v_c < 0.0, w_up, w_dn).clamp_min(1e-5)

                    # Subtle edge-only insect nibble on ~14% of pinnae (strictly centered outside edge!)
                    if rng.random() < (0.22 if is_dead else 0.12):
                        ns_c = float(rng.uniform(0.35, 0.78))
                        ns_v = float(rng.choice([-1.0, 1.0])) * pwid * 1.15
                        n_r = float(rng.uniform(0.04, 0.07)) * plen
                        nibble = ((u - ns_c * plen) ** 2 + (v_c - ns_v) ** 2) < (n_r * n_r)
                    else:
                        nibble = None

                    norm_v = v_c.abs() / w_edge
                    mask_s = _smoothstep(0.0, 0.025, s) * _smoothstep(1.005, 0.975, s)
                    pin_cov = _smoothstep(1.01, 0.95, norm_v) * mask_s
                    if nibble is not None:
                        pin_cov = torch.where(nibble, torch.zeros_like(pin_cov), pin_cov)
                    if not (pin_cov > 0.05).any():
                        continue

                    # 3D botanical micro-relief: V-folded central midvein (costa) + crisp 45-deg lateral veins!
                    costa = torch.exp(-((v_c / (pwid * 0.11 + 1e-5)) ** 2)) * (1.0 - 0.62 * s.clamp(0, 1))
                    vein_phase = (s * n_teeth - (v_c.abs() / max(pwid, 1e-4)) * 0.65) * 2.0 * math.pi
                    lat_vein = torch.pow((0.5 + 0.5 * torch.cos(vein_phase)).clamp(0, 1), 6.0) * _smoothstep(0.05, 0.25, norm_v) * _smoothstep(0.96, 0.70, norm_v)
                    v_fold = 0.75 * norm_v.clamp(0.0, 1.0) * (1.0 - 0.55 * norm_v.clamp(0.0, 1.0))
                    curl_z = (0.85 * torch.sin(s * 6.0 + p_i) if is_dead else 0.22 * torch.sin(s * 3.14))
                    h_p = 1.65 + 1.25 * v_fold + 0.68 * costa + 0.36 * lat_vein + curl_z + 0.18 * micro[iy0:iy1, ix0:ix1]

                    # Organic chlorophyll mottling + crisp pale midrib/lateral venation + subtle browned tips!
                    mot_l = mottle[iy0:iy1, ix0:ix1]
                    mic_l = micro[iy0:iy1, ix0:ix1]
                    p_var = float(rng.uniform(0.85, 1.15))
                    l_col = torch.lerp(c_mid_dark, c_lamina, (0.32 + 0.48 * norm_v.clamp(0, 1) + 0.22 * _smoothstep(-1.2, 1.2, mot_l)).clamp(0, 1)[..., None])
                    l_col = torch.lerp(l_col, c_young, (_smoothstep(0.55, 0.96, torch.full_like(s, tf)) * 0.58)[..., None])
                    l_col = torch.lerp(l_col, c_vein, (0.62 * costa + 0.38 * lat_vein).clamp(0, 0.72)[..., None])
                    # Browned / desiccated tip & edge stress on ~26% of living pinnae (and heavily across dead fronds!)
                    has_tip_brown = is_dead or (rng.random() < 0.26)
                    if has_tip_brown:
                        b_start = float(rng.uniform(0.25, 0.65)) if is_dead else float(rng.uniform(0.70, 0.88))
                        brown_m = (_smoothstep(b_start, 0.98, s + 0.08 * mot_l) + 0.35 * _smoothstep(0.82, 1.0, norm_v) * (1.0 if is_dead else 0.35)).clamp(0, 1)
                        l_col = torch.lerp(l_col, c_brown, (brown_m * (0.80 if is_dead else 0.72))[..., None])
                    else:
                        brown_m = torch.zeros_like(s)
                    l_col = l_col * (p_var * (0.88 + 0.24 * _smoothstep(-1.5, 1.5, mic_l)))[..., None]

                    # Glossy waxy leathery Western Sword Fern cuticle (~0.24-0.36 -> catches crisp sky speculars even in shade!)
                    if not is_dead:
                        r_p = (0.25 + 0.12 * costa + 0.08 * lat_vein + 0.42 * brown_m + 0.05 * mic_l).clamp(0.20, 0.85)
                    else:
                        r_p = (0.82 + 0.08 * brown_m + 0.05 * mic_l).clamp(0.72, 0.96)

                    # Z-test with stem & neighbor overlap
                    sl_a = alpha[iy0:iy1, ix0:ix1]
                    sl_h = h_mm[iy0:iy1, ix0:ix1]
                    sl_c = alb[iy0:iy1, ix0:ix1]
                    sl_r = rough[iy0:iy1, ix0:ix1]
                    upd = (pin_cov > 0.05) & ((sl_a < 0.5) | (h_p >= sl_h - 0.15))
                    alpha[iy0:iy1, ix0:ix1] = torch.maximum(sl_a, pin_cov)
                    h_mm[iy0:iy1, ix0:ix1] = torch.where(upd, h_p, sl_h)
                    alb[iy0:iy1, ix0:ix1] = torch.where(upd[..., None], torch.lerp(sl_c, l_col, pin_cov[..., None]), sl_c)
                    rough[iy0:iy1, ix0:ix1] = torch.where(upd, r_p, sl_r)

        _render_frond(0.25, is_dead=False, f_seed=seed + 11)
        _render_frond(0.75, is_dead=True,  f_seed=seed + 29)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        nrm_gl, ao = _height_normal_and_ao(h_mm, alpha, tile_mm=650.0, normal_gain=1.15, ao_radius_px=12.0, ao_strength=0.52)
        alb = alb * (0.76 + 0.24 * ao[..., None])

    return _pack_botanical_atlas("sword_fern_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.072, out_dir=out_dir)


# ==============================================================================
# 2. SIERRA CREEKBANK SEDGE & WOODLAND BUNCHGRASS ATLAS (CURVED DROOPING BLADES!)
# ==============================================================================

def synth_sierra_sedge_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 302,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Organic Curved Drooping Sierra Sedge & Woodland Bunchgrass Atlas (2 distinct tussock sprays).
       Curved arching V-keeled grass blades, fibrous brown basal thatch, parallel leaf ribs, dried straw tips
       & woven golden dead blades — matte roughness >= 0.72 so direct sun never glares white!"""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),  # y=0 top, y=1 bottom (root base)
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        mottle = _fbm_2d(R, [(24, 0.55), (72, 0.45)], gen, dev)
        rib_n  = _fbm_2d(R, [(180, 0.55), (400, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.80, device=dev, dtype=torch.float32)

        c_sheath = torch.tensor([0.21, 0.16, 0.12], device=dev) ** 2.2
        c_green1 = torch.tensor([0.20, 0.24, 0.15], device=dev) ** 2.2
        c_green2 = torch.tensor([0.24, 0.27, 0.16], device=dev) ** 2.2
        c_straw  = torch.tensor([0.39, 0.34, 0.23], device=dev) ** 2.2
        c_drytip = torch.tensor([0.36, 0.29, 0.19], device=dev) ** 2.2

        def _render_clump(u_center: float, n_blades: int, c_seed: int, airy: bool) -> None:
            nonlocal alb, h_mm, alpha, rough
            rng = np.random.default_rng(c_seed)
            # Sort back-to-front by z_depth so front blades naturally overlap & shadow back blades!
            depths = np.linspace(0.5, 5.5, n_blades)
            for b_i in range(n_blades):
                z_d = float(depths[b_i])
                is_dry = rng.random() < (0.44 if airy else 0.36)
                x0 = u_center + float(rng.uniform(-0.075, 0.075))
                y0 = 0.995
                # Blades arch organically outward & droop gracefully under gravity (cubic Bezier trajectory!)
                spread = (x0 - u_center) * float(rng.uniform(2.1, 3.3)) + float(rng.uniform(-0.085, 0.085))
                h_blade = float(rng.uniform(0.38, 0.86 if airy else 0.78))
                droop = float(rng.uniform(0.08, 0.28)) * (1.2 if abs(spread) > 0.07 else 0.6)
                w0 = float(rng.uniform(0.0042, 0.0085)) * (0.78 if airy else 1.0)
                # Control points P0=(x0,y0), P1=(x0+0.35*spread, y0-0.65*h), P2=(x0+spread, y0-h+droop)
                p1x = x0 + spread * 0.38
                p1y = y0 - h_blade * 0.74
                p2x = x0 + spread * 1.12
                p2y = y0 - h_blade + droop

                bx0 = max(0, int((min(x0, p1x, p2x) - w0 * 3.0) * R))
                bx1 = min(R, int((max(x0, p1x, p2x) + w0 * 3.0) * R) + 1)
                by0 = max(0, int((min(y0, p1y, p2y) - 0.02) * R))
                by1 = min(R, int((max(y0, p1y, p2y) + 0.01) * R) + 1)
                if bx1 <= bx0 or by1 <= by0:
                    continue

                gx = xx[by0:by1, bx0:bx1]
                gy = yy[by0:by1, bx0:bx1]
                # Parameterize t monotonically via projected vertical/chord progress, refined by 2 Newton steps!
                dx_c, dy_c = p2x - x0, p2y - y0
                c2 = dx_c * dx_c + dy_c * dy_c + 1e-6
                t = (((gx - x0) * dx_c + (gy - y0) * dy_c) / c2).clamp(0.0, 1.0)
                for _ in range(2):
                    om = 1.0 - t
                    cx = om * om * x0 + 2.0 * om * t * p1x + t * t * p2x
                    cy = om * om * y0 + 2.0 * om * t * p1y + t * t * p2y
                    tx = 2.0 * om * (p1x - x0) + 2.0 * t * (p2x - p1x)
                    ty = 2.0 * om * (p1y - y0) + 2.0 * t * (p2y - p1y)
                    dt = ((gx - cx) * tx + (gy - cy) * ty) / (tx * tx + ty * ty + 1e-6)
                    t = (t + dt).clamp(0.0, 1.0)

                om = 1.0 - t
                cx = om * om * x0 + 2.0 * om * t * p1x + t * t * p2x
                cy = om * om * y0 + 2.0 * om * t * p1y + t * t * p2y
                tx = 2.0 * om * (p1x - x0) + 2.0 * t * (p2x - p1x)
                ty = 2.0 * om * (p1y - y0) + 2.0 * t * (p2y - p1y)
                tl = torch.sqrt(tx * tx + ty * ty + 1e-8)
                # Signed lateral distance across blade cross-section
                s_lat = ((gx - cx) * (-ty) + (gy - cy) * tx) / tl
                w_loc = (w0 * (1.0 - 0.92 * (t ** 1.25))).clamp_min(0.0005)
                nv = (s_lat.abs() / w_loc)
                cov = _smoothstep(1.08, 0.72, nv) * _smoothstep(1.0, 0.96, t)
                if not (cov > 0.05).any():
                    continue

                # V-keeled sedge cross-section + fine parallel longitudinal veins!
                keel = (1.0 - nv.clamp(0.0, 1.0)) * 0.85
                ribs = 0.22 * torch.cos(nv * 10.0)
                h_b = z_d + 1.25 * keel + ribs

                # Rich biological gradient: damp brown sheath base -> muted olive blade -> golden-tan dry tip!
                var_b = float(rng.uniform(0.80, 1.20))
                if is_dry:
                    bcol = torch.lerp(c_sheath, c_straw, _smoothstep(0.05, 0.55, t)[..., None])
                else:
                    g_base = c_green1 if (b_i % 2 == 0) else c_green2
                    bcol = torch.lerp(c_sheath, g_base, _smoothstep(0.04, 0.24, t)[..., None])
                    tip_dry = float(rng.uniform(0.55, 0.95))
                    bcol = torch.lerp(bcol, c_drytip, (_smoothstep(tip_dry, 1.0, t) * 0.85)[..., None])
                bcol = bcol * (var_b * (0.86 + 0.28 * _smoothstep(-1.5, 1.5, mottle[by0:by1, bx0:bx1])))[..., None]
                bcol = bcol * (0.90 + 0.18 * keel[..., None])

                r_b = torch.full_like(t, 0.86 if is_dry else 0.76) + 0.05 * rib_n[by0:by1, bx0:bx1]
                r_b = r_b.clamp(0.72, 0.95)

                sl_a = alpha[by0:by1, bx0:bx1]
                sl_h = h_mm[by0:by1, bx0:bx1]
                sl_c = alb[by0:by1, bx0:bx1]
                sl_r = rough[by0:by1, bx0:bx1]
                upd = cov > 0.06
                alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
                h_mm[by0:by1, bx0:bx1] = torch.where(upd, h_b, sl_h)
                alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, bcol, cov[..., None]), sl_c)
                rough[by0:by1, bx0:bx1] = torch.where(upd, r_b, sl_r)

        _render_clump(0.25, n_blades=84, c_seed=seed + 13, airy=False)
        _render_clump(0.75, n_blades=76, c_seed=seed + 47, airy=True)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        nrm_gl, ao = _height_normal_and_ao(h_mm, alpha, tile_mm=480.0, normal_gain=1.10, ao_radius_px=16.0, ao_strength=0.62)
        # Base-of-tussock self-occlusion darkening (dense grass crowns are naturally dark inside!)
        base_ao = 0.58 + 0.42 * _smoothstep(1.0, 0.62, yy)
        ao = (ao * base_ao).clamp(0.28, 1.0)
        alb = alb * (0.74 + 0.26 * ao[..., None])

    return _pack_botanical_atlas("sierra_sedge_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.082, out_dir=out_dir)


# ==============================================================================
# 3. SIERRA CREEK DOGWOOD BROADLEAF SHRUB ATLAS (ARCUATE VEINS + WOODY TWIGS!)
# ==============================================================================

def synth_creek_dogwood_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 303,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Photoreal *Cornus sericea* Sierra Creek Dogwood Broadleaf Spray Atlas (2 distinct woody branching sprays).
       Eliminates 5-vertex flat diamond polygons with gnarled reddish-brown lenticel twigs, sculpted ovate-acuminate
       leaves, deeply embossed arcuate curving dogwood veins, natural russet blush, insect nibbles & self-AO."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        mottle = _fbm_2d(R, [(16, 0.48), (44, 0.34), (110, 0.18)], gen, dev)
        micro  = _fbm_2d(R, [(140, 0.55), (320, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.54, device=dev, dtype=torch.float32)

        c_twig1 = torch.tensor([0.25, 0.15, 0.12], device=dev) ** 2.2  # weathered dark creekside dogwood bark!
        c_twig2 = torch.tensor([0.20, 0.16, 0.13], device=dev) ** 2.2
        c_leaf_d = torch.tensor([0.165, 0.215, 0.132], device=dev) ** 2.2
        c_leaf_m = torch.tensor([0.212, 0.268, 0.155], device=dev) ** 2.2
        c_leaf_y = torch.tensor([0.260, 0.305, 0.175], device=dev) ** 2.2
        c_vein   = torch.tensor([0.275, 0.310, 0.188], device=dev) ** 2.2
        c_blush  = torch.tensor([0.335, 0.182, 0.122], device=dev) ** 2.2  # autumn/sun creekside dogwood anthocyanin!
        c_spot   = torch.tensor([0.245, 0.185, 0.122], device=dev) ** 2.2

        def _draw_twig_seg(p0: tuple[float, float], p1: tuple[float, float], r0: float, r1: float, z0: float) -> None:
            nonlocal alb, h_mm, alpha, rough
            x0, y0 = p0
            x1, y1 = p1
            pad = max(r0, r1) * 2.5 + 0.004
            bx0 = max(0, int((min(x0, x1) - pad) * R))
            bx1 = min(R, int((max(x0, x1) + pad) * R) + 1)
            by0 = max(0, int((min(y0, y1) - pad) * R))
            by1 = min(R, int((max(y0, y1) + pad) * R) + 1)
            if bx1 <= bx0 or by1 <= by0:
                return
            gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy + 1e-8
            t = (((gx - x0) * dx + (gy - y0) * dy) / l2).clamp(0.0, 1.0)
            dist = torch.sqrt((gx - (x0 + t * dx)) ** 2 + (gy - (y0 + t * dy)) ** 2 + 1e-10)
            r_loc = r0 * (1.0 - t) + r1 * t
            cov = _smoothstep(1.10, 0.72, dist / r_loc.clamp_min(1e-5))
            if not (cov > 0.05).any():
                return
            prof = (1.0 - (dist / r_loc.clamp_min(1e-5)).clamp(0, 1) ** 2).sqrt()
            h_t = z0 + 2.2 * prof
            # Woody bark with pale lenticel dots
            lent = _smoothstep(1.35, 1.85, micro[by0:by1, bx0:bx1])
            tcol = torch.lerp(c_twig1, c_twig2, (0.35 + 0.45 * _smoothstep(-1.0, 1.0, mottle[by0:by1, bx0:bx1]))[..., None])
            tcol = tcol * (0.72 + 0.36 * prof[..., None]) + 0.06 * lent[..., None]
            sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
            upd = (cov > 0.08) & ((sl_a < 0.5) | (h_t >= sl_h - 0.1))
            alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
            h_mm[by0:by1, bx0:bx1] = torch.where(upd, h_t, sl_h)
            alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, tcol, cov[..., None]), sl_c)
            rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, 0.78), sl_r)

        def _draw_dogwood_leaf(ox: float, oy: float, ang: float, llen: float, lwid: float, z_d: float, rng: np.random.Generator) -> None:
            nonlocal alb, h_mm, alpha, rough
            # Short petiole stem connecting twig to leaf blade
            ca, sa = math.cos(ang), math.sin(ang)
            pet_l = llen * 0.16
            _draw_twig_seg((ox, oy), (ox + ca * pet_l, oy + sa * pet_l), 0.0022, 0.0014, z_d - 0.25)
            bx_0, by_0 = ox + ca * pet_l * 0.85, oy + sa * pet_l * 0.85
            pad = max(llen, lwid) * 1.15
            ix0 = max(0, int((min(bx_0, bx_0 + ca * llen) - pad * 0.65) * R))
            ix1 = min(R, int((max(bx_0, bx_0 + ca * llen) + pad * 0.65) * R) + 1)
            iy0 = max(0, int((min(by_0, by_0 + sa * llen) - pad * 0.65) * R))
            iy1 = min(R, int((max(by_0, by_0 + sa * llen) + pad * 0.65) * R) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                return
            dx = xx[iy0:iy1, ix0:ix1] - bx_0
            dy = yy[iy0:iy1, ix0:ix1] - by_0
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            s = (u / max(llen, 1e-4)).clamp(-0.08, 1.08)
            # Subtle organic lateral leaf asymmetry & curved acuminate pointed tip!
            asym = float(rng.uniform(-0.08, 0.08))
            v_c = v + asym * llen * (s.clamp(0, 1) ** 1.6)
            # Crisp ovate-elliptic acuminate Dogwood silhouette (pointed drip-tip, tapered base, crisp margin!)
            w_env = lwid * (torch.sin(math.pi * s.clamp(0.0, 1.0).pow(0.84)).clamp_min(0.0) ** 0.90) * (1.0 - 0.18 * s.clamp(0, 1))
            wave = 1.0 + 0.032 * torch.sin(s * 20.0 + ox * 30.0) + 0.018 * torch.cos(s * 38.0)
            nv = v_c.abs() / (w_env * wave).clamp_min(1e-5)
            cov = _smoothstep(1.01, 0.94, nv) * _smoothstep(0.0, 0.02, s) * _smoothstep(1.01, 0.97, s)

            # Subtle edge-only insect nibble strictly centered outside the margin (NEVER punches interior holes!)
            if rng.random() < 0.16:
                ns = float(rng.uniform(0.38, 0.72))
                nv_p = float(rng.choice([-1.0, 1.0])) * lwid * 1.12
                nr = float(rng.uniform(0.06, 0.10)) * llen
                cov = torch.where(((u - ns * llen) ** 2 + (v_c - nv_p) ** 2) < nr * nr, torch.zeros_like(cov), cov)
            if not (cov > 0.05).any():
                return

            # SIGNATURE CORNUS (DOGWOOD) ARCUATE VENATION:
            midrib = torch.exp(-((v_c / (lwid * 0.060 + 1e-5)) ** 2)) * (1.0 - 0.68 * s.clamp(0, 1))
            arc_coord = (s - 0.45 * (nv.clamp(0, 1) ** 1.50)) * 6.4
            sec_v = torch.pow((0.5 + 0.5 * torch.cos(arc_coord * 2.0 * math.pi)).clamp(0, 1), 8.5) * _smoothstep(0.08, 0.28, nv) * _smoothstep(0.95, 0.72, nv) * _smoothstep(0.08, 0.20, s)
            retic = 0.18 * _smoothstep(0.3, 1.2, micro[iy0:iy1, ix0:ix1])
            pillow = 0.72 * torch.sin(math.pi * nv.clamp(0, 1)) - 0.35 * torch.pow(torch.cos(arc_coord * 2.0 * math.pi).clamp(0, 1), 4.0) * 0.25
            dome = 0.90 * torch.sin(math.pi * s.clamp(0, 1))
            h_l = z_d + 1.35 * dome + 0.70 * pillow + 0.55 * midrib + 0.38 * sec_v + 0.16 * retic

            mot_l = mottle[iy0:iy1, ix0:ix1]
            mic_l = micro[iy0:iy1, ix0:ix1]
            l_age = float(rng.uniform(0.0, 1.0))
            base_g = torch.lerp(c_leaf_d, c_leaf_m, torch.tensor(l_age, device=dev))
            if l_age > 0.75:
                base_g = torch.lerp(base_g, c_leaf_y, torch.tensor((l_age - 0.75) * 2.2, device=dev))
            lcol = base_g * (0.86 + 0.28 * _smoothstep(-1.3, 1.3, mot_l))[..., None]
            lcol = torch.lerp(lcol, c_vein, (0.64 * midrib + 0.42 * sec_v).clamp(0, 0.78)[..., None])
            # Creekside dogwood natural reddish/russet margin blush on ~24% of leaves
            if rng.random() < 0.26:
                blush_m = (_smoothstep(0.55, 0.98, nv + 0.12 * mot_l) + 0.35 * _smoothstep(0.65, 1.0, s)).clamp(0, 1)
                lcol = torch.lerp(lcol, c_blush, (blush_m * float(rng.uniform(0.35, 0.75)))[..., None])
            # Subtle brown organic leaf spots/blemishes
            spot_m = _smoothstep(1.38, 1.85, mot_l + 0.55 * mic_l)
            lcol = torch.lerp(lcol, c_spot, (spot_m * 0.55)[..., None])
            lcol = lcol * float(rng.uniform(0.86, 1.14))

            r_l = (0.44 + 0.16 * midrib + 0.10 * sec_v + 0.18 * spot_m + 0.06 * mic_l).clamp(0.34, 0.78)
            sl_a, sl_h, sl_c, sl_r = alpha[iy0:iy1, ix0:ix1], h_mm[iy0:iy1, ix0:ix1], alb[iy0:iy1, ix0:ix1], rough[iy0:iy1, ix0:ix1]
            upd = (cov > 0.05) & ((sl_a < 0.5) | (h_l >= sl_h - 0.05))
            alpha[iy0:iy1, ix0:ix1] = torch.maximum(sl_a, cov)
            h_mm[iy0:iy1, ix0:ix1] = torch.where(upd, h_l, sl_h)
            alb[iy0:iy1, ix0:ix1] = torch.where(upd[..., None], torch.lerp(sl_c, lcol, cov[..., None]), sl_c)
            rough[iy0:iy1, ix0:ix1] = torch.where(upd, r_l, sl_r)

        def _render_spray(u_center: float, s_seed: int) -> None:
            rng = np.random.default_rng(s_seed)
            # Build organic crooked woody stem + 5 lateral sub-twigs, collecting leaf attachment nodes
            leaf_jobs: list[tuple[float, float, float, float, float, float]] = []
            # Main woody stem rising from bottom center (u_center, 0.98) -> (u_center+jitter, 0.14)
            n_seg = 7
            pts = [(u_center, 0.98)]
            cx, cy = u_center, 0.98
            for k in range(n_seg):
                cx += float(rng.uniform(-0.022, 0.022))
                cy -= float(rng.uniform(0.10, 0.135))
                pts.append((cx, max(0.10, cy)))
            for k in range(len(pts) - 1):
                r0 = 0.0085 * (1.0 - 0.65 * (k / len(pts)))
                r1 = 0.0085 * (1.0 - 0.65 * ((k + 1) / len(pts)))
                _draw_twig_seg(pts[k], pts[k + 1], r0, r1, z0=2.2)

            # 6 forked lateral woody shoots with opposite-paired dogwood leaves!
            for bi in range(6):
                p_idx = min(len(pts) - 2, 1 + bi)
                ox, oy = pts[p_idx]
                side = -1.0 if (bi % 2 == 0) else 1.0
                ang_b = (-math.pi * 0.5) + side * float(rng.uniform(0.45, 0.95))
                blen = float(rng.uniform(0.13, 0.21)) * (1.0 - 0.28 * (bi / 6.0))
                mid_x = ox + math.cos(ang_b) * blen * 0.52
                mid_y = oy + math.sin(ang_b) * blen * 0.52
                end_x = ox + math.cos(ang_b + side * 0.15) * blen
                end_y = oy + math.sin(ang_b + side * 0.15) * blen
                _draw_twig_seg((ox, oy), (mid_x, mid_y), 0.0048, 0.0034, z0=2.0)
                _draw_twig_seg((mid_x, mid_y), (end_x, end_y), 0.0034, 0.0020, z0=2.0)
                # Opposite-paired leaves along shoot + terminal cluster
                for tf, (lx, ly) in [(0.38, (0.5 * (ox + mid_x), 0.5 * (oy + mid_y))), (0.72, (mid_x, mid_y)), (0.98, (end_x, end_y))]:
                    for ls in (-1.0, 1.0):
                        lang = ang_b + ls * float(rng.uniform(0.42, 0.85))
                        ll = float(rng.uniform(0.072, 0.122)) * (1.0 - 0.22 * tf)
                        lw = ll * float(rng.uniform(0.35, 0.44))
                        leaf_jobs.append((lx, ly, lang, ll, lw, float(rng.uniform(1.2, 5.8))))
                # Terminal apical leaf
                ll = float(rng.uniform(0.068, 0.102))
                leaf_jobs.append((end_x, end_y, ang_b + float(rng.uniform(-0.22, 0.22)), ll, ll * 0.40, float(rng.uniform(2.5, 6.2))))

            # Extra leaves sprouting directly off upper main stem nodes
            for k in range(2, len(pts)):
                ox, oy = pts[k]
                for ls in (-1.0, 1.0):
                    lang = -math.pi * 0.5 + ls * float(rng.uniform(0.38, 1.05))
                    ll = float(rng.uniform(0.076, 0.120)) * (1.0 - 0.15 * (k / len(pts)))
                    leaf_jobs.append((ox, oy, lang, ll, ll * float(rng.uniform(0.36, 0.45)), float(rng.uniform(1.6, 6.4))))

            # Sort back-to-front by z_d so upper leaves cleanly occlude lower ones!
            leaf_jobs.sort(key=lambda j: j[5])
            for ox, oy, lang, ll, lw, zd in leaf_jobs:
                _draw_dogwood_leaf(ox, oy, lang, ll, lw, zd, rng)

        _render_spray(0.25, seed + 19)
        _render_spray(0.75, seed + 53)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        nrm_gl, ao = _height_normal_and_ao(h_mm, alpha, tile_mm=560.0, normal_gain=1.12, ao_radius_px=18.0, ao_strength=0.60)
        alb = alb * (0.76 + 0.24 * ao[..., None])

    return _pack_botanical_atlas("creek_dogwood_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.074, out_dir=out_dir)


# ==============================================================================
# 4. OLD-GROWTH SIERRA PONDEROSA PINE BOUGH ATLAS (ASYMMETRIC FASCICLE SPRAYS!)
# ==============================================================================

def synth_ponderosa_bough_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 304,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Photoreal *Pinus ponderosa* Needle-Spray Bough Atlas (2 asymmetric gnarled pine bough variants).
       Scaly bumpy brown-grey woody shoots + 260 curving 3-needle fascicle sprays from tan sheaths +
       sunlit olive young tips & ~14% tangled russet dead needles + depth-sorted self-AO."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        mottle = _fbm_2d(R, [(20, 0.50), (64, 0.50)], gen, dev)
        micro  = _fbm_2d(R, [(160, 0.55), (360, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.62, device=dev, dtype=torch.float32)

        c_wood1 = torch.tensor([0.24, 0.19, 0.15], device=dev) ** 2.2
        c_wood2 = torch.tensor([0.17, 0.14, 0.12], device=dev) ** 2.2
        c_sheath = torch.tensor([0.31, 0.25, 0.18], device=dev) ** 2.2
        # Rich deep glossy Yosemite conifer pine emerald-olive (ZERO pale dusty whitish-beige smear tips!)
        c_ndl_d = torch.tensor([0.095, 0.172, 0.092], device=dev) ** 2.2
        c_ndl_m = torch.tensor([0.148, 0.242, 0.122], device=dev) ** 2.2
        c_ndl_y = torch.tensor([0.208, 0.292, 0.142], device=dev) ** 2.2
        c_dead  = torch.tensor([0.335, 0.230, 0.138], device=dev) ** 2.2

        def _draw_scaly_twig(p0: tuple[float, float], p1: tuple[float, float], r0: float, r1: float, z0: float) -> None:
            nonlocal alb, h_mm, alpha, rough
            x0, y0 = p0; x1, y1 = p1
            pad = max(r0, r1) * 2.4 + 0.005
            bx0, bx1 = max(0, int((min(x0, x1) - pad) * R)), min(R, int((max(x0, x1) + pad) * R) + 1)
            by0, by1 = max(0, int((min(y0, y1) - pad) * R)), min(R, int((max(y0, y1) + pad) * R) + 1)
            if bx1 <= bx0 or by1 <= by0:
                return
            gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
            dx, dy = x1 - x0, y1 - y0
            t = (((gx - x0) * dx + (gy - y0) * dy) / (dx * dx + dy * dy + 1e-8)).clamp(0.0, 1.0)
            dist = torch.sqrt((gx - (x0 + t * dx)) ** 2 + (gy - (y0 + t * dy)) ** 2 + 1e-10)
            # Bumpy pine needle-scar bark scales (pulvini)
            bump = 1.0 + 0.14 * torch.sin(t * 26.0) + 0.08 * micro[by0:by1, bx0:bx1]
            r_loc = (r0 * (1.0 - t) + r1 * t) * bump
            cov = _smoothstep(1.10, 0.72, dist / r_loc.clamp_min(1e-5))
            if not (cov > 0.05).any():
                return
            prof = (1.0 - (dist / r_loc.clamp_min(1e-5)).clamp(0, 1) ** 2).sqrt()
            h_t = z0 + 2.8 * prof + 0.35 * micro[by0:by1, bx0:bx1]
            tcol = torch.lerp(c_wood2, c_wood1, (0.35 + 0.45 * _smoothstep(-1.0, 1.0, mottle[by0:by1, bx0:bx1]))[..., None]) * (0.70 + 0.38 * prof[..., None])
            sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
            upd = (cov > 0.08) & ((sl_a < 0.5) | (h_t >= sl_h - 0.1))
            alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
            h_mm[by0:by1, bx0:bx1] = torch.where(upd, h_t, sl_h)
            alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, tcol, cov[..., None]), sl_c)
            rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, 0.85), sl_r)

        def _render_bough(u_center: float, b_seed: int) -> None:
            nonlocal alb, h_mm, alpha, rough
            rng = np.random.default_rng(b_seed)
            # Gnarled asymmetric main twig + 3-4 uneven lateral branchlets (NEVER a symmetrical cartoon brush!)
            twigs: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
            # Main woody axis from bottom (u_center, 0.96) -> upper tip (~0.24)
            m_pts = [(u_center, 0.96)]
            cx, cy = u_center, 0.96
            for k in range(5):
                cx += float(rng.uniform(-0.025, 0.025))
                cy -= float(rng.uniform(0.11, 0.15))
                m_pts.append((cx, max(0.22, cy)))
            for k in range(len(m_pts) - 1):
                r0 = 0.014 * (1.0 - 0.48 * (k / len(m_pts)))
                r1 = 0.014 * (1.0 - 0.48 * ((k + 1) / len(m_pts)))
                twigs.append((m_pts[k], m_pts[k + 1], r0, r1))

            # 4 asymmetric forked sub-twigs with visible dark woody stems between needle clusters!
            for s_i, (p_idx, side) in enumerate([(1, -1.0), (2, 1.0), (3, -1.0), (3, 1.0)]):
                ox, oy = m_pts[p_idx]
                ang = -math.pi * 0.5 + side * float(rng.uniform(0.45, 0.95))
                blen = float(rng.uniform(0.11, 0.19))
                ex, ey = ox + math.cos(ang) * blen, oy + math.sin(ang) * blen
                twigs.append(((ox, oy), (ex, ey), 0.0085, 0.0046))

            # Collect ~620 slender, organically forward-sweeping Ponderosa pine needles in dense bottlebrush plumes (ZERO stiff starbursts!)
            needles: list[tuple[float, float, float, float, float, float, bool, float]] = []
            for ti, (p0, p1, r0, r1) in enumerate(twigs):
                t_min = 0.28 if ti == 0 else 0.05
                n_fasc = 36 if ti >= 5 else (18 if ti == 0 else 28)
                for fi in range(n_fasc):
                    tf = t_min + (1.0 - t_min) * (fi / max(1, n_fasc - 1)) + float(rng.uniform(-0.04, 0.04))
                    tf = float(np.clip(tf, 0.04, 0.99))
                    fx = p0[0] + (p1[0] - p0[0]) * tf
                    fy = p0[1] + (p1[1] - p0[1]) * tf
                    t_ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                    is_inner = (ti <= 2 and tf < 0.62)
                    # Real Ponderosa pine needles sweep gracefully forward-outward in layered asymmetric plumes!
                    side_f = -1.0 if (fi % 2 == 0) else 1.0
                    base_fan = t_ang + side_f * float(rng.uniform(0.18, 0.82))
                    if tf > 0.84:
                        base_fan = t_ang + float(rng.uniform(-0.62, 0.62))
                    zd_f = float(rng.uniform(0.5, 6.0))
                    dead_f = rng.random() < (0.28 if is_inner else 0.09)
                    for k3 in range(3):
                        n_ang = base_fan + (k3 - 1) * float(rng.uniform(0.06, 0.13)) + float(rng.uniform(-0.05, 0.05))
                        n_len = float(rng.uniform(0.088, 0.165)) * (0.88 if ti >= 5 else 1.0)
                        # Natural downward gravity droop curve
                        n_curv = float(rng.uniform(-0.028, 0.028))
                        needles.append((fx, fy, n_ang, n_len, n_curv, zd_f + k3 * 0.14, dead_f, tf))

            # Draw back needles -> woody twigs -> front needles (true 3D volumetric layering!)
            needles.sort(key=lambda x: x[5])
            mid_z = 3.0

            def _paint_needle_batch(batch_list) -> None:
                nonlocal alb, h_mm, alpha, rough
                for fx, fy, nang, nlen, ncurv, zd, is_dead, tf in batch_list:
                    ca, sa = math.cos(nang), math.sin(nang)
                    # Quadratic curved slender pine needle!
                    p1x = fx + ca * nlen * 0.52 - sa * ncurv
                    p1y = fy + sa * nlen * 0.52 + ca * ncurv
                    p2x = fx + ca * nlen - sa * ncurv * 1.45
                    p2y = fy + sa * nlen + ca * ncurv * 1.45
                    w_n = 0.00295  # bold, razor-crisp ~6px pine needles (ZERO wispy sub-pixel hair fuzz that smears under DLSS/OMM!)
                    bx0 = max(0, int((min(fx, p1x, p2x) - 0.010) * R))
                    bx1 = min(R, int((max(fx, p1x, p2x) + 0.010) * R) + 1)
                    by0 = max(0, int((min(fy, p1y, p2y) - 0.010) * R))
                    by1 = min(R, int((max(fy, p1y, p2y) + 0.010) * R) + 1)
                    if bx1 <= bx0 or by1 <= by0:
                        continue
                    gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
                    dx, dy = p2x - fx, p2y - fy
                    t = (((gx - fx) * dx + (gy - fy) * dy) / (dx * dx + dy * dy + 1e-8)).clamp(0.0, 1.0)
                    om = 1.0 - t
                    cx = om * om * fx + 2.0 * om * t * p1x + t * t * p2x
                    cy = om * om * fy + 2.0 * om * t * p1y + t * t * p2y
                    tx = 2.0 * om * (p1x - fx) + 2.0 * t * (p2x - p1x)
                    ty = 2.0 * om * (p1y - fy) + 2.0 * t * (p2y - p1y)
                    tl = torch.sqrt(tx * tx + ty * ty + 1e-8)
                    dist = ((gx - cx) * (-ty) + (gy - cy) * tx).abs() / tl
                    w_loc = w_n * (1.0 - 0.65 * (t ** 2.0))
                    cov = _smoothstep(1.04, 0.84, dist / w_loc.clamp_min(0.0006)) * _smoothstep(1.0, 0.95, t)
                    if not (cov > 0.06).any():
                        continue
                    prof = (1.0 - (dist / w_loc.clamp_min(0.0006)).clamp(0, 1) ** 2).sqrt()
                    h_n = zd + 1.65 * prof

                    if is_dead:
                        ncol = c_dead * (0.85 + 0.28 * t[..., None])
                        r_val = 0.78
                    else:
                        g_col = torch.lerp(c_ndl_d, c_ndl_m, (0.20 + 0.68 * t)[..., None])
                        g_col = torch.lerp(g_col, c_ndl_y, (_smoothstep(0.68, 1.0, t) * (0.28 + 0.30 * tf))[..., None])
                        ncol = torch.lerp(c_sheath, g_col, _smoothstep(0.05, 0.12, t)[..., None])
                        r_val = 0.28  # waxy glossy conifer needle cuticle -> crisp sunlit specular glints!
                    ncol = ncol * (0.82 + 0.28 * prof[..., None]) * float(rng.uniform(0.84, 1.16))
                    sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
                    upd = (cov > 0.08) & ((sl_a < 0.5) | (h_n >= sl_h - 0.05))
                    alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
                    h_mm[by0:by1, bx0:bx1] = torch.where(upd, h_n, sl_h)
                    alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, ncol, cov[..., None]), sl_c)
                    rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, r_val), sl_r)

            _paint_needle_batch([n for n in needles if n[5] < mid_z])
            for p0, p1, r0, r1 in twigs:
                _draw_scaly_twig(p0, p1, r0, r1, z0=mid_z)
            _paint_needle_batch([n for n in needles if n[5] >= mid_z])

        _render_bough(0.25, seed + 23)
        _render_bough(0.75, seed + 61)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        nrm_gl, ao = _height_normal_and_ao(h_mm, alpha, tile_mm=440.0, normal_gain=1.28, ao_radius_px=20.0, ao_strength=0.74)
        alb = alb * (0.66 + 0.34 * ao[..., None])

    return _pack_botanical_atlas("ponderosa_bough_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.064, out_dir=out_dir)


# ==============================================================================
# 5. 3D FUZZY BRYOPHYTE MOSS & WOOD-SORREL (OXALIS) MICRO-TUFT ATLAS (2K!)
# ==============================================================================

def synth_moss_oxalis_tuft_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 2048,
    seed: int = 305,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """2K Photoreal Plush Bryophyte Moss & Sierra Wood-Sorrel (*Oxalis*) Micro-Tuft Atlas:
       Left half  (u in 0.0..0.5): Dense backlit fuzzy *Polytrichum*/*Hypnum* bryophyte shoots & golden-amber
                                   sporophyte stalks rising into crisp silhouette (breaks smooth green foam edges!).
       Right half (u in 0.5..1.0): Plush mossy base topped with delicate 3-leaflet heart-shaped *Oxalis* forest clover!
    """
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)

    with torch.no_grad():
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, R, device=dev),
            torch.linspace(0.0, 1.0, R, device=dev),
            indexing="ij",
        )
        mottle = _fbm_2d(R, [(24, 0.50), (72, 0.50)], gen, dev)
        micro  = _fbm_2d(R, [(180, 0.55), (380, 0.45)], gen, dev)

        alb = torch.zeros((R, R, 3), device=dev, dtype=torch.float32)
        h_mm = torch.zeros((R, R), device=dev, dtype=torch.float32)
        alpha = torch.zeros((R, R), device=dev, dtype=torch.float32)
        rough = torch.full((R, R), 0.78, device=dev, dtype=torch.float32)

        c_base_d = torch.tensor([0.145, 0.155, 0.095], device=dev) ** 2.2
        c_moss_m = torch.tensor([0.205, 0.248, 0.132], device=dev) ** 2.2
        c_moss_t = torch.tensor([0.285, 0.315, 0.162], device=dev) ** 2.2  # muted earthy olive-umber gametophyte tips!
        c_spor   = torch.tensor([0.385, 0.275, 0.155], device=dev) ** 2.2
        c_ox_d   = torch.tensor([0.165, 0.228, 0.128], device=dev) ** 2.2
        c_ox_l   = torch.tensor([0.225, 0.288, 0.155], device=dev) ** 2.2
        c_ox_v   = torch.tensor([0.268, 0.318, 0.178], device=dev) ** 2.2

        def _render_moss_shoots(u_center: float, n_shoots: int, s_seed: int, max_h: float, with_spores: bool) -> None:
            nonlocal alb, h_mm, alpha, rough
            rng = np.random.default_rng(s_seed)
            depths = np.linspace(0.5, 5.2, n_shoots)
            # 1. Dense feathery *Hypnum*/*Polytrichum* velvet gametophyte shoots (ultra-fine spiny star-moss plumes!)
            for si in range(n_shoots):
                zd = float(depths[si])
                x0 = u_center + float(rng.uniform(-0.185, 0.185))
                y0 = 0.995
                edge_f = max(0.22, 1.0 - ((x0 - u_center) / 0.21) ** 2)
                sh_h = float(rng.uniform(0.14, max_h)) * edge_f
                lean = (x0 - u_center) * float(rng.uniform(0.45, 1.25)) + float(rng.uniform(-0.048, 0.048))
                # Fine slender mossy shoots (2.5x finer than grass!) with feathery serrated micro-leaflets!
                w_sh = float(rng.uniform(0.0028, 0.0056))
                p1x = x0 + lean * 0.42 + float(rng.uniform(-0.022, 0.022))
                p1y = y0 - sh_h * 0.58
                p2x = x0 + lean
                p2y = y0 - sh_h
                pad = w_sh * 3.8 + 0.008
                bx0 = max(0, int((min(x0, p1x, p2x) - pad) * R))
                bx1 = min(R, int((max(x0, p1x, p2x) + pad) * R) + 1)
                by0 = max(0, int((min(y0, p1y, p2y) - pad) * R))
                by1 = min(R, int((y0 + 0.01) * R) + 1)
                if bx1 <= bx0 or by1 <= by0:
                    continue
                gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
                dx_c, dy_c = p2x - x0, p2y - y0
                c2 = dx_c * dx_c + dy_c * dy_c + 1e-8
                t = (((gx - x0) * dx_c + (gy - y0) * dy_c) / c2).clamp(0.0, 1.0)
                om = 1.0 - t
                cx = om * om * x0 + 2.0 * om * t * p1x + t * t * p2x
                cy = om * om * y0 + 2.0 * om * t * p1y + t * t * p2y
                tx = 2.0 * om * (p1x - x0) + 2.0 * t * (p2x - p1x)
                ty = 2.0 * om * (p1y - y0) + 2.0 * t * (p2y - p1y)
                tl = torch.sqrt(tx * tx + ty * ty + 1e-8)
                s_lat = ((gx - cx) * (-ty) + (gy - cy) * tx).abs() / tl
                # Signature spiky feathery *Polytrichum*/*Hypnum* mini-leaves jutting out along the entire shoot!
                n_br = float(rng.uniform(34.0, 56.0))
                feath = 0.32 + 1.18 * torch.pow((0.5 + 0.5 * torch.sin(t * n_br + si * 2.1)).clamp(0, 1), 1.65)
                # Little star-rosette crown flare at the shoot tip!
                tip_star = 1.0 + 0.75 * torch.exp(-((t - 0.90) / 0.09) ** 2)
                w_loc = (w_sh * (0.45 + 0.55 * torch.sin(math.pi * t.clamp(0.04, 0.98))) * feath * tip_star).clamp_min(0.0008)
                nv = s_lat / w_loc
                cov = _smoothstep(1.06, 0.68, nv) * _smoothstep(1.0, 0.94, t)
                if not (cov > 0.06).any():
                    continue
                prof = (1.0 - nv.clamp(0, 1) ** 2).sqrt()
                h_s = zd + 1.15 * prof + 0.30 * micro[by0:by1, bx0:bx1]
                col = torch.lerp(c_base_d, c_moss_m, _smoothstep(0.05, 0.52, t)[..., None])
                col = torch.lerp(col, c_moss_t, (_smoothstep(0.55, 0.95, t) * 0.85)[..., None])
                col = col * (float(rng.uniform(0.78, 1.22)) * (0.82 + 0.28 * prof[..., None]))
                sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
                upd = (cov > 0.08) & ((sl_a < 0.5) | (h_s >= sl_h - 0.1))
                alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
                h_mm[by0:by1, bx0:bx1] = torch.where(upd, h_s, sl_h)
                alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, col, cov[..., None]), sl_c)
                rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(t, 0.88), sl_r)

            # 2. Delicate gracefully CURVED hair-thin amber moss sporophyte setae with nodding teardrop spore capsules!
            if with_spores:
                for sp_i in range(14):
                    x0 = u_center + float(rng.uniform(-0.145, 0.145))
                    y0 = 0.88
                    edge_f = max(0.35, 1.0 - ((x0 - u_center) / 0.19) ** 2)
                    h_sp = float(rng.uniform(0.18, 0.36)) * edge_f
                    bend_x = float(rng.uniform(-0.042, 0.042))
                    p1x = x0 + bend_x * 0.38
                    p2x, p2y = x0 + bend_x, y0 - h_sp
                    bx0, bx1 = max(0, int((min(x0, p1x, p2x) - 0.015) * R)), min(R, int((max(x0, p1x, p2x) + 0.015) * R) + 1)
                    by0, by1 = max(0, int((p2y - 0.018) * R)), min(R, int((y0 + 0.01) * R) + 1)
                    if bx1 <= bx0 or by1 <= by0:
                        continue
                    gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
                    # Monotonic Y parameterization so curved stem matches pixel Y EXACTLY!
                    t = ((y0 - gy) / max(h_sp, 1e-4)).clamp(0.0, 1.0)
                    om = 1.0 - t
                    cx = om * om * x0 + 2.0 * om * t * p1x + t * t * p2x
                    dist = (gx - cx).abs()
                    stalk_cov = _smoothstep(0.0022, 0.0010, dist) * _smoothstep(y0 + 0.002, y0 - 0.004, gy) * _smoothstep(p2y - 0.002, p2y + 0.004, gy)
                    # Tiny angled nodding spore capsule at curved tip!
                    ang_cap = math.atan2(0.010, bend_x + (0.015 if bend_x >= 0 else -0.015))
                    ca_c, sa_c = math.cos(ang_cap), math.sin(ang_cap)
                    ux_c = (gx - p2x) * ca_c + (gy - (p2y + 0.002)) * sa_c
                    vy_c = -(gx - p2x) * sa_c + (gy - (p2y + 0.002)) * ca_c
                    cap_d = torch.sqrt((ux_c / 0.0058) ** 2 + (vy_c / 0.0028) ** 2 + 1e-10)
                    cap_cov = _smoothstep(1.05, 0.72, cap_d)
                    cov = torch.maximum(stalk_cov, cap_cov)
                    if not (cov > 0.06).any():
                        continue
                    sl_a, sl_h, sl_c = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1]
                    alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, cov)
                    h_mm[by0:by1, bx0:bx1] = torch.where(cov > 0.1, torch.full_like(cov, 5.4), sl_h)
                    alb[by0:by1, bx0:bx1] = torch.where((cov > 0.1)[..., None], torch.lerp(sl_c, c_spor[None, None], cov[..., None]), sl_c)

        # Left half: thick plush feathery *Polytrichum*/*Hypnum* bryophyte pillow with delicate curved sporophytes!
        _render_moss_shoots(0.25, n_shoots=310, s_seed=seed + 11, max_h=0.44, with_spores=True)
        # Right half: lower velvety feather-moss cushion + 9 clearly separated 3-petal heart-shaped *Oxalis* wood-sorrel sprigs!
        _render_moss_shoots(0.75, n_shoots=215, s_seed=seed + 29, max_h=0.34, with_spores=False)
        rng_o = np.random.default_rng(seed + 71)
        for ox_i in range(9):
            x0 = 0.75 + float(rng_o.uniform(-0.145, 0.145))
            y0 = 0.96
            edge_f = max(0.45, 1.0 - ((x0 - 0.75) / 0.19) ** 2)
            h_st = float(rng_o.uniform(0.24, 0.48)) * edge_f
            bend = float(rng_o.uniform(-0.045, 0.045))
            p1x = x0 + bend * 0.35
            tx, ty = x0 + bend, y0 - h_st
            zd = 3.8 + ox_i * 0.28
            l_rad = float(rng_o.uniform(0.038, 0.056))
            # Realistic 3/4 horizontal clover-umbrella foreshortening (NEVER flat vertical lollipops!)
            squash_y = float(rng_o.uniform(0.60, 0.85))
            pad_o = l_rad * 1.35
            bx0, bx1 = max(0, int((min(x0, tx) - pad_o) * R)), min(R, int((max(x0, tx) + pad_o) * R) + 1)
            by0, by1 = max(0, int((ty - pad_o) * R)), min(R, int((y0 + 0.01) * R) + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            gx, gy = xx[by0:by1, bx0:bx1], yy[by0:by1, bx0:bx1]
            # Exact monotonic Y stem curve -> guaranteed continuous attached stem from moss base to clover center!
            t = ((y0 - gy) / max(h_st, 1e-4)).clamp(0.0, 1.0)
            om = 1.0 - t
            cx = om * om * x0 + 2.0 * om * t * p1x + t * t * tx
            dist = (gx - cx).abs()
            scov = _smoothstep(0.0028, 0.0014, dist) * _smoothstep(y0 + 0.002, y0 - 0.004, gy) * _smoothstep(ty - 0.002, ty + 0.004, gy)
            alpha[by0:by1, bx0:bx1] = torch.maximum(alpha[by0:by1, bx0:bx1], scov)
            alb[by0:by1, bx0:bx1] = torch.where((scov > 0.1)[..., None], c_ox_d[None, None], alb[by0:by1, bx0:bx1])
            h_mm[by0:by1, bx0:bx1] = torch.where(scov > 0.1, torch.full_like(scov, zd - 0.2), h_mm[by0:by1, bx0:bx1])

            # 3 plump CLEARLY SEPARATED heart-shaped *Oxalis* obcordate clover petals radiating from (tx, ty)!
            base_ang = float(rng_o.uniform(0.0, 2.0 * math.pi))
            for k3 in range(3):
                ang = base_ang + k3 * (2.0 * math.pi / 3.0) + float(rng_o.uniform(-0.08, 0.08))
                ca, sa = math.cos(ang), math.sin(ang)
                rx = gx - tx
                ry = (gy - ty) / squash_y
                u = rx * ca + ry * sa
                v = -rx * sa + ry * ca
                s = (u / l_rad).clamp(-0.05, 1.15)
                # Full plump heart-shaped clover lobes (widest near s=0.72, deep crisp V-cleft, clean gap between petals!)
                w_heart = l_rad * 0.56 * (s.clamp(0, 1) ** 0.85) * torch.sin(math.pi * s.clamp(0, 1).pow(0.72)).clamp_min(0) ** 0.42
                cleft = 1.0 - 0.30 * torch.exp(-((v / (l_rad * 0.17)) ** 2))
                nv = v.abs() / w_heart.clamp_min(1e-5)
                lcov = _smoothstep(1.02, 0.86, nv) * _smoothstep(0.02, 0.08, s) * _smoothstep(cleft, cleft - 0.06, s)
                if not (lcov > 0.06).any():
                    continue
                fold = torch.exp(-((v / (l_rad * 0.10)) ** 2))
                h_l = zd + 1.15 * (1.0 - 0.42 * fold) + 0.22 * micro[by0:by1, bx0:bx1]
                lcol = torch.lerp(c_ox_d, c_ox_l, (0.32 + 0.55 * s.clamp(0, 1))[..., None])
                lcol = torch.lerp(lcol, c_ox_v, (0.48 * fold)[..., None]) * float(rng_o.uniform(0.86, 1.14))
                sl_a, sl_h, sl_c, sl_r = alpha[by0:by1, bx0:bx1], h_mm[by0:by1, bx0:bx1], alb[by0:by1, bx0:bx1], rough[by0:by1, bx0:bx1]
                upd = (lcov > 0.08) & ((sl_a < 0.5) | (h_l >= sl_h - 0.1))
                alpha[by0:by1, bx0:bx1] = torch.maximum(sl_a, lcov)
                h_mm[by0:by1, bx0:bx1] = torch.where(upd, h_l, sl_h)
                alb[by0:by1, bx0:bx1] = torch.where(upd[..., None], torch.lerp(sl_c, lcol, lcov[..., None]), sl_c)
                rough[by0:by1, bx0:bx1] = torch.where(upd, torch.full_like(s, 0.48), sl_r)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        nrm_gl, ao = _height_normal_and_ao(h_mm, alpha, tile_mm=240.0, normal_gain=1.08, ao_radius_px=14.0, ao_strength=0.58)
        base_ao = 0.62 + 0.38 * _smoothstep(1.0, 0.68, yy)
        ao = (ao * base_ao).clamp(0.32, 1.0)
        alb = alb * (0.76 + 0.24 * ao[..., None])

    return _pack_botanical_atlas("moss_oxalis_tuft_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=0.068, out_dir=out_dir)


# ==============================================================================
# 6. AERATED SNOWMELT CREEK WHITEWATER RIFFLE & BOULDER-WAKE FOAM ATLAS (1K!)
# ==============================================================================

def synth_creek_riffle_foam_atlas(
    out_dir: Path | None = None,
    *,
    res: int = 1024,
    seed: int = 306,
    device: str | torch.device | None = None,
) -> BotanicalAtlasPack:
    """Strictly periodic 1K aerated snowmelt whitewater riffle froth & lacy downstream bubble streaks (RGBA BLEND decal)."""
    dev = _get_device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    R = int(res)
    with torch.no_grad():
        # Flow-stretched downstream foam wisps + fine bubbly cellular foam lace!
        fy = torch.fft.fftfreq(R, device=dev) * float(R)
        fx = torch.fft.rfftfreq(R, device=dev) * float(R)
        def _aniso_fbm(bands: list[tuple[int, int, float]]) -> torch.Tensor:
            acc = torch.zeros((R, R), device=dev)
            ws = 0.0
            for f_y, f_x, w in bands:
                spec = torch.fft.rfft2(torch.randn((R, R), generator=gen, device=dev))
                r2 = (fx[None, :] ** 2) / max(float(f_x * f_x), 1.0) + (fy[:, None] ** 2) / max(float(f_y * f_y), 1.0)
                filt = torch.exp(-0.5 * r2) * (1.0 - torch.exp(-2.5 * r2))
                filt[0, 0] = 0.0
                fld = torch.fft.irfft2(spec * filt, s=(R, R))
                fld = (fld - fld.mean()) / fld.std().clamp_min(1e-5)
                acc = acc + w * fld; ws += w * w
            return acc / math.sqrt(max(ws, 1e-5))

        streak = _aniso_fbm([(3, 12, 0.50), (7, 28, 0.32), (16, 60, 0.18)])
        bubbles = _aniso_fbm([(42, 42, 0.45), (105, 105, 0.35), (220, 220, 0.20)])
        lace = _smoothstep(-0.25, 0.95, streak * 0.65 + bubbles * 0.55)
        holes = _smoothstep(0.35, 1.35, _aniso_fbm([(28, 36, 0.55), (72, 86, 0.45)]))
        # Delicate aerated whitewater lace with dense creamy white bubble crests & gossamer translucent edges!
        alpha = (lace * (1.0 - 0.58 * holes) * 0.92).clamp(0.0, 0.96)
        c_foam = torch.tensor([0.84, 0.90, 0.93], device=dev) ** 2.2
        c_crest = torch.tensor([0.96, 0.98, 0.99], device=dev) ** 2.2
        alb = torch.lerp(c_foam, c_crest, _smoothstep(0.35, 0.85, alpha)[..., None])
        h_mm = 3.5 * alpha + 1.2 * bubbles * alpha
        nrm_gl, ao = _height_normal_and_ao(h_mm, (alpha > 0.08).float(), tile_mm=500.0, normal_gain=0.85, ao_radius_px=8.0, ao_strength=0.18)
        rough = (0.30 - 0.12 * alpha).clamp(0.14, 0.36)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return _pack_botanical_atlas("creek_riffle_foam_atlas", alb, alpha, nrm_gl, ao, rough, target_lin_lum=None, out_dir=out_dir)


def render_botanical_contact_sheet(packs: list[BotanicalAtlasPack], out_path: Path, cell: int = 384) -> Path:
    """Render a 5-column QA contact sheet (Albedo | Alpha | Normal | AO | Roughness) for all botanical atlases."""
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
    draw.text((pad, 9), "Simulature v2 — Pure-Code GPU Botanical Atlas Audit (Albedo on Neutral Slate | Alpha | Normal | AO | Roughness)", fill=(238, 242, 248), font=f_title)

    bg_slate = np.full((cell, cell, 3), 38, dtype=np.float32)
    for r_i, pk in enumerate(packs):
        rgba = np.asarray(Image.open(io.BytesIO(pk.albedo_rgba_png)).convert("RGBA").resize((cell, cell), Image.Resampling.LANCZOS), dtype=np.float32)
        a_f = rgba[:, :, 3:4] / 255.0
        alb_comp = Image.fromarray(np.clip(rgba[:, :, :3] * a_f + bg_slate * (1.0 - a_f), 0, 255).astype(np.uint8), mode="RGB")
        alp_i = Image.fromarray(rgba[:, :, 3].astype(np.uint8), mode="L").convert("RGB")
        nrm_raw = np.asarray(Image.open(io.BytesIO(pk.normal_png)).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), dtype=np.float32)
        nrm_comp = Image.fromarray(np.clip(nrm_raw * a_f + bg_slate * (1.0 - a_f), 0, 255).astype(np.uint8), mode="RGB")
        orm = np.asarray(Image.open(io.BytesIO(pk.orm_png)).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), dtype=np.float32)
        ao_i = Image.fromarray(np.clip(orm[:, :, 0] * a_f[:, :, 0] + 24.0 * (1.0 - a_f[:, :, 0]), 0, 255).astype(np.uint8), mode="L").convert("RGB")
        rgh_i = Image.fromarray(np.clip(orm[:, :, 1] * a_f[:, :, 0] + 24.0 * (1.0 - a_f[:, :, 0]), 0, 255).astype(np.uint8), mode="L").convert("RGB")

        a = pk.audit
        labels = [
            f"{pk.name} | lin={a['albedo_lin_mean']:.3f}",
            f"Alpha (cov={a['alpha_coverage']*100:.1f}%)",
            f"Normal (nz_min={a['normal_nz_min']:.2f}, mean={a['normal_nz_mean']:.2f})",
            f"Self-AO (mean={a['ao_mean']:.2f})",
            f"Roughness (mean={a['roughness_mean']:.2f})",
        ]
        for c_i, (im, lbl) in enumerate(zip([alb_comp, alp_i, nrm_comp, ao_i, rgh_i], labels)):
            x = pad + c_i * (cell + pad)
            y = top_h + pad + r_i * (cell + hdr + pad)
            draw.rectangle([x, y, x + cell, y + hdr], fill=(26, 30, 36))
            draw.text((x + 6, y + 4), lbl, fill=(215, 226, 238), font=f_hdr)
            sheet.paste(im, (x, y + hdr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def synthesize_sierra_botanical_suite(
    out_dir: Path,
    *,
    atlas_res: int = 2048,
    seed: int = 101,
    reuse: bool = False,
    contact_sheet_path: Path | None = None,
) -> dict[str, BotanicalAtlasPack]:
    """Synthesize or load all 4 GPU-synthesized 2K botanical atlases."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("sword_fern_atlas", lambda: synth_sword_fern_atlas(out_dir, res=atlas_res, seed=seed + 200)),
        ("sierra_sedge_atlas", lambda: synth_sierra_sedge_atlas(out_dir, res=atlas_res, seed=seed + 201)),
        ("creek_dogwood_atlas", lambda: synth_creek_dogwood_atlas(out_dir, res=atlas_res, seed=seed + 202)),
        ("ponderosa_bough_atlas", lambda: synth_ponderosa_bough_atlas(out_dir, res=atlas_res, seed=seed + 203)),
        ("moss_oxalis_tuft_atlas", lambda: synth_moss_oxalis_tuft_atlas(out_dir, res=atlas_res, seed=seed + 204)),
        ("creek_riffle_foam_atlas", lambda: synth_creek_riffle_foam_atlas(out_dir, res=min(1024, atlas_res), seed=seed + 205)),
    ]
    packs: dict[str, BotanicalAtlasPack] = {}
    for name, fn in specs:
        p_alb = out_dir / f"{name}_albedo_rgba.png"
        p_nrm = out_dir / f"{name}_normal.png"
        p_orm = out_dir / f"{name}_orm.png"
        p_aud = out_dir / f"{name}_audit.json"
        if reuse and p_alb.exists() and p_nrm.exists() and p_orm.exists() and p_aud.exists():
            packs[name] = BotanicalAtlasPack(
                name=name,
                albedo_rgba_png=p_alb.read_bytes(),
                normal_png=p_nrm.read_bytes(),
                orm_png=p_orm.read_bytes(),
                audit=json.loads(p_aud.read_text(encoding="utf-8")),
                paths={"albedo_rgba": str(p_alb), "normal": str(p_nrm), "orm": str(p_orm)},
            )
        else:
            t0 = time.perf_counter()
            pk = fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            a = pk.audit
            print(
                f"  [BotSynth] {name:24s} {a['res']}px in {time.perf_counter() - t0:.2f}s | "
                f"cov={a['alpha_coverage']*100:.1f}% | alb={a['albedo_lin_mean']:.3f} | "
                f"nz_min={a['normal_nz_min']:.2f} | nz_mean={a['normal_nz_mean']:.2f}",
                flush=True,
            )
            packs[name] = pk

    if contact_sheet_path is not None:
        render_botanical_contact_sheet(list(packs.values()), contact_sheet_path)
    return packs


if __name__ == "__main__":
    suite_dir = Path("out/gate1_botsynth_suite")
    sheet = Path(r"C:\Users\alexf\.gemini\antigravity\brain\2ac5233a-cba9-48ac-bdb7-acef2b174e5e\gate1_botsynth_contact_sheet.png")
    synthesize_sierra_botanical_suite(suite_dir, atlas_res=2048, seed=101, reuse=False, contact_sheet_path=sheet)
    print(f"Botanical contact sheet written: {sheet}")
