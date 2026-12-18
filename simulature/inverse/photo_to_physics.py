"""Differentiable PyTorch CUDA 'Photo-to-Physics' Inverse Material Optimizer.

Given a single reference photograph of a real-world surface (bark, stone, soil, weathered
concrete, wood), optimizes the parameters of a differentiable periodic continuum fracture
& relief generator on GPU to match:
  1. Linear RGB color distribution (mean, covariance, quantile moments)
  2. Multi-scale 2D FFT anisotropic log-power spectrum (orientation & spatial frequency)
  3. Multi-scale directional gradient RMS (sharpness & anisotropy ratio)

Once fitted, the recovered physical recipe can be:
  - Synthesized seamlessly at arbitrary resolution (2K/4K, zero tiling seams)
  - Causally modified via counterfactual physical controls (wetness, aging/bleaching, char)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from simulature.matter.pbr_io import save_maps


@dataclass
class InverseFitResult:
    outer_rgb: tuple[float, float, float]
    inner_rgb: tuple[float, float, float]
    fissure_rgb: tuple[float, float, float]
    fissure_threshold: float
    fissure_sharpness: float
    aniso_x: float
    aniso_y: float
    macro_weight: float
    mid_weight: float
    micro_weight: float
    ridge_power: float
    flaking_mix: float
    relief_mm: float
    roughness_base: float
    roughness_fissure: float
    loss_initial: float
    loss_final: float
    elapsed_s: float


def _srgb_to_linear(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055).clamp_min(1e-6) ** 2.4)


def _linear_to_srgb(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0.0, 1.0)
    return torch.where(t <= 0.0031308, t * 12.92, 1.055 * t.clamp_min(1e-7) ** (1.0 / 2.4) - 0.055)


def _periodic_basis(res: int, freq_x: int, freq_y: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    grid = torch.randn((1, 1, freq_y, freq_x), generator=g, device=device, dtype=torch.float32)
    gp = F.pad(grid, (2, 2, 2, 2), mode="circular")
    y = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / res
    x = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / res
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    uv = torch.stack(((gx * freq_x + 2.0) / (freq_x + 4.0), (gy * freq_y + 2.0) / (freq_y + 4.0)), dim=-1)
    out = F.grid_sample(gp, 2.0 * uv[None] - 1.0, mode="bicubic", align_corners=False)[0, 0]
    return (out - out.mean()) / (out.std() + 1e-6)


def _periodic_voronoi_ridge(res: int, cells_x: int, cells_y: int, jitter: float, seed: int, device: torch.device) -> torch.Tensor:
    """Strictly periodic Voronoi cell-edge distance (F2 - F1): 0 along sharp polygonal plate fissures, >0 on plates."""
    g = torch.Generator(device=device).manual_seed(seed)
    px = torch.rand((cells_y, cells_x), generator=g, device=device) * jitter + 0.5 * (1.0 - jitter)
    py = torch.rand((cells_y, cells_x), generator=g, device=device) * jitter + 0.5 * (1.0 - jitter)
    ys = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / float(res) * cells_y
    xs = (torch.arange(res, device=device, dtype=torch.float32) + 0.5) / float(res) * cells_x
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    iy = torch.floor(gy).long()
    ix = torch.floor(gx).long()
    fy = gy - iy.float()
    fx = gx - ix.float()
    f1 = torch.full((res, res), 1e9, device=device, dtype=torch.float32)
    f2 = torch.full((res, res), 1e9, device=device, dtype=torch.float32)
    for dy in (-1, 0, 1):
        ny = (iy + dy) % cells_y
        for dx in (-1, 0, 1):
            nx = (ix + dx) % cells_x
            rx = dx + px[ny, nx] - fx
            ry = dy + py[ny, nx] - fy
            d = torch.sqrt(rx * rx + ry * ry + 1e-8)
            better1 = d < f1
            f2 = torch.where(better1, f1, torch.minimum(f2, d))
            f1 = torch.where(better1, d, f1)
    return (f2 - f1).clamp(0.0, 1.5)


def _sample_periodic_warped(field: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Differentiably domain-warp a strictly periodic 2D field with zero seam artifacts."""
    H, W = field.shape
    ys = (torch.arange(H, device=field.device, dtype=torch.float32) + 0.5) / float(H)
    xs = (torch.arange(W, device=field.device, dtype=torch.float32) + 0.5) / float(W)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    wx = torch.remainder(gx + dx, 1.0)
    wy = torch.remainder(gy + dy, 1.0)
    fp = F.pad(field[None, None], (1, 1, 1, 1), mode="circular")
    uv = torch.stack(((wx * W + 1.0) / (W + 2.0), (wy * H + 1.0) / (H + 2.0)), dim=-1)
    return F.grid_sample(fp, 2.0 * uv[None] - 1.0, mode="bilinear", align_corners=False)[0, 0]


class DifferentiableContinuumSurface(torch.nn.Module):
    """Differentiable periodic domain-warped fracture-plate, directional grain & micro-relief surface synthesizer."""

    def __init__(self, device: torch.device, seed: int = 108):
        super().__init__()
        self.device = device
        self.seed = seed
        # Unconstrained raw parameters mapped via smooth physical transforms
        self.outer_raw = torch.nn.Parameter(torch.tensor([0.0, -0.3, -0.6], device=device))
        self.inner_raw = torch.nn.Parameter(torch.tensor([-0.3, -0.6, -1.0], device=device))
        self.fissure_raw = torch.nn.Parameter(torch.tensor([-2.0, -2.3, -2.6], device=device))
        self.fissure_thr_raw = torch.nn.Parameter(torch.tensor(-0.4, device=device))
        self.fissure_sharp_raw = torch.nn.Parameter(torch.tensor(1.1, device=device))
        self.aniso_mix_raw = torch.nn.Parameter(torch.tensor(0.5, device=device))
        self.scale_weights_raw = torch.nn.Parameter(torch.tensor([0.4, 0.25, -0.1], device=device))
        self.ridge_pow_raw = torch.nn.Parameter(torch.tensor(0.3, device=device))
        self.flaking_raw = torch.nn.Parameter(torch.tensor(0.1, device=device))
        self.relief_raw = torch.nn.Parameter(torch.tensor(0.3, device=device))
        # Expressive continuum controls: Voronoi plate fracture mix, domain warp, longitudinal fiber grain & sub-cracks
        self.plate_mix_raw = torch.nn.Parameter(torch.tensor(0.6, device=device))
        self.warp_amp_raw = torch.nn.Parameter(torch.tensor(-0.2, device=device))
        self.grain_amp_raw = torch.nn.Parameter(torch.tensor(0.2, device=device))
        self.subcrack_raw = torch.nn.Parameter(torch.tensor(-0.3, device=device))

    def _build_bank(self, res: int) -> dict[str, torch.Tensor]:
        s = self.seed
        d = self.device
        return {
            "iso_lo": _periodic_basis(res, 6, 6, s + 1, d),
            "iso_mid": _periodic_basis(res, 18, 18, s + 2, d),
            "iso_hi": _periodic_basis(res, 56, 56, s + 3, d),
            "v_lo": _periodic_basis(res, 18, 4, s + 11, d),
            "v_mid": _periodic_basis(res, 48, 9, s + 12, d),
            "v_hi": _periodic_basis(res, 128, 22, s + 13, d),
            "h_lo": _periodic_basis(res, 4, 18, s + 21, d),
            "h_mid": _periodic_basis(res, 9, 48, s + 22, d),
            "h_hi": _periodic_basis(res, 22, 128, s + 23, d),
            "flake": _periodic_basis(res, 10, 6, s + 31, d),
            "micro": _periodic_basis(res, 160, 160, s + 41, d),
            "warp_x": _periodic_basis(res, 8, 5, s + 51, d),
            "warp_y": _periodic_basis(res, 5, 8, s + 52, d),
            # Sharp polygonal plate-fracture distance fields (vertical, horizontal & isotropic Voronoi tessellations)
            "vor_v": _periodic_voronoi_ridge(res, 12, 4, 0.88, s + 61, d),
            "vor_v_sub": _periodic_voronoi_ridge(res, 28, 8, 0.85, s + 62, d),
            "vor_h": _periodic_voronoi_ridge(res, 4, 12, 0.88, s + 63, d),
            "vor_i": _periodic_voronoi_ridge(res, 8, 8, 0.88, s + 64, d),
        }

    def synthesize(
        self,
        bank: dict[str, torch.Tensor],
        *,
        wetness: float = 0.0,
        aging: float = 0.0,
        char_intensity: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        outer = torch.sigmoid(self.outer_raw) * 0.85 + 0.015
        inner = torch.sigmoid(self.inner_raw) * 0.85 + 0.015
        fissure = torch.sigmoid(self.fissure_raw) * 0.45 + 0.005

        # Counterfactual physical controls
        if aging != 0.0:
            grey = outer.mean() * 0.92 + 0.08
            outer = torch.lerp(outer, grey.expand_as(outer), min(max(aging, 0.0), 1.0) * 0.48)
        if wetness > 0.0:
            wet_k = 1.0 - 0.42 * min(wetness, 1.0)
            outer, inner, fissure = outer * wet_k, inner * wet_k, fissure * (wet_k * 0.9)
        if char_intensity > 0.0:
            c = min(char_intensity, 1.0)
            char_col = torch.tensor([0.018, 0.016, 0.015], device=self.device)
            outer = torch.lerp(outer, char_col, c * 0.88)
            inner = torch.lerp(inner, char_col * 1.4, c * 0.72)

        w_scales = torch.softmax(self.scale_weights_raw, dim=0)
        aniso = torch.tanh(self.aniso_mix_raw)  # -1=horizontal, 0=isotropic, +1=vertical
        w_v = F.relu(aniso)
        w_h = F.relu(-aniso)
        w_i = 1.0 - aniso.abs()

        # Differentiable periodic domain warp -> organic meandering fissures & curved bark plates
        warp_amp = 0.022 * torch.sigmoid(self.warp_amp_raw)
        dx_w = bank["warp_x"] * warp_amp
        dy_w = bank["warp_y"] * warp_amp * 0.55

        vor_main = w_i * bank["vor_i"] + w_v * bank["vor_v"] + w_h * bank["vor_h"]
        vor_warped = _sample_periodic_warped(vor_main, dx_w, dy_w)
        vor_sub = _sample_periodic_warped(bank["vor_v_sub"], dx_w * 0.7, dy_w * 0.7)

        f_lo = w_i * bank["iso_lo"] + w_v * bank["v_lo"] + w_h * bank["h_lo"]
        f_mid = w_i * bank["iso_mid"] + w_v * bank["v_mid"] + w_h * bank["h_mid"]
        f_hi = w_i * bank["iso_hi"] + w_v * bank["v_hi"] + w_h * bank["h_hi"]

        # Blend Voronoi fracture plates with continuous ridged multi-scale basis
        r_pow = 0.60 + 1.4 * torch.sigmoid(self.ridge_pow_raw)
        cont_field = (
            w_scales[0] * (torch.abs(f_lo).clamp(0.0, 2.5) / 2.5).pow(r_pow)
            + w_scales[1] * (torch.abs(f_mid).clamp(0.0, 2.5) / 2.5).pow(r_pow)
            + w_scales[2] * (0.5 + 0.5 * torch.tanh(f_hi))
        )
        plate_mix = torch.sigmoid(self.plate_mix_raw)
        vor_plate = torch.tanh(vor_warped * 3.2).pow(0.75)
        sub_crack = torch.sigmoid(self.subcrack_raw) * 0.28 * (1.0 - torch.tanh(vor_sub * 4.5))
        plate_field = ((1.0 - plate_mix) * cont_field + plate_mix * vor_plate - sub_crack).clamp(0.0, 1.5)

        p_min, p_max = plate_field.min().detach(), plate_field.max().detach()
        h_norm = (plate_field - p_min) / (p_max - p_min + 1e-5)

        thr = 0.08 + 0.48 * torch.sigmoid(self.fissure_thr_raw)
        sharp = 8.0 + 36.0 * torch.sigmoid(self.fissure_sharp_raw)
        fissure_mask = torch.sigmoid((thr - h_norm) * sharp)  # crisp 1 inside fissures, 0 on intact plates
        flake_mix = torch.sigmoid(self.flaking_raw) * torch.sigmoid(_sample_periodic_warped(bank["flake"], dx_w * 0.5, dy_w * 0.5) * 1.8)

        # Directional fine fiber grain across intact plates + high-frequency mineral micro-roughness
        grain_amp = 0.24 * torch.sigmoid(self.grain_amp_raw)
        grain_mod = 1.0 + grain_amp * torch.tanh(f_hi * 0.9) + 0.14 * torch.tanh(bank["micro"] * 0.9)
        plate_col = outer[None, None, :] * (1.0 - flake_mix[..., None]) + inner[None, None, :] * flake_mix[..., None]
        albedo = (plate_col * (1.0 - fissure_mask[..., None]) + fissure[None, None, :] * fissure_mask[..., None]) * grain_mod[..., None]
        albedo = albedo.clamp(0.004, 0.96)

        relief_mm = 4.0 + 24.0 * torch.sigmoid(self.relief_raw)
        height_mm = (
            h_norm * (1.0 - 0.65 * fissure_mask) + 0.07 * torch.tanh(f_hi) + 0.04 * torch.tanh(bank["micro"])
        ).clamp(0.0, 1.0) * relief_mm

        rough_base = (0.78 - 0.44 * min(wetness, 1.0) + 0.08 * (1.0 - h_norm)).clamp(0.14, 0.96)
        rough = torch.lerp(rough_base, torch.full_like(rough_base, max(0.28, 0.92 - 0.35 * wetness)), fissure_mask)
        return {
            "albedo_lin": albedo,
            "height_mm": height_mm,
            "fissure_mask": fissure_mask,
            "roughness": rough,
            "outer": outer,
            "inner": inner,
            "fissure": fissure,
            "thr": thr,
            "sharp": sharp,
            "w_scales": w_scales,
            "aniso": aniso,
            "r_pow": r_pow,
            "relief_mm": relief_mm,
        }


def _spectral_grad_summary(rgb_lin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable perceptual summary: color moments, fine quantiles, 24x24 2D FFT PSD, directional gradients & multi-scale structure-tensor Gram."""
    flat = rgb_lin.reshape(-1, 3)
    c_mean = flat.mean(dim=0)
    c_std = flat.std(dim=0)
    qs = torch.tensor([0.04, 0.12, 0.25, 0.45, 0.65, 0.82, 0.94], device=rgb_lin.device)
    c_quant = torch.quantile(flat, qs, dim=0)

    luma = rgb_lin[..., 0] * 0.2126 + rgb_lin[..., 1] * 0.7152 + rgb_lin[..., 2] * 0.0722
    luma_z = luma - luma.mean()

    h, w = luma.shape
    win = torch.hann_window(h, device=luma.device)[:, None] * torch.hann_window(w, device=luma.device)[None, :]
    spec = torch.fft.fftshift(torch.fft.fft2(luma_z * win)).abs()
    log_psd = torch.log1p(spec / (h * w) * 140.0)
    psd_grid = F.adaptive_avg_pool2d(log_psd[None, None], (24, 24))[0, 0]

    # Multi-scale directional gradient RMS + structure-tensor anisotropy & fissure sharpness moments
    grads = []
    gram_feats = []
    cur = luma[None, None]
    for _ in range(4):
        gx = cur[:, :, :, 1:] - cur[:, :, :, :-1]
        gy = cur[:, :, 1:, :] - cur[:, :, :-1, :]
        gxc = gx[:, :, :-1, :]
        gyc = gy[:, :, :, :-1]
        ex = torch.sqrt((gxc * gxc).mean() + 1e-8)
        ey = torch.sqrt((gyc * gyc).mean() + 1e-8)
        grads.append(ex)
        grads.append(ey)
        gram_feats.extend([
            (gxc * gxc).mean(),
            (gyc * gyc).mean(),
            (gxc * gyc).mean(),
            (gxc.abs().mean() / (ex + 1e-5)),
            (gyc.abs().mean() / (ey + 1e-5)),
        ])
        cur = F.avg_pool2d(cur, 2)
    grad_vec = torch.stack(grads)
    gram_vec = torch.stack(gram_feats)
    return c_mean, c_std, c_quant, psd_grid, grad_vec, gram_vec


def fit_photo_to_physics(
    reference_image: Path | np.ndarray,
    out_dir: Path | None = None,
    *,
    fit_res: int = 256,
    export_res: int = 1024,
    steps: int = 140,
    lr: float = 0.06,
    seed: int = 108,
    wetness: float = 0.0,
    aging: float = 0.0,
    char_intensity: float = 0.0,
) -> InverseFitResult:
    """Optimize continuum physical surface parameters to match a single reference photo on CUDA."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if isinstance(reference_image, Path):
        img = Image.open(reference_image).convert("RGB")
        # Center-crop square and resize to fit_res
        w0, h0 = img.size
        s0 = min(w0, h0)
        img = img.crop(((w0 - s0) // 2, (h0 - s0) // 2, (w0 + s0) // 2, (h0 + s0) // 2)).resize((fit_res, fit_res), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    else:
        arr = np.asarray(reference_image, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((fit_res, fit_res), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0

    tgt_lin = _srgb_to_linear(torch.from_numpy(arr).to(device))
    t_mean, t_std, t_quant, t_psd, t_grad, t_gram = _spectral_grad_summary(tgt_lin)

    model = DifferentiableContinuumSurface(device=device, seed=seed)
    # Initialize color parameters near target quantiles for rapid convergence
    with torch.no_grad():
        q_lo = t_quant[0].clamp(0.01, 0.40)
        q_mid = t_quant[3].clamp(0.03, 0.80)
        q_hi = t_quant[6].clamp(0.04, 0.82)
        model.fissure_raw.copy_(torch.logit(((q_lo - 0.005) / 0.45).clamp(0.02, 0.98)))
        model.inner_raw.copy_(torch.logit(((q_mid - 0.015) / 0.85).clamp(0.02, 0.98)))
        model.outer_raw.copy_(torch.logit(((q_hi - 0.015) / 0.85).clamp(0.02, 0.98)))

    bank_fit = model._build_bank(fit_res)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_initial = 0.0
    loss_final = 0.0

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model.synthesize(bank_fit)
        p_mean, p_std, p_quant, p_psd, p_grad, p_gram = _spectral_grad_summary(out["albedo_lin"])
        loss = (
            18.0 * F.mse_loss(p_mean, t_mean)
            + 14.0 * F.mse_loss(p_std, t_std)
            + 16.0 * F.mse_loss(p_quant, t_quant)
            + 3.0 * F.mse_loss(p_psd, t_psd)
            + 26.0 * F.mse_loss(p_grad, t_grad)
            + 18.0 * F.mse_loss(p_gram, t_gram)
        )
        loss.backward()
        opt.step()
        val = float(loss.item())
        if step == 0:
            loss_initial = val
        loss_final = val

    with torch.no_grad():
        final_fit = model.synthesize(bank_fit)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            bank_hi = model._build_bank(export_res)
            hi = model.synthesize(bank_hi, wetness=wetness, aging=aging, char_intensity=char_intensity)
            h_mm = hi["height_mm"]
            dx_mm = 600.0 / float(export_res)
            hp = F.pad(h_mm[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
            dh_dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dx_mm)
            dh_dy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx_mm)
            nx, ny, nz = -dh_dx, dh_dy, torch.ones_like(dh_dx)
            inv = torch.rsqrt(nx * nx + ny * ny + nz * nz)
            nrm = torch.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], dim=-1)
            avg = F.avg_pool2d(F.pad(h_mm[None, None], (7, 7, 7, 7), mode="circular"), 15, stride=1)[0, 0]
            ao = torch.exp(-(avg - h_mm).clamp_min(0.0) * 0.14).clamp(0.18, 1.0)
            save_maps(
                out_dir,
                hi["albedo_lin"],
                nrm,
                hi["roughness"],
                h_mm / (h_mm.max() + 1e-5),
                ao,
            )

        an = float(final_fit["aniso"].item())
        ws = final_fit["w_scales"].cpu().tolist()
        res = InverseFitResult(
            outer_rgb=tuple(round(float(x), 4) for x in final_fit["outer"].cpu().tolist()),
            inner_rgb=tuple(round(float(x), 4) for x in final_fit["inner"].cpu().tolist()),
            fissure_rgb=tuple(round(float(x), 4) for x in final_fit["fissure"].cpu().tolist()),
            fissure_threshold=round(float(final_fit["thr"].item()), 4),
            fissure_sharpness=round(float(final_fit["sharp"].item()), 3),
            aniso_x=round(max(0.0, -an), 4),
            aniso_y=round(max(0.0, an), 4),
            macro_weight=round(ws[0], 4),
            mid_weight=round(ws[1], 4),
            micro_weight=round(ws[2], 4),
            ridge_power=round(float(final_fit["r_pow"].item()), 4),
            flaking_mix=round(float(torch.sigmoid(model.flaking_raw).item()), 4),
            relief_mm=round(float(final_fit["relief_mm"].item()), 3),
            roughness_base=round(float(final_fit["roughness"].mean().item()), 4),
            roughness_fissure=0.91,
            loss_initial=round(loss_initial, 6),
            loss_final=round(loss_final, 6),
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
        if out_dir is not None:
            (out_dir / "inverse_recipe.json").write_text(json.dumps(asdict(res), indent=2))
        return res
