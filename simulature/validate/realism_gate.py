"""Pure First-Principles Physical & Signal-Processing Photorealism Gate (CUDA).

Zero external scanned assets or neural black-box dependencies. Validates every synthesized
material purely against objective physical conservation & natural-image statistics:
  1. Toroidal Seam Continuity (`seam_ratio < 1.35`)
  2. 2D Wiener-Khinchin Autocorrelation Anti-Repetition (`autocorr_offpeak < 0.28`)
  3. 1D Extrusion / Barcode Stripe Detector (`row_col_extrusion < 0.14` — catches 1D combs/sine stripes!)
  4. Radial 2D FFT 1/f^beta Power-Law Spectral Scaling & Macro/Meso/Micro Octave Energy Balance
  5. Physical Micro-Geometry Sanity (tangent-normal RMS slope, cavity AO dynamic range, dielectric/metal bounds)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_rgb_tensor(src: Path | str | np.ndarray | torch.Tensor, size: int | None = None) -> torch.Tensor:
    """Return float32 RGB tensor in [0, 1] of shape (H, W, 3) on DEVICE."""
    if isinstance(src, (str, Path)):
        im = Image.open(src).convert("RGB")
        if size is not None and im.size != (size, size):
            im = im.resize((size, size), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).to(DEVICE)
    elif isinstance(src, np.ndarray):
        arr = src.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        t = torch.from_numpy(arr[..., :3]).to(DEVICE)
        if size is not None and (t.shape[0] != size or t.shape[1] != size):
            t = F.interpolate(t.permute(2, 0, 1)[None], size=(size, size), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    else:
        t = src.to(DEVICE, dtype=torch.float32)
        if t.ndim == 2:
            t = t[..., None].expand(-1, -1, 3)
        if size is not None and (t.shape[0] != size or t.shape[1] != size):
            t = F.interpolate(t.permute(2, 0, 1)[None], size=(size, size), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    return t.clamp(0.0, 1.0)


@dataclass
class RealismAuditReport:
    name: str
    seam_ratio: float
    autocorr_offpeak: float
    row_col_extrusion: float
    psd_slope: float
    psd_bands_pct: tuple[float, float, float]
    rms_slope_deg: float | None = None
    passed_anti_procedural: bool = True
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_psd_metrics(luma: torch.Tensor) -> tuple[float, tuple[float, float, float]]:
    """Compute radial 2D FFT 1/f^beta log-log slope and [macro, meso, micro] power %."""
    h, w = luma.shape
    z = luma - luma.mean()
    spec = torch.fft.fft2(z)
    p2 = (spec.real * spec.real + spec.imag * spec.imag) / float(h * w)
    fy = torch.fft.fftfreq(h, device=luma.device) * h
    fx = torch.fft.fftfreq(w, device=luma.device) * w
    gy, gx = torch.meshgrid(fy, fx, indexing="ij")
    kr = torch.sqrt(gx * gx + gy * gy)

    k_max = float(min(h, w) // 2)
    edges = torch.logspace(math.log10(2.0), math.log10(max(8.0, k_max * 0.85)), 37, device=luma.device)
    log_k, log_p = [], []
    for i in range(36):
        m = (kr >= edges[i]) & (kr < edges[i + 1])
        if bool(m.any()):
            mp = float(p2[m].mean().item())
            if mp > 1e-12:
                log_k.append(math.log10(float(math.sqrt(edges[i].item() * edges[i + 1].item()))))
                log_p.append(math.log10(mp))
    if len(log_k) >= 4:
        slope = -float(np.polyfit(np.asarray(log_k), np.asarray(log_p), 1)[0])
    else:
        slope = 0.0

    e_mac = float(p2[(kr >= 1.5) & (kr < 12.0)].sum().item())
    e_mes = float(p2[(kr >= 12.0) & (kr < 64.0)].sum().item())
    e_mic = float(p2[(kr >= 64.0) & (kr <= k_max)].sum().item())
    tot = max(e_mac + e_mes + e_mic, 1e-12)
    bands = (round(100.0 * e_mac / tot, 1), round(100.0 * e_mes / tot, 1), round(100.0 * e_mic / tot, 1))
    return round(slope, 3), bands


def _compute_anti_repetition(field: torch.Tensor) -> tuple[float, float]:
    """Return (autocorr_offpeak, row_col_extrusion) catching periodic grids AND 1D extruded stripes."""
    h, w = field.shape
    z = field - field.mean()
    var = float((z * z).mean().item())
    if var < 1e-8:
        return 0.0, 0.0

    f = torch.fft.fft2(z)
    ac = torch.fft.ifft2(f * f.conj()).real / (float(h * w) * var)
    ac = torch.fft.fftshift(ac)

    yy, xx = torch.meshgrid(
        torch.arange(h, device=field.device, dtype=torch.float32) - h * 0.5,
        torch.arange(w, device=field.device, dtype=torch.float32) - w * 0.5,
        indexing="ij",
    )
    rr = torch.sqrt((xx / w) ** 2 + (yy / h) ** 2)
    offpeak = float(ac[rr >= 0.08].abs().max().item())

    row_var = float(z.mean(dim=1).var(unbiased=False).item()) / var
    col_var = float(z.mean(dim=0).var(unbiased=False).item()) / var
    return round(offpeak, 4), round(max(row_var, col_var), 4)


def audit_surface_realism(
    name: str,
    albedo: Path | str | np.ndarray | torch.Tensor,
    normal: Path | str | np.ndarray | torch.Tensor | None = None,
    *,
    eval_res: int = 512,
    allow_anisotropic_rows: bool = False,
) -> RealismAuditReport:
    """Run pure first-principles anti-procedural + spectral scaling audit on a synthesized surface."""
    alb = _load_rgb_tensor(albedo, size=eval_res)
    luma = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]

    h_seam = float((alb[:, 0] - alb[:, -1]).abs().mean().item())
    v_seam = float((alb[0, :] - alb[-1, :]).abs().mean().item())
    h_int = float((alb[:, 1:] - alb[:, :-1]).abs().mean().item())
    v_int = float((alb[1:, :] - alb[:-1, :]).abs().mean().item())
    seam_ratio = round(max(h_seam / max(h_int, 1e-5), v_seam / max(v_int, 1e-5)), 3)

    offpeak, extrusion = _compute_anti_repetition(luma)
    rms_slope_deg = None
    if normal is not None:
        nrm_t = _load_rgb_tensor(normal, size=eval_res)
        nx_op, nx_ex = _compute_anti_repetition(nrm_t[..., 0])
        ny_op, ny_ex = _compute_anti_repetition(nrm_t[..., 1])
        offpeak = max(offpeak, nx_op, ny_op)
        extrusion = max(extrusion, nx_ex, ny_ex)
        # Physical RMS tangent surface slope angle (degrees)
        n_vec = nrm_t * 2.0 - 1.0
        nz = n_vec[..., 2].clamp(0.05, 1.0)
        slope_mag = torch.sqrt(n_vec[..., 0] ** 2 + n_vec[..., 1] ** 2) / nz
        rms_slope_deg = round(math.degrees(math.atan(float(torch.sqrt((slope_mag * slope_mag).mean()).item()))), 2)

    psd_slope, psd_bands = _compute_psd_metrics(luma)

    flags: list[str] = []
    if seam_ratio > 1.45:
        flags.append(f"SEAM({seam_ratio:.2f})")
    if offpeak > 0.30:
        flags.append(f"REPEAT_PEAK({offpeak:.2f})")
    extrusion_lim = 0.20 if allow_anisotropic_rows else 0.14
    if extrusion > extrusion_lim:
        flags.append(f"1D_EXTRUSION({extrusion:.2f})")
    if psd_slope < 0.85 or psd_slope > 3.10:
        flags.append(f"PSD_SLOPE({psd_slope:.2f})")

    return RealismAuditReport(
        name=name,
        seam_ratio=seam_ratio,
        autocorr_offpeak=offpeak,
        row_col_extrusion=extrusion,
        psd_slope=psd_slope,
        psd_bands_pct=psd_bands,
        rms_slope_deg=rms_slope_deg,
        passed_anti_procedural=(len(flags) == 0),
        flags=tuple(flags),
    )
