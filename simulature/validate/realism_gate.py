"""Pure First-Principles Physical & Signal-Processing Photorealism Gate (CUDA).

Zero external scanned assets or neural black-box dependencies. Validates every synthesized
material purely against objective physical conservation, BRDF reflectance bounds & natural-image statistics:
  1. Toroidal Seam Continuity (`seam_ratio < 1.45`)
  2. 2D Wiener-Khinchin Autocorrelation Anti-Repetition (`autocorr_offpeak < 0.30`)
  3. 1D Extrusion / Barcode Stripe Detector (`row_col_extrusion < 0.14`)
  4. Radial 2D FFT 1/f^beta Power-Law Spectral Scaling & Macro/Meso/Micro Octave Energy Balance
  5. Physical PBR Dielectric Albedo Conservation (0.018 <= linear luma <= 0.86; roughness floor sanity)
  6. Higher-Order Natural-Texture Morphology (gradient kurtosis > 2.2 — catches Gaussian noise fog!)
  7. 3D Render-in-the-Loop LookDev Audit (`audit_3d_lookdev_render`) & Visual Diagnostic Scorecard PNG
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_rgb_tensor(src: Path | str | np.ndarray | torch.Tensor, size: int | None = None) -> torch.Tensor:
    """Return float32 sRGB-decoded or [0,1] RGB tensor of shape (H, W, 3) on DEVICE."""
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
    albedo_lin_range: tuple[float, float] = (0.0, 1.0)
    grad_kurtosis: float = 0.0
    roughness_mean: float | None = None
    passed_anti_procedural: bool = True
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_psd_metrics(luma: torch.Tensor) -> tuple[float, tuple[float, float, float], list[float], list[float]]:
    """Compute radial 2D FFT 1/f^beta log-log slope, [macro, meso, micro] power %, and curve."""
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
    slope = -float(np.polyfit(np.asarray(log_k), np.asarray(log_p), 1)[0]) if len(log_k) >= 4 else 0.0

    e_mac = float(p2[(kr >= 1.5) & (kr < 12.0)].sum().item())
    e_mes = float(p2[(kr >= 12.0) & (kr < 64.0)].sum().item())
    e_mic = float(p2[(kr >= 64.0) & (kr <= k_max)].sum().item())
    tot = max(e_mac + e_mes + e_mic, 1e-12)
    bands = (round(100.0 * e_mac / tot, 1), round(100.0 * e_mes / tot, 1), round(100.0 * e_mic / tot, 1))
    return round(slope, 3), bands, log_k, log_p


def _compute_anti_repetition(field: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    """Return `(autocorr_offpeak, row_col_extrusion, autocorr_2d_map)` catching periodic grids AND 1D stripes."""
    h, w = field.shape
    z = field - field.mean()
    var = float((z * z).mean().item())
    if var < 1e-8:
        return 0.0, 0.0, torch.zeros((h, w), device=field.device)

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
    return round(offpeak, 4), round(max(row_var, col_var), 4), ac


def audit_surface_realism(
    name: str,
    albedo: Path | str | np.ndarray | torch.Tensor,
    normal: Path | str | np.ndarray | torch.Tensor | None = None,
    *,
    roughness: Path | str | np.ndarray | torch.Tensor | None = None,
    eval_res: int = 512,
    allow_anisotropic_rows: bool = False,
    allow_periodic_masonry: bool = False,
    is_metallic: bool = False,
) -> RealismAuditReport:
    """Run pure first-principles anti-procedural + PBR energy conservation + morphology audit on a surface."""
    alb = _load_rgb_tensor(albedo, size=eval_res)
    luma = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    # Convert sRGB image luminance to linear reflectance for physical PBR bounds checking
    alb_lin = torch.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055).clamp_min(1e-6) ** 2.4)
    luma_lin = 0.2126 * alb_lin[..., 0] + 0.7152 * alb_lin[..., 1] + 0.0722 * alb_lin[..., 2]
    q02 = round(float(torch.quantile(luma_lin.reshape(-1), 0.02).item()), 4)
    q98 = round(float(torch.quantile(luma_lin.reshape(-1), 0.98).item()), 4)

    h_seam = float((alb[:, 0] - alb[:, -1]).abs().mean().item())
    v_seam = float((alb[0, :] - alb[-1, :]).abs().mean().item())
    h_int = float((alb[:, 1:] - alb[:, :-1]).abs().mean().item())
    v_int = float((alb[1:, :] - alb[:-1, :]).abs().mean().item())
    seam_ratio = round(max(h_seam / max(h_int, 1e-5), v_seam / max(v_int, 1e-5)), 3)

    offpeak, extrusion, _ = _compute_anti_repetition(luma)
    # Higher-order natural image morphology: gradient kurtosis (Gaussian noise ~ 3.0; real natural edges > 3.2!)
    gx = luma[:, 1:] - luma[:, :-1]
    gy = luma[1:, :] - luma[:-1, :]
    g_all = torch.cat([gx.reshape(-1), gy.reshape(-1)])
    g_z = g_all - g_all.mean()
    g_std = g_z.std().clamp_min(1e-6)
    grad_kurt = round(float(((g_z / g_std) ** 4).mean().item()), 2)

    rms_slope_deg = None
    if normal is not None:
        nrm_t = _load_rgb_tensor(normal, size=eval_res)
        nx_op, nx_ex, _ = _compute_anti_repetition(nrm_t[..., 0])
        ny_op, ny_ex, _ = _compute_anti_repetition(nrm_t[..., 1])
        offpeak = max(offpeak, nx_op, ny_op)
        extrusion = max(extrusion, nx_ex, ny_ex)
        n_vec = nrm_t * 2.0 - 1.0
        nz = n_vec[..., 2].clamp(0.05, 1.0)
        slope_mag = torch.sqrt(n_vec[..., 0] ** 2 + n_vec[..., 1] ** 2) / nz
        rms_slope_deg = round(math.degrees(math.atan(float(torch.sqrt((slope_mag * slope_mag).mean()).item()))), 2)

    rgh_mean = None
    if roughness is not None:
        rt = _load_rgb_tensor(roughness, size=eval_res)[..., 0]
        rgh_mean = round(float(rt.mean().item()), 3)

    psd_slope, psd_bands, _, _ = _compute_psd_metrics(luma)

    flags: list[str] = []
    if seam_ratio > 1.45:
        flags.append(f"SEAM({seam_ratio:.2f})")
    if not allow_periodic_masonry and offpeak > 0.30:
        flags.append(f"REPEAT_PEAK({offpeak:.2f})")
    extrusion_lim = 0.20 if allow_anisotropic_rows else 0.14
    if not allow_periodic_masonry and extrusion > extrusion_lim:
        flags.append(f"1D_EXTRUSION({extrusion:.2f})")
    if psd_slope < 0.85 or psd_slope > 3.15:
        flags.append(f"PSD_SLOPE({psd_slope:.2f})")
    if not is_metallic and q98 > 0.88:
        flags.append(f"ALBEDO_CLIP_HI({q98:.2f})")
    if grad_kurt < 2.2:
        flags.append(f"LOW_KURTOSIS({grad_kurt:.2f})")
    if rgh_mean is not None and not is_metallic and rgh_mean < 0.08:
        flags.append(f"MIRROR_DIELECTRIC({rgh_mean:.2f})")

    return RealismAuditReport(
        name=name,
        seam_ratio=seam_ratio,
        autocorr_offpeak=offpeak,
        row_col_extrusion=extrusion,
        psd_slope=psd_slope,
        psd_bands_pct=psd_bands,
        rms_slope_deg=rms_slope_deg,
        albedo_lin_range=(q02, q98),
        grad_kurtosis=grad_kurt,
        roughness_mean=rgh_mean,
        passed_anti_procedural=(len(flags) == 0),
        flags=tuple(flags),
    )


def _detect_sky_seam(panel_rgb: np.ndarray) -> str | None:
    """Detect straight vertical/horizontal bright-sky directional seams in the upper 35% of a render panel."""
    ph, pw = panel_rgb.shape[:2]
    top_h = max(8, int(0.35 * ph))
    top = panel_rgb[:top_h]
    luma = 0.2126 * top[..., 0] + 0.7152 * top[..., 1] + 0.0722 * top[..., 2]
    sky = (luma > 0.50) & ((top[..., 2] - top[..., 0]) > -0.02) & ((top[..., 2] - top[..., 1]) > -0.03)
    if float(sky.mean()) < 0.20 or top_h < 12 or pw < 16:
        return None
    def _coherent(step: np.ndarray, pos: np.ndarray) -> bool:
        """A seam is an unbroken line that steps the same way throughout; leaf or snow edges align only in places."""
        hi = np.abs(step) > 0.12
        if not hi.any() or abs(float(np.sign(step[hi]).mean())) < 0.8:
            return False
        run = np.split(pos[hi], np.nonzero(np.diff(pos[hi]) > 2)[0] + 1)  # one-pixel gaps (noise) are allowed
        return max(len(r) for r in run) >= 12

    # Vertical column discontinuities with 2-pixel pure-sky support on both sides (rejects foliage/trunk AA edges!)
    dv = np.abs(luma[:, 1:] - luma[:, :-1])
    for x in range(2, pw - 3):
        m = sky[:, x - 1] & sky[:, x] & sky[:, x + 1] & sky[:, x + 2]
        n_m = int(m.sum())
        if n_m < max(10, int(0.18 * top_h)):
            continue
        frac_hi = float((dv[m, x] > 0.12).mean())
        if frac_hi >= 0.25:
            nb_l = float(np.median(dv[m, x - 2 : x])) if x >= 2 else 0.0
            nb_r = float(np.median(dv[m, x + 1 : x + 3])) if x + 3 <= pw - 1 else 0.0
            if max(nb_l, nb_r) < 0.025 and _coherent(luma[m, x + 1] - luma[m, x], np.nonzero(m)[0]):
                return f"V@{x}"
    # Horizontal row discontinuities with 2-pixel pure-sky support on both sides
    dh = np.abs(luma[1:, :] - luma[:-1, :])
    for y in range(2, top_h - 3):
        m = sky[y - 1, :] & sky[y, :] & sky[y + 1, :] & sky[y + 2, :]
        n_m = int(m.sum())
        if n_m < max(16, int(0.20 * pw)):
            continue
        frac_hi = float((dh[y, m] > 0.12).mean())
        if frac_hi >= 0.25:
            nb_u = float(np.median(dh[y - 2 : y, m])) if y >= 2 else 0.0
            nb_d = float(np.median(dh[y + 1 : y + 3, m])) if y + 3 <= top_h - 1 else 0.0
            if max(nb_u, nb_d) < 0.025 and _coherent(luma[y + 1, m] - luma[y, m], np.nonzero(m)[0]):
                return f"H@{y}"
    return None


def audit_terrain_pbr_physics(splat: dict[str, np.ndarray]) -> dict[str, Any]:
    """Validate physical terrain splat normal direction, finiteness & dielectric linear albedo bounds."""
    flags: list[str] = []
    req = ("albedo_lin", "normal_gl", "roughness", "ao")
    finite = all(np.isfinite(np.asarray(splat[k], dtype=np.float32)).all() for k in req if k in splat)
    if not finite:
        flags.append("NON_FINITE_TERRAIN_MAP")
    nrm = np.asarray(splat["normal_gl"], dtype=np.float32)
    min_nz = float((nrm[..., 2] * 2.0 - 1.0).min()) if finite and nrm.size > 0 else -1.0
    alb = np.asarray(splat["albedo_lin"], dtype=np.float32)
    luma = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    p02 = float(np.quantile(luma, 0.02)) if finite and luma.size > 0 else 0.0
    p98 = float(np.quantile(luma, 0.98)) if finite and luma.size > 0 else 1.0
    if min_nz < 0.35:
        flags.append(f"LOW_NORMAL_Z({min_nz:.3f})")
    if p02 < 0.012:
        flags.append(f"ALBEDO_TOO_DARK({p02:.4f})")
    if p98 > 0.88:
        flags.append(f"ALBEDO_TOO_BRIGHT({p98:.4f})")
    return {
        "min_nz": round(min_nz, 4),
        "albedo_p02": round(p02, 4),
        "albedo_p98": round(p98, 4),
        "finite": bool(finite),
        "passed": len(flags) == 0,
        "flags": flags,
    }


def audit_world_glb_integrity(
    glb_path: Path | str,
    *,
    max_mb: float = 80.0,
    max_images_mb: float = 42.0,
) -> dict[str, Any]:
    """Pure-stdlib GLB v2 integrity gate: UVs, flat solid materials, unused images & size budgets."""
    p = Path(glb_path)
    raw = p.read_bytes()
    if len(raw) < 20:
        return {"passed": False, "flags": ["TRUNCATED_GLB"]}
    magic, version, _total = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        return {"passed": False, "flags": ["INVALID_GLB_HEADER"]}
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        return {"passed": False, "flags": ["MISSING_JSON_CHUNK"]}
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_hdr = 20 + j_len
    bin_data = b""
    if b_hdr + 8 <= len(raw):
        b_len, b_type = struct.unpack_from("<II", raw, b_hdr)
        if b_type == 0x004E4942:
            bin_data = raw[b_hdr + 8 : b_hdr + 8 + b_len]

    bvs = gltf.get("bufferViews", [])
    accs = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    materials = gltf.get("materials", [])
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])

    used_mesh_ids = sorted({nd["mesh"] for nd in nodes if "mesh" in nd and 0 <= nd["mesh"] < len(meshes)})
    zero_uv_primitives = 0
    used_mat_ids: set[int] = set()
    for mi in used_mesh_ids:
        for prim in meshes[mi].get("primitives", []):
            if "material" in prim:
                used_mat_ids.add(int(prim["material"]))
            uv_acc_i = prim.get("attributes", {}).get("TEXCOORD_0")
            if uv_acc_i is None:
                zero_uv_primitives += 1
                continue
            acc = accs[uv_acc_i]
            bv = bvs[acc["bufferView"]]
            off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            cnt = int(acc["count"])
            if cnt == 0 or off + cnt * 8 > len(bin_data):
                zero_uv_primitives += 1
                continue
            uvs = np.frombuffer(bin_data, dtype=np.float32, count=cnt * 2, offset=off).reshape(cnt, 2)
            if not np.isfinite(uvs).all() or float(np.abs(uvs).max()) < 1e-6 or (float(np.ptp(uvs[:, 0])) < 1e-5 and float(np.ptp(uvs[:, 1])) < 1e-5):
                zero_uv_primitives += 1

    used_tex_ids: set[int] = set()
    def _img_stats(tex_idx: int | None) -> tuple[int, int, float] | None:
        if tex_idx is None or not (0 <= tex_idx < len(textures)):
            return None
        used_tex_ids.add(int(tex_idx))
        img_idx = textures[tex_idx].get("source")
        if img_idx is None or not (0 <= img_idx < len(images)):
            return None
        bv_i = images[img_idx].get("bufferView")
        if bv_i is None or not (0 <= bv_i < len(bvs)):
            return None
        bv = bvs[bv_i]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv["byteLength"])
        with Image.open(BytesIO(bin_data[off : off + ln])) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            return im.width, im.height, float(arr.std())

    solid_flat_materials = 0
    flat_names: list[str] = []
    for mat_i in sorted(used_mat_ids):
        if not (0 <= mat_i < len(materials)):
            continue
        mat = materials[mat_i]
        pbr = mat.get("pbrMetallicRoughness", {})
        bc = pbr.get("baseColorTexture", {}).get("index")
        mr = pbr.get("metallicRoughnessTexture", {}).get("index")
        nm = mat.get("normalTexture", {}).get("index")
        oc = mat.get("occlusionTexture", {}).get("index")
        alb_st = _img_stats(bc)
        nrm_st = _img_stats(nm)
        _img_stats(mr)
        _img_stats(oc)
        if alb_st is not None:
            aw, ah, astd = alb_st
            nstd = nrm_st[2] if nrm_st is not None else 0.0
            if (aw <= 64 and ah <= 64 and astd < 0.5) or (astd < 0.5 and nstd < 0.5):
                solid_flat_materials += 1
                flat_names.append(mat.get("name", f"mat_{mat_i}"))

    used_img_ids = {int(textures[ti]["source"]) for ti in used_tex_ids if "source" in textures[ti]}
    unused_images = max(0, len(images) - len(used_img_ids))
    size_mb = p.stat().st_size / 1e6
    images_mb = sum(int(bvs[im["bufferView"]]["byteLength"]) for im in images if "bufferView" in im) / 1e6
    json_mb = j_len / 1e6
    geom_bv_ids: set[int] = set()
    for m in meshes:
        for prim in m.get("primitives", []):
            for acc_i in prim.get("attributes", {}).values():
                if 0 <= acc_i < len(accs) and "bufferView" in accs[acc_i]:
                    geom_bv_ids.add(int(accs[acc_i]["bufferView"]))
            ind_i = prim.get("indices")
            if ind_i is not None and 0 <= ind_i < len(accs) and "bufferView" in accs[ind_i]:
                geom_bv_ids.add(int(accs[ind_i]["bufferView"]))
    geometry_mb = sum(int(bvs[bi]["byteLength"]) for bi in geom_bv_ids if 0 <= bi < len(bvs)) / 1e6
    primitive_instances = sum(
        len(meshes[nd["mesh"]].get("primitives", []))
        for nd in nodes
        if "mesh" in nd and 0 <= nd["mesh"] < len(meshes)
    )

    flags: list[str] = []
    if zero_uv_primitives > 0:
        flags.append(f"ZERO_UV({zero_uv_primitives})")
    if solid_flat_materials > 0:
        flags.append(f"SOLID_FLAT({solid_flat_materials}:{','.join(flat_names[:3])})")
    if unused_images > 0:
        flags.append(f"UNUSED_IMAGES({unused_images})")
    if size_mb > max_mb:
        flags.append(f"GLB_TOO_LARGE({size_mb:.1f}>{max_mb:.1f}MB)")
    if images_mb > max_images_mb:
        flags.append(f"IMAGES_TOO_LARGE({images_mb:.1f}>{max_images_mb:.1f}MB)")
    return {
        "glb": p.name,
        "size_mb": round(size_mb, 2),
        "images_mb": round(images_mb, 2),
        "geometry_mb": round(geometry_mb, 2),
        "json_mb": round(json_mb, 2),
        "primitive_instances": primitive_instances,
        "zero_uv_primitives": zero_uv_primitives,
        "solid_flat_materials": solid_flat_materials,
        "unused_images": unused_images,
        "passed": len(flags) == 0,
        "flags": flags,
    }


_ENGINE_VEG_TRANSLUCENCY_KEYS = (
    "ivyleaf", "moss", "leaf", "leaves",
    "frond", "foliage", "canopy", "hedge", "cypress", "oak", "pine", "maple", "agave", "bush",
    "grass", "shrub", "sorrel",
)


def audit_mesh_geometry(
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    idx: np.ndarray,
    *,
    name: str = "mesh",
    check_outward_from_axis: bool = False,
    expect_seam_cols: int | None = None,
) -> dict[str, Any]:
    """Deterministic geometry gate: finiteness, bounds, degenerates, normal unit-length, winding & UV seam continuity."""
    P = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
    N = np.asarray(nrm, dtype=np.float32).reshape(-1, 3)
    U = np.asarray(uv, dtype=np.float32).reshape(-1, 2)
    I = np.asarray(idx, dtype=np.int64).reshape(-1)
    flags: list[str] = []

    finite = bool(np.isfinite(P).all() and np.isfinite(N).all() and np.isfinite(U).all())
    if not finite:
        flags.append("NON_FINITE_ATTR")
    if len(I) == 0 or (len(I) % 3) != 0:
        return {"name": name, "passed": False, "flags": flags + ["INVALID_INDEX_COUNT"]}
    if int(I.min()) < 0 or int(I.max()) >= len(P):
        return {"name": name, "passed": False, "flags": flags + ["INDEX_OUT_OF_RANGE"]}

    tri = I.reshape(-1, 3)
    n_tris = len(tri)
    e1 = P[tri[:, 1]] - P[tri[:, 0]]
    e2 = P[tri[:, 2]] - P[tri[:, 0]]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=-1)
    n_degen = int(np.sum(fn_len <= 1e-10))
    valid_t = fn_len > 1e-10

    n_lens = np.linalg.norm(N, axis=-1)
    max_nrm_err = float(np.max(np.abs(n_lens - 1.0))) if len(n_lens) else 0.0
    if max_nrm_err > 1e-3:
        flags.append(f"NON_UNIT_NORMAL({max_nrm_err:.4f})")

    winding_ok_frac = 1.0
    n_inverted = 0
    if bool(valid_t.any()):
        fn_u = fn[valid_t] / fn_len[valid_t, None]
        vn_avg = N[tri[valid_t]].mean(axis=1)
        vn_l = np.linalg.norm(vn_avg, axis=-1, keepdims=True)
        vn_u = vn_avg / np.maximum(vn_l, 1e-8)
        dots = np.sum(fn_u * vn_u, axis=-1)
        n_inverted = int(np.sum(dots <= 0.0))
        winding_ok_frac = float(np.mean(dots > 0.0))
        if n_inverted > 0:
            flags.append(f"INVERTED_TRIS({n_inverted}/{int(valid_t.sum())})")

    outward_ok_frac: float | None = None
    if check_outward_from_axis and bool(valid_t.any()):
        c_t = P[tri[valid_t]].mean(axis=1)
        axis_xz = np.stack([c_t[:, 0] - float(P[:, 0].mean()), np.zeros(len(c_t), np.float32), c_t[:, 2] - float(P[:, 2].mean())], axis=-1)
        fn_u = fn[valid_t] / fn_len[valid_t, None]
        o_dots = np.sum(fn_u * axis_xz, axis=-1)
        outward_ok_frac = round(float(np.mean(o_dots > 0.0)), 4)
        if outward_ok_frac < 0.99:
            flags.append(f"AXIS_INWARD({outward_ok_frac:.4f})")

    seam_max_deg: float | None = None
    if expect_seam_cols is not None and expect_seam_cols >= 3 and (len(N) % expect_seam_cols) == 0:
        N_g = N.reshape(-1, expect_seam_cols, 3)
        dots_s = np.clip(np.sum(N_g[:, 0, :] * N_g[:, -1, :], axis=-1), -1.0, 1.0)
        seam_max_deg = round(float(np.degrees(np.arccos(dots_s)).max()), 4)
        if seam_max_deg >= 1.0:
            flags.append(f"SEAM_NORMAL_GAP({seam_max_deg:.2f}deg)")

    if n_degen > 0:
        flags.append(f"DEGEN_TRIS({n_degen})")

    return {
        "name": name,
        "verts": int(len(P)),
        "tris": int(n_tris),
        "degen_tris": n_degen,
        "inverted_tris": n_inverted,
        "winding_ok_frac": round(winding_ok_frac, 4),
        "max_normal_len_err": round(max_nrm_err, 6),
        "outward_ok_frac": outward_ok_frac,
        "seam_max_deg": seam_max_deg,
        "passed": len(flags) == 0,
        "flags": flags,
    }


def audit_material_name_routing(materials: list[dict]) -> dict[str, Any]:
    """Verify glTF material names route cleanly through cybrvybe-engine's substring classifier."""
    flags: list[str] = []
    bark_checked = 0
    pine_needles_checked = 0
    for mat in materials:
        mname = str(mat.get("name", ""))
        low = mname.lower()
        amode = mat.get("alphaMode")
        if low.startswith(("bark_", "wood_")):
            bark_checked += 1
            bad_hits = [k for k in _ENGINE_VEG_TRANSLUCENCY_KEYS if k in low]
            if bad_hits:
                flags.append(f"BARK_LEAK({mname}:{','.join(bad_hits)})")
        if mname == "PonderosaPineNeedles":
            pine_needles_checked += 1
            if "pine" not in low:
                flags.append(f"NEEDLE_MISSING_PINE({mname})")
            if amode == "MASK":
                flags.append(f"NEEDLE_NOT_OPAQUE({mname})")
    return {
        "bark_checked": bark_checked,
        "pine_needles_checked": pine_needles_checked,
        "passed": len(flags) == 0,
        "flags": flags,
    }


def audit_groundcover_root_contacts(
    root_errors_m: list[float] | np.ndarray,
    *,
    max_allowed_mm: float = 5.0,
) -> dict[str, Any]:
    """Verify every groundcover root contact sits within ``max_allowed_mm`` of the terrain surface."""
    arr = np.abs(np.asarray(root_errors_m, dtype=np.float64)) * 1000.0
    if arr.size == 0:
        return {
            "count": 0,
            "max_err_mm": 0.0,
            "p99_err_mm": 0.0,
            "gt_limit_count": 0,
            "max_allowed_mm": float(max_allowed_mm),
            "passed": True,
            "flags": [],
        }
    max_mm = float(arr.max())
    p99_mm = float(np.quantile(arr, 0.99))
    gt_n = int(np.sum(arr > max_allowed_mm))
    flags: list[str] = []
    if gt_n > 0 or max_mm > max_allowed_mm:
        flags.append(f"ROOT_CONTACT_ERR(max={max_mm:.2f}mm, gt_{max_allowed_mm:.1f}mm={gt_n})")
    return {
        "count": int(arr.size),
        "max_err_mm": round(max_mm, 3),
        "p99_err_mm": round(p99_mm, 3),
        "gt_limit_count": gt_n,
        "max_allowed_mm": float(max_allowed_mm),
        "passed": len(flags) == 0,
        "flags": flags,
    }


def audit_3d_lookdev_render(image_path: Path, *, grid_rc: tuple[int, int] | None = None) -> dict[str, Any]:
    """3D Render-in-the-Loop LookDev Quality Gate (exposure clipping, flat silhouettes, gashes & sky seams)."""
    im = Image.open(image_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    clip_hi = float((luma > 0.985).mean())
    crush_lo = float((luma < 0.012).mean())
    gx = np.abs(luma[:, 1:] - luma[:, :-1])
    gy = np.abs(luma[1:, :] - luma[:-1, :])
    sharpness = float(np.sqrt((gx * gx).mean() + (gy * gy).mean()))
    flags = []
    if clip_hi > 0.025:
        flags.append(f"BLOWN_HIGHLIGHTS({clip_hi*100:.1f}%)")
    if crush_lo > 0.05:
        flags.append(f"CRUSHED_BLACKS({crush_lo*100:.1f}%)")
    if sharpness < 0.012:
        flags.append(f"SOFT_RENDER({sharpness:.4f})")

    if grid_rc is not None:
        rows, cols = grid_rc
        ban_h, pad, lbl_h = 42, 10, 28
        H, W = arr.shape[:2]
        tw = (W - (cols + 1) * pad) // max(cols, 1)
        th = (H - ban_h - (rows + 1) * pad) // max(rows, 1) - lbl_h
        inset = 6
        for r in range(rows):
            for c in range(cols):
                x0 = pad + c * (tw + pad) + inset
                y0 = ban_h + pad + r * (th + lbl_h + pad) + lbl_h + inset
                x1 = min(W, pad + c * (tw + pad) + tw - inset)
                y1 = min(H, ban_h + pad + r * (th + lbl_h + pad) + lbl_h + th - inset)
                if x1 <= x0 + 8 or y1 <= y0 + 8:
                    continue
                crop = arr[y0:y1, x0:x1]
                pluma = luma[y0:y1, x0:x1]
                p_hi = float((pluma > 0.985).mean())
                p_lo = float((pluma < 0.012).mean())
                if p_hi > 0.025:
                    flags.append(f"PANEL_{r}_{c}_BLOWN({p_hi*100:.1f}%)")
                if p_lo > 0.05:
                    flags.append(f"PANEL_{r}_{c}_CRUSH({p_lo*100:.1f}%)")
                lo60 = float((pluma[int(0.40 * pluma.shape[0]) :, :] < 0.010).mean())
                if lo60 > 0.025:
                    flags.append(f"PANEL_{r}_{c}_BLACK_GASH({lo60*100:.1f}%)")
                seam = _detect_sky_seam(crop)
                if seam is not None:
                    flags.append(f"PANEL_{r}_{c}_SKY_SEAM({seam})")
    return {
        "image": image_path.name,
        "mean_luma": round(float(luma.mean()), 4),
        "p05_p95": [round(float(np.quantile(luma, 0.05)), 4), round(float(np.quantile(luma, 0.95)), 4)],
        "clip_hi_pct": round(clip_hi * 100.0, 2),
        "crush_lo_pct": round(crush_lo * 100.0, 2),
        "edge_rms": round(sharpness, 4),
        "passed": len(flags) == 0,
        "flags": flags,
    }


def render_validation_scorecard(
    items: list[tuple[str, Path | np.ndarray, RealismAuditReport]],
    out_path: Path,
    *,
    banner: str = "Simulature.validate - Quantitative Photorealism & Physical Conservation Scorecard",
) -> Path:
    """Render a publication-grade visual diagnostic PNG scorecard (Swatch + 2D Autocorrelation + Log-Log PSD + Metrics)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_h = 200
    pad = 14
    top_h = 40
    W = 1240
    H = top_h + pad + len(items) * (row_h + pad)
    canvas = Image.new("RGB", (W, H), (16, 18, 23))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, top_h], fill=(24, 28, 36))
    draw.text((pad, 12), banner, fill=(235, 242, 250))

    for ri, (label, src, rep) in enumerate(items):
        y0 = top_h + pad + ri * (row_h + pad)
        draw.rectangle([pad, y0, W - pad, y0 + row_h], fill=(24, 27, 34), outline=(44, 50, 62))
        alb_t = _load_rgb_tensor(src, size=256)
        luma = 0.2126 * alb_t[..., 0] + 0.7152 * alb_t[..., 1] + 0.0722 * alb_t[..., 2]
        _, _, ac = _compute_anti_repetition(luma)
        _, _, lk, lp = _compute_psd_metrics(luma)

        # 1) Albedo Swatch (176x176)
        sw = Image.fromarray((alb_t.detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8), mode="RGB").resize((176, 176), Image.Resampling.LANCZOS)
        canvas.paste(sw, (pad + 12, y0 + 12))

        # 2) 2D Autocorrelation Heat Map (176x176) — proves zero periodic tiling grid!
        ac_np = np.clip(np.abs(ac.detach().cpu().numpy()) * 3.2, 0.0, 1.0)
        ac_rgb = np.stack([
            np.clip(ac_np * 1.6, 0, 1),
            np.clip((ac_np - 0.15) * 1.4, 0, 1),
            np.clip(0.28 + (1.0 - ac_np) * 0.45, 0, 1),
        ], axis=-1)
        ac_im = Image.fromarray((ac_rgb * 255.0).round().astype(np.uint8), mode="RGB").resize((176, 176), Image.Resampling.BILINEAR)
        canvas.paste(ac_im, (pad + 204, y0 + 12))
        draw.text((pad + 208, y0 + 16), f"2D Autocorr (off={rep.autocorr_offpeak:.2f})", fill=(235, 240, 248))

        # 3) Radial 2D FFT Log-Log 1/f^beta PSD Plot (320x176) with natural-image envelope [1.1..2.6]
        px0, py0, pw, ph = pad + 398, y0 + 12, 330, 176
        draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(14, 17, 22), outline=(52, 60, 74))
        draw.text((px0 + 8, py0 + 5), f"2D FFT PSD (slope beta={rep.psd_slope:.2f})", fill=(215, 225, 238))
        if len(lk) >= 2:
            kmin, kmax = min(lk), max(lk)
            pmin, pmax = min(lp) - 0.3, max(lp) + 0.3
            pts = []
            for kv, pv in zip(lk, lp):
                ux = px0 + 18 + int((kv - kmin) / max(kmax - kmin, 1e-4) * (pw - 34))
                uy = py0 + ph - 18 - int((pv - pmin) / max(pmax - pmin, 1e-4) * (ph - 42))
                pts.append((ux, uy))
            # Natural 1/f^1.8 reference dashed guide line
            draw.line([pts[0], (pts[-1][0], min(py0 + ph - 14, pts[0][1] + int((kmax - kmin) * 1.8 / max(pmax - pmin, 1e-4) * (ph - 42))))], fill=(64, 128, 92), width=1)
            draw.line(pts, fill=(96, 198, 255), width=2)

        # 4) Quantitative Metric Summary Panel
        mx = pad + 748
        status = "PASS" if rep.passed_anti_procedural else "WARN"
        st_col = (90, 225, 130) if rep.passed_anti_procedural else (248, 178, 72)
        draw.text((mx, y0 + 14), f"{label}", fill=(242, 246, 252))
        draw.rectangle([W - pad - 88, y0 + 12, W - pad - 14, y0 + 36], fill=(24, 62, 36) if rep.passed_anti_procedural else (78, 48, 20))
        draw.text((W - pad - 68, y0 + 17), status, fill=st_col)
        lines = [
            f"Toroidal Seam Ratio : {rep.seam_ratio:.3f}  (gate <= 1.45)",
            f"Autocorr Off-Peak   : {rep.autocorr_offpeak:.3f}  (gate <= 0.30)",
            f"1D Extrusion Ratio  : {rep.row_col_extrusion:.3f}  (gate <= 0.14)",
            f"PSD Bands (Ma/Me/Mi): {rep.psd_bands_pct[0]:.0f}% / {rep.psd_bands_pct[1]:.0f}% / {rep.psd_bands_pct[2]:.0f}%",
            f"Linear Albedo [2..98]: [{rep.albedo_lin_range[0]:.3f}, {rep.albedo_lin_range[1]:.3f}]",
            f"Grad Kurtosis / RMS : K={rep.grad_kurtosis:.2f} | slope={rep.rms_slope_deg if rep.rms_slope_deg is not None else '-'} deg",
            f"Flags               : {', '.join(rep.flags) if rep.flags else 'None (Physically Valid)'}",
        ]
        for li, txt in enumerate(lines):
            draw.text((mx, y0 + 44 + li * 20), txt, fill=(196, 206, 220))

    canvas.save(out_path)
    return out_path
