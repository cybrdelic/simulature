"""Shared Vulkan 1.3 Hardware Ray Tracing 3D LookDev Studio Toolkit for Simulature Examples.

Provides DRY, engine-agnostic glTF 2.0 (.glb) packing, physically grounded museum studio geometry
(recessed sphere collars, solid angled slab easels, cutaway dioramas, displaced trunks with cambium rims,
seamless equatorial/cubesphere primitives), multi-lighting daemon rendering via `cybrvybe_engine`,
and high-DPI contact sheet assembly.
"""
from __future__ import annotations

import io
import json
import math
import os
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent


# ---------------------------------------------------------------------------
# Engine Discovery
# ---------------------------------------------------------------------------

def find_engine_exe() -> Path:
    env_p = os.environ.get("CYBRVYBE_ENGINE_EXE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    parent = SIM_ROOT.parent
    candidates = [
        parent / "cybrvybe-isla" / "build-fast" / "cybrvybe_engine.exe",
        parent / "cybrvybe-engine" / "build-fast" / "cybrvybe_engine.exe",
        parent / "cybrvybe-engine" / "build" / "Release" / "cybrvybe_engine.exe",
        parent / "cybrvybe-forest" / "build-release" / "cybrvybe_forest.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not locate cybrvybe_engine.exe (set CYBRVYBE_ENGINE_EXE or build sibling cybrvybe-engine/isla/forest)."
    )


# ---------------------------------------------------------------------------
# Mesh Builder & glTF 2.0 (.glb) Serializer
# ---------------------------------------------------------------------------

class MeshBuilder:
    def __init__(self, name: str, mat_idx: int, recenter: bool = False) -> None:
        self.name = name
        self.mat_idx = mat_idx
        self.recenter = recenter
        self._pos: list[np.ndarray] = []
        self._nrm: list[np.ndarray] = []
        self._uv: list[np.ndarray] = []
        self._col: list[np.ndarray] = []
        self._idx: list[np.ndarray] = []
        self._vcount = 0

    def add_chunk(
        self,
        pos: np.ndarray,
        nrm: np.ndarray,
        uv: np.ndarray,
        idx: np.ndarray,
        col: np.ndarray | None = None,
    ) -> None:
        p = np.asarray(pos, dtype=np.float32).reshape(-1, 3)
        n = np.asarray(nrm, dtype=np.float32).reshape(-1, 3)
        u = np.asarray(uv, dtype=np.float32).reshape(-1, 2)
        ind = np.asarray(idx, dtype=np.uint32).reshape(-1)
        if len(p) == 0 or len(ind) == 0:
            return
        if col is None:
            c = np.ones((len(p), 4), dtype=np.float32)
        else:
            c = np.asarray(col, dtype=np.float32)
            if c.ndim == 2 and c.shape[1] == 3:
                c = np.concatenate([c, np.ones((len(p), 1), dtype=np.float32)], axis=-1)
            c = c.reshape(-1, 4)
        self._pos.append(p)
        self._nrm.append(n)
        self._uv.append(u)
        self._col.append(c)
        self._idx.append(ind + np.uint32(self._vcount))
        self._vcount += len(p)

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if self._vcount == 0:
            return None
        return (
            np.concatenate(self._pos, axis=0),
            np.concatenate(self._nrm, axis=0),
            np.concatenate(self._uv, axis=0),
            np.concatenate(self._col, axis=0),
            np.concatenate(self._idx, axis=0),
        )


def compute_smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pos, dtype=np.float32)
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    np.add.at(nrm, tri[:, 0], fn)
    np.add.at(nrm, tri[:, 1], fn)
    np.add.at(nrm, tri[:, 2], fn)
    lens = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(lens > 1e-8, nrm / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return nrm.astype(np.float32)


def sim_to_yup(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float32)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


def png_bytes_from_img(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def lin_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-6), 1.0 / 2.4) - 0.055)
    return (np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def write_glb(
    builders: list[MeshBuilder],
    proto_builders: list[MeshBuilder],
    instanced_nodes: list[tuple[int, list[float], list[float], float]],
    materials: list[dict],
    images_png: list[bytes],
    out_path: Path,
) -> None:
    bin_chunks: list[bytes] = []
    byte_offset = 0
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def append_bytes(raw: bytes, target: int | None = None) -> int:
        nonlocal byte_offset
        pad = (4 - (len(raw) % 4)) % 4
        bv = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(raw + (b"\x00" * pad))
        byte_offset += len(raw) + pad
        return idx

    gltf_images, gltf_textures = [], []
    for img_b in images_png:
        bv_idx = append_bytes(img_b)
        gltf_images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        gltf_textures.append({"source": len(gltf_images) - 1, "sampler": 0})

    gltf_meshes, gltf_nodes = [], []
    unique_tris = 0

    def emit_mesh(mb: MeshBuilder) -> tuple[int | None, int, list[float] | None]:
        nonlocal unique_tris
        res = mb.finalize()
        if res is None:
            return None, 0, None
        P, N, U, C, I = res
        trans = None
        if mb.recenter:
            center = (0.5 * (P.min(axis=0) + P.max(axis=0))).astype(np.float32)
            P = (P - center[None, :]).astype(np.float32)
            trans = [float(center[0]), float(center[1]), float(center[2])]
        ntris = len(I) // 3
        unique_tris += ntris
        bv_p = append_bytes(P.tobytes(), target=34962)
        bv_n = append_bytes(N.tobytes(), target=34962)
        bv_u = append_bytes(U.tobytes(), target=34962)
        bv_c = append_bytes(C.tobytes(), target=34962)
        bv_i = append_bytes(I.tobytes(), target=34963)
        acc_p = len(accessors)
        accessors.append({
            "bufferView": bv_p, "componentType": 5126, "count": len(P), "type": "VEC3",
            "min": P.min(axis=0).tolist(), "max": P.max(axis=0).tolist(),
        })
        acc_n = len(accessors); accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(N), "type": "VEC3"})
        acc_u = len(accessors); accessors.append({"bufferView": bv_u, "componentType": 5126, "count": len(U), "type": "VEC2"})
        acc_c = len(accessors); accessors.append({"bufferView": bv_c, "componentType": 5126, "count": len(C), "type": "VEC4"})
        acc_i = len(accessors); accessors.append({"bufferView": bv_i, "componentType": 5125, "count": len(I), "type": "SCALAR"})
        m_idx = len(gltf_meshes)
        gltf_meshes.append({
            "name": mb.name,
            "primitives": [{
                "attributes": {"POSITION": acc_p, "NORMAL": acc_n, "TEXCOORD_0": acc_u, "COLOR_0": acc_c},
                "indices": acc_i,
                "material": mb.mat_idx,
            }],
        })
        return m_idx, ntris, trans

    for mb in builders:
        m_idx, _, trans = emit_mesh(mb)
        if m_idx is not None:
            nd = {"name": mb.name, "mesh": m_idx}
            if trans is not None:
                nd["translation"] = trans
            gltf_nodes.append(nd)

    proto_mesh_ids, proto_tris = [], []
    for pb in proto_builders:
        m_idx, nt, _ = emit_mesh(pb)
        proto_mesh_ids.append(m_idx)
        proto_tris.append(nt)

    inst_eff = 0
    for proto_i, trans, rot, scl in instanced_nodes:
        m_idx = proto_mesh_ids[proto_i]
        if m_idx is None:
            continue
        s_vec = list(scl) if isinstance(scl, (tuple, list)) else [float(scl), float(scl), float(scl)]
        gltf_nodes.append({"mesh": m_idx, "translation": trans, "rotation": rot, "scale": s_vec})
        inst_eff += proto_tris[proto_i]

    ext_used: set[str] = set()
    for m in materials:
        for ext_k in m.get("extensions", {}).keys():
            ext_used.add(ext_k)

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "Simulature 3D LookDev Studio"},
        "scene": 0,
        "scenes": [{"name": "SimulatureLookDev", "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "textures": gltf_textures,
        "images": gltf_images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": byte_offset}],
    }
    if ext_used:
        gltf["extensionsUsed"] = sorted(ext_used)
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - (len(json_bytes) % 4)) % 4)
    bin_blob = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)
    print(
        f"[LookDev GLB] Wrote {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB, "
        f"{len(gltf_meshes)} BLAS, {len(gltf_nodes)} nodes, {unique_tris + inst_eff:,} effective RT tris)"
    )


# ---------------------------------------------------------------------------
# Height Integration & Material Registration
# ---------------------------------------------------------------------------

def smooth_periodic_2d(grid: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0.05:
        return grid.astype(np.float32)
    H, W = grid.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    filt = np.exp(-2.0 * (np.pi ** 2) * (fx * fx + fy * fy) * (sigma_px ** 2))
    return np.fft.irfft2(np.fft.rfft2(grid.astype(np.float32)) * filt, s=(H, W)).astype(np.float32)


def height_from_normal_gl(normal_rgb: np.ndarray, macro_sigma_px: float = 1.8) -> np.ndarray:
    nrm = normal_rgb.astype(np.float32) * 2.0 - 1.0
    nz = np.maximum(nrm[..., 2], 0.18)
    p = -nrm[..., 0] / nz
    q = +nrm[..., 1] / nz
    H, W = p.shape
    wx = 2.0 * np.pi * np.fft.rfftfreq(W)[None, :]
    wy = 2.0 * np.pi * np.fft.fftfreq(H)[:, None]
    denom = wx * wx + wy * wy
    H_hat = np.where(denom > 1e-12, (-1j * wx * np.fft.rfft2(p) - 1j * wy * np.fft.rfft2(q)) / np.maximum(denom, 1e-12), 0.0)
    H_hat[0, 0] = 0.0
    h = np.fft.irfft2(H_hat, s=(H, W)).astype(np.float32)
    if macro_sigma_px > 0.05:
        h = smooth_periodic_2d(h, macro_sigma_px)
    lo, hi = np.percentile(h, [2.0, 98.5])
    return np.clip((h - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def normal_ao_from_height_2d(h: np.ndarray, dx_m: float, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(h.astype(np.float32), dx_m, dx_m)
    nx, ny, nz = -gx * strength, +gy * strength, np.ones_like(h, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nrm = np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5
    blur_s = smooth_periodic_2d(h, 3.5)
    blur_l = smooth_periodic_2d(h, 14.0)
    h_std = max(float(h.std()), 1e-5)
    occ = np.clip((blur_s - h) / h_std, 0.0, 3.0) * 0.45 + np.clip((blur_l - h) / h_std, 0.0, 3.0) * 0.28
    ao = np.clip(np.exp(-occ * 0.72), 0.20, 1.0).astype(np.float32)
    return nrm.astype(np.float32), ao


def sample_bilinear_periodic(grid: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    H, W = grid.shape
    x = np.mod(u, 1.0) * W
    y = np.mod(v, 1.0) * H
    x0 = np.floor(x).astype(np.int32) % W
    y0 = np.floor(y).astype(np.int32) % H
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H
    fx = (x - np.floor(x)).astype(np.float32)
    fy = (y - np.floor(y)).astype(np.float32)
    return (
        (1 - fx) * (1 - fy) * grid[y0, x0]
        + fx * (1 - fy) * grid[y0, x1]
        + (1 - fx) * fy * grid[y1, x0]
        + fx * fy * grid[y1, x1]
    ).astype(np.float32)


def register_pbr_material(
    materials: list[dict],
    images_png: list[bytes],
    name: str,
    albedo_img: Image.Image,
    normal_img: Image.Image,
    mr_img: Image.Image,
    *,
    metallic_factor: float = 0.0,
    normal_scale: float = 0.95,
    ao_strength: float = 0.85,
    double_sided: bool = False,
    base_color_factor: list[float] | None = None,
    alpha_mode: str | None = None,
    alpha_cutoff: float | None = None,
    ior: float | None = None,
    transmission: float | None = None,
    volume_attenuation_color: list[float] | None = None,
    volume_attenuation_distance: float | None = None,
    volume_thickness: float = 0.35,
    dispersion: float | None = None,
    clearcoat: float | None = None,
    clearcoat_roughness: float = 0.08,
    sheen_color: list[float] | None = None,
    sheen_roughness: float = 0.65,
    anisotropy_strength: float | None = None,
    anisotropy_rotation: float = 0.0,
) -> int:
    use_rgba = alpha_mode in ("MASK", "BLEND")
    i_alb = len(images_png); images_png.append(png_bytes_from_img(albedo_img.convert("RGBA" if use_rgba else "RGB")))
    i_nrm = len(images_png); images_png.append(png_bytes_from_img(normal_img.convert("RGB")))
    i_mr = len(images_png); images_png.append(png_bytes_from_img(mr_img.convert("RGB")))
    m_idx = len(materials)
    mat: dict = {
        "name": name,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": i_alb},
            "metallicRoughnessTexture": {"index": i_mr},
            "baseColorFactor": base_color_factor if base_color_factor is not None else [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": metallic_factor,
            "roughnessFactor": 1.0,
        },
        "normalTexture": {"index": i_nrm, "scale": normal_scale},
        "occlusionTexture": {"index": i_mr, "strength": ao_strength},
    }
    if double_sided:
        mat["doubleSided"] = True
    if alpha_mode is not None:
        mat["alphaMode"] = alpha_mode
        if alpha_mode == "MASK" and alpha_cutoff is not None:
            mat["alphaCutoff"] = float(alpha_cutoff)
    exts: dict = {}
    if ior is not None:
        exts["KHR_materials_ior"] = {"ior": float(ior)}
    if transmission is not None and transmission > 0.0:
        exts["KHR_materials_transmission"] = {"transmissionFactor": float(transmission)}
    if volume_attenuation_color is not None:
        exts["KHR_materials_volume"] = {
            "thicknessFactor": float(volume_thickness),
            "attenuationColor": [float(c) for c in volume_attenuation_color[:3]],
            "attenuationDistance": float(volume_attenuation_distance if volume_attenuation_distance is not None else 1.5),
        }
    if dispersion is not None and dispersion > 0.0:
        exts["KHR_materials_dispersion"] = {"dispersion": float(dispersion)}
    if clearcoat is not None and clearcoat > 0.0:
        exts["KHR_materials_clearcoat"] = {
            "clearcoatFactor": float(clearcoat),
            "clearcoatRoughnessFactor": float(clearcoat_roughness),
        }
    if sheen_color is not None:
        exts["KHR_materials_sheen"] = {
            "sheenColorFactor": [float(c) for c in sheen_color[:3]],
            "sheenRoughnessFactor": float(sheen_roughness),
        }
    if anisotropy_strength is not None and anisotropy_strength > 0.0:
        exts["KHR_materials_anisotropy"] = {
            "anisotropyStrength": float(anisotropy_strength),
            "anisotropyRotation": float(anisotropy_rotation),
        }
    if exts:
        mat["extensions"] = exts
    materials.append(mat)
    return m_idx


def register_triplet_pack(
    materials: list[dict],
    images_png: list[bytes],
    pack_dir: Path,
    stem: str,
    *,
    name: str | None = None,
    metallic_factor: float = 0.0,
    normal_scale: float = 1.0,
    macro_sigma_px: float = 2.0,
    **pbr_kwargs,
) -> tuple[int, np.ndarray]:
    """Load a `*_albedo.png`/`*_normal.png`/`*_mr.png` triplet, register glTF material, and return `(mat_idx, h01)`."""
    alb = Image.open(pack_dir / f"{stem}_albedo.png").convert("RGB")
    nrm = Image.open(pack_dir / f"{stem}_normal.png").convert("RGB")
    mr = Image.open(pack_dir / f"{stem}_mr.png").convert("RGB")
    h01 = height_from_normal_gl(np.asarray(nrm, dtype=np.float32) / 255.0, macro_sigma_px=macro_sigma_px)
    m_idx = register_pbr_material(
        materials, images_png, name or stem, alb, nrm, mr,
        metallic_factor=metallic_factor, normal_scale=normal_scale, **pbr_kwargs,
    )
    return m_idx, h01


def register_studio_base_materials(materials: list[dict], images_png: list[bytes]) -> dict[str, int]:
    """Register calibrated neutral 18%-grey LookDev studio floor, walls, plinths, and chrome/grey/white balls."""
    s = 512
    g = np.full((s, s, 3), 130, dtype=np.uint8)
    for k in range(0, s, 64):
        g[k : k + 2, :] = 104
        g[:, k : k + 2] = 104
    g[:3, :] = 86; g[:, :3] = 86
    i_fl = len(images_png); images_png.append(png_bytes_from_img(Image.fromarray(g, mode="RGB")))
    m_floor = len(materials)
    materials.append({
        "name": "GreyboxFloorGrid",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": i_fl}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.82},
    })
    m_wall = len(materials)
    materials.append({"name": "GreyboxWall18", "pbrMetallicRoughness": {"baseColorFactor": [0.24, 0.245, 0.255, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88}})
    m_plinth = len(materials)
    materials.append({"name": "GreyboxPlinthDark", "pbrMetallicRoughness": {"baseColorFactor": [0.105, 0.110, 0.120, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.72}})
    m_chrome = len(materials)
    materials.append({"name": "CalibChrome", "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.93, 0.94, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.04}})
    m_white = len(materials)
    materials.append({"name": "CalibWhite", "pbrMetallicRoughness": {"baseColorFactor": [0.80, 0.80, 0.80, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}})
    m_grey = len(materials)
    materials.append({"name": "CalibGrey18", "pbrMetallicRoughness": {"baseColorFactor": [0.18, 0.18, 0.18, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.90}})
    m_cambium = len(materials)
    materials.append({"name": "InnerCambium", "pbrMetallicRoughness": {"baseColorFactor": [0.24, 0.17, 0.11, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.84}})
    return {
        "floor": m_floor, "wall": m_wall, "plinth": m_plinth,
        "chrome": m_chrome, "white": m_white, "grey": m_grey, "cambium": m_cambium,
    }


# ---------------------------------------------------------------------------
# Physically Grounded 3D Museum Studio Primitives
# ---------------------------------------------------------------------------

def add_box(mb: MeshBuilder, center: tuple[float, float, float], size: tuple[float, float, float], uv_scale: float = 1.0) -> None:
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    faces = [
        ((0, 0, 1),  [(-hx, -hy,  hz), ( hx, -hy,  hz), ( hx,  hy,  hz), (-hx,  hy,  hz)], (size[0], size[1])),
        ((0, 0, -1), [( hx, -hy, -hz), (-hx, -hy, -hz), (-hx,  hy, -hz), ( hx,  hy, -hz)], (size[0], size[1])),
        ((1, 0, 0),  [( hx, -hy,  hz), ( hx, -hy, -hz), ( hx,  hy, -hz), ( hx,  hy,  hz)], (size[2], size[1])),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy,  hz), (-hx,  hy,  hz), (-hx,  hy, -hz)], (size[2], size[1])),
        ((0, 1, 0),  [(-hx,  hy,  hz), ( hx,  hy,  hz), ( hx,  hy, -hz), (-hx,  hy, -hz)], (size[0], size[2])),
        ((0, -1, 0), [(-hx, -hy, -hz), ( hx, -hy, -hz), ( hx, -hy,  hz), (-hx, -hy,  hz)], (size[0], size[2])),
    ]
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    base = 0
    for n, corners, (uw, vh) in faces:
        for (x, y, z), (u, v) in zip(corners, [(0, 0), (uw * uv_scale, 0), (uw * uv_scale, vh * uv_scale), (0, vh * uv_scale)]):
            pos_l.append([cx + x, cy + y, cz + z]); nrm_l.append(list(n)); uv_l.append([u, v])
        idx_l.extend([base, base + 1, base + 2, base, base + 2, base + 3]); base += 4
    mb.add_chunk(np.asarray(pos_l, np.float32), np.asarray(nrm_l, np.float32), np.asarray(uv_l, np.float32), np.asarray(idx_l, np.uint32))


def add_sphere_collar(mb: MeshBuilder, base_center: tuple[float, float, float], r_outer: float, r_inner: float, height: float, n_seg: int = 48) -> None:
    cx, y0, cz = base_center
    y1 = y0 + height
    pos_l, idx_l = [], []
    stride = n_seg + 1
    for r, y in ((r_outer, y0), (r_outer, y1), (r_inner, y1), (r_inner, y0)):
        for i in range(stride):
            a = 2.0 * math.pi * (i / float(n_seg))
            pos_l.append([cx + r * math.cos(a), y, cz - r * math.sin(a)])
    for i in range(n_seg):
        o0, o1 = i, i + 1
        ot0, ot1 = stride + i, stride + i + 1
        it0, it1 = 2 * stride + i, 2 * stride + i + 1
        ib0, ib1 = 3 * stride + i, 3 * stride + i + 1
        idx_l.extend([o0, o1, ot0, o1, ot1, ot0, ot0, ot1, it0, ot1, it1, it0, it0, it1, ib0, it1, ib1, ib0])
    P = np.asarray(pos_l, np.float32); I = np.asarray(idx_l, np.uint32)
    mb.add_chunk(P, compute_smooth_normals(P, I), np.zeros((len(P), 2), np.float32), I)


def add_angled_easel_wedge(
    mb: MeshBuilder, base_center_x: float, base_y: float, slab_center_z: float,
    width: float, depth: float, tilt_x_deg: float, front_lift: float = 0.014,
) -> tuple[float, float]:
    ang = math.radians(tilt_x_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    half_d = depth * 0.5
    z_f, z_b = slab_center_z + half_d * ca, slab_center_z - half_d * ca
    y_f, y_b = base_y + front_lift, base_y + front_lift + depth * sa
    hx = width * 0.42
    prof = [(base_y, z_f), (base_y, z_b), (y_b, z_b), (y_f, z_f)]
    pos_l, nrm_l, idx_l = [], [], []
    base = 0
    def quad(pts, n):
        nonlocal base
        for p in pts:
            pos_l.append(list(p)); nrm_l.append(list(n))
        idx_l.extend([base, base + 1, base + 2, base, base + 2, base + 3]); base += 4
    xL, xR = base_center_x - hx, base_center_x + hx
    quad([(xL, prof[1][0], prof[1][1]), (xL, prof[0][0], prof[0][1]), (xL, prof[3][0], prof[3][1]), (xL, prof[2][0], prof[2][1])], (-1, 0, 0))
    quad([(xR, prof[0][0], prof[0][1]), (xR, prof[1][0], prof[1][1]), (xR, prof[2][0], prof[2][1]), (xR, prof[3][0], prof[3][1])], (1, 0, 0))
    quad([(xR, prof[1][0], prof[1][1]), (xL, prof[1][0], prof[1][1]), (xL, prof[2][0], prof[2][1]), (xR, prof[2][0], prof[2][1])], (0, 0, -1))
    quad([(xL, prof[0][0], prof[0][1]), (xR, prof[0][0], prof[0][1]), (xR, prof[3][0], prof[3][1]), (xL, prof[3][0], prof[3][1])], (0, 0, 1))
    quad([(xL, prof[3][0], prof[3][1]), (xR, prof[3][0], prof[3][1]), (xR, prof[2][0], prof[2][1]), (xL, prof[2][0], prof[2][1])], (0, ca, sa))
    quad([(xL, prof[1][0], prof[1][1]), (xR, prof[1][0], prof[1][1]), (xR, prof[0][0], prof[0][1]), (xL, prof[0][0], prof[0][1])], (0, -1, 0))
    P = np.asarray(pos_l, np.float32); N = np.asarray(nrm_l, np.float32); I = np.asarray(idx_l, np.uint32)
    mb.add_chunk(P, N, np.zeros((len(P), 2), np.float32), I)
    add_box(mb, (base_center_x, base_y + front_lift * 0.72, z_f + 0.012), (width * 0.92, front_lift * 1.44, 0.022))
    return 0.5 * (y_f + y_b), 0.5 * (z_f + z_b)


def add_displaced_cubesphere(
    mb: MeshBuilder, center: tuple[float, float, float], radius: float,
    height_01: np.ndarray, disp_m: float, n_sub: int = 64, uv_rep: float = 1.0,
) -> None:
    """Equal-area tangent-projected Cubesphere for isotropic materials (zero north-pole pinching!)."""
    s = np.tan(np.linspace(-0.25 * math.pi, 0.25 * math.pi, n_sub + 1, dtype=np.float32))
    S1, S2 = np.meshgrid(s, s)
    u_lin = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float32)
    U_grid, V_grid = np.meshgrid(u_lin, u_lin)
    faces = [
        ( S1, -S2,  np.ones_like(S1)),
        ( S1,  np.ones_like(S1),  S2),
        (-S1, -S2, -np.ones_like(S1)),
        ( S1, -np.ones_like(S1), -S2),
        ( np.ones_like(S1), -S2, -S1),
        (-np.ones_like(S1), -S2,  S1),
    ]
    cols = n_sub + 1
    jj, ii = np.meshgrid(np.arange(n_sub, dtype=np.uint32), np.arange(n_sub, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii; b = a + 1; c = (jj + 1) * cols + ii; d = c + 1
    face_idx = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    all_dir, all_uv, all_h, all_idx = [], [], [], []
    v_off = 0
    for fx, fy, fz in faces:
        D = np.stack([fx, fy, fz], axis=-1)
        D /= np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-8)
        UV = np.stack([U_grid * uv_rep, V_grid * uv_rep], axis=-1)
        h = sample_bilinear_periodic(height_01, UV[..., 0], UV[..., 1])
        all_dir.append(D.reshape(-1, 3).astype(np.float32))
        all_uv.append(UV.reshape(-1, 2).astype(np.float32))
        all_h.append(h.reshape(-1).astype(np.float32))
        all_idx.append(face_idx + np.uint32(v_off))
        v_off += cols * cols
    D_all = np.concatenate(all_dir, axis=0)
    UV_all = np.concatenate(all_uv, axis=0)
    H_all = np.concatenate(all_h, axis=0)
    I_all = np.concatenate(all_idx, axis=0)
    keys = np.round(D_all * 10000.0).astype(np.int64)
    key_1d = keys[:, 0] * 1000003 * 1000003 + keys[:, 1] * 1000003 + keys[:, 2]
    _uniq, inv, cnts = np.unique(key_1d, return_inverse=True, return_counts=True)
    h_sum = np.zeros(len(cnts), dtype=np.float32); np.add.at(h_sum, inv, H_all)
    H_welded = (h_sum / cnts.astype(np.float32))[inv]
    r_all = radius + (H_welded - 0.5) * disp_m
    cx, cy, cz = center
    P_all = np.stack([cx + r_all * D_all[:, 0], cy + r_all * D_all[:, 1], cz + r_all * D_all[:, 2]], axis=-1).astype(np.float32)
    N_raw = compute_smooth_normals(P_all, I_all)
    nx_s = np.zeros(len(cnts), np.float32); ny_s = np.zeros(len(cnts), np.float32); nz_s = np.zeros(len(cnts), np.float32)
    np.add.at(nx_s, inv, N_raw[:, 0]); np.add.at(ny_s, inv, N_raw[:, 1]); np.add.at(nz_s, inv, N_raw[:, 2])
    N_w = np.stack([nx_s[inv], ny_s[inv], nz_s[inv]], axis=-1)
    N_w /= np.maximum(np.linalg.norm(N_w, axis=-1, keepdims=True), 1e-8)
    mb.add_chunk(P_all, N_w.astype(np.float32), UV_all, I_all)


def add_displaced_sphere(
    mb: MeshBuilder, center: tuple[float, float, float], radius: float,
    height_01: np.ndarray | None = None, disp_m: float = 0.0,
    nu: int = 160, nv: int = 80, u_rep: float = 2.0, v_rep: float = 1.0,
) -> None:
    """Seam-welded equatorial UV sphere (zero diagonal face-corner kinks for directional ripples/strata/brick!)."""
    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    U, V = np.meshgrid(us, vs)
    phi = U * (2.0 * np.pi)
    theta = V * np.pi
    st, ct = np.sin(theta), np.cos(theta)
    dx, dy, dz = st * np.cos(phi), ct, -st * np.sin(phi)
    r_grid = np.full_like(U, radius, dtype=np.float32)
    if height_01 is not None and disp_m > 0.0:
        h = sample_bilinear_periodic(height_01, U * u_rep, V * v_rep)
        pole_fade = np.power(np.clip(st, 0.0, 1.0), 0.55)
        r_grid = radius + (h - 0.5) * disp_m * pole_fade
        r_grid[:, -1] = r_grid[:, 0]
    cx, cy, cz = center
    P = np.stack([cx + r_grid * dx, cy + r_grid * dy, cz + r_grid * dz], axis=-1).reshape(-1, 3).astype(np.float32)
    UV = np.stack([U * u_rep, V * v_rep], axis=-1).reshape(-1, 2).astype(np.float32)
    cols = nu + 1
    jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii; b = a + 1; c = (jj + 1) * cols + ii; d = c + 1
    I = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    N = compute_smooth_normals(P, I).reshape(nv + 1, nu + 1, 3)
    sn = N[:, 0] + N[:, -1]; sn /= np.maximum(np.linalg.norm(sn, axis=-1, keepdims=True), 1e-8)
    N[:, 0] = sn; N[:, -1] = sn
    mb.add_chunk(P, N.reshape(-1, 3).astype(np.float32), UV, I)


def add_easel_mounted_slab(
    mb_mat: MeshBuilder, mb_easel: MeshBuilder,
    center_x: float, base_y: float, center_z: float,
    width: float, depth: float, thickness: float,
    height_01: np.ndarray, disp_m: float,
    tilt_x_deg: float = 24.0, nx: int = 128, ny: int = 128,
    uv_rep: float = 1.0, uv_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    mid_y, mid_z = add_angled_easel_wedge(mb_easel, center_x, base_y, center_z, width, depth, tilt_x_deg)
    ang = math.radians(tilt_x_deg); ca, sa = math.cos(ang), math.sin(ang)
    slab_ctr = (center_x, mid_y + (thickness * 0.5) * ca, mid_z + (thickness * 0.5) * sa)
    xs = np.linspace(-0.5 * width, 0.5 * width, nx + 1, dtype=np.float32)
    zs = np.linspace(-0.5 * depth, 0.5 * depth, ny + 1, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    U = (X / width + 0.5) * uv_rep + uv_offset[0]
    V = (Z / depth + 0.5) * uv_rep + uv_offset[1]
    h = sample_bilinear_periodic(height_01, U, V)
    ex = np.clip(np.minimum(X + 0.5 * width, 0.5 * width - X) / (0.045 * width), 0.0, 1.0)
    ez = np.clip(np.minimum(Z + 0.5 * depth, 0.5 * depth - Z) / (0.045 * depth), 0.0, 1.0)
    Y = (0.5 * thickness) + (h - 0.35) * disp_m * np.minimum(ex, ez)
    P_top = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    UV_top = np.stack([U, V], axis=-1).reshape(-1, 2).astype(np.float32)
    cols = nx + 1
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.uint32), np.arange(nx, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii; b = a + 1; c = (jj + 1) * cols + ii; d = c + 1
    I_top = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    N_top = compute_smooth_normals(P_top, I_top)
    y_bot = -0.5 * thickness
    side_pos, side_nrm, side_uv, side_idx = [], [], [], []
    base = 0
    top_grid = P_top.reshape(ny + 1, nx + 1, 3)
    def add_side(edge_top, face_n, edge_len):
        nonlocal base
        k = len(edge_top); bot = edge_top.copy(); bot[:, 1] = y_bot
        s_u = np.linspace(0.0, edge_len / width * uv_rep, k, dtype=np.float32)
        v_top = ((edge_top[:, 1] - y_bot) / width * uv_rep).astype(np.float32)
        side_pos.append(np.concatenate([edge_top, bot], axis=0))
        side_nrm.append(np.tile(np.asarray(face_n, np.float32), (2 * k, 1)))
        side_uv.append(np.concatenate([np.stack([s_u, v_top], -1), np.stack([s_u, np.zeros_like(s_u)], -1)], axis=0))
        for i in range(k - 1):
            side_idx.extend([base + i, base + k + i, base + i + 1, base + i + 1, base + k + i, base + k + i + 1])
        base += 2 * k
    add_side(top_grid[-1, :, :], (0, 0, 1), width)
    add_side(top_grid[0, ::-1, :], (0, 0, -1), width)
    add_side(top_grid[::-1, -1, :], (1, 0, 0), depth)
    add_side(top_grid[:, 0, :], (-1, 0, 0), depth)
    P_all = np.concatenate([P_top, np.concatenate(side_pos)], axis=0).astype(np.float32)
    N_all = np.concatenate([N_top, np.concatenate(side_nrm)], axis=0).astype(np.float32)
    UV_all = np.concatenate([UV_top, np.concatenate(side_uv)], axis=0).astype(np.float32)
    I_all = np.concatenate([I_top, np.asarray(side_idx, np.uint32) + np.uint32(len(P_top))], axis=0)
    def rot_x(arr):
        out = arr.copy(); out[:, 1] = arr[:, 1] * ca - arr[:, 2] * sa; out[:, 2] = arr[:, 1] * sa + arr[:, 2] * ca
        return out
    mb_mat.add_chunk(rot_x(P_all) + np.asarray(slab_ctr, np.float32)[None, :], rot_x(N_all), UV_all, I_all)


def add_cutaway_heightfield(
    mb_top: MeshBuilder, mb_skirt: MeshBuilder,
    center: tuple[float, float, float], width: float, depth: float, base_y: float, Z_m: np.ndarray,
) -> None:
    ny_g, nx_g = Z_m.shape
    cx, _, cz = center
    xs = np.linspace(-0.5 * width, 0.5 * width, nx_g, dtype=np.float32)
    zs = np.linspace(-0.5 * depth, 0.5 * depth, ny_g, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    Y = base_y + Z_m.astype(np.float32)
    P_grid = np.stack([cx + X, Y, cz + Z], axis=-1).astype(np.float32)
    P = P_grid.reshape(-1, 3)
    UV = np.stack([(X / width + 0.5), (Z / depth + 0.5)], axis=-1).reshape(-1, 2).astype(np.float32)
    jj, ii = np.meshgrid(np.arange(ny_g - 1, dtype=np.uint32), np.arange(nx_g - 1, dtype=np.uint32), indexing="ij")
    a = jj * nx_g + ii; b = a + 1; c = (jj + 1) * nx_g + ii; d = c + 1
    I = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    mb_top.add_chunk(P, compute_smooth_normals(P, I), UV, I)
    sk_p, sk_n, sk_i = [], [], []
    sb = 0
    for edge, nrm_v in (
        (P_grid[-1, :, :], (0, 0, 1)), (P_grid[0, ::-1, :], (0, 0, -1)),
        (P_grid[::-1, -1, :], (1, 0, 0)), (P_grid[:, 0, :], (-1, 0, 0)),
    ):
        k = len(edge); bot = edge.copy(); bot[:, 1] = base_y - 0.02
        sk_p.append(np.concatenate([edge, bot], axis=0))
        sk_n.append(np.tile(np.asarray(nrm_v, np.float32), (2 * k, 1)))
        for i in range(k - 1):
            sk_i.extend([sb + i, sb + k + i, sb + i + 1, sb + i + 1, sb + k + i, sb + k + i + 1])
        sb += 2 * k
    Ps = np.concatenate(sk_p, axis=0).astype(np.float32)
    mb_skirt.add_chunk(Ps, np.concatenate(sk_n, axis=0).astype(np.float32), np.zeros((len(Ps), 2), np.float32), np.asarray(sk_i, np.uint32))


def add_greybox_bay_architecture(
    mb_floor: MeshBuilder, mb_wall: MeshBuilder, mb_chrome: MeshBuilder, mb_white: MeshBuilder, mb_grey: MeshBuilder,
    bx: float, bz: float, width: float = 20.0, depth: float = 16.0, with_cal_spheres: bool = True,
) -> None:
    add_box(mb_floor, (bx, -0.05, bz), (width, 0.10, depth), uv_scale=1.0)
    add_box(mb_wall, (bx, 0.25, bz - depth * 0.5 + 0.14), (width, 0.50, 0.28), uv_scale=0.5)
    add_box(mb_wall, (bx - width * 0.36, 0.50, bz - depth * 0.5 + 0.55), (0.36, 1.00, 0.36), uv_scale=0.5)
    add_box(mb_wall, (bx + width * 0.36, 1.00, bz - depth * 0.5 + 0.55), (0.48, 2.00, 0.48), uv_scale=0.5)
    if with_cal_spheres:
        cx0, cz0 = bx - width * 0.25, bz + 2.35
        add_box(mb_wall, (cx0, 0.12, cz0), (0.96, 0.24, 0.36), uv_scale=0.5)
        add_displaced_sphere(mb_chrome, (cx0 - 0.30, 0.24 + 0.095, cz0), 0.095, nu=48, nv=24)
        add_displaced_sphere(mb_grey,   (cx0 + 0.00, 0.24 + 0.095, cz0), 0.095, nu=48, nv=24)
        add_displaced_sphere(mb_white,  (cx0 + 0.30, 0.24 + 0.095, cz0), 0.095, nu=48, nv=24)


def add_curved_arch_swatch(
    mb_mat: MeshBuilder,
    mb_cradle: MeshBuilder,
    center: tuple[float, float, float],
    radius: float,
    height: float,
    thickness: float,
    height_01: np.ndarray,
    disp_m: float,
    *,
    arc_deg: float = 128.0,
    nu: int = 128,
    nv: int = 96,
    u_rep: float = 1.25,
    v_rep: float = 1.0,
) -> None:
    """Pole-free curved architectural cylindrical arch swatch for directional masonry, roof tiles, clapboard & fabrics.

    Eliminates equatorial sphere north-pole pinching while preserving full curved grazing-to-frontal highlight sweep!
    """
    cx, y0, cz = center
    # Solid dark cradle plinth sitting flush on plinth cap
    arc_rad = math.radians(arc_deg)
    half_arc = 0.5 * arc_rad
    chord_w = 2.0 * radius * math.sin(half_arc)
    add_box(mb_cradle, (cx, y0 + 0.015, cz + 0.04), (chord_w * 0.94, 0.030, radius * 0.65))
    y_bot = y0 + 0.028

    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    U, V = np.meshgrid(us, vs)
    # Sweep from -half_arc to +half_arc centered around +Z facing camera
    phi = (U - 0.5) * arc_rad
    cz_axis = cz - radius * 0.58

    h = sample_bilinear_periodic(height_01, U * u_rep, (1.0 - V) * v_rep)
    eu = np.clip(np.minimum(U, 1.0 - U) / 0.04, 0.0, 1.0)
    ev = np.clip(np.minimum(V, 1.0 - V) / 0.04, 0.0, 1.0)
    r_out = radius + (h - 0.40) * disp_m * np.minimum(eu, ev)
    r_in = np.full_like(r_out, radius - thickness)

    def _cyl_pts(r_arr: np.ndarray) -> np.ndarray:
        x = cx + r_arr * np.sin(phi)
        y = y_bot + V * height
        z = cz_axis + r_arr * np.cos(phi)
        return np.stack([x, y, z], axis=-1).astype(np.float32)

    P_out_g = _cyl_pts(r_out)
    P_in_g = _cyl_pts(r_in)
    cols = nu + 1
    jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii; b = a + 1; c = (jj + 1) * cols + ii; d = c + 1
    I_out = np.concatenate([np.stack([a, b, c], axis=-1).reshape(-1, 3), np.stack([b, d, c], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
    I_in = np.concatenate([np.stack([a, c, b], axis=-1).reshape(-1, 3), np.stack([b, c, d], axis=-1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)

    P_out = P_out_g.reshape(-1, 3)
    N_out = compute_smooth_normals(P_out, I_out)
    UV_out = np.stack([U * u_rep, (1.0 - V) * v_rep], axis=-1).reshape(-1, 2).astype(np.float32)
    mb_mat.add_chunk(P_out, N_out, UV_out, I_out)

    # Back wall & solid thickness rim strips (top, bottom, left, right) on cradle material for watertight silhouette
    P_in = P_in_g.reshape(-1, 3)
    mb_cradle.add_chunk(P_in, compute_smooth_normals(P_in, I_in), np.zeros((len(P_in), 2), np.float32), I_in)
    for edge_o, edge_i, flip in (
        (P_out_g[-1, :, :], P_in_g[-1, :, :], False),   # top rim
        (P_out_g[0, :, :],  P_in_g[0, :, :],  True),    # bottom rim
        (P_out_g[:, 0, :],  P_in_g[:, 0, :],  False),   # left rim
        (P_out_g[:, -1, :], P_in_g[:, -1, :], True),    # right rim
    ):
        k = len(edge_o)
        Pr = np.concatenate([edge_o, edge_i], axis=0).astype(np.float32)
        Ir = []
        for idx_k in range(k - 1):
            if not flip:
                Ir.extend([idx_k, idx_k + 1, k + idx_k, idx_k + 1, k + idx_k + 1, k + idx_k])
            else:
                Ir.extend([idx_k, k + idx_k, idx_k + 1, idx_k + 1, k + idx_k, k + idx_k + 1])
        Ir_a = np.asarray(Ir, np.uint32)
        mb_cradle.add_chunk(Pr, compute_smooth_normals(Pr, Ir_a), np.zeros((len(Pr), 2), np.float32), Ir_a)


def add_plinth_station(
    builders: list[MeshBuilder],
    mb_plinth: MeshBuilder,
    mb_wall: MeshBuilder,
    mat_idx: int,
    name: str,
    h01: np.ndarray,
    px: float,
    pz: float,
    *,
    riser_h: float = 0.0,
    disp_m: float = 0.004,
    sphere_mode: str = "cubesphere",  # cubesphere (isotropic) | equatorial (sand/strata) | arch (pole-free masonry/tiles/fabric)
) -> tuple[float, float, float]:
    """Build a complete museum LookDev station (plinth + cap + collared sphere/arch + easel slab). Returns focal target XYZ."""
    plinth_h = 0.36
    top_y = riser_h + plinth_h
    add_box(mb_plinth, (px, riser_h + plinth_h * 0.5, pz), (1.30, plinth_h, 0.94))
    add_box(mb_wall, (px, top_y + 0.015, pz), (1.24, 0.03, 0.88))
    y0 = top_y + 0.03

    sph_x, sph_r = px - 0.31, 0.22
    slb_x, slb_w = px + 0.27, 0.40
    mb_s = MeshBuilder(f"{name}_Sph", mat_idx)
    if sphere_mode == "arch":
        add_curved_arch_swatch(
            mb_s, mb_plinth, (sph_x, y0, pz - 0.02),
            radius=0.26, height=0.41, thickness=0.034, height_01=h01, disp_m=disp_m,
            arc_deg=124.0, nu=128, nv=96, u_rep=1.2, v_rep=1.0,
        )
    else:
        add_sphere_collar(mb_plinth, (sph_x, y0, pz - 0.02), r_outer=0.145, r_inner=0.115, height=0.028)
        if sphere_mode == "equatorial":
            add_displaced_sphere(mb_s, (sph_x, y0 + sph_r + 0.008, pz - 0.02), sph_r, h01, disp_m=disp_m, nu=160, nv=80, u_rep=2.0, v_rep=1.0)
        else:
            add_displaced_cubesphere(mb_s, (sph_x, y0 + sph_r + 0.008, pz - 0.02), sph_r, h01, disp_m=disp_m, n_sub=64, uv_rep=1.0)
    builders.append(mb_s)

    mb_b = MeshBuilder(f"{name}_Slb", mat_idx)
    add_easel_mounted_slab(mb_b, mb_plinth, slb_x, y0, pz + 0.03, slb_w, slb_w, 0.044, h01, disp_m=disp_m, tilt_x_deg=24.0, nx=128, ny=128)
    builders.append(mb_b)
    return (px - 0.01, y0 + 0.22, pz)


# ---------------------------------------------------------------------------
# Vulkan 1.3 RT Lighting Rigs, Daemon Pass & Contact Sheet Renderer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LightingRig:
    key: str
    label: str
    sun_dir: str
    sun_intensity: float
    sun_color: str
    cloud_cover: float
    sky_exposure: float
    exp_comp: float


LIGHTING_RIGS: dict[str, LightingRig] = {
    "noon":     LightingRig("noon",     "High Noon Daylight (58 deg)",  "0.38,0.85,0.36",   105000.0, "1.00,0.98,0.95", 0.12, 1.25, 0.25),
    "raking":   LightingRig("raking",   "Low Raking Gold (14 deg L)",   "-0.90,0.24,0.36",   94000.0, "1.00,0.66,0.35", 0.14, 0.90, 0.50),
    "overcast": LightingRig("overcast", "Cool Overcast Studio Sky",     "0.20,0.82,0.54",    14000.0, "0.84,0.91,1.00", 0.90, 2.75, 1.85),
    "rim":      LightingRig("rim",      "Grazing Backlit Rim (14 deg)", "0.68,0.24,-0.69",   86000.0, "0.78,0.87,1.00", 0.20, 0.92, 0.85),
}


def run_daemon_pass(
    exe: Path,
    glb_path: Path,
    rig: LightingRig,
    shots: list[tuple[str, tuple[float, float, float], tuple[float, float, float], float, Path, int, str | None]],
    width: int = 1280,
    height: int = 720,
) -> None:
    if not shots:
        return
    t0 = time.perf_counter()
    lines: list[str] = []
    for _name, pos, tgt, focal, out_p, spp, weather_cmd in shots:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if weather_cmd is not None:
            lines.append(weather_cmd)
        lines.append(f"cam {pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f} {tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f} {focal:.1f}")
        lines.append(f"png {out_p} {spp}")
        if weather_cmd is not None:
            lines.append("weather 0 0 0")
    lines.append("quit")
    cmd = [
        str(exe), "--daemon", "--gltf", str(glb_path),
        "--width", str(width), "--height", str(height),
        "--sun-dir", rig.sun_dir, "--sun-intensity", str(rig.sun_intensity),
        "--sun-color", rig.sun_color, "--cloud-cover", str(rig.cloud_cover),
        "--sky-exposure", str(rig.sky_exposure), "--exp-comp", str(rig.exp_comp),
    ]
    proc = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, cwd=str(exe.parent))
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise RuntimeError(f"Daemon pass '{rig.key}' failed (exit {proc.returncode})")
    missing = [str(s[4]) for s in shots if not s[4].is_file() or s[4].stat().st_size < 4096]
    if missing:
        raise RuntimeError(f"Daemon pass '{rig.key}' missed outputs: {missing}")
    print(f"  [RT Pass '{rig.key}'] Captured {len(shots)} shots ({width}x{height}) in {time.perf_counter() - t0:.2f}s")


def save_lookdev_sheet(
    panels: list[tuple[str, Path | Image.Image]],
    out_path: Path,
    cols: int,
    tile_size: tuple[int, int],
    banner: str,
) -> Path:
    rows = math.ceil(len(panels) / cols)
    tw, th = tile_size
    pad, lbl_h, ban_h = 10, 28, 40
    W = cols * tw + (cols + 1) * pad
    H = ban_h + rows * (th + lbl_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font_b = ImageFont.truetype("segoeui.ttf", 18)
        font_l = ImageFont.truetype("segoeui.ttf", 14)
    except OSError:
        font_b = ImageFont.load_default()
        font_l = ImageFont.load_default()
    draw.rectangle([0, 0, W, ban_h], fill=(24, 27, 33))
    draw.text((pad + 4, 9), banner.replace("\u2014", "-").replace("\u2013", "-"), fill=(235, 240, 248), font=font_b)
    for idx, (label, src) in enumerate(panels):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = ban_h + pad + r * (th + lbl_h + pad)
        draw.rectangle([x, y, x + tw, y + lbl_h], fill=(28, 32, 39))
        draw.text((x + 8, y + 5), label.replace("\u2014", "-").replace("\u2013", "-"), fill=(224, 232, 242), font=font_l)
        im = src.convert("RGB") if isinstance(src, Image.Image) else Image.open(src).convert("RGB")
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[Sheet] Saved {out_path} ({W}x{H})")
    return out_path
