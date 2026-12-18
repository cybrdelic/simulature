"""Example 10 — 3D Greybox Studio LookDev Gallery (Vulkan 1.3 Hardware Ray Tracing).

Synthesizes all Phase G first-principles Simulature physics assets inside a neutral
18%-grey 4-bay museum lookdev studio (.glb) with physically grounded supports (recessed
sphere rings, solid angled slab easels, curved bark cradles, and watertight cutaway
dioramas — zero clipping, zero floating, zero cropped close-ups!):
  - Bay 1 (0, 0):       6 Architectural Matter simulators (high-tessellation spheres + easel slabs)
  - Bay 2 (240, 0):     5 Species-True displaced 3D bark trunks + cradled curved bark peels, and
                        3 Volumetric 3D solid timber blocks (exact corner-matched flat/quarter/end)
                        + true 3D trunk-carved turned wooden spheres
  - Bay 3 (0, 240):     2 3D-displaced climate-weathered substrates (Sierra mossy stone + coastal salt
                        terracotta stucco), cutaway Mei-Decaudin-Hu hydraulic eroded terrain diorama
                        with 1024^2 alpine granite/water PBR, and cutaway 256^2 Bekker-Wong chevron-lug
                        tire-rut diorama with 1024^2 granular wet-mud PBR
  - Bay 4 (240, 240):   Palubicki-Runions 4-species Space-Colonization trees in neutral greybox courtyard

Packs the campus in a clean CUDA subprocess, then renders 36 crisp 1280x720 Vulkan 1.3 Hardware RT
shots via cybrvybe_engine --daemon -> 7 high-DPI LookDev contact sheets.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent
OUT_DIR = EXAMPLES_DIR / "out" / "greybox_3d"

if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

# Bay origins spaced 240 m apart so zero distant geometry ever enters another bay's horizon
BAY1 = (0.0, 0.0)
BAY2 = (240.0, 0.0)
BAY3 = (0.0, 240.0)
BAY4 = (240.0, 240.0)


# ---------------------------------------------------------------------------
# Engine Discovery (zero hardcoded user paths)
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
# Minimal Self-Contained Mesh Builder & Binary glTF 2.0 (.glb) Serializer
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
    v0 = pos[tri[:, 0]]
    v1 = pos[tri[:, 1]]
    v2 = pos[tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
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
        acc_n = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(N), "type": "VEC3"})
        acc_u = len(accessors)
        accessors.append({"bufferView": bv_u, "componentType": 5126, "count": len(U), "type": "VEC2"})
        acc_c = len(accessors)
        accessors.append({"bufferView": bv_c, "componentType": 5126, "count": len(C), "type": "VEC4"})
        acc_i = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5125, "count": len(I), "type": "SCALAR"})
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
        gltf_nodes.append({"mesh": m_idx, "translation": trans, "rotation": rot, "scale": [scl, scl, scl]})
        inst_eff += proto_tris[proto_i]

    gltf = {
        "asset": {"version": "2.0", "generator": "Simulature Phase-G 3D Greybox LookDev Campus"},
        "scene": 0,
        "scenes": [{"name": "GreyboxLookDevCampus", "nodes": list(range(len(gltf_nodes)))}],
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
        f"{len(gltf_meshes)} BLAS, {len(gltf_nodes)} nodes, {unique_tris:,} unique tris, "
        f"{unique_tris + inst_eff:,} effective RT tris)"
    )


# ---------------------------------------------------------------------------
# Height Integration, Macro Low-Pass & Physically Grounded 3D Geometry
# ---------------------------------------------------------------------------

def smooth_periodic_2d(grid: np.ndarray, sigma_px: float) -> np.ndarray:
    """Periodic FFT Gaussian low-pass separating smooth macro vertex displacement from razor-sharp normal maps."""
    if sigma_px <= 0.05:
        return grid.astype(np.float32)
    H, W = grid.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    k2 = fx * fx + fy * fy
    filt = np.exp(-2.0 * (np.pi ** 2) * k2 * (sigma_px ** 2))
    return np.fft.irfft2(np.fft.rfft2(grid.astype(np.float32)) * filt, s=(H, W)).astype(np.float32)


def height_from_normal_gl(normal_rgb: np.ndarray, macro_sigma_px: float = 1.8) -> np.ndarray:
    """Periodic Frankot-Chellappa 2D FFT normal integration + optional macro vertex smoothing -> [0, 1]."""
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
    nx = -gx * strength
    ny = +gy * strength
    nz = np.ones_like(h, dtype=np.float32)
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


def add_box(
    mb: MeshBuilder,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    uv_scale: float = 1.0,
) -> None:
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
            pos_l.append([cx + x, cy + y, cz + z])
            nrm_l.append(list(n))
            uv_l.append([u, v])
        idx_l.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4
    mb.add_chunk(
        np.asarray(pos_l, dtype=np.float32),
        np.asarray(nrm_l, dtype=np.float32),
        np.asarray(uv_l, dtype=np.float32),
        np.asarray(idx_l, dtype=np.uint32),
    )


def add_sphere_collar(
    mb: MeshBuilder,
    base_center: tuple[float, float, float],
    r_outer: float,
    r_inner: float,
    height: float,
    n_seg: int = 48,
) -> None:
    """Machined cylindrical dark-slate recessed collar seat so every LookDev sphere rests physically grounded."""
    cx, y0, cz = base_center
    y1 = y0 + height
    pos_l, idx_l = [], []
    # 4 rings: outer-bot (0..n), outer-top (n+1..2n+1), inner-top (2n+2..3n+2), inner-bot (3n+3..4n+3)
    stride = n_seg + 1
    for r, y in ((r_outer, y0), (r_outer, y1), (r_inner, y1), (r_inner, y0)):
        for i in range(stride):
            a = 2.0 * math.pi * (i / float(n_seg))
            pos_l.append([cx + r * math.cos(a), y, cz - r * math.sin(a)])
    for i in range(n_seg):
        # Outer wall
        o0, o1 = i, i + 1
        ot0, ot1 = stride + i, stride + i + 1
        it0, it1 = 2 * stride + i, 2 * stride + i + 1
        ib0, ib1 = 3 * stride + i, 3 * stride + i + 1
        idx_l.extend([o0, o1, ot0, o1, ot1, ot0])
        # Top annular rim
        idx_l.extend([ot0, ot1, it0, ot1, it1, it0])
        # Inner wall
        idx_l.extend([it0, it1, ib0, it1, ib1, ib0])
    P = np.asarray(pos_l, dtype=np.float32)
    I = np.asarray(idx_l, dtype=np.uint32)
    N = compute_smooth_normals(P, I)
    mb.add_chunk(P, N, np.zeros((len(P), 2), dtype=np.float32), I)


def add_angled_easel_wedge(
    mb: MeshBuilder,
    base_center_x: float,
    base_y: float,
    slab_center_z: float,
    width: float,
    depth: float,
    tilt_x_deg: float,
    front_lift: float = 0.014,
) -> tuple[float, float]:
    """Solid dark-slate architectural easel wedge resting 100% flush on `base_y` supporting a tilted slab.

    Returns (slab_center_y, slab_center_z) computed analytically so the slab back/bottom rests strictly ON the easel!
    """
    ang = math.radians(tilt_x_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    # Local slab bottom sits on the wedge top slope: front edge at z_f, back edge at z_b
    half_d = depth * 0.5
    # Bottom-front corner of slab rests at (y = base_y + front_lift, z = slab_center_z + half_d * ca)
    # Bottom-back  corner of slab rests at (y = base_y + front_lift + depth * sa, z = slab_center_z - half_d * ca)
    z_f = slab_center_z + half_d * ca
    z_b = slab_center_z - half_d * ca
    y_f = base_y + front_lift
    y_b = base_y + front_lift + depth * sa

    # Solid triangular-trapezoid wedge slightly inset from slab width so it reads as a crisp architectural stand
    w_w = width * 0.84
    hx = w_w * 0.5
    # 6 vertices of prism (left/right x 3 profile points: front-bot, back-bot, back-top, front-top)
    prof = [
        (base_y, z_f),   # 0: front-bot
        (base_y, z_b),   # 1: back-bot
        (y_b,    z_b),   # 2: back-top
        (y_f,    z_f),   # 3: front-top
    ]
    pos_l, nrm_l, idx_l = [], [], []
    base = 0

    def quad(pts: list[tuple[float, float, float]], n: tuple[float, float, float]) -> None:
        nonlocal base
        for p in pts:
            pos_l.append(list(p))
            nrm_l.append(list(n))
        idx_l.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4

    xL, xR = base_center_x - hx, base_center_x + hx
    # Left (-X), Right (+X), Back (-Z), Front (+Z), Top sloped, Bottom (-Y)
    quad([(xL, prof[1][0], prof[1][1]), (xL, prof[0][0], prof[0][1]), (xL, prof[3][0], prof[3][1]), (xL, prof[2][0], prof[2][1])], (-1, 0, 0))
    quad([(xR, prof[0][0], prof[0][1]), (xR, prof[1][0], prof[1][1]), (xR, prof[2][0], prof[2][1]), (xR, prof[3][0], prof[3][1])], (1, 0, 0))
    quad([(xR, prof[1][0], prof[1][1]), (xL, prof[1][0], prof[1][1]), (xL, prof[2][0], prof[2][1]), (xR, prof[2][0], prof[2][1])], (0, 0, -1))
    quad([(xL, prof[0][0], prof[0][1]), (xR, prof[0][0], prof[0][1]), (xR, prof[3][0], prof[3][1]), (xL, prof[3][0], prof[3][1])], (0, 0, 1))
    quad([(xL, prof[3][0], prof[3][1]), (xR, prof[3][0], prof[3][1]), (xR, prof[2][0], prof[2][1]), (xL, prof[2][0], prof[2][1])], (0, ca, sa))
    quad([(xL, prof[1][0], prof[1][1]), (xR, prof[1][0], prof[1][1]), (xR, prof[0][0], prof[0][1]), (xL, prof[0][0], prof[0][1])], (0, -1, 0))

    P = np.asarray(pos_l, dtype=np.float32)
    N = np.asarray(nrm_l, dtype=np.float32)
    I = np.asarray(idx_l, dtype=np.uint32)
    mb.add_chunk(P, N, np.zeros((len(P), 2), dtype=np.float32), I)

    # Small clean front catch-lip cleat resting flush on base_y holding the slab's bottom edge
    add_box(mb, (base_center_x, base_y + front_lift * 0.72, z_f + 0.012), (width * 0.92, front_lift * 1.44, 0.022))

    # Midpoint of sloped easel surface = bottom-center of slab
    mid_y = 0.5 * (y_f + y_b)
    mid_z = 0.5 * (z_f + z_b)
    return mid_y, mid_z


def add_displaced_cubesphere(
    mb: MeshBuilder,
    center: tuple[float, float, float],
    radius: float,
    height_01: np.ndarray,
    disp_m: float,
    n_sub: int = 72,
    uv_rep: float = 1.0,
) -> None:
    """Equal-area tangent-projected Cubesphere with watertight welded macro displacement (ZERO pole pinching!)."""
    # Exact Everitt / tangent-angle equal-area mapping eliminates corner stretching while keeping 1:1 texel density!
    s = np.tan(np.linspace(-0.25 * math.pi, 0.25 * math.pi, n_sub + 1, dtype=np.float32))
    S1, S2 = np.meshgrid(s, s)  # S1 = col (u: -1..+1), S2 = row (v: -1..+1)
    u_lin = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float32)
    U_grid, V_grid = np.meshgrid(u_lin, u_lin)

    # 6 outward-wound faces whose +Z/+Y/-Z and +Z/+X/-X shared edges align periodically (u=0 == u=1, v=0 == v=1)
    # Each entry: (X, Y, Z) on unit cube before normalization, with (col=u, row=v) giving CCW outward winding via [a, c, b]
    faces = [
        # +Z front: col=+X, row=-Y -> (c-a)=(0,-dy,0) x (b-a)=(+dx,0,0) = (0,0,+dx*dy) = +Z!
        ( S1, -S2,  np.ones_like(S1)),
        # +Y top:   col=+X, row=+Z -> (c-a)=(0,0,+dz) x (b-a)=(+dx,0,0) = (0,+dx*dz,0) = +Y!
        ( S1,  np.ones_like(S1),  S2),
        # -Z back:  col=-X, row=-Y -> (c-a)=(0,-dy,0) x (b-a)=(-dx,0,0) = (0,0,-dx*dy) = -Z!
        (-S1, -S2, -np.ones_like(S1)),
        # -Y bot:   col=+X, row=-Z -> (c-a)=(0,0,-dz) x (b-a)=(+dx,0,0) = (0,-dx*dz,0) = -Y!
        ( S1, -np.ones_like(S1), -S2),
        # +X right: col=-Z, row=-Y -> (c-a)=(0,-dy,0) x (b-a)=(0,0,-dz) = (+dy*dz,0,0) = +X!
        ( np.ones_like(S1), -S2, -S1),
        # -X left:  col=+Z, row=-Y -> (c-a)=(0,-dy,0) x (b-a)=(0,0,+dz) = (-dy*dz,0,0) = -X!
        (-np.ones_like(S1), -S2,  S1),
    ]

    cols = n_sub + 1
    jj, ii = np.meshgrid(np.arange(n_sub, dtype=np.uint32), np.arange(n_sub, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii
    b = a + 1
    c = (jj + 1) * cols + ii
    d = c + 1
    face_idx = np.concatenate([
        np.stack([a, c, b], axis=-1).reshape(-1, 3),
        np.stack([b, c, d], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)

    all_dir, all_uv, all_h, all_idx = [], [], [], []
    v_off = 0
    for fx, fy, fz in faces:
        D = np.stack([fx, fy, fz], axis=-1)
        D /= np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-8)
        UV = np.stack([U_grid * uv_rep, V_grid * uv_rep], axis=-1)
        h = sample_bilinear_periodic(height_01, UV[..., 0], UV[..., 1])
        # Fade edge displacement gently only on the 4 corner transitions where U/V axes swap so seams stay 100% watertight
        all_dir.append(D.reshape(-1, 3).astype(np.float32))
        all_uv.append(UV.reshape(-1, 2).astype(np.float32))
        all_h.append(h.reshape(-1).astype(np.float32))
        all_idx.append(face_idx + np.uint32(v_off))
        v_off += cols * cols

    D_all = np.concatenate(all_dir, axis=0)
    UV_all = np.concatenate(all_uv, axis=0)
    H_all = np.concatenate(all_h, axis=0)
    I_all = np.concatenate(all_idx, axis=0)

    # Weld displacement & smooth normals across shared cube-face edges by quantized unit-sphere direction (watertight!)
    keys = np.round(D_all * 10000.0).astype(np.int64)
    key_1d = keys[:, 0] * 1000003 * 1000003 + keys[:, 1] * 1000003 + keys[:, 2]
    _uniq, inv, cnts = np.unique(key_1d, return_inverse=True, return_counts=True)
    h_sum = np.zeros(len(cnts), dtype=np.float32)
    np.add.at(h_sum, inv, H_all)
    H_welded = (h_sum / cnts.astype(np.float32))[inv]

    r_all = radius + (H_welded - 0.5) * disp_m
    cx, cy, cz = center
    P_all = np.stack([cx + r_all * D_all[:, 0], cy + r_all * D_all[:, 1], cz + r_all * D_all[:, 2]], axis=-1).astype(np.float32)

    N_raw = compute_smooth_normals(P_all, I_all)
    nx_sum = np.zeros(len(cnts), dtype=np.float32)
    ny_sum = np.zeros(len(cnts), dtype=np.float32)
    nz_sum = np.zeros(len(cnts), dtype=np.float32)
    np.add.at(nx_sum, inv, N_raw[:, 0])
    np.add.at(ny_sum, inv, N_raw[:, 1])
    np.add.at(nz_sum, inv, N_raw[:, 2])
    N_w = np.stack([nx_sum[inv], ny_sum[inv], nz_sum[inv]], axis=-1)
    N_w /= np.maximum(np.linalg.norm(N_w, axis=-1, keepdims=True), 1e-8)
    mb.add_chunk(P_all, N_w.astype(np.float32), UV_all, I_all)


def add_displaced_sphere(
    mb: MeshBuilder,
    center: tuple[float, float, float],
    radius: float,
    height_01: np.ndarray | None = None,
    disp_m: float = 0.0,
    nu: int = 192,
    nv: int = 96,
    u_rep: float = 2.0,
    v_rep: float = 1.0,
) -> None:
    """Seam-welded outward-wound high-tessellation UV sphere with smooth macro height displacement."""
    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    U, V = np.meshgrid(us, vs)
    phi = U * (2.0 * np.pi)
    theta = V * np.pi
    st = np.sin(theta)
    ct = np.cos(theta)
    dx = st * np.cos(phi)
    dy = ct
    dz = -st * np.sin(phi)

    r_grid = np.full_like(U, radius, dtype=np.float32)
    if height_01 is not None and disp_m > 0.0:
        h = sample_bilinear_periodic(height_01, U * u_rep, V * v_rep)
        pole_fade = np.power(np.clip(st, 0.0, 1.0), 0.50)
        r_grid = radius + (h - 0.5) * disp_m * pole_fade
        r_grid[:, -1] = r_grid[:, 0]

    cx, cy, cz = center
    P = np.stack([cx + r_grid * dx, cy + r_grid * dy, cz + r_grid * dz], axis=-1).reshape(-1, 3).astype(np.float32)
    UV = np.stack([U * u_rep, V * v_rep], axis=-1).reshape(-1, 2).astype(np.float32)

    cols = nu + 1
    jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii
    b = a + 1
    c = (jj + 1) * cols + ii
    d = c + 1
    I = np.concatenate([
        np.stack([a, c, b], axis=-1).reshape(-1, 3),
        np.stack([b, c, d], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)

    N = compute_smooth_normals(P, I).reshape(nv + 1, nu + 1, 3)
    seam_n = N[:, 0] + N[:, -1]
    seam_n /= np.maximum(np.linalg.norm(seam_n, axis=-1, keepdims=True), 1e-8)
    N[:, 0] = seam_n
    N[:, -1] = seam_n
    mb.add_chunk(P, N.reshape(-1, 3).astype(np.float32), UV, I)


def add_easel_mounted_slab(
    mb_mat: MeshBuilder,
    mb_easel: MeshBuilder,
    center_x: float,
    base_y: float,
    center_z: float,
    width: float,
    depth: float,
    thickness: float,
    height_01: np.ndarray,
    disp_m: float,
    tilt_x_deg: float = 24.0,
    nx: int = 144,
    ny: int = 144,
    uv_rep: float = 1.0,
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    """High-tessellation tilted sample slab physically seated on a solid dark-slate easel wedge (zero floating!)."""
    mid_y, mid_z = add_angled_easel_wedge(mb_easel, center_x, base_y, center_z, width, depth, tilt_x_deg)
    ang = math.radians(tilt_x_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    # Offset slab center along tilted normal (0, ca, sa) by thickness/2 so bottom rests FLUSH on easel slope!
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
    a = jj * cols + ii
    b = a + 1
    c = (jj + 1) * cols + ii
    d = c + 1
    I_top = np.concatenate([
        np.stack([a, c, b], axis=-1).reshape(-1, 3),
        np.stack([b, c, d], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)
    N_top = compute_smooth_normals(P_top, I_top)

    y_bot = -0.5 * thickness
    side_pos, side_nrm, side_uv, side_idx = [], [], [], []
    base = 0
    top_grid = P_top.reshape(ny + 1, nx + 1, 3)

    def add_side_wall(edge_top: np.ndarray, face_n: tuple[float, float, float], edge_len: float) -> None:
        nonlocal base
        k = len(edge_top)
        bot_pts = edge_top.copy()
        bot_pts[:, 1] = y_bot
        s_u = np.linspace(0.0, edge_len / width * uv_rep, k, dtype=np.float32)
        v_top = ((edge_top[:, 1] - y_bot) / width * uv_rep).astype(np.float32)
        v_bot = np.zeros_like(s_u)
        pts = np.concatenate([edge_top, bot_pts], axis=0)
        uvs = np.concatenate([np.stack([s_u, v_top], axis=-1), np.stack([s_u, v_bot], axis=-1)], axis=0)
        nrms = np.tile(np.asarray(face_n, dtype=np.float32), (2 * k, 1))
        side_pos.append(pts)
        side_nrm.append(nrms)
        side_uv.append(uvs)
        for i in range(k - 1):
            t0, t1 = base + i, base + i + 1
            b0, b1 = base + k + i, base + k + i + 1
            side_idx.extend([t0, b0, t1, t1, b0, b1])
        base += 2 * k

    add_side_wall(top_grid[-1, :, :],    (0.0, 0.0,  1.0), width)
    add_side_wall(top_grid[0, ::-1, :],  (0.0, 0.0, -1.0), width)
    add_side_wall(top_grid[::-1, -1, :], (1.0, 0.0,  0.0), depth)
    add_side_wall(top_grid[:, 0, :],     (-1.0, 0.0, 0.0), depth)

    P_side = np.concatenate(side_pos, axis=0).astype(np.float32)
    N_side = np.concatenate(side_nrm, axis=0).astype(np.float32)
    UV_side = np.concatenate(side_uv, axis=0).astype(np.float32)
    I_side = np.asarray(side_idx, dtype=np.uint32)

    P_all = np.concatenate([P_top, P_side], axis=0)
    N_all = np.concatenate([N_top, N_side], axis=0)
    UV_all = np.concatenate([UV_top, UV_side], axis=0)
    I_all = np.concatenate([I_top, I_side + np.uint32(len(P_top))], axis=0)

    def rot_x(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:, 1] = arr[:, 1] * ca - arr[:, 2] * sa
        out[:, 2] = arr[:, 1] * sa + arr[:, 2] * ca
        return out

    mb_mat.add_chunk(rot_x(P_all) + np.asarray(slab_ctr, dtype=np.float32)[None, :], rot_x(N_all), UV_all, I_all)


def add_displaced_trunk(
    mb_bark: MeshBuilder,
    mb_cap: MeshBuilder,
    base_center: tuple[float, float, float],
    radius: float,
    height: float,
    height_01: np.ndarray,
    disp_m: float,
    nu: int = 192,
    nv: int = 128,
    u_rep: float = 1.0,
    v_rep: float = 0.72,
) -> None:
    bx, by, bz = base_center
    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    U, V = np.meshgrid(us, vs)
    phi = U * (2.0 * np.pi)
    h_grid = sample_bilinear_periodic(height_01, U * u_rep, (1.0 - V) * v_rep)
    flare = 1.0 + 0.07 * np.exp(-V * 7.5)
    cap_fade = np.clip((1.0 - V) / 0.03, 0.0, 1.0)
    r = radius * flare + (h_grid - 0.5) * disp_m * cap_fade
    r[:, -1] = r[:, 0]

    P = np.stack([bx + r * np.cos(phi), by + V * height, bz - r * np.sin(phi)], axis=-1).reshape(-1, 3).astype(np.float32)
    UV = np.stack([U * u_rep, (1.0 - V) * v_rep], axis=-1).reshape(-1, 2).astype(np.float32)

    cols = nu + 1
    jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii
    b = a + 1
    c = (jj + 1) * cols + ii
    d = c + 1
    I = np.concatenate([
        np.stack([a, b, c], axis=-1).reshape(-1, 3),
        np.stack([b, d, c], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)
    N = compute_smooth_normals(P, I).reshape(nv + 1, nu + 1, 3)
    seam_n = N[:, 0] + N[:, -1]
    seam_n /= np.maximum(np.linalg.norm(seam_n, axis=-1, keepdims=True), 1e-8)
    N[:, 0] = seam_n
    N[:, -1] = seam_n
    mb_bark.add_chunk(P, N.reshape(-1, 3).astype(np.float32), UV, I)

    cap_pts = [[bx, by + height, bz]]
    cap_uv = [[0.5, 0.5]]
    cap_idx = []
    for i in range(nu + 1):
        a_phi = 2.0 * math.pi * (i / float(nu))
        ri = float(r[-1, i]) * 0.995
        cap_pts.append([bx + ri * math.cos(a_phi), by + height, bz - ri * math.sin(a_phi)])
        cap_uv.append([0.5 + 0.48 * math.cos(a_phi), 0.5 + 0.48 * math.sin(a_phi)])
    for i in range(1, nu + 1):
        cap_idx.extend([0, i, i + 1])
    Pc = np.asarray(cap_pts, dtype=np.float32)
    Nc = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(Pc), 1))
    mb_cap.add_chunk(Pc, Nc, np.asarray(cap_uv, dtype=np.float32), np.asarray(cap_idx, dtype=np.uint32))


def add_cradled_bark_peel(
    mb_bark: MeshBuilder,
    mb_back: MeshBuilder,
    mb_cradle: MeshBuilder,
    center_x: float,
    base_y: float,
    center_z: float,
    radius: float,
    arc_deg: float,
    length: float,
    height_01: np.ndarray,
    disp_m: float,
    tilt_x_deg: float = 28.0,
    nu: int = 112,
    nv: int = 96,
) -> None:
    """Curved half-round displaced bark peel resting physically on a dark-slate museum cradle wedge."""
    arc_rad = math.radians(arc_deg)
    chord_w = 2.0 * radius * math.sin(0.5 * arc_rad)
    mid_y, mid_z = add_angled_easel_wedge(mb_cradle, center_x, base_y, center_z, chord_w * 0.96, length, tilt_x_deg, front_lift=0.014)

    us = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
    U, V = np.meshgrid(us, vs)
    ang = (U - 0.5) * arc_rad
    h_grid = sample_bilinear_periodic(height_01, U * 0.42 + 0.25, V * 0.45 + 0.15)
    ex = np.clip(np.minimum(U, 1.0 - U) / 0.05, 0.0, 1.0)
    ez = np.clip(np.minimum(V, 1.0 - V) / 0.05, 0.0, 1.0)
    r_out = radius + (h_grid - 0.4) * disp_m * np.minimum(ex, ez)
    r_in = radius - 0.024
    y_chord = r_in * math.cos(0.5 * arc_rad)

    X = r_out * np.sin(ang)
    Y = r_out * np.cos(ang) - y_chord
    Z = (V - 0.5) * length
    P_out = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    UV_out = np.stack([U * 0.42 + 0.25, V * 0.45 + 0.15], axis=-1).reshape(-1, 2).astype(np.float32)

    cols = nu + 1
    jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
    a = jj * cols + ii
    b = a + 1
    c = (jj + 1) * cols + ii
    d = c + 1
    I_out = np.concatenate([
        np.stack([a, c, b], axis=-1).reshape(-1, 3),
        np.stack([b, c, d], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)
    N_out = compute_smooth_normals(P_out, I_out)

    Xi = r_in * np.sin(ang)
    Yi = r_in * np.cos(ang) - y_chord
    P_in = np.stack([Xi, Yi, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    I_in = np.concatenate([
        np.stack([a, b, c], axis=-1).reshape(-1, 3),
        np.stack([b, d, c], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)
    N_in = compute_smooth_normals(P_in, I_in)

    out_g = P_out.reshape(nv + 1, nu + 1, 3)
    in_g = P_in.reshape(nv + 1, nu + 1, 3)
    rim_p, rim_i = [], []
    rb = 0
    for eo, ei in (
        (out_g[-1, :, :], in_g[-1, :, :]),
        (out_g[0, ::-1, :], in_g[0, ::-1, :]),
        (out_g[::-1, -1, :], in_g[::-1, -1, :]),
        (out_g[:, 0, :], in_g[:, 0, :]),
    ):
        k = len(eo)
        rim_p.append(np.concatenate([eo, ei], axis=0))
        for i in range(k - 1):
            rim_i.extend([rb + i, rb + k + i, rb + i + 1, rb + i + 1, rb + k + i, rb + k + i + 1])
        rb += 2 * k
    P_rim = np.concatenate(rim_p, axis=0).astype(np.float32)
    I_rim = np.asarray(rim_i, dtype=np.uint32)
    N_rim = compute_smooth_normals(P_rim, I_rim)
    P_bk = np.concatenate([P_in, P_rim], axis=0)
    N_bk = np.concatenate([N_in, N_rim], axis=0)
    I_bk = np.concatenate([I_in, I_rim + np.uint32(len(P_in))], axis=0)

    t_rad = math.radians(tilt_x_deg)
    ca, sa = math.cos(t_rad), math.sin(t_rad)

    def rot_x(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:, 1] = arr[:, 1] * ca - arr[:, 2] * sa
        out[:, 2] = arr[:, 1] * sa + arr[:, 2] * ca
        return out

    ctr = np.asarray([center_x, mid_y, mid_z], dtype=np.float32)[None, :]
    mb_bark.add_chunk(rot_x(P_out) + ctr, rot_x(N_out), UV_out, I_out)
    mb_back.add_chunk(rot_x(P_bk) + ctr, rot_x(N_bk), np.zeros((len(P_bk), 2), dtype=np.float32), I_bk)


def add_3cut_wood_block(
    mb_flat: MeshBuilder,
    mb_quarter: MeshBuilder,
    mb_end: MeshBuilder,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    yaw_deg: float = -26.0,
) -> None:
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def rot_y(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        out[:, 0] = v[:, 0] * ca + v[:, 2] * sa
        out[:, 2] = -v[:, 0] * sa + v[:, 2] * ca
        return out

    def emit_face(mb: MeshBuilder, normal: tuple[float, float, float], corners: list[tuple[float, float, float]], uvs: list[tuple[float, float]]) -> None:
        P = rot_y(np.asarray(corners, dtype=np.float32)) + np.asarray([cx, cy, cz], dtype=np.float32)[None, :]
        N = rot_y(np.tile(np.asarray(normal, dtype=np.float32), (4, 1)))
        UV = np.asarray(uvs, dtype=np.float32)
        I = np.asarray([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        mb.add_chunk(P, N, UV, I)

    emit_face(mb_flat, (0, 1, 0),
              [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)],
              [(1, 0), (1, 1), (0, 1), (0, 0)])
    emit_face(mb_flat, (0, -1, 0),
              [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
              [(0, 0), (0, 1), (1, 1), (1, 0)])
    emit_face(mb_quarter, (1, 0, 0),
              [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)],
              [(1, 0), (0, 0), (0, 1), (1, 1)])
    emit_face(mb_quarter, (-1, 0, 0),
              [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)],
              [(0, 0), (1, 0), (1, 1), (0, 1)])
    emit_face(mb_end, (0, 0, 1),
              [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
              [(0, 0), (1, 0), (1, 1), (0, 1)])
    emit_face(mb_end, (0, 0, -1),
              [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)],
              [(1, 0), (0, 0), (0, 1), (1, 1)])


def add_cutaway_heightfield(
    mb_top: MeshBuilder,
    mb_skirt: MeshBuilder,
    center: tuple[float, float, float],
    width: float,
    depth: float,
    base_y: float,
    Z_m: np.ndarray,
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
    a = jj * nx_g + ii
    b = a + 1
    c = (jj + 1) * nx_g + ii
    d = c + 1
    I = np.concatenate([
        np.stack([a, c, b], axis=-1).reshape(-1, 3),
        np.stack([b, c, d], axis=-1).reshape(-1, 3),
    ], axis=0).reshape(-1).astype(np.uint32)
    N = compute_smooth_normals(P, I)
    mb_top.add_chunk(P, N, UV, I)

    y_bot = base_y - 0.03
    sk_p, sk_n, sk_u, sk_i = [], [], [], []
    sb = 0
    for edge_pts, fn in (
        (P_grid[-1, :, :],    (0.0, 0.0,  1.0)),
        (P_grid[0, ::-1, :],  (0.0, 0.0, -1.0)),
        (P_grid[::-1, -1, :], (1.0, 0.0,  0.0)),
        (P_grid[:, 0, :],     (-1.0, 0.0, 0.0)),
    ):
        k = len(edge_pts)
        bot = edge_pts.copy()
        bot[:, 1] = y_bot
        sk_p.append(np.concatenate([edge_pts, bot], axis=0))
        sk_n.append(np.tile(np.asarray(fn, dtype=np.float32), (2 * k, 1)))
        sk_u.append(np.zeros((2 * k, 2), dtype=np.float32))
        for i in range(k - 1):
            t0, t1 = sb + i, sb + i + 1
            b0, b1 = sb + k + i, sb + k + i + 1
            sk_i.extend([t0, b0, t1, t1, b0, b1])
        sb += 2 * k
    mb_skirt.add_chunk(
        np.concatenate(sk_p, axis=0).astype(np.float32),
        np.concatenate(sk_n, axis=0).astype(np.float32),
        np.concatenate(sk_u, axis=0).astype(np.float32),
        np.asarray(sk_i, dtype=np.uint32),
    )


# ---------------------------------------------------------------------------
# True 3D Volumetric Wood Evaluator (Exact Corner-Matched Cuts + Lathe-Carved Sphere!)
# ---------------------------------------------------------------------------

def _shade_volumetric_wood(recipe, x3, y3, z3, surf_nx, surf_ny, surf_nz, dx_mm: float, dy_mm: float):
    import torch
    from simulature.matter.wood import SPECIES_PRESETS, anatomy

    device = x3.device
    spec = SPECIES_PRESETS[recipe.species]
    (density, knot_mask, collar, inclusion, core_flaws, pores, f_fine, f_med,
     f_coarse, f_micro, amber, ray_field, Tx, Ty, Tz, _u, _v) = anatomy(recipe, x3, y3, z3)

    end_grain_angle = (Tx * surf_nx + Ty * surf_ny + Tz * surf_nz).abs().clamp(0.0, 1.0)
    ray_vis = spec["ray_strength"] * (0.4 + 0.6 * (1.0 - end_grain_angle))
    hardness = 1.0 + 1.55 * density + 1.65 * knot_mask - 0.35 * pores.clamp(0.0, 1.0)

    ew_col = torch.tensor(spec["earlywood_rgb"], device=device).view(1, 1, 3) ** 2.2
    lw_col = torch.tensor(spec["latewood_rgb"], device=device).view(1, 1, 3) ** 2.2
    kn_col = torch.tensor(spec["knot_rgb"], device=device).view(1, 1, 3) ** 2.2

    albedo_lift = 1.38 if recipe.species == "black_walnut" else 1.0
    lw_mix = (density * 0.88).clamp(0.0, 1.0).unsqueeze(-1)
    base_lin = (ew_col * (1.0 - lw_mix) + lw_col * lw_mix) * albedo_lift
    base_lin = torch.lerp(base_lin, kn_col * albedo_lift * (1.46 - 1.01 * density[..., None]), knot_mask[..., None])

    # Bark-inclusion collar & radial knot shrinkage checks + crisp warm-amber oak medullary ray flecks!
    ray_pos = ray_field.clamp_min(0.0)
    fiber_var = 0.199 * f_fine + 0.151 * f_med + 0.091 * f_coarse + 0.263 * f_micro
    fiber_var = fiber_var * (1.0 - 0.33 * knot_mask)
    base_lin = base_lin * torch.exp(fiber_var.clamp(-1.0, 0.75)[..., None])
    ray_tint = ew_col * albedo_lift * torch.tensor([1.14, 1.08, 0.96], device=device).view(1, 1, 3)
    base_lin = torch.lerp(base_lin, ray_tint, (ray_pos * ray_vis * 0.42).clamp(0.0, 0.46)[..., None])
    warmth = 0.378 * amber + 0.108 * f_coarse + 0.05 * collar
    base_lin = base_lin * torch.exp(-warmth[..., None] * torch.tensor([0.48, 0.95, 1.4], device=device))
    bark_incl = torch.tensor([0.042, 0.026, 0.015], device=device).view(1, 1, 3)
    base_lin = torch.lerp(base_lin, bark_incl, (inclusion * 0.88).clamp(0.0, 0.92)[..., None])
    base_lin = base_lin * (1.0 - 0.64 * pores.clamp(0.0, 1.0))[..., None]
    base_lin = base_lin * (1.0 - 0.80 * (core_flaws * knot_mask).clamp(0.0, 1.0))[..., None]
    base_lin = base_lin * (1.0 - 0.14 * end_grain_angle[..., None])

    h_mm = (0.022 * f_fine + 0.010 * f_micro - 0.062 * pores) / hardness - 0.145 * inclusion - 0.095 * core_flaws * knot_mask + 0.032 * density
    h_np = h_mm.detach().cpu().numpy().astype(np.float32)
    alb_np = base_lin.detach().cpu().numpy().astype(np.float32)
    rgh_np = (0.34 + 0.26 * (1.0 - density) - 0.10 * (ray_pos * ray_vis).clamp(0.0, 0.8) + 0.20 * pores + 0.24 * inclusion + 0.42 * core_flaws * knot_mask + 0.14 * end_grain_angle).clamp(0.20, 0.90).detach().cpu().numpy().astype(np.float32)

    gy, gx = np.gradient(h_np, dy_mm, dx_mm)
    nx = -gx * 2.5
    ny = +gy * 2.5
    nz = np.ones_like(h_np)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nrm_u8 = (np.clip(np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ao_u8 = (np.clip(1.0 - 0.48 * pores.detach().cpu().numpy() - 0.52 * inclusion.detach().cpu().numpy() - 0.58 * (core_flaws * knot_mask).detach().cpu().numpy(), 0.16, 1.0) * 255.0).round().astype(np.uint8)
    rgh_u8 = (np.clip(rgh_np, 0.18, 0.92) * 255.0).round().astype(np.uint8)

    return (
        Image.fromarray(lin_to_srgb_u8(alb_np), mode="RGB"),
        Image.fromarray(nrm_u8, mode="RGB"),
        Image.fromarray(np.stack([ao_u8, rgh_u8, np.zeros_like(ao_u8)], axis=-1), mode="RGB"),
    )


def bake_3d_volumetric_wood_materials(
    species: str,
    materials: list[dict],
    images_png: list[bytes],
    res: int = 896,
) -> dict[str, int]:
    import torch
    from simulature.matter.wood import WoodRecipe

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recipe = WoodRecipe(species=species, cut="flat", width_mm=240.0, height_mm=140.0, age_years=260, knots=2, seed=747)

    x0, x1 = 40.0, 200.0
    y0, y1 = -55.0, 55.0
    z0, z1 = 22.0, 112.0
    res_x = res
    res_y = int(round(res * 0.72))

    u = torch.linspace(0.0, 1.0, res_x, device=device)
    v = torch.linspace(0.0, 1.0, res_y, device=device)
    V, U = torch.meshgrid(v, u, indexing="ij")

    out_ids: dict[str, int] = {}
    X_f = x0 + U * (x1 - x0); Y_f = y0 + V * (y1 - y0); Z_f = torch.full_like(X_f, z1)
    alb, nrm, mr = _shade_volumetric_wood(recipe, X_f, Y_f, Z_f, 0.0, 0.0, 1.0, (x1 - x0) / res_x, (y1 - y0) / res_y)
    out_ids["flat"] = register_pbr_material(materials, images_png, f"Wood3D_{species}_flat", alb, nrm, mr, normal_scale=0.85)

    X_q = x0 + U * (x1 - x0); Y_q = torch.full_like(X_q, y1); Z_q = z0 + V * (z1 - z0)
    alb, nrm, mr = _shade_volumetric_wood(recipe, X_q, Y_q, Z_q, 0.0, 1.0, 0.0, (x1 - x0) / res_x, (z1 - z0) / res_y)
    out_ids["quarter"] = register_pbr_material(materials, images_png, f"Wood3D_{species}_quarter", alb, nrm, mr, normal_scale=0.85)

    u_e = torch.linspace(0.0, 1.0, res_y, device=device)
    v_e = torch.linspace(0.0, 1.0, res_y, device=device)
    Ve, Ue = torch.meshgrid(v_e, u_e, indexing="ij")
    X_e = torch.full_like(Ue, x1); Y_e = y0 + Ue * (y1 - y0); Z_e = z0 + Ve * (z1 - z0)
    alb, nrm, mr = _shade_volumetric_wood(recipe, X_e, Y_e, Z_e, 1.0, 0.0, 0.0, (y1 - y0) / res_y, (z1 - z0) / res_y)
    out_ids["end"] = register_pbr_material(materials, images_png, f"Wood3D_{species}_end", alb, nrm, mr, normal_scale=0.90)

    sw, sh = res, res // 2
    us = torch.linspace(0.0, 1.0, sw, device=device)
    vs = torch.linspace(0.0, 1.0, sh, device=device)
    Vs, Us = torch.meshgrid(vs, us, indexing="ij")
    phi = Us * (2.0 * math.pi)
    theta = Vs * math.pi
    nx_s = torch.sin(theta) * torch.cos(phi)
    ny_s = torch.cos(theta)
    nz_s = -torch.sin(theta) * torch.sin(phi)
    rad_mm = 48.0
    X_s = 122.0 + rad_mm * (0.86 * nx_s + 0.35 * ny_s + 0.36 * nz_s)
    Y_s = 4.0   + rad_mm * (-0.36 * nx_s + 0.88 * ny_s + 0.31 * nz_s)
    Z_s = 56.0  + rad_mm * (-0.35 * nx_s - 0.32 * ny_s + 0.88 * nz_s)
    snx = 0.86 * nx_s + 0.35 * ny_s + 0.36 * nz_s
    sny = -0.36 * nx_s + 0.88 * ny_s + 0.31 * nz_s
    snz = -0.35 * nx_s - 0.32 * ny_s + 0.88 * nz_s
    alb, nrm, mr = _shade_volumetric_wood(recipe, X_s, Y_s, Z_s, snx, sny, snz, (2.0 * math.pi * rad_mm) / sw, (math.pi * rad_mm) / sh)
    out_ids["sphere"] = register_pbr_material(materials, images_png, f"Wood3D_{species}_sphere", alb, nrm, mr, normal_scale=0.65)
    return out_ids


# ---------------------------------------------------------------------------
# Greybox Studio Stage & Material Registration Helpers
# ---------------------------------------------------------------------------

def make_greybox_grid_png(res: int = 1024) -> bytes:
    base = np.full((res, res, 3), 122, dtype=np.uint8)
    sub = res // 4
    for k in range(4):
        p = k * sub
        base[p:p + 2, :, :] = 106
        base[:, p:p + 2, :] = 106
    base[0:5, :, :] = 76
    base[:, 0:5, :] = 76
    base[-2:, :, :] = 76
    base[:, -2:, :] = 76
    return png_bytes_from_img(Image.fromarray(base, mode="RGB"))


def add_greybox_bay_architecture(
    mb_floor: MeshBuilder,
    mb_wall: MeshBuilder,
    mb_chrome: MeshBuilder,
    mb_matte_white: MeshBuilder,
    mb_matte_grey: MeshBuilder,
    bx: float,
    bz: float,
    span_x: float = 20.0,
    span_z: float = 16.0,
    with_cal_spheres: bool = True,
) -> None:
    add_box(mb_floor, (bx, -0.05, bz), (span_x, 0.10, span_z), uv_scale=1.0)
    back_z = bz - span_z * 0.34
    add_box(mb_wall, (bx, 0.23, back_z), (span_x * 0.74, 0.46, 0.28), uv_scale=0.5)
    add_box(mb_wall, (bx - span_x * 0.35, 1.10, back_z + 0.35), (0.65, 2.20, 0.65), uv_scale=0.5)
    add_box(mb_wall, (bx - span_x * 0.39, 0.55, back_z + 1.15), (0.55, 1.10, 0.55), uv_scale=0.5)
    add_box(mb_wall, (bx + span_x * 0.35, 0.90, back_z + 0.35), (0.65, 1.80, 0.65), uv_scale=0.5)

    if with_cal_spheres:
        mx, mz = bx - 3.25, bz + 1.95
        add_box(mb_wall, (mx, 0.12, mz), (0.76, 0.24, 0.28), uv_scale=0.5)
        add_displaced_sphere(mb_chrome, (mx - 0.24, 0.24 + 0.095, mz), 0.095, nu=48, nv=24)
        add_displaced_sphere(mb_matte_grey, (mx, 0.24 + 0.095, mz), 0.095, nu=48, nv=24)
        add_displaced_sphere(mb_matte_white, (mx + 0.24, 0.24 + 0.095, mz), 0.095, nu=48, nv=24)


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
) -> int:
    i_alb = len(images_png); images_png.append(png_bytes_from_img(albedo_img.convert("RGB")))
    i_nrm = len(images_png); images_png.append(png_bytes_from_img(normal_img.convert("RGB")))
    i_mr = len(images_png); images_png.append(png_bytes_from_img(mr_img.convert("RGB")))
    m_idx = len(materials)
    materials.append({
        "name": name,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": i_alb},
            "metallicRoughnessTexture": {"index": i_mr},
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": metallic_factor,
            "roughnessFactor": 1.0,
        },
        "normalTexture": {"index": i_nrm, "scale": normal_scale},
        "occlusionTexture": {"index": i_mr, "strength": ao_strength},
    })
    return m_idx


def _make_bluff_heightfield(n: int = 256) -> np.ndarray:
    rng = np.random.default_rng(2026)
    xs = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    gully_x = 0.22 + 0.14 * np.sin(Y * 2.4 + 0.5) + 0.05 * np.cos(Y * 5.3 - 0.8)
    ridge = 6.4 * np.exp(-((X + 0.30) ** 2) / 0.24 - ((Y - 0.14) ** 2) / 0.52)
    arroyo = -2.2 * np.exp(-((X - gully_x) ** 2) / 0.065) * (0.70 + 0.30 * (0.5 - Y * 0.5))
    basin = -2.9 * np.exp(-((X - 0.28) ** 2 + (Y + 0.22) ** 2) / 0.18)
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    k = np.sqrt(fx * fx + fy * fy)
    amp = np.where(k > 0.012, 1.0 / np.maximum(k, 1e-4) ** 2.1, 0.0) * np.exp(-((k / 0.075) ** 2))
    micro = np.fft.irfft2(amp * np.exp(1j * rng.uniform(0, 2 * np.pi, k.shape)), s=(n, n)).astype(np.float32)
    micro = (micro / max(float(micro.std()), 1e-5)) * 0.30
    return (ridge + arroyo + basin + micro + 3.6).astype(np.float32)


def _fbm_2d(res: int, freqs: list[tuple[float, float]], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(res)[:, None]
    fx = np.fft.rfftfreq(res)[None, :]
    k = np.sqrt(fx * fx + fy * fy) * res
    out = np.zeros((res, res), dtype=np.float32)
    for f0, w in freqs:
        band = np.exp(-0.5 * ((k - f0) / max(f0 * 0.45, 1.5)) ** 2)
        ph = rng.uniform(0.0, 2.0 * np.pi, k.shape)
        comp = np.fft.irfft2(band * np.exp(1j * ph), s=(res, res)).astype(np.float32)
        comp /= max(float(comp.std()), 1e-6)
        out += w * comp
    return out


# ---------------------------------------------------------------------------
# Deterministic Anchors & 4-Bay Campus Assembly (Guaranteed Zero Clipping!)
# ---------------------------------------------------------------------------

def compute_campus_anchors() -> dict[str, tuple[float, float, float]]:
    a: dict[str, tuple[float, float, float]] = {}
    B1_X, B1_Z = BAY1
    for key, row, col in (
        ("asphalt", 0, 0), ("concrete", 0, 1), ("stucco", 0, 2),
        ("gravel", 1, 0), ("iron", 1, 1), ("sand", 1, 2),
    ):
        px = B1_X + (col - 1) * 1.78
        pz = B1_Z + (-0.98 if row == 0 else 0.78)
        y0 = (0.28 if row == 0 else 0.0) + 0.36 + 0.03
        a[f"arch_{key}"] = (px, y0 + 0.22, pz)

    B2_X, B2_Z = BAY2
    for sp, row, col in (
        ("ponderosa_pine", 0, 0), ("incense_cedar", 0, 1), ("white_alder", 0, 2),
        ("black_oak", 0, 3), ("california_fan_palm", 1, 0),
    ):
        px = B2_X + (col - 1.5) * 1.72
        pz = B2_Z + (-1.02 if row == 0 else 0.78)
        y0 = (0.28 if row == 0 else 0.0) + 0.34 + 0.03
        a[f"bark_{sp}"] = (px, y0 + 0.32, pz)
    for idx_w, wsp in enumerate(("scots_pine", "white_oak", "black_walnut")):
        px = B2_X + (idx_w + 1 - 1.5) * 1.72
        a[f"wood_{wsp}"] = (px, 0.34 + 0.03 + 0.18, B2_Z + 0.78)

    B3_X, B3_Z = BAY3
    a["weather_sierra_moss"]  = (B3_X - 4.75, 0.36 + 0.03 + 0.22, B3_Z + 0.05)
    a["weather_coastal_salt"] = (B3_X - 2.65, 0.36 + 0.03 + 0.22, B3_Z + 0.05)
    a["terrain"]              = (B3_X + 0.45, 0.58, B3_Z - 0.05)
    a["ruts"]                 = (B3_X + 3.25, 0.50, B3_Z - 0.05)

    B4_X, B4_Z = BAY4
    a["flora"] = (B4_X, 4.1, B4_Z)
    return a


def build_lookdev_campus_glb(glb_path: Path, tex_res: int = 1536) -> dict[str, tuple[float, float, float]]:
    from simulature.climate.weather_fields import (
        ClimateConfig,
        apply_climate_weathering,
        solve_climate_fields,
    )
    from simulature.flora import (
        build_botanical_bough_prototypes,
        build_species_tree,
        build_understory_flora_prototypes,
        make_botanical_foliage_atlases,
    )
    from simulature.matter import (
        gen_asphalt_weathered,
        gen_cast_iron,
        gen_coastal_sand,
        gen_concrete_broom,
        gen_roof_gravel,
        gen_sierra_granite,
        gen_stucco_california,
        generate_bark_suite,
    )
    from simulature.mechanics.fracture_wear import simulate_tire_rut_wear
    from simulature.terrain.uplift_hydrology import (
        UnifiedRootUpliftTerrain,
        creek_center_y_vec,
        creek_half_width_vec,
        synthesize_terrain_splat_pbr,
        trail_center_x_vec,
    )

    t0 = time.perf_counter()
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []

    i_grid = len(images_png); images_png.append(make_greybox_grid_png(1024))
    mat_floor = len(materials)
    materials.append({
        "name": "GreyboxFloorGrid",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": i_grid}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.86},
    })
    mat_wall = len(materials)
    materials.append({
        "name": "GreyboxMatteWall",
        "pbrMetallicRoughness": {"baseColorFactor": [0.22, 0.23, 0.24, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88},
    })
    mat_plinth = len(materials)
    materials.append({
        "name": "GreyboxDarkPlinth",
        "pbrMetallicRoughness": {"baseColorFactor": [0.055, 0.060, 0.068, 1.0], "metallicFactor": 0.05, "roughnessFactor": 0.72},
    })
    mat_cambium = len(materials)
    materials.append({
        "name": "InnerCambiumBark",
        "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.11, 0.07, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88},
    })
    mat_chrome = len(materials)
    materials.append({
        "name": "CalChrome",
        "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.92, 0.93, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.04},
    })
    mat_cal_grey = len(materials)
    materials.append({
        "name": "Cal18Grey",
        "pbrMetallicRoughness": {"baseColorFactor": [0.18, 0.18, 0.18, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85},
    })
    mat_cal_white = len(materials)
    materials.append({
        "name": "CalMatteWhite",
        "pbrMetallicRoughness": {"baseColorFactor": [0.76, 0.76, 0.76, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85},
    })

    mb_floor = MeshBuilder("Greybox_Floor", mat_floor)
    mb_wall = MeshBuilder("Greybox_Architecture", mat_wall)
    mb_plinth = MeshBuilder("Greybox_Plinths", mat_plinth)
    mb_cambium = MeshBuilder("Greybox_InnerCambium", mat_cambium)
    mb_chrome = MeshBuilder("Cal_Chrome", mat_chrome)
    mb_cal_grey = MeshBuilder("Cal_18Grey", mat_cal_grey)
    mb_cal_white = MeshBuilder("Cal_White", mat_cal_white)

    # =========================================================================
    # BAY 1: 6 Architectural Matter Simulators (16 cm Air Gap, Grounded Easels, Smooth Macro Disp!)
    # =========================================================================
    B1_X, B1_Z = BAY1
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_cal_white, mb_cal_grey, B1_X, B1_Z, 20.0, 16.0)
    add_box(mb_wall, (B1_X, 0.14, B1_Z - 0.98), (5.50, 0.28, 1.48), uv_scale=0.5)

    with tempfile.TemporaryDirectory(prefix="sim_greybox_") as td:
        tmp = Path(td)
        arch_dir = tmp / "arch"
        arch_dir.mkdir(parents=True, exist_ok=True)
        print(f"[1/5] Synthesizing 6 Phase-G Architectural Matter PBR packs @ {tex_res}^2 (CUDA)...")
        gen_asphalt_weathered(arch_dir, res=tex_res)
        gen_concrete_broom(arch_dir, res=tex_res, expansion_joint=True, stem="concrete_broom_2k")
        gen_concrete_broom(arch_dir, res=tex_res, expansion_joint=False, stem="concrete_broom_nojoint")
        gen_stucco_california(arch_dir, res=tex_res)
        gen_roof_gravel(arch_dir, res=tex_res)
        gen_cast_iron(arch_dir, res=tex_res)
        gen_coastal_sand(arch_dir, res=tex_res)

        # (key, sphere_stem, slab_stem, row, col, disp_m, macro_sigma_px, uv_rep_cube, metallic_factor, slab_uv_off, cube_sub, slb_n)
        arch_specs = [
            ("asphalt",  "asphalt_weathered_2k",   "asphalt_weathered_2k", 0, 0, 0.0018, 2.2, 1.0, 0.0, (0.0, 0.0), 64, 144),
            ("concrete", "concrete_broom_nojoint", "concrete_broom_2k",    0, 1, 0.0022, 1.8, 1.0, 0.0, (0.5, 0.5), 64, 144),
            ("stucco",   "stucco_2k",              "stucco_2k",            0, 2, 0.0028, 2.0, 1.0, 0.0, (0.0, 0.0), 64, 144),
            ("gravel",   "roof_gravel_2k",         "roof_gravel_2k",       1, 0, 0.0044, 4.0, 1.0, 0.0, (0.0, 0.0), 80, 176),
            ("iron",     "cast_iron_2k",           "cast_iron_2k",         1, 1, 0.0026, 1.8, 1.0, 1.0, (0.0, 0.0), 64, 144),
            ("sand",     "coastal_sand_2k",        "coastal_sand_2k",      1, 2, 0.0056, 1.8, 1.0, 0.0, (0.0, 0.0), 64, 144),
        ]

        for key, sph_stem, slb_stem, row, col, disp_m, sig_px, uv_rep_c, metal_f, uv_off, cube_sub, slb_n in arch_specs:
            alb_s = Image.open(arch_dir / f"{sph_stem}_albedo.png").convert("RGB")
            nrm_s = Image.open(arch_dir / f"{sph_stem}_normal.png").convert("RGB")
            mr_s  = Image.open(arch_dir / f"{sph_stem}_mr.png").convert("RGB")
            h01_s = height_from_normal_gl(np.asarray(nrm_s, dtype=np.float32) / 255.0, macro_sigma_px=sig_px)
            m_sph = register_pbr_material(materials, images_png, f"Arch_{key}_sph", alb_s, nrm_s, mr_s, metallic_factor=metal_f, normal_scale=1.0)

            if slb_stem == sph_stem:
                m_slb, h01_slb = m_sph, h01_s
            else:
                alb_b = Image.open(arch_dir / f"{slb_stem}_albedo.png").convert("RGB")
                nrm_b = Image.open(arch_dir / f"{slb_stem}_normal.png").convert("RGB")
                mr_b  = Image.open(arch_dir / f"{slb_stem}_mr.png").convert("RGB")
                h01_slb = height_from_normal_gl(np.asarray(nrm_b, dtype=np.float32) / 255.0, macro_sigma_px=sig_px)
                m_slb = register_pbr_material(materials, images_png, f"Arch_{key}_slb", alb_b, nrm_b, mr_b, metallic_factor=metal_f, normal_scale=1.0)

            px = B1_X + (col - 1) * 1.78
            pz = B1_Z + (-0.98 if row == 0 else 0.78)
            riser_h = 0.28 if row == 0 else 0.0
            plinth_h = 0.36
            top_y = riser_h + plinth_h
            add_box(mb_plinth, (px, riser_h + plinth_h * 0.5, pz), (1.30, plinth_h, 0.94))
            add_box(mb_wall, (px, top_y + 0.015, pz), (1.24, 0.03, 0.88))
            y0 = top_y + 0.03

            # Verify strict non-overlapping physical clearance (16 cm air gap!)
            sph_x, sph_r = px - 0.31, 0.22
            slb_x, slb_w = px + 0.27, 0.40
            assert (slb_x - 0.5 * slb_w) - (sph_x + sph_r) >= 0.14, f"{key} sphere/slab overlap!"

            # Recessed circular seat ring + grounded sphere (seamless equatorial UV for directional sand ripples!)
            add_sphere_collar(mb_plinth, (sph_x, y0, pz - 0.02), r_outer=0.145, r_inner=0.115, height=0.028)
            mb_s = MeshBuilder(f"Hero_Arch_{key}_Sph", m_sph)
            if key == "sand":
                add_displaced_sphere(mb_s, (sph_x, y0 + sph_r + 0.008, pz - 0.02), sph_r, h01_s, disp_m=disp_m, nu=160, nv=80, u_rep=2.0, v_rep=1.0)
            else:
                add_displaced_cubesphere(mb_s, (sph_x, y0 + sph_r + 0.008, pz - 0.02), sph_r, h01_s, disp_m=disp_m, n_sub=cube_sub, uv_rep=uv_rep_c)
            builders.append(mb_s)

            # Solid dark-slate easel wedge + flush-mounted tilted sample slab
            mb_b = MeshBuilder(f"Hero_Arch_{key}_Slb", m_slb)
            add_easel_mounted_slab(
                mb_b, mb_plinth, slb_x, y0, pz + 0.03,
                slb_w, slb_w, 0.044, h01_slb, disp_m=disp_m,
                tilt_x_deg=24.0, nx=slb_n, ny=slb_n, uv_rep=1.0, uv_offset=uv_off,
            )
            builders.append(mb_b)

        # =====================================================================
        # BAY 2: 5 Species-True Bark Trunks + Cradled Peels & 3 True-3D Solid Woods
        # =====================================================================
        B2_X, B2_Z = BAY2
        add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_cal_white, mb_cal_grey, B2_X, B2_Z, 22.0, 16.0)
        add_box(mb_wall, (B2_X, 0.14, B2_Z - 1.02), (7.10, 0.28, 1.48), uv_scale=0.5)

        print(f"[2/5] Synthesizing 5 Species-True Barks @ {tex_res}^2 & 3 True-3D Volumetric Woods (CUDA)...")
        bark_species = ("ponderosa_pine", "incense_cedar", "white_alder", "black_oak", "california_fan_palm")
        bark_root = tmp / "barks"
        generate_bark_suite(bark_root, species=bark_species, res=tex_res, seed=404, export_macro_disp=True, export_mechanics=False)

        wood_species = ("scots_pine", "white_oak", "black_walnut")
        wood_mats: dict[str, dict[str, int]] = {}
        for wsp in wood_species:
            wood_mats[wsp] = bake_3d_volumetric_wood_materials(wsp, materials, images_png, res=896)

        bark_layout = [
            ("ponderosa_pine",      0, 0, 0.011),
            ("incense_cedar",       0, 1, 0.010),
            ("white_alder",         0, 2, 0.0035),
            ("black_oak",           0, 3, 0.0095),
            ("california_fan_palm", 1, 0, 0.0085),
        ]
        bark_mat_ids: dict[str, int] = {}
        mb_trunk_caps = MeshBuilder("Hero_TrunkCaps", wood_mats["scots_pine"]["end"])

        for sp, row, col, disp_m in bark_layout:
            sp_dir = bark_root / sp
            alb = Image.open(sp_dir / "basecolor.png").convert("RGB")
            nrm = Image.open(sp_dir / "normalGL.png").convert("RGB")
            rgh = np.asarray(Image.open(sp_dir / "roughness.png").convert("L"), dtype=np.uint8)
            ao = np.asarray(Image.open(sp_dir / "ao.png").convert("L"), dtype=np.uint8)
            h01 = smooth_periodic_2d(np.asarray(Image.open(sp_dir / "height16.png"), dtype=np.float32) / 65535.0, 1.8)
            mr = Image.fromarray(np.stack([ao, rgh, np.zeros_like(ao)], axis=-1), mode="RGB")
            m_idx = register_pbr_material(materials, images_png, f"Bark_{sp}", alb, nrm, mr, metallic_factor=0.0, normal_scale=1.10)
            bark_mat_ids[sp] = m_idx

            px = B2_X + (col - 1.5) * 1.72
            pz = B2_Z + (-1.02 if row == 0 else 0.78)
            riser_h = 0.28 if row == 0 else 0.0
            plinth_h = 0.34
            add_box(mb_plinth, (px, riser_h + plinth_h * 0.5, pz), (1.28, plinth_h, 0.92))
            add_box(mb_wall, (px, riser_h + plinth_h + 0.015, pz), (1.22, 0.03, 0.86))
            y0 = riser_h + plinth_h + 0.03

            tr_x, tr_r = px - 0.26, 0.175
            pl_x, pl_r, pl_arc = px + 0.25, 0.22, 84.0
            assert (pl_x - pl_r * math.sin(math.radians(pl_arc * 0.5))) - (tr_x + tr_r) >= 0.14, f"{sp} trunk/peel overlap!"

            mb_b = MeshBuilder(f"Hero_Bark_{sp}", m_idx)
            add_displaced_trunk(mb_b, mb_trunk_caps, (tr_x, y0, pz - 0.04), tr_r, 0.64, h01, disp_m=disp_m, nu=192, nv=128)
            add_cradled_bark_peel(mb_b, mb_cambium, mb_plinth, pl_x, y0, pz + 0.05, pl_r, pl_arc, 0.36, h01, disp_m=disp_m * 0.85, tilt_x_deg=28.0)
            builders.append(mb_b)
        builders.append(mb_trunk_caps)

        for idx_w, wsp in enumerate(wood_species):
            col = idx_w + 1
            px = B2_X + (col - 1.5) * 1.72
            pz = B2_Z + 0.78
            plinth_h = 0.34
            add_box(mb_plinth, (px, plinth_h * 0.5, pz), (1.28, plinth_h, 0.92))
            add_box(mb_wall, (px, plinth_h + 0.015, pz), (1.22, 0.03, 0.86))
            y0 = plinth_h + 0.03

            blk_x, sph_x, sph_r = px - 0.26, px + 0.29, 0.165
            assert (sph_x - sph_r) - (blk_x + 0.22) >= 0.14, f"{wsp} block/sphere overlap!"

            mb_wf = MeshBuilder(f"Hero_WoodFlat_{wsp}", wood_mats[wsp]["flat"])
            mb_wq = MeshBuilder(f"Hero_WoodQtr_{wsp}", wood_mats[wsp]["quarter"])
            mb_we = MeshBuilder(f"Hero_WoodEnd_{wsp}", wood_mats[wsp]["end"])
            mb_ws = MeshBuilder(f"Hero_WoodSph_{wsp}", wood_mats[wsp]["sphere"])
            add_3cut_wood_block(mb_wf, mb_wq, mb_we, (blk_x, y0 + 0.13, pz - 0.02), (0.31, 0.26, 0.42), yaw_deg=-26.0)
            add_sphere_collar(mb_plinth, (sph_x, y0, pz + 0.04), r_outer=0.115, r_inner=0.090, height=0.024)
            add_displaced_sphere(mb_ws, (sph_x, y0 + sph_r + 0.008, pz + 0.04), sph_r, height_01=None, disp_m=0.0, nu=112, nv=56, u_rep=1.0, v_rep=1.0)
            builders.extend([mb_wf, mb_wq, mb_we, mb_ws])

        # =====================================================================
        # BAY 3: 3D Climate Weathering + Cutaway Eroded Terrain + Wet Mud Tire Ruts
        # =====================================================================
        B3_X, B3_Z = BAY3
        add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_cal_white, mb_cal_grey, B3_X, B3_Z, 22.0, 16.0)

        print("[3/5] Synthesizing 3D Climate Weathering, Hydraulic Terrain & Wet-Mud Tire Ruts...")
        H_bluff = _make_bluff_heightfield(256)
        sierra_clim = solve_climate_fields(
            H_bluff, ClimateConfig(wind_dir_deg=230.0, wind_speed_ms=5.8, annual_precip_mm=1350.0, coastal_salinity=0.0, mean_temp_c=8.0, years=65.0)
        )
        coastal_clim = solve_climate_fields(
            H_bluff, ClimateConfig(wind_dir_deg=255.0, wind_speed_ms=11.5, annual_precip_mm=380.0, coastal_salinity=0.95, mean_temp_c=16.5, years=48.0)
        )

        # Weather real Voronoi crystalline Sierra Granite for Bay 3 moss-on-stone study (ends blurry clay dough look!)
        gen_sierra_granite(arch_dir, res=tex_res)
        gr_alb_s = np.asarray(Image.open(arch_dir / "sierra_granite_2k_albedo.png").convert("RGB"), dtype=np.float32) / 255.0
        gr_alb_l = np.power(np.clip(gr_alb_s, 0.0, 1.0), 2.2)
        gr_nrm   = np.asarray(Image.open(arch_dir / "sierra_granite_2k_normal.png").convert("RGB"), dtype=np.float32) / 255.0
        gr_mr    = np.asarray(Image.open(arch_dir / "sierra_granite_2k_mr.png").convert("RGB"), dtype=np.float32) / 255.0
        gr_h01   = height_from_normal_gl(gr_nrm, macro_sigma_px=1.8)

        st_alb_s = np.asarray(Image.open(arch_dir / "stucco_2k_albedo.png").convert("RGB"), dtype=np.float32) / 255.0
        st_alb_l = np.power(np.clip(st_alb_s, 0.0, 1.0), 2.2) * np.array([0.84, 0.42, 0.24], dtype=np.float32)
        st_nrm   = np.asarray(Image.open(arch_dir / "stucco_2k_normal.png").convert("RGB"), dtype=np.float32) / 255.0
        st_mr    = np.asarray(Image.open(arch_dir / "stucco_2k_mr.png").convert("RGB"), dtype=np.float32) / 255.0
        st_h01   = height_from_normal_gl(st_nrm, macro_sigma_px=1.8)

        w_sierra  = apply_climate_weathering(gr_alb_l, gr_mr[..., 1], gr_mr[..., 0], sierra_clim,  strength=1.45, porosity=0.78, normal_gl=gr_nrm)
        w_coastal = apply_climate_weathering(st_alb_l, st_mr[..., 1], st_mr[..., 0], coastal_clim, strength=1.35, porosity=0.76, normal_gl=st_nrm)

        def _pack_weathered(w_dict: dict, base_h01: np.ndarray, extra_scale: float) -> tuple[Image.Image, Image.Image, Image.Image, np.ndarray]:
            a_lin = np.clip(w_dict["albedo_lin"].detach().cpu().numpy(), 0.0, 1.0)
            alb_im = Image.fromarray(lin_to_srgb_u8(a_lin), mode="RGB")
            nrm_arr = np.clip(w_dict["normal_gl"].detach().cpu().numpy(), 0.0, 1.0)
            nrm_im = Image.fromarray((nrm_arr * 255.0).round().astype(np.uint8), mode="RGB")
            ao_arr = (np.clip(w_dict["ao"].detach().cpu().numpy(), 0.0, 1.0) * 255.0).round().astype(np.uint8)
            rgh_arr = (np.clip(w_dict["roughness"].detach().cpu().numpy(), 0.0, 1.0) * 255.0).round().astype(np.uint8)
            mr_im = Image.fromarray(np.stack([ao_arr, rgh_arr, np.zeros_like(ao_arr)], axis=-1), mode="RGB")
            dh = w_dict["delta_h_mm"].detach().cpu().numpy().astype(np.float32)
            dh_norm = dh / max(float(np.percentile(dh, 99.0)), 1e-4)
            comb_h = smooth_periodic_2d(np.clip(base_h01 * 0.42 + np.clip(dh_norm, 0.0, 1.15) * extra_scale, 0.0, 1.0), 1.8)
            return alb_im, nrm_im, mr_im, comb_h

        for wkey, wdict, bh01, extra_s, wx, wz, disp_m in (
            ("sierra_moss",  w_sierra,  gr_h01, 0.72, B3_X - 4.75, B3_Z + 0.05, 0.0072),
            ("coastal_salt", w_coastal, st_h01, 0.58, B3_X - 2.65, B3_Z + 0.05, 0.0038),
        ):
            alb_i, nrm_i, mr_i, ch01 = _pack_weathered(wdict, bh01, extra_s)
            m_idx = register_pbr_material(materials, images_png, f"Weather_{wkey}", alb_i, nrm_i, mr_i, normal_scale=1.08)
            plinth_h = 0.36
            add_box(mb_plinth, (wx, plinth_h * 0.5, wz), (1.30, plinth_h, 0.94))
            add_box(mb_wall, (wx, plinth_h + 0.015, wz), (1.24, 0.03, 0.88))
            y0 = plinth_h + 0.03

            sph_x, sph_r = wx - 0.31, 0.22
            slb_x, slb_w = wx + 0.27, 0.40
            add_sphere_collar(mb_plinth, (sph_x, y0, wz - 0.02), r_outer=0.145, r_inner=0.115, height=0.028)
            mb_w = MeshBuilder(f"Hero_Weather_{wkey}", m_idx)
            add_displaced_cubesphere(mb_w, (sph_x, y0 + sph_r + 0.008, wz - 0.02), sph_r, ch01, disp_m=disp_m, n_sub=64, uv_rep=1.0)
            add_easel_mounted_slab(mb_w, mb_plinth, slb_x, y0, wz + 0.03, slb_w, slb_w, 0.044, ch01, disp_m=disp_m, tilt_x_deg=24.0, nx=144, ny=144)
            builders.append(mb_w)

        # Center Museum Cutaway Table: 8-Dir Hydraulic Eroded Terrain + Physical Multi-Lithology Geological Splatting!
        rng_t = np.random.default_rng(42)
        mounds = [
            [float(rng_t.uniform(-44, 44)), float(rng_t.uniform(-34, 48)), float(rng_t.uniform(0.22, 0.44)),
             float(rng_t.uniform(1.8, 3.6)), float(rng_t.integers(4, 8)), float(rng_t.uniform(0, 2 * np.pi))]
            for _ in range(28)
        ]
        terrain = UnifiedRootUpliftTerrain(np.asarray(mounds, dtype=np.float32), x0=-55.0, x1=55.0, y0=-45.0, y1=55.0, nx=224, ny=224, erode_steps=85)
        Z_ter = terrain.grid_z[::-1]
        F_acc = terrain.flow_accum[::-1]
        W_dep = terrain.water_depth[::-1]
        Z_norm = (Z_ter - Z_ter.min()) / max(float(Z_ter.max() - Z_ter.min()), 1e-5)

        tr_res = 1024
        dx_ter = (terrain.x1 - terrain.x0) / float(terrain.nx - 1)
        splat = synthesize_terrain_splat_pbr(Z_ter, F_acc, W_dep, dx_ter, tex_res=tr_res, biome="yosemite_valley")
        t_alb = splat["albedo_lin"]
        t_nrm = splat["normal_gl"]
        t_ao = splat["ao"]
        t_rgh = splat["roughness"]

        m_ter = register_pbr_material(
            materials, images_png, "Hero_TerrainPBR",
            Image.fromarray(lin_to_srgb_u8(t_alb), mode="RGB"),
            Image.fromarray((np.clip(t_nrm, 0, 1) * 255).round().astype(np.uint8), mode="RGB"),
            Image.fromarray(np.stack([(t_ao * 255).round().astype(np.uint8), (t_rgh * 255).round().astype(np.uint8), np.zeros((tr_res, tr_res), dtype=np.uint8)], axis=-1), mode="RGB"),
            normal_scale=0.95,
        )
        tx_c, tz_c = B3_X + 0.45, B3_Z - 0.05
        add_box(mb_plinth, (tx_c, 0.20, tz_c), (2.74, 0.40, 2.54))
        mb_ter = MeshBuilder("Hero_HydraulicTerrain", m_ter)
        add_cutaway_heightfield(mb_ter, mb_plinth, (tx_c, 0.0, tz_c), 2.58, 2.38, 0.41, Z_norm * 0.42)
        builders.append(mb_ter)

        # Right Museum Cutaway Table: Rubber-Sheared Glossy Mud Tire Ruts + Standing Puddles + Cloddy Berms
        m = 256
        xm = np.linspace(-1.0, 1.0, m, dtype=np.float32)
        ym = np.linspace(-1.0, 1.0, m, dtype=np.float32)
        Xm, Ym = np.meshgrid(xm, ym)
        rng_m = np.random.default_rng(606)
        fym = np.fft.fftfreq(m)[:, None]
        fxm = np.fft.rfftfreq(m)[None, :]
        km = np.sqrt(fxm * fxm + fym * fym)
        rock_m = np.fft.irfft2(
            np.where(km > 0.012, 1.0 / np.maximum(km, 1e-4) ** 1.9, 0.0)
            * np.exp(-((km / 0.14) ** 2))
            * np.exp(1j * rng_m.uniform(0, 2 * np.pi, km.shape)),
            s=(m, m),
        ).astype(np.float32)
        rock_m = rock_m / max(float(rock_m.std()), 1e-5) * 0.22
        H_soil = (0.85 * np.exp(-((Xm + 0.55) ** 2) / 0.30) - 0.72 * np.exp(-((Ym - 0.08) ** 2 + (Xm - 0.05) ** 2) / 0.28) + rock_m).astype(np.float32)
        clim_rut = solve_climate_fields(H_soil, ClimateConfig(annual_precip_mm=1450.0, wind_speed_ms=4.0, years=20.0))
        moist = clim_rut["soil_moisture"].cpu().numpy().astype(np.float32)
        track_cx = 0.04 + 0.14 * np.sin(Ym * np.pi * 1.15 + 0.3) + 0.035 * np.cos(Ym * np.pi * 2.4)
        wheel_mask = np.clip(
            np.exp(-((Xm - (track_cx - 0.28)) ** 2) / 0.0085) + np.exp(-((Xm - (track_cx + 0.28)) ** 2) / 0.0085),
            0.0, 1.0,
        ).astype(np.float32)
        rut = simulate_tire_rut_wear(H_soil, moist, wheel_mask, passes=32, axle_load_kn=14.0, tread_lugs=True)
        dh_rut = rut["delta_h_m"].cpu().numpy().astype(np.float32)
        comp_m = rut["compaction_mask"].cpu().numpy().astype(np.float32)
        pud_m = rut["puddle_mask"].cpu().numpy().astype(np.float32)
        Z_rut_base = (H_soil - H_soil.min()) / max(float(H_soil.max() - H_soil.min()), 1e-5) * 0.045
        Z_rut_vis = Z_rut_base + (dh_rut - dh_rut.min()) * 0.52

        mr_res = 1024
        dh_hi = np.asarray(Image.fromarray(dh_rut).resize((mr_res, mr_res), Image.Resampling.BICUBIC), dtype=np.float32)
        mo_hi = np.clip(np.asarray(Image.fromarray(moist).resize((mr_res, mr_res), Image.Resampling.BICUBIC), dtype=np.float32), 0.0, 1.0)
        cp_hi = np.clip(np.asarray(Image.fromarray(comp_m).resize((mr_res, mr_res), Image.Resampling.BICUBIC), dtype=np.float32), 0.0, 1.0)
        pd_hi = np.clip(np.asarray(Image.fromarray(pud_m).resize((mr_res, mr_res), Image.Resampling.BICUBIC), dtype=np.float32), 0.0, 1.0)
        soil_clod = _fbm_2d(mr_res, [(28, 0.36), (86, 0.36), (220, 0.28)], seed=777)
        berm_m = np.clip(dh_hi / max(float(dh_hi.max()), 1e-4), 0.0, 1.0)
        wet_rut = np.clip(cp_hi * (0.55 + 0.45 * mo_hi), 0.0, 1.0)
        m_alb = np.stack([
            0.22 - 0.13 * wet_rut - 0.04 * pd_hi + 0.09 * berm_m,
            0.17 - 0.105 * wet_rut - 0.03 * pd_hi + 0.072 * berm_m,
            0.115 - 0.074 * wet_rut - 0.02 * pd_hi + 0.050 * berm_m,
        ], axis=-1) * np.clip(1.0 + 0.16 * soil_clod[..., None] * (1.0 - 0.72 * cp_hi[..., None]), 0.65, 1.35)
        m_h_detail = dh_hi * 0.72 + soil_clod * (0.0026 * (1.0 - 0.80 * cp_hi) + 0.0018 * berm_m)
        m_nrm, m_ao = normal_ao_from_height_2d(m_h_detail, dx_m=1.80 / mr_res, strength=1.10)
        m_nrm = m_nrm * (1.0 - 0.85 * pd_hi[..., None]) + np.array([0.5, 0.5, 1.0], np.float32) * (0.85 * pd_hi[..., None])
        m_rgh = np.clip(0.90 - 0.56 * cp_hi - 0.28 * pd_hi - 0.10 * mo_hi + 0.07 * berm_m, 0.07, 0.96)

        m_rut = register_pbr_material(
            materials, images_png, "Hero_MudRutsPBR",
            Image.fromarray(lin_to_srgb_u8(m_alb), mode="RGB"),
            Image.fromarray((np.clip(m_nrm, 0, 1) * 255).round().astype(np.uint8), mode="RGB"),
            Image.fromarray(np.stack([(m_ao * 255).round().astype(np.uint8), (m_rgh * 255).round().astype(np.uint8), np.zeros((mr_res, mr_res), dtype=np.uint8)], axis=-1), mode="RGB"),
            normal_scale=1.10,
        )
        rx_c, rz_c = B3_X + 3.25, B3_Z - 0.05
        add_box(mb_plinth, (rx_c, 0.20, rz_c), (1.94, 0.40, 1.94))
        mb_rut = MeshBuilder("Hero_TireRuts", m_rut)
        add_cutaway_heightfield(mb_rut, mb_plinth, (rx_c, 0.0, rz_c), 1.80, 1.80, 0.41, Z_rut_vis)
        builders.append(mb_rut)

        # =====================================================================
        # BAY 4: 4-Species Palubicki-Runions Space-Colonization Trees in Greybox Courtyard
        # =====================================================================
        B4_X, B4_Z = BAY4
        add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_cal_white, mb_cal_grey, B4_X, B4_Z, 28.0, 26.0, with_cal_spheres=False)

        print("[4/5] Building 4-Species Palubicki-Runions Space-Colonization Trees in Greybox Courtyard...")
        atlases = make_botanical_foliage_atlases(cache_dir=OUT_DIR / "_flora_cache")
        mat_pine_fol = len(materials)
        materials.append({
            "name": "PonderosaNeedles",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52},
            "doubleSided": True,
        })
        fol_mat_map: dict[str, int] = {"ponderosa_pine": mat_pine_fol}
        for sp_f, akey, cutoff in (("incense_cedar", "cedar", 0.36), ("black_oak", "oak", 0.42), ("white_alder", "alder", 0.42)):
            alb_b, nrm_b = atlases[akey]
            i_a = len(images_png); images_png.append(alb_b)
            i_n = len(images_png); images_png.append(nrm_b)
            fol_mat_map[sp_f] = len(materials)
            materials.append({
                "name": f"Foliage_{sp_f}",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": i_a}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.52},
                "normalTexture": {"index": i_n, "scale": 1.10},
                "alphaMode": "MASK",
                "alphaCutoff": cutoff,
                "doubleSided": True,
            })

        proto_pine = [MeshBuilder(f"Proto_Pine_{k}", mat_pine_fol) for k in range(6)]
        proto_cedar = [MeshBuilder(f"Proto_Cedar_{k}", fol_mat_map["incense_cedar"]) for k in range(3)]
        proto_oak = [MeshBuilder(f"Proto_Oak_{k}", fol_mat_map["black_oak"]) for k in range(3)]
        proto_alder = [MeshBuilder(f"Proto_Alder_{k}", fol_mat_map["white_alder"]) for k in range(3)]
        build_botanical_bough_prototypes(
            proto_pine, proto_cedar, proto_oak, proto_alder,
            sim_to_yup, compute_smooth_normals, crown_density=1.35,
        )
        proto_builders = proto_pine + proto_cedar + proto_oak + proto_alder
        proto_offsets = {"ponderosa_pine": 0, "incense_cedar": 6, "black_oak": 9, "white_alder": 12}

        instanced_nodes: list[tuple[int, list[float], list[float], float]] = []
        tree_specs = [
            ("ponderosa_pine", B4_X - 5.2, 8.8, 0.52, 101),
            ("incense_cedar",  B4_X - 1.7, 8.3, 0.48, 202),
            ("black_oak",      B4_X + 1.8, 7.4, 0.45, 303),
            ("white_alder",    B4_X + 5.1, 7.8, 0.34, 404),
        ]
        # Add 3D understory bracken ferns & bunchgrass tufts around the new flared buttress root collars!
        under_protos = build_understory_flora_prototypes(seed=710)
        mat_under = len(materials)
        materials.append({
            "name": "UnderstoryFlora3D",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.62},
            "doubleSided": True,
        })
        mb_under = MeshBuilder("Hero_Bay4_Understory", mat_under)
        rng_u = np.random.default_rng(711)
        for sp_t, tx, h_m, dbh_m, seed_t in tree_specs:
            add_box(mb_plinth, (tx, 0.05, B4_Z), (1.76, 0.10, 1.76))
            tree = build_species_tree(sp_t, height_m=h_m, dbh_m=dbh_m, seed=seed_t, crown_density=1.35, origin_yup=(tx, 0.095, B4_Z))
            mb_tw = MeshBuilder(f"GreyboxTree_{sp_t}", bark_mat_ids[sp_t])
            mb_tw.add_chunk(tree.wood_pos, tree.wood_nrm, tree.wood_uv, tree.wood_idx, tree.wood_col)
            builders.append(mb_tw)
            p_off = proto_offsets[sp_t]
            for local_pi, trans, quat, scl in tree.boughs:
                instanced_nodes.append((p_off + local_pi, trans, quat, scl))
            for k_u, ukey in enumerate(("bracken_fern", "bracken_fern", "bunchgrass", "bunchgrass", "bunchgrass")):
                Pu, Nu, Uu, Cu, Iu = under_protos[ukey]
                az = k_u * 1.28 + float(rng_u.uniform(-0.35, 0.35))
                rad = 0.44 + float(rng_u.uniform(0.06, 0.34))
                scl_u = float(rng_u.uniform(0.75, 1.15))
                ca_u, sa_u = math.cos(az), math.sin(az)
                Prot = Pu * scl_u
                Px = Prot[:, 0] * ca_u + Prot[:, 2] * sa_u + tx + math.cos(az) * rad
                Pz = -Prot[:, 0] * sa_u + Prot[:, 2] * ca_u + B4_Z + math.sin(az) * rad
                Py = Prot[:, 1] + 0.095
                mb_under.add_chunk(np.stack([Px, Py, Pz], axis=-1).astype(np.float32), Nu, Uu, Iu, Cu)
        builders.append(mb_under)

    builders = [mb_floor, mb_wall, mb_plinth, mb_cambium, mb_chrome, mb_cal_grey, mb_cal_white] + builders
    write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)
    print(f"[LookDev] Synthesized & packed entire 4-bay 3D Greybox Campus in {time.perf_counter() - t0:.2f}s")
    return compute_campus_anchors()


# ---------------------------------------------------------------------------
# Vulkan 1.3 RT Daemon Batch Renderer & Contact Sheet Assembler
# ---------------------------------------------------------------------------

@dataclass
class LightingRig:
    key: str
    label: str
    sun_dir: str
    sun_intensity: float
    sun_color: str
    cloud_cover: float
    sky_exposure: float
    exp_comp: float


LIGHTING_RIGS: list[LightingRig] = [
    LightingRig("noon",     "High Noon Daylight (58 deg)",  "0.38,0.85,0.36",   105000.0, "1.00,0.98,0.95", 0.12, 1.25, 0.25),
    LightingRig("raking",   "Low Raking Gold (14 deg L)",   "-0.90,0.24,0.36",   94000.0, "1.00,0.66,0.35", 0.14, 0.90, 0.50),
    LightingRig("overcast", "Cool Overcast Studio Sky",     "0.20,0.82,0.54",    14000.0, "0.84,0.91,1.00", 0.90, 2.75, 1.85),
    LightingRig("rim",      "Grazing Backlit Rim (14 deg)", "0.68,0.24,-0.69",   86000.0, "0.78,0.87,1.00", 0.20, 0.92, 0.85),
]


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
    stdin_payload = "\n".join(lines) + "\n"

    cmd = [
        str(exe), "--daemon", "--gltf", str(glb_path),
        "--width", str(width), "--height", str(height),
        "--sun-dir", rig.sun_dir,
        "--sun-intensity", str(rig.sun_intensity),
        "--sun-color", rig.sun_color,
        "--cloud-cover", str(rig.cloud_cover),
        "--sky-exposure", str(rig.sky_exposure),
        "--exp-comp", str(rig.exp_comp),
    ]
    proc = subprocess.run(cmd, input=stdin_payload, text=True, capture_output=True, cwd=str(exe.parent))
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise RuntimeError(f"Daemon pass '{rig.key}' failed (exit {proc.returncode})")
    missing = [str(s[4]) for s in shots if not s[4].is_file() or s[4].stat().st_size < 4096]
    if missing:
        raise RuntimeError(f"Daemon pass '{rig.key}' missed outputs: {missing}")
    print(f"  [RT Pass '{rig.key}'] Captured {len(shots)} shots ({width}x{height}) in {time.perf_counter() - t0:.2f}s")


def save_lookdev_sheet(
    panels: list[tuple[str, Path]],
    out_path: Path,
    cols: int,
    tile_size: tuple[int, int],
    banner: str,
) -> None:
    rows = math.ceil(len(panels) / cols)
    tw, th = tile_size
    pad = 10
    lbl_h = 28
    ban_h = 40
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
    draw.text((pad + 4, 9), banner, fill=(235, 240, 248), font=font_b)

    for idx, (label, img_p) in enumerate(panels):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = ban_h + pad + r * (th + lbl_h + pad)
        draw.rectangle([x, y, x + tw, y + lbl_h], fill=(28, 32, 39))
        draw.text((x + 8, y + 5), label, fill=(224, 232, 242), font=font_l)
        im = Image.open(img_p).convert("RGB")
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[Sheet] Saved {out_path} ({W}x{H})")


# ---------------------------------------------------------------------------
# Main LookDev Suite Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Phase-G 3D Greybox LookDev Renderer (Vulkan 1.3 RT)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tex-res", type=int, default=1536)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true", help="Only synthesize & pack the GLB (frees CUDA on exit)")
    ap.add_argument("--reuse-glb", action="store_true", help="Reuse existing greybox_lookdev_campus.glb without re-synthesizing")
    ap.add_argument("--interactive", action="store_true", help="Open the 3D Greybox Campus interactively in Vulkan RT")
    ap.add_argument("--bay", type=int, default=1, choices=(1, 2, 3, 4), help="Starting bay for --interactive mode")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"
    raw_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "greybox_lookdev_campus.glb"

    if args.build_only:
        for stale in args.out_dir.glob("greybox_lookdev_campus.glb*.aether*"):
            stale.unlink()
        build_lookdev_campus_glb(glb_path, tex_res=args.tex_res)
        return 0

    if not args.reuse_glb or not glb_path.is_file():
        build_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--out-dir", str(args.out_dir), "--tex-res", str(args.tex_res), "--build-only",
        ]
        rc = subprocess.call(build_cmd)
        if rc != 0:
            raise RuntimeError(f"GLB synthesis subprocess failed (exit {rc})")
    anchors = compute_campus_anchors()
    exe = find_engine_exe()

    if args.interactive:
        bay_cams = {
            1: (f"{BAY1[0]-2.4:.2f},2.25,{BAY1[1]+4.9:.2f}",   f"{BAY1[0]:.2f},0.65,{BAY1[1]-0.08:.2f}"),
            2: (f"{BAY2[0]-2.6:.2f},2.55,{BAY2[1]+5.8:.2f}",   f"{BAY2[0]:.2f},0.78,{BAY2[1]-0.08:.2f}"),
            3: (f"{BAY3[0]+0.2:.2f},2.60,{BAY3[1]+6.2:.2f}",   f"{BAY3[0]-0.2:.2f},0.55,{BAY3[1]:.2f}"),
            4: (f"{BAY4[0]:.2f},4.50,{BAY4[1]+18.0:.2f}",      f"{BAY4[0]:.2f},4.40,{BAY4[1]:.2f}"),
        }
        cpos, ctgt = bay_cams[args.bay]
        cmd = [
            str(exe), "--gltf", str(glb_path),
            "--cam-pos", cpos, "--cam-target", ctgt,
            "--sun-dir", "-0.90,0.24,0.36", "--sun-intensity", "94000",
            "--sun-color", "1.0,0.66,0.35", "--exp-comp", "0.50",
        ]
        return subprocess.call(cmd, cwd=str(exe.parent))

    print(f"[5/5] Rendering 4 Lighting Passes x 36 Crisp 1280x720 Shots via {exe.name}...")
    spp = args.spp

    shots_by_rig: dict[str, list[tuple[str, tuple[float, float, float], tuple[float, float, float], float, Path, int, str | None]]] = {
        r.key: [] for r in LIGHTING_RIGS
    }

    def add_shot(rig_key: str, fname: str, pos: tuple[float, float, float], tgt: tuple[float, float, float], focal: float, weather_cmd: str | None = None) -> Path:
        p = raw_dir / f"{fname}.png"
        shots_by_rig[rig_key].append((fname, pos, tgt, focal, p, spp, weather_cmd))
        return p

    # --- Sheet 01: Bay 1 Architectural 6 Materials x 4 Lights & Angles ---
    B1_X, B1_Z = BAY1
    s1_panels = [
        ("Noon Daylight — 3/4 Establishing",          add_shot("noon",     "b1_noon",     (B1_X - 2.45, 2.35, B1_Z + 5.05), (B1_X, 0.66, B1_Z - 0.08), 36.0)),
        ("Low Raking Gold (14°) — Grazing Side",      add_shot("raking",   "b1_raking",   (B1_X + 3.85, 1.48, B1_Z + 4.20), (B1_X - 0.05, 0.65, B1_Z - 0.08), 36.0)),
        ("Cool Overcast Sky — High 45° Inspection",   add_shot("overcast", "b1_overcast", (B1_X + 0.00, 3.85, B1_Z + 3.65), (B1_X, 0.55, B1_Z - 0.08), 34.0)),
        ("Grazing Backlit Rim — Opposite 3/4",        add_shot("rim",      "b1_rim",      (B1_X - 3.75, 1.55, B1_Z + 4.25), (B1_X + 0.05, 0.66, B1_Z - 0.08), 36.0)),
    ]

    # --- Sheet 02: Bay 1 Uncropped 3D Macro Close-Ups (16 cm air gap, solid easels, zero clipping!) ---
    s2_panels = []
    for key, title in (
        ("asphalt",  "Asphalt Weathered (DEM + FFT Fracture)"),
        ("concrete", "Concrete Broom (Jointless Sph + Sidewalk Slab)"),
        ("stucco",   "California Stucco (Bingham + MPM Silica)"),
        ("gravel",   "Roof Gravel (Bloore-Domokos 3D DEM)"),
        ("iron",     "Cast Iron (Pilling-Bedworth + K-M Patina)"),
        ("sand",     "Coastal Sand (Duran Aeolian + DEM Grains)"),
    ):
        ax, ay, az = anchors[f"arch_{key}"]
        p = add_shot("raking", f"cu_arch_{key}", (ax + 0.14, ay + 0.44, az + 1.54), (ax - 0.01, ay - 0.01, az), 48.0)
        s2_panels.append((title, p))

    # --- Sheet 03: Bay 2 Barks & Woods x 4 Lights & Angles ---
    B2_X, B2_Z = BAY2
    s3_panels = [
        ("Noon Daylight — 3/4 Establishing",          add_shot("noon",     "b2_noon",     (B2_X - 2.65, 2.65, B2_Z + 5.95), (B2_X, 0.78, B2_Z - 0.10), 34.0)),
        ("Low Raking Gold (14°) — Grazing Side",      add_shot("raking",   "b2_raking",   (B2_X + 4.60, 1.60, B2_Z + 4.95), (B2_X - 0.10, 0.76, B2_Z - 0.08), 34.0)),
        ("Cool Overcast Sky — High 45° Inspection",   add_shot("overcast", "b2_overcast", (B2_X + 0.00, 4.65, B2_Z + 4.75), (B2_X, 0.65, B2_Z - 0.08), 32.0)),
        ("Grazing Backlit Rim — Low Front-Left",      add_shot("rim",      "b2_rim",      (B2_X - 4.45, 1.62, B2_Z + 4.95), (B2_X + 0.05, 0.78, B2_Z - 0.08), 34.0)),
    ]

    # --- Sheet 04: Bay 2 Uncropped 3D Macro Close-Ups ---
    s4_panels = []
    for sp, title in (
        ("ponderosa_pine",      "Ponderosa Pine Bark (Trunk + Peel)"),
        ("incense_cedar",       "Incense Cedar Bark (Trunk + Peel)"),
        ("white_alder",         "White Alder Bark (Lenticels)"),
        ("black_oak",           "Black Oak Bark (Trunk + Peel)"),
        ("california_fan_palm", "California Fan Palm (Fibrous Rings)"),
    ):
        ax, ay, az = anchors[f"bark_{sp}"]
        p = add_shot("raking", f"cu_bark_{sp}", (ax + 0.18, ay + 0.42, az + 1.88), (ax - 0.01, ay + 0.00, az), 46.0)
        s4_panels.append((title, p))
    for wsp, title in (
        ("scots_pine",   "Scots Pine (3D Solid + Carved Sphere)"),
        ("white_oak",    "White Oak (3D Solid + Carved Sphere)"),
        ("black_walnut", "Black Walnut (3D Solid + Carved Sphere)"),
    ):
        ax, ay, az = anchors[f"wood_{wsp}"]
        p = add_shot("raking", f"cu_wood_{wsp}", (ax + 0.18, ay + 0.44, az + 1.50), (ax, ay - 0.01, az), 48.0)
        s4_panels.append((title, p))

    # --- Sheet 05: Bay 3 Weathering + Cutaway Terrain + Wet-Mud Chevron Tire Ruts ---
    mx, my, mz = anchors["weather_sierra_moss"]
    sx, sy, sz = anchors["weather_coastal_salt"]
    tx, ty, tz = anchors["terrain"]
    rx, ry, rz = anchors["ruts"]
    s5_panels = [
        ("Sierra Moss on Stone (ODLA 3D) — Raking Gold",     add_shot("raking", "b3_moss",     (mx + 0.14, my + 0.44, mz + 1.54), (mx - 0.01, my - 0.01, mz), 48.0)),
        ("Coastal Salt on Ochre Stucco (Dorsey 3D) — Gold",  add_shot("raking", "b3_salt",     (sx + 0.14, sy + 0.44, sz + 1.54), (sx - 0.01, sy - 0.01, sz), 48.0)),
        ("Hydraulic Eroded Terrain & Roots — Raking Gold",   add_shot("raking", "b3_ter_gold", (tx + 1.75, ty + 1.40, tz + 2.45), (tx, ty - 0.04, tz), 45.0)),
        ("Hydraulic Eroded Terrain & Roots — High Noon",     add_shot("noon",   "b3_ter_noon", (tx - 1.45, ty + 2.25, tz + 2.15), (tx, ty - 0.05, tz), 42.0)),
        ("Wet-Mud Chevron Tire Ruts (45% Berm) — Gold",      add_shot("raking", "b3_rut_gold", (rx + 1.15, ry + 1.15, rz + 1.75), (rx, ry - 0.05, rz), 48.0)),
        ("Wet-Mud Chevron Tire Ruts — Backlit Wet Specular", add_shot("rim",    "b3_rut_rim",  (rx - 1.10, ry + 0.92, rz + 1.78), (rx, ry - 0.05, rz), 50.0)),
    ]

    # --- Sheet 06: Bay 4 Palubicki-Runions 4-Species Trees ---
    fx, fy, fz = anchors["flora"]
    s6_panels = [
        ("Noon Daylight — Courtyard Front",                add_shot("noon",     "b4_noon",     (fx + 0.0, 4.5, fz + 18.0), (fx, 4.4, fz), 36.0)),
        ("Low Raking Gold (14°) — Dramatic Side",          add_shot("raking",   "b4_raking",   (fx + 7.0, 3.9, fz + 16.5), (fx - 0.2, 4.3, fz), 36.0)),
        ("Cool Overcast Sky — High Canopy Angle",          add_shot("overcast", "b4_overcast", (fx - 2.2, 8.6, fz + 16.2), (fx, 4.1, fz), 35.0)),
        ("Grazing Backlit Rim — Translucent Foliage",      add_shot("rim",      "b4_rim",      (fx - 6.2, 3.5, fz + 16.6), (fx + 0.2, 4.3, fz), 36.0)),
    ]

    # --- Sheet 07: Multi-Angle Grazing Silhouette & Rain-Slicked Wet Puddles ---
    s7_panels = [
        ("Eye-Level Front (f=36mm)",                           add_shot("raking", "b1_ang_front", (B1_X + 0.00, 1.22, B1_Z + 5.10), (B1_X + 0.00, 0.62, B1_Z - 0.05), 36.0)),
        ("Ultra-Low 10° Grazing Silhouette (Easel-Mounted)",   add_shot("raking", "b1_ang_low",   (B1_X - 3.65, 0.68, B1_Z + 2.25), (B1_X + 0.45, 0.60, B1_Z + 0.35), 50.0)),
        ("High 52° Bird's-Eye Plinth Audit (f=34mm)",          add_shot("noon",   "b1_ang_high",  (B1_X + 0.00, 4.25, B1_Z + 2.95), (B1_X + 0.00, 0.50, B1_Z - 0.08), 34.0)),
        ("Rain-Slicked Wet Puddles (Backlit Fresnel RT)",      add_shot("rim",    "b1_ang_wet",   (B1_X - 3.05, 1.24, B1_Z + 3.95), (B1_X + 0.15, 0.56, B1_Z - 0.10), 36.0, weather_cmd="weather 0.30 0.52 0.38 0.25")),
    ]

    for rig in LIGHTING_RIGS:
        run_daemon_pass(exe, glb_path, rig, shots_by_rig[rig.key], width=1280, height=720)

    save_lookdev_sheet(s1_panels, args.out_dir / "01_architectural_4lights.png",        cols=2, tile_size=(1024, 576), banner="Simulature 3D Greybox 01 — 6 Architectural Physics Materials (4 Lighting Moods & Angles | Vulkan 1.3 RT)")
    save_lookdev_sheet(s2_panels, args.out_dir / "02_architectural_closeups_3d.png",    cols=3, tile_size=(820, 462),  banner="Simulature 3D Greybox 02 — Architectural Macro Close-Ups (Grounded Spheres + Easel Slabs | Raking Gold RT)")
    save_lookdev_sheet(s3_panels, args.out_dir / "03_bark_wood_4lights.png",            cols=2, tile_size=(1024, 576), banner="Simulature 3D Greybox 03 — 5 Displaced Bark Trunks & 3 Volumetric Woods (4 Lighting Moods & Angles)")
    save_lookdev_sheet(s4_panels, args.out_dir / "04_bark_wood_closeups_3d.png",        cols=4, tile_size=(640, 360),  banner="Simulature 3D Greybox 04 — Species-True Bark Trunks & Corner-Matched 3D Volumetric Wood Macro Close-Ups")
    save_lookdev_sheet(s5_panels, args.out_dir / "05_weather_terrain_mechanics_3d.png", cols=3, tile_size=(820, 462),  banner="Simulature 3D Greybox 05 — 3D Displaced Climate Weathering, Eroded Terrain & Wet-Mud Chevron Tire Ruts")
    save_lookdev_sheet(s6_panels, args.out_dir / "06_flora_greybox_4lights.png",        cols=2, tile_size=(1024, 576), banner="Simulature 3D Greybox 06 — Palubicki-Runions 4-Species Trees in Neutral Greybox Courtyard (4 Lighting Moods)")
    save_lookdev_sheet(s7_panels, args.out_dir / "07_angles_and_grazing_study.png",     cols=2, tile_size=(1024, 576), banner="Simulature 3D Greybox 07 — Multi-Angle Grazing Silhouette & Rain-Slicked Wet Specular Study (Vulkan 1.3 RT)")

    print(f"\n[PASS] 10_greybox_3d_lookdev: 36 RT shots (1280x720) -> 7 contact sheets in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
