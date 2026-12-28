"""Engine-Agnostic glTF 2.0 (.glb) World Serializer & Vulkan RT Multi-View Render Harness."""
from __future__ import annotations

import hashlib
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


class MeshBuilder:
    """Accumulates triangle mesh chunks (positions, normals, UVs, vertex colors, indices) for a single material."""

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
        self.geometry_of: MeshBuilder | None = None  # reuse the buffers of this builder (another material, same mesh)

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


def png_bytes_from_img(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def png_bytes_from_height16(img: Image.Image) -> bytes:
    """Serialize a 16-bit grayscale heightmap losslessly as 16-bit PNG (`I;16`) for `cybrvybe-engine` R16_UNORM."""
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint16:
        u16 = arr
    elif np.issubdtype(arr.dtype, np.floating):
        u16 = np.rint(np.clip(arr, 0.0, 1.0) * 65535.0).astype(np.uint16)
    elif arr.dtype == np.uint8:
        u16 = (arr.astype(np.uint16) * 257)
    else:
        u16 = np.clip(arr, 0, 65535).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(u16).save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def load_height16_img(path: Path, size: int | None = None) -> Image.Image:
    """Load a 16-bit PNG heightmap, optionally resizing cleanly in float32 while preserving full 16-bit precision."""
    im = Image.open(path)
    arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint16 or arr.max() > 255:
        f32 = np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
    else:
        f32 = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    if size is not None and (f32.shape[1] != size or f32.shape[0] != size):
        f_im = Image.fromarray(f32, mode="F").resize((int(size), int(size)), Image.Resampling.BILINEAR)
        f32 = np.clip(np.asarray(f_im, dtype=np.float32), 0.0, 1.0)
    u16 = np.rint(f32 * 65535.0).astype(np.uint16)
    return Image.fromarray(u16)


def lin_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-6), 1.0 / 2.4) - 0.055)
    return (np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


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
    emissive_factor: list[float] | None = None,
    emissive_strength: float | None = None,
    height_img: Image.Image | None = None,
    detail_normal_img: Image.Image | None = None,
    cybr_surface: dict | None = None,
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
    if emissive_factor is not None:
        mat["emissiveFactor"] = [float(c) for c in emissive_factor[:3]]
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
    if emissive_factor is not None and emissive_strength is not None:
        exts["KHR_materials_emissive_strength"] = {"emissiveStrength": float(emissive_strength)}
    if exts:
        mat["extensions"] = exts
    if height_img is not None or detail_normal_img is not None or cybr_surface is not None:
        cs = dict(cybr_surface) if cybr_surface is not None else {}
        if height_img is not None:
            i_h = len(images_png)
            images_png.append(png_bytes_from_height16(height_img))
            cs["heightTexture"] = i_h
        if detail_normal_img is not None:
            i_dn = len(images_png)
            images_png.append(png_bytes_from_img(detail_normal_img.convert("RGB")))
            cs["detailNormalTexture"] = i_dn
        mat["extras"] = {"cybr_surface": cs}
    materials.append(mat)
    return m_idx


def register_triplet_pack(
    materials: list[dict],
    images_png: list[bytes],
    name: str,
    pack_dir: Path,
    stem: str,
    *,
    tex_size: int = 1024,
    metallic_factor: float = 0.0,
    normal_scale: float = 0.95,
    ao_strength: float = 0.85,
    **optical_kwargs,
) -> int:
    alb = Image.open(pack_dir / f"{stem}_albedo.png").convert("RGB").resize((tex_size, tex_size), Image.Resampling.LANCZOS)
    nrm = Image.open(pack_dir / f"{stem}_normal.png").convert("RGB").resize((tex_size, tex_size), Image.Resampling.LANCZOS)
    mr = Image.open(pack_dir / f"{stem}_mr.png").convert("RGB").resize((tex_size, tex_size), Image.Resampling.LANCZOS)
    return register_pbr_material(
        materials, images_png, name, alb, nrm, mr,
        metallic_factor=metallic_factor, normal_scale=normal_scale, ao_strength=ao_strength,
        **optical_kwargs,
    )


def _split_u16(P: np.ndarray, N: np.ndarray, U: np.ndarray, C: np.ndarray, I: np.ndarray, limit: int = 65535) -> list[tuple[np.ndarray, ...]]:
    """Cut a mesh into parts of fewer than `limit` vertices, so that their indices fit 16 bits. Triangles are never altered."""
    if len(P) < limit:
        return [(P, N, U, C, I)]
    tri = I.reshape(-1, 3)
    tri = tri[np.argsort(tri.min(axis=1), kind="stable")]  # neighbours in the buffer share vertices: few are duplicated
    out, start = [], 0
    while start < len(tri):
        lo, hi = 1, len(tri) - start
        while lo < hi:  # longest run of triangles that references fewer than `limit` vertices
            mid = (lo + hi + 1) // 2
            if len(np.unique(tri[start : start + mid])) < limit:
                lo = mid
            else:
                hi = mid - 1
        used, inv = np.unique(tri[start : start + lo], return_inverse=True)
        out.append((P[used], N[used], U[used], C[used], inv.reshape(-1).astype(np.uint32)))
        start += lo
    return out


def _is_glossy(mat: dict) -> bool:
    """Surfaces that mirror their surroundings show normal steps of half a degree; bark, leaves and soil do not."""
    ext = mat.get("extensions", {})
    return bool({"KHR_materials_transmission", "KHR_materials_clearcoat"} & set(ext)) or mat.get("pbrMetallicRoughness", {}).get("metallicFactor", 0.0) > 0.5


def _pack_normals(N: np.ndarray, glossy: bool) -> tuple[bytes, int, int]:
    """`(bytes, componentType, stride)`: signed normalized 16-bit (0.002 deg) for glossy surfaces, 8-bit (< 0.4 deg) otherwise."""
    q, dt, ctype = (32767.0, np.int16, 5122) if glossy else (127.0, np.int8, 5120)
    packed = np.zeros((len(N), 4), dt)  # glTF aligns every element to 4 bytes
    packed[:, :3] = np.rint(np.clip(N, -1.0, 1.0) * q)
    return packed.tobytes(), ctype, packed.itemsize * 4


def _pack_colours(C: np.ndarray) -> tuple[bytes, int]:
    """`(bytes, componentType)` of COLOR_0: 8-bit where a step stays below ~1.6 % of the tone, 16-bit below that, float above 1."""
    if C.min() < 0.0 or C.max() > 1.0:
        return C.tobytes(), 5126
    if C[:, :3].min() >= 0.25:
        return np.rint(C * 255.0).astype(np.uint8).tobytes(), 5121
    return np.rint(C * 65535.0).astype(np.uint16).tobytes(), 5123


def _weld_exploded_mesh(
    P: np.ndarray,
    N: np.ndarray,
    U: np.ndarray,
    C: np.ndarray,
    I: np.ndarray,
    glossy: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Losslessly weld bit-identical quantized vertices on exploded meshes (e.g. crease-split boulders).

    Only activates when `len(P) > 0.72 * len(I)` (unindexed / triangle-soup meshes) so already-indexed meshes
    incur zero overhead. Preserves every exact output position, quantized normal, UV, and quantized color.
    """
    if len(P) < 120 or len(P) <= int(0.72 * len(I)):
        return P, N, U, C, I
    n_q = 32767.0 if glossy else 127.0
    n_dt = np.int16 if glossy else np.int8
    nq = np.rint(np.clip(N, -1.0, 1.0) * n_q).astype(n_dt)
    if C.min() < 0.0 or C.max() > 1.0:
        cq = np.ascontiguousarray(C, dtype=np.float32)
        c_dt = np.float32
    elif C[:, :3].min() >= 0.25:
        cq = np.rint(C * 255.0).astype(np.uint8)
        c_dt = np.uint8
    else:
        cq = np.rint(C * 65535.0).astype(np.uint16)
        c_dt = np.uint16
    pf = np.ascontiguousarray(P, dtype=np.float32)
    uf = np.ascontiguousarray(U, dtype=np.float32)
    # Build compact structured key per vertex and run exact byte-level deduplication
    rec_dt = np.dtype([
        ("p", np.float32, (3,)),
        ("n", n_dt, (3,)),
        ("u", np.float32, (2,)),
        ("c", c_dt, (4,)),
    ])
    rec = np.empty(len(P), dtype=rec_dt)
    rec["p"] = pf
    rec["n"] = nq
    rec["u"] = uf
    rec["c"] = cq
    _, first_idx, inv = np.unique(rec.view(np.dtype((np.void, rec.dtype.itemsize))), return_index=True, return_inverse=True)
    if len(first_idx) >= int(0.95 * len(P)):
        return P, N, U, C, I
    # Preserve deterministic vertex ordering for spatial cache coherence in `_split_u16`
    order = np.argsort(first_idx, kind="stable")
    inv_remap = np.empty(len(order), dtype=np.uint32)
    inv_remap[order] = np.arange(len(order), dtype=np.uint32)
    keep = first_idx[order]
    new_I = inv_remap[inv[I]].astype(np.uint32)
    return P[keep], N[keep], U[keep], C[keep], new_I


def _dedup_and_prune_materials(
    builders: list[MeshBuilder],
    proto_builders: list[MeshBuilder],
    instanced_nodes: list[tuple[int, list[float], list[float], float | list[float] | tuple[float, float, float]]],
    materials: list[dict],
    images_png: list[bytes],
) -> tuple[list[dict], list[bytes], dict[int, int]]:
    """Prune unused materials & images and deduplicate identical PNG payloads by BLAKE2b content hash."""
    used_proto = {pi for pi, _, _, _ in instanced_nodes}
    used_mats: set[int] = set()
    for mb in builders:
        if mb._vcount > 0 or mb.geometry_of is not None:
            if 0 <= mb.mat_idx < len(materials):
                used_mats.add(mb.mat_idx)
    for pi, pb in enumerate(proto_builders):
        if pi in used_proto and (pb._vcount > 0 or pb.geometry_of is not None):
            if 0 <= pb.mat_idx < len(materials):
                used_mats.add(pb.mat_idx)

    if not used_mats:
        return [], [], {}

    # Preserve helper layer materials referenced via extras.cybr_surface (by name or index)
    name_to_idx: dict[str, int] = {
        str(m.get("name", "")).lower(): idx for idx, m in enumerate(materials) if m.get("name")
    }
    queue = list(used_mats)
    while queue:
        mi = queue.pop()
        cs = materials[mi].get("extras", {}).get("cybr_surface")
        if not isinstance(cs, dict):
            continue
        for lk in ("layerTopMaterial", "layerCavityMaterial", "layerMacroMaterial"):
            ref = cs.get(lk)
            target_idx = None
            if isinstance(ref, str) and ref:
                target_idx = name_to_idx.get(ref.lower())
            elif isinstance(ref, int) and not isinstance(ref, bool) and 0 <= ref < len(materials):
                target_idx = ref
            if target_idx is not None and target_idx not in used_mats:
                used_mats.add(target_idx)
                queue.append(target_idx)

    old_to_new_mat: dict[int, int] = {}
    new_materials: list[dict] = []
    img_hash_to_new: dict[bytes, int] = {}
    new_images: list[bytes] = []

    def _remap_img_index(old_i: int) -> int:
        if not (0 <= old_i < len(images_png)):
            return old_i
        raw = images_png[old_i]
        h = hashlib.blake2b(raw, digest_size=16).digest()
        ni = img_hash_to_new.get(h)
        if ni is None:
            ni = len(new_images)
            img_hash_to_new[h] = ni
            new_images.append(raw)
        return ni

    def _remap_tex(tex_obj: dict | None) -> dict | None:
        if tex_obj is None or "index" not in tex_obj:
            return tex_obj
        out_t = dict(tex_obj)
        out_t["index"] = _remap_img_index(int(tex_obj["index"]))
        return out_t

    sorted_used = sorted(used_mats)
    for new_idx, old_m in enumerate(sorted_used):
        old_to_new_mat[old_m] = new_idx

    for old_m in sorted_used:
        m_copy = json.loads(json.dumps(materials[old_m]))
        pbr = m_copy.get("pbrMetallicRoughness")
        if isinstance(pbr, dict):
            if "baseColorTexture" in pbr:
                pbr["baseColorTexture"] = _remap_tex(pbr["baseColorTexture"])
            if "metallicRoughnessTexture" in pbr:
                pbr["metallicRoughnessTexture"] = _remap_tex(pbr["metallicRoughnessTexture"])
        if "normalTexture" in m_copy:
            m_copy["normalTexture"] = _remap_tex(m_copy["normalTexture"])
        if "occlusionTexture" in m_copy:
            m_copy["occlusionTexture"] = _remap_tex(m_copy["occlusionTexture"])
        if "emissiveTexture" in m_copy:
            m_copy["emissiveTexture"] = _remap_tex(m_copy["emissiveTexture"])
        extras = m_copy.get("extras")
        if isinstance(extras, dict) and isinstance(extras.get("cybr_surface"), dict):
            cs = extras["cybr_surface"]
            for tk in ("heightTexture", "heightImage", "detailNormalTexture", "detailNormalImage"):
                if tk in cs and isinstance(cs[tk], int) and not isinstance(cs[tk], bool):
                    cs[tk] = _remap_img_index(int(cs[tk]))
            for lk in ("layerTopMaterial", "layerCavityMaterial", "layerMacroMaterial"):
                if lk in cs and isinstance(cs[lk], int) and not isinstance(cs[lk], bool):
                    cs[lk] = old_to_new_mat.get(int(cs[lk]), cs[lk])
        new_materials.append(m_copy)

    return new_materials, new_images, old_to_new_mat


def write_glb(
    builders: list[MeshBuilder],
    proto_builders: list[MeshBuilder],
    instanced_nodes: list[tuple[int, list[float], list[float], float | list[float] | tuple[float, float, float]]],
    materials: list[dict],
    images_png: list[bytes],
    out_path: Path,
    *,
    dedup_images: bool = True,
    weld_exploded: bool = True,
) -> dict[str, int | float]:
    if dedup_images:
        materials_out, images_out, mat_remap = _dedup_and_prune_materials(
            builders, proto_builders, instanced_nodes, materials, images_png
        )
    else:
        materials_out, images_out = materials, images_png
        mat_remap = {i: i for i in range(len(materials))}

    bin_chunks: list[bytes] = []
    byte_offset = 0
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def append_bytes(raw: bytes, target: int | None = None, stride: int | None = None) -> int:
        nonlocal byte_offset
        pad = (4 - (len(raw) % 4)) % 4
        bv = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        if stride is not None:
            bv["byteStride"] = stride
        idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(raw + (b"\x00" * pad))
        byte_offset += len(raw) + pad
        return idx

    gltf_images, gltf_textures = [], []
    image_bytes = 0
    for img_b in images_out:
        image_bytes += len(img_b)
        bv_idx = append_bytes(img_b)
        gltf_images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        gltf_textures.append({"source": len(gltf_images) - 1, "sampler": 0})

    gltf_meshes, gltf_nodes = [], []
    unique_verts = 0
    unique_tris = 0
    geometry_bytes = 0
    shared_geometry: dict[int, tuple[list[dict], int]] = {}  # id(builder) -> (glTF primitives, triangles) of an emitted mesh

    def emit_mesh(mb: MeshBuilder) -> tuple[int | None, int, list[float] | None]:
        nonlocal unique_verts, unique_tris, geometry_bytes
        mapped_mat = mat_remap.get(mb.mat_idx, mb.mat_idx)
        if mb.geometry_of is not None and id(mb.geometry_of) in shared_geometry:
            # Same buffers under another material: costs a mesh entry in the JSON, no geometry bytes
            prims, ntris = shared_geometry[id(mb.geometry_of)]
            gltf_meshes.append({"name": mb.name, "primitives": [{**prim, "material": mapped_mat} for prim in prims]})
            return len(gltf_meshes) - 1, ntris, None
        res = mb.finalize()
        if res is None:
            return None, 0, None
        P, N, U, C, I = res
        trans = None
        if mb.recenter:
            center = (0.5 * (P.min(axis=0) + P.max(axis=0))).astype(np.float32)
            P = (P - center[None, :]).astype(np.float32)
            trans = [float(center[0]), float(center[1]), float(center[2])]
        glossy = _is_glossy(materials_out[mapped_mat]) if 0 <= mapped_mat < len(materials_out) else True
        mat_cs = (materials_out[mapped_mat].get("extras") or {}).get("cybr_surface") if 0 <= mapped_mat < len(materials_out) else None
        has_disp = isinstance(mat_cs, dict) and abs(float(mat_cs.get("displacementScale", 0.0))) > 1e-6
        if weld_exploded:
            P, N, U, C, I = _weld_exploded_mesh(P, N, U, C, I, glossy)
        ntris = len(I) // 3
        unique_tris += ntris
        prims = []
        # Never split a geometrically-displaced mesh into multiple u16 primitives (an artificial split seam
        # creates open boundaries across which conformal height displacement can pull apart!).
        chunks = [(P, N, U, C, I)] if has_disp else _split_u16(P, N, U, C, I)
        for p, n, u, c, i in chunks:
            unique_verts += len(p)
            raw_n, n_type, n_stride = _pack_normals(n, glossy)
            raw_c, c_type = _pack_colours(c)
            use_u32 = (len(p) >= 65535) or (int(i.max()) >= 65535 if len(i) else False)
            i_raw = i.astype(np.uint32).tobytes() if use_u32 else i.astype(np.uint16).tobytes()
            i_ctype = 5125 if use_u32 else 5123
            raws = (p.tobytes(), raw_n, u.tobytes(), raw_c, i_raw)
            geometry_bytes += sum(len(r) for r in raws)
            first = len(accessors)
            accessors.append({
                "bufferView": append_bytes(raws[0], target=34962), "componentType": 5126, "count": len(p), "type": "VEC3",
                "min": p.min(axis=0).tolist(), "max": p.max(axis=0).tolist(),
            })
            accessors.append({"bufferView": append_bytes(raws[1], target=34962, stride=n_stride), "componentType": n_type, "normalized": True, "count": len(p), "type": "VEC3"})
            accessors.append({"bufferView": append_bytes(raws[2], target=34962), "componentType": 5126, "count": len(p), "type": "VEC2"})
            accessors.append({"bufferView": append_bytes(raws[3], target=34962), "componentType": c_type, "count": len(p), "type": "VEC4", **({} if c_type == 5126 else {"normalized": True})})
            accessors.append({"bufferView": append_bytes(raws[4], target=34963), "componentType": i_ctype, "count": len(i), "type": "SCALAR"})
            prims.append({
                "attributes": {"POSITION": first, "NORMAL": first + 1, "TEXCOORD_0": first + 2, "COLOR_0": first + 3},
                "indices": first + 4,
                "material": mapped_mat,
            })
        m_idx = len(gltf_meshes)
        gltf_meshes.append({"name": mb.name, "primitives": prims})
        if trans is None:
            shared_geometry[id(mb)] = (prims, ntris)
        return m_idx, ntris, trans

    for mb in builders:
        m_idx, _, trans = emit_mesh(mb)
        if m_idx is not None:
            nd = {"name": mb.name, "mesh": m_idx}
            if trans is not None:
                nd["translation"] = trans
            gltf_nodes.append(nd)

    proto_mesh_ids, proto_tris = [], []
    used_proto_set = {pi for pi, _, _, _ in instanced_nodes}
    for pi_idx, pb in enumerate(proto_builders):
        if pi_idx not in used_proto_set:
            proto_mesh_ids.append(None)
            proto_tris.append(0)
            continue
        m_idx, nt, _ = emit_mesh(pb)
        proto_mesh_ids.append(m_idx)
        proto_tris.append(nt)

    inst_eff = 0
    for proto_i, trans, rot, scl in instanced_nodes:
        m_idx = proto_mesh_ids[proto_i]
        if m_idx is None:
            continue
        s_vec = list(scl) if isinstance(scl, (tuple, list)) else [float(scl), float(scl), float(scl)]
        # 0.1 mm positions and 1e-6 quaternions: full float64 decimals would only bloat the JSON chunk by megabytes
        gltf_nodes.append({
            "mesh": m_idx,
            # 1 mm, 0.01 deg and 0.1 % are below a pixel in every view; more digits cost ~0.7 MB of JSON per forest
            "translation": [round(float(c), 3) for c in trans],
            "rotation": [round(float(c), 4) for c in rot],
            "scale": [round(float(c), 3) for c in s_vec],
        })
        inst_eff += proto_tris[proto_i]

    ext_used: set[str] = {"KHR_mesh_quantization"} if gltf_meshes else set()  # integer normals
    for m in materials_out:
        for ext_k in m.get("extensions", {}).keys():
            ext_used.add(ext_k)

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "Simulature World Engine"},
        "scene": 0,
        "scenes": [{"name": "SimulatureWorld", "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": materials_out,
        "textures": gltf_textures,
        "images": gltf_images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": byte_offset}],
    }
    if ext_used:
        gltf["extensionsUsed"] = sorted(ext_used)
    if "KHR_mesh_quantization" in ext_used:
        gltf["extensionsRequired"] = ["KHR_mesh_quantization"]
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
    primitive_instances = 0
    opaque_primitive_instances = 0
    masked_primitive_instances = 0
    for nd in gltf_nodes:
        mi = nd.get("mesh")
        if mi is None:
            continue
        for prim in gltf_meshes[mi].get("primitives", []):
            primitive_instances += 1
            mat_i = prim.get("material")
            amode = materials_out[mat_i].get("alphaMode") if (mat_i is not None and 0 <= mat_i < len(materials_out)) else None
            if amode == "MASK":
                masked_primitive_instances += 1
            else:
                opaque_primitive_instances += 1

    mb_sz = out_path.stat().st_size / 1e6
    print(
        f"[World GLB] Wrote {out_path.name} ({mb_sz:.2f} MB, {len(gltf_meshes)} BLAS, "
        f"{len(gltf_nodes)} nodes, {unique_tris + inst_eff:,} effective RT tris)"
    )
    print(
        f"  [Payload] geo={geometry_bytes/1e6:.2f}MB img={image_bytes/1e6:.2f}MB json={len(json_bytes)/1e6:.2f}MB | "
        f"uniq={unique_verts:,}V/{unique_tris:,}T | prim_inst={primitive_instances:,} "
        f"(opaque={opaque_primitive_instances:,}, mask={masked_primitive_instances:,})"
    )
    return {
        "mb": round(mb_sz, 2),
        "blas": len(gltf_meshes),
        "nodes": len(gltf_nodes),
        "effective_tris": unique_tris + inst_eff,
        "total_bytes": total_len,
        "json_bytes": len(json_bytes),
        "bin_bytes": len(bin_blob),
        "geometry_bytes": geometry_bytes,
        "image_bytes": image_bytes,
        "unique_verts": unique_verts,
        "unique_tris": unique_tris,
        "primitive_instances": primitive_instances,
        "opaque_primitive_instances": opaque_primitive_instances,
        "masked_primitive_instances": masked_primitive_instances,
    }


@dataclass(frozen=True)
class WorldLightPreset:
    key: str
    sun_dir: str
    sun_intensity: float
    sun_color: str
    cloud_cover: float
    sky_exposure: float
    exp_comp: float
    tone_mapper: str = "agx"
    contrast: float = 1.05
    saturation: float = 1.02
    fog_density: float = 0.0024


# The engine integrates fog only above a density of 0.004: every preset stays over it, or distance has no haze at all.
# Scenic rigs keep the sun at 14-22 deg: raking light models relief, and the sky (`SKY_ENV_INTENSITY`) only fills shadows.
WORLD_LIGHTS: dict[str, WorldLightPreset] = {
    "golden_afternoon": WorldLightPreset("golden_afternoon", "-0.76,0.37,0.54", 172000.0, "1.00,0.86,0.68", 0.34, 1.62, 1.14, "agx", 1.12, 1.04, 0.0050),
    "clear_day":        WorldLightPreset("clear_day",        "0.58,0.50,0.56",  160000.0, "1.00,0.93,0.83", 0.26, 1.34, 0.98, "agx", 1.12, 1.04, 0.0043),
    "desert_sun":       WorldLightPreset("desert_sun",       "-0.78,0.36,0.50", 174000.0, "1.00,0.89,0.73", 0.20, 1.30, 0.84, "agx", 1.12, 1.03, 0.0042),
    "tropical_canopy":  WorldLightPreset("tropical_canopy",  "0.50,0.56,0.54",  160000.0, "1.00,0.93,0.81", 0.38, 1.44, 0.98, "agx", 1.11, 1.03, 0.0062),
    "pnw_dappled":      WorldLightPreset("pnw_dappled",      "-0.62,0.38,0.65", 170000.0, "1.00,0.90,0.77", 0.44, 1.50, 1.34, "agx", 1.10, 1.02, 0.0078),
    "arctic_low":       WorldLightPreset("arctic_low",       "-0.80,0.24,0.55", 145000.0, "1.00,0.90,0.77", 0.30, 1.30, 0.50, "agx", 1.10, 1.00, 0.0047),
    "winter_crisp":     WorldLightPreset("winter_crisp",     "-0.64,0.33,0.68", 148000.0, "1.00,0.92,0.82", 0.26, 1.30, 0.60, "agx", 1.10, 1.00, 0.0044),
    "autumn_gold":      WorldLightPreset("autumn_gold",      "-0.78,0.29,0.54", 162000.0, "1.00,0.81,0.60", 0.28, 1.33, 0.86, "agx", 1.12, 1.03, 0.0052),
}

# Radiance scale of the sky dome (`--env-intensity`) per rig: about a third less than an overcast fill
SKY_ENV_INTENSITY: dict[str, float] = {
    "golden_afternoon": 9600.0, "clear_day": 9200.0, "desert_sun": 8800.0, "tropical_canopy": 10400.0,
    "pnw_dappled": 10600.0, "winter_crisp": 8400.0, "arctic_low": 8200.0, "autumn_gold": 9400.0,
}


def find_engine_exe() -> Path:
    env_p = os.environ.get("CYBRVYBE_ENGINE_EXE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    sim_root = Path(__file__).resolve().parents[2]
    parent = sim_root.parent
    # Upstream first: the copy in cybrvybe-isla is older and opens the aperture of `--dof` without shortening the shutter,
    # which overexposes the shot by a factor of about 30
    for cand in (
        parent / "cybrvybe-engine" / "build-fast" / "cybrvybe_engine.exe",
        parent / "cybrvybe-engine" / "build" / "Release" / "cybrvybe_engine.exe",
        parent / "cybrvybe-isla" / "build-fast" / "cybrvybe_engine.exe",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("cybrvybe_engine.exe not found (set CYBRVYBE_ENGINE_EXE).")


class ReferenceDaemonSession:
    """Persistent `--daemon --reference` Vulkan path-tracer session.

    Loads a GLB once into Vulkan BLAS/TLAS and handles multiple `daylight`, `cam`, and `png` commands
    interactively without paying GLB import, PNG decode, or BVH build overhead between shots.
    """

    def __init__(
        self,
        glb_path: Path,
        light: WorldLightPreset,
        *,
        width: int,
        height: int,
        env_map_path: Path,
        env_intensity: float,
        exe: Path | None = None,
    ) -> None:
        self.glb_path = Path(glb_path)
        self.light = light
        self.width = int(width)
        self.height = int(height)
        self.env_map_path = Path(env_map_path)
        self.env_intensity = float(env_intensity)
        self.exe = exe or find_engine_exe()
        self.proc: subprocess.Popen[str] | None = None
        self.startup_s: float = 0.0

    def __enter__(self) -> ReferenceDaemonSession:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self.proc is not None:
            return
        t0 = time.perf_counter()
        cmd = [
            str(self.exe), "--daemon", "--reference", "--gltf", str(self.glb_path.resolve()),
            "--width", str(self.width), "--height", str(self.height),
            "--sun-dir", self.light.sun_dir, "--sun-intensity", str(self.light.sun_intensity),
            "--sun-color", self.light.sun_color, "--cloud-cover", "0.0",
            "--sky-exposure", str(self.light.sky_exposure), "--exp-comp", str(self.light.exp_comp),
            "--tone-mapper", self.light.tone_mapper, "--contrast", str(self.light.contrast),
            "--saturation", str(self.light.saturation),
            "--env-map", str(self.env_map_path.resolve()), "--env-intensity", f"{self.env_intensity:.1f}",
        ]
        if self.light.fog_density > 0.0:
            cmd.extend(["--fog", str(self.light.fog_density)])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(self.exe.parent),
        )
        # Issue a cheap daylight no-op to block until GLB import & BLAS/TLAS build finish
        self._send(f"daylight {self.env_intensity:.1f} {self.light.sun_intensity:.1f} 0.000", "OK daylight")
        self.startup_s = time.perf_counter() - t0

    def _send(self, line: str, expect_prefix: str) -> str:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        logs: list[str] = []
        while True:
            out = self.proc.stdout.readline()
            if not out:
                err_tail = self.proc.stderr.read()[-1500:] if self.proc.stderr else ""
                raise RuntimeError(f"Daemon exited unexpectedly during '{line}'.\nstdout={logs[-10:]}\nstderr={err_tail}")
            s = out.strip()
            logs.append(s)
            if s.startswith(expect_prefix):
                return s
            if s.startswith("ERR "):
                raise RuntimeError(f"Daemon error on '{line}': {s}")

    def set_daylight(self, env_intensity: float, sun_intensity: float, cloud_cover: float = 0.0) -> str:
        self.env_intensity = float(env_intensity)
        return self._send(f"daylight {float(env_intensity):.1f} {float(sun_intensity):.1f} {float(cloud_cover):.3f}", "OK daylight")

    def render_shot(
        self,
        pos: list[float] | tuple[float, float, float],
        tgt: list[float] | tuple[float, float, float],
        focal_mm: float,
        out_path: Path,
        spp: int,
    ) -> float:
        t0 = time.perf_counter()
        out_p = Path(out_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        self._send(f"cam {pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f} {tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f} {float(focal_mm):.2f}", "OK cam")
        self._send(f"png {out_p} {int(spp)}", "OK png")
        return time.perf_counter() - t0

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=10.0)
        except Exception:
            self.proc.kill()
        finally:
            self.proc = None


def run_world_rt_shots(
    glb_path: Path,
    light: WorldLightPreset,
    shots: list[tuple],
    *,
    width: int = 1024,
    height: int = 640,
    exe: Path | None = None,
    env_map_path: Path | None = None,
    env_intensity: float | None = None,
) -> None:
    """Render `shots` of one world: tuples `(key, pos, target, focal_mm, png, spp, weather[, cloud_cover[, dof_fstop[, exposure_gain]]])`.

    The daemon has no command for the aperture, but every `cam` keeps the f-number it was started with and focuses on its
    target. Shots are therefore grouped by `dof_fstop`, in order of first appearance, with one engine session per group;
    without an f-number everything is in focus. The engine scales the shutter with the aperture, so exposure stays equal.
    `exposure_gain` multiplies the exposure of the rig for one shot, as a photographer opens up inside a forest; it too is fixed
    per session."""
    exe = exe or find_engine_exe()
    t0 = time.perf_counter()
    use_env_hdr = env_map_path is not None and Path(env_map_path).is_file()
    # The HDR already holds its clouds. Any cover above zero makes the engine draw its hash-noise layer over it, which has
    # straight cliffs across the sky, and dims the sun by the same factor.
    cloud_cover = 0.0 if use_env_hdr else light.cloud_cover
    sessions: dict[tuple[float | None, float], list[str]] = {}
    for shot in shots:
        _key, pos, tgt, focal, out_p, spp, wcmd, cloud_ovr, fstop, gain = (*shot, None, None, None)[:10]
        lines = sessions.setdefault((None if fstop is None else float(fstop), 1.0 if gain is None else float(gain)), [])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if wcmd:
            lines.append(wcmd)
        if (not use_env_hdr) and (cloud_ovr is not None):
            lines.append(f"daylight 1.0 {light.sun_intensity:.1f} {float(cloud_ovr):.3f}")
        lines.append(f"cam {pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f} {tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f} {focal:.1f}")
        lines.append(f"png {out_p} {spp}")
        if (not use_env_hdr) and (cloud_ovr is not None):
            lines.append(f"daylight 1.0 {light.sun_intensity:.1f} {light.cloud_cover:.3f}")
        if wcmd:
            lines.append("weather 0 0 0")
    cmd = [
        str(exe), "--daemon", "--gltf", str(glb_path),
        "--width", str(width), "--height", str(height),
        "--sun-dir", light.sun_dir, "--sun-intensity", str(light.sun_intensity),
        "--sun-color", light.sun_color, "--cloud-cover", str(cloud_cover),
        "--sky-exposure", str(light.sky_exposure),
        "--tone-mapper", light.tone_mapper, "--contrast", str(light.contrast),
        "--saturation", str(light.saturation),
    ]
    if use_env_hdr:
        cmd.extend(["--env-map", str(Path(env_map_path).resolve())])
        if env_intensity is not None:
            cmd.extend(["--env-intensity", f"{float(env_intensity):.1f}"])
    if light.fog_density > 0.0:
        cmd.extend(["--fog", str(light.fog_density)])
    for (fstop, gain), lines in sessions.items():
        lens = ["--exp-comp", str(round(light.exp_comp * gain, 3))]
        lens += [] if fstop is None else ["--dof", "--fstop", f"{fstop:g}"]
        proc = subprocess.run([*cmd, *lens], input="\n".join([*lines, "quit"]) + "\n", text=True, capture_output=True, cwd=str(exe.parent))
        if proc.returncode != 0:
            raise RuntimeError(f"World RT pass '{light.key}' failed:\n{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}")
    print(f"  [World RT '{light.key}'] Captured {len(shots)} views ({width}x{height}) in {time.perf_counter() - t0:.2f}s")


def save_multiview_sheet(
    panels: list[tuple[str, Path | Image.Image]],
    out_path: Path,
    *,
    cols: int = 3,
    tile_size: tuple[int, int] = (720, 450),
    banner: str = "Simulature Real-Scale Living Biome (6 Views)",
) -> Path:
    rows = math.ceil(len(panels) / cols)
    tw, th = tile_size
    pad, lbl_h, ban_h = 10, 28, 42
    W = cols * tw + (cols + 1) * pad
    H = ban_h + rows * (th + lbl_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font_b = ImageFont.truetype("segoeui.ttf", 19)
        font_l = ImageFont.truetype("segoeui.ttf", 14)
    except OSError:
        font_b = ImageFont.load_default()
        font_l = ImageFont.load_default()
    draw.rectangle([0, 0, W, ban_h], fill=(22, 26, 33))
    draw.text((pad + 6, 10), banner.replace("\u2014", "-").replace("\u2013", "-"), fill=(238, 242, 248), font=font_b)
    for idx, (label, src) in enumerate(panels):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = ban_h + pad + r * (th + lbl_h + pad)
        draw.rectangle([x, y, x + tw, y + lbl_h], fill=(27, 32, 40))
        draw.text((x + 8, y + 5), label.replace("\u2014", "-").replace("\u2013", "-"), fill=(226, 234, 244), font=font_l)
        im = src.convert("RGB") if isinstance(src, Image.Image) else Image.open(src).convert("RGB")
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + lbl_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[MultiView Sheet] Saved {out_path} ({W}x{H})")
    return out_path
