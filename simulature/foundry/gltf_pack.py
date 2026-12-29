"""Watertight glTF 2.0 (.glb) asset packager wired for cybrvybe-engine's 224-byte MaterialGPU."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class MeshAsset:
    name: str
    positions: np.ndarray          # (N, 3) float32, Y-up meters
    normals: np.ndarray            # (N, 3) float32
    uvs: np.ndarray                # (N, 2) float32
    indices: np.ndarray            # (M,) uint32
    material_index: int = 0
    colors: np.ndarray | None = None  # optional (N, 4) float32 RGBA
    translation: tuple[float, float, float] | None = None
    rotation: tuple[float, float, float, float] | None = None  # xyzw quaternion
    scale: tuple[float, float, float] | None = None


@dataclass
class MeshInstance:
    """Lightweight glTF node referencing an existing mesh index in the meshes list."""
    name: str
    mesh_index: int
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class PBRMaterialSpec:
    name: str
    base_color_png: bytes | None = None
    normal_png: bytes | None = None
    orm_png: bytes | None = None          # R=AO, G=Roughness, B=Metallic
    height16_png: bytes | None = None     # 16-bit lossless I;16 PNG
    detail_normal_png: bytes | None = None
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    roughness_factor: float = 1.0
    metallic_factor: float = 0.0
    normal_scale: float = 1.0
    ao_strength: float = 1.0
    alpha_mode: str = "OPAQUE"            # "OPAQUE", "MASK", or "BLEND"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    transmission: float = 0.0             # KHR_materials_transmission (0..1, e.g. clear creek water = 0.96)
    ior: float | None = None              # KHR_materials_ior (e.g. water = 1.333)
    attenuation_color: tuple[float, float, float] | None = None   # KHR_materials_volume Beer-Lambert color
    attenuation_distance: float | None = None
    cybr_surface: dict[str, Any] = field(default_factory=dict)


def count_open_boundary_edges(positions: np.ndarray, indices: np.ndarray, weld_mm: float = 0.2) -> int:
    """Count non-watertight boundary/non-manifold edges after position welding (0 == watertight)."""
    inv = 1000.0 / max(weld_mm, 1e-4)
    q = np.round(positions.astype(np.float64) * inv).astype(np.int64)
    # Map unique quantized positions to integer IDs
    _, inv_idx = np.unique(q, axis=0, return_inverse=True)
    tris = inv_idx[indices.reshape(-1, 3)]
    # Ignore degenerate zero-area welded triangles
    valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    tris = tris[valid]
    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.concatenate([e0, e1, e2], axis=0)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts != 2))


def write_glb(
    out_path: Path,
    meshes: list[MeshAsset],
    materials: list[PBRMaterialSpec],
    instances: list[MeshInstance] | None = None,
) -> dict[str, Any]:
    """Pack meshes and PBR materials (with material.extras.cybr_surface) into a single .glb."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_images: list[dict[str, Any]] = []
    gltf_textures: list[dict[str, Any]] = []
    gltf_materials: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    gltf_nodes: list[dict[str, Any]] = []
    used_extensions: set[str] = set()
    byte_off = 0

    def add_bv(data: bytes, target: int | None = None) -> int:
        nonlocal byte_off
        pad = (4 - (len(data) % 4)) % 4
        bi = len(buffer_views)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": byte_off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_chunks.append(data + b"\x00" * pad)
        byte_off += len(data) + pad
        return bi

    # Deduplicate identical PNG blobs across materials
    tex_cache: dict[int, int] = {}

    def add_png_tex(png_bytes: bytes | None) -> int | None:
        if png_bytes is None:
            return None
        key = hash(png_bytes)
        if key in tex_cache:
            return tex_cache[key]
        bv = add_bv(png_bytes)
        img_i = len(gltf_images)
        gltf_images.append({"bufferView": bv, "mimeType": "image/png"})
        tex_i = len(gltf_textures)
        gltf_textures.append({"source": img_i})
        tex_cache[key] = tex_i
        return tex_i

    for mat in materials:
        pbr: dict[str, Any] = {
            "baseColorFactor": list(mat.base_color_factor),
            "metallicFactor": float(mat.metallic_factor),
            "roughnessFactor": float(mat.roughness_factor),
        }
        t_bc = add_png_tex(mat.base_color_png)
        t_orm = add_png_tex(mat.orm_png)
        t_nrm = add_png_tex(mat.normal_png)
        t_h16 = add_png_tex(mat.height16_png)
        t_det = add_png_tex(mat.detail_normal_png)

        if t_bc is not None:
            pbr["baseColorTexture"] = {"index": t_bc}
        if t_orm is not None:
            pbr["metallicRoughnessTexture"] = {"index": t_orm}

        m_dict: dict[str, Any] = {"name": mat.name, "pbrMetallicRoughness": pbr}
        if mat.alpha_mode and mat.alpha_mode != "OPAQUE":
            m_dict["alphaMode"] = mat.alpha_mode
            if mat.alpha_mode == "MASK":
                m_dict["alphaCutoff"] = float(mat.alpha_cutoff)
        if mat.double_sided:
            m_dict["doubleSided"] = True
        if t_nrm is not None:
            m_dict["normalTexture"] = {"index": t_nrm, "scale": float(mat.normal_scale)}
        if t_orm is not None and mat.ao_strength > 0.0:
            # Packed ORM.r -> zero extra texture fetch in cybrvybe-engine (MAT_SF_USE_ORM_AO)
            m_dict["occlusionTexture"] = {"index": t_orm, "strength": float(mat.ao_strength)}

        exts: dict[str, Any] = {}
        if mat.transmission > 0.0:
            exts["KHR_materials_transmission"] = {"transmissionFactor": float(mat.transmission)}
            used_extensions.add("KHR_materials_transmission")
        if mat.ior is not None:
            exts["KHR_materials_ior"] = {"ior": float(mat.ior)}
            used_extensions.add("KHR_materials_ior")
        if mat.attenuation_color is not None or mat.attenuation_distance is not None:
            vol: dict[str, Any] = {"thicknessFactor": 1.0}
            if mat.attenuation_color is not None:
                vol["attenuationColor"] = [float(c) for c in mat.attenuation_color]
            if mat.attenuation_distance is not None:
                vol["attenuationDistance"] = float(mat.attenuation_distance)
            exts["KHR_materials_volume"] = vol
            used_extensions.add("KHR_materials_volume")
        if exts:
            m_dict["extensions"] = exts

        surf = dict(mat.cybr_surface)
        if t_h16 is not None:
            surf["heightTexture"] = t_h16
        if t_det is not None:
            surf["detailNormalTexture"] = t_det
        if surf:
            m_dict["extras"] = {"cybr_surface": surf}
        gltf_materials.append(m_dict)

    total_tris = 0
    for mesh in meshes:
        pos = np.ascontiguousarray(mesh.positions, dtype=np.float32)
        nrm = np.ascontiguousarray(mesh.normals, dtype=np.float32)
        uv = np.ascontiguousarray(mesh.uvs, dtype=np.float32)
        idx = np.ascontiguousarray(mesh.indices, dtype=np.uint32)
        total_tris += len(idx) // 3

        bv_p = add_bv(pos.tobytes(), 34962)
        bv_n = add_bv(nrm.tobytes(), 34962)
        bv_u = add_bv(uv.tobytes(), 34962)
        bv_i = add_bv(idx.tobytes(), 34963)

        ap = len(accessors)
        accessors.append({
            "bufferView": bv_p, "componentType": 5126, "count": len(pos), "type": "VEC3",
            "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist(),
        })
        an = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        au = len(accessors)
        accessors.append({"bufferView": bv_u, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        ai = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5125, "count": len(idx), "type": "SCALAR"})

        attrs: dict[str, int] = {"POSITION": ap, "NORMAL": an, "TEXCOORD_0": au}
        if mesh.colors is not None:
            col = np.ascontiguousarray(mesh.colors, dtype=np.float32)
            bv_c = add_bv(col.tobytes(), 34962)
            ac = len(accessors)
            accessors.append({"bufferView": bv_c, "componentType": 5126, "count": len(col), "type": "VEC4"})
            attrs["COLOR_0"] = ac

        mi = len(gltf_meshes)
        gltf_meshes.append({
            "name": mesh.name,
            "primitives": [{"attributes": attrs, "indices": ai, "material": int(mesh.material_index)}],
        })
        node: dict[str, Any] = {"name": mesh.name, "mesh": mi}
        if mesh.translation is not None:
            node["translation"] = [float(x) for x in mesh.translation]
        if mesh.rotation is not None:
            node["rotation"] = [float(x) for x in mesh.rotation]
        if mesh.scale is not None:
            node["scale"] = [float(x) for x in mesh.scale]
        gltf_nodes.append(node)

    if instances:
        for inst in instances:
            if not (0 <= inst.mesh_index < len(gltf_meshes)):
                raise IndexError(f"MeshInstance {inst.name} references invalid mesh_index={inst.mesh_index}")
            total_tris += len(meshes[inst.mesh_index].indices) // 3
            gltf_nodes.append({
                "name": inst.name,
                "mesh": int(inst.mesh_index),
                "translation": [float(x) for x in inst.translation],
                "rotation": [float(x) for x in inst.rotation],
                "scale": [float(x) for x in inst.scale],
            })

    bin_blob = b"".join(bin_chunks)
    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "simulature-v2-foundry"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "textures": gltf_textures,
        "images": gltf_images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if used_extensions:
        gltf["extensionsUsed"] = sorted(used_extensions)
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * jpad
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_blob), b"BIN\x00"))
        f.write(bin_blob)

    return {
        "glb_path": str(out_path),
        "glb_mb": round(out_path.stat().st_size / 1e6, 2),
        "triangles": total_tris,
        "materials": len(gltf_materials),
        "textures": len(gltf_textures),
    }


def load_glb_kit(glb_path: Path) -> tuple[list[MeshAsset], list[PBRMaterialSpec]]:
    """Load a self-contained Simulature Tier A .glb kit back into MeshAsset + PBRMaterialSpec lists."""
    blob = Path(glb_path).read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", blob, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Not a valid glTF 2.0 .glb file: {glb_path}")
    j_len, j_type = struct.unpack_from("<I4s", blob, 12)
    assert j_type == b"JSON"
    gltf = json.loads(blob[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<I4s", blob, b_off)
    assert b_type == b"BIN\x00"
    bin_buf = blob[b_off + 8 : b_off + 8 + b_len]

    bvs = gltf.get("bufferViews", [])
    accs = gltf.get("accessors", [])
    imgs = gltf.get("images", [])
    texs = gltf.get("textures", [])

    def _read_bv(bv_idx: int) -> bytes:
        bv = bvs[bv_idx]
        s = bv.get("byteOffset", 0)
        return bin_buf[s : s + bv["byteLength"]]

    def _read_tex_png(tex_idx: int | None) -> bytes | None:
        if tex_idx is None:
            return None
        img_i = texs[tex_idx]["source"]
        return _read_bv(imgs[img_i]["bufferView"])

    def _read_acc(acc_idx: int) -> np.ndarray:
        a = accs[acc_idx]
        raw = _read_bv(a["bufferView"])
        off = a.get("byteOffset", 0)
        ct_map = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
        nc_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        dt = ct_map[a["componentType"]]
        nc = nc_map[a["type"]]
        arr = np.frombuffer(raw, dtype=dt, count=a["count"] * nc, offset=off).copy()
        return arr if nc == 1 else arr.reshape(a["count"], nc)

    materials: list[PBRMaterialSpec] = []
    for m in gltf.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        bc_i = pbr.get("baseColorTexture", {}).get("index")
        mr_i = pbr.get("metallicRoughnessTexture", {}).get("index")
        nm_i = m.get("normalTexture", {}).get("index")
        surf_raw = dict(m.get("extras", {}).get("cybr_surface", {}))
        h16_i = surf_raw.pop("heightTexture", None)
        det_i = surf_raw.pop("detailNormalTexture", None)
        exts = m.get("extensions", {})
        vol = exts.get("KHR_materials_volume", {})
        materials.append(PBRMaterialSpec(
            name=m.get("name", "Mat"),
            base_color_png=_read_tex_png(bc_i),
            normal_png=_read_tex_png(nm_i),
            orm_png=_read_tex_png(mr_i),
            height16_png=_read_tex_png(h16_i),
            detail_normal_png=_read_tex_png(det_i),
            base_color_factor=tuple(pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])),
            roughness_factor=float(pbr.get("roughnessFactor", 1.0)),
            metallic_factor=float(pbr.get("metallicFactor", 0.0)),
            normal_scale=float(m.get("normalTexture", {}).get("scale", 1.0)),
            ao_strength=float(m.get("occlusionTexture", {}).get("strength", 1.0)),
            alpha_mode=str(m.get("alphaMode", "OPAQUE")),
            alpha_cutoff=float(m.get("alphaCutoff", 0.5)),
            double_sided=bool(m.get("doubleSided", False)),
            transmission=float(exts.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0)),
            ior=exts.get("KHR_materials_ior", {}).get("ior"),
            attenuation_color=tuple(vol["attenuationColor"]) if "attenuationColor" in vol else None,
            attenuation_distance=vol.get("attenuationDistance"),
            cybr_surface=surf_raw,
        ))

    meshes: list[MeshAsset] = []
    for g_mesh in gltf.get("meshes", []):
        prim = g_mesh["primitives"][0]
        attrs = prim["attributes"]
        pos = _read_acc(attrs["POSITION"]).astype(np.float32)
        nrm = _read_acc(attrs["NORMAL"]).astype(np.float32)
        uv = _read_acc(attrs["TEXCOORD_0"]).astype(np.float32)
        idx = _read_acc(prim["indices"]).astype(np.uint32)
        col = _read_acc(attrs["COLOR_0"]).astype(np.float32) if "COLOR_0" in attrs else None
        meshes.append(MeshAsset(
            name=g_mesh.get("name", "Mesh"),
            positions=pos,
            normals=nrm,
            uvs=uv,
            indices=idx,
            material_index=int(prim.get("material", 0)),
            colors=col,
        ))

    return meshes, materials
