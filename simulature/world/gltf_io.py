"""Engine-Agnostic glTF 2.0 (.glb) World Serializer & Vulkan RT Multi-View Render Harness."""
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
    img.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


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


def write_glb(
    builders: list[MeshBuilder],
    proto_builders: list[MeshBuilder],
    instanced_nodes: list[tuple[int, list[float], list[float], float | list[float] | tuple[float, float, float]]],
    materials: list[dict],
    images_png: list[bytes],
    out_path: Path,
) -> dict[str, int | float]:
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
    image_bytes = 0
    for img_b in images_png:
        image_bytes += len(img_b)
        bv_idx = append_bytes(img_b)
        gltf_images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        gltf_textures.append({"source": len(gltf_images) - 1, "sampler": 0})

    gltf_meshes, gltf_nodes = [], []
    unique_verts = 0
    unique_tris = 0
    geometry_bytes = 0

    def emit_mesh(mb: MeshBuilder) -> tuple[int | None, int, list[float] | None]:
        nonlocal unique_verts, unique_tris, geometry_bytes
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
        unique_verts += len(P)
        unique_tris += ntris
        raw_p, raw_n, raw_u, raw_c, raw_i = P.tobytes(), N.tobytes(), U.tobytes(), C.tobytes(), I.tobytes()
        geometry_bytes += len(raw_p) + len(raw_n) + len(raw_u) + len(raw_c) + len(raw_i)
        bv_p = append_bytes(raw_p, target=34962)
        bv_n = append_bytes(raw_n, target=34962)
        bv_u = append_bytes(raw_u, target=34962)
        bv_c = append_bytes(raw_c, target=34962)
        bv_i = append_bytes(raw_i, target=34963)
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
        "asset": {"version": "2.0", "generator": "Simulature World Engine"},
        "scene": 0,
        "scenes": [{"name": "SimulatureWorld", "nodes": list(range(len(gltf_nodes)))}],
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
            amode = materials[mat_i].get("alphaMode") if (mat_i is not None and 0 <= mat_i < len(materials)) else None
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


WORLD_LIGHTS: dict[str, WorldLightPreset] = {
    "golden_afternoon": WorldLightPreset("golden_afternoon", "-0.74,0.40,0.54", 128000.0, "1.00,0.90,0.76", 0.36, 1.62, 1.08, "agx", 1.06, 1.02, 0.0024),
    "clear_day":        WorldLightPreset("clear_day",        "0.42,0.76,0.49",  124000.0, "1.00,0.97,0.93", 0.24, 1.40, 0.82, "agx", 1.05, 1.02, 0.0020),
    "desert_sun":       WorldLightPreset("desert_sun",       "-0.76,0.42,0.49", 132000.0, "1.00,0.92,0.80", 0.22, 1.35, 0.78, "agx", 1.06, 1.00, 0.0022),
    "tropical_canopy":  WorldLightPreset("tropical_canopy",  "0.26,0.84,0.47",  122000.0, "1.00,0.96,0.89", 0.36, 1.48, 1.08, "agx", 1.05, 1.03, 0.0038),
    "pnw_dappled":      WorldLightPreset("pnw_dappled",      "-0.58,0.48,0.66", 118000.0, "1.00,0.95,0.88", 0.42, 1.55, 1.12, "agx", 1.05, 1.02, 0.0040),
    "arctic_low":       WorldLightPreset("arctic_low",       "-0.78,0.28,0.56",  92000.0, "0.94,0.96,1.00", 0.30, 1.30, 0.52, "agx", 1.05, 1.02, 0.0030),
    "winter_crisp":     WorldLightPreset("winter_crisp",     "-0.60,0.42,0.68", 100000.0, "0.95,0.96,1.00", 0.26, 1.30, 0.52, "agx", 1.05, 1.02, 0.0026),
    "autumn_gold":      WorldLightPreset("autumn_gold",      "-0.76,0.34,0.55", 118000.0, "1.00,0.80,0.58", 0.28, 1.35, 0.92, "agx", 1.06, 1.04, 0.0026),
}


def find_engine_exe() -> Path:
    env_p = os.environ.get("CYBRVYBE_ENGINE_EXE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    sim_root = Path(__file__).resolve().parents[2]
    parent = sim_root.parent
    for cand in (
        parent / "cybrvybe-isla" / "build-fast" / "cybrvybe_engine.exe",
        parent / "cybrvybe-engine" / "build-fast" / "cybrvybe_engine.exe",
        parent / "cybrvybe-engine" / "build" / "Release" / "cybrvybe_engine.exe",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("cybrvybe_engine.exe not found (set CYBRVYBE_ENGINE_EXE).")


def run_world_rt_shots(
    glb_path: Path,
    light: WorldLightPreset,
    shots: list[tuple],
    *,
    width: int = 1024,
    height: int = 640,
    exe: Path | None = None,
) -> None:
    exe = exe or find_engine_exe()
    t0 = time.perf_counter()
    lines: list[str] = []
    for shot in shots:
        if len(shot) >= 8:
            _key, pos, tgt, focal, out_p, spp, wcmd, cloud_ovr = shot[:8]
        else:
            _key, pos, tgt, focal, out_p, spp, wcmd = shot[:7]
            cloud_ovr = None
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if wcmd:
            lines.append(wcmd)
        if cloud_ovr is not None:
            lines.append(f"daylight 1.0 {light.sun_intensity:.1f} {float(cloud_ovr):.3f}")
        lines.append(f"cam {pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f} {tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f} {focal:.1f}")
        lines.append(f"png {out_p} {spp}")
        if cloud_ovr is not None:
            lines.append(f"daylight 1.0 {light.sun_intensity:.1f} {light.cloud_cover:.3f}")
        if wcmd:
            lines.append("weather 0 0 0")
    lines.append("quit")
    cmd = [
        str(exe), "--daemon", "--gltf", str(glb_path),
        "--width", str(width), "--height", str(height),
        "--sun-dir", light.sun_dir, "--sun-intensity", str(light.sun_intensity),
        "--sun-color", light.sun_color, "--cloud-cover", str(light.cloud_cover),
        "--sky-exposure", str(light.sky_exposure), "--exp-comp", str(light.exp_comp),
        "--tone-mapper", light.tone_mapper, "--contrast", str(light.contrast),
        "--saturation", str(light.saturation),
    ]
    if light.fog_density > 0.0:
        cmd.extend(["--fog", str(light.fog_density)])
    proc = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, cwd=str(exe.parent))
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
