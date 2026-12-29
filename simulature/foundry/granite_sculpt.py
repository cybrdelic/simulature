"""Gate 1 Asset Foundry: Sierra Nevada Granodiorite Boulder & Cliff Overhang Module.

Orchestrates headless Blender 4.5 high-poly volumetric sculpting & OptiX 4K baking,
packs ORM (R=RayTraced AO, G=Roughness, B=0), synthesizes a tileable high-frequency
quartz/feldspar RNM micro-detail normal map, verifies watertightness (0 open edges),
and builds a cybrvybe-engine-ready MeshAsset + PBRMaterialSpec (or standalone .glb).
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from simulature.foundry.blender_runner import run_blender_script
from simulature.foundry.gltf_pack import (
    MeshAsset,
    PBRMaterialSpec,
    count_open_boundary_edges,
    write_glb,
)

_BLENDER_WORKER = Path(__file__).parent / "_blender_granite_sculpt.py"


def _make_granite_rnm_detail_normal_png(res: int = 512, seed: int = 77) -> bytes:
    """Synthesize a periodic tileable sub-millimeter quartz/feldspar fracture micro-grain RNM normal."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
    acc = np.zeros((res, res), dtype=np.float32)
    wsum = 0.0
    for freq, amp in [(16, 0.25), (32, 0.30), (64, 0.28), (128, 0.22), (256, 0.16)]:
        grid = rng.random((freq, freq), dtype=np.float32)
        fx, fy = xx * freq, yy * freq
        x0, y0 = np.floor(fx).astype(np.int32) % freq, np.floor(fy).astype(np.int32) % freq
        x1, y1 = (x0 + 1) % freq, (y0 + 1) % freq
        tx, ty = fx - np.floor(fx), fy - np.floor(fy)
        ux, uy = tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty)
        v = ((grid[y0, x0] * (1 - ux) + grid[y0, x1] * ux) * (1 - uy) +
             (grid[y1, x0] * (1 - ux) + grid[y1, x1] * ux) * uy)
        # Slight angular crystal-facet sharpening
        acc += np.abs(v * 2.0 - 1.0) * amp
        wsum += amp
    h = acc / max(wsum, 1e-6)
    strength = 11.0
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _pack_orm_png(ao_path: Path, rough_path: Path, height16_path: Path, out_path: Path) -> bytes:
    """Pack R=Combined Macro RayTraced AO * Micro-Cavity AO, G=Roughness, B=0 into a single glTF ORM texture."""
    ao = np.asarray(Image.open(ao_path).convert("L"), dtype=np.float32) / 255.0
    rgh = np.asarray(Image.open(rough_path).convert("L"), dtype=np.uint8)
    h16 = np.asarray(Image.open(height16_path), dtype=np.float32) / 65535.0
    if ao.shape != rgh.shape:
        rgh = np.asarray(Image.open(rough_path).convert("L").resize((ao.shape[1], ao.shape[0])), dtype=np.uint8)
    if h16.shape != ao.shape:
        h16 = np.asarray(Image.open(height16_path).resize((ao.shape[1], ao.shape[0])), dtype=np.float32) / 65535.0
    # Combine true ray-traced macro AO with micro-crevice height occlusion (deepens sharp fracture cracks!)
    micro_ao = np.clip(0.52 + 0.68 * h16, 0.35, 1.0)
    comb_ao = np.clip(ao * micro_ao * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    orm = np.stack([comb_ao, rgh, np.zeros_like(comb_ao)], axis=-1)
    img = Image.fromarray(orm, mode="RGB")
    img.save(out_path)
    return out_path.read_bytes()


def build_granite_asset(
    out_dir: Path,
    mode: str = "boulder",
    seed: int = 101,
    scale_xyz: tuple[float, float, float] | None = None,
    target_lod_tris: int = 28000,
    bake_res: int = 4096,
    ao_samples: int = 48,
    pom_depth_m: float = 0.022,
    patina: str = "forest",
) -> tuple[MeshAsset, PBRMaterialSpec, dict[str, Any]]:
    """Sculpt & OptiX-bake a hero Sierra Nevada granodiorite boulder, sprawling bedrock slab, cliff, or creek stone."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if scale_xyz is None:
        if mode == "boulder":
            scale_xyz = (2.65, 1.95, 1.15)
        elif mode == "bedrock_slab":
            scale_xyz = (7.40, 4.60, 2.05)
        elif mode == "creek_stone":
            scale_xyz = (0.48, 0.36, 0.24)
        else:
            scale_xyz = (6.80, 3.80, 5.40)

    cfg = {
        "out_dir": str(out_dir),
        "mode": mode,
        "patina": patina,
        "seed": seed,
        "scale_xyz": list(scale_xyz),
        "target_lod_tris": target_lod_tris,
        "bake_res": bake_res,
        "ao_samples": ao_samples,
    }
    res = run_blender_script(_BLENDER_WORKER, cfg, out_dir, timeout_s=600)

    mesh_data = np.load(res["mesh_npz"])
    pos = mesh_data["positions"].astype(np.float32)
    nrm = mesh_data["normals"].astype(np.float32)
    uvs = mesh_data["uvs"].astype(np.float32)
    idx = mesh_data["indices"].astype(np.uint32)

    open_edges = count_open_boundary_edges(pos, idx, weld_mm=0.25)
    res["open_boundary_edges"] = open_edges

    maps = res["maps"]
    orm_path = out_dir / "orm.png"
    orm_png = _pack_orm_png(Path(maps["ao"]), Path(maps["roughness"]), Path(maps["height16"]), orm_path)
    alb_png = Path(maps["albedo"]).read_bytes()
    nrm_png = Path(maps["normal"]).read_bytes()
    h16_png = Path(maps["height16"]).read_bytes()
    det_png = _make_granite_rnm_detail_normal_png(512, seed=seed + 77)

    mesh_asset = MeshAsset(
        name=f"SierraGranite_{mode}_s{seed}",
        positions=pos,
        normals=nrm,
        uvs=uvs,
        indices=idx,
        material_index=0,
    )
    mat_spec = PBRMaterialSpec(
        name=f"SierraGranodiorite_{mode}_s{seed}",
        base_color_png=alb_png,
        normal_png=nrm_png,
        orm_png=orm_png,
        height16_png=h16_png,
        detail_normal_png=det_png,
        normal_scale=1.05,
        ao_strength=0.92,
        cybr_surface={
            "detailScale": 14.0 if mode == "boulder" else 22.0,
            "detailNormalStrength": 0.48,
            "pomDepth": pom_depth_m,
            "pomMidlevel": 0.5,
            "pomShadow": True,
            "macroBreakup": False,  # Already 3D-coupled in baked 4K albedo/roughness!
        },
    )

    # Also write standalone reusable kit GLB
    kit_glb = out_dir / f"sierra_granite_{mode}_s{seed}.glb"
    glb_stats = write_glb(kit_glb, [mesh_asset], [mat_spec])
    res["kit_glb"] = glb_stats
    return mesh_asset, mat_spec, res
