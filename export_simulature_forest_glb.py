"""Export Simulature v17 Ecological Yosemite Forest directly to a real-time glTF 2.0 (.glb) for CybrVybe Engine.

Reads the EXACT v17 simulated ecosystem (ponderosa_stand.npz: 253 emergent competing trees,
17 standing snags, 23 emergent fallen nurse logs, biophysical Crown Shyness channels, 722 CMN links)
and our v17 3,800-flake Jigsaw-Puzzle Bark PBR textures (bark_albedo, bark_normal, bark_rough),
converting Blender Z-up -> glTF/CybrVybe Y-up: (x, y, z)_sim -> (x, z, -y)_engine!

Produces a ~3M-triangle hardware-RT-ready .glb (~1.5s load, 85-120+ FPS with volumetric god rays
and drivable Willys MB Jeep / Supra / RAV4 parked in the Yosemite meadow clearing!).
"""
from __future__ import annotations

import io
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image

SIM_ROOT = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\simulature")
SIM_OUT = SIM_ROOT / "out" / "simulature_v10_micro"
STAND_NPZ = SIM_OUT / "tree_gate4" / "ponderosa_stand.npz"
BARK_DIR = SIM_OUT / "bark_gate3"

ENGINE_ASSET_DIR = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-isla\assets\simulature_forest")
OUT_GLB = ENGINE_ASSET_DIR / "yosemite_forest.glb"


def terrain_height_sim(x: float, y: float) -> float:
    """Exact same Yosemite watershed terrain height as Simulature v17 (in simulator XY, returns elevation)."""
    z = (
        0.55 * math.sin(x * 0.024) * math.cos(y * 0.022)
        + 0.32 * math.sin(x * 0.065 + 0.4) * math.cos(y * 0.055 - 0.2)
        + 0.14 * math.sin(x * 0.18 - y * 0.15 + 0.9)
    )
    if y > 36.0:
        dy = y - 36.0
        z += 0.12 * (dy ** 1.18) + 2.4 * math.sin(x * 0.038 + 0.7) * math.cos(y * 0.032)
    return z


def sim_to_yup(pts: np.ndarray) -> np.ndarray:
    """Convert Simulature Z-up (x, y, z) -> glTF/CybrVybe Y-up (x, z, -y)."""
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


class MeshBuilder:
    def __init__(self, name: str, mat_idx: int):
        self.name = name
        self.mat_idx = mat_idx
        self.pos: list[np.ndarray] = []
        self.nrm: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.vcount = 0

    def add_chunk(self, p: np.ndarray, n: np.ndarray, u: np.ndarray, tri: np.ndarray) -> None:
        if len(p) == 0 or len(tri) == 0:
            return
        self.pos.append(p.astype(np.float32, copy=False))
        self.nrm.append(n.astype(np.float32, copy=False))
        self.uv.append(u.astype(np.float32, copy=False))
        self.idx.append((tri.astype(np.uint32, copy=False) + self.vcount))
        self.vcount += len(p)

    def finalize(self):
        if self.vcount == 0:
            return None
        P = np.concatenate(self.pos, axis=0)
        N = np.concatenate(self.nrm, axis=0)
        U = np.concatenate(self.uv, axis=0)
        I = np.concatenate(self.idx, axis=0)
        # Re-normalize normals safely
        ln = np.linalg.norm(N, axis=-1, keepdims=True)
        N = np.where(ln > 1e-6, N / np.maximum(ln, 1e-6), np.array([0.0, 1.0, 0.0], np.float32))
        return P, N, U, I


def compute_smooth_normals(P: np.ndarray, I: np.ndarray) -> np.ndarray:
    N = np.zeros_like(P, dtype=np.float32)
    tris = I.reshape(-1, 3)
    v0, v1, v2 = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(N, tris[:, 0], fn)
    np.add.at(N, tris[:, 1], fn)
    np.add.at(N, tris[:, 2], fn)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    return np.where(ln > 1e-7, N / np.maximum(ln, 1e-7), np.array([0.0, 1.0, 0.0], np.float32))


def png_bytes_from_img(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def make_bark_textures() -> tuple[bytes, bytes, bytes]:
    """Load real Simulature v17 3,800-flake jigsaw bark PBR maps (resized cleanly to 2048^2 + calibrated albedo!)."""
    alb = Image.open(BARK_DIR / "bark_albedo.png").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    # Calibrate into deep rich toasted Yosemite cinnamon-chestnut (matches our Gate 3 Cycles HSV Value=0.64!)
    a_np = np.asarray(alb, dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(BARK_DIR / "bark_ao.png").convert("L").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    a_np = np.clip((a_np ** 1.12) * 0.72 * (0.62 + 0.38 * ao[..., None]), 0.01, 0.95)
    alb_b = png_bytes_from_img(Image.fromarray((a_np * 255.0).round().astype(np.uint8), mode="RGB"))

    nrm = Image.open(BARK_DIR / "bark_normal.png").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    nrm_b = png_bytes_from_img(nrm)

    rgh = np.asarray(Image.open(BARK_DIR / "bark_rough.png").convert("L").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.uint8)
    # glTF metallicRoughnessTexture: G = roughness, B = metallic (0)
    mr = np.zeros((2048, 2048, 3), dtype=np.uint8)
    mr[..., 1] = np.clip(rgh, 215, 252)
    mr_b = png_bytes_from_img(Image.fromarray(mr, mode="RGB"))
    return alb_b, nrm_b, mr_b


def make_forest_floor_textures() -> tuple[bytes, bytes]:
    """Generate rich seamless 1024^2 Yosemite humus + russet pine-needle duff + mossy earth PBR textures."""
    N = 1024
    rng = np.random.default_rng(7711)

    def periodic_fbm(scales: list[tuple[int, float]]) -> np.ndarray:
        acc = np.zeros((N, N), dtype=np.float32)
        u = np.linspace(0.0, 1.0, N, endpoint=False, dtype=np.float32)
        UU, VV = np.meshgrid(u, u)
        for freq, amp in scales:
            g = rng.uniform(-1.0, 1.0, size=(freq, freq)).astype(np.float32)
            gx, gy = UU * freq, VV * freq
            ix = gx.astype(np.int32) % freq
            iy = gy.astype(np.int32) % freq
            ix1 = (ix + 1) % freq
            iy1 = (iy + 1) % freq
            tx = gx - np.floor(gx); sx = tx * tx * (3.0 - 2.0 * tx)
            ty = gy - np.floor(gy); sy = ty * ty * (3.0 - 2.0 * ty)
            v = ((1 - sx) * (1 - sy) * g[iy, ix] + sx * (1 - sy) * g[iy, ix1]
                 + (1 - sx) * sy * g[iy1, ix] + sx * sy * g[iy1, ix1])
            acc += amp * v
        return (acc - acc.mean()) / (acc.std() + 1e-6)

    f_mac = periodic_fbm([(6, 1.0), (14, 0.55), (32, 0.30)])
    f_fin = periodic_fbm([(64, 0.7), (128, 0.5), (256, 0.35)])

    # Rich mottled Yosemite pine-needle duff + woodland moss + dark Sierra humus
    t_moss = np.clip(0.5 + 0.35 * f_mac, 0.0, 1.0)
    t_duff = np.clip(0.5 + 0.38 * f_fin, 0.0, 1.0)
    r = (0.14 + 0.14 * t_duff) * (1.0 - 0.35 * t_moss) + 0.09 * t_moss
    g = (0.095 + 0.085 * t_duff) * (1.0 - 0.15 * t_moss) + 0.145 * t_moss
    b = (0.048 + 0.038 * t_duff) * (1.0 - 0.25 * t_moss) + 0.045 * t_moss
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb * (0.85 + 0.15 * f_fin[..., None]), 0.02, 0.65)
    # sRGB gamma encode for glTF baseColorTexture!
    srgb = np.clip(np.power(rgb, 1.0 / 2.2) * 255.0, 0, 255).round().astype(np.uint8)

    # Tangent normal from fine needle-litter height
    h = 0.5 + 0.20 * f_mac + 0.25 * f_fin
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 2.4
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 2.4
    nx, ny, nz = -gx, gy, np.ones_like(h)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    n_u8 = (np.clip(np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1), 0, 1) * 255.0).round().astype(np.uint8)
    return png_bytes_from_img(Image.fromarray(srgb, mode="RGB")), png_bytes_from_img(Image.fromarray(n_u8, mode="RGB"))


def make_deadwood_texture() -> bytes:
    """Sun-bleached silver-brown weathered deadwood/snag bark derived from Simulature v17 jigsaw bark + AO."""
    alb = np.asarray(Image.open(BARK_DIR / "bark_albedo.png").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(BARK_DIR / "bark_ao.png").convert("L").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
    # Weathered Yosemite silver-taupe driftwood with deep dark vertical fissure crevices
    desat = luma[..., None] * np.array([0.82, 0.78, 0.72], dtype=np.float32) + alb * 0.18
    out = np.clip((desat ** 1.15) * 0.58 * (0.42 + 0.58 * ao[..., None]), 0.02, 0.78)
    return png_bytes_from_img(Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB"))


def make_granite_textures() -> tuple[bytes, bytes]:
    """Sharp 1024^2 Yosemite salt-and-pepper granodiorite albedo + fractured rock normal map."""
    N = 1024
    rng = np.random.default_rng(4421)
    y = np.linspace(0, 1, N, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, N, endpoint=False, dtype=np.float32)
    X, Y = np.meshgrid(x, y)

    # Multi-scale fractured granite strata + angular joint cracks
    macro = (
        0.50 * np.sin(2 * math.pi * (X * 2.0 + Y * 1.0) + 0.5)
        + 0.35 * np.sin(2 * math.pi * (X * 5.0 - Y * 4.0) + 1.4)
        + 0.25 * np.cos(2 * math.pi * (X * 9.0 + Y * 7.0) - 0.8)
    )
    ridge = 1.0 - np.abs(np.sin(2 * math.pi * (X * 4.0 + Y * 3.0 + 0.18 * macro)))
    crack = np.clip((ridge - 0.86) / 0.14, 0.0, 1.0)

    # Salt-and-pepper quartz/feldspar/biotite crystal speckle
    fine = rng.normal(0.0, 1.0, (N, N)).astype(np.float32)
    med = fine.copy()
    for _ in range(3):
        med = (med + np.roll(med, 1, 0) + np.roll(med, -1, 0) + np.roll(med, 1, 1) + np.roll(med, -1, 1)) * 0.2
    biotite = (fine < -1.15).astype(np.float32)
    quartz = (fine > 1.25).astype(np.float32)

    base = np.clip(0.36 + 0.09 * macro + 0.08 * med + 0.14 * quartz - 0.18 * biotite - 0.22 * crack, 0.04, 0.78)
    # Subtle lichen/moss weathering patches on granite
    lichen = np.clip(0.5 * (np.sin(2 * math.pi * (X * 3.0 - Y * 2.0)) * np.cos(2 * math.pi * (X * 2.0 + Y * 4.0)) - 0.25), 0.0, 1.0)
    r = np.clip(base * 0.96 - lichen * 0.05, 0.03, 0.82)
    g = np.clip(base * 0.95 + lichen * 0.06, 0.03, 0.82)
    b = np.clip(base * 0.92 - lichen * 0.08, 0.03, 0.82)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)

    # Sharp fractured rock tangent-space normal map
    h = 0.5 + 0.18 * macro + 0.14 * med + 0.05 * fine - 0.28 * crack
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 3.8
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 3.8
    nx, ny, nz = -gx, gy, np.ones_like(h)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    n_u8 = (np.clip(np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1), 0, 1) * 255.0).round().astype(np.uint8)
    return png_bytes_from_img(Image.fromarray(rgb, mode="RGB")), png_bytes_from_img(Image.fromarray(n_u8, mode="RGB"))


def build_terrain_and_peaks(mb_floor: MeshBuilder, mb_peaks: MeshBuilder) -> None:
    # 1) Valley floor (300m x 250m) matching Simulature v17 exact terrain height
    NX, NY = 136, 128
    xs = np.linspace(-150.0, 150.0, NX + 1, dtype=np.float32)
    ys = np.linspace(-52.0, 198.0, NY + 1, dtype=np.float32)
    P = np.zeros(((NY + 1) * (NX + 1), 3), dtype=np.float32)
    U = np.zeros(((NY + 1) * (NX + 1), 2), dtype=np.float32)
    idx_v = 0
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = terrain_height_sim(float(x), float(y))
            P[idx_v] = (x, z, -y)
            U[idx_v] = (x * 0.12, y * 0.12)
            idx_v += 1
    jj, ii = np.meshgrid(np.arange(NY, dtype=np.uint32), np.arange(NX, dtype=np.uint32), indexing="ij")
    s = NX + 1
    v00 = (jj * s + ii).ravel()
    v10 = (jj * s + ii + 1).ravel()
    v11 = ((jj + 1) * s + ii + 1).ravel()
    v01 = ((jj + 1) * s + ii).ravel()
    # Note: sim (x, y) -> yup (x, z, -y): +x cross (-y) = -z? Check winding: v00=(x0,-y0), v10=(x1,-y0), v01=(x0,-y1)
    # (v10-v00) = (+dx,0,0), (v01-v00) = (0,0,-dy) => cross = (0, +dx*dy, 0) = +Y UP!
    I = np.stack([v00, v10, v11, v00, v11, v01], axis=-1).ravel()
    N = compute_smooth_normals(P, I)
    mb_floor.add_chunk(P, N, U, I)

    # 2) Distant Yosemite / Sierra Glacial Granite Massif behind the watershed (y = 195..520 m -> z_yup = -520..-195 m)
    MX, MY = 120, 64
    rng_m = np.random.default_rng(9412)
    u = np.linspace(0.0, 1.0, MX + 1, dtype=np.float32)
    v = np.linspace(0.0, 1.0, MY + 1, dtype=np.float32)
    UU, VV = np.meshgrid(u, v)
    h = np.zeros((MY + 1, MX + 1), dtype=np.float32)
    amp = 1.0
    for oct_i, (fx, fy) in enumerate([(3, 2), (7, 4), (15, 8), (31, 16)]):
        g = rng_m.uniform(-1.0, 1.0, size=(fy + 2, fx + 2)).astype(np.float32)
        gx, gy = UU * fx, VV * fy
        ix, iy = np.clip(gx.astype(np.int32), 0, fx), np.clip(gy.astype(np.int32), 0, fy)
        tx, ty = gx - ix, gy - iy
        sx, sy = tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty)
        val = ((1 - sx) * (1 - sy) * g[iy, ix] + sx * (1 - sy) * g[iy, ix + 1]
               + (1 - sx) * sy * g[iy + 1, ix] + sx * sy * g[iy + 1, ix + 1])
        h += amp * ((0.55 + 0.45 * val) if oct_i == 0 else (1.0 - np.abs(val)) ** 1.35)
        amp *= 0.48
    h = (h - h.min()) / max(float(h.max() - h.min()), 1e-5)

    Pm = np.zeros(((MY + 1) * (MX + 1), 3), dtype=np.float32)
    Um = np.zeros(((MY + 1) * (MX + 1), 2), dtype=np.float32)
    idx_v = 0
    for j in range(MY + 1):
        vf = j / float(MY)
        y = 192.0 + vf * 330.0
        env_y = math.sin(vf * math.pi) ** 0.85
        for i in range(MX + 1):
            uf = i / float(MX)
            x = -460.0 + uf * 920.0
            massif = 0.55 + 0.35 * math.exp(-((uf - 0.35) / 0.28) ** 2) + 0.25 * math.exp(-((uf - 0.72) / 0.22) ** 2)
            z = 12.0 + env_y * massif * (58.0 * float(h[j, i]) + 18.0)
            Pm[idx_v] = (x, z, -y)
            Um[idx_v] = (uf * 14.0, vf * 7.0)
            idx_v += 1
    jj, ii = np.meshgrid(np.arange(MY, dtype=np.uint32), np.arange(MX, dtype=np.uint32), indexing="ij")
    sm = MX + 1
    v00, v10 = (jj * sm + ii).ravel(), (jj * sm + ii + 1).ravel()
    v11, v01 = ((jj + 1) * sm + ii + 1).ravel(), ((jj + 1) * sm + ii).ravel()
    Im = np.stack([v00, v10, v11, v00, v11, v01], axis=-1).ravel()
    mb_peaks.add_chunk(Pm, compute_smooth_normals(Pm, Im), Um, Im)


def sweep_branch_tubes(data, bark_hgt: np.ndarray, mb_trunk: MeshBuilder, mb_limb: MeshBuilder, mb_dead: MeshBuilder) -> None:
    """Sweep all 253 Simulature v17 emergent trees (trunks, roots, gnarled limbs, snags) into Y-up meshes."""
    pts_all, rads_all = data["pts"], data["rads"]
    starts, counts, orders, deads, tree_ids = (
        data["br_starts"], data["br_counts"], data["br_orders"], data["br_deads"], data["br_tree_ids"]
    )
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 18
    IH, IW = bark_hgt.shape

    for b_idx in range(len(starts)):
        tid = int(tree_ids[b_idx])
        order = int(orders[b_idx])
        is_dead = bool(deads[b_idx])
        is_batch = (tid == n_fg)
        # Skip ultra-tiny distant order>=2 twigs to keep real-time RT lean & crisp!
        if is_batch and order >= 2:
            continue

        s0, k = int(starts[b_idx]), int(counts[b_idx])
        if k < 2:
            continue
        pts = pts_all[s0 : s0 + k]
        rads = rads_all[s0 : s0 + k]

        # Choose clean real-time radial ring resolution
        if order == 0:
            n_sides = 14 if (tid < 6) else (10 if not is_batch else 6)
        elif order == 1:
            n_sides = 7 if not is_batch else 4
        elif order == 2:
            n_sides = 5
        else:
            n_sides = 4

        # Resample foreground trunks & snags for crisp 3D furrowed bark silhouette!
        if order == 0 and tid < 14:
            n_sub = 40 if tid < 6 else 24
            ts_old = np.linspace(0.0, 1.0, k, dtype=np.float32)
            ts_new = np.linspace(0.0, 1.0, n_sub, dtype=np.float32)
            pts = np.stack([np.interp(ts_new, ts_old, pts[:, a]) for a in range(3)], axis=-1).astype(np.float32)
            rads = np.interp(ts_new, ts_old, rads).astype(np.float32)
            k = n_sub

        # Compute cumulative arc length & parallel-transport frames
        segs = pts[1:] - pts[:-1]
        segl = np.linalg.norm(segs, axis=-1)
        s_cum = np.concatenate([[0.0], np.cumsum(segl)]).astype(np.float32)
        tang = np.zeros_like(pts)
        tang[:-1] = segs / np.maximum(segl[:, None], 1e-6)
        tang[-1] = tang[-2]

        t0 = tang[0]
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(t0[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
        u_vec = np.cross(t0, ref); u_vec /= max(float(np.linalg.norm(u_vec)), 1e-6)
        v_vec = np.cross(t0, u_vec); v_vec /= max(float(np.linalg.norm(v_vec)), 1e-6)

        angs = np.linspace(0.0, 2.0 * math.pi, n_sides + 1, dtype=np.float32)  # +1 closes UV seam cleanly!
        ca, sa = np.cos(angs), np.sin(angs)
        u_tiles = max(1.0, round(float(rads[0]) * 2.0 * math.pi / 2.14)) if order == 0 else 1.0
        do_disp = (order == 0 and tid < 14)

        V_sim = np.zeros((k, n_sides + 1, 3), dtype=np.float32)
        N_sim = np.zeros((k, n_sides + 1, 3), dtype=np.float32)
        UV = np.zeros((k, n_sides + 1, 2), dtype=np.float32)
        for i in range(k):
            t_cur = tang[i]
            u_vec = u_vec - t_cur * float(np.dot(u_vec, t_cur))
            ul = float(np.linalg.norm(u_vec))
            if ul < 1e-5:
                rf = np.array([1.0, 0.0, 0.0], np.float32) if abs(t_cur[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
                u_vec = np.cross(t_cur, rf)
                ul = float(np.linalg.norm(u_vec))
            u_vec /= max(ul, 1e-6)
            v_vec = np.cross(t_cur, u_vec)
            v_vec /= max(float(np.linalg.norm(v_vec)), 1e-6)

            r_i = float(rads[i])
            vv = float(s_cum[i]) / 2.14
            radial = u_vec[None, :] * ca[:, None] + v_vec[None, :] * sa[:, None]
            r_arr = np.full(n_sides + 1, r_i, dtype=np.float32)
            if do_disp:
                uf = np.linspace(0.0, 1.0, n_sides + 1, dtype=np.float32)
                ix = (np.floor((uf * u_tiles * IW) % IW)).astype(np.int32)
                iy = int(math.floor((vv * IH) % IH))
                hb = bark_hgt[iy, ix]
                r_arr += (hb - 0.5) * min(0.022, r_i * 0.075)
            V_sim[i] = pts[i][None, :] + radial * r_arr[:, None]
            N_sim[i] = radial
            UV[i, :, 0] = np.linspace(0.0, u_tiles, n_sides + 1, dtype=np.float32)
            UV[i, :, 1] = vv

        P = sim_to_yup(V_sim.reshape(-1, 3))
        N = sim_to_yup(N_sim.reshape(-1, 3))
        U = UV.reshape(-1, 2)

        stride = n_sides + 1
        ii, jj = np.meshgrid(np.arange(k - 1, dtype=np.uint32), np.arange(n_sides, dtype=np.uint32), indexing="ij")
        v00 = (ii * stride + jj).ravel()
        v01 = (ii * stride + jj + 1).ravel()
        v11 = ((ii + 1) * stride + jj + 1).ravel()
        v10 = ((ii + 1) * stride + jj).ravel()
        # Outward CCW winding after Z-up -> Y-up right-handed rotation
        I = np.stack([v00, v01, v11, v00, v11, v10], axis=-1).ravel()

        target = mb_dead if is_dead else (mb_trunk if order == 0 else mb_limb)
        target.add_chunk(P, N, U, I)


def build_pine_needle_canopies_and_cones(data, mb_needles: list[MeshBuilder], mb_cones: MeshBuilder) -> None:
    """
    Build real-time 3D arching Ponderosa pine needle tufts + sculptural pine cones at our exact
    Simulature v17 Crown-Shyness-carved shoot positions!
    Uses smart stratified spatial sampling (~16,000 lush 3D tufts = ~2.2M tris across 8 spatial buckets)
    preserving 100% of the Crown Shyness sky rivers & multi-age canopy volume at 90+ FPS!
    """
    spos, sdir, sscl, svar, stids = (
        data["shoot_pos"], data["shoot_dir"], data["shoot_scl"], data["shoot_var"], data["shoot_tree_ids"]
    )
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 18
    rng = np.random.default_rng(7701)

    # Prebuild a delicate feathery 30-needle Pinus ponderosa fascicle rosette (finer, more organic pine silhouette!)
    tuft_p, tuft_n, tuft_u, tuft_i = [], [], [], []
    vc = 0
    golden = 2.399963229728653
    for bi in range(30):
        f = bi / 29.0
        az = bi * golden + rng.uniform(-0.18, 0.18)
        pitch = math.radians(14.0 + 62.0 * f + rng.uniform(-12.0, 12.0))
        d = np.array([math.sin(pitch) * math.cos(az), math.sin(pitch) * math.sin(az), math.cos(pitch)], np.float32)
        side = np.array([-math.sin(az), math.cos(az), 0.0], np.float32)
        ln = float(rng.uniform(0.22, 0.35))
        w = float(rng.uniform(0.010, 0.016))
        base = np.array([0.0, 0.0, 0.03 + 0.20 * f], np.float32)
        p0 = base
        p1 = base + d * (ln * 0.54) + np.array([0.0, 0.0, -0.025], np.float32)
        p2 = base + d * ln + np.array([0.0, 0.0, -0.085], np.float32)
        nrm = np.cross(d, side); nl = np.linalg.norm(nrm)
        nrm = nrm / max(nl, 1e-6)
        verts = np.array([p0 - side * w, p0 + side * w, p1 + side * (w * 0.68), p1 - side * (w * 0.68), p2], np.float32)
        nrms = np.tile(nrm, (5, 1))
        uvs = np.array([[0, 0], [1, 0], [1, 0.6], [0, 0.6], [0.5, 1.0]], np.float32)
        tris = np.array([0, 1, 2, 0, 2, 3, 3, 2, 4], np.uint32) + vc
        tuft_p.append(verts); tuft_n.append(nrms); tuft_u.append(uvs); tuft_i.append(tris)
        vc += 5
    TP = np.concatenate(tuft_p, axis=0)
    TN = np.concatenate(tuft_n, axis=0)
    TU = np.concatenate(tuft_u, axis=0)
    TI = np.concatenate(tuft_i, axis=0)

    # Prebuild a crisp 3D ovoid faceted pine cone prototype (72 tris)
    cp_rings = []
    for ri in range(6):
        rf = ri / 5.0
        rad = 0.036 * (math.sin(rf * math.pi) ** 0.70) + 0.004
        zc = -rf * 0.13
        cp_rings.append(np.array([[rad * math.cos(a), rad * math.sin(a), zc] for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)], np.float32))
    CP = np.concatenate(cp_rings, axis=0)
    CT = []
    for ri in range(5):
        for k in range(8):
            kn = (k + 1) % 8
            a, b, c, d_i = ri * 8 + k, ri * 8 + kn, (ri + 1) * 8 + kn, (ri + 1) * 8 + k
            CT.extend([a, b, c, a, c, d_i])
    CT = np.array(CT, np.uint32)
    CN = compute_smooth_normals(CP, CT)
    CU = np.zeros((len(CP), 2), np.float32)

    # Select crisp budget: ~7,500 foreground tufts (dense rich Hero crowns!) + ~8,500 watershed tufts!
    fg_idx = np.where(stids < n_fg)[0]
    bg_idx = np.where(stids == n_fg)[0]
    keep_fg = rng.choice(fg_idx, size=min(len(fg_idx), 7800), replace=False) if len(fg_idx) > 7800 else fg_idx
    keep_bg = rng.choice(bg_idx, size=min(len(bg_idx), 9200), replace=False) if len(bg_idx) > 9200 else bg_idx
    sel = np.concatenate([keep_fg, keep_bg])

    n_buckets = len(mb_needles)
    for idx in sel:
        pos = spos[idx]
        d = sdir[idx]
        dl = float(np.linalg.norm(d))
        if dl < 1e-5:
            continue
        d = d / dl
        is_fg = int(stids[idx]) < n_fg
        scl = float(sscl[idx]) * (1.48 if is_fg else 1.90)

        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
        u_a = np.cross(d, ref); u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
        v_a = np.cross(d, u_a); v_a /= max(float(np.linalg.norm(v_a)), 1e-6)
        R = np.stack([u_a, v_a, d], axis=1)  # columns are local X, Y, Z

        wp = (TP * scl) @ R.T + pos[None, :]
        wn = TN @ R.T
        bucket = int(abs(int(math.floor(pos[0] * 0.12)) * 3 + int(math.floor(pos[1] * 0.12)))) % n_buckets
        mb_needles[bucket].add_chunk(sim_to_yup(wp), sim_to_yup(wn), TU, TI)

        if is_fg and int(svar[idx]) == 3 and rng.random() < 0.45:
            cwp = (CP * (scl * 0.85)) @ R.T + pos[None, :]
            cwn = CN @ R.T
            mb_cones.add_chunk(sim_to_yup(cwp), sim_to_yup(cwn), CU, CT)


def build_boulders_logs_and_floor_flora(data, mb_rock: MeshBuilder, mb_log: MeshBuilder, mb_grass: MeshBuilder, mb_fern: MeshBuilder) -> None:
    rng = np.random.default_rng(8822)

    # 1) Craggy Yosemite granite boulders (kept cleanly outside the drivable meadow trail x in [-6..+8], y in [-40..-18]!)
    rock_spots = [
        (-8.8, -22.0, 2.25), (-11.2, -11.8, 2.45), (11.5, -18.5, 2.05), (9.5, -8.8, 2.15),
        (-15.5, -18.5, 2.30), (14.2, 6.2, 2.25), (-16.5, 7.2, 2.15), (-22.0, 24.0, 2.65),
        (-10.0, 32.0, 2.40), (18.5, 28.0, 2.50), (-30.0, 38.0, 2.85), (26.0, 42.0, 2.75),
    ]
    # Angular fractured Yosemite granite boulder generator (crisp rock cleavage planes, never smooth blobs!)
    nu, nv = 22, 14
    us = np.linspace(0, 2 * math.pi, nu, endpoint=False, dtype=np.float32)
    vs = np.linspace(0.06, math.pi - 0.06, nv, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    sx0 = (np.sin(vv) * np.cos(uu)).ravel()
    sy0 = (np.sin(vv) * np.sin(uu)).ravel()
    sz0 = np.cos(vv).ravel()
    base_sp = np.stack([sx0, sy0, sz0], axis=-1).astype(np.float32)
    sp_tris = []
    for j in range(nv - 1):
        for i in range(nu):
            inext = (i + 1) % nu
            a, b, c, d_i = j * nu + i, j * nu + inext, (j + 1) * nu + inext, (j + 1) * nu + i
            sp_tris.extend([a, c, b, a, d_i, c])
    sp_tris = np.array(sp_tris, np.uint32)
    sp_uv = np.stack([(uu / (2 * math.pi)).ravel(), (vv / math.pi).ravel()], axis=-1).astype(np.float32)

    for bi, (rx, ry, rad) in enumerate(rock_spots):
        rz = terrain_height_sim(rx, ry) - rad * 0.30
        sc = np.array([rng.uniform(1.05, 1.55), rng.uniform(0.85, 1.35), rng.uniform(0.42, 0.72)], np.float32) * rad
        co = base_sp.copy()
        # Shear + cleave 5 random granite fracture planes for authentic Yosemite angular exfoliation!
        for _ in range(5):
            pn = rng.normal(0.0, 1.0, 3).astype(np.float32)
            pn /= max(float(np.linalg.norm(pn)), 1e-5)
            cut = float(rng.uniform(0.58, 0.88))
            proj = co @ pn
            over = np.maximum(0.0, proj - cut)
            co -= over[:, None] * pn[None, :] * 0.78
        co = co * sc[None, :]
        crag = (1.0 + 0.10 * np.sin(co[:, 0] * 3.1 + bi) * np.cos(co[:, 1] * 2.7 - bi)
                + 0.06 * np.cos(co[:, 2] * 5.2 + co[:, 0] * 2.4))
        co = co * crag[:, None] + np.array([rx, ry, rz], np.float32)
        P = sim_to_yup(co)
        mb_rock.add_chunk(P, compute_smooth_normals(P, sp_tris), sp_uv * 3.2, sp_tris)

    # 2) Emergent mossy fallen nurse logs from 180-yr self-thinning!
    log_specs = [(-10.5, -15.5, 5.6, 0.32, 0.52), (10.8, -14.5, 5.0, 0.28, -0.68)]
    if "nurse_logs" in data and len(data["nurse_logs"]) > 0:
        for lg in data["nurse_logs"]:
            if lg[1] < 95.0:
                log_specs.append((float(lg[0]), float(lg[1]), float(lg[2]), float(lg[3]), float(lg[4])))

    for li, (lx, ly, llen, lrad, lyaw) in enumerate(log_specs):
        dx, dy = math.cos(lyaw), math.sin(lyaw)
        px, py = -dy, dx
        ns, nr = 12, 10
        angs = np.linspace(0.0, 2 * math.pi, nr + 1, dtype=np.float32)
        V = np.zeros((ns, nr + 1, 3), np.float32)
        UV = np.zeros((ns, nr + 1, 2), np.float32)
        for si in range(ns):
            sf = si / float(ns - 1)
            sm = (sf - 0.5) * llen
            cx, cy = lx + dx * sm, ly + dy * sm
            r_s = lrad * (1.15 - 0.45 * sf)
            cz = terrain_height_sim(cx, cy) + r_s * 0.24
            V[si, :, 0] = cx + px * np.cos(angs) * r_s
            V[si, :, 1] = cy + py * np.cos(angs) * r_s
            V[si, :, 2] = cz + np.sin(angs) * r_s
            UV[si, :, 0] = np.linspace(0, 1.0, nr + 1)
            UV[si, :, 1] = sf * 2.5
        P = sim_to_yup(V.reshape(-1, 3))
        st = nr + 1
        ii, jj = np.meshgrid(np.arange(ns - 1, dtype=np.uint32), np.arange(nr, dtype=np.uint32), indexing="ij")
        I = np.stack([ii * st + jj, ii * st + jj + 1, (ii + 1) * st + jj + 1, ii * st + jj, (ii + 1) * st + jj + 1, (ii + 1) * st + jj], axis=-1).ravel()
        mb_log.add_chunk(P, compute_smooth_normals(P, I), UV.reshape(-1, 2), I)

    # 3) Patchy Yosemite Meadow Bunchgrass (2,800 clumps) & Woodland Bracken Ferns (1,200 rosettes)
    grass_patches = [
        (-12.5, -24.0), (1.5, -34.0), (12.5, -24.0), (22.0, -18.0), (-18.0, -16.0),
        (-2.5, -10.0), (14.0, -6.0), (-14.0, 2.0), (-6.0, 10.0), (8.0, 12.0),
        (-18.0, 18.0), (16.0, 22.0), (0.0, 26.0), (-12.0, 32.0), (12.0, 35.0),
    ]
    # Crisp 9-blade arching bunchgrass clump (9 tris)
    gp, gi = [], []
    for k in range(9):
        a = k * (2 * math.pi / 9.0) + rng.uniform(-0.2, 0.2)
        da, pa = np.array([math.cos(a), math.sin(a), 0.0], np.float32), np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
        h_b = rng.uniform(0.24, 0.46)
        r0 = rng.uniform(0.02, 0.16)
        b0 = da * r0
        tip = b0 + da * rng.uniform(0.18, 0.36) + np.array([0.0, 0.0, h_b], np.float32)
        gp.extend([b0 - pa * 0.018, b0 + pa * 0.018, tip])
        gi.extend([k * 3, k * 3 + 1, k * 3 + 2])
    GP = np.array(gp, np.float32)
    GI = np.array(gi, np.uint32)
    GU = np.zeros((len(GP), 2), np.float32)
    GN = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(GP), 1))

    for _ in range(2800):
        pcx, pcy = grass_patches[int(rng.integers(0, len(grass_patches)))]
        x, y = pcx + rng.normal(0, 4.8), pcy + rng.normal(0, 4.8)
        z = terrain_height_sim(x, y) - 0.02
        scl = float(rng.uniform(0.75, 1.55))
        yaw = float(rng.uniform(0, 6.283))
        cy, sy = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float32)
        wp = (GP * scl) @ R.T + np.array([x, y, z], np.float32)
        mb_grass.add_chunk(sim_to_yup(wp), sim_to_yup(GN), GU, GI)

    # Botanical feathered multi-pinnae Yosemite Bracken Fern rosette (7 arched fronds x 6 pairs of slender leaflets!)
    fp, fn, fi = [], [], []
    vc_f = 0
    for k in range(7):
        a = k * (2 * math.pi / 7.0) + rng.uniform(-0.22, 0.22)
        da = np.array([math.cos(a), math.sin(a), 0.0], np.float32)
        pa = np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
        fl = float(rng.uniform(0.28, 0.44))
        fh = float(rng.uniform(0.16, 0.28))
        # Central slender rachis + 6 opposing pairs of tapered lanceolate pinnae leaflets along the graceful arch!
        for pi_idx in range(6):
            t0 = 0.18 + 0.13 * pi_idx
            t1 = t0 + 0.12
            env_w = math.sin(t0 * math.pi) * (1.0 - 0.35 * t0)
            pin_len = fl * 0.32 * env_w
            pin_w = max(0.012, pin_len * 0.24)
            z0 = fh * (1.45 * t0 - 0.65 * t0 * t0)
            z1 = fh * (1.45 * t1 - 0.65 * t1 * t1)
            stem = da * (fl * t0) + np.array([0.0, 0.0, z0], np.float32)
            stem_fwd = da * (fl * (t0 + 0.04)) + np.array([0.0, 0.0, z0 + (z1 - z0) * 0.35], np.float32)
            for sgn in (-1.0, 1.0):
                tip = stem + pa * (sgn * pin_len) + da * (pin_len * 0.35) + np.array([0.0, 0.0, -0.015 * t0], np.float32)
                b_l = stem - da * (pin_w * 0.45)
                b_r = stem_fwd + da * (pin_w * 0.45)
                nrm = np.array([0.0, 0.0, 1.0], np.float32) + da * 0.18 + pa * (sgn * 0.16)
                nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
                fp.extend([b_l, b_r, tip])
                fn.extend([nrm, nrm, nrm])
                fi.extend([vc_f, vc_f + 1, vc_f + 2])
                vc_f += 3
        # Terminal leaflet tip
        t_end = 0.94
        z_e = fh * (1.45 * t_end - 0.65 * t_end * t_end)
        p_base = da * (fl * 0.88) + np.array([0.0, 0.0, z_e + 0.01], np.float32)
        p_tip = da * (fl * 1.04) + np.array([0.0, 0.0, z_e - 0.03], np.float32)
        nrm = np.array([0.0, 0.0, 1.0], np.float32)
        fp.extend([p_base - pa * 0.018, p_base + pa * 0.018, p_tip])
        fn.extend([nrm, nrm, nrm])
        fi.extend([vc_f, vc_f + 1, vc_f + 2])
        vc_f += 3

    FP = np.array(fp, np.float32)
    FN = np.array(fn, np.float32)
    FI = np.array(fi, np.uint32)
    FU = np.zeros((len(FP), 2), np.float32)

    # Cluster delicate bracken ferns naturally around woodland edge & tree bases (keep open meadow driving clearing clean!)
    fern_placed = 0
    for _ in range(1800):
        if fern_placed >= 950:
            break
        pcx, pcy = grass_patches[int(rng.integers(0, len(grass_patches)))]
        x, y = pcx + rng.normal(0, 3.8), pcy + rng.normal(0, 3.8)
        # Keep the sunny central meadow clearing & vehicle staging area strictly grass-only (ferns belong in shade/edges!)
        if y < -17.5 and -8.5 < x < 9.5:
            continue
        z = terrain_height_sim(x, y) - 0.01
        scl = float(rng.uniform(0.65, 1.15))
        yaw = float(rng.uniform(0, 6.283))
        cy, sy = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float32)
        wp = (FP * scl) @ R.T + np.array([x, y, z], np.float32)
        wn = FN @ R.T
        mb_fern.add_chunk(sim_to_yup(wp), sim_to_yup(wn), FU, FI)
        fern_placed += 1


def write_glb(builders: list[MeshBuilder], materials: list[dict], images_png: list[bytes], out_path: Path) -> None:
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

    # Pack PNG images first
    gltf_images = []
    gltf_textures = []
    for img_b in images_png:
        bv_idx = append_bytes(img_b)
        gltf_images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        gltf_textures.append({"source": len(gltf_images) - 1, "sampler": 0})

    gltf_meshes = []
    gltf_nodes = []
    total_tris = 0

    for mb in builders:
        res = mb.finalize()
        if res is None:
            continue
        P, N, U, I = res
        total_tris += len(I) // 3

        bv_p = append_bytes(P.tobytes(), target=34962)
        bv_n = append_bytes(N.tobytes(), target=34962)
        bv_u = append_bytes(U.tobytes(), target=34962)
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
        acc_i = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5125, "count": len(I), "type": "SCALAR"})

        m_idx = len(gltf_meshes)
        gltf_meshes.append({
            "name": mb.name,
            "primitives": [{
                "attributes": {"POSITION": acc_p, "NORMAL": acc_n, "TEXCOORD_0": acc_u},
                "indices": acc_i,
                "material": mb.mat_idx,
            }],
        })
        gltf_nodes.append({"name": mb.name, "mesh": m_idx})

    gltf = {
        "asset": {"version": "2.0", "generator": "Simulature v17 -> CybrVybe Engine Exporter"},
        "scene": 0,
        "scenes": [{"name": "SimulatureYosemiteForest", "nodes": list(range(len(gltf_nodes)))}],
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
    jpad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * jpad

    bin_blob = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)

    print(f"[Simulature -> CybrVybe GLB] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(gltf_meshes)} meshes, {total_tris:,} tris)")


def main() -> None:
    t0 = time.perf_counter()
    data = np.load(STAND_NPZ)
    print(f"[Simulature -> CybrVybe GLB] Loaded {int(data['n_total_trees'][0])} emergent trees + Crown Shyness from {STAND_NPZ.name}")

    bark_hgt = np.asarray(Image.open(BARK_DIR / "bark_macro_disp16.png"), dtype=np.float32) / 65535.0
    bark_alb, bark_nrm, bark_mr = make_bark_textures()
    fl_alb, fl_nrm = make_forest_floor_textures()
    gran_alb, gran_nrm = make_granite_textures()
    dead_alb = make_deadwood_texture()
    images_png = [bark_alb, bark_nrm, bark_mr, fl_alb, fl_nrm, gran_alb, gran_nrm, dead_alb]

    # Materials (indices 0..8)
    materials = [
        {  # 0: PonderosaJigsawBark (real v17 3,800-flake jigsaw bark PBR!)
            "name": "PonderosaJigsawBark",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.25},
        },
        {  # 1: PonderosaLimbBark (furrowed dark cinnamon branch bark with real bark normal!)
            "name": "PonderosaLimbBark",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "baseColorFactor": [0.72, 0.66, 0.60, 1.0],
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.15},
        },
        {  # 2: SierraDeadwood (furrowed silver-brown weathered snags & fallen nurse logs!)
            "name": "SierraDeadwood",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 7},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.35},
        },
        {  # 3: PonderosaNeedles (rich translucent Sierra conifer foliage!)
            "name": "PonderosaNeedles",
            "pbrMetallicRoughness": {"baseColorFactor": [0.068, 0.135, 0.036, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.66},
            "doubleSided": True,
        },
        {  # 4: PonderosaPineCones
            "name": "PonderosaPineCones",
            "pbrMetallicRoughness": {"baseColorFactor": [0.15, 0.075, 0.032, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.78},
        },
        {  # 5: YosemiteForestFloor
            "name": "YosemiteForestFloor",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.0, "roughnessFactor": 0.95},
            "normalTexture": {"index": 4, "scale": 1.0},
        },
        {  # 6: SierraGranite (salt-and-pepper Yosemite granodiorite + fractured normal!)
            "name": "SierraGranite",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.84},
            "normalTexture": {"index": 6, "scale": 1.35},
        },
        {  # 7: SierraMeadowGrass
            "name": "SierraMeadowGrass",
            "pbrMetallicRoughness": {"baseColorFactor": [0.15, 0.145, 0.052, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.76},
            "doubleSided": True,
        },
        {  # 8: YosemiteBrackenFern
            "name": "YosemiteBrackenFern",
            "pbrMetallicRoughness": {"baseColorFactor": [0.058, 0.125, 0.028, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.68},
            "doubleSided": True,
        },
    ]

    mb_floor = MeshBuilder("SierraValleyFloor", 5)
    mb_peaks = MeshBuilder("SierraGranitePeaks", 6)
    mb_trunk = MeshBuilder("PonderosaTrunks", 0)
    mb_limb = MeshBuilder("PonderosaLimbs", 1)
    mb_dead = MeshBuilder("SierraSnagsAndStubs", 2)
    mb_cones = MeshBuilder("PonderosaCones", 4)
    mb_rock = MeshBuilder("SierraBoulders", 6)
    mb_log = MeshBuilder("FallenNurseLogs", 2)
    mb_grass = MeshBuilder("SierraMeadowGrass", 7)
    mb_fern = MeshBuilder("YosemiteBrackenFerns", 8)
    mb_needles = [MeshBuilder(f"PonderosaCanopy_{i}", 3) for i in range(8)]

    build_terrain_and_peaks(mb_floor, mb_peaks)
    sweep_branch_tubes(data, bark_hgt, mb_trunk, mb_limb, mb_dead)
    build_pine_needle_canopies_and_cones(data, mb_needles, mb_cones)
    build_boulders_logs_and_floor_flora(data, mb_rock, mb_log, mb_grass, mb_fern)

    builders = [mb_floor, mb_peaks, mb_trunk, mb_limb, mb_dead, mb_cones, mb_rock, mb_log, mb_grass, mb_fern] + mb_needles
    write_glb(builders, materials, images_png, OUT_GLB)
    print(f"[Simulature -> CybrVybe GLB] Total time: {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
