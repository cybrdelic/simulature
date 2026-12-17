"""Export Simulature v17 Ecological Yosemite Forest (v3 MEGACOOK) directly to a real-time glTF 2.0 (.glb) for CybrVybe Engine.

Upgrades over v2:
  1. Per-vertex linear COLOR_0 across EVERY mesh (sunlit-olive -> deep-emerald pine bough gradients,
     real Simulature ground_light-driven cinnamon pine-needle duff vs sunlit meadow, dusty Yosemite dirt road
     with twin compacted tire ruts, mossy creek banks, alpenglow & snow-dusted Sierra granite monoliths!).
  2. 4.2x DENSER lush horizontal Pinus ponderosa pine bough sprays (72,000 real Crown-Shyness-carved shoots!)
     — ZERO floating starburst spheres, crisp feathered Sierra conifer silhouettes!
  3. Sparkling Yosemite Alpine Creek (carved stream channel + submerged river cobbles + YosemiteAlpineCreek
     water surface ribbon bound to CybrVybe's ray-traced WaterRipples shader!) + drivable weathered Timber Log Bridge!
  4. 2048^2 crisp forest-floor PBR maps + 5,200 golden-tipped bunchgrass clumps + 1,300 feathered bracken ferns +
     680 Yosemite Wildflowers (violet-indigo Mountain Lupine spikes + warm California Golden Poppies)!
  5. Dramatic towering Yosemite Valley Granite Monoliths (Half Dome / Cathedral Rocks cliff wall with snow couloirs!).

Coordinate transform: Simulature Blender Z-up (x, y, z) -> glTF/CybrVybe Y-up (x, z, -y).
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


def creek_center_y(x: float) -> float:
    """Meandering Sierra alpine creek centerline in Simulature Y (maps to z_yup = -y ~ +15.2m)."""
    return -15.2 + 2.6 * math.sin(x * 0.085) + 0.85 * math.cos(x * 0.18 + 0.4)


def trail_center_x(y_sim: float) -> float:
    """Winding Yosemite backcountry dirt trail centerline in X (passes cleanly through bridge & between tid=0 and tid=3!)."""
    if y_sim <= -15.0:
        # Meadow staging clearing -> Timber Log Bridge approach (x=0.8 at y=-28 -> x=1.7 at y=-15)
        t = max(0.0, min(1.0, (y_sim + 36.0) / 21.0))
        s = t * t * (3.0 - 2.0 * t)
        return 0.65 + 1.15 * s
    if y_sim <= 2.0:
        # Bridge -> natural 5.2m forest gateway between Hero Mother Tree (x=-0.12) & Tree #3 (x=+5.12)
        t = (y_sim + 15.0) / 17.0
        s = t * t * (3.0 - 2.0 * t)
        return 1.80 + 0.85 * s
    # Deep forest winding fire-road
    return 2.65 + 4.8 * math.sin((y_sim - 2.0) * 0.052)


def base_terrain_height_sim(x: float, y: float) -> float:
    """Exact base Yosemite watershed terrain height matching Simulature v17 tree root placement."""
    z = (
        0.55 * math.sin(x * 0.024) * math.cos(y * 0.022)
        + 0.32 * math.sin(x * 0.065 + 0.4) * math.cos(y * 0.055 - 0.2)
        + 0.14 * math.sin(x * 0.18 - y * 0.15 + 0.9)
    )
    if y > 36.0:
        dy = y - 36.0
        z += 0.12 * (dy ** 1.18) + 2.4 * math.sin(x * 0.038 + 0.7) * math.cos(y * 0.032)
    return z


def terrain_height_sim(x: float, y: float) -> float:
    """Valley terrain height including carved Sierra alpine creek channel (strictly in y < -8 so zero trees float!)."""
    z = base_terrain_height_sim(x, y)
    cy = creek_center_y(x)
    dc = abs(y - cy)
    if dc < 7.5 and y < -7.0:
        # Smooth natural U-shaped gravel creek bed (-0.72m deep, ~4.6m channel width)
        bed = math.exp(-((dc / 2.55) ** 2.2))
        z -= 0.72 * bed
    # Subtle compacted dirt trail leveling so vehicles glide smoothly over meadow bumps
    tx = trail_center_x(y)
    dt = abs(x - tx)
    if dt < 3.6 and -38.0 <= y <= 70.0:
        tr = math.exp(-((dt / 2.2) ** 2.4))
        # Tiny realistic twin wheel ruts (-0.025m)
        rut = math.exp(-(((abs(dt - 0.82)) / 0.34) ** 2))
        z -= 0.028 * tr * rut
    return z


def creek_water_height_sim(x: float) -> float:
    cy = creek_center_y(x)
    return base_terrain_height_sim(x, cy) - 0.20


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
        self.col: list[np.ndarray] = []
        self.idx: list[np.ndarray] = []
        self.vcount = 0

    def add_chunk(
        self,
        p: np.ndarray,
        n: np.ndarray,
        u: np.ndarray,
        tri: np.ndarray,
        c: np.ndarray | None = None,
    ) -> None:
        if len(p) == 0 or len(tri) == 0:
            return
        self.pos.append(p.astype(np.float32, copy=False))
        self.nrm.append(n.astype(np.float32, copy=False))
        self.uv.append(u.astype(np.float32, copy=False))
        if c is None:
            self.col.append(np.ones((len(p), 4), dtype=np.float32))
        elif c.shape[-1] == 3:
            c4 = np.ones((len(p), 4), dtype=np.float32)
            c4[:, :3] = c
            self.col.append(c4)
        else:
            self.col.append(c.astype(np.float32, copy=False))
        self.idx.append(tri.astype(np.uint32, copy=False) + self.vcount)
        self.vcount += len(p)

    def finalize(self):
        if self.vcount == 0:
            return None
        P = np.concatenate(self.pos, axis=0)
        N = np.concatenate(self.nrm, axis=0)
        U = np.concatenate(self.uv, axis=0)
        C = np.concatenate(self.col, axis=0)
        I = np.concatenate(self.idx, axis=0)
        ln = np.linalg.norm(N, axis=-1, keepdims=True)
        N = np.where(ln > 1e-6, N / np.maximum(ln, 1e-6), np.array([0.0, 1.0, 0.0], np.float32))
        return P, N, U, C, I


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
    """Load real Simulature v17 3,800-flake jigsaw bark PBR maps (2048^2 calibrated Yosemite cinnamon-chestnut!)."""
    alb = Image.open(BARK_DIR / "bark_albedo.png").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    a_np = np.asarray(alb, dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(BARK_DIR / "bark_ao.png").convert("L").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    a_np = np.clip((a_np ** 1.04) * 0.94 * (0.64 + 0.36 * ao[..., None]), 0.020, 0.97)
    alb_b = png_bytes_from_img(Image.fromarray((a_np * 255.0).round().astype(np.uint8), mode="RGB"))

    nrm = Image.open(BARK_DIR / "bark_normal.png").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    nrm_b = png_bytes_from_img(nrm)

    rgh = np.asarray(Image.open(BARK_DIR / "bark_rough.png").convert("L").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.uint8)
    mr = np.zeros((2048, 2048, 3), dtype=np.uint8)
    mr[..., 1] = np.clip(rgh, 215, 252)
    mr_b = png_bytes_from_img(Image.fromarray(mr, mode="RGB"))
    return alb_b, nrm_b, mr_b


def make_deadwood_texture() -> bytes:
    """Weathered Yosemite silver-taupe driftwood & timber bridge plank texture derived from Simulature v17 bark."""
    alb = np.asarray(Image.open(BARK_DIR / "bark_albedo.png").convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(BARK_DIR / "bark_ao.png").convert("L").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
    desat = luma[..., None] * np.array([0.85, 0.80, 0.72], dtype=np.float32) + alb * 0.20
    out = np.clip((desat ** 1.12) * 0.64 * (0.42 + 0.58 * ao[..., None]), 0.02, 0.84)
    return png_bytes_from_img(Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB"))


def yellow_grass_patch(x: float, y: float) -> float:
    """Smooth organic Yosemite golden-yellow dry-meadow patch mask [0..1] shared by terrain & bunchgrass!
    High values = warm sunlit golden-wheat California summer grass; low values = moist emerald grass & fern beds.
    """
    n1 = math.sin(x * 0.16 + 0.7) * math.cos(y * 0.14 - 0.4)
    n2 = math.sin(x * 0.31 - y * 0.25 + 1.9) * 0.55
    n3 = math.cos(x * 0.08 + y * 0.09 - 0.6) * 0.65
    raw = 0.54 + 0.34 * n1 + 0.22 * n2 + 0.26 * n3
    # Keep creek banks moist & lush green, while sunny meadow benches & foreground clearings bloom golden-yellow!
    cy = creek_center_y(x)
    creek_damp = math.exp(-((abs(y - cy) / 4.2) ** 2))
    val = raw - 0.52 * creek_damp + (0.14 if y < -18.0 else 0.0)
    # Crisp organic meadow patch transitions (smoothstep [0.32..0.70])
    t = max(0.0, min(1.0, (val - 0.32) / 0.38))
    return t * t * (3.0 - 2.0 * t)


def make_forest_floor_textures() -> tuple[bytes, bytes]:
    """Photographic 2048^2 Sierra decomposed-granite dirt, real fine grit/pebbles & pine-needle litter (ZERO blobby oatmeal!)."""
    N = 2048
    rng = np.random.default_rng(7031)
    maps_v2 = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-isla\assets\isla_vista\maps_v2")
    sand_alb_p = maps_v2 / "coastal_sand_2k_albedo.png"
    sand_nrm_p = maps_v2 / "coastal_sand_2k_normal.png"
    grav_alb_p = maps_v2 / "roof_gravel_2k_albedo.png"
    grav_nrm_p = maps_v2 / "roof_gravel_2k_normal.png"

    if sand_alb_p.is_file() and grav_alb_p.is_file():
        s_alb = np.asarray(Image.open(sand_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        g_alb = np.asarray(Image.open(grav_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        s_nrm = np.asarray(Image.open(sand_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        g_nrm = np.asarray(Image.open(grav_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        # Normalize both albedo sources around ~0.68 neutral earth luminance so vertex biome COLOR_0 drives exact hue cleanly!
        s_luma = (0.299 * s_alb[..., 0] + 0.587 * s_alb[..., 1] + 0.114 * s_alb[..., 2]).mean()
        g_luma = (0.299 * g_alb[..., 0] + 0.587 * g_alb[..., 1] + 0.114 * g_alb[..., 2]).mean()
        s_alb = np.clip(s_alb * (0.68 / max(s_luma, 0.1)), 0.12, 0.96)
        g_alb = np.clip(g_alb * (0.66 / max(g_luma, 0.1)), 0.10, 0.96)
        # Organic subtle blend between fine decomposed granite sand (72%) and crisp fine mineral gravel (28%)
        alb = s_alb * 0.72 + g_alb * 0.28
        nrm = s_nrm * 0.65 + g_nrm * 0.35
    else:
        alb = np.full((N, N, 3), 0.66, dtype=np.float32)
        nrm = np.zeros((N, N, 3), dtype=np.float32)
        nrm[..., 2] = 1.0

    # Add fine high-frequency quartz/biotite sand sparkle + 32,000 crisp fallen pine-needle micro-strokes!
    grit = rng.normal(0.0, 0.045, (N, N)).astype(np.float32)
    alb = np.clip(alb + grit[..., None], 0.10, 0.96)

    needles = np.zeros((N, N), dtype=np.float32)
    n_strokes = 32000
    sx = rng.integers(0, N, size=n_strokes)
    sy = rng.integers(0, N, size=n_strokes)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_strokes)
    lens = rng.integers(9, 26, size=n_strokes)
    ca = np.cos(ang)
    sa = np.sin(ang)
    for step in range(26):
        m = step < lens
        px = (sx[m] + np.round(ca[m] * step).astype(np.int32)) % N
        py = (sy[m] + np.round(sa[m] * step).astype(np.int32)) % N
        needles[py, px] = np.minimum(1.0, needles[py, px] + 0.42)
    needles = 0.60 * needles + 0.10 * (
        np.roll(needles, 1, 0) + np.roll(needles, -1, 0) + np.roll(needles, 1, 1) + np.roll(needles, -1, 1)
    )

    # Blend subtle warm russet pine-needle slivers into the photographic decomposed granite texture
    alb[..., 0] = np.clip(alb[..., 0] * (1.0 - 0.16 * needles) + 0.26 * needles, 0.08, 0.98)
    alb[..., 1] = np.clip(alb[..., 1] * (1.0 - 0.22 * needles) + 0.16 * needles, 0.07, 0.97)
    alb[..., 2] = np.clip(alb[..., 2] * (1.0 - 0.30 * needles) + 0.06 * needles, 0.05, 0.95)
    srgb = (alb * 255.0).round().astype(np.uint8)

    # Subtle needle micro-relief folded cleanly into real photographic sand/gravel normal map (NO blobby craters!)
    gx = (np.roll(needles, -1, axis=1) - np.roll(needles, 1, axis=1)) * 1.15
    gy = (np.roll(needles, -1, axis=0) - np.roll(needles, 1, axis=0)) * 1.15
    nx = nrm[..., 0] * 0.72 - gx
    ny = nrm[..., 1] * 0.72 + gy
    nz = np.maximum(0.25, nrm[..., 2])
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    n_u8 = (np.clip(np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1), 0, 1) * 255.0).round().astype(np.uint8)
    return png_bytes_from_img(Image.fromarray(srgb, mode="RGB")), png_bytes_from_img(Image.fromarray(n_u8, mode="RGB"))


def make_granite_textures() -> tuple[bytes, bytes]:
    """Sharp 1024^2 Yosemite salt-and-pepper granodiorite albedo + fractured rock normal map."""
    N = 1024
    rng = np.random.default_rng(4421)
    y = np.linspace(0, 1, N, endpoint=False, dtype=np.float32)
    x = np.linspace(0, 1, N, endpoint=False, dtype=np.float32)
    X, Y = np.meshgrid(x, y)

    macro = (
        0.50 * np.sin(2 * math.pi * (X * 2.0 + Y * 1.0) + 0.5)
        + 0.35 * np.sin(2 * math.pi * (X * 5.0 - Y * 4.0) + 1.4)
        + 0.25 * np.cos(2 * math.pi * (X * 9.0 + Y * 7.0) - 0.8)
    )
    ridge = 1.0 - np.abs(np.sin(2 * math.pi * (X * 4.0 + Y * 3.0 + 0.18 * macro)))
    crack = np.clip((ridge - 0.85) / 0.15, 0.0, 1.0)

    fine = rng.normal(0.0, 1.0, (N, N)).astype(np.float32)
    med = fine.copy()
    for _ in range(3):
        med = (med + np.roll(med, 1, 0) + np.roll(med, -1, 0) + np.roll(med, 1, 1) + np.roll(med, -1, 1)) * 0.2
    biotite = (fine < -1.10).astype(np.float32)
    quartz = (fine > 1.20).astype(np.float32)

    base = np.clip(0.56 + 0.10 * macro + 0.09 * med + 0.16 * quartz - 0.20 * biotite - 0.26 * crack, 0.06, 0.94)
    rgb = (np.stack([base * 0.98, base * 0.97, base * 0.95], axis=-1) * 255.0).round().astype(np.uint8)

    h = 0.5 + 0.20 * macro + 0.15 * med + 0.05 * fine - 0.32 * crack
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 4.2
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 4.2
    nx, ny, nz = -gx, gy, np.ones_like(h)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    n_u8 = (np.clip(np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1), 0, 1) * 255.0).round().astype(np.uint8)
    return png_bytes_from_img(Image.fromarray(rgb, mode="RGB")), png_bytes_from_img(Image.fromarray(n_u8, mode="RGB"))


def sample_ground_light(data, x: float, y: float) -> float:
    """Sample real Simulature v17 emergent canopy shade / sunlight grid [0..1]."""
    gl = data["ground_light"]
    eb = data["eco_bounds"]  # [xmin, xmax, ymin, ymax]
    h, w = gl.shape
    fx = (x - float(eb[0])) / max(float(eb[1] - eb[0]), 1e-5)
    fy = (y - float(eb[2])) / max(float(eb[3] - eb[2]), 1e-5)
    if fx < 0.0 or fx > 1.0 or fy < 0.0 or fy > 1.0:
        return 0.92 if y < 0.0 else 0.45
    ix = min(w - 1, max(0, int(fx * (w - 1))))
    iy = min(h - 1, max(0, int(fy * (h - 1))))
    return float(gl[iy, ix])


def build_terrain_creek_bridge_and_monoliths(
    data,
    mb_floor: MeshBuilder,
    mb_water: MeshBuilder,
    mb_peaks: MeshBuilder,
    mb_bridge_deck: MeshBuilder,
    mb_bridge_logs: MeshBuilder,
) -> None:
    # 1) Valley floor (300m x 250m, higher resolution 184x168 for razor-crisp creek banks & dirt road ruts!)
    NX, NY = 184, 168
    xs = np.linspace(-150.0, 150.0, NX + 1, dtype=np.float32)
    ys = np.linspace(-52.0, 198.0, NY + 1, dtype=np.float32)
    P = np.zeros(((NY + 1) * (NX + 1), 3), dtype=np.float32)
    U = np.zeros(((NY + 1) * (NX + 1), 2), dtype=np.float32)
    C = np.ones(((NY + 1) * (NX + 1), 4), dtype=np.float32)

    # Extract trunk xy centers for warm cinnamon pine-needle duff blankets under every mature tree!
    pts_all = data["pts"]
    starts, orders = data["br_starts"], data["br_orders"]
    trunk_xy = pts_all[starts[orders == 0], :2]
    # Deduplicate close root buttresses to ~253 unique trunk centers
    trunk_grid = {}
    for tx, ty in trunk_xy:
        key = (int(round(tx * 0.5)), int(round(ty * 0.5)))
        if key not in trunk_grid:
            trunk_grid[key] = (float(tx), float(ty))
    trunks = np.array(list(trunk_grid.values()), dtype=np.float32)

    # Rich warm Yosemite linear biome albedo colors matching Cycles v17 (distinct golden-yellow dry patches + moist green meadow + toasted pine duff!)
    c_meadow = np.array([0.16, 0.23, 0.068], dtype=np.float32)      # Moist lush Sierra meadow clover/grass bed
    c_meadow_gold = np.array([0.46, 0.35, 0.125], dtype=np.float32) # Distinct sun-baked golden-yellow California grass patches!
    c_duff = np.array([0.28, 0.125, 0.044], dtype=np.float32)       # Deep toasted cinnamon Ponderosa pine-needle duff!
    c_shade = np.array([0.15, 0.090, 0.040], dtype=np.float32)      # Dark rich woodland humus
    c_trail = np.array([0.36, 0.27, 0.175], dtype=np.float32)       # Natural muted decomposed-granite Yosemite dirt road (NOT bright fake tan!)
    c_rut = np.array([0.21, 0.15, 0.092], dtype=np.float32)         # Compacted darker earth twin tire tracks
    c_bank = np.array([0.09, 0.135, 0.048], dtype=np.float32)       # Wet mossy alpine creek bank
    c_bed = np.array([0.12, 0.10, 0.078], dtype=np.float32)         # Submerged Sierra river gravel & cobble bed

    idx_v = 0
    for y in ys:
        yf = float(y)
        tx_road = trail_center_x(yf)
        for x in xs:
            xf = float(x)
            z = terrain_height_sim(xf, yf)
            P[idx_v] = (xf, z, -yf)
            # 2.55x higher UV density (1.78m per 2048px tile -> razor-sharp dirt grit & pine needles!)
            U[idx_v] = (xf * 0.56, yf * 0.56)

            # Biome blending via real Simulature ground_light + distinct golden-yellow grass patches!
            gl = sample_ground_light(data, xf, yf)
            yp = yellow_grass_patch(xf, yf)
            col = c_meadow * (1.0 - yp) + c_meadow_gold * yp

            # Under-canopy shade -> rich reddish-cinnamon Ponderosa needle duff
            shade_w = max(0.0, min(1.0, (0.72 - gl) / 0.55))
            if yf > -6.0:
                shade_w = max(shade_w, min(1.0, (yf + 6.0) / 14.0) * 0.78)
            col = col * (1.0 - shade_w) + (c_duff * 0.65 + c_shade * 0.35) * shade_w

            # Strong cinnamon needle duff halo right around every tree trunk!
            if yf > -7.0 and len(trunks) > 0:
                d2 = (trunks[:, 0] - xf) ** 2 + (trunks[:, 1] - yf) ** 2
                dmin = math.sqrt(float(d2.min()))
                if dmin < 4.5:
                    dw = math.exp(-((dmin / 2.6) ** 2))
                    col = col * (1.0 - 0.72 * dw) + c_duff * (0.72 * dw)

            # Organic feathered Yosemite backcountry dirt trail (irregular grass-invaded edges + twin compacted wheel tracks!)
            edge_wobble = 0.38 * math.sin(yf * 0.42 + xf * 0.25) + 0.22 * math.cos(yf * 1.15 - xf * 0.55)
            dt = abs(xf - tx_road)
            if dt < 3.6 and -42.0 <= yf <= 85.0:
                tw = math.exp(-((max(0.0, dt - 0.15 + edge_wobble * 0.35) / 1.95) ** 2.6))
                rut_w = math.exp(-(((abs(dt - 0.82)) / 0.36) ** 2))
                center_grass = math.exp(-((dt / 0.44) ** 2)) * (0.35 + 0.35 * yp)
                road_c = c_trail * (1.0 - 0.50 * rut_w) + c_rut * (0.50 * rut_w)
                # Subtle grassy crown down the center of the two-track forest road (classic National Park backcountry road!)
                road_c = road_c * (1.0 - 0.38 * center_grass) + col * (0.38 * center_grass)
                col = col * (1.0 - 0.85 * tw) + road_c * (0.85 * tw)

            # Sparkling alpine creek wet mossy banks & dark submerged river gravel bed
            cy = creek_center_y(xf)
            dc = abs(yf - cy)
            if dc < 5.6:
                bw = math.exp(-((dc / 3.4) ** 2.6))
                col = col * (1.0 - 0.72 * bw) + c_bank * (0.72 * bw)
                if dc < 2.8:
                    cw = math.exp(-((dc / 1.95) ** 3.0))
                    col = col * (1.0 - 0.90 * cw) + c_bed * (0.90 * cw)

            C[idx_v, :3] = col
            idx_v += 1

    jj, ii = np.meshgrid(np.arange(NY, dtype=np.uint32), np.arange(NX, dtype=np.uint32), indexing="ij")
    s = NX + 1
    v00, v10 = (jj * s + ii).ravel(), (jj * s + ii + 1).ravel()
    v11, v01 = ((jj + 1) * s + ii + 1).ravel(), ((jj + 1) * s + ii).ravel()
    I = np.stack([v00, v10, v11, v00, v11, v01], axis=-1).ravel()
    N = compute_smooth_normals(P, I)
    mb_floor.add_chunk(P, N, U, I, C)

    # 2) Sparkling Yosemite Alpine Creek Water Surface Ribbon (mapped to native WaterRipples RT shader!)
    WX, WY = 128, 10
    wxs = np.linspace(-88.0, 88.0, WX + 1, dtype=np.float32)
    vs_w = np.linspace(-1.0, 1.0, WY + 1, dtype=np.float32)
    Pw = np.zeros(((WY + 1) * (WX + 1), 3), dtype=np.float32)
    Uw = np.zeros(((WY + 1) * (WX + 1), 2), dtype=np.float32)
    idx_w = 0
    for j, vf in enumerate(vs_w):
        for i, xf in enumerate(wxs):
            cy = creek_center_y(float(xf))
            hw = 2.75 + 0.45 * math.sin(float(xf) * 0.14 + 0.8)
            wy = cy + float(vf) * hw
            wz = creek_water_height_sim(float(xf))
            Pw[idx_w] = (float(xf), wz, -wy)
            Uw[idx_w] = (float(xf) * 0.25, float(vf) * 1.4)
            idx_w += 1
    jj, ii = np.meshgrid(np.arange(WY, dtype=np.uint32), np.arange(WX, dtype=np.uint32), indexing="ij")
    sw = WX + 1
    w00, w10 = (jj * sw + ii).ravel(), (jj * sw + ii + 1).ravel()
    w11, w01 = ((jj + 1) * sw + ii + 1).ravel(), ((jj + 1) * sw + ii).ravel()
    Iw = np.stack([w00, w10, w11, w00, w11, w01], axis=-1).ravel()
    Nw = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (len(Pw), 1))
    mb_water.add_chunk(Pw, Nw, Uw, Iw)

    # 3) Drivable Weathered Yosemite Timber Log Bridge spanning the alpine creek along the dirt trail!
    bx = trail_center_x(-15.0)
    by = creek_center_y(bx)
    # Tangent along trail crossing creek
    dx_t = trail_center_x(by + 3.0) - trail_center_x(by - 3.0)
    dy_t = 6.0
    tl = math.hypot(dx_t, dy_t)
    fwd = np.array([dx_t / tl, dy_t / tl], dtype=np.float32)
    rgt = np.array([fwd[1], -fwd[0]], dtype=np.float32)
    bridge_len = 8.4
    bridge_w = 4.6
    z_start = terrain_height_sim(bx - fwd[0] * (bridge_len * 0.5), by - fwd[1] * (bridge_len * 0.5))
    z_end = terrain_height_sim(bx + fwd[0] * (bridge_len * 0.5), by + fwd[1] * (bridge_len * 0.5))
    z_crown = max(z_start, z_end, creek_water_height_sim(bx) + 0.42) + 0.16

    def bridge_z(sf: float) -> float:
        # Smooth arched timber deck flush with dirt trail approaches at sf=0 and sf=1 (zero wheel bump!)
        z_lin = z_start * (1.0 - sf) + z_end * sf
        arch = math.sin(sf * math.pi) ** 1.15
        return z_lin + (z_crown - 0.5 * (z_start + z_end)) * arch

    def add_oriented_box(mb: MeshBuilder, c_sim: np.ndarray, half: np.ndarray, col_rgb: np.ndarray, uv_scale: float = 0.6, pitch_rad: float = 0.0):
        # Local box in (rgt, tilted_fwd, tilted_up) coordinates so bridge planks follow the arch smoothly with ZERO stair-stepping!
        sx, sy, sz = float(half[0]), float(half[1]), float(half[2])
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        ax_x = np.array([rgt[0], rgt[1], 0.0], np.float32)
        ax_y = np.array([fwd[0] * cp, fwd[1] * cp, sp], np.float32)
        ax_z = np.array([-fwd[0] * sp, -fwd[1] * sp, cp], np.float32)
        faces = [
            (ax_z,  sz, ax_x, sx, ax_y, sy),   # top
            (-ax_z, sz, ax_x, sx, -ax_y, sy),  # bottom
            (ax_x,  sx, ax_y, sy, ax_z, sz),   # right
            (-ax_x, sx, -ax_y, sy, ax_z, sz),  # left
            (ax_y,  sy, -ax_x, sx, ax_z, sz),  # front
            (-ax_y, sy, ax_x, sx, ax_z, sz),   # back
        ]
        bp, bn, bu, bi = [], [], [], []
        vc = 0
        for n_dir, d_n, u_dir, d_u, v_dir, d_v in faces:
            fc = c_sim + n_dir * d_n
            v0 = fc - u_dir * d_u - v_dir * d_v
            v1 = fc + u_dir * d_u - v_dir * d_v
            v2 = fc + u_dir * d_u + v_dir * d_v
            v3 = fc - u_dir * d_u + v_dir * d_v
            bp.extend([v0, v1, v2, v3])
            bn.extend([n_dir] * 4)
            bu.extend([[0, 0], [d_u * 2 * uv_scale, 0], [d_u * 2 * uv_scale, d_v * 2 * uv_scale], [0, d_v * 2 * uv_scale]])
            bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
            vc += 4
        P_b = sim_to_yup(np.array(bp, np.float32))
        N_b = sim_to_yup(np.array(bn, np.float32))
        U_b = np.array(bu, np.float32)
        I_b = np.array(bi, np.uint32)
        C_b = np.tile(np.array([col_rgb[0], col_rgb[1], col_rgb[2], 1.0], np.float32), (len(P_b), 1))
        mb.add_chunk(P_b, N_b, U_b, I_b, C_b)

    def bridge_pitch(sf: float) -> float:
        eps = 0.015
        z0 = bridge_z(max(0.0, sf - eps))
        z1 = bridge_z(min(1.0, sf + eps))
        ds = (min(1.0, sf + eps) - max(0.0, sf - eps)) * bridge_len
        return math.atan2(z1 - z0, max(ds, 1e-4))

    rng_br = np.random.default_rng(5519)
    # 28 smoothly slope-tilted warm weathered Yosemite cedar timber deck planks!
    n_planks = 28
    plank_l = bridge_len / n_planks
    for pi in range(n_planks):
        sf = (pi + 0.5) / n_planks
        sm = (sf - 0.5) * bridge_len
        px = bx + fwd[0] * sm
        py = by + fwd[1] * sm
        pz = bridge_z(sf) - 0.052 + float(rng_br.uniform(-0.003, 0.003))
        tint = float(rng_br.uniform(0.84, 1.14))
        add_oriented_box(
            mb_bridge_deck,
            np.array([px, py, pz], np.float32),
            np.array([bridge_w * 0.5, plank_l * 0.48, 0.062], np.float32),
            np.array([1.22 * tint, 0.90 * tint, 0.58 * tint], np.float32),
            uv_scale=0.55,
            pitch_rad=bridge_pitch(sf),
        )
    # 4 heavy rough-hewn Ponderosa stringer logs supporting the bridge underneath
    for sx_off in (-1.95, -0.68, 0.68, 1.95):
        ns_l, nr_l = 12, 10
        angs = np.linspace(0, 2 * math.pi, nr_l + 1, dtype=np.float32)
        V = np.zeros((ns_l, nr_l + 1, 3), np.float32)
        UV = np.zeros((ns_l, nr_l + 1, 2), np.float32)
        for si in range(ns_l):
            sf = si / float(ns_l - 1)
            sm = (sf - 0.5) * (bridge_len + 0.6)
            cx = bx + fwd[0] * sm + rgt[0] * sx_off
            cy_l = by + fwd[1] * sm + rgt[1] * sx_off
            cz = bridge_z(sf) - 0.28
            r_l = 0.20
            V[si, :, 0] = cx + rgt[0] * np.cos(angs) * r_l
            V[si, :, 1] = cy_l + rgt[1] * np.cos(angs) * r_l
            V[si, :, 2] = cz + np.sin(angs) * r_l
            UV[si, :, 0] = np.linspace(0, 1.0, nr_l + 1)
            UV[si, :, 1] = sf * 3.5
        Pl = sim_to_yup(V.reshape(-1, 3))
        st = nr_l + 1
        ii, jj = np.meshgrid(np.arange(ns_l - 1, dtype=np.uint32), np.arange(nr_l, dtype=np.uint32), indexing="ij")
        Il = np.stack([ii * st + jj, ii * st + jj + 1, (ii + 1) * st + jj + 1, ii * st + jj, (ii + 1) * st + jj + 1, (ii + 1) * st + jj], axis=-1).ravel()
        mb_bridge_logs.add_chunk(Pl, compute_smooth_normals(Pl, Il), UV.reshape(-1, 2), Il)

    # Rustic Yosemite cedar wheel-guard curbs, upright timber posts & horizontal top handrails!
    for side in (-1.0, 1.0):
        for seg in range(6):
            sf = (seg + 0.5) / 6.0
            sm = (sf - 0.5) * (bridge_len * 0.90)
            cx = bx + fwd[0] * sm + rgt[0] * (side * (bridge_w * 0.5 - 0.14))
            cy_c = by + fwd[1] * sm + rgt[1] * (side * (bridge_w * 0.5 - 0.14))
            cz = bridge_z(sf) + 0.09
            add_oriented_box(
                mb_bridge_deck,
                np.array([cx, cy_c, cz], np.float32),
                np.array([0.11, bridge_len * 0.078, 0.095], np.float32),
                np.array([1.05, 0.76, 0.48], np.float32),
                uv_scale=0.6,
                pitch_rad=bridge_pitch(sf),
            )
            # Rustic split-rail horizontal top handrail following the bridge arch
            add_oriented_box(
                mb_bridge_deck,
                np.array([cx, cy_c, bridge_z(sf) + 0.78], np.float32),
                np.array([0.075, bridge_len * 0.078, 0.065], np.float32),
                np.array([1.14, 0.84, 0.54], np.float32),
                uv_scale=0.6,
                pitch_rad=bridge_pitch(sf),
            )
        for end_sf in (0.06, 0.50, 0.94):
            sm = (end_sf - 0.5) * bridge_len
            cx = bx + fwd[0] * sm + rgt[0] * (side * (bridge_w * 0.5 - 0.14))
            cy_p = by + fwd[1] * sm + rgt[1] * (side * (bridge_w * 0.5 - 0.14))
            cz = bridge_z(end_sf) + 0.44
            add_oriented_box(
                mb_bridge_deck,
                np.array([cx, cy_p, cz], np.float32),
                np.array([0.095, 0.095, 0.44], np.float32),
                np.array([0.96, 0.70, 0.44], np.float32),
                uv_scale=0.8,
            )

    # 4) Photoreal Distant Yosemite Glacial Granite Range (220x110 crisp crags, dark conifer timberline, weathered granite — ZERO wavy plastic wall!)
    MX, MY = 220, 110
    rng_m = np.random.default_rng(9412)
    u = np.linspace(0.0, 1.0, MX + 1, dtype=np.float32)
    v = np.linspace(0.0, 1.0, MY + 1, dtype=np.float32)
    UU, VV = np.meshgrid(u, v)
    h = np.zeros((MY + 1, MX + 1), dtype=np.float32)
    amp = 1.0
    for oct_i, (fx, fy) in enumerate([(3, 2), (7, 4), (15, 8), (31, 16), (63, 32), (110, 54)]):
        g = rng_m.uniform(-1.0, 1.0, size=(fy + 2, fx + 2)).astype(np.float32)
        gx, gy = UU * fx, VV * fy
        ix, iy = np.clip(gx.astype(np.int32), 0, fx), np.clip(gy.astype(np.int32), 0, fy)
        tx, ty = gx - ix, gy - iy
        sx, sy = tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty)
        val = ((1 - sx) * (1 - sy) * g[iy, ix] + sx * (1 - sy) * g[iy, ix + 1]
               + (1 - sx) * sy * g[iy + 1, ix] + sx * sy * g[iy + 1, ix + 1])
        h += amp * ((0.55 + 0.45 * val) if oct_i == 0 else (1.0 - np.abs(val)) ** 1.38)
        amp *= 0.48
    h = (h - h.min()) / max(float(h.max() - h.min()), 1e-5)

    Pm = np.zeros(((MY + 1) * (MX + 1), 3), dtype=np.float32)
    Um = np.zeros(((MY + 1) * (MX + 1), 2), dtype=np.float32)
    Cm = np.ones(((MY + 1) * (MX + 1), 4), dtype=np.float32)
    idx_v = 0
    for j in range(MY + 1):
        vf = j / float(MY)
        y = 215.0 + vf * 360.0
        env_y = math.sin(vf * math.pi) ** 0.78
        for i in range(MX + 1):
            uf = i / float(MX)
            x = -580.0 + uf * 1160.0
            p_left = 0.82 * math.exp(-((uf - 0.25) / 0.14) ** 2)
            du_hd = uf - 0.57
            hd_w = 0.065 if du_hd < 0.0 else 0.165
            p_halfdome = 1.05 * math.exp(-(abs(du_hd / hd_w) ** 2.2)) * (0.48 + 0.52 * math.exp(-((vf - 0.50) / 0.34) ** 2))
            p_right = 0.72 * math.exp(-((uf - 0.80) / 0.16) ** 2)
            massif = 0.32 + p_left + p_halfdome + p_right
            elev = -6.0 + env_y * massif * (84.0 * float(h[j, i]) + 36.0)
            Pm[idx_v] = (x, elev, -y)
            Um[idx_v] = (uf * 58.0, vf * 29.0)
            idx_v += 1

    jj, ii = np.meshgrid(np.arange(MY, dtype=np.uint32), np.arange(MX, dtype=np.uint32), indexing="ij")
    sm = MX + 1
    v00, v10 = (jj * sm + ii).ravel(), (jj * sm + ii + 1).ravel()
    v11, v01 = ((jj + 1) * sm + ii + 1).ravel(), ((jj + 1) * sm + ii).ravel()
    Im = np.stack([v00, v10, v11, v00, v11, v01], axis=-1).ravel()
    Nm = compute_smooth_normals(Pm, Im)

    # Authentic Cycles-matched Yosemite weathered fractured granite & dark pine-forested foothills!
    elev_m = Pm[:, 1]
    slope_up = np.clip(Nm[:, 1], 0.0, 1.0)
    c_talus = np.array([0.045, 0.072, 0.036], np.float32)       # Deep conifer-forested Sierra foothills
    c_cliff_warm = np.array([0.34, 0.32, 0.30], np.float32)     # Weathered silver-tan Yosemite granite
    c_cliff_cool = np.array([0.14, 0.155, 0.18], np.float32)    # Dark fractured granite water-streaks
    c_snow = np.array([0.74, 0.76, 0.80], np.float32)           # High Sierra alpine snow couloirs

    tree_line = np.clip((elev_m - 44.0) / 38.0, 0.0, 1.0)
    steep_rock = np.clip((0.76 - slope_up) / 0.24, 0.0, 1.0)
    rock_m = np.maximum(tree_line, steep_rock * np.clip((elev_m - 16.0) / 28.0, 0.0, 1.0))
    crag_var = h.ravel()
    cliff_col = c_cliff_cool[None, :] * (1.0 - crag_var[:, None]) + c_cliff_warm[None, :] * crag_var[:, None]
    base_col = c_talus[None, :] * (1.0 - rock_m[:, None]) + cliff_col * rock_m[:, None]
    snow_mask = np.clip((elev_m - 115.0) / 42.0, 0.0, 1.0) * np.clip((slope_up - 0.56) / 0.24, 0.0, 1.0)
    Cm[:, :3] = base_col * (1.0 - snow_mask[:, None]) + c_snow[None, :] * snow_mask[:, None]
    mb_peaks.add_chunk(Pm, Nm, Um, Im, Cm)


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
        if is_batch and order >= 2:
            continue

        s0, k = int(starts[b_idx]), int(counts[b_idx])
        if k < 2:
            continue
        pts = pts_all[s0 : s0 + k]
        rads = rads_all[s0 : s0 + k]

        if order == 0:
            n_sides = 32 if (tid < 6) else (20 if not is_batch else 10)
        elif order == 1:
            n_sides = 9 if not is_batch else 5
        elif order == 2:
            n_sides = 6
        else:
            n_sides = 4

        if order == 0 and tid < 14:
            n_sub = 56 if tid < 6 else 32
            ts_old = np.linspace(0.0, 1.0, k, dtype=np.float32)
            ts_new = np.linspace(0.0, 1.0, n_sub, dtype=np.float32)
            pts = np.stack([np.interp(ts_new, ts_old, pts[:, a]) for a in range(3)], axis=-1).astype(np.float32)
            rads = np.interp(ts_new, ts_old, rads).astype(np.float32)
            k = n_sub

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

        angs = np.linspace(0.0, 2.0 * math.pi, n_sides + 1, dtype=np.float32)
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
        # Subtle root-base ambient occlusion & mossy bark grounding via COLOR_0!
        z_local = V_sim[:, :, 2] - float(pts[0, 2])
        root_ao = np.clip(0.55 + 0.45 * (z_local / 1.4), 0.52, 1.0).ravel()
        C = np.ones((len(P), 4), dtype=np.float32)
        C[:, 0] = root_ao
        C[:, 1] = np.clip(root_ao * (1.06 - 0.06 * root_ao), 0.50, 1.0)
        C[:, 2] = root_ao * 0.94

        stride = n_sides + 1
        ii, jj = np.meshgrid(np.arange(k - 1, dtype=np.uint32), np.arange(n_sides, dtype=np.uint32), indexing="ij")
        v00 = (ii * stride + jj).ravel()
        v01 = (ii * stride + jj + 1).ravel()
        v10 = ((ii + 1) * stride + jj).ravel()
        v11 = ((ii + 1) * stride + jj + 1).ravel()
        I = np.stack([v00, v01, v11, v00, v11, v10], axis=-1).ravel()

        if is_dead:
            mb_dead.add_chunk(P, N, U, I, C)
        elif order == 0:
            mb_trunk.add_chunk(P, N, U, I, C)
        else:
            mb_limb.add_chunk(P, N, U, I, C)


def build_pine_needle_canopies_and_cones(data, mb_needles: list[MeshBuilder], mb_cones: MeshBuilder) -> None:
    """Build 72,000 dense, layered horizontal Pinus ponderosa bough sprays with botanical COLOR_0 gradients!
    4.2x denser than v2 -> eliminates all detached starburst gaps while preserving crisp Crown Shyness sky rivers!
    """
    spos, sdir, sscl, svar, stids = (
        data["shoot_pos"], data["shoot_dir"], data["shoot_scl"], data["shoot_var"], data["shoot_tree_ids"]
    )
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 18
    rng = np.random.default_rng(7701)

    # Feathery botanical Ponderosa pine fan-spray prototype:
    # 19 slender, delicate curved pine needles (w = 5.5..9mm — ZERO chunky bamboo leaves!)
    tuft_p, tuft_n, tuft_u, tuft_i, tuft_grad = [], [], [], [], []
    vc = 0
    for bi in range(19):
        f = bi / 18.0
        az = (bi * 2.399963229728653) + rng.uniform(-0.22, 0.22)
        pitch = math.radians(46.0 + 34.0 * math.sin(f * math.pi) + rng.uniform(-12.0, 12.0))
        d = np.array([math.sin(pitch) * math.cos(az), math.sin(pitch) * math.sin(az), math.cos(pitch) * 0.68], np.float32)
        d /= max(float(np.linalg.norm(d)), 1e-5)
        side = np.array([-math.sin(az), math.cos(az), 0.0], np.float32)
        ln = float(rng.uniform(0.19, 0.30))
        w = float(rng.uniform(0.0055, 0.0092))
        base = np.array([math.cos(az) * 0.035, math.sin(az) * 0.035, 0.015 + 0.14 * f], np.float32)
        p0 = base
        p1 = base + d * (ln * 0.56) + np.array([0.0, 0.0, 0.014], np.float32)
        p2 = base + d * ln + np.array([0.0, 0.0, -0.022], np.float32)
        nrm = np.array([0.0, 0.0, 0.72], np.float32) + d * 0.55
        nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
        verts = np.array([p0 - side * w, p0 + side * w, p1 + side * (w * 0.55), p2], np.float32)
        nrms = np.tile(nrm, (4, 1))
        uvs = np.array([[0, 0], [1, 0], [1, 0.6], [0.5, 1.0]], np.float32)
        tris = np.array([0, 1, 2, 0, 2, 3], np.uint32) + vc
        grad = np.array([0.62, 0.62, 0.94, 1.18], np.float32)
        tuft_p.append(verts); tuft_n.append(nrms); tuft_u.append(uvs); tuft_i.append(tris); tuft_grad.append(grad)
        vc += 4
    TP = np.concatenate(tuft_p, axis=0)
    TN = np.concatenate(tuft_n, axis=0)
    TU = np.concatenate(tuft_u, axis=0)
    TI = np.concatenate(tuft_i, axis=0)
    TG = np.concatenate(tuft_grad, axis=0)

    # Crisp 3D ovoid pine cone prototype (72 tris)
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

    # Sample 72,000 REAL Crown-Shyness-carved shoots (32,000 foreground + 40,000 watershed)!
    fg_idx = np.where(stids < n_fg)[0]
    bg_idx = np.where(stids == n_fg)[0]
    keep_fg = rng.choice(fg_idx, size=min(len(fg_idx), 32000), replace=False) if len(fg_idx) > 32000 else fg_idx
    keep_bg = rng.choice(bg_idx, size=min(len(bg_idx), 40000), replace=False) if len(bg_idx) > 40000 else bg_idx
    sel = np.concatenate([keep_fg, keep_bg])

    # Rich Pinus ponderosa needle palette matching Blender Cycles v17 (warm sunlit yellow-olive tips -> rich Sierra emerald!)
    col_sun = np.array([0.165, 0.215, 0.044], np.float32)    # Sunlit warm yellow-olive upper tips
    col_mid = np.array([0.078, 0.142, 0.034], np.float32)    # Rich Yosemite Ponderosa conifer emerald
    col_deep = np.array([0.034, 0.076, 0.024], np.float32)   # Deep-crown interior shade
    col_aged = np.array([0.175, 0.105, 0.035], np.float32)   # Occasional aged russet-amber inner pine needles

    n_buckets = len(mb_needles)
    for idx in sel:
        pos = spos[idx]
        d = sdir[idx]
        dl = float(np.linalg.norm(d))
        if dl < 1e-5:
            continue
        d = d / dl
        is_fg = int(stids[idx]) < n_fg
        # Tight natural scale (overlapping bough pads, zero giant detached starbursts!)
        scl = float(sscl[idx]) * (1.28 if is_fg else 1.58)

        # Bias spray slightly toward horizontal Ponderosa bough layering
        d_hor = np.array([d[0], d[1], d[2] * 0.55 + 0.35], np.float32)
        d_hor /= max(float(np.linalg.norm(d_hor)), 1e-5)
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(d_hor[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
        u_a = np.cross(d_hor, ref); u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
        v_a = np.cross(d_hor, u_a); v_a /= max(float(np.linalg.norm(v_a)), 1e-6)
        R = np.stack([u_a, v_a, d_hor], axis=1)

        wp = (TP * scl) @ R.T + pos[None, :]
        wn = TN @ R.T

        # Per-shoot botanical color by height, sun orientation & natural age variation!
        h_norm = max(0.0, min(1.0, (float(pos[2]) - 6.0) / 22.0))
        sun_exp = max(0.0, min(1.0, 0.45 + 0.45 * h_norm + 0.25 * float(d[2]) + float(rng.uniform(-0.14, 0.14))))
        if sun_exp > 0.55:
            t_c = (sun_exp - 0.55) / 0.45
            c_base = col_mid * (1.0 - t_c) + col_sun * t_c
        else:
            t_c = sun_exp / 0.55
            c_base = col_deep * (1.0 - t_c) + col_mid * t_c
        if int(svar[idx]) == 2 and rng.random() < 0.10:
            c_base = c_base * 0.55 + col_aged * 0.45

        wc = np.ones((len(TP), 4), dtype=np.float32)
        wc[:, :3] = np.clip(c_base[None, :] * TG[:, None], 0.01, 0.65)

        bucket = int(abs(int(math.floor(pos[0] * 0.12)) * 3 + int(math.floor(pos[1] * 0.12)))) % n_buckets
        mb_needles[bucket].add_chunk(sim_to_yup(wp), sim_to_yup(wn), TU, TI, wc)

        if is_fg and int(svar[idx]) == 3 and rng.random() < 0.18:
            cwp = (CP * (scl * 0.85)) @ R.T + pos[None, :]
            cwn = CN @ R.T
            mb_cones.add_chunk(sim_to_yup(cwp), sim_to_yup(cwn), CU, CT)


def build_boulders_cobbles_logs_and_flora(
    data,
    mb_rock: MeshBuilder,
    mb_log: MeshBuilder,
    mb_grass: MeshBuilder,
    mb_fern: MeshBuilder,
    mb_flowers: MeshBuilder,
    mb_duff: MeshBuilder,
) -> None:
    rng = np.random.default_rng(8822)

    # 1) Angular fractured Yosemite granite boulders (kept cleanly outside the dirt road & bridge!)
    rock_spots = [
        (-8.8, -22.5, 2.25), (-11.2, -11.8, 2.45), (11.5, -19.5, 2.05), (9.5, -8.8, 2.15),
        (-15.5, -18.5, 2.30), (14.2, 6.2, 2.25), (-16.5, 7.2, 2.15), (-22.0, 24.0, 2.65),
        (-10.0, 32.0, 2.40), (18.5, 28.0, 2.50), (-30.0, 38.0, 2.85), (26.0, 42.0, 2.75),
        # Creek-bank hero boulders framing the alpine stream & timber log bridge!
        (-3.2, -16.8, 1.35), (6.4, -14.0, 1.45), (-6.8, -13.2, 1.65), (9.2, -16.8, 1.55),
        (-13.8, -14.8, 1.80), (13.4, -12.6, 1.70),
    ]
    def make_closed_sphere(nu_s: int, nv_s: int):
        # Watertight pole-free subdivided icosphere (ZERO polar pinches, ZERO UV seam black dots!)
        subdiv = 3 if nu_s >= 16 else 2
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        verts = [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ]
        verts = [np.array(v, dtype=np.float32) / math.sqrt(v[0]**2 + v[1]**2 + v[2]**2) for v in verts]
        faces = [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ]
        for _ in range(subdiv):
            mid_cache: dict[tuple[int, int], int] = {}
            new_faces = []
            def midpoint(a_i: int, b_i: int) -> int:
                key = (a_i, b_i) if a_i < b_i else (b_i, a_i)
                if key in mid_cache:
                    return mid_cache[key]
                m = verts[a_i] + verts[b_i]
                m = m / max(float(np.linalg.norm(m)), 1e-6)
                idx_m = len(verts)
                verts.append(m.astype(np.float32))
                mid_cache[key] = idx_m
                return idx_m
            for a_i, b_i, c_i in faces:
                ab, bc, ca = midpoint(a_i, b_i), midpoint(b_i, c_i), midpoint(c_i, a_i)
                new_faces.extend([(a_i, ab, ca), (b_i, bc, ab), (c_i, ca, bc), (ab, bc, ca)])
            faces = new_faces
        pts_s = np.stack(verts, axis=0).astype(np.float32)
        # Smooth box-like continuous UV projection (no atan2 wrap seam!)
        uvs_s = np.stack([
            pts_s[:, 0] * 0.45 + pts_s[:, 2] * 0.25 + 0.5,
            pts_s[:, 1] * 0.45 + pts_s[:, 2] * 0.35 + 0.5,
        ], axis=-1).astype(np.float32)
        tris_s = np.array(faces, dtype=np.uint32).ravel()
        return pts_s, uvs_s, tris_s

    base_sp, sp_uv, sp_tris = make_closed_sphere(22, 13)

    for bi, (rx, ry, rad) in enumerate(rock_spots):
        rz = terrain_height_sim(rx, ry) - rad * 0.28
        sc = np.array([rng.uniform(1.05, 1.55), rng.uniform(0.85, 1.35), rng.uniform(0.42, 0.72)], np.float32) * rad
        co = base_sp.copy()
        for _ in range(5):
            pn = rng.normal(0.0, 1.0, 3).astype(np.float32)
            pn /= max(float(np.linalg.norm(pn)), 1e-5)
            cut = float(rng.uniform(0.58, 0.88))
            over = np.maximum(0.0, (co @ pn) - cut)
            co -= over[:, None] * pn[None, :] * 0.78
        co = co * sc[None, :]
        crag = (1.0 + 0.10 * np.sin(co[:, 0] * 3.1 + bi) * np.cos(co[:, 1] * 2.7 - bi)
                + 0.06 * np.cos(co[:, 2] * 5.2 + co[:, 0] * 2.4))
        co = co * crag[:, None] + np.array([rx, ry, rz], np.float32)
        P = sim_to_yup(co)
        N = compute_smooth_normals(P, sp_tris)
        # Warm sun-baked Yosemite granodiorite with subtle olive-lichen upper faces (ZERO cool cyan tint!)
        up_w = np.clip(N[:, 1], 0.0, 1.0)
        C = np.ones((len(P), 4), dtype=np.float32)
        C[:, 0] = 0.78 - 0.14 * (up_w ** 2)
        C[:, 1] = 0.74 - 0.05 * (up_w ** 2)
        C[:, 2] = 0.66 - 0.18 * (up_w ** 2)
        mb_rock.add_chunk(P, N, sp_uv * 3.2, sp_tris, C)

    # 1b) Closed-pole smooth submerged & shoreline Yosemite river cobbles (ZERO pole holes!)
    cob_sp, cob_uv, cob_tris = make_closed_sphere(10, 5)

    for _ in range(380):
        cx = float(rng.uniform(-38.0, 38.0))
        cy = creek_center_y(cx) + float(rng.normal(0.0, 1.45))
        cz = terrain_height_sim(cx, cy) - 0.03
        r_cob = float(rng.uniform(0.14, 0.44))
        sc = np.array([rng.uniform(0.9, 1.4), rng.uniform(0.8, 1.25), rng.uniform(0.35, 0.58)], np.float32) * r_cob
        co = cob_sp * sc[None, :] + np.array([cx, cy, cz], np.float32)
        P = sim_to_yup(co)
        N = compute_smooth_normals(P, cob_tris)
        wet = 0.44 if cz < creek_water_height_sim(cx) + 0.06 else 0.70
        tint = float(rng.uniform(0.84, 1.15))
        C = np.tile(np.array([wet * tint * 1.04, wet * tint * 0.96, wet * tint * 0.86, 1.0], np.float32), (len(P), 1))
        mb_rock.add_chunk(P, N, cob_uv * 1.5, cob_tris, C)

    # 2) Emergent mossy fallen nurse logs from 180-yr self-thinning (kept cleanly off trail & creek!)
    log_specs = [(-10.5, -19.5, 5.6, 0.32, 0.52), (10.8, -19.8, 5.0, 0.28, -0.68)]
    if "nurse_logs" in data and len(data["nurse_logs"]) > 0:
        for lg in data["nurse_logs"]:
            lx, ly = float(lg[0]), float(lg[1])
            if ly < 95.0 and abs(lx - trail_center_x(ly)) > 4.2 and abs(ly - creek_center_y(lx)) > 3.5:
                log_specs.append((lx, ly, float(lg[2]), float(lg[3]), float(lg[4])))

    for lx, ly, llen, lrad, lyaw in log_specs:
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
        N = compute_smooth_normals(P, I)
        # Mossy emerald velvet tint along upper faces of fallen nurse logs!
        up = np.clip(N[:, 1], 0.0, 1.0) ** 1.6
        C = np.ones((len(P), 4), dtype=np.float32)
        C[:, 0] = 0.85 * (1.0 - 0.55 * up)
        C[:, 1] = 0.80 * (1.0 - 0.15 * up) + 0.24 * up
        C[:, 2] = 0.72 * (1.0 - 0.65 * up)
        mb_log.add_chunk(P, N, UV.reshape(-1, 2), I, C)

    # 3) Dense Patchy Yosemite Meadow Bunchgrass (16,000 graceful arched clumps — UNMISTAKABLE golden-yellow patches + lush emerald creek/shade patches!)
    grass_patches = [
        (-12.5, -24.0), (1.5, -34.0), (12.5, -24.0), (22.0, -18.0), (-18.0, -16.0),
        (-5.5, -26.0), (8.2, -26.5), (-7.0, -18.0), (8.5, -18.0), (-4.0, -11.5),
        (7.5, -11.0), (-14.0, 2.0), (-6.0, 10.0), (8.0, 12.0), (-18.0, 18.0),
        (16.0, 22.0), (0.0, 26.0), (-12.0, 32.0), (12.0, 35.0),
        (-3.5, -32.0), (4.5, -32.0), (-9.0, -30.0), (9.5, -30.0), (-6.5, -36.0), (6.5, -36.0),
        (-14.0, -34.0), (14.0, -34.0), (-2.0, -24.0), (3.8, -24.0),
    ]
    gp, gi, g_t = [], [], []
    vc_g = 0
    for k in range(13):
        a = k * (2 * math.pi / 13.0) + rng.uniform(-0.24, 0.24)
        da, pa = np.array([math.cos(a), math.sin(a), 0.0], np.float32), np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
        h_b = rng.uniform(0.16, 0.42)
        arch = rng.uniform(0.16, 0.36)
        r0 = rng.uniform(0.01, 0.16)
        b0 = da * r0
        mid = b0 + da * (arch * 0.48) + np.array([0.0, 0.0, h_b * 0.68], np.float32)
        tip = b0 + da * arch + np.array([0.0, 0.0, h_b * 0.48], np.float32)
        w0 = float(rng.uniform(0.008, 0.013))
        gp.extend([b0 - pa * w0, b0 + pa * w0, mid + pa * (w0 * 0.55), mid - pa * (w0 * 0.55), tip])
        gi.extend([vc_g, vc_g + 1, vc_g + 2, vc_g, vc_g + 2, vc_g + 3, vc_g + 3, vc_g + 2, vc_g + 4])
        g_t.extend([0.0, 0.0, 0.62, 0.62, 1.0])
        vc_g += 5
    GP = np.array(gp, np.float32)
    GI = np.array(gi, np.uint32)
    GT = np.array(g_t, np.float32)[:, None]
    GU = np.zeros((len(GP), 2), np.float32)
    GN = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(GP), 1))

    # Distinct botanical palettes: Sun-bleached Yosemite golden-wheat dry grass vs moist emerald meadow grass
    g_gold_root = np.array([0.22, 0.155, 0.042], np.float32)
    g_gold_tip  = np.array([0.62, 0.46, 0.130], np.float32)
    g_grn_root  = np.array([0.048, 0.105, 0.022], np.float32)
    g_grn_tip   = np.array([0.175, 0.245, 0.048], np.float32)

    grass_placed = 0
    for _ in range(28000):
        if grass_placed >= 16000:
            break
        pcx, pcy = grass_patches[int(rng.integers(0, len(grass_patches)))]
        x, y = pcx + rng.normal(0, 4.6), pcy + rng.normal(0, 4.0)
        dt_r = abs(x - trail_center_x(y))
        # Leave twin tire tracks clear, while allowing wispy sparse grass tufts right along trail shoulders & center crown!
        if dt_r < 1.72 and -38.0 <= y <= 65.0:
            if not (dt_r < 0.34 and rng.random() < 0.18):
                continue
        if abs(y - creek_center_y(x)) < 2.25:
            continue
        z = terrain_height_sim(x, y) - 0.02
        scl = float(rng.uniform(0.58, 1.38)) * (0.48 if dt_r < 0.45 else 1.0)
        yaw = float(rng.uniform(0, 6.283))
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        wp = (GP * scl) @ R.T + np.array([x, y, z], np.float32)
        # Shared spatial yellow-vs-green meadow patch field -> unmistakable sun-warmed golden-yellow grass patches!
        yp = yellow_grass_patch(x, y)
        # Sharpen per-clump dry-vs-green patch separation slightly with local variation
        yp_clump = max(0.0, min(1.0, yp + float(rng.uniform(-0.18, 0.18))))
        c_root = g_grn_root * (1.0 - yp_clump) + g_gold_root * yp_clump
        c_tip  = g_grn_tip  * (1.0 - yp_clump) + g_gold_tip  * yp_clump
        wc = np.ones((len(GP), 4), dtype=np.float32)
        jit_c = float(rng.uniform(0.86, 1.16))
        wc[:, :3] = np.clip((c_root[None, :] * (1.0 - GT) + c_tip[None, :] * GT) * jit_c, 0.015, 0.85)
        mb_grass.add_chunk(sim_to_yup(wp), sim_to_yup(GN), GU, GI, wc)
        grass_placed += 1

    # 3b) 8,000 Real 3D Fallen Russet Ponderosa Pine-Needle & Bark-Flake Duff Clusters (matching Cycles v17 forest floor!)
    dp_p, dp_i, dp_c = [], [], []
    vc_d = 0
    for ni in range(18):
        az = rng.uniform(0, 6.283)
        ox, oy = rng.uniform(-0.48, 0.48), rng.uniform(-0.48, 0.48)
        ln = rng.uniform(0.16, 0.30)
        w_n = rng.uniform(0.008, 0.014)
        dx, dy = math.cos(az), math.sin(az)
        px, py = -dy * w_n, dx * w_n
        z0 = rng.uniform(0.004, 0.020)
        z1 = rng.uniform(0.008, 0.036)
        dp_p.extend([[ox - px, oy - py, z0], [ox + px, oy + py, z0], [ox + dx * ln, oy + dy * ln, z1]])
        dp_i.extend([vc_d, vc_d + 1, vc_d + 2])
        shade = rng.uniform(0.75, 1.25)
        # Warm russet-cinnamon dried fallen ponderosa pine needles & bark chips
        col_n = [0.22 * shade, 0.095 * shade, 0.032 * shade, 1.0]
        dp_c.extend([col_n, col_n, [col_n[0] * 1.15, col_n[1] * 1.12, col_n[2] * 1.05, 1.0]])
        vc_d += 3
    DP = np.array(dp_p, np.float32)
    DI = np.array(dp_i, np.uint32)
    DC = np.array(dp_c, np.float32)
    DN = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(DP), 1))
    DU = np.zeros((len(DP), 2), np.float32)

    for _ in range(8000):
        # Concentrate inside cathedral forest floor & feather naturally across dirt trail shoulders!
        if rng.random() < 0.72:
            x = float(rng.uniform(-34.0, 34.0))
            y = float(rng.uniform(-16.0, 48.0))
        else:
            y = float(rng.uniform(-38.0, 32.0))
            side_s = float(rng.choice([-1.0, 1.0]))
            x = trail_center_x(y) + side_s * float(rng.uniform(0.95, 2.85))
        if abs(y - creek_center_y(x)) < 2.5:
            continue
        z = terrain_height_sim(x, y) + 0.002
        scl = float(rng.uniform(0.85, 1.85))
        yaw = float(rng.uniform(0, 6.283))
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        wp = (DP * scl) @ R.T + np.array([x, y, z], np.float32)
        mb_duff.add_chunk(sim_to_yup(wp), sim_to_yup(DN), DU, DI, DC)

    # 3c) 1,800 Real 3D Trail-Edge Granite Stones & Gravel Pebbles (breaks up flat dirt road into photographic Sierra backcountry trail!)
    peb_sp, peb_uv, peb_tris = make_closed_sphere(8, 4)
    for _ in range(1800):
        y = float(rng.uniform(-40.0, 38.0))
        tx = trail_center_x(y)
        if rng.random() < 0.75:
            side_s = float(rng.choice([-1.0, 1.0]))
            x = tx + side_s * float(rng.uniform(0.95, 2.35)) + float(rng.normal(0.0, 0.25))
        else:
            x = tx + float(rng.uniform(-1.1, 1.1))
        if abs(y - creek_center_y(x)) < 2.8:
            continue
        cz = terrain_height_sim(x, y) - 0.005
        r_p = float(rng.uniform(0.025, 0.095))
        sc = np.array([rng.uniform(0.8, 1.5), rng.uniform(0.7, 1.3), rng.uniform(0.32, 0.58)], np.float32) * r_p
        co = peb_sp * sc[None, :] + np.array([x, y, cz], np.float32)
        P_p = sim_to_yup(co)
        N_p = compute_smooth_normals(P_p, peb_tris)
        tint = float(rng.uniform(0.45, 0.85))
        C_p = np.tile(np.array([tint * 1.04, tint * 0.96, tint * 0.86, 1.0], np.float32), (len(P_p), 1))
        mb_rock.add_chunk(P_p, N_p, peb_uv * 1.5, peb_tris, C_p)

    # 4) Feathered multi-pinnae Yosemite Bracken Ferns (1,300 rosettes along creek banks, tree bases & shaded glades!)
    fp, fn, fi, fc = [], [], [], []
    vc_f = 0
    for k in range(7):
        a = k * (2 * math.pi / 7.0) + rng.uniform(-0.22, 0.22)
        da = np.array([math.cos(a), math.sin(a), 0.0], np.float32)
        pa = np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
        fl = float(rng.uniform(0.28, 0.46))
        fh = float(rng.uniform(0.16, 0.30))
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
            shade_f = 0.58 + 0.48 * t0
            for sgn in (-1.0, 1.0):
                tip = stem + pa * (sgn * pin_len) + da * (pin_len * 0.35) + np.array([0.0, 0.0, -0.015 * t0], np.float32)
                b_l = stem - da * (pin_w * 0.45)
                b_r = stem_fwd + da * (pin_w * 0.45)
                nrm = np.array([0.0, 0.0, 1.0], np.float32) + da * 0.18 + pa * (sgn * 0.16)
                nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
                fp.extend([b_l, b_r, tip])
                fn.extend([nrm, nrm, nrm])
                fi.extend([vc_f, vc_f + 1, vc_f + 2])
                fc.extend([
                    [0.045 * shade_f, 0.105 * shade_f, 0.022 * shade_f, 1.0],
                    [0.045 * shade_f, 0.105 * shade_f, 0.022 * shade_f, 1.0],
                    [0.088 * shade_f, 0.165 * shade_f, 0.032 * shade_f, 1.0],
                ])
                vc_f += 3
        t_end = 0.94
        z_e = fh * (1.45 * t_end - 0.65 * t_end * t_end)
        p_base = da * (fl * 0.88) + np.array([0.0, 0.0, z_e + 0.01], np.float32)
        p_tip = da * (fl * 1.04) + np.array([0.0, 0.0, z_e - 0.03], np.float32)
        nrm = np.array([0.0, 0.0, 1.0], np.float32)
        fp.extend([p_base - pa * 0.018, p_base + pa * 0.018, p_tip])
        fn.extend([nrm, nrm, nrm])
        fi.extend([vc_f, vc_f + 1, vc_f + 2])
        fc.extend([[0.06, 0.14, 0.026, 1.0], [0.06, 0.14, 0.026, 1.0], [0.10, 0.19, 0.038, 1.0]])
        vc_f += 3
    FP, FN, FI, FC = np.array(fp, np.float32), np.array(fn, np.float32), np.array(fi, np.uint32), np.array(fc, np.float32)
    FU = np.zeros((len(FP), 2), np.float32)

    fern_placed = 0
    for _ in range(5200):
        if fern_placed >= 2400:
            break
        if rng.random() < 0.38:
            # Lush creek-bank ferns!
            x = float(rng.uniform(-24.0, 24.0))
            y = creek_center_y(x) + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.5, 4.6))
        else:
            pcx, pcy = grass_patches[int(rng.integers(0, len(grass_patches)))]
            x, y = pcx + rng.normal(0, 4.0), pcy + rng.normal(0, 4.0)
        if abs(x - trail_center_x(y)) < 2.8 and -36.0 <= y <= 65.0:
            continue
        if abs(y - creek_center_y(x)) < 2.35:
            continue
        if y < -21.0 and -7.5 < x < 8.5:
            continue
        z = terrain_height_sim(x, y) - 0.01
        scl = float(rng.uniform(0.65, 1.22))
        yaw = float(rng.uniform(0, 6.283))
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        wp = (FP * scl) @ R.T + np.array([x, y, z], np.float32)
        mb_fern.add_chunk(sim_to_yup(wp), sim_to_yup(FN @ R.T), FU, FI, FC)
        fern_placed += 1

    # 5) Yosemite Meadow Wildflowers (680 clusters of violet-indigo Mountain Lupine spikes + warm California Golden Poppies!)
    # Prototype A: Lupine tall flower spike (stem + 5 tiers of vibrant violet-blue blossom petals!)
    lp_p, lp_i, lp_c = [], [], []
    vc_l = 0
    for si in range(3):
        ox, oy = float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08))
        h_st = float(rng.uniform(0.32, 0.56))
        # Slender green stem
        lp_p.extend([[ox - 0.012, oy, 0.0], [ox + 0.012, oy, 0.0], [ox, oy, h_st]])
        lp_i.extend([vc_l, vc_l + 1, vc_l + 2])
        lp_c.extend([[0.05, 0.13, 0.03, 1.0], [0.05, 0.13, 0.03, 1.0], [0.07, 0.16, 0.04, 1.0]])
        vc_l += 3
        # 5 whorled violet-indigo lupine flower florets along upper half of spike!
        for ti in range(5):
            zf = 0.44 + 0.11 * ti
            z_fl = h_st * zf
            rad_fl = 0.048 * (1.0 - 0.45 * (ti / 4.0))
            for a_fl in (0.0, 2.094, 4.188):
                ca, sa = math.cos(a_fl + ti * 0.6), math.sin(a_fl + ti * 0.6)
                lp_p.extend([
                    [ox, oy, z_fl - 0.015],
                    [ox + ca * rad_fl, oy + sa * rad_fl, z_fl + 0.010],
                    [ox + ca * rad_fl * 0.4 - sa * 0.022, oy + sa * rad_fl * 0.4 + ca * 0.022, z_fl + 0.038],
                ])
                lp_i.extend([vc_l, vc_l + 1, vc_l + 2])
                lp_c.extend([[0.09, 0.09, 0.24, 1.0], [0.14, 0.14, 0.36, 1.0], [0.22, 0.21, 0.44, 1.0]])
                vc_l += 3
    LP, LI, LC = np.array(lp_p, np.float32), np.array(lp_i, np.uint32), np.array(lp_c, np.float32)
    LN = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(LP), 1))
    LU = np.zeros((len(LP), 2), np.float32)

    # Prototype B: California Golden Poppy cluster (4 cupped blazing gold-orange blooms!)
    pp_p, pp_i, pp_c = [], [], []
    vc_p = 0
    for si in range(4):
        ox, oy = float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14))
        h_st = float(rng.uniform(0.18, 0.34))
        pp_p.extend([[ox - 0.01, oy, 0.0], [ox + 0.01, oy, 0.0], [ox, oy, h_st]])
        pp_i.extend([vc_p, vc_p + 1, vc_p + 2])
        pp_c.extend([[0.05, 0.14, 0.03, 1.0], [0.05, 0.14, 0.03, 1.0], [0.07, 0.16, 0.04, 1.0]])
        vc_p += 3
        for a_fl in (0.0, 1.57, 3.14, 4.71):
            ca, sa = math.cos(a_fl), math.sin(a_fl)
            pp_p.extend([
                [ox, oy, h_st],
                [ox + ca * 0.045 - sa * 0.026, oy + sa * 0.045 + ca * 0.026, h_st + 0.036],
                [ox + ca * 0.045 + sa * 0.026, oy + sa * 0.045 - ca * 0.026, h_st + 0.036],
            ])
            pp_i.extend([vc_p, vc_p + 1, vc_p + 2])
            pp_c.extend([[0.46, 0.22, 0.025, 1.0], [0.64, 0.36, 0.04, 1.0], [0.72, 0.46, 0.06, 1.0]])
            vc_p += 3
    PP, PI, PC = np.array(pp_p, np.float32), np.array(pp_i, np.uint32), np.array(pp_c, np.float32)
    PN = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(PP), 1))
    PU = np.zeros((len(PP), 2), np.float32)

    # Organic creek-bank & boulder-side wildflower clusters (restrained natural photography, zero neon confetti!)
    flower_spots = [
        (-8.2, -18.5), (9.2, -18.0), (-4.2, -18.2), (6.5, -17.5),
        (-6.2, -11.8), (7.0, -11.2), (-11.0, -22.5), (11.5, -21.0),
    ]
    fl_placed = 0
    for _ in range(900):
        if fl_placed >= 240:
            break
        fcx, fcy = flower_spots[int(rng.integers(0, len(flower_spots)))]
        x, y = fcx + rng.normal(0, 2.2), fcy + rng.normal(0, 1.8)
        if abs(x - trail_center_x(y)) < 3.2 and -38.0 <= y <= 40.0:
            continue
        if abs(y - creek_center_y(x)) < 2.5:
            continue
        z = terrain_height_sim(x, y) - 0.01
        scl = float(rng.uniform(0.65, 1.08))
        yaw = float(rng.uniform(0, 6.283))
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        if rng.random() < 0.62:
            wp = (LP * scl) @ R.T + np.array([x, y, z], np.float32)
            mb_flowers.add_chunk(sim_to_yup(wp), sim_to_yup(LN), LU, LI, LC)
        else:
            wp = (PP * scl) @ R.T + np.array([x, y, z], np.float32)
            mb_flowers.add_chunk(sim_to_yup(wp), sim_to_yup(PN), PU, PI, PC)
        fl_placed += 1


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

    gltf_images, gltf_textures = [], []
    for img_b in images_png:
        bv_idx = append_bytes(img_b)
        gltf_images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        gltf_textures.append({"source": len(gltf_images) - 1, "sampler": 0})

    gltf_meshes, gltf_nodes = [], []
    total_tris = 0

    for mb in builders:
        res = mb.finalize()
        if res is None:
            continue
        P, N, U, C, I = res
        total_tris += len(I) // 3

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
                "attributes": {
                    "POSITION": acc_p,
                    "NORMAL": acc_n,
                    "TEXCOORD_0": acc_u,
                    "COLOR_0": acc_c,
                },
                "indices": acc_i,
                "material": mb.mat_idx,
            }],
        })
        gltf_nodes.append({"name": mb.name, "mesh": m_idx})

    gltf = {
        "asset": {"version": "2.0", "generator": "Simulature v17 MEGACOOK v3 -> CybrVybe Engine Exporter"},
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

    print(f"[Simulature v3 MEGACOOK -> CybrVybe GLB] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(gltf_meshes)} meshes, {total_tris:,} tris)")


def main() -> None:
    t0 = time.perf_counter()
    data = np.load(STAND_NPZ)
    print(f"[Simulature v3 MEGACOOK] Loaded {int(data['n_total_trees'][0])} emergent trees + ground_light + Crown Shyness from {STAND_NPZ.name}")

    bark_hgt = np.asarray(Image.open(BARK_DIR / "bark_macro_disp16.png"), dtype=np.float32) / 65535.0
    bark_alb, bark_nrm, bark_mr = make_bark_textures()
    fl_alb, fl_nrm = make_forest_floor_textures()
    gran_alb, gran_nrm = make_granite_textures()
    dead_alb = make_deadwood_texture()
    images_png = [bark_alb, bark_nrm, bark_mr, fl_alb, fl_nrm, gran_alb, gran_nrm, dead_alb]

    # Materials (indices 0..10) — neutral baseColorFactor=[1,1,1,1] where COLOR_0 drives full biome/botanical palette!
    materials = [
        {  # 0: PonderosaJigsawBark (real v17 3,800-flake jigsaw bark PBR!)
            "name": "PonderosaJigsawBark",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.30},
        },
        {  # 1: PonderosaLimbBark
            "name": "PonderosaLimbBark",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "baseColorFactor": [0.74, 0.68, 0.62, 1.0],
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.15},
        },
        {  # 2: SierraDeadwood (furrowed silver-brown snags, fallen nurse logs & timber bridge deck!)
            "name": "SierraDeadwood",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 7},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.35},
        },
        {  # 3: PonderosaNeedles (COLOR_0 drives sunlit olive -> deep emerald -> aged russet gradients!)
            "name": "PonderosaNeedles",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.56},
            "doubleSided": True,
        },
        {  # 4: PonderosaPineCones
            "name": "PonderosaPineCones",
            "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.078, 0.032, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.78},
        },
        {  # 5: YosemiteForestFloor (2048^2 needle-litter PBR x biome COLOR_0: trail/duff/creek-bank/meadow!)
            "name": "YosemiteForestFloor",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.0, "roughnessFactor": 0.90},
            "normalTexture": {"index": 4, "scale": 1.25},
        },
        {  # 6: SierraGranite (1024^2 salt-and-pepper Yosemite granodiorite x COLOR_0 alpenglow/snow/moss!)
            "name": "SierraGranite",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.84},
            "normalTexture": {"index": 6, "scale": 1.35},
        },
        {  # 7: SierraMeadowGrass (COLOR_0 drives emerald roots -> sunlit golden-straw tips!)
            "name": "SierraMeadowGrass",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.58},
            "doubleSided": True,
        },
        {  # 8: YosemiteBrackenFern (COLOR_0 drives shaded emerald -> backlit frond tips!)
            "name": "YosemiteBrackenFern",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.54},
            "doubleSided": True,
        },
        {  # 9: YosemiteAlpineCreek (bound in engine to native WaterRipples ray-traced water shader!)
            "name": "YosemiteAlpineCreek",
            "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.95, 0.96, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.02},
        },
        {  # 10: SierraWildflowers (COLOR_0 drives violet-indigo Mountain Lupine & blazing California Golden Poppies!)
            "name": "SierraWildflowers",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.52},
            "doubleSided": True,
        },
        {  # 11: FallenPineDuff (3D fallen russet Ponderosa pine-needle mats & bark flakes!)
            "name": "FallenPineDuff",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88},
            "doubleSided": True,
        },
    ]

    mb_floor = MeshBuilder("SierraValleyFloor", 5)
    mb_water = MeshBuilder("YosemiteAlpineCreek", 9)
    mb_peaks = MeshBuilder("SierraGranitePeaks", 6)
    mb_bridge_deck = MeshBuilder("YosemiteTimberBridgeDeck", 2)
    mb_bridge_logs = MeshBuilder("YosemiteTimberBridgeLogs", 0)
    mb_trunk = MeshBuilder("PonderosaTrunks", 0)
    mb_limb = MeshBuilder("PonderosaLimbs", 1)
    mb_dead = MeshBuilder("SierraSnagsAndStubs", 2)
    mb_cones = MeshBuilder("PonderosaCones", 4)
    mb_rock = MeshBuilder("SierraBoulders", 6)
    mb_log = MeshBuilder("FallenNurseLogs", 2)
    mb_grass = MeshBuilder("SierraMeadowGrass", 7)
    mb_fern = MeshBuilder("YosemiteBrackenFerns", 8)
    mb_flowers = MeshBuilder("SierraWildflowers", 10)
    mb_duff = MeshBuilder("FallenPineDuff", 11)
    mb_needles = [MeshBuilder(f"PonderosaCanopy_{i}", 3) for i in range(8)]

    build_terrain_creek_bridge_and_monoliths(data, mb_floor, mb_water, mb_peaks, mb_bridge_deck, mb_bridge_logs)
    sweep_branch_tubes(data, bark_hgt, mb_trunk, mb_limb, mb_dead)
    build_pine_needle_canopies_and_cones(data, mb_needles, mb_cones)
    build_boulders_cobbles_logs_and_flora(data, mb_rock, mb_log, mb_grass, mb_fern, mb_flowers, mb_duff)

    builders = [
        mb_floor, mb_water, mb_peaks, mb_bridge_deck, mb_bridge_logs,
        mb_trunk, mb_limb, mb_dead, mb_cones, mb_rock, mb_log,
        mb_grass, mb_fern, mb_flowers, mb_duff,
    ] + mb_needles
    write_glb(builders, materials, images_png, OUT_GLB)
    print(f"[Simulature v3 MEGACOOK] Total time: {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
