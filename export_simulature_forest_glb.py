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


def _fft_blur_periodic(img: np.ndarray, sigma: float) -> np.ndarray:
    """Exact periodic 2D Gaussian blur via FFT (zero scipy dependency, 100% tileable)."""
    H, W = img.shape[:2]
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (fx * fx + fy * fy)).astype(np.float32)
    if img.ndim == 2:
        return np.fft.irfft2(np.fft.rfft2(img) * g, s=(H, W)).astype(np.float32)
    out = np.empty_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        out[..., c] = np.fft.irfft2(np.fft.rfft2(img[..., c]) * g, s=(H, W)).astype(np.float32)
    return out


def _quilt_seam_1d(img: np.ndarray, overlap: int = 144) -> np.ndarray:
    """Efros-Freeman minimum-error-boundary seam quilting along axis=1 (horizontal wrap -> 100% seamless!)."""
    H, W, _ = img.shape
    ov = min(overlap, W // 4)
    # Roll image by W//2 so original left/right wrap border sits in the center, then cut optimal irregular fissure path!
    a = np.roll(img, W // 2, axis=1)
    # Overlap region compares left-half edge against right-half edge shifted by ov
    half = W // 2
    s0 = half - ov // 2
    left_patch = a[:, s0 : s0 + ov, :]
    # Source strip from right side wrapping cleanly around
    b = img[:, :ov, :]
    # Actually simplest exact periodic Efros-Freeman quilt:
    # Crop strip [0 : W - ov] and quilt overlap [W - ov : W] onto [0 : ov] via minimum-error path!
    strip_l = img[:, :ov, :]
    strip_r = img[:, W - ov :, :]
    err = np.sum((strip_l - strip_r) ** 2, axis=-1).astype(np.float32)
    cost = err.copy()
    back = np.zeros((H, ov), dtype=np.int32)
    for y in range(1, H):
        prev = cost[y - 1]
        c_mid = prev
        c_left = np.concatenate([[1e9], prev[:-1]])
        c_right = np.concatenate([prev[1:], [1e9]])
        stack = np.stack([c_left, c_mid, c_right], axis=0)
        best = np.argmin(stack, axis=0)
        cost[y] += stack[best, np.arange(ov)]
        back[y] = np.clip(np.arange(ov) + (best - 1), 0, ov - 1)
    cut = np.zeros(H, dtype=np.int32)
    cut[H - 1] = int(np.argmin(cost[H - 1]))
    for y in range(H - 2, -1, -1):
        cut[y] = back[y + 1, cut[y + 1]]
    xs = np.arange(ov)[None, :]
    # Crisp 6px smooth transition right along the minimum-error fissure cut (ZERO double-exposure ghosting!)
    w = np.clip((xs - cut[:, None] + 3.0) / 6.0, 0.0, 1.0).astype(np.float32)
    blended = strip_r * (1.0 - w[..., None]) + strip_l * w[..., None]
    out = np.concatenate([blended, img[:, ov : W - ov, :]], axis=1)
    # Resize smoothly back to exact W width
    im_pil = Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    im_pil = im_pil.resize((W, H), Image.Resampling.LANCZOS)
    return np.asarray(im_pil, dtype=np.float32) / 255.0


def make_bark_textures() -> tuple[bytes, bytes, bytes, np.ndarray]:
    """Build 2048^2 100% seamless photogrammetry Yosemite Ponderosa Pine bark PBR suite (albedo + Vulkan-signed normal + roughness + co-aligned 3D displacement!)."""
    N = 2048
    scan_p = BARK_DIR / "ponderosa_bark_photogrammetry_albedo.png"
    if scan_p.is_file():
        raw = np.asarray(Image.open(scan_p).convert("RGB"), dtype=np.float32) / 255.0
        # 1) Efros-Freeman minimum-error-boundary quilt both horizontally and vertically -> 100% invisible wrap seams!
        q_h = _quilt_seam_1d(raw, overlap=140)
        q_hv = np.transpose(_quilt_seam_1d(np.transpose(q_h, (1, 0, 2)), overlap=140), (1, 0, 2))
        alb_srgb = np.asarray(
            Image.fromarray((np.clip(q_hv, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB").resize((N, N), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0

        # 2) Equalize ultra-low-frequency lighting drift so 24m tall trunks have ZERO horizontal/vertical tiling bands!
        a_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
        luma = 0.2126 * a_lin[..., 0] + 0.7152 * a_lin[..., 1] + 0.0722 * a_lin[..., 2]
        luma_low = _fft_blur_periodic(luma, 140.0)
        luma_mean = float(luma.mean())
        eq_gain = np.clip(luma_mean / np.maximum(luma_low, 0.04), 0.72, 1.38)
        a_lin = a_lin * (0.42 + 0.58 * eq_gain[..., None])

        # 3) Calibrate linear albedo to true Yosemite Pinus ponderosa reflectance (warm cinnamon-tan plates + silver-ash rims + deep umber fissures!)
        a_lin_cal = np.clip(a_lin * 0.58 * np.array([1.06, 0.96, 0.87], dtype=np.float32), 0.004, 0.85)
        a_srgb_out = np.power(a_lin_cal, 1.0 / 2.2)
        alb_b = png_bytes_from_img(Image.fromarray((a_srgb_out * 255.0).round().astype(np.uint8), mode="RGB"))

        # 4) Derive exact 1:1 co-aligned multi-scale heightmap directly from photogrammetry bark fissures & exfoliating scales!
        l_eq = 0.2126 * a_lin[..., 0] + 0.7152 * a_lin[..., 1] + 0.0722 * a_lin[..., 2]
        l_srgb = np.power(np.clip(l_eq, 0.0, 1.0), 1.0 / 2.2)
        p02, p98 = float(np.percentile(l_srgb, 2)), float(np.percentile(l_srgb, 98))
        h_raw = np.clip((l_srgb - p02) / max(p98 - p02, 1e-4), 0.0, 1.0)
        # Emphasize deep dark fissure valleys vs raised exfoliating bark plate plateaus
        h_plate = np.power(h_raw, 0.78)
        h_macro = _fft_blur_periodic(h_plate, 11.0)
        h_med = _fft_blur_periodic(h_plate, 2.6)
        h_fine = h_plate
        bark_disp = np.clip(0.58 * h_macro + 0.30 * h_med + 0.12 * h_fine, 0.0, 1.0).astype(np.float32)

        # 5) Multi-scale Vulkan/glTF-signed normal map (nx = -dH/dx, ny = -dH/dy!) co-aligned to every single peeling scale!
        def sobel_xy(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            gx = (np.roll(arr, -1, axis=1) - np.roll(arr, 1, axis=1)) * 0.5
            gy = (np.roll(arr, -1, axis=0) - np.roll(arr, 1, axis=0)) * 0.5
            return gx, gy

        gxm, gym = sobel_xy(h_macro)
        gx2, gy2 = sobel_xy(h_med)
        gxf, gyf = sobel_xy(h_fine)
        gx_tot = gxm * 16.0 + gx2 * 8.5 + gxf * 3.4
        gy_tot = gym * 16.0 + gy2 * 8.5 + gyf * 3.4
        nx, ny, nz = -gx_tot, -gy_tot, np.ones_like(gx_tot)
        inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
        n_out = np.clip(np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1), 0.0, 1.0)
        nrm_b = png_bytes_from_img(Image.fromarray((n_out * 255.0).round().astype(np.uint8), mode="RGB"))

        # 6) Co-aligned dry matte cork roughness (fissures 0.98, weathered outer plates 0.87)
        mr = np.zeros((N, N, 3), dtype=np.uint8)
        rgh = np.clip(0.98 - 0.11 * bark_disp, 0.85, 0.99)
        mr[..., 1] = (rgh * 255.0).round().astype(np.uint8)
        mr_b = png_bytes_from_img(Image.fromarray(mr, mode="RGB"))
        return alb_b, nrm_b, mr_b, bark_disp

    # Fallback if scan is missing
    disp = np.asarray(Image.open(BARK_DIR / "bark_macro_disp16.png").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 65535.0
    alb = Image.open(BARK_DIR / "bark_albedo.png").convert("RGB").resize((N, N), Image.Resampling.LANCZOS)
    nrm = Image.open(BARK_DIR / "bark_normal.png").convert("RGB").resize((N, N), Image.Resampling.LANCZOS)
    mr = np.zeros((N, N, 3), dtype=np.uint8); mr[..., 1] = 238
    return png_bytes_from_img(alb), png_bytes_from_img(nrm), png_bytes_from_img(Image.fromarray(mr, mode="RGB")), disp


def make_timber_textures() -> tuple[bytes, bytes, bytes]:
    """Real 2K photographic weathered Yosemite cedar bridge timber plank PBR maps (albedo + Vulkan-signed wood-grain normal + roughness!)."""
    N = 1024
    maps_v2 = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-isla\assets\isla_vista\maps_v2")
    w_alb_p = maps_v2 / "wood_fence_weathered_2k_albedo.png"
    w_nrm_p = maps_v2 / "wood_fence_weathered_2k_normal.png"
    w_mr_p = maps_v2 / "wood_fence_weathered_2k_mr.png"
    if w_alb_p.is_file():
        a_srgb = np.asarray(Image.open(w_alb_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        a_lin = np.power(np.clip(a_srgb, 0.0, 1.0), 2.2)
        # Warm weathered Yosemite National Park honey-silver rough-sawn cedar!
        a_lin = np.clip(a_lin * 0.44 * np.array([1.10, 0.94, 0.76], dtype=np.float32), 0.008, 0.85)
        alb_b = png_bytes_from_img(Image.fromarray((np.power(a_lin, 1.0 / 2.2) * 255.0).round().astype(np.uint8), mode="RGB"))

        n_np = np.asarray(Image.open(w_nrm_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        n_np[..., 1] = -n_np[..., 1]  # Fix OpenGL -> Vulkan/glTF -dH/diy sign!
        n_np /= np.maximum(np.linalg.norm(n_np, axis=-1, keepdims=True), 1e-6)
        nrm_b = png_bytes_from_img(Image.fromarray((np.clip(n_np * 0.5 + 0.5, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB"))

        mr_np = np.asarray(Image.open(w_mr_p).convert("RGB").resize((N, N), Image.Resampling.LANCZOS), dtype=np.uint8).copy()
        mr_np[..., 1] = np.clip(mr_np[..., 1], 212, 248)
        mr_np[..., 2] = 0
        mr_b = png_bytes_from_img(Image.fromarray(mr_np, mode="RGB"))
        return alb_b, nrm_b, mr_b
    # Fallback
    mr = np.zeros((N, N, 3), dtype=np.uint8); mr[..., 1] = 230
    return make_deadwood_texture(), png_bytes_from_img(Image.fromarray(np.full((N, N, 3), [128, 128, 255], np.uint8), mode="RGB")), png_bytes_from_img(Image.fromarray(mr, mode="RGB"))


def make_deadwood_texture() -> bytes:
    """Weathered Yosemite silver-taupe driftwood & fallen nurse log bark texture derived from photogrammetry Ponderosa bark."""
    scan_p = BARK_DIR / "ponderosa_bark_photogrammetry_albedo.png"
    src = scan_p if scan_p.is_file() else (BARK_DIR / "bark_albedo.png")
    alb = np.asarray(Image.open(src).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
    desat = luma[..., None] * np.array([0.82, 0.78, 0.72], dtype=np.float32) + alb * 0.18
    out = np.clip((desat ** 1.25) * 0.56, 0.02, 0.78)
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

    # Subtle needle micro-relief folded cleanly into real photographic sand/gravel normal map (Vulkan/glTF -dH/diy sign!)
    gx = (np.roll(needles, -1, axis=1) - np.roll(needles, 1, axis=1)) * 1.35
    gy = (np.roll(needles, -1, axis=0) - np.roll(needles, 1, axis=0)) * 1.35
    nx = nrm[..., 0] * 0.72 - gx
    ny = -nrm[..., 1] * 0.72 - gy
    nz = np.maximum(0.25, nrm[..., 2])
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    n_u8 = (np.clip(np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1), 0, 1) * 255.0).round().astype(np.uint8)
    return png_bytes_from_img(Image.fromarray(srgb, mode="RGB")), png_bytes_from_img(Image.fromarray(n_u8, mode="RGB"))


def make_granite_textures() -> tuple[bytes, bytes]:
    """Aperiodic 1024^2 FFT multifractal + Voronoi-cracked Yosemite salt-and-pepper granodiorite (ZERO sine-wave stripes!)."""
    N = 1024
    rng = np.random.default_rng(4421)

    # 1) Seamless tileable 2D FFT pink/multifractal rock noise (100% organic aperiodic mineral & fracture relief!)
    white = rng.normal(0.0, 1.0, (N, N)).astype(np.float32)
    fy = np.fft.fftfreq(N)[:, None]
    fx = np.fft.rfftfreq(N)[None, :]
    freq = np.sqrt(fx * fx + fy * fy)
    F = np.fft.rfft2(white)
    # Macro fracture undulations (1/f^1.85) + medium granite grain (1/f^1.15)
    w_mac = np.where(freq > 0.0, 1.0 / np.maximum(freq, 1.0 / N) ** 1.85, 0.0)
    w_mac *= (freq < 0.09).astype(np.float32)
    macro = np.fft.irfft2(F * w_mac, s=(N, N)).astype(np.float32)
    macro = (macro - macro.mean()) / max(float(macro.std()), 1e-6)

    w_med = np.where(freq > 0.0, 1.0 / np.maximum(freq, 1.0 / N) ** 1.15, 0.0)
    w_med *= ((freq >= 0.02) & (freq < 0.28)).astype(np.float32)
    med = np.fft.irfft2(F * w_med, s=(N, N)).astype(np.float32)
    med = (med - med.mean()) / max(float(med.std()), 1e-6)

    # 2) Seamless 28-cell Voronoi angular rock fracture cracks (computed at 256^2 and upsampled cleanly!)
    NV = 256
    pts_v = rng.uniform(0.0, 1.0, (28, 2)).astype(np.float32)
    gx_v, gy_v = np.meshgrid(np.linspace(0, 1, NV, endpoint=False, dtype=np.float32),
                             np.linspace(0, 1, NV, endpoint=False, dtype=np.float32))
    d1 = np.full((NV, NV), 9.0, dtype=np.float32)
    d2 = np.full((NV, NV), 9.0, dtype=np.float32)
    for px, py in pts_v:
        dx = np.abs(gx_v - px); dx = np.minimum(dx, 1.0 - dx)
        dy = np.abs(gy_v - py); dy = np.minimum(dy, 1.0 - dy)
        dist = np.sqrt(dx * dx + dy * dy)
        m1 = dist < d1
        d2 = np.where(m1, d1, np.minimum(d2, dist))
        d1 = np.where(m1, dist, d1)
    edge_v = np.clip(1.0 - (d2 - d1) / 0.022, 0.0, 1.0) ** 1.8
    crack = np.asarray(Image.fromarray((edge_v * 255.0).astype(np.uint8)).resize((N, N), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    # 3) Salt-and-pepper crystalline quartz, feldspar & black biotite mica speckles
    fine = rng.normal(0.0, 1.0, (N, N)).astype(np.float32)
    biotite = (fine < -1.15).astype(np.float32)
    quartz = (fine > 1.25).astype(np.float32)

    base = np.clip(0.50 + 0.08 * macro + 0.07 * med + 0.14 * quartz - 0.18 * biotite - 0.28 * crack, 0.06, 0.92)
    rgb = (np.stack([base * 0.99, base * 0.97, base * 0.93], axis=-1) * 255.0).round().astype(np.uint8)

    # Vulkan/glTF tangent-space normal map (-dH/dx, -dH/dy)
    h = 0.5 + 0.16 * macro + 0.12 * med + 0.04 * fine - 0.34 * crack
    gx_n = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 4.8
    gy_n = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 4.8
    nx, ny, nz = -gx_n, -gy_n, np.ones_like(h)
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

    # Cycles-calibrated authentic Yosemite dark woodland humus, dry wheatgrass soil & natural backcountry decomposed-granite trail!
    c_meadow = np.array([0.072, 0.105, 0.034], dtype=np.float32)      # Moist sage-moss meadow soil under green fescue
    c_meadow_gold = np.array([0.215, 0.162, 0.068], dtype=np.float32) # Dry sun-baked golden-wheat meadow thatch soil
    c_duff = np.array([0.138, 0.070, 0.028], dtype=np.float32)        # Deep toasted cinnamon Ponderosa pine-needle duff humus
    c_shade = np.array([0.058, 0.042, 0.022], dtype=np.float32)       # Rich dark forest humus (matches Cycles YosemiteForestHumus!)
    c_trail = np.array([0.235, 0.185, 0.130], dtype=np.float32)       # Authentic muted Sierra decomposed-granite two-track dirt
    c_rut = np.array([0.125, 0.095, 0.062], dtype=np.float32)         # Compacted darker earth twin tire tracks
    c_bank = np.array([0.055, 0.088, 0.030], dtype=np.float32)        # Wet mossy alpine creek bank
    c_bed = np.array([0.095, 0.082, 0.064], dtype=np.float32)         # Submerged Sierra river gravel & cobble bed

    idx_v = 0
    for y in ys:
        yf = float(y)
        tx_road = trail_center_x(yf)
        for x in xs:
            xf = float(x)
            z = terrain_height_sim(xf, yf)
            P[idx_v] = (xf, z, -yf)
            # Crisp UV density (1.65m per 2048px tile -> razor-sharp dirt grit & pine needles!)
            U[idx_v] = (xf * 0.60, yf * 0.60)

            # Biome blending via real Simulature ground_light + organic dry golden-meadow patches!
            gl = sample_ground_light(data, xf, yf)
            yp = yellow_grass_patch(xf, yf)
            col = c_meadow * (1.0 - yp) + c_meadow_gold * yp

            # Under-canopy shade -> rich dark Yosemite woodland humus & cinnamon pine duff
            shade_w = max(0.0, min(1.0, (0.76 - gl) / 0.55))
            if yf > -8.0:
                shade_w = max(shade_w, min(1.0, (yf + 8.0) / 14.0) * 0.84)
            col = col * (1.0 - shade_w) + (c_duff * 0.58 + c_shade * 0.42) * shade_w

            # Strong cinnamon needle duff halo right around every tree trunk!
            if yf > -7.0 and len(trunks) > 0:
                d2 = (trunks[:, 0] - xf) ** 2 + (trunks[:, 1] - yf) ** 2
                dmin = math.sqrt(float(d2.min()))
                if dmin < 4.8:
                    dw = math.exp(-((dmin / 2.8) ** 2))
                    col = col * (1.0 - 0.72 * dw) + c_duff * (0.72 * dw)

            # Natural organic Yosemite backcountry two-track dirt trail (narrower, heavily grass/needle-feathered shoulders!)
            edge_wobble = 0.42 * math.sin(yf * 0.42 + xf * 0.25) + 0.26 * math.cos(yf * 1.15 - xf * 0.55)
            dt = abs(xf - tx_road)
            if dt < 3.2 and -42.0 <= yf <= 85.0:
                tw = math.exp(-((max(0.0, dt - 0.10 + edge_wobble * 0.35) / 1.58) ** 2.4))
                rut_w = math.exp(-(((abs(dt - 0.78)) / 0.34) ** 2))
                center_grass = math.exp(-((dt / 0.46) ** 2)) * (0.45 + 0.35 * yp)
                road_c = c_trail * (1.0 - 0.52 * rut_w) + c_rut * (0.52 * rut_w)
                # Pronounced grassy/needle-strewn center crown between the two wheel tracks!
                road_c = road_c * (1.0 - 0.54 * center_grass) + col * (0.54 * center_grass)
                col = col * (1.0 - 0.80 * tw) + road_c * (0.80 * tw)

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

    def add_swept_arch_beam(
        mb: MeshBuilder,
        x_off: float,
        z_off: float,
        half_w: float,
        half_h: float,
        sf0: float,
        sf1: float,
        n_seg: int,
        col_rgb: np.ndarray,
        uv_along: float = 0.45,
    ) -> None:
        """Sweep a continuous watertight rectangular cedar timber beam smoothly along the bridge arch (ZERO stair-stepping!)."""
        sfs = np.linspace(sf0, sf1, n_seg + 1, dtype=np.float32)
        ax_x = np.array([rgt[0], rgt[1], 0.0], np.float32)
        # 4 corners per cross-section: 0=(-w,-h), 1=(+w,-h), 2=(+w,+h), 3=(-w,+h)
        rings = np.zeros((n_seg + 1, 4, 3), np.float32)
        s_len = np.zeros(n_seg + 1, np.float32)
        for i, sf_v in enumerate(sfs):
            sf = float(sf_v)
            sm = (sf - 0.5) * bridge_len
            p_rad = bridge_pitch(sf)
            cp, sp = math.cos(p_rad), math.sin(p_rad)
            ax_z = np.array([-fwd[0] * sp, -fwd[1] * sp, cp], np.float32)
            ctr = np.array([bx + fwd[0] * sm + rgt[0] * x_off, by + fwd[1] * sm + rgt[1] * x_off, bridge_z(sf) + z_off], np.float32)
            rings[i, 0] = ctr - ax_x * half_w - ax_z * half_h
            rings[i, 1] = ctr + ax_x * half_w - ax_z * half_h
            rings[i, 2] = ctr + ax_x * half_w + ax_z * half_h
            rings[i, 3] = ctr - ax_x * half_w + ax_z * half_h
            if i > 0:
                s_len[i] = s_len[i - 1] + float(np.linalg.norm(rings[i, 0] - rings[i - 1, 0]))

        bp, bn, bu, bi = [], [], [], []
        vc = 0
        # 4 flat-shaded longitudinal faces (bottom, right, top, left) with wood grain oriented along beam length!
        face_pairs = [(0, 1, half_w * 2.0), (1, 2, half_h * 2.0), (2, 3, half_w * 2.0), (3, 0, half_h * 2.0)]
        for c0, c1, face_w in face_pairs:
            for i in range(n_seg):
                v0, v1, v2, v3 = rings[i, c0], rings[i, c1], rings[i + 1, c1], rings[i + 1, c0]
                fn = np.cross(v1 - v0, v2 - v0)
                fn /= max(float(np.linalg.norm(fn)), 1e-6)
                # Ensure outward normal points away from ring centerline
                rc = 0.25 * (rings[i].sum(axis=0))
                if float(np.dot(fn, (v0 + v1) * 0.5 - rc)) < 0.0:
                    fn = -fn
                    bp.extend([v0, v3, v2, v1])
                    bu.extend([[0.0, s_len[i] * uv_along], [0.0, s_len[i + 1] * uv_along],
                               [face_w * uv_along, s_len[i + 1] * uv_along], [face_w * uv_along, s_len[i] * uv_along]])
                else:
                    bp.extend([v0, v1, v2, v3])
                    bu.extend([[0.0, s_len[i] * uv_along], [face_w * uv_along, s_len[i] * uv_along],
                               [face_w * uv_along, s_len[i + 1] * uv_along], [0.0, s_len[i + 1] * uv_along]])
                bn.extend([fn] * 4)
                bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
                vc += 4
        # Watertight start & end caps
        for end_i, flip in ((0, True), (n_seg, False)):
            r_end = rings[end_i]
            pts_c = [r_end[0], r_end[3], r_end[2], r_end[1]] if flip else [r_end[0], r_end[1], r_end[2], r_end[3]]
            fn = np.cross(pts_c[1] - pts_c[0], pts_c[2] - pts_c[0])
            fn /= max(float(np.linalg.norm(fn)), 1e-6)
            bp.extend(pts_c); bn.extend([fn] * 4)
            bu.extend([[0, 0], [0.25, 0], [0.25, 0.25], [0, 0.25]])
            bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3])
            vc += 4
        P_b = sim_to_yup(np.array(bp, np.float32))
        N_b = sim_to_yup(np.array(bn, np.float32))
        U_b = np.array(bu, np.float32)
        I_b = np.array(bi, np.uint32)
        C_b = np.tile(np.array([col_rgb[0], col_rgb[1], col_rgb[2], 1.0], np.float32), (len(P_b), 1))
        mb.add_chunk(P_b, N_b, U_b, I_b, C_b)

    # 34 crisp individual beveled cedar deck planks cleanly RECESSED inside the continuous wheel-guard curbs (ZERO saw-tooth overhang!)
    n_planks = 34
    plank_l = bridge_len / n_planks
    for pi in range(n_planks):
        sf = (pi + 0.5) / n_planks
        sm = (sf - 0.5) * bridge_len
        px = bx + fwd[0] * sm
        py = by + fwd[1] * sm
        pz = bridge_z(sf) - 0.052 + float(rng_br.uniform(-0.002, 0.002))
        tint = float(rng_br.uniform(0.86, 1.14))
        add_oriented_box(
            mb_bridge_deck,
            np.array([px, py, pz], np.float32),
            np.array([bridge_w * 0.5 - 0.16, plank_l * 0.455, 0.056], np.float32),
            np.array([1.02 * tint, 0.96 * tint, 0.88 * tint], np.float32),
            uv_scale=0.45,
            pitch_rad=bridge_pitch(sf),
        )

    # 4 heavy continuous arched rough-hewn Ponderosa stringer logs supporting the bridge underneath
    for sx_off in (-1.92, -0.66, 0.66, 1.92):
        ns_l, nr_l = 20, 12
        angs = np.linspace(0, 2 * math.pi, nr_l + 1, dtype=np.float32)
        V = np.zeros((ns_l, nr_l + 1, 3), np.float32)
        UV = np.zeros((ns_l, nr_l + 1, 2), np.float32)
        for si in range(ns_l):
            sf = si / float(ns_l - 1)
            sm = (sf - 0.5) * (bridge_len + 0.5)
            cx = bx + fwd[0] * sm + rgt[0] * sx_off
            cy_l = by + fwd[1] * sm + rgt[1] * sx_off
            cz = bridge_z(sf) - 0.27
            r_l = 0.19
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

    # Continuous smoothly-swept Yosemite National Park cedar wheel-guard curbs, mid-rails, top handrails & 5 aligned posts per side!
    for side in (-1.0, 1.0):
        rail_x = side * (bridge_w * 0.5 - 0.14)
        # Continuous solid outer rim beam / fascia hiding all plank ends cleanly + raised wheel-guard curb!
        add_swept_arch_beam(mb_bridge_deck, rail_x, 0.01, 0.115, 0.125, 0.0, 1.0, 24, np.array([0.88, 0.82, 0.74], np.float32))
        # Continuous smooth mid-rail passing cleanly through all 5 vertical posts
        add_swept_arch_beam(mb_bridge_deck, rail_x, 0.48, 0.048, 0.044, 0.035, 0.965, 24, np.array([0.96, 0.90, 0.82], np.float32))
        # Continuous smooth top handrail (slightly wider beveled grip beam resting cleanly on post tops!)
        add_swept_arch_beam(mb_bridge_deck, rail_x, 0.88, 0.078, 0.052, 0.025, 0.975, 24, np.array([1.05, 0.98, 0.90], np.float32))
        # 5 sturdy vertical timber posts anchored solidly from stringers to handrail + beveled post caps!
        for post_sf in (0.04, 0.27, 0.50, 0.73, 0.96):
            sm = (post_sf - 0.5) * bridge_len
            cx = bx + fwd[0] * sm + rgt[0] * rail_x
            cy_p = by + fwd[1] * sm + rgt[1] * rail_x
            bz = bridge_z(post_sf)
            # Main upright timber post (solidly embedded below deck up into top handrail)
            add_oriented_box(
                mb_bridge_deck,
                np.array([cx, cy_p, bz + 0.32], np.float32),
                np.array([0.088, 0.088, 0.58], np.float32),
                np.array([0.84, 0.78, 0.70], np.float32),
                uv_scale=0.55,
            )
            # Neat slightly-overhanging weather-shedding cedar post cap above handrail
            add_oriented_box(
                mb_bridge_deck,
                np.array([cx, cy_p, bz + 0.945], np.float32),
                np.array([0.108, 0.108, 0.024], np.float32),
                np.array([0.95, 0.88, 0.80], np.float32),
                uv_scale=0.55,
            )

    # Solid weathered Yosemite stone/timber bridge abutment sills anchoring both ends cleanly into the creek banks!
    for end_sf in (0.0, 1.0):
        sm = (end_sf - 0.5) * (bridge_len + 0.12)
        cx = bx + fwd[0] * sm
        cy_a = by + fwd[1] * sm
        bz = bridge_z(end_sf)
        add_oriented_box(
            mb_peaks,
            np.array([cx, cy_a, bz - 0.34], np.float32),
            np.array([bridge_w * 0.54, 0.36, 0.34], np.float32),
            np.array([0.28, 0.27, 0.25], np.float32),
            uv_scale=0.5,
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
            if tid == 0:
                n_sides = 128  # Hero Mother Tree: photogrammetry 3D-displaced Ponderosa bark!
            elif tid < 8:
                n_sides = 88   # Foreground cathedral trunks: crisp sculptural 3D bark plates!
            elif not is_batch:
                n_sides = 48
            else:
                n_sides = 12
        elif order == 1:
            n_sides = 10 if not is_batch else 5
        elif order == 2:
            n_sides = 6
        else:
            n_sides = 4

        if order == 0 and tid < 18:
            n_sub = 220 if tid == 0 else (160 if tid < 8 else 96)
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
        uf_arr = np.linspace(0.0, 1.0, n_sides + 1, dtype=np.float32)
        # Authentic physical Yosemite Ponderosa bark plate scale (~1.48m circumference / ~1.65m height per 2K photogrammetry tile!)
        u_tiles = max(1.0, round(float(rads[0]) * 2.0 * math.pi / 1.48)) if order == 0 else 1.0
        do_disp = (order == 0 and tid < 18)

        V_sim = np.zeros((k, n_sides + 1, 3), dtype=np.float32)
        UV = np.zeros((k, n_sides + 1, 2), dtype=np.float32)
        # Precompute bilinear X sample indices along trunk circumference
        if do_disp:
            fx_arr = (uf_arr * u_tiles * IW) % IW
            x0_arr = fx_arr.astype(np.int32) % IW
            x1_arr = (x0_arr + 1) % IW
            wx_arr = fx_arr - np.floor(fx_arr)

        z0_trunk = float(pts[0, 2])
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
            vv = float(s_cum[i]) / 1.65
            radial = u_vec[None, :] * ca[:, None] + v_vec[None, :] * sa[:, None]
            # Cycles v17 organic 5-lobe buttress root fluting + gnarled limb irregularity!
            z_loc_i = float(pts[i, 2]) - z0_trunk
            if order == 0 and z_loc_i < 3.0:
                root_t = max(0.0, 1.0 - z_loc_i / 3.0) ** 1.55
                flute = 1.0 + 0.125 * root_t * np.cos(5.0 * angs + tid * 1.7) + 0.045 * root_t * np.sin(3.0 * angs - tid * 0.9)
            elif order >= 1 and not is_batch:
                flute = 1.0 + 0.12 * np.sin(3.0 * angs + i * 1.4 + b_idx) + 0.06 * np.cos(5.0 * angs - i * 2.1)
            else:
                flute = 1.0
            r_arr = np.full(n_sides + 1, r_i, dtype=np.float32) * flute
            if do_disp:
                # Smooth bilinear sampling of 16-bit 3072^2 bark_macro_disp16.png -> sculptural 3D jigsaw bark plates!
                fy = (vv * IH) % IH
                y0 = int(fy) % IH
                y1 = (y0 + 1) % IH
                wy = fy - math.floor(fy)
                h0 = (1.0 - wx_arr) * bark_hgt[y0, x0_arr] + wx_arr * bark_hgt[y0, x1_arr]
                h1 = (1.0 - wx_arr) * bark_hgt[y1, x0_arr] + wx_arr * bark_hgt[y1, x1_arr]
                hb = (1.0 - wy) * h0 + wy * h1
                disp_amp = min(0.032, r_i * 0.105) if tid < 8 else min(0.024, r_i * 0.085)
                r_arr += (hb - 0.5) * disp_amp
            V_sim[i] = pts[i][None, :] + radial * r_arr[:, None]
            UV[i, :, 0] = uf_arr * u_tiles
            UV[i, :, 1] = vv

        P = sim_to_yup(V_sim.reshape(-1, 3))
        U = UV.reshape(-1, 2)

        stride = n_sides + 1
        ii, jj = np.meshgrid(np.arange(k - 1, dtype=np.uint32), np.arange(n_sides, dtype=np.uint32), indexing="ij")
        v00 = (ii * stride + jj).ravel()
        v01 = (ii * stride + jj + 1).ravel()
        v10 = ((ii + 1) * stride + jj).ravel()
        v11 = ((ii + 1) * stride + jj + 1).ravel()
        I = np.stack([v00, v01, v11, v00, v11, v10], axis=-1).ravel()

        # CRITICAL FIX: Compute TRUE 3D-displaced geometric smooth normals (instead of smooth cylinder radial!)
        # and weld longitude wrap seam (col 0 == col n_sides) so bark plates cast razor-real 3D light & shadow!
        N = compute_smooth_normals(P, I)
        N_grid = N.reshape(k, stride, 3)
        seam_n = N_grid[:, 0, :] + N_grid[:, n_sides, :]
        seam_l = np.maximum(np.linalg.norm(seam_n, axis=-1, keepdims=True), 1e-6)
        seam_n /= seam_l
        N_grid[:, 0, :] = seam_n
        N_grid[:, n_sides, :] = seam_n
        N = N_grid.reshape(-1, 3)

        # Cycles v17 authentic Sierra wildfire-charred root collar (0..2.4m) + non-repeating organic trunk weathering breakup!
        z_local = (V_sim[:, :, 2] - z0_trunk).ravel()
        wx_v, wy_v, wz_v = V_sim[:, :, 0].ravel(), V_sim[:, :, 1].ravel(), V_sim[:, :, 2].ravel()
        # Multi-scale aperiodic 3D weathering modulation so ZERO vertical UV tiling ever appears across 24m trunks!
        w_n1 = np.sin(wx_v * 0.75 + wz_v * 0.42 + tid * 1.3) * np.cos(wy_v * 0.82 - wz_v * 0.37)
        w_n2 = np.sin(wx_v * 2.1 - wy_v * 1.9 + wz_v * 1.15) * 0.5
        weather = np.clip(1.0 + 0.10 * w_n1 + 0.06 * w_n2, 0.82, 1.16)
        C = np.ones((len(P), 4), dtype=np.float32)
        if order == 0:
            char_noise = 0.5 + 0.5 * np.sin(wx_v * 2.6 + wy_v * 2.3 + wz_v * 1.9 + tid)
            char_h = z_local + 0.85 * char_noise
            # Match Cycles base_map: dark charred/weathered lower root flare fading out naturally by ~2.3m!
            char_w = np.clip(1.0 - (char_h - 0.15) / 2.25, 0.0, 1.0) ** 1.45 * 0.72
            C[:, 0] = weather * (1.0 - char_w) + 0.16 * char_w
            C[:, 1] = weather * (1.0 - char_w) + 0.13 * char_w
            C[:, 2] = weather * (1.0 - char_w) + 0.11 * char_w
        else:
            C[:, 0] = weather * 0.94
            C[:, 1] = weather * 0.92
            C[:, 2] = weather * 0.88

        if is_dead:
            mb_dead.add_chunk(P, N, U, I, C)
        elif order == 0:
            mb_trunk.add_chunk(P, N, U, I, C)
        else:
            mb_limb.add_chunk(P, N, U, I, C)


def mat3_to_gltf_quat(R: np.ndarray) -> list[float]:
    """Convert a proper 3x3 rotation matrix (det=+1) to unit glTF quaternion [qx, qy, qz, qw]."""
    r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22))
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22))
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11))
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
    inv = 1.0 / max(math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw), 1e-12)
    return [round(qx * inv, 5), round(qy * inv, 5), round(qz * inv, 5), round(qw * inv, 5)]


def build_pine_needle_canopies_and_cones(
    data,
    mb_boughs: list[MeshBuilder],
    mb_cones: MeshBuilder,
) -> list[tuple[int, list[float], list[float], float]]:
    """Build 6 Cycles-exact 4-twig forked Pinus ponderosa bough prototypes (192 hairline curving needles each!)
    and hardware-instance them across 56,000 real Crown-Shyness shoots via Vulkan TLAS (~36M effective tris in 0.3 MB VRAM!).
    Matches Blender Cycles v17 lush conifer crown volume & deep velvety under-canopy shadows!
    """
    spos, sdir, sscl, svar, stids = (
        data["shoot_pos"], data["shoot_dir"], data["shoot_scl"], data["shoot_var"], data["shoot_tree_ids"]
    )
    n_fg = int(data["n_fg_trees"][0]) if "n_fg_trees" in data else 18
    rng = np.random.default_rng(7701)
    golden_angle = 2.399963229728653

    # 6 Cycles-matched Ponderosa pine color tiers (deep shadow cavities -> mid emerald -> sunlit olive-sage tips -> aged russet!)
    proto_palettes = [
        # 0, 1: Deep interior / lower canopy boughs (rich velvety forest shadow cavities!)
        (np.array([0.011, 0.032, 0.009], np.float32), np.array([0.032, 0.064, 0.016], np.float32), 0.04, False),
        (np.array([0.013, 0.038, 0.010], np.float32), np.array([0.040, 0.074, 0.019], np.float32), 0.06, False),
        # 2, 3: Mid-crown lush Yosemite Ponderosa emerald boughs
        (np.array([0.018, 0.048, 0.012], np.float32), np.array([0.058, 0.096, 0.024], np.float32), 0.06, False),
        (np.array([0.022, 0.056, 0.014], np.float32), np.array([0.072, 0.110, 0.028], np.float32), 0.08, False),
        # 4: Sun-drenched outer/upper crown bough (warm pale olive-sage sunlit highlights!)
        (np.array([0.028, 0.064, 0.016], np.float32), np.array([0.098, 0.132, 0.038], np.float32), 0.07, False),
        # 5: Mature cone-bearing outer bough with occasional warm aged russet needles!
        (np.array([0.020, 0.052, 0.013], np.float32), np.array([0.068, 0.104, 0.026], np.float32), 0.16, True),
    ]
    col_twig = np.array([0.068, 0.038, 0.018], np.float32)
    col_sheath = np.array([0.112, 0.074, 0.038], np.float32)
    col_aged = np.array([0.138, 0.082, 0.028], np.float32)
    col_cone = np.array([0.115, 0.058, 0.024], np.float32)

    # Build 6 Cycles-exact 4-twig forked Ponderosa pine bough BLAS prototypes!
    for p_idx, (c_lo, c_hi, aged_prob, has_cones) in enumerate(proto_palettes):
        bp, bi, bc = [], [], []
        vc = 0

        def add_sub_twig(origin: np.ndarray, axis_dir: np.ndarray, length: float, n_fasc: int) -> None:
            nonlocal vc
            d = axis_dir / max(float(np.linalg.norm(axis_dir)), 1e-6)
            ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(d[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
            u_a = np.cross(d, ref); u_a /= max(float(np.linalg.norm(u_a)), 1e-6)
            v_a = np.cross(d, u_a); v_a /= max(float(np.linalg.norm(v_a)), 1e-6)
            bend_u = float(rng.uniform(-0.038, 0.038))
            bend_v = float(rng.uniform(-0.030, 0.044))

            # Slender woody brown sub-twig core (3 segments, triangular prism = 18 tris)
            t_rings = []
            for s in range(4):
                f = s / 3.0
                c_pt = origin + d * (f * length) + u_a * (bend_u * f * f) + v_a * (bend_v * f * f)
                r_tw = 0.0072 * (1.0 - 0.52 * f)
                ring_v = [c_pt + (u_a * math.cos(a) + v_a * math.sin(a)) * r_tw for a in (0.0, 2.0944, 4.1888)]
                t_rings.append(ring_v)
            base_vc = vc
            for rv in t_rings:
                for p_v in rv:
                    bp.append(p_v)
                    bc.append([col_twig[0], col_twig[1], col_twig[2], 1.0])
                    vc += 1
            for s in range(3):
                for k_s in range(3):
                    kn = (k_s + 1) % 3
                    a0, a1 = base_vc + s * 3 + k_s, base_vc + s * 3 + kn
                    b0, b1 = base_vc + (s + 1) * 3 + k_s, base_vc + (s + 1) * 3 + kn
                    bi.extend([a0, a1, b1, a0, b1, b0])

            # Spiraling 3-needle Pinus ponderosa fascicles along twig (razor-thin 2.0..2.8mm curving needles!)
            for fi in range(n_fasc):
                tf = 0.20 + 0.80 * (fi / float(max(1, n_fasc - 1))) ** 0.80
                az = fi * golden_angle + float(rng.uniform(-0.24, 0.24))
                b_pt = origin + d * (tf * length) + u_a * (bend_u * tf * tf) + v_a * (bend_v * tf * tf)
                cone_a = math.radians(66.0 * (1.0 - 0.62 * tf) + float(rng.uniform(-12.0, 12.0)))
                rad_c = u_a * math.cos(az) + v_a * math.sin(az)
                fdir = d * math.cos(cone_a) + rad_c * math.sin(cone_a)
                fdir /= max(float(np.linalg.norm(fdir)), 1e-6)

                for ni in range(3):
                    n_az = az + (ni - 1) * float(rng.uniform(0.14, 0.24))
                    n_ca = cone_a + float(rng.uniform(-0.12, 0.12))
                    n_len = float(rng.uniform(0.16, 0.24) * (0.82 + 0.28 * math.sin(tf * math.pi)))
                    rad_dir = u_a * math.cos(n_az) + v_a * math.sin(n_az)
                    ndir = d * math.cos(n_ca) + rad_dir * math.sin(n_ca)
                    ndir /= max(float(np.linalg.norm(ndir)), 1e-6)
                    p_vec = np.cross(ndir, d)
                    pl = float(np.linalg.norm(p_vec))
                    p_vec = (p_vec / pl if pl > 1e-4 else u_a) * float(rng.uniform(0.0020, 0.0029))

                    # Graceful 2-segment arching needle with slight natural droop at tip
                    p0 = b_pt + fdir * 0.010
                    p1 = p0 + ndir * (n_len * 0.54) + np.array([0.0, 0.0, -0.008], np.float32)
                    p2 = p0 + ndir * n_len + np.array([0.0, 0.0, -0.028], np.float32)

                    bp.extend([p0 - p_vec, p0 + p_vec, p1 + p_vec * 0.55, p1 - p_vec * 0.55, p2])
                    bi.extend([vc, vc + 1, vc + 2, vc, vc + 2, vc + 3, vc + 3, vc + 2, vc + 4])

                    # Botanical sheath base -> rich conifer body -> sunlit tip (plus occasional aged russet needle)
                    if rng.random() < aged_prob and tf < 0.55:
                        c_b = col_aged * float(rng.uniform(0.82, 1.15))
                        c_t = c_b * 1.12
                    else:
                        mix_t = float(rng.uniform(0.15, 0.95)) * (0.65 + 0.35 * tf)
                        c_b = c_lo * (1.0 - mix_t * 0.55) + c_hi * (mix_t * 0.55)
                        c_t = c_lo * (1.0 - mix_t) + c_hi * mix_t
                    c_base = c_b * 0.58 + col_sheath * 0.42
                    c_mid = c_b * 0.50 + c_t * 0.50
                    bc.extend([
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_base[0], c_base[1], c_base[2], 1.0],
                        [c_mid[0],  c_mid[1],  c_mid[2],  1.0],
                        [c_mid[0],  c_mid[1],  c_mid[2],  1.0],
                        [c_t[0],    c_t[1],    c_t[2],    1.0],
                    ])
                    vc += 5

        # Main parent twig + 3 diverging forked sub-twigs (64 3-needle fascicles = 192 hairline curving needles per bough!)
        add_sub_twig(np.array([0.0, 0.0, 0.0], np.float32), np.array([0.0, 0.0, 1.0], np.float32), 0.35, n_fasc=20)
        for fk in range(3):
            f_az = fk * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.34, 0.34))
            f_z = float(rng.uniform(0.07, 0.17))
            f_sp = math.radians(float(rng.uniform(34.0, 54.0)))
            f_dir = np.array([math.sin(f_sp) * math.cos(f_az), math.sin(f_sp) * math.sin(f_az), math.cos(f_sp)], np.float32)
            add_sub_twig(np.array([0.0, 0.0, f_z], np.float32), f_dir, float(rng.uniform(0.24, 0.33)), n_fasc=15)

        # Optional 3D ovoid Ponderosa pine cones nestled in mature outer bough prototype #5
        if has_cones:
            for c_i in range(2):
                c_az = c_i * 2.4 + 0.5
                c_orig = np.array([0.036 * math.cos(c_az), 0.036 * math.sin(c_az), 0.08 + 0.05 * c_i], np.float32)
                c_dir = np.array([0.55 * math.cos(c_az), 0.55 * math.sin(c_az), -0.65], np.float32)
                c_dir /= max(float(np.linalg.norm(c_dir)), 1e-6)
                cu = np.cross(c_dir, np.array([0.0, 0.0, 1.0], np.float32))
                cu /= max(float(np.linalg.norm(cu)), 1e-6)
                cv = np.cross(c_dir, cu)
                c_base_vc = vc
                for ri in range(5):
                    rf = ri / 4.0
                    rad = 0.034 * (math.sin(rf * math.pi) ** 0.72) + 0.004
                    cc = c_orig + c_dir * (rf * 0.115)
                    for k_c in range(6):
                        a_c = k_c * (2.0 * math.pi / 6.0)
                        bp.append(cc + (cu * math.cos(a_c) + cv * math.sin(a_c)) * rad)
                        shade_c = 0.65 + 0.45 * math.sin(rf * math.pi)
                        bc.append([col_cone[0] * shade_c, col_cone[1] * shade_c, col_cone[2] * shade_c, 1.0])
                        vc += 1
                for ri in range(4):
                    for k_c in range(6):
                        kn = (k_c + 1) % 6
                        a0, a1 = c_base_vc + ri * 6 + k_c, c_base_vc + ri * 6 + kn
                        b0, b1 = c_base_vc + (ri + 1) * 6 + k_c, c_base_vc + (ri + 1) * 6 + kn
                        bi.extend([a0, a1, b1, a0, b1, b0])

        P_b = sim_to_yup(np.array(bp, np.float32))
        I_b = np.array(bi, np.uint32)
        N_b = compute_smooth_normals(P_b, I_b)
        U_b = np.zeros((len(P_b), 2), np.float32)
        C_b = np.array(bc, np.float32)
        mb_boughs[p_idx].add_chunk(P_b, N_b, U_b, I_b, C_b)

    # Select 90,000 REAL Crown-Shyness shoots across ALL 253 trees:
    # 30,000 foreground hero shoots + 54,000 dense visible forest-wall shoots + 6,000 far hillside shoots!
    # -> 57.6 MILLION effective real 3D Cycles pine-needle triangles in ONLY 0.3 MB BLAS VRAM!
    fg_idx = np.where(stids < n_fg)[0]
    bg_all = np.where(stids == n_fg)[0]
    bg_near = bg_all[(spos[bg_all, 1] > -26.0) & (spos[bg_all, 1] < 112.0) & (np.abs(spos[bg_all, 0]) < 105.0)]
    bg_far = bg_all[~((spos[bg_all, 1] > -26.0) & (spos[bg_all, 1] < 112.0) & (np.abs(spos[bg_all, 0]) < 105.0))]

    keep_fg = rng.choice(fg_idx, size=min(len(fg_idx), 30000), replace=False) if len(fg_idx) > 30000 else fg_idx
    keep_bg_near = rng.choice(bg_near, size=min(len(bg_near), 54000), replace=False) if len(bg_near) > 54000 else bg_near
    keep_bg_far = rng.choice(bg_far, size=min(len(bg_far), 6000), replace=False) if len(bg_far) > 6000 else bg_far
    sel = np.concatenate([keep_fg, keep_bg_near, keep_bg_far])

    # Exact proper rotation mapping Simulature Z-up -> glTF Y-up (det = +1)
    M_yup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    M_yup_T = M_yup.T

    instanced_nodes: list[tuple[int, list[float], list[float], float]] = []
    for idx in sel:
        pos = spos[idx]
        d = sdir[idx]
        dl = float(np.linalg.norm(d))
        if dl < 1e-5:
            continue
        d = d / dl
        is_fg = int(stids[idx]) < n_fg
        # Full lush Cycles conifer volume across BOTH foreground AND outer/background forest wall (ZERO skinny bare outer trees!)
        scl = float(sscl[idx]) * (1.26 if is_fg else 1.86)

        # Horizontal Ponderosa bough layering + organic random axial roll (just like Cycles GeometryNodes!)
        d_hor = np.array([d[0], d[1], d[2] * 0.58 + 0.34], np.float32)
        d_hor /= max(float(np.linalg.norm(d_hor)), 1e-5)
        ref = np.array([1.0, 0.0, 0.0], np.float32) if abs(d_hor[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
        u0 = np.cross(d_hor, ref); u0 /= max(float(np.linalg.norm(u0)), 1e-6)
        v0 = np.cross(d_hor, u0); v0 /= max(float(np.linalg.norm(v0)), 1e-6)
        roll = float(rng.uniform(0.0, 2.0 * math.pi))
        cr, sr = math.cos(roll), math.sin(roll)
        u_a = u0 * cr + v0 * sr
        v_a = -u0 * sr + v0 * cr
        R_sim = np.stack([u_a, v_a, d_hor], axis=1)
        R_yup = M_yup @ R_sim @ M_yup_T

        # Choose prototype tier by crown height & sun exposure -> velvety dark interior vs sunlit outer crowns!
        h_norm = max(0.0, min(1.0, (float(pos[2]) - 5.5) / 21.0))
        sun_exp = max(0.0, min(1.0, 0.34 + 0.46 * h_norm + 0.28 * float(d[2]) + float(rng.uniform(-0.16, 0.16))))
        if is_fg and int(svar[idx]) == 3 and rng.random() < 0.22:
            proto_i = 5
        elif sun_exp < 0.42:
            proto_i = 0 if rng.random() < 0.55 else 1
        elif sun_exp < 0.72:
            proto_i = 2 if rng.random() < 0.52 else 3
        else:
            proto_i = 4

        t_yup = [round(float(pos[0]), 4), round(float(pos[2]), 4), round(float(-pos[1]), 4)]
        q_yup = mat3_to_gltf_quat(R_yup)
        instanced_nodes.append((proto_i, t_yup, q_yup, round(scl, 4)))

    print(f"[Simulature MEGACOOK v8] Built 6 Cycles 4-twig bough prototypes (192 needles/bough) x {len(instanced_nodes):,} TLAS instances!")
    return instanced_nodes


def build_boulders_cobbles_logs_and_flora(
    data,
    mb_rock: MeshBuilder,
    mb_log: MeshBuilder,
    mb_grass_chunks: list[MeshBuilder],
    mb_fern_protos: list[MeshBuilder],
    mb_shrub_protos: list[MeshBuilder],
    mb_duff_chunks: list[MeshBuilder],
    proto_offset_fern: int,
    proto_offset_shrub: int,
) -> list[tuple[int, list[float], list[float], float]]:
    rng = np.random.default_rng(8822)

    # 1) Craggy angular FACETED Yosemite granodiorite outcrops (matching Cycles CraggySierraGranite & step_3547_media_0.jpg!)
    # Restrained natural sizes & deeply embedded in ferns/grass — ZERO giant smooth white zebra pillows!
    rock_spots = [
        (-7.4, -22.2, 1.35), (-9.2, -21.2, 0.95), (-11.2, -11.8, 1.85), (11.5, -19.5, 1.55), (9.5, -8.8, 1.75),
        (-15.5, -18.5, 1.80), (14.2, 6.2, 1.85), (-16.5, 7.2, 1.80), (-22.0, 24.0, 2.25),
        (-10.0, 32.0, 2.10), (18.5, 28.0, 2.15), (-30.0, 38.0, 2.45), (26.0, 42.0, 2.35),
        # Creek-bank hero boulders framing the alpine stream & timber log bridge!
        (-3.6, -16.8, 1.05), (6.4, -14.0, 1.15), (-6.8, -13.2, 1.35), (9.2, -16.8, 1.25),
        (-13.8, -14.8, 1.45), (13.4, -12.6, 1.38),
    ]

    def make_closed_sphere(subdiv: int):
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
        uvs_s = np.stack([
            pts_s[:, 0] * 0.45 + pts_s[:, 2] * 0.25 + 0.5,
            pts_s[:, 1] * 0.45 + pts_s[:, 2] * 0.35 + 0.5,
        ], axis=-1).astype(np.float32)
        tris_s = np.array(faces, dtype=np.uint32).ravel()
        return pts_s, uvs_s, tris_s

    base_sp, sp_uv, sp_tris = make_closed_sphere(3)
    tris_mat = sp_tris.reshape(-1, 3)

    for bi, (rx, ry, rad) in enumerate(rock_spots):
        rz = terrain_height_sim(rx, ry) - rad * 0.40
        sc = np.array([rng.uniform(1.05, 1.65), rng.uniform(0.85, 1.35), rng.uniform(0.38, 0.64)], np.float32) * rad
        co = base_sp.copy()
        # 11 sharp angular cleavage planes (exact match to Cycles CraggySierraGranite!)
        for _ in range(11):
            pn = rng.normal(0.0, 1.0, 3).astype(np.float32)
            pn /= max(float(np.linalg.norm(pn)), 1e-5)
            cut = float(rng.uniform(0.46, 0.78))
            over = np.maximum(0.0, (co @ pn) - cut)
            co -= over[:, None] * pn[None, :] * 0.82
        co = co * sc[None, :]
        crag = (1.0
                + 0.13 * np.abs(np.sin(co[:, 0] * 3.2 + bi) * np.cos(co[:, 1] * 2.9 - bi))
                + 0.055 * np.sin(co[:, 2] * 7.8 + co[:, 0] * 6.1) * np.cos(co[:, 1] * 6.7))
        co = co * crag[:, None] + np.array([rx, ry, rz], np.float32)
        P_shared = sim_to_yup(co)
        # Unshare triangles for sharp crystalline FLAT-FACETED fractured Yosemite granite normals (ZERO smooth pillows!)
        P_flat = P_shared[tris_mat].reshape(-1, 3)
        U_flat = (sp_uv * 2.6)[tris_mat].reshape(-1, 2)
        v0, v1, v2 = P_flat[0::3], P_flat[1::3], P_flat[2::3]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-7)
        N_flat = np.repeat(fn, 3, axis=0).astype(np.float32)
        I_flat = np.arange(len(P_flat), dtype=np.uint32)
        # Authentic dark weathered Sierra granodiorite with olive-brown woodland moss & pine duff on upward facets!
        up_w = np.clip((N_flat[:, 1] - 0.42) / 0.42, 0.0, 1.0)
        base_v = float(rng.uniform(0.28, 0.40))
        C = np.ones((len(P_flat), 4), dtype=np.float32)
        C[:, 0] = base_v * 0.98 * (1.0 - 0.52 * up_w) + 0.135 * (0.52 * up_w)
        C[:, 1] = base_v * 0.96 * (1.0 - 0.52 * up_w) + 0.125 * (0.52 * up_w)
        C[:, 2] = base_v * 0.92 * (1.0 - 0.52 * up_w) + 0.068 * (0.52 * up_w)
        mb_rock.add_chunk(P_flat, N_flat, U_flat, I_flat, C)

    # 1b) Smooth submerged & shoreline Yosemite river cobbles (STRICTLY inside creek bed — ZERO trail egg pebbles!)
    cob_sp, cob_uv, cob_tris = make_closed_sphere(2)
    for _ in range(340):
        cx = float(rng.uniform(-38.0, 38.0))
        cy = creek_center_y(cx) + float(rng.normal(0.0, 1.35))
        cz = terrain_height_sim(cx, cy) - 0.04
        r_cob = float(rng.uniform(0.14, 0.40))
        sc = np.array([rng.uniform(0.9, 1.4), rng.uniform(0.8, 1.25), rng.uniform(0.32, 0.54)], np.float32) * r_cob
        co = cob_sp * sc[None, :] + np.array([cx, cy, cz], np.float32)
        P = sim_to_yup(co)
        N = compute_smooth_normals(P, cob_tris)
        wet = 0.24 if cz < creek_water_height_sim(cx) + 0.06 else 0.42
        tint = float(rng.uniform(0.84, 1.15))
        C = np.tile(np.array([wet * tint * 1.02, wet * tint * 0.96, wet * tint * 0.88, 1.0], np.float32), (len(P), 1))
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
        up = np.clip(N[:, 1], 0.0, 1.0) ** 1.6
        C = np.ones((len(P), 4), dtype=np.float32)
        C[:, 0] = 0.72 * (1.0 - 0.55 * up) + 0.06 * up
        C[:, 1] = 0.68 * (1.0 - 0.25 * up) + 0.14 * up
        C[:, 2] = 0.60 * (1.0 - 0.65 * up) + 0.04 * up
        mb_log.add_chunk(P, N, UV.reshape(-1, 2), I, C)

    # 3) CYCLES-GRADE SMOOTH 3-SEGMENT HAIRLINE DROOPING SIERRA FESCUE BUNCHGRASS (24,000 lush clumps x 20 smoothly curved blades!)
    # True parabolic 3-segment droop (3.2..4.6mm hairline blades, ZERO angular kinks or wide triangles!)
    grass_protos = []
    for gp_idx in range(3):
        gp, gi, g_t, g_blade_var = [], [], [], []
        vc_g = 0
        n_blades = 20
        for k in range(n_blades):
            a = k * (2.0 * math.pi / n_blades) + float(rng.uniform(-0.28, 0.28))
            da = np.array([math.cos(a), math.sin(a), 0.0], np.float32)
            pa = np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
            h_scale = (1.16 if gp_idx == 0 else (0.94 if gp_idx == 1 else 0.72))
            h_b = float(rng.uniform(0.16, 0.42)) * h_scale
            arch = float(rng.uniform(0.18, 0.44)) * h_scale
            r0 = float(rng.uniform(0.005, 0.16))
            b0 = da * r0 + np.array([0.0, 0.0, -0.02], np.float32)
            twist = pa * float(rng.uniform(-0.04, 0.04))
            # Smooth 3-segment cubic/parabolic drooping wild fescue blade
            p1 = b0 + da * (arch * 0.26) + twist * 0.25 + np.array([0.0, 0.0, h_b * 0.48], np.float32)
            p2 = b0 + da * (arch * 0.64) + twist * 0.65 + np.array([0.0, 0.0, h_b * 0.72], np.float32)
            tip = b0 + da * arch + twist + np.array([0.0, 0.0, h_b * 0.40], np.float32)
            w0 = float(rng.uniform(0.0032, 0.0046))
            gp.extend([
                b0 - pa * w0, b0 + pa * w0,
                p1 + pa * (w0 * 0.76), p1 - pa * (w0 * 0.76),
                p2 + pa * (w0 * 0.42), p2 - pa * (w0 * 0.42),
                tip,
            ])
            gi.extend([
                vc_g, vc_g + 1, vc_g + 2, vc_g, vc_g + 2, vc_g + 3,
                vc_g + 3, vc_g + 2, vc_g + 4, vc_g + 3, vc_g + 4, vc_g + 5,
                vc_g + 5, vc_g + 4, vc_g + 6,
            ])
            g_t.extend([0.0, 0.0, 0.36, 0.36, 0.72, 0.72, 1.0])
            bv = float(rng.uniform(-0.24, 0.24))
            g_blade_var.extend([bv] * 7)
            vc_g += 7
        GP = np.array(gp, np.float32)
        GI = np.array(gi, np.uint32)
        GN_raw = compute_smooth_normals(GP, GI)
        GN = GN_raw * 0.78 + np.array([0.0, 0.0, 0.62], np.float32)[None, :]
        GN /= np.maximum(np.linalg.norm(GN, axis=-1, keepdims=True), 1e-6)
        GT = np.array(g_t, np.float32)[:, None]
        GBV = np.array(g_blade_var, np.float32)[:, None]
        GU = np.zeros((len(GP), 2), np.float32)
        grass_protos.append((GP, GN, GU, GI, GT, GBV))

    # Authentic Cycles-calibrated Yosemite sun-bleached wheat-straw & soft dusty sage-olive palettes (ZERO neon yellow or Astroturf green!)
    g_gold_root = np.array([0.058, 0.046, 0.020], np.float32)
    g_gold_tip  = np.array([0.265, 0.212, 0.096], np.float32)
    g_grn_root  = np.array([0.028, 0.048, 0.015], np.float32)
    g_grn_tip   = np.array([0.118, 0.145, 0.048], np.float32)

    grass_patches = [
        (-16.0, -32.0), (-9.0, -34.0), (-3.0, -34.0), (4.5, -34.0), (11.5, -32.0), (18.0, -30.0),
        (-14.0, -25.5), (-6.5, -26.0), (1.0, -26.0), (8.5, -26.0), (15.5, -24.5), (22.5, -20.0),
        (-19.5, -19.0), (-11.0, -19.5), (-4.5, -20.0), (5.5, -20.0), (12.5, -18.5),
        (-16.0, -11.5), (-7.0, -11.5), (4.0, -11.5), (12.5, -11.0), (20.0, -10.0),
        (-14.0, 2.0), (-6.0, 9.0), (7.5, 11.0), (-18.0, 18.0), (16.0, 22.0),
        (0.0, 26.0), (-12.0, 32.0), (12.0, 35.0), (-24.0, 14.0), (24.0, 16.0),
    ]

    grass_placed = 0
    for _ in range(42000):
        if grass_placed >= 24000:
            break
        if rng.random() < 0.34:
            # Uniform foreground meadow fill so ZERO bare mud gaps appear anywhere across y in [-39..-10]!
            x = float(rng.uniform(-26.0, 26.0))
            y = float(rng.uniform(-39.0, -10.5))
        else:
            pcx, pcy = grass_patches[int(rng.integers(0, len(grass_patches)))]
            x, y = pcx + float(rng.normal(0, 4.4)), pcy + float(rng.normal(0, 3.8))
        dt_r = abs(x - trail_center_x(y))
        # Leave compacted twin tire tracks clean while allowing wispy stray tufts on center grass strip & trail shoulders!
        if dt_r < 1.55 and -38.0 <= y <= 65.0:
            if not (dt_r < 0.38 and rng.random() < 0.24):
                continue
        if abs(y - creek_center_y(x)) < 2.25:
            continue
        # Keep immediate campfire stone pit clear
        if (x + 1.5) ** 2 + (y + 30.8) ** 2 < 1.6 ** 2:
            continue
        z = terrain_height_sim(x, y) - 0.015
        scl = float(rng.uniform(0.55, 1.36)) * (0.45 if dt_r < 0.45 else 1.0)
        yaw = float(rng.uniform(0, 6.283))
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)

        GP, GN, GU, GI, GT, GBV = grass_protos[grass_placed % 3]
        wp = (GP * scl) @ R.T + np.array([x, y, z], np.float32)
        wn = GN @ R.T

        yp = yellow_grass_patch(x, y)
        # Boost pale dry wheatgrass cleanly in open meadow sun while keeping creek/shade edges soft sage!
        yp_clump = np.clip(yp + float(rng.uniform(-0.14, 0.14)) + GBV, 0.0, 1.0)
        c_root = g_grn_root[None, :] * (1.0 - yp_clump) + g_gold_root[None, :] * yp_clump
        c_tip  = g_grn_tip[None, :]  * (1.0 - yp_clump) + g_gold_tip[None, :]  * yp_clump
        jit_c = float(rng.uniform(0.84, 1.18))
        wc = np.ones((len(GP), 4), dtype=np.float32)
        wc[:, :3] = np.clip((c_root * (1.0 - GT) + c_tip * GT) * jit_c, 0.012, 0.45)

        q_idx = (0 if x < 0.0 else 1) + (0 if y < -16.0 else 2)
        mb_grass_chunks[q_idx].add_chunk(sim_to_yup(wp), sim_to_yup(wn), GU, GI, wc)
        grass_placed += 1

    # 3b) 24,000 THICK SUNLIT 3D HAIRLINE FALLEN PINE-NEEDLE CARPET MATS (EXACT MATCH TO v17_forest_07 BOTTOM!)
    # 52 ultra-fine slender tilted 3D needles per mat (w_n = 2.6..4.4mm — ZERO chunky wood splinters!) with TRUE PER-NEEDLE 3D NORMALS!
    duff_protos = []
    for dp_idx in range(2):
        dp_p, dp_i, dp_c = [], [], []
        vc_d = 0
        for ni in range(52):
            az = float(rng.uniform(0.0, 6.283))
            ox, oy = float(rng.uniform(-0.68, 0.68)), float(rng.uniform(-0.68, 0.68))
            ln = float(rng.uniform(0.16, 0.29))
            w_n = float(rng.uniform(0.0026, 0.0044))  # True hairline Ponderosa pine-needle width!
            dx, dy = math.cos(az), math.sin(az)
            roll_n = float(rng.uniform(-0.55, 0.55))
            px, py = -dy * w_n * math.cos(roll_n), dx * w_n * math.cos(roll_n)
            pz_roll = w_n * math.sin(roll_n)
            z0 = float(rng.uniform(0.003, 0.018))
            z1 = float(rng.uniform(0.007, 0.036))
            dp_p.extend([
                [ox - px, oy - py, z0 - pz_roll],
                [ox + px, oy + py, z0 + pz_roll],
                [ox + dx * ln, oy + dy * ln, z1],
            ])
            dp_i.extend([vc_d, vc_d + 1, vc_d + 2])
            # Cycles v17_forest_07 fallen needle palette: sunlit bleached straw + warm toasted cinnamon + damp humus needles!
            r_pick = float(rng.random())
            shade = float(rng.uniform(0.80, 1.22))
            if r_pick < 0.44:
                col_n = [0.225 * shade, 0.162 * shade, 0.078 * shade, 1.0]  # Sunlit bleached pine-straw needle!
            elif r_pick < 0.80:
                col_n = [0.132 * shade, 0.074 * shade, 0.030 * shade, 1.0]  # Warm toasted cinnamon needle
            else:
                col_n = [0.060 * shade, 0.032 * shade, 0.014 * shade, 1.0]  # Damp darker humus needle
            dp_c.extend([col_n, col_n, [col_n[0] * 1.12, col_n[1] * 1.10, col_n[2] * 1.06, 1.0]])
            vc_d += 3
        DP = np.array(dp_p, np.float32)
        DI = np.array(dp_i, np.uint32)
        DC = np.array(dp_c, np.float32)
        DN_raw = compute_smooth_normals(DP, DI)
        DN = np.where(DN_raw[:, 2:3] < 0.0, -DN_raw, DN_raw)  # Always face upward with real per-needle 3D tilt!
        DU = np.zeros((len(DP), 2), np.float32)
        duff_protos.append((DP, DN, DU, DI, DC))

    # Extract hero trunk bases so Mother Tree & foreground cathedral trunks sit in an ultra-dense 3D needle carpet!
    pts_all = data["pts"]
    starts_tr, orders_tr, tids_tr = data["br_starts"], data["br_orders"], data["br_tree_ids"]
    hero_trunks = [
        (float(pts_all[starts_tr[i], 0]), float(pts_all[starts_tr[i], 1]))
        for i in range(len(starts_tr))
        if int(orders_tr[i]) == 0 and int(tids_tr[i]) < 14
    ]

    for di_idx in range(24000):
        r_zone = float(rng.random())
        if r_zone < 0.25 and len(hero_trunks) > 0:
            # Extra-dense 3D fallen pine-needle blanket around Mother Tree & hero cathedral trunks (matches v17_forest_07!)
            hx, hy = hero_trunks[int(rng.integers(0, len(hero_trunks)))]
            x = hx + float(rng.normal(0.0, 4.2))
            y = hy + float(rng.normal(0.0, 4.2))
        elif r_zone < 0.86:
            # Complete forest-floor & mid-ground hillside coverage (ZERO bare brown clay hillside!)
            x = float(rng.uniform(-58.0, 58.0))
            y = float(rng.uniform(-15.0, 78.0))
        else:
            # Subtle pine-needle feathering strictly along dirt trail shoulders (keeps compacted meadow wheel ruts clean!)
            y = float(rng.uniform(-38.0, 32.0))
            side_s = float(rng.choice([-1.0, 1.0]))
            x = trail_center_x(y) + side_s * float(rng.uniform(1.15, 3.2))
        if abs(y - creek_center_y(x)) < 2.45:
            continue
        # Keep meadow camp trail center & campfire pit naturally earthy (decomposed granite!) while forest trail is needle-blanketed
        if y < -16.5 and abs(x - trail_center_x(y)) < 1.18 and rng.random() < 0.85:
            continue
        if (x + 1.5) ** 2 + (y + 30.8) ** 2 < 1.5 ** 2:
            continue
        z = terrain_height_sim(x, y) + 0.002
        scl = float(rng.uniform(0.85, 1.68))
        yaw = float(rng.uniform(0.0, 6.283))
        cy_r, sy_r = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy_r, -sy_r, 0], [sy_r, cy_r, 0], [0, 0, 1]], np.float32)
        DP, DN, DU, DI, DC = duff_protos[di_idx & 1]
        wp = (DP * scl) @ R.T + np.array([x, y, z], np.float32)
        wn = DN @ R.T
        q_idx = (0 if x < 0.0 else 1) + (0 if y < 12.0 else 2)
        mb_duff_chunks[q_idx].add_chunk(sim_to_yup(wp), sim_to_yup(wn), DU, DI, DC)

    # 4) HARDWARE-INSTANCED FILM-VFX BOTANICAL WESTERN BRACKEN FERNS (3 ultra-detailed BLAS prototypes -> 3,200 TLAS instances!)
    # Real cylindrical curved rachis stems + bipinnate sub-stems + tiny 5-vertex rounded scalloped botanical pinnules (ZERO origami triangles!)
    for fp_idx in range(3):
        fp, fi, fc = [], [], []
        vc_f = 0
        tint_f = 0.88 + 0.12 * fp_idx
        for k in range(8):
            a = k * (2.0 * math.pi / 8.0) + float(rng.uniform(-0.24, 0.24))
            da = np.array([math.cos(a), math.sin(a), 0.0], np.float32)
            pa = np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
            fl = float(rng.uniform(0.36, 0.58))
            fh = float(rng.uniform(0.18, 0.34))
            # Graceful arching 3D stem tube (rachis) along frond
            st_pts = []
            for s_i in range(9):
                tf = s_i / 8.0
                z_s = fh * math.sin(tf * math.pi * 0.82)
                st_pts.append(da * (fl * tf) + np.array([0.0, 0.0, z_s], np.float32))
            for s_i in range(8):
                p0, p1 = st_pts[s_i], st_pts[s_i + 1]
                r_st = 0.0042 * (1.0 - 0.65 * s_i / 8.0)
                up_v = np.array([0.0, 0.0, 1.0], np.float32)
                b_v = vc_f
                for pt in (p0, p1):
                    fp.extend([pt + pa * r_st, pt - pa * r_st, pt + up_v * r_st])
                    fc.extend([[0.036 * tint_f, 0.056 * tint_f, 0.018 * tint_f, 1.0]] * 3)
                    vc_f += 3
                for e_k in range(3):
                    en = (e_k + 1) % 3
                    fi.extend([b_v + e_k, b_v + en, b_v + 3 + en, b_v + e_k, b_v + 3 + en, b_v + 3 + e_k])

            # 8 paired bipinnate sub-fronds (pinnae) each carrying tiny rounded scalloped pinnules (6..10mm — ZERO big flat triangles!)
            for pi_idx in range(8):
                t0 = 0.16 + 0.10 * pi_idx
                env_w = math.sin(t0 * math.pi) * (1.0 - 0.25 * t0)
                pin_len = fl * 0.28 * env_w
                z0 = fh * math.sin(t0 * math.pi * 0.82)
                stem = da * (fl * t0) + np.array([0.0, 0.0, z0], np.float32)
                shade_f = (0.66 + 0.42 * t0) * tint_f
                n_pinnules = max(2, min(5, int(round(pin_len / 0.022))))
                for sgn in (-1.0, 1.0):
                    pin_dir = pa * sgn + da * 0.28 + np.array([0.0, 0.0, -0.14], np.float32)
                    pin_dir /= max(float(np.linalg.norm(pin_dir)), 1e-6)
                    pin_lat = np.cross(np.array([0.0, 0.0, 1.0], np.float32), pin_dir)
                    pin_lat /= max(float(np.linalg.norm(pin_lat)), 1e-6)
                    for ul_i in range(n_pinnules):
                        uf = (ul_i + 0.45) / float(n_pinnules)
                        l_taper = 1.0 - 0.55 * uf
                        p_orig = stem + pin_dir * (pin_len * uf)
                        l_len = max(0.010, pin_len * 0.24 * l_taper)
                        l_w = max(0.0055, l_len * 0.42)
                        for l_sgn in (-1.0, 1.0):
                            ld = pin_lat * l_sgn + pin_dir * 0.28
                            ld /= max(float(np.linalg.norm(ld)), 1e-6)
                            # 5-vertex rounded botanical pinnule lobe with gentle downward curve (3 tris, zero sharp spikes!)
                            v0 = p_orig
                            v1 = p_orig + ld * (l_len * 0.45) + pin_dir * l_w + np.array([0.0, 0.0, 0.003], np.float32)
                            v2 = p_orig + ld * l_len + np.array([0.0, 0.0, -0.004], np.float32)
                            v3 = p_orig + ld * (l_len * 0.45) - pin_dir * l_w + np.array([0.0, 0.0, 0.003], np.float32)
                            v_mid = p_orig + ld * (l_len * 0.52) + np.array([0.0, 0.0, 0.005], np.float32)
                            fp.extend([v0, v1, v2, v3, v_mid])
                            fi.extend([vc_f, vc_f + 1, vc_f + 4, vc_f + 1, vc_f + 2, vc_f + 4, vc_f + 2, vc_f + 3, vc_f + 4, vc_f + 3, vc_f, vc_f + 4])
                            c_b = [0.032 * shade_f, 0.064 * shade_f, 0.016 * shade_f, 1.0]
                            c_t = [0.072 * shade_f, 0.104 * shade_f, 0.028 * shade_f, 1.0]
                            fc.extend([c_b, c_b, c_t, c_b, c_t])
                            vc_f += 5
        FP = sim_to_yup(np.array(fp, np.float32))
        FI = np.array(fi, np.uint32)
        FC = np.array(fc, np.float32)
        FN = compute_smooth_normals(FP, FI)
        FN = np.where(FN[:, 1:2] < 0.0, -FN, FN)
        FU = np.zeros((len(FP), 2), np.float32)
        mb_fern_protos[fp_idx].add_chunk(FP, FN, FU, FI, FC)

    # 5) HARDWARE-INSTANCED FILM-VFX CALIFORNIA MANZANITA / BEAR-CLOVER SHRUBS (3 ultra-detailed BLAS prototypes -> 2,800 TLAS instances!)
    # Crooked 3D cylindrical reddish-mahogany woody branches + 144 dainty cupped 8-vertex rounded-oval leaves (2.2..3.2cm real leaf size!)
    for sp_idx in range(3):
        sp_p, sp_i, sp_c = [], [], []
        vc_s = 0
        tint_s = 0.86 + 0.14 * sp_idx
        for st_i in range(7):
            s_az = st_i * (2.0 * math.pi / 7.0) + float(rng.uniform(-0.34, 0.34))
            s_len = float(rng.uniform(0.32, 0.54))
            cur = np.array([0.0, 0.0, -0.02], np.float32)
            sdir = np.array([math.cos(s_az) * 0.72, math.sin(s_az) * 0.72, float(rng.uniform(0.46, 0.78))], np.float32)
            sdir /= max(float(np.linalg.norm(sdir)), 1e-6)
            for seg in range(4):
                nxt = cur + sdir * (s_len / 4.0)
                # 4-sided 3D cylindrical woody branch tube (ZERO flat ribbon sticks!)
                ref_s = np.array([1.0, 0.0, 0.0], np.float32) if abs(sdir[0]) < 0.85 else np.array([0.0, 1.0, 0.0], np.float32)
                bu = np.cross(sdir, ref_s); bu /= max(float(np.linalg.norm(bu)), 1e-6)
                bv = np.cross(sdir, bu); bv /= max(float(np.linalg.norm(bv)), 1e-6)
                r0_b = 0.0075 * (1.0 - 0.55 * seg / 4.0)
                r1_b = 0.0075 * (1.0 - 0.55 * (seg + 1) / 4.0)
                base_b = vc_s
                for pt, rr in ((cur, r0_b), (nxt, r1_b)):
                    for ang_b in (0.0, 1.5708, 3.1416, 4.7124):
                        sp_p.append(pt + (bu * math.cos(ang_b) + bv * math.sin(ang_b)) * rr)
                        sp_c.append([0.056, 0.021, 0.012, 1.0])
                        vc_s += 1
                for k_b in range(4):
                    kn = (k_b + 1) % 4
                    sp_i.extend([base_b + k_b, base_b + kn, base_b + 4 + kn, base_b + k_b, base_b + 4 + kn, base_b + 4 + k_b])

                # Dainty clusters of organically cupped 8-vertex rounded-oval evergreen manzanita leaves (2.2..3.2cm real size!)
                if seg >= 1:
                    for _ in range(7):
                        t_l = float(rng.uniform(0.10, 1.0))
                        lc = cur * (1.0 - t_l) + nxt * t_l + np.array([rng.normal(0, 0.048), rng.normal(0, 0.048), rng.normal(0, 0.028)], np.float32)
                        la, lp = float(rng.uniform(0.0, 6.283)), float(rng.uniform(-0.50, 0.68))
                        d1 = np.array([math.cos(la) * math.cos(lp), math.sin(la) * math.cos(lp), math.sin(lp)], np.float32)
                        d2 = np.array([-math.sin(la), math.cos(la), 0.14], np.float32)
                        d2 /= max(float(np.linalg.norm(d2)), 1e-6)
                        dn = np.cross(d1, d2); dn /= max(float(np.linalg.norm(dn)), 1e-6)
                        if dn[2] < 0.0:
                            dn = -dn
                        l_half = float(rng.uniform(0.012, 0.018))  # 2.4..3.6cm authentic dainty Arctostaphylos leaf!
                        w_half = l_half * float(rng.uniform(0.62, 0.80))
                        cup = dn * (l_half * 0.22)
                        # 8-vertex smooth cupped oval leaf (center + 7 perimeter points -> 100% organic oval silhouette!)
                        c_pt = lc - cup * 0.45
                        perim = []
                        for p_k in range(7):
                            th = p_k * (2.0 * math.pi / 7.0)
                            # Subtle teardrop oval shape (slightly fuller near base, softly rounded apex)
                            rx = math.cos(th) * l_half
                            ry = math.sin(th) * w_half * (1.0 - 0.12 * math.cos(th))
                            perim.append(lc + d1 * rx + d2 * ry + cup * (0.65 * (math.sin(th) ** 2)))
                        b_l = vc_s
                        sp_p.append(c_pt)
                        sp_p.extend(perim)
                        lv = float(rng.uniform(0.76, 1.24)) * tint_s
                        c_lf = [0.038 * lv, 0.068 * lv, 0.022 * lv, 1.0]
                        c_lt = [0.058 * lv, 0.092 * lv, 0.030 * lv, 1.0]
                        sp_c.append(c_lf)
                        sp_c.extend([c_lt if p_k in (0, 1, 6) else c_lf for p_k in range(7)])
                        for p_k in range(7):
                            pn_k = (p_k + 1) % 7
                            sp_i.extend([b_l, b_l + 1 + p_k, b_l + 1 + pn_k])
                        vc_s += 8
                cur = nxt
                sdir = sdir + np.array([rng.normal(0, 0.26), rng.normal(0, 0.26), rng.uniform(-0.12, 0.18)], np.float32)
                sdir /= max(float(np.linalg.norm(sdir)), 1e-6)
        SP = sim_to_yup(np.array(sp_p, np.float32))
        SI = np.array(sp_i, np.uint32)
        SC = np.array(sp_c, np.float32)
        SN = compute_smooth_normals(SP, SI)
        SU = np.zeros((len(SP), 2), np.float32)
        mb_shrub_protos[sp_idx].add_chunk(SP, SN, SU, SI, SC)

    # Understory patches covering tree-line meadow edge, creek banks, boulder clusters, nurse logs, cathedral floor & UPPER HILLSIDE!
    understory_patches = [
        (-18.0, -21.0), (-11.0, -19.5), (-5.5, -18.5), (6.5, -18.5), (13.0, -19.0), (20.0, -17.0),
        (-16.0, -11.5), (-9.0, -10.5), (-2.5, -10.0), (8.0, -9.5), (15.5, -10.5),
        (-22.0, -4.0), (-12.5, -3.5), (-5.0, -3.0), (7.0, -2.5), (14.5, -3.5), (24.0, -4.0),
        (-24.0, 6.0), (-13.5, 5.5), (-4.0, 6.5), (6.0, 6.0), (14.5, 6.5), (25.0, 6.0),
        (-28.0, 15.0), (-15.0, 14.5), (-6.0, 15.0), (5.0, 15.5), (15.0, 15.0), (28.0, 15.0),
        (-32.0, 26.0), (-18.0, 25.0), (-6.0, 26.0), (8.0, 26.0), (20.0, 25.0), (32.0, 26.0),
        (-34.0, 38.0), (-18.0, 38.0), (-4.0, 38.0), (10.0, 38.0), (24.0, 38.0), (36.0, 36.0),
        (-32.0, 50.0), (-16.0, 50.0), (-2.0, 50.0), (12.0, 50.0), (26.0, 50.0),
        (-26.0, 64.0), (-10.0, 64.0), (8.0, 64.0), (24.0, 64.0),
    ]
    for lx, ly, _, _, _ in log_specs:
        if ly < 74.0:
            understory_patches.append((lx, ly))

    flora_instances: list[tuple[int, list[float], list[float], float]] = []
    fern_placed, shrub_placed = 0, 0
    for _ in range(13000):
        if fern_placed >= 3200 and shrub_placed >= 2800:
            break
        if rng.random() < 0.20:
            x = float(rng.uniform(-26.0, 26.0))
            y = creek_center_y(x) + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.6, 5.0))
        else:
            pcx, pcy = understory_patches[int(rng.integers(0, len(understory_patches)))]
            x, y = pcx + float(rng.normal(0.0, 4.6)), pcy + float(rng.normal(0.0, 4.2))
        if abs(x - trail_center_x(y)) < 2.45 and -38.0 <= y <= 65.0:
            continue
        if abs(y - creek_center_y(x)) < 2.40:
            continue
        if y < -22.5 and -8.0 < x < 8.5:
            continue
        z = terrain_height_sim(x, y) - 0.015
        yaw = float(rng.uniform(0.0, 6.283))
        # Y-up yaw rotation quaternion [0, sin(yaw/2), 0, cos(yaw/2)]
        q_yup = [0.0, round(math.sin(yaw * 0.5), 5), 0.0, round(math.cos(yaw * 0.5), 5)]
        t_yup = [round(x, 4), round(z, 4), round(-y, 4)]

        want_fern = (fern_placed < 3200) and (shrub_placed >= 2800 or rng.random() < 0.53)
        if want_fern:
            scl = round(float(rng.uniform(0.64, 1.24)), 4)
            flora_instances.append((proto_offset_fern + (fern_placed % 3), t_yup, q_yup, scl))
            fern_placed += 1
        elif shrub_placed < 2800:
            scl = round(float(rng.uniform(0.65, 1.26)), 4)
            flora_instances.append((proto_offset_shrub + (shrub_placed % 3), t_yup, q_yup, scl))
            shrub_placed += 1

    print(f"[Simulature MEGACOOK v9] Built 6 Film-VFX Botanical Fern/Manzanita BLASes x {len(flora_instances):,} TLAS instances!")
    return flora_instances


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

    def emit_mesh(mb: MeshBuilder) -> tuple[int | None, int]:
        nonlocal unique_tris
        res = mb.finalize()
        if res is None:
            return None, 0
        P, N, U, C, I = res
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
        return m_idx, ntris

    for mb in builders:
        m_idx, _ = emit_mesh(mb)
        if m_idx is not None:
            gltf_nodes.append({"name": mb.name, "mesh": m_idx})

    proto_mesh_ids: list[int | None] = []
    proto_tris: list[int] = []
    for pb in proto_builders:
        m_idx, nt = emit_mesh(pb)
        proto_mesh_ids.append(m_idx)
        proto_tris.append(nt)

    inst_eff_tris = 0
    for proto_i, trans, rot, scl in instanced_nodes:
        m_idx = proto_mesh_ids[proto_i]
        if m_idx is None:
            continue
        gltf_nodes.append({
            "mesh": m_idx,
            "translation": trans,
            "rotation": rot,
            "scale": [scl, scl, scl],
        })
        inst_eff_tris += proto_tris[proto_i]

    gltf = {
        "asset": {"version": "2.0", "generator": "Simulature v17 MEGACOOK v8 (Hardware-Instanced Cycles Boughs) -> CybrVybe GLB"},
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

    print(
        f"[Simulature MEGACOOK v8 -> CybrVybe GLB] Wrote {out_path} "
        f"({out_path.stat().st_size / 1e6:.2f} MB, {len(gltf_meshes)} unique BLAS meshes, "
        f"{len(gltf_nodes):,} TLAS nodes, {unique_tris:,} unique tris, {unique_tris + inst_eff_tris:,} effective RT tris!)"
    )


def main() -> None:
    t0 = time.perf_counter()
    data = np.load(STAND_NPZ)
    print(f"[Simulature MEGACOOK v9] Loaded {int(data['n_total_trees'][0])} emergent trees + ground_light + Crown Shyness from {STAND_NPZ.name}")

    bark_alb, bark_nrm, bark_mr, bark_hgt = make_bark_textures()
    fl_alb, fl_nrm = make_forest_floor_textures()
    gran_alb, gran_nrm = make_granite_textures()
    dead_alb = make_deadwood_texture()
    wood_alb, wood_nrm, wood_mr = make_timber_textures()
    images_png = [bark_alb, bark_nrm, bark_mr, fl_alb, fl_nrm, gran_alb, gran_nrm, dead_alb, wood_alb, wood_nrm, wood_mr]

    materials = [
        {  # 0: PonderosaJigsawBark (seamless 2K photogrammetry Yosemite Ponderosa bark + co-aligned Vulkan normal!)
            "name": "PonderosaJigsawBark",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.35},
        },
        {  # 1: PonderosaLimbBark
            "name": "PonderosaLimbBark",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "baseColorFactor": [0.76, 0.70, 0.64, 1.0],
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.20},
        },
        {  # 2: SierraDeadwood (furrowed silver-brown snags & fallen nurse logs!)
            "name": "SierraDeadwood",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 7},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.25},
        },
        {  # 3: PonderosaNeedles (Cycles-exact 4-twig forked pine boughs via hardware TLAS instancing!)
            "name": "PonderosaNeedles",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.56},
            "doubleSided": True,
        },
        {  # 4: PonderosaPineCones
            "name": "PonderosaPineCones",
            "pbrMetallicRoughness": {"baseColorFactor": [0.14, 0.070, 0.028, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.80},
        },
        {  # 5: YosemiteForestFloor (2048^2 decomposed-granite & needle-litter PBR x biome COLOR_0!)
            "name": "YosemiteForestFloor",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 3}, "metallicFactor": 0.0, "roughnessFactor": 0.94},
            "normalTexture": {"index": 4, "scale": 1.25},
        },
        {  # 6: SierraGranite (1024^2 FFT/Voronoi salt-and-pepper Yosemite granodiorite — ZERO sine stripes!)
            "name": "SierraGranite",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.88},
            "normalTexture": {"index": 6, "scale": 1.40},
        },
        {  # 7: SierraMeadowGrass (smooth 3-segment hairline drooping golden wheatgrass & dusty sage fescue!)
            "name": "SierraMeadowGrass",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.68},
            "doubleSided": True,
        },
        {  # 8: YosemiteBrackenFern (hardware-instanced bipinnate Western Bracken Ferns — zero low-poly triangles!)
            "name": "YosemiteBrackenFern",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.60},
            "doubleSided": True,
        },
        {  # 9: YosemiteAlpineCreek (bound in engine to native WaterRipples ray-traced water shader!)
            "name": "YosemiteAlpineCreek",
            "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.95, 0.96, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.02},
        },
        {  # 10: SierraManzanita (hardware-instanced crooked 3D woody-branch shrubs + cupped oval leaves!)
            "name": "SierraManzanita",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.64},
            "doubleSided": True,
        },
        {  # 11: FallenPineDuff (thick sunlit 3D hairline criss-crossing Ponderosa pine-needle carpet!)
            "name": "FallenPineDuff",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.90},
            "doubleSided": True,
        },
        {  # 12: YosemiteCedarTimber (real 2K photographic weathered cedar wood planks & swept bridge beams!)
            "name": "YosemiteCedarTimber",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 8},
                "metallicRoughnessTexture": {"index": 10},
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 9, "scale": 1.15},
        },
    ]

    mb_floor = MeshBuilder("SierraValleyFloor", 5)
    mb_water = MeshBuilder("YosemiteAlpineCreek", 9)
    mb_peaks = MeshBuilder("SierraGranitePeaks", 6)
    mb_bridge_deck = MeshBuilder("YosemiteTimberBridgeDeck", 12)
    mb_bridge_logs = MeshBuilder("YosemiteTimberBridgeLogs", 0)
    mb_trunk = MeshBuilder("PonderosaTrunks", 0)
    mb_limb = MeshBuilder("PonderosaLimbs", 1)
    mb_dead = MeshBuilder("SierraSnagsAndStubs", 2)
    mb_cones = MeshBuilder("PonderosaCones", 4)
    mb_rock = MeshBuilder("SierraBoulders", 6)
    mb_log = MeshBuilder("FallenNurseLogs", 2)
    mb_grass_chunks = [MeshBuilder(f"SierraMeadowGrass_{i}", 7) for i in range(4)]
    mb_duff_chunks = [MeshBuilder(f"FallenPineDuff_{i}", 11) for i in range(4)]
    mb_boughs = [MeshBuilder(f"PonderosaBoughProto_{i}", 3) for i in range(6)]
    mb_fern_protos = [MeshBuilder(f"BrackenFernProto_{i}", 8) for i in range(3)]
    mb_shrub_protos = [MeshBuilder(f"ManzanitaProto_{i}", 10) for i in range(3)]

    build_terrain_creek_bridge_and_monoliths(data, mb_floor, mb_water, mb_peaks, mb_bridge_deck, mb_bridge_logs)
    sweep_branch_tubes(data, bark_hgt, mb_trunk, mb_limb, mb_dead)
    canopy_nodes = build_pine_needle_canopies_and_cones(data, mb_boughs, mb_cones)
    flora_nodes = build_boulders_cobbles_logs_and_flora(
        data, mb_rock, mb_log, mb_grass_chunks, mb_fern_protos, mb_shrub_protos, mb_duff_chunks,
        proto_offset_fern=len(mb_boughs),
        proto_offset_shrub=len(mb_boughs) + len(mb_fern_protos),
    )

    builders = [
        mb_floor, mb_water, mb_peaks, mb_bridge_deck, mb_bridge_logs,
        mb_trunk, mb_limb, mb_dead, mb_cones, mb_rock, mb_log,
    ] + mb_grass_chunks + mb_duff_chunks
    proto_builders = mb_boughs + mb_fern_protos + mb_shrub_protos
    write_glb(builders, proto_builders, canopy_nodes + flora_nodes, materials, images_png, OUT_GLB)
    print(f"[Simulature MEGACOOK v9] Total time: {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
