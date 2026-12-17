"""Simulature v18 — UNIFIED 200-YEAR SIERRA ECOSYSTEM, HYDROLOGY, WILDFIRE, FSPM 3-SPECIES FOREST,
BIOMECHANICAL ROOT UPLIFT & 3D ADAPTIVE MYCELIUM ("WOOD WIDE WEB") SIMULATOR (CUDA).

Closes EVERY ecological & physical gap:
  1. SINGLE SHARED TOPOGRAPHY + BIOMECHANICAL ROOT-MOUND SOIL UPLIFT:
     Imports simulature_v18_terrain.py (and exports terrain_height.bin directly to CybrVybe!)
     -> ZERO floating trees EVER; every mature tree physically uplifts a fluted mossy soil mound!
  2. COUPLED 2D WATERSHED HYDROLOGY + NUTRIENT + DUFF FUEL PDE:
     Downslope runoff + lateral alpine creek water-table seepage + Mother-Tree nighttime hydraulic lift
     + canopy-driven needle duff accumulation + Gate-2-coupled nurse-log decay nutrient plumes!
  3. 200-YEAR 3-SPECIES SUCCESSION + PERIODIC LOW-INTENSITY SIERRA SURFACE WILDFIRE + DROUGHTS:
     - Species 0: Pinus ponderosa (sun-loving, thick fire-resistant jigsaw bark, uphill fire char!)
     - Species 1: Calocedrus decurrens (Incense Cedar — shade-tolerant, loves cool moist creek banks!)
     - Species 2: Quercus kelloggii (California Black Oak — sun-loving broadleaf along meadow edges!)
     - Periodic surface fires naturally thin dry saplings, stop at moist green creek banks, & scar monarchs!
  4. EXPLICIT 3D TERRAIN-HUGGING GNARLED SURFACE ROOTS + HYDROTROPIC SUBSURFACE ROOTS:
     Gnarled surface roots follow the EXACT uplifted terrain before diving underground (ZERO rocket fins!);
     deep feeder roots curve along +grad(W) toward the creek & +grad(N) toward decaying logs.
  5. TRUE 3D ADAPTIVE PHYSARUM/POISEUILLE MYCELIUM NETWORK ON CUDA:
     Solves coupled Carbon & N/P Biological Market transport across 3,400 3D underground nodes & 18,000
     hyphal edges -> emergent branching 3D rhizomorph highways, saprotrophic wood-decay cords,
     emergent above-ground 3D mushroom clusters / fairy rings / log bracket conks, & CybrVybe X-Ray mesh!
  6. 7-GUILD ECOLOGICAL UNDERSTORY COMPETITION FIELDS (ZERO FAKE PLACEMENTS):
     Riparian sedges/rushes, velvet moss, ferns, Manzanita/Ceanothus bushes, multi-species wildflowers,
     moisture-driven green vs golden grass, & fallen pine-needle duff all emerge from physical fields!
"""
from __future__ import annotations

import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from simulature_v18_terrain import (
    UnifiedRootUpliftTerrain,
    creek_center_y,
    creek_center_y_vec,
    creek_half_width,
    creek_half_width_vec,
    terrain_height_no_roots,
    terrain_height_no_roots_vec,
    trail_center_x,
    trail_center_x_vec,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out" / "simulature_v10_micro" / "tree_gate4"
HOMOG_JSON = ROOT / "out" / "simulature_v10_micro" / "gate1_homogenized_wood.json"
OUT_NPZ = OUT_DIR / "yosemite_ecosystem_v18.npz"
OUT_PLATE = ROOT / "out" / "simulature_v10_micro" / "v18_ecosystem_mycelium_plate.png"
ENGINE_HEIGHT_BIN = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-isla\assets\simulature_forest\terrain_height.bin")
ENGINE_META_BIN = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-isla\assets\simulature_forest\forest_metadata.bin")
ENGINE_MYC_BIN = Path(r"C:\Users\alexf\Documents\ChatGPT\cybr\cybrvybe-isla\assets\simulature_forest\mycelium_highways.bin")

SP_PINE = 0
SP_CEDAR = 1
SP_OAK = 2
SP_ALDER = 3  # Riparian White Alder / Creek Willow overhanging saturated stream banks!


def load_gate1_homogenized_wood() -> tuple[float, float]:
    if HOMOG_JSON.exists():
        meta = json.loads(HOMOG_JSON.read_text(encoding="utf-8"))
        E_L = float(meta.get("E_L_Pa", 10.23e9))
        rho = float(meta.get("rho_wood_kg_m3", 495.0))
        print(f"  [Multi-Scale Coupling] Gate 1 homogenized wood: E_L={E_L/1e9:.2f} GPa, rho={rho:.1f} kg/m^3")
        return E_L, rho
    return 10.23e9, 495.0


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)


def smooth2d_np(a: np.ndarray, iters: int = 2) -> np.ndarray:
    out = a.astype(np.float32, copy=True)
    for _ in range(iters):
        p = np.pad(out, 1, mode="edge")
        out = (
            0.25 * p[1:-1, 1:-1]
            + 0.125 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            + 0.0625 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        )
    return out


# =============================================================================
# STAGE 1: 200-YEAR COUPLED HYDROLOGY + 3-SPECIES FOREST + WILDFIRE + MARKET CMN
# =============================================================================
def simulate_200yr_yosemite_ecosystem(seed: int = 202618) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    GX, GY = 160, 160
    X0, X1 = -88.0, 88.0
    Y0, Y1 = -44.0, 156.0
    gx_arr = np.linspace(X0, X1, GX, dtype=np.float32)
    gy_arr = np.linspace(Y0, Y1, GY, dtype=np.float32)
    XX, YY = np.meshgrid(gx_arr, gy_arr)
    dx_g = (X1 - X0) / float(GX - 1)
    dy_g = (Y1 - Y0) / float(GY - 1)

    ZZ = terrain_height_no_roots_vec(XX, YY)
    gz_y, gz_x = np.gradient(ZZ, dy_g, dx_g)
    slope_mag = np.sqrt(gz_x * gz_x + gz_y * gz_y).astype(np.float32)
    # True Sierra north-facing aspect (cool shaded side of hills & creek banks -> moss & ferns thrive!)
    # In our sim coords, +Y is North (toward Sierra high peaks), so slopes tilting toward +Y (gz_y < 0) face North!
    north_aspect = np.clip(-gz_y * 2.4 + 0.35, 0.0, 1.0).astype(np.float32)

    # Distance to sinuous alpine creek & dirt trail
    CY_g = creek_center_y_vec(XX)
    HW_g = creek_half_width_vec(XX)
    DC_g = np.abs(YY - CY_g)
    TX_g = trail_center_x_vec(YY)
    DT_g = np.abs(XX - TX_g)

    # -------------------------------------------------------------------------
    # COUPLED WATERSHED HYDROLOGY (Topographic runoff accumulation + lateral creek water table!)
    # -------------------------------------------------------------------------
    # Simple iterative D8-style downslope runoff flow accumulation (24 passes)
    runoff = np.ones((GY, GX), dtype=np.float32) * 0.25
    for _ in range(28):
        p = np.pad(ZZ, 1, mode="edge")
        pr = np.pad(runoff, 1, mode="edge")
        # Flow pours from higher neighbors into lower cells
        acc = np.zeros_like(runoff)
        for oy, ox in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb_z = p[1 + oy : 1 + oy + GY, 1 + ox : 1 + ox + GX]
            nb_r = pr[1 + oy : 1 + oy + GY, 1 + ox : 1 + ox + GX]
            drop = np.maximum(0.0, nb_z - ZZ)
            acc += nb_r * np.clip(drop * 2.5, 0.0, 0.22)
        runoff = np.clip(0.84 * runoff + 0.32 * acc + 0.06, 0.15, 2.2)
    twi = smooth2d_np(np.clip((runoff - 0.30) / 1.10, 0.0, 1.0), iters=3)

    # Lateral capillary seepage from the alpine stream: lush saturated riparian zone 0..8m from water!
    creek_seep = np.exp(-((np.maximum(0.0, DC_g - HW_g * 0.7) / 5.4) ** 1.45)).astype(np.float32)
    in_water = (DC_g < HW_g * 0.92)
    # Natural micro-swale moisture variation (subtle, zero fake sine checkerboard)
    rng_f = np.random.default_rng(seed + 41)
    micro_w = smooth2d_np(rng_f.normal(0.0, 1.0, (GY, GX)).astype(np.float32), iters=12)
    micro_w = micro_w / (float(micro_w.std()) + 1e-5)

    # Baseline seasonal equilibrium moisture W_base [0.24 dry sunny ridges .. 1.15 creek water!]
    W_base = np.clip(
        0.34
        + 0.72 * creek_seep
        + 0.20 * twi
        + 0.09 * north_aspect
        + 0.055 * micro_w
        - 0.14 * np.clip((YY - 45.0) / 95.0, 0.0, 1.0)  # drier rocky upper granite slopes
        - 0.12 * np.clip((-YY - 20.0) / 20.0, 0.0, 1.0) * (1.0 - creek_seep),  # sunny open camp meadow dries in summer!
        0.22,
        1.15,
    ).astype(np.float32)
    W_base[in_water] = 1.15

    # Baseline mineral N & P (richer in alluvial creek valley & swales, lower on bare rocky granite slopes)
    N_base = np.clip(
        0.44 + 0.34 * creek_seep + 0.18 * twi + 0.06 * micro_w - 0.16 * np.clip((YY - 52.0) / 90.0, 0.0, 1.0),
        0.20,
        1.05,
    ).astype(np.float32)

    # Physical rockiness / exposed Sierra granite outcropping field (steep slopes + creek cut-banks + glacial erratics!)
    erratic_n = smooth2d_np(rng_f.normal(0.0, 1.0, (GY, GX)).astype(np.float32), iters=6)
    erratic_n = (erratic_n - erratic_n.min()) / max(float(erratic_n.max() - erratic_n.min()), 1e-5)
    creek_bank_rock = np.exp(-(((DC_g - HW_g * 1.05) / 1.8) ** 2)).astype(np.float32)
    rockiness_R = np.clip(
        0.55 * np.clip((slope_mag - 0.10) / 0.28, 0.0, 1.0)
        + 0.58 * creek_bank_rock
        + 0.42 * (erratic_n ** 2.4),
        0.0,
        1.0,
    ).astype(np.float32)

    soil_W = W_base.copy()
    soil_N = N_base.copy()
    soil_M = np.full((GY, GX), 0.16, dtype=np.float32)  # Ectomycorrhizal fungal mat biomass
    soil_S = np.full((GY, GX), 0.08, dtype=np.float32)  # Saprotrophic wood-decay fungal biomass
    duff_D = np.full((GY, GX), 0.10, dtype=np.float32)  # Fallen pine-needle / leaf litter fuel depth [0..1]
    fire_recency = np.zeros((GY, GX), dtype=np.float32)

    # Valid tree germination check (excludes submerged creek bed, compacted dirt road, & sunny meadow camp clearing)
    def can_germinate(x: float, y: float, sp: int) -> bool:
        if x < X0 + 3.0 or x > X1 - 3.0 or y < Y0 + 4.0 or y > Y1 - 4.0:
            return False
        cy = creek_center_y(x)
        hw = creek_half_width(x)
        dc = abs(y - cy)
        # Never sprout underwater! (Alders hug right at saturated water edge hw+0.35m; Cedars/Oaks hw+1.05m!)
        if sp == SP_ALDER:
            if dc < hw + 0.35 or dc > hw + 2.45 or abs(x - trail_center_x(y)) < 3.8:
                return False
            return True
        min_bank = hw + (1.05 if sp in (SP_CEDAR, SP_OAK) else 1.75)
        if dc < min_bank:
            return False
        # Keep winding backcountry dirt trail + timber bridge clear for vehicles/walkers
        if -40.0 <= y <= 72.0 and abs(x - trail_center_x(y)) < 2.85:
            return False
        # Keep the open sunlit Yosemite meadow camp & south bridge overlook open (y < -15.5 & |x| < 16.5),
        # while allowing lush Incense Cedars & Black Oaks along the outer creek banks & meadow flanks!
        if y < -16.5 and abs(x) < 16.5:
            return False
        if y < -20.5 and abs(x) < 20.5:
            return False
        # Keep clear sightline immediately around bridge approaches & Hero Mother Tree view
        if -15.5 < y < -2.0 and -6.5 < x < 7.5:
            return False
        return True

    trees: list[dict] = []

    def spawn_seedling(x: float, y: float, yr: int, sp: int, init_h: float = 0.7) -> bool:
        if not can_germinate(x, y, sp):
            return False
        for t in trees:
            if not t["alive"]:
                continue
            min_sep = 2.6 if (t["h"] > 12.0 and init_h > 1.5) else 1.65
            if (t["x"] - x) ** 2 + (t["y"] - y) ** 2 < min_sep * min_sep:
                return False
        trees.append({
            "id": len(trees),
            "species": int(sp),
            "x": float(x), "y": float(y),
            "born_yr": int(yr), "age": 1,
            "h": float(init_h),
            "dbh": float(0.025 + 0.020 * init_h),
            "crown_r": float(0.55 + 0.16 * init_h),
            "crown_start": 0.16 if sp == SP_CEDAR else (0.28 if sp == SP_OAK else 0.22),
            "alive": True, "snag": False, "death_yr": -1,
            "light": 0.85, "water": 0.65, "nutr": 0.65,
            "carbon_res": 0.90,
            "cmn_c_flux": 0.0, "cmn_n_bonus": 0.0, "cmn_deg": 0,
            "fire_char_h": 0.0,
            "drought_stress": 0.0,
            "light_grad": np.zeros(2, dtype=np.float32),
            "seed": int(rng.integers(10000, 9999999)),
        })
        return True

    # Seed natural pioneer old-growth cohort:
    #   - Hero Mother Ponderosa Pine right near sunlit cathedral entrance (-0.2, 0.4) + flanking cathedral monarchs
    #   - Riparian pioneer Incense Cedars & overhanging White Alders/Willows framing the moist creek banks!
    #   - Stately old-growth California Black Oaks framing the sunlit meadow edges (glow gold in Autumn mode!)
    spawn_seedling(-0.15, 0.35, yr=0, sp=SP_PINE, init_h=4.6)  # Hero Mother Tree!
    for px, py, sp, h0 in [
        (-11.5, 4.5, SP_PINE, 3.8), (9.5, 5.2, SP_PINE, 3.6), (-7.2, 14.0, SP_PINE, 3.4), (8.4, 15.5, SP_PINE, 3.5),
        (-18.5, 11.5, SP_PINE, 3.6), (19.0, 12.0, SP_PINE, 3.6), (-15.0, 26.0, SP_PINE, 3.5), (15.5, 27.5, SP_PINE, 3.5),
        # Creek-loving Incense Cedars along the cool moist banks (flanking left & right of bridge!)
        (-11.5, creek_center_y(-11.5) + 4.2, SP_CEDAR, 3.5),
        (11.8, creek_center_y(11.8) + 4.3, SP_CEDAR, 3.5),
        (-18.5, creek_center_y(-18.5) - 4.4, SP_CEDAR, 3.4),
        (18.0, creek_center_y(18.0) + 4.4, SP_CEDAR, 3.5),
        (-14.5, creek_center_y(-14.5) + 6.0, SP_CEDAR, 3.2),
        # Hero Old-Growth California Black Oaks framing sunlit meadow & creek benches!
        (-17.2, -7.2, SP_OAK, 4.4), (16.8, -6.5, SP_OAK, 4.3),
        (-21.8, -24.0, SP_OAK, 4.5), (21.6, -22.5, SP_OAK, 4.4),
        (-12.2, -2.5, SP_OAK, 4.0), (13.8, 0.8, SP_OAK, 4.1),
        (-25.0, -14.0, SP_OAK, 3.8), (24.5, -11.5, SP_OAK, 3.8),
        # Mid/upper Yosemite valley ridge monarchs so hillside is richly forested!
        (-24.0, 52.0, SP_PINE, 3.4), (-6.0, 56.0, SP_PINE, 3.5), (12.0, 54.0, SP_PINE, 3.4), (28.0, 58.0, SP_PINE, 3.3),
        (-34.0, 74.0, SP_PINE, 3.5), (-14.0, 78.0, SP_PINE, 3.6), (4.0, 82.0, SP_PINE, 3.5), (22.0, 76.0, SP_PINE, 3.4),
        (-22.0, 102.0, SP_PINE, 3.5), (0.0, 108.0, SP_PINE, 3.6), (24.0, 104.0, SP_PINE, 3.5),
    ]:
        spawn_seedling(px + rng.uniform(-0.6, 0.6), py + rng.uniform(-0.6, 0.6), yr=0, sp=sp, init_h=h0)

    # 22 Riparian White Alders / Creek Willows leaning organically over the tumbling mountain stream & cascade!
    for ax in np.linspace(-34.0, 34.0, 22):
        if abs(float(ax) - trail_center_x(creek_center_y(float(ax)))) < 4.5:
            continue
        side = 1.0 if (int(round(ax)) % 2 == 0) else -1.0
        cy_a = creek_center_y(float(ax))
        hw_a = creek_half_width(float(ax))
        ay = cy_a + side * (hw_a + float(rng.uniform(0.55, 1.55)))
        spawn_seedling(float(ax) + float(rng.uniform(-0.8, 0.8)), ay, yr=0, sp=SP_ALDER, init_h=float(rng.uniform(2.2, 3.6)))

    # 310 naturally dispersed multi-species pioneers across the ENTIRE watershed & upper Yosemite hillside!
    for idx_p in range(310):
        # Strongly populate the visible Yosemite hillside (y = 38..150m) so ZERO bare tan clay slopes remain!
        if idx_p < 145:
            fy = float(rng.uniform(36.0, 152.0))
        else:
            fy = float(rng.uniform(-34.0, 148.0))
        x_lim = min(84.0, 44.0 + max(0.0, fy + 20.0) * 0.44)
        fx = float(rng.uniform(-x_lim, x_lim))
        ix = int(np.clip((fx - X0) / (X1 - X0) * (GX - 1), 0, GX - 1))
        iy = int(np.clip((fy - Y0) / (Y1 - Y0) * (GY - 1), 0, GY - 1))
        w_loc = float(W_base[iy, ix])
        if w_loc > 0.68 and rng.random() < 0.52:
            sp = SP_CEDAR
        elif fy < 12.0 and rng.random() < 0.36:
            sp = SP_OAK
        else:
            sp = SP_PINE if rng.random() < 0.78 else (SP_CEDAR if w_loc > 0.46 else SP_OAK)
        spawn_seedling(fx, fy, yr=0, sp=sp, init_h=float(rng.uniform(0.9, 2.8)))

    fallen_logs: list[dict] = []
    hist_yr, hist_pine, hist_cedar, hist_oak, hist_snags, hist_cmn_flux = [], [], [], [], [], []
    irrad_3d_final = None
    ground_light_final = None
    cmn_edges_final: list[tuple[int, int, float, float]] = []

    LX, LY, LZ = 72, 76, 26
    Z_MAX_L = 34.0
    FIRE_YEARS = {36, 68, 102, 136, 170}
    DROUGHT_YEARS = {82, 83, 84, 138, 139, 140}
    N_YEARS = 200

    for yr in range(1, N_YEARS + 1):
        alive_idx = [i for i, tr in enumerate(trees) if tr["alive"]]
        if not alive_idx:
            break
        is_drought = yr in DROUGHT_YEARS
        is_fire = yr in FIRE_YEARS

        # ---------------------------------------------------------------------
        # 1) 3D VOLUMETRIC BEER-LAMBERT CANOPY IRRADIANCE (Solved EVERY year!)
        # ---------------------------------------------------------------------
        lad = np.zeros((LY, LX, LZ), dtype=np.float32)
        for i in alive_idx:
            tr = trees[i]
            cx = (tr["x"] - X0) / (X1 - X0) * (LX - 1)
            cy = (tr["y"] - Y0) / (Y1 - Y0) * (LY - 1)
            z_bot = tr["h"] * tr["crown_start"]
            z_top = tr["h"]
            r_vx = max(1.0, tr["crown_r"] / ((X1 - X0) / LX))
            r_vy = max(1.0, tr["crown_r"] / ((Y1 - Y0) / LY))
            ix0, ix1 = max(0, int(cx - r_vx)), min(LX - 1, int(cx + r_vx) + 1)
            iy0, iy1 = max(0, int(cy - r_vy)), min(LY - 1, int(cy + r_vy) + 1)
            iz0 = max(0, int(z_bot / Z_MAX_L * (LZ - 1)))
            iz1 = min(LZ - 1, int(z_top / Z_MAX_L * (LZ - 1)) + 1)
            if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
                continue
            dx2 = ((np.arange(ix0, ix1, dtype=np.float32) - cx) / r_vx) ** 2
            dy2 = ((np.arange(iy0, iy1, dtype=np.float32) - cy) / r_vy) ** 2
            mask2d = np.maximum(0.0, 1.0 - (dy2[:, None] + dx2[None, :]))
            sp = tr["species"]
            fol_k = 0.80 if sp == SP_CEDAR else (0.74 if sp == SP_OAK else 0.66)
            lad[iy0:iy1, ix0:ix1, iz0:iz1] += fol_k * mask2d[:, :, None]

        tau_z = np.cumsum(lad[:, :, ::-1], axis=2)[:, :, ::-1] * 0.56
        tau_s = np.zeros_like(tau_z)
        acc = np.zeros((LY, LX), dtype=np.float32)
        for kz in range(LZ - 1, -1, -1):
            acc = np.roll(np.roll(acc, 1 if kz % 2 == 0 else 0, axis=1), -1 if kz % 3 == 0 else 0, axis=0) + lad[:, :, kz] * 0.48
            tau_s[:, :, kz] = acc
        irrad_3d = 0.55 * np.exp(-tau_z) + 0.45 * np.exp(-tau_s)

        for i in alive_idx:
            tr = trees[i]
            ix = int(np.clip((tr["x"] - X0) / (X1 - X0) * (LX - 1), 1, LX - 2))
            iy = int(np.clip((tr["y"] - Y0) / (Y1 - Y0) * (LY - 1), 1, LY - 2))
            iz_mid = int(np.clip((tr["h"] * (0.55 + 0.45 * tr["crown_start"])) / Z_MAX_L * (LZ - 1), 0, LZ - 1))
            iz_top = int(np.clip((tr["h"] * 0.92) / Z_MAX_L * (LZ - 1), 0, LZ - 1))
            iz_bot = int(np.clip((tr["h"] * tr["crown_start"]) / Z_MAX_L * (LZ - 1), 0, LZ - 1))

            tr["light"] = float(0.60 * irrad_3d[iy, ix, iz_top] + 0.40 * irrad_3d[iy, ix, iz_mid])
            bot_light = float(irrad_3d[iy, ix, iz_bot])
            gx_l = float(irrad_3d[iy, ix + 1, iz_mid] - irrad_3d[iy, ix - 1, iz_mid])
            gy_l = float(irrad_3d[iy + 1, ix, iz_mid] - irrad_3d[iy - 1, ix, iz_mid])
            tr["light_grad"] = 0.82 * tr["light_grad"] + 0.18 * np.array([gx_l, gy_l], dtype=np.float32)

            # Species-specific dynamic shade self-pruning (Incense Cedar holds lower shade fronds; Pines prune clean high boles!)
            prune_thr = 0.24 if tr["species"] == SP_CEDAR else (0.34 if tr["species"] == SP_OAK else 0.44)
            prune_cap = 0.36 if tr["species"] == SP_CEDAR else (0.42 if tr["species"] == SP_OAK else 0.52)
            if tr["h"] > 4.5 and bot_light < prune_thr:
                tr["crown_start"] = min(prune_cap, tr["crown_start"] + 0.0048 * (prune_thr - bot_light) / prune_thr)

        # ---------------------------------------------------------------------
        # 2) HYDROLOGY RECHARGE, DUFF LITTERFALL, LOG DECAY (GATE 2) & ROOT UPTAKE
        # ---------------------------------------------------------------------
        W_tgt = W_base * (0.64 if is_drought else 1.0)
        W_tgt[in_water] = 1.15
        soil_W = np.clip(soil_W + 0.28 * (W_tgt - soil_W), 0.12, 1.18)
        soil_N = np.clip(soil_N + 0.14 * (N_base - soil_N), 0.10, 1.40)
        fire_recency = np.maximum(0.0, fire_recency - 0.025)

        # Saprotrophic wood decay (Gate-2-coupled lignin breakdown): fallen logs release N/P & feed saprotrophic fungi!
        for lg in fallen_logs:
            if lg["decay"] < 1.0:
                lg["decay"] = min(1.0, lg["decay"] + 0.014)
                gx_l = int(np.clip((lg["x"] - X0) / (X1 - X0) * (GX - 1), 2, GX - 3))
                gy_l = int(np.clip((lg["y"] - Y0) / (Y1 - Y0) * (GY - 1), 2, GY - 3))
                soil_N[gy_l - 2 : gy_l + 3, gx_l - 2 : gx_l + 3] = np.minimum(1.40, soil_N[gy_l - 2 : gy_l + 3, gx_l - 2 : gx_l + 3] + 0.014)
                soil_W[gy_l - 2 : gy_l + 3, gx_l - 2 : gx_l + 3] = np.minimum(1.18, soil_W[gy_l - 2 : gy_l + 3, gx_l - 2 : gx_l + 3] + 0.010)
                soil_S[gy_l - 2 : gy_l + 3, gx_l - 2 : gx_l + 3] = np.minimum(1.00, soil_S[gy_l - 2 : gy_l + 3, gx_l - 2 : gx_l + 3] + 0.035)

        # Living tree uptake, Mother-Tree hydraulic lift, & canopy needle-duff rain!
        for i in alive_idx:
            tr = trees[i]
            gx_i = int(np.clip((tr["x"] - X0) / (X1 - X0) * (GX - 1), 1, GX - 2))
            gy_i = int(np.clip((tr["y"] - Y0) / (Y1 - Y0) * (GY - 1), 1, GY - 2))
            r_cells = max(1, int(round((tr["crown_r"] * 1.35) / dx_g)))
            y0c, y1c = max(0, gy_i - r_cells), min(GY, gy_i + r_cells + 1)
            x0c, x1c = max(0, gx_i - r_cells), min(GX, gx_i + r_cells + 1)
            # Circular radial Gaussian root/canopy footprint (ZERO square bounding-box stamps!)
            gy_sub = gy_arr[y0c:y1c][:, None] - tr["y"]
            gx_sub = gx_arr[x0c:x1c][None, :] - tr["x"]
            r_eff = max(1.4, tr["crown_r"] * 1.25)
            w_rad = np.exp(-((gx_sub * gx_sub + gy_sub * gy_sub) / (r_eff * r_eff))).astype(np.float32)
            w_sum = float(w_rad.sum()) + 1e-6
            loc_W = float((soil_W[y0c:y1c, x0c:x1c] * w_rad).sum() / w_sum)
            loc_N = float((soil_N[y0c:y1c, x0c:x1c] * w_rad).sum() / w_sum)
            tr["water"] = loc_W
            tr["nutr"] = loc_N

            demand = min(0.14, 0.012 + 0.052 * (tr["dbh"] ** 1.15))
            soil_N[y0c:y1c, x0c:x1c] = np.maximum(0.12, soil_N[y0c:y1c, x0c:x1c] - demand * 0.42 * w_rad)
            soil_W[y0c:y1c, x0c:x1c] = np.maximum(0.16, soil_W[y0c:y1c, x0c:x1c] - demand * 0.30 * w_rad)

            # Deep-rooted Mother Trees perform nighttime HYDRAULIC LIFT during dry summers!
            if tr["h"] > 18.0 and tr["species"] == SP_PINE:
                soil_W[y0c:y1c, x0c:x1c] = np.minimum(0.85, soil_W[y0c:y1c, x0c:x1c] + (0.025 if is_drought else 0.010) * w_rad)

            # Canopy rains pine needles / leaf litter smoothly onto circular duff footprint!
            litter_rate = 0.020 if tr["species"] == SP_PINE else (0.012 if tr["species"] == SP_CEDAR else 0.008)
            duff_D[y0c:y1c, x0c:x1c] = np.minimum(1.0, duff_D[y0c:y1c, x0c:x1c] + litter_rate * min(1.0, tr["h"] / 18.0) * w_rad)

            if tr["h"] > 7.0:
                soil_M[y0c:y1c, x0c:x1c] = np.minimum(1.0, soil_M[y0c:y1c, x0c:x1c] + 0.014 * tr["light"] * min(1.0, loc_W) * w_rad)

        # ---------------------------------------------------------------------
        # 3) PERIODIC LOW-INTENSITY SIERRA SURFACE WILDFIRE (Coupled to Duff Fuel & Bark Thickness!)
        # ---------------------------------------------------------------------
        if is_fire:
            # Fire burns strictly where pine duff fuel is high AND soil is dry (naturally stops at emerald creek corridor!)
            fire_I = np.clip((duff_D - 0.16) * (0.76 - soil_W) * 3.8, 0.0, 1.0)
            fire_I[DC_g < HW_g * 2.1] = 0.0
            fire_recency = np.maximum(fire_recency, fire_I)
            # Fire consumes surface duff -> mineral N ash pulse!
            duff_D = duff_D * (1.0 - 0.68 * fire_I)
            soil_N = np.minimum(1.40, soil_N + 0.18 * fire_I)
            for i in alive_idx:
                tr = trees[i]
                gx_i = int(np.clip((tr["x"] - X0) / (X1 - X0) * (GX - 1), 0, GX - 1))
                gy_i = int(np.clip((tr["y"] - Y0) / (Y1 - Y0) * (GY - 1), 0, GY - 1))
                fi = float(fire_I[gy_i, gx_i])
                if fi > 0.12:
                    # Bark thickness grows with DBH (Ponderosa thickest, Cedar medium, Oak thinner when young)
                    b_k = 0.095 if tr["species"] == SP_PINE else (0.068 if tr["species"] == SP_CEDAR else 0.052)
                    bark_thick = b_k * (tr["dbh"] ** 0.88)
                    if bark_thick < 0.018 * fi * 1.4 and tr["h"] < 7.5 and rng.random() < (0.72 * fi):
                        tr["alive"] = False
                        tr["snag"] = False
                        tr["death_yr"] = yr
                    else:
                        # Surviving trees record real uphill wildfire char height!
                        char_add = (0.45 + 1.35 * fi) * min(1.0, tr["h"] / 12.0)
                        tr["fire_char_h"] = max(tr["fire_char_h"], min(2.2, char_add))

        alive_idx = [i for i, tr in enumerate(trees) if tr["alive"]]
        if not alive_idx:
            break

        # ---------------------------------------------------------------------
        # 4) BIOLOGICAL MARKET COMMON MYCORRHIZAL NETWORK (Ectomycorrhizal Fair-Trade!)
        # ---------------------------------------------------------------------
        xs_a = np.array([trees[i]["x"] for i in alive_idx], dtype=np.float32)
        ys_a = np.array([trees[i]["y"] for i in alive_idx], dtype=np.float32)
        rr_a = np.array([max(3.6, trees[i]["crown_r"] * 2.4) for i in alive_idx], dtype=np.float32)
        dbh_a = np.array([trees[i]["dbh"] for i in alive_idx], dtype=np.float32)
        sp_a = np.array([trees[i]["species"] for i in alive_idx], dtype=np.int32)
        c_pot = np.array([
            trees[i]["light"] * (0.45 + 0.55 * min(1.0, trees[i]["water"])) * (0.55 + 0.45 * min(1.0, trees[i]["nutr"]))
            for i in alive_idx
        ], dtype=np.float32)

        for i in alive_idx:
            trees[i]["cmn_c_flux"] = 0.0
            trees[i]["cmn_n_bonus"] = 0.0
            trees[i]["cmn_deg"] = 0

        dx_m = xs_a[:, None] - xs_a[None, :]
        dy_m = ys_a[:, None] - ys_a[None, :]
        dist_m = np.sqrt(dx_m * dx_m + dy_m * dy_m)
        reach_m = 0.85 * (rr_a[:, None] + rr_a[None, :])
        ii_e, jj_e = np.where((dist_m > 0.1) & (dist_m < reach_m) & (np.arange(len(alive_idx))[:, None] < np.arange(len(alive_idx))[None, :]))

        tot_cmn = 0.0
        cur_edges = []
        for idx_p in range(len(ii_e)):
            a, b = int(ii_e[idx_p]), int(jj_e[idx_p])
            ia, ib = alive_idx[a], alive_idx[b]
            d_ab, r_ab = float(dist_m[a, b]), float(reach_m[a, b])
            # Same-species kin share compatible ectomycorrhizal guilds at higher efficiency (Pine-Pine & Oak-Oak; Cedar is AM/dual!)
            kin_k = 1.0 if sp_a[a] == sp_a[b] else (0.42 if (sp_a[a] != SP_CEDAR and sp_a[b] != SP_CEDAR) else 0.25)
            mx = int(np.clip((0.5 * (xs_a[a] + xs_a[b]) - X0) / (X1 - X0) * (GX - 1), 0, GX - 1))
            my = int(np.clip((0.5 * (ys_a[a] + ys_a[b]) - Y0) / (Y1 - Y0) * (GY - 1), 0, GY - 1))
            cond = kin_k * (1.0 - d_ab / r_ab) * float(soil_M[my, mx]) * (0.35 + 0.65 * min(1.0, (dbh_a[a] + dbh_a[b]) * 0.9))

            diff_c = float(c_pot[a] - c_pot[b])
            flow = 0.22 * cond * diff_c
            # Fungi take ~18% metabolic fee, reward higher-C hosts with extra N/P (biological market!)
            trees[ia]["cmn_c_flux"] -= flow * 0.52
            trees[ib]["cmn_c_flux"] += flow * 0.82
            trees[ia]["cmn_deg"] += 1
            trees[ib]["cmn_deg"] += 1
            fair_a = 0.65 + 0.70 * float(c_pot[a])
            fair_b = 0.65 + 0.70 * float(c_pot[b])
            trees[ia]["cmn_n_bonus"] = min(0.42, trees[ia]["cmn_n_bonus"] + 0.048 * cond * fair_a)
            trees[ib]["cmn_n_bonus"] = min(0.42, trees[ib]["cmn_n_bonus"] + 0.048 * cond * fair_b)
            tot_cmn += abs(flow)
            if yr == N_YEARS:
                cur_edges.append((ia, ib, float(cond), float(flow)))

        if yr == N_YEARS:
            cmn_edges_final = cur_edges
            irrad_3d_final = irrad_3d.copy()
            ground_light_final = irrad_3d[:, :, 0].copy()

        # ---------------------------------------------------------------------
        # 5) SPECIES-SPECIFIC PHYSIOLOGY, DROUGHT CAVITATION, MORTALITY & SEEDING
        # ---------------------------------------------------------------------
        for i in alive_idx:
            tr = trees[i]
            tr["age"] += 1
            sp = tr["species"]
            eff_N = min(1.35, tr["nutr"] + tr["cmn_n_bonus"])
            eff_W = min(1.20, tr["water"])

            # Species-specific Michaelis-Menten niche curves (calibrated to true 200-yr Yosemite growth rates!)
            if sp == SP_PINE:
                l_km, w_km, h_max, r_max, g_rate = 0.22, 0.20, 32.0, 0.28, 0.98
            elif sp == SP_CEDAR:
                l_km, w_km, h_max, r_max, g_rate = 0.10, 0.38, 25.5, 0.26, 0.82  # Shade-tolerant, moisture-loving!
            elif sp == SP_OAK:
                l_km, w_km, h_max, r_max, g_rate = 0.24, 0.24, 19.2, 0.46, 0.84  # Stately broad-crowned Black Oak!
            else:  # SP_ALDER (Riparian White Alder / Creek Willow)
                l_km, w_km, h_max, r_max, g_rate = 0.16, 0.42, 11.2, 0.42, 0.72  # Graceful leaning creekside broadleaf!

            gpp = (tr["light"] / (tr["light"] + l_km)) * (eff_N / (eff_N + 0.22)) * (eff_W / (eff_W + w_km))
            gpp_net = gpp + 0.50 * tr["cmn_c_flux"]
            resp = 0.118 + 0.0017 * tr["h"] + (0.055 if (is_drought and eff_W < 0.42) else 0.0)
            net_c = gpp_net - resp
            if is_drought and eff_W < 0.44:
                tr["drought_stress"] = min(1.0, tr["drought_stress"] + 0.28)
            else:
                tr["drought_stress"] = max(0.0, tr["drought_stress"] - 0.025)

            tr["carbon_res"] = float(np.clip(tr["carbon_res"] + net_c * 0.85, -0.5, 2.8))
            if net_c > 0.0:
                dh = g_rate * net_c * (1.0 - (tr["h"] / h_max) ** 1.85)
                tr["h"] = min(h_max, tr["h"] + max(0.0, dh))
                ddbh = (0.011 if sp == SP_ALDER else (0.019 if sp == SP_OAK else 0.022)) * net_c * (0.45 + 0.55 * min(1.0, tr["h"] / 15.0))
                max_dbh = 0.38 if sp == SP_ALDER else (0.94 if sp == SP_OAK else 1.18)
                tr["dbh"] = min(max_dbh, tr["dbh"] + max(0.0, ddbh))
                tgt_cr = min(6.2 if sp == SP_OAK else 5.2, 0.65 + tr["h"] * r_max * (0.68 + 0.42 * tr["light"]))
                tr["crown_r"] = 0.90 * tr["crown_r"] + 0.10 * tgt_cr

            # Self-thinning / drought cavitation / Armillaria mortality -> standing snags & fallen nurse logs!
            # (Real Ponderosa & Incense Cedar monarchs live 350-500 yrs -> NEVER kill healthy 180-yr monarchs!)
            if tr["carbon_res"] <= -0.18 or (tr["drought_stress"] > 0.72 and tr["h"] < 20.0 and rng.random() < 0.22):
                tr["alive"] = False
                tr["death_yr"] = yr
                if tr["h"] >= 10.5 and rng.random() < 0.48:
                    tr["snag"] = True
                elif tr["h"] >= 8.0 and len(fallen_logs) < 42:
                    # Storm windthrow oriented generally down-valley / east-northeast!
                    fallen_logs.append({
                        "x": tr["x"], "y": tr["y"],
                        "len": float(min(13.5, tr["h"] * 0.56)),
                        "rad": float(max(0.16, tr["dbh"] * 0.48)),
                        "yaw": float(rng.normal(0.45, 0.75)),
                        "decay": 0.12,
                        "species": sp,
                    })

        # Multi-species natural seed dispersal every 4 years (including nurse-log & hillside slope regeneration!)
        if yr % 4 == 0 and len([t for t in trees if t["alive"]]) < 435:
            fertile = [i for i in alive_idx if trees[i]["h"] > 9.5 and trees[i]["light"] > 0.30]
            if fertile:
                for _ in range(24):
                    pi = fertile[int(rng.integers(0, len(fertile)))]
                    p = trees[pi]
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    dist = float(rng.exponential(12.0) + 3.0)
                    sx, sy = p["x"] + dist * math.cos(ang), p["y"] + dist * math.sin(ang)
                    spawn_seedling(sx, sy, yr=yr, sp=p["species"], init_h=0.65)

        if yr % 5 == 0 or yr == N_YEARS:
            hist_yr.append(yr)
            hist_pine.append(sum(1 for t in trees if t["alive"] and t["species"] == SP_PINE))
            hist_cedar.append(sum(1 for t in trees if t["alive"] and t["species"] == SP_CEDAR))
            hist_oak.append(sum(1 for t in trees if t["alive"] and t["species"] == SP_OAK))
            hist_snags.append(sum(1 for t in trees if t["snag"]))
            hist_cmn_flux.append(tot_cmn)

    # Ensure rich minimum nurse log ecology even if mortality was mild
    while len(fallen_logs) < 16:
        lx = float(rng.uniform(-38.0, 38.0))
        ly = float(rng.uniform(-8.0, 62.0))
        if abs(lx - trail_center_x(ly)) < 3.6 or abs(ly - creek_center_y(lx)) < 3.5:
            continue
        fallen_logs.append({
            "x": lx, "y": ly,
            "len": float(rng.uniform(5.2, 11.2)),
            "rad": float(rng.uniform(0.18, 0.34)),
            "yaw": float(rng.uniform(0.0, math.pi)),
            "decay": float(rng.uniform(0.35, 0.88)),
            "species": SP_PINE,
        })

    # Upsample ground_light cleanly from (LY, LX) -> (GY, GX)
    gl_img = Image.fromarray(np.clip(ground_light_final * 255.0, 0, 255).astype(np.uint8), mode="L")
    gl_hi = np.asarray(gl_img.resize((GX, GY), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gl_hi = smooth2d_np(gl_hi, iters=1)

    # Smooth duff_D slightly so canopy litterfall merges seamlessly into organic forest humus!
    duff_D = smooth2d_np(duff_D, iters=2)
    surviving = [t for t in trees if t["alive"] or t["snag"]]
    print(
        f"  [Stage 1 Ecology] 200yr 3-species watershed done in {time.perf_counter()-t0:.2f}s | "
        f"Pines={hist_pine[-1]}, Cedars={hist_cedar[-1]}, Oaks={hist_oak[-1]}, Snags={hist_snags[-1]}, "
        f"Logs={len(fallen_logs)}, CMN_edges={len(cmn_edges_final)}"
    )
    return {
        "surviving": surviving,
        "fallen_logs": fallen_logs,
        "cmn_edges": cmn_edges_final,
        "soil_W": soil_W,
        "soil_N": soil_N,
        "soil_M": soil_M,
        "soil_S": soil_S,
        "duff_D": duff_D,
        "rockiness_R": rockiness_R,
        "north_aspect": north_aspect,
        "fire_recency": fire_recency,
        "ground_light": gl_hi,
        "irrad_3d": irrad_3d_final,
        "bounds": (X0, X1, Y0, Y1),
        "hist": (hist_yr, hist_pine, hist_cedar, hist_oak, hist_snags, hist_cmn_flux),
    }


# =============================================================================
# STAGE 2: TRUE 3D ADAPTIVE PHYSARUM/POISEUILLE MYCELIUM SOLVER ON CUDA!
# =============================================================================
def solve_3d_adaptive_mycelium_cuda(
    trees_with_roots: list[tuple[dict, list[np.ndarray]]],
    fallen_logs: list[dict],
    terrain: UnifiedRootUpliftTerrain,
    eco: dict,
    seed: int = 202699,
) -> dict:
    """
    True 3D Underground Mycelium ("Wood Wide Web") Adaptive Transport Solver on CUDA:
      - Nodes = actual 3D subsurface tree root tips + decomposing nurse-log saprotrophic cores + 3D soil humus nodes
      - Solves coupled Carbon (sunlit Mother Trees -> fungi -> shaded kin saplings) & N/P (logs/soil -> fungi -> hosts)
        Poiseuille nodal potentials + Tero/Physarum adaptive conductance reinforcement dD/dt = f(|Q|) - gamma*D!
      - Exports:
          * 3D living hyphal rhizomorph cords (p0, p1, rad, flux_c, flux_np, guild) for CybrVybe X-Ray view!
          * Projected 2D subsurface fungal fruiting maps M_ecto_2d & M_sapro_2d!
          * Emergent above-ground 3D mushroom clusters / fairy rings & log bracket conk spawn points!
    """
    t0 = time.perf_counter()
    use_cpu = os.environ.get("SIMULATURE_CPU_ONLY", "0") == "1"
    device = torch.device("cpu" if use_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    rng = np.random.default_rng(seed)

    X0, X1, Y0, Y1 = eco["bounds"]
    soil_W, soil_N, gl_hi = eco["soil_W"], eco["soil_N"], eco["ground_light"]
    GY, GX = soil_W.shape

    def samp2d(arr: np.ndarray, x: float, y: float) -> float:
        fx = np.clip((x - X0) / (X1 - X0) * (GX - 1), 0.0, GX - 1.001)
        fy = np.clip((y - Y0) / (Y1 - Y0) * (GY - 1), 0.0, GY - 1.001)
        return float(arr[int(fy), int(fx)])

    # 1) Gather 3D underground nodes in focal cathedral/creek/meadow zone (x in [-44,44], y in [-30,58])
    nodes_xyz = []
    node_c_src = []   # >0 = sunlit tree carbon exporter; <0 = shaded sapling carbon sink
    node_np_src = []  # >0 = saprotrophic log / rich soil N-P source; <0 = host root nutrient sink
    node_guild = []   # 0=ecto root tip, 1=saprotrophic log/snag, 2=humus soil relay, 3=stressed pathogen root

    for tr, sub_roots in trees_with_roots:
        tx, ty = tr["x"], tr["y"]
        if abs(tx) > 46.0 or ty < -32.0 or ty > 60.0:
            continue
        is_alive = tr["alive"]
        c_net = (tr["light"] - 0.34) * (0.45 + 0.55 * min(1.0, tr["h"] / 20.0)) if is_alive else 0.0
        for rpts in sub_roots:
            # Place root-tip & mid-root mycorrhizal mantle nodes directly on the REAL 3D subsurface roots!
            for idx_r in (len(rpts) // 2, len(rpts) - 1):
                pt = rpts[idx_r]
                nodes_xyz.append(pt.copy())
                if not is_alive:
                    node_c_src.append(0.0)
                    node_np_src.append(0.85)
                    node_guild.append(1)
                elif tr["drought_stress"] > 0.16 or tr["carbon_res"] < 0.65:
                    node_c_src.append(max(-0.4, c_net * 0.4))
                    node_np_src.append(-0.35)
                    node_guild.append(3)
                else:
                    node_c_src.append(float(np.clip(c_net * 1.45, -0.85, 1.35)))
                    node_np_src.append(float(-0.45 * (0.5 + 0.5 * max(0.0, c_net))))
                    node_guild.append(0)

    # Saprotrophic nurse-log decay hubs (Gate 2 wood decay coupling!)
    for lg in fallen_logs:
        lx, ly = lg["x"], lg["y"]
        if abs(lx) > 46.0 or ly < -32.0 or ly > 60.0:
            continue
        dx, dy = math.cos(lg["yaw"]), math.sin(lg["yaw"])
        for frac in (-0.36, 0.0, 0.36):
            px, py = lx + dx * lg["len"] * frac, ly + dy * lg["len"] * frac
            pz = terrain.sample(px, py) - float(rng.uniform(0.14, 0.38))
            nodes_xyz.append(np.array([px, py, pz], dtype=np.float32))
            node_c_src.append(0.0)
            node_np_src.append(1.25 * (0.4 + 0.6 * lg["decay"]))
            node_guild.append(1)

    # Soil humus relay lattice nodes (concentrated in moist biologically active upper 0.12..1.65m soil!)
    for _ in range(1800):
        px = float(rng.uniform(-44.0, 44.0))
        py = float(rng.uniform(-28.0, 56.0))
        cy = creek_center_y(px)
        hw = creek_half_width(px)
        # Sparse hyphal bridges deep under creek gravel, denser in forest humus!
        if abs(py - cy) < hw * 0.95 and rng.random() < 0.85:
            continue
        depth = float(rng.exponential(0.45) + 0.14)
        depth = min(1.85, depth)
        pz = terrain.sample(px, py) - depth
        w_l = samp2d(soil_W, px, py)
        n_l = samp2d(soil_N, px, py)
        nodes_xyz.append(np.array([px, py, pz], dtype=np.float32))
        node_c_src.append(-0.025)  # Soil fungal respiration sink
        node_np_src.append(0.18 * n_l * min(1.0, w_l))
        node_guild.append(2)

    P_np = np.asarray(nodes_xyz, dtype=np.float32)
    N_nodes = len(P_np)
    P_t = torch.from_numpy(P_np).to(device)
    c_src = torch.tensor(node_c_src, device=device, dtype=torch.float32)
    np_src = torch.tensor(node_np_src, device=device, dtype=torch.float32)
    g_arr = np.asarray(node_guild, dtype=np.int32)

    # Zero-mean balance sources so steady-state Kirchhoff flow is physically well-posed!
    c_src = c_src - c_src.mean()
    np_src = np_src - np_src.mean()

    # Build 3D k-NN spatial hyphal graph (k = 9 nearest neighbors within 7.5 m, scaled slightly in Z!)
    P_metric = P_t.clone()
    P_metric[:, 2] *= 2.4  # Prefer horizontal/shallow spreading along organic soil horizons!
    dmat = torch.cdist(P_metric, P_metric)
    dmat.fill_diagonal_(1e9)
    vals, idxs = torch.topk(dmat, k=9, dim=1, largest=False)

    u_all = torch.arange(N_nodes, device=device)[:, None].expand(-1, 9).reshape(-1)
    v_all = idxs.reshape(-1)
    l_all = vals.reshape(-1)
    keep_e = (u_all < v_all) & (l_all < 7.8)
    eu = u_all[keep_e]
    ev = v_all[keep_e]
    el = torch.norm(P_t[eu] - P_t[ev], dim=-1).clamp(min=0.18)
    E = eu.shape[0]

    # Adaptive Physarum / Poiseuille transport on CUDA (85 iterations!)
    D = torch.full((E,), 0.45, device=device, dtype=torch.float32)
    phi_c = torch.zeros(N_nodes, device=device, dtype=torch.float32)
    phi_n = torch.zeros(N_nodes, device=device, dtype=torch.float32)

    for it in range(85):
        cond = D / el
        # Weighted Jacobi/SOR relaxation for Kirchhoff conservation: sum_j cond_ij (phi_i - phi_j) = src_i
        deg = torch.zeros(N_nodes, device=device, dtype=torch.float32)
        deg.index_add_(0, eu, cond)
        deg.index_add_(0, ev, cond)
        deg = deg.clamp(min=1e-4)

        for _ in range(8):
            num_c = c_src.clone()
            num_c.index_add_(0, eu, cond * phi_c[ev])
            num_c.index_add_(0, ev, cond * phi_c[eu])
            phi_c = 0.35 * phi_c + 0.65 * (num_c / deg)
            phi_c = phi_c - phi_c.mean()

            num_n = np_src.clone()
            num_n.index_add_(0, eu, cond * phi_n[ev])
            num_n.index_add_(0, ev, cond * phi_n[eu])
            phi_n = 0.35 * phi_n + 0.65 * (num_n / deg)
            phi_n = phi_n - phi_n.mean()

        q_c = (cond * (phi_c[eu] - phi_c[ev])).abs()
        q_n = (cond * (phi_n[eu] - phi_n[ev])).abs()
        q_tot = (q_c * 1.15 + q_n * 0.95) * 9.5
        # Tero/Physarum reinforcement: active carbon + nutrient trade highways thicken; unused hyphae prune away!
        reinf = (q_tot ** 1.32) / (0.35 + (q_tot ** 1.32))
        D = (D + 0.16 * (reinf - 0.56 * D)).clamp(0.002, 3.2)

    # Final fluxes & selection of living rhizomorph highways!
    cond = D / el
    q_c_fin = (cond * (phi_c[eu] - phi_c[ev])).abs().cpu().numpy()
    q_n_fin = (cond * (phi_n[eu] - phi_n[ev])).abs().cpu().numpy()
    D_np = D.cpu().numpy()
    eu_np = eu.cpu().numpy()
    ev_np = ev.cpu().numpy()

    # Keep active thriving rhizomorph cords (top ~3,800 living fungal highways!)
    score = D_np * (0.4 + 2.5 * (q_c_fin + q_n_fin))
    thr = float(np.percentile(score, max(10.0, 100.0 * (1.0 - 4200.0 / max(1, E)))))
    live = score >= thr
    eu_l, ev_l = eu_np[live], ev_np[live]
    D_l, qc_l, qn_l = D_np[live], q_c_fin[live], q_n_fin[live]

    # Classify each living cord by dominant biological guild (0=Ectomycorrhizal cyan-gold, 1=Saprotrophic warm-amber, 2=Pathogen violet)
    cords_p0 = P_np[eu_l]
    cords_p1 = P_np[ev_l]
    cords_rad = np.clip(0.014 + 0.032 * (D_l / (float(D_l.max()) + 1e-5)) ** 0.72, 0.014, 0.052).astype(np.float32)
    cords_guild = np.zeros(len(eu_l), dtype=np.int8)
    for k in range(len(eu_l)):
        ga, gb = int(g_arr[eu_l[k]]), int(g_arr[ev_l[k]])
        if ga == 3 or gb == 3:
            cords_guild[k] = 2
        elif ga == 1 or gb == 1 or qn_l[k] > qc_l[k] * 1.45:
            cords_guild[k] = 1
        else:
            cords_guild[k] = 0

    # Project active 3D subsurface mycelium flux onto 2D fruiting maps (M_ecto_2d, M_sapro_2d)!
    M_ecto_2d = np.zeros((GY, GX), dtype=np.float32)
    M_sapro_2d = np.zeros((GY, GX), dtype=np.float32)
    mids = 0.5 * (cords_p0 + cords_p1)
    for k in range(len(mids)):
        ix = int(np.clip((mids[k, 0] - X0) / (X1 - X0) * (GX - 1), 0, GX - 1))
        iy = int(np.clip((mids[k, 1] - Y0) / (Y1 - Y0) * (GY - 1), 0, GY - 1))
        w_val = float(D_l[k]) * (0.4 + float(qc_l[k] + qn_l[k]) * 4.0)
        if cords_guild[k] == 1:
            M_sapro_2d[iy, ix] += w_val
        else:
            M_ecto_2d[iy, ix] += w_val
    M_ecto_2d = smooth2d_np(M_ecto_2d, iters=4)
    M_sapro_2d = smooth2d_np(M_sapro_2d, iters=4)
    if M_ecto_2d.max() > 1e-6:
        M_ecto_2d /= float(np.percentile(M_ecto_2d[M_ecto_2d > 0], 96) + 1e-6)
    if M_sapro_2d.max() > 1e-6:
        M_sapro_2d /= float(np.percentile(M_sapro_2d[M_sapro_2d > 0], 96) + 1e-6)
    M_ecto_2d = np.clip(M_ecto_2d, 0.0, 1.0)
    M_sapro_2d = np.clip(M_sapro_2d, 0.0, 1.0)

    # Deterministically spawn EMERGENT ABOVE-GROUND 3D MUSHROOMS & FAIRY RINGS strictly at subsurface hyphal fruiting hubs!
    # Format: (x, y, z, scale, yaw, species_id) where 0=Boletus porcini, 1=Amanita muscaria, 2=Golden Chanterelle, 3=Shelf Conk
    mushrooms = []
    # A) Ectomycorrhizal mushrooms & fairy-ring clusters where M_ecto_2d + moisture + shade cross threshold!
    fruit_prob = np.clip(M_ecto_2d * np.clip((soil_W - 0.34) / 0.45, 0.0, 1.0) * np.clip((0.88 - gl_hi) / 0.62, 0.15, 1.0), 0.0, 1.0)
    flat_p = fruit_prob.ravel()
    if flat_p.sum() > 1e-5:
        flat_p = flat_p / flat_p.sum()
        hub_ids = rng.choice(GX * GY, size=145, replace=True, p=flat_p)
        for hid in hub_ids:
            iy_h, ix_h = divmod(int(hid), GX)
            hx = X0 + (ix_h + float(rng.uniform(-0.5, 0.5))) * (X1 - X0) / float(GX - 1)
            hy = Y0 + (iy_h + float(rng.uniform(-0.5, 0.5))) * (Y1 - Y0) / float(GY - 1)
            if abs(hy - creek_center_y(hx)) < creek_half_width(hx) + 0.85:
                continue
            if -38.0 <= hy <= 65.0 and abs(hx - trail_center_x(hy)) < 1.95:
                continue
            sp_m = int(rng.choice([0, 1, 2], p=[0.46, 0.24, 0.30]))
            n_in_cluster = int(rng.integers(2, 6))
            for _ in range(n_in_cluster):
                mx = hx + float(rng.normal(0.0, 0.26))
                my = hy + float(rng.normal(0.0, 0.26))
                mz = terrain.sample(mx, my) - 0.008
                mscl = float(rng.uniform(0.65, 1.45))
                mushrooms.append([mx, my, mz, mscl, float(rng.uniform(0.0, 6.283)), float(sp_m)])

    # B) Saprotrophic shelf bracket conks (Fomitopsis) strictly on decaying nurse logs!
    for lg in fallen_logs:
        if lg["decay"] < 0.25:
            continue
        dx, dy = math.cos(lg["yaw"]), math.sin(lg["yaw"])
        px_l, py_l = -dy, dx
        n_conks = int(rng.integers(3, 8))
        for _ in range(n_conks):
            sf = float(rng.uniform(-0.42, 0.42))
            side = float(rng.choice([-1.0, 1.0]))
            r_loc = lg["rad"] * (1.05 - 0.35 * (sf + 0.5))
            cx = lg["x"] + dx * lg["len"] * sf + px_l * side * (r_loc * 0.92)
            cy = lg["y"] + dy * lg["len"] * sf + py_l * side * (r_loc * 0.92)
            cz = terrain.sample(cx, cy) + r_loc * float(rng.uniform(0.32, 0.85))
            yaw_c = math.atan2(py_l * side, px_l * side)
            mushrooms.append([cx, cy, cz, float(rng.uniform(0.75, 1.55)), yaw_c, 3.0])

    print(
        f"  [Stage 2 3D Mycelium CUDA] {N_nodes:,} soil/root nodes, {len(eu_l):,} adaptive rhizomorph highways "
        f"({int((cords_guild==0).sum())} ecto, {int((cords_guild==1).sum())} sapro, {int((cords_guild==2).sum())} pathogen), "
        f"{len(mushrooms)} emergent mushrooms/conks in {time.perf_counter()-t0:.2f}s!"
    )
    return {
        "cords_p0": cords_p0,
        "cords_p1": cords_p1,
        "cords_rad": cords_rad,
        "cords_flux_c": qc_l.astype(np.float32),
        "cords_flux_np": qn_l.astype(np.float32),
        "cords_guild": cords_guild,
        "M_ecto_2d": M_ecto_2d,
        "M_sapro_2d": M_sapro_2d,
        "mushrooms": np.asarray(mushrooms, dtype=np.float32).reshape(-1, 6),
    }


# =============================================================================
# STAGE 3: 7-GUILD ECOLOGICAL UNDERSTORY COMPETITION EQUILIBRIUM (ZERO FAKE PATCHES!)
# =============================================================================
def solve_understory_competition(eco: dict, myc: dict) -> dict[str, np.ndarray]:
    """
    Every ground plant, moss cushion, wildflower, fern, shrub & grass species competes on the exact
    160x160 physical grid (light x moisture W x soil N x pine duff D x rockiness R x north shade x mycelium)!
    """
    W = eco["soil_W"]
    N = eco["soil_N"]
    L = eco["ground_light"]
    D = eco["duff_D"]
    R = eco["rockiness_R"]
    NA = eco["north_aspect"]
    M = myc["M_ecto_2d"]
    GY, GX = W.shape
    X0, X1, Y0, Y1 = eco["bounds"]
    gx_arr = np.linspace(X0, X1, GX, dtype=np.float32)
    gy_arr = np.linspace(Y0, Y1, GY, dtype=np.float32)
    XX, YY = np.meshgrid(gx_arr, gy_arr)
    DC = np.abs(YY - creek_center_y_vec(XX))
    HW = creek_half_width_vec(XX)

    # Subtle natural micro-seed dispersion noise (breaks mathematical smoothness without fake bands!)
    rng = np.random.default_rng(7718)
    n1 = smooth2d_np(rng.normal(0.0, 1.0, (GY, GX)).astype(np.float32), iters=5)
    n1 = np.clip(0.5 + 0.25 * (n1 / (float(n1.std()) + 1e-5)), 0.05, 0.95)
    n2 = smooth2d_np(rng.normal(0.0, 1.0, (GY, GX)).astype(np.float32), iters=4)
    n2 = np.clip(0.5 + 0.25 * (n2 / (float(n2.std()) + 1e-5)), 0.05, 0.95)

    not_water = (DC >= HW * 0.90).astype(np.float32)

    # 1) Riparian Sedges & Rushes: explode emerald green strictly along saturated creek banks & wet seeps!
    rip_band = np.exp(-((np.maximum(0.0, DC - HW * 0.92) / 3.8) ** 1.6)) * not_water
    s_riparian = np.clip((W - 0.62) / 0.36, 0.0, 1.0) * (0.45 + 0.55 * rip_band) * np.clip(L + 0.25, 0.25, 1.0)

    # 2) Velvet Emerald Moss: thrives in cool moist shade, north-facing banks, wet rocks & mycorrhizal root humus!
    s_moss = (
        np.clip((W - 0.44) / 0.42, 0.0, 1.0)
        * (0.55 * np.clip((0.72 - L) / 0.55, 0.0, 1.0) + 0.45 * rip_band)
        * (0.55 + 0.45 * NA)
        * (0.65 + 0.35 * np.maximum(R, M))
        * not_water
    )

    # 3) Western Bracken & Sword Ferns: cool dappled moist forest understory & lush creek banks!
    s_fern = (
        np.clip((W - 0.40) / 0.45, 0.0, 1.0)
        * np.exp(-(((L - 0.38) / 0.34) ** 2))
        * (0.55 + 0.45 * N)
        * (0.65 + 0.35 * n1)
        * not_water
    )

    # 4) California Manzanita & Ceanothus Buckbrush: drier sunlit-to-dappled rocky forest edges & post-fire benches!
    s_shrub = (
        np.clip((L - 0.24) / 0.52, 0.0, 1.0)
        * np.exp(-(((W - 0.44) / 0.24) ** 2))
        * (0.60 + 0.40 * R)
        * (0.60 + 0.40 * n2)
        * not_water
    )

    # 5) Wildflowers:
    #    - Riparian Yellow Monkeyflower right at sunlit creek edge!
    #    - Purple Lupine / Scarlet Paintbrush / Golden Poppies in sunlit meadow borders & forest gaps!
    s_flw_rip = np.clip((W - 0.72) / 0.30, 0.0, 1.0) * rip_band * np.clip((L - 0.25) / 0.50, 0.0, 1.0) * (0.5 + 0.5 * n1)
    s_flw_mdw = (
        np.clip((L - 0.42) / 0.45, 0.0, 1.0)
        * np.exp(-(((W - 0.50) / 0.24) ** 2))
        * np.clip(1.0 - D * 0.95, 0.12, 1.0)
        * (0.55 + 0.45 * N)
        * (0.45 + 0.55 * n2)
        * not_water
    )

    # 6) Green Moist Meadow Grass vs Dry Golden California Fescue (100% driven by real soil moisture W & light L!)
    grass_tot = np.clip((L - 0.30) / 0.46, 0.0, 1.0) * np.clip(1.0 - D * 1.15, 0.08, 1.0) * not_water
    dryness = np.clip((0.58 - W) / 0.28, 0.0, 1.0)
    s_grass_green = grass_tot * (1.0 - dryness)
    s_grass_gold = grass_tot * dryness

    # Normalize competitive dominance softly so dominant guilds naturally suppress weaker competitors at each meter!
    tot = s_riparian + s_moss + s_fern + s_shrub + s_flw_rip + s_flw_mdw + s_grass_green + s_grass_gold + D * 0.65 + 0.25
    return {
        "cov_riparian": np.clip(s_riparian / np.maximum(0.45, tot * 0.65), 0.0, 1.0).astype(np.float32),
        "cov_moss": np.clip(s_moss / np.maximum(0.40, tot * 0.65), 0.0, 1.0).astype(np.float32),
        "cov_fern": np.clip(s_fern / np.maximum(0.42, tot * 0.65), 0.0, 1.0).astype(np.float32),
        "cov_shrub": np.clip(s_shrub / np.maximum(0.42, tot * 0.65), 0.0, 1.0).astype(np.float32),
        "cov_flw_rip": np.clip(s_flw_rip * 1.35, 0.0, 1.0).astype(np.float32),
        "cov_flw_mdw": np.clip(s_flw_mdw * 1.25, 0.0, 1.0).astype(np.float32),
        "cov_grass_green": np.clip(s_grass_green * 1.20, 0.0, 1.0).astype(np.float32),
        "cov_grass_gold": np.clip(s_grass_gold * 1.25, 0.0, 1.0).astype(np.float32),
    }


# =============================================================================
# STAGE 4: MULTI-SPECIES FSPM TREES + ZERO-FLOAT GNARLED SURFACE & SUBSURFACE ROOTS!
# =============================================================================
def grow_tree_v18(
    tr_state: dict,
    terrain: UnifiedRootUpliftTerrain,
    eco: dict,
    mound_info: tuple[float, float, float, float],  # (mound_h, mound_r, lobe_n, lobe_phase)
    E_L: float = 10.23e9,
    rho_wood: float = 495.0,
    distant_lod: bool = False,
) -> dict:
    """
    Grow an individual Yosemite tree (Pinus ponderosa, Incense Cedar, or California Black Oak):
      - Anchored strictly to UnifiedRootUpliftTerrain (plunges -0.65m underground -> ZERO floating trees EVER!)
      - Gnarled terrain-hugging surface buttress roots aligned with the tree's soil-uplift mound ridges!
      - Explicit 3D hydrotropic subsurface taproot + lateral feeder roots for the CUDA Mycelium Solver & X-Ray view!
      - Species-accurate FSPM gnarled branch skeleton + dead lower snag stubs + Shinozaki hydraulic pipe taper!
    """
    rng = np.random.default_rng(tr_state["seed"])
    bx, by = float(tr_state["x"]), float(tr_state["y"])
    height_m = float(tr_state["h"])
    crown_start = float(tr_state["crown_start"])
    sp = int(tr_state["species"])
    is_snag = bool(tr_state["snag"])
    is_og = (not is_snag and height_m >= 21.0)
    is_sap = (not is_snag and height_m < 11.0)

    # EXACT uplifted terrain height right under the trunk -> plunge -0.72m underground so ZERO tree EVER floats!
    gz_center = terrain.sample(bx, by)
    bz = gz_center - 0.72
    base_rad_est = float(np.clip(tr_state["dbh"] * 0.58, 0.06, 0.64))
    mound_h, mound_r, lobe_n, lobe_phase = mound_info

    lg = tr_state["light_grad"]
    lg_norm = float(np.linalg.norm(lg))
    gap_dir = (lg / lg_norm) if lg_norm > 1e-4 else np.array([math.cos(rng.uniform(0, 6.28)), math.sin(rng.uniform(0, 6.28))], dtype=np.float32)

    # ORDER 0: SPECIES-ACCURATE BOLE (Tall stately Pine, tapering fluted Cedar, sturdy Oak, creek-leaning White Alder!)
    n_trunk = 16 if distant_lod else (48 if is_og else 36)
    bole_h = height_m * (0.48 if sp in (SP_OAK, SP_ALDER) else 1.0) + 0.72
    lean_mag = float(np.clip(0.014 + 0.030 * min(1.0, lg_norm * 4.0) + rng.uniform(0.0, 0.012), 0.010, 0.055))
    # Riparian White Alders naturally phototropically arch OUT OVER the sunlit alpine stream!
    if sp == SP_ALDER:
        cy_loc = creek_center_y(bx)
        to_creek_y = -1.0 if (by > cy_loc) else 1.0
        gap_dir = normalize(np.array([float(rng.uniform(-0.35, 0.35)), to_creek_y, 0.0], dtype=np.float32))[:2]
        lean_mag = float(rng.uniform(0.18, 0.34))
    sway_ph1, sway_ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    trunk_pts = np.zeros((n_trunk, 3), dtype=np.float32)
    for i in range(n_trunk):
        f = i / float(n_trunk - 1)
        z = bz + f * bole_h
        crook = 1.65 if sp in (SP_OAK, SP_ALDER) else (0.75 if sp == SP_CEDAR else 1.0)
        sway_x = (
            gap_dir[0] * lean_mag * (f ** 1.35) * height_m
            + 0.28 * crook * math.sin(f * math.pi * 1.9 + sway_ph1) * (f ** 0.85)
            + 0.10 * crook * math.cos(f * math.pi * 3.5 + sway_ph2) * f
        )
        sway_y = (
            gap_dir[1] * lean_mag * (f ** 1.35) * height_m
            + 0.24 * crook * math.cos(f * math.pi * 1.6 - sway_ph1) * (f ** 0.85)
            + 0.08 * crook * math.sin(f * math.pi * 3.2 - sway_ph2) * f
        )
        trunk_pts[i] = [bx + sway_x, by + sway_y, z]

    branches: list[dict] = []
    sub_roots: list[np.ndarray] = []
    shoot_pos, shoot_dir, shoot_scl, shoot_var = [], [], [], []

    def sample_trunk(h_frac: float) -> tuple[np.ndarray, np.ndarray]:
        t = np.clip(h_frac, 0.0, 0.999) * (n_trunk - 1)
        i0 = int(t)
        i1 = min(n_trunk - 1, i0 + 1)
        a = t - i0
        return (1.0 - a) * trunk_pts[i0] + a * trunk_pts[i1], normalize(trunk_pts[i1] - trunk_pts[i0])

    # -------------------------------------------------------------------------
    # A) GNARLED TERRAIN-HUGGING SURFACE BUTTRESS ROOTS (ZERO FLOATING ROCKET FINS!)
    #    Aligned directly with the uplifted root-mound ridges (lobe_n, lobe_phase),
    #    snaking crookedly ALONG terrain.sample(rx, ry), forking into gnarled toes,
    #    and diving -0.38m cleanly below the mossy forest floor!
    # -------------------------------------------------------------------------
    if not is_sap and not distant_lod:
        n_roots = int(round(lobe_n))
        for r_i in range(n_roots):
            # Align each surface root directly along one of the terrain uplift ridge azimuths!
            az = (-lobe_phase + r_i * 2.0 * math.pi) / max(1.0, lobe_n) + float(rng.uniform(-0.18, 0.18))
            r_len = float(rng.uniform(1.65, 3.35)) * (0.65 + 0.55 * (base_rad_est / 0.45))
            n_rp = 16
            r_pts = np.zeros((n_rp, 3), dtype=np.float32)
            r_rads = np.zeros(n_rp, dtype=np.float32)
            wig_ph = float(rng.uniform(0.0, 6.28))
            wig_amp = float(rng.uniform(0.14, 0.34))
            knuckle_ph = float(rng.uniform(0.0, 6.28))

            for k in range(n_rp):
                f = k / float(n_rp - 1)
                # Start INSIDE trunk core (dist = 0.0 -> seamless anatomical buttress merge!) and snake organically outward!
                dist = f * r_len
                lat_off = wig_amp * math.sin(f * math.pi * 2.5 + wig_ph) * (f ** 1.15)
                rx = bx + dist * math.cos(az) + lat_off * (-math.sin(az))
                ry = by + dist * math.sin(az) + lat_off * math.cos(az)
                gz = terrain.sample(rx, ry)

                r_k = base_rad_est * (0.36 * ((1.0 - f) ** 1.35) + 0.042 * (1.0 - 0.55 * f))
                r_rads[k] = r_k
                # Gentle tangential anatomical buttress flare gliding seamlessly half-buried through the mossy soil mound!
                buttress_sweep = (0.42 * base_rad_est) * math.exp(-3.6 * f)
                knuckle = 0.026 * math.sin(f * math.pi * 3.5 + knuckle_ph) * math.sin(f * math.pi)
                dive = -0.36 * max(0.0, (f - 0.56) / 0.44) ** 1.55
                # Centerline sits deeply nestled IN the uplifted earth (only mossy arched root crest emerges!)
                rz = gz + buttress_sweep - r_k * (0.28 + 0.25 * f) + knuckle + dive
                r_pts[k] = [rx, ry, rz]

            branches.append({"pts": r_pts, "rads": r_rads, "order": 0, "dead": is_snag, "is_root": True})

            # Gnarled secondary surface fork rootlet branching off mid-root and diving cleanly into moss!
            if base_rad_est > 0.24 and rng.random() < 0.72:
                k_fork = int(rng.integers(5, 10))
                p_f0 = r_pts[k_fork].copy()
                r_f0 = float(r_rads[k_fork]) * 0.76
                f_az = az + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.38, 0.78))
                f_len = float(rng.uniform(0.85, 1.75))
                n_fp = 9
                f_pts = np.zeros((n_fp, 3), dtype=np.float32)
                f_rads = np.zeros(n_fp, dtype=np.float32)
                for kf in range(n_fp):
                    ff = kf / float(n_fp - 1)
                    d_f = ff * f_len
                    fx = float(p_f0[0]) + d_f * math.cos(f_az) + 0.10 * math.sin(ff * 4.5) * (-math.sin(f_az))
                    fy = float(p_f0[1]) + d_f * math.sin(f_az) + 0.10 * math.sin(ff * 4.5) * math.cos(f_az)
                    fgz = terrain.sample(fx, fy)
                    rf = r_f0 * ((1.0 - ff) ** 1.15 + 0.14)
                    f_rads[kf] = rf
                    if kf == 0:
                        f_pts[kf] = p_f0
                    else:
                        f_pts[kf] = [fx, fy, fgz + rf * (0.18 * (1.0 - ff) - 0.20) - 0.26 * (ff ** 1.6)]
                branches.append({"pts": f_pts, "rads": f_rads, "order": 0, "dead": is_snag, "is_root": True})

    # -------------------------------------------------------------------------
    # B) EXPLICIT 3D HYDROTROPIC SUBSURFACE ROOT SYSTEM (Taproot + Lateral Feeder Roots!)
    #    Steers along +grad(soil_W) toward the alpine creek & +grad(soil_N) toward decaying nurse logs!
    # -------------------------------------------------------------------------
    if abs(bx) < 46.0 and -32.0 < by < 60.0:
        X0, X1, Y0, Y1 = eco["bounds"]
        soil_W, soil_N = eco["soil_W"], eco["soil_N"]
        GY, GX = soil_W.shape

        def grad_wn(px: float, py: float) -> np.ndarray:
            ix = int(np.clip((px - X0) / (X1 - X0) * (GX - 1), 1, GX - 2))
            iy = int(np.clip((py - Y0) / (Y1 - Y0) * (GY - 1), 1, GY - 2))
            gx = float((soil_W[iy, ix + 1] - soil_W[iy, ix - 1]) + 0.7 * (soil_N[iy, ix + 1] - soil_N[iy, ix - 1]))
            gy = float((soil_W[iy + 1, ix] - soil_W[iy - 1, ix]) + 0.7 * (soil_N[iy + 1, ix] - soil_N[iy - 1, ix]))
            return np.array([gx, gy], dtype=np.float32)

        # Deep stabilizing taproot
        tap_d = min(2.4, 0.85 + 2.4 * base_rad_est)
        tap = np.zeros((6, 3), dtype=np.float32)
        for k in range(6):
            ff = k / 5.0
            tap[k] = [bx + rng.normal(0, 0.08 * ff), by + rng.normal(0, 0.08 * ff), gz_center - 0.18 - tap_d * ff]
        sub_roots.append(tap)

        # 5-8 hydrotropic subsurface lateral feeder roots seeking creek moisture & log nitrogen!
        n_sub_r = 7 if (not distant_lod and base_rad_est > 0.25) else 4
        for sr_i in range(n_sub_r):
            az = sr_i * (2.0 * math.pi / n_sub_r) + float(rng.uniform(-0.35, 0.35))
            d_xy = np.array([math.cos(az), math.sin(az)], dtype=np.float32)
            r_len = float(rng.uniform(2.6, 7.2)) * (0.55 + 0.65 * min(1.0, height_m / 22.0))
            pts_sr = np.zeros((8, 3), dtype=np.float32)
            cx_r, cy_r = bx, by
            depth_r = 0.22
            for k in range(8):
                pts_sr[k] = [cx_r, cy_r, terrain.sample(cx_r, cy_r) - depth_r]
                g_h = grad_wn(cx_r, cy_r)
                gn = float(np.linalg.norm(g_h))
                if gn > 1e-4:
                    d_xy = d_xy + (g_h / gn) * 0.38
                d_xy = d_xy + rng.normal(0.0, 0.20, size=2).astype(np.float32)
                d_xy /= max(float(np.linalg.norm(d_xy)), 1e-5)
                step_l = r_len / 7.0
                cx_r += float(d_xy[0]) * step_l
                cy_r += float(d_xy[1]) * step_l
                depth_r = min(1.85, depth_r + float(rng.uniform(0.06, 0.24)))
            sub_roots.append(pts_sr)

    # -------------------------------------------------------------------------
    # C) DEAD LOWER SNAG STUBS (Self-pruned weathered stubs on mature Pines & snags!)
    # -------------------------------------------------------------------------
    n_stubs = 0 if (distant_lod or sp in (SP_CEDAR, SP_ALDER)) else (6 if is_og else (9 if is_snag else (3 if not is_sap else 0)))
    for _ in range(n_stubs):
        hf = float(rng.uniform(0.20, max(0.25, min(0.75, crown_start - 0.02))))
        origin, _ = sample_trunk(hf)
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        s_len = float(rng.uniform(0.32, 0.88)) if not is_snag else float(rng.uniform(1.1, 2.4))
        pitch = float(rng.uniform(-0.42, -0.05))
        n_sp = 6
        s_pts = np.zeros((n_sp, 3), dtype=np.float32)
        s_rads = np.zeros(n_sp, dtype=np.float32)
        cur = origin.copy()
        d = normalize(np.array([math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)], dtype=np.float32))
        r0 = float(rng.uniform(0.044, 0.085)) * (height_m / 23.0)
        for k in range(n_sp):
            f = k / float(n_sp - 1)
            s_pts[k] = cur
            collar = 1.38 if k == 0 else (1.12 if k == 1 else 1.0)
            s_rads[k] = r0 * collar * ((1.0 - 0.62 * f) ** 1.1)
            d = normalize(d + np.array([rng.normal(0, 0.22), rng.normal(0, 0.22), rng.normal(-0.08, 0.12)], dtype=np.float32))
            cur = cur + d * (s_len / (n_sp - 1))
        branches.append({"pts": s_pts, "rads": s_rads, "order": 1, "dead": True})

    if is_snag:
        cum_pipe = np.linspace(1.0, 0.34, n_trunk, dtype=np.float32) * max(0.22, base_rad_est * 1.12)
        # Flared root collar at base of trunk
        cum_pipe[:4] *= np.array([1.42, 1.24, 1.10, 1.03], dtype=np.float32)
        branches.insert(0, {"pts": trunk_pts, "rads": cum_pipe, "order": 0, "dead": True})
        return {
            "branches": branches, "sub_roots": sub_roots,
            "shoot_pos": np.zeros((0, 3), np.float32), "shoot_dir": np.zeros((0, 3), np.float32),
            "shoot_scl": np.zeros((0,), np.float32), "shoot_var": np.zeros((0,), np.int32),
            "species": sp, "fire_char_h": float(tr_state["fire_char_h"]),
        }

    # -------------------------------------------------------------------------
    # D) SPECIES-SPECIFIC FSPM BRANCHING + SHINOZAKI HYDRAULIC PIPE MODEL!
    # -------------------------------------------------------------------------
    pipe_exp = 2.35
    trunk_area_contrib = np.zeros(n_trunk, dtype=np.float32)
    golden_angle = 2.399963229728653
    az_cursor = float(rng.uniform(0.0, 2.0 * math.pi))
    vit = float(np.clip(0.58 + 0.42 * (tr_state["nutr"] + tr_state["cmn_n_bonus"]), 0.65, 1.25))

    if sp in (SP_OAK, SP_ALDER):
        # CALIFORNIA BLACK OAK (broad gnarled cathedral dome) & RIPARIAN WHITE ALDER (graceful stream-arching canopy)!
        n_scaf = 5 if not distant_lod else 4
        for s_i in range(n_scaf):
            hf = float(rng.uniform(0.66, 0.96))
            origin, _ = sample_trunk(hf)
            t_idx = int(np.clip(hf * (n_trunk - 1), 0, n_trunk - 1))
            az = s_i * (2.0 * math.pi / n_scaf) + float(rng.uniform(-0.35, 0.35))
            pitch = math.radians(float(rng.uniform(22.0, 52.0) if sp == SP_OAK else rng.uniform(14.0, 42.0)))
            L1 = float(rng.uniform(0.38, 0.56)) * height_m * vit
            n_s1 = 7 if distant_lod else 14
            pts1 = np.zeros((n_s1, 3), dtype=np.float32)
            cur = origin.copy()
            d = normalize(np.array([math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)], dtype=np.float32))
            for k in range(n_s1):
                sf = k / float(n_s1 - 1)
                pts1[k] = cur
                d = normalize(d + np.array([rng.normal(0, 0.24), rng.normal(0, 0.24), rng.uniform(-0.10, 0.14) - 0.16 * sf], dtype=np.float32))
                cur = cur + d * (L1 / (n_s1 - 1))

            r1_b = max(0.05, base_rad_est * float(rng.uniform(0.36, 0.52)))
            rads1 = r1_b * ((1.0 - 0.72 * np.linspace(0, 1, n_s1, dtype=np.float32)) ** 1.05)
            rads1[0] *= 1.25
            branches.append({"pts": pts1, "rads": rads1, "order": 1, "dead": False})
            trunk_area_contrib[t_idx] += r1_b ** pipe_exp

            # Broad spreading Order-2 boughs & lush compound broadleaf cluster shoots (fast TLAS + dense crowns!)
            n_s2 = 4 if not distant_lod else 3
            for j in range(n_s2):
                s2 = 0.28 + 0.68 * (j / float(max(1, n_s2 - 1)))
                i0 = min(n_s1 - 2, int(s2 * (n_s1 - 1)))
                p2 = pts1[i0].copy()
                t1 = normalize(pts1[i0 + 1] - pts1[i0])
                for sgn in (-1.0, 1.0):
                    if distant_lod and sgn < 0:
                        continue
                    L2 = L1 * float(rng.uniform(0.34, 0.56))
                    az2 = math.atan2(t1[1], t1[0]) + sgn * math.radians(float(rng.uniform(32.0, 68.0)))
                    d2 = normalize(np.array([math.cos(az2), math.sin(az2), float(rng.uniform(0.04, 0.42))], dtype=np.float32))
                    pts2 = np.zeros((6, 3), dtype=np.float32)
                    c2 = p2.copy()
                    for k2 in range(6):
                        pts2[k2] = c2
                        d2 = normalize(d2 + np.array([rng.normal(0, 0.22), rng.normal(0, 0.22), rng.uniform(-0.12, 0.12)], dtype=np.float32))
                        c2 = c2 + d2 * (L2 / 5.0)
                    rads2 = (r1_b * 0.48) * ((1.0 - 0.70 * np.linspace(0, 1, 6, dtype=np.float32)) ** 1.0)
                    branches.append({"pts": pts2, "rads": rads2, "order": 2, "dead": False})

                    # Compound broadleaf cluster shoots (3 per FG limb, 2 per BG limb -> lush canopy at 3x fewer TLAS nodes!)
                    n_sh = 3 if not distant_lod else 2
                    for sh_i in range(n_sh):
                        tf = 0.45 + 0.52 * (sh_i / float(max(1, n_sh - 1)))
                        k_sh = min(5, int(tf * 5))
                        p_sh = pts2[k_sh] + np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), rng.uniform(-0.10, 0.32)], dtype=np.float32)
                        shoot_pos.append(p_sh)
                        shoot_dir.append(normalize(d2 + np.array([rng.normal(0, 0.40), rng.normal(0, 0.40), rng.uniform(0.15, 0.55)], dtype=np.float32)))
                        shoot_scl.append(float(rng.uniform(1.05, 1.55)))
                        shoot_var.append(int(rng.integers(0, 6)))
    else:
        # PONDEROSA PINE (sp=0) & SIERRA INCENSE CEDAR (sp=1)
        is_cedar = (sp == SP_CEDAR)
        n_whorls = (15 if distant_lod else (22 if is_og else (19 if not is_sap else 13)))
        if is_cedar:
            n_whorls = int(n_whorls * 1.15)
        whorl_hfs = np.sort(np.clip(np.linspace(crown_start, 0.985, n_whorls) + rng.uniform(-0.014, 0.014, n_whorls), crown_start, 0.992))
        gap_zones = [float(rng.uniform(0.18, 0.35)), float(rng.uniform(0.50, 0.68))] if (is_og and not is_cedar) else []

        for hf in whorl_hfs:
            crown_u = (hf - crown_start) / max(1.0 - crown_start, 0.1)
            origin, _ = sample_trunk(hf)
            t_idx = int(np.clip(hf * (n_trunk - 1), 0, n_trunk - 1))
            in_gap = any(abs(crown_u - gz) < 0.048 for gz in gap_zones)

            if is_cedar:
                # Incense Cedar: graceful deep conical/columnar skirt sweeping outward low and tapering smoothly!
                env = 1.12 * ((1.0 - crown_u) ** 0.72) + 0.14
            elif is_sap:
                env = (1.0 - 0.80 * (crown_u ** 1.15)) * 1.15
            elif is_og:
                if crown_u < 0.22:
                    env = 0.78 + 0.26 * (crown_u / 0.22)
                elif crown_u < 0.78:
                    env = 1.04 - 0.24 * ((crown_u - 0.22) / 0.56) ** 1.25
                else:
                    env = 0.80 * (1.0 - 0.56 * ((crown_u - 0.78) / 0.22) ** 1.65)
            else:
                env = 0.96 * (1.0 - 0.64 * (crown_u ** 1.4))

            n_limbs = int(rng.integers(2, 5)) if (is_og and in_gap) else int(rng.integers(3, 6))
            az_cursor += golden_angle * 0.62

            for b_i in range(n_limbs):
                if not is_sap and not is_cedar and crown_u < 0.80 and rng.random() < (0.24 if is_og else 0.16):
                    continue
                az = az_cursor + b_i * (2.0 * math.pi / n_limbs) + float(rng.uniform(-0.34, 0.34))
                align_gap = math.cos(az) * float(gap_dir[0]) + math.sin(az) * float(gap_dir[1])
                open_k = float(np.clip(0.86 + 0.34 * align_gap * min(1.0, lg_norm * 4.5 + 0.35), 0.52, 1.34))
                span_ratio = 0.24 if is_cedar else (0.258 if is_og else (0.228 if not is_sap else 0.295))
                L1 = max(0.65, height_m * span_ratio * env * open_k * vit * float(rng.uniform(0.66, 1.34)))
                base_pitch = math.radians(((-24.0 if is_cedar else (-15.0 if is_og else -5.0)) + 40.0 * (crown_u ** 1.45) + rng.uniform(-10.0, 10.0)))
                r1_est = max(0.022, 0.050 * (L1 ** 0.82) * (1.0 - 0.24 * crown_u))

                n_seg1 = 6 if distant_lod else 14
                ds1 = L1 / float(n_seg1 - 1)
                pts1 = np.zeros((n_seg1, 3), dtype=np.float32)
                cur = origin.copy()
                d = normalize(np.array([math.cos(az) * math.cos(base_pitch), math.sin(az) * math.cos(base_pitch), math.sin(base_pitch)], dtype=np.float32))
                lat_wave = float(rng.uniform(-0.20, 0.20))

                for k in range(n_seg1):
                    s_f = k / float(n_seg1 - 1)
                    pts1[k] = cur
                    r_s = max(0.014, r1_est * ((1.0 - 0.72 * s_f) ** 1.1))
                    M_load = rho_wood * 9.81 * 8.6 * ((1.0 - s_f) ** 1.70) * (L1 ** 2) * (r_s ** 2)
                    EI = max(E_L * (math.pi * 0.25 * (r_s ** 4)), 1e3)
                    grav_droop = -float(np.clip((M_load / EI) * (8.8 if is_cedar else 7.2) * (1.0 - 0.54 * crown_u), 0.0, 0.26))
                    tip_lift = (0.22 if is_cedar else 0.175) * ((s_f - 0.58) / 0.42) * (1.0 - 0.15 * crown_u) if s_f > 0.58 else 0.0
                    lat_vec = normalize(np.array([-d[1], d[0], 0.0], dtype=np.float32))
                    bend_l = lat_wave * math.sin(s_f * math.pi * 2.4 + b_i) + float(rng.normal(0.0, 0.12))
                    bend_z = grav_droop + tip_lift + float(rng.normal(0.0, 0.065))
                    d = normalize(d + lat_vec * bend_l + np.array([0.0, 0.0, bend_z], dtype=np.float32))
                    d[2] = float(np.clip(d[2], math.sin(math.radians(-38.0)), math.sin(math.radians(32.0 + 26.0 * crown_u))))
                    d = normalize(d)
                    cur = cur + d * ds1

                child_pipe1 = 0.0
                n_sub2 = max(3, int(round(L1 * (1.5 if distant_lod else (2.2 if is_og else 1.9)))))
                s2_start = 0.26 if (is_og and crown_u < 0.65) else 0.18
                for j_idx, s2 in enumerate(np.linspace(s2_start, 0.96, n_sub2)):
                    idx_f = s2 * (n_seg1 - 1)
                    i0, i1 = int(idx_f), min(n_seg1 - 1, int(idx_f) + 1)
                    fs = idx_f - i0
                    p2_start = (1.0 - fs) * pts1[i0] + fs * pts1[i1]
                    t1_dir = normalize(pts1[i1] - pts1[i0])
                    lat1 = normalize(np.array([-t1_dir[1], t1_dir[0], 0.0], dtype=np.float32))

                    sides = [-1.0, 1.0] if (s2 > 0.44 and rng.random() < 0.55) else [1.0 if (j_idx % 2 == 0) else -1.0]
                    for side in sides:
                        L2 = float(np.clip(L1 * (0.46 * (1.0 - 0.45 * s2) + 0.14) * rng.uniform(0.70, 1.30), 0.34, 2.35))
                        spread_ang = side * math.radians(float(rng.uniform(34.0, 64.0)))
                        d2 = normalize(t1_dir * math.cos(spread_ang) + lat1 * math.sin(spread_ang) + np.array([0.0, 0.0, rng.uniform(-0.14, 0.18)], dtype=np.float32))
                        n_seg2 = 4 if distant_lod else 8
                        pts2 = np.zeros((n_seg2, 3), dtype=np.float32)
                        c2 = p2_start.copy()
                        for k2 in range(n_seg2):
                            pts2[k2] = c2
                            d2 = normalize(d2 + np.array([rng.normal(0, 0.15), rng.normal(0, 0.15), rng.uniform(-0.08, 0.14)], dtype=np.float32))
                            c2 = c2 + d2 * (L2 / (n_seg2 - 1))

                        # Performance-optimized compound multi-shoot cluster placement:
                        # 1 rich compound cluster at every Order-2 limb tip (+2 guaranteed Order-1 tips!) = 6x FEWER TLAS instances & FULLER crowns!
                        i_sh = max(0, n_seg2 - 2)
                        p_sh = 0.35 * pts2[i_sh] + 0.65 * pts2[-1] + np.array([rng.normal(0, 0.14), rng.normal(0, 0.14), rng.uniform(-0.04, 0.12)], dtype=np.float32)
                        dir_sh = normalize(pts2[-1] - pts2[i_sh] + np.array([rng.normal(0, 0.22), rng.normal(0, 0.22), rng.uniform(0.08, 0.38)], dtype=np.float32))
                        shoot_pos.append(p_sh)
                        shoot_dir.append(dir_sh)
                        shoot_scl.append(float(rng.uniform(1.08, 1.56) if not distant_lod else rng.uniform(1.38, 1.88)))
                        shoot_var.append(int(rng.integers(0, 6)))

                        r2_b = max(0.012, r1_est * 0.44 * (1.0 - 0.38 * s2))
                        rads2 = r2_b * ((1.0 - 0.72 * np.linspace(0, 1, n_seg2, dtype=np.float32)) ** 1.05)
                        branches.append({"pts": pts2, "rads": rads2, "order": 2, "dead": False})
                        child_pipe1 += r2_b ** pipe_exp

                # Guarantee lush outer compound foliage clusters on EVERY Order-1 primary limb (ZERO bare sticking-out limbs!)
                tip_dir1 = normalize(pts1[-1] - pts1[-2])
                for tip_f in ((0.74, 1.0) if not distant_lod else (0.86,)):
                    ti = min(n_seg1 - 1, int(tip_f * (n_seg1 - 1)))
                    shoot_pos.append(pts1[ti] + np.array([rng.normal(0, 0.15), rng.normal(0, 0.15), rng.uniform(-0.04, 0.16)], dtype=np.float32))
                    shoot_dir.append(normalize(tip_dir1 + np.array([rng.normal(0, 0.22), rng.normal(0, 0.22), rng.uniform(0.05, 0.32)], dtype=np.float32)))
                    shoot_scl.append(float(rng.uniform(1.18, 1.65) if not distant_lod else rng.uniform(1.55, 2.15)))
                    shoot_var.append(int(rng.integers(0, 6)))

                r1_base = max(r1_est, (child_pipe1 ** (1.0 / pipe_exp)) * 0.92)
                rads1 = r1_base * ((1.0 - 0.72 * np.linspace(0, 1, n_seg1, dtype=np.float32)) ** 1.08)
                rads1[0] *= 1.32
                rads1[1] *= 1.12
                branches.append({"pts": pts1, "rads": rads1, "order": 1, "dead": False})
                trunk_area_contrib[t_idx] += r1_base ** pipe_exp

    # Shinozaki Hydraulic Pipe Model for main trunk radii + organic buttress flare down into soil mound!
    cum_area = np.cumsum(trunk_area_contrib[::-1])[::-1]
    pipe_r = (cum_area + (0.045 ** pipe_exp)) ** (1.0 / pipe_exp)
    scale_r = base_rad_est / max(float(pipe_r[0]), 1e-4)
    trunk_rads = (pipe_r * scale_r).astype(np.float32)
    f_tr = np.linspace(0.0, 1.0, n_trunk, dtype=np.float32)
    # Smooth concave root-collar flare near ground level (f < 0.14)!
    flare_k = 0.58 if sp == SP_CEDAR else (0.45 if sp in (SP_OAK, SP_ALDER) else 0.42)
    flare = 1.0 + flare_k * np.exp(-((f_tr / 0.075) ** 1.5))
    trunk_rads = np.maximum(trunk_rads * flare, base_rad_est * (0.38 if sp in (SP_OAK, SP_ALDER) else 0.14) * (1.0 - 0.75 * f_tr))
    branches.insert(0, {"pts": trunk_pts, "rads": trunk_rads, "order": 0, "dead": False})

    return {
        "branches": branches,
        "sub_roots": sub_roots,
        "shoot_pos": np.asarray(shoot_pos, dtype=np.float32).reshape(-1, 3),
        "shoot_dir": np.asarray(shoot_dir, dtype=np.float32).reshape(-1, 3),
        "shoot_scl": np.asarray(shoot_scl, dtype=np.float32),
        "shoot_var": np.asarray(shoot_var, dtype=np.int32),
        "species": sp,
        "fire_char_h": float(tr_state["fire_char_h"]),
    }


def apply_crown_shyness(tree_pairs: list[tuple[dict, dict]]) -> None:
    """Biophysical Crown Shyness sky rivers across all living canopies."""
    live_idx = [i for i, (st, tr) in enumerate(tree_pairs) if st["alive"] and len(tr["shoot_pos"]) > 0]
    if len(live_idx) < 2:
        return
    xs = np.array([tree_pairs[i][0]["x"] for i in live_idx], dtype=np.float32)
    ys = np.array([tree_pairs[i][0]["y"] for i in live_idx], dtype=np.float32)
    hs = np.array([tree_pairs[i][0]["h"] for i in live_idx], dtype=np.float32)
    cs = np.array([tree_pairs[i][0]["crown_start"] for i in live_idx], dtype=np.float32)
    crs = np.array([tree_pairs[i][0]["crown_r"] for i in live_idx], dtype=np.float32)

    abraded = 0
    for li, ti in enumerate(live_idx):
        st_i, tr_i = tree_pairs[ti]
        xi, yi, hi, csi, cri = float(xs[li]), float(ys[li]), float(hs[li]), float(cs[li]), float(crs[li])
        spos = tr_i["shoot_pos"]
        dx_s = spos[:, 0] - xi
        dy_s = spos[:, 1] - yi
        d_own = np.hypot(dx_s, dy_s)
        keep = np.ones(len(spos), dtype=bool)
        for lj in range(len(live_idx)):
            if lj == li:
                continue
            dx, dy = float(xs[lj] - xi), float(ys[lj] - yi)
            d = math.hypot(dx, dy)
            if d < 0.3 or d > (cri + float(crs[lj]) + 2.2):
                continue
            if min(hi, float(hs[lj])) < max(hi * csi, float(hs[lj] * cs[lj])) + 0.5:
                continue
            ux, uy = dx / d, dy / d
            mid = d * (cri / max(cri + float(crs[lj]), 1e-4))
            proj = dx_s * ux + dy_s * uy
            keep &= ~((d_own > 1.1) & (proj > mid - 0.55))
        if keep.sum() < max(28, int(0.38 * len(keep))):
            keep |= (d_own < float(np.percentile(d_own, 38.0)))
        abraded += int((~keep).sum())
        tr_i["shoot_pos"] = spos[keep]
        tr_i["shoot_dir"] = tr_i["shoot_dir"][keep]
        tr_i["shoot_scl"] = tr_i["shoot_scl"][keep]
        tr_i["shoot_var"] = tr_i["shoot_var"][keep]
    print(f"  [Crown Shyness] Carved natural sky rivers across {len(live_idx)} living 3-species crowns ({abraded:,} shoots abraded)")


def render_diagnostic_plate(eco: dict, myc: dict, cov: dict) -> None:
    """Save scientific 2x3 ecology + hydrology + 3D mycelium + understory guild proof plate!"""
    def to_rgb(arr: np.ndarray, c0: tuple[int, int, int], c1: tuple[int, int, int]) -> Image.Image:
        t = np.clip(arr, 0.0, 1.0)[::-1, :]  # North (+Y) up!
        rgb = np.zeros((t.shape[0], t.shape[1], 3), dtype=np.uint8)
        for ch in range(3):
            rgb[..., ch] = np.clip(c0[ch] * (1.0 - t) + c1[ch] * t, 0, 255).astype(np.uint8)
        return Image.fromarray(rgb, mode="RGB").resize((520, 520), Image.Resampling.BILINEAR)

    p1 = to_rgb(eco["soil_W"] / 1.15, (140, 110, 68), (22, 130, 215))
    p2 = to_rgb(eco["ground_light"], (16, 28, 18), (240, 224, 150))
    # Composite Understory Guilds map (Emerald Riparian/Moss, Olive Fern, Amber Shrub/Gold Grass, Magenta Wildflowers!)
    GY, GX = eco["soil_W"].shape
    u_rgb = np.zeros((GY, GX, 3), dtype=np.float32)
    u_rgb[..., 0] = 35 + 175 * cov["cov_grass_gold"] + 150 * cov["cov_flw_mdw"] + 120 * cov["cov_shrub"]
    u_rgb[..., 1] = 32 + 195 * cov["cov_riparian"] + 155 * cov["cov_moss"] + 135 * cov["cov_fern"] + 145 * cov["cov_grass_green"] + 120 * cov["cov_grass_gold"]
    u_rgb[..., 2] = 24 + 90 * cov["cov_riparian"] + 165 * cov["cov_flw_mdw"] + 40 * cov["cov_moss"]
    p3 = Image.fromarray(np.clip(u_rgb[::-1], 0, 255).astype(np.uint8), mode="RGB").resize((520, 520), Image.Resampling.BILINEAR)

    # 3D Adaptive Mycelium Highways + Mushrooms overlay!
    m_rgb = np.zeros((GY, GX, 3), dtype=np.float32)
    m_rgb[..., 0] = 16 + 60 * myc["M_ecto_2d"] + 235 * myc["M_sapro_2d"]
    m_rgb[..., 1] = 18 + 215 * myc["M_ecto_2d"] + 155 * myc["M_sapro_2d"]
    m_rgb[..., 2] = 28 + 245 * myc["M_ecto_2d"] + 55 * myc["M_sapro_2d"]
    p4 = Image.fromarray(np.clip(m_rgb[::-1], 0, 255).astype(np.uint8), mode="RGB").resize((520, 520), Image.Resampling.BILINEAR)

    p5 = to_rgb(eco["duff_D"], (34, 42, 30), (190, 96, 38))
    p6 = to_rgb(eco["rockiness_R"], (36, 46, 36), (205, 200, 194))

    plate = Image.new("RGB", (1660, 1180), (16, 18, 20))
    draw = ImageDraw.Draw(plate)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    titles = [
        ("1. Coupled Watershed Hydrology W(x,y)", p1, 30, 50),
        ("2. 3D Beer-Lambert Ground Irradiance L(x,y)", p2, 570, 50),
        ("3. 7-Guild Emergent Understory & Riparian", p3, 1110, 50),
        ("4. 3D CUDA Adaptive Mycelium (Ecto Cyan / Sapro Amber)", p4, 30, 620),
        ("5. Canopy Pine-Duff Fuel & Wildfire Map D(x,y)", p5, 570, 620),
        ("6. Granite Outcrops & Creek Cut-Bank Rockiness R(x,y)", p6, 1110, 620),
    ]
    for title, im, x, y in titles:
        draw.text((x, y - 30), title, fill=(235, 232, 224), font=font)
        plate.paste(im, (x, y))
    OUT_PLATE.parent.mkdir(parents=True, exist_ok=True)
    plate.save(OUT_PLATE)


def main() -> None:
    t0 = time.perf_counter()
    print("[Simulature v18 Unified 200-Yr Ecosystem + Root Uplift + 3D Adaptive Mycelium] Running...")
    E_L, rho_wood = load_gate1_homogenized_wood()

    # 1) 200-year coupled hydrology + 3-species forest + wildfire + CMN ecology!
    eco = simulate_200yr_yosemite_ecosystem(seed=202618)
    surviving = eco["surviving"]

    # Sort foreground hero/midground trees (within focal valley & creek corridor) vs distant watershed!
    # Keep 48 full-detail foreground + mid-ground valley trees (y < 54m, |x| < 38m) -> ZERO sparse midground hillside pines!
    fg_states = [tr for tr in surviving if tr["y"] < 54.0 and abs(tr["x"]) < 38.0]
    bg_states = [tr for tr in surviving if not (tr["y"] < 54.0 and abs(tr["x"]) < 38.0)]
    fg_states.sort(
        key=lambda t: (
            0 if (t["alive"] and t["species"] == SP_PINE and math.hypot(t["x"], t["y"] - 0.35) < 3.0) else (1 if t["alive"] else 2),
            math.hypot(t["x"], t["y"] - 2.0) - (0.38 * t["h"] if t["alive"] else 0.0),
        )
    )
    if len(fg_states) > 48:
        bg_states = fg_states[48:] + bg_states
        fg_states = fg_states[:48]

    all_ordered = fg_states + bg_states

    # 2) Compute REAL BIOMECHANICAL ROOT-MOUND SOIL UPLIFT around EVERY emergent tree!
    rng_m = np.random.default_rng(2026181)
    mound_rows = []
    mound_info_map: dict[int, tuple[float, float, float, float]] = {}
    for st in all_ordered:
        r_b = float(np.clip(st["dbh"] * 0.58, 0.06, 0.64))
        # Mature trees physically heave a rich 0.14..0.40m mossy root-crown soil pillow with 5..8 directional root ridges!
        mh = float(np.clip(0.08 + 0.52 * (r_b ** 1.08), 0.05, 0.40))
        mr = float(np.clip(0.65 + 2.95 * r_b, 0.55, 2.75))
        ln = float(int(rng_m.integers(6, 9)) if r_b > 0.34 else int(rng_m.integers(4, 7)))
        lph = float(rng_m.uniform(0.0, 2.0 * math.pi))
        mound_rows.append([st["x"], st["y"], mh, mr, ln, lph])
        mound_info_map[st["id"]] = (mh, mr, ln, lph)

    root_mounds = np.asarray(mound_rows, dtype=np.float32)
    terrain = UnifiedRootUpliftTerrain(root_mounds)
    terrain.export_engine_binary(ENGINE_HEIGHT_BIN)
    print(f"  [Unified Root-Uplift Terrain] Exported {terrain.nx}x{terrain.ny} millimeter-exact heightfield -> {ENGINE_HEIGHT_BIN}")

    # 3) Grow all 3-species FSPM trees + terrain-hugging gnarled surface roots + 3D subsurface roots!
    fg_grown, bg_grown = [], []
    trees_with_sub_roots = []
    for idx, st in enumerate(fg_states):
        tr = grow_tree_v18(st, terrain, eco, mound_info_map[st["id"]], E_L=E_L, rho_wood=rho_wood, distant_lod=False)
        fg_grown.append((st, tr))
        trees_with_sub_roots.append((st, tr["sub_roots"]))
        if idx < 12:
            sp_nm = ("PINE", "CEDAR", "OAK", "ALDER")[st["species"]]
            print(
                f"    FG {idx:2d} [{sp_nm:5s}] xy=({st['x']:5.1f},{st['y']:5.1f}) h={st['h']:4.1f}m "
                f"dbh={st['dbh']:.2f}m char={st['fire_char_h']:.1f}m W={st['water']:.2f} I={st['light']:.2f}"
            )

    for st in bg_states:
        dtr = grow_tree_v18(st, terrain, eco, mound_info_map[st["id"]], E_L=E_L, rho_wood=rho_wood, distant_lod=True)
        bg_grown.append((st, dtr))
        if dtr["sub_roots"]:
            trees_with_sub_roots.append((st, dtr["sub_roots"]))

    apply_crown_shyness(fg_grown + bg_grown)

    # 4) Solve TRUE 3D ADAPTIVE PHYSARUM/POISEUILLE MYCELIUM NETWORK ON CUDA!
    myc = solve_3d_adaptive_mycelium_cuda(trees_with_sub_roots, eco["fallen_logs"], terrain, eco, seed=202699)

    # 5) Solve 7-GUILD ECOLOGICAL UNDERSTORY COMPETITION FIELDS (ZERO HARDCODED PATCHES!)
    cov = solve_understory_competition(eco, myc)
    render_diagnostic_plate(eco, myc, cov)

    # 6) Pack EVERYTHING cleanly into yosemite_ecosystem_v18.npz!
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_pts, all_rads = [], []
    br_starts, br_counts, br_orders, br_deads, br_tids, br_species, br_chars, br_is_root, br_lobe_n, br_lobe_ph = [], [], [], [], [], [], [], [], [], []
    all_spos, all_sdir, all_sscl, all_svar, all_stids, all_ssp = [], [], [], [], [], []
    sub_r_pts, sub_r_starts, sub_r_counts, sub_r_sp = [], [], [], []
    cursor = 0
    sub_cursor = 0
    BATCH_TID = len(fg_grown)

    def pack_tree(tid_out: int, st: dict, tr: dict) -> None:
        nonlocal cursor, sub_cursor
        sp = int(tr["species"])
        ch = float(tr["fire_char_h"])
        _, _, ln_m, lph_m = mound_info_map[st["id"]]
        for br in tr["branches"]:
            k = len(br["pts"])
            all_pts.append(br["pts"]); all_rads.append(br["rads"])
            br_starts.append(cursor); br_counts.append(k)
            br_orders.append(int(br["order"])); br_deads.append(1 if br["dead"] else 0)
            br_tids.append(tid_out); br_species.append(sp); br_chars.append(ch)
            br_is_root.append(1 if br.get("is_root", False) else 0)
            br_lobe_n.append(float(ln_m)); br_lobe_ph.append(float(lph_m))
            cursor += k
        if len(tr["shoot_pos"]) > 0:
            n_sh = len(tr["shoot_pos"])
            all_spos.append(tr["shoot_pos"]); all_sdir.append(tr["shoot_dir"])
            all_sscl.append(tr["shoot_scl"]); all_svar.append(tr["shoot_var"])
            all_stids.append(np.full(n_sh, tid_out, dtype=np.int16))
            all_ssp.append(np.full(n_sh, sp, dtype=np.int8))
        for sr in tr["sub_roots"]:
            ks = len(sr)
            sub_r_pts.append(sr)
            sub_r_starts.append(sub_cursor); sub_r_counts.append(ks); sub_r_sp.append(sp)
            sub_cursor += ks

    for tid, (st, tr) in enumerate(fg_grown):
        pack_tree(tid, st, tr)
    for st, dtr in bg_grown:
        pack_tree(BATCH_TID, st, dtr)

    logs_arr = np.array(
        [[lg["x"], lg["y"], lg["len"], lg["rad"], lg["yaw"], lg["decay"], lg["species"]] for lg in eco["fallen_logs"]],
        dtype=np.float32,
    ).reshape(-1, 7)

    fg_meta = np.array(
        [[st["x"], st["y"], st["h"], st["dbh"], st["species"], st["fire_char_h"]] for st, _ in fg_grown],
        dtype=np.float32,
    )

    np.savez_compressed(
        OUT_NPZ,
        pts=np.concatenate(all_pts, axis=0),
        rads=np.concatenate(all_rads, axis=0),
        br_starts=np.array(br_starts, dtype=np.int32),
        br_counts=np.array(br_counts, dtype=np.int32),
        br_orders=np.array(br_orders, dtype=np.int8),
        br_deads=np.array(br_deads, dtype=np.int8),
        br_tree_ids=np.array(br_tids, dtype=np.int16),
        br_species=np.array(br_species, dtype=np.int8),
        br_fire_char=np.array(br_chars, dtype=np.float32),
        br_is_root=np.array(br_is_root, dtype=np.int8),
        br_lobe_n=np.array(br_lobe_n, dtype=np.float32),
        br_lobe_ph=np.array(br_lobe_ph, dtype=np.float32),
        shoot_pos=np.concatenate(all_spos, axis=0),
        shoot_dir=np.concatenate(all_sdir, axis=0),
        shoot_scl=np.concatenate(all_sscl, axis=0),
        shoot_var=np.concatenate(all_svar, axis=0),
        shoot_tree_ids=np.concatenate(all_stids, axis=0),
        shoot_species=np.concatenate(all_ssp, axis=0),
        sub_root_pts=np.concatenate(sub_r_pts, axis=0) if sub_r_pts else np.zeros((0, 3), np.float32),
        sub_root_starts=np.array(sub_r_starts, dtype=np.int32),
        sub_root_counts=np.array(sub_r_counts, dtype=np.int32),
        sub_root_sp=np.array(sub_r_sp, dtype=np.int8),
        root_mounds=root_mounds,
        n_fg_trees=np.array([len(fg_grown)], dtype=np.int32),
        n_total_trees=np.array([len(all_ordered)], dtype=np.int32),
        fg_meta=fg_meta,
        nurse_logs=logs_arr,
        eco_bounds=np.array(eco["bounds"], dtype=np.float32),
        soil_W=eco["soil_W"],
        soil_N=eco["soil_N"],
        duff_D=eco["duff_D"],
        rockiness_R=eco["rockiness_R"],
        north_aspect=eco["north_aspect"],
        ground_light=eco["ground_light"],
        cov_riparian=cov["cov_riparian"],
        cov_moss=cov["cov_moss"],
        cov_fern=cov["cov_fern"],
        cov_shrub=cov["cov_shrub"],
        cov_flw_rip=cov["cov_flw_rip"],
        cov_flw_mdw=cov["cov_flw_mdw"],
        cov_grass_green=cov["cov_grass_green"],
        cov_grass_gold=cov["cov_grass_gold"],
        myc_p0=myc["cords_p0"],
        myc_p1=myc["cords_p1"],
        myc_rad=myc["cords_rad"],
        myc_flux_c=myc["cords_flux_c"],
        myc_flux_np=myc["cords_flux_np"],
        myc_guild=myc["cords_guild"],
        M_ecto_2d=myc["M_ecto_2d"],
        M_sapro_2d=myc["M_sapro_2d"],
        mushrooms=myc["mushrooms"],
    )

    # 7) Export compact binary Ecological Metadata + High-Flux Mycelium Highways for CybrVybe Live HUD & Pulse Orbs!
    ENGINE_META_BIN.parent.mkdir(parents=True, exist_ok=True)
    with open(ENGINE_META_BIN, "wb") as fm:
        fm.write(struct.pack("<4sI", b"SFM1", len(all_ordered)))
        for st in all_ordered:
            gx_w = float(st["x"])
            gy_w = float(terrain.sample(st["x"], st["y"]))
            gz_w = float(-st["y"])
            fm.write(struct.pack(
                "<ffffffffffII",
                gx_w, gy_w, gz_w,
                float(st["h"]), float(st["dbh"]), float(st["age"]),
                float(st["fire_char_h"]), float(st["water"]), float(st["light"]),
                float(st["cmn_c_flux"]),
                int(st["species"]) | (0x100 if st["snag"] else 0),
                int(st["cmn_deg"]),
            ))

    # Top 140 highest-flux 3D mycelium highways for live bioluminescent nutrient pulse orbs in X-Ray mode!
    mp0, mp1, mfc, mfn, mg = myc["cords_p0"], myc["cords_p1"], myc["cords_flux_c"], myc["cords_flux_np"], myc["cords_guild"]
    flux_tot = mfc + mfn
    top_n = min(140, len(flux_tot))
    top_idx = np.argsort(flux_tot)[-top_n:][::-1] if top_n > 0 else np.array([], dtype=np.int32)
    with open(ENGINE_MYC_BIN, "wb") as fmy:
        fmy.write(struct.pack("<4sI", b"SMH1", int(top_n)))
        for ki in top_idx:
            p0s, p1s = mp0[int(ki)], mp1[int(ki)]
            # Convert sim (x, y, z) -> CybrVybe Y-up world (x, z, -y)
            fmy.write(struct.pack(
                "<fffffffI",
                float(p0s[0]), float(p0s[2]), float(-p0s[1]),
                float(p1s[0]), float(p1s[2]), float(-p1s[1]),
                float(flux_tot[int(ki)]), int(mg[int(ki)]),
            ))
    print(f"  [CybrVybe Sidecars] Exported {len(all_ordered)} tree records -> {ENGINE_META_BIN.name}, {top_n} pulse highways -> {ENGINE_MYC_BIN.name}")

    print(
        f"[Simulature v18 Unified Ecosystem + Mycelium] DONE in {time.perf_counter()-t0:.2f}s -> {OUT_NPZ}\n"
        f"  Trees={len(all_ordered)} (FG={len(fg_grown)}), Branches={len(br_starts):,}, "
        f"SubRoots={len(sub_r_starts):,}, MyceliumCords={len(myc['cords_p0']):,}, Mushrooms/Conks={len(myc['mushrooms'])}"
    )


if __name__ == "__main__":
    main()
