"""Clean Biome-Agnostic Multi-Species Forest Ecology, Wildfire Pyrolysis & 3D Physarum Mycelium API (CUDA).

Decoupled from scene-specific binary paths so any simulation, digital twin, or standalone example can:
  1. `simulate_forest_succession_timeline()` — 200-yr 4-species competition + surface wildfire event & post-fire regeneration
  2. `solve_mycelium_network_3d()`           — 3D GPU adaptive Physarum mycelium transport linking tree roots & nurse-log fungi
  3. `compute_wildfire_char_pbr()`           — Height-graded bark pyrolysis (alligator charcoal cracking + soot/ash gradient)
  4. `synthesize_canopy_litter_map()`        — Canopy-coupled pine needle duff, oak leaf litter & wildfire ash distribution
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from simulature.ecology._biophysics import solve_3d_kirchhoff_mycelium_gpu

SP_PINE, SP_CEDAR, SP_OAK, SP_ALDER = 0, 1, 2, 3
SPECIES_NAMES = ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder")


@dataclass
class SuccessionSnapshot:
    year: int
    xy: np.ndarray          # (N, 2) meters in [-extent/2, extent/2]
    species: np.ndarray     # (N,) int in 0..3
    dbh_m: np.ndarray       # (N,)
    height_m: np.ndarray    # (N,)
    char_h_m: np.ndarray    # (N,) fire scar scorch height on lower trunk
    alive: np.ndarray       # (N,) bool (dead snags / nurse logs kept with alive=False!)
    counts: dict[str, int]


def simulate_forest_succession_timeline(
    extent_m: float = 52.0,
    snapshot_years: tuple[int, ...] = (15, 65, 120, 125, 200),
    *,
    fire_year: int = 122,
    seed: int = 1890,
) -> dict[int, SuccessionSnapshot]:
    """Simulate 200 years of Sierra multi-species light/water competition + surface wildfire & post-fire recovery."""
    rng = np.random.default_rng(seed)
    half = 0.5 * extent_m
    max_yr = max(snapshot_years)
    snap_set = set(snapshot_years)

    # Sinuous stream running across y ~ -0.18 * extent_m (favors Riparian Alder & Incense Cedar!)
    def creek_dist(x: float, y: float) -> float:
        cy = -0.18 * extent_m + 3.2 * math.sin(x * 0.12)
        return abs(y - cy)

    # Each tree: [x, y, sp, dbh, height, age, char_h, alive]
    trees: list[list[float]] = []

    def spawn_saplings(n_try: int, post_fire_boost: float = 1.0):
        for _ in range(n_try):
            x = float(rng.uniform(-half * 0.92, half * 0.92))
            y = float(rng.uniform(-half * 0.92, half * 0.92))
            dc = creek_dist(x, y)
            if dc < 2.2:
                continue  # stream channel
            # Compute local canopy shade from taller existing living trees
            shade = 0.0
            too_close = False
            for tr in trees:
                if tr[7] < 0.5:
                    continue
                d2 = (tr[0] - x) ** 2 + (tr[1] - y) ** 2
                cr = 0.24 * tr[4] + 0.65
                if d2 < max(0.85, tr[3] * 2.2) ** 2:
                    too_close = True
                    break
                if d2 < (cr * 1.45) ** 2:
                    shade += 0.55 * math.exp(-d2 / max(cr * cr, 1.0))
            if too_close:
                continue
            light = max(0.08, 1.0 - min(0.92, shade))
            # Ecological niche probability: Alder near creek, Cedar shade-tolerant mid-moist, Pine sun-loving, Oak mid-dry
            p_alder = (1.6 if dc < 6.5 else 0.02) * (0.4 + 0.6 * light)
            p_cedar = (0.75 if dc < 14.0 else 0.35) * (0.85 - 0.35 * light)
            p_pine = (1.25 * post_fire_boost if dc > 5.0 else 0.20) * (light ** 1.35)
            p_oak = (0.70 if dc > 6.0 else 0.15) * (0.35 + 0.65 * light)
            probs = np.array([p_pine, p_cedar, p_oak, p_alder], dtype=np.float64)
            if probs.sum() < 1e-5:
                continue
            probs /= probs.sum()
            sp = int(rng.choice(4, p=probs))
            if light < (0.32 if sp == 0 else (0.14 if sp == 1 else 0.24)):
                continue
            trees.append([x, y, float(sp), 0.06, 1.8, 1.0, 0.0, 1.0])

    # Initial pioneer cohort
    spawn_saplings(55, post_fire_boost=1.4)
    snapshots: dict[int, SuccessionSnapshot] = {}

    # Growth rates (m/yr height, m/yr dbh) & max height per species
    g_h = (0.28, 0.22, 0.18, 0.30)
    g_d = (0.0085, 0.0072, 0.0068, 0.0062)
    h_max = (24.0, 19.5, 13.5, 14.5)
    bark_fire_tol = (0.92, 0.52, 0.58, 0.26)  # thick-barked mature Ponderosa survive low-intensity surface wildfire!

    for yr in range(1, max_yr + 1):
        # Annual growth + light competition
        for tr in trees:
            if tr[7] < 0.5:
                continue
            sp = int(tr[2])
            # Shading by taller neighbors
            shade = 0.0
            for nb in trees:
                if nb is tr or nb[7] < 0.5 or nb[4] <= tr[4] + 1.0:
                    continue
                d2 = (nb[0] - tr[0]) ** 2 + (nb[1] - tr[1]) ** 2
                cr = 0.28 * nb[4]
                if d2 < (cr * 1.5) ** 2:
                    shade += 0.45 * math.exp(-d2 / max(cr * cr, 1.0))
            light = max(0.12, 1.0 - min(0.88, shade))
            vigor = (light ** (0.85 if sp == 0 else (0.38 if sp == 1 else 0.65))) * max(0.08, 1.0 - tr[4] / h_max[sp])
            tr[4] = min(h_max[sp], tr[4] + g_h[sp] * vigor)
            tr[3] = min(1.05, tr[3] + g_d[sp] * (0.35 + 0.65 * vigor))
            tr[5] += 1.0
            # Natural suppression mortality in deep shade
            if tr[5] > 18 and light < 0.18 and rng.random() < 0.025:
                tr[7] = 0.0

        # Periodic regeneration recruitment
        if yr % 6 == 0 and len([t for t in trees if t[7] > 0.5]) < 85:
            post_f = 2.4 if (fire_year < yr <= fire_year + 18) else 1.0
            spawn_saplings(16, post_fire_boost=post_f)

        # Historic Sierra Surface Wildfire Event at `fire_year`!
        if yr == fire_year:
            for tr in trees:
                if tr[7] < 0.5:
                    continue
                sp = int(tr[2])
                dc = creek_dist(tr[0], tr[1])
                fire_int = max(0.12, 1.0 - math.exp(-((dc / 5.5) ** 2)))  # damp riparian corridor shields alder
                # Survival scales strongly with bark thickness (DBH * species fire tolerance)
                armor = tr[3] * 2.4 * bark_fire_tol[sp]
                scorch_h = min(tr[4] * 0.65, (1.2 + 2.8 * fire_int) * (1.25 - 0.55 * bark_fire_tol[sp]))
                tr[6] = max(tr[6], scorch_h)
                if armor < (0.58 * fire_int) and rng.random() < (0.85 - armor):
                    tr[7] = 0.0  # killed -> becomes charred snag / nurse log!

        if yr in snap_set:
            arr = np.asarray(trees, dtype=np.float32)
            sp_i = arr[:, 2].astype(np.int32)
            alive_b = arr[:, 7] > 0.5
            counts = {SPECIES_NAMES[k]: int(np.sum((sp_i == k) & alive_b)) for k in range(4)}
            counts["dead_snags"] = int(np.sum(~alive_b))
            snapshots[yr] = SuccessionSnapshot(
                year=yr,
                xy=arr[:, :2].copy(),
                species=sp_i,
                dbh_m=arr[:, 3].copy(),
                height_m=arr[:, 4].copy(),
                char_h_m=arr[:, 6].copy(),
                alive=alive_b,
                counts=counts,
            )
    return snapshots


def solve_mycelium_network_3d(
    tree_xy: np.ndarray,
    tree_species: np.ndarray,
    tree_dbh: np.ndarray,
    tree_alive: np.ndarray,
    *,
    extent_m: float = 52.0,
    grid_xy: int = 96,
    grid_z: int = 20,
    steps: int = 55,
    seed: int = 1891,
) -> dict[str, np.ndarray]:
    """3D GPU Adaptive Kirchhoff/Poiseuille Mycelium Network (delegates to unified `_biophysics` solver)."""
    rng = np.random.default_rng(seed)
    half = 0.5 * extent_m
    nodes_xyz: list[list[float]] = []
    c_src: list[float] = []
    np_src: list[float] = []
    guild: list[int] = []
    mushroom_xyz: list[list[float]] = []

    # Net carbon flows from dominant (sunlit) hosts to suppressed ones
    live_dbh = np.asarray(tree_dbh, np.float32)[np.asarray(tree_alive, bool)]
    dbh_mid = float(np.median(live_dbh)) if len(live_dbh) else 0.0

    for i in range(len(tree_xy)):
        tx, tz = float(tree_xy[i, 0]), float(tree_xy[i, 1])
        dbh = float(tree_dbh[i])
        if bool(tree_alive[i]):
            for ri in range(4):
                az = ri * (0.5 * math.pi) + float(rng.uniform(-0.3, 0.3))
                r_off = float(rng.uniform(0.6, 2.8)) + dbh * 1.6
                nodes_xyz.append([
                    float(np.clip(tx + math.cos(az) * r_off, -half * 0.94, half * 0.94)),
                    -float(rng.uniform(0.18, 0.95)),
                    float(np.clip(tz + math.sin(az) * r_off, -half * 0.94, half * 0.94)),
                ])
                sign_c = 1.0 if dbh >= dbh_mid else -0.65
                c_src.append(sign_c * (0.5 + dbh * 1.4))
                np_src.append(-0.35 * (0.4 + dbh))
                guild.append(0)
        else:
            mushroom_xyz.append([tx, 0.0, tz, dbh])
            for k in range(3):
                off = (k - 1) * 0.9
                nodes_xyz.append([
                    float(np.clip(tx + off, -half * 0.94, half * 0.94)),
                    -float(rng.uniform(0.15, 0.65)),
                    float(np.clip(tz + off * 0.4, -half * 0.94, half * 0.94)),
                ])
                c_src.append(0.0)
                np_src.append(1.15 + dbh * 1.5)
                guild.append(1)

    for _ in range(180):
        nodes_xyz.append([
            float(rng.uniform(-half * 0.92, half * 0.92)),
            -float(rng.uniform(0.14, 1.55)),
            float(rng.uniform(-half * 0.92, half * 0.92)),
        ])
        c_src.append(-0.02)
        np_src.append(0.12)
        guild.append(2)

    res = solve_3d_kirchhoff_mycelium_gpu(
        np.asarray(nodes_xyz, dtype=np.float32),
        np.asarray(c_src, dtype=np.float32),
        np.asarray(np_src, dtype=np.float32),
        np.asarray(guild, dtype=np.int32),
        extent_m=extent_m,
        grid_xz=grid_xy,
        iters=max(24, int(steps)),
        max_edge_m=max(10.0, extent_m * 0.24),
        max_cords=1800,
    )

    # Rasterize solved 3D Kirchhoff cords into voxel grids for backward-compatible 3D visualization & tests
    ecto_3d = np.zeros((grid_z, grid_xy, grid_xy), dtype=np.float32)
    sapro_3d = np.zeros((grid_z, grid_xy, grid_xy), dtype=np.float32)
    p0s, p1s, gs = res["cords_p0"], res["cords_p1"], res["cords_guild"]
    flux_tot = res["cords_flux_c"] + res["cords_flux_np"]
    f_max = max(float(flux_tot.max()) if len(flux_tot) else 1.0, 1e-5)
    for k in range(len(p0s)):
        a, b = p0s[k], p1s[k]
        val = float(0.35 + 0.65 * (flux_tot[k] / f_max))
        tgt = sapro_3d if int(gs[k]) == 1 else ecto_3d
        for si in range(9):
            t = si / 8.0
            pt = a * (1.0 - t) + b * t
            ix = int(np.clip((pt[0] + half) / extent_m * (grid_xy - 1), 0, grid_xy - 1))
            iz = int(np.clip((pt[2] + half) / extent_m * (grid_xy - 1), 0, grid_xy - 1))
            iy = int(np.clip((-pt[1]) / 2.0 * (grid_z - 1), 0, grid_z - 1))
            tgt[iy, iz, ix] = max(tgt[iy, iz, ix], val)

    return {
        "ecto_density_3d": ecto_3d,
        "sapro_density_3d": sapro_3d,
        "ecto_topdown": ecto_3d.max(axis=0).astype(np.float32),
        "sapro_topdown": sapro_3d.max(axis=0).astype(np.float32),
        "mushroom_sites": np.asarray(mushroom_xyz, dtype=np.float32).reshape(-1, 4),
        "cords_p0": p0s,
        "cords_p1": p1s,
        "cords_guild": gs,
    }


def compute_wildfire_char_pbr(
    bark_albedo_lin: np.ndarray | torch.Tensor,
    bark_roughness: np.ndarray | torch.Tensor,
    bark_height_mm: np.ndarray | torch.Tensor,
    *,
    char_height_frac: float = 0.45,
    intensity: float = 0.85,
    tile_mm: float = 900.0,
) -> dict[str, torch.Tensor]:
    """Height-graded trunk wildfire pyrolysis: alligator charcoal cracks, black carbon soot & pale ash margin."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alb = torch.as_tensor(bark_albedo_lin, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    rgh = torch.as_tensor(bark_roughness, dtype=torch.float32, device=device).clamp(0.05, 1.0)
    H = torch.as_tensor(bark_height_mm, dtype=torch.float32, device=device)
    ny, nx = H.shape

    # Row 0 = top of trunk (+V), row ny-1 = ground base -> flame scorch climbs upward with sinuous plume tongues!
    ys = torch.linspace(1.0, 0.0, ny, device=device)[:, None].expand(ny, nx)
    # Columns sample [0, 2 pi) without the duplicate end point, so the map closes around the trunk
    xs = (torch.arange(nx, device=device) * (2.0 * math.pi / nx))[None, :].expand(ny, nx)
    flame_tongue = 0.08 * torch.sin(xs * 3.0 + 0.5) + 0.045 * torch.cos(xs * 7.0 - 1.1) + 0.025 * torch.sin(xs * 13.0)
    h_norm = (H - H.min()) / (H.max() - H.min()).clamp_min(1e-4)

    # Outer proud bark ridges char higher up the trunk than deep protected fissures!
    char_front = char_height_frac + flame_tongue + 0.07 * h_norm
    char_w = (torch.sigmoid((char_front - ys) * 18.0) * intensity).clamp(0.0, 1.0)
    soot_halo = (torch.sigmoid((char_front + 0.16 - ys) * 10.0) * (1.0 - char_w) * intensity * 0.72).clamp(0.0, 1.0)
    # Pale grey wood-ash rim right at base flare where ember bed smoldered
    ash_base = (torch.sigmoid((0.10 - ys + 0.03 * torch.sin(xs * 5.0)) * 22.0) * intensity * 0.65).clamp(0.0, 1.0)

    # Alligator-char cubical pyrolysis cracking across charred outer carbonized crust
    wx = xs * (47.0 / (2.0 * math.pi)) + 0.35 * h_norm  # whole number of crack cells per circumference
    wy = ys * 22.0 + 0.35 * h_norm
    alli_crack = torch.maximum(
        torch.exp(-(((wx - wx.round()) / 0.065) ** 2)),
        torch.exp(-(((wy - wy.round()) / 0.075) ** 2)),
    ) * char_w

    c_char = torch.tensor([0.022, 0.021, 0.021], device=device).view(1, 1, 3)  # physically valid charcoal (>=0.02 linear!)
    c_ash = torch.tensor([0.46, 0.45, 0.43], device=device).view(1, 1, 3) ** 2.2
    out_alb = alb * (1.0 - 0.62 * soot_halo[..., None])
    out_alb = torch.lerp(out_alb, c_char, (char_w * 0.94)[..., None])
    out_alb = torch.lerp(out_alb, c_ash, (ash_base * (1.0 - 0.6 * alli_crack))[..., None])
    # Charcoal has characteristic brittle semi-satin graphitic carbon facets (0.58) vs matte ash (0.95)!
    out_rgh = torch.lerp(rgh, torch.full_like(rgh, 0.56), char_w * 0.72)
    out_rgh = torch.lerp(out_rgh, torch.full_like(rgh, 0.96), ash_base * 0.85).clamp(0.35, 0.98)
    H_out = H - alli_crack * 3.8 * char_w

    dx_mm = tile_mm / float(max(ny, nx))
    hp = F.pad(H_out[None, None], (1, 1, 0, 0), mode="circular")  # around the trunk
    hp = F.pad(hp, (0, 0, 1, 1), mode="replicate")[0, 0]  # the charred base does not continue into the trunk top
    gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * dx_mm)
    gy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * dx_mm)
    inv_l = torch.rsqrt(gx * gx + gy * gy + 1.0)
    nrm = (0.5 + 0.5 * torch.stack([-gx * inv_l, gy * inv_l, inv_l], dim=-1)).clamp(0.0, 1.0)
    return {
        "albedo_lin": out_alb.clamp(0.0, 1.0),
        "normal_gl": nrm,
        "roughness": out_rgh,
        "height_mm": H_out,
        "char_mask": char_w,
        "ash_mask": ash_base,
    }


def synthesize_canopy_litter_map(
    snap: SuccessionSnapshot,
    *,
    extent_m: float = 52.0,
    res: int = 256,
) -> dict[str, np.ndarray]:
    """Derive ground litter proportions (pine duff, oak leaf litter, wildfire ash) directly from canopy overhead."""
    half = 0.5 * extent_m
    xs = np.linspace(-half, half, res, dtype=np.float32)
    ys = np.linspace(-half, half, res, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    pine_duff = np.zeros((res, res), dtype=np.float32)
    oak_leaf = np.zeros((res, res), dtype=np.float32)
    ash_bed = np.zeros((res, res), dtype=np.float32)

    for i in range(len(snap.xy)):
        x, y = float(snap.xy[i, 0]), float(snap.xy[i, 1])
        cr = max(1.5, float(snap.height_m[i]) * 0.28)
        d2 = (XX - x) ** 2 + (YY - y) ** 2
        g = np.exp(-d2 / (cr * cr))
        if bool(snap.alive[i]):
            if int(snap.species[i]) in (0, 1):
                pine_duff += g * (0.5 + float(snap.dbh_m[i]))
            else:
                oak_leaf += g * (0.5 + float(snap.dbh_m[i]))
        if float(snap.char_h_m[i]) > 0.2:
            ash_bed += np.exp(-d2 / ((cr * 0.85) ** 2)) * min(1.0, float(snap.char_h_m[i]) / 2.5)

    return {
        "pine_duff": np.clip(pine_duff / max(float(pine_duff.max()), 1e-4), 0.0, 1.0),
        "oak_leaf": np.clip(oak_leaf / max(float(oak_leaf.max()), 1e-4), 0.0, 1.0),
        "wildfire_ash": np.clip(ash_bed / max(float(ash_bed.max()), 1e-4), 0.0, 1.0),
    }
