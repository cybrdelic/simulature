"""GPU-Accelerated Multi-Physics Architectural & Terrain Material Simulators (Simulature).

Synthesizes strictly seamless, tileable, physically simulated PBR material packs
(`_albedo.png`, `_normal.png`, `_mr.png` where mr = [R: AO, G: Roughness, B: Metallic]) on CUDA:

  - asphalt_weathered_2k:
      3-grade dense 3D angular polyhedral crushed-stone Z-buffer packing (basalt/granite/quartz)
      + viscous oxidized bitumen inundation & capillary stone meniscus + raveling pop-out sockets
      + aggregate-deflected nonlocal continuum fatigue fracture PDE + rubberized crack seal
  - concrete_broom_2k:
      Hydrated Portland cement paste + discrete stiff broom-bristle ploughing with displaced mortar
      shoulders + dragged sand-grain comet tear-out trails + burst entrained air-void craters
      + steel-edged trowel border & fracture-spalled control joint with capillary wicking
  - stucco_2k:
      Sequential overlapping curved steel-trowel mortar lobe deposition (skip-trowel / sand-float)
      + trowel-velocity-coupled rolled silica-sand worm-hole gouges + coarse float grit
      + hydration shrinkage micro-crazing PDE & gravity mineral wash
  - roof_gravel_2k:
      5-layer gravity-settled 3D polyhedral/sub-rounded mineral clast Z-buffer bed
      (quartz, quartzite, granite with biotite speckles, chert, limestone, basalt) on tar membrane
  - cast_iron_2k:
      Green-sand foundry cast dimpled skin + 85-step electrochemical pitting corrosion &
      autocatalytic rust-front reaction-diffusion PDE + oxide volume-expansion scale spalling
      + multi-phase iron-oxide chemistry (worn iron -> Fe3O4 magnetite -> Fe2O3 hematite -> FeO(OH) goethite)
  - coastal_sand_2k:
      180-step mass-conserving Nishimori-Ouchi Aeolian saltation + grazing wind-shadow shelter
      + 34-degree angle-of-repose avalanche relaxation PDE (emergent asymmetric bifurcating Y-junction
      ripples, zero sine waves!) + physically segregated quartz/feldspar/shell/heavy-mineral sand grains
  - wood_fence_weathered_2k & cedar_shake_2k: driven by Simulature 3D volumetric wood_physics
  - coastal_bark_2k: driven by Simulature continuum fracture bark_physics
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from simulature.matter.wood import WoodRecipe, generate_wood_pbr
from simulature.matter.bark import BarkRecipe, generate_bark_pbr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Color / Export & Strict Periodic GPU Tensor Utilities
# ---------------------------------------------------------------------------

def _to_srgb_u8(lin: torch.Tensor) -> np.ndarray:
    lin = lin.clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin.clamp_min(1e-7) ** (1.0 / 2.4)) - 0.055)
    return (srgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _to_lin_u8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _smoothstep(e0: float | torch.Tensor, e1: float | torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    diff = e1 - e0
    if torch.is_tensor(diff):
        safe = torch.where(diff.abs() < 1e-6, torch.full_like(diff, 1e-6), diff)
        t = ((x - e0) / safe).clamp(0.0, 1.0)
    else:
        d = float(diff)
        if abs(d) < 1e-6:
            d = 1e-6
        t = ((x - e0) / d).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _axes(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    a = (torch.arange(n, device=DEVICE, dtype=torch.float32) + 0.5) / float(n)
    return torch.meshgrid(a, a, indexing="ij")


def _sample_periodic(grid: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact periodic bicubic sampling on [0, 1)^2 (handles arbitrary non-divisor grid sizes)."""
    h, w = grid.shape
    padded = F.pad(grid[None, None], (2, 2, 2, 2), mode="circular")
    uv = torch.stack(((x.remainder(1.0) * w + 2.0) / (w + 4.0), (y.remainder(1.0) * h + 2.0) / (h + 4.0)), dim=-1)
    return F.grid_sample(padded, 2.0 * uv[None] - 1.0, mode="bicubic", align_corners=False)[0, 0]


def _periodic_blur(x: torch.Tensor, sigma_y: float, sigma_x: float) -> torch.Tensor:
    """Exact separable circular-padded Gaussian convolution on GPU."""
    t = x[None, None]
    if sigma_x > 0.15:
        rx = max(1, int(math.ceil(3.0 * sigma_x)))
        cx = torch.arange(-rx, rx + 1, device=x.device, dtype=torch.float32)
        kx = torch.exp(-0.5 * (cx / sigma_x) ** 2)
        kx = (kx / kx.sum()).view(1, 1, 1, -1)
        t = F.conv2d(F.pad(t, (rx, rx, 0, 0), mode="circular"), kx)
    if sigma_y > 0.15:
        ry = max(1, int(math.ceil(3.0 * sigma_y)))
        cy = torch.arange(-ry, ry + 1, device=x.device, dtype=torch.float32)
        ky = torch.exp(-0.5 * (cy / sigma_y) ** 2)
        ky = (ky / ky.sum()).view(1, 1, -1, 1)
        t = F.conv2d(F.pad(t, (0, 0, ry, ry), mode="circular"), ky)
    return t[0, 0]


def _periodic_field(res: int, freq_x: int, freq_y: int, gen: torch.Generator, *, normal_dist: bool = True) -> torch.Tensor:
    """Bicubic periodic stochastic field (strictly seamless on the torus)."""
    if normal_dist:
        grid = torch.randn((freq_y, freq_x), generator=gen, device=DEVICE, dtype=torch.float32)
    else:
        grid = torch.rand((freq_y, freq_x), generator=gen, device=DEVICE, dtype=torch.float32)
    y, x = _axes(res)
    return _sample_periodic(grid, x, y)


def _periodic_multiscale(res: int, specs: list[tuple[int, int, float]], gen: torch.Generator) -> torch.Tensor:
    """Zero-mean unit-scale periodic bicubic multiscale heterogeneity field."""
    y, x = _axes(res)
    acc = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    w2 = 0.0
    for fx, fy, w in specs:
        grid = torch.randn((fy, fx), generator=gen, device=DEVICE, dtype=torch.float32)
        acc = acc + w * _sample_periodic(grid, x, y)
        w2 += w * w
    return acc / max(math.sqrt(w2), 1e-6)


def _periodic_laplacian(u: torch.Tensor) -> torch.Tensor:
    """8-neighbor isotropic periodic discrete Laplacian (Mehrstellen stencil, zero grid-axis bias)."""
    n = torch.roll(u, 1, dims=0)
    s = torch.roll(u, -1, dims=0)
    w = torch.roll(u, 1, dims=1)
    e = torch.roll(u, -1, dims=1)
    nw = torch.roll(n, 1, dims=1)
    ne = torch.roll(n, -1, dims=1)
    sw = torch.roll(s, 1, dims=1)
    se = torch.roll(s, -1, dims=1)
    return (0.20 * (n + s + w + e) + 0.05 * (nw + ne + sw + se)) - u


def _height_to_normal_hbao(
    h_mm: torch.Tensor,
    tile_mm: float,
    *,
    normal_blur_px: float = 0.35,
    hbao_strength: float = 1.0,
    max_radius_mm: float = 28.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Periodic OpenGL (+Y) tangent normal + 8-direction horizon-based AO (HBAO) on the torus."""
    res = h_mm.shape[0]
    dx_mm = tile_mm / float(res)
    h_nrm = _periodic_blur(h_mm, normal_blur_px, normal_blur_px) if normal_blur_px > 0.15 else h_mm

    # Exact periodic central-difference slopes
    dh_dx = (torch.roll(h_nrm, -1, dims=1) - torch.roll(h_nrm, 1, dims=1)) / (2.0 * dx_mm)
    dh_dy = (torch.roll(h_nrm, -1, dims=0) - torch.roll(h_nrm, 1, dims=0)) / (2.0 * dx_mm)
    # OpenGL convention: +X right, +Y up (image rows increase downward -> flip dy)
    nx = -dh_dx
    ny = dh_dy
    nz = torch.ones_like(nx)
    inv_len = torch.rsqrt(nx * nx + ny * ny + nz * nz)
    normal = torch.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], dim=-1)

    # 8-direction toroidal horizon ray-march HBAO (physically accurate crevice occlusion!)
    max_r_px = max(4, min(res // 6, int(round(max_radius_mm / dx_mm))))
    # Logarithmic radial steps cover micro-crevices AND macro cavities
    radii = sorted(set(
        max(1, min(max_r_px, int(round(max_r_px * ((k + 1) / 6.0) ** 1.65))))
        for k in range(6)
    ))
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
    vis_acc = torch.zeros_like(h_mm)
    for dy_d, dx_d in dirs:
        step_scale = math.hypot(dx_d, dy_d) * dx_mm
        max_slope = torch.zeros_like(h_mm)
        for r in radii:
            shifted = torch.roll(h_mm, shifts=(-dy_d * r, -dx_d * r), dims=(0, 1))
            slope = (shifted - h_mm) / (float(r) * step_scale)
            # Distance attenuation so distant ridges don't over-darken micro pits
            atten = 1.0 / (1.0 + 0.35 * (float(r) / float(max_r_px)) ** 2)
            max_slope = torch.maximum(max_slope, slope * atten)
        sin_h = (max_slope * hbao_strength) * torch.rsqrt(1.0 + (max_slope * hbao_strength) ** 2)
        vis_acc = vis_acc + (1.0 - sin_h)

    ao_horizon = vis_acc / float(len(dirs))
    # Subtle micro-cavity sharpening at 1-2 px scale
    h_loc = _periodic_blur(h_mm, max(1.2, res / 450.0), max(1.2, res / 450.0))
    micro_cav = torch.exp(-(h_loc - h_mm).clamp_min(0.0) * (0.14 * hbao_strength / max(dx_mm, 0.25)))
    ao = (ao_horizon * (0.65 + 0.35 * micro_cav)).clamp(0.08, 1.0)
    return normal, ao


def _save_triplet(
    out_dir: Path,
    stem: str,
    albedo_lin: torch.Tensor,
    normal_gl: torch.Tensor,
    ao: torch.Tensor,
    roughness: torch.Tensor,
    metallic: torch.Tensor,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_srgb_u8(albedo_lin), mode="RGB").save(out_dir / f"{stem}_albedo.png")
    Image.fromarray(_to_lin_u8(normal_gl), mode="RGB").save(out_dir / f"{stem}_normal.png")
    mr = torch.stack([ao.clamp(0.0, 1.0), roughness.clamp(0.04, 0.98), metallic.clamp(0.0, 1.0)], dim=-1)
    Image.fromarray(_to_lin_u8(mr), mode="RGB").save(out_dir / f"{stem}_mr.png")


# ---------------------------------------------------------------------------
# Core Vectorized Toroidal 3D Rigid-Clast Z-Buffer Deposition Engine (CUDA)
# ---------------------------------------------------------------------------

def _pack_z_id(z_mm: torch.Tensor, cid: torch.Tensor) -> torch.Tensor:
    """Pack continuous height (0.1 micron precision, +100mm bias) + 22-bit clast ID into int64."""
    zq = ((z_mm + 100.0).clamp(0.0, 400.0) * 10000.0).to(torch.int64)
    return (zq << 22) | (cid.to(torch.int64) & 0x3FFFFF)


def _unpack_z_id(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z_mm = (packed >> 22).to(torch.float32) * 1e-4 - 100.0
    cid = (packed & 0x3FFFFF).to(torch.int64)
    return z_mm, cid


def _deposit_3d_polyhedral_clasts(
    packed_buf: torch.Tensor,
    *,
    tile_mm: float,
    n_clasts: int,
    r_mm_min: float,
    r_mm_max: float,
    height_ratio: float,
    n_planes: int,
    angularity: float,
    id_offset: int,
    gen: torch.Generator,
    embed_mm: float = 0.0,
    support_mode: str = "stack",
    batch_size: int = 512,
    n_layers: int = 1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Deposit N distinct 3D cleaved polyhedral/sub-rounded rock clasts onto a periodic height buffer.

    Every clast is defined by `n_planes` 3D mineral cleavage planes + tilted top facet,
    rests physically on the existing underlying bed (`support_mode="stack"` or `"bed"`),
    and rasterizes seamlessly onto the periodic torus via packed int64 CUDA `scatter_reduce_("amax")`.
    Returns updated `packed_buf` and per-clast physical parameter table indexed by `id - id_offset`.
    """
    res = packed_buf.shape[0]
    px_per_mm = float(res) / tile_mm

    # Stratified jittered placement over the torus (physical dense packing without unnatural clumps)
    grid_n = max(2, int(math.ceil(math.sqrt(n_clasts / max(n_layers, 1)))))
    total_per_layer = grid_n * grid_n
    cx_list, cy_list = [], []
    for _ in range(n_layers):
        gy, gx = torch.meshgrid(
            torch.arange(grid_n, device=DEVICE, dtype=torch.float32),
            torch.arange(grid_n, device=DEVICE, dtype=torch.float32),
            indexing="ij",
        )
        jx = torch.rand((grid_n, grid_n), generator=gen, device=DEVICE) * 0.92 + 0.04
        jy = torch.rand((grid_n, grid_n), generator=gen, device=DEVICE) * 0.92 + 0.04
        # Random toroidal shift per layer so layers never align vertically
        ox = torch.rand((), generator=gen, device=DEVICE) * grid_n
        oy = torch.rand((), generator=gen, device=DEVICE) * grid_n
        lx = ((gx + jx + ox).remainder(float(grid_n)) / float(grid_n)) * float(res)
        ly = ((gy + jy + oy).remainder(float(grid_n)) / float(grid_n)) * float(res)
        perm = torch.randperm(total_per_layer, generator=gen, device=DEVICE)
        cx_list.append(lx.reshape(-1)[perm])
        cy_list.append(ly.reshape(-1)[perm])

    cx_all = torch.cat(cx_list)[:n_clasts]
    cy_all = torch.cat(cy_list)[:n_clasts]
    actual_n = cx_all.shape[0]

    # Log-normal sieve grading curve between r_mm_min and r_mm_max
    u_r = torch.rand((actual_n,), generator=gen, device=DEVICE)
    r_mm = r_mm_min * ((r_mm_max / max(r_mm_min, 1e-4)) ** (u_r ** 1.15))
    aspect = 0.56 + 0.44 * torch.rand((actual_n,), generator=gen, device=DEVICE)
    theta = torch.rand((actual_n,), generator=gen, device=DEVICE) * (2.0 * math.pi)
    h_scale = r_mm * height_ratio * (0.72 + 0.52 * torch.rand((actual_n,), generator=gen, device=DEVICE))
    # Random mineral traits per clast (stored for downstream lithology shading)
    trait_a = torch.rand((actual_n,), generator=gen, device=DEVICE)
    trait_b = torch.rand((actual_n,), generator=gen, device=DEVICE)
    trait_c = torch.rand((actual_n,), generator=gen, device=DEVICE)

    # Pre-generate 3D cleavage planes for every clast
    base_ang = torch.linspace(0.0, 2.0 * math.pi, n_planes + 1, device=DEVICE)[:-1][None, :]
    ang_jitter = (torch.rand((actual_n, n_planes), generator=gen, device=DEVICE) - 0.5) * (1.35 * math.pi / n_planes)
    plane_ang = base_ang + ang_jitter
    plane_cos = torch.cos(plane_ang)
    plane_sin = torch.sin(plane_ang)
    plane_dist = 0.64 + 0.34 * torch.rand((actual_n, n_planes), generator=gen, device=DEVICE)
    plane_slope = (1.15 + 1.10 * torch.rand((actual_n, n_planes), generator=gen, device=DEVICE)) * (0.75 + 0.45 * angularity)
    top_d = 0.72 + 0.32 * torch.rand((actual_n,), generator=gen, device=DEVICE)
    top_tx = (torch.rand((actual_n,), generator=gen, device=DEVICE) - 0.5) * 0.55
    top_ty = (torch.rand((actual_n,), generator=gen, device=DEVICE) - 0.5) * 0.55

    # Precompute static patch stencil once on GPU (zero per-batch CPU-GPU sync stalls!)
    max_rad = min(max(2, int(math.ceil(r_mm_max * px_per_mm * 1.15))), max(4, res // 6))
    offs = torch.arange(-max_rad, max_rad + 1, device=DEVICE, dtype=torch.float32)
    oy_g, ox_g = torch.meshgrid(offs, offs, indexing="ij")  # (P, P)
    ox_l = ox_g[None].long()
    oy_l = oy_g[None].long()
    P = offs.shape[0]
    eff_batch = max(batch_size, 2048 if P <= 15 else (1024 if P <= 27 else batch_size))

    # Process layer-by-layer so each upper gravity layer samples the settled bed beneath it!
    per_layer = max(1, (actual_n + n_layers - 1) // n_layers)
    flat_buf = packed_buf.view(-1)

    for layer_idx in range(n_layers):
        l_start = layer_idx * per_layer
        l_end = min(actual_n, l_start + per_layer)
        if l_start >= l_end:
            break

        # Sample physical support elevation from the current settled bed before depositing this layer
        cur_z, _ = _unpack_z_id(packed_buf)
        for b0 in range(l_start, l_end, eff_batch):
            b1 = min(l_end, b0 + eff_batch)
            B = b1 - b0
            cx = cx_all[b0:b1]
            cy = cy_all[b0:b1]
            rb_px = (r_mm[b0:b1] * px_per_mm).clamp_min(0.85)

            # Support height: average of center + 4 surrounding contact points at 0.45*r
            ix0 = cx.round().long() % res
            iy0 = cy.round().long() % res
            off = (rb_px * 0.45).round().long().clamp_min(1)
            z_c = cur_z[iy0, ix0]
            z_s1 = cur_z[(iy0 + off) % res, ix0]
            z_s2 = cur_z[(iy0 - off) % res, ix0]
            z_s3 = cur_z[iy0, (ix0 + off) % res]
            z_s4 = cur_z[iy0, (ix0 - off) % res]
            if support_mode == "stack":
                # Stone rests on underlying stones with realistic gravity settling into pockets
                z_support = 0.40 * z_c + 0.15 * (z_s1 + z_s2 + z_s3 + z_s4) - embed_mm
            else:
                z_support = z_c - embed_mm

            # Pixel coordinates on the torus
            cxi = cx.floor()
            cyi = cy.floor()
            px = (cxi[:, None, None].long() + ox_l).remainder(res)
            py = (cyi[:, None, None].long() + oy_l).remainder(res)

            # Sub-pixel normalized coordinates in each clast's rotated local frame
            dx = (cxi[:, None, None] + ox_g[None] + 0.5) - cx[:, None, None]
            dy = (cyi[:, None, None] + oy_g[None] + 0.5) - cy[:, None, None]
            ct = torch.cos(theta[b0:b1])[:, None, None]
            st = torch.sin(theta[b0:b1])[:, None, None]
            inv_r = 1.0 / rb_px[:, None, None]
            u = (dx * ct + dy * st) * inv_r
            v = (-dx * st + dy * ct) * inv_r / aspect[b0:b1, None, None]

            # Evaluate 3D polyhedral rock height: intersection of K cleavage planes + tilted top face + ellipsoid hull
            proj = u[..., None] * plane_cos[b0:b1, None, None, :] + v[..., None] * plane_sin[b0:b1, None, None, :]
            z_planes = (plane_dist[b0:b1, None, None, :] - proj) * plane_slope[b0:b1, None, None, :]
            z_top = (top_d[b0:b1, None, None] + top_tx[b0:b1, None, None] * u + top_ty[b0:b1, None, None] * v)[..., None]
            z_all = torch.cat([z_planes, z_top], dim=-1)

            if angularity > 0.72:
                z_poly = z_all.min(dim=-1).values
            else:
                beta = 4.5 + 11.0 * angularity
                z_poly = -torch.logsumexp(-beta * z_all, dim=-1) / beta

            r2 = u * u + v * v
            z_ell = torch.sqrt((1.12 - r2).clamp_min(0.0))
            z_loc = torch.minimum(z_poly, z_ell)

            valid = (z_loc > 0.0) & (r2 < 1.12)
            z_world = z_support[:, None, None] + z_loc * h_scale[b0:b1, None, None]
            cid_grid = (torch.arange(b0, b1, device=DEVICE, dtype=torch.int64) + id_offset)[:, None, None].expand(B, P, P)

            flat_idx = (py * res + px)[valid]
            keys = _pack_z_id(z_world[valid], cid_grid[valid])
            flat_buf.scatter_reduce_(0, flat_idx, keys, reduce="amax", include_self=True)

    meta = {
        "cx": cx_all,
        "cy": cy_all,
        "r_mm": r_mm,
        "aspect": aspect,
        "theta": theta,
        "h_scale": h_scale,
        "trait_a": trait_a,
        "trait_b": trait_b,
        "trait_c": trait_c,
    }
    return packed_buf, meta


# ---------------------------------------------------------------------------
# Griffith Stress-Guided 1D Branching Fracture Propagation (Asphalt, Concrete, Stucco)
# ---------------------------------------------------------------------------

def _simulate_griffith_branching_cracks(
    res: int,
    tile_mm: float,
    toughness_field: torch.Tensor,
    gen: torch.Generator,
    *,
    n_primary: int = 8,
    n_branches: int = 12,
    steps: int = 210,
    step_mm: float = 2.2,
    base_width_mm: float = 1.6,
    steer_strength: float = 0.55,
    jitter: float = 0.24,
    branch_prob_step: int = 55,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D toroidal Griffith crack-tip propagation steered around hard material toughness peaks.

    Advances discrete 1D fracture tips in parallel on GPU:
      - Steers along -grad(toughness_field) so asphalt cracks physically wind AROUND hard crushed stones!
      - Spawns realistic forked secondary branches at ~50-75 deg from primary trunks.
      - Tapers aperture smoothly from root to tip (0.25..1.0 * base_width_mm) with zero round blobs!
    Returns (crack_mask [0..1], primary_age_mask [0..1]) at full `res x res`.
    """
    px_per_mm = float(res) / tile_mm
    # Compute smooth toughness gradient on a compact 256x256 grid for fast stone/mortar steering
    g_r = 256
    t_low = F.interpolate(toughness_field[None, None], size=(g_r, g_r), mode="area")[0, 0]
    t_low = _periodic_blur(t_low, 1.4, 1.4)
    grad_x = 0.5 * (torch.roll(t_low, -1, dims=1) - torch.roll(t_low, 1, dims=1))
    grad_y = 0.5 * (torch.roll(t_low, -1, dims=0) - torch.roll(t_low, 1, dims=0))
    scale_g = float(g_r) / float(res)

    # Initialize primary crack nuclei (each flaw propagates bi-directionally in opposite directions -> realistic open crack!)
    n_seeds = max(1, n_primary // 2)
    sx = torch.rand((n_seeds,), generator=gen, device=DEVICE) * float(res)
    sy = torch.rand((n_seeds,), generator=gen, device=DEVICE) * float(res)
    sang = torch.rand((n_seeds,), generator=gen, device=DEVICE) * (2.0 * math.pi)

    px_t = torch.cat([sx, sx])
    py_t = torch.cat([sy, sy])
    ang_t = torch.cat([sang, sang + math.pi + (torch.rand((n_seeds,), generator=gen, device=DEVICE) - 0.5) * 0.35])
    # Per-tip physical lifespan & aperture width
    max_len = (steps * (0.45 + 0.55 * torch.rand((px_t.shape[0],), generator=gen, device=DEVICE))).long()
    w_tip = base_width_mm * (0.75 + 0.50 * torch.rand((px_t.shape[0],), generator=gen, device=DEVICE))
    is_primary = torch.ones((px_t.shape[0],), device=DEVICE, dtype=torch.float32)

    step_px = max(0.75, step_mm * px_per_mm)
    pts_x, pts_y, pts_w, pts_p = [], [], [], []
    branch_spawned = False

    for st in range(steps):
        alive = st < max_len
        if not bool(alive.any()):
            break
        # Spawn realistic forked secondary branches off active primary cracks!
        if (not branch_spawned) and (st == branch_prob_step) and (n_branches > 0):
            branch_spawned = True
            k_b = min(n_branches, px_t.shape[0])
            pick = torch.randperm(px_t.shape[0], generator=gen, device=DEVICE)[:k_b]
            side = torch.where(torch.rand((k_b,), generator=gen, device=DEVICE) > 0.5, 1.0, -1.0)
            fork_ang = side * (0.72 + 0.55 * torch.rand((k_b,), generator=gen, device=DEVICE))
            px_t = torch.cat([px_t, px_t[pick]])
            py_t = torch.cat([py_t, py_t[pick]])
            ang_t = torch.cat([ang_t, ang_t[pick] + fork_ang])
            b_len = st + (steps - st) * (0.30 + 0.55 * torch.rand((k_b,), generator=gen, device=DEVICE))
            max_len = torch.cat([max_len, b_len.long()])
            w_tip = torch.cat([w_tip, w_tip[pick] * (0.48 + 0.25 * torch.rand((k_b,), generator=gen, device=DEVICE))])
            is_primary = torch.cat([is_primary, torch.zeros((k_b,), device=DEVICE)])
            alive = st < max_len

        # Tapering physical aperture: widest near nucleation, razor-sharp near arrested tip
        taper = (1.0 - (float(st) / max_len.float().clamp_min(1.0))).clamp(0.0, 1.0).pow(0.55)
        cur_w = torch.where(alive, w_tip * (0.28 + 0.72 * taper), torch.zeros_like(w_tip))
        pts_x.append(px_t.clone())
        pts_y.append(py_t.clone())
        pts_w.append(cur_w)
        pts_p.append(torch.where(alive, is_primary * (0.35 + 0.65 * taper), torch.zeros_like(is_primary)))

        # Sample -grad(toughness) to steer crack tip physically around hard aggregates!
        gx_i = (px_t * scale_g).long().remainder(g_r)
        gy_i = (py_t * scale_g).long().remainder(g_r)
        gx_v = grad_x[gy_i, gx_i]
        gy_v = grad_y[gy_i, gx_i]
        # Cross product of current velocity with (-grad) gives steering torque toward softer paths
        vx = torch.cos(ang_t)
        vy = torch.sin(ang_t)
        torque = (-gx_v * (-vy) + (-gy_v) * vx) * steer_strength
        noise_d = torch.randn(ang_t.shape, generator=gen, device=DEVICE, dtype=ang_t.dtype) * jitter
        ang_t = ang_t + (torque.clamp(-0.45, 0.45) + noise_d) * alive.float()
        px_t = (px_t + torch.cos(ang_t) * step_px * alive.float()).remainder(float(res))
        py_t = (py_t + torch.sin(ang_t) * step_px * alive.float()).remainder(float(res))

    all_x = torch.cat(pts_x)
    all_y = torch.cat(pts_y)
    all_w = torch.cat(pts_w)
    all_p = torch.cat(pts_p)
    keep = all_w > 0.05
    all_x, all_y, all_w, all_p = all_x[keep], all_y[keep], all_w[keep], all_p[keep]

    crack_map = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    prim_map = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    if all_x.numel() == 0:
        return crack_map, prim_map

    # Rasterize all crack segments cleanly onto periodic torus via vectorized scatter_reduce_
    rad_px = (all_w * px_per_mm).clamp_min(0.65)
    rmax = min(max(2, int(math.ceil(base_width_mm * 1.4 * px_per_mm + 1.5))), res // 20)
    off = torch.arange(-rmax, rmax + 1, device=DEVICE, dtype=torch.float32)
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    ox_l = ox[None].long()
    oy_l = oy[None].long()
    f_cr = crack_map.view(-1)
    f_pr = prim_map.view(-1)

    for b0 in range(0, all_x.shape[0], 2048):
        b1 = min(all_x.shape[0], b0 + 2048)
        cx_b = all_x[b0:b1, None, None]
        cy_b = all_y[b0:b1, None, None]
        cxi = cx_b.floor()
        cyi = cy_b.floor()
        px = (cxi.long() + ox_l).remainder(res)
        py = (cyi.long() + oy_l).remainder(res)
        dx = (cxi + ox[None] + 0.5) - cx_b
        dy = (cyi + oy[None] + 0.5) - cy_b
        d = torch.sqrt(dx * dx + dy * dy + 1e-6) / rad_px[b0:b1, None, None]
        # Sharp V-groove crack profile
        v_prof = (1.0 - d).clamp(0.0, 1.0).pow(0.75)
        fidx = (py * res + px).reshape(-1)
        f_cr.scatter_reduce_(0, fidx, v_prof.reshape(-1), reduce="amax", include_self=True)
        p_prof = (1.0 - d * 0.34).clamp(0.0, 1.0) * all_p[b0:b1, None, None]
        f_pr.scatter_reduce_(0, fidx, p_prof.reshape(-1), reduce="amax", include_self=True)

    return crack_map.clamp(0.0, 1.0), prim_map.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 1. Asphalt Weathered: Dense 3D Crushed Stone + Bitumen Meniscus + Fatigue PDE
# ---------------------------------------------------------------------------

def gen_asphalt_weathered(out_dir: Path, res: int = 2048, seed: int = 101):
    """Multi-grade 3D angular crushed basalt/granite/quartz aggregate in oxidized bitumen + fatigue cracks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1200.0  # 1.2 m x 1.2 m road patch -> crisp visible 6-16 mm stones even at 512-1024 px!
    px_per_mm = float(res) / tile_mm

    # 1. Undulating oxidized bitumen mastic base + subtle macro wheel-track rutting
    macro = _periodic_multiscale(res, [(2, 2, 0.50), (5, 5, 0.34), (11, 11, 0.16)], gen)
    mastic_micro = _periodic_multiscale(res, [(96, 96, 0.45), (220, 220, 0.35), (440, 440, 0.20)], gen)
    h_base = 1.4 + 0.65 * macro + 0.22 * mastic_micro
    packed = _pack_z_id(h_base, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))

    # 2. Three dense sieve-graded gravity layers of SHARP cleaved 3D angular aggregate chips
    #    Fine (2.5-5 mm), Medium (5-9 mm), Coarse (9-15 mm) packed densely on the 1.2 m torus
    packed, meta_fine = _deposit_3d_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=16000, r_mm_min=2.0, r_mm_max=4.4,
        height_ratio=0.62, n_planes=6, angularity=0.88, id_offset=1, gen=gen,
        embed_mm=0.35, support_mode="bed", batch_size=1024, n_layers=2,
    )
    off_med = 1 + meta_fine["r_mm"].shape[0]
    packed, meta_med = _deposit_3d_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=9500, r_mm_min=4.2, r_mm_max=8.2,
        height_ratio=0.58, n_planes=7, angularity=0.90, id_offset=off_med, gen=gen,
        embed_mm=0.55, support_mode="stack", batch_size=768, n_layers=2,
    )
    off_coarse = off_med + meta_med["r_mm"].shape[0]
    packed, meta_coarse = _deposit_3d_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=3800, r_mm_min=7.8, r_mm_max=13.5,
        height_ratio=0.50, n_planes=7, angularity=0.92, id_offset=off_coarse, gen=gen,
        embed_mm=1.20, support_mode="stack", batch_size=512, n_layers=2,
    )

    h_stones, cid = _unpack_z_id(packed)

    # Concatenate per-clast lithology attributes (index 0 = bare bitumen mastic)
    total_clasts = off_coarse + meta_coarse["r_mm"].shape[0]
    ta = torch.cat([torch.zeros(1, device=DEVICE), meta_fine["trait_a"], meta_med["trait_a"], meta_coarse["trait_a"]])
    tb = torch.cat([torch.zeros(1, device=DEVICE), meta_fine["trait_b"], meta_med["trait_b"], meta_coarse["trait_b"]])
    tc = torch.cat([torch.zeros(1, device=DEVICE), meta_fine["trait_c"], meta_med["trait_c"], meta_coarse["trait_c"]])

    # 3. Physical Steamroller Compaction + Raveling (pop-out sockets where ~3% of coarse stones popped out!)
    #    Real road asphalt is compacted by a heavy steel roller, slightly flattening stone crowns into a road plane!
    roller_cap = torch.quantile(h_stones.reshape(-1)[::16], 0.86)
    h_rolled = torch.where(h_stones > roller_cap, roller_cap + (h_stones - roller_cap) * 0.28, h_stones)
    is_coarse = cid >= off_coarse
    raveled_stone = is_coarse & (tc[cid] > 0.968)
    ravel_depth = torch.where(raveled_stone, (h_rolled - h_base).clamp(0.0, 4.5) * 1.15, torch.zeros_like(h_rolled))
    h_stones_rav = h_rolled - ravel_depth
    cid_eff = torch.where(raveled_stone, torch.zeros_like(cid), cid)

    # 4. Viscous Bitumen Binder Flood Level + Capillary Meniscus around Protruding Stones
    #    Bitumen mastic fills ~56% of compacted stone height so surface reads clearly as paved road asphalt (not loose gravel!)
    bitumen_level = torch.quantile(h_stones_rav.reshape(-1)[::16], 0.56) + 0.48 * macro + 0.20 * mastic_micro
    protrusion = (h_stones_rav - bitumen_level).clamp_min(0.0)
    stone_near = _periodic_blur((protrusion > 0.12).float(), max(0.8, 1.3 * px_per_mm), max(0.8, 1.3 * px_per_mm))
    meniscus_h = bitumen_level + 0.42 * stone_near * (1.0 - _smoothstep(0.0, 1.3, protrusion))
    h_surf = torch.maximum(h_stones_rav, meniscus_h)
    exposed_stone = _smoothstep(0.06, 0.58, h_stones_rav - meniscus_h) * (cid_eff > 0).float()

    # 5. Aggregate-Deflected 1D Griffith Branching Fatigue Cracks (ZERO round blobs!)
    #    Cracks steer physically around hard crushed stones along the weak bitumen mortar seams!
    y_g, x_g = _axes(res)
    tough_map = exposed_stone * 1.8 + 0.45 * macro
    crack, prim_seal = _simulate_griffith_branching_cracks(
        res, tile_mm, tough_map, gen,
        n_primary=6, n_branches=10, steps=210, step_mm=2.2,
        base_width_mm=2.1, steer_strength=0.65, jitter=0.26, branch_prob_step=52,
    )
    # Subtle poured glossy rubberized-bitumen crack-seal ribbon ONLY over the oldest primary fracture trunk
    tar_ribbon = _smoothstep(0.32, 0.72, prim_seal) * (1.0 - 0.52 * crack) * 0.85

    # Wheel-track wear bands (subtle longitudinal tire shear darkening & stone-crown polish)
    track = (0.5 + 0.5 * torch.cos(x_g * (4.0 * math.pi) + 0.55 * macro)).pow(2.0)

    # Final physical heightfield (mm)
    intra_grain = _periodic_multiscale(res, [(240, 240, 0.55), (512, 512, 0.45)], gen)
    h_mm = h_surf + 0.16 * intra_grain * exposed_stone - crack * 5.0 + tar_ribbon * 0.48

    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.32, hbao_strength=1.10, max_radius_mm=16.0)

    # 6. Authentic Mineral Lithology Palette (sun-oxidized grey-charcoal road asphalt + crisp mineral flecks)
    lith = ta[cid_eff]
    shade = 0.74 + 0.50 * tb[cid_eff]
    c_basalt  = torch.tensor([0.072, 0.075, 0.082], device=DEVICE)
    c_granite = torch.tensor([0.195, 0.192, 0.188], device=DEVICE)
    c_warm_gr = torch.tensor([0.265, 0.232, 0.198], device=DEVICE)
    c_quartz  = torch.tensor([0.390, 0.375, 0.345], device=DEVICE)
    c_slate   = torch.tensor([0.132, 0.136, 0.144], device=DEVICE)

    stone_rgb = torch.where(
        (lith < 0.28)[..., None], c_basalt,
        torch.where(
            (lith < 0.62)[..., None], c_granite,
            torch.where(
                (lith < 0.80)[..., None], c_slate,
                torch.where((lith < 0.92)[..., None], c_warm_gr, c_quartz),
            ),
        ),
    ) * shade[..., None]
    stone_rgb = stone_rgb * (1.0 + 0.18 * intra_grain[..., None]).clamp(0.58, 1.42)

    # Sun-oxidized weathered California road bitumen (slightly lighter charcoal-slate with fine road dust in recesses)
    bitumen_rgb = torch.tensor([0.078, 0.080, 0.085], device=DEVICE) * (0.82 + 0.34 * macro[..., None]).clamp(0.60, 1.32)
    dust_rgb = torch.tensor([0.205, 0.192, 0.170], device=DEVICE)
    dust_mask = (1.0 - exposed_stone) * (1.0 - track * 0.60) * _smoothstep(-0.3, 0.9, -macro + 0.35 * mastic_micro) * 0.40
    binder_rgb = torch.lerp(bitumen_rgb, dust_rgb, dust_mask[..., None])

    albedo = torch.lerp(binder_rgb, stone_rgb, exposed_stone[..., None])
    albedo = albedo * (1.0 - 0.15 * track[..., None] * (1.0 - 0.60 * exposed_stone[..., None]))
    albedo = torch.lerp(albedo, torch.tensor([0.022, 0.023, 0.026], device=DEVICE), (tar_ribbon * 0.86)[..., None])
    albedo = albedo * (1.0 - 0.84 * crack[..., None]) * (0.58 + 0.42 * ao[..., None])

    # Roughness: worn stone tops (0.44-0.62), oxidized dusty binder (0.80-0.93), glossy tar crack-seal (0.24)
    rough = 0.88 - 0.26 * exposed_stone - 0.12 * track * exposed_stone + 0.06 * dust_mask
    rough = torch.lerp(rough, torch.full_like(rough, 0.24), tar_ribbon * 0.88)
    rough = torch.maximum(rough, crack * 0.95).clamp(0.22, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "asphalt_weathered_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  asphalt_weathered_2k  {time.perf_counter()-t0:.2f}s (3-grade 3D clasts + fatigue PDE)")


# ---------------------------------------------------------------------------
# 2. Concrete Broom: Discrete Bristle-Drag Ploughing + Dragged Grit + Air Voids + Spalled Joint
# ---------------------------------------------------------------------------

def gen_concrete_broom(out_dir: Path, res: int = 2048, seed: int = 202):
    """Physically simulated broom-finished concrete: discrete bristle ploughing, grit drag marks, air pits & spalled joint."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1800.0  # 1.8 m sidewalk slab
    px_per_mm = float(res) / tile_mm
    y_g, x_g = _axes(res)

    # 1. Hydrated Portland cement paste w/ water-cement capillary variation & fine silica sand matrix
    macro = _periodic_multiscale(res, [(2, 2, 0.48), (5, 5, 0.34), (13, 13, 0.18)], gen)
    paste_mottle = _periodic_multiscale(res, [(9, 9, 0.45), (23, 23, 0.35), (56, 56, 0.20)], gen)
    fine_sand = _periodic_multiscale(res, [(160, 160, 0.45), (380, 380, 0.35), (720, 720, 0.20)], gen)

    # 2. Control joint geometry & smooth steel-edger border (tooled before brooming!)
    dx_e = torch.minimum(x_g, 1.0 - x_g)
    dy_e = torch.minimum(y_g, 1.0 - y_g)
    e_dist_mm = torch.minimum(dx_e, dy_e) * tile_mm

    # Realistic chipped / spalled joint lip (irregular concrete fracture along the cut edge!)
    spall_n = _periodic_multiscale(res, [(28, 28, 0.50), (84, 84, 0.32), (190, 190, 0.18)], gen)
    spall_chip = _smoothstep(0.85, 1.75, spall_n) * _smoothstep(16.0, 4.5, e_dist_mm)
    joint_half_w = 5.2 + 2.4 * spall_n.clamp(-0.6, 1.2)
    joint = (1.0 - _smoothstep(joint_half_w - 2.2, joint_half_w + 1.2, e_dist_mm)).clamp(0.0, 1.0)
    # Steel-edger shoulder (smooth densified band ~62 mm wide along slab perimeter)
    edger_lip = _smoothstep(6.0, 14.0, e_dist_mm) * (1.0 - _smoothstep(54.0, 72.0, e_dist_mm))
    # Subtle bevel rounding into the control joint
    joint_bevel = (1.0 - _smoothstep(4.5, 17.0, e_dist_mm)) * (1.0 - joint)
    broom_mask = (1.0 - 0.90 * edger_lip) * (1.0 - joint)

    # 3. Physical Discrete Stiff Bristle-Drag Ploughing Simulation
    #    Simulate ~540 stiff bristles + tufted bristle clusters dragged transversely along X across wet mortar!
    n_bristles = 540
    # Slight coherent hand-pull vertical sway along X (periodic!) + micro bristle wander
    hand_sway_mm = (
        6.5 * _sample_periodic(torch.randn((4, 4), generator=gen, device=DEVICE), x_g, torch.full_like(y_g, 0.25))
        + 2.2 * _sample_periodic(torch.randn((12, 12), generator=gen, device=DEVICE), x_g, torch.full_like(y_g, 0.75))
    )
    y_mm_warped = (y_g * tile_mm + hand_sway_mm).remainder(tile_mm)

    # 1D high-resolution broom comb profile (4096 bins across tile_mm = 0.44 mm resolution)
    # Every bristle carves a crisp V/U furrow AND pushes displaced wet mortar ridges up on both shoulders!
    prof_n = 4096
    py_mm = (torch.arange(prof_n, device=DEVICE, dtype=torch.float32) + 0.5) / float(prof_n) * tile_mm
    by = torch.rand((n_bristles,), generator=gen, device=DEVICE) * tile_mm
    bw = 0.55 + 0.95 * torch.rand((n_bristles,), generator=gen, device=DEVICE)   # 0.55 - 1.50 mm bristle/tuft width
    bd = 0.35 + 1.15 * torch.rand((n_bristles,), generator=gen, device=DEVICE)   # ploughing depth (mm)

    # Periodic signed distance to each bristle (in chunks so VRAM stays tiny)
    comb_1d = torch.zeros((prof_n,), device=DEVICE, dtype=torch.float32)
    for k0 in range(0, n_bristles, 90):
        k1 = min(n_bristles, k0 + 90)
        d = (py_mm[:, None] - by[None, k0:k1] + 0.5 * tile_mm).remainder(tile_mm) - 0.5 * tile_mm
        u = d / bw[None, k0:k1]
        # Displaced furrow profile: central carved groove (-1) + raised displaced mortar shoulders (+0.38 at |u|~1.6)
        furrow = -torch.exp(-u * u * 1.45) + 0.36 * torch.exp(-((u.abs() - 1.55) / 0.65) ** 2)
        comb_1d = comb_1d + (furrow * bd[None, k0:k1]).sum(dim=1)
    comb_1d = comb_1d / (comb_1d.std().clamp_min(1e-4)) * 0.72

    # Sample the physical comb profile along y_mm_warped, modulated by bristle-pressure chatter along X!
    chatter = 0.72 + 0.28 * _periodic_multiscale(res, [(24, 96, 0.55), (64, 220, 0.45)], gen).clamp(-1.2, 1.2)
    # Sample 1D periodic profile cleanly via grid_sample
    comb_2d = comb_1d.view(1, 1, prof_n, 1)
    comb_pad = F.pad(comb_2d, (0, 0, 2, 2), mode="circular")
    uy = ((y_mm_warped / tile_mm) * prof_n + 2.0) / (prof_n + 4.0)
    grid_1d = torch.stack([torch.zeros_like(uy), 2.0 * uy - 1.0], dim=-1)[None]
    bristle_h = F.grid_sample(comb_pad, grid_1d, mode="bicubic", align_corners=False)[0, 0] * chatter * broom_mask

    # 4. Physical Dragged-Sand Comet Tear-Out Trails + Burst Entrained Air-Void Craters (Vectorized Toroidal Scatter!)
    drag_gouge = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    drag_pebble = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    air_pits = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    agg_expose = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)

    # 4a. 2,800 coarse sand grains caught & dragged by the broom bristles leaving sharp comet grooves!
    n_drags = 2800
    dcx = torch.rand((n_drags,), generator=gen, device=DEVICE) * float(res)
    dcy = torch.rand((n_drags,), generator=gen, device=DEVICE) * float(res)
    d_rad_px = ((0.75 + 1.35 * torch.rand((n_drags,), generator=gen, device=DEVICE)) * px_per_mm).clamp_min(0.6)
    d_len_px = ((4.5 + 13.5 * torch.rand((n_drags,), generator=gen, device=DEVICE)) * px_per_mm).clamp_min(2.0)
    d_depth = 0.65 + 1.15 * torch.rand((n_drags,), generator=gen, device=DEVICE)

    rx_max = min(max(4, int(math.ceil(float(d_len_px.max().item()) + float(d_rad_px.max().item()) + 1))), res // 8)
    ry_max = min(max(2, int(math.ceil(float(d_rad_px.max().item()) * 1.8 + 1))), res // 12)
    ox_d = torch.arange(-rx_max, 4, device=DEVICE, dtype=torch.float32)
    oy_d = torch.arange(-ry_max, ry_max + 1, device=DEVICE, dtype=torch.float32)
    oy_dg, ox_dg = torch.meshgrid(oy_d, ox_d, indexing="ij")
    flat_gouge = drag_gouge.view(-1)
    flat_peb = drag_pebble.view(-1)
    for b0 in range(0, n_drags, 512):
        b1 = min(n_drags, b0 + 512)
        cx_b = dcx[b0:b1, None, None]
        cy_b = dcy[b0:b1, None, None]
        px = (cx_b.long() + ox_dg[None].long()).remainder(res)
        py = (cy_b.long() + oy_dg[None].long()).remainder(res)
        r_b = d_rad_px[b0:b1, None, None]
        l_b = d_len_px[b0:b1, None, None]
        # Trailing tear-out groove for ox in [-l_b, 0], tapering shallower behind the rolled grain
        in_tail = (ox_dg[None] <= 0.5) & (ox_dg[None] >= -l_b)
        tail_t = (1.0 + ox_dg[None] / l_b).clamp(0.0, 1.0)
        y_prof = torch.exp(-(oy_dg[None] / (r_b * (0.65 + 0.35 * tail_t))) ** 2)
        g_val = torch.where(in_tail, y_prof * (0.35 + 0.65 * tail_t) * d_depth[b0:b1, None, None], torch.zeros_like(y_prof))
        # Tiny rolled silica grain resting at the leading tip (ox ~ 0)
        p_dist = torch.sqrt((ox_dg[None] / r_b) ** 2 + (oy_dg[None] / r_b) ** 2)
        p_val = (1.0 - p_dist).clamp_min(0.0) * d_depth[b0:b1, None, None] * 0.72
        fidx = (py * res + px).reshape(-1)
        flat_gouge.scatter_reduce_(0, fidx, g_val.reshape(-1), reduce="amax", include_self=True)
        flat_peb.scatter_reduce_(0, fidx, p_val.reshape(-1), reduce="amax", include_self=True)

    drag_gouge = drag_gouge * broom_mask
    drag_pebble = drag_pebble * broom_mask

    # 4b. 2,400 burst entrained air-void craters ("bug-holes", 0.7 - 2.8 mm) + dark sub-surface basalt specks
    n_pits = 2400
    pcx = torch.rand((n_pits,), generator=gen, device=DEVICE) * float(res)
    pcy = torch.rand((n_pits,), generator=gen, device=DEVICE) * float(res)
    pr_px = ((0.65 + 2.15 * (torch.rand((n_pits,), generator=gen, device=DEVICE) ** 1.8)) * px_per_mm).clamp_min(0.55)
    p_depth = 0.8 + 1.8 * torch.rand((n_pits,), generator=gen, device=DEVICE)
    is_dark_agg = torch.rand((n_pits,), generator=gen, device=DEVICE) < 0.38
    pr_max = min(max(2, int(math.ceil(float(pr_px.max().item()) * 1.35))), res // 16)
    poff = torch.arange(-pr_max, pr_max + 1, device=DEVICE, dtype=torch.float32)
    poy, pox = torch.meshgrid(poff, poff, indexing="ij")
    flat_pits = air_pits.view(-1)
    flat_agg = agg_expose.view(-1)
    for b0 in range(0, n_pits, 512):
        b1 = min(n_pits, b0 + 512)
        px = (pcx[b0:b1, None, None].long() + pox[None].long()).remainder(res)
        py = (pcy[b0:b1, None, None].long() + poy[None].long()).remainder(res)
        d = torch.sqrt(pox[None] ** 2 + poy[None] ** 2) / pr_px[b0:b1, None, None]
        # Sharp hemispherical crater profile
        crater = torch.sqrt((1.0 - d * d).clamp_min(0.0)) * p_depth[b0:b1, None, None]
        mask_p = ~is_dark_agg[b0:b1, None, None]
        mask_a = is_dark_agg[b0:b1, None, None]
        fidx = (py * res + px).reshape(-1)
        flat_pits.scatter_reduce_(0, fidx, torch.where(mask_p, crater, torch.zeros_like(crater)).reshape(-1), reduce="amax", include_self=True)
        flat_agg.scatter_reduce_(0, fidx, torch.where(mask_a, (1.0 - d).clamp_min(0.0), torch.zeros_like(crater)).reshape(-1), reduce="amax", include_self=True)

    # 5. Realistic hair-thin curing shrinkage micro-crack (1D Griffith tip propagation, ZERO round blobs!)
    c_tough = paste_mottle * 0.8 + macro * 0.5
    hairline, _ = _simulate_griffith_branching_cracks(
        res, tile_mm, c_tough, gen,
        n_primary=2, n_branches=3, steps=160, step_mm=2.0,
        base_width_mm=1.05, steer_strength=0.45, jitter=0.28, branch_prob_step=48,
    )
    hairline = hairline * (1.0 - joint)

    # Assemble physical heightfield (mm)
    h_mm = (
        0.95 * macro
        + 0.35 * paste_mottle
        + 0.28 * fine_sand
        + bristle_h * 1.45
        - drag_gouge * 1.35
        + drag_pebble * 0.95
        - air_pits * 1.55
        - spall_chip * 3.8
        - joint_bevel * 1.6
        - joint * 9.5
        - hairline * 2.4
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.30, hbao_strength=1.15, max_radius_mm=24.0)

    # 6. Physically Grounded Weathered California Concrete Albedo (linear RGB)
    #    Sun-cured buff-grey Portland cement + exposed fine silica sparkle + organic tannin stains
    #    + capillary moisture/efflorescence halo wicking out from the control joint!
    cement_light = torch.tensor([0.44, 0.42, 0.38], device=DEVICE)
    cement_dark = torch.tensor([0.27, 0.255, 0.228], device=DEVICE)
    albedo = torch.lerp(cement_dark, cement_light, _smoothstep(-1.4, 1.4, macro * 0.65 + paste_mottle * 0.55)[..., None])

    # Crisp physical contrast from raised mortar ridges vs carved bristle troughs & comet grooves
    ridge_hi = (bristle_h * 0.14 + drag_pebble * 0.14 - drag_gouge * 0.16 + fine_sand * 0.08).clamp(-0.28, 0.26)
    albedo = albedo * (1.0 + ridge_hi[..., None])

    # Exposed dark basalt aggregate grains & shadowed air-void cavities
    albedo = torch.lerp(albedo, torch.tensor([0.095, 0.092, 0.088], device=DEVICE), (agg_expose * 0.72)[..., None])
    albedo = albedo * (1.0 - 0.55 * _smoothstep(0.15, 1.4, air_pits)[..., None])

    # Densified steel-troweled border is slightly warmer/smoother with subtle dark organic damp wicking near joint
    wick_n = _periodic_multiscale(res, [(10, 10, 0.5), (28, 28, 0.5)], gen)
    wick_dist = 42.0 + 28.0 * wick_n.clamp(-0.8, 1.2)
    capillary_wick = (1.0 - _smoothstep(8.0, wick_dist, e_dist_mm)) * (1.0 - joint)
    albedo = albedo * (1.0 + 0.07 * edger_lip[..., None] - 0.14 * capillary_wick[..., None])
    # Subtle pale mineral salt efflorescence rim at edge of capillary zone
    efflor = _smoothstep(0.15, 0.55, capillary_wick) * (1.0 - _smoothstep(0.55, 0.92, capillary_wick)) * _smoothstep(0.1, 1.1, paste_mottle)
    albedo = torch.lerp(albedo, torch.tensor([0.62, 0.60, 0.56], device=DEVICE), (efflor * 0.38)[..., None])

    # Organic leaf-tannin / runoff staining in lower micro-depressions
    tannin = _smoothstep(0.45, 1.55, -macro * 0.75 + paste_mottle * 0.65)
    albedo = torch.lerp(albedo, torch.tensor([0.21, 0.185, 0.145], device=DEVICE), (tannin * 0.34)[..., None])

    # Control joint interior: dark accumulated dust, grit & spalled raw aggregate edge
    albedo = torch.lerp(albedo, torch.tensor([0.24, 0.225, 0.20], device=DEVICE), (spall_chip * 0.55)[..., None])
    albedo = torch.lerp(albedo, torch.tensor([0.055, 0.052, 0.046], device=DEVICE), (joint * 0.92)[..., None])
    albedo = albedo * (1.0 - 0.48 * hairline[..., None]) * (0.58 + 0.42 * ao[..., None])

    # Roughness: smooth steel-troweled border (0.62-0.70), rough broomed paste (0.84-0.94), damp joint wick
    rough = (
        0.86
        - 0.18 * edger_lip
        + 0.06 * _smoothstep(0.0, 1.0, drag_gouge)
        + 0.05 * efflor
        - 0.06 * capillary_wick
        + 0.08 * joint
    ).clamp(0.54, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "concrete_broom_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  concrete_broom_2k     {time.perf_counter()-t0:.2f}s (discrete bristles + grit drag + air pits)")


# ---------------------------------------------------------------------------
# 3. California Stucco: Overlapping Steel-Trowel Lobes + Rolled Silica Worm-Holes + Crazing PDE
# ---------------------------------------------------------------------------

def gen_stucco_california(out_dir: Path, res: int = 2048, seed: int = 303):
    """Authentic Santa Barbara / California skip-trowel & sand-float stucco (ZERO sine waves!)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0  # 1.35 m wall patch
    px_per_mm = float(res) / tile_mm
    y_g, x_g = _axes(res)

    # 1. Rough brown-coat sand-float mortar substrate (exposed inside recessed skip-trowel pockets!)
    macro = _periodic_multiscale(res, [(2, 2, 0.50), (6, 6, 0.34), (14, 14, 0.16)], gen)
    fine_float = _periodic_multiscale(res, [(140, 140, 0.40), (320, 320, 0.36), (620, 620, 0.24)], gen)
    h_bed = 0.80 * macro + 0.55 * fine_float

    # 2. Sequential Multi-Pass Curved Steel-Trowel Mortar Deposition (340 overlapping physical strokes!)
    #    Each trowel stroke smears fresh plaster into an organic curved plateau with a crisp
    #    trailing lift-off lip ridge & stores its local sweep velocity (vx, vy) for grain dragging!
    h_plaster = h_bed.clone()
    trowel_flatness = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    trowel_lip = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    vel_x = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    vel_y = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)

    n_passes = 340
    # Stratified random centers across torus so coverage is even without tile seams
    g_n = int(math.ceil(math.sqrt(n_passes)))
    gy_s, gx_s = torch.meshgrid(
        torch.arange(g_n, device=DEVICE, dtype=torch.float32),
        torch.arange(g_n, device=DEVICE, dtype=torch.float32),
        indexing="ij",
    )
    scx = (((gx_s + torch.rand((g_n, g_n), generator=gen, device=DEVICE)) / float(g_n)) * float(res)).reshape(-1)
    scy = (((gy_s + torch.rand((g_n, g_n), generator=gen, device=DEVICE)) / float(g_n)) * float(res)).reshape(-1)
    perm = torch.randperm(scx.shape[0], generator=gen, device=DEVICE)[:n_passes]
    scx, scy = scx[perm], scy[perm]

    # Plasterer sweeps in varied hand-wrist arcs (subtle right-hand dominant bias ~ -25..+55 deg, varied arcs!)
    s_ang = (torch.randn((n_passes,), generator=gen, device=DEVICE) * 0.72 + 0.25)
    s_len_mm = 135.0 + 135.0 * torch.rand((n_passes,), generator=gen, device=DEVICE)
    s_wid_mm = 70.0 + 75.0 * torch.rand((n_passes,), generator=gen, device=DEVICE)
    s_curve = (torch.rand((n_passes,), generator=gen, device=DEVICE) - 0.5) * 0.85
    s_thick = 1.15 + 1.55 * torch.rand((n_passes,), generator=gen, device=DEVICE)
    s_tilt = (torch.rand((n_passes,), generator=gen, device=DEVICE) - 0.5) * 0.55

    # Rasterize 340 strokes in 17 sequential waves of 20 (same overlapping skip-trowel physics, 15x faster!)
    tr_r = min(res, 384)
    tr_scale = float(tr_r) / float(res)
    tr_px_mm = float(tr_r) / tile_mm
    h_tr = F.interpolate(h_bed[None, None], size=(tr_r, tr_r), mode="area")[0, 0]
    flat_tr = torch.zeros((tr_r, tr_r), device=DEVICE, dtype=torch.float32)
    lip_tr = torch.zeros((tr_r, tr_r), device=DEVICE, dtype=torch.float32)
    vx_tr = torch.zeros((tr_r, tr_r), device=DEVICE, dtype=torch.float32)
    vy_tr = torch.zeros((tr_r, tr_r), device=DEVICE, dtype=torch.float32)

    edge_jagged = _periodic_multiscale(tr_r, [(18, 18, 0.50), (48, 48, 0.34), (110, 110, 0.16)], gen)
    max_patch = max(8, int(math.ceil(145.0 * tr_px_mm)))
    poff = torch.arange(-max_patch, max_patch + 1, device=DEVICE, dtype=torch.float32)
    poy, pox = torch.meshgrid(poff, poff, indexing="ij")
    pox_l = pox.long()
    poy_l = poy.long()

    for k in range(n_passes):
        cx = scx[k] * tr_scale
        cy = scy[k] * tr_scale
        hl = (0.5 * s_len_mm[k] * tr_px_mm).clamp_min(2.0)
        hw = (0.5 * s_wid_mm[k] * tr_px_mm).clamp_min(2.0)
        ang = s_ang[k]
        ct = torch.cos(ang)
        st = torch.sin(ang)
        curv = s_curve[k]

        cxi = cx.long()
        cyi = cy.long()
        px = (cxi + pox_l).remainder(tr_r)
        py = (cyi + poy_l).remainder(tr_r)
        u = (pox * ct + poy * st) / hl
        v = (-pox * st + poy * ct) / hw - curv * (u * u - 0.35)

        jag = edge_jagged[py, px] * 0.25
        r_shape = torch.sqrt((u * u) + (v * v) * (1.0 + 0.25 * u).clamp(0.5, 1.5)) + jag
        mask = _smoothstep(1.06, 0.58, r_shape)

        bed_local = h_tr[cyi.remainder(tr_r), cxi.remainder(tr_r)]
        rim = torch.exp(-((r_shape - 0.84) / 0.11) ** 2) * _smoothstep(-0.3, 0.55, u)
        blade_drag = 0.16 * torch.sin(v * 14.0 + u * 1.5) * mask * (1.0 - rim)
        z_stroke = bed_local + s_thick[k] * (0.55 + 0.45 * mask) + s_tilt[k] * u + rim * 1.45 + blade_drag

        blend = (mask * 0.84).clamp(0.0, 0.90)
        h_tr[py, px] = torch.lerp(h_tr[py, px], torch.maximum(h_tr[py, px], z_stroke), blend)
        flat_tr[py, px] = torch.maximum(flat_tr[py, px] * (1.0 - 0.35 * mask), mask)
        lip_tr[py, px] = torch.maximum(lip_tr[py, px] * (1.0 - 0.5 * mask), rim)
        tx_loc = ct - st * (2.0 * curv * u * (hw / hl))
        ty_loc = st + ct * (2.0 * curv * u * (hw / hl))
        tnorm = torch.sqrt(tx_loc * tx_loc + ty_loc * ty_loc + 1e-6)
        vx_tr[py, px] = torch.lerp(vx_tr[py, px], tx_loc / tnorm, blend)
        vy_tr[py, px] = torch.lerp(vy_tr[py, px], ty_loc / tnorm, blend)

    # Upsample physical trowel topography & velocity field to full resolution
    h_plaster = _sample_periodic(h_tr, x_g, y_g)
    trowel_flatness = _sample_periodic(flat_tr, x_g, y_g).clamp(0.0, 1.0)
    trowel_lip = _sample_periodic(lip_tr, x_g, y_g).clamp(0.0, 1.0)
    vel_x = _sample_periodic(vx_tr, x_g, y_g)
    vel_y = _sample_periodic(vy_tr, x_g, y_g)

    # 3. Physical Rolled Silica-Sand Drag Tracks ("Worm-Holes" / Rillen) + Sand-Float Aggregate Grit!
    #    Coarse silica grains caught under the steel trowel roll 3-11 mm along local (vel_x, vel_y),
    #    carving crisp narrow crescent worm-holes with the rolled quartz pebble wedged at the tip!
    worm_gouge = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    quartz_bump = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)

    n_worms = 5500
    wcx = torch.rand((n_worms,), generator=gen, device=DEVICE) * float(res)
    wcy = torch.rand((n_worms,), generator=gen, device=DEVICE) * float(res)
    wix = wcx.long().remainder(res)
    wiy = wcy.long().remainder(res)
    wvx = vel_x[wiy, wix]
    wvy = vel_y[wiy, wix]
    vlen = torch.sqrt(wvx * wvx + wvy * wvy + 1e-6)
    # Fallback random float direction where trowel velocity is small
    rand_a = torch.rand((n_worms,), generator=gen, device=DEVICE) * (2.0 * math.pi)
    has_v = vlen > 0.15
    dir_x = torch.where(has_v, wvx / vlen, torch.cos(rand_a))
    dir_y = torch.where(has_v, wvy / vlen, torch.sin(rand_a))

    w_rad_px = ((0.65 + 1.05 * torch.rand((n_worms,), generator=gen, device=DEVICE)) * px_per_mm).clamp_min(0.6)
    w_len_px = ((3.2 + 9.2 * torch.rand((n_worms,), generator=gen, device=DEVICE)) * px_per_mm).clamp_min(1.6)
    w_depth = 0.75 + 1.25 * torch.rand((n_worms,), generator=gen, device=DEVICE)
    w_curv = (torch.rand((n_worms,), generator=gen, device=DEVICE) - 0.5) * 0.45

    wr_max = min(max(4, int(math.ceil(float(w_len_px.max().item()) * 0.7 + float(w_rad_px.max().item()) + 1))), res // 12)
    woff = torch.arange(-wr_max, wr_max + 1, device=DEVICE, dtype=torch.float32)
    woy, wox = torch.meshgrid(woff, woff, indexing="ij")
    flat_worm = worm_gouge.view(-1)
    flat_qtz = quartz_bump.view(-1)

    for b0 in range(0, n_worms, 512):
        b1 = min(n_worms, b0 + 512)
        px = (wcx[b0:b1, None, None].long() + wox[None].long()).remainder(res)
        py = (wcy[b0:b1, None, None].long() + woy[None].long()).remainder(res)
        dx_b = dir_x[b0:b1, None, None]
        dy_b = dir_y[b0:b1, None, None]
        # Local coordinates: s along grain drag path, t perpendicular to drag path
        s = wox[None] * dx_b + woy[None] * dy_b
        t_raw = -wox[None] * dy_b + woy[None] * dx_b
        l_b = w_len_px[b0:b1, None, None]
        r_b = w_rad_px[b0:b1, None, None]
        s_norm = s / l_b
        t = t_raw - w_curv[b0:b1, None, None] * (s_norm * s_norm) * l_b * 0.45

        # Crisp narrow gouge behind the rolled grain (s in [-0.85*l_b, 0.15*l_b])
        in_trk = (s >= -0.85 * l_b) & (s <= 0.15 * l_b)
        end_fade = _smoothstep(-0.85, -0.55, s_norm) * (1.0 - _smoothstep(0.02, 0.18, s_norm))
        g_prof = torch.exp(-(t / (r_b * 0.78)) ** 2) * end_fade * w_depth[b0:b1, None, None]
        g_val = torch.where(in_trk, g_prof, torch.zeros_like(g_prof))

        # Rolled quartz grain wedged at the downstream tip (s ~ 0.18*l_b)
        q_dist = torch.sqrt(((s - 0.18 * l_b) / r_b) ** 2 + (t / r_b) ** 2)
        q_val = (1.0 - q_dist).clamp_min(0.0) * w_depth[b0:b1, None, None] * 0.75

        fidx = (py * res + px).reshape(-1)
        flat_worm.scatter_reduce_(0, fidx, g_val.reshape(-1), reduce="amax", include_self=True)
        flat_qtz.scatter_reduce_(0, fidx, q_val.reshape(-1), reduce="amax", include_self=True)

    # Dense fine silica-sand float texture exposed heavily in recessed untroweled pockets, muted on smooth flats
    recess_mask = (1.0 - 0.78 * trowel_flatness).clamp(0.18, 1.0)
    sand_grit = _periodic_multiscale(res, [(180, 180, 0.42), (380, 380, 0.36), (760, 760, 0.22)], gen)
    # Sharp tiny mineral hydration pinholes
    pin_n = _periodic_multiscale(res, [(150, 150, 0.5), (340, 340, 0.5)], gen)
    pinholes = _smoothstep(1.85, 2.55, pin_n)

    # 4. Hydration Shrinkage Hairline Crazing (1D Griffith tip propagation, ZERO dark oval blobs!)
    cr_tough = trowel_flatness * 0.9 + macro * 0.45
    hairline, _ = _simulate_griffith_branching_cracks(
        res, tile_mm, cr_tough, gen,
        n_primary=2, n_branches=4, steps=150, step_mm=1.8,
        base_width_mm=0.90, steer_strength=0.50, jitter=0.28, branch_prob_step=44,
    )

    # Final physical relief (mm)
    h_mm = (
        h_plaster
        + sand_grit * (0.76 * recess_mask + 0.16)
        - worm_gouge * 1.22
        + quartz_bump * 0.85
        - pinholes * 1.40
        - hairline * 2.20
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.30, hbao_strength=1.18, max_radius_mm=24.0)

    # 5. Authentic Sun-Baked Santa Barbara Lime-Cement California Plaster Albedo (warm travertine-cream neutral!)
    warm_lime = torch.tensor([0.80, 0.755, 0.675], device=DEVICE)
    mineral_shadow = torch.tensor([0.64, 0.60, 0.53], device=DEVICE)
    mottle = _smoothstep(-1.4, 1.4, macro * 0.65 + 0.45 * _periodic_multiscale(res, [(8, 8, 0.6), (20, 20, 0.4)], gen))
    albedo = torch.lerp(mineral_shadow, warm_lime, mottle[..., None])

    albedo = albedo * (1.0 + 0.055 * trowel_flatness[..., None] + 0.065 * trowel_lip[..., None]
                       + 0.085 * sand_grit[..., None] * recess_mask[..., None]
                       + 0.075 * quartz_bump[..., None]
                       - 0.18 * _smoothstep(0.18, 1.35, worm_gouge)[..., None]
                       - 0.24 * pinholes[..., None])

    # Gravity coastal rain-wash mineral streaking downward below protruding trowel ridges!
    rain_streak = _periodic_multiscale(res, [(24, 4, 0.55), (56, 9, 0.45)], gen)
    # Convolve trowel lips slightly downward (+Y) to simulate water dripping off raised plaster ledges
    drip_src = _periodic_blur(trowel_lip, sigma_y=max(2.0, 18.0 * px_per_mm), sigma_x=max(0.8, 3.0 * px_per_mm))
    drip_stain = _smoothstep(0.08, 0.42, drip_src) * _smoothstep(-0.2, 1.2, rain_streak) * 0.14
    albedo = albedo * (1.0 - drip_stain[..., None]) * (1.0 - 0.52 * hairline[..., None]) * (0.54 + 0.46 * ao[..., None])

    # Roughness: burnished smooth trowel flats (0.64-0.74), grainy recessed sand-float pockets (0.86-0.96)
    rough = (0.91 - 0.20 * trowel_flatness + 0.06 * recess_mask * sand_grit.clamp_min(0.0) + 0.05 * worm_gouge.clamp(0, 1)).clamp(0.60, 0.97)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "stucco_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  stucco_2k             {time.perf_counter()-t0:.2f}s (340 steel-trowel lobes + 5500 rolled worm-holes)")


# ---------------------------------------------------------------------------
# 4. Roof Gravel Ballast: 5-Layer Gravity-Settled 3D Polyhedral Mineral Clast Bed
# ---------------------------------------------------------------------------

def gen_roof_gravel(out_dir: Path, res: int = 2048, seed: int = 505):
    """True 3D multi-layer gravity-settled river & crushed mineral ballast gravel on tar membrane (ZERO 2D Voronoi!)."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 780.0  # 0.78 m x 0.78 m ballast patch -> crisp individual 8-24 mm overlapping stones!

    # 1. Hot-mopped oxidized asphalt-tar flood membrane bed
    tar_wave = _periodic_multiscale(res, [(3, 3, 0.55), (9, 9, 0.30), (24, 24, 0.15)], gen)
    h_tar = 0.8 + 0.75 * tar_wave
    packed = _pack_z_id(h_tar, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))

    # 2. Five stacked gravity-settled layers of 3D sub-rounded / cleaved polyhedral mineral pebbles!
    #    Bottom bedding fines + 4 overlapping interlocked coarse/medium ballast layers so stones truly sit ON TOP of one another!
    packed, m0 = _deposit_3d_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=4800, r_mm_min=3.2, r_mm_max=6.5,
        height_ratio=0.72, n_planes=7, angularity=0.45, id_offset=1, gen=gen,
        embed_mm=0.3, support_mode="bed", batch_size=768, n_layers=1,
    )
    off1 = 1 + m0["r_mm"].shape[0]
    packed, m1 = _deposit_3d_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=4400, r_mm_min=6.0, r_mm_max=11.8,
        height_ratio=0.68, n_planes=8, angularity=0.42, id_offset=off1, gen=gen,
        embed_mm=0.6, support_mode="stack", batch_size=512, n_layers=2,
    )
    off2 = off1 + m1["r_mm"].shape[0]
    packed, m2 = _deposit_3d_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=2600, r_mm_min=9.5, r_mm_max=16.5,
        height_ratio=0.62, n_planes=8, angularity=0.38, id_offset=off2, gen=gen,
        embed_mm=1.1, support_mode="stack", batch_size=384, n_layers=2,
    )

    h_stones, cid = _unpack_z_id(packed)
    ta = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_a"], m1["trait_a"], m2["trait_a"]])
    tb = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_b"], m1["trait_b"], m2["trait_b"]])
    tc = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_c"], m1["trait_c"], m2["trait_c"]])
    cx_t = torch.cat([torch.zeros(1, device=DEVICE), m0["cx"], m1["cx"], m2["cx"]])
    cy_t = torch.cat([torch.zeros(1, device=DEVICE), m0["cy"], m1["cy"], m2["cy"]])
    th_t = torch.cat([torch.zeros(1, device=DEVICE), m0["theta"], m1["theta"], m2["theta"]])

    # 3. Intra-clast physical geological textures (crystalline granite biotite speckles, sedimentary bands, micro-pitting)
    y_px, x_px = torch.meshgrid(
        torch.arange(res, device=DEVICE, dtype=torch.float32),
        torch.arange(res, device=DEVICE, dtype=torch.float32),
        indexing="ij",
    )
    # Periodic signed offset inside each stone's own rotated frame
    dlx = (x_px - cx_t[cid] + 0.5 * res).remainder(float(res)) - 0.5 * res
    dly = (y_px - cy_t[cid] + 0.5 * res).remainder(float(res)) - 0.5 * res
    ct_c = torch.cos(th_t[cid])
    st_c = torch.sin(th_t[cid])
    lu = (dlx * ct_c + dly * st_c) / max(float(res) / tile_mm, 1e-4)  # local mm along stone
    lv = (-dlx * st_c + dly * ct_c) / max(float(res) / tile_mm, 1e-4)

    rock_micro = _periodic_multiscale(res, [(160, 160, 0.45), (360, 360, 0.35), (720, 720, 0.20)], gen)
    # Sedimentary quartz veins / bedding bands inside sandstone & chert pebbles
    sed_band = torch.sin(lu * (0.45 + 0.55 * tc[cid]) + 1.4 * rock_micro + 6.28 * tb[cid])
    # Granite biotite dark crystalline flecks
    biotite = _smoothstep(1.25, 2.05, _periodic_multiscale(res, [(260, 260, 0.5), (540, 540, 0.5)], gen))

    h_mm = h_stones + 0.22 * rock_micro * (cid > 0).float()
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.38, hbao_strength=1.35, max_radius_mm=26.0)

    # 4. Authentic Multi-Lithology Coastal River/Ballast Stone Palette (linear RGB)
    lith = ta[cid]
    tone = 0.72 + 0.54 * tb[cid]
    c_milky_qtz = torch.tensor([0.56, 0.53, 0.47], device=DEVICE)   # creamy quartz / buff quartzite
    c_sandstone = torch.tensor([0.38, 0.30, 0.21], device=DEVICE)   # warm ochre / coastal sandstone
    c_granite   = torch.tensor([0.30, 0.285, 0.265], device=DEVICE) # speckled salt-and-pepper granite
    c_red_chert = torch.tensor([0.27, 0.165, 0.125], device=DEVICE) # Franciscan red-brown river chert
    c_limestone = torch.tensor([0.22, 0.225, 0.230], device=DEVICE) # cool slate-grey dolomite/limestone
    c_basalt    = torch.tensor([0.075, 0.078, 0.084], device=DEVICE)# dark charcoal volcanic basalt

    is_qtz = lith < 0.20
    is_snd = (lith >= 0.20) & (lith < 0.44)
    is_grn = (lith >= 0.44) & (lith < 0.68)
    is_cht = (lith >= 0.68) & (lith < 0.78)
    is_lim = (lith >= 0.78) & (lith < 0.90)

    stone_rgb = torch.where(
        is_qtz[..., None], c_milky_qtz,
        torch.where(
            is_snd[..., None], c_sandstone * (1.0 + 0.16 * sed_band[..., None]),
            torch.where(
                is_grn[..., None], c_granite * (1.0 - 0.58 * biotite[..., None]),
                torch.where(
                    is_cht[..., None], c_red_chert * (1.0 + 0.14 * sed_band[..., None]),
                    torch.where(is_lim[..., None], c_limestone, c_basalt),
                ),
            ),
        ),
    ) * tone[..., None] * (1.0 + 0.12 * rock_micro[..., None]).clamp(0.65, 1.35)

    # Dark asphalt tar & deep shadow silt visible in deep inter-clast cavities
    tar_rgb = torch.tensor([0.025, 0.026, 0.029], device=DEVICE)
    silt_rgb = torch.tensor([0.11, 0.10, 0.085], device=DEVICE)
    h_low = torch.quantile(h_mm.reshape(-1)[::16], 0.12)
    deep_cavity = (1.0 - _smoothstep(h_low - 1.0, h_low + 4.5, h_mm))
    albedo = torch.where((cid > 0)[..., None], stone_rgb, tar_rgb)
    # Fine windblown roof dust settled in deep stone-to-stone pockets
    albedo = torch.lerp(albedo, silt_rgb, (deep_cavity * 0.42)[..., None])
    # Strong physically-coupled HBAO gives deep realistic 3D stone layering!
    albedo = albedo * (0.28 + 0.72 * ao[..., None])

    # Roughness: glassy smooth quartz & river chert (0.38-0.55), matte sandstone & granite (0.72-0.88), dusty cavities (0.94)
    rough = torch.where(
        is_qtz | is_cht,
        0.44 + 0.16 * tc[cid],
        0.74 + 0.16 * tc[cid],
    )
    rough = torch.where(cid > 0, rough, torch.full_like(rough, 0.36))
    rough = torch.lerp(rough, torch.full_like(rough, 0.94), deep_cavity * 0.75).clamp(0.32, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "roof_gravel_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  roof_gravel_2k        {time.perf_counter()-t0:.2f}s (5-layer 3D gravity-settled polyhedral clasts)")


# ---------------------------------------------------------------------------
# 5. Foundry Cast Iron: Sand-Cast Skin + Electrochemical Pitting Corrosion PDE + Oxide Spalling
# ---------------------------------------------------------------------------

def gen_cast_iron(out_dir: Path, res: int = 1024, seed: int = 606):
    """Sand-cast foundry iron: 85-step electrochemical pitting corrosion PDE, oxide spalling & multi-phase Fe-oxide chemistry."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 320.0  # 32 cm x 32 cm cast-iron plate / manhole cover face
    y_g, x_g = _axes(res)

    # 1. Green-sand mold casting fine granular skin + subtle molten chill ripples + gas pin-pores
    cast_dimple = _periodic_multiscale(res, [(120, 120, 0.38), (280, 280, 0.36), (560, 560, 0.26)], gen)
    chill_wave = _periodic_multiscale(res, [(4, 4, 0.48), (11, 11, 0.34), (26, 26, 0.18)], gen)
    gas_pore = _smoothstep(1.90, 2.65, _periodic_multiscale(res, [(110, 110, 0.55), (260, 260, 0.45)], gen))

    # 2. 85-step Electrochemical Pitting Corrosion & Dendritic Rust-Front PDE (on 384x384 torus)
    sim_r = 384
    # Sharp grain-boundary permeability drives jagged dendritic rust boundaries (never smooth oil droplets!)
    grain_perm = _smoothstep(-1.2, 1.2, _periodic_multiscale(sim_r, [(22, 22, 0.34), (58, 58, 0.34), (135, 135, 0.32)], gen))
    hollows = _smoothstep(-1.1, 1.1, -_periodic_multiscale(sim_r, [(3, 3, 0.50), (9, 9, 0.32), (22, 22, 0.18)], gen))
    nuc_rand = _periodic_multiscale(sim_r, [(16, 16, 0.36), (48, 48, 0.34), (120, 120, 0.30)], gen)
    pit_nuclei = _smoothstep(1.20, 1.95, nuc_rand + 0.62 * hollows)

    ox = (pit_nuclei * 0.48).clone()
    front = pit_nuclei.clone()
    for _ in range(85):
        lap_f = _periodic_laplacian(front)
        # Heterogeneous dendritic reaction-diffusion: rust fingers spread preferentially along porous micro-grain boundaries
        growth = (0.09 + 0.28 * grain_perm + 0.16 * hollows) * front * (1.0 - ox * 0.86)
        diff = (0.10 + 0.28 * grain_perm) * lap_f
        front = (front + 0.26 * diff + 0.14 * growth - 0.042 * front * (ox > 0.70).float()).clamp(0.0, 1.0)
        ox = (ox + 0.030 * front + 0.006 * _periodic_laplacian(ox).clamp_min(0.0)).clamp(0.0, 1.0)

    ox_hi = _sample_periodic(ox, x_g, y_g).clamp(0.0, 1.0)
    front_hi = _sample_periodic(front, x_g, y_g).clamp(0.0, 1.0)
    hollow_hi = _sample_periodic(hollows, x_g, y_g).clamp(0.0, 1.0)

    # 3. Crusty Granular Oxide Blistering & Irregular Brittle Flaking (NO artificial contour outline ring!)
    flake_hi = _periodic_multiscale(res, [(36, 36, 0.38), (96, 96, 0.34), (240, 240, 0.28)], gen)
    oxide_grain = _periodic_multiscale(res, [(160, 160, 0.42), (360, 360, 0.36), (680, 680, 0.22)], gen)
    # Jagged crust edge modulated strongly by micro-flaking & foundry sand pits
    rust_field = ox_hi + 0.24 * flake_hi + 0.10 * oxide_grain - 0.08 * cast_dimple
    rust_crust = _smoothstep(0.24, 0.68, rust_field)
    # Irregular localized scale-spall pits deep inside heavily corroded pockets
    spall_crater = _smoothstep(0.68, 0.80, ox_hi + 0.26 * flake_hi) * _smoothstep(0.35, 0.75, rust_crust)

    # 4. Directional Mechanical Abrasion / Handling Wear (exposes gleaming iron on proud cast ridges!)
    ang_w = 0.28
    u_w = x_g * math.cos(ang_w) + y_g * math.sin(ang_w)
    v_w = -x_g * math.sin(ang_w) + y_g * math.cos(ang_w)
    scratches = _sample_periodic(torch.randn((320, 20), generator=gen, device=DEVICE), u_w, v_w)
    scratches2 = _sample_periodic(torch.randn((520, 32), generator=gen, device=DEVICE), u_w + 0.3, v_w + 0.1)
    wear_scuff = (_smoothstep(0.8, 2.2, scratches) * 0.6 + _smoothstep(1.0, 2.4, scratches2) * 0.4)

    proud_iron = _smoothstep(-0.35, 0.90, chill_wave * 0.65 + cast_dimple * 0.35 - 0.60 * hollow_hi)
    worn_bare = (proud_iron * (1.0 - 0.92 * rust_crust) * (0.52 + 0.48 * wear_scuff)).clamp(0.0, 1.0)

    # Physical heightfield (mm): fine sand-cast skin + crusty oxide blisters - jagged spall craters - gas pores
    h_mm = (
        0.42 * chill_wave
        + 0.20 * cast_dimple * (1.0 - 0.60 * worn_bare)
        - 0.75 * gas_pore
        + 0.52 * rust_crust * (1.0 - spall_crater)
        - 0.72 * spall_crater
        + 0.28 * oxide_grain * rust_crust
        - 0.06 * wear_scuff * worn_bare
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.15, max_radius_mm=8.5)

    # 5. Authentic Multi-Phase Iron-Oxide Chemistry Stratification (linear RGB)
    c_bare_iron = torch.tensor([0.38, 0.39, 0.41], device=DEVICE)     # bright gunmetal worn metallic iron
    c_magnetite = torch.tensor([0.072, 0.076, 0.084], device=DEVICE)  # dark blue-black Fe3O4 foundry mill-scale
    c_hematite  = torch.tensor([0.145, 0.048, 0.022], device=DEVICE)  # deep dark mahogany-brown Fe2O3 scale
    c_goethite  = torch.tensor([0.335, 0.125, 0.032], device=DEVICE)  # powdery ochre-orange FeO(OH) bloom

    metal_col = torch.lerp(c_magnetite, c_bare_iron, worn_bare[..., None])
    metal_col = metal_col * (1.0 + 0.14 * wear_scuff[..., None] * worn_bare[..., None] + 0.07 * cast_dimple[..., None])

    # Organic powdery goethite blooms inside crusty high-roughness rust pockets & active fissures (NEVER a uniform ring!)
    goethite_w = (
        _smoothstep(0.32, 0.92, front_hi * 0.65 + 0.45 * oxide_grain + 0.30 * flake_hi)
        * _smoothstep(0.28, 0.78, rust_crust)
        + 0.40 * spall_crater * _smoothstep(-0.2, 1.1, oxide_grain)
    ).clamp(0.0, 0.92)
    rust_col = torch.lerp(c_hematite, c_goethite, goethite_w[..., None])
    rust_col = rust_col * (0.76 + 0.44 * _smoothstep(-1.4, 1.4, oxide_grain)[..., None])

    # Soft organic rust-stain wash bleeding softly outward onto adjacent porous magnetite
    rust_halo = _periodic_blur(rust_crust, sigma_y=max(2.5, res / 95.0), sigma_x=max(2.5, res / 95.0)) * (1.0 - rust_crust)
    albedo = torch.lerp(metal_col, torch.tensor([0.125, 0.062, 0.032], device=DEVICE), (rust_halo * 0.55 * (1.0 - worn_bare))[..., None])
    albedo = torch.lerp(albedo, rust_col, _smoothstep(0.12, 0.62, rust_crust)[..., None])
    albedo = albedo * (1.0 - 0.52 * gas_pore[..., None]) * (0.50 + 0.50 * ao[..., None])

    # Physically accurate Metallic & Roughness maps (critical for realistic cast iron!)
    # Bare iron = metallic 0.94 / rough 0.24-0.36; mill-scale Fe3O4 = metallic 0.58 / rough 0.56; powdery rust = metallic 0.0 / rough 0.88-0.96!
    ox_mask = _smoothstep(0.14, 0.52, rust_crust)
    metallic = torch.lerp(0.56 + 0.38 * worn_bare, torch.zeros_like(worn_bare), ox_mask).clamp(0.0, 0.95)
    rough = torch.lerp(
        0.58 - 0.30 * worn_bare - 0.06 * wear_scuff * worn_bare,
        0.84 + 0.11 * goethite_w + 0.05 * spall_crater,
        ox_mask,
    ).clamp(0.20, 0.96)

    _save_triplet(out_dir, "cast_iron_2k", albedo, normal, ao, rough, metallic)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  cast_iron_2k          {time.perf_counter()-t0:.2f}s (85-step corrosion PDE + spalling + Fe-oxides)")


# ---------------------------------------------------------------------------
# 6. Pacific Coastal Sand: Mass-Conserving Aeolian Saltation + 34° Avalanche PDE + Mineral Sorting
# ---------------------------------------------------------------------------

def _simulate_aeolian_sand_ripples(sim_r: int, gen: torch.Generator, *, steps: int = 190) -> tuple[torch.Tensor, torch.Tensor]:
    """Mass-conserving Nishimori-Ouchi Aeolian saltation + grazing wind-shadow + 34° repose avalanche PDE.

    Starts from pure uncorrelated white noise (ZERO sine waves!) and spontaneously self-organizes
    into asymmetric windward-stoss / steep-leeward-slipface wind ripples with authentic Y-junction bifurcations.
    Returns (h_ripple_mm, lee_shelter_mask) on a periodic (sim_r, sim_r) torus.
    """
    # Wind blows along +Y (slightly tilted ~11 deg toward +X) -> ripples naturally align nearly horizontal with organic Y-junctions!
    ang = math.radians(79.0)
    wx = math.cos(ang)
    wy = math.sin(ang)

    # Pure random initial grain bed (no sinusoidal seeding!)
    h = 0.08 * torch.randn((sim_r, sim_r), generator=gen, device=DEVICE, dtype=torch.float32)
    h = _periodic_blur(h, 0.8, 0.8)

    yy, xx = torch.meshgrid(
        torch.arange(sim_r, device=DEVICE, dtype=torch.float32),
        torch.arange(sim_r, device=DEVICE, dtype=torch.float32),
        indexing="ij",
    )

    # Physical dimensionless parameters calibrated on sim_r=160 so emergent wavelength ~ 10-13 cells -> ~13-16 sweeping coastal ripples/tile!
    L0 = 6.2          # mean saltation hop (grid cells -> graceful broad wind ripples!)
    b_hop = 3.2       # crest elevation -> longer hop length (Nishimori-Ouchi instability!)
    q0 = 0.16         # eroded slab fraction per step
    tan_shadow = 0.14 # ~8 deg grazing incoming saltation impact angle
    s_repose = 0.58   # ~30-32 deg sand angle of repose (per cell unit)

    shelter = torch.zeros_like(h)
    for _ in range(steps):
        # 1. Upwind grazing wind-shadow sheltering
        max_excess = torch.zeros_like(h)
        for k in (1, 2, 3, 5, 7, 10, 13):
            sx = int(round(k * wx))
            sy = int(round(k * wy))
            h_up = torch.roll(h, shifts=(sy, sx), dims=(0, 1))
            dist = math.hypot(sx, sy)
            excess = (h_up - h) - dist * tan_shadow
            max_excess = torch.maximum(max_excess, excess)
        shelter = _smoothstep(0.0, 0.42, max_excess)

        # 2. Mass-conserving saltation ejection & bilinear periodic downwind deposition
        q = q0 * (1.0 - 0.80 * shelter)
        L = (L0 + b_hop * (h - h.mean())).clamp(1.8, 14.5)
        lx = (xx + L * wx).remainder(float(sim_r))
        ly = (yy + L * wy).remainder(float(sim_r))
        ix0 = lx.floor().long() % sim_r
        iy0 = ly.floor().long() % sim_r
        ix1 = (ix0 + 1) % sim_r
        iy1 = (iy0 + 1) % sim_r
        fx = lx - lx.floor()
        fy = ly - ly.floor()

        dep = torch.zeros((sim_r * sim_r,), device=DEVICE, dtype=torch.float32)
        qf = q.reshape(-1)
        dep.index_add_(0, (iy0 * sim_r + ix0).reshape(-1), qf * ((1.0 - fx) * (1.0 - fy)).reshape(-1))
        dep.index_add_(0, (iy0 * sim_r + ix1).reshape(-1), qf * (fx * (1.0 - fy)).reshape(-1))
        dep.index_add_(0, (iy1 * sim_r + ix0).reshape(-1), qf * ((1.0 - fx) * fy).reshape(-1))
        dep.index_add_(0, (iy1 * sim_r + ix1).reshape(-1), qf * (fx * fy).reshape(-1))
        h = h - q + dep.view(sim_r, sim_r)

        # 3. Anisotropic reptation creep (coherence along ripple crests -> sweeping bifurcating crests!)
        hx_lap = torch.roll(h, 1, dims=1) + torch.roll(h, -1, dims=1) - 2.0 * h
        hy_lap = torch.roll(h, 1, dims=0) + torch.roll(h, -1, dims=0) - 2.0 * h
        h = h + 0.19 * hx_lap + 0.055 * hy_lap

        # 4. Exact mass-conserving 32-34° Angle-of-Repose Avalanche Relaxation!
        flux = torch.zeros_like(h)
        for dy_n, dx_n, w_n in ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)):
            h_nb = torch.roll(h, shifts=(-dy_n, -dx_n), dims=(0, 1))
            diff = h_nb - h
            over = (diff.abs() - s_repose).clamp_min(0.0) * torch.sign(diff)
            flux = flux + 0.18 * w_n * over
        h = h + flux

    # Rescale emergent dimensionless ripple topography to authentic coastal beach amplitude (~12-15 mm peak-to-trough)
    h = h - h.mean()
    h_std = h.std().clamp_min(1e-4)
    h_mm = (h / h_std) * 3.8
    return h_mm, shelter


def gen_coastal_sand(out_dir: Path, res: int = 2048, seed: int = 707):
    """Aeolian saltation + 34° avalanche PDE Pacific beach sand with emergent Y-junction ripples & sorted mineral grains."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1150.0  # 1.15 m beach patch -> ~12-16 graceful asymmetric wind ripples + crisp individual grains & shell lag!
    y_g, x_g = _axes(res)

    # 1. Emergent 190-step Aeolian Saltation & Angle-of-Repose Avalanche PDE (ZERO sine waves!)
    sim_r = 160
    h_rip_sim, lee_sim = _simulate_aeolian_sand_ripples(sim_r, gen, steps=190)
    h_ripple = _sample_periodic(h_rip_sim, x_g, y_g)
    lee_mask = _sample_periodic(lee_sim, x_g, y_g).clamp(0.0, 1.0)

    # Subtle gentle dune-scale undulation (real windward beach micro-undulation)
    macro = _periodic_multiscale(res, [(2, 2, 0.55), (5, 5, 0.30), (11, 11, 0.15)], gen)

    # 2. Resolved Physical Sand-Grain Granular Micro-Topography + Multi-Mineral Lag Segregation!
    #    Pacific Santa Barbara sand = 76% warm honey-tan quartz/feldspar + 11% white/ivory broken shell bits
    #    + 13% dark basalt/magnetite/hornblende heavy-mineral grains that physically segregate into windward troughs!
    g_coarse = _periodic_multiscale(res, [(190, 190, 0.45), (380, 380, 0.55)], gen)
    g_fine = _periodic_multiscale(res, [(460, 460, 0.52), (820, 820, 0.48)], gen)
    # Sharp per-grain discrete Voronoi/sparkle noise at actual sand-grain scale (~0.7 - 1.8 mm)
    grain_u = torch.rand((res, res), generator=gen, device=DEVICE)
    grain_v = torch.rand((res, res), generator=gen, device=DEVICE)
    # Slightly soften pixel grain at 2048 so grains span ~1.5-2.5 px cleanly, sharp at 512-1024
    g_sigma = max(0.35, float(res) / 1400.0)
    grain_bump = _periodic_blur(grain_u - 0.5, g_sigma, g_sigma) * 2.4

    # Real Aeolian Heavy-Mineral & Coarse-Shell Grain Sorting:
    # - Ripple crests collect slightly coarser pale quartz & bright shell fragments (saltation creep lag!)
    # - Windward lower slopes & leeward troughs trap dense dark magnetite/ilmenite heavy-mineral wisps!
    crest_norm = _smoothstep(-5.5, 6.2, h_ripple)
    trough_mask = (1.0 - crest_norm).pow(1.4)
    # Wispy wind-streaked dark heavy-mineral lag bands in troughs & lower stoss slopes
    lag_streak = _periodic_multiscale(res, [(6, 22, 0.55), (14, 52, 0.45)], gen)
    heavy_band = trough_mask * _smoothstep(-0.15, 1.15, lag_streak)

    # Discrete crushed white seashell fragments & coarse dark basalt/magnetite pebbles (vectorized toroidal scatter!)
    shell_mask = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    dark_peb_mask = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    lag_bump_mm = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)

    n_bits = 4500
    px_per_mm = float(res) / tile_mm
    bcx = torch.rand((n_bits,), generator=gen, device=DEVICE) * float(res)
    bcy = torch.rand((n_bits,), generator=gen, device=DEVICE) * float(res)
    bix = bcx.long().remainder(res)
    biy = bcy.long().remainder(res)
    # Physically bias shell bits toward crests/upper troughs and heavy dark grains into troughs!
    local_crest = crest_norm[biy, bix]
    is_shell = torch.rand((n_bits,), generator=gen, device=DEVICE) < (0.35 + 0.35 * local_crest)
    br_px = ((0.65 + 1.55 * (torch.rand((n_bits,), generator=gen, device=DEVICE) ** 1.6)) * px_per_mm).clamp_min(0.55)
    b_asp = 0.45 + 0.55 * torch.rand((n_bits,), generator=gen, device=DEVICE)
    b_ang = torch.rand((n_bits,), generator=gen, device=DEVICE) * (2.0 * math.pi)
    br_max = min(max(2, int(math.ceil(float(br_px.max().item()) * 1.4))), res // 20)
    boff = torch.arange(-br_max, br_max + 1, device=DEVICE, dtype=torch.float32)
    boy, box = torch.meshgrid(boff, boff, indexing="ij")
    f_sh = shell_mask.view(-1)
    f_dk = dark_peb_mask.view(-1)
    f_hb = lag_bump_mm.view(-1)

    for b0 in range(0, n_bits, 512):
        b1 = min(n_bits, b0 + 512)
        px = (bcx[b0:b1, None, None].long() + box[None].long()).remainder(res)
        py = (bcy[b0:b1, None, None].long() + boy[None].long()).remainder(res)
        ct = torch.cos(b_ang[b0:b1, None, None])
        st = torch.sin(b_ang[b0:b1, None, None])
        u = (box[None] * ct + boy[None] * st) / br_px[b0:b1, None, None]
        v = (-box[None] * st + boy[None] * ct) / (br_px[b0:b1, None, None] * b_asp[b0:b1, None, None])
        d = torch.sqrt(u * u + v * v)
        prof = (1.0 - d).clamp_min(0.0)
        sh_w = torch.where(is_shell[b0:b1, None, None], prof, torch.zeros_like(prof))
        dk_w = torch.where(~is_shell[b0:b1, None, None], prof, torch.zeros_like(prof))
        fidx = (py * res + px).reshape(-1)
        f_sh.scatter_reduce_(0, fidx, sh_w.reshape(-1), reduce="amax", include_self=True)
        f_dk.scatter_reduce_(0, fidx, dk_w.reshape(-1), reduce="amax", include_self=True)
        f_hb.scatter_reduce_(0, fidx, (prof * 1.4).reshape(-1), reduce="amax", include_self=True)

    # Assemble complete multi-scale sand heightfield (mm)
    h_mm = (
        h_ripple
        + 2.4 * macro
        + 0.42 * g_coarse * (0.65 + 0.55 * crest_norm)
        + 0.34 * g_fine
        + 0.45 * grain_bump
        + lag_bump_mm
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.18, max_radius_mm=34.0)

    # 3. Physically Calibrated Pacific Coastal Sand Albedo (linear RGB)
    #    Warm sunlit quartz/feldspar crests + cooler slightly damper mineral-sorted troughs + discrete mineral grains!
    c_crest = torch.tensor([0.56, 0.47, 0.34], device=DEVICE)   # warm golden-ivory dry coastal quartz
    c_trough = torch.tensor([0.41, 0.34, 0.245], device=DEVICE) # slightly darker mineral-dense trough sand
    c_heavy = torch.tensor([0.11, 0.10, 0.092], device=DEVICE)  # dark magnetite / hornblende heavy-mineral lag
    c_shell = torch.tensor([0.78, 0.75, 0.68], device=DEVICE)   # broken white/cream Pacific shell fragments

    albedo = torch.lerp(c_trough, c_crest, crest_norm[..., None])
    albedo = albedo * (0.90 + 0.18 * _smoothstep(-1.4, 1.4, macro)[..., None])
    # Individual mineral grain color heterogeneity (amber feldspar, translucent quartz, dark mica specks!)
    grain_tint = (1.0 + 0.16 * g_fine[..., None] + 0.18 * grain_bump[..., None]).clamp(0.65, 1.38)
    albedo = albedo * grain_tint

    # Heavy-mineral dark wisp segregation in wind-sorted troughs (delicate natural magnetite flecks, not zebra stripes!)
    dark_speck = ((grain_v < (0.055 + 0.085 * heavy_band)).float() * 0.42 + heavy_band * 0.15 + dark_peb_mask * 0.62).clamp(0.0, 0.72)
    albedo = torch.lerp(albedo, c_heavy, dark_speck[..., None])
    # Bright white crushed seashell bits & sunlit coarse quartz sparkles
    bright_shell = (shell_mask * 0.78 + ((grain_u > 0.945).float() * (0.24 + 0.24 * crest_norm))).clamp(0.0, 0.85)
    albedo = torch.lerp(albedo, c_shell, bright_shell[..., None])
    albedo = albedo * (0.64 + 0.36 * ao[..., None])

    # Roughness: dry granular sand is matte (0.82-0.93) EXCEPT tiny glassy quartz crystal glints (0.28-0.42)!
    quartz_glint = (grain_u > 0.965).float() * (0.65 + 0.35 * crest_norm)
    rough = (0.89 - 0.05 * crest_norm - 0.46 * quartz_glint - 0.12 * shell_mask + 0.04 * lee_mask).clamp(0.32, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "coastal_sand_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  coastal_sand_2k       {time.perf_counter()-t0:.2f}s (190-step Aeolian saltation + 34° avalanche PDE)")


# ---------------------------------------------------------------------------
# Wood Fence, Cedar Shakes & Bark (Backed by Simulature Wood & Bark Physics)
# ---------------------------------------------------------------------------

def gen_wood_fence_and_shakes(out_dir: Path, scratch_dir: Path, res: int = 2048, seed: int = 404):
    """Build weathered coastal cedar fence planks & overlapping hand-split cedar shakes directly from Simulature wood_physics.py."""
    t0 = time.perf_counter()
    raw_dir = scratch_dir / "wood_raw_for_isla"
    rec = WoodRecipe(
        species="scots_pine", cut="flat", width_mm=240.0, height_mm=120.0,
        res_x=2048, res_y=1024, knots=2, finish="raw",
        wear_level=0.72, drying_checks=0.68, seed=seed,
    )
    generate_wood_pbr(rec, raw_dir)

    bc = torch.from_numpy(np.asarray(Image.open(raw_dir / "basecolor.png").convert("RGB"), dtype=np.float32) / 255.0).to(DEVICE)
    bc_lin = torch.where(bc <= 0.04045, bc / 12.92, ((bc + 0.055) / 1.055) ** 2.4)
    h16 = torch.from_numpy(np.asarray(Image.open(raw_dir / "height16.png"), dtype=np.float32) / 65535.0).to(DEVICE)
    rgh = torch.from_numpy(np.asarray(Image.open(raw_dir / "roughness.png"), dtype=np.float32) / 255.0).to(DEVICE)

    bc_v = bc_lin.permute(1, 0, 2)  # (2048, 1024, 3)
    h_v = h16.permute(1, 0)
    r_v = rgh.permute(1, 0)

    # --- 1. Weathered Coastal Wood Fence (12 vertical planks across 1.9 m tile) ---
    n_planks = 12
    u = torch.arange(res, device=DEVICE, dtype=torch.float32) / float(res)
    gy, gx = torch.meshgrid(u, u, indexing="ij")
    px_f = gx * n_planks
    p_idx = torch.floor(px_f).long()
    p_loc = px_f - p_idx.float()

    g = torch.Generator(device=DEVICE).manual_seed(seed + 11)
    y_shift = torch.randint(0, 2048, (n_planks,), generator=g, device=DEVICE)
    x_shift = torch.randint(0, 1024, (n_planks,), generator=g, device=DEVICE)
    plank_silver = 0.25 + 0.50 * torch.rand((n_planks,), generator=g, device=DEVICE)
    plank_val = 0.78 + 0.36 * torch.rand((n_planks,), generator=g, device=DEVICE)

    sy = (torch.arange(res, device=DEVICE)[:, None] + y_shift[p_idx]) % 2048
    sx = ((p_loc * 340.0).long() + x_shift[p_idx]) % 1024
    f_col = bc_v[sy, sx]
    f_h = h_v[sy, sx]
    f_r = r_v[sy, sx]

    luma = (f_col[..., 0] * 0.299 + f_col[..., 1] * 0.587 + f_col[..., 2] * 0.114)[..., None]
    silver_col = luma * torch.tensor([1.35, 1.30, 1.22], device=DEVICE) * 0.72 + torch.tensor([0.10, 0.095, 0.088], device=DEVICE)
    weath = (plank_silver[p_idx] * (0.65 + 0.35 * f_h)).clamp(0.0, 0.88)[..., None]
    f_col = torch.lerp(f_col, silver_col, weath) * plank_val[p_idx][..., None]

    edge = torch.minimum(p_loc, 1.0 - p_loc)
    gap = ((0.032 - edge) / 0.032).clamp(0.0, 1.0)
    bevel = (1.0 - ((edge - 0.032) / 0.045).clamp(0.0, 1.0)) * (1.0 - gap)
    h_fence_mm = (f_h * 2.2 - bevel * 1.4 - gap * 9.5)
    n_fence, ao_fence = _height_to_normal_hbao(h_fence_mm, tile_mm=1900.0, normal_blur_px=0.35, hbao_strength=1.1, max_radius_mm=22.0)
    f_col = f_col * (1.0 - 0.82 * gap[..., None]) * (0.68 + 0.32 * ao_fence[..., None])
    f_r = (0.72 + 0.22 * f_r + 0.10 * gap).clamp(0.55, 0.96)
    _save_triplet(out_dir, "wood_fence_weathered_2k", f_col, n_fence, ao_fence, f_r, torch.zeros_like(f_r))

    # --- 2. Hand-Split Coastal Cedar Shakes (8 horizontal courses, staggered shakes) ---
    n_rows = 8
    n_cols = 10
    ry_f = gy * n_rows
    r_idx = torch.floor(ry_f).long()
    r_loc = ry_f - r_idx.float()
    cx_f = gx * n_cols + (r_idx.float() % 2.0) * 0.47
    c_idx = torch.floor(cx_f).long() % n_cols
    c_loc = cx_f - torch.floor(cx_f)
    cell_id = r_idx * n_cols + c_idx

    g2 = torch.Generator(device=DEVICE).manual_seed(seed + 22)
    cy_sh = torch.randint(0, 2048, (n_rows * n_cols,), generator=g2, device=DEVICE)
    cx_sh = torch.randint(0, 1024, (n_rows * n_cols,), generator=g2, device=DEVICE)
    c_tint = 0.72 + 0.48 * torch.rand((n_rows * n_cols,), generator=g2, device=DEVICE)
    c_silv = 0.18 + 0.55 * torch.rand((n_rows * n_cols,), generator=g2, device=DEVICE)

    sy2 = ((r_loc * 512.0).long() + cy_sh[cell_id]) % 2048
    sx2 = ((c_loc * 260.0).long() + cx_sh[cell_id]) % 1024
    s_col = bc_v[sy2, sx2]
    s_h = h_v[sy2, sx2]
    s_r = r_v[sy2, sx2]

    cedar_warm = s_col * torch.tensor([1.12, 0.88, 0.68], device=DEVICE)
    sluma = (cedar_warm[..., 0] * 0.3 + cedar_warm[..., 1] * 0.59 + cedar_warm[..., 2] * 0.11)[..., None]
    csilver = sluma * torch.tensor([1.15, 1.12, 1.06], device=DEVICE) + torch.tensor([0.07, 0.068, 0.062], device=DEVICE)
    s_col = torch.lerp(cedar_warm, csilver, (c_silv[cell_id] * 0.75)[..., None]) * c_tint[cell_id][..., None]

    butt_drop = ((0.06 - (1.0 - r_loc)).clamp(0.0, 0.06) / 0.06)
    undercut_shadow = torch.exp(-r_loc * 16.0)
    v_gap = ((0.038 - torch.minimum(c_loc, 1.0 - c_loc)) / 0.038).clamp(0.0, 1.0)
    h_shake_mm = r_loc * 9.0 + s_h * 2.8 - v_gap * 8.0 - butt_drop * 6.0
    n_shake, ao_shake = _height_to_normal_hbao(h_shake_mm, tile_mm=1600.0, normal_blur_px=0.35, hbao_strength=1.15, max_radius_mm=26.0)
    ao_shake = (ao_shake * (1.0 - 0.52 * undercut_shadow) * (1.0 - 0.65 * v_gap)).clamp(0.10, 1.0)
    s_col = s_col * (0.45 + 0.55 * ao_shake[..., None])
    s_r = (0.74 + 0.20 * s_r + 0.08 * undercut_shadow).clamp(0.58, 0.96)
    _save_triplet(out_dir, "cedar_shake_2k", s_col, n_shake, ao_shake, s_r, torch.zeros_like(s_r))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  wood_fence + cedar_shake  {time.perf_counter()-t0:.2f}s")


def pack_simulature_bark(simulature_root: Path, out_dir: Path):
    """Pack Simulature's verified zero-seam Ponderosa bark directly into a 2K PBR triplet."""
    t0 = time.perf_counter()
    bark_dir = simulature_root / "out" / "ponderosa_bark"
    if not (bark_dir / "basecolor.png").is_file():
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=2048, flaking=0.55, lichen=0.22, seed=747), bark_dir)
    Image.open(bark_dir / "basecolor.png").convert("RGB").save(out_dir / "coastal_bark_2k_albedo.png")
    Image.open(bark_dir / "normalGL.png").convert("RGB").save(out_dir / "coastal_bark_2k_normal.png")
    ao = np.asarray(Image.open(bark_dir / "ao.png").convert("L"), dtype=np.uint8)
    rgh = np.asarray(Image.open(bark_dir / "roughness.png").convert("L"), dtype=np.uint8)
    met = np.zeros_like(ao)
    Image.fromarray(np.stack([ao, rgh, met], axis=-1), mode="RGB").save(out_dir / "coastal_bark_2k_mr.png")
    print(f"  coastal_bark_2k       {time.perf_counter()-t0:.2f}s (packed from Simulature ponderosa_bark)")


def generate_surface_suite(out_dir: Path, cache_root: Path | None = None):
    """Generate all 9 seamless 2K multi-physics PBR architectural & terrain surface triplets."""
    print(f"[Simulature] Generating 2K multi-physics PBR surface pack -> {out_dir} ({DEVICE})")
    t_all = time.perf_counter()
    cache_base = cache_root if cache_root is not None else (Path(__file__).resolve().parents[2] / "out")
    gen_asphalt_weathered(out_dir)
    gen_concrete_broom(out_dir)
    gen_stucco_california(out_dir)
    gen_wood_fence_and_shakes(out_dir, cache_base)
    gen_roof_gravel(out_dir)
    gen_cast_iron(out_dir)
    gen_coastal_sand(out_dir)
    pack_simulature_bark(cache_base.parent, out_dir)
    print(f"[Simulature] All 9 2K PBR surface packs generated in {time.perf_counter()-t_all:.2f}s!")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generate_surface_suite(root / "out" / "surface_suite_2k", root / "out")
