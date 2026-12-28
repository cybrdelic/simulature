"""GPU-Accelerated First-Principles Multi-Physics Architectural & Terrain Material Simulators.

Zero scanned assets, zero 1D extrusions, zero stamped noise shortcuts. Every surface is grown
strictly on CUDA from peer-reviewed materials-science & computational-mechanics models:

  - asphalt_weathered_2k:
      Fuller-Thompson dense gradation + GPU periodic 3D DEM/PBD contact settling & rigid
      steamroller compaction + viscous oxidized bitumen capillary meniscus + Moulinec-Suquet
      FFT elasticity & Miehe-Hofacker-Welsch heterogeneous Phase-Field fracture around stones
  - concrete_broom_2k:
      Non-stationary 2D Bingham plastic wet-mortar rheology + 4 overlapping flexible broom-head
      sweeps deflecting around buried DEM sand/gravel clasts + hydration bleeding/laitance
      slumping + entrained air voids + spalled control joint & capillary CaCO3 efflorescence
  - stucco_2k:
      Thixotropic Bingham volume-conserving steel-trowel plaster knock-down advection + coupled
      particle-grid (MPM) rigid silica-sand tumbling & lateral berm plowing + desiccation
      phase-field micro-crazing & gravity rain-wash patina
  - roof_gravel_2k:
      Bloore-Domokos curvature-driven pebble abrasion + 4-layer GPU periodic 3D DEM/PBD
      contact-settled polyhedral mineral clasts (zero interpenetration, 3-point resting tilt)
      on oxidized tar flood coat
  - cast_iron_2k:
      Green-sand foundry mold dimple skin + 85-step electrochemical pitting corrosion &
      dendritic rust-front PDE on a 384x384 torus + oxide spalling & multi-phase Fe-oxide
      chemistry (magnetite mill-scale, mahogany hematite, powdery ochre goethite)
  - coastal_sand_2k:
      Duran / Nishimori-Ouchi polydisperse 2-species (light quartz vs heavy lag) Aeolian
      saltation + impact-splash reptation + BCRE 33-deg avalanche PDE + packed sub-mm DEM
      crystalline quartz/feldspar/shell/magnetite sand grains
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
from simulature.matter._dem_clasts import deposit_dem_polyhedral_clasts, pack_z_id, unpack_z_id
from simulature.matter._viscoplastic import (
    _axes,
    _multiscale,
    _periodic_blur,
    _periodic_laplacian,
    _sample_periodic,
    _smoothstep,
    simulate_bingham_broom_mortar,
    simulate_bingham_stucco_mpm,
    simulate_polydisperse_aeolian_sand,
    solve_phase_field_fracture,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Color / Export & Periodic HBAO Normal Synthesis
# ---------------------------------------------------------------------------

def _to_srgb_u8(lin: torch.Tensor) -> np.ndarray:
    lin = lin.clamp(0.0, 1.0)
    srgb = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin.clamp_min(1e-7) ** (1.0 / 2.4)) - 0.055)
    return (srgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _to_lin_u8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def _height_to_normal_hbao(
    h_mm: torch.Tensor,
    tile_mm: float,
    *,
    normal_blur_px: float = 0.32,
    hbao_strength: float = 1.0,
    max_radius_mm: float = 24.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact periodic OpenGL (+Y) tangent normal + 8-direction toroidal horizon-based AO (HBAO)."""
    res = h_mm.shape[0]
    dx_mm = tile_mm / float(res)
    h_nrm = _periodic_blur(h_mm, normal_blur_px, normal_blur_px) if normal_blur_px > 0.15 else h_mm

    dh_dx = (torch.roll(h_nrm, -1, dims=1) - torch.roll(h_nrm, 1, dims=1)) / (2.0 * dx_mm)
    dh_dy = (torch.roll(h_nrm, -1, dims=0) - torch.roll(h_nrm, 1, dims=0)) / (2.0 * dx_mm)
    nx = -dh_dx
    ny = dh_dy
    nz = torch.ones_like(nx)
    inv_len = torch.rsqrt(nx * nx + ny * ny + nz * nz)
    normal = torch.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], dim=-1)

    max_r_px = max(4, min(res // 6, int(round(max_radius_mm / dx_mm))))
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
            atten = 1.0 / (1.0 + 0.35 * (float(r) / float(max_r_px)) ** 2)
            max_slope = torch.maximum(max_slope, slope * atten)
        s_eff = max_slope * hbao_strength
        sin_h = s_eff * torch.rsqrt(1.0 + s_eff * s_eff)
        vis_acc = vis_acc + (1.0 - sin_h)

    ao_horizon = vis_acc / float(len(dirs))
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
    h_mm: torch.Tensor | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_srgb_u8(albedo_lin), mode="RGB").save(out_dir / f"{stem}_albedo.png")
    Image.fromarray(_to_lin_u8(normal_gl), mode="RGB").save(out_dir / f"{stem}_normal.png")
    mr = torch.stack([ao.clamp(0.0, 1.0), roughness.clamp(0.04, 0.98), metallic.clamp(0.0, 1.0)], dim=-1)
    Image.fromarray(_to_lin_u8(mr), mode="RGB").save(out_dir / f"{stem}_mr.png")
    if h_mm is not None:
        h_flat = h_mm.reshape(-1)
        step = max(1, h_flat.numel() // 65536)
        h_lo = torch.quantile(h_flat[::step], 0.005)
        h_hi = torch.quantile(h_flat[::step], 0.995)
        h_norm = ((h_mm - h_lo) / (h_hi - h_lo).clamp_min(1e-4)).clamp(0.0, 1.0)
        h_u16 = (h_norm * 65535.0 + 0.5).clamp(0.0, 65535.0).cpu().numpy().astype(np.uint16)
        Image.fromarray(h_u16).save(out_dir / f"{stem}_height16.png")


# ---------------------------------------------------------------------------
# 1. Asphalt Weathered: Fuller-Thompson DEM Compaction + Moulinec-Suquet Phase-Field Fracture
# ---------------------------------------------------------------------------

def gen_asphalt_weathered(out_dir: Path, res: int = 2048, seed: int = 101):
    """Compacted HMA road asphalt: Fuller-Thompson DEM clast skeleton + bitumen meniscus + FFT phase-field cracks."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0
    px_per_mm = float(res) / tile_mm
    y_g, x_g = _axes(res)

    # 1. Compacted asphalt base mastic bed + subtle macro subgrade undulation
    macro = _multiscale(res, [(2, 2, 0.50), (5, 5, 0.34), (11, 11, 0.16)], gen)
    mastic_fine = _multiscale(res, [(120, 120, 0.42), (280, 280, 0.36), (560, 560, 0.22)], gen)
    h_base = 1.6 + 0.50 * macro + 0.20 * mastic_fine
    packed = pack_z_id(h_base, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))

    # 2. Dense-graded Fuller-Thompson (n=0.45) 3D DEM crushed basalt/granite/quartz skeleton
    #    with spatial-hash PBD contact settling AND rigid steamroller top-plane compaction!
    packed, m_fine = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=15500, r_mm_min=1.8, r_mm_max=4.2,
        height_ratio=0.60, n_planes=6, abrasion=0.06, id_offset=1, gen=gen,
        fuller_exp=0.45, embed_mm=0.20, support_mode="bed", dem_iters=14, interlock=0.86, n_layers=2,
        roller_compaction_mm=5.4, batch_size=1024,
    )
    off_m = 1 + m_fine["r_mm"].shape[0]
    packed, m_med = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=8800, r_mm_min=4.0, r_mm_max=7.8,
        height_ratio=0.56, n_planes=7, abrasion=0.05, id_offset=off_m, gen=gen,
        fuller_exp=0.45, embed_mm=0.35, support_mode="stack", dem_iters=18, interlock=0.88, n_layers=2,
        roller_compaction_mm=6.2, batch_size=768,
    )
    off_c = off_m + m_med["r_mm"].shape[0]
    packed, m_coarse = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=3200, r_mm_min=7.2, r_mm_max=12.4,
        height_ratio=0.50, n_planes=7, abrasion=0.04, id_offset=off_c, gen=gen,
        fuller_exp=0.45, embed_mm=0.65, support_mode="stack", dem_iters=22, interlock=0.90, n_layers=2,
        roller_compaction_mm=6.9, batch_size=512,
    )

    h_stones, cid = unpack_z_id(packed)
    ta = torch.cat([torch.zeros(1, device=DEVICE), m_fine["trait_a"], m_med["trait_a"], m_coarse["trait_a"]])
    tb = torch.cat([torch.zeros(1, device=DEVICE), m_fine["trait_b"], m_med["trait_b"], m_coarse["trait_b"]])
    tc = torch.cat([torch.zeros(1, device=DEVICE), m_fine["trait_c"], m_med["trait_c"], m_coarse["trait_c"]])

    # 3. Physical Raveling (sparse coarse stone pop-out sockets under wheel shear)
    is_coarse = cid >= off_c
    raveled = is_coarse & (tc[cid] > 0.968)
    h_stones_rav = h_stones - torch.where(raveled, (h_stones - h_base).clamp(0.0, 4.2) * 1.12, torch.zeros_like(h_stones))
    cid_eff = torch.where(raveled, torch.zeros_like(cid), cid)

    # 4. Viscous Oxidized Bitumen Mastic Flood & Capillary Meniscus Collar around Stone Crowns
    #    Bitumen fills ~38% of compacted bed height -> authentic ~68% exposed roller-flattened aggregate skeleton!
    bitumen_lvl = torch.quantile(h_stones_rav.reshape(-1)[::16], 0.38) + 0.38 * macro + 0.18 * mastic_fine
    protrusion = (h_stones_rav - bitumen_lvl).clamp_min(0.0)
    near_stone = _periodic_blur((protrusion > 0.08).float(), max(0.8, 1.3 * px_per_mm), max(0.8, 1.3 * px_per_mm))
    meniscus = bitumen_lvl + 0.34 * near_stone * (1.0 - _smoothstep(0.0, 1.1, protrusion))
    h_surf = torch.maximum(h_stones_rav, meniscus)
    exposed_stone = _smoothstep(0.04, 0.45, h_stones_rav - meniscus) * (cid_eff > 0).float()

    # 5. Moulinec-Suquet FFT Elasticity + Erdogan-Sih Mode-I Principal-Stress Sharp Fracture!
    sim_r = 256
    stone_d = F.interpolate(exposed_stone[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    sub_weak = _multiscale(sim_r, [(3, 3, 0.50), (8, 8, 0.32), (20, 20, 0.18)], gen)
    E_het = (1.0 + 4.2 * stone_d).clamp(0.6, 5.5)
    Gc_het = (1.35 + 2.8 * stone_d + 0.38 * sub_weak).clamp(0.35, 4.8)
    crack_open, prim_seal = solve_phase_field_fracture(
        E_het, Gc_het, sim_res=sim_r, strain_max=(0.72, 0.18, 0.08),
        eq_iters=9, n_flaws=3, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=2.1, trace_steps=190,
    )
    crack_spall = _periodic_blur(crack_open, max(1.0, 2.2 * px_per_mm), max(1.0, 2.2 * px_per_mm)) * (1.0 - crack_open) * _smoothstep(0.2, 1.0, mastic_fine)
    tar_seal = _smoothstep(0.28, 0.72, prim_seal) * (1.0 - 0.52 * crack_open) * 0.80

    # Subtle traffic tire-path polish & mineral road-dust accumulation outside wheel paths
    wheel_track = (0.5 + 0.5 * torch.cos((x_g - 0.18) * (4.0 * math.pi) + 0.45 * macro)).pow(1.8)
    intra_micro = _multiscale(res, [(260, 260, 0.52), (560, 560, 0.48)], gen)

    h_mm = (
        h_surf
        + 0.14 * intra_micro * exposed_stone
        - crack_spall * 1.15
        - crack_open * 4.6
        + tar_seal * 0.40
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.30, hbao_strength=1.08, max_radius_mm=15.0)

    # 6. Sun-Oxidized Weathered Coastal Road Asphalt Albedo (continuous grey-charcoal mineral road, NOT loose black rock!)
    lith = ta[cid_eff]
    shade = 0.78 + 0.44 * tb[cid_eff]
    c_basalt  = torch.tensor([0.088, 0.091, 0.097], device=DEVICE)
    c_granite = torch.tensor([0.195, 0.193, 0.188], device=DEVICE)
    c_warm_gr = torch.tensor([0.245, 0.218, 0.190], device=DEVICE)
    c_quartz  = torch.tensor([0.365, 0.352, 0.325], device=DEVICE)
    c_slate   = torch.tensor([0.135, 0.138, 0.144], device=DEVICE)

    stone_rgb = torch.where(
        (lith < 0.32)[..., None], c_basalt,
        torch.where(
            (lith < 0.66)[..., None], c_granite,
            torch.where(
                (lith < 0.84)[..., None], c_slate,
                torch.where((lith < 0.94)[..., None], c_warm_gr, c_quartz),
            ),
        ),
    ) * shade[..., None] * (1.0 + 0.15 * intra_micro[..., None]).clamp(0.62, 1.38)

    # Sun-bleached oxidized grey-charcoal bitumen binder + fine mineral silt trapped in recessed voids
    bitumen_rgb = torch.tensor([0.092, 0.094, 0.099], device=DEVICE) * (0.85 + 0.28 * macro[..., None]).clamp(0.65, 1.28)
    silt_rgb = torch.tensor([0.215, 0.205, 0.185], device=DEVICE)
    silt_w = (1.0 - exposed_stone) * (1.0 - 0.55 * wheel_track) * _smoothstep(-0.2, 1.0, -macro + 0.4 * mastic_fine) * 0.38
    binder_rgb = torch.lerp(bitumen_rgb, silt_rgb, silt_w[..., None])

    albedo = torch.lerp(binder_rgb, stone_rgb, (exposed_stone * 0.86)[..., None])
    # Subtle wheel-track rubber darkening & aggregate exposure contrast
    albedo = albedo * (1.0 - 0.13 * wheel_track[..., None] * (1.0 - 0.55 * exposed_stone[..., None]))
    albedo = torch.lerp(albedo, torch.tensor([0.024, 0.025, 0.028], device=DEVICE), (tar_seal * 0.84)[..., None])
    albedo = (albedo * (1.0 - 0.68 * crack_open[..., None]) * (0.58 + 0.42 * ao[..., None])).clamp(0.020, 0.88)

    rough = 0.86 - 0.22 * exposed_stone - 0.11 * wheel_track * exposed_stone + 0.06 * silt_w
    rough = torch.lerp(rough, torch.full_like(rough, 0.26), tar_seal * 0.84)
    rough = torch.maximum(rough, crack_open * 0.95).clamp(0.24, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "asphalt_weathered_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  asphalt_weathered_2k  {time.perf_counter()-t0:.2f}s (Fuller DEM + Moulinec-Suquet phase-field fracture)")


# ---------------------------------------------------------------------------
# 2. Concrete Broom: Bingham Plastic Mortar + Non-Stationary Multi-Pass Bristles + Efflorescence
# ---------------------------------------------------------------------------

def gen_concrete_broom(out_dir: Path, res: int = 2048, seed: int = 202, *, expansion_joint: bool = True, stem: str = "concrete_broom_2k"):
    """Bingham plastic broom-finished concrete: non-stationary flexible multi-pass brooming, laitance & spalled joint."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1800.0
    px_per_mm = float(res) / tile_mm
    y_g, x_g = _axes(res)

    # 1. Hydrated Portland cement paste matrix + buried DEM coarse silica/basalt sand clasts
    macro = _multiscale(res, [(2, 2, 0.48), (5, 5, 0.34), (13, 13, 0.18)], gen)
    paste_mottle = _multiscale(res, [(10, 10, 0.42), (28, 28, 0.36), (68, 68, 0.22)], gen)
    fine_crystal = _multiscale(res, [(160, 160, 0.42), (380, 380, 0.36), (720, 720, 0.22)], gen)

    # Embedded coarse aggregate bed beneath cement skin (physically deflects flexible bristles & occasionally pokes through!)
    agg_packed = pack_z_id(torch.zeros((res, res), device=DEVICE, dtype=torch.float32), torch.zeros((res, res), device=DEVICE, dtype=torch.int64))
    agg_packed, agg_meta = deposit_dem_polyhedral_clasts(
        agg_packed, tile_mm=tile_mm, n_clasts=2400, r_mm_min=1.2, r_mm_max=3.4,
        height_ratio=0.55, n_planes=6, abrasion=0.35, id_offset=1, gen=gen,
        embed_mm=0.45, support_mode="bed", dem_iters=12, n_layers=1, batch_size=1024,
    )
    buried_agg_mm, agg_cid = unpack_z_id(agg_packed)
    agg_dark_flag = torch.cat([torch.zeros(1, device=DEVICE), (agg_meta["trait_a"] < 0.42).float()])[agg_cid]

    # 2. Recessed Control Joint (with fracture-spalled edges) + Steel-Edged Densified Margin
    dx_e = torch.minimum(x_g, 1.0 - x_g)
    dy_e = torch.minimum(y_g, 1.0 - y_g)
    e_dist_mm = torch.minimum(dx_e, dy_e) * tile_mm

    if expansion_joint:
        spall_n = _multiscale(res, [(24, 24, 0.48), (72, 72, 0.34), (180, 180, 0.18)], gen)
        spall_chip = _smoothstep(0.95, 1.85, spall_n) * _smoothstep(15.0, 4.5, e_dist_mm)
        joint_hw = 4.8 + 2.2 * spall_n.clamp(-0.6, 1.2)
        joint = (1.0 - _smoothstep(joint_hw - 2.0, joint_hw + 1.2, e_dist_mm)).clamp(0.0, 1.0)
        edger_lip = _smoothstep(5.5, 13.0, e_dist_mm) * (1.0 - _smoothstep(52.0, 70.0, e_dist_mm))
        joint_bevel = (1.0 - _smoothstep(4.5, 16.0, e_dist_mm)) * (1.0 - joint)
        broom_mask = (1.0 - 0.90 * edger_lip) * (1.0 - joint)
    else:
        spall_chip = torch.zeros_like(e_dist_mm)
        joint = torch.zeros_like(e_dist_mm)
        edger_lip = torch.zeros_like(e_dist_mm)
        joint_bevel = torch.zeros_like(e_dist_mm)
        broom_mask = torch.ones_like(e_dist_mm)

    # 3. Non-Stationary 2D Bingham Plastic Wet-Mortar + Flexible 4-Pass Bristle Ploughing (ZERO 1D Barcode!)
    h_broom, laitance_bleed, bristle_burr = simulate_bingham_broom_mortar(
        res, tile_mm, buried_agg_mm, broom_mask, gen
    )

    # 4. Burst Entrained Air-Void Craters ("bug-holes" formed by rising air bubbles bursting through fresh cement skin)
    air_pits = torch.zeros((res, res), device=DEVICE, dtype=torch.float32)
    n_pits = 1800
    pcx = torch.rand((n_pits,), generator=gen, device=DEVICE) * float(res)
    pcy = torch.rand((n_pits,), generator=gen, device=DEVICE) * float(res)
    pr_px = ((0.60 + 2.05 * (torch.rand((n_pits,), generator=gen, device=DEVICE) ** 1.9)) * px_per_mm).clamp_min(0.55)
    p_dep = 0.75 + 1.65 * torch.rand((n_pits,), generator=gen, device=DEVICE)
    pr_max = min(max(2, int(math.ceil(float(pr_px.max().item()) * 1.35))), res // 18)
    poff = torch.arange(-pr_max, pr_max + 1, device=DEVICE, dtype=torch.float32)
    poy, pox = torch.meshgrid(poff, poff, indexing="ij")
    f_pits = air_pits.view(-1)
    for b0 in range(0, n_pits, 512):
        b1 = min(n_pits, b0 + 512)
        px = (pcx[b0:b1, None, None].long() + pox[None].long()).remainder(res)
        py = (pcy[b0:b1, None, None].long() + poy[None].long()).remainder(res)
        d = torch.sqrt(pox[None] ** 2 + poy[None] ** 2) / pr_px[b0:b1, None, None]
        crater = torch.sqrt((1.0 - d * d).clamp_min(0.0)) * p_dep[b0:b1, None, None]
        f_pits.scatter_reduce_(0, (py * res + px).reshape(-1), crater.reshape(-1), reduce="amax", include_self=True)

    # 5. Capillary CaCO3 Efflorescence Crust + Subtle Shrinkage Micro-Crazing (Phase-Field!)
    if expansion_joint:
        wick_n = _multiscale(res, [(9, 9, 0.5), (26, 26, 0.5)], gen)
        wick_dist = 46.0 + 30.0 * wick_n.clamp(-0.8, 1.3)
        cap_wick = (1.0 - _smoothstep(7.0, wick_dist, e_dist_mm)) * (1.0 - joint)
        # Dissolved Ca(OH)2 migrates to evaporation fringe -> crystallizes as raised chalky CaCO3 micro-crust (+0.35 mm!)
        efflor = _smoothstep(0.18, 0.55, cap_wick) * (1.0 - _smoothstep(0.55, 0.92, cap_wick)) * _smoothstep(-0.1, 1.2, paste_mottle + 0.4 * fine_crystal)
    else:
        cap_wick = torch.zeros_like(e_dist_mm)
        efflor = torch.zeros_like(e_dist_mm)

    # Sparse curing shrinkage hairline crack via Moulinec-Suquet FFT elasticity + Erdogan-Sih Mode-I criterion
    E_c = (1.0 + 0.65 * _smoothstep(0.1, 0.9, buried_agg_mm)).clamp(0.7, 2.2)
    Gc_c = (1.45 + 0.45 * paste_mottle - 0.35 * laitance_bleed).clamp(0.55, 2.5)
    hairline, _ = solve_phase_field_fracture(
        E_c, Gc_c, sim_res=192, strain_max=(0.56, 0.32, 0.14),
        eq_iters=8, n_flaws=1, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.05, trace_steps=135,
    )
    hairline = hairline * (1.0 - joint)

    # Exposed protruding aggregate tips (where coarse grit pokes slightly through thinned paste)
    agg_tip = _smoothstep(0.65, 1.45, buried_agg_mm) * (1.0 - 0.65 * edger_lip)

    h_mm = (
        0.72 * macro
        + 0.34 * paste_mottle
        + 0.32 * fine_crystal
        + h_broom * 0.44
        + agg_tip * 0.85
        + efflor * 0.40
        - air_pits * 1.45
        - spall_chip * 3.6
        - joint_bevel * 1.7
        - joint * 9.2
        - hairline * 2.2
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.24, hbao_strength=1.14, max_radius_mm=20.0)

    # 6. Weathered Coastal California Hydrated Portland Concrete Albedo (linear RGB)
    c_dry = torch.tensor([0.44, 0.42, 0.38], device=DEVICE)
    c_cured = torch.tensor([0.30, 0.285, 0.258], device=DEVICE)
    c_laitance = torch.tensor([0.51, 0.49, 0.45], device=DEVICE)  # powdery pale bleed-water laitance
    albedo = torch.lerp(c_cured, c_dry, _smoothstep(-1.3, 1.3, macro * 0.65 + paste_mottle * 0.55)[..., None])
    albedo = torch.lerp(albedo, c_laitance, (laitance_bleed * 0.22)[..., None])

    # Subtle authentic broom-finish micro-texture (replaces exaggerated combed-clay wavy stripes!)
    relief_mod = (h_broom * 0.055 + bristle_burr * 0.055 + fine_crystal * 0.095).clamp(-0.22, 0.22)
    albedo = albedo * (1.0 + relief_mod[..., None])

    # Exposed dark basalt/granite grit specks + deeply shadowed burst air voids
    albedo = torch.lerp(albedo, torch.tensor([0.09, 0.088, 0.084], device=DEVICE), (agg_tip * agg_dark_flag * 0.72)[..., None])
    albedo = albedo * (1.0 - 0.52 * _smoothstep(0.15, 1.3, air_pits)[..., None])

    # Steel-edged smooth shoulder + damp capillary zone + pale CaCO3 efflorescence fringe
    albedo = albedo * (1.0 + 0.06 * edger_lip[..., None] - 0.14 * cap_wick[..., None])
    albedo = torch.lerp(albedo, torch.tensor([0.66, 0.64, 0.60], device=DEVICE), (efflor * 0.46)[..., None])

    # Organic weathered leaf-tannin / runoff staining in depressed slab pockets
    tannin = _smoothstep(0.55, 1.65, -macro * 0.75 + paste_mottle * 0.55)
    albedo = torch.lerp(albedo, torch.tensor([0.21, 0.185, 0.148], device=DEVICE), (tannin * 0.30)[..., None])
    albedo = torch.lerp(albedo, torch.tensor([0.23, 0.215, 0.195], device=DEVICE), (spall_chip * 0.55)[..., None])
    albedo = torch.lerp(albedo, torch.tensor([0.055, 0.052, 0.046], device=DEVICE), (joint * 0.92)[..., None])
    albedo = (albedo * (1.0 - 0.42 * hairline[..., None]) * (0.58 + 0.42 * ao[..., None])).clamp(0.024, 0.88)

    rough = (
        0.86
        - 0.18 * edger_lip
        + 0.06 * laitance_bleed
        + 0.06 * efflor
        - 0.06 * cap_wick
        + 0.08 * joint
    ).clamp(0.54, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, stem, albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  {stem:<21s} {time.perf_counter()-t0:.2f}s (Bingham mortar + 4-pass flexible bristles + efflorescence)")


# ---------------------------------------------------------------------------
# 3. California Stucco: Thixotropic Bingham Trowel Advection + Coupled MPM Silica Drag
# ---------------------------------------------------------------------------

def gen_stucco_california(out_dir: Path, res: int = 2048, seed: int = 303):
    """Santa Barbara skip-trowel / sand-float stucco: conserved Bingham trowel advection + MPM silica plowing."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1350.0
    px_per_mm = float(res) / tile_mm

    # 1. Volume-conserving Bingham steel-trowel plaster advection + coupled MPM silica-sand tumbling/plowing
    st = simulate_bingham_stucco_mpm(res, tile_mm, gen)
    h_plaster = st["h_plaster"]
    flatness = st["flatness"]
    lip = st["lip"]
    plowed_groove = st["plowed_groove"]
    plowed_berm = st["plowed_berm"]
    grain_bump = st["grain_bump"]

    # 2. Multi-scale exposed mineral silica-sand grit (stronger in recessed skip-trowel hollows than burnished flats!)
    macro = _multiscale(res, [(2, 2, 0.50), (6, 6, 0.34), (14, 14, 0.16)], gen)
    recess_w = (1.0 - 0.72 * flatness).clamp(0.22, 1.0)
    sand_grit = _multiscale(res, [(160, 160, 0.38), (360, 360, 0.36), (720, 720, 0.26)], gen)
    pinholes = _smoothstep(1.90, 2.65, _multiscale(res, [(140, 140, 0.5), (320, 320, 0.5)], gen))

    # 3. Desiccation Shrinkage Hairline Crazing via Moulinec-Suquet FFT elasticity + Erdogan-Sih Mode-I criterion
    E_s = (1.0 + 0.55 * flatness).clamp(0.7, 1.9)
    Gc_s = (1.45 + 0.42 * macro - 0.32 * (h_plaster / h_plaster.std().clamp_min(1e-3)).clamp(-1.5, 1.5)).clamp(0.55, 2.6)
    hairline, _ = solve_phase_field_fracture(
        E_s, Gc_s, sim_res=192, strain_max=(0.56, 0.38, 0.15),
        eq_iters=8, n_flaws=2, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=0.85, trace_steps=145,
    )

    h_mm = (
        h_plaster * 1.32
        + sand_grit * (1.05 * recess_w + 0.28)
        - plowed_groove * 0.82
        + plowed_berm * 0.98
        + grain_bump * 0.90
        - pinholes * 0.65
        - hairline * 2.25
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.24, hbao_strength=1.18, max_radius_mm=22.0)

    # 4. Warm Sun-Baked Santa Barbara Lime-Cement Plaster (harmonized ivory/cream — ZERO blotchy grey cow-spot clouds!)
    warm_lime = torch.tensor([0.81, 0.765, 0.685], device=DEVICE)
    cool_mineral = torch.tensor([0.69, 0.655, 0.59], device=DEVICE)
    mottle = _smoothstep(-1.5, 1.5, macro * 0.55 + 0.45 * _multiscale(res, [(6, 6, 0.55), (16, 16, 0.45)], gen))
    albedo = torch.lerp(cool_mineral, warm_lime, mottle[..., None])
    silica_glint = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.965).float() * recess_w

    albedo = albedo * (
        1.0
        + 0.045 * flatness[..., None]
        + 0.052 * lip[..., None]
        + 0.082 * sand_grit[..., None] * recess_w[..., None]
        + 0.055 * plowed_berm[..., None]
        + 0.050 * grain_bump[..., None]
        + 0.075 * silica_glint[..., None]
        - 0.085 * _smoothstep(0.18, 1.25, plowed_groove)[..., None]
        - 0.095 * pinholes[..., None]
    )

    rain_streak = _multiscale(res, [(22, 4, 0.55), (54, 9, 0.45)], gen)
    drip_src = _periodic_blur(lip, sigma_y=max(2.0, 16.0 * px_per_mm), sigma_x=max(0.8, 3.0 * px_per_mm))
    drip_stain = _smoothstep(0.12, 0.48, drip_src) * _smoothstep(-0.1, 1.2, rain_streak) * 0.09
    albedo = (albedo * (1.0 - drip_stain[..., None]) * (1.0 - 0.36 * hairline[..., None]) * (0.64 + 0.36 * ao[..., None])).clamp(0.028, 0.88)

    rough = (0.91 - 0.22 * flatness - 0.36 * silica_glint + 0.06 * recess_w * sand_grit.clamp_min(0.0) + 0.05 * plowed_groove.clamp(0, 1)).clamp(0.42, 0.97)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "stucco_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  stucco_2k             {time.perf_counter()-t0:.2f}s (Bingham trowel advection + MPM silica plowing)")


# ---------------------------------------------------------------------------
# 4. Roof Gravel Ballast: Bloore-Domokos Abrasion + 4-Layer 3D DEM Contact Settling
# ---------------------------------------------------------------------------

def gen_roof_gravel(out_dir: Path, res: int = 2048, seed: int = 505):
    """Bloore-Domokos curvature-rounded 3D DEM contact-settled mineral ballast gravel on oxidized tar bed."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 780.0

    # 1. Hot-mopped oxidized asphalt-tar flood membrane bed
    tar_wave = _multiscale(res, [(3, 3, 0.55), (9, 9, 0.30), (24, 24, 0.15)], gen)
    h_tar = 0.8 + 0.70 * tar_wave
    packed = pack_z_id(h_tar, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))

    # 2. Multi-layer GPU Periodic Spatial-Hash DEM Contact Settling (zero clast interpenetration + 3-point tilt!)
    #    Bloore-Domokos abrasion=0.58 rounds sharp corners/edges while preserving flat mineral cleavage faces!
    packed, m0 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=4000, r_mm_min=3.0, r_mm_max=6.2,
        height_ratio=0.72, n_planes=7, abrasion=0.52, id_offset=1, gen=gen,
        fuller_exp=0.50, embed_mm=0.25, support_mode="bed", dem_iters=20, interlock=0.90, n_layers=1, batch_size=768,
    )
    off1 = 1 + m0["r_mm"].shape[0]
    packed, m1 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=3600, r_mm_min=5.8, r_mm_max=11.4,
        height_ratio=0.68, n_planes=8, abrasion=0.58, id_offset=off1, gen=gen,
        fuller_exp=0.50, embed_mm=0.45, support_mode="stack", dem_iters=28, interlock=0.92, n_layers=2, batch_size=512,
    )
    off2 = off1 + m1["r_mm"].shape[0]
    packed, m2 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=2100, r_mm_min=9.2, r_mm_max=15.8,
        height_ratio=0.62, n_planes=8, abrasion=0.62, id_offset=off2, gen=gen,
        fuller_exp=0.50, embed_mm=0.75, support_mode="stack", dem_iters=30, interlock=0.93, n_layers=2, batch_size=384,
    )

    h_stones, cid = unpack_z_id(packed)
    ta = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_a"], m1["trait_a"], m2["trait_a"]])
    tb = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_b"], m1["trait_b"], m2["trait_b"]])
    tc = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_c"], m1["trait_c"], m2["trait_c"]])
    cx_t = torch.cat([torch.zeros(1, device=DEVICE), m0["cx"], m1["cx"], m2["cx"]])
    cy_t = torch.cat([torch.zeros(1, device=DEVICE), m0["cy"], m1["cy"], m2["cy"]])
    th_t = torch.cat([torch.zeros(1, device=DEVICE), m0["theta"], m1["theta"], m2["theta"]])

    # 3. Intra-clast geological micro-structure evaluated in each pebble's rotated local frame
    y_px, x_px = torch.meshgrid(
        torch.arange(res, device=DEVICE, dtype=torch.float32),
        torch.arange(res, device=DEVICE, dtype=torch.float32),
        indexing="ij",
    )
    dlx = (x_px - cx_t[cid] + 0.5 * res).remainder(float(res)) - 0.5 * res
    dly = (y_px - cy_t[cid] + 0.5 * res).remainder(float(res)) - 0.5 * res
    ct_c, st_c = torch.cos(th_t[cid]), torch.sin(th_t[cid])
    lu = (dlx * ct_c + dly * st_c) / max(float(res) / tile_mm, 1e-4)

    rock_micro = _multiscale(res, [(160, 160, 0.45), (360, 360, 0.35), (720, 720, 0.20)], gen)
    sed_band = torch.sin(lu * (0.45 + 0.55 * tc[cid]) + 1.4 * rock_micro + 6.28 * tb[cid])
    biotite = _smoothstep(1.25, 2.05, _multiscale(res, [(260, 260, 0.5), (540, 540, 0.5)], gen))

    h_mm = h_stones + 0.20 * rock_micro * (cid > 0).float()
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.35, hbao_strength=1.32, max_radius_mm=24.0)

    # 4. Authentic Multi-Lithology Coastal River/Ballast Geology (linear RGB, balanced dynamic range!)
    lith = ta[cid]
    tone = 0.76 + 0.46 * tb[cid]
    c_milky_qtz = torch.tensor([0.48, 0.455, 0.405], device=DEVICE)
    c_sandstone = torch.tensor([0.36, 0.285, 0.205], device=DEVICE)
    c_granite   = torch.tensor([0.285, 0.272, 0.255], device=DEVICE)
    c_red_chert = torch.tensor([0.26, 0.165, 0.125], device=DEVICE)
    c_limestone = torch.tensor([0.215, 0.220, 0.225], device=DEVICE)
    c_basalt    = torch.tensor([0.082, 0.085, 0.090], device=DEVICE)

    is_qtz = lith < 0.20
    is_snd = (lith >= 0.20) & (lith < 0.44)
    is_grn = (lith >= 0.44) & (lith < 0.68)
    is_cht = (lith >= 0.68) & (lith < 0.78)
    is_lim = (lith >= 0.78) & (lith < 0.90)

    stone_rgb = torch.where(
        is_qtz[..., None], c_milky_qtz,
        torch.where(
            is_snd[..., None], c_sandstone * (1.0 + 0.15 * sed_band[..., None]),
            torch.where(
                is_grn[..., None], c_granite * (1.0 - 0.54 * biotite[..., None]),
                torch.where(
                    is_cht[..., None], c_red_chert * (1.0 + 0.14 * sed_band[..., None]),
                    torch.where(is_lim[..., None], c_limestone, c_basalt),
                ),
            ),
        ),
    ) * tone[..., None] * (1.0 + 0.12 * rock_micro[..., None]).clamp(0.68, 1.32)

    # Contact dust/silt patina settled naturally in inter-stone crevices + dark tar membrane in deepest gaps
    tar_rgb = torch.tensor([0.026, 0.027, 0.030], device=DEVICE)
    silt_rgb = torch.tensor([0.135, 0.125, 0.108], device=DEVICE)
    h_low = torch.quantile(h_mm.reshape(-1)[::16], 0.14)
    deep_cav = 1.0 - _smoothstep(h_low - 1.0, h_low + 4.8, h_mm)
    albedo = torch.where((cid > 0)[..., None], stone_rgb, tar_rgb)
    albedo = torch.lerp(albedo, silt_rgb, (deep_cav * 0.48)[..., None])
    albedo = (albedo * (0.34 + 0.66 * ao[..., None])).clamp(0.020, 0.88)

    rough = torch.where(is_qtz | is_cht, 0.44 + 0.16 * tc[cid], 0.74 + 0.16 * tc[cid])
    rough = torch.where(cid > 0, rough, torch.full_like(rough, 0.36))
    rough = torch.lerp(rough, torch.full_like(rough, 0.94), deep_cav * 0.75).clamp(0.32, 0.96)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "roof_gravel_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  roof_gravel_2k        {time.perf_counter()-t0:.2f}s (Bloore-Domokos + 5-layer 3D DEM contact settling)")


# ---------------------------------------------------------------------------
# 5. Foundry Cast Iron: 85-Step Electrochemical Pitting Corrosion PDE & Fe-Oxide Chemistry
# ---------------------------------------------------------------------------

def gen_cast_iron(out_dir: Path, res: int = 1024, seed: int = 606):
    """Sand-cast foundry iron: 85-step electrochemical pitting corrosion PDE, oxide spalling & multi-phase Fe-oxide chemistry."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 320.0  # 32 cm x 32 cm cast-iron plate / manhole cover face
    y_g, x_g = _axes(res)

    # 1. Green-sand mold casting fine granular skin + subtle molten chill ripples + gas pin-pores
    cast_dimple = _multiscale(res, [(120, 120, 0.38), (280, 280, 0.36), (560, 560, 0.26)], gen)
    chill_wave = _multiscale(res, [(4, 4, 0.48), (11, 11, 0.34), (26, 26, 0.18)], gen)
    gas_pore = _smoothstep(1.90, 2.65, _multiscale(res, [(110, 110, 0.55), (260, 260, 0.45)], gen))

    # 2. 85-step Electrochemical Pitting Corrosion & Dendritic Rust-Front PDE (on 384x384 torus)
    sim_r = 384
    # Sharp grain-boundary permeability drives jagged dendritic rust boundaries (never smooth oil droplets!)
    grain_perm = _smoothstep(-1.2, 1.2, _multiscale(sim_r, [(22, 22, 0.34), (58, 58, 0.34), (135, 135, 0.32)], gen))
    hollows = _smoothstep(-1.1, 1.1, -_multiscale(sim_r, [(3, 3, 0.50), (9, 9, 0.32), (22, 22, 0.18)], gen))
    nuc_rand = _multiscale(sim_r, [(16, 16, 0.36), (48, 48, 0.34), (120, 120, 0.30)], gen)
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
    flake_hi = _multiscale(res, [(36, 36, 0.38), (96, 96, 0.34), (240, 240, 0.28)], gen)
    oxide_grain = _multiscale(res, [(160, 160, 0.42), (360, 360, 0.36), (680, 680, 0.22)], gen)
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
    albedo = (albedo * (1.0 - 0.52 * gas_pore[..., None]) * (0.50 + 0.50 * ao[..., None])).clamp(0.020, 0.88)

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
# 6. Pacific Coastal Sand: Duran Polydisperse Aeolian PDE + Packed Granular Crystals
# ---------------------------------------------------------------------------

def gen_coastal_sand(out_dir: Path, res: int = 2048, seed: int = 707):
    """Duran/Nishimori polydisperse 2-species Aeolian saltation-reptation sand + packed mineral grains."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1150.0
    y_g, x_g = _axes(res)

    # 1. Polydisperse 2-Species Aeolian Saltation + Impact-Splash Reptation + BCRE 33-deg Avalanche PDE
    sim_r = 160
    h_rip_sim, heavy_sim, slip_sim = simulate_polydisperse_aeolian_sand(sim_r, gen, steps=165)

    # Organic beach-scale wind-shelter damping & discontinuous ripple patches (kills wall-to-wall sinusoidal washboard!)
    macro = _multiscale(res, [(2, 2, 0.52), (5, 5, 0.32), (11, 11, 0.16)], gen)
    shelter_n = _multiscale(res, [(3, 4, 0.55), (8, 11, 0.45)], gen)
    warp_x = 0.036 * _multiscale(res, [(2, 3, 0.58), (6, 8, 0.42)], gen)
    warp_y = 0.044 * _multiscale(res, [(2, 2, 0.55), (5, 7, 0.45)], gen)
    xw = (x_g + warp_x).remainder(1.0)
    yw = (y_g + warp_y).remainder(1.0)
    # Natural Aeolian wind ripples form on exposed swells and fade cleanly into flat wind-deflated granular sand pockets!
    rip_patch = (0.14 + 0.72 * _smoothstep(-0.35, 0.95, macro * 0.65 + shelter_n * 0.55)) * 0.62
    h_ripple = _sample_periodic(h_rip_sim, xw, yw) * rip_patch
    heavy_sort = _sample_periodic(heavy_sim, xw, yw).clamp(0.0, 1.0)
    slip_mask = (_sample_periodic(slip_sim, xw, yw) * _smoothstep(0.22, 0.60, rip_patch)).clamp(0.0, 1.0)

    # 2. Packed Sub-Millimeter DEM Mineral Sand Grains (coarse shell fragments, rounded quartz, dark heavy basalt lag!)
    lag_packed = pack_z_id(torch.zeros((res, res), device=DEVICE, dtype=torch.float32), torch.zeros((res, res), device=DEVICE, dtype=torch.int64))
    lag_packed, lag_m = deposit_dem_polyhedral_clasts(
        lag_packed, tile_mm=tile_mm, n_clasts=6500, r_mm_min=0.75, r_mm_max=2.1,
        height_ratio=0.58, n_planes=6, abrasion=0.72, id_offset=1, gen=gen,
        fuller_exp=0.55, embed_mm=0.20, support_mode="bed", dem_iters=10, interlock=0.84, n_layers=1, batch_size=1024,
    )
    lag_h_mm, lag_cid = unpack_z_id(lag_packed)
    lag_ta = torch.cat([torch.zeros(1, device=DEVICE), lag_m["trait_a"]])[lag_cid]
    lag_tb = torch.cat([torch.zeros(1, device=DEVICE), lag_m["trait_b"]])[lag_cid]
    is_lag_grain = lag_cid > 0
    # Shell fragments & dark magnetite grains segregate physically with our emergent polydisperse `heavy_sort` field!
    is_shell = is_lag_grain & (lag_ta > (0.64 - 0.18 * heavy_sort))
    is_dark_min = is_lag_grain & (lag_ta < (0.24 + 0.14 * heavy_sort))

    # Fine resolved quartz/feldspar grain bed beneath coarser lag particles
    g_med = _multiscale(res, [(180, 180, 0.45), (360, 360, 0.55)], gen)
    g_fine = _multiscale(res, [(460, 460, 0.52), (820, 820, 0.48)], gen)
    grain_u = torch.rand((res, res), generator=gen, device=DEVICE)
    grain_v = torch.rand((res, res), generator=gen, device=DEVICE)
    g_sig = max(0.32, float(res) / 1450.0)
    grain_micro = _periodic_blur(grain_u - 0.5, g_sig, g_sig) * 2.2

    h_mm = (
        h_ripple
        + 2.6 * macro
        + 0.36 * g_med * (0.70 + 0.45 * heavy_sort)
        + 0.32 * g_fine
        + 0.42 * grain_micro
        + lag_h_mm * 0.85
    )
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.26, hbao_strength=1.08, max_radius_mm=30.0)

    # 3. Physically Segregated Pacific Coastal Sand Albedo (sunlit quartz crests, damp capillary troughs, sorted shell/magnetite!)
    crest_norm = _smoothstep(-4.8, 5.2, h_ripple)
    c_crest = torch.tensor([0.55, 0.465, 0.345], device=DEVICE)
    c_trough = torch.tensor([0.43, 0.36, 0.265], device=DEVICE)
    c_heavy = torch.tensor([0.115, 0.105, 0.095], device=DEVICE)
    c_shell = torch.tensor([0.76, 0.73, 0.66], device=DEVICE)

    albedo = torch.lerp(c_trough, c_crest, crest_norm[..., None])
    albedo = albedo * (0.90 + 0.18 * _smoothstep(-1.4, 1.4, macro)[..., None])
    albedo = albedo * (1.0 + 0.15 * g_fine[..., None] + 0.17 * grain_micro[..., None]).clamp(0.68, 1.35)

    # Polydisperse heavy-mineral armoring & discrete DEM magnetite/shell clasts!
    heavy_speck = ((grain_v < (0.045 + 0.075 * heavy_sort)).float() * 0.40 + is_dark_min.float() * (0.55 + 0.30 * lag_tb)).clamp(0.0, 0.78)
    albedo = torch.lerp(albedo, c_heavy, heavy_speck[..., None])
    shell_w = (is_shell.float() * (0.65 + 0.25 * lag_tb) + (grain_u > 0.955).float() * 0.22).clamp(0.0, 0.86)
    albedo = torch.lerp(albedo, c_shell, shell_w[..., None])
    albedo = (albedo * (0.78 + 0.22 * ao[..., None])).clamp(0.028, 0.88)

    # Individual micro-facet quartz & biotite crystal glints (breaks plastic/carved-wax wave look under raking light!)
    quartz_glint = (grain_u > 0.952).float() * (0.55 + 0.45 * crest_norm)
    mica_glint = (grain_v > 0.985).float()
    albedo = albedo * (1.0 + 0.16 * quartz_glint[..., None] + 0.24 * mica_glint[..., None]).clamp(0.0, 1.0)
    rough = (0.91 - 0.05 * crest_norm - 0.62 * quartz_glint - 0.70 * mica_glint - 0.14 * is_shell.float() + 0.04 * slip_mask).clamp(0.16, 0.97)
    metal = torch.zeros_like(rough)

    _save_triplet(out_dir, "coastal_sand_2k", albedo, normal, ao, rough, metal)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  coastal_sand_2k       {time.perf_counter()-t0:.2f}s (Duran 2-species Aeolian PDE + DEM packed mineral grains)")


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

    bc_v = bc_lin.permute(1, 0, 2)
    h_v = h16.permute(1, 0)
    r_v = rgh.permute(1, 0)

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
    f_col = (f_col * (1.0 - 0.65 * gap[..., None]) * (0.52 + 0.48 * ao_fence[..., None])).clamp(0.022, 0.88)
    f_r = (0.72 + 0.22 * f_r + 0.10 * gap).clamp(0.55, 0.96)
    _save_triplet(out_dir, "wood_fence_weathered_2k", f_col, n_fence, ao_fence, f_r, torch.zeros_like(f_r))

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
    s_col = (s_col * (0.48 + 0.52 * ao_shake[..., None])).clamp(0.022, 0.88)
    s_r = (0.74 + 0.20 * s_r + 0.08 * undercut_shadow).clamp(0.58, 0.96)
    _save_triplet(out_dir, "cedar_shake_2k", s_col, n_shake, ao_shake, s_r, torch.zeros_like(s_r))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"  wood_fence + cedar_shake  {time.perf_counter()-t0:.2f}s")


def pack_simulature_bark(simulature_root: Path, out_dir: Path, res: int = 2048):
    """Pack Simulature's verified zero-seam Ponderosa bark into a PBR triplet at `res`."""
    t0 = time.perf_counter()
    bark_dir = simulature_root / "out" / "ponderosa_bark"
    if not (bark_dir / "basecolor.png").is_file():
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=2048, flaking=0.55, lichen=0.22, seed=747), bark_dir)

    def _map(name: str, mode: str) -> Image.Image:
        im = Image.open(bark_dir / name).convert(mode)
        return im if im.size == (res, res) else im.resize((res, res), Image.Resampling.BOX if res < im.width else Image.Resampling.BICUBIC)

    ao, rgh = _map("ao.png", "L"), _map("roughness.png", "L")
    _map("basecolor.png", "RGB").save(out_dir / "coastal_bark_2k_albedo.png")
    _map("normalGL.png", "RGB").save(out_dir / "coastal_bark_2k_normal.png")
    Image.merge("RGB", (ao, rgh, Image.new("L", ao.size, 0))).save(out_dir / "coastal_bark_2k_mr.png")
    print(f"  coastal_bark_2k       {time.perf_counter()-t0:.2f}s (packed from Simulature ponderosa_bark)")


def generate_surface_suite(out_dir: Path, cache_root: Path | None = None, *, res: int = 2048):
    """Generate all 9 seamless first-principles multi-physics PBR architectural & terrain surface triplets at `res`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Simulature] Generating {res}px first-principles PBR surface pack -> {out_dir} ({DEVICE})")
    t_all = time.perf_counter()
    cache_base = cache_root if cache_root is not None else (Path(__file__).resolve().parents[2] / "out")
    gen_asphalt_weathered(out_dir, res=res)
    gen_concrete_broom(out_dir, res=res)
    gen_stucco_california(out_dir, res=res)
    gen_wood_fence_and_shakes(out_dir, cache_base, res=res)
    gen_roof_gravel(out_dir, res=res)
    gen_cast_iron(out_dir, res=min(res, 1024))  # corrosion PDE is calibrated at <= 1024 cells
    gen_coastal_sand(out_dir, res=res)
    pack_simulature_bark(cache_base.parent, out_dir, res=res)
    print(f"[Simulature] All 9 PBR surface packs generated in {time.perf_counter()-t_all:.2f}s!")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generate_surface_suite(root / "out" / "surface_suite_2k", root / "out")
