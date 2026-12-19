"""First-Principles GPU Geology & Soil Material Physics Simulators (CUDA).

Synthesizes 6 physically simulated, strictly toroidal (zero-seam) PBR surface packs:
  1. `gen_sierra_granite`     — Voronoi polymineralic crystal interlocking (quartz/feldspar/biotite) + exfoliation & lichen
  2. `gen_coastal_sandstone`  — Stratified sedimentary bedding + differential salt/wind erosion + Liesegang iron banding
  3. `gen_river_cobbles`      — 3D DEM Bloore-Domokos fluvial-rounded cobbles in wet river sand bedload
  4. `gen_forest_duff`        — Multi-layer GPU fallen pine needles, woody twigs & decomposed dark humus litter
  5. `gen_mudflat_clay`       — Coupled shrinkage phase-field desiccation mud-crack curling plates
  6. `gen_alpine_snow_crust`  — Aeolian sastrugi snow ripples + ice-crystal micro-facet glint + physically bounded albedo
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from simulature.matter._dem_clasts import deposit_dem_polyhedral_clasts, pack_z_id, unpack_z_id
from simulature.matter._viscoplastic import solve_phase_field_fracture
from simulature.matter.architectural import (
    DEVICE,
    _axes,
    _height_to_normal_hbao,
    _multiscale,
    _periodic_blur,
    _save_triplet,
    _smoothstep,
)
from simulature.mechanics.fracture_wear import simulate_anisotropic_fracture


def _periodic_voronoi_crystals(
    res: int, cells: int, jitter: float, gen: torch.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly periodic Voronoi mineral crystal tessellation -> `(edge_gap, cell_id_norm, cell_rand2)`."""
    px = torch.rand((cells, cells), generator=gen, device=device) * jitter + 0.5 * (1.0 - jitter)
    py = torch.rand((cells, cells), generator=gen, device=device) * jitter + 0.5 * (1.0 - jitter)
    t1 = torch.rand((cells, cells), generator=gen, device=device)
    t2 = torch.rand((cells, cells), generator=gen, device=device)
    y_g, x_g = _axes(res)
    u = x_g * cells
    v = y_g * cells
    iu, iv = u.floor().long(), v.floor().long()
    fu, fv = u - iu.float(), v - iv.float()
    f1 = torch.full((res, res), 1e9, device=device)
    f2 = torch.full((res, res), 1e9, device=device)
    cid1 = torch.zeros((res, res), device=device)
    cid2 = torch.zeros((res, res), device=device)
    for dy in (-1, 0, 1):
        nv = (iv + dy) % cells
        for dx in (-1, 0, 1):
            nu = (iu + dx) % cells
            rx = dx + px[nv, nu] - fu
            ry = dy + py[nv, nu] - fv
            d = torch.sqrt(rx * rx + ry * ry + 1e-8)
            better = d < f1
            f2 = torch.where(better, f1, torch.minimum(f2, d))
            f1 = torch.where(better, d, f1)
            cid1 = torch.where(better, t1[nv, nu], cid1)
            cid2 = torch.where(better, t2[nv, nu], cid2)
    return (f2 - f1).clamp(0.0, 1.5), cid1, cid2


def gen_sierra_granite(out_dir: Path, res: int = 1024, seed: int = 1101):
    """Sierra Nevada exfoliating plutonic granite: Voronoi quartz/feldspar/biotite crystals + phase-field joints + lichen."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 750.0

    # 1. Macro glacial-exfoliated bedrock relief & stepped conchoidal spall shelves
    macro = _multiscale(res, [(3, 3, 0.48), (8, 8, 0.34), (20, 20, 0.18)], gen)
    sheeting = _multiscale(res, [(5, 3, 0.55), (14, 9, 0.45)], gen)
    # 2. Polymineralic crystalline interlocking (coarse phenocrysts + fine groundmass!)
    gap_c, min_c, orient_c = _periodic_voronoi_crystals(res, cells=96, jitter=0.84, gen=gen, device=DEVICE)
    gap_f, min_f, orient_f = _periodic_voronoi_crystals(res, cells=192, jitter=0.88, gen=gen, device=DEVICE)
    micro_grain = _multiscale(res, [(160, 160, 0.5), (360, 360, 0.5)], gen)

    # Mineral phase assignment: 34% milky quartz, 34% K-feldspar, 20% plagioclase, 12% dark biotite mica!
    min_id = torch.where(gap_c < 0.18, min_f, min_c)
    min_ori = torch.where(gap_c < 0.18, orient_f, orient_c)
    is_biotite = min_id < 0.13
    is_plag = (min_id >= 0.13) & (min_id < 0.36)
    is_feld = (min_id >= 0.36) & (min_id < 0.68)
    is_quartz = min_id >= 0.68

    # 3. Moulinec-Suquet phase-field tectonic & thermal-shock joint fractures
    E_g = (1.0 + 0.50 * is_quartz.float() - 0.30 * is_biotite.float()).clamp(0.6, 2.0)
    Gc_g = (1.30 + 0.35 * macro).clamp(0.5, 2.5)
    joints, _ = solve_phase_field_fracture(
        E_g, Gc_g, sim_res=min(192, res), strain_max=(0.64, 0.42, 0.16),
        eq_iters=10, n_flaws=6, gen=gen, out_res=res, tile_mm=tile_mm,
        crack_width_mm=1.1, trace_steps=160,
    )

    # Exfoliation spall lip + crystal facet micro-step relief
    crystal_h = 0.65 * (min_ori - 0.5) + 0.25 * _smoothstep(0.0, 0.16, gap_c) - 0.45 * is_biotite.float()
    h_mm = 7.5 * macro + 3.2 * torch.tanh(sheeting * 1.4) + 1.15 * crystal_h + 0.35 * micro_grain - 6.8 * joints
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.22, max_radius_mm=28.0)

    c_quartz = torch.tensor([0.60, 0.59, 0.56], device=DEVICE) ** 2.2
    c_feld = torch.tensor([0.55, 0.50, 0.44], device=DEVICE) ** 2.2
    c_plag = torch.tensor([0.46, 0.45, 0.43], device=DEVICE) ** 2.2
    c_biotite = torch.tensor([0.18, 0.18, 0.19], device=DEVICE) ** 2.2

    stone = torch.where(
        is_biotite[..., None], c_biotite,
        torch.where(is_plag[..., None], c_plag, torch.where(is_feld[..., None], c_feld, c_quartz)),
    ) * (0.82 + 0.34 * min_ori[..., None]) * (1.0 + 0.10 * micro_grain[..., None]).clamp(0.65, 1.35)

    # Subtle golden-rust iron-oxidation stain along joints + crisp alpine crustose lichen rosettes!
    iron_halo = _periodic_blur(joints, max(2.0, res / 110.0), max(2.0, res / 110.0))
    stone = torch.lerp(stone, torch.tensor([0.24, 0.15, 0.08], device=DEVICE), (iron_halo * 0.55).clamp(0.0, 0.55)[..., None])
    lich_n = _multiscale(res, [(16, 16, 0.45), (48, 48, 0.35), (140, 140, 0.20)], gen)
    lich_m = torch.sigmoid((lich_n - 0.85) * 14.0) * (1.0 - joints) * _smoothstep(-0.3, 0.8, macro)
    stone = torch.lerp(stone, torch.tensor([0.34, 0.40, 0.22], device=DEVICE) ** 2.2, (lich_m * 0.65)[..., None])
    albedo = (stone * (1.0 - 0.32 * joints[..., None])).clamp(0.04, 1.0)

    # Specular crystal cleavage glint on quartz & biotite mica facets!
    mica_glint = is_biotite.float() * (min_ori > 0.68).float()
    qtz_glint = is_quartz.float() * (min_ori > 0.78).float()
    rough = (0.78 - 0.50 * mica_glint - 0.36 * qtz_glint + 0.14 * lich_m + 0.12 * joints).clamp(0.20, 0.96)
    _save_triplet(out_dir, "sierra_granite_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  sierra_granite_2k     {time.perf_counter()-t0:.2f}s (Voronoi quartz/feldspar/biotite + joints + lichen)")


def gen_coastal_sandstone(out_dir: Path, res: int = 1024, seed: int = 1102):
    """Stratified California coastal bluff sandstone/shale: sedimentary bedding + tafoni salt pits + Liesegang iron bands."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1100.0
    y_g, x_g = _axes(res)

    # 1. Warped sedimentary bedding coordinates (cross-bedded layers!)
    fold = 0.055 * _multiscale(res, [(2, 3, 0.60), (6, 8, 0.40)], gen) + 0.014 * _multiscale(res, [(16, 20, 1.0)], gen)
    bed_y = (y_g + fold).remainder(1.0)
    # Multi-frequency stratified sedimentary beds (alternating hard sandstone ribs & soft recessed shale!)
    strata_macro = torch.sin(bed_y * 2.0 * math.pi * 6.0) * 0.55 + torch.sin(bed_y * 2.0 * math.pi * 15.0 + 1.1) * 0.30 + torch.sin(bed_y * 2.0 * math.pi * 34.0 - 0.6) * 0.15
    hard_rib = _smoothstep(-0.25, 0.65, strata_macro)
    soft_shale = 1.0 - hard_rib

    # 2. Coastal salt-weathering honeycomb tafoni pits selectively eroding softer beds!
    taf_n = _multiscale(res, [(18, 12, 0.45), (44, 30, 0.35), (96, 72, 0.20)], gen)
    tafoni = _smoothstep(0.65, 1.85, taf_n) * (0.35 + 0.65 * soft_shale)
    sand_grain = _multiscale(res, [(180, 180, 0.45), (420, 420, 0.55)], gen)
    v_joint = _smoothstep(1.35, 2.35, -_multiscale(res, [(16, 4, 0.55), (44, 10, 0.45)], gen)) * hard_rib

    h_mm = 8.5 * strata_macro + 3.2 * hard_rib - 7.8 * tafoni - 5.2 * v_joint + 0.85 * sand_grain
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.28, hbao_strength=1.24, max_radius_mm=32.0)

    # 3. Liesegang iron-oxide geochemical color banding (warm ochre, bleached buff, rusty sienna, grey shale)
    liesegang = _smoothstep(-0.8, 1.1, torch.sin(bed_y * 2.0 * math.pi * 11.0 + 1.8 * _multiscale(res, [(5, 5, 1.0)], gen)))
    c_buff = torch.tensor([0.52, 0.43, 0.30], device=DEVICE) ** 2.2
    c_ochre = torch.tensor([0.46, 0.30, 0.16], device=DEVICE) ** 2.2
    c_shale = torch.tensor([0.28, 0.25, 0.21], device=DEVICE) ** 2.2
    c_salt = torch.tensor([0.78, 0.75, 0.68], device=DEVICE) ** 2.2

    alb = torch.lerp(c_shale, c_buff, hard_rib[..., None])
    alb = torch.lerp(alb, c_ochre, (liesegang * 0.58)[..., None])
    alb = alb * (1.0 + 0.15 * sand_grain[..., None]).clamp(0.65, 1.35)
    # Pale salt efflorescence rim around eroded tafoni pits
    salt_rim = _smoothstep(0.10, 0.45, tafoni) * (1.0 - _smoothstep(0.50, 0.90, tafoni))
    alb = torch.lerp(alb, c_salt, (salt_rim * 0.48)[..., None])
    albedo = (alb * (1.0 - 0.45 * v_joint[..., None])).clamp(0.04, 1.0)
    rough = (0.86 + 0.08 * tafoni - 0.07 * hard_rib + 0.05 * sand_grain).clamp(0.65, 0.97)
    _save_triplet(out_dir, "coastal_sandstone_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  coastal_sandstone_2k  {time.perf_counter()-t0:.2f}s (stratified bedding + tafoni salt erosion + Liesegang bands)")


def gen_river_cobbles(out_dir: Path, res: int = 1024, seed: int = 1103):
    """Fluvial water-tumbled multi-lithology rounded river cobbles packed over wet sand/silt bedload."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0

    # Wet dark river-sand/pebble bedload beneath cobbles
    sand_bed = 2.0 + 1.4 * _multiscale(res, [(6, 6, 0.5), (24, 24, 0.3), (120, 120, 0.2)], gen)
    packed = pack_z_id(sand_bed, torch.zeros((res, res), device=DEVICE, dtype=torch.int64))
    # High Bloore-Domokos abrasion (0.82-0.88) -> smooth water-tumbled rounded river cobbles!
    packed, m0 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=480, r_mm_min=16.0, r_mm_max=34.0,
        height_ratio=0.56, n_planes=10, abrasion=0.84, id_offset=1, gen=gen,
        fuller_exp=0.48, embed_mm=4.0, support_mode="bed", dem_iters=24, interlock=0.92, n_layers=1, batch_size=256,
    )
    off1 = 1 + m0["r_mm"].shape[0]
    packed, m1 = deposit_dem_polyhedral_clasts(
        packed, tile_mm=tile_mm, n_clasts=420, r_mm_min=26.0, r_mm_max=56.0,
        height_ratio=0.50, n_planes=11, abrasion=0.88, id_offset=off1, gen=gen,
        fuller_exp=0.45, embed_mm=5.5, support_mode="stack", dem_iters=28, interlock=0.94, n_layers=2, batch_size=256,
    )
    h_cob, cid = unpack_z_id(packed)
    ta = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_a"], m1["trait_a"]])
    tb = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_b"], m1["trait_b"]])
    tc = torch.cat([torch.zeros(1, device=DEVICE), m0["trait_c"], m1["trait_c"]])
    micro = _multiscale(res, [(90, 90, 0.45), (240, 240, 0.55)], gen)
    h_mm = h_cob + 0.22 * micro * (cid > 0).float()
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.35, hbao_strength=1.30, max_radius_mm=34.0)

    # Multi-lithology Sierra river cobbles (granite, slate, pale quartzite, red jasper, greenstone)
    lith = ta[cid]
    tone = 0.78 + 0.44 * tb[cid]
    pal = torch.tensor([
        [0.54, 0.52, 0.48],  # Sierra river granite
        [0.24, 0.26, 0.29],  # dark slate/basalt
        [0.64, 0.58, 0.46],  # warm banded quartzite
        [0.45, 0.28, 0.19],  # red jasper / ironstone cobble
        [0.33, 0.39, 0.32],  # river greenstone
    ], device=DEVICE) ** 2.2
    idx_p = (lith * 4.999).long().clamp(0, 4)
    # Subtle quartz mineral speckling inside each cobble
    speck = 0.88 + 0.24 * _smoothstep(-1.0, 1.2, micro)
    cob_rgb = pal[idx_p] * tone[..., None] * speck[..., None]
    bed_rgb = torch.tensor([0.16, 0.14, 0.11], device=DEVICE) ** 2.2 * (0.85 + 0.30 * micro.clamp(-0.6, 0.8)[..., None])
    alb = torch.where((cid > 0)[..., None], cob_rgb, bed_rgb)

    # Capillary wet waterline: lower bedload + cobble bases are darker & glossy wet; dry crowns show mineral variety!
    h_wet_line = torch.quantile(h_mm.reshape(-1)[::16], 0.52)
    wet_m = 1.0 - _smoothstep(h_wet_line - 3.5, h_wet_line + 6.5, h_mm)
    # Subtle olive riparian algae biofilm on submerged/wet cobble flanks
    algae = wet_m * _smoothstep(0.25, 1.35, _multiscale(res, [(24, 24, 0.6), (68, 68, 0.4)], gen)) * (cid > 0).float()
    alb = torch.lerp(alb, torch.tensor([0.10, 0.16, 0.055], device=DEVICE) ** 2.2, (algae * 0.38)[..., None])
    alb = (alb * (1.0 - 0.28 * wet_m[..., None])).clamp(0.04, 1.0)

    rough = torch.lerp(0.52 + 0.22 * tc[cid], torch.full_like(h_mm, 0.10), wet_m * 0.90)
    rough = torch.where(cid > 0, rough, torch.full_like(rough, 0.20)).clamp(0.08, 0.94)
    _save_triplet(out_dir, "river_cobbles_2k", alb.clamp(0.0, 1.0), normal, ao, rough, torch.zeros_like(rough))
    print(f"  river_cobbles_2k      {time.perf_counter()-t0:.2f}s (3D DEM fluvial-tumbled cobbles + capillary wet sheen)")


def gen_forest_duff(out_dir: Path, res: int = 1024, seed: int = 1104):
    """Layered GPU forest floor pine-needle litter, woody twigs, bark chips & dark decomposed humus."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 700.0
    px_per_mm = float(res) / tile_mm

    # 1. Dark organic forest humus substrate
    humus_n = _multiscale(res, [(8, 8, 0.45), (28, 28, 0.35), (110, 110, 0.20)], gen)
    h_buf = 1.2 + 0.9 * humus_n
    c_humus = torch.tensor([0.095, 0.068, 0.042], device=DEVICE) ** 2.2
    alb = c_humus.view(1, 1, 3) * (0.75 + 0.45 * _smoothstep(-1.4, 1.4, humus_n)[..., None])
    rgh = torch.full((res, res), 0.93, device=DEVICE)

    # 2. Deposit 5 rich chronological botanical litter strata on GPU (humus -> decayed -> russet -> golden waxy needles -> bleached twigs & bark chips!)
    strata_specs = [
        (3600, 38.0, 82.0, 0.95, (0.15, 0.095, 0.048), 1.8, 0.92),  # old decomposing dark needles
        (3200, 48.0, 96.0, 1.05, (0.36, 0.195, 0.072), 3.4, 0.78),  # mid-season cinnamon-russet needles
        (2400, 56.0, 114.0, 1.18, (0.56, 0.34, 0.125), 5.0, 0.54),  # fresh sunlit golden-amber waxy needles!
        (320,  26.0, 68.0, 3.60, (0.34, 0.24, 0.165), 6.1, 0.84),   # weathered bark chips & cone scales
        (140,  42.0, 115.0, 4.40, (0.52, 0.45, 0.35), 6.8, 0.88),   # pale sun-bleached fallen woody twigs!
    ]
    h_flat = h_buf.view(-1)
    for layer_i, (n_items, l_min, l_max, w_mm, rgb_srgb, z_base, layer_rgh) in enumerate(strata_specs):
        # Sample oriented curved needle/twig strokes in parallel batches
        cx = torch.rand((n_items,), generator=gen, device=DEVICE) * float(res)
        cy = torch.rand((n_items,), generator=gen, device=DEVICE) * float(res)
        ang = torch.rand((n_items,), generator=gen, device=DEVICE) * (2.0 * math.pi)
        length_px = (l_min + (l_max - l_min) * torch.rand((n_items,), generator=gen, device=DEVICE)) * px_per_mm
        bend = (torch.rand((n_items,), generator=gen, device=DEVICE) - 0.5) * 0.22
        tone = 0.76 + 0.48 * torch.rand((n_items,), generator=gen, device=DEVICE)
        z_jit = z_base + 1.1 * torch.rand((n_items,), generator=gen, device=DEVICE)

        n_pts = 18 if w_mm < 2.0 else 14
        ts = torch.linspace(-0.5, 0.5, n_pts, device=DEVICE)[None, :]  # (1, S)
        ca, sa = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
        along = ts * length_px[:, None]
        lat = bend[:, None] * length_px[:, None] * (0.25 - ts * ts)
        px_c = (cx[:, None] + ca * along - sa * lat).long()
        py_c = (cy[:, None] + sa * along + ca * lat).long()

        # 3-point conformal bed support draping (needles/twigs bridge smoothly across underlying litter!)
        z_start = h_buf[py_c[:, 0].remainder(res), px_c[:, 0].remainder(res)]
        z_mid = h_buf[py_c[:, n_pts // 2].remainder(res), px_c[:, n_pts // 2].remainder(res)]
        z_end = h_buf[py_c[:, -1].remainder(res), px_c[:, -1].remainder(res)]
        u_t = ts + 0.5  # [0..1]
        z_lin = z_start[:, None] * (1.0 - u_t) + z_end[:, None] * u_t
        z_arch = torch.maximum(z_lin, z_mid[:, None]) + 0.35 * torch.sin(u_t * math.pi) * (0.6 + 0.4 * (layer_i / 4.0))
        z_drape = z_arch + (0.28 + 0.35 * torch.rand((n_items, 1), generator=gen, device=DEVICE))

        # Half-width in pixels
        hw = max(0, int(round(w_mm * 0.5 * px_per_mm)))
        base_col = torch.tensor(rgb_srgb, device=DEVICE) ** 2.2
        layer_h = torch.full((res, res), -1e3, device=DEVICE)
        layer_tone = torch.ones((res, res), device=DEVICE)
        lh_f = layer_h.view(-1)
        lt_f = layer_tone.view(-1)
        # Stamp needle/twig thickness cross-section draped conformally over bed
        for oy in range(-hw, hw + 1):
            for ox in range(-hw, hw + 1):
                if hw > 0 and (ox * ox + oy * oy) > (hw + 0.35) ** 2:
                    continue
                profile = math.sqrt(max(0.0, 1.0 - (ox * ox + oy * oy) / max(float((hw + 1) ** 2), 1.0)))
                z_val = (z_drape + (w_mm * 0.72) * profile).reshape(-1)
                t_val = tone[:, None].expand(-1, n_pts).reshape(-1)
                idx_f = (((py_c + oy).remainder(res)) * res + ((px_c + ox).remainder(res))).reshape(-1)
                lh_f.scatter_reduce_(0, idx_f, z_val, reduce="amax", include_self=True)
                lt_f.scatter_(0, idx_f, t_val)

        hit = layer_h > h_buf
        h_buf = torch.where(hit, layer_h, h_buf)
        item_rgb = (base_col.view(1, 1, 3) * layer_tone[..., None]).clamp(0.0, 1.0)
        alb = torch.where(hit[..., None], item_rgb, alb)
        rgh = torch.where(hit, torch.full_like(rgh, layer_rgh), rgh)

    h_mm = _periodic_blur(h_buf, 0.35, 0.35)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.30, hbao_strength=1.35, max_radius_mm=16.0)
    # Subtle dappled olive-green forest floor moss specks nestled between dark humus cavities
    moss_s = _smoothstep(0.85, 1.85, _multiscale(res, [(18, 18, 0.55), (56, 56, 0.45)], gen)) * (1.0 - _smoothstep(3.0, 5.2, h_buf))
    alb = torch.lerp(alb, torch.tensor([0.14, 0.21, 0.055], device=DEVICE) ** 2.2, (moss_s * 0.52)[..., None])
    albedo = alb.clamp(0.04, 1.0)
    _save_triplet(out_dir, "forest_duff_2k", albedo, normal, ao, rgh.clamp(0.46, 0.97), torch.zeros_like(rgh))
    print(f"  forest_duff_2k        {time.perf_counter()-t0:.2f}s (4-layer GPU pine needles, twigs & humus)")


def gen_mudflat_clay(out_dir: Path, res: int = 1024, seed: int = 1105):
    """Desiccated polygonal mudflat clay: coupled shrinkage cracking + upturned saucer-curled plates."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 900.0

    silt_micro = _multiscale(res, [(24, 24, 0.35), (84, 84, 0.35), (240, 240, 0.30)], gen)
    base_h = 0.6 * _multiscale(res, [(4, 4, 0.6), (12, 12, 0.4)], gen) + 0.28 * silt_micro
    frac = simulate_anisotropic_fracture(
        base_h, mode="mud_desiccation", load_intensity=0.82, tile_mm=tile_mm, seed=seed
    )
    h_mm = frac["height_fractured_mm"]
    crack = frac["crack_field"]
    curl = (frac["curl_lift_mm"] / frac["curl_lift_mm"].max().clamp_min(1e-3)).clamp(0.0, 1.0)
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.25, hbao_strength=1.32, max_radius_mm=26.0)

    # Sun-baked pale silty rims on curled plate edges vs. dark damp recessed crack interiors!
    c_plate = torch.tensor([0.34, 0.285, 0.22], device=DEVICE) ** 2.2
    c_baked = torch.tensor([0.52, 0.455, 0.37], device=DEVICE) ** 2.2
    c_crack = torch.tensor([0.075, 0.058, 0.042], device=DEVICE) ** 2.2
    alb = torch.lerp(c_plate, c_baked, (curl * 0.78)[..., None])
    alb = alb * (1.0 + 0.14 * silt_micro[..., None]).clamp(0.7, 1.3)
    alb = torch.lerp(alb, c_crack, (crack * 0.90)[..., None])
    albedo = alb.clamp(0.04, 1.0)
    rough = torch.lerp(0.84 + 0.09 * curl, torch.full_like(crack, 0.58), crack * 0.7).clamp(0.48, 0.96)
    _save_triplet(out_dir, "mudflat_clay_2k", albedo, normal, ao, rough, torch.zeros_like(rough))
    print(f"  mudflat_clay_2k       {time.perf_counter()-t0:.2f}s (shrinkage desiccation cracking + curled plates)")


def gen_alpine_snow_crust(out_dir: Path, res: int = 1024, seed: int = 1106):
    """Wind-scoured alpine snow crust: asymmetric sastrugi drifts + sun-cup melt dimples + micro-crystal ice sparkle."""
    t0 = time.perf_counter()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tile_mm = 1200.0
    y_g, x_g = _axes(res)

    # Asymmetric wind-carved sastrugi drifts (steep windward brow, gentle leeward tail) + crystalline ice facets
    w_warp = 0.065 * _multiscale(res, [(3, 3, 0.6), (9, 9, 0.4)], gen)
    phase = ((y_g * 5.0 + 0.35 * x_g + w_warp * 5.0)).remainder(1.0)
    sastrugi = torch.sin(phase * math.pi) ** 1.75 - 0.42 * torch.sin(phase * 2.0 * math.pi)
    suncup = -_smoothstep(0.32, 1.55, _multiscale(res, [(16, 16, 0.55), (38, 38, 0.45)], gen))
    sugar = _multiscale(res, [(140, 140, 0.45), (340, 340, 0.55)], gen)
    h_mm = 13.5 * sastrugi + 3.8 * suncup + 0.65 * sugar
    normal, ao = _height_to_normal_hbao(h_mm, tile_mm=tile_mm, normal_blur_px=0.22, hbao_strength=1.12, max_radius_mm=34.0)

    # Individual ice-crystal micro-facet normal tilts + diamond-dust specular sparkle!
    sparkle = (torch.rand((res, res), generator=gen, device=DEVICE) > 0.935).float()
    sp_ang = torch.rand((res, res), generator=gen, device=DEVICE) * (2.0 * math.pi)
    n_v = normal * 2.0 - 1.0
    n_v = torch.stack([
        n_v[..., 0] + sparkle * 0.24 * torch.cos(sp_ang),
        n_v[..., 1] + sparkle * 0.24 * torch.sin(sp_ang),
        n_v[..., 2],
    ], dim=-1)
    n_v = n_v / torch.linalg.norm(n_v, dim=-1, keepdim=True).clamp_min(1e-6)
    normal = (0.5 + 0.5 * n_v).clamp(0.0, 1.0)

    # Physically bounded snow albedo (max <= 0.84 linear!) with strong Beer-Lambert glacier-blue subsurface trough scatter!
    c_crest = torch.tensor([0.83, 0.845, 0.865], device=DEVICE)
    c_trough = torch.tensor([0.38, 0.58, 0.84], device=DEVICE)
    crest_w = _smoothstep(-0.35, 0.78, sastrugi + 0.32 * suncup)
    alb = torch.lerp(c_trough, c_crest, crest_w[..., None])
    alb = alb.clamp(0.04, 0.85)

    crust_glaze = _smoothstep(0.15, 0.88, sastrugi)
    rough = (0.68 - 0.28 * crust_glaze - 0.62 * sparkle + 0.06 * sugar).clamp(0.04, 0.88)
    _save_triplet(out_dir, "alpine_snow_crust_2k", alb, normal, ao, rough, torch.zeros_like(rough))
    print(f"  alpine_snow_crust_2k  {time.perf_counter()-t0:.2f}s (sastrugi wind drifts + ice-crystal micro-glint)")


def generate_geology_soil_suite(out_dir: Path, res: int = 1024):
    """Generate all 6 seamless CUDA geology & soil PBR triplets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_sierra_granite(out_dir, res=res)
    gen_coastal_sandstone(out_dir, res=res)
    gen_river_cobbles(out_dir, res=res)
    gen_forest_duff(out_dir, res=res)
    gen_mudflat_clay(out_dir, res=res)
    gen_alpine_snow_crust(out_dir, res=res)
