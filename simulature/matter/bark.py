"""Periodic hoop damage, anisotropic competing fracture fronts and cork terraces."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from simulature.matter.pbr_io import save_maps

import torch
import torch.nn.functional as F



@dataclass
class BarkRecipe:
    species: str = "ponderosa_pine"   # ponderosa_pine | scots_pine | coast_oak | black_oak | incense_cedar | white_alder | california_fan_palm
    res: int = 2048
    trunk_circumference_mm: float = 900.0
    trunk_height_mm: float = 900.0
    expansion_steps: int = 42
    flaking: float = 0.55             # 0..1 outer cork delamination
    lichen: float = 0.22              # 0..1 moisture/exposure lichen
    seed: int = 404
    export_macro_disp: bool = False   # write 16-bit macro silhouette displacement map (macro_disp16.png)
    export_mechanics: bool = False    # run continuum fracture mechanics solver -> mechanics.npz


BARK_PRESETS = {
    "ponderosa_pine": {
        "outer_rgb":   (0.54, 0.39, 0.27),   # sunlit cinnamon-ochre jigsaw outer cork plates
        "inner_rgb":   (0.64, 0.36, 0.19),   # warm cinnamon-rust freshly shed inner rhytidome scales
        "fissure_rgb": (0.15, 0.092, 0.060), # deep umber fibrous fissure bark (never flat black void!)
        "aniso_ratio": 3.8,                  # tall interlocking jigsaw plates
        "plate_scale": 12.0,
        "fissure_mm":  16.5,                 # physical depth without stretched vertical wall spikes
    },
    "scots_pine": {
        "outer_rgb":   (0.28, 0.22, 0.18),
        "inner_rgb":   (0.62, 0.33, 0.16),
        "fissure_rgb": (0.11, 0.07, 0.05),
        "aniso_ratio": 4.2,
        "plate_scale": 13.0,
        "fissure_mm":  19.0,
    },
    "coast_oak": {
        "outer_rgb":   (0.29, 0.28, 0.25),
        "inner_rgb":   (0.22, 0.19, 0.16),
        "fissure_rgb": (0.08, 0.075, 0.065),
        "aniso_ratio": 2.6,
        "plate_scale": 16.0,
        "fissure_mm":  22.0,
    },
    "incense_cedar": {
        "outer_rgb":   (0.41, 0.23, 0.13),   # fibrous warm cinnamon-reddish Calocedrus decurrens ridges
        "inner_rgb":   (0.52, 0.27, 0.14),   # freshly exposed reddish-cinnamon inner bast fibers
        "fissure_rgb": (0.12, 0.065, 0.042), # deep fibrous vertical clefts
        "aniso_ratio": 7.5,                  # long vertical shredded-ribbon strips
        "plate_scale": 14.0,
        "fissure_mm":  21.0,
    },
    "white_alder": {
        "outer_rgb":   (0.36, 0.34, 0.31),   # smooth silver-ash riparian alder bark with lichen/lenticels
        "inner_rgb":   (0.27, 0.24, 0.20),   # weathered taupe sub-periderm
        "fissure_rgb": (0.13, 0.115, 0.098), # shallow blocky lower-trunk cracks
        "aniso_ratio": 1.6,                  # smooth mottled plates with horizontal lenticel banding
        "plate_scale": 19.0,
        "fissure_mm":  6.5,
    },
    "black_oak": {
        "outer_rgb":   (0.23, 0.22, 0.20),   # dark charcoal-grey Quercus kelloggii checkered bark
        "inner_rgb":   (0.20, 0.16, 0.13),   # deep russet-umber sub-bark inside blocky checks
        "fissure_rgb": (0.075, 0.068, 0.060),# dark shadowed deep cross-checked fissures
        "aniso_ratio": 1.85,                 # chunky blocky checkered plates
        "plate_scale": 17.5,
        "fissure_mm":  20.0,
    },
    "california_fan_palm": {
        "outer_rgb":   (0.45, 0.41, 0.35),   # sun-bleached silver-tan Washingtonia filifera cortex
        "inner_rgb":   (0.34, 0.27, 0.20),   # fibrous warm-brown petiole scar under-layer
        "fissure_rgb": (0.14, 0.11, 0.085),  # recessed annular horizontal leaf-scar rings & vertical checks
        "aniso_ratio": 0.42,                 # strongly horizontal annular petiole rings (wider than tall!)
        "plate_scale": 11.0,
        "fissure_mm":  13.5,
    },
    "coast_redwood": {
        "outer_rgb":   (0.36, 0.18, 0.10),   # deep thick fibrous Sequoia sempervirens cinnamon-red ridges
        "inner_rgb":   (0.48, 0.22, 0.11),   # bright terracotta-cinnamon freshly split fibrous inner bark
        "fissure_rgb": (0.095, 0.048, 0.032),# very deep vertical protective fire-resistant furrows
        "aniso_ratio": 8.2,                  # long sweeping vertical shredded fibrous ridges
        "plate_scale": 11.0,
        "fissure_mm":  26.0,
    },
    "quaking_aspen": {
        "outer_rgb":   (0.76, 0.74, 0.68),   # chalky cream-white Populus tremuloides photosynthetic periderm!
        "inner_rgb":   (0.58, 0.57, 0.50),   # greenish-tan waxy sub-periderm
        "fissure_rgb": (0.10, 0.095, 0.088), # iconic black horizontal branch-scar eyes & basal checks
        "aniso_ratio": 1.4,
        "plate_scale": 18.0,
        "fissure_mm":  7.5,
    },
    "savanna_acacia": {
        "outer_rgb":   (0.31, 0.27, 0.22),   # sun-baked grey-brown furrowed Vachellia tortilis bark
        "inner_rgb":   (0.38, 0.28, 0.19),   # warm ochre sub-bark
        "fissure_rgb": (0.09, 0.075, 0.060), # deep longitudinal dry-season fissures
        "aniso_ratio": 4.4,
        "plate_scale": 15.0,
        "fissure_mm":  18.5,
    },
    "red_mangrove": {
        "outer_rgb":   (0.32, 0.26, 0.21),   # salt-weathered reddish-grey Rhizophora mangle intertidal cortex
        "inner_rgb":   (0.42, 0.20, 0.14),   # tannin-rich red inner cortex
        "fissure_rgb": (0.11, 0.085, 0.065), # tidal salt checks & pneumatophore lenticels
        "aniso_ratio": 2.4,
        "plate_scale": 16.5,
        "fissure_mm":  11.0,
    },
    "weeping_willow": {
        "outer_rgb":   (0.28, 0.26, 0.22),   # deeply interlacing braided diamond-ridge Salix bark
        "inner_rgb":   (0.24, 0.21, 0.16),
        "fissure_rgb": (0.085, 0.078, 0.065),
        "aniso_ratio": 3.4,
        "plate_scale": 14.5,
        "fissure_mm":  19.5,
    },
    "japanese_red_maple": {
        "outer_rgb":   (0.34, 0.33, 0.31),   # smooth sculptural grey-taupe Acer palmatum bark
        "inner_rgb":   (0.28, 0.26, 0.23),
        "fissure_rgb": (0.12, 0.11, 0.10),
        "aniso_ratio": 1.8,
        "plate_scale": 20.0,
        "fissure_mm":  6.0,
    },
}


def _sample(g, x, y):
    # Pixel centers, exact periods even for non-divisors of the texture size.
    h,w = g.shape
    padded = F.pad(g[None,None],(2,2,2,2),mode='circular')
    uv = torch.stack(((x.remainder(1)*w+2)/(w+4), (y.remainder(1)*h+2)/(h+4)), -1)
    return F.grid_sample(padded,2*uv[None]-1,mode='bicubic',align_corners=False)[0,0]


def _plates(x: torch.Tensor, y: torch.Tensor, nx: int, ny: int, gen: torch.Generator):
    """Strictly periodic anisotropic competing fracture fronts on a torus -> `(edge_gap, plate_trait, cell_radius)`."""
    seeds = torch.rand((3, nx * ny), device=x.device, generator=gen)
    xu, yv = x.remainder(1.0) * nx, y.remainder(1.0) * ny
    ix, iy = xu.floor().int(), yv.floor().int()
    fx, fy = xu - ix, yv - iy
    first = torch.full_like(fx, 100.0)
    second = torch.full_like(fx, 100.0)
    label = torch.zeros_like(ix)
    for j in range(-2, 3):
        for i in range(-2, 3):
            idx = (iy + j).remainder(ny) * nx + (ix + i).remainder(nx)
            dx = fx - i - 0.11 - 0.78 * seeds[0, idx]
            dy = fy - j - 0.11 - 0.78 * seeds[1, idx]
            dist = dx * dx + dy * dy
            better = dist < first
            label = torch.where(better, idx, label)
            second = torch.minimum(second, torch.maximum(first, dist))
            first = torch.minimum(first, dist)
    return (second.sqrt() - first.sqrt()) * 0.5, seeds[2, label], first.sqrt()


def _periodic_blur(x: torch.Tensor, sigma_y: float, sigma_x: float) -> torch.Tensor:
    t = x.unsqueeze(0).unsqueeze(0)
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


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def generate_bark_pbr(recipe: BarkRecipe, out_dir: Path, *, shift_px=(0,0)) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(recipe.seed)
    spec = BARK_PRESETS[recipe.species]
    R = recipe.res
    sim_r = 512  # nonlocal damage updated at 512x512 then physically upsampled with multi-scale micro-cork detail

    def axes(n):
        a = (torch.arange(n,device=device)+.5)/n
        return torch.meshgrid(a,a,indexing="ij")

    def heterogeneity(x,y,fx,fy):
        return _sample(torch.randn((fy,fx),device=device,generator=gen),x,y)

    sy,sx = axes(sim_r)
    toughness = 1+.18*heterogeneity(sx,sy,18,7)+.12*heterogeneity(sx,sy,78,25)

    # 1b. Dedicated Biological Morphogenesis for Non-Rhytidome Species (`white_alder`, `california_fan_palm`)
    #     - White Alder (Alnus rhombifolia): smooth taut pale silver-grey periderm with horizontal raised corky
    #       lenticel bands, pale crustose lichen thalli, and shallow lower-trunk checks (NOT pine jigsaw plates!)
    #     - California Fan Palm (Washingtonia filifera): monocot horizontal annular leaf-base abscission rings
    #       interlaced with coarse vertical vascular fiber bundles and vertical desiccation checks!
    if recipe.species in ("white_alder", "quaking_aspen"):
        y, x = axes(R)
        x, y = x.roll(shift_px[0], 1), y.roll(shift_px[1], 0)
        width, height = recipe.trunk_circumference_mm, recipe.trunk_height_mm
        def str_a(fx, fy):
            return heterogeneity(x, y, fx, fy)

        is_aspen = (recipe.species == "quaking_aspen")
        # Taut papery horizontal periderm (subtle micro-strata & fine silky fibers — ZERO blurry grey cloud blotches!)
        macro_w = str_a(5, 4)
        horiz_band = 0.50 * str_a(3, 28) + 0.35 * str_a(9, 76) + 0.15 * str_a(22, 175)
        papery_grain = 0.38 * str_a(42, 260) + 0.34 * str_a(115, 520) + 0.28 * str_a(360, 880)
        # Subtle irregular papery peel curls (thin horizontal exfoliating rims on birch/aspen/alder)
        peel_f = str_a(11, 54) + 0.45 * str_a(28, 130)
        peel_lip = torch.exp(-((peel_f - 1.25) / 0.26) ** 2) * _smoothstep(0.0, 1.1, str_a(14, 18))
        # Fine vertical basal stretch checks & rough corky scar ridges
        wrinkle_n = str_a(18, 62) + 0.50 * str_a(48, 150) + 0.25 * str_a(110, 290)
        check_zone = _smoothstep(0.55, 1.45, macro_w + 0.55 * str_a(9, 14))
        shallow_chk = _smoothstep(1.18, 2.08, -wrinkle_n) * check_zone * (0.72 if is_aspen else 0.92)

        # Organically clustered horizontal corky lenticel bands (variable sizes, slightly arched — NOT uniform confetti!)
        lent_h = torch.zeros((R, R), device=device, dtype=torch.float32)
        lent_pore = torch.zeros((R, R), device=device, dtype=torch.float32)
        n_lent = 580 if is_aspen else 760
        px_mm_x = R / width
        px_mm_y = R / height
        # Cluster lenticels loosely along ~26 organic horizontal growth bands
        band_y = torch.rand((26,), generator=gen, device=device)
        b_pick = torch.randint(0, 26, (n_lent,), generator=gen, device=device)
        ly_raw = (band_y[b_pick] + (torch.rand((n_lent,), generator=gen, device=device) - 0.5) * 0.042).remainder(1.0)
        ly_base = (ly_raw * float(R) + float(shift_px[1])).remainder(float(R))
        lx_base = (torch.rand((n_lent,), generator=gen, device=device) * float(R) + float(shift_px[0])).remainder(float(R))
        lw_px = ((4.5 + 26.0 * (torch.rand((n_lent,), generator=gen, device=device) ** 1.65)) * 0.5 * px_mm_x).clamp_min(1.6)
        lh_px = ((0.9 + 2.2 * torch.rand((n_lent,), generator=gen, device=device)) * 0.5 * px_mm_y).clamp_min(0.7)
        l_amp = 0.55 + 0.95 * torch.rand((n_lent,), generator=gen, device=device)

        rx_m = min(max(4, int(math.ceil(float(lw_px.max().item()) * 1.25))), R // 10)
        ry_m = min(max(2, int(math.ceil(float(lh_px.max().item()) * 2.2))), R // 24)
        ox_l = torch.arange(-rx_m, rx_m + 1, device=device, dtype=torch.float32)
        oy_l = torch.arange(-ry_m, ry_m + 1, device=device, dtype=torch.float32)
        oy_g, ox_g = torch.meshgrid(oy_l, ox_l, indexing="ij")
        f_lh = lent_h.view(-1)
        f_lp = lent_pore.view(-1)
        for b0 in range(0, n_lent, 256):
            b1 = min(n_lent, b0 + 256)
            px = (lx_base[b0:b1, None, None].long() + ox_g[None].long()).remainder(R)
            py = (ly_base[b0:b1, None, None].long() + oy_g[None].long()).remainder(R)
            u = ox_g[None] / lw_px[b0:b1, None, None]
            eye_h = lh_px[b0:b1, None, None] * (1.0 - u * u).clamp_min(0.04).pow(0.70)
            v = oy_g[None] / eye_h
            r2 = u * u + v * v
            lip = torch.exp(-((r2.sqrt() - 0.86) / 0.26) ** 2) * (r2 < 1.30).float() * l_amp[b0:b1, None, None]
            slit = torch.exp(-(v / 0.34) ** 2) * (1.0 - u * u).clamp_min(0.0) * l_amp[b0:b1, None, None]
            fidx = (py * R + px).reshape(-1)
            f_lh.scatter_reduce_(0, fidx, lip.reshape(-1), reduce="amax", include_self=True)
            f_lp.scatter_reduce_(0, fidx, slit.reshape(-1), reduce="amax", include_self=True)

        # Iconic dark gnarled diamond/crescent branch-scar "eyes" on Quaking Aspen (& subtle healed knots on White Alder)
        eye_scar = torch.zeros((R, R), device=device, dtype=torch.float32)
        eye_ridge = torch.zeros((R, R), device=device, dtype=torch.float32)
        n_eyes = 16 if is_aspen else 6
        ex_b = (torch.rand((n_eyes,), generator=gen, device=device) * float(R) + float(shift_px[0])).remainder(float(R))
        ey_b = (torch.rand((n_eyes,), generator=gen, device=device) * float(R) + float(shift_px[1])).remainder(float(R))
        ew_px = ((18.0 + 38.0 * torch.rand((n_eyes,), generator=gen, device=device)) * 0.5 * px_mm_x).clamp_min(4.0)
        eh_px = ((9.0 + 18.0 * torch.rand((n_eyes,), generator=gen, device=device)) * 0.5 * px_mm_y).clamp_min(2.5)
        erx = min(max(6, int(math.ceil(float(ew_px.max().item()) * 1.45))), R // 6)
        ery = min(max(4, int(math.ceil(float(eh_px.max().item()) * 1.65))), R // 8)
        eox = torch.arange(-erx, erx + 1, device=device, dtype=torch.float32)
        eoy = torch.arange(-ery, ery + 1, device=device, dtype=torch.float32)
        eoy_g, eox_g = torch.meshgrid(eoy, eox, indexing="ij")
        f_es = eye_scar.view(-1)
        f_er = eye_ridge.view(-1)
        px_e = (ex_b[:, None, None].long() + eox_g[None].long()).remainder(R)
        py_e = (ey_b[:, None, None].long() + eoy_g[None].long()).remainder(R)
        eu = eox_g[None] / ew_px[:, None, None]
        # Arched upturned-eyebrow callus curve typical of Populus branch scars!
        ev_arch = (eoy_g[None] - 0.32 * eh_px[:, None, None] * (eu * eu)) / eh_px[:, None, None]
        er2 = eu * eu + ev_arch * ev_arch
        scar_core = torch.exp(-(er2 / 0.36)) * (er2 < 1.35).float()
        brow_ridge = torch.exp(-((er2.sqrt() - 0.78) / 0.24) ** 2) * (er2 < 1.55).float()
        fidx_e = (py_e * R + px_e).reshape(-1)
        f_es.scatter_reduce_(0, fidx_e, scar_core.reshape(-1), reduce="amax", include_self=True)
        f_er.scatter_reduce_(0, fidx_e, brow_ridge.reshape(-1), reduce="amax", include_self=True)
        # Rough jagged fissure texture carved inside the dark callus knots
        eye_rough = _smoothstep(-0.3, 0.9, str_a(96, 120))
        eye_scar = (eye_scar * (0.65 + 0.55 * eye_rough)).clamp(0.0, 1.0)
        eye_ridge = (eye_ridge * (0.60 + 0.45 * eye_rough)).clamp(0.0, 1.0)

        # Crisp Lobed Crustose Lichen Thalli with Dark Fungal Prothallus Margins
        lich_field = 0.48 * str_a(20, 20) + 0.32 * str_a(62, 62) + 0.20 * str_a(180, 180)
        lich_thr = (0.95 if is_aspen else 0.70) - 0.42 * recipe.lichen
        lichen_mask = torch.sigmoid((lich_field - lich_thr) * 16.0) * (1.0 - shallow_chk) * (1.0 - eye_scar)
        lichen_rim = torch.exp(-((lich_field - lich_thr) / 0.07) ** 2) * (1.0 - shallow_chk) * (0.35 + 0.55 * recipe.lichen)
        lich_micro = str_a(340, 340)

        h_mm = (
            0.35 * macro_w
            + 0.32 * horiz_band
            + 0.55 * papery_grain
            + 0.85 * peel_lip
            + 1.65 * lent_h
            - 1.35 * lent_pore
            + 2.40 * eye_ridge
            - 3.40 * eye_scar
            - 4.2 * shallow_chk
            + 0.48 * lichen_mask * (0.75 + 0.35 * lich_micro)
        )
        h_mm = _periodic_blur(h_mm, 0.16, 0.16)

        # Authentic chalky cream-white quaking aspen OR subtle taut silver-olive white alder (ZERO muddy blotches!)
        c_periderm = (torch.tensor([0.84, 0.82, 0.76], device=device) if is_aspen else torch.tensor([0.52, 0.50, 0.46], device=device)) ** 2.2
        c_band_tint = (torch.tensor([0.74, 0.74, 0.65], device=device) if is_aspen else torch.tensor([0.41, 0.40, 0.36], device=device)) ** 2.2
        c_peel_pale = (torch.tensor([0.90, 0.88, 0.82], device=device) if is_aspen else torch.tensor([0.62, 0.59, 0.53], device=device)) ** 2.2
        c_lent_lip = (torch.tensor([0.34, 0.32, 0.27], device=device) if is_aspen else torch.tensor([0.48, 0.42, 0.34], device=device)) ** 2.2
        c_lent_slit = (torch.tensor([0.09, 0.082, 0.074], device=device) if is_aspen else torch.tensor([0.14, 0.105, 0.075], device=device)) ** 2.2
        c_scar_blk = torch.tensor([0.075, 0.070, 0.064], device=device) ** 2.2
        c_lich_sage = torch.tensor([0.44, 0.49, 0.35], device=device) ** 2.2
        c_lich_pale = torch.tensor([0.62, 0.63, 0.56], device=device) ** 2.2
        c_prothallus = torch.tensor([0.18, 0.19, 0.16], device=device) ** 2.2

        albedo_lin = torch.lerp(c_band_tint, c_periderm, _smoothstep(-1.3, 1.3, 0.45 * macro_w + 0.55 * horiz_band)[..., None])
        albedo_lin = albedo_lin * torch.exp((0.14 * papery_grain).clamp(-0.36, 0.36)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_peel_pale, (peel_lip * 0.45).clamp(0.0, 0.58)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_lent_lip, (lent_h * 0.65).clamp(0.0, 0.82)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_lent_slit, (lent_pore * 0.90).clamp(0.0, 0.95)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_scar_blk, (eye_scar * 0.92 + eye_ridge * 0.48 + shallow_chk * 0.85).clamp(0.0, 0.94)[..., None])
        lich_col = torch.lerp(c_lich_sage, c_lich_pale, _smoothstep(-0.8, 1.2, str_a(28, 28) + 0.4 * lich_micro)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_prothallus, (lichen_rim * 0.48).clamp(0.0, 0.58)[..., None])
        albedo_lin = torch.lerp(albedo_lin, lich_col, (lichen_mask * 0.62).clamp(0.0, 0.72)[..., None])

        h_blur_s = _periodic_blur(h_mm, 2.2, 2.2)
        h_blur_l = _periodic_blur(h_mm, 12.0, 12.0)
        ao = torch.clamp(
            torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.24, min=0.0))
            * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.10, min=0.0))
            * (1.0 - 0.36 * shallow_chk) * (1.0 - 0.42 * eye_scar),
            0.14, 1.0,
        )
        roughness = (0.66 + 0.16 * shallow_chk + 0.18 * eye_scar + 0.14 * lent_pore + 0.18 * lichen_mask - 0.06 * peel_lip + 0.05 * papery_grain).clamp(0.46, 0.96)
        deep_fissure = torch.maximum(shallow_chk, eye_scar)
        exposed_inner = lent_pore.clamp(0.0, 1.0)
    elif recipe.species == "california_fan_palm":
        y, x = axes(R)
        x, y = x.roll(shift_px[0], 1), y.roll(shift_px[1], 0)
        width, height = recipe.trunk_circumference_mm, recipe.trunk_height_mm
        def str_p(fx, fy):
            return heterogeneity(x, y, fx, fy)

        # True Monocot Washingtonia filifera Anatomy: irregular variable-height diamond petiole boots & coarse shaggy fibers
        # (replaces regular 22-stripe sine barcode with interlocking broken abscission plates & vascular cords!)
        wx_p = 0.030 * str_p(6, 9) + 0.014 * str_p(18, 22) + 0.005 * str_p(52, 48)
        wy_p = 0.022 * str_p(5, 11) + 0.010 * str_p(14, 28) + 0.004 * str_p(42, 68)
        Xp, Yp = x + wx_p, y + wy_p
        # Horizontally elongated overlapping diamond leaf-base petiole boots (NOT parallel ruler stripes!)
        gap_boot, boot_age, boot_rad = _plates(Xp, Yp, nx=7, ny=18, gen=gen)
        # Fine vertical monocot vascular bundle cords running continuously across broken leaf bases
        fib_coarse = str_p(115, 11)
        fib_med    = str_p(340, 34)
        fib_fine   = str_p(780, 86)
        fib_micro  = str_p(1320, 160)
        fibers = 0.36 * fib_coarse + 0.30 * fib_med + 0.20 * fib_fine + 0.14 * fib_micro
        epidermis_grit = 0.55 * str_p(280, 240) + 0.45 * str_p(880, 760)
        shaggy_bridge = _smoothstep(-0.20, 1.15, fib_coarse * 0.65 + 0.45 * fib_med + 0.35 * str_p(20, 14))

        # Crisp narrow irregular horizontal abscission seams around weathered petiole boots (zero fat camo blotches!)
        boot_cleft = (1.0 - _smoothstep(0.009, 0.058, gap_boot + 0.010 * fib_med)) * (1.0 - 0.38 * shaggy_bridge)
        # Subtle worn annular growth swell + ragged petiole lip
        annular_sw = 0.45 * str_p(3, 19) + 0.35 * str_p(8, 37)
        boot_shelf = _smoothstep(0.015, 0.14, gap_boot) * (0.65 + 0.45 * boot_age)
        # Narrow crisp vertical desiccation shrinkage fissures cutting across weathered trunk cortex
        gap_v, _, _ = _plates(x + 0.014 * str_p(14, 6), y + 0.008 * str_p(8, 12), nx=26, ny=4, gen=gen)
        v_check = (1.0 - _smoothstep(0.006, 0.036, gap_v + 0.008 * fib_coarse)) * _smoothstep(-0.20, 0.95, str_p(9, 7))
        cortex_chips = 0.60 * str_p(140, 85) + 0.40 * epidermis_grit

        h_mm = (
            4.2 * boot_shelf
            + 1.6 * annular_sw
            - 6.2 * boot_cleft * (0.65 + 0.50 * boot_age)
            + 3.45 * fibers * (0.50 + 0.50 * boot_shelf)
            + 1.25 * cortex_chips
            - 5.2 * v_check
            - 0.45 * boot_rad
        )
        h_mm = _periodic_blur(h_mm, 0.22, 0.22)

        c_silver_tan = torch.tensor([0.50, 0.45, 0.38], device=device) ** 2.2
        c_warm_fib   = torch.tensor([0.32, 0.24, 0.17], device=device) ** 2.2
        c_cleft_dark = torch.tensor([0.092, 0.070, 0.052], device=device) ** 2.2

        bleach = _smoothstep(-1.1, 1.2, 0.48 * boot_shelf + 0.35 * boot_age + 0.38 * fib_med + 0.32 * cortex_chips + 0.25 * str_p(8, 8))
        albedo_lin = torch.lerp(c_warm_fib, c_silver_tan, bleach[..., None])
        albedo_lin = albedo_lin * torch.exp((0.34 * fibers + 0.20 * epidermis_grit).clamp(-0.70, 0.60)[..., None])
        crevice_mix = (boot_cleft * 0.80 + v_check * 0.88).clamp(0.0, 0.92)
        albedo_lin = torch.lerp(albedo_lin, c_cleft_dark, crevice_mix[..., None])

        h_blur_s = _periodic_blur(h_mm, 2.4, 2.4)
        h_blur_l = _periodic_blur(h_mm, 13.0, 13.0)
        ao = torch.clamp(
            torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.19, min=0.0))
            * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.085, min=0.0))
            * (1.0 - 0.52 * crevice_mix),
            0.10, 1.0,
        )
        roughness = (0.83 + 0.09 * crevice_mix + 0.06 * fib_fine - 0.04 * boot_shelf).clamp(0.66, 0.98)
        deep_fissure = crevice_mix
        exposed_inner = (1.0 - bleach).clamp(0.0, 1.0)
    else:
        # 2. Iterative Radial-Expansion Brittle Fracture with Anisotropic Elastic Stress Shadowing
        #    + 4-Scale Warped Competing Rhytidome Plate Mechanics (crisp interlocking bark plates, fissures & curled scales!)
        # Solved in material coordinates first, then sampled at shifted `(x, y)` for exact shift-equivariance!
        aniso = float(spec["aniso_ratio"])
        is_fibrous_ribbon = aniso >= 6.5  # Coast Redwood & Incense Cedar long stringy shredded bast cords
        is_smooth_furrow = float(spec["fissure_mm"]) <= 12.0  # Japanese Red Maple & Red Mangrove fine sculptural bark

        damage = torch.zeros((sim_r, sim_r), device=device, dtype=torch.float32)
        fissure_age = torch.zeros((sim_r, sim_r), device=device, dtype=torch.float32)
        sh_sy = 5.2 if is_fibrous_ribbon else 3.5
        sh_sx = 10.5 if is_fibrous_ribbon else 13.5
        for step in range(recipe.expansion_steps):
            frac = (step + 1) / float(recipe.expansion_steps)
            shadow = _periodic_blur(damage, sigma_y=sh_sy, sigma_x=sh_sx)
            tip_boost = _periodic_blur(damage, sigma_y=9.5, sigma_x=1.4) - _periodic_blur(damage, sigma_y=2.0, sigma_x=1.4)
            hoop_stress = (0.72 + 1.05 * frac) * torch.clamp(1.0 - 0.92 * shadow, 0.05, 1.0) + 0.55 * torch.clamp(tip_boost, 0.0, 1.0)
            excess = torch.clamp(hoop_stress - toughness, min=0.0)
            new_crack = torch.clamp(excess * 2.8, 0.0, 1.0)
            damage = torch.clamp(damage + new_crack * (1.0 - damage * 0.75), 0.0, 1.0)
            fissure_age = fissure_age + (damage > 0.25).float() / float(recipe.expansion_steps)

        y, x = axes(R)
        x, y = x.roll(shift_px[0], 1), y.roll(shift_px[1], 0)
        width, height = recipe.trunk_circumference_mm, recipe.trunk_height_mm
        def strands(fx, fy):
            return heterogeneity(x, y, fx, fy)

        age = _sample(fissure_age, x, y).clamp(0.0, 1.0)
        weather = strands(17, 9)
        fib = strands(835, 127)
        splinter = strands(1337, 469)
        cork_fine = strands(887, 1220)
        chips = strands(136, 243)
        dust = strands(1603, 1151)

        # Multi-scale organic warp & fiber shear (eliminates geometric Voronoi straight edges!)
        warp_amp = 0.75 if is_fibrous_ribbon else 1.0
        warp = warp_amp * (7.2 * strands(19, 9) + 3.6 * strands(49, 24) + 1.6 * strands(96, 68) + 0.72 * chips + 0.32 * cork_fine)
        shear = 12.0 * strands(16, 10) + 5.2 * strands(48, 34) + 2.0 * strands(110, 95) + 0.90 * chips + 0.43 * splinter
        X, Y = x + warp / width, y + shear / height

        # Scale 1: Primary interlocking rhytidome bark plates & anastomosing deep furrows!
        nx = max(6, round(float(spec["plate_scale"]) * 1.35))
        ny = max(3, round(nx / (3.4 if is_smooth_furrow else aniso)))
        gap, patina, radius = _plates(X, Y, nx, ny, gen)
        dist = gap * width / float(nx)
        ap_scale = 0.46 if is_smooth_furrow else (1.12 if is_fibrous_ribbon else 1.0)
        aperture = ((1.25 + 5.95 * age + 0.67 * weather) * ap_scale).clamp(0.65, 9.5)
        deep_fissure = (1.0 - dist / aperture).clamp(0.0, 1.0) * (0.58 if is_smooth_furrow else 1.0)
        shoulder = torch.exp(-dist / (aperture * 1.78))
        plate_mask = (1.0 - deep_fissure).clamp(0.0, 1.0)

        # Scale 2: Secondary branching cross-checks & longitudinal braided sub-fissures
        nx2 = max(18, round(nx * 2.15))
        ny2 = max(5, round(nx2 / max(1.3, (3.2 if is_smooth_furrow else aniso) * 0.85)))
        gap2, oxidation, _ = _plates(X + 0.34 * warp / width, Y, nx2, ny2, gen)
        arrest = _smoothstep(-0.80, 0.84, weather * 0.58 + strands(38, 21) * 0.46 + age)
        split = (1.0 - gap2 * width / float(nx2) / 1.95).clamp(0.0, 1.0) * arrest * (0.28 if is_smooth_furrow else 1.0)

        # Scale 3 & 4: Flaking jigsaw cork scales, curled dry scale lips & micro-chips
        flakes = recipe.flaking * (0.42 if is_smooth_furrow else (0.72 if is_fibrous_ribbon else 1.0))
        gap3, scale, tip = _plates(
            x + (0.28 * warp + 0.25 * chips) / width,
            y + (0.44 * shear + 0.48 * chips + 0.24 * dust) / height,
            38, 91 if not is_fibrous_ribbon else 36, gen,
        )
        gap4, chip, _ = _plates(
            x + (0.19 * warp + 0.35 * splinter) / width,
            y + (0.23 * shear + 0.38 * dust) / height,
            102, 177 if not is_fibrous_ribbon else 74, gen,
        )
        strata = (y * (54.0 if is_fibrous_ribbon else 128.0) + 0.53 * scale + 0.09 * shear + 0.052 * chips + 0.025 * dust).remainder(1.0)
        detach = _smoothstep(0.22, 0.84, scale + 0.21 * weather) * plate_mask * flakes
        terrace = (strata - 0.5) * detach
        peel = torch.exp(-((strata - 0.925) / 0.069) ** 2) * detach
        curl = torch.exp(-gap3 * 12.0) * _smoothstep(0.18, 0.73, scale) * tip * (0.45 if is_smooth_furrow else 1.0)
        lip = torch.exp(-gap4 * 14.0) * chip * (0.45 if is_smooth_furrow else 1.0)

        # Shredded long vertical fibrous bast strands for Coast Redwood & Incense Cedar!
        if is_fibrous_ribbon:
            rib_cords = 0.48 * strands(150, 11) + 0.32 * strands(360, 26) + 0.20 * fib
            fib_shred = (rib_cords.abs() - 0.45).clamp(-0.6, 1.4)
        else:
            rib_cords = 0.30 * strands(120, 24) + 0.70 * fib
            fib_shred = torch.zeros_like(fib)

        loss = 0.32 * patina + 0.24 * oxidation + 0.31 * scale + 0.13 * chip + 0.06 * weather + 0.12 * shoulder
        layer1 = _smoothstep(0.26, 0.30, 1.0 - loss + 0.26 * (0.55 - flakes))
        layer2 = _smoothstep(0.49, 0.54, 1.0 - loss + 0.31 * (0.55 - flakes))
        exposed_inner = (1.0 - 0.52 * layer1 - 0.48 * layer2 + 0.20 * shoulder).clamp(0.0, 1.0)
        pits = (-dust - 0.42 * splinter - 1.27).clamp(0.0, 1.0)
        fiss_fibers = 0.45 * fib + 0.30 * splinter + 0.25 * cork_fine

        relief = 1.45 * patina + 1.05 * oxidation + flakes * (2.35 * scale + 1.45 * chip + 1.35 * curl + 0.68 * lip)
        relief += 1.45 * terrace + 0.72 * peel + 0.88 * layer1 + 0.68 * layer2 + 0.38 * weather - 0.35 * radius
        if is_fibrous_ribbon:
            relief += 2.25 * fib_shred + 0.95 * rib_cords
        fiss_prof = _smoothstep(0.05, 0.92, deep_fissure)
        h_mm = (
            relief * plate_mask
            - float(spec["fissure_mm"]) * (0.48 * fiss_prof + 0.16 * shoulder) * (0.68 + 0.55 * age)
            + (0.85 if is_fibrous_ribbon else 0.45) * fiss_fibers * fiss_prof
            - (2.6 if not is_smooth_furrow else 1.2) * split
            + 0.18 * chips + 0.14 * cork_fine + 0.18 * fib + 0.12 * splinter - 0.24 * pits
        )
        h_mm = _periodic_blur(h_mm, 0.24, 0.24)

        def pigment(key):
            return torch.tensor(spec[key], device=device) ** 2.2

        plate_col = torch.lerp(pigment("outer_rgb"), pigment("inner_rgb"), exposed_inner[..., None])
        dry_edge = torch.tensor([0.62, 0.56, 0.49], device=device) ** 2.2
        plate_col = torch.lerp(plate_col, dry_edge, (curl * 0.42 + lip * 0.28).clamp(0.0, 0.55)[..., None])
        value = (
            0.24 * (oxidation - 0.5) + 0.30 * (scale - 0.5) + 0.20 * (chip - 0.5) + 0.14 * weather
            + 0.16 * chips + 0.16 * cork_fine + 0.24 * fib + 0.18 * splinter + 0.14 * dust - 0.48 * pits
            + 0.38 * curl + 0.30 * lip + 0.32 * terrace + 0.36 * peel + (0.28 * fib_shred if is_fibrous_ribbon else 0.0)
        )
        plate_col = plate_col * torch.exp(value.clamp(-1.2, 0.9)[..., None])
        fiss_col = pigment("fissure_rgb") * torch.exp((0.30 * fiss_fibers).clamp(-0.6, 0.6)[..., None])
        fiss_mix = (fiss_prof * (0.52 if is_smooth_furrow else 0.95) + 0.14 * shoulder + (0.22 if is_smooth_furrow else 0.48) * split).clamp(0.0, 1.0)
        albedo_lin = torch.lerp(plate_col, fiss_col, fiss_mix[..., None])

        h_blur_s = _periodic_blur(h_mm, 3.0, 3.0)
        h_blur_l = _periodic_blur(h_mm, 16.0, 16.0)
        ao = torch.clamp(
            torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.15, min=0.0))
            * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.08, min=0.0))
            * (1.0 - 0.55 * deep_fissure),
            0.10, 1.0,
        )

        if recipe.lichen > 0.01:
            lich_n = 0.46 * strands(28, 16) + 0.30 * chips + 0.24 * dust
            ledge_up = (torch.roll(h_mm, -1, dims=0) - h_mm).clamp_min(0.0)
            ledge_b = _smoothstep(0.05, 0.45, ledge_up)
            lich_thr = 0.86 - 0.52 * recipe.lichen
            lichen_mask = torch.sigmoid((lich_n + 0.22 * ledge_b - lich_thr) * 10.5) * plate_mask * layer1
            lichen_col = torch.tensor([0.42, 0.48, 0.26], device=device).view(1, 1, 3) ** 2.2
            albedo_lin = albedo_lin * (1.0 - 0.44 * lichen_mask.unsqueeze(-1)) + lichen_col * (0.44 * lichen_mask.unsqueeze(-1))
        else:
            lichen_mask = torch.zeros_like(h_mm)

        roughness = torch.clamp(
            0.80 + 0.09 * deep_fissure + 0.06 * lichen_mask - 0.05 * layer2 + 0.05 * cork_fine,
            0.58, 0.98,
        )

    # Seamless periodic normals (OpenGL +Y up)
    px_per_mm_x = R / recipe.trunk_circumference_mm
    px_per_mm_y = R / recipe.trunk_height_mm
    dx = 0.5 * (torch.roll(h_mm, -1, dims=1) - torch.roll(h_mm, 1, dims=1)) * px_per_mm_x
    dy = 0.5 * (torch.roll(h_mm, -1, dims=0) - torch.roll(h_mm, 1, dims=0)) * px_per_mm_y
    inv_l = torch.rsqrt(dx * dx + dy * dy + 1.0)
    normal_gl = 0.5 + 0.5 * torch.stack([-dx * inv_l, dy * inv_l, inv_l], dim=-1)

    h_min = float(h_mm.min().item())
    h_max = float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-5)

    save_maps(out_dir,albedo_lin,normal_gl,roughness,h_norm,ao)
    if recipe.export_macro_disp:
        import numpy as np
        from PIL import Image
        h_macro = _periodic_blur(h_norm, max(2.0, R / 256.0), max(2.0, R / 256.0))
        h_mmin = float(h_macro.min().item())
        h_mmax = float(h_macro.max().item())
        h_mnorm = ((h_macro - h_mmin) / max(h_mmax - h_mmin, 1e-5)).clamp(0.0, 1.0)
        Image.fromarray((h_mnorm.detach().cpu().numpy() * 65535.0).round().astype(np.uint16), mode="I;16").save(
            out_dir / "macro_disp16.png"
        )
    if recipe.export_mechanics:
        from simulature.mechanics.fracture_wear import solve_fracture_mechanics, save_mechanics_npz
        mech = solve_fracture_mechanics(h_mm, material_class="bark", moisture=0.12 + 0.35 * recipe.lichen)
        save_mechanics_npz(mech, out_dir / "mechanics.npz")
    elapsed = time.perf_counter() - t0
    meta = {
        "recipe": asdict(recipe),
        "device": str(device),
        "elapsed_sec": round(elapsed, 3),
        "height_mm_range": [round(h_min, 3), round(h_max, 3)],
        "fissure_fraction": round(float(deep_fissure.mean().item()), 4),
        "inner_cork_fraction": round(float(exposed_inner.mean().item()), 4),
        "tileable": True,
        "has_macro_disp16": bool(recipe.export_macro_disp),
        "has_mechanics": bool(recipe.export_mechanics),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def generate_ponderosa_oldgrowth_bark_pbr(
    out_dir: Path,
    *,
    res: int = 2048,
    seed: int = 404,
    trunk_circumference_mm: float = 1100.0,
    trunk_height_mm: float = 3300.0,
    flaking: float = 0.58,
    lichen: float = 0.24,
    macro_flaky: bool = False,
) -> dict:
    """Restored commit 5a414b6 competing-front jigsaw cork-terrace & laminated scale bark physics
    calibrated for a mature 66 cm DBH Sierra Nevada *Pinus ponderosa* (broad 11-16 cm flat plates,
    deep crisp 28 mm V-fissures, horizontal strata delamination, zero flat fabric color noise).
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)
    R = int(res)
    sim_r = 512

    def axes(n: int):
        a = (torch.arange(n, device=device) + 0.5) / n
        return torch.meshgrid(a, a, indexing="ij")

    def heterogeneity(x, y, fx: int, fy: int):
        return _sample(torch.randn((fy, fx), device=device, generator=gen), x, y)

    sy, sx = axes(sim_r)
    toughness = 1.0 + 0.18 * heterogeneity(sx, sy, 18, 7) + 0.12 * heterogeneity(sx, sy, 78, 25)
    damage = torch.zeros((sim_r, sim_r), device=device, dtype=torch.float32)
    fissure_age = torch.zeros((sim_r, sim_r), device=device, dtype=torch.float32)
    expansion_steps = 44
    for step in range(expansion_steps):
        frac = (step + 1) / float(expansion_steps)
        shadow = _periodic_blur(damage, sigma_y=3.5, sigma_x=13.5)
        tip_boost = _periodic_blur(damage, sigma_y=9.0, sigma_x=1.4) - _periodic_blur(damage, sigma_y=2.0, sigma_x=1.4)
        hoop_stress = (0.72 + 1.05 * frac) * torch.clamp(1.0 - 0.92 * shadow, 0.05, 1.0) + 0.55 * torch.clamp(tip_boost, 0.0, 1.0)
        excess = torch.clamp(hoop_stress - toughness, min=0.0)
        new_crack = torch.clamp(excess * 2.8, 0.0, 1.0)
        damage = torch.clamp(damage + new_crack * (1.0 - damage * 0.75), 0.0, 1.0)
        fissure_age = fissure_age + (damage > 0.25).float() / float(expansion_steps)

    y, x = axes(R)
    width, height = float(trunk_circumference_mm), float(trunk_height_mm)
    v_ar = max(1.0, height / max(width, 1.0))

    def strands(fx: int, fy: int):
        return heterogeneity(x, y, max(2, int(round(fx))), max(2, int(round(fy * v_ar))))

    age = _sample(fissure_age, x, y).clamp(0.0, 1.0)
    weather = strands(17, 7)
    fib = strands(780, 95)
    splinter = strands(1240, 220)
    cork_fine = 0.45 * strands(310, 240) + 0.35 * strands(640, 140) + 0.20 * strands(920, 460)
    chips = strands(136, 150)
    dust = strands(1480, 620)

    # Authentic Yosemite *Pinus ponderosa* rhytidome exfoliation physics (`v8_sierra_vertical`):
    #   1) NON-CROSSING CONTINUOUS VERTICAL CANYONS OVER 3.3 m VERTICAL TILE (ZERO diamond/giraffe net in `04`/`05`!):
    #      All 6 primary vertical canyons share one gentle bole-grain meander (`shared_meander`) while each canyon's
    #      independent drift is strictly bounded (`<= ±0.017`, < 1/4 of 0.167 canyon spacing -> NEVER crosses neighbor!),
    #      plus 2 localized partial Y-bifurcation splits that fork gently and terminate without bridging across plates!
    #   2) ROUGH MULTI-LAYERED RAGGED CORK PLATES (3 independent sheets + layered cleavage strata + micro-roughness,
    #      ZERO concentric topo rings, ZERO flat smooth camo patches, ZERO salmon-pink cast!).
    # Irregular natural Sierra Ponderosa plate widths (14-23 cm wide plates -> ZERO ruler-even vertical stripes!)
    # Shared bole-grain meander + strictly bounded independent drift (`<= ±0.015` -> NEVER crosses neighbor, ZERO net!)
    two_pi = 2.0 * math.pi
    shared_meander = (
        0.026 * torch.sin(two_pi * y + 0.55)
        + 0.012 * torch.cos(2.0 * two_pi * y - 0.85)
        + 0.006 * torch.sin(3.0 * two_pi * y + 1.40)
        + (8.0 * heterogeneity(x, y, 3, 5)) / width
    )
    dist_min = torch.full_like(x, 1.0)
    base_xs = (0.06, 0.21, 0.39, 0.53, 0.72, 0.88)
    canyon_xs = []
    for kc, bx in enumerate(base_xs):
        ph1 = float(kc) * 1.93 + 0.4
        ph2 = float(kc) * 3.17 - 1.1
        indep_drift = (
            0.0085 * torch.sin(two_pi * y + ph1)
            + 0.0045 * torch.cos(2.0 * two_pi * y + ph2)
            + 0.0022 * torch.sin(4.0 * two_pi * y - ph1 * 0.6)
            + (4.8 * heterogeneity(x, y, 5, 9)) / width
        ).clamp(-0.022, 0.022)
        xc_k = bx + shared_meander + indep_drift
        canyon_xs.append(xc_k)
        dx_k = ((x - xc_k + 0.5).remainder(1.0) - 0.5).abs()
        dist_min = torch.minimum(dist_min, dx_k)

    # 2 realistic vertical Y-bifurcation splits (~1.1 m long) that fork cleanly off wide plates without bridging!
    for ky, y_ctr, sgn_y in ((2, 0.30, -1.0), (4, 0.74, 1.0)):
        dy_loc = ((y - y_ctr + 0.5).remainder(1.0) - 0.5)
        y_win = torch.exp(-((dy_loc / 0.17) ** 2))
        y_fork_off = sgn_y * 0.058 * torch.clamp((dy_loc + 0.22) / 0.44, 0.0, 1.0) * y_win
        xc_y = canyon_xs[ky] + y_fork_off
        dx_y = ((x - xc_y + 0.5).remainder(1.0) - 0.5).abs()
        dx_y_eff = dx_y + (1.0 - _smoothstep(0.18, 0.65, y_win)) * 0.25
        dist_min = torch.minimum(dist_min, dx_y_eff)

    # Organic ragged overhanging cork-flake canyon walls (steady continuous depth, ZERO "beads on a string" pinches!)
    scallop_w = 4.6 * strands(18, 12) + 2.4 * strands(42, 28) + 1.2 * strands(94, 64)
    dist_v1 = (dist_min * width + scallop_w).clamp(min=0.0)
    ap1 = (19.5 + 7.2 * age + 2.6 * weather).clamp(17.5, 29.5)
    deep_fissure = _smoothstep(0.08, 0.86, (1.0 - dist_v1 / ap1).clamp(0.0, 1.0))
    canyon_core = _smoothstep(0.46, 0.90, deep_fissure)
    fiss_shoulder = _smoothstep(0.02, 0.64, deep_fissure) * (1.0 - canyon_core)
    plate_mask = (1.0 - canyon_core).clamp(0.0, 1.0)

    # Isotropic physical-millimeter curl-warped coordinates for interlocking puzzle-lobe cork plates!
    curl_x = (16.0 * strands(14, 12) + 7.2 * strands(32, 26) + 2.6 * strands(70, 56)) / width
    curl_y = (18.0 * strands(16, 13) + 8.0 * strands(36, 28) + 2.8 * strands(76, 60)) / height
    xp = x + curl_x
    yp = y + curl_y

    def p_noise(fx: int, fy: int):
        return _sample(torch.randn((max(2, int(round(fy * v_ar))), max(2, int(round(fx)))), device=device, generator=gen), xp, yp)

    # 3 INDEPENDENT EXFOLIATING CORK SHEETS (isotropic mm flakes across 3.3 m height -> ZERO topo rings, ZERO tile repeat!)
    f_l1 = 0.50 * p_noise(18, 16) + 0.35 * p_noise(40, 34) + 0.15 * p_noise(86, 72) + 0.22 * weather - 1.95 * fiss_shoulder
    f_l2 = 0.50 * p_noise(22, 19) + 0.35 * p_noise(48, 40) + 0.15 * p_noise(98, 82) + 0.14 * weather - 1.15 * fiss_shoulder
    f_l3 = 0.50 * p_noise(26, 22) + 0.35 * p_noise(56, 48) + 0.15 * p_noise(112, 94) - 0.52 * fiss_shoulder

    s1 = _smoothstep(0.06, 0.15, f_l1) * plate_mask
    s2 = _smoothstep(-0.28, -0.18, f_l2) * plate_mask
    s3 = _smoothstep(-0.62, -0.52, f_l3) * plate_mask

    top1 = s1
    top2 = s2 * (1.0 - top1)
    top3 = s3 * (1.0 - top1) * (1.0 - top2)
    top_core = (1.0 - top1) * (1.0 - top2) * (1.0 - top3) * plate_mask

    cliff1 = (s1 * (1.0 - s1) * 4.0) * plate_mask
    cliff2 = (s2 * (1.0 - s2) * 4.0) * (1.0 - top1) * plate_mask
    cliff3 = (s3 * (1.0 - s3) * 4.0) * (1.0 - top1) * (1.0 - top2) * plate_mask
    all_cliffs = (cliff1 + 0.92 * cliff2 + 0.84 * cliff3).clamp(0.0, 1.0)

    # Crisp fine puzzle-piece cleavage cracks & ragged micro-flake chipping across plate faces (breaks flat smooth camo look!)
    crack_f1 = p_noise(34, 28) + 0.38 * p_noise(76, 64)
    hairline = torch.exp(-((crack_f1 / 0.048) ** 2)) * (top1 + 0.72 * top2) * _smoothstep(-0.25, 0.70, weather + 0.45 * p_noise(18, 16))

    dimple_n = strands(165, 115) + 0.45 * strands(330, 220)
    dimple = _smoothstep(1.85, 2.55, dimple_n) * (top1 + 0.75 * top2)
    dimple_rim = _smoothstep(1.50, 1.88, dimple_n) * (1.0 - dimple) * (top1 + 0.75 * top2)

    # Rough layered horizontal & oblique cork cleavage strata across BOTH canyon walls AND weathered plate surfaces!
    strata_w = (y * (115.0 * v_ar) + 2.4 * p_noise(20, 18) + 0.85 * p_noise(48, 40)).remainder(1.0)
    lam_ledge = _smoothstep(0.68, 0.92, strata_w) * (0.38 * top1 + 0.65 * top2 + top3 + top_core + 1.05 * canyon_core)

    if macro_flaky:
        # MACRO FLAKY PONDEROSA MODE (30 cm close-ups): ZERO periodic contour rings, ZERO black smoothstep outlines!
        # Replace contour bands with authentic Voronoi-fractured interlocking puzzle-piece cork flakes + torn fibrous steps!
        lam_ledge = torch.zeros_like(lam_ledge)
        all_cliffs = torch.zeros_like(all_cliffs)
        hairline = torch.zeros_like(hairline)
        # Two-scale periodic Voronoi puzzle-piece cork flakes (~35-65 mm broad plates + ~16-28 mm exfoliating scales)
        def _periodic_voronoi_flakes(n_pts: int, seed_off: int, jitter: float = 0.82):
            g_v = torch.Generator(device=device).manual_seed(seed + seed_off)
            nx_v = max(3, int(round(math.sqrt(n_pts / max(v_ar, 0.5)))))
            ny_v = max(3, int(round(nx_v * v_ar)))
            gx_v = torch.arange(nx_v, device=device, dtype=torch.float32)
            gy_v = torch.arange(ny_v, device=device, dtype=torch.float32)
            cy_g, cx_g = torch.meshgrid(gy_v, gx_v, indexing="ij")
            px_c = (cx_g + 0.5 + jitter * (torch.rand((ny_v, nx_v), generator=g_v, device=device) - 0.5)) / nx_v
            py_c = (cy_g + 0.5 + jitter * (torch.rand((ny_v, nx_v), generator=g_v, device=device) - 0.5)) / ny_v
            vals_c = torch.rand((ny_v, nx_v), generator=g_v, device=device)
            # Small ragged fibrous warp on flake borders (NEVER smooth contour loops!)
            xw = (x + 0.004 * strands(54, 48) + 0.0018 * fib).remainder(1.0)
            yw = (y + 0.004 * strands(48, 54) + 0.0018 * splinter).remainder(1.0)
            ix0 = torch.floor(xw * nx_v).long() % nx_v
            iy0 = torch.floor(yw * ny_v).long() % ny_v
            d1 = torch.full_like(x, 1e9)
            d2 = torch.full_like(x, 1e9)
            v1 = torch.zeros_like(x)
            for oy in (-1, 0, 1):
                iy = (iy0 + oy) % ny_v
                for ox in (-1, 0, 1):
                    ix = (ix0 + ox) % nx_v
                    dx_v = ((xw - px_c[iy, ix] + 0.5).remainder(1.0) - 0.5) * width
                    dy_v = ((yw - py_c[iy, ix] + 0.5).remainder(1.0) - 0.5) * height
                    dist = torch.sqrt(dx_v * dx_v + dy_v * dy_v + 1e-6)
                    closer = dist < d1
                    d2 = torch.where(closer, d1, torch.minimum(d2, dist))
                    v1 = torch.where(closer, vals_c[iy, ix], v1)
                    d1 = torch.where(closer, dist, d1)
            edge_mm = (d2 - d1).clamp(min=0.0)
            return v1, edge_mm

        flk_val1, flk_e1 = _periodic_voronoi_flakes(140, 911)
        flk_val2, flk_e2 = _periodic_voronoi_flakes(420, 977)
        # Discrete stepped plate heights (3.5-8.5 mm real flake thickness!) with crisp physical flake edges (NOT ink lines!)
        step1 = (flk_val1 * 3.0).floor() / 2.0  # 3 exfoliating depth tiers {0, 0.5, 1.0}
        step2 = (flk_val2 > 0.45).float()
        flake_seam = (1.0 - _smoothstep(0.4, 2.2, flk_e1)) * plate_mask
        sub_seam = (1.0 - _smoothstep(0.3, 1.5, flk_e2)) * plate_mask * 0.55
        # Override plate sheets with layered Voronoi jigsaw cork flakes
        top1 = (step1 > 0.75).float() * plate_mask
        top2 = ((step1 > 0.25) & (step1 <= 0.75)).float() * plate_mask
        top3 = (step1 <= 0.25).float() * plate_mask
        top_core = torch.zeros_like(top1)
        # Add crisp physical flake step & fibrous bark micro-grain (ZERO contour loops!)
        flake_h_boost = (2.4 * step2 - 1.8 * flake_seam - 0.9 * sub_seam + 1.15 * cork_fine + 0.85 * fib + 0.55 * splinter) * plate_mask
        all_cliffs = (0.35 * flake_seam + 0.20 * sub_seam).clamp(0.0, 0.55)
    else:
        flake_h_boost = torch.zeros_like(lam_ledge)

    exposed_inner = (0.08 * top1 + 0.42 * top2 + 0.78 * top3 + 1.00 * top_core + 0.94 * canyon_core).clamp(0.0, 1.0)

    # CRISP REAL 3D GEOMETRIC RELIEF IN `height16.png`:
    # Rough stepped cork scales + flaking plate micro-relief + deep ragged 34 mm vertical canyons!
    plate_flake_rough = (0.85 * p_noise(62, 52) + 0.55 * chips + 0.42 * cork_fine + 0.30 * fib) * plate_mask
    sheet_h = (
        12.8 * top1
        + 8.4 * top2
        + 4.2 * top3
        + 0.4 * top_core
        + plate_flake_rough
        + flake_h_boost
    )
    sheet_h = sheet_h + 1.15 * all_cliffs - 1.45 * hairline - 0.65 * dimple + 0.25 * dimple_rim + 1.15 * lam_ledge
    canyon_chips = (3.8 * p_noise(52, 32) + 2.4 * p_noise(116, 68) + 1.6 * fib + 1.2 * splinter) * canyon_core
    fissure_mm = 34.0
    h_mm = (
        sheet_h
        - fissure_mm * (0.88 * canyon_core + 0.22 * fiss_shoulder) * (0.82 + 0.30 * age)
        + canyon_chips
    )
    h_mm = _periodic_blur(h_mm, 0.18, 0.18)

    # WARM GOLDEN-CINNAMON / OCHRE SIERRA PONDEROSA PALETTE (LOW BLUE -> ZERO SALMON-PINK UNDER AGX SUNLIGHT!!):
    # Harmonized Sierra Ponderosa ochre-cinnamon cork layers (tight hue cohesion -> ZERO red-brown camo patches!)
    c_s1_ochre = torch.tensor((0.465, 0.305, 0.145), device=device) ** 2.2
    c_s1_umber = torch.tensor((0.390, 0.252, 0.120), device=device) ** 2.2
    c_s2_cinn  = torch.tensor((0.420, 0.255, 0.112), device=device) ** 2.2
    c_s3_mahog = torch.tensor((0.310, 0.175, 0.075), device=device) ** 2.2
    c_gold_in  = torch.tensor((0.640, 0.415, 0.155), device=device) ** 2.2
    c_char     = torch.tensor((0.052, 0.035, 0.022), device=device) ** 2.2
    c_canyon_d = torch.tensor((0.045, 0.030, 0.020), device=device) ** 2.2

    mottle1 = _smoothstep(-1.0, 1.1, p_noise(14, 18) * 0.65 + weather * 0.35)
    col_s1 = torch.lerp(c_s1_umber, c_s1_ochre, mottle1[..., None])
    col_s2 = torch.lerp(c_s2_cinn * 0.85, c_s1_ochre * 0.96, _smoothstep(-1.0, 1.0, p_noise(20, 24))[..., None])
    col_s3 = torch.lerp(c_s3_mahog, c_s2_cinn * 0.88, _smoothstep(-0.7, 1.0, p_noise(26, 32))[..., None])

    plate_col = (
        col_s1 * top1[..., None]
        + col_s2 * top2[..., None]
        + col_s3 * top3[..., None]
        + c_gold_in * top_core[..., None]
    ) / (top1 + top2 + top3 + top_core).clamp_min(1e-4)[..., None]

    # Rich dark charred/oxidized espresso-charcoal stepped flake rims & ragged canyon shoulders
    char_zone = _smoothstep(-0.25, 0.72, p_noise(16, 20) * 0.40 + fiss_shoulder * 1.25 + 0.35 * top3)
    char_mask = (0.82 * all_cliffs * (0.55 + 0.45 * char_zone) + 0.76 * fiss_shoulder * char_zone + 0.65 * hairline).clamp(0.0, 0.92)
    plate_col = torch.lerp(plate_col, c_char, char_mask[..., None])

    fine_val = 0.06 * cork_fine + 0.08 * fib - 0.34 * dimple + 0.14 * dimple_rim + 0.18 * lam_ledge
    plate_col = plate_col * torch.exp(fine_val.clamp(-0.60, 0.45)[..., None])

    # Deep continuous vertical canyon fissures: dark espresso walls + rough fibrous warm golden-amber inner cleft core!
    rough_cleft = _smoothstep(0.12, 0.84, 0.44 * p_noise(42, 26) + 0.32 * fib + 0.24 * splinter + 0.28 * lam_ledge)
    deep_center = _smoothstep(0.60, 0.94, deep_fissure)
    canyon_bright = (rough_cleft * deep_center * 0.82).clamp(0.0, 0.85)
    canyon_col = torch.lerp(c_canyon_d, c_s2_cinn * 1.15, canyon_bright[..., None])
    canyon_col = torch.lerp(canyon_col, c_gold_in, (_smoothstep(0.48, 0.90, canyon_bright * (0.4 + 0.6 * lam_ledge)) * 0.65)[..., None])

    albedo_lin = torch.lerp(plate_col, canyon_col, canyon_core[..., None])

    h_blur_s = _periodic_blur(h_mm, 2.0, 2.0)
    h_blur_l = _periodic_blur(h_mm, 14.0, 14.0)
    ao = torch.clamp(
        torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.085, min=0.0))
        * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.042, min=0.0))
        * (1.0 - 0.32 * canyon_core),
        0.18, 1.0,
    )

    lichen_mask = torch.zeros_like(h_mm)

    roughness = torch.clamp(
        0.80 + 0.12 * canyon_core + 0.06 * all_cliffs - 0.04 * top1 + 0.04 * cork_fine,
        0.66, 0.98,
    )

    px_per_mm_x = R / width
    px_per_mm_y = R / height
    dx = 0.5 * (torch.roll(h_mm, -1, dims=1) - torch.roll(h_mm, 1, dims=1)) * px_per_mm_x
    dy = 0.5 * (torch.roll(h_mm, -1, dims=0) - torch.roll(h_mm, 1, dims=0)) * px_per_mm_y
    inv_l = torch.rsqrt(dx * dx + dy * dy + 1.0)
    normal_gl = 0.5 + 0.5 * torch.stack([-dx * inv_l, dy * inv_l, inv_l], dim=-1)

    h_min = float(h_mm.min().item())
    h_max = float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-5)

    save_maps(out_dir, albedo_lin, normal_gl, roughness, h_norm, ao)
    meta = {
        "recipe": {
            "species": "ponderosa_pine_v8_sierra_vertical",
            "res": R,
            "trunk_circumference_mm": width,
            "trunk_height_mm": height,
            "flaking": flaking,
            "lichen": lichen,
            "seed": seed,
        },
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "height_mm_range": [round(h_min, 3), round(h_max, 3)],
        "fissure_fraction": round(float(deep_fissure.mean().item()), 4),
        "inner_cork_fraction": round(float(exposed_inner.mean().item()), 4),
        "tileable": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def generate_black_oak_oldgrowth_bark_pbr(
    out_dir: Path,
    *,
    res: int = 2048,
    seed: int = 808,
    trunk_circumference_mm: float = 950.0,
    trunk_height_mm: float = 950.0,
    lichen: float = 0.24,
) -> dict:
    """First-principles mature Sierra Nevada *Quercus kelloggii* (California Black Oak) bark physics:
    Deep anastomosing dark charcoal-slate longitudinal furrows separated by rough, gritty, irregular
    blocky oak plates (`6-9 cm` wide broken by irregular blocky cross-fissures — ZERO continuous wavy
    shingles and ZERO uniform mud-crackle Voronoi!), dark umber deep fissures, and organically
    clustered macro-colonies of pale-sage Sierra crustose lichen.
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)
    R = int(res)
    sim_r = 512

    def axes(n: int):
        a = (torch.arange(n, device=device) + 0.5) / n
        return torch.meshgrid(a, a, indexing="ij")

    def heterogeneity(x, y, fx: int, fy: int):
        return _sample(torch.randn((fy, fx), device=device, generator=gen), x, y)

    sy, sx = axes(sim_r)
    toughness = 1.0 + 0.22 * heterogeneity(sx, sy, 20, 9) + 0.14 * heterogeneity(sx, sy, 68, 28)
    damage = torch.zeros((sim_r, sim_r), device=device, dtype=torch.float32)
    fissure_age = torch.zeros((sim_r, sim_r), device=device, dtype=torch.float32)
    expansion_steps = 44
    for step in range(expansion_steps):
        frac = (step + 1) / float(expansion_steps)
        shadow = _periodic_blur(damage, sigma_y=3.4, sigma_x=9.2)
        tip_boost = _periodic_blur(damage, sigma_y=8.5, sigma_x=1.4) - _periodic_blur(damage, sigma_y=1.9, sigma_x=1.4)
        hoop_stress = (0.74 + 1.06 * frac) * torch.clamp(1.0 - 0.90 * shadow, 0.06, 1.0) + 0.52 * torch.clamp(tip_boost, 0.0, 1.0)
        excess = torch.clamp(hoop_stress - toughness, min=0.0)
        new_crack = torch.clamp(excess * 2.8, 0.0, 1.0)
        damage = torch.clamp(damage + new_crack * (1.0 - damage * 0.76), 0.0, 1.0)
        fissure_age = fissure_age + (damage > 0.25).float() / float(expansion_steps)

    y, x = axes(R)
    width, height = float(trunk_circumference_mm), float(trunk_height_mm)

    def strands(fx: int, fy: int):
        return heterogeneity(x, y, fx, fy)

    age = _sample(fissure_age, x, y).clamp(0.0, 1.0)
    weather = strands(14, 8)
    # Gritty rough matte oak cork texture (blocky coarse grain, NOT long smooth driftwood ribbons!)
    cork_coarse = strands(110, 64)
    fib_med = strands(360, 90)
    grit_fine = strands(920, 840)
    micro_pit = strands(1420, 1320)
    chips = strands(140, 108)

    # Organic sinuous warp so oak ridges braid naturally along the vertical grain
    warp = 9.0 * strands(10, 4) + 3.8 * strands(26, 10) + 1.4 * strands(68, 30) + 0.45 * chips
    shear = 10.0 * strands(10, 6) + 4.2 * strands(28, 16) + 1.6 * strands(72, 42) + 0.45 * chips
    X, Y = x + warp / width, y + shear / height

    # 1. Authentic California Black Oak FLAT-TOPPED, TIGHT-PACKED ANGULAR PLATES (~45-70 mm wide x 60-95 mm tall!)
    #    Matches real Sierra Nevada Wikimedia Quercus kelloggii plates (NOT oversized blocks or tiny cobbles!)
    nx_p, ny_p = 13, 9
    gap_v, ridge_var, rad_v = _plates(X, Y, nx_p, ny_p, gen)
    dist_v = gap_v * width / float(nx_p)
    ap_v = (2.8 + 6.4 * age + 0.90 * weather).clamp(2.4, 11.4)
    deep_fissure = (1.0 - dist_v / ap_v).clamp(0.0, 1.0)
    # Steep crisp angular furrow walls leaving broad FLAT-TOPPED polygonal plate interiors!
    fiss_prof = _smoothstep(0.16, 0.90, deep_fissure)
    shoulder_v = torch.exp(-dist_v / (ap_v * 0.68))
    ridge_mask = (1.0 - fiss_prof).clamp(0.0, 1.0)
    ridge_top = _smoothstep(0.54, 0.88, ridge_mask)

    # 2. Secondary angular longitudinal splits breaking widest plates into varied chunky silver-ash blocks
    gap_v2, sub_ridge_var, rad_v2 = _plates(X + 0.25 * warp / width, Y + 0.14 * shear / height, 19, 11, gen)
    dist_v2 = gap_v2 * width / 19.0
    sub_v_split = (
        _smoothstep(0.16, 0.90, (1.0 - dist_v2 / (2.2 + 2.6 * age)).clamp(0.0, 1.0))
        * _smoothstep(-0.10, 0.72, weather * 0.55 + age * 0.55)
        * ridge_top
    )

    # 3. Crisp irregular transverse cross-cracks creating varied angular rectangular oak plates (~50-75 mm tall)!
    gap_blk, blk_id, rad_blk = _plates(X + 0.12 * warp / width, Y + 0.16 * shear / height, 13, 14, gen)
    dist_blk = gap_blk * height / 14.0
    cross_check = (
        _smoothstep(0.16, 0.88, (1.0 - dist_blk / (4.8 + 4.2 * age)).clamp(0.0, 1.0))
        * _smoothstep(-0.52, 0.48, weather * 0.35 + blk_id * 0.72)
        * ridge_top
    )
    # Fine angular plate-face craze cracks breaking every flat plate into flaky rocky cork facets!
    gap_cr, cr_id, _ = _plates(X + 0.08 * warp / width, Y + 0.10 * shear / height, 28, 30, gen)
    dist_cr = gap_cr * width / 28.0
    craze_crack = _smoothstep(0.16, 0.88, (1.0 - dist_cr / 1.7).clamp(0.0, 1.0)) * _smoothstep(-0.10, 0.78, cr_id) * ridge_top
    block_var = (0.65 * blk_id + 0.35 * (_sample(torch.randn((14, 14), device=device, generator=gen), X, Y).clamp(-1.5, 1.5) * 0.35 + 0.5)).clamp(0.0, 1.0)

    fiss_strands = 0.55 * fib_med + 0.45 * grit_fine
    pits = (-micro_pit - 0.42 * grit_fine - 1.15).clamp(0.0, 1.0)

    # Solid 22 mm FLAT-TOPPED angular oak plate relief + crisp narrow dark cracks (ZERO rounded reptile cobbles!)
    fissure_mm = 22.0
    crown_flat = (1.0 - 0.012 * rad_v - 0.010 * rad_v2 - 0.012 * rad_blk).clamp(0.95, 1.0)
    ridge_relief = (
        1.4 * ridge_var
        + 2.4 * block_var
        + 0.7 * sub_ridge_var
        + 4.6 * crown_flat
        + 0.35 * weather
        + 1.65 * cork_coarse
        + 0.65 * fib_med
        + 0.90 * grit_fine
        + 0.40 * micro_pit
        - 0.75 * pits
    )
    h_mm = (
        ridge_relief * ridge_mask
        - fissure_mm * (0.66 * fiss_prof + 0.05 * shoulder_v) * (0.76 + 0.44 * age)
        + 0.40 * fiss_strands * fiss_prof
        - 4.8 * sub_v_split
        - 13.5 * cross_check
        - 3.2 * craze_crack
    )

    # 4. Naturally integrated crustose lichen patches on sunlit bark shoulders
    if lichen > 0.01:
        colony_zone = _smoothstep(0.10, 0.80, strands(5, 4) * 0.72 + strands(11, 9) * 0.38)
        thallus_field = 0.55 * strands(16, 16) + 0.30 * strands(44, 44) + 0.15 * strands(105, 105)
        thr = 0.78 - 0.36 * lichen
        grain_break = _smoothstep(-0.85, 0.95, cork_coarse * 0.55 + grit_fine * 0.45)
        lichen_core = (
            _smoothstep(thr, thr + 0.12, thallus_field)
            * colony_zone
            * _smoothstep(0.70, 0.90, ridge_mask)
            * (0.55 + 0.45 * grain_break)
        )
        lichen_rim = (
            (_smoothstep(thr - 0.05, thr + 0.03, thallus_field) - lichen_core).clamp(0.0, 1.0)
            * colony_zone
            * _smoothstep(0.70, 0.90, ridge_mask)
        )
        wolf_field = 0.55 * strands(36, 36) + 0.45 * strands(86, 86)
        wolf_mask = _smoothstep(1.56, 1.72, wolf_field) * colony_zone * _smoothstep(0.42, 0.85, shoulder_v)
        h_mm = h_mm + 0.22 * lichen_core + 0.07 * lichen_rim + 0.28 * wolf_mask
    else:
        lichen_core = torch.zeros_like(h_mm)
        lichen_rim = torch.zeros_like(h_mm)
        wolf_mask = torch.zeros_like(h_mm)

    # Crisp solid displacement blur (0.35 px) -> chiseled rough granular oak blocks (NOT smooth melted cobbles!)
    h_mm = _periodic_blur(h_mm, 0.35, 0.35)

    # Authentic NEUTRAL COOL ASH-CHARCOAL Sierra Nevada California Black Oak bark (readable close-up, NOT pale concrete at distance!)
    outer_rgb = torch.tensor((0.305, 0.306, 0.304), device=device) ** 2.2
    flake_rgb = torch.tensor((0.425, 0.426, 0.422), device=device) ** 2.2
    inner_rgb = torch.tensor((0.165, 0.165, 0.162), device=device) ** 2.2
    fiss_rgb = torch.tensor((0.082, 0.081, 0.080), device=device) ** 2.2

    inner_exp = (0.28 * shoulder_v + 0.42 * sub_v_split + 0.34 * cross_check + 0.28 * craze_crack + 0.20 * (1.0 - block_var)).clamp(0.0, 1.0)
    flake_hi = _smoothstep(0.35, 0.95, cork_coarse * 0.6 + grit_fine * 0.4) * ridge_top * (1.0 - inner_exp)
    plate_col = torch.lerp(outer_rgb, flake_rgb, (0.55 * flake_hi)[..., None])
    plate_col = torch.lerp(plate_col, inner_rgb, inner_exp[..., None])
    value = (
        0.22 * (ridge_var - 0.5)
        + 0.24 * (block_var - 0.5)
        + 0.15 * weather
        + 0.28 * cork_coarse
        + 0.18 * fib_med
        + 0.24 * grit_fine
        + 0.14 * micro_pit
        - 0.48 * pits
    )
    plate_col = plate_col * torch.exp(value.clamp(-0.82, 0.82)[..., None])
    fiss_col = fiss_rgb * torch.exp((0.24 * fiss_strands).clamp(-0.45, 0.45)[..., None])
    fiss_mix = (fiss_prof * 1.02 + 0.58 * sub_v_split + 0.46 * cross_check + 0.30 * craze_crack + 0.12 * shoulder_v).clamp(0.0, 1.0)
    albedo_lin = torch.lerp(plate_col, fiss_col, fiss_mix[..., None])

    if lichen > 0.01:
        lich_col = torch.tensor((0.36, 0.39, 0.31), device=device).view(1, 1, 3) ** 2.2
        rim_col = torch.tensor((0.18, 0.19, 0.16), device=device).view(1, 1, 3) ** 2.2
        wolf_col = torch.tensor((0.38, 0.45, 0.15), device=device).view(1, 1, 3) ** 2.2
        lich_var = (0.86 + 0.26 * strands(96, 96)).clamp(0.68, 1.18)[..., None]
        albedo_lin = torch.lerp(albedo_lin, rim_col, (0.34 * lichen_rim)[..., None])
        albedo_lin = torch.lerp(albedo_lin, lich_col * lich_var, (0.50 * lichen_core)[..., None])
        albedo_lin = torch.lerp(albedo_lin, wolf_col, (0.48 * wolf_mask)[..., None])

    h_blur_s = _periodic_blur(h_mm, 2.5, 2.5)
    h_blur_l = _periodic_blur(h_mm, 14.0, 14.0)
    ao = torch.clamp(
        torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.082, min=0.0))
        * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.042, min=0.0))
        * (1.0 - 0.32 * fiss_prof - 0.14 * cross_check),
        0.30, 1.0,
    )

    roughness = torch.clamp(
        0.84 + 0.07 * fiss_prof + 0.05 * lichen_core + 0.05 * grit_fine,
        0.68, 0.99,
    )

    px_per_mm_x = R / width
    px_per_mm_y = R / height
    dx = 0.5 * (torch.roll(h_mm, -1, dims=1) - torch.roll(h_mm, 1, dims=1)) * px_per_mm_x
    dy = 0.5 * (torch.roll(h_mm, -1, dims=0) - torch.roll(h_mm, 1, dims=0)) * px_per_mm_y
    inv_l = torch.rsqrt(dx * dx + dy * dy + 1.0)
    normal_gl = 0.5 + 0.5 * torch.stack([-dx * inv_l, dy * inv_l, inv_l], dim=-1)

    h_min = float(h_mm.min().item())
    h_max = float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-5)

    save_maps(out_dir, albedo_lin, normal_gl, roughness, h_norm, ao)
    meta = {
        "recipe": {
            "species": "black_oak_oldgrowth_v13",
            "res": R,
            "trunk_circumference_mm": width,
            "trunk_height_mm": height,
            "lichen": lichen,
            "seed": seed,
        },
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "height_mm_range": [round(h_min, 3), round(h_max, 3)],
        "fissure_fraction": round(float(fiss_prof.mean().item()), 4),
        "cross_check_fraction": round(float(cross_check.mean().item()), 4),
        "tileable": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def generate_bark_suite(
    out_root: Path,
    species: tuple[str, ...] = ("ponderosa_pine", "incense_cedar", "black_oak", "white_alder", "california_fan_palm"),
    *,
    res: int = 2048,
    seed: int = 404,
    export_macro_disp: bool = True,
    export_mechanics: bool = True,
) -> dict[str, dict]:
    """Generate native multi-species GPU continuum bark packs (+ macro displacement & fracture mechanics)."""
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for idx, sp in enumerate(species):
        rec = BarkRecipe(
            species=sp,
            res=res,
            seed=seed + idx * 17,
            export_macro_disp=export_macro_disp,
            export_mechanics=export_mechanics,
        )
        summary[sp] = generate_bark_pbr(rec, out_root / sp)
    (out_root / "bark_suite_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "out" / "ponderosa_bark"
    info = generate_bark_pbr(BarkRecipe(), out)
    print(json.dumps(info, indent=2))
