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
        "outer_rgb":   (0.49, 0.43, 0.36),   # sun-weathered dry silver-buff outer cork plates
        "inner_rgb":   (0.57, 0.36, 0.22),   # warm cinnamon-rust freshly shed inner rhytidome scales
        "fissure_rgb": (0.14, 0.095, 0.068), # deep umber fibrous fissure bark (never flat black void!)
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


def _plates(x,y,nx,ny,gen):
    """Anisotropic competing fronts on a torus. Return arrival gap and plate traits."""
    seeds = torch.rand((3,nx*ny),device=x.device,generator=gen)
    x,y = x.remainder(1)*nx,y.remainder(1)*ny
    ix,iy = x.floor().int(),y.floor().int()
    x,y = x-ix,y-iy
    first = second = torch.full_like(x,100.)
    label = torch.zeros_like(ix)
    # Jitter limited to +/- .39. Two closest sites lie in the 5x5 stencil.
    for j in range(-2,3):
        for i in range(-2,3):
            idx = (iy+j).remainder(ny)*nx+(ix+i).remainder(nx)
            dx = x-i-.11-.78*seeds[0,idx]
            dy = y-j-.11-.78*seeds[1,idx]
            dist = dx*dx+dy*dy
            label = torch.where(dist<first,idx,label)
            second = torch.minimum(second,torch.maximum(first,dist))
            first = torch.minimum(first,dist)
    return (second.sqrt()-first.sqrt())*.5, seeds[2,label], first.sqrt()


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

        macro_w = str_a(6, 5)
        horiz_band = str_a(4, 24) + 0.55 * str_a(10, 56) + 0.30 * str_a(22, 110)
        # Crisp multi-octave taut papery periderm micro-grain (eliminates soft/blurry cylinder look!)
        periderm_fine = 0.42 * str_a(180, 140) + 0.34 * str_a(460, 380) + 0.24 * str_a(980, 820)
        # Horizontal circumferential papery micro-peel lips & subtle bark stretch wrinkles
        peel_band = str_a(14, 68) + 0.50 * str_a(36, 150)
        peel_lip = _smoothstep(1.05, 2.05, peel_band) * _smoothstep(-0.2, 1.1, str_a(18, 22))
        wrinkle_n = str_a(12, 48) + 0.55 * str_a(32, 112) + 0.30 * str_a(76, 210)
        check_zone = _smoothstep(0.35, 1.25, macro_w + 0.55 * str_a(8, 16))
        shallow_chk = _smoothstep(1.15, 2.15, -wrinkle_n) * check_zone * 0.85

        # True Horizontal Corky Lenticels (950 multi-scale raised spindle lips + recessed amber-brown gas-exchange slits!)
        lent_h = torch.zeros((R, R), device=device, dtype=torch.float32)
        lent_pore = torch.zeros((R, R), device=device, dtype=torch.float32)
        n_lent = 950
        px_mm_x = R / width
        px_mm_y = R / height
        ly_base = (torch.rand((n_lent,), generator=gen, device=device) * float(R) + float(shift_px[1])).remainder(float(R))
        lx_base = (torch.rand((n_lent,), generator=gen, device=device) * float(R) + float(shift_px[0])).remainder(float(R))
        lw_px = ((5.5 + 28.0 * (torch.rand((n_lent,), generator=gen, device=device) ** 1.45)) * 0.5 * px_mm_x).clamp_min(1.8)
        lh_px = ((1.2 + 3.0 * torch.rand((n_lent,), generator=gen, device=device)) * 0.5 * px_mm_y).clamp_min(0.8)
        l_amp = 0.72 + 1.05 * torch.rand((n_lent,), generator=gen, device=device)

        rx_m = min(max(4, int(math.ceil(float(lw_px.max().item()) * 1.25))), R // 10)
        ry_m = min(max(2, int(math.ceil(float(lh_px.max().item()) * 2.0))), R // 24)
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
            eye_h = lh_px[b0:b1, None, None] * (1.0 - u * u).clamp_min(0.05).pow(0.65)
            v = oy_g[None] / eye_h
            r2 = u * u + v * v
            lip = torch.exp(-((r2.sqrt() - 0.85) / 0.28) ** 2) * (r2 < 1.32).float() * l_amp[b0:b1, None, None]
            slit = torch.exp(-(v / 0.36) ** 2) * (1.0 - u * u).clamp_min(0.0) * l_amp[b0:b1, None, None]
            fidx = (py * R + px).reshape(-1)
            f_lh.scatter_reduce_(0, fidx, lip.reshape(-1), reduce="amax", include_self=True)
            f_lp.scatter_reduce_(0, fidx, slit.reshape(-1), reduce="amax", include_self=True)

        # Crisp Lobed Crustose Lichen Thalli with Dark Fungal Prothallus Margins (NOT blurry airbrush patches!)
        lich_field = 0.48 * str_a(18, 18) + 0.32 * str_a(54, 54) + 0.20 * str_a(160, 160)
        lich_thr = 0.62 - 0.45 * recipe.lichen
        lichen_mask = torch.sigmoid((lich_field - lich_thr) * 14.0) * (1.0 - shallow_chk)
        # Characteristic dark prothallus border rim where lichen thallus meets bare bark
        lichen_rim = torch.exp(-((lich_field - lich_thr) / 0.08) ** 2) * (1.0 - shallow_chk) * (0.4 + 0.6 * recipe.lichen)
        lich_micro = str_a(320, 320)

        h_mm = (
            0.85 * macro_w
            + 0.46 * horiz_band
            + 0.42 * periderm_fine
            + 0.95 * peel_lip
            + 1.95 * lent_h
            - 1.55 * lent_pore
            - 4.4 * shallow_chk
            + 0.52 * lichen_mask * (0.75 + 0.35 * lich_micro)
        )
        h_mm = _periodic_blur(h_mm, 0.18, 0.18)

        # Smooth pale silver-ash alder OR chalk-white quaking aspen periderm + crisp lenticels + papery peels
        is_aspen = (recipe.species == "quaking_aspen")
        c_periderm = (torch.tensor([0.84, 0.82, 0.77], device=device) if is_aspen else torch.tensor([0.55, 0.53, 0.49], device=device)) ** 2.2
        c_band_dark = (torch.tensor([0.62, 0.61, 0.54], device=device) if is_aspen else torch.tensor([0.33, 0.31, 0.27], device=device)) ** 2.2
        c_peel_pale = (torch.tensor([0.90, 0.88, 0.83], device=device) if is_aspen else torch.tensor([0.66, 0.63, 0.56], device=device)) ** 2.2
        c_lent_lip = (torch.tensor([0.28, 0.25, 0.21], device=device) if is_aspen else torch.tensor([0.50, 0.43, 0.34], device=device)) ** 2.2
        c_lent_slit = (torch.tensor([0.07, 0.065, 0.058], device=device) if is_aspen else torch.tensor([0.13, 0.090, 0.062], device=device)) ** 2.2
        c_chk = (torch.tensor([0.08, 0.075, 0.068], device=device) if is_aspen else torch.tensor([0.11, 0.095, 0.078], device=device)) ** 2.2
        c_lich_sage = torch.tensor([0.46, 0.51, 0.37], device=device) ** 2.2
        c_lich_pale = torch.tensor([0.64, 0.65, 0.58], device=device) ** 2.2
        c_prothallus = torch.tensor([0.18, 0.19, 0.16], device=device) ** 2.2

        albedo_lin = torch.lerp(c_band_dark, c_periderm, _smoothstep(-1.4, 1.3, 0.55 * macro_w + 0.45 * horiz_band)[..., None])
        albedo_lin = albedo_lin * torch.exp((0.18 * periderm_fine).clamp(-0.45, 0.45)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_peel_pale, (peel_lip * 0.52).clamp(0.0, 0.65)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_lent_lip, (lent_h * 0.74).clamp(0.0, 0.88)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_lent_slit, (lent_pore * 0.92).clamp(0.0, 0.95)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_chk, (shallow_chk * 0.88)[..., None])
        lich_col = torch.lerp(c_lich_sage, c_lich_pale, _smoothstep(-0.8, 1.2, str_a(28, 28) + 0.4 * lich_micro)[..., None])
        albedo_lin = torch.lerp(albedo_lin, c_prothallus, (lichen_rim * 0.55).clamp(0.0, 0.65)[..., None])
        albedo_lin = torch.lerp(albedo_lin, lich_col, (lichen_mask * 0.68).clamp(0.0, 0.78)[..., None])

        h_blur_s = _periodic_blur(h_mm, 2.2, 2.2)
        h_blur_l = _periodic_blur(h_mm, 12.0, 12.0)
        ao = torch.clamp(
            torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.25, min=0.0))
            * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.10, min=0.0))
            * (1.0 - 0.38 * shallow_chk),
            0.14, 1.0,
        )
        roughness = (0.68 + 0.14 * shallow_chk + 0.15 * lent_pore + 0.18 * lichen_mask - 0.08 * peel_lip + 0.06 * periderm_fine).clamp(0.48, 0.96)
        deep_fissure = shallow_chk
        exposed_inner = lent_pore.clamp(0.0, 1.0)
    elif recipe.species == "california_fan_palm":
        y, x = axes(R)
        x, y = x.roll(shift_px[0], 1), y.roll(shift_px[1], 0)
        width, height = recipe.trunk_circumference_mm, recipe.trunk_height_mm
        def str_p(fx, fy):
            return heterogeneity(x, y, fx, fy)

        # True Monocot Washingtonia filifera Anatomy (high-res crisp fibrous cortex + stepped abscission lips):
        # 1. Irregular stacked horizontal annular leaf-base abscission scars with ragged fibrous overhang lips
        n_rings = 22.0
        ring_warp = 0.020 * str_p(5, 7) + 0.009 * str_p(16, 20) + 0.004 * str_p(48, 42) + 0.002 * str_p(140, 120)
        ring_phase = (y * n_rings + ring_warp * n_rings).remainder(1.0)

        # Multi-octave vertical monocot vascular bundle fibers extending right down to sub-millimeter splinters!
        fib_coarse = str_p(140, 16)
        fib_med    = str_p(420, 48)
        fib_fine   = str_p(920, 115)
        fib_micro  = str_p(1480, 195)
        fibers = 0.34 * fib_coarse + 0.28 * fib_med + 0.22 * fib_fine + 0.16 * fib_micro
        epidermis_grit = 0.55 * str_p(340, 290) + 0.45 * str_p(1080, 940)
        shaggy_bridge = _smoothstep(-0.25, 1.25, fib_coarse * 0.65 + 0.45 * fib_med + 0.35 * str_p(24, 18))

        # Crisp narrow abscission crease tucked immediately beneath a stepped, ragged petiole scar lip
        ring_cleft_raw = torch.exp(-((ring_phase - 0.07) / 0.052) ** 2) + torch.exp(-((ring_phase - 1.07) / 0.052) ** 2)
        ring_cleft = (ring_cleft_raw * (1.0 - 0.48 * shaggy_bridge)).clamp(0.0, 1.0)
        # Asymmetric woody petiole shelf: sharp protruding lower lip (0.09..0.24) sloping smoothly upward into stem
        ring_lip = _smoothstep(0.08, 0.21, ring_phase) * (1.0 - 0.72 * _smoothstep(0.24, 0.88, ring_phase))
        ring_step = _smoothstep(0.09, 0.26, ring_phase) * (1.0 - 0.32 * _smoothstep(0.72, 0.98, ring_phase))
        ring_var = 0.65 + 0.48 * _smoothstep(-1.4, 1.4, str_p(7, 22) + 0.35 * str_p(22, 14))

        # 2. Crisp narrow vertical desiccation shrinkage fissures cutting across weathered annular leaf scars
        v_check = _smoothstep(1.25, 2.25, -str_p(34, 6) - 0.60 * str_p(96, 16) - 0.35 * fib_med) * _smoothstep(-0.2, 1.1, str_p(10, 7))
        # Torn dry horizontal cortex scale chips
        cortex_chips = 0.60 * str_p(160, 95) + 0.40 * epidermis_grit

        h_mm = (
            4.2 * ring_step * ring_var
            + 2.4 * ring_lip * ring_var * (0.65 + 0.55 * shaggy_bridge)
            - 7.4 * ring_cleft * ring_var
            + 3.15 * fibers * (0.55 + 0.45 * ring_step)
            + 1.35 * cortex_chips
            - 6.4 * v_check
            + 0.55 * str_p(18, 14)
        )

        c_silver_tan = torch.tensor([0.52, 0.47, 0.40], device=device) ** 2.2
        c_warm_fib   = torch.tensor([0.33, 0.245, 0.175], device=device) ** 2.2
        c_cleft_dark = torch.tensor([0.095, 0.072, 0.052], device=device) ** 2.2

        bleach = _smoothstep(-1.2, 1.2, 0.52 * ring_lip + 0.35 * ring_step + 0.42 * fib_med + 0.40 * cortex_chips + 0.28 * str_p(9, 9))
        albedo_lin = torch.lerp(c_warm_fib, c_silver_tan, bleach[..., None])
        albedo_lin = albedo_lin * torch.exp((0.36 * fibers + 0.22 * epidermis_grit).clamp(-0.74, 0.62)[..., None])
        crevice_mix = (ring_cleft * 0.78 + v_check * 0.88).clamp(0.0, 0.92)
        albedo_lin = torch.lerp(albedo_lin, c_cleft_dark, crevice_mix[..., None])

        h_blur_s = _periodic_blur(h_mm, 2.2, 2.2)
        h_blur_l = _periodic_blur(h_mm, 12.0, 12.0)
        ao = torch.clamp(
            torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.19, min=0.0))
            * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.085, min=0.0))
            * (1.0 - 0.50 * crevice_mix),
            0.10, 1.0,
        )
        roughness = (0.83 + 0.09 * crevice_mix + 0.06 * fib_fine - 0.04 * ring_lip).clamp(0.66, 0.98)
        deep_fissure = crevice_mix
        exposed_inner = (1.0 - bleach).clamp(0.0, 1.0)
    else:
        # 2. Anisotropic Circumferential Hoop-Stress Phase-Field Fracture (Miehe-AT1, ZERO Voronoi primary plates!)
        from simulature.matter._viscoplastic import solve_phase_field_fracture

        y, x = axes(R)
        x, y = x.roll(shift_px[0], 1), y.roll(shift_px[1], 0)
        width, height = recipe.trunk_circumference_mm, recipe.trunk_height_mm
        def strands(fx, fy):
            return heterogeneity(x, y, fx, fy)

        aniso = float(spec["aniso_ratio"])
        exp_f = min(1.35, max(0.65, float(recipe.expansion_steps) / 38.0))
        weather = strands(17, 9)
        fib = strands(835, 127)
        splinter = strands(1337, 469)
        cork_fine = strands(887, 1220)
        chips = strands(136, 243)
        dust = strands(1603, 1151)

        # Build orthotropic cork stiffness & toughness fields aligned with trunk axial fibers (Y)
        sim_pf = min(192, R)
        ys_pf, xs_pf = axes(sim_pf)
        fib_lo = F.interpolate((0.55 * strands(max(10, int(spec["plate_scale"] * 1.4)), 4) + 0.45 * weather)[None, None], size=(sim_pf, sim_pf), mode="area")[0, 0]
        tough_lo = F.interpolate(toughness[None, None], size=(sim_pf, sim_pf), mode="area")[0, 0]
        E_bark = (1.0 + 0.42 * fib_lo.clamp(-1.2, 1.2)).clamp(0.45, 2.2)
        Gc_bark = (0.78 + 0.45 * tough_lo.clamp(0.0, 1.6)).clamp(0.38, 2.2)
        n_fl_p = max(6, min(14, int(round(spec["plate_scale"] * 0.75))))
        # Circumferential (X) hoop tension dominates -> tall vertical axial fissures (parallel to Y)!
        e_y_sub = 0.22 / max(0.55, min(3.2, aniso / 2.2))
        gen_pf = torch.Generator(device=device).manual_seed(int(recipe.seed) + 17)
        d_prim, age_prim = solve_phase_field_fracture(
            E_bark, Gc_bark, sim_res=sim_pf,
            load_steps=max(24, min(32, int(recipe.expansion_steps * 0.7))),
            strain_max=(0.88 * exp_f, e_y_sub * exp_f, 0.06),
            l0_px=1.30 if aniso > 3.0 else 1.15, eq_iters=6, n_flaws=n_fl_p,
            gen=gen_pf, out_res=R,
        )
        # Secondary transverse/diagonal bark checking under drying & radial growth
        d_sec, _ = solve_phase_field_fracture(
            E_bark, Gc_bark, sim_res=min(160, sim_pf),
            load_steps=20,
            strain_max=(0.24 * exp_f, min(0.82, 0.52 + 0.28 / max(1.0, aniso * 0.4)) * exp_f, 0.14),
            l0_px=1.05, eq_iters=5, n_flaws=max(6, n_fl_p // 2 + 2),
            gen=torch.Generator(device=device).manual_seed(int(recipe.seed) + 91), out_res=R,
        )
        # Stretch primary vertical fissure alignment softly along trunk height per species anisotropy
        deep_fissure = (d_prim * (0.85 + 0.15 * weather.clamp(-0.5, 1.0))).clamp(0.0, 1.0)
        age = age_prim.clamp(0.0, 1.0)
        shoulder = (_periodic_blur(deep_fissure, 3.0, 5.5) * (1.0 - 0.65 * deep_fissure)).clamp(0.0, 1.0)
        plate_mask = (1.0 - deep_fissure).clamp(0.0, 1.0)
        arrest = _smoothstep(-0.7, 0.85, weather * 0.55 + strands(38, 21) * 0.45 + age)
        split = (d_sec * 0.82 * arrest * (1.0 - 0.5 * deep_fissure)).clamp(0.0, 1.0)

        # Fine cork surface delamination scales driven by organic fiber heterogeneity (NO primary Voronoi grid!)
        flakes = recipe.flaking
        patina = _smoothstep(-1.4, 1.4, strands(24, 11) * 0.6 + weather * 0.4)
        oxidation = _smoothstep(-1.4, 1.4, strands(42, 18) * 0.55 + chips * 0.45)
        scale = _smoothstep(-1.2, 1.4, strands(36, 16) * 0.5 + chips * 0.5)
        chip = _smoothstep(-1.1, 1.5, strands(96, 52) * 0.5 + splinter * 0.5)
        strata = (y * 112.0 + 0.55 * scale + 0.18 * weather + 0.08 * chips + 0.03 * dust).remainder(1.0)
        detach = _smoothstep(0.26, 0.86, scale + 0.20 * weather) * plate_mask * flakes
        terrace = (strata - 0.5) * detach
        peel = torch.exp(-((strata - 0.925) / 0.069) ** 2) * detach
        curl = shoulder * _smoothstep(0.25, 0.82, scale) * 0.85
        lip = torch.exp(-((strata - 0.08) / 0.055) ** 2) * chip * plate_mask
        loss = (0.30 * patina + 0.24 * oxidation + 0.28 * scale + 0.12 * chip + 0.08 * weather + 0.16 * shoulder)
        layer1 = _smoothstep(0.26, 0.30, 1.0 - loss + 0.26 * (0.55 - flakes))
        layer2 = _smoothstep(0.49, 0.54, 1.0 - loss + 0.31 * (0.55 - flakes))
        exposed_inner = (1.0 - 0.52 * layer1 - 0.48 * layer2 + 0.25 * shoulder).clamp(0.0, 1.0)
        pits = (-dust - 0.42 * splinter - 1.27).clamp(0.0, 1.0)
        fiss_fibers = 0.45 * fib + 0.30 * splinter + 0.25 * cork_fine
        relief = 1.45 * patina + 1.05 * oxidation + flakes * (2.35 * scale + 1.45 * chip + 1.35 * curl + 0.68 * lip)
        relief += 1.45 * terrace + 0.72 * peel + 0.88 * layer1 + 0.68 * layer2 + 0.38 * weather
        fiss_prof = _smoothstep(0.06, 0.88, deep_fissure)
        h_mm = (relief * plate_mask
                - spec["fissure_mm"] * (0.48 * fiss_prof + 0.16 * shoulder) * (0.68 + 0.55 * age)
                + 0.42 * fiss_fibers * fiss_prof
                - 2.8 * split + 0.18 * chips + 0.14 * cork_fine + 0.15 * fib + 0.11 * splinter - 0.24 * pits)
        h_mm = _periodic_blur(h_mm, 0.28, 0.28)
        def pigment(key):
            return torch.tensor(spec[key], device=device) ** 2.2
        plate_col = torch.lerp(pigment("outer_rgb"), pigment("inner_rgb"), exposed_inner[..., None])
        dry_edge = torch.tensor([0.62, 0.56, 0.49], device=device) ** 2.2
        plate_col = torch.lerp(plate_col, dry_edge, (curl * 0.42 + lip * 0.28).clamp(0, 0.55)[..., None])
        value = (0.24 * (oxidation - 0.5) + 0.30 * (scale - 0.5) + 0.20 * (chip - 0.5) + 0.14 * weather + 0.16 * chips +
                 0.16 * cork_fine + 0.22 * fib + 0.18 * splinter + 0.14 * dust - 0.48 * pits + 0.38 * curl + 0.30 * lip + 0.32 * terrace + 0.36 * peel)
        plate_col = plate_col * torch.exp(value.clamp(-1.2, 0.9)[..., None])
        fiss_col = pigment("fissure_rgb") * torch.exp((0.28 * fiss_fibers).clamp(-0.6, 0.6)[..., None])
        fiss_mix = (fiss_prof * 0.95 + 0.14 * shoulder + 0.48 * split).clamp(0, 1)
        albedo_lin = torch.lerp(plate_col, fiss_col, fiss_mix[..., None])

        h_blur_s = _periodic_blur(h_mm, 3.0, 3.0)
        h_blur_l = _periodic_blur(h_mm, 16.0, 16.0)
        ao = torch.clamp(
            torch.exp(-torch.clamp((h_blur_s - h_mm) * 0.14, min=0.0))
            * torch.exp(-torch.clamp((h_blur_l - h_mm) * 0.075, min=0.0))
            * (1.0 - 0.55 * deep_fissure),
            0.10, 1.0,
        )

        if recipe.lichen > 0.01:
            lich_n = .46*strands(28,16)+.30*chips+.24*dust
            # Sharp lobed crustose/foliose lichen rosettes anchored to outer weathered plate rims & ledges
            ledge_up = (torch.roll(h_mm, -1, dims=0) - h_mm).clamp_min(0.0)
            ledge_b = _smoothstep(0.05, 0.45, ledge_up)
            lich_thr = 0.82 - 0.55 * recipe.lichen
            lichen_mask = torch.sigmoid((lich_n + 0.22 * ledge_b - lich_thr) * 9.5) * plate_mask * layer1
            lichen_col = torch.tensor([0.42, 0.48, 0.26], device=device).view(1, 1, 3) ** 2.2
            albedo_lin = albedo_lin * (1.0 - 0.48 * lichen_mask.unsqueeze(-1)) + lichen_col * (0.48 * lichen_mask.unsqueeze(-1))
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
