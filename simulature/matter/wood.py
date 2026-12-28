"""Shared trunk volume, anisotropic bundle statistics and sawn-face finishing."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from simulature.matter.pbr_io import save_maps
import numpy as np
import torch
import torch.nn.functional as F



@dataclass
class WoodRecipe:
    species: str = "scots_pine"      # scots_pine | white_oak | black_walnut
    cut: str = "flat"                # flat | quarter | rift | end
    width_mm: float = 240.0
    height_mm: float = 120.0
    res_x: int = 2048
    res_y: int = 1024
    age_years: int = 105
    knots: int = 2
    finish: str = "oiled_varnish"    # raw | oiled_varnish | heavy_lacquer
    wear_level: float = 0.45         # 0..1 traffic rub + scratches
    drying_checks: float = 0.50      # 0..1 intensity of drying stress cracks
    spalting: float = 0.0            # 0..1 3D volumetric fungal antagonism zone lines + white-rot bleaching
    seed: int = 747


SPECIES_PRESETS = {
    "scots_pine": {
        "earlywood_rgb": (0.93, 0.81, 0.60),
        "latewood_rgb":  (0.66, 0.42, 0.22),
        "knot_rgb":      (0.52, 0.30, 0.14),
        "stain_sigma":   (0.38, 0.58, 0.98),
        "ring_mm_base":  (1.9, 4.10),
        "late_start":    0.70,
        "ray_strength":  0.12,
        "pore_strength": 0.05,
    },
    "white_oak": {
        "earlywood_rgb": (0.76, 0.63, 0.45),
        "latewood_rgb":  (0.54, 0.41, 0.26),
        "knot_rgb":      (0.28, 0.18, 0.10),
        "stain_sigma":   (0.42, 0.68, 1.05),
        "ring_mm_base":  (0.95, 2.20),
        "late_start":    0.66,
        "ray_strength":  0.34,
        "pore_strength": 0.28,
    },
    "black_walnut": {
        "earlywood_rgb": (0.29, 0.19, 0.13),
        "latewood_rgb":  (0.13, 0.08, 0.05),
        "knot_rgb":      (0.08, 0.05, 0.03),
        "stain_sigma":   (0.32, 0.50, 0.78),
        "ring_mm_base":  (1.20, 2.65),
        "late_start":    0.68,
        "ray_strength":  0.14,
        "pore_strength": 0.20,
    },
    "sugar_maple": {
        "earlywood_rgb": (0.91, 0.83, 0.68),
        "latewood_rgb":  (0.73, 0.59, 0.42),
        "knot_rgb":      (0.32, 0.19, 0.09),
        "stain_sigma":   (0.26, 0.42, 0.68),
        "ring_mm_base":  (1.05, 2.35),
        "late_start":    0.78,
        "ray_strength":  0.26,
        "pore_strength": 0.06,
    },
}


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gpu_noise_2d(h: int, w: int, gh: int, gw: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    base = torch.randn((1, 1, max(2, gh), max(2, gw)), generator=gen, device=device, dtype=torch.float32)
    return F.interpolate(base, size=(h, w), mode="bicubic", align_corners=False)[0, 0]


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.1:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    k = k / k.sum()
    kh = k.view(1, 1, 1, -1)
    kv = k.view(1, 1, -1, 1)
    t = x.unsqueeze(0).unsqueeze(0)
    t = F.pad(t, (radius, radius, 0, 0), mode="reflect")
    t = F.conv2d(t, kh)
    t = F.pad(t, (0, 0, radius, radius), mode="reflect")
    t = F.conv2d(t, kv)
    return t[0, 0]


def anatomy(recipe, x3, y3, z3):
    """Sample at arbitrary 2D arrays of trunk positions, independent of cut."""
    device = x3.device
    rng = np.random.default_rng(recipe.seed)
    gen = torch.Generator(device=device).manual_seed(recipe.seed)
    spec = SPECIES_PRESETS[recipe.species]


    # 1. Climate / Resource-Carryover Annual Ring Radii (mm)
    water = 0.62
    radii = [0.0]
    ring_strength = [0.9]
    lo_inc, hi_inc = spec["ring_mm_base"]
    for yr in range(recipe.age_years):
        # Multi-year drought/wet cycle + annual rainfall stochasticity + age taper
        climate = 0.5 + 0.25 * math.sin(yr * 0.42 + 0.7) + 0.15 * math.cos(yr * 0.17)
        water = min(1.0, 0.35 * water + float(rng.uniform(0.08, 0.78)) * (0.65 + 0.55 * climate))
        inc = (lo_inc + (hi_inc - lo_inc) * water) * math.exp(-yr / 95.0)
        radii.append(radii[-1] + inc)
        ring_strength.append(float(rng.uniform(0.68, 1.24)))
    radii_t = torch.tensor(radii, device=device, dtype=torch.float32)
    strength_t = torch.tensor(ring_strength, device=device, dtype=torch.float32)

    # 3. 3D Pith Wander & Compression-Wood Eccentricity
    pith_y = 2.8 * torch.sin(x3 * 0.021 + 0.4) + 0.9 * torch.cos(x3 * 0.052)
    pith_z = 1.6 * torch.cos(x3 * 0.031 - 0.8) + 0.045 * (x3 - 120.0)
    ay = y3 + pith_y
    az = z3 + pith_z
    theta = torch.atan2(ay, az)
    # Natural radial lobing (fluted trunk cross-section, gentle harmonic spectrum)
    lobe = (
        1.0
        + 0.018 * torch.sin(4.0 * theta + x3 * 0.011)
        + 0.010 * torch.sin(7.0 * theta - x3 * 0.015 + 1.2)
        + 0.005 * torch.sin(13.0 * theta + x3 * 0.019)
        + 0.0025 * torch.sin(23.0 * theta - x3 * 0.009)
    )
    # Eccentric compression wood shift
    r_base = torch.sqrt(ay * ay + az * az + 1e-4) * lobe + 1.4 * torch.cos(theta - 0.6) * torch.tanh((ay.square()+az.square())/80)

    # 4. 3D Branch Cones & Potential-Flow Fiber Tensor Deflection T(x,y,z)
    # Start with longitudinal fiber tangent aligned to trunk axis + subtle spiral grain
    spiral = 0.045
    tx = torch.ones_like(x3)
    ty = -spiral * torch.sin(theta) + 0.018 * torch.cos(x3 * 0.021 + 0.4) * 2.8 * 0.021
    tz = spiral * torch.cos(theta) - 0.045

    def field(x, y, z, length, width, depth):
        # Limited-memory periodic trilinear lattice with a shared last sample.
        v = torch.randn((1, 1, 157, 181, 43), device=device, generator=gen)
        v[..., -1] = v[..., 0]
        v[..., -1, :] = v[..., 0, :]
        v[:, :, -1] = v[:, :, 0]
        grid = torch.stack([(x/(42*length)).remainder(1), (y/(180*width)).remainder(1),
                            (z/(156*depth)).remainder(1)], -1)
        return 1.8*F.grid_sample(v, (2*grid-1)[None, None], align_corners=True)[0,0,0]

    # Bundle labels stay approximately constant along the wandering pith.
    u = ay + .027*(x3-120)*torch.cos(theta)
    v = az - .027*(x3-120)*torch.sin(theta)
    zero = torch.zeros_like(x3)
    branch_x = branch_y = strongest = zero
    knot_mask = collar = inclusion = core_flaws = branch_density = r_deflect = zero
    # Branch history is independent of the sawn dimensions.
    branches = [(158., -12., 11.7, .43, -.23), (58., 26., 6.6, .33, .48)]
    if recipe.species == "black_walnut":
        branches = [(79.,-21.,7.8,.29,-.32),(182.,33.,4.3,.58,.55)]
    for _ in range(2, recipe.knots):
        branches.append((rng.uniform(18,222), rng.uniform(-44,44), rng.uniform(4,9),
                         rng.uniform(.25,.65), rng.uniform(-.72,.72)))
    for kx, ky, radius, slope, lean in branches[:recipe.knots]:
        dx = (x3-kx-slope*(z3-54))*.83
        dy = y3-ky-lean*(z3-54)-.16*dx
        phi = torch.atan2(dy, dx)
        d = torch.sqrt(dx.square()+dy.square()+1e-6)
        d = d*(1+.061*torch.sin(3*phi+.6)+.027*torch.cos(6*phi-.3))
        a = (radius+.094*(z3-54)).clamp_min(1)
        live = _smoothstep(0, 16, z3)
        edge = d-a+.27*field(z3,dx,dy,7,2,2.8)+.09*field(z3,dx,dy,3,.56,.45)
        km = (1-_smoothstep(-.85,.65,edge))*live
        local_strength = live*torch.exp(-(d/a)**2)
        branch_x = torch.where(local_strength>strongest,dx,branch_x)
        branch_y = torch.where(local_strength>strongest,dy,branch_y)
        strongest = torch.maximum(strongest,local_strength)
        knot_mask = torch.maximum(knot_mask,km)
        local_collar = live*torch.exp(-((edge-1.7)/3.7)**2)
        collar = torch.maximum(collar,local_collar)
        inclusion = torch.maximum(inclusion, torch.exp(-((edge+.03)/.46)**2)*live*
                                  (.65+.29*torch.sin(phi*2+ky)+.14*torch.cos(phi*5)))
        denom = (dx/1.7)**2+dy*dy+a*a*.66
        env = torch.exp(-((dx/(a*3.6))**2+(dy/(a*2.1))**2))*live
        bend = a*a*1.04*dy/denom*env
        u = u - bend
        v = v - .36*a*env
        ty = ty - 2*dx*bend/(1.7**2*denom) + km*lean
        tz = tz + .55*env + 1.2*km
        tx = tx*(1-.58*km)
        r_deflect = r_deflect - .51*a*env - .54*local_collar
        rings = (d*.61+.27*torch.sin(.93*d+ky)+.14*torch.sin(2*phi+d)*torch.tanh(d)+.12*field(z3,dx,dy,4,1.8,1.1)).remainder(1)
        branch_density = branch_density + km*(.15+.46*_smoothstep(.45,.9,rings)*
                                              (1-_smoothstep(.9,1.,rings)))
        # Opening of randomly oriented radial weaknesses under core shrinkage.
        jitter = .11*field(z3,dx,dy,3,.88,1.3)+.049*field(z3,dx,dy,2,.28,.34)
        for angle in rng.uniform(-math.pi,math.pi,6):
            along = dx*math.cos(angle)+dy*math.sin(angle)
            across = dy*math.cos(angle)-dx*math.sin(angle)+jitter
            stress = (1-d/(a*rng.uniform(.45,1.18))).clamp(0,1)
            opening = torch.exp(-(across/(.082+.24*stress))**2)
            core_flaws = torch.maximum(core_flaws, km*opening*stress.sqrt()*_smoothstep(-.25,.2,along))

    # Normalize 3D fiber direction vector T(x,y,z)
    tnorm = torch.sqrt(tx * tx + ty * ty + tz * tz + 1e-8)
    Tx, Ty, Tz = tx / tnorm, ty / tnorm, tz / tnorm

    # Map continuous radial distance -> continuous growth age via inverse linear interp on climate radii
    r_eff = (r_base + r_deflect).clamp_min(0.)
    if r_eff.max().item() >= radii[-1]:
        raise ValueError("Saw plane extends beyond grown trunk. Increase age or reduce dimensions.")
    idx = torch.searchsorted(radii_t, r_eff.contiguous()) - 1
    idx = torch.clamp(idx, 0, len(radii) - 2)
    r0 = radii_t[idx]
    r1 = radii_t[idx + 1]
    frac = (r_eff - r0) / torch.clamp(r1 - r0, min=1e-4)
    age = idx.float() + frac
    u = u + .29*field(x3,u,v,28,10,14)
    v = v + .21*field(x3,u,v,33,12,9)
    fine = field(x3,u,v,4.3,.155,.17)
    med = field(x3,u,v,13,.39,.44)
    broad = field(x3,u,v,42,2.2,2.7)
    micro = field(x3,u,v,.345,.145,.15)
    amber = field(x3,u,v,36,11,8)
    phase = (age+.105*amber+.039*broad+.017*med+.009*fine+.012*micro).clamp_min(0)
    # Finite transition at both sides of the dense band. Blend constituent
    # densities across the junction, never the two unrelated growth phases.
    t = phase.frac()
    rise = _smoothstep(spec["late_start"]-.13,.94,t)
    density = strength_t[phase.long().clamp_max(len(radii)-1)]*(.23*t+.71*rise)
    density = density*(1-_smoothstep(.93,1,t))
    density = (density*(1-knot_mask)+branch_density+.18*collar).clamp(0,1.16)
    ducts = _smoothstep(1.65, 2.55, field(x3,u,v,1.35,.16,.19))
    pore_raw = _smoothstep(0.95, 2.15, -fine)
    if recipe.species == "scots_pine":
        pores = ducts * (0.20 + 0.35 * rise)
    elif recipe.species == "sugar_maple":
        # Diffuse-porous fine maple vessels distributed softly across the ring
        pores = pore_raw * (0.55 + 0.45 * (1.0 - rise)) * spec["pore_strength"] * 1.6
    else:
        pores = pore_raw * (0.25 + 0.75 * (1.0 - rise)) * spec["pore_strength"] * 2.4
    # True cylindrical radial medullary ray ribbons (narrow in theta, radiating cleanly outward from pith!)
    # Eliminates cloudy Cartesian blotches on end-grain & produces razor-sharp silvery quarter-sawn oak flecks!
    ray_arc = theta * 38.0
    ray_sheet = field(x3, ray_arc, r_base, 1.8, 0.042, 16.0)
    ray_burst = _smoothstep(-0.25, 1.35, field(x3, ray_arc, r_base, 5.5, 0.18, 22.0))
    ray_fleck = _smoothstep(0.95, 2.05, ray_sheet) * ray_burst * _smoothstep(2.0, 10.0, r_base)
    ray = ray_fleck * 1.55 - 0.08 * (1.0 - ray_fleck)
    # Reorient tracheid sampling onto the inclined branch axis. Mix field
    # values rather than interpolating between unrelated spatial labels.
    fine = torch.lerp(fine,field(z3,branch_x,branch_y,3.7,.14,.18),knot_mask+.4*collar*(1-knot_mask))
    med = torch.lerp(med,field(z3,branch_x,branch_y,9,.57,.48),knot_mask)
    micro = torch.lerp(micro,field(z3,branch_x,branch_y,.49,.13,.14),knot_mask+.65*collar*(1-knot_mask))
    return (density, knot_mask, collar, inclusion, core_flaws, pores, fine, med,
            broad, micro, amber, ray, Tx, Ty, Tz, u, v)


def spalt_field_3d(
    x3: torch.Tensor,
    y3: torch.Tensor,
    z3: torch.Tensor,
    strength: float = 0.85,
    seed: int = 747,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D periodic competing-colony reaction-diffusion PDE for fungal antagonism zone lines & white-rot bleaching.

    Evolves 3 Xylaria/Trametes fungal strains on a (40, 40, 40) periodic GPU lattice with 3x anisotropic
    diffusion along longitudinal wood grain (X) vs radial/tangential (Y, Z) and Lotka-Volterra mutual
    competition inhibition, then trilinearly samples at 3D trunk coordinates `(x3, y3, z3)` for exact
    0.0 mm corner-matched antagonism barriers (`|c_1 - c_2| -> 0`).
    """
    if strength <= 1e-4:
        z = torch.zeros_like(x3)
        return z, z
    device = x3.device
    gen = torch.Generator(device=device).manual_seed(seed + 991)

    G = 40
    # Seed 3 competing fungal inoculation colonies + subtle heterogeneous nutrient conductivity
    zz, yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, G + 1, device=device)[:-1],
        torch.linspace(0.0, 1.0, G + 1, device=device)[:-1],
        torch.linspace(0.0, 1.0, G + 1, device=device)[:-1],
        indexing="ij",
    )
    c = torch.zeros((3, G, G, G), device=device, dtype=torch.float32)
    nutr = (0.75 + 0.50 * torch.rand((G, G, G), generator=gen, device=device)).clamp(0.45, 1.25)
    for _ in range(3):
        nutr = (
            0.40 * nutr
            + 0.10 * (
                torch.roll(nutr, 1, 0) + torch.roll(nutr, -1, 0)
                + torch.roll(nutr, 1, 1) + torch.roll(nutr, -1, 1)
                + torch.roll(nutr, 1, 2) + torch.roll(nutr, -1, 2)
            )
        )
    for sp_i in range(3):
        n_inoc = 4
        for _ in range(n_inoc):
            cx_i = float(torch.rand((), generator=gen, device=device).item())
            cy_i = float(torch.rand((), generator=gen, device=device).item())
            cz_i = float(torch.rand((), generator=gen, device=device).item())
            dx = (xx - cx_i + 0.5).remainder(1.0) - 0.5
            dy = (yy - cy_i + 0.5).remainder(1.0) - 0.5
            dz = (zz - cz_i + 0.5).remainder(1.0) - 0.5
            d2 = (dx * dx) / (0.14 ** 2) + (dy * dy + dz * dz) / (0.09 ** 2)
            c[sp_i] = torch.maximum(c[sp_i], torch.exp(-d2))

    # 35 explicit anisotropic reaction-diffusion Lotka-Volterra steps (3x faster diffusion along X grain!)
    d_x, d_yz = 0.085, 0.028
    for _ in range(35):
        lap_x = torch.roll(c, 1, dims=3) + torch.roll(c, -1, dims=3) - 2.0 * c
        lap_y = torch.roll(c, 1, dims=2) + torch.roll(c, -1, dims=2) - 2.0 * c
        lap_z = torch.roll(c, 1, dims=1) + torch.roll(c, -1, dims=1) - 2.0 * c
        c_sum = c.sum(dim=0, keepdim=True)
        other = c_sum - c
        # Logistic growth with mutual inter-colony antagonism inhibition
        react = 0.24 * c * (nutr[None] - c - 1.35 * other)
        c = (c + d_x * lap_x + d_yz * (lap_y + lap_z) + react).clamp(0.0, 1.25)

    # Periodic wrap-padded trilinear sampling at exact 3D trunk mm coordinates (0.0 mm seam!)
    pad = 1
    c_pad = F.pad(c[None], (pad, pad, pad, pad, pad, pad), mode="circular")
    lx, ly, lz = 320.0, 140.0, 140.0
    ux = ((x3 / lx).remainder(1.0) * float(G) + float(pad)) / float(G + 2 * pad)
    uy = ((y3 / ly).remainder(1.0) * float(G) + float(pad)) / float(G + 2 * pad)
    uz = ((z3 / lz).remainder(1.0) * float(G) + float(pad)) / float(G + 2 * pad)
    grid = torch.stack([ux * 2.0 - 1.0, uy * 2.0 - 1.0, uz * 2.0 - 1.0], dim=-1)[None, None]
    sampled = F.grid_sample(c_pad, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]

    top2, _ = torch.topk(sampled, k=2, dim=0)
    c1, c2 = top2[0], top2[1]
    gap = (c1 - c2).clamp_min(0.0)
    active = torch.sigmoid((c2 - 0.04) * 28.0)
    s = float(min(max(strength, 0.0), 1.0))
    zone_line = (torch.exp(-((gap / (0.055 + 0.035 * s)) ** 2)) * active * (0.78 + 0.22 * s)).clamp(0.0, 1.0)
    bleach_raw = _smoothstep(0.18, 0.72, c1) * (1.0 - 0.92 * zone_line)
    bleach_mask = (bleach_raw * s * 0.78).clamp(0.0, 0.88)
    return zone_line, bleach_mask


def saw_coordinates(recipe, X2, Y2):
    """Map local mm (from left, from center) to trunk mm."""
    z = torch.zeros_like(X2)
    if recipe.cut == "flat":
        xyz = X2,Y2,z+54
    elif recipe.cut == "quarter":
        xyz = X2,z+4,Y2+60
    elif recipe.cut == "rift":
        xyz = X2,36+.707107*Y2,36+.707107*Y2
    else:
        xyz = z+120,X2-recipe.width_mm/2,Y2
    return xyz


def generate_wood_pbr(recipe: WoodRecipe, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(recipe.seed+71)
    rng = np.random.default_rng(recipe.seed+137)
    spec = SPECIES_PRESETS[recipe.species]
    H,W = recipe.res_y, recipe.res_x
    px_per_mm_x, px_per_mm_y = W/recipe.width_mm, H/recipe.height_mm
    Y2,X2 = torch.meshgrid((torch.arange(H,device=device)+.5)/px_per_mm_y-recipe.height_mm/2,
                           (torch.arange(W,device=device)+.5)/px_per_mm_x,indexing="ij")
    xyz = saw_coordinates(recipe,X2,Y2)
    (density,knot_mask,collar,inclusion,core_flaws,pores,f_fine,f_med,f_coarse,
     f_micro,amber,ray_field,Tx,Ty,Tz,u,v) = anatomy(recipe,*xyz)
    tangent, cross, normal, stream = {
        "flat":(Tx,Ty,Tz,u), "quarter":(Tx,Tz,Ty,v-60),
        "rift":(Tx,(Ty+Tz)*.707107,(Ty-Tz)*.707107,(u+v-72)*.707107),
        "end":(Ty,Tz,Tx,v)}[recipe.cut]
    end_grain_angle = normal.abs()
    ray_vis = spec["ray_strength"]*(.4+.6*(1-end_grain_angle))

    # Janka-like local mechanical hardness (latewood & knots ~2.4-3.0x harder than earlywood)
    hardness = 1.0 + 1.55 * density + 1.65 * knot_mask - 0.35 * torch.clamp(pores, 0.0, 1.0)
    porosity = torch.clamp(1.0 - 0.26 * density - 0.31 * knot_mask + 0.45 * pores, 0.12, 1.0)

    # Base linear wood albedo from lignin/extractives chemistry
    ew_col = torch.tensor(spec["earlywood_rgb"], device=device).view(1, 1, 3) ** 2.2
    lw_col = torch.tensor(spec["latewood_rgb"], device=device).view(1, 1, 3) ** 2.2
    kn_col = torch.tensor(spec["knot_rgb"], device=device).view(1, 1, 3) ** 2.2

    lw_mix = torch.clamp(density * 0.88, 0.0, 1.0).unsqueeze(-1)
    base_lin = ew_col * (1.0 - lw_mix) + lw_col * lw_mix
    # Subtle heartwood/sapwood & fiber-bundle chromatic variation + crisp medullary ray fleck sheen
    base_lin = torch.lerp(base_lin, kn_col*(1.46-1.01*density[...,None]),knot_mask[...,None])
    ray_pos = ray_field.clamp_min(0.0)
    fiber_var = .199*f_fine+.151*f_med+.091*f_coarse+.263*f_micro
    fiber_var = fiber_var * (1-.33*knot_mask)
    base_lin = base_lin * torch.exp(fiber_var.clamp(-1, .75)[...,None])
    # Medullary rays catch brighter warm-amber chatoyancy on quarter/rift cuts (zero cloudy grey spots!)
    ray_tint = ew_col * torch.tensor([1.14, 1.08, 0.96], device=device).view(1, 1, 3)
    base_lin = torch.lerp(base_lin, ray_tint, (ray_pos * ray_vis * 0.42).clamp(0.0, 0.48)[..., None])
    warmth = .378*amber+.108*f_coarse+.05*collar
    base_lin = base_lin*torch.exp(-warmth[...,None]*torch.tensor([.48,.95,1.4],device=device))
    # Deepen dark bark-inclusion ring around knots + open ring-porous vessel channels
    bark_incl_col = torch.tensor([0.042, 0.026, 0.015], device=device).view(1, 1, 3)
    base_lin = torch.lerp(base_lin, bark_incl_col, (inclusion * 0.86).clamp(0.0, 0.92)[..., None])
    base_lin = base_lin * (1.0 - 0.68 * pores.clamp(0.0, 1.0))[..., None]

    # Optional 3D volumetric fungal spalting (white-rot bleaching + razor-sharp melanized antagonism zone lines!)
    spalt_zone, spalt_bleach = spalt_field_3d(*xyz, strength=recipe.spalting, seed=recipe.seed)
    if recipe.spalting > 1e-4:
        pale_rot = torch.tensor([0.82, 0.77, 0.64], device=device).view(1, 1, 3) ** 2.2
        melanin_col = torch.tensor([0.032, 0.025, 0.022], device=device).view(1, 1, 3) ** 2.2
        base_lin = torch.lerp(base_lin, pale_rot, (spalt_bleach * (1.0 - 0.65 * knot_mask))[..., None])
        base_lin = torch.lerp(base_lin, melanin_col, (spalt_zone * 0.92)[..., None])

    # 6. Virtual Sawing + Fibre Pull-Out Relief (height in mm) — recessed knot collars & open vessels!
    saw_marks = .006*_gpu_noise_2d(H,W,8,460,gen,device)
    h_mm = saw_marks+(.015*f_fine+.006*f_micro-.052*pores)/hardness-.145*inclusion-.048*knot_mask*core_flaws-.018*spalt_zone

    # 7. Through-thickness moisture diffusion (20mm board, 30% -> 9% MC) & Emergent Stress Checking
    # 1D explicit diffusion, Fourier number below 1/2. Small host vector.
    q = np.full(41,.30)
    q[0] = q[-1] = .09
    for step in range(1490):
        q[1:-1] += .42*(q[2:]+q[:-2]-2*q[1:-1])
        if step == 89:
            early_grad = float(q.mean()-q[0])
    final_mc = float(q.mean())

    # Shrinkage differential: earlywood shrinks differently from latewood -> natural cathedral relief!
    h_mm = h_mm + 0.085 * (0.30 - final_mc) * density

    # Candidate weak rays sample random toughness. Ends unload exponentially
    # inward. Fracture terminates once available tensile stress is exhausted.
    load = early_grad*recipe.drying_checks*2
    checks = core_flaws*min(1.,load/.105)
    wander = .11*_gpu_noise_2d(H,W,32,99,gen,device)+.042*f_micro
    for i in range(8):
        if recipe.cut == "end":
            angle = rng.uniform(-math.pi,math.pi)
            dx,dy = X2-recipe.width_mm/2,Y2
            distance = dx*math.cos(angle)+dy*math.sin(angle)
            across = dy*math.cos(angle)-dx*math.sin(angle)
        else:
            distance = X2 if i%2 else recipe.width_mm-X2
            across = stream-rng.uniform(-.48,.48)*recipe.height_mm
        stress = load*torch.exp(-distance.clamp_min(0)/rng.uniform(18,49))*(1+.55*collar)
        resistance = rng.uniform(.036,.165)+.016*density-.008*f_med
        drive = ((stress-resistance)*14).clamp(0,1)*_smoothstep(-.3,0,distance)
        path = across+wander+.29*torch.tanh(f_coarse)
        checks = torch.maximum(checks,drive.sqrt()*torch.exp(-(path/(.095+.16*drive))**2))
    h_mm = h_mm - .116*checks

    # 8. Compliant-Platen Sanding (16 passes, Archard wear proportional to pressure / hardness)
    for _ in range(16):
        platen_p = torch.clamp((h_mm + 0.065) / 0.07, 0.0, 1.0)
        h_mm = h_mm - (0.00055 * platen_p * 32.0) / hardness
    h_mm = h_mm + 0.0035 * f_fine - 0.014 * pores

    # 9. Porosity-dependent saturating uptake and film pooling
    # End-grain exposure |T.n| multiplies capillary penetration up to 2.8x (real knot-halo darkening!)
    capillary = porosity * (1.0 + 1.85 * end_grain_angle)
    if recipe.finish == "raw":
        uptake = torch.zeros_like(capillary)
        film = torch.zeros_like(capillary)
    else:
        strength_f = 1.0 if recipe.finish == "oiled_varnish" else 1.45
        uptake = (1.0 - torch.exp(-1.15 * strength_f * capillary)) * 0.68
        # Surface film pools slightly in shallow pores & thins over ridges
        local_h = h_mm - _gaussian_blur_2d(h_mm, 5.0)
        film = torch.clamp(0.68 * strength_f - 0.34 * uptake - 2.8 * local_h, 0.0, 1.0) * 0.058
    h_mm = h_mm + film

    # 10. Usage Wear (Traffic Rub) & Directional Scratches (Cutting Through Finish into Bare Wood)
    rub_p = torch.zeros_like(h_mm)
    scratch_mask = torch.zeros_like(h_mm)
    if recipe.wear_level > 0.01:
        # Broad foot/hand wear patch slightly off-center
        rub_p = recipe.wear_level * torch.clamp(
            (1.0 + 0.14 * f_med) * torch.exp(-(((X2 - recipe.width_mm * 0.38) / (recipe.width_mm * 0.28)) ** 2
                                               + ((Y2 - recipe.height_mm * 0.08) / (recipe.height_mm * 0.24)) ** 2)),
            0.0, 1.0,
        )
        rub_loss = torch.minimum(film, 0.0006 * rub_p * 48.0 / 0.62)
        film = film - rub_loss
        h_mm = h_mm - rub_loss - torch.clamp(0.0006 * rub_p * 48.0 / hardness - rub_loss * 0.62 / hardness, min=0.0)

        # Sharp directional tool/grit scratches
        n_scratches = int(4 + 14 * recipe.wear_level)
        for _ in range(n_scratches):
            sx0 = float(rng.uniform(10.0, recipe.width_mm - 25.0))
            sy0 = float(rng.uniform(-0.42 * recipe.height_mm, 0.42 * recipe.height_mm))
            slen = float(rng.uniform(5.0, 40.0))
            ang = float(rng.uniform(-0.45, 0.45))
            t_s = ((X2 - sx0) * math.cos(ang) + (Y2 - sy0) * math.sin(ang)) / slen
            perp = -(X2 - sx0) * math.sin(ang) + (Y2 - sy0) * math.cos(ang) - 0.45 * torch.sin(t_s * 3.8)
            width_s = float(rng.uniform(0.055, 0.155))
            load_s = torch.exp(-((perp / width_s) ** 2)) * torch.sqrt(torch.clamp(4.0 * t_s * (1.0 - t_s), 0.0, 1.0))
            depth_s = float(rng.uniform(0.008, 0.032)) * recipe.wear_level
            loss_f = torch.minimum(film, load_s * depth_s * 1.4)
            film = film - loss_f
            gouge = torch.clamp(load_s * depth_s / hardness, min=0.0)
            # Small raised displaced-fiber burr right beside the scratch groove
            burr = torch.exp(-(((torch.abs(perp) - width_s * 1.35) / (width_s * 0.55)) ** 2)) * torch.sqrt(torch.clamp(4.0 * t_s * (1.0 - t_s), 0.0, 1.0)) * depth_s * 0.16
            h_mm = h_mm - loss_f - gouge + burr
            scratch_mask = torch.maximum(scratch_mask, torch.clamp(load_s * 1.2, 0.0, 1.0))

    # 11. Optical Beer-Lambert Stain + Finish + Crevice Dust & Roughness
    cover = torch.clamp(film / 0.028, 0.0, 1.0)
    sigma_rgb = torch.tensor(spec["stain_sigma"], device=device).view(1, 1, 3)
    stain_trans = torch.exp(-sigma_rgb * (uptake * (0.88 + 0.12 * cover)).unsqueeze(-1))
    albedo_lin = base_lin * stain_trans
    # Scratches expose fresher, slightly brighter un-oxidized wood fibers
    albedo_lin = albedo_lin * (1.0 - 0.026 * scratch_mask.unsqueeze(-1)) + (base_lin * 1.08) * (0.026 * scratch_mask.unsqueeze(-1))
    # Darken inside deep drying checks
    albedo_lin = albedo_lin * (1.0 - 0.82 * checks.unsqueeze(-1))

    # Micro-crevice dust accumulation (only settles in real concave troughs & checks!)
    h_smooth = _gaussian_blur_2d(h_mm, 3.5)
    concavity = torch.clamp((h_smooth - h_mm) * 14.0, 0.0, 1.0)
    dust = torch.clamp(concavity * (0.35 + 0.35 * torch.clamp(f_micro, 0.0, 1.0)) * (0.35 + 0.65 * recipe.wear_level), 0.0, 0.85)
    dust_col = torch.tensor([0.075, 0.055, 0.036], device=device).view(1, 1, 3)
    albedo_lin = albedo_lin * (1.0 - 0.29 * dust.unsqueeze(-1)) + dust_col * (0.29 * dust.unsqueeze(-1))

    # Fresh torn cell walls and retained pale sanding dust on crack margins.
    wall = (_gaussian_blur_2d(checks, .28*px_per_mm_x)*knot_mask*(1-checks)*
            (1+.66*f_micro+.41*f_med)).clamp(0,.75)
    wall *= .87 if recipe.species == "scots_pine" else .34
    albedo_lin = torch.lerp(albedo_lin,torch.tensor([.31,.168,.059],device=device),wall[...,None])

    # Physically grounded roughness: varnish smooth (0.24-0.32), medullary ray chatoyancy sheen, bare earlywood rougher
    bare_rough = 0.60 - 0.14 * density - 0.11 * (ray_pos * ray_vis).clamp(0.0, 0.8) + 0.04 * f_micro
    coat_rough = 0.29 - 0.05 * rub_p - 0.04 * (ray_pos * ray_vis).clamp(0.0, 0.8) + 0.025 * f_micro
    roughness = bare_rough * (1.0 - cover) + coat_rough * cover
    roughness = torch.clamp(
        roughness + 0.22 * scratch_mask + 0.24 * dust + 0.64 * checks.sqrt() + 0.54 * pores.sqrt()
        + 0.18 * inclusion + 0.16 * spalt_bleach + 0.12 * spalt_zone,
        0.12, 0.96,
    )

    # 12. Normals (OpenGL +Y up), Multi-Scale AO & Anisotropy/Fiber-Tangent Map
    dh_dy, dh_dx = torch.gradient(h_mm)
    gx = dh_dx * px_per_mm_x
    gy = dh_dy * px_per_mm_y
    inv_len = torch.rsqrt(gx * gx + gy * gy + 1.0)
    # OpenGL convention: +X right, +Y up (invert image-row dy!), +Z out
    nx = -gx * inv_len
    ny = gy * inv_len
    nz = inv_len
    normal_gl = 0.5 + 0.5 * torch.stack([nx, ny, nz], dim=-1)

    ao_fine = torch.exp(-torch.clamp((_gaussian_blur_2d(h_mm, 2.5) - h_mm) * 9.5, min=0.0))
    ao_med  = torch.exp(-torch.clamp((_gaussian_blur_2d(h_mm, 10.0) - h_mm) * 5.0, min=0.0))
    ao = torch.clamp(ao_fine * ao_med * (1.0 - 0.65 * checks) * (1.0 - 0.25 * pores), 0.15, 1.0)

    # Fiber tangent angle in [0, 1] + anisotropy strength (Principled anisotropic specular)
    aniso_angle = (torch.atan2(-cross, tangent) / (2.0 * math.pi) + 0.5) % 1.0
    aniso_strength = torch.clamp((1.0 - end_grain_angle) * (1.0 - 0.7 * knot_mask) * (0.45 + 0.35 * density), 0.0, 0.85)
    aniso_rgb = torch.stack([aniso_angle, aniso_strength, end_grain_angle], dim=-1)

    # Normalize height to [0, 1] while recording exact mm range in metadata
    h_min = float(h_mm.min().item())
    h_max = float(h_mm.max().item())
    h_norm = (h_mm - h_min) / max(h_max - h_min, 1e-5)

    # Export full PBR pack
    save_maps(out_dir, albedo_lin, normal_gl, roughness, h_norm, ao, aniso_rgb)
    elapsed = time.perf_counter() - t0
    meta = {
        "recipe": asdict(recipe),
        "device": str(device),
        "elapsed_sec": round(elapsed, 3),
        "height_mm_range": [round(h_min, 4), round(h_max, 4)],
        "final_moisture_mc": round(final_mc, 4),
        "early_moisture_grad": round(early_grad, 4),
        "knot_fraction": round(float(knot_mask.mean().item()), 4),
        "check_fraction": round(float(checks.mean().item()), 4),
        "mean_roughness": round(float(roughness.mean().item()), 4),
        "mean_end_grain": round(float(end_grain_angle.mean().item()), 4),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


@dataclass
class WoodHygroMechanicsResult:
    """3D orthotropic wood seasoning result (Fickian moisture diffusion + cylindrical shrinkage + cupping/checking)."""

    moisture_3d: np.ndarray          # (nz, ny, nx) final moisture content field [fraction, e.g. 0.08..0.30]
    strain_radial: np.ndarray        # (nz, ny, nx) radial shrinkage strain
    strain_tangential: np.ndarray    # (nz, ny, nx) tangential shrinkage strain (~2x radial!)
    tensile_stress_mpa: np.ndarray   # (nz, ny, nx) internal drying residual stress [MPa]
    cup_deflection_mm: np.ndarray    # (ny, nx) out-of-plane cupping/warping displacement [mm]
    end_check_risk: np.ndarray       # (ny, nx) end-grain & surface checking initiation field [0..1]
    mean_mc_final: float
    max_cup_mm: float
    end_vs_core_mc_diff: float


def solve_orthotropic_wood_hygromechanics_3d(
    width_mm: float = 240.0,
    height_mm: float = 120.0,
    thickness_mm: float = 24.0,
    *,
    init_mc: float = 0.30,
    ambient_emc: float = 0.09,
    pith_offset_z_mm: float = 54.0,
    beta_tangential: float = 0.082,
    beta_radial: float = 0.041,
    beta_longitudinal: float = 0.002,
    nx: int = 48,
    ny: int = 24,
    nz: int = 12,
    steps: int = 80,
    device: str | torch.device | None = None,
) -> WoodHygroMechanicsResult:
    """Solve 3D orthotropic Fickian moisture diffusion, cylindrical R/T/L shrinkage & physical board cupping on GPU.

    Implements genuine wood-science transport & mechanics:
      1. Orthotropic moisture diffusivity `D_L : D_R : D_T = 10 : 1.4 : 1.0` (end-grain dries ~10x faster than faces!)
      2. Convective Robin surface evaporation boundary condition toward ambient equilibrium moisture content (`ambient_emc`).
      3. Cylindrical growth-ring tangent/radial frame around `(y=0, z=-pith_offset_z_mm)` where tangential shrinkage
         (`beta_T ~ 2 * beta_R`) bends flat-sawn boards away from the pith (classic concave bark-side cupping!).
      4. Differential drying gradient `(MC_core - MC_surface)` produces tensile case-hardening / end-check stress!
    """
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        dx = float(width_mm) / max(nx - 1, 1)
        dy = float(height_mm) / max(ny - 1, 1)
        dz = float(thickness_mm) / max(nz - 1, 1)

        # Physical diffusivities in mm^2/hr (longitudinal ~ 10x transverse!)
        D_L = 4.2
        D_T = 0.42
        D_R = 0.58
        # Stability-safe Courant step for explicit 3D orthotropic stencil
        dt = 0.42 / (2.0 * (D_L / (dx * dx) + D_T / (dy * dy) + D_R / (dz * dz)))

        mc = torch.full((nz, ny, nx), float(init_mc), device=dev, dtype=torch.float32)
        emc = float(ambient_emc)
        h_conv = 0.35  # surface convective mass-transfer relaxation factor

        peak_surface_grad = torch.zeros((nz, ny, nx), device=dev, dtype=torch.float32)
        for _ in range(max(10, int(steps))):
            # 3D orthotropic Fickian diffusion with zero-flux interior pad + convective Robin boundary faces
            mp = F.pad(mc[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
            d2x = (mp[1:-1, 1:-1, 2:] - 2.0 * mc + mp[1:-1, 1:-1, :-2]) / (dx * dx)
            d2y = (mp[1:-1, 2:, 1:-1] - 2.0 * mc + mp[1:-1, :-2, 1:-1]) / (dy * dy)
            d2z = (mp[2:, 1:-1, 1:-1] - 2.0 * mc + mp[:-2, 1:-1, 1:-1]) / (dz * dz)
            mc = mc + dt * (D_L * d2x + D_T * d2y + D_R * d2z)
            # Convective moisture loss on all 6 exposed board faces (ends + broad faces + edges)
            mc[0, :, :] = mc[0, :, :] - h_conv * (mc[0, :, :] - emc)
            mc[-1, :, :] = mc[-1, :, :] - h_conv * (mc[-1, :, :] - emc)
            mc[:, 0, :] = mc[:, 0, :] - h_conv * (mc[:, 0, :] - emc)
            mc[:, -1, :] = mc[:, -1, :] - h_conv * (mc[:, -1, :] - emc)
            mc[:, :, 0] = mc[:, :, 0] - min(0.85, h_conv * 1.9) * (mc[:, :, 0] - emc)
            mc[:, :, -1] = mc[:, :, -1] - min(0.85, h_conv * 1.9) * (mc[:, :, -1] - emc)
            mc = mc.clamp(emc, float(init_mc))
            # Track peak differential moisture tension (core minus local MC)
            core_mc = mc.mean(dim=0, keepdim=True)
            peak_surface_grad = torch.maximum(peak_surface_grad, (core_mc - mc).clamp_min(0.0))

        # Cylindrical shrinkage relative to fiber saturation point (FSP = 0.28)
        fsp = 0.28
        dmc = (torch.clamp(torch.tensor(init_mc, device=dev), max=fsp) - mc.clamp(max=fsp)).clamp_min(0.0)
        eps_R = dmc * (float(beta_radial) / fsp)
        eps_T = dmc * (float(beta_tangential) / fsp)

        # Board coordinates relative to trunk pith at (y=0, z=-pith_offset_z_mm)
        zs = torch.linspace(-0.5 * thickness_mm, 0.5 * thickness_mm, nz, device=dev, dtype=torch.float32)
        ys = torch.linspace(-0.5 * height_mm, 0.5 * height_mm, ny, device=dev, dtype=torch.float32)
        xs = torch.linspace(0.0, width_mm, nx, device=dev, dtype=torch.float32)
        ZZ, YY, XX = torch.meshgrid(zs, ys, xs, indexing="ij")
        z_pith = ZZ + float(pith_offset_z_mm)
        theta = torch.atan2(YY, z_pith.clamp_min(4.0))
        cos2 = torch.cos(theta) ** 2
        sin2 = torch.sin(theta) ** 2
        # Cross-width (Y) shrinkage strain varies through board thickness Z -> net bending moment -> cupping!
        eps_y = eps_T * cos2 + eps_R * sin2
        # Bending curvature kappa_y = -(12 / t^3) * integral(z * eps_y dz)
        z_norm = ZZ / max(0.5 * thickness_mm, 1.0)
        kappa_y = -(3.0 / max(0.5 * thickness_mm, 1.0)) * (z_norm * eps_y).mean(dim=0)  # (ny, nx) [1/mm]
        # Integrate transverse curvature twice across width Y (zero at center Y=0) -> cupping deflection [mm]
        cup_mm = 0.5 * kappa_y * (YY[0] ** 2)

        # Orthotropic transverse tensile stress (E_T ~ 850 MPa) from constrained differential drying gradient
        E_T_mpa = 850.0
        stress_mpa = E_T_mpa * (peak_surface_grad * (float(beta_tangential) / fsp))
        # End-check initiation risk peaks where surface tensile stress exceeds transverse wood strength (~3.5 MPa)
        surf_stress = torch.maximum(stress_mpa[0], stress_mpa[-1])
        end_prox = torch.exp(-torch.minimum(XX[0], width_mm - XX[0]) / 22.0)
        end_check_risk = torch.sigmoid(((surf_stress * (1.0 + 0.85 * end_prox)) - 3.2) * 1.4).clamp(0.0, 1.0)

        mc_np = mc.cpu().numpy().astype(np.float32)
        end_mc = float(0.5 * (mc_np[:, :, 0].mean() + mc_np[:, :, -1].mean()))
        core_mid_mc = float(mc_np[nz // 2, ny // 2, nx // 2])
        cup_np = cup_mm.cpu().numpy().astype(np.float32)

    return WoodHygroMechanicsResult(
        moisture_3d=mc_np,
        strain_radial=eps_R.cpu().numpy().astype(np.float32),
        strain_tangential=eps_T.cpu().numpy().astype(np.float32),
        tensile_stress_mpa=stress_mpa.cpu().numpy().astype(np.float32),
        cup_deflection_mm=cup_np,
        end_check_risk=end_check_risk.cpu().numpy().astype(np.float32),
        mean_mc_final=round(float(mc_np.mean()), 5),
        max_cup_mm=round(float(np.abs(cup_np).max()), 4),
        end_vs_core_mc_diff=round(float(core_mid_mc - end_mc), 5),
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "out" / "pine_flat"
    info = generate_wood_pbr(WoodRecipe(), out)
    print(json.dumps(info, indent=2))
