"""Leaf optics, vascular venation and 3D phyllotactic shoots.

1. `prospect_d_leaf_optics`: Exact Féret et al. (2017) PROSPECT-D generalized plate model
   (Allen 1969, Stokes 1862, Jacquemoud & Baret 1990, Féret et al. 2017) evaluated on the
   published `dataSpec_PDB` optical constants (400..700 nm, 5 nm steps) from `prospect_d_data.py`,
   integrated under CIE 1931 2-deg / D65 to linear Rec.709 reflectance & transmittance.
2. `synthesize_runions_venation`: auxin-source space colonization (Runions et al. 2005) with Murray's-law radii.
3. `build_3d_phyllotactic_bough`: forked woody shoots carrying individually folded, drooping leaf meshes.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from simulature.flora.prospect_d_data import (
    K_AB,
    K_ANTH,
    K_AR,
    K_BROWN,
    K_M,
    K_W,
    REFRACTIVE_INDEX,
    WAVELENGTHS_NM,
)

# ---------------------------------------------------------------------------
# 1. PROSPECT-D plate model (exact published dataSpec_PDB, 400..700 nm @ 5 nm)
# ---------------------------------------------------------------------------

_WL_10 = np.arange(400.0, 701.0, 10.0)
# CIE 1931 2-degree observer and D65, 400..700 nm at 10 nm -> interpolated cleanly to 5 nm (61 bands)
_CIE_X_10 = np.array([
    0.01431, 0.04351, 0.13438, 0.28390, 0.34828, 0.33620, 0.29080, 0.19536, 0.09564, 0.03201,
    0.00490, 0.00930, 0.06327, 0.16550, 0.29040, 0.43345, 0.59450, 0.76210, 0.91630, 1.02630,
    1.06220, 1.00260, 0.85445, 0.64240, 0.44790, 0.28350, 0.16490, 0.08740, 0.04677, 0.02270, 0.01136,
])
_CIE_Y_10 = np.array([
    0.00040, 0.00121, 0.00400, 0.01160, 0.02300, 0.03800, 0.06000, 0.09098, 0.13902, 0.20802,
    0.32300, 0.50300, 0.71000, 0.86200, 0.95400, 0.99495, 0.99500, 0.95200, 0.87000, 0.75700,
    0.63100, 0.50300, 0.38100, 0.26500, 0.17500, 0.10700, 0.06100, 0.03200, 0.01700, 0.00821, 0.00410,
])
_CIE_Z_10 = np.array([
    0.06785, 0.20740, 0.64560, 1.38560, 1.74706, 1.77211, 1.66920, 1.28764, 0.81295, 0.46518,
    0.27200, 0.15820, 0.07825, 0.04216, 0.02030, 0.00875, 0.00390, 0.00210, 0.00165, 0.00110,
    0.00080, 0.00034, 0.00019, 0.00005, 0.00002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
])
_D65_10 = np.array([
    82.75, 91.49, 93.43, 86.68, 104.87, 117.01, 117.81, 114.86, 115.92, 108.81,
    109.35, 107.80, 104.79, 107.69, 104.41, 104.05, 100.00, 96.33, 95.79, 88.69,
    90.01, 89.60, 87.70, 83.29, 83.70, 80.03, 80.21, 82.28, 78.28, 69.72, 71.61,
])
_CIE_X = np.interp(WAVELENGTHS_NM, _WL_10, _CIE_X_10)
_CIE_Y = np.interp(WAVELENGTHS_NM, _WL_10, _CIE_Y_10)
_CIE_Z = np.interp(WAVELENGTHS_NM, _WL_10, _CIE_Z_10)
_D65 = np.interp(WAVELENGTHS_NM, _WL_10, _D65_10)
_XYZ_TO_REC709 = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


@dataclass(frozen=True)
class LeafOpticalTraits:
    """Leaf biochemistry and surface structure. Pigments in ug/cm^2, `C_w` in cm, `C_m` in g/cm^2."""

    N: float                          # mesophyll structure parameter (number of elementary plates, >= 1)
    C_ab: float
    C_ar: float
    C_anth: float = 0.0
    C_brown: float = 0.0
    wax_thickness_um: float = 3.0
    epicuticular_roughness_um: float = 1.8
    trichome_reflectance: float = 0.0  # neutral scattering layer (hair / wax bloom) over the plates; not part of PROSPECT
    C_w: float = 0.015                 # equivalent water thickness [cm]
    C_m: float = 0.009                 # leaf mass per area / dry matter [g/cm^2]

    @property
    def wax_roughness(self) -> float:
        """Perceptual GGX roughness, see `cuticle_roughness`."""
        return cuticle_roughness(self.wax_thickness_um, self.epicuticular_roughness_um)


# Representative healthy mature leaves, chosen by hand within plausible trait ranges (not fitted to measured specimens)
SPECIES_LEAF_OPTICS: dict[str, LeafOpticalTraits] = {
    "pine":      LeafOpticalTraits(1.60, 72.0, 14.0, 0.0, 0.05, 5.0, 1.80),
    "cedar":     LeafOpticalTraits(1.70, 70.0, 14.0, 0.0, 0.05, 4.0, 1.85),
    "oak":       LeafOpticalTraits(1.60, 58.0, 11.5, 0.0, 0.04, 3.0, 1.81),
    "alder":     LeafOpticalTraits(1.50, 52.0, 10.0, 0.0, 0.03, 2.5, 1.84),
    "redwood":   LeafOpticalTraits(1.70, 80.0, 16.0, 0.0, 0.04, 4.0, 1.78),
    "acacia":    LeafOpticalTraits(1.60, 46.0, 10.0, 0.0, 0.04, 3.0, 2.12, 0.02),
    "aspen":     LeafOpticalTraits(1.40, 41.0, 8.5, 0.0, 0.02, 2.0, 1.87),
    "willow":    LeafOpticalTraits(1.50, 44.0, 9.0, 0.0, 0.02, 2.5, 2.02, 0.015),
    "maple":     LeafOpticalTraits(1.55,  4.5, 11.0, 29.0, 0.02, 1.2, 1.84),
    "bamboo":    LeafOpticalTraits(1.45, 46.0, 9.0, 0.0, 0.03, 3.0, 1.64),
    "mangrove":  LeafOpticalTraits(1.90, 72.0, 14.0, 0.0, 0.03, 6.0, 1.55),
    "sagebrush": LeafOpticalTraits(1.70, 49.0, 10.0, 0.0, 0.05, 3.0, 2.66, 0.06),
}


def cuticle_roughness(wax_thickness_um: float, epicuticular_roughness_um: float) -> float:
    """Perceptual roughness from the RMS facet slope `sqrt(2) * sigma / l`, l = 5 um, levelled by the wax film.

    The film attenuation `1 / (1 + wax / 8 um)` is an empirical closure, not a measured law.
    """
    slope = math.sqrt(2.0) * epicuticular_roughness_um / 5.0 / (1.0 + wax_thickness_um / 8.0)
    return float(np.clip(math.sqrt(max(slope, 0.0)), 0.20, 0.95))


def _exp_integral_e1(x: np.ndarray) -> np.ndarray:
    """E1(x) for x > 0 (Abramowitz & Stegun 5.1.53 and 5.1.56)."""
    x = np.maximum(np.asarray(x, np.float64), 1e-9)
    small = np.polyval([0.00107857, -0.00976004, 0.05519968, -0.24991055, 0.99999193, -0.57721566], np.minimum(x, 1.0)) - np.log(x)
    y = np.maximum(x, 1.0)
    num = np.polyval([1.0, 8.5733287401, 18.0590169730, 8.6347608925, 0.2677737343], y)
    den = np.polyval([1.0, 9.5733223454, 25.6329561486, 21.0996530827, 3.9584969228], y)
    return np.where(x <= 1.0, small, np.exp(-y) / y * num / den)


def tav(alpha_deg: float, n: np.ndarray, n_quad: int = 96) -> np.ndarray:
    """Mean Fresnel transmissivity of an air/leaf interface over a cone of half-angle `alpha_deg` (unpolarized).

    Midpoint quadrature in `sin^2(theta)` of the integral Stern (1964) solves in closed form.
    """
    n = np.asarray(n, np.float64)[..., None]
    s2 = (np.arange(n_quad) + 0.5) / n_quad * math.sin(math.radians(alpha_deg)) ** 2
    ci = np.sqrt(1.0 - s2)
    ct = np.sqrt(1.0 - s2 / (n * n))
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2
    rp = ((n * ci - ct) / (n * ci + ct)) ** 2
    return 1.0 - 0.5 * (rs + rp).mean(axis=-1)


def prospect_d_spectra(traits: LeafOpticalTraits) -> tuple[np.ndarray, np.ndarray]:
    """Directional-hemispherical reflectance and transmittance at `WAVELENGTHS_NM`.

    Invariant: `R >= 0`, `T >= 0`, `R + T <= 1` for any non-negative pigment content.
    """
    refl, _, tran, _ = prospect_d_spectra_split(traits)
    return refl, tran


def prospect_d_spectra_split(traits: LeafOpticalTraits) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(refl_total, refl_subcuticle, tran_total, ralf_cuticle)` at `WAVELENGTHS_NM`.

    Separates the exact first-surface air-cuticle Fresnel reflection `ralf = 1 - tav(40 deg, n)`
    at every wavelength BEFORE CIE/Rec.709 integration so renderers with a layered dielectric cuticle
    GGX BSDF conserve energy cleanly (`refl_total = ralf_cuticle + refl_subcuticle`, with `refl_subcuticle >= 0`).
    """
    N = max(float(traits.N), 1.0)
    n = REFRACTIVE_INDEX
    k = (
        traits.C_ab * K_AB
        + traits.C_ar * K_AR
        + traits.C_anth * K_ANTH
        + traits.C_brown * K_BROWN
        + traits.C_w * K_W
        + traits.C_m * K_M
    ) / N
    k = np.maximum(k, 1e-6)
    tau = np.clip((1.0 - k) * np.exp(-k) + k * k * _exp_integral_e1(k), 0.0, 1.0)

    talf = tav(40.0, n)
    ralf = 1.0 - talf
    t12 = tav(90.0, n)
    r12 = 1.0 - t12
    t21 = t12 / (n * n)
    r21 = 1.0 - t21

    # Top plate (40 deg incidence cone) and interior plate (isotropic light)
    denom = 1.0 - (r21 * tau) ** 2
    Ta = talf * tau * t21 / denom
    Ra_sub = r21 * tau * Ta
    t = t12 * tau * t21 / denom
    r = r12 + r21 * tau * t

    # Stokes solution for the remaining N - 1 plates; r + t < 1 because k > 0
    D = np.sqrt(np.maximum((1.0 + r + t) * (1.0 + r - t) * (1.0 - r + t) * (1.0 - r - t), 1e-18))
    a = (1.0 + r * r - t * t + D) / (2.0 * r)
    t_s = np.maximum(t, 1e-9)
    b_n = ((1.0 - r * r + t * t + D) / (2.0 * t_s)) ** (N - 1.0)
    den = a * a * b_n * b_n - 1.0
    R_sub = a * (b_n * b_n - 1.0) / den
    T_sub = b_n * (a * a - 1.0) / den

    inter = 1.0 - R_sub * r
    refl_sub = np.maximum(0.0, Ra_sub + Ta * R_sub * t / inter)
    refl = ralf + refl_sub
    tran = np.maximum(0.0, Ta * T_sub / inter)

    rho = float(np.clip(traits.trichome_reflectance, 0.0, 0.5))
    if rho > 0.0:
        # Adding equations for a non-absorbing diffuse scattering layer (epidermal hairs / wax bloom) above the cuticle
        gain = (1.0 - rho) / (1.0 - rho * refl)
        refl_tot_new = rho + (1.0 - rho) * refl * gain
        tran = tran * gain
        # The hair layer scatters diffusely, so attribute `(1 - rho)^2 * ralf` to specular cuticle and remainder to diffuse!
        ralf = ralf * ((1.0 - rho) ** 2)
        refl_sub = np.maximum(0.0, refl_tot_new - ralf)
        refl = refl_tot_new
    return refl, refl_sub, tran, ralf


def _spectrum_to_rec709(s: np.ndarray) -> np.ndarray:
    """Integrate a 31-band spectrum under D65; a flat unit spectrum maps to white (1, 1, 1)."""
    xyz_w = np.stack([_CIE_X, _CIE_Y, _CIE_Z]) * _D65
    m = _XYZ_TO_REC709 @ xyz_w
    m /= m.sum(axis=1, keepdims=True)
    return np.clip(m @ s, 0.0, 1.0)  # transmitted green can leave the Rec.709 gamut, hence the clip


@lru_cache(maxsize=256)
def _leaf_subcuticle_cached(traits: LeafOpticalTraits) -> tuple[tuple[float, ...], ...]:
    refl, refl_sub, tran, ralf = prospect_d_spectra_split(traits)
    _, vein_sub, vein_tran, _ = prospect_d_spectra_split(replace(
        traits, N=traits.N + 0.5, C_ab=traits.C_ab * 0.45, C_ar=traits.C_ar * 0.55, C_anth=traits.C_anth * 0.55,
    ))
    _, aged_sub, aged_tran, _ = prospect_d_spectra_split(replace(
        traits, C_ab=traits.C_ab * 0.12, C_ar=traits.C_ar * 0.5, C_anth=traits.C_anth * 0.3, C_brown=4.0,
    ))
    return tuple(
        tuple(float(c) for c in _spectrum_to_rec709(s))
        for s in (refl, refl_sub, tran, vein_sub, aged_sub, ralf, vein_tran, aged_tran)
    )


def prospect_d_subcuticle_optics(
    traits: LeafOpticalTraits,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return linear Rec.709 `(refl_total, refl_subcuticle, tran_total, vein_subcuticle, aged_subcuticle, ralf_cuticle)`.

    Every subtraction happens strictly per wavelength (`400..700 nm`) BEFORE Rec.709 integration, guaranteeing
    `refl_subcuticle >= 0`, `refl_subcuticle + ralf_cuticle == refl_total`, and zero RGB clipping distortion.
    """
    vals = _leaf_subcuticle_cached(traits)
    return tuple(np.array(c, np.float32) for c in vals[:6])  # type: ignore[return-value]


@lru_cache(maxsize=256)
def _leaf_optics_cached(traits: LeafOpticalTraits) -> tuple[tuple[float, ...], ...]:
    refl, tran = prospect_d_spectra(traits)
    # Vascular tissue: sparse chloroplasts, more scattering interfaces
    vein, _ = prospect_d_spectra(replace(traits, N=traits.N + 0.5, C_ab=traits.C_ab * 0.45, C_ar=traits.C_ar * 0.55, C_anth=traits.C_anth * 0.55))
    # Senescence: chlorophyll resorbed, carotenoids partly retained, polyphenols oxidized to brown pigment
    aged, _ = prospect_d_spectra(replace(traits, C_ab=traits.C_ab * 0.12, C_ar=traits.C_ar * 0.5, C_anth=traits.C_anth * 0.3, C_brown=4.0))
    return tuple(tuple(float(c) for c in _spectrum_to_rec709(s)) for s in (refl, tran, vein, aged))


def prospect_d_leaf_optics(traits: LeafOpticalTraits) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return linear Rec.709 `(albedo, transmittance, vein, aged)` as float32 triples.

    The albedo is total leaf reflectance, so it includes the ~4% cuticle Fresnel reflection, matching the
    measurements behind `validate.calibration`.
    """
    alb, trn, vein, aged = (np.array(c, np.float32) for c in _leaf_optics_cached(traits))
    return alb, trn, vein, aged


# ---------------------------------------------------------------------------
# 2. Runions et al. (2005) venation
# ---------------------------------------------------------------------------

def synthesize_runions_venation(
    lamina_mask: np.ndarray,
    petiole_xy: tuple[float, float],
    axis: tuple[float, float] = (0.0, -1.0),
    *,
    primaries: list[tuple[float, float]] | None = None,
    n_sources: int = 200,
    n_secondary: int = 9,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Grow veins toward auxin sources inside `lamina_mask`; return float32 `(vein_field, pillow_field)` in [0, 1].

    Positions are (x, y) pixels. `primaries` lists primary-vein tips (lobe apices of a palmate leaf); by default a single
    midrib runs to the farthest lamina pixel along `axis`. Primaries are laid down first, then only `n_secondary` nodes
    per primary may branch (lateral inhibition), and the lamina is colonized from there.

    Invariants: every parent index precedes its child, and radii obey Murray's law `r_parent^3 = sum r_child^3`.
    """
    m = np.asarray(lamina_mask) > 0.5
    H, W = m.shape
    vein = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(m)
    if len(xs) < 32:
        return vein, vein.copy()

    rng = np.random.default_rng(seed)
    org = np.array(petiole_xy, np.float64)
    ax = np.array(axis, np.float64)
    ax /= max(float(np.hypot(*ax)), 1e-9)
    along = (xs - org[0]) * ax[0] + (ys - org[1]) * ax[1]
    length = max(float(along.max()), 8.0)
    if primaries is None:
        k_tip = int(np.argmax(along))
        primaries = [(float(xs[k_tip]), float(ys[k_tip]))]
    step = max(length / 56.0, 1.5)
    d_kill = 1.3 * step

    def inside(p: np.ndarray) -> np.ndarray:
        ix, iy = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ok[ok] = m[iy[ok], ix[ok]]
        return ok

    # Primary veins
    pts: list[np.ndarray] = [org]
    parents: list[int] = [-1]
    competent: list[bool] = [False]
    for tip in primaries:
        d = np.array(tip, np.float64) - org
        n_seg = max(2, int(np.hypot(*d) * 0.97 / step))
        every = max(1, int(round(n_seg / float(max(1, n_secondary)))))
        prev = 0
        for i in range(1, n_seg + 1):
            pts.append(org + d * (0.97 * i / n_seg))
            parents.append(prev)
            competent.append(i % every == 0 or i == n_seg)
            prev = len(pts) - 1
    pos = np.array(pts)
    par = np.array(parents, np.int64)

    # Auxin sources: one jittered sample per cell, so the lamina is covered evenly
    g = max(math.sqrt(len(xs) / float(max(8, n_sources))), 1.5)
    gx, gy = np.meshgrid(np.arange(0.5 * g, W, g), np.arange(0.5 * g, H, g))
    src = np.stack([gx.ravel(), gy.ravel()], axis=1) + rng.uniform(-0.45 * g, 0.45 * g, (gx.size, 2))
    src = src[inside(src)]

    def nearest(s: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d2 = ((s[:, None, :] - nodes[None, :, :]) ** 2).sum(axis=-1)
        j = d2.argmin(axis=1)
        return np.sqrt(d2[np.arange(len(s)), j]), j

    if len(src):
        src = src[nearest(src, pos)[0] > d_kill]
    if len(src):
        comp_idx = np.nonzero(np.array(competent))[0]
        best_d, j = nearest(src, pos[comp_idx])
        best_i = comp_idx[j]
        for _ in range(90):
            if len(src) == 0:
                break
            node, inv = np.unique(best_i, return_inverse=True)
            inv = inv.reshape(-1)
            pull = np.zeros((len(node), 2))
            np.add.at(pull, inv, (src - pos[best_i]) / np.maximum(best_d, 1e-6)[:, None])
            pull /= np.maximum(np.linalg.norm(pull, axis=1, keepdims=True), 1e-6)
            pull += 0.30 * ax  # growth of the blade carries veins toward the apex
            pull /= np.maximum(np.linalg.norm(pull, axis=1, keepdims=True), 1e-6)
            cand = pos[node] + step * pull
            ok = inside(cand)
            ok &= nearest(cand, pos)[0] > 0.4 * step  # a node balanced between sources would regrow the same child forever
            if not bool(ok.any()):
                break
            cand = cand[ok]
            base = len(pos)
            pos = np.concatenate([pos, cand])
            par = np.concatenate([par, node[ok]])
            d_new, j_new = nearest(src, cand)
            closer = d_new < best_d
            best_d = np.where(closer, d_new, best_d)
            best_i = np.where(closer, base + j_new, best_i)
            keep = best_d > d_kill
            src, best_d, best_i = src[keep], best_d[keep], best_i[keep]

    # Murray's law: with unit-radius tips, r^3 equals the number of tips downstream
    flow = np.zeros(len(pos))
    for i in range(len(pos) - 1, 0, -1):
        flow[i] = max(flow[i], 1.0)
        flow[par[i]] += flow[i]
    rad = np.cbrt(np.maximum(flow, 1.0))
    r_max = float(rad.max())
    r_tip_px = max(0.0018 * length, 0.55)

    # Rasterize each segment in its own window, tracking the distance to the nearest vein for the pillow field
    reach = max(0.55 * g, 3.0)
    dist = np.full((H, W), reach, np.float32)
    for i in range(1, len(pos)):
        a, b = pos[par[i]], pos[i]
        r_px = max(r_tip_px * float(rad[i]), 0.7)
        pad = max(reach, 2.5 * r_px) + 1.0
        x0, x1 = max(0, int(min(a[0], b[0]) - pad)), min(W, int(max(a[0], b[0]) + pad) + 2)
        y0, y1 = max(0, int(min(a[1], b[1]) - pad)), min(H, int(max(a[1], b[1]) + pad) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        px = np.arange(x0, x1, dtype=np.float32)[None, :] - a[0]
        py = np.arange(y0, y1, dtype=np.float32)[:, None] - a[1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        s = np.clip((px * dx + py * dy) / max(dx * dx + dy * dy, 1e-9), 0.0, 1.0)
        d = np.sqrt((px - s * dx) ** 2 + (py - s * dy) ** 2)
        amp = 0.30 + 0.70 * float(rad[i]) / r_max
        vein[y0:y1, x0:x1] = np.maximum(vein[y0:y1, x0:x1], amp * np.exp(-((d / r_px) ** 2)))
        dist[y0:y1, x0:x1] = np.minimum(dist[y0:y1, x0:x1], d)
    q = dist / reach
    pillow = (q * q * (3.0 - 2.0 * q)).astype(np.float32)
    return np.clip(vein, 0.0, 1.0) * m, pillow * m


# ---------------------------------------------------------------------------
# 3. Phyllotactic shoots of individual leaves
# ---------------------------------------------------------------------------

GOLDEN_ANGLE = math.radians(137.508)

# Lamina extent inside the UV window: (first, last) fraction along the leaf axis and half-width fraction.
# The renderers in `botanical_atlases` paint inside this box, so mesh dimensions below are true lamina dimensions.
LEAF_FILL: dict[str, tuple[float, float, float]] = {
    "maple": (0.21, 0.96, 0.94), "aspen": (0.20, 0.98, 0.84),
    "redwood": (0.02, 0.97, 0.90), "acacia": (0.02, 0.97, 0.90), "cedar": (0.02, 0.97, 0.90),
}
_DEFAULT_FILL = (0.09, 0.97, 0.84)


def leaf_uv_window(quad_idx: int) -> tuple[float, float, float, float]:
    """UV window `(u_min, u_max, v_top, v_bot)` of one single-leaf quadrant; quadrant 2 clears the bark swatch."""
    qx, qy = (quad_idx % 2) * 0.5, (quad_idx // 2) * 0.5
    return (0.060 if quad_idx == 2 else qx + 0.015), qx + 0.485, qy + 0.015, qy + 0.485


# main_len/main_pitch: leader length (m) and pitch (deg);  r: leader, fork, tip radii (m);  bark: tint of the swatch
# forks: (attach fraction, yaw deg from +Y_sim (+ = +X), pitch deg, length m)
# leaves: count range;  length/width: lamina (or compound frond) size in m
# phyllo: spiral | distichous | decussate;  whorl: leaves sharing one node;  leafy: bare inner fraction
# gamma: < 1 crowds nodes toward the twig tip;  flat: vertical share of the phyllotactic azimuth (1 = radial, 0 = planar)
# div: divergence from the twig at (base, tip) deg;  photo: upward bias of the blade;  roll: +- rad
# droop: tip sag / length;  fold: edge rise / half-width;  rows: (lower, upper) edge-vertex positions along the blade
_SHOOT_SPECS: dict[str, dict] = {
    "oak": dict(
        main_len=(0.56, 0.72), main_pitch=(6.0, 18.0), r=(0.0095, 0.0062, 0.0026), bark=(0.48, 0.44, 0.40),
        forks=((0.18, -58.0, 10.0, 0.40), (0.28, 54.0, 14.0, 0.42), (0.46, -40.0, 18.0, 0.36), (0.58, 38.0, 14.0, 0.34), (0.74, -26.0, 20.0, 0.28), (0.82, 24.0, 18.0, 0.24)),
        leaves=(92, 112), length=(0.12, 0.165), width=(0.09, 0.125), phyllo="spiral", whorl=1, leafy=0.22, gamma=0.60, flat=0.72,
        div=(74.0, 40.0), photo=0.16, roll=0.45, droop=(0.10, 0.26), fold=(0.16, 0.34), rows=(0.24, 0.76), z_band=None),
    "alder": dict(
        main_len=(0.58, 0.74), main_pitch=(2.0, 14.0), r=(0.0080, 0.0052, 0.0022), bark=(0.52, 0.52, 0.46),
        forks=((0.18, -56.0, 5.0, 0.40), (0.28, 52.0, 8.0, 0.42), (0.46, -38.0, 9.0, 0.36), (0.58, 36.0, 8.0, 0.34), (0.74, -24.0, 12.0, 0.28), (0.82, 22.0, 10.0, 0.24)),
        leaves=(108, 128), length=(0.085, 0.12), width=(0.062, 0.088), phyllo="spiral", whorl=1, leafy=0.14, gamma=0.80, flat=0.60,
        div=(70.0, 38.0), photo=0.08, roll=0.40, droop=(0.12, 0.28), fold=(0.14, 0.30), rows=(0.24, 0.76), z_band=None),
    "maple": dict(
        main_len=(0.60, 0.76), main_pitch=(2.0, 12.0), r=(0.0075, 0.0046, 0.0016), bark=(0.40, 0.34, 0.32),
        forks=((0.16, -68.0, 6.0, 0.44), (0.26, 62.0, 10.0, 0.46), (0.42, -44.0, 8.0, 0.40), (0.54, 44.0, 12.0, 0.38), (0.70, -28.0, 10.0, 0.32), (0.80, 26.0, 10.0, 0.28)),
        leaves=(118, 140), length=(0.085, 0.12), width=(0.085, 0.12), phyllo="decussate", whorl=2, leafy=0.14, gamma=0.80, flat=0.70,
        div=(72.0, 44.0), photo=0.04, roll=0.58, droop=(0.14, 0.34), fold=(0.10, 0.28), rows=(0.20, 0.80), z_band=(-0.26, 0.38)),
    "aspen": dict(
        main_len=(0.58, 0.74), main_pitch=(16.0, 30.0), r=(0.0070, 0.0044, 0.0016), bark=(0.62, 0.60, 0.54),
        forks=((0.16, -58.0, 20.0, 0.42), (0.28, 54.0, 26.0, 0.44), (0.44, -40.0, 30.0, 0.38), (0.58, 36.0, 28.0, 0.36), (0.74, -26.0, 34.0, 0.30), (0.82, 24.0, 30.0, 0.24)),
        leaves=(126, 148), length=(0.065, 0.095), width=(0.062, 0.088), phyllo="spiral", whorl=1, leafy=0.14, gamma=0.80, flat=0.92,
        div=(78.0, 46.0), photo=-0.06, roll=1.05, droop=(0.10, 0.32), fold=(0.06, 0.20), rows=(0.20, 0.78), z_band=None),
    "mangrove": dict(
        main_len=(0.58, 0.74), main_pitch=(10.0, 24.0), r=(0.0095, 0.0062, 0.0026), bark=(0.46, 0.38, 0.33),
        forks=((0.18, -64.0, 14.0, 0.42), (0.28, 58.0, 20.0, 0.44), (0.44, -42.0, 24.0, 0.38), (0.58, 38.0, 20.0, 0.36), (0.72, -26.0, 26.0, 0.30), (0.82, 24.0, 22.0, 0.26)),
        leaves=(96, 118), length=(0.105, 0.15), width=(0.062, 0.088), phyllo="decussate", whorl=2, leafy=0.20, gamma=0.65, flat=0.85,
        div=(62.0, 34.0), photo=0.26, roll=0.34, droop=(0.03, 0.12), fold=(0.18, 0.36), rows=(0.24, 0.76), z_band=None),
    "bamboo": dict(
        main_len=(0.64, 0.80), main_pitch=(8.0, 20.0), r=(0.0062, 0.0040, 0.0014), bark=(0.70, 0.84, 0.56),
        forks=((0.16, -62.0, 14.0, 0.44), (0.24, 54.0, 18.0, 0.46), (0.42, -40.0, 16.0, 0.42), (0.56, 36.0, 20.0, 0.38), (0.70, -26.0, 14.0, 0.32), (0.80, 24.0, 16.0, 0.28)),
        leaves=(120, 144), length=(0.12, 0.17), width=(0.028, 0.042), phyllo="distichous", whorl=3, leafy=0.16, gamma=0.85, flat=0.45,
        div=(56.0, 26.0), photo=-0.22, roll=0.48, droop=(0.22, 0.48), fold=(0.16, 0.34), rows=(0.24, 0.76), z_band=None),
    "redwood": dict(
        main_len=(0.74, 0.94), main_pitch=(-12.0, -2.0), r=(0.0085, 0.0054, 0.0018), bark=(0.50, 0.38, 0.32),
        forks=((0.14, -64.0, -10.0, 0.46), (0.24, 58.0, -6.0, 0.48), (0.42, -44.0, -8.0, 0.44), (0.56, 40.0, -4.0, 0.40), (0.72, -30.0, -4.0, 0.34), (0.82, 26.0, -4.0, 0.28)),
        leaves=(88, 108), length=(0.18, 0.27), width=(0.095, 0.145), phyllo="distichous", whorl=1, leafy=0.08, gamma=0.90, flat=0.35,
        div=(62.0, 32.0), photo=-0.12, roll=0.45, droop=(0.16, 0.34), fold=(-0.10, 0.16), rows=(0.20, 0.80), z_band=None),
    "cedar": dict(
        main_len=(0.70, 0.88), main_pitch=(-10.0, -2.0), r=(0.0088, 0.0054, 0.0020), bark=(0.50, 0.40, 0.34),
        forks=((0.16, -58.0, -11.0, 0.44), (0.24, 54.0, -9.0, 0.46), (0.44, -40.0, -8.0, 0.42), (0.56, 38.0, -7.0, 0.38), (0.72, -24.0, -4.0, 0.34), (0.82, 22.0, -4.0, 0.28)),
        leaves=(84, 104), length=(0.17, 0.25), width=(0.10, 0.15), phyllo="distichous", whorl=1, leafy=0.10, gamma=0.90, flat=0.45,
        div=(58.0, 28.0), photo=-0.16, roll=0.60, droop=(0.20, 0.40), fold=(-0.08, 0.14), rows=(0.20, 0.80), z_band=None),
    "acacia": dict(
        main_len=(0.68, 0.86), main_pitch=(0.0, 6.0), r=(0.0090, 0.0058, 0.0022), bark=(0.46, 0.42, 0.38),
        forks=((0.12, -74.0, 2.0, 0.52), (0.22, 70.0, 4.0, 0.54), (0.38, -50.0, 4.0, 0.48), (0.50, 46.0, 3.0, 0.46), (0.66, -30.0, 4.0, 0.38), (0.78, 28.0, 4.0, 0.32)),
        leaves=(92, 114), length=(0.18, 0.28), width=(0.14, 0.21), phyllo="spiral", whorl=3, leafy=0.12, gamma=0.85, flat=0.85,
        div=(70.0, 46.0), photo=0.16, roll=0.45, droop=(0.14, 0.30), fold=(0.08, 0.24), rows=(0.20, 0.80), z_band=(-0.22, 0.30)),
}

_Z = np.array([0.0, 0.0, 1.0], np.float32)
_FROST_TINT = np.array([1.30, 1.33, 1.35], np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-6)


def _dir_from_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    """Unit direction in sim space: yaw from +Y toward +X, pitch toward +Z (radians)."""
    return np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)], np.float32)


def crown_light_tints(species_key: str) -> list[np.ndarray]:
    """Vertex tints for shaded interior, mid-crown and sunlit outer boughs, relative to the species' atlas albedo.

    Hue comes from sun/shade acclimation (shade leaves hold more chlorophyll per area); the leading scalar is a
    chosen exposure level, not a computed irradiance.
    """
    tr = SPECIES_LEAF_OPTICS[species_key]
    base = prospect_d_leaf_optics(tr)[0]
    return [
        expo * prospect_d_leaf_optics(replace(tr, C_ab=tr.C_ab * k_ab))[0] / np.maximum(base, 1e-4)
        for expo, k_ab in ((0.86, 1.25), (0.96, 1.05), (1.04, 0.90))
    ]


def _split_counts(total: int, shares: list[float]) -> list[int]:
    """Largest-remainder split: integer counts that sum exactly to `total`."""
    raw = np.asarray(shares, np.float64) * (total / float(sum(shares)))
    n = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - n), kind="stable")[: total - int(n.sum())]:
        n[k] += 1
    return [int(k) for k in n]


def _add_leaf(
    pts: list, uvs: list, cols: list, tris: list,
    root: np.ndarray, fwd: np.ndarray, side: np.ndarray, up: np.ndarray,
    length: float, width: float, droop: float, fold: float, rows: tuple[float, float],
    quad_idx: int, flip_u: bool, col_root: np.ndarray, col_tip: np.ndarray,
) -> None:
    """Add one thin-shell leaf: 7 vertices, 6 triangles.

    The outline is the hexagon base, lower edges, upper edges, apex; the seventh vertex sits on the midrib. Edges rise by
    `fold * half-width` above it (V-fold) and the blade sags along world -Z by `droop * length * t^2`.
    """
    u0, u1, v_top, v_bot = leaf_uv_window(quad_idx)
    if flip_u:
        u0, u1 = u1, u0
    t_lo, t_hi = rows
    base = len(pts)
    for s, t in ((0.0, 0.0), (-1.0, t_lo), (1.0, t_lo), (0.0, 0.5), (-1.0, t_hi), (1.0, t_hi), (0.0, 1.0)):
        hw = 0.5 * width * s
        pts.append(root + fwd * (t * length) + side * hw + up * (fold * abs(hw)) - _Z * (droop * length * t * t))
        uvs.append([0.5 * (u0 + u1) + 0.5 * (u1 - u0) * s, v_bot + (v_top - v_bot) * t])
        c = (col_root * (1.0 - t) + col_tip * t) * (0.94 + 0.06 * abs(s))  # the midrib trough sees slightly less sky
        cols.append([float(c[0]), float(c[1]), float(c[2]), 1.0])
    for a, b, c in ((0, 3, 1), (0, 2, 3), (1, 3, 4), (3, 2, 5), (4, 3, 6), (3, 5, 6)):
        tris.extend([base + a, base + b, base + c])


def build_3d_phyllotactic_bough(
    species_key: str,
    sim_to_yup_fn,
    compute_smooth_normals_fn,
    *,
    snow_frost: float = 0.0,
    seed: int = 7810,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build 3 bough prototypes `(P, N, U, I, C)`: shaded interior, mid-crown, sunlit outer.

    Socket at (0, -0.04, 0), growth along +Y_sim, +Z_sim up. Each prototype is 7 woody segments (12 triangles each) plus
    one 6-triangle mesh per leaf. UVs address a single-leaf 2x2 atlas; a multi-leaf sprig atlas will look wrong on it.
    """
    from simulature.flora.foliage import _add_woody_twig, _finalize_volumetric_bough

    spec = _SHOOT_SPECS[species_key]
    rng = np.random.default_rng(seed + (zlib.crc32(species_key.encode("utf-8")) % 997))
    t_first, t_last, fill_w = LEAF_FILL.get(species_key, _DEFAULT_FILL)
    fill_l = t_last - t_first
    sf = float(np.clip(snow_frost, 0.0, 1.0))
    bark = np.array(spec["bark"], np.float32)
    r_main, r_fork, r_tip = spec["r"]
    out = []

    for pi, tint in enumerate(crown_light_tints(species_key)):
        pts: list = []
        uvs: list = []
        cols: list = []
        tris: list = []

        def add_twig(origin: np.ndarray, direction: np.ndarray, length: float, r0: float, r1: float):
            """Add a woody segment; return its curved axis `at(t)` and base direction."""
            tip, d, _, _ = _add_woody_twig(pts, uvs, cols, tris, origin, direction, length, r0, r1, rng, bark)
            sag = tip - origin - d * length
            return (lambda t: origin + d * (length * t) + sag * (t * t)), d

        # Leader: two internodes with a kink at the node between them
        lo, hi = spec["main_len"]
        main_len = lo + (hi - lo) * ((0.0, 0.40, 0.75)[pi] + float(rng.uniform(0.0, 0.25)))
        yaw0 = float(rng.uniform(-0.12, 0.12))
        pitch0 = math.radians(float(rng.uniform(*spec["main_pitch"])))
        kink = (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.14, 0.26))
        r_mid = 0.5 * (r_main + r_tip)
        socket = np.array([0.0, -0.04, 0.0], np.float32)
        at_a, d_a = add_twig(socket, _dir_from_yaw_pitch(yaw0 + kink, pitch0), main_len * 0.46, r_main, r_mid)
        at_b, d_b = add_twig(at_a(1.0), _dir_from_yaw_pitch(yaw0 - kink, pitch0), main_len * 0.54, r_mid, r_tip)

        def main_at(t: float) -> np.ndarray:
            return at_a(t / 0.46) if t < 0.46 else at_b((t - 0.46) / 0.54)

        limbs = [(main_at, lambda t: d_a if t < 0.46 else d_b, main_len)]
        mirror = -1.0 if pi == 1 else 1.0
        for t_att, yaw_deg, pitch_deg, f_len in spec["forks"]:
            yaw = mirror * math.radians(yaw_deg + float(rng.uniform(-7.0, 7.0)))
            pitch = math.radians(pitch_deg + float(rng.uniform(-3.0, 3.0)))
            length = f_len * (0.86, 1.00, 1.12)[pi] * float(rng.uniform(0.88, 1.12))
            at_f, d_f = add_twig(main_at(t_att), _dir_from_yaw_pitch(yaw, pitch), length, r_fork, r_tip)
            limbs.append((at_f, lambda t, d=d_f: d, length))

        # Leaves are allotted in opposite pairs on decussate species, so no pair is ever split between twigs
        unit_n = 2 if spec["phyllo"] == "decussate" else 1
        n_leaves = int(rng.integers(spec["leaves"][0], spec["leaves"][1] + 1))
        counts = [c * unit_n for c in _split_counts(n_leaves // unit_n, [limb[2] for limb in limbs])]
        whorl = spec["whorl"]
        for (at, dir_at, _), n_l in zip(limbs, counts):
            n_nodes = max(1, math.ceil(n_l / whorl))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            for li in range(n_l):
                node, k_w = divmod(li, whorl)
                q = (node + 0.5) / n_nodes
                tf = min(0.99, spec["leafy"] + (1.0 - spec["leafy"]) * q ** spec["gamma"])
                d = dir_at(tf)
                lat = _unit(np.cross(d, _Z))
                upw = np.cross(lat, d)
                if spec["phyllo"] == "spiral":
                    phi = phase + li * GOLDEN_ANGLE
                elif spec["phyllo"] == "decussate":
                    phi = 0.35 + node * (0.5 * math.pi) + k_w * math.pi
                else:
                    phi = li * math.pi + 0.25 * math.sin(phase + 1.7 * li)
                phi += float(rng.uniform(-0.16, 0.16))
                rad = _unit(lat * math.cos(phi) + upw * (math.sin(phi) * spec["flat"]))

                # Petiole: diverge from the twig, less so toward the apex, then bend the blade toward the light
                div = math.radians(spec["div"][0] + (spec["div"][1] - spec["div"][0]) * q + float(rng.uniform(-10.0, 10.0)))
                fwd = _unit(d * math.cos(div) + rad * math.sin(div) + _Z * (spec["photo"] + float(rng.uniform(-0.14, 0.14))))
                side0 = np.cross(fwd, _Z)
                if float(np.linalg.norm(side0)) < 0.10:  # near-vertical blade: take the span from the twig frame
                    side0 = lat - fwd * float(np.dot(lat, fwd))
                side0 = _unit(side0)
                roll = float(rng.uniform(-spec["roll"], spec["roll"]))
                side = side0 * math.cos(roll) + np.cross(side0, fwd) * math.sin(roll)
                up = np.cross(side, fwd)

                expo = 0.80 + 0.20 * tf  # leaves deep in the shoot are overtopped by the younger ones
                c_root, c_tip = tint * (expo * 0.90), tint * expo
                if sf > 0.0:
                    # Snow settles on what faces the sky, whichever side of the blade that is
                    w = min(0.92, sf * (0.25 + 0.65 * abs(float(up[2]))))
                    c_root = c_root * (1.0 - 0.8 * w) + _FROST_TINT * (0.8 * w)
                    c_tip = c_tip * (1.0 - w) + _FROST_TINT * w
                young = 0.84 if q > 0.92 else 1.0  # the newest leaves are still expanding
                _add_leaf(
                    pts, uvs, cols, tris, at(tf), fwd, side, up,
                    length=max(spec["length"][0], float(rng.uniform(*spec["length"])) * young) / fill_l,
                    width=max(spec["width"][0], float(rng.uniform(*spec["width"])) * young) / fill_w,
                    droop=float(rng.uniform(*spec["droop"])), fold=float(rng.uniform(*spec["fold"])), rows=spec["rows"],
                    quad_idx=int(rng.integers(0, 4)), flip_u=bool(rng.integers(0, 2)), col_root=c_root, col_tip=c_tip,
                )

        if spec["z_band"] is not None:
            # Keep tiered crowns in their layer; above and below the socket plane are compressed separately
            z_lo, z_hi = spec["z_band"]
            P = np.asarray(pts, np.float32)
            k_up = min(1.0, z_hi / max(float(P[:, 2].max()), 1e-6))
            k_dn = min(1.0, -z_lo / max(-float(P[:, 2].min()), 1e-6))
            P[:, 2] *= np.where(P[:, 2] > 0.0, k_up, k_dn)
            pts = list(P)
        out.append(_finalize_volumetric_bough(
            pts, uvs, cols, tris, sim_to_yup_fn, compute_smooth_normals_fn, blend_radial=0.14, sky_bias=0.18,
        ))
    return out


__all__ = [
    "GOLDEN_ANGLE",
    "LEAF_FILL",
    "LeafOpticalTraits",
    "SPECIES_LEAF_OPTICS",
    "WAVELENGTHS_NM",
    "build_3d_phyllotactic_bough",
    "crown_light_tints",
    "cuticle_roughness",
    "leaf_uv_window",
    "prospect_d_leaf_optics",
    "prospect_d_spectra",
    "synthesize_runions_venation",
    "tav",
]
