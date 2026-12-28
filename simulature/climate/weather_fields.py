"""Coupled GPU Continuum Climate, Wind, Hydraulic Runoff & Surface Weathering Solver.

Simulates mesoscale environmental forcing over arbitrary terrain heightfields & canopy
cover on CUDA:
  1. 3D divergence-free wind over terrain and through canopies (ridge speed-up, lee wakes, windbreaks)
  2. Sky view factor, cast shadows and one-bounce terrain radiosity
  3. Multi-step hydraulic rainfall runoff accumulation & standing-water pooling
  4. Surface-energy-balance snowpack with melt-refreeze, sublimation and rain-on-snow
  5. Multi-year coupled surface weathering (moisture retention, moss colonization,
     coastal salt-spray deposition, solar UV bleaching, hydraulic erosion delta)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ClimateConfig:
    wind_dir_deg: float = 245.0       # prevailing WSW wind (degrees clockwise from +Y)
    wind_speed_ms: float = 6.5        # free-stream 10m wind speed (m/s)
    annual_precip_mm: float = 920.0   # annual precipitation (mm/yr)
    coastal_salinity: float = 0.0     # 0=inland mountain, 1=oceanfront Del Playa spray
    mean_temp_c: float = 11.5         # mean annual temperature (C)
    years: float = 40.0               # weathering / erosion integration horizon
    cell_size_m: float = 0.5          # physical grid spacing (meters/pixel)
    sun_dir_yup: tuple[float, float, float] = (0.0, 0.707, 0.707)  # towards the sun; +z is +row (south)


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.2:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    c = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (c / sigma) ** 2)
    k = k / k.sum()
    t = x[None, None]
    t = F.conv2d(F.pad(t, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return t[0, 0]


def _central_gradient(H: torch.Tensor, dx: float) -> tuple[torch.Tensor, torch.Tensor]:
    """`(dH/dcol, dH/drow)` by central differences with replicated borders."""
    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    return (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * dx), (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * dx)


# ---------------------------------------------------------------------------
# 3D terrain-following canopy wind
# ---------------------------------------------------------------------------

class _TerrainFlowGrid:
    """Staggered grid in `(x, y, S)` with `z = H + S * J`, `J = 1 - (H - H_min) / D`, periodic in x and y.

    Velocities are Cartesian `(u, v, w)` on the x-, y- and S-faces. `div` is the exact finite-volume flux divergence of a
    cell per unit plan area, `adj` its transpose. `project` returns the field closest to its input in kinetic energy that
    has zero `div`: `u = u* - M^-1 D^T p` with `D M^-1 D^T p = D u*`. The operator is symmetric positive semi-definite for
    any slope; conjugate gradients solve it, preconditioned by its constant-coefficient part, which an FFT (x, y) and an
    eigenbasis (S) invert directly.
    """

    def __init__(self, H: torch.Tensor, dx: float, depth: float, nz: int):
        dev = H.device
        self.dx, self.D, self.nz = dx, depth, nz
        h1 = min(1.2, depth / 30.0)
        lo, hi = 1.0 + 1e-6, 4.0
        for _ in range(60):  # geometric stretching: h1 (r^nz - 1) / (r - 1) = D
            r = 0.5 * (lo + hi)
            lo, hi = (r, hi) if h1 * (r**nz - 1.0) / (r - 1.0) < depth else (lo, r)
        self.h1, self.r = h1, r
        k = torch.arange(nz + 1, device=dev, dtype=torch.float32)
        self.s_e = self.level(k)
        self.s_c = self.level(k[:-1] + 0.5)
        self.h = (self.s_e[1:] - self.s_e[:-1])[:, None, None]
        self.h_f = 0.5 * (self.h[1:] + self.h[:-1])
        self.J = 1.0 - (H - H.min()) / depth
        self.Jx, self.Jy = 0.5 * (self.J + self.J.roll(1, 1)), 0.5 * (self.J + self.J.roll(1, 0))
        fade = (1.0 - self.s_e[1:-1] / depth)[:, None, None]
        self.gx, self.gy = (H.roll(-1, 1) - H.roll(1, 1)) / (2.0 * dx), (H.roll(-1, 0) - H.roll(1, 0)) / (2.0 * dx)
        self.ax, self.ay = self.gx * fade, self.gy * fade  # slope of the interior S-faces
        ny, nx = H.shape
        jm = float(self.J.mean())
        c = 1.0 / (jm * self.h_f[:, 0, 0])
        A = torch.zeros((nz, nz), device=dev)
        i = torch.arange(nz - 1, device=dev)
        A[i, i] += c
        A[i + 1, i + 1] += c
        A[i, i + 1] -= c
        A[i + 1, i] -= c
        self.hs = self.h[:, 0, 0].rsqrt()
        lam, self.Q = torch.linalg.eigh(self.hs[:, None] * A * self.hs[None])
        kx = 2.0 - 2.0 * torch.cos(2.0 * math.pi * torch.fft.rfftfreq(nx, device=dev))
        ky = 2.0 - 2.0 * torch.cos(2.0 * math.pi * torch.fft.fftfreq(ny, device=dev))
        den = jm * (kx[None, None] + ky[None, :, None]) / dx**2 + lam.clamp_min(0.0)[:, None, None]
        self.inv = torch.where(den > 1e-7, 1.0 / den.clamp_min(1e-7), torch.zeros_like(den))

    def level(self, k: torch.Tensor) -> torch.Tensor:
        return self.h1 * (self.r**k - 1.0) / (self.r - 1.0)

    def index(self, s: torch.Tensor) -> torch.Tensor:
        """Fractional layer-centre index of the coordinate `S`."""
        return torch.log1p(s.clamp_min(0.0) * (self.r - 1.0) / self.h1) / math.log(self.r) - 0.5

    def contravariant_w(self, u: torch.Tensor, v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ub, vb = u + u.roll(-1, 2), v + v.roll(-1, 1)
        return w - 0.25 * (self.ax * (ub[1:] + ub[:-1]) + self.ay * (vb[1:] + vb[:-1]))

    def div(self, u: torch.Tensor, v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        U, V = self.Jx * self.h * u, self.Jy * self.h * v
        W = F.pad(self.contravariant_w(u, v, w), (0, 0, 0, 0, 1, 1))  # no flow through the ground or the lid
        return (U.roll(-1, 2) - U + V.roll(-1, 1) - V) / self.dx + W[1:] - W[:-1]

    def grad(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`M^-1 D^T p` with `M` the mass of each face's control volume."""
        q = p[:-1] - p[1:]
        qa, qb = F.pad(0.25 * self.ax * q, (0, 0, 0, 0, 1, 1)), F.pad(0.25 * self.ay * q, (0, 0, 0, 0, 1, 1))
        qa, qb = qa[1:] + qa[:-1], qb[1:] + qb[:-1]
        du = (p.roll(1, 2) - p) / self.dx - (qa + qa.roll(1, 2)) / (self.Jx * self.h)
        dv = (p.roll(1, 1) - p) / self.dx - (qb + qb.roll(1, 1)) / (self.Jy * self.h)
        return du, dv, q / (self.J * self.h_f)

    def precondition(self, r: torch.Tensor) -> torch.Tensor:
        y = torch.fft.rfft2(torch.tensordot(self.Q.T, self.hs[:, None, None] * r, dims=1)) * self.inv
        return self.hs[:, None, None] * torch.tensordot(self.Q, torch.fft.irfft2(y, s=r.shape[1:]), dims=1)

    def project(self, u, v, w, p, iters: int):
        def mean_free(t):
            return t - t.mean()

        r = mean_free(self.div(u, v, w) - self.div(*self.grad(p)))
        z = self.precondition(r)
        d, rz = z, (r * z).sum()
        for _ in range(iters):
            Ad = self.div(*self.grad(d))
            a = rz / (d * Ad).sum().clamp_min(1e-30)
            p, r = p + a * d, mean_free(r - a * Ad)
            z = self.precondition(r)
            rz_new = (r * z).sum()
            d, rz = z + rz_new / rz.clamp_min(1e-30) * d, rz_new
        gu, gv, gw = self.grad(p)
        return gu, gv, gw, mean_free(p)


@torch.no_grad()
def solve_3d_canopy_wind_gpu(
    H: np.ndarray | torch.Tensor,
    dx: float,
    wind_dir: float,
    wind_speed_ms: float,
    canopy_lai: np.ndarray | torch.Tensor | None = None,
    nz: int = 12,
    *,
    canopy_height_m: np.ndarray | torch.Tensor | float = 12.0,
    steps: int = 40,
    sim_n: int = 72,
    sample_agl_m: float = 6.0,
    z0_m: float = 0.05,
    drag_coeff: float = 0.20,
    init: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """3D incompressible wind over terrain and through canopies, marched to a quasi-steady state.

    Solves `du/dt + (u . grad) u = -grad p + d/dz(K du/dz) - C_d LAD |u| u`, `div u = 0` on `nz` stretched
    terrain-following layers: semi-Lagrangian advection, mixing-length turbulence, a log-law ground stress and leaf drag
    from `canopy_lai` spread over the upper three quarters of `canopy_height_m`. The terrain is embedded in a fringe that
    relaxes to the undisturbed log profile (`wind_speed_ms` at 10 m), so wakes leave the domain instead of re-entering.

    `wind_dir` follows `ClimateConfig` (degrees clockwise from +row; the direction the air moves to). Returns fields on the
    input grid: `wind_x`, `wind_y` `sample_agl_m` above the ground, scaled to equivalent 10 m wind (flat bare ground gives
    exactly `wind_speed_ms`), `wind_w`, the lowest-layer `wind_surface_x/y`, `speed_ratio` and `recirculation` (1 where the
    lowest layer blows against the free stream); plus `divergence_max` (largest |div u| in units of U/dx) and `state` for
    warm-starting a later call through `init`.

    Limits: the horizontal grid is at most `sim_n` cells, smaller eddies are parameterised; the flow is a time-marched mean
    field, not a turbulence-resolving one, and is neutrally stratified.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H_t = torch.as_tensor(H, dtype=torch.float32, device=device)
    ny, nx = H_t.shape
    speed = max(float(wind_speed_ms), 0.05)
    dc = max(dx, dx * max(ny, nx) / float(sim_n))
    cy, cx = max(8, round(ny * dx / dc)), max(8, round(nx * dx / dc))
    pad = 12

    def coarse(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t[None, None], size=(cy, cx), mode="area")[0, 0]

    Hc = _gauss_blur(coarse(H_t), 0.7)
    Hp = F.pad(Hc[None, None], (pad,) * 4, mode="replicate")[0, 0]
    ry = (torch.arange(cy + 2 * pad, device=device) - (cy + 2 * pad - 1) / 2.0).abs() - (cy - 1) / 2.0
    rx = (torch.arange(cx + 2 * pad, device=device) - (cx + 2 * pad - 1) / 2.0).abs() - (cx - 1) / 2.0
    fr = (torch.maximum(ry[:, None], rx[None]) / pad).clamp(0.0, 1.0)
    edge = torch.cat([Hc[0], Hc[-1], Hc[:, 0], Hc[:, -1]]).mean()
    Hp = torch.lerp(Hp, edge.expand_as(Hp), fr * fr * (3.0 - 2.0 * fr))
    fringe = ((fr - 0.35) / 0.65).clamp(0.0, 1.0) ** 2

    relief = float(Hp.max() - Hp.min())
    depth = max(5.0 * relief, 0.6 * dx * max(ny, nx))
    g = _TerrainFlowGrid(Hp, dc, depth, nz)
    z0 = min(z0_m, g.h1 / 8.0)
    z_c = g.s_c[:, None, None] * g.J  # height above ground

    def log_profile(z):
        return speed * torch.log1p(torch.as_tensor(z, device=device) / z0) / math.log1p(10.0 / z0)

    a0 = math.radians(wind_dir)
    ex, ey = math.sin(a0), math.cos(a0)
    u_in = log_profile(z_c)

    sigma = torch.zeros_like(z_c)  # C_d * leaf area density (1/m)
    if canopy_lai is not None:
        lai = coarse(torch.as_tensor(canopy_lai, dtype=torch.float32, device=device).clamp_min(0.0))
        hc = canopy_height_m if torch.is_tensor(canopy_height_m) or isinstance(canopy_height_m, np.ndarray) else torch.full_like(H_t, float(canopy_height_m))
        hc = coarse(torch.as_tensor(hc, dtype=torch.float32, device=device)).clamp_min(0.5)
        lai, hc = (F.pad(t[None, None], (pad,) * 4, mode="replicate")[0, 0] for t in (lai, hc))
        lo, hi = g.s_e[:-1, None, None] * g.J, g.s_e[1:, None, None] * g.J
        overlap = (torch.minimum(hi, hc) - torch.maximum(lo, 0.25 * hc)).clamp_min(0.0)
        sigma = drag_coeff * lai * overlap / (0.75 * hc) / (hi - lo) * (1.0 - fr)

    if init is not None and init["u"].shape == z_c.shape:
        u, v, w, p = (init[k] for k in ("u", "v", "w", "p"))
    else:
        u, v, w, p = u_in * ex, u_in * ey, torch.zeros_like(z_c), torch.zeros_like(z_c)

    gy, gx = torch.meshgrid(torch.arange(cy + 2 * pad, device=device, dtype=torch.float32), torch.arange(cx + 2 * pad, device=device, dtype=torch.float32), indexing="ij")
    scale = torch.tensor([gx.shape[1] - 1, gx.shape[0] - 1, nz - 1], device=device, dtype=torch.float32) / 2.0
    dt = 1.6 * dc / speed
    z_f = g.s_e[1:-1, None, None] * g.J
    ell = 0.4 * z_f / (1.0 + 0.4 * z_f / (0.08 * depth))
    dz_f = g.h_f * g.J
    cd_ground = (0.4 / math.log1p(0.5 * g.h1 / z0)) ** 2

    def stress(q: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
        """Velocity change of one step by vertical mixing; `nu` = K dt / dz at the interior S-faces."""
        flux = F.pad(nu * (q[1:] - q[:-1]), (0, 0, 0, 0, 1, 1))
        return (flux[1:] - flux[:-1]) / (g.h * g.J)

    def mixing(shear: torch.Tensor) -> torch.Tensor:
        nu = (ell**2 * shear / dz_f).clamp_min(0.02)
        return torch.minimum(nu * dt / dz_f, 0.4 * torch.minimum(g.h[1:], g.h[:-1]) * g.J)

    # Synoptic pressure gradient that balances the stress of the undisturbed profile, so that profile is steady on flat ground
    ground_rate = torch.zeros_like(z_c)
    ground_rate[0] = cd_ground / (g.h[0] * g.J)
    drive = (u_in * (1.0 + dt * ground_rate * u_in)) - (u_in + stress(u_in, mixing((u_in[1:] - u_in[:-1]).abs())))

    def to_faces(a, b, c):
        return 0.5 * (a + a.roll(1, 2)), 0.5 * (b + b.roll(1, 1)), 0.5 * (c[1:] + c[:-1])

    def project(a, b, c, p, iters):
        fu, fv, fw = to_faces(a, b, c)
        gu, gv, gw, p = g.project(fu, fv, fw, p, iters)
        fu, fv, fw = fu - gu, fv - gv, fw - gw
        a, b = a - 0.5 * (gu + gu.roll(-1, 2)), b - 0.5 * (gv + gv.roll(-1, 1))
        ground = g.gx * a[0] + g.gy * b[0]
        full = torch.cat([ground[None], fw, torch.zeros_like(ground)[None]])
        return a, b, 0.5 * (full[1:] + full[:-1]), p, (fu, fv, fw)

    u, v, w, p, faces = project(u, v, w, p, 12)
    for _ in range(max(1, int(steps))):
        Wc = F.pad(g.contravariant_w(*faces), (0, 0, 0, 0, 1, 1))
        s_dep = (g.s_c[:, None, None] - dt * 0.5 * (Wc[1:] + Wc[:-1]) / g.J).clamp(0.0, depth)
        dep = torch.stack([gx - dt / dc * u, gy - dt / dc * v, g.index(s_dep)], dim=-1) / scale - 1.0
        u, v, w = F.grid_sample(torch.stack([u, v, w])[None], dep[None], mode="bilinear", padding_mode="border", align_corners=True)[0]
        du, dv = u[1:] - u[:-1], v[1:] - v[:-1]
        nu = mixing(torch.sqrt(du * du + dv * dv))
        u, v = u + stress(u, nu) + drive * ex, v + stress(v, nu) + drive * ey
        damp = 1.0 / (1.0 + dt * (sigma + ground_rate) * torch.sqrt(u * u + v * v + w * w))
        k = 0.6 * fringe
        u, v, w = (1 - k) * u * damp + k * u_in * ex, (1 - k) * v * damp + k * u_in * ey, (1 - k) * w * damp
        u, v, w, p, faces = project(u, v, w, p, 2)
    u, v, w, p, faces = project(u, v, w, p, 24)
    div_max = (g.div(*faces) / (g.h * g.J)).abs().max() * dc / speed

    def fine(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t[pad : pad + cy, pad : pad + cx][None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]

    z_s = min(sample_agl_m, 0.15 * depth)
    idx = g.index(z_s / g.J).clamp(0.0, nz - 1.001)
    k0 = idx.long()[None]
    f = idx[None] - k0
    u_s, v_s, w_s, ref = (((1 - f) * t.gather(0, k0) + f * t.gather(0, k0 + 1))[0] for t in (u, v, w, u_in))
    wx, wy, ws, sx, sy = (fine(t) for t in (speed * u_s / ref, speed * v_s / ref, speed * w_s / ref, u[0], v[0]))
    return {
        "wind_x": wx,
        "wind_y": wy,
        "wind_w": ws,
        "wind_surface_x": sx,
        "wind_surface_y": sy,
        "speed_ratio": torch.sqrt(wx * wx + wy * wy) / speed,
        "recirculation": (sx * ex + sy * ey < 0.0).float(),
        "divergence_max": div_max,
        "state": {"u": u, "v": v, "w": w, "p": p},
    }


# ---------------------------------------------------------------------------
# Sky view, shading and terrain radiosity
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_sky_view_radiosity(
    height_m: np.ndarray | torch.Tensor,
    dx: float,
    sun_dir_yup: tuple[float, float, float] = (0.0, 0.707, 0.707),
    *,
    albedo: float | torch.Tensor = 0.22,
    n_azimuth: int = 16,
    diffuse_fraction: float = 0.24,
    shadow_depth: float = 0.82,
) -> dict[str, torch.Tensor]:
    """Direct, sky-diffuse and once-reflected terrain irradiance, as fractions of a sun-facing surface under open sky.

    The sky view factor is the exact horizon integral for an inclined facet (Dozier & Frew 1990) over `n_azimuth` marched
    horizons. What is not sky is terrain: its irradiance is the radiosity `albedo * (direct + sky)` of the horizon cells,
    weighted by the hemisphere each sector hides (one bounce). `shadow_depth` < 1 because `sun_dir_yup` stands for a whole
    day whose other hours light part of the cast shadow. Terrain outside the grid is taken as open horizon.

    Returns `svf`, `direct`, `diffuse_sky`, `terrain_reflected`, `insolation` (their sum, <= 1) and `flat_insolation`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(height_m, dtype=torch.float32, device=device)
    ny, nx = H.shape
    dx = max(float(dx), 1e-3)
    hx, hz = _central_gradient(H, dx)
    slope2 = hx * hx + hz * hz
    cos_s = torch.rsqrt(1.0 + slope2)

    sx, sy, sz = sun_dir_yup
    sl = max(math.sqrt(sx * sx + sy * sy + sz * sz), 1e-6)
    sx, sy, sz = sx / sl, max(0.18, sy / sl), sz / sl
    ndotl = ((sy - hx * sx - hz * sz) * cos_s).clamp(0.0, 1.0)
    rows = torch.arange(ny, device=device, dtype=torch.float32)[:, None]
    cols = torch.arange(nx, device=device, dtype=torch.float32)[None, :]
    diag = math.hypot(ny, nx)

    def march(ux: torch.Tensor, uz: torch.Tensor, dist: float):
        """Heights `dist` cells away along each azimuth; -inf outside the grid."""
        c, r = torch.round(cols + ux * dist), torch.round(rows + uz * dist)
        ok = (c >= 0) & (c <= nx - 1) & (r >= 0) & (r <= ny - 1)
        idx = (r.clamp(0, ny - 1) * nx + c.clamp(0, nx - 1)).long()
        return torch.where(ok, H.reshape(-1)[idx], torch.full((), -math.inf, device=device)), idx

    horiz = math.hypot(sx, sz)
    shaded = torch.zeros_like(H)
    if horiz > 0.05:
        ux, uz = torch.tensor(sx / horiz, device=device), torch.tensor(sz / horiz, device=device)
        d = 1.0
        while d < diag:
            h_q, _ = march(ux, uz, d)
            shaded = torch.maximum(shaded, ((h_q - H - d * dx * sy / horiz) / max(dx, 0.02 * d * dx)).clamp(0.0, 1.0))
            d = max(d + 1.0, d * 1.16)
    direct = (1.0 - diffuse_fraction) * ndotl * (1.0 - shadow_depth * shaded)

    phi = (torch.arange(n_azimuth, device=device, dtype=torch.float32) + 0.5) * (2.0 * math.pi / n_azimuth)
    ux, uz = torch.cos(phi)[:, None, None], torch.sin(phi)[:, None, None]
    along = hx * ux + hz * uz  # slope of the facet itself towards each azimuth
    tan_h = along.clamp_min(0.0)
    here = (rows * nx + cols).long().expand(n_azimuth, ny, nx)
    seen = here.clone()
    d = 1.0
    while d < diag:
        h_q, idx = march(ux, uz, d)
        t = (h_q - H) / (d * dx)
        seen = torch.where(t >= tan_h, idx, seen)
        tan_h = torch.maximum(tan_h, t)
        d = max(d + 1.0, d * 1.42)
    zen = 0.5 * math.pi - torch.atan(tan_h)
    # sinS cos(phi - aspect) = -along * cosS, the aspect being the downslope azimuth
    sector = (cos_s * (torch.sin(zen) ** 2 - along * (zen - torch.sin(zen) * torch.cos(zen)))).clamp_min(0.0) / n_azimuth
    svf = sector.sum(0).clamp(0.0, 1.0)
    diffuse = diffuse_fraction * svf
    radiosity = (torch.as_tensor(albedo, device=device, dtype=torch.float32) * (direct + diffuse)).expand(ny, nx)
    hidden = (1.0 / n_azimuth - sector).clamp_min(0.0)
    reflected = (1.0 - svf) * (hidden * radiosity.reshape(-1)[seen]).sum(0) / hidden.sum(0).clamp_min(1e-6)
    return {
        "svf": svf,
        "direct": direct,
        "diffuse_sky": diffuse,
        "terrain_reflected": reflected,
        "insolation": (direct + diffuse + reflected).clamp(0.02, 1.0),
        "flat_insolation": torch.full((), (1.0 - diffuse_fraction) * sy + diffuse_fraction, device=device),
    }


def solve_climate_fields(
    height_m: np.ndarray | torch.Tensor,
    cfg: ClimateConfig | None = None,
    canopy_cover: np.ndarray | torch.Tensor | None = None,
    runoff_steps: int = 48,
    *,
    canopy_lai: np.ndarray | torch.Tensor | None = None,
    canopy_height_m: np.ndarray | torch.Tensor | float = 12.0,
    root_cohesion: np.ndarray | torch.Tensor | None = None,
    burn_severity: np.ndarray | torch.Tensor | None = None,
    wind_steps: int = 40,
    wind_state: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Solve coupled wind, irradiance, hydraulic runoff, wetness, erosion, and multi-year weathering on GPU.

    Living and burnt cover feed back when supplied: `canopy_lai` drags the wind, intercepts rain and shades the soil;
    `root_cohesion` (kPa) resists erosion; `burn_severity` [0..1] makes soil water repellent (less infiltration, more
    runoff) and strips its cover. `wind_state` receives the converged 3D flow and warm-starts the next call that is
    given the same dict.
    """
    cfg = cfg or ClimateConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    H = torch.as_tensor(height_m, dtype=torch.float32, device=device)
    if H.ndim != 2:
        raise ValueError(f"Expected 2D heightfield, got shape {tuple(H.shape)}")

    def grid(t) -> torch.Tensor:
        return torch.zeros_like(H) if t is None else torch.as_tensor(t, dtype=torch.float32, device=device)

    lai = None if canopy_lai is None else grid(canopy_lai).clamp_min(0.0)
    if canopy_cover is not None:
        C = grid(canopy_cover).clamp(0.0, 1.0)
        if lai is None:
            lai = -2.0 * torch.log1p(-0.95 * C)  # inverse of cover = 1 - exp(-LAI / 2)
    else:
        C = torch.zeros_like(H) if lai is None else 1.0 - torch.exp(-0.5 * lai)
    roots, burn = grid(root_cohesion).clamp_min(0.0), grid(burn_severity).clamp(0.0, 1.0)

    dx = max(float(cfg.cell_size_m), 1e-3)
    dh_dx, dh_dy = _central_gradient(H, dx)
    slope = torch.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1e-8)
    inv_n = torch.rsqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1.0)
    h_macro = _gauss_blur(H, sigma=max(2.0, 8.0 / dx))

    # 1) 3D terrain + canopy wind
    rad = math.radians(cfg.wind_dir_deg)
    wind = solve_3d_canopy_wind_gpu(
        H, dx, cfg.wind_dir_deg, cfg.wind_speed_ms, lai, canopy_height_m=canopy_height_m, steps=wind_steps,
        init=wind_state or None,
    )
    if wind_state is not None:
        wind_state.update(wind["state"])
    wx, wy = wind["wind_x"], wind["wind_y"]
    windward = ((dh_dx * math.sin(rad) + dh_dy * math.cos(rad)) * inv_n).clamp(-1.0, 1.0)
    gust_exposure = wind["speed_ratio"].clamp(0.0, 1.8)

    # 2) Iterative steepest-descent hydraulic runoff & topographic pooling (D8 isotropic flux routing on GPU)
    precip_rate = cfg.annual_precip_mm / 1000.0
    # Crown storage evaporates up to a quarter of the rain; repellent burnt soil sheds what it would have absorbed
    supply = (1.0 - 0.25 * C) * (1.0 + 1.2 * burn) if lai is not None or burn_severity is not None else torch.ones_like(H)
    Hp = F.pad(H[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    water = precip_rate * 0.04 * supply
    flux_acc = torch.zeros_like(H)
    inv_sqrt2 = 0.70710678
    for _ in range(runoff_steps):
        # Positive slope-weighted drop to all 8 neighbors (cardinals + 1/sqrt(2)-weighted diagonals -> zero diamond creases!)
        dL  = (H - Hp[1:-1, :-2]).clamp_min(0.0)
        dR  = (H - Hp[1:-1, 2:]).clamp_min(0.0)
        dU  = (H - Hp[:-2, 1:-1]).clamp_min(0.0)
        dD  = (H - Hp[2:, 1:-1]).clamp_min(0.0)
        dUL = (H - Hp[:-2, :-2]).clamp_min(0.0) * inv_sqrt2
        dUR = (H - Hp[:-2, 2:]).clamp_min(0.0) * inv_sqrt2
        dDL = (H - Hp[2:, :-2]).clamp_min(0.0) * inv_sqrt2
        dDR = (H - Hp[2:, 2:]).clamp_min(0.0) * inv_sqrt2

        d_sum = dL + dR + dU + dD + dUL + dUR + dDL + dDR
        can_flow = d_sum > 1e-5
        denom = torch.where(can_flow, d_sum, torch.ones_like(d_sum))
        outflow = torch.where(can_flow, water * 0.72, torch.zeros_like(water))

        fL  = outflow * (dL / denom)
        fR  = outflow * (dR / denom)
        fU  = outflow * (dU / denom)
        fD  = outflow * (dD / denom)
        fUL = outflow * (dUL / denom)
        fUR = outflow * (dUR / denom)
        fDL = outflow * (dDL / denom)
        fDR = outflow * (dDR / denom)

        inflow = (
            F.pad(fR[:, :-1], (1, 0, 0, 0))
            + F.pad(fL[:, 1:], (0, 1, 0, 0))
            + F.pad(fD[:-1, :], (0, 0, 1, 0))
            + F.pad(fU[1:, :], (0, 0, 0, 1))
            + F.pad(fDR[:-1, :-1], (1, 0, 1, 0))
            + F.pad(fDL[:-1, 1:], (0, 1, 1, 0))
            + F.pad(fUR[1:, :-1], (1, 0, 0, 1))
            + F.pad(fUL[1:, 1:], (0, 1, 0, 1))
        )
        water = (water - outflow + inflow + precip_rate * 0.008 * supply).clamp(0.0, 8.0)
        flux_acc = flux_acc + outflow

    runoff_flux = _gauss_blur(
        (flux_acc / max(runoff_steps * precip_rate * 0.04, 1e-5)).clamp(0.0, 5.0),
        sigma=0.75,
    )
    # Standing water pools in low-slope depressions with high accumulated water
    depression = (h_macro - H).clamp_min(0.0)
    standing_water = (torch.tanh(water * 0.65) * torch.exp(-slope * 5.5) * (0.35 + 0.65 * torch.tanh(depression * 2.5))).clamp(0.0, 1.0)

    # 3) Multi-year coupled surface weathering & hydraulic erosion
    years_f = math.log1p(max(cfg.years, 0.0) / 10.0) / math.log1p(4.0)
    # Solar load relative to flat open ground (0.5). Rows run south (+row = world +Z): slopes facing +row are the sunny ones
    sun = solve_sky_view_radiosity(H, dx, cfg.sun_dir_yup)
    solar_aspect = (0.5 * sun["insolation"] / sun["flat_insolation"]).clamp(0.0, 1.0) * (1.0 - 0.78 * C)
    evap = (0.35 + 0.65 * solar_aspect) * (0.6 + 0.4 * gust_exposure.clamp(0.0, 1.2)) * max(0.25, (cfg.mean_temp_c + 5.0) / 20.0)
    soil_moisture = (torch.tanh((water * 0.55 + standing_water * 0.9 + 0.25 * C) / (evap + 0.28)) * (1.0 - 0.25 * burn)).clamp(0.0, 1.0)

    # Biological moss colonization prefers shaded, cool, moist surfaces with gentle slope
    moss_colonization = (
        soil_moisture.pow(1.4) * (1.0 - 0.75 * solar_aspect) * torch.exp(-slope * 1.4) * (0.3 + 0.7 * years_f)
    ).clamp(0.0, 1.0)

    # Coastal salt-spray deposition: airborne marine aerosol deposits across exposed flat bluffs & intensifies on windward faces
    salt_corrosion = (
        cfg.coastal_salinity * (0.40 + 0.60 * windward.clamp_min(0.0)) * gust_exposure * (0.35 + 0.65 * years_f)
    ).clamp(0.0, 1.0)

    sun_bleaching = (solar_aspect * (1.0 - 0.55 * soil_moisture) * (0.35 + 0.65 * years_f)).clamp(0.0, 1.0)
    # Freeze-thaw spalling & morning frost/rime accumulation (peaks when cool, damp, and exposed!)
    cold_factor = torch.sigmoid(torch.tensor((4.5 - cfg.mean_temp_c) * 0.45, device=device, dtype=torch.float32))
    freeze_thaw = (cold_factor * soil_moisture.pow(0.85) * (0.35 + 0.65 * (1.0 - C)) * (0.35 + 0.65 * years_f)).clamp(0.0, 1.0)
    frost_rime = (cold_factor * (1.0 - 0.72 * solar_aspect) * (0.45 + 0.55 * soil_moisture) * (0.40 + 0.60 * gust_exposure.clamp(0.0, 1.4))).clamp(0.0, 1.0)
    # Stream-power incision erosion estimate (meters over cfg.years)
    erosion_delta_m = (-0.018 * years_f * runoff_flux.pow(0.65) * slope.pow(1.15) * (1.0 - 0.68 * C) * torch.exp(-roots / 8.0) * (1.0 + 2.0 * burn)).clamp(-1.5, 0.0)

    return {
        "wind_x": wx,
        "wind_y": wy,
        "gust_exposure": gust_exposure,
        "runoff_flux": runoff_flux,
        "standing_water": standing_water,
        "soil_moisture": soil_moisture,
        "moss_colonization": moss_colonization,
        "salt_corrosion": salt_corrosion,
        "sun_bleaching": sun_bleaching,
        "freeze_thaw": freeze_thaw,
        "frost_rime": frost_rime,
        "erosion_delta_m": erosion_delta_m,
        "wind_w": wind["wind_w"],
        "wind_surface_x": wind["wind_surface_x"],
        "wind_surface_y": wind["wind_surface_y"],
        "wind_recirculation": wind["recirculation"],
        "svf": sun["svf"],
        "insolation": sun["insolation"],
        "terrain_reflected": sun["terrain_reflected"],
    }


def save_climate_npz(fields: dict[str, torch.Tensor], out_path: Path, cfg: ClimateConfig | None = None) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in fields.items()}
    if cfg is not None:
        for k, v in asdict(cfg).items():
            payload[f"cfg_{k}"] = np.array(v)
    np.savez_compressed(out_path, **payload)
    return out_path


def _periodic_weather_fbm(
    H: int, W: int, octaves: list[tuple[int, float]], seed: int, device: torch.device
) -> torch.Tensor:
    """Strictly periodic multi-scale GPU noise in [0, 1] for organic micro-tuft moss & salt breakup."""
    ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / float(H)
    xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / float(W)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    acc = torch.zeros((H, W), device=device, dtype=torch.float32)
    wsum = 0.0
    for idx, (freq, wt) in enumerate(octaves):
        g = torch.Generator(device=device).manual_seed(seed + idx * 131)
        grid = torch.rand((1, 1, freq, freq), generator=g, device=device, dtype=torch.float32)
        gp = F.pad(grid, (2, 2, 2, 2), mode="circular")
        uv = torch.stack(((gx * freq + 2.0) / (freq + 4.0), (gy * freq + 2.0) / (freq + 4.0)), dim=-1)
        layer = F.grid_sample(gp, 2.0 * uv[None] - 1.0, mode="bicubic", align_corners=False)[0, 0]
        acc = acc + wt * layer.clamp(0.0, 1.0)
        wsum += wt
    return (acc / max(wsum, 1e-6)).clamp(0.0, 1.0)


def _simulate_odla_moss_cushions(
    moss_drive: torch.Tensor,
    ao_t: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Desbenoit-inspired reaction-diffusion / ODLA bryophyte cushion morphogenesis on GPU.

    Grows discrete 3D hemispherical velvety moss tuft colonies anchored in damp crevices
    instead of flat 2D airbrushed green fog. Returns (cushion_coverage [0..1], moss_height_mm).
    """
    H, W = moss_drive.shape
    sim_r = min(256, H, W)
    m_low = F.interpolate(moss_drive[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    ao_low = F.interpolate(ao_t[None, None], size=(sim_r, sim_r), mode="area")[0, 0]
    crev = (1.22 - 0.72 * ao_low).clamp(0.25, 1.22)

    # Multi-scale spore germination sites biased toward damp crevices
    spores = _periodic_weather_fbm(sim_r, sim_r, [(14, 0.32), (34, 0.38), (78, 0.30)], seed=4101, device=device)
    biomass = ((spores - 0.50) * 4.2 * m_low * crev).clamp(0.0, 1.0)
    nutrient = (m_low * crev).clamp(0.0, 1.2)

    # 18-step Gray-Scott / ODLA colony expansion: tight discrete moss pads with crisp lobed margins!
    for _ in range(18):
        n = torch.roll(biomass, 1, dims=0)
        s = torch.roll(biomass, -1, dims=0)
        w = torch.roll(biomass, 1, dims=1)
        e = torch.roll(biomass, -1, dims=1)
        lap = 0.25 * (n + s + w + e) - biomass
        # Autocatalytic lateral colony budding limited by local moisture/crevice nutrient
        grow = 0.28 * biomass * (1.0 - biomass) * nutrient
        biomass = (biomass + 0.22 * lap + grow - 0.045 * biomass * (1.0 - nutrient).clamp_min(0.0)).clamp(0.0, 1.0)

    # Upsample discrete colony footprints & couple with crisp velvety micro-leaflet gametophyte tufts!
    col_hi = F.interpolate(biomass[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    micro_tuft = _periodic_weather_fbm(H, W, [(48, 0.30), (128, 0.36), (290, 0.34)], seed=4159, device=device)
    fuzz_grain = _periodic_weather_fbm(H, W, [(180, 0.45), (380, 0.55)], seed=4181, device=device)
    # Plump hemispherical cushions (0..4.8 mm) with lobed velvet borders rather than thin green spiderweb veins!
    edge = torch.sigmoid((col_hi + 0.24 * (micro_tuft - 0.45) - 0.16) * 16.0) * (moss_drive > 0.015).float()
    cushion_dome = torch.sqrt(col_hi.clamp_min(1e-5))
    cushion_cov = (edge * (0.58 + 0.42 * cushion_dome)).clamp(0.0, 0.98)
    moss_h_mm = cushion_cov * (2.4 + 2.1 * micro_tuft + 0.75 * fuzz_grain)
    return cushion_cov, moss_h_mm


def apply_climate_weathering(
    albedo_lin: np.ndarray | torch.Tensor,
    roughness: np.ndarray | torch.Tensor,
    ao: np.ndarray | torch.Tensor,
    climate_fields: dict[str, torch.Tensor | np.ndarray],
    *,
    strength: float = 1.0,
    porosity: float = 0.65,
    normal_gl: np.ndarray | torch.Tensor | None = None,
    tile_mm: float = 1200.0,
) -> dict[str, torch.Tensor]:
    """Couple GPU climate weathering fields onto any linear PBR surface with 3D displaced moss & salt relief."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alb = torch.as_tensor(albedo_lin, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    rgh = torch.as_tensor(roughness, dtype=torch.float32, device=device).clamp(0.02, 1.0)
    ao_t = torch.as_tensor(ao, dtype=torch.float32, device=device).clamp(0.05, 1.0)
    H, W = rgh.shape

    def resample(key: str) -> torch.Tensor:
        if key not in climate_fields:
            return torch.zeros((H, W), dtype=torch.float32, device=device)
        t = torch.as_tensor(climate_fields[key], dtype=torch.float32, device=device)
        if t.shape != (H, W):
            t = F.interpolate(t[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        return t.clamp(0.0, 1.0)

    s = float(max(0.0, strength))
    moist = (resample("soil_moisture") + 0.6 * resample("standing_water")).clamp(0.0, 1.0) * s
    water_film = resample("standing_water").clamp(0.0, 1.0) * s
    moss = resample("moss_colonization").clamp(0.0, 1.0) * s
    salt = resample("salt_corrosion").clamp(0.0, 1.0) * s
    bleach = resample("sun_bleaching").clamp(0.0, 1.0) * s

    # 1. Solar UV photo-oxidation bleaching on exposed dry faces
    luma = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).unsqueeze(-1)
    silver_warm = torch.tensor([0.52, 0.49, 0.45], device=device).view(1, 1, 3) ** 2.2
    bleached = torch.lerp(alb, 0.55 * luma + 0.45 * silver_warm, (0.42 * bleach * (1.0 - 0.6 * moist)).clamp(0.0, 0.65).unsqueeze(-1))

    # 2. Porosity-aware moisture darkening + CONCAVE-ONLY puddle menisci (zero uniform obsidian mirror!)
    crev_conc = (1.0 - ao_t).clamp(0.0, 1.0)
    micro_dep = _periodic_weather_fbm(H, W, [(12, 0.45), (36, 0.35), (96, 0.20)], seed=4093, device=device)
    # Standing water puddles pool strictly inside concave troughs with crisp capillary shore rims
    puddle_mask = torch.sigmoid(((water_film * 1.15 + 0.45 * crev_conc - 0.48 * micro_dep) - 0.36) * 14.0) * (water_film > 0.04).float()
    capillary_rim = torch.sigmoid(((water_film * 1.15 + 0.45 * crev_conc - 0.48 * micro_dep) - 0.22) * 10.0) * (1.0 - puddle_mask)
    damp_w = (moist * 0.65 + 0.45 * capillary_rim + 0.65 * puddle_mask).clamp(0.0, 1.0)
    wet_darken = torch.pow(bleached.clamp_min(1e-4), 1.0 + 0.62 * porosity * damp_w.unsqueeze(-1))
    wet_albedo = torch.lerp(bleached, wet_darken * (1.0 - 0.24 * porosity * damp_w.unsqueeze(-1)), damp_w.unsqueeze(-1))

    # 3. Desbenoit ODLA 3D Bryophyte Moss Cushions + Co-Occurring Crustose Lichen Rosettes!
    if float(moss.max().item()) > 1e-4:
        moss_w, moss_h_mm = _simulate_odla_moss_cushions(moss, ao_t, device)
    else:
        moss_w = torch.zeros_like(moss)
        moss_h_mm = torch.zeros_like(moss)
    moss_tip = (moss_h_mm / 4.2).clamp(0.0, 1.0)
    moss_deep = torch.tensor([0.055, 0.110, 0.024], device=device).view(1, 1, 3) ** 2.2   # deep damp peat base
    moss_mid  = torch.tensor([0.165, 0.285, 0.058], device=device).view(1, 1, 3) ** 2.2   # lush chlorophyll cushion
    moss_sun  = torch.tensor([0.395, 0.465, 0.115], device=device).view(1, 1, 3) ** 2.2   # bright sunlit yellow-green tips
    moss_col = torch.where(
        (moss_tip < 0.52)[..., None],
        torch.lerp(moss_deep, moss_mid, (moss_tip / 0.52).clamp(0, 1)[..., None]),
        torch.lerp(moss_mid, moss_sun, ((moss_tip - 0.52) / 0.48).clamp(0, 1)[..., None]),
    )
    # Companion crustose pale-sage / silver-ochre lichen thalli growing on exposed stone shoulders adjacent to moss!
    lich_f = _periodic_weather_fbm(H, W, [(16, 0.40), (48, 0.36), (140, 0.24)], seed=4199, device=device)
    lich_drive = (moss * 1.45 * ao_t * (1.0 - moss_w)).clamp(0.0, 1.0)
    lichen_w = (torch.sigmoid((lich_f - 0.58) * 16.0) * (lich_drive > 0.06).float() * (0.45 + 0.55 * lich_drive)).clamp(0.0, 0.78)
    lichen_rim = torch.exp(-((lich_f - 0.58) / 0.032) ** 2) * (lich_drive > 0.06).float() * 0.42
    c_lich = torch.tensor([0.56, 0.60, 0.46], device=device).view(1, 1, 3) ** 2.2
    c_lrim = torch.tensor([0.18, 0.19, 0.15], device=device).view(1, 1, 3) ** 2.2
    weathered = torch.lerp(wet_albedo, c_lrim, lichen_rim[..., None])
    weathered = torch.lerp(weathered, c_lich, lichen_w[..., None])
    weathered = torch.lerp(weathered, moss_col, moss_w.unsqueeze(-1))

    # 4. Coastal Salt-Spray Subflorescence Blistering, Spalled Mortar, Rainwater Runnels & Fastener Rust Bleed!
    salt_micro = _periodic_weather_fbm(H, W, [(18, 0.28), (56, 0.38), (160, 0.34)], seed=4207, device=device)
    streak_n = _periodic_weather_fbm(H, W, [(24, 0.50), (72, 0.50)], seed=4231, device=device)
    # Vertical gravity drip advection/streaking (anisotropic downward exponential tail along +Y!)
    sig_y = max(8.0, float(H) / 42.0)
    sig_x = 0.8
    rx = max(1, int(math.ceil(3.0 * sig_x)))
    cx_k = torch.arange(-rx, rx + 1, device=device, dtype=streak_n.dtype)
    kx = torch.exp(-0.5 * (cx_k / sig_x) ** 2); kx = kx / kx.sum()
    k_len = max(12, int(math.ceil(2.5 * sig_y)))
    cy_k = torch.arange(k_len, device=device, dtype=streak_n.dtype)
    ky_down = torch.exp(-cy_k / sig_y); ky_down = ky_down / ky_down.sum()
    st_x = F.conv2d(F.pad(streak_n[None, None], (rx, rx, 0, 0), mode="circular"), kx.view(1, 1, 1, -1))
    drip_streak = F.conv2d(F.pad(st_x, (0, 0, k_len - 1, 0), mode="circular"), ky_down.flip(0).view(1, 1, k_len, 1))[0, 0]
    ao_lap = (
        torch.roll(ao_t, 1, dims=0) + torch.roll(ao_t, -1, dims=0)
        + torch.roll(ao_t, 1, dims=1) + torch.roll(ao_t, -1, dims=1) - 4.0 * ao_t
    ).abs()
    pore_rim = (ao_lap * 14.0).clamp(0.0, 1.0)
    cryst_bloom = torch.sigmoid((salt_micro + 0.35 * pore_rim - 0.44) * 8.0)
    salt_w = (salt * (0.38 + 0.62 * ao_t) * (0.35 + 1.15 * cryst_bloom) * 0.72).clamp(0.0, 0.88)
    # Subflorescence crystal expansion blisters & spalls outer plaster/paint, exposing warmer sandy substrate beneath!
    spall_p = torch.sigmoid((salt_micro - 0.66) * 14.0) * (salt > 0.16).float() * salt.clamp(0.0, 1.0)
    drip_stain = (salt * torch.sigmoid((drip_streak - 0.54) * 9.0) * 0.48).clamp(0.0, 0.55)
    salt_h_mm = salt_w * (0.55 + 0.95 * salt_micro) - spall_p * 1.85 + lichen_w * 0.35

    salt_col = torch.tensor([0.91, 0.90, 0.85], device=device).view(1, 1, 3) ** 2.2
    spall_mortar = torch.tensor([0.44, 0.36, 0.27], device=device).view(1, 1, 3) ** 2.2
    rust_runnel = torch.tensor([0.32, 0.16, 0.085], device=device).view(1, 1, 3) ** 2.2
    out_alb = torch.lerp(weathered, spall_mortar, (spall_p * 0.72)[..., None])
    out_alb = torch.lerp(out_alb, rust_runnel, (drip_stain * 0.55)[..., None])
    out_alb = torch.lerp(out_alb, salt_col, (salt_w * (1.0 - 0.6 * spall_p)).unsqueeze(-1)).clamp(0.0, 1.0)

    # 5. Physical 3D Height Displacement -> Tangent Normal Perturbation (RNM) + Cushion Self-Occlusion AO!
    delta_h_mm = moss_h_mm + salt_h_mm
    dx_mm = tile_mm / float(max(H, W))
    dh_dx = (torch.roll(delta_h_mm, -1, dims=1) - torch.roll(delta_h_mm, 1, dims=1)) / (2.0 * dx_mm)
    dh_dy = (torch.roll(delta_h_mm, -1, dims=0) - torch.roll(delta_h_mm, 1, dims=0)) / (2.0 * dx_mm)
    dnx, dny, dnz = -dh_dx, dh_dy, torch.ones_like(dh_dx)
    inv_dn = torch.rsqrt(dnx * dnx + dny * dny + dnz * dnz)
    dn = torch.stack([dnx * inv_dn, dny * inv_dn, dnz * inv_dn], dim=-1)

    if normal_gl is not None:
        base_n = torch.as_tensor(normal_gl, dtype=torch.float32, device=device)
        if base_n.max() > 1.5:
            base_n = base_n / 255.0
        bn = base_n * 2.0 - 1.0
        t = torch.stack([bn[..., 0], bn[..., 1], bn[..., 2] + 1.0], dim=-1)
        u = torch.stack([-dn[..., 0], -dn[..., 1], dn[..., 2]], dim=-1)
        dot_tu = (t * u).sum(dim=-1, keepdim=True)
        rnm = t * (dot_tu / t[..., 2:3].clamp_min(1e-4)) - u
        rnm = torch.lerp(rnm, dn, (moss_w * 0.78).clamp(0.0, 0.84)[..., None])
        # Smooth flat water-surface meniscus normal inside standing puddles ONLY
        flat_n = torch.tensor([0.0, 0.0, 1.0], device=device).view(1, 1, 3)
        rnm = torch.lerp(rnm, flat_n, (puddle_mask * 0.90)[..., None])
        rnm = rnm / torch.linalg.norm(rnm, dim=-1, keepdim=True).clamp_min(1e-5)
        out_nrm = (rnm * 0.5 + 0.5).clamp(0.0, 1.0)
    else:
        out_nrm = (dn * 0.5 + 0.5).clamp(0.0, 1.0)

    # Cushion contact shadow AO: raised moss pads cast real ambient occlusion around their base margins!
    h_blur = _gauss_blur(delta_h_mm, sigma=max(1.5, float(H) / 180.0))
    pad_ao = torch.exp(-(h_blur - delta_h_mm).clamp_min(0.0) * 0.45).clamp(0.38, 1.0)
    out_ao = (ao_t * pad_ao * (1.0 - 0.16 * moss_w * (1.0 - moss_tip))).clamp(0.05, 1.0)

    # Porosity-calibrated wet roughness: merely damp stone stays satin (0.36-0.55); ONLY concave puddles drop to 0.06!
    damp_rgh = torch.lerp(rgh, (rgh * 0.52).clamp(0.24, 0.58), damp_w)
    wet_rgh = torch.lerp(damp_rgh, torch.full_like(rgh, 0.06), puddle_mask)
    out_rgh = torch.lerp(wet_rgh, torch.full_like(rgh, 0.95), moss_w * 0.88)
    out_rgh = torch.lerp(out_rgh, torch.full_like(rgh, 0.92), (salt_w * 0.72 + lichen_w * 0.55).clamp(0.0, 0.92)).clamp(0.05, 0.99)

    return {
        "albedo_lin": out_alb,
        "normal_gl": out_nrm,
        "roughness": out_rgh,
        "ao": out_ao,
        "delta_h_mm": delta_h_mm,
        "moss_mask": moss_w,
        "lichen_mask": lichen_w,
        "salt_mask": salt_w,
        "drip_streak": drip_streak,
        "spall_mask": spall_p,
        "puddle_mask": puddle_mask,
        "wet_mask": damp_w.clamp(0.0, 1.0),
    }


def apply_climate_weathering_to_pack(
    pack_dir: Path,
    out_dir: Path,
    climate_fields: dict[str, torch.Tensor | np.ndarray],
    *,
    strength: float = 1.0,
    porosity: float = 0.65,
) -> dict[str, float]:
    """Load an existing Simulature PBR pack directory, apply 3D-displaced GPU climate weathering, and write maps."""
    from PIL import Image
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    alb_srgb = np.asarray(Image.open(pack_dir / "basecolor.png").convert("RGB"), dtype=np.float32) / 255.0
    alb_lin = np.power(np.clip(alb_srgb, 0.0, 1.0), 2.2)
    rgh = np.asarray(Image.open(pack_dir / "roughness.png").convert("L"), dtype=np.float32) / 255.0
    ao_p = pack_dir / "ao.png"
    ao = np.asarray(Image.open(ao_p).convert("L"), dtype=np.float32) / 255.0 if ao_p.is_file() else np.ones_like(rgh)
    nrm_p = pack_dir / "normalGL.png"
    nrm_in = np.asarray(Image.open(nrm_p).convert("RGB"), dtype=np.float32) / 255.0 if nrm_p.is_file() else None

    res = apply_climate_weathering(
        alb_lin, rgh, ao, climate_fields, strength=strength, porosity=porosity, normal_gl=nrm_in
    )
    alb_out = np.power(np.clip(res["albedo_lin"].detach().cpu().numpy(), 0.0, 1.0), 1.0 / 2.2)
    nrm_out = np.clip(res["normal_gl"].detach().cpu().numpy(), 0.0, 1.0)
    rgh_out = np.clip(res["roughness"].detach().cpu().numpy(), 0.0, 1.0)
    ao_out = np.clip(res["ao"].detach().cpu().numpy(), 0.0, 1.0)

    Image.fromarray((alb_out * 255.0).round().astype(np.uint8), mode="RGB").save(out_dir / "basecolor.png")
    Image.fromarray((nrm_out * 255.0).round().astype(np.uint8), mode="RGB").save(out_dir / "normalGL.png")
    Image.fromarray((rgh_out * 255.0).round().astype(np.uint8), mode="L").save(out_dir / "roughness.png")
    Image.fromarray((ao_out * 255.0).round().astype(np.uint8), mode="L").save(out_dir / "ao.png")

    h16_p = pack_dir / "height16.png"
    if h16_p.is_file():
        h16 = np.asarray(Image.open(h16_p), dtype=np.float32) / 65535.0
        dh = res["delta_h_mm"].detach().cpu().numpy() / 22.0
        h_new = np.clip(h16 + dh, 0.0, 1.0)
        Image.fromarray((h_new * 65535.0).round().astype(np.uint16), mode="I;16").save(out_dir / "height16.png")
    if (pack_dir / "macro_disp16.png").is_file():
        shutil.copy2(pack_dir / "macro_disp16.png", out_dir / "macro_disp16.png")
    return {
        "mean_moss": round(float(res["moss_mask"].mean().item()), 4),
        "mean_salt": round(float(res["salt_mask"].mean().item()), 4),
        "mean_wet": round(float(res["wet_mask"].mean().item()), 4),
        "mean_roughness_before": round(float(rgh.mean()), 4),
        "mean_roughness_after": round(float(rgh_out.mean()), 4),
    }


@torch.no_grad()
def simulate_snowpack_accumulation(
    height_m: np.ndarray | torch.Tensor,
    climate_fields: dict[str, torch.Tensor],
    *,
    snow_depth_m: float = 1.25,
    freezing_frac: float = 0.28,
    wind_drift: float = 0.72,
    solar_melt: float = 0.38,
    cell_size_m: float = 0.50,
    canopy_lai: np.ndarray | torch.Tensor | None = None,
    air_temp_c: np.ndarray | torch.Tensor | None = None,
    rain_mm_day: float = 2.5,
    sun_dir_yup: tuple[float, float, float] = (0.0, 0.707, 0.707),
) -> dict[str, torch.Tensor]:
    """GPU snowpack: orographic accumulation, conservative wind drift and avalanching, then an ablation energy balance.

    `freezing_frac` is the relative elevation of the freezing level. `solar_melt` is the length of the ablation period in
    units of 30 days; at 0 the pack is only redistributed and its volume is conserved. Each half-day (day, night) the
    surface receives

        Q = (1 - albedo) SW + LW_sky,canopy,terrain - eps sigma T_s^4 + H + L_v E + Q_rain

    with shortwave from `solve_sky_view_radiosity` over the snow surface. `Q > 0` melts, `Q < 0` refreezes liquid held in
    the pores (at most 6% of the ice mass, the rest drains), which builds the melt-freeze crust. Rain falls where the air
    is above +1 C. Ice + liquid + drained + sublimated mass equals initial snow + rain in every cell (`mass_residual_kgm2`).

    `air_temp_c` overrides the default daily-mean air temperature, -8 C per relief span through the freezing level.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(np.ascontiguousarray(height_m, dtype=np.float32) if isinstance(height_m, np.ndarray) else height_m, dtype=torch.float32, device=device)
    ny, nx = H.shape

    def _fit(t) -> torch.Tensor:
        t = torch.as_tensor(t, device=device, dtype=torch.float32)
        if t.shape != (ny, nx):
            t = F.interpolate(t[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
        return t

    wx = _fit(climate_fields["wind_x"])
    wy = _fit(climate_fields["wind_y"])
    gust = _fit(climate_fields["gust_exposure"])
    dh_dx, dh_dy = _central_gradient(H, max(cell_size_m, 1e-3))
    slope = torch.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1e-8)
    h_span = (H.max() - H.min()).clamp_min(1e-4)
    h_norm = (H - H.min()) / h_span

    # 1. Elevation thermal accumulation factor (temperature drops with altitude -> freezing line at freezing_frac)
    snow_d = snow_depth_m * torch.sigmoid((h_norm - freezing_frac) * 10.5)

    # 2. Strictly mass-conserving wind-drift flux divergence + D8 avalanche redistribution
    w_mag = torch.sqrt(wx * wx + wy * wy + 1e-6)
    h_sm = _gauss_blur(H, sigma=max(2.0, nx / 40.0))
    concavity = ((h_sm - H) / h_span.clamp_min(0.25) * 6.0).clamp(-1.0, 1.5)
    lee_shelter = (-(wx * dh_dx + wy * dh_dy) / (w_mag * (slope + 0.35))).clamp(-1.0, 1.0)
    # Modulate drift transport speed so snow sweeps off windward crests/gusty zones into lee hollows conservatively
    drift_mobility = (0.55 + 0.45 * gust - 0.35 * lee_shelter - 0.20 * concavity).clamp(0.12, 1.35)
    w_scale = max(float(w_mag.max().item()), 1e-3)
    wx_n = (wx / w_scale).clamp(-1.0, 1.0) * (0.24 * float(max(0.0, min(1.0, wind_drift)))) * drift_mobility
    wy_n = (wy / w_scale).clamp(-1.0, 1.0) * (0.24 * float(max(0.0, min(1.0, wind_drift)))) * drift_mobility
    tan_repose = math.tan(math.radians(38.0)) * cell_size_m
    tan_repose_d = tan_repose * 1.41421356

    # Run 10 conservative upwind wind-drift flux steps (closed zero-flux basin borders!)
    for _ in range(10):
        fx_pos = snow_d[:, :-1] * wx_n[:, :-1].clamp_min(0.0)
        fx_neg = snow_d[:, 1:] * (-wx_n[:, 1:]).clamp_min(0.0)
        net_x = fx_pos - fx_neg  # positive moves i -> i+1
        div_x = torch.zeros_like(snow_d)
        div_x[:, :-1] = div_x[:, :-1] - net_x
        div_x[:, 1:] = div_x[:, 1:] + net_x

        fy_pos = snow_d[:-1, :] * wy_n[:-1, :].clamp_min(0.0)
        fy_neg = snow_d[1:, :] * (-wy_n[1:, :]).clamp_min(0.0)
        net_y = fy_pos - fy_neg  # positive moves j -> j+1
        div_y = torch.zeros_like(snow_d)
        div_y[:-1, :] = div_y[:-1, :] - net_y
        div_y[1:, :] = div_y[1:, :] + net_y

        snow_d = (snow_d + div_x + div_y).clamp_min(0.0)

    # Run 28 strictly mass-conserving D8 avalanche sloughing steps (outflow == inflow!)
    for _ in range(28):
        S = H + snow_d
        # Compute positive excess surface drop over 38-deg repose angle to all 8 neighbors
        exL  = (S[:, 1:]   - S[:, :-1]  - tan_repose).clamp_min(0.0)
        exR  = (S[:, :-1]  - S[:, 1:]   - tan_repose).clamp_min(0.0)
        exU  = (S[1:, :]   - S[:-1, :]  - tan_repose).clamp_min(0.0)
        exD  = (S[:-1, :]  - S[1:, :]   - tan_repose).clamp_min(0.0)
        exUL = (S[1:, 1:]  - S[:-1, :-1] - tan_repose_d).clamp_min(0.0)
        exUR = (S[1:, :-1] - S[:-1, 1:] - tan_repose_d).clamp_min(0.0)
        exDL = (S[:-1, 1:] - S[1:, :-1] - tan_repose_d).clamp_min(0.0)
        exDR = (S[:-1, :-1] - S[1:, 1:] - tan_repose_d).clamp_min(0.0)

        pL  = F.pad(exL,  (1, 0, 0, 0)); pR  = F.pad(exR,  (0, 1, 0, 0))
        pU  = F.pad(exU,  (0, 0, 1, 0)); pD  = F.pad(exD,  (0, 0, 0, 1))
        pUL = F.pad(exUL, (1, 0, 1, 0)); pUR = F.pad(exUR, (0, 1, 1, 0))
        pDL = F.pad(exDL, (1, 0, 0, 1)); pDR = F.pad(exDR, (0, 1, 0, 1))

        ex_sum = pL + pR + pU + pD + pUL + pUR + pDL + pDR
        # Limit outflow to <= 0.45 * local snow_d and <= 0.45 * excess so steep cells never go negative or oscillate
        out_tot = torch.minimum(0.45 * snow_d, 0.25 * ex_sum)
        scale_f = torch.where(ex_sum > 1e-6, out_tot / ex_sum.clamp_min(1e-6), torch.zeros_like(ex_sum))

        fL  = pL  * scale_f; fR  = pR  * scale_f; fU  = pU  * scale_f; fD  = pD  * scale_f
        fUL = pUL * scale_f; fUR = pUR * scale_f; fDL = pDL * scale_f; fDR = pDR * scale_f

        inflow = (
            F.pad(fR[:, :-1], (1, 0, 0, 0))
            + F.pad(fL[:, 1:], (0, 1, 0, 0))
            + F.pad(fD[:-1, :], (0, 0, 1, 0))
            + F.pad(fU[1:, :], (0, 0, 0, 1))
            + F.pad(fDR[:-1, :-1], (1, 0, 1, 0))
            + F.pad(fDL[:-1, 1:], (0, 1, 1, 0))
            + F.pad(fUR[1:, :-1], (1, 0, 0, 1))
            + F.pad(fUL[1:, 1:], (0, 1, 0, 1))
        )
        snow_d = (snow_d - out_tot + inflow).clamp_min(0.0)

    # 3. Ablation-season surface energy balance (half-day steps: day, night)
    rho_new, rho_ice, l_fus, l_sub, sigma_sb = 330.0, 917.0, 3.34e5, 2.83e6, 5.67e-8
    ice = snow_d * rho_new  # kg/m2 of ice
    start = ice.clone()
    liquid, drained, vapour, rain_sum, refrozen = (torch.zeros_like(ice) for _ in range(5))
    lai = torch.zeros_like(H) if canopy_lai is None else _fit(canopy_lai).clamp_min(0.0)
    gap = torch.exp(-0.5 * lai)  # canopy transmission, shortwave and longwave
    t_air = -8.0 * (h_norm - freezing_frac) if air_temp_c is None else _fit(air_temp_c)
    t_air = t_air.clamp(-25.0, 12.0)
    wind = torch.sqrt(wx * wx + wy * wy)
    albedo = torch.full_like(H, 0.86)
    light = solve_sky_view_radiosity(H + snow_d, cell_size_m, sun_dir_yup, albedo=0.7 * (snow_d > 0.05).float() + 0.2)
    sky = light["svf"] * gap
    density = torch.full_like(H, rho_new)
    days = 30.0 * max(0.0, float(solar_melt))
    n_half = 2 * int(math.ceil(days))
    dt = 86400.0 * days / max(n_half, 1)
    for step in range(n_half):
        day = step % 2 == 0
        t_a = t_air + (4.0 if day else -4.0)
        t_k = t_a + 273.15
        shortwave = 640.0 * light["insolation"] * gap if day else 0.0  # daylight mean of a clear spring day
        e_air = 611.0 * torch.exp(17.27 * t_a / (t_a + 237.3)) * 0.62
        lw_in = sigma_sb * t_k**4 * (0.75 * sky + 0.98 * (1.0 - sky))
        # Snow cannot be warmer than 0 C; when it loses heat it stays near the air temperature and radiates less
        absorbed = (1.0 - albedo) * shortwave
        t_s = torch.where(absorbed + lw_in > 0.98 * sigma_sb * 273.15**4, torch.zeros_like(t_a), (t_a - 2.0).clamp_max(0.0))
        e_s = 611.0 * torch.exp(21.87 * t_s / (t_s + 265.5))
        exchange = 1.2 * 0.0018 * wind.clamp_min(0.3)  # rho C_H U
        sublimation = (exchange * 0.622 / 9.0e4 * (e_s - e_air)).clamp_min(0.0)
        sublimation = torch.minimum(sublimation * dt, 0.5 * ice)
        rain = torch.where(t_a > 1.0, torch.full_like(ice, rain_mm_day * dt / 86400.0), torch.zeros_like(ice)) * (ice > 0.0)
        q = absorbed + lw_in - 0.98 * sigma_sb * (t_s + 273.15) ** 4 + exchange * 1005.0 * (t_a - t_s)
        q = q * dt - l_sub * sublimation + 4186.0 * rain * t_a.clamp_min(0.0)
        ice = ice - sublimation
        melt = torch.minimum((q / l_fus).clamp_min(0.0), ice)
        freeze = torch.minimum((-q / l_fus).clamp_min(0.0), liquid + rain)
        ice = ice - melt + freeze
        liquid = liquid + melt + rain - freeze
        excess = (liquid - 0.06 * ice).clamp_min(0.0)
        liquid = liquid - excess
        drained, vapour, rain_sum = drained + excess, vapour + sublimation, rain_sum + rain
        # Melting removes the surface crust, refreezing rebuilds it
        refrozen = torch.minimum((refrozen - melt).clamp_min(0.0) + freeze, ice)
        # Albedo decays with age, three times faster when wet; density follows settling, wet compaction and refrozen ice
        wet = liquid > 0.0
        albedo = 0.52 + (albedo - 0.52) * torch.exp(torch.where(wet, -0.12, -0.04) * dt / 86400.0)
        density = density + (torch.where(wet, 560.0, 420.0) - density).clamp_min(0.0) * (0.045 if day else 0.02) * dt / 43200.0
    crust_frac = refrozen / ice.clamp_min(1e-6) * (ice > 1e-3)
    density = (density * (1.0 - crust_frac) + 0.85 * rho_ice * crust_frac).clamp(rho_new, rho_ice)
    snow_d = ice / density

    snow_mask = (1.0 - torch.exp(-snow_d / max(0.08, snow_depth_m * 0.16))).clamp(0.0, 1.0)
    # Crust: melt-freeze ice, or wind slab where the pack is scoured
    crust = (snow_mask * (1.0 - (1.0 - (refrozen / 12.0).clamp(0.0, 1.0)) * (1.0 - torch.sigmoid((gust - 1.25) * 8.0)))).clamp(0.0, 1.0)
    ice_crust = torch.maximum(crust, snow_mask * torch.sigmoid((gust - 0.42) * 8.0)).clamp(0.0, 1.0)
    slush = (snow_mask * (liquid / (0.06 * ice).clamp_min(1e-3)).clamp(0.0, 1.0) * (drained / 40.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)

    return {
        "snow_depth_m": snow_d,
        "snow_mask": snow_mask,
        "ice_crust_mask": ice_crust,
        "slush_melt_mask": slush,
        "height_with_snow_m": H + snow_d * 0.45,
        "snow_density_kgm3": density,
        "swe_m": (ice + liquid) / 1000.0,
        "meltwater_m": drained / 1000.0,
        "sublimation_m": vapour / 1000.0,
        "crust_mask": crust,
        "snow_albedo": torch.where(ice > 1e-3, albedo, torch.zeros_like(albedo)),
        "mass_residual_kgm2": ice + liquid + drained + vapour - start - rain_sum,
    }


def synthesize_water_pbr(
    water_depth_m: np.ndarray | torch.Tensor,
    flow_accum: np.ndarray | torch.Tensor,
    height_m: np.ndarray | torch.Tensor,
    cell_dx: float,
    *,
    tex_res: int = 512,
    turbidity: float = 0.18,
    seed: int = 515,
    standing_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """First-principles shallow-water optical Beer-Lambert absorption, flow ripples & Froude riffle foam PBR.

    `standing_mask` marks level water bodies (lakes, lagoons, sea). They have no bulk flow, so their Froude number is 0
    and they carry no riffle foam however steep their bed is.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    WD = torch.as_tensor(np.ascontiguousarray(water_depth_m, dtype=np.float32) if isinstance(water_depth_m, np.ndarray) else water_depth_m, dtype=torch.float32, device=device)
    FL = torch.as_tensor(np.ascontiguousarray(flow_accum, dtype=np.float32) if isinstance(flow_accum, np.ndarray) else flow_accum, dtype=torch.float32, device=device)
    H = torch.as_tensor(np.ascontiguousarray(height_m, dtype=np.float32) if isinstance(height_m, np.ndarray) else height_m, dtype=torch.float32, device=device)

    wd_hi = F.interpolate(WD[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0].clamp_min(0.0)
    fl_hi = F.interpolate(FL[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=False)[0, 0].clamp_min(0.0)
    h_hi = F.interpolate(H[None, None], size=(tex_res, tex_res), mode="bicubic", align_corners=False)[0, 0]

    dx_hi = cell_dx * (float(H.shape[1]) / float(tex_res))
    hp = F.pad(h_hi[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / (2.0 * max(dx_hi, 1e-3))
    gy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / (2.0 * max(dx_hi, 1e-3))
    slope = torch.sqrt(gx * gx + gy * gy + 1e-8)

    # Beer-Lambert spectral attenuation: red absorbs 5x faster than blue-cyan in clear alpine snowmelt!
    sigma_rgb = torch.tensor([0.52 + 0.65 * turbidity, 0.16 + 0.42 * turbidity, 0.08 + 0.35 * turbidity], device=device).view(1, 1, 3)
    depth_eff = (wd_hi / wd_hi.quantile(0.98).clamp_min(1e-4)).clamp(0.0, 2.5) * 1.65
    trans = torch.exp(-depth_eff[..., None] * sigma_rgb).clamp(0.04, 1.0)
    c_bed = torch.tensor([0.24, 0.21, 0.17], device=device).view(1, 1, 3) ** 2.2
    c_deep = torch.tensor([0.025, 0.095, 0.145], device=device).view(1, 1, 3) ** 2.2 * (1.0 - 0.35 * turbidity) + torch.tensor([0.09, 0.10, 0.06], device=device).view(1, 1, 3) ** 2.2 * turbidity
    water_alb = c_bed * trans + c_deep * (1.0 - trans)

    # Aerated whitewater riffle foam where fast flow crosses steep rocky steps (proxy for Froude number > 0.7)
    fl_n = fl_hi / fl_hi.quantile(0.97).clamp_min(1e-4)
    rip = _periodic_weather_fbm(tex_res, tex_res, [(22, 0.45), (64, 0.35), (160, 0.20)], seed=seed, device=device)
    foam = (torch.sigmoid((slope * fl_n * 3.8 + 0.45 * rip - 0.82) * 9.0) * (depth_eff > 0.12).float()).clamp(0.0, 0.92)
    if standing_mask is not None:
        st = torch.as_tensor(np.ascontiguousarray(standing_mask, dtype=np.float32), device=device)
        foam = foam * (1.0 - F.interpolate(st[None, None], size=(tex_res, tex_res), mode="bilinear", align_corners=True)[0, 0])
    c_foam = torch.tensor([0.82, 0.84, 0.86], device=device).view(1, 1, 3) ** 2.2
    water_alb = torch.lerp(water_alb, c_foam, foam[..., None])

    # Capillary flow-aligned ripple normal perturbation
    rp = F.pad(rip[None, None], (1, 1, 1, 1), mode="circular")[0, 0]
    rx = (rp[1:-1, 2:] - rp[1:-1, :-2]) * (0.28 + 0.55 * foam)
    ry = (rp[2:, 1:-1] - rp[:-2, 1:-1]) * (0.28 + 0.55 * foam)
    inv_r = torch.rsqrt(rx * rx + ry * ry + 1.0)
    nrm = (0.5 + 0.5 * torch.stack([-rx * inv_r, ry * inv_r, inv_r], dim=-1)).clamp(0.0, 1.0)
    rgh = (0.05 + 0.52 * foam + 0.06 * rip.clamp(0, 1)).clamp(0.04, 0.72)

    return {
        "albedo_lin": water_alb.detach().cpu().numpy().astype(np.float32),
        "normal_gl": nrm.detach().cpu().numpy().astype(np.float32),
        "roughness": rgh.detach().cpu().numpy().astype(np.float32),
        "foam_mask": foam.detach().cpu().numpy().astype(np.float32),
        "transmission": trans.detach().cpu().numpy().astype(np.float32),
    }
