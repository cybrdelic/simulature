"""Regression tests for defects found in the December 2026 audit. Each test states the invariant that was violated.

Run: python tests/test_audit_regressions.py
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import simulature  # noqa: E402


def _hills(n: int = 97, L: float = 80.0, seed: int = 3) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    H = np.zeros((n, n))
    for _ in range(6):
        k, a, p = rng.uniform(0.04, 0.16), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        H += rng.uniform(0.6, 1.8) * np.sin(k * (X * math.cos(a) + Z * math.sin(a)) + p)
    return (H - H.min()).astype(np.float32), L


def test_package_exports_world():
    assert simulature.world.assemble_and_render_biome_world is not None


def test_corner_aligned_upsampling_reproduces_linear_field():
    from simulature.terrain import upsample_corner_aligned

    y, x = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 41), indexing="ij")
    y2, x2 = np.meshgrid(np.linspace(-1, 1, 66), np.linspace(-1, 1, 82), indexing="ij")
    for cubic in (False, True):
        up = upsample_corner_aligned((3 * x - 2 * y).astype(np.float32), 66, 82, cubic=cubic)
        assert np.abs(up - (3 * x2 - 2 * y2)).max() < 1e-5, cubic


def test_outer_watershed_is_c1_and_has_no_diagonal_crease():
    from simulature.terrain import sample_outer_watershed_height, simulate_outer_watershed_terrain
    from simulature.terrain.uplift_hydrology import _extend_heightfield_c1

    H, L = _hills()
    n = H.shape[0]
    P, _, I, _ = simulate_outer_watershed_terrain(H, L)
    T = I.reshape(-1, 3)
    up = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1]
    assert (up > 0).all(), "flipped or degenerate skirt triangles"
    M = 4 * (n - 1)
    j, i = np.rint((P[:M, 2] / L + 0.5) * (n - 1)).astype(int), np.rint((P[:M, 0] / L + 0.5) * (n - 1)).astype(int)
    assert np.array_equal(P[:M, 1], H[j, i]), "ring 0 must coincide with the core perimeter"
    for k in range(0, len(P), 53):
        assert abs(sample_outer_watershed_height(P, H.shape, L, float(P[k, 0]), float(P[k, 2])) - P[k, 1]) < 1e-3

    # Slope across the +x edge: outward one-sided slope equals the core's own edge slope
    e, z = 0.05, np.linspace(-0.3 * L, 0.3 * L, 40)
    h1, _ = _extend_heightfield_c1(H, L, np.full_like(z, L / 2 + e), z, ocean_y=None)
    h2, _ = _extend_heightfield_c1(H, L, np.full_like(z, L / 2 + 6 * e), z, ocean_y=None)
    grid = np.linspace(-L / 2, L / 2, n)
    edge_slope = np.interp(z, grid, (H[:, -1] - H[:, -2]) / (L / (n - 1)))
    assert np.abs((h2 - h1) / (5 * e) - edge_slope).max() < 0.06

    # Halving the angular step divides the second difference by 4 on a smooth surface but only by 2 across a crease
    def diag_second_difference(radius, m):
        a = np.arange(m) * 2.0 * math.pi / m
        h, _ = _extend_heightfield_c1(H, L, radius * np.cos(a), radius * np.sin(a), ocean_y=None)
        return np.abs(np.roll(h, 1) - 2 * h + np.roll(h, -1))[m // 8]

    for r in (3.0, 8.0, 20.0):
        coarse, fine = (diag_second_difference(math.hypot(L / 2, L / 2) + r, m) for m in (720, 1440))
        assert coarse / fine > 3.5, (r, coarse, fine)


def test_rockfall_rests_only_where_friction_holds():
    from simulature.terrain import simulate_rockfall_talus
    from simulature.terrain.rockfall import _integrate_rockfall, _sample_h_grad

    n, L = 161, 80.0
    x = np.linspace(-L / 2, L / 2, n)
    X, _ = np.meshgrid(x, x)
    H = (14.0 / (1.0 + np.exp(-X / 3.0))).astype(np.float32)  # escarpment: 49 deg face, flat plains
    gy, gx = np.gradient(H, L / (n - 1))
    sl = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    rocks = simulate_rockfall_talus(H, sl, np.zeros_like(H), np.zeros_like(H), L, n_rocks=60, seed=1)
    assert len(rocks) == 60
    cliff = [r for r in rocks if not r["source_is_channel"]]
    assert cliff
    for r in cliff:
        _, a, b = _sample_h_grad(H, L, r["pos"][0], r["pos"][2])
        assert r["settled"] and math.hypot(a, b) <= r["friction_mu"] + 1e-6

    # Inclined plane: a = g (sin - mu cos), independent of the time step; the run-out on the flat is v^2 / (2 mu g)
    plane = np.maximum(0.0, X * 0.8).astype(np.float32)
    ends = [_integrate_rockfall(plane, L, np.array([20.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.5]), bound_m=39.0, dt=dt, restitution=0.0)[0][0] for dt in (0.02, 0.005)]
    assert abs(ends[0] - ends[1]) < 1.5, ends
    assert -20.0 < ends[1] < 0.0, ends


def test_kopje_keeps_jointed_faces_through_erosion():
    from simulature.ecology.biome_engine import BIOME_SPECS, generate_biome_geomorphology
    from simulature.terrain import kopje_bedrock_surface, simulate_hydraulic_erosion_gpu

    sp = BIOME_SPECS["savanna_steppe"]
    dx = sp.extent_m / (sp.grid_n - 1)
    H = generate_biome_geomorphology(sp, seed=2027)["height_m"]
    rock, _ = kopje_bedrock_surface(sp.grid_n, sp.grid_n, dx, seed=2027)
    exposed = rock > 0.0
    gy, gx = np.gradient(H, dx)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))[exposed]
    # Stepped blocks: many near-vertical joint faces AND many flat sheet tops (a cone has neither)
    assert (sl > 50.0).mean() > 0.12 and (sl < 14.0).mean() > 0.12, ((sl > 50).mean(), (sl < 14).mean())
    base = np.full_like(rock, 1.0)
    out = simulate_hydraulic_erosion_gpu(np.maximum(base, rock), dx, dx, steps=20, bedrock_m=rock)["height_m"]
    assert (out - rock).min() > -1e-4, "erosion cut into unerodible bedrock"


def test_solar_aspect_matches_render_sun():
    from simulature.climate import ClimateConfig, solve_climate_fields
    from simulature.ecology.biome_engine import BIOME_SPECS
    from simulature.world.gltf_io import WORLD_LIGHTS

    n = 64
    ridge = -np.abs(np.arange(n) - n / 2 + 0.5)[:, None].repeat(n, 1).astype(np.float32) * 0.5
    f = solve_climate_fields(ridge, ClimateConfig(cell_size_m=1.0))["sun_bleaching"].cpu().numpy()
    assert f[40:60].mean() > f[4:24].mean(), "the slope facing +row (+Z) must be the sunny one"
    assert all(s.sun_dir_env[2] > 0 for s in BIOME_SPECS.values())
    assert all(float(p.sun_dir.split(",")[2]) > 0 for p in WORLD_LIGHTS.values())


def test_lake_surface_is_level_and_pads_float():
    from simulature.terrain import build_terrain_water_mesh, upsample_corner_aligned
    from simulature.world.scene_assembler import _place_floating_pads, _water_height_grid, sample_grid_barycentric

    n, L = 120, 60.0
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    H = (0.012 * (X**2 + Z**2)).astype(np.float32)
    H = np.minimum(H, 8.0)
    span = float(H.max() - H.min())
    zero = np.zeros_like(H)
    wm = build_terrain_water_mesh(H, zero, zero, width_m=L, base_y=0.0, height_scale_m=span, basin_frac=0.2, creek_mode=False)
    lvl = 0.2 * span
    assert np.abs(wm[0][:, 1] - lvl).max() < 1e-5, "a lake must be dead flat, including its shoreline vertices"
    H_hi = upsample_corner_aligned(H, 2 * n, 2 * n, cubic=True)
    W = _water_height_grid(wm[0], n, n, L)
    rng = np.random.default_rng(0)
    pads = _place_floating_pads(rng.uniform(-28, 28, (60, 2)), W, H_hi, L)
    ok = pads[np.isfinite(pads[:, 0])]
    assert len(ok) >= 30
    for px, py, pz in ok:
        assert abs(py - lvl) < 1e-4
        for a in np.linspace(0, 2 * math.pi, 9):
            assert lvl - sample_grid_barycentric(H_hi, L, px + 0.5 * math.cos(a), pz + 0.5 * math.sin(a))[0] > 0.03
    d = np.hypot(*(ok[:, None, ::2] - ok[None, :, ::2]).transpose(2, 0, 1)) + 9 * np.eye(len(ok))
    assert d.min() >= 1.0 - 1e-6


def test_ocean_waves_are_aperiodic_and_follow_cox_munk():
    from simulature.world.scene_assembler import _build_ocean_horizon_ring, _synthesize_ocean_waves

    sx, sz, sub = _synthesize_ocean_waves(res=256)
    assert abs(float(np.mean(sx**2 + sz**2)) + sub - (0.003 + 0.00512 * 6.0)) < 1e-6
    # The old 3-sine map put all its variance into 3 modes; no single mode may dominate now
    p = np.abs(np.fft.fft2(sx)) ** 2
    assert p.max() / p.sum() < 0.05
    ac = np.fft.ifft2(p).real / p.sum() * p.size
    ac[:14, :14] = ac[-14:, :14] = ac[:14, -14:] = ac[-14:, -14:] = 0.0
    assert ac.max() < 0.35 * np.fft.ifft2(p).real[0, 0] / p.sum() * p.size, "wave trains repeat inside the tile"
    P, _, U, I, _ = _build_ocean_horizon_ring(1.0, 44.0, 264.0)
    T = I.reshape(-1, 3)
    assert (np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1] > 0).all()
    off = U - P[:, [0, 2]] / 48.0
    assert np.ptp(off[:, 0]) > 0.9 and np.ptp(off[:, 1]) > 0.9


def test_standing_water_has_no_riffle_foam():
    from simulature.climate import synthesize_water_pbr

    H, _ = _hills(64)
    H = H * 2.0
    fl = np.random.default_rng(0).uniform(0.5, 1.0, H.shape).astype(np.float32)
    wd = np.ones_like(H)
    running = synthesize_water_pbr(wd, fl, H, 0.6, tex_res=128)["foam_mask"]
    still = synthesize_water_pbr(wd, fl, H, 0.6, tex_res=128, standing_mask=np.ones_like(H))["foam_mask"]
    assert running.max() > 0.3 and still.max() == 0.0


def test_transmissive_maps_do_not_straddle_engine_thresholds():
    from simulature.world.scene_assembler import _clear_glazing_maps

    rough = np.asarray(_clear_glazing_maps()[2])[..., 1] / 255.0
    assert rough.max() < 0.03 and rough.std() > 0.0


def test_winter_grass_pigment_is_senesced():
    from simulature.flora import make_cactus_and_plant_pbr_maps

    live = make_cactus_and_plant_pbr_maps(res=128)
    dead = make_cactus_and_plant_pbr_maps(res=128, winter_dormant=True)
    for key in ("grass_blade_cuticle", "fern_frond_cuticle"):
        g = np.asarray(live[key][0].convert("RGB"), np.float32).mean((0, 1))
        w = np.asarray(dead[key][0].convert("RGB"), np.float32).mean((0, 1))
        assert g[1] > g[0], f"{key}: living tissue is green"
        assert w[0] > w[1] > w[2], f"{key}: dormant tissue must be straw/russet, got {w}"


def test_banana_old_fronds_hang():
    from simulature.flora import build_botanical_plant

    leaf = next(p for p in build_botanical_plant("banana_plant", scale=1.0, seed=5).parts if p[0] == "banana_leaf")
    P = leaf[1].reshape(10, -1, 3)  # one block of vertices per frond, newest first; rows run base -> tip
    rise = P[:, -7:, 1].mean(1) - P[:, :7, 1].mean(1)
    # Young fronds stand, mid-age ones level out, the oldest third hangs
    assert rise[0] > 1.0 and (np.diff(rise) < 0.0).all() and (rise[-4:] < -0.3).all(), rise


def test_cameras_stay_above_water_and_clear_of_crowns():
    from simulature.world.cameras import compute_biome_six_views, sample_height_yup

    n, L = 121, 84.0
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    H = np.clip(0.004 * (X**2 + Z**2), 0.0, 6.0).astype(np.float32)
    level = 4.0  # nearly everything is flooded: the old fallback view stood on the lagoon bed
    W = np.where(H < level, level, -np.inf).astype(np.float32)
    rng = np.random.default_rng(1)
    t_xz = rng.uniform(-34, 34, (50, 2)).astype(np.float32)
    u_xz = rng.uniform(-30, 30, (80, 2)).astype(np.float32)
    bg = np.array([[-0.26 * L, 0.34 * L, 16.0]], np.float32)  # background tree on the first vista candidate
    cams = compute_biome_six_views(
        H, L, water_mask=(H < level).astype(np.float32), water_surface_m=W, tree_xz=t_xz,
        tree_h=np.full(50, 7.0, np.float32), tree_dbh=np.full(50, 0.3, np.float32), understory_xz=u_xz, background_trees=bg,
    )
    for c in cams:
        cx, cy, cz = c.pos_yup
        if abs(cx) < L / 2 and abs(cz) < L / 2:
            floor = max(sample_height_yup(H, L, cx, cz), level if sample_height_yup(H, L, cx, cz) < level else 0.0)
            assert cy >= floor + 0.8, f"{c.key} is {cy - floor:.2f} m above the surface"
    vista = next(c for c in cams if c.key == "midslope_vista").pos_yup
    assert math.hypot(vista[0] - bg[0, 0], vista[2] - bg[0, 1]) > 4.0 or vista[1] > sample_height_yup(H, L, *bg[0, :2]) + 16.0


def test_bark_is_shift_equivariant():
    from simulature.matter.bark import BarkRecipe, generate_bark_pbr
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a", Path(td) / "b"
        dx, dy = 37, 21
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=256, seed=11), a)
        generate_bark_pbr(BarkRecipe(species="ponderosa_pine", res=256, seed=11), b, shift_px=(dx, dy))
        maps = sorted(p.name for p in a.glob("*.png"))
        assert maps
        for m in maps:
            A, B = (np.asarray(Image.open(d / m)).astype(np.float64) for d in (a, b))
            err = np.abs(np.roll(A, (dy, dx), (0, 1)) - B).max() / (65535.0 if "16" in m else 255.0)
            assert err <= 2.0 / 255.0, f"{m}: {err}"


def test_char_map_closes_around_the_trunk():
    from simulature.ecology.forest_ecology import compute_wildfire_char_pbr

    n = 192
    a = compute_wildfire_char_pbr(np.full((n, n, 3), 0.3, np.float32), np.full((n, n), 0.8, np.float32), np.zeros((n, n), np.float32))
    for key in ("height_mm", "char_mask", "normal_gl"):
        m = a[key].cpu().numpy().reshape(n, n, -1)
        seam, inner = np.abs(m[:, 0] - m[:, -1]).max(), np.abs(np.diff(m, axis=1)).max()
        assert seam <= inner + 1e-6, f"{key}: seam {seam} vs {inner}"
    # Rows are not periodic: burnt base and unburnt top must not be differenced against each other
    assert np.abs(a["normal_gl"].cpu().numpy()[0] - np.array([0.5, 0.5, 1.0])).max() < 0.02


def test_ocean_rings_keep_slope_variance_and_change_gradually():
    from simulature.world.scene_assembler import _ocean_ring_optics

    d = np.array([2.0, 8.0, 17.0, 31.0, 53.0, 86.0, 136.0, 216.0, 352.0, 900.0])
    k, r = np.array([_ocean_ring_optics(float(x), 0.026, 0.008) for x in d]).T
    assert (np.diff(r) >= 0.0).all() and k[0] < 0.35 and k.max() > 0.55 and k[-1] < 0.15
    assert np.abs(np.diff(k[:-1])).max() < 0.25  # the last ring starts ~480 m out, where no wave is resolved any more
    assert abs(r[-1] ** 4 - 0.034) < 0.001, "all slope variance ends up in roughness at the horizon"


def test_vista_lens_is_clear_of_real_boughs():
    from simulature.world.cameras import compute_biome_six_views

    n, L = 81, 80.0
    H = np.zeros((n, n), np.float32)
    rng = np.random.default_rng(3)
    # A wind-leaned crown hangs over the first vista candidate, 8 m from its own trunk
    b = np.array([-0.26 * L, 5.6, 0.34 * L]) + rng.normal(0.0, 0.8, (60, 3))
    fol = np.concatenate([b, np.tile([[-0.26 * L + 8.0, 0.34 * L]], (60, 1))], axis=1).astype(np.float32)
    cams = compute_biome_six_views(
        H, L, tree_xz=np.array([[-0.26 * L + 8.0, 0.34 * L]], np.float32), tree_h=np.array([9.0], np.float32),
        tree_dbh=np.array([0.4], np.float32), foliage_pts=fol,
    )
    vista = next(c for c in cams if c.key == "midslope_vista")
    assert np.linalg.norm(fol[:, :3] - np.array(vista.pos_yup), axis=1).min() > 2.5


def test_terrain_layers_follow_contours_without_moving_the_surface():
    from simulature.world.scene_assembler import _build_terrain_multilayer_1to1, sample_grid_barycentric_batch

    n, ext = 48, 40.0
    g = np.linspace(-ext / 2, ext / 2, n, dtype=np.float32)
    X, Z = np.meshgrid(g, g)
    H = 2.0 * np.exp(-(X**2 + Z**2) / 60.0) + 9.0 / (1.0 + np.exp(-(X - 12.0) * 1.2))
    r = np.hypot(X + 6.0, Z)
    pond = np.clip(1.4 - r / 6.0, 0.0, 1.0).astype(np.float32)
    bank = np.clip(1.8 - r / 6.0, 0.0, 1.0).astype(np.float32)
    ch = _build_terrain_multilayer_1to1(H.astype(np.float32), ext, water_mask=pond, riparian_mask=bank, snow_mask=None, wildfire_scar=None, tree_xz_dbh=[], biome_name="test")
    layers = {k: ch[k] for k in ("ground", "riparian", "bed", "cliff")}
    assert all(v is not None for v in layers.values())

    area, edges = 0.0, {}
    for name, (P, N, U, I, C) in layers.items():
        t = P[I.reshape(-1, 3)].astype(np.float64)
        cr = np.cross(t[:, 1, [0, 2]] - t[:, 0, [0, 2]], t[:, 2, [0, 2]] - t[:, 0, [0, 2]])
        if name != "cliff":  # cliffs are displaced along their normals, everything else lies exactly on the height grid
            assert (cr < 0).all(), f"{name}: flipped or degenerate triangle"
            y = sample_grid_barycentric_batch(ch["height_hi"], ext, P[:, 0], P[:, 2])
            assert np.abs(y - P[:, 1]).max() < 1e-4, name
            area += 0.5 * np.abs(cr).sum()
        key = np.round(P * 2000.0).astype(np.int64)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            for u, v in zip(key[I.reshape(-1, 3)[:, a]], key[I.reshape(-1, 3)[:, b]]):
                e = tuple(sorted((tuple(u), tuple(v))))
                edges[e] = edges.get(e, 0) + 1
    # Watertight: every edge is shared by exactly two triangles, except on the outer border
    border = [e for e, c in edges.items() if c != 2]
    assert all(max(abs(e[0][0]), abs(e[0][2]), abs(e[1][0]), abs(e[1][2])) >= ext * 1000 - 2 for e in border), len(border)
    assert 0.6 * ext**2 < area < ext**2

    # The bed outline is the 0.36 contour, a circle of radius 6.24 m, not a staircase of whole triangles
    P, _, _, I, _ = layers["bed"]
    e = np.sort(np.concatenate([I.reshape(-1, 3)[:, [0, 1]], I.reshape(-1, 3)[:, [1, 2]], I.reshape(-1, 3)[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(u[c == 1])
    assert np.abs(np.hypot(P[rim, 0] + 6.0, P[rim, 2]) - 6.24).max() < 0.06


def test_pond_is_level_and_channels_are_not_a_checkerboard():
    from simulature.terrain import build_terrain_water_mesh, channels_and_pools

    n, L = 96, 48.0
    g = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(g, g)
    H = 6.0 + 0.03 * X + 0.06 * np.abs(Z) - 2.2 * np.exp(-((X / 7.0) ** 2 + (Z / 6.0) ** 2))
    H[0] = H[0] + 9.0  # high ground elsewhere, so the pond counts as valley floor
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(H[1:], L / (n - 1)))))
    slope = np.vstack([slope[:1], slope])
    wet = (np.hypot(X, Z) < 8.0).astype(np.float64)
    checker = (np.indices((n, n)).sum(axis=0) % 2) * (np.abs(Z - 18.0) < 2.0)  # odd-even routing noise at a slope toe
    chan, level = channels_and_pools(H, wet + 0.7 * checker, wet, slope)
    pool = np.isfinite(level)
    assert pool.sum() > 200 and np.ptp(level[pool]) < 1e-9
    assert (level[pool] > H[pool]).all()
    rim = np.zeros_like(pool)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            rim |= np.roll(pool, (dj, di), (0, 1))
    assert (H[rim & ~pool] >= level[pool][0] - 1e-9).all()  # the shoreline is a terrain contour: water cannot run out
    assert not chan[np.abs(Z - 18.0) < 4.0].any()

    pos = build_terrain_water_mesh(H, wet, wet, width_m=L, base_y=float(H.min()), height_scale_m=float(np.ptp(H)), creek_mode=True)[0]
    ij = np.rint((pos[:, [2, 0]] / L + 0.5) * (n - 1)).astype(int)
    above = pos[:, 1] > H[ij[:, 0], ij[:, 1]] + 1e-3
    assert above.sum() > 200 and np.ptp(pos[above, 1]) < 1e-3


def test_sky_seam_gate_catches_seams_but_not_leaf_speckle():
    from simulature.validate.realism_gate import _detect_sky_seam

    sky = np.ones((400, 700, 3), np.float32) * np.array([0.62, 0.70, 0.78], np.float32)
    assert _detect_sky_seam(sky) is None
    v_seam = sky.copy()
    v_seam[:, 350:] += 0.15
    h_seam = sky.copy()
    h_seam[60:] += 0.15
    assert _detect_sky_seam(v_seam).startswith("V@")
    assert _detect_sky_seam(h_seam).startswith("H@")
    faint = sky.copy()
    faint[20:62, 350:] += 0.15  # the contrast fades out along most of the seam
    assert _detect_sky_seam(faint).startswith("V@")
    aligned = sky.copy()
    aligned[1:120:3, 351:353] -= 0.18  # separate bright patches that merely end at the same column
    assert _detect_sky_seam(aligned) is None
    # Pixel luminances of redwood foliage against sky that used to be reported as a seam between columns 6 and 7
    leaves = np.array([
        [.85, .85, .84, .76, .64, .69, .80, .57, .59, .66, .67, .84, .80, .64, .74],
        [.85, .85, .85, .87, .84, .62, .61, .78, .85, .87, .77, .55, .73, .59, .55],
        [.85, .85, .85, .86, .80, .59, .61, .81, .84, .86, .62, .36, .56, .53, .49],
        [.85, .85, .85, .85, .56, .59, .57, .80, .63, .66, .50, .57, .53, .50, .38],
        [.85, .85, .86, .88, .50, .62, .74, .88, .86, .86, .89, .76, .55, .85, .74],
        [.85, .86, .85, .60, .53, .57, .56, .78, .87, .85, .84, .62, .31, .58, .61],
        [.85, .85, .83, .57, .62, .69, .51, .74, .81, .81, .85, .76, .26, .36, .81],
        [.87, .65, .58, .53, .68, .74, .76, .55, .65, .77, .85, .88, .83, .79, .89],
        [.86, .74, .71, .75, .81, .86, .80, .61, .66, .74, .84, .79, .82, .79, .83],
        [.86, .86, .85, .86, .85, .86, .80, .67, .68, .62, .60, .48, .67, .69, .45],
    ], np.float32)
    speckle = np.full((114, 708, 3), 0.85, np.float32)
    speckle[17:27, 547:562] = leaves[..., None]
    speckle[36:, 540:570] = 0.2  # tree below the sky
    assert _detect_sky_seam(np.concatenate([speckle, np.full((212, 708, 3), 0.2, np.float32)])) is None


def test_cli_surface_resolution_is_honoured():
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, "-m", "simulature.cli", "surfaces", "--suite", "arch", "--res", "128", "--out", td], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        sizes = {Image.open(p).size for p in Path(td).glob("*.png")}
        assert sizes == {(128, 128)}, sizes
    r = subprocess.run([sys.executable, "-m", "simulature.cli", "surfaces", "--res", "32", "--out", "unused"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "--res" in (r.stderr + r.stdout)


def test_froth_is_opaque_white_and_confined_to_rapids():
    """Pools stay clear; froth covers the requested share, runs along the flow, and is a bright opaque material."""
    from simulature.terrain import solve_shallow_water_gpu, synthesize_froth_alpha, whitewater_coverage
    from simulature.world.scene_assembler import _register_froth_material

    # A pool at rest upstream of a steep chute: lake-at-rest must give no coverage, the chute must give some
    n, L = 96, 48.0
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    bed = np.where(X < 0.0, 5.0, 5.8 - 0.42 * X) + 0.25 * np.abs(Z)
    pool = (X < -1.0) & (bed < 5.8)
    h0 = np.where(pool, 5.8 - bed, np.where((X > 0.5) & (np.abs(Z) < 3.0), 0.30, 0.0)).astype(np.float32)
    sw = solve_shallow_water_gpu(bed.astype(np.float32), dx=L / (n - 1), init_depth_m=h0, steps=28, bc="open", extent_m=L, enable_sediment=False)
    cov = whitewater_coverage(sw, pool)
    assert cov[pool].max() == 0.0 and cov[X > 4.0].max() > 0.2 and cov.max() <= 0.8

    flat = np.full((64, 64), 0.4, np.float32)
    a = synthesize_froth_alpha(flat, np.ones_like(flat), np.zeros_like(flat), L, res=512, seed=1)
    assert abs(float((a >= 0.5).mean()) - 0.4) < 0.03
    gz, gx = np.gradient(a)
    assert np.abs(gz).mean() > 1.15 * np.abs(gx).mean(), "streaks must be elongated along the flow (x)"
    assert synthesize_froth_alpha(0.0 * flat, flat, flat, L, res=128).max() == 0.0

    mats, imgs = [], []
    m = mats[_register_froth_material(mats, imgs, "f", a, L / 512)]
    assert m["alphaMode"] == "MASK" and "KHR_materials_transmission" not in m.get("extensions", {})
    from PIL import Image
    import io
    rgb = np.asarray(Image.open(io.BytesIO(imgs[0])), np.float32)[a > 0.9][:, :3] / 255.0
    rough = np.asarray(Image.open(io.BytesIO(imgs[2])), np.float32)[..., 1] / 255.0
    assert rgb.min() > 0.85 and rough.min() > 0.06


def test_surf_phase_is_the_path_integral_of_the_wavenumber():
    from simulature.terrain import compute_surf_swash_fields
    from simulature.terrain.shallow_water import _ray_phase

    n, dx = 121, 0.5
    x = (np.arange(n) - n // 2) * dx
    X, Z = np.meshgrid(x, x)
    for a in (0.2, 1.1, 2.5, 4.0, 5.6):
        c, s = math.cos(a), math.sin(a)
        assert np.abs(_ray_phase(np.full_like(X, 0.7), X, Z, dx, c, s) - 0.7 * (c * X + s * Z)).max() < 1e-3
    k = 0.6 + 0.02 * (Z + 30.0)
    p = _ray_phase(k, X, Z, dx, 0.0, 1.0)
    assert np.abs(np.gradient(p, dx, axis=0)[2:-2] - k[2:-2]).max() < 1e-2, "|grad phase| must equal the local wavenumber"

    # Foam is confined to crests and the shore line: deep water and most of the shallows stay clear
    out = compute_surf_swash_fields((0.12 * Z).astype(np.float32), 0.0, dx, wave_dir_xz=(0.0, 1.0), offshore_amp_m=0.34)
    deep, wet = 0.12 * Z < -2.0, 0.12 * Z < -0.2
    assert (out["surf_foam"][deep] > 0.1).mean() < 0.05 and (out["surf_foam"][wet] > 0.1).mean() < 0.25


def test_waterfall_leaves_a_channel_and_lands_in_the_pool():
    from simulature.terrain import build_waterfall_column_mesh

    n, L = 97, 48.0
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    H = np.maximum(0.55 * (np.hypot(X, Z) - 9.0), -2.0)
    flow = 1.0 + 40.0 * np.exp(-((Z / 1.5) ** 2)) * (X > 0.0)
    wf = build_waterfall_column_mesh(H, flow, L / (n - 1), L, water_level_m=0.0)
    P, N, U, I, _ = wf["curtain"]
    ground = np.maximum(0.55 * (np.hypot(P[:, 0], P[:, 2]) - 9.0), -2.0)
    assert P[:, 0].min() > 0.0 and np.abs(P[:, 2]).max() < 4.0, "the fall must follow the only channel"
    mid = np.abs(U[:, 0] - 0.5) < 0.3
    assert (P[mid, 1] > ground[mid]).all() and (P[mid, 1] - np.maximum(ground[mid], 0.0)).max() < 0.8
    assert P[:, 1].min() < 0.1 and P[:, 1].max() > 3.0
    assert build_waterfall_column_mesh(0.02 * H, flow, L / (n - 1), L, water_level_m=0.0) is None


def test_eye_level_cameras_avoid_boulders():
    from simulature.world.cameras import compute_biome_six_views

    n, L = 81, 80.0
    rng = np.random.default_rng(5)
    rocks = np.concatenate([rng.uniform(-34, 34, (70, 2)), rng.uniform(0.9, 2.2, (70, 1))], axis=1).astype(np.float32)
    cams = compute_biome_six_views(
        np.zeros((n, n), np.float32), L, tree_xz=rng.uniform(-36, 36, (25, 2)).astype(np.float32),
        tree_h=np.full(25, 6.0, np.float32), tree_dbh=np.full(25, 0.3, np.float32), clutter_xz=rocks,
    )
    for c in cams[2:4]:
        p, t = np.array(c.pos_yup)[[0, 2]], np.array(c.target_yup)[[0, 2]]
        d = np.hypot(*(rocks[:, :2] - p).T)
        assert (d - rocks[:, 2]).min() >= 1.2, c.key
        v = (t - p) / np.linalg.norm(t - p)
        fwd, lat = (rocks[:, :2] - p) @ v, np.abs((rocks[:, :2] - p) @ np.array([-v[1], v[0]]))
        assert not ((fwd > 0) & (fwd < 3.0) & (lat < 0.7 * rocks[:, 2])).any(), f"{c.key} stares at a boulder"


def test_winter_evergreen_atlases_carry_snow_in_the_albedo():
    from PIL import Image
    from simulature.world.scene_assembler import _WINTER_SNOW_COVER, _snow_laden_atlas

    green = np.zeros((256, 256, 4), np.uint8)
    green[..., :3] = (69, 89, 45)  # mean leaf colour of the cedar atlas
    green[40:200, 40:200, 3] = 255
    for tag, cover in _WINTER_SNOW_COVER.items():
        out = np.asarray(_snow_laden_atlas(Image.fromarray(green, "RGBA"), cover, 3))
        leaf = out[40:200, 40:200, :3].astype(np.float32) / 255.0
        assert np.array_equal(out[..., 3], green[..., 3])
        white = leaf.min(axis=-1) > 0.75
        assert 0.5 * cover < white.mean() < 1.3 * cover, (tag, white.mean())
        assert np.array_equal(out[250, 3, :3], green[250, 3, :3]), "bark swatch must stay bare"


def test_ground_cover_drifts_cluster_and_leave_clearings():
    from scipy.spatial import cKDTree
    from simulature.world.scene_assembler import _GroundDrifts

    n, L = 160, 88.0
    ok = np.ones((n, n), bool)
    ok[:, :40] = False
    d = _GroundDrifts(np.ones((n, n)), ok, L, np.random.default_rng(1), cover=0.35)
    p = d.sample(3000)
    # Clark-Evans index over the eligible area: 1 for the uniform scatter this replaced, well below 1 when clumped
    r = cKDTree(p[:, :2]).query(p[:, :2], k=2)[0][:, 1].mean()
    area = 0.94 * L * (0.94 * L - (40 / 159 - 0.03) * L)
    assert r / (0.5 / math.sqrt(len(p) / area)) < 0.75
    assert (p[:, 0] > -0.5 * L + 39 / 159 * L).all(), "plants on ineligible ground"
    s = d.scales(p[:, 2])
    assert s.min() >= 0.48 and s.max() <= 1.72 and s[p[:, 2] > 0.7].mean() > 1.4 * s[p[:, 2] < 0.1].mean()


def test_crag_relief_spares_flats_water_and_trunks():
    from simulature.world.scene_assembler import _CRAG_RELIEF, _crag_relief

    x = np.linspace(-44.0, 44.0, 320)
    X, Z = np.meshgrid(x, x)
    H = np.where(X > 0.0, 0.75 * X, 0.0).astype(np.float32)
    slope = np.where(X > 0.0, 36.87, 0.0)
    water = ((X > 20.0) & (Z > 20.0)).astype(np.float32)
    for biome in _CRAG_RELIEF:
        dh, unit = _crag_relief(H, X, Z, slope, water, biome, np.array([[12.0, -10.0]]))
        assert not dh[slope <= 16.0].any() and not dh[water > 0.0].any()
        assert not dh[np.hypot(X - 12.0, Z + 10.0) < 0.9].any()
        steep = (X > 6.0) & (X < 36.0) & (Z < 10.0) & (Z > -36.0)
        assert np.abs(dh).max() <= _CRAG_RELIEF[biome][0] + 1e-6 and dh[steep].std() > 0.15 * _CRAG_RELIEF[biome][0], biome


def test_glb_shares_geometry_between_material_variants():
    import json
    import struct
    from PIL import Image
    from simulature.world.gltf_io import MeshBuilder, register_pbr_material, write_glb

    mats, imgs = [], []
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), np.uint8), "RGB")
    for k in range(2):
        register_pbr_material(mats, imgs, f"M{k}", im, im, im)
    a = MeshBuilder("A", 0)
    a.add_chunk(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.tile([0, 0, 1.0], (3, 1)), np.array([[0, 0], [1, 0], [0, 1.0]]), np.array([2, 0, 1]))
    b = MeshBuilder("B", 1)
    b.geometry_of = a
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.glb"
        info = write_glb([], [a, b], [(0, [0, 0, 0], [0, 0, 0, 1], 1.0), (1, [2, 0, 0], [0, 0, 0, 1], 1.0)], mats, imgs, path)
        raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20:20 + n])
    p0, p1 = (m["primitives"][0] for m in g["meshes"])
    assert p0["attributes"] == p1["attributes"] and p0["indices"] == p1["indices"] and (p0["material"], p1["material"]) == (0, 1)
    acc = g["accessors"][p0["indices"]]
    off = 20 + n + 8 + g["bufferViews"][acc["bufferView"]]["byteOffset"]
    assert acc["componentType"] == 5123 and np.frombuffer(raw, np.uint16, 3, off).tolist() == [2, 0, 1]
    assert info["unique_verts"] == 3 and info["unique_tris"] == 1


def test_hdr_sky_switches_the_procedural_clouds_off():
    from types import SimpleNamespace
    from unittest import mock
    from simulature.world import gltf_io

    light = gltf_io.WORLD_LIGHTS["golden_afternoon"]
    with tempfile.TemporaryDirectory() as td:
        hdr = Path(td) / "sky.hdr"
        hdr.write_bytes(b"#?RADIANCE")
        shots = [("a", (0, 2, 0), (1, 2, 0), 35.0, Path(td) / "a.png", 4, None, 0.5)]
        for env, cover in ((hdr, 0.0), (None, light.cloud_cover)):
            with mock.patch.object(gltf_io.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as run:
                gltf_io.run_world_rt_shots(Path(td) / "w.glb", light, shots, exe=Path(td) / "e.exe", env_map_path=env, env_intensity=9000.0)
            cmd = run.call_args[0][0]
            assert float(cmd[cmd.index("--cloud-cover") + 1]) == cover
            assert ("--env-map" in cmd) == (env is not None) and ("daylight" in run.call_args[1]["input"]) == (env is None)
    assert light.cloud_cover > 0.0


def test_froth_laces_nest_and_hit_their_coverage():
    from simulature.world.scene_assembler import _lace_froth_alphas

    covers = (0.10, 0.23, 0.38, 0.55)
    laces = _lace_froth_alphas(covers, res=256)
    for a, c in zip(laces, covers):
        assert abs(float((a > 0.5).mean()) - c) < 0.05, (c, float((a > 0.5).mean()))
    for sparse, dense in zip(laces[:-1], laces[1:]):
        assert bool((dense[sparse > 0.5] > 0.5).all())


def test_outcrops_are_rooted_and_never_grow_past_their_prototype():
    from simulature.terrain import build_alpine_crag_proto, build_sandstone_buttress_proto
    from simulature.world.scene_assembler import _fractured_outcrop, _lean_quat, _quat_rotate, _root_outcrop, sample_grid_barycentric_batch

    H, L = _hills()
    rng = np.random.default_rng(5)
    for proto in (build_alpine_crag_proto(9100), build_sandstone_buttress_proto(9100)):
        P0 = np.asarray(proto[0])
        P = _fractured_outcrop(proto, 9100, tile_m=2.4)[0]
        assert np.all(P.min(axis=0) > P0.min(axis=0) - 0.12) and np.all(P.max(axis=0) < P0.max(axis=0) + 0.12)
        toe = P[:, 1] <= P[:, 1].min() + 0.30 * np.ptp(P[:, 1])
        for x, z in rng.uniform(-30, 30, (30, 2)):
            scale, quat = tuple(rng.uniform(0.7, 2.0, 3)), _lean_quat(float(rng.uniform(0, 6.28)), *rng.uniform(-0.8, 0.8, 2), 0.5)
            y0, crown = _root_outcrop(H, L, x, z, quat, scale, P, 0.10)
            W = _quat_rotate(quat, P * np.array(scale)) + [x, y0, z]
            over = W[:, 1] - sample_grid_barycentric_batch(H, L, W[:, 0], W[:, 2])
            assert over[toe].max() < -0.0999 and abs(over.max() - crown) < 1e-6, "every toe vertex is buried"


def test_outcrops_stand_in_irregular_masses_and_not_in_rows():
    from simulature.world.scene_assembler import _outcrop_masses

    n, L = 161, 88.0
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    H = 0.7 * np.maximum(X, 0.0) + 0.3 * np.sin(0.4 * Z)
    keep = np.array([[20.0, 0.0, 4.0]])
    out = _outcrop_masses(H, L, (X > 4.0).astype(float), 36, np.random.default_rng(1), per_mass=7, reach_m=2.6, scale=(0.8, 1.6), keep_off=keep)
    P, S, mass = np.array([o[:2] for o in out]), np.array([o[3] for o in out]), np.array([o[4] for o in out])
    assert len(out) >= 28 and P[:, 0].min() > 3.0 and np.hypot(*(P - keep[0, :2]).T).min() > 4.0
    sizes = np.bincount(mass)
    assert sizes.max() >= 6 and sizes.min() <= 3, "whole faces beside single ribs"
    assert S.max() / S.min() > 3.0 and np.median(S.max(axis=1) / S.min(axis=1)) > 1.25, "the axes are scaled independently"
    # A row along the rim has nearly equal spacing and hardly any width across the slope
    big = P[mass == sizes.argmax()]
    ev = np.sort(np.linalg.eigvalsh(np.cov(big.T)))
    assert math.sqrt(ev[0]) > 0.6 and math.sqrt(ev[0] / ev[1]) > 0.15


def test_cliff_terrain_itself_is_benched_and_jointed():
    """The continuous surface carries the structure: beds end in ledges at one level, massive rock in planes, and seams stay shut."""
    from simulature.world.scene_assembler import _CLIFF_DETAIL_M, _CRAG_RELIEF, _crag_relief, _refine_cliff, _split_marked

    assert set(_CLIFF_DETAIL_M) == {"red_rock_desert", "volcanic_basalt_field", "tropical_rainforest", "alpine_cirque", "arctic_tundra_fjord", "yosemite_valley"} <= set(_CRAG_RELIEF)
    x = np.linspace(-44.0, 44.0, 320)
    X, Z = np.meshgrid(x, x)
    H = (0.75 * (X + 44.0)).astype(np.float32)
    dx = x[1] - x[0]
    core = (np.abs(X) < 36.0) & (np.abs(Z) < 36.0)
    for biome in _CLIFF_DETAIL_M:
        dh, _ = _crag_relief(H, X, Z, np.full_like(H, 36.87), np.zeros_like(H), biome)
        s = np.degrees(np.arctan(np.gradient((H + dh).astype(np.float64), dx, axis=1)))[core]
        assert abs(np.tan(np.radians(s)).mean() - 0.75) < 0.05, (biome, "the hill keeps its mean slope")
        assert np.quantile(s, 0.10) < 36.87 - 8.0 and np.quantile(s, 0.90) > 36.87 + 6.0, (biome, "treads and risers", np.quantile(s, [0.1, 0.9]))
        assert np.quantile(np.abs(dh[core]), 0.95) > 0.25, biome
        hole, _ = _crag_relief(H, X, Z, np.full_like(H, 36.87), np.zeros_like(H), biome, None, np.array([[5.0, 5.0, 6.0]]))
        assert not hole[np.hypot(X - 5.0, Z - 5.0) < 6.0].any(), "the gorge of a waterfall is spared"

    g = np.arange(30 * 30).reshape(30, 30)
    a, b, c, d = (q.ravel() for q in (g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]))
    T = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    zz, xx = np.meshgrid(np.arange(30) * 0.3, np.arange(30) * 0.3, indexing="ij")
    P = np.column_stack([xx.ravel(), 0.9 * xx.ravel(), zz.ravel()]).astype(np.float32)
    area = lambda Q, t: 0.5 * np.linalg.norm(np.cross(Q[t[:, 1]] - Q[t[:, 0]], Q[t[:, 2]] - Q[t[:, 0]]), axis=1).sum()
    A2, T2 = _split_marked(P.astype(np.float64), T, np.random.default_rng(0).random(len(T)) < 0.3)
    _, cnt = np.unique(np.sort(np.concatenate([T2[:, [0, 1]], T2[:, [1, 2]], T2[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
    assert cnt.max() == 2 and abs(area(A2, T2) - area(P.astype(np.float64), T)) < 1e-6
    # T-junctions would leave an inner edge with one triangle
    lone = np.unique(np.sort(np.concatenate([T2[:, [0, 1]], T2[:, [1, 2]], T2[:, [2, 0]]]), axis=1), axis=0)[cnt == 1]
    on_rim = lambda q: (np.abs(q[:, 0]) < 1e-9) | (np.abs(q[:, 0] - 8.7) < 1e-6) | (np.abs(q[:, 2]) < 1e-9) | (np.abs(q[:, 2] - 8.7) < 1e-6)
    assert on_rim(A2[lone[:, 0]]).all() and on_rim(A2[lone[:, 1]]).all()
    inner = ((xx > 0.1) & (xx < 8.6) & (zz > 0.1) & (zz < 8.6)).ravel()
    Q, T3, _ = _refine_cliff(P, T, np.ones((len(P), 3), np.float32), inner, 0.10, (2.0, 30.0, 1.8), 3)
    n_up = np.array([-0.9, 1.0, 0.0]) / math.hypot(0.9, 1.0)
    off = (Q - P[0]) @ n_up
    rim = on_rim(Q.astype(np.float64)) & (np.abs(off) < 1e-3)
    assert len(T3) > 1.5 * len(T) and np.abs(off).max() < 0.13 and off.std() > 0.015 and rim.sum() >= 4 * 29, "the seam does not move"


def test_nothing_hangs_in_the_air():
    from simulature.world.scene_assembler import _rooted_parts, _without_twigs

    def box(c, half):
        q = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * half + c
        t = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return q, t

    H, L = _hills()
    rooted, crumb = box([0.0, float(H[48, 48]), 0.0], [1.0, 1.0, 1.0]), box([8.0, float(H.max()) + 3.0, 0.0], [0.3, 0.1, 0.3])
    P = np.concatenate([rooted[0], crumb[0]]).astype(np.float32)
    I = np.concatenate([rooted[1], crumb[1] + 8]).ravel().astype(np.uint32)
    out = _rooted_parts((P, np.tile([0, 1, 0], (16, 1)).astype(np.float32), P[:, :2], I, np.ones((16, 4), np.float32)), H, L, min_tris=4)
    assert len(out[3]) == 36 and out[0][:, 0].max() <= 1.0, "only the rooted block remains"
    limb, twig = box([0.0, 2.0, 0.0], [0.05, 2.0, 0.05]), box([1.0, 2.0, 0.0], [0.006, 0.4, 0.006])
    P = np.concatenate([limb[0], twig[0]]).astype(np.float32)
    I = np.concatenate([limb[1], twig[1] + 8]).ravel().astype(np.uint32)
    out = _without_twigs((P, P, P[:, :2], I, np.ones((16, 4), np.float32)), 0.02)
    assert len(out[3]) == 36 and out[0][:, 0].max() < 0.1


def test_green_leaves_use_the_backlit_leaf_of_the_engine():
    """Replays the name rules of `gltf_loader.cpp`: green foliage gets flag 0.25 (`thinBacklitLeaf`), the red maple does not."""
    from simulature.validate import audit_material_name_routing
    from simulature.world.scene_assembler import _CUTICLE_ROUGHNESS, _FOLIAGE_MATERIAL, _cuticle_mr
    from PIL import Image

    def flag(name):
        n = name.lower()
        for keys, value in ((("ivyleaf", "moss", "leaf", "leaves"), 0.35), (("frond", "foliage", "canopy", "hedge", "cypress", "oak", "pine", "maple", "agave", "bush"), 0.32), (("grass", "shrub", "sorrel"), 0.25)):
            if any(k in n for k in keys):
                return value
        return 0.0

    for key, name in _FOLIAGE_MATERIAL.items():
        assert flag(name) == (0.35 if key == "maple" else 0.25), (key, name)
    assert {"pine", "redwood", "cedar", "oak", "alder", "aspen", "willow", "acacia", "mangrove", "bamboo", "palm", "maple"} <= set(_FOLIAGE_MATERIAL)
    assert flag("ConiferCrown_far") == flag("ConiferLitter_dry") == 0.0, "dead litter and whole crowns do not glow"
    audit = audit_material_name_routing([{"name": n} for n in _FOLIAGE_MATERIAL.values()])
    assert not (audit.get("flags") if isinstance(audit, dict) else audit), audit
    g = np.asarray(_cuticle_mr(Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), np.uint8), "RGB")))[..., 1] / 255.0
    assert _CUTICLE_ROUGHNESS == (0.42, 0.56) and g.min() > 0.415 and g.max() < 0.565


def test_vehicles_have_round_arches_and_smooth_flush_panels():
    from simulature.world.scene_assembler import _VEHICLE_SECTIONS, _WHEEL_ARCH_CLEARANCE, _dressed_vehicle

    for style, d in _VEHICLE_SECTIONS.items():
        car = _dressed_vehicle(style, (0.4, 0.4, 0.4), 9500)
        hw, wr, wb, R = d["hw"], d["wr"], d["wb"], _WHEEL_ARCH_CLEARANCE * d["wr"]
        P, N, _, I, _ = car["body"]
        P = P.astype(np.float64)
        T = I.reshape(-1, 3)
        side = np.abs(P[:, 0]) > 0.75 * hw
        r = np.hypot(np.abs(P[:, 2]) - wb, P[:, 1] - wr)
        assert r[side].min() > R - 0.013, (style, "the opening is clear down to the rolled lip")
        ang = np.degrees(np.arctan2(P[:, 1] - wr, np.abs(P[:, 2]) - wb))[side & (np.abs(r - R) < 0.013)]
        assert len(ang) > 100 and np.diff(np.sort(ang[(ang > 0) & (ang < 180)])).max() < 8.0, (style, "a full semicircle of edge")
        # Flank between the axles: no creases. Neighbouring normals of the skin turn by a few degrees at most
        c = P[T].mean(axis=1)
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        ok = np.linalg.norm(fn, axis=1) > 1e-7
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        y0, y1 = d["low"]
        q = ok & (c[:, 0] > 0.8 * hw) & (np.abs(c[:, 2]) < wb - R - 0.1) & (c[:, 1] > y0 + 0.12) & (c[:, 1] < y1 - 0.22)
        assert q.sum() > 60 and np.quantile(np.abs(fn[q, 2]), 0.95) < 0.12 and np.quantile(np.abs(fn[q, 0]), 0.05) > 0.85, style
        # Tyres stand inside the wings; lamps, grille and plates hug the nose
        tyre = np.abs(car["tire"][0][:, 0])[np.hypot(np.abs(car["tire"][0][:, 2]) - wb, car["tire"][0][:, 1] - wr) < 1.01 * wr]
        wing = np.abs(P[side & (np.abs(r - R) < 0.013) & (P[:, 1] > wr + 0.9 * R), 0])
        assert np.median(wing) - 0.06 < tyre.max() < np.median(wing), (style, tyre.max(), np.median(wing))
        assert car["metal"][0][:, 2].max() < P[:, 2].max() + 0.03 and car["head_light"][0][:, 2].max() < P[:, 2].max() + 0.03, style
        assert car["metal"][0][:, 2].min() > P[:, 2].min() - 0.03 and car["metal"][0][:, 1].min() > -0.01, style
        assert sum(len(p[0]) for p in car.values()) < 60000, style


def test_waterfall_breaks_up_on_its_way_down():
    from simulature.world.scene_assembler import _waterfall_froth_alphas, _waterfall_ripple_normal

    lip, mid, foot = _waterfall_froth_alphas((0.16, 0.32, 0.50), res=256)
    cover = [float((a >= 0.5).mean()) for a in (lip, mid, foot)]
    assert cover[0] < 0.16 < 0.20 < cover[1] < 0.33 < cover[2] < 0.51, cover
    assert ((lip < 0.5) | (mid >= 0.5)).all() and ((mid < 0.5) | (foot >= 0.5)).all(), "strands run on from class to class"
    m = (foot >= 0.5).astype(float)
    across, down = np.abs(np.diff(m, axis=1)).mean(), np.abs(np.diff(m, axis=0)).mean()
    assert across > 3.0 * down, "strands are long along the fall"
    assert m[:, :8].mean() < 0.4 * m[:, 100:156].mean(), "the sheet frays at its edges"
    n = np.asarray(_waterfall_ripple_normal(), np.float32) / 127.5 - 1.0
    assert n[..., 0].std() > 2.0 * n[..., 1].std() > 0.0 and n[..., 2].min() > 0.3


def test_depth_of_field_shots_get_a_session_of_their_own():
    from types import SimpleNamespace
    from unittest import mock
    from simulature.world import gltf_io

    light = gltf_io.WORLD_LIGHTS["clear_day"]
    ok = SimpleNamespace(returncode=0, stdout="", stderr="")

    def sessions(shots):
        with mock.patch.object(gltf_io.subprocess, "run", return_value=ok) as run:
            gltf_io.run_world_rt_shots(Path(td) / "w.glb", light, shots, exe=Path(td) / "e.exe")
        return [(c[0][0], [ln.split()[1] for ln in c[1]["input"].splitlines() if ln.startswith("png")]) for c in run.call_args_list]

    with tempfile.TemporaryDirectory() as td:
        def shot(k, *tail):
            return (k, (0, 2, 0), (0, 1, 3), 40.0, Path(td) / f"{k}.png", 4, None, *tail)

        # 7-, 8- and 9-element tuples mix freely; the shallow shot sits between two deep ones
        out = sessions([shot("a"), shot("m", None, 2.8), shot("b", None), shot("c", None, None)])
        assert [[Path(p).stem for p in names] for _, names in out] == [["a", "b", "c"], ["m"]]
        deep, shallow = (cmd for cmd, _ in out)
        assert "--dof" not in deep and "--fstop" not in deep
        assert "--dof" in shallow and float(shallow[shallow.index("--fstop") + 1]) == 2.8
        assert [a for a in shallow if a not in ("--dof", "--fstop", "2.8")] == deep, "only the aperture may differ"
        assert len(sessions([shot("a"), shot("b", None)])) == 1
        # A shot under closed crowns is exposed longer; nothing else about its session changes
        normal, longer = (cmd for cmd, _ in sessions([shot("a", None, None, 1.0), shot("i", None, None, 1.7)]))
        k = normal.index("--exp-comp") + 1
        assert abs(float(longer[k]) - 1.7 * float(normal[k])) < 2e-3 and normal[:k] + normal[k + 1:] == longer[:k] + longer[k + 1:]


def test_renders_use_the_engine_that_holds_exposure_when_the_aperture_opens():
    import os
    from unittest import mock
    from simulature.world import gltf_io

    env = {k: v for k, v in os.environ.items() if k != "CYBRVYBE_ENGINE_EXE"}
    with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(gltf_io.Path, "is_file", return_value=True):
        assert "cybrvybe-engine" in gltf_io.find_engine_exe().parts


def test_ground_sunlight_matches_the_shadow_length_of_a_wall():
    from simulature.world.cameras import ground_sunlight

    n, L = 161, 80.0
    x = np.linspace(-L / 2, L / 2, n)
    H = np.zeros((n, n), np.float32)
    # Sun from +x at 30 deg: a 6 m wall whose shaded face is at x = 10 throws a 10.4 m shadow towards -x
    lit = ground_sunlight(H, L, (math.cos(math.radians(30)), 0.5, 0.0), shade_boxes=((10.0, 14.0, -40.0, 40.0, 6.0),))
    dark = x[(lit[n // 2] < 0.5) & (x < 9.5)]
    assert abs((10.0 - dark.min()) - 6.0 / math.tan(math.radians(30))) < 1.2, dark.min()
    assert lit[n // 2][x < -3.0].min() == 1.0 and lit[n // 2][x > 15.5].min() == 1.0
    # A crown lets some light through, but never adds any
    crown = np.random.default_rng(0).normal([0.0, 5.0, 0.0], 0.8, (80, 3))
    fol = np.concatenate([crown, np.zeros((80, 2))], axis=1).astype(np.float32)
    dappled = ground_sunlight(H, L, (math.cos(math.radians(30)), 0.5, 0.0), foliage_pts=fol)
    assert dappled.max() <= 1.0 and dappled.min() < 0.3 and dappled[:, x > 5.0].min() > 0.95


def test_eye_level_and_macro_views_stand_in_the_light():
    from simulature.world.cameras import compute_biome_six_views, ground_sunlight

    n, L = 121, 72.0
    H = np.zeros((n, n), np.float32)
    rng = np.random.default_rng(8)
    sun = (0.60, 0.42, 0.0)
    # A street wall shades everything between x = 4 and x = 20; plants, trees and the wash lie on both sides
    wall = ((20.0, 26.0, -36.0, 36.0, 11.2),)
    t_xz = rng.uniform(-32, 32, (26, 2)).astype(np.float32)
    lit = ground_sunlight(H, L, sun, shade_boxes=wall)

    def share(c, reach):
        p, t = np.array(c.pos_yup)[[0, 2]], np.array(c.target_yup)[[0, 2]]
        v = (t - p) / np.linalg.norm(t - p)
        q = p + v * np.linspace(1.0, reach, 12)[:, None]
        i = np.clip(np.rint((q / L + 0.5) * (n - 1)), 0, n - 1).astype(int)
        return float(lit[i[:, 1], i[:, 0]].mean())

    cams = {c.key: c for c in compute_biome_six_views(
        H, L, tree_xz=t_xz, tree_h=np.full(26, 6.0, np.float32), tree_dbh=np.full(26, 0.3, np.float32),
        understory_xz=rng.uniform(-26, 26, (90, 2)).astype(np.float32), shade_boxes=wall, sun_dir_yup=sun, foliage_pts=np.array([[0.0, 90.0, 0.0, 0.0, 0.0]], np.float32),
    )}
    eye = {k: share(cams[k], 14.0) for k in ("inside_eye_level_a", "inside_eye_level_b")}
    assert min(eye.values()) > 0.75, eye
    assert share(cams["ground_macro"], 4.0) == 1.0
    # Callers that only know the terrain and the trees still get their six views
    assert len(compute_biome_six_views(H, L, tree_xz=t_xz, tree_h=np.full(26, 6.0, np.float32))) == 6


def _gorge(n: int = 121, L: float = 84.0) -> tuple[np.ndarray, np.ndarray, float]:
    """A pool of 9 m radius at y = 0 under a 27 deg slope with one channel coming down from +x."""
    x = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(x, x)
    H = np.maximum(0.52 * (np.hypot(X, Z) - 9.0), -2.4)
    flow = 1.0 + 40.0 * np.exp(-((Z / 1.5) ** 2)) * (X > 0.0)
    return H.astype(np.float32), flow, L


def test_waterfall_ledge_grows_out_of_the_hill_under_the_water():
    from simulature.terrain import build_waterfall_cliff_ledge_proto, build_waterfall_column_mesh
    from simulature.world.scene_assembler import _fall_headwall, _ledge_transform, sample_grid_barycentric_batch

    H, flow, L = _gorge()
    n = H.shape[0]
    wf = build_waterfall_column_mesh(H, flow, L / (n - 1), L, water_level_m=0.0, ledge_drop_m=4.6, return_meta=True)
    m = wf["meta"][0]
    lip, d = np.array(m["lip_xyz"]), np.array(m["dir_xz"])
    P0 = np.asarray(build_waterfall_cliff_ledge_proto(seed=9600, width_m=max(6.4, 2.4 * m["width_m"]), drop_m=m["drop_m"], overhang_m=1.45)[0], np.float64)
    P, N = _ledge_transform(P0, np.tile([0.0, 0.0, 1.0], (len(P0), 1)), m)
    # Local +z is the flow, the origin is the lip, and the rotation is rigid
    assert np.allclose(N[:, [0, 2]], d, atol=1e-6) and np.allclose(N[:, 1], 0.0)
    assert np.allclose((P - lip)[:, [0, 2]] @ d, P0[:, 2], atol=1e-5) and np.allclose(P[:, 1] - lip[1], P0[:, 1], atol=1e-5)
    assert P[:, 1].min() < -1.0, "the plinth stands on the bed of the pool"

    H2 = _fall_headwall(H, L, m)
    s = np.linspace(-L / 2, L / 2, n)
    X, Z = np.meshgrid(s, s)
    along, across = (X - lip[0]) * d[0] + (Z - lip[2]) * d[1], np.abs(-(X - lip[0]) * d[1] + (Z - lip[2]) * d[0])
    assert (H2 >= H).all() and np.array_equal(H2[along > -0.6], H[along > -0.6]), "nothing may be built in front of the lip"
    # Without the headwall the ledge is a stage flat: the hill behind it only reaches the lip ~12 m further back
    back = (along < -3.0) & (along > -7.0) & (across < 2.0)
    assert (H[back] < lip[1] - 1.5).all() and (np.abs(H2[back] - lip[1]) < 0.7).all()
    # The free jet touches neither the ground nor the headwall before it reaches the pool
    C = np.asarray(wf["curtain"][0], np.float64)
    a = (C[:, [0, 2]] - lip[[0, 2]]) @ d
    g = sample_grid_barycentric_batch(H2, L, C[:, 0], C[:, 2])
    air = (a > 0.1) & (C[:, 1] > 0.3)
    assert (C[air, 1] > g[air]).all() and (C[a < -2.0, 1] > g[a < -2.0] - 0.02).mean() > 0.6


def test_a_view_faces_the_waterfall_without_obstruction():
    from simulature.terrain import build_waterfall_column_mesh
    from simulature.world.cameras import _ray_clear_of_terrain, compute_biome_six_views

    H, flow, L = _gorge()
    n = H.shape[0]
    m = build_waterfall_column_mesh(H, flow, L / (n - 1), L, water_level_m=0.0, ledge_drop_m=4.6, return_meta=True)["meta"][0]
    lip, imp = np.array(m["lip_xyz"]), np.array(m["impact_xyz"])
    rng = np.random.default_rng(4)
    t_xz = rng.uniform(-38, 38, (70, 2))
    t_xz = t_xz[(np.hypot(*t_xz.T) > 11.0) & (np.hypot(*(t_xz - lip[[0, 2]]).T) > 5.0)].astype(np.float32)
    W = np.where(H < 0.0, 0.0, -np.inf).astype(np.float32)
    cams = compute_biome_six_views(
        H, L, water_mask=(H < 0.0).astype(np.float32), water_surface_m=W, tree_xz=t_xz, tree_h=np.full(len(t_xz), 7.0, np.float32),
        tree_dbh=np.full(len(t_xz), 0.3, np.float32), fall_xyz=np.linspace(lip, imp, 9),
    )
    seen = []
    for c, tan_h in zip(cams[1:4], (0.5, 0.5, 0.64)):
        p, v = np.array(c.pos_yup), np.array(c.target_yup) - np.array(c.pos_yup)
        v /= np.linalg.norm(v)
        r = np.array([-v[2], 0.0, v[0]]) / math.hypot(v[0], v[2])
        rel = np.stack([lip, 0.5 * (lip + imp), imp + [0.0, 0.4, 0.0]]) - p
        in_frame = (np.abs(rel @ r) < tan_h * (rel @ v)).all() and (np.abs(rel @ np.cross(r, v)) < 0.625 * tan_h * (rel @ v)).all()
        faces = (p - lip)[[0, 2]] @ np.array(m["dir_xz"]) / np.linalg.norm((p - lip)[[0, 2]]) > 0.35
        clear = _ray_clear_of_terrain(H, L, p, p + 0.93 * rel[1], min_margin=0.1)
        seen.append(bool(in_frame and faces and clear))
    assert sum(seen) >= 2, seen


def test_open_ocean_is_opaque_and_joins_the_shallows_in_colour():
    from simulature.world.scene_assembler import _PELAGIC_ALBEDO, _ocean_ring_surface, _water_leaving_albedo

    att, bed = np.array([0.24, 0.68, 0.80]), np.array([0.40, 0.34, 0.26])
    deep = np.array(_PELAGIC_ALBEDO["coastal_bluff"])
    a = _water_leaving_albedo(np.array([0.0, 0.5, 1.5, 4.0, 60.0]), att, 1.9, bed, deep)
    assert np.allclose(a[0], bed, atol=1e-6) and np.allclose(a[-1], deep, atol=1e-3)
    assert (np.diff(a, axis=0) <= 1e-9).all(), "deeper water never gets brighter over a bright bed"

    clear = {"normalTexture": {"scale": 1.0}, "pbrMetallicRoughness": {"roughnessFactor": 1.0}, "doubleSided": True,
             "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.86}, "KHR_materials_volume": {}, "KHR_materials_ior": {"ior": 1.333}, "KHR_materials_clearcoat": {"clearcoatFactor": 0.75}}}
    mss_res, mss_sub = 0.026, 0.008
    r_max = 0.034 ** 0.25
    d = [2.0, 8.0, 17.0, 31.0, 53.0, 86.0, 136.0, 216.0, 352.0, 900.0]
    for first in (4, 5):
        rough = []
        for ri, off in enumerate(d):
            m = _ocean_ring_surface(clear, off, mss_res, mss_sub, r_max, opaque=ri >= first)
            rough.append(m["pbrMetallicRoughness"]["roughnessFactor"] * r_max)
            ext = m["extensions"]
            assert ext["KHR_materials_ior"]["ior"] == 1.333
            if ri < first:
                assert ext["KHR_materials_transmission"]["transmissionFactor"] == 0.86 and rough[-1] * 1.06 < 0.03
            else:
                assert not {"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_clearcoat"} & set(ext)
                assert 0.06 < rough[-1] and rough[-1] * 1.06 < 0.26, "above 0.26 the engine drops the denoised reflection pass"
        assert (np.diff(rough) >= 0.0).all() and np.diff(rough[first:]).max() < 0.12, rough
    assert clear["extensions"]["KHR_materials_transmission"]["transmissionFactor"] == 0.86, "the shared base material must not change"


def test_terrain_layers_meet_in_the_same_tone():
    from scipy.spatial import cKDTree
    from simulature.world.scene_assembler import _blend_layer_seams, _build_terrain_multilayer_1to1

    n, ext = 96, 40.0
    g = np.linspace(-ext / 2, ext / 2, n, dtype=np.float32)
    X, Z = np.meshgrid(g, g)
    H = 2.0 * np.exp(-(X**2 + Z**2) / 60.0) + 9.0 / (1.0 + np.exp(-(X - 12.0) * 1.2))
    r = np.hypot(X + 6.0, Z)
    ch = _build_terrain_multilayer_1to1(
        H.astype(np.float32), ext, water_mask=np.clip(1.4 - r / 6.0, 0.0, 1.0).astype(np.float32), riparian_mask=np.clip(1.8 - r / 6.0, 0.0, 1.0).astype(np.float32),
        snow_mask=None, wildfire_scar=None, tree_xz_dbh=[], biome_name="test")
    layers = {k: ch[k] for k in ("ground", "riparian", "bed", "cliff")}
    tex = {"ground": np.array([0.10, 0.07, 0.04]), "riparian": np.array([0.22, 0.20, 0.16]), "bed": np.array([0.16, 0.16, 0.15]), "cliff": np.array([0.30, 0.29, 0.28])}
    out, toe = _blend_layer_seams(layers, tex, band_m=1.5)
    before = {k: tex[k] * v[4][:, :3] for k, v in layers.items()}
    after = {k: tex[k] * v[4][:, :3] for k, v in out.items()}
    assert all(np.array_equal(out[k][0], layers[k][0]) and np.array_equal(out[k][3], layers[k][3]) for k in layers), "only colours change"
    n_seam = 0
    for a, b in (("ground", "riparian"), ("riparian", "bed"), ("ground", "cliff")):
        dist, j = cKDTree(out[b][0]).query(out[a][0])
        i = np.nonzero(dist < 1e-5)[0]
        n_seam += len(i)
        assert np.abs(np.log(after[a][i] / after[b][j[i]])).max() < 0.05 < np.abs(np.log(before[a][i] / before[b][j[i]])).mean(), (a, b)
    assert n_seam > 100
    far = cKDTree(np.concatenate([v[0] for k, v in layers.items() if k != "ground"])).query(layers["ground"][0])[0] > 1.6
    assert far.any() and np.array_equal(out["ground"][4][far], layers["ground"][4][far])
    # The toe line runs along the foot of the escarpment, for the scree that collects there
    assert len(toe) > 10 and (np.abs(toe[:, 0] - 12.0) < 6.0).all()


def test_background_conifers_are_tiered_spires():
    """Distant conifers taper towards the top, keep a dense crown at every level and are neither rings on a pole nor cones."""
    from simulature.world.scene_assembler import _CROWN_FORMS, _conifer_crown, _conifer_stem, _crown_radius, _needle_tuft_crown, _stem_axis

    h = 18.0
    for sp, forms in _CROWN_FORMS.items():
        profiles = []
        for k, form in enumerate(forms):
            boughs, depth = _conifer_crown(form, h, 7100 + k)
            P = np.array([b[1] for b in boughs])
            axis = np.array([_stem_axis(h, 7100 + k)(y) for y in P[:, 1]])
            dx, dz = P[:, 0] - axis[:, 0], P[:, 2] - axis[:, 1]
            rad, y = np.hypot(dx, dz), P[:, 1] / h
            t = (y - form.base) / (1.0 - form.base)
            outer = lambda a, b: float(np.quantile(rad[(t > a) & (t <= b)], 0.9))
            assert outer(0.05, 0.45) > 1.08 * outer(0.55, 0.80) and outer(0.05, 0.45) > 1.6 * outer(0.93, 1.05), (sp, k)
            assert y.max() > 0.95 and rad[y > 0.98].max() < 0.12 * h, (sp, k)
            # No bare stick: every 6 % of the crown carries foliage on at least three of four sides
            quarter = ((np.arctan2(dz, dx) + math.pi) // (0.5 * math.pi)).astype(int) % 4
            for a in np.arange(0.0, 0.90, 0.06):
                q = (t > a - 0.03) & (t <= a + 0.09)
                assert q.sum() >= 5 and len(set(quarter[q])) >= 3, (sp, k, round(a, 2))
            # Not mechanical: limbs do not line up in rings, and the two sides of the crown differ
            tips = rad > 0.6 * _crown_radius(form, np.clip(t, 0.0, 1.0)) * h
            hist = np.histogram(t[tips], np.linspace(0.0, 0.9, 40))[0]
            assert (hist > 0).mean() > 0.55, (sp, k, "whorls with gaps between them")
            sides = [np.quantile(rad[(quarter == q) & (t < 0.6)], 0.9) for q in range(4)]
            assert max(sides) > 1.05 * min(sides), (sp, k)
            assert depth.min() >= 0.0 and depth.max() <= 1.0 and depth[rad < 0.3 * rad.max()].mean() > depth[rad > 0.8 * rad.max()].mean() + 0.3
            profiles.append((form.base, outer(0.75, 0.92) / outer(0.05, 0.45)))
        assert np.ptp([p[0] for p in profiles]) > 0.12 and np.ptp([p[1] for p in profiles]) > 0.10, (sp, "one silhouette for all")
    boughs, depth = _conifer_crown(_CROWN_FORMS["ponderosa_pine"][0], h, 7100)
    pos, _, _, _, col = _needle_tuft_crown(boughs, h, np.random.default_rng(2), 0.0, depth)
    assert len(pos) < 45000 and pos[:, 1].max() > 0.95 * h
    inner = np.repeat(depth, 3 * 64)
    assert col[inner > 0.8, 1].mean() < 0.7 * col[inner < 0.2, 1].mean(), "the core of the crown traps light"
    P, _, _, _, C = _conifer_stem(h, 0.5, 7100, 0.34)
    top, foot = P[P[:, 1] > 0.9 * h].mean(axis=0), P[P[:, 1] < 0.02 * h].mean(axis=0)
    assert np.hypot(*(top - foot)[[0, 2]]) > 0.1 and C[P[:, 1] > 0.6 * h, 0].max() < 0.5 < C[P[:, 1] < 0.2 * h, 0].min()


def test_car_cabins_are_visible_through_smooth_glass():
    from PIL import Image
    import io
    from simulature.world.scene_assembler import _dressed_vehicle, _register_vehicle_materials

    mats, imgs = [], []
    auto = _register_vehicle_materials(mats, imgs, 0)
    g = mats[auto["glass"]]
    assert g["extensions"]["KHR_materials_transmission"]["transmissionFactor"] > 0.5
    rough = np.asarray(Image.open(io.BytesIO(imgs[g["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]])), np.float32)[..., 1] / 255.0
    assert rough.max() < 0.025
    for style in ("sedan", "suv", "van"):
        car = _dressed_vehicle(style, (0.4, 0.4, 0.4), 9500)
        assert car["glass"][4][:, :3].max() < 0.75 and car["glass"][4][:, :3].min() > 0.15, "smoked, neither clear nor black"

        def first_hit(part, o, v):
            P, _, _, I, _ = car[part]
            a, b, c = (P[I.reshape(-1, 3)[:, k]].astype(np.float64) for k in range(3))
            e1, e2 = b - a, c - a
            h = np.cross(v, e2)
            det = np.einsum("ij,ij->i", e1, h)
            det = np.where(np.abs(det) < 1e-12, np.nan, det)
            s = o - a
            u = np.einsum("ij,ij->i", s, h) / det
            q = np.cross(s, e1)
            w, t = (q @ v) / det, np.einsum("ij,ij->i", e2, q) / det
            t = t[(u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)]
            return float(t.min()) if len(t) else math.inf

        # From the pavement in front of the car, over the bonnet, at the driver's headrest
        head = np.array([0.36, 1.30, 0.0]) if style == "sedan" else np.array([0.36, 1.46, 0.0]) if style == "suv" else np.array([0.36, 1.62, 0.75])
        o = np.array([1.3, 1.62, 5.5])
        v = (head - o) / np.linalg.norm(head - o)
        t = {k: first_hit(k, o, v) for k in ("glass", "tire", "body")}
        assert t["glass"] < t["tire"] < t["body"], (style, t)


def test_storefront_props_leave_the_road_and_walkways_clear():
    from simulature.world.scene_assembler import _cafe_spots, _two_sided

    taken = np.array([[-10.4, z] for z in (-17.8, -11.4, -5.2, 5.2, 11.4, 17.8)] + [[-13.8, z + a] for z in (-12.5, -5.5, 5.5, 12.5) for a in (-1.6, 0.0, 1.6)])
    spots = _cafe_spots(taken, side=-1.0, z_max=21.0, n=3)
    assert len(spots) == 3
    for x, z in spots:
        assert 9.6 < abs(x) < 18.4 and abs(z) > 3.4, "neither on the road nor in front of the crossing"
        assert np.hypot(*(taken - [x, z]).T).min() > 1.5
    assert min(math.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(spots) for b in spots[:i]) > 3.0

    P = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1.0]], np.float32)
    front = np.array([[0, 2, 1], [0, 3, 2]])
    pos, nrm, _, idx, _ = _two_sided(P, P[:, [0, 2]], np.concatenate([front, front[:, ::-1]]).ravel(), np.ones((4, 4), np.float32))
    T = idx.reshape(-1, 3)
    fn = np.cross(pos[T[:, 1]] - pos[T[:, 0]], pos[T[:, 2]] - pos[T[:, 0]])
    assert len(T) == 4 and (np.einsum("ij,ij->i", fn, nrm[T[:, 0]]) > 0.0).all(), "each side is lit by its own normal"


def test_glb_vertex_colours_are_compact_and_exact():
    import json
    import struct
    from PIL import Image
    from simulature.world.gltf_io import MeshBuilder, register_pbr_material, write_glb

    mats, imgs = [], []
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), np.uint8), "RGB")
    register_pbr_material(mats, imgs, "M", im, im, im)
    rng = np.random.default_rng(1)
    cols = {"sdr": rng.uniform(0.0, 1.0, (30, 4)).astype(np.float32), "hdr": rng.uniform(0.0, 3.0, (30, 4)).astype(np.float32),
            "bright": rng.uniform(0.3, 1.0, (30, 4)).astype(np.float32)}  # 8 bits resolve better than 1 % above 0.25
    mbs = []
    for k, c in cols.items():
        mb = MeshBuilder(k, 0)
        mb.add_chunk(rng.normal(size=(30, 3)), np.tile([0, 0, 1.0], (30, 1)), rng.uniform(size=(30, 2)), np.arange(30), c)
        mbs.append(mb)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "t.glb"
        write_glb(mbs, [], [], mats, imgs, path)
        raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20:20 + n])
    for m in g["meshes"]:
        acc = g["accessors"][m["primitives"][0]["attributes"]["COLOR_0"]]
        off = 28 + n + g["bufferViews"][acc["bufferView"]]["byteOffset"]
        if m["name"] == "sdr":
            assert acc["componentType"] == 5123 and acc["normalized"] is True
            got = np.frombuffer(raw, np.uint16, 120, off).reshape(30, 4) / 65535.0
        elif m["name"] == "bright":
            assert acc["componentType"] == 5121 and acc["normalized"] is True
            got = np.frombuffer(raw, np.uint8, 120, off).reshape(30, 4) / 255.0
            assert np.abs(got - cols["bright"]).max() < 0.5001 / 255.0
            continue
        else:
            assert acc["componentType"] == 5126  # factors above 1 brighten the texture and do not fit a normalized integer
            got = np.frombuffer(raw, np.float32, 120, off).reshape(30, 4)
        assert np.abs(got - cols[m["name"]]).max() < 1e-5
        assert off % 4 == 0


def test_ground_grass_keeps_off_the_ground_lenses():
    from simulature.world.scene_assembler import _GRASS_LENS_CLEAR_M, _clear_of_lenses

    lenses = np.array([[31.11, 13.0], [-4.0, 7.0]])
    xz = np.array([[31.06, 13.04], [30.98, 12.35], [31.11, 13.0 - _GRASS_LENS_CLEAR_M - 0.01], [-4.2, 7.9], [0.0, 0.0]])
    assert _clear_of_lenses(xz, lenses, _GRASS_LENS_CLEAR_M).tolist() == [False, False, True, False, True]
    assert _clear_of_lenses(np.zeros((0, 2)), lenses, 1.0).shape == (0,)
    # The cleared disc must stay out of the picture: the macro (0.92 m up, aimed 0.60 m lower at 2.85 m; 40 mm lens on
    # a 36 mm wide 16:10 frame) first sees the ground beyond it
    bottom = math.atan2(0.60, 2.85) + math.atan(0.5 * 36.0 / 1.6 / 40.0)
    assert _GRASS_LENS_CLEAR_M < 0.92 / math.tan(bottom)


def test_cambium_manifold_has_outward_winding_and_displacement():
    """Surface-Nets cambium manifold must have strictly outward winding so plates displace OUT and fissures carve IN."""
    from simulature.flora.cambium_manifold import build_cambium_manifold_and_twigs

    pos = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.45, 0.0],
        [0.0, 0.90, 0.0],
        [0.35, 1.35, 0.0],
        [-0.35, 1.35, 0.0],
    ], dtype=np.float32)
    par = np.array([-1, 0, 1, 2, 2], dtype=np.int32)
    rads = np.array([0.14, 0.12, 0.10, 0.06, 0.06], dtype=np.float32)
    ord_arr = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    dead = np.zeros(len(pos), dtype=bool)

    def _signed_vol(p: np.ndarray, idx: np.ndarray) -> float:
        t = idx.reshape(-1, 3)
        p0 = p[t[:, 0]].astype(np.float64)
        p1 = p[t[:, 1]].astype(np.float64)
        p2 = p[t[:, 2]].astype(np.float64)
        return float((p0 * np.cross(p1, p2)).sum() / 6.0)

    hi_plate = np.ones((32, 32), dtype=np.float32)
    lo_fissure = np.zeros((32, 32), dtype=np.float32)
    m_flat = build_cambium_manifold_and_twigs(pos, par, rads, ord_arr, dead, [], hi_plate, bark_depth_mm=0.0, voxel_m=0.03)
    m_plate = build_cambium_manifold_and_twigs(pos, par, rads, ord_arr, dead, [], hi_plate, bark_depth_mm=18.0, voxel_m=0.03)
    m_fiss = build_cambium_manifold_and_twigs(pos, par, rads, ord_arr, dead, [], lo_fissure, bark_depth_mm=18.0, voxel_m=0.03)

    v_flat = _signed_vol(m_flat.manifold_pos, m_flat.manifold_idx)
    v_plate = _signed_vol(m_plate.manifold_pos, m_plate.manifold_idx)
    v_fiss = _signed_vol(m_fiss.manifold_pos, m_fiss.manifold_idx)
    assert v_flat > 0.02, f"expected strictly positive outward signed volume, got {v_flat}"
    assert v_plate > v_flat > v_fiss > 0.01, f"bark displacement inverted: plate={v_plate:.5f}, flat={v_flat:.5f}, fiss={v_fiss:.5f}"

    mid = (m_flat.manifold_pos[:, 1] > 0.25) & (m_flat.manifold_pos[:, 1] < 0.70)
    radial_dot = (m_flat.manifold_nrm[mid, 0] * m_flat.manifold_pos[mid, 0]
                  + m_flat.manifold_nrm[mid, 2] * m_flat.manifold_pos[mid, 2])
    assert float((radial_dot > 0.0).mean()) > 0.98, "mid-trunk normals must point radially outward"


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    t_all = time.perf_counter()
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"  [PASS] {name} ({time.perf_counter() - t0:.2f}s)")
    print(f"[PASS] {len(tests)}/{len(tests)} audit regressions in {time.perf_counter() - t_all:.1f}s")
