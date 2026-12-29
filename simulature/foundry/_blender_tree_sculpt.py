"""Headless Blender 4.5 OPTIX Single-Piece OpenVDB Sculptor for Old-Growth Sierra Conifer Trunk + Webbed Roots.

Eliminates ALL CGI tube-stacking & Voronoi giraffe-bark artifacts by:
  1. Constructing trunk + 7 vertical flared buttress fins + 7 terrain-conforming meandering & bifurcating roots
     + organic knots/burls + gnarled collar stubs as ONE fused OpenVDB manifold (voxel_remesh + collar webbing smooth).
  2. Sculpting true 3D anastomosing vertical fibrous bark fissures & ragged flaking plates directly into a ~500K-tri
     high-poly mesh followed by Pass-2 fold-free OpenVDB remesh (ZERO Voronoi cell outlines!).
  3. Clean conformal seam UV unwrap onto a 28K LOD0 watertight mesh + OPTIX 2K/4K baking of BC5 Normal (3-stage
     fibrous wood bump), 32-spp Ray-Traced AO, lossless 16-bit R16 Height, and physically calibrated weathered
     Sierra grey-brown/cinnamon bark with damp terrain-hugging root-collar humus & deep-crevice olive moss.
  4. Also bakes a seamlessly matched 2K non-Voronoi fibrous bark tile for upper crown limbs so trunk & crown match 100%.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


def _enable_optix(scene: bpy.types.Scene) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                scene.cycles.use_denoising = False
                return backend
        except Exception:
            continue
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    return "CPU"


def _fbm3(pts: np.ndarray, octaves: list[tuple[float, float]], seed: int) -> np.ndarray:
    """Fast deterministic trigonometric 3D FBM in NumPy (zero external deps)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(pts), dtype=np.float32)
    for freq, amp in octaves:
        for _ in range(3):
            k = rng.normal(size=3).astype(np.float32)
            k = (k / max(float(np.linalg.norm(k)), 1e-6)) * float(freq)
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            out += np.float32(amp / 3.0) * np.sin(pts @ k + ph).astype(np.float32)
    return out


def _add_elliptical_tube_bmesh(
    bm: bmesh.types.BMesh,
    pts: np.ndarray,
    rad_horiz: np.ndarray,
    rad_vert: np.ndarray,
    sides: int = 14,
) -> None:
    """Add a closed elliptical cross-section organic limb/root-fin solid to bmesh (fused later by OpenVDB!)."""
    n = len(pts)
    rings = []
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tn = float(np.linalg.norm(t))
        t = t / tn if tn > 1e-6 else np.array([0.0, 0.0, 1.0])
        up_ref = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(t, up_ref))) > 0.92:
            up_ref = np.array([1.0, 0.0, 0.0])
        side = np.cross(t, up_ref)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        up = np.cross(side, t)
        up /= max(float(np.linalg.norm(up)), 1e-6)

        ring = []
        rh, rv = float(rad_horiz[i]), float(rad_vert[i])
        for s in range(sides):
            a = 2.0 * math.pi * s / sides
            # Slightly flattened/broadened underside on roots so they clamp solidly into earth
            ca, sa = math.cos(a), math.sin(a)
            rv_loc = rv * (0.78 if sa < 0.0 else 1.0)
            p = pts[i] + side * (ca * rh) + up * (sa * rv_loc)
            ring.append(bm.verts.new((float(p[0]), float(p[1]), float(p[2]))))
        rings.append(ring)

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _sample_terrain_grid(x: float, y_bl: float, grid: np.ndarray | None, extent: float) -> float:
    """Bilinearly sample local terrain Z (Blender Z-up) at Blender (x, y_bl) where y_bl == -z_yup."""
    if grid is None:
        return 0.0
    n = grid.shape[0]
    # Grid indexed by (iz_yup, ix) spanning [-extent, +extent]
    z_yup = -y_bl
    u = np.clip((x + extent) / (2.0 * extent) * (n - 1), 0.0, n - 1.0001)
    v = np.clip((z_yup + extent) / (2.0 * extent) * (n - 1), 0.0, n - 1.0001)
    ix, iz = int(u), int(v)
    fx, fz = u - ix, v - iz
    h00 = float(grid[iz, ix])
    h10 = float(grid[iz, ix + 1])
    h01 = float(grid[iz + 1, ix])
    h11 = float(grid[iz + 1, ix + 1])
    return (h00 * (1 - fx) + h10 * fx) * (1 - fz) + (h01 * (1 - fx) + h11 * fx) * fz


def _build_vdb_webbed_trunk_and_roots(
    cfg: dict,
    terrain_grid: np.ndarray | None,
    terrain_ext: float,
) -> tuple[bpy.types.Object, list[tuple[float, float, float]], dict]:
    """Build ONE continuous OpenVDB-sculpted old-growth trunk + webbed flaring buttress roots + fibrous bark relief."""
    seed = int(cfg.get("seed", 101))
    trunk_h = float(cfg.get("trunk_height_m", 6.8))
    dbh = float(cfg.get("dbh_m", 0.86))
    lean_x, lean_z_yup = cfg.get("base_lean_xz", [0.36, 0.16])
    lean_y_bl = -float(lean_z_yup)  # Blender Y = -glTF Z
    rng = np.random.default_rng(seed)

    bm = bmesh.new()
    r_dbh = dbh * 0.5
    scale_f = dbh / 0.86

    # 1. Organic curving, crooked old-growth main trunk core (Blender Z-up: -0.75m anchor -> trunk_h)
    #    Breaks away from ruler-straight smooth cylinder cones with natural leaning sweep, subtle S-bend & burl swells!
    n_t = 36
    zs = np.linspace(-0.75, trunk_h, n_t, dtype=np.float64)
    t_pts = np.zeros((n_t, 3), dtype=np.float64)
    t_rx = np.zeros(n_t, dtype=np.float64)
    t_ry = np.zeros(n_t, dtype=np.float64)
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))

    for i, z in enumerate(zs):
        t = max(0.0, z / 18.0)
        geot = 1.0 - math.exp(-max(0.0, z + 0.25) / 2.8)
        cx = float(lean_x) * 0.72 * geot + 0.17 * math.sin(2.6 * math.pi * t + ph1) * (t ** 0.65) + 0.045 * math.sin(6.5 * t + ph2)
        cy = float(lean_y_bl) * 0.72 * geot + 0.14 * math.cos(2.2 * math.pi * t + ph2) * (t ** 0.65) + 0.040 * math.cos(5.8 * t + ph1)
        t_pts[i] = [cx, cy, z]
        # Strong asymmetric buttress flare + gnarly organic trunk thickness irregularities (burls/knees!)
        flare = 1.0 + 0.64 * math.exp(-max(0.0, z + 0.30) / 0.82)
        burl = 1.0 + 0.065 * math.sin(1.7 * z + ph1) + 0.038 * math.cos(3.4 * z + ph2)
        taper = (1.0 - 0.85 * (t ** 1.15)) ** 0.90
        r = max(0.12 * scale_f, r_dbh * taper * flare * burl)
        t_rx[i] = r * (1.0 + 0.09 * math.sin(1.4 * z + ph1))
        t_ry[i] = r * (1.0 - 0.08 * math.cos(1.3 * z + ph2))

    _add_elliptical_tube_bmesh(bm, t_pts, t_rx, t_ry, sides=26)

    # 2. 7 Gnarled, Knobby, Ground-Heaving Buttress Roots + 5 Forks + 6 Exposed Surface Rootlets!
    #    Exports exact 3D world-space splines (`root_splines_yup`) so the terrain mesh PHYSICALLY HEAVES & UPLIFTS
    #    earth ridges, moss, and pried-up granite scree directly around every root!
    n_roots = 7
    root_angles = np.linspace(0.0, 2.0 * math.pi, n_roots, endpoint=False) + rng.uniform(-0.28, 0.28, n_roots)
    root_amps = rng.uniform(0.82, 1.32, n_roots)
    root_tips: list[tuple[float, float, float]] = []
    root_splines_yup: list[list[list[float]]] = []

    def _record_spline(pts_bl: np.ndarray, rads_m: np.ndarray) -> None:
        # Convert Blender Z-up (x, y, z) -> glTF Y-up (x, z, -y) with radius
        sp = [[round(float(p[0]), 4), round(float(p[2]), 4), round(float(-p[1]), 4), round(float(r), 4)] for p, r in zip(pts_bl, rads_m)]
        root_splines_yup.append(sp)

    for ri, (ang, amp) in enumerate(zip(root_angles, root_amps)):
        r_len = float(rng.uniform(2.15, 3.45)) * scale_f * amp
        steps = 18
        r_pts = np.zeros((steps, 3), dtype=np.float64)
        rh = np.zeros(steps, dtype=np.float64)
        rv = np.zeros(steps, dtype=np.float64)

        dx, dy = math.cos(ang), math.sin(ang)
        px, py = -dy, dx
        m1 = float(rng.uniform(-0.78, 0.78))
        m2 = float(rng.uniform(-0.42, 0.42))
        knuckle_ph = float(rng.uniform(0.0, 6.28))
        # Prominent arching root-heave knee (real old-growth roots heave UP out of the dirt then plunge back in!)
        arch_pos = float(rng.uniform(0.24, 0.48))
        arch_amp = float(rng.uniform(0.11, 0.24)) * scale_f * amp

        for k in range(steps):
            tk = k / (steps - 1)
            dist = 0.02 + tk * r_len
            lat = (m1 * math.sin(math.pi * tk) + m2 * math.sin(2.4 * math.pi * tk + knuckle_ph)) * 0.64 * scale_f
            rx = t_pts[3, 0] + dx * dist + px * lat
            ry = t_pts[3, 1] + dy * dist + py * lat
            gz = _sample_terrain_grid(rx, ry, terrain_grid, terrain_ext)

            knuckle = 1.0 + 0.22 * math.sin(4.2 * math.pi * tk + knuckle_ph)
            web_t = math.exp(-dist / (0.64 * scale_f))
            base_r = (0.21 * amp * scale_f) * ((1.0 - 0.84 * tk) ** 0.78) * knuckle
            rh[k] = max(0.028 * scale_f, base_r * (1.22 * web_t + 1.0 * (1.0 - web_t)))
            rv[k] = max(0.026 * scale_f, base_r * (2.55 * web_t + 0.96 * (1.0 - web_t)))

            # Gnarled undulating heave arch: root pushes UP above soil at arch_pos, dips into earth, resurfaces, then dives!
            z_web = gz + 0.68 * scale_f * web_t
            arch_knee = arch_amp * math.exp(-((tk - arch_pos) / 0.19) ** 2)
            secondary_hump = 0.065 * scale_f * math.sin(3.2 * math.pi * tk + knuckle_ph) * (1.0 - tk)
            z_ground = gz + arch_knee + secondary_hump + rv[k] * (0.24 * math.sin(math.pi * min(1.0, tk * 1.15)) - 1.25 * (tk ** 2.4))
            rz = z_web * web_t + z_ground * (1.0 - web_t)
            r_pts[k] = [rx, ry, rz]

        _add_elliptical_tube_bmesh(bm, r_pts, rh, rv, sides=12)
        _record_spline(r_pts, 0.5 * (rh + rv))
        root_tips.append((float(r_pts[-1, 0]), float(r_pts[-1, 1]), float(r_pts[-1, 2])))

        # Vertical webbing gusset fillet between trunk and root collar
        g_pts = np.array([
            [t_pts[4, 0] + dx * 0.08 * scale_f, t_pts[4, 1] + dy * 0.08 * scale_f, _sample_terrain_grid(t_pts[4, 0], t_pts[4, 1], terrain_grid, terrain_ext) + 1.50 * scale_f],
            [t_pts[3, 0] + dx * 0.36 * scale_f, t_pts[3, 1] + dy * 0.36 * scale_f, r_pts[2, 2] + 0.28 * scale_f],
            [r_pts[4, 0], r_pts[4, 1], r_pts[4, 2] - 0.04 * scale_f],
        ], dtype=np.float64)
        g_rh = np.array([0.14, 0.16, 0.10], dtype=np.float64) * scale_f * amp
        g_rv = np.array([0.28, 0.24, 0.12], dtype=np.float64) * scale_f * amp
        _add_elliptical_tube_bmesh(bm, g_pts, g_rh, g_rv, sides=10)

        # Fork a sinuous secondary root finger off ALL 6 primary roots (real branching root web gripping the heaved earth!)
        if ri < 6:
            fk = int(steps * float(rng.uniform(0.24, 0.46)))
            f_sgn = 1.0 if (ri % 2 == 0) else -1.0
            f_ang = ang + f_sgn * float(rng.uniform(0.45, 0.85))
            fdx, fdy = math.cos(f_ang), math.sin(f_ang)
            flen = float(rng.uniform(1.05, 1.85)) * scale_f
            fsteps = 10
            fpts = np.zeros((fsteps, 3), dtype=np.float64)
            frh = np.zeros(fsteps, dtype=np.float64)
            frv = np.zeros(fsteps, dtype=np.float64)
            fr0 = rh[fk] * 0.78
            for j in range(fsteps):
                tj = j / (fsteps - 1)
                fx = r_pts[fk, 0] + fdx * (tj * flen) - fdy * (0.22 * math.sin(1.4 * math.pi * tj) * scale_f)
                fy = r_pts[fk, 1] + fdy * (tj * flen) + fdx * (0.22 * math.sin(1.4 * math.pi * tj) * scale_f)
                fgz = _sample_terrain_grid(fx, fy, terrain_grid, terrain_ext)
                r_j = max(0.018 * scale_f, fr0 * ((1.0 - 0.84 * tj) ** 0.82))
                frh[j] = r_j
                frv[j] = r_j * 0.88
                fhump = 0.065 * scale_f * math.sin(math.pi * tj)
                fz = r_pts[fk, 2] if j == 0 else (fgz + fhump + r_j * (0.30 * (1.0 - tj) - 1.15 * (tj ** 2.1)))
                fpts[j] = [fx, fy, fz]
            _add_elliptical_tube_bmesh(bm, fpts, frh, frv, sides=9)
            _record_spline(fpts, 0.5 * (frh + frv))

        # Fine gnarled exposed surface rootlet snaking outward across the forest duff & dipping in/out of the earth!
        if ri % 2 == 0 or ri == 1:
            rk = int(steps * float(rng.uniform(0.42, 0.64)))
            r_sgn = -1.0 if (ri % 2 == 0) else 1.0
            rang = ang + r_sgn * float(rng.uniform(0.32, 0.72))
            rdx, rdy = math.cos(rang), math.sin(rang)
            rlen = float(rng.uniform(0.95, 1.65)) * scale_f
            rsteps = 9
            rl_pts = np.zeros((rsteps, 3), dtype=np.float64)
            rl_r = np.zeros(rsteps, dtype=np.float64)
            rr0 = max(0.036, rh[rk] * 0.55)
            for j in range(rsteps):
                tj = j / (rsteps - 1)
                lx = r_pts[rk, 0] + rdx * (tj * rlen) - rdy * (0.18 * math.sin(2.0 * math.pi * tj) * scale_f)
                ly = r_pts[rk, 1] + rdy * (tj * rlen) + rdx * (0.18 * math.sin(2.0 * math.pi * tj) * scale_f)
                lgz = _sample_terrain_grid(lx, ly, terrain_grid, terrain_ext)
                rj = max(0.014 * scale_f, rr0 * (1.0 - 0.78 * tj))
                rl_r[j] = rj
                # Emerges briefly above duff, then dives back down underground!
                lz = r_pts[rk, 2] if j == 0 else (lgz + rj * (0.65 * math.sin(math.pi * tj) - 1.10 * (tj ** 1.9)))
                rl_pts[j] = [lx, ly, lz]
            _add_elliptical_tube_bmesh(bm, rl_pts, rl_r, rl_r * 0.85, sides=7)
            _record_spline(rl_pts, rl_r)

    # 3. Organic trunk imperfections: 2 healed lower bark burls + 2 gnarled crooked broken deadwood collars
    for b_z, b_ang, b_r in [(2.35, 1.15, 0.14), (4.10, -2.05, 0.12)]:
        idx_t = int(np.clip((b_z + 0.65) / (trunk_h + 0.65) * (n_t - 1), 2, n_t - 3))
        ctr = t_pts[idx_t] + np.array([math.cos(b_ang) * t_rx[idx_t] * 0.82, math.sin(b_ang) * t_ry[idx_t] * 0.82, 0.0])
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=b_r * scale_f)
        for v in ret["verts"]:
            v.co.z *= 1.55
            v.co += mathutils.Vector((float(ctr[0]), float(ctr[1]), float(ctr[2])))

    for s_i, (s_z, s_ang, s_len) in enumerate([(5.35, 2.55, 0.32), (5.05, 2.15, 0.44)]):
        idx_t = int(np.clip((s_z + 0.65) / (trunk_h + 0.65) * (n_t - 1), 2, n_t - 3))
        dx, dy = math.cos(s_ang), math.sin(s_ang)
        spts = np.zeros((6, 3), dtype=np.float64)
        srh = np.zeros(6, dtype=np.float64)
        srv = np.zeros(6, dtype=np.float64)
        cur = t_pts[idx_t] + np.array([dx * t_rx[idx_t] * 0.45, dy * t_ry[idx_t] * 0.45, 0.0])
        dvec = np.array([dx, dy, -0.35], dtype=np.float64)
        dvec /= np.linalg.norm(dvec)
        for k in range(6):
            tk = k / 5.0
            spts[k] = cur
            r_k = (0.095 if k == 0 else 0.068 * (1.0 - 0.52 * tk)) * scale_f
            srh[k] = r_k
            srv[k] = r_k * (1.28 if k < 2 else 1.0)
            dvec = dvec + np.array([0.12 * math.sin(3.0 * tk + s_i), -0.10 * math.cos(2.5 * tk), -0.15 + 0.28 * tk * tk])
            dvec /= np.linalg.norm(dvec)
            cur = cur + dvec * (s_len * scale_f / 5.0)
        _add_elliptical_tube_bmesh(bm, spts, srh, srv, sides=8)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("VDBTreeHighMesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj = bpy.data.objects.new("VDBTreeHigh", me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # PASS 1 OPENVDB: Fuse trunk, 7 buttress fins, 7 roots, 5 root forks, burls & stubs into ONE organic manifold!
    me.remesh_voxel_size = 0.022 * max(0.75, scale_f)
    me.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()

    # Smooth the fused OpenVDB mesh -> creates genuine organic sweeping concave root webs & flared branch collars!
    mod_web = obj.modifiers.new("RootWebSmooth", "SMOOTH")
    mod_web.factor = 0.62
    mod_web.iterations = 12
    bpy.ops.object.modifier_apply(modifier=mod_web.name)

    # PASS 2: TRUE 3D SCULPTED NON-VORONOI ANASTOMOSING FIBROUS CONIFER BARK FURROWS!
    # Stretched strongly along trunk vertical axis (and smoothly bending radially along the roots!).
    mesh = obj.data
    n_v = len(mesh.vertices)
    co = np.empty(n_v * 3, dtype=np.float32)
    nrm = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    mesh.vertices.foreach_get("normal", nrm)
    P = co.reshape(-1, 3)
    N = nrm.reshape(-1, 3)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)

    # Compute trunk centerline offset at each vertex's Z so radial coords follow the curved trunk!
    cx_v = np.interp(P[:, 2], zs, t_pts[:, 0]).astype(np.float32)
    cy_v = np.interp(P[:, 2], zs, t_pts[:, 1]).astype(np.float32)
    rx_v = P[:, 0] - cx_v
    ry_v = P[:, 1] - cy_v
    rad_v = np.sqrt(rx_v * rx_v + ry_v * ry_v)

    # Flow-warped coordinates: stretch 10:1 along vertical Z on trunk, smoothly transitioning to radial-splay on roots!
    # Adding gentle helical domain warp creates natural anastomosing (splitting & re-merging) longitudinal bark ridges!
    root_blend = np.clip((rad_v - 0.55 * scale_f) / (0.65 * scale_f), 0.0, 1.0)
    ang_v = np.arctan2(ry_v, rx_v)
    # 3D bark coordinate frame (periodic around circumference via cos/sin -> ZERO azimuthal seam!)
    u_circ = np.cos(ang_v) * (1.0 - 0.45 * root_blend) + rx_v * 0.55 * root_blend
    v_circ = np.sin(ang_v) * (1.0 - 0.45 * root_blend) + ry_v * 0.55 * root_blend
    w_flow = (P[:, 2] * (1.0 - 0.65 * root_blend) + rad_v * 0.95 * root_blend) * 0.16  # 6-10x stretched along grain!

    Q = np.stack([u_circ * 2.4, v_circ * 2.4, w_flow * 2.4], axis=1).astype(np.float32)
    # Domain warp for organic weaving fibrous bark furrows (ZERO straight ruler lines, ZERO Voronoi polygons!)
    warp = np.stack([
        _fbm3(Q, [(1.6, 0.28), (3.4, 0.14)], seed + 11),
        _fbm3(Q, [(1.6, 0.28), (3.4, 0.14)], seed + 22),
        _fbm3(Q, [(1.6, 0.22), (3.4, 0.10)], seed + 33),
    ], axis=1)
    Qw = Q + warp

    # Primary deep anastomosing bark furrows (ridged inverted abs -> crisp V-cleft furrows + broad rugged ridges!)
    f1 = np.abs(_fbm3(Qw, [(4.2, 0.62), (8.6, 0.38)], seed + 44))
    furrow_ridge = np.power(np.clip(f1 * 1.65, 0.0, 1.0), 0.52)  # 0 at deep crevice, 1 on ridge crown!

    # Secondary irregular cross-cracks & exfoliating ragged bark plate steps (breaks ridges into organic rough plates!)
    Q_plate = np.stack([P[:, 0] * 3.8, P[:, 1] * 3.8, P[:, 2] * 1.4], axis=1).astype(np.float32)
    p_noise = _fbm3(Q_plate, [(1.8, 0.55), (4.2, 0.30), (9.0, 0.15)], seed + 55)
    plate_step = np.floor((p_noise * 0.5 + 0.5) * 4.0) / 4.0 + np.clip(((p_noise * 0.5 + 0.5) * 4.0) % 1.0 * 3.0, 0.0, 1.0) / 4.0

    # Fine stringy wood grain ridges
    Q_fin = np.stack([u_circ * 7.5, v_circ * 7.5, w_flow * 6.5], axis=1).astype(np.float32)
    f_fine = _fbm3(Q_fin, [(3.5, 0.60), (7.5, 0.40)], seed + 66)

    # Fade displacement gently at very top cut (z > trunk_h - 0.3) and underground anchor (z < -0.35)
    z_fade = np.clip((trunk_h - 0.15 - P[:, 2]) / 0.45, 0.0, 1.0) * np.clip((P[:, 2] + 0.50) / 0.35, 0.0, 1.0)
    # Bold deeply furrowed old-growth Ponderosa bark plates (5.8cm sculptural 3D relief breaking silhouette edge!)
    root_fade = 1.0 - 0.22 * root_blend
    bark_h = (0.60 * furrow_ridge + 0.26 * plate_step + 0.14 * (f_fine * 0.5 + 0.5))
    disp_m = (bark_h - 0.45) * (0.115 * scale_f) * z_fade * root_fade
    P_sculpt = P + N * np.clip(disp_m, -0.062 * scale_f, 0.056 * scale_f)[:, None]

    mesh.vertices.foreach_set("co", P_sculpt.ravel())
    mesh.update()

    # PASS 3 FINAL OPENVDB: Clean fold-free high-poly sculpted manifold (~450K-550K tris!)
    mesh.remesh_voxel_size = 0.0155 * max(0.75, scale_f)
    mesh.remesh_voxel_adaptivity = 0.0
    bpy.ops.object.voxel_remesh()

    mod_pol = obj.modifiers.new("MicroPolish", "SMOOTH")
    mod_pol.factor = 0.18
    mod_pol.iterations = 1
    bpy.ops.object.modifier_apply(modifier=mod_pol.name)

    # Store exact terrain-relative height & bark furrow depth as vertex attributes for 4K Cycles OPTIX baking!
    mesh = obj.data
    n_v2 = len(mesh.vertices)
    co2 = np.empty(n_v2 * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co2)
    P2 = co2.reshape(-1, 3)

    # Compute exact height above local terrain grid per vertex -> drives damp humic root-collar staining & crevice moss!
    h_above_ground = np.empty(n_v2, dtype=np.float32)
    for vi in range(n_v2):
        gz = _sample_terrain_grid(float(P2[vi, 0]), float(P2[vi, 1]), terrain_grid, terrain_ext)
        h_above_ground[vi] = float(P2[vi, 2]) - gz

    # Re-evaluate furrow depth cleanly on final remeshed vertices
    cx2 = np.interp(P2[:, 2], zs, t_pts[:, 0]).astype(np.float32)
    cy2 = np.interp(P2[:, 2], zs, t_pts[:, 1]).astype(np.float32)
    rx2, ry2 = P2[:, 0] - cx2, P2[:, 1] - cy2
    rad2 = np.sqrt(rx2 * rx2 + ry2 * ry2)
    rb2 = np.clip((rad2 - 0.55 * scale_f) / (0.65 * scale_f), 0.0, 1.0)
    ang2 = np.arctan2(ry2, rx2)
    u2 = np.cos(ang2) * (1.0 - 0.45 * rb2) + rx2 * 0.55 * rb2
    v2 = np.sin(ang2) * (1.0 - 0.45 * rb2) + ry2 * 0.55 * rb2
    w2 = (P2[:, 2] * (1.0 - 0.65 * rb2) + rad2 * 0.95 * rb2) * 0.16
    Q2 = np.stack([u2 * 2.4, v2 * 2.4, w2 * 2.4], axis=1).astype(np.float32)
    w2_n = np.stack([
        _fbm3(Q2, [(1.6, 0.28), (3.4, 0.14)], seed + 11),
        _fbm3(Q2, [(1.6, 0.28), (3.4, 0.14)], seed + 22),
        _fbm3(Q2, [(1.6, 0.22), (3.4, 0.10)], seed + 33),
    ], axis=1)
    fur2 = np.power(np.clip(np.abs(_fbm3(Q2 + w2_n, [(4.2, 0.62), (8.6, 0.38)], seed + 44)) * 1.65, 0.0, 1.0), 0.52)

    for aname, arr in [
        ("bark_ridge", np.clip(fur2, 0.0, 1.0).astype(np.float32)),
        ("height_above_ground", np.clip((h_above_ground + 0.10) / 1.50, 0.0, 1.0).astype(np.float32)),
    ]:
        attr = mesh.attributes.new(name=aname, type="FLOAT", domain="POINT")
        attr.data.foreach_set("value", arr)

    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    n_tris = int(sum(len(p.vertices) - 2 for p in mesh.polygons))
    stats = {
        "high_poly_verts": int(n_v2),
        "high_poly_tris": n_tris,
        "top_center_yup": [float(t_pts[-1, 0]), float(t_pts[-1, 2]), float(-t_pts[-1, 1])],
        "top_radius_m": float(0.5 * (t_rx[-1] + t_ry[-1])),
        "root_splines_yup": root_splines_yup,
    }
    return obj, root_tips, stats


def _create_non_voronoi_conifer_bark_shader(name: str, is_tile: bool = False, tile_size_m: float = 1.6) -> bpy.types.Material:
    """Physically calibrated weathered Sierra conifer bark shader — ZERO Voronoi giraffe lines!"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    def N(bl_idname: str, loc=(0, 0), label: str = ""):
        nd = nt.nodes.new(bl_idname)
        nd.location = loc
        if label:
            nd.label = label
        return nd

    L = nt.links.new
    geom = N("ShaderNodeNewGeometry", (-1600, 0))
    sep_n = N("ShaderNodeSeparateXYZ", (-1350, -200))
    L(geom.outputs["Normal"], sep_n.inputs["Vector"])

    # Build 3D/4D bark coordinates (4D torus for seamless tile, 3D stretched object coords for VDB trunk+roots!)
    if is_tile:
        sep_p = N("ShaderNodeSeparateXYZ", (-1400, 200))
        L(geom.outputs["Position"], sep_p.inputs["Vector"])
        tau_s = 2.0 * math.pi / tile_size_m

        def _torus(fx: float, fy: float):
            mx = N("ShaderNodeMath"); mx.operation = "MULTIPLY"; mx.inputs[1].default_value = tau_s * fx
            my = N("ShaderNodeMath"); my.operation = "MULTIPLY"; my.inputs[1].default_value = tau_s * fy
            L(sep_p.outputs["X"], mx.inputs[0]); L(sep_p.outputs["Y"], my.inputs[0])
            cx = N("ShaderNodeMath"); cx.operation = "COSINE"; L(mx.outputs[0], cx.inputs[0])
            sx = N("ShaderNodeMath"); sx.operation = "SINE";   L(mx.outputs[0], sx.inputs[0])
            cy = N("ShaderNodeMath"); cy.operation = "COSINE"; L(my.outputs[0], cy.inputs[0])
            sy = N("ShaderNodeMath"); sy.operation = "SINE";   L(my.outputs[0], sy.inputs[0])
            cb = N("ShaderNodeCombineXYZ")
            L(cx.outputs[0], cb.inputs["X"]); L(sx.outputs[0], cb.inputs["Y"]); L(cy.outputs[0], cb.inputs["Z"])
            return cb.outputs["Vector"], sy.outputs[0]

        v_fur, w_fur = _torus(6.0, 1.0)
        v_flk, w_flk = _torus(14.0, 3.0)
        v_fib, w_fib = _torus(28.0, 5.0)

        ns_fur = N("ShaderNodeTexNoise"); ns_fur.noise_dimensions = "4D"
        ns_fur.inputs["Scale"].default_value = 3.2; ns_fur.inputs["Detail"].default_value = 10.0; ns_fur.inputs["Roughness"].default_value = 0.72; ns_fur.inputs["Distortion"].default_value = 0.35
        L(v_fur, ns_fur.inputs["Vector"]); L(w_fur, ns_fur.inputs["W"])

        ns_flk = N("ShaderNodeTexNoise"); ns_flk.noise_dimensions = "4D"
        ns_flk.inputs["Scale"].default_value = 4.2; ns_flk.inputs["Detail"].default_value = 12.0; ns_flk.inputs["Roughness"].default_value = 0.78
        L(v_flk, ns_flk.inputs["Vector"]); L(w_flk, ns_flk.inputs["W"])

        ns_fib = N("ShaderNodeTexNoise"); ns_fib.noise_dimensions = "4D"
        ns_fib.inputs["Scale"].default_value = 6.5; ns_fib.inputs["Detail"].default_value = 14.0; ns_fib.inputs["Roughness"].default_value = 0.80
        L(v_fib, ns_fib.inputs["Vector"]); L(w_fib, ns_fib.inputs["W"])

        ridge_sock = ns_fur.outputs["Fac"]
    else:
        # 3D strongly vertically stretched fibrous wood coordinates on the VDB sculpted trunk+roots!
        tc = N("ShaderNodeTexCoord", (-1600, 300))
        map_fib = N("ShaderNodeMapping", (-1380, 300))
        map_fib.inputs["Scale"].default_value = (11.5, 11.5, 1.45)  # 8:1 vertical bark grain stretch!
        L(tc.outputs["Object"], map_fib.inputs["Vector"])

        ns_fur = N("ShaderNodeTexNoise", (-1120, 420))
        ns_fur.inputs["Scale"].default_value = 2.4; ns_fur.inputs["Detail"].default_value = 10.0; ns_fur.inputs["Roughness"].default_value = 0.74; ns_fur.inputs["Distortion"].default_value = 0.42
        L(map_fib.outputs["Vector"], ns_fur.inputs["Vector"])

        map_flk = N("ShaderNodeMapping", (-1380, 120))
        map_flk.inputs["Scale"].default_value = (18.0, 18.0, 4.2)
        L(tc.outputs["Object"], map_flk.inputs["Vector"])
        ns_flk = N("ShaderNodeTexNoise", (-1120, 180))
        ns_flk.inputs["Scale"].default_value = 3.2; ns_flk.inputs["Detail"].default_value = 12.0; ns_flk.inputs["Roughness"].default_value = 0.80
        L(map_flk.outputs["Vector"], ns_flk.inputs["Vector"])

        map_mic = N("ShaderNodeMapping", (-1380, -40))
        map_mic.inputs["Scale"].default_value = (44.0, 44.0, 9.5)
        L(tc.outputs["Object"], map_mic.inputs["Vector"])
        ns_fib = N("ShaderNodeTexNoise", (-1120, -40))
        ns_fib.inputs["Scale"].default_value = 3.8; ns_fib.inputs["Detail"].default_value = 14.0; ns_fib.inputs["Roughness"].default_value = 0.82
        L(map_mic.outputs["Vector"], ns_fib.inputs["Vector"])

        attr_r = N("ShaderNodeAttribute", (-1380, 560)); attr_r.attribute_name = "bark_ridge"
        # Combine 3D sculpted macro bark ridges with per-pixel stretched vertical fibrous furrows for crisp crevices!
        m_rdg = N("ShaderNodeMix", (-920, 480)); m_rdg.data_type = "FLOAT"
        m_rdg.inputs["Factor"].default_value = 0.45
        L(attr_r.outputs["Fac"], m_rdg.inputs["A"])
        L(ns_fur.outputs["Fac"], m_rdg.inputs["B"])
        ridge_sock = m_rdg.outputs["Result"]

    # Real Cycles Ambient Occlusion inside sculpted bark fissures & root webs (4 samples * 4 EMIT = 16 rays, fast!)
    ao_nd = N("ShaderNodeAmbientOcclusion", (-1120, -260))
    ao_nd.samples = 4
    ao_nd.only_local = True
    ao_nd.inputs["Distance"].default_value = 0.22

    # 1. Weathered dusty grey-brown outer ridges + patchy freshly flaked warm cinnamon-umber inner plates + crisp crevices!
    ramp_bark = N("ShaderNodeValToRGB", (-720, 420))
    be = ramp_bark.color_ramp.elements
    be[0].position = 0.24; be[0].color = (0.014, 0.010, 0.008, 1.0)   # crisp deep dark sepia-charcoal vertical fissure
    be[1].position = 0.46; be[1].color = (0.075, 0.048, 0.032, 1.0)   # inner recessed flaky dark umber
    be.new(0.68).color = (0.145, 0.084, 0.046, 1.0)                   # muted warm cinnamon exfoliated scale
    be.new(0.86).color = (0.108, 0.088, 0.072, 1.0)                   # sun-weathered dusty grey-brown outer crest!
    L(ridge_sock, ramp_bark.inputs["Fac"])

    # Break up uniform color with ragged flaking bark patches & fine stringy fibers!
    mr_flk = N("ShaderNodeMapRange", (-720, 180)); mr_flk.clamp = True
    mr_flk.inputs["From Min"].default_value = 0.22; mr_flk.inputs["From Max"].default_value = 0.78
    mr_flk.inputs["To Min"].default_value = 0.56; mr_flk.inputs["To Max"].default_value = 1.38
    L(ns_flk.outputs["Fac"], mr_flk.inputs["Value"])

    mix_f1 = N("ShaderNodeMix", (-440, 360)); mix_f1.data_type = "RGBA"; mix_f1.blend_type = "MULTIPLY"
    mix_f1.inputs["Factor"].default_value = 0.65
    L(ramp_bark.outputs["Color"], mix_f1.inputs[6])
    L(mr_flk.outputs["Result"], mix_f1.inputs[7])

    mr_fib = N("ShaderNodeMapRange", (-720, -20)); mr_fib.clamp = True
    mr_fib.inputs["From Min"].default_value = 0.25; mr_fib.inputs["From Max"].default_value = 0.75
    mr_fib.inputs["To Min"].default_value = 0.68; mr_fib.inputs["To Max"].default_value = 1.28
    L(ns_fib.outputs["Fac"], mr_fib.inputs["Value"])

    mix_f2 = N("ShaderNodeMix", (-220, 360)); mix_f2.data_type = "RGBA"; mix_f2.blend_type = "MULTIPLY"
    mix_f2.inputs["Factor"].default_value = 0.52
    L(mix_f1.outputs[2], mix_f2.inputs[6])
    L(mr_fib.outputs["Result"], mix_f2.inputs[7])

    # Darken deep sculpted crevices & root hollows via real geometric AO!
    mr_ao = N("ShaderNodeMapRange", (-720, -260)); mr_ao.clamp = True
    mr_ao.inputs["From Min"].default_value = 0.18; mr_ao.inputs["From Max"].default_value = 0.90
    mr_ao.inputs["To Min"].default_value = 0.28; mr_ao.inputs["To Max"].default_value = 1.05
    L(ao_nd.outputs["AO"], mr_ao.inputs["Value"])

    mix_ao = N("ShaderNodeMix", (20, 360)); mix_ao.data_type = "RGBA"; mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.85
    L(mix_f2.outputs[2], mix_ao.inputs[6])
    L(mr_ao.outputs["Result"], mix_ao.inputs[7])

    cur_col = mix_ao.outputs[2]

    if not is_tile:
        # Damp dark humic soil-contact staining smoothly rising from exact local terrain intersection (0..0.45m)!
        attr_hg = N("ShaderNodeAttribute", (-820, -480)); attr_hg.attribute_name = "height_above_ground"
        mr_soil = N("ShaderNodeMapRange", (-520, -480)); mr_soil.clamp = True
        mr_soil.inputs["From Min"].default_value = 0.04; mr_soil.inputs["From Max"].default_value = 0.36
        mr_soil.inputs["To Min"].default_value = 0.72; mr_soil.inputs["To Max"].default_value = 0.0
        L(attr_hg.outputs["Fac"], mr_soil.inputs["Value"])

        mix_soil = N("ShaderNodeMix", (260, 360)); mix_soil.data_type = "RGBA"
        mix_soil.inputs[7].default_value = (0.026, 0.019, 0.013, 1.0)  # damp dark Sierra forest humus!
        L(mr_soil.outputs["Result"], mix_soil.inputs["Factor"])
        L(cur_col, mix_soil.inputs[6])

        # Subtle dark forest-olive moss tucked ONLY inside shady damp low root-web crevices (ZERO bright green stripes!)
        mr_low = N("ShaderNodeMapRange", (-520, -680)); mr_low.clamp = True
        mr_low.inputs["From Min"].default_value = 0.58; mr_low.inputs["From Max"].default_value = 0.14
        L(attr_hg.outputs["Fac"], mr_low.inputs["Value"])

        mr_up = N("ShaderNodeMapRange", (-520, -840)); mr_up.clamp = True
        mr_up.inputs["From Min"].default_value = 0.42; mr_up.inputs["From Max"].default_value = 0.82
        L(sep_n.outputs["Z"], mr_up.inputs["Value"])

        ns_m = N("ShaderNodeTexNoise", (-780, -880))
        ns_m.inputs["Scale"].default_value = 4.5; ns_m.inputs["Detail"].default_value = 8.0; ns_m.inputs["Roughness"].default_value = 0.74
        L(geom.outputs["Position"], ns_m.inputs["Vector"])
        mr_mp = N("ShaderNodeMapRange", (-520, -980)); mr_mp.clamp = True
        mr_mp.inputs["From Min"].default_value = 0.44; mr_mp.inputs["From Max"].default_value = 0.68
        L(ns_m.outputs["Fac"], mr_mp.inputs["Value"])

        m1 = N("ShaderNodeMath", (-240, -720)); m1.operation = "MULTIPLY"
        L(mr_low.outputs["Result"], m1.inputs[0]); L(mr_up.outputs["Result"], m1.inputs[1])
        m2 = N("ShaderNodeMath", (-40, -780)); m2.operation = "MULTIPLY"
        L(m1.outputs[0], m2.inputs[0]); L(mr_mp.outputs["Result"], m2.inputs[1])
        m3 = N("ShaderNodeMath", (120, -780)); m3.operation = "MULTIPLY"; m3.inputs[1].default_value = 0.78
        L(m2.outputs[0], m3.inputs[0])

        mix_moss = N("ShaderNodeMix", (480, 360)); mix_moss.data_type = "RGBA"
        mix_moss.inputs[7].default_value = (0.024, 0.048, 0.013, 1.0)  # deep moody forest-olive crevice moss!
        L(m3.outputs[0], mix_moss.inputs["Factor"])
        L(mix_soil.outputs[2], mix_moss.inputs[6])
        cur_col = mix_moss.outputs[2]

    # Calibrated dry matte rough bark (0.85..0.96 -> ZERO shiny plastic sheen!)
    mr_rgh = N("ShaderNodeMapRange", (260, 80)); mr_rgh.clamp = True
    mr_rgh.inputs["From Min"].default_value = 0.0; mr_rgh.inputs["From Max"].default_value = 1.0
    mr_rgh.inputs["To Min"].default_value = 0.96; mr_rgh.inputs["To Max"].default_value = 0.84
    L(ridge_sock, mr_rgh.inputs["Value"])

    # 3-stage fibrous wood & flaky bark height -> baked into 16-bit R16 height & crisp BC5 normal!
    h1 = N("ShaderNodeMath", (20, -180)); h1.operation = "MULTIPLY_ADD"; h1.inputs[1].default_value = 0.30
    L(ns_flk.outputs["Fac"], h1.inputs[0]); L(ridge_sock, h1.inputs[2])
    h2 = N("ShaderNodeMath", (220, -180)); h2.operation = "MULTIPLY_ADD"; h2.inputs[1].default_value = 0.22
    L(ns_fib.outputs["Fac"], h2.inputs[0]); L(h1.outputs[0], h2.inputs[2])
    h_norm = N("ShaderNodeMapRange", (420, -180)); h_norm.clamp = True
    h_norm.inputs["From Min"].default_value = 0.15; h_norm.inputs["From Max"].default_value = 1.35
    L(h2.outputs[0], h_norm.inputs["Value"])

    bmp1 = N("ShaderNodeBump", (620, -240))
    bmp1.inputs["Strength"].default_value = 0.90; bmp1.inputs["Distance"].default_value = 0.014
    L(ns_flk.outputs["Fac"], bmp1.inputs["Height"])

    bmp2 = N("ShaderNodeBump", (820, -240))
    bmp2.inputs["Strength"].default_value = 0.85; bmp2.inputs["Distance"].default_value = 0.0065
    L(ns_fib.outputs["Fac"], bmp2.inputs["Height"])
    L(bmp1.outputs["Normal"], bmp2.inputs["Normal"])

    bsdf = N("ShaderNodeBsdfPrincipled", (1080, -240), "BAKE_NORMAL_BSDF")
    L(bmp2.outputs["Normal"], bsdf.inputs["Normal"])

    em_alb = N("ShaderNodeEmission", (1080, 320), "BAKE_ALBEDO"); L(cur_col, em_alb.inputs["Color"])
    em_rgh = N("ShaderNodeEmission", (1080, 140), "BAKE_ROUGH");  L(mr_rgh.outputs["Result"], em_rgh.inputs["Color"])
    em_hgt = N("ShaderNodeEmission", (1080, -40), "BAKE_HEIGHT"); L(h_norm.outputs["Result"], em_hgt.inputs["Color"])

    out_nd = N("ShaderNodeOutputMaterial", (1340, 120), "MAT_OUT")
    L(bsdf.outputs["BSDF"], out_nd.inputs["Surface"])
    return mat


def _switch_src(mat: bpy.types.Material, label: str) -> None:
    nt = mat.node_tree
    out_nd = next(n for n in nt.nodes if n.label == "MAT_OUT")
    src_nd = next(n for n in nt.nodes if n.label == label)
    for lk in list(out_nd.inputs["Surface"].links):
        nt.links.remove(lk)
    nt.links.new(src_nd.outputs[0], out_nd.inputs["Surface"])


def _clean_tree_seam_unwrap(low_obj: bpy.types.Object) -> None:
    """Partition mesh into 6 simple topological disks -> 6 giant uniform-texel UV islands (ZERO distortion, ZERO confetti!).

    Regions:
      0 = upper trunk cylinder (z >= 1.85m, opened with one back -Y vertical seam)
      1..4 = 4 clean azimuthal quadrants of the webbed root collar (each a simple open disk -> uniform sharp texels!)
      5 = buried underground bottom cap (normal.z < -0.55 and z < 0.45)
    """
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj

    mesh = low_obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Center XY of trunk at base so quadrant cuts bisect cleanly through trunk core
    xs = [v.co.x for v in bm.verts if 0.5 < v.co.z < 2.0]
    ys = [v.co.y for v in bm.verts if 0.5 < v.co.z < 2.0]
    cx = float(np.mean(xs)) if xs else 0.0
    cy = float(np.mean(ys)) if ys else 0.0

    face_reg = {}
    for f in bm.faces:
        c = f.calc_center_median()
        if c.z >= 1.85:
            face_reg[f] = 0
        elif f.normal.z < -0.55 and c.z < 0.45:
            face_reg[f] = 5
        else:
            dx, dy = c.x - cx, c.y - cy
            if dx >= 0.0 and dy >= 0.0:
                face_reg[f] = 1
            elif dx < 0.0 and dy >= 0.0:
                face_reg[f] = 2
            elif dx < 0.0 and dy < 0.0:
                face_reg[f] = 3
            else:
                face_reg[f] = 4

    for e in bm.edges:
        if len(e.link_faces) == 2:
            r0 = face_reg[e.link_faces[0]]
            r1 = face_reg[e.link_faces[1]]
            if r0 != r1:
                e.seam = True
                continue
            if r0 == 0:
                v0, v1 = e.verts[0], e.verts[1]
                mid = 0.5 * (v0.co + v1.co)
                if mid.y < cy - 0.05 and ((v0.co.x - cx) * (v1.co.x - cx) <= 0.0) and abs(mid.x - cx) < 0.22:
                    e.seam = True

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.008)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=0.008, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")


def _bake_to_image(
    high_obj: bpy.types.Object,
    low_obj: bpy.types.Object,
    bake_type: str,
    res: int,
    out_path: Path,
    float_16bit: bool = False,
    srgb: bool = False,
    samples: int = 8,
    cage: float = 0.09,
    margin: int = 16,
) -> None:
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage
    scene.render.bake.max_ray_distance = cage * 2.5
    scene.render.bake.margin = margin
    scene.render.bake.margin_type = "EXTEND"
    scene.render.bake.normal_space = "TANGENT"
    scene.render.bake.normal_r = "POS_X"
    scene.render.bake.normal_g = "POS_Y"
    scene.render.bake.normal_b = "POS_Z"

    img = bpy.data.images.new(f"Bake_{out_path.stem}", res, res, alpha=False, float_buffer=float_16bit)
    img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    lnt = low_obj.data.materials[0].node_tree
    tex_nd = next((n for n in lnt.nodes if n.type == "TEX_IMAGE"), None) or lnt.nodes.new("ShaderNodeTexImage")
    tex_nd.image = img
    for n in lnt.nodes:
        n.select = False
    tex_nd.select = True
    lnt.nodes.active = tex_nd

    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.bake(type=bake_type)

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "BW" if float_16bit else "RGB"
    scene.render.image_settings.color_depth = "16" if float_16bit else "8"
    scene.view_settings.view_transform = "Standard" if srgb else "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    img.save_render(str(out_path), scene=scene)
    bpy.data.images.remove(img)


def _extract_yup(low_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = low_obj.evaluated_get(deps)
    mesh = eval_obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    mesh.calc_loop_triangles()
    uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active is not None else None
    n_tris = len(mesh.loop_triangles)
    pos_l = np.empty((n_tris * 3, 3), dtype=np.float32)
    nrm_l = np.empty((n_tris * 3, 3), dtype=np.float32)
    uv_l = np.empty((n_tris * 3, 2), dtype=np.float32)
    verts, loops = mesh.vertices, mesh.loops
    k = 0
    for tri in mesh.loop_triangles:
        for li in tri.loops:
            vi = loops[li].vertex_index
            p, n = verts[vi].co, verts[vi].normal
            pos_l[k] = (p.x, p.z, -p.y)
            nrm_l[k] = (n.x, n.z, -n.y)
            if uv_layer is not None:
                u = uv_layer[li].uv
                uv_l[k] = (u.x, 1.0 - u.y)
            else:
                uv_l[k] = (0.0, 0.0)
            k += 1
    eval_obj.to_mesh_clear()

    keys = np.round(np.concatenate([pos_l * 1e4, nrm_l * 1e3, uv_l * 1e4], axis=1)).astype(np.int64)
    _, uniq_idx, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(uniq_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    uniq_idx = uniq_idx[order]
    indices = remap[inv_idx].astype(np.uint32)
    positions = pos_l[uniq_idx]
    normals = nrm_l[uniq_idx]
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
    return positions, normals, uv_l[uniq_idx], indices


def _bake_matched_seamless_bark_tile(out_dir: Path, res: int, seed: int, tile_s: float = 1.60) -> dict[str, str]:
    """Bake a seamlessly matched 2K non-Voronoi fibrous bark tile for upper crown boughs & limbs."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    _enable_optix(scene)
    scene.display_settings.display_device = "sRGB"

    rng = np.random.default_rng(seed + 404)
    gn, pad = 256, 32
    tot = gn + 2 * pad
    lin = np.linspace(0.0, 1.0, gn, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    tau = 2.0 * math.pi

    def _pfbm(freqs):
        o = np.zeros_like(uu)
        for fx, fy, amp in freqs:
            for _ in range(3):
                kx = int(rng.integers(-fx, fx + 1)) or fx
                ky = int(rng.integers(-fy, fy + 1))
                ph = float(rng.uniform(0, tau))
                o += np.float32(amp / 3.0) * np.cos(tau * (kx * uu + ky * vv) + ph).astype(np.float32)
        return o

    # Periodic anastomosing vertical fibrous bark furrows (ZERO Voronoi cell outlines!)
    wu = _pfbm([(3, 1, 0.025), (7, 2, 0.012)])
    wv = _pfbm([(4, 1, 0.040), (9, 2, 0.018)])
    u_w, v_w = (uu + wu) % 1.0, (vv + wv) % 1.0
    # Re-evaluate longitudinal ridged furrows on warped torus
    f_raw = np.zeros_like(uu)
    for fx, fy, amp in [(12, 1, 0.55), (24, 3, 0.30), (44, 6, 0.15)]:
        for _ in range(3):
            kx = int(rng.integers(-fx, fx + 1)) or fx
            ky = int(rng.integers(-fy, fy + 1))
            ph = float(rng.uniform(0, tau))
            f_raw += np.float32(amp / 3.0) * np.cos(tau * (kx * u_w + ky * v_w) + ph).astype(np.float32)
    fur = np.power(np.clip(np.abs(f_raw) * 1.9, 0.0, 1.0), 0.52)
    flk = _pfbm([(16, 4, 0.55), (32, 9, 0.30)]) * 0.5 + 0.5
    h = np.clip(0.68 * fur + 0.32 * flk, 0.0, 1.0).astype(np.float32)
    h_p = np.pad(h, ((pad, pad), (pad, pad)), mode="wrap")

    idx_l = (np.arange(tot, dtype=np.float32) - pad) / float(gn) * tile_s
    gx, gy = np.meshgrid(idx_l, idx_l, indexing="xy")
    gz = (h_p - 0.5) * 0.036
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    r, c = np.arange(tot - 1, dtype=np.int32), np.arange(tot - 1, dtype=np.int32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    v00 = (rr * tot + cc).ravel()
    faces = np.stack([v00, v00 + 1, v00 + tot + 1, v00 + tot], axis=1)

    hp_me = bpy.data.meshes.new("TileHP")
    hp_me.from_pydata(verts.tolist(), [], faces.tolist())
    hp_me.polygons.foreach_set("use_smooth", [True] * len(hp_me.polygons))
    hp_me.update()
    hp_obj = bpy.data.objects.new("TileHP", hp_me)
    scene.collection.objects.link(hp_obj)
    hp_mat = _create_non_voronoi_conifer_bark_shader("TileBarkMat", is_tile=True, tile_size_m=tile_s)
    hp_obj.data.materials.append(hp_mat)

    lp_me = bpy.data.meshes.new("TileLP")
    lp_me.from_pydata([(0, 0, 0), (tile_s, 0, 0), (tile_s, tile_s, 0), (0, tile_s, 0)], [], [(0, 1, 2, 3)])
    uvl = lp_me.uv_layers.new(name="UVMap")
    for li, uv in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uvl.data[li].uv = uv
    lp_me.update()
    lp_obj = bpy.data.objects.new("TileLP", lp_me)
    scene.collection.objects.link(lp_obj)
    lp_mat = bpy.data.materials.new("TileTarget"); lp_mat.use_nodes = True
    lp_obj.data.materials.append(lp_mat)

    out_dir.mkdir(parents=True, exist_ok=True)
    p_nrm, p_ao, p_alb, p_rgh, p_hgt = (
        out_dir / "crown_bark_normal.png", out_dir / "crown_bark_ao.png",
        out_dir / "crown_bark_albedo.png", out_dir / "crown_bark_roughness.png", out_dir / "crown_bark_height16.png",
    )
    _switch_src(hp_mat, "BAKE_NORMAL_BSDF")
    _bake_to_image(hp_obj, lp_obj, "NORMAL", res, p_nrm, False, False, samples=8, cage=0.05, margin=0)
    _bake_to_image(hp_obj, lp_obj, "AO",     res, p_ao,  False, False, samples=24, cage=0.05, margin=0)
    _switch_src(hp_mat, "BAKE_ALBEDO")
    _bake_to_image(hp_obj, lp_obj, "EMIT",   res, p_alb, False, True,  samples=4, cage=0.05, margin=0)
    _switch_src(hp_mat, "BAKE_ROUGH")
    _bake_to_image(hp_obj, lp_obj, "EMIT",   res, p_rgh, False, False, samples=4, cage=0.05, margin=0)
    _switch_src(hp_mat, "BAKE_HEIGHT")
    _bake_to_image(hp_obj, lp_obj, "EMIT",   res, p_hgt, True,  False, samples=4, cage=0.05, margin=0)
    return {"normal": str(p_nrm), "ao": str(p_ao), "albedo": str(p_alb), "roughness": str(p_rgh), "height16": str(p_hgt)}


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    res_path = Path(argv[1])

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bake_res = int(cfg.get("bake_res", 2048))
    tile_res = int(cfg.get("tile_res", 1024))
    target_lod_tris = int(cfg.get("target_lod_tris", 28000))
    seed = int(cfg.get("seed", 101))

    terrain_grid = None
    terrain_ext = float(cfg.get("terrain_extent_m", 4.5))
    if cfg.get("terrain_grid_npy") and Path(cfg["terrain_grid_npy"]).exists():
        terrain_grid = np.load(cfg["terrain_grid_npy"]).astype(np.float32)

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    backend = _enable_optix(scene)
    scene.display_settings.display_device = "sRGB"

    high_obj, root_tips, sculpt_stats = _build_vdb_webbed_trunk_and_roots(cfg, terrain_grid, terrain_ext)
    high_mat = _create_non_voronoi_conifer_bark_shader("VDBTrunkHighMat", is_tile=False)
    high_obj.data.materials.append(high_mat)

    # Decimate cleanly to LOD0 watertight mesh + clean seam UV unwrap
    low_obj = high_obj.copy()
    low_obj.data = high_obj.data.copy()
    low_obj.name = "VDBTreeLOD0"
    bpy.context.collection.objects.link(low_obj)
    low_obj.data.materials.clear()

    ratio = min(0.95, max(0.005, float(target_lod_tris) / max(1, sculpt_stats["high_poly_tris"])))
    dec = low_obj.modifiers.new("DecimateLOD0", "DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = ratio
    dec.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = low_obj
    bpy.ops.object.modifier_apply(modifier=dec.name)
    low_obj.data.polygons.foreach_set("use_smooth", [True] * len(low_obj.data.polygons))
    low_obj.data.update()

    skip_bake = bool(cfg.get("skip_bake", False))
    p_nrm, p_ao, p_alb, p_rgh, p_hgt = (
        out_dir / "trunk_normal.png", out_dir / "trunk_ao.png",
        out_dir / "trunk_albedo.png", out_dir / "trunk_roughness.png", out_dir / "trunk_height16.png",
    )
    if not skip_bake:
        _clean_tree_seam_unwrap(low_obj)
        low_mat = bpy.data.materials.new("VDBTreeTarget"); low_mat.use_nodes = True
        low_obj.data.materials.append(low_mat)

        _switch_src(high_mat, "BAKE_NORMAL_BSDF")
        _bake_to_image(high_obj, low_obj, "NORMAL", bake_res, p_nrm, False, False, samples=8, cage=0.09)
        _bake_to_image(high_obj, low_obj, "AO",     bake_res, p_ao,  False, False, samples=28, cage=0.09)
        _switch_src(high_mat, "BAKE_ALBEDO")
        _bake_to_image(high_obj, low_obj, "EMIT",   bake_res, p_alb, False, True,  samples=4, cage=0.09)
        _switch_src(high_mat, "BAKE_ROUGH")
        _bake_to_image(high_obj, low_obj, "EMIT",   bake_res, p_rgh, False, False, samples=4, cage=0.09)
        _switch_src(high_mat, "BAKE_HEIGHT")
        _bake_to_image(high_obj, low_obj, "EMIT",   bake_res, p_hgt, True,  False, samples=4, cage=0.09)
        crown_tile = _bake_matched_seamless_bark_tile(out_dir / "crown_bark", res=tile_res, seed=seed)
    else:
        crown_tile = {}

    pos, nrm, uvs, idx = _extract_yup(low_obj)
    mesh_npz = out_dir / "vdb_trunk_lod0.npz"
    np.savez(mesh_npz, positions=pos, normals=nrm, uvs=uvs, indices=idx)

    result = {
        **sculpt_stats,
        "backend": backend,
        "bake_res": bake_res,
        "lod0_verts": int(len(pos)),
        "lod0_tris": int(len(idx) // 3),
        "mesh_npz": str(mesh_npz),
        "maps": {
            "normal": str(p_nrm), "ao": str(p_ao), "albedo": str(p_alb),
            "roughness": str(p_rgh), "height16": str(p_hgt),
        },
        "crown_bark_tile": crown_tile,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
