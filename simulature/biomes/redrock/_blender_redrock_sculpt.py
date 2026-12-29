"""Headless Blender 4.5 LTS Tier-A OpenVDB Sculptor for Biome #2 Red-Rock Navajo Canyon.

Sculpts & caches 4 watertight high-craft geological & botanical asset kits (0 open edges):
  1. `flagstone_v0..v2`   — Sharp multi-tiered horizontal sedimentary sandstone waterline ledges
  2. `talus_v0..v2`       — Chiseled planar-cleaved angular Wingate sandstone talus blocks
  3. `cliff_v0..v2`       — Towering vertical columnar dihedral Wingate cliff bastions
  4. `juniper_vdb_v0..v1` — Single-piece OpenVDB multi-stranded twisted gnarled Utah Juniper trunk + roots + primary boughs
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _vdb_remesh_and_decimate(
    obj: bpy.types.Object,
    voxel_size: float,
    target_tris: int,
    smooth_iters: int = 0,
) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    rem = obj.modifiers.new(name="VDBRemesh", type="REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = float(voxel_size)
    rem.use_smooth_shade = False
    bpy.ops.object.modifier_apply(modifier=rem.name)

    if smooth_iters > 0:
        sm = obj.modifiers.new(name="Smooth", type="SMOOTH")
        sm.factor = 0.35
        sm.iterations = int(smooth_iters)
        bpy.ops.object.modifier_apply(modifier=sm.name)

    # Triangulate & decimate cleanly to exact LOD budget while keeping manifold watertight topology
    tri = obj.modifiers.new(name="Tri", type="TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier=tri.name)

    cur_tris = len(obj.data.polygons)
    if cur_tris > target_tris:
        dec = obj.modifiers.new(name="Decimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.05, float(target_tris) / float(cur_tris))
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec.name)


def _bisect_cleave(bm: bmesh.types.BMesh, pt: tuple[float, float, float], nrm: tuple[float, float, float]) -> None:
    """Slice off everything on the +normal side of plane (pt, nrm) and cap cleanly (manifold!)."""
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    if not geom:
        return
    bmesh.ops.bisect_plane(
        bm, geom=geom,
        plane_co=mathutils.Vector(pt),
        plane_no=mathutils.Vector(nrm).normalized(),
        clear_outer=True,
        use_snap_center=False,
    )
    # Cap open boundary loop left by bisect_plane
    b_edges = [e for e in bm.edges if e.is_boundary]
    if b_edges:
        bmesh.ops.contextual_create(bm, geom=b_edges)


def _add_cleaved_block(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    rot_euler: tuple[float, float, float],
    rng: np.random.Generator,
    n_cuts: int = 8,
    flat_top: bool = True,
) -> None:
    """Create one sharp planar-cleaved sedimentary rock block in local bmesh, then append into master bm."""
    sub = bmesh.new()
    bmesh.ops.create_cube(sub, size=1.0)
    sx, sy, sz = size_xyz
    bmesh.ops.scale(sub, vec=(sx, sy, sz), verts=sub.verts)

    # Sharp vertical & angled fracture cleavage planes (authentic brittle Navajo/Wingate sandstone!)
    for ci in range(n_cuts):
        ang = (2.0 * math.pi * ci / n_cuts) + float(rng.uniform(-0.24, 0.24))
        tilt = float(rng.uniform(-0.18, 0.22)) if flat_top else float(rng.uniform(-0.48, 0.48))
        nx, ny, nz = math.cos(ang), math.sin(ang), tilt
        dist = 0.5 * math.hypot(nx * sx, ny * sy) * float(rng.uniform(0.74, 0.96))
        _bisect_cleave(sub, (nx * dist, ny * dist, nz * sz * 0.35), (nx, ny, nz))

    if flat_top:
        # Clean slightly-tilted horizontal sedimentary bedding cap & base
        tx = float(rng.uniform(-0.04, 0.04))
        ty = float(rng.uniform(-0.04, 0.04))
        _bisect_cleave(sub, (0.0, 0.0, sz * 0.46), (tx, ty, 1.0))
        _bisect_cleave(sub, (0.0, 0.0, -sz * 0.46), (-tx * 0.5, -ty * 0.5, -1.0))
    else:
        for _ in range(3):
            v = rng.normal(size=3)
            v /= max(float(np.linalg.norm(v)), 1e-6)
            d = 0.5 * float(np.linalg.norm(v * np.array(size_xyz))) * float(rng.uniform(0.70, 0.92))
            _bisect_cleave(sub, tuple((v * d).tolist()), tuple(v.tolist()))

    # Subtle crisp rock-edge bevel (2-4 cm chipped sandstone edge)
    bmesh.ops.recalc_face_normals(sub, faces=sub.faces)
    mat = mathutils.Matrix.Translation(center) @ mathutils.Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.transform(sub, matrix=mat, verts=sub.verts)

    # Merge sub into master bm
    v_map = {}
    for v in sub.verts:
        v_map[v.index] = bm.verts.new(v.co)
    bm.verts.ensure_lookup_table()
    for f in sub.faces:
        try:
            bm.faces.new([v_map[v.index] for v in f.verts])
        except ValueError:
            pass
    sub.free()


def _displace_sedimentary_micro(obj: bpy.types.Object, seed: int, strata_amp: float, chip_amp: float) -> None:
    """Inject crisp horizontal bedding ledges & subtle angular rock chipping directly on VDB verts (Blender Z-up)."""
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    p = co.reshape(n, 3)

    no = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("normal", no)
    nrm = no.reshape(n, 3)

    rng = np.random.default_rng(seed)
    # Aperiodic horizontal sedimentary ledges along Z (height in Blender)
    z = p[:, 2]
    horiz_mask = np.clip(1.0 - np.abs(nrm[:, 2]) * 1.15, 0.0, 1.0)
    warp = 0.06 * np.sin(p[:, 0] * 1.4 + seed) + 0.05 * np.cos(p[:, 1] * 1.3 - seed)
    strata = (
        0.50 * np.sin((z + warp) * 7.5 + seed)
        + 0.30 * np.sin((z + warp * 0.7) * 19.0 + seed * 1.7)
        + 0.20 * np.sin((z - warp * 0.5) * 39.0 + seed * 2.3)
    )
    # Sharp stepped overhang profile (sawtooth-ish horizontal cleavage shelves!)
    strata_sharp = np.sign(strata) * (np.abs(strata) ** 0.75)

    # Sparse angular facet chipping (trig FBM)
    chip = np.zeros(n, dtype=np.float32)
    for freq, amp in [(2.2, 0.55), (5.4, 0.30), (11.5, 0.15)]:
        k = rng.normal(size=3).astype(np.float32)
        k = (k / max(float(np.linalg.norm(k)), 1e-6)) * freq
        ph = float(rng.uniform(0, 6.28))
        v = np.sin(p @ k + ph)
        chip += (1.0 - np.abs(v)) * amp

    disp = nrm * ((strata_amp * strata_sharp * horiz_mask + chip_amp * (chip - 0.5))[:, None])
    p_new = (p + disp).astype(np.float32)
    me.vertices.foreach_set("co", p_new.ravel())
    me.update()


def _export_yup_npz(obj: bpy.types.Object, npz_path: Path, *, is_wood: bool = False) -> dict:
    """Export mesh from Blender Z-up -> glTF Y-up (x, z, -y) with crisp normals & metric UV."""
    me = obj.data
    me.calc_loop_triangles()

    n_v = len(me.vertices)
    co = np.empty(n_v * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    p_bl = co.reshape(n_v, 3)

    # Blender Z-up -> glTF Y-up: (x, y, z)_yup = (x, z, -y)_bl
    pos = np.stack([p_bl[:, 0], p_bl[:, 2], -p_bl[:, 1]], axis=1).astype(np.float32)

    n_t = len(me.loop_triangles)
    tris = np.empty(n_t * 3, dtype=np.uint32)
    me.loop_triangles.foreach_get("vertices", tris)
    idx = tris.reshape(n_t, 3)

    # Compute crisp area-weighted vertex normals (preserve sharp angular rock fracture creases!)
    v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float64)
    nrm = np.zeros((n_v, 3), dtype=np.float64)
    np.add.at(nrm, idx[:, 0], fn)
    np.add.at(nrm, idx[:, 1], fn)
    np.add.at(nrm, idx[:, 2], fn)
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nl > 1e-8, nrm / np.maximum(nl, 1e-8), np.array([[0.0, 1.0, 0.0]])).astype(np.float32)

    if is_wood:
        # Clean cylindrical metric bark UV for gnarled VDB trunk (engine triplanar also enabled on trunk!)
        ang = np.arctan2(pos[:, 2], pos[:, 0]) / (2.0 * math.pi) + 0.5
        uv = np.stack([ang * 2.0, pos[:, 1] * 0.85], axis=1).astype(np.float32)
        cols = np.ones((n_v, 4), dtype=np.float32)
    else:
        uv = np.stack([pos[:, 0] * 0.35 + 0.5, pos[:, 2] * 0.35 + 0.5], axis=1).astype(np.float32)
        # Vertex color G = wind-blown desert sand dusting flat rock tops (strictly horizontal benches!)
        sand_g = np.clip((nrm[:, 1] - 0.72) / 0.22, 0.0, 0.65).astype(np.float32)
        cols = np.stack([np.zeros_like(sand_g), sand_g, np.zeros_like(sand_g), np.ones_like(sand_g)], axis=1).astype(np.float32)

    np.savez_compressed(npz_path, positions=pos, normals=nrm, uvs=uv, indices=idx.ravel(), colors=cols)
    return {"verts": int(n_v), "tris": int(n_t), "npz": str(npz_path)}


def _sculpt_flagstone_ledge(variant: int, seed: int, out_dir: Path) -> dict:
    """Kit 1: Sharp multi-tiered horizontal sedimentary sandstone waterline flagstone plates!"""
    _clear_scene()
    rng = np.random.default_rng(seed + variant * 73)
    bm = bmesh.new()

    # Stack 5-7 offset thin sharp rectangular sedimentary plates stepping outward with deep shadowed undercuts!
    n_layers = 6
    z_cur = -0.52
    for li in range(n_layers):
        th = float(rng.uniform(0.14, 0.24))
        t_up = li / max(1, n_layers - 1)
        wx = float(rng.uniform(2.0, 2.75)) * (1.12 - 0.24 * t_up)
        wy = float(rng.uniform(1.6, 2.30)) * (1.10 - 0.22 * t_up)
        ox = float(rng.uniform(-0.34, 0.34))
        oy = float(rng.uniform(-0.28, 0.28))
        yaw = float(rng.uniform(-0.22, 0.22))
        _add_cleaved_block(bm, (ox, oy, z_cur + th * 0.5), (wx, wy, th * 1.18), (0.0, 0.0, yaw), rng, n_cuts=9, flat_top=True)
        # Add broken offset side shelf plate on alternating strata courses
        if li in (1, 3, 4):
            sx = ox + (0.75 if li % 2 == 0 else -0.75) * float(rng.uniform(0.65, 1.05))
            sy = oy + float(rng.uniform(-0.45, 0.45))
            _add_cleaved_block(bm, (sx, sy, z_cur + th * 0.45), (wx * 0.55, wy * 0.58, th * 1.05), (0.0, 0.0, yaw + 0.35), rng, n_cuts=7, flat_top=True)
        z_cur += th * 0.88

    me = bpy.data.meshes.new(f"Flagstone_v{variant}")
    bm.to_mesh(me); bm.free()
    obj = bpy.data.objects.new(me.name, me)
    bpy.context.collection.objects.link(obj)

    _vdb_remesh_and_decimate(obj, voxel_size=0.026, target_tris=14000, smooth_iters=0)
    _displace_sedimentary_micro(obj, seed + variant * 19, strata_amp=0.016, chip_amp=0.022)
    return _export_yup_npz(obj, out_dir / f"flagstone_v{variant}.npz")


def _sculpt_talus_block(variant: int, seed: int, out_dir: Path) -> dict:
    """Kit 2: Chiseled angular planar-cleaved Wingate sandstone talus monolith (ZERO round potatoes!)."""
    _clear_scene()
    rng = np.random.default_rng(seed + variant * 97)
    bm = bmesh.new()

    # 3 interlocked angular cleaved sandstone blocks creating crisp L-shaped dihedral corners & flat split planes
    _add_cleaved_block(bm, (0.0, 0.0, 0.0), (2.2, 1.7, 1.35), (0.04, -0.05, 0.0), rng, n_cuts=10, flat_top=True)
    _add_cleaved_block(bm, (0.62, 0.25, -0.18), (1.35, 1.25, 0.95), (-0.08, 0.06, 0.45), rng, n_cuts=8, flat_top=False)
    _add_cleaved_block(bm, (-0.55, -0.28, 0.20), (1.20, 1.10, 0.82), (0.06, 0.04, -0.35), rng, n_cuts=8, flat_top=True)

    me = bpy.data.meshes.new(f"TalusBlock_v{variant}")
    bm.to_mesh(me); bm.free()
    obj = bpy.data.objects.new(me.name, me)
    bpy.context.collection.objects.link(obj)

    _vdb_remesh_and_decimate(obj, voxel_size=0.028, target_tris=11000, smooth_iters=0)
    _displace_sedimentary_micro(obj, seed + variant * 29, strata_amp=0.022, chip_amp=0.028)
    return _export_yup_npz(obj, out_dir / f"talus_v{variant}.npz")


def _sculpt_cliff_bastion(variant: int, seed: int, out_dir: Path) -> dict:
    """Kit 3: Towering vertical columnar fractured Wingate cliff bastion with sharp dihedral crevices & horizontal shelves."""
    _clear_scene()
    rng = np.random.default_rng(seed + variant * 131)
    bm = bmesh.new()

    # 9 interlocked vertical columnar rock pillars stepped in depth & height -> razor-sharp Zion cliff wall!
    col_specs = [
        (-1.45,  0.25, -0.30, 1.45, 1.30, 3.80),
        (-0.45, -0.15,  0.10, 1.55, 1.50, 4.30),
        ( 0.55,  0.28,  0.25, 1.60, 1.40, 4.50),
        ( 1.50, -0.10, -0.20, 1.40, 1.35, 3.90),
        # Lower protruding horizontal bedding benches & fractured buttress toes
        (-1.10, -0.75, -1.15, 1.80, 1.15, 1.35),
        ( 0.25, -0.82, -1.05, 1.95, 1.25, 1.50),
        ( 1.30, -0.68, -1.25, 1.70, 1.10, 1.25),
        # Upper overhanging caprock blocks
        (-0.70, -0.35,  1.45, 2.05, 1.45, 1.20),
        ( 0.85, -0.40,  1.60, 1.95, 1.40, 1.15),
    ]
    for cx, cy, cz, wx, wy, wz in col_specs:
        jx = cx + float(rng.uniform(-0.18, 0.18))
        jy = cy + float(rng.uniform(-0.16, 0.16))
        jz = cz + float(rng.uniform(-0.15, 0.15))
        _add_cleaved_block(bm, (jx, jy, jz), (wx, wy, wz), (0.0, 0.0, float(rng.uniform(-0.14, 0.14))), rng, n_cuts=8, flat_top=True)

    me = bpy.data.meshes.new(f"CliffBastion_v{variant}")
    bm.to_mesh(me); bm.free()
    obj = bpy.data.objects.new(me.name, me)
    bpy.context.collection.objects.link(obj)

    _vdb_remesh_and_decimate(obj, voxel_size=0.048, target_tris=18000, smooth_iters=0)
    _displace_sedimentary_micro(obj, seed + variant * 43, strata_amp=0.036, chip_amp=0.040)
    return _export_yup_npz(obj, out_dir / f"cliff_v{variant}.npz")


def _add_tube_bmesh(bm: bmesh.types.BMesh, pts: np.ndarray, rads: np.ndarray, sides: int = 12) -> None:
    n = len(pts)
    rings = []
    for i in range(n):
        t = pts[1] - pts[0] if i == 0 else (pts[-1] - pts[-2] if i == n - 1 else pts[i + 1] - pts[i - 1])
        tn = float(np.linalg.norm(t))
        t = t / tn if tn > 1e-6 else np.array([0.0, 0.0, 1.0])
        ref = np.array([0.0, 0.0, 1.0]) if abs(float(t[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(t, ref); u /= max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(t, u); v /= max(float(np.linalg.norm(v)), 1e-6)
        ring = []
        r = float(rads[i])
        for s in range(sides):
            a = 2.0 * math.pi * s / sides
            p = pts[i] + (u * math.cos(a) + v * math.sin(a)) * r
            ring.append(bm.verts.new((float(p[0]), float(p[1]), float(p[2]))))
        rings.append(ring)
    for i in range(n - 1):
        for s in range(sides):
            sn = (s + 1) % sides
            bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _sculpt_vdb_utah_juniper(variant: int, seed: int, out_dir: Path) -> dict:
    """Kit 4: Single-piece OpenVDB multi-stranded gnarled fluted Utah Juniper trunk + braided roots + asymmetrical sweeping boughs!

    Also saves exact 3D bough-tip coordinates (in glTF Y-up) to JSON so Python attaches 4-level fine twigs & foliage cleanly!
    """
    _clear_scene()
    rng = np.random.default_rng(seed + variant * 157)
    bm = bmesh.new()

    # Sculpt in Blender Z-up! Height of main gnarled trunk ~ 2.65 m, splitting into 4 sweeping asymmetrical primary trunks!
    n_t = 18
    zs = np.linspace(-0.45, 2.35, n_t)
    lean_a = 0.25 if variant == 0 else float(rng.uniform(0, 6.28))
    lx, ly = math.cos(lean_a), math.sin(lean_a)
    px, py = -ly, lx

    spine = np.zeros((n_t, 3), dtype=np.float64)
    for i, z in enumerate(zs):
        t = max(0.0, (z + 0.45) / 2.80)
        sw = 0.26 * math.sin(1.4 * math.pi * t + variant) * (t ** 0.8)
        spine[i] = [lx * 0.58 * (t ** 1.15) + px * sw, ly * 0.58 * (t ** 1.15) + py * sw, z]

    # 1. Core trunk tapering seamlessly into upper sweeping crown leader (ZERO flat trunk-top shoulder!)
    r_core = 0.22 * ((1.0 - 0.62 * np.linspace(0, 1, n_t)) ** 0.85) * (1.0 + 0.58 * np.exp(-np.maximum(0.0, zs + 0.30) / 0.55))
    _add_tube_bmesh(bm, spine, r_core, sides=14)

    for si in range(6):
        a0 = 2.0 * math.pi * si / 6.0 + float(rng.uniform(-0.22, 0.22))
        twist_dir = 1.0 if variant % 2 == 0 else -1.0
        s_pts = np.zeros((n_t, 3), dtype=np.float64)
        s_rads = np.zeros(n_t, dtype=np.float64)
        for i, z in enumerate(zs):
            t = i / (n_t - 1)
            ang = a0 + twist_dir * (1.45 * t + 0.20 * math.sin(3.5 * t + si))
            off_r = r_core[i] * (0.68 + 0.40 * math.exp(-max(0.0, z + 0.25) / 0.50)) * (1.0 - 0.45 * t)
            s_pts[i] = spine[i] + np.array([math.cos(ang) * off_r, math.sin(ang) * off_r, 0.0])
            s_rads[i] = max(0.024, r_core[i] * (0.46 + 0.14 * math.sin(2.5 * t + si)))
        _add_tube_bmesh(bm, s_pts, s_rads, sides=9)

    # 2. 6 gripping gnarled surface root toes plunging organically into the sandbank
    for ri in range(6):
        ra = 2.0 * math.pi * ri / 6.0 + float(rng.uniform(-0.28, 0.28))
        rl = float(rng.uniform(0.85, 1.55))
        dx, dy = math.cos(ra), math.sin(ra)
        rx, ry = -dy, dx
        r_pts = np.array([
            spine[2] + np.array([dx * 0.10, dy * 0.10, 0.12]),
            spine[2] + np.array([dx * rl * 0.38 + rx * 0.14, dy * rl * 0.38 + ry * 0.14, -0.04]),
            spine[2] + np.array([dx * rl * 0.74 - rx * 0.10, dy * rl * 0.74 - ry * 0.10, -0.24]),
            spine[2] + np.array([dx * rl, dy * rl, -0.52]),
        ], dtype=np.float64)
        _add_tube_bmesh(bm, r_pts, np.array([0.145, 0.105, 0.068, 0.025]), sides=8)

    # 3. 6 GRACEFUL SWEEPING CURVED PRIMARY BOUGHS forming ONE cohesive wind-sculpted umbrella crown (NO straight stick arms!)
    bough_anchors: list[dict] = []
    if variant == 0:
        bough_specs = [
            # (start_idx, az_rad, rise0, rise1, length, base_r, arch_droop)
            (12,  0.10, 0.55, 0.62, 2.35, 0.132,  0.14),  # Right-reaching sweeping bough over creek (A2!)
            (15,  0.75, 0.85, 0.42, 2.55, 0.125,  0.10),  # High central umbrella arch (A1/A2!)
            (13,  2.45, 0.70, 0.55, 2.35, 0.124,  0.12),  # High left-sweeping arch (lets sunlight onto C1 sandbank!)
            (16,  3.55, 0.92, 0.45, 2.20, 0.112,  0.08),  # Upper rear-left crown arch
            (17, -0.85, 0.96, 0.48, 2.15, 0.105,  0.08),  # Smooth upper crown continuation (eliminates flat trunk top!)
            (11,  1.45, 0.58, 0.65, 1.95, 0.102,  0.10),  # Mid-crown filling bough connecting left & right arches!
        ]
    else:
        bough_specs = [
            (11 + (k % 6), k * 1.08 + float(rng.uniform(-0.28, 0.28)), float(rng.uniform(0.45, 0.88)),
             float(rng.uniform(0.40, 0.68)), float(rng.uniform(1.85, 2.45)), float(rng.uniform(0.095, 0.130)), 0.12)
            for k in range(6)
        ]

    for bi, (idx_s, az, r0_z, r1_z, blen, br0, droop) in enumerate(bough_specs):
        orig = spine[min(n_t - 1, idx_s)]
        hx, hy = math.cos(az), math.sin(az)
        px_b, py_b = -hy, hx
        steps = 10
        pts_b = np.zeros((steps, 3), dtype=np.float64)
        rads_b = np.zeros(steps, dtype=np.float64)
        cur = orig.copy()
        sw_amp = float(rng.uniform(-0.48, 0.48))
        for k in range(steps):
            tk = k / (steps - 1)
            pts_b[k] = cur
            rads_b[k] = max(0.032, br0 * ((1.0 - 0.72 * tk) ** 0.9))
            # Organic arching umbrella curve: rises gracefully, bends laterally, arches outward & skyward!
            dz_dir = r0_z * (1.0 - tk) + r1_z * tk - droop * math.sin(math.pi * tk)
            lat = sw_amp * math.sin(1.2 * math.pi * tk + bi * 0.7)
            d = np.array([hx + px_b * lat, hy + py_b * lat, dz_dir], dtype=np.float64)
            d /= max(float(np.linalg.norm(d)), 1e-6)
            cur = cur + d * (blen / (steps - 1))
        _add_tube_bmesh(bm, pts_b, rads_b, sides=9)

        # Export anchors starting early (ak=3, 5, 7, 9) so twigs & foliage weave cohesively across the whole umbrella (NO bare sticks!)
        for ak in (3, 5, 7, 9):
            p_bl = pts_b[ak]
            t_bl = pts_b[min(steps - 1, ak + 1)] - pts_b[max(0, ak - 1)]
            t_bl /= max(float(np.linalg.norm(t_bl)), 1e-6)
            bough_anchors.append({
                "pos_yup": [float(p_bl[0]), float(p_bl[2]), float(-p_bl[1])],
                "dir_yup": [float(t_bl[0]), float(t_bl[2]), float(-t_bl[1])],
                "radius_m": float(rads_b[ak]),
                "is_tip": (ak == 9),
                "bough_idx": bi,
            })

    me = bpy.data.meshes.new(f"UtahJuniperVDB_v{variant}")
    bm.to_mesh(me); bm.free()
    obj = bpy.data.objects.new(me.name, me)
    bpy.context.collection.objects.link(obj)

    # Single-piece OpenVDB fusion -> deep webbed collars, zero tube seams, zero open edges!
    _vdb_remesh_and_decimate(obj, voxel_size=0.022, target_tris=24000, smooth_iters=1)

    # Sculpt deep vertical twisted fibrous bark furrows directly into the VDB mesh vertices!
    me = obj.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32); me.vertices.foreach_get("co", co); p = co.reshape(n, 3)
    no = np.empty(n * 3, dtype=np.float32); me.vertices.foreach_get("normal", no); nrm = no.reshape(n, 3)
    ang = np.arctan2(p[:, 1], p[:, 0]) + 0.55 * p[:, 2]
    furrow = (
        0.55 * np.sin(14.0 * ang + 1.6 * p[:, 2] + seed)
        + 0.30 * np.sin(29.0 * ang - 2.4 * p[:, 2] + seed * 1.7)
        + 0.15 * np.cos(52.0 * ang + 3.2 * p[:, 2])
    )
    # Sharpen fibrous shredded juniper bark ridges (strongest on lower trunk & heavy boughs!)
    f_weight = np.clip(1.0 - (p[:, 2] - 2.0) / 3.5, 0.35, 1.0)
    disp = nrm * ((0.016 * np.sign(furrow) * (np.abs(furrow) ** 0.72) * f_weight)[:, None])
    me.vertices.foreach_set("co", (p + disp).astype(np.float32).ravel())
    me.update()

    info = _export_yup_npz(obj, out_dir / f"juniper_vdb_v{variant}.npz", is_wood=True)
    info["bough_anchors"] = bough_anchors
    return info


def main() -> None:
    argv = sys.argv
    cfg_path = Path(argv[argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 202))

    result = {"flagstones": [], "talus": [], "cliffs": [], "junipers": []}
    for v in range(3):
        result["flagstones"].append(_sculpt_flagstone_ledge(v, seed + 100, out_dir))
        result["talus"].append(_sculpt_talus_block(v, seed + 200, out_dir))
        result["cliffs"].append(_sculpt_cliff_bastion(v, seed + 300, out_dir))
    for v in range(2):
        result["junipers"].append(_sculpt_vdb_utah_juniper(v, seed + 400, out_dir))

    (out_dir / "_blender_redrock_sculpt_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
