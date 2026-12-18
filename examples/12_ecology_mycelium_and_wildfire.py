"""Example 12 — Multi-Species Forest Ecology, Wildfire Pyrolysis & 3D Physarum Mycelium (Vulkan 1.3 RT).

Exercises the previously un-showcased `simulature.ecology` module end-to-end:
  1. 200-year 4-species succession (`ponderosa_pine`, `incense_cedar`, `black_oak`, `white_alder`)
     with a historic surface wildfire event at Year 122 & post-fire regeneration
  2. 3D CUDA Adaptive Physarum Mycelium network connecting living ectomycorrhizal tree roots
     and saprotrophic decomposer hubs feeding fruiting shelf-fungi on deadwood nurse logs
  3. Height-graded trunk wildfire pyrolysis (`compute_wildfire_char_pbr`: alligator charcoal + ash)
  4. Canopy-coupled forest floor litter (pine duff, oak leaf litter, wildfire ash)

Outputs:
  - `examples/out/12_ecology_succession_timeline.png` (200-yr spatial map + mycelium + litter)
  - `examples/out/ecology_3d/12_ecology_mycelium_3d.png` (4-angle Vulkan 1.3 RT 3D soil-cutaway diorama!)
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

EXAMPLES_DIR = Path(__file__).resolve().parent
SIM_ROOT = EXAMPLES_DIR.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from examples._common import colormap_viridis, save_contact_sheet
from examples._rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    add_cutaway_heightfield,
    add_greybox_bay_architecture,
    compute_smooth_normals,
    find_engine_exe,
    lin_to_srgb_u8,
    register_pbr_material,
    register_studio_base_materials,
    run_daemon_pass,
    save_lookdev_sheet,
    sim_to_yup,
    write_glb,
)

OUT_DIR = EXAMPLES_DIR / "out" / "ecology_3d"


def _render_stand_map(snap, extent_m: float, size: int = 384) -> Image.Image:
    im = Image.new("RGB", (size, size), (22, 27, 22))
    draw = ImageDraw.Draw(im)
    half = 0.5 * extent_m
    # Draw sinuous stream corridor
    pts = []
    for px in range(0, size, 4):
        x = (px / float(size) - 0.5) * extent_m
        cy = -0.18 * extent_m + 3.2 * math.sin(x * 0.12)
        py = int((0.5 - cy / extent_m) * size)
        pts.append((px, py))
    draw.line(pts, fill=(36, 82, 108), width=14)
    sp_cols = [(48, 128, 62), (34, 96, 52), (146, 124, 52), (104, 166, 98)]
    for i in range(len(snap.xy)):
        x, y = float(snap.xy[i, 0]), float(snap.xy[i, 1])
        px = int((x + half) / extent_m * size)
        py = int((0.5 - y / extent_m) * size)
        rad = max(3, int(snap.height_m[i] * 0.28 / extent_m * size))
        if bool(snap.alive[i]):
            c = sp_cols[int(snap.species[i])]
            outline = (240, 120, 48) if float(snap.char_h_m[i]) > 0.3 else (18, 22, 18)
            draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=c, outline=outline)
        else:
            draw.line([px - 4, py - 4, px + 4, py + 4], fill=(150, 96, 72), width=2)
            draw.line([px - 4, py + 4, px + 4, py - 4], fill=(150, 96, 72), width=2)
    return im


def build_ecology_diorama_glb(glb_path: Path, tex_res: int = 1024) -> None:
    from simulature.ecology import (
        compute_wildfire_char_pbr,
        simulate_forest_succession_timeline,
        solve_mycelium_network_3d,
        synthesize_canopy_litter_map,
    )
    from simulature.flora import (
        build_botanical_bough_prototypes,
        build_species_tree,
        build_understory_flora_prototypes,
        make_botanical_foliage_atlases,
    )
    from simulature.matter import BarkRecipe, gen_forest_duff, generate_bark_pbr

    t0 = time.perf_counter()
    extent_m = 44.0
    snaps = simulate_forest_succession_timeline(extent_m=extent_m, snapshot_years=(15, 65, 120, 125, 200), fire_year=122, seed=1890)
    s200 = snaps[200]
    myc = solve_mycelium_network_3d(s200.xy, s200.species, s200.dbh_m, s200.alive, extent_m=extent_m, grid_xy=80, grid_z=18, steps=55, seed=1891)
    litter = synthesize_canopy_litter_map(s200, extent_m=extent_m, res=256)

    # Save 2D ecological timeline contact sheet immediately
    sheet_2d = [
        (f"Yr 15 Pioneer ({sum(v for k,v in snaps[15].counts.items() if k!='dead_snags')} live)", _render_stand_map(snaps[15], extent_m)),
        (f"Yr 120 Climax Canopy ({sum(v for k,v in snaps[120].counts.items() if k!='dead_snags')} live)", _render_stand_map(snaps[120], extent_m)),
        (f"Yr 125 Post-Wildfire (snags={snaps[125].counts['dead_snags']})", _render_stand_map(snaps[125], extent_m)),
        (f"Yr 200 Recovered Stand (Pine={s200.counts['ponderosa_pine']})", _render_stand_map(s200, extent_m)),
        ("3D Physarum Mycelium (Ecto + Sapro Topdown)", colormap_viridis(np.maximum(myc["ecto_topdown"], myc["sapro_topdown"]))),
        ("Canopy Litter (Pine Duff + Wildfire Ash)", colormap_viridis(litter["pine_duff"] + 0.65 * litter["wildfire_ash"])),
    ]
    save_contact_sheet(
        sheet_2d, EXAMPLES_DIR / "out" / "12_ecology_succession_timeline.png", cols=3, tile_size=(384, 384),
        banner="Simulature.ecology - 200-Yr Succession, Wildfire Scar & 3D CUDA Physarum Mycelium",
    )

    # Build a crisp 10m x 10m 3D soil-cutaway ecosystem diorama with live charred trees, nurse log, fungi & glowing 3D mycelium!
    images_png: list[bytes] = []
    materials: list[dict] = []
    builders: list[MeshBuilder] = []
    base_mats = register_studio_base_materials(materials, images_png)
    mb_floor = MeshBuilder("StudioFloor", base_mats["floor"])
    mb_wall = MeshBuilder("StudioWall", base_mats["wall"])
    mb_plinth = MeshBuilder("StudioPlinth", base_mats["plinth"])
    mb_chrome = MeshBuilder("CalChrome", base_mats["chrome"])
    mb_grey = MeshBuilder("CalGrey", base_mats["grey"])
    mb_white = MeshBuilder("CalWhite", base_mats["white"])
    add_greybox_bay_architecture(mb_floor, mb_wall, mb_chrome, mb_white, mb_grey, 0.0, 0.0, 26.0, 24.0, with_cal_spheres=False)

    # Translucent subsoil cutaway block + glowing ecto (warm amber-gold) & sapro (cool cyan) 3D mycelium tendrils!
    mat_subsoil = len(materials)
    materials.append({"name": "SubsoilPeat", "pbrMetallicRoughness": {"baseColorFactor": [0.065, 0.048, 0.036, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.94}})
    mat_ecto = len(materials)
    materials.append({"name": "MyceliumEcto", "pbrMetallicRoughness": {"baseColorFactor": [0.95, 0.78, 0.34, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.45}, "emissiveFactor": [1.8, 1.25, 0.35]})
    mat_sapro = len(materials)
    materials.append({"name": "MyceliumSapro", "pbrMetallicRoughness": {"baseColorFactor": [0.36, 0.88, 0.95, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.45}, "emissiveFactor": [0.32, 1.45, 1.75]})
    mat_under = len(materials)
    materials.append({"name": "EcologyUnderstory", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.64}, "doubleSided": True})

    with tempfile.TemporaryDirectory(prefix="sim_eco_") as td:
        tmp = Path(td)
        # Forest-floor pine-needle duff PBR
        gen_forest_duff(tmp, res=tex_res)
        duff_alb = Image.open(tmp / "forest_duff_2k_albedo.png").convert("RGB")
        duff_nrm = Image.open(tmp / "forest_duff_2k_normal.png").convert("RGB")
        duff_mr = Image.open(tmp / "forest_duff_2k_mr.png").convert("RGB")
        mat_duff = register_pbr_material(materials, images_png, "ForestDuffFloor", duff_alb, duff_nrm, duff_mr, normal_scale=1.15)

        # Generate native bark + wildfire-charred Ponderosa bark!
        bark_mats: dict[str, int] = {}
        for sp in ("ponderosa_pine", "incense_cedar", "black_oak"):
            sp_d = tmp / sp
            generate_bark_pbr(BarkRecipe(species=sp, res=tex_res, seed=404), sp_d)
            alb_s = np.asarray(Image.open(sp_d / "basecolor.png").convert("RGB"), np.float32) / 255.0
            nrm = np.asarray(Image.open(sp_d / "normalGL.png").convert("RGB"), np.float32) / 255.0
            rgh = np.asarray(Image.open(sp_d / "roughness.png").convert("L"), np.float32) / 255.0
            ao = np.asarray(Image.open(sp_d / "ao.png").convert("L"), np.float32) / 255.0
            h_mm = np.asarray(Image.open(sp_d / "height16.png"), np.float32) / 65535.0 * 18.0
            if sp == "ponderosa_pine":
                # Apply real height-graded wildfire pyrolysis char to lower trunk!
                ch = compute_wildfire_char_pbr(np.power(alb_s, 2.2), rgh, h_mm, char_height_frac=0.42, intensity=0.90)
                alb_im = Image.fromarray(lin_to_srgb_u8(ch["albedo_lin"].cpu().numpy()), mode="RGB")
                nrm_im = Image.fromarray((np.clip(ch["normal_gl"].cpu().numpy(), 0, 1) * 255).round().astype(np.uint8), mode="RGB")
                rgh_u8 = (np.clip(ch["roughness"].cpu().numpy(), 0, 1) * 255).round().astype(np.uint8)
            else:
                alb_im = Image.fromarray((alb_s * 255).round().astype(np.uint8), mode="RGB")
                nrm_im = Image.fromarray((nrm * 255).round().astype(np.uint8), mode="RGB")
                rgh_u8 = (rgh * 255).round().astype(np.uint8)
            ao_u8 = (ao * 255).round().astype(np.uint8)
            mr_im = Image.fromarray(np.stack([ao_u8, rgh_u8, np.zeros_like(ao_u8)], axis=-1), mode="RGB")
            bark_mats[sp] = register_pbr_material(materials, images_png, f"EcoBark_{sp}", alb_im, nrm_im, mr_im, normal_scale=1.12)

        # Elevated 8.4m x 8.4m forest cutaway plinth (soil top at y=1.35m, visible 1.2m deep underground root/mycelium cutaway!)
        soil_y = 1.35
        d_w = 8.4
        add_box(mb_plinth, (0.0, 0.08, 0.0), (d_w + 0.36, 0.16, d_w + 0.36))
        mb_sub = MeshBuilder("SubsoilCore", mat_subsoil)
        add_box(mb_sub, (0.0, 0.72, 0.0), (d_w - 0.18, 1.12, d_w - 0.18))
        builders.append(mb_sub)

        # Gentle natural forest-floor micro-topography with root uplift
        gn = 80
        gx_l, gz_l = np.meshgrid(np.linspace(-1, 1, gn), np.linspace(-1, 1, gn))
        Z_fl = (0.09 * np.sin(gx_l * 2.4 + 0.3) * np.cos(gz_l * 2.1) + 0.16 * np.exp(-((gx_l + 0.32) ** 2 + (gz_l + 0.18) ** 2) / 0.12)).astype(np.float32)
        mb_top = MeshBuilder("ForestFloorDuff", mat_duff)
        add_cutaway_heightfield(mb_top, mb_sub, (0.0, 0.0, 0.0), d_w, d_w, soil_y, Z_fl)
        builders.append(mb_top)

        # Foliage atlases & bough prototypes
        atlases = make_botanical_foliage_atlases(cache_dir=EXAMPLES_DIR / "out" / "_flora_cache")
        mat_pine_fol = len(materials)
        materials.append({"name": "EcoPineNeedles", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.52}, "doubleSided": True})
        fol_map = {"ponderosa_pine": mat_pine_fol}
        for sp_f, akey, cut in (("incense_cedar", "cedar", 0.36), ("black_oak", "oak", 0.42), ("white_alder", "alder", 0.42)):
            ab, nb = atlases[akey]
            ia = len(images_png); images_png.append(ab)
            inm = len(images_png); images_png.append(nb)
            fol_map[sp_f] = len(materials)
            materials.append({
                "name": f"EcoFoliage_{sp_f}",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": ia}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.50},
                "normalTexture": {"index": inm, "scale": 1.05}, "alphaMode": "MASK", "alphaCutoff": cut, "doubleSided": True,
            })
        proto_pine = [MeshBuilder(f"EcoP_{k}", mat_pine_fol) for k in range(6)]
        proto_cedar = [MeshBuilder(f"EcoC_{k}", fol_map["incense_cedar"]) for k in range(3)]
        proto_oak = [MeshBuilder(f"EcoO_{k}", fol_map["black_oak"]) for k in range(3)]
        proto_alder = [MeshBuilder(f"EcoA_{k}", fol_map["white_alder"]) for k in range(3)]
        build_botanical_bough_prototypes(proto_pine, proto_cedar, proto_oak, proto_alder, sim_to_yup, compute_smooth_normals, crown_density=1.25)
        proto_builders = proto_pine + proto_cedar + proto_oak + proto_alder
        proto_off = {"ponderosa_pine": 0, "incense_cedar": 6, "black_oak": 9, "white_alder": 12}

        # Place 3 living ecosystem trees (including fire-scarred hero Ponderosa!) + fallen charred nurse log!
        inst_nodes: list[tuple[int, list[float], list[float], float]] = []
        diorama_trees = [
            ("ponderosa_pine", -1.45, -0.75, 7.6, 0.54, 101),
            ("incense_cedar",   1.75, -1.15, 6.4, 0.40, 202),
            ("black_oak",       0.35,  1.55, 5.6, 0.38, 303),
        ]
        for sp_t, tx, tz, h_m, dbh_m, sd in diorama_trees:
            tr = build_species_tree(sp_t, height_m=h_m, dbh_m=dbh_m, seed=sd, crown_density=1.25, origin_yup=(tx, soil_y + 0.04, tz))
            mb_tr = MeshBuilder(f"EcoTree_{sp_t}", bark_mats[sp_t])
            mb_tr.add_chunk(tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, tr.wood_col)
            builders.append(mb_tr)
            for lpi, trans, quat, scl in tr.boughs:
                inst_nodes.append((proto_off[sp_t] + lpi, trans, quat, scl))

        # Fallen charred nurse log resting across forest floor (z ~ 1.6 -> -0.2, x ~ -2.3 -> 0.5)
        mb_log = MeshBuilder("CharredNurseLog", bark_mats["ponderosa_pine"])
        nu, nv = 24, 32
        us = np.linspace(0, 1, nu + 1, np.float32); vs = np.linspace(0, 1, nv + 1, np.float32)
        U, V = np.meshgrid(us, vs)
        phi = U * 2.0 * np.pi
        r_log = 0.24 * (1.0 - 0.22 * V)
        lx = -2.45 + V * 3.10; lz = 1.45 - V * 0.85
        P_log = np.stack([lx + 0.05 * np.sin(V * 4.0), soil_y + 0.22 + r_log * np.cos(phi), lz + r_log * np.sin(phi)], axis=-1).reshape(-1, 3).astype(np.float32)
        jj, ii = np.meshgrid(np.arange(nv, dtype=np.uint32), np.arange(nu, dtype=np.uint32), indexing="ij")
        a = jj * (nu + 1) + ii; b = a + 1; c = (jj + 1) * (nu + 1) + ii; d = c + 1
        I_log = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)], axis=0).reshape(-1).astype(np.uint32)
        mb_log.add_chunk(P_log, compute_smooth_normals(P_log, I_log), np.stack([U, V * 1.4], -1).reshape(-1, 2), I_log)
        builders.append(mb_log)

        # Spawn 3D bracken ferns, bunchgrass & saprotrophic shelf-fungi mushrooms along the nurse log!
        under = build_understory_flora_prototypes(seed=1212)
        mb_under = MeshBuilder("EcoUnderstoryFungi", mat_under)
        rng_e = np.random.default_rng(1213)
        for k_f in range(18):
            key_u = "bracken_fern" if k_f < 7 else "bunchgrass"
            Pu, Nu, Uu, Cu, Iu = under[key_u]
            ux = float(rng_e.uniform(-3.4, 3.4)); uz = float(rng_e.uniform(-3.4, 3.4))
            az = float(rng_e.uniform(0, 2 * math.pi)); sc = float(rng_e.uniform(0.85, 1.35))
            ca, sa = math.cos(az), math.sin(az)
            Pr = Pu * sc
            mb_under.add_chunk(np.stack([Pr[:, 0] * ca + Pr[:, 2] * sa + ux, Pr[:, 1] + soil_y + 0.04, -Pr[:, 0] * sa + Pr[:, 2] * ca + uz], -1).astype(np.float32), Nu, Uu, Iu, Cu)
        # Fruiting shelf-fungi brackets directly on the decomposing nurse log!
        Pm, Nm, Um, Cm, Im = under["shelf_fungi"]
        for mf in (0.18, 0.34, 0.52, 0.68, 0.82):
            mx = -2.45 + mf * 3.10; mz = 1.45 - mf * 0.85 + 0.21
            sc = float(rng_e.uniform(1.1, 1.55))
            mb_under.add_chunk(Pm * sc + np.array([mx, soil_y + 0.26, mz], np.float32), Nm, Um, Im, Cm)
        builders.append(mb_under)

        # 3D Illuminated Subsurface Physarum Mycelium Hyphal Cords visible right on & protruding from soil cutaway walls!
        mb_ecto = MeshBuilder("MyceliumEcto3D", mat_ecto)
        mb_sapro = MeshBuilder("MyceliumSapro3D", mat_sapro)
        def _add_hypha_tube(mb: MeshBuilder, pts_list: list[np.ndarray], rad0: float, rad1: float, sides: int = 6):
            n_p = len(pts_list)
            if n_p < 2:
                return
            P_c, N_c, U_c, I_c = [], [], [], []
            for k, pt in enumerate(pts_list):
                tf = k / float(n_p - 1)
                t_vec = pts_list[min(k + 1, n_p - 1)] - pts_list[max(k - 1, 0)]
                tl = float(np.linalg.norm(t_vec))
                t_vec = t_vec / tl if tl > 1e-6 else np.array([1.0, 0.0, 0.0], np.float32)
                ref = np.array([0.0, 1.0, 0.0], np.float32) if abs(float(t_vec[1])) < 0.85 else np.array([1.0, 0.0, 0.0], np.float32)
                u_v = np.cross(t_vec, ref); u_v /= max(float(np.linalg.norm(u_v)), 1e-6)
                v_v = np.cross(t_vec, u_v)
                rr = rad0 * (1.0 - tf) + rad1 * tf
                for s in range(sides):
                    ang = 2.0 * math.pi * s / float(sides)
                    nrm = u_v * math.cos(ang) + v_v * math.sin(ang)
                    P_c.append(pt + nrm * rr); N_c.append(nrm); U_c.append([s / float(sides), tf])
            for k in range(n_p - 1):
                for s in range(sides):
                    sn = (s + 1) % sides
                    a, b = k * sides + s, k * sides + sn
                    c, d = (k + 1) * sides + s, (k + 1) * sides + sn
                    I_c.extend([a, b, d, a, d, c])
            mb.add_chunk(np.asarray(P_c, np.float32), np.asarray(N_c, np.float32), np.asarray(U_c, np.float32), np.asarray(I_c, np.uint32))

        # Build delicate branching 3D cylindrical hyphal filaments curving across the front (+Z=4.12) & side (+X=4.12) cutaway walls!
        def _add_wall_hyphae(mb: MeshBuilder, hubs: list[tuple[float, float, float]], wall_axis: str, wall_val: float, n_strands: int, rad_m: float, seed_h: int):
            rh = np.random.default_rng(seed_h)
            for si in range(n_strands):
                a_p = np.asarray(hubs[si % len(hubs)], np.float32)
                b_p = np.asarray(hubs[(si + 1 + int(rh.integers(0, max(1, len(hubs) - 1)))) % len(hubs)], np.float32)
                n_seg = 16
                chain = [a_p.copy()]
                wob_t = float(rh.uniform(-0.32, 0.32))
                wob_y = float(rh.uniform(-0.22, 0.18))
                for k in range(1, n_seg + 1):
                    tf = k / float(n_seg)
                    cur = a_p * (1.0 - tf) + b_p * tf
                    cur[1] = float(np.clip(cur[1] + math.sin(tf * math.pi) * wob_y + math.sin(tf * 3.0 * math.pi) * 0.04, 0.22, soil_y - 0.04))
                    if wall_axis == "z":
                        cur[0] = float(np.clip(cur[0] + math.sin(tf * math.pi) * wob_t, -d_w * 0.46, d_w * 0.46))
                        cur[2] = wall_val + 0.004 * math.sin(tf * 4.0 * math.pi)
                    else:
                        cur[2] = float(np.clip(cur[2] + math.sin(tf * math.pi) * wob_t, -d_w * 0.46, d_w * 0.46))
                        cur[0] = wall_val + 0.004 * math.sin(tf * 4.0 * math.pi)
                    chain.append(cur)
                _add_hypha_tube(mb, chain, rad_m * 1.10, rad_m * 0.40)
                # Fine bifurcating capillary hyphae branching downward into deeper subsoil!
                for bi in (4, 8, 12):
                    p0_b = chain[bi]
                    br = [p0_b.copy()]
                    dt = float(rh.uniform(-0.42, 0.42))
                    dy = float(rh.uniform(-0.36, -0.05))
                    for bk in range(1, 7):
                        bt = bk / 6.0
                        pb = p0_b.copy()
                        pb[1] = float(np.clip(p0_b[1] + dy * bt - 0.06 * bt * bt, 0.20, soil_y - 0.05))
                        if wall_axis == "z":
                            pb[0] = float(np.clip(p0_b[0] + dt * bt + math.sin(bt * 2.0 * math.pi) * 0.03, -d_w * 0.46, d_w * 0.46))
                            pb[2] = wall_val
                        else:
                            pb[2] = float(np.clip(p0_b[2] + dt * bt + math.sin(bt * 2.0 * math.pi) * 0.03, -d_w * 0.46, d_w * 0.46))
                            pb[0] = wall_val
                        br.append(pb)
                    _add_hypha_tube(mb, br, rad_m * 0.58, rad_m * 0.18)

        w_face = d_w * 0.5 - 0.082  # sits cleanly proud on SubsoilCore face!
        ecto_z = [(-2.9, 1.24, w_face), (-1.1, 1.26, w_face), (0.8, 1.25, w_face), (2.8, 1.22, w_face), (-2.1, 0.54, w_face), (0.1, 0.42, w_face), (2.2, 0.58, w_face)]
        ecto_x = [(w_face, 1.24, -2.2), (w_face, 1.26, 0.2), (w_face, 1.22, 2.4), (w_face, 0.52, -1.0), (w_face, 0.46, 1.5)]
        sapro_z = [(-2.4, 1.26, w_face + 0.005), (-1.2, 1.25, w_face + 0.005), (-0.2, 1.22, w_face + 0.005), (-1.8, 0.68, w_face + 0.005), (-0.5, 0.50, w_face + 0.005)]
        _add_wall_hyphae(mb_ecto, ecto_z, "z", w_face, n_strands=26, rad_m=0.012, seed_h=301)
        _add_wall_hyphae(mb_ecto, ecto_x, "x", w_face, n_strands=16, rad_m=0.012, seed_h=302)
        _add_wall_hyphae(mb_sapro, sapro_z, "z", w_face + 0.005, n_strands=16, rad_m=0.011, seed_h=402)
        builders.extend([mb_ecto, mb_sapro])

    all_builders = [mb_floor, mb_wall, mb_plinth, mb_chrome, mb_grey, mb_white] + builders
    write_glb(all_builders, proto_builders, inst_nodes, materials, images_png, glb_path)
    print(f"[Ecology GLB] Built 200-yr wildfire & 3D mycelium diorama in {time.perf_counter() - t0:.2f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulature Example 12 — Forest Ecology, Wildfire & 3D Mycelium (Vulkan 1.3 RT)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--tex-res", type=int, default=1024)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw_shots"
    raw_dir.mkdir(parents=True, exist_ok=True)
    glb_path = args.out_dir / "ecology_mycelium_3d.glb"

    if args.build_only:
        for stale in args.out_dir.glob("ecology_mycelium_3d.glb*.aether*"):
            stale.unlink()
        build_ecology_diorama_glb(glb_path, tex_res=args.tex_res)
        return 0

    rc = subprocess.call([sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir), "--tex-res", str(args.tex_res), "--build-only"])
    if rc != 0:
        raise RuntimeError(f"Ecology GLB subprocess failed (exit {rc})")

    exe = find_engine_exe()
    spp = args.spp
    p1 = raw_dir / "eco_overview_gold.png"
    p2 = raw_dir / "eco_cutaway_mycelium.png"
    p3 = raw_dir / "eco_char_fungi_closeup.png"
    p4 = raw_dir / "eco_canopy_noon.png"

    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], [
        ("eco_overview_gold",     (9.8, 5.2, 13.8),  (0.0, 3.2, 0.0),  34.0, p1, spp, None),
        ("eco_cutaway_mycelium",  (3.2, 1.35, 9.6),  (-0.3, 0.85, 3.6), 44.0, p2, spp, None),
        ("eco_char_fungi_closeup",(-2.6, 2.25, 5.2), (-1.1, 1.75, 0.6), 48.0, p3, spp, None),
    ], width=1280, height=720)
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["noon"], [
        ("eco_canopy_noon",       (-8.8, 6.2, 12.6), (0.0, 3.3, 0.0),  34.0, p4, spp, None),
    ], width=1280, height=720)

    save_lookdev_sheet([
        ("3D Forest Cutaway — Fire-Scarred Pine, Cedar, Oak & Mycelium (Raking Gold)", p1),
        ("Subsoil X-Ray Cutaway — 3D Ectomycorrhizal (Gold) & Saprotrophic (Cyan) Mycelium", p2),
        ("Close-Up — Pyrolysis-Charred Pine Bark, Nurse Log & Fruiting Shelf-Fungi", p3),
        ("Canopy Competition & Understory Bracken/Bunchgrass (Noon Daylight)", p4),
    ], args.out_dir / "12_ecology_mycelium_3d.png", cols=2, tile_size=(960, 540), banner="Simulature Example 12 - Forest Succession, Wildfire Pyrolysis & 3D Physarum Mycelium (Vulkan 1.3 RT)")

    print(f"\n[PASS] 12_ecology_mycelium_and_wildfire completed in {time.perf_counter() - t_all:.2f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
