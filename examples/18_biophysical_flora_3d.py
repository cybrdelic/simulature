"""Example 18 — Unified Biophysical Flora Studio (10 Global Trees + 12 Biophysical Plants, Vulkan 1.3 RT).

Showcases Simulature's unified Palubicki-Runions + Borchert-Honda + Euler-Bernoulli tree
morphogenesis with supersampled botanical leaf/frond atlases & continuum-fractured CUDA bark,
PLUS biophysical cacti/succulents/tropicals/wetland/fungi with real cuticle/venation/gill PBR
and native Vulkan RT backlit foliage translucency.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
EXAMPLES_DIR = Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from _rt_lookdev import (
    LIGHTING_RIGS,
    MeshBuilder,
    add_box,
    compute_smooth_normals,
    find_engine_exe,
    register_pbr_material,
    run_daemon_pass,
    save_lookdev_sheet,
    sim_to_yup,
    write_glb,
)
from simulature.flora import (
    EXTENDED_TREE_SPECIES,
    SPECIES_LEAF_OPTICS,
    TREE_MATERIAL_MAP,
    build_botanical_plant,
    build_global_bough_prototypes,
    build_species_tree,
    make_cactus_and_plant_pbr_maps,
    make_global_tree_atlases,
)
from simulature.matter.bark import BarkRecipe, generate_bark_pbr
from simulature.validate import audit_3d_lookdev_render


def main() -> None:
    t0 = time.perf_counter()
    out_dir = EXAMPLES_DIR / "out" / "biophysical_flora_3d"
    bark_dir = out_dir / "barks"
    atlas_cache = out_dir / "atlas_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Stage 2] Synthesizing Supersampled Botanical Atlases, Cuticle PBR Maps & CUDA Bark Packs...")
    tree_atlases = make_global_tree_atlases(cache_dir=atlas_cache)
    plant_pbr = make_cactus_and_plant_pbr_maps(res=512)

    # Generate real continuum-fractured CUDA bark packs for all required tree bark presets
    bark_keys_needed = sorted({TREE_MATERIAL_MAP[sp][0] for sp in EXTENDED_TREE_SPECIES})
    for bk in bark_keys_needed:
        bsub = bark_dir / bk
        if not (bsub / "basecolor.png").is_file():
            generate_bark_pbr(BarkRecipe(species=bk, res=512, seed=404 + abs(hash(bk)) % 97), bsub)

    materials: list[dict] = []
    images_png: list[bytes] = []

    def _solid(name: str, rgb: tuple[int, int, int], rgh: int, double_sided: bool = False) -> int:
        alb = Image.new("RGB", (64, 64), rgb)
        nrm = Image.new("RGB", (64, 64), (128, 128, 255))
        mr = Image.new("RGB", (64, 64), (255, rgh, 0))
        return register_pbr_material(materials, images_png, name, alb, nrm, mr, normal_scale=0.0, double_sided=double_sided)

    mat_floor = _solid("BotanicalFloor", (62, 66, 70), 210)
    mat_pad = _solid("SoilPad", (54, 44, 34), 232)

    # Register CUDA bark materials
    bark_mats: dict[str, int] = {}
    for bk in bark_keys_needed:
        bsub = bark_dir / bk
        alb = Image.open(bsub / "basecolor.png").convert("RGB")
        nrm = Image.open(bsub / "normalGL.png").convert("RGB")
        rgh = Image.open(bsub / "roughness.png").convert("L")
        ao = Image.open(bsub / "ao.png").convert("L")
        mr = Image.merge("RGB", (ao, rgh, Image.new("L", alb.size, 0)))
        bark_mats[bk] = register_pbr_material(materials, images_png, f"Bark_{bk}", alb, nrm, mr, normal_scale=0.95)

    # Register supersampled foliage atlas materials with physical epicuticular wax roughness from PROSPECT-D traits:
    # Green chlorophyll species route to "BotanicalShrub_*" (flags=0.25 -> bsdf.glsl thinBacklitLeaf chlorophyll glow!),
    # while red maple keeps "MapleLeaf_acer" (flags=0.35 -> warm ruby transmittance without green shift).
    atlas_mats: dict[str, int] = {}
    for tag, (ab, nb) in tree_atlases.items():
        alb = Image.open(io.BytesIO(ab)).convert("RGBA")
        nrm = Image.open(io.BytesIO(nb)).convert("RGB")
        tr_opt = SPECIES_LEAF_OPTICS.get(tag)
        rgh_u8 = int(round(tr_opt.wax_roughness * 255.0)) if tr_opt is not None else 162
        mr = Image.new("RGB", (64, 64), (240, rgh_u8, 0))
        mat_name = "MapleLeaf_acer" if tag == "maple" else f"BotanicalShrub_{tag}"
        atlas_mats[tag] = register_pbr_material(
            materials, images_png, mat_name, alb, nrm, mr,
            normal_scale=0.92, double_sided=True, alpha_mode="MASK", alpha_cutoff=0.40,
        )

    # Register dedicated biophysical plant cuticle & giant leaf PBR+Normal maps
    plant_mats: dict[str, int] = {}
    for key, (alb, nrm, mr) in plant_pbr.items():
        is_alpha = (alb.mode == "RGBA")
        # Include "Leaf"/"Foliage" in name where backlit translucency applies
        mname = (
            f"{key}_LeafFoliage"
            if key in ("banana_leaf", "monstera_leaf", "elephant_ear", "palm_frond", "agave_cuticle", "pine_needle_cuticle", "fern_frond_cuticle", "grass_blade_cuticle", "lily_pad_pbr", "wildflower_petal_pbr")
            else f"Plant_{key}"
        )
        plant_mats[key] = register_pbr_material(
            materials, images_png, mname, alb, nrm, mr,
            normal_scale=0.95, double_sided=True,
            alpha_mode=("MASK" if is_alpha else None), alpha_cutoff=(0.42 if is_alpha else None),
            clearcoat=(0.25 if key in ("monstera_leaf", "banana_leaf", "saguaro_cuticle", "lily_pad_pbr") else None),
            clearcoat_roughness=0.22,
        )
    # Bind every botanical part directly to real biological cuticle/venation/velvet PBR maps (ZERO flat _solid flora!)
    plant_mats["cactus_spines"]     = plant_mats["plant_stem_pbr"]
    plant_mats["cactus_fruit"]      = plant_mats["wildflower_petal_pbr"]
    plant_mats["banana_stem"]       = plant_mats["plant_stem_pbr"]
    plant_mats["tropical_stem"]     = plant_mats["plant_stem_pbr"]
    plant_mats["plant_stem"]        = plant_mats["plant_stem_pbr"]
    plant_mats["sagebrush_wood"]    = bark_mats["california_fan_palm"]
    plant_mats["sagebrush_foliage"] = atlas_mats["sagebrush"]
    plant_mats["liana_stem"]        = bark_mats["red_mangrove"]
    plant_mats["liana_foliage"]     = atlas_mats["mangrove"]
    plant_mats["wetland_foliage"]   = plant_mats["grass_blade_cuticle"]
    plant_mats["lily_pad"]          = plant_mats["lily_pad_pbr"]
    plant_mats["cattail_head"]      = plant_mats["cattail_velvet_pbr"]
    plant_mats["flower_petals"]     = plant_mats["wildflower_petal_pbr"]
    plant_mats["mushroom_stipe"]    = plant_mats["plant_stem_pbr"]

    # Build shared 3D Ada-OMM bough prototypes per global atlas species
    proto_builders: list[MeshBuilder] = []
    proto_base_idx: dict[str, int] = {}
    for tag in ("redwood", "acacia", "aspen", "willow", "maple", "bamboo", "mangrove"):
        proto_base_idx[tag] = len(proto_builders)
        protos = build_global_bough_prototypes(tag, sim_to_yup, compute_smooth_normals)
        for pi, (P, N, U, I, C) in enumerate(protos):
            mb_p = MeshBuilder(f"Proto_{tag}_{pi}", atlas_mats[tag])
            mb_p.add_chunk(P, N, U, I, C)
            proto_builders.append(mb_p)

    mb_floor = MeshBuilder("StudioFloor", mat_floor)
    mb_pad = MeshBuilder("SoilPads", mat_pad)
    add_box(mb_floor, (0.0, -0.05, 0.0), (140.0, 0.10, 60.0))
    builders: list[MeshBuilder] = [mb_floor, mb_pad]
    instanced_nodes: list[tuple[int, list[float], list[float], float]] = []

    # -------------------------------------------------------------------------
    # Row 0 (z = -12 m): 9 Hero Global Biophysical Trees (spaced 13m apart!)
    # -------------------------------------------------------------------------
    tree_specs = [
        ("coast_redwood",      "Coast Redwood (Buttressed + Feathery)",    14.0, 0.92, (0.0, 0.0, 0.0)),
        ("quaking_aspen",      "Quaking Aspen (Chalk Lenticel Bark)",      10.5, 0.30, (0.0, 0.0, 0.0)),
        ("weeping_willow",     "Weeping Willow (Gravity Whip Curtains)",    9.2, 0.62, (0.0, 0.0, 0.0)),
        ("japanese_red_maple", "Japanese Red Maple (7-Lobed Palmate)",      6.4, 0.34, (0.0, 0.0, 0.0)),
        ("savanna_acacia",     "Savanna Acacia (Flat-Top Bipinnate)",       7.8, 0.44, (0.28, 0.0, 0.0)),
        ("california_fan_palm","Calif. Fan Palm (3D Pleated Origami Fans)",10.0, 0.46, (0.35, 0.0, 0.0)),
        ("bamboo_grove",       "Bamboo Grove (Nodal Cantilever Culms)",     8.0, 0.12, (0.25, 0.0, 0.0)),
        ("red_mangrove",       "Red Mangrove (Hydrotropic Stilt Roots)",    6.8, 0.36, (0.0, 0.0, 0.0)),
        ("desert_joshua_tree", "Desert Joshua Tree (Dichotomous Rosettes)", 5.6, 0.38, (0.0, 0.0, 0.0)),
    ]
    tree_shots = []
    for idx, (sp, label, h_m, dbh_m, wvec) in enumerate(tree_specs):
        px = (idx - 4.0) * 14.0
        pz = -12.0
        add_box(mb_pad, (px, 0.05, pz), (6.5, 0.10, 6.5))
        tr = build_species_tree(sp, height_m=h_m, dbh_m=dbh_m, seed=2100 + idx * 17, origin_yup=(px, 0.10, pz), wind_vector_yup=wvec)
        mb_w = MeshBuilder(f"TreeWood_{sp}", bark_mats[tr.bark_key])
        mb_w.add_chunk(tr.wood_pos, tr.wood_nrm, tr.wood_uv, tr.wood_idx, tr.wood_col)
        builders.append(mb_w)
        if tr.fol_pos is not None and len(tr.fol_idx) > 0:
            mb_f = MeshBuilder(f"TreeFol_{sp}", plant_mats[tr.foliage_key])
            mb_f.add_chunk(tr.fol_pos, tr.fol_nrm, tr.fol_uv, tr.fol_idx, tr.fol_col)
            builders.append(mb_f)
        if tr.boughs and tr.foliage_key in proto_base_idx:
            base_i = proto_base_idx[tr.foliage_key]
            for loc_i, pos, rot, scl in tr.boughs:
                instanced_nodes.append((base_i + (loc_i % 3), pos, rot, scl))
        dist = max(9.5, h_m * 1.68)
        tree_shots.append((label, (px + dist * 0.25, h_m * 0.50 + 0.6, pz + dist), (px, h_m * 0.52, pz), 36.0, out_dir / "raw" / f"tree_{idx:02d}.png", 16, None))

    # -------------------------------------------------------------------------
    # Row 1 (z = +12 m): 9 Hero Biophysical Non-Woody Plants (CLOSE-UP MACRO!)
    # -------------------------------------------------------------------------
    plant_specs = [
        ("saguaro_cactus",     "Saguaro Cactus (16-Rib Cuticle + 3D Spines)", 1.0,  2.3, 6.2),
        ("prickly_pear",       "Prickly Pear (Cladode Cuticle + Spines+Fruit)",1.25, 0.52, 2.3),
        ("blue_agave",         "Blue Agave (137.5deg Fibonacci + Wax + Teeth)",1.15, 0.45, 2.1),
        ("sagebrush",          "Sagebrush (Woody Skeleton + 3-Tooth Atlas)",   1.35, 0.55, 2.3),
        ("banana_plant",       "Banana Plant (Wind-Torn Pinnate Leaf Atlas)",  1.0,  1.55, 4.8),
        ("monstera_deliciosa", "Monstera Deliciosa (Fenestrated Leaf Atlas)",  1.2,  0.65, 2.5),
        ("elephant_ear",       "Elephant Ear (Veined Cordate Alocasia)",       1.15, 0.72, 2.7),
        ("cattail_reeds",      "Cattail Reeds (Arching Blades + Typha Heads)", 1.0,  0.75, 2.6),
        ("toadstool_mushrooms","Toadstools (Radial Gill Lamellae + Cuticle)",  2.2,  0.22, 1.05),
    ]
    plant_shots = []
    for idx, (sp, label, scl, look_y, cam_d) in enumerate(plant_specs):
        px = (idx - 4.0) * 11.0
        pz = 14.0
        add_box(mb_pad, (px, 0.05, pz), (3.4, 0.10, 3.4))
        pm = build_botanical_plant(sp, scale=scl, seed=3100 + idx * 19)
        for mkey, P, N, U, C, I in pm.parts:
            if len(I) == 0:
                continue
            P_sh = P + np.array([px, 0.10, pz], np.float32)
            mb_pl = MeshBuilder(f"Plant_{sp}_{mkey}", plant_mats[mkey])
            mb_pl.add_chunk(P_sh, N, U, I, C)
            builders.append(mb_pl)
        # Front-oblique close-up macro camera auditing cuticle normals, spines, venation & gills!
        plant_shots.append((label, (px + cam_d * 0.22, look_y + cam_d * 0.22, pz + cam_d), (px, look_y, pz), 44.0, out_dir / "raw" / f"plant_{idx:02d}.png", 18, None))

    glb_path = out_dir / "biophysical_flora_studio.glb"
    write_glb(builders, proto_builders, instanced_nodes, materials, images_png, glb_path)

    exe = find_engine_exe()
    # Render trees in golden directional sunlight + plants in warm raking daylight (shows spines, ribs & backlit leaves!)
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["noon"], tree_shots, width=768, height=576)
    run_daemon_pass(exe, glb_path, LIGHTING_RIGS["raking"], plant_shots, width=768, height=576)

    sh_trees = save_lookdev_sheet(
        [(s[0], s[4]) for s in tree_shots], out_dir / "01_unified_biophysical_trees_3d.png",
        cols=3, tile_size=(700, 525),
        banner="Simulature Stage 2A - Unified Biophysical Trees (Space Colonization + CUDA Bark + Botanical Atlases)",
    )
    sh_plants = save_lookdev_sheet(
        [(s[0], s[4]) for s in plant_shots], out_dir / "02_biophysical_cacti_plants_3d.png",
        cols=3, tile_size=(700, 525),
        banner="Simulature Stage 2B - Biophysical Cacti, Succulents & Tropicals (Cuticle PBR + 3D Spines + Venation)",
    )
    for sh in (sh_trees, sh_plants):
        aud = audit_3d_lookdev_render(sh)
        print(f"  [Render Audit] {sh.name}: blown={aud['clip_hi_pct']:.2f}% crush={aud['crush_lo_pct']:.2f}% passed={aud['passed']}")
    print(f"\n[Stage 2] Completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
