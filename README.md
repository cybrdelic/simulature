# Simulature

**GPU-Accelerated Differentiable Multi-Physics World, Material & Ecology Simulation Engine** (PyTorch CUDA + Vulkan 1.3 Hardware Ray-Tracing LookDev & Quantitative Validation).

Simulature synthesizes engine-agnostic 2K/4K PBR materials, botanical flora, geomorphology, coupled ecosystems, climate weathering, continuum fracture & progressive wear mechanics, inverse Photo-to-Physics recipes, and multi-modal physical/sensor ground truth strictly from first-principles continuum, DEM, and mesoscale physics on CUDA (zero external scans, zero pretrained neural weights).

## Modular Package Architecture (`simulature/`)

| Module | Domain | Key Capabilities |
|---|---|---|
| `simulature.matter` | Bulk & Surface Material Physics | Shared GPU continuum/PDE/DEM/ODLA/pyrolysis solvers (`_physics_kernels`), **coupled Zeman FFT-CG + Miehe AT1 Diagonal-PCG phase-field fracture** (`_viscoplastic`), **3-pt DEM contact & Bloore-Domokos curvature-flow abrasion** (`_dem_clasts`), **vectorized ODLA moss & 3D thin-shell PBD leaf litter**, 3D volumetric wood (+ 3D Lotka-Volterra `spalt_field_3d`), **11 multi-species fracture barks** (`bark`), 9 architectural/terrain surfaces, 6 geology/soil + 6 masonry/metal simulators, **18 physics materials** (`geology_physics` [7] + `arch_physics` [11], including gamma-corrected `sierra_granite_2k`), and OpenUSD/MaterialX export (`export_interop`) |
| `simulature.flora` | Unified Biophysical Flora | **14 unified Hallé-Oldeman architectural tree species** (`tree_builder`: space colonization + Borchert-Honda pipe model + Euler-Bernoulli `E_L` elastica wind bending + antisymmetric crown shyness + phototropic light-gap lean + buttress roots + 18-ray palm skirt + weeping willow top-to-bottom UVs), **12 biophysical non-woody plants** (`botanical_plants`: ribbed/spined saguaro, cladode prickly pear, 137.5° golden-angle agave, 4-variant wind-torn banana & fenestrated monstera, radial-gill toadstools, lianas, cattails, lilies), and **zero-solid-material real-UV biological PBR maps + 4-variant understory** (`foliage`, `botanical_atlases`) |
| `simulature.terrain` | Geomorphology & Hydrology | **GPU tectonic crust (2D FFT `1/f^(beta+1)` + hillslope roll-off)**, **Glen's Flow Law (`n=3`) glacial U-valley, cirque tarn & tidewater fjord PDEs**, **differential caprock/mudstone scarp retreat**, **wave-energy coastal notching**, **stream-power waterfall knickpoint gorge & alluvial terrace**, **saprolite etchplain kopje & CaCO₃ karst lagoon**, **ring-fault caldera & Bingham viscoplastic lava**, **Ikeda-Parker-Sawai alluvial meander & oxbow**, **outer watershed surround** (flat for civil urban scenes) (`uplift_hydrology`), **Sutherland-Hodgman cleaved polyhedral rockfall & ballistic talus simulator** (`rockfall`), 8-dir hydraulic erosion, watertight optical water meshes & multi-lithology splat PBR |
| `simulature.ecology` | Coupled Ecological Biome Engine | **Unified 3D biophysical ecology engine** (`_biophysics.py`, `biome_engine`: all 11 natural biomes seeded via GPU tectonic + geomorphology PDEs + engineered urban street crown; Heimsath-Roering creep PDE, 3D voxel Beer-Lambert PAR, conservative Rothermel wildfire, 3D Kirchhoff mycelium, hydrotropic roots, wind-advected dispersal & nurse logs; retired 4 duplicate legacy ecology modules) |
| `simulature.world` | Real-Scale (`1:1 m`) World Engine | Engine-agnostic `1:1 m` glTF 2.0 (`.glb`) world assembler (`scene_assembler`, `gltf_io`) with `1280²–1536²` height-blended ground + **indexed world-space triplanar aperiodic macro-cliffs** (zero Z-fighting overlap band & vertical mineral seepage), `1400 m` horizon ocean ring, cleaved rockfall talus, **100% winter deciduous drop + understory dormancy**, lazy active-only real-UV PBR registration & collision-free 6-perspective cameras (`cameras`, incl. IEEE-754 sky-cloud hash cliff workaround) |
| `simulature.climate` | Coupled Climate & Weathering | GPU terrain-deflected wind, hydraulic runoff & concave puddle pooling, freeze-thaw/frost rime, **mass-conserving upwind wind-drift + D8 avalanche snowpack** (`simulate_snowpack_accumulation`), Beer-Lambert optical water PBR (`synthesize_water_pbr`), anisotropic downward salt-drip & ODLA moss (`weather_fields`) |
| `simulature.mechanics` | Continuum Fracture & Progressive Wear | Orthotropic Hankinson toughness (`solve_fracture_mechanics`), Bekker-Wong tire ruts with 45% mass-conserving mud berms (`simulate_tire_rut_wear`), 4 continuum fracture modes (`mud_desiccation` with Kirchhoff edge curl, `rock_exfoliation`, `wood_split`, `concrete_spall`), and 4 progressive wear modes (`paint_peel`, `traffic_polish`, `metal_scratch`, `fungal_rot`) |
| `simulature.inverse` | Differentiable Photo-to-Physics | PyTorch CUDA inverse continuum + fast Monte-Carlo bicubic steerable Gabor/patch SWD optimizer with Retinex delighting, 2D FFT masonry lattice locking, GGX specular-tail roughness & metallic recovery, phase-coherent upsampling & causal wetness/aging/char counterfactuals (`photo_to_physics`) |
| `simulature.sensing` | Multi-Modal Robotics/AV Sim-to-Real | 23-class physical sensor synthesizer: static/kinetic friction & hydroplaning, 905 nm & 1550 nm LiDAR (Fresnel puddle dropouts), 77 GHz automotive radar RCS, diurnal day/night LWIR thermal-inertia inversion & 16-bit PCM contact audio `.wav` (`multimodal`) |
| `simulature.validate` | Quantitative Photorealism & GLB Gates | Zero-seam toroidal shift-equivariance, 2D autocorrelation anti-tiling, 1/f^beta PSD scaling, linear PBR albedo conservation, **`audit_terrain_pbr_physics`**, **`audit_world_glb_integrity`** (zero-UV primitives, flat solid materials, unused images, size/image MB budgets), and **per-panel `audit_3d_lookdev_render(grid_rc=(2,3))`** (exposure, crush, lower-60% black gash & upper-35% sky seam detectors) |

> **Clean Separation Rule:** Simulature outputs engine-agnostic assets only (`.png`/`.npz`/`.json`/`.wav`/`.glb`). Zero edits were made to `cybrvybe-engine` (upstream sky-cloud hash bug logged in [docs/engine_bug_reports.md](docs/engine_bug_reports.md)).

## Verified Performance & Audits (Phases A–D, NVIDIA GeForce RTX 4060 Laptop GPU)

| Benchmark | Resolution / Size | Time | Quantitative Gate |
|---|---|---:|---|
| **25-Suite Multi-Physics GPU Test Bench** (`tests/test_multiphysics.py`) | 128²–512² across all 10 modules (incl. Suites 22–25) | **Suites 1–22 + 24 + 25 + synced 23** (shared GPU) | **25/25 PASS** (Suite 23 `PF avg=2.090s`, Suite 24 `5.09s`, Suite 25 `17.76s`) |
| **Biophysical Flora Studio** (`examples/18_biophysical_flora_3d.py`) | 9 trees + 9 plants, 18 Vulkan 1.3 RT shots (`40.11 MB`) | **222.4 s** (cold atlas rebuild) | `297,728` tris, `0.00%` blown, `0.01%` crush (`passed=True`) |
| **`yosemite_valley` (summer)** ([sheet](examples/out/living_biomes_6views_3d/yosemite_valley_6views_3d.png)) | 88 m glacial U-valley, `63.78 MB` GLB (`37.49 MB` imgs) | **40.3 s** (+`6.3 s` eco) | `4.07M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.02%` crush |
| **`yosemite_valley` (winter)** ([sheet](examples/out/living_biomes_6views_3d/yosemite_valley_winter_6views_3d.png)) | 88 m glacial U-valley, `54.84 MB` GLB (`31.37 MB` imgs) | **43.4 s** (+`6.6 s` eco) | `3.76M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.00%` crush |
| **`red_rock_desert` (summer)** ([sheet](examples/out/living_biomes_6views_3d/red_rock_desert_6views_3d.png)) | 88 m Navajo canyon, `43.17 MB` GLB (`24.75 MB` imgs) | **62.8 s** (+`7.6 s` eco) | `1.80M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.00%` crush |
| **`coastal_bluff` (summer)** ([sheet](examples/out/living_biomes_6views_3d/coastal_bluff_6views_3d.png)) | 88 m sea bluff + `1400 m` ocean, `51.56 MB` GLB (`29.56 MB` imgs) | **34.6 s** (+`4.6 s` eco) | `3.43M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.03%` crush |
| **`tropical_rainforest` (summer)** ([sheet](examples/out/living_biomes_6views_3d/tropical_rainforest_6views_3d.png)) | 84 m waterfall gorge, `79.92 MB` GLB (`33.11 MB` imgs) | **105.7 s** (+`17.1 s` eco) | `3.36M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.46%` crush |
| **`pnw_temperate_rainforest` (summer)** ([sheet](examples/out/living_biomes_6views_3d/pnw_temperate_rainforest_6views_3d.png)) | 92 m redwood terraces, `76.63 MB` GLB (`35.07 MB` imgs) | **72.3 s** (+`19.6 s` eco) | `5.77M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.42%` crush |
| **`arctic_tundra_fjord` (winter)** ([sheet](examples/out/living_biomes_6views_3d/arctic_tundra_fjord_winter_6views_3d.png)) | 92 m calving fjord + ocean, `36.60 MB` GLB (`22.52 MB` imgs) | **58.2 s** (+`17.4 s` eco) | `0.93M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.00%` crush |
| **`savanna_steppe` (summer)** ([sheet](examples/out/living_biomes_6views_3d/savanna_steppe_6views_3d.png)) | 96 m etchplain + kopje, `41.92 MB` GLB (`26.56 MB` imgs) | **56.5 s** (+`13.6 s` eco) | `2.37M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.04%` crush |
| **`mangrove_karst_wetland` (summer)** ([sheet](examples/out/living_biomes_6views_3d/mangrove_karst_wetland_6views_3d.png)) | 84 m karst lagoon + ocean, `67.78 MB` GLB (`28.03 MB` imgs) | **43.7 s** (+`6.4 s` eco) | `2.40M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.00%` crush |
| **`volcanic_basalt_field` (summer)** ([sheet](examples/out/living_biomes_6views_3d/volcanic_basalt_field_6views_3d.png)) | 88 m caldera + lava, `41.97 MB` GLB (`26.69 MB` imgs) | **33.5 s** (+`3.6 s` eco) | `3.44M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.05%` crush |
| **`alpine_cirque` (summer)** ([sheet](examples/out/living_biomes_6views_3d/alpine_cirque_6views_3d.png)) | 92 m glacial cirque + tarn, `47.87 MB` GLB (`26.61 MB` imgs) | **164.9 s** (+`7.8 s` eco) | `5.10M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.01%` crush |
| **`alluvial_meander` (summer)** ([sheet](examples/out/living_biomes_6views_3d/alluvial_meander_6views_3d.png)) | 88 m meander + oxbow, `72.97 MB` GLB (`37.98 MB` imgs) | **92.8 s** (+`40.0 s` eco) | `2.50M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.05%` crush |
| **`urban_street_courtyard` (summer)** ([sheet](examples/out/living_biomes_6views_3d/urban_street_courtyard_6views_3d.png)) | 48 m civil street + facades, `27.74 MB` GLB (`16.03 MB` imgs) | **59.8 s** (+`4.5 s` eco) | `0.75M` tris, `zero_uv=0 flat=0 unused=0`, `terr/glb/render=True`, `0.00%` blown, `0.00%` crush |
| 18 Physics-Simulated Materials (`examples/17_materials_physics_3d.py`) | 1024² (3D RT LookDev, Phase B) | **49.6 s** | `0.00%` blown, `0.02–0.15%` crush (`passed=True`) |

> Note: `tropical_rainforest` was measured prior to lowering the dense-biome cap from `1408² / n_flora_packs>=10` to `1280² / n_flora_packs>=8` (which brought `pnw_temperate_rainforest` from `81.17 MB` to `76.63 MB`); under the committed cap `tropical_rainforest` has additional headroom below `80.0 MB`.

### Remaining Known Limitations
- `cybrvybe-engine/shaders/marine_atmosphere.glsl` `skyHash21` lacks `precise` (upstream read-only bug documented in [docs/engine_bug_reports.md](docs/engine_bug_reports.md)); Simulature works around it in `simulature/world/cameras.py` and `gltf_io.py`, though a faint diagonal sky cloud-edge line can still appear at grazing angles (seen in `tropical_rainforest` Panels 2/5 and `mangrove_karst_wetland` Panel 2).
- On `coastal_bluff` Panel 2 (`Mid-Slope Vista`), the periodic 3-sine `OceanHorizon_1to1` swell normal map produces a faint mid-ocean grazing-angle reflection band (the horizon edge itself is flush at `1400 m`).
- `simulate_outer_watershed_terrain` connects the square core perimeter radially outward, producing a faint diagonal corner crease on open rock bowls (`volcanic_basalt_field` Panels 1/3).
- Minor biome look-dev details observed during Phase D visual review: `tropical_rainforest` banana fronds stand too upright and plunge-pool lily pads cluster centrally; `savanna_steppe` kopje tors read smoother/conical rather than angularly exfoliated, `mudflat_clay_2k` cracks tile slightly large at macro savanna scale, and `savanna_steppe` Panel 5 places the camera near a blunt-stubbed snag; `arctic_tundra_fjord_winter` grass retains an olive-green tint; `mangrove_karst_wetland` Panel 4 sits partially underwater looking across the lagoon bed; `alluvial_meander` Panel 4 places a few foreground lily pads on the damp shoreline margin; `urban_street_courtyard` shows low-spp glass transmission noise and extends flat asphalt to the horizon beyond the pavilion.
- In `red_rock_desert`, a couple of cleaved sandstone blocks stop partway up the canyon slope (deeply embedded, not floating) when reaching the 90-step rockfall integration cap.
- Pre-existing periodic/smooth Stage 1 material designs (e.g. `cobblestone_pavers_2k`, `dry_stacked_stone_2k`, `polished_marble_2k`, `brushed_stainless_2k`, `architectural_glass_2k`) still trigger informational Gate 4 periodicity warnings.
- Suite 23's fracture wall-clock check (`dt_pf < 5.0 s`) ran on a shared RTX 4060 Laptop GPU (`2.28 GiB` held by an external process; `PF avg=2.090s` with `torch.cuda.synchronize()`).

## Quick Start

```powershell
# Install editable package
python -m pip install -e . --no-build-isolation --no-deps

# Generate 2K continuum wood (including --spalting) & multi-species bark packs
python -m simulature matter --material suite --out out
python -m simulature matter --material wood --species sugar_maple --spalting 0.85 --out out/spalted_maple

# Generate architectural, geology, masonry, geology_physics, arch_physics, or all 39 surface suites
python -m simulature surfaces --suite all --res 1024 --out out/surface_suites

# Inspect or synthesize any of the 14 trees & 12 biophysical plants
python -m simulature flora --list
python -m simulature flora --species saguaro_cactus

# Run coupled GPU ecological biome simulation for any of the 12 global biomes
python -m simulature biome --name red_rock_desert --season summer --out out/desert_biome

# Differentiable Photo-to-Physics inverse fit with archetype prior & counterfactuals
python -m simulature inverse --photo path/to/surface.png --archetype masonry --out out/fitted --wetness 0.25

# Export any PBR pack to OpenUSD (.usda) & MaterialX 1.38 (.mtlx) for Unreal/Blender/Houdini/Isaac Sim
python -m simulature export --pack out/surface_suites --stem copper_verdigris_2k --format all

# Run the 25-suite GPU multi-physics test suite
python tests/test_multiphysics.py
```

## Standalone Module & Vulkan 1.3 Hardware RT Examples (`examples/`)

Every Simulature sub-package has self-contained, self-verifying example scripts (zero pre-baked disk prerequisites; outputs write to gitignored `examples/out/`):

| # | Script | Module Exercised | Output / Verification |
|---:|---|---|---|
| 01 | `examples/01_matter_wood_and_bark.py` | `simulature.matter` (wood + bark) | 3 wood cuts + 5 native bark species PBR contact sheet |
| 02 | `examples/02_matter_architectural.py` | `simulature.matter.architectural` | 6 seamless GPU architectural PBR packs |
| 03 | `examples/03_flora_foliage_and_crown.py` | `simulature.flora` | Procedural v5 foliage atlases + monotonic `crown_density` LAI check |
| 04 | `examples/04_terrain_uplift_hydrology.py` | `simulature.terrain` | 8-dir isotropic hydraulic erosion, root uplift, creek/trail mask & `SV18` binary |
| 05 | `examples/05_climate_weathering.py` | `simulature.climate` | Sierra 3D moss cushions vs. coastal salt-spray GPU weathering comparison |
| 06 | `examples/06_mechanics_fracture_and_ruts.py` | `simulature.mechanics` | Orthotropic wood-knot fracture & mass-conserving Bekker-Wong tire ruts |
| 07 | `examples/07_inverse_photo_to_physics.py` | `simulature.inverse` | Differentiable CUDA Photo-to-Physics fit + wet/char counterfactuals |
| 08 | `examples/08_sensing_multimodal.py` | `simulature.sensing` | Hydraulic-puddle friction, 905 nm LiDAR, 77 GHz radar, day/night LWIR & `.wav` |
| 09 | `examples/09_validate_physics_gates.py` | `simulature.validate` | 4 quantitative physics gates + publication-grade diagnostic scorecard PNG |
| 10 | `examples/10_greybox_3d_lookdev.py` | Full 4-Bay 3D LookDev Studio (RT) | 36 Vulkan 1.3 RT shots (7 sheets): arch, barks, 3D woods, climate, terrain, ruts & 4 trees |
| 11 | `examples/11_mechanics_fracture_and_wear_3d.py` | `simulature.mechanics` (3D RT) | 8 displaced 3D specimens: 4 continuum fracture modes + 4 progressive wear modes |
| 12 | `examples/12_ecology_mycelium_and_wildfire.py` | `simulature.ecology` (3D RT) | 200-yr succession + wildfire-charred bark, nurse log fungi & 3D subsoil mycelium cutaway |
| 13 | `examples/13_matter_geology_soils_and_masonry.py` | `simulature.matter` Expanded (3D RT) | 13 new materials in 3D RT: 6 geology/soils + 6 masonry/metals/fabric + 3D Spalted Maple |
| 14 | `examples/14_inverse_real_photo_relighting.py` | `simulature.inverse` (3D RT) | 4-archetype lit-photo delighting, FFT masonry & metallic recovery + 3D RT wet/char relighting |
| 15 | `examples/15_sensing_robotics_av_suite.py` | `simulature.sensing` + `terrain` + `climate` | Synchronized 8-modality Robotics/AV Digital Twin (Vulkan RT RGB + LiDAR + Radar + LWIR + 3 `.wav`) |
| 16 | `examples/16_biomes_and_seasons_3d.py` | Full Ecosystem Coupling (3D RT) | 4 living 3D biome dioramas + 4 coupled physical seasons (25M effective RT tris: 641 trees/boulders, water & snow) |
| 17 | `examples/17_materials_physics_3d.py` | `geology_physics` + `arch_physics` (3D RT) | 18 zero-procedural-art physics materials (Hookean basalt, pahoehoe PDE, ODLA moss, pyrolysis cedar, raindrop glass, etc.) |
| 18 | `examples/18_biophysical_flora_3d.py` | Unified `simulature.flora` (3D RT) | Botanical Studio showcase of all 14 Hallé-Oldeman trees + 12 biophysical cacti, succulents, tropicals, wetlands & fungi |
| 19 | `examples/19_living_biomes_6views_3d.py` | `ecology` + `world` (78 Vulkan RT views) | 12 global real-scale (`1:1 m`) coupled living biomes (+ winter Yosemite) from 6 views each incl. inside eye-level (`1.65 m`) & ground macro (`0.7 m`) |

```powershell
# Run core standalone examples (01..09) and print a PASS/FAIL summary table
python examples/run_all.py

# Include all Vulkan 1.3 Hardware RT 3D LookDev suites (01..19)
python examples/run_all.py --with-3d

# Run any individual example and open its generated sheet
python examples/09_validate_physics_gates.py --show
```

See [REPORT.md](REPORT.md) and `qa/` for calibrated renders and spectral validation notes.
