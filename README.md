# Simulature

**GPU-Accelerated Differentiable Multi-Physics World, Material & Ecology Simulation Engine** (PyTorch CUDA + Vulkan 1.3 Hardware Ray-Tracing LookDev & Quantitative Validation).

Simulature synthesizes engine-agnostic 2K/4K PBR materials, botanical flora, geomorphology, coupled ecosystems, climate weathering, continuum fracture & progressive wear mechanics, inverse Photo-to-Physics recipes, and multi-modal physical/sensor ground truth strictly from first-principles continuum, DEM, and mesoscale physics on CUDA (zero external scans, zero pretrained neural weights).

## Modular Package Architecture (`simulature/`)

| Module | Domain | Key Capabilities |
|---|---|---|
| `simulature.matter` | Bulk & Surface Material Physics | Shared GPU continuum/PDE/DEM/ODLA/pyrolysis solvers (`_physics_kernels`), **coupled Zeman FFT-CG + Miehe AT1 Diagonal-PCG phase-field fracture** (`_viscoplastic`), **3-pt DEM contact & Bloore-Domokos curvature-flow abrasion** (`_dem_clasts`), **vectorized ODLA moss & 3D thin-shell PBD leaf litter**, 3D volumetric wood (+ 3D Lotka-Volterra `spalt_field_3d`), **11 multi-species fracture barks** (`bark`), 9 architectural/terrain surfaces, 6 geology/soil + 6 masonry/metal simulators, **18 physics materials** (`geology_physics` [7] + `arch_physics` [11], including gamma-corrected `sierra_granite_2k`), and OpenUSD/MaterialX export (`export_interop`) |
| `simulature.flora` | Unified Biophysical Flora | **14 unified Hallé-Oldeman architectural tree species** (`tree_builder`: 4–5 order space colonization + Borchert-Honda pipe model + spiral bark fluting, burl swellings, branch collars & flared basal root buttresses + Euler-Bernoulli `E_L` elastica wind bending + antisymmetric crown shyness + phototropic light-gap lean + crooked mangrove prop roots + 18-ray palm skirt + dense multi-strand weeping willow curtains), **billowing old-growth Ponderosa pine needle clouds** (`pine_shoots`), **12 biophysical non-woody plants** (`botanical_plants`), **4-segment parabolic multi-species meadow swards** (`ground_cover`), and **v5 supersampled backlit chlorophyll foliage atlases & volumetric 3D boughs** (`foliage`, `botanical_atlases`) |
| `simulature.terrain` | Geomorphology & Hydrology | **GPU tectonic crust (2D FFT `1/f^(beta+1)` + hillslope roll-off)**, **Glen's Flow Law (`n=3`) glacial U-valley, cirque tarn & tidewater fjord PDEs**, **differential caprock/mudstone scarp retreat**, **wave-energy coastal notching**, **stream-power waterfall knickpoint gorge & alluvial terrace**, **saprolite etchplain kopje & CaCO₃ karst lagoon**, **ring-fault caldera & Bingham viscoplastic lava**, **Ikeda-Parker-Sawai alluvial meander & oxbow**, **outer watershed surround** (`uplift_hydrology`), **well-balanced Audusse 2D Saint-Venant shallow water + sediment + boulder-wake whitewater + coastal dispersive surf/swash + two-layer translucent ballistic 3D waterfall cascade & low plunge-pool foam apron** (`shallow_water`), **true 3D Surface-Nets stratified volumetric overhangs & 4-horizon O/A/B/C Darcy-Richards subsurface soil hydrology** (`volumetric_strata`), **grounded talus-skirted geological outcrops (fractured basalt steps, feathered Navajo slickrock fins, 4-form weathered glacial bedrock, rugged fractured mossy basalt waterfall headwall, coastal driftwood) & contoured curved-arch urban vehicles with cabin interiors + storefront/rooftop/café props** (`hero_geology`), and **6-DOF rigid-body DEM rockfall with stacking, impact scarring & fragmentation** (`rockfall`) |
| `simulature.ecology` | Coupled Ecological Biome Engine | **Closed-loop multi-decade 3D biophysical ecology engine** (`_biophysics.py`, `biome_engine`): canopy LAI/height + Wu-Waldron root cohesion + burn severity actively feed back into 3D windbreak, rainfall interception, slope erosion protection, co-evolving understory fuel/competition, 4-horizon Darcy-Richards moisture & post-fire hydrophobic runoff surge, emergent Rothermel wildfire + ash N-pulse, Ball-Berry stomatal/cavitation physiology, and clustered recruitment |
| `simulature.world` | Real-Scale (`1:1 m`) World Engine | Engine-agnostic `1:1 m` glTF 2.0 (`.glb`) world assembler (`scene_assembler`, `gltf_io`) with continuous benched/jointed fractured cliff terrain, deeply rooted scree-skirted outcrop masses, organic leaning multi-height distant forest crowns, true backlit chlorophyll leaf shading (`flags=0.25f`), Thomas-clustered organic groundcover drifts, 3D curled fallen-leaf carpets & moss pillows, two-layer glossy+lacy waterfalls, opaque wind-roughened far sea rings, 3D architectural urban facades (cornices, pilasters, recessed window reveals, curb joints & storm drains) with pressed-panel circular-arch vehicles & sleek contoured headlamp optics, sunlit collision-free 6-view cameras (`cameras`) with per-camera optical `f/2.8` macro DoF, and temporal multi-frame wind-sway / wave / evaporation export (`dynamics`, `--dynamics-frames`) |
| `simulature.climate` | Coupled Climate & Volumetric Sky | **3D staggered incompressible Navier-Stokes canopy wind solver (`solve_3d_canopy_wind_gpu`)**, **Dozier-Frew 16-azimuth horizon-marching SVF & 1-bounce terrain radiosity (`solve_sky_view_radiosity`)**, **half-day surface energy-balance snowpack (`simulate_snowpack_accumulation`)**, **2048×1024 GPU Rayleigh+Mie+3D-raymarched volumetric cumulus/cirrus `.hdr` sky synthesizer (`sky_hdr`)**, Beer-Lambert optical water PBR, anisotropic salt-drip & ODLA moss (`weather_fields`) |
| `simulature.mechanics` | Continuum Fracture & Progressive Wear | Orthotropic Hankinson toughness (`solve_fracture_mechanics`), Griffith surface-energy balance & **3D double-sided spall/delamination flake extraction (`extract_3d_spall_delamination_mesh`)**, Bekker-Wong tire ruts with 45% mass-conserving mud berms (`simulate_tire_rut_wear`), 4 continuum fracture modes, and 4 progressive wear modes |
| `simulature.inverse` | Differentiable Photo-to-Physics | PyTorch CUDA inverse continuum + **differentiable unrolled forward-PDE parameter recovery (`invert_forward_physics_pde`)** alongside steerable Gabor/patch SWD delighting, 2D FFT masonry locking, GGX specular/metallic recovery & causal wetness/aging/char counterfactuals (`photo_to_physics`) |
| `simulature.sensing` | Multi-Modal Robotics/AV Sim-to-Real | 23-class physical sensor synthesizer + **3D multi-return foliage-penetrating LiDAR (`simulate_lidar_multireturn_3d`)**, **multipath/Doppler 77 GHz radar (`simulate_radar_multipath_doppler_3d`)**, **3D radiative LWIR (`simulate_radiative_lwir_3d`)**, and **modal contact acoustics `.wav` (`synthesize_modal_contact_audio_wav`)** (`multimodal`) |
| `simulature.validate` | Quantitative Photorealism, Empirical Calibration & GLB Gates | Zero-seam toroidal shift-equivariance, 2D autocorrelation anti-tiling, 1/f^beta PSD scaling, linear PBR albedo conservation, **USGS v7 / PROSPECT-D / Pope-Fry / Cox-Munk empirical calibration bounds (`calibration`)**, **`audit_terrain_pbr_physics`**, **`audit_world_glb_integrity`** (zero-UV primitives, flat solid materials, unused images, size/image MB budgets), and **per-panel `audit_3d_lookdev_render(grid_rc=(2,3))`** (exposure, crush, lower-60% black gash & upper-35% sky seam detectors) |

> **Clean Separation Rule:** Simulature outputs engine-agnostic assets only (`.png`/`.npz`/`.json`/`.wav`/`.glb`). Zero edits were made to `cybrvybe-engine` (upstream sky-cloud hash bug logged in [docs/engine_bug_reports.md](docs/engine_bug_reports.md)).

## Verified Performance & Audits (Wave 9, NVIDIA GeForce RTX 4060 Laptop GPU)

| Benchmark | Resolution / Size | Time | Quantitative Gate |
|---|---|---:|---|
| **Physical Parity & Calibration Bench** (`tests/test_physics_parity.py`) | 17 conservation, convergence, 3D, coupling & USGS/PROSPECT calibration tests | **23.3 s** | **17/17 PASS** |
| **Audit Regression Suite** (`tests/test_audit_regressions.py`) | 51 geometry/bark/chlorophyll/cliff/waterfall/vehicle/DoF/sunlit-camera/sky/foam/ocean tests | **PASS** | **51/51 PASS** |
| **25-Suite Multi-Physics GPU Test Bench** (`tests/test_multiphysics.py`) | 128²–512² across all 10 modules | **PASS** | **25/25 PASS** |
| **Core Standalone Examples** (`examples/run_all.py`) | Examples 01–09 incl. 4/4 physics validation gates (0 px bark shift-equivariance) | **62.4 s** | **9/9 PASS** |
| **Stage-1 Materials & Stage-2 Flora RT Studios** (`17`, `18`) | 18 physics materials (`1024²`) + 14 trees & 12 plants | **31.6 s / 18.9 s** | **18/18 Gate 4 `[OK]`**, 4/4 RT sheets pass |
| **`yosemite_valley` (summer)** ([sheet](examples/out/living_biomes_6views_3d/yosemite_valley_6views_3d.png)) | 88 m glacial U-valley, `74.58 MB` GLB (`30.77 MB` imgs) | 239.3 s | `94.1M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `4.00 mm`, all four audits pass, `0.07%` blown, `1.17%` crush |
| **`yosemite_valley` (winter)** ([sheet](examples/out/living_biomes_6views_3d/yosemite_valley_winter_6views_3d.png)) | 88 m glacial U-valley, `71.71 MB` GLB (`30.78 MB` imgs) | 86.6 s | `91.1M` instanced tris, `zero_uv=0 flat=0 unused=0`, all four audits pass, `0.00%` blown, `0.23%` crush |
| **`red_rock_desert` (summer)** ([sheet](examples/out/living_biomes_6views_3d/red_rock_desert_6views_3d.png)) | 88 m Navajo canyon, `54.53 MB` GLB (`22.46 MB` imgs) | 41.0 s | `6.6M` instanced tris, `zero_uv=0 flat=0 unused=0`, all four audits pass, `0.00%` blown, `0.00%` crush |
| **`coastal_bluff` (summer)** ([sheet](examples/out/living_biomes_6views_3d/coastal_bluff_6views_3d.png)) | 88 m sea bluff + ocean, `72.57 MB` GLB (`39.58 MB` imgs) | 76.3 s | `73.3M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `4.00 mm`, all four audits pass, `0.00%` blown, `0.48%` crush |
| **`tropical_rainforest` (summer)** ([sheet](examples/out/living_biomes_6views_3d/tropical_rainforest_6views_3d.png)) | 84 m 6 m waterfall gorge, `67.97 MB` GLB (`30.89 MB` imgs) | 71.4 s | `17.2M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `4.00 mm`, all four audits pass, `0.01%` blown, `0.27%` crush |
| **`pnw_temperate_rainforest` (summer)** ([sheet](examples/out/living_biomes_6views_3d/pnw_temperate_rainforest_6views_3d.png)) | 92 m redwood terraces, `65.41 MB` GLB (`33.00 MB` imgs) | 103.0 s | `30.0M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `3.99 mm`, all four audits pass, `0.00%` blown, `0.40%` crush |
| **`arctic_tundra_fjord` (winter)** ([sheet](examples/out/living_biomes_6views_3d/arctic_tundra_fjord_winter_6views_3d.png)) | 92 m calving fjord + ocean, `65.04 MB` GLB (`37.09 MB` imgs) | 56.7 s | `24.6M` instanced tris, `zero_uv=0 flat=0 unused=0`, all four audits pass, `0.00%` blown, `0.00%` crush |
| **`savanna_steppe` (summer)** ([sheet](examples/out/living_biomes_6views_3d/savanna_steppe_6views_3d.png)) | 96 m etchplain + kopje, `46.61 MB` GLB (`24.39 MB` imgs) | 118.7 s | `21.2M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `3.98 mm`, all four audits pass, `0.00%` blown, `0.34%` crush |
| **`mangrove_karst_wetland` (summer)** ([sheet](examples/out/living_biomes_6views_3d/mangrove_karst_wetland_6views_3d.png)) | 84 m karst lagoon + ocean, `61.42 MB` GLB (`36.03 MB` imgs) | 117.3 s | `12.6M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `4.00 mm`, all four audits pass, `0.00%` blown, `0.02%` crush |
| **`volcanic_basalt_field` (summer)** ([sheet](examples/out/living_biomes_6views_3d/volcanic_basalt_field_6views_3d.png)) | 88 m caldera + fractured rim, `65.93 MB` GLB (`35.92 MB` imgs) | 70.3 s | `30.4M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `3.99 mm`, all four audits pass, `0.00%` blown, `0.15%` crush |
| **`alpine_cirque` (summer)** ([sheet](examples/out/living_biomes_6views_3d/alpine_cirque_6views_3d.png)) | 92 m glacial cirque + tarn, `70.33 MB` GLB (`33.19 MB` imgs) | 58.9 s | `37.2M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `3.99 mm`, all four audits pass, `0.00%` blown, `0.07%` crush |
| **`alluvial_meander` (summer)** ([sheet](examples/out/living_biomes_6views_3d/alluvial_meander_6views_3d.png)) | 88 m meander + oxbow, `63.41 MB` GLB (`37.78 MB` imgs) | 99.1 s | `19.0M` instanced tris, `zero_uv=0 flat=0 unused=0`, roots ≤ `3.99 mm`, all four audits pass, `0.00%` blown, `0.14%` crush |
| **`urban_street_courtyard` (summer)** ([sheet](examples/out/living_biomes_6views_3d/urban_street_courtyard_6views_3d.png)) | 48 m civil street + city blocks, `62.56 MB` GLB (`30.20 MB` imgs) | 76.9 s | `4.6M` instanced tris, `zero_uv=0 flat=0 unused=0`, all four audits pass, `0.02%` blown, `0.43%` crush |

> The 13 biome rows come directly from `examples/out/living_biomes_6views_3d/proofs/*_metrics.json` (`--seed 2027`, 1152×720 Vulkan 1.3 RT views on 2560×1178 sheets with `sky_v4` 2048×1024 volumetric cloud `.hdr` domes and optical `f/2.8` DoF on Ground Macro View 6).

### Remaining Upstream Engine Notes

Upstream (read-only `cybrvybe-engine`):
- `shaders/marine_atmosphere.glsl` `skyHash21` lacks `precise` ([docs/engine_bug_reports.md](docs/engine_bug_reports.md)); Simulature bypasses this completely by passing `--cloud-cover 0.0` alongside its own seamless 3D-raymarched volumetric cloud `.hdr` skies (`simulature/climate/sky_hdr.py`).
- `shaders/pathtrace_spec_body.glsl` switches transmissive materials at perceptual roughness `0.03` / `0.06`, so near-shore water and clear glass stay strictly below `0.03`, aerated whitewater froth lives on a separate opaque alpha-tested layer, and far open-sea horizon rings switch cleanly to an opaque wind-roughened pelagic water material (capped at `0.20` roughness to avoid path-tracer specular noise).
- Older `cybrvybe-isla` engine builds overexpose `--dof` shots; `find_engine_exe()` prefers `cybrvybe-engine` builds with Aperture-Priority exposure compensation.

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

# Run the 17-test physical parity & empirical calibration suite
python tests/test_physics_parity.py

# Run the 51-test focused regression suite (geometry, chlorophyll, cliffs, waterfall, vehicles, DoF, sunlit cameras, sky, foam, outcrops, rockfall & CLI)
python tests/test_audit_regressions.py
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
| 19 | `examples/19_living_biomes_6views_3d.py` | `ecology` + `world` (78 Vulkan RT views) | 12 global real-scale (`1:1 m`) coupled living biomes (+ winter Yosemite) from 6 views each incl. inside eye-level (`1.45 m` / `1.65 m`) & ground macro (`0.9 m`) |

```powershell
# Run core standalone examples (01..09) and print a PASS/FAIL summary table
python examples/run_all.py

# Include all Vulkan 1.3 Hardware RT 3D LookDev suites (01..19)
python examples/run_all.py --with-3d

# Run any individual example and open its generated sheet
python examples/09_validate_physics_gates.py --show
```

See [REPORT.md](REPORT.md) and `qa/` for calibrated renders and spectral validation notes.
