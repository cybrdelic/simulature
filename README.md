# Simulature

**GPU-Accelerated Differentiable Multi-Physics World, Material & Ecology Simulation Engine** (PyTorch CUDA + Vulkan 1.3 Hardware Ray-Tracing LookDev & Quantitative Validation).

Simulature synthesizes engine-agnostic 2K/4K PBR materials, botanical flora, geomorphology, coupled ecosystems, climate weathering, continuum fracture & progressive wear mechanics, inverse Photo-to-Physics recipes, and multi-modal physical/sensor ground truth strictly from first-principles continuum, DEM, and mesoscale physics on CUDA (zero external scans, zero pretrained neural weights).

## Modular Package Architecture (`simulature/`)

| Module | Domain | Key Capabilities |
|---|---|---|
| `simulature.matter` | Bulk & Surface Material Physics | 3D volumetric wood (`scots_pine`, `white_oak`, `black_walnut`, `sugar_maple` + 3D fungal `spalt_field_3d`), 5 multi-species fracture barks (`ponderosa_pine`, `incense_cedar`, `black_oak`, `white_alder`, `california_fan_palm`), 9 architectural/terrain surfaces, 6 geology & soil simulators (`geology_soils`), 6 masonry/coating/metal/fabric simulators (`masonry_metals`), and zero-dependency OpenUSD (`.usda`) & MaterialX 1.38 (`.mtlx`) export (`export_interop`) |
| `simulature.flora` | Botanical Morphogenesis | Palubicki-Runions space-colonization + Borchert-Honda pipe-model trees with 3D buttress root flares (`tree_builder`), procedural 4-species botanical foliage atlases & 3D needle/bough prototypes + 3D understory ferns, bunchgrass & shelf-fungi (`foliage`) |
| `simulature.terrain` | Geomorphology & Hydrology | 8-direction isotropic shallow-water hydraulic & thermal talus GPU erosion, pit-and-mound root uplift, biome-agnostic terrain generators (`yosemite_valley`, `coastal_bluff`, `alpine_cirque`, `alluvial_meander`) & seasonal/snow/wildfire multi-lithology splat PBR (`uplift_hydrology`) |
| `simulature.ecology` | Coupled Multi-Species Ecology | Decoupled 200-yr 4-species succession + surface wildfire & snag dynamics, 3D GPU multi-hub source-sink Physarum mycelium transport, height-graded bark wildfire pyrolysis & canopy-coupled ground litter (`forest_ecology`, `mycelium`) |
| `simulature.climate` | Coupled Climate & Weathering | GPU terrain-deflected wind, hydraulic runoff & concave puddle pooling, freeze-thaw/frost rime, wind-drifted snowpack & solar-aspect ablation (`simulate_snowpack_accumulation`), Beer-Lambert optical water PBR (`synthesize_water_pbr`), ODLA 3D moss cushions & coastal salt-spray subflorescence (`weather_fields`) |
| `simulature.mechanics` | Continuum Fracture & Progressive Wear | Orthotropic Hankinson toughness (`solve_fracture_mechanics`), Bekker-Wong tire ruts with 45% mass-conserving mud berms (`simulate_tire_rut_wear`), 4 continuum fracture modes (`wood_split`, `concrete_spall`, `mud_desiccation`, `rock_exfoliation`), and 4 progressive wear modes (`paint_peel`, `traffic_polish`, `metal_scratch`, `fungal_rot`) |
| `simulature.inverse` | Differentiable Photo-to-Physics | PyTorch CUDA inverse continuum + fast Monte-Carlo bicubic steerable Gabor/patch SWD optimizer with Retinex delighting, 2D FFT masonry lattice locking, GGX specular-tail roughness & metallic recovery, phase-coherent upsampling & causal wetness/aging/char counterfactuals (`photo_to_physics`) |
| `simulature.sensing` | Multi-Modal Robotics/AV Sim-to-Real | 18-class physical sensor synthesizer: static/kinetic friction & hydroplaning, 905 nm & 1550 nm LiDAR (Fresnel puddle dropouts), 77 GHz automotive radar RCS, diurnal day/night LWIR thermal-inertia inversion & 16-bit PCM contact audio `.wav` (`multimodal`) |
| `simulature.validate` | Quantitative Photorealism Gate | Zero-seam toroidal shift-equivariance, 0.0 3D cut-plane continuity, 2D autocorrelation anti-tiling, 1/f^beta PSD scaling, linear PBR albedo conservation, gradient kurtosis, 3D LookDev audit & diagnostic scorecard PNGs (`realism_gate`, `verify`) |

> **Clean Separation Rule:** Simulature outputs engine-agnostic assets only (`.png`/`.npz`/`.json`/`.wav`/`.glb`).

## Verified Performance (NVIDIA GeForce RTX 4060 Laptop GPU)

| Benchmark | Resolution / Size | Time | Quantitative Gate |
|---|---|---:|---|
| 15-Suite Multi-Physics GPU Test Suite | 256²–512² across all 9 modules | **~65 s** | **15/15 PASS** (incl. snowpack, water, FFT masonry, USD/MTLX & GGX) |
| 12 Expanded Geology, Soil, Masonry & Metal Packs | 256² (test) / 1024² (3D LookDev) | **2.1 s / 18 s** | Toroidal `seam=0.67..1.21`, PSD `beta=1.03..2.09` |
| `matter` 5-Species Native Bark + Mechanics Suite | 512²–1536² | **0.6–2.7 s / species** | `0` circular shift errors, `par > 2x perp` |
| `climate` Wind + Runoff + Snowpack + Weathering | 256×256 | **0.2–0.4 s** | Concave puddles, wind-drifted snow & coastal salt |
| `inverse` Photo-to-Physics (Fast Monte-Carlo SWD + FFT) | 160²–224² fit → 512²–1024² bake | **9–28 s** | **99.9%+ loss reduction** + GGX roughness, metallic & causal relighting |
| Coupled 8-Modality Robotics/AV Digital Twin + RT RGB | 512² sensors + 1280×720 RT + 3 `.wav` | **21–28 s** | Day/night LWIR inversion + LiDAR puddle dropouts |

## Quick Start

```powershell
# Install editable package
python -m pip install -e . --no-build-isolation --no-deps

# Generate 2K continuum wood (including --spalting) & multi-species bark packs
python -m simulature matter --material suite --out out
python -m simulature matter --material wood --species sugar_maple --spalting 0.85 --out out/spalted_maple

# Generate architectural, geology/soils, masonry/metals, or all 21 surface suites
python -m simulature surfaces --suite all --res 1024 --out out/surface_suites

# Differentiable Photo-to-Physics inverse fit with archetype prior & counterfactuals
python -m simulature inverse --photo path/to/surface.png --archetype masonry --out out/fitted --wetness 0.25

# Export any PBR pack to OpenUSD (.usda) & MaterialX 1.38 (.mtlx) for Unreal/Blender/Houdini/Isaac Sim
python -m simulature export --pack out/surface_suites --stem copper_verdigris_2k --format all

# Run the 15-suite GPU multi-physics test suite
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

```powershell
# Run core standalone examples (01..09) and print a PASS/FAIL summary table
python examples/run_all.py

# Include all Vulkan 1.3 Hardware RT 3D LookDev suites (01..16)
python examples/run_all.py --with-3d

# Run any individual example and open its generated sheet
python examples/09_validate_physics_gates.py --show
```

See [REPORT.md](REPORT.md) and `qa/` for calibrated renders and spectral validation notes.
