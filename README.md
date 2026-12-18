# Simulature

**GPU-Accelerated Differentiable Multi-Physics World, Material & Ecology Simulation Engine** (PyTorch CUDA + Blender Cycles validation).

Simulature synthesizes engine-agnostic 2K/4K PBR materials, botanical flora, geomorphology, coupled ecosystems, climate weathering, anisotropic fracture mechanics, inverse Photo-to-Physics recipes, and multi-modal physical/sensor ground truth from reduced continuum & mesoscale physical models on CUDA.

## Modular Package Architecture (`simulature/`)

| Module | Domain | Key Capabilities |
|---|---|---|
| `simulature.matter` | Bulk & Surface Material Physics | 3D volumetric wood (`scots_pine`, `black_walnut`), multi-species fracture bark (`ponderosa_pine`, `scots_pine`, `coast_oak`, `incense_cedar`, `white_alder`), Gate-3 rhytidome shells, 3D spalting, and 9 seamless 2K architectural/terrain surfaces |
| `simulature.flora` | Botanical Morphogenesis | Biomechanical tree growth (`tree_biomech`) + pure-procedural 3D needle & Ada-OMM foliage prototypes (`foliage`) |
| `simulature.terrain` | Geomorphology & Hydrology | Unified root-uplift heightfields & watershed creek geometry (`uplift_hydrology`) |
| `simulature.ecology` | Coupled Multi-Species Ecology | 200-yr succession, surface wildfire, gnarled roots & 3D adaptive Physarum mycelium networks (`mycelium`) |
| `simulature.climate` | Coupled Climate & Weathering | GPU terrain-deflected wind, hydraulic runoff & pooling, moss colonization, coastal salt-spray corrosion & erosion (`weather_fields`) |
| `simulature.mechanics` | Fracture, Decay & Wear | Orthotropic wood/bark/concrete/granite tensile toughness, notch stress concentration, fungal rot softening & mass-conserving tire rut wear (`fracture_wear`) |
| `simulature.inverse` | Differentiable Photo-to-Physics | PyTorch CUDA inverse continuum optimizer recovering editable physical recipes + seamless PBR packs from a single photo (`photo_to_physics`) |
| `simulature.sensing` | Multi-Modal Sim-to-Real | Coupled static/kinetic friction, Young's modulus, acoustic absorption/centroid, 905 nm LiDAR intensity, LWIR emissivity & semantics (`multimodal`) |
| `simulature.validate` | Quantitative Photorealism Gate | Zero-seam equivariance, 0.0 3D cut-plane mismatch, fiber tangent accuracy & scan PSD validation (`verify`, `proofs`, `cycles`) |

> **Clean Separation Rule:** Simulature outputs engine-agnostic assets only (`.png`/`.npz`/`.json`/`.gltf`). Playable scene assembly (e.g., Yosemite Forest) lives in `cybr-scenes/scenes/yosemite-forest/`.

## Verified Performance (RTX 4060 Laptop GPU)

| Benchmark | Resolution / Size | Time | Quantitative Gate |
|---|---|---:|---|
| `matter` 2K Wood & Bark Suite (5 packs) | 2048×1024 / 2048² | **0.45–1.79 s** | `0` shift/seam errors, `0.0` 3D cut mismatch, `0.706°` max fiber error |
| `matter` Native Multi-Species Bark (`incense_cedar`, `white_alder`) | 512²–2048² | **0.33–0.74 s** | Seamless periodic rhytidome fracture & lenticels |
| `climate` Wind + Runoff + 40-yr Weathering | 256×256 | **0.10 s** | Coupled wind deflection, pooling, moss, salt spray & incision |
| `inverse` Differentiable Photo-to-Physics Fit | 192² fit → 1024² bake | **4.95 s** | **94.4% loss reduction** + causal wetness/aging/char counterfactuals |

## Quick Start

```powershell
# Install editable package
python -m pip install -e . --no-build-isolation --no-deps

# Generate the 2K continuum wood & bark PBR suite + verify all gates
python -m simulature matter --material suite --out out
python -m simulature validate

# Generate all 9 2K architectural & terrain surface packs
python -m simulature surfaces --out out/surface_suite_2k

# Differentiable Photo-to-Physics inverse fit from any reference photo
python -m simulature inverse --photo path/to/bark.png --out out/fitted_bark --wetness 0.2

# Run the multi-physics GPU test suite
python tests/test_multiphysics.py
```

## Standalone Module Examples (`examples/`)

Every Simulature sub-package has a small, self-contained, self-verifying example script (zero pre-baked disk prerequisites; outputs write to gitignored `examples/out/`):

| # | Script | Module Exercised | Output / Verification |
|---:|---|---|---|
| 01 | `examples/01_matter_wood_and_bark.py` | `simulature.matter` (wood + bark) | 3 wood cuts + 5 native bark species PBR contact sheet |
| 02 | `examples/02_matter_architectural.py` | `simulature.matter.architectural` | 6 seamless GPU architectural PBR packs |
| 03 | `examples/03_flora_foliage_and_crown.py` | `simulature.flora` | Procedural foliage atlases + monotonic `crown_density` LAI check |
| 04 | `examples/04_terrain_uplift_hydrology.py` | `simulature.terrain` | `UnifiedRootUpliftTerrain` elevation, root heave, creek/trail mask & `SV18` binary |
| 05 | `examples/05_climate_weathering.py` | `simulature.climate` | Sierra moss vs. coastal salt-spray GPU weathering comparison |
| 06 | `examples/06_mechanics_fracture_and_ruts.py` | `simulature.mechanics` | Orthotropic timber fracture toughness & mass-conserving Bekker-Wong tire ruts |
| 07 | `examples/07_inverse_photo_to_physics.py` | `simulature.inverse` | Differentiable CUDA Photo-to-Physics fit + wet/char counterfactuals |
| 08 | `examples/08_sensing_multimodal.py` | `simulature.sensing` | Static friction, 905 nm LiDAR, LWIR emissivity & acoustic fields |
| 09 | `examples/09_validate_physics_gates.py` | `simulature.validate` | 3D cut-plane continuity, zero-seam circular shift-equivariance & PSD gates |

```powershell
# Run all 9 examples and print a PASS/FAIL summary table
python examples/run_all.py

# Run any individual example and open its generated sheet
python examples/05_climate_weathering.py --show

# Optional (Windows): install branded Desktop shortcuts under Desktop\CYBR Examples\01 Simulature\
pwsh -File examples/install_desktop_shortcuts.ps1
```

See [REPORT.md](REPORT.md) and `qa/` for calibrated Blender Cycles renders and Track 3B scan statistics.
