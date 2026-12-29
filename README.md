# Simulature v2

Pure code-only multi-physics world simulation & high-craft procedural asset foundry targeting **real-time interactive photorealistic 3D worlds in `cybrvybe-engine`** (Vulkan 1.3 path tracing, ReSTIR DI/GI, Ada Hardware OMMs, DLSS 4.5 RR + FG, >= 60 FPS on RTX 4060 8 GB).

- **v1 Archive (lossless):** branch `archive/procedural-pde-v1` / tag `v1-procedural-pde-archive` (Pillars 1–3 + v0.3.0 codebase) and `archive/pre-forest-edge`.
- **North Star Proving Ground:** Playable 256 m × 256 m Sierra/PNW forest creek & granite vista nested seamlessly inside a 2 km × 2 km distant mountain horizon with live sun/rain/wind/fire at 60+ FPS.

## Two-Tier Architecture

- **Tier A — Offline Code-Only Asset Foundry (`simulature/foundry/`):** Headless Blender 4.5 LTS (`OPTIX` GPU) high-poly volumetric sculpting, 3D botanical shoot modeling, clean seam UV unwrap, and 4K/2K `BC5` normal + lossless 16-bit `R16` height + ray-traced `ORM` baking packed into watertight `.glb` modular kits wired natively to `cybrvybe-engine`'s `material.extras.cybr_surface`.
- **LookDev Verification Harness (`simulature/lookdev/`):** Standardized 6-view + Pure Clay + Live 1-SPP ReSTIR DI/GI LookDev turntables rendered directly in `cybrvybe-engine`.
- **Tier B — Deep Coupled GPU World Core (`simulature/sim/`, `simulature/world/`):** Coupled shallow-water hydrology, hydraulic/thermal erosion, rockfall, ecological clustering, and instanced Tier A modular kits (`256 m × 256 m` Sierra valley + `2 km × 2 km` granite horizon).
- **Spatial & Tile-Diff QA Suite (`simulature/qa/`):** SamG-style 50 cm frustum coverage, terrain kink/seam audits, UV stretch checks, Clark-Evans ecological clustering, and 4×3 photographic tile-diff scoring.

## Gate 1 & Gate 2 Proof Runners

```bash
# Gate 1 Hero Assets (4K Granite, Old-Growth VDB Pine, Mossy Creekbank)
python examples/gate1_granite_proof.py --mode both --seed 101 --bake-res 4096 --spp 64
python examples/gate1_pine_proof.py --seed 101 --bark-res 2048 --atlas-res 2048 --spp 64
python examples/gate1_creekbank_proof.py --seed 101 --tile-res 1024 --atlas-res 2048 --spp 64

# Gate 2 Full 256 m Coupled Sierra Valley + 2 km Horizon (AgX Filmic 1080p + Live RT + 6-Lighting Audit)
python examples/gate2_sierra_valley_proof.py --build-only
python examples/gate2_sierra_valley_proof.py --render-only

# Spatial Coverage, Terrain Seam & 4x3 Tile-Diff QA Audit
python examples/gate2_samg_audit.py --skip-glb-uv

# Full Structural, Solver & Spatial QA Test Suite (14 tests)
pytest -q tests/test_gate1_foundry.py tests/test_gate2_solver.py tests/test_spatial_audit.py
```
