# Simulature

**GPU-Accelerated Continuum & Mesoscale Physics PBR Texture Synthesizer** (PyTorch CUDA + Blender 4.5 Cycles OptiX validation).

Simulature generates engine-ready 2K/4K PBR material packs (`basecolor`, `normalGL`, `roughness`, `height16`, `ao`, `anisotropy`) from reduced continuum & mesoscale physical models at matched millimeter physical scale — replacing generic procedural noise and intractable cellular embryology.

## Verified Performance (RTX 4060 Laptop GPU, 2K PBR Packs)

| Material Pack | Resolution | Median Time | Physical Consistency |
|---|---|---:|---|
| `pine_flat` (Scots Pine flat-sawn) | 2048×1024 | **0.263 s** | 0.0 mismatch across 3D flat/quarter/end cuts |
| `pine_quarter` (Scots Pine quarter-sawn) | 2048×1024 | **0.282 s** | 0.706° max fiber tangent error |
| `pine_end` (Scots Pine end-grain) | 2048×2048 | **0.935 s** | Shared implicit 105-year trunk volume |
| `walnut_flat` (Black Walnut ring-porous) | 2048×1024 | **0.365 s** | Open-vessel pore roughness & relief |
| `ponderosa_bark` (Mature rhytidome) | 2048×2048 | **1.343 s** | 0 wrap mismatches across all 5 seamless maps |

## Quick Start

```powershell
python cli.py --material suite --out out
python verify.py
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -t 8 --factory-startup --python-exit-code 1 -P render_cycles.py -- --mode suite --samples 64
python proofs.py
```

See [REPORT.md](REPORT.md) and `qa/` for calibrated Blender 4.5 Cycles renders and side-by-side scan statistics.
