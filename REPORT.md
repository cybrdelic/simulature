# Track 3B · Wood and mature pine bark

Five CUDA packs, 29 maps, seed 747. [Wood and scan](qa/wood_vs_scan_cycles.png) · [Full board](qa/raw/full_board.png) · [Bark and clay](qa/bark_trunk_cycles.png) · [PBR channels](qa/pbr_maps_sheet.png)

**Assessment.** The dotted knot junction, dashed checks and broad thresholded bark patches are gone in the inspected views. The generated knot has a narrower, darker collar and cleaner split than the scan. End rings remain quite regular. Bark has connected fissures and stacked flake edges, though deep sidewalls stretch at grazing angles and larger markings repeat every 900 mm. I could not download a scale-calibrated bark scan. Photographic equivalence remains unverified.

## Scale and material model

- Pine uses one implicit 105-year trunk in mm. For axial coordinate x, the flat cut is z = 54, the quarter cut y = 4 and end grain x = 120. The long faces cover 240 × 120 mm and end grain 240 × 240 mm at 0.11719 mm/px. Annual increments follow water availability and age taper. Inverting cumulative radii gives growth phase after pith, lobing and branch deflection. The collar mixes trunk and branch wall densities across 1.5 mm, with a separate irregular inclusion. Periodic 3D lattices sampled in anisotropic trunk and branch coordinates represent bundles, rays, ducts and extractives.
- A 20 mm slab uses 41 nodes, fixed 9% surface moisture and initial interior 30%. The explicit update is Δqᵢ = 0.42(qᵢ₊₁ − 2qᵢ + qᵢ₋₁). At step 90 the mean-to-face difference is 0.1336. After 1490 steps mean moisture is 9.35%. Candidate end checks open where gradient-driven load times exp(−distance/length) exceeds density-dependent resistance. Knot splits follow radial weaknesses under differential shrinkage. Sanding removes height proportional to pressure/hardness. Absorption follows exp(−σ × uptake), with porosity, exposed fiber ends and film coverage controlling uptake.
- Ponderosa covers 900 × 900 mm at 0.43945 mm/px. On a periodic 512² grid, 42 increasing hoop loads accumulate irreversible damage above local toughness. Directional convolutions reduce stress around existing damage and raise it near axial tips. Damage age controls aperture and depth. The gap between the first two arrival distances in warped anisotropic Voronoi partitions sets V-grooves. Smaller arrested splits, discontinuous layer loss, local lift, fiber striations, pits and lichen vary cork exposure. Heights range from −20.298 to +6.323 mm.
- These are reduced models. Branch positions are prescribed, fiber deflection is analytical, microstructure uses stochastic correlations, and fracture paths, flaking, pigment, weathering and wear coefficients are empirical. The model does not solve cellular growth, 3D elasticity, fluid transport or biological colonization. The old hard phase switch, periodic check mask, threshold-based plate outline and 2D bundle sampling were replaced. Drying, wear and finish are surface processes and can differ between cuts.

## Evidence

Blender 4.5.3 LTS, Cycles OptiX, 64 samples, three bounces, Standard view, no denoising. The paired wood panels share an orthographic camera, raking sun and fill. Real displacement uses each pack's height bounds. Reduced normal strength limits double counting. Cycles computes shadows directly, with exported AO reserved for other renderers. The tapered, fluted trunk has a welded seam and a 1024² quad surface. The second angle shows displacement alone. Reviewed all raw frames and proof sheets. Final wood atlas and knot renders took 4.74 and 2.02 s. Trunk, detail, tile and clay took 3.49, 2.51, 4.38 and 1.69 s respectively, per Blender logs. These are individual render times.

[Poly Haven Coated Pine](https://polyhaven.com/a/coated_pine) specifies 27.7 px/cm at 2K. The supplied 664 × 249 crop equals the reference region starting at (1100,230). Comparison uses nominal 240 × 90 mm, 0.36145 mm/px. The separate knot pair spans 78 mm and enlarges a 216 px crop of the full reference. Only diffuse imagery was supplied. The scan uses assumed roughness 0.32 and no measured relief. Measured roughness comparison is unavailable.

| Matched base color | RGB mean | Luma mean ± SD | Low / mid / high power % | RMS step x / y |
|---|---|---|---|---|
| Flat pine | 89.36, 47.89, 7.06 | 53.76 ± 12.73 | 34.00 / 30.58 / 35.42 | 5.16 / 9.03 |
| Scan | 89.29, 47.97, 6.87 | 53.78 ± 13.84 | 33.20 / 28.21 / 38.60 | 4.49 / 9.28 |

The generated center strip was area-filtered to scan resolution. Statistics use 8-bit sRGB luma with Rec.709 weights. Power is squared FFT magnitude after weighted mean removal and Hann windowing, normalized across radial bands 0.025–0.10, 0.10–0.50 and 0.50–1.35 cycles/mm. Limits exclude broad illumination drift and stay below Nyquist. Contrast is 8.0% lower and high-band share 3.18 percentage points lower. This single calibration crop has different anatomy and is not an independent holdout.

[Checks](qa/metrics.json) passed for the default suite. All 17 pre-finish fields match exactly at 961 points per pair of intersecting cuts. Sampled fiber orientations agree to 0.706° modulo 180°, within half an 8-bit turn increment. Moving both bark seams into the interior by (719,513) texels before full-resolution evaluation and filtering yielded zero mismatches across all five encoded maps after alignment. Wrap gradients fall below the 99.9th percentile of interior line means. The 2×2 render shows no straight join. Other seeds, material presets, resolutions and third-party mip filters were not evaluated.

## Generation timings

RTX 4060 Laptop GPU, PyTorch 2.6.0+cu124, GPU idle before the batch. One warm-up per pack, seven synchronized wall-clock runs, including PNG and JSON writes, excluding Python startup and Blender. [Individual runs](out/timings.json) show some slowdown on later passes. A seven-run p95 is descriptive.

| Pack | Pixels | Warm-up s | Median s | p95 s | Roughness mean ± SD |
|---|---|---:|---:|---:|---:|
| pine_flat | 2048 × 1024 | 0.471 | 0.263 | 0.270 | .327 ± .070 |
| pine_quarter | 2048 × 1024 | 0.297 | 0.282 | 0.290 | .322 ± .064 |
| pine_end | 2048² | 0.724 | 0.935 | 0.998 | .351 ± .073 |
| walnut_flat | 2048 × 1024 | 0.350 | 0.365 | 0.371 | .352 ± .114 |
| ponderosa_bark | 2048² | 1.408 | 1.343 | 1.507 | .793 ± .055 |

## Reproduce from this directory

```powershell
python cli.py --material suite --out out --benchmark 7
python verify.py
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" -b -t 8 --factory-startup --python-exit-code 1 -P render_cycles.py -- --mode suite --samples 64
python proofs.py
```

The proof script labels the default 64-sample suite. The raw files stay in qa/raw. Windows denied cleanup of the first temporary verification directory qa/tmpbd70_1fz. The rerun used a project-local scratch directory and removed it successfully.
