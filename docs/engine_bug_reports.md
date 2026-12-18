# Upstream Engine Bug Reports (Read-Only — Zero Edits Made to `cybrvybe-engine`)

- `cybrvybe-engine/shaders/marine_atmosphere.glsl:20-36`: `skyHash21` lacks `precise` qualifier on float32 `fract(p * vec2(123.34, 456.21))`, causing a 1-ULP FMA/CSE divergence between `floor(p)+1` and `floor(p+1)` amplified ~2000× into a diagonal sky seam (e.g., `q.x = 11.0`); replace `skyHash21` with integer `vaporHash` (line 41) or qualify `precise`.
