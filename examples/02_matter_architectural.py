"""Example 02 — simulature.matter.architectural: Multi-Physics GPU Architectural & Terrain PBR Packs.

Runs all 6 genuine CUDA physical simulators (3D polyhedral clast Z-buffer packing, continuum
fatigue fracture PDE, discrete bristle-drag ploughing, overlapping steel-trowel + rolled-sand
worm-hole stucco, 85-step electrochemical corrosion PDE, and 190-step Nishimori-Ouchi Aeolian
saltation + 34° avalanche sand PDE), verifies zero-seam toroidal periodicity, and renders a
physically shaded GGX PBR full-tile + 1:1 macro close-up contact sheet.
"""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from simulature.matter import (
    gen_asphalt_weathered,
    gen_cast_iron,
    gen_coastal_sand,
    gen_concrete_broom,
    gen_roof_gravel,
    gen_stucco_california,
)
from _common import maybe_open_image, parse_example_args, save_contact_sheet


def _render_pbr_ggx(pack_dir: Path, stem: str, *, sun_az_deg: float = 38.0, sun_el_deg: float = 28.0) -> Image.Image:
    """Physically shaded Cook-Torrance GGX preview computed strictly from exported albedo/normal/MR PNGs."""
    alb_srgb = np.asarray(Image.open(pack_dir / f"{stem}_albedo.png").convert("RGB"), dtype=np.float32) / 255.0
    alb = np.where(alb_srgb <= 0.04045, alb_srgb / 12.92, np.power(np.maximum((alb_srgb + 0.055) / 1.055, 1e-6), 2.4))
    nrm_u = np.asarray(Image.open(pack_dir / f"{stem}_normal.png").convert("RGB"), dtype=np.float32) / 255.0
    N = nrm_u * 2.0 - 1.0
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    mr = np.asarray(Image.open(pack_dir / f"{stem}_mr.png").convert("RGB"), dtype=np.float32) / 255.0
    ao = np.clip(mr[..., 0:1], 0.05, 1.0)
    rough = np.clip(mr[..., 1:2], 0.06, 0.98)
    metal = np.clip(mr[..., 2:3], 0.0, 1.0)

    # Directional raking sunlight + overhead camera V=(0,0,1)
    az = math.radians(sun_az_deg)
    el = math.radians(sun_el_deg)
    L = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float32)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    H = L + V
    H /= np.linalg.norm(H)

    NdotL = np.clip(np.sum(N * L[None, None, :], axis=-1, keepdims=True), 0.0, 1.0)
    NdotV = np.clip(N[..., 2:3], 1e-4, 1.0)
    NdotH = np.clip(np.sum(N * H[None, None, :], axis=-1, keepdims=True), 0.0, 1.0)
    VdotH = float(np.clip(np.dot(V, H), 0.0, 1.0))

    # GGX Microfacet BRDF
    a = rough * rough
    a2 = a * a
    denom_d = NdotH * NdotH * (a2 - 1.0) + 1.0
    D = a2 / (math.pi * np.maximum(denom_d * denom_d, 1e-6))
    k = ((rough + 1.0) ** 2) * 0.125
    G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k))
    F0 = 0.04 * (1.0 - metal) + alb * metal
    F = F0 + (1.0 - F0) * ((1.0 - VdotH) ** 5)

    spec = (D * G * F) / np.maximum(4.0 * NdotV * NdotL, 1e-4)
    kD = (1.0 - F) * (1.0 - metal)
    diff = kD * alb / math.pi

    sun_rad = np.array([3.65, 3.45, 3.12], dtype=np.float32)[None, None, :]
    sky_amb = np.array([0.34, 0.39, 0.48], dtype=np.float32)[None, None, :]
    # Subtle metallic IBL environment reflection from sky dome & warm horizon bounce
    env_r = np.clip(0.5 + 0.5 * N[..., 1:2], 0.0, 1.0)
    env_col = (1.0 - env_r) * np.array([0.22, 0.20, 0.18], dtype=np.float32) + env_r * np.array([0.52, 0.62, 0.78], dtype=np.float32)
    ibl_spec = F0 * env_col * (1.0 - rough * 0.78) * ao * (0.45 + 0.95 * metal)

    radiance = (diff + spec) * sun_rad * NdotL * (0.35 + 0.65 * ao) + (kD * alb * sky_amb * ao) + ibl_spec
    # ACES Narkowicz filmic tonemap -> sRGB
    x = np.maximum(radiance, 0.0)
    mapped = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(np.maximum(mapped, 1e-6), 1.0 / 2.4) - 0.055)
    return Image.fromarray((np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _assert_seamless(pack_dir: Path, stem: str) -> float:
    """Verify toroidal edge wrap continuity (compare wrap seam delta vs interior 1-px neighbor delta)."""
    alb = np.asarray(Image.open(pack_dir / f"{stem}_albedo.png").convert("RGB"), dtype=np.float32) / 255.0
    h_seam = float(np.mean(np.abs(alb[:, 0] - alb[:, -1])))
    v_seam = float(np.mean(np.abs(alb[0, :] - alb[-1, :])))
    h_int = float(np.mean(np.abs(alb[:, 1:] - alb[:, :-1])))
    v_int = float(np.mean(np.abs(alb[1:, :] - alb[:-1, :])))
    ratio = max(h_seam / max(h_int, 1e-4), v_seam / max(v_int, 1e-4))
    assert ratio < 2.35, f"{stem} seam ratio too high: {ratio:.2f} (h={h_seam:.4f}/{h_int:.4f}, v={v_seam:.4f}/{v_int:.4f})"
    return ratio


def main() -> None:
    args = parse_example_args(__doc__)
    t0 = time.perf_counter()
    res = 1024

    with tempfile.TemporaryDirectory(prefix="sim_ex02_") as td:
        tmp = Path(td)
        gen_asphalt_weathered(tmp, res=res)
        gen_concrete_broom(tmp, res=res)
        gen_stucco_california(tmp, res=res)
        gen_roof_gravel(tmp, res=res)
        gen_cast_iron(tmp, res=res)
        gen_coastal_sand(tmp, res=res)

        stems = [
            ("Asphalt Weathered (3D Clasts + Fatigue PDE)", "asphalt_weathered_2k", 32.0, 28.0),
            ("Concrete Broom (Bristles + Grit Drag + Pits)", "concrete_broom_2k", 42.0, 24.0),
            ("California Stucco (Trowel Lobes + Worm-Holes)", "stucco_2k", 36.0, 22.0),
            ("Roof Gravel Ballast (5-Layer 3D Pebbles)", "roof_gravel_2k", 38.0, 32.0),
            ("Foundry Cast Iron (85-Step Corrosion PDE)", "cast_iron_2k", 35.0, 30.0),
            ("Pacific Coastal Sand (190-Step Aeolian PDE)", "coastal_sand_2k", 75.0, 20.0),
        ]

        full_panels = []
        macro_panels = []
        max_seam_ratio = 0.0
        for label, stem, az, el in stems:
            for suf in ("_albedo.png", "_normal.png", "_mr.png"):
                assert (tmp / f"{stem}{suf}").is_file(), f"Missing {stem}{suf}"
            max_seam_ratio = max(max_seam_ratio, _assert_seamless(tmp, stem))
            lit = _render_pbr_ggx(tmp, stem, sun_az_deg=az, sun_el_deg=el)
            full_panels.append((label, lit))
            # Exact 1:1 pixel macro crop (360x360 center crop from 1024x1024 -> zero downsampling blur!)
            c0 = (res - 360) // 2
            macro = lit.crop((c0, c0, c0 + 360, c0 + 360))
            short = label.split(" (")[0]
            macro_panels.append((f"{short} - 1:1 Macro Zoom", macro))

        # Interleave Full Row + 1:1 Macro Row for each triple so every material is inspected at macro & micro scale
        panels = full_panels[:3] + macro_panels[:3] + full_panels[3:] + macro_panels[3:]

    out_png = args.out_dir / "02_matter_architectural.png"
    save_contact_sheet(
        panels,
        out_png,
        cols=3,
        tile_size=(360, 360),
        banner=f"Simulature.matter.architectural - 6 Multi-Physics GPU PBR Sims @ 1K ({time.perf_counter()-t0:.2f}s, seam={max_seam_ratio:.2f}x)",
    )
    print(f"[PASS 02] simulature.matter.architectural: 6 multi-physics PBR triplets verified (seam={max_seam_ratio:.2f}x) in {time.perf_counter()-t0:.2f}s -> {out_png}")
    maybe_open_image(out_png, args.show)


if __name__ == "__main__":
    main()
