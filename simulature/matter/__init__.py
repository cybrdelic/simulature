"""Continuum & mesoscale material physics (wood, multi-species bark, architectural surfaces, spalting)."""
from simulature.matter.pbr_io import save_maps
from simulature.matter.wood import WoodRecipe, SPECIES_PRESETS, generate_wood_pbr, anatomy, saw_coordinates
from simulature.matter.bark import BarkRecipe, BARK_PRESETS, generate_bark_pbr, generate_bark_suite
from simulature.matter.architectural import (
    gen_asphalt_weathered,
    gen_concrete_broom,
    gen_stucco_california,
    gen_wood_fence_and_shakes,
    gen_roof_gravel,
    gen_cast_iron,
    gen_coastal_sand,
    generate_surface_suite,
)

__all__ = [
    "save_maps",
    "WoodRecipe",
    "SPECIES_PRESETS",
    "generate_wood_pbr",
    "anatomy",
    "saw_coordinates",
    "BarkRecipe",
    "BARK_PRESETS",
    "generate_bark_pbr",
    "generate_bark_suite",
    "gen_asphalt_weathered",
    "gen_concrete_broom",
    "gen_stucco_california",
    "gen_wood_fence_and_shakes",
    "gen_roof_gravel",
    "gen_cast_iron",
    "gen_coastal_sand",
    "generate_surface_suite",
]
