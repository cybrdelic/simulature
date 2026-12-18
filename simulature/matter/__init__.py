"""Continuum & mesoscale material physics (wood, multi-species bark, architectural, geology, soils, masonry & metals)."""
from simulature.matter.pbr_io import save_maps
from simulature.matter.wood import (
    WoodRecipe,
    SPECIES_PRESETS,
    generate_wood_pbr,
    anatomy,
    saw_coordinates,
    spalt_field_3d,
)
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
from simulature.matter.geology_soils import (
    gen_sierra_granite,
    gen_coastal_sandstone,
    gen_river_cobbles,
    gen_forest_duff,
    gen_mudflat_clay,
    gen_alpine_snow_crust,
    generate_geology_soil_suite,
)
from simulature.matter.masonry_metals import (
    gen_weathered_brick,
    gen_terracotta_tiles,
    gen_peeling_painted_wood,
    gen_copper_verdigris,
    gen_galvanized_steel,
    gen_woven_canvas,
    generate_masonry_metal_suite,
)
from simulature.matter.export_interop import export_materialx, export_openusd, export_pbr_interop

__all__ = [
    "save_maps",
    "WoodRecipe",
    "SPECIES_PRESETS",
    "generate_wood_pbr",
    "anatomy",
    "saw_coordinates",
    "spalt_field_3d",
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
    "gen_sierra_granite",
    "gen_coastal_sandstone",
    "gen_river_cobbles",
    "gen_forest_duff",
    "gen_mudflat_clay",
    "gen_alpine_snow_crust",
    "generate_geology_soil_suite",
    "gen_weathered_brick",
    "gen_terracotta_tiles",
    "gen_peeling_painted_wood",
    "gen_copper_verdigris",
    "gen_galvanized_steel",
    "gen_woven_canvas",
    "generate_masonry_metal_suite",
    "export_materialx",
    "export_openusd",
    "export_pbr_interop",
]
