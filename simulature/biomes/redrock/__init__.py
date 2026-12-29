"""Biome #2 — Southwest Red-Rock Navajo Sandstone Canyon, Desert Oasis Wash & 2 km Mesa Horizon."""
from simulature.biomes.redrock.redrock_materials import (
    synthesize_redrock_material_suite,
    synth_navajo_sandstone_strata,
    synth_desert_wind_sand,
    synth_arroyo_desert_cobbles,
    synth_utah_juniper_bark,
    synth_desert_foliage_atlas,
)
from simulature.biomes.redrock.canyon_solver import (
    RedRockWorldState,
    solve_redrock_canyon_world,
    arroyo_creek_center_x,
    arroyo_creek_water_y,
)
from simulature.biomes.redrock.canyon_builder import (
    RedRockBuildResult,
    build_redrock_canyon_world,
)

__all__ = [
    "synthesize_redrock_material_suite",
    "synth_navajo_sandstone_strata",
    "synth_desert_wind_sand",
    "synth_arroyo_desert_cobbles",
    "synth_utah_juniper_bark",
    "synth_desert_foliage_atlas",
    "RedRockWorldState",
    "RedRockBuildResult",
    "solve_redrock_canyon_world",
    "build_redrock_canyon_world",
    "arroyo_creek_center_x",
    "arroyo_creek_water_y",
]
