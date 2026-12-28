"""Coupled GPU climate, 3D canopy wind, sky-view radiosity, hydraulic runoff, energy-balance snowpack & weathering."""
from simulature.climate.sky_hdr import synthesize_sky_hdr
from simulature.climate.weather_fields import (
    ClimateConfig,
    apply_climate_weathering,
    apply_climate_weathering_to_pack,
    save_climate_npz,
    simulate_snowpack_accumulation,
    solve_3d_canopy_wind_gpu,
    solve_climate_fields,
    solve_sky_view_radiosity,
    synthesize_water_pbr,
)

__all__ = [
    "ClimateConfig",
    "synthesize_sky_hdr",
    "solve_3d_canopy_wind_gpu",
    "solve_sky_view_radiosity",
    "solve_climate_fields",
    "save_climate_npz",
    "apply_climate_weathering",
    "apply_climate_weathering_to_pack",
    "simulate_snowpack_accumulation",
    "synthesize_water_pbr",
]
