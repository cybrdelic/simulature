"""Coupled First-Principles Geomorphology -> Microclimate -> Multi-Decade Ecological Competition Engine.

THE CORE OF SIMULATURE. Replaces manual random-scatter prop placement with genuine GPU-accelerated
ecological simulation on real-scale (1:1 m, 80-100 m) terrain basins:

  1. Geomorphology & Regolith Soil-Depth PDE:
       8-dir GPU hydraulic erosion + bedrock slope weathering/stripping (`soil_depth_m`).
       Steep cliffs expose bare bedrock where trees cannot root; valleys/benches accumulate deep soil.
  2. Coupled Microclimate (`simulature.climate`):
       Terrain-deflected wind vectors (`wind_x`, `wind_y`), rainfall runoff & water-table moisture,
       topographic horizon-raycast solar insolation, temperature lapse, and wind-drifted snowpack.
  3. Multi-Decade GPU Competition Loop (40-160 yr):
       - 3D Beer-Lambert PAR Light Competition: taller crowns attenuate PAR beneath them
         (`PAR = insolation * exp(-k * LAI)`), driving shade-intolerant self-thinning,
         shade-tolerant understory release (ferns, monstera, redwood saplings), and per-tree
         phototropic leaning (`phototropic_gap_vec`) toward open canopy light gaps!
       - Root-Zone Rain/Moisture Competition: living plants deplete soil moisture across their
         root zone (`r_root ~ height`), naturally emerging arid competitive spacing in deserts/savannas
         and dense lush riparian corridors along creeks, lagoons & wet hollows!
       - Wind-Advected Seed Dispersal, Windthrow & Wildfire Disturbance: mature adults disperse
         seeds downwind along local `wind_xy`; exposed ridges shear/flag crowns & generate nurse logs;
         surface wildfire leaves thick-barked survivors, scorch heights, and dead standing snags!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from simulature.climate.weather_fields import ClimateConfig, simulate_snowpack_accumulation, solve_climate_fields
from simulature.ecology._biophysics import (
    generate_hydrotropic_roots_and_solve_mycelium,
    solve_3d_voxel_irradiance_gpu,
    solve_regolith_creep_pde_gpu,
    solve_rothermel_wildfire_gpu,
)
from simulature.terrain.uplift_hydrology import channels_and_pools, simulate_hydraulic_erosion_gpu
from simulature.terrain.volumetric_strata import solve_darcy_richards_horizons_gpu

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Physiological Species Ecological Traits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpeciesTrait:
    name: str
    is_canopy: bool                 # True = tree/tall shrub casting canopy PAR shade; False = understory/ground flora
    light_min: float                # minimum PAR fraction [0..1] for survival
    light_opt: float                # optimal PAR fraction
    light_max: float                # upper PAR tolerance (shade-loving ferns/monstera scorch in full desert sun!)
    moist_min: float                # minimum soil moisture [0..1]
    moist_opt: float                # optimal soil moisture
    moist_max: float                # upper waterlogging tolerance (1.0 = aquatic/riparian/intertidal)
    soil_min_m: float               # minimum regolith soil depth (m) needed to anchor roots
    max_slope_deg: float            # maximum terrain slope (deg)
    h_init_m: float                 # sapling initial height (m)
    h_max_m: float                  # mature asymptotic height (m)
    dbh_max_m: float                # mature trunk DBH (m)
    growth_m_yr: float              # optimal vertical growth rate (m/yr)
    crown_r_ratio: float            # crown radius / height
    root_r_ratio: float             # root water-uptake radius / height
    water_uptake: float             # peak root soil-moisture depletion strength
    lai_peak: float                 # crown Leaf Area Index (controls Beer-Lambert shading!)
    wind_flex: float                # susceptibility to krummholz wind-bending [0..1]
    fire_bark_tol: float            # wildfire survival tolerance [0..1]
    seed_range_m: float             # mean seed dispersal distance (m)
    aquatic_only: bool = False      # e.g. water_lily_pads (floats strictly on standing water)
    nurse_log_affinity: float = 0.0 # facilitation bonus near decaying nurse logs (ferns, fungi, redwood saplings)


SPECIES_TRAITS: dict[str, SpeciesTrait] = {
    # --- Canopy Trees (14 Unified Hallé-Oldeman Species) ---
    "ponderosa_pine":      SpeciesTrait("ponderosa_pine",      True,  0.24, 0.80, 1.00, 0.12, 0.44, 0.84, 0.28, 30.0, 3.6, 22.0, 0.66, 0.52, 0.32, 0.48, 0.14, 4.6, 0.82, 0.95, 18.0),
    "incense_cedar":       SpeciesTrait("incense_cedar",       True,  0.14, 0.62, 0.95, 0.50, 0.78, 0.94, 0.30, 28.0, 2.2, 18.5, 0.68, 0.28, 0.30, 0.42, 0.26, 5.6, 0.55, 0.54, 15.0, nurse_log_affinity=0.25),
    "black_oak":           SpeciesTrait("black_oak",           True,  0.34, 0.84, 1.00, 0.24, 0.50, 0.76, 0.32, 27.0, 2.0, 13.5, 0.66, 0.22, 0.46, 0.54, 0.26, 4.2, 0.45, 0.60, 12.0),
    "white_alder":         SpeciesTrait("white_alder",         True,  0.28, 0.76, 1.00, 0.60, 0.88, 1.00, 0.22, 24.0, 2.4, 14.5, 0.44, 0.38, 0.38, 0.40, 0.22, 4.0, 0.60, 0.26, 16.0),
    "coast_redwood":       SpeciesTrait("coast_redwood",       True,  0.10, 0.75, 1.00, 0.46, 0.78, 0.95, 0.36, 29.0, 3.0, 28.0, 1.45, 0.42, 0.28, 0.44, 0.28, 6.8, 0.32, 0.90, 20.0, nurse_log_affinity=0.55),
    "quaking_aspen":       SpeciesTrait("quaking_aspen",       True,  0.45, 0.92, 1.00, 0.34, 0.64, 0.88, 0.24, 27.0, 2.2, 14.5, 0.36, 0.34, 0.24, 0.38, 0.20, 3.4, 0.65, 0.38, 22.0),
    "weeping_willow":      SpeciesTrait("weeping_willow",      True,  0.35, 0.85, 1.00, 0.58, 0.90, 1.00, 0.25, 22.0, 2.0, 12.5, 0.72, 0.32, 0.48, 0.45, 0.25, 4.4, 0.70, 0.28, 16.0),
    "japanese_red_maple":  SpeciesTrait("japanese_red_maple",  True,  0.16, 0.58, 0.88, 0.36, 0.65, 0.88, 0.26, 26.0, 1.4,  8.0, 0.36, 0.16, 0.48, 0.44, 0.22, 3.8, 0.40, 0.30, 14.0),
    "savanna_acacia":      SpeciesTrait("savanna_acacia",      True,  0.52, 0.96, 1.00, 0.06, 0.22, 0.55, 0.22, 24.0, 2.0, 11.5, 0.56, 0.26, 0.64, 0.90, 0.18, 2.8, 0.62, 0.72, 16.0),
    "bamboo_grove":        SpeciesTrait("bamboo_grove",        True,  0.22, 0.74, 1.00, 0.52, 0.82, 0.96, 0.24, 28.0, 3.0, 10.5, 0.12, 0.55, 0.32, 0.36, 0.24, 4.2, 0.88, 0.35, 10.0),
    "red_mangrove":        SpeciesTrait("red_mangrove",        True,  0.35, 0.88, 1.00, 0.66, 0.95, 1.00, 0.16, 18.0, 1.8,  9.0, 0.42, 0.22, 0.42, 0.46, 0.18, 4.6, 0.55, 0.20, 14.0),
    "california_fan_palm": SpeciesTrait("california_fan_palm", True,  0.48, 0.95, 1.00, 0.24, 0.62, 0.95, 0.26, 24.0, 2.5, 14.0, 0.50, 0.24, 0.26, 0.42, 0.24, 3.0, 0.75, 0.78, 16.0),
    "desert_joshua_tree":  SpeciesTrait("desert_joshua_tree",  True,  0.55, 0.96, 1.00, 0.015, 0.10, 0.32, 0.12, 26.0, 1.4,  6.2, 0.42, 0.09, 0.36, 0.85, 0.08, 1.6, 0.35, 0.45, 14.0),
    # --- Biophysical Non-Woody Plants & Understory ---
    "saguaro_cactus":      SpeciesTrait("saguaro_cactus",      True,  0.55, 0.96, 1.00, 0.015, 0.09, 0.28, 0.10, 28.0, 1.6,  8.3, 0.46, 0.13, 0.22, 0.90, 0.08, 1.2, 0.12, 0.25, 12.0),
    "prickly_pear":        SpeciesTrait("prickly_pear",        False, 0.50, 0.95, 1.00, 0.015, 0.11, 0.36, 0.07, 30.0, 0.5,  1.1, 0.10, 0.06, 0.55, 0.85, 0.22, 0.8, 0.10, 0.30,  6.0),
    "blue_agave":          SpeciesTrait("blue_agave",          False, 0.50, 0.95, 1.00, 0.015, 0.12, 0.38, 0.08, 32.0, 0.5,  1.1, 0.12, 0.07, 0.60, 0.85, 0.22, 0.9, 0.10, 0.35,  6.0),
    "sagebrush":           SpeciesTrait("sagebrush",           False, 0.48, 0.92, 1.00, 0.020, 0.16, 0.48, 0.07, 34.0, 0.5,  1.2, 0.08, 0.08, 0.65, 0.80, 0.20, 1.0, 0.45, 0.25,  8.0),
    "banana_plant":        SpeciesTrait("banana_plant",        True,  0.26, 0.72, 1.00, 0.46, 0.82, 0.98, 0.22, 26.0, 1.8,  4.4, 0.22, 0.46, 0.54, 0.42, 0.20, 3.8, 0.75, 0.15, 10.0),
    "monstera_deliciosa":  SpeciesTrait("monstera_deliciosa",  False, 0.05, 0.36, 0.74, 0.48, 0.82, 0.98, 0.16, 29.0, 0.7,  1.4, 0.06, 0.20, 0.65, 0.38, 0.12, 1.6, 0.20, 0.10,  7.0),
    "elephant_ear":        SpeciesTrait("elephant_ear",        False, 0.06, 0.40, 0.78, 0.50, 0.86, 1.00, 0.18, 28.0, 0.8,  1.6, 0.08, 0.24, 0.65, 0.40, 0.14, 1.8, 0.25, 0.10,  7.0),
    "bracken_fern":        SpeciesTrait("bracken_fern",        False, 0.05, 0.36, 0.74, 0.34, 0.70, 0.96, 0.14, 30.0, 0.4,  0.9, 0.04, 0.16, 0.65, 0.35, 0.12, 1.4, 0.30, 0.45,  8.0, nurse_log_affinity=0.65),
    "bunchgrass":          SpeciesTrait("bunchgrass",          False, 0.32, 0.88, 1.00, 0.08, 0.42, 0.82, 0.06, 36.0, 0.3,  0.6, 0.04, 0.18, 0.55, 0.55, 0.14, 0.8, 0.60, 0.70,  8.0),
    "cattail_reeds":       SpeciesTrait("cattail_reeds",       False, 0.38, 0.88, 1.00, 0.70, 0.96, 1.00, 0.12, 16.0, 0.8,  1.5, 0.04, 0.30, 0.32, 0.35, 0.10, 1.4, 0.65, 0.40,  8.0),
    "water_lily_pads":     SpeciesTrait("water_lily_pads",     False, 0.40, 0.90, 1.00, 0.90, 1.00, 1.00, 0.00,  8.0, 0.1,  0.2, 0.02, 0.10, 0.75, 0.20, 0.02, 0.5, 0.05, 0.00,  5.0, aquatic_only=True),
    "wildflower_clusters": SpeciesTrait("wildflower_clusters", False, 0.48, 0.92, 1.00, 0.26, 0.56, 0.84, 0.10, 28.0, 0.3,  0.5, 0.02, 0.20, 0.55, 0.35, 0.08, 0.5, 0.45, 0.50,  8.0),
    "toadstool_mushrooms": SpeciesTrait("toadstool_mushrooms", False, 0.02, 0.22, 0.52, 0.52, 0.82, 0.98, 0.12, 32.0, 0.1,  0.2, 0.02, 0.10, 0.40, 0.20, 0.02, 0.1, 0.05, 0.10,  4.0, nurse_log_affinity=0.90),
    "shelf_fungi":         SpeciesTrait("shelf_fungi",         False, 0.02, 0.22, 0.55, 0.48, 0.80, 0.98, 0.08, 45.0, 0.1,  0.2, 0.02, 0.08, 0.35, 0.15, 0.01, 0.1, 0.05, 0.10,  4.0, nurse_log_affinity=0.95),
}


# ---------------------------------------------------------------------------
# 2. Declarative Biome Specifications (12 Contrasting Global Biomes!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BiomeSpec:
    name: str
    title: str
    extent_m: float
    grid_n: int
    erode_steps: int
    climate: ClimateConfig
    sun_dir_env: tuple[float, float, float]  # normalized Y-up solar vector for topographic shadows & PAR
    canopy_species: tuple[str, ...]
    understory_species: tuple[str, ...]
    sim_years: int = 110
    fire_year: int | None = None
    water_basin_frac: float | None = None    # normalized elevation fraction for flat lake/ocean/lagoon
    creek_mode: bool = True                  # build terrain-following sloped creek surface
    creek_depth_m: float = 0.38
    light_preset: str = "golden_afternoon"
    water_attenuation_rgb: tuple[float, float, float] = (0.42, 0.78, 0.84)
    water_attenuation_dist: float = 1.8
    # Material tile stems mapped cleanly to Simulature CUDA packs: (dir_tag, stem)
    ground_mat: str = "forest_duff_2k"
    rock_mat: str = "sierra_granite_2k"
    talus_mat: str = "sierra_granite_2k"
    riparian_mat: str = "velvet_moss_carpet_2k"
    bed_mat: str = "river_cobbles_2k"
    boulder_mat: str = "sierra_granite_2k"
    target_canopy_cap: int = 88
    target_understory_cap: int = 240
    has_lianas: bool = False
    # Thomas-process canopy recruitment: `clump_count` establishment sites with Gaussian spread `clump_sigma_m` (0 = off)
    clump_count: int = 0
    clump_sigma_m: float = 0.0
    # Relative establishment odds per canopy species (missing = 1.0), e.g. a rare understory accent tree
    canopy_odds: dict[str, float] = field(default_factory=dict)


BIOME_SPECS: dict[str, BiomeSpec] = {
    # --- WAVE 1 HERO BIOMES ---
    "yosemite_valley": BiomeSpec(
        name="yosemite_valley", title="Yosemite Montane Watershed",
        extent_m=88.0, grid_n=160, erode_steps=65,
        climate=ClimateConfig(wind_dir_deg=245.0, wind_speed_ms=5.8, annual_precip_mm=840.0, mean_temp_c=12.6, cell_size_m=0.55),
        sun_dir_env=(-0.62, 0.56, 0.55),
        canopy_species=("ponderosa_pine", "incense_cedar", "black_oak", "white_alder"),
        understory_species=("bracken_fern", "bunchgrass", "wildflower_clusters", "toadstool_mushrooms"),
        sim_years=130, fire_year=92, water_basin_frac=0.045, creek_mode=True, creek_depth_m=0.45,
        light_preset="golden_afternoon",
        ground_mat="forest_duff_2k", rock_mat="sierra_granite_2k", talus_mat="sierra_granite_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="river_cobbles_2k", boulder_mat="sierra_granite_2k",
        target_canopy_cap=175, target_understory_cap=680,
    ),
    "red_rock_desert": BiomeSpec(
        name="red_rock_desert", title="Red Rock Sonoran-Navajo Canyon",
        extent_m=88.0, grid_n=160, erode_steps=45,
        climate=ClimateConfig(wind_dir_deg=220.0, wind_speed_ms=7.2, annual_precip_mm=165.0, mean_temp_c=24.5, cell_size_m=0.55),
        sun_dir_env=(-0.72, 0.54, 0.44),
        canopy_species=("saguaro_cactus", "desert_joshua_tree", "california_fan_palm"),
        understory_species=("prickly_pear", "blue_agave", "sagebrush", "bunchgrass"),
        sim_years=140, fire_year=None, water_basin_frac=None, creek_mode=False, creek_depth_m=0.0,
        light_preset="desert_sun",
        ground_mat="coastal_sand_2k", rock_mat="red_slickrock_2k", talus_mat="red_slickrock_2k",
        riparian_mat="coastal_sand_2k", bed_mat="red_slickrock_2k", boulder_mat="red_slickrock_2k",
        target_canopy_cap=48, target_understory_cap=320,
        clump_count=9, clump_sigma_m=3.6,
    ),
    "tropical_rainforest": BiomeSpec(
        name="tropical_rainforest", title="Tropical Basalt Waterfall Rainforest",
        extent_m=84.0, grid_n=160, erode_steps=75,
        climate=ClimateConfig(wind_dir_deg=110.0, wind_speed_ms=4.4, annual_precip_mm=2950.0, mean_temp_c=26.5, cell_size_m=0.525),
        sun_dir_env=(0.28, 0.86, 0.42),
        canopy_species=("california_fan_palm", "bamboo_grove", "banana_plant", "black_oak", "white_alder"),
        understory_species=("monstera_deliciosa", "elephant_ear", "bracken_fern", "water_lily_pads", "toadstool_mushrooms"),
        sim_years=110, fire_year=None, water_basin_frac=0.16, creek_mode=True, creek_depth_m=0.52,
        light_preset="tropical_canopy",
        water_attenuation_rgb=(0.30, 0.72, 0.66), water_attenuation_dist=1.35,
        ground_mat="broadleaf_litter_2k", rock_mat="columnar_basalt_2k", talus_mat="columnar_basalt_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="river_cobbles_2k", boulder_mat="columnar_basalt_2k",
        target_canopy_cap=120, target_understory_cap=720, has_lianas=True,
    ),
    "pnw_temperate_rainforest": BiomeSpec(
        name="pnw_temperate_rainforest", title="Pacific Northwest Old-Growth Redwood Gorge",
        extent_m=92.0, grid_n=160, erode_steps=70,
        climate=ClimateConfig(wind_dir_deg=260.0, wind_speed_ms=6.4, annual_precip_mm=2450.0, mean_temp_c=10.2, cell_size_m=0.575),
        sun_dir_env=(-0.48, 0.64, 0.60),
        canopy_species=("coast_redwood", "incense_cedar", "white_alder", "japanese_red_maple"),
        understory_species=("bracken_fern", "toadstool_mushrooms", "wildflower_clusters", "bunchgrass"),
        sim_years=160, fire_year=None, water_basin_frac=0.13, creek_mode=True, creek_depth_m=0.48,
        light_preset="pnw_dappled",
        water_attenuation_rgb=(0.36, 0.74, 0.78), water_attenuation_dist=1.65,
        ground_mat="broadleaf_litter_2k", rock_mat="sierra_granite_2k", talus_mat="sierra_granite_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="river_cobbles_2k", boulder_mat="sierra_granite_2k",
        target_canopy_cap=180, target_understory_cap=760,
        canopy_odds={"japanese_red_maple": 0.10},
    ),
    # --- WAVE 2 BIOMES ---
    "coastal_bluff": BiomeSpec(
        name="coastal_bluff", title="California Wind-Sheared Coastal Bluff & Cove",
        extent_m=88.0, grid_n=160, erode_steps=50,
        climate=ClimateConfig(wind_dir_deg=255.0, wind_speed_ms=14.5, annual_precip_mm=560.0, coastal_salinity=0.92, mean_temp_c=15.0, cell_size_m=0.55),
        sun_dir_env=(-0.66, 0.50, 0.56),
        canopy_species=("ponderosa_pine", "black_oak"),
        understory_species=("sagebrush", "bunchgrass", "blue_agave", "wildflower_clusters"),
        sim_years=110, fire_year=None, water_basin_frac=0.19, creek_mode=False, creek_depth_m=0.0,
        light_preset="golden_afternoon",
        water_attenuation_rgb=(0.24, 0.68, 0.80), water_attenuation_dist=1.9,
        ground_mat="coastal_sand_2k", rock_mat="coastal_sandstone_2k", talus_mat="coastal_sandstone_2k",
        riparian_mat="coastal_sand_2k", bed_mat="coastal_sand_2k", boulder_mat="coastal_sandstone_2k",
        target_canopy_cap=82, target_understory_cap=380,
    ),
    "arctic_tundra_fjord": BiomeSpec(
        name="arctic_tundra_fjord", title="Arctic Permafrost Headland & Calving Glacier Fjord",
        extent_m=92.0, grid_n=160, erode_steps=45,
        climate=ClimateConfig(wind_dir_deg=315.0, wind_speed_ms=12.0, annual_precip_mm=680.0, mean_temp_c=-3.5, cell_size_m=0.575),
        sun_dir_env=(-0.78, 0.30, 0.55),
        canopy_species=("quaking_aspen", "ponderosa_pine"),
        understory_species=("bunchgrass", "sagebrush"),
        sim_years=95, fire_year=None, water_basin_frac=0.22, creek_mode=False, creek_depth_m=0.0,
        light_preset="arctic_low",
        water_attenuation_rgb=(0.18, 0.46, 0.68), water_attenuation_dist=2.4,
        ground_mat="velvet_moss_carpet_2k", rock_mat="columnar_basalt_2k", talus_mat="glacial_blue_ice_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="river_cobbles_2k", boulder_mat="glacial_blue_ice_2k",
        target_canopy_cap=28, target_understory_cap=180,
    ),
    "savanna_steppe": BiomeSpec(
        name="savanna_steppe", title="East African Acacia Savanna & Granite Kopje",
        extent_m=96.0, grid_n=160, erode_steps=42,
        climate=ClimateConfig(wind_dir_deg=140.0, wind_speed_ms=7.8, annual_precip_mm=440.0, mean_temp_c=25.8, cell_size_m=0.60),
        sun_dir_env=(-0.74, 0.42, 0.52),
        canopy_species=("savanna_acacia",),
        understory_species=("bunchgrass", "blue_agave", "sagebrush"),
        sim_years=125, fire_year=85, water_basin_frac=0.10, creek_mode=False, creek_depth_m=0.0,
        light_preset="desert_sun",
        water_attenuation_rgb=(0.55, 0.52, 0.36), water_attenuation_dist=0.95,
        ground_mat="mudflat_clay_2k", rock_mat="sierra_granite_2k", talus_mat="sierra_granite_2k",
        riparian_mat="mudflat_clay_2k", bed_mat="mudflat_clay_2k", boulder_mat="sierra_granite_2k",
        target_canopy_cap=58, target_understory_cap=620,
        clump_count=9, clump_sigma_m=4.6,
    ),
    "mangrove_karst_wetland": BiomeSpec(
        name="mangrove_karst_wetland", title="Intertidal Mangrove & Karst Travertine Lagoon",
        extent_m=84.0, grid_n=160, erode_steps=40,
        climate=ClimateConfig(wind_dir_deg=165.0, wind_speed_ms=5.2, annual_precip_mm=2100.0, coastal_salinity=0.72, mean_temp_c=27.2, cell_size_m=0.525),
        sun_dir_env=(0.40, 0.80, 0.44),
        canopy_species=("red_mangrove", "california_fan_palm"),
        understory_species=("cattail_reeds", "water_lily_pads", "bracken_fern"),
        sim_years=105, fire_year=None, water_basin_frac=0.30, creek_mode=False, creek_depth_m=0.0,
        light_preset="tropical_canopy",
        water_attenuation_rgb=(0.34, 0.64, 0.52), water_attenuation_dist=1.25,
        ground_mat="mudflat_clay_2k", rock_mat="karst_travertine_2k", talus_mat="karst_travertine_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="coastal_sand_2k", boulder_mat="karst_travertine_2k",
        target_canopy_cap=72, target_understory_cap=440,
        clump_count=11, clump_sigma_m=2.7,
    ),
    # --- WAVE 3 BIOMES ---
    "volcanic_basalt_field": BiomeSpec(
        name="volcanic_basalt_field", title="Volcanic Pahoehoe Caldera & Columnar Rim",
        extent_m=88.0, grid_n=160, erode_steps=35,
        climate=ClimateConfig(wind_dir_deg=200.0, wind_speed_ms=9.0, annual_precip_mm=620.0, mean_temp_c=16.0, cell_size_m=0.55),
        sun_dir_env=(-0.70, 0.48, 0.52),
        canopy_species=("ponderosa_pine", "california_fan_palm"),
        understory_species=("bracken_fern", "bunchgrass", "sagebrush"),
        sim_years=80, fire_year=None, water_basin_frac=0.14, creek_mode=False, creek_depth_m=0.0,
        light_preset="golden_afternoon",
        water_attenuation_rgb=(0.30, 0.66, 0.72), water_attenuation_dist=1.5,
        ground_mat="pahoehoe_lava_2k", rock_mat="columnar_basalt_2k", talus_mat="columnar_basalt_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="columnar_basalt_2k", boulder_mat="columnar_basalt_2k",
        target_canopy_cap=32, target_understory_cap=260,
    ),
    "alpine_cirque": BiomeSpec(
        name="alpine_cirque", title="High-Sierra Glacial Cirque & Turquoise Tarn",
        extent_m=92.0, grid_n=160, erode_steps=60,
        climate=ClimateConfig(wind_dir_deg=270.0, wind_speed_ms=11.5, annual_precip_mm=1150.0, mean_temp_c=2.5, cell_size_m=0.575),
        sun_dir_env=(-0.60, 0.52, 0.61),
        canopy_species=("ponderosa_pine", "quaking_aspen"),
        understory_species=("bunchgrass", "wildflower_clusters"),
        sim_years=110, fire_year=None, water_basin_frac=0.18, creek_mode=True, creek_depth_m=0.40,
        light_preset="winter_crisp",
        water_attenuation_rgb=(0.24, 0.72, 0.88), water_attenuation_dist=2.2,
        ground_mat="sierra_granite_2k", rock_mat="sierra_granite_2k", talus_mat="sierra_granite_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="river_cobbles_2k", boulder_mat="sierra_granite_2k",
        target_canopy_cap=46, target_understory_cap=320,
    ),
    "alluvial_meander": BiomeSpec(
        name="alluvial_meander", title="Alluvial Meandering Floodplain & Willow Oxbow",
        extent_m=88.0, grid_n=160, erode_steps=55,
        climate=ClimateConfig(wind_dir_deg=230.0, wind_speed_ms=5.0, annual_precip_mm=1050.0, mean_temp_c=14.5, cell_size_m=0.55),
        sun_dir_env=(-0.65, 0.50, 0.57),
        canopy_species=("weeping_willow", "white_alder", "quaking_aspen", "black_oak"),
        understory_species=("cattail_reeds", "water_lily_pads", "wildflower_clusters", "bunchgrass"),
        sim_years=115, fire_year=None, water_basin_frac=0.22, creek_mode=True, creek_depth_m=0.46,
        light_preset="golden_afternoon",
        water_attenuation_rgb=(0.44, 0.66, 0.56), water_attenuation_dist=1.3,
        ground_mat="broadleaf_litter_2k", rock_mat="coastal_sandstone_2k", talus_mat="river_cobbles_2k",
        riparian_mat="velvet_moss_carpet_2k", bed_mat="river_cobbles_2k", boulder_mat="river_cobbles_2k",
        target_canopy_cap=76, target_understory_cap=580,
        clump_count=12, clump_sigma_m=4.2, canopy_odds={"weeping_willow": 2.2},
    ),
    "urban_street_courtyard": BiomeSpec(
        name="urban_street_courtyard", title="Urban Asphalt Street, Courtyard & Street Trees",
        extent_m=48.0, grid_n=144, erode_steps=0,
        climate=ClimateConfig(wind_dir_deg=245.0, wind_speed_ms=4.5, annual_precip_mm=780.0, mean_temp_c=17.0, cell_size_m=0.333),
        sun_dir_env=(-0.62, 0.58, 0.52),
        canopy_species=("white_alder", "black_oak", "quaking_aspen", "japanese_red_maple"),
        understory_species=("wildflower_clusters", "bunchgrass"),
        sim_years=45, fire_year=None, water_basin_frac=None, creek_mode=False, creek_depth_m=0.0,
        light_preset="clear_day",
        ground_mat="asphalt_weathered_2k", rock_mat="ashlar_limestone_2k", talus_mat="cobblestone_pavers_2k",
        riparian_mat="concrete_broom_2k", bed_mat="asphalt_weathered_2k", boulder_mat="ashlar_limestone_2k",
        target_canopy_cap=20, target_understory_cap=120,
        canopy_odds={"quaking_aspen": 0.6, "japanese_red_maple": 0.30},
    ),
}


# ---------------------------------------------------------------------------
# 3. Simulated Biome Individual & World State Data Structures
# ---------------------------------------------------------------------------

@dataclass
class PlantIndividual:
    species: str
    is_canopy: bool
    x: float
    z: float
    y_ground: float
    height_m: float
    dbh_m: float
    age_yr: float
    alive: bool
    local_wind_xz: tuple[float, float]
    phototropic_gap_xz: tuple[float, float]
    moisture_stress: float
    light_received: float
    char_h_m: float = 0.0
    is_nurse_log: bool = False
    seed: int = 1


@dataclass
class BiomeSimState:
    spec: BiomeSpec
    season: str
    extent_m: float
    height_m: np.ndarray            # (ny, nx) Y-up metric terrain elevation
    soil_depth_m: np.ndarray        # (ny, nx) regolith soil thickness (m)
    slope_deg: np.ndarray           # (ny, nx) terrain slope (deg)
    flow_accum: np.ndarray          # (ny, nx) hydraulic drainage accumulation
    water_depth_m: np.ndarray       # (ny, nx) hydraulic surface water depth
    water_mask: np.ndarray          # (ny, nx) active open water mask [0..1]
    wind_x: np.ndarray              # (ny, nx) terrain-deflected wind X (m/s)
    wind_z: np.ndarray              # (ny, nx) terrain-deflected wind Z (m/s)
    gust_exposure: np.ndarray       # (ny, nx) normalized gust exposure
    insolation: np.ndarray          # (ny, nx) topographic solar irradiance [0..1]
    soil_moisture_base: np.ndarray  # (ny, nx) pre-competition hydrological soil moisture [0..1]
    soil_moisture_eff: np.ndarray   # (ny, nx) post-competition available moisture after root uptake [0..1]
    par_ground: np.ndarray          # (ny, nx) Beer-Lambert canopy-shaded ground PAR [0..1]
    canopy_lai: np.ndarray          # (ny, nx) spatial canopy Leaf Area Index
    snow_mask: np.ndarray | None    # (ny, nx) winter/alpine snowpack [0..1]
    wildfire_scar: np.ndarray | None
    individuals: list[PlantIndividual]
    metrics: dict[str, float | int | dict] = field(default_factory=dict)
    soil_N: np.ndarray | None = None
    mycelium_ecto_2d: np.ndarray | None = None
    mycelium_sapro_2d: np.ndarray | None = None
    mycelium_cords: dict[str, np.ndarray] | None = None
    svf: np.ndarray | None = None
    freeze_thaw: np.ndarray | None = None
    root_cohesion_kpa: np.ndarray | None = None
    understory_biomass: np.ndarray | None = None
    soil_horizons_theta: np.ndarray | None = None
    darcy_runoff_m: np.ndarray | None = None


# ---------------------------------------------------------------------------
# 4. Geomorphology & Regolith Soil-Depth PDE
# ---------------------------------------------------------------------------

# Street trees stand in cut pits: a kerbside row clear of the crosswalk and a looser courtyard row behind it
URBAN_TREE_PITS_XZ: tuple[tuple[float, float], ...] = tuple(
    (side * x, z) for side in (-1.0, 1.0) for x, zs in ((10.4, (-17.8, -11.4, -5.2, 5.2, 11.4, 17.8)), (16.3, (-15.0, -9.0, 9.0, 15.0))) for z in zs
)


def _snowpack_forcing(biome_name: str, season: str) -> tuple[float, float, float]:
    """`(snowfall depth m, freezing fraction, solar melt)` of the pack. Outside winter only drifts survive: tundra and cirque melt out."""
    if season == "winter":
        return (1.45 if biome_name == "arctic_tundra_fjord" else 1.15), 0.04, 0.14
    return (0.45, 0.36, 0.70) if biome_name == "arctic_tundra_fjord" else (0.75, 0.36, 0.36)


def _round_exposed_rims(H: np.ndarray, rock: np.ndarray, dx: float, radius_m: float = 1.5) -> np.ndarray:
    """Spheroidal weathering of jointed granite: corners attacked from several sides lose rock, faces and floors do not.

    Two passes remove 80 % of what stands proud of the surface smoothed over `radius_m`. Never raises the ground.
    """
    w = ndimage.gaussian_filter(rock.astype(np.float32), 1.0)
    for _ in range(2):
        H = H - 0.8 * w * np.clip(H - ndimage.gaussian_filter(H, radius_m / dx), 0.0, None)
    return H.astype(np.float32)


def accrete_mangrove_peat_shoals(H: np.ndarray, extent_m: float, water_y: float, seed: int, n_shoals: int = 7) -> np.ndarray:
    """Raise overwash-mangrove peat islands in a lagoon to just below the mean water level.

    Rhizophora only establishes in the intertidal zone, so islands in open lagoon water stand on peat that their own
    roots accreted up to the tide level. Shoal tops lie 0.15-0.45 m under water, flanks fall at up to ~25 deg, and the bed
    is never lowered. Extremes of `H`, and with them the water level, are unchanged.
    """
    rng = np.random.default_rng(seed + 515)
    ny, nx = H.shape
    g = np.linspace(-0.5 * extent_m, 0.5 * extent_m, nx)
    X, Z = np.meshgrid(g, np.linspace(-0.5 * extent_m, 0.5 * extent_m, ny))
    deep = np.argwhere((water_y - H > 1.2) & (np.abs(X) < 0.40 * extent_m) & (np.abs(Z) < 0.38 * extent_m))
    out = H.astype(np.float64).copy()
    sites: list[tuple[float, float]] = []
    for _ in range(400):
        if len(sites) >= n_shoals or len(deep) == 0:
            break
        j, i = deep[int(rng.integers(len(deep)))]
        x, z = float(X[j, i]), float(Z[j, i])
        if any(math.hypot(x - a, z - b) < 11.0 for a, b in sites):
            continue
        sites.append((x, z))
        yaw, r0, asp = float(rng.uniform(0.0, math.pi)), float(rng.uniform(2.4, 5.4)), float(rng.uniform(1.2, 2.1))
        u = (X - x) * math.cos(yaw) + (Z - z) * math.sin(yaw)
        v = -(X - x) * math.sin(yaw) + (Z - z) * math.cos(yaw)
        r, a = np.hypot(u / math.sqrt(asp), v * math.sqrt(asp)), np.arctan2(v, u)
        ph = rng.uniform(0.0, 2.0 * math.pi, 3)
        rim = r0 * (1.0 + 0.22 * np.sin(2 * a + ph[0]) + 0.14 * np.sin(3 * a + ph[1]) + 0.08 * np.sin(5 * a + ph[2]))
        top = water_y - float(rng.uniform(0.15, 0.32)) - 0.13 * np.clip(r / np.maximum(rim, 0.5), 0.0, 1.0) ** 2
        flank = np.maximum(r - rim, 0.0)
        out = np.maximum(out, np.where(flank > 0.0, top - 0.46 * flank**2 / (flank + 1.2), top))
    return out.astype(np.float32)


def generate_biome_geomorphology(spec: BiomeSpec, seed: int = 1001) -> dict[str, np.ndarray]:
    """Generate real-scale (1:1 m) biome geomorphology via hydraulic erosion + regolith soil-depth PDE."""
    nx = ny = spec.grid_n
    L = spec.extent_m
    xs = np.linspace(-0.5 * L, 0.5 * L, nx, dtype=np.float32)
    zs = np.linspace(-0.5 * L, 0.5 * L, ny, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    u = X / (0.5 * L)

    b = spec.name
    dx = L / float(max(nx - 1, 1))
    bedrock = None  # unerodible rock surface, for kernels that resolve one
    if b == "yosemite_valley":
        # Tectonic granitic crust -> Glen's Flow Law (n=3) glacial U-valley carving!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_glacial_uvalley_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.15, relief_m=12.0, seed=seed)
        H0 = simulate_glacial_uvalley_pde_gpu(H_cr, dx, ice_flux=1.05, steps=35, channel_axis="z")
    elif b == "red_rock_desert":
        # Tectonic fault block -> differential caprock/mudstone scarp retreat (stepped Navajo mesas!)
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_stratified_cliff_retreat_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.05, relief_m=11.0, fault_throw_m=2.4, fault_az_deg=18.0, seed=seed)
        H0 = simulate_stratified_cliff_retreat_gpu(H_cr, dx, strata_period_m=3.2, caprock_ratio=3.6, steps=45)
    elif b == "tropical_rainforest":
        # Tectonic basalt block -> stream-power knickpoint waterfall gorge & plunge pool!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_fluvial_gorge_knickpoint_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.15, relief_m=10.5, fault_throw_m=2.2, fault_az_deg=90.0, seed=seed)
        H0 = simulate_fluvial_gorge_knickpoint_pde_gpu(H_cr, dx, waterfall_drops=2, gorge_depth_m=9.2, terrace_width=0.28, steps=45, seed=seed)
    elif b == "pnw_temperate_rainforest":
        # Tectonic coastal range -> wide lateral-planation alluvial redwood terraces & salmon creek!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_fluvial_gorge_knickpoint_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.18, relief_m=10.0, seed=seed)
        H0 = simulate_fluvial_gorge_knickpoint_pde_gpu(H_cr, dx, waterfall_drops=0, gorge_depth_m=7.8, terrace_width=0.40, steps=45, seed=seed)
    elif b == "coastal_bluff":
        # Tectonic coastal crust -> wave-energy refraction, headland cliff-toe notching & pocket-cove sand PDE!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_coastal_wave_cut_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.20, relief_m=9.5, fault_throw_m=2.8, fault_az_deg=90.0, seed=seed)
        H0 = simulate_coastal_wave_cut_pde_gpu(H_cr, dx, sea_level_m=2.8, wave_dir=(0.0, 1.0), steps=40)
    elif b == "arctic_tundra_fjord":
        # Tectonic permafrost block -> Glen n=3 tidewater outlet glacier fjord & calving headwall!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_glacial_cirque_fjord_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.15, relief_m=10.5, fault_throw_m=2.4, fault_az_deg=90.0, seed=seed)
        H0 = simulate_glacial_cirque_fjord_pde_gpu(H_cr, dx, mode="fjord", ice_flux=1.10, steps=40, seed=seed)
    elif b == "savanna_steppe":
        # Tectonic shield -> saprolite etchplain stripping around granite kopje tors & deflation pan!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, kopje_bedrock_surface, simulate_differential_weathering_basin_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.25, relief_m=6.5, seed=seed)
        H0 = simulate_differential_weathering_basin_pde_gpu(H_cr, dx, mode="kopje", steps=42, seed=seed)
        bedrock, _ = kopje_bedrock_surface(ny, nx, dx, seed=seed)
    elif b == "mangrove_karst_wetland":
        # Tectonic carbonate shelf -> CaCO3 karst dissolution lagoon & travertine ledges!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_differential_weathering_basin_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.20, relief_m=7.0, seed=seed)
        H0 = simulate_differential_weathering_basin_pde_gpu(H_cr, dx, mode="karst", steps=42, seed=seed)
    elif b == "volcanic_basalt_field":
        # Tectonic basalt dome -> ring-fault caldera collapse & Bingham viscoplastic lava terraces!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_volcanic_caldera_lava_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.10, relief_m=11.0, seed=seed)
        H0 = simulate_volcanic_caldera_lava_pde_gpu(H_cr, dx, steps=45, seed=seed)
    elif b == "alpine_cirque":
        # Tectonic alpine massif -> Glen n=3 rotational cirque amphitheater & overdeepened tarn!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_glacial_cirque_fjord_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.12, relief_m=12.0, seed=seed)
        H0 = simulate_glacial_cirque_fjord_pde_gpu(H_cr, dx, mode="cirque", ice_flux=1.05, steps=40, seed=seed)
    elif b == "alluvial_meander":
        # Tectonic floodplain -> Ikeda-Parker-Sawai curvature-migrated meander & cutoff oxbow!
        from simulature.terrain.uplift_hydrology import generate_tectonic_crust_gpu, simulate_alluvial_meander_pde_gpu
        H_cr, _ = generate_tectonic_crust_gpu(nx, ny, L, beta=2.30, relief_m=5.5, seed=seed)
        H0 = simulate_alluvial_meander_pde_gpu(H_cr, dx, steps=45, seed=seed)
    else:  # urban_street_courtyard (engineered civil road crown & 16 cm curb)
        in_road = np.abs(u) <= 0.34
        road_crown = 0.08 * np.maximum(0.0, 1.0 - (u / 0.34) ** 2) * in_road
        curb = 0.16 * 0.5 * (1.0 + np.tanh((np.abs(u) - 0.34) / 0.015))
        H0 = (road_crown + curb).astype(np.float32)

    if spec.erode_steps > 0:
        hyd = simulate_hydraulic_erosion_gpu(H0.astype(np.float32), dx, dx, steps=spec.erode_steps, bedrock_m=bedrock)
    else:
        Hf = H0.astype(np.float32)
        hyd = {"height_m": Hf, "water_depth_m": np.zeros_like(Hf), "flow_accum": np.zeros_like(Hf), "sediment_m": np.zeros_like(Hf)}

    H = hyd["height_m"]
    H = (H - float(H.min())).astype(np.float32)  # Ground minimum cleanly at Y=0.0 m
    if bedrock is not None:
        H = _round_exposed_rims(H, bedrock > 0.0, dx)
    if b == "mangrove_karst_wetland" and spec.water_basin_frac is not None:
        H = accrete_mangrove_peat_shoals(H, L, float(spec.water_basin_frac * H.max()), seed)
    hyd["height_m"] = H

    # Coupled Heimsath Weathering-Production & Roering Nonlinear Slope-Creep Regolith PDE!
    gy, gx = np.gradient(H, dx, dx)
    slope_tan = np.hypot(gx, gy)
    slope_deg = np.degrees(np.arctan(slope_tan)).astype(np.float32)
    sed = hyd["sediment_m"]
    hard_zero = (np.abs(u) <= 0.39) | (np.abs(u) >= 0.72) if b == "urban_street_courtyard" else None
    p0_scale = 0.55 if b in ("red_rock_desert", "volcanic_basalt_field") else 1.0
    soil_depth_m = solve_regolith_creep_pde_gpu(
        H, sed, dx, spec.climate.annual_precip_mm,
        steps=40, bedrock_p0_scale=p0_scale, soil_cap_m=2.2, hard_zero_mask=hard_zero,
    )
    if b == "urban_street_courtyard":
        # Paved asphalt/concrete strictly zero soil; tree-pit planters & courtyard beds hold fertile loam!
        soil_depth_m = np.where((np.abs(u) > 0.39) & (np.abs(u) < 0.72), 0.80, 0.0).astype(np.float32)

    hyd["slope_deg"] = slope_deg
    hyd["soil_depth_m"] = soil_depth_m
    hyd["cell_dx"] = np.array(dx, dtype=np.float32)
    return hyd


# ---------------------------------------------------------------------------
# 5. Topographic Solar Horizon Shadowing & Coupled Ecological Competition Loop
# ---------------------------------------------------------------------------

def _compute_topographic_insolation(H_t: torch.Tensor, dx: float, sun_dir_yup: tuple[float, float, float]) -> torch.Tensor:
    """Compute physical solar irradiance [0..1] combining slope cosine incidence AND horizon ray-marching shadows!"""
    sx, sy, sz = sun_dir_yup
    sln = max(math.sqrt(sx * sx + sy * sy + sz * sz), 1e-5)
    sx, sy, sz = sx / sln, max(0.18, sy / sln), sz / sln
    ny, nx = H_t.shape
    Hp = F.pad(H_t[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    dh_dx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2.0 * dx)
    dh_dz = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2.0 * dx)
    inv_n = torch.rsqrt(dh_dx * dh_dx + dh_dz * dh_dz + 1.0)
    nx_t, ny_t, nz_t = -dh_dx * inv_n, inv_n, -dh_dz * inv_n
    ndotl = (nx_t * sx + ny_t * sy + nz_t * sz).clamp(0.0, 1.0)

    # March 18 steps toward the sun across terrain heightfield to capture real canyon/ridge topographic shading!
    horiz_h = math.hypot(sx, sz)
    shaded = torch.zeros_like(H_t)
    if horiz_h > 0.05:
        ux, uz = sx / horiz_h, sz / horiz_h
        tan_el = sy / horiz_h
        y_g = torch.arange(ny, device=H_t.device, dtype=torch.float32)[:, None]
        x_g = torch.arange(nx, device=H_t.device, dtype=torch.float32)[None, :]
        for step_k in (2, 4, 7, 11, 16, 22, 30, 40):
            qx = (x_g + ux * step_k).clamp(0, nx - 1).long()
            qz = (y_g + uz * step_k).clamp(0, ny - 1).long()
            h_ray = H_t + (step_k * dx) * tan_el
            blocked = (H_t[qz, qx] - h_ray) / max(dx * 2.0, 0.5)
            shaded = torch.maximum(shaded, torch.sigmoid(blocked * 3.5) * (H_t[qz, qx] > h_ray).float())

    # Direct sun + 24% diffuse sky hemisphere light (real forests & canyons still receive sky dome light in shadow!)
    direct = ndotl * (1.0 - 0.82 * shaded)
    return (0.24 + 0.76 * direct).clamp(0.18, 1.0)


def simulate_biome_ecology(
    biome_name: str,
    *,
    season: str = "summer",
    seed: int = 2027,
    sim_years_override: int | None = None,
) -> BiomeSimState:
    """Run Simulature's full coupled Geomorphology -> Microclimate -> Multi-Decade Ecological Competition loop."""
    if biome_name not in BIOME_SPECS:
        raise ValueError(f"Unknown biome {biome_name!r}; expected one of {list(BIOME_SPECS)}")
    spec = BIOME_SPECS[biome_name]
    rng = np.random.default_rng(seed)

    # 1. Geomorphology & Regolith Soil-Depth PDE (1:1 m scale)
    hyd = generate_biome_geomorphology(spec, seed=seed)
    H = hyd["height_m"]
    soil_depth = hyd["soil_depth_m"]
    slope_deg = hyd["slope_deg"]
    flow_accum = hyd["flow_accum"]
    water_depth = hyd["water_depth_m"]
    dx = float(hyd["cell_dx"])
    ny, nx = H.shape
    L = spec.extent_m
    half = 0.5 * L

    # 2. Coupled GPU Microclimate Fields (3D incompressible wind, Dozier-Frew SVF radiosity, hydrology & snow)
    clim_cfg = ClimateConfig(
        wind_dir_deg=spec.climate.wind_dir_deg,
        wind_speed_ms=spec.climate.wind_speed_ms,
        annual_precip_mm=spec.climate.annual_precip_mm,
        coastal_salinity=spec.climate.coastal_salinity,
        mean_temp_c=spec.climate.mean_temp_c + (-7.5 if season == "winter" else (2.5 if season == "summer" else 0.0)),
        years=40.0,
        cell_size_m=dx,
        sun_dir_yup=spec.sun_dir_env,
    )
    wind_state: dict[str, torch.Tensor] = {}
    clim = solve_climate_fields(H, clim_cfg, runoff_steps=48, wind_steps=26, wind_state=wind_state)
    wind_x = clim["wind_x"].detach().cpu().numpy().astype(np.float32)
    wind_z = clim["wind_y"].detach().cpu().numpy().astype(np.float32)
    gust_bare_mean = float(clim["gust_exposure"].mean().item())
    gust = clim["gust_exposure"].detach().cpu().numpy().astype(np.float32)
    moist_clim = clim["soil_moisture"].detach().cpu().numpy().astype(np.float32)
    svf_np = clim["svf"].detach().cpu().numpy().astype(np.float32)
    freeze_thaw_np = clim["freeze_thaw"].detach().cpu().numpy().astype(np.float32)

    H_t = torch.as_tensor(H, device=DEVICE, dtype=torch.float32)
    insol_t = clim["insolation"].clamp(0.14, 1.0)
    insolation = insol_t.detach().cpu().numpy().astype(np.float32)

    # Identify open standing/flowing water bodies (creek thalweg + basin water table!)
    h_min, h_max = float(H.min()), float(H.max())
    h_norm = (H - h_min) / max(h_max - h_min, 1e-4)
    water_mask = np.zeros((ny, nx), dtype=np.float32)
    if spec.water_basin_frac is not None:
        water_mask = np.maximum(water_mask, np.clip((spec.water_basin_frac - h_norm) / 0.025, 0.0, 1.0))
    if spec.creek_mode:
        chan, pool_level = channels_and_pools(H, flow_accum, water_depth, slope_deg)
        chan |= np.isfinite(pool_level)
        water_mask = np.maximum(water_mask, chan.astype(np.float32))

    # Standing-water depth: emergent species root down to a species limit, not at the bottom of a 3 m lagoon
    water_level = np.full((ny, nx), -np.inf, dtype=np.float64)
    if spec.water_basin_frac is not None:
        water_level = np.maximum(water_level, h_min + spec.water_basin_frac * (h_max - h_min))
    if spec.creek_mode:
        water_level = np.fmax(water_level, np.where(np.isfinite(pool_level), pool_level, -np.inf))
    standing_depth = np.maximum(water_level - H, 0.0).astype(np.float32)

    # Couple groundwater capillary fringe from open water into `soil_moisture_base`!
    wm_t = torch.as_tensor(water_mask, device=DEVICE, dtype=torch.float32)
    # Capillary water-table diffusion ~6 m outward from creeks/shores!
    k_r = max(3, int(round(6.0 / dx)))
    ax_k = torch.arange(-k_r, k_r + 1, device=DEVICE, dtype=torch.float32)
    gk = torch.exp(-0.5 * (ax_k / (k_r * 0.42)) ** 2); gk = gk / gk.sum()
    wt_halo = F.conv2d(F.pad(wm_t[None, None], (k_r, k_r, 0, 0), mode="replicate"), gk.view(1, 1, 1, -1))
    wt_halo = F.conv2d(F.pad(wt_halo, (0, 0, k_r, k_r), mode="replicate"), gk.view(1, 1, -1, 1))[0, 0]
    wt_halo = (wt_halo / wt_halo.max().clamp_min(1e-4)).clamp(0.0, 1.0) if float(wm_t.max().item()) > 0.1 else torch.zeros_like(wm_t)

    # First-principles Budyko (1974) ecohydrological wetness equilibrium W = P / sqrt(P^2 + PET^2)
    # coupled to GPU topographic runoff/wetness pattern `moist_clim` & open-water capillary fringe `wt_halo`!
    p_mm = max(float(spec.climate.annual_precip_mm), 40.0)
    pet_mm = max(360.0, 58.9 * max(3.0, float(spec.climate.mean_temp_c) + 4.0))
    w_budyko = p_mm / math.sqrt(p_mm * p_mm + pet_mm * pet_mm)  # ~0.10 desert, ~0.24 savanna, ~0.73 yosemite, ~0.85 tropical, ~0.94 PNW!
    mc_t = torch.as_tensor(moist_clim, device=DEVICE, dtype=torch.float32)
    mc_rel = (mc_t / mc_t.mean().clamp_min(1e-3)).clamp(0.35, 2.2)
    # Evaporative topographic insolation dries south-facing cliffs while shaded hollows & water tables stay wet!
    moist_base_t = (w_budyko * (0.45 + 0.55 * mc_rel) * (1.0 - 0.28 * (insol_t - 0.5)) + wt_halo * 0.52).clamp(0.02, 0.98)
    soil_moisture_base = moist_base_t.detach().cpu().numpy().astype(np.float32)
    precip_scale = w_budyko

    # Optional coupled winter / arctic / alpine snowpack
    snow_mask = None
    if season == "winter" or biome_name in ("arctic_tundra_fjord", "alpine_cirque"):
        snow_depth, frz_frac, melt = _snowpack_forcing(biome_name, season)
        sn_out = simulate_snowpack_accumulation(
            H, clim, snow_depth_m=snow_depth, freezing_frac=frz_frac,
            wind_drift=0.72, solar_melt=melt, cell_size_m=dx,
        )
        snow_mask = sn_out["snow_mask"].detach().cpu().numpy().astype(np.float32)

    # Precompute GPU coordinate grid `(ny, nx)` in world meters for vectorized Beer-Lambert light & root moisture depletion!
    gx_t = torch.linspace(-half, half, nx, device=DEVICE, dtype=torch.float32)[None, :].expand(ny, nx)
    gz_t = torch.linspace(-half, half, ny, device=DEVICE, dtype=torch.float32)[:, None].expand(ny, nx)

    # Continuous bilinear field sampler at world `(x, z)` (eliminates grid-snap jumps)
    def _samp(arr: np.ndarray, x: float, z: float) -> float:
        fx = float(np.clip((x / L + 0.5) * (nx - 1), 0.0, float(nx - 1)))
        fz = float(np.clip((z / L + 0.5) * (ny - 1), 0.0, float(ny - 1)))
        x0 = min(int(math.floor(fx)), nx - 2)
        z0 = min(int(math.floor(fz)), ny - 2)
        tx = fx - x0
        tz = fz - z0
        v00 = float(arr[z0, x0])
        v10 = float(arr[z0, x0 + 1])
        v01 = float(arr[z0 + 1, x0])
        v11 = float(arr[z0 + 1, x0 + 1])
        return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - tz) + (v01 * (1.0 - tx) + v11 * tx) * tz

    def _niche_fitness(tr: SpeciesTrait, par_v: float, moist_v: float, soil_v: float, sl_v: float, wm_v: float, nlog_v: float) -> float:
        if tr.aquatic_only:
            return 1.0 if wm_v > 0.55 and sl_v < tr.max_slope_deg else 0.0
        # Intertidal red_mangrove can root right in shallow standing water!
        if wm_v > 0.08 and tr.name not in ("red_mangrove", "cattail_reeds"):
            return 0.0
        if soil_v < tr.soil_min_m or sl_v > tr.max_slope_deg:
            return 0.0
        # Light suitability curve (hard cutoff below light_min, smooth bell around light_opt, scorch above light_max)
        if par_v < tr.light_min * 0.75:
            return 0.0
        if par_v <= tr.light_opt:
            f_l = float(np.clip((par_v - tr.light_min * 0.75) / max(tr.light_opt - tr.light_min * 0.75, 0.05), 0.0, 1.0))
        else:
            f_l = float(np.clip(1.0 - max(0.0, par_v - tr.light_opt) / max(tr.light_max - tr.light_opt + 0.15, 0.15), 0.05, 1.0))
        # Moisture suitability curve (hard drought/flood cutoffs!)
        m_eff = min(1.0, moist_v + tr.nurse_log_affinity * 0.24 * nlog_v)
        if m_eff < tr.moist_min * 0.72 or m_eff > tr.moist_max + 0.06:
            return 0.0
        if m_eff <= tr.moist_opt:
            f_m = float(np.clip((m_eff - tr.moist_min * 0.72) / max(tr.moist_opt - tr.moist_min * 0.72, 0.04), 0.0, 1.0))
        else:
            f_m = float(np.clip(1.0 - (m_eff - tr.moist_opt) / max(tr.moist_max - tr.moist_opt + 0.10, 0.10), 0.10, 1.0))
        return f_l * f_m * (1.0 + tr.nurse_log_affinity * nlog_v)

    _rooting_depth_limit_m = {"red_mangrove": 0.75, "cattail_reeds": 0.70, "water_lily_pads": 2.3}

    # Species light traits are fractions of open-sky PAR. `insolation` holds the irradiance at one sun angle, ~0.5 on open
    # flat ground under a low sun, which starves sun-demanding trees in full sun. The open stands are therefore
    # normalised by the unshaded flat-ground value; the closed forests keep the calibration of their competition runs.
    par_ref = 1.0
    if spec.clump_count > 0:
        flat = (slope_deg < 10.0) & (water_mask < 0.1)
        par_ref = float(np.clip(np.quantile(insolation[flat], 0.75), 0.35, 1.0)) if int(flat.sum()) > 50 else 1.0

    def _flood_factor(name: str, depth_m: float) -> float:
        lim = _rooting_depth_limit_m.get(name)
        return 1.0 if lim is None else float(np.clip((lim - depth_m) / (0.4 * lim), 0.0, 1.0))

    # 3. Closed-Loop Multi-Decade Biosphere <-> Climate <-> Hydrology <-> Wildfire <-> Understory Engine!
    #    State rows for canopy plants: [x, z, sp_idx, h, dbh, age, alive, char_h, nurse_log, stress_acc, seed, site_index]
    canopy_pool = [SPECIES_TRAITS[s] for s in spec.canopy_species]
    plants: list[list[float]] = []
    nurse_grid = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    lai_grid = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    canopy_h_grid = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    root_cohesion_t = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    uptake_grid = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    understory_bio_t = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    ash_n_pulse_t = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    burn_t = torch.zeros((ny, nx), device=DEVICE, dtype=torch.float32)
    soil_n_base_t = (0.35 + 0.65 * (torch.as_tensor(soil_depth, device=DEVICE) / 1.4).clamp(0.0, 1.0)) * (0.45 + 0.55 * moist_base_t)
    soil_n_t = soil_n_base_t.clone()
    irrad_3d_t: torch.Tensor | None = None
    par_grid_t = insol_t.clone()
    moist_eff_t = moist_base_t.clone()
    wildfire_scar: np.ndarray | None = None
    lx_v, lz_v, ly_v, z_max_v = 64, 64, 24, 34.0
    darcy_res = None
    postfire_runoff_boost = 1.0
    bare_erosion_mag = float(clim["erosion_delta_m"].abs().mean().item())
    final_erosion_mag = bare_erosion_mag

    def _recompute_competition_fields():
        nonlocal lai_grid, canopy_h_grid, root_cohesion_t, uptake_grid, par_grid_t, moist_eff_t, nurse_grid, soil_n_t, irrad_3d_t, understory_bio_t
        lai_grid.zero_()
        canopy_h_grid.zero_()
        root_cohesion_t.zero_()
        uptake_grid.zero_()
        nurse_grid.zero_()
        if not plants:
            irrad_3d_t = None
            par_grid_t = insol_t.clone()
            moist_eff_t = moist_base_t.clone()
            soil_n_t = (soil_n_base_t + ash_n_pulse_t).clamp(0.08, 1.45)
            return
        alive_rows = [p for p in plants if p[6] > 0.5]
        dead_logs = [p for p in plants if p[6] < 0.5 and p[8] > 0.5]

        # 3D Volumetric Beer-Lambert Canopy Irradiance Solver (GPU)
        irrad_3d_t, par_v_g, lai_v_g = solve_3d_voxel_irradiance_gpu(
            alive_rows, canopy_pool, L, spec.sun_dir_env,
            lx=lx_v, lz=lz_v, ly=ly_v, z_max_m=z_max_v, ext_k=0.44,
        )
        lai_grid = F.interpolate(lai_v_g[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
        par_canopy_g = F.interpolate(par_v_g[None, None], size=(ny, nx), mode="bilinear", align_corners=False)[0, 0]
        par_grid_t = (insol_t * par_canopy_g).clamp(0.03, 1.0)

        if alive_rows:
            arr = torch.tensor(alive_rows, device=DEVICE, dtype=torch.float32)
            px, pz, ph, pdbh = arr[:, 0], arr[:, 1], arr[:, 3], arr[:, 4]
            rr = torch.tensor([canopy_pool[int(r[2])].root_r_ratio for r in alive_rows], device=DEVICE) * ph + 0.85
            cr = torch.tensor([canopy_pool[int(r[2])].crown_r_ratio for r in alive_rows], device=DEVICE) * ph + 0.65
            wu = torch.tensor([canopy_pool[int(r[2])].water_uptake for r in alive_rows], device=DEVICE) * (0.45 + 0.55 * (ph / 12.0).clamp(0.0, 1.4))
            # Wu-Waldron root mechanical soil cohesion (kPa) scales with root cross-sectional area & DBH!
            rc_kpa = (6.0 + 18.0 * (pdbh / 0.55).clamp(0.1, 1.8))
            for c0 in range(0, len(alive_rows), 32):
                c1 = min(len(alive_rows), c0 + 32)
                d2_r = (gx_t[None] - px[c0:c1, None, None]) ** 2 + (gz_t[None] - pz[c0:c1, None, None]) ** 2
                w_root = torch.exp(-d2_r / (rr[c0:c1, None, None] ** 2 * 1.05))
                uptake_grid.add_((wu[c0:c1, None, None] * w_root).sum(dim=0))
                root_cohesion_t.add_((rc_kpa[c0:c1, None, None] * w_root).sum(dim=0))
                w_cr = (d2_r <= (cr[c0:c1, None, None] ** 2)).float() * ph[c0:c1, None, None]
                canopy_h_grid = torch.maximum(canopy_h_grid, w_cr.max(dim=0).values)
            root_cohesion_t.clamp_(0.0, 28.0)

        if dead_logs:
            darr = torch.tensor(dead_logs, device=DEVICE, dtype=torch.float32)
            d2_n = (gx_t[None] - darr[:, 0, None, None]) ** 2 + (gz_t[None] - darr[:, 1, None, None]) ** 2
            nurse_grid = torch.exp(-d2_n / (3.2 ** 2)).sum(dim=0).clamp(0.0, 1.5)

        # Co-evolving herbaceous/shrub understory biomass competing for PAR & topsoil water (and fueling surface fire!)
        sd_t = torch.as_tensor(soil_depth, device=DEVICE, dtype=torch.float32)
        wm_ok = (1.0 - wm_t).clamp(0.0, 1.0)
        u_target = (
            (sd_t / 0.25).clamp(0.0, 1.0)
            * wm_ok
            * (0.25 + 0.75 * par_grid_t.pow(0.6))
            * (moist_base_t.clamp(0.04, 1.0).pow(0.55))
            * (1.0 - 0.85 * burn_t)
        ).clamp(0.0, 1.0)
        understory_bio_t = (0.55 * understory_bio_t + 0.45 * u_target).clamp(0.0, 1.0)
        root_cohesion_t = (root_cohesion_t + 2.5 * understory_bio_t).clamp(0.0, 30.0)

        # Canopy shading reduces soil evaporative loss while roots + understory extract moisture
        canopy_cover_t = (1.0 - torch.exp(-0.5 * lai_grid)).clamp(0.0, 1.0)
        evap_shelter = 0.08 * canopy_cover_t * (1.0 - 0.5 * burn_t)
        recharge_damp = float(np.clip(0.85 / max(precip_scale ** 0.75, 0.22), 0.35, 1.35))
        moist_eff_t = (moist_base_t + evap_shelter - (uptake_grid + 0.07 * understory_bio_t) * recharge_damp - 0.14 * burn_t).clamp(0.01, 1.0)
        # Mineral N balances weathering/litter base + decaying nurse-log release + post-fire ash N pulse - living uptake!
        soil_n_t = (soil_n_base_t + 0.28 * nurse_grid + ash_n_pulse_t + 0.08 * canopy_cover_t - 0.35 * uptake_grid).clamp(0.08, 1.50)

    def _couple_climate_hydrology_feedback(is_postfire: bool = False):
        """Close the feedback loop: living canopy LAI + height + roots + burn scar re-drive 3D wind, runoff, erosion & Darcy-Richards!"""
        nonlocal clim, wind_x, wind_z, gust, moist_clim, moist_base_t, soil_moisture_base, H, H_t, darcy_res, postfire_runoff_boost, final_erosion_mag, freeze_thaw_np
        clim = solve_climate_fields(
            H, clim_cfg,
            canopy_lai=lai_grid,
            canopy_height_m=canopy_h_grid.clamp_min(2.0),
            root_cohesion=root_cohesion_t,
            burn_severity=burn_t,
            runoff_steps=28,
            wind_steps=10,
            wind_state=wind_state,
        )
        wind_x = clim["wind_x"].detach().cpu().numpy().astype(np.float32)
        wind_z = clim["wind_y"].detach().cpu().numpy().astype(np.float32)
        gust = clim["gust_exposure"].detach().cpu().numpy().astype(np.float32)
        moist_clim = clim["soil_moisture"].detach().cpu().numpy().astype(np.float32)
        freeze_thaw_np = clim["freeze_thaw"].detach().cpu().numpy().astype(np.float32)
        final_erosion_mag = float(clim["erosion_delta_m"].abs().mean().item())

        # Root-protected hydraulic erosion gently modifies micro-relief (urban paved street stays untouched)
        if spec.erode_steps > 0:
            er_d = (clim["erosion_delta_m"] * 0.04).detach().cpu().numpy().astype(np.float32)
            H = np.maximum(0.0, H + er_d).astype(np.float32)
            H_t = torch.as_tensor(H, device=DEVICE, dtype=torch.float32)

        # 4-horizon Darcy-Richards subsurface soil hydrology with post-fire hydrophobicity!
        hydro_map = (0.85 * burn_t).detach().cpu().numpy().astype(np.float32)
        storm_ms = float(np.clip(spec.climate.annual_precip_mm / 8.0e7, 1.5e-6, 1.8e-5))
        eff_storm = 1.0e-5 if is_postfire else storm_ms
        # Wildfires occur in dry late-summer soil (S0 ~ 0.38), so first autumn storm triggers classic hydrophobic runoff!
        s0_eff = 0.38 if is_postfire else float(np.clip(w_budyko, 0.12, 0.82))
        darcy_res = solve_darcy_richards_horizons_gpu(
            H, soil_depth, dx,
            precip_rate_ms=eff_storm,
            evap_rate_ms=storm_ms * 0.18,
            hydrophobicity=hydro_map,
            init_saturation=s0_eff,
            steps=12, dt_s=300.0,
        )
        if is_postfire:
            darcy_clean = solve_darcy_richards_horizons_gpu(
                H, soil_depth, dx,
                precip_rate_ms=eff_storm,
                evap_rate_ms=storm_ms * 0.18,
                hydrophobicity=0.0,
                init_saturation=s0_eff,
                steps=12, dt_s=300.0,
            )
            burned_m = hydro_map > 0.12
            if bool(burned_m.any()):
                postfire_runoff_boost = float(
                    (darcy_res.runoff_excess_m[burned_m].mean() + 1e-6)
                    / (darcy_clean.runoff_excess_m[burned_m].mean() + 1e-6)
                )
            else:
                postfire_runoff_boost = 1.0

        # Blend Darcy root-zone saturation + updated climate wetness into living soil_moisture_base
        mc_new = torch.as_tensor(moist_clim, device=DEVICE, dtype=torch.float32)
        mc_rel_n = (mc_new / mc_new.mean().clamp_min(1e-3)).clamp(0.35, 2.2)
        rz_t = torch.as_tensor(darcy_res.root_zone_moisture, device=DEVICE, dtype=torch.float32)
        moist_base_t = (
            0.78 * (w_budyko * (0.45 + 0.55 * mc_rel_n) * (1.0 - 0.25 * (insol_t - 0.5)) + wt_halo * 0.52)
            + 0.22 * rz_t
        ).clamp(0.02, 0.98)
        soil_moisture_base = moist_base_t.detach().cpu().numpy().astype(np.float32)

    is_urban = biome_name == "urban_street_courtyard"
    clumped = spec.clump_count > 0
    clump_sites: list[tuple[float, float, float]] = []  # (x, z, relative size)

    def _site_fits(x: float, z: float, cand: list[int], par_np, moist_np, nlog_np) -> list[tuple[float, int]]:
        pv, mv, sv = min(1.0, _samp(par_np, x, z) / par_ref), _samp(moist_np, x, z), _samp(soil_depth, x, z)
        sl, wv, nv, dv = _samp(slope_deg, x, z), _samp(water_mask, x, z), _samp(nlog_np, x, z), _samp(standing_depth, x, z)
        return [(_niche_fitness(canopy_pool[si], pv, mv, sv, sl, wv, nv) * _flood_factor(canopy_pool[si].name, dv), si) for si in cand]

    def _seed_clump_sites(par_np, moist_np, nlog_np) -> None:
        """Parent points of the Thomas process: suitable ground only, log-normal sizes, at least 1.8 sigma apart."""
        for _ in range(4000):
            if len(clump_sites) >= spec.clump_count:
                return
            x, z = (float(c) for c in rng.uniform(-half * 0.86, half * 0.86, 2))
            if any(math.hypot(x - a, z - b) < 1.8 * spec.clump_sigma_m for a, b, _ in clump_sites):
                continue
            if rng.random() < 1.4 * max(f for f, _ in _site_fits(x, z, list(range(len(canopy_pool))), par_np, moist_np, nlog_np)):
                clump_sites.append((x, z, float(np.clip(rng.lognormal(0.0, 0.40), 0.45, 1.9))))

    def _site_index(x: float, z: float) -> float:
        """Attainable share of the species' asymptotic height: veterans hold a clump's core, later recruits its rim."""
        if not clump_sites:
            return 1.0
        core = max(math.exp(-0.5 * ((x - a) ** 2 + (z - b) ** 2) / (spec.clump_sigma_m * s) ** 2) * min(1.15, 0.72 + 0.32 * s) for a, b, s in clump_sites)
        return float(np.clip(0.30 + 0.66 * core + rng.normal(0.0, 0.13), 0.28, 1.12))

    def _recruit_cohort(n_trials: int, use_parent_seeds: bool):
        if is_urban and use_parent_seeds:
            return  # paving is swept and mown: only planted trees
        par_np = par_grid_t.detach().cpu().numpy()
        moist_np = moist_eff_t.detach().cpu().numpy()
        nlog_np = nurse_grid.detach().cpu().numpy()
        alive_adults = [p for p in plants if p[6] > 0.5 and p[3] >= canopy_pool[int(p[2])].h_max_m * 0.28]

        if clumped and not clump_sites:
            _seed_clump_sites(par_np, moist_np, nlog_np)
        clump_w = np.array([s**2 for *_, s in clump_sites], dtype=np.float64)

        for trial in range(len(URBAN_TREE_PITS_XZ) if is_urban else n_trials):
            if sum(1 for p in plants if p[6] > 0.5) >= spec.target_canopy_cap:
                break
            if use_parent_seeds and alive_adults and rng.random() < 0.74:
                # Wind-advected seed dispersal from a fertile mature parent!
                par_p = alive_adults[int(rng.integers(0, len(alive_adults)))]
                sp_i = int(par_p[2])
                tr = canopy_pool[sp_i]
                wx_p = _samp(wind_x, par_p[0], par_p[1])
                wz_p = _samp(wind_z, par_p[0], par_p[1])
                # Clumping species establish mostly from propagules and suckers that stay inside the parent stand
                dist = float(rng.exponential(tr.seed_range_m * (0.16 if clumped else 0.55))) + (1.0 if clumped else 1.8)
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                # Downwind dispersal drift!
                drift = 0.12 if clumped else 0.42
                x = float(par_p[0] + math.cos(ang) * dist + wx_p * drift)
                z = float(par_p[1] + math.sin(ang) * dist + wz_p * drift)
                if abs(x) > half * 0.90 or abs(z) > half * 0.90:
                    continue
                cand_species = [sp_i]
            elif is_urban:
                x, z = URBAN_TREE_PITS_XZ[trial]
                cand_species = list(range(len(canopy_pool)))
            elif clump_sites and rng.random() < 0.88:
                a, b_z, s_c = clump_sites[int(rng.choice(len(clump_sites), p=clump_w / clump_w.sum()))]
                x, z = (float(c + rng.normal(0.0, spec.clump_sigma_m * s_c)) for c in (a, b_z))
                if abs(x) > half * 0.90 or abs(z) > half * 0.90:
                    continue
                cand_species = list(range(len(canopy_pool)))
            else:
                x = float(rng.uniform(-half * 0.90, half * 0.90))
                z = float(rng.uniform(-half * 0.90, half * 0.90))
                cand_species = list(range(len(canopy_pool)))

            # Check trunk physical collision clearance against existing living stems
            too_close = False
            for ex in plants:
                if ex[6] < 0.5:
                    continue
                min_d = max(1.35, ex[4] * 2.0 + 0.65)
                if (ex[0] - x) ** 2 + (ex[1] - z) ** 2 < min_d * min_d:
                    too_close = True
                    break
            if too_close:
                continue

            fits = _site_fits(x, z, cand_species, par_np, moist_np, nlog_np)
            if is_urban:
                fits = [(max(f, 0.05), si) for f, si in fits]  # irrigated pits: the city chooses the species
            if sum(f for f, _ in fits) < 0.08:
                continue
            fits = [(f * spec.canopy_odds.get(canopy_pool[si].name, 1.0), si) for f, si in fits]
            tot_f = sum(f for f, _ in fits)
            probs = np.array([f / tot_f for f, _ in fits], dtype=np.float64)
            pick_idx = int(rng.choice(len(fits), p=probs))
            fit_w, sp_i = fits[pick_idx]
            if not is_urban and rng.random() > min(0.95, fit_w * 1.15):
                continue
            tr = canopy_pool[sp_i]
            site_ix = float(rng.uniform(0.62, 0.95)) if is_urban else (_site_index(x, z) if clumped else 1.0)
            # Street trees go in semi-mature, 5-7.5 m tall; everything else establishes as a seedling
            h0 = min(float(rng.uniform(5.0, 7.5)) if is_urban else tr.h_init_m, tr.h_max_m * site_ix * 0.9)
            plants.append([x, z, float(sp_i), h0, max(0.05, tr.dbh_max_m * 0.14), 2.0, 1.0, 0.0, 0.0, 0.0, float(rng.integers(100, 99999)), site_ix])

    # Pioneer colonization + multi-decade competition loop!
    _recompute_competition_fields()
    _recruit_cohort(n_trials=max(160, spec.target_canopy_cap * 5), use_parent_seeds=False)
    total_yrs = sim_years_override if sim_years_override is not None else spec.sim_years
    dt_yr = 4
    fire_done = False
    death_light = 0
    death_drought = 0
    death_wind = 0
    death_fire = 0

    for yr in range(dt_yr, total_yrs + 1, dt_yr):
        _recompute_competition_fields()
        # Close canopy <-> 3D windbreak / interception / root-erosion / Darcy-Richards feedback every 16 years!
        if yr % 16 == 0:
            _couple_climate_hydrology_feedback(is_postfire=False)
            _recompute_competition_fields()
        par_np = par_grid_t.detach().cpu().numpy()
        moist_np = moist_eff_t.detach().cpu().numpy()
        soil_n_cur = soil_n_t.detach().cpu().numpy()

        # Grow each living tree with Ball-Berry stomatal conductance, hydraulic cavitation & soil-N balance!
        irrad_np = irrad_3d_t.detach().cpu().numpy() if irrad_3d_t is not None else None
        for p in plants:
            if p[6] < 0.5:
                continue
            sp_i = int(p[2])
            tr = canopy_pool[sp_i]
            ins_here = min(1.0, _samp(insolation, p[0], p[1]) / par_ref)
            if irrad_np is not None:
                ix_v = int(np.clip((p[0] + half) / L * (lx_v - 1), 0, lx_v - 1))
                iz_v = int(np.clip((p[1] + half) / L * (lz_v - 1), 0, lz_v - 1))
                iy_top = int(np.clip((p[3] * 0.92) / z_max_v * (ly_v - 1), 0, ly_v - 1))
                iy_mid = int(np.clip((p[3] * 0.62) / z_max_v * (ly_v - 1), 0, ly_v - 1))
                par_crown = max(0.04, ins_here * float(0.62 * irrad_np[iy_top, iz_v, ix_v] + 0.38 * irrad_np[iy_mid, iz_v, ix_v]))
            else:
                par_crown = ins_here
            moist_here = _samp(moist_np, p[0], p[1])
            n_here = _samp(soil_n_cur, p[0], p[1])
            gust_here = _samp(gust, p[0], p[1])

            # Ball-Berry-inspired stomatal conductance g_s coupled to PAR & root moisture + soil N fertility
            l_factor = float(np.clip((par_crown - tr.light_min * 0.5) / max(tr.light_opt - tr.light_min * 0.5, 0.08), 0.0, 1.0))
            m_factor = float(np.clip((moist_here - tr.moist_min * 0.5) / max(tr.moist_opt - tr.moist_min * 0.5, 0.05), 0.0, 1.0))
            n_factor = float(np.clip(0.55 + 0.55 * n_here, 0.55, 1.18))
            g_stomatal = (l_factor ** 0.72) * (m_factor ** 0.80)
            # Extreme wind stunts vertical height on coastal headlands & alpine ridges!
            wind_stunt = 1.0 / (1.0 + 0.35 * tr.wind_flex * max(0.0, gust_here * spec.climate.wind_speed_ms - 6.5) / 8.0)

            vigor = g_stomatal * n_factor * wind_stunt
            h_cap = tr.h_max_m * wind_stunt * p[11]
            rem_h = max(0.04, 1.0 - p[3] / h_cap)
            p[3] = min(max(h_cap, p[3]), p[3] + tr.growth_m_yr * dt_yr * vigor * rem_h)
            p[4] = min(tr.dbh_max_m, max(0.05, tr.dbh_max_m * ((p[3] / max(tr.h_max_m, 1.0)) ** 1.12)))
            p[5] += float(dt_yr)
            # Accumulate xylem cavitation stress under repeated drought, recover in wet years
            inst_stress = 1.0 - min(l_factor, m_factor)
            p[9] = float(np.clip(0.55 * p[9] + 0.45 * inst_stress, 0.0, 1.0))

            # Competitive suppression & hydraulic cavitation mortality
            if is_urban:
                continue  # pruned, watered and replaced by the city: no competitive mortality
            if p[5] > 14.0 and par_crown < tr.light_min * 0.88 and rng.random() < 0.22:
                p[6] = 0.0; p[8] = 1.0 if p[3] > 6.5 else 0.0; death_light += 1
            elif p[5] > 14.0 and (moist_here < tr.moist_min * 0.78 or p[9] > 0.88) and rng.random() < 0.20:
                p[6] = 0.0; death_drought += 1
            elif p[3] > 10.0 and gust_here * spec.climate.wind_speed_ms > 12.5 and rng.random() < 0.035 * tr.wind_flex:
                # Windthrow creates a mossy nurse log!
                p[6] = 0.0; p[8] = 1.0; death_wind += 1

        # Post-fire ash mineral-N pulse & soil hydrophobicity decay naturally over decades
        if fire_done:
            ash_n_pulse_t.mul_(0.84)
            burn_t.mul_(0.88)

        # Wind-advected seed recruitment every 8 years
        if yr % 8 == 0:
            _recruit_cohort(n_trials=max(36, spec.target_canopy_cap), use_parent_seeds=True)

        # Emergent / fuel-moisture-wind Rothermel cellular wildfire + hydrophobic runoff & ash nutrient pulse!
        if not fire_done:
            lai_cur = lai_grid.detach().cpu().numpy().astype(np.float32)
            ubio_cur = understory_bio_t.detach().cpu().numpy().astype(np.float32)
            fuel_load = np.clip(
                0.22 + 0.48 * np.clip(lai_cur / 3.0, 0.0, 1.0) + 0.42 * ubio_cur + 0.20 * np.clip(soil_depth / 1.2, 0.0, 1.0),
                0.0, 1.3,
            )
            dry_fuel = float((fuel_load * np.clip(1.0 - moist_np / 0.55, 0.0, 1.0)).mean())
            emergent_fire = (
                spec.fire_year is not None and yr >= max(12, spec.fire_year - 12)
                and dry_fuel > 0.24 and rng.random() < min(0.75, dry_fuel * 1.6)
            )
            scheduled_fire = (spec.fire_year is not None and yr >= spec.fire_year)
            if emergent_fire or scheduled_fire:
                fire_done = True
                wildfire_scar = solve_rothermel_wildfire_gpu(
                    H, dx, moist_np, fuel_load, wind_x, wind_z, water_mask, soil_depth, steps=58, seed=seed,
                )
                burn_t = torch.as_tensor(wildfire_scar, device=DEVICE, dtype=torch.float32).clamp(0.0, 1.0)
                # Post-fire ash mineral-N pulse + surface fuel consumption + hydrophobic runoff surge!
                ash_n_pulse_t = (0.38 * burn_t).clamp(0.0, 0.45)
                understory_bio_t.mul_((1.0 - 0.88 * burn_t).clamp(0.0, 1.0))
                for p in plants:
                    if p[6] < 0.5:
                        continue
                    tr = canopy_pool[int(p[2])]
                    fi = _samp(wildfire_scar, p[0], p[1])
                    if fi < 0.22:
                        continue
                    armor = (p[4] / max(tr.dbh_max_m, 0.2)) * 1.45 * tr.fire_bark_tol
                    p[7] = max(p[7], min(p[3] * 0.45, (1.0 + 3.0 * fi) * (1.2 - 0.5 * tr.fire_bark_tol)))
                    if armor < 0.55 * fi and rng.random() < (0.80 - armor):
                        p[6] = 0.0; p[8] = 0.0; death_fire += 1
                _recompute_competition_fields()
                _couple_climate_hydrology_feedback(is_postfire=True)

    # Final coupled closure: recompute competition fields, final 3D windbreak + Darcy hydrology + canopy-shaded snowpack!
    _recompute_competition_fields()
    _couple_climate_hydrology_feedback(is_postfire=False)
    _recompute_competition_fields()
    snow_mass_res = 0.0
    if season == "winter" or biome_name in ("arctic_tundra_fjord", "alpine_cirque"):
        snow_depth, frz_frac, melt = _snowpack_forcing(biome_name, season)
        sn_out = simulate_snowpack_accumulation(
            H, clim, snow_depth_m=snow_depth, freezing_frac=frz_frac,
            wind_drift=0.72, solar_melt=melt,
            cell_size_m=dx, canopy_lai=lai_grid, sun_dir_yup=spec.sun_dir_env,
        )
        snow_mask = sn_out["snow_mask"].detach().cpu().numpy().astype(np.float32)
        snow_mass_res = float(sn_out["mass_residual_kgm2"].abs().max().item())
    par_np = par_grid_t.detach().cpu().numpy().astype(np.float32)
    moist_eff_np = moist_eff_t.detach().cpu().numpy().astype(np.float32)
    soil_n_np = soil_n_t.detach().cpu().numpy().astype(np.float32)
    lai_np = lai_grid.detach().cpu().numpy().astype(np.float32)
    nlog_np = nurse_grid.detach().cpu().numpy().astype(np.float32)
    dpar_dz, dpar_dx = np.gradient(par_np, dx, dx)
    irrad_fin_np = irrad_3d_t.detach().cpu().numpy() if irrad_3d_t is not None else None

    # Assemble final biome-coupled Canopy `PlantIndividual` records (decomposed young dead saplings return to humus; mature dead trees stay as snags/nurse logs!)
    individuals: list[PlantIndividual] = []
    n_snags_kept = 0
    n_logs_kept = 0
    for p in plants:
        x, z, sp_f, h_m, dbh_m, age, alive_f, char_h, nlog_f, stress, sd_f, _site = p
        if alive_f < 0.5:
            is_log = (nlog_f > 0.5)
            if is_log:
                if h_m < 5.0 or n_logs_kept >= 6:
                    continue
                n_logs_kept += 1
            else:
                if h_m >= 9.0 and _samp(lai_np, x, z) >= 0.55 and _samp(soil_depth, x, z) >= 0.28 and n_snags_kept < 3:
                    n_snags_kept += 1
                elif h_m >= 6.0 and n_logs_kept < 6:
                    nlog_f = 1.0
                    n_logs_kept += 1
                else:
                    continue
        tr = canopy_pool[int(sp_f)]
        yg = _samp(H, x, z)
        wx_loc = _samp(wind_x, x, z) * tr.wind_flex / 10.0
        wz_loc = _samp(wind_z, x, z) * tr.wind_flex / 10.0
        # 3D voxel phototropic gap vector pointing horizontally uphill along grad_xy(I_3D) toward sunlit canopy opening!
        if irrad_fin_np is not None:
            ix_v = int(np.clip((x + half) / L * (lx_v - 1), 1, lx_v - 2))
            iz_v = int(np.clip((z + half) / L * (lz_v - 1), 1, lz_v - 2))
            iy_m = int(np.clip((h_m * 0.62) / z_max_v * (ly_v - 1), 0, ly_v - 1))
            gx_l = float(np.clip((irrad_fin_np[iy_m, iz_v, ix_v + 1] - irrad_fin_np[iy_m, iz_v, ix_v - 1]) * 3.8, -0.65, 0.65))
            gz_l = float(np.clip((irrad_fin_np[iy_m, iz_v + 1, ix_v] - irrad_fin_np[iy_m, iz_v - 1, ix_v]) * 3.8, -0.65, 0.65))
        else:
            gx_l = float(np.clip(_samp(dpar_dx, x, z) * 4.5, -0.65, 0.65))
            gz_l = float(np.clip(_samp(dpar_dz, x, z) * 4.5, -0.65, 0.65))
        individuals.append(PlantIndividual(
            species=tr.name, is_canopy=True, x=float(x), z=float(z), y_ground=yg,
            height_m=float(h_m), dbh_m=float(dbh_m), age_yr=float(age),
            alive=(alive_f > 0.5),
            local_wind_xz=(float(np.clip(wx_loc, -1.2, 1.2)), float(np.clip(wz_loc, -1.2, 1.2))),
            phototropic_gap_xz=(gx_l, gz_l),
            moisture_stress=float(np.clip(stress, 0.0, 1.0)),
            light_received=_samp(par_np, x, z),
            char_h_m=float(char_h),
            is_nurse_log=(nlog_f > 0.5),
            seed=int(sd_f),
        ))

    # Solve 3D hydrotropic roots + Kirchhoff/Poiseuille adaptive Physarum mycelium network!
    myc_out = generate_hydrotropic_roots_and_solve_mycelium(
        individuals, H, moist_eff_np, soil_n_np, water_mask, L, seed=seed,
    )
    myc_ecto = myc_out["M_ecto_2d"]
    myc_sapro = myc_out["M_sapro_2d"]

    # 4. Ecologically Coupled Understory Recruitment (strictly driven by final Beer-Lambert PAR, root-depleted moist_eff, water & nurse logs!)
    # Includes clonal rhizome patch propagation (65% of spawns bud organically near thriving neighbors -> real fern beds & wildflower carpets!)
    under_pool = [SPECIES_TRAITS[s] for s in spec.understory_species]
    under_xy: list[tuple[float, float]] = []
    under_sp: list[int] = []
    for _ in range(spec.target_understory_cap * 12):
        if len(under_xy) >= spec.target_understory_cap:
            break
        parent_ui = -1
        if is_urban:
            # Paving is sealed: weeds only root in the open soil of the tree pits and in the dirt along wall and bench feet
            if rng.random() < 0.62:
                px, pz = URBAN_TREE_PITS_XZ[int(rng.integers(0, len(URBAN_TREE_PITS_XZ)))]
                r_p, a_p = float(rng.uniform(0.30, 0.66)), float(rng.uniform(0.0, 2.0 * math.pi))
                x, z = px + r_p * math.cos(a_p), pz + r_p * math.sin(a_p)
            else:
                foot = 19.86 if rng.random() < 0.6 else 13.8 + 0.40 * float(rng.choice([-1.0, 1.0]))
                x = foot * float(rng.choice([-1.0, 1.0]))
                z = float(rng.uniform(-19.0, 19.0)) if foot > 19.0 else float(rng.choice([-12.5, -5.5, 5.5, 12.5])) + float(rng.uniform(-1.7, 1.7))
        elif len(under_xy) >= 8 and rng.random() < (0.80 if clumped else 0.70):
            k_par = int(rng.integers(0, len(under_xy)))
            (ax, az), parent_ui = under_xy[k_par], under_sp[k_par]
            ang_c = float(rng.uniform(0.0, 2.0 * math.pi))
            rad_c = float(rng.uniform(0.65, 2.6))
            x = float(np.clip(ax + math.cos(ang_c) * rad_c, -half * 0.92, half * 0.92))
            z = float(np.clip(az + math.sin(ang_c) * rad_c, -half * 0.92, half * 0.92))
        else:
            x = float(rng.uniform(-half * 0.92, half * 0.92))
            z = float(rng.uniform(-half * 0.92, half * 0.92))
        pv = _samp(par_np, x, z)
        mv = _samp(moist_eff_np, x, z)
        sv = _samp(soil_depth, x, z)
        sl = _samp(slope_deg, x, z)
        wv = _samp(water_mask, x, z)
        nv = _samp(nlog_np, x, z)
        dv = _samp(standing_depth, x, z)
        if snow_mask is not None and season != "winter" and _samp(snow_mask, x, z) > (0.75 if biome_name == "arctic_tundra_fjord" else 0.40):
            continue  # buried under the summer snowfield: no growing season (tundra tussocks stand through thin edges)

        fits = []
        me_v = _samp(myc_ecto, x, z)
        ms_v = _samp(myc_sapro, x, z)
        for ui, utr in enumerate(under_pool):
            fv = _niche_fitness(utr, pv, mv, sv, sl, wv, nv) * _flood_factor(utr.name, dv)
            if ui == parent_ui:
                fv *= 4.0  # a ramet is the same species as the rhizome it grows from
            # Couple fungal fruiting strictly to solved 3D Kirchhoff mycelium maps!
            if utr.name == "toadstool_mushrooms":
                fv *= (0.15 + 1.85 * max(me_v, ms_v * 0.65))
            elif utr.name == "shelf_fungi":
                fv *= (0.08 + 2.1 * ms_v)
            fits.append((fv, ui))
        tot_f = sum(f for f, _ in fits)
        if tot_f < 0.08:
            continue
        probs = np.array([f / tot_f for f, _ in fits], dtype=np.float64)
        pick = int(rng.choice(len(fits), p=probs))
        fit_w, ui = fits[pick]
        utr = under_pool[ui]
        if rng.random() > min(0.92, fit_w * 1.10):
            continue
        # Competitive micro-spacing against same-stratum understory neighbors (stronger in arid deserts!)
        # Floating pads of one rhizome spread to a ~0.5 m radius before they shade each other
        min_sp = 1.05 if utr.aquatic_only else (1.35 if utr.moist_opt < 0.25 else 0.58)
        if is_urban:
            min_sp = 0.24
        if any((ux - x) ** 2 + (uz - z) ** 2 < min_sp * min_sp for ux, uz in under_xy):
            continue
        under_xy.append((x, z))
        under_sp.append(ui)
        yg = _samp(H, x, z)
        h_u = utr.h_max_m * float(np.clip(rng.lognormal(-0.16, 0.30), 0.42, 1.30)) * (0.75 + 0.30 * min(fit_w, 1.0)) * (0.55 if is_urban else 1.0)
        individuals.append(PlantIndividual(
            species=utr.name, is_canopy=False, x=x, z=z, y_ground=yg,
            height_m=h_u, dbh_m=utr.dbh_max_m, age_yr=float(rng.uniform(3.0, 22.0)),
            alive=True,
            local_wind_xz=(_samp(wind_x, x, z) * 0.05, _samp(wind_z, x, z) * 0.05),
            phototropic_gap_xz=(0.0, 0.0),
            moisture_stress=float(np.clip(1.0 - fit_w, 0.0, 1.0)),
            light_received=pv,
            seed=int(rng.integers(100, 99999)),
        ))

    # Quantitative Ecological Summary Metrics (directly verifiable in unit tests!)
    alive_can = [ind for ind in individuals if ind.is_canopy and ind.alive]
    dead_can = [ind for ind in individuals if ind.is_canopy and not ind.alive]
    under_all = [ind for ind in individuals if not ind.is_canopy]
    sp_counts: dict[str, int] = {}
    for ind in individuals:
        if ind.alive:
            sp_counts[ind.species] = sp_counts.get(ind.species, 0) + 1

    root_coh_np = root_cohesion_t.detach().cpu().numpy().astype(np.float32)
    under_bio_np = understory_bio_t.detach().cpu().numpy().astype(np.float32)
    gust_coupled_mean = float(gust.mean())
    metrics = {
        "n_canopy_alive": len(alive_can),
        "n_dead_snags_logs": len(dead_can),
        "n_understory": len(under_all),
        "mortality_light": death_light,
        "mortality_drought": death_drought,
        "mortality_wind": death_wind,
        "mortality_fire": death_fire,
        "mean_par_ground": round(float(par_np.mean()), 4),
        "mean_lai": round(float(lai_np.mean()), 4),
        "mean_moist_base": round(float(soil_moisture_base.mean()), 4),
        "mean_moist_eff": round(float(moist_eff_np.mean()), 4),
        "mean_svf": round(float(svf_np.mean()), 4),
        "mean_soil_N": round(float(soil_n_np.mean()), 4),
        "mean_root_cohesion_kpa": round(float(root_coh_np.mean()), 3),
        "wind_shelter_ratio": round(gust_coupled_mean / max(gust_bare_mean, 1e-4), 4),
        "erosion_protected_frac": round(1.0 - final_erosion_mag / max(bare_erosion_mag, 1e-6), 4) if bare_erosion_mag > 1e-6 else 0.0,
        "postfire_runoff_boost": round(float(postfire_runoff_boost), 3),
        "darcy_water_balance_err": round(float(darcy_res.water_balance_rel_err), 7) if darcy_res is not None else 0.0,
        "snow_mass_residual_kgm2": round(float(snow_mass_res), 6),
        "species_counts": sp_counts,
    }
    return BiomeSimState(
        spec=spec, season=season, extent_m=L,
        height_m=H, soil_depth_m=soil_depth, slope_deg=slope_deg,
        flow_accum=flow_accum, water_depth_m=water_depth, water_mask=water_mask,
        wind_x=wind_x, wind_z=wind_z, gust_exposure=gust, insolation=insolation,
        soil_moisture_base=soil_moisture_base, soil_moisture_eff=moist_eff_np,
        par_ground=par_np, canopy_lai=lai_np, snow_mask=snow_mask,
        wildfire_scar=wildfire_scar, individuals=individuals, metrics=metrics,
        soil_N=soil_n_np, mycelium_ecto_2d=myc_ecto, mycelium_sapro_2d=myc_sapro,
        mycelium_cords={k: myc_out[k] for k in ("cords_p0", "cords_p1", "cords_rad", "cords_flux_c", "cords_flux_np", "cords_guild")},
        svf=svf_np, freeze_thaw=freeze_thaw_np, root_cohesion_kpa=root_coh_np,
        understory_biomass=under_bio_np,
        soil_horizons_theta=darcy_res.theta_horizons if darcy_res is not None else None,
        darcy_runoff_m=darcy_res.runoff_excess_m if darcy_res is not None else None,
    )
