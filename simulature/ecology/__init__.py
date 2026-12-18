"""Multi-species forest succession, wildfire pyrolysis, root competition & 3D adaptive Physarum mycelium."""
from simulature.ecology.mycelium import SP_PINE, SP_CEDAR, SP_OAK, SP_ALDER
from simulature.ecology.forest_ecology import (
    SPECIES_NAMES,
    SuccessionSnapshot,
    compute_wildfire_char_pbr,
    simulate_forest_succession_timeline,
    solve_mycelium_network_3d,
    synthesize_canopy_litter_map,
)

__all__ = [
    "SP_PINE",
    "SP_CEDAR",
    "SP_OAK",
    "SP_ALDER",
    "SPECIES_NAMES",
    "SuccessionSnapshot",
    "compute_wildfire_char_pbr",
    "simulate_forest_succession_timeline",
    "solve_mycelium_network_3d",
    "synthesize_canopy_litter_map",
]
