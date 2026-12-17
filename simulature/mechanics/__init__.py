"""Anisotropic continuum fracture toughness, fungal decay & plastic soil/wear mechanics."""
from simulature.mechanics.fracture_wear import (
    MechanicsSpec,
    MECHANICS_PRESETS,
    solve_fracture_mechanics,
    simulate_tire_rut_wear,
    save_mechanics_npz,
)

__all__ = [
    "MechanicsSpec",
    "MECHANICS_PRESETS",
    "solve_fracture_mechanics",
    "simulate_tire_rut_wear",
    "save_mechanics_npz",
]
