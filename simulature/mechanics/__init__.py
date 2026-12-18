"""Orthotropic fracture toughness, phase-field crack propagation, decay & progressive wear mechanics."""
from simulature.mechanics.fracture_wear import (
    MECHANICS_PRESETS,
    MechanicsSpec,
    save_mechanics_npz,
    simulate_anisotropic_fracture,
    simulate_progressive_wear,
    simulate_tire_rut_wear,
    solve_fracture_mechanics,
)

__all__ = [
    "MECHANICS_PRESETS",
    "MechanicsSpec",
    "save_mechanics_npz",
    "simulate_anisotropic_fracture",
    "simulate_progressive_wear",
    "simulate_tire_rut_wear",
    "solve_fracture_mechanics",
]
