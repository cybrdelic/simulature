"""Botanical morphogenesis, tree biomechanics & pure-procedural 3D/Ada-OMM foliage synthesis."""
from simulature.flora.foliage import (
    build_botanical_bough_prototypes,
    make_botanical_foliage_atlases,
)
from simulature.flora.crown_density import (
    CrownDensitySpec,
    SPECIES_CROWN_SPECS,
    compute_crown_lai,
)

__all__ = [
    "build_botanical_bough_prototypes",
    "make_botanical_foliage_atlases",
    "CrownDensitySpec",
    "SPECIES_CROWN_SPECS",
    "compute_crown_lai",
]
