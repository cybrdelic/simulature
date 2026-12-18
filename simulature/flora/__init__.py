"""Botanical morphogenesis, tree biomechanics & pure-procedural 3D/Ada-OMM foliage synthesis."""
from simulature.flora.foliage import (
    build_botanical_bough_prototypes,
    build_understory_flora_prototypes,
    make_botanical_foliage_atlases,
)
from simulature.flora.crown_density import (
    CrownDensitySpec,
    SPECIES_CROWN_SPECS,
    compute_crown_lai,
)
from simulature.flora.tree_builder import (
    SUPPORTED_TREE_SPECIES,
    SpeciesTreeMesh,
    build_species_tree,
)

__all__ = [
    "build_botanical_bough_prototypes",
    "build_understory_flora_prototypes",
    "make_botanical_foliage_atlases",
    "CrownDensitySpec",
    "SPECIES_CROWN_SPECS",
    "compute_crown_lai",
    "SUPPORTED_TREE_SPECIES",
    "SpeciesTreeMesh",
    "build_species_tree",
]
