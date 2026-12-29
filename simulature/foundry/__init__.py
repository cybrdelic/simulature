"""Simulature v2 Tier A: Code-Only High-Craft Procedural Asset Foundry."""
from simulature.foundry.creekbank_patch import CreekbankPatchResult, synthesize_gate1_creekbank_patch
from simulature.foundry.gltf_pack import (
    MeshAsset,
    MeshInstance,
    PBRMaterialSpec,
    count_open_boundary_edges,
    load_glb_kit,
    write_glb,
)
from simulature.foundry.granite_sculpt import build_granite_asset
from simulature.foundry.pine_sculpt import (
    PineKitResult,
    build_vdb_trunk_and_crown_pine,
    synthesize_hero_ponderosa_pine,
)

__all__ = [
    "CreekbankPatchResult",
    "MeshAsset",
    "MeshInstance",
    "PBRMaterialSpec",
    "PineKitResult",
    "build_granite_asset",
    "build_vdb_trunk_and_crown_pine",
    "count_open_boundary_edges",
    "load_glb_kit",
    "synthesize_gate1_creekbank_patch",
    "synthesize_hero_ponderosa_pine",
    "write_glb",
]
