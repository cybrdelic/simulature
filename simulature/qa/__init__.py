"""Quantitative Spatial, Geometric & Tile-Diff Visual QA Suite for Simulature."""
from simulature.qa.spatial_audit import (
    analyze_terrain_sharp_edges,
    audit_mesh_uv_stretch,
    audit_repetition_and_clustering,
    compare_render_vs_reference_tiles,
    render_samg_spatial_audit_sheet,
    run_full_spatial_audit,
    scan_50cm_coverage_grid,
)

__all__ = [
    "scan_50cm_coverage_grid",
    "analyze_terrain_sharp_edges",
    "audit_mesh_uv_stretch",
    "audit_repetition_and_clustering",
    "compare_render_vs_reference_tiles",
    "render_samg_spatial_audit_sheet",
    "run_full_spatial_audit",
]
