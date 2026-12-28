"""Quantitative material & first-principles physical realism validation gates."""
from simulature.validate.calibration import (
    EMPIRICAL_REFERENCE_BANDS,
    CalibrationReport,
    EmpiricalBand,
    cox_munk_mean_square_slope,
    srgb_to_linear_luma,
    validate_physical_calibration_bounds,
)
from simulature.validate.verify import audit, intersections, check_angles, luma_stats
from simulature.validate.realism_gate import (
    RealismAuditReport,
    audit_3d_lookdev_render,
    audit_groundcover_root_contacts,
    audit_material_name_routing,
    audit_mesh_geometry,
    audit_surface_realism,
    audit_terrain_pbr_physics,
    audit_world_glb_integrity,
    render_validation_scorecard,
)

__all__ = [
    "EMPIRICAL_REFERENCE_BANDS",
    "CalibrationReport",
    "EmpiricalBand",
    "cox_munk_mean_square_slope",
    "srgb_to_linear_luma",
    "validate_physical_calibration_bounds",
    "audit",
    "intersections",
    "check_angles",
    "luma_stats",
    "RealismAuditReport",
    "audit_3d_lookdev_render",
    "audit_groundcover_root_contacts",
    "audit_material_name_routing",
    "audit_mesh_geometry",
    "audit_surface_realism",
    "audit_terrain_pbr_physics",
    "audit_world_glb_integrity",
    "render_validation_scorecard",
]
