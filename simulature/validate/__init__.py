"""Quantitative material & first-principles physical realism validation gates."""
from simulature.validate.verify import audit, intersections, check_angles, luma_stats
from simulature.validate.realism_gate import RealismAuditReport, audit_surface_realism

__all__ = ["audit", "intersections", "check_angles", "luma_stats", "RealismAuditReport", "audit_surface_realism"]
