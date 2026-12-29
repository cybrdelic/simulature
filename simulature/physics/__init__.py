"""First-Principles GPU/Numba Physics Core & Feature-Preserving Sharp Mesh Extraction for Simulature.

Implements Simulature's core architecture (ZERO OpenVDB melting, ZERO manual Blender kitbashing):
  - `dual_contour`: GPU QEF Dual Contouring (Ju et al., SIGGRAPH 2002) + sharp dihedral crease splitting
  - `stratigraphic_cliff`: 3D volumetric stratified sandstone differential erosion, conjugate jointing,
    physical block detachment & 3D Cathedral Mesa / Twin-Pinnacle Sentinel Butte extraction
  - `dem_river_stones`: Bloore-Domokos curvature-flow abrasion PDE + Fuller-Thompson PBD river cobble settling
  - `continuum_bark`: GPU Xia-Hutchinson bonded-cambium shear-lag phase-field + Cahn-Hilliard bark PDE
    & first-principles stratigraphic differential-erosion sandstone PBR
  - `emergent_tree`: Multi-year Borchert-Honda 17-ray Beer-Lambert emergent tree morphogenesis +
    Shinozaki Pipe Model + displaced fluted fibrous cambium extraction
"""
from simulature.physics.dual_contour import DualContourMesh, extract_dual_contour_mesh
from simulature.physics.stratigraphic_cliff import (
    DetachedBlockRecord,
    build_3d_cathedral_mesa,
    build_3d_sentinel_butte,
    build_fractured_talus_block,
    build_sedimentary_bedrock_shelf,
    build_wingate_cliff_massif,
)
from simulature.physics.dem_river_stones import (
    build_abraded_river_stone_mesh,
    settle_river_cobbles_pbd,
)
from simulature.physics.continuum_bark import (
    synth_continuum_juniper_bark_pbr,
    synth_stratigraphic_sandstone_pbr,
)
from simulature.physics.emergent_tree import (
    UTAH_JUNIPER_GENOME,
    build_emergent_desert_sagebrush_pair,
    build_emergent_utah_juniper,
    build_sculpted_driftwood_log,
    grow_emergent_tree,
)

__all__ = [
    "DualContourMesh",
    "extract_dual_contour_mesh",
    "DetachedBlockRecord",
    "build_wingate_cliff_massif",
    "build_sedimentary_bedrock_shelf",
    "build_fractured_talus_block",
    "build_3d_cathedral_mesa",
    "build_3d_sentinel_butte",
    "build_abraded_river_stone_mesh",
    "settle_river_cobbles_pbd",
    "synth_continuum_juniper_bark_pbr",
    "synth_stratigraphic_sandstone_pbr",
    "UTAH_JUNIPER_GENOME",
    "grow_emergent_tree",
    "build_emergent_utah_juniper",
    "build_emergent_desert_sagebrush_pair",
    "build_sculpted_driftwood_log",
]
