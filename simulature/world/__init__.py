"""Engine-agnostic real-scale (1:1 m) world assembly, glTF 2.0 export, temporal dynamics & 6-view camera rigs."""
from simulature.world.cameras import CameraShot, compute_biome_six_views, sample_height_yup
from simulature.world.dynamics import TemporalFrameState, simulate_temporal_dynamics
from simulature.world.scene_assembler import assemble_and_render_biome_world, ensure_material_pack
from simulature.world.forest_ecosystem import (
    compute_unconstrained_ecosystem_cameras,
    export_forest_ecosystem_glb,
    render_forest_ecosystem_rt,
)
from simulature.world.fractured_cliff_scene import (
    FracturedCliffSceneResult,
    compute_fractured_cliff_cameras,
    export_fractured_cliff_glb,
    render_fractured_cliff_rt,
    simulate_fractured_cliff_scene,
)
from simulature.world.ground_contact_scene import (
    GroundContactPlotResult,
    compute_ground_contact_cameras,
    export_ground_contact_glb,
    render_ground_contact_rt,
    simulate_ground_contact_plot,
)
from simulature.world.gltf_io import (
    WORLD_LIGHTS,
    MeshBuilder,
    WorldLightPreset,
    compute_smooth_normals,
    find_engine_exe,
    lin_to_srgb_u8,
    png_bytes_from_img,
    register_pbr_material,
    register_triplet_pack,
    run_world_rt_shots,
    save_multiview_sheet,
    write_glb,
)

__all__ = [
    "CameraShot",
    "compute_biome_six_views",
    "sample_height_yup",
    "TemporalFrameState",
    "simulate_temporal_dynamics",
    "assemble_and_render_biome_world",
    "ensure_material_pack",
    "compute_unconstrained_ecosystem_cameras",
    "export_forest_ecosystem_glb",
    "render_forest_ecosystem_rt",
    "FracturedCliffSceneResult",
    "compute_fractured_cliff_cameras",
    "export_fractured_cliff_glb",
    "render_fractured_cliff_rt",
    "simulate_fractured_cliff_scene",
    "GroundContactPlotResult",
    "compute_ground_contact_cameras",
    "export_ground_contact_glb",
    "render_ground_contact_rt",
    "simulate_ground_contact_plot",
    "WORLD_LIGHTS",
    "WorldLightPreset",
    "MeshBuilder",
    "compute_smooth_normals",
    "find_engine_exe",
    "lin_to_srgb_u8",
    "png_bytes_from_img",
    "register_pbr_material",
    "register_triplet_pack",
    "run_world_rt_shots",
    "save_multiview_sheet",
    "write_glb",
]
