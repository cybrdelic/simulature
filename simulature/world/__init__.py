"""Engine-agnostic real-scale (1:1 m) world assembly, glTF 2.0 export & 6-view camera rigs."""
from simulature.world.cameras import CameraShot, compute_biome_six_views, sample_height_yup
from simulature.world.scene_assembler import assemble_and_render_biome_world, ensure_material_pack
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
    "assemble_and_render_biome_world",
    "ensure_material_pack",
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
