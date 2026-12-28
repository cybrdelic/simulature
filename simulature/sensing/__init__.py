"""Multi-modal physical & sensor synthesis (friction, stiffness, acoustics, LiDAR, 77GHz Radar, diurnal LWIR)."""
from simulature.sensing.multimodal import (
    ClassSensorPriors,
    SENSOR_PRIORS,
    save_multimodal_pack,
    simulate_lidar_multireturn_3d,
    simulate_radar_multipath_doppler_3d,
    simulate_radiative_lwir_3d,
    synthesize_contact_audio_wav,
    synthesize_modal_contact_audio_wav,
    synthesize_multimodal_fields,
    synthesize_urban_biome_av_groundtruth,
)

__all__ = [
    "ClassSensorPriors",
    "SENSOR_PRIORS",
    "save_multimodal_pack",
    "simulate_lidar_multireturn_3d",
    "simulate_radar_multipath_doppler_3d",
    "simulate_radiative_lwir_3d",
    "synthesize_contact_audio_wav",
    "synthesize_modal_contact_audio_wav",
    "synthesize_multimodal_fields",
    "synthesize_urban_biome_av_groundtruth",
]
