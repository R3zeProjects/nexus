"""Commercial-safe procedural & tensor-field media modes: image-generator, video-generator, and sound-generator."""
from .diffusion import apply_3d_lighting_and_groups, diffuse_tensor, encode_depth_png, mat3_trs, smin_poly
from .image_gen import ImageGenerator, execute_layer
from .math_core import (
    TensorCanvas,
    cubic_bezier_points,
    ease_value,
    encode_apng,
    encode_avi_uncompressed,
    encode_png,
    encode_wav_pcm16,
    fbm2d,
    parse_color,
    spring_step,
    star_polygon_points,
)
from .runner import MediaRunner, media_tools
from .sound_gen import SoundGenerator, note_to_hz
from .video_gen import VideoGenerator

__all__ = [
    "ImageGenerator",
    "MediaRunner",
    "SoundGenerator",
    "TensorCanvas",
    "VideoGenerator",
    "apply_3d_lighting_and_groups",
    "diffuse_tensor",
    "encode_depth_png",
    "mat3_trs",
    "smin_poly",
    "cubic_bezier_points",
    "ease_value",
    "encode_apng",
    "encode_avi_uncompressed",
    "encode_png",
    "encode_wav_pcm16",
    "execute_layer",
    "fbm2d",
    "media_tools",
    "note_to_hz",
    "parse_color",
    "spring_step",
    "star_polygon_points",
]
