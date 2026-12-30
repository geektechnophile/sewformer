"""Synthetic dataset & simulation bridge (Module 2)."""
from .generate import (build_dataset, generate_sample, pattern_meshes,
                       render_image, sample_body_measurements, sample_camera,
                       sample_point_cloud)

__all__ = ["build_dataset", "generate_sample", "pattern_meshes", "render_image",
           "sample_body_measurements", "sample_camera", "sample_point_cloud"]
