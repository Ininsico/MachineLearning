"""Pluggable model layer for the live try-on pipeline.

The pipeline is assembled from these pieces, in order:

``segmenter``  -> ``PersonSegmenter``  finds the person mask and boxes,
``poser``      -> ``PoseEstimator``    finds the 17 COCO body keypoints,
``occlude``    -> ``BodyOccluder``     flattens the clothing being replaced,
``warp``       -> ``WarpEngine``       fits the garment onto the pose,
``blend``      -> ``Blender``          relights and composites it,
``garment`` / ``matting``              hold the garments and cut them out,
``registry``                           finds/downloads the weights.

Importing this package pulls in the dataclasses and the registry helpers only;
the heavy third-party backends are imported lazily by the classes that use them.
"""

from .blend import Blender
from .garment import Garment, GarmentLibrary, GarmentType
from .matting import MatteExtractor
from .poser import PoseEstimator, PoseResult
from .registry import ModelRegistry, backend_report
from .segmenter import PersonSegmenter, SegResult
from .warp import WarpEngine

__all__ = [
    "Blender",
    "Garment",
    "GarmentLibrary",
    "GarmentType",
    "MatteExtractor",
    "ModelRegistry",
    "PersonSegmenter",
    "PoseEstimator",
    "PoseResult",
    "SegResult",
    "WarpEngine",
    "backend_report",
]
