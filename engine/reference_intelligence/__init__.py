"""Reference Intelligence package for style/pacing/color/typography inspiration."""

from engine.reference_intelligence.analyzer import (
    SUPPORTED_REFERENCE_IMAGE_EXTENSIONS,
    scan_and_analyze_references,
)
from engine.reference_intelligence.models import (
    ProjectReferenceProfile,
    ReferenceItemAnalysis,
)

__all__ = [
    "SUPPORTED_REFERENCE_IMAGE_EXTENSIONS",
    "ProjectReferenceProfile",
    "ReferenceItemAnalysis",
    "scan_and_analyze_references",
]
