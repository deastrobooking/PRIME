"""PRIME: Performance Regression and IR Measurement Engine."""

from .analysis import CaptureDiff, compare_captures
from .errors import PrimeObsError
from .mlir import extract_mlir_capture, extract_mlir_facts
from .models import SCHEMA_VERSION, Capture, CaptureMetadata, LayoutFact, Metric

__version__ = "0.1.0"

__all__ = [
    "Capture",
    "CaptureDiff",
    "CaptureMetadata",
    "LayoutFact",
    "Metric",
    "PrimeObsError",
    "SCHEMA_VERSION",
    "__version__",
    "compare_captures",
    "extract_mlir_capture",
    "extract_mlir_facts",
]
