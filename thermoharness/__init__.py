"""Inference-only RGB–thermal evaluation harness."""

from .schemas import HarnessConfig, SampleRecord, StepAction
from .vlm_client import MockVLMClient, OpenAIAsyncVLMClient
from .harness import ThermoHarness

__version__ = "0.2.0"
__all__ = [
    "HarnessConfig", "SampleRecord", "StepAction", "ThermoHarness",
    "OpenAIAsyncVLMClient", "MockVLMClient",
]
