"""
Voice Transformer RVC - Transform your voice using Retrieval-based Voice Conversion.

This package provides utilities for:
- Training custom RVC voice models
- Converting audio files to a target voice
- Real-time voice conversion from microphone input
"""

from .converter import VoiceConverter
from .trainer import VoiceTrainer
from .realtime import RealtimeConverter

__version__ = "0.1.0"
__all__ = ["VoiceConverter", "VoiceTrainer", "RealtimeConverter"]
