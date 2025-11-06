"""
Backend module for the Meeting Notes Extractor application.

This package contains all the backend logic including model loading,
audio processing, transcription, and note extraction.
"""

# Import key components for easier access
from .models import load_models, validate_models
from .audio_processor import transcribe_audio
from .note_extractor import extract_notes

__all__ = ['load_models', 'validate_models', 'transcribe_audio', 'extract_notes']
