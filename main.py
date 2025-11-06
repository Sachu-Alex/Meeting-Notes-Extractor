"""
Main entry point for the Meeting Notes Extractor application.

This module initializes the application and connects the frontend UI
with the backend processing logic.
"""

import logging
from dotenv import load_dotenv

# Import backend and frontend modules
from backend import load_models, validate_models, transcribe_audio, extract_notes
from frontend import display_ui

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Backend:
    """
    Backend service container that provides a clean interface between 
    the frontend UI and backend processing modules.
    
    This class acts as a facade pattern, simplifying access to backend
    functionality and maintaining loose coupling between components.
    """
    
    @staticmethod
    def load_models():
        """Load and cache the ML models (Whisper, BART) for processing."""
        return load_models()
    
    @staticmethod
    def validate_models():
        """
        Validate that all required models can be loaded successfully.
        Returns (success_flag, error_message) tuple.
        """
        return validate_models()
    
    @staticmethod
    def transcribe_audio(audio_file, models):
        """
        Convert audio file to text using Whisper model or Google Speech API.
        Falls back gracefully if primary transcription method fails.
        """
        from backend.audio_processor import transcribe_audio as _transcribe
        return _transcribe(audio_file, models)
    
    @staticmethod
    def extract_notes(transcript, models):
        """
        Extract structured meeting summary and action items from transcript.
        Uses BART model for summarization and rule-based extraction for action items.
        """
        from backend.note_extractor import extract_notes as _extract
        return _extract(transcript, models)

def main():
    """
    Main application entry point.
    
    Initializes the application by:
    1. Loading environment variables from .env file
    2. Creating the backend service container
    3. Launching the Streamlit web interface
    """
    try:
        # Load environment configuration from .env file
        load_dotenv()
        
        # Initialize backend service container
        backend = Backend()
        
        # Launch the Streamlit web interface
        display_ui(backend)
        
    except Exception as e:
        logger.error(f"Application startup failed: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
