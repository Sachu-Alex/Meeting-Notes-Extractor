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

# Create a backend module-like object to pass to the frontend
class Backend:
    """Backend service container for the application."""
    
    @staticmethod
    def load_models():
        """Load and cache the ML models."""
        return load_models()
    
    @staticmethod
    def validate_models():
        """Validate that all required models can be loaded."""
        return validate_models()
    
    @staticmethod
    def transcribe_audio(audio_file, models):
        """Transcribe the provided audio file."""
        from backend.audio_processor import transcribe_audio as _transcribe
        return _transcribe(audio_file, models)
    
    @staticmethod
    def extract_notes(transcript, models):
        """Extract notes from the transcript."""
        from backend.note_extractor import extract_notes as _extract
        return _extract(transcript, models)

def main():
    """Main function to run the application."""
    try:
        # Load environment variables
        load_dotenv()
        
        # Initialize backend
        backend = Backend()
        
        # Display the UI
        display_ui(backend)
        
    except Exception as e:
        logger.error(f"Application error: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    # Entry point of the application
    main()
