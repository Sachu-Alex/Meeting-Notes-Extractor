"""
Audio processing and transcription module.

This module handles all audio-related operations including file handling
and speech-to-text transcription using the Whisper model. It provides functionality
to process uploaded audio files, convert them to text using a local Whisper model,
and clean up temporary files after processing.
"""

import os
import tempfile
import logging
import librosa
import speech_recognition as sr
from pydub import AudioSegment

# Set up logging for this module
logger = logging.getLogger(__name__)

def transcribe_audio(audio_file, models):
    """
    Transcribe an audio file using Whisper model or Google Speech Recognition API as fallback.
    
    This function takes an audio file uploaded via Streamlit, saves it to a temporary location,
    processes it using the local Whisper model (if available) or Google's speech recognition 
    service as a fallback, and returns the transcribed text.
    
    Args:
        audio_file (UploadedFile): Audio file object uploaded via Streamlit's file_uploader.
                                 Should have a .getvalue() method that returns the file content.
        models (dict): Dictionary containing loaded ML models and configurations.
        
    Returns:
        str: The transcribed text from the audio file.
        
    Raises:
        ValueError: If the audio file is invalid, empty, or transcription returns no result.
        Exception: For any other errors during the transcription process, with a
                 descriptive error message.
    """
    # Check if we have a local Whisper model available
    if models.get("stt") is not None and not models.get("alternative_mode", False):
        logger.info("Using local Whisper model for transcription")
        return _transcribe_with_whisper(audio_file, models)
    elif models.get("alternative_mode", False):
        logger.info("Using Google Speech Recognition API for transcription")
        return _transcribe_with_google(audio_file, models)
    elif models.get("mock_mode", False):
        logger.warning("Running in demo mode - returning mock transcription")
        return "This is a demo transcription. In the full version, this would be the actual transcribed text from your audio file. The PyTorch installation needs to be fixed to enable real speech-to-text functionality."
    else:
        logger.error("No transcription method available")
        raise Exception("No transcription service available. Please check your configuration.")

def _transcribe_with_whisper(audio_file, models):
    """Transcribe audio using the local Whisper model."""
    if not audio_file or audio_file.getvalue() is None:
        logger.error("No audio file provided or file is empty")
        raise ValueError("Please provide a valid audio file")
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            tmp.write(audio_file.getvalue())
            tmp_path = tmp.name
            logger.info(f"Saved audio to temporary file: {tmp_path}")
        
        # Convert audio to the format expected by Whisper
        try:
            audio = AudioSegment.from_file(tmp_path)
            audio = audio.set_frame_rate(16000).set_channels(1)
            wav_path = tmp_path.replace('.wav', '_converted.wav')
            audio.export(wav_path, format="wav")
            logger.info(f"Converted audio to WAV format: {wav_path}")
        except Exception as e:
            logger.warning(f"Audio conversion failed, trying original file: {str(e)}")
            wav_path = tmp_path
        
        # Load audio for Whisper
        audio_array, sample_rate = librosa.load(wav_path, sr=16000)
        
        # Transcribe using Whisper
        stt_pipe = models["stt"]
        result = stt_pipe(audio_array)
        transcript = result["text"]
        
        if not transcript.strip():
            raise ValueError("Transcription returned empty result")
        
        logger.info("Successfully transcribed audio using Whisper")
        return transcript
        
    except Exception as e:
        logger.error(f"Whisper transcription error: {str(e)}", exc_info=True)
        # Fall back to Google API if Whisper fails
        logger.info("Falling back to Google Speech Recognition API")
        return _transcribe_with_google(audio_file, models)
        
    finally:
        # Clean up temporary files
        try:
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
                logger.info(f"Cleaned up temporary file: {tmp_path}")
            if 'wav_path' in locals() and wav_path != tmp_path and os.path.exists(wav_path):
                os.unlink(wav_path)
                logger.info(f"Cleaned up converted file: {wav_path}")
        except Exception as e:
            logger.error(f"Error cleaning up temporary files: {str(e)}")

def _transcribe_with_google(audio_file, models):
    """Transcribe audio using Google Speech Recognition API."""
    if not audio_file or audio_file.getvalue() is None:
        logger.error("No audio file provided or file is empty")
        raise ValueError("Please provide a valid audio file")
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            tmp.write(audio_file.getvalue())
            tmp_path = tmp.name
            logger.info(f"Saved audio to temporary file: {tmp_path}")
    except Exception as e:
        logger.error(f"Error saving temporary file: {str(e)}")
        raise Exception("Error processing the audio file. Please try again.")
    
    try:
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise ValueError("Temporary audio file is empty or missing")
        
        try:
            audio = AudioSegment.from_file(tmp_path)
            audio = audio.set_frame_rate(16000).set_channels(1)
            wav_path = tmp_path.replace('.wav', '_converted.wav')
            audio.export(wav_path, format="wav")
            logger.info(f"Converted audio to WAV format: {wav_path}")
        except Exception as e:
            logger.warning(f"Audio conversion failed, trying original file: {str(e)}")
            wav_path = tmp_path
        
        recognizer = sr.Recognizer()
        logger.info("Starting transcription using Google Speech Recognition...")
        
        try:
            with sr.AudioFile(wav_path) as source:
                recognizer.adjust_for_ambient_noise(source)
                audio_data = recognizer.record(source)
            
            transcript = recognizer.recognize_google(audio_data)
            
            if not transcript.strip():
                raise ValueError("Transcription returned empty result")
                
            logger.info("Successfully transcribed audio using Google Speech Recognition")
            return transcript
            
        except sr.UnknownValueError:
            logger.error("Google Speech Recognition could not understand the audio")
            raise Exception("Could not understand the audio. Please try with clearer speech.")
        except sr.RequestError as e:
            logger.error(f"Google Speech Recognition service error: {str(e)}")
            raise Exception("Speech recognition service is currently unavailable. Please try again later.")
        except Exception as transcribe_error:
            logger.error(f"Transcription error: {str(transcribe_error)}", exc_info=True)
            raise Exception(f"Error during transcription: {str(transcribe_error)}")
        
    except Exception as e:
        logger.error(f"Error in transcription: {str(e)}", exc_info=True)
        raise Exception(f"Failed to transcribe audio: {str(e)}")
        
    finally:
        try:
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
                logger.info(f"Cleaned up temporary file: {tmp_path}")
            if 'wav_path' in locals() and wav_path != tmp_path and os.path.exists(wav_path):
                os.unlink(wav_path)
                logger.info(f"Cleaned up converted file: {wav_path}")
        except Exception as e:
            logger.error(f"Error cleaning up temporary files: {str(e)}")
