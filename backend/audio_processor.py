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
    Transcribe audio file to text using available transcription methods.
    
    Intelligently selects transcription method based on available models:
    1. Whisper model (preferred) - local AI transcription
    2. Google Speech API (fallback) - cloud-based transcription  
    3. Mock mode (demo) - for testing without dependencies
    
    Args:
        audio_file: Streamlit uploaded file object with .getvalue() method
        models: Dictionary containing loaded models and processing configuration
        
    Returns:
        str: Transcribed text from the audio file
        
    Raises:
        ValueError: Invalid or empty audio file
        Exception: Transcription processing errors
    """
    # Route to appropriate transcription method based on available models
    if models.get("stt") is not None and not models.get("alternative_mode", False):
        logger.info("Using Whisper model for transcription")
        return _transcribe_with_whisper(audio_file, models)
    elif models.get("alternative_mode", False):
        logger.info("Using Google Speech Recognition API")
        return _transcribe_with_google(audio_file, models)
    elif models.get("mock_mode", False):
        logger.warning("Demo mode active - returning mock transcription")
        return "This is a demo transcription. Install PyTorch and transformers for full AI functionality."
    else:
        logger.error("No transcription method available")
        raise Exception("No transcription service configured. Check your installation.")

def _transcribe_with_whisper(audio_file, models):
    """
    Transcribe audio using local Whisper model with automatic cleanup.
    
    Handles temporary file creation, audio format conversion, 
    and automatic resource cleanup after processing.
    """
    if not audio_file or audio_file.getvalue() is None:
        logger.error("Invalid audio file provided")
        raise ValueError("Please provide a valid audio file")
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            tmp.write(audio_file.getvalue())
            tmp_path = tmp.name
            logger.info(f"Saved audio to temporary file: {tmp_path}")
        
        # Convert audio to Whisper-compatible format (16kHz, mono)
        try:
            audio = AudioSegment.from_file(tmp_path)
            audio = audio.set_frame_rate(16000).set_channels(1)  # Whisper optimized format
            wav_path = tmp_path.replace('.wav', '_converted.wav')
            audio.export(wav_path, format="wav")
            logger.info("Audio converted to 16kHz mono WAV")
        except Exception as e:
            logger.warning(f"Audio conversion failed, using original: {str(e)}")
            wav_path = tmp_path
        
        # Load audio data and run Whisper transcription
        audio_array, sample_rate = librosa.load(wav_path, sr=16000)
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
        # Cleanup temporary files to prevent storage accumulation
        try:
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
                logger.debug("Cleaned up temporary audio file")
            if 'wav_path' in locals() and wav_path != tmp_path and os.path.exists(wav_path):
                os.unlink(wav_path)
                logger.debug("Cleaned up converted audio file")
        except Exception as e:
            logger.error(f"Cleanup failed: {str(e)}")

def _transcribe_with_google(audio_file, models):
    """
    Transcribe audio using Google Speech Recognition API (cloud-based fallback).
    
    Provides reliable transcription when local AI models are unavailable.
    Requires internet connection for Google's cloud service.
    """
    if not audio_file or audio_file.getvalue() is None:
        logger.error("Invalid audio file provided")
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
