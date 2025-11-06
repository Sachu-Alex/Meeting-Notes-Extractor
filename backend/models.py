"""
Model loading and management for the Meeting Notes Extractor.

This module handles the loading and caching of all ML models used in the application,
including the Whisper model for speech-to-text and BART for summarization.
"""

import logging

# Try to import PyTorch and transformers, handle import errors gracefully
try:
    import torch
    from transformers import (
        pipeline,
        AutoModelForSpeechSeq2Seq,
        AutoProcessor,
        AutoModelForSeq2SeqLM,
        AutoTokenizer
    )
    PYTORCH_AVAILABLE = True
except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.warning(f"PyTorch/Transformers not available: {e}")
    logger.warning("Application will run in demo mode with mock functionality")
    PYTORCH_AVAILABLE = False
    torch = None

# Configure logging
logger = logging.getLogger(__name__)

# Global cache for loaded models
_models_cache = {}

def load_models():
    """
    Load and cache the speech-to-text and summarization models.
    
    Returns:
        dict: Dictionary containing the speech-to-text pipeline, 
              summarization model, and tokenizer
    """
    # Return cached models if available
    if _models_cache:
        return _models_cache
    
    logger.info("Loading models...")
    
    # Check if PyTorch is available
    if not PYTORCH_AVAILABLE:
        logger.warning("PyTorch not available, using alternative speech recognition")
        _models_cache.update({
            "stt": None,
            "summary_model": None,
            "summary_tokenizer": None,
            "device": "cpu",
            "torch_dtype": None,
            "mock_mode": False,  # Changed to False since we have alternative solution
            "alternative_mode": True
        })
        return _models_cache
    
    # Set up device configuration
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    try:
        # Load speech-to-text model (Whisper)
        stt_model_id = "openai/whisper-small"
        stt_pipe = pipeline(
            "automatic-speech-recognition",
            model=stt_model_id,
            device=device,
            torch_dtype=torch_dtype,
            max_new_tokens=128,
            chunk_length_s=30,
            batch_size=16,
        )
        
        # Load summarization model (BART)
        summary_model_id = "facebook/bart-large-cnn"
        summary_tokenizer = AutoTokenizer.from_pretrained(summary_model_id)
        summary_model = AutoModelForSeq2SeqLM.from_pretrained(
            summary_model_id,
            torch_dtype=torch_dtype,
        ).to(device)
        
        # Cache the loaded models
        _models_cache.update({
            "stt": stt_pipe,
            "summary_model": summary_model,
            "summary_tokenizer": summary_tokenizer,
            "device": device,
            "torch_dtype": torch_dtype,
            "mock_mode": False
        })
        
        return _models_cache
        
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        raise

def validate_models():
    """
    Validate that all required models can be loaded successfully.
    
    Returns:
        tuple: (bool, str) - (True, "") if successful, 
               (False, error_message) if failed
    """
    try:
        models = load_models()
        if models.get("alternative_mode", False):
            return True, "Using alternative speech recognition (Google API) - PyTorch not available"
        return True, ""
    except Exception as e:
        error_msg = f"Model loading failed: {str(e)}"
        logger.error(error_msg)
        return False, error_msg
