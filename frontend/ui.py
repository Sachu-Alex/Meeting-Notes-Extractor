"""
Streamlit UI components for the Meeting Notes Extractor.

This module contains all the user interface elements and their interactions.
"""

import streamlit as st
from typing import Dict, Any

def display_ui(backend):
    """
    Render the main Streamlit user interface.
    
    Creates a clean, intuitive interface for audio upload, processing,
    and results display with real-time status updates.
    
    Args:
        backend: Backend service container with processing methods
    """
    # Configure Streamlit page layout and appearance
    st.set_page_config(
        page_title="Meeting Notes Extractor", 
        layout="centered",
        page_icon="🎙️"
    )
    
    st.title("🎙️ Meeting Notes & Action Item Extractor")
    
    # Initialize session state for processing workflow
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    
    # Model validation with user feedback
    with st.spinner("Initializing AI models (first run downloads may take several minutes)..."):
        try:
            is_valid, error_msg = backend.validate_models()
            if not is_valid:
                st.error(f"❌ Model loading failed: {error_msg}")
                st.stop()
        except Exception as e:
            st.error(f"❌ Initialization error: {str(e)}")
            st.stop()
    
    # User guidance and information
    st.info("ℹ️ This application uses local AI models for privacy and performance.")
    st.markdown("**Upload an audio file** → **Get automatic transcription** → **Extract meeting notes & action items**")
    
    # File uploader component
    audio_file = st.file_uploader(
        "Upload meeting audio", 
        type=["mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"],
        help="Supported formats: MP3, MP4, MPEG, M4A, WAV, WebM"
    )
    
    # Process the uploaded file
    if audio_file is not None and not st.session_state.processed:
        process_audio(audio_file, backend)
    
    # Add a button to process a new file
    if st.session_state.processed:
        if st.button("🔄 Process another file"):
            st.session_state.processed = False
            st.rerun()

def process_audio(audio_file, backend):
    """
    Process uploaded audio file through the complete pipeline.
    
    Handles transcription, note extraction, and result display
    with comprehensive error handling and user feedback.
    
    Args:
        audio_file: Streamlit uploaded file object
        backend: Backend service container
    """
    # Step 1: Audio transcription
    with st.spinner("🎵 Transcribing audio to text..."):
        try:
            models = backend.load_models()
            transcript_text = backend.transcribe_audio(audio_file, models)
            st.success("✅ Transcription completed")
            
            # Display transcript for user review
            st.subheader("📝 Transcript")
            st.text_area("Full transcript", transcript_text, height=200, key="transcript_area")

            # Step 2: Note extraction and summarization
            with st.spinner("🧠 Extracting meeting insights..."):
                try:
                    notes = backend.extract_notes(transcript_text, models)
                    display_notes(notes)
                    st.session_state.processed = True
                    
                except Exception as e:
                    st.error(f"❌ Note extraction failed: {str(e)}")
                    st.stop()
                    
        except Exception as e:
            st.error(f"❌ Transcription failed: {str(e)}")
            st.stop()

def display_notes(notes: Dict[str, Any]):
    """
    Present extracted meeting insights in an organized, readable format.
    
    Creates expandable sections for summary and action items with
    download functionality for record keeping.
    
    Args:
        notes: Structured notes containing summary and action items
    """
    st.success("✅ Meeting analysis complete")
    
    # Meeting summary section
    st.subheader("📋 Meeting Summary")
    st.markdown(notes.get("summary", "No summary generated."))
    
    # Action items section with interactive display
    st.subheader("✅ Action Items")
    action_items = notes.get("action_items", [])
    
    if action_items:
        for i, item in enumerate(action_items, 1):
            with st.expander(f"Action #{i}: {item.get('task', 'Untitled Task')}"):
                st.markdown(f"**👤 Assignee:** {item.get('assignee', 'Unassigned')}")
                if item.get('deadline'):
                    st.markdown(f"**⏰ Deadline:** {item['deadline']}")
    else:
        st.info("ℹ️ No action items detected in this transcript.")
    
    # Export functionality for external use
    st.download_button(
        "💾 Download Meeting Notes (JSON)",
        notes_to_json(notes),
        file_name="meeting_notes.json",
        mime="application/json"
    )

def notes_to_json(notes: Dict[str, Any]) -> str:
    """
    Format meeting notes as pretty-printed JSON for export.
    
    Args:
        notes: Meeting notes dictionary with summary and action items
        
    Returns:
        str: Human-readable JSON formatted string
    """
    import json
    return json.dumps(notes, indent=2, ensure_ascii=False)
