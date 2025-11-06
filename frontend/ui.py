"""
Streamlit UI components for the Meeting Notes Extractor.

This module contains all the user interface elements and their interactions.
"""

import streamlit as st
from typing import Dict, Any

def display_ui(backend):
    """
    Main UI rendering function that sets up the Streamlit interface.
    
    Args:
        backend: Backend module containing all the business logic functions
    """
    # Configure page settings
    st.set_page_config(
        page_title="Meeting Notes Extractor", 
        layout="centered",
        page_icon="🎙️"
    )
    
    # Display header and description
    st.title("🎙️ Meeting Notes & Action Item Extractor (Local)")
    
    # Initialize session state for UI state management
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    
    # Validate models at startup
    with st.spinner("Loading models (this may take a few minutes on first run)..."):
        try:
            is_valid, error_msg = backend.validate_models()
            if not is_valid:
                st.error(f"❌ Failed to load models. Please check the logs.\n\nError: {error_msg}")
                st.stop()
        except Exception as e:
            st.error(f"❌ An error occurred while loading models: {str(e)}")
            st.stop()
    
    # Display info message about local models
    st.info("ℹ️ This version uses local models. The first run may take a while to download the models.")
    st.markdown("Upload a meeting audio file below. We'll transcribe it and extract key notes and tasks.")
    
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
    Handle audio file processing and display results.
    
    Args:
        audio_file: Uploaded audio file
        backend: Backend module with processing functions
    """
    with st.spinner("Transcribing with Whisper..."):
        try:
            # Load models
            models = backend.load_models()
            
            # Transcribe audio
            transcript_text = backend.transcribe_audio(audio_file, models)
            st.success("✅ Transcription Complete")
            
            # Display transcription
            st.subheader("📝 Transcript")
            st.text_area("Transcription", transcript_text, height=200, key="transcript_area")

            # Extract notes
            with st.spinner("Extracting Meeting Summary and Action Items..."):
                try:
                    notes = backend.extract_notes(transcript_text, models)
                    display_notes(notes)
                    st.session_state.processed = True
                    
                except Exception as e:
                    st.error(f"❌ Error during extraction: {str(e)}")
                    st.stop()
                    
        except Exception as e:
            st.error(f"❌ Error during transcription: {str(e)}")
            st.stop()

def display_notes(notes: Dict[str, Any]):
    """
    Display the extracted notes in a user-friendly format.
    
    Args:
        notes: Dictionary containing meeting summary and action items
    """
    st.success("✅ Extraction Complete")
    
    # Display meeting summary
    st.subheader("📋 Meeting Summary")
    st.markdown(notes.get("summary", "No summary available."))
    
    # Display action items
    st.subheader("✅ Action Items")
    action_items = notes.get("action_items", [])
    
    if action_items:
        for item in action_items:
            with st.expander(f"{item.get('task', 'Untitled Task')}"):
                st.markdown(f"**Assignee:** {item.get('assignee', 'Unassigned')}")
                if item.get('deadline'):
                    st.markdown(f"**Deadline:** {item['deadline']}")
    else:
        st.info("No action items identified in the transcript.")
    
    # Add download button for notes
    st.download_button(
        "💾 Download Notes",
        notes_to_json(notes),
        file_name="meeting_notes.json",
        mime="application/json"
    )

def notes_to_json(notes: Dict[str, Any]) -> str:
    """
    Convert notes dictionary to formatted JSON string.
    
    Args:
        notes: Dictionary containing notes data
        
    Returns:
        str: Formatted JSON string
    """
    import json
    return json.dumps(notes, indent=2, ensure_ascii=False)
