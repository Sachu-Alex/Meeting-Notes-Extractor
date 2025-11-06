# Meeting Notes and Action Item Extractor

A Streamlit application that converts meeting audio files into structured notes and action items using local Whisper and BART models for transcription and summarization.

## Features

- Upload audio files in various formats (MP3, WAV, MP4, etc.)
- Automatic audio processing and transcription
- Local processing using open-source models (no API keys required)
- Intelligent extraction of:
  - Meeting summary
  - Key discussion points
  - Action items
  - Important decisions
- Simple web interface for easy interaction
- Completely offline operation after initial setup

## Prerequisites

- Python 3.8+
- FFmpeg (for audio processing)
- At least 8GB RAM (16GB recommended)
- CUDA-capable GPU recommended for faster processing

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd meeting-notes-extractor
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # On Windows
   # OR
   source venv/bin/activate  # On macOS/Linux
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run main.py
   ```

2. The application will automatically open in your default web browser at `http://localhost:8501`

3. Use the interface to:
   - Upload an audio file (MP3, MP4, MPEG, M4A, WAV, or WebM format)
   - View the transcription in real-time
   - See the extracted meeting notes and action items

## First Run Notes

- The first time you run the application, it will download the required ML models
- This may take several minutes depending on your internet connection
- Subsequent runs will be much faster as the models are cached locally

## How It Works

1. **Audio Processing**: The uploaded audio is processed using Librosa
2. **Speech-to-Text**: Local Whisper model transcribes the audio to text
3. **Note Extraction**: BART model extracts structured notes from the transcript
4. **Display**: Results are displayed in an organized, easy-to-read format

## Project Structure

- `main.py`: Main application entry point
- `backend/`: Contains the core processing logic
  - `audio_processor.py`: Handles audio file processing and transcription
  - `note_extractor.py`: Extracts structured notes from transcripts
- `frontend/`: Contains the Streamlit UI components
  - `ui.py`: Main user interface implementation
- `requirements.txt`: Project dependencies
- `.env`: Environment variables (if needed)

## System Requirements

- Disk Space: ~2GB for models (automatically downloaded on first run)
- RAM: Minimum 8GB (16GB recommended)
- GPU: Not required but recommended for faster processing
- Internet connection required only for initial model download

## Troubleshooting

- **Memory Issues**: Try using smaller audio files or close other memory-intensive applications
- **First Run Delay**: The first run will take longer as it downloads the required models (~5-15 minutes depending on your internet connection)
- **Audio Processing**: Ensure your audio file is clear and not corrupted
- **Model Loading**: If the application gets stuck during model loading, try restarting it

## License

MIT
