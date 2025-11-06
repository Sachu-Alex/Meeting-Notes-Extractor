# Meeting Notes Extractor - Project Structure Visualization

## File Tree Structure

```
📁 MEETING-NOTES-EXTRACTOR/
├── 📄 main.py                    # 🚀 Application entry point
├── 📄 requirements.txt           # 📦 Python dependencies
├── 📄 README.md                 # 📖 Project documentation
├── 📄 PROJECT_DOCUMENTATION.md  # 📚 Comprehensive guide
├── 📄 .env                      # ⚙️ Environment configuration
│
├── 📁 backend/                   # 🧠 AI Processing Core
│   ├── 📄 __init__.py           # 🔗 Module exports
│   ├── 📄 models.py             # 🤖 ML model management
│   ├── 📄 audio_processor.py    # 🎵 Audio transcription
│   └── 📄 note_extractor.py     # 📝 Note extraction
│
└── 📁 frontend/                  # 🖥️ User Interface
    ├── 📄 __init__.py           # 🔗 UI module exports
    └── 📄 ui.py                 # 🎨 Streamlit interface
```

## Component Interaction Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                     MEETING NOTES EXTRACTOR                     │
│                         Architecture                            │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────┐
│     main.py     │ ◄─── Entry Point & Orchestration
│   🚀 Startup    │
└─────┬───────────┘
      │
      ├─── Loads Environment (.env)
      ├─── Initializes Logging
      └─── Creates Backend Service Container
      │
      ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │    Backend      │    │   ML Pipeline   │
│   🖥️ Streamlit   │◄──►│   🧠 Python     │◄──►│   🤖 AI Models  │
│                 │    │                 │    │                 │
│ ┌─────────────┐ │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ │   ui.py     │ │    │ │__init__.py  │ │    │ │ Whisper STT │ │
│ │ • Upload    │ │    │ │• Exports    │ │    │ │ (Audio→Text)│ │
│ │ • Display   │ │    │ │• Interface  │ │    │ │             │ │
│ │ • Export    │ │    │ └─────────────┘ │    │ └─────────────┘ │
│ └─────────────┘ │    │                 │    │                 │
│                 │    │ ┌─────────────┐ │    │ ┌─────────────┐ │
│ ┌─────────────┐ │    │ │ models.py   │ │    │ │ BART Summary│ │
│ │__init__.py  │ │    │ │• Load Models│ │    │ │ (Text→Notes)│ │
│ │• UI Export  │ │    │ │• Validate   │ │    │ │             │ │
│ └─────────────┘ │    │ │• Cache      │ │    │ └─────────────┘ │
└─────────────────┘    │ └─────────────┘ │    │                 │
                       │                 │    │ ┌─────────────┐ │
                       │ ┌─────────────┐ │    │ │Google Speech│ │
                       │ │audio_proc.py│ │    │ │   (Fallback)│ │
                       │ │• Transcribe │ │    │ │             │ │
                       │ │• Process    │ │    │ └─────────────┘ │
                       │ │• Cleanup    │ │    └─────────────────┘
                       │ └─────────────┘ │
                       │                 │
                       │ ┌─────────────┐ │
                       │ │note_extract │ │
                       │ │• Summarize  │ │
                       │ │• Extract    │ │
                       │ │• Structure  │ │
                       │ └─────────────┘ │
                       └─────────────────┘
```

## Data Flow Architecture

```
🎤 Audio Input
      │
      ▼
📁 File Upload (frontend/ui.py)
      │
      ▼ 
⚡ Backend Processing
      │
      ├─── 🔍 Validation & Format Check
      │
      ├─── 🎵 Audio Preprocessing
      │    └── backend/audio_processor.py
      │
      ├─── 🤖 Model Loading
      │    └── backend/models.py
      │         ├── Whisper (STT)
      │         ├── BART (Summarization)
      │         └── Fallback Systems
      │
      ▼
🔄 Processing Pipeline
      │
      ├─── 📝 Speech-to-Text
      │    ├── Whisper Model (Primary)
      │    └── Google API (Fallback)
      │
      ├─── 📋 Text Summarization
      │    ├── BART Model (AI)
      │    └── Rule-based (Fallback)
      │
      └─── ✅ Action Item Extraction
           └── backend/note_extractor.py
      │
      ▼
📊 Structured Output
      │
      ├─── Meeting Summary
      ├─── Action Items
      ├─── Assignees
      └─── Deadlines
      │
      ▼
🖥️ Display Results (frontend/ui.py)
      │
      └─── 💾 Export (JSON)
```

## Module Dependencies

```
main.py
├── imports backend/__init__.py
│   ├── models.py
│   ├── audio_processor.py
│   └── note_extractor.py
│
├── imports frontend/__init__.py
│   └── ui.py
│
├── loads .env configuration
└── configures logging

backend/models.py
├── torch (PyTorch)
├── transformers (HuggingFace)
└── handles ImportError gracefully

backend/audio_processor.py
├── librosa
├── pydub
├── speech_recognition
└── tempfile management

backend/note_extractor.py
├── uses models from models.py
└── implements rule-based fallbacks

frontend/ui.py
├── streamlit
├── uses backend services
└── handles user interactions
```

## Configuration Architecture

```
.env File Configuration
├── 🌐 HOST=0.0.0.0
├── 🔌 PORT=8000
├── 🐛 DEBUG=True
├── 📦 MAX_UPLOAD_SIZE=104857600 (100MB)
└── 🎵 ALLOWED_AUDIO_TYPES=audio/mpeg,audio/wav,audio/ogg,audio/webm,audio/mp4,audio/x-m4a,audio/mp3

Model Configuration
├── 🎤 Whisper: openai/whisper-small
├── 📝 BART: facebook/bart-large-cnn
├── 💾 Model Caching: Automatic
└── 🔄 Fallback: Google Speech API

Processing Modes
├── 🤖 Full AI Mode (PyTorch + Transformers)
├── 🌐 Alternative Mode (Google API)
├── 🧪 Mock Mode (Demo/Testing)
└── 📏 Rule-based Fallback
```

## Key Features by Component

### 🚀 main.py
- Application orchestration
- Service container pattern
- Error handling & logging
- Environment configuration

### 🧠 backend/
- **models.py**: AI model lifecycle management
- **audio_processor.py**: Multi-format audio processing
- **note_extractor.py**: Intelligent text analysis
- **__init__.py**: Clean module interface

### 🖥️ frontend/
- **ui.py**: Complete Streamlit interface
- **__init__.py**: UI component exports

### ⚙️ .env
- Server configuration
- Upload limitations  
- Audio format support
- Debug settings

This structure provides a clean separation of concerns with modular components that can be easily maintained and extended.