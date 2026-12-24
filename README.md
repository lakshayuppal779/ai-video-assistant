# 🎬 AI Video Assistant

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lakshay-ai-video-assistant.streamlit.app/)

Meeting and video intelligence. Give it a YouTube URL or a local recording and get a title, summary, action items, key decisions, open questions and a chat that answers from the transcript.

🔗 **Live Demo:** [lakshay-ai-video-assistant.streamlit.app](https://lakshay-ai-video-assistant.streamlit.app/)

## Features

- **Transcription** of YouTube videos and local files
- **Summary and title** generated from the transcript
- **Insights:** action items, key decisions and open questions
- **RAG chat** that answers only from the current transcript
- **Permanent history** with search, reopen and delete
- **Live progress view** while the pipeline runs
- **Web app and command line** interfaces

## How it works

```
Source → Audio processing → Transcription → Title, summary, insights → Vector index → Chat
```

For chat, the transcript is split into 500-character chunks (50 overlap), embedded with `all-MiniLM-L6-v2` on the CPU and stored in Chroma. The 4 most relevant chunks are passed to Gemini with your question.

## Tech stack

Streamlit, LangChain, Google Gemini, Chroma, HuggingFace embeddings and SQLite.

## Project structure

```
.
├── app.py                  # Streamlit web app
├── main.py                 # Command-line version
├── history.py              # SQLite session history
├── core/
│   ├── transcriber.py
│   ├── summarizer.py
│   ├── extractor.py
│   ├── rag_engine.py
│   └── vector_store.py
├── utils/
│   └── audio_processor.py
└── .env                    # API keys (not committed)
```

## Setup

1. Clone the repository and open its folder.

2. Create a virtual environment.

   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # Linux / macOS
   ```

3. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root.

   ```
   GOOGLE_API_KEY=your_key_here
   ```

   Add any other keys your transcription service needs.

## Usage

Web app:

```bash
streamlit run app.py
```

Open `http://localhost:8501`, paste a URL or file path in the sidebar and press **Analyse**.

Command line:

```bash
python main.py
```

## Data and privacy

- History, including full transcripts and chats, is saved in `history.db`.
- Search indexes are saved in `vector_db/`. Deleting a session does not remove its index.
- Transcript text is sent to Google Gemini for processing.

Add these to `.gitignore`:

```
.env
venv/
__pycache__/
history.db
vector_db/
```

## Author

Lakshay Uppal, M.Tech CSE, IIT Mandi