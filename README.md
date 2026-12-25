# Bilingual AI Voice Assistant (Tamil–English)

A voice assistant that understands **Tamil and English** commands, built with Python and machine learning for **Windows 11** (CPU only, no GPU needed).

It uses its own trained intent classifier to decide what you want, runs the action on your computer, and replies in text and speech.

> **Status:** Work in progress (final year project)

## Features

- Voice and text input
- Tamil and English support
- Date and time, safe maths, volume control and alarms
- Opens apps and websites from a fixed allow-list, plus YouTube search
- Gemini fallback for general questions
- Spoken replies and a Streamlit chat interface

## How it works

```text
Voice / Text → faster-whisper (voice only) → Intent classifier + keyword rules
             → Python action or Gemini → Edge TTS → Reply
```

Speech recognition and intent classification run locally. **Gemini and Edge TTS need an internet connection.**

## Model

| Item | Details |
|---|---|
| Dataset | [Amazon MASSIVE](https://github.com/alexa/massive), `ta-IN` and `en-US`, 33,042 records, 60 intents |
| Features | Character TF-IDF, 2–5 n-grams |
| Classifier | LinearSVC (C = 1.0) |
| Validation accuracy | 84.09% |
| Test accuracy | 83.05% |
| Macro F1 (test) | 0.8031 |
| Unknown intent threshold | 0.2 |

These figures measure the intent classifier only, not the full voice pipeline.

## Tech stack

Python 3.12, scikit-learn, faster-whisper (`small`, `int8`), Edge TTS, Streamlit, Gemini API.

PyTorch is avoided because Windows Smart App Control blocked its DLLs on the development machine.

## Project structure

```text
├── App.py              # Streamlit app
├── src/
│   ├── intent.py           # Intent prediction
│   ├── responder.py        # Command handling
│   ├── speech_to_text.py
│   ├── text_to_speech.py
│   └── voice_assistant.py  # Terminal voice assistant
├── models/             # final_model.pkl, final_vectorizer.pkl
├── dataset/            # Download scripts and prepared CSV files
├── notebooks/          # Data preparation, training and analysis
├── requirements.txt
└── README.md
```

## Setup

```powershell
git clone https://github.com/Abdulkalam16/bilingual-ai-voice-assistant.git
cd bilingual-ai-voice-assistant
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project folder (never commit it):

```text
GEMINI_API_KEY=your_key_here
```

The Whisper model (about 484 MB) downloads on the first run.

## Run

```powershell
streamlit run App.py
```

Terminal voice mode:

```powershell
python -m src.voice_assistant
```

Optional, to download the raw dataset again:

```powershell
python dataset/download_raw.py
```

## Example commands

- `What time is it?`
- `open notepad`
- `set volume to 30`
- `set alarm in 5 minutes`
- `play Tamil songs on youtube`

## Known limitations

- Some app launching, volume, YouTube search and Tamil voice commands still need testing.
- Very short greetings may be detected as the wrong language.
- Voice recording length is fixed at 5 seconds in terminal mode.

## Roadmap (planned, not yet built)

- [ ] Offline PDF Q&A (RAG) with file name and page citations: PyMuPDF, fastembed, NumPy, Ollama
- [ ] Confirmation step before critical actions
- [ ] Gmail, Calendar and Telegram automation with n8n
- [ ] Habit memory with SQLite
- [ ] Dashboard with intent scores and latency
- [ ] LinearSVC vs DistilBERT / IndicBERT comparison

## Credits

Dataset: MASSIVE by Amazon Science, licensed under CC BY 4.0.
