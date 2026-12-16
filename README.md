# 🧠 MindTube AI: YouTube Video &rarr; Structured Notes & AI Chat Assistant

🚀 **Live Demo:** [Launch MindTube AI](https://mindtube-ai-9h5gyqxytjzf82gjviotol.streamlit.app/)

MindTube AI is a Generative AI application that transforms any educational or informational YouTube video into comprehensive, beautifully structured study notes, provides an intelligent RAG-grounded conversational AI tutor scoped to the video, generates interactive knowledge-check quizzes (MCQs), and allows seamless exporting to PDF, DOCX (Word), and TXT formats.

------

## 🌟 Key Features

1. **Intelligent Transcript Extraction**:
   - Primary: Fast caption retrieval via `youtube-transcript-api` (supporting human & auto-generated tracks).
   - Fallback: Direct audio extraction via `yt-dlp` + transcription via Groq's high-speed Whisper endpoint (`whisper-large-v3`).
2. **Structured Study Notes Generator**:
   - Synthesizes video content using Groq's **Llama 3.3 70B** (`llama-3.3-70b-versatile`).
   - Generates executive summaries, core mental models, chronological in-depth notes with time markers, jargon glossary table, and actionable takeaways.
3. **Conversational Video AI Tutor (RAG)**:
   - Chunked transcript indexed in a local **FAISS** vector store using `sentence-transformers/all-MiniLM-L6-v2`.
   - Conversational chat powered by Groq LLM with context grounding and timestamp citations.
   - Quick-action prompts for instant simplifications, key examples, or limitations.
4. **Interactive Quiz & Knowledge Check**:
   - Generates 5 rigorous Multiple-Choice Questions (MCQs) strictly grounded in the video transcript.
   - Interactive quiz interface with radio selections, instant grading, celebratory feedback, and detailed answer explanations.
5. **Multi-Format Export Center**:
   - 📄 **PDF** (Styled header, section dividers, clean typography via `fpdf2`).
   - 📝 **DOCX** (Microsoft Word document with formatted headings, bold keywords, and styled glossary tables via `python-docx`).
   - 📋 **Plain Text** (.txt formatted for notes apps and quick sharing).

---

## 🛠️ Tech Stack

- **Frontend & UI**: [Streamlit](https://streamlit.io/)
- **LLM & Transcription Provider**: [Groq API](https://groq.com/)
  - Structured Notes: `llama-3.3-70b-versatile` (with automated fallback)
  - Chat & Quiz: `openai/gpt-oss-120b` / `llama-3.3-70b-versatile`
  - Audio Transcription: `whisper-large-v3`
- **Embeddings & Vector Search**: `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` (Free, zero-cost, local execution)
- **Document Exporting**: `python-docx` & `fpdf2`

---

## 📁 Project Structure

```
MIndTube AI/
├── app.py                 # Streamlit application UI and orchestration
├── transcript.py          # YouTube ID extraction, metadata & transcript handling (with Whisper fallback)
├── notes_generator.py     # Transcript chunking & Groq structured note generation
├── chat_engine.py         # FAISS vector store, RAG QA, and MCQ quiz generator
├── export.py              # PDF, Word (DOCX), and Plain Text document exporters
├── requirements.txt       # Python dependencies
├── .env.example           # Example environment file for GROQ_API_KEY
└── README.md              # Documentation and guide
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10 to 3.13 installed.

### 2. Clone / Open the Project Directory
```bash
cd "c:\Users\pc\OneDrive\Desktop\MIndTube AI"
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Your Free Groq API Key
1. Go to [https://console.groq.com/keys](https://console.groq.com/keys) and create a free account.
2. Click **Create API Key** and copy your key (`gsk_...`).
3. Create a `.env` file in the project root directory:
   ```bash
   cp .env.example .env
   ```
4. Open `.env` and set your key:
   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   ```
   *(Note: You can also enter or change your API key directly in the app's sidebar UI!)*

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```

---

## 💡 Usage Walkthrough

1. **Enter a YouTube Video URL**: Paste any YouTube link (e.g. 3Blue1Brown, Stanford CS lectures, TED Talks, Khan Academy) or click one of the preloaded sample buttons.
2. **Click "Process Video"**: MindTube AI will extract the transcript, index the content into FAISS, and generate detailed structured notes.
3. **Study & Review**:
   - Browse the **Structured Notes** tab and click **PDF**, **DOCX**, or **TXT** to download.
   - Switch to the **Video Chat Assistant** tab to ask specific questions or test concepts.
   - Switch to the **Interactive Quiz** tab and click **"Generate 5 MCQs"** to test your comprehension.
   - View the raw timestamps and search keywords in the **Full Transcript** tab.

---

## 🔒 Security & Privacy

- API keys are loaded via environment variables or session memory.
- No keys or personal data are hardcoded or shared.
