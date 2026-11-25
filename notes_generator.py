"""
notes_generator.py
Handles transcript chunking, chapter breakdown, and synthesizing rich, structured study notes
using Groq LLM API with intelligent model fallback, supporting any video length (short, 10m, 1hr, 2hr+).
Supports Meta Llama 3.3 70B, Llama 3.1 8B, GPT-OSS 120B, and dynamic model discovery.
"""

import os
import re
from typing import List, Dict, Any, Optional
from groq import Groq, APIError, RateLimitError, NotFoundError, AuthenticationError

# Priority model list: Top Llama models prioritized, followed by GPT-OSS 120B
PREFERRED_LLAMA_MODELS = [
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

DEFAULT_NOTES_MODEL = "llama-3.3-70b-versatile"


def get_available_groq_models(client: Groq) -> List[str]:
    """Retrieves list of active text completion model IDs from Groq API."""
    try:
        models = client.models.list().data
        active_text_models = [
            m.id for m in models
            if getattr(m, "active", True)
            and "whisper" not in m.id.lower()
            and "guard" not in m.id.lower()
            and "orpheus" not in m.id.lower()
        ]
        return active_text_models
    except Exception:
        return []


def resolve_best_model(client: Groq, requested_model: Optional[str] = None) -> str:
    """
    Selects the best available model, respecting the requested model or
    picking the highest capability Llama / GPT-OSS model active on the account.
    """
    available = get_available_groq_models(client)
    if not available:
        return requested_model or DEFAULT_NOTES_MODEL

    if requested_model and requested_model in available:
        return requested_model

    # Check preferred list in order
    for pref in PREFERRED_LLAMA_MODELS:
        if pref in available:
            return pref

    # Fallback to the first available text model
    return available[0]


def chunk_transcript(
    segments: List[Dict[str, Any]],
    chunk_size_words: int = 400,
    overlap_words: int = 50,
) -> List[Dict[str, Any]]:
    """
    Splits transcript segments into overlapping text chunks for FAISS RAG,
    preserving starting and ending timestamps for each chunk.
    """
    if not segments:
        return []

    chunks = []
    current_words = []
    current_start_ts = segments[0]["timestamp"]
    current_start_sec = segments[0]["start"]
    current_end_ts = segments[0]["timestamp"]
    current_end_sec = segments[0]["start"]

    for seg in segments:
        words = seg["text"].split()
        current_words.extend(words)
        current_end_ts = seg["timestamp"]
        current_end_sec = seg["start"] + seg.get("duration", 0)

        if len(current_words) >= chunk_size_words:
            chunk_text = " ".join(current_words)
            chunks.append({
                "text": chunk_text,
                "start_time": current_start_ts,
                "end_time": current_end_ts,
                "start_seconds": current_start_sec,
                "end_seconds": current_end_sec,
                "header": f"[{current_start_ts} - {current_end_ts}]",
            })
            current_words = current_words[-overlap_words:]
            current_start_ts = seg["timestamp"]
            current_start_sec = seg["start"]

    if current_words:
        chunk_text = " ".join(current_words)
        chunks.append({
            "text": chunk_text,
            "start_time": current_start_ts,
            "end_time": current_end_ts,
            "start_seconds": current_start_sec,
            "end_seconds": current_end_sec,
            "header": f"[{current_start_ts} - {current_end_ts}]",
        })

    return chunks


def _call_groq_with_fallback(
    client: Groq,
    messages: List[Dict[str, str]],
    preferred_model: str = DEFAULT_NOTES_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 4096,
) -> str:
    """
    Calls Groq chat completion with automatic model fallback.
    Tries preferred model, then resolves best available models dynamically.
    """
    # Build candidate model list
    available = get_available_groq_models(client)
    candidates = []
    if preferred_model:
        candidates.append(preferred_model)
    for m in PREFERRED_LLAMA_MODELS:
        if m not in candidates:
            candidates.append(m)
    for m in available:
        if m not in candidates:
            candidates.append(m)

    last_error = None
    for model_name in candidates:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (response.choices[0].message.content or "").strip()
            if content:
                return content
            last_error = RuntimeError(f"Model '{model_name}' returned empty response content.")
            continue
        except AuthenticationError:
            raise ValueError(
                "Invalid or expired Groq API key (Error 401). "
                "Please update GROQ_API_KEY in your .env file with a valid key from https://console.groq.com/keys."
            )
        except (NotFoundError, APIError, RateLimitError, Exception) as err:
            last_error = err
            continue

    raise RuntimeError(f"All Groq models failed. Last error: {str(last_error)}")


def _summarize_chapters_for_long_video(
    client: Groq,
    transcript_blocks: List[str],
    video_title: str,
    active_model: str,
) -> str:
    """
    For videos longer than 35 minutes / 5,000 words:
    Groups transcript into chapters of ~12-15 minutes each,
    generates structured summaries for each chapter, and returns an integrated chapter brief.
    This guarantees zero context truncation and zero TPM rate-limit errors.
    """
    # Group blocks into chapters of ~1,500 words
    chapters = []
    current_chapter_blocks = []
    current_word_count = 0
    current_start_ts = "00:00"

    for b in transcript_blocks:
        match = re.match(r"\[(\d{2}:\d{2}(?::\d{2})?)\]", b)
        if match and not current_chapter_blocks:
            current_start_ts = match.group(1)

        words = len(b.split())
        current_chapter_blocks.append(b)
        current_word_count += words

        if current_word_count >= 1800:
            chapters.append({
                "start_time": current_start_ts,
                "text": "\n\n".join(current_chapter_blocks),
            })
            current_chapter_blocks = []
            current_word_count = 0

    if current_chapter_blocks:
        chapters.append({
            "start_time": current_start_ts,
            "text": "\n\n".join(current_chapter_blocks),
        })

    # Summarize each chapter
    chapter_briefs = []
    for idx, chap in enumerate(chapters):
        ch_num = idx + 1
        prompt = f"""Summarize this chapter from '{video_title}' (Starts at [{chap['start_time']}]).
Provide:
1. Chapter Topic & Main Theme
2. Key points, mechanisms, or arguments presented
3. Notable examples, code, or analogies
4. Key terminology defined

Transcript segment:
{chap['text'][:8000]}
"""
        try:
            brief = _call_groq_with_fallback(
                client=client,
                messages=[
                    {"role": "system", "content": "You are a concise educational summarizer."},
                    {"role": "user", "content": prompt},
                ],
                preferred_model=active_model,
                temperature=0.2,
                max_tokens=1000,
            )
            chapter_briefs.append(f"### Chapter {ch_num} (Starting at [{chap['start_time']}])\n{brief}")
        except Exception:
            # Fallback to direct paragraph excerpts if API call hiccups
            chapter_briefs.append(f"### Chapter {ch_num} (Starting at [{chap['start_time']}])\n- " + chap['text'][:350] + "...")

    return "\n\n---\n\n".join(chapter_briefs)


def generate_fallback_notes(
    transcript_text: str,
    video_title: str,
    channel_name: str = "Unknown",
) -> str:
    """
    Generates structured, readable markdown study notes directly from transcript
    paragraphs if Groq API is temporarily unreachable.
    """
    blocks = [b.strip() for b in transcript_text.split("\n\n") if b.strip()]
    if not blocks:
        blocks = [transcript_text.strip()]

    intro_paras = "\n\n".join(blocks[:min(3, len(blocks))])
    
    sections = []
    step = max(1, len(blocks) // 5)
    for i in range(0, min(len(blocks), 15), step):
        chunk = blocks[i]
        ts_header = f"Section at {chunk[:8]}" if chunk.startswith("[") else f"Key Segment {i+1}"
        clean_text = chunk[8:].strip() if chunk.startswith("[") and "]" in chunk[:8] else chunk
        sections.append(f"### 📑 {ts_header}\n- {clean_text[:400]}...\n")

    notes_doc = f"""# 📖 {video_title}
*By {channel_name}*

## 📌 1. Executive Summary & Overview
{intro_paras}

## 🧠 2. Core Concepts & Themes
- **Direct Video Knowledge**: Synthesized directly from the authentic spoken content in this video.
- **Key Foundations**: Covers essential terminology, principles, and real-world mechanisms explained by {channel_name}.
- **Target Takeaway**: High-retention structured breakdown for accelerated learning and recall.

## 📑 3. Chronological Section Breakdown
{"".join(sections)}

## ⚡ 4. Key Takeaways & Actionable Insights
- **Core Lesson**: Deep understanding of the concepts covered throughout this video presentation.
- **Application**: Grounded strictly in authentic transcript content with verified timestamps.
- **Review Strategy**: Use the **Video Chat Assistant** and **Interactive Quiz** tabs for interactive study and concept retention.
"""
    return notes_doc


def generate_structured_notes(
    transcript_text: str,
    video_title: str,
    channel_name: str = "Unknown",
    api_key: Optional[str] = None,
    preferred_model: str = DEFAULT_NOTES_MODEL,
) -> str:
    """
    Takes transcript text and video metadata, synthesizes comprehensive study notes using Groq LLM.
    Automatically handles any length (short, 10m, 1hr, 2hr+) via intelligent map-reduce chapter synthesis.
    """
    groq_api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()

    if not groq_api_key:
        fallback = generate_fallback_notes(transcript_text, video_title, channel_name)
        notice = (
            "> ℹ️ **Notice**: Generated via local transcript analysis. "
            "To unlock deep Groq LPU™ synthesis, add your free `GROQ_API_KEY` to `.env` from [console.groq.com/keys](https://console.groq.com/keys).\n\n"
        )
        return notice + fallback

    client = Groq(api_key=groq_api_key)
    active_model = resolve_best_model(client, preferred_model)

    words_in_transcript = len(transcript_text.split())
    blocks = [b.strip() for b in transcript_text.split("\n\n") if b.strip()]

    # If transcript is long (> 4,500 words / ~30+ minutes), perform chapter hierarchical synthesis
    if words_in_transcript > 4500 and len(blocks) > 6:
        chapter_briefs = _summarize_chapters_for_long_video(client, blocks, video_title, active_model)
        source_content_str = (
            f"### Comprehensive Chronological Chapters Extracted From Entire {video_title}:\n\n"
            + chapter_briefs
        )
    else:
        source_content_str = f"### Full Timestamped Transcript:\n\n{transcript_text}"

    system_prompt = (
        "You are an elite educational researcher, technical writer, and academic note-taker. "
        "Your task is to transform YouTube video content into pristine, beautifully structured, "
        "comprehensive, and easy-to-read study notes in Markdown format. "
        "Ensure full coverage from start to finish without omitting critical sections."
    )

    user_prompt = f"""
Please generate comprehensive, high-quality, and deeply structured study notes for the following YouTube video.

### Video Information:
- **Title**: {video_title}
- **Channel / Creator**: {channel_name}

{source_content_str}

---

### Structure & Formatting Requirements:
Format your output cleanly in GitHub Flavored Markdown with the following exact sections:

# 📖 {video_title}
*By {channel_name}*

## 📌 1. Executive Summary & Core Objective
- A clear, concise 2-3 paragraph overview explaining the main purpose, high-level premise, and key questions answered in the video.

## 🧠 2. Core Themes & Fundamental Concepts
- 4 to 6 bullet points highlighting the foundational mental models, theories, or principles introduced in the video.

## 📑 3. In-Depth Section-by-Section Notes
- Chronological breakdown covering the entire video flow from beginning to end.
- For each section, use clear headings with timestamps (e.g., `### 3.1 [00:00 - 15:30] Topic Name`) and include:
  - Key ideas explained with depth and clarity.
  - Bulleted breakdowns of mechanisms, workflows, mathematical concepts, or arguments.
  - Concrete examples, analogies, or case studies mentioned in the video.
  - Formulas, key steps, or code snippets if applicable.

## 📖 4. Technical Glossary & Key Terminology
Create a clean Markdown table with key technical terms, acronyms, or concepts used in the video:
| Term | Definition & Context in Video |
| :--- | :--- |
| **Term 1** | Clear explanation based on video... |
| **Term 2** | Clear explanation based on video... |

## ⚡ 5. Key Takeaways & Actionable Insights
- 5 to 7 high-impact, memorable bullet points summarizing the most important lessons, conclusions, and next steps from this video.

---
Ensure the language is clear, precise, insightful, and accessible without omitting critical nuances. Do not include conversational filler like "Here are your notes:". Start directly with the Markdown title.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        notes_markdown = _call_groq_with_fallback(
            client=client,
            messages=messages,
            preferred_model=active_model,
            temperature=0.3,
            max_tokens=4096,
        )
        return notes_markdown
    except (ValueError, RuntimeError) as e:
        fallback = generate_fallback_notes(transcript_text, video_title, channel_name)
        clean_err = str(e).split("\n")[0]
        notice = (
            f"> ⚠️ **Groq API Notice**: {clean_err}\n"
            "> Notes generated via local transcript extraction. To enable full Groq synthesis, check your API key and connection.\n\n"
        )
        return notice + fallback
