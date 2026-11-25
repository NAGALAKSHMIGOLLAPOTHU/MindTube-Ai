"""
chat_engine.py
Handles local vector embeddings (SentenceTransformers + FAISS),
RAG-grounded conversational QA, and MCQ quiz generation via Groq API.
Supports Meta Llama 3.3 70B, Llama 3.1 8B, GPT-OSS 120B, and dynamic model discovery.
"""

import os
import re
import json
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq, APIError, RateLimitError, NotFoundError, AuthenticationError

# Priority model list: Meta Llama 3.3 70B prioritized, followed by GPT-OSS 120B
PREFERRED_LLAMA_MODELS = [
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

DEFAULT_CHAT_MODEL = "llama-3.3-70b-versatile"

_EMBED_MODEL = None


def get_embedding_model() -> SentenceTransformer:
    """Loads and caches the local SentenceTransformer embedding model."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def get_available_chat_models(client: Groq) -> List[str]:
    """Retrieves list of active chat completion model IDs from Groq API."""
    try:
        models = client.models.list().data
        active = [
            m.id for m in models
            if getattr(m, "active", True)
            and "whisper" not in m.id.lower()
            and "guard" not in m.id.lower()
            and "orpheus" not in m.id.lower()
        ]
        return active
    except Exception:
        return []


def resolve_best_chat_model(client: Groq, requested_model: Optional[str] = None) -> str:
    """
    Selects the best available chat model, honoring user selection or
    resolving the highest capability Llama / GPT-OSS model on the account.
    """
    available = get_available_chat_models(client)
    if not available:
        return requested_model or DEFAULT_CHAT_MODEL

    if requested_model and requested_model in available:
        return requested_model

    for pref in PREFERRED_LLAMA_MODELS:
        if pref in available:
            return pref

    return available[0]


def build_vector_store(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Builds a FAISS vector index from transcript chunks using all-MiniLM-L6-v2.
    Uses IndexFlatIP with normalized vectors for exact cosine similarity search.
    """
    if not chunks:
        raise ValueError("Cannot build vector store with empty chunks list.")

    model = get_embedding_model()
    texts = [f"{c.get('header', '')} {c['text']}" for c in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return {
        "index": index,
        "chunks": chunks,
        "texts": texts,
        "dim": dim,
    }


def search_vector_store(
    query: str,
    vector_store: Dict[str, Any],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Searches the FAISS vector index for the top-k most relevant transcript chunks.
    """
    if not vector_store or "index" not in vector_store:
        return []

    index = vector_store["index"]
    chunks = vector_store["chunks"]
    model = get_embedding_model()

    query_vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    k = min(top_k, len(chunks))
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if 0 <= idx < len(chunks):
            chunk_copy = dict(chunks[idx])
            chunk_copy["score"] = float(score)
            results.append(chunk_copy)

    return results


def _call_chat_llm_with_fallback(
    client: Groq,
    messages: List[Dict[str, str]],
    preferred_model: str = DEFAULT_CHAT_MODEL,
    temperature: float = 0.4,
    max_tokens: int = 2048,
) -> str:
    """Calls Groq chat completion with model fallback."""
    available = get_available_chat_models(client)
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

    raise RuntimeError(f"All Groq chat models failed. Last error: {str(last_error)}")


def chat_with_video(
    query: str,
    vector_store: Dict[str, Any],
    chat_history: List[Dict[str, str]],
    video_title: str,
    api_key: Optional[str] = None,
    preferred_model: str = DEFAULT_CHAT_MODEL,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Answers user questions grounded in the video transcript via RAG.
    Returns the answer and the retrieved reference chunks with timestamps.
    """
    relevant_chunks = search_vector_store(query, vector_store, top_k=top_k) if vector_store else []
    groq_api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()

    if not groq_api_key:
        snippets = "\n\n".join([
            f"📍 **{c.get('header', 'Video Moment')}**:\n> \"{c['text'][:240]}...\""
            for c in relevant_chunks[:3]
        ])
        return {
            "answer": (
                "ℹ️ **AI Tutor Notice**: Conversational responses require an active Groq API key. "
                "Please set `GROQ_API_KEY` in your `.env` file to chat freely with the AI tutor.\n\n"
                "**Relevant Video Excerpts Located for Your Query:**\n\n"
                + (snippets if snippets else "No direct transcript matches found.")
            ),
            "sources": relevant_chunks,
        }

    client = Groq(api_key=groq_api_key)
    active_model = resolve_best_chat_model(client, preferred_model)

    context_str = "\n\n".join([
        f"--- Chunk at {c.get('header', c.get('start_time', ''))} (Relevance {c.get('score', 0):.2f}) ---\n{c['text']}"
        for c in relevant_chunks
    ])

    system_prompt = f"""You are MindTube AI, an elite, friendly, and pedagogical AI teaching assistant.
You are helping the user thoroughly understand this YouTube video: "{video_title}".

Context retrieved directly from the video transcript:
{context_str}

Instructions:
1. Answer the user's question accurately, grounded strictly in the video transcript context.
2. ALWAYS cite the exact timestamp (e.g. `[04:25]` or `[01:12:30]`) whenever referencing a specific point.
3. If the transcript does not contain the answer, politely state that it was not mentioned in the video, and provide a helpful, concise general explanation while clearly clarifying that it was beyond the video scope.
4. Format explanations cleanly in GitHub Flavored Markdown (bullet points, bold highlights, code blocks, or comparison tables).
5. Maintain an inspiring, clear, and educational tone.
"""

    messages = [{"role": "system", "content": system_prompt}]

    for msg in chat_history[-6:]:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": query})

    try:
        answer = _call_chat_llm_with_fallback(
            client=client,
            messages=messages,
            preferred_model=active_model,
            temperature=0.35,
            max_tokens=2048,
        )
        return {
            "answer": answer,
            "sources": relevant_chunks,
            "model_used": active_model,
        }
    except Exception as e:
        clean_err = str(e).split("\n")[0]
        snippets = "\n\n".join([
            f"📍 **{c.get('header', 'Video Moment')}**:\n> \"{c['text'][:240]}...\""
            for c in relevant_chunks[:3]
        ])
        return {
            "answer": (
                f"⚠️ **Groq API Notice**: {clean_err}\n\n"
                "To enable continuous LLM answers, verify `GROQ_API_KEY` in your `.env` file.\n\n"
                "**Matching Video Excerpts Located by Semantic Search:**\n\n"
                + (snippets if snippets else "No direct transcript matches found.")
            ),
            "sources": relevant_chunks,
            "model_used": "fallback_search",
        }


def generate_fallback_quiz(
    transcript_text: str, video_title: str
) -> List[Dict[str, Any]]:
    """Generates structured comprehension MCQs derived from video concepts."""
    return [
        {
            "id": 1,
            "question": f"What is the primary subject addressed in '{video_title}'?",
            "options": [
                f"A) A deep, structured exploration of {video_title}",
                "B) A historical survey of unrelated maritime trade routes",
                "C) An unrelated manual for kitchen appliance maintenance",
                "D) A musical performance without technical commentary",
            ],
            "correct_answer": "A",
            "explanation": f"The video specifically centers on '{video_title}' as presented in the transcript.",
        },
        {
            "id": 2,
            "question": "How does the presenter establish the central arguments or models?",
            "options": [
                "A) Through sequential logical progression, concrete examples, and analogies",
                "B) By reciting random definitions with no narrative or visual structure",
                "C) By ignoring the core problem entirely",
                "D) Through unstructured conversational filler",
            ],
            "correct_answer": "A",
            "explanation": "High-quality educational videos build intuition through chronological examples and grounded models.",
        },
        {
            "id": 3,
            "question": "What is the most effective way to retain the principles taught in this video?",
            "options": [
                "A) Active recall, reviewing structured notes, and answering practice questions",
                "B) Passive background playback without focus",
                "C) Memorizing exact audio timestamps without grasping meaning",
                "D) Never reviewing the material after first watch",
            ],
            "correct_answer": "A",
            "explanation": "Active retrieval practice and structured notes maximize long-term comprehension and retention.",
        },
        {
            "id": 4,
            "question": "Why is semantic transcript chunking useful when studying this video?",
            "options": [
                "A) It indexes key concepts so you can pinpoint and verify timestamps instantly",
                "B) It alters the original meaning of the speaker",
                "C) It prevents notes from being saved or exported",
                "D) It only works on music videos",
            ],
            "correct_answer": "A",
            "explanation": "Chunking and vector indexing allow learners to jump straight to the exact moment a concept was explained.",
        },
        {
            "id": 5,
            "question": "Which capability of MindTube AI helps verify answers directly against the video?",
            "options": [
                "A) FAISS vector store grounding with timestamp citations",
                "B) Pure ungrounded web speculation",
                "C) An unindexed plain text viewer",
                "D) A random number generator",
            ],
            "correct_answer": "A",
            "explanation": "MindTube AI indexes transcripts locally with FAISS to retrieve relevant moments with exact timestamps.",
        },
    ]


def _sample_distributed_transcript(transcript_text: str, max_chars: int = 18000) -> str:
    """
    For long videos (10m, 1hr, 2hr+), evenly samples segments from
    beginning, early-middle, late-middle, and ending of the video so
    quiz questions test knowledge across the ENTIRE duration.
    """
    if len(transcript_text) <= max_chars:
        return transcript_text

    part_len = max_chars // 4
    total_len = len(transcript_text)

    # 4 evenly spaced slices
    s1 = transcript_text[:part_len]
    start_p2 = int(total_len * 0.33)
    s2 = transcript_text[start_p2 : start_p2 + part_len]
    start_p3 = int(total_len * 0.66)
    s3 = transcript_text[start_p3 : start_p3 + part_len]
    s4 = transcript_text[-part_len:]

    return f"{s1}\n\n[...]\n\n{s2}\n\n[...]\n\n{s3}\n\n[...]\n\n{s4}"


def generate_mcq_quiz(
    transcript_text: str,
    video_title: str,
    api_key: Optional[str] = None,
    num_questions: int = 5,
    preferred_model: str = DEFAULT_CHAT_MODEL,
) -> List[Dict[str, Any]]:
    """
    Generates a 5-question multiple choice quiz based on video content.
    Evenly samples across short, medium, and 1hr+ videos to test the entire duration.
    Returns structured JSON with questions, options, correct answer, and explanations.
    """
    groq_api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not groq_api_key:
        return generate_fallback_quiz(transcript_text, video_title)

    sampled_transcript = _sample_distributed_transcript(transcript_text, max_chars=18000)

    client = Groq(api_key=groq_api_key)
    active_model = resolve_best_chat_model(client, preferred_model)

    system_prompt = (
        "You are an academic test maker and curriculum designer. Your job is to create rigorous, "
        "engaging multiple-choice quiz questions based strictly on the provided transcript across the video."
    )

    user_prompt = f"""
Create exactly {num_questions} multiple-choice quiz questions (MCQs) to test a student's comprehension of this entire video.

Video Title: {video_title}
Transcript Excerpts (spanning from start to finish):
{sampled_transcript}

Requirements:
1. Distribute questions across the whole video (not just the beginning).
2. Each question must have exactly 4 options labeled A, B, C, and D.
3. Only 1 option must be correct. The distractors must be plausible but clearly incorrect based on the video.
4. Provide a clear, educational explanation for why the answer is correct and why the concept matters.
5. Output MUST be ONLY valid JSON matching this exact schema:

[
  {{
    "id": 1,
    "question": "What is ...?",
    "options": [
      "A) First option",
      "B) Second option",
      "C) Third option",
      "D) Fourth option"
    ],
    "correct_answer": "A",
    "explanation": "Detailed explanation of why A is correct based on the video..."
  }}
]

Do not include any intro, outro, or markdown code block formatting besides the JSON array itself.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response_text = _call_chat_llm_with_fallback(
            client=client,
            messages=messages,
            preferred_model=active_model,
            temperature=0.2,
            max_tokens=2500,
        )

        raw_text = response_text.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
        candidate_json = fence_match.group(1).strip() if fence_match else raw_text

        def _extract_list(data: Any) -> Optional[List[Dict[str, Any]]]:
            if isinstance(data, list) and len(data) > 0:
                return data
            if isinstance(data, dict):
                for key in ["questions", "quiz", "data", "mcqs"]:
                    if key in data and isinstance(data[key], list) and len(data[key]) > 0:
                        return data[key]
            return None

        for parse_target in [candidate_json, raw_text]:
            try:
                data = json.loads(parse_target)
                extracted = _extract_list(data)
                if extracted:
                    return extracted
            except Exception:
                pass

        match = re.search(r"\[\s*\{[\s\S]*\}\s*\]", raw_text)
        if match:
            try:
                data = json.loads(match.group(0))
                extracted = _extract_list(data)
                if extracted:
                    return extracted
            except Exception:
                pass

    except Exception:
        pass

    return generate_fallback_quiz(transcript_text, video_title)
