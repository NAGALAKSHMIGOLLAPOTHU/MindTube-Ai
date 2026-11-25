"""
app.py
MindTube AI - Ultra Video Intelligence & Study Assistant
Processes YouTube videos of ANY length (short, 10min, 1hr, 2hr+) into
comprehensive structured study notes, semantic FAISS RAG chat, and interactive quizzes.
Powered by Groq API (Meta Llama 3.3 70B / GPT-OSS 120B), FAISS, Sentence Transformers, and python-docx / fpdf2.
"""

import os
import re
import streamlit as st
from dotenv import load_dotenv

from transcript import extract_video_id, fetch_transcript, fetch_video_metadata, format_timestamp
from notes_generator import (
    generate_structured_notes,
    chunk_transcript,
    DEFAULT_NOTES_MODEL,
    PREFERRED_LLAMA_MODELS,
)
from chat_engine import (
    build_vector_store,
    chat_with_video,
    generate_mcq_quiz,
    DEFAULT_CHAT_MODEL,
)
from export import export_to_pdf, export_to_docx, export_to_txt

# Reload environment variables from .env
load_dotenv(override=True)
ENV_GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()

# Streamlit Page Configuration
st.set_page_config(
    page_title="MindTube AI — Video Intelligence Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-End Professional CSS Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Background and Layout Tweaks */
    .stApp {
        background: radial-gradient(circle at 15% 15%, rgba(30, 27, 75, 0.25) 0%, transparent 40%),
                    radial-gradient(circle at 85% 85%, rgba(15, 23, 42, 0.4) 0%, transparent 50%),
                    #070a13;
    }

    /* Hero Banner */
    .hero-container {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 27, 75, 0.9) 50%, rgba(49, 46, 129, 0.85) 100%);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 22px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 20px 45px -15px rgba(30, 27, 75, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(16px);
    }
    .hero-container::before {
        content: "";
        position: absolute;
        top: -60%;
        right: -15%;
        width: 380px;
        height: 380px;
        background: radial-gradient(circle, rgba(129, 140, 248, 0.22) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.035em;
        color: #ffffff !important;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .hero-title .gradient-text {
        background: linear-gradient(135deg, #a5b4fc 0%, #c084fc 50%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.08rem;
        color: #c7d2fe;
        margin-top: 0.6rem;
        margin-bottom: 1.2rem;
        font-weight: 400;
        max-width: 780px;
        line-height: 1.55;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .hero-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 0.85rem;
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 9999px;
        color: #e0e7ff;
        font-size: 0.78rem;
        font-weight: 600;
        backdrop-filter: blur(10px);
    }

    /* Video Details Card */
    .video-hero-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 18px;
        padding: 1.3rem;
        margin-bottom: 1.6rem;
        backdrop-filter: blur(12px);
    }
    .meta-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.22rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        background: rgba(99, 102, 241, 0.15);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.3);
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .meta-pill.emerald {
        background: rgba(16, 185, 129, 0.15);
        color: #6ee7b7;
        border-color: rgba(16, 185, 129, 0.3);
    }
    .meta-pill.cyan {
        background: rgba(6, 182, 212, 0.15);
        color: #67e8f9;
        border-color: rgba(6, 182, 212, 0.3);
    }

    /* Sidebar Cards */
    .sidebar-card {
        background: rgba(15, 23, 42, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .step-item {
        display: flex;
        align-items: flex-start;
        gap: 0.65rem;
        margin-bottom: 0.65rem;
        font-size: 0.83rem;
        color: #94a3b8;
    }
    .step-number {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.3), rgba(168, 85, 247, 0.3));
        color: #c7d2fe;
        font-weight: 700;
        font-size: 0.72rem;
        width: 22px;
        height: 22px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 1px;
        border: 1px solid rgba(99, 102, 241, 0.4);
    }

    /* Interactive Buttons */
    div.stButton > button:first-child {
        border-radius: 11px;
        font-weight: 600;
        letter-spacing: -0.01em;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    div.stButton > button:hover {
        transform: translateY(-1.5px);
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.3);
    }

    /* Inputs */
    div[data-baseweb="input"] {
        border-radius: 12px !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.4);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 9px 18px;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(147, 51, 234, 0.25)) !important;
        border: 1px solid rgba(129, 140, 248, 0.4) !important;
        color: #ffffff !important;
    }

    /* Markdown note container */
    .notes-rendered-box {
        background: rgba(15, 23, 42, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 16px;
        padding: 1.8rem;
        line-height: 1.7;
    }

    /* Chat message bubble */
    .stChatMessage {
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Session State
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None
if "notes_markdown" not in st.session_state:
    st.session_state.notes_markdown = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "user_quiz_answers" not in st.session_state:
    st.session_state.user_quiz_answers = {}
if "selected_url" not in st.session_state:
    st.session_state.selected_url = ""
if "active_model" not in st.session_state:
    st.session_state.active_model = DEFAULT_NOTES_MODEL

# Sidebar (Controls & Intelligence Center)
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 10px;">
            <div style="background: linear-gradient(135deg, #4f46e5, #7c3aed); width: 44px; height: 44px; border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 22px; box-shadow: 0 4px 14px rgba(79, 70, 229, 0.4);">🧠</div>
            <div>
                <h3 style="margin: 0; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.3px;">MindTube AI</h3>
                <span style="font-size: 0.72rem; color: #94a3b8; font-weight: 500;">Ultra Video Intelligence Engine</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ACTIVE_KEY = ENV_GROQ_KEY
    st.session_state.active_model = "llama-3.3-70b-versatile"

    # Engine Status Indicator
    if ACTIVE_KEY:
        st.markdown(
            """
            <div style="margin-bottom: 1.2rem;">
                <span style="display: inline-flex; align-items: center; gap: 6px; font-size: 0.75rem; color: #10b981; font-weight: 600; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); padding: 4px 12px; border-radius: 9999px;">
                    ● AI Engine Ready
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="margin-bottom: 1.2rem;">
                <span style="display: inline-flex; align-items: center; gap: 6px; font-size: 0.75rem; color: #f59e0b; font-weight: 600; background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.3); padding: 4px 12px; border-radius: 9999px;">
                    ● Setup API Key in .env
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Video Telemetry & Stats (when a video is loaded)
    if st.session_state.processed_data:
        meta = st.session_state.processed_data.get("metadata", {})
        dur_str = meta.get("duration_formatted", "Unknown")
        words = len(st.session_state.processed_data.get("full_text", "").split())
        segs = len(st.session_state.processed_data.get("segments", []))
        method = st.session_state.processed_data.get("method", "youtube_transcript_api")

        st.markdown(
            f"""
            <div class="sidebar-card">
                <div style="font-size: 0.82rem; font-weight: 700; color: #e2e8f0; margin-bottom: 0.6rem;">📊 Active Video Telemetry</div>
                <div style="font-size: 0.78rem; color: #94a3b8; display: flex; flex-direction: column; gap: 6px;">
                    <div>⏱️ <b>Duration:</b> <span style="color: #a5b4fc;">{dur_str}</span></div>
                    <div>📝 <b>Word Count:</b> <span style="color: #a5b4fc;">{words:,} words</span></div>
                    <div>🧩 <b>Segments:</b> <span style="color: #a5b4fc;">{segs} timestamps</span></div>
                    <div>⚡ <b>Method:</b> <span style="color: #6ee7b7; font-family: monospace;">{method}</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Export Center in Sidebar if Notes are ready
    if st.session_state.notes_markdown and st.session_state.processed_data:
        st.markdown(
            '<div style="font-size: 0.85rem; font-weight: 700; color: #e2e8f0; margin-top: 1rem; margin-bottom: 0.6rem;">📥 Instant Exports</div>',
            unsafe_allow_html=True,
        )
        meta = st.session_state.processed_data.get("metadata", {})
        v_title = meta.get("title", "Video Notes")
        v_channel = meta.get("author", "")

        txt_bytes = export_to_txt(st.session_state.notes_markdown, v_title, v_channel)
        docx_bytes = export_to_docx(st.session_state.notes_markdown, v_title, v_channel)
        pdf_bytes = export_to_pdf(st.session_state.notes_markdown, v_title, v_channel)

        col_ex1, col_ex2 = st.columns(2)
        with col_ex1:
            st.download_button(
                label="📄 PDF",
                data=pdf_bytes,
                file_name=f"{v_title[:30]}_notes.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with col_ex2:
            st.download_button(
                label="📝 DOCX",
                data=docx_bytes,
                file_name=f"{v_title[:30]}_notes.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
        st.download_button(
            label="📋 Plain Text (.txt)",
            data=txt_bytes,
            file_name=f"{v_title[:30]}_notes.txt",
            mime="text/plain",
            use_container_width=True,
        )
        st.markdown("---")

    # How it works guide
    st.markdown(
        """
        <div class="sidebar-card">
            <div style="font-size: 0.82rem; font-weight: 700; color: #e2e8f0; margin-bottom: 0.6rem;">⚡ How It Works</div>
            <div class="step-item">
                <div class="step-number">1</div>
                <div>Paste any YouTube URL (Shorts, 10m, 1hr, 2hr+).</div>
            </div>
            <div class="step-item">
                <div class="step-number">2</div>
                <div>Multi-tier extraction & local FAISS RAG indexing.</div>
            </div>
            <div class="step-item">
                <div class="step-number">3</div>
                <div>Synthesize master study notes, chat with the AI tutor, and practice MCQs.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Main Hero Banner
st.markdown(
    """
    <div class="hero-container">
        <h1 class="hero-title">
            <span>🧠</span> MindTube <span class="gradient-text">AI</span>
        </h1>
        <div class="hero-subtitle">
            Turn YouTube videos of <b>any length</b> (7 mins, 20 mins, 1 hour, or 2+ hour lectures) into structured master study notes, timestamped semantic search, and an AI conversational tutor.
        </div>
        <div class="hero-badges">
            <span class="hero-chip">🚀 Meta Llama 3.3 70B</span>
            <span class="hero-chip">⏱️ Any Duration (Short, 10m, 1hr, 2hr+)</span>
            <span class="hero-chip">🧠 Local FAISS Semantic RAG</span>
            <span class="hero-chip">📝 Structured Markdown Notes</span>
            <span class="hero-chip">🎯 Interactive MCQs</span>
            <span class="hero-chip">📄 1-Click PDF & Word Export</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sample Presets across various durations
sample_presets = {
    "🌟 3Blue1Brown (18m - Neural Networks)": "https://www.youtube.com/watch?v=aircAruvnKk",
    "🤖 Andrej Karpathy (1 Hour - Intro to LLMs)": "https://www.youtube.com/watch?v=zjkBMFhNj_g",
    "🔬 Veritasium (7m - Math Problem)": "https://www.youtube.com/watch?v=094y1Z2wpJg",
}

# Video Input Form
col_in, col_btn = st.columns([4, 1.2])
with col_in:
    current_val = st.session_state.selected_url if st.session_state.selected_url else ""
    url_input = st.text_input(
        "YouTube Video URL",
        value=current_val,
        placeholder="Paste any YouTube URL: https://www.youtube.com/watch?v=... or https://youtu.be/...",
        label_visibility="collapsed",
        key="main_url_field",
    )

with col_btn:
    process_btn = st.button("🚀 Analyze & Synthesize", type="primary", use_container_width=True)

# Preset Quick Selector
st.markdown("<div style='font-size: 0.85rem; font-weight: 600; color: #94a3b8; margin-top: 0.4rem; margin-bottom: 0.4rem;'>💡 Or try an educational sample:</div>", unsafe_allow_html=True)
preset_cols = st.columns(len(sample_presets))
for idx, (label, sample_url) in enumerate(sample_presets.items()):
    with preset_cols[idx]:
        if st.button(label, use_container_width=True, key=f"preset_btn_{idx}"):
            st.session_state.selected_url = sample_url
            url_input = sample_url
            process_btn = True


# Video Processing Pipeline
if process_btn:
    active_url = url_input.strip() if url_input else st.session_state.selected_url.strip()
    if not active_url:
        st.error("Please enter a valid YouTube video URL to begin.")
    else:
        video_id = extract_video_id(active_url)
        if not video_id:
            st.error(f"Could not extract a valid YouTube video ID from: '{active_url}'")
        else:
            # Reset previous video states
            st.session_state.messages = []
            st.session_state.quiz_data = None
            st.session_state.quiz_submitted = False
            st.session_state.user_quiz_answers = {}

            with st.status("🎬 Processing YouTube Video...", expanded=True) as status:
                # Step 1: Fetch transcript
                status.write("📡 Step 1/3: Extracting video transcript & metadata (Tier 1 API / Tier 2 Subtitles / Tier 3 Whisper)...")
                try:
                    transcript_data = fetch_transcript(active_url, groq_api_key=ACTIVE_KEY)
                except Exception as e:
                    status.update(label="❌ Transcript fetch failed", state="error")
                    st.error(f"Failed to fetch transcript: {str(e)}")
                    st.stop()

                if not transcript_data.get("success"):
                    status.update(label="❌ Extraction Error", state="error")
                    st.error(transcript_data.get("error", "Unknown error extracting transcript."))
                    st.stop()

                st.session_state.processed_data = transcript_data
                meta = transcript_data.get("metadata", {})
                v_title = meta.get("title", f"Video {video_id}")
                v_author = meta.get("author", "YouTube Creator")
                v_dur = meta.get("duration_formatted", "Unknown")
                segments = transcript_data.get("segments", [])

                # Step 2: Chunk & Embed with FAISS
                status.write(f"🧠 Step 2/3: Indexing {len(segments)} segments into local FAISS vector store...")
                try:
                    chunks = chunk_transcript(segments)
                    vector_store = build_vector_store(chunks)
                    st.session_state.vector_store = vector_store
                except Exception as e:
                    status.update(label="⚠️ Vector Indexing Notice", state="running")
                    st.warning(f"Vector store build note: {e}")

                # Step 3: Generate Structured Notes
                target_model = st.session_state.active_model
                status.write(f"📝 Step 3/3: Synthesizing master study notes via {target_model}...")
                try:
                    notes_md = generate_structured_notes(
                        transcript_text=transcript_data["timestamped_text"],
                        video_title=v_title,
                        channel_name=v_author,
                        api_key=ACTIVE_KEY,
                        preferred_model=target_model,
                    )
                    st.session_state.notes_markdown = notes_md
                except Exception as e:
                    status.update(label="⚠️ Note Generation Notice", state="running")
                    st.warning(f"Notice during note generation: {str(e)}")

                status.update(label="✅ Video analyzed successfully!", state="complete", expanded=False)
                st.toast("Notes & AI Tutor ready!", icon="🎉")


# Display Results Area
if st.session_state.processed_data and st.session_state.notes_markdown:
    meta = st.session_state.processed_data.get("metadata", {})
    v_title = meta.get("title", "Video Notes")
    v_author = meta.get("author", "Unknown Creator")
    v_thumb = meta.get("thumbnail_url", "")
    v_dur = meta.get("duration_formatted", "Unknown")
    method = st.session_state.processed_data.get("method", "youtube_transcript_api")
    num_segments = len(st.session_state.processed_data.get("segments", []))
    total_words = len(st.session_state.processed_data.get("full_text", "").split())

    # Video Info Hero Card
    with st.container():
        st.markdown(
            f"""
            <div class="video-hero-card">
                <div style="display: flex; gap: 20px; align-items: center; flex-wrap: wrap;">
                    <div style="flex: 1; min-width: 280px;">
                        <h2 style="margin: 0 0 6px 0; font-size: 1.45rem; font-weight: 800; color: #ffffff;">{v_title}</h2>
                        <div style="color: #94a3b8; font-size: 0.88rem; margin-bottom: 12px;">By <b>{v_author}</b></div>
                        <div>
                            <span class="meta-pill">⏱️ Duration: {v_dur}</span>
                            <span class="meta-pill emerald">📝 Words: {total_words:,}</span>
                            <span class="meta-pill cyan">🧩 Segments: {num_segments}</span>
                            <span class="meta-pill">🚀 Meta Llama 3.3 70B</span>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Optional Video Player Expander
    with st.expander("▶️ Watch Embedded YouTube Video", expanded=False):
        st.video(f"https://www.youtube.com/watch?v={st.session_state.processed_data.get('video_id', '')}")

    # 4 Main Feature Tabs
    tab_notes, tab_chat, tab_quiz, tab_transcript = st.tabs([
        "📝 Master Study Notes",
        "💬 AI Video Tutor (Chat)",
        "🎯 Interactive Quiz (MCQs)",
        "📜 Full Transcript & Search",
    ])

    # ----------------------------------------------------
    # TAB 1: MASTER STUDY NOTES
    # ----------------------------------------------------
    with tab_notes:
        col_nt_hdr, col_nt_exp = st.columns([3, 2.2])
        with col_nt_hdr:
            st.markdown("### 📚 Comprehensive Study Notes")
            st.caption("Structured and formatted from the complete video.")
        with col_nt_exp:
            txt_b = export_to_txt(st.session_state.notes_markdown, v_title, v_author)
            docx_b = export_to_docx(st.session_state.notes_markdown, v_title, v_author)
            pdf_b = export_to_pdf(st.session_state.notes_markdown, v_title, v_author)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.download_button("📄 PDF", pdf_b, f"{v_title[:25]}.pdf", "application/pdf", use_container_width=True)
            with c2:
                st.download_button("📝 DOCX", docx_b, f"{v_title[:25]}.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)
            with c3:
                st.download_button("📋 TXT", txt_b, f"{v_title[:25]}.txt", "text/plain", use_container_width=True)

        st.markdown(
            f"""
            <div class="notes-rendered-box">
                {st.session_state.notes_markdown}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ----------------------------------------------------
    # TAB 2: AI CHAT ASSISTANT (RAG)
    # ----------------------------------------------------
    with tab_chat:
        st.markdown("### 💬 Ask Questions About This Video")
        st.caption("Responses are grounded directly in the video transcript with verified timestamp citations.")

        # Quick prompt suggestions
        st.markdown("**Quick Prompts:**")
        q_cols = st.columns(4)
        quick_query = None
        if q_cols[0].button("💡 Explain in simple terms", use_container_width=True):
            quick_query = "Can you explain the core concepts of this video in very simple terms for a beginner?"
        if q_cols[1].button("⚡ Top 3 key takeaways", use_container_width=True):
            quick_query = "What are the top 3 most important actionable takeaways from this video?"
        if q_cols[2].button("🔍 Key examples used", use_container_width=True):
            quick_query = "What specific examples or analogies did the speaker use to explain the topic?"
        if q_cols[3].button("❓ Limitations & edge cases", use_container_width=True):
            quick_query = "What limitations, edge cases, or caveats were discussed in this video?"

        # Display Chat History
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📍 Referenced Video Moments", expanded=False):
                        for s in msg["sources"]:
                            st.markdown(f"**{s.get('header', '')}** (Relevance: {s.get('score', 0):.2f}):\n_{s.get('text', '')}_")

        # Chat Input Box
        user_query = st.chat_input("Ask a question about this video...") or quick_query

        if user_query:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching video context & generating response..."):
                    try:
                        res = chat_with_video(
                            query=user_query,
                            vector_store=st.session_state.vector_store,
                            chat_history=st.session_state.messages[:-1],
                            video_title=v_title,
                            api_key=ACTIVE_KEY,
                            preferred_model=st.session_state.active_model,
                        )
                        answer = res["answer"]
                        sources = res["sources"]

                        st.markdown(answer)
                        if sources:
                            with st.expander("📍 Referenced Video Moments", expanded=False):
                                for s in sources:
                                    st.markdown(f"**{s.get('header', '')}** (Relevance: {s.get('score', 0):.2f}):\n_{s.get('text', '')}_")

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                    except Exception as e:
                        st.error(f"Notice during chat generation: {str(e)}")

    # ----------------------------------------------------
    # TAB 3: INTERACTIVE QUIZ (MCQs)
    # ----------------------------------------------------
    with tab_quiz:
        st.markdown("### 🎯 Knowledge Check: Multiple-Choice Quiz")
        st.caption("Questions are generated across the entire video (beginning, middle, and conclusion).")

        col_q_gen, col_q_rst = st.columns([2, 1])
        with col_q_gen:
            if st.button("🎲 Generate 5 MCQs Across This Video", type="primary"):
                with st.spinner("Synthesizing 5 challenging MCQs based on the entire video..."):
                    try:
                        quiz_questions = generate_mcq_quiz(
                            transcript_text=st.session_state.processed_data["full_text"],
                            video_title=v_title,
                            api_key=ACTIVE_KEY,
                            num_questions=5,
                            preferred_model=st.session_state.active_model,
                        )
                        st.session_state.quiz_data = quiz_questions
                        st.session_state.quiz_submitted = False
                        st.session_state.user_quiz_answers = {}
                        st.rerun()
                    except Exception as e:
                        st.error(f"Quiz generation notice: {str(e)}")

        with col_q_rst:
            if st.session_state.quiz_data and st.button("🔄 Reset Quiz"):
                st.session_state.quiz_submitted = False
                st.session_state.user_quiz_answers = {}
                st.rerun()

        # Render Quiz Form if questions exist
        if st.session_state.quiz_data:
            st.markdown("---")
            with st.form("quiz_form"):
                for idx, q in enumerate(st.session_state.quiz_data):
                    q_num = idx + 1
                    st.markdown(f"#### Question {q_num}: {q.get('question')}")
                    options = q.get("options", [])

                    current_choice = st.radio(
                        label=f"Select your answer for Question {q_num}:",
                        options=options,
                        key=f"q_choice_{idx}",
                        index=None,
                        disabled=st.session_state.quiz_submitted,
                    )
                    st.session_state.user_quiz_answers[idx] = current_choice
                    st.markdown("---")

                submit_quiz = st.form_submit_button("📊 Submit Quiz & Check Score", type="primary")

            if submit_quiz:
                st.session_state.quiz_submitted = True
                st.rerun()

            # Display Graded Results
            if st.session_state.quiz_submitted:
                correct_count = 0
                total_q = len(st.session_state.quiz_data)

                for idx, q in enumerate(st.session_state.quiz_data):
                    user_ans = st.session_state.user_quiz_answers.get(idx) or ""
                    raw_correct = q.get("correct_answer", "").strip().upper()
                    c_match = re.search(r"[A-D]", raw_correct)
                    correct_letter = c_match.group(0) if c_match else raw_correct[:1]

                    u_match = re.search(r"^\s*([A-D])", user_ans.strip().upper())
                    user_letter = u_match.group(1) if u_match else ""
                    if user_letter and user_letter == correct_letter:
                        correct_count += 1

                score_pct = int((correct_count / total_q) * 100)
                st.subheader(f"🏆 Your Score: {correct_count}/{total_q} ({score_pct}%)")

                if score_pct >= 80:
                    st.balloons()
                    st.success("🌟 Outstanding job! You have mastered the core concepts of this video!")
                elif score_pct >= 60:
                    st.info("👍 Good effort! Review the detailed explanations below to solidify the concepts.")
                else:
                    st.warning("💡 Keep practicing! Review the structured notes and explanations below.")

                # Show Detailed Explanations
                st.markdown("### 📋 Detailed Explanations & Review")
                for idx, q in enumerate(st.session_state.quiz_data):
                    user_ans = st.session_state.user_quiz_answers.get(idx) or ""
                    raw_correct = q.get("correct_answer", "").strip().upper()
                    c_match = re.search(r"[A-D]", raw_correct)
                    correct_letter = c_match.group(0) if c_match else raw_correct[:1]

                    u_match = re.search(r"^\s*([A-D])", user_ans.strip().upper())
                    user_letter = u_match.group(1) if u_match else ""
                    is_correct = bool(user_letter and user_letter == correct_letter)

                    with st.expander(f"Question {idx+1}: {q.get('question')}", expanded=True):
                        if is_correct:
                            st.success(f"✅ **Your Answer**: {user_ans} (Correct)")
                        else:
                            st.error(f"❌ **Your Answer**: {user_ans if user_ans else 'Not answered'}")
                            st.info(f"🔑 **Correct Answer**: Option {correct_letter}")

                        st.markdown(f"**Explanation**: {q.get('explanation', '')}")

    # ----------------------------------------------------
    # TAB 4: FULL TRANSCRIPT & KEYWORD SEARCH
    # ----------------------------------------------------
    with tab_transcript:
        st.markdown("### 📜 Video Transcript with Timestamps")
        st.caption("Search across the entire transcript for specific keywords or concepts.")

        search_term = st.text_input("🔍 Search transcript for keywords:", "")

        ts_text = st.session_state.processed_data.get("timestamped_text", "")
        if search_term:
            filtered_lines = [
                line for line in ts_text.split("\n\n")
                if search_term.lower() in line.lower()
            ]
            st.markdown(f"Found **{len(filtered_lines)}** matching segments:")
            st.text_area(
                "Filtered Transcript",
                value="\n\n".join(filtered_lines),
                height=400,
            )
        else:
            st.text_area(
                "Full Timestamped Transcript",
                value=ts_text,
                height=450,
            )
