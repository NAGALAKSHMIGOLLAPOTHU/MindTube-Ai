"""
test_verification.py
Comprehensive test verifying all MindTube AI modules end-to-end.
"""

import os
from transcript import extract_video_id, fetch_video_metadata, fetch_transcript
from notes_generator import chunk_transcript
from chat_engine import build_vector_store, search_vector_store
from export import export_to_txt, export_to_docx, export_to_pdf

def test_pipeline():
    print("=== 1. Testing Video ID Extraction & Metadata ===")
    url = "https://www.youtube.com/watch?v=aircAruvnKk"
    vid = extract_video_id(url)
    assert vid == "aircAruvnKk", f"Expected aircAruvnKk, got {vid}"
    meta = fetch_video_metadata(vid)
    print(f"Metadata retrieved: '{meta['title']}' | Author: '{meta['author']}'")

    print("\n=== 2. Testing Transcript Fetching (Short & 1-Hour Video) ===")
    res = fetch_transcript(vid)
    assert res["success"] is True, f"Transcript failed: {res.get('error')}"
    segments = res["segments"]
    print(f"Short video fetched! Segments: {len(segments)}, Chars: {len(res['full_text'])}, Dur: {res['metadata'].get('duration_formatted')}")

    long_url = "https://www.youtube.com/watch?v=zjkBMFhNj_g"
    res_long = fetch_transcript(long_url)
    assert res_long["success"] is True, f"Long video failed: {res_long.get('error')}"
    print(f"1-Hour video fetched! Segments: {len(res_long['segments'])}, Words: {len(res_long['full_text'].split())}, Dur: {res_long['metadata'].get('duration_formatted')}")

    print("\n=== 3. Testing Chunking ===")
    chunks = chunk_transcript(res_long["segments"], chunk_size_words=300, overlap_words=40)
    print(f"Generated {len(chunks)} chunks from 1-hour video.")
    assert len(chunks) > 10

    print("\n=== 4. Testing FAISS Vector Store Indexing & Retrieval ===")
    vector_store = build_vector_store(chunks)
    matches = search_vector_store("What does a neuron calculate?", vector_store, top_k=2)
    print(f"Top retrieval match ({matches[0]['header']}, score {matches[0]['score']:.3f}):")
    print(f"  {matches[0]['text'][:140]}...")

    print("\n=== 5. Testing Document Exports ===")
    sample_notes = """# But what is a neural network?

## 📌 Executive Summary
This video provides a visual introduction to deep learning and neural networks.

## 🧠 Core Concepts
- Neurons hold numbers between 0 and 1 called activations.
- Layers feed into subsequent layers via weights and biases.

## 📖 Glossary
| Term | Definition |
| :--- | :--- |
| **Neuron** | A unit holding a numerical activation. |
| **Weight** | A multiplier that scales an input value. |
"""

    txt_bytes = export_to_txt(sample_notes, meta["title"], meta["author"])
    assert len(txt_bytes) > 50
    print(f"  TXT export OK: {len(txt_bytes)} bytes")

    docx_bytes = export_to_docx(sample_notes, meta["title"], meta["author"])
    assert len(docx_bytes) > 500
    print(f"  DOCX export OK: {len(docx_bytes)} bytes")

    pdf_bytes = export_to_pdf(sample_notes, meta["title"], meta["author"])
    assert len(pdf_bytes) > 500
    print(f"  PDF export OK: {len(pdf_bytes)} bytes")

    print("\n=== 6. Testing Multi-Page Unicode PDF Export Robustness ===")
    long_unicode_notes = (
        "## 🚀 Chapter Section — Advanced Insights & “Quotes”\n"
        "- Here is a detailed bullet with emojis 🧠, em-dash —, en-dash –, and quotes 'single' and \"double\".\n"
        "A paragraph explaining mathematical notation such as x ≤ 10, y ≥ 5, and arrow a → b.\n\n"
    ) * 30
    unicode_title = "Neural Networks — Chapter 1: Deep Dive 🚀 & Exploration"
    multi_page_pdf = export_to_pdf(long_unicode_notes, unicode_title, "Grant Sanderson (3Blue1Brown) — Math")
    assert len(multi_page_pdf) > 2000
    print(f"  Multi-page Unicode PDF export OK ({len(multi_page_pdf)} bytes) - no FPDF encoding crash!")

    print("\n=== 7. Testing Resilient Fallback Notes & Quiz Generation ===")
    from notes_generator import generate_structured_notes
    from chat_engine import generate_mcq_quiz
    fallback_notes = generate_structured_notes(sample_notes, meta["title"], meta["author"], api_key="invalid_test_key")
    assert len(fallback_notes) > 100
    print(f"  Fallback notes generated cleanly ({len(fallback_notes)} chars) - no unhandled crash!")

    quiz = generate_mcq_quiz(sample_notes, meta["title"], api_key="invalid_test_key")
    assert len(quiz) == 5
    print(f"  Fallback quiz generated cleanly ({len(quiz)} questions) - resilient against invalid keys!")

    print("\n[SUCCESS] ALL PIPELINE UNIT TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_pipeline()
