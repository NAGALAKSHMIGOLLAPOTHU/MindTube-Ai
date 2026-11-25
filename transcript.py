"""
transcript.py
Handles YouTube video ID extraction, video metadata retrieval,
and multi-tier transcript extraction supporting any video length (short, 10m, 1hr, 2hr+):
  1. youtube-transcript-api (direct + auto-generated + auto-translation to English)
  2. yt-dlp direct subtitle extraction (bypasses bot/IP challenge, multi-format JSON3/VTT/SRV1)
  3. yt-dlp audio download + ffmpeg 32kbps mono compression + Groq Whisper API
     (supports audio chunking for long videos > 90 min to strictly adhere to Groq's 25MB limit)
"""

import os
import re
import json
import math
import tempfile
import subprocess
import urllib.request
from typing import Dict, List, Optional, Any


def get_ffmpeg_binary() -> Optional[str]:
    """Retrieves the executable path to ffmpeg (via imageio-ffmpeg or system PATH)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil
        return shutil.which("ffmpeg")


def extract_video_id(url_or_id: str) -> Optional[str]:
    """
    Extracts the 11-character YouTube video ID from various URL formats or raw ID.
    Handles standard watch URLs, short URLs, embeds, shorts, and live streams.
    """
    if not url_or_id or not isinstance(url_or_id, str):
        return None

    cleaned = url_or_id.strip()

    # Direct 11-char alphanumeric/dash/underscore ID
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", cleaned):
        return cleaned

    patterns = [
        r"(?:v=|\/v\/|embed\/|shorts\/|youtu\.be\/|\/e\/|live\/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]

    for pat in patterns:
        match = re.search(pat, cleaned)
        if match:
            return match.group(1)

    return None


def format_timestamp(seconds: float) -> str:
    """Converts a duration in seconds into MM:SS or HH:MM:SS format."""
    total_seconds = int(max(0, seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def fetch_video_metadata(video_id: str) -> Dict[str, Any]:
    """
    Fetches video metadata (title, author, thumbnail, duration) using YouTube oEmbed
    with yt-dlp fallback. Fast and reliable.
    """
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    metadata: Dict[str, Any] = {
        "video_id": video_id,
        "url": video_url,
        "title": f"YouTube Video ({video_id})",
        "author": "YouTube Creator",
        "thumbnail_url": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        "duration_seconds": 0,
        "duration_formatted": "Unknown",
    }

    # Primary: NoEmbed / YouTube oEmbed endpoint
    try:
        oembed_url = f"https://noembed.com/embed?url={video_url}"
        req = urllib.request.Request(
            oembed_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
            if data.get("title"):
                metadata["title"] = data.get("title")
            if data.get("author_name"):
                metadata["author"] = data.get("author_name")
            if data.get("thumbnail_url"):
                metadata["thumbnail_url"] = data.get("thumbnail_url")
    except Exception:
        pass

    # Secondary: Direct YouTube oEmbed
    if metadata["title"] == f"YouTube Video ({video_id})":
        try:
            yt_oembed = f"https://www.youtube.com/oembed?url={video_url}&format=json"
            req = urllib.request.Request(
                yt_oembed,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            )
            with urllib.request.urlopen(req, timeout=5) as response:
                data = json.loads(response.read().decode("utf-8"))
                if data.get("title"):
                    metadata["title"] = data.get("title")
                if data.get("author_name"):
                    metadata["author"] = data.get("author_name")
                if data.get("thumbnail_url"):
                    metadata["thumbnail_url"] = data.get("thumbnail_url")
        except Exception:
            pass

    # Tertiary: yt-dlp metadata for duration and high-res details
    try:
        import yt_dlp
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extractor_args": {"youtube": {"player_client": ["android", "ios", "web"]}},
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            if info:
                metadata["title"] = info.get("title") or metadata["title"]
                metadata["author"] = info.get("uploader") or info.get("channel") or metadata["author"]
                metadata["thumbnail_url"] = info.get("thumbnail") or metadata["thumbnail_url"]
                dur = info.get("duration")
                if dur:
                    metadata["duration_seconds"] = int(dur)
                    metadata["duration_formatted"] = format_timestamp(dur)
    except Exception:
        pass

    return metadata


def _extract_via_youtube_transcript_api(video_id: str) -> Optional[List[Dict[str, Any]]]:
    """
    Tier 1: Uses youtube_transcript_api (supports modern v1.2+ API and legacy methods).
    Includes auto-translation to English if captions are only in another language.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        ytt = YouTubeTranscriptApi()

        # Modern 1.2+ fetch with language preference
        try:
            transcript_data = ytt.fetch(video_id, languages=["en", "en-US", "en-GB", "en-CA", "en-IN"])
            snippets = getattr(transcript_data, "snippets", transcript_data)
            segments = []
            for s in snippets:
                text = (getattr(s, "text", "") or (s.get("text") if isinstance(s, dict) else "") or "").strip()
                start = getattr(s, "start", 0.0) if not isinstance(s, dict) else s.get("start", 0.0)
                dur = getattr(s, "duration", 0.0) if not isinstance(s, dict) else s.get("duration", 0.0)
                if text:
                    segments.append({
                        "text": text,
                        "start": float(start),
                        "duration": float(dur),
                        "timestamp": format_timestamp(float(start)),
                    })
            if segments:
                return segments
        except Exception:
            pass

        # Try list method to inspect all available tracks
        try:
            transcript_list = ytt.list(video_id) if hasattr(ytt, "list") else YouTubeTranscriptApi.list_transcripts(video_id)
            target_transcript = None

            # 1. Look for English manual/generated
            try:
                target_transcript = transcript_list.find_transcript(["en", "en-US", "en-GB", "en-CA", "en-IN"])
            except Exception:
                pass

            # 2. Look for any manual non-generated
            if not target_transcript:
                for t in transcript_list:
                    if not getattr(t, "is_generated", False):
                        target_transcript = t
                        break

            # 3. Look for any generated
            if not target_transcript:
                for t in transcript_list:
                    target_transcript = t
                    break

            if target_transcript:
                # If non-English, try translating to English if possible
                try:
                    if hasattr(target_transcript, "is_translatable") and target_transcript.is_translatable:
                        target_transcript = target_transcript.translate("en")
                except Exception:
                    pass

                fetched = target_transcript.fetch()
                snippets = getattr(fetched, "snippets", fetched)
                segments = []
                for s in snippets:
                    text = (getattr(s, "text", "") or (s.get("text") if isinstance(s, dict) else "") or "").strip()
                    start = getattr(s, "start", 0.0) if not isinstance(s, dict) else s.get("start", 0.0)
                    dur = getattr(s, "duration", 0.0) if not isinstance(s, dict) else s.get("duration", 0.0)
                    if text:
                        segments.append({
                            "text": text,
                            "start": float(start),
                            "duration": float(dur),
                            "timestamp": format_timestamp(float(start)),
                        })
                if segments:
                    return segments
        except Exception:
            pass

    except Exception:
        pass

    return None


def _extract_via_ytdlp_subtitles(video_id: str) -> Optional[List[Dict[str, Any]]]:
    """
    Tier 2: Extracts subtitles using yt-dlp with mobile client simulation,
    which bypasses YouTube IP / bot challenge screens and parses JSON3 / VTT formats.
    """
    import yt_dlp
    video_url = f"https://www.youtube.com/watch?v={video_id}"

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extractor_args": {"youtube": {"player_client": ["android", "ios", "web"]}},
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            subtitles = info.get("subtitles") or {}
            auto_subs = info.get("automatic_captions") or {}

            # Prioritize English subtitles
            selected_sub = None
            for lang_key in ["en", "en-orig", "en-US", "en-GB", "en-CA", "en-IN"]:
                if lang_key in subtitles:
                    selected_sub = subtitles[lang_key]
                    break
                if lang_key in auto_subs:
                    selected_sub = auto_subs[lang_key]
                    break

            if not selected_sub and subtitles:
                selected_sub = list(subtitles.values())[0]
            elif not selected_sub and auto_subs:
                selected_sub = list(auto_subs.values())[0]

            if not selected_sub:
                return None

            # Prefer json3 format for structured timestamps
            json3_entry = next((f for f in selected_sub if f.get("ext") == "json3"), None)
            vtt_entry = next((f for f in selected_sub if f.get("ext") == "vtt"), None)
            sub_url = json3_entry["url"] if json3_entry else (vtt_entry["url"] if vtt_entry else selected_sub[0]["url"])

            req = urllib.request.Request(
                sub_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            )
            with urllib.request.urlopen(req, timeout=12) as response:
                content_bytes = response.read()

            # Attempt JSON3 parsing
            try:
                sub_data = json.loads(content_bytes.decode("utf-8"))
                events = sub_data.get("events", [])
                segments = []
                for ev in events:
                    tStartMs = ev.get("tStartMs", 0)
                    dDurationMs = ev.get("dDurationMs", 0)
                    segs = ev.get("segs", [])
                    text_parts = [s.get("utf8", "") for s in segs]
                    line_text = "".join(text_parts).replace("\n", " ").strip()
                    if line_text:
                        start_sec = tStartMs / 1000.0
                        dur_sec = dDurationMs / 1000.0
                        segments.append({
                            "text": line_text,
                            "start": start_sec,
                            "duration": dur_sec,
                            "timestamp": format_timestamp(start_sec),
                        })
                if segments:
                    return segments
            except Exception:
                pass

            # Fallback: Parse WebVTT text
            vtt_text = content_bytes.decode("utf-8", errors="ignore")
            vtt_pattern = re.compile(
                r"(\d{2}:)?(\d{2}):(\d{2})[\.,](\d{3})\s*-->\s*(\d{2}:)?(\d{2}):(\d{2})[\.,](\d{3})\s*\n(.*?)(?=\n\n|\Z)",
                re.DOTALL
            )
            vtt_segments = []
            for m in vtt_pattern.finditer(vtt_text):
                h1, m1, s1, ms1 = m.group(1), m.group(2), m.group(3), m.group(4)
                start_s = (int(h1[:-1]) if h1 else 0) * 3600 + int(m1) * 60 + int(s1) + int(ms1) / 1000.0
                body = re.sub(r"<[^>]+>", "", m.group(9)).replace("\n", " ").strip()
                if body:
                    vtt_segments.append({
                        "text": body,
                        "start": start_s,
                        "duration": 3.0,
                        "timestamp": format_timestamp(start_s),
                    })
            if vtt_segments:
                return vtt_segments
    except Exception:
        pass

    return None


def _compress_audio_to_mono_mp3(input_path: str, output_path: str, ffmpeg_bin: str) -> bool:
    """
    Compresses input audio to 32kbps 16kHz mono MP3.
    This creates tiny audio files (~14MB for an entire 1-hour video).
    """
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", input_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        output_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0


def _get_audio_duration_seconds(file_path: str, ffmpeg_bin: str) -> float:
    """Estimates audio duration in seconds via ffmpeg."""
    cmd = [ffmpeg_bin, "-i", file_path]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    match = re.search(r"Duration:\s*(\d{2}):(\d{2}):(\d{2}\.\d+)", res.stderr)
    if match:
        h, m, s = match.groups()
        return int(h) * 3600 + int(m) * 60 + float(s)
    # Estimate from file size at 32kbps (4000 bytes/sec)
    return os.path.getsize(file_path) / 4000.0


def _slice_audio_chunk(
    input_path: str,
    output_path: str,
    start_sec: float,
    duration_sec: float,
    ffmpeg_bin: str
) -> bool:
    """Extracts a slice of audio using ffmpeg."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-i", input_path,
        "-c", "copy",
        output_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0


def _transcribe_audio_file_with_groq(client: Any, file_path: str) -> List[Dict[str, Any]]:
    """Transcribes an audio file (<24MB) with Groq Whisper API."""
    with open(file_path, "rb") as af:
        audio_bytes = af.read()

    # Try whisper-large-v3-turbo first, fallback to whisper-large-v3
    for model_name in ["whisper-large-v3-turbo", "whisper-large-v3"]:
        try:
            transcription = client.audio.transcriptions.create(
                file=(os.path.basename(file_path), audio_bytes),
                model=model_name,
                response_format="verbose_json",
            )
            raw_segments = getattr(transcription, "segments", []) or []
            segments = []
            for seg in raw_segments:
                if isinstance(seg, dict):
                    start = float(seg.get("start", 0.0))
                    end = float(seg.get("end", start))
                    text = (seg.get("text") or "").strip()
                else:
                    start = float(getattr(seg, "start", 0.0))
                    end = float(getattr(seg, "end", start))
                    text = (getattr(seg, "text", "") or "").strip()
                if text:
                    segments.append({
                        "text": text,
                        "start": start,
                        "duration": max(0.0, end - start),
                        "timestamp": format_timestamp(start),
                    })
            if segments:
                return segments
            elif getattr(transcription, "text", ""):
                return [{
                    "text": transcription.text.strip(),
                    "start": 0.0,
                    "duration": 5.0,
                    "timestamp": format_timestamp(0.0),
                }]
        except Exception:
            continue

    raise RuntimeError("Whisper transcription failed across all available Whisper models.")


def _transcribe_with_groq_whisper(
    video_id: str, groq_api_key: str
) -> Dict[str, Any]:
    """
    Tier 3 fallback: downloads audio via yt-dlp, compresses to 32kbps mono mp3,
    and slices into chunks if duration > 90 min (handling videos of ANY duration: 10m, 1hr, 2hr+).
    """
    import yt_dlp
    from groq import Groq

    video_url = f"https://www.youtube.com/watch?v={video_id}"
    ffmpeg_bin = get_ffmpeg_binary()

    with tempfile.TemporaryDirectory() as temp_dir:
        raw_audio_template = os.path.join(temp_dir, "raw_audio.%(ext)s")
        ydl_opts = {
            "format": "ba[abr<=64]/139/249/ba[ext=m4a]/ba/b",
            "outtmpl": raw_audio_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "extractor_args": {"youtube": {"player_client": ["android", "ios", "web"]}},
        }
        if ffmpeg_bin:
            ydl_opts["ffmpeg_location"] = ffmpeg_bin

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        downloaded_files = [
            os.path.join(temp_dir, f)
            for f in os.listdir(temp_dir)
            if os.path.isfile(os.path.join(temp_dir, f)) and f.startswith("raw_audio")
        ]

        if not downloaded_files:
            raise RuntimeError("Audio download failed. No audio file could be retrieved.")

        raw_path = downloaded_files[0]
        client = Groq(api_key=groq_api_key)

        # Compress to mono 32kbps mp3 if ffmpeg is available
        compressed_path = os.path.join(temp_dir, "compressed_audio.mp3")
        working_audio_path = raw_path

        if ffmpeg_bin and _compress_audio_to_mono_mp3(raw_path, compressed_path, ffmpeg_bin):
            working_audio_path = compressed_path

        file_size_mb = os.path.getsize(working_audio_path) / (1024 * 1024)

        # If audio is <= 24MB, transcribe directly in one go
        if file_size_mb <= 24.0:
            segments = _transcribe_audio_file_with_groq(client, working_audio_path)
            full_text = " ".join(s["text"] for s in segments)
            return {
                "segments": segments,
                "full_text": full_text,
                "method": "groq_whisper_fallback",
            }

        # If audio is > 24MB (very long video, e.g. 2 hours+), chunk into 20-minute slices
        if not ffmpeg_bin:
            raise RuntimeError(
                f"Audio file is {file_size_mb:.1f}MB, which exceeds the 25MB Groq Whisper limit. "
                "FFmpeg is required to slice ultra-long audio files."
            )

        total_sec = _get_audio_duration_seconds(working_audio_path, ffmpeg_bin)
        chunk_len_sec = 1200.0  # 20 minutes per slice (~4.8MB per slice at 32kbps)
        num_chunks = math.ceil(total_sec / chunk_len_sec)

        all_segments = []
        for i in range(num_chunks):
            start_sec = i * chunk_len_sec
            chunk_file = os.path.join(temp_dir, f"slice_{i}.mp3")
            if _slice_audio_chunk(working_audio_path, chunk_file, start_sec, chunk_len_sec, ffmpeg_bin):
                chunk_segs = _transcribe_audio_file_with_groq(client, chunk_file)
                for s in chunk_segs:
                    s["start"] += start_sec
                    s["timestamp"] = format_timestamp(s["start"])
                    all_segments.append(s)

        if not all_segments:
            raise RuntimeError("Audio chunking transcription returned no valid spoken text.")

        full_text = " ".join(s["text"] for s in all_segments)
        return {
            "segments": all_segments,
            "full_text": full_text,
            "method": "groq_whisper_chunked",
        }


def fetch_transcript(
    url_or_id: str, groq_api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Robust multi-tier transcript fetcher for any video duration:
    1. youtube-transcript-api (direct + multi-language + auto-translate)
    2. yt-dlp subtitle extractor (bypasses bot/IP challenge, multi-format)
    3. yt-dlp audio download + ffmpeg compression + Groq Whisper API (handles 1hr - 3hr+ videos)
    """
    video_id = extract_video_id(url_or_id)
    if not video_id:
        return {
            "success": False,
            "error": f"Invalid YouTube URL or Video ID: '{url_or_id}'. Please enter a valid YouTube link.",
            "video_id": None,
            "metadata": {},
            "segments": [],
            "full_text": "",
            "timestamped_text": "",
            "method": "none",
        }

    metadata = fetch_video_metadata(video_id)
    raw_segments: List[Dict[str, Any]] = []
    extraction_method = "youtube_transcript_api"

    # Tier 1: youtube-transcript-api
    raw_segments = _extract_via_youtube_transcript_api(video_id) or []

    # Tier 2: yt-dlp direct subtitle extraction
    if not raw_segments:
        ytdlp_segs = _extract_via_ytdlp_subtitles(video_id)
        if ytdlp_segs:
            raw_segments = ytdlp_segs
            extraction_method = "yt_dlp_subtitles"

    # Tier 3: Audio download + Groq Whisper API with ffmpeg compression & chunking
    if not raw_segments:
        key = groq_api_key or os.getenv("GROQ_API_KEY")
        if key:
            try:
                whisper_res = _transcribe_with_groq_whisper(video_id, key)
                raw_segments = whisper_res["segments"]
                extraction_method = whisper_res.get("method", "groq_whisper_fallback")
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Captions unavailable and Whisper transcription encountered an issue: {str(e)}",
                    "video_id": video_id,
                    "metadata": metadata,
                    "segments": [],
                    "full_text": "",
                    "timestamped_text": "",
                    "method": "failed",
                }
        else:
            return {
                "success": False,
                "error": "No subtitles found for this video. Please provide a GROQ_API_KEY in .env to enable automated Whisper audio transcription.",
                "video_id": video_id,
                "metadata": metadata,
                "segments": [],
                "full_text": "",
                "timestamped_text": "",
                "method": "failed",
            }

    if not raw_segments:
        return {
            "success": False,
            "error": "No spoken words or transcript snippets could be extracted from this video.",
            "video_id": video_id,
            "metadata": metadata,
            "segments": [],
            "full_text": "",
            "timestamped_text": "",
            "method": "failed",
        }

    # Update metadata duration if not yet populated
    if metadata.get("duration_seconds", 0) <= 0 and raw_segments:
        last_seg = raw_segments[-1]
        calc_dur = int(last_seg.get("start", 0) + last_seg.get("duration", 0))
        metadata["duration_seconds"] = calc_dur
        metadata["duration_formatted"] = format_timestamp(calc_dur)

    full_text = " ".join(seg["text"] for seg in raw_segments)

    # Group segments into paragraphs (~30-45 seconds each) with timestamp markers
    timestamped_blocks = []
    current_block_texts = []
    current_start_ts = raw_segments[0]["timestamp"]
    last_start = raw_segments[0]["start"]

    for seg in raw_segments:
        if (seg["start"] - last_start) >= 35 and current_block_texts:
            timestamped_blocks.append(
                f"[{current_start_ts}] " + " ".join(current_block_texts)
            )
            current_block_texts = [seg["text"]]
            current_start_ts = seg["timestamp"]
            last_start = seg["start"]
        else:
            current_block_texts.append(seg["text"])

    if current_block_texts:
        timestamped_blocks.append(
            f"[{current_start_ts}] " + " ".join(current_block_texts)
        )

    timestamped_text = "\n\n".join(timestamped_blocks)

    return {
        "success": True,
        "error": None,
        "video_id": video_id,
        "metadata": metadata,
        "segments": raw_segments,
        "full_text": full_text,
        "timestamped_text": timestamped_text,
        "method": extraction_method,
    }
