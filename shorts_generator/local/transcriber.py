"""Local transcription via faster-whisper.

Reads a local media file and returns the same shape the highlight generator
expects: {duration, segments[start, end, text]}.
"""
import os
import re
from pathlib import Path
from typing import Dict, Optional

from ..config import LOCAL_OUTPUT_DIR, LOCAL_WHISPER_DEVICE, LOCAL_WHISPER_MODEL


def _transcript_cache_path(media_path: str) -> Path:
    """Return the .srt cache path for a media file."""
    cache_dir = Path(LOCAL_OUTPUT_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / (Path(media_path).stem + ".srt")


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _parse_srt_timestamp(value: str) -> float:
    match = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})", value.strip())
    if not match:
        raise ValueError(f"Invalid SRT timestamp: {value!r}")
    hours, minutes, seconds, millis = map(int, match.groups())
    return hours * 3600 + minutes * 60 + seconds + (millis / 1000.0)


def _write_srt_cache(media_path: str, transcript: Dict) -> Path:
    cache_path = _transcript_cache_path(media_path)
    lines = []
    for idx, segment in enumerate(transcript.get("segments", []), start=1):
        start = _format_srt_timestamp(float(segment["start"]))
        end = _format_srt_timestamp(float(segment["end"]))
        text = str(segment.get("text", "")).strip().replace("\r", "").replace("\n", " ")
        lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")

    cache_path.write_text("\n".join(lines), encoding="utf-8")
    return cache_path


def _load_srt_cache(cache_path: Path) -> Dict:
    content = cache_path.read_text(encoding="utf-8-sig").strip()
    if not content:
        return {"duration": 0.0, "segments": []}

    segments = []
    for block in re.split(r"\n\s*\n", content):
        lines = [line.strip("\ufeff") for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if "-->" not in lines[0] and len(lines) > 1 and "-->" in lines[1]:
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        start_raw, end_raw = [part.strip() for part in lines[0].split("-->", 1)]
        text = "\n".join(lines[1:]).strip()
        segments.append(
            {
                "start": _parse_srt_timestamp(start_raw),
                "end": _parse_srt_timestamp(end_raw),
                "text": text,
            }
        )

    duration = segments[-1]["end"] if segments else 0.0
    return {"duration": duration, "segments": segments}


def _resolve_device() -> str:
    if LOCAL_WHISPER_DEVICE != "auto":
        return LOCAL_WHISPER_DEVICE
    try:
        import torch  # type: ignore
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _transcribe_groq(media_path: str, language: str) -> Dict:
    import subprocess
    from groq import Groq
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required when LOCAL_WHISPER_MODEL=groq")

    print("[transcribe/groq] Compressing audio for Groq API...", flush=True)
    tmp_audio = Path(LOCAL_OUTPUT_DIR) / "tmp_groq_audio.mp3"
    subprocess.run([
        "ffmpeg", "-y", "-i", media_path,
        "-vn", "-ar", "16000", "-ac", "1", "-b:a", "32k",
        str(tmp_audio)
    ], check=True, capture_output=True)

    print("[transcribe/groq] Sending to Groq whisper-large-v3...", flush=True)
    client = Groq(api_key=api_key)
    with open(tmp_audio, "rb") as f:
        transcription = client.audio.transcriptions.create(
            file=(tmp_audio.name, f.read()),
            model="whisper-large-v3",
            prompt="مصري عربي عاميه",
            response_format="verbose_json",
            language=language
        )
    
    data = transcription.model_dump()
    
    segments = []
    # Groq's API might return segments a bit long, so we can't do word-level,
    # but we will just map them directly.
    for s in data.get("segments", []):
        segments.append({
            "start": float(s["start"]),
            "end": float(s["end"]),
            "text": s["text"].strip(),
        })
        
    duration = float(data.get("duration", 0.0)) or (segments[-1]["end"] if segments else 0.0)
    print(f"[transcribe/groq] {len(segments)} segments, {duration:.0f}s of audio", flush=True)
    transcript = {"duration": duration, "segments": segments}
    
    cache_path = _write_srt_cache(media_path, transcript)
    print(f"[transcribe/groq] wrote cache: {cache_path}", flush=True)
    
    tmp_audio.unlink(missing_ok=True)
    return transcript


def transcribe_local(media_path: str, language: Optional[str] = None) -> Dict:
    """Run faster-whisper on a local file path, caching the result as .srt."""
    cache_path = _transcript_cache_path(media_path)
    if cache_path.exists():
        source_mtime = os.path.getmtime(media_path)
        cache_mtime = cache_path.stat().st_mtime
        if cache_mtime >= source_mtime:
            print(f"[transcribe/local] reusing cached transcript: {cache_path}", flush=True)
            cached = _load_srt_cache(cache_path)
            print(
                f"[transcribe/local] {len(cached['segments'])} cached segments, "
                f"{cached['duration']:.0f}s of audio",
                flush=True,
            )
            return cached

    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "faster-whisper is required for --mode local. Install it with:\n"
            "    pip install -r requirements-local.txt"
        ) from e

    device = _resolve_device()
    compute_type = "float16" if device == "cuda" else "int8"
    # Force Arabic transcription for Egyptian Christian sermons.
    # Egyptian dialect (عامية مصرية) is a variant of Arabic; setting language="ar"
    # prevents faster-whisper from misidentifying it as another language and
    # generating hallucinated or disconnected output.
    effective_language = language if language is not None else "ar"
    if effective_language == "ar":
        print("[transcribe/local] language=ar forced (Egyptian Arabic sermon mode)", flush=True)
    else:
        print(f"[transcribe/local] language override: {effective_language}", flush=True)
        
    if LOCAL_WHISPER_MODEL.lower() == "groq":
        return _transcribe_groq(media_path, effective_language)
        
    print(f"[transcribe/local] faster-whisper model={LOCAL_WHISPER_MODEL} device={device}", flush=True)

    model = WhisperModel(LOCAL_WHISPER_MODEL, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        media_path,
        language=effective_language,
        beam_size=5,
        vad_filter=True,
        # Egyptian Arabic sermons benefit from NOT conditioning on previous text,
        # which can cause hallucination chaining in dialectal speech.
        condition_on_previous_text=False,
        initial_prompt="مصري عربي عاميه",
        word_timestamps=True,
    )

    segments = []
    for s in segments_iter:
        if not getattr(s, "words", None):
            # Fallback if words aren't available for some reason
            segments.append({
                "start": float(s.start),
                "end": float(s.end),
                "text": (s.text or "").strip(),
            })
            continue

        # Group words into chunks of max 3 words for fast-paced Shorts subtitles
        chunk_words = []
        for word_info in s.words:
            chunk_words.append(word_info)
            if len(chunk_words) == 3:
                segments.append({
                    "start": float(chunk_words[0].start),
                    "end": float(chunk_words[-1].end),
                    "text": " ".join([w.word.strip() for w in chunk_words])
                })
                chunk_words = []
        
        # Add any remaining words
        if chunk_words:
            segments.append({
                "start": float(chunk_words[0].start),
                "end": float(chunk_words[-1].end),
                "text": " ".join([w.word.strip() for w in chunk_words])
            })

    duration = float(getattr(info, "duration", 0.0)) or (segments[-1]["end"] if segments else 0.0)
    print(f"[transcribe/local] {len(segments)} segments, {duration:.0f}s of audio", flush=True)
    transcript = {"duration": duration, "segments": segments}
    cache_path = _write_srt_cache(media_path, transcript)
    print(f"[transcribe/local] wrote cache: {cache_path}", flush=True)
    return transcript
