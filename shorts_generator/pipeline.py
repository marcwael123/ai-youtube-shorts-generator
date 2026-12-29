"""End-to-end orchestrator.

Two modes:
  * mode="api"   (default) — MuAPI does download / transcribe / LLM / autocrop.
                              Fast, no local deps, pay-per-call.
  * mode="local"            — yt-dlp + faster-whisper + OpenAI or Gemini + ffmpeg.
                              Self-hosted, LLM_PROVIDER selects OpenAI or Gemini.
                              Arabic RTL subtitles are burned automatically when
                              ARABIC_FONT_PATH is set or fonts/Cairo-Regular.ttf
                              is present in the repo root.
"""
import os
from pathlib import Path
from typing import Dict, List, Optional

from .clipper import crop_highlights
from .config import ARABIC_FONT_PATH
from .downloader import download_youtube
from .highlights import call_muapi_llm, get_highlights
from .transcriber import transcribe

# Resolve the Cairo font bundled with the repo (fonts/Cairo-Regular.ttf).
# If ARABIC_FONT_PATH is set in .env it takes precedence; otherwise we fall
# back to the bundled font and finally let arabic_subtitles handle resolution.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUNDLED_FONT = _REPO_ROOT / "fonts" / "Cairo-Regular.ttf"


def _resolve_font_path() -> Optional[str]:
    """Return the best available Arabic font path, or None to let the module resolve."""
    if ARABIC_FONT_PATH and os.path.isfile(ARABIC_FONT_PATH):
        return ARABIC_FONT_PATH
    if _BUNDLED_FONT.is_file():
        return str(_BUNDLED_FONT)
    return None  # arabic_subtitles will try Tahoma / raise a clear error


def _run_local(
    youtube_url: str,
    num_clips: int,
    aspect_ratio: str,
    download_format: str,
    language: Optional[str],
    min_dur: int = 40,
    max_dur: int = 150,
    auto_subtitles: bool = True,
) -> Dict:
    from .local.clipper import crop_highlights_local
    from .local.downloader import download_youtube_local
    from .local.llm import call_local_llm
    from .local.transcriber import transcribe_local

    source_path = download_youtube_local(youtube_url, fmt=download_format)

    transcript = transcribe_local(source_path, language=language)
    if not transcript["segments"]:
        raise RuntimeError(
            "Whisper produced no segments. The video may have no detectable speech."
        )

    highlights_result = get_highlights(transcript, num_clips=num_clips, min_dur=min_dur, max_dur=max_dur, llm_fn=call_local_llm)
    all_highlights: List[Dict] = highlights_result.get("highlights", [])
    if not all_highlights:
        raise RuntimeError("Highlight generator returned zero clips.")

    top = sorted(all_highlights, key=lambda h: int(h.get("score", 0)), reverse=True)[:num_clips]
    print(f"[pipeline/local] cropping {len(top)} of {len(all_highlights)} candidates", flush=True)

    font_path = _resolve_font_path()
    if font_path:
        print(f"[pipeline/local] Arabic font: {font_path}", flush=True)
    else:
        print("[pipeline/local] No Arabic font found — subtitles will be skipped "
              "(set ARABIC_FONT_PATH in .env or drop Cairo-Regular.ttf in fonts/)", flush=True)

    from .config import LOCAL_OUTPUT_DIR
    video_stem = Path(source_path).stem
    if video_stem.startswith("source_"):
        video_stem = video_stem[7:]
    shorts_dir = os.path.join(LOCAL_OUTPUT_DIR, video_stem)
    os.makedirs(shorts_dir, exist_ok=True)
    print(f"[pipeline/local] Saving shorts to folder: {shorts_dir}", flush=True)

    shorts = crop_highlights_local(
        source_path,
        top,
        aspect_ratio=aspect_ratio,
        out_dir=shorts_dir,
        # Pass the full segment list so each clip gets subtitles only for its
        # own time window.  Pass None if no font is available to skip burning.
        subtitle_segments=transcript["segments"] if font_path else None,
        font_path=font_path,
        auto_subtitles=auto_subtitles,
    )

    return {
        "mode": "local",
        "source_video_url": source_path,
        "transcript": transcript,
        "highlights": all_highlights,
        "shorts": shorts,
    }


def _run_api(
    youtube_url: str,
    num_clips: int,
    aspect_ratio: str,
    download_format: str,
    language: Optional[str],
    min_dur: int = 40,
    max_dur: int = 150,
) -> Dict:
    source_url = download_youtube(youtube_url, fmt=download_format)

    transcript = transcribe(source_url, language=language)
    if not transcript["segments"]:
        raise RuntimeError(
            "Whisper produced no segments. The video may have no detectable speech."
        )

    highlights_result = get_highlights(transcript, num_clips=num_clips, min_dur=min_dur, max_dur=max_dur, llm_fn=call_muapi_llm)
    all_highlights: List[Dict] = highlights_result.get("highlights", [])
    if not all_highlights:
        raise RuntimeError("Highlight generator returned zero clips.")

    top = sorted(all_highlights, key=lambda h: int(h.get("score", 0)), reverse=True)[:num_clips]
    print(f"[pipeline] cropping {len(top)} of {len(all_highlights)} candidates", flush=True)

    shorts = crop_highlights(source_url, top, aspect_ratio=aspect_ratio)

    return {
        "mode": "api",
        "source_video_url": source_url,
        "transcript": transcript,
        "highlights": all_highlights,
        "shorts": shorts,
    }


def generate_shorts(
    youtube_url: str,
    num_clips: int = 3,
    aspect_ratio: str = "9:16",
    download_format: str = "720",
    language: Optional[str] = None,
    mode: str = "api",
    min_dur: int = 40,
    max_dur: int = 150,
    auto_subtitles: bool = True,
) -> Dict:
    """Run the full pipeline and return a structured result.

    Args:
        youtube_url: source URL.
        num_clips: how many shorts to render.
        aspect_ratio: e.g. "9:16", "1:1".
        download_format: source resolution ("360" / "480" / "720" / "1080").
        language: ISO-639-1 to force Whisper language detection.
        mode: "api" (default, MuAPI) or "local" (yt-dlp + faster-whisper +
            OpenAI or Gemini + ffmpeg).

    Returns:
        {
          "mode": "api" | "local",
          "source_video_url": str,   # hosted URL (api) or local path (local)
          "transcript": {...},
          "highlights": [...],       # all candidates ranked
          "shorts": [...],           # top `num_clips` with clip_url / local path
        }
    """
    mode = (mode or "api").lower()
    if mode == "local":
        return _run_local(
            youtube_url, num_clips, aspect_ratio, download_format, language, min_dur, max_dur, auto_subtitles
        )
    if mode == "api":
        return _run_api(
            youtube_url, num_clips, aspect_ratio, download_format, language, min_dur, max_dur
        )
    raise ValueError(f"Unknown mode: {mode!r}. Use 'api' or 'local'.")
