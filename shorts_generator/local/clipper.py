"""Local clipping: single-pass FFmpeg cut + stable center-crop.

For 9:16 vertical output the crop is always horizontally centred on the
source frame using the FFmpeg filter::

    crop=ih*(9/16):ih:(iw-ih*(9/16))/2:0

This gives a perfectly rock-steady result — no face tracking, no per-frame
panning, no jitter when the speaker gestures or moves their hands.
The cut and crop happen in a single FFmpeg pass (no intermediate file).
"""
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from ..config import LOCAL_OUTPUT_DIR

def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"




def _build_crop_filter(aspect_ratio: str) -> str:
    """Return the FFmpeg crop filter expression for the requested aspect ratio.

    For 9:16 (portrait / Shorts) the canonical centre-crop formula is::

        crop=ih*(9/16):ih:(iw-ih*(9/16))/2:0

    Which reads: width = frame_height × (9/16), height = frame_height,
    x-offset = (frame_width − crop_width) / 2, y-offset = 0.

    The x-offset is computed by FFmpeg at runtime so the formula works for
    any source resolution (720p, 1080p, 4K, …) without needing to probe the
    file first.
    """
    try:
        w_str, h_str = aspect_ratio.split(":")
        w_n, h_n = int(w_str), int(h_str)
    except (ValueError, AttributeError):
        w_n, h_n = 9, 16  # safe fallback

    # crop=out_w:out_h:x:y  (all expressions evaluated by FFmpeg)
    # out_w  = ih * (w_n/h_n)          — portrait width derived from full height
    # out_h  = ih                      — keep the full height
    # x      = (iw - out_w) / 2        — centre horizontally
    # y      = 0                       — top-aligned (suits talking-head sermons)
    return f"crop=ih*({w_n}/{h_n}):ih:(iw-ih*({w_n}/{h_n}))/2:0"


def _cut_and_crop(source_path: str, start: float, end: float, out_path: str, aspect_ratio: str) -> str:
    """Single-pass FFmpeg: cut the time range AND apply the stable centre crop.

    Combining the operations in one pass avoids an intermediate file and a
    second full re-encode, cutting processing time roughly in half.

    The crop filter is a static mathematical expression — no per-frame face
    detection, no smoothing, no panning.  The result is perfectly stable.
    """
    crop_filter = _build_crop_filter(aspect_ratio)
    # force even dimensions so libx264 never complains about odd-size frames
    vf = f"{crop_filter},scale=trunc(iw/2)*2:trunc(ih/2)*2"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}",          # seek BEFORE -i for fast, accurate start
        "-to", f"{end:.3f}",
        "-i", source_path,
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",      # web-friendly moov atom placement
        out_path,
    ]
    print(f"[clip/local] ffmpeg cut+crop {start:.1f}s→{end:.1f}s aspect={aspect_ratio}", flush=True)
    subprocess.run(cmd, check=True)
    return out_path


def crop_clip_local(
    source_path: str,
    start_time: float,
    end_time: float,
    aspect_ratio: str,
    out_path: str,
) -> str:
    """Cut + stable-centre-crop one highlight in a single FFmpeg pass.

    The old two-stage approach (cut → opencv reframe → mux) is replaced by a
    single ``ffmpeg`` call that seeks, cuts, and crops atomically.  This is
    both faster and jitter-free.
    """
    # Ensure the output directory exists (Path.parent handles Windows paths).
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    _cut_and_crop(source_path, start_time, end_time, out_path, aspect_ratio)
    return out_path


def crop_highlights_local(
    source_path: str,
    highlights: List[Dict],
    aspect_ratio: str = "9:16",
    out_dir: Optional[str] = None,
    subtitle_segments: Optional[List[Dict]] = None,
    font_path: Optional[str] = None,
    auto_subtitles: bool = True,
) -> List[Dict]:
    """Crop every highlight and optionally burn Arabic RTL subtitles.

    Parameters
    ----------
    source_path:
        Local path to the downloaded source video.
    highlights:
        List of highlight dicts from the LLM (must contain start_time, end_time).
    aspect_ratio:
        Target aspect ratio string, e.g. ``"9:16"``.
    out_dir:
        Directory to write output files.  Defaults to ``LOCAL_OUTPUT_DIR``.
    subtitle_segments:
        If provided, full transcript segment list ``[{start, end, text}, ...]``.
        Only segments that fall within each clip’s time window are burned in.
        Pass ``None`` (default) to skip subtitle burning.
    font_path:
        Absolute path to a ``.ttf`` Arabic font (e.g. ``fonts/Cairo-Regular.ttf``).
        Falls back to the resolver in ``arabic_subtitles`` when ``None``.
    """
    out_dir = out_dir or LOCAL_OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Lazy-import so the subtitle module is optional when subtitles are not needed.
    _burn_fn = None
    if subtitle_segments is not None:
        try:
            from ..arabic_subtitles import burn_arabic_subtitles  # type: ignore
            _burn_fn = burn_arabic_subtitles
        except Exception as _import_err:
            print(f"[clip/local] WARNING: could not import arabic_subtitles ({_import_err}); "
                  "subtitles will be skipped.", flush=True)

    results: List[Dict] = []
    for i, h in enumerate(highlights, 1):
        # Windows-safe path joining via pathlib
        out_path = str(Path(out_dir) / f"short_{i:02d}.mp4")
        print(f"[clip/local] {i}/{len(highlights)}: {h.get('title', '(مقطع روحي)')}", flush=True)
        try:
            crop_clip_local(
                source_path,
                float(h["start_time"]),
                float(h["end_time"]),
                aspect_ratio,
                out_path,
            )

            final_path = out_path  # may be updated to the subtitled version below

            # ── Subtitle burning ────────────────────────────────────────────────────────────────
            if subtitle_segments is not None:
                clip_start = float(h["start_time"])
                clip_end = float(h["end_time"])

                # Keep only segments that overlap this clip’s window and
                # re-offset their timestamps so 0 = start of clip.
                clip_segs = [
                    {
                        "start": max(0.0, s["start"] - clip_start),
                        "end":   min(clip_end - clip_start, s["end"] - clip_start),
                        "text":  s["text"],
                    }
                    for s in subtitle_segments
                    if s["end"] > clip_start and s["start"] < clip_end
                ]

                if clip_segs:
                    # Write SRT to disk so it can be edited in the UI
                    srt_path = Path(out_dir) / f"short_{i:02d}.srt"
                    with open(srt_path, "w", encoding="utf-8-sig") as f:
                        for idx, s in enumerate(clip_segs, 1):
                            start_str = _format_srt_timestamp(s["start"])
                            end_str = _format_srt_timestamp(s["end"])
                            f.write(f"{idx}\n{start_str} --> {end_str}\n{s['text']}\n\n")

                    if auto_subtitles and _burn_fn is not None:
                        sub_path = str(Path(out_dir) / f"short_{i:02d}_subtitled.mp4")
                        try:
                            _burn_fn(
                                video_path=out_path,
                                segments=clip_segs,
                                out_path=sub_path,
                                font_path=font_path,
                            )
                            final_path = sub_path
                            print(f"[clip/local] subtitles burned → {sub_path}", flush=True)
                        except Exception as sub_err:
                            print(f"[clip/local] subtitle burn failed for clip {i}: {sub_err}", flush=True)
                            # final_path stays as the un-subtitled crop
                else:
                    print(f"[clip/local] no subtitle segments overlap clip {i}; skipping burn",
                          flush=True)

            results.append({**h, "clip_url": final_path})

        except Exception as e:
            print(f"[clip/local] {i} failed: {e}", flush=True)
            results.append({**h, "clip_url": None, "error": str(e)})

    return results
