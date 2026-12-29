import os
import subprocess
from typing import List, Dict, Optional

# ── Font configuration ─────────────────────────────────────────────────────
_DEFAULT_CAIRO = os.path.join(
    os.path.dirname(__file__), "..", "fonts", "Cairo-Regular.ttf"
)
_WINDOWS_TAHOMA = r"C:\Windows\Fonts\tahoma.ttf"

def _resolve_font(font_path: Optional[str] = None) -> str:
    """Return an absolute path to a usable Arabic font."""
    if font_path and os.path.isfile(font_path):
        return os.path.abspath(font_path)
    env_font = os.getenv("ARABIC_FONT_PATH", "")
    if env_font and os.path.isfile(env_font):
        return env_font
    if os.path.isfile(_WINDOWS_TAHOMA):
        return _WINDOWS_TAHOMA
    if os.path.isfile(_DEFAULT_CAIRO):
        return os.path.abspath(_DEFAULT_CAIRO)
    raise FileNotFoundError("No Arabic font found.")

# ── SRT / ASS helpers ─────────────────────────────────────────────────────

def _seconds_to_ass_time(seconds: float) -> str:
    """Convert float seconds → ASS timestamp h:mm:ss.cs (centiseconds)."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

def build_ass_file(
    segments: List[Dict],
    out_path: str,
    font_name: str = "Tahoma",
    font_size: int = 110,
    primary_colour: str = "&H00FFFFFF",  # white text
    outline_colour: str = "&H00000000",  # black outline
    margin_v: int = 250,                 # pixels from bottom edge
) -> str:
    """Write an .ass subtitle file with RAW RTL Arabic.
    libass handles all text shaping, bidi reversal, and word wrapping natively.
    """
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Arabic,{font_name},{font_size},{primary_colour},&H000000FF,{outline_colour},&H80000000,-1,0,0,0,100,100,0,0,1,5,3,2,20,20,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for seg in segments:
        start = _seconds_to_ass_time(float(seg.get("start", 0)))
        end = _seconds_to_ass_time(float(seg.get("end", 0)))
        
        # Pass the RAW Arabic text directly. libass + HarfBuzz shapes it perfectly.
        raw_text = str(seg.get("text", "")).strip()
        lines.append(f"Dialogue: 0,{start},{end},Arabic,,0,0,0,,{raw_text}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))
    return out_path

def _ffmpeg_escape(path: str) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        p = p[0] + "\\:" + p[2:]
    return p

def burn_arabic_subtitles(
    video_path: str,
    segments: List[Dict],
    out_path: str,
    font_path: Optional[str] = None,
    font_size: Optional[int] = 110,
) -> str:
    resolved_font = os.path.abspath(_resolve_font(font_path))
    font_name = os.path.splitext(os.path.basename(resolved_font))[0].split("-")[0]
    font_dir  = os.path.dirname(resolved_font)

    ass_path = os.path.abspath(out_path.replace(".mp4", ".ass"))
    build_ass_file(segments, ass_path, font_name=font_name, font_size=font_size or 110)

    ass_esc      = _ffmpeg_escape(ass_path)
    fontsdir_esc = _ffmpeg_escape(font_dir)
    vf_filter = f"ass='{ass_esc}':fontsdir='{fontsdir_esc}'"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-i", video_path,
        "-vf", vf_filter,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "copy",
        "-movflags", "+faststart",
        out_path,
    ]
    print(f"[subtitles/arabic] burning {len(segments)} segments via libass", flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(ass_path):
            os.remove(ass_path)
            
    print(f"[subtitles/arabic] written: {out_path}", flush=True)
    return out_path
