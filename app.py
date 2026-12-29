"""
Flask web server for AI YouTube Shorts Generator UI.
Provides endpoints to run the pipeline, manage clips, edit SRT subtitles,
adjust cut times, and re-burn subtitles on demand.
"""
import io
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from flask_cors import CORS

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(BASE_DIR / "ui"), static_url_path="")
CORS(app)

# ── in-memory pipeline log (SSE) ──────────────────────────────────────────
_log_lock   = threading.Lock()
_log_lines  : list[str] = []
_log_event  = threading.Event()
_pipeline_running = False


def _append_log(line: str):
    with _log_lock:
        _log_lines.append(line)
    _log_event.set()


# ═══════════════════════════════════════════════════════════════════════════
#  STATIC UI
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(str(BASE_DIR / "ui"), "index.html")


# ═══════════════════════════════════════════════════════════════════════════
#  PIPELINE  —  run main.py in a subprocess and stream logs
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/run", methods=["POST"])
def run_pipeline():
    global _pipeline_running, _log_lines
    if _pipeline_running:
        return jsonify({"error": "Pipeline already running"}), 409

    data        = request.json or {}
    video_path  = data.get("video_path", "")
    num_clips   = int(data.get("num_clips", 3))
    aspect      = data.get("aspect_ratio", "9:16")
    auto_sub    = data.get("auto_subtitles", True)

    if not video_path:
        return jsonify({"error": "video_path is required"}), 400

    with _log_lock:
        _log_lines = []
    _log_event.clear()

    def _run():
        global _pipeline_running
        _pipeline_running = True
        try:
            if sys.platform == "win32":
                python = str(BASE_DIR / "venv" / "Scripts" / "python.exe")
            else:
                python = str(BASE_DIR / "venv" / "bin" / "python")
            
            if not Path(python).exists():
                python = sys.executable
            min_dur = data.get("min_dur", 40)
            max_dur = data.get("max_dur", 150)
            cmd = [
                python, str(BASE_DIR / "main.py"),
                video_path,
                "--mode", "local",
                "--num-clips", str(num_clips),
                "--aspect-ratio", aspect,
                "--min-dur", str(min_dur),
                "--max-dur", str(max_dur),
                "--output-json", str(OUTPUT_DIR / "highlights.json")
            ]
            if not auto_sub:
                cmd.append("--no-subtitles")
            _append_log(f"▶ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(BASE_DIR),
            )
            for line in proc.stdout:
                _append_log(line.rstrip())
            proc.wait()
            _append_log(f"__DONE__:{proc.returncode}")
        except Exception as exc:
            _append_log(f"__ERROR__:{exc}")
        finally:
            _pipeline_running = False

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "started"})


@app.route("/api/run/status")
def run_status():
    return jsonify({"running": _pipeline_running})


@app.route("/api/run/logs")
def stream_logs():
    """Server-Sent Events endpoint — streams new log lines to the browser."""
    sent = 0

    def generate():
        nonlocal sent
        while True:
            with _log_lock:
                lines = _log_lines[sent:]
            for line in lines:
                sent += 1
                yield f"data: {json.dumps(line)}\n\n"
                if line.startswith("__DONE__") or line.startswith("__ERROR__"):
                    return
            _log_event.wait(timeout=1)
            _log_event.clear()

    return Response(generate(), mimetype="text/event-stream")


# ═══════════════════════════════════════════════════════════════════════════
#  CLIPS  —  list & serve output video files
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/clips")
def list_clips():
    clips = []
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.suffix == ".mp4" and "_subtitled" in f.name:
            # derive a matching SRT file name
            stem  = f.stem.replace("_subtitled", "")
            # look for source SRT in output dir
            srt   = OUTPUT_DIR / (stem + ".srt")
            # also check for a matching wa3za.srt style cache
            clips.append({
                "id":       f.stem,
                "filename": f.name,
                "has_srt":  srt.exists(),
                "srt_name": srt.name if srt.exists() else None,
            })
    return jsonify(clips)


@app.route("/api/clips/meta")
def get_clips_meta():
    meta_path = OUTPUT_DIR / "highlights.json"
    if meta_path.exists():
        try:
            return jsonify(json.loads(meta_path.read_text(encoding="utf-8")))
        except:
            return jsonify({})
    return jsonify({})

@app.route("/api/clips/all")
def list_all_clips():
    """List all mp4 files (raw + subtitled) so user can re-trim."""
    files = []
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.suffix == ".mp4":
            files.append({
                "id":       f.stem,
                "filename": f.name,
                "size_mb":  round(f.stat().st_size / 1_048_576, 1),
            })
    return jsonify(files)


@app.route("/video/<path:filename>")
def serve_video(filename):
    return send_from_directory(str(OUTPUT_DIR), filename)


# ═══════════════════════════════════════════════════════════════════════════
#  SRT  —  read, save, list
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/srt/list")
def list_srts():
    srts = [f.name for f in sorted(OUTPUT_DIR.iterdir()) if f.suffix == ".srt"]
    return jsonify(srts)


@app.route("/api/srt/<filename>")
def get_srt(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        return jsonify({"error": "Not found"}), 404
    return jsonify({"content": path.read_text(encoding="utf-8-sig")})


@app.route("/api/srt/<filename>", methods=["POST"])
def save_srt(filename):
    path = OUTPUT_DIR / filename
    data = request.json or {}
    content = data.get("content", "")
    path.write_text(content, encoding="utf-8")
    return jsonify({"status": "saved"})


# ═══════════════════════════════════════════════════════════════════════════
#  RECUT  —  trim a clip to new start/end and optionally burn new SRT
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/recut", methods=["POST"])
def recut():
    data       = request.json or {}
    source     = data.get("source")           # path to source mp4 in output dir
    start      = float(data.get("start", 0))
    end        = float(data.get("end", 0))
    out_name   = data.get("out_name", "recut_output.mp4")
    srt_name   = data.get("srt_name")         # optional SRT to burn in
    font_path  = data.get("font_path")
    apply_crop = data.get("apply_crop", False)

    if not source:
        return jsonify({"error": "source is required"}), 400

    src_path = OUTPUT_DIR / source
    if not src_path.exists():
        # try absolute
        src_path = Path(source)
    if not src_path.exists():
        return jsonify({"error": f"Source not found: {source}"}), 404

    out_path = OUTPUT_DIR / out_name

    # Step 1: trim (and optionally crop)
    trim_tmp = OUTPUT_DIR / ("_tmp_" + out_name)
    
    vf_flag = []
    if apply_crop:
        # standard 9:16 center crop
        vf_flag = ["-vf", "crop=ih*(9/16):ih:(iw-ih*(9/16))/2:0,scale=trunc(iw/2)*2:trunc(ih/2)*2"]

    cmd_trim = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-to", f"{end:.3f}",
        "-i", str(src_path),
        *vf_flag,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(trim_tmp),
    ]
    try:
        subprocess.run(cmd_trim, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        return jsonify({"error": f"ffmpeg trim failed: {e.stderr.decode()}"}), 500

    # Step 2: burn SRT if provided
    if srt_name:
        srt_path = OUTPUT_DIR / srt_name
        if not srt_path.exists():
            return jsonify({"error": f"SRT not found: {srt_name}"}), 404

        # Recalculate subtitle timestamps to be relative to new start
        from shorts_generator.arabic_subtitles import burn_arabic_subtitles
        segments = _parse_srt_to_segments(srt_path.read_text(encoding="utf-8-sig"), start, end)
        if segments:
            try:
                burn_arabic_subtitles(
                    video_path=str(trim_tmp),
                    segments=segments,
                    out_path=str(out_path),
                    font_path=font_path,
                )
                trim_tmp.unlink(missing_ok=True)
            except Exception as e:
                trim_tmp.rename(out_path)
                return jsonify({"warning": str(e), "filename": out_name}), 200
        else:
            trim_tmp.rename(out_path)
    else:
        trim_tmp.rename(out_path)

    return jsonify({"status": "done", "filename": out_name})


def _parse_srt_to_segments(content: str, clip_start: float, clip_end: float):
    """Parse SRT text into segment dicts, keeping only those in [clip_start, clip_end]."""
    segments = []
    blocks   = re.split(r"\n\s*\n", content.strip())
    for block in blocks:
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        # skip index line if present
        ts_line = lines[0] if "-->" in lines[0] else (lines[1] if len(lines) > 1 else "")
        if "-->" not in ts_line:
            continue
        raw_s, raw_e = [p.strip() for p in ts_line.split("-->", 1)]
        t_start = _srt_ts(raw_s)
        t_end   = _srt_ts(raw_e)
        text    = " ".join(lines[2:] if "-->" in lines[0] else lines[2:]) or (
                  lines[-1] if "-->" not in lines[-1] else "")
        if t_end > clip_start and t_start < clip_end:
            segments.append({
                "start": max(0.0, t_start - clip_start),
                "end":   min(clip_end - clip_start, t_end - clip_start),
                "text":  text,
            })
    return segments


def _srt_ts(s: str) -> float:
    m = re.fullmatch(r"(\d+):(\d+):(\d+)[,.](\d+)", s.strip())
    if not m:
        return 0.0
    h, mi, sc, ms = map(int, m.groups())
    return h * 3600 + mi * 60 + sc + ms / 1000.0


# ═══════════════════════════════════════════════════════════════════════════
#  BURN SUBTITLE  —  re-burn an edited SRT onto an existing raw clip
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/burn", methods=["POST"])
def burn_subtitle():
    data      = request.json or {}
    source    = data.get("source")    # raw mp4 filename in output dir
    srt_name  = data.get("srt_name")  # SRT filename in output dir
    out_name  = data.get("out_name", "burned_output.mp4")

    if not source or not srt_name:
        return jsonify({"error": "source and srt_name required"}), 400

    src_path = OUTPUT_DIR / source
    srt_path = OUTPUT_DIR / srt_name
    out_path = OUTPUT_DIR / out_name

    if not src_path.exists():
        return jsonify({"error": "Source not found"}), 404
    if not srt_path.exists():
        return jsonify({"error": "SRT not found"}), 404

    from shorts_generator.arabic_subtitles import burn_arabic_subtitles
    content  = srt_path.read_text(encoding="utf-8-sig")
    segments = _parse_srt_to_segments(content, 0, 9999)
    try:
        burn_arabic_subtitles(str(src_path), segments, str(out_path))
        return jsonify({"status": "done", "filename": out_name})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=False, port=5000, threaded=True)
