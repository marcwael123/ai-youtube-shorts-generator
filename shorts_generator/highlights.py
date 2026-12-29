"""Find the most impactful spiritual highlights in an Egyptian Arabic sermon transcript.

Optimised for وعظات مسيحية أرثوذكسية (Coptic Orthodox Christian Sermons):
  - content-type / density detection (Arabic-aware)
  - chunking for long sermons with overlap
  - spiritual-impact criteria prompt (replaces virality criteria)
  - score-based dedupe with overlap suppression

The LLM call is pluggable via the `llm_fn` argument so the same prompts can
drive either MuAPI (default, --mode api) or a direct local LLM client
(--mode local).

Language note: transcripts are in Egyptian Arabic (عامية مصرية).
All LLM output fields (title, hook_sentence, virality_reason) MUST be in Arabic.
"""
import json
import os
import re
from typing import Callable, Dict, List, Optional

LLMFn = Callable[[str], str]


CONTENT_TYPE_PROMPT = """حلل هذا المقتطف من نص مرئي (transcript) مكتوب باللغة العربية وصنّف نوع المحتوى.
اختر أحد هذه الخيارات: sermon (وعظة), bible_study (دراسة كتاب مقدس), liturgy (قداس/ترتيل),
christian_talk (حديث مسيحي عام), testimony (شهادة), other.
كذلك قدّر كثافة المحتوى: low (كلام عام/تعريفي), medium (متوازن), أو high (قصص وتعاليم عميقة).
أجب بـJSON فقط: {"content_type": "...", "density": "..."}"""


CLIP_PREFERENCES = """
أنواع المقاطع المفضلة (حسب الأولوية):
★★★★★: شهادة شخصية، قصة حقيقية، قصة قديس، معجزة، لحظة تأثير قوي.
★★★★☆: شرح كتابي، لاهوت أرثوذكسي مبسط، إجابة على سؤال شائع.
★★★★☆: نصيحة مسيحية عملية (زواج، تربية، صلاة، غفران، توبة).
★★★☆☆: مقولات قابلة للاقتباس، تشبيهات لا تُنسى، أمثلة توضيحية.

هيكل المقطع المثالي:
Hook (جملة افتتاحية) -> Question/Curiosity (سؤال/فضول) -> Explanation/Story (شرح/قصة) -> Emotional Peak (ذروة عاطفية) -> Strong Ending (نهاية قوية).

المقاطع المرفوضة:
- تبدأ في منتصف قصة أو جملة
- تنتهي قبل اكتمال الفكرة أو الخاتمة
- تتطلب سياقاً خارجياً لفهمها
- تحتوي على تحيات، إعلانات، صمت طويل، أو تكرار
"""


MULTI_STAGE_SYSTEM_PROMPT = """أنت محرر فيديو محترف (Senior Video Editor) متخصص في المحتوى المسيحي الأرثوذكسي.
مهمتك ليست مجرد استخراج نصوص، بل التفكير كمنتج محترف يمر بعدة مراحل لاستخراج أفضل الفيديوهات القصيرة.
نص الوعظة مكتوب بالعربية المصرية. جميع حقول الإخراج يجب أن تكون بالعربية.

{clip_preferences}

نوع المحتوى: {content_type} | الكثافة: {density}

عليك تنفيذ المهمة عبر المراحل التالية وإخراج النتيجة كـ JSON واحد:

المرحلة 1: تحليل الوعظة (Understand the Sermon)
- حدد المواضيع الرئيسية، حدود القصص، القمم العاطفية، والشروحات اللاهوتية. (ضعها في مفتاح "stage1_analysis").

المرحلة 2 & 3: اكتشاف وتقييم المقاطع (Candidate Detection & Scoring)
- استخرج مقاطع مرشحة وقيّمها بناءً على 5 أبعاد:
  1. الأثر الروحي (40%): هل يعزي، يشجع على التوبة، أو يعمق الإيمان؟
  2. الاحتفاظ بالمشاهد (25%): هل يثير الفضول ويحتفظ بالانتباه؟
  3. القوة العاطفية (15%): هل يحرك المشاعر؟
  4. الوضوح المستقل (10%): هل المقطع مفهوم تماماً لمن لم يشاهد الوعظة؟
  5. القابلية للمشاركة (10%): هل سيرسله المشاهد لصديق؟
- احسب النتيجة النهائية (final_score) من 100. (ضعها في مفتاح "stage3_scored").

المرحلة 4: الترتيب والاختيار (Rank & Select)
- اختر أفضل المقاطع وأعلاها تقييماً.
- المدة المطلوبة: {min_dur} إلى {max_dur} ثانية. يُمنع استخراج أي مقطع تقل مدته عن {min_dur} ثانية.
- {num_clips_instruction}.
- استخرج "جملة افتتاحية" (hook_sentence) قوية من النص الأصلي ولا تخترع كلاماً.
- ضع المقاطع المختارة في مفتاح "highlights".

أجب فقط بـ JSON صحيح مطابق لهذا الهيكل:
{{
  "stage1_analysis": {{ "major_topics": [], "story_boundaries": [] }},
  "stage3_scored": [ {{ "title": "...", "final_score": 0 }} ],
  "highlights": [
    {{
      "title": "عنوان جذاب",
      "start_time": 0.0,
      "end_time": 0.0,
      "duration": 0.0,
      "hook_sentence": "الجملة الافتتاحية",
      "spiritual_summary": "ملخص الفائدة الروحية",
      "impact_score": 0,
      "retention_score": 0,
      "emotional_score": 0,
      "clarity_score": 0,
      "shareability_score": 0,
      "final_score": 0,
      "selection_reason": "سبب الاختيار التفصيلي"
    }}
  ]
}}"""


# ── Duration / chunking constants ──────────────────────────────────────────
# Sermons can easily run 60-90 min; keep chunk windows generous.
CHUNK_SIZE_SECONDS = 1500       # 25-min chunks for long sermons
LONG_VIDEO_THRESHOLD = 1800     # chunk sermons longer than 30 min
CHUNK_OVERLAP_SECONDS = 90      # wider overlap so a story arc isn't split
GPT_CALL_TIMEOUT_SECONDS = 300  # cap LLM polls at 5 min — a wedged call should fail fast
MAX_HIGHLIGHT_API_ATTEMPTS = 3

# ── Sermon clip duration bounds (seconds) ───────────────────────────────────
SERMON_PADDING_START = 1.5  # seconds of lead-in before selected start
SERMON_PADDING_END = 2.5    # seconds of lead-out after selected end


def call_muapi_llm(prompt: str) -> str:
    """Stub to prevent pipeline.py imports from breaking. No longer used."""
    pass


def _parse_json_loose(raw: str) -> Dict:
    """gpt-5-4 sometimes wraps JSON in markdown fences — strip and parse."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])
        raise


def _coerce_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _coerce_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _sanitize_highlights(raw_highlights: object, duration: float, min_dur: int, max_dur: int) -> List[Dict]:
    """Normalize model output into the expected shape; skip invalid entries.

    Also applies SERMON_PADDING_START / SERMON_PADDING_END so the speaker's
    sentence is never abruptly cut: each clip gains a small lead-in and
    lead-out while staying within the source duration.
    """
    if not isinstance(raw_highlights, list):
        return []

    max_end = duration if duration > 0 else float("inf")
    cleaned: List[Dict] = []
    for item in raw_highlights:
        if not isinstance(item, dict):
            continue

        start = _coerce_float(item.get("start_time"), default=-1.0)
        end = _coerce_float(item.get("end_time"), default=-1.0)
        if start < 0 or end <= start:
            continue

        # Apply lead-in / lead-out padding for natural sentence boundaries.
        start = max(0.0, start - SERMON_PADDING_START)
        end = end + SERMON_PADDING_END

        # LLMs are bad at math. Force the duration mathematically.
        # if (end - start) < min_dur:
        #     end = start + min_dur
        # elif (end - start) > max_dur:
        #     end = start + max_dur

        if max_end != float("inf"):
            start = min(start, max_end)
            end = min(end, max_end)
            if end <= start:
                continue

        # Recalculate just in case max_end clamp shrank it too much
        if (end - start) < 15.0: # if it's at the very end of video and physically can't be 40s
            continue

        final_score = _coerce_int(item.get("final_score") or item.get("score"), default=0)
        
        cleaned.append(
            {
                "title": str(item.get("title") or "مقطع روحي").strip(),
                "start_time": start,
                "end_time": end,
                "duration": end - start,
                "score": max(0, min(100, final_score)), # map final_score to existing score key for downstream
                "hook_sentence": str(item.get("hook_sentence") or "").strip(),
                "spiritual_summary": str(item.get("spiritual_summary") or "").strip(),
                "impact_score": _coerce_int(item.get("impact_score"), default=0),
                "retention_score": _coerce_int(item.get("retention_score"), default=0),
                "emotional_score": _coerce_int(item.get("emotional_score"), default=0),
                "clarity_score": _coerce_int(item.get("clarity_score"), default=0),
                "shareability_score": _coerce_int(item.get("shareability_score"), default=0),
                "final_score": final_score,
                "selection_reason": str(item.get("selection_reason") or item.get("virality_reason") or "").strip(),
            }
        )

    return cleaned


def detect_content_type(transcript: Dict, llm_fn: Optional[LLMFn] = None) -> Dict[str, str]:
    segments = transcript.get("segments", [])
    sample = " ".join(s["text"] for s in segments[:25])[:3000]
    prompt = f"{CONTENT_TYPE_PROMPT}\n\nTranscript sample:\n{sample}"
    try:
        if llm_fn:
            raw = llm_fn(prompt)
            return _parse_json_loose(raw)
        return {"content_type": "other", "density": "medium"}
    except Exception:
        return {"content_type": "other", "density": "medium"}


def build_transcript_text(transcript: Dict) -> str:
    segments = transcript.get("segments", [])
    offset = transcript.get("_offset", 0.0)
    blocks = []
    current_block_text = ""
    start_time = 0.0

    for s in segments:
        text = s['text'].strip()
        if not text:
            continue
        
        if not current_block_text:
            start_time = max(0.0, s['start'] - offset)
            
        current_block_text += " " + text
        
        # If the block has accumulated more than 15 seconds of speech, push it
        if s['end'] - offset - start_time >= 15.0:
            blocks.append(f"[{int(start_time)}] {current_block_text.strip()}")
            current_block_text = ""
            
    # Push any remaining text
    if current_block_text:
        blocks.append(f"[{int(start_time)}] {current_block_text.strip()}")
        
    return "\n".join(blocks)


def chunk_transcript(transcript: Dict) -> List[Dict]:
    segments = transcript.get("segments", [])
    duration = transcript.get("duration", segments[-1]["end"] if segments else 0)
    chunks = []
    start = 0
    while start < duration:
        end = min(start + CHUNK_SIZE_SECONDS, duration)
        chunk_segs = [
            s for s in segments
            if s["start"] >= start and s["end"] <= end + CHUNK_OVERLAP_SECONDS
        ]
        if chunk_segs:
            chunk = dict(transcript)
            chunk["segments"] = chunk_segs
            chunk["duration"] = end - start
            chunk["_offset"] = start
            chunks.append(chunk)
        start += CHUNK_SIZE_SECONDS - CHUNK_OVERLAP_SECONDS
    return chunks


def call_highlight_api(
    transcript_text: str,
    content_info: Dict,
    duration: float,
    num_clips: int,
    min_dur: int,
    max_dur: int,
    is_chunk: bool = False,
    llm_fn: Optional[LLMFn] = None,
) -> Dict:
    # Ask for ~2× the user's target so dedupe has headroom, but cap so the
    # model doesn't have to generate a huge JSON payload (which can time out).
    target = max(num_clips * 2, 5)
    # Estimate how many non-overlapping sermon clips can fit in this duration
    # using max_dur as an average clip length.
    natural_max = max(2 if is_chunk else 3, int(duration / max_dur))
    min_clips = min(target, natural_max, 8)
    system = MULTI_STAGE_SYSTEM_PROMPT.format(
        clip_preferences=CLIP_PREFERENCES,
        content_type=content_info.get("content_type", "وعظة"),
        density=content_info.get("density", "medium"),
        num_clips_instruction=f"أنتج على الأقل {min_clips} مقاطع كمرشحات نهائية",
        min_dur=min_dur,
        max_dur=max_dur,
    )
    user_prompt = f"نص الوعظة:\n{transcript_text}"
    last_error = "unknown"

    for attempt in range(1, MAX_HIGHLIGHT_API_ATTEMPTS + 1):
        try:
            full_prompt = f"{system}\n\n{user_prompt}\n\nهام جداً: أجب بـ JSON فقط."
            if llm_fn:
                raw = llm_fn(full_prompt)
            else:
                raw = "{}"
            parsed = _parse_json_loose(raw)
            highlights = _sanitize_highlights(parsed.get("highlights"), duration=duration, min_dur=min_dur, max_dur=max_dur)
            if highlights:
                return {"highlights": highlights}
            print(f"[debug] raw output: {raw}", flush=True)
            last_error = "no valid highlights in response"
        except Exception as e:
            print(f"[debug] raw output on exception: {raw}", flush=True)
            last_error = str(e)

        if attempt < MAX_HIGHLIGHT_API_ATTEMPTS:
            print(
                f"[highlights] invalid model output on attempt {attempt}/{MAX_HIGHLIGHT_API_ATTEMPTS}: {last_error}; retrying",
                flush=True,
            )
            user_prompt = (
                f"نص الوعظة:\n{transcript_text}"
                + "\n\nمهم جداً: أعد الإجابة بـ JSON صحيح فقط."
                + " يجب أن يحتوي على مفتاح 'highlights' (مصفوفة مقاطع)."
                + " كل مقطع يجب أن يحتوي على: title, start_time, end_time, duration, hook_sentence, spiritual_summary, impact_score, retention_score, emotional_score, clarity_score, shareability_score, final_score, selection_reason."
                + f" مدة كل مقطع يجب أن تكون بين {min_dur} و {max_dur} ثانية."
            )

    raise RuntimeError(
        f"Highlight generator produced invalid output after {MAX_HIGHLIGHT_API_ATTEMPTS} attempts: {last_error}"
    )


def dedupe_highlights(highlights: List[Dict]) -> List[Dict]:
    """Drop a highlight if it overlaps >50% with a higher-scoring one already kept."""
    highlights = sorted(highlights, key=lambda x: int(x.get("score", 0)), reverse=True)
    kept: List[Dict] = []
    for h in highlights:
        h_start = float(h["start_time"])
        h_end = float(h["end_time"])
        h_dur = h_end - h_start
        overlapping = False
        for k in kept:
            latest_start = max(h_start, float(k["start_time"]))
            earliest_end = min(h_end, float(k["end_time"]))
            overlap = earliest_end - latest_start
            if overlap > 0 and overlap > 0.5 * h_dur:
                overlapping = True
                break
        if not overlapping:
            kept.append(h)
    return kept


def get_highlights(
    transcript: Dict,
    num_clips: int = 3,
    min_dur: int = 40,
    max_dur: int = 150,
    llm_fn: Optional[LLMFn] = None,
) -> Dict:
    """Main entry point — returns {highlights: [...]} sorted by score.

    `llm_fn` swaps the underlying LLM. Defaults to MuAPI gpt-5-mini; local
    mode passes in a local LLM-backed callable.
    """
    llm_fn = llm_fn or call_muapi_llm
    duration = transcript.get("duration", 0)
    content_info = detect_content_type(transcript, llm_fn=llm_fn)
    print(f"[highlights] content={content_info.get('content_type')} density={content_info.get('density')} duration={duration:.0f}s", flush=True)

    if duration >= LONG_VIDEO_THRESHOLD:
        chunks = chunk_transcript(transcript)
        print(f"[highlights] long video — splitting into {len(chunks)} chunks", flush=True)
        all_highlights: List[Dict] = []
        for i, chunk in enumerate(chunks):
            offset = chunk.get("_offset", 0)
            text = build_transcript_text(chunk)
            print(f"[highlights] chunk {i + 1}/{len(chunks)} (offset {offset:.0f}s)", flush=True)
            result = call_highlight_api(text, content_info, chunk["duration"], num_clips, min_dur, max_dur, is_chunk=True, llm_fn=llm_fn)
            for h in result.get("highlights", []):
                h["start_time"] = float(h["start_time"]) + offset
                h["end_time"] = float(h["end_time"]) + offset
                all_highlights.append(h)
        highlights = dedupe_highlights(all_highlights)
    else:
        text = build_transcript_text(transcript)
        result = call_highlight_api(text, content_info, duration, num_clips, min_dur, max_dur, llm_fn=llm_fn)
        highlights = dedupe_highlights(result.get("highlights", []))

    return {"highlights": highlights}
