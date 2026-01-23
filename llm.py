"""LLM processing for transcript tagging and quote extraction."""

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx


# Minimum words to bother with LLM processing
MIN_WORDS_FOR_PROCESSING = 25


@dataclass
class Quote:
    """An extracted quote from a transcript."""

    text: str
    timestamp: str | None = None
    source_file: str | None = None


@dataclass
class LLMResult:
    """Result from LLM processing."""

    tags: list[str]
    summary: str
    quotes: list[Quote]
    mood: int | None = None  # 1-5 scale


SYSTEM_PROMPT = """\
You are a diary analysis assistant. Analyze diary transcripts and extract structured information.

Return a JSON object with:
1. "tags": Array of uppercase tags. BE CONSERVATIVE — use 1-2 tags maximum, only if clearly relevant.
2. "summary": A 1-2 sentence summary of what happened/how the person felt.
3. "quotes": Array of notable quotes (0-2 max). Only include genuinely meaningful quotes.
4. "mood": Integer 1-5 (1=very negative, 3=neutral, 5=very positive)

TAGGING RULES (strict):
- Use 1-2 tags MAXIMUM. When in doubt, use fewer tags.
- tags: [] (empty array) is VALID and PREFERRED for trivial entries
- Only tag what is EXPLICITLY discussed, never infer from context
- Don't tag testing, troubleshooting, or brief status updates

TAG DEFINITIONS (only use if clearly matches):
- RESEARCH: Discussing specific research topics, papers, thesis work, experiments, academic ideas
- WORK: Job tasks, workplace events, career discussions, meetings, deadlines
- SCHOOL: Classes, professors, assignments, campus life (distinct from RESEARCH)
- DATING: Romantic interests, dates, relationship updates
- FRIENDS: Social events, conversations about specific friends
- FAMILY: Parents, siblings, family events, calls home
- TRAVEL: Trips, travel plans, being in a new place
- HEALTH: Physical health, exercise, sleep, illness, mental health discussions
- HOMESICK: Missing home, family, friends from back home
- GROWTH: Personal realizations, learning moments, meaningful reflection
- STRESS: Significant anxiety, overwhelm, frustration (not minor annoyance)
- WIN: Explicit celebration of meaningful achievement (not just "it works")
- FAIL: Significant setback, disappointment, things going wrong

EXAMPLES OF WHAT NOT TO TAG:
- "Testing one two three" → tags: [], summary: "Brief test recording"
- "I think it works now" → tags: [], summary: "Confirmed something is working"  
- "What the heck? Oh wait never mind" → tags: [], summary: "Brief moment of confusion"
- "Okay so today I debugged some code" → tags: [], summary: "Worked on debugging code"

EXAMPLES OF WHAT TO TAG:
- "I finally submitted my thesis chapter and my advisor loved it" → tags: ["RESEARCH", "WIN"]
- "Had coffee with Sarah, she's going through a rough breakup" → tags: ["FRIENDS"]
- "I'm so stressed about the deadline, I can't sleep" → tags: ["STRESS", "WORK"]

Return ONLY valid JSON, no explanation."""


def build_user_prompt(
    transcript_text: str,
    segments: list[dict[str, Any]],
    entry_date: date,
    existing_tags: list[str],
    duration_seconds: float | None,
) -> str:
    """Build the user prompt for the LLM."""
    # Build segment text with timestamps for quote extraction
    segments_text = ""
    if segments:
        segments_text = "\n\nTranscript with timestamps:\n"
        for seg in segments:
            start = seg.get("start", 0)
            segments_text += f"[{start:.1f}s] {seg['text']}\n"

    existing_tags_str = ", ".join(existing_tags) if existing_tags else "None yet"

    duration_str = f"{duration_seconds:.0f} seconds" if duration_seconds else "Unknown"
    
    word_count = len(transcript_text.split())

    return f"""Date: {entry_date.isoformat()}
Duration: {duration_str}
Word count: {word_count}

Existing tags in diary: {existing_tags_str}

Full transcript:
{transcript_text}
{segments_text}

Analyze this entry and return JSON. Remember: 1-2 tags MAX, empty tags [] is fine for trivial entries."""


def call_ollama(
    prompt: str,
    model: str = "gemma3:27b",
    system: str = SYSTEM_PROMPT,
    timeout: float = 120.0,
) -> str | None:
    """Call ollama API and return response text."""
    try:
        response = httpx.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {
                    "temperature": 0.2,  # Lower for more consistent output
                    "num_predict": 1024,
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "")
    except httpx.HTTPError as e:
        print(f"Ollama API error: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error calling ollama: {e}")
        return None


def parse_llm_response(response_text: str, video_filename: str) -> LLMResult | None:
    """Parse the JSON response from the LLM."""
    # Try to extract JSON from response (handle markdown code blocks)
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", response_text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to parse the whole response as JSON
        json_str = response_text.strip()

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        # Try to find JSON object in response
        json_match = re.search(r"\{[\s\S]*\}", response_text)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                print(f"Failed to parse LLM response as JSON: {response_text[:200]}")
                return None
        else:
            print(f"No JSON found in LLM response: {response_text[:200]}")
            return None

    # Extract and validate fields
    tags = [t.upper() for t in data.get("tags", [])]
    
    # Enforce max 2 tags
    if len(tags) > 2:
        tags = tags[:2]
    
    summary = data.get("summary", "")
    mood = data.get("mood")

    quotes = []
    for q in data.get("quotes", []):
        if isinstance(q, str):
            quotes.append(Quote(text=q, source_file=video_filename))
        elif isinstance(q, dict):
            timestamp = None
            if ts := q.get("timestamp_start"):
                minutes = int(float(ts) // 60)
                seconds = int(float(ts) % 60)
                timestamp = f"{minutes:02d}:{seconds:02d}"

            quotes.append(
                Quote(
                    text=q.get("text", ""),
                    timestamp=timestamp,
                    source_file=video_filename,
                )
            )
    
    # Enforce max 2 quotes
    if len(quotes) > 2:
        quotes = quotes[:2]

    return LLMResult(tags=tags, summary=summary, quotes=quotes, mood=mood)


def process_transcript_with_llm(
    transcript_text: str,
    segments: list[dict[str, Any]],
    entry_date: date,
    video_filename: str,
    duration_seconds: float | None,
    model: str = "gemma3:27b",
    existing_tags: list[str] | None = None,
) -> LLMResult | None:
    """Process a transcript with the LLM and return structured result."""
    if existing_tags is None:
        existing_tags = []

    # Skip LLM for very short transcripts
    word_count = len(transcript_text.split())
    if word_count < MIN_WORDS_FOR_PROCESSING:
        return LLMResult(
            tags=[],
            summary="Brief recording" if word_count < 10 else transcript_text[:100].strip(),
            quotes=[],
            mood=3,
        )

    prompt = build_user_prompt(
        transcript_text=transcript_text,
        segments=segments,
        entry_date=entry_date,
        existing_tags=existing_tags,
        duration_seconds=duration_seconds,
    )

    response = call_ollama(prompt, model=model)
    if response is None:
        return None

    return parse_llm_response(response, video_filename)
