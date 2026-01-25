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
class ArcContent:
    """Content specific to a single arc/tag."""

    summary: str
    quotes: list[Quote]


@dataclass
class LLMResult:
    """Result from LLM processing."""

    tags: list[str]
    overall_summary: str
    arcs: dict[str, ArcContent]  # tag -> arc-specific content
    mood: int | None = None  # 1-5 scale


SYSTEM_PROMPT_TEMPLATE = """\
You are a diary analysis assistant. Analyze diary transcripts and extract structured information.

{name_instruction}

Return a JSON object with:
1. "tags": Array of uppercase tags. BE CONSERVATIVE — use 1-2 tags maximum, only if clearly relevant.
2. "mood": Integer 1-5 (1=very negative, 3=neutral, 5=very positive)
3. "overall_summary": A concise 1-2 sentence summary of the entire entry.
4. "arcs": Object where each key is a tag from "tags", containing:
   - "summary": A concise 1 sentence summary specific to THIS arc only
   - "quotes": Array of quotes (0-1 per arc) relevant to THIS arc only

SUMMARY STYLE: Be concise and direct. Use names, not "the author" or "the speaker". Include key context (who, what, why) but keep it brief.

IMPORTANT: Each arc gets its OWN summary and quotes. Don't duplicate content across arcs.

TAGGING RULES (strict):
- Use 1-2 tags MAXIMUM. When in doubt, use fewer tags.
- tags: [] (empty array) is VALID and PREFERRED for trivial entries
- If tags is empty, arcs should be {{}} (empty object)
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

EXAMPLES (assuming diary owner is named Alex):

Entry: "Testing one two three"
{{"tags": [], "mood": 3, "overall_summary": "Brief test recording.", "arcs": {{}}}}

Entry: "Had coffee with Maya, she's going through a rough breakup with Tom"
{{"tags": ["FRIENDS"], "mood": 3, "overall_summary": "Coffee with Maya discussing her breakup with Tom.", "arcs": {{"FRIENDS": {{"summary": "Maya is going through a rough breakup with Tom.", "quotes": ["she's going through a rough breakup"]}}}}}}

Entry: "Went to a club. I think I'll really try on Thursday with Sasha. Been thinking about Jordan - I just miss him, we have such good times together."
{{"tags": ["DATING", "FRIENDS"], "mood": 4, "overall_summary": "Night out; planning to pursue Sasha, missing Jordan.", "arcs": {{"DATING": {{"summary": "Alex plans to make a move with Sasha on Thursday.", "quotes": ["I think I'll really try on Thursday with Sasha"]}}, "FRIENDS": {{"summary": "Alex misses Jordan and their good times together.", "quotes": ["I just miss him, we have such good times together"]}}}}}}

Return ONLY valid JSON, no explanation."""


def build_system_prompt(user_name: str = "") -> str:
    """Build the system prompt, optionally with user's name."""
    if user_name:
        name_instruction = f'The diary owner\'s name is "{user_name}". Use this name in summaries instead of "the author" or "the speaker".'
    else:
        name_instruction = 'Use "they" or a neutral reference in summaries, not "the author" or "the speaker".'
    return SYSTEM_PROMPT_TEMPLATE.format(name_instruction=name_instruction)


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
    system: str | None = None,
    timeout: float = 120.0,
) -> str | None:
    """Call ollama API and return response text."""
    if system is None:
        system = build_system_prompt()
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

    overall_summary = data.get("overall_summary", data.get("summary", ""))
    mood = data.get("mood")

    # Parse per-arc content
    arcs: dict[str, ArcContent] = {}
    arcs_data = data.get("arcs", {})

    for tag in tags:
        arc_data = arcs_data.get(tag, {})
        arc_summary = arc_data.get("summary", overall_summary)

        # Parse quotes for this arc
        arc_quotes: list[Quote] = []
        for q in arc_data.get("quotes", []):
            if isinstance(q, str):
                arc_quotes.append(Quote(text=q, source_file=video_filename))
            elif isinstance(q, dict):
                timestamp = None
                if ts := q.get("timestamp_start"):
                    minutes = int(float(ts) // 60)
                    seconds = int(float(ts) % 60)
                    timestamp = f"{minutes:02d}:{seconds:02d}"

                arc_quotes.append(
                    Quote(
                        text=q.get("text", ""),
                        timestamp=timestamp,
                        source_file=video_filename,
                    )
                )

        # Enforce max 1 quote per arc
        if len(arc_quotes) > 1:
            arc_quotes = arc_quotes[:1]

        arcs[tag] = ArcContent(summary=arc_summary, quotes=arc_quotes)

    return LLMResult(tags=tags, overall_summary=overall_summary, arcs=arcs, mood=mood)


def process_transcript_with_llm(
    transcript_text: str,
    segments: list[dict[str, Any]],
    entry_date: date,
    video_filename: str,
    duration_seconds: float | None,
    model: str = "gemma3:27b",
    existing_tags: list[str] | None = None,
    user_name: str = "",
) -> LLMResult | None:
    """Process a transcript with the LLM and return structured result."""
    if existing_tags is None:
        existing_tags = []

    # Skip LLM for very short transcripts
    word_count = len(transcript_text.split())
    if word_count < MIN_WORDS_FOR_PROCESSING:
        return LLMResult(
            tags=[],
            overall_summary="Brief recording" if word_count < 10 else transcript_text[:100].strip(),
            arcs={},
            mood=3,
        )

    prompt = build_user_prompt(
        transcript_text=transcript_text,
        segments=segments,
        entry_date=entry_date,
        existing_tags=existing_tags,
        duration_seconds=duration_seconds,
    )

    system_prompt = build_system_prompt(user_name)
    response = call_ollama(prompt, model=model, system=system_prompt)
    if response is None:
        return None

    return parse_llm_response(response, video_filename)
