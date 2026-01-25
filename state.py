"""State management for the diary - maintains the living document."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, time
from pathlib import Path
from typing import Any

from llm import Quote


@dataclass
class ArcUpdate:
    """A single update to an arc."""

    date: date
    summary: str
    quotes: list[Quote]
    video_file: str
    time: time | None = None  # Actual recording time (date may be adjusted for day boundary)


@dataclass
class Arc:
    """An ongoing storyline/theme in the diary."""

    name: str
    updates: list[ArcUpdate] = field(default_factory=list)

    def add_update(
        self,
        entry_date: date,
        summary: str,
        quotes: list[Quote],
        video_file: str,
        entry_time: time | None = None,
    ) -> None:
        """Add an update to this arc."""
        self.updates.append(
            ArcUpdate(
                date=entry_date,
                summary=summary,
                quotes=quotes,
                video_file=video_file,
                time=entry_time,
            )
        )


@dataclass
class Entry:
    """A single diary entry."""

    date: date
    tags: list[str]
    summary: str
    quotes: list[Quote]
    video_file: str
    transcript_file: str
    mood: int | None = None
    time: time | None = None  # Actual recording time (date may be adjusted for day boundary)


@dataclass
class DiaryState:
    """The complete diary state."""

    entries: list[Entry] = field(default_factory=list)
    arcs: dict[str, Arc] = field(default_factory=dict)


class StateManager:
    """Manages the diary state file."""

    def __init__(self, state_file: Path) -> None:
        self.state_file = state_file
        self.state = self._load()

    def _load(self) -> DiaryState:
        """Load state from file or create new."""
        if not self.state_file.exists():
            return DiaryState()

        try:
            data = json.loads(self.state_file.read_text())
            return self._deserialize(data)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Could not load state file: {e}")
            return DiaryState()

    def _deserialize(self, data: dict[str, Any]) -> DiaryState:
        """Deserialize state from JSON-compatible dict."""
        entries = []
        for e in data.get("entries", []):
            quotes = [
                Quote(
                    text=q["text"],
                    timestamp=q.get("timestamp"),
                    source_file=q.get("source_file"),
                )
                for q in e.get("quotes", [])
            ]
            entry_time = None
            if e.get("time"):
                entry_time = time.fromisoformat(e["time"])
            entries.append(
                Entry(
                    date=date.fromisoformat(e["date"]),
                    tags=e["tags"],
                    summary=e["summary"],
                    quotes=quotes,
                    video_file=e["video_file"],
                    transcript_file=e["transcript_file"],
                    mood=e.get("mood"),
                    time=entry_time,
                )
            )

        arcs: dict[str, Arc] = {}
        for arc_name, arc_data in data.get("arcs", {}).items():
            arc = Arc(name=arc_name)
            for u in arc_data.get("updates", []):
                quotes = [
                    Quote(
                        text=q["text"],
                        timestamp=q.get("timestamp"),
                        source_file=q.get("source_file"),
                    )
                    for q in u.get("quotes", [])
                ]
                update_time = None
                if u.get("time"):
                    update_time = time.fromisoformat(u["time"])
                arc.updates.append(
                    ArcUpdate(
                        date=date.fromisoformat(u["date"]),
                        summary=u["summary"],
                        quotes=quotes,
                        video_file=u["video_file"],
                        time=update_time,
                    )
                )
            arcs[arc_name] = arc

        return DiaryState(entries=entries, arcs=arcs)

    def _serialize(self) -> dict[str, Any]:
        """Serialize state to JSON-compatible dict."""
        entries = []
        for e in self.state.entries:
            entries.append(
                {
                    "date": e.date.isoformat(),
                    "time": e.time.isoformat() if e.time else None,
                    "tags": e.tags,
                    "summary": e.summary,
                    "quotes": [
                        {
                            "text": q.text,
                            "timestamp": q.timestamp,
                            "source_file": q.source_file,
                        }
                        for q in e.quotes
                    ],
                    "video_file": e.video_file,
                    "transcript_file": e.transcript_file,
                    "mood": e.mood,
                }
            )

        arcs: dict[str, Any] = {}
        for arc_name, arc in self.state.arcs.items():
            arcs[arc_name] = {
                "updates": [
                    {
                        "date": u.date.isoformat(),
                        "time": u.time.isoformat() if u.time else None,
                        "summary": u.summary,
                        "quotes": [
                            {
                                "text": q.text,
                                "timestamp": q.timestamp,
                                "source_file": q.source_file,
                            }
                            for q in u.quotes
                        ],
                        "video_file": u.video_file,
                    }
                    for u in arc.updates
                ]
            }

        return {"entries": entries, "arcs": arcs}

    def save(self) -> None:
        """Save state to file."""
        self.state_file.write_text(
            json.dumps(self._serialize(), indent=2, ensure_ascii=False)
        )

    def add_entry(
        self,
        date: date,
        tags: list[str],
        overall_summary: str,
        arc_contents: dict[str, tuple[str, list[Quote]]],  # tag -> (summary, quotes)
        video_filename: str,
        transcript_filename: str,
        mood: int | None = None,
        entry_time: time | None = None,
    ) -> None:
        """Add a new diary entry and update relevant arcs.

        Args:
            arc_contents: Dict mapping each tag to (arc_summary, arc_quotes).
        """
        # Collect all quotes for the entry (for backwards compat in Entry object)
        all_quotes: list[Quote] = []
        for _, quotes in arc_contents.values():
            all_quotes.extend(quotes)

        # Add the entry
        entry = Entry(
            date=date,
            tags=tags,
            summary=overall_summary,
            quotes=all_quotes,
            video_file=video_filename,
            transcript_file=transcript_filename,
            mood=mood,
            time=entry_time,
        )
        self.state.entries.append(entry)

        # Update arcs for each tag with arc-specific content
        for tag in tags:
            if tag not in self.state.arcs:
                self.state.arcs[tag] = Arc(name=tag)

            arc_summary, arc_quotes = arc_contents.get(tag, (overall_summary, []))
            self.state.arcs[tag].add_update(
                entry_date=date,
                summary=arc_summary,
                quotes=arc_quotes,
                video_file=video_filename,
                entry_time=entry_time,
            )

    def get_all_tags(self) -> list[str]:
        """Get all unique tags used in the diary."""
        return list(self.state.arcs.keys())

    def get_entries_for_tag(self, tag: str) -> list[Entry]:
        """Get all entries with a specific tag."""
        return [e for e in self.state.entries if tag in e.tags]

    def get_entries_in_range(self, start: date, end: date) -> list[Entry]:
        """Get entries within a date range."""
        return [e for e in self.state.entries if start <= e.date <= end]
