"""Structured output models for pydantic-ai translation agents."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TranslationOutput(BaseModel):
    """Structured output returned by the translation agent."""

    translated_text: str = Field(
        description=(
            "The final localized text in the target language, preserving all required "
            "icon placeholders ([ICON_N]), trait markers ([[...]] or _*...*_), and inline HTML tags, "
            "with all <<...>> protection brackets removed."
        )
    )
    reasoning: str | None = Field(
        default=None,
        description="Optional brief note on terminology or register choices when ambiguity was resolved.",
    )


class SegmentedTranslationOutput(BaseModel):
    """Structured output when the source is split at block tags (`<blockquote>`, `<hr>`)."""

    segments: list[str] = Field(
        description=(
            "One translation per numbered source segment, in the same order and the same count. "
            "Each item is the localized text of that segment only, preserving its icon placeholders ([ICON_N]), "
            "trait markers ([[...]] or _*...*_), inline HTML tags and line breaks, with <<...>> brackets removed."
        )
    )
    reasoning: str | None = Field(
        default=None,
        description="Optional brief note on terminology or register choices when ambiguity was resolved.",
    )
