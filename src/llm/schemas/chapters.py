from typing import Literal

from pydantic import BaseModel, Field

from src.llm.clients.spend_context import SpendRequest


class ChapterWindow(BaseModel):
    """A coarse time-window of the transcript (CMS groups fine segments into
    ~N-second windows before sending). The LLM picks BOUNDARIES by window
    index, never by raw timestamp — so chapters snap to real times."""

    index: int
    start_sec: float
    text: str


class ProviderChapter(BaseModel):
    start: float = Field(ge=0)
    end: float | None = Field(default=None, ge=0)
    title: str = Field(min_length=1, max_length=500)
    source: str


HookType = Literal[
    "result_first",
    "question",
    "story",
    "contrarian",
    "insight",
    "transition_weak",
]


class CommentAnchorInput(BaseModel):
    """Sanitized crowd-validated timestamp anchor from top video comments."""

    timestamp_ms: int = Field(ge=0)
    like_weight: float = Field(default=0.0, ge=0)
    cluster_count: int = Field(default=1, ge=1)
    excerpt_clean: str = Field(default="", max_length=120)


class HeatmapPeakInput(BaseModel):
    """Normalized replay heatmap peak interval."""

    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    value: float = Field(ge=0, le=1)


class ChaptersGenerateRequest(SpendRequest):
    windows: list[ChapterWindow] = Field(..., min_length=1)
    # auto = natural/variable count; count = ~target_count; duration = ~target each.
    mode: Literal["auto", "count", "duration"] = "auto"
    target_count: int | None = None
    target_duration_sec: int | None = None
    min_sec: int | None = None
    max_sec: int | None = None
    with_summary: bool = True
    language: str | None = None
    provider_chapters: list[ProviderChapter] = Field(default_factory=list, max_length=600)
    comment_anchors: list[CommentAnchorInput] = Field(default_factory=list, max_length=15)
    heatmap_peaks: list[HeatmapPeakInput] = Field(default_factory=list, max_length=15)


class GeneratedChapter(BaseModel):
    # Index into the request's `windows` where this chapter STARTS. CMS maps it
    # back to windows[start_index].start_sec.
    start_index: int
    end_index: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None
    title: str
    summary: str | None = None
    context_label: str | None = None
    confidence: float = Field(default=0.72, ge=0, le=1)
    boundary_reason: str | None = None
    standalone_score: float = Field(default=0.72, ge=0, le=1)
    contains_sponsor_or_intro: bool = False
    needs_review_reason: str | None = None
    # Plan 03 first-30s audio hook audit metadata.
    hook_score: float | None = Field(default=None, ge=0, le=1)
    hook_type: HookType | None = None
    hook_payoff_sec: int | None = Field(default=None, ge=0, le=120)


class ChaptersGenerateResponse(BaseModel):
    chapters: list[GeneratedChapter]
