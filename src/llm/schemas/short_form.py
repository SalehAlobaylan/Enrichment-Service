from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.llm.clients.spend_context import SpendRequest


class ShortFormDispatchRequest(SpendRequest):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["TIKTOK", "INSTAGRAM"]
    creator_handle: str = Field(..., min_length=1, max_length=160)
    creator_display_name: str | None = Field(default=None, max_length=200)
    language_hint: Literal["ar", "en", "auto"] = "auto"
    caption: str = Field(default="", max_length=10000)
    transcript_text: str = Field(default="", max_length=50000)
    published_at: str | None = Field(default=None, max_length=64)
    is_verified_official: bool = False

    @field_validator("platform", mode="before")
    @classmethod
    def _normalize_platform(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("creator_handle", mode="before")
    @classmethod
    def _clean_handle(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lstrip("@")
        return value

    @model_validator(mode="after")
    def _require_source_text(self) -> "ShortFormDispatchRequest":
        if not self.transcript_text.strip() and not self.caption.strip():
            raise ValueError("Either transcript_text or caption must be non-empty")
        return self


class ModelProvenance(BaseModel):
    provider: str
    model: str
    cached: bool = False


class ShortFormDispatchResponse(BaseModel):
    language: Literal["ar", "en"]
    headline: str = Field(..., min_length=1, max_length=140)
    summary_bullets: list[str] = Field(default_factory=list, max_length=4)
    body_paragraphs: list[str] = Field(..., min_length=1, max_length=5)
    verbatim_pull_quote: str | None = None
    quote_verified: bool = False
    entities: list[str] = Field(default_factory=list)
    is_breaking_announcement: bool = False
    model_provenance: ModelProvenance


class CarouselSlideInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, le=11)
    extracted_text: str = Field(default="", max_length=6000)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    detected_numbers: list[str] = Field(default_factory=list)


class CarouselArticleRequest(SpendRequest):
    model_config = ConfigDict(extra="forbid")

    platform: Literal["TIKTOK", "INSTAGRAM"]
    creator_handle: str = Field(..., min_length=1, max_length=160)
    creator_display_name: str | None = Field(default=None, max_length=200)
    caption: str = Field(default="", max_length=10000)
    language_hint: Literal["ar", "en", "auto"] = "auto"
    slides: list[CarouselSlideInput] = Field(..., min_length=1, max_length=12)

    @field_validator("platform", mode="before")
    @classmethod
    def _normalize_platform(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("creator_handle", mode="before")
    @classmethod
    def _clean_handle(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lstrip("@")
        return value

    @model_validator(mode="after")
    def _require_slide_or_caption_text(self) -> "CarouselArticleRequest":
        has_slide_text = any(s.extracted_text.strip() for s in self.slides)
        if not has_slide_text and not self.caption.strip():
            raise ValueError("At least one slide extracted_text or caption must be non-empty")
        return self


class CarouselArticleSection(BaseModel):
    heading: str = Field(..., min_length=1, max_length=160)
    body: str = Field(..., min_length=1)
    source_slide_indices: list[int] = Field(default_factory=list)


class CarouselArticleResponse(BaseModel):
    language: Literal["ar", "en"]
    headline: str = Field(..., min_length=1, max_length=140)
    sections: list[CarouselArticleSection] = Field(..., min_length=1, max_length=12)
    numeric_fidelity_passed: bool
    entities: list[str] = Field(default_factory=list)
    model_provenance: ModelProvenance | None = None


class ClipAlignWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str = Field(..., min_length=1, max_length=4000)

    @model_validator(mode="after")
    def _valid_bounds(self) -> "ClipAlignWindow":
        if self.end_sec < self.start_sec:
            raise ValueError("end_sec must be >= start_sec")
        return self


class ClipAnchorAlignRequest(SpendRequest):
    model_config = ConfigDict(extra="forbid")

    clip_transcript: str = Field(..., min_length=1, max_length=8000)
    parent_windows: list[ClipAlignWindow] = Field(..., min_length=1, max_length=400)
    min_confidence: float = Field(default=0.78, ge=0.0, le=1.0)


class ClipAnchorAlignResponse(BaseModel):
    matched: bool
    matched_start_ms: int | None = None
    matched_end_ms: int | None = None
    match_confidence: float = Field(ge=0.0, le=1.0)
    matched_window_index: int | None = None
    dense_cosine: float = Field(ge=0.0, le=1.0)
    lexical_overlap: float = Field(ge=0.0, le=1.0)
