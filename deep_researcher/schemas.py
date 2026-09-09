"""Typed records shared by every stage and by both runners.

Everything here is a plain ``dataclass`` so the offline path has zero third-party
dependencies.  :func:`pydantic_models` lazily builds equivalent pydantic classes for
the CrewAI path, where ``Task(output_pydantic=...)`` needs real pydantic models.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Tuple

#: Canonical platform order used everywhere (buckets, reports, UI).
PLATFORMS: Tuple[str, ...] = ("instagram", "linkedin", "youtube", "x", "web")

#: Human readable labels for report headings and the UI.
PLATFORM_LABELS: Dict[str, str] = {
    "instagram": "Instagram",
    "linkedin": "LinkedIn",
    "youtube": "YouTube",
    "x": "X (Twitter)",
    "web": "Web",
}


def _as_str_list(value: Any) -> List[str]:
    """Coerce a JSON-ish value into a clean list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    out: List[str] = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            out.append(text)
    return out


@dataclass
class SearchHit:
    """One search-engine result as returned by the discovery tool."""

    url: str
    title: str = ""
    snippet: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchHit":
        url = data.get("url") or data.get("link") or data.get("href") or ""
        return cls(
            url=str(url).strip(),
            title=str(data.get("title") or data.get("name") or "").strip(),
            snippet=str(data.get("snippet") or data.get("description") or "").strip(),
        )


@dataclass
class URLBuckets:
    """URLs grouped by platform (the contract between stage 1 and stage 2)."""

    instagram: List[str] = field(default_factory=list)
    linkedin: List[str] = field(default_factory=list)
    youtube: List[str] = field(default_factory=list)
    x: List[str] = field(default_factory=list)
    web: List[str] = field(default_factory=list)

    def get(self, platform: str) -> List[str]:
        if platform not in PLATFORMS:
            raise KeyError(f"unknown platform {platform!r}; expected one of {PLATFORMS}")
        return getattr(self, platform)

    def items(self) -> Iterator[Tuple[str, List[str]]]:
        """Yield ``(platform, urls)`` for every platform in canonical order."""
        for platform in PLATFORMS:
            yield platform, getattr(self, platform)

    def non_empty(self) -> Iterator[Tuple[str, List[str]]]:
        """Yield only the platforms that received at least one URL."""
        for platform, urls in self.items():
            if urls:
                yield platform, urls

    def all_urls(self) -> List[str]:
        return [url for _, urls in self.items() for url in urls]

    def total(self) -> int:
        return sum(len(urls) for _, urls in self.items())

    def counts(self) -> Dict[str, int]:
        return {platform: len(urls) for platform, urls in self.items()}

    def to_dict(self) -> Dict[str, List[str]]:
        return {platform: list(urls) for platform, urls in self.items()}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "URLBuckets":
        """Build buckets from a loosely-typed mapping (unknown keys are ignored)."""
        data = data or {}
        return cls(**{platform: _as_str_list(data.get(platform)) for platform in PLATFORMS})


@dataclass
class FetchedContent:
    """Raw content fetched for one URL by a platform tool (before summarisation)."""

    url: str
    platform: str
    title: str = ""
    text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SpecialistOutput:
    """Structured result produced by a platform specialist for one URL."""

    platform: str
    url: str
    summary: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return str(self.metadata.get("title") or self.url)

    @property
    def ok(self) -> bool:
        """False when the specialist recorded a retrieval/processing error."""
        return "error" not in self.metadata

    def to_dict(self) -> Dict[str, Any]:
        return {
            "platform": self.platform,
            "url": self.url,
            "summary": self.summary,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpecialistOutput":
        platform = str(data.get("platform") or "web").lower()
        if platform not in PLATFORMS:
            platform = "web"
        metadata = data.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {"raw_metadata": metadata}
        return cls(
            platform=platform,
            url=str(data.get("url") or "").strip(),
            summary=str(data.get("summary") or "").strip(),
            metadata=dict(metadata),
        )


@dataclass
class ResearchReport:
    """Everything a run produced: the buckets, the findings and the final markdown."""

    query: str
    buckets: URLBuckets
    findings: List[SpecialistOutput]
    markdown: str
    mode: str = "offline"
    notes: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def findings_for(self, platform: str) -> List[SpecialistOutput]:
        return [f for f in self.findings if f.platform == platform]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "buckets": self.buckets.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "markdown": self.markdown,
            "notes": list(self.notes),
            "stats": dict(self.stats),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResearchReport":
        return cls(
            query=str(data.get("query") or ""),
            buckets=URLBuckets.from_dict(data.get("buckets")),
            findings=[SpecialistOutput.from_dict(f) for f in data.get("findings") or []],
            markdown=str(data.get("markdown") or ""),
            mode=str(data.get("mode") or "offline"),
            notes=_as_str_list(data.get("notes")),
            stats=dict(data.get("stats") or {}),
        )

    @classmethod
    def from_json(cls, text: str) -> "ResearchReport":
        return cls.from_dict(json.loads(text))


_PYDANTIC_CACHE: Optional[SimpleNamespace] = None


def pydantic_models() -> SimpleNamespace:
    """Return pydantic equivalents of the dataclasses (built lazily, cached).

    Used only by the CrewAI path (``Task(output_pydantic=...)`` and the flow state).
    Raises ``ImportError`` with an install hint when pydantic is unavailable.
    """
    global _PYDANTIC_CACHE
    if _PYDANTIC_CACHE is not None:
        return _PYDANTIC_CACHE
    try:
        from pydantic import BaseModel, Field
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "pydantic is required for the CrewAI path. Install the real-mode extras with "
            "`pip install -r requirements-real.txt`."
        ) from exc
    from typing import Literal

    PlatformLiteral = Literal["instagram", "linkedin", "youtube", "x", "web"]

    class URLBucketsModel(BaseModel):
        instagram: List[str] = Field(default_factory=list)
        linkedin: List[str] = Field(default_factory=list)
        youtube: List[str] = Field(default_factory=list)
        x: List[str] = Field(default_factory=list)
        web: List[str] = Field(default_factory=list)

    class SpecialistOutputModel(BaseModel):
        platform: PlatformLiteral
        url: str
        summary: str
        metadata: Dict[str, Any] = Field(default_factory=dict)

    class DeepResearchState(BaseModel):
        query: str = ""
        buckets: Dict[str, List[str]] = Field(default_factory=dict)
        findings: List[Dict[str, Any]] = Field(default_factory=list)
        final_response: Optional[str] = None
        errors: List[str] = Field(default_factory=list)

    _PYDANTIC_CACHE = SimpleNamespace(
        URLBuckets=URLBucketsModel,
        SpecialistOutput=SpecialistOutputModel,
        FlowState=DeepResearchState,
    )
    return _PYDANTIC_CACHE
