"""The framework-free three-stage pipeline: discover -> research -> synthesize.

Each stage is an ordinary function that takes typed inputs and returns typed
outputs, so the same logic can be executed directly (offline / live-tools mode) or
wrapped by the CrewAI flow in :mod:`deep_researcher.flow`.  Any :class:`WebTools`
backend can be plugged in.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from .classify import DEFAULT_CAP, bucket_urls, explain_drops
from .report import build_report
from .schemas import FetchedContent, ResearchReport, SearchHit, SpecialistOutput, URLBuckets
from .summarize import extract_keywords, select_sentences, tokenize
from .tools import MockWebTools, WebTools, fetch_for_platform

__all__ = ["discover", "research", "research_one", "synthesize", "run_pipeline", "Stages", "StageCallback"]

log = logging.getLogger(__name__)

#: Optional progress callback: ``on_stage(stage_name, payload)``.
StageCallback = Callable[[str, Dict[str, Any]], None]

_AUTHOR_KEYS = ("author", "user_posted", "user_id", "youtuber", "channel", "username", "name")
_DATE_KEYS = ("date", "date_posted", "date_published", "published_at", "created_at")
_ENGAGEMENT_KEYS = ("likes", "num_likes", "views", "reposts", "num_comments", "comments", "shares")


# --------------------------------------------------------------------------- #
# Stage 1: discovery
# --------------------------------------------------------------------------- #
def discover(query: str, tools: WebTools, cap: int = DEFAULT_CAP) -> URLBuckets:
    """Search the web and bucket the results by platform (strict domain rules)."""
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    hits: List[SearchHit] = tools.search_engine(query)
    return bucket_urls(hits, cap=cap)


# --------------------------------------------------------------------------- #
# Stage 2: platform specialists
# --------------------------------------------------------------------------- #
def _normalise_metadata(content: FetchedContent, query: str) -> Dict[str, Any]:
    """Copy the tool's metadata and add the fields the report builder understands."""
    meta: Dict[str, Any] = dict(content.metadata)
    meta["title"] = content.title or meta.get("title") or content.url
    for key in _AUTHOR_KEYS:
        if meta.get(key):
            meta.setdefault("author", str(meta[key]))
            break
    for key in _DATE_KEYS:
        if meta.get(key):
            meta.setdefault("date", str(meta[key]))
            break
    engagement = {key: meta[key] for key in _ENGAGEMENT_KEYS if isinstance(meta.get(key), (int, float)) and not isinstance(meta.get(key), bool)}
    if engagement:
        meta["engagement"] = engagement
    meta["word_count"] = len(tokenize(content.text))
    meta["keywords"] = extract_keywords([content.text], top_n=6, exclude=[query])
    return meta


def research_one(
    query: str,
    platform: str,
    url: str,
    tools: WebTools,
    max_sentences: int = 5,
    max_chars: int = 700,
) -> SpecialistOutput:
    """Fetch one URL with its platform tool and produce a :class:`SpecialistOutput`.

    Failures are captured in the output (``metadata['error']``) so one bad URL
    never aborts the whole run.
    """
    try:
        content = fetch_for_platform(tools, platform, url)
        sentences = select_sentences(content.text, query, max_sentences=max_sentences, max_chars=max_chars)
        title = (content.title or "").strip().lower()
        sentences = [s for s in sentences if s.strip().rstrip(".").lower() != title]
        summary = "\n".join(f"- {sentence}" for sentence in sentences)
        if not summary:
            summary = "- The source contained no extractable text."
        return SpecialistOutput(platform=platform, url=url, summary=summary, metadata=_normalise_metadata(content, query))
    except Exception as exc:  # noqa: BLE001 - isolate failures per URL
        log.warning("%s specialist failed for %s: %s", platform, url, exc)
        return SpecialistOutput(
            platform=platform,
            url=url,
            summary=f"Retrieval failed: {exc}",
            metadata={"error": str(exc), "error_type": type(exc).__name__, "title": url},
        )


def research(query: str, buckets: URLBuckets, tools: WebTools, **kwargs: Any) -> List[SpecialistOutput]:
    """Run one specialist per non-empty bucket; each produces one output per URL."""
    findings: List[SpecialistOutput] = []
    for platform, urls in buckets.non_empty():
        for url in urls:
            findings.append(research_one(query, platform, url, tools, **kwargs))
    return findings


# --------------------------------------------------------------------------- #
# Stage 3: synthesis
# --------------------------------------------------------------------------- #
def synthesize(query: str, buckets: URLBuckets, findings: Sequence[SpecialistOutput], mode: str = "offline") -> str:
    """Merge the findings into the final markdown report."""
    return build_report(query, buckets, findings, mode=mode)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
@dataclass
class Stages:
    """Bundle of the three stage callables so runners can swap implementations."""

    discover: Callable[..., URLBuckets] = discover
    research: Callable[..., List[SpecialistOutput]] = research
    synthesize: Callable[..., str] = synthesize


def run_pipeline(
    query: str,
    tools: Optional[WebTools] = None,
    cap: int = DEFAULT_CAP,
    on_stage: Optional[StageCallback] = None,
    stages: Optional[Stages] = None,
    mode: str = "offline",
) -> ResearchReport:
    """Execute discover -> research -> synthesize and return a :class:`ResearchReport`."""
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    tools = tools or MockWebTools()
    stages = stages or Stages()
    notify = on_stage or (lambda _name, _payload: None)
    started = time.perf_counter()

    buckets = stages.discover(query, tools, cap)
    # Backends record the raw hits of their last search so we can explain what was dropped.
    last_hits = getattr(tools, "last_hits", None) or []
    dropped = explain_drops(last_hits, cap=cap) if last_hits else []
    notify("discover", {"buckets": buckets.to_dict(), "dropped": dropped, "hits": len(last_hits)})

    findings = stages.research(query, buckets, tools)
    notify("research", {"findings": [f.to_dict() for f in findings]})

    markdown = stages.synthesize(query, buckets, findings, mode)
    notify("synthesize", {"markdown": markdown})

    notes: List[str] = []
    topic = getattr(tools, "last_topic", None)
    if topic == "fallback":
        notes.append("no fixture topic matched the query; the mock backend returned its generic fallback results")
    elif topic:
        notes.append(f"fixture topic: {topic}")
    stats = {
        "backend": getattr(tools, "name", type(tools).__name__),
        "hits": len(last_hits),
        "urls": buckets.total(),
        "per_platform": buckets.counts(),
        "findings": len(findings),
        "failed": sum(1 for f in findings if not f.ok),
        "dropped": [{"url": url, "reason": reason} for url, reason in dropped],
        "seconds": round(time.perf_counter() - started, 3),
    }
    return ResearchReport(query=query, buckets=buckets, findings=findings, markdown=markdown, mode=mode, notes=notes, stats=stats)
