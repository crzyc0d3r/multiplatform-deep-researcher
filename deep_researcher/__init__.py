"""multiplatform-deep-researcher: a multi-agent, multi-platform deep research pipeline.

Three stages, two runners, two tool backends:

* ``discover``   - search the web, bucket URLs by platform (Instagram, LinkedIn,
                   YouTube, X, open web) with strict domain rules
* ``research``   - one platform specialist per bucket fetches each URL with the
                   matching Bright Data MCP tool and summarises it
* ``synthesize`` - merge every finding into one markdown research report

The offline runner (fixtures + deterministic logic, stdlib only) is the default
whenever API keys or the CrewAI stack are missing; the CrewAI flow in
:mod:`deep_researcher.flow` runs the same stages with LLM agents, Bright Data MCP
tools and a local Ollama model.  Nothing heavy is imported here.
"""
from .classify import DEFAULT_CAP, bucket_urls, canonical_url, platform_for, sanitize_buckets
from .config import Settings, resolve_mode
from .pipeline import discover, research, run_pipeline, synthesize
from .research import run_deep_research
from .schemas import PLATFORMS, FetchedContent, ResearchReport, SearchHit, SpecialistOutput, URLBuckets
from .tools import PLATFORM_TOOL_NAMES, MockWebTools

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_CAP",
    "PLATFORMS",
    "PLATFORM_TOOL_NAMES",
    "FetchedContent",
    "MockWebTools",
    "ResearchReport",
    "SearchHit",
    "Settings",
    "SpecialistOutput",
    "URLBuckets",
    "bucket_urls",
    "canonical_url",
    "discover",
    "platform_for",
    "research",
    "resolve_mode",
    "run_deep_research",
    "run_pipeline",
    "sanitize_buckets",
    "synthesize",
]
