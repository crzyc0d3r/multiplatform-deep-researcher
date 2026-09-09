"""Agent roles, goals, backstories and task prompts for the three research stages.

Kept as plain strings/dataclasses (no CrewAI import) so they can be unit-tested
offline and reused by any agent framework.  :mod:`deep_researcher.flow` turns them
into CrewAI ``Agent``/``Task`` objects.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Sequence

from .schemas import PLATFORM_LABELS, PLATFORMS, SpecialistOutput

#: Section headings every final report must contain, in order.
REPORT_SECTIONS = (
    "Executive Summary",
    "Detailed Findings",
    "Key Insights & Implications",
    "Sources & References",
)


@dataclass(frozen=True)
class AgentSpec:
    """Framework-neutral description of an agent persona."""

    role: str
    goal: str
    backstory: str


@dataclass(frozen=True)
class TaskSpec:
    """Framework-neutral description of a task handed to an agent."""

    description: str
    expected_output: str


# --------------------------------------------------------------------------- #
# Stage 1: web discovery
# --------------------------------------------------------------------------- #
SEARCH_AGENT = AgentSpec(
    role="Multi-platform Web Discovery Specialist",
    goal=(
        "Find public, directly relevant links for a research query and return them as a "
        "strict JSON object grouped by platform: instagram, linkedin, youtube, x and web."
    ),
    backstory=(
        "You are a meticulous web researcher who knows the search operators and URL shapes of "
        "every major platform. You only report links you actually saw in search results, you "
        "verify that each one is public and on-topic, you never invent URLs, and you return an "
        "empty list for any platform where nothing suitable turned up. Your answers are always "
        "clean JSON that follows the requested schema exactly."
    ),
)


def search_task(query: str, cap: int = 3) -> TaskSpec:
    """Prompt for the discovery agent (the classification rules mirror :mod:`classify`)."""
    keys = json.dumps(list(PLATFORMS))
    example = json.dumps({platform: [] for platform in PLATFORMS})
    description = f"""
Collect public URLs relevant to this research query: "{query}"

Use the search_engine tool as many times as needed (plain queries plus platform-specific
queries such as `site:instagram.com`, `site:linkedin.com`, `site:youtube.com`, `site:x.com`).

Return ONLY a JSON object with EXACTLY these keys: {keys}
Each value is a list of HTTPS URLs.

Classification rules (strict, domain based):
- instagram : instagram.com/*
- linkedin  : linkedin.com/*
- youtube   : youtube.com/* (or youtu.be/*)
- x         : x.com/* or twitter.com/*
- web       : any other page that opens to an article or blog post. Exclude the
              platforms above and exclude site landing pages / home pages.

Quality rules:
- No duplicates, within a list or across lists.
- At most {cap} URLs per key, ordered from most to least useful.
- Prefer individual posts / videos / articles over profiles, channels or search pages.
- If a platform yields nothing, return an empty list for that key.

Output pure JSON. No code fences, no commentary. Example shape (not a template):
{example}
""".strip()
    return TaskSpec(
        description=description,
        expected_output="A JSON object matching the URLBuckets schema and nothing else.",
    )


# --------------------------------------------------------------------------- #
# Stage 2: platform specialists
# --------------------------------------------------------------------------- #
def specialist_agent(platform: str) -> AgentSpec:
    label = PLATFORM_LABELS.get(platform, platform.capitalize())
    return AgentSpec(
        role=f"{label} Research Specialist",
        goal=(
            f"Given a public {label} URL, fetch its content with the provided tool and extract "
            "the high-signal facts, claims, numbers and context it contains, returning a strictly "
            "valid SpecialistOutput object."
        ),
        backstory=(
            f"You analyse {label} content for a living. You rely only on what the tool returned, "
            "never on assumptions, and you leave a field out rather than guess. You write compact, "
            "information-dense bullet points and you always respect the output schema."
        ),
    )


def specialist_task(platform: str, url: str, query: str = "") -> TaskSpec:
    example = json.dumps(
        {"platform": platform, "url": url, "summary": "<bullet-point summary>", "metadata": {}},
    )
    focus = f'\nResearch question to keep in mind: "{query}"\n' if query else ""
    description = f"""
Process this {platform} URL: {url}
{focus}
Requirements:
- Fetch the content ONLY with the provided tool. Do not browse elsewhere and do not invent facts.
- Summarise the content as bullet points (roughly 300-600 words). Keep concrete details:
  names, dates, numbers, claims, quotes and the stance of the author.
- Put useful structured fields you observed (author/handle, publish date, likes, views,
  comments, title, hashtags, ...) into "metadata". Omit anything unknown.

Output ONLY valid JSON matching the SpecialistOutput schema, for example:
{example}
""".strip()
    return TaskSpec(
        description=description,
        expected_output="A JSON object matching the SpecialistOutput schema; no prose, no code fences.",
    )


# --------------------------------------------------------------------------- #
# Stage 3: response synthesis
# --------------------------------------------------------------------------- #
SYNTHESIS_AGENT = AgentSpec(
    role="Deep Research Synthesis Specialist",
    goal=(
        "Turn the specialists' findings into one comprehensive, well-structured markdown research "
        "report that answers the user's query with depth, accuracy and clear sourcing."
    ),
    backstory=(
        "You are a senior research analyst who is used to merging evidence from many sources into "
        "a single narrative. You separate what the sources say from your own interpretation, you "
        "cite every claim, and you write in a clear, engaging style that busy readers can scan."
    ),
)


def synthesis_task(query: str, findings: Sequence[SpecialistOutput]) -> TaskSpec:
    context = json.dumps([f.to_dict() for f in findings], indent=2, ensure_ascii=False)
    sections = "\n".join(f"- {name}" for name in REPORT_SECTIONS)
    description = f"""
Original query: "{query}"

Research context (one object per source, produced by the platform specialists):
{context}

Write a comprehensive markdown research report that:
1. Directly answers the query with clear, actionable insights.
2. Synthesises the findings into coherent themes instead of listing sources one by one.
3. Backs specific details with evidence from the sources and links to them.
4. Uses headings and bullet points so the report is easy to scan.
5. Highlights the most important takeaways and their implications.
6. Never invents facts that are not supported by the research context.

Use exactly these top-level sections, in this order:
{sections}

"Sources & References" must list every source that contributed, as markdown links.
""".strip()
    return TaskSpec(
        description=description,
        expected_output=(
            "A markdown report with the sections Executive Summary, Detailed Findings, "
            "Key Insights & Implications and Sources & References."
        ),
    )


def describe_stages(platforms: Iterable[str] = PLATFORMS) -> str:
    """One-line description of each stage (used by CLI help and the UI)."""
    labels = ", ".join(PLATFORM_LABELS[p] for p in platforms)
    return (
        "1) discover: search the web and bucket URLs by platform "
        f"({labels}); 2) research: one specialist per platform fetches and summarises each "
        "URL; 3) synthesize: merge the findings into a single markdown report."
    )
