"""Deterministic markdown report builder (the offline synthesis stage).

Given the specialists' findings it writes the same four sections the LLM synthesis
agent is asked for - Executive Summary, Detailed Findings, Key Insights &
Implications, Sources & References - with numbered citations ``[n]`` that resolve
to links in the last section.  No model is involved: every sentence in the report
is either extracted from a source or a templated observation about the sources
(counts, shared themes, engagement, recency, coverage gaps).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .agents import REPORT_SECTIONS
from .schemas import PLATFORM_LABELS, PLATFORMS, SpecialistOutput, URLBuckets
from .summarize import extract_keywords, score_sentences, split_sentences, term_document_index, tokenize

_ENGAGEMENT_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("views", "views"),
    ("likes", "likes"),
    ("num_likes", "likes"),
    ("reposts", "reposts"),
    ("num_comments", "comments"),
    ("comments", "comments"),
    ("shares", "shares"),
)
_DATE_RE = re.compile(r"\d{4}-\d{2}(?:-\d{2})?")


def _label(platform: str) -> str:
    return PLATFORM_LABELS.get(platform, platform.capitalize())


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _first_sentence(summary: str) -> str:
    sentences = split_sentences(summary)
    if sentences:
        return sentences[0]
    return summary.strip().splitlines()[0].lstrip("-* ").strip() if summary.strip() else ""


def _headline(findings: Sequence[SpecialistOutput], query: str) -> Tuple[SpecialistOutput, str]:
    """The single most query-relevant sentence across all summaries (ties -> first source)."""
    best: Tuple[float, int, SpecialistOutput, str] = (float("-inf"), 0, findings[0], "")
    for position, finding in enumerate(findings):
        sentences = split_sentences(finding.summary)
        if not sentences:
            continue
        scores = score_sentences(sentences, query)
        index = max(range(len(sentences)), key=lambda i: (scores[i], -i))
        if scores[index] > best[0]:
            best = (scores[index], position, finding, sentences[index])
    if not best[3]:
        return findings[0], _first_sentence(findings[0].summary)
    return best[2], best[3]


def _bullets(summary: str) -> List[str]:
    """Render a summary as bullet lines regardless of how the specialist formatted it."""
    lines = [line.strip() for line in summary.splitlines() if line.strip()]
    if lines and all(line.startswith(("-", "*", "•")) for line in lines):
        return [line.lstrip("-*• ").strip() for line in lines]
    sentences = split_sentences(summary)
    return sentences or ([summary.strip()] if summary.strip() else [])


def _engagement(meta: Dict[str, Any]) -> Optional[Tuple[int, str]]:
    """Return the largest numeric engagement figure found in the metadata."""
    best: Optional[Tuple[int, str]] = None
    source = meta.get("engagement") if isinstance(meta.get("engagement"), dict) else meta
    for key, label in _ENGAGEMENT_FIELDS:
        value = source.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            number = int(str(value).replace(",", ""))
        except ValueError:
            continue
        if best is None or number > best[0]:
            best = (number, label)
    return best


def _date(meta: Dict[str, Any]) -> Optional[str]:
    for key in ("date", "date_posted", "date_published", "published_at", "created_at"):
        value = meta.get(key)
        if value:
            match = _DATE_RE.search(str(value))
            if match:
                return match.group(0)
    return None


def _author(meta: Dict[str, Any]) -> Optional[str]:
    for key in ("author", "user_posted", "user_id", "youtuber", "channel", "username"):
        value = meta.get(key)
        if value:
            return str(value)
    return None


def _byline(finding: SpecialistOutput) -> str:
    parts: List[str] = []
    author = _author(finding.metadata)
    if author:
        parts.append(author)
    date = _date(finding.metadata)
    if date:
        parts.append(date)
    engagement = _engagement(finding.metadata)
    if engagement:
        parts.append(f"{engagement[0]:,} {engagement[1]}")
    return " · ".join(parts)


def _themes(findings: Sequence[SpecialistOutput], query: str, limit: int = 5) -> List[Tuple[str, List[int]]]:
    """Terms shared by at least two sources, with the indexes of those sources."""
    texts = [f.summary for f in findings]
    index = term_document_index(texts)
    themes: List[Tuple[str, List[int]]] = []
    for term in extract_keywords(texts, top_n=25, exclude=[query]):
        docs = index.get(term, [])
        if len(docs) >= 2:
            themes.append((term, docs))
    themes.sort(key=lambda item: (-len({findings[i].platform for i in item[1]}), -len(item[1]), item[0]))
    return themes[:limit]


def _cite(numbers: Sequence[int]) -> str:
    return "".join(f"[{n}]" for n in numbers)


def build_report(
    query: str,
    buckets: URLBuckets,
    findings: Sequence[SpecialistOutput],
    mode: str = "offline",
) -> str:
    """Assemble the markdown report; always contains :data:`REPORT_SECTIONS`."""
    ok = [f for f in findings if f.ok]
    failed = [f for f in findings if not f.ok]
    numbers = {id(f): n for n, f in enumerate(ok, start=1)}
    platforms_with = [p for p in PLATFORMS if any(f.platform == p for f in ok)]
    platforms_without = [p for p in PLATFORMS if p not in platforms_with]
    themes = _themes(ok, query)
    lines: List[str] = []

    # ---- title ---------------------------------------------------------- #
    lines.append(f"# Research Report: {query}")
    lines.append("")
    lines.append(
        f"_{len(ok)} source{'s' if len(ok) != 1 else ''} across {len(platforms_with)} "
        f"platform{'s' if len(platforms_with) != 1 else ''} · {buckets.total()} URLs discovered · "
        f"generated by the {mode} pipeline_"
    )
    lines.append("")

    # ---- executive summary --------------------------------------------- #
    lines.append(f"## {REPORT_SECTIONS[0]}")
    lines.append("")
    if not ok:
        lines.append(f'- No usable sources were retrieved for "{query}".')
        if failed:
            lines.append(f"- {len(failed)} URL(s) failed during retrieval; see Detailed Findings.")
    else:
        coverage = _join([f"{_label(p)} ({len([f for f in ok if f.platform == p])})" for p in platforms_with])
        gap = f" Nothing usable was found on {_join([_label(p) for p in platforms_without])}." if platforms_without else ""
        lines.append(f'- **Coverage:** {len(ok)} sources were analysed for "{query}": {coverage}.{gap}')
        if themes:
            named = _join([f"*{term}*" for term, _ in themes[:3]])
            lines.append(f"- **Recurring themes:** {named} come up in more than one source (details below).")
        else:
            lines.append("- **Recurring themes:** none; every finding below rests on a single source.")
        lead, sentence = _headline(ok, query)
        if sentence:
            lines.append(f"- **Headline finding:** {sentence} {_cite([numbers[id(lead)]])}")
    lines.append("")

    # ---- detailed findings --------------------------------------------- #
    lines.append(f"## {REPORT_SECTIONS[1]}")
    lines.append("")
    for platform in platforms_with:
        group = [f for f in ok if f.platform == platform]
        lines.append(f"### {_label(platform)} ({len(group)} source{'s' if len(group) != 1 else ''})")
        lines.append("")
        for finding in group:
            byline = _byline(finding)
            heading = f"**{finding.title}** {_cite([numbers[id(finding)]])}"
            lines.append(heading + (f" — {byline}" if byline else ""))
            lines.append("")
            for bullet in _bullets(finding.summary) or ["(no summary available)"]:
                lines.append(f"- {bullet}")
            lines.append("")
    if failed:
        lines.append("### Retrieval issues")
        lines.append("")
        for finding in failed:
            lines.append(f"- {finding.url} ({_label(finding.platform)}): {finding.metadata.get('error', 'unknown error')}")
        lines.append("")
    if not ok and not failed:
        lines.append("_No findings._")
        lines.append("")

    # ---- key insights -------------------------------------------------- #
    lines.append(f"## {REPORT_SECTIONS[2]}")
    lines.append("")
    if themes:
        for term, docs in themes:
            plats = sorted({ok[i].platform for i in docs}, key=PLATFORMS.index)
            lines.append(
                f"- **{term}** is discussed by {len(docs)} sources on {len(plats)} platform"
                f"{'s' if len(plats) != 1 else ''} ({_join([_label(p) for p in plats])}) "
                f"{_cite([numbers[id(ok[i])] for i in docs])}."
            )
        cross = [term for term, docs in themes if len({ok[i].platform for i in docs}) > 1]
        if cross:
            lines.append(
                f"- **Implication:** themes echoed across platforms ({_join([f'*{t}*' for t in cross[:3]])}) "
                "are corroborated by independent sources and are the safest basis for conclusions; "
                "single-source claims should be verified before acting on them."
            )
    elif ok:
        lines.append("- No theme is shared by two or more sources; treat each finding as a single-source claim.")
    engaged = [(f, _engagement(f.metadata)) for f in ok if _engagement(f.metadata)]
    if engaged:
        top, (value, label) = max(engaged, key=lambda item: item[1][0])
        lines.append(
            f"- **Most engagement:** {top.title} on {_label(top.platform)} with {value:,} {label} "
            f"{_cite([numbers[id(top)]])}."
        )
    dated = [(f, _date(f.metadata)) for f in ok if _date(f.metadata)]
    if dated:
        newest, when = max(dated, key=lambda item: item[1])
        lines.append(f"- **Most recent item:** {when} — {newest.title} {_cite([numbers[id(newest)]])}.")
    if platforms_without and ok:
        lines.append(
            f"- **Coverage gap:** no usable results on {_join([_label(p) for p in platforms_without])}; "
            "a platform-specific search may surface more."
        )
    if failed:
        lines.append(f"- **Retrieval issues:** {len(failed)} URL(s) could not be fetched and are excluded from the findings.")
    if themes:
        follow_ups = ", ".join(f"`{query} {term}`" for term, _ in themes[:2])
        lines.append(f"- **Suggested follow-up searches:** {follow_ups}.")
    if not ok and not failed:
        lines.append("- Nothing to report.")
    lines.append("")

    # ---- sources ------------------------------------------------------- #
    lines.append(f"## {REPORT_SECTIONS[3]}")
    lines.append("")
    for finding in ok:
        n = numbers[id(finding)]
        byline = _byline(finding)
        lines.append(f"{n}. [{finding.title}]({finding.url}) — {_label(finding.platform)}" + (f", {byline}" if byline else ""))
    for finding in failed:
        lines.append(f"- {finding.url} — {_label(finding.platform)} (not retrieved)")
    if not findings:
        lines.append("_None._")
    lines.append("")
    lines.append(
        "_Summaries are extractive (sentences quoted from the sources); insights are computed from "
        "source overlap and metadata, not generated by a language model._"
        if mode != "crewai"
        else "_Fallback report assembled deterministically because the synthesis model was unavailable._"
    )
    return "\n".join(lines).rstrip() + "\n"


def report_has_all_sections(markdown: str) -> bool:
    """True when every heading in :data:`REPORT_SECTIONS` appears as a markdown heading."""
    return all(re.search(rf"^#{{1,6}}\s*\**{re.escape(name)}\**\s*$", markdown, flags=re.M) for name in REPORT_SECTIONS)


def query_terms(query: str) -> List[str]:
    """Convenience wrapper exposed for the UI (highlighting)."""
    return tokenize(query)
