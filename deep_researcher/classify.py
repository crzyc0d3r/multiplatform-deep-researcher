"""Deterministic URL classification: domain -> platform, de-duplication, per-bucket cap.

These are exactly the rules the discovery agent is asked to follow in its prompt
(see :mod:`deep_researcher.agents`), so the offline path applies them directly and
the CrewAI path re-applies them to validate whatever the LLM returned.

Rules
-----
* ``instagram.com/*``                   -> ``instagram``
* ``linkedin.com/*``                    -> ``linkedin``
* ``youtube.com/*`` and ``youtu.be/*``  -> ``youtube``
* ``x.com/*`` and ``twitter.com/*``     -> ``x``
* any other http(s) page with a path    -> ``web`` (an article / blog post)
* bare landing pages (no path) and non-http URLs are dropped
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .schemas import PLATFORMS, SearchHit, URLBuckets

#: Registered domains that map to a social platform (subdomains match too).
PLATFORM_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "instagram": ("instagram.com",),
    "linkedin": ("linkedin.com",),
    "youtube": ("youtube.com", "youtu.be"),
    "x": ("x.com", "twitter.com"),
}

#: Hosts treated as the same site when de-duplicating.
HOST_ALIASES: Dict[str, str] = {"twitter.com": "x.com"}

#: Query parameters that never change the page content (tracking / sharing noise).
TRACKING_PARAMS = frozenset({"fbclid", "gclid", "igsh", "igshid", "ref_src", "ref_url", "si", "feature", "mc_cid", "mc_eid"})
TRACKING_PREFIXES = ("utm_",)

#: Common mobile / www prefixes ignored when comparing hosts.
_HOST_PREFIXES = ("www.", "m.", "mobile.")

#: Default maximum number of URLs kept per platform bucket.
DEFAULT_CAP = 3


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _strip_prefixes(host: str) -> str:
    for prefix in _HOST_PREFIXES:
        if host.startswith(prefix) and len(host) > len(prefix):
            return host[len(prefix):]
    return host


def canonical_url(url: str) -> Optional[str]:
    """Return a cleaned absolute URL or ``None`` when the input is not a web page.

    Cleaning keeps the URL usable by the scraping tools: lower-cased scheme/host,
    fragment removed, tracking parameters removed, trailing slash trimmed on
    non-root paths.  A missing scheme is assumed to be ``https``.
    """
    if not isinstance(url, str):
        return None
    text = url.strip().strip("<>\"'")
    if not text:
        return None
    if "://" not in text:
        if text.startswith("//"):
            text = "https:" + text
        elif "." in text.split("/", 1)[0] and not text.startswith(("mailto:", "javascript:")):
            text = "https://" + text
        else:
            return None
    try:
        parts = urlsplit(text)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower()
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"
    query_items = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key not in TRACKING_PARAMS and not key.startswith(TRACKING_PREFIXES)
    ]
    query = urlencode(query_items, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def dedupe_key(url: str) -> Optional[str]:
    """Key used to detect duplicates (ignores scheme, ``www.``/``m.`` and host aliases)."""
    canonical = canonical_url(url)
    if canonical is None:
        return None
    parts = urlsplit(canonical)
    host = _strip_prefixes(parts.hostname or "")
    host = HOST_ALIASES.get(host, host)
    return urlunsplit(("", host, parts.path, parts.query, "")).lstrip("/")


def platform_for(url: str) -> Optional[str]:
    """Classify a URL into one of :data:`PLATFORMS`, or ``None`` if it should be dropped."""
    canonical = canonical_url(url)
    if canonical is None:
        return None
    parts = urlsplit(canonical)
    host = parts.hostname or ""
    # A bare landing page (no path, no query) is never a post or an article.
    if not parts.path.strip("/") and not parts.query:
        return None
    for platform, domains in PLATFORM_DOMAINS.items():
        if any(_host_matches(host, domain) for domain in domains):
            return platform
    # Everything else with a real path is treated as an article / blog page.
    return "web"


UrlLike = Union[str, SearchHit]


def _url_of(item: UrlLike) -> str:
    return item.url if isinstance(item, SearchHit) else str(item)


def bucket_urls(items: Iterable[UrlLike], cap: int = DEFAULT_CAP) -> URLBuckets:
    """Classify, de-duplicate and cap URLs while preserving their incoming order.

    Order matters: search results arrive ranked by usefulness, so the first ``cap``
    valid URLs of each platform win.  Duplicates are removed across *all* buckets.
    """
    if cap < 0:
        raise ValueError("cap must be >= 0")
    buckets = URLBuckets()
    seen: set = set()
    for item in items:
        raw = _url_of(item)
        platform = platform_for(raw)
        if platform is None:
            continue
        key = dedupe_key(raw)
        if key is None or key in seen:
            continue
        seen.add(key)
        target = buckets.get(platform)
        if len(target) < cap:
            target.append(canonical_url(raw))  # type: ignore[arg-type]
    return buckets


def sanitize_buckets(buckets: URLBuckets, cap: int = DEFAULT_CAP) -> URLBuckets:
    """Re-apply the strict rules to buckets produced elsewhere (e.g. by an LLM).

    URLs filed under the wrong platform are moved, duplicates are dropped and each
    bucket is capped.  The per-bucket order is preserved.
    """
    return bucket_urls(buckets.all_urls(), cap=cap)


def explain_drops(items: Sequence[UrlLike], cap: int = DEFAULT_CAP) -> List[Tuple[str, str]]:
    """Return ``(url, reason)`` for every input that :func:`bucket_urls` would discard."""
    reasons: List[Tuple[str, str]] = []
    seen: set = set()
    counts = {platform: 0 for platform in PLATFORMS}
    for item in items:
        raw = _url_of(item)
        platform = platform_for(raw)
        if platform is None:
            reasons.append((raw, "not a scrapeable page (invalid URL or landing page)"))
            continue
        key = dedupe_key(raw)
        if key in seen:
            reasons.append((raw, "duplicate"))
            continue
        seen.add(key)
        if counts[platform] >= cap:
            reasons.append((raw, f"{platform} bucket already has {cap} URLs"))
            continue
        counts[platform] += 1
    return reasons
