"""Tool backends that expose the Bright Data Web MCP tool interface.

Two implementations share the :class:`WebTools` protocol:

* :class:`MockWebTools`       - reads JSON/markdown fixtures from ``fixtures/`` and needs
                                nothing but the standard library (the default, used by
                                the offline path and the test-suite).
* :class:`BrightDataWebTools` - talks to the real ``@brightdata/mcp`` server over stdio
                                with the ``mcp`` Python SDK (imported lazily).  It lets
                                the deterministic pipeline run on live data without any
                                LLM; the CrewAI flow hands the same MCP tools to agents
                                through ``crewai_tools.MCPServerAdapter`` instead.

Tool names mirror the MCP server so the two paths stay interchangeable:
``search_engine``, ``web_data_instagram_posts``, ``web_data_linkedin_posts``,
``web_data_youtube_videos``, ``web_data_x_posts`` and ``scrape_as_markdown``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from .classify import canonical_url
from .schemas import PLATFORMS, FetchedContent, SearchHit
from .summarize import tokenize

#: MCP tool used to fetch each platform (also the CrewAI ``tools_map``).
PLATFORM_TOOL_NAMES: Dict[str, str] = {
    "instagram": "web_data_instagram_posts",
    "linkedin": "web_data_linkedin_posts",
    "youtube": "web_data_youtube_videos",
    "x": "web_data_x_posts",
    "web": "scrape_as_markdown",
}
SEARCH_TOOL_NAME = "search_engine"
BRIGHT_DATA_MCP_PACKAGE = "@brightdata/mcp"
BRIGHT_DATA_TOKEN_ENV = "BRIGHT_DATA_API_TOKEN"

#: Root of the repository (``fixtures/`` lives next to the package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURES_DIR = PROJECT_ROOT / "fixtures"

REAL_MODE_INSTALL_HINT = (
    "The Bright Data MCP backend needs the `mcp` package (and Node.js for `npx`). "
    "Install the real-mode extras with `pip install -r requirements-real.txt`."
)


class MissingCredentialsError(RuntimeError):
    """Raised when a live backend is requested without the required API token."""


class ToolCallError(RuntimeError):
    """Raised when an MCP tool call reports an error."""


@runtime_checkable
class WebTools(Protocol):
    """The tool surface both stage 1 and stage 2 rely on."""

    name: str

    def search_engine(self, query: str, engine: str = "google") -> List[SearchHit]: ...

    def web_data_instagram_posts(self, url: str) -> FetchedContent: ...

    def web_data_linkedin_posts(self, url: str) -> FetchedContent: ...

    def web_data_youtube_videos(self, url: str) -> FetchedContent: ...

    def web_data_x_posts(self, url: str) -> FetchedContent: ...

    def scrape_as_markdown(self, url: str) -> FetchedContent: ...


def fetch_for_platform(tools: WebTools, platform: str, url: str) -> FetchedContent:
    """Dispatch a URL to the tool that matches its platform."""
    try:
        tool_name = PLATFORM_TOOL_NAMES[platform]
    except KeyError as exc:
        raise KeyError(f"unknown platform {platform!r}; expected one of {PLATFORMS}") from exc
    return getattr(tools, tool_name)(url)


# --------------------------------------------------------------------------- #
# Bright Data MCP server configuration (framework-neutral)
# --------------------------------------------------------------------------- #
def bright_data_server_config(token: Optional[str] = None, pro_mode: bool = True) -> Dict[str, Any]:
    """Stdio launch configuration for ``npx @brightdata/mcp`` as a plain dict.

    ``PRO_MODE=true`` enables the platform-specific ``web_data_*`` tools.  Convert the
    dict with :func:`stdio_server_params` when the ``mcp`` package is installed.
    """
    token = token or os.getenv(BRIGHT_DATA_TOKEN_ENV)
    if not token:
        raise MissingCredentialsError(
            f"{BRIGHT_DATA_TOKEN_ENV} is not set. Add it to your .env (see .env.example) "
            "or run with --offline."
        )
    return {
        "command": "npx",
        "args": ["-y", BRIGHT_DATA_MCP_PACKAGE],
        "env": {"API_TOKEN": token, "PRO_MODE": "true" if pro_mode else "false"},
    }


def stdio_server_params(config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
    """Build ``mcp.StdioServerParameters`` (lazy import) from :func:`bright_data_server_config`."""
    try:
        from mcp import StdioServerParameters
    except ImportError as exc:
        raise ImportError(REAL_MODE_INSTALL_HINT) from exc
    config = config or bright_data_server_config(**kwargs)
    return StdioServerParameters(command=config["command"], args=list(config["args"]), env=dict(config["env"]))


# --------------------------------------------------------------------------- #
# Parsing helpers shared by live backends
# --------------------------------------------------------------------------- #
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s<>()\"']+")
_SEARCH_ENGINE_HOSTS = ("google.", "bing.", "yandex.", "duckduckgo.", "gstatic.", "googleusercontent.")
_TEXT_FIELDS = (
    "transcript", "description", "post_text", "text", "content", "caption", "body", "summary",
    "title", "headline", "hashtags",
)
_TITLE_FIELDS = ("title", "post_title", "headline", "name")


def _json_or_none(text: str) -> Any:
    text = text.strip()
    if not text or text[0] not in "[{":
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def parse_search_results(payload: str) -> List[SearchHit]:
    """Turn a ``search_engine`` payload (JSON or SERP markdown) into ordered hits."""
    hits: List[SearchHit] = []
    seen: set = set()

    def add(url: str, title: str = "", snippet: str = "") -> None:
        clean = canonical_url(url)
        if clean is None or clean in seen:
            return
        host = clean.split("/")[2]
        if any(marker in host for marker in _SEARCH_ENGINE_HOSTS):
            return
        seen.add(clean)
        hits.append(SearchHit(url=clean, title=title.strip(), snippet=snippet.strip()))

    data = _json_or_none(payload)
    if isinstance(data, dict):
        for key in ("organic", "results", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                hit = SearchHit.from_dict(item)
                if hit.url:
                    add(hit.url, hit.title, hit.snippet)
        if hits:
            return hits
    for title, url in _MD_LINK_RE.findall(payload):
        add(url, title)
    if not hits:
        for url in _BARE_URL_RE.findall(payload):
            add(url.rstrip(".,;"))
    return hits


def _flatten_text(value: Any, depth: int = 0) -> str:
    if value is None or depth > 3:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(part for part in (_flatten_text(v, depth + 1) for v in value) if part)
    if isinstance(value, dict):
        return "\n".join(part for part in (_flatten_text(v, depth + 1) for v in value.values()) if part)
    return str(value)


def content_from_payload(platform: str, url: str, payload: str) -> FetchedContent:
    """Normalise a ``web_data_*`` / ``scrape_as_markdown`` payload into :class:`FetchedContent`."""
    data = _json_or_none(payload)
    if isinstance(data, list):
        data = next((item for item in data if isinstance(item, dict)), None)
    if isinstance(data, dict):
        title = next((str(data[k]) for k in _TITLE_FIELDS if data.get(k)), "")
        text_parts = [_flatten_text(data[k]) for k in _TEXT_FIELDS if data.get(k)]
        metadata = {
            key: value
            for key, value in data.items()
            if key not in ("transcript", "description", "post_text", "text", "content", "caption", "body")
            and not isinstance(value, (dict, list))
        }
        text = "\n\n".join(part for part in text_parts if part)
        return FetchedContent(url=url, platform=platform, title=title, text=text or payload, metadata=metadata)
    heading = re.search(r"^\s*#\s+(.+)$", payload, flags=re.M)
    return FetchedContent(
        url=url,
        platform=platform,
        title=heading.group(1).strip() if heading else "",
        text=payload,
        metadata={"format": "markdown"},
    )


# --------------------------------------------------------------------------- #
# Mock backend
# --------------------------------------------------------------------------- #
class MockWebTools:
    """Fixture-backed implementation of the MCP tool surface (no network, no keys).

    ``fixtures/search_results.json`` holds a few sample topics, each with keywords and
    an ordered list of search hits across all five platforms; ``fixtures/contents.json``
    maps URLs to post/page contents (web pages live in ``fixtures/pages/*.md``).  Every
    call is recorded in :attr:`calls` so tests and the UI can show what happened.
    """

    name = "mock-fixtures"

    def __init__(self, fixtures_dir: Optional[os.PathLike] = None):
        self.fixtures_dir = Path(fixtures_dir) if fixtures_dir else DEFAULT_FIXTURES_DIR
        self._search_index = self._load_json("search_results.json")
        self._contents = {
            (canonical_url(url) or url): entry
            for url, entry in self._load_json("contents.json").items()
        }
        self.calls: List[Tuple[str, str]] = []
        self.last_topic: Optional[str] = None
        self.last_hits: List[SearchHit] = []

    # -- fixtures ------------------------------------------------------------
    def _load_json(self, name: str) -> Any:
        path = self.fixtures_dir / name
        if not path.exists():
            raise FileNotFoundError(f"fixture file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @property
    def topics(self) -> List[str]:
        return [topic["id"] for topic in self._search_index.get("topics", [])]

    def match_topic(self, query: str) -> Optional[Dict[str, Any]]:
        """Pick the fixture topic whose keywords overlap the query the most."""
        terms = set(tokenize(query))
        best: Optional[Dict[str, Any]] = None
        best_score = 0
        for topic in self._search_index.get("topics", []):
            keywords = set(tokenize(" ".join(topic.get("keywords", []))))
            score = len(terms & keywords)
            if score > best_score:
                best, best_score = topic, score
        return best

    # -- MCP-shaped tools ------------------------------------------------------
    def search_engine(self, query: str, engine: str = "google") -> List[SearchHit]:
        self.calls.append((SEARCH_TOOL_NAME, query))
        topic = self.match_topic(query)
        if topic is None:
            self.last_topic = "fallback"
            results = self._search_index.get("fallback", [])
        else:
            self.last_topic = topic["id"]
            results = topic.get("results", [])
        self.last_hits = [SearchHit.from_dict(item) for item in results]
        return list(self.last_hits)

    def _fetch(self, tool_name: str, platform: str, url: str) -> FetchedContent:
        self.calls.append((tool_name, url))
        key = canonical_url(url) or url
        entry = self._contents.get(key)
        if entry is None:
            return FetchedContent(
                url=url,
                platform=platform,
                title=url,
                text=f"No fixture content is available for {url}. The offline backend only knows the sample pages listed in fixtures/contents.json.",
                metadata={"fixture": False, "tool": tool_name},
            )
        text = entry.get("text", "")
        if entry.get("file"):
            text = (self.fixtures_dir / entry["file"]).read_text(encoding="utf-8")
        metadata = dict(entry.get("metadata", {}))
        metadata.setdefault("fixture", True)
        metadata["tool"] = tool_name
        return FetchedContent(
            url=url,
            platform=entry.get("platform", platform),
            title=entry.get("title", ""),
            text=text,
            metadata=metadata,
        )

    def web_data_instagram_posts(self, url: str) -> FetchedContent:
        return self._fetch("web_data_instagram_posts", "instagram", url)

    def web_data_linkedin_posts(self, url: str) -> FetchedContent:
        return self._fetch("web_data_linkedin_posts", "linkedin", url)

    def web_data_youtube_videos(self, url: str) -> FetchedContent:
        return self._fetch("web_data_youtube_videos", "youtube", url)

    def web_data_x_posts(self, url: str) -> FetchedContent:
        return self._fetch("web_data_x_posts", "x", url)

    def scrape_as_markdown(self, url: str) -> FetchedContent:
        return self._fetch("scrape_as_markdown", "web", url)


# --------------------------------------------------------------------------- #
# Live Bright Data backend (lazy: needs `mcp` + Node.js + an API token)
# --------------------------------------------------------------------------- #
class _StdioMcpSession:
    """Keeps one MCP stdio session alive on a background event loop.

    The ``mcp`` client is async and its context managers must be entered and exited
    from the same task, so the session lives inside a single coroutine that waits
    on a "close" event; synchronous callers submit tool calls to that loop.
    """

    def __init__(self, config: Dict[str, Any], timeout: float = 180.0):
        self.config = config
        self.timeout = timeout
        self._loop = None
        self._thread = None
        self._session = None
        self._closed = None
        self._task = None

    def start(self) -> None:
        import asyncio
        import threading

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="brightdata-mcp", daemon=True)
        self._thread.start()
        future = asyncio.run_coroutine_threadsafe(self._open(), self._loop)
        future.result(self.timeout)

    async def _open(self) -> None:
        import asyncio

        loop = asyncio.get_running_loop()
        self._closed = asyncio.Event()
        ready: "asyncio.Future[bool]" = loop.create_future()
        self._task = asyncio.ensure_future(self._run(ready))
        await ready

    async def _run(self, ready: Any) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        params = stdio_server_params(self.config)
        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    self._session = session
                    if not ready.done():
                        ready.set_result(True)
                    await self._closed.wait()
        except BaseException as exc:  # noqa: BLE001 - surface startup failures to the caller
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else RuntimeError(str(exc)))
        finally:
            self._session = None

    def call(self, name: str, arguments: Dict[str, Any]) -> str:
        import asyncio

        if self._session is None or self._loop is None:
            raise RuntimeError("MCP session is not open")
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(name, arguments), self._loop)
        result = future.result(self.timeout)
        texts = [getattr(part, "text", "") for part in getattr(result, "content", None) or [] if getattr(part, "type", "") == "text"]
        text = "\n".join(t for t in texts if t)
        # mcp 1.x exposes ``isError``, mcp 2.x ``is_error``
        if getattr(result, "is_error", None) or getattr(result, "isError", False):
            raise ToolCallError(f"{name} failed: {text[:500]}")
        return text

    def close(self) -> None:
        if self._loop is None:
            return
        if self._closed is not None:
            self._loop.call_soon_threadsafe(self._closed.set)
        if self._task is not None:
            try:
                import asyncio

                asyncio.run_coroutine_threadsafe(self._await_task(), self._loop).result(self.timeout)
            except Exception:  # noqa: BLE001 - best effort shutdown
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._loop.close()
        self._loop = None
        self._thread = None

    async def _await_task(self) -> None:
        if self._task is not None:
            await self._task


class BrightDataWebTools:
    """Live implementation of :class:`WebTools` on top of the Bright Data Web MCP server.

    Usage::

        with BrightDataWebTools() as tools:      # reads BRIGHT_DATA_API_TOKEN
            hits = tools.search_engine("solid-state batteries")

    The server is started lazily on first use and shut down by ``close()`` /
    ``__exit__``.  Requires ``pip install mcp`` and Node.js (``npx``).
    """

    name = "brightdata-mcp"

    def __init__(
        self,
        token: Optional[str] = None,
        pro_mode: bool = True,
        engine: str = "google",
        timeout: float = 180.0,
        server_config: Optional[Dict[str, Any]] = None,
    ):
        self.config = server_config or bright_data_server_config(token, pro_mode)
        self.engine = engine
        self.timeout = timeout
        self._session: Optional[_StdioMcpSession] = None
        self.calls: List[Tuple[str, str]] = []
        self.last_hits: List[SearchHit] = []

    # -- lifecycle -----------------------------------------------------------
    def open(self) -> "BrightDataWebTools":
        if self._session is None:
            try:
                import mcp  # noqa: F401
            except ImportError as exc:
                raise ImportError(REAL_MODE_INSTALL_HINT) from exc
            session = _StdioMcpSession(self.config, timeout=self.timeout)
            session.start()
            self._session = session
        return self

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> "BrightDataWebTools":
        return self.open()

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        self.open()
        assert self._session is not None
        return self._session.call(name, arguments)

    # -- MCP-shaped tools ------------------------------------------------------
    def search_engine(self, query: str, engine: Optional[str] = None) -> List[SearchHit]:
        self.calls.append((SEARCH_TOOL_NAME, query))
        payload = self.call_tool(SEARCH_TOOL_NAME, {"query": query, "engine": engine or self.engine})
        self.last_hits = parse_search_results(payload)
        return list(self.last_hits)

    def _fetch(self, tool_name: str, platform: str, url: str) -> FetchedContent:
        self.calls.append((tool_name, url))
        payload = self.call_tool(tool_name, {"url": url})
        content = content_from_payload(platform, url, payload)
        content.metadata["tool"] = tool_name
        return content

    def web_data_instagram_posts(self, url: str) -> FetchedContent:
        return self._fetch("web_data_instagram_posts", "instagram", url)

    def web_data_linkedin_posts(self, url: str) -> FetchedContent:
        return self._fetch("web_data_linkedin_posts", "linkedin", url)

    def web_data_youtube_videos(self, url: str) -> FetchedContent:
        return self._fetch("web_data_youtube_videos", "youtube", url)

    def web_data_x_posts(self, url: str) -> FetchedContent:
        return self._fetch("web_data_x_posts", "x", url)

    def scrape_as_markdown(self, url: str) -> FetchedContent:
        return self._fetch("scrape_as_markdown", "web", url)
