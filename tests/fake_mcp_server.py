"""A tiny stdio MCP server that mimics the Bright Data Web MCP tool names.

Used by the test-suite to exercise :class:`deep_researcher.tools.BrightDataWebTools`
end-to-end (real MCP transport, no network, no token).  It serves the same fixtures
as :class:`MockWebTools`, formatted the way the real server formats them: SERP
markdown for ``search_engine``, JSON records for ``web_data_*`` and markdown for
``scrape_as_markdown``.  Requires the ``mcp`` package.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP  # noqa: E402
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP  # noqa: E402

from deep_researcher.tools import MockWebTools  # noqa: E402

server = FastMCP("fake-brightdata")
fixtures = MockWebTools()


@server.tool()
def search_engine(query: str, engine: str = "google") -> str:
    """Return search results as SERP-style markdown (like the real tool)."""
    hits = fixtures.search_engine(query)
    lines = [f"{i}. [{hit.title}]({hit.url})\n   {hit.snippet}" for i, hit in enumerate(hits, start=1)]
    return "\n".join(lines)


def _record(tool: str, platform: str, url: str) -> str:
    content = getattr(fixtures, tool)(url)
    record = dict(content.metadata)
    record.update({"url": url, "title": content.title, "description": content.text})
    return json.dumps([record])


@server.tool()
def web_data_instagram_posts(url: str) -> str:
    """Instagram post record as JSON."""
    return _record("web_data_instagram_posts", "instagram", url)


@server.tool()
def web_data_linkedin_posts(url: str) -> str:
    """LinkedIn post record as JSON."""
    return _record("web_data_linkedin_posts", "linkedin", url)


@server.tool()
def web_data_youtube_videos(url: str) -> str:
    """YouTube video record as JSON."""
    return _record("web_data_youtube_videos", "youtube", url)


@server.tool()
def web_data_x_posts(url: str) -> str:
    """X post record as JSON."""
    return _record("web_data_x_posts", "x", url)


@server.tool()
def scrape_as_markdown(url: str) -> str:
    """Web page as markdown."""
    if "fail" in url:
        raise ValueError("simulated scrape failure")
    content = fixtures.scrape_as_markdown(url)
    return content.text if content.text.startswith("#") else f"# {content.title}\n\n{content.text}"


if __name__ == "__main__":
    if os.environ.get("API_TOKEN") is None:
        print("fake server expects API_TOKEN in env (mirrors the real server)", file=sys.stderr)
    server.run(transport="stdio")
