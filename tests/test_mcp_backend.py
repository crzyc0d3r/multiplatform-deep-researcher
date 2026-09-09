"""Exercise the live MCP backend against a local fake server (skipped without ``mcp``)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from deep_researcher.pipeline import run_pipeline  # noqa: E402
from deep_researcher.report import report_has_all_sections  # noqa: E402
from deep_researcher.tools import BrightDataWebTools, ToolCallError  # noqa: E402

FAKE_SERVER = Path(__file__).resolve().parent / "fake_mcp_server.py"


@pytest.fixture(scope="module")
def live_tools():
    config = {"command": sys.executable, "args": [str(FAKE_SERVER)], "env": {"API_TOKEN": "fake", "PRO_MODE": "true"}}
    with BrightDataWebTools(server_config=config, timeout=60) as backend:
        yield backend


def test_search_and_fetch_over_real_mcp_transport(live_tools):
    hits = live_tools.search_engine("solid-state batteries for electric vehicles")
    assert hits and hits[0].url.startswith("https://www.gridwatch-review.com/")
    assert hits[0].title.startswith("Solid-state batteries in 2026")
    assert live_tools.last_hits == hits

    post = live_tools.web_data_x_posts("https://x.com/gridstack_energy/status/1900000000000000011")
    assert post.platform == "x" and "sulfide" in post.text.lower()
    assert post.metadata["user_posted"] == "@gridstack_energy" and post.metadata["tool"] == "web_data_x_posts"

    page = live_tools.scrape_as_markdown("https://notes.voltfield.org/solid-state-supply-chain")
    assert page.title == "The solid-state supply chain problem nobody talks about"
    assert page.metadata["format"] == "markdown"

    with pytest.raises(ToolCallError):
        live_tools.scrape_as_markdown("https://example.com/this-will-fail")


def test_deterministic_pipeline_runs_on_live_tools(live_tools):
    result = run_pipeline("solid-state batteries for electric vehicles", tools=live_tools, mode="mcp")
    assert result.mode == "mcp" and result.stats["backend"] == "brightdata-mcp"
    assert result.buckets.counts() == {"instagram": 3, "linkedin": 3, "youtube": 3, "x": 3, "web": 3}
    assert len(result.findings) == 15 and all(f.ok for f in result.findings)
    assert report_has_all_sections(result.markdown)
    assert "Most engagement" in result.markdown
