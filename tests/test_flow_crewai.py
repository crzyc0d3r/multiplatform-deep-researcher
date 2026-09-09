"""Checks for the CrewAI flow that need the real-mode stack (skipped when it is absent).

Nothing here calls an LLM.  The optional end-to-end check (``DEEP_RESEARCHER_E2E=1``)
kicks the flow off against the local fake MCP server with unreachable models to prove
that every stage isolates failures and the deterministic fallback report is produced.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("crewai")
pytest.importorskip("crewai_tools")
pytest.importorskip("mcp")

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from deep_researcher import flow  # noqa: E402
from deep_researcher.config import Settings  # noqa: E402
from deep_researcher.report import report_has_all_sections  # noqa: E402
from deep_researcher.tools import stdio_server_params  # noqa: E402

FAKE_SERVER = Path(__file__).resolve().parent / "fake_mcp_server.py"


@pytest.fixture
def settings():
    return Settings.from_env(
        {"BRIGHT_DATA_API_TOKEN": "fake-token", "OPENAI_API_KEY": "sk-invalid", "RESPONSE_MODEL": "ollama/gpt-oss"},
        dotenv=False,
    )


def test_helpers_parse_llm_output():
    assert flow._parse_json_block('```json\n{"web": ["https://e.com/a"]}\n```') == {"web": ["https://e.com/a"]}
    assert flow._parse_json_block('Final answer: {"platform": "x", "url": "u", "summary": "s"} thanks') == {"platform": "x", "url": "u", "summary": "s"}
    assert flow._parse_json_block("no json here") == {}

    class TaskOutput:
        pydantic = None
        json_dict = {"platform": "web", "url": "https://e.com/a", "summary": "s"}
        raw = "ignored"

    assert flow._task_payload(TaskOutput())["url"] == "https://e.com/a"


def test_flow_builds_with_models_and_server_params(settings):
    research_flow = flow.DeepResearchFlow(settings=settings, cap=2)
    assert research_flow.cap == 2
    assert research_flow.server_params.command == "npx" and "@brightdata/mcp" in research_flow.server_params.args
    assert research_flow.server_params.env["API_TOKEN"] == "fake-token" and research_flow.server_params.env["PRO_MODE"] == "true"
    assert research_flow.search_llm.model.endswith("gpt-4o")
    assert research_flow.specialist_llm.model.endswith("o3-mini")
    assert research_flow.response_llm.model.endswith("gpt-oss")
    assert research_flow.state.query == ""


@pytest.mark.skipif(not os.environ.get("DEEP_RESEARCHER_E2E"), reason="set DEEP_RESEARCHER_E2E=1 to run the slow fallback check")
def test_flow_isolates_failures_and_falls_back(settings):
    research_flow = flow.DeepResearchFlow(settings=settings, cap=2)
    research_flow.server_params = stdio_server_params(
        {"command": sys.executable, "args": [str(FAKE_SERVER)], "env": {"API_TOKEN": "fake", "PRO_MODE": "true"}}
    )
    markdown = research_flow.kickoff(inputs={"query": "solid-state batteries for electric vehicles"})
    assert report_has_all_sections(str(markdown))
    assert any(error.startswith("discover:") for error in research_flow.state.errors)
    assert any(error.startswith("synthesize:") for error in research_flow.state.errors)
