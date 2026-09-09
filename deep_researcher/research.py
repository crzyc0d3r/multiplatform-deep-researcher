"""Single entry point used by the CLI and the Streamlit app.

:func:`run_deep_research` picks a runner based on the requested mode and what is
installed / configured:

* ``offline`` - :class:`MockWebTools` + deterministic stages (always available)
* ``mcp``     - :class:`BrightDataWebTools` + deterministic stages (live data, no LLM)
* ``crewai``  - the CrewAI flow with LLM agents and Bright Data MCP tools
* ``auto``    - ``crewai`` when possible, otherwise ``offline`` (default)
"""
from __future__ import annotations

from typing import Optional

from .config import MODE_AUTO, MODE_CREWAI, MODE_MCP, MODE_OFFLINE, ModeDecision, Settings, resolve_mode
from .pipeline import StageCallback, run_pipeline
from .schemas import ResearchReport
from .tools import MockWebTools, WebTools


def run_deep_research(
    query: str,
    mode: str = MODE_AUTO,
    offline: Optional[bool] = None,
    settings: Optional[Settings] = None,
    tools: Optional[WebTools] = None,
    cap: Optional[int] = None,
    on_stage: Optional[StageCallback] = None,
) -> ResearchReport:
    """Run the full three-stage research pipeline and return a :class:`ResearchReport`.

    ``offline=True`` is shorthand for ``mode="offline"``.  ``tools`` can inject any
    :class:`WebTools` backend into the deterministic runner (tests do this).
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    settings = settings or Settings.from_env()
    cap = settings.max_per_bucket if cap is None else cap
    if offline:
        mode = MODE_OFFLINE
    decision: ModeDecision = resolve_mode(settings, mode)

    if decision.mode == MODE_CREWAI:
        from .flow import run_flow  # heavy import, only on the real path

        report = run_flow(query, settings=settings, cap=cap, on_stage=on_stage)
        report.notes = decision.reasons + report.notes
        return report

    if decision.mode == MODE_MCP:
        from .tools import BrightDataWebTools

        with BrightDataWebTools(token=settings.bright_data_api_token) as live_tools:
            report = run_pipeline(query, tools=live_tools, cap=cap, on_stage=on_stage, mode=MODE_MCP)
        report.notes = decision.reasons + report.notes
        return report

    report = run_pipeline(query, tools=tools or MockWebTools(), cap=cap, on_stage=on_stage, mode=MODE_OFFLINE)
    report.notes = decision.reasons + report.notes
    return report
