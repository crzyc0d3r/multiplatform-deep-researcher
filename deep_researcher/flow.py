"""CrewAI Flow implementation of the three stages (the "real" path).

Stage 1 and 2 hand Bright Data Web MCP tools to CrewAI agents through
``crewai_tools.MCPServerAdapter``; stage 3 runs the synthesis agent on a local
Ollama model.  The prompts come from :mod:`deep_researcher.agents`, the schemas from
:mod:`deep_researcher.schemas`, and the deterministic helpers from
:mod:`deep_researcher.classify` / :mod:`deep_researcher.pipeline` validate or replace
LLM output when needed (URL sanitising, fallback report).

Importing this module requires the real-mode extras::

    pip install -r requirements-real.txt

Everything else in the package stays importable without them.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

REAL_MODE_INSTALL_HINT = (
    "The CrewAI path needs crewai, crewai-tools[mcp], mcp and pydantic. "
    "Install them with `pip install -r requirements-real.txt` "
    "(and run `ollama pull gpt-oss` for the local response model), "
    "or run with --offline."
)

try:
    from crewai import LLM, Agent, Crew, Process, Task
    from crewai.flow.flow import Flow, listen, start
    from crewai_tools import MCPServerAdapter
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(REAL_MODE_INSTALL_HINT) from exc

from . import agents as prompts
from .classify import DEFAULT_CAP, sanitize_buckets
from .config import Settings
from .pipeline import StageCallback, synthesize
from .schemas import PLATFORMS, ResearchReport, SpecialistOutput, URLBuckets, pydantic_models
from .tools import PLATFORM_TOOL_NAMES, SEARCH_TOOL_NAME, bright_data_server_config, stdio_server_params

log = logging.getLogger(__name__)
_models = pydantic_models()
FlowState = _models.FlowState


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _parse_json_block(text: str) -> Dict[str, Any]:
    """Extract the first JSON object from free text (tolerates code fences)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except ValueError:
        pass
    start_idx, end_idx = text.find("{"), text.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        try:
            data = json.loads(text[start_idx : end_idx + 1])
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}
    return {}


def _task_payload(task_output: Any) -> Dict[str, Any]:
    """Structured dict from a CrewAI task output (pydantic > json_dict > raw JSON)."""
    model = getattr(task_output, "pydantic", None)
    if model is not None:
        return model.model_dump()
    json_dict = getattr(task_output, "json_dict", None)
    if isinstance(json_dict, dict) and json_dict:
        return json_dict
    return _parse_json_block(str(getattr(task_output, "raw", task_output)))


def _adapter(server_params: Any, *tool_names: str) -> MCPServerAdapter:
    """Open the MCP server, filtering to the tools we need when the version allows it."""
    try:
        return MCPServerAdapter(server_params, *tool_names)
    except TypeError:  # older crewai-tools without tool filtering
        return MCPServerAdapter(server_params)


def make_llm(model: str, temperature: float, base_url: Optional[str] = None) -> LLM:
    kwargs: Dict[str, Any] = {"model": model, "temperature": temperature}
    if base_url and model.startswith("ollama/"):
        kwargs["base_url"] = base_url
    return LLM(**kwargs)


# --------------------------------------------------------------------------- #
# Flow
# --------------------------------------------------------------------------- #
class DeepResearchFlow(Flow[FlowState]):
    """``@start`` -> collect_urls -> dispatch_to_specialists -> synthesize_response."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        cap: int = DEFAULT_CAP,
        on_stage: Optional[StageCallback] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.settings = settings or Settings.from_env()
        self.cap = cap
        self._on_stage = on_stage or (lambda _name, _payload: None)
        self.server_params = stdio_server_params(bright_data_server_config(self.settings.bright_data_api_token))
        self.search_llm = make_llm(self.settings.search_model, temperature=0.0)
        self.specialist_llm = make_llm(self.settings.specialist_model, temperature=0.1)
        self.response_llm = make_llm(self.settings.response_model, temperature=0.3, base_url=self.settings.ollama_base_url)

    # -- stage 0 ---------------------------------------------------------------
    @start()
    def start_flow(self) -> str:
        """Entry point: the query is already in the state (``kickoff(inputs=...)``)."""
        if not self.state.query.strip():
            raise ValueError("query must not be empty")
        self._on_stage("start", {"query": self.state.query})
        return self.state.query

    # -- stage 1 ---------------------------------------------------------------
    @listen(start_flow)
    def collect_urls(self, query: str) -> Dict[str, List[str]]:
        """Search the web with the discovery agent and return sanitised URL buckets."""
        buckets = URLBuckets()
        try:
            with _adapter(self.server_params, SEARCH_TOOL_NAME) as mcp_tools:
                spec = prompts.SEARCH_AGENT
                task_spec = prompts.search_task(query, cap=self.cap)
                agent = Agent(
                    role=spec.role,
                    goal=spec.goal,
                    backstory=spec.backstory,
                    tools=[mcp_tools[SEARCH_TOOL_NAME]],
                    llm=self.search_llm,
                    verbose=self.settings.verbose,
                )
                task = Task(
                    description=task_spec.description,
                    expected_output=task_spec.expected_output,
                    agent=agent,
                    output_pydantic=_models.URLBuckets,
                )
                output = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=self.settings.verbose).kickoff()
                buckets = URLBuckets.from_dict(_task_payload(output))
        except Exception as exc:  # noqa: BLE001 - keep the flow alive, report the failure
            log.exception("collect_urls failed")
            self.state.errors.append(f"discover: {type(exc).__name__}: {exc}")
        # Same strict rules as the offline path: re-classify, de-duplicate, cap.
        buckets = sanitize_buckets(buckets, cap=self.cap)
        self.state.buckets = buckets.to_dict()
        self._on_stage("discover", {"buckets": self.state.buckets})
        return self.state.buckets

    # -- stage 2 ---------------------------------------------------------------
    def _run_specialist(self, platform: str, urls: List[str]) -> List[SpecialistOutput]:
        """One specialist crew per platform; one task per URL for typed outputs."""
        tool_name = PLATFORM_TOOL_NAMES[platform]
        spec = prompts.specialist_agent(platform)
        with _adapter(self.server_params, tool_name) as mcp_tools:
            agent = Agent(
                role=spec.role,
                goal=spec.goal,
                backstory=spec.backstory,
                tools=[mcp_tools[tool_name]],
                llm=self.specialist_llm,
                verbose=self.settings.verbose,
            )
            tasks = []
            for url in urls:
                task_spec = prompts.specialist_task(platform, url, self.state.query)
                tasks.append(
                    Task(
                        description=task_spec.description,
                        expected_output=task_spec.expected_output,
                        agent=agent,
                        output_pydantic=_models.SpecialistOutput,
                    )
                )
            output = Crew(agents=[agent], tasks=tasks, process=Process.sequential, verbose=self.settings.verbose).kickoff()
        results: List[SpecialistOutput] = []
        task_outputs = list(getattr(output, "tasks_output", None) or [output])
        for url, task_output in zip(urls, task_outputs):
            payload = _task_payload(task_output)
            payload.setdefault("platform", platform)
            payload.setdefault("url", url)
            if not payload.get("summary"):
                payload["summary"] = str(getattr(task_output, "raw", "")).strip()
            finding = SpecialistOutput.from_dict(payload)
            finding.platform = platform
            finding.url = finding.url or url
            results.append(finding)
        return results

    @listen(collect_urls)
    def dispatch_to_specialists(self, buckets_dict: Dict[str, List[str]]) -> List[Dict[str, Any]]:
        """Fan out to one specialist per non-empty bucket with per-platform failure isolation."""
        buckets = URLBuckets.from_dict(buckets_dict)
        findings: List[SpecialistOutput] = []
        for platform, urls in buckets.non_empty():
            try:
                findings.extend(self._run_specialist(platform, urls))
            except Exception as exc:  # noqa: BLE001
                log.exception("%s specialist failed", platform)
                self.state.errors.append(f"research/{platform}: {type(exc).__name__}: {exc}")
                for url in urls:
                    findings.append(
                        SpecialistOutput(
                            platform=platform,
                            url=url,
                            summary=f"Retrieval failed: {exc}",
                            metadata={"error": str(exc), "error_type": type(exc).__name__, "title": url},
                        )
                    )
        self.state.findings = [f.to_dict() for f in findings]
        self._on_stage("research", {"findings": self.state.findings})
        return self.state.findings

    # -- stage 3 ---------------------------------------------------------------
    @listen(dispatch_to_specialists)
    def synthesize_response(self, findings_dicts: List[Dict[str, Any]]) -> str:
        """Write the final report with the response agent; fall back to the deterministic builder."""
        findings = [SpecialistOutput.from_dict(f) for f in findings_dicts]
        buckets = URLBuckets.from_dict(self.state.buckets)
        markdown = ""
        try:
            spec = prompts.SYNTHESIS_AGENT
            task_spec = prompts.synthesis_task(self.state.query, findings)
            agent = Agent(role=spec.role, goal=spec.goal, backstory=spec.backstory, llm=self.response_llm, verbose=self.settings.verbose)
            task = Task(description=task_spec.description, expected_output=task_spec.expected_output, agent=agent, markdown=True)
            output = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=self.settings.verbose).kickoff()
            markdown = str(getattr(output, "raw", output)).strip()
        except Exception as exc:  # noqa: BLE001
            log.exception("synthesize_response failed")
            self.state.errors.append(f"synthesize: {type(exc).__name__}: {exc}")
        if not markdown:
            markdown = synthesize(self.state.query, buckets, findings, mode="crewai")
        self.state.final_response = markdown
        self._on_stage("synthesize", {"markdown": markdown})
        return markdown


def run_flow(
    query: str,
    settings: Optional[Settings] = None,
    cap: int = DEFAULT_CAP,
    on_stage: Optional[StageCallback] = None,
) -> ResearchReport:
    """Kick off :class:`DeepResearchFlow` synchronously and package the result."""
    flow = DeepResearchFlow(settings=settings, cap=cap, on_stage=on_stage)
    result = flow.kickoff(inputs={"query": query})
    state = flow.state
    markdown = str(result or state.final_response or "")
    buckets = URLBuckets.from_dict(state.buckets)
    findings = [SpecialistOutput.from_dict(f) for f in state.findings]
    return ResearchReport(
        query=query,
        buckets=buckets,
        findings=findings,
        markdown=markdown,
        mode="crewai",
        notes=list(state.errors),
        stats={
            "backend": "brightdata-mcp",
            "urls": buckets.total(),
            "per_platform": buckets.counts(),
            "findings": len(findings),
            "failed": sum(1 for f in findings if not f.ok),
            "models": flow.settings.models,
            "platforms": [p for p in PLATFORMS if buckets.get(p)],
        },
    )


async def run_flow_async(query: str, settings: Optional[Settings] = None, cap: int = DEFAULT_CAP) -> ResearchReport:
    """Async variant for callers that already run an event loop."""
    flow = DeepResearchFlow(settings=settings, cap=cap)
    result = await flow.kickoff_async(inputs={"query": query})
    state = flow.state
    return ResearchReport(
        query=query,
        buckets=URLBuckets.from_dict(state.buckets),
        findings=[SpecialistOutput.from_dict(f) for f in state.findings],
        markdown=str(result or state.final_response or ""),
        mode="crewai",
        notes=list(state.errors),
    )
