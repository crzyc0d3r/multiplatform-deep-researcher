"""Settings (env vars / ``.env``) and the offline-vs-live mode decision.

Nothing here imports a heavy dependency.  ``.env`` files are parsed with a tiny
built-in reader so ``python-dotenv`` stays optional.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional

DEFAULT_SEARCH_MODEL = "openai/gpt-4o"
DEFAULT_SPECIALIST_MODEL = "openai/o3-mini"
DEFAULT_RESPONSE_MODEL = "ollama/gpt-oss"
DEFAULT_CAP = 3

MODE_OFFLINE = "offline"
MODE_MCP = "mcp"
MODE_CREWAI = "crewai"
MODE_AUTO = "auto"
MODES = (MODE_AUTO, MODE_OFFLINE, MODE_MCP, MODE_CREWAI)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_dotenv(path: Path) -> Dict[str, str]:
    """Parse ``KEY=VALUE`` lines (comments, blank lines and ``export`` prefixes allowed)."""
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            values[key] = value
    return values


def load_dotenv(path: Optional[os.PathLike] = None, override: bool = False) -> Dict[str, str]:
    """Load ``.env`` (cwd first, then the project root) into ``os.environ``.

    Set ``DEEP_RESEARCHER_NO_DOTENV=1`` to disable (the test-suite does this).
    """
    loaded: Dict[str, str] = {}
    if os.environ.get("DEEP_RESEARCHER_NO_DOTENV"):
        return loaded
    candidates = [Path(path)] if path else [Path.cwd() / ".env", PROJECT_ROOT / ".env"]
    for candidate in candidates:
        for key, value in read_dotenv(candidate).items():
            if override or key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
        if loaded:
            break
    return loaded


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def crewai_available() -> bool:
    """True when the CrewAI path can be imported (crewai, crewai_tools, mcp, pydantic)."""
    return all(_has_module(name) for name in ("crewai", "crewai_tools", "mcp", "pydantic"))


def mcp_available() -> bool:
    return _has_module("mcp")


@dataclass
class Settings:
    """Runtime configuration, normally built from the environment."""

    search_model: str = DEFAULT_SEARCH_MODEL
    specialist_model: str = DEFAULT_SPECIALIST_MODEL
    response_model: str = DEFAULT_RESPONSE_MODEL
    ollama_base_url: Optional[str] = None
    bright_data_api_token: Optional[str] = None
    openai_api_key: Optional[str] = None
    max_per_bucket: int = DEFAULT_CAP
    verbose: bool = False
    extra: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, dotenv: bool = True) -> "Settings":
        if env is None:
            if dotenv:
                load_dotenv()
            env = os.environ
        cap_text = env.get("MAX_URLS_PER_PLATFORM", str(DEFAULT_CAP))
        try:
            cap = max(0, int(cap_text))
        except ValueError:
            cap = DEFAULT_CAP
        return cls(
            search_model=env.get("SEARCH_MODEL") or DEFAULT_SEARCH_MODEL,
            specialist_model=env.get("SPECIALIST_MODEL") or DEFAULT_SPECIALIST_MODEL,
            response_model=env.get("RESPONSE_MODEL") or DEFAULT_RESPONSE_MODEL,
            ollama_base_url=env.get("OLLAMA_BASE_URL") or None,
            bright_data_api_token=env.get("BRIGHT_DATA_API_TOKEN") or None,
            openai_api_key=env.get("OPENAI_API_KEY") or None,
            max_per_bucket=cap,
            verbose=str(env.get("DEEP_RESEARCHER_VERBOSE", "")).lower() in ("1", "true", "yes"),
        )

    @property
    def models(self) -> Dict[str, str]:
        return {
            "search": self.search_model,
            "specialist": self.specialist_model,
            "response": self.response_model,
        }

    def missing_for_live_tools(self) -> List[str]:
        """Environment variables the Bright Data MCP backend still needs."""
        return [] if self.bright_data_api_token else ["BRIGHT_DATA_API_TOKEN"]

    def missing_for_crewai(self) -> List[str]:
        """Environment variables the full CrewAI path still needs."""
        missing = self.missing_for_live_tools()
        needs_openai = any(model.startswith("openai/") for model in (self.search_model, self.specialist_model, self.response_model))
        if needs_openai and not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        return missing


@dataclass
class ModeDecision:
    """Which runner will execute the pipeline and why."""

    mode: str
    reasons: List[str] = field(default_factory=list)

    @property
    def offline(self) -> bool:
        return self.mode == MODE_OFFLINE


def resolve_mode(settings: Settings, requested: str = MODE_AUTO) -> ModeDecision:
    """Decide between ``offline``, ``mcp`` (live tools, no LLM) and ``crewai``.

    ``auto`` picks ``crewai`` when everything it needs is present and falls back to
    ``offline`` otherwise, explaining what was missing.  Explicit requests for a live
    mode fail loudly if requirements are missing.
    """
    if requested not in MODES:
        raise ValueError(f"unknown mode {requested!r}; expected one of {MODES}")
    if requested == MODE_OFFLINE:
        return ModeDecision(MODE_OFFLINE, ["offline mode requested"])

    reasons: List[str] = []
    crewai_missing = settings.missing_for_crewai()
    if not crewai_available():
        reasons.append("crewai / crewai_tools / mcp / pydantic are not installed (pip install -r requirements-real.txt)")
    if crewai_missing:
        reasons.append("missing environment variables: " + ", ".join(crewai_missing))

    if requested == MODE_CREWAI:
        if reasons:
            raise RuntimeError("cannot run the CrewAI path: " + "; ".join(reasons))
        return ModeDecision(MODE_CREWAI, ["crewai mode requested"])

    if requested == MODE_MCP:
        problems: List[str] = []
        if not mcp_available():
            problems.append("the `mcp` package is not installed (pip install -r requirements-real.txt)")
        if settings.missing_for_live_tools():
            problems.append("missing environment variables: " + ", ".join(settings.missing_for_live_tools()))
        if problems:
            raise RuntimeError("cannot run the Bright Data MCP backend: " + "; ".join(problems))
        return ModeDecision(MODE_MCP, ["mcp mode requested"])

    # auto
    if not reasons:
        return ModeDecision(MODE_CREWAI, ["all CrewAI requirements detected"])
    reasons.append("falling back to the offline fixtures pipeline")
    return ModeDecision(MODE_OFFLINE, reasons)
