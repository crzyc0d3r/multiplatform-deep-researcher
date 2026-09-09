"""Streamlit chat UI for the multi-platform deep researcher.

Run with ``streamlit run app.py``.  The sidebar toggles between the offline
fixtures pipeline and the live CrewAI + Bright Data MCP + Ollama path; every answer
shows the markdown report plus the URL buckets and per-platform findings behind it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Streamlit is not installed. Run `pip install streamlit` (or `pip install -r requirements-real.txt`).") from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep_researcher import __version__  # noqa: E402
from deep_researcher.config import MODE_AUTO, MODE_MCP, MODE_OFFLINE, Settings, crewai_available, mcp_available, resolve_mode  # noqa: E402
from deep_researcher.research import run_deep_research  # noqa: E402
from deep_researcher.schemas import PLATFORM_LABELS, PLATFORMS, ResearchReport  # noqa: E402

st.set_page_config(page_title="Multi-platform Deep Researcher", page_icon=":mag:", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []


def reset_chat() -> None:
    st.session_state.messages = []


# --------------------------------------------------------------------------- #
# Sidebar: mode + credentials
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("Configuration")
    settings = Settings.from_env()
    auto_decision = resolve_mode(settings, MODE_AUTO)
    live_possible = auto_decision.mode != MODE_OFFLINE

    offline = st.toggle(
        "Offline demo (fixtures, no keys)",
        value=not live_possible,
        help="Runs the deterministic pipeline on bundled sample data. Turn off to use CrewAI agents with Bright Data MCP tools and Ollama.",
    )
    st.caption("Sample topics in offline mode: multi-agent AI workflows, solid-state batteries, four-day work week trials.")

    st.divider()
    st.subheader("Live mode")
    token = st.text_input("Bright Data API token", type="password", value="", help="Stored only in this process' environment. Get one at https://brightdata.com/ai/mcp-server")
    if token:
        os.environ["BRIGHT_DATA_API_TOKEN"] = token
        settings = Settings.from_env()
    st.text_input("Search model", value=settings.search_model, disabled=True)
    st.text_input("Specialist model", value=settings.specialist_model, disabled=True)
    st.text_input("Response model (Ollama)", value=settings.response_model, disabled=True)
    st.caption("Change models with SEARCH_MODEL / SPECIALIST_MODEL / RESPONSE_MODEL in .env")

    if not offline:
        decision = resolve_mode(settings, MODE_AUTO)
        if decision.mode == MODE_OFFLINE:
            st.warning("Live mode is not ready:\n\n- " + "\n- ".join(decision.reasons))
        else:
            st.success("CrewAI + Bright Data MCP + Ollama ready")
        st.caption(f"crewai installed: {crewai_available()} · mcp installed: {mcp_available()}")

    st.divider()
    st.button("Clear chat", on_click=reset_chat, use_container_width=True)
    st.caption(f"multiplatform-deep-researcher v{__version__}")


# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.title("Multi-platform Deep Researcher")
st.markdown(
    "Ask a research question. A discovery agent searches the web, one specialist per platform "
    "(Instagram, LinkedIn, YouTube, X, open web) reads the sources, and a synthesis agent writes a cited report."
)


def render_report(result: ResearchReport) -> None:
    """Report first, then the evidence behind it."""
    st.markdown(result.markdown)
    counts = result.buckets.counts()
    meta = f"mode: **{result.mode}** · backend: `{result.stats.get('backend', '?')}` · " + " · ".join(
        f"{PLATFORM_LABELS[p]}: {counts[p]}" for p in PLATFORMS
    )
    st.caption(meta)
    for note in result.notes:
        st.caption(f"note: {note}")

    with st.expander("URL buckets (stage 1: discovery)"):
        cols = st.columns(len(PLATFORMS))
        for col, platform in zip(cols, PLATFORMS):
            with col:
                st.markdown(f"**{PLATFORM_LABELS[platform]}** ({counts[platform]})")
                for url in result.buckets.get(platform):
                    st.markdown(f"- [{url}]({url})")
                if not result.buckets.get(platform):
                    st.caption("none")
        dropped = result.stats.get("dropped") or []
        if dropped:
            st.markdown("**Dropped by the classifier**")
            for item in dropped:
                st.markdown(f"- `{item['url']}` — {item['reason']}")

    with st.expander("Per-platform findings (stage 2: specialists)"):
        tabs = st.tabs([f"{PLATFORM_LABELS[p]} ({counts[p]})" for p in PLATFORMS])
        for tab, platform in zip(tabs, PLATFORMS):
            with tab:
                findings = result.findings_for(platform)
                if not findings:
                    st.caption("No sources on this platform.")
                for finding in findings:
                    st.markdown(f"**[{finding.title}]({finding.url})**" + ("" if finding.ok else " — retrieval failed"))
                    st.markdown(finding.summary)
                    st.json(finding.metadata, expanded=False)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "report" in message:
            render_report(ResearchReport.from_dict(message["report"]))
        else:
            st.markdown(message["content"])

if prompt := st.chat_input("What would you like to research?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    mode = MODE_OFFLINE if offline else MODE_AUTO
    with st.chat_message("assistant"):
        status = st.status("Researching...", expanded=True)

        def on_stage(name: str, payload: dict) -> None:
            if name == "discover":
                total = sum(len(v) for v in payload["buckets"].values())
                status.write(f"Stage 1 - discovery: {total} URLs bucketed by platform")
            elif name == "research":
                status.write(f"Stage 2 - specialists: {len(payload['findings'])} findings")
            elif name == "synthesize":
                status.write("Stage 3 - synthesis: report written")

        try:
            result = run_deep_research(prompt, mode=mode, on_stage=on_stage)
            status.update(label="Done", state="complete", expanded=False)
            render_report(result)
            st.session_state.messages.append({"role": "assistant", "content": result.markdown, "report": result.to_dict()})
        except Exception as exc:  # noqa: BLE001 - surface any failure in the UI
            status.update(label="Failed", state="error")
            message = f"The research run failed: {exc}"
            if mode != MODE_OFFLINE:
                message += "\n\nTip: switch on the offline demo toggle in the sidebar to try the pipeline without keys."
            st.error(message)
            st.session_state.messages.append({"role": "assistant", "content": message})
