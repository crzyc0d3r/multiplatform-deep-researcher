"""Offline test-suite: classification rules, summariser, fixtures, full pipeline, CLI."""
from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deep_researcher import (
    PLATFORMS,
    MockWebTools,
    ResearchReport,
    SpecialistOutput,
    URLBuckets,
    bucket_urls,
    canonical_url,
    platform_for,
    run_deep_research,
    run_pipeline,
    sanitize_buckets,
)
from deep_researcher import agents, cli, config, report, summarize, tools
from deep_researcher.classify import dedupe_key, explain_drops
from deep_researcher.pipeline import discover, research, research_one, synthesize
from deep_researcher.schemas import FetchedContent, SearchHit

ROOT = Path(__file__).resolve().parent.parent
QUERY = "how do teams run multi-agent AI workflows in production"


# --------------------------------------------------------------------------- #
# classification
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.instagram.com/p/AbC123/", "instagram"),
        ("https://instagram.com/reel/XyZ/", "instagram"),
        ("https://www.linkedin.com/posts/someone_activity-1", "linkedin"),
        ("https://www.linkedin.com/pulse/some-article", "linkedin"),
        ("https://www.youtube.com/watch?v=abc", "youtube"),
        ("https://m.youtube.com/watch?v=abc", "youtube"),
        ("https://youtu.be/abc", "youtube"),
        ("https://x.com/user/status/1", "x"),
        ("https://twitter.com/user/status/1", "x"),
        ("https://mobile.twitter.com/user/status/1", "x"),
        ("https://example.com/blog/post", "web"),
        ("example.com/blog/post", "web"),
        ("https://sub.example.org/2026/05/article.html", "web"),
    ],
)
def test_platform_for_domain_rules(url, expected):
    assert platform_for(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/",  # landing page
        "https://example.com",  # landing page without slash
        "https://www.instagram.com/",  # social landing page
        "https://www.youtube.com",  # social landing page
        "mailto:someone@example.com",
        "ftp://example.com/file",
        "not a url",
        "",
    ],
)
def test_platform_for_drops_invalid_and_landing_pages(url):
    assert platform_for(url) is None


def test_lookalike_domains_are_not_social_platforms():
    assert platform_for("https://notyoutube.com/watch?v=1") == "web"
    assert platform_for("https://x.company.example/post/1") == "web"
    assert platform_for("https://linkedin.com.evil.example/posts/1") == "web"


def test_canonical_url_strips_noise():
    url = "HTTPS://WWW.Example.com/Blog/Post/?utm_source=x&utm_medium=social&id=7#section"
    assert canonical_url(url) == "https://www.example.com/Blog/Post?id=7"
    assert canonical_url("https://www.youtube.com/watch?v=abc&feature=share") == "https://www.youtube.com/watch?v=abc"
    assert canonical_url("https://example.com/") == "https://example.com/"


def test_dedupe_key_merges_www_scheme_and_twitter_alias():
    assert dedupe_key("http://www.example.com/a/") == dedupe_key("https://example.com/a")
    assert dedupe_key("https://twitter.com/u/status/1") == dedupe_key("https://x.com/u/status/1")
    assert dedupe_key("https://m.youtube.com/watch?v=1") == dedupe_key("https://www.youtube.com/watch?v=1")


def test_bucket_urls_dedupes_caps_and_keeps_order():
    urls = [
        "https://x.com/a/status/1",
        "https://twitter.com/a/status/1",  # duplicate via alias
        "https://x.com/a/status/2",
        "https://x.com/a/status/3",
        "https://x.com/a/status/4",  # over the cap
        "https://example.com/post-1",
        "https://example.com/post-1?utm_campaign=z",  # duplicate via tracking params
        "https://example.com/",  # landing page
        "https://www.instagram.com/p/1/",
        "https://youtu.be/v1",
    ]
    buckets = bucket_urls(urls, cap=3)
    assert buckets.x == ["https://x.com/a/status/1", "https://x.com/a/status/2", "https://x.com/a/status/3"]
    assert buckets.web == ["https://example.com/post-1"]
    assert buckets.instagram == ["https://www.instagram.com/p/1"]
    assert buckets.youtube == ["https://youtu.be/v1"]
    assert buckets.linkedin == []
    assert buckets.total() == 6
    assert all(len(urls) <= 3 for _, urls in buckets.items())


def test_bucket_urls_accepts_search_hits_and_cap_zero():
    hits = [SearchHit(url="https://example.com/a", title="A"), SearchHit(url="https://x.com/u/status/9")]
    assert bucket_urls(hits).web == ["https://example.com/a"]
    assert bucket_urls(hits, cap=0).total() == 0
    with pytest.raises(ValueError):
        bucket_urls(hits, cap=-1)


def test_sanitize_buckets_moves_misfiled_urls():
    messy = URLBuckets(web=["https://www.youtube.com/watch?v=1", "https://example.com/a"], x=["https://example.com/a"])
    clean = sanitize_buckets(messy)
    assert clean.youtube == ["https://www.youtube.com/watch?v=1"]
    assert clean.web == ["https://example.com/a"]
    assert clean.x == []


def test_explain_drops_gives_reasons():
    reasons = dict(explain_drops(["https://example.com/", "https://x.com/u/status/1", "https://x.com/u/status/1/"]))
    assert "landing page" in reasons["https://example.com/"]
    assert reasons["https://x.com/u/status/1/"] == "duplicate"


# --------------------------------------------------------------------------- #
# summariser
# --------------------------------------------------------------------------- #
LONG_TEXT = """
# A heading that should not be a sentence

*Byline · 1 January 2026*

Solid-state batteries replace the liquid electrolyte with a solid one. The weather was mild
and the office plants were watered on Tuesday. Prototype solid-state cells reach 400 watt-hours
per kilogram in the lab. Nobody remembers who ordered the second coffee machine. Cold weather
slows the solid electrolyte, so packs need heating before a fast charge.

- 1/ Thread markers like this one are removed from bullet text.
"""


def test_summarizer_prefers_query_relevant_sentences_and_keeps_order():
    picked = summarize.select_sentences(LONG_TEXT, "solid-state battery cold weather charging", max_sentences=2)
    assert len(picked) == 2
    assert "liquid electrolyte" in picked[0]
    assert "Cold weather" in picked[1]
    assert not any("coffee" in s for s in picked)
    assert not any("heading" in s.lower() for s in picked)


def test_summarizer_respects_budget_and_handles_empty_input():
    assert summarize.summarize("", "anything") == ""
    assert summarize.summarize("Too short.", "x") == ""
    short = summarize.summarize(LONG_TEXT, "batteries", max_sentences=5, max_chars=120)
    assert 0 < len(short) <= 130
    everything = summarize.select_sentences(LONG_TEXT, "batteries", max_sentences=50, max_chars=10_000)
    assert all(s[-1] in ".!?\"')" for s in everything)


def test_clean_markdown_and_thread_markers():
    cleaned = summarize.clean_markdown("## Title\n\n- **bold** item with [a link](https://e.com/x)\n1/ first 2/ second")
    assert "**" not in cleaned and "https://" not in cleaned and "##" not in cleaned
    assert "1/" not in cleaned and "2/" not in cleaned
    assert "a link" in cleaned


def test_tokenize_and_keywords():
    assert summarize.tokenize("The Agents' workflows are running!") == ["agent", "workflow", "running"]
    texts = ["agents use tools", "tools help agents", "percent of agents"]
    keywords = summarize.extract_keywords(texts, top_n=3, exclude=["tools"])
    assert keywords[0] == "agent"
    assert "tool" not in keywords  # excluded via the query terms
    assert "percent" not in keywords  # generic term


# --------------------------------------------------------------------------- #
# mock tools / fixtures
# --------------------------------------------------------------------------- #
def test_mock_search_matches_topics_and_falls_back():
    mock = MockWebTools()
    assert set(mock.topics) == {"agentic-ai", "solid-state-batteries", "four-day-week"}
    hits = mock.search_engine("solid-state batteries for EVs")
    assert mock.last_topic == "solid-state-batteries"
    assert len(hits) > 10 and all(isinstance(h, SearchHit) and h.url.startswith("http") for h in hits)
    assert mock.search_engine("best hiking boots for wet climates") and mock.last_topic == "fallback"
    assert mock.calls[0] == ("search_engine", "solid-state batteries for EVs")


def test_mock_fetch_covers_every_platform_tool_and_unknown_urls():
    mock = MockWebTools()
    buckets = discover(QUERY, mock)
    for platform, urls in buckets.non_empty():
        content = tools.fetch_for_platform(mock, platform, urls[0])
        assert isinstance(content, FetchedContent)
        assert content.platform == platform
        assert content.text and content.metadata.get("fixture") is True
        assert content.metadata["tool"] == tools.PLATFORM_TOOL_NAMES[platform]
    unknown = mock.scrape_as_markdown("https://example.com/not-in-fixtures")
    assert unknown.metadata["fixture"] is False and "No fixture content" in unknown.text


def test_every_kept_fixture_url_has_content():
    mock = MockWebTools()
    for query in ("multi-agent agentic workflows", "solid-state batteries", "four-day week trials", "unrelated query"):
        buckets = discover(query, mock)
        for platform, urls in buckets.non_empty():
            for url in urls:
                assert tools.fetch_for_platform(mock, platform, url).metadata.get("fixture") is True, url


def test_fixture_urls_are_fictional_domains():
    data = json.loads((ROOT / "fixtures" / "contents.json").read_text(encoding="utf-8"))
    social = [u for u in data if platform_for(u) != "web"]
    assert social, "fixtures should contain social URLs"
    web = [u for u in data if platform_for(u) == "web"]
    assert all(".example" in u or "example-" in u or any(s in u for s in ("gridwatch", "voltfield", "buildersguild", "quietsignal", "worklab", "researchcraft")) for u in web)


# --------------------------------------------------------------------------- #
# stages and full pipeline
# --------------------------------------------------------------------------- #
def test_discover_applies_cap_and_dedupe_on_fixture_search():
    mock = MockWebTools()
    buckets = discover(QUERY, mock, cap=3)
    assert buckets.counts() == {"instagram": 3, "linkedin": 3, "youtube": 3, "x": 3, "web": 3}
    assert len(set(dedupe_key(u) for u in buckets.all_urls())) == 15
    assert discover(QUERY, mock, cap=1).total() == 5
    with pytest.raises(ValueError):
        discover("   ", mock)


def test_research_produces_one_output_per_url_with_metadata():
    mock = MockWebTools()
    buckets = discover(QUERY, mock)
    findings = research(QUERY, buckets, mock)
    assert len(findings) == buckets.total()
    assert [f.url for f in findings] == buckets.all_urls()
    for finding in findings:
        assert finding.ok and finding.summary.startswith("- ")
        assert finding.platform in PLATFORMS
        assert finding.metadata["title"] and finding.metadata["keywords"]
        assert finding.metadata["word_count"] > 0
    assert any("engagement" in f.metadata for f in findings)


def test_research_one_isolates_tool_failures():
    class BrokenTools(MockWebTools):
        def web_data_x_posts(self, url):
            raise RuntimeError("boom")

    finding = research_one(QUERY, "x", "https://x.com/u/status/1", BrokenTools())
    assert not finding.ok
    assert finding.metadata["error"] == "boom" and finding.metadata["error_type"] == "RuntimeError"


def test_full_offline_run_produces_complete_report():
    stages_seen = []
    result = run_deep_research(QUERY, offline=True, on_stage=lambda name, payload: stages_seen.append(name))
    assert stages_seen == ["discover", "research", "synthesize"]
    assert result.mode == "offline" and result.stats["backend"] == "mock-fixtures"
    assert result.buckets.total() == 15 and len(result.findings) == 15
    md = result.markdown
    assert report.report_has_all_sections(md)
    for section in agents.REPORT_SECTIONS:
        assert f"## {section}" in md
    # numbered citations resolve to numbered links in the sources section
    citations = {int(n) for n in re.findall(r"\[(\d+)\]", md)}
    sources = md.split("## Sources & References")[1]
    numbered_links = re.findall(r"^(\d+)\. \[[^\]]+\]\((https?://[^)]+)\)", sources, flags=re.M)
    assert len(numbered_links) == 15
    assert citations == {int(n) for n, _ in numbered_links}
    for url in result.buckets.all_urls():
        assert f"]({url})" in sources
    assert "fixture topic: agentic-ai" in result.notes
    assert result.stats["dropped"] and any(d["reason"] == "duplicate" for d in result.stats["dropped"])


def test_report_is_deterministic_and_handles_empty_and_failed_findings():
    first = run_pipeline(QUERY, MockWebTools()).markdown
    second = run_pipeline(QUERY, MockWebTools()).markdown
    assert first == second

    empty = synthesize("nothing", URLBuckets(), [])
    assert report.report_has_all_sections(empty)
    assert "No usable sources" in empty

    failed = SpecialistOutput(platform="web", url="https://example.com/a", summary="Retrieval failed", metadata={"error": "timeout"})
    good = SpecialistOutput(platform="x", url="https://x.com/u/status/1", summary="- Agents need caps.\n- Tools need schemas.", metadata={"title": "Post", "likes": 5})
    md = synthesize("agents", URLBuckets(x=[good.url], web=[failed.url]), [good, failed])
    assert report.report_has_all_sections(md)
    assert "Retrieval issues" in md and "timeout" in md
    assert "[Post](https://x.com/u/status/1)" in md
    assert "(not retrieved)" in md


def test_empty_bucket_topic_reports_coverage_gap():
    result = run_deep_research("do four-day work week trials improve productivity?", offline=True)
    assert result.buckets.instagram == []
    assert "Nothing usable was found on Instagram" in result.markdown
    assert "Coverage gap" in result.markdown


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #
def test_schema_round_trips():
    buckets = URLBuckets.from_dict({"x": ["https://x.com/u/status/1"], "bogus": ["ignored"], "web": None})
    assert buckets.to_dict() == {"instagram": [], "linkedin": [], "youtube": [], "x": ["https://x.com/u/status/1"], "web": []}
    assert URLBuckets.from_dict(buckets.to_dict()) == buckets
    with pytest.raises(KeyError):
        buckets.get("tiktok")

    finding = SpecialistOutput.from_dict({"platform": "YouTube", "url": "https://youtu.be/1", "summary": "s", "metadata": "oops"})
    assert finding.platform == "youtube" and finding.metadata == {"raw_metadata": "oops"}
    assert SpecialistOutput.from_dict(finding.to_dict()) == finding
    assert SpecialistOutput.from_dict({"platform": "tiktok", "url": "u", "summary": "s"}).platform == "web"

    result = run_pipeline(QUERY, MockWebTools())
    restored = ResearchReport.from_json(result.to_json())
    assert restored.query == result.query and restored.mode == result.mode
    assert restored.buckets == result.buckets and restored.findings == result.findings
    assert restored.markdown == result.markdown and restored.stats == result.stats


def test_pydantic_models_are_optional():
    pytest.importorskip("pydantic")
    from deep_researcher.schemas import pydantic_models

    models = pydantic_models()
    assert models.URLBuckets(x=["https://x.com/u/status/1"]).model_dump()["x"] == ["https://x.com/u/status/1"]


# --------------------------------------------------------------------------- #
# agent prompts (shared with the CrewAI path)
# --------------------------------------------------------------------------- #
def test_prompts_contain_schema_keys_urls_and_sections():
    search = agents.search_task(QUERY, cap=3)
    for key in PLATFORMS:
        assert key in search.description
    assert QUERY in search.description and "At most 3 URLs" in search.description
    assert "twitter.com" in search.description and "youtu.be" in search.description

    spec = agents.specialist_task("x", "https://x.com/u/status/1", QUERY)
    assert "https://x.com/u/status/1" in spec.description and '"platform": "x"' in spec.description
    assert agents.specialist_agent("linkedin").role.startswith("LinkedIn")

    synth = agents.synthesis_task(QUERY, [SpecialistOutput(platform="web", url="https://e.com/a", summary="s")])
    for section in agents.REPORT_SECTIONS:
        assert section in synth.description
    assert "https://e.com/a" in synth.description


# --------------------------------------------------------------------------- #
# configuration and mode resolution
# --------------------------------------------------------------------------- #
def test_settings_defaults_and_mode_resolution(monkeypatch):
    settings = config.Settings.from_env({})
    assert settings.models == {"search": "openai/gpt-4o", "specialist": "openai/o3-mini", "response": "ollama/gpt-oss"}
    assert settings.missing_for_crewai() == ["BRIGHT_DATA_API_TOKEN", "OPENAI_API_KEY"]

    custom = config.Settings.from_env({"SEARCH_MODEL": "ollama/llama3", "SPECIALIST_MODEL": "ollama/llama3", "RESPONSE_MODEL": "ollama/gpt-oss", "BRIGHT_DATA_API_TOKEN": "t", "MAX_URLS_PER_PLATFORM": "2"})
    assert custom.missing_for_crewai() == [] and custom.max_per_bucket == 2

    assert config.resolve_mode(settings, "offline").mode == "offline"
    auto = config.resolve_mode(settings, "auto")
    assert auto.mode == "offline" and any("missing environment variables" in r for r in auto.reasons)
    with pytest.raises(RuntimeError):
        config.resolve_mode(settings, "crewai")
    with pytest.raises(RuntimeError):
        config.resolve_mode(settings, "mcp")
    with pytest.raises(ValueError):
        config.resolve_mode(settings, "banana")
    if not config.crewai_available():
        monkeypatch.setattr(config, "crewai_available", lambda: False)
        assert config.resolve_mode(custom, "auto").mode == "offline"


def test_dotenv_parser(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nexport A=1\nB="two words"\nC=three # trailing\nBAD LINE\n', encoding="utf-8")
    assert config.read_dotenv(env_file) == {"A": "1", "B": "two words", "C": "three"}
    assert config.read_dotenv(tmp_path / "missing") == {}


def test_auto_mode_falls_back_to_offline_without_keys():
    result = run_deep_research(QUERY)  # mode="auto"
    assert result.mode == "offline"
    assert any("falling back to the offline" in note for note in result.notes)


# --------------------------------------------------------------------------- #
# Bright Data helpers (no network)
# --------------------------------------------------------------------------- #
def test_bright_data_server_config_and_parsers(monkeypatch):
    with pytest.raises(tools.MissingCredentialsError):
        tools.bright_data_server_config()
    cfg = tools.bright_data_server_config("secret-token")
    assert cfg["command"] == "npx" and "@brightdata/mcp" in cfg["args"]
    assert cfg["env"] == {"API_TOKEN": "secret-token", "PRO_MODE": "true"}
    monkeypatch.setenv("BRIGHT_DATA_API_TOKEN", "from-env")
    assert tools.bright_data_server_config()["env"]["API_TOKEN"] == "from-env"

    serp = "1. [Result A](https://example.com/a)\n2. [Google](https://www.google.com/search?q=x)\n3. [B](https://x.com/u/status/1)"
    hits = tools.parse_search_results(serp)
    assert [h.url for h in hits] == ["https://example.com/a", "https://x.com/u/status/1"]
    assert hits[0].title == "Result A"
    hits_json = tools.parse_search_results(json.dumps({"organic": [{"link": "https://example.com/j", "title": "J", "description": "d"}]}))
    assert hits_json[0].url == "https://example.com/j" and hits_json[0].snippet == "d"

    content = tools.content_from_payload("x", "https://x.com/u/status/1", json.dumps([{"description": "post text", "likes": 3, "user_posted": "@u"}]))
    assert content.text == "post text" and content.metadata["likes"] == 3 and content.platform == "x"
    md = tools.content_from_payload("web", "https://e.com/a", "# Title\n\nBody text here.")
    assert md.title == "Title" and md.metadata["format"] == "markdown"


def test_live_backend_requires_mcp_or_explains():
    backend = tools.BrightDataWebTools(token="t")
    if config.mcp_available():
        pytest.skip("mcp installed; the live backend would try to start npx")
    with pytest.raises(ImportError, match="requirements-real.txt"):
        backend.open()


def test_flow_import_is_guarded():
    if config.crewai_available():
        pytest.skip("crewai installed; the guard does not trigger")
    with pytest.raises(ImportError, match="requirements-real.txt"):
        import deep_researcher.flow  # noqa: F401


# --------------------------------------------------------------------------- #
# CLI and app
# --------------------------------------------------------------------------- #
def test_cli_writes_report_and_json(tmp_path, capsys):
    out = tmp_path / "report.md"
    dump = tmp_path / "result.json"
    code = cli.main([QUERY, "--offline", "--out", str(out), "--json", str(dump), "--quiet"])
    assert code == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[discover] 15 URLs kept" in captured.err and "[mode] offline" in captured.err
    text = out.read_text(encoding="utf-8")
    assert report.report_has_all_sections(text)
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["buckets"]["web"] and data["findings"][0]["summary"]


def test_cli_prints_report_and_rejects_impossible_modes(capsys):
    assert cli.main(["four-day", "week", "trials", "--offline"]) == 0
    assert "## Executive Summary" in capsys.readouterr().out
    if not config.crewai_available():
        assert cli.main([QUERY, "--mode", "crewai"]) == 2
        assert "error:" in capsys.readouterr().err


def test_module_entry_point_runs_offline(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.run(
        [sys.executable, "-m", "deep_researcher", "solid-state batteries", "--offline", "--out", str(tmp_path / "r.md"), "--quiet"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[synthesize] report ready" in proc.stderr
    assert (tmp_path / "r.md").read_text(encoding="utf-8").startswith("# Research Report: solid-state batteries")


def test_streamlit_app_compiles():
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
