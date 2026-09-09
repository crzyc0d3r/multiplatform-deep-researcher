# multiplatform-deep-researcher

A local, open-source "deep research" pipeline that searches **five platforms at once** —
Instagram, LinkedIn, YouTube, X and the open web — reads every source with a
platform-specific tool, and writes one cited markdown report.

It is built as a three-stage, multi-agent flow:

1. **Web discovery agent** — searches with the Bright Data Web MCP `search_engine` tool and
   returns URLs bucketed by platform (`instagram`, `linkedin`, `youtube`, `x`, `web`), strictly
   classified by domain, de-duplicated, at most three per bucket.
2. **Platform specialist agents** — one per non-empty bucket. Each fetches its URLs with the
   matching MCP tool (`web_data_instagram_posts`, `web_data_linkedin_posts`,
   `web_data_youtube_videos`, `web_data_x_posts`, `scrape_as_markdown`) and returns a typed
   `SpecialistOutput` (platform, url, summary, metadata) per URL.
3. **Response-synthesis agent** — merges all findings into a report with an *Executive
   Summary*, *Detailed Findings*, *Key Insights & Implications* and *Sources & References*.

Orchestration is a [CrewAI](https://github.com/crewAIInc/crewAI) `Flow` (`@start` / `@listen`)
running CrewAI agents with three LLMs — a search model, a specialist model and a response
model served locally by [Ollama](https://ollama.com) (`ollama/gpt-oss` by default) — plus a
[Streamlit](https://streamlit.io) chat UI.

**The whole pipeline also runs fully offline.** When API keys or the CrewAI stack are missing
(or when you pass `--offline`), the same three stages execute against bundled fixtures with
deterministic, standard-library-only logic: domain-rule classification, an extractive
summariser and a templated report builder. That makes the project runnable and testable on
any machine in about a second, and it gives the real path a reproducible fallback.

## Why

Hosted "deep research" features are convenient but opaque: you cannot see which sources were
considered, why a link was dropped, or how the report was assembled, and they rarely look at
social platforms at all. This project keeps every step inspectable — the URL buckets, the
per-source findings and the final report are all plain data — and lets you choose where the
work happens: cloud LLMs, a local Ollama model, or no model at all.

## Code map

| File | Responsibility |
| --- | --- |
| `deep_researcher/__init__.py` | Package entry: exports the public API; never imports CrewAI. |
| `deep_researcher/schemas.py` | Typed records shared by every stage: `SearchHit`, `URLBuckets`, `FetchedContent`, `SpecialistOutput`, `ResearchReport` (dataclasses with dict/JSON round-trips) and `pydantic_models()` for the CrewAI path. |
| `deep_researcher/classify.py` | Deterministic URL rules: `canonical_url`, `dedupe_key`, `platform_for` (domain -> platform), `bucket_urls` (dedupe + cap, order preserved), `sanitize_buckets` (re-validates LLM output), `explain_drops`. |
| `deep_researcher/summarize.py` | Stdlib extractive summariser: markdown cleaning, sentence splitting, query-overlap scoring, `select_sentences` / `summarize`, `extract_keywords` for themes. |
| `deep_researcher/report.py` | Deterministic markdown report builder with the four required sections, numbered `[n]` citations, themes shared across sources, engagement / recency / coverage-gap insights. |
| `deep_researcher/agents.py` | Framework-neutral agent personas (role / goal / backstory) and task prompts for the three stages, plus `REPORT_SECTIONS`. Reused by the CrewAI flow, unit-tested offline. |
| `deep_researcher/tools.py` | The `WebTools` protocol mirroring the MCP tool names; `MockWebTools` (fixtures); `BrightDataWebTools` (live `@brightdata/mcp` over stdio via the `mcp` SDK, lazy); `bright_data_server_config`; payload parsers. |
| `deep_researcher/pipeline.py` | Framework-free stages `discover` -> `research` -> `synthesize`, per-URL failure isolation, `run_pipeline` with progress callbacks and run statistics. |
| `deep_researcher/config.py` | `Settings` from env / `.env` (tiny built-in parser), model defaults, `resolve_mode` (auto / offline / mcp / crewai) with explanations. |
| `deep_researcher/research.py` | `run_deep_research()` — the single entry point that picks a runner (offline pipeline, live-tools pipeline or CrewAI flow). |
| `deep_researcher/flow.py` | The CrewAI `Flow`: `collect_urls`, `dispatch_to_specialists`, `synthesize_response`; agents get MCP tools through `MCPServerAdapter`; LLM output is re-validated with `classify`; deterministic report fallback. Imports are guarded with an install hint. |
| `deep_researcher/cli.py` | `python -m deep_researcher "query" [--offline] [--mode ...] [--out report.md] [--json result.json]`. |
| `deep_researcher/__main__.py` | Makes `python -m deep_researcher` work. |
| `app.py` | Streamlit chat UI: offline toggle, token field, progress status, report plus expanders for URL buckets and per-platform findings. |
| `fixtures/search_results.json` | Synthetic search results for three sample topics (multi-agent AI workflows, solid-state batteries, four-day work week) plus a generic fallback; includes duplicates, landing pages and over-cap hits on purpose. |
| `fixtures/contents.json` | Synthetic post / video / article contents keyed by URL, with platform-shaped metadata (likes, views, dates, handles). |
| `fixtures/pages/*.md` | The synthetic web articles referenced from `contents.json`. |
| `tests/test_pipeline.py` | Classification rules, dedupe / cap, summariser, mock tools, full offline run (four sections + citations), schema round-trips, prompts, config, Bright Data helpers, CLI smoke tests. |
| `tests/test_mcp_backend.py` | Runs `BrightDataWebTools` and the deterministic pipeline against a local fake MCP server over real stdio transport (skipped when `mcp` is not installed). |
| `tests/test_flow_crewai.py` | Builds the CrewAI flow with fake settings and checks its helpers; optional slow end-to-end fallback check with `DEEP_RESEARCHER_E2E=1` (skipped when CrewAI is not installed). |
| `tests/fake_mcp_server.py` | The fake MCP server: same six tool names as Bright Data, serving the fixtures. |
| `conftest.py` | Makes the package importable under pytest and strips live credentials so tests stay offline. |
| `requirements.txt` / `requirements-real.txt` | Core (nothing beyond the stdlib; pytest for tests) / optional real-mode stack. |
| `.env.example` | Placeholder environment variables for the real path. |
| `.gitignore` / `LICENSE` | Keeps `.env`, caches and generated reports out of git / MIT license. |

All fixture sites, handles, people, numbers and quotes are fictional.

## How the pieces fit together

```mermaid
flowchart LR
    Q(["query"]) --> D

    subgraph stages ["Three stages - shared logic"]
        D["1. discover<br/>search + bucket by platform<br/>classify.bucket_urls"] --> R["2. research<br/>one specialist per bucket<br/>SpecialistOutput per URL"]
        R --> S["3. synthesize<br/>markdown report<br/>4 sections + citations"]
    end

    subgraph runners ["Runners"]
        OFF["Offline runner<br/>pipeline.run_pipeline<br/>extractive summariser + report.build_report"]
        CREW["CrewAI runner<br/>flow.DeepResearchFlow<br/>Agents + Tasks, 3 LLMs"]
    end

    subgraph backends ["Tool backends - same tool names"]
        MOCK[("MockWebTools<br/>fixtures/")]
        BD[["BrightDataWebTools / MCPServerAdapter<br/>npx @brightdata/mcp<br/>search_engine, web_data_*, scrape_as_markdown"]]
    end

    OFF -. "runs" .-> stages
    CREW -. "runs" .-> stages
    OFF --> MOCK
    OFF -- "--mode mcp" --> BD
    CREW --> BD
    CREW --> LLM["search LLM · specialist LLM · response LLM via Ollama"]
    S --> REP(["ResearchReport<br/>buckets + findings + markdown"])
    REP --> CLI["python -m deep_researcher"]
    REP --> UI["streamlit run app.py"]
```

- The **stage contracts** (`URLBuckets` in, `SpecialistOutput` list out, markdown out) are
  identical for both runners, so the UI and CLI do not care which one produced the result.
- The CrewAI runner still calls the deterministic code: `classify.sanitize_buckets` re-applies
  the strict domain rules to whatever the discovery agent returned, and `report.build_report`
  is the fallback when the response model is unavailable.
- Both tool backends implement the same six method names as the MCP server, which is why the
  deterministic pipeline can run on live Bright Data data (`--mode mcp`) without any LLM.

## Run it

### Install

```bash
git clone <this repository>
cd multiplatform-deep-researcher
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # offline mode needs nothing beyond pytest
```

### Tests (offline, a few seconds)

```bash
python -m pytest -q
```

### Offline demo (no keys, no network)

```bash
python -m deep_researcher "how do teams run multi-agent AI workflows in production" --offline
python -m deep_researcher "solid-state batteries for electric vehicles" --offline --out report.md --json result.json
```

Progress goes to stderr, the report to stdout (or `--out`). The fixtures cover three topics —
multi-agent AI workflows, solid-state batteries and four-day work week trials — and fall
back to a small generic set for anything else. Try `--cap 1` to see the per-bucket cap at work.

### Real mode (CrewAI + Bright Data MCP + Ollama)

1. Install the extras and Node.js (the MCP server runs with `npx`):

   ```bash
   pip install -r requirements-real.txt
   node --version   # any current LTS
   ```

2. Install [Ollama](https://ollama.com) and pull the local response model:

   ```bash
   ollama pull gpt-oss
   ```

3. Create `.env` from the template and fill in your keys:

   ```bash
   cp .env.example .env
   # BRIGHT_DATA_API_TOKEN=your-bright-data-token   (https://brightdata.com/ai/mcp-server)
   # OPENAI_API_KEY=your-openai-key                 (for the openai/* search and specialist models)
   ```

   Models are configurable: `SEARCH_MODEL` (default `openai/gpt-4o`), `SPECIALIST_MODEL`
   (default `openai/o3-mini`), `RESPONSE_MODEL` (default `ollama/gpt-oss`). Any LiteLLM
   provider string CrewAI accepts works, e.g. `ollama/llama3.1` for a fully local run.

4. Run it:

   ```bash
   python -m deep_researcher "what is the latest on solid-state EV batteries?"   # auto: CrewAI when configured
   python -m deep_researcher "same query" --mode mcp                            # live tools, deterministic stages, no LLM
   streamlit run app.py                                                          # chat UI with an offline toggle
   ```

   `--mode auto` (the default) uses the CrewAI flow when `crewai`, `crewai-tools[mcp]`, `mcp`,
   `pydantic` and the required keys are present, and otherwise explains what is missing and
   falls back to the offline pipeline. `--mode crewai` fails loudly instead of falling back.

### Configuration reference

| Variable | Default | Used by |
| --- | --- | --- |
| `BRIGHT_DATA_API_TOKEN` | — | `mcp` and `crewai` modes (passed to `npx @brightdata/mcp` as `API_TOKEN`, with `PRO_MODE=true`) |
| `OPENAI_API_KEY` | — | any `openai/*` model |
| `SEARCH_MODEL` | `openai/gpt-4o` | discovery agent |
| `SPECIALIST_MODEL` | `openai/o3-mini` | platform specialists |
| `RESPONSE_MODEL` | `ollama/gpt-oss` | synthesis agent |
| `OLLAMA_BASE_URL` | Ollama default | only when Ollama is not on `localhost:11434` |
| `MAX_URLS_PER_PLATFORM` | `3` | per-bucket cap in every mode |
| `DEEP_RESEARCHER_VERBOSE` | `0` | CrewAI agent traces |

## Using it as a library

```python
from deep_researcher import run_deep_research

result = run_deep_research("four-day work week trials", offline=True)
print(result.buckets.counts())          # {'instagram': 0, 'linkedin': 3, 'youtube': 2, 'x': 2, 'web': 3}
print(result.findings[0].summary)       # bullet points for the first source
print(result.markdown)                  # the full report
```

Plug in your own tool backend by implementing the six `WebTools` methods and passing
`tools=` to `run_deep_research` or `run_pipeline`; the test-suite does exactly that.

## Design notes

- **Strict, testable classification.** The discovery prompt asks the LLM for domain-based
  buckets; `classify.py` implements the same rules in code, so the offline path uses them
  directly and the CrewAI path uses them to validate model output (moving misfiled URLs,
  dropping duplicates and landing pages, capping each bucket).
- **Failure isolation.** One bad URL or one failing platform never aborts a run: the specialist
  records the error in `metadata["error"]`, the report lists it under *Retrieval issues*, and
  the flow keeps going.
- **Honest offline summaries.** The offline specialists are extractive — every bullet is a
  sentence quoted from the source, chosen by query overlap — and the offline report says so in
  its footer. Insights are computed from source overlap and metadata, not generated.
- **Lazy heavy imports.** Importing `deep_researcher` never imports CrewAI, pydantic, mcp or
  Streamlit; `deep_researcher.flow` raises a clear `ImportError` telling you what to install.

## Upstream projects and references

- Reference implementation this project re-implements in a modular, testable form:
  <https://github.com/patchy631/ai-engineering-hub/tree/main/multiplatform_deep_researcher>
- Bright Data Web MCP server: <https://github.com/brightdata/brightdata-mcp>
- CrewAI: <https://github.com/crewAIInc/crewAI>
- Ollama: <https://ollama.com>
- Streamlit: <https://streamlit.io>

## License

MIT — see `LICENSE`.
