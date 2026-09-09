# What we learned running multi-agent LLM systems in production

*Example Engineering · 12 May 2026 · 7 min read*

Twelve months ago we replaced a single monolithic prompt with a multi-agent system for our research assistant. This post is the honest account: what the agents do, what broke, what it costs and how we evaluate it.

## The shape of the system

The pipeline has three stages. A discovery agent searches the web and returns URLs grouped by platform. Platform specialist agents fetch each URL with a platform-specific tool and return a typed summary object. A synthesis agent turns the specialist outputs into a markdown report with an executive summary, detailed findings, key insights and a list of sources.

Every hand-off between agents is a typed object validated against a schema. That single decision removed most of the debugging pain we had with free-text hand-offs, because a failure now points at a field instead of a paragraph.

## What broke

- **Tool timeouts.** Web scraping is slow and occasionally hangs. Roughly 4 percent of runs hit a timeout before we added per-tool deadlines and a single retry.
- **Runaway loops.** One agent kept calling a search tool because its stop condition depended on a field the tool never returned. Every agent now has a hard cap of 25 tool calls per run.
- **Silent truncation.** Long pages were cut off by the tool and the synthesis agent filled the gaps with plausible-sounding text. We now record the truncation flag in the metadata and the writer is told about it.
- **Hallucinated citations.** Before we added a reviewer step, about one in twelve reports contained a link that did not exist in the research context.

## What it costs

A median run makes 14 tool calls and consumes about 38k tokens. Moving the synthesis step to a local model cut our per-run cost by roughly 30 percent with no measurable quality drop on the evaluation set, and caching search results for an hour cut it by another fifth.

## How we evaluate

We keep 120 evaluation tasks with recorded tool responses, so an evaluation run needs no network and finishes in minutes. The metrics are task success, tool-call precision, hallucinated citations and cost per solved task. A deployment is blocked when task success falls by more than two points.

## Advice

Start with one agent and good tools. Add agents only when a task has clearly separable roles, keep each tool narrow, validate every hand-off against a schema, and cap everything: URLs per platform, tool calls per agent, tokens per run. Most of our reliability came from caps and schemas, not from better prompts.
