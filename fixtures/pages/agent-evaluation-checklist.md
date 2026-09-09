# An evaluation checklist for agentic pipelines

*Quiet Signal · 3 June 2026*

An agent pipeline that is not evaluated is a demo. This checklist is what we run before every deployment of our research agents, and it has caught a silent failure in almost every release.

## Metrics that matter

1. **Task success.** Did the pipeline produce an acceptable result for the task? Judged against a rubric, not against a golden answer, because research reports have many acceptable forms.
2. **Tool precision.** What fraction of tool calls were necessary? Low precision means the agent is flailing, and flailing costs money.
3. **Hallucinated citations.** Every link in the report must appear in the research context. This is a hard gate; one fabricated source fails the run.
4. **Coverage.** Did the report use the sources that were retrieved, or did it ignore half of them?
5. **Cost per solved task.** Tokens plus tool spend, divided by successful runs. Track the tail, not just the median.

## How to build the evaluation set

- Record real tool responses and replay them, so an evaluation run needs no network and no API spend.
- Include adversarial inputs: empty search results, a scraping tool that returns an error, a page that is mostly navigation, and a query with no results on three of the five platforms.
- Keep at least a hundred tasks. Fewer than that and a two-point change in task success is noise.

## Regression gates

We block a deployment when task success drops by more than two points, when any hallucinated citation appears, or when the 95th percentile cost rises by more than a quarter. The gates run in minutes because the tool responses are recorded.

## What we found

Across the teams that adopted this checklist, the most common silent failure was a schema change in a scraping tool that made a specialist agent return empty summaries. The second most common was prompt drift after a model upgrade. Neither is visible without an evaluation set, and both are cheap to catch with one.
