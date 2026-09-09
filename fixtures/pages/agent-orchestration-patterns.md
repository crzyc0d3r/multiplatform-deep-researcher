# Four orchestration patterns for agent workflows

*Builders Guild notes · 28 April 2026*

Most agent workflows fit one of four orchestration patterns. Picking the right one matters more than the choice of model, because the pattern decides latency, cost and how hard the system is to debug.

## 1. Sequential chain

Agents run one after another and each consumes the previous output. It is the simplest pattern and the easiest to debug, because there is exactly one path through the system. Latency adds up, so chains longer than four or five steps get slow. Use it when every step depends on the last one.

## 2. Router

A small classifier agent reads the request and sends it to one specialist. Routers cut latency because only one specialist runs, and they keep prompts short because each specialist only knows its own domain. The failure mode is misrouting, so log every routing decision and review the misses weekly.

## 3. Fan-out / fan-in

One agent splits the work into independent pieces, several specialists handle them in parallel, and a final agent merges the typed results. This is the natural pattern for multi-platform research: one specialist per platform, each with its own scraping tool, and a writer that merges the findings. Cost is higher because several agents run, but wall-clock time is close to the slowest specialist rather than the sum.

## 4. Hierarchical crew

A manager agent plans, delegates to workers, reviews their output and decides whether to loop. It is the most flexible pattern and the hardest to control. Without caps on delegation depth and tool calls, a hierarchical crew can spend ten times the budget of a fan-out pipeline on the same task.

## Choosing

- If the steps are fixed and dependent, use a chain.
- If requests are heterogeneous, use a router.
- If the work splits into independent pieces, use fan-out / fan-in.
- Use a hierarchical crew only when the plan itself is unknown in advance, and cap everything.

Whatever the pattern, make every hand-off a typed object. Free-text hand-offs are where orchestration bugs hide, and a schema validation error is far cheaper to find than a subtly wrong paragraph.
