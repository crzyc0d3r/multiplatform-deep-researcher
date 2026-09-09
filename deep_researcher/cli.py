"""Command line interface: ``python -m deep_researcher "query" [--offline] [--out report.md]``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .agents import describe_stages
from .config import MODE_AUTO, MODE_OFFLINE, MODES, Settings
from .research import run_deep_research
from .schemas import PLATFORMS
from .tools import MockWebTools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m deep_researcher",
        description="Multi-platform deep research: " + describe_stages(),
    )
    parser.add_argument("query", nargs="+", help="research question (quotes optional)")
    parser.add_argument("--offline", action="store_true", help="force the fixture-backed offline pipeline (no keys, no network)")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default=MODE_AUTO,
        help="auto (default: CrewAI when configured, else offline), offline, mcp (live Bright Data tools without an LLM) or crewai",
    )
    parser.add_argument("--out", metavar="FILE", help="write the markdown report to FILE")
    parser.add_argument("--json", metavar="FILE", help="also dump the full result (buckets, findings, report) as JSON")
    parser.add_argument("--cap", type=int, default=None, help="max URLs per platform bucket (default 3)")
    parser.add_argument("--fixtures", metavar="DIR", help="alternative fixtures directory for offline mode")
    parser.add_argument("--quiet", action="store_true", help="do not print the report to stdout")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _progress(stream: Any):
    def on_stage(name: str, payload: Dict[str, Any]) -> None:
        if name == "discover":
            counts = {p: len(payload["buckets"].get(p, [])) for p in PLATFORMS}
            total = sum(counts.values())
            summary = ", ".join(f"{p}={n}" for p, n in counts.items())
            dropped = len(payload.get("dropped", []))
            print(f"[discover] {total} URLs kept ({summary}); {dropped} dropped", file=stream)
        elif name == "research":
            findings = payload.get("findings", [])
            failed = sum(1 for f in findings if "error" in (f.get("metadata") or {}))
            print(f"[research] {len(findings)} findings ({failed} failed)", file=stream)
        elif name == "synthesize":
            print(f"[synthesize] report ready ({len(payload.get('markdown', ''))} characters)", file=stream)

    return on_stage


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    query = " ".join(args.query).strip()
    if not query:
        parser.error("query must not be empty")

    settings = Settings.from_env()
    mode = MODE_OFFLINE if args.offline else args.mode
    tools = MockWebTools(args.fixtures) if args.fixtures else None
    if tools is not None and mode == MODE_AUTO:
        mode = MODE_OFFLINE

    try:
        report = run_deep_research(
            query,
            mode=mode,
            settings=settings,
            tools=tools,
            cap=args.cap,
            on_stage=_progress(sys.stderr),
        )
    except (RuntimeError, ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for note in report.notes:
        print(f"[note] {note}", file=sys.stderr)
    print(f"[mode] {report.mode} · backend={report.stats.get('backend', '?')}", file=sys.stderr)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.markdown, encoding="utf-8")
        print(f"[saved] {out_path}", file=sys.stderr)
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(report.to_json(), encoding="utf-8")
        print(f"[saved] {json_path}", file=sys.stderr)
    if not args.quiet:
        print(report.markdown)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
