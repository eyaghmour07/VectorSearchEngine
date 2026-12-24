"""Render the README images from the CLI's own output.

    python docs/render_screens.py

The search image runs a real query against .codesearch-requests. The benchmark
image prints benchmark_results_django.json, so it always matches the README table.
"""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

import codesearch.cli as cli

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent


def render(name: str, command: str, width: int, show) -> None:
    console = Console(record=True, width=width, force_terminal=True, color_system="truecolor")
    cli.console = console
    console.print(f"[bold green]$[/bold green] {command}\n", highlight=False)
    show()
    path = DOCS / f"{name}.svg"
    console.save_svg(str(path), title="codesearch", unique_id=name)
    print("wrote", path)


def show_search() -> None:
    cli.search(
        "retry a request after a connection failure",
        k=5,
        ef_search=cli.DEFAULT_EF_SEARCH,
        strategy=cli.StrategyOpt.full,
        store_dir=ROOT / ".codesearch-requests",
    )


def show_benchmark() -> None:
    payload = json.loads((ROOT / "benchmark_results_django.json").read_text(encoding="utf-8"))
    payload["recall_warnings"] = []
    cli._print_benchmark(payload)


if __name__ == "__main__":
    render(
        "cli-search",
        'codesearch search "retry a request after a connection failure" '
        "--store-dir .codesearch-requests -k 5",
        104,
        show_search,
    )
    render(
        "cli-benchmark",
        "codesearch benchmark --store-dir .codesearch-django --skip-strategy ...",
        108,
        show_benchmark,
    )
