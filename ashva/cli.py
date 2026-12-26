"""Python command line, used by ``python -m ashva`` when the native ``ashva``
binary is not installed next to the interpreter. Same options and output."""

from __future__ import annotations

import argparse
import sys

from ._ashva import __version__, build, summarize


def run(args: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="ashva", description="What does a Python package depend on, and how heavily?", allow_abbrev=False
    )
    p.add_argument("target", help="dotted module name, directory, or Python file")
    p.add_argument("dependency", nargs="?", help="show what is used from this dependency, and where")
    p.add_argument("-x", "--exclude", action="append", metavar="GLOB", help="leave out matching modules")
    p.add_argument("--tests", action="store_true", help="include test/ and tests/ directories")
    p.add_argument("--stdlib", action="store_true", help="include the standard library")
    p.add_argument(
        "-f", "--format", help="print the module graph: json, tree, dot, mermaid, svg, edges, cycles"
    )
    p.add_argument("--depth", type=int, metavar="N", help="shorten names in the graph to N dotted parts")
    p.add_argument("-V", "--version", action="version", version=f"ashva {__version__}")
    a = p.parse_intermixed_args(args)
    if a.format and a.dependency:
        p.error("--format takes a single TARGET")
    if a.depth is not None and (not a.format or a.depth < 1):
        p.error("--depth needs --format and a positive number")

    opts = dict(exclude=a.exclude, include_tests=a.tests, pylib=a.stdlib)
    try:
        if a.format:
            graph = build(a.target, include_missing=True, **opts)
            if a.depth:
                graph = graph.collapse(a.depth)
            text = graph.render(a.format)
        else:
            summary = summarize(a.target, **opts)
            text = summary.detail(a.dependency) if a.dependency else str(summary)
    except (OSError, ValueError) as e:
        print(f"ashva: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0
