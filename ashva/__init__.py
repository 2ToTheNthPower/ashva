"""ashva — extremely fast Python import dependency graphs.

The heavy lifting lives in the Rust extension ``ashva._ashva``.
"""

from __future__ import annotations

import sys as _sys

from ._ashva import (
    Graph,
    Node,
    Summary,
    build,
    render,
    scan_file,
    scan_source,
    summarize,
    version,
    __version__,
)

__all__ = [
    "Graph",
    "Node",
    "Summary",
    "build",
    "render",
    "scan_file",
    "scan_source",
    "summarize",
    "version",
    "__version__",
    "main",
]


def main(argv: list[str] | None = None) -> int:
    """Run the ashva command line.

    When the native ``ashva`` binary is installed next to this interpreter it is
    exec'd directly (zero Python startup); otherwise an equivalent Python
    implementation is used.
    """
    import os

    args = list(_sys.argv[1:] if argv is None else argv)
    exe = os.path.join(os.path.dirname(_sys.executable), "ashva")
    if os.path.isfile(exe) and os.access(exe, os.X_OK):
        # Search the environment of the interpreter that was asked to run.
        if _sys.prefix != _sys.base_prefix:
            os.environ["VIRTUAL_ENV"] = _sys.prefix
        os.execv(exe, [exe, *args])

    from .cli import run

    return run(args)
