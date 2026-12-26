"""End-to-end tests for the installed package. Run: python tests/test_ashva.py"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ashva
from ashva import cli

ASHVA = Path(sys.executable).with_name("ashva")

FILES = {
    "big/__init__.py": "def get(x): ...\n",
    "big/tune/__init__.py": "from big.tune.run import Tuner\n",
    "big/tune/run.py": "class Tuner: ...\n",
    "big/util.py": "",
    "big/rl/__init__.py": "from . import algo\n",
    "big/rl/algo.py": (
        "import big\nimport numpy as np\nfrom big import tune\nfrom ..util import log\nimport gone\n"
        "from big.rl.core import x\n"
        "big.get(1)\nbig.get(2)\ntune.Tuner(np.zeros(3))\nx()\nlog\n"
    ),
    "big/rl/core/__init__.py": "x = 1\n",
    "numpy/__init__.py": "",
}


class AshvaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.cwd = self.dir / "empty"
        self.cwd.mkdir()
        self.venv = self.dir / "venv"
        self.site = self.venv / "lib/python3.12/site-packages"
        for rel, text in FILES.items():
            self.write(self.site / rel, text)
        self.write(self.venv / "pyvenv.cfg", "home = /nonexistent/bin\n")

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def ashva(self, *args, **extra_env):
        env = {**os.environ, "VIRTUAL_ENV": str(self.venv), **extra_env}
        return subprocess.run(
            [ASHVA, *args], cwd=self.cwd, env=env, capture_output=True, text=True, timeout=30
        )

    def rows(self, text):
        rows = (line.rsplit(None, 4) for line in text.splitlines())
        return {r[0].strip(): tuple(map(int, r[1:])) for r in rows if len(r) == 5 and r[-1].isdigit()}

    def test_summary_from_activated_venv(self):
        r = self.ashva("big.rl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(
            self.rows(r.stdout),
            {  # calls, uses, imports, files
                "big (itself)": (2, 2, 1, 1),
                "big.tune": (1, 1, 1, 1),
                "big.util": (0, 1, 1, 1),
                "numpy": (1, 1, 1, 1),
                "gone (not installed)": (0, 0, 1, 1),
            },
        )

    def test_nested_target_sees_its_siblings(self):
        self.write(self.site / "big/rl/core/y.py", "from big.rl.algo import z\nz()\n")
        self.assertEqual(self.rows(self.ashva("big.rl.core").stdout), {"big.rl.algo": (1, 1, 1, 1)})

    def test_detail(self):
        out = self.ashva("big.rl", "big.tune").stdout
        self.assertIn("big.tune.Tuner", out)
        self.assertIn("big.rl.algo", out)

    def test_dependency_is_broken_down_by_submodule(self):
        self.write(
            self.cwd / "app.py",
            "import big as b\nfrom big import tune, get\nimport numpy\n"
            "b.util.log()\nb.get()\nget()\ntune.Tuner()\nnumpy.zeros()\n",
        )
        self.assertEqual(set(self.rows(self.ashva("app").stdout)), {"big", "numpy"})
        self.assertEqual(
            self.rows(self.ashva("app", "big").stdout),
            {"big (itself)": (2, 2, 2, 1), "big.tune": (1, 1, 1, 1), "big.util": (1, 1, 0, 1)},
        )

    def test_not_a_dependency(self):
        for dep, message in (("nope", "does not use 'nope'"), ("big.rl.core", "is part of big.rl")):
            r = self.ashva("big.rl", dep)
            self.assertEqual((r.returncode, r.stdout), (1, ""))
            self.assertIn(message, r.stderr)

    def test_pythonpath_and_exclude(self):
        self.write(self.dir / "extra/more.py", "import numpy, gone\n")
        out = self.ashva("more", "-x", "gone", PYTHONPATH=str(self.dir / "extra")).stdout
        self.assertEqual(set(self.rows(out)), {"numpy"})

    def test_unknown_submodule_suggests(self):
        r = self.ashva("big.tuna")
        self.assertEqual(r.returncode, 1)
        self.assertIn("did you mean big.tune?", r.stderr)

    def test_editable_install(self):
        self.write(self.dir / "src/mine/__init__.py", "import numpy\n")
        self.write(self.site / "mine.pth", f"{self.dir / 'src'}\n")
        self.assertIn("numpy", self.ashva("mine").stdout)

    def test_namespace_package_keeps_full_name(self):
        self.write(self.site / "ns/part/__init__.py", "import ns.other\n")
        self.write(self.site / "ns/other/__init__.py", "")
        r = self.ashva("ns.part")
        self.assertTrue(r.stdout.startswith("ns.part ("), r.stdout + r.stderr)
        self.assertIn("ns.other", r.stdout)

    def test_graph_includes_siblings(self):
        self.assertIn("big.rl.algo -> big.tune\n", self.ashva("big.rl", "-f", "edges").stdout)

    def test_bad_arguments(self):
        for args in (
            [], ["a", "b", "c"], ["big.rl", "--depth", "2"], ["big.rl", "-f", "nope"],
            ["big.rl", "-f"], ["big.rl", "big", "-f", "tree"], ["--what"], ["big.rl", "--tests=1"],
        ):
            self.assertEqual(self.ashva(*args).returncode, 2, args)

    def test_python_api_and_fallback_cli_match(self):
        s = ashva.summarize("big.rl", search_paths=[str(self.site)])
        self.assertEqual(s.deps[0]["name"], "big")
        self.assertEqual(s.deps[0]["calls"], 2)
        sys.path.insert(0, str(self.site))
        self.addCleanup(sys.path.remove, str(self.site))
        for extra in (["big.tune"], ["-f", "tree"], ["-f", "edges", "--depth", "2"], ["-x", "numpy"], []):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.run(["big.rl", *extra]), 0)
            self.assertEqual(out.getvalue(), self.ashva("big.rl", *extra).stdout, extra)


if __name__ == "__main__":
    unittest.main()
