# ashva

[![build](https://github.com/2ToTheNthPower/ashva/actions/workflows/build.yaml/badge.svg)](https://github.com/2ToTheNthPower/ashva/actions/workflows/build.yaml)

See what a Python package depends on, and how heavily, in milliseconds. `ashva`
is a native binary (with Python bindings) that reads source files directly: no
Python is started, nothing is imported or executed.

Named after the *ashvattha*, the mythical fig tree with its roots in the sky.

```
$ ashva ray.rllib                  # what does rllib depend on?
ray.rllib (672 files)

within ray         calls     uses  imports    files
ray._common          275      494       79       78
ray.util             219      382      170      145
ray.tune             123      194       84       57
...
$ ashva ray.rllib ray.tune         # what does it use from tune, and where?
$ ashva mypkg ray                  # your code: ray.tune, ray.util, ... and symbols
$ ashva ray.rllib | grep ray       # one line per dependency, so grep works
$ ashva mypkg -f svg > deps.svg    # module-level graph
```

* **calls**: direct calls, such as `tune.run(...)` or `Tuner(...)`
* **uses**: every reference in code, calls included
* **imports**: import statements
* **files**: files that import or use it

## Where packages are found

A target can be a path or a dotted name. Names are looked up in the current
directory, then `$PYTHONPATH`, then the Python environment: `$VIRTUAL_ENV` (the
activated venv), else `$CONDA_PREFIX`, else the venv `ashva` is installed in,
else the nearest `.venv`. Editable installs are followed when their `.pth` file
lists a directory. The Python API uses the running interpreter's `sys.path`.

## What the counts cannot see

Counting is syntactic, with one scope per file:

* method calls on objects (`tuner.fit()`) are not traced to the package the
  object came from, and names from `from x import *` are not tracked;
* code inside f-strings is skipped;
* a local variable that reuses an imported name is counted as that import;
* packages loaded dynamically are missed, except the `torch, nn =
  try_import_torch()` idiom with its usual names (`torch`, `nn`, `tf`, `jax`...),
  which adds to calls and uses but not to imports.

## Install

```sh
uv tool install ashva            # or: pipx install ashva
```

There are wheels for Linux (x86_64, ARM64), macOS (Apple silicon) and Windows
(x86_64). To add the Python API to a project, use `uv add ashva`.

### From source

You need Rust, [uv](https://docs.astral.sh/uv/) and maturin (`uv tool install maturin`).

```sh
git clone https://github.com/2ToTheNthPower/ashva
cd ashva
./build.sh                       # writes dist/ashva-*.whl
uv tool install dist/ashva-*.whl   # `ashva` everywhere; or `uv pip install` into one venv
```

Tests: `cargo test --features cli`, then `python tests/test_ashva.py` in a venv with
the wheel installed.

To release, set the version in `Cargo.toml`, run `cargo check` to update
`Cargo.lock`, commit, and push a matching tag such as `v0.1.0`. GitHub Actions
then publishes to PyPI and creates a GitHub release.

## Python API

```python
import ashva

s = ashva.summarize("ray.rllib")
print(s)
s.deps[0]                        # {"name": "ray._common", "calls": 275, ...}
print(s.detail("ray.tune"))

g = ashva.build("mypkg")
g["mypkg.core"].imports
g.cycles()
g.topological_order()
g.to_dot(cluster=True)
g.to_svg()
ashva.render("mypkg", format="tree")
```

## How it works

* A hand-written tokenizer streams each `.py` file and recognises `import` /
  `from ... import` statements. Strings, comments, f-strings, continuations
  and bracket nesting are all handled; nothing is compiled or executed.
* Files are scanned in parallel with rayon.
* Imports are resolved against the target package tree, then the environment,
  producing nodes for local modules, namespace packages, externals, stdlib and
  (optionally) missing imports.
* Graph analysis: bacon distance, Tarjan SCC cycles, topological order.
* Outputs: pydeps-style JSON, text tree, Graphviz DOT, Mermaid, and a
  dependency-free layered SVG.

## Options

| option | meaning |
|---|---|
| `-x, --exclude GLOB` | leave out matching modules, both as code to scan and as dependencies |
| `--tests` | include `test/` and `tests/` directories |
| `--stdlib` | include the standard library |
| `-f, --format FMT` | print the module graph: `json`, `tree`, `dot`, `mermaid`, `svg`, `edges`, `cycles` |
| `--depth N` | shorten names in the graph to N dotted parts |

The Python API has a few more, such as reversed edges and distance limits: see
`help(ashva.build)`.

## License

MIT or Apache-2.0, at your option.
