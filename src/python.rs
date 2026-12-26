//! PyO3 bindings: a small, Pythonic API over the Rust core.
//!
//! All heavy work (scanning files, building the graph) happens with the GIL
//! released, so a Python process can run several `build()` calls on threads
//! without serialising.

use crate::graph::{Graph as CoreGraph, MAIN};
use crate::env::PyEnv;
use crate::resolve::{build_graph, Options};
use crate::summary::{summarize, Summary as CoreSummary};
use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;
use pyo3::IntoPyObjectExt;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::path::PathBuf;

/// One node of the dependency graph.
#[pyclass(get_all, module = "ashva._ashva")]
pub struct Node {
    /// Module name (`pkg.mod`), or `__main__` for the entry point.
    name: String,
    /// Source file path, or `None` for external/missing/namespace modules.
    path: Option<String>,
    /// Sorted list of modules this module imports.
    imports: Vec<String>,
    /// Sorted list of modules that import this module.
    imported_by: Vec<String>,
    /// Hops from the entry point (`2**63-1` when unreachable).
    bacon: u64,
    /// True for imports outside the analysed package.
    external: bool,
    /// True for standard-library modules.
    stdlib: bool,
    /// True for unresolved imports (only present with `include_missing`).
    missing: bool,
    /// True for namespace packages (directories without `__init__.py`).
    namespace: bool,
}

#[pymethods]
impl Node {
    /// `node["imports"]`-style item access.
    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        match key {
            "name" => Ok(self.name.clone().into_py_any(py)?.into_bound(py)),
            "path" => Ok(self.path.clone().into_py_any(py)?.into_bound(py)),
            "imports" => Ok(self.imports.clone().into_py_any(py)?.into_bound(py)),
            "imported_by" => Ok(self.imported_by.clone().into_py_any(py)?.into_bound(py)),
            "bacon" => Ok(self.bacon.into_py_any(py)?.into_bound(py)),
            "external" => Ok(self.external.into_py_any(py)?.into_bound(py)),
            "stdlib" => Ok(self.stdlib.into_py_any(py)?.into_bound(py)),
            "missing" => Ok(self.missing.into_py_any(py)?.into_bound(py)),
            "namespace" => Ok(self.namespace.into_py_any(py)?.into_bound(py)),
            other => Err(PyValueError::new_err(format!("unknown Node field: {other}"))),
        }
    }

    fn __contains__(&self, key: &str) -> bool {
        matches!(
            key,
            "name" | "path" | "imports" | "imported_by" | "bacon" | "external" | "stdlib" | "missing" | "namespace"
        )
    }

    fn __repr__(&self) -> String {
        format!("Node(name={:?}, imports={})", self.name, self.imports.len())
    }

    /// Convert to a plain dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("name", &self.name)?;
        d.set_item("path", &self.path)?;
        d.set_item("imports", &self.imports)?;
        d.set_item("imported_by", &self.imported_by)?;
        d.set_item("bacon", self.bacon)?;
        d.set_item("external", self.external)?;
        d.set_item("stdlib", self.stdlib)?;
        d.set_item("missing", self.missing)?;
        d.set_item("namespace", self.namespace)?;
        Ok(d)
    }
}

/// The dependency graph returned by [`build`].
#[pyclass(module = "ashva._ashva")]
pub struct Graph {
    inner: CoreGraph,
}

#[pymethods]
impl Graph {
    /// Dict of module name -> [`Node`].
    fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let mut names = self.inner.names();
        names.sort_by_key(|n| (n != MAIN, n.clone()));
        for name in names {
            let n = &self.inner.nodes[&name];
            let node = Node {
                name: n.name.clone(),
                path: n.path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                imports: n.imports.clone(),
                imported_by: n.imported_by.clone(),
                bacon: n.bacon,
                external: n.external,
                stdlib: n.stdlib,
                missing: n.missing,
                namespace: n.namespace,
            };
            d.set_item(&name, Py::new(py, node)?)?;
        }
        Ok(d)
    }

    /// Sorted module names.
    fn names(&self) -> Vec<String> {
        let mut v = self.inner.names();
        v.sort_by_key(|n| (n != MAIN, n.clone()));
        v
    }

    /// Dict module -> list of imported modules, in insertion-free sorted order.
    fn edges(&self, reverse: bool) -> HashMap<String, Vec<String>> {
        let mut m = HashMap::new();
        for (name, n) in &self.inner.nodes {
            m.insert(
                name.clone(),
                if reverse { n.imported_by.clone() } else { n.imports.clone() },
            );
        }
        m
    }

    /// Topological order, dependencies before importers.
    fn topological_order(&self) -> Vec<String> {
        self.inner.topological_order()
    }

    /// Dependency cycles as a list of node-name lists.
    fn cycles(&self) -> Vec<Vec<String>> {
        self.inner
            .cycles()
            .into_iter()
            .map(|c| c.members)
            .collect()
    }

    /// True when the graph contains no dependency cycles.
    fn is_acyclic(&self) -> bool {
        self.inner.cycles().is_empty()
    }

    /// pydeps-style JSON document.
    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    /// Indented text tree.
    #[pyo3(signature = (reverse=false))]
    fn to_tree(&self, reverse: bool) -> String {
        self.inner.to_tree(reverse)
    }

    /// Graphviz DOT source.
    #[pyo3(signature = (reverse=false, cluster=false))]
    fn to_dot(&self, reverse: bool, cluster: bool) -> String {
        self.inner.to_dot(reverse, cluster)
    }

    /// Mermaid flowchart source.
    #[pyo3(signature = (reverse=false))]
    fn to_mermaid(&self, reverse: bool) -> String {
        self.inner.to_mermaid(reverse)
    }

    /// Self-contained SVG (no graphviz dependency).
    #[pyo3(signature = (reverse=false))]
    fn to_svg(&self, reverse: bool) -> String {
        self.inner.to_svg(reverse)
    }

    /// Any graph format by name: json, tree, dot, mermaid, svg, edges, cycles.
    #[pyo3(signature = (format="json", reverse=false, cluster=false))]
    fn render(&self, format: &str, reverse: bool, cluster: bool) -> PyResult<String> {
        self.inner.render(format, reverse, cluster).map_err(PyValueError::new_err)
    }

    /// Merge modules deeper than `depth` dotted parts into their ancestor.
    fn collapse(&self, depth: usize) -> Graph {
        Graph { inner: self.inner.collapse(depth) }
    }

    fn __len__(&self) -> usize {
        self.inner.nodes.len()
    }

    fn __contains__(&self, name: &str) -> bool {
        self.inner.nodes.contains_key(name)
    }

    fn __getitem__(&self, name: &str) -> PyResult<Node> {
        let Some(n) = self.inner.nodes.get(name) else {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_string()));
        };
        Ok(Node {
            name: n.name.clone(),
            path: n.path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            imports: n.imports.clone(),
            imported_by: n.imported_by.clone(),
            bacon: n.bacon,
            external: n.external,
            stdlib: n.stdlib,
            missing: n.missing,
            namespace: n.namespace,
        })
    }

    fn __repr__(&self) -> String {
        format!("Graph({} nodes)", self.inner.nodes.len())
    }
}

/// The running interpreter's own import path.
fn interpreter_env(py: Python<'_>) -> PyResult<PyEnv> {
    let sys = py.import("sys")?;
    let path: Vec<Bound<'_, PyAny>> = sys.getattr("path")?.extract()?;
    let paths: Vec<PathBuf> = path
        .iter()
        .filter_map(|p| p.extract::<String>().ok())
        .map(|p| PathBuf::from(if p.is_empty() { "." } else { p.as_str() }))
        .filter(|p| p.is_dir())
        .collect();
    let stdlib = paths.iter().find(|p| p.join("os.py").is_file()).cloned();
    let prefix = sys.getattr("prefix")?.extract::<String>()?;
    Ok(PyEnv { prefix: Some(prefix.into()), paths, stdlib })
}

/// What a package depends on, with counts. Returned by [`summarize`].
#[pyclass(module = "ashva._ashva")]
pub struct Summary {
    inner: CoreSummary,
}

#[pymethods]
impl Summary {
    #[getter]
    fn target(&self) -> &str {
        &self.inner.target
    }

    /// Number of files scanned.
    #[getter]
    fn files(&self) -> usize {
        self.inner.files
    }

    /// One dict per dependency: name, section (`within`, `third-party`,
    /// `stdlib`), installed, calls, uses, imports, files.
    #[getter]
    fn deps<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .deps
            .iter()
            .map(|dep| {
                let d = PyDict::new(py);
                d.set_item("name", &dep.name)?;
                d.set_item("section", dep.section.as_str())?;
                d.set_item("installed", dep.installed)?;
                d.set_item("calls", dep.counts.calls)?;
                d.set_item("uses", dep.counts.uses)?;
                d.set_item("imports", dep.counts.imports)?;
                d.set_item("files", dep.counts.files)?;
                Ok(d)
            })
            .collect()
    }

    /// What is used from `module`, and by which files, as text. Raises
    /// ValueError when it is not a dependency.
    fn detail(&self, module: &str) -> PyResult<String> {
        self.inner.detail(module).map_err(PyValueError::new_err)
    }

    fn __str__(&self) -> String {
        self.inner.to_text()
    }

    fn __repr__(&self) -> String {
        format!("Summary({:?}, {} deps)", self.inner.target, self.inner.deps.len())
    }
}

/// What does `target` depend on, and how heavily?
///
/// Example:
///     >>> print(ashva.summarize("ray.rllib"))
#[pyfunction(name = "summarize")]
#[pyo3(signature = (
    target,
    *,
    search_paths=None,
    include_missing=false,
    include_tests=false,
    pylib=false,
    exclude=None,
    exclude_exact=None,
    only=None,
    extra_stdlib=None,
))]
#[allow(clippy::too_many_arguments)]
fn summarize_py(
    py: Python<'_>,
    target: &str,
    search_paths: Option<Vec<String>>,
    include_missing: bool,
    include_tests: bool,
    pylib: bool,
    exclude: Option<Vec<String>>,
    exclude_exact: Option<Vec<String>>,
    only: Option<Vec<String>>,
    extra_stdlib: Option<Vec<String>>,
) -> PyResult<Summary> {
    let opts = Options {
        search_paths: search_paths.unwrap_or_default().into_iter().map(PathBuf::from).collect(),
        env: Some(interpreter_env(py)?),
        include_missing,
        include_tests,
        pylib,
        max_bacon: 0,
        exclude: exclude.unwrap_or_default(),
        exclude_exact: exclude_exact.unwrap_or_default(),
        only: only.unwrap_or_default(),
        extra_stdlib: extra_stdlib.unwrap_or_default(),
    };
    py.detach(|| summarize(target, &opts))
        .map(|inner| Summary { inner })
        .map_err(PyFileNotFoundError::new_err)
}

/// Build a dependency graph for `target` (a package directory, Python file,
/// or dotted module name, looked up on `sys.path`).
///
/// Example:
///     >>> import ashva
///     >>> g = ashva.build("mypkg")
///     >>> g["mypkg.core"].imports
///     ['mypkg', 'mypkg.errors']
#[pyfunction]
#[pyo3(signature = (
    target,
    *,
    search_paths=None,
    include_missing=false,
    include_tests=false,
    pylib=false,
    max_bacon=0,
    exclude=None,
    exclude_exact=None,
    only=None,
    extra_stdlib=None,
))]
#[allow(clippy::too_many_arguments)]
fn build(
    py: Python<'_>,
    target: &str,
    search_paths: Option<Vec<String>>,
    include_missing: bool,
    include_tests: bool,
    pylib: bool,
    max_bacon: u64,
    exclude: Option<Vec<String>>,
    exclude_exact: Option<Vec<String>>,
    only: Option<Vec<String>>,
    extra_stdlib: Option<Vec<String>>,
) -> PyResult<Graph> {
    let opts = Options {
        search_paths: search_paths.unwrap_or_default().into_iter().map(PathBuf::from).collect(),
        env: Some(interpreter_env(py)?),
        include_missing,
        include_tests,
        pylib,
        max_bacon,
        exclude: exclude.unwrap_or_default(),
        exclude_exact: exclude_exact.unwrap_or_default(),
        only: only.unwrap_or_default(),
        extra_stdlib: extra_stdlib.unwrap_or_default(),
    };
    py.detach(|| build_graph(target, &opts))
        .map(|inner| Graph { inner })
        .map_err(PyFileNotFoundError::new_err)
}

/// One-shot: build and serialise.
#[pyfunction]
#[pyo3(signature = (
    target,
    *,
    format="json",
    reverse=false,
    cluster=false,
    search_paths=None,
    include_missing=false,
    include_tests=false,
    pylib=false,
    max_bacon=0,
    exclude=None,
    exclude_exact=None,
    only=None,
    extra_stdlib=None,
))]
#[allow(clippy::too_many_arguments)]
fn render(
    py: Python<'_>,
    target: &str,
    format: &str,
    reverse: bool,
    cluster: bool,
    search_paths: Option<Vec<String>>,
    include_missing: bool,
    include_tests: bool,
    pylib: bool,
    max_bacon: u64,
    exclude: Option<Vec<String>>,
    exclude_exact: Option<Vec<String>>,
    only: Option<Vec<String>>,
    extra_stdlib: Option<Vec<String>>,
) -> PyResult<String> {
    let graph = build(
        py, target, search_paths, include_missing, include_tests, pylib, max_bacon, exclude, exclude_exact,
        only, extra_stdlib,
    )?;
    graph.render(format, reverse, cluster)
}

/// Scan a Python source string and return its raw import statements.
/// Each import is `(kind, module, level, names)` where `kind` is `"import"`
/// or `"from"`.
#[pyfunction]
fn scan_source(py: Python<'_>, source: &str) -> Vec<(String, String, u32, Vec<String>)> {
    py.detach(|| {
        crate::parser::scan(source.as_bytes())
            .into_iter()
            .map(|i| {
                (
                    match i.kind {
                        crate::parser::ImportKind::Import => "import".to_string(),
                        crate::parser::ImportKind::FromImport => "from".to_string(),
                    },
                    i.module,
                    i.level,
                    i.names,
                )
            })
            .collect()
    })
}

/// Scan a Python file and return its raw import statements.
#[pyfunction]
fn scan_file(py: Python<'_>, path: &str) -> PyResult<Vec<(String, String, u32, Vec<String>)>> {
    let src = py.detach(|| std::fs::read(path));
    match src {
        Ok(s) => Ok(scan_source(py, &String::from_utf8_lossy(&s))),
        Err(e) => Err(pyo3::exceptions::PyOSError::new_err(e.to_string())),
    }
}

/// The ashva version.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _ashva(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Graph>()?;
    m.add_class::<Node>()?;
    m.add_class::<Summary>()?;
    m.add_function(wrap_pyfunction!(summarize_py, m)?)?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(render, m)?)?;
    m.add_function(wrap_pyfunction!(scan_source, m)?)?;
    m.add_function(wrap_pyfunction!(scan_file, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add("__version__", version())?;
    Ok(())
}
