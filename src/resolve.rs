//! Target discovery, source scanning and import resolution.

use crate::env::PyEnv;
use crate::graph::{Graph, Node, MAIN};
use crate::parser::{self, Import, ImportKind};
use crate::pydata::{BUILTIN_NAMES, STDLIB_NAMES};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Directories searched for top-level imports (like `sys.path`).
    pub search_paths: Vec<PathBuf>,
    /// Python environment to search after `search_paths` and the target's own
    /// root. `None` means [`PyEnv::discover`].
    pub env: Option<PyEnv>,
    /// Include imports that are not stdlib and not found on the search paths.
    pub include_missing: bool,
    /// Include standard-library modules as nodes (not scanned further).
    pub pylib: bool,
    /// Maximum distance from `__main__`; 0 means unlimited.
    pub max_bacon: u64,
    /// Glob patterns matched against module names (e.g. `testing.*`).
    pub exclude: Vec<String>,
    /// Exact module names to exclude.
    pub exclude_exact: Vec<String>,
    /// Keep only modules starting with one of these prefixes.
    pub only: Vec<String>,
    /// Extra standard-library module names (from the running interpreter).
    pub extra_stdlib: Vec<String>,
    /// Include modules in `tests`/`test` directories (excluded by default).
    pub include_tests: bool,
}

struct Index {
    /// Module name -> source file.
    modules: FxHashMap<String, PathBuf>,
    /// Namespace packages (directories without `__init__.py`).
    namespaces: FxHashSet<String>,
    /// Dotted prefix of the target package (empty for a plain directory).
    prefix: String,
    /// Top-level names in the index.
    tops: FxHashSet<String>,
}

impl Index {
    fn contains(&self, name: &str) -> bool {
        self.modules.contains_key(name) || self.namespaces.contains(name)
    }

    /// Is `name` inside the scanned tree (whether or not it exists)? For the
    /// target `ray.rllib`, `ray.rllib.x` is and its sibling `ray.util` is not.
    fn covers(&self, name: &str) -> bool {
        if self.prefix.is_empty() {
            return self.tops.contains(top_of(name));
        }
        name.strip_prefix(self.prefix.as_str()).is_some_and(|r| r.is_empty() || r.starts_with('.'))
    }
}

pub fn top_of(name: &str) -> &str {
    name.split('.').next().unwrap_or(name)
}

struct Target {
    /// Module-name prefix for the walked directory.
    prefix: String,
    /// Directory whose subtree forms the package (if any).
    package_dir: Option<PathBuf>,
    /// For a target file: `(module name, path, package)`.
    file: Option<(String, PathBuf, String)>,
    /// Directory that acts as the import root (parent of the top package).
    root: PathBuf,
}

/// Top-level names found on the search paths.
struct SearchEnv {
    /// Top-level name -> path of the module file or package directory.
    top: FxHashMap<String, PathBuf>,
    /// Standard library directory, if known.
    stdlib: Option<PathBuf>,
}

impl SearchEnv {
    /// Index the top level of `roots`, given in priority order.
    fn build(roots: &[PathBuf], stdlib: Option<PathBuf>) -> SearchEnv {
        let mut top: FxHashMap<String, PathBuf> = FxHashMap::default();
        for dir in roots {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for entry in rd.flatten() {
                let name_os = entry.file_name();
                let Some(name) = name_os.to_str() else { continue };
                if name.starts_with('.') || name == "__pycache__" {
                    continue;
                }
                let path = entry.path();
                let name = if path.is_dir() {
                    name
                } else if let Some(stem) = module_stem(name) {
                    // Extension modules look like `foo.cpython-314-x86_64-linux-gnu.so`.
                    stem
                } else {
                    continue;
                };
                if !is_identifier(name) {
                    continue;
                }
                match top.get(name) {
                    // As in Python, a real module or package anywhere on the
                    // path beats a bare directory found earlier.
                    Some(old) if !is_bare_dir(old) || is_bare_dir(&path) => {}
                    _ => {
                        top.insert(name.to_string(), path);
                    }
                }
            }
        }
        SearchEnv { top, stdlib }
    }

    fn has_top(&self, top: &str) -> bool {
        self.top.contains_key(top)
    }

    /// Resolve `name` (`top.rest.mod`) to a file (or a namespace package
    /// directory) on the search paths.
    fn lookup(&self, name: &str) -> Option<PathBuf> {
        let (top, rest) = name.split_once('.').unwrap_or((name, ""));
        let path = self.top.get(top)?;
        if !rest.is_empty() {
            // A plain module has no submodules.
            return if path.is_dir() { find_module(path, rest) } else { None };
        }
        if path.is_dir() {
            let init = path.join("__init__.py");
            return init.is_file().then_some(init);
        }
        Some(path.clone())
    }

    fn stdlib_module_exists(&self, name: &str) -> bool {
        self.stdlib.as_ref().is_some_and(|d| find_module(d, name).is_some())
    }
}

/// A directory without `__init__.py`.
fn is_bare_dir(path: &Path) -> bool {
    path.is_dir() && !path.join("__init__.py").is_file()
}

/// Find module `name` (dotted) below `dir`. Packages win over modules, and
/// both win over bare namespace directories.
fn find_module(dir: &Path, name: &str) -> Option<PathBuf> {
    let (parents, last) = match name.rsplit_once('.') {
        Some((p, l)) => (p, l),
        None => ("", name),
    };
    let mut dir = dir.to_path_buf();
    dir.extend(parents.split('.').filter(|p| !p.is_empty()));
    let sub = dir.join(last);
    let init = sub.join("__init__.py");
    if init.is_file() {
        return Some(init);
    }
    let py = dir.join(format!("{last}.py"));
    if py.is_file() {
        return Some(py);
    }
    // Compiled extension module: `last.cpython-*.so` / `last.pyd`.
    if let Ok(rd) = fs::read_dir(&dir) {
        for e in rd.flatten() {
            if let Some(f) = e.file_name().to_str() {
                if !f.ends_with(".pyi") && module_stem(f) == Some(last) {
                    return Some(e.path());
                }
            }
        }
    }
    sub.is_dir().then_some(sub)
}

/// A located target with everything needed to classify names seen from it.
pub struct Scope {
    target: Target,
    index: Index,
    search: SearchEnv,
    stdlib: FxHashSet<String>,
}

impl Scope {
    pub fn open(target: &str, opts: &Options) -> Result<Scope, String> {
        let env = opts.env.clone().unwrap_or_else(PyEnv::discover);
        let target = find_target(target, opts, &env)?;
        let index = build_index(&target, opts)?;
        let mut roots = opts.search_paths.clone();
        roots.push(target.root.clone());
        roots.extend(env.paths);
        let search = SearchEnv::build(&roots, env.stdlib);
        Ok(Scope { target, index, search, stdlib: stdlib_set(opts) })
    }

    /// Dotted name of the target; empty for a plain directory of packages.
    pub fn target_name(&self) -> String {
        match &self.target.file {
            Some((name, _, _)) => name.clone(),
            None => self.target.prefix.clone(),
        }
    }

    /// The target's source files as `(module, path, package)`.
    pub fn files(&self, opts: &Options) -> Vec<(String, PathBuf, String)> {
        if let Some(f) = &self.target.file {
            return vec![f.clone()];
        }
        self.index
            .modules
            .iter()
            .filter(|(name, _)| !is_excluded(name, opts))
            .map(|(name, path)| (name.clone(), path.clone(), package_for(name, path)))
            .collect()
    }

    /// Is `name` part of the target itself?
    pub fn is_own(&self, name: &str) -> bool {
        match &self.target.file {
            Some((own, _, _)) => {
                name.strip_prefix(own.as_str()).is_some_and(|r| r.is_empty() || r.starts_with('.'))
            }
            None => self.index.covers(name),
        }
    }

    pub fn is_stdlib(&self, name: &str) -> bool {
        self.stdlib.contains(top_of(name))
    }

    pub fn is_installed(&self, name: &str) -> bool {
        if self.is_namespace_top(top_of(name)) {
            return self.search.lookup(name).is_some();
        }
        self.search.has_top(top_of(name))
    }

    pub fn is_namespace_top(&self, top: &str) -> bool {
        self.search.top.get(top).is_some_and(|p| is_bare_dir(p))
    }

    /// Does module `name` exist on disk, in the target's root or elsewhere?
    pub fn module_exists(&self, name: &str) -> bool {
        find_module(&self.target.root, name).is_some() || self.search.lookup(name).is_some()
    }
}

/// Analyse `target` (a package directory, a Python file, or a dotted module
/// name) and return the dependency graph.
pub fn build_graph(target: &str, opts: &Options) -> Result<Graph, String> {
    let Scope { target: t, index, search, stdlib } = Scope::open(target, opts)?;

    let excluded = |name: &str| is_excluded(name, opts);
    let main_module = t.file.as_ref().map(|(name, _, _)| name.clone());

    // Files to scan (module name, path, package).
    let mut jobs: Vec<(String, PathBuf, String)> = Vec::new();
    for (name, path) in &index.modules {
        if excluded(name) {
            continue;
        }
        // The target file is represented by the __main__ node.
        if main_module.as_deref() == Some(name.as_str()) {
            continue;
        }
        jobs.push((name.clone(), path.clone(), package_for(name, path)));
    }

    let scanned: Vec<(String, PathBuf, String, Vec<Import>)> = jobs
        .into_par_iter()
        .map(|(name, path, package)| {
            let imports = fs::read(&path).map(|src| parser::scan(&src)).unwrap_or_default();
            (name, path, package, imports)
        })
        .collect();

    // Read and scan the target file, if the target is a file.
    let main_scanned: Option<Vec<Import>> = match &t.file {
        Some((_, path, _)) => {
            let src = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            Some(parser::scan(&src))
        }
        None => None,
    };

    let mut nodes: FxHashMap<String, Node> = FxHashMap::default();
    for (name, path, _package, _imports) in &scanned {
        nodes.insert(name.clone(), local_node(name, path));
    }

    let add_edges = |from: Option<&str>, imports: &[Import], package: &str, nodes: &mut FxHashMap<String, Node>| {
        let targets = resolve_imports(imports, package, &index, &search, &stdlib, opts, &excluded);
        let mut merged: BTreeSet<String> = BTreeSet::new();
        for mut target in targets {
            if main_module.as_deref() == Some(target.as_str()) {
                target = MAIN.to_string();
            }
            merged.insert(target);
        }
        for target in &merged {
            ensure_node(nodes, target, &index, &search, &stdlib);
        }
        if let Some(from) = from {
            if let Some(node) = nodes.get_mut(from) {
                node.imports.extend(merged.iter().cloned());
            }
        }
        merged
    };

    for (name, _path, package, imports) in &scanned {
        add_edges(Some(name), imports, package, &mut nodes);
    }

    // Main node edges.
    let mut main_imports: Vec<String> = Vec::new();
    if let (Some(imports), Some((_, _, package))) = (&main_scanned, &t.file) {
        let targets = resolve_imports(imports, package, &index, &search, &stdlib, opts, &excluded);
        let mut merged: BTreeSet<String> = BTreeSet::new();
        for mut target in targets {
            if main_module.as_deref() == Some(target.as_str()) {
                target = MAIN.to_string();
            }
            if target == MAIN {
                continue;
            }
            merged.insert(target);
        }
        for target in &merged {
            ensure_node(&mut nodes, target, &index, &search, &stdlib);
        }
        main_imports = merged.into_iter().collect();
    }

    let mut main_node = local_node(MAIN, &PathBuf::new());
    main_node.path = t
        .file
        .as_ref()
        .map(|(_, p, _)| p.clone())
        .or_else(|| t.package_dir.as_ref().map(|d| d.join("__init__.py")).filter(|p| p.is_file()));
    if t.file.is_some() {
        main_node.imports = main_imports;
    } else {
        // A package/container target: the synthetic entry point imports every
        // module found beneath it.
        main_node.imports = nodes.values().filter(|n| !n.external).map(|n| n.name.clone()).collect();
    }
    nodes.insert(MAIN.to_string(), main_node);

    // Normalise edges and build reverse edges.
    for node in nodes.values_mut() {
        node.imports.sort();
        node.imports.dedup();
        // `from . import x` in a package's own `__init__` is not a dependency
        // on itself.
        let Node { name, imports, .. } = node;
        imports.retain(|i| i != name);
    }
    let mut reverse: FxHashMap<String, Vec<String>> = FxHashMap::default();
    for node in nodes.values() {
        for imp in &node.imports {
            reverse.entry(imp.clone()).or_default().push(node.name.clone());
        }
    }
    for (name, mut importers) in reverse {
        if let Some(node) = nodes.get_mut(&name) {
            importers.sort();
            importers.dedup();
            node.imported_by = importers;
        }
    }

    let mut graph = Graph { nodes, max_bacon: opts.max_bacon };
    graph.compute_bacon();
    // Drop modules that are not reachable from the root (orphans, and for a
    // file target also unrelated siblings).
    graph.nodes.retain(|_, n| n.name == MAIN || n.bacon != u64::MAX);
    let keep: FxHashSet<String> = graph.nodes.keys().cloned().collect();
    for n in graph.nodes.values_mut() {
        n.imports.retain(|i| keep.contains(i));
        n.imported_by.retain(|i| keep.contains(i));
    }
    graph.apply_filters(opts);
    Ok(graph)
}

fn local_node(name: &str, path: &Path) -> Node {
    Node {
        name: name.to_string(),
        path: if path.as_os_str().is_empty() { None } else { Some(path.to_path_buf()) },
        imports: Vec::new(),
        imported_by: Vec::new(),
        bacon: u64::MAX,
        external: false,
        stdlib: false,
        missing: false,
        namespace: false,
    }
}

fn stdlib_set(opts: &Options) -> FxHashSet<String> {
    let mut set: FxHashSet<String> = FxHashSet::default();
    for n in STDLIB_NAMES.iter().chain(BUILTIN_NAMES.iter()) {
        set.insert((*n).to_string());
    }
    for n in &opts.extra_stdlib {
        set.insert(n.clone());
    }
    set
}

fn module_stem(filename: &str) -> Option<&str> {
    if let Some(s) = filename.strip_suffix(".py") {
        return Some(s);
    }
    if let Some(s) = filename.strip_suffix(".pyi") {
        return Some(s);
    }
    if filename.contains(".so") || filename.ends_with(".pyd") || filename.ends_with(".dll") {
        return filename.split('.').next();
    }
    None
}

fn find_target(target: &str, opts: &Options, env: &PyEnv) -> Result<Target, String> {
    let path = Path::new(target);
    let is_name = target.split('.').all(is_identifier);
    if path.is_file() {
        return target_from_file(path);
    }
    // A directory that merely shares its name with a package (no Python code
    // inside) should not hide the installed package.
    if path.is_dir() && (!is_name || dir_has_py(path)) {
        return target_from_dir(path);
    }
    if !is_name {
        return Err(format!("not a path or module name: '{target}'"));
    }

    let mut roots: Vec<PathBuf> = vec![std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))];
    roots.extend(opts.search_paths.iter().cloned());
    roots.extend(env.paths.iter().cloned());
    roots.extend(env.stdlib.iter().cloned());

    let mut namespace: Option<(&PathBuf, PathBuf)> = None;
    let mut compiled: Option<PathBuf> = None;
    for root in &roots {
        let Some(found) = find_module(root, target) else { continue };
        if found.is_dir() {
            if namespace.is_none() && dir_has_py(&found) {
                namespace = Some((root, found));
            }
        } else if found.file_name().is_some_and(|f| f == "__init__.py") {
            return Ok(Target {
                prefix: target.to_string(),
                package_dir: found.parent().map(Path::to_path_buf),
                file: None,
                root: root.clone(),
            });
        } else if found.extension().is_some_and(|x| x == "py") {
            let package = target.rsplit_once('.').map(|(p, _)| p.to_string()).unwrap_or_default();
            return Ok(Target {
                prefix: package.clone(),
                package_dir: None,
                file: Some((target.to_string(), found, package)),
                root: root.clone(),
            });
        } else {
            compiled.get_or_insert(found);
        }
    }
    if let Some((root, dir)) = namespace {
        return Ok(Target {
            prefix: target.to_string(),
            package_dir: Some(dir),
            file: None,
            root: root.clone(),
        });
    }
    if let Some(p) = compiled {
        return Err(format!("'{target}' is a compiled module with no Python source: {}", p.display()));
    }
    Err(not_found(target, &roots, env))
}

/// Explain a failed lookup: where we looked, or which part does not exist.
fn not_found(target: &str, roots: &[PathBuf], env: &PyEnv) -> String {
    let mut parent = target;
    while let Some((p, _)) = parent.rsplit_once('.') {
        let rest = &target[p.len() + 1..];
        let missing = top_of(rest);
        parent = p;
        let Some(found) = roots.iter().find_map(|r| find_module(r, p)) else { continue };
        let dir = if found.is_dir() { Some(found.as_path()) } else { found.parent() };
        let mut msg = format!("package '{p}' has no submodule '{missing}'");
        let is_package = found.is_dir() || found.file_name().is_some_and(|f| f == "__init__.py");
        if let (true, Some(dir)) = (is_package, dir) {
            msg.push_str(&format!(" (looked in {})", dir.display()));
            let close = similar_modules(dir, missing);
            if !close.is_empty() {
                let names: Vec<String> = close.iter().map(|c| format!("{p}.{c}")).collect();
                msg.push_str(&format!("; did you mean {}?", names.join(" or ")));
            }
        }
        return msg;
    }
    match &env.prefix {
        Some(p) => format!("cannot find package or module '{target}' here or in {}", p.display()),
        None => format!(
            "cannot find package or module '{target}' (no virtual environment is active; \
             activate one or set PYTHONPATH)"
        ),
    }
}

/// Submodules of `dir` whose names resemble `name`, best first.
fn similar_modules(dir: &Path, name: &str) -> Vec<String> {
    let Ok(rd) = fs::read_dir(dir) else { return Vec::new() };
    let mut scored: Vec<(usize, String)> = Vec::new();
    for e in rd.flatten() {
        let file = e.file_name();
        let Some(file) = file.to_str() else { continue };
        let is_dir = e.path().is_dir();
        let Some(stem) = (if is_dir { Some(file) } else { file.strip_suffix(".py") }) else { continue };
        if !is_identifier(stem) || stem.starts_with("__") || (is_dir && !dir_has_py(&e.path())) {
            continue;
        }
        let shared = stem.chars().zip(name.chars()).take_while(|(a, b)| a == b).count();
        let dist = edit_distance(stem, name);
        if dist <= 2.min(name.len() / 2) || shared >= 2 {
            scored.push((dist, stem.to_string()));
        }
    }
    scored.sort();
    scored.dedup();
    scored.into_iter().take(3).map(|(_, n)| n).collect()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let subst = diag + usize::from(ca != *cb);
            diag = row[j + 1];
            row[j + 1] = subst.min(diag + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}

fn dir_has_py(dir: &Path) -> bool {
    let Ok(mut rd) = fs::read_dir(dir) else { return false };
    rd.any(|e| {
        e.ok().is_some_and(|e| {
            let p = e.path();
            p.extension().is_some_and(|x| x == "py") || (p.is_dir() && dir_has_py(&p))
        })
    })
}

fn target_from_dir(dir: &Path) -> Result<Target, String> {
    let dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("bad directory name: {}", dir.display()))?
        .to_string();

    // A regular package (or a member of one): walk up through `__init__.py`
    // parents to get the full dotted name.
    if dir.join("__init__.py").is_file() {
        let mut chain = vec![name];
        let mut root = dir.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| dir.clone());
        let mut cur = dir.clone();
        while let Some(parent) = cur.parent() {
            if parent.join("__init__.py").is_file() {
                if let Some(pname) = parent.file_name().and_then(|n| n.to_str()) {
                    chain.push(pname.to_string());
                }
                cur = parent.to_path_buf();
                root = cur.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| cur.clone());
            } else {
                root = cur.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| cur.clone());
                break;
            }
        }
        chain.reverse();
        return Ok(Target {
            prefix: chain.join("."),
            package_dir: Some(dir),
            file: None,
            root,
        });
    }

    // No `__init__.py`: either a namespace package (it has Python files
    // directly) or a plain container of packages (only subdirectories).
    let has_direct_py = fs::read_dir(&dir)
        .map(|rd| rd.flatten().any(|e| e.path().extension().is_some_and(|x| x == "py")))
        .unwrap_or(false);
    if has_direct_py {
        Ok(Target {
            prefix: name,
            package_dir: Some(dir.clone()),
            file: None,
            root: dir.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| dir.clone()),
        })
    } else {
        Ok(Target {
            prefix: String::new(),
            package_dir: Some(dir.clone()),
            file: None,
            root: dir,
        })
    }
}

fn target_from_file(path: &Path) -> Result<Target, String> {
    let path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("__main__");
    let is_init = stem == "__init__";

    // Collect the enclosing package chain.
    let mut chain: Vec<String> = Vec::new();
    let mut dir = path.parent().map(|p| p.to_path_buf());
    if is_init {
        // The file itself is the package: start from its directory.
        if let Some(n) = path.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) {
            chain.push(n.to_string());
        }
        dir = path.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf());
    }
    while let Some(d) = dir {
        if d.join("__init__.py").is_file() {
            if let Some(n) = d.file_name().and_then(|n| n.to_str()) {
                chain.push(n.to_string());
            }
            dir = d.parent().map(|p| p.to_path_buf());
        } else {
            break;
        }
    }
    chain.reverse();
    let package = chain.join(".");
    let name = if is_init {
        if package.is_empty() {
            stem.to_string()
        } else {
            package.clone()
        }
    } else if package.is_empty() {
        stem.to_string()
    } else {
        format!("{package}.{stem}")
    };
    let root = if package.is_empty() {
        path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
    } else {
        let mut r = path.parent().map(Path::to_path_buf).unwrap_or_default();
        for _ in chain {
            r = r.parent().map(|p| p.to_path_buf()).unwrap_or(r);
        }
        r
    };
    Ok(Target {
        prefix: package.clone(),
        package_dir: None,
        file: Some((name, path, package)),
        root,
    })
}

/// Package (anchor for relative imports) of a module file.
fn package_for(name: &str, path: &Path) -> String {
    if path.file_name().is_some_and(|f| f == "__init__.py") {
        name.to_string()
    } else {
        match name.rfind('.') {
            Some(i) => name[..i].to_string(),
            None => String::new(),
        }
    }
}

fn build_index(t: &Target, opts: &Options) -> Result<Index, String> {
    let mut index = Index {
        modules: FxHashMap::default(),
        namespaces: FxHashSet::default(),
        prefix: t.prefix.clone(),
        tops: FxHashSet::default(),
    };
    index_target(t, opts, &mut index)?;
    index.tops = index.modules.keys().chain(index.namespaces.iter()).map(|n| top_of(n).to_string()).collect();
    Ok(index)
}

fn index_target(t: &Target, opts: &Options, index: &mut Index) -> Result<(), String> {
    if let Some((name, path, _package)) = &t.file {
        // Index the enclosing package so other modules' imports resolve to it,
        // and register the target file under its own module name.
        let is_init = path.file_name().is_some_and(|f| f == "__init__.py");
        if is_init {
            if let Some(dir) = path.parent() {
                index.modules.insert(name.clone(), path.clone());
                walk_dir(dir, name, index, opts.include_tests);
            }
        } else {
            let dir = path.parent().unwrap().to_path_buf();
            if !t.prefix.is_empty() && dir.join("__init__.py").is_file() {
                index.modules.insert(t.prefix.clone(), dir.join("__init__.py"));
            }
            walk_dir(&dir, &t.prefix, index, opts.include_tests);
            index.modules.insert(name.clone(), path.clone());
        }
        return Ok(());
    }
    let Some(dir) = &t.package_dir else {
        return Err("no target directory".into());
    };
    if !t.prefix.is_empty() {
        let init = dir.join("__init__.py");
        if init.is_file() {
            index.modules.insert(t.prefix.clone(), init);
        } else {
            index.namespaces.insert(t.prefix.clone());
        }
    }
    walk_dir(dir, &t.prefix, index, opts.include_tests);
    Ok(())
}

fn walk_dir(dir: &Path, prefix: &str, index: &mut Index, include_tests: bool) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else { continue };
        if name.starts_with('.') || name == "__pycache__" || name == "node_modules" {
            continue;
        }
        let path = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        // Follow symlinks, except to a directory we are already inside.
        let (is_dir, is_file) = if ft.is_symlink() {
            let loops = || fs::canonicalize(&path).map_or(true, |real| {
                fs::canonicalize(dir).map_or(true, |d| d.starts_with(real))
            });
            (path.is_dir() && !loops(), path.is_file())
        } else {
            (ft.is_dir(), ft.is_file())
        };
        if is_dir && !include_tests && matches!(name, "test" | "tests") {
            continue;
        }
        let child = if prefix.is_empty() { name.to_string() } else { format!("{prefix}.{name}") };
        if is_dir {
            if !is_identifier(name) || path.join("pyvenv.cfg").is_file() {
                continue;
            }
            let init = path.join("__init__.py");
            if init.is_file() {
                index.modules.insert(child.clone(), init);
            } else {
                index.namespaces.insert(child.clone());
            }
            walk_dir(&path, &child, index, include_tests);
        } else if is_file {
            let Some(fname) = name.strip_suffix(".py") else { continue };
            if fname == "__init__" || !is_identifier(fname) {
                continue;
            }
            let module = if prefix.is_empty() { fname.to_string() } else { format!("{prefix}.{fname}") };
            index.modules.insert(module, path);
        }
    }
}

pub fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c == '_' || c.is_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c == '_' || c.is_alphanumeric())
}

pub fn is_excluded(name: &str, opts: &Options) -> bool {
    if opts.exclude_exact.iter().any(|x| x == name) {
        return true;
    }
    opts.exclude.iter().any(|pat| glob_match(pat, name))
}

/// Tiny glob matcher: `*` matches any run of characters, `?` one character.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = pi;
            mark = ti;
            pi += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[allow(clippy::too_many_arguments)]
fn resolve_imports(
    imports: &[Import],
    package: &str,
    index: &Index,
    search: &SearchEnv,
    stdlib: &FxHashSet<String>,
    opts: &Options,
    excluded: &dyn Fn(&str) -> bool,
) -> BTreeSet<String> {
    let mut out: BTreeSet<String> = BTreeSet::new();
    for imp in imports {
        if imp.kind == ImportKind::FromImport {
            let base = if imp.level > 0 {
                match relative_base(package, imp.level, &imp.module) {
                    Some(b) => b,
                    None => continue,
                }
            } else {
                imp.module.clone()
            };
            if base.is_empty() {
                continue;
            }
            if index.contains(&base) {
                add_local(&base, index, excluded, &mut out);
                for n in &imp.names {
                    if n == "*" {
                        continue;
                    }
                    let cand = format!("{base}.{n}");
                    if index.contains(&cand) {
                        add_local(&cand, index, excluded, &mut out);
                    }
                }
            } else if index.covers(&base) {
                // Inside the target, but no such module: ignore.
            } else {
                add_external(&base, stdlib, search, opts, excluded, &mut out);
                for n in &imp.names {
                    if n == "*" {
                        continue;
                    }
                    let cand = format!("{base}.{n}");
                    if external_exists(&cand, search, stdlib) {
                        add_external(&cand, stdlib, search, opts, excluded, &mut out);
                    }
                }
            }
        } else {
            let name = &imp.module;
            if name.is_empty() {
                continue;
            }
            if index.contains(name) {
                add_local(name, index, excluded, &mut out);
            } else if index.covers(name) {
                // Inside the target, but no such module: ignore.
            } else {
                add_external(name, stdlib, search, opts, excluded, &mut out);
            }
        }
    }
    out
}

fn external_exists(name: &str, search: &SearchEnv, stdlib: &FxHashSet<String>) -> bool {
    let top = name.split('.').next().unwrap_or(name);
    if stdlib.contains(top) {
        return search.stdlib_module_exists(name);
    }
    search.lookup(name).is_some()
}

pub fn relative_base(package: &str, level: u32, module: &str) -> Option<String> {
    let mut parts: Vec<&str> = if package.is_empty() { Vec::new() } else { package.split('.').collect() };
    let up = (level - 1) as usize;
    if up > parts.len() {
        return None;
    }
    parts.truncate(parts.len() - up);
    let mut base = parts.join(".");
    if !module.is_empty() {
        if base.is_empty() {
            base = module.to_string();
        } else {
            base.push('.');
            base.push_str(module);
        }
    }
    Some(base)
}

fn add_local(name: &str, index: &Index, excluded: &dyn Fn(&str) -> bool, out: &mut BTreeSet<String>) {
    if excluded(name) {
        return;
    }
    out.insert(name.to_string());
    // Existing ancestor packages are dependencies too.
    let mut end = name.len();
    while let Some(pos) = name[..end].rfind('.') {
        let parent = &name[..pos];
        if !excluded(parent) && index.contains(parent) {
            out.insert(parent.to_string());
        }
        end = pos;
    }
}

fn add_external(
    name: &str,
    stdlib: &FxHashSet<String>,
    search: &SearchEnv,
    opts: &Options,
    excluded: &dyn Fn(&str) -> bool,
    out: &mut BTreeSet<String>,
) {
    let top = name.split('.').next().unwrap_or(name);
    if top.is_empty() || excluded(name) {
        return;
    }
    if stdlib.contains(top) {
        if !opts.pylib {
            return;
        }
    } else if !search.has_top(top) && !opts.include_missing {
        return;
    }
    out.insert(name.to_string());
    // Ancestor package node.
    if name != top && !excluded(top) && (stdlib.contains(top) || search.has_top(top)) {
        out.insert(top.to_string());
    }
}

fn ensure_node(
    nodes: &mut FxHashMap<String, Node>,
    target: &str,
    index: &Index,
    search: &SearchEnv,
    stdlib: &FxHashSet<String>,
) {
    if nodes.contains_key(target) {
        return;
    }
    let node = if let Some(path) = index.modules.get(target) {
        local_node(target, path)
    } else if index.namespaces.contains(target) {
        Node { namespace: true, ..local_node(target, Path::new("")) }
    } else {
        let top = target.split('.').next().unwrap_or(target);
        let is_std = stdlib.contains(top);
        let path = if is_std { None } else { search.lookup(target) };
        let missing = !is_std && path.is_none() && !search.has_top(top);
        Node {
            external: true,
            stdlib: is_std,
            missing,
            ..local_node(target, Path::new(""))
        }
        .with_path(path)
    };
    nodes.insert(target.to_string(), node);
}

impl Node {
    fn with_path(mut self, path: Option<PathBuf>) -> Node {
        // Only use a file path for external nodes, not a bare directory.
        self.path = path.filter(|p| p.is_file());
        self
    }
}

/// Scan a Python source string and return its imports.
pub fn scan_source(src: &str) -> Vec<Import> {
    parser::scan(src.as_bytes())
}

/// Scan a Python file and return its imports.
pub fn scan_file(path: &Path) -> std::io::Result<Vec<Import>> {
    let src = fs::read(path)?;
    Ok(parser::scan(&src))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs() {
        assert!(glob_match("foo.*", "foo.bar"));
        assert!(!glob_match("foo.*", "foo"));
        assert!(glob_match("*tests*", "pkg.tests.util"));
        assert!(glob_match("a?c", "abc"));
    }

    #[test]
    fn relative_bases() {
        assert_eq!(relative_base("a.b", 1, "").unwrap(), "a.b");
        assert_eq!(relative_base("a.b", 2, "").unwrap(), "a");
        assert_eq!(relative_base("a.b", 1, "c").unwrap(), "a.b.c");
        assert_eq!(relative_base("a.b", 2, "c.d").unwrap(), "a.c.d");
        assert_eq!(relative_base("a", 2, "").unwrap(), "");
        assert!(relative_base("a", 3, "").is_none());
        assert!(relative_base("", 1, "").unwrap().is_empty());
    }
}
