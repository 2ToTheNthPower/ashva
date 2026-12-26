//! "What does this package depend on, and how heavily?"
//!
//! Every file of the target is scanned once for imports and for references to
//! the names those imports bind. References are then grouped by dependency:
//! siblings within the same top-level package (`ray.tune`, `ray.util`, ... for
//! the target `ray.rllib`) and third-party packages.
//!
//! Counts are syntactic. `tune.run(...)` is a call to `ray.tune`; a method
//! call on an object that came from there is not, as that needs type inference.

use crate::parser::{self, ImportKind};
use crate::resolve::{self, relative_base, top_of, Options, Scope};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Section {
    /// Same top-level package as the target.
    Within,
    ThirdParty,
    Stdlib,
}

impl Section {
    pub fn as_str(self) -> &'static str {
        match self {
            Section::Within => "within",
            Section::ThirdParty => "third-party",
            Section::Stdlib => "stdlib",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counts {
    /// Files that import or reference it.
    pub files: usize,
    /// Import statements.
    pub imports: usize,
    /// References in code, calls included, import statements excluded.
    pub uses: usize,
    /// References that are called directly (`x(...)`, `x.y(...)`).
    pub calls: usize,
}

#[derive(Debug, Clone)]
pub struct Dep {
    pub name: String,
    pub section: Section,
    pub installed: bool,
    pub counts: Counts,
}

pub struct Summary {
    pub target: String,
    pub files: usize,
    /// Ordered by section, then most called first.
    pub deps: Vec<Dep>,
    scope: Scope,
    /// Per-file facts, kept for [`Summary::detail`].
    scans: Vec<FileScan>,
    /// Names known to be modules because something is imported from them.
    known: FxHashSet<String>,
}

#[derive(Debug, Clone)]
struct FileScan {
    module: String,
    /// Imported module or `module.name`, per import statement.
    imports: Vec<Imported>,
    /// Dotted reference -> (uses, calls).
    refs: Vec<(String, (usize, usize))>,
}

#[derive(Debug, Clone)]
struct Imported {
    module: String,
    names: Vec<String>,
}

pub fn summarize(target: &str, opts: &Options) -> Result<Summary, String> {
    let scope = Scope::open(target, opts)?;
    let me = scope.target_name();

    let mut scans: Vec<FileScan> = scope
        .files(opts)
        .into_par_iter()
        .map(|(module, path, package)| {
            let src = std::fs::read(&path).unwrap_or_default();
            scan_one(module, &package, &src, &|name| scope.is_own(name))
        })
        .collect();
    scans.sort_by(|a, b| a.module.cmp(&b.module));

    // Anything imported *from* is a module, even when it is not on disk
    // (generated or optional code).
    let mut known: FxHashSet<String> = FxHashSet::default();
    for imp in scans.iter().flat_map(|s| &s.imports) {
        let mut m = imp.module.as_str();
        while known.insert(m.to_string()) {
            match m.rsplit_once('.') {
                Some((p, _)) => m = p,
                None => break,
            }
        }
    }

    let target = if me.is_empty() { target.to_string() } else { me.clone() };
    let mut summary = Summary { target, files: scans.len(), deps: Vec::new(), scope, scans, known };
    let scope = &summary.scope;
    let mut deps: Vec<Dep> = summary
        .rows(None)
        .into_iter()
        .filter(|(name, _)| !resolve::is_excluded(name, opts))
        .filter(|(name, _)| opts.only.is_empty() || opts.only.iter().any(|p| name.starts_with(p.as_str())))
        .map(|(name, counts)| {
            let section = if !me.is_empty() && top_of(&name) == top_of(&me) {
                Section::Within
            } else if scope.is_stdlib(&name) {
                Section::Stdlib
            } else {
                Section::ThirdParty
            };
            let installed = section != Section::ThirdParty || scope.is_installed(&name);
            Dep { name, section, installed, counts }
        })
        .filter(|d| opts.pylib || d.section != Section::Stdlib)
        .collect();
    deps.sort_by_key(|d| d.section);
    summary.deps = deps;
    Ok(summary)
}

/// Scan one file. `own` tells which modules belong to the target itself.
fn scan_one(module: String, package: &str, src: &[u8], own: &dyn Fn(&str) -> bool) -> FileScan {
    let resolve = |level: u32, module: &str| {
        if level == 0 {
            Some(module.to_string())
        } else {
            relative_base(package, level, module)
        }
    };
    let (imports, refs) = parser::scan_usage(src, |imp| {
        let Some(base) = resolve(imp.level, &imp.module) else { return Vec::new() };
        let mut out = Vec::new();
        if imp.kind == ImportKind::Import {
            match &imp.aliases[0] {
                Some(alias) => out.push((alias.clone(), base)),
                // `import a.b` binds `a`.
                None => out.push((top_of(&base).to_string(), top_of(&base).to_string())),
            }
        } else {
            for (name, alias) in imp.names.iter().zip(&imp.aliases) {
                let full = format!("{base}.{name}");
                out.push((alias.clone().unwrap_or_else(|| name.clone()), full));
            }
        }
        out
    });
    let imports = imports
        .into_iter()
        .filter_map(|imp| {
            let base = resolve(imp.level, &imp.module).filter(|b| !b.is_empty() && !own(b))?;
            let from = !imp.names.is_empty();
            let names: Vec<String> =
                imp.names.into_iter().filter(|n| !own(&format!("{base}.{n}"))).collect();
            // `from ray import rllib` inside rllib is not an outside import.
            (!from || !names.is_empty()).then_some(Imported { module: base, names })
        })
        .collect();
    let refs = refs.into_iter().filter(|(name, _)| !own(name)).collect();
    FileScan { module, imports, refs }
}

/// Number of leading dotted parts `a` and `b` have in common.
fn shared_prefix(a: &str, b: &str) -> usize {
    a.split('.').zip(b.split('.')).take_while(|(x, y)| x == y).count()
}

fn first_parts(name: &str, n: usize) -> &str {
    match name.match_indices('.').nth(n.max(1) - 1) {
        Some((i, _)) => &name[..i],
        None => name,
    }
}

fn under(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix).is_some_and(|r| r.is_empty() || r.starts_with('.'))
}

impl Summary {
    /// Counts per dependency, most called first. Rows are the children of the
    /// deepest package shared with the target, or of `parent` if given.
    fn rows(&self, parent: Option<&str>) -> Vec<(String, Counts)> {
        let me = self.scope.target_name();
        let mut cache: FxHashMap<String, bool> = FxHashMap::default();
        let mut group = |name: &str| -> String {
            let shared = match parent {
                Some(p) if under(name, p) => p.split('.').count(),
                _ => shared_prefix(name, &me),
            };
            if shared == 0 {
                // `google.auth`, not `google`, for namespace packages.
                let parts = if self.scope.is_namespace_top(top_of(name)) { 2 } else { 1 };
                return first_parts(name, parts).to_string();
            }
            let child = first_parts(name, shared + 1);
            let is_module = self.known.contains(child)
                || *cache.entry(child.to_string()).or_insert_with(|| self.scope.module_exists(child));
            if is_module { child } else { first_parts(name, shared) }.to_string()
        };

        let mut totals: BTreeMap<String, Counts> = BTreeMap::new();
        for scan in &self.scans {
            let mut here: BTreeMap<String, Counts> = BTreeMap::new();
            for imp in &scan.imports {
                // One statement counts once per dependency it pulls in.
                let mut groups: Vec<String> = if imp.names.is_empty() {
                    vec![group(&imp.module)]
                } else {
                    imp.names.iter().map(|n| group(&format!("{}.{n}", imp.module))).collect()
                };
                groups.sort();
                groups.dedup();
                for g in groups {
                    here.entry(g).or_default().imports += 1;
                }
            }
            for (name, (uses, calls)) in &scan.refs {
                let c = here.entry(group(name)).or_default();
                c.uses += uses;
                c.calls += calls;
            }
            for (g, c) in here {
                let t = totals.entry(g).or_default();
                t.files += 1;
                t.imports += c.imports;
                t.uses += c.uses;
                t.calls += c.calls;
            }
        }
        let mut rows: Vec<(String, Counts)> = totals.into_iter().collect();
        most_called_first(&mut rows);
        rows
    }

    /// The default CLI report.
    pub fn to_text(&self) -> String {
        let mut out = format!("{} ({})\n", self.target, plural(self.files, "file"));
        if self.deps.is_empty() {
            out.push_str("\nno dependencies outside itself\n");
            return out;
        }
        for section in [Section::Within, Section::ThirdParty, Section::Stdlib] {
            let deps: Vec<&Dep> = self.deps.iter().filter(|d| d.section == section).collect();
            if deps.is_empty() {
                continue;
            }
            let title = match section {
                Section::Within => format!("within {}", top_of(&self.target)),
                Section::ThirdParty => "third-party".to_string(),
                Section::Stdlib => "standard library".to_string(),
            };
            let rows: Vec<(String, Counts)> = deps
                .iter()
                .map(|d| {
                    let note = if !d.installed {
                        " (not installed)"
                    } else if under(&self.target, &d.name) {
                        " (itself)"
                    } else {
                        ""
                    };
                    (format!("{}{note}", d.name), d.counts.clone())
                })
                .collect();
            out.push('\n');
            table(&title, &["calls", "uses", "imports", "files"], &rows, &mut out);
        }
        out
    }

    /// What is used from `dep`: its submodules, its symbols, and by whom.
    pub fn detail(&self, dep: &str) -> Result<String, String> {
        if self.scope.is_own(dep) {
            return Err(format!("'{dep}' is part of {}, not a dependency of it", self.target));
        }
        let mut symbols: BTreeMap<&str, Counts> = BTreeMap::new();
        let mut modules: Vec<(String, Counts)> = Vec::new();
        for scan in &self.scans {
            let mut m = Counts::default();
            for imp in &scan.imports {
                let hit = under(&imp.module, dep)
                    || imp.names.iter().any(|n| under(&format!("{}.{n}", imp.module), dep));
                m.imports += usize::from(hit);
            }
            for (name, (uses, calls)) in scan.refs.iter().filter(|(n, _)| under(n, dep)) {
                let s = symbols.entry(name).or_default();
                s.files += 1;
                s.uses += uses;
                s.calls += calls;
                m.uses += uses;
                m.calls += calls;
            }
            if m != Counts::default() {
                modules.push((scan.module.clone(), m));
            }
        }
        if modules.is_empty() {
            return Err(format!("{} does not use '{dep}'", self.target));
        }
        let mut symbols: Vec<(String, Counts)> =
            symbols.into_iter().map(|(n, c)| (n.to_string(), c)).collect();
        most_called_first(&mut symbols);
        most_called_first(&mut modules);
        let mut out = format!("{} -> {dep}\n", self.target);
        let mut parts = self.rows(Some(dep));
        parts.retain(|(name, _)| under(name, dep));
        if parts.len() > 1 {
            for (name, _) in &mut parts {
                if name == dep {
                    name.push_str(" (itself)");
                }
            }
            out.push('\n');
            table("module", &["calls", "uses", "imports", "files"], &parts, &mut out);
        }
        if !symbols.is_empty() {
            out.push('\n');
            table("symbol", &["calls", "uses", "files"], &symbols, &mut out);
        }
        out.push('\n');
        table("used by", &["calls", "uses", "imports"], &modules, &mut out);
        Ok(out)
    }
}

fn most_called_first(rows: &mut [(String, Counts)]) {
    rows.sort_by(|(an, a), (bn, b)| {
        (b.calls, b.uses, b.imports).cmp(&(a.calls, a.uses, a.imports)).then_with(|| an.cmp(bn))
    });
}

fn plural(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

fn table(title: &str, columns: &[&str], rows: &[(String, Counts)], out: &mut String) {
    let width = rows.iter().map(|(n, _)| n.chars().count()).chain([title.len()]).max().unwrap_or(0);
    out.push_str(&format!("{title:<width$}"));
    for c in columns {
        out.push_str(&format!("  {c:>7}"));
    }
    out.push('\n');
    for (name, c) in rows {
        out.push_str(&format!("{name:<width$}"));
        for col in columns {
            let v = match *col {
                "calls" => c.calls,
                "uses" => c.uses,
                "imports" => c.imports,
                _ => c.files,
            };
            out.push_str(&format!("  {v:>7}"));
        }
        out.push('\n');
    }
}
