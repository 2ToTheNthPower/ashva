//! Locating the Python environment whose packages should be searched.
//!
//! No interpreter is started: the layout is derived from environment
//! variables, `pyvenv.cfg` and `.pth` files.

use std::fs;
use std::path::{Path, PathBuf};

/// Import directories of a Python environment.
#[derive(Debug, Clone, Default)]
pub struct PyEnv {
    /// Environment root (for messages), when one was found.
    pub prefix: Option<PathBuf>,
    /// `site-packages` directories plus the paths their `.pth` files add.
    pub paths: Vec<PathBuf>,
    /// Standard library directory.
    pub stdlib: Option<PathBuf>,
}

impl PyEnv {
    /// Find the environment to search. An activated one always wins:
    ///
    /// 1. `$VIRTUAL_ENV`, 2. `$CONDA_PREFIX`,
    /// 3. the venv this executable is installed in,
    /// 4. `.venv` in the current directory or one of its parents.
    ///
    /// `$PYTHONPATH` entries come first, as they do in Python.
    pub fn discover() -> PyEnv {
        let mut env = PyEnv::locate();
        if let Some(extra) = std::env::var_os("PYTHONPATH") {
            let extra = std::env::split_paths(&extra).filter(|p| p.is_dir());
            env.paths = extra.chain(env.paths).collect();
        }
        env
    }

    fn locate() -> PyEnv {
        for var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
            if let Some(v) = std::env::var_os(var).filter(|v| !v.is_empty()) {
                return PyEnv::from_prefix(Path::new(&v));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(prefix) = exe.parent().and_then(Path::parent) {
                if prefix.join("pyvenv.cfg").is_file() {
                    return PyEnv::from_prefix(prefix);
                }
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for dir in cwd.ancestors() {
                let venv = dir.join(".venv");
                if venv.join("pyvenv.cfg").is_file() {
                    return PyEnv::from_prefix(&venv);
                }
            }
        }
        PyEnv::default()
    }

    /// Describe the environment rooted at `prefix`.
    pub fn from_prefix(prefix: &Path) -> PyEnv {
        let mut env = PyEnv { prefix: Some(prefix.to_path_buf()), ..PyEnv::default() };
        let mut sites = site_dirs(prefix);

        let cfg = fs::read_to_string(prefix.join("pyvenv.cfg")).unwrap_or_default();
        let get = |key: &str| {
            cfg.lines()
                .filter_map(|l| l.split_once('='))
                .find(|(k, _)| k.trim().eq_ignore_ascii_case(key))
                .map(|(_, v)| v.trim())
        };
        // `home` is the directory holding the base interpreter. Outside a venv
        // (conda) the prefix is its own base.
        let base = match get("home") {
            Some(home) if cfg!(windows) => PathBuf::from(home),
            Some(home) => Path::new(home).parent().unwrap_or(Path::new("/")).to_path_buf(),
            None => prefix.to_path_buf(),
        };
        let version_dir = sites
            .iter()
            .filter_map(|s| s.parent()?.file_name())
            .find(|n| n.to_string_lossy().starts_with("python"))
            .map(|n| n.to_os_string());
        env.stdlib = version_dir
            .map(|v| base.join("lib").join(v))
            .into_iter()
            .chain([base.join("Lib")])
            .find(|d| d.join("os.py").is_file());

        if get("include-system-site-packages").is_some_and(|v| v.eq_ignore_ascii_case("true")) {
            sites.extend(site_dirs(&base));
            sites.push(base.join("lib/python3/dist-packages"));
        }
        for site in sites {
            add_site(&site, &mut env.paths);
        }
        env
    }
}

fn site_dirs(prefix: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for lib in ["lib", "lib64"] {
        let Ok(rd) = fs::read_dir(prefix.join(lib)) else { continue };
        let mut dirs: Vec<PathBuf> = rd
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("python"))
            .map(|e| e.path().join("site-packages"))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        out.extend(dirs);
    }
    let windows = prefix.join("Lib").join("site-packages");
    if out.is_empty() && windows.is_dir() {
        out.push(windows);
    }
    out
}

/// Add `site` and the directories named by its `.pth` files (this is how
/// editable installs are linked into an environment).
fn add_site(site: &Path, out: &mut Vec<PathBuf>) {
    fn push(p: PathBuf, out: &mut Vec<PathBuf>) {
        // `lib64` is usually a symlink to `lib`: compare real paths.
        let p = fs::canonicalize(&p).unwrap_or(p);
        if p.is_dir() && !out.contains(&p) {
            out.push(p);
        }
    }
    push(site.to_path_buf(), out);
    let Ok(rd) = fs::read_dir(site) else { return };
    let mut pths: Vec<PathBuf> =
        rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "pth")).collect();
    pths.sort();
    for pth in pths {
        let Ok(text) = fs::read_to_string(&pth) else { continue };
        for line in text.lines().map(str::trim) {
            // `import ...` lines are code, which is never executed here.
            if line.is_empty()
                || line.starts_with('#')
                || line.starts_with("import ")
                || line.starts_with("import\t")
            {
                continue;
            }
            push(site.join(line), out);
        }
    }
}
