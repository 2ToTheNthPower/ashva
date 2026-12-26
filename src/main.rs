//! `ashva` command line interface — a standalone native binary.

use ashva::resolve::{build_graph, Options};
use ashva::summary::summarize;
use std::io::Write;

const HELP: &str = "\
ashva — what does a Python package depend on, and how heavily?

USAGE:
    ashva <TARGET>                what does TARGET depend on?
    ashva <TARGET> <DEPENDENCY>   what does it use from DEPENDENCY, and where?

    TARGET is a dotted module name, a directory, or a Python file. Names are
    looked up in the current directory, $PYTHONPATH, then the activated venv.

OPTIONS:
    -x, --exclude <GLOB>   Leave out matching modules (repeatable)
        --tests            Include test/ and tests/ directories
        --stdlib           Include the standard library
    -f, --format <FMT>     Print the module graph instead: json, tree, dot,
                           mermaid, svg, edges, cycles
        --depth <N>        Shorten names in the graph to N dotted parts
    -h, --help
    -V, --version

COLUMNS:
    calls     direct calls, such as tune.run(...) or Tuner(...)
    uses      all references in code, calls included
    imports   import statements
    files     files that import or use it
    Method calls on objects are not traced back to the package they came from.

EXAMPLES:
    ashva ray.rllib
    ashva ray.rllib ray.tune
    ashva ray.rllib -x '*.examples*' | grep ray
    ashva mypkg -f svg --depth 2 > deps.svg
";

fn main() {
    let code = match run() {
        Ok(text) => {
            // A closed pipe (`ashva ... | head`) is not an error.
            let _ = std::io::stdout().lock().write_all(text.as_bytes());
            0
        }
        Err((code, msg)) => {
            eprintln!("ashva: {msg}");
            code
        }
    };
    std::process::exit(code);
}

fn run() -> Result<String, (i32, String)> {
    let mut args = std::env::args().skip(1);
    let usage = |msg: String| (2, msg);
    let fail = |msg: String| (1, msg);

    let mut names: Vec<String> = Vec::new();
    let mut format: Option<String> = None;
    let mut depth: Option<usize> = None;
    let mut opts = Options::default();

    while let Some(arg) = args.next() {
        if !arg.starts_with('-') {
            names.push(arg);
            continue;
        }
        // Accept both `--opt value` and `--opt=value`.
        let (flag, inline) = match arg.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (arg, None),
        };
        let has_inline = inline.is_some();
        let mut took_value = false;
        let mut value = || {
            took_value = true;
            inline.clone().or_else(|| args.next()).ok_or_else(|| usage(format!("{flag} needs a value")))
        };
        match flag.as_str() {
            "-h" | "--help" => return Ok(HELP.to_string()),
            "-V" | "--version" => return Ok(concat!("ashva ", env!("CARGO_PKG_VERSION"), "\n").to_string()),
            "-f" | "--format" => format = Some(value()?),
            "-x" | "--exclude" => opts.exclude.push(value()?),
            "--tests" => opts.include_tests = true,
            "--stdlib" => opts.pylib = true,
            "--depth" => {
                let v = value()?;
                let n = v.parse().ok().filter(|n| *n > 0);
                depth = Some(n.ok_or_else(|| usage(format!("--depth needs a positive number, got '{v}'")))?);
            }
            _ => return Err(usage(format!("unknown option '{flag}' (try --help)"))),
        }
        if has_inline && !took_value {
            return Err(usage(format!("{flag} does not take a value")));
        }
    }

    let (target, dependency) = match names.as_slice() {
        [] => return Err(usage("which package? (try --help)".into())),
        [target] => (target, None),
        [target, dependency] => (target, Some(dependency)),
        [_, _, extra, ..] => return Err(usage(format!("unexpected argument '{extra}'"))),
    };

    if let Some(format) = format {
        if dependency.is_some() {
            return Err(usage("--format takes a single TARGET".into()));
        }
        opts.include_missing = true;
        let mut graph = build_graph(target, &opts).map_err(fail)?;
        if let Some(depth) = depth {
            graph = graph.collapse(depth);
        }
        return graph.render(&format, false, false).map_err(usage);
    }
    if depth.is_some() {
        return Err(usage("--depth needs --format".into()));
    }
    let summary = summarize(target, &opts).map_err(fail)?;
    match dependency {
        Some(dep) => summary.detail(dep).map_err(fail),
        None => Ok(summary.to_text()),
    }
}
