//! A streaming Python import scanner.
//!
//! The scanner tokenizes Python source just well enough to understand import
//! statements. It skips strings, triple-quoted strings, comments, line
//! continuations and bracketed expressions, so imported names inside literals
//! or comments are never mistaken for real imports. Nothing is compiled or
//! executed.

use rustc_hash::FxHashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportKind {
    /// `import a.b as c`
    Import,
    /// `from ..a import b` (`level` = number of leading dots)
    FromImport,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Import {
    pub kind: ImportKind,
    /// For `Import`: the dotted module name (`a.b`).
    /// For `FromImport`: the dotted name after the dots, possibly empty.
    pub module: String,
    /// Leading dots for relative imports (`from .. import x` -> 2).
    pub level: u32,
    /// Names imported by a `from` import (`from a import b, c as d` -> [b, c]).
    /// Empty for plain `import` statements.
    pub names: Vec<String>,
    /// `as` names: parallel to `names`, or a single entry for `Import`.
    pub aliases: Vec<Option<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tok {
    Name,
    Dot,
    Comma,
    Semi,
    Colon,
    LParen,
    RParen,
    Newline,
    Other,
    Eof,
}

struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    tok: Tok,
    start: usize,
    end: usize,
    depth: i32,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a [u8]) -> Self {
        let mut l = Lexer {
            src,
            pos: 0,
            tok: Tok::Other,
            start: 0,
            end: 0,
            depth: 0,
        };
        l.bump();
        l
    }

    #[inline]
    fn text(&self) -> &'a str {
        // Identifiers in files that are not UTF-8 cannot be decoded; they never
        // match a keyword or module, so an empty name is fine.
        std::str::from_utf8(&self.src[self.start..self.end]).unwrap_or("")
    }

    /// Advance past the next character (used for non-ASCII identifiers).
    #[inline]
    fn char_end(&self, pos: usize) -> usize {
        let b = self.src[pos];
        let len = if b < 0x80 {
            1
        } else if b < 0xE0 {
            2
        } else if b < 0xF0 {
            3
        } else {
            4
        };
        (pos + len).min(self.src.len())
    }

    /// Skip a bare string body (quote already consumed). Returns after the
    /// closing quote. `triple` selects `'''` / `"""`.
    fn skip_plain_string(&mut self, quote: u8, triple: bool) {
        loop {
            let Some(rel) = memchr::memchr2(quote, b'\\', &self.src[self.pos..]) else {
                self.pos = self.src.len();
                return;
            };
            let i = self.pos + rel;
            if self.src[i] == b'\\' {
                self.pos = (i + 2).min(self.src.len());
                continue;
            }
            if triple {
                if self.src.get(i + 1) == Some(&quote) && self.src.get(i + 2) == Some(&quote) {
                    self.pos = i + 3;
                    return;
                }
                self.pos = i + 1;
                continue;
            }
            self.pos = i + 1;
            return;
        }
    }

    /// Skip an f-string body (opening quote already consumed), including
    /// `{expr}` replacement fields and `{{`/`}}` escapes.
    fn skip_fstring(&mut self, quote: u8, triple: bool) {
        while let Some(&b) = self.src.get(self.pos) {
            let next = self.src.get(self.pos + 1).copied();
            match b {
                // `\{` (raw strings) still opens a replacement field.
                b'\\' if next != Some(b'{') => self.pos = (self.pos + 2).min(self.src.len()),
                b'{' | b'}' if next == Some(b) => self.pos += 2,
                b'{' => {
                    self.pos += 1;
                    self.skip_field(quote, triple);
                }
                _ if b == quote => {
                    if !triple {
                        self.pos += 1;
                        return;
                    }
                    if self.src[self.pos..].starts_with(&[quote; 3]) {
                        self.pos += 3;
                        return;
                    }
                    self.pos += 1;
                }
                _ => self.pos += 1,
            }
        }
    }

    /// Skip a replacement field (`{` already consumed) of an f-string that is
    /// delimited by `quote`.
    fn skip_field(&mut self, quote: u8, triple: bool) {
        let mut brackets = 0u32;
        while let Some(&b) = self.src.get(self.pos) {
            match b {
                b'}' if brackets == 0 => {
                    self.pos += 1;
                    return;
                }
                b':' if brackets == 0 => {
                    // Format spec: literal text (`:#x`, `:'>10`) that may hold
                    // nested fields.
                    self.pos += 1;
                    while let Some(&c) = self.src.get(self.pos) {
                        match c {
                            b'{' => {
                                self.pos += 1;
                                self.skip_field(quote, triple);
                            }
                            b'}' => {
                                self.pos += 1;
                                return;
                            }
                            // Malformed: let the caller see the closing quote.
                            _ if c == quote && !triple => return,
                            _ => self.pos += 1,
                        }
                    }
                }
                b'(' | b'[' | b'{' => {
                    brackets += 1;
                    self.pos += 1;
                }
                b')' | b']' | b'}' => {
                    brackets = brackets.saturating_sub(1);
                    self.pos += 1;
                }
                b'\'' | b'"' => {
                    let t = self.src[self.pos..].starts_with(&[b; 3]);
                    self.pos += if t { 3 } else { 1 };
                    self.skip_nested(b, t);
                }
                b'#' => {
                    // Python 3.12+ allows comments inside replacement fields.
                    while self.src.get(self.pos).is_some_and(|&c| c != b'\n') {
                        self.pos += 1;
                    }
                }
                _ => self.pos += 1,
            }
        }
    }

    fn skip_nested(&mut self, quote: u8, triple: bool) {
        loop {
            if self.pos >= self.src.len() {
                return;
            }
            let b = self.src[self.pos];
            if b == b'\\' {
                self.pos = (self.pos + 2).min(self.src.len());
            } else if b == quote {
                if triple {
                    if self.src.get(self.pos + 1) == Some(&quote)
                        && self.src.get(self.pos + 2) == Some(&quote)
                    {
                        self.pos += 3;
                        return;
                    }
                    self.pos += 1;
                } else {
                    self.pos += 1;
                    return;
                }
            } else {
                self.pos += 1;
            }
        }
    }

    /// Find the end of a string prefix at `pos` (e.g. `rb`, `f`, `u`),
    /// returning `(prefix_len, is_fstring)`. Zero if not a prefix.
    #[inline]
    fn string_prefix(&self, pos: usize) -> (usize, bool) {
        let mut i = pos;
        let mut is_f = false;
        while i < self.src.len() && i - pos < 2 {
            match self.src[i] {
                b'r' | b'R' | b'b' | b'B' | b'u' | b'U' => i += 1,
                // t-strings (3.14) have the same structure as f-strings.
                b'f' | b'F' | b't' | b'T' => {
                    is_f = true;
                    i += 1;
                }
                _ => break,
            }
        }
        if i > pos && matches!(self.src.get(i), Some(b'\'') | Some(b'"')) {
            (i - pos, is_f)
        } else {
            (0, false)
        }
    }

    /// Advance to the next token.
    fn bump(&mut self) {
        loop {
            // Skip trivia: whitespace, comments, continuations, and newlines
            // inside brackets.
            loop {
                match self.src.get(self.pos) {
                    Some(b' ') | Some(b'\t') | Some(b'\r') | Some(b'\x0c') => self.pos += 1,
                    Some(b'\\') => {
                        // Escaped newline continues the logical line.
                        if self.src.get(self.pos + 1) == Some(&b'\n') {
                            self.pos += 2;
                        } else if self.src.get(self.pos + 1) == Some(&b'\r')
                            && self.src.get(self.pos + 2) == Some(&b'\n')
                        {
                            self.pos += 3;
                        } else {
                            self.pos += 1;
                        }
                    }
                    Some(b'#') => match memchr::memchr(b'\n', &self.src[self.pos..]) {
                        Some(rel) => self.pos += rel,
                        None => self.pos = self.src.len(),
                    },
                    Some(b'\n') => {
                        if self.depth > 0 {
                            self.pos += 1;
                        } else {
                            // End of a logical line.
                            self.start = self.pos;
                            self.pos += 1;
                            self.end = self.pos;
                            self.tok = Tok::Newline;
                            return;
                        }
                    }
                    _ => break,
                }
            }

            self.start = self.pos;
            let Some(&b) = self.src.get(self.pos) else {
                self.end = self.pos;
                self.tok = Tok::Eof;
                return;
            };

            // Identifier, keyword, or string with a prefix.
            if b.is_ascii_alphabetic() || b == b'_' || b >= 0x80 {
                if b.is_ascii_alphabetic() || b == b'_' {
                    let (plen, is_f) = self.string_prefix(self.pos);
                    if plen > 0 {
                        let qpos = self.pos + plen;
                        let q = self.src[qpos];
                        let triple = self.src.get(qpos + 1) == Some(&q)
                            && self.src.get(qpos + 2) == Some(&q);
                        self.pos = qpos + if triple { 3 } else { 1 };
                        if is_f {
                            self.skip_fstring(q, triple);
                        } else {
                            self.skip_plain_string(q, triple);
                        }
                        self.end = self.pos;
                        self.tok = Tok::Other;
                        return;
                    }
                }
                if b >= 0x80 {
                    self.pos = self.char_end(self.pos);
                } else {
                    self.pos += 1;
                }
                while let Some(&c) = self.src.get(self.pos) {
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        self.pos += 1;
                    } else if c >= 0x80 {
                        // Non-ASCII identifier character: accept if it is
                        // alphanumeric (approximation of XID_Continue).
                        let end = self.char_end(self.pos);
                        let ok = std::str::from_utf8(&self.src[self.pos..end])
                            .ok()
                            .and_then(|s| s.chars().next())
                            .is_some_and(|ch| ch.is_alphanumeric());
                        if ok {
                            self.pos = end;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                self.end = self.pos;
                self.tok = Tok::Name;
                return;
            }

            // Bare string literal.
            if b == b'\'' || b == b'"' {
                let triple = self.src.get(self.pos + 1) == Some(&b)
                    && self.src.get(self.pos + 2) == Some(&b);
                self.pos += if triple { 3 } else { 1 };
                self.skip_plain_string(b, triple);
                self.end = self.pos;
                self.tok = Tok::Other;
                return;
            }

            self.pos += 1;
            self.end = self.pos;
            self.tok = match b {
                b'.' => Tok::Dot,
                b',' => Tok::Comma,
                b';' => Tok::Semi,
                b':' => Tok::Colon,
                b'(' | b'[' | b'{' => {
                    self.depth += 1;
                    if b == b'(' {
                        Tok::LParen
                    } else {
                        Tok::Other
                    }
                }
                b')' | b']' | b'}' => {
                    self.depth = (self.depth - 1).max(0);
                    if b == b')' {
                        Tok::RParen
                    } else {
                        Tok::Other
                    }
                }
                _ => Tok::Other,
            };
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Import grammar
// ---------------------------------------------------------------------------

/// Receives what [`drive`] finds.
trait Sink {
    fn import(&mut self, import: Import);
    /// A name that is not an attribute, keyword import or definition. Returns
    /// true if it consumed tokens.
    fn name(&mut self, _lx: &mut Lexer) -> bool {
        false
    }
}

impl Sink for Vec<Import> {
    fn import(&mut self, import: Import) {
        self.push(import);
    }
}

/// Scan `src` and return every import statement in it, in source order.
pub fn scan(src: &[u8]) -> Vec<Import> {
    let mut out = Vec::new();
    drive(src, &mut out);
    out
}

/// Dotted reference -> (uses, calls).
pub type Refs = FxHashMap<String, (usize, usize)>;

/// Like [`scan`], but also count references to imported names. `bind` maps an
/// import to the `(local name, full dotted name)` pairs it introduces. Scoping
/// is per file: a function-level import is visible everywhere in it.
///
/// Optional packages loaded through a helper, `torch, nn = try_import_torch()`,
/// are recognised by the names in [`HELPER_NAMES`].
pub fn scan_usage(src: &[u8], bind: impl Fn(&Import) -> Vec<(String, String)>) -> (Vec<Import>, Refs) {
    /// First pass: names bound anywhere in the file.
    struct Bindings<'b, F> {
        bind: &'b F,
        bound: FxHashMap<String, String>,
    }
    impl<F: Fn(&Import) -> Vec<(String, String)>> Sink for Bindings<'_, F> {
        fn import(&mut self, import: Import) {
            self.bound.extend((self.bind)(&import));
        }
        fn name(&mut self, lx: &mut Lexer) -> bool {
            if lx.text().starts_with("try_import_") {
                for local in assigned_names(&lx.src[..lx.start]) {
                    let key = local.trim_start_matches('_');
                    if let Some((_, full)) = HELPER_NAMES.iter().find(|(n, _)| *n == key) {
                        self.bound.entry(local.to_string()).or_insert_with(|| full.to_string());
                    }
                }
            }
            false
        }
    }
    struct Usage<F> {
        bind: F,
        bound: FxHashMap<String, String>,
        imports: Vec<Import>,
        refs: Refs,
    }
    impl<F: Fn(&Import) -> Vec<(String, String)>> Sink for Usage<F> {
        fn import(&mut self, import: Import) {
            self.bound.extend((self.bind)(&import));
            self.imports.push(import);
        }
        fn name(&mut self, lx: &mut Lexer) -> bool {
            let Some(full) = self.bound.get(lx.text()) else { return false };
            let mut full = full.clone();
            lx.bump();
            // `name = ...` rebinds it or passes a keyword argument.
            if lx.src.get(lx.start) == Some(&b'=') && lx.src.get(lx.start + 1) != Some(&b'=') {
                return true;
            }
            if lx.tok == Tok::Comma && in_helper_assignment(&lx.src[lx.start..]) {
                return true;
            }
            while lx.tok == Tok::Dot {
                lx.bump();
                if lx.tok != Tok::Name {
                    break;
                }
                full.push('.');
                full.push_str(lx.text());
                lx.bump();
            }
            let entry = self.refs.entry(full).or_default();
            entry.0 += 1;
            entry.1 += usize::from(lx.tok == Tok::LParen);
            true
        }
    }
    let mut first = Bindings { bind: &bind, bound: FxHashMap::default() };
    drive(src, &mut first);
    let bound = first.bound;
    let mut sink = Usage { bind, bound, imports: Vec::new(), refs: Refs::default() };
    drive(src, &mut sink);
    (sink.imports, sink.refs)
}

/// Conventional local names for packages returned by `try_import_*()` helpers.
const HELPER_NAMES: &[(&str, &str)] = &[
    ("torch", "torch"),
    ("nn", "torch.nn"),
    ("tf", "tensorflow"),
    ("tf1", "tensorflow"),
    ("tfp", "tensorflow_probability"),
    ("jax", "jax"),
    ("flax", "flax"),
    ("msgpack", "msgpack"),
];

/// Names in `a, b = ` when that is how the last line of `before` reads.
fn assigned_names(before: &[u8]) -> Vec<&str> {
    let line = before.rsplit(|&b| b == b'\n').next().unwrap_or_default();
    let Some(names) = std::str::from_utf8(line).ok().and_then(|l| l.trim_end().strip_suffix('=')) else {
        return Vec::new();
    };
    let names: Vec<&str> = names.split(',').map(str::trim).collect();
    if names.iter().all(|n| crate::resolve::is_identifier(n)) { names } else { Vec::new() }
}

/// Does the current line go on to `= try_import_...`?
fn in_helper_assignment(rest: &[u8]) -> bool {
    let line = rest.split(|&b| b == b'\n').next().unwrap_or_default();
    line.split(|&b| b == b'=')
        .nth(1)
        .is_some_and(|rhs| rhs.trim_ascii_start().starts_with(b"try_import_"))
}

fn drive(src: &[u8], sink: &mut impl Sink) {
    // A byte order mark would otherwise glue itself to the first word.
    let mut lx = Lexer::new(src.strip_prefix(b"\xef\xbb\xbf").unwrap_or(src));
    let mut at_stmt_start = true;
    // After `.`, `def` or `class` a name is not a reference.
    let mut plain = true;

    loop {
        if lx.tok == Tok::Name {
            let word = lx.text();
            if at_stmt_start && (word == "import" || word == "from") {
                let is_from = word == "from";
                lx.bump();
                if is_from {
                    parse_from_stmt(&mut lx, sink);
                } else {
                    parse_import_stmt(&mut lx, sink);
                }
                at_stmt_start = false;
                plain = true;
                continue;
            }
            let defines = matches!(word, "def" | "class");
            if plain && !defines && sink.name(&mut lx) {
                at_stmt_start = false;
                continue;
            }
            plain = !defines;
        } else {
            plain = lx.tok != Tok::Dot;
        }
        match lx.tok {
            Tok::Eof => break,
            Tok::Newline | Tok::Semi | Tok::Colon => at_stmt_start = true,
            _ => at_stmt_start = false,
        }
        lx.bump();
    }
}

/// Parse an optional `as name`.
fn parse_alias(lx: &mut Lexer) -> Option<String> {
    if lx.tok != Tok::Name || lx.text() != "as" {
        return None;
    }
    lx.bump();
    if lx.tok != Tok::Name {
        return None;
    }
    let alias = lx.text().to_string();
    lx.bump();
    Some(alias)
}

/// Parse `a.b.c` (optionally followed by `.` tokens that continue the path).
fn parse_dotted(lx: &mut Lexer) -> String {
    let mut name = String::new();
    loop {
        if lx.tok != Tok::Name {
            break;
        }
        // Keywords can never be module names; in particular `from . import x`
        // has an empty module name and `import` is the next token.
        if matches!(lx.text(), "import" | "as") {
            break;
        }
        name.push_str(lx.text());
        lx.bump();
        if lx.tok == Tok::Dot {
            name.push('.');
            lx.bump();
            continue;
        }
        break;
    }
    name
}

/// `import a.b as c, d`
fn parse_import_stmt(lx: &mut Lexer, sink: &mut impl Sink) {
    loop {
        if lx.tok != Tok::Name {
            break;
        }
        let module = parse_dotted(lx);
        let alias = parse_alias(lx);
        sink.import(Import {
            kind: ImportKind::Import,
            module,
            level: 0,
            names: Vec::new(),
            aliases: vec![alias],
        });
        if lx.tok == Tok::Comma {
            lx.bump();
            continue;
        }
        break;
    }
}

/// `from ..mod import a as b, c`
fn parse_from_stmt(lx: &mut Lexer, sink: &mut impl Sink) {
    let mut level: u32 = 0;
    while lx.tok == Tok::Dot {
        level += 1;
        lx.bump();
    }
    let module = parse_dotted(lx);
    if lx.tok != Tok::Name || lx.text() != "import" {
        return;
    }
    lx.bump();

    let mut names = Vec::new();
    let mut aliases = Vec::new();
    let parenthesized = lx.tok == Tok::LParen;
    if parenthesized {
        lx.bump();
    }
    loop {
        if lx.tok == Tok::RParen {
            lx.bump();
            break;
        }
        if lx.tok != Tok::Name {
            break;
        }
        let name = lx.text();
        if name == "import" || name == "as" {
            break;
        }
        names.push(name.to_string());
        lx.bump();
        aliases.push(parse_alias(lx));
        if lx.tok == Tok::Comma {
            lx.bump();
            continue;
        }
        if parenthesized && lx.tok == Tok::RParen {
            lx.bump();
        }
        break;
    }

    sink.import(Import {
        kind: ImportKind::FromImport,
        module,
        level,
        names,
        aliases,
    });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn imp(s: &str) -> Vec<(ImportKind, String, u32, Vec<String>)> {
        scan(s.as_bytes())
            .into_iter()
            .map(|i| (i.kind, i.module, i.level, i.names))
            .collect()
    }

    #[test]
    fn plain_imports() {
        let r = imp("import os, sys as system\nimport a.b.c\n");
        assert_eq!(
            r,
            vec![
                (ImportKind::Import, "os".into(), 0, vec![]),
                (ImportKind::Import, "sys".into(), 0, vec![]),
                (ImportKind::Import, "a.b.c".into(), 0, vec![]),
            ]
        );
    }

    #[test]
    fn from_imports() {
        let r = imp("from . import a, b as c\nfrom ..pkg.mod import (x, y)\nfrom . import (\n  z,\n)\n");
        assert_eq!(
            r,
            vec![
                (ImportKind::FromImport, "".into(), 1, vec!["a".into(), "b".into()]),
                (ImportKind::FromImport, "pkg.mod".into(), 2, vec!["x".into(), "y".into()]),
                (ImportKind::FromImport, "".into(), 1, vec!["z".into()]),
            ]
        );
    }

    #[test]
    fn ignores_strings_and_comments() {
        let src = r#"
s = "import hidden"
t = 'from os import x'
u = """
import hidden2
"""
v = f"import {hidden3} from x"
w = rf"raw {1+2} import hidden4"
# import hidden5
"""import hidden6"""
x = {"k": "import hidden7"}
import real
"#;
        let r = imp(src);
        assert_eq!(r, vec![(ImportKind::Import, "real".into(), 0, vec![])]);
    }

    #[test]
    fn statement_boundaries() {
        let src = "x = 3; import a\nif x: import b\nfoo.import_thing\nobj.from_ = 1\ny = {'a': 1}\nimport c\n";
        let r = imp(src);
        assert_eq!(
            r,
            vec![
                (ImportKind::Import, "a".into(), 0, vec![]),
                (ImportKind::Import, "b".into(), 0, vec![]),
                (ImportKind::Import, "c".into(), 0, vec![]),
            ]
        );
    }

    #[test]
    fn continuation_and_brackets() {
        let src = "import \\\n  a.b\nfrom pkg import (\n  one,  # comment\n  two,\n)\nimport d\n";
        let r = imp(src);
        assert_eq!(
            r,
            vec![
                (ImportKind::Import, "a.b".into(), 0, vec![]),
                (ImportKind::FromImport, "pkg".into(), 0, vec!["one".into(), "two".into()]),
                (ImportKind::Import, "d".into(), 0, vec![]),
            ]
        );
    }

    #[test]
    fn unterminated_string_does_not_panic() {
        let _ = imp("x = '''abc\ndef");
        let _ = imp("x = 'abc");
        let _ = imp("f'{a");
        let _ = imp("import a\nx = \"");
    }

    #[test]
    fn fstring_fields() {
        // Each line once desynchronised the lexer and hid later imports.
        for line in [
            r#"x = f"{a//b}""#,
            r#"x = f"{n:#x}""#,
            r#"x = f"{s:'>10}""#,
            r#"x = f"{d["k"]:{w}}""#,
            r#"x = rf"\{d["k"]}""#,
            r#"x = t"{a}""#,
        ] {
            let r = imp(&format!("{line}\nimport real\n"));
            assert_eq!(r, vec![(ImportKind::Import, "real".into(), 0, vec![])], "{line}");
        }
    }

    #[test]
    fn byte_order_mark_and_latin1() {
        assert_eq!(imp("\u{feff}import a\n").len(), 1);
        assert_eq!(scan(b"# caf\xe9\n\xe9 = 1\nimport a\n").len(), 1);
    }

    #[test]
    fn counts_uses_and_calls() {
        let src = "\
import ray
from ray import tune as t
from ray.util import log_once
ray.get(x)
@ray.remote
def tune(): pass
class log_once(Base): pass
t.Tuner(a).fit()
if log_once('x') and obj.log_once(): f(t=1, log_once=log_once)
t == 3
";
        let (imports, refs) = scan_usage(src.as_bytes(), |i| match (&i.kind, i.names.first()) {
            (ImportKind::FromImport, Some(n)) => {
                vec![(i.aliases[0].clone().unwrap_or(n.clone()), format!("{}.{n}", i.module))]
            }
            _ => vec![(i.module.clone(), i.module.clone())],
        });
        assert_eq!(imports.len(), 3);
        assert_eq!(refs["ray.get"], (1, 1));
        assert_eq!(refs["ray.remote"], (1, 0));
        assert_eq!(refs["ray.tune.Tuner"], (1, 1));
        assert_eq!(refs["ray.tune"], (1, 0));
        assert_eq!(refs["ray.util.log_once"], (2, 1));
        assert_eq!(refs.len(), 5);
    }

    #[test]
    fn optional_import_helpers_and_late_imports() {
        let src = "torch, nn = try_import_torch()\nnn.Linear(1)\ntorch.zeros(1)\n\
                   def f(): late.go()\nimport late\n";
        let (_, refs) = scan_usage(src.as_bytes(), |i| vec![(i.module.clone(), i.module.clone())]);
        assert_eq!(refs["torch.nn.Linear"], (1, 1));
        assert_eq!(refs["torch.zeros"], (1, 1));
        assert_eq!(refs["late.go"], (1, 1));
        assert_eq!(refs.len(), 3);
    }

    #[test]
    fn nested_fstring() {
        let r = imp("x = f\"{ 'import fake' if a else b }\"\nimport real\n");
        assert_eq!(r, vec![(ImportKind::Import, "real".into(), 0, vec![])]);
    }
}
