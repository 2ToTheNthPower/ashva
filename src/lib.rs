//! ashva: an extremely fast Python import dependency graph generator.
//!
//! The crate has three layers:
//!
//! * [`parser`] — a hand-written Python tokenizer that streams a source file
//!   and emits its imports. It never builds an AST and never executes code.
//! * [`graph`] — resolves the discovered imports against the local package
//!   tree (and optionally `sys.path`) and builds the dependency graph:
//!   bacon distances, cycle detection, topological order, dot/SVG output.
//! * [`python`] (behind the `python` feature) — PyO3 bindings.

pub mod env;
pub mod graph;
#[cfg(feature = "python")]
pub mod python;
pub mod parser;
pub mod pydata;
pub mod resolve;
pub mod summary;

pub use graph::{Graph, Node};
pub use parser::{Import, ImportKind};
