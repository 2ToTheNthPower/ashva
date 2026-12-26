//! The dependency graph and its renderers.

use crate::resolve::glob_match;
use rustc_hash::{FxHashMap, FxHashSet};

pub const MAIN: &str = "__main__";

#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    /// Source file, when the module is a local Python file.
    pub path: Option<std::path::PathBuf>,
    /// Modules this module imports (sorted, unique).
    pub imports: Vec<String>,
    /// Modules that import this module (sorted, unique).
    pub imported_by: Vec<String>,
    /// Hops from `__main__` (u64::MAX = unreachable).
    pub bacon: u64,
    /// True for third-party / unresolvable imports outside the target.
    pub external: bool,
    /// True for standard-library modules.
    pub stdlib: bool,
    /// True when the import is external and could not be found on the search
    /// paths (only meaningful when search paths were supplied).
    pub missing: bool,
    /// True for namespace packages (directories without `__init__.py`).
    pub namespace: bool,
}

impl Node {
    pub fn new(name: &str) -> Node {
        Node {
            name: name.to_string(),
            path: None,
            imports: Vec::new(),
            imported_by: Vec::new(),
            bacon: u64::MAX,
            external: false,
            stdlib: false,
            missing: false,
            namespace: false,
        }
    }

    /// Edge targets: imports, or importers when `reverse`.
    pub fn targets(&self, reverse: bool) -> &[String] {
        if reverse {
            &self.imported_by
        } else {
            &self.imports
        }
    }
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub nodes: FxHashMap<String, Node>,
    pub max_bacon: u64,
}

/// A strongly connected component with more than one node (or a self-loop).
#[derive(Debug, Clone)]
pub struct Cycle {
    pub members: Vec<String>,
    pub self_loop: bool,
}

impl Graph {
    /// BFS from `__main__` along import edges.
    pub fn compute_bacon(&mut self) {
        for n in self.nodes.values_mut() {
            n.bacon = u64::MAX;
        }
        if !self.nodes.contains_key(MAIN) {
            return;
        }
        let mut queue = std::collections::VecDeque::new();
        if let Some(m) = self.nodes.get_mut(MAIN) {
            m.bacon = 0;
        }
        queue.push_back(MAIN.to_string());
        while let Some(name) = queue.pop_front() {
            let d = self.nodes.get(&name).map(|n| n.bacon).unwrap_or(u64::MAX);
            let imports: Vec<String> = self
                .nodes
                .get(&name)
                .map(|n| n.imports.clone())
                .unwrap_or_default();
            for imp in imports {
                if let Some(n) = self.nodes.get_mut(&imp) {
                    if n.bacon > d + 1 {
                        n.bacon = d + 1;
                        queue.push_back(imp);
                    }
                }
            }
        }
    }

    /// Drop excluded nodes, nodes beyond `max_bacon`, and keep only `only`
    /// prefixes. Edges are rewritten so the graph stays consistent.
    pub fn apply_filters(&mut self, opts: &crate::resolve::Options) {
        let limit = if opts.max_bacon == 0 { u64::MAX } else { opts.max_bacon };
        let remove: FxHashSet<String> = self
            .nodes
            .values()
            .filter(|n| {
                let excluded = opts.exclude_exact.iter().any(|x| x == &n.name)
                    || opts.exclude.iter().any(|p| glob_match(p, &n.name));
                let too_far = n.name != MAIN && n.bacon > limit;
                let not_only = !opts.only.is_empty()
                    && n.name != MAIN
                    && !opts.only.iter().any(|p| n.name.starts_with(p.as_str()));
                excluded || too_far || not_only
            })
            .map(|n| n.name.clone())
            .collect();
        if remove.is_empty() {
            return;
        }
        self.nodes.retain(|k, _| !remove.contains(k));
        for n in self.nodes.values_mut() {
            n.imports.retain(|i| !remove.contains(i));
            n.imported_by.retain(|i| !remove.contains(i));
        }
    }

    /// Names of nodes in deterministic order.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.nodes.keys().cloned().collect();
        names.sort();
        names
    }

    /// Nodes that have an edge to or from another node (no isolated ones).
    pub fn connected(&self) -> Vec<&Node> {
        let mut v: Vec<&Node> = self
            .nodes
            .values()
            .filter(|n| !n.imports.is_empty() || !n.imported_by.is_empty())
            .collect();
        v.sort_by(|a, b| a.name.cmp(&b.name));
        v
    }

    /// Topological order of the local subgraph, imports before importers.
    /// Ties are broken by name for determinism. Nodes in cycles are appended
    /// in name order (they cannot be ordered strictly).
    pub fn topological_order(&self) -> Vec<String> {
        let names = self.names();
        let index: FxHashMap<&str, usize> =
            names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        // out-degree = number of dependencies; a node is ready when all its
        // dependencies are emitted.
        let mut pending: Vec<usize> = names
            .iter()
            .map(|n| self.nodes[n].imports.len())
            .collect();
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); names.len()];
        for (i, name) in names.iter().enumerate() {
            for imp in &self.nodes[name].imports {
                if let Some(&j) = index.get(imp.as_str()) {
                    dependents[j].push(i);
                }
            }
        }
        let mut ready: Vec<usize> = (0..names.len()).filter(|&i| pending[i] == 0).collect();
        // Process ready nodes in name order (BinaryHeap over reversed names).
        ready.sort_by(|&a, &b| names[b].cmp(&names[a]));
        let mut out = Vec::with_capacity(names.len());
        let mut emitted = vec![false; names.len()];
        while let Some(i) = ready.pop() {
            emitted[i] = true;
            out.push(names[i].clone());
            for &d in &dependents[i] {
                pending[d] -= 1;
                if pending[d] == 0 {
                    ready.push(d);
                    ready.sort_by(|&a, &b| names[b].cmp(&names[a]));
                }
            }
        }
        for i in 0..names.len() {
            if !emitted[i] {
                out.push(names[i].clone());
            }
        }
        out
    }

    /// Strongly connected components that form dependency cycles.
    pub fn cycles(&self) -> Vec<Cycle> {
        let names = self.names();
        let index: FxHashMap<&str, usize> =
            names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        let adj: Vec<Vec<usize>> = names
            .iter()
            .map(|n| {
                self.nodes[n]
                    .imports
                    .iter()
                    .filter_map(|i| index.get(i.as_str()).copied())
                    .collect()
            })
            .collect();

        // Iterative Tarjan.
        let n = names.len();
        let mut idx = vec![usize::MAX; n];
        let mut low = vec![0usize; n];
        let mut on_stack = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut next_idx = 0usize;
        let mut result = Vec::new();
        let mut call: Vec<(usize, usize)> = Vec::new(); // (v, next child position)

        for s in 0..n {
            if idx[s] != usize::MAX {
                continue;
            }
            call.push((s, 0));
            idx[s] = next_idx;
            low[s] = next_idx;
            next_idx += 1;
            stack.push(s);
            on_stack[s] = true;
            while let Some(&mut (v, ref mut child_pos)) = call.last_mut() {
                if *child_pos < adj[v].len() {
                    let w = adj[v][*child_pos];
                    *child_pos += 1;
                    if idx[w] == usize::MAX {
                        idx[w] = next_idx;
                        low[w] = next_idx;
                        next_idx += 1;
                        stack.push(w);
                        on_stack[w] = true;
                        call.push((w, 0));
                    } else if on_stack[w] {
                        low[v] = low[v].min(idx[w]);
                    }
                } else {
                    call.pop();
                    if let Some(&(parent, _)) = call.last() {
                        low[parent] = low[parent].min(low[v]);
                    }
                    if low[v] == idx[v] {
                        let mut comp = Vec::new();
                        while let Some(w) = stack.pop() {
                            on_stack[w] = false;
                            comp.push(w);
                            if w == v {
                                break;
                            }
                        }
                        if comp.len() > 1 {
                            comp.sort_by(|&a, &b| names[a].cmp(&names[b]));
                            result.push(Cycle {
                                members: comp.into_iter().map(|i| names[i].clone()).collect(),
                                self_loop: false,
                            });
                        } else if comp.len() == 1 && adj[v].contains(&v) {
                            result.push(Cycle {
                                members: vec![names[v].clone()],
                                self_loop: true,
                            });
                        }
                    }
                }
            }
        }
        result.sort_by(|a, b| a.members.cmp(&b.members));
        result
    }

    /// Top-level package of a module name (`a.b.c` -> `a`). Relative-import
    /// parents are already resolved to full names by the resolver.
    pub fn top_package(name: &str) -> &str {
        name.split('.').next().unwrap_or(name)
    }

    // -----------------------------------------------------------------------
    // Serialisation
    // -----------------------------------------------------------------------

    /// A JSON-friendly structure: one map entry per module, pydeps-style.
    pub fn to_json(&self) -> String {
        let mut s = String::from("{\n");
        let names = self.names();
        for (i, name) in names.iter().enumerate() {
            let n = &self.nodes[name];
            let comma = if i + 1 < names.len() { "," } else { "" };
            s.push_str("  ");
            s.push_str(&json_str(name));
            s.push_str(": {\n");
            s.push_str(&format!("    \"bacon\": {},\n", n.bacon));
            s.push_str(&format!("    \"external\": {},\n", n.external));
            s.push_str(&format!("    \"stdlib\": {},\n", n.stdlib));
            if n.missing {
                s.push_str("    \"missing\": true,\n");
            }
            s.push_str("    \"imported_by\": ");
            s.push_str(&json_list(&n.imported_by));
            s.push_str(",\n    \"imports\": ");
            s.push_str(&json_list(&n.imports));
            s.push_str(",\n    \"name\": ");
            s.push_str(&json_str(&n.name));
            s.push_str(",\n    \"path\": ");
            match &n.path {
                Some(p) => s.push_str(&json_str(&p.to_string_lossy())),
                None => s.push_str("null"),
            }
            s.push_str("\n  }");
            s.push_str(comma);
            s.push('\n');
        }
        s.push_str("}\n");
        s
    }

    /// Render in one of the graph formats.
    pub fn render(&self, format: &str, reverse: bool, cluster: bool) -> Result<String, String> {
        Ok(match format {
            "json" | "deps" => self.to_json(),
            "tree" => self.to_tree(reverse),
            "dot" => self.to_dot(reverse, cluster),
            "mermaid" | "mmd" => self.to_mermaid(reverse),
            "svg" => self.to_svg(reverse),
            "edges" => {
                let mut s = String::new();
                for name in self.names() {
                    for t in self.nodes[&name].targets(reverse) {
                        s.push_str(&format!("{name} -> {t}\n"));
                    }
                }
                s
            }
            "cycles" => self.cycles().iter().map(|c| c.members.join(" <-> ") + "\n").collect(),
            other => {
                return Err(format!(
                    "unknown format '{other}' (expected json, tree, dot, mermaid, svg, edges, cycles)"
                ))
            }
        })
    }

    /// Merge nodes deeper than `depth` dotted parts into their ancestor.
    pub fn collapse(&self, depth: usize) -> Graph {
        let mapped = |name: &str| name.split('.').take(depth.max(1)).collect::<Vec<_>>().join(".");
        let mut nodes: FxHashMap<String, Node> = FxHashMap::default();
        for name in self.names() {
            let n = &self.nodes[&name];
            let m = mapped(&name);
            let entry = nodes.entry(m.clone()).or_insert_with(|| Node {
                external: n.external,
                stdlib: n.stdlib,
                missing: n.missing,
                path: self.nodes.get(&m).and_then(|a| a.path.clone()),
                ..Node::new(&m)
            });
            // Partly local means local.
            entry.external &= n.external;
            entry.missing &= n.missing;
            entry.imports.extend(n.imports.iter().map(|i| mapped(i)));
        }
        let mut edges: Vec<(String, String)> = Vec::new();
        for n in nodes.values_mut() {
            n.imports.sort();
            n.imports.dedup();
            n.imports.retain(|i| i != &n.name);
            edges.extend(n.imports.iter().map(|i| (i.clone(), n.name.clone())));
        }
        edges.sort();
        for (to, from) in edges {
            if let Some(n) = nodes.get_mut(&to) {
                n.imported_by.push(from);
            }
        }
        let mut out = Graph { nodes, max_bacon: self.max_bacon };
        out.compute_bacon();
        out
    }

    /// Indented text tree. Each module is expanded once; later mentions are
    /// marked `(*)`. Forward trees start at the target, reverse trees at the
    /// modules that import nothing.
    pub fn to_tree(&self, reverse: bool) -> String {
        fn walk<'a>(
            g: &'a Graph,
            name: &str,
            prefix: &str,
            reverse: bool,
            stack: &mut Vec<&'a str>,
            seen: &mut FxHashSet<&'a str>,
            out: &mut String,
        ) {
            let kids = g.nodes[name].targets(reverse);
            for (i, kid) in kids.iter().enumerate() {
                let Some(node) = g.nodes.get(kid) else { continue };
                let last = i + 1 == kids.len();
                out.push_str(prefix);
                out.push_str(if last { "`-- " } else { "|-- " });
                out.push_str(kid);
                if node.external {
                    out.push_str(" [external]");
                }
                if stack.contains(&kid.as_str()) {
                    out.push_str(" [cycle]\n");
                    continue;
                }
                if !seen.insert(kid) {
                    out.push_str(if node.targets(reverse).is_empty() { "\n" } else { " (*)\n" });
                    continue;
                }
                out.push('\n');
                stack.push(kid);
                let next = format!("{prefix}{}", if last { "    " } else { "|   " });
                walk(g, kid, &next, reverse, stack, seen, out);
                stack.pop();
            }
        }
        let names = self.names();
        let mut roots: Vec<&str> = Vec::new();
        if reverse {
            // Leaves first, then whatever only cycles lead to.
            roots.extend(names.iter().filter(|n| self.nodes[*n].imports.is_empty()).map(|n| n.as_str()));
            roots.extend(names.iter().filter(|n| !self.nodes[*n].imports.is_empty()).map(|n| n.as_str()));
        } else if self.nodes.contains_key(MAIN) {
            roots.push(MAIN);
        }
        let mut s = String::new();
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        for root in roots {
            if seen.insert(root) {
                s.push_str(root);
                s.push('\n');
                walk(self, root, "", reverse, &mut vec![root], &mut seen, &mut s);
            }
        }
        s
    }

    /// Graphviz DOT output with one cluster per top-level package.
    pub fn to_dot(&self, reverse: bool, cluster: bool) -> String {
        let mut s = String::from("digraph G {\n    concentrate = true;\n\n    rankdir = TB;\n");
        s.push_str("    node [style=filled,fillcolor=\"#ffffff\",fontcolor=\"#000000\",fontname=Helvetica,fontsize=10];\n\n");
        let mut groups: std::collections::BTreeMap<String, Vec<&Node>> =
            std::collections::BTreeMap::new();
        for n in self.connected() {
            let group = if n.name == MAIN || n.external || n.stdlib {
                String::new()
            } else {
                Graph::top_package(&n.name).to_string()
            };
            groups.entry(group).or_default().push(n);
        }
        let id = json_str;
        for (i, (group, nodes)) in groups.iter().enumerate() {
            let clustered = cluster && !group.is_empty();
            if clustered {
                s.push_str(&format!("    subgraph cluster_{i} {{\n        label = {};\n", json_str(group)));
            }
            for n in nodes {
                let (fill, font) = node_colors(n);
                s.push_str(&format!(
                    "        {} [fillcolor={},fontcolor={},label={},shape=\"box\"];\n",
                    id(&n.name),
                    json_str(fill),
                    json_str(font),
                    json_str(&n.name)
                ));
            }
            if clustered {
                s.push_str("    }\n");
            }
        }
        s.push('\n');
        let mut edges: Vec<(String, String, Option<&str>)> = Vec::new();
        for n in self.connected() {
            for t in n.targets(reverse) {
                let color = match self.nodes.get(t) {
                    Some(m) if m.external => Some("#53b6b6"),
                    Some(m) if m.stdlib => Some("#53b6b6"),
                    _ => None,
                };
                edges.push((id(&n.name), id(t), color));
            }
        }
        edges.sort();
        edges.dedup();
        for (a, b, color) in edges {
            match color {
                Some(c) => s.push_str(&format!("    {a} -> {b} [fillcolor={}];\n", json_str(c))),
                None => s.push_str(&format!("    {a} -> {b};\n")),
            }
        }
        s.push_str("}\n");
        s
    }

    /// Mermaid flowchart output.
    pub fn to_mermaid(&self, reverse: bool) -> String {
        let mut s = String::from("flowchart TD\n");
        let mut names: Vec<&Node> = self.connected();
        names.sort_by(|a, b| a.name.cmp(&b.name));
        let ids: FxHashMap<&str, usize> =
            names.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
        let id = |name: &str| format!("m{}", ids[name]);
        for n in &names {
            s.push_str(&format!("    {}[\"{}\"]\n", id(&n.name), escape_mermaid(&n.name)));
        }
        let mut edges: Vec<(String, String)> = Vec::new();
        for n in &names {
            for t in n.targets(reverse) {
                edges.push((id(&n.name), id(t)));
            }
        }
        edges.sort();
        edges.dedup();
        for (a, b) in edges {
            s.push_str(&format!("    {a} --> {b}\n"));
        }
        s
    }

    /// A dependency-free layered SVG rendering.
    pub fn to_svg(&self, reverse: bool) -> String {
        render_svg(self, reverse)
    }
}

fn node_colors(n: &Node) -> (&'static str, &'static str) {
    if n.external || n.stdlib {
        ("#d7e6e6", "#1f3d3d")
    } else if n.name == MAIN {
        ("#1168bd", "#ffffff")
    } else {
        ("#dbeafe", "#12305a")
    }
}

fn escape_mermaid(s: &str) -> String {
    s.replace('"', "#quot;")
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_list(items: &[String]) -> String {
    let mut s = String::from("[");
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&json_str(it));
    }
    s.push(']');
    s
}

// ---------------------------------------------------------------------------
// Layered SVG layout
// ---------------------------------------------------------------------------

struct Layout {
    layers: Vec<Vec<String>>,
    x: FxHashMap<String, f64>,
    y: FxHashMap<String, f64>,
    w: FxHashMap<String, f64>,
    h: FxHashMap<String, f64>,
    width: f64,
    height: f64,
}

const NODE_H: f64 = 24.0;
const CHAR_W: f64 = 6.6;
const PAD_X: f64 = 18.0;
const GAP_X: f64 = 28.0;
const GAP_Y: f64 = 46.0;
const MARGIN: f64 = 24.0;

fn render_svg(g: &Graph, reverse: bool) -> String {
    let layout = layout_graph(g, reverse);
    let mut s = String::new();
    // Choose a compact font-size-independent coordinate system with a viewBox.
    s.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{:.0}\" height=\"{:.0}\" viewBox=\"0 0 {:.0} {:.0}\">\n",
        layout.width + 2.0 * MARGIN,
        layout.height + 2.0 * MARGIN,
        layout.width + 2.0 * MARGIN,
        layout.height + 2.0 * MARGIN
    ));
    s.push_str("<defs><marker id=\"arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto-start-reverse\"><path d=\"M 0 0 L 10 5 L 0 10 z\" fill=\"#64748b\"/></marker></defs>\n");
    s.push_str(&format!(
        "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n<g transform=\"translate({MARGIN},{MARGIN})\">\n"
    ));

    // Edges first (under nodes).
    s.push_str("<g fill=\"none\" stroke=\"#94a3b8\" stroke-width=\"1.1\" marker-end=\"url(#arrow)\">\n");
    let node_ids: FxHashSet<&str> = g.nodes.keys().map(|k| k.as_str()).collect();
    for n in g.connected() {
        let tos = if reverse { &n.imported_by } else { &n.imports };
        for t in tos {
            if !node_ids.contains(t.as_str()) {
                continue;
            }
            let (a, b) = (n.name.as_str(), t.as_str());
            let (ax, ay) = anchor(&layout, a, b);
            let (bx, by) = anchor(&layout, b, a);
            let (cx1, cy1, cx2, cy2) = if (ay - by).abs() < 1.0 {
                // Same row: loop out to the side.
                let dir = if bx > ax { 1.0 } else { -1.0 };
                (ax + dir * 30.0, ay, bx - dir * 30.0, by)
            } else {
                let mid = (ay + by) / 2.0;
                (ax, mid, bx, mid)
            };
            s.push_str(&format!(
                "<path d=\"M {ax:.1} {ay:.1} C {cx1:.1} {cy1:.1}, {cx2:.1} {cy2:.1}, {bx:.1} {by:.1}\"/>\n"
            ));
        }
    }
    s.push_str("</g>\n");

    // Nodes.
    s.push_str("<g font-family=\"Helvetica,Arial,sans-serif\" font-size=\"11\">\n");
    for layer in &layout.layers {
        for name in layer {
            let Some(node) = g.nodes.get(name) else { continue };
            let (x, y) = (layout.x[name], layout.y[name]);
            let (w, h) = (layout.w[name], layout.h[name]);
            let (fill, font) = node_colors(node);
            let stroke = if node.external || node.stdlib { "#7aa8a8" } else { "#2b5c94" };
            s.push_str(&format!(
                "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"4\" fill=\"{}\" stroke=\"{}\"/>\n",
                x, y, w, h, fill, stroke
            ));
            s.push_str(&format!(
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" dominant-baseline=\"middle\" fill=\"{}\"{}>{}</text>\n",
                x + w / 2.0,
                y + h / 2.0,
                font,
                if node.external || node.stdlib { " font-style=\"italic\"" } else { "" },
                escape_xml(name)
            ));
        }
    }
    s.push_str("</g>\n</g>\n</svg>\n");
    s
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Point on the border of node `from` facing node `to`.
fn anchor(l: &Layout, from: &str, to: &str) -> (f64, f64) {
    let (fx, fy, fw, fh) = (l.x[from], l.y[from], l.w[from], l.h[from]);
    let (tx, ty, tw, th) = (l.x[to], l.y[to], l.w[to], l.h[to]);
    let fcx = fx + fw / 2.0;
    let tcx = tx + tw / 2.0;
    if ty + th <= fy {
        // `to` is above `from`: leave from the top edge.
        (fcx, fy)
    } else if ty >= fy + fh {
        // `to` is below:
        (fcx, fy + fh)
    } else if tcx >= fcx {
        (fx + fw, fy + fh / 2.0)
    } else {
        (fx, fy + fh / 2.0)
    }
}

fn layout_graph(g: &Graph, reverse: bool) -> Layout {
    let mut nodes: Vec<&Node> = g.nodes.values().filter(|n| !n.imports.is_empty() || !n.imported_by.is_empty()).collect();
    nodes.sort_by(|a, b| a.name.cmp(&b.name));

    let mut w: FxHashMap<String, f64> = FxHashMap::default();
    for n in &nodes {
        let width = (n.name.chars().count() as f64 * CHAR_W + PAD_X * 2.0).max(48.0);
        w.insert(n.name.clone(), width);
    }

    // Layer assignment: longest path from __main__ along edges, with cycle
    // protection (DFS with a visiting set).
    let mut layer: FxHashMap<String, usize> = FxHashMap::default();
    let mut visiting: FxHashSet<String> = FxHashSet::default();
    fn assign(
        g: &Graph,
        name: &str,
        reverse: bool,
        layer: &mut FxHashMap<String, usize>,
        visiting: &mut FxHashSet<String>,
    ) -> usize {
        if let Some(&l) = layer.get(name) {
            return l;
        }
        if !visiting.insert(name.to_string()) {
            return 0;
        }
        let mut best = 0usize;
        if let Some(n) = g.nodes.get(name) {
            let deps = if reverse { &n.imported_by } else { &n.imports };
            for d in deps {
                if layer.contains_key(d) || !g.nodes.contains_key(d) {
                    let dl = layer.get(d).copied().unwrap_or(0);
                    best = best.max(dl + 1);
                } else {
                    best = best.max(assign(g, d, reverse, layer, visiting) + 1);
                }
            }
        }
        visiting.remove(name);
        layer.insert(name.to_string(), best);
        best
    }
    for n in &nodes {
        assign(g, &n.name, reverse, &mut layer, &mut visiting);
    }
    // Collapse layers that are too sparse/deep: keep actual distances.
    let max_layer = layer.values().copied().max().unwrap_or(0);
    let mut layers: Vec<Vec<String>> = vec![Vec::new(); max_layer + 1];
    for n in &nodes {
        layers[layer[&n.name]].push(n.name.clone());
    }
    for l in &mut layers {
        l.sort();
    }

    // Barycenter ordering sweeps to reduce edge crossings.
    let mut pos: FxHashMap<String, f64> = FxHashMap::default();
    let update_pos = |layers: &[Vec<String>], pos: &mut FxHashMap<String, f64>| {
        for l in layers {
            let total: f64 = l.iter().map(|n| w[n]).sum::<f64>() + GAP_X * (l.len().saturating_sub(1) as f64);
            let mut x = -total / 2.0;
            for n in l {
                pos.insert(n.clone(), x + w[n] / 2.0);
                x += w[n] + GAP_X;
            }
        }
    };
    update_pos(&layers, &mut pos);
    for _ in 0..3 {
        for li in 1..layers.len() {
            let prev_cx: FxHashMap<String, f64> = layers[li - 1]
                .iter()
                .map(|n| (n.clone(), pos[n]))
                .collect();
            let mut keyed: Vec<(f64, String)> = layers[li]
                .iter()
                .map(|n| {
                    let deps: Vec<f64> = g.nodes[n]
                        .imports
                        .iter()
                        .chain(g.nodes[n].imported_by.iter())
                        .filter_map(|d| prev_cx.get(d).copied())
                        .collect();
                    let bary = if deps.is_empty() {
                        pos[n]
                    } else {
                        deps.iter().sum::<f64>() / deps.len() as f64
                    };
                    (bary, n.clone())
                })
                .collect();
            keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            layers[li] = keyed.into_iter().map(|(_, n)| n).collect();
        }
        update_pos(&layers, &mut pos);
    }

    // Assign coordinates: layer 0 at top (dependencies), __main__ at bottom.
    let max_row_width = layers
        .iter()
        .map(|l| l.iter().map(|n| w[n]).sum::<f64>() + GAP_X * (l.len().saturating_sub(1) as f64))
        .fold(0.0f64, f64::max);
    let mut xmap: FxHashMap<String, f64> = FxHashMap::default();
    let mut ymap: FxHashMap<String, f64> = FxHashMap::default();
    let mut hmap: FxHashMap<String, f64> = FxHashMap::default();
    let row_count = layers.len();
    for (li, l) in layers.iter().enumerate() {
        let row_width =
            l.iter().map(|n| w[n]).sum::<f64>() + GAP_X * (l.len().saturating_sub(1) as f64);
        let offset = (max_row_width - row_width) / 2.0;
        let total: f64 = row_width;
        let mut x = offset;
        let _ = total;
        for n in l {
            xmap.insert(n.clone(), x);
            // Row 0 is the deepest dependencies, row_count-1 is __main__.
            let row = (row_count - 1 - li) as f64;
            ymap.insert(n.clone(), row * (NODE_H + GAP_Y));
            hmap.insert(n.clone(), NODE_H);
            x += w[n] + GAP_X;
        }
    }

    Layout {
        layers,
        x: xmap,
        y: ymap,
        w,
        h: hmap,
        width: max_row_width,
        height: (row_count.max(1) as f64 - 1.0) * (NODE_H + GAP_Y) + NODE_H,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve::{build_graph, Options};
    use std::fs;
    use std::path::PathBuf;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ashva-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write(root: &std::path::Path, rel: &str, content: &str) {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
    }

    #[test]
    fn basic_graph() {
        let d = tmpdir("basic");
        write(&d, "pkg/__init__.py", "from . import a\n");
        write(&d, "pkg/a.py", "import pkg.b\nfrom .b import thing\nimport os\nimport missing_ext\n");
        write(&d, "pkg/b.py", "import pkg.a\n");
        let mut opts = Options::default();
        opts.max_bacon = 0;
        opts.include_missing = true;
        let g = build_graph(d.join("pkg").to_str().unwrap(), &opts).unwrap();
        let a = &g.nodes["pkg.a"];
        assert!(a.imports.contains(&"pkg".to_string()));
        assert!(a.imports.contains(&"pkg.b".to_string()));
        assert!(!a.imports.iter().any(|x| x == "os"));
        assert!(a.imports.contains(&"missing_ext".to_string()));
        assert!(g.nodes["missing_ext"].missing);
        let cyc = g.cycles();
        assert_eq!(cyc.len(), 1);
        assert!(cyc[0].members.contains(&"pkg.a".to_string()));
        assert!(cyc[0].members.contains(&"pkg.b".to_string()));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn max_bacon_counts_hops() {
        let d = tmpdir("bacon");
        for i in 0..5 {
            write(&d, &format!("q/m{i}.py"), &format!("import q.m{}\n", i + 1));
        }
        write(&d, "q/m5.py", "");
        write(&d, "q/orphan.py", "x = 1\n");
        write(&d, "q/__init__.py", "");
        let mut opts = Options::default();
        opts.max_bacon = 0;
        // Package target: every module hangs off the synthetic root in one hop.
        let g = build_graph(d.join("q").to_str().unwrap(), &opts).unwrap();
        assert_eq!(g.nodes["q.m0"].bacon, 1);
        assert_eq!(g.nodes["q.m3"].bacon, 1);
        // File target: bacon is the real import distance from that file.
        let g = build_graph(d.join("q/m0.py").to_str().unwrap(), &opts).unwrap();
        assert_eq!(g.nodes[MAIN].bacon, 0);
        assert_eq!(g.nodes["q.m1"].bacon, 1);
        assert_eq!(g.nodes["q.m4"].bacon, 4);
        // Unreachable modules are not part of a file target's graph.
        assert!(!g.nodes.contains_key("q.orphan"));
        opts.max_bacon = 2;
        let g = build_graph(d.join("q/m0.py").to_str().unwrap(), &opts).unwrap();
        assert!(g.nodes.contains_key("q.m1"));
        assert!(g.nodes.contains_key("q.m2"));
        assert!(!g.nodes.contains_key("q.m3"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn reverse_flips_edges_and_ids_do_not_collide() {
        let d = tmpdir("reverse");
        write(&d, "r/__init__.py", "");
        write(&d, "r/a.py", "from r.b import x\nimport r_a\n");
        write(&d, "r/b.py", "");
        write(&d, "r_a.py", "");
        let g = build_graph(d.join("r").to_str().unwrap(), &Options::default()).unwrap();
        assert!(g.to_dot(false, false).contains("\"r.a\" -> \"r.b\""));
        assert!(g.to_dot(true, false).contains("\"r.b\" -> \"r.a\""));
        assert!(!g.to_dot(true, false).contains("\"r.a\" -> \"r.b\""));
        assert!(g.to_dot(false, false).contains("\"r.a\" -> \"r_a\""));
        assert!(g.to_tree(true).contains("r.b\n"));
        assert!(!g.collapse(1).nodes["r"].external);
        assert!(g.collapse(1).nodes["r_a"].external);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn renderers_do_not_panic() {
        let d = tmpdir("render");
        write(&d, "r/__init__.py", "");
        write(&d, "r/a.py", "from . import b\n");
        write(&d, "r/b.py", "import json\n");
        let mut opts = Options::default();
        opts.max_bacon = 0;
        let g = build_graph(d.join("r").to_str().unwrap(), &opts).unwrap();
        assert!(g.to_json().contains("\"r.a\""));
        assert!(g.to_dot(false, true).contains("digraph G"));
        assert!(g.to_mermaid(false).contains("flowchart TD"));
        assert!(g.to_svg(false).contains("<svg"));
        assert!(g.to_tree(false).contains("`-- "));
        let _ = fs::remove_dir_all(&d);
    }
}
