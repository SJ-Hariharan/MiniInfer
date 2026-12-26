//! JSON schemas for answers: which documents [`crate::json`] may write.
//!
//! The rule is **narrow, never widen**. Everything that is written fits the schema; some documents that would fit are never
//! written (names come in the order of the schema, for example). A keyword that is not understood is refused with its place,
//! because ignoring it would let through what the schema forbids.
//!
//! Supported: `type` (also a list), `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`,
//! `minLength`, `maxLength`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `enum`, `const`, `anyOf`, `oneOf` with
//! alternatives that exclude each other, `allOf` with one entry, and `$ref` inside the document, also recursive.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use serde::de::{Deserialize, Deserializer, Error as _, MapAccess, SeqAccess, Visitor};

use crate::error::{MiError, Result};

/// A JSON value whose names keep their order.
#[derive(Debug, Clone, PartialEq)]
pub enum Tree {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    Text(String),
    Array(Vec<Tree>),
    Object(Vec<(String, Tree)>),
}

impl<'de> Deserialize<'de> for Tree {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Tree;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_unit<E>(self) -> std::result::Result<Tree, E> {
                Ok(Tree::Null)
            }
            fn visit_none<E>(self) -> std::result::Result<Tree, E> {
                Ok(Tree::Null)
            }
            fn visit_some<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Tree, D::Error> {
                Tree::deserialize(d)
            }
            fn visit_bool<E>(self, b: bool) -> std::result::Result<Tree, E> {
                Ok(Tree::Bool(b))
            }
            fn visit_i64<E>(self, n: i64) -> std::result::Result<Tree, E> {
                Ok(Tree::Number(n.into()))
            }
            fn visit_u64<E>(self, n: u64) -> std::result::Result<Tree, E> {
                Ok(Tree::Number(n.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, n: f64) -> std::result::Result<Tree, E> {
                let n = serde_json::Number::from_f64(n);
                n.map(Tree::Number)
                    .ok_or_else(|| E::custom("not a finite number"))
            }
            fn visit_str<E>(self, s: &str) -> std::result::Result<Tree, E> {
                Ok(Tree::Text(s.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Tree, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = a.next_element()? {
                    v.push(x);
                }
                Ok(Tree::Array(v))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Tree, A::Error> {
                let (mut v, mut seen) = (Vec::new(), std::collections::HashSet::new());
                while let Some((k, x)) = a.next_entry::<String, Tree>()? {
                    if !seen.insert(k.clone()) {
                        return Err(A::Error::custom(format!("the name '{k}' comes twice")));
                    }
                    v.push((k, x));
                }
                Ok(Tree::Object(v))
            }
        }
        d.deserialize_any(V)
    }
}

impl Tree {
    pub fn get(&self, name: &str) -> Option<&Tree> {
        match self {
            Tree::Object(v) => v.iter().find(|(k, _)| k == name).map(|(_, x)| x),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Tree::Text(s) => Some(s),
            _ => None,
        }
    }

    /// Whether some text has a character of the planes 4 to 11. They were never assigned, and not every vocabulary can write their
    /// first bytes (0xf1 and 0xf2), so an answer that must have one could not go on.
    fn has_unassigned(&self) -> bool {
        let odd = |s: &str| s.chars().any(|c| matches!(c, '\u{40000}'..='\u{bffff}'));
        match self {
            Tree::Text(s) => odd(s),
            Tree::Array(v) => v.iter().any(Tree::has_unassigned),
            Tree::Object(v) => v.iter().any(|(k, x)| odd(k) || x.has_unassigned()),
            _ => false,
        }
    }

    /// Whether it has a whole number that did not fit 64 bits, and so lost digits.
    fn has_vague_number(&self) -> bool {
        match self {
            Tree::Number(n) => n.is_f64() && n.as_f64().is_none_or(|x| x.abs() >= 9e18),
            Tree::Array(v) => v.iter().any(Tree::has_vague_number),
            Tree::Object(v) => v.iter().any(|(_, x)| x.has_vague_number()),
            _ => false,
        }
    }

    /// How many values there are, itself included, or `None` if there are too many or a name is too long.
    fn size(&self) -> Option<usize> {
        let n = match self {
            Tree::Array(v) => v.iter().try_fold(1, |n, x| Some(n + x.size()?))?,
            Tree::Object(v) => v.iter().try_fold(1, |n, (k, x)| {
                (k.len() <= MAX_NAME).then_some(n + x.size()?)
            })?,
            _ => 1,
        };
        (n <= MAX_VALUES).then_some(n)
    }

    /// As it is written in an answer: without spaces.
    fn write(&self, out: &mut String) {
        let text = |s: &str| serde_json::Value::from(s).to_string();
        match self {
            Tree::Null => out.push_str("null"),
            Tree::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Tree::Number(n) => out.push_str(&n.to_string()),
            Tree::Text(s) => out.push_str(&text(s)),
            Tree::Array(v) => {
                out.push('[');
                for (i, x) in v.iter().enumerate() {
                    out.push_str(if i > 0 { "," } else { "" });
                    x.write(out);
                }
                out.push(']');
            }
            Tree::Object(v) => {
                out.push('{');
                for (i, (k, x)) in v.iter().enumerate() {
                    out.push_str(if i > 0 { "," } else { "" });
                    out.push_str(&text(k));
                    out.push(':');
                    x.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// Deepest nesting of an answer.
pub(crate) const MAX_DEPTH: u32 = 64;
/// [`Schema::need`] of a value that cannot be finished.
const NEVER: u32 = u32::MAX;
/// Digits of a whole number, so that it fits 64 bits.
const DIGITS: u32 = 18;
/// Decimals of a number with bounds.
const PLACES: u8 = 9;
/// A schema with more values than this in it, or a longer name, is refused. (The largest tool schemas in use have some hundred
/// places.) A schema comes from a stranger: reading it, and every step of an answer, must stay cheap for any of them.
const MAX_VALUES: usize = 50_000;
const MAX_NAME: usize = 512;
/// Bytes of a `$ref`.
const MAX_POINTER: usize = 4096;
/// Places, and pairs of `oneOf` alternatives.
const MAX_NODES: usize = 20_000;
/// Work for resolving unions, and for comparing alternatives: steps, each about as long as looking at one entry.
const MAX_WORK: usize = 4_000_000;
/// What a compiled schema may hold: names and texts, with one more for every 32 bytes of theirs. A place inside another one that
/// a `$ref` names is compiled twice, and unions copy their constants, so the size of the document alone is no limit.
const MAX_HELD: usize = 200_000;

/// What `text` counts for `MAX_HELD`.
fn held(text: &[u8]) -> usize {
    1 + text.len() / 32
}

pub(crate) type NodeId = u32;
pub(crate) const ANY: NodeId = 0;
pub(crate) const ANY_OBJECT: NodeId = 1;
const ANY_ARRAY: NodeId = 2;
const ANY_TEXT: NodeId = 3;
const ANY_NUMBER: NodeId = 4;
const BOOL: NodeId = 5;
const NULL: NodeId = 6;

#[derive(Debug, Clone)]
pub(crate) enum Node {
    Object {
        /// Each name with its closing quote, sorted, and its place in `props`.
        names: Vec<(Box<[u8]>, u32)>,
        /// In the order in which they are written: the value, and whether it must be there.
        props: Vec<(NodeId, bool)>,
        /// For every place in `props`, and the one behind the last: the first at or after it that must be there, or their number.
        due: Vec<u32>,
        /// The value of names that are not in `names`.
        extra: Option<NodeId>,
    },
    Array {
        items: NodeId,
        min: u32,
        max: u32,
    },
    /// Characters.
    Text {
        min: u32,
        max: u32,
    },
    /// Between two bounds, in units of `10^-places`.
    Number {
        lo: i128,
        hi: i128,
        places: u8,
    },
    /// Any number, also with an exponent.
    AnyNumber,
    /// One of these texts, sorted.
    Literal(Vec<Box<[u8]>>),
    Union(Vec<NodeId>),
}

/// A schema in the form that [`crate::json::Json`] walks through.
#[derive(Debug)]
pub struct Schema {
    pub(crate) nodes: Vec<Node>,
    pub(crate) root: NodeId,
    /// The nesting that each node needs at least, itself included.
    pub(crate) need: Vec<u32>,
}

fn refuse<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(MiError::Config(format!("json_schema: {what}")))
}

impl Schema {
    /// Any object.
    pub fn any_object() -> Self {
        let mut s = Schema {
            nodes: Vec::new(),
            root: ANY_OBJECT,
            need: Vec::new(),
        };
        let word = |w: &[&str]| Node::Literal(w.iter().map(|w| w.as_bytes().into()).collect());
        s.nodes = vec![
            Node::Union(vec![
                ANY_OBJECT, ANY_ARRAY, ANY_TEXT, ANY_NUMBER, BOOL, NULL,
            ]),
            Node::Object {
                names: vec![],
                props: vec![],
                due: vec![0],
                extra: Some(ANY),
            },
            Node::Array {
                items: ANY,
                min: 0,
                max: u32::MAX,
            },
            Node::Text {
                min: 0,
                max: u32::MAX,
            },
            Node::AnyNumber,
            word(&["false", "true"]),
            word(&["null"]),
        ];
        s.settle();
        s
    }

    /// `schema` with an object at the top.
    pub fn new(schema: &Tree) -> Result<Self> {
        if schema.has_unassigned() {
            return refuse("characters from U+40000 to U+BFFFF are not supported");
        }
        if schema.size().is_none() {
            return refuse(format!(
                "it has more than {MAX_VALUES} values, or a name longer than {MAX_NAME} bytes"
            ));
        }
        let mut c = Compiler {
            schema: Schema::any_object(),
            document: schema,
            refs: HashMap::new(),
            open: Vec::new(),
            held: 0,
            steps: 0,
            disjoint: Vec::new(),
            inferred: HashSet::new(),
        };
        let root = c.reference("#", "#")?;
        while let Some((id, at, tree)) = c.open.pop() {
            let node = c.value(tree, &at)?;
            c.schema.nodes[id as usize] = Node::Union(vec![node]);
        }
        let mut s = c.schema;
        s.root = root;
        let order = s.check_unions()?;
        s.flatten(order)?;
        s.root = match s.alternatives(&root) {
            [id] if matches!(s.nodes[*id as usize], Node::Object { .. }) => *id,
            _ => {
                return refuse("the schema must describe one object ('type': 'object') at the top")
            }
        };
        s.settle();
        if s.need[s.root as usize] > MAX_DEPTH {
            return refuse("no finite answer fits the schema");
        }
        let mut work = MAX_WORK;
        for (at, a, b) in c.disjoint {
            if !s.exclude_each_other(a, b, &c.inferred, &mut work) {
                return refuse(format!(
                    "'oneOf' at {at} is only supported when its alternatives have different types, or a required property with different constants; give each a 'type', or use 'anyOf'"
                ));
            }
        }
        Ok(s)
    }

    /// Computes `need`: grows from what needs nothing until nothing changes. Values above the limit do not matter, and a union
    /// has no unions in it, so two rounds per level of nesting are enough.
    fn settle(&mut self) {
        self.need = vec![NEVER; self.nodes.len()];
        for _ in 0..2 * (MAX_DEPTH + 2) {
            let of = |id: &NodeId| self.need[*id as usize];
            let next: Vec<u32> = (self.nodes.iter())
                .map(|n| match n {
                    Node::Object { props, .. } => {
                        let must = props.iter().filter(|p| p.1).map(|p| of(&p.0));
                        must.max().unwrap_or(0).saturating_add(1)
                    }
                    Node::Array { min: 0, .. } => 1,
                    Node::Array { items, .. } => of(items).saturating_add(1),
                    Node::Union(v) => v.iter().map(of).min().unwrap_or(NEVER),
                    _ => 0,
                })
                .collect();
            if next == self.need {
                break;
            }
            self.need = next;
        }
    }

    /// Refuses alternatives that lead back to themselves, like `{"$ref": "#"}`: they describe nothing. Returns all nodes, each
    /// union after the unions in it.
    fn check_unions(&self) -> Result<Vec<NodeId>> {
        let mut order = Vec::with_capacity(self.nodes.len());
        // 0: not seen, 1: on the way, 2: done.
        let mut seen = vec![0u8; self.nodes.len()];
        for start in 0..self.nodes.len() {
            let mut way = vec![(start, 0)];
            while let Some((id, i)) = way.pop() {
                let next = match &self.nodes[id] {
                    Node::Union(v) if seen[id] < 2 => v.get(i),
                    _ => None,
                };
                let Some(&next) = next else {
                    if seen[id] < 2 {
                        order.push(id as NodeId);
                    }
                    seen[id] = 2;
                    continue;
                };
                seen[id] = 1;
                way.push((id, i + 1));
                match seen[next as usize] {
                    0 => way.push((next as usize, 0)),
                    1 => return refuse("a '$ref' leads back to itself"),
                    _ => {}
                }
            }
        }
        Ok(order)
    }

    /// Replaces the unions in each union by what is in them, once each, and all its literals by one. So a value begins in as many
    /// ways as there are different alternatives, however they are nested.
    fn flatten(&mut self, order: Vec<NodeId>) -> Result<()> {
        let (mut work, mut copied) = (0, 0);
        for id in order {
            let Node::Union(parts) = &self.nodes[id as usize] else {
                continue;
            };
            let (mut seen, mut flat) = (HashSet::new(), Vec::new());
            let (mut texts, mut literals): (Vec<Box<[u8]>>, Vec<NodeId>) = (Vec::new(), Vec::new());
            let mut done = HashSet::new();
            for part in parts.iter().filter(|p| done.insert(**p)) {
                let inner = match &self.nodes[*part as usize] {
                    Node::Union(v) => &v[..],
                    _ => std::slice::from_ref(part),
                };
                work += inner.len();
                for &x in inner.iter().filter(|x| seen.insert(**x)) {
                    match &self.nodes[x as usize] {
                        Node::Literal(_) => {
                            literals.push(x);
                            // The first one is only copied if there is a second.
                            for &x in match literals.len() {
                                1 => &[][..],
                                2 => &literals[..],
                                _ => &literals[literals.len() - 1..],
                            } {
                                if let Node::Literal(v) = &self.nodes[x as usize] {
                                    copied += v.iter().map(|t| held(t)).sum::<usize>();
                                    if copied > MAX_HELD {
                                        return refuse("its constants are repeated too often");
                                    }
                                    texts.extend(v.iter().cloned());
                                }
                            }
                        }
                        _ => flat.push(x),
                    }
                }
                if work > MAX_WORK {
                    return refuse("its alternatives are nested too often");
                }
            }
            // More ways than the matcher follows at a time: some could never be written.
            for (kind, first) in [b'{'..=b'{', b'['..=b'[', b'"'..=b'"', b'-'..=b'9']
                .iter()
                .enumerate()
            {
                let n = flat.iter().filter(|x| self.kind(**x) == kind as u8).count();
                // All constants of the type together are one way more. They are sorted.
                let constant = literals.iter().any(|x| match &self.nodes[*x as usize] {
                    Node::Literal(v) => {
                        let i = v.partition_point(|t| t[0] < *first.start());
                        v.get(i).is_some_and(|t| first.contains(&t[0]))
                    }
                    _ => false,
                });
                let n = n + usize::from(n > 0 && constant);
                if n > crate::json::MAX_THREADS {
                    return refuse(format!(
                        "{n} alternatives of the same type in one place are too many (at most {}; constants count as one)",
                        crate::json::MAX_THREADS
                    ));
                }
            }
            match literals[..] {
                [] => {}
                [one] => flat.push(one),
                _ => {
                    texts.sort();
                    texts.dedup();
                    flat.push(self.nodes.len() as NodeId);
                    self.nodes.push(Node::Literal(texts));
                }
            }
            self.nodes[id as usize] = Node::Union(flat);
        }
        Ok(())
    }

    /// Object, array, string, number (0 to 3), or others.
    fn kind(&self, id: NodeId) -> u8 {
        match &self.nodes[id as usize] {
            Node::Object { .. } => 0,
            Node::Array { .. } => 1,
            Node::Text { .. } => 2,
            Node::Number { .. } | Node::AnyNumber => 3,
            Node::Literal(_) | Node::Union(_) => 4,
        }
    }

    /// The nodes that a value of `id` can be, without unions. Only after [`Self::flatten`].
    fn alternatives<'s>(&'s self, id: &'s NodeId) -> &'s [NodeId] {
        match &self.nodes[*id as usize] {
            Node::Union(v) => v,
            _ => std::slice::from_ref(id),
        }
    }

    /// Whether no value can fit both `a` and `b`, as far as it is easy to see with the `work` that is left. A node whose type was
    /// `inferred` says nothing about values of other types, so all of those fit it.
    fn exclude_each_other(
        &self,
        a: NodeId,
        b: NodeId,
        inferred: &HashSet<NodeId>,
        work: &mut usize,
    ) -> bool {
        let text = |id: NodeId| match &self.nodes[id as usize] {
            Node::Literal(v) => Some(v),
            _ => None,
        };
        let literal_kind = |t: &[u8]| match t[0] {
            b'{' => 0,
            b'[' => 1,
            b'"' => 2,
            b't' | b'f' | b'n' => 5,
            _ => 3,
        };
        // Comparing every text of one with every text of the other: at most the length of the shorter one each time.
        let texts = |a: &[Box<[u8]>], b: &[Box<[u8]>]| {
            let all = |v: &[Box<[u8]>]| v.iter().map(|t| held(t)).sum::<usize>();
            (all(a).saturating_mul(b.len())).min(all(b).saturating_mul(a.len()))
        };
        let mut pay = |n: usize| {
            *work = work.saturating_sub(n.saturating_add(1));
            *work > 0
        };
        // Equal numbers can be written differently, so those do not count as different.
        let differ = |a: &Vec<Box<[u8]>>, b: &Vec<Box<[u8]>>| {
            a.iter().all(|x| {
                let k = literal_kind(x);
                b.iter()
                    .all(|y| k != literal_kind(y) || (matches!(k, 2 | 5) && x != y))
            })
        };
        let strict = |id: NodeId| !inferred.contains(&id);
        let mut pair = |a: NodeId, b: NodeId| match (text(a), text(b)) {
            (Some(x), Some(y)) => pay(x.len() + y.len()) && pay(texts(x, y)) && differ(x, y),
            (Some(x), None) => {
                pay(x.len()) && strict(b) && x.iter().all(|x| literal_kind(x) != self.kind(b))
            }
            (None, Some(y)) => {
                pay(y.len()) && strict(a) && y.iter().all(|y| literal_kind(y) != self.kind(a))
            }
            (None, None) if self.kind(a) != self.kind(b) => pay(1) && strict(a) && strict(b),
            (None, None) => {
                let (
                    Node::Object { names, props, .. },
                    Node::Object {
                        names: names_b,
                        props: props_b,
                        ..
                    },
                ) = (&self.nodes[a as usize], &self.nodes[b as usize])
                else {
                    return false;
                };
                names.iter().any(|(name, i)| {
                    // The search compares the name with about this many others.
                    let looks = 1 + names_b.len().checked_ilog2().unwrap_or(0) as usize;
                    if !pay(held(name) * looks) {
                        return false;
                    }
                    let Ok(at) = names_b.binary_search_by(|(n, _)| n.cmp(name)) else {
                        return false;
                    };
                    let (x, must_x) = &props[*i as usize];
                    let (y, must_y) = &props_b[names_b[at].1 as usize];
                    if !(*must_x && *must_y) {
                        return false;
                    }
                    // Constants are at most one alternative, so this ends at the first that is none.
                    self.alternatives(x).iter().all(|x| {
                        (self.alternatives(y).iter()).all(|y| match (text(*x), text(*y)) {
                            (Some(x), Some(y)) => {
                                pay(x.len() + y.len()) && pay(texts(x, y)) && differ(x, y)
                            }
                            _ => false,
                        })
                    })
                })
            }
        };
        let (a, b) = (self.alternatives(&a), self.alternatives(&b));
        a.iter().all(|a| b.iter().all(|b| pair(*a, *b)))
    }
}

struct Compiler<'a> {
    schema: Schema,
    document: &'a Tree,
    /// Nodes of the places that `$ref` names, by the address of the place: there are many ways to write the same pointer. They are
    /// filled in later, so that a schema can contain itself.
    refs: HashMap<*const Tree, NodeId>,
    open: Vec<(NodeId, String, &'a Tree)>,
    /// What counts for `MAX_HELD`.
    held: usize,
    /// What counts for `MAX_WORK`.
    steps: usize,
    /// Alternatives of a `oneOf`, and where it is.
    disjoint: Vec<(Rc<str>, NodeId, NodeId)>,
    /// Nodes whose type was not given, only read from the other keywords.
    inferred: HashSet<NodeId>,
}

/// Keywords that say nothing about which documents fit. `format` is not among them: a client that asks for a date expects one.
const NOTES: [&str; 12] = [
    "title",
    "description",
    "default",
    "example",
    "examples",
    "$schema",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$defs",
    "definitions",
];

/// Whether the keyword says nothing about the values: also `x-…`, the names for extensions, and the address of the whole document.
/// An address further inside would change where a `$ref` below it leads, so it is not a note.
fn is_note(k: &str, at: &str) -> bool {
    NOTES.contains(&k) || k.starts_with("x-") || at == "#" && matches!(k, "$id" | "id")
}

const TYPES: [&str; 7] = [
    "object", "array", "string", "number", "integer", "boolean", "null",
];

/// The type that each keyword speaks about.
const OF_TYPE: [(&str, &str); 12] = [
    ("properties", "object"),
    ("required", "object"),
    ("additionalProperties", "object"),
    ("items", "array"),
    ("minItems", "array"),
    ("maxItems", "array"),
    ("minLength", "string"),
    ("maxLength", "string"),
    ("minimum", "number"),
    ("maximum", "number"),
    ("exclusiveMinimum", "number"),
    ("exclusiveMaximum", "number"),
];

impl<'a> Compiler<'a> {
    fn add(&mut self, node: Node) -> Result<NodeId> {
        if self.schema.nodes.len() >= MAX_NODES {
            return refuse("the schema is too large");
        }
        self.schema.nodes.push(node);
        Ok(self.schema.nodes.len() as NodeId - 1)
    }

    /// Counts work: about one for every entry that is looked at.
    fn pay(&mut self, n: usize) -> Result<()> {
        self.steps = self.steps.saturating_add(n);
        match self.steps > MAX_WORK {
            true => refuse("the schema is too large"),
            false => Ok(()),
        }
    }

    /// Counts what the schema will hold.
    fn hold(&mut self, n: usize) -> Result<()> {
        self.held = self.held.saturating_add(n);
        match self.held > MAX_HELD {
            true => refuse("the schema is too large"),
            false => Ok(()),
        }
    }

    /// The node of the place that `to` names, a JSON pointer in this document.
    fn reference(&mut self, to: &str, at: &str) -> Result<NodeId> {
        if to.len() > MAX_POINTER {
            return refuse(format!("'$ref' at {at} is longer than {MAX_POINTER} bytes"));
        }
        let Some(path) = to.strip_prefix('#') else {
            return refuse(format!(
                "'$ref' at {at} must point into the schema itself, like '#/$defs/name'"
            ));
        };
        self.pay(held(to.as_bytes()))?;
        let mut tree = self.document;
        for step in path.split('/').skip(1) {
            self.pay(match tree {
                Tree::Object(v) => 1 + v.len(),
                _ => 1,
            })?;
            let step = percent_decode(step).replace("~1", "/").replace("~0", "~");
            let next = match tree {
                Tree::Array(v) => step.parse::<usize>().ok().and_then(|i| v.get(i)),
                tree => tree.get(&step),
            };
            let Some(next) = next else {
                return refuse(format!("'$ref' at {at}: there is no {to}"));
            };
            tree = next;
        }
        if !(path.is_empty() || path.starts_with('/')) {
            return refuse(format!("'$ref' at {at}: '{to}' is not a path"));
        }
        if let Some(&id) = self.refs.get(&std::ptr::from_ref(tree)) {
            return Ok(id);
        }
        let id = self.add(Node::Union(vec![]))?;
        self.refs.insert(tree, id);
        self.open.push((id, below(to, ""), tree));
        Ok(id)
    }

    fn value(&mut self, tree: &'a Tree, at: &str) -> Result<NodeId> {
        self.pay(1)?;
        let keys = match tree {
            Tree::Bool(true) => return Ok(ANY),
            Tree::Bool(false) => {
                return refuse(format!("the schema 'false' at {at} allows nothing"))
            }
            Tree::Object(keys) => keys,
            _ => return refuse(format!("the schema at {at} must be an object")),
        };
        self.pay(keys.len())?;
        let keys: Vec<(&'a str, &'a Tree)> = keys
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .filter(|(k, _)| !is_note(k, at))
            .collect();
        // These stand alone.
        for (k, v) in &keys {
            let alone = keys.len() == 1;
            let list = |what: &str| match v {
                Tree::Array(v) if !v.is_empty() => Ok(v),
                _ => refuse(format!("'{what}' at {at} must be a list")),
            };
            match *k {
                "$ref" | "anyOf" | "oneOf" | "allOf" if !alone => {
                    let other = keys.iter().find(|(o, _)| o != k).map_or("", |(o, _)| o);
                    return refuse(format!("'{k}' beside '{other}' at {at} is not supported"));
                }
                "$ref" => match v {
                    Tree::Text(to) => return self.reference(to, at),
                    _ => return refuse(format!("'$ref' at {at} must be a text")),
                },
                "anyOf" | "oneOf" => {
                    let mut ids = Vec::new();
                    for (i, v) in list(k)?.iter().enumerate() {
                        ids.push(self.value(v, &below(at, &format!("/{k}/{i}")))?);
                    }
                    if *k == "oneOf" {
                        let pairs = ids.len() * (ids.len() - 1) / 2;
                        if self.disjoint.len() + pairs > MAX_NODES {
                            return refuse("the schema is too large");
                        }
                        let place: Rc<str> = at.into();
                        for (i, a) in ids.iter().enumerate() {
                            let pairs = ids[..i].iter().map(|b| (place.clone(), *a, *b));
                            self.disjoint.extend(pairs);
                        }
                    }
                    return self.add(Node::Union(ids));
                }
                "allOf" => match &list(k)?[..] {
                    [one] => return self.value(one, &below(at, "/allOf/0")),
                    _ => {
                        return refuse(format!(
                            "'allOf' at {at} with several entries is not supported"
                        ))
                    }
                },
                _ => {}
            }
        }
        let get = |name: &str| keys.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        let known = |k: &str| {
            ["type", "enum", "const"].contains(&k) || OF_TYPE.iter().any(|(name, _)| *name == k)
        };
        if let Some((k, _)) = keys.iter().find(|(k, _)| !known(k)) {
            return refuse(format!("'{k}' at {at} is not supported"));
        }
        // Older drafts have `"required": true` inside a property. It must not be passed over because the type is another.
        if get("required").is_some_and(|r| !matches!(r, Tree::Array(_))) {
            return refuse(format!("'required' at {at} must be a list of names"));
        }
        // Without a type, the keywords tell what is meant.
        let mut types: Vec<&str> = match get("type") {
            Some(Tree::Text(t)) => vec![t],
            Some(Tree::Array(v)) if !v.is_empty() => {
                v.iter().map(|t| t.text().unwrap_or("?")).collect()
            }
            Some(_) => return refuse(format!("'type' at {at} must be a name or a list of names")),
            None => {
                let mut t: Vec<&str> = OF_TYPE
                    .iter()
                    .filter(|(k, _)| get(k).is_some())
                    .map(|(_, t)| *t)
                    .collect();
                t.dedup();
                t
            }
        };
        if let Some(t) = types.iter().find(|t| !TYPES.contains(t)) {
            return refuse(format!("the type '{t}' at {at} is not known"));
        }
        self.pay(types.len())?;
        let mut seen = HashSet::new();
        types.retain(|t| seen.insert(*t));
        let values: Option<Vec<&Tree>> = match (get("enum"), get("const")) {
            (None, None) => None,
            (Some(Tree::Array(v)), None) => Some(v.iter().collect()),
            (None, Some(v)) => Some(vec![v]),
            _ => return refuse(format!("'enum' at {at} must be a list, without 'const'")),
        };
        if let Some(values) = values {
            if let Some((k, _)) = keys
                .iter()
                .find(|(k, _)| !["type", "enum", "const"].contains(k))
            {
                return refuse(format!("'{k}' beside 'enum' at {at} is not supported"));
            }
            let fits = |v: &Tree| {
                types.is_empty()
                    || types.iter().any(|t| match v {
                        Tree::Null => *t == "null",
                        Tree::Bool(_) => *t == "boolean",
                        Tree::Number(n) => {
                            let whole = n.as_f64().is_some_and(|x| x.fract() == 0.0);
                            *t == "number" || (*t == "integer" && whole)
                        }
                        Tree::Text(_) => *t == "string",
                        Tree::Array(_) => *t == "array",
                        Tree::Object(_) => *t == "object",
                    })
            };
            self.pay(values.len())?;
            let mut texts: Vec<Box<[u8]>> = Vec::new();
            for v in values.into_iter().filter(|v| fits(v)) {
                if v.has_vague_number() {
                    return refuse(format!(
                        "'enum' or 'const' at {at} has a whole number of more than 64 bits"
                    ));
                }
                let mut s = String::new();
                v.write(&mut s);
                self.hold(held(s.as_bytes()))?;
                texts.push(s.into_bytes().into());
            }
            texts.sort();
            texts.dedup();
            if texts.is_empty() {
                return refuse(format!("no value of 'enum' at {at} has the 'type'"));
            }
            return self.add(Node::Literal(texts));
        }
        if types.is_empty() {
            return Ok(ANY);
        }
        let mut ids = Vec::new();
        for t in types {
            ids.push(match t {
                "object" => {
                    let node = self.object(
                        get("properties"),
                        get("required"),
                        get("additionalProperties"),
                        at,
                    )?;
                    self.add(node)?
                }
                "array" => {
                    let items = match get("items") {
                        None => ANY,
                        Some(Tree::Array(_)) => {
                            return refuse(format!("'items' at {at} as a list is not supported"))
                        }
                        Some(v) => self.value(v, &below(at, "/items"))?,
                    };
                    let (min, max) = limits(get("minItems"), get("maxItems"), "Items", at)?;
                    self.add(Node::Array { items, min, max })?
                }
                "string" => {
                    let (min, max) = limits(get("minLength"), get("maxLength"), "Length", at)?;
                    self.add(Node::Text { min, max })?
                }
                "boolean" => BOOL,
                "null" => NULL,
                t => {
                    let bound = |k: &str| get(k).map(|v| (k.to_string(), v));
                    let lo = [bound("minimum"), bound("exclusiveMinimum")];
                    let hi = [bound("maximum"), bound("exclusiveMaximum")];
                    let free = lo.iter().chain(&hi).all(Option::is_none);
                    if t == "number" && free {
                        ANY_NUMBER
                    } else {
                        let places = if t == "number" { PLACES } else { 0 };
                        let most = 10i128.pow(DIGITS + u32::from(places)) - 1;
                        let (mut a, mut b) = (-most, most);
                        for (k, v) in lo.into_iter().flatten() {
                            a = a.max(scaled(v, places, true, k.starts_with("ex"), &k, at)?);
                        }
                        for (k, v) in hi.into_iter().flatten() {
                            b = b.min(scaled(v, places, false, k.starts_with("ex"), &k, at)?);
                        }
                        if a > b {
                            return refuse(format!(
                                "no number is between the bounds at {at} (they are read to {places} decimals)"
                            ));
                        }
                        self.add(Node::Number {
                            lo: a,
                            hi: b,
                            places,
                        })?
                    }
                }
            });
        }
        if get("type").is_none() {
            self.inferred.extend(&ids);
        }
        match ids[..] {
            [id] => Ok(id),
            _ => self.add(Node::Union(ids)),
        }
    }

    fn object(
        &mut self,
        properties: Option<&'a Tree>,
        required: Option<&'a Tree>,
        additional: Option<&'a Tree>,
        at: &str,
    ) -> Result<Node> {
        let properties: &[(String, Tree)] = match properties {
            None => &[],
            Some(Tree::Object(v)) => v,
            Some(_) => return refuse(format!("'properties' at {at} must be an object")),
        };
        let mut must: Vec<&str> = match required {
            None => vec![],
            Some(Tree::Array(v)) if v.iter().all(|x| x.text().is_some()) => {
                v.iter().filter_map(Tree::text).collect()
            }
            Some(_) => return refuse(format!("'required' at {at} must be a list of names")),
        };
        let mut wanted = HashSet::new();
        must.retain(|m| wanted.insert(*m));
        for name in properties
            .iter()
            .map(|(name, _)| name.as_str())
            .chain(must.iter().copied())
        {
            self.hold(held(name.as_bytes()))?;
        }
        // A schema that lists its properties means these. Models add nothing useful beside them.
        let extra = match additional {
            None if properties.is_empty() => Some(ANY),
            None | Some(Tree::Bool(false)) => None,
            Some(v) => Some(self.value(v, &below(at, "/additionalProperties"))?),
        };
        let quoted = |name: &str| -> Box<[u8]> {
            serde_json::Value::from(name).to_string().as_bytes()[1..].into()
        };
        let (mut names, mut props) = (Vec::new(), Vec::new());
        for (name, v) in properties {
            let id = self.value(v, &below(at, &format!("/properties/{name}")))?;
            names.push((quoted(name), props.len() as u32));
            props.push((id, wanted.contains(name.as_str())));
        }
        let known: HashSet<&str> = properties.iter().map(|(name, _)| name.as_str()).collect();
        must.retain(|m| !known.contains(m));
        for name in must {
            // With `additionalProperties` absent, a name that is only required may hold anything.
            let id = match (extra, additional) {
                (Some(id), _) => id,
                (None, None) => ANY,
                _ => return refuse(format!("'required' at {at} names '{name}', which 'additionalProperties': false forbids")),
            };
            names.push((quoted(name), props.len() as u32));
            props.push((id, true));
        }
        names.sort();
        let mut due = vec![props.len() as u32; props.len() + 1];
        for i in (0..props.len()).rev() {
            due[i] = if props[i].1 { i as u32 } else { due[i + 1] };
        }
        Ok(Node::Object {
            names,
            props,
            due,
            extra,
        })
    }
}

/// The place `step` below `at`, for messages. Only the end of a long one: it is made anew for every value.
fn below(at: &str, step: &str) -> String {
    let long = at.len().saturating_sub(200);
    match (long..at.len()).find(|&i| at.is_char_boundary(i)) {
        Some(i) if long > 0 => format!("…{}{step}", &at[i..]),
        _ => format!("{at}{step}"),
    }
}

fn percent_decode(s: &str) -> String {
    let (b, mut out, mut i) = (s.as_bytes(), Vec::new(), 0);
    while i < b.len() {
        let hex = |c: Option<&u8>| c.and_then(|c| (*c as char).to_digit(16));
        match (b[i], hex(b.get(i + 1)), hex(b.get(i + 2))) {
            (b'%', Some(x), Some(y)) => {
                out.push((x * 16 + y) as u8);
                i += 3;
            }
            (c, ..) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `min..` and `max..` of `what`, whole numbers from 0.
fn limits(min: Option<&Tree>, max: Option<&Tree>, what: &str, at: &str) -> Result<(u32, u32)> {
    let read = |v: Option<&Tree>, none: u32| match v {
        None => Ok(none),
        Some(Tree::Number(n)) if n.as_u64().is_some_and(|n| n < u64::from(u32::MAX)) => {
            Ok(n.as_u64().unwrap_or(0) as u32)
        }
        Some(_) => refuse(format!(
            "'min{what}' and 'max{what}' at {at} must be whole numbers from 0"
        )),
    };
    let (min, max) = (read(min, 0)?, read(max, u32::MAX)?);
    if min > max {
        return refuse(format!("'min{what}' at {at} is larger than 'max{what}'"));
    }
    Ok((min, max))
}

/// A bound in units of `10^-places`, moved inwards to the next unit.
fn scaled(v: &Tree, places: u8, lower: bool, exclusive: bool, k: &str, at: &str) -> Result<i128> {
    let Tree::Number(n) = v else {
        return refuse(format!("'{k}' at {at} must be a number"));
    };
    let big = || refuse(format!("'{k}' at {at} is too large"));
    // The shortest text that is this number: digits, and where the point is.
    let text = n.to_string();
    let (text, minus) = match text.strip_prefix('-') {
        Some(t) => (t, true),
        None => (&text[..], false),
    };
    let (text, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let digits = format!("{whole}{fraction}");
    let (Ok(x), Ok(e)) = (digits.parse::<i128>(), exponent.parse::<i32>()) else {
        return big();
    };
    let shift = e - fraction.len() as i32 + i32::from(places);
    let x = if minus { -x } else { x };
    let (unit, exact) = if x == 0 {
        (0, true)
    } else if shift >= 0 {
        if shift > 27 {
            return big();
        }
        match x.checked_mul(10i128.pow(shift as u32)) {
            Some(x) => (x, true),
            None => return big(),
        }
    } else if shift < -38 {
        (if x < 0 { -1 } else { 0 }, false)
    } else {
        let d = 10i128.pow(-shift as u32);
        (x.div_euclid(d), x.rem_euclid(d) == 0)
    };
    if unit.abs() >= 10i128.pow(DIGITS + u32::from(places)) {
        return big();
    }
    // A reader may round a number with many digits onto the bound.
    if exclusive && places > 0 && unit.abs() >= 1_000_000 * 10i128.pow(u32::from(places)) {
        return refuse(format!(
            "'{k}' at {at} is only supported below a million; use an inclusive bound"
        ));
    }
    // `unit` is rounded down.
    Ok(match (lower, exact) {
        (true, true) => unit + i128::from(exclusive),
        (true, false) => unit + 1,
        (false, true) => unit - i128::from(exclusive),
        (false, false) => unit,
    })
}
