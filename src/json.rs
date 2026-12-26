//! Answers in JSON: which tokens may come next.
//!
//! [`Json`] reads a document byte by byte and refuses a byte that no document of its [`Schema`] could have there. [`Tokens`] knows
//! the bytes of every token. The sampler asks it before a token is chosen, so a finished answer always parses and fits the schema.
//! It is not a promise about the content.
//!
//! From every place that can be reached, some single byte leads on, and every byte that JSON needs is a token of its own (the
//! tokenizer is checked for that). So there is always a token to choose.

use std::sync::Arc;

use crate::error::{MiError, Result};
use crate::schema::{Node, NodeId, Schema, MAX_DEPTH};

/// Limits that keep a model from going on for ever without getting anywhere, and numbers in the range of a double.
const MAX_SPACE: u8 = 32;
const MAX_DIGITS: u8 = 20;
const MAX_EXPONENT: u8 = 2;
/// Ways to read the document that are kept at the same time (alternatives of a schema that begin alike). Those beyond are
/// dropped; the others can be finished just as well.
pub(crate) const MAX_THREADS: usize = 32;
/// No frame.
const NONE: u32 = u32::MAX;

/// The place in a string.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    /// Between characters.
    Ready,
    /// In a character: so many bytes to come, and the first and last value that the next one may have.
    More(u8, u8, u8),
    Escape,
    /// In `\uXXXX`: digits read, and whether the first was `d` (a surrogate half if 8 or more follows).
    Hex(u8, bool),
}

impl Part {
    /// Reads a byte that does not close the string. Also tells whether it begins a character.
    fn push(self, b: u8) -> Option<(Part, bool)> {
        use Part::*;
        let begins = self == Ready;
        let next = match (self, b) {
            (Ready, b'"') => return None,
            (Ready, b'\\') => Escape,
            (Ready, 0x20..=0x7f) => Ready,
            // The ranges leave out what is not UTF-8: longer forms than needed, surrogates, and values above U+10FFFF.
            (Ready, 0xc2..=0xdf) => More(1, 0x80, 0xbf),
            (Ready, 0xe0) => More(2, 0xa0, 0xbf),
            (Ready, 0xed) => More(2, 0x80, 0x9f),
            (Ready, 0xe1..=0xef) => More(2, 0x80, 0xbf),
            (Ready, 0xf0) => More(3, 0x90, 0xbf),
            (Ready, 0xf1..=0xf3) => More(3, 0x80, 0xbf),
            (Ready, 0xf4) => More(3, 0x80, 0x8f),
            (More(1, a, z), b) if (a..=z).contains(&b) => Ready,
            (More(n, a, z), b) if (a..=z).contains(&b) => More(n - 1, 0x80, 0xbf),
            (Escape, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Ready,
            (Escape, b'u') => Hex(0, false),
            (Hex(1, true), b'8' | b'9' | b'a'..=b'f' | b'A'..=b'F') => return None,
            (Hex(3, _), b) if b.is_ascii_hexdigit() => Ready,
            (Hex(n, _), b) if b.is_ascii_hexdigit() => {
                Hex(n + 1, n == 0 && b.eq_ignore_ascii_case(&b'd'))
            }
            _ => return None,
        };
        Some((next, begins))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum At {
    /// Before the opening brace.
    Start,
    /// After `{`: a name or `}`.
    FirstName,
    /// After a comma in an object.
    Name,
    /// In a name of the schema: the names `lo..hi` begin with the `pos` bytes read.
    Known {
        lo: u32,
        hi: u32,
        pos: u32,
    },
    /// In any other name. The same names begin like it, so it may not end as one of them.
    Free {
        lo: u32,
        hi: u32,
        pos: u32,
        part: Part,
    },
    /// After a name.
    Colon,
    /// After `[`: a value or `]`.
    FirstValue,
    Value,
    /// After a value: a comma or the end of what holds it.
    After,
    /// In a string value.
    Text(Part),
    /// In one of the texts `lo..hi` of a literal, which begin with the `pos` bytes read.
    Literal {
        lo: u32,
        hi: u32,
        pos: u32,
    },
    /// In a number with bounds: its amount so far in units of its last decimal, its digits before the point, and after it.
    Bounded {
        minus: bool,
        amount: i128,
        whole: u8,
        decimals: Option<u8>,
    },
    Minus,
    /// A leading zero, which no digit may follow.
    Zero,
    Int(u8),
    Dot,
    Fraction(u8),
    E,
    Sign,
    Exponent(u8),
    End,
}

/// An open object or array.
#[derive(Debug, Clone, Copy)]
struct Frame {
    /// What holds it, or [`NONE`].
    up: u32,
    node: NodeId,
    /// Object: names of the schema before this one are written or left out. Array: values begun.
    done: u32,
    depth: u32,
    /// Of all this and of what is around it, so that frames that say different things are told apart at once.
    hash: u64,
}

/// One way to read the document so far.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Thread {
    at: At,
    /// The innermost frame.
    top: u32,
    /// The value that is being read, or comes next.
    node: NodeId,
    /// Characters of the string.
    count: u32,
    space: u8,
}

/// The place in a JSON document that is being written.
#[derive(Debug, Clone)]
pub struct Json {
    schema: Arc<Schema>,
    threads: Vec<Thread>,
    /// Never changed, only added to: threads share them.
    frames: Vec<Frame>,
}

impl Default for Json {
    /// Any object.
    fn default() -> Self {
        Self::new(Arc::new(Schema::any_object()))
    }
}

impl Json {
    /// Before the first byte of a document of `schema`.
    pub fn new(schema: Arc<Schema>) -> Self {
        let start = Thread {
            at: At::Start,
            top: NONE,
            node: schema.root,
            count: 0,
            space: 0,
        };
        Self {
            schema,
            threads: vec![start],
            frames: Vec::new(),
        }
    }

    /// The object is closed.
    pub fn is_complete(&self) -> bool {
        self.threads.first().is_some_and(|t| t.at == At::End)
    }

    /// Reads one byte. `false`: it cannot stand here, and the state is of no use any more.
    pub fn push(&mut self, b: u8) -> bool {
        let n = self.threads.len();
        self.read(0, n, b);
        self.threads.drain(..n);
        !self.threads.is_empty()
    }

    /// Reads `b` in each of the threads `from..to` and appends what becomes of them, once each.
    fn read(&mut self, from: usize, to: usize, b: u8) {
        for i in from..to {
            let mut w = Reader {
                schema: &self.schema,
                threads: &mut self.threads,
                frames: &mut self.frames,
            };
            let t = w.threads[i];
            w.step(t, b);
        }
        let mut n = to;
        for i in to..self.threads.len() {
            let t = self.threads[i];
            let same = |x: &Thread| {
                let there = Thread { top: t.top, ..*x };
                there == t && self.same_frames(x.top, t.top)
            };
            if n - to < MAX_THREADS && !self.threads[to..n].iter().any(same) {
                self.threads[n] = t;
                n += 1;
            }
        }
        self.threads.truncate(n);
    }

    /// Whether two frames, and all around them, say the same. Threads that came the same way have a copy each.
    fn same_frames(&self, mut a: u32, mut b: u32) -> bool {
        while a != b {
            let (Some(x), Some(y)) = (self.frames.get(a as usize), self.frames.get(b as usize))
            else {
                return false; // one of them is `NONE`
            };
            if (x.hash, x.node, x.done, x.depth) != (y.hash, y.node, y.done, y.depth) {
                return false;
            }
            (a, b) = (x.up, y.up);
        }
        true
    }

    /// Drops the frames that no thread needs any more.
    fn tidy(&mut self) {
        let old = std::mem::take(&mut self.frames);
        let mut moved = std::collections::HashMap::new();
        for t in &mut self.threads {
            // From the innermost frame outwards, then back.
            let (mut way, mut f) = (Vec::new(), t.top);
            while f != NONE && !moved.contains_key(&f) {
                way.push(f);
                f = old[f as usize].up;
            }
            for f in way.into_iter().rev() {
                let mut frame = old[f as usize];
                frame.up = moved.get(&frame.up).copied().unwrap_or(NONE);
                moved.insert(f, self.frames.len() as u32);
                self.frames.push(frame);
            }
            t.top = moved.get(&t.top).copied().unwrap_or(NONE);
        }
    }
}

/// Reads one byte in one thread.
struct Reader<'a> {
    schema: &'a Schema,
    threads: &'a mut Vec<Thread>,
    frames: &'a mut Vec<Frame>,
}

/// The names or texts of `lo..hi` whose byte `pos` is `b`. All of them begin alike before it, and they are sorted.
fn narrow<'a>(
    of: impl Fn(u32) -> &'a [u8],
    (lo, hi, pos): (u32, u32, u32),
    b: u8,
) -> Option<(u32, u32)> {
    // A text that ended here comes before those that go on.
    let first = |mut a: u32, mut z: u32, above: &dyn Fn(Option<u8>) -> bool| {
        while a < z {
            let mid = a + (z - a) / 2;
            if above(of(mid).get(pos as usize).copied()) {
                z = mid;
            } else {
                a = mid + 1;
            }
        }
        a
    };
    let a = first(lo, hi, &|x| x >= Some(b));
    let z = first(a, hi, &|x| x > Some(b));
    (a < z).then_some((a, z))
}

impl Reader<'_> {
    fn go(&mut self, t: Thread, at: At) {
        self.threads.push(Thread { at, space: 0, ..t });
    }

    fn frame(&mut self, mut f: Frame) -> u32 {
        f.hash = self.frames.get(f.up as usize).map_or(0, |up| up.hash);
        for x in [f.node, f.done, f.depth] {
            f.hash = (f.hash ^ u64::from(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            f.hash ^= f.hash >> 32;
        }
        self.frames.push(f);
        self.frames.len() as u32 - 1
    }

    fn step(&mut self, mut t: Thread, b: u8) {
        let s = self.schema;
        let space = matches!(b, b' ' | b'\n' | b'\r' | b'\t');
        // A number, and a literal, ends with the byte after it.
        if (space || matches!(b, b',' | b'}' | b']')) && self.may_end(&t) {
            t.at = At::After;
        }
        use At::*;
        let between = matches!(t.at, FirstName | Name | Colon | FirstValue | Value | After);
        if between && space {
            if t.space < MAX_SPACE {
                t.space += 1;
                self.threads.push(t);
            }
            return;
        }
        match (t.at, b) {
            (Start | Value, b) => self.begin(t, t.node, b),
            (FirstName, b'}') if self.may_close(t.top) => self.close(t),
            (After, b'}' | b']') if self.closes(t.top) == b && self.may_close(t.top) => {
                self.close(t)
            }
            (After, b',') => {
                let f = self.frames[t.top as usize];
                match &s.nodes[f.node as usize] {
                    Node::Object { .. } => {
                        if self.has_name(&f) {
                            self.go(t, Name);
                        }
                    }
                    Node::Array { items, max, .. } if f.done < *max => self.item(t, f, *items),
                    _ => {}
                }
            }
            (FirstName | Name, b'"') => {
                let f = self.frames[t.top as usize];
                let Node::Object { names, extra, .. } = &s.nodes[f.node as usize] else {
                    return;
                };
                let (lo, hi, pos) = (0, names.len() as u32, 0);
                if self.any_allowed(&f, lo, hi) {
                    self.go(t, Known { lo, hi, pos });
                }
                if extra.is_some_and(|x| self.extra_allowed(&f, x)) {
                    let part = Part::Ready;
                    self.go(t, Free { lo, hi, pos, part });
                }
            }
            (Known { lo, hi, pos }, b) => {
                let f = self.frames[t.top as usize];
                let Node::Object { names, props, .. } = &s.nodes[f.node as usize] else {
                    return;
                };
                let Some((lo, hi)) = narrow(|i| &names[i as usize].0, (lo, hi, pos), b) else {
                    return;
                };
                if !self.any_allowed(&f, lo, hi) {
                    return;
                }
                let (name, place) = &names[lo as usize];
                if name.len() as u32 > pos + 1 {
                    return self.go(
                        t,
                        Known {
                            lo,
                            hi,
                            pos: pos + 1,
                        },
                    );
                }
                // The closing quote.
                t.top = self.frame(Frame {
                    done: place + 1,
                    ..f
                });
                t.node = props[*place as usize].0;
                self.go(t, Colon);
            }
            (Free { lo, hi, pos, part }, b) => {
                let f = self.frames[t.top as usize];
                let Node::Object {
                    names,
                    props,
                    extra: Some(extra),
                    ..
                } = &s.nodes[f.node as usize]
                else {
                    return;
                };
                let same = narrow(|i| &names[i as usize].0, (lo, hi, pos), b);
                if part == Part::Ready && b == b'"' {
                    if same.is_none() {
                        t.top = self.frame(Frame {
                            done: props.len() as u32,
                            ..f
                        });
                        t.node = *extra;
                        self.go(t, Colon);
                    }
                    return;
                }
                // A name of the schema must not be written in another way.
                if !names.is_empty() && part == Part::Escape && matches!(b, b'u' | b'/') {
                    return;
                }
                if let Some((part, _)) = part.push(b) {
                    let (lo, hi) = same.unwrap_or((0, 0));
                    let pos = pos + 1;
                    self.go(t, Free { lo, hi, pos, part });
                }
            }
            (Colon, b':') => self.go(t, Value),
            (FirstValue, b']') if self.may_close(t.top) => self.close(t),
            (FirstValue, b) => {
                let f = self.frames[t.top as usize];
                if let Node::Array {
                    items, max: 1.., ..
                } = &s.nodes[f.node as usize]
                {
                    t.top = self.frame(Frame { done: 1, ..f });
                    self.begin(t, *items, b);
                }
            }
            (Text(Part::Ready), b'"') => {
                if matches!(&s.nodes[t.node as usize], Node::Text { min, .. } if t.count >= *min) {
                    t.count = 0;
                    self.go(t, After);
                }
            }
            (Text(part), b) => {
                let Node::Text { max, .. } = &s.nodes[t.node as usize] else {
                    return;
                };
                if let Some((part, begins)) = part.push(b) {
                    // Without a limit, two threads that differ in the count are the same.
                    if begins && *max < u32::MAX || begins && self.min_open(&t) {
                        if t.count >= *max {
                            return;
                        }
                        t.count += 1;
                    }
                    self.go(t, Text(part));
                }
            }
            (Literal { lo, hi, pos }, b) => {
                let Node::Literal(texts) = &s.nodes[t.node as usize] else {
                    return;
                };
                if let Some((lo, hi)) = narrow(|i| &texts[i as usize], (lo, hi, pos), b) {
                    let pos = pos + 1;
                    self.go(t, Literal { lo, hi, pos });
                }
            }
            (at @ Bounded { .. }, b) => {
                if let Some(at) = self.bounded(t.node, at, b) {
                    self.go(t, at);
                }
            }
            (Minus, b'0') => self.go(t, Zero),
            (Minus, b'1'..=b'9') => self.go(t, Int(1)),
            (Int(n), b'0'..=b'9') if n < MAX_DIGITS => self.go(t, Int(n + 1)),
            (Zero | Int(_), b'.') => self.go(t, Dot),
            (Dot, b'0'..=b'9') => self.go(t, Fraction(1)),
            (Fraction(n), b'0'..=b'9') if n < MAX_DIGITS => self.go(t, Fraction(n + 1)),
            (Zero | Int(_) | Fraction(_), b'e' | b'E') => self.go(t, E),
            (E, b'+' | b'-') => self.go(t, Sign),
            (E | Sign, b'0'..=b'9') => self.go(t, Exponent(1)),
            (Exponent(n), b'0'..=b'9') if n < MAX_EXPONENT => self.go(t, Exponent(n + 1)),
            _ => {}
        }
    }

    /// Whether the string still needs characters.
    fn min_open(&self, t: &Thread) -> bool {
        matches!(&self.schema.nodes[t.node as usize], Node::Text { min, .. } if t.count < *min)
    }

    /// Whether the value may end before the next byte. (A string ends with its quote.)
    fn may_end(&self, t: &Thread) -> bool {
        match t.at {
            At::Zero | At::Int(_) | At::Fraction(_) | At::Exponent(_) => true,
            At::Literal { lo, pos, .. } => match &self.schema.nodes[t.node as usize] {
                Node::Literal(texts) => texts[lo as usize].len() as u32 == pos,
                _ => false,
            },
            At::Bounded {
                minus,
                amount,
                whole,
                decimals,
            } => match &self.schema.nodes[t.node as usize] {
                Node::Number { lo, hi, .. } => {
                    let x = if minus { -amount } else { amount };
                    whole > 0 && decimals != Some(0) && (*lo..=*hi).contains(&x)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn depth(&self, top: u32) -> u32 {
        self.frames.get(top as usize).map_or(0, |f| f.depth)
    }

    /// Whether a value of `node` can be finished at this depth.
    fn fits(&self, depth: u32, node: NodeId) -> bool {
        self.schema.need[node as usize]
            .checked_add(depth)
            .is_some_and(|d| d <= MAX_DEPTH)
    }

    /// Begins a value of `node` with `b`.
    fn begin(&mut self, mut t: Thread, node: NodeId, b: u8) {
        let depth = self.depth(t.top);
        if !self.fits(depth, node) {
            return;
        }
        let s = self.schema;
        t.node = node;
        t.count = 0;
        let inside = Frame {
            up: t.top,
            node,
            done: 0,
            depth: depth + 1,
            hash: 0,
        };
        match (&s.nodes[node as usize], b) {
            (Node::Union(v), b) => {
                for id in v {
                    self.begin(t, *id, b);
                }
            }
            (Node::Object { .. }, b'{') => {
                t.top = self.frame(inside);
                self.go(t, At::FirstName);
            }
            (Node::Array { .. }, b'[') => {
                t.top = self.frame(inside);
                self.go(t, At::FirstValue);
            }
            (Node::Text { .. }, b'"') => self.go(t, At::Text(Part::Ready)),
            (Node::Literal(texts), b) => {
                let all = (0, texts.len() as u32, 0);
                if let Some((lo, hi)) = narrow(|i| &texts[i as usize], all, b) {
                    self.go(t, At::Literal { lo, hi, pos: 1 });
                }
            }
            (Node::AnyNumber, b'-') => self.go(t, At::Minus),
            (Node::AnyNumber, b'0') => self.go(t, At::Zero),
            (Node::AnyNumber, b'1'..=b'9') => self.go(t, At::Int(1)),
            (Node::Number { .. }, b) => {
                let start = At::Bounded {
                    minus: false,
                    amount: 0,
                    whole: 0,
                    decimals: None,
                };
                if let Some(at) = self.bounded(node, start, b) {
                    self.go(t, at);
                }
            }
            _ => {}
        }
    }

    /// A number with bounds after one more byte, if some number that begins like this is within them.
    fn bounded(&self, node: NodeId, at: At, b: u8) -> Option<At> {
        let At::Bounded {
            minus,
            amount,
            whole,
            decimals,
        } = at
        else {
            return None;
        };
        let Node::Number { lo, hi, places } = self.schema.nodes[node as usize] else {
            return None;
        };
        let unit = |decimals: u8| 10i128.pow(u32::from(places - decimals));
        // Amounts between `from` and `from + size - 1` can still come out.
        let meets = |minus: bool, from: i128, size: i128| {
            let (a, z) = (from, from + size - 1);
            if minus {
                -z <= hi && -a >= lo
            } else {
                a <= hi && z >= lo
            }
        };
        let digits = |x: i128| x.checked_ilog10().map_or(1, |n| n + 1);
        // `amount` before the point, which may get more digits.
        let whole_fits = |minus: bool, amount: i128| {
            let (mut from, mut size) = (amount, unit(0));
            // Bounds have at most as many digits as numbers may have.
            let most = digits(lo.unsigned_abs().max(hi.unsigned_abs()) as i128);
            loop {
                if meets(minus, from, size) {
                    return true;
                }
                if amount == 0 || digits(from) > most {
                    return false;
                }
                (from, size) = (from * 10, size * 10);
            }
        };
        let (minus, amount, whole, decimals) = match (b, decimals) {
            (b'-', None) if whole == 0 && !minus => {
                let any = (0..10).any(|d| whole_fits(true, d * unit(0)));
                return any.then_some(At::Bounded {
                    minus: true,
                    amount: 0,
                    whole: 0,
                    decimals: None,
                });
            }
            (b'0'..=b'9', None) => {
                if whole > 0 && amount == 0 {
                    return None; // after a leading zero
                }
                let x = amount * 10 + i128::from(b - b'0') * unit(0);
                if !whole_fits(minus, x) {
                    return None;
                }
                (minus, x, whole + 1, None)
            }
            (b'.', None) if whole > 0 && places > 0 && meets(minus, amount, unit(0)) => {
                (minus, amount, whole, Some(0))
            }
            (b'0'..=b'9', Some(n)) if n < places => {
                let x = amount + i128::from(b - b'0') * unit(n + 1);
                if !meets(minus, x, unit(n + 1)) {
                    return None;
                }
                (minus, x, whole, Some(n + 1))
            }
            _ => return None,
        };
        Some(At::Bounded {
            minus,
            amount,
            whole,
            decimals,
        })
    }

    /// The next value of an array.
    fn item(&mut self, mut t: Thread, f: Frame, items: NodeId) {
        if self.fits(f.depth, items) {
            t.top = self.frame(Frame {
                // Without a limit, only whether there are enough matters.
                done: f.done.saturating_add(1),
                ..f
            });
            t.node = items;
            self.go(t, At::Value);
        }
    }

    /// Whether one of the names `lo..hi` may come now: it is not behind, nothing before it is missing, and its value can be finished.
    fn any_allowed(&self, f: &Frame, lo: u32, hi: u32) -> bool {
        match &self.schema.nodes[f.node as usize] {
            Node::Object {
                names, props, due, ..
            } => {
                let now = f.done..=due[f.done as usize];
                names[lo as usize..hi as usize]
                    .iter()
                    .any(|(_, i)| now.contains(i) && self.fits(f.depth, props[*i as usize].0))
            }
            _ => false,
        }
    }

    /// Whether other names than those of the schema may come now, with values of `extra`.
    fn extra_allowed(&self, f: &Frame, extra: NodeId) -> bool {
        self.nothing_missing(f) && self.fits(f.depth, extra)
    }

    fn has_name(&self, f: &Frame) -> bool {
        match &self.schema.nodes[f.node as usize] {
            Node::Object { names, extra, .. } => {
                extra.is_some_and(|x| self.extra_allowed(f, x))
                    || self.any_allowed(f, 0, names.len() as u32)
            }
            _ => false,
        }
    }

    fn nothing_missing(&self, f: &Frame) -> bool {
        match &self.schema.nodes[f.node as usize] {
            Node::Object { props, due, .. } => due[f.done as usize] == props.len() as u32,
            _ => false,
        }
    }

    fn may_close(&self, top: u32) -> bool {
        let f = &self.frames[top as usize];
        match &self.schema.nodes[f.node as usize] {
            Node::Array { min, .. } => f.done >= *min,
            _ => self.nothing_missing(f),
        }
    }

    /// The byte that ends the frame.
    fn closes(&self, top: u32) -> u8 {
        let f = &self.frames[top as usize];
        match &self.schema.nodes[f.node as usize] {
            Node::Array { .. } => b']',
            _ => b'}',
        }
    }

    fn close(&mut self, mut t: Thread) {
        t.top = self.frames[t.top as usize].up;
        (t.node, t.count) = (0, 0);
        let at = if t.top == NONE { At::End } else { At::After };
        self.go(t, at);
    }
}

/// The bytes of every token of a vocabulary.
pub struct Tokens {
    /// All of them, one after the other.
    text: Vec<u8>,
    /// Where each token begins and ends in `text`; empty for a token that is not text.
    at: Vec<(u32, u32)>,
    /// The tokens that are text, sorted by their bytes, so that those that begin alike are neighbours.
    sorted: Vec<Entry>,
    stop: Vec<u32>,
}

struct Entry {
    id: u32,
    /// Bytes that it shares with the one before.
    shared: u16,
    /// Its characters, if all can stand in a string as they are; else 0.
    plain: u16,
}

impl Tokens {
    pub fn new(bytes: Vec<Option<Box<[u8]>>>, stop: Vec<u32>) -> Self {
        let (mut text, mut at) = (Vec::new(), Vec::new());
        for b in &bytes {
            let from = text.len() as u32;
            text.extend_from_slice(b.as_deref().unwrap_or_default());
            at.push((from, text.len() as u32));
        }
        let of = |id: u32| bytes[id as usize].as_deref().unwrap_or_default();
        let mut ids: Vec<u32> = (0..bytes.len() as u32)
            .filter(|&i| !of(i).is_empty())
            .collect();
        ids.sort_by(|a, b| of(*a).cmp(of(*b)));
        let mut before: &[u8] = &[];
        let sorted = ids
            .into_iter()
            .map(|id| {
                let b = of(id);
                let shared = before.iter().zip(b).take_while(|(x, y)| x == y).count();
                before = b;
                let mut part = Some((Part::Ready, false));
                let mut chars = 0u16;
                for &b in b {
                    part = part.and_then(|(p, _)| p.push(b).filter(|(p, _)| *p != Part::Escape));
                    chars += u16::from(part.is_some_and(|(_, begins)| begins));
                }
                Entry {
                    id,
                    shared: shared.min(u16::MAX as usize) as u16,
                    plain: match part {
                        Some((Part::Ready, _)) => chars,
                        _ => 0,
                    },
                }
            })
            .collect();
        Self {
            text,
            at,
            sorted,
            stop,
        }
    }

    fn bytes(&self, id: u32) -> &[u8] {
        let (a, b) = self.at.get(id as usize).copied().unwrap_or_default();
        &self.text[a as usize..b as usize]
    }

    /// The place after token `id`, or `None` if it may not come at `json`. After the end of the object, only a token that ends the
    /// answer may come.
    pub fn next(&self, json: &Json, id: u32) -> Option<Json> {
        if json.is_complete() {
            return self.stop.contains(&id).then(|| json.clone());
        }
        let bytes = self.bytes(id);
        let mut json = json.clone();
        if bytes.is_empty() || !bytes.iter().all(|&b| json.push(b)) {
            return None;
        }
        if json.frames.len() > 256 {
            json.tidy();
        }
        Some(json)
    }

    /// Makes every token impossible that may not come at `json`.
    pub fn mask(&self, json: &Json, logits: &mut [f32]) -> Result<()> {
        let mut allowed = vec![false; logits.len()];
        let mut allow = |id: u32| {
            if let Some(a) = allowed.get_mut(id as usize) {
                *a = true;
            }
        };
        if json.is_complete() {
            self.stop.iter().for_each(|&id| allow(id));
        } else {
            self.walk(json, &mut allow);
        }
        let mut left = false;
        for (l, a) in logits.iter_mut().zip(&allowed) {
            if !a {
                *l = f32::NEG_INFINITY;
            }
            left |= *l > f32::NEG_INFINITY;
        }
        match left {
            true => Ok(()),
            false => Err(MiError::Tokenizer(
                "no token of this model can continue the JSON answer".into(),
            )),
        }
    }

    /// Calls `allow` for every token that may come at `json`, which is not complete.
    fn walk(&self, json: &Json, allow: &mut impl FnMut(u32)) {
        // Characters that may still come if this can be the inside of a string or of a name that the schema does not have (only
        // its closing quote is compared with the names of the schema). One way to read the document is enough.
        let room = (json.threads.iter())
            .map(|t| match (t.at, &json.schema.nodes[t.node as usize]) {
                (
                    At::Free {
                        part: Part::Ready, ..
                    },
                    _,
                ) => u32::MAX,
                (At::Text(Part::Ready), Node::Text { max: u32::MAX, .. }) => u32::MAX,
                (At::Text(Part::Ready), Node::Text { max, .. }) => max - t.count,
                _ => 0,
            })
            .max()
            .unwrap_or(0);
        let mut json = json.clone();
        // Threads and frames after each byte of the last token that was read: `ends[n]` after `n` bytes.
        let mut ends = vec![(json.threads.len(), json.frames.len())];
        let mut starts = vec![0];
        // Bytes that the last token read shares with this one, and the length at which it could not go on.
        let (mut common, mut dead) = (usize::MAX, usize::MAX);
        for e in &self.sorted {
            common = common.min(e.shared as usize);
            if e.plain > 0 && u32::from(e.plain) <= room {
                allow(e.id);
                continue;
            }
            if common > dead {
                continue; // the byte that stopped the other stops this one
            }
            let bytes = self.bytes(e.id);
            let from = common.min(ends.len() - 1);
            ends.truncate(from + 1);
            starts.truncate(from + 1);
            json.threads.truncate(ends[from].0);
            json.frames.truncate(ends[from].1);
            dead = usize::MAX;
            for (n, &b) in bytes.iter().enumerate().skip(from) {
                let to = json.threads.len();
                json.read(starts[n], to, b);
                if json.threads.len() == to {
                    dead = n;
                    break;
                }
                starts.push(to);
                ends.push((json.threads.len(), json.frames.len()));
            }
            common = usize::MAX;
            if dead == usize::MAX {
                allow(e.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Option<bool> {
        let mut j = Json::default();
        let ok = text.bytes().all(|b| j.push(b));
        ok.then(|| j.is_complete())
    }

    #[test]
    fn takes_objects_and_nothing_else() {
        for t in [
            "{}",
            "{ }",
            r#"{"a":1}"#,
            r#"{"a": [1, -0.5, 2e10, 0, 1.25E-7, []], "b": {"c": null}, "": [true, false, {}]}"#,
            r#"{"a\"\\\/\b\f\n\r\t\u00e9\uD7ff": "é漢🙂"}"#,
            "{\n  \"a\" : [\n    1\n  ]\n}",
        ] {
            assert_eq!(read(t), Some(true), "{t}");
            serde_json::from_str::<serde_json::Value>(t).unwrap();
            // Every beginning of it is a beginning.
            for (n, _) in t.char_indices() {
                assert_eq!(read(&t[..n]), Some(false), "{}", &t[..n]);
            }
        }
        for t in [
            " {",
            "[",
            "1",
            "{,",
            "{]",
            "{a",
            "{1",
            r#"{"a"}"#,
            r#"{"a" 1"#,
            r#"{"a":}"#,
            r#"{"a":1,}"#,
            r#"{"a":[1,]"#,
            r#"{"a":[}"#,
            r#"{"a":[1}"#,
            r#"{"a":{]"#,
            r#"{"a":01"#,
            r#"{"a":-}"#,
            r#"{"a":1.}"#,
            r#"{"a":1e}"#,
            r#"{"a":1 2"#,
            r#"{"a":+1"#,
            r#"{"a":.5"#,
            r#"{"a":tru}"#,
            r#"{"a":nul "#,
            r#"{"a":"\x"#,
            r#"{"a":"\u00g"#,
            r#"{"a":"\ud8"#,
            "{\"a\":\"\n",
            "{\"a\":\"\t",
            "{}}",
            "{} ",
            "{}{",
        ] {
            assert_eq!(read(t), None, "{t}");
        }
    }

    /// Whatever a model would like to write, the result parses.
    #[test]
    fn any_choice_of_allowed_tokens_ends_in_valid_json() {
        let mut bytes: Vec<Option<Box<[u8]>>> = (0..=255u8).map(|b| Some([b].into())).collect();
        for t in [
            "{\"", "\":", "\": \"", "\", \"", "}}", "]}", "true", " null", "\\u", "0.", "e+", "é",
            "  ", "[[",
        ] {
            bytes.push(Some(t.as_bytes().into()));
        }
        bytes.push(None);
        let stop = bytes.len() as u32;
        bytes.push(None);
        let tokens = Tokens::new(bytes.clone(), vec![stop]);
        let mut x = 1u64;
        let mut random = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let (mut lengths, mut depth) = (0, 0);
        for _ in 0..3000 {
            let (mut json, mut text) = (Json::default(), Vec::new());
            // At first anything; later the ends of things are likelier, so that it comes to an end.
            for step in 0.. {
                let mut logits: Vec<f32> = (0..bytes.len()).map(|_| random(1000) as f32).collect();
                if step > 40 {
                    for b in *b"\"}]e0" {
                        logits[b as usize] += 2000.0;
                    }
                }
                tokens.mask(&json, &mut logits).unwrap();
                let id = crate::sampling::argmax(&logits);
                json = tokens.next(&json, id).unwrap();
                depth = depth.max(json.frames.iter().map(|f| f.depth).max().unwrap_or(0));
                if id == stop {
                    break;
                }
                text.extend_from_slice(bytes[id as usize].as_deref().unwrap());
                assert!(step < 5000, "{}", String::from_utf8_lossy(&text));
            }
            assert!(json.is_complete());
            let text = String::from_utf8_lossy(&text);
            let v: serde_json::Value =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
            assert!(v.is_object());
            lengths += text.len();
        }
        assert!(lengths > 3000 * 10 && depth > 5, "{lengths} {depth}");
    }

    use serde_json::{json, Value};

    /// Takes text too, because `json!` sorts names.
    fn compile(schema: &impl ToString) -> Result<Json> {
        let tree = serde_json::from_str(&schema.to_string()).unwrap();
        Ok(Json::new(Arc::new(Schema::new(&tree)?)))
    }

    /// Written without looking at the matcher: whether `v` fits `schema`, for the keywords that are supported.
    fn fits(v: &Value, schema: &Value, root: &Value) -> bool {
        let Value::Object(s) = schema else {
            return schema == &json!(true);
        };
        let same = |a: &Value, b: &Value| match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => a == b,
        };
        s.iter().all(|(k, x)| match (k.as_str(), v) {
            ("type", _) => {
                let is = |t: &Value| match t.as_str().unwrap() {
                    "object" => v.is_object(),
                    "array" => v.is_array(),
                    "string" => v.is_string(),
                    "number" => v.is_number(),
                    "integer" => v.as_f64().is_some_and(|x| x.fract() == 0.0),
                    "boolean" => v.is_boolean(),
                    "null" => v.is_null(),
                    t => panic!("{t}"),
                };
                x.as_array().map_or_else(|| is(x), |t| t.iter().any(is))
            }
            ("properties", Value::Object(v)) => {
                (v.iter()).all(|(k, v)| x.get(k).is_none_or(|x| fits(v, x, root)))
            }
            ("required", Value::Object(v)) => {
                let mut names = x.as_array().unwrap().iter();
                names.all(|n| v.contains_key(n.as_str().unwrap()))
            }
            ("additionalProperties", Value::Object(v)) => v.iter().all(|(k, v)| {
                s.get("properties").is_some_and(|p| p.get(k).is_some()) || fits(v, x, root)
            }),
            ("items", Value::Array(v)) => v.iter().all(|v| fits(v, x, root)),
            ("minItems", Value::Array(v)) => v.len() as u64 >= x.as_u64().unwrap(),
            ("maxItems", Value::Array(v)) => v.len() as u64 <= x.as_u64().unwrap(),
            ("minLength", Value::String(v)) => v.chars().count() as u64 >= x.as_u64().unwrap(),
            ("maxLength", Value::String(v)) => v.chars().count() as u64 <= x.as_u64().unwrap(),
            ("minimum", Value::Number(v)) => v.as_f64() >= x.as_f64(),
            ("maximum", Value::Number(v)) => v.as_f64() <= x.as_f64(),
            ("exclusiveMinimum", Value::Number(v)) => v.as_f64() > x.as_f64(),
            ("exclusiveMaximum", Value::Number(v)) => v.as_f64() < x.as_f64(),
            ("enum", _) => x.as_array().unwrap().iter().any(|x| same(x, v)),
            ("const", _) => same(x, v),
            ("anyOf" | "allOf", _) => x.as_array().unwrap().iter().any(|x| fits(v, x, root)),
            ("oneOf", _) => {
                let one = x.as_array().unwrap().iter().filter(|x| fits(v, x, root));
                one.count() == 1
            }
            ("$ref", _) => {
                let to = x
                    .as_str()
                    .unwrap()
                    .trim_start_matches('#')
                    .replace("%20", " ");
                fits(v, root.pointer(&to).unwrap(), root)
            }
            _ => true,
        })
    }

    fn schemas() -> Vec<Value> {
        let object = |p: Value, must: Value| json!({"type": "object", "properties": p, "required": must, "additionalProperties": false});
        let of = |v: Value| object(json!({ "v": v }), json!(["v"]));
        vec![
            json!({"type": "object"}),
            object(json!({}), json!([])),
            object(
                json!({"reasoning": {"type": "string"}, "answer": {"type": "integer"}}),
                json!(["reasoning", "answer"]),
            ),
            // Every choice of what may be left out.
            object(
                json!({"a": {"type": "null"}, "ab": {"type": "boolean"}, "b": {}, "é\n\"": {"type": "integer"}}),
                json!(["ab"]),
            ),
            object(json!({"a": {}, "b": {}, "c": {}}), json!([])),
            json!({"type": "object", "properties": {"a": {"type": "integer"}, "ab": {"type": "integer"}}, "additionalProperties": {"type": "string"}}),
            json!({"type": "object", "additionalProperties": {"type": "integer"}}),
            json!({"type": "object", "required": ["x"]}),
            json!({"properties": {"a": {"type": "string", "maxLength": 3}}, "required": ["a", "z"], "additionalProperties": true}),
            of(json!({"type": "string", "minLength": 2, "maxLength": 4})),
            of(json!({"type": "string", "minLength": 3})),
            of(json!({"type": "string", "maxLength": 0})),
            of(
                json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}),
            ),
            of(json!({"type": "array", "maxItems": 0})),
            of(
                json!({"type": "array", "minItems": 1, "items": {"type": "array", "items": {"type": "boolean"}}}),
            ),
            of(
                json!({"enum": [1, 10, 100, "1", "10", "a\"b", null, true, 1.5, [1, {"x": 2}], {}]}),
            ),
            of(json!({"type": ["string", "null"], "enum": ["red", "redder", "green", null]})),
            of(json!({"const": "only"})),
            of(json!({"type": ["integer", "null", "string"], "maxLength": 2, "minimum": 3})),
            of(json!({"type": "integer"})),
            of(json!({"type": "integer", "minimum": -12, "maximum": 105})),
            of(json!({"type": "integer", "exclusiveMinimum": 0})),
            of(json!({"type": "integer", "exclusiveMaximum": -99})),
            of(json!({"type": "integer", "minimum": 7, "maximum": 7})),
            of(json!({"type": "number"})),
            of(json!({"type": "number", "minimum": 0, "maximum": 1})),
            of(json!({"type": "number", "exclusiveMinimum": 0.1, "exclusiveMaximum": 0.2})),
            of(json!({"type": "number", "minimum": -0.05, "maximum": -1e-7})),
            of(json!({"minimum": 1e3})),
            of(json!({"anyOf": [
                object(json!({"kind": {"type": "string"}, "size": {"type": "integer"}}), json!(["kind", "size"])),
                object(json!({"kind": {"type": "string"}, "name": {"type": "string"}}), json!(["kind"])),
                {"type": "integer"}, {"type": "number"},
            ]})),
            of(json!({"oneOf": [
                object(json!({"kind": {"const": "circle"}, "r": {"type": "number"}}), json!(["kind", "r"])),
                object(json!({"kind": {"const": "box"}, "w": {"type": "number"}}), json!(["kind", "w"])),
                {"type": "null"},
            ]})),
            of(json!({"allOf": [{"type": "boolean"}]})),
            json!({"$id": "https://example.com/a", "x-note": 1, "type": "object", "properties": {"x-a": {"type": "null", "x-b": {}}}, "required": ["x-a"], "additionalProperties": false}),
            // A tree, and a list by way of `$defs`.
            json!({"type": "object", "properties": {"left": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}, "n": {"type": "integer"}, "right": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}}, "required": ["left", "n", "right"], "additionalProperties": false}),
            json!({"$ref": "#/$defs/a~1b%20c", "$defs": {
                "a/b c": object(json!({"next": {"$ref": "#/$defs/a~1b%20c"}, "x": {"$ref": "#/$defs/x"}}), json!(["x"])),
                "x": {"type": "string", "maxLength": 1}, "unused": {"pattern": "x"},
            }}),
        ]
    }

    /// Bytes, and tokens that go through several places at once.
    fn vocabulary() -> (Vec<Option<Box<[u8]>>>, u32) {
        let needed =
            |b: &u8| matches!(b, b'\n' | 0x20..=0x7e | 0x80..=0xbf | 0xc2..=0xf0 | 0xf3 | 0xf4);
        let mut v: Vec<Option<Box<[u8]>>> = (0..=255u8)
            .map(|b| needed(&b).then(|| [b].into()))
            .collect();
        for t in [
            "{\"",
            "\":",
            "\":\"",
            "\",\"",
            "}}",
            "]}",
            "}]",
            "true",
            " null",
            "\\u",
            "0.",
            "e+",
            "é",
            "é\\",
            "  ",
            "[[",
            "\"},{\"",
            "1,",
            "10",
            "100",
            "a",
            "ab",
            "\"ab\":",
            "red",
            "redder",
            "reddest",
            "🙂🙂",
            "abc",
            "abcd",
            "abcde",
            "kind",
            "null}",
            ": ",
            ":",
            "\u{e9}\\n",
            "hello world, a long text",
            ",\"b\":",
        ] {
            v.push(Some(t.as_bytes().into()));
        }
        v.push(Some([0xf0, 0x9f].into())); // half a character
        v.push(None);
        let stop = v.len() as u32;
        v.push(None);
        (v, stop)
    }

    /// Whatever a model would like to write: there is always a way on, the end comes, and the answer fits the schema. The mask is
    /// the one that asking for each token alone gives.
    #[test]
    fn any_choice_of_allowed_tokens_fits_the_schema() {
        let (bytes, stop) = vocabulary();
        let tokens = Tokens::new(bytes.clone(), vec![stop]);
        let mut x = 88172645463325252u64;
        let mut random = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        for schema in schemas() {
            let start = compile(&schema).unwrap_or_else(|e| panic!("{e}: {schema}"));
            let (mut different, runs) = (std::collections::HashSet::new(), 120);
            for run in 0..runs {
                let (mut json, mut text) = (start.clone(), Vec::new());
                for step in 0.. {
                    let mut logits: Vec<f32> =
                        (0..bytes.len()).map(|_| random(1000) as f32).collect();
                    if step > run % 40 {
                        for b in *b"\"}]e0lnt" {
                            logits[b as usize] += 2000.0;
                        }
                    }
                    let wanted = logits.clone();
                    tokens.mask(&json, &mut logits).unwrap();
                    if run < 8 {
                        for (id, (l, w)) in logits.iter().zip(&wanted).enumerate() {
                            let alone = tokens.next(&json, id as u32).is_some();
                            assert_eq!(alone, l == w, "token {id} after {text:?} in {schema}");
                        }
                    }
                    let id = crate::sampling::argmax(&logits);
                    json = tokens.next(&json, id).unwrap();
                    if id == stop {
                        break;
                    }
                    text.extend_from_slice(bytes[id as usize].as_deref().unwrap());
                    assert!(step < 5000, "{}", String::from_utf8_lossy(&text));
                }
                let text = String::from_utf8(text).expect("UTF-8");
                let v: Value =
                    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
                assert!(fits(&v, &schema, &schema), "{text} for {schema}");
                different.insert(text);
            }
            assert!(!different.is_empty());
        }
    }

    #[test]
    fn documents_that_fit_can_be_written_and_others_cannot() {
        let all = schemas();
        let of = |v: Value| json!({"type": "object", "properties": {"v": v}, "required": ["v"]});
        for (schema, good, bad) in [
            (
                r#"{"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "integer"}}, "required": ["answer", "reasoning"]}"#.to_string(),
                vec![
                    r#"{"reasoning":"x","answer":-4}"#,
                    r#"{ "reasoning" : "" , "answer" : 0 }"#,
                ],
                vec![
                    r#"{"answer""#,
                    r#"{"reasoning":"x"}"#,
                    r#"{"reasoning":1"#,
                    r#"{"reasoning":"x","answer":1."#,
                    r#"{"reasoning":"x","answer":1,"#,
                    r#"{"reasoning":"x","answer":1e"#,
                ],
            ),
            (
                all[3].to_string(),
                vec![
                    r#"{"a":null,"ab":true}"#,
                    r#"{"ab":true,"é\n\"":5}"#,
                    r#"{"ab":false,"b":[{}]}"#,
                ],
                vec![
                    r#"{}"#,
                    r#"{"b""#,
                    r#"{"a":null}"#,
                    r#"{"ab":true,"a""#,
                    r#"{"aa"#,
                    r#"{"ab":true,"\u"#,
                ],
            ),
            (
                all[5].to_string(),
                vec![r#"{"a":1,"x":"y","abc":"z"}"#, r#"{"a\\":"y"}"#, "{}"],
                vec![
                    r#"{"a":"y"#,
                    r#"{"x":"y","a""#,
                    r#"{"x":1"#,
                    r#"{"\u"#,
                    r#"{"ab":""#,
                ],
            ),
            (
                of(json!({"enum": [1, 10, 1.5, "1"]})).to_string(),
                vec![r#"{"v":1}"#, r#"{"v":10 }"#, r#"{"v":1.5}"#, r#"{"v":"1"}"#],
                vec![
                    r#"{"v":1."}"#,
                    r#"{"v":100"#,
                    r#"{"v":2"#,
                    r#"{"v":"10"#,
                    r#"{"v":1.}"#,
                ],
            ),
            (
                of(json!({"type": "string", "minLength": 2, "maxLength": 3})).to_string(),
                vec![r#"{"v":"é🙂"}"#, r#"{"v":"\n\u00e9a"}"#],
                vec![r#"{"v":"a""#, r#"{"v":"é🙂ab"#, r#"{"v":"abc\"#],
            ),
            (
                of(json!({"type": "integer", "minimum": -12, "maximum": 105})).to_string(),
                vec![
                    r#"{"v":-12}"#,
                    r#"{"v":-0}"#,
                    r#"{"v":0}"#,
                    r#"{"v":105}"#,
                    r#"{"v":99}"#,
                ],
                vec![
                    r#"{"v":-13"#,
                    r#"{"v":-2,"#,
                    r#"{"v":106"#,
                    r#"{"v":200"#,
                    r#"{"v":00"#,
                    r#"{"v":-20"#,
                ],
            ),
        ] {
            let read = |t: &str| {
                let mut j = compile(&schema).unwrap();
                t.bytes().all(|b| j.push(b)).then(|| j.is_complete())
            };
            for t in good {
                assert_eq!(read(t), Some(true), "{t} for {schema}");
            }
            for t in bad {
                assert!(read(t).is_none(), "{t} for {schema}");
            }
        }
    }

    /// Every beginning of a number within the bounds can be written, and no other.
    #[test]
    fn numbers_with_bounds_are_exactly_those_between_them() {
        for (lo, hi) in [
            (0, 0),
            (-3, 4),
            (7, 130),
            (-250, -31),
            (95, 1005),
            (-1, 0),
            (10, 10),
        ] {
            let start = compile(&json!({"type": "object", "properties": {"v": {"type": "integer", "minimum": lo, "maximum": hi}}, "required": ["v"]})).unwrap();
            let read = |t: &str| {
                let mut j = start.clone();
                format!("{{\"v\":{t}").bytes().all(|b| j.push(b))
            };
            let mut begins = std::collections::HashSet::new();
            for n in lo..=hi {
                let t = n.to_string();
                (1..=t.len()).for_each(|i| _ = begins.insert(t[..i].to_string()));
            }
            for n in -3000i32..=3000 {
                let t = n.to_string();
                assert_eq!(read(&t), begins.contains(&t), "{t} in {lo}..={hi}");
                assert_eq!(
                    read(&format!("{t}}}")),
                    (lo..=hi).contains(&n),
                    "{t} in {lo}..={hi}"
                );
            }
            let minus = begins.contains("-") || lo <= 0 && hi >= 0;
            assert_eq!(read("-"), minus, "- in {lo}..={hi}");
        }
    }

    #[test]
    fn what_is_not_supported_is_refused_by_name_and_place() {
        let of = |v: Value| json!({"type": "object", "properties": {"zip": v}});
        let tree =
            json!({"type": "object", "properties": {"next": {"$ref": "#"}}, "required": ["next"]});
        for (schema, words) in [
            (
                of(json!({"type": "string", "pattern": "^a"})),
                vec!["'pattern'", "#/properties/zip"],
            ),
            (
                of(json!({"type": "string", "format": "date"})),
                vec!["'format'"],
            ),
            (
                of(json!({"type": "integer", "multipleOf": 2})),
                vec!["'multipleOf'"],
            ),
            (
                of(json!({"type": "array", "uniqueItems": true})),
                vec!["'uniqueItems'"],
            ),
            (of(json!({"typ": "string"})), vec!["'typ'"]),
            (
                of(json!({"$id": "https://example.com/a", "type": "string"})),
                vec!["'$id'", "#/properties/zip"],
            ),
            (of(json!({"const": "\u{50000}"})), vec!["U+40000"]),
            (of(json!({"type": "text"})), vec!["'text'", "type"]),
            (of(json!({"not": {}})), vec!["'not'"]),
            (
                of(json!({"$ref": "#/$defs/a", "type": "string"})),
                vec!["'$ref'", "'type'"],
            ),
            (of(json!({"$ref": "#/$defs/a"})), vec!["#/$defs/a"]),
            (of(json!({"$ref": "https://example.com/a"})), vec!["'$ref'"]),
            (of(json!({"allOf": [{}, {}]})), vec!["'allOf'"]),
            (
                of(json!({"oneOf": [{"type": "integer"}, {"type": "number"}]})),
                vec!["'oneOf'", "'anyOf'"],
            ),
            (
                of(json!({"oneOf": [{"const": 1}, {"const": 1.0}]})),
                vec!["'oneOf'"],
            ),
            // Without a type, both fit null, and the first fits 5 too.
            (
                of(
                    json!({"oneOf": [{"properties": {"kind": {"const": "a"}}, "required": ["kind"]}, {"type": "null"}]}),
                ),
                vec!["'oneOf'", "'type'"],
            ),
            (
                of(json!({"oneOf": [{"maxLength": 3}, {"const": 5}]})),
                vec!["'oneOf'"],
            ),
            (
                of(
                    json!({"anyOf": (0..33).map(|i| json!({"type": "string", "maxLength": i})).collect::<Vec<_>>()}),
                ),
                vec!["33 alternatives"],
            ),
            (
                of(json!({"enum": ["a"], "minLength": 3})),
                vec!["'minLength'", "'enum'"],
            ),
            (
                of(json!({"enum": ["a"], "type": "integer"})),
                vec!["'enum'"],
            ),
            (
                of(json!({"type": "integer", "minimum": 3, "maximum": 2})),
                vec!["bounds"],
            ),
            (
                of(json!({"type": "integer", "exclusiveMinimum": 2, "exclusiveMaximum": 3})),
                vec!["bounds"],
            ),
            (
                of(json!({"type": "number", "exclusiveMaximum": 1e9})),
                vec!["'exclusiveMaximum'"],
            ),
            (
                of(json!({"type": "integer", "maximum": 1e40})),
                vec!["too large"],
            ),
            (
                of(json!({"type": "string", "minLength": 3, "maxLength": 2})),
                vec!["'minLength'"],
            ),
            (of(json!(false)), vec!["false"]),
            (
                json!({"type": "object", "properties": {}, "required": ["a"], "additionalProperties": false}),
                vec!["'a'"],
            ),
            (json!({"type": "array"}), vec!["object"]),
            (json!({"$ref": "#"}), vec!["itself"]),
            (
                json!({"anyOf": [{"type": "object"}, {"type": "object"}]}),
                vec!["object"],
            ),
            (tree, vec!["finite"]),
        ] {
            let why = match compile(&schema) {
                Ok(_) => panic!("accepted: {schema}"),
                Err(e) => e.to_string(),
            };
            assert!(words.iter().all(|w| why.contains(w)), "{why} for {schema}");
        }
    }

    /// Schemas made to cost a lot: each must be refused, or read and followed, quickly.
    #[test]
    fn a_hostile_schema_costs_little() {
        let start = std::time::Instant::now();
        // Ten times the same alternative, twelve levels deep: 10^12 ways to the same null.
        let mut defs = serde_json::Map::new();
        for i in 0..12 {
            let next = json!({"$ref": format!("#/$defs/a{}", i + 1)});
            defs.insert(format!("a{i}"), json!({"anyOf": vec![next; 10]}));
        }
        defs.insert("a12".into(), json!({"type": "null"}));
        let nested = json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/a0"}}, "required": ["v"], "$defs": defs});
        let mut j = compile(&nested).unwrap();
        assert!(b"{\"v\":null}".iter().all(|&b| j.push(b)) && j.is_complete());
        let of = |v: Value| json!({"type": "object", "properties": {"v": v}});
        for (schema, words) in [
            (of(json!({"oneOf": vec![true; 40_000]})), "too large"),
            (of(json!({"anyOf": vec![true; 60_000]})), "50000 values"),
            (
                json!({"type": "object", "properties": {"x".repeat(600): {}}}),
                "512 bytes",
            ),
        ] {
            let e = match compile(&schema) {
                Err(e) => e.to_string(),
                Ok(_) => String::new(),
            };
            assert!(e.contains(words), "{e}");
        }
        // Many optional names in front of, and behind, one that must come.
        let name = |c: char, i: usize| format!("\"{c}{i:05}\": {{}}");
        let names: Vec<String> = (0..20_000)
            .map(|i| name('b', i))
            .chain(["\"c\": {}".into()])
            .chain((0..20_000).map(|i| name('a', i)))
            .collect();
        let many = format!(
            r#"{{"type": "object", "properties": {{{}}}, "required": ["c"]}}"#,
            names.join(", ")
        );
        let (bytes, stop) = vocabulary();
        let tokens = Tokens::new(bytes, vec![stop]);
        let mut j = compile(&many).unwrap();
        for b in *b"{\"b00007\":1,\"" {
            tokens.mask(&j, &mut vec![0.0; 400]).unwrap();
            assert!(j.push(b));
        }
        assert!(!j.clone().push(b'a') && j.clone().push(b'b') && j.push(b'c'));
        // Far under a second; the limit is for slow machines and builds without optimisation.
        assert!(start.elapsed().as_secs() < 60, "{:?}", start.elapsed());
    }

    /// Schemas of a few hundred kilobytes that say the same thing many times. (Each of them once cost minutes or gigabytes.)
    #[test]
    fn a_schema_that_repeats_itself_costs_little() {
        let start = std::time::Instant::now();
        let list =
            |n: usize, f: &dyn Fn(usize) -> String| (0..n).map(f).collect::<Vec<_>>().join(",");
        let refused = |schema: &str, words: &str| {
            let e = compile(&schema).map_or_else(|e| e.to_string(), |_| "accepted".into());
            assert!(e.contains(words), "{e}");
        };
        // One large place under 9,900 spellings of its name: it is compiled once.
        let spelled = |i: usize| {
            let c = |k: usize, c: char| match i >> k & 1 {
                1 => format!("%{:02x}", c as u32),
                _ => c.to_string(),
            };
            let name: String = "abcdefghijklmn"
                .chars()
                .enumerate()
                .map(|(k, x)| c(k, x))
                .collect();
            format!(r##""r{i}":{{"$ref":"#/$defs/{name}"}}"##)
        };
        let names = list(20_000, &|i| format!(r#""a{i}":true"#));
        let s = format!(
            r#"{{"type":"object","properties":{{{}}},"$defs":{{"abcdefghijklmn":{{"type":"object","properties":{{{names}}}}}}}}}"#,
            list(9_900, &spelled)
        );
        assert!(compile(&s).unwrap().push(b'{'));
        // A large place inside a hundred others, each of which is named too: compiled once for every one around it.
        let mut inner = format!(r#"{{"type":"object","properties":{{{names}}}}}"#);
        let mut path = "#/$defs/d".to_string();
        let mut refs = vec![format!(r#""r":{{"$ref":"{path}"}}"#)];
        for i in 0..50 {
            inner = format!(r#"{{"type":"object","properties":{{"p":{inner}}}}}"#);
            path += "/properties/p";
            refs.push(format!(r#""r{i}":{{"$ref":"{path}"}}"#));
        }
        refused(
            &format!(
                r#"{{"type":"object","properties":{{{}}},"$defs":{{"d":{inner}}}}}"#,
                refs.join(",")
            ),
            "too large",
        );
        // One long list of constants in many unions.
        let s = format!(
            r##"{{"type":"object","properties":{{{}}},"$defs":{{"e":{{"enum":[{}]}}}}}}"##,
            list(100, &|i| format!(
                r##""p{i}":{{"anyOf":[{{"$ref":"#/$defs/e"}},{{"const":"k"}}]}}"##
            )),
            list(39_000, &|i| format!(r#""{i}""#)),
        );
        refused(&s, "repeated too often");
        // Alternatives with many equal properties in front of the one that tells them apart.
        let kinds = |i: usize| {
            format!(
                r#"{{"type":"{}"}}"#,
                ["object", "array", "string", "integer"][i % 4]
            )
        };
        let need = list(200, &|i| format!(r#""p{i:03}""#));
        let same = list(200, &|i| format!(r##""p{i:03}":{{"$ref":"#/$defs/u"}}"##));
        let s = format!(
            r##"{{"type":"object","properties":{{{}}},"$defs":{{"u":{{"anyOf":[{}]}},{}}}}}"##,
            list(18, &|i| format!(
                r#""q{i}":{{"oneOf":[{}]}}"#,
                list(32, &|k| format!(r##"{{"$ref":"#/$defs/o{k}"}}"##))
            )),
            list(128, &kinds),
            list(32, &|k| format!(
                r#""o{k}":{{"type":"object","properties":{{{same},"z":{{"const":{k}}}}},"required":[{need},"z"]}}"#
            )),
        );
        let _ = compile(&s);
        // A list compiled again for every time that its type is named, and the longest scan of one list.
        let s = format!(
            r#"{{"type":"object","properties":{{"v":{{"type":[{}],"items":{{"type":[{},"string"],"enum":[{},"a"]}}}}}}}}"#,
            list(9_900, &|_| r#""array""#.into()),
            list(20_000, &|_| r#""boolean""#.into()),
            list(19_000, &|_| "null".into()),
        );
        assert!(compile(&s).is_ok());
        // Long constants that differ only at the end, compared in every pair of alternatives.
        let long = "x".repeat(1_900_000);
        let one = |k: &str| {
            list(16, &|_| {
                format!(
                    r##"{{"type":"object","properties":{{"k":{{"$ref":"#/$defs/{k}"}}}},"required":["k"]}}"##
                )
            })
        };
        let s = format!(
            r##"{{"type":"object","properties":{{{}}},"$defs":{{"A":{{"const":"{long}a"}},"B":{{"const":"{long}b"}},"u":{{"anyOf":[{}]}},"v":{{"anyOf":[{}]}}}}}}"##,
            list(3_800, &|i| format!(
                r##""p{i}":{{"oneOf":[{{"$ref":"#/$defs/u"}},{{"$ref":"#/$defs/v"}}]}}"##
            )),
            one("A"),
            one("B"),
        );
        refused(&s, "oneOf");
        assert!(start.elapsed().as_secs() < 60, "{:?}", start.elapsed());
    }

    /// 32 ways that differ only in the outermost of sixty objects stay apart, and telling them apart for every byte of every token
    /// takes no longer than anything else.
    #[test]
    fn many_ways_through_deep_objects_cost_little() {
        let mut defs = serde_json::Map::new();
        for i in 0..61 {
            let next = json!({"$ref": format!("#/$defs/s{}", i + 1)});
            defs.insert(
                format!("s{i}"),
                json!({"type": "object", "properties": {"p": next}, "required": ["p"]}),
            );
        }
        defs.insert(
            "s61".into(),
            json!({"type": "array", "items": {"type": "string", "maxLength": 6}}),
        );
        let one = json!({"type": "object", "properties": {"p": {"$ref": "#/$defs/s0"}}, "required": ["p"]});
        let s =
            json!({"type": "object", "properties": {"a": {"anyOf": vec![one; 32]}}, "$defs": defs});
        let mut j = compile(&s).unwrap();
        let text = format!("{{\"a\":{}[\"", "{\"p\":".repeat(62));
        assert!(text.bytes().all(|b| j.push(b)));
        assert_eq!(j.threads.len(), 32);
        let steps: u32 = (0..j.threads.len())
            .flat_map(|a| (0..a).map(move |b| (a, b)))
            .map(|(a, b)| u32::from(j.same_frames(j.threads[a].top, j.threads[b].top)))
            .sum();
        assert_eq!(steps, 0);
        // As many prefixes as a large vocabulary has inside a string.
        let start = std::time::Instant::now();
        for _ in 0..70_000 {
            j.read(0, 32, b'x');
            assert_eq!(j.threads.len(), 64);
            j.threads.truncate(32);
        }
        // About a tenth of a second; without the hash it is several.
        eprintln!("70,000 bytes in 32 ways: {:?}", start.elapsed());
        assert!(start.elapsed().as_secs() < 20);
    }

    /// Ways to read a document that have become the same are one, so they do not push others out.
    #[test]
    fn alternatives_that_begin_alike_can_all_be_written() {
        let writes = |schema: &Value, text: &str| {
            let mut j = compile(schema).unwrap();
            text.bytes().all(|b| j.push(b)) && j.is_complete()
        };
        let of = |v: Value| json!({"type": "object", "properties": {"v": v}, "required": ["v"]});
        let numbers = |i: usize| {
            json!({"type": "object", "required": ["xs", "z"], "properties": {
                "xs": {"type": "array", "items": {"type": ["integer", "number"]}}, "z": {"const": format!("k{i}")}}})
        };
        let s = of(json!({"anyOf": [numbers(1), numbers(2), numbers(3)]}));
        for i in 1..=3 {
            let xs = vec!["1"; 40].join(",");
            assert!(writes(
                &s,
                &format!(r#"{{"v":{{"xs":[{xs}],"z":"k{i}"}}}}"#)
            ));
        }
        assert!(!writes(&s, r#"{"v":{"xs":[1,1,1,1,1,1],"z":"k4"}}"#));
        // As many texts as there may be, and a longer constant.
        let long = "x".repeat(40);
        let texts = |n: usize| {
            let short = (0..n).map(|i| json!({"type": "string", "maxLength": i}));
            of(json!({"anyOf": short.chain([json!({"const": long})]).collect::<Vec<_>>()}))
        };
        assert!(writes(&texts(31), &format!(r#"{{"v":"{long}"}}"#)));
        assert!(compile(&texts(32)).is_err());
        // Constants of another type take no way from them.
        let objects = (0..32).map(
            |i| json!({"type": "object", "properties": {"k": {"const": i}}, "required": ["k"]}),
        );
        let s = of(json!({"anyOf": objects.chain([json!({"type": "null"})]).collect::<Vec<_>>()}));
        assert!(writes(&s, r#"{"v":null}"#) && writes(&s, r#"{"v":{"k":31}}"#));
        // Names that are only required come in the order in which they are listed.
        let s = json!({"type": "object", "required": ["z", "a", "z"]});
        assert!(writes(&s, r#"{"z":1,"a":2}"#) && !writes(&s, r#"{"a":1,"z":2}"#));
        let old =
            json!({"type": "object", "properties": {"a": {"type": "string", "required": true}}});
        assert!(compile(&old)
            .unwrap_err()
            .to_string()
            .contains("'required'"));
    }

    /// Texts of alternatives with constants are one list, however many there are, and nesting may go as deep as is promised.
    #[test]
    fn many_constants_and_deep_nesting() {
        let of = |v: Value| json!({"type": "object", "properties": {"v": v}, "required": ["v"]});
        let constants: Vec<Value> = (0..40).map(|i| json!({"const": format!("t{i}")})).collect();
        for kind in ["anyOf", "oneOf"] {
            let start = compile(&of(json!({ kind: constants }))).unwrap();
            for i in 0..40 {
                let mut j = start.clone();
                let text = format!("{{\"v\":\"t{i}\"}}");
                assert!(text.bytes().all(|b| j.push(b)) && j.is_complete(), "{text}");
            }
        }
        // 40 objects, told apart by a constant: more than the matcher follows.
        let call = |i: usize| json!({"type": "object", "properties": {"tool": {"const": format!("t{i}")}}, "required": ["tool"]});
        assert!(compile(&of(json!({"oneOf": (0..32).map(call).collect::<Vec<_>>()}))).is_ok());
        assert!(compile(&of(json!({"oneOf": (0..33).map(call).collect::<Vec<_>>()}))).is_err());
        let chain = |n: usize| {
            let mut defs = serde_json::Map::new();
            for i in 0..n {
                let v = json!({"type": "object", "properties": {"n": {"$ref": format!("#/$defs/a{}", i + 1)}}, "required": ["n"]});
                defs.insert(format!("a{i}"), v);
            }
            defs.insert(format!("a{n}"), json!({"type": "object"}));
            json!({"$ref": "#/$defs/a0", "$defs": defs})
        };
        assert!(compile(&chain(63)).is_ok());
        assert!(compile(&chain(64)).is_err());
    }

    /// A constant is written with the digits that give the same number again.
    #[test]
    fn numbers_of_an_enum_keep_their_value() {
        let x = 12.088995980580641f64;
        let text = format!(
            r#"{{"type": "object", "properties": {{"v": {{"enum": [{x:?}]}}}}, "required": ["v"]}}"#
        );
        let mut j = compile(&text).unwrap();
        assert!(format!("{{\"v\":{x:?}}}").bytes().all(|b| j.push(b)) && j.is_complete());
        let long = r#"{"type": "object", "properties": {"v": {"const": 12345678901234567890123}}}"#;
        assert!(compile(&long).is_err());
    }

    #[test]
    fn text_is_utf8() {
        let read = |b: &[u8]| {
            let mut j = Json::default();
            b"{\"a\":\"".iter().chain(b).all(|&b| j.push(b))
        };
        for c in [
            '\u{80}',
            '\u{7ff}',
            '\u{800}',
            '\u{d7ff}',
            '\u{e000}',
            '\u{ffff}',
            '\u{10000}',
            '\u{10ffff}',
        ] {
            assert!(read(c.to_string().as_bytes()), "{c:?}");
        }
        for b in [
            &[0xc0, 0x80][..],
            &[0xe0, 0x80],
            &[0xed, 0xa0],
            &[0xf0, 0x80],
            &[0xf4, 0x90],
            &[0xf5],
            &[0x80],
            &[0xc3, 0x28],
        ] {
            assert!(!read(b), "{b:x?}");
        }
    }

    /// A long answer does not make its state longer and longer.
    #[test]
    fn the_state_stays_small() {
        let (bytes, stop) = vocabulary();
        let tokens = Tokens::new(bytes, vec![stop]);
        let mut j = Json::default();
        for b in b"{\"a\":[" {
            j = tokens.next(&j, u32::from(*b)).unwrap();
        }
        for i in 0..5000 {
            for b in b"[1]," {
                j = tokens.next(&j, u32::from(*b)).unwrap();
            }
            assert!(j.frames.len() < 300, "{i}");
        }
        for b in b"0]}" {
            j = tokens.next(&j, u32::from(*b)).unwrap();
        }
        assert!(j.is_complete());
    }
}
