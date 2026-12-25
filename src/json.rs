//! Answers that are JSON objects: which tokens may come next.
//!
//! [`Json`] reads an object byte by byte and refuses a byte that no JSON object could have there. [`Tokens`] knows the bytes of every
//! token. The sampler asks it before a token is chosen, so a finished answer always parses. It is not a promise about the content.

use crate::error::{MiError, Result};

/// Limits that keep a model from going on for ever without getting anywhere, and numbers in the range of a double.
const MAX_DEPTH: u32 = 64;
const MAX_SPACE: u8 = 32;
const MAX_DIGITS: u8 = 20;
const MAX_EXPONENT: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
enum At {
    /// Before the opening brace.
    Start,
    /// After `{`: a name or `}`.
    FirstName,
    /// After a comma in an object.
    Name,
    /// After a name.
    Colon,
    /// After `[`: a value or `]`.
    FirstValue,
    Value,
    /// After a value: a comma or the end of what holds it.
    After,
    /// In a string, with so many bytes of a character still to come.
    Text(u8),
    Escape,
    /// In `\uXXXX`: digits read, and whether the first was `d` (a surrogate half if 8 or more follows).
    Hex(u8, bool),
    Minus,
    /// A leading zero, which no digit may follow.
    Zero,
    Int(u8),
    Dot,
    Fraction(u8),
    E,
    Sign,
    Exponent(u8),
    /// In `true`, `false` or `null`: what is left of it.
    Word(&'static [u8]),
    End,
}

/// The place in a JSON object that is being written.
#[derive(Debug, Clone, Copy)]
pub struct Json {
    at: At,
    /// The open braces (1) and brackets (0), the innermost in the lowest bit.
    open: u64,
    depth: u32,
    space: u8,
    /// The string is a name.
    name: bool,
}

impl Default for Json {
    fn default() -> Self {
        Self {
            at: At::Start,
            open: 0,
            depth: 0,
            space: 0,
            name: false,
        }
    }
}

impl Json {
    /// The object is closed.
    pub fn is_complete(&self) -> bool {
        self.at == At::End
    }

    /// Reads one byte. `false`: it cannot stand here, and the state is of no use any more.
    pub fn push(&mut self, b: u8) -> bool {
        use At::*;
        let in_object = self.open & 1 == 1;
        // A number ends with the byte after it.
        if matches!(self.at, Zero | Int(_) | Fraction(_) | Exponent(_))
            && matches!(b, b' ' | b'\n' | b'\r' | b'\t' | b',' | b'}' | b']')
        {
            self.at = After;
        }
        let between = matches!(
            self.at,
            FirstName | Name | Colon | FirstValue | Value | After
        );
        if between && matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
            self.space += 1;
            return self.space <= MAX_SPACE;
        }
        self.space = 0;
        self.at = match (self.at, b) {
            (Start, b'{') => return self.enter(true),
            (FirstName, b'}') if in_object => return self.leave(),
            (FirstValue, b']') if !in_object => return self.leave(),
            (After, b'}') if in_object => return self.leave(),
            (After, b']') if !in_object => return self.leave(),
            (After, b',') if in_object => Name,
            (After, b',') => Value,
            (FirstName | Name, b'"') => {
                self.name = true;
                Text(0)
            }
            (Colon, b':') => Value,
            (Value | FirstValue, b'"') => {
                self.name = false;
                Text(0)
            }
            (Value | FirstValue, b'{') => return self.enter(true),
            (Value | FirstValue, b'[') => return self.enter(false),
            (Value | FirstValue, b'-') => Minus,
            (Value | FirstValue | Minus, b'0') => Zero,
            (Value | FirstValue | Minus, b'1'..=b'9') => Int(1),
            (Value | FirstValue, b't') => Word(b"rue"),
            (Value | FirstValue, b'f') => Word(b"alse"),
            (Value | FirstValue, b'n') => Word(b"ull"),
            (Text(0), b'"') if self.name => Colon,
            (Text(0), b'"') => After,
            (Text(0), b'\\') => Escape,
            (Text(0), 0x20..=0x7f) => Text(0),
            (Text(0), 0xc2..=0xdf) => Text(1),
            (Text(0), 0xe0..=0xef) => Text(2),
            (Text(0), 0xf0..=0xf4) => Text(3),
            (Text(n @ 1..), 0x80..=0xbf) => Text(n - 1),
            (Escape, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Text(0),
            (Escape, b'u') => Hex(0, false),
            (Hex(1, true), b'8' | b'9' | b'a'..=b'f' | b'A'..=b'F') => return false,
            (Hex(3, _), b) if b.is_ascii_hexdigit() => Text(0),
            (Hex(n, _), b) if b.is_ascii_hexdigit() => {
                Hex(n + 1, n == 0 && b.eq_ignore_ascii_case(&b'd'))
            }
            (Int(n), b'0'..=b'9') if n < MAX_DIGITS => Int(n + 1),
            (Zero | Int(_), b'.') => Dot,
            (Dot, b'0'..=b'9') => Fraction(1),
            (Fraction(n), b'0'..=b'9') if n < MAX_DIGITS => Fraction(n + 1),
            (Zero | Int(_) | Fraction(_), b'e' | b'E') => E,
            (E, b'+' | b'-') => Sign,
            (E | Sign, b'0'..=b'9') => Exponent(1),
            (Exponent(n), b'0'..=b'9') if n < MAX_EXPONENT => Exponent(n + 1),
            (Word([c, rest @ ..]), b) if *c == b => match rest {
                [] => After,
                rest => Word(rest),
            },
            _ => return false,
        };
        true
    }

    fn enter(&mut self, object: bool) -> bool {
        if self.depth == MAX_DEPTH {
            return false;
        }
        self.depth += 1;
        self.open = self.open << 1 | u64::from(object);
        self.at = if object {
            At::FirstName
        } else {
            At::FirstValue
        };
        true
    }

    fn leave(&mut self) -> bool {
        self.depth -= 1;
        self.open >>= 1;
        self.at = if self.depth == 0 { At::End } else { At::After };
        true
    }
}

/// The bytes of every token of a vocabulary.
pub struct Tokens {
    /// `None`: a token that is not text.
    bytes: Vec<Option<Box<[u8]>>>,
    stop: Vec<u32>,
}

impl Tokens {
    pub fn new(bytes: Vec<Option<Box<[u8]>>>, stop: Vec<u32>) -> Self {
        Self { bytes, stop }
    }

    /// The place after token `id`, or `None` if it may not come at `json`. After the end of the object, only a token that ends the
    /// answer may come.
    pub fn next(&self, json: &Json, id: u32) -> Option<Json> {
        if json.is_complete() {
            return self.stop.contains(&id).then_some(*json);
        }
        let bytes = self.bytes.get(id as usize)?.as_deref()?;
        let mut json = *json;
        (!bytes.is_empty() && bytes.iter().all(|&b| json.push(b))).then_some(json)
    }

    /// Makes every token impossible that may not come at `json`.
    pub fn mask(&self, json: &Json, logits: &mut [f32]) -> Result<()> {
        let mut left = false;
        for (id, l) in logits.iter_mut().enumerate() {
            if *l > f32::NEG_INFINITY && self.next(json, id as u32).is_none() {
                *l = f32::NEG_INFINITY;
            }
            left |= *l > f32::NEG_INFINITY;
        }
        match left {
            true => Ok(()),
            false => Err(MiError::Tokenizer(
                "no token of this model can continue the JSON object".into(),
            )),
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
                depth = depth.max(json.depth);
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
}
