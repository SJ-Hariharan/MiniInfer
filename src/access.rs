//! Who may use the server: the API key of `mininfer serve`.

use crate::error::{MiError, Result};

/// A secret that requests must show. It is never printed.
#[derive(Clone)]
pub struct ApiKey(Box<[u8]>);

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

impl ApiKey {
    /// Fewer characters could be guessed by trying.
    const MIN: usize = 16;

    /// `text` without the white space around it, such as the line break at the end of a file.
    pub fn new(text: &str) -> Result<Self> {
        let key = text.trim();
        if key.len() < Self::MIN || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err(MiError::Config(format!(
                "an API key needs at least {} characters, only letters, digits and signs; `openssl rand -hex 32` makes one",
                Self::MIN
            )));
        }
        Ok(Self(key.as_bytes().into()))
    }

    /// Whether an `Authorization` header holds the key. The time it takes does not tell how much of it was right.
    pub fn opens(&self, header: &str) -> bool {
        let (scheme, given) = header.trim().split_once(' ').unwrap_or_default();
        let given = given.trim_start().as_bytes();
        let mut wrong = usize::from(!scheme.eq_ignore_ascii_case("bearer"));
        wrong |= self.0.len() ^ given.len();
        for (i, k) in self.0.iter().enumerate() {
            wrong |= usize::from(k ^ given.get(i).copied().unwrap_or(0));
        }
        std::hint::black_box(wrong) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_whole_key_opens() {
        let key = ApiKey::new(" 0123456789abcdef\n").unwrap();
        for h in ["Bearer 0123456789abcdef", " bearer  0123456789abcdef "] {
            assert!(key.opens(h), "{h}");
        }
        for h in [
            "",
            "Bearer",
            "Bearer ",
            "0123456789abcdef",
            "Basic 0123456789abcdef",
            "Bearer 0123456789abcdeF",
            "Bearer 0123456789abcde",
            "Bearer 0123456789abcdef0",
            "Bearer 0123456789abcdef 0",
        ] {
            assert!(!key.opens(h), "{h}");
        }
        assert_eq!(format!("{key:?}"), "ApiKey(..)");
    }

    #[test]
    fn weak_keys_are_refused_without_showing_them() {
        for k in [
            "",
            "short",
            "0123456789abcde",
            "0123456789 abcdef",
            "0123456789abcdé",
        ] {
            let why = ApiKey::new(k).unwrap_err().to_string();
            assert!(k.is_empty() || !why.contains(k), "{why}");
        }
    }
}
