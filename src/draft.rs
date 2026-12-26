//! Guessing the next tokens and checking the guesses together with the next step ("prompt lookup" decoding).
//!
//! A step of four tokens takes little longer than a step of one, because the matrix kernels work on several rows at a time (four, or six for Q8_0 on Arm). So a
//! decode step may carry a few guessed tokens behind the real one. The sampler then goes through the rows in order, as if
//! they had been computed one after another, and stops at the first token that differs from the guess: everything after it is
//! dropped. Only rows whose input was right are used, and on the CPU a row has the same bits whoever else is in the step, so
//! guessing cannot change an answer, sampled or greedy. It is therefore used only where that holds
//! ([`crate::model::LlamaModel::guesses_are_exact`]), and on CUDA for greedy answers with a step made for it, whose rows have the bits
//! of single steps ([`crate::model::LlamaModel::rows_on_device`]).
//!
//! A guess never reaches a cache that others can see: [`crate::kv_cache::KvCache::commit_first`] stores the right ones only.
//!
//! [`Lookup`] guesses that the text goes on as it did after the last place where it had the same few tokens. That finds quotes,
//! edited code, names and tables, and costs no model.

/// Most guesses in one step for one sequence.
pub const MAX_GUESSES: usize = 7;

/// Makes the guesses for one sequence.
pub trait Drafter {
    /// Up to `max` tokens that may follow `text` (the prompt and the answer so far), and the chance of each one to be right if
    /// those before it are.
    fn guess(&mut self, text: &[u32], max: usize) -> (Vec<u32>, f32);
    /// Told after a step how many guesses were checked in it, and how many of them were right.
    fn learn(&mut self, _checked: usize, _right: usize) {}
}

/// How often guesses were right after a match of 1, 2, 3 and 4 or more tokens, before anything is known about the text.
const START: [f32; 4] = [0.15, 0.4, 0.6, 0.8];

/// Copies what followed the longest (up to four tokens), then latest, earlier occurrence of the last tokens.
pub struct Lookup {
    chance: [f32; 4],
    used: usize,
}

impl Default for Lookup {
    fn default() -> Self {
        Self {
            chance: START,
            used: 0,
        }
    }
}

/// Where the text went on after the best match, and the length of the match.
fn find(text: &[u32]) -> Option<(usize, usize)> {
    let (last, before) = text.split_last()?;
    let mut best = None;
    for i in (0..before.len()).rev().filter(|&i| before[i] == *last) {
        let same = |k: &usize| text[i - k] == before[before.len() - k];
        let n = 1 + (1..START.len()).take_while(|k| *k <= i && same(k)).count();
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((i + 1, n));
        }
        if n == START.len() {
            break;
        }
    }
    best
}

impl Drafter for Lookup {
    fn guess(&mut self, text: &[u32], max: usize) -> (Vec<u32>, f32) {
        let Some((from, n)) = find(text) else {
            return (Vec::new(), 0.0);
        };
        let mut out: Vec<u32> = Vec::with_capacity(max);
        for i in from..from + max {
            // A match near the end repeats itself.
            out.push(match text.get(i) {
                Some(&t) => t,
                None => out[i - text.len()],
            });
        }
        self.used = n - 1;
        // What was given up is tried again now and then: the text may have become easier.
        let c = &mut self.chance[n - 1];
        *c += (START[n - 1] - *c) * 0.02;
        (out, *c)
    }

    fn learn(&mut self, checked: usize, right: usize) {
        for i in 0..checked.min(right + 1) {
            let c = &mut self.chance[self.used];
            *c += (f32::from(i < right) - *c) * 0.15;
        }
    }
}

/// Time of a step with `rows` rows whose sequences hold `positions` each, relative to one row of a short sequence. Fitted to
/// `examples/guess_cost.rs` on an M1 with SmolLM2-360M. A poor fit on another machine costs speed, never an answer.
fn cost(rows: usize, positions: usize) -> f32 {
    let n = rows as f32;
    let products = if rows <= 4 {
        0.9 + 0.1 * n
    } else {
        0.6 + 0.19 * n
    };
    products + (0.11 + 0.155 * n) * positions as f32 / 1000.0
}

/// How many guesses of each sequence to check in a step, given how many there are and their chance. Every sequence has one row
/// anyway. Takes the likeliest guesses, as many as give the most tokens per time. `positions` is the average length of the
/// sequences.
pub fn choose(guesses: &[(usize, f32)], positions: usize) -> Vec<usize> {
    // The chance of a guess to be used falls with every guess before it.
    let mut rows: Vec<(f32, usize)> = Vec::new();
    for (seq, &(n, p)) in guesses.iter().enumerate() {
        rows.extend((1..=n).map(|k| (p.min(0.98).powi(k as i32), seq)));
    }
    // Stable: a guess stays behind the ones it depends on.
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let b = guesses.len();
    let (mut tokens, mut best, mut take) = (b as f32, b as f32 / cost(b, positions), 0);
    for (i, (p, _)) in rows.iter().enumerate() {
        tokens += p;
        let speed = tokens / cost(b + i + 1, positions);
        if speed > best {
            (best, take) = (speed, i + 1);
        }
    }
    let mut n = vec![0; b];
    for &(_, seq) in &rows[..take] {
        n[seq] += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_continues_the_longest_then_latest_match() {
        let guess = |text: &[u32], n| Lookup::default().guess(text, n);
        assert!(guess(&[], 3).0.is_empty());
        assert!(guess(&[1, 2, 3], 3).0.is_empty());
        // "7 8" came twice; the later one counts.
        assert_eq!(guess(&[7, 8, 1, 7, 8, 2, 5, 7, 8], 2), (vec![2, 5], 0.4));
        // The longer match counts, although it is older.
        assert_eq!(guess(&[6, 7, 8, 1, 9, 8, 2, 6, 7, 8], 1).0, [1]);
        // A repetition goes on for as long as asked.
        assert_eq!(guess(&[1, 2, 1, 2, 1, 2], 5).0, [1, 2, 1, 2, 1]);
        assert_eq!(guess(&[4, 4], 3).0, [4, 4, 4]);
    }

    #[test]
    fn wrong_guesses_end_the_guessing_and_right_ones_extend_it() {
        let text = [1, 2, 3, 4, 9, 1, 2, 3, 4];
        let mut l = Lookup::default();
        let planned = |l: &mut Lookup| choose(&[(7, l.guess(&text, 7).1)], 100)[0];
        assert!(planned(&mut l) >= 3);
        for _ in 0..40 {
            l.learn(3, 0);
        }
        assert_eq!(planned(&mut l), 0);
        for _ in 0..40 {
            l.learn(7, 7);
        }
        assert_eq!(planned(&mut l), 7);
    }

    #[test]
    fn guesses_must_pay_for_their_rows() {
        assert_eq!(choose(&[(7, 0.0)], 100), [0]);
        assert_eq!(choose(&[(3, 0.7)], 100), [3]);
        // A row costs more in a long text.
        assert!(choose(&[(7, 0.8)], 8000)[0] < choose(&[(7, 0.8)], 100)[0]);
        // Four sequences fill the four rows; more rows cost a second round.
        assert_eq!(choose(&[(3, 0.3); 4], 100), [0; 4]);
        // The one with good guesses gets the rows.
        let n = choose(&[(7, 0.98), (7, 0.01), (0, 0.0)], 100);
        assert!(n[0] > 0 && n[1] == 0 && n[2] == 0, "{n:?}");
    }
}
