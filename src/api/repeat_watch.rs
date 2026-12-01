//! Whether text written as it streams repeats itself.
//!
//! The text is cut into fixed chunks at every character.
//! A chunk seen again and again close together is a loop.
//! So is a long region that repeats with one period.
//!
//! The thresholds follow the loop detection service of Qwen Code, as lokode applies it to an answer.

use std::collections::HashMap;

/// Occurrences of one chunk that make a loop: Qwen Code `CONTENT_LOOP_THRESHOLD`.
const CONTENT_LOOP_THRESHOLD: usize = 10;

/// Characters in one chunk: Qwen Code `CONTENT_CHUNK_SIZE`.
const CONTENT_CHUNK_SIZE: usize = 50;

/// Characters of the text kept for the comparison: Qwen Code `MAX_HISTORY_LENGTH`.
const MAX_HISTORY_LENGTH: usize = 4000;

/// Equally spaced occurrences that make a long repeated unit: Qwen Code
/// `PERIODIC_OCCURRENCES_REQUIRED`.
const PERIODIC_OCCURRENCES_REQUIRED: usize = 5;

/// Equally spaced occurrences that suffice once the kept text is full: Qwen Code
/// `PERIODIC_MIN_TRUNCATED_OCCURRENCES`.
const PERIODIC_MIN_TRUNCATED_OCCURRENCES: usize = 3;

/// Characters a periodic region spans before it counts: Qwen Code `MIN_PERIODIC_REGION_LENGTH`.
const MIN_PERIODIC_REGION_LENGTH: usize = 1000;

/// The text written so far, in fixed chunks, and where each chunk was seen.
#[derive(Debug, Default)]
pub struct RepeatWatch {
    /// The last [`MAX_HISTORY_LENGTH`] characters written.
    history: Vec<char>,
    /// Each chunk seen, with the positions in `history` where it starts.
    seen: HashMap<String, Vec<usize>>,
    /// The start of the next chunk to look at.
    next: usize,
}

impl RepeatWatch {
    /// Adds a piece of the text and says whether the text now repeats itself.
    pub fn push(&mut self, piece: &str) -> bool {
        self.history.extend(piece.chars());
        self.truncate();
        while self.next + CONTENT_CHUNK_SIZE <= self.history.len() {
            let chunk: String = self.history[self.next..self.next + CONTENT_CHUNK_SIZE]
                .iter()
                .collect();
            if self.repeats(chunk) {
                return true;
            }
            self.next += 1;
        }
        false
    }

    /// Keeps the last [`MAX_HISTORY_LENGTH`] characters and moves every position with them.
    fn truncate(&mut self) {
        if self.history.len() <= MAX_HISTORY_LENGTH {
            return;
        }
        let cut = self.history.len() - MAX_HISTORY_LENGTH;
        self.history.drain(..cut);
        self.next = self.next.saturating_sub(cut);
        self.seen.retain(|_, at| {
            at.retain_mut(|i| match i.checked_sub(cut) {
                Some(moved) => {
                    *i = moved;
                    true
                }
                None => false,
            });
            !at.is_empty()
        });
    }

    /// Records the chunk starting at `next` and says whether its occurrences make a loop.
    fn repeats(&mut self, chunk: String) -> bool {
        let next = self.next;
        let at = self.seen.entry(chunk).or_default();
        at.push(next);
        if at.len() < 2 {
            return false;
        }
        let at = at.clone();
        clustered(&at) || self.periodic(&at)
    }

    /// Whether the last occurrences form an equally spaced run over a region that is periodic.
    fn periodic(&self, at: &[usize]) -> bool {
        if at.len() < PERIODIC_MIN_TRUNCATED_OCCURRENCES {
            return false;
        }
        let last = at.len() - 1;
        let stride = at[last] - at[last - 1];
        let mut first = last;
        while first > 0 && at[first] - at[first - 1] == stride {
            first -= 1;
        }
        let run = last - first + 1;
        let end = at[last] + CONTENT_CHUNK_SIZE;
        if run >= PERIODIC_OCCURRENCES_REQUIRED {
            return self.periodic_region(at[first], end, stride);
        }
        // A run whose first occurrences fell out of the kept text.
        run >= PERIODIC_MIN_TRUNCATED_OCCURRENCES
            && self.history.len() >= MAX_HISTORY_LENGTH
            && self.periodic_region(0, end, stride)
    }

    /// Whether `history[start..end]` spans [`MIN_PERIODIC_REGION_LENGTH`] characters and repeats
    /// with period `stride`.
    fn periodic_region(&self, start: usize, end: usize, stride: usize) -> bool {
        let length = end - start;
        length >= MIN_PERIODIC_REGION_LENGTH
            && (0..length.saturating_sub(stride))
                .all(|i| self.history[start + i] == self.history[start + i + stride])
    }
}

/// Whether the last [`CONTENT_LOOP_THRESHOLD`] occurrences of a chunk lie within 1.5 chunks of
/// each other on average.
fn clustered(at: &[usize]) -> bool {
    if at.len() < CONTENT_LOOP_THRESHOLD {
        return false;
    }
    let recent = &at[at.len() - CONTENT_LOOP_THRESHOLD..];
    let span = (recent[recent.len() - 1] - recent[0]) as f64;
    span / (CONTENT_LOOP_THRESHOLD - 1) as f64 <= CONTENT_CHUNK_SIZE as f64 * 1.5
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same lines written again and again make a loop.
    #[test]
    fn the_same_lines_written_again_and_again_repeat() {
        let mut watch = RepeatWatch::default();
        let line = "    vulkan.opencl_moe_expert_layers_per_run = Vec::new();\n";
        assert!((0..40).any(|_| watch.push(line)));
    }

    /// Text that goes on without repeating is no loop.
    #[test]
    fn text_that_goes_on_does_not_repeat() {
        let mut watch = RepeatWatch::default();
        let looped =
            (0..400).any(|i| watch.push(&format!("let value_{i} = compute({i}, {});\n", i * 7)));
        assert!(!looped);
    }

    /// A long unit written 5 times in a row is a loop, though no chunk of it clusters.
    #[test]
    fn a_long_unit_written_again_repeats() {
        let mut watch = RepeatWatch::default();
        let unit: String = (0..30).map(|i| format!("field_{i}: {i},\n")).collect();
        assert!((0..8).any(|_| watch.push(&unit)));
    }
}
