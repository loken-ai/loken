//! Phonemes for speech models, in the notation of misaki, the front end of the style-vector
//! speech models.
//!
//! English goes through misaki-rs, a port of misaki's lexicons, tagger and rules.
//! The other languages go through espeak-ng, run as a separate program.
//! Its IPA is cut and rejoined around punctuation as the `phonemizer` package does, then mapped
//! to misaki's symbols by misaki's own table.

use std::sync::OnceLock;

/// The punctuation `phonemizer` keeps out of espeak-ng and puts back around its phonemes.
const MARKS: &str = ";:,.!?¡¿—…\"«»“”(){}[]";

/// misaki's map from espeak-ng's tied phonemes to its own symbols (`EspeakG2P.e2m`), longest
/// match first.
const ESPEAK_TO_MISAKI: [(&str, &str); 11] = [
    ("a^ɪ", "I"),
    ("a^ʊ", "W"),
    ("d^z", "ʣ"),
    ("d^ʒ", "ʤ"),
    ("e^ɪ", "A"),
    ("o^ʊ", "O"),
    ("ə^ʊ", "Q"),
    ("s^s", "S"),
    ("t^s", "ʦ"),
    ("t^ʃ", "ʧ"),
    ("ɔ^ɪ", "Y"),
];

/// The English pairs of plain IPA and misaki's symbols, for a pronunciation written in IPA.
/// They are misaki's English fallback map (`EspeakFallback.E2M`) without the tie.
const IPA_TO_MISAKI_ENGLISH: [(&str, &str); 9] = [
    ("aɪ", "I"),
    ("aʊ", "W"),
    ("dʒ", "ʤ"),
    ("eɪ", "A"),
    ("oʊ", "O"),
    ("tʃ", "ʧ"),
    ("ɔɪ", "Y"),
    ("ɚ", "əɹ"),
    ("r", "ɹ"),
];

/// The front end of one language.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Front {
    /// misaki's English, British when `british` is set.
    English { british: bool },
    /// espeak-ng with the voice it names, mapped to misaki's symbols.
    Espeak { voice: String },
}

impl Front {
    /// The phonemes of `text`, in misaki's notation.
    pub fn phonemes(&self, text: &str) -> Result<String, String> {
        match self {
            Front::English { british } => english(text, *british),
            Front::Espeak { voice } => espeak_misaki(voice, text),
        }
    }

    /// A pronunciation written in IPA, in misaki's notation.
    pub fn from_ipa(&self, ipa: &str) -> String {
        match self {
            Front::English { .. } => replace_all(ipa, &IPA_TO_MISAKI_ENGLISH),
            Front::Espeak { .. } => {
                let tieless: Vec<(String, &str)> = ESPEAK_TO_MISAKI
                    .iter()
                    .map(|(k, v)| (k.replace('^', ""), *v))
                    .collect();
                let pairs: Vec<(&str, &str)> =
                    tieless.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                replace_all(ipa, &pairs)
            }
        }
    }

    /// The name and version of the front end, which a cache keys its entries by.
    pub fn version(&self) -> String {
        match self {
            Front::English { british } => {
                format!("misaki-rs en-{}", if *british { "gb" } else { "us" })
            }
            Front::Espeak { voice } => {
                format!("espeak-ng {} {voice}", espeak_version().unwrap_or("absent"))
            }
        }
    }
}

/// `text` with each key of `pairs` replaced by its value, in the order of `pairs`.
fn replace_all(text: &str, pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .fold(text.to_string(), |acc, (k, v)| acc.replace(k, v))
}

/// The English phonemes of `text`, as misaki's pipeline joins its tokens.
///
/// A token's phonemes are followed by a space when the text has whitespace after it.
/// A punctuation mark is its own phoneme.
/// A token misaki-rs cannot read is refused by name.
fn english(text: &str, british: bool) -> Result<String, String> {
    static US: OnceLock<Result<misaki_rs::G2P, String>> = OnceLock::new();
    static GB: OnceLock<Result<misaki_rs::G2P, String>> = OnceLock::new();
    let g2p = if british {
        GB.get_or_init(|| misaki_english(true))
    } else {
        US.get_or_init(|| misaki_english(false))
    }
    .as_ref()
    .map_err(Clone::clone)?;
    let normalised = numbers(&quotes(text));
    let (_, tokens) = g2p
        .g2p(&normalised)
        .map_err(|e| format!("English phonemiser: {e}"))?;
    let mut out = String::new();
    let mut at = 0usize;
    for t in &tokens {
        let found = normalised[at..].find(&t.text).map(|i| at + i);
        let end = match found {
            Some(i) => i + t.text.len(),
            None => at,
        };
        at = end;
        let spaced = normalised[end..]
            .chars()
            .next()
            .is_some_and(char::is_whitespace);
        let ps = match t.text.chars().next() {
            Some(c) if t.text.chars().count() == 1 && MARKS.contains(c) => t.text.clone(),
            _ => t.phonemes.clone().unwrap_or_default(),
        };
        if ps.contains('❓') {
            return Err(format!("the English phonemiser cannot read '{}'", t.text));
        }
        let ps = ps.trim();
        if ps.is_empty() {
            continue;
        }
        out.push_str(ps);
        if spaced {
            out.push(' ');
        }
    }
    let mut out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    // misaki's American lexicons write the flap `T`, which misaki-rs turns into `ɾ`.
    if !british {
        out = out.replace('ɾ', "T");
    }
    Ok(out)
}

/// `text` with the numbers misaki reads its own way written as the words it reads.
///
/// A number of 4 digits alone is read as a year, as `num2words(to='year')` does: `4096` is
/// `40 96`, `1900` is `19 hundred`, `1905` is `19 oh 5`.
/// A year whose hundreds end in 0 and whose rest is under 10, such as `2005`, stays a number.
/// A decimal number is its whole part, `point`, then each digit: `3.25` is `3 point 2 5`.
fn numbers(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.' || chars[i] == ',') {
            i += 1;
        }
        // A mark that ends the run ends the sentence, not the number.
        let mut end = i;
        while end > start && !chars[end - 1].is_ascii_digit() {
            end -= 1;
        }
        let run: String = chars[start..end].iter().collect();
        let glued = (start > 0 && chars[start - 1].is_alphanumeric())
            || (end < chars.len() && chars[end].is_alphabetic());
        out.push_str(&if glued {
            run.clone()
        } else {
            spoken_number(&run)
        });
        out.extend(&chars[end..i]);
    }
    out
}

/// The words misaki reads a bare number `run` as, or `run` itself.
fn spoken_number(run: &str) -> String {
    if run.len() == 4 && run.bytes().all(|b| b.is_ascii_digit()) {
        let n: u32 = run.parse().unwrap_or(0);
        let (high, low) = (n / 100, n % 100);
        if high % 10 == 0 && low < 10 {
            return run.to_string();
        }
        return match low {
            0 => format!("{high} hundred"),
            1..=9 => format!("{high} oh {low}"),
            _ => format!("{high} {low}"),
        };
    }
    if let Some((whole, frac)) = run.split_once('.') {
        let simple = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if simple(whole) && simple(frac) {
            let digits: Vec<String> = frac.chars().map(|c| c.to_string()).collect();
            return format!("{whole} point {}", digits.join(" "));
        }
    }
    run.to_string()
}

/// misaki-rs's engine with misaki's own lexicons, British when `british` is set.
///
/// misaki-rs carries lexicons rewritten in espeak-ng's IPA, which the style-vector models were
/// not trained on.
/// misaki 0.9.4's gold and silver lexicons replace them, grown with their capitalised and
/// lower-case forms as misaki grows them, an entry of the file winning over a grown one.
fn misaki_english(british: bool) -> Result<misaki_rs::G2P, String> {
    use misaki_rs::lexicon::PhonemeEntry;
    use std::collections::HashMap;
    let read = |gz: &[u8], name: &str| -> Result<HashMap<String, PhonemeEntry>, String> {
        use std::io::Read;
        let mut json = String::new();
        flate2::read::GzDecoder::new(gz)
            .read_to_string(&mut json)
            .map_err(|e| format!("the English lexicon {name}: {e}"))?;
        let raw: HashMap<String, PhonemeEntry> =
            serde_json::from_str(&json).map_err(|e| format!("the English lexicon {name}: {e}"))?;
        Ok(grow(raw))
    };
    let (gold, silver) = if british {
        (
            read(include_bytes!("misaki/gb_gold.json.gz"), "gb_gold")?,
            read(include_bytes!("misaki/gb_silver.json.gz"), "gb_silver")?,
        )
    } else {
        (
            read(include_bytes!("misaki/us_gold.json.gz"), "us_gold")?,
            read(include_bytes!("misaki/us_silver.json.gz"), "us_silver")?,
        )
    };
    let mut g2p = misaki_rs::G2P::new(if british {
        misaki_rs::Language::EnglishGB
    } else {
        misaki_rs::Language::EnglishUS
    });
    g2p.lexicon.golds = gold;
    g2p.lexicon.silvers = silver;
    Ok(g2p)
}

/// `d` with each lower-case word also under its capitalised form, and each capitalised word
/// also under its lower-case form (`Lexicon.grow_dictionary` of misaki).
///
/// Words of one character are not grown.
/// An entry of `d` wins over a grown one.
fn grow<V: Clone>(d: std::collections::HashMap<String, V>) -> std::collections::HashMap<String, V> {
    let mut grown = std::collections::HashMap::with_capacity(2 * d.len());
    for (k, v) in &d {
        if k.chars().count() < 2 {
            continue;
        }
        let lower = k.to_lowercase();
        let mut cs = lower.chars();
        let capital = match cs.next() {
            Some(f) => f.to_uppercase().collect::<String>() + cs.as_str(),
            None => String::new(),
        };
        if *k == lower {
            if *k != capital {
                grown.insert(capital, v.clone());
            }
        } else if *k == capital {
            grown.insert(lower, v.clone());
        }
    }
    grown.extend(d);
    grown
}

/// `text` with straight double quotes turned into opening and closing quotes, as misaki does.
fn quotes(text: &str) -> String {
    let mut open = true;
    text.chars()
        .map(|c| {
            if c == '"' {
                let q = if open { '“' } else { '”' };
                open = !open;
                q
            } else {
                c
            }
        })
        .collect()
}

/// The version espeak-ng reports, `None` when it is not installed.
pub fn espeak_version() -> Option<&'static str> {
    static VERSION: OnceLock<Option<String>> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            let out = std::process::Command::new("espeak-ng")
                .arg("--version")
                .output()
                .ok()?;
            let text = String::from_utf8_lossy(&out.stdout);
            text.split_whitespace()
                .find(|w| w.chars().next().is_some_and(|c| c.is_ascii_digit()))
                .map(str::to_string)
        })
        .as_deref()
}

/// The phonemes of `text` in the espeak-ng voice `voice`, mapped to misaki's symbols
/// (`EspeakG2P` of misaki).
pub fn espeak_misaki(voice: &str, text: &str) -> Result<String, String> {
    let text = text
        .replace('«', "\u{201c}")
        .replace('»', "\u{201d}")
        .replace('(', "«")
        .replace(')', "»");
    let ps = espeak_punctuated(voice, &text)?;
    let ps = ESPEAK_TO_MISAKI
        .iter()
        .fold(ps, |acc, (k, v)| acc.replace(k, v));
    Ok(ps
        .replace(['^', '-'], "")
        .replace('«', "(")
        .replace('»', ")"))
}

/// The IPA of `text` in the espeak-ng voice `voice`, stresses kept, the phonemes of one sound
/// tied by `^`, the punctuation put back where it was (`phonemizer` with
/// `preserve_punctuation`).
pub fn espeak_punctuated(voice: &str, text: &str) -> Result<String, String> {
    let (chunks, marks) = preserve(text);
    let phonemised = chunks
        .iter()
        .filter(|c| !c.is_empty())
        .map(|c| espeak_ipa(voice, c))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(restore(phonemised, marks).trim().to_string())
}

/// Where a run of punctuation sat in its line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Begin,
    End,
    Inner,
    Alone,
}

/// Whether `c` is one of the punctuation marks.
fn is_mark(c: char) -> bool {
    MARKS.contains(c)
}

/// The runs of marks of `line` with the whitespace around them, as byte ranges.
fn mark_runs(line: &str) -> Vec<std::ops::Range<usize>> {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        // A run starts at whitespace that leads to a mark, or at a mark.
        let mut j = i;
        while j < chars.len() && chars[j].1.is_whitespace() {
            j += 1;
        }
        if j < chars.len() && is_mark(chars[j].1) {
            let start = chars[i].0;
            let mut k = j;
            loop {
                while k < chars.len() && is_mark(chars[k].1) {
                    k += 1;
                }
                let mut s = k;
                while s < chars.len() && chars[s].1.is_whitespace() {
                    s += 1;
                }
                if s < chars.len() && is_mark(chars[s].1) {
                    k = s;
                    continue;
                }
                k = s;
                break;
            }
            let end = chars.get(k).map_or(line.len(), |c| c.0);
            runs.push(start..end);
            i = k;
        } else {
            i = j.max(i + 1);
        }
    }
    runs
}

/// `line` cut at its punctuation: the pieces between the marks and the marks with their place.
fn preserve(line: &str) -> (Vec<String>, Vec<(String, Place)>) {
    let runs = mark_runs(line);
    if runs.is_empty() {
        return (vec![line.to_string()], Vec::new());
    }
    if runs.len() == 1 && runs[0] == (0..line.len()) {
        return (Vec::new(), vec![(line.to_string(), Place::Alone)]);
    }
    let last = runs.len() - 1;
    let marks: Vec<(String, Place)> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let place = if i == 0 && r.start == 0 {
                Place::Begin
            } else if i == last && r.end == line.len() {
                Place::End
            } else {
                Place::Inner
            };
            (line[r.clone()].to_string(), place)
        })
        .collect();
    let mut chunks = Vec::new();
    let mut rest = line.to_string();
    for (mark, _) in &marks {
        match rest.split_once(mark.as_str()) {
            Some((prefix, suffix)) => {
                chunks.push(prefix.to_string());
                rest = suffix.to_string();
            }
            None => chunks.push(String::new()),
        }
    }
    chunks.push(rest);
    (chunks, marks)
}

/// The phonemised pieces with the marks put back (`Punctuation.restore` of `phonemizer`).
fn restore(mut text: Vec<String>, mut marks: Vec<(String, Place)>) -> String {
    let mut out = Vec::new();
    text.reverse();
    marks.reverse();
    while !text.is_empty() || !marks.is_empty() {
        if marks.is_empty() {
            while let Some(line) = text.pop() {
                out.push(if line.ends_with(' ') {
                    line
                } else {
                    line + " "
                });
            }
        } else if text.is_empty() {
            let mut joined = String::new();
            while let Some((m, _)) = marks.pop() {
                joined.push_str(&m);
            }
            out.push(joined);
        } else {
            let (mark, place) = marks.pop().expect("a mark is left");
            let last = text.len() - 1;
            if text[last].ends_with(' ') {
                text[last].pop();
            }
            match place {
                Place::Begin => text[last] = format!("{mark}{}", text[last]),
                Place::End => {
                    let line = text.pop().expect("a line is left");
                    let sep = if mark.ends_with(' ') { "" } else { " " };
                    out.push(format!("{line}{mark}{sep}"));
                }
                Place::Alone => {
                    let sep = if mark.ends_with(' ') { "" } else { " " };
                    out.push(format!("{mark}{sep}"));
                }
                Place::Inner => {
                    if text.len() == 1 {
                        text[last].push_str(&mark);
                    } else {
                        let first = text.pop().expect("a line is left");
                        let next = text.len() - 1;
                        text[next] = format!("{first}{mark}{}", text[next]);
                    }
                }
            }
        }
    }
    out.concat()
}

/// The IPA espeak-ng gives for `text` in `voice`, words separated by one space, each followed
/// by a space (`EspeakBackend` of `phonemizer` with a tie and `remove-flags`).
fn espeak_ipa(voice: &str, text: &str) -> Result<String, String> {
    use std::io::Write;
    let mut child = std::process::Command::new("espeak-ng")
        .args(["-q", "-v", voice, "--ipa", "--tie=\u{361}", "--stdin"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("espeak-ng is needed to phonemise '{voice}' and cannot run: {e}"))?;
    child
        .stdin
        .take()
        .ok_or("espeak-ng: no input pipe")?
        .write_all(text.as_bytes())
        .map_err(|e| format!("espeak-ng input: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("espeak-ng: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "espeak-ng -v {voice} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let raw = String::from_utf8_lossy(&out.stdout);
    let mut line = raw.trim().replace('\n', " ").replace("  ", " ");
    while line.contains("__") {
        line = line.replace("__", "_");
    }
    let line = line.replace("_ ", " ");
    let line = remove_flags(&line);
    let mut out = String::new();
    for word in line.split(' ') {
        out.push_str(&word.trim().replace('\u{361}', "^"));
        out.push(' ');
    }
    Ok(out)
}

/// `line` without the language switch flags espeak-ng writes in parentheses.
fn remove_flags(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut depth = 0usize;
    for c in line.chars() {
        match c {
            '(' => depth += 1,
            ')' if depth > 0 => depth -= 1,
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_is_cut_and_put_back_as_phonemizer_does() {
        let (chunks, marks) = preserve("hello, my world!");
        assert_eq!(chunks, vec!["hello", "my world", ""]);
        assert_eq!(
            marks,
            vec![
                (", ".to_string(), Place::Inner),
                ("!".to_string(), Place::End)
            ]
        );
        let back = restore(vec!["A ".into(), "B C ".into()], marks);
        assert_eq!(back, "A, B C! ");
    }

    #[test]
    fn a_line_of_marks_alone_is_kept() {
        let (chunks, marks) = preserve("...");
        assert!(chunks.is_empty());
        assert_eq!(restore(Vec::new(), marks), "...");
    }

    #[test]
    fn a_leading_mark_starts_the_first_piece() {
        let (chunks, marks) = preserve("¿Cómo estás?");
        assert_eq!(chunks, vec!["", "Cómo estás", ""]);
        let pieces: Vec<String> = chunks
            .into_iter()
            .filter(|c| !c.is_empty())
            .map(|c| format!("{c} "))
            .collect();
        assert_eq!(restore(pieces, marks), "¿Cómo estás? ");
    }

    #[test]
    fn plain_ipa_maps_to_the_english_symbols() {
        let front = Front::English { british: false };
        assert_eq!(front.from_ipa("lˈoʊkən"), "lˈOkən");
    }

    #[test]
    fn years_and_decimals_are_written_as_misaki_reads_them() {
        assert_eq!(
            numbers("Read 4096 tokens in 3.5 seconds."),
            "Read 40 96 tokens in 3 point 5 seconds."
        );
        assert_eq!(
            numbers("In 1900, 1905 and 2005."),
            "In 19 hundred, 19 oh 5 and 2005."
        );
        assert_eq!(numbers("12,000 and v2.1 and 42"), "12,000 and v2.1 and 42");
    }

    #[test]
    fn straight_quotes_open_then_close() {
        assert_eq!(quotes("a \"b\" c"), "a “b” c");
    }
}
