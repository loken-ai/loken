//! Text preparation for speech synthesis.
//!
//! Every speech model reads the text through `prepare`.
//! It spells acronyms, replaces the words of the pronunciation lexicon and reads inline
//! pronunciations.
//! The lexicon is the English file `speech_lexicon.tsv`, built into the binary, with the files
//! `speech_lexicons` names read on top of it.

use std::collections::HashMap;
use std::sync::OnceLock;

/// A lexicon entry indicating how to handle a word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Entry {
    /// Say this word as text (replacement text).
    Say(String),
    /// Pronounce this word using IPA transcription.
    Ipa(String),
}

/// A pronunciation lexicon mapping words to their speech representation.
#[derive(Debug, Default)]
pub struct Lexicon {
    entries: HashMap<String, Entry>,
}

/// Process-wide lexicon, set once at startup via `install`.
static LEXICON: OnceLock<Lexicon> = OnceLock::new();

impl Lexicon {
    /// The lexicon of the file `speech_lexicon.tsv`, which the binary carries.
    pub fn builtin() -> Lexicon {
        Lexicon::parse_ours(include_str!("speech_lexicon.tsv"))
            .unwrap_or_else(|e| panic!("Failed to parse builtin lexicon: {}", e))
    }

    /// Parses the custom format: TERM<TAB>say|ipa<TAB>TEXT.
    /// Returns a lexicon with all valid entries, erroring on malformed lines.
    /// Each line must have exactly three tab-separated fields.
    /// Line numbers are 1-indexed in error messages.
    pub fn parse_ours(text: &str) -> Result<Lexicon, String> {
        let mut entries = HashMap::new();
        for (line_num, line) in text.lines().enumerate() {
            let line_num = line_num + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = trimmed.splitn(3, '\t').collect();
            if parts.len() != 3 {
                return Err(format!(
                    "Line {}: expected 3 tab-separated fields, got {}",
                    line_num,
                    parts.len()
                ));
            }
            let term = parts[0].to_string();
            let kind = parts[1];
            let value = parts[2].to_string();
            let entry = if kind == "say" {
                Entry::Say(value)
            } else if kind == "ipa" {
                Entry::Ipa(value)
            } else {
                return Err(format!(
                    "Line {}: unknown kind '{}', expected 'say' or 'ipa'",
                    line_num, kind
                ));
            };
            entries.insert(term, entry);
        }
        Ok(Lexicon { entries })
    }

    /// Parses CMUdict format: WORD  PH1 PH2 ... (two spaces after word).
    /// Comments start with ;;;, alternate pronunciations WORD(2) are skipped.
    /// Each ARPAbet phoneme is converted to IPA with stress markers.
    /// Words are stored in uppercase; lookups are case-insensitive.
    pub fn parse_cmudict(text: &str) -> Lexicon {
        let mut entries: HashMap<String, Entry> = HashMap::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with(";;;") {
                continue;
            }
            if trimmed.starts_with('(') || trimmed.contains("(2)") {
                continue;
            }
            let mut parts = trimmed.splitn(2, "  ");
            let word = parts.next().unwrap_or("");
            let pron = parts.next().unwrap_or("");
            if word.is_empty() || pron.is_empty() {
                continue;
            }
            let ipa = Self::arpabet_to_ipa(pron);
            entries.insert(word.to_uppercase(), Entry::Ipa(ipa));
        }
        Lexicon { entries }
    }

    /// Converts ARPAbet phonemes to IPA with stress markers.
    /// Stress 1 adds ˈ before the vowel, stress 2 adds ˌ before the vowel.
    /// ER becomes ɚ when unstressed (stress digit 0).
    ///
    /// This is also used by `parse_pls` to convert x-arpabet, arpabet, and cmu-arpabet
    /// phonemes to IPA when reading W3C Pronunciation Lexicon Specification files.
    pub(crate) fn arpabet_to_ipa(phonemes: &str) -> String {
        let mut result = String::new();
        for token in phonemes.split_whitespace() {
            let (ipa, stress_digit) = Self::phoneme_to_ipa(token);
            if stress_digit == 1 {
                result.push('ˈ');
            } else if stress_digit == 2 {
                result.push('ˌ');
            }
            result.push_str(ipa);
        }
        result
    }

    /// Converts a single ARPAbet phoneme to IPA and returns the stress digit.
    fn phoneme_to_ipa(phoneme: &str) -> (&'static str, u8) {
        let phoneme_upper = phoneme.to_uppercase();
        let phoneme = phoneme_upper.as_str();
        let (base, stress_digit) = phoneme.split_at(
            phoneme
                .chars()
                .position(|c| c.is_ascii_digit())
                .unwrap_or(phoneme.len()),
        );
        let stress_digit = if stress_digit.is_empty() {
            0
        } else {
            stress_digit
                .chars()
                .next()
                .unwrap()
                .to_digit(10)
                .unwrap_or(0) as u8
        };
        let ipa = match base {
            "AA" => "ɑ",
            "AE" => "æ",
            "AH" if stress_digit == 0 => "ə",
            "AH" => "ʌ",
            "AO" => "ɔ",
            "AW" => "aʊ",
            "AY" => "aɪ",
            "B" => "b",
            "CH" => "tʃ",
            "D" => "d",
            "DH" => "ð",
            "EH" => "ɛ",
            "ER" if stress_digit == 0 => "ɚ",
            "ER" => "ɝ",
            "EY" => "eɪ",
            "F" => "f",
            "G" => "ɡ",
            "HH" => "h",
            "IH" => "ɪ",
            "IY" => "i",
            "JH" => "dʒ",
            "K" => "k",
            "L" => "l",
            "M" => "m",
            "N" => "n",
            "NG" => "ŋ",
            "OW" => "oʊ",
            "OY" => "ɔɪ",
            "P" => "p",
            "R" => "ɹ",
            "S" => "s",
            "SH" => "ʃ",
            "T" => "t",
            "TH" => "θ",
            "UH" => "ʊ",
            "UW" => "u",
            "V" => "v",
            "W" => "w",
            "Y" => "j",
            "Z" => "z",
            "ZH" => "ʒ",
            _ => "",
        };
        (ipa, stress_digit)
    }

    /// Merges another lexicon into this one.
    /// An entry of `other` replaces the entry of `self` for the same term.
    pub fn merge(&mut self, other: Lexicon) {
        self.entries.extend(other.entries);
    }

    /// The entry of `word`.
    ///
    /// A term matches its own spelling, and that spelling with a capital first letter.
    /// A term written in capitals alone matches the word in any case.
    fn lookup(&self, word: &str) -> Option<&Entry> {
        if let Some(entry) = self.entries.get(word) {
            return Some(entry);
        }
        let mut chars = word.chars();
        let first = chars.next()?;
        if first.is_uppercase() {
            let lowered: String = first.to_lowercase().chain(chars).collect();
            if let Some(entry) = self.entries.get(&lowered) {
                return Some(entry);
            }
        }
        self.entries.get(&word.to_uppercase())
    }
}

/// A run of text prepared for speech.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// Words a model reads by its own rules.
    Text(String),
    /// A word said with an IPA pronunciation.
    Ipa { word: String, ipa: String },
}

/// Text prepared for speech, as runs of words and of pronunciations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prepared {
    pieces: Vec<Piece>,
}

impl Prepared {
    /// The runs in the order they are said.
    /// 2 adjacent runs are never both `Piece::Text`.
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// The text a model that reads letters takes.
    /// Each pronunciation is written as an English respelling of its IPA.
    /// A pronunciation without a respelling is written as its word.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for piece in &self.pieces {
            match piece {
                Piece::Text(text) => out.push_str(text),
                Piece::Ipa { word, ipa } => {
                    let respelt = respell(ipa);
                    if respelt.trim().is_empty() {
                        out.push_str(word);
                    } else {
                        out.push_str(&respelt);
                    }
                }
            }
        }
        out
    }

    fn push_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(Piece::Text(last)) = self.pieces.last_mut() {
            last.push_str(text);
        } else {
            self.pieces.push(Piece::Text(text.to_string()));
        }
    }

    fn push_ipa(&mut self, word: &str, ipa: &str) {
        self.pieces.push(Piece::Ipa {
            word: word.to_string(),
            ipa: ipa.trim().to_string(),
        });
    }
}

/// Prepares `text` for a speech model.
///
/// A `<speak>` document is first reduced to the inline form of `inline_form`.
/// An inline pronunciation becomes a `Piece::Ipa`.
/// A `<sub alias>` is said as its alias, untouched.
/// A `<say-as>` that interprets its words as `characters` or `spell-out` spells them.
/// A word of the lexicon is replaced by its entry.
/// An acronym, found by `spelled`, is spelt letter by letter.
/// Any other character is kept as it is.
pub fn prepare(text: &str, lexicon: &Lexicon) -> Prepared {
    let text = inline_form(text);
    let mut out = Prepared::default();
    let mut rest: &str = &text;
    while let Some((at, len, markup)) = next_markup(rest) {
        words(&rest[..at], lexicon, &mut out);
        match markup {
            Markup::Ipa { word, ipa } => out.push_ipa(&word, &ipa),
            Markup::Say(alias) => out.push_text(&alias),
            Markup::Spell(word) => out.push_text(&spell(&word)),
            Markup::Words(word) => words(&word, lexicon, &mut out),
        }
        rest = &rest[at + len..];
    }
    words(rest, lexicon, &mut out);
    out
}

/// The byte ranges of `text` that hold an inline pronunciation or an inline SSML element.
/// A cut inside one of them breaks it.
pub fn markup_spans(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut spans = Vec::new();
    let mut offset = 0;
    while let Some((at, len, _)) = next_markup(&text[offset..]) {
        spans.push(offset + at..offset + at + len);
        offset += at + len;
    }
    spans
}

/// `text` with a `<speak>` document reduced to plain text and inline SSML elements.
///
/// The elements `phoneme`, `sub` and `say-as` are kept, written again.
/// A `break` becomes a space.
/// Any other element is replaced by its content.
/// Entities are decoded in the text between elements.
/// A text that is not a `<speak>` document is returned unchanged.
pub fn inline_form(text: &str) -> std::borrow::Cow<'_, str> {
    let trimmed = text.trim();
    if !trimmed.starts_with('<') {
        return std::borrow::Cow::Borrowed(text);
    }
    let Ok(doc) = roxmltree::Document::parse(trimmed) else {
        return std::borrow::Cow::Borrowed(text);
    };
    if !doc.root_element().has_tag_name("speak") {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::new();
    write_inline(doc.root_element(), &mut out);
    std::borrow::Cow::Owned(out.trim().to_string())
}

/// Writes the content of `node` in the inline form of `inline_form`.
fn write_inline(node: roxmltree::Node, out: &mut String) {
    for child in node.children() {
        if child.is_text() {
            out.push_str(child.text().unwrap_or_default());
            continue;
        }
        if !child.is_element() {
            continue;
        }
        if child.has_tag_name("break") {
            out.push(' ');
            continue;
        }
        match element_markup(child) {
            Some(Markup::Ipa { word, ipa }) => out.push_str(&format!(
                "<phoneme alphabet=\"ipa\" ph=\"{}\">{}</phoneme>",
                escape(&ipa),
                escape(&word)
            )),
            Some(Markup::Say(alias)) => out.push_str(&format!(
                "<sub alias=\"{}\">{}</sub>",
                escape(&alias),
                escape(&alias)
            )),
            Some(Markup::Spell(word)) => out.push_str(&format!(
                "<say-as interpret-as=\"characters\">{}</say-as>",
                escape(&word)
            )),
            Some(Markup::Words(_)) | None => write_inline(child, out),
        }
    }
}

/// `text` with the 4 characters XML reserves in an attribute written as entities.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// What a piece of markup asks to be said.
enum Markup {
    /// A word and its IPA.
    Ipa { word: String, ipa: String },
    /// Words said as written, with no lexicon and no spelling.
    Say(String),
    /// Words spelt letter by letter.
    Spell(String),
    /// Words read like the text around them.
    Words(String),
}

/// The first markup of `text`: its byte offset, its byte length and what it says.
fn next_markup(text: &str) -> Option<(usize, usize, Markup)> {
    text.char_indices().find_map(|(at, c)| {
        let found = match c {
            '<' => ssml_element(&text[at..]),
            '[' => misaki_marker(&text[at..]),
            _ => None,
        };
        found.map(|(len, markup)| (at, len, markup))
    })
}

/// The SSML elements read inline.
const INLINE_ELEMENTS: [&str; 3] = ["phoneme", "sub", "say-as"];

/// An SSML element read inline at the start of `text`, with its byte length.
/// The element runs from its start tag to the first end tag of its name, and parses as XML.
fn ssml_element(text: &str) -> Option<(usize, Markup)> {
    let tag = &text[1..];
    let name = INLINE_ELEMENTS.into_iter().find(|name| {
        tag.strip_prefix(name)
            .and_then(|after| after.chars().next())
            .is_some_and(|c| c == '>' || c.is_whitespace())
    })?;
    let close = format!("</{name}>");
    let len = text.find(&close)? + close.len();
    let doc = roxmltree::Document::parse(&text[..len]).ok()?;
    Some((len, element_markup(doc.root_element())?))
}

/// What the inline SSML element `node` says, `None` for another element.
///
/// A `phoneme` in the alphabet `ipa`, the default, gives its `ph` as IPA.
/// A `phoneme` in `x-arpabet`, `arpabet` or `cmu-arpabet` gives its `ph` converted to IPA.
/// A `phoneme` in another alphabet, or without `ph`, is read as its words.
/// A `sub` gives its `alias`.
/// A `say-as` that interprets its words as `characters` or `spell-out` spells them.
fn element_markup(node: roxmltree::Node) -> Option<Markup> {
    let content: String = node
        .descendants()
        .filter(|n| n.is_text())
        .filter_map(|n| n.text())
        .collect();
    let markup = match node.tag_name().name() {
        "phoneme" => match (
            node.attribute("alphabet").unwrap_or("ipa"),
            node.attribute("ph"),
        ) {
            ("ipa", Some(ph)) => Markup::Ipa {
                word: content,
                ipa: ph.to_string(),
            },
            ("x-arpabet" | "arpabet" | "cmu-arpabet", Some(ph)) => Markup::Ipa {
                word: content,
                ipa: Lexicon::arpabet_to_ipa(ph),
            },
            _ => Markup::Words(content),
        },
        "sub" => match node.attribute("alias") {
            Some(alias) => Markup::Say(alias.to_string()),
            None => Markup::Words(content),
        },
        "say-as" => match node.attribute("interpret-as") {
            Some("characters" | "spell-out") => Markup::Spell(content),
            _ => Markup::Words(content),
        },
        _ => return None,
    };
    Some(markup)
}

/// The inline pronunciation misaki reads, `[word](/ipa/)`, at the start of `text`, with its byte
/// length.
/// The word holds no bracket and the IPA no slash or parenthesis, both on one line.
fn misaki_marker(text: &str) -> Option<(usize, Markup)> {
    let close = text.find(']')?;
    let word = &text[1..close];
    if word.trim().is_empty() || word.contains(['[', '\n']) {
        return None;
    }
    let after = text[close + 1..].strip_prefix("(/")?;
    let end = after.find("/)")?;
    let ipa = &after[..end];
    if ipa.trim().is_empty() || ipa.contains(['/', '(', ')', '\n']) {
        return None;
    }
    let markup = Markup::Ipa {
        word: word.to_string(),
        ipa: ipa.to_string(),
    };
    Some((close + "](/".len() + end + "/)".len(), markup))
}

/// Reads the plain text `text` into `out`, word by word.
/// A word is a run of alphanumeric characters.
/// Every other character is kept.
fn words(text: &str, lexicon: &Lexicon, out: &mut Prepared) {
    let mut start = None;
    for (at, c) in text.char_indices() {
        match (c.is_alphanumeric(), start) {
            (true, None) => start = Some(at),
            (true, Some(_)) => {}
            (false, from) => {
                if let Some(from) = from {
                    word(&text[from..at], lexicon, out);
                    start = None;
                }
                out.push_text(&text[at..at + c.len_utf8()]);
            }
        }
    }
    if let Some(from) = start {
        word(&text[from..], lexicon, out);
    }
}

/// Reads the word `word` into `out`: its lexicon entry, else its spelling, else itself.
fn word(word: &str, lexicon: &Lexicon, out: &mut Prepared) {
    match lexicon.lookup(word) {
        Some(Entry::Say(text)) => out.push_text(text),
        Some(Entry::Ipa(ipa)) => out.push_ipa(word, ipa),
        None => match spelled(word) {
            Some(spelt) => out.push_text(&spelt),
            None => out.push_text(word),
        },
    }
}

/// The spoken form of `word` when it holds an acronym, `None` otherwise.
///
/// A run of 2 capitals or more with a final `s` is spelt, then takes `'s`: `GPUs`.
/// A word with 2 capitals or more, and more capitals than small letters, is spelt whole: `KV`, `MoE`.
/// Otherwise each camel-case part made of 2 capitals or more is spelt: `OpenAI`, `macOS`.
fn spelled(word: &str) -> Option<String> {
    if let Some(stem) = word.strip_suffix('s').filter(|stem| is_capital_run(stem)) {
        return Some(format!("{}'s", spell(stem)));
    }
    let capitals = word.chars().filter(|c| c.is_uppercase()).count();
    let small = word.chars().filter(|c| c.is_lowercase()).count();
    if capitals >= 2 && capitals > small {
        return Some(spell(word));
    }
    let parts = camel_parts(word);
    if !parts.iter().any(|part| is_capital_run(part)) {
        return None;
    }
    let spoken: Vec<String> = parts
        .iter()
        .map(|part| {
            if is_capital_run(part) {
                spell(part)
            } else {
                part.to_string()
            }
        })
        .collect();
    Some(spoken.join(" "))
}

/// Whether `part` holds 2 capitals or more and no small letter.
fn is_capital_run(part: &str) -> bool {
    part.chars().filter(|c| c.is_uppercase()).count() >= 2 && !part.chars().any(char::is_lowercase)
}

/// `word` cut before a capital that follows a small letter.
/// It is also cut before the last capital of a run when a small letter follows that capital.
fn camel_parts(word: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = word.char_indices().collect();
    let mut parts = Vec::new();
    let mut from = 0;
    for i in 1..chars.len() {
        let (at, c) = chars[i];
        let before = chars[i - 1].1;
        let small_after = chars.get(i + 1).is_some_and(|&(_, n)| n.is_lowercase());
        if c.is_uppercase() && (before.is_lowercase() || (before.is_uppercase() && small_after)) {
            parts.push(&word[from..at]);
            from = at;
        }
    }
    parts.push(&word[from..]);
    parts
}

/// `word` spelt letter by letter: each letter as a capital, separated by spaces.
/// A run of digits stays one number.
fn spell(word: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut digits = String::new();
    for c in word.chars() {
        if c.is_numeric() {
            digits.push(c);
            continue;
        }
        if !digits.is_empty() {
            tokens.push(std::mem::take(&mut digits));
        }
        if c.is_alphabetic() {
            tokens.push(c.to_uppercase().collect());
        }
    }
    if !digits.is_empty() {
        tokens.push(digits);
    }
    tokens.join(" ")
}

/// The IPA symbols written in English letters, the 2-symbol sounds first.
const RESPELLING: [(&str, &str); 66] = [
    ("tʃ", "ch"),
    ("dʒ", "j"),
    ("eɪ", "ay"),
    ("aɪ", "eye"),
    ("aʊ", "ow"),
    ("ɔɪ", "oy"),
    ("oʊ", "oh"),
    ("əʊ", "oh"),
    ("ɪə", "eer"),
    ("ɛə", "air"),
    ("ʊə", "oor"),
    ("p", "p"),
    ("b", "b"),
    ("t", "t"),
    ("d", "d"),
    ("k", "k"),
    ("ɡ", "g"),
    ("g", "g"),
    ("f", "f"),
    ("v", "v"),
    ("θ", "th"),
    ("ð", "th"),
    ("s", "s"),
    ("z", "z"),
    ("ʃ", "sh"),
    ("ʒ", "zh"),
    ("h", "h"),
    ("m", "m"),
    ("n", "n"),
    ("ŋ", "ng"),
    ("l", "l"),
    ("ɫ", "l"),
    ("ɹ", "r"),
    ("r", "r"),
    ("ʁ", "r"),
    ("ɾ", "t"),
    ("w", "w"),
    ("j", "y"),
    ("ʔ", ""),
    ("x", "kh"),
    ("ç", "h"),
    ("ɣ", "g"),
    ("β", "v"),
    ("ɲ", "ny"),
    ("ʎ", "ly"),
    ("i", "ee"),
    ("ɪ", "i"),
    ("e", "ay"),
    ("ɛ", "e"),
    ("æ", "a"),
    ("a", "ah"),
    ("ɑ", "ah"),
    ("ɒ", "o"),
    ("ɔ", "aw"),
    ("o", "oh"),
    ("ʊ", "oo"),
    ("u", "oo"),
    ("ʌ", "uh"),
    ("ə", "uh"),
    ("ɐ", "uh"),
    ("ɚ", "er"),
    ("ɝ", "er"),
    ("ɜ", "er"),
    ("ɨ", "i"),
    ("ʉ", "oo"),
    ("y", "ew"),
];

/// The IPA marks `respell` drops: stress, length, syllable breaks, ties and diacritics.
const IPA_MARKS: [char; 12] = [
    'ˈ', 'ˌ', 'ː', 'ˑ', '.', '\u{0361}', '\u{035C}', '\u{0303}', '\u{0329}', '\u{032F}',
    '\u{0325}', '\u{02B0}',
];

/// `ipa` written in English letters, for a model that reads letters.
/// A space stays a space.
/// A symbol absent from `RESPELLING` is dropped.
fn respell(ipa: &str) -> String {
    let symbols: String = ipa.chars().filter(|c| !IPA_MARKS.contains(c)).collect();
    let mut out = String::new();
    let mut rest = symbols.as_str();
    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            out.push(' ');
            rest = &rest[c.len_utf8()..];
            continue;
        }
        match RESPELLING
            .iter()
            .find(|(symbol, _)| rest.starts_with(symbol))
        {
            Some((symbol, letters)) => {
                out.push_str(letters);
                rest = &rest[symbol.len()..];
            }
            None => rest = &rest[c.len_utf8()..],
        }
    }
    out
}

/// Parses a W3C Pronunciation Lexicon Specification file.
///
/// The root `lexicon` carries an `alphabet` attribute; each `lexeme` holds one or more
/// `grapheme` elements and, in document order, `alias` and `phoneme` elements, a `phoneme`
/// possibly with its own `alphabet`. The first `alias` or `phoneme` of a lexeme gives every
/// grapheme of it its entry: an `alias` is `Entry::Say(text)`; a `phoneme` in the alphabet
/// `ipa` is `Entry::Ipa(text)`; a `phoneme` in `x-arpabet`, `arpabet` or `cmu-arpabet` is
/// converted with `Lexicon::arpabet_to_ipa`; a lexeme whose first pronunciation is in another
/// alphabet (such as `x-sampa`) is skipped. Tag names are matched by their local name,
/// whatever the namespace. Graphemes are stored in uppercase; lookups are case-insensitive.
pub fn parse_pls(text: &str) -> Result<Lexicon, String> {
    let doc = roxmltree::Document::parse(text).map_err(|e| format!("XML parse error: {e}"))?;

    let mut entries = HashMap::new();

    // Iterate over lexeme elements (local name "lexeme", any namespace)
    for lexeme in doc.descendants().filter(|node| node.has_tag_name("lexeme")) {
        // Collect all graphemes from this lexeme (grapheme elements under lexeme)
        let mut graphemes: Vec<String> = Vec::new();
        for grapheme_node in lexeme
            .descendants()
            .filter(|node| node.has_tag_name("grapheme"))
        {
            if let Some(text) = grapheme_node
                .text()
                .map(str::trim)
                .filter(|t| !t.is_empty())
            {
                graphemes.push(text.to_uppercase());
            }
        }

        // Skip if no graphemes
        if graphemes.is_empty() {
            continue;
        }

        // The first alias or phoneme with text gives the entry of every grapheme.
        let Some((pron_node, text)) = lexeme
            .descendants()
            .filter(|node| node.has_tag_name("alias") || node.has_tag_name("phoneme"))
            .find_map(|node| {
                let text = node.text().map(str::trim).filter(|t| !t.is_empty())?;
                Some((node, text))
            })
        else {
            continue;
        };
        // A phoneme takes its own alphabet, else the alphabet of the lexicon, else IPA.
        let alphabet = pron_node
            .attribute("alphabet")
            .or_else(|| doc.root_element().attribute("alphabet"))
            .unwrap_or("ipa");
        let entry = if pron_node.has_tag_name("alias") {
            Entry::Say(text.to_string())
        } else {
            match alphabet {
                "ipa" => Entry::Ipa(text.to_string()),
                "x-arpabet" | "arpabet" | "cmu-arpabet" => {
                    Entry::Ipa(Lexicon::arpabet_to_ipa(text))
                }
                // A lexeme in another alphabet is skipped.
                _ => continue,
            }
        };
        for grapheme in &graphemes {
            entries.insert(grapheme.clone(), entry.clone());
        }
    }

    Ok(Lexicon { entries })
}

/// Reads a lexicon file, detecting its format from the file content.
///
/// A file whose first non-whitespace character is `<` is read as a W3C PLS lexicon.
/// Otherwise, a file whose first non-comment, non-empty line contains a tab is read
/// as our format; any other file is read as CMUdict. An IO error or parse error names the path.
pub fn read_file(path: &std::path::Path) -> Result<Lexicon, String> {
    let content =
        std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path.display(), e))?;

    let trimmed = content.trim();

    // Check if first non-whitespace character is '<' -> PLS
    if trimmed.starts_with('<') {
        parse_pls(&content)
    } else {
        // Determine format from first meaningful line
        let first_line = trimmed
            .lines()
            .find(|l| {
                !l.trim().is_empty() && !l.trim().starts_with('#') && !l.trim().starts_with(";;;")
            })
            .unwrap_or("");

        if first_line.contains('\t') {
            Lexicon::parse_ours(&content)
        } else {
            Ok(Lexicon::parse_cmudict(&content))
        }
    }
}

/// Merges lexicons from paths, starting from the built-in lexicon.
///
/// Later files win for entries they share. Returns the merged lexicon and a list of
/// warnings for files that could not be read. All files are processed regardless of
/// errors.
pub fn merged(paths: &[std::path::PathBuf]) -> (Lexicon, Vec<String>) {
    let mut lexicon = Lexicon::builtin();
    let mut warnings = Vec::new();

    for path in paths {
        match read_file(path) {
            Ok(file_lexicon) => {
                lexicon.merge(file_lexicon);
            }
            Err(e) => {
                warnings.push(e);
            }
        }
    }

    (lexicon, warnings)
}

/// Installs lexicons from paths, merging them into a process-wide lexicon.
///
/// Returns a list of warnings for files that could not be read. Files are processed
/// in order, so later files win for shared entries.
pub fn install(paths: &[std::path::PathBuf]) -> Vec<String> {
    let (lexicon, warnings) = merged(paths);
    let _ = LEXICON.set(lexicon);
    warnings
}

/// Returns the installed lexicon, or the built-in one if nothing has been installed.
///
/// This allows tests and tools that never call `install` to still get a lexicon.
pub fn lexicon() -> &'static Lexicon {
    LEXICON.get_or_init(Lexicon::builtin)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of its own, removed when dropped.
    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(tag: &str) -> Self {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Dir(crate::test_dir(&format!("speech-lexicon-{tag}-{n}")))
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// An empty lexicon file and the directory that holds it.
    fn write_temp_file() -> (std::path::PathBuf, Dir) {
        let dir = Dir::new("file");
        let path = dir.path().join("test_lexicon.txt");
        std::fs::write(&path, "").unwrap();
        (path, dir)
    }

    #[test]
    fn read_file_ours_format() {
        let (path, _guard) = write_temp_file();
        std::fs::write(&path, "TEST\tipa\t/tɛst/").unwrap();
        let lexicon = read_file(&path).unwrap();
        assert!(lexicon.entries.contains_key("TEST"));
        match lexicon.entries.get("TEST").unwrap() {
            Entry::Ipa(ipa) => assert_eq!(ipa, "/tɛst/"),
            _ => panic!("Expected Ipa entry"),
        }
    }

    #[test]
    fn read_file_cmudict_format() {
        let (path, _guard) = write_temp_file();
        std::fs::write(&path, "NASA  N AE1 S AH0").unwrap();
        let lexicon = read_file(&path).unwrap();
        assert!(lexicon.entries.contains_key("NASA"));
        match lexicon.entries.get("NASA").unwrap() {
            // NASA from CMUdict: N AE1 S AH0 -> nˈæsə (stress on 2nd syllable)
            Entry::Ipa(ipa) => assert_eq!(ipa, "nˈæsə"),
            _ => panic!("Expected Ipa entry"),
        }
    }

    #[test]
    fn read_file_pls_format() {
        let pls = r#"<?xml version="1.0"?>
<lexicon xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" alphabet="ipa">
  <lexeme><grapheme>ABC</grapheme><grapheme>ABCDEF</grapheme><alias>see bee see</alias></lexeme>
  <lexeme><grapheme>IPATEST</grapheme><phoneme alphabet="ipa">aɪˈpeɪtɛst</phoneme></lexeme>
  <lexeme><grapheme>SKIPME</grapheme><phoneme alphabet="x-sampa">skIpmi</phoneme></lexeme>
</lexicon>"#;
        let (path, _guard) = write_temp_file();
        std::fs::write(&path, pls).unwrap();
        let lexicon = read_file(&path).unwrap();
        // ABC and ABCDEF should have alias entry
        assert!(lexicon.entries.contains_key("ABC"));
        match lexicon.entries.get("ABC").unwrap() {
            Entry::Say(s) => assert_eq!(s, "see bee see"),
            _ => panic!("Expected Say entry for ABC"),
        }
        // IPATEST should have IPA entry
        assert!(lexicon.entries.contains_key("IPATEST"));
        match lexicon.entries.get("IPATEST").unwrap() {
            Entry::Ipa(ipa) => assert_eq!(ipa, "aɪˈpeɪtɛst"),
            _ => panic!("Expected Ipa entry for IPATEST"),
        }
        // SKIPME should be skipped (x-sampa)
        assert!(!lexicon.entries.contains_key("SKIPME"));
    }

    #[test]
    fn read_file_missing() {
        let path = std::path::PathBuf::from("/nonexistent/path/file.txt");
        let result = read_file(&path);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("/nonexistent/path/file.txt"));
    }

    /// A phoneme without its own alphabet takes the alphabet of the lexicon.
    #[test]
    fn parse_pls_reads_the_alphabet_of_the_lexicon() {
        let text = r#"<lexicon xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" alphabet="x-arpabet">
  <lexeme><grapheme> NASA </grapheme><phoneme> N AE1 S AH0 </phoneme></lexeme>
</lexicon>"#;
        let lexicon = parse_pls(text).unwrap();
        let ipa = Lexicon::arpabet_to_ipa("N AE1 S AH0");
        assert_eq!(lexicon.entries.get("NASA"), Some(&Entry::Ipa(ipa)));
    }

    #[test]
    fn parse_pls_malformed_xml() {
        let result = parse_pls("<lexicon><lexeme><grapheme>TEST</lexeme>");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("XML parse error"));
    }

    #[test]
    fn install_with_warnings() {
        let temp_dir = Dir::new("warnings");
        let good_path = temp_dir.path().join("good.txt");
        let bad_path = temp_dir.path().join("bad.txt");

        // Good file with a word not in the builtin lexicon
        std::fs::write(&good_path, "ABC\tsay\tV R A M").unwrap();

        let paths = vec![good_path, bad_path.as_path().to_path_buf()];
        let (lexicon, warnings) = merged(&paths);

        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("bad.txt"));

        // The good file's entry wins over builtin for a shared key
        assert!(lexicon.entries.contains_key("ABC"));
        match lexicon.entries.get("ABC").unwrap() {
            Entry::Say(s) => assert_eq!(s, "V R A M"),
            _ => panic!("Expected Say entry for ABC"),
        }
    }

    #[test]
    fn lexicon_without_install() {
        // If nothing was installed, lexicon() returns built-in
        let lex = lexicon();
        assert!(lex.entries.contains_key("VRAM")); // VRAM is in built-in
    }

    /// The sentence of the roadmap row, said by a model that reads letters.
    const ROADMAP_SENTENCE: &str =
        "The MoE model ran out of VRAM, so the KV cache hit an OOM, and TP fixed the problem.";

    /// The acronyms of the roadmap sentence are spelt from the text alone, with no lexicon.
    #[test]
    fn the_acronyms_of_a_sentence_are_spelt_without_a_lexicon() {
        let prepared = prepare(ROADMAP_SENTENCE, &Lexicon::default());
        assert_eq!(
            prepared.text(),
            "The M O E model ran out of V R A M, so the K V cache hit an O O M, and T P fixed the problem."
        );
    }

    /// The built-in lexicon says VRAM its own way and leaves the spelt acronyms spelt.
    #[test]
    fn the_builtin_lexicon_says_the_roadmap_sentence() {
        let prepared = prepare(ROADMAP_SENTENCE, &Lexicon::builtin());
        assert_eq!(
            prepared.text(),
            "The M O E model ran out of V RAM, so the K V cache hit an O O M, and T P fixed the problem."
        );
    }

    /// Plurals, camel case and digits keep their words around the spelt capitals.
    #[test]
    fn acronyms_inside_words_are_spelt_alone() {
        let prepared = prepare(
            "OpenAI ships GPUs to macOS users, an RTX4090 and NVLink.",
            &Lexicon::default(),
        );
        assert_eq!(
            prepared.text(),
            "Open A I ships G P U's to mac O S users, an R T X 4090 and N V Link."
        );
    }

    /// A text with no acronym, no lexicon word and no markup comes back as it was.
    #[test]
    fn a_plain_text_is_unchanged() {
        let lexicon = Lexicon::builtin();
        for text in [
            "I saw A cat at 9:30, then WiFi failed [see the note] and a < b > c.",
            "Le café de la Rue du Port ouvre à 9 heures.",
            "東京は晴れです。",
            "  Two  spaces,\nand a newline.  ",
            "",
        ] {
            let prepared = prepare(text, &lexicon);
            assert_eq!(prepared.text(), text);
            if text.is_empty() {
                assert!(prepared.pieces().is_empty());
            } else {
                assert_eq!(prepared.pieces(), [Piece::Text(text.to_string())]);
            }
        }
    }

    /// An SSML pronunciation reaches the phonemiser as its word and its IPA, untouched.
    #[test]
    fn an_ssml_pronunciation_reaches_the_phonemiser_intact() {
        let prepared = prepare(
            r#"Run <phoneme alphabet="ipa" ph="ˈtoʊ.mɑː.toʊ">tomato</phoneme> on KV."#,
            &Lexicon::default(),
        );
        assert_eq!(
            prepared.pieces(),
            [
                Piece::Text("Run ".to_string()),
                Piece::Ipa {
                    word: "tomato".to_string(),
                    ipa: "ˈtoʊ.mɑː.toʊ".to_string(),
                },
                Piece::Text(" on K V.".to_string()),
            ]
        );
    }

    /// The inline form of misaki gives the same pronunciation as SSML.
    #[test]
    fn a_misaki_pronunciation_reaches_the_phonemiser_intact() {
        let prepared = prepare("Say [loken](/lˈoʊkən/) twice.", &Lexicon::default());
        assert_eq!(
            prepared.pieces()[1],
            Piece::Ipa {
                word: "loken".to_string(),
                ipa: "lˈoʊkən".to_string(),
            }
        );
    }

    /// A phoneme in ARPAbet is converted to IPA, and one in another alphabet is read as its word.
    #[test]
    fn a_phoneme_in_another_alphabet_is_converted_or_read() {
        let prepared = prepare(
            r#"<phoneme alphabet="x-arpabet" ph="N AE1 S AH0">NASA</phoneme> and <phoneme alphabet="x-sampa" ph="x">word</phoneme>"#,
            &Lexicon::default(),
        );
        assert_eq!(
            prepared.pieces(),
            [
                Piece::Ipa {
                    word: "NASA".to_string(),
                    ipa: Lexicon::arpabet_to_ipa("N AE1 S AH0"),
                },
                Piece::Text(" and word".to_string()),
            ]
        );
    }

    /// A model that reads letters takes a pronunciation as an English respelling of its IPA.
    #[test]
    fn a_letter_reader_takes_a_respelling() {
        let prepared = prepare(
            r#"Meet <phoneme ph="lˈoʊkən">loken</phoneme> and [chai](/tʃaɪ/)."#,
            &Lexicon::default(),
        );
        assert_eq!(prepared.text(), "Meet lohkuhn and cheye.");
    }

    /// An alias is said as written, and say-as spells its characters.
    #[test]
    fn sub_and_say_as_are_read() {
        let prepared = prepare(
            r#"<sub alias="kilobyte">KB</sub> and <say-as interpret-as="characters">abc</say-as>"#,
            &Lexicon::default(),
        );
        assert_eq!(prepared.text(), "kilobyte and A B C");
    }

    /// A speak document is read like its inline form, its entities decoded.
    #[test]
    fn a_speak_document_is_read_inline() {
        let text = r#"<speak>AT&amp;T runs <emphasis>KV</emphasis><break time="1s"/>on <phoneme alphabet="ipa" ph="lˈoʊkən">loken</phoneme>.</speak>"#;
        assert_eq!(
            inline_form(text),
            r#"AT&T runs KV on <phoneme alphabet="ipa" ph="lˈoʊkən">loken</phoneme>."#
        );
        assert_eq!(
            prepare(text, &Lexicon::default()).pieces(),
            [
                Piece::Text("A T&T runs K V on ".to_string()),
                Piece::Ipa {
                    word: "loken".to_string(),
                    ipa: "lˈoʊkən".to_string(),
                },
                Piece::Text(".".to_string()),
            ]
        );
    }

    /// A markup that does not close or does not parse is read as text.
    #[test]
    fn a_broken_markup_is_read_as_text() {
        let lexicon = Lexicon::default();
        for text in [
            "<phoneme ph=\"x\">word",
            "<phoneme ph=x>word</phoneme>",
            "[word](/a/b/)",
            "[](/a/)",
        ] {
            assert_eq!(
                prepare(text, &lexicon).pieces(),
                [Piece::Text(text.to_string())]
            );
        }
    }

    /// The spans cover each markup from its first to its last byte.
    #[test]
    fn markup_spans_cover_each_markup() {
        let text = r#"A <sub alias="b">c</sub> d [e](/f/)."#;
        let spans = markup_spans(text);
        let covered: Vec<&str> = spans.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(covered, [r#"<sub alias="b">c</sub>"#, "[e](/f/)"]);
    }

    /// An entry of a lexicon file replaces the built-in one and the spelling.
    #[test]
    fn a_lexicon_entry_overrides_the_default() {
        let dir = Dir::new("override");
        let path = dir.path().join("ours.tsv");
        std::fs::write(&path, "VRAM\tsay\tvideo memory\nKV\tipa\tkˈeɪviː\n").unwrap();
        let (lexicon, warnings) = merged(&[path]);
        assert!(warnings.is_empty());
        let prepared = prepare("Free VRAM for the KV cache.", &lexicon);
        assert_eq!(
            prepared.pieces(),
            [
                Piece::Text("Free video memory for the ".to_string()),
                Piece::Ipa {
                    word: "KV".to_string(),
                    ipa: "kˈeɪviː".to_string(),
                },
                Piece::Text(" cache.".to_string()),
            ]
        );
    }

    /// A term matches its capitalised form, and a term in capitals matches any case.
    #[test]
    fn a_term_matches_its_cases() {
        let lexicon = Lexicon::parse_ours("loken\tsay\tlow ken\nVRAM\tsay\tV RAM\n").unwrap();
        assert_eq!(
            prepare("Loken loken vram LOKEN", &lexicon).text(),
            "low ken low ken V RAM L O K E N"
        );
    }
}
