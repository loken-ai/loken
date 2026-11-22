//! A grammar that holds from the opener of a tool call to the end of that call.
//!
//! The answer is free until it writes an opener of the request's tool format outside a
//! reasoning block.
//! From the opener on, each token is drawn from the tokens the call grammar allows.
//! Once the call is complete the answer is free again, so a model may chain calls or end.

use anyhow::{anyhow, Result as AnyResult};
use serde::{Deserialize, Serialize};
use tracing::warn;

/// The prefix of a grammar spec that names a lazy tool-call grammar.
pub(crate) const LAZY_TOOLS_PREFIX: &str = "lazy_tools:";

/// A lazy tool-call grammar as a request carries it.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct LazyToolSpec {
    /// The texts that open a call.
    pub triggers: Vec<String>,
    /// The Lark grammar of one call, from its opener to its end.
    /// Marker `i` of `markers` is named by the rule `marker_i`, which this spec does not define.
    pub lark: String,
    /// The format markers the grammar names, by index.
    pub markers: Vec<String>,
    /// The open and close markers of each reasoning block.
    pub reasoning: Vec<(String, String)>,
    /// The close marker of the reasoning block the prompt already opened.
    pub opened_reasoning: Option<String>,
}

impl LazyToolSpec {
    /// The grammar spec string a request carries.
    pub(crate) fn to_spec(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_default();
        format!("{LAZY_TOOLS_PREFIX}{json}")
    }

    /// The lazy grammar a spec string names, `None` when it names another kind of grammar.
    pub(crate) fn from_spec(spec: &str) -> Option<AnyResult<Self>> {
        let json = spec.trim_start().strip_prefix(LAZY_TOOLS_PREFIX)?;
        Some(serde_json::from_str(json).map_err(|e| anyhow!("invalid lazy tool grammar: {e}")))
    }

    /// The Lark grammar with each marker defined for `trie`.
    ///
    /// A marker the vocabulary holds as a special token matches that token or its text.
    /// Any other marker matches its text.
    fn resolved_lark(&self, trie: &llguidance::toktrie::TokTrie) -> String {
        let mut lark = self.lark.clone();
        for (i, marker) in self.markers.iter().enumerate() {
            let text = serde_json::to_string(marker).unwrap_or_default();
            let rule = match trie.get_special_token(marker) {
                Some(id) => format!("\nmarker_{i}: <[{id}]> | {text}"),
                None => format!("\nmarker_{i}: {text}"),
            };
            lark.push_str(&rule);
        }
        lark
    }
}

/// Where the answer stands.
enum Phase {
    /// Free text outside any reasoning block.
    Free,
    /// Inside a reasoning block that the marker closes.
    Reasoning(String),
    /// Inside a call, each token checked by the call grammar.
    Call(Box<llguidance::Matcher>),
}

/// The lazy grammar of one generation.
pub(crate) struct LazyToolGrammar {
    spec: LazyToolSpec,
    /// The call grammar before any byte of a call, cloned at each opener.
    blank: llguidance::Matcher,
    tok_env: llguidance::toktrie::TokEnv,
    phase: Phase,
    /// The text of the answer so far.
    text: String,
    /// The byte of `text` the scan for the next marker starts at.
    scan_from: usize,
}

impl LazyToolGrammar {
    /// The lazy grammar of `spec` over the vocabulary of `factory`.
    /// Fails when the call grammar does not compile.
    pub(crate) fn new(spec: LazyToolSpec, factory: &llguidance::ParserFactory) -> AnyResult<Self> {
        let tok_env = factory.tok_env().clone();
        let lark = spec.resolved_lark(tok_env.tok_trie());
        let parser = factory
            .create_parser(llguidance::api::TopLevelGrammar::from_lark(lark))
            .map_err(|e| anyhow!("tool-call grammar: {e}"))?;
        let blank = llguidance::Matcher::new(Ok(parser));
        let phase = match &spec.opened_reasoning {
            Some(close) => Phase::Reasoning(close.clone()),
            None => Phase::Free,
        };
        Ok(Self {
            spec,
            blank,
            tok_env,
            phase,
            text: String::new(),
            scan_from: 0,
        })
    }

    /// Whether the next token is drawn under the call grammar.
    #[cfg(test)]
    pub(crate) fn constrains(&self) -> bool {
        matches!(self.phase, Phase::Call(_))
    }

    /// Sets to minus infinity each entry of `row` the call grammar refuses.
    /// Leaves `row` as it is outside a call.
    pub(crate) fn mask(&mut self, row: &mut [f32]) -> AnyResult<()> {
        let Phase::Call(matcher) = &mut self.phase else {
            return Ok(());
        };
        let allowed = match matcher.compute_mask() {
            Ok(mask) if !mask.is_zero() => mask,
            outcome => {
                let why = outcome.err().map(|e| e.to_string()).unwrap_or_default();
                warn!("tool-call grammar allows no token ({why}); the call goes on unconstrained");
                self.leave_call();
                return Ok(());
            }
        };
        let known = allowed.len();
        for (i, logit) in row.iter_mut().enumerate() {
            if i >= known || !allowed.is_allowed(i as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    /// Takes `token`, whose text is `piece`, into the answer.
    pub(crate) fn advance(&mut self, token: u32, piece: &str) {
        self.text.push_str(piece);
        if let Phase::Call(matcher) = &mut self.phase {
            match matcher.consume_token(token) {
                Ok(()) if matcher.is_accepting().unwrap_or(false) => self.leave_call(),
                Ok(()) => {}
                Err(e) => {
                    warn!("tool-call grammar refused a drawn token ({e}); the call goes on unconstrained");
                    self.leave_call();
                }
            }
            return;
        }
        self.scan();
    }

    /// Back to free text after a call, the scan starting after what the call wrote.
    fn leave_call(&mut self) {
        self.phase = Phase::Free;
        self.scan_from = self.text.len();
    }

    /// Moves through the markers that `text` holds after `scan_from`.
    fn scan(&mut self) {
        loop {
            let rest = &self.text[self.scan_from..];
            match &self.phase {
                Phase::Call(_) => return,
                Phase::Reasoning(close) => match rest.find(close.as_str()) {
                    Some(at) => {
                        self.scan_from += at + close.len();
                        self.phase = Phase::Free;
                    }
                    None => {
                        self.hold_back(close.len());
                        return;
                    }
                },
                Phase::Free => {
                    let opens = self.spec.reasoning.iter().filter_map(|(open, close)| {
                        rest.find(open.as_str())
                            .map(|at| (at, open.len(), Some(close.clone())))
                    });
                    let calls = self
                        .spec
                        .triggers
                        .iter()
                        .filter_map(|t| rest.find(t.as_str()).map(|at| (at, t.len(), None)));
                    let first = opens
                        .chain(calls)
                        .min_by_key(|(at, len, _)| (*at, usize::MAX - len));
                    match first {
                        Some((at, len, Some(close))) => {
                            self.scan_from += at + len;
                            self.phase = Phase::Reasoning(close);
                        }
                        Some((at, len, None)) => {
                            let start = self.scan_from + at;
                            if self.enter_call(start) {
                                return;
                            }
                            self.scan_from = start + len;
                        }
                        None => {
                            let longest = self
                                .spec
                                .reasoning
                                .iter()
                                .map(|(open, _)| open.len())
                                .chain(self.spec.triggers.iter().map(String::len))
                                .max()
                                .unwrap_or(1);
                            self.hold_back(longest);
                            return;
                        }
                    }
                }
            }
        }
    }

    /// Starts the call grammar on the text from byte `start`, the opener's first byte.
    /// False when the grammar refuses that text: the call is then left free.
    fn enter_call(&mut self, start: usize) -> bool {
        let written = &self.text.as_bytes()[start..];
        let tokens = self.tok_env.tok_trie().greedy_tokenize(written);
        let mut matcher = self.blank.deep_clone();
        match matcher.consume_tokens(&tokens) {
            Ok(()) if matcher.is_accepting().unwrap_or(false) => {
                self.leave_call();
                true
            }
            Ok(()) => {
                self.phase = Phase::Call(Box::new(matcher));
                true
            }
            Err(e) => {
                warn!("tool-call grammar refused the opener's token ({e}); the call goes on unconstrained");
                false
            }
        }
    }

    /// Keeps in the scan the last bytes of `text` that may begin a marker `len` bytes long.
    fn hold_back(&mut self, len: usize) {
        let mut from = self.text.len().saturating_sub(len.saturating_sub(1));
        while from > self.scan_from && !self.text.is_char_boundary(from) {
            from -= 1;
        }
        self.scan_from = self.scan_from.max(from);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::tool_calls::ToolFormat;
    use crate::api::tool_grammar::lazy_tool_spec;
    use llguidance::toktrie::{ApproximateTokEnv, TokRxInfo, TokTrie};

    /// The special tokens of the test vocabulary, after its 256 bytes.
    const SPECIALS: [&str; 2] = ["<tool_call>", "</tool_call>"];

    /// The id of the end token, after the special tokens.
    const EOS: u32 = 256 + SPECIALS.len() as u32;

    /// A vocabulary of the 256 bytes, the two Hermes markers as special tokens, and an end
    /// token.
    fn factory() -> llguidance::ParserFactory {
        let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for s in SPECIALS.iter().chain(["<eos>"].iter()) {
            let mut w = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            w.extend_from_slice(s.as_bytes());
            words.push(w);
        }
        let info = TokRxInfo::new(words.len() as u32, EOS);
        let env = std::sync::Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &words)));
        llguidance::ParserFactory::new_simple(&(env as llguidance::toktrie::TokEnv)).unwrap()
    }

    fn tools() -> Vec<crate::api::Tool> {
        serde_json::from_value(serde_json::json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"}
                },
                "required": ["path"]
            }}},
            {"type": "function", "function": {"name": "lsp_symbols", "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "query": {"type": "string"}
                },
                "required": ["path", "query"]
            }}}
        ]))
        .unwrap()
    }

    fn grammar(format: ToolFormat, opened_reasoning: bool) -> LazyToolGrammar {
        let spec = lazy_tool_spec(format, &tools(), opened_reasoning).unwrap();
        let spec = LazyToolSpec::from_spec(&spec.to_spec()).unwrap().unwrap();
        LazyToolGrammar::new(spec, &factory()).unwrap()
    }

    /// Whether the grammar lets `token`, whose text is `piece`, be drawn next; takes it when so.
    fn draw(g: &mut LazyToolGrammar, token: u32, piece: &str) -> bool {
        let mut row = vec![0.0f32; EOS as usize + 1];
        g.mask(&mut row).unwrap();
        if row[token as usize] == f32::NEG_INFINITY {
            return false;
        }
        g.advance(token, piece);
        true
    }

    /// Whether the grammar lets `text` be written byte by byte.
    fn writes(g: &mut LazyToolGrammar, text: &str) -> bool {
        text.bytes()
            .all(|b| draw(g, b as u32, std::str::from_utf8(&[b]).unwrap()))
    }

    /// Whether a fresh grammar of `format` lets the answer `text` be written.
    fn accepts(format: ToolFormat, text: &str) -> bool {
        writes(&mut grammar(format, false), text)
    }

    const XML_CALL: &str = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.rs\n</parameter>\n<parameter=start_line>\n2\n</parameter>\n</function>\n</tool_call>";

    /// The Qwen3-Coder call shape, the JSON call object and a function element without its
    /// wrapper are taken, and the answer is free again after each.
    #[test]
    fn hermes_takes_a_well_formed_call() {
        for call in [
            XML_CALL,
            "<tool_call>\n<function=lsp_symbols>\n<parameter=path>\na.rs\n</parameter>\n<parameter=query>\nretry <x>\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>",
            "<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>",
        ] {
            let mut g = grammar(ToolFormat::Hermes, false);
            assert!(writes(&mut g, "I will look.\n"), "prose before the call");
            assert!(writes(&mut g, call), "the call: {call}");
            assert!(!g.constrains(), "the call ended: {call}");
            assert!(writes(&mut g, "\nThen {free} text"), "free after: {call}");
            assert!(writes(&mut g, call), "a second call: {call}");
        }
    }

    /// The malformed calls seen from a Qwen3-Coder model are refused, and so are an unknown
    /// tool and a call without its required argument.
    #[test]
    fn hermes_refuses_a_malformed_call() {
        for call in [
            "<tool_call>\n{\"function\": \"lsp_symbols\">\n{\"path\": \"a.rs\"}\n</function>\n</tool_call>",
            "<tool_call>\n{\"tool\": \"explore\", \"query\": \"retry\"}\n</explore>",
            "<tool_call>\n<function=read_file>\n</function>\n</tool_call>",
            "<tool_call>\n<function=explore>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=read_file>\n<parameter=start_line>\nten\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {}}\n</tool_call>",
        ] {
            assert!(!accepts(ToolFormat::Hermes, call), "refused: {call}");
        }
    }

    /// The vocabulary's special tokens for the markers are drawn as the markers.
    #[test]
    fn hermes_takes_the_special_marker_tokens() {
        let mut g = grammar(ToolFormat::Hermes, false);
        assert!(draw(&mut g, 256, "<tool_call>"));
        assert!(g.constrains());
        assert!(writes(
            &mut g,
            "\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n"
        ));
        assert!(draw(&mut g, 257, "</tool_call>"));
        assert!(!g.constrains());
        assert!(draw(&mut g, EOS, ""), "the answer may end after the call");
    }

    /// An opener inside a reasoning block leaves the text free, whether the model or the
    /// prompt opened the block.
    #[test]
    fn reasoning_stays_free() {
        let thought = "maybe <tool_call>{\"tool\": oops</tool_call> or <function=x>";
        let mut g = grammar(ToolFormat::Hermes, false);
        assert!(writes(&mut g, &format!("<think>{thought}</think>\n")));
        assert!(!g.constrains());
        assert!(
            !writes(&mut g, "<tool_call>\n{\"tool\""),
            "the answer's call is held"
        );

        let mut g = grammar(ToolFormat::Hermes, true);
        assert!(writes(&mut g, &format!("{thought}</think>\n")));
        assert!(writes(&mut g, XML_CALL));
    }

    /// Mistral's array, object and named calls are taken; a call object with another shape is
    /// refused.
    #[test]
    fn mistral_holds_the_call() {
        for call in [
            "[TOOL_CALLS] [{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}]",
            "[TOOL_CALLS]{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}",
            "[TOOL_CALLS]read_file[ARGS]{\"path\": \"a.rs\"}",
            "[TOOL_CALLS]read_file[CALL_ID]a1[ARGS]{\"path\": \"a.rs\"}",
        ] {
            let mut g = grammar(ToolFormat::Mistral, false);
            assert!(writes(&mut g, "Reading. "), "prose before: {call}");
            assert!(writes(&mut g, call), "the call: {call}");
            assert!(!g.constrains(), "the call ended: {call}");
        }
        for call in [
            "[TOOL_CALLS] [{\"function\": \"read_file\"}]",
            "[TOOL_CALLS]explore[ARGS]{\"q\": 1}",
        ] {
            assert!(!accepts(ToolFormat::Mistral, call), "refused: {call}");
        }
    }

    /// The formats without a call grammar get none.
    #[test]
    fn other_formats_get_no_grammar() {
        for format in [
            ToolFormat::Llama3,
            ToolFormat::Harmony,
            ToolFormat::DeepSeek,
            ToolFormat::DeepSeekDsml,
        ] {
            assert!(lazy_tool_spec(format, &tools(), false).is_none());
        }
    }
}
