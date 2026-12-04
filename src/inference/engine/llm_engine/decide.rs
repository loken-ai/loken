//! The decision route: a block of state read once, then typed questions about it, each answered
//! with one probability per option from the model's own distribution.
//!
//! Each question is a prompt that begins with the state.
//! The tokens every prompt shares are read once.
//! Each question then reads its own tokens from there.
//!
//! An option is the text that follows its question's prompt.
//! Its log-probability is the sum of the log-probabilities of its tokens, each read after the
//! prompt and the option tokens before it.
//! A question's probabilities are the softmax of its options' log-probabilities: they sum to 1.
//!
//! A checkpoint that carries a decision head answers with the head instead.
//! Its prompt is the one the head was trained on, and the head scores the hidden states at the
//! options' lines: see `decide_head`.
//!
//! The model goes back to a shorter sequence in 1 of 3 ways:
//! - A cache that is the model's whole state cuts its rows back.
//! - A recurrent state takes back a copy made at that length, and the attention rows are cut.
//! - Any other model reads the shorter sequence again from the start.

use super::*;
use crate::inference::engine::model_backend::ModelBackend;
use crate::inference::generic_transformer::mixer::MixerState;

/// The kind of a question, which sets its options and the line that heads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionKind {
    /// 1 option out of a list.
    Choice,
    /// 1 level of an ordered scale, lowest first.
    Score,
    /// `yes` or `no`.
    YesNo,
}

/// The options of a yes or no question, in the order its answer lists them.
pub const YES_NO_OPTIONS: [&str; 2] = ["yes", "no"];

impl DecisionKind {
    /// The kind as a request names it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::YesNo => "yes_no",
        }
    }

    /// The kind a request names, `None` for an unknown name.
    pub fn of_name(name: &str) -> Option<Self> {
        [Self::Choice, Self::Score, Self::YesNo]
            .into_iter()
            .find(|k| k.name() == name)
    }

    /// The line that opens a question of this kind in the prompt.
    fn header(self) -> &'static str {
        match self {
            Self::Choice => "Select exactly one option.",
            Self::Score => "Rate the state against the ordered levels below (lowest first).",
            Self::YesNo => "Decide whether the statement is true of the state.",
        }
    }
}

/// One question about the state.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionQuestion {
    pub kind: DecisionKind,
    /// What is asked, written after the line that heads the question.
    pub text: String,
    /// The options, in the order the prompt lists them and the answer gives them.
    pub options: Vec<String>,
}

impl DecisionQuestion {
    /// A question of `kind`.
    /// A yes or no question takes [`YES_NO_OPTIONS`] and no options of its own.
    /// A choice or a score takes at least 2 options, each written once.
    pub fn new(kind: DecisionKind, text: String, options: Vec<String>) -> Result<Self, String> {
        let options = match kind {
            DecisionKind::YesNo if options.is_empty() => {
                YES_NO_OPTIONS.iter().map(|o| o.to_string()).collect()
            }
            DecisionKind::YesNo => {
                return Err("a yes_no question takes no options: they are `yes` and `no`".into())
            }
            _ if options.len() < 2 => {
                return Err(format!(
                    "a {} question needs at least 2 options, it has {}",
                    kind.name(),
                    options.len()
                ))
            }
            _ => options,
        };
        if let Some(o) = options.iter().find(|o| o.trim().is_empty()) {
            return Err(format!("option {o:?} is empty"));
        }
        for (i, o) in options.iter().enumerate() {
            if options[..i].contains(o) {
                return Err(format!("option {o:?} is listed twice"));
            }
        }
        Ok(Self {
            kind,
            text,
            options,
        })
    }

    /// The question's part of the prompt, which follows the state.
    /// It ends where the answer begins: an option follows it directly.
    fn prompt(&self) -> String {
        self.render(&TOKEN_LAYOUT).text
    }

    /// The question's part of the prompt as `layout` writes it.
    pub(crate) fn render(&self, layout: &QuestionLayout) -> RenderedQuestion {
        let mut text = format!(
            "<question type=\"{}\">\n{}\n",
            layout.kind_names[self.kind.index()],
            self.kind.header()
        );
        let asked = self.text.trim();
        if !asked.is_empty() || layout.keeps_empty_question {
            text.push_str(asked);
            text.push('\n');
        }
        text.push_str("<options>\n");
        // Each line of the prompt: its label, its description, and the option it stands for.
        // MEMORY: bounded by the options of 1 question.
        let lines: Vec<(String, String, usize)> = match self.kind {
            DecisionKind::YesNo => layout
                .yes_no_lines
                .iter()
                .map(|(label, desc, option)| (label.to_string(), desc.to_string(), *option))
                .collect(),
            DecisionKind::Score if layout.score_levels_indexed => self
                .options
                .iter()
                .enumerate()
                .map(|(i, o)| (i.to_string(), o.clone(), i))
                .collect(),
            _ => self
                .options
                .iter()
                .enumerate()
                .map(|(i, o)| (o.clone(), String::new(), i))
                .collect(),
        };
        let mut spans = Vec::with_capacity(lines.len());
        let mut order = Vec::with_capacity(lines.len());
        for (i, (label, desc, option)) in lines.iter().enumerate() {
            // A line holds 1 option: the line breaks of its text become spaces.
            let one_line = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
            let mut line = format!("{}. {}", i + 1, one_line(label));
            let desc = one_line(desc);
            if !desc.is_empty() {
                line.push_str(layout.description_mark);
                line.push_str(&desc);
            }
            spans.push((text.len(), text.len() + line.len()));
            order.push(*option);
            text.push_str(&line);
            text.push('\n');
        }
        text.push_str("</options>\n</question>\n<answer>");
        RenderedQuestion {
            text,
            option_spans: spans,
            order,
        }
    }
}

/// How a question is written in its prompt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QuestionLayout {
    /// The type a choice, a score and a yes or no question are written as, in that order.
    pub kind_names: [&'static str; 3],
    /// The lines of a yes or no question in the prompt's order.
    /// Each holds its label, its description, and the index in [`YES_NO_OPTIONS`] of the option
    /// it stands for.
    pub yes_no_lines: [(&'static str, &'static str, usize); 2],
    /// A score lists each level under its index, the level's text as its description.
    pub score_levels_indexed: bool,
    /// What separates a label from its description.
    pub description_mark: &'static str,
    /// A question without text keeps its empty line.
    pub keeps_empty_question: bool,
}

/// The layout of the route that reads the options' tokens: each option is written as the text
/// that follows the prompt.
pub(crate) const TOKEN_LAYOUT: QuestionLayout = QuestionLayout {
    kind_names: ["choice", "score", "yes_no"],
    yes_no_lines: [("yes", "", 0), ("no", "", 1)],
    score_levels_indexed: false,
    description_mark: " ",
    keeps_empty_question: false,
};

/// A question's part of the prompt, with where its options stand in it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RenderedQuestion {
    pub text: String,
    /// The byte span of each option's line in `text`, in the prompt's order.
    pub option_spans: Vec<(usize, usize)>,
    /// For each line in the prompt's order, the index of the question's option it stands for.
    pub order: Vec<usize>,
}

impl DecisionKind {
    /// The index of the kind in [`QuestionLayout::kind_names`].
    fn index(self) -> usize {
        match self {
            Self::Choice => 0,
            Self::Score => 1,
            Self::YesNo => 2,
        }
    }
}

/// The part of every prompt that holds the state.
fn state_prompt(state: &str) -> String {
    format!("<state>\n{}\n</state>\n", state.trim())
}

/// The whole prompt of `question` about `state`.
pub(crate) fn decision_prompt(state: &str, question: &DecisionQuestion) -> String {
    state_prompt(state) + &question.prompt()
}

/// One question's answer.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionAnswer {
    /// The probability of each option, in the question's order; they sum to 1.
    pub probabilities: Vec<f64>,
    /// The log-probability of each option's text after the prompt, in the question's order.
    pub logprobs: Vec<f64>,
}

/// The answers of a request, with the tokens the model read to give them.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionOutcome {
    pub answers: Vec<DecisionAnswer>,
    /// Tokens at the start of every question's prompt, the state among them.
    pub shared_tokens: usize,
    /// Rows the model read: the shared tokens, each question's own tokens, the option tokens
    /// after the first, and any sequence read again to go back to it.
    pub rows_read: usize,
}

/// The probabilities of options whose log-probabilities are `logprobs`: their softmax.
/// An option of log-probability minus infinity gets 0.
pub(crate) fn option_probabilities(logprobs: &[f64]) -> Vec<f64> {
    let max = logprobs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        // Every option is impossible: none is preferred.
        return vec![1.0 / logprobs.len() as f64; logprobs.len()];
    }
    let weights: Vec<f64> = logprobs.iter().map(|l| (l - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| w / sum).collect()
}

/// The length of the run of tokens every sequence of `seqs` begins with.
fn common_prefix(seqs: &[Vec<u32>]) -> usize {
    let Some((first, rest)) = seqs.split_first() else {
        return 0;
    };
    rest.iter().fold(first.len(), |n, s| {
        n.min(first.iter().zip(s).take_while(|(a, b)| a == b).count())
    })
}

/// The tokens of `option` after the tokens `prompt_ids` of `prompt`.
/// They are the tail of the encoding of the prompt followed by the option, when that encoding
/// begins with the prompt's tokens.
/// Otherwise they are the option encoded alone, without special tokens.
fn option_tokens(
    tokenizer: &tokenizers::Tokenizer,
    prompt: &str,
    prompt_ids: &[u32],
    option: &str,
) -> AnyResult<Vec<u32>> {
    let whole = super::encode_prompt(tokenizer, &format!("{prompt}{option}"))
        .map_err(|e| anyhow!("decide: encode option {option:?}: {e}"))?;
    let whole = whole.get_ids();
    let tail = match whole.starts_with(prompt_ids) && whole.len() > prompt_ids.len() {
        true => whole[prompt_ids.len()..].to_vec(),
        false => tokenizer
            .encode(option, false)
            .map_err(|e| anyhow!("decide: encode option {option:?}: {e}"))?
            .get_ids()
            .to_vec(),
    };
    if tail.is_empty() {
        return Err(anyhow!("decide: option {option:?} encodes to no token"));
    }
    Ok(tail)
}

/// How a model goes back to a shorter sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rewind {
    /// The cache is the whole state: its rows are cut.
    Cut,
    /// A recurrent state takes back a copy, then the attention rows are cut.
    Copy,
    /// The shorter sequence is read again from the start.
    Read,
}

impl Rewind {
    fn of(model: &dyn ModelBackend) -> Self {
        if model.kv_rolls_back() {
            Self::Cut
        } else if model.is_recurrent() {
            Self::Copy
        } else {
            Self::Read
        }
    }
}

/// A length the model can go back to, with the copy of the recurrent states made there.
struct Mark {
    len: usize,
    states: Vec<Option<MixerState>>,
}

impl Mark {
    /// The mark of the model as it stands after `len` tokens.
    fn take(model: &dyn ModelBackend, rewind: Rewind, len: usize) -> AnyResult<Self> {
        let states = match rewind {
            // MEMORY: bounded by 1 copy of the model's recurrent states, a fixed size per layer.
            Rewind::Copy => model.recurrent_checkpoint()?,
            Rewind::Cut | Rewind::Read => Vec::new(),
        };
        Ok(Self { len, states })
    }

    /// Brings the model back to the mark, `tokens` being the sequence it was taken after.
    /// Returns the rows read to get there.
    fn back(
        &self,
        model: &mut dyn ModelBackend,
        device: &Device,
        rewind: Rewind,
        tokens: &[u32],
    ) -> AnyResult<usize> {
        match rewind {
            Rewind::Cut | Rewind::Copy => {
                if rewind == Rewind::Copy {
                    model.recurrent_rewind(&self.states)?;
                }
                model.reset_kv_from(self.len);
                match model.kv_len() {
                    Some(held) if held != self.len => Err(anyhow!(
                        "decide: the cache holds {held} positions after a cut to {}",
                        self.len
                    )),
                    _ => Ok(0),
                }
            }
            Rewind::Read => {
                model.reset_kv_from(0);
                if self.len == 0 {
                    return Ok(0);
                }
                read(model, device, &tokens[..self.len], 0)?;
                Ok(self.len)
            }
        }
    }
}

/// Reads `tokens` from position `pos` as a prompt and returns the logits after the last one.
fn read(
    model: &mut dyn ModelBackend,
    device: &Device,
    tokens: &[u32],
    pos: usize,
) -> AnyResult<Tensor> {
    let x = Tensor::new(tokens, device)?.unsqueeze(0)?;
    Ok(model.forward_prefill_chunked(&x, pos)?)
}

/// The log-softmax of the logits `[1, vocab]` on the host.
fn log_row(logits: &Tensor) -> AnyResult<Vec<f64>> {
    // MEMORY: bounded by 1 row of logits.
    let row = logits
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_dtype(crate::tensor::DType::F32)?
        .to_vec1::<f32>()?;
    Ok(super::beam::log_softmax(&row))
}

/// The log-probability of `token` in the log-softmax `row`.
fn token_logprob(row: &[f64], token: u32) -> AnyResult<f64> {
    row.get(token as usize).copied().ok_or_else(|| {
        anyhow!(
            "decide: token {token} lies past the {} logits the model gives",
            row.len()
        )
    })
}

/// The log-probabilities of the tokens after the first of an option, `rest`, the model standing
/// after the prompt and the option's first token `first`, at position `pos`.
/// Reads `first` and every token of `rest` but the last.
fn continuation_logprob(
    model: &mut dyn ModelBackend,
    device: &Device,
    first: u32,
    rest: &[u32],
    pos: usize,
) -> AnyResult<f64> {
    let mut fed = vec![first];
    fed.extend_from_slice(&rest[..rest.len() - 1]);
    let mut sum = 0.0;
    if model.reads_all_logits() {
        // 1 forward gives the logits after each fed token.
        let x = Tensor::new(fed.as_slice(), device)?.unsqueeze(0)?;
        let logits = model.forward_all(&x, pos)?;
        for (i, &t) in rest.iter().enumerate() {
            sum += token_logprob(&log_row(&logits.narrow(1, i, 1)?)?, t)?;
        }
    } else {
        for (i, (&f, &t)) in fed.iter().zip(rest).enumerate() {
            let x = Tensor::new(&[f], device)?.unsqueeze(0)?;
            let logits = model.forward(&x, pos + i)?;
            sum += token_logprob(&log_row(&logits)?, t)?;
        }
    }
    Ok(sum)
}

/// The model's state before a decision: no graph kept, no row of the cache usable.
fn clear_for_decision(state: &mut LoadedModelState) {
    state.model.set_early_exit_threshold(None);
    // The graphs kept from the last request go, with the buffers they read.
    #[cfg(feature = "gpu")]
    state.kept_graphs.clear();
    state.model.note_graphs_kept(None);
    state.model.invalidate_graph_state();
    // The state is written from the first row, so nothing the cache held stays usable.
    state.exact_prefill = None;
    state.model.reset_kv_from(0);
}

/// The last token of each option's line, from the byte spans `offsets` of a question's tokens
/// and the byte spans `lines` of its option lines.
/// A line's last token is the last one whose bytes lie inside the line.
/// A token that covers no byte is passed over.
fn option_rows(offsets: &[(usize, usize)], lines: &[(usize, usize)]) -> AnyResult<Vec<usize>> {
    lines
        .iter()
        .map(|&(a, b)| {
            offsets
                .iter()
                .enumerate()
                .filter(|(_, &(lo, hi))| hi > lo && lo >= a && hi <= b)
                .map(|(j, _)| j)
                .next_back()
                .ok_or_else(|| anyhow!("decide: the option line at bytes {a}..{b} holds no token"))
        })
        .collect()
}

/// Answers `questions` about `state` on the loaded model with the checkpoint's decision head.
///
/// The state is read once.
/// Each question's tokens follow the state's, encoded apart and without special tokens.
/// The head reads the hidden state at the last token of each option's line and at the last
/// token of the question.
/// The answer's `logprobs` are the logarithms of its probabilities.
fn decide_with_head(
    state: &mut LoadedModelState,
    head: &super::decide_head::DecisionHead,
    state_text: &str,
    questions: &[DecisionQuestion],
) -> AnyResult<DecisionOutcome> {
    let state_ids = super::encode_prompt(&state.tokenizer, &state_prompt(state_text))
        .map_err(|e| anyhow!("decide: encode the state: {e}"))?
        .get_ids()
        .to_vec();
    // Each question's tokens, the row of each of its lines, and the option each line stands for.
    let mut asked = Vec::with_capacity(questions.len());
    for q in questions {
        let rendered = q.render(&head.layout);
        let e = state
            .tokenizer
            .encode(rendered.text.as_str(), false)
            .map_err(|e| anyhow!("decide: encode a question: {e}"))?;
        let rows = option_rows(e.get_offsets(), &rendered.option_spans)?;
        asked.push((e.get_ids().to_vec(), rows, rendered.order));
    }
    let window = head
        .max_length()
        .map_or(state.context_length, |m| m.min(state.context_length));
    let longest = asked.iter().map(|(ids, _, _)| ids.len()).max().unwrap_or(0);
    if state_ids.len() + longest > window {
        return Err(anyhow!(
            "decide: the state and a question take {} tokens and the model reads {window}",
            state_ids.len() + longest
        ));
    }

    let device = state.device.clone();
    clear_for_decision(state);
    let model = &mut *state.model;
    let rewind = Rewind::of(model);
    let shared = state_ids.len();
    let mut rows_read = 0usize;
    if shared > 0 {
        read(model, &device, &state_ids, 0)?;
        rows_read += shared;
    }
    let state_mark = Mark::take(model, rewind, shared)?;
    let mut answers = Vec::with_capacity(questions.len());
    for (qi, (q, (ids, lines, order))) in questions.iter().zip(&asked).enumerate() {
        if qi > 0 {
            rows_read += state_mark.back(model, &device, rewind, &state_ids)?;
        }
        let Some(answer_row) = ids.len().checked_sub(1) else {
            return Err(anyhow!("decide: a question encodes to no token"));
        };
        // The rows the head reads, in the order the forward reaches them.
        let mut wanted: Vec<usize> = lines.iter().copied().chain([answer_row]).collect();
        wanted.sort_unstable();
        wanted.dedup();
        // MEMORY: bounded by 1 hidden row per option of 1 question, and 1 for the question.
        let mut hidden: std::collections::HashMap<usize, Vec<f32>> =
            std::collections::HashMap::with_capacity(wanted.len());
        let mut at = 0usize;
        for &r in &wanted {
            if r > at {
                read(model, &device, &ids[at..r], shared + at)?;
            }
            let x = Tensor::new(&ids[r..=r], &device)?.unsqueeze(0)?;
            hidden.insert(r, model.last_hidden_at(&x, shared + r)?);
            at = r + 1;
        }
        rows_read += ids.len();
        let keys: Vec<Vec<f32>> = lines.iter().map(|r| hidden[r].clone()).collect();
        let logits = head
            .logits(&hidden[&answer_row], &keys)
            .map_err(|e| anyhow!("decide: {e}"))?;
        let t = head.temperature(q.kind);
        let scaled: Vec<f64> = logits.iter().map(|l| l / t).collect();
        let by_line = option_probabilities(&scaled);
        let mut probabilities = vec![0.0; q.options.len()];
        for (p, &option) in by_line.iter().zip(order) {
            probabilities[option] = *p;
        }
        let logprobs = probabilities.iter().map(|p| p.ln()).collect();
        answers.push(DecisionAnswer {
            probabilities,
            logprobs,
        });
    }
    Ok(DecisionOutcome {
        answers,
        shared_tokens: shared,
        rows_read,
    })
}

/// Answers `questions` about `state` on the loaded model, under its lock.
/// A checkpoint that carries a decision head answers with it.
fn decide_on(
    state: &mut LoadedModelState,
    state_text: &str,
    questions: &[DecisionQuestion],
) -> AnyResult<DecisionOutcome> {
    if questions.is_empty() {
        return Err(anyhow!("decide: no question"));
    }
    if let Some(head) = state.decision_head.clone() {
        return decide_with_head(state, &head, state_text, questions);
    }
    let prompts: Vec<String> = questions
        .iter()
        .map(|q| decision_prompt(state_text, q))
        .collect();
    let mut ids = Vec::with_capacity(prompts.len());
    for p in &prompts {
        let e = super::encode_prompt(&state.tokenizer, p)
            .map_err(|e| anyhow!("decide: encode prompt: {e}"))?;
        ids.push(e.get_ids().to_vec());
    }
    let mut options = Vec::with_capacity(questions.len());
    for ((q, p), pi) in questions.iter().zip(&prompts).zip(&ids) {
        let tokens = q
            .options
            .iter()
            .map(|o| option_tokens(&state.tokenizer, p, pi, o))
            .collect::<AnyResult<Vec<_>>>()?;
        options.push(tokens);
    }
    // The longest sequence the model holds: a prompt and its longest option.
    let longest = ids
        .iter()
        .zip(&options)
        .map(|(p, o)| p.len() + o.iter().map(Vec::len).max().unwrap_or(0))
        .max()
        .unwrap_or(0);
    if longest > state.context_length {
        return Err(anyhow!(
            "decide: a question and its option take {longest} tokens and the context holds {}",
            state.context_length
        ));
    }
    // Each question keeps at least 1 token of its own, read after the shared ones.
    let shortest = ids.iter().map(Vec::len).min().unwrap_or(0);
    let shared = common_prefix(&ids).min(shortest.saturating_sub(1));

    let device = state.device.clone();
    clear_for_decision(state);

    let model = &mut *state.model;
    let rewind = Rewind::of(model);
    let mut rows = 0usize;
    if shared > 0 {
        read(model, &device, &ids[0][..shared], 0)?;
        rows += shared;
    }
    let state_mark = Mark::take(model, rewind, shared)?;
    let mut answers = Vec::with_capacity(questions.len());
    for (qi, (prompt_ids, option_ids)) in ids.iter().zip(&options).enumerate() {
        if qi > 0 {
            rows += state_mark.back(model, &device, rewind, prompt_ids)?;
        }
        let logits = read(model, &device, &prompt_ids[shared..], shared)?;
        rows += prompt_ids.len() - shared;
        let after_prompt = log_row(&logits)?;
        let end = prompt_ids.len();
        // The model stands after the prompt until an option of several tokens is read.
        let mut question_mark: Option<Mark> = None;
        let mut moved = false;
        let mut logprobs = Vec::with_capacity(option_ids.len());
        for tokens in option_ids {
            let mut lp = token_logprob(&after_prompt, tokens[0])?;
            if tokens.len() > 1 {
                if question_mark.is_none() {
                    question_mark = Some(Mark::take(model, rewind, end)?);
                }
                if moved {
                    if let Some(mark) = &question_mark {
                        rows += mark.back(model, &device, rewind, prompt_ids)?;
                    }
                }
                lp += continuation_logprob(model, &device, tokens[0], &tokens[1..], end)?;
                rows += tokens.len() - 1;
                moved = true;
            }
            logprobs.push(lp);
        }
        answers.push(DecisionAnswer {
            probabilities: option_probabilities(&logprobs),
            logprobs,
        });
    }
    Ok(DecisionOutcome {
        answers,
        shared_tokens: shared,
        rows_read: rows,
    })
}

impl LlmEngine {
    /// The answers of `questions` about `state`, read on the loaded model.
    /// The state is read once for every question.
    pub async fn decide(
        &self,
        state: String,
        questions: Vec<DecisionQuestion>,
    ) -> Result<DecisionOutcome, Box<dyn std::error::Error>> {
        // A model a batch worker serves waits for its requests, then leaves for the serial path.
        self.serve_serially_for_read().await;
        let model_state = self.model_state.clone();
        let sessions = self.sessions.clone();
        let inner = tokio::task::spawn_blocking(move || -> AnyResult<DecisionOutcome> {
            let mut guard = model_state.blocking_lock();
            let loaded = guard
                .as_mut()
                .ok_or_else(|| anyhow!("decide: no model loaded"))?;
            // The cache is written over: no record of what it held stays.
            sessions.blocking_lock().clear();
            decide_on(loaded, &state, &questions)
        })
        .await;
        match inner {
            Ok(Ok(out)) => Ok(out),
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::engine::model_backend::PREFILL_ROWS_READ;

    /// Probabilities that equal within this agree: the same rows read in other chunks.
    const TOLERANCE: f64 = 1e-4;

    /// The tiny checkpoint `name` of the test vectors, loaded with a word-level vocabulary of
    /// its size, the words `t0`, `t1`, ... with the tokens of `renamed` given their word.
    async fn tiny_engine(name: &str, renamed: &[(u32, &str)]) -> (LlmEngine, std::path::PathBuf) {
        tiny_engine_with(name, renamed, |_| {}).await
    }

    /// [`tiny_engine`] with the files `prepare` writes in the checkpoint directory before the load.
    async fn tiny_engine_with(
        name: &str,
        renamed: &[(u32, &str)],
        prepare: impl FnOnce(&std::path::Path),
    ) -> (LlmEngine, std::path::PathBuf) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors/hf")
            .join(name);
        let dir = crate::test_dir(&format!(
            "loken-decide-{name}-{}",
            CALLS.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["config.json", "model.safetensors"] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        let config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap())
                .unwrap();
        let vocab_size = config["vocab_size"].as_u64().unwrap() as u32;
        let context_length = config["max_position_embeddings"].as_u64().unwrap() as usize;
        let vocab: ahash::AHashMap<String, u32> = (0..vocab_size)
            .map(|i| {
                let word = renamed
                    .iter()
                    .find(|(t, _)| *t == i)
                    .map_or_else(|| format!("t{i}"), |(_, w)| w.to_string());
                (word, i)
            })
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("t0".into())
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        tokenizer.save(dir.join("tokenizer.json"), false).unwrap();
        prepare(&dir);
        let engine = LlmEngine::with_config(InferenceConfig {
            model_id: dir.to_string_lossy().to_string(),
            context_length,
            ..InferenceConfig::default()
        });
        engine
            .load_model()
            .await
            .expect("the tiny checkpoint loads");
        (engine, dir)
    }

    /// Runs `f` on the loaded model under its lock, on a thread that may block.
    async fn with_model<R: Send + 'static>(
        engine: &LlmEngine,
        f: impl FnOnce(&mut LoadedModelState) -> R + Send + 'static,
    ) -> R {
        let model_state = engine.model_state.clone();
        tokio::task::spawn_blocking(move || f(model_state.blocking_lock().as_mut().unwrap()))
            .await
            .unwrap()
    }

    fn question(kind: DecisionKind, text: &str, options: &[&str]) -> DecisionQuestion {
        DecisionQuestion::new(
            kind,
            text.to_string(),
            options.iter().map(|o| o.to_string()).collect(),
        )
        .unwrap()
    }

    /// The log-softmax after `tokens` read cold from the first position.
    fn cold_row(state: &mut LoadedModelState, tokens: &[u32]) -> Vec<f64> {
        let device = state.device.clone();
        state.model.reset_kv_from(0);
        log_row(&read(&mut *state.model, &device, tokens, 0).unwrap()).unwrap()
    }

    /// The tokens of a text, as the route encodes a prompt.
    fn tokens_of(state: &LoadedModelState, text: &str) -> Vec<u32> {
        super::super::encode_prompt(&state.tokenizer, text)
            .unwrap()
            .get_ids()
            .to_vec()
    }

    fn assert_close(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: {got:?} against {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() < TOLERANCE,
                "{what}: {got:?} against {want:?}"
            );
        }
    }

    fn sums_to_one(a: &DecisionAnswer) -> bool {
        (a.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9
    }

    /// The softmax of option log-probabilities sums to 1 and keeps their order.
    #[test]
    fn option_probabilities_sum_to_one() {
        let p = option_probabilities(&[-0.5, -2.0, -1.0]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(p[0] > p[2] && p[2] > p[1]);
        let none = option_probabilities(&[f64::NEG_INFINITY, f64::NEG_INFINITY]);
        assert_eq!(none, vec![0.5, 0.5]);
    }

    /// A yes or no question takes its own 2 options.
    /// A choice or a score takes at least 2 distinct ones.
    #[test]
    fn questions_are_checked() {
        let yes_no = DecisionQuestion::new(DecisionKind::YesNo, "q".into(), vec![]).unwrap();
        assert_eq!(yes_no.options, YES_NO_OPTIONS);
        assert!(DecisionQuestion::new(DecisionKind::YesNo, "q".into(), vec!["a".into()]).is_err());
        assert!(DecisionQuestion::new(DecisionKind::Choice, "q".into(), vec!["a".into()]).is_err());
        let twice = vec!["a".to_string(), "a".to_string()];
        assert!(DecisionQuestion::new(DecisionKind::Score, "q".into(), twice).is_err());
        assert_eq!(DecisionKind::of_name("yes_no"), Some(DecisionKind::YesNo));
        assert_eq!(DecisionKind::of_name("maybe"), None);
    }

    /// Every question's prompt begins with the state's part and ends where the answer begins.
    #[test]
    fn every_prompt_begins_with_the_state() {
        let a = decision_prompt("s", &question(DecisionKind::Choice, "x", &["a", "b"]));
        let b = decision_prompt("s", &question(DecisionKind::YesNo, "y", &[]));
        let state = state_prompt("s");
        assert!(a.starts_with(&state) && b.starts_with(&state));
        assert!(a.ends_with("<answer>") && a.contains("1. a\n2. b\n"));
        assert_eq!(
            common_prefix(&[vec![1, 2, 3], vec![1, 2, 4], vec![1, 2]]),
            2
        );
    }

    /// 2 questions on 1 state read the state once.
    /// The rows read are the shared tokens and each question's own tokens.
    /// They are fewer than the 2 prompts whole.
    /// Each answer's probabilities sum to 1 and equal those of its prompt read cold.
    #[tokio::test]
    async fn two_questions_read_the_state_once() {
        let (engine, dir) = tiny_engine("llama", &[]).await;
        with_model(&engine, |state| {
            let state_text = "t40 t41 t42 t43 t44 t45 t46 t47";
            let questions = vec![
                question(DecisionKind::Choice, "t50 t51", &["t60", "t61", "t62"]),
                question(
                    DecisionKind::Score,
                    "t52 t53",
                    &["t70", "t71", "t72", "t73"],
                ),
            ];
            let prompts: Vec<Vec<u32>> = questions
                .iter()
                .map(|q| tokens_of(state, &decision_prompt(state_text, q)))
                .collect();
            let state_tokens = tokens_of(state, &state_prompt(state_text)).len();
            PREFILL_ROWS_READ.with(|c| c.set(0));
            let out = decide_on(state, state_text, &questions).unwrap();
            let prefilled = PREFILL_ROWS_READ.with(|c| c.get());
            let own: usize = prompts.iter().map(|p| p.len() - out.shared_tokens).sum();
            assert!(out.shared_tokens >= state_tokens, "{out:?}");
            assert_eq!(out.rows_read, out.shared_tokens + own);
            assert_eq!(prefilled, out.rows_read);
            assert!(out.rows_read < prompts.iter().map(Vec::len).sum::<usize>());
            for ((q, a), p) in questions.iter().zip(&out.answers).zip(&prompts) {
                assert!(sums_to_one(a), "{a:?}");
                let row = cold_row(state, p);
                let lps: Vec<f64> = q
                    .options
                    .iter()
                    .map(|o| row[tokens_of(state, o)[0] as usize])
                    .collect();
                assert_close(&a.logprobs, &lps, "logprobs");
                assert_close(
                    &a.probabilities,
                    &option_probabilities(&lps),
                    "probabilities",
                );
            }
        })
        .await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A yes or no answer is the softmax of the logits of `yes` and `no` after the prompt.
    #[tokio::test]
    async fn a_yes_no_answer_is_the_softmax_of_its_2_logits() {
        let (engine, dir) = tiny_engine("llama", &[(5, "yes"), (6, "no")]).await;
        with_model(&engine, |state| {
            let state_text = "t40 t41 t42";
            let questions = vec![question(DecisionKind::YesNo, "t50 t51", &[])];
            let out = decide_on(state, state_text, &questions).unwrap();
            let prompt = tokens_of(state, &decision_prompt(state_text, &questions[0]));
            let device = state.device.clone();
            state.model.reset_kv_from(0);
            let logits = read(&mut *state.model, &device, &prompt, 0).unwrap();
            // MEMORY: bounded by 1 row of logits.
            let row = logits
                .to_device(&Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let (yes, no) = (f64::from(row[5]), f64::from(row[6]));
            let p_yes = 1.0 / (1.0 + (no - yes).exp());
            assert_close(
                &out.answers[0].probabilities,
                &[p_yes, 1.0 - p_yes],
                "yes_no",
            );
        })
        .await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An option of several tokens scores the sum of its tokens' log-probabilities, each after
    /// the prompt and the option tokens before it.
    /// This holds on a model of attention rows and on one with recurrent states.
    #[tokio::test]
    async fn an_option_of_several_tokens_sums_its_tokens() {
        for name in ["llama", "qwen35"] {
            let (engine, dir) = tiny_engine(name, &[]).await;
            with_model(&engine, move |state| {
                let state_text = "t40 t41 t42 t43 t44";
                let questions = vec![
                    question(
                        DecisionKind::Choice,
                        "t50",
                        &["t60 t61 t62", "t63", "t64 t65"],
                    ),
                    question(DecisionKind::Choice, "t51", &["t66 t67", "t68 t69"]),
                ];
                let out = decide_on(state, state_text, &questions).unwrap();
                for (q, a) in questions.iter().zip(&out.answers) {
                    let prompt = tokens_of(state, &decision_prompt(state_text, q));
                    let mut want = Vec::new();
                    for o in &q.options {
                        let mut seq = prompt.clone();
                        let mut lp = 0.0;
                        for t in tokens_of(state, o) {
                            lp += cold_row(state, &seq)[t as usize];
                            seq.push(t);
                        }
                        want.push(lp);
                    }
                    assert_close(&a.logprobs, &want, name);
                    assert!(sums_to_one(a), "{name}: {a:?}");
                }
            })
            .await;
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A line's row is the last token inside its span.
    /// A token that covers no byte is passed over, and a line without a token is refused.
    #[test]
    fn an_option_row_is_the_last_token_inside_its_line() {
        let offsets = [(0, 2), (2, 3), (3, 3), (4, 9), (9, 10), (10, 12), (12, 18)];
        assert_eq!(
            option_rows(&offsets, &[(2, 9), (10, 18)]).unwrap(),
            vec![3, 6]
        );
        assert!(option_rows(&offsets, &[(3, 4)]).is_err());
    }

    /// The head's prompt lists `false` then `true` for a yes or no question, a score's levels under
    /// their indices, and keeps the empty line of a question without text.
    /// Each line's span covers its text, and the order maps each line to its option.
    #[test]
    fn the_head_prompt_is_written_as_its_reference_writes_it() {
        use super::super::decide_head::STRANDS_DECIDER_PROMPT as LAYOUT;
        let yes_no =
            question(DecisionKind::YesNo, "Does this convey urgency?", &[]).render(&LAYOUT);
        assert_eq!(
            yes_no.text,
            "<question type=\"noul\">\nDecide whether the statement is true of the state.\n\
             Does this convey urgency?\n<options>\n\
             1. false \u{2014} the statement does not hold for this state\n\
             2. true \u{2014} the statement holds for this state\n\
             </options>\n</question>\n<answer>"
        );
        assert_eq!(yes_no.order, vec![1, 0]);
        let score = question(DecisionKind::Score, "", &["calm", "very\nangry"]).render(&LAYOUT);
        assert!(score.text.contains(
            "(lowest first).\n\n<options>\n1. 0 \u{2014} calm\n2. 1 \u{2014} very angry\n"
        ));
        for ((a, b), line) in score
            .option_spans
            .iter()
            .zip(["1. 0 \u{2014} calm", "2. 1 \u{2014} very angry"])
        {
            assert_eq!(&score.text[*a..*b], line);
        }
        let choice =
            question(DecisionKind::Choice, "Which?", &["billing", "sales"]).render(&LAYOUT);
        assert!(
            choice.text.contains("<question type=\"choice\">")
                && choice.text.contains("1. billing\n2. sales\n")
        );
        assert_eq!(choice.order, vec![0, 1]);
    }

    /// A checkpoint with a decision head and an adapter answers with the head.
    /// The adapter is attached at the load.
    /// Each answer equals the reference head computed on the hidden states of the whole prompt
    /// read cold, its logits divided by the temperature of its kind.
    /// The state is read once, and each question's own tokens once.
    #[tokio::test]
    async fn a_head_scores_the_hidden_states_of_the_option_lines() {
        use super::super::decide_head::tests::{head_tensors, reference_logits, write_f32};
        let head = head_tensors(32, 8, 5);
        let written = head.clone();
        let (engine, dir) = tiny_engine_with("qwen35", &[], move |dir| {
            write_f32(&dir.join("head.safetensors"), &written);
            std::fs::write(
                dir.join("calibration.json"),
                r#"{"temperature": 1.25, "temperature_by_kind": {"noul": 2.0, "choice": 0.5}}"#,
            )
            .unwrap();
            let lora = dir.join("lora");
            std::fs::create_dir_all(&lora).unwrap();
            let pair = |rows: usize, cols: usize, seed: f32| -> Vec<f32> {
                (0..rows * cols)
                    .map(|i| ((i as f32 + seed) * 0.37).sin() * 0.2)
                    .collect()
            };
            let key = "base_model.model.layers.0";
            write_f32(
                &lora.join("adapter_model.safetensors"),
                &[
                    (
                        format!("{key}.mlp.down_proj.lora_A.weight"),
                        vec![2, 64],
                        pair(2, 64, 1.0),
                    ),
                    (
                        format!("{key}.mlp.down_proj.lora_B.weight"),
                        vec![32, 2],
                        pair(32, 2, 2.0),
                    ),
                    (
                        format!("{key}.linear_attn.in_proj_z.lora_A.weight"),
                        vec![2, 32],
                        pair(2, 32, 3.0),
                    ),
                    (
                        format!("{key}.linear_attn.in_proj_z.lora_B.weight"),
                        vec![32, 2],
                        pair(32, 2, 4.0),
                    ),
                ],
            );
            std::fs::write(
                lora.join("adapter_config.json"),
                r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}"#,
            )
            .unwrap();
        })
        .await;
        with_model(&engine, move |state| {
            assert!(
                state.decision_head.is_some(),
                "the head is read at the load"
            );
            assert_eq!(state.model.adapters().len(), 1, "the adapter is attached");
            let layout = state.decision_head.as_ref().unwrap().layout;
            let state_text = "t40 t41 t42 t43";
            let questions = vec![
                question(DecisionKind::Choice, "t50 t51", &["t60", "t61", "t62"]),
                question(DecisionKind::Score, "t52", &["t70", "t71", "t72", "t73"]),
                question(DecisionKind::YesNo, "t53", &[]),
            ];
            let out = decide_on(state, state_text, &questions).unwrap();
            let state_ids = tokens_of(state, &state_prompt(state_text));
            assert_eq!(out.shared_tokens, state_ids.len());
            let device = state.device.clone();
            let mut own = 0;
            for (q, a) in questions.iter().zip(&out.answers) {
                assert!(sums_to_one(a), "{a:?}");
                let rendered = q.render(&layout);
                let e = state
                    .tokenizer
                    .encode(rendered.text.as_str(), false)
                    .unwrap();
                let lines = option_rows(e.get_offsets(), &rendered.option_spans).unwrap();
                let mut ids = state_ids.clone();
                ids.extend_from_slice(e.get_ids());
                own += e.get_ids().len();
                // The hidden state at a row: the prompt up to it read cold in 1 forward.
                let mut hidden_at = |row: usize| -> Vec<f32> {
                    state.model.reset_kv_from(0);
                    let x = Tensor::new(&ids[..=row], &device)
                        .unwrap()
                        .unsqueeze(0)
                        .unwrap();
                    state.model.embed_last_hidden(&x).unwrap()
                };
                let answer = hidden_at(ids.len() - 1);
                let keys: Vec<Vec<f32>> = lines
                    .iter()
                    .map(|r| hidden_at(state_ids.len() + r))
                    .collect();
                let t = match q.kind {
                    DecisionKind::YesNo => 2.0,
                    DecisionKind::Choice => 0.5,
                    DecisionKind::Score => 1.25,
                };
                let scaled: Vec<f64> = reference_logits(&head, &answer, &keys)
                    .iter()
                    .map(|l| l / t)
                    .collect();
                let mut want = vec![0.0; q.options.len()];
                for (p, &o) in option_probabilities(&scaled).iter().zip(&rendered.order) {
                    want[o] = *p;
                }
                assert_close(&a.probabilities, &want, q.kind.name());
                let logs: Vec<f64> = a.probabilities.iter().map(|p| p.ln()).collect();
                assert_close(&a.logprobs, &logs, "logprobs");
            }
            assert_eq!(out.rows_read, out.shared_tokens + own);
        })
        .await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
