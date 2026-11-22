//! The grammar of a tool call in a model's own format, for the request's tools.
//!
//! The engine holds an answer to it from the opener of a call to the end of that call
//! (`LazyToolSpec`).
//! The grammar names each tool the request offers and follows each tool's parameter schema.
//!
//! | Format | Opener | Call |
//! |---|---|---|
//! | Hermes | `<tool_call>` | a `{"name", "arguments"}` object or a `<function=NAME>` element, then `</tool_call>` |
//! | Hermes | `<function=` | a `<function=NAME>` element alone |
//! | Mistral | `[TOOL_CALLS]` | an array of call objects, a call object, or `NAME[ARGS]{..}` |
//!
//! The other formats get no grammar.

use super::tool_calls::ToolFormat;
use super::types::Tool;
use crate::inference::engine::llm_engine::LazyToolSpec;
use serde_json::{json, Value};

/// The lazy grammar of the calls `format` writes to `tools`, `None` for a format it does not
/// cover or a request without a tool.
/// `opened_reasoning` says whether the prompt opened a reasoning block the answer starts in.
pub(crate) fn lazy_tool_spec(
    format: ToolFormat,
    tools: &[Tool],
    opened_reasoning: bool,
) -> Option<LazyToolSpec> {
    let tools: Vec<(&str, Value)> = tools
        .iter()
        .filter_map(|t| t.function.as_ref())
        .map(|f| {
            let schema = f
                .parameters
                .clone()
                .unwrap_or_else(|| json!({"type": "object"}));
            (f.name.as_str(), schema)
        })
        .collect();
    if tools.is_empty() {
        return None;
    }
    let (triggers, markers, lark) = match format {
        ToolFormat::Hermes => hermes(&tools),
        ToolFormat::Mistral => mistral(&tools),
        ToolFormat::Llama3
        | ToolFormat::Harmony
        | ToolFormat::DeepSeek
        | ToolFormat::DeepSeekDsml => return None,
    };
    let reasoning = crate::api::thinking::REASONING_BLOCKS
        .iter()
        .map(|(open, close)| (open.to_string(), close.to_string()))
        .collect();
    let opened = crate::api::thinking::REASONING_BLOCKS[0].1;
    Some(LazyToolSpec {
        triggers: triggers.iter().map(|t| t.to_string()).collect(),
        lark,
        markers: markers.iter().map(|m| m.to_string()).collect(),
        reasoning,
        opened_reasoning: opened_reasoning.then(|| opened.to_string()),
    })
}

/// A Lark string literal of `text`.
fn lit(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_default()
}

/// The schema of one call object to any of `tools`: its name and its arguments.
fn call_object_schema(tools: &[(&str, Value)]) -> Value {
    let calls: Vec<Value> = tools
        .iter()
        .map(|(name, params)| {
            json!({
                "type": "object",
                "properties": {"name": {"const": name}, "arguments": params},
                "required": ["name", "arguments"],
                "additionalProperties": false
            })
        })
        .collect();
    json!({"anyOf": calls})
}

/// The whitespace and the line break the call grammars name.
const COMMON_RULES: &str = "WS: /[ \\t\\r\\n]+/\nNL: \"\\n\"\n";

/// A parameter value as text, up to and with the `</parameter>` on the line after it.
/// The lazy match ends at the first such line.
const TEXT_VALUE_RULE: &str = "text_value[lazy]: /(.|\\n)*\\n<\\x2Fparameter>/\n";

/// Hermes: `<tool_call>` around a call object or a function element, or a function element
/// alone.
fn hermes(tools: &[(&str, Value)]) -> (Vec<&'static str>, Vec<&'static str>, String) {
    let mut lark = String::from(
        "start: call | call WS\n\
         call: marker_0 WS? inner WS? marker_1 | function\n\
         inner: call_object | function\n",
    );
    lark.push_str(&format!(
        "call_object: %json {}\n",
        call_object_schema(tools)
    ));
    let names: Vec<String> = (0..tools.len()).map(|i| format!("function_{i}")).collect();
    lark.push_str(&format!("function: {}\n", names.join(" | ")));
    for (i, (name, params)) in tools.iter().enumerate() {
        lark.push_str(&function_element(i, name, params));
    }
    lark.push_str(TEXT_VALUE_RULE);
    lark.push_str(COMMON_RULES);
    (
        vec!["<tool_call>", "<function="],
        vec!["<tool_call>", "</tool_call>"],
        lark,
    )
}

/// The `<function=NAME>` element of tool `i`, as the chat templates write it: each parameter
/// as `<parameter=KEY>`, its value on the lines after, then `</parameter>`.
/// A string is written as it is.
/// Any other value is written as JSON.
/// The parameters come in the order the schema declares them, the required ones always.
/// A schema that declares no property takes any key, each with a value as text.
fn function_element(i: usize, name: &str, params: &Value) -> String {
    let open = lit(&format!("<function={name}>"));
    let mut rules = String::new();
    let mut body = Vec::new();
    let properties = params.get("properties").and_then(Value::as_object);
    let required: Vec<&str> = params
        .get("required")
        .and_then(Value::as_array)
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    match properties.filter(|p| !p.is_empty()) {
        Some(properties) => {
            for (j, (key, schema)) in properties.iter().enumerate() {
                let rule = format!("parameter_{i}_{j}");
                let open = lit(&format!("<parameter={key}>\n"));
                rules.push_str(&format!("{rule}: {open} {} NL\n", value_of(schema)));
                let needed = required.contains(&key.as_str());
                body.push(if needed { rule } else { format!("{rule}?") });
            }
        }
        None => {
            let rule = format!("parameter_{i}");
            rules.push_str(&format!(
                "{rule}: \"<parameter=\" /[^>\\n]+/ \">\\n\" text_value NL\n"
            ));
            body.push(format!("{rule}*"));
        }
    }
    format!(
        "function_{i}: {open} NL {} \"</function>\"\n{rules}",
        body.join(" ")
    )
}

/// The value of a parameter that follows `schema`, with its `</parameter>` line.
fn value_of(schema: &Value) -> String {
    let close = lit("\n</parameter>");
    let strings: Option<Vec<&str>> = schema
        .get("enum")
        .and_then(Value::as_array)
        .and_then(|e| e.iter().map(Value::as_str).collect());
    match strings {
        Some(choices) if !choices.is_empty() => {
            let alts: Vec<String> = choices.iter().map(|c| lit(c)).collect();
            format!("({}) {close}", alts.join(" | "))
        }
        _ if takes_text(schema) => "text_value".to_string(),
        _ => format!("%json {schema} {close}"),
    }
}

/// Whether a value of `schema` may be a string, which the templates write as it is.
fn takes_text(schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(types)) => types.iter().any(|t| t.as_str() == Some("string")),
        _ => true,
    }
}

/// Mistral: `[TOOL_CALLS]` then an array of call objects, one call object, or a tool's name,
/// an optional `[CALL_ID]`, `[ARGS]` and the arguments.
fn mistral(tools: &[(&str, Value)]) -> (Vec<&'static str>, Vec<&'static str>, String) {
    let object = call_object_schema(tools);
    let array = json!({"type": "array", "items": object, "minItems": 1});
    let mut lark = String::from(
        "start: call | call WS\n\
         call: marker_0 WS? (call_array | call_object) | marker_0 named\n",
    );
    lark.push_str(&format!("call_array: %json {array}\n"));
    lark.push_str(&format!("call_object: %json {object}\n"));
    let names: Vec<String> = (0..tools.len()).map(|i| format!("named_{i}")).collect();
    lark.push_str(&format!("named: {}\n", names.join(" | ")));
    for (i, (name, params)) in tools.iter().enumerate() {
        lark.push_str(&format!(
            "named_{i}: {} (marker_2 /[A-Za-z0-9]+/)? marker_1 %json {params}\n",
            lit(name)
        ));
    }
    lark.push_str(COMMON_RULES);
    (
        vec!["[TOOL_CALLS]"],
        vec!["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"],
        lark,
    )
}
