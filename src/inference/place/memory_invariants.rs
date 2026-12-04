//! Every allocation that grows with a model or a prompt says how its size is held.
//!
//! An allocation sized by a weight, a stack of experts, a cache or a prompt can exceed the
//! memory of the host or of a card: the process is then killed, or the card refuses.
//! This gate reads the tree for the calls that allocate in proportion to their input and
//! requires each to carry a `MEMORY:` comment on its line or in the comment block above it.
//!
//! The comment names one of 2 classes:
//! - `MEMORY: bounded <by what>`: the size is bounded by a unit the placement already plans,
//!   such as 1 vector, 1 expert, 1 weight of 1 layer or 1 tile of rows.
//! - `MEMORY: budget <which check>`: the size is checked against the room measured before it
//!   is taken, and a smaller form is taken when the room is short.
//!
//! The sites without a comment are counted per file in `MEMORY_DEBT`, and the count only goes
//! down.

use super::placement_invariants::{code_only, fleet_sources, production};

/// Calls whose allocation grows with what they are given.
const SIZED_CALLS: [&str; 12] = [
    ".dequantize(",
    ".dequantize_f16(",
    ".dequantize_f32(",
    ".to_vec1",
    ".to_vec2",
    ".to_vec3",
    "alloc_zeros(",
    ".alloc(",
    "Tensor::zeros(",
    "Tensor::zeros_on(",
    "Tensor::cat(",
    "Tensor::stack(",
];

/// How many lines above a call its comment may sit.
const COMMENT_REACH: usize = 8;

/// The marker a classified site carries.
const MARKER: &str = "MEMORY:";

/// The classes a marker may name.
const CLASSES: [&str; 2] = ["bounded", "budget"];

/// Whether a line's code (comment removed) is a call this gate counts.
fn is_sized(rel: &str, line: &str) -> bool {
    let file = rel.rsplit('/').next().unwrap_or(rel);
    if file.starts_with("tests_") || file.ends_with("_tests.rs") || file == "kat.rs" {
        return false;
    }
    let code = code_only(line);
    let t = code.trim_start();
    if t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("pub(crate) fn ")
        || t.starts_with("pub(super) fn ")
        || t.starts_with("use ")
    {
        return false;
    }
    SIZED_CALLS.iter().any(|c| code.contains(c))
}

/// Whether `line` carries a marker that names a class.
fn classifies(line: &str) -> bool {
    line.split(MARKER)
        .nth(1)
        .is_some_and(|rest| CLASSES.iter().any(|c| rest.trim_start().starts_with(c)))
}

/// The sites of one file's production text without a class, as line numbers.
fn unclassified(rel: &str, text: &str) -> Vec<usize> {
    let lines: Vec<&str> = production(text).lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if !is_sized(rel, l) {
            continue;
        }
        let from = i.saturating_sub(COMMENT_REACH);
        let classified = classifies(l)
            || lines[from..i]
                .iter()
                .any(|p| p.trim_start().starts_with("//") && classifies(p));
        if !classified {
            out.push(i + 1);
        }
    }
    out
}

fn counts() -> std::collections::BTreeMap<String, usize> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = std::collections::BTreeMap::new();
    for path in fleet_sources() {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let n = unclassified(&rel, &text).len();
        if n > 0 {
            out.insert(rel, n);
        }
    }
    out
}

/// Files with sized sites that carry no `MEMORY:` class yet, with how many. The list only
/// shrinks: classify a site, or bound it, and lower the count.
/// Regenerate with `cargo test memory_debt_listing -- --ignored --nocapture`.
const MEMORY_DEBT: &[(&str, usize)] = &[
    ("inference/cache/q4_kv.rs", 1),
    ("inference/cache/quant_kv.rs", 1),
    ("inference/generic_transformer/mla.rs", 2),
    ("inference/model/kyutai/depformer.rs", 8),
    ("inference/model/kyutai/helium.rs", 2),
    ("inference/model/mixformer/mod.rs", 1),
    ("inference/model/moondream/vision.rs", 1),
];

#[test]
fn the_scanner_counts_an_unclassified_site_and_skips_a_classified_one() {
    let bare = "fn f() {\n    let w = q.dequantize(&dev)?;\n}\n";
    assert_eq!(unclassified("x.rs", bare), vec![2]);
    let above =
        "fn f() {\n    // MEMORY: bounded by 1 expert.\n    let w = q.dequantize(&dev)?;\n}\n";
    assert!(unclassified("x.rs", above).is_empty());
    let same = "let v = t.to_vec1::<f32>()?; // MEMORY: budget room::free_now\n";
    assert!(unclassified("x.rs", same).is_empty());
    let unnamed = "// MEMORY: it is fine\nlet w = q.dequantize(&dev)?;\n";
    assert_eq!(unclassified("x.rs", unnamed), vec![2]);
    let far = format!(
        "// MEMORY: bounded stale\n{}let w = Tensor::cat(&[a, b], 0)?;\n",
        "let a = 1;\n".repeat(COMMENT_REACH + 1)
    );
    assert_eq!(unclassified("x.rs", &far).len(), 1);
    let tests = "fn a() {}\n#[cfg(test)]\nmod t { fn b() { q.dequantize(&d); } }\n";
    assert!(unclassified("x.rs", tests).is_empty());
    assert!(unclassified("y_tests.rs", bare).is_empty());
}

#[test]
fn every_sized_site_states_how_its_size_is_held() {
    let found = counts();
    let debt: std::collections::BTreeMap<String, usize> = MEMORY_DEBT
        .iter()
        .map(|(f, n)| (f.to_string(), *n))
        .collect();
    let mut problems = Vec::new();
    for (file, now) in &found {
        match debt.get(file) {
            None => problems.push(format!(
                "{file}: {now} sized site(s) without a `{MARKER} bounded|budget` class"
            )),
            Some(was) if now > was => problems.push(format!("{file}: {now} grew from {was}")),
            Some(was) if now < was => {
                problems.push(format!("{file}: {now} shrank from {was}; lower its debt"))
            }
            Some(_) => {}
        }
    }
    for file in debt.keys().filter(|f| !found.contains_key(*f)) {
        problems.push(format!("{file}: clean now; remove it from MEMORY_DEBT"));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "prints the memory debt")]
fn memory_debt_listing() {
    for (f, n) in counts() {
        println!("    (\"{f}\", {n}),");
    }
}

#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "prints the sized sites")]
fn memory_site_listing() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in fleet_sources() {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for n in unclassified(&rel, &text) {
            println!(
                "SITE {rel}:{n}: {}",
                text.lines().nth(n - 1).unwrap_or("").trim()
            );
        }
    }
}
