//! The code reads only the environment variables of [`ALLOWED`].
//! Nothing is written to the system temporary directory.
//!
//! The configuration names what an operator decides and the engine derives the rest.
//! A test writes under the crate's target directory through `crate::test_dir`.
//! A parity test reads its dumps through `crate::test_reference`.

/// The variables the code may read: the standard variables of the ecosystems loken serves,
/// and platform, driver and toolkit variables.
const ALLOWED: &[&str] = &[
    // The default keep-alive of a loaded model, as Ollama reads it.
    "OLLAMA_KEEP_ALIVE",
    // The key `loken launch` hands the agent.
    "LOKEN_API_KEY",
    // The Hugging Face token and cache locations.
    "HF_TOKEN",
    "HF_HOME",
    "HF_HUB_CACHE",
    // The Windows home and application data directories of the default model stores.
    "USERPROFILE",
    "APPDATA",
    // The Windows host name.
    "COMPUTERNAME",
    // The cuBLAS workspace: cuBLAS reads it, lokend sets it before the first handle.
    "CUBLAS_WORKSPACE_CONFIG",
    // The CUDA toolkit whose headers NVRTC compiles against.
    "CUDA_PATH",
    "CUDA_HOME",
];

/// The calls that read one variable, spelled in parts so this file does not match itself.
fn variable_reads() -> [String; 2] {
    ["var(", "var_os("].map(|f| format!("{}::{f}", "env"))
}

/// The text no source file holds, spelled in parts so this file does not match itself.
///
/// It covers the system temporary directory, the crate that writes there, and the reads of
/// the whole environment or of a variable at compile time.
fn forbidden() -> [String; 6] {
    [
        format!("\"/{}", "tmp"),
        format!("temp_{}()", "dir"),
        format!("temp{}", "file"),
        format!("{}::vars(", "env"),
        format!("{}::vars_os(", "env"),
        format!("option_{}!(", "env"),
    ]
}

/// The text of `source` with every line comment removed, the line count kept.
fn code_of(source: &str) -> String {
    source
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Each variable read of `source`, as its line and the name it reads.
///
/// A read whose argument is not a string literal has no name.
fn variables_read(source: &str) -> Vec<(usize, Option<String>)> {
    let code = code_of(source);
    let mut out = Vec::new();
    for call in variable_reads() {
        for (at, _) in code.match_indices(call.as_str()) {
            let line = code[..at].matches('\n').count() + 1;
            let rest = code[at + call.len()..].trim_start();
            let name = rest
                .strip_prefix('"')
                .and_then(|r| r.split_once('"'))
                .map(|(n, _)| n.to_string());
            out.push((line, name));
        }
    }
    out
}

/// The breaches of the rule in one file's text, each named with its line.
fn breaches(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (i, line) in source.lines().enumerate() {
        for f in forbidden() {
            if line.contains(f.as_str()) {
                out.push(format!("line {}: {f}", i + 1));
            }
        }
    }
    for (line, name) in variables_read(source) {
        match name {
            Some(n) if ALLOWED.contains(&n.as_str()) => {}
            Some(n) => out.push(format!("line {line}: reads {n}")),
            None => out.push(format!("line {line}: reads a variable it does not name")),
        }
    }
    out
}

fn source_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            source_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn only_allowed_variables_are_read_and_nothing_goes_to_the_temporary_directory() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    source_files(&root, &mut files);
    assert!(!files.is_empty());
    let mut found = Vec::new();
    for f in files {
        let rel = f
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        for b in breaches(&std::fs::read_to_string(&f).unwrap()) {
            found.push(format!("{rel}: {b}"));
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

#[test]
fn the_scanner_names_a_read_skips_a_comment_and_finds_a_temporary_path() {
    let [var, var_os] = variable_reads();
    assert_eq!(
        variables_read(&format!("let a = std::{var}\"X\");\nlet b = 1;")),
        vec![(1, Some("X".to_string()))]
    );
    assert_eq!(
        variables_read(&format!(
            "let b = 1;\nlet k = std::{var_os}\n    \"Y\",\n);"
        )),
        vec![(2, Some("Y".to_string()))]
    );
    assert_eq!(
        variables_read(&format!("let k = std::{var}name);")),
        vec![(1, None)]
    );
    assert!(variables_read(&format!("// std::{var}\"X\")\nlet b = 1;")).is_empty());
    assert!(breaches(&format!("let a = std::{var}\"CUDA_PATH\");")).is_empty());
    assert_eq!(
        breaches(&format!("let a = std::{var}\"LOKEN_X\");")).len(),
        1
    );
    for f in forbidden() {
        assert_eq!(breaches(&format!("let p = {f};")).len(), 1, "{f}");
    }
}
