//! Projections a converter stores as one matrix: 2 projections of the same input, the rows of the
//! first then the rows of the second.
//!
//! The route lists each such matrix as its 2 parts, under the names of the separate form.
//! The parts are read in place, from the rows of the stored matrix.
//! The rows of each part come from the file's metadata.

use super::config::meta_u32;
use super::gguf_file::Content;
use crate::tensor::quantized::gguf_source::list_row_parts;
use crate::tensor::{Error, Result};

/// What sets the rows of the parts of a merged matrix.
#[derive(Clone, Copy)]
enum Rows {
    /// The wide residual's low-rank gate, then 1 write weight per stream.
    GateAndWrites,
    /// The delta rule's keys twice and its values, then its output gate over the values.
    InputAndGate,
    /// 1 row per value head of the delta rule, for each part.
    PerValueHead,
}

/// The merged stems of a block, the stems of their parts in storage order, and what sets their
/// rows.
const MERGED: [(&str, [&str; 2], Rows); 4] = [
    (
        "hc_attn_down_inject",
        ["hc_attn_down", "hc_attn_inject"],
        Rows::GateAndWrites,
    ),
    (
        "hc_ffn_down_inject",
        ["hc_ffn_down", "hc_ffn_inject"],
        Rows::GateAndWrites,
    ),
    (
        "attn_qkv_gate",
        ["attn_qkv", "attn_gate"],
        Rows::InputAndGate,
    ),
    (
        "ssm_beta_alpha",
        ["ssm_beta", "ssm_alpha"],
        Rows::PerValueHead,
    ),
];

/// The rows of the 2 parts, from the metadata of `arch`.
fn part_rows(content: &Content, arch: &str, stem: &str, rows: Rows) -> Result<[usize; 2]> {
    let need = |key: &str| {
        meta_u32(content, arch, key)
            .map(|v| v as usize)
            .ok_or_else(|| {
                Error::msg(format!(
                    "{stem} is stored merged and {arch}.{key} is missing"
                ))
            })
    };
    Ok(match rows {
        Rows::GateAndWrites => [
            need("hyper_connection.low_rank")?,
            need("hyper_connection.count")?,
        ],
        Rows::InputAndGate => {
            let values = need("ssm.inner_size")?;
            let keys = need("ssm.group_count")? * need("ssm.state_size")?;
            [2 * keys + values, values]
        }
        Rows::PerValueHead => {
            let heads = need("ssm.time_step_rank")?;
            [heads, heads]
        }
    })
}

/// Every merged matrix the header `content` of `arch` lists: its name, and the names and rows of
/// its 2 parts.
pub fn merged_row_parts(
    content: &Content,
    arch: &str,
) -> Result<Vec<(String, Vec<(String, usize)>)>> {
    let mut out = Vec::new();
    for name in content.tensor_infos.keys() {
        let Some((block, stem)) = name
            .strip_suffix(".weight")
            .and_then(|n| n.rsplit_once('.'))
            .filter(|(block, _)| block.starts_with("blk."))
        else {
            continue;
        };
        let Some(&(_, parts, rows)) = MERGED.iter().find(|(merged, ..)| *merged == stem) else {
            continue;
        };
        let counts = part_rows(content, arch, stem, rows)?;
        let listed: Vec<(String, usize)> = parts
            .iter()
            .zip(counts)
            .map(|(part, n)| (format!("{block}.{part}.weight"), n))
            .collect();
        out.push((name.clone(), listed));
    }
    out.sort();
    Ok(out)
}

/// The architecture `content` names, `None` when it names none.
fn arch_of(content: &Content) -> Option<String> {
    content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
}

/// The merged matrices of the file `content` listed as their parts.
/// A header with none is left as it is.
pub fn list_merged_matrices(content: &mut Content) -> Result<()> {
    let Some(arch) = arch_of(content) else {
        return Ok(());
    };
    let merged = merged_row_parts(content, &arch)?;
    list_row_parts(content, &merged)
}

/// The merged matrices of the set `split` listed as their parts, in the part that carries each.
pub fn list_merged_matrices_of_set(
    split: &mut crate::tensor::quantized::gguf_source::SplitGguf,
) -> Result<()> {
    let header = split.merged_content();
    let Some(arch) = arch_of(&header) else {
        return Ok(());
    };
    let merged = merged_row_parts(&header, &arch)?;
    split.list_row_parts(&merged)
}
