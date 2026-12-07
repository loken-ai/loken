//! The loken client: everything a lokend can be asked to do, from a terminal.
//!
//! Every subcommand but the daemon's own is an HTTP call, which is why this binary is a
//! fraction of the daemon's size - it carries no kernels and no model code.

use clap::{Parser, Subcommand};
use std::time::Instant;
use tracing::{error, info};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use loken::api::{Client, Message, OllamaChatRequest, OllamaGenerateRequest};

/// The loken client.
#[derive(Parser)]
#[command(name = "loken")]
#[command(about = "Talk to a lokend - pull and manage models, chat, generate. Ollama-compatible.")]
#[command(version = env!("LOKEN_VERSION"))]
struct Cli {
    /// Address of the lokend to talk to. 11434 reaches an Ollama instead.
    #[arg(short, long, default_value = "http://localhost:11435")]
    server: String,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Download a model into the daemon's store, from HuggingFace or the Ollama registry
    Pull {
        /// Model to download, as name:tag or a Hugging Face repository id
        model: String,
        /// Where to get it from: "ollama" or "huggingface"; inferred from the model name when not
        /// given
        #[arg(long, value_parser = ["ollama", "huggingface"])]
        source: Option<String>,
    },

    /// Fetch the draft head a checkpoint ships beside its layers, as a GGUF to place next to the
    /// served model as `<model stem>.mtp.gguf`
    DraftHead {
        /// The checkpoint's HuggingFace repository (e.g. Qwen/Qwen3.8-Flash-Next)
        repo: String,
        /// The GGUF to write
        out: std::path::PathBuf,
        /// The repository revision
        #[arg(long, default_value = "main")]
        revision: String,
    },

    /// Load a model into memory, so the next request does not pay for it
    Load {
        /// Model ID
        model: String,
    },

    /// List the models the daemon holds
    List,

    /// Remove a model from the store
    Delete {
        /// Model ID
        model: String,
    },

    /// Check a model has every file it needs
    Validate {
        /// Model ID
        model: String,
    },

    /// Show where a load of a model would put its layers, and the context that fits
    Fit {
        /// Model ID
        model: String,
    },

    /// Re-download whatever a model is missing
    Repair {
        /// Model ID
        model: String,
    },

    /// Chat with a model
    Chat {
        /// Model to chat with; the model the server has loaded when this is not given
        #[arg(short, long)]
        model: Option<String>,

        /// Prompt text
        #[arg(short, long)]
        prompt: Option<String>,

        /// Message text (for positional arguments)
        message: Vec<String>,
    },

    /// Generate from a prompt, without a chat template
    Generate {
        /// Model to generate from; the model the server has loaded when this is not given
        #[arg(short, long)]
        model: Option<String>,

        /// Prompt text
        #[arg(short, long)]
        prompt: Option<String>,

        /// Message text (for positional arguments)
        message: Vec<String>,
    },

    /// Show models worth starting from
    Popular,

    /// Show what is currently loaded in memory
    Ps,

    /// Have the daemon record what a checkpoint's projections see over some texts, for `convert`
    Calibrate {
        /// The released checkpoint, by its Hugging Face id
        model: String,
        /// The record's name, which `convert` refers to
        #[arg(short, long)]
        name: String,
        /// Texts to calibrate on, read here and sent to the daemon
        #[arg(short, long, required = true)]
        text: Vec<std::path::PathBuf>,
        /// Tokens per excerpt
        #[arg(long)]
        excerpt: Option<usize>,
        /// Tokens in all
        #[arg(long)]
        tokens: Option<usize>,
        /// Rows each projection keeps for the error correction; by default every row, while they fit
        #[arg(long)]
        rows: Option<usize>,
    },

    /// Have the daemon write a GGUF of a checkpoint and name it as a model
    Convert {
        /// The released checkpoint, by its Hugging Face id
        model: String,
        /// The calibration record, by the name `calibrate` gave it; a block-scaled checkpoint
        /// needs one, any other checkpoint takes one when given
        #[arg(short, long)]
        calibration: Option<String>,
        /// Complete this existing conversion, name:tag, instead of converting again: carry its
        /// tensors and keys byte for byte, add the checkpoint's draft, lay it out for reading
        #[arg(long)]
        complete: Option<String>,
        /// The model to create, name:tag
        #[arg(short, long)]
        name: String,
        /// Format of the routed experts' gate and up projections; for a checkpoint that is not
        /// block-scaled, the always-read format by default
        #[arg(long)]
        gate_up: Option<String>,
        /// Format of the routed experts' down projection; for a checkpoint that is not
        /// block-scaled, the always-read format by default
        #[arg(long)]
        down: Option<String>,
        /// Format of every large weight a token always reads: attention, shared expert,
        /// embeddings, head
        #[arg(long)]
        always_read: Option<String>,
        /// Rows a projection needs before its error is carried across columns
        #[arg(long)]
        min_rows: Option<usize>,
        /// The ridge on the calibration moment, as a multiple of its mean diagonal
        #[arg(long)]
        damping: Option<f32>,
        /// Only these layers, first:last, for a partial file that checks the recipe first
        #[arg(long)]
        layers: Option<String>,
    },

    /// Start a coding agent on this daemon: claude or cline
    Launch {
        /// The agent to start
        #[arg(value_parser = ["claude", "cline"])]
        tool: String,

        /// Model the agent talks to; the model the server has loaded when this is not given
        #[arg(short, long)]
        model: Option<String>,

        /// Write the agent's configuration and stop
        #[arg(long)]
        config: bool,

        /// Arguments handed to the agent, after --
        #[arg(last = true)]
        args: Vec<String>,
    },
}

/// The model a command runs on, from what the server reports: the one model it has loaded, else
/// the one model it holds, which is its own default.
/// `None` when the server has nothing loaded and holds no single model: the command needs `-m`.
fn resolve_model(loaded: &[String], held: &[String]) -> Option<String> {
    if let [one] = loaded {
        return Some(one.clone());
    }
    if let [one] = held {
        return Some(one.clone());
    }
    None
}

/// What the server reports about its models: the names it has loaded, and the names it holds.
async fn reported_models(client: &Client) -> Result<(Vec<String>, Vec<String>), String> {
    let loaded = client
        .list_loaded_models()
        .await
        .map_err(|e| format!("cannot ask the daemon what is loaded: {e}"))?;
    let held = client
        .list_models()
        .await
        .map_err(|e| format!("cannot list the daemon's models: {e}"))?;
    Ok((
        loaded.models.iter().map(|m| m.model.clone()).collect(),
        held.models.iter().map(|m| m.name.clone()).collect(),
    ))
}

/// The model a command runs on, or the one line that says `-m` is needed.
async fn model_for(client: &Client, asked: Option<String>) -> Result<String, String> {
    if let Some(model) = asked {
        return Ok(model);
    }
    let (loaded, held) = reported_models(client).await?;
    if let Some(model) = resolve_model(&loaded, &held) {
        return Ok(model);
    }
    let names = if loaded.is_empty() { held } else { loaded };
    let has = match names.len() {
        0 => "no model".to_string(),
        n if n > NAMES_SHOWN => format!("{n} models; loken list shows them"),
        _ => names.join(", "),
    };
    Err(format!("pass -m; the server has {has}"))
}

/// How many candidate models an error names before pointing at the list.
const NAMES_SHOWN: usize = 8;

/// The window the checkpoint declares, which is the most the daemon grants a request.
async fn declared_window(client: &Client, model: &str) -> Option<u32> {
    let shown = client.show_model(model).await.ok()?;
    shown
        .model_info?
        .iter()
        .find(|(key, _)| key.ends_with(".context_length"))
        .and_then(|(_, value)| value.as_u64())
        .map(|n| n as u32)
}

/// Configure the agent, then hand the terminal to it unless only the configuration was asked.
async fn launch(
    client: &Client,
    server: &str,
    tool: &str,
    model: Option<String>,
    config_only: bool,
    extra: Vec<String>,
) -> Result<i32, String> {
    use loken::api::launch::{self as setup, Tool};
    let tool = Tool::parse(tool).ok_or_else(|| format!("unknown agent {tool}"))?;
    let model = model_for(client, model).await?;
    let window = declared_window(client, &model).await;
    let api_key = std::env::var("LOKEN_API_KEY")
        .ok()
        .filter(|k| !k.is_empty());
    let launch = setup::Launch::new(server, &model, api_key).with_context(window);

    let mut command = std::process::Command::new(tool.binary());
    match tool {
        Tool::Claude => {
            let env = setup::claude_env(&launch);
            if config_only {
                for (name, value) in &env {
                    println!("export {name}={value:?}");
                }
                println!(
                    "{} {}",
                    tool.binary(),
                    setup::claude_args(&launch).join(" ")
                );
                return Ok(0);
            }
            command.envs(env).args(setup::claude_args(&launch));
        }
        Tool::Cline => {
            let home = dirs::home_dir().ok_or("no home directory")?;
            for path in setup::write_cline(&home, &launch).map_err(|e| e.to_string())? {
                println!("wrote {}", path.display());
            }
            if config_only {
                return Ok(0);
            }
        }
    }
    match window {
        Some(window) => println!("{} on {model} at {server}, window {window}", tool.binary()),
        None => println!("{} on {model} at {server}", tool.binary()),
    }
    match command.args(extra).status() {
        Ok(status) => Ok(status.code().unwrap_or(1)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(format!(
            "{} is not installed. Install it with:\n  {}",
            tool.binary(),
            tool.install_hint()
        )),
        Err(e) => Err(format!("cannot start {}: {e}", tool.binary())),
    }
}

/// A pull is stalled when no progress frame arrives for this many times the longest gap between
/// the frames seen so far: the window follows the throughput the job itself shows.
const STALL_FACTOR: u32 = 8;

/// The stream of a daemon job ended before the job's outcome: it stalled or broke.
#[derive(Debug)]
struct Lost {
    why: String,
    /// The status and count of the last frame the stream carried.
    last: Option<(String, Option<u64>)>,
}

impl std::fmt::Display for Lost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.why)
    }
}

impl std::error::Error for Lost {}

/// Sends the pull `body` and follows it.
/// A lost stream is followed again by sending the pull once more: the daemon joins the download
/// under way.
/// The pull fails when a stream is lost at the same frame as the stream before it.
async fn pull_following(
    client: &Client,
    body: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut lost_at = None;
    loop {
        let Err(e) = follow(client.post_streaming("/api/pull", body).await?, true).await else {
            return Ok(());
        };
        let Some(lost) = e.downcast_ref::<Lost>() else {
            return Err(e);
        };
        if lost_at.is_some() && lost_at == lost.last {
            return Err(e);
        }
        eprintln!("{lost}; following the pull again");
        lost_at = lost.last.clone();
    }
}

/// Print a daemon job's NDJSON progress as it arrives, one line per step of the status or of a
/// hundredth of its count, and fail on the job's own error.
/// A stall or a broken stream answers [`Lost`].
async fn follow(
    response: reqwest::Response,
    stall_guard: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut response = response;
    let (mut pending, mut last_status, mut last_step) = (String::new(), String::new(), usize::MAX);
    // With the guard on, a job is stalled when no frame arrives for `STALL_FACTOR` times the
    // longest gap between frames seen so far.
    let (mut last_frame, mut longest_gap) =
        (std::time::Instant::now(), None::<std::time::Duration>);
    // The status and count of the last frame.
    let mut last = None::<(String, Option<u64>)>;
    loop {
        let next = match longest_gap.filter(|_| stall_guard) {
            Some(gap) => tokio::time::timeout(gap * STALL_FACTOR, response.chunk())
                .await
                .map_err(|_| Lost {
                    why: format!("stalled: no progress for {:?}", gap * STALL_FACTOR),
                    last: last.clone(),
                })?,
            None => response.chunk().await,
        };
        let next = next.map_err(|e| Lost {
            why: format!("the progress stream broke: {e}"),
            last: last.clone(),
        })?;
        let Some(chunk) = next else { break };
        let now = std::time::Instant::now();
        let gap = now - last_frame;
        last_frame = now;
        longest_gap = Some(longest_gap.map_or(gap, |g| g.max(gap)));
        pending.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(end) = pending.find('\n') {
            let line: String = pending.drain(..=end).collect();
            let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
                continue;
            };
            let status = v["status"].as_str().unwrap_or_default().to_string();
            last = Some((status.clone(), v["completed"].as_u64()));
            if status == "error" {
                return Err(v["error"].as_str().unwrap_or("the job failed").into());
            }
            match (v["completed"].as_u64(), v["total"].as_u64()) {
                (Some(done), Some(total)) if total > 0 => {
                    let step = (done * 100 / total) as usize;
                    if status != last_status || step != last_step {
                        println!("{status}: {done}/{total}");
                        last_step = step;
                    }
                }
                _ => println!("{status}"),
            }
            last_status = status;
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Refuse a CPU below the build's baseline before any other code runs.
    if let Err(why) = loken::cpu::check_baseline() {
        eprintln!("error: {why}");
        std::process::exit(1);
    }
    let cli = Cli::parse();

    // Initialize tracing
    if cli.verbose {
        tracing_subscriber::registry()
            .with(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| "loken=debug".into()),
            )
            .with(tracing_subscriber::fmt::layer())
            .init();
    } else {
        tracing_subscriber::registry()
            .with(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| "loken=info".into()),
            )
            .with(tracing_subscriber::fmt::layer())
            .init();
    }

    let server_addr = cli.server.clone();
    let client = Client::new(cli.server);

    match cli.command {
        Commands::Calibrate {
            model,
            name,
            text,
            excerpt,
            tokens,
            rows,
        } => {
            let mut texts = Vec::with_capacity(text.len());
            for path in &text {
                texts.push(
                    std::fs::read_to_string(path)
                        .map_err(|e| format!("{}: {e}", path.display()))?,
                );
            }
            let body = serde_json::json!({
                "model": model, "name": name, "texts": texts,
                "excerpt": excerpt, "tokens": tokens, "rows": rows,
            });
            follow(client.post_streaming("/api/calibrate", &body).await?, false).await?;
        }
        Commands::Convert {
            model,
            calibration,
            complete,
            name,
            gate_up,
            down,
            always_read,
            min_rows,
            damping,
            layers,
        } => {
            let body = serde_json::json!({
                "model": model, "calibration": calibration, "complete": complete, "name": name,
                "gate_up": gate_up, "down": down, "always_read": always_read, "min_rows": min_rows,
                "damping": damping, "layers": layers,
            });
            follow(client.post_streaming("/api/convert", &body).await?, false).await?;
        }
        Commands::DraftHead {
            repo,
            out,
            revision,
        } => {
            info!(
                "Reading the draft head of {repo} ({revision}) into {}",
                out.display()
            );
            let written = out.clone();
            tokio::task::spawn_blocking(move || {
                loken::inference::load::mtp_head::fetch_mtp_head(
                    "https://huggingface.co",
                    &repo,
                    &revision,
                    &out,
                )
            })
            .await?
            .map_err(|e| format!("{e}"))?;
            println!("{}", written.display());
        }
        Commands::Pull { model, source } => {
            let source = source.unwrap_or_else(|| {
                // The source a name implies: a repository id has a /, an Ollama tag does not.
                if model.contains('/') {
                    "huggingface".to_string()
                } else {
                    "ollama".to_string()
                }
            });

            info!(
                "Requesting server to pull model: {} (source: {})",
                model, source
            );

            let body = serde_json::json!({ "name": model, "source": source, "stream": true });
            pull_following(&client, &body).await?;
        }

        Commands::Load { model } => {
            info!("Requesting server to load model: {}", model);

            match client.load_model(&model).await {
                Ok(response) => {
                    println!("✅ {}", response.message);
                    println!("  Model: {}", response.model);
                    println!("  Status: {}", response.status);
                }
                Err(e) => {
                    eprintln!("❌ Failed to load model: {}", e);
                    eprintln!("Make sure the server is running and the model exists.");
                    std::process::exit(1);
                }
            }
        }

        Commands::List => {
            info!("Requesting model list from server");

            match client.list_models().await {
                Ok(response) => {
                    if response.models.is_empty() {
                        println!("No models downloaded yet.");
                        println!("Use 'loken pull <model-id>' to download a model.");
                    } else {
                        println!("Downloaded models:");
                        for model in response.models {
                            println!(
                                "  {} - {} (modified: {})",
                                model.name, model.size, model.modified_at
                            );
                        }
                    }
                }
                Err(e) => {
                    error!("Failed to list models: {}", e);
                    std::process::exit(1);
                }
            }
        }

        Commands::Delete { model } => {
            info!("Requesting server to delete model: {}", model);

            match client.delete_model(&model).await {
                Ok(()) => {
                    println!("✅ Model {} deleted successfully", model);
                }
                Err(e) => {
                    error!("Failed to delete model: {}", e);
                    std::process::exit(1);
                }
            }
        }

        Commands::Validate { model } => {
            info!("Validating model: {}", model);

            match client.validate_model(&model).await {
                Ok(result) => {
                    if result.is_valid {
                        println!("✅ Model '{}' is valid", model);
                        println!(
                            "  GGUF: {}, SafeTensors: {}",
                            result.has_gguf, result.has_safetensors
                        );
                        println!(
                            "  Total size: {} bytes ({:.2} MB)",
                            result.total_size,
                            result.total_size as f64 / (1024.0 * 1024.0)
                        );
                        if !result.files.is_empty() {
                            println!("  Files:");
                            for file in result.files {
                                println!("    - {}", file);
                            }
                        }
                    } else {
                        println!("❌ Model '{}' is broken", model);
                        println!("  {}", result.message);
                        println!("  Use 'loken repair {}' to re-download", model);
                    }
                }
                Err(e) => {
                    error!("Failed to validate model: {}", e);
                    std::process::exit(1);
                }
            }
        }

        Commands::Fit { model } => match client.plan_model(&model).await {
            Ok(plan) => print!("{}", plan.table()),
            Err(e) => {
                error!("Failed to plan model: {}", e);
                std::process::exit(1);
            }
        },

        Commands::Repair { model } => {
            info!("Repairing model: {}", model);

            match client.repair_model(&model).await {
                Ok(metadata) => {
                    println!("✅ Model '{}' repaired successfully", model);
                    println!("  Name: {}", metadata.name);
                    println!(
                        "  Size: {} bytes ({:.2} MB)",
                        metadata.size,
                        metadata.size as f64 / (1024.0 * 1024.0)
                    );
                    println!("  Files: {:?}", metadata.files);
                }
                Err(e) => {
                    error!("Failed to repair model: {}", e);
                    std::process::exit(1);
                }
            }
        }

        Commands::Chat {
            model,
            prompt,
            message,
        } => {
            let model_name = match model_for(&client, model).await {
                Ok(name) => name,
                Err(why) => {
                    error!("{why}");
                    std::process::exit(1);
                }
            };
            let message_text = if !message.is_empty() {
                message.join(" ")
            } else if let Some(p) = prompt {
                p
            } else {
                error!("No message provided. Use --prompt or provide message text.");
                std::process::exit(1);
            };

            info!("Sending chat request to server for model: {}", model_name);

            let request = OllamaChatRequest::new(
                model_name.clone(),
                vec![Message::new("user".to_string(), message_text)],
            );

            let start_time = Instant::now();

            match client.chat(&request).await {
                Ok(response) => {
                    println!("Assistant: {}", response.message.content);
                    if let Some(tokens) = response.eval_count {
                        println!("\n[Tokens: {}]", tokens);
                    }
                }
                Err(e) => {
                    error!("Failed to chat: {}", e);
                    std::process::exit(1);
                }
            }

            let elapsed = start_time.elapsed();
            info!("Request completed in {:.2}s", elapsed.as_secs_f32());
        }

        Commands::Generate {
            model,
            prompt,
            message,
        } => {
            let model_name = match model_for(&client, model).await {
                Ok(name) => name,
                Err(why) => {
                    error!("{why}");
                    std::process::exit(1);
                }
            };
            let prompt_text = if !message.is_empty() {
                message.join(" ")
            } else if let Some(p) = prompt {
                p
            } else {
                error!("No prompt provided. Use --prompt or provide text.");
                std::process::exit(1);
            };

            info!(
                "Sending generate request to server for model: {}",
                model_name
            );

            let request = OllamaGenerateRequest::new(model_name.clone(), prompt_text);

            let start_time = Instant::now();

            match client.generate(&request).await {
                Ok(response) => {
                    println!("{}\n", response.response);
                    if let Some(tokens) = response.eval_count {
                        println!("[Model: {}, Tokens: {}]", response.model, tokens);
                    } else {
                        println!("[Model: {}]", response.model);
                    }
                }
                Err(e) => {
                    error!("Failed to generate: {}", e);
                    std::process::exit(1);
                }
            }

            let elapsed = start_time.elapsed();
            info!("Request completed in {:.2}s", elapsed.as_secs_f32());
        }

        Commands::Popular => {
            // A short, deliberately generic starting point rather than a catalogue. Anything
            // this list names will be superseded, so it stays small and says where to look
            // instead of pretending to rank what is current.
            println!("A few models to start with, from the HuggingFace Hub:");
            println!();
            let models = [
                (
                    "Qwen/Qwen3-0.6B",
                    "Small enough for a laptop CPU, and still answers coherently",
                ),
                (
                    "Qwen/Qwen3-8B",
                    "A general-purpose model that fits one consumer card",
                ),
                (
                    "mistralai/Mistral-7B-Instruct-v0.3",
                    "Instruction-tuned, widely used as a baseline",
                ),
                (
                    "microsoft/Phi-4-mini-instruct",
                    "Strong for its size, useful when VRAM is the constraint",
                ),
            ];

            for (id, desc) in models {
                println!("  {}", id);
                println!("    {}", desc);
                println!();
            }
            println!("Use 'loken pull <model-id>' to download a model.");
        }

        Commands::Ps => {
            info!("Requesting loaded models from server");

            match client.list_loaded_models().await {
                Ok(response) => {
                    if response.models.is_empty() {
                        println!("No models currently loaded in memory.");
                        println!("Use 'loken load <model-id>' to load a model.");
                    } else {
                        println!("Loaded models (running in memory):");
                        for model in response.models {
                            println!("  {} - {}", model.model, model.status);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Error: Failed to list loaded models: {}", e);
                    eprintln!("Make sure the server is running at {}", server_addr);
                    std::process::exit(1);
                }
            }
        }

        Commands::Launch {
            tool,
            model,
            config,
            args,
        } => match launch(&client, &server_addr, &tool, model, config, args).await {
            Ok(code) => std::process::exit(code),
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        },
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn verify_cli() {
        Cli::command().debug_assert()
    }

    /// The request builder adds the bearer header only while the variable names a key.
    #[test]
    fn the_request_carries_the_key_only_when_the_variable_names_one() {
        std::env::set_var("LOKEN_API_KEY", "test-key");
        let request = Client::new("http://127.0.0.1:1".to_string())
            .request(reqwest::Method::GET, "/api/tags", None)
            .build()
            .unwrap();
        assert_eq!(
            request
                .headers()
                .get("authorization")
                .map(|v| v.as_bytes().to_vec()),
            Some("Bearer test-key".as_bytes().to_vec()),
        );

        std::env::remove_var("LOKEN_API_KEY");
        let request = Client::new("http://127.0.0.1:1".to_string())
            .request(reqwest::Method::GET, "/api/tags", None)
            .build()
            .unwrap();
        assert!(request.headers().get("authorization").is_none());
    }

    /// A stub daemon whose pull answers the `n`th request with `streams[n]`, the last one to
    /// any later request: each frame after `pause`, then the end of the stream or, without
    /// `ends`, silence.
    /// Answers its URL and the count of pull requests.
    async fn daemon(
        streams: Vec<(Vec<serde_json::Value>, bool)>,
        pause: std::time::Duration,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::Ordering;
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (count, streams) = (asked.clone(), std::sync::Arc::new(streams));
        let pull = move || {
            let (count, streams) = (count.clone(), streams.clone());
            async move {
                let n = count.fetch_add(1, Ordering::SeqCst);
                let (frames, ends) = streams[n.min(streams.len() - 1)].clone();
                let body = async_stream::stream! {
                    for frame in frames {
                        tokio::time::sleep(pause).await;
                        yield Ok::<_, std::io::Error>(frame.to_string() + "\n");
                    }
                    if !ends {
                        futures::future::pending::<()>().await;
                    }
                };
                axum::body::Body::from_stream(body)
            }
        };
        let app = axum::Router::new().route("/api/pull", axum::routing::post(pull));
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", port.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(port, app).await.unwrap() });
        (url, asked)
    }

    fn frame(status: &str, completed: u64) -> serde_json::Value {
        serde_json::json!({ "status": status, "total": 10, "completed": completed })
    }

    /// A stalled stream is followed again, and the pull ends with the outcome of the second
    /// stream.
    #[tokio::test]
    async fn a_stalled_pull_is_followed_again() {
        let pause = std::time::Duration::from_millis(20);
        let (url, asked) = daemon(
            vec![
                (
                    vec![frame("downloading", 1), frame("downloading", 2)],
                    false,
                ),
                (
                    vec![
                        frame("downloading", 2),
                        frame("verifying", 5),
                        serde_json::json!({ "status": "success" }),
                    ],
                    true,
                ),
            ],
            pause,
        )
        .await;
        let body = serde_json::json!({ "name": "o/r", "source": "huggingface", "stream": true });

        pull_following(&Client::new(url), &body).await.unwrap();

        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    /// A pull whose second stream stalls at the frame the first one stalled at fails.
    #[tokio::test]
    async fn a_pull_stalled_twice_at_one_frame_fails() {
        let pause = std::time::Duration::from_millis(20);
        let (url, asked) = daemon(
            vec![(
                vec![frame("downloading", 1), frame("downloading", 1)],
                false,
            )],
            pause,
        )
        .await;
        let body = serde_json::json!({ "name": "o/r", "source": "huggingface", "stream": true });

        let err = pull_following(&Client::new(url), &body).await.unwrap_err();

        assert!(err.to_string().contains("stalled"), "{err}");
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    /// The source is optional: a name that holds a / already says Hugging Face.
    #[test]
    fn pull_takes_its_source_only_when_the_name_leaves_it_open() {
        let cli = Cli::parse_from(["loken", "pull", "a/repo"]);
        match cli.command {
            Commands::Pull { model, source, .. } => {
                assert_eq!(model, "a/repo");
                assert_eq!(source, None);
            }
            _ => panic!("Expected Pull command"),
        }
        let cli = Cli::parse_from(["loken", "pull", "name:tag", "--source", "huggingface"]);
        match cli.command {
            Commands::Pull { model, source, .. } => {
                assert_eq!(model, "name:tag");
                assert_eq!(source, Some("huggingface".to_string()));
            }
            _ => panic!("Expected Pull command"),
        }
    }

    #[test]
    fn chat_takes_the_model_it_was_asked_for() {
        let cli = Cli::parse_from([
            "loken",
            "chat",
            "-m",
            "asked:tag",
            "--prompt",
            "Hello world",
        ]);
        match cli.command {
            Commands::Chat { model, prompt, .. } => {
                assert_eq!(model, Some("asked:tag".to_string()));
                assert_eq!(prompt, Some("Hello world".to_string()));
            }
            _ => panic!("Expected Chat command"),
        }
    }

    /// A server with one model loaded answers with it, whatever else its store holds.
    #[test]
    fn the_one_loaded_model_answers_a_command_that_names_none() {
        let loaded = ["loaded:one".to_string()];
        let held = ["held:one".to_string(), "held:two".to_string()];
        assert_eq!(
            resolve_model(&loaded, &held),
            Some("loaded:one".to_string()),
        );
    }

    /// With nothing loaded, the one model the server holds is the one it serves.
    #[test]
    fn a_server_with_nothing_loaded_answers_with_the_one_model_it_holds() {
        let loaded = Vec::<String>::new();
        let held = ["held:one".to_string()];
        assert_eq!(resolve_model(&loaded, &held), Some("held:one".to_string()),);
    }

    /// Several loaded models leave the choice to the one model the store holds.
    #[test]
    fn many_loaded_models_answer_with_the_one_model_the_store_holds() {
        let loaded = ["loaded:one".to_string(), "loaded:two".to_string()];
        let held = ["held:one".to_string()];
        assert_eq!(resolve_model(&loaded, &held), Some("held:one".to_string()));
    }

    #[test]
    fn a_server_holding_nothing_leaves_the_command_to_ask_for_m() {
        let none = Vec::<String>::new();
        assert_eq!(resolve_model(&none, &none), None);
    }

    #[test]
    fn launch_takes_the_agent_a_model_and_its_own_arguments() {
        let cli = Cli::parse_from([
            "loken", "launch", "claude", "-m", "qwen3:8b", "--", "-p", "hi",
        ]);
        match cli.command {
            Commands::Launch {
                tool, model, args, ..
            } => {
                assert_eq!(tool, "claude");
                assert_eq!(model, Some("qwen3:8b".to_string()));
                assert_eq!(args, ["-p", "hi"]);
            }
            _ => panic!("Expected Launch command"),
        }
        assert!(Cli::try_parse_from(["loken", "launch", "codex"]).is_err());
    }
}
