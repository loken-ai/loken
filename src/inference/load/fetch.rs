//! The download of one file into a store, shared by every pull that wants it.
//!
//! One download runs per destination file.
//! A pull of a file that is being downloaded joins that download and follows its bytes.
//! A download runs to its end even when every pull that follows it has left.
//! A later pull of the file joins it, or finds the file in place.
//!
//! The bytes go to `<file>.partial` beside the destination.
//! A file of known size is cut into spans, each fetched by its own connection with a Range request.
//! The spans and the bytes each holds are kept in `<file>.partial.spans`, so a later download resumes them.
//! The spans file is written before the first byte.
//! A partial file without a spans file has no known writer, and starts over.
//!
//! The download starts with 1 connection.
//! While the source answers ranges, it adds 1 connection at a time, as long as the last one raised the total rate.
//! A connection that ends finds another span to fetch, or splits the largest one left.
//!
//! A connection that is cut, ends early or stalls is replaced by a Range request from the bytes held.
//! So is a connection whose rate falls far under the best one of the download.
//! A failed request is retried after a wait that doubles, until bytes arrive again.
//! A source that ignores ranges sends the whole file over 1 connection.
//!
//! The file is hashed in order while it arrives.
//! The rest is hashed once every byte is in, and the pulls that follow see the bytes hashed.
//! The partial file is renamed to the destination once its size and its sha256 match.
//! A mismatch deletes the partial file and fetches the file once more.

use std::collections::HashMap;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use sha2::Digest;
use tokio::sync::watch;
use tokio::task::JoinSet;
use tracing::{info, warn};

use crate::distributed::cluster_auth::{self, ClusterAuth};

/// The span over which the rate of a connection is measured.
pub(crate) const RATE_WINDOW: Duration = Duration::from_secs(10);

/// A connection is replaced when its rate falls under the best connection rate of the download
/// divided by this factor.
/// A connection is stalled when no byte arrives for this many times its longest gap between
/// bytes, and for at least a window.
const SLOW_FACTOR: u32 = 8;

/// The first wait before a failed request is sent again.
/// Each failure without bytes doubles it.
const BACKOFF_FIRST: Duration = Duration::from_secs(1);

/// A download fails once the wait would pass this one without a byte arriving.
const BACKOFF_LAST: Duration = Duration::from_secs(64);

/// The pace of a download: its measuring window and its waits.
#[derive(Clone, Copy)]
struct Pace {
    window: Duration,
    backoff_first: Duration,
    backoff_last: Duration,
}

const PACE: Pace = Pace {
    window: RATE_WINDOW,
    backoff_first: BACKOFF_FIRST,
    backoff_last: BACKOFF_LAST,
};

/// What the downloaded bytes are checked against, besides the size.
pub(crate) enum Check {
    /// The sha256 known before the download, as 64 lowercase hex digits.
    Sha256(String),
    /// The sha256 in the `x-linked-etag` header of an answer, when one carries it.
    LinkedEtag,
}

/// Where the bytes come from.
pub(crate) struct Source {
    pub client: reqwest::Client,
    pub url: String,
    /// A token sent as `Authorization: Bearer`.
    pub bearer: Option<String>,
    /// The cluster secret that signs each request to a peer.
    pub auth: Option<Arc<ClusterAuth>>,
}

/// The file a download produces.
pub(crate) struct Target {
    pub dest: PathBuf,
    /// The listed size. A file of unknown size comes over 1 connection, from its first byte.
    pub size: Option<u64>,
    pub check: Check,
}

/// What a download is doing, as the pulls that follow it see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The bytes arrive.
    Downloading,
    /// Every byte is in, and the file is hashed.
    Verifying,
}

impl Phase {
    /// The status a pull streams for the phase.
    pub fn status(self) -> &'static str {
        match self {
            Phase::Downloading => "downloading",
            Phase::Verifying => "verifying",
        }
    }
}

/// The progress of a pull: its phase, the bytes done and the bytes in all.
pub type ProgressCallback = Arc<dyn Fn(Phase, u64, u64) + Send + Sync>;

/// The source answered the request for a file with an error that asking again does not
/// change.
#[derive(Clone, Debug)]
pub struct Refused {
    pub status: reqwest::StatusCode,
    /// The file asked for.
    pub name: String,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Failed to download {}: {}", self.name, self.status)
    }
}

impl std::error::Error for Refused {}

/// Why a download failed, as the pulls that follow it receive it.
#[derive(Clone, Debug)]
enum Failure {
    Refused(Refused),
    Other(String),
}

impl From<anyhow::Error> for Failure {
    fn from(e: anyhow::Error) -> Failure {
        match e.downcast_ref::<Refused>() {
            Some(refused) => Failure::Refused(refused.clone()),
            None => Failure::Other(e.to_string()),
        }
    }
}

/// What a running download shows to the pulls that follow it.
#[derive(Clone, Default)]
struct Status {
    /// The bytes of the file held in its partial file.
    held: u64,
    /// The bytes of the file hashed, once every byte is in.
    verified: Option<u64>,
    /// Set once, when the download has ended.
    outcome: Option<std::result::Result<(), Failure>>,
}

/// The running downloads, by destination file.
/// An entry leaves the map before its outcome is published.
static RUNNING: LazyLock<Mutex<HashMap<PathBuf, watch::Receiver<Status>>>> =
    LazyLock::new(Mutex::default);

fn running() -> MutexGuard<'static, HashMap<PathBuf, watch::Receiver<Status>>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Brings `target` from `source`, or joins the download of it that is running.
///
/// `progress` receives the phase and the bytes of the file held, or hashed, each time they
/// advance.
/// The download goes on when the caller drops this future.
/// A joined download that fails is followed by 1 download from `source`.
pub(crate) async fn fetch(
    source: Source,
    target: Target,
    progress: impl Fn(Phase, u64) + Send + Sync,
) -> Result<()> {
    fetch_paced(source, target, progress, PACE).await
}

enum Turn {
    Join(watch::Receiver<Status>),
    Lead(watch::Sender<Status>, watch::Receiver<Status>),
    InPlace,
}

async fn fetch_paced(
    source: Source,
    target: Target,
    progress: impl Fn(Phase, u64) + Send + Sync,
    pace: Pace,
) -> Result<()> {
    let dest = target.dest.clone();
    let size = target.size;
    let mut owned = Some((source, target));
    let mut joined_failed = false;
    loop {
        let turn = {
            let mut map = running();
            match map.get(&dest) {
                Some(rx) => Turn::Join(rx.clone()),
                None if in_place(&dest, size) => Turn::InPlace,
                None => {
                    let (tx, rx) = watch::channel(Status::default());
                    map.insert(dest.clone(), rx.clone());
                    Turn::Lead(tx, rx)
                }
            }
        };
        match turn {
            Turn::InPlace => return Ok(()),
            Turn::Join(rx) => {
                info!("   ⇄ Joining the download of {} under way", dest.display());
                match follow(rx, &progress).await {
                    Some(Ok(())) => return Ok(()),
                    failure => {
                        if joined_failed || owned.is_none() {
                            return Err(outcome_error(&dest, failure));
                        }
                        joined_failed = true;
                    }
                }
            }
            Turn::Lead(tx, rx) => {
                let Some((source, target)) = owned.take() else {
                    running().remove(&dest);
                    return Err(anyhow!("no source left for {}", dest.display()));
                };
                tokio::spawn(run(source, target, tx, pace));
                return match follow(rx, &progress).await {
                    Some(Ok(())) => Ok(()),
                    failure => Err(outcome_error(&dest, failure)),
                };
            }
        }
    }
}

fn outcome_error(dest: &Path, failure: Option<std::result::Result<(), Failure>>) -> anyhow::Error {
    match failure {
        Some(Err(Failure::Refused(refused))) => anyhow::Error::new(refused),
        Some(Err(Failure::Other(e))) => anyhow!(e),
        _ => anyhow!(
            "the download of {} ended without an outcome",
            dest.display()
        ),
    }
}

/// Whether `dest` is in place at its listed size.
fn in_place(dest: &Path, size: Option<u64>) -> bool {
    std::fs::metadata(dest).is_ok_and(|m| m.is_file() && size.is_none_or(|s| m.len() == s))
}

/// Reports the bytes held, then the bytes hashed, each time they advance, and answers the
/// outcome.
async fn follow(
    mut rx: watch::Receiver<Status>,
    progress: &impl Fn(Phase, u64),
) -> Option<std::result::Result<(), Failure>> {
    let mut shown = None;
    loop {
        let status = rx.borrow_and_update().clone();
        let now = match status.verified {
            Some(hashed) => (Phase::Verifying, hashed),
            None => (Phase::Downloading, status.held),
        };
        // The channel keeps only its last status, so the last held bytes may be skipped.
        // A pull still shows every byte held before it shows the hashing.
        let downloaded = (Phase::Downloading, status.held);
        if now.0 == Phase::Verifying
            && shown.is_none_or(|s: (Phase, u64)| s.0 == Phase::Downloading && s != downloaded)
        {
            progress(downloaded.0, downloaded.1);
        }
        if shown != Some(now) {
            shown = Some(now);
            progress(now.0, now.1);
        }
        if status.outcome.is_some() {
            return status.outcome;
        }
        if rx.changed().await.is_err() {
            return rx.borrow().outcome.clone();
        }
    }
}

/// Takes a destination out of the running map when its download task ends, a panic included.
/// A pull that comes after then starts a download of its own.
struct Leaves(PathBuf);

impl Drop for Leaves {
    fn drop(&mut self) {
        running().remove(&self.0);
    }
}

/// The download task: it leaves the running map, then publishes its outcome.
async fn run(source: Source, target: Target, tx: watch::Sender<Status>, pace: Pace) {
    let leaves = Leaves(target.dest.clone());
    let name = target
        .dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let job = Arc::new(Job {
        source,
        partial: target.dest.with_file_name(format!("{name}.partial")),
        spans_file: target.dest.with_file_name(format!("{name}.partial.spans")),
        name,
        size: target.size,
        // One report per thousandth of the file keeps a progress bar live without a frame per
        // network chunk.
        step: (target.size.unwrap_or(0) / 1000).max(1),
        pace,
        plan: Mutex::default(),
        hashing: Mutex::default(),
        tx,
    });
    let outcome = download(&job, &target).await.map_err(Failure::from);
    drop(leaves);
    job.tx.send_modify(|s| s.outcome = Some(outcome));
}

/// One download under way.
struct Job {
    source: Source,
    name: String,
    partial: PathBuf,
    spans_file: PathBuf,
    size: Option<u64>,
    step: u64,
    pace: Pace,
    plan: Mutex<Plan>,
    /// The hash of the first bytes of the partial file, taken out while it advances.
    hashing: Mutex<Option<Hashing>>,
    tx: watch::Sender<Status>,
}

impl Job {
    fn plan(&self) -> MutexGuard<'_, Plan> {
        self.plan.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn publish(&self, held: u64) {
        self.tx.send_modify(|s| s.held = held);
    }

    fn publish_verified(&self, verified: Option<u64>) {
        self.tx.send_modify(|s| s.verified = verified);
    }

    /// Writes the spans beside the partial file, through a file renamed over the last one.
    fn save(&self, plan: &Plan) {
        let Some(size) = self.size else { return };
        let saved = Saved {
            size,
            spans: plan.spans.clone(),
        };
        let fresh = self.spans_file.with_extension("spans.new");
        let written = serde_json::to_vec(&saved)
            .map_err(std::io::Error::other)
            .and_then(|bytes| std::fs::write(&fresh, bytes))
            .and_then(|()| std::fs::rename(&fresh, &self.spans_file));
        if let Err(e) = written {
            warn!("   {}: spans not saved ({e})", self.name);
        }
    }
}

/// The bytes `[start, end)` of the file, held up to `pos`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Span {
    start: u64,
    pos: u64,
    end: u64,
}

impl Span {
    fn held(&self) -> u64 {
        self.pos.min(self.end).saturating_sub(self.start)
    }

    fn left(&self) -> u64 {
        self.end.saturating_sub(self.pos)
    }
}

/// The spans of a file, saved beside its partial file.
#[derive(Serialize, Deserialize)]
struct Saved {
    size: u64,
    spans: Vec<Span>,
}

/// The spans of a download and the state of their connections, by span.
#[derive(Default)]
struct Plan {
    spans: Vec<Span>,
    /// Whether a connection fetches the span.
    taken: Vec<bool>,
    /// When the connection of the span took it.
    since: Vec<Option<Instant>>,
    /// The bytes the span received in the current window.
    window_bytes: Vec<u64>,
    /// Set by the download: the connection of the span is replaced by a new one.
    renew: Vec<bool>,
    /// Whether the source answers ranges, once an answer told.
    ranges: Option<bool>,
    /// The sha256 an answer carried in `x-linked-etag`.
    linked: Option<String>,
}

impl Plan {
    fn with(spans: Vec<Span>) -> Plan {
        let mut plan = Plan::default();
        for span in spans {
            plan.push(span);
        }
        plan
    }

    fn push(&mut self, span: Span) -> usize {
        self.spans.push(span);
        self.taken.push(false);
        self.since.push(None);
        self.window_bytes.push(0);
        self.renew.push(false);
        self.spans.len() - 1
    }

    fn held(&self) -> u64 {
        self.spans.iter().map(Span::held).sum()
    }

    fn done(&self) -> bool {
        self.spans.iter().all(|s| s.left() == 0)
    }

    fn take(&mut self, i: usize) {
        self.taken[i] = true;
        self.since[i] = Some(Instant::now());
        self.window_bytes[i] = 0;
        self.renew[i] = false;
    }

    /// The bytes held from the first byte of the file without a gap.
    fn prefix(&self) -> u64 {
        let mut spans = self.spans.clone();
        spans.sort_by_key(|s| s.start);
        let mut prefix = 0;
        for s in spans {
            if s.start > prefix {
                break;
            }
            if s.left() > 0 {
                return s.pos.max(prefix);
            }
            prefix = prefix.max(s.end);
        }
        prefix
    }
}

/// The hash of the first `at` bytes of the partial file.
struct Hashing {
    hasher: sha2::Sha256,
    at: u64,
}

impl Default for Hashing {
    fn default() -> Self {
        Hashing {
            hasher: sha2::Sha256::new(),
            at: 0,
        }
    }
}

/// Hashes the partial file of `job` up to `upto`, off the async threads.
/// With `report`, the bytes hashed are published each thousandth of the file.
async fn hash_to(job: &Arc<Job>, upto: u64, report: bool) -> Result<()> {
    use std::io::BufRead;
    let taken = job.hashing.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut hashing = taken.unwrap_or_default();
    if report {
        job.publish_verified(Some(hashing.at));
    }
    if hashing.at < upto {
        let shared = job.clone();
        hashing = tokio::task::spawn_blocking(move || -> Result<Hashing> {
            let mut file = std::fs::File::open(&shared.partial)?;
            file.seek(SeekFrom::Start(hashing.at))?;
            let mut reader = std::io::BufReader::new(std::io::Read::take(file, upto - hashing.at));
            let mut reported = hashing.at;
            loop {
                let read = reader.fill_buf()?;
                if read.is_empty() {
                    break;
                }
                let n = read.len();
                hashing.hasher.update(read);
                reader.consume(n);
                hashing.at += n as u64;
                if report && hashing.at >= reported + shared.step {
                    reported = hashing.at;
                    shared.publish_verified(Some(reported));
                }
            }
            if report {
                shared.publish_verified(Some(hashing.at));
            }
            Ok(hashing)
        })
        .await??;
    }
    *job.hashing.lock().unwrap_or_else(|e| e.into_inner()) = Some(hashing);
    Ok(())
}

/// Fetches the file, checks it, and renames it in place.
/// A file that does not match its sha256 is fetched once more from its first byte.
async fn download(job: &Arc<Job>, target: &Target) -> Result<()> {
    let mut again = false;
    loop {
        transfer(job).await?;
        let held = job.plan().held();
        hash_to(job, held, true).await?;
        let hashing = job
            .hashing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let digest = hex::encode(hashing.hasher.finalize());
        let len = std::fs::metadata(&job.partial).map_or(0, |m| m.len());
        let expected = match &target.check {
            Check::Sha256(hex) => Some(hex.clone()),
            Check::LinkedEtag => job.plan().linked.clone(),
        };
        let size_ok = hashing.at == len && job.size.is_none_or(|s| s == len);
        let digest_ok = expected.as_ref().is_none_or(|e| *e == digest);
        let _ = std::fs::remove_file(&job.spans_file);
        if size_ok && digest_ok {
            std::fs::rename(&job.partial, &target.dest)
                .map_err(|e| anyhow!("Failed to store {}: {e}", target.dest.display()))?;
            job.publish(len);
            return Ok(());
        }
        let _ = std::fs::remove_file(&job.partial);
        job.publish_verified(None);
        let damaged = format!(
            "{} arrived damaged ({len} bytes, sha256 {digest})",
            job.name
        );
        if again {
            return Err(anyhow!("{damaged}; discarded"));
        }
        warn!("   {damaged}; fetching it again");
        again = true;
    }
}

/// The spans a download starts from: those saved beside the partial file.
/// A partial file without valid spans is emptied, and the download starts from the first byte.
fn open_spans(job: &Job) -> Result<Vec<Span>> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(&job.partial)
        .map_err(|e| anyhow!("Failed to open {}: {e}", job.partial.display()))?;
    let len = file.metadata()?.len();
    let Some(size) = job.size else {
        file.set_len(0)?;
        return Ok(vec![Span {
            start: 0,
            pos: 0,
            end: u64::MAX,
        }]);
    };
    let saved = std::fs::read(&job.spans_file)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Saved>(&bytes).ok())
        .filter(|saved| {
            saved.size == size
                && saved
                    .spans
                    .iter()
                    .all(|s| s.start <= s.pos && s.start <= s.end && s.end <= size)
        });
    if let Some(saved) = saved {
        return Ok(saved.spans);
    }
    if len > 0 {
        warn!(
            "   {}: a partial file of {len} bytes without its spans; starting over",
            job.name
        );
    }
    file.set_len(0)?;
    Ok(vec![Span {
        start: 0,
        pos: 0,
        end: size,
    }])
}

/// How a connection stopped for good.
enum Stop {
    /// The source sent a whole file to a Range request while other spans are fetched.
    RangeIgnored,
    Failed(anyhow::Error),
}

/// Fetches every span of the partial file, with as many connections as raise the rate.
async fn transfer(job: &Arc<Job>) -> Result<()> {
    *job.hashing.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let spans = open_spans(job)?;
    let held = {
        let mut plan = job.plan();
        *plan = Plan::with(spans);
        job.save(&plan);
        plan.held()
    };
    if held > 0 {
        info!("   ↻ Resuming {} at {held} bytes", job.name);
    }
    job.publish(held);

    let mut workers = JoinSet::new();
    let mut grow = Grow::default();
    let window = job.pace.window;
    let mut ticks = tokio::time::interval_at(tokio::time::Instant::now() + window, window);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut window_start = Instant::now();
    staff(job, &mut workers, &mut grow);
    loop {
        if workers.is_empty() {
            if job.plan().done() {
                return Ok(());
            }
            staff(job, &mut workers, &mut grow);
            if workers.is_empty() {
                return Err(anyhow!("{}: no span left to fetch", job.name));
            }
        }
        tokio::select! {
            joined = workers.join_next() => {
                let failure = match joined {
                    Some(Ok((i, Ok(())))) => {
                        job.plan().taken[i] = false;
                        None
                    }
                    Some(Ok((_, Err(Stop::RangeIgnored)))) => {
                        workers.abort_all();
                        while workers.join_next().await.is_some() {}
                        warn!("   {}: the source ignores ranges; 1 connection from the start", job.name);
                        let _ = std::fs::remove_file(&job.spans_file);
                        std::fs::OpenOptions::new().write(true).open(&job.partial)?.set_len(0)?;
                        *job.hashing.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        let mut plan = job.plan();
                        let linked = plan.linked.take();
                        *plan = Plan::with(vec![Span { start: 0, pos: 0, end: job.size.unwrap_or(u64::MAX) }]);
                        plan.ranges = Some(false);
                        plan.linked = linked;
                        grow = Grow::default();
                        None
                    }
                    Some(Ok((_, Err(Stop::Failed(e))))) => Some(e),
                    Some(Err(e)) => Some(anyhow!("{}: a connection task failed: {e}", job.name)),
                    None => None,
                };
                if let Some(e) = failure {
                    workers.abort_all();
                    while workers.join_next().await.is_some() {}
                    let plan = job.plan();
                    if plan.held() == 0 {
                        let _ = std::fs::remove_file(&job.partial);
                        let _ = std::fs::remove_file(&job.spans_file);
                    } else {
                        job.save(&plan);
                    }
                    return Err(e);
                }
                staff(job, &mut workers, &mut grow);
            }
            _ = ticks.tick() => {
                let now = Instant::now();
                judge(job, &mut grow, window_start, now);
                window_start = now;
                let prefix = {
                    let plan = job.plan();
                    job.save(&plan);
                    plan.prefix()
                };
                hash_to(job, prefix, false).await?;
                staff(job, &mut workers, &mut grow);
            }
        }
    }
}

/// The search for the connection count that gives the best rate.
#[derive(Default)]
struct Grow {
    /// The number of connections the download keeps.
    want: usize,
    /// Set once adding a connection no longer raised the rate.
    settled: bool,
    /// The connection count and the total rate measured before the last connection was added.
    trial: Option<(usize, f64)>,
    /// The window in which a connection was added is not measured.
    skip: bool,
    /// The best rate of 1 connection over a whole window.
    best_connection: f64,
    /// The rate of 1 connection in the last window.
    connection_rate: f64,
}

/// Measures the window that ends at `now`: marks slow connections to be replaced, and decides
/// whether to add a connection.
fn judge(job: &Job, grow: &mut Grow, window_start: Instant, now: Instant) {
    let seconds = (now - window_start).as_secs_f64().max(f64::EPSILON);
    let mut plan = job.plan();
    let total: u64 = plan.window_bytes.iter().sum();
    let rate = total as f64 / seconds;
    let active: Vec<usize> = (0..plan.spans.len()).filter(|&i| plan.taken[i]).collect();
    let whole: Vec<(usize, f64)> = active
        .iter()
        .filter(|&&i| plan.since[i].is_some_and(|t| t <= window_start))
        .map(|&i| (i, plan.window_bytes[i] as f64 / seconds))
        .collect();
    for &(_, r) in &whole {
        grow.best_connection = grow.best_connection.max(r);
    }
    for &(i, r) in &whole {
        if r * f64::from(SLOW_FACTOR) < grow.best_connection {
            info!(
                "   ↻ {}: a connection at {:.0} kB/s against {:.0} kB/s at best; reconnecting",
                job.name,
                r / 1e3,
                grow.best_connection / 1e3
            );
            plan.renew[i] = true;
        }
    }
    for b in plan.window_bytes.iter_mut() {
        *b = 0;
    }
    let n = active.len();
    grow.connection_rate = rate / n.max(1) as f64;
    if grow.settled || job.size.is_none() || plan.ranges != Some(true) || n == 0 {
        return;
    }
    if grow.skip {
        grow.skip = false;
    } else {
        match grow.trial {
            Some((before, rate_before)) if n > before => {
                if rate > rate_before {
                    grow.trial = Some((n, rate));
                    grow.want = n + 1;
                    grow.skip = true;
                } else {
                    info!("   {}: {n} connections at {:.0} kB/s", job.name, rate / 1e3);
                    grow.settled = true;
                    grow.want = n;
                }
            }
            Some(_) => {}
            None => {
                grow.trial = Some((n, rate));
                grow.want = n + 1;
                grow.skip = true;
            }
        }
    }
}

/// Gives connections to the spans until the download has the connections it wants: a span
/// nobody fetches first, else the upper half of the largest span left.
/// A span is split only when each half lasts a window at the rate of 1 connection.
fn staff(
    job: &Arc<Job>,
    workers: &mut JoinSet<(usize, std::result::Result<(), Stop>)>,
    grow: &mut Grow,
) {
    let mut plan = job.plan();
    let mut active = plan.taken.iter().filter(|t| **t).count();
    let want = grow.want.max(1);
    while active < want {
        if let Some(i) = (0..plan.spans.len()).find(|&i| !plan.taken[i] && plan.spans[i].left() > 0)
        {
            plan.take(i);
            workers.spawn(connection(job.clone(), i));
            active += 1;
            continue;
        }
        if plan.ranges != Some(true) || job.size.is_none() {
            break;
        }
        let shortest = (grow.connection_rate * job.pace.window.as_secs_f64()).max(1.0) as u64;
        let largest = (0..plan.spans.len())
            .filter(|&i| plan.taken[i])
            .max_by_key(|&i| plan.spans[i].left());
        let Some(i) = largest else { break };
        let span = plan.spans[i];
        let half = span.left() / 2;
        if half < shortest {
            break;
        }
        let mid = span.end - half;
        plan.spans[i].end = mid;
        let j = plan.push(Span {
            start: mid,
            pos: mid,
            end: span.end,
        });
        job.save(&plan);
        plan.take(j);
        workers.spawn(connection(job.clone(), j));
        active += 1;
    }
    if active < grow.want {
        grow.want = active;
        grow.settled = true;
    }
}

/// Whether an answer with `status` is worth asking again.
fn transient(status: reqwest::StatusCode) -> bool {
    status.is_server_error()
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
}

/// Waits before a request is sent again, doubling the wait each time.
async fn back_off(job: &Job, wait: &mut Duration, why: &str) -> std::result::Result<(), Stop> {
    if *wait > job.pace.backoff_last {
        return Err(Stop::Failed(anyhow!(
            "Failed to download {}: {why}",
            job.name
        )));
    }
    warn!("   {}: {why}; asking again in {wait:?}", job.name);
    tokio::time::sleep(*wait).await;
    *wait *= 2;
    Ok(())
}

async fn connection(job: Arc<Job>, i: usize) -> (usize, std::result::Result<(), Stop>) {
    (i, fetch_span(&job, i).await)
}

/// Fetches the span `i` over 1 connection at a time until it is held whole.
async fn fetch_span(job: &Job, i: usize) -> std::result::Result<(), Stop> {
    let failed = |e: std::io::Error| Stop::Failed(anyhow!("{}: {e}", job.partial.display()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .open(&job.partial)
        .map_err(failed)?;
    let whole_end = job.size.unwrap_or(u64::MAX);
    let mut wait = job.pace.backoff_first;
    let mut longest_gap = Duration::ZERO;
    let mut unpublished = 0u64;
    loop {
        let Span { pos, end, .. } = job.plan().spans[i];
        if pos >= end {
            return Ok(());
        }
        let range = match (pos, end == whole_end) {
            (0, true) => None,
            (_, true) => Some(format!("bytes={pos}-")),
            _ => Some(format!("bytes={pos}-{}", end - 1)),
        };
        let mut request = job.source.client.get(&job.source.url);
        if let Some(token) = &job.source.bearer {
            request = request.bearer_auth(token);
        }
        if let Some(range) = &range {
            request = request.header(reqwest::header::RANGE, range);
        }
        // The response headers are waited on with the patience the body's bytes get.
        let patience = job.pace.window.max(longest_gap * SLOW_FACTOR);
        let sent = cluster_auth::send_with(request, job.source.auth.as_deref());
        let mut resp = match tokio::time::timeout(patience, sent).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(e)) => {
                back_off(job, &mut wait, &e.to_string()).await?;
                continue;
            }
            Err(_) => {
                info!("   {}: no answer for {patience:?}; reconnecting", job.name);
                back_off(job, &mut wait, "no response header").await?;
                continue;
            }
        };
        let status = resp.status();
        if transient(status) {
            back_off(job, &mut wait, &status.to_string()).await?;
            continue;
        }
        if !status.is_success() {
            return Err(Stop::Failed(anyhow::Error::new(Refused {
                status,
                name: job.name.clone(),
            })));
        }
        {
            let mut plan = job.plan();
            if status == reqwest::StatusCode::PARTIAL_CONTENT {
                plan.ranges = Some(true);
            } else if range.is_some() {
                if plan.spans.len() > 1 {
                    return Err(Stop::RangeIgnored);
                }
                plan.ranges = Some(false);
                plan.spans[i].pos = 0;
                *job.hashing.lock().unwrap_or_else(|e| e.into_inner()) = None;
            } else if plan.ranges.is_none() {
                let ranges = resp
                    .headers()
                    .get(reqwest::header::ACCEPT_RANGES)
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|v| v.eq_ignore_ascii_case("bytes"));
                plan.ranges = Some(ranges);
            }
            if plan.linked.is_none() {
                plan.linked = linked_etag(resp.headers());
            }
        }
        let start = job.plan().spans[i].pos;
        file.seek(SeekFrom::Start(start)).map_err(failed)?;
        let mut received = 0u64;
        let mut last = Instant::now();
        loop {
            let patience = job.pace.window.max(longest_gap * SLOW_FACTOR);
            let mut next = std::pin::pin!(resp.chunk());
            let read = match futures::FutureExt::now_or_never(&mut next) {
                Some(read) => Ok(read),
                None => {
                    // The bytes written so far are published before the connection is waited on.
                    if unpublished > 0 {
                        unpublished = 0;
                        job.publish(job.plan().held());
                    }
                    tokio::time::timeout(patience, next).await
                }
            };
            let chunk = match read {
                Ok(Ok(Some(chunk))) => chunk,
                Ok(Ok(None)) => {
                    if job.size.is_none() {
                        let mut plan = job.plan();
                        plan.spans[i].end = plan.spans[i].pos;
                    }
                    break;
                }
                Ok(Err(e)) => {
                    if received > 0 {
                        warn!(
                            "   {} cut at {} bytes ({e}); resuming",
                            job.name,
                            job.plan().spans[i].pos
                        );
                    }
                    break;
                }
                Err(_) => {
                    if received > 0 {
                        info!("   {}: no byte for {patience:?}; reconnecting", job.name);
                    }
                    break;
                }
            };
            let now = Instant::now();
            if received > 0 {
                longest_gap = longest_gap.max(now - last);
            }
            last = now;
            let Span { pos, end, .. } = job.plan().spans[i];
            let n = (chunk.len() as u64).min(end.saturating_sub(pos)) as usize;
            file.write_all(&chunk[..n]).map_err(failed)?;
            received += n as u64;
            unpublished += n as u64;
            let mut plan = job.plan();
            plan.spans[i].pos += n as u64;
            plan.window_bytes[i] += n as u64;
            if unpublished >= job.step {
                unpublished = 0;
                job.publish(plan.held());
            }
            if n < chunk.len() || plan.spans[i].left() == 0 {
                break;
            }
            if plan.renew[i] {
                plan.renew[i] = false;
                break;
            }
        }
        if received > 0 {
            wait = job.pace.backoff_first;
        } else if job.plan().spans[i].left() > 0 {
            back_off(job, &mut wait, "no byte arrived").await?;
        }
    }
}

/// The sha256 a large Hugging Face file carries in its `x-linked-etag` header.
fn linked_etag(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("x-linked-etag")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.trim_matches('"').to_ascii_lowercase())
        .filter(|v| is_sha256_hex(v))
}

/// Whether `v` is 64 hex digits.
pub(crate) fn is_sha256_hex(v: &str) -> bool {
    v.len() == 64 && v.bytes().all(|c| c.is_ascii_hexdigit())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// `n` bytes that differ from one offset to the next.
    pub(crate) fn content(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    pub(crate) fn sha(bytes: &[u8]) -> String {
        hex::encode(sha2::Sha256::digest(bytes))
    }

    fn scratch(tag: &str) -> PathBuf {
        crate::inference::load::model_dirs::tests::scratch(&format!("fetch-{tag}"))
    }

    /// How the body of a stub answer ends.
    #[derive(Clone, Copy)]
    pub(crate) enum Tail {
        Whole,
        /// The connection drops once this many bytes are sent.
        Cut(usize),
        /// The body stops sending once this many bytes are sent, and stays open.
        Hang(usize),
    }

    /// The body of a stub answer: `bytes` in chunks of `chunk`, with `pause` after each.
    /// The second half waits for a permit of `gate`, when it is set.
    pub(crate) fn body(
        bytes: Vec<u8>,
        chunk: usize,
        pause: Duration,
        tail: Tail,
        gate: Option<Arc<tokio::sync::Semaphore>>,
    ) -> axum::body::Body {
        let stream = async_stream::stream! {
            let mut sent = 0;
            for part in bytes.chunks(chunk) {
                match tail {
                    Tail::Cut(at) if sent >= at => {
                        yield Err(std::io::Error::other("connection cut"));
                        return;
                    }
                    Tail::Hang(at) if sent >= at => {
                        futures::future::pending::<()>().await;
                    }
                    _ => {}
                }
                if let Some(gate) = &gate {
                    if sent >= bytes.len() / 2 {
                        let _ = gate.acquire().await;
                    }
                }
                sent += part.len();
                yield Ok::<_, std::io::Error>(axum::body::Bytes::copy_from_slice(part));
                if !pause.is_zero() {
                    tokio::time::sleep(pause).await;
                }
            }
        };
        axum::body::Body::from_stream(stream)
    }

    /// What a stub answers a request.
    pub(crate) enum Reply {
        Bytes(axum::body::Body),
        Fail(axum::http::StatusCode),
        /// The connection is accepted and no header is ever sent.
        Silent,
    }

    /// The `(first, last)` bytes a Range header asks of `len` bytes.
    pub(crate) fn asked(range: Option<&str>, len: usize) -> Option<(usize, usize)> {
        let (first, last) = range?.strip_prefix("bytes=")?.split_once('-')?;
        let last = match last {
            "" => len - 1,
            last => last.parse().ok()?,
        };
        Some((first.parse().ok()?, last))
    }

    /// The answer to a request for `content` with the Range header `range`.
    /// A source without `ranges` sends the whole content to any request.
    pub(crate) fn respond(
        content: &[u8],
        range: Option<&str>,
        ranges: bool,
        reply: Reply,
    ) -> axum::response::Response {
        use axum::http::header;
        let body = match reply {
            Reply::Bytes(body) => body,
            Reply::Silent => unreachable!("a silent reply is never answered"),
            Reply::Fail(status) => {
                return axum::response::Response::builder()
                    .status(status)
                    .body(axum::body::Body::empty())
                    .unwrap();
            }
        };
        let asked = asked(range, content.len()).filter(|_| ranges);
        let (first, last) = asked.unwrap_or((0, content.len() - 1));
        let mut builder =
            axum::response::Response::builder().header(header::CONTENT_LENGTH, last + 1 - first);
        if ranges {
            builder = builder.header(header::ACCEPT_RANGES, "bytes");
        }
        if asked.is_some() {
            builder = builder
                .status(axum::http::StatusCode::PARTIAL_CONTENT)
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {first}-{last}/{}", content.len()),
                );
        }
        builder.body(body).unwrap()
    }

    /// The bytes of `content` a request with `range` gets.
    pub(crate) fn served(content: &[u8], range: Option<&str>, ranges: bool) -> Vec<u8> {
        let (first, last) = asked(range, content.len())
            .filter(|_| ranges)
            .unwrap_or((0, content.len() - 1));
        content[first..=last].to_vec()
    }

    /// A stub file server and the Range header of each request it got.
    struct Stub {
        url: String,
        ranges: Arc<Mutex<Vec<Option<String>>>>,
    }

    /// Serves `content`, with Range support when `ranges` is set.
    /// `answer` gets the index of the request and the bytes asked for, and gives the reply.
    async fn stub(
        content: Vec<u8>,
        ranges: bool,
        answer: impl Fn(usize, Vec<u8>) -> Reply + Send + Sync + 'static,
    ) -> Stub {
        let seen: Arc<Mutex<Vec<Option<String>>>> = Arc::default();
        let (record, content, answer) = (seen.clone(), Arc::new(content), Arc::new(answer));
        let handler = move |request: axum::extract::Request| {
            let (record, content, answer) = (record.clone(), content.clone(), answer.clone());
            async move {
                let range = request
                    .headers()
                    .get(axum::http::header::RANGE)
                    .map(|v| v.to_str().unwrap().to_string());
                let index = {
                    let mut seen = record.lock().unwrap();
                    seen.push(range.clone());
                    seen.len() - 1
                };
                let reply = answer(index, served(&content, range.as_deref(), ranges));
                if matches!(reply, Reply::Silent) {
                    std::future::pending::<()>().await;
                }
                respond(&content, range.as_deref(), ranges, reply)
            }
        };
        let app = axum::Router::new().route("/file", axum::routing::get(handler));
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/file", port.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(port, app).await.unwrap() });
        Stub { url, ranges: seen }
    }

    fn source(url: &str) -> Source {
        Source {
            client: reqwest::Client::new(),
            url: url.to_string(),
            bearer: None,
            auth: None,
        }
    }

    fn target(dest: &Path, content: &[u8]) -> Target {
        Target {
            dest: dest.to_path_buf(),
            size: Some(content.len() as u64),
            check: Check::Sha256(sha(content)),
        }
    }

    /// A pace with a short window and short waits.
    fn quick(window_ms: u64) -> Pace {
        Pace {
            window: Duration::from_millis(window_ms),
            backoff_first: Duration::from_millis(20),
            backoff_last: Duration::from_secs(1),
        }
    }

    fn partial_of(dest: &Path) -> PathBuf {
        dest.with_file_name("file.bin.partial")
    }

    fn spans_of(dest: &Path) -> PathBuf {
        dest.with_file_name("file.bin.partial.spans")
    }

    /// Saves 1 span over the whole file of `size` bytes, held up to `held`, as a download that
    /// was stopped leaves it.
    fn save_spans(dest: &Path, size: usize, held: usize) {
        let saved = Saved {
            size: size as u64,
            spans: vec![Span {
                start: 0,
                pos: held as u64,
                end: size as u64,
            }],
        };
        std::fs::write(spans_of(dest), serde_json::to_vec(&saved).unwrap()).unwrap();
    }

    fn requests(stub: &Stub) -> Vec<Option<String>> {
        stub.ranges.lock().unwrap().clone()
    }

    /// A pull that misses the last held bytes still shows the whole file held before the hashing.
    #[tokio::test]
    async fn a_follower_shows_every_byte_held_before_the_hashing() {
        let whole = 1 << 20;
        let (tx, rx) = watch::channel(Status {
            held: whole / 2,
            ..Status::default()
        });
        let seen = Mutex::new(Vec::new());
        let record = |p, h| seen.lock().unwrap().push((p, h));
        let (outcome, ()) = tokio::join!(follow(rx, &record), async {
            tx.send_modify(|s| {
                s.held = whole;
                s.verified = Some(whole);
                s.outcome = Some(Ok(()));
            });
        });
        assert!(matches!(outcome, Some(Ok(()))));
        assert_eq!(
            seen.into_inner().unwrap(),
            [
                (Phase::Downloading, whole / 2),
                (Phase::Downloading, whole),
                (Phase::Verifying, whole),
            ]
        );
    }

    /// The file is in place with its sha256, without partial or spans file.
    fn assert_complete(dest: &Path, content: &[u8]) {
        assert_eq!(sha(&std::fs::read(dest).unwrap()), sha(content));
        assert!(!partial_of(dest).exists());
        assert!(!spans_of(dest).exists());
    }

    pub(crate) fn fast(rest: Vec<u8>) -> Reply {
        Reply::Bytes(body(rest, 16 << 10, Duration::ZERO, Tail::Whole, None))
    }

    /// 2 pulls of 1 file at once share 1 download: the source is asked once, and both pulls
    /// see the whole file.
    #[tokio::test(flavor = "multi_thread")]
    async fn two_pulls_of_one_file_share_one_download() {
        let dir = scratch("shared");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |_, rest| {
            Reply::Bytes(body(
                rest,
                16 << 10,
                Duration::from_millis(2),
                Tail::Whole,
                None,
            ))
        })
        .await;
        let dest = dir.join("file.bin");
        let (first, second) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let (a, b) = (first.clone(), second.clone());

        let (one, two) = tokio::join!(
            fetch(source(&server.url), target(&dest, &content), move |p, h| {
                if p == Phase::Downloading {
                    a.store(h, Ordering::SeqCst)
                }
            }),
            fetch(source(&server.url), target(&dest, &content), move |p, h| {
                if p == Phase::Downloading {
                    b.store(h, Ordering::SeqCst)
                }
            }),
        );

        one.unwrap();
        two.unwrap();
        assert_eq!(requests(&server), [None]);
        assert_eq!(first.load(Ordering::SeqCst), content.len() as u64);
        assert_eq!(second.load(Ordering::SeqCst), content.len() as u64);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A download whose only pull left goes on, and a later pull joins it at the bytes it
    /// holds instead of asking the source again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pull_joins_a_download_its_first_pull_left() {
        let dir = scratch("left");
        let content = content(1 << 20);
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        let held_gate = gate.clone();
        let server = stub(content.clone(), true, move |_, rest| {
            let gate = Some(held_gate.clone());
            Reply::Bytes(body(rest, 16 << 10, Duration::ZERO, Tail::Whole, gate))
        })
        .await;
        let dest = dir.join("file.bin");
        let half = content.len() as u64 / 2;
        let reached = Arc::new(tokio::sync::Notify::new());
        let notify = reached.clone();
        let first = tokio::spawn(fetch(
            source(&server.url),
            target(&dest, &content),
            move |p, h| {
                if p == Phase::Downloading && h >= half {
                    notify.notify_one();
                }
            },
        ));
        reached.notified().await;
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());

        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = seen.clone();
        let later = tokio::spawn(fetch(
            source(&server.url),
            target(&dest, &content),
            move |p, h| record.lock().unwrap().push((p, h)),
        ));
        while seen.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
        gate.add_permits(1);
        later.await.unwrap().unwrap();

        let seen = seen.lock().unwrap().clone();
        assert!(
            seen[0].0 == Phase::Downloading && seen[0].1 >= half,
            "the later pull first saw {:?}",
            seen[0]
        );
        assert_eq!(
            seen.last().copied(),
            Some((Phase::Verifying, content.len() as u64))
        );
        assert_eq!(requests(&server), [None]);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A partial file left on disk is resumed with a Range from its length, and a body cut in
    /// the middle of the file is resumed with a Range from the bytes held.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_left_partial_file_and_a_cut_body_resume_with_a_range() {
        let dir = scratch("cut");
        let content = content(1 << 20);
        let third = content.len() / 3;
        let server = stub(content.clone(), true, move |index, rest| {
            let tail = if index == 0 {
                Tail::Cut(third)
            } else {
                Tail::Whole
            };
            Reply::Bytes(body(rest, 16 << 10, Duration::ZERO, tail, None))
        })
        .await;
        let dest = dir.join("file.bin");
        std::fs::write(partial_of(&dest), &content[..third]).unwrap();
        save_spans(&dest, content.len(), third);

        fetch(source(&server.url), target(&dest, &content), |_, _| {})
            .await
            .unwrap();

        let ranges = requests(&server);
        assert_eq!(ranges.len(), 2, "{ranges:?}");
        assert_eq!(ranges[0], Some(format!("bytes={third}-")));
        let (resumed_at, _) = asked(ranges[1].as_deref(), content.len()).unwrap();
        assert!(resumed_at > third, "{ranges:?}");
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Spans saved beside a partial file are resumed each from its own bytes.
    #[tokio::test(flavor = "multi_thread")]
    async fn saved_spans_resume_each_from_their_bytes() {
        let dir = scratch("spans");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |_, rest| fast(rest)).await;
        let dest = dir.join("file.bin");
        let (a, b, c, d) = (100_000u64, 512_000u64, 600_000u64, content.len() as u64);
        let mut partial = vec![0u8; c as usize];
        partial[..a as usize].copy_from_slice(&content[..a as usize]);
        partial[b as usize..].copy_from_slice(&content[b as usize..c as usize]);
        std::fs::write(partial_of(&dest), partial).unwrap();
        let saved = Saved {
            size: d,
            spans: vec![
                Span {
                    start: 0,
                    pos: a,
                    end: b,
                },
                Span {
                    start: b,
                    pos: c,
                    end: d,
                },
            ],
        };
        std::fs::write(spans_of(&dest), serde_json::to_vec(&saved).unwrap()).unwrap();

        fetch(source(&server.url), target(&dest, &content), |_, _| {})
            .await
            .unwrap();

        let mut ranges = requests(&server);
        ranges.sort();
        assert_eq!(
            ranges,
            [
                Some(format!("bytes={a}-{}", b - 1)),
                Some(format!("bytes={c}-")),
            ]
        );
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A source whose connections each carry a bounded rate is fetched over several
    /// connections, faster than 1 connection could.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_bounded_source_is_fetched_over_several_connections() {
        let dir = scratch("parallel");
        let content = content(8 << 20);
        let chunk = 16 << 10;
        let pause = Duration::from_millis(10);
        let one_connection = pause * (content.len() / chunk) as u32;
        let server = stub(content.clone(), true, move |_, rest| {
            Reply::Bytes(body(rest, chunk, pause, Tail::Whole, None))
        })
        .await;
        let dest = dir.join("file.bin");

        let started = Instant::now();
        fetch_paced(
            source(&server.url),
            target(&dest, &content),
            |_, _| {},
            quick(200),
        )
        .await
        .unwrap();

        let elapsed = started.elapsed();
        let ranges = requests(&server);
        // Every request after the first asks a span of its own.
        assert!(ranges.len() >= 3, "{ranges:?}");
        let mut offsets: Vec<usize> = ranges[1..]
            .iter()
            .map(|r| asked(r.as_deref(), content.len()).unwrap().0)
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        assert_eq!(offsets.len(), ranges.len() - 1, "{ranges:?}");
        assert!(
            elapsed < one_connection * 3 / 4,
            "{elapsed:?} against {one_connection:?} for 1 connection, {ranges:?}"
        );
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A connection far slower than the best one is replaced.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_connection_is_replaced() {
        let dir = scratch("slow");
        let content = content(8 << 20);
        let server = stub(content.clone(), true, |index, rest| {
            let (chunk, pause) = match index {
                1 => (1 << 10, Duration::from_millis(50)),
                _ => (16 << 10, Duration::from_millis(10)),
            };
            Reply::Bytes(body(rest, chunk, pause, Tail::Whole, None))
        })
        .await;
        let dest = dir.join("file.bin");

        let started = Instant::now();
        fetch_paced(
            source(&server.url),
            target(&dest, &content),
            |_, _| {},
            quick(200),
        )
        .await
        .unwrap();

        // The slow connection alone would need minutes for its span.
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(20),
            "{elapsed:?} {:?}",
            requests(&server)
        );
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A connection that stops sending is replaced by a Range from the bytes held.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stalled_connection_is_replaced() {
        let dir = scratch("stalled");
        let content = content(1 << 20);
        let half = content.len() / 2;
        let server = stub(content.clone(), true, move |index, rest| {
            let tail = if index == 0 {
                Tail::Hang(half)
            } else {
                Tail::Whole
            };
            Reply::Bytes(body(rest, 16 << 10, Duration::ZERO, tail, None))
        })
        .await;
        let dest = dir.join("file.bin");

        fetch_paced(
            source(&server.url),
            target(&dest, &content),
            |_, _| {},
            quick(200),
        )
        .await
        .unwrap();

        assert_eq!(requests(&server), [None, Some(format!("bytes={half}-"))]);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A source that accepts the connection and sends no header is asked again within 1 window.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_source_that_sends_no_header_is_asked_again() {
        let dir = scratch("no-header");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |index, rest| match index {
            0 => Reply::Silent,
            _ => fast(rest),
        })
        .await;
        let dest = dir.join("file.bin");
        let pace = quick(200);
        // A window waiting for the header, the longest back-off, and a window for the file.
        let bound = pace.window * 2 + pace.backoff_last;
        let fetched = fetch_paced(
            source(&server.url),
            target(&dest, &content),
            |_, _| {},
            pace,
        );
        tokio::time::timeout(bound, fetched)
            .await
            .expect("the pull waited for a header that never came")
            .unwrap();
        assert_eq!(requests(&server).len(), 2);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A cut body and a failed request are both followed by a new request from the bytes held.
    #[tokio::test(flavor = "multi_thread")]
    async fn errors_are_retried_from_the_bytes_held() {
        let dir = scratch("retried");
        let content = content(1 << 20);
        let third = content.len() / 3;
        let server = stub(content.clone(), true, move |index, rest| match index {
            0 => Reply::Bytes(body(rest, 16 << 10, Duration::ZERO, Tail::Cut(third), None)),
            1 => Reply::Fail(axum::http::StatusCode::SERVICE_UNAVAILABLE),
            _ => fast(rest),
        })
        .await;
        let dest = dir.join("file.bin");

        fetch_paced(
            source(&server.url),
            target(&dest, &content),
            |_, _| {},
            quick(10_000),
        )
        .await
        .unwrap();

        let ranges = requests(&server);
        assert_eq!(ranges.len(), 3, "{ranges:?}");
        assert_eq!(ranges[1], ranges[2]);
        // The bytes in flight when the body is cut may not arrive.
        let resumed_at = asked(ranges[1].as_deref(), content.len()).unwrap().0;
        assert!(resumed_at > 0 && resumed_at < content.len(), "{ranges:?}");
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A source that ignores ranges sends the whole file, which replaces a partial file.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_source_without_ranges_sends_the_whole_file() {
        let dir = scratch("no-ranges");
        let content = content(1 << 20);
        let server = stub(content.clone(), false, |_, rest| fast(rest)).await;
        let dest = dir.join("file.bin");
        std::fs::write(partial_of(&dest), &content[..1000]).unwrap();
        save_spans(&dest, content.len(), 1000);

        fetch_paced(
            source(&server.url),
            target(&dest, &content),
            |_, _| {},
            quick(200),
        )
        .await
        .unwrap();

        assert_eq!(requests(&server), [Some("bytes=1000-".to_string())]);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A partial file without its spans file is not trusted: the file starts over from its
    /// first byte.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_partial_file_without_spans_starts_over() {
        let dir = scratch("no-spans");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |_, rest| fast(rest)).await;
        let dest = dir.join("file.bin");
        let mut left = content[..content.len() / 2].to_vec();
        left[1000..9000].fill(0);
        std::fs::write(partial_of(&dest), &left).unwrap();

        fetch(source(&server.url), target(&dest, &content), |_, _| {})
            .await
            .unwrap();

        assert_eq!(requests(&server), [None]);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Once every byte is in, the pull sees the bytes hashed grow up to the whole file.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_verification_reports_the_bytes_hashed() {
        let dir = scratch("verifying");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |_, rest| fast(rest)).await;
        let dest = dir.join("file.bin");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = seen.clone();

        fetch(source(&server.url), target(&dest, &content), move |p, h| {
            record.lock().unwrap().push((p, h))
        })
        .await
        .unwrap();

        let seen = seen.lock().unwrap().clone();
        let first = seen
            .iter()
            .position(|(p, _)| *p == Phase::Verifying)
            .expect("no verifying frame");
        assert!(seen[..first].iter().all(|(p, _)| *p == Phase::Downloading));
        assert!(seen[first..].iter().all(|(p, _)| *p == Phase::Verifying));
        assert!(
            seen[first..].windows(2).all(|w| w[0].1 < w[1].1),
            "{seen:?}"
        );
        assert_eq!(
            seen.last().copied(),
            Some((Phase::Verifying, content.len() as u64))
        );
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A file that arrives damaged is fetched once more, and lands when it then matches.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_damaged_file_is_fetched_again() {
        let dir = scratch("again");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |index, mut rest| {
            if index == 0 {
                rest[1000] ^= 1;
            }
            fast(rest)
        })
        .await;
        let dest = dir.join("file.bin");

        fetch(source(&server.url), target(&dest, &content), |_, _| {})
            .await
            .unwrap();

        assert_eq!(requests(&server), [None, None]);
        assert_complete(&dest, &content);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A file that never matches its sha256 fails, and leaves nothing behind.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_that_never_matches_is_discarded() {
        let dir = scratch("damaged");
        let content = content(1 << 20);
        let server = stub(content.clone(), true, |_, rest| fast(rest)).await;
        let dest = dir.join("file.bin");
        let mut wrong = target(&dest, &content);
        wrong.check = Check::Sha256(sha(b"other"));

        assert!(fetch(source(&server.url), wrong, |_, _| {}).await.is_err());
        assert_eq!(requests(&server).len(), 2);
        assert!(!dest.exists());
        assert!(!partial_of(&dest).exists());
        assert!(!spans_of(&dest).exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A source that refuses the file fails the download at once.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_refused_file_fails_at_once() {
        let dir = scratch("refused");
        let content = content(1000);
        let server = stub(content.clone(), true, |_, _| {
            Reply::Fail(axum::http::StatusCode::NOT_FOUND)
        })
        .await;
        let dest = dir.join("file.bin");

        let err = fetch(source(&server.url), target(&dest, &content), |_, _| {})
            .await
            .unwrap_err();

        assert!(err.to_string().contains("404"), "{err}");
        assert_eq!(requests(&server).len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
