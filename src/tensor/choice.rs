//! Kernel choices made by timing, and the rule that freezes the ones that move bits.
//!
//! A switch between 2 kernels, or between 2 shapes of one kernel, is decided on the machine
//! that runs it: each candidate is timed once per device and shape, and the fastest is kept for
//! the life of the process.
//! Nothing is written to disk and nothing is read from the configuration.
//!
//! A choice between candidates that sum in different orders also chooses the bits of the result.
//! At the `reference` fidelity level such a choice follows a rule that is the same on every
//! device, so one model gives one result wherever it runs.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Whether a kernel choice that changes the order of a sum follows a rule shared by every
/// device rather than the device's timing or properties.
/// The server sets it from its fidelity level at start: on at `reference`.
static FIXED_ORDER: AtomicBool = AtomicBool::new(false);

/// Say whether a kernel choice that changes the order of a sum follows a rule shared by every
/// device.
pub fn set_fixed_order(fixed: bool) {
    FIXED_ORDER.store(fixed, Ordering::Relaxed);
}

/// Whether a kernel choice that changes the order of a sum follows a rule shared by every
/// device.
pub fn fixed_order() -> bool {
    FIXED_ORDER.load(Ordering::Relaxed)
}

/// Logs a timed kernel choice once: the kernel, the shape it serves, the device, the pick and
/// the measured times it comes from.
/// A later call with the same 4 first fields logs nothing.
/// The times are also kept for the picks file of this thread's choice being timed.
pub fn log_pick(kernel: &str, shape: &str, device: &str, pick: &str, from: &str) {
    LAST_TIMES.with(|t| *t.borrow_mut() = from.to_string());
    log_pick_once(&(kernel, shape, device, pick), || {
        [kernel, shape, device, pick, &format!("timed, {from}")].map(str::to_string)
    });
}

thread_local! {
    /// The times the last [`log_pick`] of this thread came from.
    static LAST_TIMES: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// The file the timed picks of this machine are kept in.
const PICKS_FILE: &str = "kernel-picks.json";

/// The layout of [`PICKS_FILE`] this build reads and writes.
const PICKS_FORMAT: u32 = 1;

/// The directory of [`PICKS_FILE`]: set by the server at start, none until then.
static STORE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Keeps the timed picks of this machine in the directory of the configuration file the
/// server read, or without one in the user's state directory: `$XDG_STATE_HOME/loken`, else
/// `~/.local/state/loken`, and the local data directory where the platform has no state one.
pub fn set_store(config_file: Option<&std::path::Path>) {
    let dir = match config_file.and_then(|p| p.parent()) {
        Some(d) if !d.as_os_str().is_empty() => Some(d.to_path_buf()),
        Some(_) => Some(std::path::PathBuf::from(".")),
        None => dirs::state_dir()
            .or_else(dirs::data_local_dir)
            .map(|d| d.join("loken")),
    };
    if let Some(dir) = dir {
        let _ = STORE.set(dir);
    }
}

/// The device a kept pick was timed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickDevice {
    /// The device's name.
    pub card: String,
    /// The version of its driver.
    pub driver: String,
}

impl std::fmt::Display for PickDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}, {}", self.card, self.driver)
    }
}

/// A pick written to the picks file and read back from it.
pub trait Kept: Sized {
    fn encode(&self) -> String;
    fn decode(text: &str) -> Option<Self>;
}

impl Kept for usize {
    fn encode(&self) -> String {
        self.to_string()
    }
    fn decode(text: &str) -> Option<Self> {
        text.parse().ok()
    }
}

impl Kept for i32 {
    fn encode(&self) -> String {
        self.to_string()
    }
    fn decode(text: &str) -> Option<Self> {
        text.parse().ok()
    }
}

/// The picks file.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct PicksFile {
    format: u32,
    entries: Vec<PickEntry>,
}

/// One kept pick.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct PickEntry {
    card: String,
    driver: String,
    loken_version: String,
    loken_commit: String,
    kernel: String,
    shape: String,
    pick: String,
    timings: String,
}

impl PickEntry {
    /// Whether this entry is the pick of `kernel` at `shape` on `device` by this build.
    fn is(&self, device: &PickDevice, kernel: &str, shape: &str) -> bool {
        self.card == device.card
            && self.driver == device.driver
            && self.loken_version == env!("CARGO_PKG_VERSION")
            && self.loken_commit == crate::stamp::commit()
            && self.kernel == kernel
            && self.shape == shape
    }
}

/// The picks file of each path, as this process read it.
type KeptFiles = Mutex<HashMap<std::path::PathBuf, &'static Mutex<PicksFile>>>;
static KEPT_FILES: std::sync::OnceLock<KeptFiles> = std::sync::OnceLock::new();

/// The picks file at `path`, as read once by this process.
/// A file that cannot be read, cannot be parsed or holds another format is ignored with one
/// warning, and the next write replaces it.
fn kept_file(path: &std::path::Path) -> &'static Mutex<PicksFile> {
    let mut files = KEPT_FILES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    files.entry(path.to_path_buf()).or_insert_with(|| {
        let empty = PicksFile {
            format: PICKS_FORMAT,
            entries: Vec::new(),
        };
        let file = match std::fs::read(path) {
            Ok(bytes) => match serde_json::from_slice::<PicksFile>(&bytes) {
                Ok(f) if f.format == PICKS_FORMAT => f,
                Ok(f) => {
                    tracing::warn!(
                        "kernel picks: {} holds format {}, ignored",
                        path.display(),
                        f.format
                    );
                    empty
                }
                Err(e) => {
                    tracing::warn!("kernel picks: {} unreadable, ignored: {e}", path.display());
                    empty
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => empty,
            Err(e) => {
                tracing::warn!("kernel picks: {} unread, ignored: {e}", path.display());
                empty
            }
        };
        Box::leak(Box::new(Mutex::new(file)))
    })
}

/// Writes `file` to `path` atomically: a file of the same directory, then a rename.
fn write_kept(path: &std::path::Path, file: &PicksFile) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let part = path.with_extension(format!("json.{}", std::process::id()));
    std::fs::write(&part, serde_json::to_vec_pretty(file)?)?;
    std::fs::rename(&part, path)
}

/// The pick of `key` in `table`, read back from the picks file of `dir` when it holds one, or
/// timed now by `measure` and written there.
/// `place` names the kernel, the device and the shape in the file.
/// A different card, driver or loken version is a different entry.
/// At the `reference` level, and without a directory, the file is neither read nor written.
pub fn kept_or_measure<K: Eq + Hash + Clone, V: Clone + Kept>(
    table: &Remembered<K, V>,
    key: &K,
    dir: Option<&std::path::Path>,
    (kind, device, shape): (&str, &PickDevice, &str),
    measure: impl FnOnce() -> Option<V>,
) -> Option<V> {
    let path = dir.filter(|_| !fixed_order()).map(|d| d.join(PICKS_FILE));
    table.get_or_measure(key, || {
        let Some(path) = path else {
            return measure();
        };
        let kept = kept_file(&path);
        let found = kept
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .iter()
            .find(|e| e.is(device, kind, shape))
            .and_then(|e| V::decode(&e.pick));
        if let Some(v) = found {
            let name = device.to_string();
            log_pick_once(&(kind, shape, name.as_str(), v.encode()), || {
                [
                    kind.to_string(),
                    shape.to_string(),
                    name.clone(),
                    v.encode(),
                    format!("read back from {}", path.display()),
                ]
            });
            return Some(v);
        }
        LAST_TIMES.with(|t| t.borrow_mut().clear());
        let v = measure()?;
        let mut held = kept.lock().unwrap_or_else(|e| e.into_inner());
        held.entries.retain(|e| !e.is(device, kind, shape));
        held.entries.push(PickEntry {
            card: device.card.clone(),
            driver: device.driver.clone(),
            loken_version: env!("CARGO_PKG_VERSION").to_string(),
            loken_commit: crate::stamp::commit().to_string(),
            kernel: kind.to_string(),
            shape: shape.to_string(),
            pick: v.encode(),
            timings: LAST_TIMES.with(|t| t.borrow().clone()),
        });
        if let Err(e) = write_kept(&path, &held) {
            tracing::warn!("kernel picks: {} not written: {e}", path.display());
        }
        Some(v)
    })
}

/// [`kept_or_measure`] in the picks file of the directory the server set.
pub fn kept<K: Eq + Hash + Clone, V: Clone + Kept>(
    table: &Remembered<K, V>,
    key: &K,
    place: (&str, &PickDevice, &str),
    measure: impl FnOnce() -> Option<V>,
) -> Option<V> {
    kept_or_measure(table, key, STORE.get().map(|p| p.as_path()), place, measure)
}

/// [`log_pick`] keyed by `key`: `fields` gives the 5 fields on the first call with that key
/// only, so a call on a hot path pays a hash and an uncontended lock.
pub fn log_pick_once<K: Hash>(key: &K, fields: impl FnOnce() -> [String; 5]) {
    static LOGGED: std::sync::OnceLock<Mutex<std::collections::HashSet<u64>>> =
        std::sync::OnceLock::new();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut h);
    let fresh = LOGGED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(std::hash::Hasher::finish(&h));
    if fresh {
        let [kernel, shape, device, pick, from] = fields();
        tracing::info!("kernel pick: {kernel} {shape} on {device}: {pick} ({from})");
    }
}

/// Choices measured once per key and kept for the process.
/// One measurement runs at a time, so 2 threads never time beside each other.
pub struct Remembered<K, V> {
    chosen: Mutex<HashMap<K, V>>,
    measuring: Mutex<()>,
}

impl<K: Eq + Hash + Clone, V: Clone> Default for Remembered<K, V> {
    fn default() -> Self {
        Self {
            chosen: Mutex::new(HashMap::new()),
            measuring: Mutex::new(()),
        }
    }
}

impl<K: Eq + Hash + Clone, V: Clone> Remembered<K, V> {
    /// The choice kept for `key`, if one was measured.
    pub fn get(&self, key: &K) -> Option<V> {
        self.chosen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    }

    /// The choice kept for `key`, or the one `measure` gives now, kept when it gives one.
    /// `None` keeps nothing, so a later call measures again.
    pub fn get_or_measure(&self, key: &K, measure: impl FnOnce() -> Option<V>) -> Option<V> {
        if let Some(v) = self.get(key) {
            return Some(v);
        }
        let _one = self.measuring.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = self.get(key) {
            return Some(v);
        }
        let v = measure()?;
        self.chosen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.clone(), v.clone());
        Some(v)
    }
}

/// The median of `v` and the median of its distances to that median.
fn median_and_spread(v: &[f64]) -> (f64, f64) {
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let h = v.len() / 2;
        if v.len() % 2 == 1 {
            v[h]
        } else {
            (v[h - 1] + v[h]) / 2.0
        }
    };
    let m = median(&mut v.to_vec());
    let s = median(&mut v.iter().map(|x| (x - m).abs()).collect());
    (m, s)
}

/// The median times of some runs, in microseconds, with their standard errors.
pub struct Timings {
    pub median: Vec<f64>,
    /// The median distance of a run's times to its median: the spread of a single call.
    pub spread: Vec<f64>,
    pub error: Vec<f64>,
    /// The spread of an empty wait on the device: what the host clock resolves.
    pub floor: f64,
    pub rounds: usize,
}

impl Timings {
    /// The standard error of the difference between runs `a` and `b`.
    fn gap_error(&self, a: usize, b: usize) -> f64 {
        (self.error[a].powi(2) + self.error[b].powi(2)).sqrt()
    }

    /// Whether run `a` is slower than run `b` by twice the standard error of their difference.
    pub fn slower(&self, a: usize, b: usize) -> bool {
        self.median[a] - self.median[b] > 2.0 * self.gap_error(a, b)
    }

    /// Whether `a` and `b` are told apart, or tied: their difference is known to within the
    /// spread of a single call of either, or to within what the host clock resolves.
    pub fn settled(&self, a: usize, b: usize) -> bool {
        let known = 2.0 * self.gap_error(a, b);
        self.slower(a, b)
            || self.slower(b, a)
            || known <= self.spread[a].min(self.spread[b])
            || self.gap_error(a, b) <= self.floor
    }
}

/// The timings of `runs`, taken until `done` holds.
///
/// A round calls each run `2 * burst` times in a row and times the last `burst` calls, then
/// times an empty wait on the device.
/// The first calls leave the device as the run's own earlier calls do.
/// `prepare` runs before each call, untimed, and `sync` waits for it.
/// A time spans a call and the wait for it.
/// From the third round on, each median gets a standard error from its spread, and `done`
/// decides whether the rounds stop.
pub fn timings<E>(
    runs: &[Box<dyn Fn() -> Result<(), E> + '_>],
    burst: usize,
    prepare: impl Fn() -> Result<(), E>,
    sync: impl Fn() -> Result<(), E>,
    done: impl Fn(&Timings) -> bool,
) -> Result<Timings, E> {
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); runs.len()];
    let mut waits = Vec::new();
    sync()?;
    loop {
        for (run, s) in runs.iter().zip(samples.iter_mut()) {
            for call in 0..2 * burst {
                prepare()?;
                sync()?;
                let at = Instant::now();
                run()?;
                sync()?;
                if call >= burst {
                    s.push(at.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        let at = Instant::now();
        sync()?;
        waits.push(at.elapsed().as_secs_f64() * 1e6);
        let rounds = waits.len();
        if rounds < 3 {
            continue;
        }
        let t = summary(&samples, median_and_spread(&waits).1, rounds);
        if done(&t) {
            return Ok(t);
        }
    }
}

/// The timings of `runs` that time themselves, in seconds, taken until `done` holds.
///
/// A round calls each run twice and keeps the time the second call reports.
/// The first call leaves the device as the run's own earlier calls do.
/// From the third round on, `done` decides whether the rounds stop.
pub fn self_timed<E>(
    runs: &[Box<dyn Fn() -> Result<f64, E> + '_>],
    done: impl Fn(&Timings) -> bool,
) -> Result<Timings, E> {
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); runs.len()];
    let mut rounds = 0;
    loop {
        for (run, s) in runs.iter().zip(samples.iter_mut()) {
            run()?;
            s.push(run()? * 1e6);
        }
        rounds += 1;
        if rounds < 3 {
            continue;
        }
        let t = summary(&samples, 0.0, rounds);
        if done(&t) {
            return Ok(t);
        }
    }
}

/// The medians, spreads and standard errors of `samples`, one list a run, after `rounds`.
fn summary(samples: &[Vec<f64>], floor: f64, rounds: usize) -> Timings {
    // A median's standard error over its median distance, for normal draws, times the root of
    // the sample count.
    const MEDIAN_ERROR: f64 = 1.4826 * 1.2533;
    let stats: Vec<(f64, f64)> = samples.iter().map(|s| median_and_spread(s)).collect();
    Timings {
        median: stats.iter().map(|s| s.0).collect(),
        spread: stats.iter().map(|s| s.1).collect(),
        error: stats
            .iter()
            .zip(samples)
            .map(|(st, s)| MEDIAN_ERROR * st.1 / (s.len().max(1) as f64).sqrt())
            .collect(),
        floor,
        rounds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Run<'a> = Box<dyn Fn() -> Result<(), ()> + 'a>;

    /// Spins for `us` microseconds.
    fn spin(us: f64) -> Result<(), ()> {
        let at = Instant::now();
        while at.elapsed().as_secs_f64() * 1e6 < us {}
        Ok(())
    }

    #[test]
    fn timings_tell_a_slower_run_apart() {
        let runs: Vec<Run> = vec![Box::new(|| spin(600.0)), Box::new(|| spin(200.0))];
        let t = timings(&runs, 1, || Ok(()), || Ok(()), |t| t.settled(0, 1)).unwrap();
        assert!(t.slower(0, 1));
        assert!(!t.slower(1, 0));
        assert!(t.rounds >= 3);
    }

    #[test]
    fn timings_of_equal_runs_end_tied() {
        let runs: Vec<Run> = vec![Box::new(|| spin(50.0)), Box::new(|| spin(50.0))];
        let t = timings(&runs, 1, || Ok(()), || Ok(()), |t| t.settled(0, 1)).unwrap();
        assert!(t.rounds >= 3);
    }

    #[test]
    fn the_preparation_is_not_timed() {
        let runs: Vec<Run> = vec![Box::new(|| spin(100.0)), Box::new(|| spin(100.0))];
        let t = timings(&runs, 1, || spin(2000.0), || Ok(()), |t| t.settled(0, 1)).unwrap();
        assert!(t.median.iter().all(|m| *m < 1000.0));
    }

    #[test]
    fn self_timed_runs_tell_a_slower_run_apart() {
        let runs: Vec<Box<dyn Fn() -> Result<f64, ()>>> =
            vec![Box::new(|| Ok(3e-4)), Box::new(|| Ok(1e-4))];
        let t = self_timed(&runs, |t| t.settled(0, 1)).unwrap();
        assert!(t.slower(0, 1));
        assert_eq!(t.rounds, 3);
    }

    #[test]
    fn a_second_process_reads_the_pick_back_from_the_file() {
        let dir = crate::test_dir("loken-picks-test");
        let card = |name: &str| PickDevice {
            card: name.into(),
            driver: "driver 1".into(),
        };
        let a = card("card A");
        let timed = std::cell::Cell::new(0);
        let measure = || {
            timed.set(timed.get() + 1);
            log_pick(
                "kernel",
                "(4096, 4096)",
                "card A",
                "16",
                "medians [1.0, 2.0] us",
            );
            Some(16usize)
        };
        // The first process times the pick and writes it.
        let first: Remembered<u32, usize> = Remembered::default();
        let place = ("kernel", &a, "(4096, 4096)");
        assert_eq!(
            kept_or_measure(&first, &1, Some(&dir), place, measure),
            Some(16)
        );
        let file: PicksFile =
            serde_json::from_slice(&std::fs::read(dir.join(PICKS_FILE)).unwrap()).unwrap();
        assert_eq!(file.format, PICKS_FORMAT);
        assert_eq!(file.entries.len(), 1);
        assert_eq!(file.entries[0].pick, "16");
        assert_eq!(file.entries[0].timings, "medians [1.0, 2.0] us");
        // The second process starts with an empty table and a fresh read of the file.
        KEPT_FILES
            .get_or_init(Default::default)
            .lock()
            .unwrap()
            .remove(&dir.join(PICKS_FILE));
        let second: Remembered<u32, usize> = Remembered::default();
        let got = kept_or_measure(&second, &1, Some(&dir), place, || Some(99usize));
        assert_eq!(got, Some(16));
        assert_eq!(timed.get(), 1);
        // Another card is another entry: it is timed.
        let b = card("card B");
        let third: Remembered<u32, usize> = Remembered::default();
        let other = ("kernel", &b, "(4096, 4096)");
        assert_eq!(
            kept_or_measure(&third, &1, Some(&dir), other, || Some(8usize)),
            Some(8)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_unreadable_or_unknown_picks_file_is_ignored() {
        let device = PickDevice {
            card: "card".into(),
            driver: "driver".into(),
        };
        for (name, text) in [
            ("loken-picks-bad", "not json".to_string()),
            (
                "loken-picks-format",
                format!("{{\"format\": {}, \"entries\": []}}", PICKS_FORMAT + 1),
            ),
        ] {
            let dir = crate::test_dir(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(PICKS_FILE), text).unwrap();
            let table: Remembered<u32, usize> = Remembered::default();
            let place = ("kernel", &device, "shape");
            assert_eq!(
                kept_or_measure(&table, &1, Some(&dir), place, || Some(4usize)),
                Some(4)
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn a_choice_is_measured_once_and_kept() {
        let kept: Remembered<u32, u32> = Remembered::default();
        assert_eq!(kept.get_or_measure(&1, || None), None);
        assert_eq!(kept.get_or_measure(&1, || Some(7)), Some(7));
        assert_eq!(kept.get_or_measure(&1, || Some(9)), Some(7));
        assert_eq!(kept.get(&2), None);
    }
}
