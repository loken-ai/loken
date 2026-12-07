//! The memory of the host a process may take: what the machine has available, what the
//! cgroups of the process leave it, and the headroom kept for the bursts of its work.

use tracing::info;

/// Available host RAM in bytes via sysinfo's `MemAvailable` reading.
/// `MemAvailable` (`/proc/meminfo`) already excludes pages held by
/// other processes and currently-loaded models, so the value reflects
/// what a fresh allocation can realistically claim without forcing
/// swap. Mirrors the two-step pattern used in
/// `distributed::device_manager::available_memory_for_model`.
pub fn available_host_ram_bytes() -> u64 {
    use sysinfo::System;
    let mut sys = System::new();
    sys.refresh_memory();
    let host = sys.available_memory();
    room_under_cap(host, memory_cap().map(|c| c.room))
}

/// What a process may take of `host` available bytes when its cgroups leave it `room`.
/// Under a cap (a container, a systemd unit) the process dies at the cap, not at the host's
/// memory.
/// The smaller figure wins.
fn room_under_cap(host: u64, room: Option<u64>) -> u64 {
    room.map_or(host, |room| host.min(room))
}

/// The memory limits on this process, read from the levels of its cgroups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemoryCap {
    /// The least room any level leaves: its limit less what the level holds.
    room: u64,
}

/// One level of a cgroup hierarchy that sets a memory limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CapLevel {
    limit: u64,
    /// Bytes the level holds that the kernel does not give back under pressure.
    held: u64,
}

/// The memory limits on this process, from `/proc/self/cgroup` and the files under
/// `/sys/fs/cgroup`.
/// `None` when no level sets a limit.
fn memory_cap() -> Option<MemoryCap> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    memory_cap_in(&own, std::path::Path::new("/sys/fs/cgroup"))
}

/// The memory limits on a process whose `/proc/<pid>/cgroup` reads `proc_cgroup`, with the
/// cgroup file systems mounted at `root`.
///
/// Every level from the process's own cgroup up to the root is read.
/// The unified hierarchy (v2) and the memory controller of v1 are both read.
/// The least room wins.
/// Swap is never counted as room.
fn memory_cap_in(proc_cgroup: &str, root: &std::path::Path) -> Option<MemoryCap> {
    let mut levels = Vec::new();
    if let Some(path) = cgroup_path(proc_cgroup) {
        levels.extend(cap_levels(root, path, &V2));
    }
    if let Some(path) = v1_memory_path(proc_cgroup) {
        levels.extend(cap_levels(&root.join("memory"), path, &V1));
    }
    let room = levels
        .iter()
        .map(|l| l.limit.saturating_sub(l.held))
        .min()?;
    Some(MemoryCap { room })
}

/// The file names of one cgroup hierarchy's memory controller.
struct CapFiles {
    /// The limit, `max` for none.
    limit: &'static str,
    /// The bytes the level holds, page cache included.
    usage: &'static str,
    /// The `memory.stat` keys of the page cache the kernel gives back under pressure.
    reclaimable: [&'static str; 2],
}

/// The unified hierarchy (v2).
const V2: CapFiles = CapFiles {
    limit: "memory.max",
    usage: "memory.current",
    reclaimable: ["active_file", "inactive_file"],
};

/// The memory controller of v1: its `total_` keys count the levels below.
const V1: CapFiles = CapFiles {
    limit: "memory.limit_in_bytes",
    usage: "memory.usage_in_bytes",
    reclaimable: ["total_active_file", "total_inactive_file"],
};

/// The levels that set a limit, from the cgroup `path` under `root` up to `root` itself.
///
/// A level holds its usage less its file pages on the active and inactive lists.
/// Locked pages, shared memory and kernel memory stay counted.
fn cap_levels(root: &std::path::Path, path: &str, files: &CapFiles) -> Vec<CapLevel> {
    let read = |dir: &std::path::Path, name: &str| std::fs::read_to_string(dir.join(name)).ok();
    let mut dir = root.join(path.trim_start_matches('/'));
    let mut levels = Vec::new();
    loop {
        if let Some(limit) = read(&dir, files.limit).and_then(|s| parse_limit(&s)) {
            let usage = read(&dir, files.usage).and_then(|s| parse_limit(&s));
            let stat = read(&dir, "memory.stat").unwrap_or_default();
            let cache: u64 = files
                .reclaimable
                .iter()
                .filter_map(|key| stat_value(&stat, key))
                .sum();
            let held = match usage {
                Some(usage) => usage.saturating_sub(cache),
                None => stat_value(&stat, "anon").unwrap_or(0),
            };
            levels.push(CapLevel { limit, held });
        }
        if dir == root || !dir.starts_with(root) || !dir.pop() {
            return levels;
        }
    }
}

/// The anonymous memory this process holds now, from `/proc/self/status`.
/// `None` where the system does not say.
#[cfg(feature = "gpu")]
pub fn process_anon_bytes() -> Option<u64> {
    rss_anon_bytes(&std::fs::read_to_string("/proc/self/status").ok()?)
}

/// The `RssAnon` line of a `/proc/<pid>/status`, in bytes.
#[cfg(any(feature = "gpu", test))]
fn rss_anon_bytes(status: &str) -> Option<u64> {
    status_bytes(status, "RssAnon:")
}

/// The cgroup path of a process in the unified hierarchy, from `/proc/<pid>/cgroup`.
fn cgroup_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|l| l.strip_prefix("0::"))
}

/// The cgroup path of a process in the v1 memory controller, from `/proc/<pid>/cgroup`.
fn v1_memory_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|l| {
        let mut fields = l.splitn(3, ':');
        let (_, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
        controllers
            .split(',')
            .any(|c| c == "memory")
            .then_some(path)
    })
}

/// A limit or usage file's value: bytes, `None` for `max` (no limit).
fn parse_limit(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// The value of the line `key` of a `memory.stat`.
fn stat_value(stat: &str, key: &str) -> Option<u64> {
    stat.lines().find_map(|l| {
        let (name, value) = l.split_once(' ')?;
        (name == key).then(|| value.trim().parse().ok()).flatten()
    })
}

/// Host memory kept back from every CPU spill and every host fallback.
///
/// It is the page cache in active use, which `MemAvailable` counts as memory it may reclaim, and
/// the largest burst the process was seen to take.
/// The work a forward does on the host is priced by the planner beside the weights.
pub fn host_ram_safety_headroom_bytes() -> u64 {
    let (active, burst) = host_headroom_terms();
    active.saturating_add(burst)
}

/// The two terms of [`host_ram_safety_headroom_bytes`]: the page cache in active use, and the
/// largest burst seen.
fn host_headroom_terms() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    (
        active_file_bytes().max(observed_mapped_active(&MAPPED_ACTIVE, &status, &meminfo)),
        observed_burst(&BURST, &status),
    )
}

/// The most file pages this process was seen to map while the host kept that many active,
/// since the last unload.
///
/// A page stays charged to the cgroup that read it first.
/// The weights a host layer reads at every token may have been read by another process, so its
/// own cgroup does not count them.
/// The most seen is kept: pages pushed out of the cache no longer count, and their room is still
/// the weights'.
static MAPPED_ACTIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The file pages this process maps, at most the host's active ones, and the most `seen` holds.
fn observed_mapped_active(seen: &std::sync::atomic::AtomicU64, status: &str, meminfo: &str) -> u64 {
    let now = match (
        status_bytes(status, "RssFile:"),
        status_bytes(meminfo, "Active(file):"),
    ) {
        (Some(mapped), Some(active)) => mapped.min(active),
        _ => 0,
    };
    seen.fetch_max(now, std::sync::atomic::Ordering::Relaxed)
        .max(now)
}

/// The page cache in active use where this process is charged: the active file pages of its
/// memory cgroup, else of the whole host.
/// A page read once, as a weight uploaded to a card, stays on the inactive list.
/// A page read again, as a weight a host layer reads at every token, moves to the active one.
fn active_file_bytes() -> u64 {
    let root = std::path::Path::new("/sys/fs/cgroup");
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let read = |dir: std::path::PathBuf, key: &str| {
        std::fs::read_to_string(dir.join("memory.stat"))
            .ok()
            .and_then(|stat| stat_value(&stat, key))
    };
    let v2 = cgroup_path(&own)
        .filter(|p| *p != "/")
        .and_then(|p| read(root.join(p.trim_start_matches('/')), "active_file"));
    let v1 = || {
        v1_memory_path(&own).filter(|p| *p != "/").and_then(|p| {
            read(
                root.join("memory").join(p.trim_start_matches('/')),
                "total_active_file",
            )
        })
    };
    v2.or_else(v1).unwrap_or_else(|| {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| status_bytes(&m, "Active(file):"))
            .unwrap_or(0)
    })
}

/// Logs the host headroom and the terms it comes from, for a record to read.
pub fn log_host_headroom() {
    let (active, burst) = host_headroom_terms();
    info!(
        "derived: host headroom = {:.2} GB (from the page cache in active use {:.2} GB and the largest burst {:.2} GB)",
        (active + burst) as f64 / 1e9,
        active as f64 / 1e9,
        burst as f64 / 1e9
    );
}

/// The memory kept free for a burst: the largest burst the process was seen to take.
/// The kept expert tier leaves the same.
pub fn host_burst_headroom_bytes() -> u64 {
    observed_burst(
        &BURST,
        &std::fs::read_to_string("/proc/self/status").unwrap_or_default(),
    )
}

/// The largest burst seen since the last unload: the peak resident set above the resident set at
/// the end of a unit of work, kept across units.
static BURST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The largest burst `seen` holds, the peak since the last rebase above the set held now
/// included.
fn observed_burst(seen: &std::sync::atomic::AtomicU64, status: &str) -> u64 {
    let now = match (
        status_bytes(status, "VmHWM:"),
        status_bytes(status, "VmRSS:"),
    ) {
        (Some(peak), Some(rss)) => peak.saturating_sub(rss),
        _ => 0,
    };
    seen.fetch_max(now, std::sync::atomic::Ordering::Relaxed)
        .max(now)
}

/// Ends a unit of work: its burst is kept.
pub fn note_burst() {
    observed_burst(
        &BURST,
        &std::fs::read_to_string("/proc/self/status").unwrap_or_default(),
    );
}

/// Forgets the bursts seen, after a model was let go: the room kept for them is free again.
/// The next unit of work measures the burst of the models still loaded.
pub fn forget_bursts() {
    BURST.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Starts the peak again from the set held now, after memory was let go for good: an unloaded
/// model is no burst.
pub fn rebase_peak() {
    // Writing 5 to `clear_refs` resets the peak resident set of the process to its current one.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// The mapped pages in active use start again from the pages mapped now, after a model was let
/// go: its weights no longer need their room.
pub fn forget_mapped_weights() {
    MAPPED_ACTIVE.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// The value of line `key` of a `/proc/<pid>/status`, given in kB, in bytes.
fn status_bytes(status: &str, key: &str) -> Option<u64> {
    status
        .lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

/// What a component may take on the host right now without pushing the machine into
/// swap: the available RAM less the safety headroom. Every CPU fallback is admitted
/// against this, the same figure the hetero planner budgets its CPU segment with.
pub fn host_spill_budget_bytes() -> u64 {
    available_host_ram_bytes().saturating_sub(host_ram_safety_headroom_bytes())
}

#[cfg(test)]
mod memory_cap_tests {
    use super::*;

    #[test]
    fn the_cap_is_read_from_the_cgroup_files() {
        let own = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/x.service\n";
        assert_eq!(
            cgroup_path(own),
            Some("/user.slice/user-1000.slice/user@1000.service/app.slice/x.service")
        );
        assert_eq!(cgroup_path("12:cpu:/a\n"), None);
        assert_eq!(parse_limit("60129542144\n"), Some(60129542144));
        assert_eq!(parse_limit("max\n"), None);
        let stat = "anon 7340032\nfile 1048576\nkernel 4096\n";
        assert_eq!(stat_value(stat, "anon"), Some(7340032));
        assert_eq!(stat_value(stat, "file"), Some(1048576));
        assert_eq!(stat_value("file_mapped 1\n", "file"), None);
        assert_eq!(
            v1_memory_path("5:cpu,cpuacct:/a\n4:memory:/user.slice/x.scope\n"),
            Some("/user.slice/x.scope")
        );
        assert_eq!(v1_memory_path("0::/a\n"), None);
    }

    /// A cgroup tree written under the test's own directory.
    struct Tree(std::path::PathBuf);

    impl Tree {
        fn new(tag: &str) -> Self {
            let dir = crate::test_dir(&format!(
                "loken-cgroup-{tag}-{:?}",
                std::thread::current().id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Tree(dir)
        }

        /// Writes the files of the level `path` below the root.
        fn level(&self, path: &str, files: &[(&str, String)]) {
            let dir = self.0.join(path);
            std::fs::create_dir_all(&dir).unwrap();
            for (name, text) in files {
                std::fs::write(dir.join(name), text).unwrap();
            }
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const GB: u64 = 1 << 30;

    /// The scope of the incident: a 50 GB limit under a parent with no limit.
    /// The level holds 47 GB, 44 GB of it locked images, and 2 GB of page cache.
    #[test]
    fn a_scope_limit_counts_locked_pages_and_leaves_out_the_page_cache() {
        let tree = Tree::new("scope");
        let stat = format!(
            "anon {}\nfile {}\nactive_file {}\ninactive_file {}\nunevictable {}\n",
            3 * GB,
            46 * GB,
            GB,
            GB,
            44 * GB
        );
        tree.level("user.slice", &[("memory.max", "max\n".to_string())]);
        tree.level(
            "user.slice/run-x.scope",
            &[
                ("memory.max", format!("{}\n", 50 * GB)),
                ("memory.current", format!("{}\n", 49 * GB)),
                ("memory.stat", stat),
            ],
        );
        let cap = memory_cap_in("0::/user.slice/run-x.scope\n", &tree.0).unwrap();
        assert_eq!(cap.room, 3 * GB);
        // The host's 15 GB available are more than the scope allows.
        assert_eq!(room_under_cap(15 * GB, Some(cap.room)), 3 * GB);
    }

    /// A parent with a tighter room than the process's own level wins.
    #[test]
    fn a_tighter_parent_wins() {
        let tree = Tree::new("parent");
        tree.level(
            "a",
            &[
                ("memory.max", format!("{}\n", 40 * GB)),
                ("memory.current", format!("{}\n", 30 * GB)),
            ],
        );
        tree.level(
            "a/b",
            &[
                ("memory.max", format!("{}\n", 50 * GB)),
                ("memory.current", format!("{}\n", 5 * GB)),
            ],
        );
        let cap = memory_cap_in("0::/a/b\n", &tree.0).unwrap();
        assert_eq!(cap, MemoryCap { room: 10 * GB });
        // A level holding more than its limit leaves no room, and no underflow.
        tree.level("a", &[("memory.current", format!("{}\n", 41 * GB))]);
        let cap = memory_cap_in("0::/a/b\n", &tree.0).unwrap();
        assert_eq!(cap.room, 0);
    }

    /// No level with a limit leaves the host's figure.
    #[test]
    fn no_limit_leaves_the_host_figure() {
        let tree = Tree::new("nolimit");
        tree.level("a", &[("memory.max", "max\n".to_string())]);
        tree.level("a/b", &[("memory.max", "max\n".to_string())]);
        assert_eq!(memory_cap_in("0::/a/b\n", &tree.0), None);
        assert_eq!(room_under_cap(15 * GB, None), 15 * GB);
    }

    /// The memory controller of v1 is read from its own tree.
    #[test]
    fn a_v1_limit_is_read() {
        let tree = Tree::new("v1");
        tree.level(
            "memory/docker/c1",
            &[
                ("memory.limit_in_bytes", format!("{}\n", 8 * GB)),
                ("memory.usage_in_bytes", format!("{}\n", 6 * GB)),
                (
                    "memory.stat",
                    format!("total_active_file {}\ntotal_inactive_file {}\n", GB, GB),
                ),
            ],
        );
        tree.level(
            "memory",
            &[("memory.limit_in_bytes", "9223372036854771712\n".to_string())],
        );
        let cap = memory_cap_in("4:memory:/docker/c1\n", &tree.0).unwrap();
        assert_eq!(cap, MemoryCap { room: 4 * GB });
    }

    /// The anonymous memory of a process is read from its status file, in bytes.
    #[test]
    fn the_anonymous_memory_is_read_from_the_status_file() {
        let status = "Name:\tlokend\nRssAnon:\t   61536 kB\nRssFile:\t  1024 kB\n";
        assert_eq!(rss_anon_bytes(status), Some(61536 * 1024));
        assert_eq!(rss_anon_bytes("Name:\tx\n"), None);
    }

    /// The burst is the peak resident set above the one held now, and the largest one seen is
    /// kept.
    #[test]
    fn the_largest_burst_seen_is_kept() {
        let status = |peak: u64, rss: u64| format!("VmHWM:\t{peak} kB\nVmRSS:\t{rss} kB\n");
        let seen = std::sync::atomic::AtomicU64::new(0);
        let first = observed_burst(&seen, &status(3000, 1000));
        assert_eq!(first, 2000 * 1024);
        assert_eq!(observed_burst(&seen, &status(1000, 1000)), first);
        assert_eq!(
            status_bytes("Active(file):\t  8 kB\n", "Active(file):"),
            Some(8 * 1024)
        );
    }

    /// The file pages the process maps count at most as many as the host keeps active, and the
    /// most seen is kept once pages leave the cache.
    #[test]
    fn the_most_mapped_active_file_seen_is_kept() {
        let status = |mapped: u64| format!("RssFile:\t{mapped} kB\n");
        let meminfo = |active: u64| format!("Active(file):\t{active} kB\n");
        let seen = std::sync::atomic::AtomicU64::new(0);
        let first = observed_mapped_active(&seen, &status(5000), &meminfo(3000));
        assert_eq!(first, 3000 * 1024);
        assert_eq!(
            observed_mapped_active(&seen, &status(10), &meminfo(3000)),
            first
        );
        assert_eq!(
            observed_mapped_active(&seen, &status(5000), &meminfo(10)),
            first
        );
    }

    /// The host's figure and the cap's room: the smaller one wins.
    #[test]
    fn the_smaller_of_the_host_and_the_cap_wins() {
        // A cap leaving 724 MiB on a host with 50 GiB available.
        assert_eq!(room_under_cap(50 << 30, Some(724 << 20)), 724 << 20);
        // A cap looser than the host leaves the host's figure.
        assert_eq!(room_under_cap(2 << 30, Some(15 << 30)), 2 << 30);
        assert_eq!(room_under_cap(2 << 30, None), 2 << 30);
    }
}
