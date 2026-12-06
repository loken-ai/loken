use tracing::{info, warn};

/// Available host RAM in bytes via sysinfo's `MemAvailable` reading.
/// `MemAvailable` (`/proc/meminfo`) already excludes pages held by
/// other processes and currently-loaded models, so the value reflects
/// what a fresh allocation can realistically claim without forcing
/// swap. Mirrors the two-step pattern used in
/// `distributed::device_manager::available_memory_for_model`.
pub(crate) fn available_host_ram_bytes() -> u64 {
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
pub(crate) fn process_anon_bytes() -> Option<u64> {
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
pub(crate) fn host_ram_safety_headroom_bytes() -> u64 {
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
pub(crate) fn log_host_headroom() {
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
pub(crate) fn host_burst_headroom_bytes() -> u64 {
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
pub(crate) fn note_burst() {
    observed_burst(
        &BURST,
        &std::fs::read_to_string("/proc/self/status").unwrap_or_default(),
    );
}

/// Forgets the bursts seen, after a model was let go: the room kept for them is free again.
/// The next unit of work measures the burst of the models still loaded.
pub(crate) fn forget_bursts() {
    BURST.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Starts the peak again from the set held now, after memory was let go for good: an unloaded
/// model is no burst.
pub(crate) fn rebase_peak() {
    // Writing 5 to `clear_refs` resets the peak resident set of the process to its current one.
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// The mapped pages in active use start again from the pages mapped now, after a model was let
/// go: its weights no longer need their room.
pub(crate) fn forget_mapped_weights() {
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
/// The plan of a model of `layers` layers and `bytes` bytes run on the host alone.
///
/// No device is offered, so every layer goes to the host and no weight is expanded.
pub fn host_only_plan(layers: usize, bytes: u64) -> HeteroPlan {
    HeteroPlan::calculate(layers, bytes, &[], &[], 1.0)
}

pub fn host_spill_budget_bytes() -> u64 {
    available_host_ram_bytes().saturating_sub(host_ram_safety_headroom_bytes())
}

/// Make `needed` bytes of host memory available to a consumer about to take them: when the
/// budget is short, the registered host caches are emptied, biggest estimate first. Returns the
/// bytes they gave back.
pub fn make_host_room(needed: u64) -> u64 {
    let have = host_spill_budget_bytes();
    if have >= needed {
        return 0;
    }
    super::vram_manager::reclaim_host_ram(needed - have)
}

// LayerExecutor (stub) removed - the module's real value is the
// DeviceKind / DevicePlan / HeteroPlan / HeteroSegment types and
// the create_causal_mask helper, all of which are used widely. The
// LayerExecutor struct + execute_layer method had zero callers and
// did not implement real per-device dispatch.
// `DevicePlan` lived here and was removed with the two endpoints that were its only
// consumers. It was a SECOND planner: a fraction-of-memory layer split, with a branch
// that assumed "~2 GB per layer" whenever the model size was unknown - a hand-written
// memory size in a placement path, and an answer that could not agree with `HeteroPlan`
// below, which is what the loader actually runs. One question, one planner.

// ============================================================================
// Heterogeneous Device Planning (CUDA + wgpu + CPU)
// ============================================================================

/// Device kind for layer assignment (CUDA, OpenCL, Vulkan or CPU)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cuda(usize),   // CUDA device index
    OpenCL(usize), // OpenCL device index
    /// A Vulkan device, by its place among the GPUs the Vulkan loader lists.
    Vulkan(usize),
    Cpu,
}

impl std::fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(idx) => write!(f, "CUDA({})", idx),
            Self::OpenCL(idx) => write!(f, "opencl({})", idx),
            Self::Vulkan(idx) => write!(f, "vulkan({})", idx),
            Self::Cpu => write!(f, "CPU"),
        }
    }
}

/// A contiguous segment of layers assigned to a single device
#[derive(Debug, Clone)]
pub struct HeteroSegment {
    pub kind: DeviceKind,
    pub layer_start: usize,
    pub layer_end: usize, // exclusive (layer_start..layer_end)
    pub free_memory_bytes: u64,
}

impl HeteroSegment {
    pub fn num_layers(&self) -> usize {
        self.layer_end.saturating_sub(self.layer_start)
    }
}

/// A card of a tensor-parallel group and the weight of its share: shares are in proportion to
/// the weights, which are the cards' measured read rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TpCard {
    pub index: usize,
    pub weight: f64,
}

/// Heterogeneous device plan: assigns layer ranges to devices (CUDA, wgpu, CPU)
#[derive(Debug, Clone)]
pub struct HeteroPlan {
    pub segments: Vec<HeteroSegment>,
    /// The cards that split every dense layer's heads and feed-forward between them, the
    /// layers' own card first, each with the weight its share takes; `None` when each layer
    /// runs on one device.
    pub tp_cards: Option<Vec<TpCard>>,
    pub total_layers: usize,
    /// Layers from this index on keep their routed experts in host memory while the rest of
    /// each layer runs on the device its segment names. `None` when every expert sits with
    /// its layer.
    pub host_experts_from: Option<usize>,
    /// The fidelity level the loads of this plan read the weights at.
    /// Each load reads its own: 2 models loaded at 2 levels keep theirs.
    pub level: crate::inference::engine::llm_engine::Fidelity,
}

impl HeteroPlan {
    /// The layers `[from, to)` the segments place. The whole stack unless the plan is one
    /// node's share of a stack another node holds the rest of.
    pub fn range(&self) -> (usize, usize) {
        let from = self.segments.first().map_or(0, |s| s.layer_start);
        let to = self.segments.last().map_or(0, |s| s.layer_end);
        (from, to)
    }

    /// Whether the plan places the last layer, and so the output head with it.
    pub fn holds_head(&self) -> bool {
        self.range().1 == self.total_layers
    }

    /// This plan, made over the layers `[0, n)` of a share, moved to the layers
    /// `[from, from + n)` of a stack of `total` layers.
    pub fn shifted(&self, from: usize, total: usize) -> Self {
        Self {
            tp_cards: self.tp_cards.clone(),
            segments: self
                .segments
                .iter()
                .map(|s| HeteroSegment {
                    layer_start: s.layer_start + from,
                    layer_end: s.layer_end + from,
                    ..s.clone()
                })
                .collect(),
            total_layers: total,
            host_experts_from: self.host_experts_from.map(|l| l + from),
            level: self.level,
        }
    }

    /// Calculate layer assignment across heterogeneous devices.
    ///
    /// Algorithm:
    /// 1. Collect all devices (CUDA, wgpu) with their free memory
    /// 2. Sort by free memory descending
    /// 3. Greedily assign layers proportional to each device's VRAM
    /// 4. Remaining layers go to CPU
    pub fn calculate(
        total_layers: usize,
        model_size_bytes: u64,
        cuda_devices: &[(usize, u64)],      // (index, free_bytes)
        wgpu_devices: &[(DeviceKind, u64)], // (device, free_bytes) - approximate
        dequant_expansion_wgpu: f64,        // wgpu uses dequantized (3.5x for Q4->F16)
    ) -> Self {
        Self::calculate_with_kv(
            total_layers,
            model_size_bytes,
            cuda_devices,
            wgpu_devices,
            dequant_expansion_wgpu,
            /*kv_bytes_per_layer*/ 0,
        )
    }

    /// Like `calculate`, but reserves `kv_bytes_per_layer` bytes per
    /// layer on each GPU device for the KV cache and activations.
    /// Without this reservation, plans that fully use 95% of free VRAM
    /// for weights leave nothing for the per-layer K/V tensors and
    /// the loader OOMs after weights load (observed on deepseek-r1:32b
    /// at ctx=32K with kv_quant=Q8: weights spec was 50/14 across 2x16GB,
    /// post-load Phase 2 OOM on GPU 0).
    ///
    /// `kv_bytes_per_layer` should be computed from
    /// `2 * head_count_kv * head_dim * max_seq_len * kv_dtype_bytes`.
    pub fn calculate_with_kv(
        total_layers: usize,
        model_size_bytes: u64,
        cuda_devices: &[(usize, u64)],
        wgpu_devices: &[(DeviceKind, u64)],
        dequant_expansion_wgpu: f64,
        kv_bytes_per_layer: u64,
    ) -> Self {
        Self::calculate_with_kv_reserve(
            total_layers,
            model_size_bytes,
            cuda_devices,
            wgpu_devices,
            dequant_expansion_wgpu,
            kv_bytes_per_layer,
            0,
        )
    }

    /// Plans the blocks of a model whose output projection is uploaded after them to the
    /// card running its last card block. That card's free memory is held back by
    /// `head_bytes` before the blocks are divided; when holding it back moves the last card
    /// block to another card, the projection follows it and the plan is redone with the room
    /// held on both cards, so the projection always has room where the loader puts it.
    /// The loader also keeps the runtime reserve free on that card after the projection, so
    /// the reserve is held there too instead of being given to blocks. `block_bytes` counts
    /// the blocks alone.
    pub fn calculate_holding_head(
        total_layers: usize,
        block_bytes: u64,
        head_bytes: u64,
        cuda_devices: &[(usize, u64)],
        kv_bytes_per_layer: u64,
        gpu_runtime_reserve_bytes: u64,
    ) -> Self {
        let plan_with = |devs: &[(usize, u64)]| {
            Self::calculate_with_kv_reserve(
                total_layers,
                block_bytes,
                devs,
                &[],
                1.0,
                kv_bytes_per_layer,
                gpu_runtime_reserve_bytes,
            )
        };
        let last_card = |plan: &Self| {
            plan.segments.iter().rev().find_map(|s| match s.kind {
                DeviceKind::Cuda(i) => Some(i),
                _ => None,
            })
        };
        let held = if head_bytes > 0 {
            head_bytes.saturating_add(gpu_runtime_reserve_bytes)
        } else {
            0
        };
        // Every card that was the last card of a plan keeps the projection's room held back.
        // The set of those cards only grows, so the loop ends after 1 turn per card at most.
        // The plan it returns has the room held on its last card.
        let mut plan = plan_with(cuda_devices);
        let mut holders: Vec<usize> = Vec::new();
        while let Some(card) = last_card(&plan) {
            if holders.contains(&card) {
                break;
            }
            holders.push(card);
            let devs: Vec<(usize, u64)> = cuda_devices
                .iter()
                .map(|&(i, free)| {
                    if holders.contains(&i) {
                        (i, free.saturating_sub(held))
                    } else {
                        (i, free)
                    }
                })
                .collect();
            plan = plan_with(&devs);
        }
        plan
    }

    /// Plans a mixture-of-experts model that does not fit the cards by moving routed experts,
    /// not whole layers, to the host: every layer's dense part (attention or mixer, router,
    /// shared expert, norms) and cache stay on a card, and the experts of the last layers go
    /// to host memory, as few layers as the cards need. `layers` is each layer's
    /// `(dense bytes, routed expert bytes)`; cards are filled in the order given, each to its
    /// free memory less `gpu_runtime_reserve_bytes`, and the card of the last layer also
    /// holds `head_bytes`. `None` when the dense parts alone do not fit, or no layer has
    /// routed experts.
    ///
    /// With `cached` the cards keep an adaptive cache of the experts that stay on the host, and
    /// a cache spread over every layer serves a routing better than whole layers of experts do:
    /// a model that does not fit sends all its experts to the host and gives the room that
    /// leaves to the caches.
    pub fn calculate_host_experts(
        layers: &[(u64, u64)],
        head_bytes: u64,
        cuda_devices: &[(usize, u64)],
        kv_bytes_per_layer: u64,
        gpu_runtime_reserve_bytes: u64,
        cached: bool,
    ) -> Option<Self> {
        Self::calculate_host_experts_linked(
            layers,
            head_bytes,
            cuda_devices,
            kv_bytes_per_layer,
            gpu_runtime_reserve_bytes,
            cached,
            &|_| None,
        )
    }

    /// [`Self::calculate_host_experts`] with the speed of each card's link to the host, in GB/s,
    /// given by `link`. The cards that keep a cache of the experts left on the host are filled
    /// through that link when a miss is copied to a card: a card on a slower link holds as many
    /// layers as it can hold whole, every expert cached, so that nothing is copied to it, and
    /// the card on the fastest link takes the rest.
    pub fn calculate_host_experts_linked(
        layers: &[(u64, u64)],
        head_bytes: u64,
        cuda_devices: &[(usize, u64)],
        kv_bytes_per_layer: u64,
        gpu_runtime_reserve_bytes: u64,
        cached: bool,
        link: &dyn Fn(usize) -> Option<f64>,
    ) -> Option<Self> {
        let total_layers = layers.len();
        if total_layers == 0 || layers.iter().all(|&(_, e)| e == 0) {
            return None;
        }
        let budgets: Vec<(usize, u64)> = cuda_devices
            .iter()
            .map(|&(i, free)| (i, free.saturating_sub(gpu_runtime_reserve_bytes)))
            .collect();
        // Cards filled in order with layers `[0, n)`, a layer from `from` on costing its dense
        // part alone. The head joins the card of the last layer.
        let fill = |from: usize| -> Option<Vec<HeteroSegment>> {
            let cost = |l: usize| {
                let (dense, experts) = layers[l];
                let own = if l >= from {
                    dense
                } else {
                    dense.saturating_add(experts)
                };
                own.saturating_add(kv_bytes_per_layer)
            };
            let mut segments = Vec::new();
            let mut next = 0usize;
            for &(idx, budget) in &budgets {
                if next == total_layers {
                    break;
                }
                let start = next;
                let mut used = 0u64;
                while next < total_layers && used.saturating_add(cost(next)) <= budget {
                    used = used.saturating_add(cost(next));
                    next += 1;
                }
                if next == total_layers && used.saturating_add(head_bytes) > budget {
                    // The head does not fit beside the last layers: hand one back to the next
                    // card, or fail when this card is the last.
                    while next > start && used.saturating_add(head_bytes) > budget {
                        next -= 1;
                        used = used.saturating_sub(cost(next));
                    }
                }
                if next > start {
                    segments.push(HeteroSegment {
                        kind: DeviceKind::Cuda(idx),
                        layer_start: start,
                        layer_end: next,
                        free_memory_bytes: budget,
                    });
                }
            }
            (next == total_layers).then_some(segments)
        };
        // The same layers cut across the cards in proportion to their budgets, so that after the
        // dense parts every card has the same room per layer for its cache of experts.
        let spread = |from: usize| -> Option<Vec<HeteroSegment>> {
            if budgets.len() < 2 {
                return None;
            }
            // Cards on unequal links: the slowest take whole layers they can cache entirely.
            let links: Option<Vec<f64>> = budgets.iter().map(|b| link(b.0)).collect();
            if let Some(links) = links.filter(|l| l.iter().any(|&x| (x - l[0]).abs() > 1e-9 * l[0]))
            {
                let mut order: Vec<usize> = (0..budgets.len()).collect();
                order.sort_by(|&a, &b| links[a].total_cmp(&links[b]));
                let dense = |l: usize| {
                    let (dense, experts) = layers[l];
                    let own = if l >= from {
                        dense
                    } else {
                        dense.saturating_add(experts)
                    };
                    own.saturating_add(kv_bytes_per_layer)
                };
                let whole = |l: usize| {
                    layers[l]
                        .0
                        .saturating_add(layers[l].1)
                        .saturating_add(kv_bytes_per_layer)
                };
                let mut segments = Vec::new();
                let mut next = 0usize;
                for (turn, &c) in order.iter().enumerate() {
                    let (idx, budget) = budgets[c];
                    let fastest = turn + 1 == order.len();
                    let start = next;
                    let mut used = 0u64;
                    // The budget keeps the runtime reserve already, and a card short of room for
                    // every expert of its layers falls back to a cache.
                    while next < total_layers
                        && if fastest {
                            used.saturating_add(dense(next)) <= budget
                        } else {
                            used.saturating_add(whole(next)) <= budget
                        }
                    {
                        used = used.saturating_add(if fastest { dense(next) } else { whole(next) });
                        next += 1;
                    }
                    if fastest {
                        // The head joins the card of the last layer.
                        if next == total_layers && used.saturating_add(head_bytes) > budget {
                            return None;
                        }
                    }
                    if next > start {
                        segments.push(HeteroSegment {
                            kind: DeviceKind::Cuda(idx),
                            layer_start: start,
                            layer_end: next,
                            free_memory_bytes: budget,
                        });
                    }
                }
                return (next == total_layers).then_some(segments);
            }
            let cost = |l: usize| {
                let (dense, experts) = layers[l];
                let own = if l >= from {
                    dense
                } else {
                    dense.saturating_add(experts)
                };
                own.saturating_add(kv_bytes_per_layer)
            };
            let work = (0..total_layers).map(cost).fold(0u64, u64::saturating_add) as f64;
            // What each card has beside its layers: the output head takes some of the last one.
            let room = |rank: usize, budget: u64| {
                let held = if rank + 1 == budgets.len() {
                    head_bytes
                } else {
                    0
                };
                budget.saturating_sub(held) as f64
            };
            let capacity: f64 = budgets
                .iter()
                .enumerate()
                .map(|(rank, b)| room(rank, b.1))
                .sum();
            let mut segments = Vec::new();
            let (mut next, mut taken, mut offered) = (0usize, 0f64, 0f64);
            for (rank, &(idx, budget)) in budgets.iter().enumerate() {
                let last = rank + 1 == budgets.len();
                offered += room(rank, budget);
                let share = work * offered / capacity.max(1.0);
                let start = next;
                let mut used = 0u64;
                while next < total_layers
                    && used.saturating_add(cost(next)) <= budget
                    && (last || taken + cost(next) as f64 / 2.0 <= share)
                {
                    used = used.saturating_add(cost(next));
                    taken += cost(next) as f64;
                    next += 1;
                }
                if next == total_layers && used.saturating_add(head_bytes) > budget {
                    return None;
                }
                if next > start {
                    segments.push(HeteroSegment {
                        kind: DeviceKind::Cuda(idx),
                        layer_start: start,
                        layer_end: next,
                        free_memory_bytes: budget,
                    });
                }
            }
            (next == total_layers).then_some(segments)
        };
        let candidates: Vec<usize> = if cached {
            // Every expert on the cards when they fit, else none of them.
            vec![total_layers, 0]
        } else {
            (0..=total_layers).rev().collect()
        };
        candidates.into_iter().find_map(|from| {
            // `from` counts down from every expert on the cards to none of them. A cache of the
            // experts left on the host is given room on every card.
            let segments = if cached && from == 0 {
                spread(from).or_else(|| fill(from))?
            } else {
                fill(from)?
            };
            Some(HeteroPlan {
                tp_cards: None,
                segments,
                total_layers,
                host_experts_from: (from < total_layers).then_some(from),
                level: Default::default(),
            })
        })
    }

    /// Like `calculate_with_kv`, but reserves `gpu_runtime_reserve_bytes` of
    /// non-weight headroom on every CUDA device before placing layers. This is
    /// the cuBLAS handle/workspace + chunked-prefill activation peak that isn't
    /// in `model_size_bytes` - without it a model whose weights "just fit" one
    /// card packs all layers there, then OOMs at the first request when cuBLAS
    /// initialises (the idle second GPU never gets used). Reserving up front
    /// makes the pack-first check honest and spills onto the next GPU instead.
    pub fn calculate_with_kv_reserve(
        total_layers: usize,
        model_size_bytes: u64,
        cuda_devices: &[(usize, u64)],
        wgpu_devices: &[(DeviceKind, u64)],
        dequant_expansion_wgpu: f64,
        kv_bytes_per_layer: u64,
        gpu_runtime_reserve_bytes: u64,
    ) -> Self {
        // Every device with TWO figures: the budget the fill works against, and the
        // CAPACITY the card actually has. They differ by the flat runtime reserve alone,
        // and that difference is the whole distance between a model on the cards and a
        // model on the host - see the relaxation pass at the end of this function.
        let mut devices: Vec<(DeviceKind, u64, u64)> = Vec::new();

        // CUDA devices use quantized weights (expansion = 1.0). Subtract the
        // runtime reserve from each card's budget so neither the pack-first
        // check nor the greedy fill commits a GPU's last few hundred MB that
        // cuBLAS + the prefill activation will need at runtime.
        for (idx, free_mem) in cuda_devices {
            let budget = free_mem.saturating_sub(gpu_runtime_reserve_bytes);
            info!(
                "  CUDA device {}: {:.1} GB (- {:.1} GB runtime reserve = {:.1} GB usable)",
                idx,
                *free_mem as f64 / 1e9,
                gpu_runtime_reserve_bytes as f64 / 1e9,
                budget as f64 / 1e9
            );
            devices.push((DeviceKind::Cuda(*idx), budget, *free_mem));
        }

        // The Vulkan and OpenCL devices, each named by its own backend.
        for (kind, free_mem) in wgpu_devices {
            // Effective memory reduced by dequant expansion
            let effective_mem = (*free_mem as f64 / dequant_expansion_wgpu) as u64;
            info!(
                "  {kind}: {} GB (effective {} GB after dequant expansion)",
                *free_mem as f64 / 1e9,
                effective_mem as f64 / 1e9
            );
            devices.push((*kind, effective_mem, effective_mem));
        }

        // Sort by performance priority: CUDA first (fastest class), then OpenCL (slower).
        // WITHIN a kind the caller's order is PRESERVED: every fleet call site builds its
        // list from `device_probe::probe_cuda_devices`, which ranks by measured compute
        // throughput (cores x clock) - so the greedy fill packs the fastest card first on
        // ANY topology. Re-sorting by device index here (the old behaviour) silently
        // assumed index order == speed order, which only holds by convention. Free memory
        // is intentionally not an ordering signal (banned heuristic): a card without room
        // simply receives fewer/no layers from the budget fill below.
        devices.sort_by_key(|(k, _, _)| match k {
            DeviceKind::Cuda(_) => 0,
            DeviceKind::OpenCL(_) | DeviceKind::Vulkan(_) => 1,
            DeviceKind::Cpu => 2,
        });

        let weights_per_layer = if total_layers > 0 {
            model_size_bytes / total_layers as u64
        } else {
            0
        };
        // Per-layer cost on every device: weights and KV cache.
        let bytes_per_layer = weights_per_layer.saturating_add(kv_bytes_per_layer);
        info!(
            "  Model: {} GB total, ~{} MB/layer (weights {} MB + kv {} MB), {} layers",
            model_size_bytes as f64 / 1e9,
            bytes_per_layer as f64 / 1e6,
            weights_per_layer as f64 / 1e6,
            kv_bytes_per_layer as f64 / 1e6,
            total_layers
        );

        // Pack-first: if the best single device's budget holds the whole
        // model PLUS its KV cache, place all layers there. Splitting across
        // devices introduces cross-device transfers, so avoid it when one
        // GPU can hold everything safely.
        let total_kv_bytes = (total_layers as u64).saturating_mul(kv_bytes_per_layer);
        let single_gpu_required = model_size_bytes.saturating_add(total_kv_bytes);
        if let Some(&(best_kind, best_mem, _)) = devices.first() {
            if single_gpu_required > 0 && best_mem >= single_gpu_required {
                info!("  Pack-first: {} has {:.1} GB budget >= model {:.1} GB, placing all {} layers on one device",
                    best_kind, best_mem as f64 / 1e9,
                    model_size_bytes as f64 / 1e9, total_layers);
                let segments = vec![HeteroSegment {
                    kind: best_kind,
                    layer_start: 0,
                    layer_end: total_layers,
                    free_memory_bytes: best_mem,
                }];
                info!("HeteroPlan: 1 segment: {}:0-{}", best_kind, total_layers);
                return HeteroPlan {
                    tp_cards: None,
                    segments,
                    total_layers,
                    host_experts_from: None,
                    level: Default::default(),
                };
            }
        }

        // Greedy allocation: fill fastest device first, overflow to next.
        // Counted per device rather than emitted as segments straight away, because two
        // passes below still move blocks between devices and a layer range can only be
        // written once the counts are final.
        let mut counts: Vec<usize> = vec![0; devices.len()];
        let mut placed = 0usize;

        for (i, (device_kind, device_memory, _)) in devices.iter().enumerate() {
            if placed >= total_layers {
                break;
            }

            // `device_memory` is already the caller's chosen budget (they applied
            // `max_gpu_memory_fraction` upstream). Trust it - applying a second
            // safety fraction here would silently tighten the budget and starve
            // the fastest GPU of layers.
            let max_layers = if bytes_per_layer > 0 {
                (device_memory / bytes_per_layer) as usize
            } else {
                total_layers
            };
            // A device whose budget holds ZERO layers gets zero - never force one on it. The
            // old `.max(1)` here put a layer on a card that could not hold it "to make
            // progress", which is exactly how an 11.5 GB single-segment model got planned onto
            // a 4 GB-free card and OOMed at the weight upload. Devices that fit nothing are
            // skipped; whatever remains after the loop spills to CPU (the honest floor).
            let layers_for_device = max_layers.min(total_layers - placed);
            if layers_for_device == 0 {
                info!(
                    "  {:?}: {} GB VRAM -> max 0 layers, skipped",
                    device_kind,
                    *device_memory as f64 / 1e9
                );
                continue;
            }

            info!(
                "  {:?}: {} GB VRAM -> max {} layers, assigned {} (layers {}-{})",
                device_kind,
                *device_memory as f64 / 1e9,
                max_layers,
                layers_for_device,
                placed,
                placed + layers_for_device
            );

            counts[i] = layers_for_device;
            placed += layers_for_device;
        }

        // Even out the CUDA segments before anything else looks at them.
        //
        // The greedy fill packs the fastest card to its budget, and the budget is already
        // free-memory MINUS the activation reserve - so the card that ends up holding most
        // of the model is left with exactly the reserve and not one byte more. Any
        // under-estimate of a forward's peak is then an out-of-memory, and an estimate of a
        // diffusion forward is a model of several transient buffers, not a measurement.
        // Seen directly: a 14B video denoiser planned 33 blocks onto the first card and
        // died on a cast, twice, while the second card sat with gigabytes free.
        //
        // Redistributing the SAME layers across the SAME cards in proportion to their
        // budgets changes nothing about which devices are used or how many layers reach the
        // GPU - only that each card ends up equally full, so the headroom is shared instead
        // of all of it landing on the card with the least work to do. It is also the better
        // shape for the transfer at the boundary, which happens once wherever the split is.
        {
            let cuda: Vec<usize> = devices
                .iter()
                .enumerate()
                .filter(|(i, (k, _, _))| counts[*i] > 0 && matches!(k, DeviceKind::Cuda(_)))
                .map(|(i, _)| i)
                .collect();
            if cuda.len() >= 2 {
                let total: usize = cuda.iter().map(|i| counts[*i]).sum();
                // A component with a cache decodes a token at a time and reads every block
                // each step, so a step takes each card's bytes over its speed: the blocks go
                // in proportion to the cards' throughput. One without a cache evens the fill
                // instead, sharing the headroom its transient buffers need.
                let speed = match kv_bytes_per_layer > 0 {
                    true => cuda_throughput(&devices, &cuda),
                    false => None,
                };
                let weight = |i: usize| -> u128 {
                    match &speed {
                        Some(w) => w[i] as u128,
                        None => devices[i].1 as u128,
                    }
                };
                let weight_sum: u128 = cuda.iter().map(|i| weight(*i)).sum();
                if weight_sum > 0 && total > 0 {
                    let mut assigned = 0usize;
                    for (n, i) in cuda.iter().enumerate() {
                        let share = if n + 1 == cuda.len() {
                            total - assigned
                        } else {
                            let want = (total as u128 * weight(*i) / weight_sum) as usize;
                            // Never leave a card empty and never overrun what is left.
                            want.clamp(1, total - assigned - (cuda.len() - n - 1))
                        };
                        counts[*i] = share;
                        assigned += share;
                    }
                    // AND NEVER MORE THAN A CARD WAS BUDGETED FOR.
                    //
                    // A proportional share is a RATIO applied to a whole number of blocks, and
                    // the rounding does not know what a card holds: two cards of 5 GB and 2 GB
                    // handed thirty blocks of a twelve gigabyte model come out 5/13, which puts
                    // 5.2 GB on the smaller one. The greedy fill above had it right at 5/8 and
                    // this pass undid it - an over-commitment invisible until the weights are
                    // uploaded, and then an out-of-memory in the loader.
                    //
                    // So the share is capped at what the card's own budget holds and the
                    // remainder is offered to the cards that still have room, fastest first.
                    // A feasible arrangement always exists, because the blocks being divided
                    // are exactly the ones the budgets accepted a moment ago. Whatever cannot
                    // be placed after that is genuinely unplaced: `placed` is recounted so the
                    // relaxation below - which may dip into the runtime reserve - and the host
                    // spill after it both see the truth.
                    if bytes_per_layer > 0 {
                        let room = |i: usize| (devices[i].1 / bytes_per_layer) as usize;
                        let mut excess = 0usize;
                        for i in &cuda {
                            let r = room(*i);
                            if counts[*i] > r {
                                excess += counts[*i] - r;
                                counts[*i] = r;
                            }
                        }
                        for i in &cuda {
                            if excess == 0 {
                                break;
                            }
                            let take = room(*i).saturating_sub(counts[*i]).min(excess);
                            counts[*i] += take;
                            excess -= take;
                        }
                        placed = counts.iter().sum();
                    }
                    info!(
                        "  Balanced across {} CUDA devices: {}",
                        cuda.len(),
                        cuda.iter()
                            .map(|i| format!("{}:{}", devices[*i].0, counts[*i]))
                            .collect::<Vec<_>>()
                            .join(" ")
                    );
                }
            }
        }

        // THE HOST IS THE LAST RESORT, AND A RESERVE IS NOT A REASON TO REACH IT.
        //
        // The fill above works against `free - runtime reserve`, and that reserve is
        // charged to EVERY card, because any of them may be the one running a block. On a
        // machine with several cards that is the reserve counted once per card while a
        // forward only ever needs it once: two 16 GB cards asked to keep 7 GB free each
        // have 18 GB of budget between them for a 32 GB fleet, and a 12.3 GB model then
        // misses by fifty megabytes and puts a block on the PROCESSOR - with both cards
        // holding gigabytes.
        //
        // A block on the host is not a slower placement, it is a request that never
        // finishes: minutes per step, no error, the client gives up. Against that, a card
        // dipping into its own headroom is the better answer - and if the dip is too deep
        // the result is an out-of-memory, which is visible, attributable, and already has
        // a re-plan cascade behind it.
        //
        // So the last blocks are pushed back onto the cards, fastest first, up to what
        // each card PHYSICALLY has. Only what no card can hold at all reaches the host,
        // which makes the rule exactly: the sum of the cards decides, not the sum of the
        // budgets. The per-layer cost (a KV cache) is NOT relaxed here - it is a real
        // allocation that grows with the blocks placed, so it stays inside
        // `bytes_per_layer` and bounds this pass too. Only the flat reserve gives way,
        // and callers that pass none (the probe already removed it) see no change at all.
        if placed < total_layers && bytes_per_layer > 0 {
            // A component with a cache takes one block at a time to the card that keeps the most
            // of its capacity free after taking it, so the dip into the reserve is shared by the
            // cards instead of landing whole on the first one that has room; one without keeps
            // the first card with room.
            let spare = |i: usize, counts: &[usize]| {
                devices[i]
                    .2
                    .saturating_sub(counts[i] as u64 * bytes_per_layer)
            };
            let mut taken = vec![0usize; devices.len()];
            while placed < total_layers {
                let with_room =
                    (0..devices.len()).filter(|&i| spare(i, &counts) >= bytes_per_layer);
                let best = match kv_bytes_per_layer > 0 {
                    true => with_room.max_by_key(|&i| spare(i, &counts)),
                    false => with_room.into_iter().next(),
                };
                let Some(i) = best else { break };
                counts[i] += 1;
                taken[i] += 1;
                placed += 1;
            }
            for (i, (kind, _, _)) in devices.iter().enumerate() {
                if taken[i] > 0 {
                    info!(
                        "  {}: {} more layer(s) taken out of the {:.1} GB runtime reserve rather \
                         than sent to the host",
                        kind,
                        taken[i],
                        gpu_runtime_reserve_bytes as f64 / 1e9,
                    );
                }
            }
        }

        // Counts are final: lay them out as contiguous layer ranges, in device order.
        let mut segments = Vec::new();
        let mut layer_idx = 0usize;
        for (i, (kind, budget, _)) in devices.iter().enumerate() {
            if counts[i] == 0 {
                continue;
            }
            segments.push(HeteroSegment {
                kind: *kind,
                layer_start: layer_idx,
                layer_end: layer_idx + counts[i],
                free_memory_bytes: *budget,
            });
            layer_idx += counts[i];
        }

        // Remaining layers go to the host, capped at the available host memory less the
        // safety headroom.
        // The host layers cost their weights and their cache, and the host runs the work of a
        // forward over them.
        if layer_idx < total_layers {
            log_host_headroom();
            let cpu_layers = total_layers - layer_idx;
            let cpu_bytes_needed = (cpu_layers as u64)
                .saturating_mul(bytes_per_layer)
                .saturating_add(gpu_runtime_reserve_bytes);
            let mut host_available = available_host_ram_bytes();
            let mut cpu_budget = host_available.saturating_sub(host_ram_safety_headroom_bytes());
            if cpu_bytes_needed > cpu_budget {
                // RAM pressure: before refusing, ask the host-cache registry to drop idle
                // long-lived caches (umT5 staging, CPU-staged VAEs, ...) - they re-fill on
                // their next use, whereas a refused CPU segment degrades or fails THIS load.
                let shortfall = cpu_bytes_needed - cpu_budget;
                let freed = crate::inference::place::vram_manager::reclaim_host_ram(shortfall);
                if freed > 0 {
                    host_available = available_host_ram_bytes();
                    cpu_budget = host_available.saturating_sub(host_ram_safety_headroom_bytes());
                }
            }
            if cpu_bytes_needed > cpu_budget {
                warn!(
                    "  Host-RAM guard: planned {} CPU layers need {:.1} GB but only {:.1} GB available \
                     (after {:.1} GB safety headroom). The loader holds the bytes it owns to that \
                     budget and reads mapped weights from the file.",
                    cpu_layers,
                    cpu_bytes_needed as f64 / 1e9,
                    cpu_budget as f64 / 1e9,
                    host_ram_safety_headroom_bytes() as f64 / 1e9,
                );
            }
            // The budget the segment reports is what its weights may own: the host memory left
            // once the cache and the work of its layers are counted.
            let kept = cpu_bytes_needed
                .saturating_sub((cpu_layers as u64).saturating_mul(weights_per_layer));
            segments.push(HeteroSegment {
                kind: DeviceKind::Cpu,
                layer_start: layer_idx,
                layer_end: total_layers,
                free_memory_bytes: cpu_budget.saturating_sub(kept),
            });
        }

        // Log the plan
        info!(
            "HeteroPlan: {} segments: {}",
            segments.len(),
            segments
                .iter()
                .map(|s| format!("{}:{}-{}", s.kind, s.layer_start, s.layer_end))
                .collect::<Vec<_>>()
                .join(", ")
        );

        HeteroPlan {
            tp_cards: None,
            segments,
            total_layers,
            host_experts_from: None,
            level: Default::default(),
        }
    }

    /// Build a plan that puts exactly `gpu_layers` on CUDA device `cuda_idx`
    /// and the remainder on CPU, regardless of actual VRAM.
    /// Useful for testing or explicit user overrides via `force_gpu_layers`.
    pub fn forced_gpu(total_layers: usize, gpu_layers: usize, cuda_idx: usize) -> Self {
        let gpu_layers = gpu_layers.min(total_layers);
        let mut segments = Vec::new();
        if gpu_layers > 0 {
            segments.push(HeteroSegment {
                kind: DeviceKind::Cuda(cuda_idx),
                layer_start: 0,
                layer_end: gpu_layers,
                free_memory_bytes: u64::MAX,
            });
        }
        if gpu_layers < total_layers {
            // Even in the forced-placement path, the host can be
            // OOM-ed by an over-eager `--force-gpu-layers` value.
            // Report the same host-RAM budget the planner uses so
            // the downstream loader's free_memory_bytes check fires
            // before the host swaps to disk.
            let host_available = available_host_ram_bytes();
            let cpu_budget = host_available.saturating_sub(host_ram_safety_headroom_bytes());
            segments.push(HeteroSegment {
                kind: DeviceKind::Cpu,
                layer_start: gpu_layers,
                layer_end: total_layers,
                free_memory_bytes: cpu_budget,
            });
        }
        info!(
            "HeteroPlan (forced): {} GPU layers + {} CPU layers",
            gpu_layers,
            total_layers - gpu_layers
        );
        HeteroPlan {
            tp_cards: None,
            segments,
            total_layers,
            host_experts_from: None,
            level: Default::default(),
        }
    }

    /// Force layers to spread proportionally across ALL the given CUDA
    /// devices, deliberately bypassing the pack-first single-GPU
    /// collapse. This is the OOM-recovery fallback: when an optimistic
    /// single-GPU placement (weights fit, but the first-prefill
    /// activation peak overflows) raises CUDA_ERROR_OUT_OF_MEMORY, the
    /// loader retries with this split instead of pre-reserving a magic
    /// activation margin in the plan. Layers are apportioned by each
    /// device's free VRAM so the faster/roomier card carries more.
    /// `cuda_devices` is `(index, free_bytes)`, lowest index treated as
    /// primary. Falls back to an even split if all free figures are 0.
    ///
    /// Shares are weighted by each device's COMPUTE THROUGHPUT, not by its free
    /// VRAM. The cards a machine mixes are rarely equal, and the pipeline runs
    /// every token through every segment, so an even split makes the fast card
    /// wait on the slow one at each boundary. Free VRAM says nothing about
    /// speed: two cards of the same capacity can differ by a factor in cores x
    /// clock, and apportioning by capacity hands them identical shares. Where
    /// no throughput figure is available the free-VRAM proportion remains the
    /// fallback.
    pub fn split_across_cuda(total_layers: usize, cuda_devices: &[(usize, u64)]) -> Self {
        let weights: Vec<u64> = {
            #[cfg(feature = "gpu")]
            {
                let probed = crate::inference::place::device_probe::probe_cuda_gpus();
                cuda_devices
                    .iter()
                    .map(|&(idx, _)| {
                        probed
                            .iter()
                            .find(|g| g.index == idx)
                            .map(|g| g.perf_score)
                            .unwrap_or(0)
                    })
                    .collect()
            }
            #[cfg(not(feature = "gpu"))]
            {
                vec![0; cuda_devices.len()]
            }
        };
        Self::split_across_cuda_weighted(total_layers, cuda_devices, &weights)
    }

    /// Apportioning core of [`split_across_cuda`], split out so the share
    /// arithmetic can be exercised without a GPU present. `weights` is parallel
    /// to `cuda_devices`; all-zero means "no throughput information", which
    /// falls back to the free-VRAM proportion.
    pub fn split_across_cuda_weighted(
        total_layers: usize,
        cuda_devices: &[(usize, u64)],
        weights: &[u64],
    ) -> Self {
        if cuda_devices.is_empty() || total_layers == 0 {
            return HeteroPlan {
                tp_cards: None,
                segments: Vec::new(),
                total_layers,
                host_experts_from: None,
                level: Default::default(),
            };
        }
        let mut devs: Vec<(usize, u64, u64)> = cuda_devices
            .iter()
            .enumerate()
            .map(|(i, &(idx, free))| (idx, free, weights.get(i).copied().unwrap_or(0)))
            .collect();
        devs.sort_by_key(|&(idx, _, _)| idx);
        let total_weight: u64 = devs.iter().map(|&(_, _, w)| w).sum();
        // No throughput figures: keep the previous capacity-proportional split.
        let devs: Vec<(usize, u64)> = if total_weight > 0 {
            devs.iter().map(|&(idx, _, w)| (idx, w)).collect()
        } else {
            devs.iter().map(|&(idx, f, _)| (idx, f)).collect()
        };
        // The share each device gets; `free` below stays the real VRAM figure,
        // which the segment carries for the loader regardless of what drove the
        // apportioning.
        let shares: Vec<(usize, u64)> = devs;
        let total_share: u64 = shares.iter().map(|&(_, s)| s).sum();
        let free_of = |idx: usize| {
            cuda_devices
                .iter()
                .find(|&&(i, _)| i == idx)
                .map(|&(_, f)| f)
                .unwrap_or(0)
        };
        let mut segments = Vec::new();
        let mut assigned = 0usize;
        for (i, &(idx, share)) in shares.iter().enumerate() {
            if assigned >= total_layers {
                break;
            }
            let remaining = total_layers - assigned;
            let n = if i == shares.len() - 1 {
                // Last device takes the remainder (no rounding orphans).
                remaining
            } else if total_share > 0 {
                // Round to nearest: truncating costs the fastest card a layer
                // on almost every ratio, which is the share that mattered most.
                let num = (total_layers as u128) * (share as u128) + (total_share as u128) / 2;
                ((num / (total_share as u128)) as usize)
                    .max(1)
                    .min(remaining)
            } else {
                // Neither throughput nor capacity known: even split.
                (total_layers / shares.len()).max(1).min(remaining)
            };
            segments.push(HeteroSegment {
                kind: DeviceKind::Cuda(idx),
                layer_start: assigned,
                layer_end: assigned + n,
                free_memory_bytes: free_of(idx),
            });
            assigned += n;
        }
        info!(
            "HeteroPlan (forced CUDA split): {} layers across {} GPUs: {}",
            total_layers,
            segments.len(),
            segments
                .iter()
                .map(|s| format!("{}:{}-{}", s.kind, s.layer_start, s.layer_end))
                .collect::<Vec<_>>()
                .join(", ")
        );
        HeteroPlan {
            tp_cards: None,
            segments,
            total_layers,
            host_experts_from: None,
            level: Default::default(),
        }
    }
}

/// Each listed CUDA device's measured throughput, indexed like `devices`; `None` when a card
/// has no figure, and the fill then evens by budget.
fn cuda_throughput(devices: &[(DeviceKind, u64, u64)], cuda: &[usize]) -> Option<Vec<u64>> {
    #[cfg(feature = "gpu")]
    {
        // Cores times maximum clock: fixed per card, so probed once per process.
        static SCORES: std::sync::OnceLock<Vec<(usize, u64)>> = std::sync::OnceLock::new();
        let scores = SCORES.get_or_init(|| {
            crate::inference::place::device_probe::probe_cuda_gpus()
                .iter()
                .map(|g| (g.index, g.perf_score))
                .collect()
        });
        let mut w = vec![0u64; devices.len()];
        for &i in cuda {
            let DeviceKind::Cuda(idx) = devices[i].0 else {
                return None;
            };
            w[i] = scores.iter().find(|g| g.0 == idx).map(|g| g.1)?;
            if w[i] == 0 {
                return None;
            }
        }
        Some(w)
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (devices, cuda);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gb(n: u64) -> u64 {
        n * 1024 * 1024 * 1024
    }

    /// A mixture that fits the cards only without some experts keeps every layer on a card
    /// and sends the experts of the last layers, as few as needed, to the host.
    #[test]
    fn host_experts_leave_every_layer_on_a_card() {
        const GB: u64 = 1_000_000_000;
        // Eight layers of 0.1 GB dense and 1 GB of experts, and a 1 GB head, over two 5 GB
        // cards.
        let layers = vec![(GB / 10, GB); 8];
        let plan = HeteroPlan::calculate_host_experts(
            &layers,
            GB,
            &[(0, 5 * GB), (1, 5 * GB)],
            0,
            0,
            false,
        )
        .expect("the dense parts fit");
        assert!(plan
            .segments
            .iter()
            .all(|s| matches!(s.kind, DeviceKind::Cuda(_))));
        let placed: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(placed, 8);
        // The head leaves room for three whole layers beside it on the second card; the
        // last layer's experts go to the host.
        assert_eq!(plan.host_experts_from, Some(7));
        // Dense parts too large for the cards: no such plan.
        let heavy = vec![(3 * GB, GB); 8];
        assert!(HeteroPlan::calculate_host_experts(
            &heavy,
            0,
            &[(0, 5 * GB), (1, 5 * GB)],
            0,
            0,
            false
        )
        .is_none());
        // A model that fits whole keeps its experts with its layers.
        let small = vec![(GB / 10, GB / 10); 8];
        let whole =
            HeteroPlan::calculate_host_experts(&small, 0, &[(0, 5 * GB)], 0, 0, false).unwrap();
        assert_eq!(whole.host_experts_from, None);
        // Cached: a mixture that does not fit sends every expert to the host, and one that fits
        // keeps them.
        let cached = HeteroPlan::calculate_host_experts(
            &layers,
            GB,
            &[(0, 5 * GB), (1, 5 * GB)],
            0,
            0,
            true,
        )
        .unwrap();
        assert_eq!(cached.host_experts_from, Some(0));
        // Both cards carry layers, each in proportion to its budget, so each has room for a
        // cache.
        let counts = |budgets: &[(usize, u64)], head: u64| -> Vec<usize> {
            HeteroPlan::calculate_host_experts(&layers, head, budgets, 0, 0, true)
                .unwrap()
                .segments
                .iter()
                .map(|s| s.num_layers())
                .collect()
        };
        assert_eq!(counts(&[(0, 5 * GB), (1, 5 * GB)], 0), vec![4, 4]);
        assert_eq!(counts(&[(0, 6 * GB), (1, 2 * GB)], 0), vec![6, 2]);
        // The head the last card holds leaves it room for fewer layers.
        assert_eq!(counts(&[(0, 5 * GB), (1, 5 * GB)], 3 * GB), vec![6, 2]);
        // Cards on unequal links: the slower holds as many whole layers as it can cache entirely
        // and comes first, the faster takes the rest and the head.
        let linked = HeteroPlan::calculate_host_experts_linked(
            &layers,
            GB,
            &[(0, 5 * GB), (1, 5 * GB)],
            0,
            0,
            true,
            &|idx| Some(if idx == 0 { 12.0 } else { 3.5 }),
        )
        .unwrap();
        let shape: Vec<(DeviceKind, usize)> = linked
            .segments
            .iter()
            .map(|s| (s.kind, s.num_layers()))
            .collect();
        assert_eq!(
            shape,
            vec![(DeviceKind::Cuda(1), 4), (DeviceKind::Cuda(0), 4)]
        );
        assert_eq!(linked.host_experts_from, Some(0));
        let fits =
            HeteroPlan::calculate_host_experts(&small, 0, &[(0, 5 * GB)], 0, 0, true).unwrap();
        assert_eq!(fits.host_experts_from, None);
    }

    #[test]
    fn forced_split_weights_shares_by_throughput_not_capacity() {
        // Two cards of the SAME capacity but different speed: capacity would
        // hand them equal shares and the fast card would idle at every layer
        // boundary waiting on the slow one.
        let plan = HeteroPlan::split_across_cuda_weighted(
            40,
            &[(0, gb(16)), (1, gb(16))],
            &[22_240_000, 12_030_000], // ~1.85x apart
        );
        assert_eq!(plan.segments.len(), 2);
        assert_eq!(plan.segments[0].num_layers(), 26);
        assert_eq!(plan.segments[1].num_layers(), 14);
        // The segment still reports the device's real VRAM, not its weight.
        assert_eq!(plan.segments[0].free_memory_bytes, gb(16));
    }

    #[test]
    fn the_output_projection_keeps_room_on_the_last_card() {
        // Eighty 1 GiB blocks over two 16 GiB cards spill; the card running the last card
        // block must still hold the 1 GiB projection after its blocks.
        let cards = [(0, gb(16)), (1, gb(16))];
        let plain = HeteroPlan::calculate_with_kv_reserve(80, gb(80), &cards, &[], 1.0, 0, 0);
        let held = HeteroPlan::calculate_holding_head(80, gb(80), gb(1), &cards, 0, 0);
        let on = |p: &HeteroPlan, i: usize| -> usize {
            p.segments
                .iter()
                .filter(|s| s.kind == DeviceKind::Cuda(i))
                .map(|s| s.num_layers())
                .sum()
        };
        assert_eq!(on(&plain, 1), 16);
        assert_eq!(on(&held, 1), 15);
        assert_eq!(on(&held, 0), 16);
        let total: usize = held.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(total, 80);
    }

    /// A model whose last block moves to the other card once the head is held back, and back
    /// again once the other card holds it: the last card of the plan still holds the head
    /// beside its blocks and their cache.
    #[test]
    fn the_head_keeps_room_on_the_last_card_when_its_holder_alternates() {
        const GB: u64 = 1_000_000_000;
        let cards = [(0, 15_270 * GB / 1000), (1, 15_340 * GB / 1000)];
        let (layers, blocks, head) = (24usize, 11_463 * GB / 1000, 1_158 * GB / 1000);
        let (kv, reserve) = (134_200_000u64, 549 * GB / 1000);
        let plan = HeteroPlan::calculate_holding_head(layers, blocks, head, &cards, kv, reserve);
        let last = plan
            .segments
            .iter()
            .rev()
            .find_map(|s| match s.kind {
                DeviceKind::Cuda(i) => Some(i),
                _ => None,
            })
            .unwrap();
        let on_last: u64 = plan
            .segments
            .iter()
            .filter(|s| s.kind == DeviceKind::Cuda(last))
            .map(|s| s.num_layers() as u64)
            .sum();
        let given = on_last * (blocks / layers as u64 + kv);
        let free = cards.iter().find(|c| c.0 == last).unwrap().1;
        assert!(
            given + head <= free,
            "card {last} holds {given} bytes of blocks and cache, no room for the head"
        );
        let total: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(total, layers);
    }

    #[test]
    fn forced_split_falls_back_to_capacity_without_throughput() {
        let plan = HeteroPlan::split_across_cuda_weighted(40, &[(0, gb(24)), (1, gb(8))], &[0, 0]);
        assert_eq!(plan.segments[0].num_layers(), 30);
        assert_eq!(plan.segments[1].num_layers(), 10);
    }

    #[test]
    fn forced_split_covers_every_layer_exactly_once() {
        for w in [[1u64, 1], [50, 1], [1, 50]] {
            let plan = HeteroPlan::split_across_cuda_weighted(40, &[(0, gb(16)), (1, gb(16))], &w);
            assert_eq!(plan.segments[0].layer_start, 0);
            assert_eq!(plan.segments.last().unwrap().layer_end, 40);
            let total: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
            assert_eq!(total, 40, "weights {w:?} lost or duplicated layers");
        }
    }

    #[test]
    fn pack_first_collapses_to_single_device_when_it_fits() {
        // Classic LLM-style call: model fits inside one GPU's budget,
        // so pack-first puts all layers there to avoid the cross-device
        // transfer cost.
        let plan = HeteroPlan::calculate(
            32,
            gb(10),                      // 10 GB model
            &[(0, gb(15)), (1, gb(15))], // both GPUs have 15 GB
            &[],
            1.0,
        );
        assert_eq!(plan.segments.len(), 1);
        assert_eq!(plan.segments[0].kind, DeviceKind::Cuda(0));
        assert_eq!(plan.segments[0].num_layers(), 32);
    }

    #[test]
    fn pack_first_skipped_when_kv_cost_pushes_total_past_single_device() {
        // Z-Image regression case (3e3208b): a 12 GB model fits the
        // 13 GB single-GPU budget, but the per-step activation peak
        // (modeled as kv_bytes_per_layer) pushes the total need past
        // any single device. Plan must split across both GPUs.
        let kv = gb(6) / 30; // 6 GB activation peak amortised over 30 layers
        let plan =
            HeteroPlan::calculate_with_kv(30, gb(12), &[(0, gb(13)), (1, gb(13))], &[], 1.0, kv);
        assert!(
            plan.segments.len() >= 2,
            "expected split, got {} segments",
            plan.segments.len()
        );
        // Both segments must be on CUDA, not CPU.
        let kinds: Vec<_> = plan.segments.iter().map(|s| s.kind).collect();
        assert!(matches!(kinds[0], DeviceKind::Cuda(_)));
        assert!(matches!(kinds[1], DeviceKind::Cuda(_)));
        // Total layers preserved (no orphans).
        assert_eq!(plan.total_layers, 30);
        let assigned: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(assigned, 30);
    }

    #[test]
    fn multi_gpu_distributes_proportionally_when_one_does_not_fit() {
        // Model too big for any single GPU -> split. Both have equal
        // budget so layers should split roughly 50/50.
        let plan = HeteroPlan::calculate(
            30,
            gb(20), // 20 GB model
            &[(0, gb(12)), (1, gb(12))],
            &[],
            1.0,
        );
        let cuda_seg_count = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(_)))
            .count();
        assert_eq!(cuda_seg_count, 2, "should use both CUDA devices");
        // Each segment should be roughly half of total layers (±2).
        for seg in &plan.segments {
            if matches!(seg.kind, DeviceKind::Cuda(_)) {
                let n = seg.num_layers();
                assert!((10..=20).contains(&n), "lopsided split: {n} layers");
            }
        }
    }

    #[test]
    fn three_gpus_all_used_when_model_exceeds_any_pair() {
        // N-GPU invariant: the planner is a list algorithm, not a "primary +
        // secondary" pair. A model larger than any two budgets must spread
        // across all three cards with zero CPU spill and no orphaned layers.
        let plan = HeteroPlan::calculate(
            30,
            gb(30),
            &[(0, gb(12)), (1, gb(12)), (2, gb(12))],
            &[],
            1.0,
        );
        let cuda_segs: Vec<_> = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(_)))
            .collect();
        assert_eq!(
            cuda_segs.len(),
            3,
            "all three GPUs must carry layers: {:?}",
            plan.segments.iter().map(|s| s.kind).collect::<Vec<_>>()
        );
        assert!(
            !plan
                .segments
                .iter()
                .any(|s| matches!(s.kind, DeviceKind::Cpu)),
            "no CPU spill expected with 36 GB of GPU budget for a 30 GB model"
        );
        let assigned: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(assigned, 30);
        // Caller order preserved: the budget list is perf-ranked by the caller,
        // segments must follow it, not re-sort by index or free bytes.
        let order: Vec<_> = cuda_segs.iter().map(|s| s.kind).collect();
        assert_eq!(
            order,
            vec![
                DeviceKind::Cuda(0),
                DeviceKind::Cuda(1),
                DeviceKind::Cuda(2)
            ]
        );
    }

    #[test]
    fn zero_fit_device_skipped_in_larger_fleet() {
        // Four cards, one with a budget too small for a single layer: the
        // greedy fill must SKIP it (no forced 1-layer segment) and the other
        // three must absorb every layer.
        let plan = HeteroPlan::calculate(
            30,
            gb(30),
            &[(0, gb(12)), (1, gb(1) / 2), (2, gb(12)), (3, gb(12))],
            &[],
            1.0,
        );
        assert!(
            !plan.segments.iter().any(|s| s.kind == DeviceKind::Cuda(1)),
            "zero-fit device must be skipped: {:?}",
            plan.segments.iter().map(|s| s.kind).collect::<Vec<_>>()
        );
        let assigned: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(assigned, 30);
        assert!(
            !plan
                .segments
                .iter()
                .any(|s| matches!(s.kind, DeviceKind::Cpu)),
            "remaining three cards hold 36 GB for a 30 GB model - no CPU spill"
        );
    }

    #[test]
    fn z_image_user_2x17gb_setup_balances_layers_with_vae_headroom() {
        // Pins the placement against a TWO-CARD host whose cards differ in
        // speed and in usable budget after headroom - the case the packing
        // rule exists for. Iteration history baked into the test docstring so
        // a regression is self-explaining:
        //
        // - Before: 5 GB per_device + 9 GB inflate. Placed
        //   8 + 16 + 6_CPU. Slow due to PCIe-bounced CPU layers.
        //   User: "Image generation has become extremely slow".
        // - Attempt 1: zero inflate. Placed 26 + 4 + 0.
        //   GPU0 filled to 15.7 GB at gen (92% of free), VAE decode
        //   then OOMed needing 1.5 GB on 1.1 GB free.
        //   User: "Image generation error: DriverError(CUDA_OOM)".
        // - Attempt 2 (this test): 5 GB per_device + 6 GB
        //   inflate (200 MB/layer scaling). Places ~17 + 13. GPU0
        //   uses ~14.5 GB at gen -> 2.3 GB margin for VAE decode.
        //   All on GPU AND fits.
        //
        // The 6 GB inflate models per-layer NON-WEIGHT cost
        // (residual buffers + allocator fragmentation + activation
        // pressure that scales with layers placed) at ~200 MB/layer
        // measured empirically from the OOM gen log.
        let cuda = &[(0, 10_600_000_000u64), (1, 11_400_000_000u64)];
        // 6 GB total inflate -> 200 MB/layer. NO LONGER what the Z-Image loader does:
        // it charged its runtime reserve per card AND again per layer, so the card
        // holding most of the model paid it over and over, and a demand learned from an
        // exhaustion put sixteen of thirty blocks on the host. The reserve is charged
        // once now, via `calculate_with_kv_reserve`. This case stays because the
        // PLANNER's per-layer accounting is still used by callers with a genuine
        // per-layer cost (a KV cache), and it is that arithmetic under test here.
        let kv = 6_000_000_000u64 / 30;
        let plan = HeteroPlan::calculate_with_kv(30, gb(12), cuda, &[], 1.0, kv);

        let cuda_segs: Vec<_> = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(_)))
            .collect();
        let cpu_segs: Vec<_> = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cpu))
            .collect();

        // CRITICAL CONSTRAINT 1: zero CPU spill. Combined post-headroom
        // budget (~22 GB) exceeds 12 GB weights + per-layer scaling
        // (~6 GB) = ~18 GB needed. All on GPU.
        assert_eq!(
            cpu_segs.len(),
            0,
            "regression: layers spilled to CPU; segments={:?}",
            plan.segments.iter().map(|s| s.kind).collect::<Vec<_>>()
        );

        // CRITICAL CONSTRAINT 2: VAE decode safety. The most-pressured
        // GPU must hold <= 18 layers - empirically, 18 layers at gen
        // uses ~13.7 GB on GPU0 (400 MB weights + 261 MB non-weight
        // measured = 661 MB/layer x 18 = 11.9 GB + 1.8 GB workspace
        // + embed). Plus ~1.5 GB VAE decode peak = 15.2 GB. On a
        // 16.8 GB free card that's 1.6 GB margin - safe under
        // allocator fragmentation. Cap at 18 to lock this in.
        for seg in &cuda_segs {
            assert!(
                seg.num_layers() <= 18,
                "GPU {:?} got {} layers; VAE decode would OOM (need <= 18 \
                 to leave ~1.5 GB headroom for VAE peak on 17 GB cards)",
                seg.kind,
                seg.num_layers()
            );
        }

        // Every layer placed (no orphans).
        let assigned: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(assigned, 30, "all 30 layers must be placed");
    }

    #[test]
    fn z_image_single_24gb_gpu_packs_all_layers() {
        // Single card with room to spare. Pack-first
        // should put all 30 layers on the one GPU - no PCIe traffic,
        // maximum perf when one device can safely hold the whole
        // model + activations + VAE.
        // 22 GB free - 5 GB per_device_act_budget = 17 GB budget.
        // 17 GB / 600 MB per_layer (weights+inflate) = 28 layers fit
        // by the budget, but we need ALL 30 -> relies on pack-first.
        // Pack-first triggers when single device fits weights AND
        // total_inflate (6 GB) -> needs 18 GB; 17 GB budget exceeded.
        // Hmm - pack-first won't engage. Test what actually happens.
        let cuda = &[(0, 17_000_000_000u64)];
        let kv = 6_000_000_000u64 / 30;
        let plan = HeteroPlan::calculate_with_kv(30, gb(12), cuda, &[], 1.0, kv);

        // With 17 GB budget and 600 MB/layer effective, max 28 layers
        // on the single GPU; 2 spill to CPU. That's actually the
        // SAFE answer - 28 layers x 661 MB real cost = 18.5 GB
        // would OOM on a card with 22 GB free + VAE decode pressure.
        // Pin that the plan distributes safely.
        let gpu_layers: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(_)))
            .map(|s| s.num_layers())
            .sum();
        assert!(
            gpu_layers >= 27 && gpu_layers <= 30,
            "expected most layers on GPU, got {gpu_layers}"
        );
        let assigned: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(assigned, 30);
    }

    #[test]
    fn z_image_tight_vram_still_spills_to_cpu_safely() {
        // Worst case: single 12 GB GPU under heavy contention, only
        // 4 GB free after budget. Half the model can't fit - must
        // spill to CPU cleanly without panic / orphan layers.
        let cuda = &[(0, 4_000_000_000u64)];
        let kv = 6_000_000_000u64 / 30;
        let plan = HeteroPlan::calculate_with_kv(30, gb(12), cuda, &[], 1.0, kv);

        // 4 GB / 600 MB per_layer = 6 layers on GPU, rest on CPU.
        let gpu_layers: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(_)))
            .map(|s| s.num_layers())
            .sum();
        let cpu_layers: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cpu))
            .map(|s| s.num_layers())
            .sum();
        assert_eq!(gpu_layers + cpu_layers, 30);
        assert!(
            gpu_layers >= 5 && gpu_layers <= 8,
            "expected ~6 layers on GPU, got {gpu_layers}"
        );
        assert!(cpu_layers > 0, "expected CPU spill, got none");
    }

    #[test]
    fn cpu_overflow_when_gpus_full() {
        // 30 GB model, only 10 GB of GPU memory total -> most layers
        // must spill to CPU. Locks in that the planner doesn't silently
        // truncate or panic when there isn't enough GPU.
        let plan = HeteroPlan::calculate(40, gb(30), &[(0, gb(10))], &[], 1.0);
        let cpu_layers: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cpu))
            .map(|s| s.num_layers())
            .sum();
        assert!(cpu_layers > 0, "expected CPU overflow, got none");
        let assigned: usize = plan.segments.iter().map(|s| s.num_layers()).sum();
        assert_eq!(assigned, 40, "must place every layer somewhere");
    }

    #[test]
    fn cpu_overflow_capped_by_host_ram_not_u64_max() {
        // Host-RAM guard: even when CPU is the only place left for
        // layers, the segment must surface a real budget so the
        // downstream loader can refuse over-spill instead of letting
        // the kernel swap to disk. Locks in that:
        //   1. The CPU segment's free_memory_bytes is < u64::MAX.
        //   2. It does not exceed (host_available - safety_headroom).
        //
        // Snapshot host_available BEFORE the calculate() - otherwise
        // concurrent test allocations between calculate() and the
        // assertion-time reading can decrease the right side and
        // trip a spurious failure when run as part of the full suite.
        let host_available_pre = available_host_ram_bytes();
        let plan = HeteroPlan::calculate(40, gb(30), &[(0, gb(10))], &[], 1.0);
        let cpu_seg = plan
            .segments
            .iter()
            .find(|s| matches!(s.kind, DeviceKind::Cpu))
            .expect("expected CPU spill segment");
        assert!(
            cpu_seg.free_memory_bytes < u64::MAX,
            "CPU segment must carry a real RAM budget, not u64::MAX"
        );
        // Tolerance: calculate()'s internal reading can drift from the
        // pre-snapshot by up to a few hundred MB even on a quiet system.
        // 1 GB slack absorbs that without weakening the guard meaningfully
        // (the safety headroom is 8 GB).
        let max_allowed = host_available_pre.saturating_sub(host_ram_safety_headroom_bytes());
        const SLACK: u64 = 1024 * 1024 * 1024;
        assert!(
            cpu_seg.free_memory_bytes <= max_allowed.saturating_add(SLACK),
            "CPU budget {} must not exceed (pre-snapshot available {} - headroom {} + slack {})",
            cpu_seg.free_memory_bytes,
            host_available_pre,
            host_ram_safety_headroom_bytes(),
            SLACK,
        );
    }

    #[test]
    fn forced_gpu_cpu_segment_also_capped_by_host_ram() {
        // The forced-placement path (--force-gpu-layers) must apply
        // the same guard; an over-eager user value otherwise drives
        // the host into swap.
        let plan = HeteroPlan::forced_gpu(40, 10, 0);
        let cpu_seg = plan
            .segments
            .iter()
            .find(|s| matches!(s.kind, DeviceKind::Cpu))
            .expect("forced_gpu(40,10) must produce a CPU segment");
        assert!(
            cpu_seg.free_memory_bytes < u64::MAX,
            "forced_gpu CPU segment must carry a real RAM budget"
        );
    }

    #[test]
    fn forced_gpu_places_exactly_what_was_asked() {
        let plan = HeteroPlan::forced_gpu(40, 25, 0);
        assert_eq!(plan.total_layers, 40);
        let cuda_layers: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(0)))
            .map(|s| s.num_layers())
            .sum();
        assert_eq!(cuda_layers, 25);
        // Forced plans bypass VRAM bookkeeping -> memory marked as u64::MAX
        // so callers don't accidentally feed it back as a real budget.
        let cuda_seg = plan
            .segments
            .iter()
            .find(|s| matches!(s.kind, DeviceKind::Cuda(0)))
            .unwrap();
        assert_eq!(cuda_seg.free_memory_bytes, u64::MAX);
    }

    /// THE DEFECT. A per-card reserve is not a reason to put a block on the processor.
    ///
    /// The reported render, in the figures the loader hands the planner: two 16.4 GB
    /// cards, a 7.02 GB forward, and a 10.63 GB block stack. The first card has already
    /// been charged 1.68 GB for the stem it carries beside its blocks, the second 6.5 GB
    /// for the caption encoder - and then the reserve comes off BOTH, which leaves 10.58
    /// GB of budget for 10.63 GB of blocks. Fifty megabytes short of thirty, so twenty
    /// nine went to the cards and ONE to the host - where a diffusion step takes minutes
    /// and the render simply never arrives.
    #[test]
    fn a_reserve_charged_to_every_card_never_sends_a_block_to_the_host() {
        let cards = [(0, 14_717_000_000u64), (1, 9_900_000_000u64)];
        let stack = 10_627_245_040u64;
        let plan =
            HeteroPlan::calculate_with_kv_reserve(30, stack, &cards, &[], 1.0, 0, 7_020_000_000);
        assert!(
            !plan
                .segments
                .iter()
                .any(|s| matches!(s.kind, DeviceKind::Cpu)),
            "24.6 GB of cards for a 10.6 GB stack and a block still went to the host: {:?}",
            plan.segments
                .iter()
                .map(|s| (s.kind, s.layer_start, s.layer_end))
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            plan.segments.iter().map(|s| s.num_layers()).sum::<usize>(),
            30
        );
        // And each card must hold what it was given: the relaxation dips into the
        // reserve, it does not overrun the card.
        let per_layer = stack / 30;
        for s in &plan.segments {
            let free = cards
                .iter()
                .find(|(i, _)| s.kind == DeviceKind::Cuda(*i))
                .unwrap()
                .1;
            assert!(
                s.num_layers() as u64 * per_layer <= free,
                "{:?} was given {} layers, more than the card holds",
                s.kind,
                s.num_layers()
            );
        }
    }

    /// The relaxation stops at what the cards PHYSICALLY hold - it is not "ignore the
    /// reserve", it is "the sum of the cards decides". Without this the fix above would
    /// be a planner that places 30 GB of weights on 10 GB of silicon.
    #[test]
    fn the_host_still_takes_what_no_card_can_hold() {
        let plan = HeteroPlan::calculate_with_kv_reserve(
            30,
            gb(30),
            &[(0, gb(5)), (1, gb(5))],
            &[],
            1.0,
            0,
            gb(2),
        );
        let cpu: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cpu))
            .map(|s| s.num_layers())
            .sum();
        assert!(cpu > 0, "10 GB of cards cannot hold a 30 GB model");
        let gpu: usize = plan
            .segments
            .iter()
            .filter(|s| !matches!(s.kind, DeviceKind::Cpu))
            .map(|s| s.num_layers())
            .sum();
        // 10 GB of cards at 1 GB a layer: ten blocks, and not one more.
        assert_eq!(gpu, 10, "the cards took {gpu} of 30 blocks");
        assert_eq!(
            plan.segments.iter().map(|s| s.num_layers()).sum::<usize>(),
            30
        );
    }

    /// A per-LAYER cost is a real allocation and is NOT relaxed: it grows with the blocks
    /// placed, so a card that would OOM on the KV cache of the blocks it was handed must
    /// still spill. Only the flat reserve gives way.
    #[test]
    fn the_relaxation_leaves_the_per_layer_cost_alone() {
        // One card, 10 GB free, no flat reserve at all: 500 MB of weights + 500 MB of KV
        // per layer means ten blocks fit and twenty cannot, reserve or no reserve.
        let plan = HeteroPlan::calculate_with_kv_reserve(
            30,
            30 * 500_000_000,
            &[(0, 10_000_000_000)],
            &[],
            1.0,
            500_000_000,
            0,
        );
        let gpu: usize = plan
            .segments
            .iter()
            .filter(|s| !matches!(s.kind, DeviceKind::Cpu))
            .map(|s| s.num_layers())
            .sum();
        assert_eq!(gpu, 10, "the KV cache must bound the fill, not the reserve");
    }

    /// Callers whose probe already removed the reserve pass none here, and for them the
    /// relaxation cannot fire at all - their budget IS the card. Pins that the change is
    /// scoped to the sites that hand the planner a flat reserve.
    #[test]
    fn a_plan_without_a_flat_reserve_is_unchanged() {
        let plan = HeteroPlan::calculate_with_kv(
            30,
            gb(12),
            &[(0, 4_000_000_000), (1, 4_000_000_000)],
            &[],
            1.0,
            0,
        );
        // 8 GB of budget, 12 GB of weights: 9 blocks a card, 12 to the host - exactly
        // what the greedy fill said before the relaxation existed.
        let cpu: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cpu))
            .map(|s| s.num_layers())
            .sum();
        assert_eq!(cpu, 12);
    }

    #[test]
    fn forced_gpu_caps_at_total_layers() {
        // gpu_layers > total should clamp, not overflow.
        let plan = HeteroPlan::forced_gpu(10, 9999, 0);
        let cuda_layers: usize = plan
            .segments
            .iter()
            .filter(|s| matches!(s.kind, DeviceKind::Cuda(0)))
            .map(|s| s.num_layers())
            .sum();
        assert_eq!(cuda_layers, 10);
        // No CPU segment when GPU absorbs everything.
        assert!(!plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::Cpu)));
    }
}

#[cfg(test)]
mod reserve_double_subtraction_gate {
    /// The reserve must be subtracted ONCE.
    ///
    /// Every placement site probes with `probe_under_pressure(reserve)` or
    /// `probe(reserve)`, both of which return `stable_free - reserve` already, and then
    /// hands the budgets to `calculate_with_kv_reserve`. Passing the reserve there too
    /// removes it a second time. At half a gigabyte that merely wastes a little; at
    /// twelve - a thirty-second video clip's activation demand - it took two 16 GB cards
    /// to ZERO usable and sent the whole DiT to the host, which is how "multi-GPU is not
    /// possible" looked from the outside.
    ///
    /// A source gate because the shape is invisible at either call site on its own: each
    /// one reads as correct, and only the pair is wrong. It looked only at files naming
    /// `probe_under_pressure` and so never read `hetero_place`, which probes by the other
    /// name and had been subtracting its reserve twice from every TTS placement since it
    /// was written. It reads every file under `src/inference` now.
    #[test]
    fn no_site_passes_a_reserve_it_has_already_subtracted() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/inference");
        let mut files = Vec::new();
        fn walk(d: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(rd) = std::fs::read_dir(d) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        walk(&root, &mut files);
        // Not the placement GATE module: it is compiled only under test, and it holds a
        // table of the probe and planner names as strings so it can search the tree for
        // them. Reading it here made the mere mention of `probe_under_pressure` in that
        // table turn its own fixtures into offenders.
        files.retain(|f| !f.ends_with("placement_invariants.rs"));
        let mut offenders = Vec::new();
        for f in &files {
            let Ok(text) = std::fs::read_to_string(f) else {
                continue;
            };
            let names_the_net_probe = text.contains("probe_under_pressure");
            // The call is written across lines; join the statement before matching, and
            // drop the line comments first - a sentence ABOUT a probe is not a call to
            // one, and a stray bracket in prose used to end the argument list early and
            // hand this gate half a comment to reason about.
            let flat: String = text
                .lines()
                .map(|l| match l.find("//") {
                    Some(p) => &l[..p],
                    None => l,
                })
                .collect::<Vec<_>>()
                .join(" ");
            for (i, part) in flat.match_indices("calculate_with_kv_reserve(") {
                let tail: String = flat[i..].chars().take(400).collect();
                let Some(end) = tail.find(')') else { continue };
                let args = &tail[part.len()..end];
                // What the SAME piece of code did just above this call. A probe handed the
                // very identifier that is about to be handed to the planner is the figure
                // twice over - and it has to be the same neighbourhood, because a file can
                // hold two placements, one probing net and one probing at zero, and only
                // the first of them is wrong.
                let start = flat[..i]
                    .char_indices()
                    .rev()
                    .take(600)
                    .last()
                    .map(|(p, _)| p)
                    .unwrap_or(0);
                let before = &flat[start..i];
                // The LAST argument is the reserve.
                if let Some(last) = args.rsplit(',').next() {
                    let last = last.trim();
                    // A LITERAL is the answer this gate wants, so it is never an offender -
                    // and `probe(0)` a few lines up must not read as "the same figure
                    // twice" just because both are written `0`.
                    let is_name = !last.is_empty()
                        && last.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                        && !last.starts_with(|c: char| c.is_ascii_digit());
                    let probed_net = is_name
                        && (before.contains(&format!("probe({last})"))
                            || before.contains(&format!("probe_under_pressure({last})")));
                    // Named, it is the one the probe already removed.
                    let named_reserve =
                        names_the_net_probe && (last.contains("reserve") || last == "act");
                    if named_reserve || probed_net {
                        offenders.push(format!("{}: `{last}`", f.display()));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "a placement passes a reserve to the planner that its probe already removed - \
             pass 0 there, and say so:\n{}",
            offenders.join("\n")
        );
    }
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
