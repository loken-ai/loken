//! A cached layer's decoded token, or the rows of a draft verify, as kernels alone, so that a
//! graph can record them.
//!
//! The layer's missing experts are computed by a thread of the host. The card hands it a
//! mailbox in page-locked memory (the router's choice of each row, the slots the cache served,
//! the rows' input), raises a request word, waits on a reply word with a kernel, and adds the
//! product the host left in the mailbox. Neither side returns to the code that launched it
//! between two kernels, which is what a recorded graph needs and what an eager decode pays a
//! round trip for.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::tensor::gpu_runtime::driver::sys::{self, CUresult};

use super::*;

fn check(what: &str, r: CUresult) -> Result<()> {
    if r == CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(crate::tensor::Error::msg(format!(
            "tier mailbox {what}: {r:?}"
        )))
    }
}

/// Page-locked host memory a card reads and writes through its own address.
///
/// Invariant: the memory is freed only once no work of the card can read it.
/// Every kernel and every graph replay that addresses it runs on the card's stream.
/// Drop waits for that stream, then frees the memory.
/// A card that does not answer keeps the memory: it is leaked, never freed under the card.
/// A graph that records its address holds it through `keep_while_recorded`, so the graph drops
/// first.
pub(crate) struct Mapped {
    host: *mut u8,
    device: u64,
    stream: Arc<crate::tensor::gpu_runtime::driver::CudaStream>,
}

unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    /// The host's pointer.
    pub(crate) fn host(&self) -> *mut u8 {
        self.host
    }

    /// The card's address.
    pub(crate) fn device(&self) -> u64 {
        self.device
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        if let Err(e) = self.stream.synchronize() {
            tracing::error!(
                "card-mapped host memory left allocated: its card did not finish: {e:?}"
            );
            return;
        }
        // SAFETY: allocated by `mapped` and freed once, after its card's stream finished.
        let r = unsafe { sys::cuMemFreeHost(self.host as *mut std::ffi::c_void) };
        if r != CUresult::CUDA_SUCCESS {
            tracing::error!("card-mapped host memory: free refused: {r:?}");
        }
    }
}

/// `bytes` of page-locked memory the card of `dev` addresses, zeroed.
pub(crate) fn mapped(dev: &Device, bytes: usize) -> Result<Mapped> {
    let cd = dev.as_cuda_device()?;
    cd.0.context()
        .bind_to_thread()
        .map_err(|e| crate::tensor::Error::msg(format!("bind context: {e:?}")))?;
    let mut host = std::ptr::null_mut();
    check("alloc", unsafe {
        sys::cuMemHostAlloc(
            &mut host,
            bytes,
            sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE,
        )
    })?;
    // The memory is owned from here: an error below frees it.
    let mut mem = Mapped {
        host: host as *mut u8,
        device: 0,
        stream: cd.0.card_stream().clone(),
    };
    unsafe { std::ptr::write_bytes(mem.host, 0, bytes) };
    check("map", unsafe {
        sys::cuMemHostGetDevicePointer_v2(&mut mem.device, host, 0)
    })?;
    Ok(mem)
}

/// The cache's table for the card: the slot each expert holds, or a negative number.
pub(super) struct SlotTable {
    host: *mut i32,
    device: u64,
    n: usize,
    /// Owns the memory `host` and `device` address.
    _mem: Mapped,
}

unsafe impl Send for SlotTable {}
unsafe impl Sync for SlotTable {}

impl SlotTable {
    fn new(dev: &Device, slot_of: &[i32]) -> Result<Self> {
        let mem = mapped(dev, 4 * slot_of.len().max(1))?;
        let table = Self {
            host: mem.host() as *mut i32,
            device: mem.device(),
            n: slot_of.len(),
            _mem: mem,
        };
        for (e, &s) in slot_of.iter().enumerate() {
            table.set(e, s);
        }
        Ok(table)
    }

    pub(super) fn set(&self, expert: usize, slot: i32) {
        debug_assert!(expert < self.n);
        unsafe { std::ptr::write_volatile(self.host.add(expert), slot) };
    }
}

/// What the card posts for a layer's request and the host answers: room for `rows_max` rows.
pub(super) struct Mailbox {
    host: *mut u8,
    device: u64,
    k: usize,
    hidden: usize,
    rows_max: usize,
    ids: usize,
    weights: usize,
    slots: usize,
    x: usize,
    product: usize,
    /// The late pairs: each one's index among the request's pairs, its expert's place in the
    /// transit room, and its weight.
    late_pairs: usize,
    late_experts: usize,
    late_weights: usize,
    /// Owns the memory `host` and `device` address; dropped after `Mailbox::drop` raised the
    /// abort word.
    _mem: Mapped,
}

unsafe impl Send for Mailbox {}
unsafe impl Sync for Mailbox {}

/// Offsets of the request, reply, abort and rows words, each on a line of its own: the card
/// writes the request and the rows, the host the other two.
const REQUEST: usize = 0;
const REPLY: usize = 64;
const ABORT: usize = 128;
const ROWS: usize = 192;
/// The number of late pairs: routed pairs whose expert the host copied into the transit room
/// for this request, which the card computes from there once the host has answered.
const LIVE: usize = 256;
/// The worker's heartbeat, advanced at every step it takes.
const HEART: usize = 320;
/// Nanoseconds a card waits on a heartbeat that does not move before it gives up: a `u64`.
const PATIENCE: usize = 384;
/// The number of the request whose wait gave up, written by the card; zero when none did.
const GAVE_UP: usize = 448;
const BODY: usize = 512;

fn line(bytes: usize) -> usize {
    bytes.div_ceil(64) * 64
}

/// The request as the host reads it, with the choice of each of its rows.
pub(super) struct Request {
    pub seq: u32,
    pub rows: usize,
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
    /// The slot the cache served each expert from, `u32::MAX` for a missing one.
    pub slots: Vec<u32>,
    pub x: Vec<f32>,
}

impl Mailbox {
    /// Room for `rows_max` rows of `k` pairs, and `products` rows of the host's product: one a
    /// row, or one a pair when the host answers each pair apart.
    fn new(
        dev: &Device,
        k: usize,
        hidden: usize,
        rows_max: usize,
        products: usize,
    ) -> Result<Self> {
        let pairs = rows_max * k;
        let ids = BODY;
        let weights = ids + line(4 * pairs);
        let slots = weights + line(4 * pairs);
        let x = slots + line(4 * pairs);
        let product = x + line(4 * hidden * rows_max);
        let late_pairs = product + line(4 * hidden * products);
        let late_experts = late_pairs + line(4 * pairs);
        let late_weights = late_experts + line(4 * pairs);
        let mem = mapped(dev, late_weights + line(4 * pairs))?;
        Ok(Self {
            host: mem.host(),
            device: mem.device(),
            _mem: mem,
            k,
            hidden,
            rows_max,
            ids,
            weights,
            slots,
            x,
            product,
            late_pairs,
            late_experts,
            late_weights,
        })
    }

    fn word(&self, at: usize) -> *mut u32 {
        unsafe { self.host.add(at) as *mut u32 }
    }

    fn dptr(&self, at: usize) -> u64 {
        self.device + at as u64
    }

    /// The request number the card last posted.
    pub(super) fn request(&self) -> u32 {
        unsafe { std::ptr::read_volatile(self.word(REQUEST)) }
    }

    /// The request, reply, abort and rows words, as they stand.
    fn words(&self) -> [u32; 4] {
        [REQUEST, REPLY, ABORT, ROWS].map(|at| unsafe { std::ptr::read_volatile(self.word(at)) })
    }

    /// The posted request, once its number is read: the card writes the body before the number.
    pub(super) fn read(&self) -> Request {
        loop {
            let seq = self.request();
            std::sync::atomic::fence(Ordering::Acquire);
            let rows = (unsafe { std::ptr::read_volatile(self.word(ROWS)) } as usize)
                .clamp(1, self.rows_max);
            let pairs = rows * self.k;
            let at = |off: usize| unsafe { self.host.add(off) };
            let ids = unsafe { std::slice::from_raw_parts(at(self.ids) as *const u32, pairs) };
            let weights =
                unsafe { std::slice::from_raw_parts(at(self.weights) as *const f32, pairs) };
            let slots = unsafe { std::slice::from_raw_parts(at(self.slots) as *const u32, pairs) };
            let x =
                unsafe { std::slice::from_raw_parts(at(self.x) as *const f32, self.hidden * rows) };
            let read = Request {
                seq,
                rows,
                ids: ids.to_vec(),
                weights: weights.to_vec(),
                slots: slots.to_vec(),
                x: x.to_vec(),
            };
            // A request posted over this one while it was read: read the newer.
            std::sync::atomic::fence(Ordering::Acquire);
            if self.request() == seq {
                return read;
            }
        }
    }

    /// Leave `product`, one row per row of the request, for the card and raise the reply word
    /// to `seq`.
    /// How many values of the last request's rows and of the host's product are not finite,
    /// over the rows the request named: `(rows, x not finite, product not finite)`.
    pub(super) fn finite_report(&self) -> (usize, usize, usize) {
        let rows =
            (unsafe { std::ptr::read_volatile(self.word(ROWS)) } as usize).clamp(1, self.rows_max);
        let count = |off: usize, n: usize| unsafe {
            std::slice::from_raw_parts(self.host.add(off) as *const f32, n)
                .iter()
                .filter(|v| !v.is_finite())
                .count()
        };
        (
            rows,
            count(self.x, self.hidden * rows),
            count(self.product, self.hidden * rows),
        )
    }

    /// Leave each pair's row of the host's product at the pair's place, for the card, and raise
    /// the reply word to `seq`.
    pub(super) fn answer_pairs(&self, pairs: &[usize], rows: &[f32], seq: u32) {
        let hidden = self.hidden;
        debug_assert!(pairs.iter().all(|&p| p < self.rows_max * self.k));
        for (j, &p) in pairs.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rows[j * hidden..].as_ptr(),
                    (self.host.add(self.product) as *mut f32).add(p * hidden),
                    hidden,
                );
            }
        }
        std::sync::atomic::fence(Ordering::Release);
        unsafe { std::ptr::write_volatile(self.word(REPLY), seq) };
    }
    pub(super) fn answer(&self, product: &[f32], seq: u32) {
        debug_assert!(product.len() <= self.hidden * self.rows_max);
        unsafe {
            std::ptr::copy_nonoverlapping(
                product.as_ptr(),
                self.host.add(self.product) as *mut f32,
                product.len(),
            );
        }
        std::sync::atomic::fence(Ordering::Release);
        unsafe { std::ptr::write_volatile(self.word(REPLY), seq) };
    }

    /// The late pairs of the request being answered, before its answer: `(pair, place, weight)`
    /// each, the place being the expert's in the transit room. The kernels read the pairs and
    /// their places in the order given, and a pair's weight at the pair's own index.
    pub(super) fn hand_late(&self, late: &[(u32, u32, f32)]) {
        debug_assert!(late.len() <= self.rows_max * self.k);
        unsafe {
            let pairs = self.host.add(self.late_pairs) as *mut u32;
            let experts = self.host.add(self.late_experts) as *mut u32;
            let weights = self.host.add(self.late_weights) as *mut f32;
            for (i, &(pair, place, weight)) in late.iter().enumerate() {
                pairs.add(i).write(pair);
                experts.add(i).write(place);
                weights.add(pair as usize).write(weight);
            }
            std::ptr::write_volatile(self.word(LIVE), late.len() as u32);
        }
    }

    /// Raise the reply word to `seq`, for a request that needs no product.
    pub(super) fn raise(&self, seq: u32) {
        std::sync::atomic::fence(Ordering::Release);
        unsafe { std::ptr::write_volatile(self.word(REPLY), seq) };
    }

    /// One more beat of the worker.
    fn beat(&self) {
        let heart = self.word(HEART);
        unsafe { std::ptr::write_volatile(heart, std::ptr::read_volatile(heart).wrapping_add(1)) };
    }

    /// Lets a card wait `ns` on a heartbeat that does not move.
    fn set_patience(&self, ns: u64) {
        unsafe { std::ptr::write_volatile(self.host.add(PATIENCE) as *mut u64, ns) };
    }

    /// The number of the request whose wait gave up on the worker, if one did.
    fn gave_up(&self) -> Option<u32> {
        let seq = unsafe { std::ptr::read_volatile(self.word(GAVE_UP)) };
        (seq != 0).then_some(seq)
    }

    /// Release a card waiting for an answer that is not coming.
    pub(super) fn abort(&self) {
        unsafe { std::ptr::write_volatile(self.word(ABORT), 1) };
    }

    /// Let the card wait for its answers again.
    fn clear_abort(&self) {
        unsafe { std::ptr::write_volatile(self.word(GAVE_UP), 0) };
        unsafe { std::ptr::write_volatile(self.word(ABORT), 0) };
    }
}

/// A card still waiting on the mailbox is released before its memory goes: the card's stream
/// can then finish, which the memory's own drop waits for.
impl Drop for Mailbox {
    fn drop(&mut self) {
        self.abort();
    }
}

/// What the requests of every layer cost the host, since the load.
struct WorkerStats {
    requests: std::sync::atomic::AtomicU64,
    ns: std::sync::atomic::AtomicU64,
    /// Requests with a missing expert, the experts they were missing, and the nanoseconds their
    /// products took.
    missed: std::sync::atomic::AtomicU64,
    missing: std::sync::atomic::AtomicU64,
    product_ns: std::sync::atomic::AtomicU64,
    /// Of the products' nanoseconds: readying the rows and the routing, the gate and up
    /// projections, the down projection and the sum per row.
    prep_ns: std::sync::atomic::AtomicU64,
    gate_up_ns: std::sync::atomic::AtomicU64,
    down_ns: std::sync::atomic::AtomicU64,
    /// Experts copied into a slot.
    promotions: std::sync::atomic::AtomicU64,
    /// Missing experts the transit room took.
    transit: std::sync::atomic::AtomicU64,
    /// Requests of one row and of several, and those of each that missed.
    rows_one: std::sync::atomic::AtomicU64,
    rows_many: std::sync::atomic::AtomicU64,
    missed_one: std::sync::atomic::AtomicU64,
    missed_many: std::sync::atomic::AtomicU64,
    /// Of the one-row requests: the experts they routed to, those the request before routed to
    /// as well, the experts a guess named from the missing set before, and those of them that
    /// were missing.
    ahead_routed: std::sync::atomic::AtomicU64,
    ahead_shared: std::sync::atomic::AtomicU64,
    ahead_guessed: std::sync::atomic::AtomicU64,
    ahead_right: std::sync::atomic::AtomicU64,
    /// Experts queued a layer ahead, and those the layer's request used.
    ahead_queued: std::sync::atomic::AtomicU64,
    ahead_used: std::sync::atomic::AtomicU64,
    /// Requests whose transit copies did not land within their bound.
    copies_late: std::sync::atomic::AtomicU64,
}

/// What the one-row requests have shown of the experts fetched a layer ahead.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AheadReport {
    /// Share of a token's experts the token before also routed to.
    pub shared: f64,
    /// Share of the guess named from the missing set before that was missing.
    pub guessed_right: f64,
    /// Experts queued a layer ahead, and those the layer's request used.
    pub queued: u64,
    pub used: u64,
}

/// What the requests of every layer have shown, since the load.
pub fn ahead_report() -> AheadReport {
    let part = |a: &std::sync::atomic::AtomicU64, b: &std::sync::atomic::AtomicU64| {
        a.load(Ordering::Relaxed) as f64 / b.load(Ordering::Relaxed).max(1) as f64
    };
    AheadReport {
        shared: part(&WORKER.ahead_shared, &WORKER.ahead_routed),
        guessed_right: part(&WORKER.ahead_right, &WORKER.ahead_guessed),
        queued: WORKER.ahead_queued.load(Ordering::Relaxed),
        used: WORKER.ahead_used.load(Ordering::Relaxed),
    }
}

/// Whether a test forces the fetch ahead: `0` follows the measures, `1` never, `2` always.
#[cfg(test)]
pub(super) static AHEAD_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// One more expert landed in a slot of some layer.
pub(super) fn note_promotion() {
    WORKER.promotions.fetch_add(1, Ordering::Relaxed);
}

static WORKER: WorkerStats = WorkerStats {
    requests: std::sync::atomic::AtomicU64::new(0),
    ns: std::sync::atomic::AtomicU64::new(0),
    missed: std::sync::atomic::AtomicU64::new(0),
    missing: std::sync::atomic::AtomicU64::new(0),
    product_ns: std::sync::atomic::AtomicU64::new(0),
    prep_ns: std::sync::atomic::AtomicU64::new(0),
    gate_up_ns: std::sync::atomic::AtomicU64::new(0),
    down_ns: std::sync::atomic::AtomicU64::new(0),
    promotions: std::sync::atomic::AtomicU64::new(0),
    transit: std::sync::atomic::AtomicU64::new(0),
    rows_one: std::sync::atomic::AtomicU64::new(0),
    rows_many: std::sync::atomic::AtomicU64::new(0),
    missed_one: std::sync::atomic::AtomicU64::new(0),
    missed_many: std::sync::atomic::AtomicU64::new(0),
    ahead_routed: std::sync::atomic::AtomicU64::new(0),
    ahead_shared: std::sync::atomic::AtomicU64::new(0),
    ahead_guessed: std::sync::atomic::AtomicU64::new(0),
    ahead_right: std::sync::atomic::AtomicU64::new(0),
    ahead_queued: std::sync::atomic::AtomicU64::new(0),
    ahead_used: std::sync::atomic::AtomicU64::new(0),
    copies_late: std::sync::atomic::AtomicU64::new(0),
};

/// The steps of a request the worker names in its heartbeat, by index.
const STEPS: [&str; 8] = [
    "waiting for a request",
    "reading a request",
    "counting the routing",
    "copying experts into the transit room",
    "computing the missing experts on the host",
    "waiting for the transit copies to land",
    "answering",
    "queueing promotions",
];
const IDLE: usize = 0;
const READING: usize = 1;
const COUNTING: usize = 2;
const TO_TRANSIT: usize = 3;
const ON_HOST: usize = 4;
const LANDING: usize = 5;
const ANSWERING: usize = 6;
const PROMOTING: usize = 7;

/// How many times the longest request the worker is known to take a request may go unanswered,
/// with the worker making no progress, before the worker counts as stalled.
const STALL_MARGIN: u64 = 64;

/// How many times the watchdog looks within one stall bound.
const LOOKS_A_BOUND: u32 = 4;

/// The heartbeat of a card's tier worker and what stands when it stalled or failed: the
/// worker writes the beat, its watchdog and the decode read it.
pub(super) struct Health {
    epoch: std::time::Instant,
    /// Nanoseconds from `epoch` to the worker's last step.
    beat: AtomicU64,
    /// The worker's layer, as its place in the list it serves, and its step, at the last beat.
    tier: AtomicUsize,
    step: AtomicUsize,
    /// Nanoseconds the longest request the worker answered took.
    longest: AtomicU64,
    /// Why the card's mailboxes were released, and the beat at that time.
    failure: Mutex<Option<(String, u64)>>,
    /// The worker thread returned: what it released stays released.
    exited: AtomicBool,
    /// Each recorded layer's place in the worker's list, its mailbox and the request the
    /// worker last answered there.
    mails: Vec<(usize, Arc<Mailbox>, Arc<AtomicU32>)>,
    /// Nanoseconds the widest request takes at the host's pace for one expert, timed as the
    /// worker started; zero where the layers' paces were known then.
    probed: u64,
    /// The thread that queues the worker's copies and waits for them.
    copies: CopyThread,
}

impl Health {
    fn new(
        mails: Vec<(usize, Arc<Mailbox>, Arc<AtomicU32>)>,
        probed: u64,
        copies: CopyThread,
    ) -> Self {
        Self {
            epoch: std::time::Instant::now(),
            beat: AtomicU64::new(0),
            tier: AtomicUsize::new(0),
            step: AtomicUsize::new(IDLE),
            longest: AtomicU64::new(0),
            failure: Mutex::new(None),
            exited: AtomicBool::new(false),
            mails,
            probed,
            copies,
        }
    }

    fn now(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    /// The worker is at `step` of the request of its layer `tier`.
    fn beat(&self, tier: usize, step: usize) {
        self.tier.store(tier, Ordering::Relaxed);
        self.step.store(step, Ordering::Relaxed);
        self.beat.store(self.now(), Ordering::Release);
    }

    /// The worker runs: every mailbox's heartbeat moves.
    fn pulse(&self) {
        for (_, m, _) in &self.mails {
            m.beat();
        }
    }

    /// Lets every waiting card wait `ns` on a heartbeat that does not move.
    fn set_patience(&self, ns: u64) {
        for (_, m, _) in &self.mails {
            m.set_patience(ns);
        }
    }

    /// A request of `ns` was answered.
    fn answered(&self, ns: u64) {
        self.longest.fetch_max(ns, Ordering::Relaxed);
    }

    /// The first layer with a request posted and not answered: its place in the worker's list,
    /// its mailbox and the request's number.
    fn pending(&self) -> Option<(usize, &Mailbox, u32)> {
        self.mails.iter().find_map(|(i, m, done)| {
            let seq = m.request();
            (seq != done.load(Ordering::Relaxed)).then_some((*i, &**m, seq))
        })
    }

    /// Release every waiting card and keep `why` for the decode, unless a failure stands.
    fn fail(&self, why: String) {
        let mut f = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if f.is_none() {
            *f = Some((why, self.beat.load(Ordering::Acquire)));
        }
        for (_, m, _) in &self.mails {
            m.abort();
        }
    }

    /// Why the card's mailboxes stand released, if they do.
    /// A wait that gave up on the worker's heartbeat releases them.
    pub(super) fn failure(&self) -> Option<String> {
        let stands = self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|(why, _)| why.clone());
        if stands.is_some() {
            return stands;
        }
        let (at, seq) = self
            .mails
            .iter()
            .find_map(|(i, m, _)| m.gave_up().map(|seq| (*i, seq)))?;
        let why = format!(
            "a card gave up on request {seq} of layer {at}: the tier worker's heartbeat stopped"
        );
        tracing::error!("expert tier: {why}; the card's mailboxes are released");
        self.fail(why);
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|(why, _)| why.clone())
    }

    /// Before a token runs through the card's layers: an error while a failure stands. A stall
    /// is lifted once the worker has moved on since and answered every request posted: the
    /// card's stream is waited for, so no wait of the failed step reads the cleared word.
    pub(super) fn check(&self, dev: &Device) -> Result<()> {
        let mut f = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        let Some((why, at)) = f.as_ref() else {
            return Ok(());
        };
        let moved = self.beat.load(Ordering::Acquire) > *at;
        if self.exited.load(Ordering::Acquire)
            || !moved
            || self.pending().is_some()
            || crate::tensor::cuda_ext::capture_active(dev)
        {
            crate::tensor::bail!("expert tier: {why}");
        }
        dev.as_cuda_device()?
            .0
            .stream()
            .synchronize()
            .map_err(|e| crate::tensor::Error::msg(format!("expert tier: {e:?}")))?;
        for (_, m, _) in &self.mails {
            m.clear_abort();
        }
        tracing::warn!("expert tier: the worker serves again after: {why}");
        *f = None;
        Ok(())
    }

    /// Nanoseconds a request may go unanswered while the worker does not move: [`STALL_MARGIN`]
    /// times the longest of the longest request it answered, the longest any of `tiers` takes
    /// at the paces measured, and the widest request at the pace timed as the worker started.
    /// The bound holds from the first request on: one of the three is measured by then.
    fn bound(&self, tiers: &[(String, Arc<LayerTier>)]) -> u64 {
        let paced = tiers
            .iter()
            .map(|(_, t)| t.longest_request_ns())
            .fold(0, u64::max);
        self.longest
            .load(Ordering::Relaxed)
            .max(paced)
            .max(self.probed)
            .max(1)
            .saturating_mul(STALL_MARGIN)
    }

    /// Nanoseconds a request of `tier` may wait for its copies to `count` places of the
    /// transit room before the host computes those experts: [`STALL_MARGIN`] times their time
    /// at the slower of the copy and host paces measured for requests of `rows`.
    /// Where neither pace is known, the bound of a whole request of `tier`.
    fn copy_bound(&self, tier: &LayerTier, count: usize, rows: usize) -> u64 {
        let host = f64::from_bits(tier.host_us[super::pace_class(rows)].load(Ordering::Relaxed));
        let copy = tier.transit_room().1;
        let us = copy.max(host) * count as f64;
        if us > 0.0 {
            return ((us * 1e3) as u64).max(1).saturating_mul(STALL_MARGIN);
        }
        tier.longest_request_ns()
            .max(self.longest.load(Ordering::Relaxed))
            .max(self.probed)
            .max(1)
            .saturating_mul(STALL_MARGIN)
    }
}

/// What selects the kernels a recorded request of a layer launches.
///
/// The fields are the values the launch sites branch on.
/// A launch site that branches on another value adds it here.
#[derive(Clone, PartialEq, Eq, Hash)]
struct GraphKernels {
    /// The formats of the card's stacks and of the transit room's, gate, up and down.
    card: [crate::tensor::quantized::GgmlDType; 3],
    transit: Option<[crate::tensor::quantized::GgmlDType; 3]>,
    /// The formats the exact kernels read, gate and down.
    exact: Option<(super::exact::Fmt, super::exact::Fmt)>,
    /// Whether the extra slots are read through the tier's table.
    extra: bool,
    /// Whether the missing experts are split between the transit room and the host.
    splits: bool,
    hidden: usize,
    inner: usize,
    k: usize,
    rows_max: usize,
}

/// The kinds of recorded requests whose kernels are loaded, for each live context.
static LOADED: Mutex<
    Vec<(
        std::sync::Weak<crate::tensor::gpu_runtime::driver::CudaContext>,
        std::collections::HashSet<GraphKernels>,
    )>,
> = Mutex::new(Vec::new());

/// `f` over the kinds loaded on `ctx`.
fn loaded_on<T>(
    ctx: &Arc<crate::tensor::gpu_runtime::driver::CudaContext>,
    f: impl FnOnce(&mut std::collections::HashSet<GraphKernels>) -> T,
) -> T {
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    loaded.retain(|(c, _)| c.strong_count() > 0);
    let at = match loaded
        .iter()
        .position(|(c, _)| c.upgrade().is_some_and(|c| Arc::ptr_eq(&c, ctx)))
    {
        Some(at) => at,
        None => {
            loaded.push((Arc::downgrade(ctx), Default::default()));
            loaded.len() - 1
        }
    };
    f(&mut loaded[at].1)
}

/// A layer's decoded rows between the post of their request and the wait for the answer.
pub(crate) struct GraphPending {
    /// The card's pairs' rows; `None` when the exact launches keep them in their rooms.
    card: Option<Tensor>,
    /// The rows' input, which the late experts read.
    x: Tensor,
    /// The router's weights, which the exact launches of the late pairs read.
    weights: Tensor,
    rows: usize,
    k: usize,
    hidden: usize,
    dev: Device,
}

/// A layer's side of the graph decode: the mailbox, the buffers the kernels write on the card,
/// the rows they have room for, and the number of the last request the host answered.
pub(super) struct GraphSide {
    mail: Arc<Mailbox>,
    counter: Tensor,
    slots: Tensor,
    weights: Tensor,
    rows_max: usize,
    done: Arc<AtomicU32>,
    /// The health of the worker that answers this layer, once one is started.
    health: OnceLock<Arc<Health>>,
    /// Around the copies of a request's late experts into the transit room.
    upload_start: crate::tensor::gpu_runtime::driver::CudaEvent,
    upload_end: crate::tensor::gpu_runtime::driver::CudaEvent,
    /// Recorded on the copy stream when the experts fetched for this layer before its request
    /// are queued.
    ahead_end: crate::tensor::gpu_runtime::driver::CudaEvent,
    /// The buffers of the exact launches, for a layer that has them.
    exact: Option<super::exact::GraphRooms>,
    /// For a layer without exact kernels: the slot each pair reads, all ones for a missing
    /// expert, and the pairs in the router's order, `0..` the most a request carries.
    card_slots: Option<Tensor>,
    order: Option<Tensor>,
}

impl LayerTier {
    /// The mailbox as it stands, for a wait that lasts: the request, reply, abort and rows
    /// words, what the worker served, and the card's counter read over the copy stream.
    pub fn mailbox_state(&self) -> Option<String> {
        let g = self.graph.get()?;
        let [request, reply, abort, rows] = g.mail.words();
        let done = g.done.load(Ordering::Relaxed);
        let counter = (|| -> Result<[u32; 2]> {
            use crate::tensor::gpu_runtime::driver::DevicePtr;
            let (storage, layout) = g.counter.storage_and_layout();
            let crate::tensor::StorageView::Cuda(c) = &*storage else {
                crate::tensor::bail!("the counter is on the card");
            };
            let slice = c.as_cuda_slice::<u32>()?;
            let src = slice.device_ptr(slice.stream()).0 + (layout.start_offset() * 4) as u64;
            let mut out = [0u32; 2];
            unsafe {
                crate::tensor::gpu_runtime::driver::result::memcpy_dtoh_async(
                    &mut out,
                    src,
                    self.copy.cu_stream(),
                )
                .map_err(|e| crate::tensor::Error::msg(format!("counter read: {e:?}")))?;
            }
            self.copy
                .synchronize()
                .map_err(|e| crate::tensor::Error::msg(format!("counter read: {e:?}")))?;
            Ok(out)
        })();
        let (fr, fx, fp) = g.mail.finite_report();
        Some(format!(
            "request {request} reply {reply} abort {abort} rows {rows} served {done} counter {:?}, last rows {fr}: x not finite {fx}, product not finite {fp}",
            counter.ok()
        ))
    }

    /// Nanoseconds the widest request of this layer takes when every pair misses, at the pace
    /// of one expert computed on the host now. Zero for a layer without a recorded decode.
    fn probe_request_ns(&self) -> Result<u64> {
        let Some(g) = self.graph.get() else {
            return Ok(0);
        };
        let x = vec![0f32; g.mail.hidden];
        let pair = [(0usize, 0u32, 0f32)];
        let t = std::time::Instant::now();
        match &self.exact {
            Some(exact) => {
                super::exact::host_pairs(exact, &self.host, &x, &pair)?;
            }
            None => {
                self.host_product(&x, 1, &pair)?;
            }
        }
        let one = (t.elapsed().as_nanos() as u64).max(1);
        Ok(one.saturating_mul((g.rows_max * g.mail.k) as u64))
    }

    /// Nanoseconds the widest request of this layer takes when every pair misses, at the slower
    /// of the paces measured for a host product and a copy of an expert, the copy at the card's
    /// measured rate while no copy is timed. Zero before any is known.
    fn longest_request_ns(&self) -> u64 {
        let Some(g) = self.graph.get() else {
            return 0;
        };
        let mut us = [&self.host_us, &self.upload_us]
            .iter()
            .flat_map(|c| c.iter())
            .map(|c| f64::from_bits(c.load(Ordering::Relaxed)))
            .fold(0f64, f64::max);
        if let Some(rate) = self
            .stage
            .as_ref()
            .map(|s| s.stager.bandwidth)
            .filter(|&r| r > 0.0)
        {
            us = us.max(self.expert_bytes.iter().sum::<usize>() as f64 / rate);
        }
        (us * 1e3 * (g.rows_max * g.mail.k) as f64) as u64
    }

    /// An error while the worker serving this layer's recorded decode stands stalled or failed.
    pub(super) fn health_check(&self) -> Result<()> {
        match self.graph.get().and_then(|g| g.health.get()) {
            Some(h) => h.check(&self.dev),
            None => Ok(()),
        }
    }

    /// Let the decoded token of `moe`, this layer's experts, and the rows of a verify up to
    /// `rows_max`, run as kernels alone, served by a [`TierWorker`].
    pub(super) fn enable_graph(&self, moe: &MoeWeights, rows_max: usize) -> Result<()> {
        let hidden = self.host[0].shape().dims()[2];
        let k = moe.n_experts_used;
        // The plan kernel looks the choices up with one thread per routed pair.
        let rows_max = rows_max.max(1);
        if self.graph.get().is_some()
            || self.resident
            || rows_max * k > crate::inference::moe_cuda::tier_graph::PLAN_PAIRS
        {
            return Ok(());
        }
        let host = Device::Cpu;
        let dev = &self.dev;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let table = Arc::new(SlotTable::new(dev, &st.slot_of)?);
        st.table = Some(table.clone());
        drop(st);
        let pairs = rows_max * k;
        let exact = match &self.exact {
            Some(e) => Some(super::exact::GraphRooms::new(dev, e, rows_max, k)?),
            None => None,
        };
        let products = if exact.is_some() { pairs } else { rows_max };
        let (card_slots, order) = match exact {
            Some(_) => (None, None),
            None => (
                Some(Tensor::from_vec(vec![0u32; pairs], (pairs,), &host)?.to_device(dev)?),
                Some(
                    Tensor::from_vec((0..pairs as u32).collect::<Vec<_>>(), (pairs,), &host)?
                        .to_device(dev)?,
                ),
            ),
        };
        let side = GraphSide {
            mail: Arc::new(Mailbox::new(dev, k, hidden, rows_max, products)?),
            counter: Tensor::from_vec(vec![0u32; 2], (2,), &host)?.to_device(dev)?,
            slots: Tensor::from_vec(vec![0u32; pairs], (pairs,), &host)?.to_device(dev)?,
            weights: Tensor::from_vec(vec![0f32; pairs], (1, pairs), &host)?.to_device(dev)?,
            rows_max,
            done: Arc::new(AtomicU32::new(0)),
            health: OnceLock::new(),
            upload_start: super::timed_event(dev)?,
            upload_end: super::timed_event(dev)?,
            ahead_end: super::timed_event(dev)?,
            exact,
            card_slots,
            order,
        };
        let _ = self.graph.set(side);
        // A layer without exact kernels launches other kernels at the fast level, which the
        // load sets later: both kinds load now, while no card waits.
        if self.exact.is_none() {
            let level = self.splits_misses.load(Ordering::Relaxed);
            self.splits_misses.store(!level, Ordering::Relaxed);
            let other = self.load_graph_kernels(moe);
            self.splits_misses.store(level, Ordering::Relaxed);
            other?;
        }
        self.load_graph_kernels(moe)
    }

    /// Run a request of every row count up to `rows_max` through the kernels of the recorded
    /// decode, with the mailbox released and no worker yet: each kernel a request launches is
    /// loaded while the card waits on no one.
    ///
    /// A kernel loaded at its first launch while the card waits on the worker holds every copy
    /// queued after it, on every stream, until the wait ends.
    /// The worker's answer can wait on such a copy, so the wait would never end.
    /// A layer whose requests launch the kernels of a layer already run on the same card is
    /// left as it is.
    fn load_graph_kernels(&self, moe: &MoeWeights) -> Result<()> {
        let g = self.graph.get().expect("a graph layer is enabled");
        let (k, hidden, dev) = (g.mail.k, g.mail.hidden, &self.dev);
        let experts = self.host[0].shape().dims()[0].max(1);
        let kind = self.graph_kernels(moe, g.rows_max);
        let ctx = dev.as_cuda_device()?.0.context().clone();
        if loaded_on(&ctx, |kinds| kinds.contains(&kind)) {
            return Ok(());
        }
        g.mail.abort();
        let run = (|| -> Result<()> {
            for rows in 1..=self.graph_rows() {
                // MEMORY: bounded by the mailbox: `rows` stays within its `rows_max` rows.
                let x = Tensor::zeros_on((rows, hidden), crate::tensor::DType::F32, dev)?;
                let ids: Vec<u32> = (0..rows * k).map(|i| ((i % k) % experts) as u32).collect();
                let ids = Tensor::from_vec(ids, (rows, k), dev)?;
                // MEMORY: bounded by the mailbox: `rows` stays within its `rows_max` rows.
                let weights = Tensor::zeros_on((rows, k), crate::tensor::DType::F32, dev)?;
                let pending = self.graph_begin(moe, &x, &ids, &weights)?;
                self.graph_end(pending)?;
            }
            dev.synchronize()
        })();
        // The requests posted here stand answered, and the card waits for its answers again.
        g.done.store(g.mail.request(), Ordering::Relaxed);
        g.mail.clear_abort();
        run?;
        loaded_on(&ctx, |kinds| kinds.insert(kind));
        Ok(())
    }

    /// What selects the kernels a recorded request of this layer launches, for requests of up
    /// to `rows_max` rows: the values `graph_begin` and `graph_end` branch on.
    fn graph_kernels(&self, moe: &MoeWeights, rows_max: usize) -> GraphKernels {
        let dims = self.host[0].shape().dims();
        GraphKernels {
            card: [0, 1, 2].map(|i| self.card[i].dtype()),
            transit: self
                .transit_stacks()
                .map(|stacks| [0, 1, 2].map(|i| stacks[i].dtype())),
            exact: self.exact.as_ref().map(|e| (e.gate, e.down)),
            extra: self.extra_table_at(0).is_some(),
            splits: self.exact.is_none() && self.splits_misses.load(Ordering::Relaxed),
            hidden: dims[2],
            inner: dims[1],
            k: moe.n_experts_used,
            rows_max,
        }
    }

    /// Rows of a verify a recorded decode can run through this layer at once.
    pub(crate) fn graph_rows(&self) -> usize {
        let Some(g) = self.graph.get() else {
            return 0;
        };
        match self.pairs_on_card_room() {
            Some(room) => g.rows_max.min(room / g.mail.k.max(1)),
            None => g.rows_max,
        }
    }

    /// The pairs the transit room holds, for a layer whose recorded request runs every missing
    /// expert there: one without exact kernels, below the fast level. A recorded request of
    /// such a layer carries at most these pairs, so its misses pass in one round.
    fn pairs_on_card_room(&self) -> Option<usize> {
        let stage = self.stage.as_ref()?;
        (self.exact.is_none() && !self.splits_misses.load(Ordering::Relaxed))
            .then_some(stage.stager.transit)
    }

    /// Whether a token on `dev` goes through the kernels of a recorded decode: one is being
    /// recorded, or a test runs them without.
    pub(crate) fn records(&self, dev: &Device) -> bool {
        self.graph_ready()
            && self.graph_rows() > 0
            && (crate::tensor::cuda_ext::capture_active(dev)
                || GRAPH_WITHOUT_CAPTURE.load(Ordering::Relaxed))
    }

    /// Whether a recorded decode can run this layer.
    pub(crate) fn graph_ready(&self) -> bool {
        self.graph.get().is_some()
    }

    /// One decoded token's expert block as kernels alone: `xs` `[1, hidden]` and the router's
    /// choice `ids`, `weights` `[1, k]`, all on the card. The host's share comes back through the
    /// mailbox. Returns `[1, hidden]` on the card.
    pub(crate) fn decode_graph(
        &self,
        moe: &MoeWeights,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<Tensor> {
        let pending = self.graph_begin(moe, xs, ids, weights)?;
        self.graph_end(pending)
    }

    /// The expert blocks of the rows of a draft verify as kernels alone: `xs` `[rows, hidden]`
    /// and the router's choices `ids`, `weights` `[rows, k]`, all on the card. Returns
    /// `[rows, hidden]` on the card.
    pub(crate) fn decode_rows_graph(
        &self,
        moe: &MoeWeights,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<Tensor> {
        let pending = self.graph_begin(moe, xs, ids, weights)?;
        self.graph_end(pending)
    }

    /// The first half of [`Self::decode_graph`]: the request is posted and the card's own experts
    /// run. What the card has to do that does not depend on the host's answer can be queued
    /// before [`Self::graph_end`] waits for it. `xs` is `[rows, hidden]`, the choice
    /// `[rows, k]`.
    /// Hand the mailbox late pairs as the host would, for a test of a request that must
    /// not read them.
    #[cfg(test)]
    pub(super) fn hand_late_for_test(&self, late: &[(u32, u32, f32)]) {
        if let Some(g) = self.graph.get() {
            g.mail.hand_late(late);
        }
    }

    /// Wait until the card has posted a request the worker has not answered.
    #[cfg(test)]
    pub(super) fn wait_posted(&self) {
        if let Some(g) = self.graph.get() {
            while g.done.load(Ordering::Relaxed) == g.mail.request() {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
    }

    /// Wait until the worker has answered the last request the card posted.
    #[cfg(test)]
    pub(super) fn wait_answered(&self) {
        if let Some(g) = self.graph.get() {
            while g.done.load(Ordering::Relaxed) != g.mail.request() {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
    }

    pub(crate) fn graph_begin(
        &self,
        moe: &MoeWeights,
        xs: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
    ) -> Result<GraphPending> {
        use crate::inference::moe_cuda;
        let g = self.graph.get().expect("a graph layer is enabled");
        self.health_check()?;
        let k = moe.n_experts_used;
        let dev = xs.device().clone();
        let cd = dev.as_cuda_device()?;
        let stream = cd.0.stream().cu_stream() as i64;
        let x = xs.to_dtype(crate::tensor::DType::F32)?.contiguous()?;
        let rows = ids.elem_count() / k.max(1);
        let hidden = x.elem_count() / rows.max(1);
        if rows == 0 || rows > self.graph_rows() {
            crate::tensor::bail!(
                "a recorded expert block of {rows} rows, with room for {}",
                self.graph_rows()
            );
        }
        let ids = ids.to_dtype(crate::tensor::DType::U32)?.contiguous()?;
        let w = weights.to_dtype(crate::tensor::DType::F32)?.contiguous()?;
        let table = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.table
                .as_ref()
                .expect("a graph layer has its table")
                .clone()
        };
        // A graph that records these launches holds the table and the mailbox they address.
        crate::tensor::cuda::keep_while_recorded(table.clone());
        crate::tensor::cuda::keep_while_recorded(g.mail.clone());
        let table = table.device;
        unsafe {
            moe_cuda::tier_graph::plan(
                address_of::<u32>(&ids)? as *const u32,
                address_of::<f32>(&w)? as *const f32,
                address_of::<f32>(&x)? as *const f32,
                table as *const i32,
                address_of::<u32>(&g.counter)? as *mut u32,
                address_of::<u32>(&g.slots)? as *mut u32,
                address_of::<f32>(&g.weights)? as *mut f32,
                match (&g.exact, &g.card_slots) {
                    (Some(rooms), _) => address_of::<u32>(&rooms.card_slots)? as *mut u32,
                    (None, Some(slots)) => address_of::<u32>(slots)? as *mut u32,
                    (None, None) => std::ptr::null_mut(),
                },
                g.mail.dptr(g.mail.ids) as *mut u32,
                g.mail.dptr(g.mail.weights) as *mut f32,
                g.mail.dptr(g.mail.slots) as *mut u32,
                g.mail.dptr(g.mail.x) as *mut f32,
                g.mail.dptr(ROWS) as *mut u32,
                g.mail.dptr(REQUEST) as *mut u32,
                g.mail.dptr(LIVE) as *mut u32,
                rows as i32,
                k as i32,
                hidden as i32,
                stream,
            );
        }
        let pairs = rows * k;
        if let (Some(exact), Some(rooms)) = (&self.exact, &g.exact) {
            self.exact_graph_begin(exact, rooms, &x, &w, rows, k)?;
            return Ok(GraphPending {
                card: None,
                x,
                weights: w,
                rows,
                k,
                hidden,
                dev,
            });
        }
        let slots = g.slots.narrow(0, 0, pairs)?;
        let weights = g.weights.narrow(1, 0, pairs)?;
        // Below the fast level, every pair is its own: a missing expert's pair is skipped here
        // and computed from the transit room. Otherwise one token's pairs are read as the router
        // listed them, and the rows of a verify are grouped by slot, as the batched kernels read
        // them.
        let on_card = match (&g.card_slots, &g.order) {
            (Some(card_slots), Some(order)) if self.pairs_on_card_room().is_some() => {
                Some(ExpertRouting {
                    slots: order.narrow(0, 0, pairs)?,
                    experts: card_slots.narrow(0, 0, pairs)?,
                    topk: k,
                })
            }
            _ => None,
        };
        let routing = if let Some(routing) = on_card {
            routing
        } else if rows == 1 {
            ExpertRouting {
                slots: moe.decode_slots.clone().expect("a tier layer is on a card"),
                experts: slots,
                topk: k,
            }
        } else {
            ExpertRouting::group(&slots.reshape((rows, k))?, k)?
        };
        // The extra stacks are read through the tier's table, so that a recorded launch follows
        // them when they are lent and come back elsewhere.
        let slots = self.extra_slots();
        let gate_up = self
            .extra_table_at(0)
            .map(|table| moe_cuda::MoreExperts::Table { table, slots });
        let h = routing.gate_up_silu_over(&x, &self.card[0], &self.card[1], gate_up)?;
        // Each pair's row, at its weight: the merge sums a row's pairs with the late ones and
        // the host's product.
        let down = self
            .extra_table_at(2)
            .map(|table| moe_cuda::MoreExperts::Table { table, slots });
        let card = routing.down_pairs_over(&h, &self.card[2], down, &weights)?;
        Ok(GraphPending {
            card: Some(card),
            x,
            weights: w,
            rows,
            k,
            hidden,
            dev,
        })
    }

    /// The second half: wait for the host's answer and add its product to the card's.
    pub(crate) fn graph_end(&self, pending: GraphPending) -> Result<Tensor> {
        use crate::inference::moe_cuda;
        let g = self.graph.get().expect("a graph layer is enabled");
        let GraphPending {
            card,
            x,
            weights,
            rows,
            k,
            hidden,
            dev,
        } = pending;
        let cd = dev.as_cuda_device()?;
        let stream = cd.0.stream().cu_stream() as i64;
        // A graph that records these launches holds the mailbox they address.
        crate::tensor::cuda::keep_while_recorded(g.mail.clone());
        let out = unsafe { cd.alloc::<f32>(rows * hidden) }?;
        unsafe {
            moe_cuda::tier_graph::wait(
                address_of::<u32>(&g.counter)? as *const u32,
                g.mail.dptr(REPLY) as *mut u32,
                g.mail.dptr(ABORT) as *mut u32,
                g.mail.dptr(HEART) as *const u32,
                g.mail.dptr(PATIENCE) as *const u64,
                g.mail.dptr(GAVE_UP) as *mut u32,
                stream,
            )?;
        }
        let card = match (card, &self.exact, &g.exact) {
            (None, Some(exact), Some(rooms)) => {
                use crate::tensor::gpu_runtime::driver::DevicePtr;
                let mail = super::exact::Mail {
                    counter: address_of::<u32>(&g.counter)?,
                    live: g.mail.dptr(LIVE),
                    late_pairs: g.mail.dptr(g.mail.late_pairs),
                    late_places: g.mail.dptr(g.mail.late_experts),
                    product: g.mail.dptr(g.mail.product),
                };
                let at = out.device_ptr(out.stream()).0;
                self.exact_graph_end(exact, rooms, mail, &weights, rows, k, at)?;
                return crate::tensor::cuda_ext::tensor_from_f32_slice(out, (rows, hidden), &dev);
            }
            (Some(card), _, _) => card,
            (None, _, _) => unreachable!("a pending block without the card's rows is exact"),
        };
        drop(weights);
        // The late pairs, from the transit room the host filled while the card waited: the
        // launches run the count the host wrote, nothing when it wrote none.
        let late = match self.transit_stacks() {
            Some(stacks) => {
                let h = moe_cuda::moe_gemm_gguf_gate_up_silu_mul_live(
                    &x,
                    &stacks[0],
                    &stacks[1],
                    g.mail.dptr(g.mail.late_pairs),
                    g.mail.dptr(g.mail.late_experts),
                    g.mail.dptr(LIVE),
                    rows * k,
                    k,
                )?;
                Some(moe_cuda::moe_gemm_gguf_down_pairs_live(
                    &h,
                    &stacks[2],
                    g.mail.dptr(g.mail.late_pairs),
                    g.mail.dptr(g.mail.late_experts),
                    g.mail.dptr(g.mail.late_weights),
                    g.mail.dptr(LIVE),
                    k,
                )?)
            }
            None => None,
        };
        if let (Some(card_slots), Some(_)) = (&g.card_slots, self.pairs_on_card_room()) {
            use crate::tensor::gpu_runtime::driver::DevicePtr;
            let late_ptr = match &late {
                Some(t) => address_of::<f32>(t)? as *const f32,
                None => std::ptr::null(),
            };
            unsafe {
                moe_cuda::tier_graph::merge_pairs(
                    address_of::<f32>(&card)? as *const f32,
                    late_ptr,
                    address_of::<u32>(card_slots)? as *const u32,
                    g.mail.dptr(g.mail.product) as *const f32,
                    address_of::<u32>(&g.counter)? as *const u32,
                    out.device_ptr(out.stream()).0 as *mut f32,
                    (rows * hidden) as i32,
                    k as i32,
                    hidden as i32,
                    stream,
                );
            }
            return crate::tensor::cuda_ext::tensor_from_f32_slice(out, (rows, hidden), &dev);
        }
        unsafe {
            use crate::tensor::gpu_runtime::driver::DevicePtr;
            let late_ptr = match &late {
                Some(t) => address_of::<f32>(t)? as *const f32,
                None => std::ptr::null(),
            };
            moe_cuda::tier_graph::merge(
                address_of::<f32>(&card)? as *const f32,
                late_ptr,
                g.mail.dptr(g.mail.product) as *const f32,
                address_of::<u32>(&g.counter)? as *const u32,
                out.device_ptr(out.stream()).0 as *mut f32,
                (rows * hidden) as i32,
                k as i32,
                hidden as i32,
                stream,
            );
        }
        crate::tensor::cuda_ext::tensor_from_f32_slice(out, (rows, hidden), &dev)
    }

    /// The host's computation of the experts a request's rows found missing: `pairs` names
    /// `(row, expert, weight)` for each, `x` holds `rows` rows of `hidden`. One grouped call
    /// computes every pair; the answer is one row per row of the request.
    fn host_product(
        &self,
        x: &[f32],
        rows: usize,
        pairs: &[(usize, u32, f32)],
    ) -> Result<Vec<f32>> {
        let host = Device::Cpu;
        let hidden = x.len() / rows.max(1);
        let m = pairs.len();
        let t = std::time::Instant::now();
        let mut rows_in = Vec::with_capacity(m * hidden);
        for &(r, _, _) in pairs {
            rows_in.extend_from_slice(&x[r * hidden..(r + 1) * hidden]);
        }
        let xs = Tensor::from_vec(rows_in, (m, hidden), &host)?;
        let ids: Vec<u32> = pairs.iter().map(|p| p.1).collect();
        let routing = ExpertRouting::group(&Tensor::from_vec(ids, (m, 1), &host)?, 1)?;
        let w = Tensor::from_vec(
            pairs.iter().map(|p| p.2).collect::<Vec<f32>>(),
            (m, 1),
            &host,
        )?;
        WORKER
            .prep_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t = std::time::Instant::now();
        let h = routing.host_gate_up_silu(&xs, &self.host[0], &self.host[1])?;
        WORKER
            .gate_up_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t = std::time::Instant::now();
        // MEMORY: bounded by the mailbox: the pairs of 1 request of at most `rows_max` rows.
        let out = routing
            .host_down_reduce(&h, &self.host[2], &w, m, None)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        WORKER
            .down_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut product = vec![0f32; rows * hidden];
        for (j, &(r, _, _)) in pairs.iter().enumerate() {
            for (acc, v) in product[r * hidden..(r + 1) * hidden]
                .iter_mut()
                .zip(&out[j * hidden..(j + 1) * hidden])
            {
                *acc += v;
            }
        }
        Ok(product)
    }

    /// Names this layer in a buffer's record.
    fn tier_key(&self) -> usize {
        self as *const Self as usize
    }

    /// Queue the copies of `puts` (expert, place) into this layer's transit buffer between
    /// two events.
    fn copy_to_places(
        &self,
        start: &crate::tensor::gpu_runtime::driver::CudaEvent,
        end: &crate::tensor::gpu_runtime::driver::CudaEvent,
        puts: &[(u32, usize)],
    ) -> Result<()> {
        let stage = self.stage.as_ref().expect("a copy to transit has a stage");
        start
            .record(&stage.stager.copy)
            .map_err(|e| crate::tensor::Error::msg(format!("record: {e:?}")))?;
        self.queue_copies(puts)?;
        end.record(&stage.stager.copy)
            .map_err(|e| crate::tensor::Error::msg(format!("record: {e:?}")))
    }

    /// The copy stream holds none of this request's copies from now on: the next layer's lead
    /// starts.
    fn note_lead_start(&self) {
        if let Some(next) = self.ahead_next.get().and_then(std::sync::Weak::upgrade) {
            next.ahead
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .lead_starts(std::time::Instant::now());
        }
    }

    /// Queue the experts the next layer found missing last time into that layer's buffer, the
    /// one this layer does not use, when its measured hit rate beats the break-even of its
    /// measured copy and lead times. The card has stopped at this layer's request, so every
    /// layer that read that buffer before is done. Only for the requests of one row.
    fn fetch_ahead(&self, rows: usize) -> Result<()> {
        if rows != 1 {
            return Ok(());
        }
        let Some(next) = self.ahead_next.get().and_then(std::sync::Weak::upgrade) else {
            return Ok(());
        };
        let (Some(here), Some(there), Some(ng)) =
            (self.stage.as_ref(), next.stage.as_ref(), next.graph.get())
        else {
            return Ok(());
        };
        if !Arc::ptr_eq(&here.stager, &there.stager) || here.buffer == there.buffer {
            return Ok(());
        }
        let (room, copy_us) = next.transit_room();
        let guess = {
            let st = next.state.lock().unwrap_or_else(|e| e.into_inner());
            next.ahead
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .guess(|e| st.slot_of[e as usize] >= 0, room)
        };
        if guess.is_empty() {
            return Ok(());
        }
        #[cfg(test)]
        let forced = AHEAD_FOR_TEST.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let forced = 0u8;
        let go = match forced {
            1 => false,
            2 => true,
            _ => next
                .ahead
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .worth(guess.len(), copy_us),
        };
        if !go {
            return Ok(());
        }
        let puts: Vec<(u32, usize)> = guess.iter().copied().zip(0..).collect();
        next.queue_copies(&puts)?;
        ng.ahead_end
            .record(&there.stager.copy)
            .map_err(|e| crate::tensor::Error::msg(format!("record: {e:?}")))?;
        there.stager.held[there.buffer]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set(next.tier_key(), &puts);
        next.fetched_ahead
            .fetch_add(puts.len() as u64, Ordering::Relaxed);
        WORKER
            .ahead_queued
            .fetch_add(puts.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Experts fetched for this layer before its request, and those its request used.
    #[cfg(test)]
    pub(crate) fn fetched_ahead(&self) -> (u64, u64) {
        (
            self.fetched_ahead.load(Ordering::Relaxed),
            self.used_ahead.load(Ordering::Relaxed),
        )
    }

    /// The request number the card last posted for this layer, `None` for a layer whose steps
    /// are not recorded.
    pub(super) fn posted_request(&self) -> Option<u32> {
        self.graph.get().map(|g| g.mail.request())
    }

    /// Queue the copy held for the end of a step once the card has posted `request`, 2 past
    /// the one it had posted when the copy's experts left the table.
    /// A plan posted after that reads the table as it stands since, and the card ran the
    /// kernels of the plan before it, the last one that may have read the slots, first.
    fn release_held_copy_once_passed(&self, request: u32) {
        let passed = self
            .held_from
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|from| request.wrapping_sub(from) as i32 >= 2);
        if passed {
            self.release_held_copy();
        }
    }

    /// Answer the layer's request if the card posted one since the last answer. Whether it did.
    /// `beat` tells the worker's health which step it is at.
    pub(super) fn serve_graph_request(self: &Arc<Self>, beat: &dyn Fn(usize)) -> Result<bool> {
        let Some(g) = self.graph.get() else {
            return Ok(false);
        };
        self.release_held_copy_once_passed(g.mail.request());
        if g.mail.request() == g.done.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        let mut laps = Laps::new();
        beat(READING);
        #[cfg(test)]
        while STALL_FOR_TEST.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let req = g.mail.read();
        laps.mark("tier worker: read");
        let pairs = req.ids.len();
        let k = pairs / req.rows.max(1);
        // The card read these slots for this request; a missing expert's pair read the first
        // of them at weight zero, so none of them is a victim.
        let mut in_use = vec![false; self.slots()];
        let mut missing: Vec<u32> = Vec::new();
        // What a fetch ahead would have named for this request, one row only.
        let mut guess: Vec<u32> = Vec::new();
        let mut miss_pairs: Vec<(usize, u32, f32)> = Vec::new();
        // Each missing pair's place among the request's pairs.
        let mut miss_at: Vec<usize> = Vec::new();
        beat(COUNTING);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..pairs {
                let e = req.ids[i] as usize;
                st.heat[e] += 1.0;
                st.counts[e] += 1;
                if req.slots[i] == u32::MAX {
                    if !missing.contains(&req.ids[i]) {
                        missing.push(req.ids[i]);
                    }
                    miss_pairs.push((i / k, req.ids[i], req.weights[i]));
                    miss_at.push(i);
                } else {
                    in_use[req.slots[i] as usize] = true;
                }
            }
            if let Some(first) = req.slots.iter().find(|&&s| s != u32::MAX) {
                in_use[*first as usize] = true;
            } else if !in_use.is_empty() {
                in_use[0] = true;
            }
            st.tokens_routed(req.rows);
            if req.rows == 1 {
                guess = self
                    .ahead
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .guess(|e| st.slot_of[e as usize] >= 0, self.transit_room().0);
            }
        }
        self.routed.fetch_add(pairs as u64, Ordering::Relaxed);
        self.hits
            .fetch_add((pairs - miss_pairs.len()) as u64, Ordering::Relaxed);
        let missed: Vec<u32> = miss_pairs.iter().map(|&(_, e, _)| e).collect();
        self.note_served(&req.ids[..pairs], pairs - miss_pairs.len(), &missed);
        {
            let mut ahead = self.ahead.lock().unwrap_or_else(|e| e.into_inner());
            ahead.lead_ends(started);
            if req.rows == 1 {
                let seen = ahead.note_request(&req.ids, &missing, &guess);
                let add = |cell: &std::sync::atomic::AtomicU64, n: usize| {
                    cell.fetch_add(n as u64, Ordering::Relaxed);
                };
                add(&WORKER.ahead_routed, seen.routed);
                add(&WORKER.ahead_shared, seen.shared);
                add(&WORKER.ahead_guessed, seen.guessed);
                add(&WORKER.ahead_right, seen.right);
                // The guess names only experts no slot holds: a named expert that was routed
                // is one the tier did not keep.
                let counters = crate::inference::expert_counters::global();
                counters.repeat(seen.shared as u64, seen.routed as u64);
                let (routed, right) = (seen.routed as u64, seen.right as u64);
                counters.guess(routed, right, missing.len() as u64, right);
            } else {
                ahead.forget();
            }
        }
        laps.mark("tier worker: bookkeeping");
        if req.rows == 1 {
            self.mark_token();
            self.read_next_ahead();
        }
        // The card waits for the product only when an expert was missing. Of the missing
        // experts, a share goes to the transit room by copy while the host computes the rest:
        // the card runs the copied ones once the answer says they landed.
        if miss_pairs.is_empty() {
            g.mail.hand_late(&[]);
            self.fetch_ahead_on_copy_thread(req.rows);
            g.mail.raise(req.seq);
            self.note_lead_start();
        } else {
            // Missing experts a fetch ahead put in the buffer keep their places and cost no
            // copy. The others share the places left.
            let key = self.tier_key();
            let (room, _) = self.transit_room();
            let plan = match self.stage.as_ref() {
                Some(stage) => super::super::expert_ahead::plan(
                    &stage.stager.held[stage.buffer]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                    key,
                    &missing,
                    room,
                ),
                None => super::super::expert_ahead::Plan {
                    hits: Vec::new(),
                    free: Vec::new(),
                },
            };
            let rest: Vec<u32> = missing
                .iter()
                .copied()
                .filter(|e| !plan.hits.iter().any(|h| h.0 == *e))
                .collect();
            // Below the fast level, a layer without exact kernels sends every missing expert to
            // the transit room: the host computes none unless the copies cannot land.
            let to_transit = match self.pairs_on_card_room() {
                Some(_) => rest.len(),
                None => self.transit_share_of(rest.len(), req.rows),
            }
            .min(plan.free.len());
            let (transit, host_experts) = rest.split_at(to_transit);
            let puts = super::super::expert_ahead::assign(&plan.free, transit);
            let (puts_len, hits_used) = (puts.len(), plan.hits.len());
            // The copy thread queues the copies and waits for them: the worker makes no call
            // into the card's driver before it answers.
            let copies = Arc::new(AtomicU8::new(COPIES_PENDING));
            let copies_from = std::time::Instant::now();
            if !puts.is_empty() {
                beat(TO_TRANSIT);
                let (tier, puts, copies) = (self.clone(), puts.clone(), copies.clone());
                self.on_copy_thread(Box::new(move || {
                    let g = tier.graph.get().expect("a graph layer is enabled");
                    if let Err(e) = tier.copy_to_places(&g.upload_start, &g.upload_end, &puts) {
                        tracing::warn!("expert tier: transit copy: {e}");
                        copies.store(COPIES_FAILED, Ordering::Release);
                    }
                }));
            }
            let placed: Vec<(u32, usize)> = plan.hits.iter().copied().chain(puts).collect();
            if let Some(stage) = self.stage.as_ref().filter(|_| !placed.is_empty()) {
                stage.stager.held[stage.buffer]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .set(key, &placed);
            }
            self.fetch_ahead_on_copy_thread(req.rows);
            if !placed.is_empty() {
                let (tier, copies, rows) = (self.clone(), copies.clone(), req.rows);
                self.on_copy_thread(Box::new(move || {
                    if copies.load(Ordering::Acquire) == COPIES_FAILED {
                        return;
                    }
                    let outcome = match tier.land_copies(hits_used, puts_len, rows) {
                        Ok(()) => COPIES_LANDED,
                        Err(e) => {
                            tracing::warn!("expert tier: transit copy: {e}");
                            COPIES_FAILED
                        }
                    };
                    copies.store(outcome, Ordering::Release);
                }));
            }
            let (mut host_at, host_pairs): (Vec<usize>, Vec<(usize, u32, f32)>) = miss_at
                .iter()
                .zip(&miss_pairs)
                .filter(|(_, p)| host_experts.contains(&p.1))
                .map(|(&at, &p)| (at, p))
                .unzip();
            let mut late: Vec<(u32, u32, f32)> = miss_pairs
                .iter()
                .filter_map(|&(row, e, w)| {
                    let place = placed.iter().find(|p| p.0 == e)?.1;
                    let pair = req
                        .ids
                        .iter()
                        .enumerate()
                        .position(|(i, &id)| i / k == row && id == e)?;
                    Some((pair as u32, place as u32, w))
                })
                .collect();
            let t = std::time::Instant::now();
            beat(ON_HOST);
            let mut product = match (&self.exact, host_pairs.is_empty()) {
                (Some(_), true) => Vec::new(),
                (None, true) => vec![0f32; req.rows * req.x.len() / req.rows.max(1)],
                (Some(exact), false) => {
                    super::exact::host_pairs(exact, &self.host, &req.x, &host_pairs)?
                }
                (None, false) => self.host_product(&req.x, req.rows, &host_pairs)?,
            };
            if !host_experts.is_empty() {
                blend(
                    &self.host_us[super::pace_class(req.rows)],
                    t.elapsed().as_secs_f64() * 1e6 / host_experts.len() as f64,
                );
            }
            laps.mark("tier worker: host product");
            WORKER
                .product_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            WORKER
                .missing
                .fetch_add(missing.len() as u64, Ordering::Relaxed);
            if !placed.is_empty() {
                beat(LANDING);
                let bound = g
                    .health
                    .get()
                    .map_or(u64::MAX, |h| h.copy_bound(self, placed.len(), req.rows));
                if landed_within(&copies, copies_from, bound) {
                    self.used_ahead
                        .fetch_add(hits_used as u64, Ordering::Relaxed);
                    WORKER
                        .ahead_used
                        .fetch_add(hits_used as u64, Ordering::Relaxed);
                    WORKER
                        .transit
                        .fetch_add(placed.len() as u64, Ordering::Relaxed);
                } else {
                    // The host computes the experts of the transit room, and the card runs no
                    // late pair: the room's copies land later, and the buffer holds nothing
                    // the next request may count on.
                    beat(ON_HOST);
                    if let Some(stage) = self.stage.as_ref() {
                        stage.stager.held[stage.buffer]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                    }
                    let (late_at, late_pairs): (Vec<usize>, Vec<(usize, u32, f32)>) = miss_at
                        .iter()
                        .zip(&miss_pairs)
                        .filter(|(_, p)| !host_experts.contains(&p.1))
                        .map(|(&at, &p)| (at, p))
                        .unzip();
                    match &self.exact {
                        Some(exact) => {
                            product.extend(super::exact::host_pairs(
                                exact,
                                &self.host,
                                &req.x,
                                &late_pairs,
                            )?);
                            host_at.extend(late_at);
                        }
                        None => {
                            let more = self.host_product(&req.x, req.rows, &late_pairs)?;
                            for (sum, v) in product.iter_mut().zip(more) {
                                *sum += v;
                            }
                        }
                    }
                    late.clear();
                    let n = WORKER.copies_late.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        // Without exact kernels, the host's bits are not the card's.
                        let differ = if self.exact.is_none() {
                            ", and the layer's output for those tokens may differ in its last bits from the card's"
                        } else {
                            ""
                        };
                        tracing::warn!(
                            "expert tier: the copies of {} experts to the card did not land within {:.3} s; the host computed them ({n} requests so far){differ}",
                            placed.len(),
                            bound as f64 * 1e-9
                        );
                    }
                }
            }
            self.note_lead_start();
            laps.mark("tier worker: transit landed");
            beat(ANSWERING);
            g.mail.hand_late(&late);
            if self.exact.is_some() {
                g.mail.answer_pairs(&host_at, &product, req.seq);
            } else {
                g.mail.answer(&product, req.seq);
            }
        }
        g.done.store(req.seq, Ordering::Relaxed);
        laps.mark("tier worker: answer");
        beat(PROMOTING);
        self.promote_after_step(&missing, &in_use, super::ADAPT_SWAPS_A_REQUEST);
        laps.mark("tier worker: promote");
        // The leader says what a request costs the host, once per window of requests.
        let us = started.elapsed().as_nanos() as u64;
        let n = WORKER.requests.fetch_add(1, Ordering::Relaxed) + 1;
        let total = WORKER.ns.fetch_add(us, Ordering::Relaxed) + us;
        let (rows_of, missed_of) = if req.rows > 1 {
            (&WORKER.rows_many, &WORKER.missed_many)
        } else {
            (&WORKER.rows_one, &WORKER.missed_one)
        };
        rows_of.fetch_add(1, Ordering::Relaxed);
        if !miss_pairs.is_empty() {
            WORKER.missed.fetch_add(1, Ordering::Relaxed);
            missed_of.fetch_add(1, Ordering::Relaxed);
        }
        if n.is_multiple_of(4096) {
            let missed = WORKER.missed.load(Ordering::Relaxed).max(1);
            let pct = |m: &std::sync::atomic::AtomicU64, r: &std::sync::atomic::AtomicU64| {
                100.0 * m.load(Ordering::Relaxed) as f64 / r.load(Ordering::Relaxed).max(1) as f64
            };
            tracing::info!(
                "expert tier worker: {:.0}% of one-row requests and {:.0}% of windows missed",
                pct(&WORKER.missed_one, &WORKER.rows_one),
                pct(&WORKER.missed_many, &WORKER.rows_many)
            );
            let ahead = ahead_report();
            let (hit, lead) = self.ahead.lock().unwrap_or_else(|e| e.into_inner()).pace();
            let (room, copy_us) = self.transit_room();
            tracing::info!(
                "expert tier worker: one-row requests share {:.0}% of their experts with the request before, a guess from its missing set was {:.0}% right ({} us lead, {:.0} us a copy, {} places), {} experts fetched a layer ahead, {} used",
                100.0 * ahead.shared,
                100.0 * ahead.guessed_right,
                lead.map_or(0, |l| l as u64),
                copy_us,
                room,
                ahead.queued,
                ahead.used,
            );
            if let Some(hit) = hit {
                tracing::info!(
                    "expert tier worker: this layer's guess is {:.0}% right, a fetch ahead pays above {}",
                    100.0 * hit,
                    super::super::expert_ahead::break_even(room, copy_us, lead.unwrap_or(0.0))
                        .map_or("an unknown share".to_string(), |b| format!("{:.0}%", 100.0 * b)),
                );
            }
            tracing::info!(
                "expert tier worker: {} us a request, {:.0}% had a missing expert: {:.1} missing ({:.2} to transit), product {} us (ready {}, gate and up {}, down {}), {:.2} promotions a request; transit share {:.2} (one row) {:.2} (rows), host {:.0}/{:.0} us an expert, copy {:.0}/{:.0} us, {:.0} routes take a slot",
                total / n / 1000,
                100.0 * missed as f64 / n as f64,
                WORKER.missing.load(Ordering::Relaxed) as f64 / missed as f64,
                WORKER.transit.load(Ordering::Relaxed) as f64 / missed as f64,
                WORKER.product_ns.load(Ordering::Relaxed) / missed / 1000,
                WORKER.prep_ns.load(Ordering::Relaxed) / missed / 1000,
                WORKER.gate_up_ns.load(Ordering::Relaxed) / missed / 1000,
                WORKER.down_ns.load(Ordering::Relaxed) / missed / 1000,
                WORKER.promotions.load(Ordering::Relaxed) as f64 / n as f64,
                f64::from_bits(self.transit_share[0].load(Ordering::Relaxed)),
                f64::from_bits(self.transit_share[1].load(Ordering::Relaxed)),
                f64::from_bits(self.host_us[0].load(Ordering::Relaxed)),
                f64::from_bits(self.host_us[1].load(Ordering::Relaxed)),
                f64::from_bits(self.upload_us[0].load(Ordering::Relaxed)),
                f64::from_bits(self.upload_us[1].load(Ordering::Relaxed)),
                self.heat_to_take_a_slot(),
            );
        }
        Ok(true)
    }
}

impl LayerTier {
    /// Run `job` on the copy thread of this layer's worker, in the order given.
    fn on_copy_thread(&self, job: Box<dyn FnOnce() + Send>) {
        match self.graph.get().and_then(|g| g.health.get()) {
            Some(h) => h.copies.run(job),
            None => job(),
        }
    }

    /// [`Self::fetch_ahead`] on the copy thread.
    fn fetch_ahead_on_copy_thread(self: &Arc<Self>, rows: usize) {
        let tier = self.clone();
        self.on_copy_thread(Box::new(move || {
            if let Err(e) = tier.fetch_ahead(rows) {
                tracing::warn!("expert tier: fetch ahead: {e}");
            }
        }));
    }

    /// Wait for the copies a request counts on: the `hits` experts fetched ahead and the `puts`
    /// copied for it, and time the copies for requests of `rows`.
    fn land_copies(&self, hits: usize, puts: usize, rows: usize) -> Result<()> {
        let g = self.graph.get().expect("a graph layer is enabled");
        if hits > 0 {
            g.ahead_end
                .synchronize()
                .map_err(|e| crate::tensor::Error::msg(format!("fetch ahead: {e:?}")))?;
        }
        if puts > 0 {
            g.upload_end
                .synchronize()
                .map_err(|e| crate::tensor::Error::msg(format!("transit copy: {e:?}")))?;
            if let Ok(ms) = g.upload_start.elapsed_ms(&g.upload_end) {
                self.note_upload_us(ms as f64 * 1e3 / puts as f64, rows);
            }
        }
        Ok(())
    }
}

/// A request's copies are queued or in flight.
const COPIES_PENDING: u8 = 0;
/// A request's copies landed.
const COPIES_LANDED: u8 = 1;
/// A request's copies could not be queued or waited for.
const COPIES_FAILED: u8 = 2;

/// Whether the copies `state` follows landed within `bound` nanoseconds of `from`.
fn landed_within(state: &AtomicU8, from: std::time::Instant, bound: u64) -> bool {
    loop {
        match state.load(Ordering::Acquire) {
            COPIES_PENDING => {}
            outcome => return outcome == COPIES_LANDED,
        }
        if from.elapsed().as_nanos() as u64 > bound {
            return false;
        }
        std::hint::spin_loop();
    }
}

/// The thread that queues a tier worker's copies to the card and waits for them, one job
/// after the other.
///
/// A call into the card's driver can block until the card is idle, while the card waits on
/// the worker: the worker makes none before it answers.
pub(super) struct CopyThread {
    jobs: Mutex<Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl CopyThread {
    fn start(dev: &Device) -> Result<Self> {
        let ctx = dev.as_cuda_device()?.0.context().clone();
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let thread = std::thread::Builder::new()
            .name("tier-copies".into())
            .spawn(move || {
                let _ = ctx.bind_to_thread();
                for job in rx {
                    job();
                }
            })
            .map_err(|e| crate::tensor::Error::msg(format!("tier copies: {e}")))?;
        Ok(Self {
            jobs: Mutex::new(Some(tx)),
            thread: Mutex::new(Some(thread)),
        })
    }

    /// Queue `job`; a stopped thread drops it.
    fn run(&self, job: Box<dyn FnOnce() + Send>) {
        if let Some(tx) = self.jobs.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let _ = tx.send(job);
        }
    }

    /// Let the jobs queued so far run, then end the thread.
    fn stop(&self) {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }
}

/// Holds the tier worker of a test at the start of its next request until cleared.
#[cfg(test)]
pub(super) static STALL_FOR_TEST: AtomicBool = AtomicBool::new(false);

/// The thread that answers the requests of the graph layers of one card, and the watchdog that
/// releases the card when a request goes unanswered while the worker does not move.
pub struct TierWorker {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    watchdog: Option<std::thread::JoinHandle<()>>,
    tiers: Vec<Arc<LayerTier>>,
    health: Arc<Health>,
    dev: Device,
}

impl TierWorker {
    /// Serve `tiers`, each named for the logs.
    pub(super) fn start(dev: &Device, tiers: Vec<(String, Arc<LayerTier>)>) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let ctx = dev.as_cuda_device()?.0.context().clone();
        let mails = tiers
            .iter()
            .enumerate()
            .filter_map(|(i, (_, t))| Some((i, t.graph.get()?)))
            .map(|(i, g)| (i, g.mail.clone(), g.done.clone()))
            .collect();
        // A layer's request may fetch for the layer served after it.
        for pair in tiers.windows(2) {
            let _ = pair[0].1.ahead_next.set(Arc::downgrade(&pair[1].1));
        }
        // Where no layer's pace is known yet, the host's time for one expert, timed now, bounds
        // the first requests.
        let probed = if tiers.iter().all(|(_, t)| t.longest_request_ns() == 0) {
            tiers
                .iter()
                .map(|(_, t)| t.probe_request_ns())
                .collect::<Result<Vec<u64>>>()?
                .into_iter()
                .fold(0, u64::max)
        } else {
            0
        };
        let health = Arc::new(Health::new(mails, probed, CopyThread::start(dev)?));
        health.set_patience(health.bound(&tiers));
        for (_, t) in &tiers {
            if let Some(g) = t.graph.get() {
                let _ = g.health.set(health.clone());
            }
        }
        let mine: Vec<Arc<LayerTier>> = tiers.iter().map(|(_, t)| t.clone()).collect();
        let served = mine.clone();
        let (flag, beats) = (stop.clone(), health.clone());
        let thread = std::thread::Builder::new()
            .name("tier-worker".into())
            .spawn(move || {
                let _ = ctx.bind_to_thread();
                serve_loop(&served, &flag, &beats);
            })
            .map_err(|e| crate::tensor::Error::msg(format!("tier worker: {e}")))?;
        let (flag, watched) = (stop.clone(), health.clone());
        let watchdog = std::thread::Builder::new()
            .name("tier-watchdog".into())
            .spawn(move || watch(&tiers, &flag, &watched))
            .map_err(|e| crate::tensor::Error::msg(format!("tier watchdog: {e}")))?;
        Ok(Self {
            stop,
            thread: Some(thread),
            watchdog: Some(watchdog),
            tiers: mine,
            health,
            dev: dev.clone(),
        })
    }

    /// Before a token runs through this card's layers: an error while the worker stands
    /// stalled or failed, see [`Health::check`].
    pub fn check(&self) -> Result<()> {
        self.health.check(&self.dev)
    }

    /// Why this card's mailboxes stand released, if they do.
    pub fn failure(&self) -> Option<String> {
        self.health.failure()
    }

    /// Ends the worker and its watchdog as a process that is gone would: no mailbox is
    /// released and no heartbeat moves again.
    #[cfg(test)]
    pub(super) fn vanish_for_test(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.watchdog.take() {
            h.thread().unpark();
            let _ = h.join();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }

    /// Releases every card waiting on this worker's mailboxes.
    #[cfg(test)]
    pub(super) fn release_for_test(&self) {
        for (_, m, _) in &self.health.mails {
            m.abort();
        }
    }

    /// The stall bound as it stands.
    #[cfg(test)]
    pub(super) fn stall_bound(&self, tiers: &[(String, Arc<LayerTier>)]) -> u64 {
        self.health.bound(tiers)
    }
}

/// Answer requests until told to stop: spinning while requests keep coming, which the card
/// waits on, and polling at a gentler pace once they stop. A failure releases every waiting
/// card and stands for the decode to read.
fn serve_loop(tiers: &[Arc<LayerTier>], stop: &AtomicBool, health: &Health) {
    let mut last = std::time::Instant::now();
    // Seconds between requests while they come, smoothed: the spin lasts a few of them.
    let mut gap = 0.0f64;
    while !stop.load(Ordering::Relaxed) {
        let mut served = false;
        health.pulse();
        for (i, t) in tiers.iter().enumerate() {
            health.beat(i, IDLE);
            let started = std::time::Instant::now();
            match t.serve_graph_request(&|step| {
                health.beat(i, step);
                health.pulse();
            }) {
                Ok(s) => {
                    if s {
                        health.answered(started.elapsed().as_nanos() as u64);
                    }
                    served |= s;
                }
                Err(e) => {
                    tracing::error!("tier worker: {e}");
                    health.exited.store(true, Ordering::Release);
                    health.fail(format!("the tier worker failed: {e}"));
                    return;
                }
            }
        }
        let now = std::time::Instant::now();
        if served {
            let dt = now.duration_since(last).as_secs_f64();
            gap = if gap == 0.0 {
                dt
            } else {
                gap + (dt - gap) * 0.125
            };
            last = now;
        } else if now.duration_since(last).as_secs_f64() > 8.0 * gap {
            // Past the window the requests come in, the worker polls at the finest sleep it gets.
            std::thread::sleep(super::finest_sleep());
        } else {
            std::hint::spin_loop();
        }
    }
}

/// How many times longer than `cpu` of its own processor time a thread takes, right now, to get
/// `cpu` done: one on an idle machine, more where other threads hold the processors. Where the
/// platform does not report a thread's processor time, one.
fn scheduling_slowdown(cpu: std::time::Duration) -> f64 {
    #[cfg(unix)]
    {
        let used = || {
            let mut t = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // Safety: `t` is a valid timespec the call fills.
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
            t.tv_sec as u128 * 1_000_000_000 + t.tv_nsec as u128
        };
        let want = cpu.as_nanos().max(1);
        let (wall, from) = (std::time::Instant::now(), used());
        while used().saturating_sub(from) < want {
            std::hint::spin_loop();
        }
        (wall.elapsed().as_nanos() as f64 / want as f64).max(1.0)
    }
    #[cfg(not(unix))]
    {
        let _ = cpu;
        1.0
    }
}

/// Watch the worker of `tiers`: a request left unanswered while the worker has not moved for
/// longer than [`Health::bound`] releases every card waiting on the worker, and the decode
/// fails on it.
fn watch(tiers: &[(String, Arc<LayerTier>)], stop: &AtomicBool, health: &Health) {
    while !stop.load(Ordering::Acquire) {
        let bound = health.bound(tiers);
        // A card waits on a heartbeat that stopped for as long as the watchdog would.
        health.set_patience(bound);
        std::thread::park_timeout(std::time::Duration::from_nanos(
            bound / u64::from(LOOKS_A_BOUND),
        ));
        if stop.load(Ordering::Acquire) || health.failure().is_some() {
            continue;
        }
        let still = health
            .now()
            .saturating_sub(health.beat.load(Ordering::Acquire));
        if still < bound {
            continue;
        }
        let Some((at, mail, seq)) = health.pending() else {
            continue;
        };
        // A worker that waits for the processor does not move either. The bound is the time a
        // request takes at the pace measured, so it stretches by how much slower a thread runs
        // now than it runs alone; on an idle machine the factor is one.
        let slow = scheduling_slowdown(std::time::Duration::from_nanos(
            bound / u64::from(LOOKS_A_BOUND),
        ));
        if (still as f64) < bound as f64 * slow {
            continue;
        }
        let name = |i: usize| tiers.get(i).map_or("a layer", |(n, _)| n.as_str());
        let worker_at = health.tier.load(Ordering::Relaxed);
        let step = STEPS[health.step.load(Ordering::Relaxed).min(STEPS.len() - 1)];
        let [request, reply, abort, rows] = mail.words();
        let why = format!(
            "the tier worker stalled: {} has request {seq} unanswered while the worker has been {step} for {} for {:.3} s, past the bound of {:.3} s (request {request} reply {reply} abort {abort} rows {rows})",
            name(at),
            name(worker_at),
            still as f64 * 1e-9,
            bound as f64 * 1e-9,
        );
        tracing::error!("expert tier: {why}; the card's mailboxes are released");
        health.fail(why);
    }
}

impl Drop for TierWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for t in &self.tiers {
            if let Some(g) = t.graph.get() {
                g.mail.abort();
            }
        }
        if let Some(h) = self.watchdog.take() {
            h.thread().unpark();
            let _ = h.join();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        // The worker's steps have ended: a copy held for the end of one goes now.
        for t in &self.tiers {
            t.release_held_copy();
        }
        self.health.copies.stop();
    }
}

#[cfg(test)]
mod mapped_tests {
    use super::*;

    /// Page-locked memory a recorded copy writes to lives as long as the graph that recorded
    /// it: a replay after every other holder dropped it still lands there, and the memory goes
    /// with the graph.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn mapped_memory_a_graph_recorded_lives_as_long_as_the_graph() {
        use crate::tensor::gpu_runtime::driver::DevicePtr;
        let cards = crate::tensor::gpu_runtime::driver::CudaContext::device_count()
            .map_or(0, |n| n as usize);
        for ordinal in 0..cards {
            let dev = Device::new_cuda(ordinal).unwrap();
            let cd = dev.as_cuda_device().unwrap();
            let mem = Arc::new(mapped(&dev, 16).unwrap());
            let weak = Arc::downgrade(&mem);
            let host = mem.host();
            let src = cd.0.stream().clone_htod(&[5u32; 4]).unwrap();
            cd.0.stream().synchronize().unwrap();
            let card = cd.0.card_stream().clone();
            crate::tensor::cuda::begin_capture(
                &card,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            )
            .unwrap();
            crate::tensor::cuda::keep_while_recorded(mem.clone());
            let recording = cd.0.stream().clone();
            let (from, _record) = src.device_ptr(&recording);
            let r = unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    host as *mut std::ffi::c_void,
                    from,
                    16,
                    recording.cu_stream(),
                )
            };
            let graph = crate::tensor::cuda::end_capture(
                &card,
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .unwrap()
            .unwrap();
            assert_eq!(r, CUresult::CUDA_SUCCESS, "card {ordinal}: recorded copy");

            drop(mem);
            let held = weak.upgrade().expect("the graph holds the memory");
            graph.launch().unwrap();
            card.synchronize().unwrap();
            let words = unsafe { std::slice::from_raw_parts(held.host() as *const u32, 4) };
            assert_eq!(words, [5; 4], "card {ordinal}: the replay's copy");
            drop(held);

            drop(graph);
            assert!(
                weak.upgrade().is_none(),
                "card {ordinal}: freed with the graph"
            );
        }
    }
}
