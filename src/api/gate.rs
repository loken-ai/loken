//! Priority-aware request gate.
//!
//! Concurrent inference requests serialize on the model lock anyway - only
//! one decode can run at a time per model. Without explicit ordering, the
//! request that grabbed the lock first wins, regardless of latency
//! sensitivity. This gate sits in front of `engine.generate*()` and orders
//! waiters so a high-priority request (FIM editor completions) skips ahead
//! of queued lower-priority requests. It does *not* preempt: a generation
//! already in flight runs to completion, then the highest-priority waiter
//! is woken next.
//!
//! Single-tenant impact: small but real - a chat that's mid-decode still
//! finishes before a freshly-arrived FIM, but the FIM jumps ahead of any
//! other queued chats.

use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::oneshot;
use tokio::sync::Mutex;

/// Request priority. Higher discriminant = higher priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum Priority {
    /// Background agent / batch fill - yields to interactive.
    Batch = 0,
    /// Default chat / generate.
    Interactive = 1,
    /// Editor completions - latency-critical, jump the queue.
    Fim = 2,
}

impl Priority {
    /// The priority a request runs at, derived from the request and never asked for: work a
    /// peer relayed at the batch priority keeps it, a fill-in-the-middle completion jumps the
    /// queue, the rest is interactive.
    pub fn of_request(headers: &axum::http::HeaderMap, fim: bool) -> Self {
        let relayed_batch = headers
            .get(crate::distributed::cluster::FORWARDED_HEADER)
            .and_then(|v| v.to_str().ok())
            == Some(crate::distributed::cluster::FORWARDED_BATCH);
        match (relayed_batch, fim) {
            (true, _) => Self::Batch,
            (false, true) => Self::Fim,
            (false, false) => Self::Interactive,
        }
    }
}

/// FIFO-within-priority waiter on the gate.
struct Waiter {
    priority: Priority,
    seq: u64,
    tx: oneshot::Sender<()>,
    req_id: u64,
}

// BinaryHeap is a max-heap; we want highest priority at the top, then
// lowest seq within the same priority (FIFO).
impl PartialEq for Waiter {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}
impl Eq for Waiter {}
impl PartialOrd for Waiter {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Waiter {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Higher priority first. Within same priority, lower seq first
        // (FIFO) - invert the seq comparison.
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

#[derive(Default)]
struct GateState {
    in_flight: usize,
    waiters: BinaryHeap<Waiter>,
    // Per-request metadata carried by the single-actor scheduler, so
    // /api/inflight can report what's actually running and queued, not
    // just counts. Keyed by `req_id`. Removed on guard drop.
    tracked: HashMap<u64, TrackedRequest>,
    // Requests that held a permit and ended, and the time they held it: the service time
    // behind the wait a refused request is told.
    served: u64,
    held_ms: u64,
}

impl GateState {
    /// Forgets a request that ended and counts the time it held its permit.
    fn finish(&mut self, req_id: u64) {
        if let Some(started) = self.tracked.remove(&req_id).and_then(|t| t.started_at_ms) {
            self.served += 1;
            self.held_ms += (now_unix_ms() - started).max(0) as u64;
        }
    }
}

/// Snapshot of one tracked request - what we expose for observability.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TrackedRequest {
    pub req_id: u64,
    pub priority: Priority,
    pub model: String,
    pub endpoint: &'static str,     // "/api/generate", "/api/chat", etc.
    pub queued_at_ms: i64,          // unix-ms, when the gate was acquired-or-queued
    pub started_at_ms: Option<i64>, // unix-ms, when the permit was actually granted
    pub state: RequestState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestState {
    Queued,
    Running,
}

/// Priority-ordered single-permit gate. Wraps a virtual "permit" - only
/// `max_in_flight` callers can hold a guard simultaneously; the rest wait,
/// and the next wake is the highest-priority waiter.
pub struct RequestGate {
    state: Mutex<GateState>,
    max_in_flight: usize,
    seq_counter: AtomicU64,
    req_id_counter: AtomicU64,
}

/// Seconds a request that queues behind `queued` others can expect to wait: each of them and
/// itself holds a permit for the mean of the `served` requests that ended, `held_ms` in all,
/// and `slots` permits run at once. Nothing until a request has ended. Never under 1.
fn expected_wait_secs(served: u64, held_ms: u64, queued: usize, slots: usize) -> Option<u64> {
    if served == 0 {
        return None;
    }
    let mean_ms = held_ms as f64 / served as f64;
    let secs = ((queued + 1) as f64 * mean_ms / slots as f64 / 1000.0).ceil();
    Some((secs as u64).max(1))
}

fn now_unix_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

impl RequestGate {
    pub fn new(max_in_flight: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState::default()),
            max_in_flight: max_in_flight.max(1),
            seq_counter: AtomicU64::new(0),
            req_id_counter: AtomicU64::new(0),
        })
    }

    /// Takes a permit, waiting for it in priority order.
    /// With `wait`, gives up after it and returns `None`; without, waits until the permit comes.
    /// A request whose client leaves drops this future, and the gate skips its waiter.
    /// On timeout the waiter is removed under the lock; the race where
    /// the permit was already transferred to us (release popped our waiter and the
    /// send landed just as the deadline fired) is handled by draining the channel
    /// and handing the permit onward - no slot is ever leaked.
    pub async fn acquire_with_info_timeout(
        self: &Arc<Self>,
        priority: Priority,
        model: String,
        endpoint: &'static str,
        wait: Option<std::time::Duration>,
    ) -> Option<RequestGuard> {
        let req_id = self.req_id_counter.fetch_add(1, Ordering::Relaxed);
        let queued_at_ms = now_unix_ms();
        let rx_opt = {
            let mut g = self.state.lock().await;
            if g.in_flight < self.max_in_flight {
                g.in_flight += 1;
                g.tracked.insert(
                    req_id,
                    TrackedRequest {
                        req_id,
                        priority,
                        model: model.clone(),
                        endpoint,
                        queued_at_ms,
                        started_at_ms: Some(queued_at_ms),
                        state: RequestState::Running,
                    },
                );
                None
            } else {
                let seq = self.seq_counter.fetch_add(1, Ordering::Relaxed);
                let (tx, rx) = oneshot::channel();
                g.waiters.push(Waiter {
                    priority,
                    seq,
                    tx,
                    req_id,
                });
                g.tracked.insert(
                    req_id,
                    TrackedRequest {
                        req_id,
                        priority,
                        model: model.clone(),
                        endpoint,
                        queued_at_ms,
                        started_at_ms: None,
                        state: RequestState::Queued,
                    },
                );
                tracing::info!(
                    "RequestGate: QUEUED req_id={} priority={:?} seq={} queue_depth={} (timeout {:?})",
                    req_id, priority, seq, g.waiters.len(), wait
                );
                Some(rx)
            }
        };
        if let Some(mut rx) = rx_opt {
            let timed_out = match wait {
                Some(wait) => {
                    let sleep = tokio::time::sleep(wait);
                    tokio::pin!(sleep);
                    tokio::select! {
                        _ = &mut rx => false,
                        _ = &mut sleep => true,
                    }
                }
                None => (&mut rx).await.is_err(),
            };
            if timed_out {
                let mut g = self.state.lock().await;
                let before = g.waiters.len();
                // BinaryHeap::retain - drop our waiter if still queued.
                g.waiters.retain(|w| w.req_id != req_id);
                let was_queued = g.waiters.len() < before;
                g.tracked.remove(&req_id);
                if !was_queued {
                    // release() already popped us; if its send landed we own a
                    // permit - pass it to the next waiter / free the slot.
                    if rx.try_recv().is_ok() {
                        self.release(&mut g);
                    }
                }
                tracing::warn!(
                    "RequestGate: TIMEOUT req_id={} after {:?} (endpoint={endpoint})",
                    req_id,
                    wait.unwrap_or_default()
                );
                return None;
            }
            let mut g = self.state.lock().await;
            if let Some(entry) = g.tracked.get_mut(&req_id) {
                entry.started_at_ms = Some(now_unix_ms());
                entry.state = RequestState::Running;
            }
        }
        Some(RequestGuard {
            gate: self.clone(),
            req_id,
        })
    }

    fn release(&self, state: &mut GateState) {
        // Loop until the permit actually lands: a waiter whose receiver is gone
        // (client disconnected while queued, or acquire timed out) must NOT
        // swallow the permit - a silently-failing `tx.send` here used to leak
        // the in-flight slot permanently, wedging the whole gate.
        while let Some(next) = state.waiters.pop() {
            if next.tx.send(()).is_ok() {
                tracing::info!(
                    "RequestGate: WAKING (priority={:?}, seq={}, remaining={})",
                    next.priority,
                    next.seq,
                    state.waiters.len()
                );
                // in_flight stays at max_in_flight: we transfer the permit.
                return;
            }
            // Dead waiter: drop its tracked entry and hand the permit onward.
            state.tracked.remove(&next.req_id);
            tracing::info!(
                "RequestGate: skipping dead waiter req_id={} (receiver gone)",
                next.req_id
            );
        }
        state.in_flight = state.in_flight.saturating_sub(1);
    }

    /// Seconds after which a refused request can expect a permit: the requests ahead of it
    /// and itself, each holding a permit for the mean time permits were held, over the
    /// permits that run at once. Nothing until a request has ended.
    pub async fn retry_after_secs(&self) -> Option<u64> {
        let g = self.state.lock().await;
        expected_wait_secs(g.served, g.held_ms, g.waiters.len(), self.max_in_flight)
    }

    /// Snapshot of the current gate state for observability.
    /// How many requests may run at once. Published so a peer can read this node's load as a
    /// fraction of what it can actually take, rather than as a raw count that means nothing
    /// without the capacity beside it.
    pub fn capacity(&self) -> usize {
        self.max_in_flight
    }

    pub async fn snapshot(&self) -> GateSnapshot {
        let g = self.state.lock().await;
        let mut by_priority = [0usize; 3]; // [Batch, Interactive, Fim]
        for w in g.waiters.iter() {
            let idx = match w.priority {
                Priority::Batch => 0,
                Priority::Interactive => 1,
                Priority::Fim => 2,
            };
            by_priority[idx] += 1;
        }
        let mut requests: Vec<TrackedRequest> = g.tracked.values().cloned().collect();
        sort_requests(&mut requests);
        GateSnapshot {
            in_flight: g.in_flight,
            queue_depth: g.waiters.len(),
            queued_batch: by_priority[0],
            queued_interactive: by_priority[1],
            queued_fim: by_priority[2],
            requests,
        }
    }
}

/// Sorts tracked requests: running ones first, then by priority, highest first, then by the
/// time they queued, earliest first.
fn sort_requests(requests: &mut [TrackedRequest]) {
    requests.sort_by(|a, b| {
        (b.state == RequestState::Running)
            .cmp(&(a.state == RequestState::Running))
            .then(b.priority.cmp(&a.priority))
            .then(a.queued_at_ms.cmp(&b.queued_at_ms))
    });
}

/// The requests `gates` let run at once, added up.
#[cfg(test)]
pub fn capacity_of(gates: &[Arc<RequestGate>]) -> usize {
    gates.iter().map(|g| g.capacity()).sum()
}

/// The snapshots of `gates` added up: their counts summed, their requests in one sorted list.
/// For a single gate it is that gate's snapshot.
pub async fn snapshot_of(gates: &[Arc<RequestGate>]) -> GateSnapshot {
    let mut total = GateSnapshot {
        in_flight: 0,
        queue_depth: 0,
        queued_batch: 0,
        queued_interactive: 0,
        queued_fim: 0,
        requests: Vec::new(),
    };
    for gate in gates {
        let one = gate.snapshot().await;
        total.in_flight += one.in_flight;
        total.queue_depth += one.queue_depth;
        total.queued_batch += one.queued_batch;
        total.queued_interactive += one.queued_interactive;
        total.queued_fim += one.queued_fim;
        total.requests.extend(one.requests);
    }
    sort_requests(&mut total.requests);
    total
}

/// Read-only view of the gate's queueing state. Used by /api/inflight.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GateSnapshot {
    pub in_flight: usize,
    pub queue_depth: usize,
    pub queued_batch: usize,
    pub queued_interactive: usize,
    pub queued_fim: usize,
    /// Per-request detail: running and queued. Sorted with running first,
    /// then queued by priority desc, queued_at asc.
    pub requests: Vec<TrackedRequest>,
}

pub struct RequestGuard {
    gate: Arc<RequestGate>,
    req_id: u64,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let gate = self.gate.clone();
        let req_id = self.req_id;
        if let Ok(mut g) = gate.state.try_lock() {
            g.finish(req_id);
            gate.release(&mut g);
            return;
        }
        tokio::spawn(async move {
            let mut g = gate.state.lock().await;
            g.finish(req_id);
            gate.release(&mut g);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A request is interactive unless it is a fill-in-the-middle completion or batch work a
    /// peer relayed; relayed batch work stays batch whatever else it is.
    #[test]
    fn a_request_runs_at_the_priority_its_kind_gives() {
        let mut h = axum::http::HeaderMap::new();
        assert_eq!(Priority::of_request(&h, false), Priority::Interactive);
        assert_eq!(Priority::of_request(&h, true), Priority::Fim);
        h.insert(
            crate::distributed::cluster::FORWARDED_HEADER,
            "1".parse().unwrap(),
        );
        assert_eq!(Priority::of_request(&h, false), Priority::Interactive);
        h.insert(
            crate::distributed::cluster::FORWARDED_HEADER,
            crate::distributed::cluster::FORWARDED_BATCH
                .parse()
                .unwrap(),
        );
        assert_eq!(Priority::of_request(&h, false), Priority::Batch);
        assert_eq!(Priority::of_request(&h, true), Priority::Batch);
    }

    #[test]
    fn the_wait_told_to_a_refused_request_follows_the_queue_and_the_measured_hold() {
        // Nothing has ended yet: no rate to tell.
        assert_eq!(expected_wait_secs(0, 0, 3, 2), None);
        // 3 queued and itself, each holding 2 s, 2 permits at once: 4 s.
        assert_eq!(expected_wait_secs(5, 10_000, 3, 2), Some(4));
        // A short hold still tells 1 s, never 0.
        assert_eq!(expected_wait_secs(4, 40, 0, 1), Some(1));
        // The queue lengthens the wait.
        assert!(expected_wait_secs(5, 10_000, 9, 2) > expected_wait_secs(5, 10_000, 3, 2));
    }

    #[tokio::test]
    async fn a_gate_tells_nothing_until_a_request_has_ended() {
        let gate = RequestGate::new(1);
        assert_eq!(gate.retry_after_secs().await, None);
        let guard = gate
            .acquire_with_info_timeout(
                Priority::Interactive,
                "m".into(),
                "/test",
                Some(std::time::Duration::from_secs(1)),
            )
            .await
            .unwrap();
        drop(guard);
        tokio::task::yield_now().await;
        assert!(gate.retry_after_secs().await.is_some());
    }

    #[test]
    fn priority_ord_is_fim_gt_interactive_gt_batch() {
        // BinaryHeap is a max-heap; the heap pops the *greatest*
        // priority first. Pin the natural ordering so a future
        // discriminant renumber doesn't silently demote Fim.
        assert!(Priority::Fim > Priority::Interactive);
        assert!(Priority::Interactive > Priority::Batch);
        assert!(Priority::Fim > Priority::Batch);
    }

    #[test]
    fn waiter_ord_higher_priority_pops_first() {
        // Construct waiters by-hand and pop a BinaryHeap. Higher
        // priority wins regardless of arrival order. Pure-data test
        // - no tokio needed.
        use std::collections::BinaryHeap;
        let (tx_b, _rx_b) = oneshot::channel();
        let (tx_i, _rx_i) = oneshot::channel();
        let (tx_f, _rx_f) = oneshot::channel();
        let mut heap: BinaryHeap<Waiter> = BinaryHeap::new();
        // Insert lowest priority first (seq 0), highest priority last
        // (seq 2). A naive FIFO would pop them in [0,1,2]; a priority
        // heap pops them in [Fim, Interactive, Batch] = [seq 2, 1, 0].
        heap.push(Waiter {
            priority: Priority::Batch,
            seq: 0,
            tx: tx_b,
            req_id: 100,
        });
        heap.push(Waiter {
            priority: Priority::Interactive,
            seq: 1,
            tx: tx_i,
            req_id: 101,
        });
        heap.push(Waiter {
            priority: Priority::Fim,
            seq: 2,
            tx: tx_f,
            req_id: 102,
        });
        assert_eq!(heap.pop().unwrap().req_id, 102, "Fim should pop first");
        assert_eq!(heap.pop().unwrap().req_id, 101, "Interactive second");
        assert_eq!(heap.pop().unwrap().req_id, 100, "Batch last");
    }

    #[tokio::test]
    async fn snapshot_orders_running_first_then_priority_then_queued_at() {
        // /api/inflight presents per-request rows to the Hardware tab.
        // The contract:
        //   1. Running requests come BEFORE queued (active work surfaced
        //      at the top regardless of priority).
        //   2. Within the same state, higher priority first (Fim >
        //      Interactive > Batch).
        //   3. Within the same priority, older queued_at first (FIFO
        //      shows next-to-run-first).
        //
        // Build a gate, hand-populate `tracked` (the snapshot path reads
        // from there directly), and verify the sort.
        let gate = RequestGate::new(1);
        // Drop the test's own state lock pattern - we just need to
        // poke entries in. Acquire the lock, insert, drop.
        {
            let mut g = gate.state.lock().await;
            // Two running (A=Batch, B=Fim), three queued
            // (C=Interactive @ t=200, D=Fim @ t=100, E=Interactive @ t=50).
            // Expected order: B (running Fim), A (running Batch),
            //                 D (queued Fim),
            //                 E (queued Interactive earlier),
            //                 C (queued Interactive later).
            for (req_id, prio, state, queued_at) in [
                (1u64, Priority::Batch, RequestState::Running, 10),
                (2, Priority::Fim, RequestState::Running, 20),
                (3, Priority::Interactive, RequestState::Queued, 200),
                (4, Priority::Fim, RequestState::Queued, 100),
                (5, Priority::Interactive, RequestState::Queued, 50),
            ] {
                g.tracked.insert(
                    req_id,
                    TrackedRequest {
                        req_id,
                        priority: prio,
                        model: "test".to_string(),
                        endpoint: "/api/chat",
                        queued_at_ms: queued_at,
                        started_at_ms: if state == RequestState::Running {
                            Some(queued_at + 1)
                        } else {
                            None
                        },
                        state,
                    },
                );
            }
        }
        let snap = gate.snapshot().await;
        let ids: Vec<u64> = snap.requests.iter().map(|r| r.req_id).collect();
        assert_eq!(ids, vec![2, 1, 4, 5, 3], "got: {ids:?}");
        // The aggregate counters must also be right.
        assert_eq!(snap.in_flight, 0, "no real permits taken in this test");
        // queue_depth comes from the BinaryHeap, not from tracked  -
        // tests above already pin that; here we just verify the
        // bucket counters match the queued tracked entries' priorities.
        // (queued_* fields read from waiters, not tracked - empty here.)
        assert_eq!(snap.queued_batch, 0);
        assert_eq!(snap.queued_interactive, 0);
        assert_eq!(snap.queued_fim, 0);
    }

    #[test]
    fn waiter_ord_fifo_within_same_priority() {
        // Same priority -> lower seq pops first (FIFO). The cmp impl
        // inverts the seq comparison to make the heap behave FIFO
        // within each tier - pin so a future refactor doesn't
        // accidentally LIFO.
        use std::collections::BinaryHeap;
        let mut heap: BinaryHeap<Waiter> = BinaryHeap::new();
        // Insert seq 5, 1, 3 in that arrival order. Expected pop
        // order: 1, 3, 5 (lowest seq = earliest arrival = first out).
        for seq in [5_u64, 1, 3] {
            let (tx, _rx) = oneshot::channel();
            heap.push(Waiter {
                priority: Priority::Interactive,
                seq,
                tx,
                req_id: seq + 1000,
            });
        }
        assert_eq!(
            heap.pop().unwrap().seq,
            1,
            "seq 1 (first arrival) pops first"
        );
        assert_eq!(heap.pop().unwrap().seq, 3);
        assert_eq!(heap.pop().unwrap().seq, 5);
    }

    /// The tests go through the entry point the server uses. There was an untimed
    /// `acquire` beside it, duplicating the whole enqueue-and-wake body for the sake of a
    /// shorter call here - so the queueing the tests pinned was a second copy of the
    /// queueing that runs.
    async fn acquire(gate: &Arc<RequestGate>, priority: Priority) -> RequestGuard {
        gate.acquire_with_info_timeout(
            priority,
            String::new(),
            "test",
            Some(std::time::Duration::from_secs(30)),
        )
        .await
        .expect("the gate should admit within 30s in a test")
    }

    #[tokio::test]
    async fn solo_acquire_is_immediate() {
        let gate = RequestGate::new(1);
        let _g = acquire(&gate, Priority::Interactive).await;
        // No other waiters; we should hold the permit.
    }

    #[tokio::test]
    async fn higher_priority_skips_ahead_of_queued_lower() {
        let gate = RequestGate::new(1);
        let g0 = acquire(&gate, Priority::Interactive).await; // holds permit

        let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));

        // Two waiters arrive in this order: low-priority first, then FIM.
        // Despite arriving second, FIM should run before low.
        let order1 = order.clone();
        let gate1 = gate.clone();
        let h_low = tokio::spawn(async move {
            let _g = acquire(&gate1, Priority::Batch).await;
            order1.lock().unwrap().push("low");
        });
        // Give low a moment to enqueue.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        let order2 = order.clone();
        let gate2 = gate.clone();
        let h_fim = tokio::spawn(async move {
            let _g = acquire(&gate2, Priority::Fim).await;
            order2.lock().unwrap().push("fim");
        });
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        drop(g0); // release permit
        let _ = h_low.await;
        let _ = h_fim.await;

        let final_order = order.lock().unwrap().clone();
        assert_eq!(final_order, vec!["fim", "low"]);
    }

    #[tokio::test]
    async fn fifo_within_same_priority() {
        let gate = RequestGate::new(1);
        let g0 = acquire(&gate, Priority::Interactive).await;

        let counter = Arc::new(AtomicUsize::new(0));
        let order = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));

        let mut handles = Vec::new();
        for i in 0..5 {
            let gate = gate.clone();
            let counter = counter.clone();
            let order = order.clone();
            handles.push(tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(i as u64 * 5)).await;
                let _g = acquire(&gate, Priority::Interactive).await;
                let n = counter.fetch_add(1, Ordering::SeqCst);
                order.lock().unwrap().push(i);
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                let _ = n;
            }));
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        drop(g0);
        for h in handles {
            let _ = h.await;
        }
        assert_eq!(order.lock().unwrap().clone(), vec![0, 1, 2, 3, 4]);
    }

    /// Without a bound, a request waits as long as the work ahead of it runs, and takes the
    /// permit when that work ends.
    #[tokio::test]
    async fn a_request_without_a_bound_waits_for_the_work_ahead() {
        let gate = RequestGate::new(1);
        let held = acquire(&gate, Priority::Interactive).await;
        let waiter = {
            let gate = gate.clone();
            tokio::spawn(async move {
                gate.acquire_with_info_timeout(Priority::Interactive, String::new(), "test", None)
                    .await
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(
            !waiter.is_finished(),
            "the request waits behind the work ahead"
        );
        drop(held);
        assert!(
            waiter.await.unwrap().is_some(),
            "the request takes the permit when the work ends"
        );
    }

    /// One gate reads as itself; 2 gates read as the sum of their counts and requests.
    #[tokio::test]
    async fn the_figures_of_several_gates_add_up() {
        let take = |gate: &Arc<RequestGate>, model: &str| {
            let gate = gate.clone();
            let model = model.to_string();
            async move {
                gate.acquire_with_info_timeout(
                    Priority::Interactive,
                    model,
                    "/test",
                    Some(std::time::Duration::from_secs(1)),
                )
                .await
                .unwrap()
            }
        };
        let server = RequestGate::new(1);
        let _held = take(&server, "a").await;
        let alone = snapshot_of(std::slice::from_ref(&server)).await;
        let direct = server.snapshot().await;
        assert_eq!(
            (alone.in_flight, alone.queue_depth, alone.requests.len()),
            (direct.in_flight, direct.queue_depth, direct.requests.len())
        );
        assert_eq!(capacity_of(std::slice::from_ref(&server)), 1);
        let own = RequestGate::new(2);
        let _first = take(&own, "b").await;
        let _second = take(&own, "b").await;
        let both = [server.clone(), own.clone()];
        let total = snapshot_of(&both).await;
        assert_eq!(total.in_flight, 3);
        assert_eq!(total.queue_depth, 0);
        assert_eq!(total.requests.len(), 3);
        assert_eq!(capacity_of(&both), 3);
    }
}
