//! The running cluster: what this node publishes, what it learns, and when it hands a request over.
//!
//! The pieces beside this file are mechanisms with invariants - a detector that reports
//! suspicion, arithmetic that ranks nodes, a planner that cuts a stack. None of them serves a
//! request. This is where they meet the server: a peer list, a gossip loop that keeps
//! `Membership` fed with something real, and the one decision that turns all of it into
//! behaviour - serve here, or forward whole and relay the stream back.
//!
//! Control traffic stays on HTTP/JSON, as the plan says. A forwarded request IS the request:
//! the same body to the same route on another node, which is why this can work before the
//! binary data plane carries a single activation.
//!
//! Two rules the wiring must not lose:
//!
//! - A request must never be forwarded twice. Without a marker, two nodes that each think the
//!   other is better bounce a request between them until something times out, and the symptom
//!   is a hang rather than an error.
//! - Distributing has to EARN it. `min_speedup` is why: moving a request costs a second
//!   failure domain and a relayed stream, so a peer that is merely equal keeps its hands off.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::discovery::PeerBook;
use super::membership::{Membership, NodeId, NodeState};
use super::routing::{choose, NodeRates, PrefixAnswer, RequestShape};

/// Policy. The fabric is discovered, so only these are configured.
#[derive(Debug, Clone)]
pub struct ClusterConfig {
    /// Peers to contact on start. Empty means this node runs alone and every hook below is a
    /// no-op - the single-node path must stay exactly what it was.
    pub join: Vec<String>,
    /// How often to ask peers for their state.
    pub gossip_interval_ms: u64,
    /// Refuse to move a request below this predicted speedup over serving it here.
    pub min_speedup: f64,
    /// How this node is named to its peers.
    pub node_id: NodeId,
    /// Whether the nodes hold a common secret.
    /// Only then does this node hand requests to its peers and copy models from them.
    pub authenticated: bool,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            join: Vec::new(),
            gossip_interval_ms: 1000,
            min_speedup: 1.15,
            node_id: String::new(),
            authenticated: false,
        }
    }
}

impl ClusterConfig {
    /// A node with no peers is not a cluster, and every path below must behave as before.
    pub fn is_clustered(&self) -> bool {
        !self.join.is_empty()
    }
}

/// One peer as this node sees it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PeerView {
    pub node_id: NodeId,
    /// Where this node would send a hand-over. `None` for a peer heard of but never addressed.
    pub endpoint: Option<String>,
    pub alive: bool,
    /// Suspicion from the failure detector. `None` before enough gossip rounds to judge.
    pub phi: Option<f64>,
    /// Round trip measured on the gossip request itself, not on a separate ping: pricing a
    /// hand-over against a latency nobody pays would describe a different network.
    pub rtt_ms: Option<f64>,
    pub is_self: bool,
    pub state: NodeState,
}

/// What the router decided, and why - the reason belongs in the evidence report.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    /// Serve it here.
    Local { reason: String },
    /// Hand it to a peer and relay the answer.
    Forward {
        peer: NodeId,
        url: String,
        reason: String,
    },
}

/// Live cluster state for this node.
pub struct Cluster {
    pub config: ClusterConfig,
    members: Mutex<Membership>,
    /// Rates each peer publishes about itself, aggregated over whatever it last ran.
    rates: Mutex<HashMap<NodeId, NodeRates>>,
    /// The same, per model. Consulted first: a peer's speed on one model says nothing about
    /// its speed on another, and placing a 70B request on a 0.6B measurement is how a node
    /// wins a comparison it should lose.
    rates_by_model: Mutex<HashMap<NodeId, HashMap<String, NodeRates>>>,
    /// Each peer's self-measured placement cost per model, `(layer_ms, miss_ms)`, for the cut
    /// planner. Kept beside the rates: a node measures these once and gossips them, so the cluster
    /// plans from facts rather than a flag.
    cost_by_model: Mutex<HashMap<NodeId, HashMap<String, (f64, f64)>>>,
    /// Round-trip time to each peer, measured by the gossip that just talked to it.
    rtt_ms: Mutex<HashMap<NodeId, f64>>,
    /// Where a peer can be reached.
    urls: Mutex<HashMap<NodeId, String>>,
    /// Hand-overs dispatched to each peer since its last report; that report clears them.
    sent_since_report: Mutex<HashMap<NodeId, u32>>,
    /// What this node publishes about itself.
    local: Mutex<NodeState>,
    /// Peers that just failed a hand-over, and the moment they may be considered again.
    ///
    /// The detector answers "is this node alive?", which a node returning errors quickly
    /// still is - it gossips, it publishes fine rates, and being fast at failing makes it
    /// the MOST attractive candidate. So a refusal is remembered separately from a silence.
    penalised: Mutex<HashMap<NodeId, u64>>,
    /// The peers the gossip polls, once the gossip runs.
    book: std::sync::OnceLock<Arc<Mutex<PeerBook>>>,
}

impl Cluster {
    /// Make `book` the peers the gossip polls and [`Self::adopt_peer`] adds to.
    pub fn attach_book(&self, book: Arc<Mutex<PeerBook>>) {
        let _ = self.book.set(book);
    }

    /// Poll the node `node_id` at `endpoint` from now on.
    /// A node that asks to be reached, or opens a tunnel, is taken in this way.
    pub fn adopt_peer(&self, node_id: &str, endpoint: &str) {
        if node_id == self.config.node_id {
            return;
        }
        let Some(book) = self.book.get() else {
            return;
        };
        if book
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .adopt(node_id, endpoint)
        {
            tracing::info!("cluster: {node_id} joined at {endpoint}");
        }
    }

    pub fn new(config: ClusterConfig) -> Arc<Self> {
        Arc::new(Self {
            members: Mutex::new(Membership::new(config.gossip_interval_ms as f64)),
            rates: Mutex::new(HashMap::new()),
            rates_by_model: Mutex::new(HashMap::new()),
            cost_by_model: Mutex::new(HashMap::new()),
            penalised: Mutex::new(HashMap::new()),
            rtt_ms: Mutex::new(HashMap::new()),
            urls: Mutex::new(HashMap::new()),
            sent_since_report: Mutex::new(HashMap::new()),
            local: Mutex::new(NodeState::default()),
            book: std::sync::OnceLock::new(),
            config,
        })
    }

    /// Refresh what this node advertises. Called when a model loads or unloads and as load moves.
    pub fn publish_local(&self, state: NodeState) {
        *self.local.lock().unwrap_or_else(|e| e.into_inner()) = state;
    }

    pub fn local_state(&self) -> NodeState {
        self.local.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Record what a gossip round learned about a peer.
    pub fn observe_peer(
        &self,
        node: &NodeId,
        url: &str,
        now_ms: u64,
        state: NodeState,
        rates: NodeRates,
        per_model: HashMap<String, NodeRates>,
        cost_by_model: HashMap<String, (f64, f64)>,
        rtt_ms: f64,
    ) {
        self.rates_by_model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(node.clone(), per_model);
        self.cost_by_model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(node.clone(), cost_by_model);
        self.members
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .observe(node, now_ms, state);
        self.sent_since_report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(node);
        self.rates
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(node.clone(), rates);
        self.rtt_ms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(node.clone(), rtt_ms);
        self.urls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(node.clone(), url.to_string());
    }

    /// The cut planner's inputs for `model_id`: `(nodes, rtt_pairs)`, assembled from what each node
    /// measured about itself and the round-trips this node timed. A node enters only if it has a
    /// measured cost for the model - one that has not run it cannot be planned against. `local` is
    /// this node's own measured profile; its VRAM is `local.vram` when set, else the cards it
    /// advertises, and each peer's is what its cards carry of the model when it says, else the
    /// cards it advertises.
    /// The pairs are the ones this node timed and the ones its peers published of each other;
    /// the planner prices an unlisted pair from its base latency.
    pub fn placement_inputs(
        &self,
        model_id: &str,
        now_ms: u64,
        local: super::cut_plan::NodeProfile,
    ) -> (
        Vec<(NodeId, super::cut_plan::NodeProfile)>,
        Vec<(NodeId, NodeId, f64)>,
    ) {
        // This node's advertised VRAM, read before the other locks so no lock is held across it.
        let local_cards: u64 = self.local_state().cards.iter().sum();
        let cost = self.cost_by_model.lock().unwrap_or_else(|e| e.into_inner());
        let members = self.members.lock().unwrap_or_else(|e| e.into_inner());
        let rtt = self.rtt_ms.lock().unwrap_or_else(|e| e.into_inner());
        let alive: std::collections::HashSet<NodeId> = members.alive(now_ms).into_iter().collect();
        let mut nodes: Vec<(NodeId, super::cut_plan::NodeProfile)> = vec![(
            self.config.node_id.clone(),
            super::cut_plan::NodeProfile {
                vram: if local.vram > 0 {
                    local.vram
                } else {
                    local_cards
                },
                ..local
            },
        )];
        for (node, state) in members.known() {
            if *node == self.config.node_id || !alive.contains(node) {
                continue;
            }
            // A peer that holds the model whole serves its own requests with it: it is no segment.
            if state.models.iter().any(|m| m == model_id) {
                continue;
            }
            let Some((layer_ms, miss_ms)) = cost.get(node).and_then(|m| m.get(model_id)).copied()
            else {
                continue;
            };
            // What the peer's cards carry of this model, as it placed it, when it says; else the
            // cards it has.
            let vram: u64 = state
                .card_bytes_by_model
                .get(model_id)
                .copied()
                .unwrap_or_else(|| state.cards.iter().sum());
            nodes.push((
                node.clone(),
                super::cut_plan::NodeProfile {
                    vram,
                    layer_ms,
                    miss_ms,
                },
            ));
        }
        let mut pairs: Vec<(NodeId, NodeId, f64)> = Vec::new();
        for (node, _) in &nodes {
            if *node == self.config.node_id {
                continue;
            }
            if let Some(r) = rtt.get(node).copied() {
                pairs.push((self.config.node_id.clone(), node.clone(), r));
            }
        }
        // The links between two peers, as the peer that timed them published: a chain of three
        // nodes crosses them, and this node never timed them.
        for (node, _) in &nodes {
            if *node == self.config.node_id {
                continue;
            }
            let Some(state) = members.state_of(node) else {
                continue;
            };
            for (other, r) in &state.peer_rtt_ms {
                if *other != self.config.node_id && nodes.iter().any(|(n, _)| n == other) {
                    pairs.push((node.clone(), other.clone(), *r));
                }
            }
        }
        (nodes, pairs)
    }

    /// The round trips this node timed to its peers, for it to publish.
    pub fn measured_rtts(&self) -> HashMap<NodeId, f64> {
        self.rtt_ms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Where a peer can be reached, if this node has learned its endpoint. The head uses it to ask
    /// a tail to serve its layer range.
    pub fn peer_url(&self, node: &NodeId) -> Option<String> {
        self.urls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(node)
            .cloned()
    }

    /// A hand-over to this peer failed. Keep it out of the running for a while.
    ///
    /// Scaled to the gossip period rather than to a fixed duration: a cluster that talks every
    /// second and one that talks every ten describe "a while" differently, and the point is to
    /// give the peer time to be seen recovering, not to punish it for a number of milliseconds.
    pub fn note_handover_failed(&self, peer: &NodeId, now_ms: u64) {
        const ROUNDS_OUT: u64 = 10;
        let until = now_ms + self.config.gossip_interval_ms * ROUNDS_OUT;
        self.penalised
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(peer.clone(), until);
        tracing::warn!(
            "cluster: {peer} failed a hand-over - not a candidate until +{}ms",
            self.config.gossip_interval_ms * ROUNDS_OUT
        );
    }

    /// The peer whose endpoint serves `url`: the same scheme, host and port.
    pub fn node_at(&self, url: &str) -> Option<NodeId> {
        let origin = reqwest::Url::parse(url).ok()?.origin();
        self.urls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(_, endpoint)| reqwest::Url::parse(endpoint).is_ok_and(|e| e.origin() == origin))
            .map(|(node, _)| node.clone())
    }

    /// Whether the detector counts `node` alive at `now_ms`.
    pub fn is_alive(&self, node: &NodeId, now_ms: u64) -> bool {
        let members = self.members.lock().unwrap_or_else(|e| e.into_inner());
        members
            .phi(node, now_ms)
            .is_some_and(|phi| phi < members.threshold)
    }

    /// Peers currently worth routing to.
    pub fn alive(&self, now_ms: u64) -> Vec<NodeId> {
        self.members
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alive(now_ms)
    }

    /// The live peers that have published no layer cost for `model_id`, with the address each
    /// listens on: the ones a cut planner has to ask before it can weigh them.
    pub fn unmeasured_peers(&self, model_id: &str, now_ms: u64) -> Vec<(NodeId, String)> {
        let alive = self.alive(now_ms);
        let cost = self.cost_by_model.lock().unwrap_or_else(|e| e.into_inner());
        alive
            .into_iter()
            .filter(|n| *n != self.config.node_id)
            .filter(|n| !cost.get(n).is_some_and(|m| m.contains_key(model_id)))
            .filter_map(|n| self.peer_url(&n).map(|url| (n, url)))
            .collect()
    }

    /// Serve here or hand over.
    ///
    /// `already_forwarded` is the loop breaker. A request that arrived from a peer is served
    /// where it landed, whatever the arithmetic now says: two nodes that each prefer the other
    /// would otherwise pass it back and forth until a timeout, and a hang is a far worse
    /// failure than a slightly suboptimal placement.
    /// What this node believes about every peer it knows: where it is, whether it is alive,
    /// how suspicious its silence looks, and what it last said about itself.
    ///
    /// A node publishes its own state on `/api/cluster/state`, which lets an observer see what
    /// it can reach. This is the other half: what each node can reach. A partition where two
    /// nodes each see the observer but not each other is invisible without it.
    pub fn peer_view(&self, now_ms: u64) -> Vec<PeerView> {
        let members = self.members.lock().unwrap_or_else(|e| e.into_inner());
        let urls = self.urls.lock().unwrap_or_else(|e| e.into_inner());
        let rtt = self.rtt_ms.lock().unwrap_or_else(|e| e.into_inner());
        let alive: std::collections::HashSet<NodeId> = members.alive(now_ms).into_iter().collect();
        // This node belongs in its own answer. It only enters the member table when a routing
        // decision puts it there, so a node that has served nothing would describe its peers
        // and omit itself - and an observer cannot tell that from a node that is not in the
        // cluster at all.
        let mut out: Vec<PeerView> = std::iter::once((&self.config.node_id, &self.local_state()))
            .filter(|(n, _)| members.state_of(n).is_none())
            .map(|(node, state)| PeerView {
                node_id: node.clone(),
                // The address peers were given lives in the runtime that announces it, not in
                // this table. An observer reaching this endpoint already knows where it is.
                endpoint: None,
                alive: true,
                phi: None,
                rtt_ms: Some(0.0),
                is_self: true,
                state: (*state).clone(),
            })
            .chain(members.known().map(|(node, state)| {
                // Once a decision has put this node in the table, its entry ages like a
                // peer's between decisions; the node answering this request is alive.
                let is_self = *node == self.config.node_id;
                PeerView {
                    node_id: node.clone(),
                    endpoint: urls.get(node).cloned(),
                    alive: is_self || alive.contains(node),
                    phi: if is_self {
                        None
                    } else {
                        members.phi(node, now_ms)
                    },
                    rtt_ms: if is_self {
                        Some(0.0)
                    } else {
                        rtt.get(node).copied()
                    },
                    is_self,
                    state: state.clone(),
                }
            }))
            .collect();
        out.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        out
    }

    pub fn decide(
        &self,
        req: &RequestShape,
        now_ms: u64,
        already_forwarded: bool,
        // What each peer answered when asked how much of this prompt it already holds. Asked
        // rather than derived: only the node that owns the model can tokenise for it and look
        // in its own cache, so the question travels instead of a hashing convention.
        cached: &std::collections::HashMap<NodeId, PrefixAnswer>,
    ) -> Decision {
        // Every verdict says why, one line per request: a decision to stay home looks exactly
        // like a healthy cluster until it explains itself. At info, beside the hand-over it is
        // the counterpart of, so the default filter shows both halves of the choice.
        let verdict = self.decide_inner(req, now_ms, already_forwarded, cached);
        if let Decision::Local { reason } = &verdict {
            tracing::info!("cluster: serving locally: {reason}");
        }
        verdict
    }

    /// What each node is worth for one model: its rates for THAT model where it has measured
    /// them, its aggregate otherwise.
    ///
    /// The fallback is not a free pass: a node that has never run the model also reports
    /// `needs_load`, so it is priced for the fetch as well.
    fn rates_for(&self, model: &str) -> HashMap<NodeId, NodeRates> {
        let flat = self.rates.lock().unwrap_or_else(|e| e.into_inner());
        let per = self
            .rates_by_model
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        flat.iter()
            .map(|(node, agg)| {
                let r = per
                    .get(node)
                    .and_then(|m| m.get(model))
                    .copied()
                    .unwrap_or(*agg);
                (node.clone(), r)
            })
            .collect()
    }

    fn decide_inner(
        &self,
        req: &RequestShape,
        now_ms: u64,
        already_forwarded: bool,
        cached: &std::collections::HashMap<NodeId, PrefixAnswer>,
    ) -> Decision {
        if !self.config.is_clustered() {
            return Decision::Local {
                reason: "single node".into(),
            };
        }
        if already_forwarded {
            return Decision::Local {
                reason: "already forwarded once - a second hop would risk a loop".into(),
            };
        }

        // The local node has to be in the table to be compared against, and its own state is
        // known first-hand rather than through gossip.
        {
            let mut m = self.members.lock().unwrap_or_else(|e| e.into_inner());
            m.observe(&self.config.node_id, now_ms, self.local_state());
        }

        let members = self.members.lock().unwrap_or_else(|e| e.into_inner());
        // Rates for THIS model where a node has measured it, its aggregate otherwise. The
        // fallback is not a free pass: a node that has never run the model also reports
        // needs_load, so it is priced for the fetch as well.
        let rates = self.rates_for(&req.model);
        let rtt = self.rtt_ms.lock().unwrap_or_else(|e| e.into_inner());

        // A peer that just failed a hand-over is not a candidate until its penalty expires.
        // Excluded rather than ranked down: a node that fails FAST looks fast, so any score
        // it keeps argues for sending it more work.
        let barred: std::collections::HashSet<NodeId> = {
            let mut pen = self.penalised.lock().unwrap_or_else(|e| e.into_inner());
            pen.retain(|_, until| *until > now_ms);
            pen.keys().cloned().collect()
        };

        // Work that yields goes to a peer that can take it, even a slower one. A model
        // holds one key-value cache, so whichever request ran last owns it: serving
        // optional work here costs the conversation this node is holding its cache, and
        // the next turn of that conversation re-reads a prompt it had already paid for.
        // That cost falls on a different request than the one being priced, so no estimate
        // can see it - only the fact that this request said it yields. Decided before the
        // estimates for that reason, and not at all when there is nowhere to send it.
        if req.yields {
            let alive_now: std::collections::HashSet<NodeId> =
                members.alive(now_ms).into_iter().collect();
            // The nearest peer that holds the model loaded, by the same measurements the
            // estimates use; slower than here is the point, not an objection.
            // A peer that would load the model for it is no candidate: the load costs more
            // than the turn it spares.
            let mut candidates: Vec<(&NodeId, f64)> = members
                .known()
                .filter(|(node, state)| {
                    **node != self.config.node_id
                        && !barred.contains(*node)
                        && alive_now.contains(*node)
                        && state.models.iter().any(|m| m == &req.model)
                })
                .map(|(node, _)| (node, rtt.get(node).copied().unwrap_or(f64::MAX)))
                .collect();
            candidates.sort_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(b.0))
            });
            // The addresses, once the candidates are settled. Held no longer than the
            // lookup: this table and the member table are taken in that order everywhere,
            // and a request that took them the other way round stopped the node.
            let addressed = {
                let urls = self.urls.lock().unwrap_or_else(|e| e.into_inner());
                candidates
                    .iter()
                    .find_map(|(node, _)| urls.get(*node).cloned().map(|u| ((*node).clone(), u)))
            };
            if let Some((peer, url)) = addressed {
                return Decision::Forward {
                    peer,
                    url,
                    reason: "work that yields, kept off the node holding a conversation".into(),
                };
            }
        }

        // The local node judges itself by its own meter, not by the pessimistic default: the
        // rates map is filled by gossip, and gossip only ever describes PEERS. Left out, this
        // node priced itself at the unknown-peer floor and handed over work it would have
        // finished eighty times faster - the exact mirror of the bug where it never handed
        // over at all.
        // This node's own state, known first-hand. Read before any decision that assumes a
        // local option exists: a node without the weights has none.
        let here = members
            .state_of(&self.config.node_id)
            .cloned()
            .unwrap_or_default();
        // While every lane here is busy, a live peer that can serve the model and has never
        // measured it takes the request.
        // It measures itself serving it, and the estimates compare measures from then on.
        if here.lanes > 0 && here.busy >= here.lanes {
            let alive_now: std::collections::HashSet<NodeId> =
                members.alive(now_ms).into_iter().collect();
            let mut unmeasured: Vec<NodeId> = {
                let measured = self
                    .rates_by_model
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                members
                    .known()
                    .filter(|(node, state)| {
                        **node != self.config.node_id
                            && !barred.contains(*node)
                            && alive_now.contains(*node)
                            && super::routing::can_serve(state, &req.model)
                            && !measured
                                .get(*node)
                                .is_some_and(|m| m.contains_key(&req.model))
                    })
                    .map(|(node, _)| node.clone())
                    .collect()
            };
            unmeasured.sort();
            let addressed = {
                let urls = self.urls.lock().unwrap_or_else(|e| e.into_inner());
                unmeasured
                    .into_iter()
                    .find_map(|node| urls.get(&node).cloned().map(|u| (node, u)))
            };
            if let Some((peer, url)) = addressed {
                return Decision::Forward {
                    peer,
                    url,
                    reason: "a peer never measured on this model takes a request while every \
                             lane here is busy"
                        .into(),
                };
            }
        }
        let mut rates = rates;
        if !rates.contains_key(&self.config.node_id) {
            let own = super::rate_meter::snapshot(&req.model);
            if own.decode_tok_per_s <= 0.0 && super::routing::can_serve(&here, &req.model) {
                // Bootstrap: with neither a measurement nor a hardware prior this node
                // cannot compare itself to anyone - priced at the unknown floor it would
                // forward everything and never measure itself. The first request stays
                // home and becomes the meter. Only where home can serve it at all: a model
                // this node does not hold has no meter to become.
                return Decision::Local {
                    reason: "no local price for this model yet".into(),
                };
            }
            {
                let dflt = super::routing::NodeRates::default();
                let or_unknown = |v: f64, fb: f64| if v > 0.0 { v } else { fb };
                rates.insert(
                    self.config.node_id.clone(),
                    super::routing::NodeRates {
                        prefill_tok_per_s: or_unknown(
                            own.prefill_tok_per_s,
                            dflt.prefill_tok_per_s,
                        ),
                        decode_tok_per_s: or_unknown(own.decode_tok_per_s, dflt.decode_tok_per_s),
                        model_load_s: or_unknown(own.model_load_s, dflt.model_load_s),
                        agg_tok_per_s: own.agg_tok_per_s,
                    },
                );
            }
        }

        let Some(best) = choose(
            &self.config.node_id,
            &members,
            now_ms,
            &rates,
            &rtt,
            req,
            cached,
            &barred,
            &self
                .sent_since_report
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        ) else {
            return Decision::Local {
                reason: "no peer published anything usable".into(),
            };
        };
        // How long serving it here would take. Computed before the winner is known, because
        // it is what every other estimate is worth comparing against - including when the
        // winner IS this node, which is the case a breakdown emitted only on hand-over can
        // never show.
        let local_rates = rates.get(&self.config.node_id).copied().unwrap_or_default();
        let local = super::routing::estimate(
            &self.config.node_id,
            &here,
            local_rates,
            req,
            0.0,
            cached.get(&self.config.node_id).copied(),
        );
        tracing::debug!(
            "cluster: best={} {:.0}ms vs here {:.0}ms | here {} | best {}",
            best.node,
            best.completion_ms,
            local.completion_ms,
            local.terms,
            best.terms
        );

        if best.node == self.config.node_id {
            return Decision::Local {
                reason: "this node is the best estimate".into(),
            };
        }

        let speedup = if best.completion_ms > 0.0 {
            local.completion_ms / best.completion_ms
        } else {
            f64::INFINITY
        };
        // The margin exists because moving a request costs more than the arithmetic models.
        // It cannot apply when the alternative is not serving the request at all: a node
        // without the weights on disk has no local option to compare against, however
        // favourable the numbers look.
        if speedup < self.config.min_speedup && super::routing::can_serve(&here, &req.model) {
            return Decision::Local {
                reason: format!(
                    "peer {} is only {speedup:.2}x faster, below the {:.2}x a hand-over has to earn",
                    best.node, self.config.min_speedup
                ),
            };
        }

        let url = self
            .urls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&best.node)
            .cloned();
        if url.is_some() {
            *self
                .sent_since_report
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(best.node.clone())
                .or_insert(0) += 1;
        }
        match url {
            Some(url) => Decision::Forward {
                peer: best.node.clone(),
                url,
                // A node without the weights has no local time to be slower than, so quoting a
                // ratio against one would describe a race that was never run.
                reason: if super::routing::can_serve(&here, &req.model) {
                    format!(
                        "{speedup:.2}x faster there ({} prompt tokens already cached, {} ms \
                         predicted against {} ms here)",
                        best.prefix_hits,
                        best.completion_ms.round(),
                        local.completion_ms.round()
                    )
                } else {
                    format!(
                        "{} is not in this node's catalogue ({} prompt tokens already cached \
                         there, {} ms predicted)",
                        req.model,
                        best.prefix_hits,
                        best.completion_ms.round()
                    )
                },
            },
            // Known through gossip but not reachable: serving here is the honest fallback.
            None => Decision::Local {
                reason: format!("no address known for {}", best.node),
            },
        }
    }
}

/// How long a node waits for a node's answer to how much of a prompt it holds.
/// A node that has not answered by then is priced as not having answered.
pub const PREFIX_ASK_DEADLINE: std::time::Duration = std::time::Duration::from_millis(250);

/// Header marking a request that has already been handed over once - the loop guard.
pub const FORWARDED_HEADER: &str = "x-loken-forwarded";

/// The value of [`FORWARDED_HEADER`] on work relayed at the batch priority; any other value
/// marks interactive work.
pub const FORWARDED_BATCH: &str = "batch";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_inputs_takes_the_room_a_node_gave_the_model() {
        let c = Cluster::new(cfg(&["b"]));
        let state = |gb: u64, carried_gb: Option<u64>| NodeState {
            cards: vec![gb << 30, gb << 30],
            card_bytes_by_model: carried_gb
                .map(|g| std::collections::HashMap::from([("m".to_string(), g << 30)]))
                .unwrap_or_default(),
            ..Default::default()
        };
        c.publish_local(state(16, None));
        let mut costs = std::collections::HashMap::new();
        costs.insert("m".to_string(), (1.0, 0.0));
        c.observe_peer(
            &"b".into(),
            "http://b",
            0,
            state(8, Some(11)),
            NodeRates::default(),
            std::collections::HashMap::new(),
            costs,
            0.3,
        );
        let local = |vram: u64| super::super::cut_plan::NodeProfile {
            vram,
            layer_ms: 1.0,
            miss_ms: 0.0,
        };
        let vram = |nodes: &[(String, super::super::cut_plan::NodeProfile)], id: &str| {
            nodes.iter().find(|(n, _)| n == id).unwrap().1.vram
        };
        let (nodes, _) = c.placement_inputs("m", 0, local(0));
        assert_eq!(
            vram(&nodes, "self"),
            32u64 << 30,
            "the cards, when none is said"
        );
        assert_eq!(vram(&nodes, "b"), 11u64 << 30, "what the peer carried");
        let (nodes, _) = c.placement_inputs("m", 0, local(14 << 30));
        assert_eq!(vram(&nodes, "self"), 14u64 << 30, "what this node carried");
    }

    #[test]
    fn the_peers_to_measure_are_the_live_ones_without_a_cost_for_the_model() {
        let c = Cluster::new(cfg(&["b", "c"]));
        c.publish_local(NodeState::default());
        let observe = |node: &str, costs: std::collections::HashMap<String, (f64, f64)>| {
            c.observe_peer(
                &node.into(),
                &format!("http://{node}"),
                0,
                NodeState::default(),
                NodeRates::default(),
                std::collections::HashMap::new(),
                costs,
                0.3,
            )
        };
        observe(
            "b",
            std::collections::HashMap::from([("m".to_string(), (1.0, 2.0))]),
        );
        observe(
            "c",
            std::collections::HashMap::from([("other".to_string(), (1.0, 2.0))]),
        );
        let ask = c.unmeasured_peers("m", 0);
        assert_eq!(ask, vec![("c".to_string(), "http://c".to_string())]);
        assert_eq!(
            c.unmeasured_peers("other", 0).len(),
            1,
            "b has no cost for it"
        );
    }

    #[test]
    fn placement_inputs_prices_the_links_between_two_peers_from_what_they_publish() {
        let c = Cluster::new(cfg(&["b", "c"]));
        c.publish_local(NodeState::default());
        let costs = || {
            let mut m = std::collections::HashMap::new();
            m.insert("m".to_string(), (2.0, 1.0));
            m
        };
        let published = |to: &str, ms: f64| NodeState {
            peer_rtt_ms: std::collections::HashMap::from([(to.to_string(), ms)]),
            ..Default::default()
        };
        for (me, other, ms) in [("b", "c", 0.7), ("c", "b", 0.9)] {
            c.observe_peer(
                &me.to_string(),
                "http://x",
                0,
                published(other, ms),
                NodeRates::default(),
                std::collections::HashMap::new(),
                costs(),
                0.3,
            );
        }
        let local = super::super::cut_plan::NodeProfile {
            vram: 1 << 30,
            layer_ms: 1.0,
            miss_ms: 1.0,
        };
        let (_, pairs) = c.placement_inputs("m", 0, local);
        let has =
            |a: &str, b: &str, ms: f64| pairs.iter().any(|p| p.0 == a && p.1 == b && p.2 == ms);
        assert!(
            has("self", "b", 0.3) && has("self", "c", 0.3),
            "the links this node timed"
        );
        assert!(
            has("b", "c", 0.7) && has("c", "b", 0.9),
            "the links its peers timed: {pairs:?}"
        );
    }

    /// A peer that holds the model whole serves it there: the cut plans without it.
    #[test]
    fn placement_inputs_leaves_out_a_peer_holding_the_model() {
        let c = Cluster::new(cfg(&["b"]));
        let costs = {
            let mut m = std::collections::HashMap::new();
            m.insert("m".to_string(), (2.0, 1.0));
            m
        };
        let holding = NodeState {
            cards: vec![16 << 30],
            models: vec!["m".into()],
            ..Default::default()
        };
        c.observe_peer(
            &"b".into(),
            "http://b",
            0,
            holding,
            NodeRates::default(),
            std::collections::HashMap::new(),
            costs,
            0.3,
        );
        let local = super::super::cut_plan::NodeProfile {
            vram: 0,
            layer_ms: 1.75,
            miss_ms: 1.1,
        };
        let (nodes, _) = c.placement_inputs("m", 0, local);
        assert!(nodes.iter().all(|(n, _)| n != "b"), "{nodes:?}");
    }

    #[test]
    fn placement_inputs_gathers_measured_peers() {
        let c = Cluster::new(cfg(&["b"]));
        let with_card = |gb: u64| NodeState {
            cards: vec![gb << 30],
            ..Default::default()
        };
        c.publish_local(with_card(32));
        let costs = |ms: (f64, f64)| {
            let mut m = std::collections::HashMap::new();
            m.insert("m".to_string(), ms);
            m
        };
        // Peer b measured a cost for model m; peer d has run nothing for m.
        c.observe_peer(
            &"b".into(),
            "http://b",
            0,
            with_card(16),
            NodeRates::default(),
            std::collections::HashMap::new(),
            costs((2.0, 1.0)),
            0.3,
        );
        c.observe_peer(
            &"d".into(),
            "http://d",
            0,
            with_card(8),
            NodeRates::default(),
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
            0.4,
        );
        let local = super::super::cut_plan::NodeProfile {
            vram: 0,
            layer_ms: 1.75,
            miss_ms: 1.1,
        };
        let (nodes, pairs) = c.placement_inputs("m", 0, local);
        let ids: Vec<String> = nodes.iter().map(|(n, _)| n.clone()).collect();
        assert!(ids.contains(&"self".to_string()));
        assert!(
            ids.contains(&"b".to_string()),
            "a peer that measured m is planned against"
        );
        assert!(
            !ids.contains(&"d".to_string()),
            "a peer with no cost for m is left out"
        );
        let self_p = nodes.iter().find(|(n, _)| n == "self").unwrap().1;
        assert_eq!(self_p.vram, 32u64 << 30);
        let b_p = nodes.iter().find(|(n, _)| n == "b").unwrap().1;
        assert_eq!(
            (b_p.layer_ms, b_p.miss_ms, b_p.vram),
            (2.0, 1.0, 16u64 << 30)
        );
        assert!(pairs
            .iter()
            .any(|(a, b, r)| a == "self" && b == "b" && *r == 0.3));
    }

    fn shape() -> RequestShape {
        RequestShape {
            model: "qwen3:8b".into(),
            prompt_tokens: 64,
            max_tokens: 128,
            yields: false,
        }
    }

    /// Nobody answered - every node priced as holding none of the prompt.
    fn nothing_cached() -> std::collections::HashMap<NodeId, PrefixAnswer> {
        std::collections::HashMap::new()
    }

    fn cfg(peers: &[&str]) -> ClusterConfig {
        ClusterConfig {
            join: peers.iter().map(|s| s.to_string()).collect(),
            node_id: "self".into(),
            ..Default::default()
        }
    }

    fn busy() -> NodeState {
        NodeState {
            models: vec!["qwen3:8b".into()],
            load: 0.95,
            ..Default::default()
        }
    }
    fn free() -> NodeState {
        NodeState {
            models: vec!["qwen3:8b".into()],
            load: 0.0,
            ..Default::default()
        }
    }
    fn quick() -> NodeRates {
        NodeRates {
            prefill_tok_per_s: 2000.0,
            decode_tok_per_s: 80.0,
            model_load_s: 20.0,
            agg_tok_per_s: 0.0,
        }
    }

    /// Work that yields goes to a peer even when this node would serve it faster.
    ///
    /// A model holds one key-value cache, so whichever request ran last owns it. Optional
    /// work served beside a conversation costs that conversation its cache, and the next
    /// turn re-reads a prompt it had already paid for - measured at over two minutes
    /// against one second. The cost falls on a different request than the one being
    /// priced, so the estimate cannot see it and the decision is made on the declaration.
    #[test]
    fn work_that_yields_is_kept_off_the_node_holding_a_conversation() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(free());
        // A peer that is slower on every measurement, and still the right place for this.
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            free(),
            NodeRates {
                prefill_tok_per_s: 50.0,
                decode_tok_per_s: 2.0,
                model_load_s: 20.0,
                agg_tok_per_s: 0.0,
            },
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        let yielding = RequestShape {
            yields: true,
            ..shape()
        };
        match c.decide(&yielding, 0, false, &nothing_cached()) {
            Decision::Forward { peer, .. } => assert_eq!(peer, "b"),
            other => panic!("yielding work stayed home: {other:?}"),
        }
        // The same request that does not yield is priced as it always was.
        assert!(matches!(
            c.decide(&shape(), 0, false, &nothing_cached()),
            Decision::Local { .. }
        ));
    }

    /// Work that yields goes only to a peer that holds the model loaded.
    /// A peer that would load it for that work is no candidate: the work runs here.
    #[test]
    fn work_that_yields_is_not_sent_to_a_peer_that_would_load_the_model() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(free());
        let on_disk = NodeState {
            models: Vec::new(),
            serves: Some(vec!["qwen3:8b".into()]),
            ..Default::default()
        };
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            on_disk,
            quick(),
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        let yielding = RequestShape {
            yields: true,
            ..shape()
        };
        assert!(matches!(
            c.decide(&yielding, 0, false, &nothing_cached()),
            Decision::Local { .. }
        ));
    }

    /// This node with every lane busy, beside a peer `b` that can serve the model, measured on it
    /// when `measured` is set.
    fn busy_here_beside(lanes_busy: u32, measured: bool) -> Arc<Cluster> {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(NodeState {
            busy: lanes_busy,
            lanes: 2,
            ..free()
        });
        let per_model = match measured {
            true => HashMap::from([("qwen3:8b".to_string(), quick())]),
            false => HashMap::new(),
        };
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            free(),
            NodeRates {
                prefill_tok_per_s: 50.0,
                decode_tok_per_s: 2.0,
                model_load_s: 20.0,
                agg_tok_per_s: 0.0,
            },
            per_model,
            HashMap::new(),
            1.0,
        );
        c
    }

    /// The unmeasured-peer forward, by its reason.
    fn to_unmeasured(d: &Decision) -> bool {
        matches!(d, Decision::Forward { peer, reason, .. } if peer == "b" && reason.contains("never measured"))
    }

    /// Every lane busy here: a peer never measured on the model takes the request.
    #[test]
    fn a_busy_node_sends_a_request_to_a_peer_never_measured_on_the_model() {
        let c = busy_here_beside(2, false);
        assert!(to_unmeasured(&c.decide(
            &shape(),
            0,
            false,
            &nothing_cached()
        )));
    }

    /// A free lane here keeps the request off that route.
    #[test]
    fn a_node_with_a_free_lane_does_not_send_to_an_unmeasured_peer() {
        let c = busy_here_beside(1, false);
        assert!(!to_unmeasured(&c.decide(
            &shape(),
            0,
            false,
            &nothing_cached()
        )));
    }

    /// A peer measured on the model is priced by its measures, not sent the request blind.
    #[test]
    fn a_busy_node_does_not_send_blind_to_a_measured_peer() {
        let c = busy_here_beside(2, true);
        assert!(!to_unmeasured(&c.decide(
            &shape(),
            0,
            false,
            &nothing_cached()
        )));
    }

    /// With nowhere to send it, work that yields is still work: it runs here.
    #[test]
    fn work_that_yields_with_no_peer_is_served_here() {
        let c = Cluster::new(ClusterConfig {
            node_id: "self".into(),
            ..Default::default()
        });
        c.publish_local(free());
        let yielding = RequestShape {
            yields: true,
            ..shape()
        };
        assert!(matches!(
            c.decide(&yielding, 0, false, &nothing_cached()),
            Decision::Local { .. }
        ));
    }

    /// A node with no peers must behave exactly as it did before any of this existed. The
    /// clustering code has to be invisible on the machine that is not clustered.
    #[test]
    fn a_node_with_no_peers_always_serves_locally() {
        let c = Cluster::new(ClusterConfig {
            node_id: "self".into(),
            ..Default::default()
        });
        c.publish_local(busy());
        assert!(matches!(
            c.decide(&shape(), 0, false, &nothing_cached()),
            Decision::Local { .. }
        ));
    }

    /// A node that does not hold the weights has nothing to keep at home: before it has
    /// priced itself, it still hands the request to the peer that serves the model.
    #[test]
    fn a_node_without_the_weights_hands_over_before_it_has_a_price() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(NodeState {
            serves: Some(vec!["other:1b".into()]),
            ..Default::default()
        });
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            free(),
            quick(),
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        match c.decide(&shape(), 0, false, &nothing_cached()) {
            Decision::Forward { peer, .. } => assert_eq!(peer, "b"),
            d => panic!("expected a hand-over, got {d:?}"),
        }
    }

    /// The node answering a peers query is alive by definition, however long ago a routing
    /// decision last refreshed its own entry in the table.
    #[test]
    fn the_node_itself_stays_alive_in_its_own_peers_view() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(free());
        let _ = c.decide(&shape(), 0, false, &nothing_cached());
        let much_later = 600_000;
        let me = c
            .peer_view(much_later)
            .into_iter()
            .find(|p| p.is_self)
            .expect("the node lists itself");
        assert!(me.alive, "the answering node reported itself dead");
    }

    /// The hand-over: this node is saturated, a peer is free, and the request goes there.
    #[test]
    fn a_saturated_node_hands_the_request_to_a_free_peer() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(busy());
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            free(),
            quick(),
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        {
            let mut r = c.rates.lock().unwrap();
            r.insert("self".into(), quick());
        }
        match c.decide(&shape(), 0, false, &nothing_cached()) {
            Decision::Forward { peer, url, .. } => {
                assert_eq!(peer, "b");
                assert_eq!(url, "http://b:11435");
            }
            d => panic!("expected a hand-over, got {d:?}"),
        }
    }

    /// The loop breaker. A request that already came from a peer is served where it landed,
    /// whatever the arithmetic says - two nodes each preferring the other would otherwise
    /// bounce it until a timeout, and the client sees a hang rather than an error.
    #[test]
    fn a_request_that_already_hopped_once_is_never_forwarded_again() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(busy());
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            free(),
            quick(),
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        {
            let mut r = c.rates.lock().unwrap();
            r.insert("self".into(), quick());
        }
        // Same state that produced a hand-over above.
        assert!(matches!(
            c.decide(&shape(), 0, false, &nothing_cached()),
            Decision::Forward { .. }
        ));
        match c.decide(&shape(), 0, true, &nothing_cached()) {
            Decision::Local { reason } => assert!(reason.contains("already forwarded")),
            d => panic!("a second hop was allowed: {d:?}"),
        }
    }

    /// Distributing must earn it. A peer that is barely better keeps its hands off, because
    /// moving a request costs a second failure domain and a relayed stream that the
    /// arithmetic does not model.
    #[test]
    fn a_marginally_better_peer_does_not_take_the_request() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        // 0.05 against 0.0 is a real difference and a tiny one.
        c.publish_local(NodeState {
            load: 0.05,
            ..free()
        });
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            free(),
            quick(),
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        {
            let mut r = c.rates.lock().unwrap();
            r.insert("self".into(), quick());
        }
        match c.decide(&shape(), 0, false, &nothing_cached()) {
            Decision::Local { reason } => assert!(reason.contains("below the"), "got: {reason}"),
            d => panic!("a marginal gain moved the request: {d:?}"),
        }
    }

    /// A peer known through gossip but with no address must not silently drop the request.
    #[test]
    fn a_peer_without_an_address_falls_back_to_serving_here() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(busy());
        {
            let mut m = c.members.lock().unwrap();
            m.observe(&"b".into(), 0, free());
            let mut r = c.rates.lock().unwrap();
            r.insert("b".into(), quick());
            r.insert("self".into(), quick());
        }
        match c.decide(&shape(), 0, false, &nothing_cached()) {
            Decision::Local { reason } => assert!(reason.contains("no address"), "got: {reason}"),
            d => panic!("forwarded to an unreachable peer: {d:?}"),
        }
    }

    /// This node, whose resident cache holds `x_held` tokens of conversation `x`, beside a free
    /// peer `b`.
    /// `b` serves the model when `b_serves` is set, and another model otherwise.
    fn holding_x_beside(b_serves: bool, x_held: u32) -> Arc<Cluster> {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(NodeState {
            resident_tokens_by_model: HashMap::from([("qwen3:8b".to_string(), x_held)]),
            ..free()
        });
        let b = match b_serves {
            true => free(),
            false => NodeState {
                serves: Some(vec!["other:1b".into()]),
                ..Default::default()
            },
        };
        c.observe_peer(
            &"b".into(),
            "http://b:11435",
            0,
            b,
            quick(),
            HashMap::new(),
            HashMap::new(),
            1.0,
        );
        c.rates.lock().unwrap().insert("self".into(), quick());
        c
    }

    /// A request of conversation `y` goes to the peer: served here, it writes over the rows of
    /// conversation `x`.
    /// The next turn of `x` stays here.
    /// With no peer able to serve the model, `y` is served here.
    #[test]
    fn a_conversation_goes_where_it_writes_over_no_other() {
        let (x_held, system) = (60_000, 2_000);
        let y = RequestShape {
            prompt_tokens: 30_000,
            ..shape()
        };
        let x = RequestShape {
            prompt_tokens: x_held + 1_000,
            ..shape()
        };
        let answered = |here: u32, b: u32| {
            let credit = |tokens| PrefixAnswer {
                cached_tokens: tokens,
                resident_shared_tokens: Some(tokens),
            };
            HashMap::from([
                ("self".to_string(), credit(here)),
                ("b".to_string(), credit(b)),
            ])
        };
        let c = holding_x_beside(true, x_held);
        match c.decide(&y, 0, false, &answered(system, 0)) {
            Decision::Forward { peer, .. } => assert_eq!(peer, "b"),
            d => panic!("conversation y wrote over x here: {d:?}"),
        }
        let c = holding_x_beside(true, x_held);
        assert!(matches!(
            c.decide(&x, 0, false, &answered(x_held, 0)),
            Decision::Local { .. }
        ));
        let c = holding_x_beside(false, x_held);
        assert!(matches!(
            c.decide(&y, 0, false, &answered(system, 0)),
            Decision::Local { .. }
        ));
    }

    /// The body a node sends on `/api/cluster/prefix` reads back as the answer it sent.
    /// A body from a node that sends no shared count reads as its credit alone.
    /// A body without a credit is no answer.
    #[test]
    fn a_prefix_answer_round_trips_through_its_body() {
        let sent = PrefixAnswer {
            cached_tokens: 40_000,
            resident_shared_tokens: Some(2_000),
        };
        let body = serde_json::to_value(sent).unwrap();
        assert_eq!(body["resident_shared_tokens"], 2_000);
        assert_eq!(PrefixAnswer::parse(body), Some(sent));
        assert_eq!(
            PrefixAnswer::parse(serde_json::json!({ "cached_tokens": 40_000 })),
            Some(PrefixAnswer {
                cached_tokens: 40_000,
                resident_shared_tokens: None,
            })
        );
        assert_eq!(PrefixAnswer::parse(serde_json::json!({})), None);
    }

    /// A peer that stops gossiping leaves the table, and the request comes home rather than
    /// waiting for a node that will not answer.
    #[test]
    fn a_silent_peer_stops_receiving_requests() {
        let c = Cluster::new(cfg(&["http://b:11435"]));
        c.publish_local(busy());
        for t in (0..2000).step_by(1000) {
            c.observe_peer(
                &"b".into(),
                "http://b:11435",
                t,
                free(),
                quick(),
                HashMap::new(),
                HashMap::new(),
                1.0,
            );
        }
        {
            let mut r = c.rates.lock().unwrap();
            r.insert("self".into(), quick());
        }
        assert!(matches!(
            c.decide(&shape(), 2000, false, &nothing_cached()),
            Decision::Forward { .. }
        ));
        // Long silence: it must leave the routing table.
        assert!(matches!(
            c.decide(&shape(), 60_000, false, &nothing_cached()),
            Decision::Local { .. }
        ));
    }
}

impl Cluster {
    /// Ask every live peer how much of this prompt it already holds.
    ///
    /// Asked rather than derived. A node that does not own the model has no tokeniser for it,
    /// so it cannot compute the prompt's block hashes at all - and a shared hashing convention
    /// over raw text would describe a cache neither side actually keys on. Sending the question
    /// puts the answer where the knowledge is, and works whatever the architecture: the peer
    /// tokenises with its own tokeniser and looks in its own cache.
    ///
    /// Peers are asked in parallel and a slow one cannot hold the request: whatever has not
    /// answered by the deadline counts as holding nothing, which only ever costs an
    /// opportunity, never a wrong hand-over.
    pub async fn ask_peers_what_they_hold(
        &self,
        model: &str,
        prompt: &str,
        now_ms: u64,
    ) -> HashMap<NodeId, PrefixAnswer> {
        let mut out = HashMap::new();
        if !self.config.is_clustered() {
            return out;
        }
        let targets: Vec<(NodeId, String)> = {
            // Members before addresses, as everywhere else that needs both. Taken the
            // other way round here, this and a routing decision each held what the other
            // was waiting for, and two requests arriving together stopped the node: one
            // was asking the peers what they held, the other was deciding where to send
            // work, and neither could finish.
            let members = self.members.lock().unwrap_or_else(|e| e.into_inner());
            let urls = self.urls.lock().unwrap_or_else(|e| e.into_inner());
            members
                .alive(now_ms)
                .into_iter()
                .filter(|n| n != &self.config.node_id)
                // Only nodes that hold the model can have cached anything of this prompt.
                .filter(|n| {
                    members
                        .state_of(n)
                        .is_some_and(|s| s.models.iter().any(|m| m == model))
                })
                .filter_map(|n| urls.get(&n).map(|u| (n, u.clone())))
                .collect()
        };
        if targets.is_empty() {
            return out;
        }

        let client = reqwest::Client::new();
        let asks = targets.into_iter().map(|(node, url)| {
            let client = client.clone();
            let model = model.to_string();
            let prompt = prompt.to_string();
            async move {
                let r = super::cluster_auth::send(
                    client
                        .post(format!("{}/api/cluster/prefix", url.trim_end_matches('/')))
                        .timeout(PREFIX_ASK_DEADLINE)
                        .json(&serde_json::json!({ "model": model, "prompt": prompt })),
                )
                .await
                .ok()?;
                Some((node, PrefixAnswer::parse(r.json().await.ok()?)?))
            }
        });
        for answer in futures::future::join_all(asks).await.into_iter().flatten() {
            out.insert(answer.0, answer.1);
        }
        out
    }
}
