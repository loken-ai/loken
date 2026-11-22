//! The shared secret of a cluster, and the proofs it signs.
//!
//! Each kind of cluster traffic has a key of its own.
//! A key is the SHA-256 of its purpose, the cluster name and the secret.
//!
//! | Traffic | Proof | A replay is refused by |
//! |---|---|---|
//! | Announcement | HMAC-SHA256 of the datagram and its time | a time outside the window, or not later than the last one of that node |
//! | Peer HTTP call | HMAC-SHA256 of the method, the path, the forwarded marker, the body digest, the time and a nonce, in [`HEADER`] | a time outside the window, or a nonce seen within it |
//! | Pipeline wire | a challenge and a response each way when the link opens | the fresh challenges of each side |
//!
//! The window is one gossip interval on each side of the receiving node's clock.
//! A node without a secret signs nothing and checks nothing.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

use super::cluster::FORWARDED_HEADER;
use super::model_copy::{BLOB_ROUTE, MANIFEST_ROUTE};

type HmacSha256 = Hmac<Sha256>;

/// The header that carries the proof of a peer HTTP call.
pub const HEADER: &str = "x-loken-cluster-auth";

/// The bytes of a key, a tag, a nonce and a challenge alike: the SHA-256 output size.
const LEN: usize = 32;

/// The routes only nodes call.
/// A request to one of them, or one carrying [`FORWARDED_HEADER`], is a peer call.
pub const PEER_ROUTES: [&str; 7] = [
    "/api/cluster/state",
    "/api/cluster/prefix",
    "/api/cluster/measure",
    "/api/cluster/prefill",
    MANIFEST_ROUTE,
    BLOB_ROUTE,
    "/api/pipeline/tail",
];

/// The keys of one cluster secret and the state that refuses replays.
pub struct ClusterAuth {
    announce: [u8; LEN],
    call: [u8; LEN],
    wire: [u8; LEN],
    /// How far a message time may be from this node's clock, milliseconds.
    window_ms: u64,
    /// The time of the last announcement accepted from each node id.
    announced: Mutex<HashMap<String, u64>>,
    /// The nonces of the calls accepted within the window, with their times.
    nonces: Mutex<HashMap<[u8; LEN], u64>>,
    /// Set once a correctly signed message was refused for its time.
    clock_warned: AtomicBool,
}

impl std::fmt::Debug for ClusterAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterAuth")
            .field("window_ms", &self.window_ms)
            .finish_non_exhaustive()
    }
}

static INSTALLED: OnceLock<Arc<ClusterAuth>> = OnceLock::new();

/// Make `auth` the secret every cluster call of this process signs and checks with.
/// The first call wins.
pub fn install(auth: Arc<ClusterAuth>) {
    let _ = INSTALLED.set(auth);
}

/// The secret this process signs with, when its cluster has one.
pub fn current() -> Option<Arc<ClusterAuth>> {
    INSTALLED.get().cloned()
}

/// Milliseconds since the Unix epoch, the clock every node dates its messages with.
pub fn wall_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn mac(key: &[u8; LEN], parts: &[&[u8]]) -> [u8; LEN] {
    let mut m = <HmacSha256 as Mac>::new_from_slice(key).expect("HMAC takes any key length");
    for p in parts {
        m.update(p);
    }
    m.finalize().into_bytes().into()
}

/// Whether `tag` is the HMAC of `parts` under `key`, compared in constant time.
fn verify(key: &[u8; LEN], parts: &[&[u8]], tag: &[u8]) -> bool {
    let mut m = <HmacSha256 as Mac>::new_from_slice(key).expect("HMAC takes any key length");
    for p in parts {
        m.update(p);
    }
    m.verify_slice(tag).is_ok()
}

fn derive(purpose: &[u8], cluster: &str, secret: &str) -> [u8; LEN] {
    let mut hash = Sha256::new();
    hash.update(purpose);
    for part in [cluster.as_bytes(), secret.as_bytes()] {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part);
    }
    hash.finalize().into()
}

/// What a peer HTTP call carries in [`HEADER`]: `<time>.<nonce hex>.<tag hex>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallProof {
    pub time_ms: u64,
    nonce: [u8; LEN],
    tag: [u8; LEN],
}

impl CallProof {
    /// The proof in a header value, `None` when it is not of that shape.
    pub fn parse(value: &str) -> Option<Self> {
        let mut parts = value.split('.');
        let time_ms = parts.next()?.parse().ok()?;
        let mut nonce = [0u8; LEN];
        hex::decode_to_slice(parts.next()?, &mut nonce).ok()?;
        let mut tag = [0u8; LEN];
        hex::decode_to_slice(parts.next()?, &mut tag).ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            time_ms,
            nonce,
            tag,
        })
    }
}

/// The path and query of `url`, as the receiving router reads them.
fn path_and_query(url: &reqwest::Url) -> String {
    match url.query() {
        Some(q) => format!("{}?{q}", url.path()),
        None => url.path().to_string(),
    }
}

impl ClusterAuth {
    /// The keys of `secret` for the cluster `cluster`.
    /// Messages are accepted within `gossip_interval_ms` of this node's clock.
    pub fn new(cluster: &str, secret: &str, gossip_interval_ms: u64) -> Self {
        Self {
            announce: derive(b"loken cluster announce", cluster, secret),
            call: derive(b"loken cluster call", cluster, secret),
            wire: derive(b"loken cluster wire", cluster, secret),
            window_ms: gossip_interval_ms,
            announced: Mutex::new(HashMap::new()),
            nonces: Mutex::new(HashMap::new()),
            clock_warned: AtomicBool::new(false),
        }
    }

    /// Whether a message dated `time_ms` is within the window of `now_ms`.
    fn fresh(&self, time_ms: u64, now_ms: u64) -> bool {
        time_ms.abs_diff(now_ms) <= self.window_ms
    }

    /// Log once that a correctly signed message came from a clock outside the window.
    fn warn_clock(&self, time_ms: u64, now_ms: u64) {
        if !self.clock_warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "cluster: a signed message is dated {} ms from this clock, past the {} ms window; \
                 check that the clocks of the nodes agree",
                time_ms as i128 - now_ms as i128,
                self.window_ms
            );
        }
    }

    // -- Announcements --------------------------------------------------------------------

    /// `body` followed by a tab, `now_ms`, a tab and the hex tag of both.
    pub fn seal_announcement(&self, mut body: Vec<u8>, now_ms: u64) -> Vec<u8> {
        body.extend_from_slice(format!("\t{now_ms}").as_bytes());
        let tag = mac(&self.announce, &[&body]);
        body.push(b'\t');
        body.extend_from_slice(hex::encode(tag).as_bytes());
        body
    }

    /// The body of a sealed announcement and its time, when the tag matches and the time is
    /// within the window of `now_ms`.
    pub fn open_announcement<'a>(
        &self,
        datagram: &'a [u8],
        now_ms: u64,
    ) -> Option<(&'a [u8], u64)> {
        let tag_at = datagram.iter().rposition(|&b| b == b'\t')?;
        let signed = &datagram[..tag_at];
        let mut tag = [0u8; LEN];
        hex::decode_to_slice(&datagram[tag_at + 1..], &mut tag).ok()?;
        if !verify(&self.announce, &[signed], &tag) {
            return None;
        }
        let time_at = signed.iter().rposition(|&b| b == b'\t')?;
        let time_ms: u64 = std::str::from_utf8(&signed[time_at + 1..])
            .ok()?
            .parse()
            .ok()?;
        if !self.fresh(time_ms, now_ms) {
            self.warn_clock(time_ms, now_ms);
            return None;
        }
        Some((&signed[..time_at], time_ms))
    }

    /// Record an announcement of `node_id` dated `time_ms`.
    /// False when that node already announced at this time or later.
    pub fn accept_announcement(&self, node_id: &str, time_ms: u64) -> bool {
        let mut last = self.announced.lock().unwrap_or_else(|e| e.into_inner());
        match last.get(node_id) {
            Some(&seen) if seen >= time_ms => false,
            _ => {
                last.insert(node_id.to_string(), time_ms);
                true
            }
        }
    }

    // -- Peer HTTP calls ------------------------------------------------------------------

    fn call_tag(
        &self,
        method: &str,
        path: &str,
        forwarded: &str,
        body: &[u8],
        time_ms: u64,
        nonce: &[u8; LEN],
    ) -> HmacSha256 {
        let digest = hex::encode(Sha256::digest(body));
        let mut m =
            <HmacSha256 as Mac>::new_from_slice(&self.call).expect("HMAC takes any key length");
        for part in [
            method.as_bytes(),
            path.as_bytes(),
            forwarded.as_bytes(),
            digest.as_bytes(),
            time_ms.to_string().as_bytes(),
            hex::encode(nonce).as_bytes(),
        ] {
            m.update(part);
            m.update(b"\n");
        }
        m
    }

    /// The value of [`HEADER`] for a call of `method` on `path` with `body`, dated `now_ms`.
    /// `forwarded` is the value of [`FORWARDED_HEADER`] the call carries, empty without one.
    pub fn sign_call(
        &self,
        method: &str,
        path: &str,
        forwarded: &str,
        body: &[u8],
        now_ms: u64,
    ) -> String {
        let nonce: [u8; LEN] = rand::random();
        let tag = self
            .call_tag(method, path, forwarded, body, now_ms, &nonce)
            .finalize()
            .into_bytes();
        format!("{now_ms}.{}.{}", hex::encode(nonce), hex::encode(tag))
    }

    /// Accept a call that carries `proof`, or say why it is refused.
    /// An accepted nonce is refused for the rest of the window.
    pub fn check_call(
        &self,
        proof: &CallProof,
        method: &str,
        path: &str,
        forwarded: &str,
        body: &[u8],
        now_ms: u64,
    ) -> Result<(), &'static str> {
        if !self.fresh(proof.time_ms, now_ms) {
            return Err("dated outside the window");
        }
        let expected = self.call_tag(method, path, forwarded, body, proof.time_ms, &proof.nonce);
        if expected.verify_slice(&proof.tag).is_err() {
            return Err("the signature does not match");
        }
        let mut seen = self.nonces.lock().unwrap_or_else(|e| e.into_inner());
        seen.retain(|_, &mut t| self.fresh(t, now_ms));
        if seen.insert(proof.nonce, proof.time_ms).is_some() {
            return Err("already received");
        }
        Ok(())
    }

    /// Add [`HEADER`] to `req`, signed over what it carries.
    pub fn sign_request(&self, req: &mut reqwest::Request) {
        let body = req.body().and_then(|b| b.as_bytes()).unwrap_or_default();
        let value = self.sign_call(
            req.method().as_str(),
            &path_and_query(req.url()),
            forwarded_of(req.headers()),
            body,
            wall_ms(),
        );
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&value) {
            req.headers_mut().insert(HEADER, v);
        }
    }

    /// [`Self::sign_request`] for a blocking request.
    pub fn sign_blocking(&self, req: &mut reqwest::blocking::Request) {
        let body = req.body().and_then(|b| b.as_bytes()).unwrap_or_default();
        let value = self.sign_call(
            req.method().as_str(),
            &path_and_query(req.url()),
            forwarded_of(req.headers()),
            body,
            wall_ms(),
        );
        if let Ok(v) = reqwest::header::HeaderValue::from_str(&value) {
            req.headers_mut().insert(HEADER, v);
        }
    }

    // -- Pipeline wire --------------------------------------------------------------------

    /// Bound the reads of a handshake on `stream` to one window.
    fn bound(&self, stream: &TcpStream) -> io::Result<()> {
        let limit = Some(Duration::from_millis(self.window_ms)).filter(|d| !d.is_zero());
        stream.set_read_timeout(limit)
    }

    /// Prove the secret to the node accepting `stream`, and check its proof.
    ///
    /// | Step | Bytes |
    /// |---|---|
    /// | to the acceptor | the challenge of this side |
    /// | from the acceptor | its challenge, then the tag of `server` and both challenges |
    /// | to the acceptor | the tag of `client` and both challenges |
    pub fn open_wire(&self, stream: &mut TcpStream) -> io::Result<()> {
        self.bound(stream)?;
        let mine: [u8; LEN] = rand::random();
        stream.write_all(&mine)?;
        let mut answer = [0u8; 2 * LEN];
        stream.read_exact(&mut answer)?;
        let (theirs, tag) = answer.split_at(LEN);
        if !verify(&self.wire, &[b"server", &mine, theirs], tag) {
            return Err(refused("the peer does not hold the cluster secret"));
        }
        stream.write_all(&mac(&self.wire, &[b"client", &mine, theirs]))?;
        stream.flush()?;
        stream.set_read_timeout(None)
    }

    /// Check the proof of the node that opened `stream`, and prove the secret to it.
    pub fn answer_wire(&self, stream: &mut TcpStream) -> io::Result<()> {
        self.bound(stream)?;
        let mut theirs = [0u8; LEN];
        stream.read_exact(&mut theirs)?;
        let mine: [u8; LEN] = rand::random();
        let mut answer = mine.to_vec();
        answer.extend_from_slice(&mac(&self.wire, &[b"server", &theirs, &mine]));
        stream.write_all(&answer)?;
        stream.flush()?;
        let mut tag = [0u8; LEN];
        stream.read_exact(&mut tag)?;
        if !verify(&self.wire, &[b"client", &theirs, &mine], &tag) {
            return Err(refused("the peer does not hold the cluster secret"));
        }
        stream.set_read_timeout(None)
    }
}

fn refused(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, why)
}

fn forwarded_of(headers: &reqwest::header::HeaderMap) -> &str {
    headers
        .get(FORWARDED_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
}

/// Send `builder`, signed when this process has a cluster secret.
pub async fn send(builder: reqwest::RequestBuilder) -> reqwest::Result<reqwest::Response> {
    let auth = current();
    send_with(builder, auth.as_deref()).await
}

/// Send `builder`, signed with `auth` when there is one.
pub async fn send_with(
    builder: reqwest::RequestBuilder,
    auth: Option<&ClusterAuth>,
) -> reqwest::Result<reqwest::Response> {
    let (client, request) = builder.build_split();
    let mut request = request?;
    if let Some(auth) = auth {
        auth.sign_request(&mut request);
    }
    client.execute(request).await
}

/// [`send`] for a blocking request.
pub fn send_blocking(
    builder: reqwest::blocking::RequestBuilder,
) -> reqwest::Result<reqwest::blocking::Response> {
    let (client, request) = builder.build_split();
    let mut request = request?;
    if let Some(auth) = current() {
        auth.sign_blocking(&mut request);
    }
    client.execute(request)
}

/// Open a wire link to `addr`, authenticated when this process has a cluster secret.
pub fn connect_wire(addr: std::net::SocketAddr) -> io::Result<TcpStream> {
    let mut stream = TcpStream::connect(addr)?;
    if let Some(auth) = current() {
        auth.open_wire(&mut stream)?;
    }
    Ok(stream)
}

/// The next connection on `listener` whose peer holds the secret of `auth`.
/// Without a secret, the next connection.
/// A connection that fails the handshake is closed and the next one is awaited.
pub fn accept_peer(listener: &TcpListener, auth: Option<&ClusterAuth>) -> io::Result<TcpStream> {
    loop {
        let (mut stream, from) = listener.accept()?;
        let Some(auth) = auth else {
            return Ok(stream);
        };
        match auth.answer_wire(&mut stream) {
            Ok(()) => return Ok(stream),
            Err(e) => tracing::warn!("cluster wire: {from} refused: {e}"),
        }
    }
}

/// Whether a request on `path` with `headers` is traffic between nodes.
pub fn is_peer_call(path: &str, headers: &axum::http::HeaderMap) -> bool {
    headers.contains_key(FORWARDED_HEADER)
        || PEER_ROUTES.iter().any(|route| {
            path.strip_prefix(route)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })
}

/// The state of the layer that checks peer calls.
#[derive(Clone)]
struct PeerGuard {
    auth: Arc<ClusterAuth>,
    /// The most bytes a peer call's body may hold.
    body_limit: usize,
}

/// `router` refusing every unsigned peer call when `auth` is set, unchanged otherwise.
/// A body of a peer call is read whole, up to `body_limit` bytes, to check its digest.
pub fn guard<S>(
    router: axum::Router<S>,
    auth: Option<Arc<ClusterAuth>>,
    body_limit: usize,
) -> axum::Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    match auth {
        None => router,
        Some(auth) => router.layer(axum::middleware::from_fn_with_state(
            PeerGuard { auth, body_limit },
            check_peer_call,
        )),
    }
}

async fn check_peer_call(
    axum::extract::State(guard): axum::extract::State<PeerGuard>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if !is_peer_call(request.uri().path(), request.headers()) {
        return next.run(request).await;
    }
    let refuse = |why: &str| {
        tracing::debug!("cluster: call refused: {why}");
        (
            axum::http::StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({ "error": format!("cluster call refused: {why}") })),
        )
            .into_response()
    };
    let now = wall_ms();
    let Some(proof) = request
        .headers()
        .get(HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(CallProof::parse)
    else {
        return refuse("no cluster signature");
    };
    if !guard.auth.fresh(proof.time_ms, now) {
        guard.auth.warn_clock(proof.time_ms, now);
        return refuse("dated outside the window");
    }
    let (parts, body) = request.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, guard.body_limit).await else {
        return axum::http::StatusCode::PAYLOAD_TOO_LARGE.into_response();
    };
    let path = parts
        .uri
        .path_and_query()
        .map_or_else(|| parts.uri.path().to_string(), |p| p.as_str().to_string());
    let forwarded = parts
        .headers
        .get(FORWARDED_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if let Err(why) =
        guard
            .auth
            .check_call(&proof, parts.method.as_str(), &path, forwarded, &bytes, now)
    {
        return refuse(why);
    }
    next.run(axum::extract::Request::from_parts(
        parts,
        axum::body::Body::from(bytes),
    ))
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auth(secret: &str) -> ClusterAuth {
        ClusterAuth::new("prod", secret, 1000)
    }

    #[test]
    fn each_purpose_has_its_own_key() {
        let a = auth("s");
        assert_ne!(a.announce, a.call);
        assert_ne!(a.call, a.wire);
        assert_ne!(a.announce, a.wire);
        assert_ne!(a.call, ClusterAuth::new("dev", "s", 1000).call);
        assert_ne!(a.call, auth("t").call);
    }

    #[test]
    fn the_secret_is_not_in_the_debug_form() {
        assert!(!format!("{:?}", auth("hunter2")).contains("hunter2"));
    }

    #[test]
    fn a_signed_call_is_accepted_once() {
        let a = auth("s");
        let now = wall_ms();
        let value = a.sign_call("POST", "/api/cluster/prefix", "", b"{}", now);
        let proof = CallProof::parse(&value).unwrap();
        assert_eq!(
            a.check_call(&proof, "POST", "/api/cluster/prefix", "", b"{}", now),
            Ok(())
        );
        assert_eq!(
            a.check_call(&proof, "POST", "/api/cluster/prefix", "", b"{}", now),
            Err("already received")
        );
    }

    #[test]
    fn a_call_changed_on_the_way_is_refused() {
        let a = auth("s");
        let now = wall_ms();
        let value = a.sign_call("POST", "/api/generate", "1", b"{\"a\":1}", now);
        let proof = CallProof::parse(&value).unwrap();
        for (method, path, forwarded, body) in [
            ("GET", "/api/generate", "1", &b"{\"a\":1}"[..]),
            ("POST", "/api/chat", "1", &b"{\"a\":1}"[..]),
            ("POST", "/api/generate", "batch", &b"{\"a\":1}"[..]),
            ("POST", "/api/generate", "1", &b"{\"a\":2}"[..]),
        ] {
            assert_eq!(
                a.check_call(&proof, method, path, forwarded, body, now),
                Err("the signature does not match"),
                "{method} {path} {forwarded}"
            );
        }
        let other = auth("t");
        assert_eq!(
            other.check_call(&proof, "POST", "/api/generate", "1", b"{\"a\":1}", now),
            Err("the signature does not match")
        );
    }

    #[test]
    fn a_call_outside_the_window_is_refused() {
        let a = auth("s");
        let now = wall_ms();
        let old = a.sign_call("GET", "/api/cluster/state", "", b"", now - 1001);
        let proof = CallProof::parse(&old).unwrap();
        assert_eq!(
            a.check_call(&proof, "GET", "/api/cluster/state", "", b"", now),
            Err("dated outside the window")
        );
    }

    #[test]
    fn only_a_proof_of_the_right_shape_parses() {
        let a = auth("s");
        let good = a.sign_call("GET", "/", "", b"", 5);
        assert!(CallProof::parse(&good).is_some());
        for bad in [
            "",
            "5",
            "5.ab.cd",
            &format!("{good}.x"),
            &format!("x{good}"),
        ] {
            assert!(CallProof::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn peer_routes_and_forwarded_requests_are_peer_calls() {
        let none = axum::http::HeaderMap::new();
        assert!(is_peer_call("/api/cluster/state", &none));
        assert!(is_peer_call("/api/cluster/blobs/sha256:00", &none));
        assert!(is_peer_call("/api/pipeline/tail", &none));
        assert!(!is_peer_call("/api/cluster/peers", &none));
        assert!(!is_peer_call("/api/cluster/statex", &none));
        assert!(!is_peer_call("/api/generate", &none));
        let mut forwarded = axum::http::HeaderMap::new();
        forwarded.insert(FORWARDED_HEADER, "1".parse().unwrap());
        assert!(is_peer_call("/api/generate", &forwarded));
    }

    /// Every route of the router under `/api/cluster` or `/api/pipeline` is a peer route,
    /// except the peer view an operator reads.
    #[test]
    fn every_route_between_nodes_is_guarded() {
        let source = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/api/handlers/mod.rs"),
        )
        .unwrap();
        let none = axum::http::HeaderMap::new();
        let mut found = 0;
        for prefix in ["\"/api/cluster/", "\"/api/pipeline/"] {
            for (at, _) in source.match_indices(prefix) {
                let rest = &source[at + 1..];
                let route = &rest[..rest.find('"').unwrap()];
                if route == "/api/cluster/peers" {
                    continue;
                }
                found += 1;
                assert!(is_peer_call(route, &none), "{route} is not guarded");
            }
        }
        assert!(found >= 5, "found only {found} routes");
    }

    /// A forwarded request needs the signature, a client's own request does not, and a
    /// signed request sent twice is refused the second time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_forwarded_request_is_served_only_when_signed() {
        let echo = |body: axum::body::Bytes| async move { body };
        let app = guard(
            axum::Router::new().route("/api/generate", axum::routing::post(echo)),
            Some(Arc::new(auth("s"))),
            1 << 20,
        );
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/generate", port.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(port, app).await.unwrap() });
        let client = reqwest::Client::new();
        let post = || client.post(&url).body("{\"prompt\":\"hi\"}");

        let own = post().send().await.unwrap();
        assert_eq!(own.status(), reqwest::StatusCode::OK);
        let unsigned = post().header(FORWARDED_HEADER, "1").send().await.unwrap();
        assert_eq!(unsigned.status(), reqwest::StatusCode::UNAUTHORIZED);
        let wrong = send_with(post().header(FORWARDED_HEADER, "1"), Some(&auth("t")))
            .await
            .unwrap();
        assert_eq!(wrong.status(), reqwest::StatusCode::UNAUTHORIZED);

        let (_, signed) = post().header(FORWARDED_HEADER, "1").build_split();
        let mut signed = signed.unwrap();
        auth("s").sign_request(&mut signed);
        let replay = signed.try_clone().unwrap();
        let first = client.execute(signed).await.unwrap();
        assert_eq!(first.status(), reqwest::StatusCode::OK);
        assert_eq!(first.text().await.unwrap(), "{\"prompt\":\"hi\"}");
        let again = client.execute(replay).await.unwrap();
        assert_eq!(again.status(), reqwest::StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn the_wire_opens_between_nodes_that_share_the_secret() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            auth("s").answer_wire(&mut s).map(|_| s)
        });
        let mut client = TcpStream::connect(addr).unwrap();
        auth("s").open_wire(&mut client).unwrap();
        let mut accepted = server.join().unwrap().unwrap();
        client.write_all(b"frame").unwrap();
        let mut got = [0u8; 5];
        accepted.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"frame");
    }

    #[test]
    fn the_wire_refuses_a_wrong_secret_on_both_ends() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            auth("s").answer_wire(&mut s)
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let opened = auth("wrong").open_wire(&mut client);
        assert_eq!(opened.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
        drop(client);
        assert!(server.join().unwrap().is_err());
    }

    /// A connection without the secret is closed, and the node that holds it is served next.
    #[test]
    fn a_segment_waits_for_a_node_that_holds_the_secret() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut s = accept_peer(&listener, Some(&auth("s"))).unwrap();
            let mut got = [0u8; 4];
            s.read_exact(&mut got).unwrap();
            got
        });
        // A node without the secret sends a frame at once.
        let mut stranger = TcpStream::connect(addr).unwrap();
        stranger.write_all(&[0u8; 2 * LEN]).unwrap();
        let mut answer = Vec::new();
        let _ = stranger.read_to_end(&mut answer);
        let mut wrong = TcpStream::connect(addr).unwrap();
        assert!(auth("t").open_wire(&mut wrong).is_err());
        drop(wrong);
        let mut right = TcpStream::connect(addr).unwrap();
        auth("s").open_wire(&mut right).unwrap();
        right.write_all(b"ok!!").unwrap();
        assert_eq!(&server.join().unwrap(), b"ok!!");
    }

    /// A call signed by lokpit for fixed inputs is accepted.
    /// lokpit checks the same header in its own tests.
    #[test]
    fn the_call_vector_lokpit_signs_is_accepted() {
        let header = "1700000000000.000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f.66496041b8a8326f5ff9cd7a727987f78561b61ffdc17f5c7c09014a639809ab";
        let proof = CallProof::parse(header).expect("the header parses");
        let auth = ClusterAuth::new("prod", "s3cret", 1000);
        auth.check_call(
            &proof,
            "GET",
            "/api/cluster/state?x=1",
            "",
            b"",
            1_700_000_000_000,
        )
        .expect("loken accepts the call");
    }
}
