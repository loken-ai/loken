//! The shared secret of a cluster, and the proofs it signs.
//!
//! Each kind of cluster traffic has a key of its own.
//! A key is the SHA-256 of its purpose, the cluster name and the secret.
//!
//! | Traffic | Proof | A replay is refused by |
//! |---|---|---|
//! | Announcement | HMAC-SHA256 of the datagram and its time | a time outside the window, or not later than the last one of that node |
//! | Peer HTTP call | the encrypted link, then HMAC-SHA256 of the method, the path, the forwarded marker, the body digest, the time and a nonce, in [`HEADER`] | a time outside the window, or a nonce seen within it |
//! | Pipeline wire | the encrypted link | the fresh ephemeral keys of each side |
//!
//! The window is one gossip interval on each side of the receiving node's clock.
//! A node without a secret signs nothing, checks nothing and encrypts nothing.
//! [`super::cluster_link`] opens the encrypted links.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

use super::cluster::FORWARDED_HEADER;
use super::cluster_link::{self, Purpose, SealedPeer, WireStream};
use super::model_copy::{BLOB_ROUTE, MANIFEST_ROUTE};

type HmacSha256 = Hmac<Sha256>;

/// The header that carries the proof of a peer HTTP call.
pub const HEADER: &str = "x-loken-cluster-auth";

/// The bytes of a key, a tag and a nonce alike: the SHA-256 output size.
const LEN: usize = 32;

/// The route a node asks a peer to reach it on.
pub const REACH_ROUTE: &str = "/api/cluster/reach";

/// The routes only nodes call.
/// A request to one of them, or one carrying [`FORWARDED_HEADER`], is a peer call.
pub const PEER_ROUTES: [&str; 8] = [
    "/api/cluster/state",
    REACH_ROUTE,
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
    /// The pre-shared key of the encrypted links.
    link: [u8; LEN],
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
            link: derive(b"loken cluster link", cluster, secret),
            window_ms: gossip_interval_ms,
            announced: Mutex::new(HashMap::new()),
            nonces: Mutex::new(HashMap::new()),
            clock_warned: AtomicBool::new(false),
        }
    }

    /// The pre-shared key of the encrypted links.
    pub fn link_key(&self) -> &[u8; LEN] {
        &self.link
    }

    /// How far a message time may be from this node's clock.
    /// It also bounds a handshake.
    pub fn window(&self) -> Duration {
        Duration::from_millis(self.window_ms)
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
}

fn forwarded_of(headers: &reqwest::header::HeaderMap) -> &str {
    headers
        .get(FORWARDED_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
}

/// Why a call to a peer failed.
#[derive(Debug)]
pub enum SendError {
    /// The HTTP request failed.
    Request(reqwest::Error),
    /// The encrypted link failed.
    Link(io::Error),
    /// The membership detector marked the peer dead during the call.
    Gone(io::Error),
}

impl std::fmt::Display for SendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SendError::Request(e) => e.fmt(f),
            SendError::Link(e) => write!(f, "encrypted cluster link: {e}"),
            SendError::Gone(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SendError {}

impl From<reqwest::Error> for SendError {
    fn from(e: reqwest::Error) -> Self {
        SendError::Request(e)
    }
}

/// Send `builder`, signed and encrypted when this process has a cluster secret.
pub async fn send(builder: reqwest::RequestBuilder) -> Result<reqwest::Response, SendError> {
    let auth = current();
    send_with(builder, auth.as_deref()).await
}

/// Send `builder`, signed and encrypted with `auth` when there is one.
/// The call and its answer's body end once the membership detector marks the peer dead.
pub async fn send_with(
    builder: reqwest::RequestBuilder,
    auth: Option<&ClusterAuth>,
) -> Result<reqwest::Response, SendError> {
    send_watching(builder, auth, super::peer_watch::until_gone).await
}

/// [`send_with`], the call and its answer's body ending once what `watch` gives for the URL
/// of the call resolves.
pub async fn send_watching(
    builder: reqwest::RequestBuilder,
    auth: Option<&ClusterAuth>,
    watch: impl FnOnce(&str) -> Option<super::peer_watch::Gone>,
) -> Result<reqwest::Response, SendError> {
    let (client, request) = builder.build_split();
    let mut request = request?;
    let url = request.url().to_string();
    let gone = watch(&url);
    let exchange = async {
        let Some(auth) = auth else {
            return Ok(client.execute(request).await?);
        };
        auth.sign_request(&mut request);
        cluster_link::execute(auth, request)
            .await
            .map_err(SendError::Link)
    };
    let Some(mut gone) = gone else {
        return exchange.await;
    };
    let answer = tokio::select! {
        answer = exchange => answer?,
        () = &mut gone => return Err(SendError::Gone(super::peer_watch::gone_error(&url))),
    };
    Ok(super::peer_watch::watch_body(answer, gone))
}

/// [`send`] for a caller on a blocking thread.
/// The call runs on the runtime of the cluster links.
/// It and its answer's body end once the membership detector marks the peer dead.
pub fn send_blocking(
    builder: reqwest::RequestBuilder,
) -> Result<reqwest::blocking::Response, SendError> {
    blocking_answer(send(builder))
}

/// The answer of `call`, run on the runtime of the cluster links, for a blocking reader.
/// A task on that runtime reads the body and hands each chunk to the reader.
pub fn blocking_answer(
    call: impl Future<Output = Result<reqwest::Response, SendError>> + Send + 'static,
) -> Result<reqwest::blocking::Response, SendError> {
    use futures::StreamExt;
    let answer = futures::executor::block_on(cluster_link::runtime().spawn(call))
        .map_err(|e| SendError::Link(io::Error::other(e)))??;
    let answer: axum::http::Response<reqwest::Body> = answer.into();
    let (parts, body) = answer.into_parts();
    let mut chunks = reqwest::Response::from(axum::http::Response::new(body)).bytes_stream();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, reqwest::Error>>(1);
    cluster_link::runtime().spawn(async move {
        while let Some(chunk) = chunks.next().await {
            let failed = chunk.is_err();
            if tx.send(chunk).await.is_err() || failed {
                return;
            }
        }
    });
    let read = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|chunk| (chunk, rx))
    });
    let answer = axum::http::Response::from_parts(parts, reqwest::Body::wrap_stream(read));
    Ok(reqwest::blocking::Response::from(answer))
}

/// Open a wire link to `addr`, encrypted when this process has a cluster secret.
pub fn connect_wire(addr: std::net::SocketAddr) -> io::Result<WireStream> {
    connect_wire_with(addr, current().as_deref())
}

/// Open a wire link to `addr`, encrypted with `auth` when there is one.
pub fn connect_wire_with(
    addr: std::net::SocketAddr,
    auth: Option<&ClusterAuth>,
) -> io::Result<WireStream> {
    let mut stream = TcpStream::connect(addr)?;
    let Some(auth) = auth else {
        return Ok(WireStream::plain(stream));
    };
    let transport = cluster_link::open(&mut stream, Purpose::Wire, &auth.link, auth.window())?;
    Ok(WireStream::sealed(stream, transport))
}

/// The next connection on `listener` whose peer holds the secret of `auth`, encrypted.
/// Without a secret, the next connection, in clear.
/// A connection that fails the handshake is closed and the next one is awaited.
pub fn accept_peer(listener: &TcpListener, auth: Option<&ClusterAuth>) -> io::Result<WireStream> {
    accept_peer_within(listener, auth, None)
}

/// [`accept_peer`], ending with `TimedOut` once `wait` passes without a peer.
/// `None` waits without end.
pub fn accept_peer_within(
    listener: &TcpListener,
    auth: Option<&ClusterAuth>,
    wait: Option<Duration>,
) -> io::Result<WireStream> {
    let deadline = wait.map(|w| std::time::Instant::now() + w);
    loop {
        let left = deadline.map(|d| d.saturating_duration_since(std::time::Instant::now()));
        let (mut stream, from) = accept_within(listener, left)?;
        let Some(auth) = auth else {
            return Ok(WireStream::plain(stream));
        };
        let opened = cluster_link::answer(
            &mut stream,
            &[Purpose::Wire],
            &auth.link,
            auth.window(),
            false,
        );
        match opened {
            Ok((_, transport)) => return Ok(WireStream::sealed(stream, transport)),
            Err(e) => tracing::warn!("cluster wire: {from} refused: {e}"),
        }
    }
}

/// The next connection on `listener`, or `TimedOut` once `wait` passes without one.
/// `None` waits without end.
///
/// A thread waits in `accept`.
/// When the time is up, a connection of this function to the listener ends that wait.
fn accept_within(
    listener: &TcpListener,
    wait: Option<Duration>,
) -> io::Result<(TcpStream, std::net::SocketAddr)> {
    let Some(wait) = wait else {
        return listener.accept();
    };
    let own = listener.local_addr()?;
    let waker = match own.ip() {
        std::net::IpAddr::V4(ip) if ip.is_unspecified() => {
            std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, own.port()))
        }
        std::net::IpAddr::V6(ip) if ip.is_unspecified() => {
            std::net::SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, own.port()))
        }
        _ => own,
    };
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _ = tx.send(listener.accept());
        });
        match rx.recv_timeout(wait) {
            Ok(accepted) => accepted,
            Err(_) => {
                let _ = TcpStream::connect(waker);
                Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "no peer connected within the window",
                ))
            }
        }
    })
}

/// Whether a request on `path` with `headers` is traffic between nodes.
pub fn is_peer_call(path: &str, headers: &axum::http::HeaderMap) -> bool {
    headers.contains_key(FORWARDED_HEADER)
        || PEER_ROUTES.iter().any(|route| {
            path.strip_prefix(route)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })
}

/// Set once a peer call in clear was refused, so the next ones log at debug level.
static IN_CLEAR_WARNED: AtomicBool = AtomicBool::new(false);

/// The state of the layer that checks peer calls.
#[derive(Clone)]
struct PeerGuard {
    auth: Arc<ClusterAuth>,
    /// The most bytes a peer call's body may hold.
    body_limit: usize,
}

/// `router` refusing, when `auth` is set, every peer call that did not arrive on an encrypted
/// link or carries no valid signature.
/// Without `auth`, `router` unchanged.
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
    if request.extensions().get::<SealedPeer>().is_none() {
        let why = "sent in clear: this node takes cluster calls only on the encrypted cluster \
                   link, so the calling node runs a version without it and must be upgraded";
        if !IN_CLEAR_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!("cluster: a peer call was refused: {why}");
        }
        tracing::debug!("cluster: call refused: {why}");
        return (
            axum::http::StatusCode::UPGRADE_REQUIRED,
            axum::Json(serde_json::json!({ "error": format!("cluster call refused: {why}") })),
        )
            .into_response();
    }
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
        assert_ne!(a.call, a.link);
        assert_ne!(a.announce, a.link);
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

    /// On the encrypted link, a forwarded request needs the signature, a client's own request
    /// does not, and a signed request sent twice is refused the second time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_forwarded_request_is_served_only_when_signed() {
        let echo = |body: axum::body::Bytes| async move { body };
        let secret = Arc::new(auth("s"));
        let app = guard(
            axum::Router::new().route("/api/generate", axum::routing::post(echo)),
            Some(secret.clone()),
            1 << 20,
        );
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/generate", port.local_addr().unwrap());
        let server = Arc::new(cluster_link::LinkServer {
            router: app.clone(),
            auth: secret.clone(),
            cluster: None,
        });
        let listener = cluster_link::ClusterListener::new(port, server).unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        let post = || client.post(&url).body("{\"prompt\":\"hi\"}");

        let own = post().send().await.unwrap();
        assert_eq!(own.status(), reqwest::StatusCode::OK);
        let (_, unsigned) = post().header(FORWARDED_HEADER, "1").build_split();
        let unsigned = cluster_link::execute(&secret, unsigned.unwrap())
            .await
            .unwrap();
        assert_eq!(unsigned.status(), reqwest::StatusCode::UNAUTHORIZED);

        let (_, signed) = post().header(FORWARDED_HEADER, "1").build_split();
        let mut signed = signed.unwrap();
        secret.sign_request(&mut signed);
        let replay = signed.try_clone().unwrap();
        let first = cluster_link::execute(&secret, signed).await.unwrap();
        assert_eq!(first.status(), reqwest::StatusCode::OK);
        assert_eq!(first.text().await.unwrap(), "{\"prompt\":\"hi\"}");
        let again = cluster_link::execute(&secret, replay).await.unwrap();
        assert_eq!(again.status(), reqwest::StatusCode::UNAUTHORIZED);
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
