//! The encrypted link between the nodes of a cluster that has a secret.
//!
//! Every peer call, pipeline wire and tunnel runs over a link that [`super::cluster_noise`]
//! opens and protects.
//! The key of the link is derived from the cluster secret, see [`super::cluster_auth`].
//!
//! A link starts with [`MAGIC`] and 1 byte of [`Purpose`], then the 2 handshake messages.
//!
//! | Purpose | Opened by | On | Carries |
//! |---|---|---|---|
//! | call | the calling node | the HTTP port of the peer | HTTP/2 requests of this node |
//! | wire | the head or a segment | the wire port of the next segment | pipeline frames |
//! | tunnel | a node the peer cannot reach | the HTTP port of the peer | HTTP/2 requests of the peer |
//!
//! The HTTP port tells a link from a plain HTTP request by its first bytes.
//! A plain request goes on to the router as before.
//! A request that arrives on a link carries [`SealedPeer`], and only such a request passes as a
//! peer call.
//!
//! A tunnel is opened by the node that the peer cannot reach.
//! The peer then sends its calls to that node over the tunnel, by the authority of the
//! endpoint that node announced.

use std::collections::HashMap;
use std::future::Future;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame, Incoming, SizeHint};
use hyper::client::conn::http2::SendRequest;
use hyper_util::rt::{TokioExecutor, TokioIo};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, DuplexStream, ReadBuf};

use super::cluster::Cluster;
use super::cluster_auth::ClusterAuth;
use super::cluster_noise::{
    self, refused, CipherState, Initiator, Transport, FIRST_LEN, HANDSHAKE_LEN, KEY_LEN,
    MAX_MESSAGE, MAX_PLAINTEXT,
};

/// The first bytes of a link, a version included.
pub const MAGIC: [u8; 8] = *b"LOKENLK1";

/// What a link carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Call,
    Wire,
    Tunnel,
}

impl Purpose {
    fn byte(self) -> u8 {
        match self {
            Purpose::Call => b'c',
            Purpose::Wire => b'w',
            Purpose::Tunnel => b't',
        }
    }

    fn of(byte: u8) -> Option<Self> {
        [Purpose::Call, Purpose::Wire, Purpose::Tunnel]
            .into_iter()
            .find(|p| p.byte() == byte)
    }
}

/// The bytes a link opens with, and the prologue its handshake binds.
fn prologue(purpose: Purpose) -> [u8; 9] {
    let mut p = [0u8; 9];
    p[..8].copy_from_slice(&MAGIC);
    p[8] = purpose.byte();
    p
}

/// Marks a request that arrived on an encrypted link.
#[derive(Debug, Clone, Copy)]
pub struct SealedPeer;

/// The message of a peer that speaks no encrypted link.
const IN_CLEAR: &str =
    "a peer opened the link in clear: it runs a version without the encrypted cluster link";

/// The message of a peer that closed the link during its handshake.
const CLOSED: &str = "the peer closed the link during the handshake: \
    it runs a version without the encrypted cluster link, or holds another cluster secret";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn invalid(why: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why.to_string())
}

/// Bound the reads of a handshake on `stream` to `window`.
/// A zero window leaves them unbounded.
fn bound(stream: &TcpStream, window: Duration) -> io::Result<()> {
    stream.set_read_timeout(Some(window).filter(|d| !d.is_zero()))
}

/// The error of a read that failed during a handshake, with what it means for the peer.
fn handshake_error(e: io::Error) -> io::Error {
    match e.kind() {
        io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset => refused(CLOSED),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
            refused("the peer did not complete the handshake within one gossip interval")
        }
        _ => e,
    }
}

// -- Handshake on a blocking stream -----------------------------------------------------------

/// Open a link of `purpose` on `stream`, as the side that connected.
pub fn open(
    stream: &mut TcpStream,
    purpose: Purpose,
    key: &[u8; KEY_LEN],
    window: Duration,
) -> io::Result<Transport> {
    bound(stream, window)?;
    let (initiator, first) = Initiator::start(
        key,
        &prologue(purpose),
        crate::distributed::cluster_auth::wall_ms(),
    )?;
    let mut hello = prologue(purpose).to_vec();
    cluster_noise::write_message(&mut hello, &first)?;
    stream.write_all(&hello)?;
    stream.flush()?;
    let len = match cluster_noise::read_length(stream) {
        Ok(Some(len)) => len,
        Ok(None) => return Err(refused(CLOSED)),
        Err(e) => return Err(handshake_error(e)),
    };
    if &len == b"HT" {
        return Err(refused(
            "the peer answered in clear HTTP: it runs a version without the encrypted \
             cluster link, or has no cluster secret",
        ));
    }
    let n = u16::from_be_bytes(len) as usize;
    if n == 0 {
        return Err(refused(
            "the peer refused the link: it holds another cluster secret",
        ));
    }
    if n != HANDSHAKE_LEN {
        return Err(refused(
            "the peer does not speak this encrypted cluster link: it runs another version",
        ));
    }
    let mut second = [0u8; HANDSHAKE_LEN];
    stream.read_exact(&mut second).map_err(handshake_error)?;
    let transport = initiator.finish(&second)?;
    stream.set_read_timeout(None)?;
    Ok(transport)
}

/// Answer a link opened on `stream` with one of the `accepted` purposes.
/// `magic_read` says the first [`MAGIC`] bytes were already read.
/// A peer that does not hold `key` gets an empty message and the error.
pub fn answer(
    stream: &mut TcpStream,
    accepted: &[Purpose],
    key: &[u8; KEY_LEN],
    window: Duration,
    magic_read: bool,
) -> io::Result<(Purpose, Transport)> {
    bound(stream, window)?;
    if !magic_read {
        let mut magic = [0u8; MAGIC.len()];
        stream.read_exact(&mut magic).map_err(handshake_error)?;
        if magic != MAGIC {
            return Err(refused(IN_CLEAR));
        }
    }
    let mut byte = [0u8; 1];
    stream.read_exact(&mut byte).map_err(handshake_error)?;
    let purpose = Purpose::of(byte[0])
        .filter(|p| accepted.contains(p))
        .ok_or_else(|| refused("a peer opened a link of another purpose"))?;
    let len = cluster_noise::read_length(stream)
        .map_err(handshake_error)?
        .ok_or_else(|| refused(CLOSED))?;
    if u16::from_be_bytes(len) as usize != FIRST_LEN {
        return Err(refused(
            "a peer does not speak this encrypted cluster link: it runs another version",
        ));
    }
    let mut first = [0u8; FIRST_LEN];
    stream.read_exact(&mut first).map_err(handshake_error)?;
    let answered = cluster_noise::respond(key, &prologue(purpose), &first).and_then(
        |(transport, second, time_ms)| {
            fresh_first_message(&first, time_ms, window)?;
            Ok((transport, second))
        },
    );
    match answered {
        Ok((transport, second)) => {
            cluster_noise::write_message(stream, &second)?;
            stream.flush()?;
            stream.set_read_timeout(None)?;
            Ok((purpose, transport))
        }
        Err(e) => {
            let _ = stream.write_all(&[0, 0]);
            Err(e)
        }
    }
}

/// Refuses message 1 `first`, dated `time_ms`, when it is dated more than `window` from this
/// node's clock, or when its ephemeral key opened a handshake within the window.
/// A recorded message 1 thus opens no link a second time.
/// A zero window checks nothing.
fn fresh_first_message(first: &[u8], time_ms: u64, window: Duration) -> io::Result<()> {
    static SEEN: Mutex<Option<HashMap<[u8; 32], u64>>> = Mutex::new(None);
    let window_ms = window.as_millis() as u64;
    if window_ms == 0 {
        return Ok(());
    }
    let now = crate::distributed::cluster_auth::wall_ms();
    if now.abs_diff(time_ms) > window_ms {
        return Err(refused(
            "a peer sent a handshake dated outside one gossip interval: its clock is off, \
             or the handshake was recorded",
        ));
    }
    let ephemeral = cluster_noise::first_ephemeral(first)
        .ok_or_else(|| refused("the first handshake message is short"))?;
    let mut seen = lock(&SEEN);
    let seen = seen.get_or_insert_with(HashMap::new);
    seen.retain(|_, at| now.abs_diff(*at) <= window_ms);
    if seen.insert(ephemeral, now).is_some() {
        return Err(refused("a peer replayed a handshake"));
    }
    Ok(())
}

// -- A blocking stream for the pipeline wire --------------------------------------------------

/// A wire connection, encrypted when the cluster has a secret.
///
/// A clone shares the socket and the state of each direction.
/// One clone reads and another writes, as with a `TcpStream`.
pub struct WireStream {
    tcp: TcpStream,
    sealed: Option<Arc<Halves>>,
}

struct Halves {
    send: Mutex<Sending>,
    recv: Mutex<Receiving>,
}

struct Sending {
    cipher: CipherState,
    /// The last message written, reused.
    frame: Vec<u8>,
}

struct Receiving {
    cipher: CipherState,
    /// The last message read, opened in place.
    buf: Vec<u8>,
    /// The plaintext of `buf` not read yet is `at..end`.
    at: usize,
    end: usize,
}

impl WireStream {
    /// A connection that carries frames in clear.
    pub fn plain(tcp: TcpStream) -> Self {
        Self { tcp, sealed: None }
    }

    /// A connection that carries frames over the open link `transport`.
    pub fn sealed(tcp: TcpStream, transport: Transport) -> Self {
        let Transport { send, recv } = transport;
        Self {
            tcp,
            sealed: Some(Arc::new(Halves {
                send: Mutex::new(Sending {
                    cipher: send,
                    frame: Vec::new(),
                }),
                recv: Mutex::new(Receiving {
                    cipher: recv,
                    buf: Vec::new(),
                    at: 0,
                    end: 0,
                }),
            })),
        }
    }

    pub fn is_sealed(&self) -> bool {
        self.sealed.is_some()
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            tcp: self.tcp.try_clone()?,
            sealed: self.sealed.clone(),
        })
    }

    pub fn set_nodelay(&self, on: bool) -> io::Result<()> {
        self.tcp.set_nodelay(on)
    }

    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        self.tcp.shutdown(how)
    }
}

impl From<TcpStream> for WireStream {
    fn from(tcp: TcpStream) -> Self {
        Self::plain(tcp)
    }
}

impl Read for WireStream {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let Some(halves) = &self.sealed else {
            return (&self.tcp).read(out);
        };
        if out.is_empty() {
            return Ok(0);
        }
        let mut r = lock(&halves.recv);
        while r.at == r.end {
            let Some(len) = cluster_noise::read_length(&mut &self.tcp)? else {
                return Ok(0);
            };
            let n = u16::from_be_bytes(len) as usize;
            let Receiving {
                cipher,
                buf,
                at,
                end,
            } = &mut *r;
            // MEMORY: bounded by one Noise message, whose length is 2 bytes.
            buf.resize(n, 0);
            (&self.tcp).read_exact(&mut buf[..n])?;
            *end = cipher.open_in(&[], &mut buf[..n])?;
            *at = 0;
        }
        let k = out.len().min(r.end - r.at);
        out[..k].copy_from_slice(&r.buf[r.at..r.at + k]);
        r.at += k;
        Ok(k)
    }
}

impl Write for WireStream {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let Some(halves) = &self.sealed else {
            return (&self.tcp).write(data);
        };
        if data.is_empty() {
            return Ok(0);
        }
        let n = data.len().min(MAX_PLAINTEXT);
        let mut s = lock(&halves.send);
        let Sending { cipher, frame } = &mut *s;
        cipher.seal_frame(&data[..n], frame)?;
        (&self.tcp).write_all(frame)?;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&self.tcp).flush()
    }
}

// -- Links on the async runtime ---------------------------------------------------------------

/// The runtime that runs the outgoing links of this process.
/// A link outlives the runtime of the task that opened it.
pub(crate) fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .thread_name("cluster-link")
            .enable_all()
            .build()
            .expect("the runtime of the cluster links starts")
    })
}

/// Run the blocking handshake `step` on `tcp`, then give the socket back to the runtime.
async fn handshake<T: Send + 'static>(
    tcp: tokio::net::TcpStream,
    step: impl FnOnce(&mut TcpStream) -> io::Result<T> + Send + 'static,
) -> io::Result<(tokio::net::TcpStream, T)> {
    let std = tcp.into_std()?;
    std.set_nonblocking(false)?;
    let (std, value) = tokio::task::spawn_blocking(move || {
        let mut std = std;
        step(&mut std).map(|v| (std, v))
    })
    .await
    .map_err(io::Error::other)??;
    std.set_nonblocking(true)?;
    Ok((tokio::net::TcpStream::from_std(std)?, value))
}

/// The plaintext end of the link `transport` opened on `tcp`.
/// 2 tasks seal what is written to it and open what arrives.
/// With `first_within`, a link whose first frame does not arrive within it is closed.
fn pump(
    tcp: tokio::net::TcpStream,
    transport: Transport,
    first_within: Option<Duration>,
) -> DuplexStream {
    // MEMORY: bounded by one Noise message in each direction.
    let (app, link) = tokio::io::duplex(MAX_MESSAGE);
    let (mut from_net, mut to_net) = tcp.into_split();
    let (mut from_app, mut to_app) = tokio::io::split(link);
    let Transport { mut send, mut recv } = transport;
    let inbound = tokio::spawn(async move {
        // MEMORY: bounded by one Noise message, whose length is 2 bytes.
        let mut buf = vec![0u8; MAX_MESSAGE];
        let mut len = [0u8; 2];
        if let Some(wait) = first_within.filter(|w| !w.is_zero()) {
            let first = tokio::time::timeout(wait, from_net.read_exact(&mut len)).await;
            if !matches!(first, Ok(Ok(_))) {
                tracing::debug!("cluster link: no frame within one gossip interval; closed");
                let _ = to_app.shutdown().await;
                return;
            }
        }
        let mut have_length = first_within.is_some_and(|w| !w.is_zero());
        while have_length || from_net.read_exact(&mut len).await.is_ok() {
            have_length = false;
            let n = u16::from_be_bytes(len) as usize;
            if from_net.read_exact(&mut buf[..n]).await.is_err() {
                break;
            }
            let plain = match recv.open_in(&[], &mut buf[..n]) {
                Ok(plain) => plain,
                Err(e) => {
                    tracing::warn!("cluster link: {e}; the link is closed");
                    break;
                }
            };
            if to_app.write_all(&buf[..plain]).await.is_err() {
                break;
            }
        }
        let _ = to_app.shutdown().await;
    });
    tokio::spawn(async move {
        // MEMORY: bounded by one Noise message.
        let mut plain = vec![0u8; MAX_PLAINTEXT];
        let mut frame = Vec::with_capacity(MAX_MESSAGE + 2);
        loop {
            let n = match from_app.read(&mut plain).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            if send.seal_frame(&plain[..n], &mut frame).is_err()
                || to_net.write_all(&frame).await.is_err()
            {
                break;
            }
        }
        let _ = to_net.shutdown().await;
        inbound.abort();
    });
    app
}

/// Connect to `authority` and open a link of `purpose`.
async fn connect(
    authority: &str,
    purpose: Purpose,
    key: [u8; KEY_LEN],
    window: Duration,
) -> io::Result<DuplexStream> {
    let tcp = tokio::net::TcpStream::connect(authority).await?;
    tcp.set_nodelay(true)?;
    let (tcp, transport) = handshake(tcp, move |s| open(s, purpose, &key, window)).await?;
    Ok(pump(tcp, transport, None))
}

/// Serve `router` over the HTTP/2 connection `io`, each request marked [`SealedPeer`].
async fn serve_router(io: DuplexStream, router: axum::Router) -> io::Result<()> {
    let service = hyper::service::service_fn(move |mut request: hyper::Request<Incoming>| {
        request.extensions_mut().insert(SealedPeer);
        tower::ServiceExt::oneshot(router.clone(), request)
    });
    hyper::server::conn::http2::Builder::new(TokioExecutor::new())
        .serve_connection(TokioIo::new(io), service)
        .await
        .map_err(io::Error::other)
}

type Sender = SendRequest<reqwest::Body>;

/// An HTTP/2 client on the link `io`.
async fn client(io: DuplexStream, authority: &str) -> io::Result<Sender> {
    let (sender, conn) =
        hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(io))
            .await
            .map_err(io::Error::other)?;
    let authority = authority.to_string();
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            tracing::debug!("cluster link to {authority}: {e}");
        }
    });
    Ok(sender)
}

/// The `host:port` a URL connects to.
fn authority(url: &reqwest::Url) -> io::Result<String> {
    let host = url
        .host_str()
        .ok_or_else(|| invalid(format!("{url} names no host")))?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| invalid(format!("{url} names no port")))?;
    Ok(format!("{}:{port}", host.to_ascii_lowercase()))
}

/// The `host:port` the endpoint `url` connects to.
pub fn authority_of(url: &str) -> io::Result<String> {
    authority(&reqwest::Url::parse(url).map_err(invalid)?)
}

/// The open connections of this process, by authority and key.
fn pool() -> &'static Mutex<HashMap<(String, [u8; KEY_LEN]), Sender>> {
    static POOL: OnceLock<Mutex<HashMap<(String, [u8; KEY_LEN]), Sender>>> = OnceLock::new();
    POOL.get_or_init(Default::default)
}

/// The tunnels nodes hold to this process, by the authority of the endpoint they announced.
/// Each carries an id, so a closing tunnel removes only itself.
fn tunnels() -> &'static Mutex<HashMap<String, (u64, Sender)>> {
    static TUNNELS: OnceLock<Mutex<HashMap<String, (u64, Sender)>>> = OnceLock::new();
    TUNNELS.get_or_init(Default::default)
}

/// Whether a node holds a tunnel to this process for the endpoint `url`.
pub fn has_tunnel(url: &str) -> bool {
    authority_of(url).is_ok_and(|a| lock(tunnels()).get(&a).is_some_and(|(_, s)| !s.is_closed()))
}

/// A connection ready for a request to `authority`: the tunnel of that node, a pooled
/// connection, or a new one.
async fn sender_for(authority: &str, key: [u8; KEY_LEN], window: Duration) -> io::Result<Sender> {
    let tunneled = lock(tunnels()).get(authority).map(|(_, s)| s.clone());
    if let Some(mut s) = tunneled {
        if s.ready().await.is_ok() {
            return Ok(s);
        }
    }
    let slot = (authority.to_string(), key);
    let pooled = lock(pool()).get(&slot).cloned();
    if let Some(mut s) = pooled {
        if s.ready().await.is_ok() {
            return Ok(s);
        }
    }
    let io = connect(authority, Purpose::Call, key, window).await?;
    let mut s = client(io, authority).await?;
    s.ready().await.map_err(io::Error::other)?;
    lock(pool()).insert(slot, s.clone());
    Ok(s)
}

fn timed_out(authority: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!("{authority}: no answer before the deadline of the call"),
    )
}

/// A response body that fails once the deadline of its call passes.
struct Deadline {
    body: Incoming,
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl Body for Deadline {
    type Data = Bytes;
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        if let Some(sleep) = this.sleep.as_mut() {
            if sleep.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Some(Err(Box::new(timed_out("the peer")))));
            }
        }
        Pin::new(&mut this.body).poll_frame(cx).map_err(Into::into)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

/// The answer of a link as a `reqwest` response, its body bound by `deadline`.
fn into_response(
    answer: hyper::Response<Incoming>,
    deadline: Option<tokio::time::Instant>,
) -> reqwest::Response {
    let (parts, body) = answer.into_parts();
    let body = Deadline {
        body,
        sleep: deadline.map(|d| Box::pin(tokio::time::sleep_until(d))),
    };
    reqwest::Response::from(hyper::Response::from_parts(
        parts,
        reqwest::Body::wrap(body),
    ))
}

/// The request `request` as the link carries it.
fn http2(request: reqwest::Request) -> io::Result<hyper::Request<reqwest::Body>> {
    let mut http = hyper::Request::try_from(request).map_err(io::Error::other)?;
    *http.version_mut() = hyper::Version::HTTP_2;
    Ok(http)
}

/// Send `request` to its peer over a link under the key of `auth`.
/// The timeout of the request bounds the answer and its body.
pub async fn execute(
    auth: &ClusterAuth,
    request: reqwest::Request,
) -> io::Result<reqwest::Response> {
    let key = *auth.link_key();
    let window = auth.window();
    let deadline = request.timeout().map(|t| tokio::time::Instant::now() + *t);
    let authority = authority(request.url())?;
    let http = http2(request)?;
    runtime()
        .spawn(async move {
            let exchange = async {
                let mut sender = sender_for(&authority, key, window).await?;
                sender.send_request(http).await.map_err(io::Error::other)
            };
            let answer = match deadline {
                Some(d) => tokio::time::timeout_at(d, exchange)
                    .await
                    .map_err(|_| timed_out(&authority))??,
                None => exchange.await?,
            };
            Ok(into_response(answer, deadline))
        })
        .await
        .map_err(io::Error::other)?
}

/// Whether the node `node_id` answers at `endpoint` over a link of its own, within one window
/// of `auth`.
/// The probe never goes through a tunnel or a pooled connection.
pub async fn probe(auth: &ClusterAuth, endpoint: &str, node_id: &str) -> bool {
    let key = *auth.link_key();
    let window = auth.window();
    let url = format!("{}/api/cluster/state", endpoint.trim_end_matches('/'));
    let Ok(mut request) = reqwest::Client::new().get(&url).build() else {
        return false;
    };
    auth.sign_request(&mut request);
    let (Ok(authority), Ok(http)) = (authority(request.url()), http2(request)) else {
        return false;
    };
    let node_id = node_id.to_string();
    let asked = async move {
        let io = connect(&authority, Purpose::Call, key, window).await?;
        let mut sender = client(io, &authority).await?;
        sender.ready().await.map_err(io::Error::other)?;
        let answer = sender.send_request(http).await.map_err(io::Error::other)?;
        let report: serde_json::Value = into_response(answer, None)
            .json()
            .await
            .map_err(io::Error::other)?;
        let named = report.get("node_id").and_then(|v| v.as_str());
        Ok::<_, io::Error>(named == Some(node_id.as_str()))
    };
    let within = async move {
        if window.is_zero() {
            return asked.await.unwrap_or(false);
        }
        matches!(tokio::time::timeout(window, asked).await, Ok(Ok(true)))
    };
    runtime().spawn(within).await.unwrap_or(false)
}

/// What a node says first on a tunnel.
#[derive(serde::Serialize, serde::Deserialize)]
struct Hello {
    node_id: String,
    endpoint: String,
}

/// Open a tunnel to the peer at `peer` and serve `router` on it until it closes.
/// The peer sends the calls for `endpoint`, the endpoint of the node `node_id`, over it.
pub async fn hold_tunnel(
    auth: &ClusterAuth,
    peer: &str,
    node_id: &str,
    endpoint: &str,
    router: axum::Router,
) -> io::Result<()> {
    let authority = authority_of(peer)?;
    let mut io = connect(&authority, Purpose::Tunnel, *auth.link_key(), auth.window()).await?;
    let hello = serde_json::to_vec(&Hello {
        node_id: node_id.to_string(),
        endpoint: endpoint.to_string(),
    })
    .map_err(io::Error::other)?;
    let len = u16::try_from(hello.len()).map_err(|_| invalid("the tunnel hello is too long"))?;
    io.write_all(&len.to_be_bytes()).await?;
    io.write_all(&hello).await?;
    serve_router(io, router).await
}

/// Read the hello of a tunnel.
async fn read_hello(io: &mut DuplexStream) -> io::Result<Hello> {
    let mut len = [0u8; 2];
    io.read_exact(&mut len).await?;
    // MEMORY: bounded by a 2-byte length.
    let mut hello = vec![0u8; u16::from_be_bytes(len) as usize];
    io.read_exact(&mut hello).await?;
    serde_json::from_slice(&hello).map_err(|e| invalid(format!("tunnel hello: {e}")))
}

// -- The HTTP port ----------------------------------------------------------------------------

/// What the HTTP port of a node serves on a link.
pub struct LinkServer {
    pub router: axum::Router,
    pub auth: Arc<ClusterAuth>,
    /// Takes in the nodes that open a tunnel.
    pub cluster: Option<Arc<Cluster>>,
}

static SERVER: OnceLock<Arc<LinkServer>> = OnceLock::new();

/// Make `server` what this process serves on the tunnels it opens.
/// The first call wins.
pub fn install_server(server: Arc<LinkServer>) {
    let _ = SERVER.set(server);
}

/// What this process serves on the tunnels it opens, once its HTTP port is up.
pub fn server() -> Option<Arc<LinkServer>> {
    SERVER.get().cloned()
}

/// Set once a link was refused, so the next refusals log at debug level.
static REFUSAL_WARNED: AtomicBool = AtomicBool::new(false);

static NEXT_TUNNEL: AtomicU64 = AtomicU64::new(1);

impl LinkServer {
    /// Answer the link opened on `tcp`, whose [`MAGIC`] was read, and serve it.
    async fn serve_link(self: Arc<Self>, tcp: tokio::net::TcpStream, from: SocketAddr) {
        let key = *self.auth.link_key();
        let window = self.auth.window();
        let accepted = [Purpose::Call, Purpose::Tunnel];
        let opened = handshake(tcp, move |s| answer(s, &accepted, &key, window, true)).await;
        let (tcp, (purpose, transport)) = match opened {
            Ok(v) => v,
            Err(e) => {
                if REFUSAL_WARNED.swap(true, Ordering::Relaxed) {
                    tracing::debug!("cluster link: {from} refused: {e}");
                } else {
                    tracing::warn!("cluster link: {from} refused: {e}");
                }
                return;
            }
        };
        // A link whose opener sends nothing is closed after one gossip interval.
        let io = pump(tcp, transport, Some(window));
        match purpose {
            Purpose::Tunnel => self.take_tunnel(io, from).await,
            _ => {
                if let Err(e) = serve_router(io, self.router.clone()).await {
                    tracing::debug!("cluster link from {from}: {e}");
                }
            }
        }
    }

    /// Keep the tunnel `io` of a node and send that node's calls over it until it closes.
    async fn take_tunnel(&self, mut io: DuplexStream, from: SocketAddr) {
        let window = self.auth.window();
        let hello = if window.is_zero() {
            read_hello(&mut io).await
        } else {
            tokio::time::timeout(window, read_hello(&mut io))
                .await
                .unwrap_or_else(|_| Err(refused("no tunnel hello within one gossip interval")))
        };
        let (hello, authority) = match hello.and_then(|h| authority_of(&h.endpoint).map(|a| (h, a)))
        {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("cluster: tunnel from {from} refused: {e}");
                return;
            }
        };
        let opened =
            hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(io)).await;
        let (sender, conn) = match opened {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("cluster: tunnel of {} not opened: {e}", hello.node_id);
                return;
            }
        };
        let id = NEXT_TUNNEL.fetch_add(1, Ordering::Relaxed);
        lock(tunnels()).insert(authority.clone(), (id, sender));
        if let Some(cluster) = &self.cluster {
            cluster.adopt_peer(&hello.node_id, &hello.endpoint);
        }
        tracing::info!(
            "cluster: {} at {} is reached through the tunnel it opened from {from}",
            hello.node_id,
            hello.endpoint
        );
        // The connection runs here until the tunnel closes.
        if let Err(e) = conn.await {
            tracing::debug!("cluster: tunnel of {}: {e}", hello.node_id);
        }
        let mut held = lock(tunnels());
        if held.get(&authority).is_some_and(|(i, _)| *i == id) {
            held.remove(&authority);
        }
        drop(held);
        tracing::info!("cluster: the tunnel of {} closed", hello.node_id);
    }
}

/// A connection whose first bytes were read to tell a link from a plain request.
/// It gives those bytes back before the rest.
pub struct Prefixed {
    head: Vec<u8>,
    at: usize,
    inner: tokio::net::TcpStream,
}

impl AsyncRead for Prefixed {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if this.at < this.head.len() {
            let k = buf.remaining().min(this.head.len() - this.at);
            buf.put_slice(&this.head[this.at..this.at + k]);
            this.at += k;
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut this.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for Prefixed {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_shutdown(cx)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

/// A connection to the HTTP port, once its first bytes are read.
enum Sorted {
    Link(tokio::net::TcpStream),
    Plain(Prefixed),
}

/// Read the first bytes of `tcp` while they match [`MAGIC`].
async fn sort(mut tcp: tokio::net::TcpStream) -> io::Result<Sorted> {
    let mut head = Vec::with_capacity(MAGIC.len());
    let mut chunk = [0u8; MAGIC.len()];
    while head.len() < MAGIC.len() {
        let n = tcp.read(&mut chunk[..MAGIC.len() - head.len()]).await?;
        if n == 0 {
            break;
        }
        head.extend_from_slice(&chunk[..n]);
        if head[..] != MAGIC[..head.len()] {
            break;
        }
    }
    if head[..] == MAGIC[..] {
        Ok(Sorted::Link(tcp))
    } else {
        Ok(Sorted::Plain(Prefixed {
            head,
            at: 0,
            inner: tcp,
        }))
    }
}

/// The HTTP port of a node with a cluster secret.
/// It serves the links itself and hands every plain connection to the router.
pub struct ClusterListener {
    local: SocketAddr,
    plain: tokio::sync::mpsc::UnboundedReceiver<(Prefixed, SocketAddr)>,
}

impl ClusterListener {
    /// Accept on `listener` and serve the links with `server`.
    pub fn new(listener: tokio::net::TcpListener, server: Arc<LinkServer>) -> io::Result<Self> {
        let local = listener.local_addr()?;
        let (tx, plain) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            loop {
                let (tcp, from) = match listener.accept().await {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::debug!("cluster link: accept: {e}");
                        tokio::time::sleep(server.auth.window()).await;
                        continue;
                    }
                };
                if let Err(e) = tcp.set_nodelay(true) {
                    tracing::debug!("set_nodelay on incoming connection failed: {e:#}");
                }
                let (tx, server) = (tx.clone(), server.clone());
                tokio::spawn(async move {
                    match sort(tcp).await {
                        Ok(Sorted::Link(tcp)) => server.serve_link(tcp, from).await,
                        Ok(Sorted::Plain(io)) => {
                            let _ = tx.send((io, from));
                        }
                        Err(e) => tracing::debug!("cluster link: {from}: {e}"),
                    }
                });
            }
        });
        Ok(Self { local, plain })
    }
}

impl axum::serve::Listener for ClusterListener {
    type Io = Prefixed;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.plain.recv().await {
            Some(v) => v,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        Ok(self.local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::cluster::FORWARDED_HEADER;
    use crate::distributed::cluster_auth::{self, accept_peer, connect_wire_with};
    use crate::distributed::wire::WireDType;
    use crate::distributed::wire_link::{serve_connection, WireLink};

    fn auth(secret: &str) -> Arc<ClusterAuth> {
        Arc::new(ClusterAuth::new("prod", secret, 1000))
    }

    /// A node on loopback: its router behind the peer guard, on a port that serves links.
    async fn node(secret: &str, router: axum::Router) -> String {
        let auth = auth(secret);
        let router = cluster_auth::guard(router, Some(auth.clone()), 1 << 20);
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", tcp.local_addr().unwrap());
        let server = Arc::new(LinkServer {
            router: router.clone(),
            auth,
            cluster: None,
        });
        let listener = ClusterListener::new(tcp, server).unwrap();
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        url
    }

    fn echo() -> axum::Router {
        axum::Router::new()
            .route(
                "/api/generate",
                axum::routing::post(|body: axum::body::Bytes| async move { body }),
            )
            .route(
                "/api/cluster/state",
                axum::routing::get(|| async { axum::Json(serde_json::json!({"node_id": "b"})) }),
            )
    }

    /// The length of the answer `node` gives a raw connection that sends `hello`, and whether
    /// it then closes that connection within `within`.
    fn answer_to(node: &str, hello: &[u8], within: Duration) -> (u16, bool) {
        let mut s = TcpStream::connect(node.trim_start_matches("http://")).unwrap();
        s.write_all(hello).unwrap();
        let mut len = [0u8; 2];
        s.read_exact(&mut len).unwrap();
        let len = u16::from_be_bytes(len);
        s.set_read_timeout(Some(within)).unwrap();
        let mut sink = [0u8; 4096];
        let closed = loop {
            match s.read(&mut sink) {
                Ok(0) => break true,
                Ok(_) => continue,
                Err(_) => break false,
            }
        };
        (len, closed)
    }

    /// A first message opens 1 link, its replay none, and one dated outside the window none.
    /// A link whose opener then sends no frame is closed after the window.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_recorded_first_message_opens_no_second_link() {
        let url = node("s", echo()).await;
        let key = *auth("s").link_key();
        let window = auth("s").window();
        let hello = |time_ms: u64| {
            let (_, m1) = Initiator::start(&key, &prologue(Purpose::Call), time_ms).unwrap();
            let mut hello = prologue(Purpose::Call).to_vec();
            cluster_noise::write_message(&mut hello, &m1).unwrap();
            hello
        };
        let now = cluster_auth::wall_ms();
        let recorded = hello(now);
        let stale = hello(now - 10 * window.as_millis() as u64);
        let (first, replayed, old) = tokio::task::spawn_blocking(move || {
            (
                answer_to(&url, &recorded, 10 * window),
                answer_to(&url, &recorded, window),
                answer_to(&url, &stale, window),
            )
        })
        .await
        .unwrap();
        assert_eq!(first.0 as usize, HANDSHAKE_LEN);
        assert!(first.1, "a link that sends nothing stays open");
        assert_eq!(replayed.0, 0, "a replayed first message opened a link");
        assert_eq!(
            old.0, 0,
            "a first message from outside the window opened a link"
        );
    }

    /// A forwarded call crosses the link and comes back with its answer.
    /// The same call in clear is refused, and so is one under another secret.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_peer_call_round_trips_over_the_link() {
        let url = node("s", echo()).await;
        let client = reqwest::Client::new();
        let post = || {
            client
                .post(format!("{url}/api/generate"))
                .header(FORWARDED_HEADER, "1")
                .body("{\"prompt\":\"hi\"}")
        };
        for _ in 0..2 {
            let sealed = cluster_auth::send_with(post(), Some(&auth("s")))
                .await
                .unwrap();
            assert_eq!(sealed.status(), reqwest::StatusCode::OK);
            assert_eq!(sealed.text().await.unwrap(), "{\"prompt\":\"hi\"}");
        }

        let (_, signed) = post().build_split();
        let mut signed = signed.unwrap();
        auth("s").sign_request(&mut signed);
        let in_clear = client.execute(signed).await.unwrap();
        assert_eq!(in_clear.status(), reqwest::StatusCode::UPGRADE_REQUIRED);
        assert!(in_clear.text().await.unwrap().contains("in clear"));

        let wrong = cluster_auth::send_with(post(), Some(&auth("t")))
            .await
            .unwrap_err();
        assert!(
            wrong.to_string().contains("another cluster secret"),
            "{wrong}"
        );

        let own = client
            .post(format!("{url}/api/generate"))
            .body("x")
            .send()
            .await
            .unwrap();
        assert_eq!(
            own.status(),
            reqwest::StatusCode::OK,
            "a client's own call stays open"
        );
    }

    /// A node without the encrypted link answers in clear, and the call says so.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_without_the_link_is_named() {
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", port.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(port, echo()).await.unwrap() });
        let err = cluster_auth::send_with(
            reqwest::Client::new().get(format!("{url}/api/cluster/state")),
            Some(&auth("s")),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("in clear HTTP"), "{err}");
    }

    /// A pipeline frame crosses the wire encrypted and comes back unchanged.
    #[test]
    fn a_wire_link_round_trips_encrypted() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let stream = accept_peer(&listener, Some(&auth("s"))).unwrap();
            assert!(stream.is_sealed());
            serve_connection(stream, |h, p| Some((h.clone(), p.to_vec()))).unwrap();
        });
        let stream = connect_wire_with(addr, Some(&auth("s"))).unwrap();
        let mut link = WireLink::from_stream(stream).unwrap();
        // Longer than one Noise message, so it crosses as several.
        let payload: Vec<u8> = (0..3 * MAX_MESSAGE).map(|i| (i % 251) as u8).collect();
        for _ in 0..2 {
            let (h, p) = link
                .request(0, 4, WireDType::Q8, vec![payload.len() as u32], &payload)
                .unwrap();
            assert_eq!(h.shape, vec![payload.len() as u32]);
            assert_eq!(p, payload);
        }
        drop(link);
        server.join().unwrap();
    }

    /// A frame changed on the way is refused, and the link ends.
    #[test]
    fn a_tampered_wire_frame_is_refused() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut stream = accept_peer(&listener, Some(&auth("s"))).unwrap();
            let mut got = [0u8; 4];
            stream.read_exact(&mut got)
        });
        let mut tcp = TcpStream::connect(addr).unwrap();
        let mut transport = open(
            &mut tcp,
            Purpose::Wire,
            auth("s").link_key(),
            Duration::ZERO,
        )
        .unwrap();
        let mut frame = Vec::new();
        transport.send.seal_frame(b"ok!!", &mut frame).unwrap();
        frame[3] ^= 1;
        tcp.write_all(&frame).unwrap();
        let err = server.join().unwrap().unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// A wire opened with another secret is refused on both ends, and so is one in clear.
    /// The segment then serves the next node that holds the secret.
    #[test]
    fn a_segment_refuses_a_wrong_key_and_a_wire_in_clear() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut s = accept_peer(&listener, Some(&auth("s"))).unwrap();
            let mut got = [0u8; 4];
            s.read_exact(&mut got).unwrap();
            got
        });
        // A node of an older build sends its challenge in clear.
        let mut old = TcpStream::connect(addr).unwrap();
        old.write_all(&[0u8; 32]).unwrap();
        let mut answer = Vec::new();
        let _ = old.read_to_end(&mut answer);
        let wrong = connect_wire_with(addr, Some(&auth("t"))).err().unwrap();
        assert_eq!(wrong.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            wrong.to_string().contains("another cluster secret"),
            "{wrong}"
        );
        let mut right = connect_wire_with(addr, Some(&auth("s"))).unwrap();
        right.write_all(b"ok!!").unwrap();
        right.flush().unwrap();
        assert_eq!(&server.join().unwrap(), b"ok!!");
    }

    /// A node that cannot be reached opens a tunnel, and a forwarded request reaches it there.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_node_behind_nat_gets_a_forwarded_request_through_its_tunnel() {
        let reachable = node("s", echo()).await;
        // A port nothing listens on stands for the address the node announces behind NAT.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let hidden = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        assert!(!probe(&auth("s"), &hidden, "b").await);
        assert!(probe(&auth("s"), &reachable, "b").await);

        let behind = cluster_auth::guard(
            axum::Router::new().route(
                "/api/generate",
                axum::routing::post(|| async { "served behind the NAT" }),
            ),
            Some(auth("s")),
            1 << 20,
        );
        let peer = reachable.clone();
        let endpoint = hidden.clone();
        let tunnel =
            tokio::spawn(
                async move { hold_tunnel(&auth("s"), &peer, "b", &endpoint, behind).await },
            );
        let started = std::time::Instant::now();
        while !has_tunnel(&hidden) {
            assert!(started.elapsed() < Duration::from_secs(5), "no tunnel");
            tokio::task::yield_now().await;
        }
        let answer = cluster_auth::send_with(
            reqwest::Client::new()
                .post(format!("{hidden}/api/generate"))
                .header(FORWARDED_HEADER, "1")
                .body("{}"),
            Some(&auth("s")),
        )
        .await
        .unwrap();
        assert_eq!(answer.status(), reqwest::StatusCode::OK);
        assert_eq!(answer.text().await.unwrap(), "served behind the NAT");
        tunnel.abort();
    }
}
