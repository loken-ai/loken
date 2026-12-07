//! Calls to a peer end when the membership detector marks the peer dead.
//!
//! A peer that stops without closing its sockets sends no reset.
//! A call to it holds no deadline of its own when the peer may take as long as a load.
//! The detector is what tells such a peer from a slow one.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use hyper::body::{Body, Bytes, Frame, SizeHint};

use super::cluster::Cluster;
use super::cluster_runtime::now_ms;

/// A future that resolves once a peer is marked dead.
pub type Gone = Pin<Box<dyn Future<Output = ()> + Send + Sync>>;

/// The cluster whose detector the calls of this process watch, and the clock the gossip feeds
/// that detector with.
static WATCHED: OnceLock<(Arc<Cluster>, Instant)> = OnceLock::new();

/// Makes the calls of this process to the peers of `cluster` end once the detector marks the
/// peer dead.
/// `started` is the clock of the detector's heartbeats.
pub fn install(cluster: Arc<Cluster>, started: Instant) {
    let _ = WATCHED.set((cluster, started));
}

/// What resolves once the peer that serves `url` is marked dead, for a call to it that starts
/// now.
/// `None` without a cluster, for a URL no peer serves, and for a peer already marked dead: such a
/// call keeps the deadline it carries.
pub fn until_gone(url: &str) -> Option<Gone> {
    let (cluster, started) = WATCHED.get()?;
    until_gone_in(cluster.clone(), *started, url)
}

/// [`until_gone`] against the detector of `cluster`, fed on the clock `started`.
/// The detector is read once per gossip interval.
pub fn until_gone_in(cluster: Arc<Cluster>, started: Instant, url: &str) -> Option<Gone> {
    let node = cluster
        .node_at(url)
        .filter(|node| cluster.is_alive(node, now_ms(started)))?;
    let beat = Duration::from_millis(cluster.config.gossip_interval_ms.max(1));
    Some(Box::pin(async move {
        loop {
            tokio::time::sleep(beat).await;
            if !cluster.is_alive(&node, now_ms(started)) {
                tracing::warn!("cluster: {node} is marked dead; its calls in flight end");
                return;
            }
        }
    }))
}

/// The error of a call whose peer at `url` was marked dead.
pub fn gone_error(url: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!("{url}: the peer was marked dead during the call"),
    )
}

/// `answer` with a body that fails once `gone` resolves.
/// The connection closes as the body drops.
pub fn watch_body(answer: reqwest::Response, gone: Gone) -> reqwest::Response {
    let url = answer.url().to_string();
    let answer: axum::http::Response<reqwest::Body> = answer.into();
    let (parts, body) = answer.into_parts();
    reqwest::Response::from(axum::http::Response::from_parts(
        parts,
        reqwest::Body::wrap(Watched { body, gone, url }),
    ))
}

/// A response body that fails once its peer is marked dead.
struct Watched {
    body: reqwest::Body,
    gone: Gone,
    url: String,
}

impl Body for Watched {
    type Data = Bytes;
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        if let Poll::Ready(frame) = Pin::new(&mut this.body).poll_frame(cx) {
            return Poll::Ready(frame.map(|f| f.map_err(Into::into)));
        }
        match this.gone.as_mut().poll(cx) {
            Poll::Ready(()) => Poll::Ready(Some(Err(Box::new(gone_error(&this.url))))),
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::super::cluster::{Cluster, ClusterConfig};
    use super::*;
    use std::io::{Read, Write};

    /// A peer at a local port that answers the prefill stream's headers and 1 progress record,
    /// then raises `frozen`, sends nothing and keeps its socket open until `hold` ends.
    fn frozen_peer(
        frozen: Arc<std::sync::atomic::AtomicBool>,
        hold: std::sync::mpsc::Receiver<()>,
    ) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut asked = [0u8; 4096];
            let _ = socket.read(&mut asked);
            let record = super::super::prefill_stream::line(
                &super::super::prefill_stream::Record::Progress { done: 1, total: 8 },
            );
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: {}\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n",
                super::super::prefill_stream::MEDIA_TYPE,
                record.len()
            );
            // A caller that already left makes the writes fail: the peer freezes all the same.
            let _ = socket
                .write_all(head.as_bytes())
                .and_then(|()| socket.write_all(&record))
                .and_then(|()| socket.write_all(b"\r\n"))
                .and_then(|()| socket.flush());
            frozen.store(true, std::sync::atomic::Ordering::Release);
            let _ = hold.recv();
            drop(socket);
        });
        url
    }

    /// Records a gossip round of `node` at `url` on the clock `started`.
    fn beat(cluster: &Cluster, node: &str, url: &str, started: Instant) {
        cluster.observe_peer(
            &node.to_string(),
            url,
            now_ms(started),
            Default::default(),
            Default::default(),
            Default::default(),
            Default::default(),
            1.0,
        );
    }

    /// A peer that freezes in the middle of a prompt hand-over is abandoned once the detector
    /// marks it dead: the call ends with an error, and the model lock the caller held is free
    /// again.
    ///
    /// The peer gossips until it has sent its first record, and beats once more as the call
    /// starts: it is alive when the call takes its watch, however late the call starts.
    #[test]
    fn a_peer_that_freezes_mid_call_is_abandoned_once_marked_dead() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (release, hold) = std::sync::mpsc::channel();
        let frozen = Arc::new(AtomicBool::new(false));
        let url = frozen_peer(frozen.clone(), hold);
        let cluster = Cluster::new(ClusterConfig {
            join: vec![url.clone()],
            gossip_interval_ms: 20,
            node_id: "here".to_string(),
            ..ClusterConfig::default()
        });
        let started = Instant::now();
        let node = "frozen";
        beat(&cluster, node, &url, started);
        let gossip = {
            let (cluster, url, frozen) = (cluster.clone(), url.clone(), frozen.clone());
            std::thread::spawn(move || {
                while !frozen.load(Ordering::Acquire) {
                    beat(&cluster, node, &url, started);
                    std::thread::sleep(Duration::from_millis(cluster.config.gossip_interval_ms));
                }
            })
        };
        let model = Arc::new(std::sync::Mutex::new(()));
        let watched = Arc::new(AtomicBool::new(false));
        let (done, ended) = std::sync::mpsc::channel();
        let call = {
            let (model, url, watched) = (model.clone(), url.clone(), watched.clone());
            std::thread::spawn(move || {
                let _held = model.lock().unwrap();
                let call = async move {
                    super::super::cluster_auth::send_watching(
                        reqwest::Client::new()
                            .post(format!("{url}/api/cluster/prefill"))
                            .json(&serde_json::json!({ "prompt": "words" })),
                        None,
                        |url| {
                            beat(&cluster, node, url, started);
                            let gone = until_gone_in(cluster, started, url);
                            watched.store(gone.is_some(), Ordering::Release);
                            gone
                        },
                    )
                    .await
                };
                let read = super::super::cluster_auth::blocking_answer(call)
                    .map_err(|e| e.to_string())
                    .and_then(|r| {
                        super::super::prefill_stream::read(std::io::BufReader::new(r), |_, _| {})
                    });
                let _ = done.send(read);
            })
        };
        // The detector marks a silent peer dead within a few of its beats.
        let read = ended
            .recv_timeout(Duration::from_secs(20))
            .expect("the call to a frozen peer never ended");
        assert!(watched.load(Ordering::Acquire), "a live peer is watched");
        assert!(read.is_err(), "a frozen peer handed over nothing");
        // The model lock is free once the thread that held it has ended.
        call.join().unwrap();
        assert!(model.try_lock().is_ok(), "the model lock is still held");
        let _ = release.send(());
        gossip.join().unwrap();
    }

    /// A peer the detector already counts dead is not watched: its call keeps its own deadline.
    #[test]
    fn a_dead_or_unknown_peer_is_not_watched() {
        let cluster = Cluster::new(ClusterConfig {
            gossip_interval_ms: 20,
            ..ClusterConfig::default()
        });
        let started = Instant::now();
        assert!(until_gone_in(cluster.clone(), started, "http://127.0.0.1:9/x").is_none());
        cluster.observe_peer(
            &"quiet".to_string(),
            "http://127.0.0.1:9",
            0,
            Default::default(),
            Default::default(),
            Default::default(),
            Default::default(),
            1.0,
        );
        let later = started - Duration::from_secs(60);
        assert!(until_gone_in(cluster, later, "http://127.0.0.1:9/x").is_none());
    }
}
