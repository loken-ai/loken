//! The handshake and the message protection of the encrypted cluster link.
//!
//! The pattern is `Noise_NNpsk0_25519_ChaChaPoly_BLAKE2s` of the Noise Protocol Framework,
//! revision 34.
//! It follows the symmetric state of section 5.2, the pattern `NNpsk0` of section 9 and the
//! pre-shared key rules of section 9.2.
//! Both sides hold a pre-shared key that the cluster secret derives.
//! Each side brings a fresh X25519 key to each connection.
//!
//! | Message | Direction | Tokens | Bytes |
//! |---|---|---|---|
//! | 1 | initiator to responder | `psk`, `e` | 32 + 16 |
//! | 2 | responder to initiator | `e`, `ee` | 32 + 16 |
//!
//! A responder without the key fails to open message 1.
//! An initiator without the key fails to open message 2.
//! After message 2, each direction has its own ChaCha20-Poly1305 key and its own counter.
//!
//! On a stream, every message is a 2-byte big-endian length followed by the message.
//! The framework advises this framing.

use std::io::{self, Read, Write};

use blake2::{Blake2s256, Digest};
use chacha20poly1305::aead::{Aead, AeadInOut, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce, Tag};
use hmac::{Mac, SimpleHmac};
use x25519_dalek::{PublicKey, StaticSecret};

/// The protocol name, hashed into the first handshake hash.
const NAME: &[u8] = b"Noise_NNpsk0_25519_ChaChaPoly_BLAKE2s";

/// The bytes of the pre-shared key, of a hash and of a chaining key.
pub const KEY_LEN: usize = 32;

/// The bytes of an X25519 public key.
const DH_LEN: usize = 32;

/// The bytes of a ChaCha20-Poly1305 tag.
pub const TAG_LEN: usize = 16;

/// The longest message of the framework.
pub const MAX_MESSAGE: usize = u16::MAX as usize;

/// The most plaintext one message carries.
pub const MAX_PLAINTEXT: usize = MAX_MESSAGE - TAG_LEN;

/// The bytes of handshake message 2: an ephemeral key and the tag of an empty payload.
pub const HANDSHAKE_LEN: usize = DH_LEN + TAG_LEN;

/// Bytes of the wall time message 1 carries.
const TIME_LEN: usize = 8;

/// Bytes of message 1: a handshake message and its sealed wall time.
pub const FIRST_LEN: usize = HANDSHAKE_LEN + TIME_LEN;

/// Why a handshake message or a sealed message was refused.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The message is not as long as its tokens need.
    Short,
    /// The message failed to decrypt: the other end holds another key, or the bytes changed.
    Decrypt,
    /// A message out of the handshake's order.
    Order,
    /// The other end's ephemeral key gives an all-zero shared secret.
    Key,
}

/// The error of a peer that does not hold the key.
pub fn refused(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, why.to_string())
}

/// The error of a message that does not follow the protocol.
fn broken(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.to_string())
}

/// The error of a handshake message that `e` refused.
/// A message that fails to decrypt comes from a peer without the key.
fn handshake_error(e: Error) -> io::Error {
    match e {
        Error::Decrypt => refused("the peer does not hold the cluster secret"),
        Error::Short => broken("a handshake message is shorter than its tokens"),
        Error::Order => broken("a handshake message came out of order"),
        Error::Key => broken("the peer sent an unusable ephemeral key"),
    }
}

fn hash(parts: &[&[u8]]) -> [u8; KEY_LEN] {
    let mut h = Blake2s256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

fn hmac(key: &[u8], parts: &[&[u8]]) -> [u8; KEY_LEN] {
    // HMAC accepts a key of any length, so this never fails.
    let mut m = <SimpleHmac<Blake2s256> as Mac>::new_from_slice(key).expect("any key length");
    for p in parts {
        m.update(p);
    }
    m.finalize().into_bytes().into()
}

/// The `HKDF` of the framework, section 4.3: 3 outputs from a chaining key and an input.
fn hkdf(ck: &[u8; KEY_LEN], ikm: &[u8]) -> [[u8; KEY_LEN]; 3] {
    let temp = hmac(ck, &[ikm]);
    let o1 = hmac(&temp, &[&[1]]);
    let o2 = hmac(&temp, &[&o1, &[2]]);
    let o3 = hmac(&temp, &[&o2, &[3]]);
    [o1, o2, o3]
}

/// The 96-bit nonce of ChaChaPoly in Noise: 4 zero bytes, then the counter little endian.
fn nonce(n: u64) -> Nonce {
    let mut b = [0u8; 12];
    b[4..].copy_from_slice(&n.to_le_bytes());
    Nonce::from(b)
}

fn cipher(k: &[u8; KEY_LEN]) -> ChaCha20Poly1305 {
    ChaCha20Poly1305::new(&Key::from(*k))
}

fn encrypt(c: &ChaCha20Poly1305, n: u64, ad: &[u8], plain: &[u8]) -> Vec<u8> {
    // Encryption fails only on a message too long for the cipher, which a message never is.
    c.encrypt(
        &nonce(n),
        Payload {
            msg: plain,
            aad: ad,
        },
    )
    .expect("a message fits the cipher")
}

fn decrypt(c: &ChaCha20Poly1305, n: u64, ad: &[u8], sealed: &[u8]) -> Result<Vec<u8>, Error> {
    c.decrypt(
        &nonce(n),
        Payload {
            msg: sealed,
            aad: ad,
        },
    )
    .map_err(|_| Error::Decrypt)
}

/// One direction of the link: a key and the counter of its nonces.
/// Each message takes the next counter, on both sides.
pub struct CipherState {
    cipher: ChaCha20Poly1305,
    n: u64,
}

impl CipherState {
    fn with_key(key: &[u8; KEY_LEN]) -> Self {
        Self {
            cipher: cipher(key),
            n: 0,
        }
    }

    /// The counter of the next message.
    /// The counter `u64::MAX` is reserved by the framework.
    fn next(&self) -> io::Result<u64> {
        if self.n == u64::MAX {
            return Err(broken("the link used up its nonces"));
        }
        Ok(self.n)
    }

    /// Open `buf`, a ciphertext and its tag bound to `ad`, in place.
    /// Returns the length of the plaintext at the start of `buf`.
    /// The counter moves only when the tag matches.
    pub fn open_in(&mut self, ad: &[u8], buf: &mut [u8]) -> io::Result<usize> {
        if buf.len() < TAG_LEN {
            return Err(broken("a message is shorter than its tag"));
        }
        let n = self.next()?;
        let split = buf.len() - TAG_LEN;
        let (text, tag) = buf.split_at_mut(split);
        let tag = <&Tag>::try_from(&*tag).expect("a tag of TAG_LEN bytes");
        self.cipher
            .decrypt_inout_detached(&nonce(n), ad, text.into(), tag)
            .map_err(|_| broken("a message failed its authentication"))?;
        self.n += 1;
        Ok(split)
    }

    /// Write `plain` as one message of the stream into `frame`: its length, then the sealed
    /// bytes.
    pub fn seal_frame(&mut self, plain: &[u8], frame: &mut Vec<u8>) -> io::Result<()> {
        if plain.len() > MAX_PLAINTEXT {
            return Err(broken("a message is longer than the protocol allows"));
        }
        let n = self.next()?;
        frame.clear();
        frame.extend_from_slice(&((plain.len() + TAG_LEN) as u16).to_be_bytes());
        frame.extend_from_slice(plain);
        let tag = self
            .cipher
            .encrypt_inout_detached(&nonce(n), &[], (&mut frame[2..]).into())
            .map_err(|_| broken("a message could not be sealed"))?;
        frame.extend_from_slice(&tag);
        self.n += 1;
        Ok(())
    }
}

/// The symmetric state of the framework, section 5.2, with its cipher key once one is mixed in.
struct Symmetric {
    ck: [u8; KEY_LEN],
    h: [u8; KEY_LEN],
    k: Option<[u8; KEY_LEN]>,
    n: u64,
}

impl Symmetric {
    /// The state after `InitializeSymmetric` and `MixHash(prologue)`.
    fn new(prologue: &[u8]) -> Self {
        // A name longer than the hash is hashed.
        let h = hash(&[NAME]);
        let mut s = Self {
            ck: h,
            h,
            k: None,
            n: 0,
        };
        s.mix_hash(prologue);
        s
    }

    fn mix_hash(&mut self, data: &[u8]) {
        self.h = hash(&[&self.h, data]);
    }

    fn mix_key(&mut self, ikm: &[u8]) {
        let [ck, k, _] = hkdf(&self.ck, ikm);
        self.ck = ck;
        self.k = Some(k);
        self.n = 0;
    }

    fn mix_key_and_hash(&mut self, ikm: &[u8]) {
        let [ck, h, k] = hkdf(&self.ck, ikm);
        self.ck = ck;
        self.mix_hash(&h);
        self.k = Some(k);
        self.n = 0;
    }

    fn encrypt_and_hash(&mut self, plain: &[u8]) -> Vec<u8> {
        let out = match &self.k {
            Some(k) => {
                let sealed = encrypt(&cipher(k), self.n, &self.h, plain);
                self.n += 1;
                sealed
            }
            None => plain.to_vec(),
        };
        self.mix_hash(&out);
        out
    }

    fn decrypt_and_hash(&mut self, data: &[u8]) -> Result<Vec<u8>, Error> {
        let plain = match &self.k {
            Some(k) => {
                let plain = decrypt(&cipher(k), self.n, &self.h, data)?;
                self.n += 1;
                plain
            }
            None => data.to_vec(),
        };
        self.mix_hash(data);
        Ok(plain)
    }

    /// The 2 transport keys: the first for messages from the initiator.
    fn split(&self) -> ([u8; KEY_LEN], [u8; KEY_LEN]) {
        let [k1, k2, _] = hkdf(&self.ck, &[]);
        (k1, k2)
    }
}

/// One end of a handshake.
pub struct Handshake {
    sym: Symmetric,
    initiator: bool,
    e: StaticSecret,
    re: Option<PublicKey>,
    psk: [u8; KEY_LEN],
    /// The messages written or read so far.
    step: u8,
}

impl Handshake {
    /// A handshake with the group's pre-shared key and this end's ephemeral secret.
    /// The prologue is empty.
    pub fn new(initiator: bool, psk: [u8; KEY_LEN], ephemeral: [u8; DH_LEN]) -> Self {
        Self::with_prologue(initiator, psk, ephemeral, &[])
    }

    /// [`Self::new`] with both ends bound to `prologue`.
    /// An end with another prologue fails to read the first message.
    pub fn with_prologue(
        initiator: bool,
        psk: [u8; KEY_LEN],
        ephemeral: [u8; DH_LEN],
        prologue: &[u8],
    ) -> Self {
        Self {
            sym: Symmetric::new(prologue),
            initiator,
            e: StaticSecret::from(ephemeral),
            re: None,
            psk,
            step: 0,
        }
    }

    /// The next message this end sends, carrying `payload`.
    pub fn write_message(&mut self, payload: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        match (self.initiator, self.step) {
            (true, 0) => {
                self.sym.mix_key_and_hash(&self.psk);
                self.write_e(&mut out);
            }
            (false, 1) => {
                self.write_e(&mut out);
                self.mix_ee()?;
            }
            _ => return Err(Error::Order),
        }
        out.extend(self.sym.encrypt_and_hash(payload));
        self.step += 1;
        Ok(out)
    }

    /// Read the other end's next message and return its payload.
    pub fn read_message(&mut self, message: &[u8]) -> Result<Vec<u8>, Error> {
        if message.len() < DH_LEN + TAG_LEN {
            return Err(Error::Short);
        }
        let (re, rest) = message.split_at(DH_LEN);
        match (self.initiator, self.step) {
            (false, 0) => {
                self.sym.mix_key_and_hash(&self.psk);
                self.read_e(re);
            }
            (true, 1) => {
                self.read_e(re);
                self.mix_ee()?;
            }
            _ => return Err(Error::Order),
        }
        let payload = self.sym.decrypt_and_hash(rest)?;
        self.step += 1;
        Ok(payload)
    }

    fn write_e(&mut self, out: &mut Vec<u8>) {
        let public = PublicKey::from(&self.e).to_bytes();
        out.extend_from_slice(&public);
        self.sym.mix_hash(&public);
        // With a pre-shared key, the token `e` mixes the key too (section 9.2).
        self.sym.mix_key(&public);
    }

    fn read_e(&mut self, re: &[u8]) {
        let mut bytes = [0u8; DH_LEN];
        bytes.copy_from_slice(re);
        self.sym.mix_hash(&bytes);
        self.sym.mix_key(&bytes);
        self.re = Some(PublicKey::from(bytes));
    }

    /// The `ee` token: mix in the agreement of the local ephemeral key and the peer's.
    fn mix_ee(&mut self) -> Result<(), Error> {
        let re = self.re.ok_or(Error::Order)?;
        let shared = self.e.diffie_hellman(&re);
        if !shared.was_contributory() {
            return Err(Error::Key);
        }
        self.sym.mix_key(shared.as_bytes());
        Ok(())
    }

    /// The transport, once both messages have passed.
    pub fn into_transport(self) -> Result<Transport, Error> {
        if self.step != 2 {
            return Err(Error::Order);
        }
        let (k1, k2) = self.sym.split();
        let (send, recv) = match self.initiator {
            true => (k1, k2),
            false => (k2, k1),
        };
        Ok(Transport {
            send: CipherState::with_key(&send),
            recv: CipherState::with_key(&recv),
        })
    }
}

/// The 2 directions of an open link.
pub struct Transport {
    /// What this side sends with.
    pub send: CipherState,
    /// What this side receives with.
    pub recv: CipherState,
}

impl Transport {
    /// `plain` sealed under the counter `n`, with no associated data.
    /// The counter of `send` does not move.
    pub fn seal(&self, n: u64, plain: &[u8]) -> Vec<u8> {
        encrypt(&self.send.cipher, n, &[], plain)
    }

    /// The plain text of `sealed` under the counter `n`.
    /// The counter of `recv` does not move.
    pub fn open(&self, n: u64, sealed: &[u8]) -> Result<Vec<u8>, Error> {
        decrypt(&self.recv.cipher, n, &[], sealed)
    }
}

/// The side that opens the link, between its 2 messages.
pub struct Initiator {
    hs: Handshake,
}

impl Initiator {
    /// The state and message 1 of a handshake under `psk`, bound to `prologue`.
    /// Message 1 carries `time_ms`, the sender's wall time, sealed.
    pub fn start(
        psk: &[u8; KEY_LEN],
        prologue: &[u8],
        time_ms: u64,
    ) -> io::Result<(Self, Vec<u8>)> {
        let mut hs = Handshake::with_prologue(true, *psk, rand::random(), prologue);
        let msg = hs
            .write_message(&time_ms.to_le_bytes())
            .map_err(handshake_error)?;
        Ok((Self { hs }, msg))
    }

    /// Read message 2 and open the link.
    pub fn finish(mut self, msg: &[u8]) -> io::Result<Transport> {
        if msg.len() != HANDSHAKE_LEN {
            return Err(broken("the second handshake message has the wrong length"));
        }
        self.hs.read_message(msg).map_err(handshake_error)?;
        self.hs.into_transport().map_err(handshake_error)
    }
}

/// Read message 1 under `psk`, bound to `prologue`, and answer it.
/// Returns the open link, message 2 and the wall time message 1 carries.
pub fn respond(
    psk: &[u8; KEY_LEN],
    prologue: &[u8],
    msg: &[u8],
) -> io::Result<(Transport, Vec<u8>, u64)> {
    if msg.len() != FIRST_LEN {
        return Err(broken("the first handshake message has the wrong length"));
    }
    let mut hs = Handshake::with_prologue(false, *psk, rand::random(), prologue);
    let payload = hs.read_message(msg).map_err(handshake_error)?;
    let time_ms = <[u8; TIME_LEN]>::try_from(payload.as_slice())
        .map(u64::from_le_bytes)
        .map_err(|_| broken("the first handshake message carries no time"))?;
    let answer = hs.write_message(&[]).map_err(handshake_error)?;
    Ok((
        hs.into_transport().map_err(handshake_error)?,
        answer,
        time_ms,
    ))
}

/// The ephemeral public key that opens message 1 `msg`, which no other handshake repeats.
pub fn first_ephemeral(msg: &[u8]) -> Option<[u8; DH_LEN]> {
    msg.get(..DH_LEN)?.try_into().ok()
}

/// Write `msg` with its 2-byte length.
pub fn write_message(w: &mut impl Write, msg: &[u8]) -> io::Result<()> {
    let len = u16::try_from(msg.len()).map_err(|_| broken("a message is too long"))?;
    let mut framed = Vec::with_capacity(2 + msg.len());
    framed.extend_from_slice(&len.to_be_bytes());
    framed.extend_from_slice(msg);
    w.write_all(&framed)
}

/// Read the 2-byte length of the next message.
/// `None` when the stream ends before it.
pub fn read_length(r: &mut impl Read) -> io::Result<Option<[u8; 2]>> {
    let mut len = [0u8; 2];
    let first = loop {
        match r.read(&mut len[..1]) {
            Ok(n) => break n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    };
    if first == 0 {
        return Ok(None);
    }
    r.read_exact(&mut len[1..])?;
    Ok(Some(len))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PSK: [u8; 32] = [7; 32];
    const EI: [u8; 32] = [1; 32];
    const ER: [u8; 32] = [2; 32];

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
            .collect()
    }

    // Written by another implementation of the same protocol (snow 0.10), with the pre-shared
    // key PSK and the ephemeral secrets EI and ER: payloads "hello", "world", then "frame" sent
    // by the initiator under the counter 5.
    const M1: &str = "a4e09292b651c278b9772c569f5fa9bb13d906b46ab68c9df9dc2b4409f8a2091ea865f9ad0eded01430ecde8e8093819d52effef0";
    const M2: &str = "ce8d3ad1ccb633ec7b70c17814a5c76ecd029685050d344745ba05870e587d59c07708855e08b3e34ebc335dbb90d1d17689a8cdaf";
    const F5: &str = "367236c3a17a0ce6835fc73b7ee0b1640e0443c16f";

    /// Both ends give, byte for byte, the messages the other implementation gave.
    #[test]
    fn the_messages_match_another_implementation() {
        let mut i = Handshake::new(true, PSK, EI);
        let mut r = Handshake::new(false, PSK, ER);
        let m1 = i.write_message(b"hello").unwrap();
        assert_eq!(m1, unhex(M1));
        assert_eq!(r.read_message(&m1).unwrap(), b"hello");
        let m2 = r.write_message(b"world").unwrap();
        assert_eq!(m2, unhex(M2));
        assert_eq!(i.read_message(&m2).unwrap(), b"world");
        let (ti, tr) = (i.into_transport().unwrap(), r.into_transport().unwrap());
        assert_eq!(ti.seal(5, b"frame"), unhex(F5));
        assert_eq!(tr.open(5, &unhex(F5)).unwrap(), b"frame");
    }

    #[test]
    fn another_key_cannot_finish_the_handshake() {
        let mut i = Handshake::new(true, PSK, EI);
        let mut r = Handshake::new(false, [8; 32], ER);
        let m1 = i.write_message(b"").unwrap();
        assert_eq!(r.read_message(&m1), Err(Error::Decrypt));
    }

    #[test]
    fn a_frame_under_another_counter_is_refused() {
        let mut i = Handshake::new(true, PSK, EI);
        let mut r = Handshake::new(false, PSK, ER);
        let m1 = i.write_message(b"").unwrap();
        r.read_message(&m1).unwrap();
        let m2 = r.write_message(b"").unwrap();
        i.read_message(&m2).unwrap();
        let (ti, tr) = (i.into_transport().unwrap(), r.into_transport().unwrap());
        assert_eq!(tr.open(1, &ti.seal(0, b"up")), Err(Error::Decrypt));
        assert_eq!(ti.open(1, &tr.seal(1, b"down")).unwrap(), b"down");
    }

    /// The counter of a stream gives the same bytes as the explicit counter of the vector.
    #[test]
    fn the_stream_counter_seals_as_the_explicit_counter() {
        let mut i = Handshake::new(true, PSK, EI);
        let mut r = Handshake::new(false, PSK, ER);
        r.read_message(&i.write_message(b"hello").unwrap()).unwrap();
        i.read_message(&r.write_message(b"world").unwrap()).unwrap();
        let (mut ti, mut tr) = (i.into_transport().unwrap(), r.into_transport().unwrap());
        let mut frame = Vec::new();
        for _ in 0..5 {
            ti.send.seal_frame(b"", &mut frame).unwrap();
            tr.recv.open_in(&[], &mut frame[2..]).unwrap();
        }
        ti.send.seal_frame(b"frame", &mut frame).unwrap();
        assert_eq!(frame[2..], unhex(F5)[..]);
        let n = tr.recv.open_in(&[], &mut frame[2..]).unwrap();
        assert_eq!(&frame[2..2 + n], b"frame");
    }

    fn open(psk_i: &[u8; KEY_LEN], psk_r: &[u8; KEY_LEN]) -> io::Result<(Transport, Transport)> {
        let (init, m1) = Initiator::start(psk_i, b"prologue", 7)?;
        let (resp, m2, time_ms) = respond(psk_r, b"prologue", &m1)?;
        assert_eq!(time_ms, 7);
        Ok((init.finish(&m2)?, resp))
    }

    #[test]
    fn both_sides_derive_the_same_keys_each_way() {
        let (mut a, mut b) = open(&PSK, &PSK).unwrap();
        for _ in 0..3 {
            let mut frame = Vec::new();
            a.send.seal_frame(b"to the responder", &mut frame).unwrap();
            assert_eq!(&frame[..2], &((16 + TAG_LEN) as u16).to_be_bytes());
            let n = b.recv.open_in(&[], &mut frame[2..]).unwrap();
            assert_eq!(&frame[2..2 + n], b"to the responder");
            b.send.seal_frame(b"back", &mut frame).unwrap();
            let n = a.recv.open_in(&[], &mut frame[2..]).unwrap();
            assert_eq!(&frame[2..2 + n], b"back");
        }
    }

    #[test]
    fn a_responder_with_another_key_refuses_the_first_message() {
        let (_, m1) = Initiator::start(&PSK, b"p", 7).unwrap();
        let err = respond(&[8u8; KEY_LEN], b"p", &m1).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn another_prologue_is_refused() {
        let (_, m1) = Initiator::start(&PSK, b"wire", 7).unwrap();
        assert!(respond(&PSK, b"call", &m1).is_err());
    }

    #[test]
    fn a_tampered_handshake_is_refused_on_both_sides() {
        let (_, mut m1) = Initiator::start(&PSK, b"p", 7).unwrap();
        m1[3] ^= 1;
        assert!(respond(&PSK, b"p", &m1).is_err());
        let (init, m1) = Initiator::start(&PSK, b"p", 7).unwrap();
        let (_, mut m2, _) = respond(&PSK, b"p", &m1).unwrap();
        m2[HANDSHAKE_LEN - 1] ^= 1;
        assert!(init.finish(&m2).is_err());
    }

    #[test]
    fn a_tampered_or_replayed_message_is_refused() {
        let (mut a, mut b) = open(&PSK, &PSK).unwrap();
        let mut frame = Vec::new();
        a.send.seal_frame(b"payload", &mut frame).unwrap();
        let mut tampered = frame.clone();
        tampered[4] ^= 0x80;
        assert_eq!(
            b.recv.open_in(&[], &mut tampered[2..]).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let mut good = frame.clone();
        assert!(b.recv.open_in(&[], &mut good[2..]).is_ok());
        let mut replay = frame;
        assert!(b.recv.open_in(&[], &mut replay[2..]).is_err());
    }

    #[test]
    fn each_connection_has_its_own_keys() {
        let (mut a1, _) = open(&PSK, &PSK).unwrap();
        let (_, mut b2) = open(&PSK, &PSK).unwrap();
        let mut frame = Vec::new();
        a1.send.seal_frame(b"x", &mut frame).unwrap();
        assert!(b2.recv.open_in(&[], &mut frame[2..]).is_err());
    }

    #[test]
    fn a_short_or_early_message_is_refused() {
        let mut r = Handshake::new(false, PSK, ER);
        assert_eq!(r.read_message(&[0; 10]), Err(Error::Short));
        let mut i = Handshake::new(true, PSK, EI);
        assert_eq!(i.read_message(&[0; 64]), Err(Error::Order));
    }

    #[test]
    fn an_ephemeral_key_of_low_order_is_refused() {
        let mut i = Handshake::new(true, PSK, EI);
        i.write_message(b"").unwrap();
        let m2 = [0u8; HANDSHAKE_LEN];
        assert_eq!(i.read_message(&m2), Err(Error::Key));
    }
}
