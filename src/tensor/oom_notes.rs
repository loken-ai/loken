//! What the work of each owner noted about the cards it ran out of memory on, and the one
//! classifier of an out-of-memory error.
//!
//! The runtime notes an error where it raises it, and placement reads the notes to retry.

use std::sync::Mutex;

/// The owner of the pressure the media engines raise and read.
pub const SHARED: &str = "";

/// What the work of one owner noted about the cards it ran out of memory on.
#[derive(Default)]
pub struct OomNotes {
    /// The card that last ran out of memory, until a recovery takes it.
    pub last_card: Option<usize>,
    /// What the work that last ran out on each card lacked there, in bytes.
    pub shortfall: Vec<(usize, u64)>,
    /// What the work that last ran out on each card needed there, in bytes.
    pub need: Vec<(usize, u64)>,
    /// The bytes of one block of the component last placed on each card.
    pub block: Vec<(usize, u64)>,
}

impl OomNotes {
    /// Whether the owner has noted nothing.
    pub fn is_empty(&self) -> bool {
        self.last_card.is_none()
            && self.shortfall.is_empty()
            && self.need.is_empty()
            && self.block.is_empty()
    }
}

/// The out-of-memory notes of each owner.
/// Work on a thread outside any owner's scope notes under [`SHARED`].
static OOM_NOTES: Mutex<Vec<(String, OomNotes)>> = Mutex::new(Vec::new());

thread_local! {
    /// The owner the work on this thread notes its out-of-memory errors under.
    static NOTES_OWNER: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The scope of [`notes_of`]: the thread's previous owner comes back when it drops.
pub struct NotesScope {
    previous: Option<String>,
}

impl Drop for NotesScope {
    fn drop(&mut self) {
        let previous = self.previous.take();
        NOTES_OWNER.with(|o| *o.borrow_mut() = previous);
    }
}

/// Makes the work on this thread note its out-of-memory errors under `owner` until the scope
/// drops.
#[must_use = "the scope ends when it drops"]
pub fn notes_of(owner: &str) -> NotesScope {
    let previous = NOTES_OWNER.with(|o| o.borrow_mut().replace(owner.to_string()));
    NotesScope { previous }
}

/// The owner the work on this thread notes under, [`SHARED`] outside any scope.
/// A thread a pass fans out to enters this owner with [`notes_of`].
pub fn notes_owner() -> String {
    NOTES_OWNER.with(|o| o.borrow().clone().unwrap_or_else(|| SHARED.to_string()))
}

/// `f`, made to note under the owner of the thread that wraps it, on whatever thread it runs.
/// A pass wraps the work it fans out to other threads.
pub fn carry_notes<R>(f: impl FnOnce() -> R) -> impl FnOnce() -> R {
    let owner = NOTES_OWNER.with(|o| o.borrow().clone());
    move || {
        let _scope = owner.as_deref().map(notes_of);
        f()
    }
}

/// Runs `f` on the notes of `owner`, made when absent; owners left with none are dropped.
pub fn with_notes<T>(owner: &str, f: impl FnOnce(&mut OomNotes) -> T) -> T {
    let mut table = OOM_NOTES.lock().unwrap_or_else(|e| e.into_inner());
    let i = match table.iter().position(|(o, _)| o == owner) {
        Some(i) => i,
        None => {
            table.push((owner.to_string(), OomNotes::default()));
            table.len() - 1
        }
    };
    let out = f(&mut table[i].1);
    table.retain(|(_, n)| !n.is_empty());
    out
}

/// What `read` finds in the notes of `owner`, else in the notes made outside any scope.
/// The notes of another owner are never read.
pub fn read_notes<T>(owner: &str, read: impl Fn(&mut OomNotes) -> Option<T>) -> Option<T> {
    with_notes(owner, &read).or_else(|| match owner {
        SHARED => None,
        _ => with_notes(SHARED, &read),
    })
}

/// Notes that card `card` ran out of memory for the thread's owner.
pub fn note_card_oom(card: usize) {
    with_notes(&notes_owner(), |n| n.last_card = Some(card));
}

/// Whether an error is the card running out of memory, whatever layer raised it. The one
/// classifier: every caller that branches on memory pressure asks this.
pub fn is_out_of_memory<E: std::fmt::Display + ?Sized>(err: &E) -> bool {
    let s = err.to_string().to_ascii_lowercase();
    s.contains("out of memory")
        || s.contains("out_of_memory")
        // The substrate's `[oom]` marker, and the word on its own.
        || s.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "oom")
        // cuBLAS and cuDNN report their workspace and handle allocations with a status of
        // their own.
        || s.contains("alloc_failed")
        || s.contains("alloc failed")
}
