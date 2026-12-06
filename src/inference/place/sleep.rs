//! Sleep mode: an idle model's weights wait in host memory instead of on disk.
//!
//! A sleeping model holds an image of the files its load reads: each file mapped, every page
//! read in and locked when the system lets the process lock it.
//! The card memory is released as for an unload.
//! The next load maps the same files and finds their pages in memory, so waking reads no disk.
//!
//! The image is taken only when the files fit the host budget that every host spill is admitted
//! against. A model that does not fit is unloaded.
//!
//! An image gives way to live work: a load, the state cache, the host needs of a model that runs.
//! The oldest image goes first.
//! A model whose image went loads from disk when it is asked for.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

/// Whether an image of `image_bytes` fits the host.
///
/// `budget` is the host budget now, and `held_unpinned` the bytes that other images hold without
/// the lock: their pages already count as available, so they must fit beside the new one.
/// Locked images are already out of the budget.
pub fn fits(image_bytes: u64, budget: u64, held_unpinned: u64) -> bool {
    image_bytes
        .checked_add(held_unpinned)
        .is_some_and(|need| need <= budget)
}

/// The files of a sleeping model, resident in host memory.
pub struct SleepImage {
    maps: Vec<memmap2::Mmap>,
    /// Why the pages are not locked in memory, `None` when every file's are.
    unpinned: Option<String>,
    /// The order the image was taken in: a lower number is older.
    taken: u64,
}

impl SleepImage {
    /// Map each of `paths`, read every page in and lock them in memory when the system allows.
    ///
    /// An empty file holds no page and is left out.
    /// A file the system does not let the process lock is named, with the error, in
    /// [`Self::unpinned`], and logged.
    pub fn capture(paths: &[PathBuf]) -> std::io::Result<Self> {
        let mut maps = Vec::with_capacity(paths.len());
        let mut unpinned = None;
        for path in paths {
            let file = std::fs::File::open(path)?;
            if file.metadata()?.len() == 0 {
                continue;
            }
            // Safety: the map is read only, and a checkpoint file is not written while it is served.
            let map = unsafe { memmap2::MmapOptions::new().populate().map(&file)? };
            if let Err(e) = pin(&map) {
                let why = format!("{} is not locked in memory: {e}", path.display());
                tracing::warn!("sleep: {why}; its pages may be read from disk at the wake");
                unpinned.get_or_insert(why);
            }
            maps.push(map);
        }
        Ok(Self {
            maps,
            unpinned,
            taken: 0,
        })
    }

    /// Bytes the image holds.
    pub fn bytes(&self) -> u64 {
        self.maps.iter().map(|m| m.len() as u64).sum()
    }

    /// Whether the pages of every file are locked in memory.
    pub fn pinned(&self) -> bool {
        self.unpinned.is_none()
    }

    /// Why the pages of a file are not locked in memory, `None` when every file's are.
    pub fn unpinned(&self) -> Option<&str> {
        self.unpinned.as_deref()
    }
}

/// Locks the pages of `map` in memory.
///
/// A lock refused for the limit of locked memory is tried once more with the soft limit raised
/// to the hard limit the process has.
#[cfg(unix)]
fn pin(map: &memmap2::Mmap) -> std::io::Result<()> {
    let lock = || {
        // Safety: the range is the whole live mapping.
        match unsafe { libc::mlock(map.as_ptr().cast(), map.len()) } {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        }
    };
    let refused = match lock() {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    if !matches!(
        refused.raw_os_error(),
        Some(libc::ENOMEM) | Some(libc::EAGAIN)
    ) {
        return Err(refused);
    }
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // Safety: the call fills the structure it is given.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0
        || limit.rlim_cur >= limit.rlim_max
    {
        return Err(refused);
    }
    limit.rlim_cur = limit.rlim_max;
    // Safety: a soft limit raised to the hard limit the process already has.
    if unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &limit) } != 0 {
        return Err(refused);
    }
    lock()
}

/// Locks nothing: the system has no page lock the process can ask for.
#[cfg(not(unix))]
fn pin(_map: &memmap2::Mmap) -> std::io::Result<()> {
    Err(std::io::Error::other("this system does not lock pages"))
}

/// The images that give way to `needed` bytes, oldest first, from `images`: each image's id, the
/// order it was taken in and its bytes.
/// Images go until their bytes reach `needed`.
pub fn give_way_order(images: &[(String, u64, u64)], needed: u64) -> Vec<String> {
    let mut by_age: Vec<&(String, u64, u64)> = images.iter().collect();
    by_age.sort_by_key(|(_, taken, _)| *taken);
    let mut freed = 0u64;
    let mut order = Vec::new();
    for (id, _, bytes) in by_age {
        if freed >= needed {
            break;
        }
        freed = freed.saturating_add(*bytes);
        order.push(id.clone());
    }
    order
}

/// The sleeping models by id.
#[derive(Default)]
pub struct Sleepers {
    images: Mutex<HashMap<String, SleepImage>>,
    /// The order the next image is taken in.
    next: std::sync::atomic::AtomicU64,
}

impl Sleepers {
    fn images(&self) -> std::sync::MutexGuard<'_, HashMap<String, SleepImage>> {
        self.images.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bytes held by images whose pages are not locked.
    fn held_unpinned(&self) -> u64 {
        self.images()
            .values()
            .filter(|i| !i.pinned())
            .map(SleepImage::bytes)
            .sum()
    }

    /// Put the model `id` to sleep on the files its load reads.
    ///
    /// Returns the bytes held and, when they are not locked in memory, why.
    /// Returns `None` when the files do not fit the host or one cannot be read: the caller
    /// unloads the model.
    pub fn sleep(&self, id: &str, files: &[PathBuf]) -> Option<(u64, Option<String>)> {
        let mut size = 0u64;
        for file in files {
            size = size.checked_add(std::fs::metadata(file).ok()?.len())?;
        }
        let budget = crate::inference::place::layer_executor::host_spill_budget_bytes();
        if !fits(size, budget, self.held_unpinned()) {
            return None;
        }
        let mut image = SleepImage::capture(files).ok()?;
        image.taken = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let held = (image.bytes(), image.unpinned().map(str::to_string));
        self.images().insert(id.to_string(), image);
        Some(held)
    }

    /// Whether the model `id` sleeps.
    pub fn sleeping(&self, id: &str) -> bool {
        self.images().contains_key(id)
    }

    /// Let the image of the model `id` go. Returns whether one was held.
    pub fn release(&self, id: &str) -> bool {
        self.images().remove(id).is_some()
    }

    /// Bytes all the images hold.
    pub fn held(&self) -> u64 {
        self.images().values().map(SleepImage::bytes).sum()
    }

    /// Let the oldest images go until they gave back `needed` bytes, or none is left.
    /// Returns the bytes they held.
    /// Each image that goes logs one line.
    pub fn give_way(&self, needed: u64) -> u64 {
        let mut images = self.images();
        let held: Vec<(String, u64, u64)> = images
            .iter()
            .map(|(id, image)| (id.clone(), image.taken, image.bytes()))
            .collect();
        let mut freed = 0u64;
        for id in give_way_order(&held, needed) {
            let Some(image) = images.remove(&id) else {
                continue;
            };
            let bytes = image.bytes();
            drop(image);
            freed = freed.saturating_add(bytes);
            tracing::info!(
                "Model {id} no longer sleeps: its {} MB image in host memory gives way to {} MB \
                 needed, it loads from disk when asked",
                bytes / 1_000_000,
                needed / 1_000_000
            );
        }
        freed
    }
}

/// Bytes of the file at `path` whose pages sit in host memory.
#[cfg(all(test, unix))]
pub(crate) fn resident_bytes(path: &std::path::Path) -> u64 {
    let file = std::fs::File::open(path).unwrap();
    if file.metadata().unwrap().len() == 0 {
        return 0;
    }
    // Safety: a read only map, queried and dropped here.
    let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
    // Safety: the page size is a constant of the system.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut pages = vec![0u8; map.len().div_ceil(page)];
    // Safety: the vector has a byte per page of the live map.
    let rc = unsafe { libc::mincore(map.as_ptr() as *mut _, map.len(), pages.as_mut_ptr()) };
    assert_eq!(rc, 0, "mincore on {}", path.display());
    let held = pages.iter().filter(|p| **p & 1 == 1).count() as u64 * page as u64;
    held.min(map.len() as u64)
}

/// Write the file at `path` back to disk and ask the system to drop its pages from memory.
///
/// Pages that a map holds or that are locked stay.
#[cfg(all(test, unix))]
pub(crate) fn forget(path: &std::path::Path) {
    use std::os::unix::io::AsRawFd;
    let file = std::fs::File::open(path).unwrap();
    file.sync_all().unwrap();
    // Safety: advice on an open descriptor.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_that_fits_the_budget_sleeps() {
        assert!(fits(10, 10, 0));
        assert!(fits(4, 10, 6));
    }

    #[test]
    fn an_image_beyond_the_budget_does_not_sleep() {
        assert!(!fits(11, 10, 0));
        assert!(!fits(5, 10, 6));
        assert!(!fits(u64::MAX, u64::MAX, 1));
    }

    const MB: u64 = 1_000_000;

    /// The images of the incident: a 26 GB image taken first, an 18.5 GB image taken after it.
    fn incident() -> Vec<(String, u64, u64)> {
        vec![
            ("qwen3-coder:30b".to_string(), 1, 18_556 * MB),
            ("coder-26gb".to_string(), 0, 26_000 * MB),
        ]
    }

    /// The oldest image gives way first, and only as many as the need asks.
    #[test]
    fn the_oldest_image_gives_way_first() {
        assert_eq!(
            give_way_order(&incident(), 1),
            vec!["coder-26gb".to_string()]
        );
        assert_eq!(
            give_way_order(&incident(), 26_000 * MB),
            vec!["coder-26gb".to_string()]
        );
        assert_eq!(
            give_way_order(&incident(), 30_000 * MB),
            vec!["coder-26gb".to_string(), "qwen3-coder:30b".to_string()]
        );
        assert!(give_way_order(&incident(), 0).is_empty());
        assert_eq!(give_way_order(&incident(), u64::MAX).len(), 2);
        assert!(give_way_order(&[], 1).is_empty());
    }

    /// Images given way leave the sleepers, oldest first, and report the bytes they held.
    #[test]
    fn images_give_way_oldest_first() {
        let dir = crate::test_dir("loken-sleep-way");
        std::fs::create_dir_all(&dir).unwrap();
        let (old, new) = (dir.join("old.gguf"), dir.join("new.gguf"));
        std::fs::write(&old, vec![1u8; 40_000]).unwrap();
        std::fs::write(&new, vec![2u8; 30_000]).unwrap();
        let sleepers = Sleepers::default();
        sleepers.sleep("old", &[old]).expect("small files fit");
        sleepers
            .sleep("new", std::slice::from_ref(&new))
            .expect("small files fit");
        assert_eq!(sleepers.held(), 70_000);
        assert_eq!(sleepers.give_way(1), 40_000);
        assert!(!sleepers.sleeping("old"));
        assert!(sleepers.sleeping("new"));
        assert_eq!(sleepers.give_way(1), 30_000);
        assert_eq!(sleepers.give_way(1), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn files_are_held_and_released() {
        let dir = crate::test_dir("loken-sleep");
        std::fs::create_dir_all(&dir).unwrap();
        let files = [dir.join("a.gguf"), dir.join("b.gguf"), dir.join("empty")];
        std::fs::write(&files[0], vec![7u8; 100_000]).unwrap();
        std::fs::write(&files[1], vec![9u8; 30_000]).unwrap();
        std::fs::write(&files[2], b"").unwrap();
        let sleepers = Sleepers::default();
        let (bytes, _) = sleepers.sleep("m", &files).expect("small files fit");
        assert_eq!(bytes, 130_000);
        assert!(sleepers.sleeping("m"));
        assert!(sleepers.release("m"));
        assert!(!sleepers.sleeping("m"));
        assert!(sleepers.sleep("m", &[dir.join("absent")]).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
