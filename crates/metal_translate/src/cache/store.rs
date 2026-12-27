use super::*;

/// The directory this build's entries live in, or `None` where the cache is
/// disabled or the process has nowhere to put one.
pub(super) fn root() -> Option<&'static Path> {
    static ROOT: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
        let base = base_directory()?;
        // The version directory is named by a prefix of the digest: a full
        // one is 64 characters of path in front of every entry, and 64 bits
        // is far more than the number of builds a machine ever holds.
        let version = &CACHE_VERSION[..16];
        if std::env::var_os(KEEP_VARIABLE).is_none() {
            prune(&base, version);
        }
        let root = base.join(version);
        std::fs::create_dir_all(&root).ok()?;
        Some(root)
    });
    ROOT.as_deref()
}

pub(super) fn base_directory() -> Option<PathBuf> {
    base_directory_from(
        std::env::var_os(DIRECTORY_VARIABLE),
        std::env::var_os("XDG_CACHE_HOME"),
        std::env::var_os("HOME"),
    )
}

/// Where the cache lives, given the three variables which can name it.
///
/// Taking them as arguments keeps the choice testable: the process-wide root
/// is resolved once, so a test which set a variable could not observe it.
pub(super) fn base_directory_from(
    override_directory: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(directory) = override_directory {
        let disabled = matches!(directory.to_str(), Some("") | Some("0") | Some("off"));
        return (!disabled).then(|| PathBuf::from(directory));
    }
    if let Some(cache) = xdg_cache_home.filter(|value| !value.is_empty()) {
        return Some(PathBuf::from(cache).join("rosemary/metal-shaders"));
    }
    let home = home.filter(|value| !value.is_empty())?;
    Some(PathBuf::from(home).join(".cache/rosemary/metal-shaders"))
}

/// Remove the entries of every other build of this crate.
///
/// A cache keyed by crate content would otherwise keep one pack per build, and
/// a session which rebuilds the translator a dozen times leaves a dozen packs
/// behind. Set `ROSEMARY_SHADER_CACHE_KEEP` while bisecting, where two builds
/// are run in turn and each would otherwise discard the other's work.
pub(super) fn prune(base: &Path, version: &str) {
    let Ok(entries) = std::fs::read_dir(base) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name == version {
            continue;
        }
        // Only ever remove a directory this module could have created: a
        // 16-character hexadecimal name, and nothing a user put here.
        let Some(name) = name.to_str() else {
            continue;
        };
        if name.len() != 16 || !name.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            continue;
        }
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Entries are spread over 256 directories by the first byte of their key,
/// because a single directory of thousands of files is slow to open on some
/// filesystems and unpleasant to look at on all of them.
pub(super) fn entry_path(root: &Path, key: &[u8; 32]) -> PathBuf {
    let hex = sha256::hex32(key);
    let mut name = [0u8; 71];
    name[..64].copy_from_slice(&hex);
    name[64..].copy_from_slice(b".shader");
    // `hex32` emits ASCII hex digits and `.shader` is ASCII.
    let dir = std::str::from_utf8(&hex[..2]).expect("ascii hex");
    let file = std::str::from_utf8(&name).expect("ascii filename");
    let mut path = PathBuf::with_capacity(root.as_os_str().len() + 75);
    path.push(root);
    path.push(dir);
    path.push(file);
    path
}

pub(super) fn read_entry(path: &Path, key: &[u8; 32]) -> Option<TranslatedLibrary> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        // A miss is the common case and is not an error.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => {
            ERRORS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
    };
    match decode(&bytes, key) {
        Some(library) => Some(library),
        None => {
            // A truncated or corrupt entry is replaced rather than trusted.
            // Do not unlink it here: another process may have atomically
            // replaced it between our read and this decision.
            ERRORS.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

struct WriteJob {
    path: PathBuf,
    key: [u8; 32],
    library: Arc<TranslatedLibrary>,
}

struct PendingEntry {
    key: [u8; 32],
    library: Arc<TranslatedLibrary>,
}

struct WriterState {
    /// Lock-free count of entries currently queued for disk write. Warm cache
    /// hits skip `pending` locking entirely when this is zero.
    pending_count: AtomicUsize,
    pending: RwLock<HashMap<PathBuf, PendingEntry>>,
    control: Mutex<bool>,
    drained: Condvar,
}

struct Writer {
    sender: mpsc::Sender<WriteJob>,
    state: Arc<WriterState>,
}

pub(super) fn pending_entry(path: &Path, key: &[u8; 32]) -> Option<TranslatedLibrary> {
    let writer = writer_if_initialized()?;
    if writer.state.pending_count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let pending = writer
        .state
        .pending
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = pending.get(path)?;
    (entry.key == *key).then(|| (*entry.library).clone())
}

/// Queue an owned cache entry for the single disk writer.
///
/// Keeping the library in `pending` makes a second lookup a hit even before
/// the rename reaches disk. It also coalesces simultaneous writes of the same
/// key, while the worker's owned values make the caller's lifetime irrelevant.
pub(super) fn queue_entry(path: PathBuf, key: [u8; 32], library: &TranslatedLibrary) {
    let Some(writer) = writer() else {
        return;
    };
    let accepting = writer
        .state
        .control
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !*accepting {
        return;
    }
    let mut pending = writer
        .state
        .pending
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if pending.contains_key(&path) {
        return;
    }
    let library = Arc::new(library.clone());
    pending.insert(
        path.clone(),
        PendingEntry {
            key,
            library: Arc::clone(&library),
        },
    );
    writer.state.pending_count.fetch_add(1, Ordering::Release);
    if writer
        .sender
        .send(WriteJob {
            path: path.clone(),
            key,
            library,
        })
        .is_err()
    {
        if pending.remove(&path).is_some() {
            writer.state.pending_count.fetch_sub(1, Ordering::AcqRel);
        }
        drop(pending);
        ERRORS.fetch_add(1, Ordering::Relaxed);
        writer.state.drained.notify_all();
    }
    drop(accepting);
}

static WRITER: OnceLock<Option<Writer>> = OnceLock::new();

fn writer_if_initialized() -> Option<&'static Writer> {
    WRITER.get().and_then(Option::as_ref)
}

fn writer() -> Option<&'static Writer> {
    WRITER
        .get_or_init(|| {
            let (sender, receiver) = mpsc::channel();
            let state = Arc::new(WriterState {
                pending_count: AtomicUsize::new(0),
                pending: RwLock::new(HashMap::new()),
                control: Mutex::new(true),
                drained: Condvar::new(),
            });
            let worker_state = Arc::clone(&state);
            if std::thread::Builder::new()
                .name("metal:shader-cache".to_owned())
                .spawn(move || write_entries(receiver, &worker_state))
                .is_err()
            {
                ERRORS.fetch_add(1, Ordering::Relaxed);
                return None;
            }

            // A guest commonly terminates through libc's `exit`, which does
            // not unwind Rust frames. Drain there so a successful translation
            // queued just before exit is not silently lost.
            extern "C" fn flush_at_exit() {
                drain(true);
            }
            // SAFETY: the callback has C's required signature and touches only
            // process-lifetime state. The worker owns everything it writes.
            if unsafe { libc::atexit(flush_at_exit) } != 0 {
                ERRORS.fetch_add(1, Ordering::Relaxed);
            }
            Some(Writer { sender, state })
        })
        .as_ref()
}

fn write_entries(receiver: mpsc::Receiver<WriteJob>, state: &WriterState) {
    while let Ok(job) = receiver.recv() {
        if write_entry_inner(&job.path, &job.key, &job.library).is_some() {
            WRITES.fetch_add(1, Ordering::Relaxed);
        } else {
            ERRORS.fetch_add(1, Ordering::Relaxed);
        }
        let _control = state
            .control
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pending = state
            .pending
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pending.remove(&job.path).is_some() {
            state.pending_count.fetch_sub(1, Ordering::AcqRel);
        }
        let empty = pending.is_empty();
        drop(pending);
        if empty {
            state.drained.notify_all();
        }
    }
}

/// Wait until all cache writes queued so far have reached their final state.
///
/// Normal translation does not call this. It is useful to embedders before a
/// controlled shutdown, and the process exit handler uses its stopping form.
pub fn flush() {
    drain(false);
}

fn drain(stop: bool) {
    let Some(writer) = writer_if_initialized() else {
        return;
    };
    let mut accepting = writer
        .state
        .control
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if stop {
        *accepting = false;
    }
    while writer.state.pending_count.load(Ordering::Acquire) > 0 {
        accepting = writer
            .state
            .drained
            .wait(accepting)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

/// Write the entry through a temporary file in the same directory.
///
/// A reader must never see half an entry, and several processes may translate
/// the same library at once, so the file appears at its final name by a
/// rename, which is atomic within a filesystem, and never by being written in
/// place. Two writers of the same key write the same bytes, so whichever
/// rename lands last is correct.
///
/// No per-entry `fsync` is performed: every entry is verified against its
/// full SHA-256 payload digest on read, so a sudden power loss before page
/// cache writeback simply causes a safe retranslation instead of stalling
/// cold shader compilation behind hundreds of synchronous disk barriers.
pub(super) static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn write_entry_inner(path: &Path, key: &[u8; 32], library: &TranslatedLibrary) -> Option<()> {
    let directory = path.parent()?;
    let encoded = encode(key, library);
    let mut created_dir = false;
    let mut attempts = 0usize;
    let (temporary, mut file) = loop {
        let candidate = directory.join(format!(
            ".{}.{}.tmp",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !created_dir => {
                std::fs::create_dir_all(directory).ok()?;
                created_dir = true;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && attempts < 64 => {
                // Skip stale `.tmp` left behind by a crashed process with a reused PID.
                attempts += 1;
            }
            Err(_) => return None,
        }
    };
    if file.write_all(&encoded).is_err() {
        drop(file);
        let _ = std::fs::remove_file(&temporary);
        return None;
    }
    drop(file);
    if std::fs::rename(&temporary, path).is_err() {
        let _ = std::fs::remove_file(&temporary);
        return None;
    }
    Some(())
}
