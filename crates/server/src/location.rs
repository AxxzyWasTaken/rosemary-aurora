//! Where a server listens.
//!
//! One server per prefix, as one wineserver per Wine prefix: processes in
//! different prefixes are different machines and must not see each other.
//! The socket is named for the prefix directory's device and inode rather than
//! its path, so two spellings of one prefix meet the same server and a prefix
//! moved elsewhere does not.

use std::ffi::OsStr;
use std::io;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Component, Path, PathBuf};

/// The mode Rosemary creates its directories with: this user's alone.
const PRIVATE_MODE: u32 = 0o700;
/// Group and other permission bits, none of which a trusted directory has.
const SHARED_BITS: u32 = 0o077;

/// Where this user's runtime directory for Rosemary is.
///
/// Only a path: nothing found there is trusted until [`prepare`] has checked
/// it, since anyone able to listen on a socket in it would be the server.
pub fn runtime_directory() -> PathBuf {
    runtime_directory_from(std::env::var_os("XDG_RUNTIME_DIR").as_deref())
}

fn runtime_directory_from(xdg: Option<&OsStr>) -> PathBuf {
    // Per the XDG Base Directory Specification, ignore empty or relative paths.
    match xdg.map(Path::new).filter(|path| path.is_absolute()) {
        Some(runtime) => runtime.join("rosemary"),
        None => fallback_base(),
    }
}

/// macOS gives each user a private temporary directory; a shared `/tmp` is
/// only the last resort, and [`prepare`] refuses one another user got to first.
#[cfg(target_vendor = "apple")]
fn fallback_base() -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    let mut buf = vec![0u8; libc::PATH_MAX as usize];
    // SAFETY: `buf` is writable for the length passed.
    let len = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_TEMP_DIR,
            buf.as_mut_ptr().cast(),
            buf.len(),
        )
    };
    // `len` counts the NUL; 0 is failure, and more than `buf` a truncation.
    if len == 0 || len > buf.len() {
        return shared_tmp_base();
    }
    PathBuf::from(std::ffi::OsStr::from_bytes(&buf[..len - 1])).join("rosemary")
}

#[cfg(not(target_vendor = "apple"))]
fn fallback_base() -> PathBuf {
    shared_tmp_base()
}

fn shared_tmp_base() -> PathBuf {
    // SAFETY: `getuid` has no preconditions.
    PathBuf::from(format!("/tmp/rosemary-{}", unsafe { libc::getuid() }))
}

/// `name` in the runtime directory, made and checked by [`prepare`].
pub fn private_runtime_directory(name: &str) -> io::Result<PathBuf> {
    private_runtime_directory_in(name, &runtime_directory())
}

fn private_runtime_directory_in(name: &str, runtime: &Path) -> io::Result<PathBuf> {
    if Path::new(name).is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name} is not relative to the runtime directory"),
        ));
    }
    let directory = runtime.join(name);
    prepare_in(&directory, runtime)?;
    Ok(directory)
}

/// The directory a server for `domain` keeps its socket and lock in; `None`
/// is the processes that run outside any prefix.
pub fn directory_for(domain: Option<&Path>) -> PathBuf {
    directory_for_in(domain, &runtime_directory())
}

fn directory_for_in(domain: Option<&Path>, runtime: &Path) -> PathBuf {
    let leaf = match domain.and_then(|dir| std::fs::metadata(dir).ok()) {
        Some(meta) => format!("server-{:x}-{:x}", meta.dev(), meta.ino()),
        None => "server-host".to_string(),
    };
    runtime.join(leaf)
}

pub fn socket_in(directory: &Path) -> PathBuf {
    directory.join("socket")
}

pub fn lock_in(directory: &Path) -> PathBuf {
    directory.join("lock")
}

/// Make `directory`, or find it already made, and refuse it unless it is this
/// user's alone. Inside the runtime directory every level from the runtime
/// directory down is checked, so none can be swapped from outside; a directory
/// elsewhere was chosen by the user, who answers for its parents.
pub fn prepare(directory: &Path) -> io::Result<()> {
    prepare_in(directory, &runtime_directory())
}

fn prepare_in(directory: &Path, runtime: &Path) -> io::Result<()> {
    match directory.strip_prefix(runtime) {
        Ok(inner) => {
            // Validate components before creating anything so a rejected path
            // leaves no partial directories behind.
            let mut parts = Vec::new();
            for part in inner.components() {
                match part {
                    Component::CurDir => {}
                    Component::Normal(name) => parts.push(name),
                    Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "{} contains a disallowed path component under runtime directory",
                                directory.display()
                            ),
                        ));
                    }
                }
            }
            let mut level = runtime.to_path_buf();
            ensure_private(&level)?;
            for name in parts {
                level.push(name);
                ensure_private(&level)?;
            }
        }
        Err(_) => {
            if let Some(parent) = directory.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            ensure_private(directory)?;
        }
    }
    Ok(())
}

/// Create `directory` private, or check that the one already there is: a real
/// directory, not a link, owned by this user, and closed to everyone else.
fn ensure_private(directory: &Path) -> io::Result<()> {
    match std::fs::DirBuilder::new()
        .mode(PRIVATE_MODE)
        .create(directory)
    {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    let meta = std::fs::symlink_metadata(directory)?;
    // SAFETY: `getuid` has no preconditions.
    let me = unsafe { libc::getuid() };
    let problem = if !meta.file_type().is_dir() {
        "is not a directory"
    } else if meta.uid() != me {
        "belongs to another user"
    } else if meta.mode() & SHARED_BITS != 0 {
        "is open to other users"
    } else {
        return Ok(());
    };
    Err(io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("{} {problem}", directory.display()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("rosemary-location-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct RemoveOnDrop(PathBuf);

    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn runtime_directory_uses_absolute_xdg_runtime_dir() {
        let dir = runtime_directory_from(Some(OsStr::new("/run/user/1000")));
        assert_eq!(dir, PathBuf::from("/run/user/1000/rosemary"));
    }

    #[test]
    fn runtime_directory_falls_back_when_xdg_is_unset_empty_or_relative() {
        let fallback = fallback_base();
        assert_eq!(runtime_directory_from(None), fallback);
        assert_eq!(runtime_directory_from(Some(OsStr::new(""))), fallback);
        assert_eq!(
            runtime_directory_from(Some(OsStr::new("relative/runtime"))),
            fallback
        );
        assert_eq!(
            runtime_directory_from(Some(OsStr::new("./runtime"))),
            fallback
        );
        #[cfg(not(target_vendor = "apple"))]
        {
            // SAFETY: `getuid` has no preconditions.
            let expected = PathBuf::from(format!("/tmp/rosemary-{}", unsafe { libc::getuid() }));
            assert_eq!(fallback, expected);
        }
    }

    #[test]
    fn socket_and_lock_live_under_the_server_directory() {
        let dir = Path::new("/run/user/1000/rosemary/server-host");
        assert_eq!(
            socket_in(dir),
            PathBuf::from("/run/user/1000/rosemary/server-host/socket")
        );
        assert_eq!(
            lock_in(dir),
            PathBuf::from("/run/user/1000/rosemary/server-host/lock")
        );
    }

    #[test]
    fn directory_for_host_and_missing_domain_use_server_host() {
        let scratch = Scratch::new("domain-missing");
        let runtime = scratch.path().join("rosemary");
        assert_eq!(
            directory_for_in(None, &runtime),
            runtime.join("server-host")
        );
        let missing = scratch.path().join("does-not-exist");
        assert_eq!(
            directory_for_in(Some(&missing), &runtime),
            runtime.join("server-host")
        );
    }

    #[test]
    fn directory_for_domain_keys_by_device_and_inode() {
        let scratch = Scratch::new("domain-inode");
        let runtime = scratch.path().join("rosemary");
        let prefix = scratch.path().join("prefix-a");
        let other = scratch.path().join("prefix-b");
        let alias = scratch.path().join("prefix-link");
        std::fs::create_dir(&prefix).unwrap();
        std::fs::create_dir(&other).unwrap();
        std::os::unix::fs::symlink(&prefix, &alias).unwrap();

        let meta = std::fs::metadata(&prefix).unwrap();
        let expected = runtime.join(format!("server-{:x}-{:x}", meta.dev(), meta.ino()));
        assert_eq!(directory_for_in(Some(&prefix), &runtime), expected);
        assert_eq!(directory_for_in(Some(&alias), &runtime), expected);
        assert_ne!(directory_for_in(Some(&other), &runtime), expected);
    }

    #[test]
    fn private_runtime_directory_creates_a_private_subdirectory() {
        let scratch = Scratch::new("private-sub");
        let runtime = scratch.path().join("rosemary");
        let dir = private_runtime_directory_in("mach", &runtime).unwrap();
        assert_eq!(dir, runtime.join("mach"));
        assert_eq!(std::fs::metadata(&runtime).unwrap().mode() & 0o777, 0o700);
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
    }

    #[test]
    fn private_runtime_directory_refuses_escape_paths() {
        let scratch = Scratch::new("private-escape");
        let runtime = scratch.path().join("rosemary");
        let outside = scratch.path().join("outside");

        let err = private_runtime_directory_in("../outside", &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!runtime.exists());
        assert!(!outside.exists());

        let err = private_runtime_directory_in(outside.to_str().unwrap(), &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!outside.exists());
    }

    #[test]
    fn a_runtime_directory_others_can_write_is_refused() {
        let parent = Scratch::new("open");
        let directory = parent.path().join("server");
        std::fs::create_dir(&directory).unwrap();
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o777)).unwrap();
        let error = prepare(&directory).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn group_or_other_permission_bits_are_refused() {
        let parent = Scratch::new("shared-bits");
        for (name, mode) in [("group", 0o750), ("other", 0o701)] {
            let directory = parent.path().join(name);
            std::fs::create_dir(&directory).unwrap();
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(mode)).unwrap();
            let error = prepare(&directory).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        }
    }

    #[test]
    fn a_runtime_directory_that_is_a_symlink_is_refused() {
        let parent = Scratch::new("link");
        let target = parent.path().join("elsewhere");
        std::fs::create_dir(&target).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o700)).unwrap();
        let directory = parent.path().join("server");
        std::os::unix::fs::symlink(&target, &directory).unwrap();
        let error = prepare(&directory).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn a_regular_file_at_the_target_is_refused() {
        let parent = Scratch::new("file-target");
        let file = parent.path().join("server");
        std::fs::write(&file, b"not a directory").unwrap();
        let error = prepare(&file).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn a_private_directory_already_there_is_accepted() {
        let parent = Scratch::new("again");
        let directory = parent.path().join("server");
        prepare(&directory).unwrap();
        prepare(&directory).unwrap();
    }

    #[test]
    fn a_custom_directory_leaves_its_parent_permissions_alone() {
        let parent = Scratch::new("parent-perms");
        std::fs::set_permissions(parent.path(), std::fs::Permissions::from_mode(0o750)).unwrap();
        let directory = parent.path().join("server");
        prepare(&directory).unwrap();
        assert_eq!(
            std::fs::metadata(parent.path()).unwrap().mode() & 0o777,
            0o750
        );
        assert_eq!(std::fs::metadata(&directory).unwrap().mode() & 0o777, 0o700);
    }

    #[test]
    fn a_bare_relative_directory_is_prepared_without_empty_parent_error() {
        let scratch = Scratch::new("bare-runtime");
        let runtime = scratch.path().join("rosemary");
        let bare = RemoveOnDrop(PathBuf::from(format!(
            "rosemary-location-bare-{}",
            std::process::id()
        )));
        let _ = std::fs::remove_dir_all(&bare.0);
        assert_eq!(bare.0.parent(), Some(Path::new("")));

        prepare_in(&bare.0, &runtime).unwrap();
        assert_eq!(std::fs::metadata(&bare.0).unwrap().mode() & 0o777, 0o700);
        prepare_in(&bare.0, &runtime).unwrap();
    }

    #[test]
    fn preparing_inside_runtime_creates_every_level_private() {
        let scratch = Scratch::new("in-runtime-ok");
        let runtime = scratch.path().join("rosemary");
        let nested = runtime.join("a/b");
        prepare_in(&nested, &runtime).unwrap();
        for level in [&runtime, &runtime.join("a"), &nested] {
            assert_eq!(std::fs::metadata(level).unwrap().mode() & 0o777, 0o700);
        }
    }

    #[test]
    fn an_open_runtime_root_or_intermediate_directory_is_refused() {
        let scratch = Scratch::new("in-runtime-open");

        let bad_root = scratch.path().join("bad-root");
        std::fs::create_dir(&bad_root).unwrap();
        std::fs::set_permissions(&bad_root, std::fs::Permissions::from_mode(0o755)).unwrap();
        let err = prepare_in(&bad_root.join("a/b"), &bad_root).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(!bad_root.join("a").exists());

        let runtime = scratch.path().join("good-root");
        std::fs::create_dir(&runtime).unwrap();
        std::fs::set_permissions(&runtime, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mid = runtime.join("mid");
        std::fs::create_dir(&mid).unwrap();
        std::fs::set_permissions(&mid, std::fs::Permissions::from_mode(0o750)).unwrap();
        let err = prepare_in(&mid.join("leaf"), &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(!mid.join("leaf").exists());
    }

    #[test]
    fn a_symlink_at_runtime_root_or_intermediate_level_is_refused() {
        let scratch = Scratch::new("in-runtime-link");
        let target = scratch.path().join("target");
        std::fs::create_dir(&target).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o700)).unwrap();

        let linked_root = scratch.path().join("linked-root");
        std::os::unix::fs::symlink(&target, &linked_root).unwrap();
        let err = prepare_in(&linked_root.join("leaf"), &linked_root).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(!target.join("leaf").exists());

        let runtime = scratch.path().join("real-root");
        std::fs::create_dir(&runtime).unwrap();
        std::fs::set_permissions(&runtime, std::fs::Permissions::from_mode(0o700)).unwrap();
        let linked_mid = runtime.join("mid");
        std::os::unix::fs::symlink(&target, &linked_mid).unwrap();
        let err = prepare_in(&linked_mid.join("leaf"), &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(!target.join("leaf").exists());
    }

    #[test]
    fn a_regular_file_at_an_intermediate_runtime_level_is_refused() {
        let scratch = Scratch::new("in-runtime-file");
        let runtime = scratch.path().join("rosemary");
        std::fs::create_dir(&runtime).unwrap();
        std::fs::set_permissions(&runtime, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mid = runtime.join("mid");
        std::fs::write(&mid, b"file").unwrap();
        let err = prepare_in(&mid.join("leaf"), &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn parent_dir_components_under_runtime_are_refused() {
        let scratch = Scratch::new("in-runtime-dotdot");
        let runtime = scratch.path().join("rosemary");

        let direct = runtime.join("../escape");
        let err = prepare_in(&direct, &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!runtime.exists());
        assert!(!scratch.path().join("escape").exists());

        let nested = runtime.join("sub/../other");
        let err = prepare_in(&nested, &runtime).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!runtime.exists());
        assert!(!runtime.join("sub").exists());
    }

    #[test]
    fn cur_dir_components_under_runtime_are_skipped() {
        let scratch = Scratch::new("in-runtime-curdir");
        let runtime = scratch.path().join("rosemary");

        prepare_in(&runtime.join("."), &runtime).unwrap();
        assert_eq!(std::fs::metadata(&runtime).unwrap().mode() & 0o777, 0o700);

        prepare_in(&runtime.join("./a/./b"), &runtime).unwrap();
        assert_eq!(
            std::fs::metadata(runtime.join("a")).unwrap().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(runtime.join("a/b")).unwrap().mode() & 0o777,
            0o700
        );
    }
}
