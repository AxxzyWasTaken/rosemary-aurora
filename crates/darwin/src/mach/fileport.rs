//! Fileports: Mach send rights carrying an open file description, created by
//! `fileport_makeport` and turned back into descriptors by `fileport_makefd`.
//!
//! Chromium/QtWebEngine uses fileports to pass descriptors across processes
//! through `mach_msg` port descriptors instead of Unix socket `SCM_RIGHTS`.

use std::ffi::c_int;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;

use super::space::{self, Name, Right};

/// Insert a fileport send right for an owned descriptor, returning its port name.
pub fn adopt(fd: OwnedFd) -> Name {
    space::insert(Right::FilePort {
        fd: Arc::new(fd),
        refs: 1,
    })
}

/// The open file description behind `name`, if `name` is a fileport right.
pub fn lookup(name: Name) -> Option<Arc<OwnedFd>> {
    space::with_right(name, |right| match right {
        Right::FilePort { fd, .. } => Some(fd.clone()),
        _ => None,
    })
    .flatten()
}

/// `int fileport_makeport(int fd, fileport_t *portnamep)`.
///
/// Duplicates `fd` with `FD_CLOEXEC` so the fileport holds an independent
/// reference to the open file description even if the caller closes `fd`.
///
/// # Safety
///
/// `portnamep` must be null or writable.
pub unsafe extern "C" fn fileport_makeport(fd: c_int, portnamep: *mut Name) -> c_int {
    if portnamep.is_null() {
        crate::errno::set(libc::EFAULT);
        return -1;
    }
    // SAFETY: `F_DUPFD_CLOEXEC` validates `fd` and returns a new descriptor.
    let duped = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if duped < 0 {
        return -1;
    }
    // SAFETY: `duped` is a freshly allocated descriptor owned by this fileport.
    let owned = unsafe { OwnedFd::from_raw_fd(duped) };
    let name = adopt(owned);
    // SAFETY: caller states non-null `portnamep` is writable.
    unsafe { portnamep.write(name) };
    0
}

/// `int fileport_makefd(fileport_t port)`.
///
/// Produces a new file descriptor referencing the open file description carried
/// by `port`. Does not consume or deallocate `port`.
pub unsafe extern "C" fn fileport_makefd(port: Name) -> c_int {
    let Some(fd) = lookup(port) else {
        crate::errno::set(libc::EINVAL);
        return -1;
    };
    // SAFETY: `fd` stays open while `Arc<OwnedFd>` is alive.
    unsafe { crate::net::descriptor::dup(fd.as_raw_fd()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mach::kern::KERN_SUCCESS;
    use crate::mach::space::{MACH_PORT_NULL, RIGHT_SEND, TASK_SELF, type_of};

    #[test]
    fn fileport_round_trips_descriptor_and_outlives_original_fd() {
        let mut fds = [-1i32; 2];
        // SAFETY: writable two-int array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (read_fd, write_fd) = (fds[0], fds[1]);

        let mut port = MACH_PORT_NULL;
        // SAFETY: valid descriptor and writable out-parameter.
        assert_eq!(unsafe { fileport_makeport(read_fd, &mut port) }, 0);
        assert_ne!(port, MACH_PORT_NULL);

        let mut port_type = 0u32;
        assert_eq!(
            unsafe { space::mach_port_type(TASK_SELF, port, &mut port_type) },
            KERN_SUCCESS
        );
        assert_eq!(port_type, type_of(RIGHT_SEND));

        // Closing the original descriptor must not close the fileport's copy.
        unsafe { libc::close(read_fd) };

        let restored = unsafe { fileport_makefd(port) };
        assert!(restored >= 0);

        let msg = b"hi";
        assert_eq!(
            unsafe { libc::write(write_fd, msg.as_ptr().cast(), msg.len()) },
            msg.len() as isize
        );
        let mut buf = [0u8; 2];
        assert_eq!(
            unsafe { libc::read(restored, buf.as_mut_ptr().cast(), buf.len()) },
            buf.len() as isize
        );
        assert_eq!(&buf, msg);

        unsafe {
            libc::close(restored);
            libc::close(write_fd);
        }
        assert_eq!(space::mach_port_deallocate(TASK_SELF, port), KERN_SUCCESS);
        // Deallocated port is no longer valid.
        assert_eq!(unsafe { fileport_makefd(port) }, -1);
        assert_eq!(crate::errno::guest_errno(), libc::EINVAL);
    }

    #[test]
    fn fileport_rejects_invalid_arguments() {
        let mut port = MACH_PORT_NULL;
        assert_eq!(unsafe { fileport_makeport(-1, &mut port) }, -1);
        assert_eq!(crate::errno::guest_errno(), libc::EBADF);

        assert_eq!(unsafe { fileport_makeport(0, std::ptr::null_mut()) }, -1);
        assert_eq!(crate::errno::guest_errno(), libc::EFAULT);

        assert_eq!(unsafe { fileport_makefd(MACH_PORT_NULL) }, -1);
        assert_eq!(crate::errno::guest_errno(), libc::EINVAL);
    }
}
