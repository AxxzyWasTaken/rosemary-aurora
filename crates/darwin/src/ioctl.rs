/// Darwin's own request numbers, which the BSDs share: direction, size, group
/// and number are encoded the same way and the tty group is the same group.
#[cfg(not(target_os = "linux"))]
pub fn request(request: u64) -> Option<libc::c_ulong> {
    Some(request as libc::c_ulong)
}

#[cfg(target_os = "macos")]
pub unsafe extern "C" fn ioctl(fd: libc::c_int, request: u64, arg: usize) -> libc::c_int {
    unsafe { libc::ioctl(fd, request as libc::c_ulong, arg) }
}

#[cfg(target_os = "linux")]
pub fn request(request: u64) -> Option<libc::Ioctl> {
    // BSD encodes direction, size, group, and number while Linux's tty ioctls
    // use an unrelated numbering.  These payloads have identical layouts; a
    // request not listed here must not accidentally become a Linux ioctl.
    Some(match request {
        0x4008_7468 => libc::TIOCGWINSZ,
        0x8008_7467 => libc::TIOCSWINSZ,
        0x4004_667f => libc::FIONREAD,
        0x8004_667e => libc::FIONBIO,
        0x2000_6601 => libc::FIOCLEX,
        0x2000_6602 => libc::FIONCLEX,
        // The job-control and controlling-terminal requests, whose payloads are
        // an `int` process group, an `int` count or one `char` on both. A shell
        // and libedit ask `TIOCGPGRP` before they touch the terminal, and take a
        // refusal as "not a terminal".
        0x4004_7477 => libc::TIOCGPGRP,
        0x8004_7476 => libc::TIOCSPGRP,
        0x4004_7473 => libc::TIOCOUTQ,
        0x8001_7472 => libc::TIOCSTI,
        0x2000_7461 => libc::TIOCSCTTY,
        0x2000_7471 => libc::TIOCNOTTY,
        0x2000_740d => libc::TIOCEXCL,
        0x2000_740e => libc::TIOCNXCL,
        _ => return None,
    })
}

/// Fixed-width entry for Darwin's variadic `ioctl`.
///
/// A request with `IOC_VOID` is a two-argument call at the C level. The third
/// machine argument is intentionally ignored in that case, so this fixed ABI
/// entry also serves native guests without reading an argument they did not
/// supply.
#[cfg(not(target_os = "macos"))]
pub unsafe extern "C" fn ioctl(fd: libc::c_int, guest_request: u64, arg: usize) -> libc::c_int {
    #[cfg(target_os = "linux")]
    {
        // Darwin PTY and termios ioctls that have no direct 1:1 Linux ioctl
        // number or whose payload differs in layout.
        match guest_request {
            // TIOCPTYUNLK = _IO('t', 82)
            0x2000_7452 => return unsafe { libc::unlockpt(fd) },
            // TIOCPTYGNAME = _IOC(IOC_OUT, 't', 83, 128)
            0x4080_7453 => {
                if arg == 0 {
                    crate::errno::set(libc::EFAULT);
                    return -1;
                }
                let rc = unsafe { libc::ptsname_r(fd, arg as *mut libc::c_char, 128) };
                if rc != 0 {
                    crate::errno::set(rc);
                    return -1;
                }
                return 0;
            }
            // TIOCPTYGRANT = _IO('t', 84)
            0x2000_7454 => return unsafe { libc::grantpt(fd) },
            // TIOCGETA = _IOR('t', 19, struct termios)
            0x4048_7413 => {
                return unsafe {
                    crate::termios::tcgetattr(fd, arg as *mut crate::termios::Termios)
                };
            }
            // TIOCSETA = _IOW('t', 20, struct termios)
            0x8048_7414 => {
                return unsafe {
                    crate::termios::tcsetattr(fd, 0, arg as *const crate::termios::Termios)
                };
            }
            // TIOCSETAW = _IOW('t', 21, struct termios)
            0x8048_7415 => {
                return unsafe {
                    crate::termios::tcsetattr(fd, 1, arg as *const crate::termios::Termios)
                };
            }
            // TIOCSETAF = _IOW('t', 22, struct termios)
            0x8048_7416 => {
                return unsafe {
                    crate::termios::tcsetattr(fd, 2, arg as *const crate::termios::Termios)
                };
            }
            _ => {}
        }
    }
    let Some(request) = request(guest_request) else {
        crate::errno::set(libc::EINVAL);
        return -1;
    };
    let value = if guest_request & 0xe000_0000 == 0x2000_0000 {
        0
    } else {
        arg
    };
    unsafe { libc::ioctl(fd, request, value) }
}

#[cfg(not(target_os = "macos"))]
crate::stack_args! {
    darwin_ioctl = ioctl, 2, 1;
}

#[cfg(not(target_os = "macos"))]
exports::exports! {
    functions in crate::library::SYSTEM_KERNEL {
        "ioctl" => darwin_ioctl,
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// libedit's "do I own this terminal" question has to reach the kernel.
    #[test]
    fn job_control_requests_are_translated() {
        assert_eq!(request(0x4004_7477), Some(libc::TIOCGPGRP));
        assert_eq!(request(0x8004_7476), Some(libc::TIOCSPGRP));
        assert_eq!(request(0x4008_7468), Some(libc::TIOCGWINSZ));
        assert_eq!(request(0x2000_7461), Some(libc::TIOCSCTTY));
        assert_eq!(request(0xdead_beef), None);
    }

    #[test]
    fn darwin_pty_and_termios_ioctls_work_on_ptmx() {
        // SAFETY: self-contained PTY fd opened and closed within this test.
        unsafe {
            let master = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
            assert!(master >= 0, "posix_openpt failed");
            assert_eq!(ioctl(master, 0x2000_7454, 0), 0, "TIOCPTYGRANT");
            assert_eq!(ioctl(master, 0x2000_7452, 0), 0, "TIOCPTYUNLK");

            let mut name = [0 as libc::c_char; 128];
            assert_eq!(
                ioctl(master, 0x4080_7453, name.as_mut_ptr() as usize),
                0,
                "TIOCPTYGNAME"
            );
            let path = std::ffi::CStr::from_ptr(name.as_ptr());
            assert!(path.to_bytes().starts_with(b"/dev/pts/"), "{path:?}");

            let slave = libc::open(path.as_ptr(), libc::O_RDWR | libc::O_NOCTTY);
            assert!(slave >= 0, "open slave failed");

            let mut term: crate::termios::Termios = std::mem::zeroed();
            assert_eq!(
                ioctl(slave, 0x4048_7413, (&raw mut term) as usize),
                0,
                "TIOCGETA"
            );
            assert_eq!(
                ioctl(slave, 0x8048_7414, (&raw const term) as usize),
                0,
                "TIOCSETA"
            );

            libc::close(slave);
            libc::close(master);
        }
    }
}
