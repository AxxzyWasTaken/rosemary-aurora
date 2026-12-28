//! The BSM audit session a guest asks about.
//!
//! Darwin puts every process in an audit session, and Security's
//! `SessionGetInfo` reads its flags to decide whether the caller may put up UI.
//! Linux's audit subsystem has the same two ids - the login uid and the session
//! id - so those are answered where the host has them, and the flags are
//! derived from what this process can actually reach.

use std::ffi::{c_char, c_int, c_void};

const AU_IPV4: u32 = 4;

/// XNU `<bsm/audit.h>` `auditon` commands for querying the audit state.
const A_OLDGETCOND: c_int = 20;
const A_GETCOND: c_int = 37;
/// XNU `<bsm/audit.h>` condition value: auditing is suspended / off.
const AUC_NOAUDIT: c_int = 2;

/// Darwin's `au_tid_t` (IPv4 terminal id), from `<bsm/audit.h>`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AuTid {
    port: u32,
    machine: u32,
}

/// Sentinel token returned by `au_to_*` constructors so callers that check for
/// non-null tokens succeed even though this host keeps no BSM trail.
static DUMMY_AUDIT_TOKEN: u8 = 0;

const AU_SESSION_FLAG_HAS_GRAPHIC_ACCESS: u64 = 0x0010;
const AU_SESSION_FLAG_HAS_TTY: u64 = 0x0020;
const AU_SESSION_FLAG_IS_REMOTE: u64 = 0x1000;
const AU_SESSION_FLAG_HAS_CONSOLE_ACCESS: u64 = 0x2000;
const AU_SESSION_FLAG_HAS_AUTHENTICATED: u64 = 0x4000;

/// Darwin's `struct auditinfo_addr`, from `<bsm/audit.h>`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AuditinfoAddr {
    auid: u32,
    /// `au_mask_t`: success and failure. No event is preselected here, since
    /// nothing on this host would record it.
    mask: [u32; 2],
    /// `au_tid_addr_t`: port, address type, and up to an IPv6 address.
    port: i32,
    kind: u32,
    addr: [u32; 4],
    asid: i32,
    flags: u64,
}

const _: () = {
    assert!(size_of::<AuditinfoAddr>() == 48);
    assert!(std::mem::offset_of!(AuditinfoAddr, asid) == 36);
    assert!(std::mem::offset_of!(AuditinfoAddr, flags) == 40);
};

/// Whether this process has a controlling terminal.
fn has_tty() -> bool {
    starnix::process::process(crate::process::host_self()).is_some_and(|me| me.has_tty())
}

fn session() -> AuditinfoAddr {
    let env = |name: &str| std::env::var_os(name).is_some_and(|v| !v.is_empty());
    let remote = env("SSH_CONNECTION") || env("SSH_CLIENT");
    let graphic = env("WAYLAND_DISPLAY") || env("DISPLAY");
    let mut flags = AU_SESSION_FLAG_HAS_AUTHENTICATED;
    if graphic {
        flags |= AU_SESSION_FLAG_HAS_GRAPHIC_ACCESS;
        if !remote {
            flags |= AU_SESSION_FLAG_HAS_CONSOLE_ACCESS;
        }
    }
    if remote {
        flags |= AU_SESSION_FLAG_IS_REMOTE;
    }
    if has_tty() {
        flags |= AU_SESSION_FLAG_HAS_TTY;
    }
    let audit = starnix::process::audit();
    AuditinfoAddr {
        // Without host audit (containers, audit off) the guest is still a
        // user's app, and Darwin would have given it that user's login.
        // SAFETY: `getuid` takes nothing and cannot fail.
        auid: audit.login_uid.unwrap_or_else(|| unsafe { libc::getuid() }),
        kind: AU_IPV4,
        // Callers compare the id to tell sessions apart, and 0 is Darwin's
        // "no session", so the POSIX session stands in when audit has none.
        // SAFETY: `getsid(0)` asks about this process only.
        asid: audit
            .session
            .map(|id| id as i32)
            .unwrap_or_else(|| unsafe { libc::getsid(0) }),
        flags,
        ..Default::default()
    }
}

/// `int getaudit_addr(struct auditinfo_addr *, u_int length)`
///
/// # Safety
///
/// `out` is writable for `length` bytes.
pub unsafe extern "C" fn getaudit_addr(out: *mut AuditinfoAddr, length: u32) -> c_int {
    // XNU refuses a short buffer outright rather than truncating.
    if (length as usize) < size_of::<AuditinfoAddr>() {
        crate::errno::set(libc::EOVERFLOW);
        return -1;
    }
    if out.is_null() {
        crate::errno::set(libc::EFAULT);
        return -1;
    }
    // SAFETY: the caller's obligation; the guest's buffer need not be aligned.
    unsafe { out.write_unaligned(session()) };
    0
}

/// `int getauid(au_id_t *)`: the login user the session was audited as.
///
/// # Safety
///
/// `out` is writable.
pub unsafe extern "C" fn getauid(out: *mut u32) -> c_int {
    if out.is_null() {
        crate::errno::set(libc::EFAULT);
        return -1;
    }
    // SAFETY: the caller's obligation.
    unsafe { out.write_unaligned(session().auid) };
    0
}

/// `int setaudit_addr(const struct auditinfo_addr *, u_int length)`
///
/// What `su` and `login` call to put the new user's session on record. Root's
/// to do on a Mac, and only root's here - by the guest's ids, see
/// `crate::credentials`.
///
/// FIXME (ACCURACY): nothing records the new session, so a later
/// `getaudit_addr` still describes the one the host gave this process. No host
/// audit trail would hold it, and the guest's only reader is itself.
///
/// # Safety
///
/// `info` is readable for `length` bytes.
pub unsafe extern "C" fn setaudit_addr(info: *const AuditinfoAddr, length: u32) -> c_int {
    if (length as usize) < size_of::<AuditinfoAddr>() {
        crate::errno::set(libc::EINVAL);
        return -1;
    }
    if info.is_null() {
        crate::errno::set(libc::EFAULT);
        return -1;
    }
    if !crate::credentials::current().is_root() {
        crate::errno::set(libc::EPERM);
        return -1;
    }
    0
}

/// `int audit_submit(short au_event, au_id_t auid, char status, int reterr,
/// const char *fmt, ...)`: a BSM record of an event like a `su`.
///
/// Accepted and dropped: this host keeps no BSM trail for a guest to write to,
/// and the callers treat the record as a side effect, not a step that must
/// succeed.
pub extern "C" fn audit_submit(_event: i16, _auid: u32, _status: i8, _error: c_int) -> c_int {
    0
}

/// `int auditon(int cmd, void *data, int length)`: query or configure BSM
/// auditing. Reporting `AUC_NOAUDIT` for `A_GETCOND` tells callers such as
/// `/usr/bin/login` that no audit trail is active without failing the login.
///
/// # Safety
///
/// For `A_GETCOND`, `data` is writable for at least `size_of::<c_int>()` bytes.
pub unsafe extern "C" fn auditon(cmd: c_int, data: *mut c_void, length: c_int) -> c_int {
    if matches!(cmd, A_GETCOND | A_OLDGETCOND) {
        if data.is_null() {
            crate::errno::set(libc::EFAULT);
            return -1;
        }
        if (length as usize) < size_of::<c_int>() {
            crate::errno::set(libc::EINVAL);
            return -1;
        }
        // SAFETY: the caller's writable `int` slot.
        unsafe { data.cast::<c_int>().write_unaligned(AUC_NOAUDIT) };
        return 0;
    }
    crate::errno::set(libc::ENOSYS);
    -1
}

/// `int audit_set_terminal_id(au_tid_t *tid)`
///
/// # Safety
///
/// `tid` is null or writable.
pub unsafe extern "C" fn audit_set_terminal_id(tid: *mut AuTid) -> c_int {
    if tid.is_null() {
        crate::errno::set(libc::EINVAL);
        return -1;
    }
    // SAFETY: the caller's writable `au_tid_t`.
    unsafe { tid.write_unaligned(AuTid::default()) };
    0
}

/// `int au_user_mask(char *username, au_mask_t *mask)`
///
/// # Safety
///
/// `mask` is null or writable for two `u32` words (`am_success`, `am_failure`).
pub unsafe extern "C" fn au_user_mask(_username: *const c_char, mask: *mut [u32; 2]) -> c_int {
    if !mask.is_null() {
        // SAFETY: the caller's writable `au_mask_t`.
        unsafe { mask.write_unaligned([0, 0]) };
    }
    0
}

/// `int au_open(void)`: open a synthetic BSM audit record descriptor.
pub extern "C" fn au_open() -> c_int {
    0
}

/// `int au_write(int d, token_t *m)`: accept and drop a BSM token.
pub extern "C" fn au_write(_d: c_int, _tok: *mut c_void) -> c_int {
    0
}

/// `int au_close(int d, int keep, short event)`: close a BSM audit record.
pub extern "C" fn au_close(_d: c_int, _keep: c_int, _event: i16) -> c_int {
    0
}

/// `token_t *au_to_subject32_ex(...)`: return a non-null sentinel token.
pub extern "C" fn au_to_subject32_ex(
    _auid: u32,
    _euid: u32,
    _egid: u32,
    _ruid: u32,
    _rgid: u32,
    _pid: i32,
    _sid: i32,
    _tid: *const c_void,
) -> *mut c_void {
    std::ptr::addr_of!(DUMMY_AUDIT_TOKEN).cast_mut().cast()
}

/// `token_t *au_to_text(const char *text)`: return a non-null sentinel token.
pub extern "C" fn au_to_text(_text: *const c_char) -> *mut c_void {
    std::ptr::addr_of!(DUMMY_AUDIT_TOKEN).cast_mut().cast()
}

/// `token_t *au_to_return32(char status, uint32_t ret)`: return a non-null sentinel token.
pub extern "C" fn au_to_return32(_status: i8, _ret: u32) -> *mut c_void {
    std::ptr::addr_of!(DUMMY_AUDIT_TOKEN).cast_mut().cast()
}

exports::exports! {
    functions in crate::library::SYSTEM_KERNEL {
        "auditon" => auditon,
        "getaudit_addr" => getaudit_addr,
        "getauid" => getauid,
        "setaudit_addr" => setaudit_addr,
    }
    functions {
        "audit_submit" => audit_submit,
        "audit_set_terminal_id" => audit_set_terminal_id,
        "au_user_mask" => au_user_mask,
        "au_open" => au_open,
        "au_write" => au_write,
        "au_close" => au_close,
        "au_to_subject32_ex" => au_to_subject32_ex,
        "au_to_text" => au_to_text,
        "au_to_return32" => au_to_return32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Darwin's `AU_DEFAUDITID`: no login uid.
    const AU_DEFAUDITID: u32 = u32::MAX;

    #[test]
    fn getaudit_addr_describes_an_authenticated_session() {
        let mut info = AuditinfoAddr::default();
        // SAFETY: a structure of this test's own, of exactly the size given.
        let rc = unsafe { getaudit_addr(&mut info, size_of::<AuditinfoAddr>() as u32) };
        assert_eq!(rc, 0);
        assert_ne!(info.auid, AU_DEFAUDITID);
        assert_ne!(info.asid, 0);
        assert_eq!(info.kind, AU_IPV4);
        assert_ne!(info.flags & AU_SESSION_FLAG_HAS_AUTHENTICATED, 0);
    }

    #[test]
    fn getaudit_addr_refuses_a_short_buffer() {
        let mut info = AuditinfoAddr::default();
        // SAFETY: as above, but with a length one byte short.
        let rc = unsafe { getaudit_addr(&mut info, size_of::<AuditinfoAddr>() as u32 - 1) };
        assert_eq!(rc, -1);
        assert_eq!(crate::errno::get(), libc::EOVERFLOW);
        assert_eq!(info.auid, 0, "nothing was written");
    }

    #[test]
    fn auditon_reports_noaudit_and_bsm_helpers_succeed() {
        let mut cond: c_int = -1;
        // SAFETY: writable local `c_int`.
        let rc = unsafe {
            auditon(
                A_GETCOND,
                (&raw mut cond).cast(),
                size_of::<c_int>() as c_int,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(cond, AUC_NOAUDIT);

        let mut tid = AuTid {
            port: 99,
            machine: 42,
        };
        assert_eq!(unsafe { audit_set_terminal_id(&mut tid) }, 0);
        assert_eq!(tid.port, 0);
        assert_eq!(tid.machine, 0);

        let mut mask = [1u32, 2u32];
        assert_eq!(unsafe { au_user_mask(c"root".as_ptr(), &mut mask) }, 0);
        assert_eq!(mask, [0, 0]);
        assert!(au_open() >= 0);
        assert!(!au_to_text(c"ok".as_ptr()).is_null());
        assert!(!au_to_return32(0, 0).is_null());
        assert_eq!(au_write(0, std::ptr::null_mut()), 0);
        assert_eq!(au_close(0, 1, 0), 0);
    }
}
