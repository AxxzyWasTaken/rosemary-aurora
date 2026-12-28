#![cfg(not(target_os = "macos"))]

//! System V semaphore control (`semctl`).
//!
//! Darwin's `<sys/sem.h>` command constants (`GETNCNT = 3` .. `SETALL = 9`) and
//! `struct semid_ds` (`#pragma pack(4)`, 72 bytes) differ from Linux's, and on
//! Darwin arm64 the variadic `union semun` fourth argument arrives on the stack
//! rather than in `x3`.

use std::ffi::c_int;

/// Darwin `<sys/ipc.h>` / `<sys/sem.h>` `semctl` command numbers.
pub mod cmd {
    use std::ffi::c_int;

    pub const IPC_RMID: c_int = 0;
    pub const IPC_SET: c_int = 1;
    pub const IPC_STAT: c_int = 2;
    pub const GETNCNT: c_int = 3;
    pub const GETPID: c_int = 4;
    pub const GETVAL: c_int = 5;
    pub const GETALL: c_int = 6;
    pub const GETZCNT: c_int = 7;
    pub const SETVAL: c_int = 8;
    pub const SETALL: c_int = 9;
}

/// Darwin 64-bit `struct __ipc_perm_new` (`<sys/ipc.h>`, `__DARWIN_UNIX03`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DarwinIpcPerm {
    pub uid: u32,
    pub gid: u32,
    pub cuid: u32,
    pub cgid: u32,
    pub mode: u16,
    pub _seq: u16,
    pub _key: i32,
}

/// Darwin 64-bit `struct __semid_ds_new` (`<sys/sem.h>`, `#pragma pack(4)`).
#[repr(C, packed(4))]
#[derive(Clone, Copy, Default)]
pub struct DarwinSemidDs {
    pub sem_perm: DarwinIpcPerm,
    pub sem_base: i32,
    pub sem_nsems: u16,
    pub sem_otime: i64,
    pub sem_pad1: i32,
    pub sem_ctime: i64,
    pub sem_pad2: i32,
    pub sem_pad3: [i32; 4],
}

/// Whether Darwin `cmd` consumes the optional fourth `union semun` argument.
pub fn takes_fourth_argument(cmd: c_int) -> bool {
    matches!(
        cmd,
        cmd::IPC_STAT | cmd::IPC_SET | cmd::GETALL | cmd::SETALL | cmd::SETVAL
    )
}

/// Translate a Darwin `semctl` command constant to this host's constant.
#[cfg(target_os = "linux")]
pub fn translate_cmd(darwin_cmd: c_int) -> Option<c_int> {
    Some(match darwin_cmd {
        cmd::IPC_RMID => libc::IPC_RMID,
        cmd::IPC_SET => libc::IPC_SET,
        cmd::IPC_STAT => libc::IPC_STAT,
        cmd::GETNCNT => libc::GETNCNT,
        cmd::GETPID => libc::GETPID,
        cmd::GETVAL => libc::GETVAL,
        cmd::GETALL => libc::GETALL,
        cmd::GETZCNT => libc::GETZCNT,
        cmd::SETVAL => libc::SETVAL,
        cmd::SETALL => libc::SETALL,
        _ => return None,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn translate_cmd(darwin_cmd: c_int) -> Option<c_int> {
    match darwin_cmd {
        cmd::IPC_RMID..=cmd::SETALL => Some(darwin_cmd),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn host_ds_to_darwin(host: &libc::semid_ds) -> DarwinSemidDs {
    DarwinSemidDs {
        sem_perm: DarwinIpcPerm {
            uid: host.sem_perm.uid,
            gid: host.sem_perm.gid,
            cuid: host.sem_perm.cuid,
            cgid: host.sem_perm.cgid,
            mode: host.sem_perm.mode as u16,
            _seq: host.sem_perm.__seq,
            _key: host.sem_perm.__key,
        },
        sem_base: 0,
        sem_nsems: host.sem_nsems as u16,
        sem_otime: host.sem_otime as i64,
        sem_pad1: 0,
        sem_ctime: host.sem_ctime as i64,
        sem_pad2: 0,
        sem_pad3: [0; 4],
    }
}

#[cfg(target_os = "linux")]
fn darwin_ds_to_host(guest: &DarwinSemidDs) -> libc::semid_ds {
    // SAFETY: `libc::semid_ds` is a plain C struct with no non-zero invariants.
    let mut host: libc::semid_ds = unsafe { std::mem::zeroed() };
    let perm = guest.sem_perm;
    host.sem_perm.uid = perm.uid;
    host.sem_perm.gid = perm.gid;
    host.sem_perm.cuid = perm.cuid;
    host.sem_perm.cgid = perm.cgid;
    host.sem_perm.mode = perm.mode as _;
    host
}

/// Fixed-width entry for Darwin's variadic `semctl(int, int, int, ...)`.
///
/// Commands that do not take a `union semun` ignore `arg`, so the stack-slot
/// entry on aarch64 never misinterprets uninitialized stack contents.
pub unsafe extern "C" fn semctl(
    semid: c_int,
    semnum: c_int,
    darwin_cmd: c_int,
    arg: usize,
) -> c_int {
    let Some(host_cmd) = translate_cmd(darwin_cmd) else {
        crate::errno::set(libc::EINVAL);
        return -1;
    };

    #[cfg(target_os = "linux")]
    {
        match darwin_cmd {
            cmd::IPC_STAT => {
                if arg == 0 {
                    crate::errno::set(libc::EFAULT);
                    return -1;
                }
                // SAFETY: `host_ds` is a writable `libc::semid_ds` buffer.
                let mut host_ds: libc::semid_ds = unsafe { std::mem::zeroed() };
                let rc = unsafe { libc::semctl(semid, semnum, host_cmd, &mut host_ds as *mut _) };
                if rc >= 0 {
                    let guest_ds = host_ds_to_darwin(&host_ds);
                    // SAFETY: non-null guest `struct semid_ds *` buffer.
                    unsafe { (arg as *mut DarwinSemidDs).write_unaligned(guest_ds) };
                }
                rc
            }
            cmd::IPC_SET => {
                if arg == 0 {
                    crate::errno::set(libc::EFAULT);
                    return -1;
                }
                // SAFETY: non-null guest `const struct semid_ds *` buffer.
                let guest_ds = unsafe { (arg as *const DarwinSemidDs).read_unaligned() };
                let mut host_ds = darwin_ds_to_host(&guest_ds);
                // SAFETY: `host_ds` is a valid `libc::semid_ds` buffer.
                unsafe { libc::semctl(semid, semnum, host_cmd, &mut host_ds as *mut _) }
            }
            cmd::SETVAL => {
                // SAFETY: `SETVAL` reads an `int` (`semun.val`).
                unsafe { libc::semctl(semid, semnum, host_cmd, arg as c_int) }
            }
            cmd::GETALL | cmd::SETALL => {
                if arg == 0 {
                    crate::errno::set(libc::EFAULT);
                    return -1;
                }
                // SAFETY: `unsigned short *` has identical layout (u16) on Darwin and Linux.
                unsafe { libc::semctl(semid, semnum, host_cmd, arg as *mut u16) }
            }
            _ => {
                // SAFETY: `IPC_RMID`, `GETNCNT`, `GETPID`, `GETVAL`, `GETZCNT` take no 4th arg.
                unsafe { libc::semctl(semid, semnum, host_cmd) }
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        if takes_fourth_argument(darwin_cmd) {
            unsafe { libc::semctl(semid, semnum, host_cmd, arg) }
        } else {
            unsafe { libc::semctl(semid, semnum, host_cmd) }
        }
    }
}

crate::stack_args! {
    darwin_semctl = semctl, 3, 1;
}

exports::exports! {
    functions in crate::library::SYSTEM_KERNEL {
        "semctl" => darwin_semctl,
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;

    #[test]
    fn darwin_semid_ds_layout_matches_xnu_pack4() {
        assert_eq!(size_of::<DarwinIpcPerm>(), 24);
        assert_eq!(size_of::<DarwinSemidDs>(), 72);
        assert_eq!(offset_of!(DarwinSemidDs, sem_perm), 0);
        assert_eq!(offset_of!(DarwinSemidDs, sem_base), 24);
        assert_eq!(offset_of!(DarwinSemidDs, sem_nsems), 28);
        assert_eq!(offset_of!(DarwinSemidDs, sem_otime), 32);
        assert_eq!(offset_of!(DarwinSemidDs, sem_pad1), 40);
        assert_eq!(offset_of!(DarwinSemidDs, sem_ctime), 44);
        assert_eq!(offset_of!(DarwinSemidDs, sem_pad2), 52);
        assert_eq!(offset_of!(DarwinSemidDs, sem_pad3), 56);
    }

    #[test]
    fn translates_all_darwin_commands_and_rejects_unknown() {
        #[cfg(target_os = "linux")]
        {
            assert_eq!(translate_cmd(cmd::IPC_RMID), Some(libc::IPC_RMID));
            assert_eq!(translate_cmd(cmd::IPC_SET), Some(libc::IPC_SET));
            assert_eq!(translate_cmd(cmd::IPC_STAT), Some(libc::IPC_STAT));
            assert_eq!(translate_cmd(cmd::GETNCNT), Some(libc::GETNCNT));
            assert_eq!(translate_cmd(cmd::GETPID), Some(libc::GETPID));
            assert_eq!(translate_cmd(cmd::GETVAL), Some(libc::GETVAL));
            assert_eq!(translate_cmd(cmd::GETALL), Some(libc::GETALL));
            assert_eq!(translate_cmd(cmd::GETZCNT), Some(libc::GETZCNT));
            assert_eq!(translate_cmd(cmd::SETVAL), Some(libc::SETVAL));
            assert_eq!(translate_cmd(cmd::SETALL), Some(libc::SETALL));
        }
        assert_eq!(translate_cmd(99), None);
        assert_eq!(translate_cmd(-1), None);

        for c in [
            cmd::IPC_STAT,
            cmd::IPC_SET,
            cmd::GETALL,
            cmd::SETALL,
            cmd::SETVAL,
        ] {
            assert!(takes_fourth_argument(c), "{c}");
        }
        for c in [
            cmd::IPC_RMID,
            cmd::GETNCNT,
            cmd::GETPID,
            cmd::GETVAL,
            cmd::GETZCNT,
        ] {
            assert!(!takes_fourth_argument(c), "{c}");
        }
    }

    #[test]
    fn invalid_command_and_null_buffers_fail_cleanly() {
        unsafe {
            assert_eq!(semctl(0, 0, 99, 0), -1);
            assert_eq!(crate::errno::get(), libc::EINVAL);

            for c in [cmd::IPC_STAT, cmd::IPC_SET, cmd::GETALL, cmd::SETALL] {
                assert_eq!(semctl(0, 0, c, 0), -1);
                assert_eq!(crate::errno::get(), libc::EFAULT);
            }
        }
    }

    #[test]
    fn semctl_symbol_is_exported_from_system_kernel() {
        assert!(crate::symbol("_semctl").is_some());
        assert_eq!(
            crate::library_of("_semctl"),
            Some(crate::library::SYSTEM_KERNEL)
        );
    }

    #[test]
    fn round_trips_sysv_semaphore_operations_through_darwin_semctl() {
        // SAFETY: `IPC_PRIVATE` creates a private 2-semaphore set owned by this process.
        let id = unsafe { libc::semget(libc::IPC_PRIVATE, 2, 0o600 | libc::IPC_CREAT) };
        if id < 0 {
            return;
        }
        let rc = unsafe { semctl(id, 0, cmd::SETVAL, 7) };
        if rc < 0 {
            let err = std::io::Error::last_os_error().raw_os_error();
            let _ = unsafe { libc::semctl(id, 0, libc::IPC_RMID) };
            if matches!(err, Some(libc::EPERM | libc::EACCES)) {
                return;
            }
            panic!("semctl SETVAL failed: {err:?}");
        }

        unsafe {
            assert_eq!(semctl(id, 0, cmd::GETVAL, 0), 7);

            let set_vals: [u16; 2] = [3, 9];
            assert_eq!(semctl(id, 0, cmd::SETALL, set_vals.as_ptr() as usize), 0);
            let mut got_vals: [u16; 2] = [0, 0];
            assert_eq!(
                semctl(id, 0, cmd::GETALL, got_vals.as_mut_ptr() as usize),
                0
            );
            assert_eq!(got_vals, [3, 9]);

            let mut ds = DarwinSemidDs::default();
            assert_eq!(
                semctl(id, 0, cmd::IPC_STAT, &mut ds as *mut _ as usize),
                0
            );
            let nsems = ds.sem_nsems;
            let mode = ds.sem_perm.mode;
            assert_eq!(nsems, 2);
            assert_eq!(mode & 0o777, 0o600);

            ds.sem_perm.mode = (mode & !0o777) | 0o640;
            assert_eq!(semctl(id, 0, cmd::IPC_SET, &ds as *const _ as usize), 0);

            let mut ds2 = DarwinSemidDs::default();
            assert_eq!(
                semctl(id, 0, cmd::IPC_STAT, &mut ds2 as *mut _ as usize),
                0
            );
            let mode2 = ds2.sem_perm.mode;
            assert_eq!(mode2 & 0o777, 0o640);

            assert_eq!(semctl(id, 0, cmd::IPC_RMID, 0), 0);
        }
    }
}
