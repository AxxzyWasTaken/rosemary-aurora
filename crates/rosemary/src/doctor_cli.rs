//! `rosemary doctor`: read-only host and prefix preflight diagnostics.

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, OsStr, OsString};
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind, Read};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use clap::Args;

const SCHEMA_VERSION: u32 = 1;
const ROSEMARY_DEVICE: &str = "/dev/rosemary";
const ROSEMARY_ABI_VERSION: u32 = 1;
const ROSEMARY_DKMS_VERSION: &str = "1";
const ROSEMARY_DKMS_TREE: &str = "/var/lib/dkms/rosemary";
const ROSEMARY_DKMS_SRC_CONF: &str = "/usr/src/rosemary-1/dkms.conf";
const MODULES_LOAD_DIRS: &[&str] = &[
    "/etc/modules-load.d",
    "/run/modules-load.d",
    "/usr/lib/modules-load.d",
];
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const ROSEMARY_INFO_KPTI: u64 = 1 << 0;

const DEFAULT_ICD_DIRS: &[&str] = &["/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d"];
const DMG_HELPERS: &[&str] = &["7zz", "7z", "bsdtar"];
const DBUS_PORTAL_NAME: &str = "org.freedesktop.portal.Desktop";
const DBUS_NOTIFICATIONS_NAME: &str = "org.freedesktop.Notifications";
const DBUS_PORTAL_SERVICE_FILE: &str = "org.freedesktop.portal.Desktop.service";
const DBUS_NOTIFICATIONS_SERVICE_FILE: &str = "org.freedesktop.Notifications.service";
const LAUNCHD_CONTROL_SOCK: &str = "private/var/run/minidarwin-launchd/control.sock";

const VULKANINFO_TIMEOUT: Duration = Duration::from_secs(3);
const QUICK_COMMAND_TIMEOUT: Duration = Duration::from_secs(2);
const COMMAND_POLL_INTERVAL: Duration = Duration::from_millis(10);
const MAX_CAPTURE_BYTES: usize = 256 * 1024;
const PRIVATE_DIR_SHARED_BITS: u32 = 0o077;

const CAT_PLATFORM: &str = "Platform & Kernel";
const CAT_GRAPHICS: &str = "Graphics / Metal-over-Vulkan";
const CAT_DESKTOP: &str = "Display & Desktop Integration";
const CAT_PREFIX: &str = "Prefix Health";
const CAT_TOOLING: &str = "Tooling & Isolation";

/// CLI options for `rosemary doctor`.
#[derive(Args, Debug, Default, Clone)]
pub struct Options {
    /// Inspect this prefix instead of ROSEMARY_PREFIX or the default prefix
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
    /// Emit a machine-readable JSON report
    #[arg(long)]
    pub json: bool,
    /// Show additional diagnostic detail for each check
    #[arg(short, long)]
    pub verbose: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Warn,
    Fail,
    Info,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Warn => "warn",
            Status::Fail => "fail",
            Status::Info => "info",
        }
    }

    fn badge(self) -> &'static str {
        match self {
            Status::Ok => "[OK]  ",
            Status::Warn => "[WARN]",
            Status::Fail => "[FAIL]",
            Status::Info => "[INFO]",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    pub id: &'static str,
    pub category: &'static str,
    pub name: &'static str,
    pub status: Status,
    pub summary: String,
    pub detail: Option<String>,
    pub hint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub version: &'static str,
    pub os: String,
    pub arch: String,
    pub kernel: Option<String>,
    pub prefix: Option<String>,
    pub checks: Vec<Check>,
}

impl Report {
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let mut ok = 0;
        let mut warn = 0;
        let mut fail = 0;
        let mut info = 0;
        for check in &self.checks {
            match check.status {
                Status::Ok => ok += 1,
                Status::Warn => warn += 1,
                Status::Fail => fail += 1,
                Status::Info => info += 1,
            }
        }
        (ok, warn, fail, info)
    }

    pub fn has_failures(&self) -> bool {
        self.checks.iter().any(|check| check.status == Status::Fail)
    }

    pub fn exit_code(&self) -> ExitCode {
        if self.has_failures() {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        }
    }

    pub fn render_text(&self, verbose: bool) -> String {
        let mut out = String::new();
        out.push_str(&format!("rosemary doctor ({})\n", self.version));
        match &self.kernel {
            Some(kernel) => out.push_str(&format!(
                "host:   {}/{} (kernel {kernel})\n",
                self.os, self.arch
            )),
            None => out.push_str(&format!("host:   {}/{}\n", self.os, self.arch)),
        }
        match &self.prefix {
            Some(prefix) => out.push_str(&format!("prefix: {prefix}\n")),
            None => out.push_str("prefix: (none)\n"),
        }

        let mut current_category: Option<&str> = None;
        for check in &self.checks {
            if current_category != Some(check.category) {
                out.push('\n');
                out.push_str(check.category);
                out.push('\n');
                current_category = Some(check.category);
            }
            out.push_str(&format!(
                "  {} {}: {}\n",
                check.status.badge(),
                check.name,
                check.summary
            ));
            if verbose && let Some(detail) = &check.detail {
                append_indented(&mut out, "detail", detail);
            }
            if let Some(hint) = &check.hint {
                append_indented(&mut out, "hint", hint);
            }
        }

        let (ok, warn, fail, info) = self.counts();
        let readiness = if fail > 0 {
            "not ready"
        } else if warn > 0 {
            "ready with warnings"
        } else {
            "ready"
        };
        out.push_str(&format!(
            "\nSummary: {ok} ok, {warn} warn, {fail} fail, {info} info ({readiness})\n"
        ));
        out
    }

    pub fn render_json(&self) -> String {
        let (ok, warn, fail, info) = self.counts();
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"schema_version\": {SCHEMA_VERSION},\n"));
        out.push_str("  \"rosemary_version\": ");
        write_json_str(&mut out, self.version);
        out.push_str(",\n");
        out.push_str("  \"host\": {\n");
        out.push_str("    \"os\": ");
        write_json_str(&mut out, &self.os);
        out.push_str(",\n");
        out.push_str("    \"arch\": ");
        write_json_str(&mut out, &self.arch);
        out.push_str(",\n");
        out.push_str("    \"kernel\": ");
        write_json_opt_str(&mut out, self.kernel.as_deref());
        out.push_str("\n  },\n");
        out.push_str("  \"prefix\": ");
        write_json_opt_str(&mut out, self.prefix.as_deref());
        out.push_str(",\n");
        out.push_str("  \"summary\": {\n");
        out.push_str(&format!("    \"ok\": {ok},\n"));
        out.push_str(&format!("    \"warn\": {warn},\n"));
        out.push_str(&format!("    \"fail\": {fail},\n"));
        out.push_str(&format!("    \"info\": {info},\n"));
        out.push_str(&format!("    \"ready\": {}\n", fail == 0));
        out.push_str("  },\n");
        out.push_str("  \"checks\": [");
        if !self.checks.is_empty() {
            out.push('\n');
        }
        for (idx, check) in self.checks.iter().enumerate() {
            out.push_str("    {\n");
            out.push_str("      \"id\": ");
            write_json_str(&mut out, check.id);
            out.push_str(",\n");
            out.push_str("      \"category\": ");
            write_json_str(&mut out, check.category);
            out.push_str(",\n");
            out.push_str("      \"name\": ");
            write_json_str(&mut out, check.name);
            out.push_str(",\n");
            out.push_str("      \"status\": ");
            write_json_str(&mut out, check.status.as_str());
            out.push_str(",\n");
            out.push_str("      \"summary\": ");
            write_json_str(&mut out, &check.summary);
            out.push_str(",\n");
            out.push_str("      \"detail\": ");
            write_json_opt_str(&mut out, check.detail.as_deref());
            out.push_str(",\n");
            out.push_str("      \"hint\": ");
            write_json_opt_str(&mut out, check.hint.as_deref());
            out.push_str("\n    }");
            if idx + 1 < self.checks.len() {
                out.push(',');
            }
            out.push('\n');
        }
        if self.checks.is_empty() {
            out.push_str("]\n");
        } else {
            out.push_str("  ]\n");
        }
        out.push_str("}\n");
        out
    }
}

fn append_indented(out: &mut String, label: &str, text: &str) {
    for (i, line) in text.lines().enumerate() {
        if i == 0 {
            out.push_str(&format!("         {label}: {line}\n"));
        } else {
            out.push_str(&format!(
                "         {:width$}  {line}\n",
                "",
                width = label.len()
            ));
        }
    }
}

fn write_json_opt_str(out: &mut String, value: Option<&str>) {
    match value {
        Some(s) => write_json_str(out, s),
        None => out.push_str("null"),
    }
}

fn write_json_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Entry point for `rosemary doctor`.
pub fn command(options: Options) -> ExitCode {
    let probe = HostProbe;
    let report = diagnose(&probe, &options);
    let rendered = if options.json {
        report.render_json()
    } else {
        report.render_text(options.verbose)
    };
    // Print without adding a second trailing newline; `println!` handles EPIPE.
    println!("{}", rendered.trim_end_matches('\n'));
    report.exit_code()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    File,
    Dir,
    Socket,
    Symlink,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PathInfo {
    kind: EntryKind,
    resolved_kind: Option<EntryKind>,
    writable: bool,
    mode: Option<u32>,
    uid: Option<u32>,
    dev_ino: Option<(u64, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DirEntryInfo {
    name: String,
    path: PathBuf,
    kind: EntryKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DeviceProbe {
    Accessible {
        abi_version: Option<u32>,
        kpti: Option<bool>,
    },
    Missing,
    PermissionDenied {
        readable: bool,
        writable: bool,
        mode: Option<u32>,
    },
    NotACharDevice,
    Error(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LockStatus {
    NotPresent,
    Unlocked,
    Locked,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CommandResult {
    NotFound,
    Exited {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    },
    TimedOut,
    Error(String),
}

/// Host abstraction so all checks can be tested deterministically offline.
trait Probe {
    fn os(&self) -> String;
    fn arch(&self) -> String;
    fn kernel_release(&self) -> Option<String>;
    fn page_size(&self) -> u64;
    fn current_uid(&self) -> u32;
    fn env(&self, key: &str) -> Option<OsString>;
    fn probe_rosemary_device(&self, path: &Path) -> DeviceProbe;
    fn can_load_library(&self, name: &str) -> Result<(), String>;
    fn stat_path(&self, path: &Path) -> Option<PathInfo>;
    fn read_dir_entries(&self, path: &Path) -> Option<Vec<DirEntryInfo>>;
    fn read_to_string(&self, path: &Path) -> Option<String>;
    fn check_lock_status(&self, path: &Path) -> LockStatus;
    fn find_in_path(&self, program: &str) -> Option<PathBuf>;
    fn run_command(&self, program: &str, args: &[&str], timeout: Duration) -> CommandResult;
}

fn env_non_empty(probe: &dyn Probe, key: &str) -> Option<String> {
    probe
        .env(key)
        .and_then(|v| v.into_string().ok())
        .filter(|s| !s.is_empty())
}

struct HostProbe;

impl Probe for HostProbe {
    fn os(&self) -> String {
        std::env::consts::OS.to_string()
    }

    fn arch(&self) -> String {
        std::env::consts::ARCH.to_string()
    }

    fn kernel_release(&self) -> Option<String> {
        // SAFETY: `uname` fills a zero-initialized `utsname` buffer.
        unsafe {
            let mut info: libc::utsname = std::mem::zeroed();
            if libc::uname(&mut info) != 0 {
                return None;
            }
            CStr::from_ptr(info.release.as_ptr())
                .to_str()
                .ok()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        }
    }

    fn page_size(&self) -> u64 {
        starnix::system::page_size()
    }

    fn current_uid(&self) -> u32 {
        // SAFETY: `getuid` has no preconditions.
        unsafe { libc::getuid() }
    }

    fn env(&self, key: &str) -> Option<OsString> {
        std::env::var_os(key)
    }

    fn probe_rosemary_device(&self, path: &Path) -> DeviceProbe {
        let meta = match std::fs::metadata(path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == ErrorKind::NotFound => return DeviceProbe::Missing,
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                return DeviceProbe::PermissionDenied {
                    readable: false,
                    writable: false,
                    mode: None,
                };
            }
            Err(e) => return DeviceProbe::Error(e.to_string()),
        };
        if !meta.file_type().is_char_device() {
            return DeviceProbe::NotACharDevice;
        }
        let mode = Some(meta.mode() & 0o7777);
        match OpenOptions::new().read(true).write(true).open(path) {
            Ok(file) => {
                let (abi_version, kpti) = query_rosemary_device_info(&file);
                DeviceProbe::Accessible { abi_version, kpti }
            }
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                let readable = OpenOptions::new().read(true).open(path).is_ok();
                let writable = OpenOptions::new().write(true).open(path).is_ok();
                DeviceProbe::PermissionDenied {
                    readable,
                    writable,
                    mode,
                }
            }
            Err(e) => DeviceProbe::Error(e.to_string()),
        }
    }

    fn can_load_library(&self, name: &str) -> Result<(), String> {
        let Ok(c_name) = CString::new(name) else {
            return Err("library name contains a NUL byte".to_string());
        };
        // SAFETY: `c_name` is a valid NUL-terminated string; `RTLD_LOCAL`
        // prevents symbol pollution and the handle is closed immediately.
        unsafe {
            let handle = libc::dlopen(c_name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
            if handle.is_null() {
                let err = libc::dlerror();
                let message = if err.is_null() {
                    "dlopen returned null".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                return Err(message);
            }
            libc::dlclose(handle);
        }
        Ok(())
    }

    fn stat_path(&self, path: &Path) -> Option<PathInfo> {
        let sym = std::fs::symlink_metadata(path).ok()?;
        let kind = classify_file_type(sym.file_type());
        let resolved_meta = std::fs::metadata(path).ok();
        let resolved_kind = resolved_meta
            .as_ref()
            .map(|m| classify_file_type(m.file_type()));
        let effective = resolved_meta.as_ref().unwrap_or(&sym);
        let writable = check_writable(path, resolved_kind == Some(EntryKind::Dir));
        Some(PathInfo {
            kind,
            resolved_kind,
            writable,
            mode: Some(sym.mode() & 0o7777),
            uid: Some(sym.uid()),
            dev_ino: Some((effective.dev(), effective.ino())),
        })
    }

    fn read_dir_entries(&self, path: &Path) -> Option<Vec<DirEntryInfo>> {
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(path).ok()?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let entry_path = entry.path();
            let kind = entry
                .file_type()
                .map(classify_file_type)
                .unwrap_or(EntryKind::Other);
            entries.push(DirEntryInfo {
                name,
                path: entry_path,
                kind,
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Some(entries)
    }

    fn read_to_string(&self, path: &Path) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }

    fn check_lock_status(&self, path: &Path) -> LockStatus {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return LockStatus::NotPresent,
            Err(_) => return LockStatus::Error,
        };
        // SAFETY: `file` owns the descriptor for this non-blocking flock probe.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            // SAFETY: releases the lock we just acquired before closing.
            unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
            LockStatus::Unlocked
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::WouldBlock {
                LockStatus::Locked
            } else {
                LockStatus::Error
            }
        }
    }

    fn find_in_path(&self, program: &str) -> Option<PathBuf> {
        let path_var = self.env("PATH")?;
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(program);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
        None
    }

    fn run_command(&self, program: &str, args: &[&str], timeout: Duration) -> CommandResult {
        run_bounded_command(program, args, timeout)
    }
}

fn classify_file_type(ft: std::fs::FileType) -> EntryKind {
    if ft.is_symlink() {
        EntryKind::Symlink
    } else if ft.is_dir() {
        EntryKind::Dir
    } else if ft.is_file() {
        EntryKind::File
    } else if ft.is_socket() {
        EntryKind::Socket
    } else {
        EntryKind::Other
    }
}

fn check_writable(path: &Path, is_dir: bool) -> bool {
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let flags = if is_dir {
        libc::W_OK | libc::X_OK
    } else {
        libc::W_OK
    };
    // SAFETY: `c_path` is NUL-terminated; `faccessat` checks effective access
    // without creating or modifying files on disk.
    unsafe { libc::faccessat(libc::AT_FDCWD, c_path.as_ptr(), flags, libc::AT_EACCESS) == 0 }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `c_path` is NUL-terminated.
    unsafe {
        libc::faccessat(
            libc::AT_FDCWD,
            c_path.as_ptr(),
            libc::X_OK,
            libc::AT_EACCESS,
        ) == 0
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn query_rosemary_device_info(file: &File) -> (Option<u32>, Option<bool>) {
    use std::ffi::c_ulong;

    const MAGIC: c_ulong = 0xD7;
    const SIZESHIFT: c_ulong = 16;
    const TYPESHIFT: c_ulong = 8;
    const DIRSHIFT: c_ulong = 30;
    const READ: c_ulong = 2;

    const fn ior<T>(nr: c_ulong) -> c_ulong {
        (READ << DIRSHIFT) | ((size_of::<T>() as c_ulong) << SIZESHIFT) | (MAGIC << TYPESHIFT) | nr
    }

    const IOC_VERSION: c_ulong = ior::<u32>(0);
    const IOC_INFO: c_ulong = ior::<u64>(1);

    let fd = file.as_raw_fd();
    let mut version: u32 = 0;
    // SAFETY: read-only ioctl writing one `u32` (kernel/linux/rosemary.h).
    let version = if unsafe { libc::ioctl(fd, IOC_VERSION, &mut version as *mut u32) } == 0 {
        Some(version)
    } else {
        None
    };

    let mut info: u64 = 0;
    // SAFETY: read-only ioctl writing one `u64` (kernel/linux/rosemary.h).
    let kpti = if unsafe { libc::ioctl(fd, IOC_INFO, &mut info as *mut u64) } == 0 {
        Some(info & ROSEMARY_INFO_KPTI != 0)
    } else {
        None
    };
    (version, kpti)
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
fn query_rosemary_device_info(_file: &File) -> (Option<u32>, Option<bool>) {
    (None, None)
}

/// Spawn a subprocess with bounded wall-clock wait and pipe draining so it
/// cannot deadlock on full pipes or leave orphan/zombie children behind.
fn run_bounded_command(program: &str, args: &[&str], timeout: Duration) -> CommandResult {
    let mut child = match Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == ErrorKind::NotFound => return CommandResult::NotFound,
        Err(e) => return CommandResult::Error(e.to_string()),
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::spawn(move || read_capped(stdout_pipe, MAX_CAPTURE_BYTES));
    let stderr_thread = std::thread::spawn(move || read_capped(stderr_pipe, MAX_CAPTURE_BYTES));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(COMMAND_POLL_INTERVAL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_thread.join();
                let _ = stderr_thread.join();
                return CommandResult::Error(e.to_string());
            }
        }
    };

    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();
    match status {
        Some(status) => CommandResult::Exited {
            code: status.code(),
            stdout,
            stderr,
        },
        None => CommandResult::TimedOut,
    }
}

fn read_capped<R: Read>(reader: Option<R>, limit: usize) -> String {
    let Some(reader) = reader else {
        return String::new();
    };
    let mut buf = Vec::new();
    let mut limited = reader.take(limit as u64);
    let _ = limited.read_to_end(&mut buf);
    // Drain any excess bytes so a noisy child never blocks on a full pipe.
    let mut sink = io::sink();
    let _ = io::copy(&mut limited.into_inner(), &mut sink);
    String::from_utf8_lossy(&buf).into_owned()
}

fn diagnose(probe: &dyn Probe, options: &Options) -> Report {
    let os = probe.os();
    let arch = probe.arch();
    let kernel = probe.kernel_release();
    let resolved_prefix = resolve_prefix(probe, options.prefix.as_deref(), &os);
    let prefix_display = resolved_prefix
        .path()
        .map(|p| p.to_string_lossy().into_owned());

    let prefix_state = check_prefix_health(probe, &resolved_prefix);
    let checks = vec![
        // 1. Platform & Kernel
        check_platform_host(probe, &os, &arch, kernel.as_deref()),
        check_dev_rosemary(probe, &os, &arch, kernel.as_deref()),
        // 2. Graphics / Metal-over-Vulkan
        check_vulkan_icds(probe, &os),
        check_vulkan_loader(probe, &os),
        check_vulkan_gpus(probe),
        // 3. Display & Desktop Integration
        check_display_session(probe, &os),
        check_sdl3_library(probe, &os),
        check_xdg_runtime_dir(probe, &os),
        check_dbus_session(probe, &os),
        check_desktop_portals(probe, &os),
        check_audio_sockets(probe, &os),
        // 4. Prefix Health
        prefix_state.check,
        check_prefix_apps(probe, &resolved_prefix, prefix_state.initialized),
        check_prefix_runtime(probe, &resolved_prefix, prefix_state.dev_ino),
        // 5. Tooling & Isolation
        check_dmg_helpers(probe),
        check_systemd_run(probe, &os),
    ];

    Report {
        version: env!("CARGO_PKG_VERSION"),
        os,
        arch,
        kernel,
        prefix: prefix_display,
        checks,
    }
}

fn check_platform_host(probe: &dyn Probe, os: &str, arch: &str, kernel: Option<&str>) -> Check {
    let supported_arch = matches!(arch, "aarch64" | "x86_64");
    let status = if supported_arch {
        Status::Ok
    } else {
        Status::Warn
    };
    let summary = match kernel {
        Some(rel) => format!("{os}/{arch}, kernel {rel}"),
        None => format!("{os}/{arch} (kernel release unavailable)"),
    };
    let mode_note = match (os, arch) {
        ("linux", "aarch64") => "supports native arm64 (with /dev/rosemary) and emulated x86-64",
        ("linux", "x86_64") => "supports native x86-64 execution",
        ("macos", _) => "macOS host",
        _ => "execution backend depends on guest Mach-O slices",
    };
    let detail = Some(format!(
        "page size {} bytes; {mode_note}",
        probe.page_size()
    ));
    let hint = (!supported_arch)
        .then(|| format!("Rosemary targets aarch64 and x86_64 hosts; {arch} is unsupported"));
    Check {
        id: "platform.host",
        category: CAT_PLATFORM,
        name: "Host platform",
        status,
        summary,
        detail,
        hint,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelCompiler {
    Unknown,
    Gcc,
    Clang { lld: bool },
}

fn extract_proc_version_compiler(proc_version: &str) -> Option<&str> {
    // Format: "Linux version <rel> (<by>@<host>) (<compiler>) <uts_version>"
    let mut depth = 0usize;
    let mut group_idx = 0usize;
    let mut start = None;
    for (idx, ch) in proc_version.char_indices() {
        match ch {
            '(' => {
                if depth == 0 {
                    group_idx += 1;
                    if group_idx == 2 {
                        start = Some(idx + 1);
                    }
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    continue;
                }
                depth -= 1;
                if depth == 0 && group_idx == 2 {
                    return start.map(|s| &proc_version[s..idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn detect_kernel_compiler(probe: &dyn Probe, kernel: Option<&str>) -> KernelCompiler {
    if let Some(rel) = kernel {
        let base = PathBuf::from(format!("/lib/modules/{rel}/build"));
        for candidate in [base.join("include/config/auto.conf"), base.join(".config")] {
            if let Some(contents) = probe.read_to_string(&candidate) {
                let mut is_clang = false;
                let mut is_gcc = false;
                let mut is_lld = false;
                for line in contents.lines() {
                    match line.trim() {
                        "CONFIG_CC_IS_CLANG=y" => is_clang = true,
                        "CONFIG_CC_IS_GCC=y" => is_gcc = true,
                        "CONFIG_LD_IS_LLD=y" => is_lld = true,
                        _ => {}
                    }
                }
                if is_clang {
                    return KernelCompiler::Clang { lld: is_lld };
                }
                if is_gcc {
                    return KernelCompiler::Gcc;
                }
            }
        }
    }

    if let Some(proc_version) = probe.read_to_string(Path::new("/proc/version"))
        && let Some(compiler) = extract_proc_version_compiler(&proc_version)
    {
        let lower = compiler.to_ascii_lowercase();
        if lower.contains("clang") {
            let lld = compiler.contains("LLD") || lower.contains("ld.lld");
            return KernelCompiler::Clang { lld };
        }
        if lower.contains("gcc") {
            return KernelCompiler::Gcc;
        }
    }

    KernelCompiler::Unknown
}

fn is_rosemary_module_installed(probe: &dyn Probe, kernel: Option<&str>) -> bool {
    let Some(rel) = kernel else {
        return false;
    };
    let dep_path = PathBuf::from(format!("/lib/modules/{rel}/modules.dep"));
    let Some(contents) = probe.read_to_string(&dep_path) else {
        return false;
    };
    contents.lines().any(|line| {
        let Some(module_path) = line.split(':').next().map(str::trim) else {
            return false;
        };
        let Some(file_name) = Path::new(module_path).file_name().and_then(OsStr::to_str) else {
            return false;
        };
        file_name == "rosemary.ko" || file_name.starts_with("rosemary.ko.")
    })
}

fn has_modules_load_entry(probe: &dyn Probe) -> bool {
    for dir in MODULES_LOAD_DIRS {
        let Some(entries) = probe.read_dir_entries(Path::new(dir)) else {
            continue;
        };
        for entry in entries {
            if !entry.name.ends_with(".conf")
                || !matches!(entry.kind, EntryKind::File | EntryKind::Symlink)
            {
                continue;
            }
            let Some(contents) = probe.read_to_string(&entry.path) else {
                continue;
            };
            if contents.lines().any(|line| {
                let trimmed = line.trim();
                !trimmed.is_empty()
                    && !trimmed.starts_with('#')
                    && !trimmed.starts_with(';')
                    && trimmed == "rosemary"
            }) {
                return true;
            }
        }
    }
    false
}

fn check_missing_rosemary_device(probe: &dyn Probe, kernel: Option<&str>) -> Check {
    let module_installed = is_rosemary_module_installed(probe, kernel);
    let autoload_configured = has_modules_load_entry(probe);

    if module_installed {
        let kernel_label = kernel.unwrap_or("the running kernel");
        let mut details = vec![
            "Darwin arm64 code needs TPIDRRO_EL0 persistence from kernel/linux/rosemary.ko"
                .to_string(),
            format!("rosemary module is installed for {kernel_label} in modules.dep"),
        ];
        if !autoload_configured {
            details.push("no rosemary entry found in modules-load.d".to_string());
        }
        let hint = if autoload_configured {
            "Load the module: sudo modprobe rosemary (check dmesg if loading fails)".to_string()
        } else {
            "Load the module: sudo modprobe rosemary (auto-load on boot: echo rosemary | sudo tee /etc/modules-load.d/rosemary.conf)".to_string()
        };
        return Check {
            id: "platform.dev_rosemary",
            category: CAT_PLATFORM,
            name: "Kernel module (/dev/rosemary)",
            status: Status::Warn,
            summary: format!(
                "{ROSEMARY_DEVICE} not found (rosemary module installed for {kernel_label} but not loaded; native arm64 disabled; x86-64 emulation still works)"
            ),
            detail: Some(details.join("; ")),
            hint: Some(hint),
        };
    }

    let headers_missing = kernel.is_some_and(|rel| {
        let mod_root = PathBuf::from(format!("/lib/modules/{rel}"));
        probe.stat_path(&mod_root).is_some()
            && !probe
                .stat_path(&mod_root.join("build"))
                .is_some_and(|info| info.resolved_kind == Some(EntryKind::Dir))
    });
    let compiler = detect_kernel_compiler(probe, kernel);
    let dkms_installed = probe.find_in_path("dkms").is_some();
    let dkms_registered = probe.stat_path(Path::new(ROSEMARY_DKMS_TREE)).is_some()
        || probe.stat_path(Path::new(ROSEMARY_DKMS_SRC_CONF)).is_some();

    let mut details = vec![
        "Darwin arm64 code needs TPIDRRO_EL0 persistence from kernel/linux/rosemary.ko".to_string(),
    ];
    if let Some(rel) = kernel
        && headers_missing
    {
        details.push(format!(
            "kernel headers missing at /lib/modules/{rel}/build"
        ));
    }

    let mut missing_llvm_tools: Vec<&'static str> = Vec::new();
    match compiler {
        KernelCompiler::Clang { lld } => {
            if probe.find_in_path("clang").is_none() {
                missing_llvm_tools.push("clang");
            }
            if lld && probe.find_in_path("ld.lld").is_none() {
                missing_llvm_tools.push("ld.lld");
            }
            let toolchain = if lld { "LLVM=1" } else { "CC=clang" };
            let compiler_label = if lld { "clang/LLD" } else { "clang" };
            details.push(format!(
                "kernel built with {compiler_label} (kernel/linux/Makefile auto-selects {toolchain})"
            ));
            if !missing_llvm_tools.is_empty() {
                details.push(format!(
                    "missing build tool(s) in PATH: {}",
                    missing_llvm_tools.join(", ")
                ));
            }
        }
        KernelCompiler::Gcc | KernelCompiler::Unknown => {}
    }

    if dkms_registered {
        match kernel {
            Some(rel) => details.push(format!(
                "rosemary DKMS source is registered but not built for kernel {rel}"
            )),
            None => details.push(
                "rosemary DKMS source is registered but not built for this kernel".to_string(),
            ),
        }
    } else if !dkms_installed {
        details.push("dkms not found in PATH".to_string());
    }

    let headers_prefix = match kernel {
        Some(rel) if headers_missing => format!("Install kernel headers for {rel}, then "),
        _ => String::new(),
    };
    let autoload_clause = if autoload_configured {
        ""
    } else {
        "; auto-load on boot: echo rosemary | sudo tee /etc/modules-load.d/rosemary.conf"
    };

    let mut hint = if dkms_registered {
        format!(
            "{headers_prefix}rebuild via DKMS: sudo dkms install rosemary/{ROSEMARY_DKMS_VERSION} && sudo modprobe rosemary{autoload_clause}"
        )
    } else if dkms_installed {
        format!(
            "{headers_prefix}install via DKMS: sudo cp -r kernel/linux /usr/src/rosemary-{ROSEMARY_DKMS_VERSION} && sudo dkms install rosemary/{ROSEMARY_DKMS_VERSION} && sudo modprobe rosemary{autoload_clause} (or one-off: make -C kernel/linux && sudo insmod kernel/linux/rosemary.ko)"
        )
    } else {
        format!(
            "{headers_prefix}install dkms and register kernel/linux (sudo cp -r kernel/linux /usr/src/rosemary-{ROSEMARY_DKMS_VERSION} && sudo dkms install rosemary/{ROSEMARY_DKMS_VERSION} && sudo modprobe rosemary{autoload_clause}), or build once: make -C kernel/linux && sudo insmod kernel/linux/rosemary.ko"
        )
    };
    if headers_prefix.is_empty()
        && let Some(first) = hint.get_mut(0..1)
    {
        first.make_ascii_uppercase();
    }

    if let KernelCompiler::Clang { lld } = compiler {
        if !missing_llvm_tools.is_empty() {
            hint.push_str(&format!(
                "; clang-built kernel requires installing {}",
                missing_llvm_tools.join(" and ")
            ));
        } else {
            let toolchain = if lld { "LLVM=1" } else { "CC=clang" };
            hint.push_str(&format!(
                "; clang-built kernel detected (kernel/linux/Makefile auto-selects {toolchain})"
            ));
        }
    }

    Check {
        id: "platform.dev_rosemary",
        category: CAT_PLATFORM,
        name: "Kernel module (/dev/rosemary)",
        status: Status::Warn,
        summary: format!(
            "{ROSEMARY_DEVICE} not found (native arm64 disabled; x86-64 emulation still works)"
        ),
        detail: Some(details.join("; ")),
        hint: Some(hint),
    }
}

fn check_dev_rosemary(probe: &dyn Probe, os: &str, arch: &str, kernel: Option<&str>) -> Check {
    if os != "linux" {
        return Check {
            id: "platform.dev_rosemary",
            category: CAT_PLATFORM,
            name: "Kernel module (/dev/rosemary)",
            status: Status::Info,
            summary: format!("not applicable on {os}"),
            detail: None,
            hint: None,
        };
    }
    if arch != "aarch64" {
        return Check {
            id: "platform.dev_rosemary",
            category: CAT_PLATFORM,
            name: "Kernel module (/dev/rosemary)",
            status: Status::Info,
            summary: format!(
                "not required on {arch} (only needed for native arm64 on aarch64 Linux)"
            ),
            detail: None,
            hint: None,
        };
    }

    match probe.probe_rosemary_device(Path::new(ROSEMARY_DEVICE)) {
        DeviceProbe::Accessible { abi_version, kpti } => {
            if let Some(version) = abi_version
                && version != ROSEMARY_ABI_VERSION
            {
                return Check {
                    id: "platform.dev_rosemary",
                    category: CAT_PLATFORM,
                    name: "Kernel module (/dev/rosemary)",
                    status: Status::Warn,
                    summary: format!(
                        "{ROSEMARY_DEVICE} ABI v{version} does not match expected v{ROSEMARY_ABI_VERSION}"
                    ),
                    detail: Some(
                        "native arm64 guests refuse to start when the module ABI differs"
                            .to_string(),
                    ),
                    hint: Some(
                        "Rebuild and reload kernel/linux/rosemary.ko from this Rosemary tree"
                            .to_string(),
                    ),
                };
            }
            if kpti == Some(true) {
                return Check {
                    id: "platform.dev_rosemary",
                    category: CAT_PLATFORM,
                    name: "Kernel module (/dev/rosemary)",
                    status: Status::Warn,
                    summary: format!("{ROSEMARY_DEVICE} accessible, but kernel KPTI is active"),
                    detail: Some(
                        "KPTI clears TPIDRRO_EL0 on exception return; native arm64 is disabled (x86-64 emulation still works)"
                            .to_string(),
                    ),
                    hint: Some(
                        "Native arm64 requires a kernel that preserves TPIDRRO_EL0 across syscalls (x86-64 guests remain unaffected)"
                            .to_string(),
                    ),
                };
            }
            let detail = match (abi_version, kpti) {
                (Some(v), Some(false)) => {
                    format!("ABI v{v}, KPTI off; native arm64 TPIDRRO_EL0 ready")
                }
                (Some(v), None) => format!("ABI v{v}; character device opened read/write"),
                _ => "character device opened read/write".to_string(),
            };
            Check {
                id: "platform.dev_rosemary",
                category: CAT_PLATFORM,
                name: "Kernel module (/dev/rosemary)",
                status: Status::Ok,
                summary: format!("{ROSEMARY_DEVICE} present and accessible (R/W)"),
                detail: Some(detail),
                hint: None,
            }
        }
        DeviceProbe::Missing => check_missing_rosemary_device(probe, kernel),
        DeviceProbe::PermissionDenied {
            readable,
            writable,
            mode,
        } => {
            let access = match (readable, writable) {
                (true, false) => "readable only, not writable",
                (false, true) => "writable only, not readable",
                _ => "no read/write access",
            };
            let mode_suffix = mode
                .map(|m| format!(", mode {m:04o}"))
                .unwrap_or_default();
            Check {
                id: "platform.dev_rosemary",
                category: CAT_PLATFORM,
                name: "Kernel module (/dev/rosemary)",
                status: Status::Fail,
                summary: format!("{ROSEMARY_DEVICE} exists but lacks R/W access ({access}{mode_suffix})"),
                detail: Some(
                    "Rosemary requires read/write access to /dev/rosemary for TPIDRRO_EL0 ioctls"
                        .to_string(),
                ),
                hint: Some(
                    "Add /etc/udev/rules.d/99-rosemary.rules with: SUBSYSTEM==\"misc\", KERNEL==\"rosemary\", MODE=\"0666\" (then reload with sudo udevadm control --reload-rules && sudo udevadm trigger /dev/rosemary), or temporarily: sudo chmod 0666 /dev/rosemary"
                        .to_string(),
                ),
            }
        }
        DeviceProbe::NotACharDevice => Check {
            id: "platform.dev_rosemary",
            category: CAT_PLATFORM,
            name: "Kernel module (/dev/rosemary)",
            status: Status::Fail,
            summary: format!("{ROSEMARY_DEVICE} is not a character device"),
            detail: None,
            hint: Some(
                "Remove the non-device entry at /dev/rosemary and reload the rosemary kernel module"
                    .to_string(),
            ),
        },
        DeviceProbe::Error(err) => Check {
            id: "platform.dev_rosemary",
            category: CAT_PLATFORM,
            name: "Kernel module (/dev/rosemary)",
            status: Status::Fail,
            summary: format!("{ROSEMARY_DEVICE} could not be probed: {err}"),
            detail: None,
            hint: Some("Inspect dmesg for rosemary module errors and reload with sudo modprobe rosemary".to_string()),
        },
    }
}

fn check_vulkan_icds(probe: &dyn Probe, os: &str) -> Check {
    let driver_files = env_non_empty(probe, "VK_DRIVER_FILES");
    let icd_filenames = env_non_empty(probe, "VK_ICD_FILENAMES");

    // Per the Vulkan loader spec, VK_DRIVER_FILES overrides VK_ICD_FILENAMES.
    let active_override = match (&driver_files, &icd_filenames) {
        (Some(val), _) => Some(("VK_DRIVER_FILES", val.as_str())),
        (None, Some(val)) => Some(("VK_ICD_FILENAMES", val.as_str())),
        (None, None) => None,
    };

    if let Some((var_name, raw_list)) = active_override {
        let mut found = BTreeSet::new();
        let mut missing = Vec::new();
        for entry in std::env::split_paths(OsStr::new(raw_list)) {
            if entry.as_os_str().is_empty() {
                continue;
            }
            match probe.stat_path(&entry) {
                Some(info) if info.resolved_kind == Some(EntryKind::Dir) => {
                    collect_icd_jsons(probe, &entry, &mut found);
                }
                Some(info) if info.resolved_kind == Some(EntryKind::File) => {
                    found.insert(entry);
                }
                _ => missing.push(entry),
            }
        }

        let mut details = Vec::new();
        if driver_files.is_some() && icd_filenames.is_some() {
            details.push(
                "both VK_DRIVER_FILES and VK_ICD_FILENAMES are set; VK_DRIVER_FILES takes precedence"
                    .to_string(),
            );
        }
        if !found.is_empty() {
            let paths: Vec<String> = found
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            details.push(format!("manifests: {}", paths.join(", ")));
        }
        if !missing.is_empty() {
            let paths: Vec<String> = missing
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            details.push(format!("missing: {}", paths.join(", ")));
        }
        let detail = (!details.is_empty()).then(|| details.join("; "));

        if found.is_empty() {
            return Check {
                id: "graphics.vulkan_icd",
                category: CAT_GRAPHICS,
                name: "Vulkan ICD manifests",
                status: Status::Fail,
                summary: format!("{var_name} points to no existing ICD manifests"),
                detail,
                hint: Some(format!(
                    "Unset {var_name} or point it to valid Vulkan ICD .json manifest files"
                )),
            };
        }
        let short_names = short_file_names(&found);
        if !missing.is_empty() {
            return Check {
                id: "graphics.vulkan_icd",
                category: CAT_GRAPHICS,
                name: "Vulkan ICD manifests",
                status: Status::Warn,
                summary: format!(
                    "{} ICD manifest(s) via {var_name} ({} missing path(s)): {short_names}",
                    found.len(),
                    missing.len()
                ),
                detail,
                hint: Some(format!("Remove nonexistent paths from {var_name}")),
            };
        }
        return Check {
            id: "graphics.vulkan_icd",
            category: CAT_GRAPHICS,
            name: "Vulkan ICD manifests",
            status: Status::Ok,
            summary: format!(
                "{} ICD manifest(s) via {var_name}: {short_names}",
                found.len()
            ),
            detail,
            hint: None,
        };
    }

    if os == "macos" {
        return Check {
            id: "graphics.vulkan_icd",
            category: CAT_GRAPHICS,
            name: "Vulkan ICD manifests",
            status: Status::Info,
            summary: "macOS uses MoltenVK rather than Linux icd.d directories".to_string(),
            detail: None,
            hint: None,
        };
    }

    let mut found = BTreeSet::new();
    for dir in DEFAULT_ICD_DIRS {
        collect_icd_jsons(probe, Path::new(dir), &mut found);
    }

    if found.is_empty() {
        return Check {
            id: "graphics.vulkan_icd",
            category: CAT_GRAPHICS,
            name: "Vulkan ICD manifests",
            status: Status::Fail,
            summary: "no Vulkan ICD manifests found in /etc/vulkan/icd.d or /usr/share/vulkan/icd.d"
                .to_string(),
            detail: Some("checked /etc/vulkan/icd.d and /usr/share/vulkan/icd.d".to_string()),
            hint: Some(
                "Install your GPU Vulkan driver package (e.g. Mesa Vulkan drivers) or set VK_DRIVER_FILES"
                    .to_string(),
            ),
        };
    }

    let short_names = short_file_names(&found);
    let full_paths: Vec<String> = found
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    Check {
        id: "graphics.vulkan_icd",
        category: CAT_GRAPHICS,
        name: "Vulkan ICD manifests",
        status: Status::Ok,
        summary: format!("{} ICD manifest(s) found: {short_names}", found.len()),
        detail: Some(full_paths.join(", ")),
        hint: None,
    }
}

fn collect_icd_jsons(probe: &dyn Probe, dir: &Path, out: &mut BTreeSet<PathBuf>) {
    let Some(entries) = probe.read_dir_entries(dir) else {
        return;
    };
    for entry in entries {
        if entry.name.ends_with(".json")
            && matches!(entry.kind, EntryKind::File | EntryKind::Symlink)
        {
            out.insert(entry.path);
        }
    }
}

fn short_file_names(paths: &BTreeSet<PathBuf>) -> String {
    paths
        .iter()
        .map(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.to_string_lossy().into_owned())
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_vulkan_loader(probe: &dyn Probe, os: &str) -> Check {
    if let Some(custom) = env_non_empty(probe, "ROSEMARY_VULKAN_LIBRARY") {
        return match probe.can_load_library(&custom) {
            Ok(()) => Check {
                id: "graphics.vulkan_loader",
                category: CAT_GRAPHICS,
                name: "Vulkan loader library",
                status: Status::Ok,
                summary: format!("loaded {custom} (via ROSEMARY_VULKAN_LIBRARY)"),
                detail: None,
                hint: None,
            },
            Err(err) => Check {
                id: "graphics.vulkan_loader",
                category: CAT_GRAPHICS,
                name: "Vulkan loader library",
                status: Status::Fail,
                summary: format!("could not load ROSEMARY_VULKAN_LIBRARY ({custom})"),
                detail: Some(err),
                hint: Some(
                    "Fix or unset ROSEMARY_VULKAN_LIBRARY so Rosemary can load the system Vulkan loader"
                        .to_string(),
                ),
            },
        };
    }

    let candidates: &[&str] = if os == "macos" {
        &[
            "libvulkan.dylib",
            "libvulkan.1.dylib",
            "libMoltenVK.dylib",
            "/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib",
            "/usr/local/opt/molten-vk/lib/libMoltenVK.dylib",
        ]
    } else {
        &["libvulkan.so.1", "libvulkan.so"]
    };

    let mut errors = Vec::new();
    for candidate in candidates {
        match probe.can_load_library(candidate) {
            Ok(()) => {
                return Check {
                    id: "graphics.vulkan_loader",
                    category: CAT_GRAPHICS,
                    name: "Vulkan loader library",
                    status: Status::Ok,
                    summary: format!("loaded {candidate}"),
                    detail: None,
                    hint: None,
                };
            }
            Err(err) => errors.push(format!("{candidate}: {err}")),
        }
    }

    let hint = if os == "macos" {
        "Install MoltenVK (brew install molten-vk) or set ROSEMARY_VULKAN_LIBRARY"
    } else {
        "Install the Vulkan loader (libvulkan1 / vulkan-icd-loader) or set ROSEMARY_VULKAN_LIBRARY"
    };
    Check {
        id: "graphics.vulkan_loader",
        category: CAT_GRAPHICS,
        name: "Vulkan loader library",
        status: Status::Fail,
        summary: format!("could not load {}", candidates[0]),
        detail: Some(errors.join("; ")),
        hint: Some(hint.to_string()),
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct VulkanGpu {
    device_name: String,
    device_type: Option<String>,
    driver_name: Option<String>,
    api_version: Option<String>,
}

impl VulkanGpu {
    fn is_software(&self) -> bool {
        self.device_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("CPU"))
    }

    fn short_label(&self) -> String {
        let mut tags = Vec::new();
        if let Some(driver) = &self.driver_name {
            tags.push(driver.as_str());
        }
        if let Some(api) = &self.api_version {
            tags.push(api.as_str());
        }
        if tags.is_empty() {
            self.device_name.clone()
        } else {
            format!("{} [{}]", self.device_name, tags.join(", "))
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct VulkanSummary {
    instance_version: Option<String>,
    gpus: Vec<VulkanGpu>,
}

/// Parse `vulkaninfo --summary` stdout while ignoring device/driver UUIDs.
fn parse_vulkaninfo_summary(stdout: &str) -> VulkanSummary {
    let mut summary = VulkanSummary::default();
    let mut current: Option<VulkanGpu> = None;

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if let Some(ver) = line.strip_prefix("Vulkan Instance Version:") {
            let ver = ver.trim();
            if !ver.is_empty() {
                summary.instance_version = Some(ver.to_string());
            }
            continue;
        }
        if is_gpu_header(line) {
            if let Some(gpu) = current.take()
                && !gpu.device_name.is_empty()
            {
                summary.gpus.push(gpu);
            }
            current = Some(VulkanGpu::default());
            continue;
        }
        let Some(gpu) = current.as_mut() else {
            continue;
        };
        if let Some((key, value)) = line.split_once('=') {
            let key = key.trim();
            let value = value.trim();
            match key {
                "deviceName" => gpu.device_name = value.to_string(),
                "deviceType" => {
                    gpu.device_type = Some(
                        value
                            .strip_prefix("PHYSICAL_DEVICE_TYPE_")
                            .unwrap_or(value)
                            .to_string(),
                    );
                }
                "driverName" => gpu.driver_name = Some(value.to_string()),
                "apiVersion" => gpu.api_version = Some(value.to_string()),
                _ => {}
            }
        }
    }
    if let Some(gpu) = current
        && !gpu.device_name.is_empty()
    {
        summary.gpus.push(gpu);
    }
    summary
}

fn is_gpu_header(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("GPU") else {
        return false;
    };
    let Some(digits) = rest.strip_suffix(':') else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn check_vulkan_gpus(probe: &dyn Probe) -> Check {
    match probe.run_command("vulkaninfo", &["--summary"], VULKANINFO_TIMEOUT) {
        CommandResult::NotFound => Check {
            id: "graphics.vulkan_gpus",
            category: CAT_GRAPHICS,
            name: "Vulkan GPU devices",
            status: Status::Info,
            summary: "vulkaninfo not installed; skipped GPU enumeration".to_string(),
            detail: Some("install vulkan-tools to inspect detected Vulkan GPUs".to_string()),
            hint: None,
        },
        CommandResult::TimedOut => Check {
            id: "graphics.vulkan_gpus",
            category: CAT_GRAPHICS,
            name: "Vulkan GPU devices",
            status: Status::Warn,
            summary: format!(
                "vulkaninfo --summary timed out after {}s",
                VULKANINFO_TIMEOUT.as_secs()
            ),
            detail: None,
            hint: Some("Check GPU driver health and active Vulkan ICD manifests".to_string()),
        },
        CommandResult::Error(err) => Check {
            id: "graphics.vulkan_gpus",
            category: CAT_GRAPHICS,
            name: "Vulkan GPU devices",
            status: Status::Warn,
            summary: format!("could not run vulkaninfo: {err}"),
            detail: None,
            hint: Some("Verify vulkaninfo permissions and Vulkan driver installation".to_string()),
        },
        CommandResult::Exited {
            code,
            stdout,
            stderr,
        } => {
            let parsed = parse_vulkaninfo_summary(&stdout);
            if parsed.gpus.is_empty() {
                let reason = match code {
                    Some(0) => "no Vulkan physical devices reported".to_string(),
                    Some(c) => format!("vulkaninfo --summary exited with status {c}"),
                    None => "vulkaninfo --summary terminated by signal".to_string(),
                };
                let detail =
                    first_non_empty_lines(&stderr, 3).or_else(|| first_non_empty_lines(&stdout, 3));
                return Check {
                    id: "graphics.vulkan_gpus",
                    category: CAT_GRAPHICS,
                    name: "Vulkan GPU devices",
                    status: Status::Warn,
                    summary: reason,
                    detail,
                    hint: Some(
                        "Verify Vulkan ICD manifests and GPU render node access (/dev/dri/renderD*)"
                            .to_string(),
                    ),
                };
            }

            let labels: Vec<String> = parsed.gpus.iter().map(VulkanGpu::short_label).collect();
            let mut detail_lines = Vec::new();
            if let Some(ver) = &parsed.instance_version {
                detail_lines.push(format!("Vulkan instance {ver}"));
            }
            for (idx, gpu) in parsed.gpus.iter().enumerate() {
                let kind = gpu.device_type.as_deref().unwrap_or("UNKNOWN");
                let driver = gpu.driver_name.as_deref().unwrap_or("unknown driver");
                let api = gpu.api_version.as_deref().unwrap_or("?");
                detail_lines.push(format!(
                    "GPU{idx}: {} ({kind}, {driver}, Vulkan {api})",
                    gpu.device_name
                ));
            }
            let detail = Some(detail_lines.join("\n"));

            if parsed.gpus.iter().all(VulkanGpu::is_software) {
                return Check {
                    id: "graphics.vulkan_gpus",
                    category: CAT_GRAPHICS,
                    name: "Vulkan GPU devices",
                    status: Status::Warn,
                    summary: format!("software Vulkan renderer only: {}", labels.join(", ")),
                    detail,
                    hint: Some(
                        "Hardware Vulkan acceleration was not detected; verify your GPU ICD and /dev/dri permissions"
                            .to_string(),
                    ),
                };
            }

            Check {
                id: "graphics.vulkan_gpus",
                category: CAT_GRAPHICS,
                name: "Vulkan GPU devices",
                status: Status::Ok,
                summary: format!("{} Vulkan GPU(s): {}", parsed.gpus.len(), labels.join(", ")),
                detail,
                hint: None,
            }
        }
    }
}

fn first_non_empty_lines(text: &str, max_lines: usize) -> Option<String> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(max_lines)
        .collect();
    (!lines.is_empty()).then(|| lines.join(" | "))
}

fn check_display_session(probe: &dyn Probe, os: &str) -> Check {
    if os == "macos" {
        return Check {
            id: "desktop.display",
            category: CAT_DESKTOP,
            name: "Display session",
            status: Status::Ok,
            summary: "macOS native window server".to_string(),
            detail: None,
            hint: None,
        };
    }

    let wayland = env_non_empty(probe, "WAYLAND_DISPLAY");
    let x11 = env_non_empty(probe, "DISPLAY");
    let runtime_dir = env_non_empty(probe, "XDG_RUNTIME_DIR");

    if wayland.is_none() && x11.is_none() {
        return Check {
            id: "desktop.display",
            category: CAT_DESKTOP,
            name: "Display session",
            status: Status::Warn,
            summary: "neither WAYLAND_DISPLAY nor DISPLAY is set (headless)".to_string(),
            detail: Some("CLI guests can run, but GUI apps cannot open windows".to_string()),
            hint: Some("Run from a Wayland or X11 desktop session for GUI apps".to_string()),
        };
    }

    let mut wayland_socket_missing = None;
    let mut details = Vec::new();
    if let Some(ref w) = wayland {
        let socket_path = if Path::new(w).is_absolute() {
            Some(PathBuf::from(w))
        } else {
            runtime_dir.as_deref().map(|dir| Path::new(dir).join(w))
        };
        match socket_path {
            Some(path) => match probe.stat_path(&path) {
                Some(_) => details.push(format!("Wayland socket present: {}", path.display())),
                None => {
                    details.push(format!("Wayland socket missing: {}", path.display()));
                    wayland_socket_missing = Some(path);
                }
            },
            None => details.push(format!(
                "WAYLAND_DISPLAY={w} set, but XDG_RUNTIME_DIR is unset so socket path cannot be verified"
            )),
        }
    }
    if let Some(ref d) = x11 {
        details.push(format!("DISPLAY={d}"));
    }

    let detail = (!details.is_empty()).then(|| details.join("; "));
    if let Some(missing_path) = wayland_socket_missing
        && x11.is_none()
    {
        return Check {
            id: "desktop.display",
            category: CAT_DESKTOP,
            name: "Display session",
            status: Status::Warn,
            summary: format!(
                "WAYLAND_DISPLAY={} set, but socket not found at {}",
                wayland.as_deref().unwrap_or(""),
                missing_path.display()
            ),
            detail,
            hint: Some(
                "Ensure your Wayland compositor is running and XDG_RUNTIME_DIR matches it"
                    .to_string(),
            ),
        };
    }

    let summary = match (&wayland, &x11) {
        (Some(w), Some(d)) => format!("Wayland ({w}), X11 ({d})"),
        (Some(w), None) => format!("Wayland ({w})"),
        (None, Some(d)) => format!("X11 ({d})"),
        (None, None) => unreachable!(),
    };
    Check {
        id: "desktop.display",
        category: CAT_DESKTOP,
        name: "Display session",
        status: Status::Ok,
        summary,
        detail,
        hint: None,
    }
}

fn check_sdl3_library(probe: &dyn Probe, os: &str) -> Check {
    let candidates: &[&str] = if os == "macos" {
        &[
            "libSDL3.0.dylib",
            "libSDL3.dylib",
            "/opt/homebrew/lib/libSDL3.dylib",
            "/usr/local/lib/libSDL3.dylib",
        ]
    } else {
        &["libSDL3.so.0", "libSDL3.so"]
    };

    let mut errors = Vec::new();
    for candidate in candidates {
        match probe.can_load_library(candidate) {
            Ok(()) => {
                return Check {
                    id: "desktop.sdl3",
                    category: CAT_DESKTOP,
                    name: "SDL3 library",
                    status: Status::Ok,
                    summary: format!("loaded {candidate}"),
                    detail: None,
                    hint: None,
                };
            }
            Err(err) => errors.push(format!("{candidate}: {err}")),
        }
    }

    let hint = if os == "macos" {
        "Install SDL3 via Homebrew: brew install sdl3"
    } else {
        "Install SDL3 (libsdl3 / sdl3) so Rosemary can create windows and handle input/audio"
    };
    Check {
        id: "desktop.sdl3",
        category: CAT_DESKTOP,
        name: "SDL3 library",
        status: Status::Fail,
        summary: format!("could not load {}", candidates[0]),
        detail: Some(errors.join("; ")),
        hint: Some(hint.to_string()),
    }
}

fn check_xdg_runtime_dir(probe: &dyn Probe, os: &str) -> Check {
    if os == "macos" {
        return Check {
            id: "desktop.runtime_dir",
            category: CAT_DESKTOP,
            name: "XDG runtime directory",
            status: Status::Info,
            summary: "macOS uses Darwin user temp directory".to_string(),
            detail: None,
            hint: None,
        };
    }

    let Some(dir_str) = env_non_empty(probe, "XDG_RUNTIME_DIR") else {
        return Check {
            id: "desktop.runtime_dir",
            category: CAT_DESKTOP,
            name: "XDG runtime directory",
            status: Status::Warn,
            summary: "XDG_RUNTIME_DIR is not set".to_string(),
            detail: Some(
                "Rosemary falls back to /tmp/rosemary-<uid>; Wayland, PipeWire, and D-Bus socket discovery may fail"
                    .to_string(),
            ),
            hint: Some(
                "Ensure PAM/systemd-logind sets XDG_RUNTIME_DIR (typically /run/user/$(id -u))"
                    .to_string(),
            ),
        };
    };

    let path = Path::new(&dir_str);
    let Some(info) = probe.stat_path(path) else {
        return Check {
            id: "desktop.runtime_dir",
            category: CAT_DESKTOP,
            name: "XDG runtime directory",
            status: Status::Fail,
            summary: format!("XDG_RUNTIME_DIR ({dir_str}) does not exist"),
            detail: None,
            hint: Some("Point XDG_RUNTIME_DIR to an existing private user directory".to_string()),
        };
    };
    if info.resolved_kind != Some(EntryKind::Dir) {
        return Check {
            id: "desktop.runtime_dir",
            category: CAT_DESKTOP,
            name: "XDG runtime directory",
            status: Status::Fail,
            summary: format!("XDG_RUNTIME_DIR ({dir_str}) is not a directory"),
            detail: None,
            hint: Some(
                "Point XDG_RUNTIME_DIR to a writable directory owned by your user".to_string(),
            ),
        };
    }
    if !info.writable {
        return Check {
            id: "desktop.runtime_dir",
            category: CAT_DESKTOP,
            name: "XDG runtime directory",
            status: Status::Fail,
            summary: format!("XDG_RUNTIME_DIR ({dir_str}) is not writable"),
            detail: info.mode.map(|m| format!("mode {m:04o}")),
            hint: Some(format!(
                "Ensure {dir_str} is owned by your user with mode 0700"
            )),
        };
    }

    Check {
        id: "desktop.runtime_dir",
        category: CAT_DESKTOP,
        name: "XDG runtime directory",
        status: Status::Ok,
        summary: format!("{dir_str} (writable)"),
        detail: info.mode.map(|m| format!("mode {m:04o}")),
        hint: None,
    }
}

/// Extract `unix:path=...` entries from a D-Bus address string.
fn parse_dbus_unix_paths(address: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for transport in address.split(';') {
        let Some(params) = transport.strip_prefix("unix:") else {
            continue;
        };
        for pair in params.split(',') {
            if let Some(raw_path) = pair.strip_prefix("path=")
                && !raw_path.is_empty()
            {
                paths.push(PathBuf::from(raw_path));
            }
        }
    }
    paths
}

fn check_dbus_session(probe: &dyn Probe, os: &str) -> Check {
    if os == "macos" {
        return Check {
            id: "desktop.dbus",
            category: CAT_DESKTOP,
            name: "D-Bus session bus",
            status: Status::Info,
            summary: "not used on macOS".to_string(),
            detail: None,
            hint: None,
        };
    }

    if let Some(addr) = env_non_empty(probe, "DBUS_SESSION_BUS_ADDRESS") {
        let unix_paths = parse_dbus_unix_paths(&addr);
        if unix_paths.is_empty() {
            return Check {
                id: "desktop.dbus",
                category: CAT_DESKTOP,
                name: "D-Bus session bus",
                status: Status::Ok,
                summary: "DBUS_SESSION_BUS_ADDRESS is set".to_string(),
                detail: Some(addr),
                hint: None,
            };
        }
        let existing: Vec<&PathBuf> = unix_paths
            .iter()
            .filter(|p| probe.stat_path(p).is_some())
            .collect();
        if !existing.is_empty() {
            return Check {
                id: "desktop.dbus",
                category: CAT_DESKTOP,
                name: "D-Bus session bus",
                status: Status::Ok,
                summary: "session bus configured and socket present".to_string(),
                detail: Some(addr),
                hint: None,
            };
        }
        return Check {
            id: "desktop.dbus",
            category: CAT_DESKTOP,
            name: "D-Bus session bus",
            status: Status::Warn,
            summary: format!(
                "DBUS_SESSION_BUS_ADDRESS socket missing ({})",
                unix_paths[0].display()
            ),
            detail: Some(addr),
            hint: Some(
                "Verify your user D-Bus session daemon is running (systemctl --user status dbus.socket)"
                    .to_string(),
            ),
        };
    }

    if let Some(runtime_dir) = env_non_empty(probe, "XDG_RUNTIME_DIR") {
        let default_bus = Path::new(&runtime_dir).join("bus");
        if probe.stat_path(&default_bus).is_some() {
            return Check {
                id: "desktop.dbus",
                category: CAT_DESKTOP,
                name: "D-Bus session bus",
                status: Status::Ok,
                summary: format!(
                    "default session bus socket present ({})",
                    default_bus.display()
                ),
                detail: Some(
                    "DBUS_SESSION_BUS_ADDRESS unset; standard XDG_RUNTIME_DIR/bus socket exists"
                        .to_string(),
                ),
                hint: None,
            };
        }
    }

    Check {
        id: "desktop.dbus",
        category: CAT_DESKTOP,
        name: "D-Bus session bus",
        status: Status::Warn,
        summary: "no D-Bus session bus configured or socket found".to_string(),
        detail: Some(
            "global menus, portals, and notifications require a user session bus".to_string(),
        ),
        hint: Some(
            "Start a user D-Bus session (systemd user session or dbus-run-session)".to_string(),
        ),
    }
}

fn check_desktop_portals(probe: &dyn Probe, os: &str) -> Check {
    if os == "macos" {
        return Check {
            id: "desktop.portals",
            category: CAT_DESKTOP,
            name: "Desktop portals & notifications",
            status: Status::Info,
            summary: "macOS uses native frameworks".to_string(),
            detail: None,
            hint: None,
        };
    }

    let mut portal_sources = Vec::new();
    let mut notify_sources = Vec::new();

    if let CommandResult::Exited {
        code: Some(0),
        stdout,
        ..
    } = probe.run_command(
        "busctl",
        &["--user", "list", "--no-legend"],
        QUICK_COMMAND_TIMEOUT,
    ) {
        for line in stdout.lines() {
            let name = line.split_whitespace().next().unwrap_or("");
            if name == DBUS_PORTAL_NAME {
                portal_sources.push("session bus".to_string());
            } else if name == DBUS_NOTIFICATIONS_NAME {
                notify_sources.push("session bus".to_string());
            }
        }
    }

    if let Some(runtime_dir) = env_non_empty(probe, "XDG_RUNTIME_DIR") {
        let doc_portal = Path::new(&runtime_dir).join("doc");
        if probe.stat_path(&doc_portal).is_some() {
            portal_sources.push(format!("{}", doc_portal.display()));
        }
    }

    for dir in dbus_service_dirs(probe) {
        let portal_file = dir.join(DBUS_PORTAL_SERVICE_FILE);
        if probe.stat_path(&portal_file).is_some() {
            portal_sources.push(portal_file.to_string_lossy().into_owned());
        }
        let notify_file = dir.join(DBUS_NOTIFICATIONS_SERVICE_FILE);
        if probe.stat_path(&notify_file).is_some() {
            notify_sources.push(notify_file.to_string_lossy().into_owned());
        }
    }

    let has_portal = !portal_sources.is_empty();
    let has_notify = !notify_sources.is_empty();
    let details = [
        format!(
            "portal: {}",
            if has_portal {
                portal_sources.join(", ")
            } else {
                "not detected".to_string()
            }
        ),
        format!(
            "notifications: {}",
            if has_notify {
                notify_sources.join(", ")
            } else {
                "not detected".to_string()
            }
        ),
    ];
    let detail = Some(details.join("; "));

    match (has_portal, has_notify) {
        (true, true) => Check {
            id: "desktop.portals",
            category: CAT_DESKTOP,
            name: "Desktop portals & notifications",
            status: Status::Ok,
            summary: "XDG Desktop Portal and Notifications available".to_string(),
            detail,
            hint: None,
        },
        (true, false) => Check {
            id: "desktop.portals",
            category: CAT_DESKTOP,
            name: "Desktop portals & notifications",
            status: Status::Warn,
            summary: "XDG Desktop Portal available; Notifications service not detected".to_string(),
            detail,
            hint: Some(
                "Start a desktop notification daemon (e.g. mako, dunst, or your desktop shell)"
                    .to_string(),
            ),
        },
        (false, true) => Check {
            id: "desktop.portals",
            category: CAT_DESKTOP,
            name: "Desktop portals & notifications",
            status: Status::Warn,
            summary: "Notifications available; XDG Desktop Portal not detected".to_string(),
            detail,
            hint: Some(
                "Install xdg-desktop-portal and a backend for your desktop environment".to_string(),
            ),
        },
        (false, false) => Check {
            id: "desktop.portals",
            category: CAT_DESKTOP,
            name: "Desktop portals & notifications",
            status: Status::Warn,
            summary: "neither XDG Desktop Portal nor Notifications service detected".to_string(),
            detail,
            hint: Some(
                "Install xdg-desktop-portal and run a notification daemon for theme detection, dialogs, and alerts"
                    .to_string(),
            ),
        },
    }
}

fn dbus_service_dirs(probe: &dyn Probe) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(xdg_data) = env_non_empty(probe, "XDG_DATA_HOME") {
        dirs.push(PathBuf::from(xdg_data).join("dbus-1/services"));
    } else if let Some(home) = env_non_empty(probe, "HOME") {
        dirs.push(PathBuf::from(home).join(".local/share/dbus-1/services"));
    }
    dirs.push(PathBuf::from("/usr/share/dbus-1/services"));
    dirs.push(PathBuf::from("/usr/local/share/dbus-1/services"));
    dirs
}

fn check_audio_sockets(probe: &dyn Probe, os: &str) -> Check {
    if os == "macos" {
        return Check {
            id: "desktop.audio",
            category: CAT_DESKTOP,
            name: "Audio sockets",
            status: Status::Ok,
            summary: "macOS native CoreAudio".to_string(),
            detail: None,
            hint: None,
        };
    }

    let runtime_dir = env_non_empty(probe, "XDG_RUNTIME_DIR");
    let pw_dir = env_non_empty(probe, "PIPEWIRE_RUNTIME_DIR").or_else(|| runtime_dir.clone());
    let pipewire_path = pw_dir
        .as_deref()
        .map(|dir| Path::new(dir).join("pipewire-0"));
    let pipewire_ok = pipewire_path
        .as_deref()
        .is_some_and(|p| probe.stat_path(p).is_some());

    let pulse_env = env_non_empty(probe, "PULSE_SERVER");
    let (pulse_ok, pulse_desc) = if let Some(ref server) = pulse_env {
        if let Some(unix_path) = server.strip_prefix("unix:") {
            let exists = probe.stat_path(Path::new(unix_path)).is_some();
            (exists, Some(format!("PULSE_SERVER={server}")))
        } else if server.starts_with('/') {
            let exists = probe.stat_path(Path::new(server)).is_some();
            (exists, Some(format!("PULSE_SERVER={server}")))
        } else {
            (true, Some(format!("PULSE_SERVER={server}")))
        }
    } else if let Some(ref dir) = runtime_dir {
        let sock = Path::new(dir).join("pulse/native");
        let exists = probe.stat_path(&sock).is_some();
        (exists, Some(sock.to_string_lossy().into_owned()))
    } else {
        (false, None)
    };

    let mut found = Vec::new();
    let mut details = Vec::new();
    if pipewire_ok {
        found.push("PipeWire");
        if let Some(p) = &pipewire_path {
            details.push(format!("PipeWire: {}", p.display()));
        }
    }
    if pulse_ok {
        found.push("PulseAudio");
        if let Some(p) = &pulse_desc {
            details.push(format!("PulseAudio: {p}"));
        }
    }

    if !found.is_empty() {
        return Check {
            id: "desktop.audio",
            category: CAT_DESKTOP,
            name: "Audio sockets",
            status: Status::Ok,
            summary: format!("{} socket(s) present", found.join(" + ")),
            detail: (!details.is_empty()).then(|| details.join("; ")),
            hint: None,
        };
    }

    Check {
        id: "desktop.audio",
        category: CAT_DESKTOP,
        name: "Audio sockets",
        status: Status::Warn,
        summary: "no PipeWire or PulseAudio socket found in XDG_RUNTIME_DIR".to_string(),
        detail: runtime_dir.map(|d| format!("checked {d}/pipewire-0 and {d}/pulse/native")),
        hint: Some(
            "Start PipeWire or PulseAudio (systemctl --user start pipewire pipewire-pulse) for guest audio"
                .to_string(),
        ),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PrefixTarget {
    Explicit(PathBuf),
    FromEnv(PathBuf),
    Default(PathBuf),
    Disabled,
    MacosUnprefixed,
    Unresolvable,
}

impl PrefixTarget {
    fn path(&self) -> Option<&Path> {
        match self {
            PrefixTarget::Explicit(p) | PrefixTarget::FromEnv(p) | PrefixTarget::Default(p) => {
                Some(p.as_path())
            }
            PrefixTarget::Disabled | PrefixTarget::MacosUnprefixed | PrefixTarget::Unresolvable => {
                None
            }
        }
    }

    fn source(&self) -> &'static str {
        match self {
            PrefixTarget::Explicit(_) => "--prefix",
            PrefixTarget::FromEnv(_) => "ROSEMARY_PREFIX",
            PrefixTarget::Default(_) => "default",
            PrefixTarget::Disabled => "ROSEMARY_PREFIX=off",
            PrefixTarget::MacosUnprefixed => "macOS default",
            PrefixTarget::Unresolvable => "unset",
        }
    }

    fn create_hint_cmd(&self) -> String {
        match self {
            PrefixTarget::Default(_) => "rosemary prefix create".to_string(),
            PrefixTarget::Explicit(p) | PrefixTarget::FromEnv(p) => {
                format!("rosemary prefix create {}", p.display())
            }
            _ => "rosemary prefix create".to_string(),
        }
    }
}

fn resolve_prefix(probe: &dyn Probe, cli_prefix: Option<&Path>, os: &str) -> PrefixTarget {
    if let Some(dir) = cli_prefix {
        return PrefixTarget::Explicit(dir.to_path_buf());
    }
    if let Some(named) = probe.env("ROSEMARY_PREFIX") {
        return match prefix::layout::setting_from(Some(named)) {
            prefix::layout::Setting::Off => PrefixTarget::Disabled,
            prefix::layout::Setting::At(dir) => PrefixTarget::FromEnv(dir),
        };
    }
    if os == "macos" {
        return PrefixTarget::MacosUnprefixed;
    }
    match prefix::layout::default_directory(probe.env("XDG_DATA_HOME"), probe.env("HOME")) {
        Some(dir) => PrefixTarget::Default(dir),
        None => PrefixTarget::Unresolvable,
    }
}

struct PrefixHealthOutcome {
    check: Check,
    initialized: bool,
    dev_ino: Option<(u64, u64)>,
}

fn check_prefix_health(probe: &dyn Probe, target: &PrefixTarget) -> PrefixHealthOutcome {
    let make_outcome = |check, initialized, dev_ino| PrefixHealthOutcome {
        check,
        initialized,
        dev_ino,
    };

    match target {
        PrefixTarget::Disabled => {
            return make_outcome(
                Check {
                    id: "prefix.health",
                    category: CAT_PREFIX,
                    name: "Prefix directory & layout",
                    status: Status::Info,
                    summary: "prefix disabled via ROSEMARY_PREFIX".to_string(),
                    detail: None,
                    hint: None,
                },
                false,
                None,
            );
        }
        PrefixTarget::MacosUnprefixed => {
            return make_outcome(
                Check {
                    id: "prefix.health",
                    category: CAT_PREFIX,
                    name: "Prefix directory & layout",
                    status: Status::Info,
                    summary: "running unprefixed (macOS default)".to_string(),
                    detail: Some(
                        "pass --prefix DIR or set ROSEMARY_PREFIX to inspect a prefix".to_string(),
                    ),
                    hint: None,
                },
                false,
                None,
            );
        }
        PrefixTarget::Unresolvable => {
            return make_outcome(
                Check {
                    id: "prefix.health",
                    category: CAT_PREFIX,
                    name: "Prefix directory & layout",
                    status: Status::Fail,
                    summary: "cannot resolve prefix directory ($XDG_DATA_HOME and $HOME are unset)"
                        .to_string(),
                    detail: None,
                    hint: Some("Pass --prefix DIR, set ROSEMARY_PREFIX, or set HOME".to_string()),
                },
                false,
                None,
            );
        }
        _ => {}
    }

    let prefix_dir = target.path().expect("resolved target has a path");
    let display = prefix_dir.display();
    let create_cmd = target.create_hint_cmd();
    let source = target.source();

    let Some(dir_info) = probe.stat_path(prefix_dir) else {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Warn,
                summary: format!("{display} does not exist (not initialized)"),
                detail: Some(format!("resolved via {source}")),
                hint: Some(format!("Initialize the prefix with: {create_cmd}")),
            },
            false,
            None,
        );
    };

    if dir_info.resolved_kind != Some(EntryKind::Dir) {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Fail,
                summary: format!("{display} exists but is not a directory"),
                detail: Some(format!("resolved via {source}")),
                hint: Some("Choose a directory for --prefix / ROSEMARY_PREFIX".to_string()),
            },
            false,
            None,
        );
    }

    if !dir_info.writable {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Fail,
                summary: format!("{display} is not writable"),
                detail: Some(format!("resolved via {source}")),
                hint: Some(format!("Fix ownership and permissions on {display}")),
            },
            false,
            dir_info.dev_ino,
        );
    }

    let state_path = prefix::layout::state_path(prefix_dir);
    let root_path = prefix_dir.join(prefix::layout::DRIVE);
    let has_state = probe
        .stat_path(&state_path)
        .is_some_and(|i| i.resolved_kind == Some(EntryKind::File));
    let root_info = probe.stat_path(&root_path);
    let has_root_dir = root_info
        .as_ref()
        .is_some_and(|i| i.resolved_kind == Some(EntryKind::Dir));

    if !has_state && !has_root_dir {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Warn,
                summary: format!("{display} exists but is not initialized"),
                detail: Some(format!(
                    "resolved via {source}; missing .rosemary/state.yaml and root/"
                )),
                hint: Some(format!("Initialize the prefix with: {create_cmd}")),
            },
            false,
            dir_info.dev_ino,
        );
    }

    if !has_state && has_root_dir {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Warn,
                summary: format!("{display} has root/ but is missing .rosemary/state.yaml"),
                detail: Some(format!("resolved via {source}")),
                hint: Some(format!("Initialize prefix metadata with: {create_cmd}")),
            },
            false,
            dir_info.dev_ino,
        );
    }

    if has_state && !has_root_dir {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Fail,
                summary: format!("{display} is missing its root/ directory"),
                detail: Some(format!(
                    "resolved via {source}; .rosemary/state.yaml exists"
                )),
                hint: Some(format!(
                    "Repair the prefix with: rosemary prefix repair {display} (or {create_cmd})"
                )),
            },
            false,
            dir_info.dev_ino,
        );
    }

    if root_info.as_ref().is_some_and(|i| !i.writable) {
        return make_outcome(
            Check {
                id: "prefix.health",
                category: CAT_PREFIX,
                name: "Prefix directory & layout",
                status: Status::Fail,
                summary: format!("{}/root is not writable", display),
                detail: Some(format!("resolved via {source}")),
                hint: Some(format!("Fix write permissions on {}/root", display)),
            },
            true,
            dir_info.dev_ino,
        );
    }

    let mut detail_parts = vec![
        format!("resolved via {source}"),
        "root/ writable".to_string(),
    ];
    if let Some(state_yaml) = probe.read_to_string(&state_path)
        && let Some(meta) = summarize_state_yaml(&state_yaml)
    {
        detail_parts.push(meta);
    }

    make_outcome(
        Check {
            id: "prefix.health",
            category: CAT_PREFIX,
            name: "Prefix directory & layout",
            status: Status::Ok,
            summary: format!("{display} initialized and writable (root/ present)"),
            detail: Some(detail_parts.join("; ")),
            hint: None,
        },
        true,
        dir_info.dev_ino,
    )
}

fn summarize_state_yaml(content: &str) -> Option<String> {
    let mut runtime_version = None;
    let mut base_arch = None;
    let mut base_tag = None;
    let mut in_base = false;

    for raw in content.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !raw.starts_with(' ') && !raw.starts_with('\t') {
            in_base = trimmed == "base:";
            continue;
        }
        if let Some((key, val)) = trimmed.split_once(':') {
            let val = val.trim().trim_matches('"').trim_matches('\'');
            if val.is_empty() {
                continue;
            }
            if key == "runtime_version" {
                runtime_version = Some(val.to_string());
            } else if in_base && key == "arch" {
                base_arch = Some(val.to_string());
            } else if in_base && key == "tag" {
                base_tag = Some(val.to_string());
            }
        }
    }

    let mut parts = Vec::new();
    if let Some(ver) = runtime_version {
        parts.push(format!("created by rosemary {ver}"));
    }
    match (base_arch, base_tag) {
        (Some(arch), Some(tag)) => parts.push(format!("base: {arch} ({tag})")),
        (Some(arch), None) => parts.push(format!("base: {arch}")),
        (None, Some(tag)) => parts.push(format!("base: {tag}")),
        (None, None) => parts.push("base: none".to_string()),
    }
    (!parts.is_empty()).then(|| parts.join("; "))
}

fn check_prefix_apps(probe: &dyn Probe, target: &PrefixTarget, initialized: bool) -> Check {
    let Some(prefix_dir) = target.path() else {
        return Check {
            id: "prefix.apps",
            category: CAT_PREFIX,
            name: "Installed applications",
            status: Status::Info,
            summary: "skipped (no active prefix)".to_string(),
            detail: None,
            hint: None,
        };
    };

    let apps_dir = prefix_dir.join(prefix::layout::DRIVE).join("Applications");
    let Some(info) = probe.stat_path(&apps_dir) else {
        let status = if initialized {
            Status::Warn
        } else {
            Status::Info
        };
        let hint = initialized.then(|| {
            format!(
                "Restore standard prefix directories with: {}",
                target.create_hint_cmd()
            )
        });
        return Check {
            id: "prefix.apps",
            category: CAT_PREFIX,
            name: "Installed applications",
            status,
            summary: if initialized {
                "root/Applications directory is missing".to_string()
            } else {
                "skipped (prefix not initialized)".to_string()
            },
            detail: Some(format!("expected {}", apps_dir.display())),
            hint,
        };
    };

    if info.resolved_kind != Some(EntryKind::Dir) {
        return Check {
            id: "prefix.apps",
            category: CAT_PREFIX,
            name: "Installed applications",
            status: Status::Warn,
            summary: "root/Applications is not a directory".to_string(),
            detail: Some(apps_dir.to_string_lossy().into_owned()),
            hint: Some(format!(
                "Inspect {} and repair the prefix layout",
                apps_dir.display()
            )),
        };
    }

    let entries = probe.read_dir_entries(&apps_dir).unwrap_or_default();
    let apps: Vec<String> = entries
        .into_iter()
        .filter(|e| {
            e.name.ends_with(".app") && matches!(e.kind, EntryKind::Dir | EntryKind::Symlink)
        })
        .map(|e| e.name)
        .collect();

    let count = apps.len();
    let noun = if count == 1 { "bundle" } else { "bundles" };
    let detail = if apps.is_empty() {
        Some(format!("scanned {}", apps_dir.display()))
    } else {
        Some(format!("{}: {}", apps_dir.display(), apps.join(", ")))
    };

    Check {
        id: "prefix.apps",
        category: CAT_PREFIX,
        name: "Installed applications",
        status: Status::Ok,
        summary: format!("{count} .app {noun} in root/Applications"),
        detail,
        hint: None,
    }
}

fn check_prefix_runtime(
    probe: &dyn Probe,
    target: &PrefixTarget,
    prefix_dev_ino: Option<(u64, u64)>,
) -> Check {
    let Some(prefix_dir) = target.path() else {
        return Check {
            id: "prefix.runtime",
            category: CAT_PREFIX,
            name: "Prefix locks & runtime sockets",
            status: Status::Info,
            summary: "skipped (no active prefix)".to_string(),
            detail: None,
            hint: None,
        };
    };

    let mut hard_errors = Vec::new();
    let mut warnings = Vec::new();
    let mut hints = Vec::new();
    let mut details = Vec::new();

    // 1. Prefix maintenance lock and repair staging directory inside `.rosemary/`.
    let control_dir = prefix_dir.join(prefix::layout::CONTROL);
    let prefix_lock = control_dir.join("lock");
    let repair_dir = control_dir.join("repair");
    let prefix_lock_status = probe.check_lock_status(&prefix_lock);
    if prefix_lock_status == LockStatus::Locked {
        details.push(format!(
            "active maintenance lock: {}",
            prefix_lock.display()
        ));
    }
    if probe.stat_path(&repair_dir).is_some() && prefix_lock_status != LockStatus::Locked {
        warnings.push(format!(
            "stale repair staging directory ({})",
            repair_dir.display()
        ));
        hints.push(format!(
            "Run `rosemary prefix repair` or remove stale staging directory {}",
            repair_dir.display()
        ));
    }

    // 2. Per-prefix process server and virtual desktop runtime directory.
    let mut server_active = false;
    if let Some((dev, ino)) = prefix_dev_ino {
        let runtime_base = runtime_rosemary_dir(probe);
        let server_dir = runtime_base.join(format!("server-{dev:x}-{ino:x}"));
        details.push(format!("server dir: {}", server_dir.display()));

        if let Some(info) = probe.stat_path(&server_dir) {
            let my_uid = probe.current_uid();
            if info.kind != EntryKind::Dir {
                hard_errors.push(format!(
                    "server runtime path {} is not a real directory",
                    server_dir.display()
                ));
                hints.push(format!(
                    "Remove {} so Rosemary can recreate a private runtime directory",
                    server_dir.display()
                ));
            } else if info.uid.is_some_and(|uid| uid != my_uid) {
                hard_errors.push(format!(
                    "server runtime directory {} belongs to another user",
                    server_dir.display()
                ));
                hints.push(format!(
                    "Remove or fix ownership of {}",
                    server_dir.display()
                ));
            } else if info
                .mode
                .is_some_and(|mode| mode & PRIVATE_DIR_SHARED_BITS != 0)
            {
                let mode = info.mode.unwrap_or(0);
                hard_errors.push(format!(
                    "server runtime directory {} is accessible to other users (mode {mode:04o})",
                    server_dir.display()
                ));
                hints.push(format!(
                    "Restrict permissions with: chmod 0700 {}",
                    server_dir.display()
                ));
            }

            let server_lock = server_dir.join("lock");
            let server_sock = server_dir.join("socket");
            let server_lock_status = probe.check_lock_status(&server_lock);
            server_active = server_lock_status == LockStatus::Locked;
            if server_active {
                details.push("process server is running".to_string());
            } else if probe.stat_path(&server_sock).is_some() {
                warnings.push(format!("stale server socket ({})", server_sock.display()));
                hints.push(format!(
                    "Remove stale runtime socket {} or stop leftover processes",
                    server_sock.display()
                ));
            }

            let desktop_lock = server_dir.join("desktop-lock");
            let desktop_sock = server_dir.join("desktop-socket");
            let desktop_lock_status = probe.check_lock_status(&desktop_lock);
            if desktop_lock_status == LockStatus::Locked {
                details.push("virtual desktop is running".to_string());
            } else if probe.stat_path(&desktop_sock).is_some() {
                warnings.push(format!("stale desktop socket ({})", desktop_sock.display()));
                hints.push(format!(
                    "Remove stale desktop socket {}",
                    desktop_sock.display()
                ));
            }
        }
    }

    // 3. Stale launchd control socket inside the prefix when no server is running.
    let launchd_sock = prefix_dir
        .join(prefix::layout::DRIVE)
        .join(LAUNCHD_CONTROL_SOCK);
    if !server_active && probe.stat_path(&launchd_sock).is_some() {
        warnings.push(format!(
            "stale launchd control socket ({})",
            launchd_sock.display()
        ));
        hints.push(format!(
            "Remove stale socket {} if no guests are running in this prefix",
            launchd_sock.display()
        ));
    }

    let detail = (!details.is_empty()).then(|| details.join("; "));
    let hint = (!hints.is_empty()).then(|| hints.join("; "));

    if !hard_errors.is_empty() {
        let mut all = hard_errors;
        all.extend(warnings);
        return Check {
            id: "prefix.runtime",
            category: CAT_PREFIX,
            name: "Prefix locks & runtime sockets",
            status: Status::Fail,
            summary: all.join("; "),
            detail,
            hint,
        };
    }

    if !warnings.is_empty() {
        return Check {
            id: "prefix.runtime",
            category: CAT_PREFIX,
            name: "Prefix locks & runtime sockets",
            status: Status::Warn,
            summary: warnings.join("; "),
            detail,
            hint,
        };
    }

    Check {
        id: "prefix.runtime",
        category: CAT_PREFIX,
        name: "Prefix locks & runtime sockets",
        status: Status::Ok,
        summary: "no stale lock or socket directories found".to_string(),
        detail,
        hint: None,
    }
}

fn runtime_rosemary_dir(probe: &dyn Probe) -> PathBuf {
    if let Some(runtime) = env_non_empty(probe, "XDG_RUNTIME_DIR") {
        PathBuf::from(runtime).join("rosemary")
    } else {
        PathBuf::from(format!("/tmp/rosemary-{}", probe.current_uid()))
    }
}

fn check_dmg_helpers(probe: &dyn Probe) -> Check {
    let mut found = Vec::new();
    let mut found_paths = Vec::new();
    let mut missing = Vec::new();

    for tool in DMG_HELPERS {
        match probe.find_in_path(tool) {
            Some(path) => {
                found.push(*tool);
                found_paths.push(format!("{tool}={}", path.display()));
            }
            None => missing.push(*tool),
        }
    }

    if found.is_empty() {
        return Check {
            id: "tooling.dmg",
            category: CAT_TOOLING,
            name: ".dmg extraction helpers",
            status: Status::Warn,
            summary: "none of 7zz, 7z, or bsdtar found on PATH".to_string(),
            detail: Some("checked PATH for 7zz, 7z, bsdtar".to_string()),
            hint: Some(
                "Install 7zip (7zz/7z) or libarchive (bsdtar) to extract macOS .dmg installers"
                    .to_string(),
            ),
        };
    }

    let has_7zip = found.iter().any(|t| *t == "7zz" || *t == "7z");
    let summary = if has_7zip {
        format!("found {}", found.join(", "))
    } else {
        format!(
            "found {} (7zz/7z recommended for compressed/APFS .dmg images)",
            found.join(", ")
        )
    };
    let mut detail = found_paths.join(", ");
    if !missing.is_empty() {
        detail.push_str(&format!("; absent: {}", missing.join(", ")));
    }

    Check {
        id: "tooling.dmg",
        category: CAT_TOOLING,
        name: ".dmg extraction helpers",
        status: Status::Ok,
        summary,
        detail: Some(detail),
        hint: None,
    }
}

fn check_systemd_run(probe: &dyn Probe, os: &str) -> Check {
    if os != "linux" {
        return Check {
            id: "tooling.systemd_run",
            category: CAT_TOOLING,
            name: "Resource isolation (systemd-run)",
            status: Status::Info,
            summary: format!("systemd-run is Linux-only (not applicable on {os})"),
            detail: None,
            hint: None,
        };
    }

    let Some(binary) = probe.find_in_path("systemd-run") else {
        return Check {
            id: "tooling.systemd_run",
            category: CAT_TOOLING,
            name: "Resource isolation (systemd-run)",
            status: Status::Warn,
            summary: "systemd-run not found on PATH".to_string(),
            detail: None,
            hint: Some(
                "Install systemd to run Rosemary inside memory/task-capped user scopes".to_string(),
            ),
        };
    };

    match probe.run_command(
        "systemd-run",
        &["--user", "--scope", "--quiet", "--", "true"],
        QUICK_COMMAND_TIMEOUT,
    ) {
        CommandResult::Exited { code: Some(0), .. } => Check {
            id: "tooling.systemd_run",
            category: CAT_TOOLING,
            name: "Resource isolation (systemd-run)",
            status: Status::Ok,
            summary: "systemd-run --user scopes available".to_string(),
            detail: Some(format!("binary: {}", binary.display())),
            hint: None,
        },
        CommandResult::Exited {
            code,
            stdout,
            stderr,
        } => {
            let err_line = first_non_empty_lines(&stderr, 2)
                .or_else(|| first_non_empty_lines(&stdout, 2))
                .unwrap_or_else(|| format!("exit status {}", code.unwrap_or(-1)));
            Check {
                id: "tooling.systemd_run",
                category: CAT_TOOLING,
                name: "Resource isolation (systemd-run)",
                status: Status::Warn,
                summary: "systemd-run found, but --user scope unavailable".to_string(),
                detail: Some(format!("binary: {}; {err_line}", binary.display())),
                hint: Some(
                    "Run inside an active systemd user session (with XDG_RUNTIME_DIR and user D-Bus) for resource-capped scopes"
                        .to_string(),
                ),
            }
        }
        CommandResult::TimedOut => Check {
            id: "tooling.systemd_run",
            category: CAT_TOOLING,
            name: "Resource isolation (systemd-run)",
            status: Status::Warn,
            summary: "systemd-run --user probe timed out".to_string(),
            detail: Some(format!("binary: {}", binary.display())),
            hint: Some("Check systemd --user responsiveness".to_string()),
        },
        CommandResult::NotFound => Check {
            id: "tooling.systemd_run",
            category: CAT_TOOLING,
            name: "Resource isolation (systemd-run)",
            status: Status::Warn,
            summary: "systemd-run not executable".to_string(),
            detail: None,
            hint: Some("Verify systemd-run installation on PATH".to_string()),
        },
        CommandResult::Error(err) => Check {
            id: "tooling.systemd_run",
            category: CAT_TOOLING,
            name: "Resource isolation (systemd-run)",
            status: Status::Warn,
            summary: format!("systemd-run --user probe failed: {err}"),
            detail: Some(format!("binary: {}", binary.display())),
            hint: Some("Verify systemd user session availability".to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[derive(Default)]
    struct MockProbe {
        os: String,
        arch: String,
        kernel: Option<String>,
        page_size: u64,
        uid: u32,
        env_vars: HashMap<String, OsString>,
        device: Option<DeviceProbe>,
        libraries: HashMap<String, Result<(), String>>,
        paths: HashMap<PathBuf, PathInfo>,
        dirs: HashMap<PathBuf, Vec<DirEntryInfo>>,
        files: HashMap<PathBuf, String>,
        locks: HashMap<PathBuf, LockStatus>,
        binaries: HashMap<String, PathBuf>,
        commands: HashMap<(String, Vec<String>), CommandResult>,
    }

    impl MockProbe {
        fn healthy_linux_aarch64() -> Self {
            let mut m = MockProbe {
                os: "linux".into(),
                arch: "aarch64".into(),
                kernel: Some("7.4.0-test".into()),
                page_size: 16384,
                uid: 1000,
                device: Some(DeviceProbe::Accessible {
                    abi_version: Some(1),
                    kpti: Some(false),
                }),
                ..Default::default()
            };
            m.set_env("HOME", "/home/tester");
            m.set_env("WAYLAND_DISPLAY", "wayland-1");
            m.set_env("XDG_RUNTIME_DIR", "/run/user/1000");
            m.set_env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus");

            m.set_lib("libvulkan.so.1", Ok(()));
            m.set_lib("libSDL3.so.0", Ok(()));

            m.add_dir_entry(
                "/usr/share/vulkan/icd.d",
                "aurora_icd.aarch64.json",
                EntryKind::File,
            );

            m.set_dir("/run/user/1000", true, 0o700, 1000, (1, 10));
            m.set_socket("/run/user/1000/wayland-1");
            m.set_socket("/run/user/1000/bus");
            m.set_socket("/run/user/1000/pipewire-0");
            m.set_socket("/run/user/1000/pulse/native");
            m.set_dir("/run/user/1000/doc", true, 0o700, 1000, (1, 11));

            let prefix = "/home/tester/.local/share/rosemary/prefixes/default";
            m.set_initialized_prefix(prefix, &["Sample.app", "Tool.app"]);

            m.set_binary("7z", "/usr/bin/7z");
            m.set_binary("bsdtar", "/usr/bin/bsdtar");
            m.set_binary("systemd-run", "/usr/bin/systemd-run");

            m.set_command(
                "vulkaninfo",
                &["--summary"],
                CommandResult::Exited {
                    code: Some(0),
                    stdout: sample_vulkaninfo_hardware().into(),
                    stderr: String::new(),
                },
            );
            m.set_command(
                "busctl",
                &["--user", "list", "--no-legend"],
                CommandResult::Exited {
                    code: Some(0),
                    stdout: "org.freedesktop.portal.Desktop 123 xdg-desktop-portal\n\
                             org.freedesktop.Notifications 124 mako\n"
                        .into(),
                    stderr: String::new(),
                },
            );
            m.set_command(
                "systemd-run",
                &["--user", "--scope", "--quiet", "--", "true"],
                CommandResult::Exited {
                    code: Some(0),
                    stdout: String::new(),
                    stderr: String::new(),
                },
            );
            m
        }

        fn set_env(&mut self, key: &str, val: &str) {
            self.env_vars.insert(key.into(), OsString::from(val));
        }

        fn remove_env(&mut self, key: &str) {
            self.env_vars.remove(key);
        }

        fn set_lib(&mut self, name: &str, res: Result<(), String>) {
            self.libraries.insert(name.into(), res);
        }

        fn set_dir(
            &mut self,
            path: impl AsRef<Path>,
            writable: bool,
            mode: u32,
            uid: u32,
            dev_ino: (u64, u64),
        ) {
            self.paths.insert(
                path.as_ref().to_path_buf(),
                PathInfo {
                    kind: EntryKind::Dir,
                    resolved_kind: Some(EntryKind::Dir),
                    writable,
                    mode: Some(mode),
                    uid: Some(uid),
                    dev_ino: Some(dev_ino),
                },
            );
        }

        fn set_file(&mut self, path: impl AsRef<Path>, writable: bool) {
            self.paths.insert(
                path.as_ref().to_path_buf(),
                PathInfo {
                    kind: EntryKind::File,
                    resolved_kind: Some(EntryKind::File),
                    writable,
                    mode: Some(0o644),
                    uid: Some(self.uid),
                    dev_ino: Some((1, 200)),
                },
            );
        }

        fn set_socket(&mut self, path: impl AsRef<Path>) {
            self.paths.insert(
                path.as_ref().to_path_buf(),
                PathInfo {
                    kind: EntryKind::Socket,
                    resolved_kind: Some(EntryKind::Socket),
                    writable: true,
                    mode: Some(0o700),
                    uid: Some(self.uid),
                    dev_ino: Some((1, 300)),
                },
            );
        }

        fn add_dir_entry(&mut self, dir: impl AsRef<Path>, name: &str, kind: EntryKind) {
            let dir_path = dir.as_ref().to_path_buf();
            let entry_path = dir_path.join(name);
            let entries = self.dirs.entry(dir_path).or_default();
            entries.push(DirEntryInfo {
                name: name.into(),
                path: entry_path,
                kind,
            });
            entries.sort_by(|a, b| a.name.cmp(&b.name));
        }

        fn set_initialized_prefix(&mut self, prefix: &str, apps: &[&str]) {
            let p = PathBuf::from(prefix);
            self.set_dir(&p, true, 0o755, self.uid, (42, 99));
            self.set_dir(p.join(".rosemary"), true, 0o755, self.uid, (42, 100));
            let state_path = p.join(".rosemary/state.yaml");
            self.set_file(&state_path, true);
            self.files.insert(
                state_path,
                "version: 1\ncreated_with:\n  runtime_version: 0.6.1\nbase:\n  arch: aarch64\n  tag: r1\n"
                    .into(),
            );
            self.set_dir(p.join("root"), true, 0o755, self.uid, (42, 101));
            let apps_dir = p.join("root/Applications");
            self.set_dir(&apps_dir, true, 0o755, self.uid, (42, 102));
            for app in apps {
                self.add_dir_entry(&apps_dir, app, EntryKind::Dir);
            }
        }

        fn set_binary(&mut self, name: &str, path: &str) {
            self.binaries.insert(name.into(), PathBuf::from(path));
        }

        fn set_command(&mut self, program: &str, args: &[&str], result: CommandResult) {
            self.commands.insert(
                (
                    program.into(),
                    args.iter().map(|s| (*s).to_string()).collect(),
                ),
                result,
            );
        }
    }

    impl Probe for MockProbe {
        fn os(&self) -> String {
            self.os.clone()
        }

        fn arch(&self) -> String {
            self.arch.clone()
        }

        fn kernel_release(&self) -> Option<String> {
            self.kernel.clone()
        }

        fn page_size(&self) -> u64 {
            self.page_size
        }

        fn current_uid(&self) -> u32 {
            self.uid
        }

        fn env(&self, key: &str) -> Option<OsString> {
            self.env_vars.get(key).cloned()
        }

        fn probe_rosemary_device(&self, _path: &Path) -> DeviceProbe {
            self.device.clone().unwrap_or(DeviceProbe::Missing)
        }

        fn can_load_library(&self, name: &str) -> Result<(), String> {
            self.libraries
                .get(name)
                .cloned()
                .unwrap_or_else(|| Err(format!("{name}: not found")))
        }

        fn stat_path(&self, path: &Path) -> Option<PathInfo> {
            self.paths.get(path).cloned()
        }

        fn read_dir_entries(&self, path: &Path) -> Option<Vec<DirEntryInfo>> {
            self.dirs.get(path).cloned()
        }

        fn read_to_string(&self, path: &Path) -> Option<String> {
            self.files.get(path).cloned()
        }

        fn check_lock_status(&self, path: &Path) -> LockStatus {
            self.locks
                .get(path)
                .copied()
                .unwrap_or(LockStatus::NotPresent)
        }

        fn find_in_path(&self, program: &str) -> Option<PathBuf> {
            self.binaries.get(program).cloned()
        }

        fn run_command(&self, program: &str, args: &[&str], _timeout: Duration) -> CommandResult {
            let key = (
                program.to_string(),
                args.iter().map(|s| (*s).to_string()).collect(),
            );
            self.commands
                .get(&key)
                .cloned()
                .unwrap_or(CommandResult::NotFound)
        }
    }

    fn sample_vulkaninfo_hardware() -> &'static str {
        "\
==========
VULKANINFO
==========

Vulkan Instance Version: 1.4.370

Devices:
========
GPU0:
\tapiVersion         = 1.4.370
\tdriverVersion      = 26.99.99
\tvendorID           = 0x106b
\tdeviceID           = 0x6020
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Apple M2 Pro (G14S B1)
\tdriverID           = DRIVER_ID_AURORA_BOREALIS
\tdriverName         = Borealis
\tdeviceUUID         = 00112233-4455-6677-8899-aabbccddeeff
\tdriverUUID         = ffeeddcc-bbaa-9988-7766-554433221100
"
    }

    fn find_check<'a>(report: &'a Report, id: &str) -> &'a Check {
        report
            .checks
            .iter()
            .find(|c| c.id == id)
            .unwrap_or_else(|| panic!("missing check {id}"))
    }

    #[test]
    fn healthy_linux_aarch64_host_is_all_ok_and_exits_zero() {
        let probe = MockProbe::healthy_linux_aarch64();
        let report = diagnose(&probe, &Options::default());
        let (ok, warn, fail, info) = report.counts();
        assert_eq!(warn, 0, "unexpected warnings: {:?}", report.checks);
        assert_eq!(fail, 0, "unexpected failures: {:?}", report.checks);
        assert_eq!(info, 0, "unexpected info checks: {:?}", report.checks);
        assert_eq!(ok, report.checks.len());
        assert_eq!(report.exit_code(), ExitCode::SUCCESS);

        let apps = find_check(&report, "prefix.apps");
        assert!(apps.summary.contains("2 .app bundles"));
        assert!(
            apps.detail
                .as_deref()
                .unwrap()
                .contains("Sample.app, Tool.app")
        );

        let gpus = find_check(&report, "graphics.vulkan_gpus");
        assert!(gpus.summary.contains("Apple M2 Pro"));
        assert!(gpus.summary.contains("Borealis"));
        // Device/driver UUIDs must never leak into summary or detail.
        assert!(!gpus.summary.contains("00112233"));
        assert!(!gpus.detail.as_deref().unwrap_or("").contains("00112233"));
        assert!(!gpus.detail.as_deref().unwrap_or("").contains("ffeeddcc"));
    }

    #[test]
    fn exit_code_is_zero_with_warnings_and_info_and_one_with_any_failure() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        probe.device = Some(DeviceProbe::Missing); // Warn
        probe
            .commands
            .remove(&("vulkaninfo".into(), vec!["--summary".into()])); // Info
        let warn_report = diagnose(&probe, &Options::default());
        assert_eq!(
            find_check(&warn_report, "platform.dev_rosemary").status,
            Status::Warn
        );
        assert_eq!(
            find_check(&warn_report, "graphics.vulkan_gpus").status,
            Status::Info
        );
        assert!(!warn_report.has_failures());
        assert_eq!(warn_report.exit_code(), ExitCode::SUCCESS);

        probe.set_lib("libvulkan.so.1", Err("missing".into()));
        let fail_report = diagnose(&probe, &Options::default());
        assert_eq!(
            find_check(&fail_report, "graphics.vulkan_loader").status,
            Status::Fail
        );
        assert!(fail_report.has_failures());
        assert_eq!(fail_report.exit_code(), ExitCode::FAILURE);
    }

    #[test]
    fn dev_rosemary_checks_cover_aarch64_permissions_kpti_abi_missing_and_x86_64_info() {
        let mut probe = MockProbe::healthy_linux_aarch64();

        // Missing -> Warn with kernel module build/DKMS hint.
        probe.device = Some(DeviceProbe::Missing);
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Warn);
        let hint = c.hint.as_deref().unwrap();
        assert!(hint.contains("rosemary.ko"));
        assert!(hint.contains("dkms install rosemary/1"));
        assert!(hint.contains("/etc/modules-load.d/rosemary.conf"));

        // Permission denied -> Fail with udev rule hint.
        probe.device = Some(DeviceProbe::PermissionDenied {
            readable: true,
            writable: false,
            mode: Some(0o644),
        });
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Fail);
        assert!(c.summary.contains("readable only"));
        assert!(c.summary.contains("0644"));
        assert!(c.hint.as_deref().unwrap().contains("KERNEL==\"rosemary\""));
        assert!(c.hint.as_deref().unwrap().contains("99-rosemary.rules"));

        // KPTI active -> Warn.
        probe.device = Some(DeviceProbe::Accessible {
            abi_version: Some(1),
            kpti: Some(true),
        });
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("KPTI"));

        // ABI mismatch -> Warn.
        probe.device = Some(DeviceProbe::Accessible {
            abi_version: Some(2),
            kpti: Some(false),
        });
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("ABI v2"));

        // Not a character device -> Fail.
        probe.device = Some(DeviceProbe::NotACharDevice);
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Fail);

        // x86_64 Linux -> Info.
        let c = check_dev_rosemary(&probe, "linux", "x86_64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Info);
        assert!(c.summary.contains("x86_64"));

        // macOS -> Info.
        let c = check_dev_rosemary(&probe, "macos", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Info);
    }

    #[test]
    fn dev_rosemary_missing_detects_installed_module_and_autoload_state() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        probe.kernel = Some("7.4.0-aurora26".into());
        probe.device = Some(DeviceProbe::Missing);

        // Unrelated module name must not trigger the installed-module path.
        probe.files.insert(
            PathBuf::from("/lib/modules/7.4.0-aurora26/modules.dep"),
            "updates/dkms/rosemary_other.ko.zst:\n".into(),
        );
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert!(!c.summary.contains("installed"));

        // Compressed DKMS module installed, but not loaded and no modules-load.d entry.
        probe.files.insert(
            PathBuf::from("/lib/modules/7.4.0-aurora26/modules.dep"),
            "kernel/fs/ext4/ext4.ko.zst:\nupdates/dkms/rosemary.ko.zst:\n".into(),
        );
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("installed for 7.4.0-aurora26"));
        let hint = c.hint.as_deref().unwrap();
        assert!(hint.contains("sudo modprobe rosemary"));
        assert!(hint.contains("/etc/modules-load.d/rosemary.conf"));
        assert!(
            c.detail
                .as_deref()
                .unwrap()
                .contains("no rosemary entry found in modules-load.d")
        );

        // With modules-load.d entry configured, hint focuses on loading and dmesg.
        probe.add_dir_entry("/etc/modules-load.d", "rosemary.conf", EntryKind::File);
        probe.files.insert(
            PathBuf::from("/etc/modules-load.d/rosemary.conf"),
            "# autoload rosemary\nrosemary\n".into(),
        );
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        let hint = c.hint.as_deref().unwrap();
        assert!(hint.contains("sudo modprobe rosemary"));
        assert!(!hint.contains("modules-load.d"));
    }

    #[test]
    fn dev_rosemary_missing_detects_clang_kernel_and_missing_tools() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        probe.kernel = Some("7.4.0-aurora26".into());
        probe.device = Some(DeviceProbe::Missing);
        probe.set_binary("dkms", "/usr/bin/dkms");
        probe.set_binary("clang", "/usr/bin/clang");
        probe.set_binary("ld.lld", "/usr/bin/ld.lld");
        probe.set_dir("/lib/modules/7.4.0-aurora26", false, 0o755, 0, (1, 60));
        probe.set_dir(
            "/lib/modules/7.4.0-aurora26/build",
            false,
            0o755,
            0,
            (1, 61),
        );
        probe.files.insert(
            PathBuf::from("/lib/modules/7.4.0-aurora26/build/include/config/auto.conf"),
            "CONFIG_CC_IS_CLANG=y\nCONFIG_LD_IS_LLD=y\n".into(),
        );

        // Clang+LLD kernel with clang & ld.lld present.
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert_eq!(c.status, Status::Warn);
        let detail = c.detail.as_deref().unwrap();
        let hint = c.hint.as_deref().unwrap();
        assert!(detail.contains("clang/LLD"));
        assert!(detail.contains("LLVM=1"));
        assert!(hint.contains("LLVM=1"));
        assert!(hint.contains("sudo dkms install rosemary/1"));

        // Missing ld.lld on clang/LLD kernel -> calls out ld.lld specifically.
        probe.binaries.remove("ld.lld");
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert!(c.detail.as_deref().unwrap().contains("ld.lld"));
        assert!(c.hint.as_deref().unwrap().contains("installing ld.lld"));

        // Clang without LLD (GNU ld) -> recommends CC=clang and does not require ld.lld.
        probe.files.insert(
            PathBuf::from("/lib/modules/7.4.0-aurora26/build/include/config/auto.conf"),
            "CONFIG_CC_IS_CLANG=y\nCONFIG_LD_IS_BFD=y\n".into(),
        );
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        assert!(c.detail.as_deref().unwrap().contains("CC=clang"));
        assert!(!c.hint.as_deref().unwrap().contains("ld.lld"));

        // Fallback to /proc/version (with nested parens) when headers are absent.
        probe.files.clear();
        probe
            .paths
            .remove(&PathBuf::from("/lib/modules/7.4.0-aurora26/build"));
        probe.set_dir(ROSEMARY_DKMS_TREE, false, 0o755, 0, (1, 62));
        probe.files.insert(
            PathBuf::from("/proc/version"),
            "Linux version 7.4.0-aurora26 (aurora@aurora) (clang version 22.1.6 (https://github.com/llvm/llvm-project abc), LLD 22.1.6 (https://github.com/llvm/llvm-project abc)) #1 SMP PREEMPT_DYNAMIC".into(),
        );
        let c = check_dev_rosemary(&probe, "linux", "aarch64", probe.kernel.as_deref());
        let detail = c.detail.as_deref().unwrap();
        let hint = c.hint.as_deref().unwrap();
        assert!(detail.contains("kernel headers missing"));
        assert!(detail.contains("DKMS source is registered"));
        assert!(
            hint.starts_with("Install kernel headers for 7.4.0-aurora26, then rebuild via DKMS")
        );
        assert!(hint.contains("installing ld.lld"));

        // GCC kernel with "clang" in the release string must not false-positive.
        probe.files.insert(
            PathBuf::from("/proc/version"),
            "Linux version 7.4.0-clang-test (builder@host) (gcc (GCC) 15.1.0, GNU ld 2.44) #1 SMP"
                .into(),
        );
        assert_eq!(
            detect_kernel_compiler(&probe, Some("7.4.0-clang-test")),
            KernelCompiler::Gcc
        );
    }

    #[test]
    fn vulkan_icd_discovery_handles_system_dirs_and_env_overrides() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        probe.dirs.clear();

        // No ICDs anywhere -> Fail.
        let c = check_vulkan_icds(&probe, "linux");
        assert_eq!(c.status, Status::Fail);

        // /etc/vulkan/icd.d + /usr/share/vulkan/icd.d, ignoring non-json files.
        probe.add_dir_entry("/etc/vulkan/icd.d", "custom_icd.json", EntryKind::File);
        probe.add_dir_entry("/usr/share/vulkan/icd.d", "mesa_icd.json", EntryKind::File);
        probe.add_dir_entry("/usr/share/vulkan/icd.d", "README.txt", EntryKind::File);
        let c = check_vulkan_icds(&probe, "linux");
        assert_eq!(c.status, Status::Ok);
        assert!(c.summary.contains("2 ICD manifest(s)"));
        assert!(c.summary.contains("custom_icd.json"));
        assert!(c.summary.contains("mesa_icd.json"));
        assert!(!c.summary.contains("README.txt"));

        // VK_ICD_FILENAMES override with one valid and one missing -> Warn.
        probe.set_file("/opt/icd/a.json", false);
        probe.set_env("VK_ICD_FILENAMES", "/opt/icd/a.json:/opt/icd/missing.json");
        let c = check_vulkan_icds(&probe, "linux");
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("VK_ICD_FILENAMES"));
        assert!(c.summary.contains("1 missing"));

        // VK_DRIVER_FILES takes precedence over VK_ICD_FILENAMES and supports directories.
        probe.set_dir("/opt/driver-dir", false, 0o755, 0, (1, 50));
        probe.add_dir_entry("/opt/driver-dir", "driver.json", EntryKind::File);
        probe.set_env("VK_DRIVER_FILES", "/opt/driver-dir");
        let c = check_vulkan_icds(&probe, "linux");
        assert_eq!(c.status, Status::Ok);
        assert!(c.summary.contains("VK_DRIVER_FILES"));
        assert!(c.summary.contains("driver.json"));
        assert!(c.detail.as_deref().unwrap().contains("takes precedence"));

        // VK_DRIVER_FILES pointing only to missing path -> Fail.
        probe.set_env("VK_DRIVER_FILES", "/nonexistent/icd.json");
        let c = check_vulkan_icds(&probe, "linux");
        assert_eq!(c.status, Status::Fail);
        assert!(c.summary.contains("VK_DRIVER_FILES"));
    }

    #[test]
    fn vulkaninfo_handles_software_only_timeout_and_missing_binary() {
        let mut probe = MockProbe::healthy_linux_aarch64();

        // Missing binary -> Info (never fails).
        probe
            .commands
            .remove(&("vulkaninfo".into(), vec!["--summary".into()]));
        let c = check_vulkan_gpus(&probe);
        assert_eq!(c.status, Status::Info);

        // Timed out -> Warn.
        probe.set_command("vulkaninfo", &["--summary"], CommandResult::TimedOut);
        let c = check_vulkan_gpus(&probe);
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("timed out"));

        // CPU software renderer only -> Warn.
        probe.set_command(
            "vulkaninfo",
            &["--summary"],
            CommandResult::Exited {
                code: Some(0),
                stdout: "GPU0:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_CPU\n\tdeviceName = llvmpipe\n\tdriverName = llvmpipe\n".into(),
                stderr: String::new(),
            },
        );
        let c = check_vulkan_gpus(&probe);
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("software Vulkan renderer only"));
        assert!(c.summary.contains("llvmpipe"));
    }

    #[test]
    fn prefix_scanning_handles_resolution_uninitialized_corrupted_and_stale_runtime() {
        let mut probe = MockProbe::healthy_linux_aarch64();

        // Missing explicit --prefix -> Warn with `rosemary prefix create` hint.
        let report = diagnose(
            &probe,
            &Options {
                prefix: Some(PathBuf::from("/tmp/new-prefix")),
                ..Default::default()
            },
        );
        let health = find_check(&report, "prefix.health");
        assert_eq!(health.status, Status::Warn);
        assert!(
            health
                .hint
                .as_deref()
                .unwrap()
                .contains("rosemary prefix create /tmp/new-prefix")
        );
        assert_eq!(find_check(&report, "prefix.apps").status, Status::Info);

        // ROSEMARY_PREFIX=off -> Info.
        probe.set_env("ROSEMARY_PREFIX", "off");
        let report = diagnose(&probe, &Options::default());
        assert_eq!(find_check(&report, "prefix.health").status, Status::Info);
        assert_eq!(report.prefix, None);

        // Initialized prefix missing root/ -> Fail.
        probe.remove_env("ROSEMARY_PREFIX");
        let broken = "/tmp/broken-prefix";
        probe.set_dir(broken, true, 0o755, 1000, (9, 1));
        probe.set_file(format!("{broken}/.rosemary/state.yaml"), true);
        let report = diagnose(
            &probe,
            &Options {
                prefix: Some(PathBuf::from(broken)),
                ..Default::default()
            },
        );
        assert_eq!(find_check(&report, "prefix.health").status, Status::Fail);
        assert!(
            find_check(&report, "prefix.health")
                .summary
                .contains("root/")
        );

        // Stale repair staging dir, stale server socket, and stale launchd socket -> Warn.
        let p = "/home/tester/.local/share/rosemary/prefixes/default";
        probe.set_dir(
            format!("{p}/.rosemary/repair"),
            true,
            0o700,
            1000,
            (42, 105),
        );
        let server_dir = "/run/user/1000/rosemary/server-2a-63";
        probe.set_dir(server_dir, true, 0o700, 1000, (1, 400));
        probe.set_socket(format!("{server_dir}/socket"));
        probe.locks.insert(
            PathBuf::from(format!("{server_dir}/lock")),
            LockStatus::Unlocked,
        );
        probe.set_socket(format!("{p}/root/{LAUNCHD_CONTROL_SOCK}"));

        let report = diagnose(&probe, &Options::default());
        let rt = find_check(&report, "prefix.runtime");
        assert_eq!(rt.status, Status::Warn);
        assert!(rt.summary.contains("stale repair staging"));
        assert!(rt.summary.contains("stale server socket"));
        assert!(rt.summary.contains("stale launchd control socket"));

        // Overly permissive server runtime directory -> Fail.
        probe.set_dir(server_dir, true, 0o777, 1000, (1, 400));
        let report = diagnose(&probe, &Options::default());
        let rt = find_check(&report, "prefix.runtime");
        assert_eq!(rt.status, Status::Fail);
        assert!(rt.summary.contains("0777"));
    }

    #[test]
    fn desktop_and_tooling_checks_report_warnings_and_fallbacks() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        probe.remove_env("WAYLAND_DISPLAY");
        probe.remove_env("DISPLAY");
        probe.remove_env("DBUS_SESSION_BUS_ADDRESS");
        probe.paths.remove(Path::new("/run/user/1000/bus"));
        probe.paths.remove(Path::new("/run/user/1000/pipewire-0"));
        probe.paths.remove(Path::new("/run/user/1000/pulse/native"));
        probe.paths.remove(Path::new("/run/user/1000/doc"));
        probe.commands.clear();
        probe.binaries.clear();

        let report = diagnose(&probe, &Options::default());
        assert_eq!(find_check(&report, "desktop.display").status, Status::Warn);
        assert_eq!(find_check(&report, "desktop.dbus").status, Status::Warn);
        assert_eq!(find_check(&report, "desktop.portals").status, Status::Warn);
        assert_eq!(find_check(&report, "desktop.audio").status, Status::Warn);
        assert_eq!(find_check(&report, "tooling.dmg").status, Status::Warn);
        assert_eq!(
            find_check(&report, "tooling.systemd_run").status,
            Status::Warn
        );
        // None of these missing optional desktop/tooling pieces are hard fails.
        assert_eq!(report.exit_code(), ExitCode::SUCCESS);
    }

    #[test]
    fn json_serialization_is_deterministic_and_escapes_special_characters() {
        let report = Report {
            version: "0.6.1-test",
            os: "linux".into(),
            arch: "aarch64".into(),
            kernel: Some("7.4.0".into()),
            prefix: Some("/tmp/pref\"ix\\1".into()),
            checks: vec![
                Check {
                    id: "test.ok",
                    category: "Cat",
                    name: "Check 1",
                    status: Status::Ok,
                    summary: "line1\nline2\t\"quoted\"".into(),
                    detail: Some("ctrl:\u{0007}".into()),
                    hint: None,
                },
                Check {
                    id: "test.fail",
                    category: "Cat",
                    name: "Check 2",
                    status: Status::Fail,
                    summary: "broken".into(),
                    detail: None,
                    hint: Some("fix it".into()),
                },
            ],
        };

        let json = report.render_json();
        assert_eq!(json, report.render_json(), "output must be deterministic");
        assert!(json.contains("\"schema_version\": 1,"));
        assert!(json.contains("\"prefix\": \"/tmp/pref\\\"ix\\\\1\","));
        assert!(json.contains("\"summary\": \"line1\\nline2\\t\\\"quoted\\\"\","));
        assert!(json.contains("\"detail\": \"ctrl:\\u0007\","));
        assert!(json.contains("\"hint\": null"));
        assert!(json.contains("\"ready\": false"));
        assert!(json.contains("\"ok\": 1,"));
        assert!(json.contains("\"fail\": 1,"));
    }

    #[test]
    fn text_rendering_hides_details_by_default_and_shows_them_with_verbose() {
        let probe = MockProbe::healthy_linux_aarch64();
        let report = diagnose(&probe, &Options::default());

        let normal = report.render_text(false);
        assert!(normal.contains("Platform & Kernel"));
        assert!(normal.contains("[OK]  "));
        assert!(normal.contains("Summary:"));
        assert!(!normal.contains("detail:"));

        let verbose = report.render_text(true);
        assert!(verbose.contains("detail:"));
        assert!(verbose.contains("Sample.app, Tool.app"));
    }

    #[test]
    fn dbus_unix_path_parser_handles_multiple_transports_and_params() {
        assert_eq!(
            parse_dbus_unix_paths("unix:path=/run/user/1000/bus,guid=1234;unix:abstract=/tmp/foo"),
            vec![PathBuf::from("/run/user/1000/bus")]
        );
        assert!(parse_dbus_unix_paths("unix:abstract=/tmp/dbus-abc").is_empty());
    }

    #[test]
    fn active_server_lock_prevents_false_stale_socket_warnings() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        let p = "/home/tester/.local/share/rosemary/prefixes/default";
        let server_dir = "/run/user/1000/rosemary/server-2a-63";
        probe.set_dir(server_dir, true, 0o700, 1000, (1, 400));
        probe.set_socket(format!("{server_dir}/socket"));
        probe.locks.insert(
            PathBuf::from(format!("{server_dir}/lock")),
            LockStatus::Locked,
        );
        probe.set_socket(format!("{server_dir}/desktop-socket"));
        probe.locks.insert(
            PathBuf::from(format!("{server_dir}/desktop-lock")),
            LockStatus::Locked,
        );
        probe.set_socket(format!("{p}/root/{LAUNCHD_CONTROL_SOCK}"));

        let report = diagnose(&probe, &Options::default());
        let rt = find_check(&report, "prefix.runtime");
        assert_eq!(rt.status, Status::Ok);
        assert!(
            rt.detail
                .as_deref()
                .unwrap()
                .contains("process server is running")
        );
        assert!(
            rt.detail
                .as_deref()
                .unwrap()
                .contains("virtual desktop is running")
        );
    }

    #[test]
    fn prefix_health_checks_writability_and_ignores_non_app_entries() {
        let mut probe = MockProbe::healthy_linux_aarch64();
        let p = "/home/tester/.local/share/rosemary/prefixes/default";
        probe.add_dir_entry(
            format!("{p}/root/Applications"),
            "README.txt",
            EntryKind::File,
        );
        probe.add_dir_entry(
            format!("{p}/root/Applications"),
            "Utilities",
            EntryKind::Dir,
        );
        probe.add_dir_entry(
            format!("{p}/root/Applications"),
            "fake.app",
            EntryKind::File,
        );

        let report = diagnose(&probe, &Options::default());
        assert!(
            find_check(&report, "prefix.apps")
                .summary
                .contains("2 .app bundles")
        );

        // Unwritable prefix directory -> Fail.
        let ro = "/tmp/readonly-prefix";
        probe.set_dir(ro, false, 0o555, 1000, (9, 2));
        let report = diagnose(
            &probe,
            &Options {
                prefix: Some(PathBuf::from(ro)),
                ..Default::default()
            },
        );
        assert_eq!(find_check(&report, "prefix.health").status, Status::Fail);
        assert!(
            find_check(&report, "prefix.health")
                .summary
                .contains("not writable")
        );

        // Neither XDG_DATA_HOME nor HOME set -> Fail.
        probe.remove_env("HOME");
        probe.remove_env("XDG_DATA_HOME");
        let report = diagnose(&probe, &Options::default());
        assert_eq!(find_check(&report, "prefix.health").status, Status::Fail);
    }

    #[test]
    fn desktop_edge_cases_cover_unwritable_runtime_dir_static_services_and_fallbacks() {
        let mut probe = MockProbe::healthy_linux_aarch64();

        // Unwritable XDG_RUNTIME_DIR -> Fail.
        probe.set_dir("/run/user/1000", false, 0o500, 1000, (1, 10));
        assert_eq!(check_xdg_runtime_dir(&probe, "linux").status, Status::Fail);

        // Wayland socket missing with X11 present stays Ok; without X11 warns.
        probe.paths.remove(Path::new("/run/user/1000/wayland-1"));
        assert_eq!(check_display_session(&probe, "linux").status, Status::Warn);
        probe.set_env("DISPLAY", ":0");
        assert_eq!(check_display_session(&probe, "linux").status, Status::Ok);

        // Static D-Bus service files detect portal without busctl.
        probe.commands.clear();
        probe.paths.remove(Path::new("/run/user/1000/doc"));
        probe.set_file(
            "/usr/share/dbus-1/services/org.freedesktop.portal.Desktop.service",
            false,
        );
        let c = check_desktop_portals(&probe, "linux");
        assert_eq!(c.status, Status::Warn);
        assert!(c.summary.contains("XDG Desktop Portal available"));

        probe.set_file(
            "/usr/share/dbus-1/services/org.freedesktop.Notifications.service",
            false,
        );
        let c = check_desktop_portals(&probe, "linux");
        assert_eq!(c.status, Status::Ok);

        // Fallback to default XDG_RUNTIME_DIR/bus when DBUS_SESSION_BUS_ADDRESS unset.
        probe.remove_env("DBUS_SESSION_BUS_ADDRESS");
        let c = check_dbus_session(&probe, "linux");
        assert_eq!(c.status, Status::Ok);
        assert!(c.summary.contains("/run/user/1000/bus"));

        // PULSE_SERVER unix path works without PipeWire.
        probe.paths.remove(Path::new("/run/user/1000/pipewire-0"));
        probe.paths.remove(Path::new("/run/user/1000/pulse/native"));
        probe.set_socket("/tmp/custom-pulse");
        probe.set_env("PULSE_SERVER", "unix:/tmp/custom-pulse");
        let c = check_audio_sockets(&probe, "linux");
        assert_eq!(c.status, Status::Ok);
        assert!(c.summary.contains("PulseAudio"));

        // bsdtar-only still Ok with recommendation note.
        probe.binaries.remove("7z");
        let c = check_dmg_helpers(&probe);
        assert_eq!(c.status, Status::Ok);
        assert!(c.summary.contains("7zz/7z recommended"));

        // systemd-run present but --user scope unavailable -> Warn.
        probe.set_command(
            "systemd-run",
            &["--user", "--scope", "--quiet", "--", "true"],
            CommandResult::Exited {
                code: Some(1),
                stdout: String::new(),
                stderr: "Failed to connect to user scope bus".into(),
            },
        );
        let c = check_systemd_run(&probe, "linux");
        assert_eq!(c.status, Status::Warn);
        assert!(c.detail.as_deref().unwrap().contains("user scope bus"));

        // ROSEMARY_VULKAN_LIBRARY override succeeds and fails cleanly.
        probe.set_env("ROSEMARY_VULKAN_LIBRARY", "/custom/libvulkan.so");
        assert_eq!(check_vulkan_loader(&probe, "linux").status, Status::Fail);
        probe.set_lib("/custom/libvulkan.so", Ok(()));
        assert_eq!(check_vulkan_loader(&probe, "linux").status, Status::Ok);
    }
}
