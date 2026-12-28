//! `rosemary install`, `rosemary uninstall`, and `rosemary list-apps`.
//!
//! Installs macOS `.app` bundles (directly or extracted from `.zip`,
//! `.tar.gz`/`.tgz`, or `.dmg` archives) atomically into
//! `<prefix>/root/Applications/`, and manages installed applications inside a
//! Rosemary prefix.

use std::collections::{BTreeMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{File, OpenOptions, Permissions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Args;
use flate2::Crc;
use flate2::read::{DeflateDecoder, GzDecoder};
use machish::spec::constants::{
    CPU_TYPE_ARM, CPU_TYPE_ARM64, CPU_TYPE_X86, CPU_TYPE_X86_64, FAT_ARCH_64_SIZE, FAT_ARCH_SIZE,
    FAT_HEADER_SIZE, FAT_MAGIC, FAT_MAGIC_64, MH_CIGAM, MH_CIGAM_64, MH_MAGIC, MH_MAGIC_64,
};
use prefix::Prefix;
use prefix::layout::Setting;

const APPLICATIONS_DIR: &str = "Applications";
const STAGING_PREFIX: &str = ".rosemary-install-";

/// Permission mask keeping standard rwx bits and stripping setuid/setgid/sticky.
const PERM_MASK: u32 = 0o777;
const DEFAULT_DIR_MODE: u32 = 0o755;
const DEFAULT_FILE_MODE: u32 = 0o644;
const STAGING_DIR_MODE: u32 = 0o700;
const STAGING_FILE_MODE: u32 = 0o600;

/// Unix file-type bits stored in the upper 16 bits of a ZIP entry's external
/// attributes when created on Unix or macOS.
const S_IFMT: u32 = 0o170000;
const S_IFDIR: u32 = 0o040000;
const S_IFREG: u32 = 0o100000;
const S_IFLNK: u32 = 0o120000;

/// ZIP specification signatures and constants.
const ZIP_LOCAL_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_EOCD64_SIG: u32 = 0x0606_4b50;
const ZIP_EOCD64_LOCATOR_SIG: u32 = 0x0706_4b50;
const ZIP_EXTRA_ZIP64: u16 = 0x0001;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;
const ZIP_FLAG_ENCRYPTED: u16 = 0x0001;
const ZIP_HOST_UNIX: u8 = 3;
const ZIP_HOST_OSX: u8 = 19;
const ZIP_DOS_DIR_ATTR: u32 = 0x10;
const ZIP_EOCD_MIN_LEN: u64 = 22;
const ZIP_MAX_COMMENT_LEN: u64 = 0xffff;
const ZIP_EOCD64_LOCATOR_LEN: u64 = 20;
const ZIP_LOCAL_HEADER_LEN: usize = 30;
const ZIP_CENTRAL_HEADER_LEN: usize = 46;
const ZIP_MAX_CD_SIZE: u64 = 256 * 1024 * 1024;

/// Safety ceilings against malformed or hostile archives.
const MAX_ARCHIVE_ENTRIES: usize = 500_000;
const MAX_PATH_COMPONENTS: usize = 128;
const MAX_SYMLINK_TARGET_LEN: usize = 4096;
const MAX_SYMLINK_HOPS: usize = 40;
const MAX_DISCOVER_DEPTH: usize = 4;
const MAX_FAT_SLICES: usize = 64;
const MACHO_HEADER_PROBE_BYTES: usize = 4096;
const COPY_BUF_SIZE: usize = 64 * 1024;

/// PowerPC CPU type constants for reporting legacy Mach-O binaries.
const CPU_TYPE_POWERPC: i32 = 18;
const CPU_TYPE_POWERPC64: i32 = CPU_TYPE_POWERPC | 0x0100_0000;

/// Gzip and ZIP file-type magic prefixes for extensionless sniffing.
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const ZIP_MAGIC_LOCAL: [u8; 4] = [b'P', b'K', 0x03, 0x04];
const ZIP_MAGIC_EMPTY: [u8; 4] = [b'P', b'K', 0x05, 0x06];

/// Directories macOS archives and disk images include outside app bundles.
const IGNORED_METADATA_DIRS: &[&str] = &[
    "__MACOSX",
    ".Trashes",
    ".fseventsd",
    ".Spotlight-V100",
    ".TemporaryItems",
];

/// Partition image extensions that `7z` may unpack from a GPT/APM `.dmg`.
const DMG_PARTITION_EXTS: &[&str] = &["hfs", "hfsx", "apfs", "img"];

/// Monotonic counter for unique staging directory names within this process.
static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Options for `rosemary install`.
#[derive(Args, Debug)]
pub struct InstallOptions {
    /// Path to a .app bundle, .zip, .tar.gz/.tgz archive, or .dmg disk image
    #[arg(required_unless_present = "list", conflicts_with = "list")]
    pub source: Option<PathBuf>,
    /// Prefix directory to install into (defaults to ROSEMARY_PREFIX or the default prefix)
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
    /// Overwrite an existing installed application with the same bundle name
    #[arg(long, conflicts_with = "list")]
    pub force: bool,
    /// Inspect and show what would be installed without modifying the prefix
    #[arg(long, conflicts_with = "list")]
    pub dry_run: bool,
    /// List applications currently installed in the prefix
    #[arg(long)]
    pub list: bool,
}

/// Options for `rosemary uninstall`.
#[derive(Args, Debug)]
pub struct UninstallOptions {
    /// Application .app name, display name, or CFBundleIdentifier to remove
    #[arg(value_name = "NAME_OR_BUNDLE_ID")]
    pub target: String,
    /// Prefix directory to remove from (defaults to ROSEMARY_PREFIX or the default prefix)
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
    /// Show which application would be removed without deleting anything
    #[arg(long)]
    pub dry_run: bool,
}

/// Options for `rosemary list-apps`.
#[derive(Args, Debug)]
pub struct ListAppsOptions {
    /// Prefix directory to inspect (defaults to ROSEMARY_PREFIX or the default prefix)
    #[arg(long, value_name = "DIR")]
    pub prefix: Option<PathBuf>,
}

/// `rosemary install ...`.
pub fn install(options: InstallOptions) -> ExitCode {
    if options.list {
        return list_apps(ListAppsOptions {
            prefix: options.prefix,
        });
    }
    let Some(source) = options.source else {
        eprintln!("rosemary install: missing source path (or pass --list)");
        return ExitCode::FAILURE;
    };
    let (prefix_dir, is_default) = match resolve_prefix_from_env(options.prefix.as_deref()) {
        Ok(resolved) => resolved,
        Err(e) => {
            eprintln!("rosemary install: {e}");
            return ExitCode::FAILURE;
        }
    };
    match install_from_source(
        &source,
        &prefix_dir,
        is_default,
        options.force,
        options.dry_run,
    ) {
        Ok(reports) => {
            for (index, report) in reports.iter().enumerate() {
                if index > 0 {
                    println!("");
                }
                print_install_report(report, options.dry_run);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rosemary install: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `rosemary uninstall ...`.
pub fn uninstall(options: UninstallOptions) -> ExitCode {
    let (prefix_dir, _) = match resolve_prefix_from_env(options.prefix.as_deref()) {
        Ok(resolved) => resolved,
        Err(e) => {
            eprintln!("rosemary uninstall: {e}");
            return ExitCode::FAILURE;
        }
    };
    match uninstall_app(&options.target, &prefix_dir, options.dry_run) {
        Ok(report) => {
            print_uninstall_report(&report, options.dry_run);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rosemary uninstall: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `rosemary list-apps ...` and `rosemary install --list ...`.
pub fn list_apps(options: ListAppsOptions) -> ExitCode {
    let (prefix_dir, _) = match resolve_prefix_from_env(options.prefix.as_deref()) {
        Ok(resolved) => resolved,
        Err(e) => {
            eprintln!("rosemary list-apps: {e}");
            return ExitCode::FAILURE;
        }
    };
    match discover_installed_apps(&prefix_dir) {
        Ok(apps) => {
            let apps_dir = applications_dir(&prefix_dir);
            if apps.is_empty() {
                println!("No applications installed in {}.", apps_dir.display());
            } else {
                print_installed_apps(&apps);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rosemary list-apps: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Summary of a single installed (or dry-run) application bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InstallReport {
    info: BundleInfo,
    installed_path: PathBuf,
    launch_command: String,
    replaced: bool,
}

/// Summary of an uninstalled (or dry-run) application bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
struct UninstallReport {
    app: InstalledApp,
}

/// Metadata parsed from a `.app` bundle's `Contents/Info.plist` and executable.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BundleInfo {
    bundle_name: String,
    display_name: String,
    bundle_id: Option<String>,
    version: Option<String>,
    executable_name: Option<String>,
    architecture: Architecture,
}

/// An application discovered in `<prefix>/root/Applications/`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InstalledApp {
    bundle_name: String,
    display_name: String,
    bundle_id: Option<String>,
    version: Option<String>,
    architecture: Architecture,
    path: PathBuf,
}

impl InstalledApp {
    fn bundle_stem(&self) -> &str {
        strip_app_suffix(&self.bundle_name).unwrap_or(&self.bundle_name)
    }
}

/// CPU architecture(s) observed in a bundle's main executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Architecture {
    Arm64,
    X86_64,
    Universal,
    X86,
    Arm,
    PowerPc,
    Script,
    Unknown,
}

impl fmt::Display for Architecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Architecture::Arm64 => f.write_str("arm64"),
            Architecture::X86_64 => f.write_str("x86_64"),
            Architecture::Universal => f.write_str("universal"),
            Architecture::X86 => f.write_str("x86"),
            Architecture::Arm => f.write_str("arm"),
            Architecture::PowerPc => f.write_str("ppc"),
            Architecture::Script => f.write_str("script"),
            Architecture::Unknown => f.write_str("unknown"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceKind {
    AppDir,
    Zip,
    TarGz,
    Dmg,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DmgTool {
    SevenZip(PathBuf),
    Bsdtar(PathBuf),
}

impl DmgTool {
    fn name(&self) -> &str {
        match self {
            DmgTool::SevenZip(path) | DmgTool::Bsdtar(path) => path
                .file_name()
                .and_then(OsStr::to_str)
                .unwrap_or("dmg-tool"),
        }
    }
}

/// RAII cleanup guard for staging and extraction temporary directories.
struct TempDirGuard {
    path: PathBuf,
    armed: bool,
}

impl TempDirGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = remove_tree_force(&self.path);
        }
    }
}

fn applications_dir(prefix_dir: &Path) -> PathBuf {
    Prefix::at(prefix_dir).drive().join(APPLICATIONS_DIR)
}

fn resolve_prefix_from_env(explicit: Option<&Path>) -> Result<(PathBuf, bool), String> {
    resolve_prefix(
        explicit,
        std::env::var_os("ROSEMARY_PREFIX"),
        crate::prefix_cli::default_prefix(),
    )
}

/// Resolve the target prefix directory and whether it matches the default prefix.
fn resolve_prefix(
    explicit: Option<&Path>,
    env_prefix: Option<OsString>,
    default: Option<PathBuf>,
) -> Result<(PathBuf, bool), String> {
    if let Some(dir) = explicit {
        if dir.as_os_str().is_empty() {
            return Err("--prefix directory cannot be empty".into());
        }
        let is_default = default.as_deref() == Some(dir);
        return Ok((dir.to_path_buf(), is_default));
    }
    if let Some(named) = env_prefix {
        return match prefix::layout::setting_from(Some(named)) {
            Setting::At(dir) => {
                let is_default = default.as_deref() == Some(dir.as_path());
                Ok((dir, is_default))
            }
            Setting::Off => Err(
                "ROSEMARY_PREFIX is disabled; pass --prefix DIR to select a target prefix".into(),
            ),
        };
    }
    default
        .map(|dir| (dir, true))
        .ok_or_else(|| "no $HOME or $XDG_DATA_HOME set; pass --prefix DIR".into())
}

fn install_from_source(
    source: &Path,
    prefix_dir: &Path,
    is_default_prefix: bool,
    force: bool,
    dry_run: bool,
) -> Result<Vec<InstallReport>, String> {
    let path_env = std::env::var_os("PATH");
    install_from_source_with_path(
        source,
        prefix_dir,
        is_default_prefix,
        force,
        dry_run,
        path_env.as_deref(),
    )
}

fn install_from_source_with_path(
    source: &Path,
    prefix_dir: &Path,
    is_default_prefix: bool,
    force: bool,
    dry_run: bool,
    path_env: Option<&OsStr>,
) -> Result<Vec<InstallReport>, String> {
    let kind = detect_source_kind(source)?;
    let apps_dir = applications_dir(prefix_dir);

    if !dry_run {
        ensure_prefix_applications(prefix_dir)?;
    }

    // Extract archives/DMGs into a guarded staging directory. Real installs
    // stage inside `<prefix>/root/Applications/` so the final rename is an
    // atomic same-filesystem move and never overflows a small `/tmp` tmpfs.
    // Dry runs stage in the system temp dir so the prefix is never touched.
    let (_extract_guard, candidates, move_from_staging) = match kind {
        SourceKind::AppDir => (None, vec![source.to_path_buf()], false),
        SourceKind::Zip | SourceKind::TarGz | SourceKind::Dmg => {
            let staging_parent = if dry_run {
                std::env::temp_dir()
            } else {
                apps_dir.clone()
            };
            let staging = TempDirGuard::new(make_unique_dir(&staging_parent, STAGING_PREFIX)?);
            let extract_root = staging.path().join("extract");
            std::fs::DirBuilder::new()
                .mode(STAGING_DIR_MODE)
                .create(&extract_root)
                .map_err(|e| format!("{}: {e}", extract_root.display()))?;

            match kind {
                SourceKind::Zip => extract_zip(source, &extract_root)?,
                SourceKind::TarGz => extract_tar_gz(source, &extract_root)?,
                SourceKind::Dmg => extract_dmg(source, &extract_root, path_env)?,
                SourceKind::AppDir => unreachable!(),
            }

            let found = discover_app_bundles(&extract_root)?;
            if found.is_empty() {
                return Err(format!("no .app bundle found in {}", source.display()));
            }
            // Paranoia check: ensure every discovered bundle lives strictly
            // inside `extract_root` after resolving its parent.
            let canon_root = std::fs::canonicalize(&extract_root)
                .map_err(|e| format!("{}: {e}", extract_root.display()))?;
            for app in &found {
                let canon_app =
                    std::fs::canonicalize(app).map_err(|e| format!("{}: {e}", app.display()))?;
                if !canon_app.starts_with(&canon_root) {
                    return Err(format!(
                        "extracted bundle {} escapes staging directory",
                        app.display()
                    ));
                }
            }
            (Some(staging), found, !dry_run)
        }
    };

    // Validate every candidate bundle and check for duplicate/existing names
    // up front so multi-bundle installs never fail halfway through.
    let mut planned: Vec<(PathBuf, BundleInfo, PathBuf, bool)> =
        Vec::with_capacity(candidates.len());
    let mut seen_names: HashSet<String> = HashSet::new();

    for candidate in candidates {
        validate_bundle_tree(&candidate)?;
        let info = inspect_bundle(&candidate)?;
        let key = info.bundle_name.to_ascii_lowercase();
        if !seen_names.insert(key) {
            return Err(format!(
                "source contains multiple bundles named '{}'",
                info.bundle_name
            ));
        }
        let dest = apps_dir.join(&info.bundle_name);
        let exists = std::fs::symlink_metadata(&dest).is_ok();
        if exists {
            if !move_from_staging
                && let (Ok(canon_src), Ok(canon_dst)) = (
                    std::fs::canonicalize(&candidate),
                    std::fs::canonicalize(&dest),
                )
                && canon_src == canon_dst
            {
                return Err(format!(
                    "{}: source and destination refer to the same bundle",
                    candidate.display()
                ));
            }
            if !force {
                return Err(format!(
                    "{} is already installed at {}; pass --force to replace it",
                    info.bundle_name,
                    dest.display()
                ));
            }
        }
        planned.push((candidate, info, dest, exists));
    }

    if dry_run {
        return Ok(planned
            .into_iter()
            .map(|(_, info, dest, exists)| {
                let launch = launch_command(prefix_dir, is_default_prefix, &info.bundle_name);
                InstallReport {
                    info,
                    installed_path: dest,
                    launch_command: launch,
                    replaced: exists,
                }
            })
            .collect());
    }

    let mut reports = Vec::with_capacity(planned.len());
    for (candidate, info, dest, exists) in planned {
        install_validated_bundle(
            &candidate,
            &apps_dir,
            &info.bundle_name,
            &dest,
            exists,
            move_from_staging,
        )?;
        let launch = launch_command(prefix_dir, is_default_prefix, &info.bundle_name);
        reports.push(InstallReport {
            info,
            installed_path: dest,
            launch_command: launch,
            replaced: exists,
        });
    }
    Ok(reports)
}

/// Ensure the prefix layout exists (without downloading a MiniDarwin base) and
/// `<prefix>/root/Applications/` is ready.
fn ensure_prefix_applications(prefix_dir: &Path) -> Result<(), String> {
    if prefix::layout::created(prefix_dir) {
        prefix::layout::fill_in(prefix_dir)
            .map_err(|e| format!("{}: {e}", prefix_dir.display()))?;
    } else {
        prefix::layout::create(prefix_dir).map_err(|e| format!("{}: {e}", prefix_dir.display()))?;
    }
    let apps_dir = applications_dir(prefix_dir);
    std::fs::create_dir_all(&apps_dir).map_err(|e| format!("{}: {e}", apps_dir.display()))?;
    Ok(())
}

/// Atomically install a validated `.app` bundle into `dest` using a guarded
/// staging directory inside `apps_dir`.
fn install_validated_bundle(
    source_app: &Path,
    apps_dir: &Path,
    bundle_name: &str,
    dest: &Path,
    replace_existing: bool,
    move_source: bool,
) -> Result<(), String> {
    let staging = TempDirGuard::new(make_unique_dir(apps_dir, STAGING_PREFIX)?);
    let staged_app = staging.path().join(bundle_name);

    if move_source {
        std::fs::rename(source_app, &staged_app).map_err(|e| {
            format!(
                "could not stage {} into {}: {e}",
                source_app.display(),
                staged_app.display()
            )
        })?;
    } else {
        copy_bundle_tree(source_app, &staged_app)?;
    }

    if replace_existing {
        let backup = staging.path().join(format!("backup-{bundle_name}"));
        std::fs::rename(dest, &backup)
            .map_err(|e| format!("could not move existing {} aside: {e}", dest.display()))?;
        if let Err(e) = std::fs::rename(&staged_app, dest) {
            // Roll back so a failed rename never leaves the user without their
            // previous copy.
            let _ = std::fs::rename(&backup, dest);
            return Err(format!("could not install into {}: {e}", dest.display()));
        }
    } else {
        std::fs::rename(&staged_app, dest)
            .map_err(|e| format!("could not install into {}: {e}", dest.display()))?;
    }
    Ok(())
}

/// Discover all `.app` bundles installed directly in `<prefix>/root/Applications/`.
fn discover_installed_apps(prefix_dir: &Path) -> Result<Vec<InstalledApp>, String> {
    let apps_dir = applications_dir(prefix_dir);
    if !apps_dir.is_dir() {
        return Ok(Vec::new());
    }
    let entries =
        std::fs::read_dir(&apps_dir).map_err(|e| format!("{}: {e}", apps_dir.display()))?;
    let mut apps = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", apps_dir.display()))?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.starts_with('.') || !has_app_suffix(name_str) {
            continue;
        }
        let path = entry.path();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(_) => continue,
        };
        if !meta.file_type().is_dir() {
            continue;
        }
        apps.push(inspect_installed_bundle(&path, name_str));
    }
    apps.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
            .then_with(|| a.bundle_name.cmp(&b.bundle_name))
    });
    Ok(apps)
}

fn uninstall_app(
    target: &str,
    prefix_dir: &Path,
    dry_run: bool,
) -> Result<UninstallReport, String> {
    let query = target.trim();
    if query.is_empty() {
        return Err("application name or bundle ID cannot be empty".into());
    }
    let apps_dir = applications_dir(prefix_dir);
    let installed = discover_installed_apps(prefix_dir)?;

    let matches: Vec<&InstalledApp> = installed
        .iter()
        .filter(|app| {
            app.bundle_name.eq_ignore_ascii_case(query)
                || app.bundle_stem().eq_ignore_ascii_case(query)
                || app.display_name.eq_ignore_ascii_case(query)
                || app
                    .bundle_id
                    .as_deref()
                    .is_some_and(|id| id.eq_ignore_ascii_case(query))
        })
        .collect();

    let chosen = match matches.as_slice() {
        [] => {
            return Err(format!(
                "no installed application matching '{query}' in {}",
                apps_dir.display()
            ));
        }
        [one] => (*one).clone(),
        many => {
            // Allow disambiguating case-distinct `.app` directory names on
            // case-sensitive filesystems when the user typed the exact name.
            let exact: Vec<&InstalledApp> = many
                .iter()
                .copied()
                .filter(|app| app.bundle_name == query)
                .collect();
            if exact.len() == 1 {
                exact[0].clone()
            } else {
                let mut msg = format!("multiple installed applications match '{query}':");
                for app in many {
                    let id = app.bundle_id.as_deref().unwrap_or("-");
                    msg.push_str(&format!(
                        "\n  - {} ({}, {})",
                        app.bundle_name, app.display_name, id
                    ));
                }
                msg.push_str(
                    "\nSpecify the exact .app bundle name or CFBundleIdentifier to disambiguate.",
                );
                return Err(msg);
            }
        }
    };

    // Defense-in-depth: confirm the target is a direct, non-symlink directory
    // child of `<prefix>/root/Applications/`.
    if chosen.path.parent() != Some(apps_dir.as_path()) {
        return Err(format!(
            "refusing to remove {}: not directly inside {}",
            chosen.path.display(),
            apps_dir.display()
        ));
    }
    let meta = std::fs::symlink_metadata(&chosen.path)
        .map_err(|e| format!("{}: {e}", chosen.path.display()))?;
    if !meta.file_type().is_dir() || meta.file_type().is_symlink() {
        return Err(format!(
            "refusing to remove {}: not a regular directory",
            chosen.path.display()
        ));
    }
    let canon_apps =
        std::fs::canonicalize(&apps_dir).map_err(|e| format!("{}: {e}", apps_dir.display()))?;
    let canon_target = std::fs::canonicalize(&chosen.path)
        .map_err(|e| format!("{}: {e}", chosen.path.display()))?;
    if canon_target.parent() != Some(canon_apps.as_path()) {
        return Err(format!(
            "refusing to remove {}: resolves outside {}",
            chosen.path.display(),
            apps_dir.display()
        ));
    }

    if !dry_run {
        remove_tree_force(&chosen.path)
            .map_err(|e| format!("could not remove {}: {e}", chosen.path.display()))?;
    }

    Ok(UninstallReport { app: chosen })
}

/// Detect whether `path` is a `.app` bundle, `.zip`, `.tar.gz`/`.tgz`, or `.dmg`.
fn detect_source_kind(path: &Path) -> Result<SourceKind, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_dir() {
        let name = path
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or_else(|| format!("{}: invalid directory name", path.display()))?;
        if has_app_suffix(name) {
            return Ok(SourceKind::AppDir);
        }
        return Err(format!(
            "{}: source directory is not a .app bundle (expected a .app directory or a .zip, .tar.gz, .tgz, or .dmg file)",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "{}: expected a .app directory or archive file",
            path.display()
        ));
    }
    let lower = path
        .file_name()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        return Ok(SourceKind::TarGz);
    }
    if lower.ends_with(".zip") {
        return Ok(SourceKind::Zip);
    }
    if lower.ends_with(".dmg") {
        return Ok(SourceKind::Dmg);
    }

    // Fall back to magic-byte sniffing for extensionless archives.
    let mut magic = [0u8; 4];
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let n = file
        .read(&mut magic)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if n >= 4 && (magic == ZIP_MAGIC_LOCAL || magic == ZIP_MAGIC_EMPTY) {
        return Ok(SourceKind::Zip);
    }
    if n >= 2 && magic[..2] == GZIP_MAGIC {
        return Ok(SourceKind::TarGz);
    }
    Err(format!(
        "{}: unsupported source format (expected a .app bundle, .zip, .tar.gz/.tgz, or .dmg)",
        path.display()
    ))
}

fn has_app_suffix(name: &str) -> bool {
    strip_app_suffix(name).is_some()
}

fn strip_app_suffix(name: &str) -> Option<&str> {
    if name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".app") {
        Some(&name[..name.len() - 4])
    } else {
        None
    }
}

/// Inspect a `.app` bundle strictly: `Contents/Info.plist` must exist, be a
/// readable dictionary, and stay inside the bundle.
fn inspect_bundle(app_dir: &Path) -> Result<BundleInfo, String> {
    let bundle_name = app_dir
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| has_app_suffix(name) && !name.contains('/') && !name.contains('\0'))
        .ok_or_else(|| format!("{}: invalid .app bundle name", app_dir.display()))?
        .to_string();

    let plist_path = app_dir.join("Contents/Info.plist");
    let plist_meta = std::fs::metadata(&plist_path).map_err(|e| {
        format!(
            "{}: invalid .app bundle (cannot read Contents/Info.plist: {e})",
            app_dir.display()
        )
    })?;
    if !plist_meta.is_file() {
        return Err(format!(
            "{}: Contents/Info.plist is not a regular file",
            app_dir.display()
        ));
    }
    let bytes = std::fs::read(&plist_path).map_err(|e| {
        format!(
            "{}: cannot read Contents/Info.plist: {e}",
            app_dir.display()
        )
    })?;
    let info = foundation::plist::parse(&bytes)
        .map_err(|e| format!("{}: invalid Contents/Info.plist: {e}", app_dir.display()))?;
    if info.as_dictionary().is_none() {
        return Err(format!(
            "{}: Contents/Info.plist must contain a dictionary",
            app_dir.display()
        ));
    }

    let info_str = |key: &str| -> Option<String> {
        info.get(key)?
            .as_str()
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };

    let stem = strip_app_suffix(&bundle_name).unwrap_or(&bundle_name);
    let display_name = info_str("CFBundleDisplayName")
        .or_else(|| info_str("CFBundleName"))
        .unwrap_or_else(|| stem.to_string());
    let bundle_id = info_str("CFBundleIdentifier");
    let version = info_str("CFBundleShortVersionString").or_else(|| info_str("CFBundleVersion"));

    let explicit_exe = info_str("CFBundleExecutable").or_else(|| info_str("NSExecutable"));
    if let Some(ref exe_name) = explicit_exe {
        let mut components = Path::new(exe_name).components();
        if !matches!(components.next(), Some(Component::Normal(_))) || components.next().is_some() {
            return Err(format!(
                "{}: CFBundleExecutable '{}' must be a plain filename",
                app_dir.display(),
                exe_name
            ));
        }
    }
    let candidate_exe = explicit_exe.clone().unwrap_or_else(|| stem.to_string());
    let exe_path = app_dir.join("Contents/MacOS").join(&candidate_exe);
    let (executable_name, architecture) = if exe_path.is_file() {
        (Some(candidate_exe), inspect_architecture(&exe_path))
    } else {
        (explicit_exe, Architecture::Unknown)
    };

    Ok(BundleInfo {
        bundle_name,
        display_name,
        bundle_id,
        version,
        executable_name,
        architecture,
    })
}

/// Infallible bundle inspection for `list-apps`, falling back gracefully if an
/// installed `.app` has a missing or damaged `Info.plist`.
fn inspect_installed_bundle(app_dir: &Path, bundle_name: &str) -> InstalledApp {
    match inspect_bundle(app_dir) {
        Ok(info) => InstalledApp {
            bundle_name: info.bundle_name,
            display_name: info.display_name,
            bundle_id: info.bundle_id,
            version: info.version,
            architecture: info.architecture,
            path: app_dir.to_path_buf(),
        },
        Err(_) => InstalledApp {
            bundle_name: bundle_name.to_string(),
            display_name: strip_app_suffix(bundle_name)
                .unwrap_or(bundle_name)
                .to_string(),
            bundle_id: None,
            version: None,
            architecture: Architecture::Unknown,
            path: app_dir.to_path_buf(),
        },
    }
}

/// Inspect the Mach-O header of `exe` without reading the entire binary.
fn inspect_architecture(exe: &Path) -> Architecture {
    let Ok(mut file) = File::open(exe) else {
        return Architecture::Unknown;
    };
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut head = [0u8; MACHO_HEADER_PROBE_BYTES];
    let Ok(n) = file.read(&mut head) else {
        return Architecture::Unknown;
    };
    let head = &head[..n];
    if head.starts_with(b"#!") {
        return Architecture::Script;
    }
    let Some(cputypes) = macho_cputypes(head, file_len) else {
        return Architecture::Unknown;
    };
    classify_cputypes(&cputypes)
}

fn macho_cputypes(head: &[u8], file_len: u64) -> Option<Vec<i32>> {
    let u32_be = |at: usize| -> Option<u32> {
        Some(u32::from_be_bytes(head.get(at..at + 4)?.try_into().ok()?))
    };
    let u32_le = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(head.get(at..at + 4)?.try_into().ok()?))
    };
    let u64_be = |at: usize| -> Option<u64> {
        Some(u64::from_be_bytes(head.get(at..at + 8)?.try_into().ok()?))
    };

    if let magic @ (FAT_MAGIC | FAT_MAGIC_64) = u32_be(0)? {
        let is_64 = magic == FAT_MAGIC_64;
        let stride = if is_64 {
            FAT_ARCH_64_SIZE
        } else {
            FAT_ARCH_SIZE
        };
        let count = u32_be(4)? as usize;
        if count == 0 || count > MAX_FAT_SLICES {
            return None;
        }
        let mut types = Vec::with_capacity(count);
        for i in 0..count {
            let off = FAT_HEADER_SIZE + i * stride;
            let cputype = u32_be(off)? as i32;
            let (slice_off, slice_size) = if is_64 {
                (u64_be(off + 8)?, u64_be(off + 16)?)
            } else {
                (u64::from(u32_be(off + 8)?), u64::from(u32_be(off + 12)?))
            };
            // Guard against Java `.class` files which share `0xcafe_babe`.
            let end = slice_off.checked_add(slice_size)?;
            if end > file_len {
                return None;
            }
            types.push(cputype);
        }
        return Some(types);
    }

    match u32_le(0)? {
        MH_MAGIC_64 | MH_MAGIC => Some(vec![u32_le(4)? as i32]),
        MH_CIGAM_64 | MH_CIGAM => Some(vec![u32_be(4)? as i32]),
        _ => None,
    }
}

fn classify_cputypes(cputypes: &[i32]) -> Architecture {
    let mut has_arm64 = false;
    let mut has_x86_64 = false;
    let mut has_x86 = false;
    let mut has_arm = false;
    let mut has_ppc = false;
    let mut distinct = 0usize;

    let mut mark = |flag: &mut bool| {
        if !*flag {
            *flag = true;
            distinct += 1;
        }
    };

    for &cpu in cputypes {
        match cpu {
            CPU_TYPE_ARM64 => mark(&mut has_arm64),
            CPU_TYPE_X86_64 => mark(&mut has_x86_64),
            CPU_TYPE_X86 => mark(&mut has_x86),
            CPU_TYPE_ARM => mark(&mut has_arm),
            CPU_TYPE_POWERPC | CPU_TYPE_POWERPC64 => mark(&mut has_ppc),
            _ => {}
        }
    }

    if distinct >= 2 {
        Architecture::Universal
    } else if has_arm64 {
        Architecture::Arm64
    } else if has_x86_64 {
        Architecture::X86_64
    } else if has_x86 {
        Architecture::X86
    } else if has_arm {
        Architecture::Arm
    } else if has_ppc {
        Architecture::PowerPc
    } else {
        Architecture::Unknown
    }
}

/// Validate an archive member path, returning `Ok(None)` for the root entry
/// (`.` / `./`) or `Ok(Some(rel_path))` for a safe relative path.
fn validate_archive_rel_path(raw: &str) -> Result<Option<PathBuf>, String> {
    if raw.contains('\0') {
        return Err("archive entry path contains NUL byte".into());
    }
    if raw.contains('\\') {
        return Err(format!(
            "archive entry '{raw}' contains unsafe backslash separator"
        ));
    }
    if raw.starts_with('/') {
        return Err(format!(
            "archive entry '{raw}' is an absolute path (refusing path traversal)"
        ));
    }
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() || trimmed == "." {
        return Ok(None);
    }

    let mut out = PathBuf::new();
    let mut depth = 0usize;
    let mut started = false;
    for part in trimmed.split('/') {
        if part.is_empty() {
            return Err(format!("archive entry '{raw}' has an empty path component"));
        }
        if part == "." {
            if !started {
                continue;
            }
            return Err(format!(
                "archive entry '{raw}' contains unsafe '.' component"
            ));
        }
        if part == ".." {
            return Err(format!(
                "archive entry '{raw}' attempts path traversal with '..'"
            ));
        }
        started = true;
        depth += 1;
        if depth > MAX_PATH_COMPONENTS {
            return Err(format!("archive entry '{raw}' exceeds maximum path depth"));
        }
        out.push(part);
    }

    if out.as_os_str().is_empty() {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

/// Lexical check that a symlink at `link_rel` pointing to `target` is relative
/// and never climbs above the root directory.
fn check_relative_symlink(link_rel: &Path, target: &str) -> Result<(), String> {
    if target.is_empty() {
        return Err(format!(
            "symlink '{}' has an empty target",
            link_rel.display()
        ));
    }
    if target.contains('\0') {
        return Err(format!(
            "symlink '{}' target contains NUL byte",
            link_rel.display()
        ));
    }
    if target.starts_with('/') {
        return Err(format!(
            "unsafe absolute symlink '{}' -> '{target}'",
            link_rel.display()
        ));
    }
    let mut depth = link_rel
        .parent()
        .map(|p| p.components().count())
        .unwrap_or(0) as isize;
    for part in target.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!(
                        "unsafe symlink '{}' -> '{target}' escapes archive root",
                        link_rel.display()
                    ));
                }
            }
            _ => depth += 1,
        }
    }
    Ok(())
}

/// Walk an entire `.app` bundle tree without following symlinks and verify:
/// - No special files (FIFOs, sockets, device nodes) exist.
/// - Every symlink is relative and stays strictly inside `bundle_root`, even
///   when followed through chained internal symlinks.
fn validate_bundle_tree(bundle_root: &Path) -> Result<(), String> {
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        let cur = if rel.as_os_str().is_empty() {
            bundle_root.to_path_buf()
        } else {
            bundle_root.join(&rel)
        };
        let entries = std::fs::read_dir(&cur).map_err(|e| format!("{}: {e}", cur.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", cur.display()))?;
            let child_rel = rel.join(entry.file_name());
            let child_path = entry.path();
            let meta = std::fs::symlink_metadata(&child_path)
                .map_err(|e| format!("{}: {e}", child_path.display()))?;
            let ft = meta.file_type();
            if ft.is_dir() {
                stack.push(child_rel);
            } else if ft.is_file() {
                continue;
            } else if ft.is_symlink() {
                let target = std::fs::read_link(&child_path)
                    .map_err(|e| format!("{}: {e}", child_path.display()))?;
                verify_confined_symlink(bundle_root, &child_rel, &target)?;
            } else {
                return Err(format!(
                    "refusing special file '{}' inside bundle",
                    child_rel.display()
                ));
            }
        }
    }
    Ok(())
}

/// Resolve `target` from `link_rel`'s parent inside `bundle_root`, following
/// intermediate symlinks step-by-step and failing if any step escapes
/// `bundle_root`, is absolute, or loops.
fn verify_confined_symlink(
    bundle_root: &Path,
    link_rel: &Path,
    target: &Path,
) -> Result<(), String> {
    let target_str = target
        .to_str()
        .ok_or_else(|| format!("symlink '{}' has non-UTF-8 target", link_rel.display()))?;
    if target_str.is_empty() || target_str.contains('\0') {
        return Err(format!(
            "symlink '{}' has invalid target",
            link_rel.display()
        ));
    }
    if target.is_absolute() || target_str.starts_with('/') {
        return Err(format!(
            "unsafe absolute symlink '{}' -> '{target_str}' inside bundle",
            link_rel.display()
        ));
    }

    let mut cur: Vec<OsString> = link_rel
        .parent()
        .map(|p| {
            p.components()
                .filter_map(|c| match c {
                    Component::Normal(s) => Some(s.to_os_string()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

    let mut pending: Vec<OsString> = target_str
        .split('/')
        .filter(|s| !s.is_empty())
        .map(OsString::from)
        .collect();
    pending.reverse();

    let mut hops = 0usize;
    while let Some(part) = pending.pop() {
        if part == "." {
            continue;
        }
        if part == ".." {
            if cur.pop().is_none() {
                return Err(format!(
                    "unsafe symlink '{}' -> '{target_str}' escapes bundle",
                    link_rel.display()
                ));
            }
            continue;
        }
        cur.push(part);
        let probe = cur
            .iter()
            .fold(bundle_root.to_path_buf(), |acc, c| acc.join(c));
        let Ok(meta) = std::fs::symlink_metadata(&probe) else {
            // Dangling internal symlink: continue validating remaining path
            // components lexically against `bundle_root`.
            continue;
        };
        if meta.file_type().is_symlink() {
            hops += 1;
            if hops > MAX_SYMLINK_HOPS {
                return Err(format!(
                    "symlink '{}' -> '{target_str}' exceeds maximum symlink depth",
                    link_rel.display()
                ));
            }
            let next =
                std::fs::read_link(&probe).map_err(|e| format!("{}: {e}", probe.display()))?;
            let next_str = next.to_str().ok_or_else(|| {
                format!(
                    "symlink '{}' resolves through non-UTF-8 link",
                    link_rel.display()
                )
            })?;
            if next.is_absolute() || next_str.starts_with('/') {
                return Err(format!(
                    "unsafe symlink '{}' resolves to absolute link '{next_str}'",
                    link_rel.display()
                ));
            }
            // Replace the symlink component with its target components.
            cur.pop();
            let mut expanded: Vec<OsString> = next_str
                .split('/')
                .filter(|s| !s.is_empty())
                .map(OsString::from)
                .collect();
            expanded.reverse();
            pending.extend(expanded);
        }
    }
    Ok(())
}

/// Create `root/rel_dir` one component at a time, refusing to traverse any
/// symlink or non-directory component.
fn ensure_safe_dir(root: &Path, rel_dir: &Path) -> Result<PathBuf, String> {
    let mut cur = root.to_path_buf();
    for component in rel_dir.components() {
        let Component::Normal(part) = component else {
            return Err(format!(
                "refusing non-normal directory component in '{}'",
                rel_dir.display()
            ));
        };
        cur.push(part);
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "archive attempts to traverse through symlink '{}'",
                        rel_dir.display()
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!(
                        "archive path conflict: '{}' is not a directory",
                        rel_dir.display()
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                std::fs::DirBuilder::new()
                    .mode(STAGING_DIR_MODE)
                    .create(&cur)
                    .map_err(|err| format!("{}: {err}", cur.display()))?;
            }
            Err(e) => return Err(format!("{}: {e}", cur.display())),
        }
    }
    Ok(cur)
}

/// Recursively copy a validated `.app` bundle from `src` to `dst` without
/// following symlinks inside the bundle, preserving relative symlinks and
/// permission bits.
fn copy_bundle_tree(src: &Path, dst: &Path) -> Result<(), String> {
    // Follow a top-level symlink if the caller passed a symlink to a `.app`,
    // while keeping `symlink_metadata` for every child inside the bundle.
    let src_meta = std::fs::metadata(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let root_mode = src_meta.mode() & PERM_MASK;
    std::fs::DirBuilder::new()
        .mode(STAGING_DIR_MODE)
        .create(dst)
        .map_err(|e| format!("{}: {e}", dst.display()))?;

    let mut dir_modes: Vec<(PathBuf, u32)> =
        vec![(dst.to_path_buf(), normalize_dir_mode(root_mode))];
    let mut stack: Vec<(PathBuf, PathBuf)> = vec![(src.to_path_buf(), dst.to_path_buf())];
    let mut buf = vec![0u8; COPY_BUF_SIZE];

    while let Some((cur_src, cur_dst)) = stack.pop() {
        let entries =
            std::fs::read_dir(&cur_src).map_err(|e| format!("{}: {e}", cur_src.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", cur_src.display()))?;
            let from = entry.path();
            let to = cur_dst.join(entry.file_name());
            let meta =
                std::fs::symlink_metadata(&from).map_err(|e| format!("{}: {e}", from.display()))?;
            let ft = meta.file_type();
            if ft.is_dir() {
                std::fs::DirBuilder::new()
                    .mode(STAGING_DIR_MODE)
                    .create(&to)
                    .map_err(|e| format!("{}: {e}", to.display()))?;
                dir_modes.push((to.clone(), normalize_dir_mode(meta.mode() & PERM_MASK)));
                stack.push((from, to));
            } else if ft.is_file() {
                let mut reader =
                    File::open(&from).map_err(|e| format!("{}: {e}", from.display()))?;
                let mut writer = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(STAGING_FILE_MODE)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&to)
                    .map_err(|e| format!("{}: {e}", to.display()))?;
                copy_buffered(&mut reader, &mut writer, &mut buf)
                    .map_err(|e| format!("{}: {e}", to.display()))?;
                let mode = normalize_file_mode(meta.mode() & PERM_MASK);
                writer
                    .set_permissions(Permissions::from_mode(mode))
                    .map_err(|e| format!("{}: {e}", to.display()))?;
            } else if ft.is_symlink() {
                let target =
                    std::fs::read_link(&from).map_err(|e| format!("{}: {e}", from.display()))?;
                std::os::unix::fs::symlink(&target, &to)
                    .map_err(|e| format!("{}: {e}", to.display()))?;
            } else {
                return Err(format!("refusing special file {}", from.display()));
            }
        }
    }

    for (dir, mode) in dir_modes.into_iter().rev() {
        std::fs::set_permissions(&dir, Permissions::from_mode(mode))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

fn copy_buffered(
    reader: &mut impl Read,
    writer: &mut impl Write,
    buf: &mut [u8],
) -> io::Result<u64> {
    let mut total = 0u64;
    loop {
        let n = match reader.read(buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        writer.write_all(&buf[..n])?;
        total += n as u64;
    }
    Ok(total)
}

fn normalize_dir_mode(mode: u32) -> u32 {
    if mode == 0 {
        DEFAULT_DIR_MODE
    } else {
        mode & PERM_MASK
    }
}

fn normalize_file_mode(mode: u32) -> u32 {
    if mode == 0 {
        DEFAULT_FILE_MODE
    } else {
        mode & PERM_MASK
    }
}

/// Create a unique directory under `parent` with the given filename prefix.
fn make_unique_dir(parent: &Path, name_prefix: &str) -> Result<PathBuf, String> {
    let pid = std::process::id();
    for _ in 0..1024 {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!("{name_prefix}{pid}-{seq}"));
        match std::fs::DirBuilder::new()
            .mode(STAGING_DIR_MODE)
            .create(&candidate)
        {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", candidate.display())),
        }
    }
    Err(format!(
        "could not create unique staging directory in {}",
        parent.display()
    ))
}

/// Remove a file or directory tree without following symlinks, relaxing
/// read-only directory modes when necessary so cleanup never stalls on `0o555`
/// bundle subdirectories.
fn remove_tree_force(path: &Path) -> io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if !meta.file_type().is_dir() {
        return std::fs::remove_file(path);
    }
    if std::fs::remove_dir_all(path).is_ok() {
        return Ok(());
    }
    make_dirs_owner_writable(path);
    std::fs::remove_dir_all(path)
}

fn make_dirs_owner_writable(root: &Path) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if let Ok(meta) = std::fs::symlink_metadata(&dir)
            && meta.file_type().is_dir()
        {
            let mode = meta.mode() & PERM_MASK;
            if mode & 0o700 != 0o700 {
                let _ = std::fs::set_permissions(&dir, Permissions::from_mode(mode | 0o700));
            }
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    if entry.file_type().is_ok_and(|t| t.is_dir()) {
                        stack.push(entry.path());
                    }
                }
            }
        }
    }
}

/// Discover top-level `.app` bundles under `root` without descending into
/// already-matched `.app` bundles (avoiding nested helper `.app`s).
fn discover_app_bundles(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    discover_app_bundles_rec(root, 0, &mut found)?;
    found.sort_by(|a, b| a.file_name().cmp(&b.file_name()).then_with(|| a.cmp(b)));
    Ok(found)
}

fn discover_app_bundles_rec(
    dir: &Path,
    depth: usize,
    found: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if depth > MAX_DISCOVER_DEPTH {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if IGNORED_METADATA_DIRS.contains(&name_str) {
            continue;
        }
        let path = entry.path();
        let meta =
            std::fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if has_app_suffix(name_str) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing symlinked .app bundle '{}'",
                    path.display()
                ));
            }
            if meta.file_type().is_dir() {
                found.push(path);
                // Do not descend into `.app` bundles; helper apps inside
                // `Contents/Frameworks/` are part of the parent bundle.
                continue;
            }
        }
        if meta.file_type().is_dir() && !name_str.starts_with('.') {
            discover_app_bundles_rec(&path, depth + 1, found)?;
        }
    }
    Ok(())
}

fn is_ignored_archive_path(rel: &Path) -> bool {
    matches!(
        rel.components().next(),
        Some(Component::Normal(first))
            if first
                .to_str()
                .is_some_and(|name| IGNORED_METADATA_DIRS.contains(&name))
    )
}

// ---------------------------------------------------------------------------
// Safe .zip extraction (Stored + Deflate, ZIP64, Unix modes & symlinks)
// ---------------------------------------------------------------------------

struct ZipEntry {
    raw_name: String,
    method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_offset: u64,
    host_os: u8,
    external_attr: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZipEntryKind {
    Dir(u32),
    File(u32),
    Symlink,
}

fn extract_zip(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let io_err = |e: io::Error| format!("zip: {}: {e}", archive_path.display());
    let mut file = File::open(archive_path).map_err(io_err)?;
    let file_len = file.metadata().map_err(io_err)?.len();
    let entries = parse_zip_central_directory(&mut file, file_len)?;

    let mut dir_modes: BTreeMap<PathBuf, u32> = BTreeMap::new();
    let mut buf = vec![0u8; COPY_BUF_SIZE];

    for entry in &entries {
        let Some(rel) = validate_archive_rel_path(&entry.raw_name)? else {
            continue;
        };
        if is_ignored_archive_path(&rel) {
            continue;
        }
        let kind = classify_zip_entry(entry)?;
        match kind {
            ZipEntryKind::Dir(mode) => {
                let target = ensure_safe_dir(dest_dir, &rel)?;
                dir_modes.insert(target, mode);
            }
            ZipEntryKind::Symlink => {
                if entry.uncompressed_size > MAX_SYMLINK_TARGET_LEN as u64 {
                    return Err(format!(
                        "zip: symlink '{}' target exceeds {} bytes",
                        entry.raw_name, MAX_SYMLINK_TARGET_LEN
                    ));
                }
                let payload = read_zip_payload_bytes(&mut file, file_len, entry)?;
                let target = std::str::from_utf8(&payload).map_err(|_| {
                    format!("zip: symlink '{}' has non-UTF-8 target", entry.raw_name)
                })?;
                check_relative_symlink(&rel, target)?;
                if let Some(parent) = rel.parent().filter(|p| !p.as_os_str().is_empty()) {
                    ensure_safe_dir(dest_dir, parent)?;
                }
                let dst = dest_dir.join(&rel);
                std::os::unix::fs::symlink(target, &dst)
                    .map_err(|e| format!("zip: {}: {e}", dst.display()))?;
            }
            ZipEntryKind::File(mode) => {
                if let Some(parent) = rel.parent().filter(|p| !p.as_os_str().is_empty()) {
                    ensure_safe_dir(dest_dir, parent)?;
                }
                let dst = dest_dir.join(&rel);
                let mut out = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(STAGING_FILE_MODE)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&dst)
                    .map_err(|e| format!("zip: {}: {e}", dst.display()))?;
                stream_zip_payload(&mut file, file_len, entry, &mut out, &mut buf)?;
                out.set_permissions(Permissions::from_mode(mode))
                    .map_err(|e| format!("zip: {}: {e}", dst.display()))?;
            }
        }
    }

    // Apply explicit directory modes deepest-first so read-only directories
    // can be populated before their final mode is set.
    let mut dirs: Vec<(PathBuf, u32)> = dir_modes.into_iter().collect();
    dirs.sort_by_key(|(path, _)| std::cmp::Reverse(path.components().count()));
    for (dir, mode) in dirs {
        std::fs::set_permissions(&dir, Permissions::from_mode(mode))
            .map_err(|e| format!("zip: {}: {e}", dir.display()))?;
    }
    Ok(())
}

fn parse_zip_central_directory(file: &mut File, file_len: u64) -> Result<Vec<ZipEntry>, String> {
    if file_len < ZIP_EOCD_MIN_LEN {
        return Err("zip: file is too short to be a valid ZIP archive".into());
    }
    let tail_len = file_len.min(ZIP_EOCD_MIN_LEN + ZIP_MAX_COMMENT_LEN);
    let tail_start = file_len - tail_len;
    file.seek(SeekFrom::Start(tail_start))
        .map_err(|e| format!("zip: {e}"))?;
    let mut tail = vec![0u8; tail_len as usize];
    file.read_exact(&mut tail)
        .map_err(|e| format!("zip: {e}"))?;

    let eocd_rel = (0..=tail.len() - ZIP_EOCD_MIN_LEN as usize)
        .rev()
        .find(|&i| {
            le_u32(&tail, i) == ZIP_EOCD_SIG
                && i + ZIP_EOCD_MIN_LEN as usize + le_u16(&tail, i + 20) as usize == tail.len()
        })
        .ok_or_else(|| "zip: missing end-of-central-directory record".to_string())?;

    let eocd = &tail[eocd_rel..];
    let disk_num = le_u16(eocd, 4);
    let cd_disk = le_u16(eocd, 6);
    let entries_disk = le_u16(eocd, 8);
    let entries_total = le_u16(eocd, 10);
    let cd_size_32 = le_u32(eocd, 12);
    let cd_offset_32 = le_u32(eocd, 16);

    let needs_zip64 = disk_num == 0xffff
        || cd_disk == 0xffff
        || entries_disk == 0xffff
        || entries_total == 0xffff
        || cd_size_32 == 0xffff_ffff
        || cd_offset_32 == 0xffff_ffff;

    let (count, cd_size, cd_offset) = if needs_zip64 {
        let eocd_abs = tail_start + eocd_rel as u64;
        parse_zip64_eocd(file, file_len, eocd_abs)?
    } else {
        if disk_num != 0 || cd_disk != 0 || entries_disk != entries_total {
            return Err("zip: multi-disk archives are not supported".into());
        }
        (
            u64::from(entries_total),
            u64::from(cd_size_32),
            u64::from(cd_offset_32),
        )
    };

    if count as usize > MAX_ARCHIVE_ENTRIES {
        return Err(format!(
            "zip: archive has {count} entries, exceeding limit {MAX_ARCHIVE_ENTRIES}"
        ));
    }
    if cd_size > ZIP_MAX_CD_SIZE {
        return Err("zip: central directory exceeds maximum allowed size".into());
    }
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| "zip: central directory offset overflow".to_string())?;
    if cd_end > file_len {
        return Err("zip: central directory is out of bounds".into());
    }

    file.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("zip: {e}"))?;
    let mut cd = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd).map_err(|e| format!("zip: {e}"))?;

    let mut entries = Vec::with_capacity(count as usize);
    let mut pos = 0usize;
    for _ in 0..count {
        if pos + ZIP_CENTRAL_HEADER_LEN > cd.len() || le_u32(&cd, pos) != ZIP_CENTRAL_SIG {
            return Err("zip: malformed central directory entry".into());
        }
        let version_made_by = le_u16(&cd, pos + 4);
        let flags = le_u16(&cd, pos + 8);
        let method = le_u16(&cd, pos + 10);
        let crc32 = le_u32(&cd, pos + 16);
        let mut compressed_size = u64::from(le_u32(&cd, pos + 20));
        let mut uncompressed_size = u64::from(le_u32(&cd, pos + 24));
        let name_len = le_u16(&cd, pos + 28) as usize;
        let extra_len = le_u16(&cd, pos + 30) as usize;
        let comment_len = le_u16(&cd, pos + 32) as usize;
        let external_attr = le_u32(&cd, pos + 38);
        let mut local_offset = u64::from(le_u32(&cd, pos + 42));

        let name_start = pos + ZIP_CENTRAL_HEADER_LEN;
        let extra_start = name_start + name_len;
        let comment_start = extra_start + extra_len;
        let next_pos = comment_start + comment_len;
        if next_pos > cd.len() {
            return Err("zip: central directory entry extends past directory end".into());
        }

        let raw_name = std::str::from_utf8(&cd[name_start..extra_start])
            .map_err(|_| "zip: entry filename is not valid UTF-8".to_string())?
            .to_string();

        if flags & ZIP_FLAG_ENCRYPTED != 0 {
            return Err(format!("zip: '{raw_name}' is encrypted (unsupported)"));
        }

        if uncompressed_size == 0xffff_ffff
            || compressed_size == 0xffff_ffff
            || local_offset == 0xffff_ffff
        {
            apply_zip64_extra(
                &cd[extra_start..comment_start],
                &mut uncompressed_size,
                &mut compressed_size,
                &mut local_offset,
            )?;
        }

        entries.push(ZipEntry {
            raw_name,
            method,
            crc32,
            compressed_size,
            uncompressed_size,
            local_offset,
            host_os: (version_made_by >> 8) as u8,
            external_attr,
        });
        pos = next_pos;
    }

    Ok(entries)
}

fn parse_zip64_eocd(
    file: &mut File,
    file_len: u64,
    eocd_abs: u64,
) -> Result<(u64, u64, u64), String> {
    if eocd_abs < ZIP_EOCD64_LOCATOR_LEN {
        return Err("zip: missing ZIP64 end-of-central-directory locator".into());
    }
    file.seek(SeekFrom::Start(eocd_abs - ZIP_EOCD64_LOCATOR_LEN))
        .map_err(|e| format!("zip: {e}"))?;
    let mut locator = [0u8; ZIP_EOCD64_LOCATOR_LEN as usize];
    file.read_exact(&mut locator)
        .map_err(|e| format!("zip: {e}"))?;
    if le_u32(&locator, 0) != ZIP_EOCD64_LOCATOR_SIG {
        return Err("zip: invalid ZIP64 locator signature".into());
    }
    let eocd64_disk = le_u32(&locator, 4);
    let eocd64_offset = le_u64(&locator, 8);
    let total_disks = le_u32(&locator, 16);
    if eocd64_disk != 0 || total_disks > 1 {
        return Err("zip: multi-disk ZIP64 archives are not supported".into());
    }
    if eocd64_offset.saturating_add(56) > file_len {
        return Err("zip: ZIP64 EOCD record is out of bounds".into());
    }
    file.seek(SeekFrom::Start(eocd64_offset))
        .map_err(|e| format!("zip: {e}"))?;
    let mut eocd64 = [0u8; 56];
    file.read_exact(&mut eocd64)
        .map_err(|e| format!("zip: {e}"))?;
    if le_u32(&eocd64, 0) != ZIP_EOCD64_SIG {
        return Err("zip: invalid ZIP64 EOCD signature".into());
    }
    let disk_num = le_u32(&eocd64, 16);
    let cd_disk = le_u32(&eocd64, 20);
    let entries_disk = le_u64(&eocd64, 24);
    let entries_total = le_u64(&eocd64, 32);
    let cd_size = le_u64(&eocd64, 40);
    let cd_offset = le_u64(&eocd64, 48);
    if disk_num != 0 || cd_disk != 0 || entries_disk != entries_total {
        return Err("zip: multi-disk ZIP64 archives are not supported".into());
    }
    Ok((entries_total, cd_size, cd_offset))
}

fn apply_zip64_extra(
    extra: &[u8],
    uncompressed: &mut u64,
    compressed: &mut u64,
    local_offset: &mut u64,
) -> Result<(), String> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let tag = le_u16(extra, pos);
        let len = le_u16(extra, pos + 2) as usize;
        pos += 4;
        if pos + len > extra.len() {
            return Err("zip: truncated extra field".into());
        }
        if tag == ZIP_EXTRA_ZIP64 {
            let field = &extra[pos..pos + len];
            let mut off = 0usize;
            if *uncompressed == 0xffff_ffff {
                if off + 8 > field.len() {
                    return Err("zip: truncated ZIP64 uncompressed size".into());
                }
                *uncompressed = le_u64(field, off);
                off += 8;
            }
            if *compressed == 0xffff_ffff {
                if off + 8 > field.len() {
                    return Err("zip: truncated ZIP64 compressed size".into());
                }
                *compressed = le_u64(field, off);
                off += 8;
            }
            if *local_offset == 0xffff_ffff {
                if off + 8 > field.len() {
                    return Err("zip: truncated ZIP64 local header offset".into());
                }
                *local_offset = le_u64(field, off);
            }
            return Ok(());
        }
        pos += len;
    }
    Err("zip: missing ZIP64 extra field for 64-bit entry".into())
}

fn classify_zip_entry(entry: &ZipEntry) -> Result<ZipEntryKind, String> {
    let trailing_slash = entry.raw_name.ends_with('/');
    if entry.host_os == ZIP_HOST_UNIX || entry.host_os == ZIP_HOST_OSX {
        let unix_mode = entry.external_attr >> 16;
        let perm = unix_mode & PERM_MASK;
        match unix_mode & S_IFMT {
            S_IFLNK => return Ok(ZipEntryKind::Symlink),
            S_IFDIR => return Ok(ZipEntryKind::Dir(normalize_dir_mode(perm))),
            S_IFREG => {
                if trailing_slash {
                    return Ok(ZipEntryKind::Dir(normalize_dir_mode(perm)));
                }
                return Ok(ZipEntryKind::File(normalize_file_mode(perm)));
            }
            0 => {
                if trailing_slash {
                    return Ok(ZipEntryKind::Dir(normalize_dir_mode(perm)));
                }
                return Ok(ZipEntryKind::File(normalize_file_mode(perm)));
            }
            other => {
                return Err(format!(
                    "zip: refusing special Unix entry '{}' (file type {other:#o})",
                    entry.raw_name
                ));
            }
        }
    }
    if trailing_slash || (entry.external_attr & ZIP_DOS_DIR_ATTR) != 0 {
        Ok(ZipEntryKind::Dir(DEFAULT_DIR_MODE))
    } else {
        Ok(ZipEntryKind::File(DEFAULT_FILE_MODE))
    }
}

fn zip_data_offset(file: &mut File, file_len: u64, entry: &ZipEntry) -> Result<u64, String> {
    if entry
        .local_offset
        .saturating_add(ZIP_LOCAL_HEADER_LEN as u64)
        > file_len
    {
        return Err(format!(
            "zip: '{}': local header out of bounds",
            entry.raw_name
        ));
    }
    file.seek(SeekFrom::Start(entry.local_offset))
        .map_err(|e| format!("zip: '{}': {e}", entry.raw_name))?;
    let mut header = [0u8; ZIP_LOCAL_HEADER_LEN];
    file.read_exact(&mut header)
        .map_err(|e| format!("zip: '{}': {e}", entry.raw_name))?;
    if le_u32(&header, 0) != ZIP_LOCAL_SIG {
        return Err(format!(
            "zip: '{}': invalid local file header",
            entry.raw_name
        ));
    }
    let name_len = u64::from(le_u16(&header, 26));
    let extra_len = u64::from(le_u16(&header, 28));
    let data_start = entry
        .local_offset
        .checked_add(ZIP_LOCAL_HEADER_LEN as u64)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or_else(|| format!("zip: '{}': local offset overflow", entry.raw_name))?;
    let data_end = data_start
        .checked_add(entry.compressed_size)
        .ok_or_else(|| format!("zip: '{}': payload size overflow", entry.raw_name))?;
    if data_end > file_len {
        return Err(format!(
            "zip: '{}': compressed payload extends past end of file",
            entry.raw_name
        ));
    }
    Ok(data_start)
}

fn read_zip_payload_bytes(
    file: &mut File,
    file_len: u64,
    entry: &ZipEntry,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(entry.uncompressed_size as usize);
    let mut buf = [0u8; 4096];
    stream_zip_payload(file, file_len, entry, &mut out, &mut buf)?;
    Ok(out)
}

fn stream_zip_payload(
    file: &mut File,
    file_len: u64,
    entry: &ZipEntry,
    writer: &mut impl Write,
    buf: &mut [u8],
) -> Result<(), String> {
    let data_start = zip_data_offset(file, file_len, entry)?;
    file.seek(SeekFrom::Start(data_start))
        .map_err(|e| format!("zip: '{}': {e}", entry.raw_name))?;
    let limited = file.take(entry.compressed_size);

    match entry.method {
        ZIP_METHOD_STORED => {
            if entry.compressed_size != entry.uncompressed_size {
                return Err(format!(
                    "zip: '{}': stored size mismatch ({} vs {})",
                    entry.raw_name, entry.compressed_size, entry.uncompressed_size
                ));
            }
            copy_checked(
                limited,
                writer,
                entry.uncompressed_size,
                entry.crc32,
                &entry.raw_name,
                buf,
            )
        }
        ZIP_METHOD_DEFLATE => {
            let decoder = DeflateDecoder::new(limited);
            copy_checked(
                decoder,
                writer,
                entry.uncompressed_size,
                entry.crc32,
                &entry.raw_name,
                buf,
            )
        }
        other => Err(format!(
            "zip: '{}': unsupported compression method {other} (only stored and deflate are supported)",
            entry.raw_name
        )),
    }
}

/// Copy at most `expected_size` bytes while verifying both exact byte count and
/// CRC-32 checksum (bounding against deflate bombs).
fn copy_checked(
    reader: impl Read,
    writer: &mut impl Write,
    expected_size: u64,
    expected_crc: u32,
    name: &str,
    buf: &mut [u8],
) -> Result<(), String> {
    let mut bounded = reader.take(expected_size.saturating_add(1));
    let mut crc = Crc::new();
    let mut written = 0u64;
    loop {
        let n = match bounded.read(buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("zip: '{name}': {e}")),
        };
        written = written
            .checked_add(n as u64)
            .ok_or_else(|| format!("zip: '{name}': size overflow"))?;
        if written > expected_size {
            return Err(format!(
                "zip: '{name}': decompressed data exceeds declared size ({expected_size} bytes)"
            ));
        }
        crc.update(&buf[..n]);
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("zip: '{name}': {e}"))?;
    }
    if written != expected_size {
        return Err(format!(
            "zip: '{name}': truncated payload (got {written} bytes, expected {expected_size})"
        ));
    }
    if crc.sum() != expected_crc {
        return Err(format!("zip: '{name}': CRC-32 mismatch"));
    }
    Ok(())
}

fn le_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn le_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn le_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

// ---------------------------------------------------------------------------
// Safe .tar.gz / .tgz extraction
// ---------------------------------------------------------------------------

fn extract_tar_gz(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let file =
        File::open(archive_path).map_err(|e| format!("tar.gz: {}: {e}", archive_path.display()))?;
    let mut archive = tar::Archive::new(GzDecoder::new(file));
    let entries = archive
        .entries()
        .map_err(|e| format!("tar.gz: {}: {e}", archive_path.display()))?;

    let mut dir_modes: BTreeMap<PathBuf, u32> = BTreeMap::new();
    let mut count = 0usize;
    let mut buf = vec![0u8; COPY_BUF_SIZE];

    for entry in entries {
        count += 1;
        if count > MAX_ARCHIVE_ENTRIES {
            return Err(format!(
                "tar.gz: archive exceeds limit of {MAX_ARCHIVE_ENTRIES} entries"
            ));
        }
        let mut entry = entry.map_err(|e| format!("tar.gz: {e}"))?;
        let raw_bytes = entry.path_bytes();
        let raw_name = std::str::from_utf8(&raw_bytes)
            .map_err(|_| "tar.gz: entry path is not valid UTF-8".to_string())?
            .to_string();

        let Some(rel) = validate_archive_rel_path(&raw_name)? else {
            continue;
        };
        if is_ignored_archive_path(&rel) {
            continue;
        }

        let header = entry.header();
        let kind = header.entry_type();
        let raw_mode = header
            .mode()
            .map_err(|e| format!("tar.gz: '{raw_name}': {e}"))?;

        if kind.is_dir() {
            let target = ensure_safe_dir(dest_dir, &rel)?;
            dir_modes.insert(target, normalize_dir_mode(raw_mode & PERM_MASK));
        } else if kind.is_file() {
            if let Some(parent) = rel.parent().filter(|p| !p.as_os_str().is_empty()) {
                ensure_safe_dir(dest_dir, parent)?;
            }
            let size = entry.size();
            let dst = dest_dir.join(&rel);
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(STAGING_FILE_MODE)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&dst)
                .map_err(|e| format!("tar.gz: {}: {e}", dst.display()))?;
            let written = copy_buffered(&mut (&mut entry).take(size), &mut out, &mut buf)
                .map_err(|e| format!("tar.gz: '{raw_name}': {e}"))?;
            if written != size {
                return Err(format!("tar.gz: '{raw_name}' is truncated"));
            }
            out.set_permissions(Permissions::from_mode(normalize_file_mode(
                raw_mode & PERM_MASK,
            )))
            .map_err(|e| format!("tar.gz: {}: {e}", dst.display()))?;
        } else if kind.is_symlink() {
            let link_bytes = entry
                .link_name_bytes()
                .ok_or_else(|| format!("tar.gz: symlink '{raw_name}' has no target"))?;
            let target = std::str::from_utf8(&link_bytes)
                .map_err(|_| format!("tar.gz: symlink '{raw_name}' has non-UTF-8 target"))?;
            check_relative_symlink(&rel, target)?;
            if let Some(parent) = rel.parent().filter(|p| !p.as_os_str().is_empty()) {
                ensure_safe_dir(dest_dir, parent)?;
            }
            let dst = dest_dir.join(&rel);
            std::os::unix::fs::symlink(target, &dst)
                .map_err(|e| format!("tar.gz: {}: {e}", dst.display()))?;
        } else if kind.is_hard_link() {
            let link_bytes = entry
                .link_name_bytes()
                .ok_or_else(|| format!("tar.gz: hard link '{raw_name}' has no target"))?;
            let target_str = std::str::from_utf8(&link_bytes)
                .map_err(|_| format!("tar.gz: hard link '{raw_name}' has non-UTF-8 target"))?;
            let Some(target_rel) = validate_archive_rel_path(target_str)? else {
                return Err(format!(
                    "tar.gz: hard link '{raw_name}' targets archive root"
                ));
            };
            let target_path = dest_dir.join(&target_rel);
            let target_meta = std::fs::symlink_metadata(&target_path).map_err(|e| {
                format!("tar.gz: hard link '{raw_name}' -> '{target_str}' target missing: {e}")
            })?;
            if !target_meta.file_type().is_file() {
                return Err(format!(
                    "tar.gz: hard link '{raw_name}' -> '{target_str}' must target a regular file"
                ));
            }
            if let Some(parent) = rel.parent().filter(|p| !p.as_os_str().is_empty()) {
                ensure_safe_dir(dest_dir, parent)?;
            }
            let dst = dest_dir.join(&rel);
            std::fs::hard_link(&target_path, &dst)
                .map_err(|e| format!("tar.gz: {}: {e}", dst.display()))?;
        } else if kind.is_pax_global_extensions()
            || kind.is_pax_local_extensions()
            || kind.is_gnu_longname()
            || kind.is_gnu_longlink()
        {
            continue;
        } else {
            return Err(format!(
                "tar.gz: refusing unsupported special entry '{raw_name}'"
            ));
        }
    }

    let mut dirs: Vec<(PathBuf, u32)> = dir_modes.into_iter().collect();
    dirs.sort_by_key(|(path, _)| std::cmp::Reverse(path.components().count()));
    for (dir, mode) in dirs {
        std::fs::set_permissions(&dir, Permissions::from_mode(mode))
            .map_err(|e| format!("tar.gz: {}: {e}", dir.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// .dmg extraction via available host tools (`7zz`, `7z`, `bsdtar`)
// ---------------------------------------------------------------------------

/// Find available `.dmg` extraction tools on `PATH`, ordered by preference.
fn find_dmg_tools(path_env: Option<&OsStr>) -> Vec<DmgTool> {
    let Some(path_env) = path_env else {
        return Vec::new();
    };
    let search_dirs: Vec<PathBuf> = std::env::split_paths(path_env).collect();
    let mut found = Vec::new();
    for name in ["7zz", "7z", "bsdtar"] {
        if let Some(bin) = find_executable_in_dirs(name, &search_dirs) {
            match name {
                "7zz" | "7z" => found.push(DmgTool::SevenZip(bin)),
                "bsdtar" => found.push(DmgTool::Bsdtar(bin)),
                _ => {}
            }
        }
    }
    found
}

fn find_executable_in_dirs(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in dirs {
        let candidate = dir.join(name);
        if let Ok(meta) = std::fs::metadata(&candidate)
            && meta.is_file()
            && (meta.mode() & 0o111) != 0
        {
            return Some(candidate);
        }
    }
    None
}

fn extract_dmg(dmg_path: &Path, dest_dir: &Path, path_env: Option<&OsStr>) -> Result<(), String> {
    let tools = find_dmg_tools(path_env);
    if tools.is_empty() {
        return Err(
            "extracting .dmg disk images requires `7zz`, `7z`, or `bsdtar` on PATH, but none were found.\n\
             Install one via your package manager (e.g. `7zip` or `libarchive-tools`) and retry."
                .into(),
        );
    }

    let mut errors = Vec::new();
    for (index, tool) in tools.iter().enumerate() {
        let attempt_dir = dest_dir.join(format!("dmg-{index}"));
        std::fs::DirBuilder::new()
            .mode(STAGING_DIR_MODE)
            .create(&attempt_dir)
            .map_err(|e| format!("{}: {e}", attempt_dir.display()))?;

        match run_dmg_tool(tool, dmg_path, &attempt_dir) {
            Ok(()) => {
                if !discover_app_bundles(&attempt_dir)?.is_empty() {
                    return Ok(());
                }
                // Many GPT/APM `.dmg` images extract into a partition image
                // (e.g. `4.hfs` or `disk.img`); unpack one level deeper if so.
                if let Some(partition) = find_dmg_partition_image(&attempt_dir) {
                    let inner_dir = attempt_dir.join("partition");
                    std::fs::DirBuilder::new()
                        .mode(STAGING_DIR_MODE)
                        .create(&inner_dir)
                        .map_err(|e| format!("{}: {e}", inner_dir.display()))?;
                    match run_dmg_tool(tool, &partition, &inner_dir) {
                        Ok(()) if !discover_app_bundles(&inner_dir)?.is_empty() => return Ok(()),
                        Ok(()) => errors.push(format!(
                            "{} extracted partition {} but found no .app bundle",
                            tool.name(),
                            partition.display()
                        )),
                        Err(e) => errors.push(e),
                    }
                } else {
                    errors.push(format!(
                        "{} extracted {} but found no .app bundle",
                        tool.name(),
                        dmg_path.display()
                    ));
                }
            }
            Err(e) => errors.push(e),
        }
        let _ = remove_tree_force(&attempt_dir);
    }

    Err(format!(
        "failed to extract {}: {}",
        dmg_path.display(),
        errors.join("; ")
    ))
}

fn run_dmg_tool(tool: &DmgTool, archive: &Path, out_dir: &Path) -> Result<(), String> {
    let output = match tool {
        DmgTool::SevenZip(bin) => {
            let mut out_flag = OsString::from("-o");
            out_flag.push(out_dir.as_os_str());
            Command::new(bin)
                .arg("x")
                .arg("-y")
                .arg("-bd")
                .arg(out_flag)
                .arg("--")
                .arg(archive)
                .output()
        }
        DmgTool::Bsdtar(bin) => Command::new(bin)
            .arg("-xf")
            .arg(archive)
            .arg("-C")
            .arg(out_dir)
            .arg("--no-same-owner")
            .output(),
    }
    .map_err(|e| format!("failed to run {}: {e}", tool.name()))?;

    let ok = match tool {
        // 7-Zip exit code 1 denotes non-fatal warnings (for example, skipping
        // an external `/Applications` convenience symlink).
        DmgTool::SevenZip(_) => output.status.success() || output.status.code() == Some(1),
        DmgTool::Bsdtar(_) => output.status.success(),
    };
    if ok {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let detail = if !stderr.trim().is_empty() {
        stderr.trim()
    } else {
        stdout.trim()
    };
    Err(format!(
        "{} exited with {}: {}",
        tool.name(),
        output
            .status
            .code()
            .map_or_else(|| "signal".to_string(), |c| format!("status {c}")),
        detail
    ))
}

fn find_dmg_partition_image(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        let is_part = path.extension().and_then(OsStr::to_str).is_some_and(|ext| {
            DMG_PARTITION_EXTS
                .iter()
                .any(|e| ext.eq_ignore_ascii_case(e))
        });
        if is_part {
            let size = meta.len();
            if best.as_ref().is_none_or(|(best_size, _)| size > *best_size) {
                best = Some((size, path));
            }
        }
    }
    best.map(|(_, path)| path)
}

// ---------------------------------------------------------------------------
// Output formatting
// ---------------------------------------------------------------------------

fn launch_command(prefix_dir: &Path, is_default_prefix: bool, bundle_name: &str) -> String {
    let guest_app = format!("/Applications/{bundle_name}");
    if is_default_prefix {
        format!("rosemary run {}", shell_quote(&guest_app))
    } else {
        format!(
            "ROSEMARY_PREFIX={} rosemary run {}",
            shell_quote(&prefix_dir.display().to_string()),
            shell_quote(&guest_app)
        )
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'/' | b'-' | b'.' | b'_' | b':' | b'@' | b'+' | b'=')
        })
    {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn print_install_report(report: &InstallReport, dry_run: bool) {
    let action = match (dry_run, report.replaced) {
        (true, true) => "Dry run: would replace",
        (true, false) => "Dry run: would install",
        (false, true) => "Replaced",
        (false, false) => "Installed",
    };
    println!("{action} {}", report.info.display_name);
    println!("  bundle:       {}", report.info.bundle_name);
    println!(
        "  bundle id:    {}",
        report.info.bundle_id.as_deref().unwrap_or("-")
    );
    println!(
        "  version:      {}",
        report.info.version.as_deref().unwrap_or("-")
    );
    println!("  architecture: {}", report.info.architecture);
    if let Some(exe) = &report.info.executable_name {
        println!("  executable:   {exe}");
    }
    let path_label = if dry_run { "target:" } else { "installed:" };
    println!("  {path_label:<13} {}", report.installed_path.display());
    println!("  launch:       {}", report.launch_command);
}

fn print_uninstall_report(report: &UninstallReport, dry_run: bool) {
    let id = report.app.bundle_id.as_deref().unwrap_or("-");
    if dry_run {
        println!(
            "Dry run: would uninstall {} ({}, {}) at {}",
            report.app.display_name,
            report.app.bundle_name,
            id,
            report.app.path.display()
        );
    } else {
        println!(
            "Uninstalled {} ({}, {}) from {}",
            report.app.display_name,
            report.app.bundle_name,
            id,
            report.app.path.display()
        );
    }
}

fn print_installed_apps(apps: &[InstalledApp]) {
    let name_w = apps
        .iter()
        .map(|a| a.display_name.len())
        .max()
        .unwrap_or(0)
        .max("NAME".len());
    let id_w = apps
        .iter()
        .map(|a| a.bundle_id.as_deref().unwrap_or("-").len())
        .max()
        .unwrap_or(0)
        .max("BUNDLE ID".len());
    let ver_w = apps
        .iter()
        .map(|a| a.version.as_deref().unwrap_or("-").len())
        .max()
        .unwrap_or(0)
        .max("VERSION".len());

    println!(
        "{:<name_w$}  {:<id_w$}  {:<ver_w$}  PATH",
        "NAME", "BUNDLE ID", "VERSION"
    );
    for app in apps {
        println!(
            "{:<name_w$}  {:<id_w$}  {:<ver_w$}  {}",
            app.display_name,
            app.bundle_id.as_deref().unwrap_or("-"),
            app.version.as_deref().unwrap_or("-"),
            app.path.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::{DeflateEncoder, GzEncoder};

    fn test_scratch(label: &str) -> TempDirGuard {
        let dir = make_unique_dir(
            &std::env::temp_dir(),
            &format!("rosemary-inst-test-{label}-"),
        )
        .expect("create test scratch dir");
        TempDirGuard::new(dir)
    }

    fn thin_macho(cputype: i32) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        bytes.extend_from_slice(&cputype.to_le_bytes());
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.resize(64, 0);
        bytes
    }

    fn universal_macho(cputypes: &[i32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&FAT_MAGIC.to_be_bytes());
        bytes.extend_from_slice(&(cputypes.len() as u32).to_be_bytes());
        let mut offset = 0x1000u32;
        for &cpu in cputypes {
            bytes.extend_from_slice(&(cpu as u32).to_be_bytes());
            bytes.extend_from_slice(&0u32.to_be_bytes());
            bytes.extend_from_slice(&offset.to_be_bytes());
            bytes.extend_from_slice(&64u32.to_be_bytes());
            bytes.extend_from_slice(&12u32.to_be_bytes());
            offset += 0x1000;
        }
        bytes.resize(offset as usize, 0);
        bytes
    }

    fn xml_plist(display_name: &str, bundle_id: &str, version: &str, exe: &str) -> String {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <plist version=\"1.0\">\n\
             <dict>\n\
               <key>CFBundleDisplayName</key><string>{display_name}</string>\n\
               <key>CFBundleIdentifier</key><string>{bundle_id}</string>\n\
               <key>CFBundleShortVersionString</key><string>{version}</string>\n\
               <key>CFBundleExecutable</key><string>{exe}</string>\n\
             </dict>\n\
             </plist>\n"
        )
    }

    fn create_sample_app(
        parent: &Path,
        bundle_name: &str,
        display_name: &str,
        bundle_id: &str,
        version: &str,
        exe_name: &str,
        exe_bytes: &[u8],
    ) -> PathBuf {
        let app = parent.join(bundle_name);
        let macos = app.join("Contents/MacOS");
        let resources = app.join("Contents/Resources");
        let fw_a = app.join("Contents/Frameworks/Sample.framework/Versions/A");
        std::fs::create_dir_all(&macos).unwrap();
        std::fs::create_dir_all(&resources).unwrap();
        std::fs::create_dir_all(&fw_a).unwrap();

        std::fs::write(
            app.join("Contents/Info.plist"),
            xml_plist(display_name, bundle_id, version, exe_name),
        )
        .unwrap();
        let exe_path = macos.join(exe_name);
        std::fs::write(&exe_path, exe_bytes).unwrap();
        std::fs::set_permissions(&exe_path, Permissions::from_mode(0o755)).unwrap();
        std::fs::write(resources.join("readme.txt"), b"hello").unwrap();
        std::fs::write(fw_a.join("Sample"), b"dylib").unwrap();
        std::os::unix::fs::symlink(
            "A",
            app.join("Contents/Frameworks/Sample.framework/Versions/Current"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "Versions/Current/Sample",
            app.join("Contents/Frameworks/Sample.framework/Sample"),
        )
        .unwrap();
        app
    }

    struct ZipSpec<'a> {
        name: &'a str,
        data: &'a [u8],
        method: u16,
        unix_mode: u32,
        flags: u16,
        corrupt_crc: bool,
        fake_uncompressed_size: Option<u32>,
    }

    impl<'a> ZipSpec<'a> {
        fn file(name: &'a str, data: &'a [u8], mode: u32, deflate: bool) -> Self {
            Self {
                name,
                data,
                method: if deflate {
                    ZIP_METHOD_DEFLATE
                } else {
                    ZIP_METHOD_STORED
                },
                unix_mode: S_IFREG | mode,
                flags: 0,
                corrupt_crc: false,
                fake_uncompressed_size: None,
            }
        }

        fn dir(name: &'a str, mode: u32) -> Self {
            Self {
                name,
                data: b"",
                method: ZIP_METHOD_STORED,
                unix_mode: S_IFDIR | mode,
                flags: 0,
                corrupt_crc: false,
                fake_uncompressed_size: None,
            }
        }

        fn symlink(name: &'a str, target: &'a str) -> Self {
            Self {
                name,
                data: target.as_bytes(),
                method: ZIP_METHOD_STORED,
                unix_mode: S_IFLNK | 0o777,
                flags: 0,
                corrupt_crc: false,
                fake_uncompressed_size: None,
            }
        }
    }

    fn build_zip(specs: &[ZipSpec<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();

        for spec in specs {
            let mut crc = Crc::new();
            crc.update(spec.data);
            let crc_val = if spec.corrupt_crc {
                crc.sum() ^ 0xffff_ffff
            } else {
                crc.sum()
            };
            let payload = if spec.method == ZIP_METHOD_DEFLATE {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
                enc.write_all(spec.data).unwrap();
                enc.finish().unwrap()
            } else {
                spec.data.to_vec()
            };

            let local_offset = out.len() as u32;
            let comp_size = payload.len() as u32;
            let uncomp_size = spec
                .fake_uncompressed_size
                .unwrap_or(spec.data.len() as u32);

            // Local header; if data-descriptor flag (bit 3) is set, leave
            // local crc/sizes zero as streaming macOS zip tools do.
            let (l_crc, l_comp, l_uncomp) = if spec.flags & 0x0008 != 0 {
                (0u32, 0u32, 0u32)
            } else {
                (crc_val, comp_size, uncomp_size)
            };
            out.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&spec.flags.to_le_bytes());
            out.extend_from_slice(&spec.method.to_le_bytes());
            out.extend_from_slice(&[0u8; 4]);
            out.extend_from_slice(&l_crc.to_le_bytes());
            out.extend_from_slice(&l_comp.to_le_bytes());
            out.extend_from_slice(&l_uncomp.to_le_bytes());
            out.extend_from_slice(&(spec.name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(spec.name.as_bytes());
            out.extend_from_slice(&payload);
            if spec.flags & 0x0008 != 0 {
                out.extend_from_slice(&crc_val.to_le_bytes());
                out.extend_from_slice(&comp_size.to_le_bytes());
                out.extend_from_slice(&uncomp_size.to_le_bytes());
            }

            let version_made_by = (u16::from(ZIP_HOST_UNIX) << 8) | 20;
            central.extend_from_slice(&ZIP_CENTRAL_SIG.to_le_bytes());
            central.extend_from_slice(&version_made_by.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&spec.flags.to_le_bytes());
            central.extend_from_slice(&spec.method.to_le_bytes());
            central.extend_from_slice(&[0u8; 4]);
            central.extend_from_slice(&crc_val.to_le_bytes());
            central.extend_from_slice(&comp_size.to_le_bytes());
            central.extend_from_slice(&uncomp_size.to_le_bytes());
            central.extend_from_slice(&(spec.name.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&(spec.unix_mode << 16).to_le_bytes());
            central.extend_from_slice(&local_offset.to_le_bytes());
            central.extend_from_slice(spec.name.as_bytes());
        }

        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        let count = specs.len() as u16;
        out.extend_from_slice(&central);
        out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    enum TarMember<'a> {
        Dir(&'a str, u32),
        File(&'a str, u32, &'a [u8]),
        Symlink(&'a str, &'a str),
        Hardlink(&'a str, &'a str),
        Fifo(&'a str),
    }

    fn build_tar_gz(members: &[TarMember<'_>]) -> Vec<u8> {
        let mut raw = Vec::new();
        for member in members {
            let mut header = tar::Header::new_gnu();
            let (name, content): (&str, &[u8]) = match member {
                TarMember::Dir(name, mode) => {
                    header.set_entry_type(tar::EntryType::Directory);
                    header.set_mode(*mode);
                    header.set_size(0);
                    (name, b"")
                }
                TarMember::File(name, mode, data) => {
                    header.set_entry_type(tar::EntryType::Regular);
                    header.set_mode(*mode);
                    header.set_size(data.len() as u64);
                    (name, data)
                }
                TarMember::Symlink(name, target) => {
                    header.set_entry_type(tar::EntryType::Symlink);
                    header.set_mode(0o777);
                    header.set_size(0);
                    let bytes = target.as_bytes();
                    header.as_old_mut().linkname[..bytes.len()].copy_from_slice(bytes);
                    (name, b"")
                }
                TarMember::Hardlink(name, target) => {
                    header.set_entry_type(tar::EntryType::Link);
                    header.set_mode(0o644);
                    header.set_size(0);
                    let bytes = target.as_bytes();
                    header.as_old_mut().linkname[..bytes.len()].copy_from_slice(bytes);
                    (name, b"")
                }
                TarMember::Fifo(name) => {
                    header.set_entry_type(tar::EntryType::Fifo);
                    header.set_mode(0o644);
                    header.set_size(0);
                    (name, b"")
                }
            };
            let bytes = name.as_bytes();
            header.as_old_mut().name[..bytes.len()].copy_from_slice(bytes);
            header.set_cksum();
            raw.extend_from_slice(header.as_bytes());
            raw.extend_from_slice(content);
            raw.resize(raw.len().div_ceil(512) * 512, 0);
        }
        raw.extend_from_slice(&[0u8; 1024]);
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&raw).unwrap();
        gz.finish().unwrap()
    }

    fn staging_leftovers(prefix_dir: &Path) -> Vec<String> {
        let apps = applications_dir(prefix_dir);
        let Ok(entries) = std::fs::read_dir(apps) else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                name.starts_with(STAGING_PREFIX).then_some(name)
            })
            .collect()
    }

    #[test]
    fn installs_app_bundle_preserving_symlinks_and_executable_bit() {
        let scratch = test_scratch("app-dir");
        let prefix_dir = scratch.path().join("prefix");
        let src_app = create_sample_app(
            scratch.path(),
            "My App.app",
            "My Awesome App",
            "com.example.myapp",
            "1.4.2",
            "MyAppBin",
            &universal_macho(&[CPU_TYPE_ARM64, CPU_TYPE_X86_64]),
        );

        let reports =
            install_from_source(&src_app, &prefix_dir, false, false, false).expect("install .app");
        assert_eq!(reports.len(), 1);
        let report = &reports[0];
        assert_eq!(report.info.bundle_name, "My App.app");
        assert_eq!(report.info.display_name, "My Awesome App");
        assert_eq!(report.info.bundle_id.as_deref(), Some("com.example.myapp"));
        assert_eq!(report.info.version.as_deref(), Some("1.4.2"));
        assert_eq!(report.info.architecture, Architecture::Universal);
        assert_eq!(report.info.executable_name.as_deref(), Some("MyAppBin"));
        assert!(!report.replaced);
        assert!(
            report
                .launch_command
                .contains("rosemary run '/Applications/My App.app'")
        );

        let installed = applications_dir(&prefix_dir).join("My App.app");
        assert_eq!(report.installed_path, installed);

        let exe_meta =
            std::fs::symlink_metadata(installed.join("Contents/MacOS/MyAppBin")).unwrap();
        assert_eq!(exe_meta.mode() & PERM_MASK, 0o755);

        let current_link = installed.join("Contents/Frameworks/Sample.framework/Versions/Current");
        assert!(
            std::fs::symlink_metadata(&current_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_link(&current_link).unwrap(), Path::new("A"));

        let top_link = installed.join("Contents/Frameworks/Sample.framework/Sample");
        assert_eq!(
            std::fs::read_link(&top_link).unwrap(),
            Path::new("Versions/Current/Sample")
        );
        assert_eq!(std::fs::read(&top_link).unwrap(), b"dylib");
        assert!(staging_leftovers(&prefix_dir).is_empty());
    }

    #[test]
    fn detects_arm64_x86_64_universal_script_and_binary_plist() {
        let scratch = test_scratch("arch");
        let arm_app = create_sample_app(
            scratch.path(),
            "ArmOnly.app",
            "ArmOnly",
            "com.example.arm",
            "1.0",
            "ArmOnly",
            &thin_macho(CPU_TYPE_ARM64),
        );
        assert_eq!(
            inspect_bundle(&arm_app).unwrap().architecture,
            Architecture::Arm64
        );

        let x64_app = create_sample_app(
            scratch.path(),
            "IntelOnly.app",
            "IntelOnly",
            "com.example.x64",
            "1.0",
            "IntelOnly",
            &thin_macho(CPU_TYPE_X86_64),
        );
        assert_eq!(
            inspect_bundle(&x64_app).unwrap().architecture,
            Architecture::X86_64
        );

        let script_app = create_sample_app(
            scratch.path(),
            "Scripted.app",
            "Scripted",
            "com.example.script",
            "1.0",
            "Scripted",
            b"#!/bin/sh\necho hi\n",
        );
        assert_eq!(
            inspect_bundle(&script_app).unwrap().architecture,
            Architecture::Script
        );

        // Binary plist fixture matching `crates/rosemary/src/bundle.rs`.
        let bplist_app = scratch.path().join("BinaryPlist.app");
        std::fs::create_dir_all(bplist_app.join("Contents/MacOS")).unwrap();
        let binary_plist: &[u8] = &[
            98, 112, 108, 105, 115, 116, 48, 48, 209, 1, 2, 95, 16, 18, 67, 70, 66, 117, 110, 100,
            108, 101, 69, 120, 101, 99, 117, 116, 97, 98, 108, 101, 86, 82, 117, 110, 110, 101,
            114, 8, 11, 32, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 39,
        ];
        std::fs::write(bplist_app.join("Contents/Info.plist"), binary_plist).unwrap();
        std::fs::write(
            bplist_app.join("Contents/MacOS/Runner"),
            thin_macho(CPU_TYPE_ARM64),
        )
        .unwrap();
        let info = inspect_bundle(&bplist_app).unwrap();
        assert_eq!(info.executable_name.as_deref(), Some("Runner"));
        assert_eq!(info.display_name, "BinaryPlist");
        assert_eq!(info.architecture, Architecture::Arm64);
    }

    #[test]
    fn refuses_overwrite_without_force_and_replaces_cleanly_with_force() {
        let scratch = test_scratch("force");
        let prefix_dir = scratch.path().join("prefix");
        let v1_dir = scratch.path().join("v1");
        let v2_dir = scratch.path().join("v2");
        std::fs::create_dir_all(&v1_dir).unwrap();
        std::fs::create_dir_all(&v2_dir).unwrap();

        let app_v1 = create_sample_app(
            &v1_dir,
            "Widget.app",
            "Widget",
            "com.example.widget",
            "1.0",
            "Widget",
            &thin_macho(CPU_TYPE_ARM64),
        );
        std::fs::write(app_v1.join("Contents/Resources/only_v1.txt"), b"v1").unwrap();

        let app_v2 = create_sample_app(
            &v2_dir,
            "Widget.app",
            "Widget",
            "com.example.widget",
            "2.0",
            "Widget",
            &thin_macho(CPU_TYPE_ARM64),
        );
        std::fs::write(app_v2.join("Contents/Resources/only_v2.txt"), b"v2").unwrap();

        install_from_source(&app_v1, &prefix_dir, true, false, false).unwrap();

        let err = install_from_source(&app_v2, &prefix_dir, true, false, false).unwrap_err();
        assert!(err.contains("--force"), "unexpected error: {err}");
        let dest = applications_dir(&prefix_dir).join("Widget.app");
        assert!(dest.join("Contents/Resources/only_v1.txt").is_file());
        assert!(!dest.join("Contents/Resources/only_v2.txt").exists());

        let replaced = install_from_source(&app_v2, &prefix_dir, true, true, false).unwrap();
        assert!(replaced[0].replaced);
        assert_eq!(replaced[0].info.version.as_deref(), Some("2.0"));
        assert!(!dest.join("Contents/Resources/only_v1.txt").exists());
        assert!(dest.join("Contents/Resources/only_v2.txt").is_file());
        assert!(staging_leftovers(&prefix_dir).is_empty());
    }

    #[test]
    fn rejects_invalid_bundle_and_escaping_symlinks_in_app_dir() {
        let scratch = test_scratch("bad-app");
        let prefix_dir = scratch.path().join("prefix");

        // Missing Info.plist
        let missing_plist = scratch.path().join("NoPlist.app");
        std::fs::create_dir_all(missing_plist.join("Contents")).unwrap();
        assert!(install_from_source(&missing_plist, &prefix_dir, false, false, false).is_err());

        // Absolute symlink inside bundle
        let abs_app = create_sample_app(
            scratch.path(),
            "AbsLink.app",
            "AbsLink",
            "com.example.abs",
            "1.0",
            "AbsLink",
            &thin_macho(CPU_TYPE_X86_64),
        );
        std::os::unix::fs::symlink("/etc/passwd", abs_app.join("Contents/escape")).unwrap();
        let err = install_from_source(&abs_app, &prefix_dir, false, false, false).unwrap_err();
        assert!(err.contains("absolute symlink"), "{err}");

        // Chained relative symlink escape: a/b -> ../.. (bundle root), a/c -> b/.. (outside!)
        let chain_app = create_sample_app(
            scratch.path(),
            "Chain.app",
            "Chain",
            "com.example.chain",
            "1.0",
            "Chain",
            &thin_macho(CPU_TYPE_X86_64),
        );
        std::fs::create_dir_all(chain_app.join("Contents/a")).unwrap();
        std::os::unix::fs::symlink("../..", chain_app.join("Contents/a/b")).unwrap();
        std::os::unix::fs::symlink("b/..", chain_app.join("Contents/a/c")).unwrap();
        let err = install_from_source(&chain_app, &prefix_dir, false, false, false).unwrap_err();
        assert!(err.contains("escapes bundle"), "{err}");
        assert!(discover_installed_apps(&prefix_dir).unwrap().is_empty());
    }

    #[test]
    fn dry_run_does_not_modify_prefix() {
        let scratch = test_scratch("dry-run");
        let prefix_dir = scratch.path().join("untouched-prefix");
        let app = create_sample_app(
            scratch.path(),
            "DryApp.app",
            "DryApp",
            "com.example.dry",
            "0.9",
            "DryApp",
            &thin_macho(CPU_TYPE_ARM64),
        );

        let report = install_from_source(&app, &prefix_dir, true, false, true).unwrap();
        assert_eq!(report.len(), 1);
        assert_eq!(report[0].info.display_name, "DryApp");
        assert!(
            !prefix_dir.exists(),
            "dry-run must not create the prefix directory"
        );

        // Real install, then dry-run uninstall leaves the app intact.
        install_from_source(&app, &prefix_dir, true, false, false).unwrap();
        let un = uninstall_app("DryApp", &prefix_dir, true).unwrap();
        assert_eq!(un.app.bundle_name, "DryApp.app");
        assert!(applications_dir(&prefix_dir).join("DryApp.app").is_dir());
    }

    #[test]
    fn installs_from_zip_preserving_symlinks_exec_bit_and_skipping_nested_helpers() {
        let scratch = test_scratch("zip-good");
        let prefix_dir = scratch.path().join("prefix");
        let plist = xml_plist("Zip Studio", "com.example.zipstudio", "3.1", "ZipStudio");
        let helper_plist = xml_plist("Helper", "com.example.zipstudio.helper", "3.1", "Helper");
        let exe = thin_macho(CPU_TYPE_X86_64);

        let mut exe_spec = ZipSpec::file(
            "Release/ZipStudio.app/Contents/MacOS/ZipStudio",
            &exe,
            0o755,
            true,
        );
        // Exercise data-descriptor streaming format used by macOS `ditto`.
        exe_spec.flags = 0x0008;

        let zip_bytes = build_zip(&[
            ZipSpec::dir("__MACOSX/", 0o755),
            ZipSpec::file("__MACOSX/._ZipStudio.app", b"appledouble", 0o644, false),
            ZipSpec::file(
                "Release/ZipStudio.app/Contents/Info.plist",
                plist.as_bytes(),
                0o644,
                true,
            ),
            exe_spec,
            ZipSpec::file(
                "Release/ZipStudio.app/Contents/Frameworks/Helper.app/Contents/Info.plist",
                helper_plist.as_bytes(),
                0o644,
                false,
            ),
            ZipSpec::file(
                "Release/ZipStudio.app/Contents/Frameworks/Lib.framework/Versions/A/Lib",
                b"libdata",
                0o644,
                true,
            ),
            ZipSpec::symlink(
                "Release/ZipStudio.app/Contents/Frameworks/Lib.framework/Versions/Current",
                "A",
            ),
        ]);
        let zip_path = scratch.path().join("ZipStudio.zip");
        std::fs::write(&zip_path, zip_bytes).unwrap();

        let reports = install_from_source(&zip_path, &prefix_dir, true, false, false).unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].info.display_name, "Zip Studio");
        assert_eq!(reports[0].info.architecture, Architecture::X86_64);

        let installed = applications_dir(&prefix_dir).join("ZipStudio.app");
        let exe_meta =
            std::fs::symlink_metadata(installed.join("Contents/MacOS/ZipStudio")).unwrap();
        assert_eq!(exe_meta.mode() & PERM_MASK, 0o755);
        assert_eq!(
            std::fs::read_link(
                installed.join("Contents/Frameworks/Lib.framework/Versions/Current")
            )
            .unwrap(),
            Path::new("A")
        );
        // Nested Helper.app stays inside parent bundle, never installed at top level.
        assert!(!applications_dir(&prefix_dir).join("Helper.app").exists());
        assert!(!applications_dir(&prefix_dir).join("__MACOSX").exists());
        assert!(staging_leftovers(&prefix_dir).is_empty());
    }

    #[test]
    fn rejects_hostile_zip_archives() {
        let scratch = test_scratch("zip-hostile");
        let prefix_dir = scratch.path().join("prefix");
        let plist = xml_plist("Evil", "com.example.evil", "1.0", "Evil");

        let mut bomb = ZipSpec::file(
            "Evil.app/Contents/Info.plist",
            plist.as_bytes(),
            0o644,
            true,
        );
        bomb.fake_uncompressed_size = Some(4);

        let mut bad_crc = ZipSpec::file(
            "Evil.app/Contents/Info.plist",
            plist.as_bytes(),
            0o644,
            true,
        );
        bad_crc.corrupt_crc = true;

        let mut encrypted = ZipSpec::file(
            "Evil.app/Contents/Info.plist",
            plist.as_bytes(),
            0o644,
            false,
        );
        encrypted.flags = ZIP_FLAG_ENCRYPTED;

        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "dot-dot traversal",
                build_zip(&[
                    ZipSpec::file(
                        "Evil.app/Contents/Info.plist",
                        plist.as_bytes(),
                        0o644,
                        false,
                    ),
                    ZipSpec::file("Evil.app/../../escaped.txt", b"boom", 0o644, false),
                ]),
            ),
            (
                "wrapper-contained symlink escaping .app",
                build_zip(&[
                    ZipSpec::file(
                        "Wrapper/Evil.app/Contents/Info.plist",
                        plist.as_bytes(),
                        0o644,
                        false,
                    ),
                    ZipSpec::symlink("Wrapper/Evil.app/Contents/link", "../../sibling"),
                ]),
            ),
            (
                "absolute path",
                build_zip(&[ZipSpec::file("/etc/evil.txt", b"boom", 0o644, false)]),
            ),
            (
                "backslash traversal",
                build_zip(&[ZipSpec::file(
                    "Evil.app\\..\\..\\evil",
                    b"boom",
                    0o644,
                    false,
                )]),
            ),
            (
                "absolute symlink",
                build_zip(&[
                    ZipSpec::file(
                        "Evil.app/Contents/Info.plist",
                        plist.as_bytes(),
                        0o644,
                        false,
                    ),
                    ZipSpec::symlink("Evil.app/Contents/link", "/etc/passwd"),
                ]),
            ),
            (
                "escaping relative symlink",
                build_zip(&[
                    ZipSpec::file(
                        "Evil.app/Contents/Info.plist",
                        plist.as_bytes(),
                        0o644,
                        false,
                    ),
                    ZipSpec::symlink("Evil.app/Contents/link", "../../../etc/passwd"),
                ]),
            ),
            (
                "two-stage symlink write",
                build_zip(&[
                    ZipSpec::symlink("Evil.app/Contents/sub", "../.."),
                    ZipSpec::file("Evil.app/Contents/sub/pwned", b"boom", 0o644, false),
                ]),
            ),
            ("deflate size mismatch", build_zip(&[bomb])),
            ("crc mismatch", build_zip(&[bad_crc])),
            ("encrypted entry", build_zip(&[encrypted])),
        ];

        for (i, (label, data)) in cases.iter().enumerate() {
            let zip_path = scratch.path().join(format!("bad-{i}.zip"));
            std::fs::write(&zip_path, data).unwrap();
            assert!(
                install_from_source(&zip_path, &prefix_dir, false, false, false).is_err(),
                "zip case '{label}' was unexpectedly accepted"
            );
            assert!(
                !scratch.path().join("escaped.txt").exists(),
                "zip case '{label}' wrote outside staging"
            );
            assert!(staging_leftovers(&prefix_dir).is_empty());
        }
        assert!(discover_installed_apps(&prefix_dir).unwrap().is_empty());
    }

    #[test]
    fn installs_from_tar_gz_and_rejects_hostile_tarballs() {
        let scratch = test_scratch("targz");
        let prefix_dir = scratch.path().join("prefix");
        let plist_a = xml_plist("Alpha", "com.example.alpha", "1.0", "Alpha");
        let plist_b = xml_plist("Beta", "com.example.beta", "2.0", "Beta");
        let exe = thin_macho(CPU_TYPE_ARM64);

        let good_tgz = build_tar_gz(&[
            TarMember::Dir("./", 0o755),
            TarMember::Dir("./Alpha.app/", 0o755),
            TarMember::Dir("./Alpha.app/Contents/", 0o755),
            TarMember::Dir("./Alpha.app/Contents/MacOS/", 0o755),
            TarMember::File("./Alpha.app/Contents/Info.plist", 0o644, plist_a.as_bytes()),
            TarMember::File("./Alpha.app/Contents/MacOS/Alpha", 0o755, &exe),
            TarMember::Symlink("./Alpha.app/Contents/MacOS/Alias", "Alpha"),
            TarMember::File("./Beta.app/Contents/Info.plist", 0o644, plist_b.as_bytes()),
            TarMember::File("./Beta.app/Contents/MacOS/Beta", 0o755, &exe),
        ]);
        let tgz_path = scratch.path().join("bundle.tar.gz");
        std::fs::write(&tgz_path, good_tgz).unwrap();

        let reports = install_from_source(&tgz_path, &prefix_dir, true, false, false).unwrap();
        assert_eq!(reports.len(), 2);
        let alpha_exe = applications_dir(&prefix_dir).join("Alpha.app/Contents/MacOS/Alpha");
        assert_eq!(
            std::fs::symlink_metadata(&alpha_exe).unwrap().mode() & PERM_MASK,
            0o755
        );
        assert_eq!(
            std::fs::read_link(
                applications_dir(&prefix_dir).join("Alpha.app/Contents/MacOS/Alias")
            )
            .unwrap(),
            Path::new("Alpha")
        );

        let hostile_cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "dot-dot",
                build_tar_gz(&[
                    TarMember::File("Bad.app/Contents/Info.plist", 0o644, plist_a.as_bytes()),
                    TarMember::File("Bad.app/../../escape", 0o644, b"x"),
                ]),
            ),
            (
                "absolute",
                build_tar_gz(&[TarMember::File("/etc/escape", 0o644, b"x")]),
            ),
            (
                "absolute symlink",
                build_tar_gz(&[
                    TarMember::File("Bad.app/Contents/Info.plist", 0o644, plist_a.as_bytes()),
                    TarMember::Symlink("Bad.app/Contents/link", "/etc/passwd"),
                ]),
            ),
            (
                "escaping symlink",
                build_tar_gz(&[
                    TarMember::File("Bad.app/Contents/Info.plist", 0o644, plist_a.as_bytes()),
                    TarMember::Symlink("Bad.app/Contents/link", "../../../etc/passwd"),
                ]),
            ),
            (
                "escaping hardlink",
                build_tar_gz(&[
                    TarMember::File("Bad.app/Contents/Info.plist", 0o644, plist_a.as_bytes()),
                    TarMember::Hardlink("Bad.app/Contents/hard", "../../etc/passwd"),
                ]),
            ),
            (
                "fifo",
                build_tar_gz(&[
                    TarMember::File("Bad.app/Contents/Info.plist", 0o644, plist_a.as_bytes()),
                    TarMember::Fifo("Bad.app/Contents/pipe"),
                ]),
            ),
        ];

        for (i, (label, data)) in hostile_cases.iter().enumerate() {
            let bad_path = scratch.path().join(format!("bad-{i}.tgz"));
            std::fs::write(&bad_path, data).unwrap();
            assert!(
                install_from_source(&bad_path, &prefix_dir, true, false, false).is_err(),
                "tar.gz case '{label}' was unexpectedly accepted"
            );
        }
        assert!(staging_leftovers(&prefix_dir).is_empty());
    }

    fn write_mock_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        std::fs::set_permissions(&path, Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn dmg_detects_missing_tools_and_extracts_with_mocked_tools() {
        let scratch = test_scratch("dmg");
        let prefix_dir = scratch.path().join("prefix");
        let dmg_path = scratch.path().join("FakeApp.dmg");
        std::fs::write(&dmg_path, b"dummy dmg").unwrap();

        // Missing tools on PATH gives a clear, actionable error naming tools.
        let empty_bin = scratch.path().join("empty-bin");
        std::fs::create_dir_all(&empty_bin).unwrap();
        assert!(find_dmg_tools(Some(empty_bin.as_os_str())).is_empty());
        let err = install_from_source_with_path(
            &dmg_path,
            &prefix_dir,
            false,
            false,
            false,
            Some(empty_bin.as_os_str()),
        )
        .unwrap_err();
        assert!(err.contains("7z") && err.contains("bsdtar"), "{err}");

        // Mock `7z` producing a `.app` plus the standard `/Applications` drag
        // symlink beside it (which must be ignored safely).
        let mock_7z_bin = scratch.path().join("mock-7z-bin");
        std::fs::create_dir_all(&mock_7z_bin).unwrap();
        write_mock_script(
            &mock_7z_bin,
            "7z",
            "#!/bin/sh\n\
             out=\"\"\n\
             for arg in \"$@\"; do\n\
               case \"$arg\" in -o*) out=\"${arg#-o}\" ;; esac\n\
             done\n\
             mkdir -p \"$out/DmgApp.app/Contents/MacOS\"\n\
             cat > \"$out/DmgApp.app/Contents/Info.plist\" <<'EOF'\n\
             <plist><dict>\n\
               <key>CFBundleDisplayName</key><string>DMG App</string>\n\
               <key>CFBundleIdentifier</key><string>com.example.dmgapp</string>\n\
               <key>CFBundleShortVersionString</key><string>4.0</string>\n\
               <key>CFBundleExecutable</key><string>DmgApp</string>\n\
             </dict></plist>\n\
             EOF\n\
             printf '#!/bin/sh\\n' > \"$out/DmgApp.app/Contents/MacOS/DmgApp\"\n\
             chmod 755 \"$out/DmgApp.app/Contents/MacOS/DmgApp\"\n\
             ln -s DmgApp \"$out/DmgApp.app/Contents/MacOS/Alias\"\n\
             ln -s /Applications \"$out/Applications\"\n",
        );
        let tools = find_dmg_tools(Some(mock_7z_bin.as_os_str()));
        assert_eq!(tools.len(), 1);
        assert!(matches!(tools[0], DmgTool::SevenZip(_)));

        let reports = install_from_source_with_path(
            &dmg_path,
            &prefix_dir,
            true,
            false,
            false,
            Some(mock_7z_bin.as_os_str()),
        )
        .unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].info.display_name, "DMG App");
        assert_eq!(
            reports[0].info.bundle_id.as_deref(),
            Some("com.example.dmgapp")
        );
        assert_eq!(reports[0].info.architecture, Architecture::Script);
        assert!(applications_dir(&prefix_dir).join("DmgApp.app").is_dir());

        // Mock `7z` returning a nested `4.hfs` partition on first pass and the
        // `.app` bundle on the second pass.
        let mock_part_bin = scratch.path().join("mock-part-bin");
        std::fs::create_dir_all(&mock_part_bin).unwrap();
        write_mock_script(
            &mock_part_bin,
            "7z",
            "#!/bin/sh\n\
             out=\"\"\n\
             src=\"\"\n\
             for arg in \"$@\"; do\n\
               case \"$arg\" in -o*) out=\"${arg#-o}\" ;; *) src=\"$arg\" ;; esac\n\
             done\n\
             case \"$src\" in\n\
               *.hfs)\n\
                 mkdir -p \"$out/PartApp.app/Contents/MacOS\"\n\
                 printf '<plist><dict><key>CFBundleIdentifier</key><string>com.example.part</string></dict></plist>' > \"$out/PartApp.app/Contents/Info.plist\"\n\
                 ;;\n\
               *)\n\
                 printf 'hfs-partition' > \"$out/4.hfs\"\n\
                 ;;\n\
             esac\n",
        );
        let part_reports = install_from_source_with_path(
            &dmg_path,
            &prefix_dir,
            true,
            false,
            false,
            Some(mock_part_bin.as_os_str()),
        )
        .unwrap();
        assert_eq!(part_reports[0].info.bundle_name, "PartApp.app");

        // Mock `bsdtar` fallback when neither `7zz` nor `7z` is present.
        let mock_bsdtar_bin = scratch.path().join("mock-bsdtar-bin");
        std::fs::create_dir_all(&mock_bsdtar_bin).unwrap();
        write_mock_script(
            &mock_bsdtar_bin,
            "bsdtar",
            "#!/bin/sh\n\
             out=\"\"\n\
             while [ \"$#\" -gt 0 ]; do\n\
               if [ \"$1\" = \"-C\" ]; then shift; out=\"$1\"; fi\n\
               shift\n\
             done\n\
             mkdir -p \"$out/TarDmg.app/Contents/MacOS\"\n\
             printf '<plist><dict><key>CFBundleIdentifier</key><string>com.example.tardmg</string></dict></plist>' > \"$out/TarDmg.app/Contents/Info.plist\"\n",
        );
        let bsdtar_reports = install_from_source_with_path(
            &dmg_path,
            &prefix_dir,
            true,
            false,
            false,
            Some(mock_bsdtar_bin.as_os_str()),
        )
        .unwrap();
        assert_eq!(bsdtar_reports[0].info.bundle_name, "TarDmg.app");

        // Mock `7z` that drops a malicious escaping symlink inside `.app` is refused.
        let mock_evil_bin = scratch.path().join("mock-evil-bin");
        std::fs::create_dir_all(&mock_evil_bin).unwrap();
        write_mock_script(
            &mock_evil_bin,
            "7z",
            "#!/bin/sh\n\
             out=\"\"\n\
             for arg in \"$@\"; do\n\
               case \"$arg\" in -o*) out=\"${arg#-o}\" ;; esac\n\
             done\n\
             mkdir -p \"$out/EvilDmg.app/Contents\"\n\
             printf '<plist><dict></dict></plist>' > \"$out/EvilDmg.app/Contents/Info.plist\"\n\
             ln -s ../../escape \"$out/EvilDmg.app/Contents/bad\"\n",
        );
        assert!(
            install_from_source_with_path(
                &dmg_path,
                &prefix_dir,
                true,
                false,
                false,
                Some(mock_evil_bin.as_os_str()),
            )
            .is_err()
        );
        assert!(!applications_dir(&prefix_dir).join("EvilDmg.app").exists());
        assert!(staging_leftovers(&prefix_dir).is_empty());
    }

    #[test]
    fn uninstalls_by_name_display_name_bundle_id_and_refuses_ambiguous_or_escaping() {
        let scratch = test_scratch("uninstall");
        let prefix_dir = scratch.path().join("prefix");
        let exe = thin_macho(CPU_TYPE_ARM64);

        let a = create_sample_app(
            scratch.path(),
            "Alpha.app",
            "Alpha Studio",
            "com.example.alpha",
            "1.0",
            "Alpha",
            &exe,
        );
        let b = create_sample_app(
            scratch.path(),
            "Beta.app",
            "Shared Title",
            "com.example.beta",
            "2.0",
            "Beta",
            &exe,
        );
        let g = create_sample_app(
            scratch.path(),
            "Gamma.app",
            "Shared Title",
            "com.example.gamma",
            "3.0",
            "Gamma",
            &exe,
        );
        for app in [&a, &b, &g] {
            install_from_source(app, &prefix_dir, true, false, false).unwrap();
        }

        // Listing reports all 3 installed apps.
        let listed = discover_installed_apps(&prefix_dir).unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0].bundle_name, "Alpha.app");
        assert_eq!(listed[0].bundle_id.as_deref(), Some("com.example.alpha"));
        assert_eq!(listed[0].version.as_deref(), Some("1.0"));

        // Path traversal / outside target names are never accepted.
        for bad in ["..", "../Library", "/etc", ""] {
            assert!(uninstall_app(bad, &prefix_dir, false).is_err(), "{bad}");
        }
        assert!(prefix_dir.join("root/Library").is_dir());

        // Ambiguous display name lists both candidates and deletes neither.
        let ambig = uninstall_app("Shared Title", &prefix_dir, false).unwrap_err();
        assert!(ambig.contains("Beta.app"), "{ambig}");
        assert!(ambig.contains("Gamma.app"), "{ambig}");
        assert!(applications_dir(&prefix_dir).join("Beta.app").is_dir());
        assert!(applications_dir(&prefix_dir).join("Gamma.app").is_dir());

        // Uninstall by display name.
        let r1 = uninstall_app("Alpha Studio", &prefix_dir, false).unwrap();
        assert_eq!(r1.app.bundle_name, "Alpha.app");
        assert!(!applications_dir(&prefix_dir).join("Alpha.app").exists());

        // Uninstall by CFBundleIdentifier.
        let r2 = uninstall_app("com.example.beta", &prefix_dir, false).unwrap();
        assert_eq!(r2.app.bundle_name, "Beta.app");
        assert!(!applications_dir(&prefix_dir).join("Beta.app").exists());

        // Uninstall by exact .app bundle name.
        let r3 = uninstall_app("Gamma.app", &prefix_dir, false).unwrap();
        assert_eq!(r3.app.bundle_name, "Gamma.app");
        assert!(!applications_dir(&prefix_dir).join("Gamma.app").exists());

        assert!(discover_installed_apps(&prefix_dir).unwrap().is_empty());
    }

    #[test]
    fn resolves_prefix_and_formats_launch_commands() {
        let def = Some(PathBuf::from("/data/rosemary/prefixes/default"));

        assert_eq!(
            resolve_prefix(None, None, def.clone()).unwrap(),
            (PathBuf::from("/data/rosemary/prefixes/default"), true)
        );
        assert_eq!(
            resolve_prefix(Some(Path::new("/custom/p")), None, def.clone()).unwrap(),
            (PathBuf::from("/custom/p"), false)
        );
        assert_eq!(
            resolve_prefix(None, Some(OsString::from("/env/p")), def.clone()).unwrap(),
            (PathBuf::from("/env/p"), false)
        );
        assert!(resolve_prefix(None, Some(OsString::from("off")), def.clone()).is_err());
        assert!(resolve_prefix(None, Some(OsString::from("0")), def.clone()).is_err());
        assert!(resolve_prefix(None, None, None).is_err());

        assert_eq!(
            launch_command(Path::new("/data/default"), true, "Foo.app"),
            "rosemary run /Applications/Foo.app"
        );
        assert_eq!(
            launch_command(Path::new("/data/default"), true, "My Foo.app"),
            "rosemary run '/Applications/My Foo.app'"
        );
        assert_eq!(
            launch_command(Path::new("/my prefix/p"), false, "Foo.app"),
            "ROSEMARY_PREFIX='/my prefix/p' rosemary run /Applications/Foo.app"
        );
    }

    #[test]
    fn handles_readonly_bundle_subdirs_self_install_and_shared_bundle_ids() {
        let scratch = test_scratch("edge");
        let prefix_dir = scratch.path().join("prefix");
        let exe = thin_macho(CPU_TYPE_ARM64);

        // Bundle containing a read-only 0o555 subdirectory.
        let ro_app = create_sample_app(
            scratch.path(),
            "ReadOnly.app",
            "ReadOnly",
            "com.example.shared",
            "1.0",
            "ReadOnly",
            &exe,
        );
        let ro_dir = ro_app.join("Contents/Resources/locked");
        std::fs::create_dir_all(&ro_dir).unwrap();
        std::fs::write(ro_dir.join("data"), b"sealed").unwrap();
        std::fs::set_permissions(&ro_dir, Permissions::from_mode(0o555)).unwrap();

        install_from_source(&ro_app, &prefix_dir, true, false, false).unwrap();
        let installed = applications_dir(&prefix_dir).join("ReadOnly.app");
        assert_eq!(
            std::fs::symlink_metadata(installed.join("Contents/Resources/locked"))
                .unwrap()
                .mode()
                & PERM_MASK,
            0o555
        );

        // Self-install onto the exact installed path is refused even with --force.
        let self_err = install_from_source(&installed, &prefix_dir, true, true, false).unwrap_err();
        assert!(self_err.contains("same bundle"), "{self_err}");

        // Force-replacing a bundle with read-only subdirs succeeds cleanly.
        install_from_source(&ro_app, &prefix_dir, true, true, false).unwrap();

        // Install a second bundle via top-level symlink sharing CFBundleIdentifier.
        let second = create_sample_app(
            scratch.path(),
            "RealSecond.app",
            "Second",
            "com.example.shared",
            "1.0",
            "Second",
            &exe,
        );
        let link = scratch.path().join("SecondLink.app");
        std::os::unix::fs::symlink(&second, &link).unwrap();
        install_from_source(&link, &prefix_dir, true, false, false).unwrap();

        // Shared bundle ID is refused as ambiguous until disambiguated.
        let ambig = uninstall_app("com.example.shared", &prefix_dir, false).unwrap_err();
        assert!(ambig.contains("ReadOnly.app") && ambig.contains("SecondLink.app"));

        // Removing the read-only bundle by exact name succeeds without EACCES.
        uninstall_app("ReadOnly.app", &prefix_dir, false).unwrap();
        uninstall_app("com.example.shared", &prefix_dir, false).unwrap();
        assert!(discover_installed_apps(&prefix_dir).unwrap().is_empty());
    }
}
