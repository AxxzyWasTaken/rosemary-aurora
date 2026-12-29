//! `rosemary open`: route URLs and files to macOS applications in a Rosemary
//! prefix, delivering `GURL` / `odoc` events to an already-running instance or
//! launching the bundle cleanly.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::Parser;
use foundation::plist;

use crate::sync_apps::{
    BundleAssociations, ascii_lower_path_cmp, bundle_stem, clean_plist_string,
    collect_prefix_scan_dirs, extract_bundle_associations, has_app_extension, is_background_only,
    is_hidden_name, normalize_path, normalize_url_scheme, plist_bool, plist_str,
    resolve_display_name, resolve_prefix_dir, strip_app_suffix,
};

#[derive(Parser, Debug)]
#[command(
    name = "rosemary open",
    about = "Open URLs or files with a macOS application in a Rosemary prefix"
)]
struct Cli {
    /// Prefix directory to use (default: ROSEMARY_PREFIX or the default prefix)
    #[arg(long, value_name = "DIR")]
    prefix: Option<PathBuf>,

    /// Application to open with: .app bundle path, app name, or CFBundleIdentifier
    #[arg(short = 'a', long = "app", value_name = "APP")]
    app: Option<String>,

    /// Print resolved application, delivery mode, and mapped targets without launching or IPC
    #[arg(long)]
    dry_run: bool,

    /// URLs or file paths to open (optional when -a APP is provided)
    #[arg(value_name = "TARGET")]
    targets: Vec<OsString>,
}

/// Resolved configuration for `rosemary open`.
#[derive(Debug, Clone)]
pub struct Options {
    pub prefix: PathBuf,
    pub app: Option<String>,
    pub dry_run: bool,
    pub targets: Vec<String>,
}

/// Classification of a single command-line target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetKind {
    /// Non-file URL (`scheme://...`, `mailto:...`, etc.).
    Url { scheme: String },
    /// Local file path (including decoded `file://` URLs).
    File {
        host_path: PathBuf,
        guest_path: PathBuf,
        extension: Option<String>,
    },
}

/// A classified target with both running-instance IPC and cold-launch spellings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTarget {
    pub original: String,
    pub kind: TargetKind,
    /// Passed over `appmailbox` to a running instance (`GURL` or `file://` for `odoc`).
    pub delivery_url: String,
    /// Passed as an argument when cold-launching via `rosemary run`.
    pub launch_arg: String,
}

/// A resolved macOS application bundle ready to receive targets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedApp {
    pub name: String,
    pub bundle_name: Option<String>,
    pub bundle_id: String,
    pub bundle_path: PathBuf,
    pub guest_bundle_path: String,
    pub multiple_instances_prohibited: bool,
    pub background_only: bool,
}

/// One resolved application and all targets routed to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchGroup {
    pub app: ResolvedApp,
    pub targets: Vec<ResolvedTarget>,
}

/// Pure resolution plan produced before any IPC or process launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub prefix: PathBuf,
    pub groups: Vec<DispatchGroup>,
}

#[derive(Debug, Clone)]
struct InstalledBundle {
    app: ResolvedApp,
    associations: BundleAssociations,
}

/// Entry point for `rosemary open ...`.
pub fn command(args: &[OsString]) -> ExitCode {
    let argv = std::iter::once(OsString::from("rosemary open")).chain(args.iter().cloned());
    let cli = match Cli::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(err) => {
            let code = if err.use_stderr() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            };
            let _ = err.print();
            return code;
        }
    };

    let options = match resolve_options(cli) {
        Ok(options) => options,
        Err(err) => {
            eprintln!("rosemary: open: {err}");
            return ExitCode::FAILURE;
        }
    };

    let plan = match build_plan(&options) {
        Ok(plan) => plan,
        Err(err) => {
            eprintln!("rosemary: open: {err}");
            return ExitCode::FAILURE;
        }
    };

    if options.dry_run {
        print_dry_run(&plan);
        return ExitCode::SUCCESS;
    }

    execute_plan(plan)
}

fn resolve_options(cli: Cli) -> Result<Options, String> {
    let prefix = resolve_prefix_dir(cli.prefix)?;
    let mut targets = Vec::with_capacity(cli.targets.len());
    for raw in cli.targets {
        let text = raw
            .into_string()
            .map_err(|_| "target argument is not valid UTF-8".to_string())?;
        targets.push(text);
    }
    Ok(Options {
        prefix,
        app: cli.app,
        dry_run: cli.dry_run,
        targets,
    })
}

/// Build the prefix mount table without touching the process-global namespace
/// singleton, so `--prefix DIR` works cleanly in both CLI calls and unit tests.
fn mount_table_for_prefix(prefix_dir: &Path) -> prefix::ns::mount::Table {
    let drive = prefix::Prefix::at(prefix_dir).drive();
    let root = if !drive.is_dir() && prefix_dir.join("Applications").is_dir() {
        prefix_dir.to_path_buf()
    } else {
        drive
    };
    let user = prefix::layout::user_name();
    let host_home = (std::env::var("ROSEMARY_PREFIX_HOME").as_deref() == Ok("host"))
        .then(|| {
            std::env::var_os("HOME")
                .filter(|home| !home.is_empty())
                .map(PathBuf::from)
        })
        .flatten();
    prefix::ns::mount::Table::rooted(&root, &user, host_home.as_deref())
}

/// Resolve every target and select its target application without touching IPC
/// or launching any process.
pub fn build_plan(options: &Options) -> Result<Plan, String> {
    if options.app.is_none() && options.targets.is_empty() {
        return Err("no target or application given; pass <TARGET>... or -a APP".to_string());
    }

    let table = mount_table_for_prefix(&options.prefix);
    let mut resolved_targets = Vec::with_capacity(options.targets.len());
    for raw in &options.targets {
        resolved_targets.push(classify_and_map_target(raw, &table)?);
    }

    let installed = discover_installed_bundles(&options.prefix, &table);

    if let Some(app_spec) = options.app.as_deref() {
        let app = resolve_explicit_app(app_spec, &options.prefix, &table, &installed)?;
        return Ok(Plan {
            prefix: options.prefix.clone(),
            groups: vec![DispatchGroup {
                app,
                targets: resolved_targets,
            }],
        });
    }

    let mut groups: Vec<DispatchGroup> = Vec::new();
    for target in resolved_targets {
        let app = match &target.kind {
            TargetKind::Url { scheme } => {
                resolve_handler_for_scheme(scheme, &installed).ok_or_else(|| {
                    format!(
                        "no application in prefix {} handles URL scheme {:?} (pass -a APP to choose one)",
                        options.prefix.display(),
                        scheme
                    )
                })?
            }
            TargetKind::File { extension, .. } => {
                let Some(ext) = extension.as_deref() else {
                    return Err(format!(
                        "cannot determine handler for file without extension: {} (pass -a APP to choose one)",
                        target.original
                    ));
                };
                resolve_handler_for_extension(ext, &installed).ok_or_else(|| {
                    format!(
                        "no application in prefix {} handles \".{ext}\" files (pass -a APP to choose one)",
                        options.prefix.display()
                    )
                })?
            }
        };

        if let Some(existing) = groups
            .iter_mut()
            .find(|g| g.app.bundle_path == app.bundle_path)
        {
            existing.targets.push(target);
        } else {
            groups.push(DispatchGroup {
                app,
                targets: vec![target],
            });
        }
    }

    Ok(Plan {
        prefix: options.prefix.clone(),
        groups,
    })
}

fn print_dry_run(plan: &Plan) {
    println!("[dry-run] prefix: {}", plan.prefix.display());
    for group in &plan.groups {
        let id_part = if group.app.bundle_id.is_empty() {
            String::new()
        } else {
            format!(" ({})", group.app.bundle_id)
        };
        println!(
            "[dry-run] app: {}{id_part} [{}]",
            group.app.name,
            group.app.bundle_path.display()
        );
        println!(
            "[dry-run] delivery: dry-run (IPC skipped; would deliver to running instance or launch via rosemary run)"
        );
        if group.targets.is_empty() {
            println!("[dry-run] targets: (none; would reopen or launch application)");
            continue;
        }
        for target in &group.targets {
            match &target.kind {
                TargetKind::Url { scheme } => {
                    println!(
                        "[dry-run] target: url ({scheme}) {} -> delivery={} launch={}",
                        target.original, target.delivery_url, target.launch_arg
                    );
                }
                TargetKind::File { guest_path, .. } => {
                    println!(
                        "[dry-run] target: file {} -> guest={} delivery={}",
                        target.original,
                        guest_path.display(),
                        target.delivery_url
                    );
                }
            }
        }
    }
}

fn execute_plan(plan: Plan) -> ExitCode {
    let server_dir = server::location::directory_for(Some(&plan.prefix));
    let running_apps = query_running_applications(&server_dir);

    let mut to_launch = Vec::new();
    for group in plan.groups {
        let wanted = server::protocol::Application {
            pid: 0,
            bundle: group.app.guest_bundle_path.clone(),
            identifier: (!group.app.bundle_id.is_empty()).then(|| group.app.bundle_id.clone()),
            name: Some(group.app.name.clone()),
            prohibited: group.app.multiple_instances_prohibited,
        };
        if let Some(running) = running_apps
            .iter()
            .find(|app| app.answers(&wanted, server::protocol::Launch::Open))
        {
            let delivery_urls: Vec<String> = group
                .targets
                .iter()
                .map(|t| t.delivery_url.clone())
                .collect();
            match appkit::launch::deliver_open_in(&server_dir, running.pid, &delivery_urls) {
                Ok(()) => continue,
                Err(err) => {
                    eprintln!(
                        "rosemary: open: could not hand off to running {} (pid {}): {err}; launching instead",
                        group.app.name, running.pid
                    );
                }
            }
        }
        to_launch.push(group);
    }

    if to_launch.is_empty() {
        return ExitCode::SUCCESS;
    }

    // SAFETY: `rosemary open` has not started any worker threads yet.
    unsafe { std::env::set_var("ROSEMARY_PREFIX", &plan.prefix) };

    let last = to_launch.pop().expect("non-empty");
    let mut spawn_failed = false;

    for group in to_launch {
        let Ok(exe) = darwin::exe::current() else {
            eprintln!("rosemary: open: could not locate rosemary executable");
            spawn_failed = true;
            continue;
        };
        let launch_args: Vec<OsString> = group
            .targets
            .iter()
            .map(|t| OsString::from(&t.launch_arg))
            .collect();
        if let Err(err) = Command::new(exe)
            .env("ROSEMARY_PREFIX", &plan.prefix)
            .arg("run")
            .arg(&group.app.bundle_path)
            .args(&launch_args)
            .spawn()
        {
            eprintln!(
                "rosemary: open: could not launch {}: {err}",
                group.app.bundle_path.display()
            );
            spawn_failed = true;
        }
    }

    let launch_args: Vec<OsString> = last
        .targets
        .iter()
        .map(|t| OsString::from(&t.launch_arg))
        .collect();
    let code = crate::launch_bundle(last.app.bundle_path.into_os_string(), launch_args);
    if spawn_failed {
        ExitCode::FAILURE
    } else {
        code
    }
}

/// Query running applications from an already-running prefix server without
/// spawning a new server daemon when none is listening.
fn query_running_applications(server_dir: &Path) -> Vec<server::protocol::Application> {
    let socket = server::location::socket_in(server_dir);
    if !socket.exists() {
        return Vec::new();
    }
    let Ok(mut client) = server::client::Client::connect(&socket) else {
        return Vec::new();
    };
    match client.call(&server::protocol::Request::Applications { identifier: None }) {
        Ok(server::protocol::Reply::Applications(apps)) => apps,
        _ => Vec::new(),
    }
}

/// Parse a local `file:` URL (`file:///...`, `file://localhost/...`, `file:/...`)
/// into its decoded host path.
fn parse_local_file_url(raw: &str) -> Option<PathBuf> {
    let prefix = raw.get(..5)?;
    if !prefix.eq_ignore_ascii_case("file:") {
        return None;
    }
    let rest = &raw[5..];
    let encoded_path = if let Some(after_slashes) = rest.strip_prefix("//") {
        let end = after_slashes
            .find(['/', '?', '#'])
            .unwrap_or(after_slashes.len());
        let authority = &after_slashes[..end];
        if !authority.is_empty() && !authority.eq_ignore_ascii_case("localhost") {
            return None;
        }
        let path_and_more = &after_slashes[end..];
        if !path_and_more.starts_with('/') {
            return None;
        }
        path_and_more.split(['?', '#']).next().unwrap_or_default()
    } else if rest.starts_with('/') {
        rest.split(['?', '#']).next().unwrap_or_default()
    } else {
        return None;
    };

    if encoded_path.is_empty() {
        return None;
    }
    let decoded = corefoundation::url::percent_decode(encoded_path, b"/\0");
    Some(PathBuf::from(decoded))
}

/// Return the normalized lowercase scheme if `raw` is a non-file URL.
fn classify_url_scheme(raw: &str) -> Option<String> {
    if raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with("~/")
    {
        return None;
    }
    let (scheme_part, rest) = raw.split_once(':')?;
    if rest.is_empty() {
        return None;
    }
    let scheme = normalize_url_scheme(scheme_part)?;
    if rest.starts_with("//") {
        return Some(scheme);
    }
    // Opaque URL (such as `mailto:user@example.com` or `myapp:open`), unless an
    // actual local file with that exact name exists in the working directory.
    if Path::new(raw).exists() {
        return None;
    }
    Some(scheme)
}

fn classify_and_map_target(
    raw: &str,
    table: &prefix::ns::mount::Table,
) -> Result<ResolvedTarget, String> {
    if raw.is_empty() {
        return Err("target cannot be empty".to_string());
    }

    if let Some(decoded_path) = parse_local_file_url(raw) {
        return map_file_target(raw, &decoded_path, table);
    }

    if let Some(scheme) = classify_url_scheme(raw) {
        return Ok(ResolvedTarget {
            original: raw.to_string(),
            kind: TargetKind::Url { scheme },
            delivery_url: raw.to_string(),
            launch_arg: raw.to_string(),
        });
    }

    map_file_target(raw, Path::new(raw), table)
}

fn map_file_target(
    original: &str,
    path: &Path,
    table: &prefix::ns::mount::Table,
) -> Result<ResolvedTarget, String> {
    let (host_path, guest_path) = map_host_and_guest(path, table);
    let guest_str = guest_path.to_str().ok_or_else(|| {
        format!(
            "mapped guest path is not valid UTF-8: {}",
            guest_path.display()
        )
    })?;
    let extension = guest_path
        .extension()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .filter(|ext| !ext.is_empty());

    let delivery_url = file_url_from_guest_path(guest_str);
    let launch_arg = guest_str.to_string();

    Ok(ResolvedTarget {
        original: original.to_string(),
        kind: TargetKind::File {
            host_path,
            guest_path,
            extension,
        },
        delivery_url,
        launch_arg,
    })
}

fn map_host_and_guest(path: &Path, table: &prefix::ns::mount::Table) -> (PathBuf, PathBuf) {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let abs = normalize_lexical(&abs);

    // If the path does not exist on the host but names an existing file inside
    // the prefix namespace (e.g. `/Users/alice/model.step`), preserve it as a
    // guest path.
    if !abs.exists()
        && let Some(abs_str) = abs.to_str()
        && let Some(in_prefix) = table.to_host(abs_str)
        && in_prefix.exists()
    {
        return (in_prefix, abs);
    }

    let guest = to_guest_with_canonical_fallback(&abs, table).unwrap_or_else(|| abs.clone());
    (abs, guest)
}

fn to_guest_with_canonical_fallback(
    abs: &Path,
    table: &prefix::ns::mount::Table,
) -> Option<PathBuf> {
    let direct = table.to_guest(abs);
    if direct
        .as_ref()
        .is_some_and(|p| !p.starts_with("/Volumes/Host"))
    {
        return direct;
    }
    if let Some(canon) = canonicalize_with_tail(abs)
        && let Some(mapped) = table.to_guest(&canon)
        && !mapped.starts_with("/Volumes/Host")
    {
        return Some(mapped);
    }
    direct
}

fn canonicalize_with_tail(path: &Path) -> Option<PathBuf> {
    let mut existing = path;
    let mut tail: Vec<&OsStr> = Vec::new();
    while !existing.exists() {
        let name = existing.file_name()?;
        tail.push(name);
        existing = existing.parent()?;
    }
    let mut resolved = std::fs::canonicalize(existing).ok()?;
    for component in tail.into_iter().rev() {
        resolved.push(component);
    }
    Some(resolved)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(Path::new("/")),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

fn file_url_from_guest_path(guest_path: &str) -> String {
    let trimmed = if guest_path == "/" {
        "/"
    } else {
        guest_path.trim_end_matches('/')
    };
    format!("file://{}", corefoundation::url::encode_path(trimmed))
}

fn discover_installed_bundles(
    prefix_dir: &Path,
    table: &prefix::ns::mount::Table,
) -> Vec<InstalledBundle> {
    let scan_roots = collect_prefix_scan_dirs(prefix_dir);
    let mut bundles = Vec::new();
    let mut seen_paths = HashSet::new();

    for root in scan_roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .filter(|e| !is_hidden_name(&e.file_name()))
            .map(|e| e.path())
            .filter(|p| has_app_extension(p) && p.is_dir())
            .collect();
        paths.sort_by(|a, b| ascii_lower_path_cmp(a, b));

        for bundle_path in paths {
            let canonical = normalize_path(&bundle_path);
            if !seen_paths.insert(canonical.clone()) {
                continue;
            }
            if let Ok(bundle) = inspect_installed_bundle(&canonical, table) {
                bundles.push(bundle);
            }
        }
    }

    bundles.sort_by(installed_bundle_order);
    bundles
}

fn installed_bundle_order(a: &InstalledBundle, b: &InstalledBundle) -> std::cmp::Ordering {
    a.app
        .name
        .to_ascii_lowercase()
        .cmp(&b.app.name.to_ascii_lowercase())
        .then_with(|| {
            a.app
                .bundle_id
                .to_ascii_lowercase()
                .cmp(&b.app.bundle_id.to_ascii_lowercase())
        })
        .then_with(|| a.app.bundle_path.cmp(&b.app.bundle_path))
}

fn inspect_installed_bundle(
    bundle_path: &Path,
    table: &prefix::ns::mount::Table,
) -> Result<InstalledBundle, String> {
    let info_path = bundle_path.join("Contents/Info.plist");
    if !info_path.is_file() {
        return Err(format!("missing {}", info_path.display()));
    }
    let bytes = std::fs::read(&info_path)
        .map_err(|e| format!("failed to read {}: {e}", info_path.display()))?;
    let info = plist::parse(&bytes)
        .map_err(|e| format!("failed to parse {}: {e}", info_path.display()))?;
    if info.as_dictionary().is_none() {
        return Err(format!(
            "{} does not contain a dictionary",
            info_path.display()
        ));
    }

    let folder_stem = bundle_stem(bundle_path);
    let name = resolve_display_name(
        plist_str(&info, "CFBundleDisplayName"),
        plist_str(&info, "CFBundleName"),
        folder_stem.as_deref(),
    )
    .ok_or_else(|| format!("bundle has no display name: {}", bundle_path.display()))?;

    let bundle_name = plist_str(&info, "CFBundleName")
        .and_then(clean_plist_string)
        .map(|s| strip_app_suffix(&s).to_string())
        .filter(|s| !s.is_empty());
    let bundle_id = plist_str(&info, "CFBundleIdentifier")
        .and_then(clean_plist_string)
        .unwrap_or_default();
    let multiple_instances_prohibited = plist_bool(&info, "LSMultipleInstancesProhibited");
    let background_only = is_background_only(&info);
    let associations = extract_bundle_associations(&info, true);

    let canonical = normalize_path(bundle_path);
    let guest_bundle =
        to_guest_with_canonical_fallback(&canonical, table).unwrap_or_else(|| canonical.clone());

    Ok(InstalledBundle {
        app: ResolvedApp {
            name,
            bundle_name,
            bundle_id,
            bundle_path: canonical,
            guest_bundle_path: guest_bundle.to_string_lossy().into_owned(),
            multiple_instances_prohibited,
            background_only,
        },
        associations,
    })
}

fn resolve_explicit_app(
    app_spec: &str,
    prefix_dir: &Path,
    table: &prefix::ns::mount::Table,
    installed: &[InstalledBundle],
) -> Result<ResolvedApp, String> {
    let trimmed = app_spec.trim();
    if trimmed.is_empty() {
        return Err("-a APP cannot be empty".to_string());
    }

    // 1. Explicit filesystem path (host path or guest path inside prefix).
    if trimmed.contains('/') {
        let raw_path = Path::new(trimmed);
        let candidate = if raw_path.is_dir() {
            Some(raw_path.to_path_buf())
        } else if trimmed.starts_with('/') {
            table.to_host(trimmed).filter(|p| p.is_dir())
        } else {
            None
        };
        let Some(bundle_dir) = candidate else {
            return Err(format!("application bundle not found: {trimmed}"));
        };
        return inspect_installed_bundle(&normalize_path(&bundle_dir), table).map(|b| b.app);
    }

    // Direct `.app` directory in the current working directory.
    let cwd_candidate = Path::new(trimmed);
    if has_app_extension(cwd_candidate) && cwd_candidate.is_dir() {
        return inspect_installed_bundle(&normalize_path(cwd_candidate), table).map(|b| b.app);
    }

    // 2. Match by `CFBundleIdentifier` (case-insensitive).
    if let Some(found) = pick_best_candidate(
        installed
            .iter()
            .filter(|b| {
                !b.app.bundle_id.is_empty() && b.app.bundle_id.eq_ignore_ascii_case(trimmed)
            })
            .collect(),
    ) {
        return Ok(found.app.clone());
    }

    // 3. Match by display name, `CFBundleName`, `.app` directory name, or stem.
    let needle_stem = strip_app_suffix(trimmed);
    let matches_name = |bundle: &InstalledBundle| {
        let dir_name = bundle
            .app
            .bundle_path
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or_default();
        let dir_stem = strip_app_suffix(dir_name);
        bundle.app.name.eq_ignore_ascii_case(trimmed)
            || bundle.app.name.eq_ignore_ascii_case(needle_stem)
            || bundle.app.bundle_name.as_deref().is_some_and(|n| {
                n.eq_ignore_ascii_case(trimmed) || n.eq_ignore_ascii_case(needle_stem)
            })
            || dir_name.eq_ignore_ascii_case(trimmed)
            || dir_stem.eq_ignore_ascii_case(needle_stem)
    };
    if let Some(found) = pick_best_candidate(installed.iter().filter(|b| matches_name(b)).collect())
    {
        return Ok(found.app.clone());
    }

    Err(format!(
        "no application matching {trimmed:?} found in prefix {}",
        prefix_dir.display()
    ))
}

fn pick_best_candidate(mut candidates: Vec<&InstalledBundle>) -> Option<&InstalledBundle> {
    candidates.sort_by(|a, b| {
        a.app
            .background_only
            .cmp(&b.app.background_only)
            .then_with(|| installed_bundle_order(a, b))
    });
    candidates.into_iter().next()
}

fn resolve_handler_for_scheme(scheme: &str, installed: &[InstalledBundle]) -> Option<ResolvedApp> {
    let mut matches: Vec<(bool, u8, &InstalledBundle)> = installed
        .iter()
        .filter_map(|bundle| {
            let claim = bundle
                .associations
                .url_schemes
                .iter()
                .find(|c| c.scheme.eq_ignore_ascii_case(scheme))?;
            Some((!bundle.app.background_only, claim.role_priority, bundle))
        })
        .collect();

    matches.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| installed_bundle_order(a.2, b.2))
    });
    matches.into_iter().next().map(|(_, _, b)| b.app.clone())
}

fn resolve_handler_for_extension(ext: &str, installed: &[InstalledBundle]) -> Option<ResolvedApp> {
    let mut matches: Vec<(u8, u8, bool, &InstalledBundle)> = installed
        .iter()
        .filter_map(|bundle| {
            let claim = bundle
                .associations
                .extensions
                .iter()
                .find(|c| c.extension.eq_ignore_ascii_case(ext))?;
            Some((
                claim.handler_rank,
                claim.role_priority,
                !bundle.app.background_only,
                bundle,
            ))
        })
        .collect();

    matches.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| installed_bundle_order(a.3, b.3))
    });
    matches.into_iter().next().map(|(_, _, _, b)| b.app.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use foundation::plist::Value;
    use std::collections::BTreeMap;
    use std::os::unix::net::UnixDatagram;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rosemary-open-cli-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create tempdir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_bundle(parent: &Path, bundle_dir_name: &str, plist_bytes: &[u8]) -> PathBuf {
        let app = parent.join(bundle_dir_name);
        std::fs::create_dir_all(app.join("Contents")).expect("create bundle");
        std::fs::write(app.join("Contents/Info.plist"), plist_bytes).expect("write Info.plist");
        normalize_path(&app)
    }

    fn make_fixture_prefix(tmp: &TempDir) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
        let prefix = tmp.path().join("prefix");
        let sys_apps = prefix.join("root/Applications");
        let user_apps = prefix.join("root/Users/alice/Applications");
        std::fs::create_dir_all(&sys_apps).unwrap();
        std::fs::create_dir_all(&user_apps).unwrap();

        let cad_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
        <plist version="1.0"><dict>
            <key>CFBundleDisplayName</key><string>CAD Studio</string>
            <key>CFBundleName</key><string>CADStudio</string>
            <key>CFBundleIdentifier</key><string>com.autodesk.fusion360</string>
            <key>CFBundleURLTypes</key>
            <array>
                <dict>
                    <key>CFBundleTypeRole</key><string>Editor</string>
                    <key>CFBundleURLSchemes</key>
                    <array>
                        <string>fusion360</string>
                        <string>adskidmgr</string>
                    </array>
                </dict>
            </array>
            <key>CFBundleDocumentTypes</key>
            <array>
                <dict>
                    <key>CFBundleTypeName</key><string>STEP Model</string>
                    <key>CFBundleTypeRole</key><string>Editor</string>
                    <key>LSHandlerRank</key><string>Owner</string>
                    <key>CFBundleTypeExtensions</key>
                    <array>
                        <string>step</string>
                        <string>stp</string>
                    </array>
                </dict>
            </array>
        </dict></plist>"#;
        let cad_bundle = make_bundle(&sys_apps, "CAD Studio.app", cad_xml);

        // Binary plist using LSItemContentTypes (UTI -> .blend) and custom URL scheme.
        let blender_bin = plist::write_binary(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("Blender".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.blenderfoundation.blender".into()),
            ),
            (
                "CFBundleDocumentTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([
                    ("CFBundleTypeRole".into(), Value::String("Editor".into())),
                    ("LSHandlerRank".into(), Value::String("Owner".into())),
                    (
                        "LSItemContentTypes".into(),
                        Value::Array(vec![Value::String(
                            "org.blenderfoundation.blender-file".into(),
                        )]),
                    ),
                ]))]),
            ),
        ])));
        let blender_bundle = make_bundle(&sys_apps, "Blender.app", &blender_bin);

        // User-installed app with custom URL scheme `myapp://` and `mailto:`.
        let myapp_bin = plist::write_binary(&Value::Dictionary(BTreeMap::from([
            ("CFBundleDisplayName".into(), Value::String("My App".into())),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.myapp".into()),
            ),
            (
                "CFBundleURLTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([(
                    "CFBundleURLSchemes".into(),
                    Value::Array(vec![
                        Value::String("myapp".into()),
                        Value::String("mailto".into()),
                    ]),
                )]))]),
            ),
        ])));
        let myapp_bundle = make_bundle(&user_apps, "My App.app", &myapp_bin);

        (
            normalize_path(&prefix),
            cad_bundle,
            blender_bundle,
            myapp_bundle,
        )
    }

    #[test]
    fn resolves_url_schemes_from_xml_and_binary_plists() {
        let tmp = TempDir::new("url-schemes");
        let (prefix, cad_bundle, _, myapp_bundle) = make_fixture_prefix(&tmp);

        let plan = build_plan(&Options {
            prefix: prefix.clone(),
            app: None,
            dry_run: true,
            targets: vec![
                "fusion360://callback?code=abc123&state=xyz".to_string(),
                "myapp://open/project/42".to_string(),
                "mailto:user@example.com".to_string(),
            ],
        })
        .expect("resolve url schemes");

        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.groups[0].app.bundle_path, cad_bundle);
        assert_eq!(
            plan.groups[0].app.guest_bundle_path,
            "/Applications/CAD Studio.app"
        );
        assert_eq!(plan.groups[0].targets.len(), 1);
        assert_eq!(
            plan.groups[0].targets[0].kind,
            TargetKind::Url {
                scheme: "fusion360".to_string()
            }
        );
        assert_eq!(
            plan.groups[0].targets[0].delivery_url,
            "fusion360://callback?code=abc123&state=xyz"
        );
        assert_eq!(
            plan.groups[0].targets[0].launch_arg,
            "fusion360://callback?code=abc123&state=xyz"
        );

        // Both `myapp://` and `mailto:` resolve to `My App.app` and group together.
        assert_eq!(plan.groups[1].app.bundle_path, myapp_bundle);
        assert_eq!(plan.groups[1].targets.len(), 2);
        assert_eq!(
            plan.groups[1].targets[0].kind,
            TargetKind::Url {
                scheme: "myapp".to_string()
            }
        );
        assert_eq!(
            plan.groups[1].targets[1].kind,
            TargetKind::Url {
                scheme: "mailto".to_string()
            }
        );
    }

    #[test]
    fn resolves_file_extensions_and_maps_prefix_and_host_paths() {
        let tmp = TempDir::new("file-extensions");
        let (prefix, cad_bundle, blender_bundle, _) = make_fixture_prefix(&tmp);

        // 1. File inside the prefix root -> maps to `/Users/alice/...`.
        let inside_dir = prefix.join("root/Users/alice/Documents");
        std::fs::create_dir_all(&inside_dir).unwrap();
        let inside_step = inside_dir.join("My Part #1.step");
        std::fs::write(&inside_step, b"ISO-10303-21;").unwrap();

        // 2. File passed as a `file://` URL inside the prefix root -> decoded and mapped.
        let inside_blend = inside_dir.join("Scene 1.blend");
        std::fs::write(&inside_blend, b"BLENDER").unwrap();
        let blend_file_url = format!(
            "file://{}",
            corefoundation::url::encode_path(inside_blend.to_str().unwrap())
        );

        // 3. Second `.step` file outside the prefix -> maps via `/Volumes/Host/...`
        //    (or `/Users/<user>/...` if ROSEMARY_PREFIX_HOME=host) and groups with the first.
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside_step = outside_dir.join("bracket.STP");
        std::fs::write(&outside_step, b"ISO-10303-21;").unwrap();

        let plan = build_plan(&Options {
            prefix: prefix.clone(),
            app: None,
            dry_run: true,
            targets: vec![
                inside_step.to_string_lossy().into_owned(),
                blend_file_url,
                outside_step.to_string_lossy().into_owned(),
            ],
        })
        .expect("resolve files");

        assert_eq!(plan.groups.len(), 2);

        // CAD Studio group receives both STEP files in order.
        assert_eq!(plan.groups[0].app.bundle_path, cad_bundle);
        assert_eq!(plan.groups[0].targets.len(), 2);
        assert_eq!(
            plan.groups[0].targets[0].launch_arg,
            "/Users/alice/Documents/My Part #1.step"
        );
        assert_eq!(
            plan.groups[0].targets[0].delivery_url,
            "file:///Users/alice/Documents/My%20Part%20%231.step"
        );
        assert!(
            plan.groups[0].targets[1]
                .launch_arg
                .ends_with("/outside/bracket.STP")
        );
        assert!(
            plan.groups[0].targets[1]
                .delivery_url
                .starts_with("file:///")
        );

        // Blender group receives the decoded `file://` URL mapped to guest path.
        assert_eq!(plan.groups[1].app.bundle_path, blender_bundle);
        assert_eq!(plan.groups[1].targets.len(), 1);
        assert_eq!(
            plan.groups[1].targets[0].launch_arg,
            "/Users/alice/Documents/Scene 1.blend"
        );
        assert_eq!(
            plan.groups[1].targets[0].delivery_url,
            "file:///Users/alice/Documents/Scene%201.blend"
        );
    }

    #[test]
    fn explicit_app_override_by_bundle_id_name_and_path() {
        let tmp = TempDir::new("explicit-app");
        let (prefix, cad_bundle, blender_bundle, _) = make_fixture_prefix(&tmp);

        let extra_dir = tmp.path().join("external");
        std::fs::create_dir_all(&extra_dir).unwrap();
        let extra_plist = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("Extra App".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.extra".into()),
            ),
        ])));
        let extra_bundle = make_bundle(&extra_dir, "Extra App.app", &extra_plist);

        // Override by CFBundleIdentifier (case-insensitive).
        let by_id = build_plan(&Options {
            prefix: prefix.clone(),
            app: Some("COM.AUTODESK.FUSION360".to_string()),
            dry_run: true,
            targets: vec!["/tmp/anything.blend".to_string()],
        })
        .expect("override by bundle ID");
        assert_eq!(by_id.groups[0].app.bundle_path, cad_bundle);

        // Override by display name and `.app` filename.
        let by_name = build_plan(&Options {
            prefix: prefix.clone(),
            app: Some("cad studio".to_string()),
            dry_run: true,
            targets: vec![],
        })
        .expect("override by display name with zero targets");
        assert_eq!(by_name.groups[0].app.bundle_path, cad_bundle);
        assert!(by_name.groups[0].targets.is_empty());

        let by_app_filename = build_plan(&Options {
            prefix: prefix.clone(),
            app: Some("Blender.app".to_string()),
            dry_run: true,
            targets: vec!["myapp://ignored-handler".to_string()],
        })
        .expect("override by .app name");
        assert_eq!(by_app_filename.groups[0].app.bundle_path, blender_bundle);

        // Override by guest path inside prefix (`/Applications/Blender.app`).
        let by_guest_path = build_plan(&Options {
            prefix: prefix.clone(),
            app: Some("/Applications/Blender.app".to_string()),
            dry_run: true,
            targets: vec![],
        })
        .expect("override by guest bundle path");
        assert_eq!(by_guest_path.groups[0].app.bundle_path, blender_bundle);

        // Override by explicit out-of-prefix host path.
        let by_host_path = build_plan(&Options {
            prefix,
            app: Some(extra_bundle.to_string_lossy().into_owned()),
            dry_run: true,
            targets: vec!["fusion360://callback".to_string()],
        })
        .expect("override by host bundle path");
        assert_eq!(by_host_path.groups[0].app.bundle_path, extra_bundle);
    }

    #[test]
    fn handler_rank_and_background_tie_breaking() {
        let tmp = TempDir::new("tie-break");
        let prefix = tmp.path().join("prefix");
        let sys_apps = prefix.join("root/Applications");
        std::fs::create_dir_all(&sys_apps).unwrap();

        // Alternate Viewer claims `.step`, Owner Editor claims `.step` -> Owner wins.
        let alt = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("AAA Viewer".into()),
            ),
            (
                "CFBundleDocumentTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([
                    ("CFBundleTypeRole".into(), Value::String("Viewer".into())),
                    ("LSHandlerRank".into(), Value::String("Alternate".into())),
                    (
                        "CFBundleTypeExtensions".into(),
                        Value::Array(vec![Value::String("step".into())]),
                    ),
                ]))]),
            ),
        ])));
        make_bundle(&sys_apps, "AAA Viewer.app", &alt);

        let owner = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("ZZZ Editor".into()),
            ),
            (
                "CFBundleDocumentTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([
                    ("CFBundleTypeRole".into(), Value::String("Editor".into())),
                    ("LSHandlerRank".into(), Value::String("Owner".into())),
                    (
                        "CFBundleTypeExtensions".into(),
                        Value::Array(vec![Value::String("step".into())]),
                    ),
                ]))]),
            ),
        ])));
        let owner_bundle = make_bundle(&sys_apps, "ZZZ Editor.app", &owner);

        // Background-only helper is still found when it is the sole handler for a scheme.
        let bg_helper = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("ID Helper".into()),
            ),
            ("LSBackgroundOnly".into(), Value::Bool(true)),
            (
                "CFBundleURLTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([(
                    "CFBundleURLSchemes".into(),
                    Value::Array(vec![Value::String("adskidmgr".into())]),
                )]))]),
            ),
        ])));
        let bg_bundle = make_bundle(&sys_apps, "ID Helper.app", &bg_helper);

        let plan = build_plan(&Options {
            prefix: normalize_path(&prefix),
            app: None,
            dry_run: true,
            targets: vec![
                "/tmp/part.step".to_string(),
                "adskidmgr://login?token=1".to_string(),
            ],
        })
        .expect("resolve with rank and background helper");

        assert_eq!(plan.groups.len(), 2);
        assert_eq!(plan.groups[0].app.bundle_path, owner_bundle);
        assert_eq!(plan.groups[1].app.bundle_path, bg_bundle);
    }

    #[test]
    fn missing_handler_and_invalid_inputs_report_clear_errors() {
        let tmp = TempDir::new("errors");
        let (prefix, _, _, _) = make_fixture_prefix(&tmp);

        let err_scheme = build_plan(&Options {
            prefix: prefix.clone(),
            app: None,
            dry_run: true,
            targets: vec!["unregistered://open".to_string()],
        })
        .unwrap_err();
        assert!(err_scheme.contains("unregistered"));
        assert!(err_scheme.contains("-a APP"));

        let err_ext = build_plan(&Options {
            prefix: prefix.clone(),
            app: None,
            dry_run: true,
            targets: vec!["/tmp/file.unknownext".to_string()],
        })
        .unwrap_err();
        assert!(err_ext.contains(".unknownext"));

        let err_no_ext = build_plan(&Options {
            prefix: prefix.clone(),
            app: None,
            dry_run: true,
            targets: vec!["/tmp/README".to_string()],
        })
        .unwrap_err();
        assert!(err_no_ext.contains("without extension"));

        let err_app = build_plan(&Options {
            prefix: prefix.clone(),
            app: Some("com.example.missing".to_string()),
            dry_run: true,
            targets: vec!["fusion360://callback".to_string()],
        })
        .unwrap_err();
        assert!(err_app.contains("com.example.missing"));

        let err_path = build_plan(&Options {
            prefix: prefix.clone(),
            app: Some("/nonexistent/App.app".to_string()),
            dry_run: true,
            targets: vec![],
        })
        .unwrap_err();
        assert!(err_path.contains("not found"));

        let err_empty = build_plan(&Options {
            prefix,
            app: None,
            dry_run: true,
            targets: vec![],
        })
        .unwrap_err();
        assert!(err_empty.contains("no target or application"));
    }

    #[test]
    fn cli_dry_run_and_help_do_not_launch_or_touch_ipc() {
        let tmp = TempDir::new("dry-run-cli");
        let (prefix, _, _, _) = make_fixture_prefix(&tmp);

        assert_eq!(command(&[OsString::from("--help")]), ExitCode::SUCCESS);

        // Dry-run URL scheme resolution succeeds and leaves server dir untouched.
        assert_eq!(
            command(&[
                OsString::from("--prefix"),
                prefix.as_os_str().to_os_string(),
                OsString::from("--dry-run"),
                OsString::from("fusion360://callback?token=1"),
            ]),
            ExitCode::SUCCESS
        );
        let server_dir = server::location::directory_for(Some(&prefix));
        assert!(!server::location::socket_in(&server_dir).exists());

        // Dry-run with `-a` and zero targets (launcher click with `%U`) succeeds.
        assert_eq!(
            command(&[
                OsString::from("--prefix"),
                prefix.as_os_str().to_os_string(),
                OsString::from("-a"),
                OsString::from("com.autodesk.fusion360"),
                OsString::from("--dry-run"),
            ]),
            ExitCode::SUCCESS
        );

        // Missing handler exits with failure.
        assert_eq!(
            command(&[
                OsString::from("--prefix"),
                prefix.as_os_str().to_os_string(),
                OsString::from("--dry-run"),
                OsString::from("nope://open"),
            ]),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn deliver_open_in_sends_gurl_and_odoc_plist_to_appmailbox() {
        let tmp = TempDir::new("mailbox-ipc");
        let server_dir = tmp.path().join("srv");
        let apps_dir = server_dir.join("applications");
        std::fs::create_dir_all(&apps_dir).unwrap();

        let fake_pid = 424_242;
        let sock_path = apps_dir.join(fake_pid.to_string());
        let receiver = UnixDatagram::bind(&sock_path).expect("bind test mailbox");

        let urls = vec![
            "fusion360://callback?code=1".to_string(),
            "file:///Users/alice/My%20Part.step".to_string(),
        ];
        appkit::launch::deliver_open_in(&server_dir, fake_pid, &urls).expect("deliver open event");

        let mut buf = vec![0u8; darwin::appmailbox::MAX_MESSAGE];
        let n = receiver.recv(&mut buf).expect("recv datagram");
        let parsed = plist::parse(&buf[..n]).expect("valid plist");
        assert_eq!(parsed.get("event").and_then(Value::as_str), Some("open"));
        let received_urls: Vec<&str> = parsed
            .get("urls")
            .and_then(Value::as_array)
            .expect("urls array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(
            received_urls,
            vec![
                "fusion360://callback?code=1",
                "file:///Users/alice/My%20Part.step",
            ]
        );
    }
}
