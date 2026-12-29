//! `rosemary prefix sync-apps`: sync macOS `.app` bundles into XDG desktop
//! entries and hicolor icons.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString, c_int, c_ulong};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use appkit::raster::Bitmap;
use clap::{ArgAction, Parser};
use foundation::plist::{self, Value};
use sha2::{Digest, Sha256};

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const ICNS_MAGIC: &[u8; 4] = b"icns";
const MAX_ICON_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_PNG_DIMENSION: u32 = 65_536;

const MANAGED_KEY: &str = "X-Rosemary-Managed";
const PREFIX_KEY: &str = "X-Rosemary-Prefix";
const BUNDLE_ID_KEY: &str = "X-Rosemary-BundleId";

/// Host/system URL schemes skipped by default when generating XDG
/// `x-scheme-handler/*` entries so macOS apps do not hijack the host's web
/// browser, mail client, or file manager.
const SYSTEM_URL_SCHEMES: &[&str] = &[
    "about",
    "admin",
    "afp",
    "blob",
    "callto",
    "chrome",
    "computer",
    "data",
    "dav",
    "davs",
    "file",
    "ftp",
    "ftps",
    "ghelp",
    "help",
    "http",
    "https",
    "info",
    "irc",
    "ircs",
    "javascript",
    "ldap",
    "ldaps",
    "magnet",
    "mailto",
    "man",
    "network",
    "news",
    "nfs",
    "nntp",
    "rdp",
    "recent",
    "sftp",
    "smb",
    "sms",
    "ssh",
    "tel",
    "trash",
    "urn",
    "view-source",
    "vnc",
    "webcal",
    "ws",
    "wss",
];

/// Overly broad UTIs that do not name a specific document format and must not
/// be emitted into Linux XDG `MimeType=` entries.
const GENERIC_UTIS: &[&str] = &[
    "com.apple.bundle",
    "com.apple.package",
    "public.3d-content",
    "public.archive",
    "public.audio",
    "public.audiovisual-content",
    "public.composite-content",
    "public.content",
    "public.data",
    "public.directory",
    "public.executable",
    "public.file-url",
    "public.folder",
    "public.image",
    "public.item",
    "public.movie",
    "public.symlink",
    "public.text",
    "public.unix-executable",
    "public.url",
    "public.volume",
];

/// Well-known Uniform Type Identifiers mapped to an unambiguous Freedesktop
/// MIME type and associated filename extensions.
const UTI_MIME_AND_EXTENSIONS: &[(&str, &str, &[&str])] = &[
    ("public.plain-text", "text/plain", &["txt"]),
    ("public.utf8-plain-text", "text/plain", &["txt"]),
    ("public.html", "text/html", &["html", "htm"]),
    ("public.xml", "application/xml", &["xml"]),
    ("public.json", "application/json", &["json"]),
    ("public.yaml", "application/yaml", &["yaml", "yml"]),
    ("public.rtf", "application/rtf", &["rtf"]),
    ("public.comma-separated-values-text", "text/csv", &["csv"]),
    (
        "net.daringfireball.markdown",
        "text/markdown",
        &["md", "markdown"],
    ),
    ("public.vcard", "text/vcard", &["vcf"]),
    ("com.adobe.pdf", "application/pdf", &["pdf"]),
    ("org.idpf.epub-container", "application/epub+zip", &["epub"]),
    ("public.png", "image/png", &["png"]),
    ("public.jpeg", "image/jpeg", &["jpg", "jpeg"]),
    ("com.compuserve.gif", "image/gif", &["gif"]),
    ("public.tiff", "image/tiff", &["tif", "tiff"]),
    ("com.microsoft.bmp", "image/bmp", &["bmp"]),
    ("public.svg-image", "image/svg+xml", &["svg"]),
    ("org.webmproject.webp", "image/webp", &["webp"]),
    (
        "com.adobe.photoshop-image",
        "image/vnd.adobe.photoshop",
        &["psd"],
    ),
    ("public.heic", "image/heif", &["heic"]),
    ("public.heif", "image/heif", &["heif"]),
    ("com.ilm.openexr-image", "image/x-exr", &["exr"]),
    ("public.mp3", "audio/mpeg", &["mp3"]),
    ("com.microsoft.waveform-audio", "audio/wav", &["wav"]),
    ("org.xiph.flac", "audio/flac", &["flac"]),
    ("org.xiph.ogg-vorbis", "audio/ogg", &["ogg"]),
    ("public.aiff-audio", "audio/x-aiff", &["aiff", "aif"]),
    ("public.mpeg-4-audio", "audio/mp4", &["m4a"]),
    ("public.midi-audio", "audio/midi", &["mid", "midi"]),
    ("public.mpeg-4", "video/mp4", &["mp4"]),
    ("com.apple.quicktime-movie", "video/quicktime", &["mov"]),
    ("org.matroska.mkv", "video/x-matroska", &["mkv"]),
    ("org.webmproject.webm", "video/webm", &["webm"]),
    ("public.avi", "video/x-msvideo", &["avi"]),
    ("public.zip-archive", "application/zip", &["zip"]),
    ("public.tar-archive", "application/x-tar", &["tar"]),
    ("org.gnu.gnu-tar-archive", "application/x-tar", &["tar"]),
    ("org.gnu.gnu-zip-archive", "application/gzip", &["gz"]),
    ("public.bzip2-archive", "application/x-bzip2", &["bz2"]),
    ("org.tukaani.xz-archive", "application/x-xz", &["xz"]),
    (
        "org.7-zip.7-zip-archive",
        "application/x-7z-compressed",
        &["7z"],
    ),
    (
        "org.blenderfoundation.blender-file",
        "application/x-blender",
        &["blend"],
    ),
    ("public.step", "model/step", &["step", "stp"]),
    ("com.autodesk.step", "model/step", &["step", "stp"]),
    ("public.iges", "model/iges", &["iges", "igs"]),
    ("com.autodesk.iges", "model/iges", &["iges", "igs"]),
    (
        "public.standard-tesselated-geometry-format",
        "model/stl",
        &["stl"],
    ),
    ("public.geometry-definition-format", "model/obj", &["obj"]),
    ("org.khronos.gltf", "model/gltf+json", &["gltf"]),
    ("org.khronos.glb", "model/gltf-binary", &["glb"]),
    ("com.microsoft.3mf", "model/3mf", &["3mf"]),
    ("public.3mf", "model/3mf", &["3mf"]),
    ("com.autodesk.dxf", "image/vnd.dxf", &["dxf"]),
    ("com.autodesk.dwg", "image/vnd.dwg", &["dwg"]),
    (
        "org.khronos.collada.digital-asset-exchange",
        "model/vnd.collada+xml",
        &["dae"],
    ),
];

/// Well-known filename extensions mapped to unambiguous Freedesktop MIME types.
/// Extensions not listed here fall back to `application/x-extension-<ext>`.
const EXTENSION_MIME_MAP: &[(&str, &str)] = &[
    // CAD & 3D
    ("blend", "application/x-blender"),
    ("step", "model/step"),
    ("stp", "model/step"),
    ("iges", "model/iges"),
    ("igs", "model/iges"),
    ("stl", "model/stl"),
    ("obj", "model/obj"),
    ("gltf", "model/gltf+json"),
    ("glb", "model/gltf-binary"),
    ("3mf", "model/3mf"),
    ("dxf", "image/vnd.dxf"),
    ("dwg", "image/vnd.dwg"),
    ("dae", "model/vnd.collada+xml"),
    // Images
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
    ("svg", "image/svg+xml"),
    ("tif", "image/tiff"),
    ("tiff", "image/tiff"),
    ("bmp", "image/bmp"),
    ("ico", "image/vnd.microsoft.icon"),
    ("psd", "image/vnd.adobe.photoshop"),
    ("heic", "image/heif"),
    ("heif", "image/heif"),
    ("exr", "image/x-exr"),
    ("tga", "image/x-tga"),
    // Documents & text
    ("pdf", "application/pdf"),
    ("txt", "text/plain"),
    ("md", "text/markdown"),
    ("markdown", "text/markdown"),
    ("html", "text/html"),
    ("htm", "text/html"),
    ("xml", "application/xml"),
    ("json", "application/json"),
    ("yaml", "application/yaml"),
    ("yml", "application/yaml"),
    ("csv", "text/csv"),
    ("rtf", "application/rtf"),
    ("vcf", "text/vcard"),
    ("epub", "application/epub+zip"),
    (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    (
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    (
        "pptx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ),
    ("odt", "application/vnd.oasis.opendocument.text"),
    ("ods", "application/vnd.oasis.opendocument.spreadsheet"),
    ("odp", "application/vnd.oasis.opendocument.presentation"),
    // Audio & video
    ("mp3", "audio/mpeg"),
    ("wav", "audio/wav"),
    ("flac", "audio/flac"),
    ("ogg", "audio/ogg"),
    ("m4a", "audio/mp4"),
    ("aac", "audio/aac"),
    ("aiff", "audio/x-aiff"),
    ("aif", "audio/x-aiff"),
    ("mid", "audio/midi"),
    ("midi", "audio/midi"),
    ("mp4", "video/mp4"),
    ("mov", "video/quicktime"),
    ("mkv", "video/x-matroska"),
    ("webm", "video/webm"),
    ("avi", "video/x-msvideo"),
    // Archives
    ("zip", "application/zip"),
    ("tar", "application/x-tar"),
    ("gz", "application/gzip"),
    ("bz2", "application/x-bzip2"),
    ("xz", "application/x-xz"),
    ("7z", "application/x-7z-compressed"),
    ("rar", "application/vnd.rar"),
];

/// Embedded PNG chunk types in `.icns` containers, ordered from highest
/// resolution / preferred Retina representation downwards.
const ICNS_PNG_CHUNKS: &[[u8; 4]] = &[
    *b"ic10", // 1024x1024 (512x512@2x)
    *b"ic09", // 512x512
    *b"ic14", // 512x512 (256x256@2x)
    *b"ic08", // 256x256
    *b"ic13", // 256x256 (128x128@2x)
    *b"ic07", // 128x128
    *b"ic12", // 64x64 (32x32@2x)
    *b"ic11", // 32x32 (16x16@2x)
    // Lower-priority legacy PNG chunk types.
    *b"icp6", // 64x64
    *b"icp5", // 32x32
    *b"icp4", // 16x16
];

const LS_CATEGORY_MAP: &[(&str, &[&str])] = &[
    ("public.app-category.business", &["Office"]),
    ("public.app-category.developer-tools", &["Development"]),
    ("public.app-category.education", &["Education"]),
    ("public.app-category.entertainment", &["AudioVideo"]),
    ("public.app-category.finance", &["Office", "Finance"]),
    ("public.app-category.games", &["Game"]),
    ("public.app-category.graphics-design", &["Graphics"]),
    ("public.app-category.healthcare-fitness", &["Utility"]),
    ("public.app-category.lifestyle", &["Utility"]),
    ("public.app-category.medical", &["Utility"]),
    ("public.app-category.music", &["AudioVideo", "Audio"]),
    ("public.app-category.news", &["Network", "News"]),
    (
        "public.app-category.photography",
        &["Graphics", "Photography"],
    ),
    ("public.app-category.productivity", &["Office"]),
    ("public.app-category.reference", &["Utility"]),
    ("public.app-category.social-networking", &["Network"]),
    ("public.app-category.sports", &["Utility"]),
    ("public.app-category.travel", &["Utility"]),
    ("public.app-category.utilities", &["Utility"]),
    ("public.app-category.video", &["AudioVideo", "Video"]),
    ("public.app-category.weather", &["Utility"]),
];

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[link(name = "z")]
unsafe extern "C" {
    fn compressBound(source_len: c_ulong) -> c_ulong;
    fn compress2(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
        level: c_int,
    ) -> c_int;
}

#[derive(Parser, Debug)]
#[command(
    name = "rosemary prefix sync-apps",
    about = "Sync macOS .app bundles in a Rosemary prefix into XDG desktop entries and icons"
)]
struct Cli {
    /// Prefix directory to scan (default: ROSEMARY_PREFIX or the default prefix)
    #[arg(long, value_name = "DIR")]
    prefix: Option<PathBuf>,

    /// Additional .app bundle path(s) to sync alongside the prefix
    #[arg(long = "app", value_name = "PATH", action = ArgAction::Append, num_args = 1..)]
    apps: Vec<PathBuf>,

    /// Override XDG applications directory (default: $XDG_DATA_HOME/applications)
    #[arg(long, value_name = "DIR")]
    applications_dir: Option<PathBuf>,

    /// Override XDG icons directory (default: $XDG_DATA_HOME/icons)
    #[arg(long, value_name = "DIR")]
    icons_dir: Option<PathBuf>,

    /// Rosemary executable path or command written into Exec= lines
    #[arg(long, value_name = "PATH")]
    rosemary_bin: Option<PathBuf>,

    /// Also emit x-scheme-handler/* entries for system URL schemes (http, https, file, mailto, ...)
    #[arg(long)]
    allow_system_schemes: bool,

    /// Print planned actions without writing or deleting any files
    #[arg(long)]
    dry_run: bool,

    /// Keep stale Rosemary-managed desktop entries instead of pruning them
    #[arg(long, conflicts_with = "remove")]
    no_prune: bool,

    /// Remove all Rosemary-managed desktop entries and icons for this prefix
    #[arg(long, conflicts_with = "no_prune")]
    remove: bool,
}

/// Resolved configuration for running a sync or removal pass.
#[derive(Debug, Clone)]
pub struct Options {
    pub prefix: PathBuf,
    pub extra_apps: Vec<PathBuf>,
    pub applications_dir: PathBuf,
    pub icons_dir: PathBuf,
    pub rosemary_bin: String,
    pub allow_system_schemes: bool,
    pub dry_run: bool,
    pub no_prune: bool,
    pub remove: bool,
    /// Only refresh desktop/icon caches when targeting real XDG directories.
    pub update_desktop_caches: bool,
}

/// Summary of actions taken (or planned under `--dry-run`).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub synced_desktops: usize,
    pub installed_icons: usize,
    pub pruned_desktops: usize,
    pub pruned_icons: usize,
    pub collisions: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SchemeClaim {
    pub scheme: String,
    pub role_priority: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExtensionClaim {
    pub extension: String,
    pub role_priority: u8,
    pub handler_rank: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct BundleAssociations {
    pub url_schemes: Vec<SchemeClaim>,
    pub extensions: Vec<ExtensionClaim>,
    pub mime_types: Vec<String>,
}

#[derive(Debug, Clone)]
struct DiscoveredApp {
    name: String,
    bundle_id: String,
    bundle_path: PathBuf,
    categories: Vec<&'static str>,
    mime_types: Vec<String>,
    no_display: bool,
    icon: Option<ExtractedIcon>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExtractedIcon {
    png_bytes: Vec<u8>,
    width: u32,
    height: u32,
}

/// Entry point for `rosemary prefix sync-apps ...`.
pub fn command(args: &[OsString]) -> ExitCode {
    let argv =
        std::iter::once(OsString::from("rosemary prefix sync-apps")).chain(args.iter().cloned());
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
            eprintln!("rosemary: prefix sync-apps: {err}");
            return ExitCode::FAILURE;
        }
    };

    match run(&options) {
        Ok(report) if report.collisions > 0 => ExitCode::FAILURE,
        Ok(_) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("rosemary: prefix sync-apps: {err}");
            ExitCode::FAILURE
        }
    }
}

fn resolve_options(cli: Cli) -> Result<Options, String> {
    let prefix = resolve_prefix_dir(cli.prefix)?;

    let xdg_data_home = std::env::var_os("XDG_DATA_HOME");
    let home = std::env::var_os("HOME");
    let custom_dirs = cli.applications_dir.is_some() || cli.icons_dir.is_some();

    let applications_dir = match cli.applications_dir {
        Some(dir) => normalize_path(&dir),
        None => default_xdg_dir(xdg_data_home.as_deref(), home.as_deref(), "applications")
            .ok_or("no $HOME or $XDG_DATA_HOME; pass --applications-dir DIR")?,
    };

    let icons_dir = match cli.icons_dir {
        Some(dir) => normalize_path(&dir),
        None => default_xdg_dir(xdg_data_home.as_deref(), home.as_deref(), "icons")
            .ok_or("no $HOME or $XDG_DATA_HOME; pass --icons-dir DIR")?,
    };

    let rosemary_bin = resolve_rosemary_bin(cli.rosemary_bin.as_deref())?;

    let extra_apps = cli.apps.iter().map(|p| normalize_path(p)).collect();

    Ok(Options {
        prefix,
        extra_apps,
        applications_dir,
        icons_dir,
        rosemary_bin,
        allow_system_schemes: cli.allow_system_schemes,
        dry_run: cli.dry_run,
        no_prune: cli.no_prune,
        remove: cli.remove,
        update_desktop_caches: !custom_dirs,
    })
}

/// Resolve `--prefix DIR`, `ROSEMARY_PREFIX`, or the default Rosemary prefix.
pub(crate) fn resolve_prefix_dir(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    let prefix_raw = match explicit {
        Some(dir) => dir,
        None => match prefix::layout::setting_from(std::env::var_os("ROSEMARY_PREFIX")) {
            prefix::layout::Setting::At(dir) => dir,
            prefix::layout::Setting::Off => crate::prefix_cli::default_prefix()
                .ok_or("no $HOME or $XDG_DATA_HOME; pass --prefix DIR to select a prefix")?,
        },
    };
    Ok(normalize_path(&prefix_raw))
}

fn default_xdg_dir(
    xdg_data_home: Option<&OsStr>,
    home: Option<&OsStr>,
    subdir: &str,
) -> Option<PathBuf> {
    if let Some(data) = xdg_data_home.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(data).join(subdir));
    }
    let home = home.filter(|v| !v.is_empty())?;
    Some(PathBuf::from(home).join(".local/share").join(subdir))
}

fn resolve_rosemary_bin(explicit: Option<&Path>) -> Result<String, String> {
    let raw = match explicit {
        Some(path) => {
            let text = path
                .to_str()
                .ok_or("--rosemary-bin path is not valid UTF-8")?;
            if text.is_empty() {
                return Err("--rosemary-bin cannot be empty".to_string());
            }
            if text.contains(std::path::MAIN_SEPARATOR) {
                let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
                abs.to_str()
                    .ok_or("--rosemary-bin path is not valid UTF-8")?
                    .to_string()
            } else {
                text.to_string()
            }
        }
        None => match darwin::exe::current() {
            Ok(exe) => exe
                .to_str()
                .map(str::to_owned)
                .unwrap_or_else(|| "rosemary".to_string()),
            Err(_) => "rosemary".to_string(),
        },
    };
    validate_desktop_value(&raw, "--rosemary-bin")?;
    Ok(raw)
}

pub(crate) fn normalize_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

fn path_to_utf8<'a>(path: &'a Path, label: &str) -> Result<&'a str, String> {
    let text = path
        .to_str()
        .ok_or_else(|| format!("{label} path is not valid UTF-8"))?;
    validate_desktop_value(text, label)?;
    Ok(text)
}

/// Run the sync or removal operation described by `options`.
pub fn run(options: &Options) -> Result<Report, String> {
    validate_desktop_value(&options.rosemary_bin, "rosemary-bin")?;
    let prefix_str = path_to_utf8(&options.prefix, "prefix")?;

    if options.remove {
        return run_remove(options, prefix_str);
    }

    if options.extra_apps.is_empty() && !options.prefix.is_dir() {
        return Err(format!(
            "prefix directory does not exist: {}",
            options.prefix.display()
        ));
    }

    let apps = discover_apps(
        &options.prefix,
        &options.extra_apps,
        options.allow_system_schemes,
    )?;
    let mut report = Report::default();
    let mut used_slugs = HashSet::new();
    let mut desired_desktops = HashSet::new();
    let mut desired_icons = HashSet::new();
    let mut uniconed_slugs = Vec::new();
    let mut changed_desktops = false;
    let mut changed_icons = false;

    for app in &apps {
        let mut slug = make_unique_slug(&app.name, &app.bundle_id, &mut used_slugs);
        let mut desktop_name = format!("rosemary-{slug}.desktop");
        let mut desktop_path = options.applications_dir.join(&desktop_name);

        // If another prefix already owns this slug, disambiguate with a stable
        // suffix derived from our prefix path rather than overwriting it.
        if let Some(existing_owner) = managed_desktop_prefix(&desktop_path)
            && existing_owner.as_deref() != Some(prefix_str)
        {
            let suffix = short_hash(prefix_str);
            slug = format!("{slug}-{suffix}");
            used_slugs.insert(slug.clone());
            desktop_name = format!("rosemary-{slug}.desktop");
            desktop_path = options.applications_dir.join(&desktop_name);
        }

        desired_desktops.insert(desktop_name.clone());

        if path_exists_no_follow(&desktop_path) && !is_rosemary_managed_desktop(&desktop_path) {
            eprintln!(
                "rosemary: prefix sync-apps: refusing to overwrite unmanaged desktop entry: {}",
                desktop_path.display()
            );
            report.collisions += 1;
            continue;
        }

        let mut icon_name = None;
        if let Some(icon) = &app.icon {
            let size = icon.width.max(icon.height);
            let name = format!("rosemary-{slug}");
            let icon_dest = options
                .icons_dir
                .join("hicolor")
                .join(format!("{size}x{size}"))
                .join("apps")
                .join(format!("{name}.png"));
            desired_icons.insert(icon_dest.clone());

            for stale_size in find_managed_icons(&options.icons_dir, &name) {
                if stale_size != icon_dest {
                    if options.dry_run {
                        println!("[dry-run] remove stale icon size: {}", stale_size.display());
                    } else if std::fs::remove_file(&stale_size).is_ok() {
                        changed_icons = true;
                    }
                }
            }

            if options.dry_run {
                println!(
                    "[dry-run] install icon ({}x{}): {}",
                    icon.width,
                    icon.height,
                    icon_dest.display()
                );
            } else {
                let unchanged = std::fs::read(&icon_dest)
                    .map(|existing| existing == icon.png_bytes)
                    .unwrap_or(false);
                if !unchanged {
                    atomic_write_bytes(&icon_dest, &icon.png_bytes)?;
                    changed_icons = true;
                }
                println!(
                    "installed icon ({}x{}): {}",
                    icon.width,
                    icon.height,
                    icon_dest.display()
                );
            }
            report.installed_icons += 1;
            icon_name = Some(name);
        } else {
            uniconed_slugs.push(format!("rosemary-{slug}"));
        }

        let bundle_path_str = path_to_utf8(&app.bundle_path, "app bundle")?;
        let desktop_text = render_desktop_entry(
            &app.name,
            &app.bundle_id,
            bundle_path_str,
            prefix_str,
            &options.rosemary_bin,
            icon_name.as_deref(),
            &app.categories,
            &app.mime_types,
            app.no_display,
        )?;

        if options.dry_run {
            println!("[dry-run] write desktop: {}", desktop_path.display());
        } else {
            let bytes = desktop_text.as_bytes();
            let unchanged = std::fs::read(&desktop_path)
                .map(|existing| existing == bytes)
                .unwrap_or(false);
            if !unchanged {
                atomic_write_bytes(&desktop_path, bytes)?;
                changed_desktops = true;
            }
            println!("synced desktop: {}", desktop_path.display());
        }
        report.synced_desktops += 1;
    }

    if !options.no_prune {
        let (pruned_d, pruned_i) = prune_managed_entries(
            &options.applications_dir,
            &options.icons_dir,
            prefix_str,
            &desired_desktops,
            &desired_icons,
            &uniconed_slugs,
            options.dry_run,
            "prune",
            "pruned",
        )?;
        report.pruned_desktops += pruned_d;
        report.pruned_icons += pruned_i;
        if pruned_d > 0 {
            changed_desktops = true;
        }
        if pruned_i > 0 {
            changed_icons = true;
        }
    }

    if !options.dry_run && options.update_desktop_caches {
        refresh_desktop_caches(
            &options.applications_dir,
            &options.icons_dir,
            changed_desktops,
            changed_icons,
        );
    }

    Ok(report)
}

fn run_remove(options: &Options, prefix_str: &str) -> Result<Report, String> {
    let empty_desktops = HashSet::new();
    let empty_icons = HashSet::new();
    let (removed_d, removed_i) = prune_managed_entries(
        &options.applications_dir,
        &options.icons_dir,
        prefix_str,
        &empty_desktops,
        &empty_icons,
        &[],
        options.dry_run,
        "remove",
        "removed",
    )?;
    if removed_d == 0 {
        println!("no Rosemary-managed desktop entries found for {prefix_str}");
    }
    if !options.dry_run && options.update_desktop_caches {
        refresh_desktop_caches(
            &options.applications_dir,
            &options.icons_dir,
            removed_d > 0,
            removed_i > 0,
        );
    }
    Ok(Report {
        pruned_desktops: removed_d,
        pruned_icons: removed_i,
        ..Report::default()
    })
}

fn prune_managed_entries(
    applications_dir: &Path,
    icons_dir: &Path,
    target_prefix: &str,
    keep_desktops: &HashSet<String>,
    keep_icons: &HashSet<PathBuf>,
    uniconed_icons: &[String],
    dry_run: bool,
    dry_verb: &str,
    done_verb: &str,
) -> Result<(usize, usize), String> {
    if !applications_dir.is_dir() {
        return Ok((0, 0));
    }

    let mut desktop_paths: Vec<PathBuf> = std::fs::read_dir(applications_dir)
        .map_err(|e| format!("{}: {e}", applications_dir.display()))?
        .flatten()
        .map(|entry| entry.path())
        .collect();
    desktop_paths.sort();

    // Determine which files will be pruned and which managed icons remain in
    // use by surviving desktop entries (including those from other prefixes).
    let mut to_remove: Vec<(PathBuf, Option<String>)> = Vec::new();
    let mut referenced_icons: HashSet<String> = HashSet::new();

    for path in desktop_paths {
        let Some(fields) = parse_rosemary_managed_desktop(&path) else {
            continue;
        };
        let file_name = path.file_name().and_then(OsStr::to_str).unwrap_or_default();
        let entry_prefix = fields.get(PREFIX_KEY).map(String::as_str);
        let matches_prefix = entry_prefix == Some(target_prefix);

        if matches_prefix && !keep_desktops.contains(file_name) {
            to_remove.push((path, fields.get("Icon").cloned()));
        } else if let Some(icon) = fields.get("Icon") {
            referenced_icons.insert(icon.clone());
        }
    }

    let mut pruned_desktops = 0;
    let mut pruned_icons = 0;
    let mut removed_icon_paths = HashSet::new();

    for (desktop_path, icon_name) in to_remove {
        if dry_run {
            println!("[dry-run] {dry_verb} desktop: {}", desktop_path.display());
        } else {
            std::fs::remove_file(&desktop_path)
                .map_err(|e| format!("failed to remove {}: {e}", desktop_path.display()))?;
            println!("{done_verb} desktop: {}", desktop_path.display());
        }
        pruned_desktops += 1;

        if let Some(icon_name) = icon_name
            && !referenced_icons.contains(&icon_name)
        {
            for icon_path in find_managed_icons(icons_dir, &icon_name) {
                if keep_icons.contains(&icon_path) || !removed_icon_paths.insert(icon_path.clone())
                {
                    continue;
                }
                if dry_run {
                    println!("[dry-run] {dry_verb} icon: {}", icon_path.display());
                } else {
                    std::fs::remove_file(&icon_path)
                        .map_err(|e| format!("failed to remove {}: {e}", icon_path.display()))?;
                    println!("{done_verb} icon: {}", icon_path.display());
                }
                pruned_icons += 1;
            }
        }
    }

    for icon_name in uniconed_icons {
        if referenced_icons.contains(icon_name) {
            continue;
        }
        for icon_path in find_managed_icons(icons_dir, icon_name) {
            if keep_icons.contains(&icon_path) || !removed_icon_paths.insert(icon_path.clone()) {
                continue;
            }
            if dry_run {
                println!("[dry-run] {dry_verb} icon: {}", icon_path.display());
            } else {
                std::fs::remove_file(&icon_path)
                    .map_err(|e| format!("failed to remove {}: {e}", icon_path.display()))?;
                println!("{done_verb} icon: {}", icon_path.display());
            }
            pruned_icons += 1;
        }
    }

    Ok((pruned_desktops, pruned_icons))
}

fn refresh_desktop_caches(
    applications_dir: &Path,
    icons_dir: &Path,
    changed_desktops: bool,
    changed_icons: bool,
) {
    if changed_desktops && applications_dir.is_dir() {
        let _ = Command::new("update-desktop-database")
            .arg("-q")
            .arg(applications_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let hicolor = icons_dir.join("hicolor");
    if changed_icons && hicolor.is_dir() {
        let _ = Command::new("gtk-update-icon-cache")
            .args(["-q", "-t", "-f"])
            .arg(&hicolor)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

pub(crate) fn collect_prefix_scan_dirs(prefix_dir: &Path) -> Vec<PathBuf> {
    let mut scan_roots = Vec::new();
    let mut seen_roots = HashSet::new();

    // A standard Rosemary prefix stores guest `/` under `<prefix>/root/`.
    // Also check direct `<prefix>/Applications` and `<prefix>/Users/*/Applications`
    // in case a root tree is passed directly.
    let drive = prefix::Prefix::at(prefix_dir).drive();
    for base in [drive.as_path(), prefix_dir] {
        push_scan_dir(&mut scan_roots, &mut seen_roots, base.join("Applications"));
        let users_dir = base.join("Users");
        if let Ok(entries) = std::fs::read_dir(&users_dir) {
            let mut user_dirs: Vec<PathBuf> = entries
                .flatten()
                .filter(|e| !is_hidden_name(&e.file_name()))
                .map(|e| e.path().join("Applications"))
                .collect();
            user_dirs.sort_by(|a, b| ascii_lower_path_cmp(a, b));
            for dir in user_dirs {
                push_scan_dir(&mut scan_roots, &mut seen_roots, dir);
            }
        }
    }
    scan_roots
}

fn discover_apps(
    prefix_dir: &Path,
    extra_apps: &[PathBuf],
    allow_system_schemes: bool,
) -> Result<Vec<DiscoveredApp>, String> {
    let scan_roots = collect_prefix_scan_dirs(prefix_dir);

    let mut apps = Vec::new();
    let mut seen_bundles = HashSet::new();
    let mut seen_bundle_ids = HashSet::new();

    for root in scan_roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut bundles: Vec<PathBuf> = entries
            .flatten()
            .filter(|e| !is_hidden_name(&e.file_name()))
            .map(|e| e.path())
            .filter(|p| has_app_extension(p) && p.is_dir())
            .collect();
        bundles.sort_by(|a, b| ascii_lower_path_cmp(a, b));

        for bundle_path in bundles {
            let canonical = normalize_path(&bundle_path);
            if !seen_bundles.insert(canonical.clone()) {
                continue;
            }
            match inspect_bundle(&canonical, false, allow_system_schemes) {
                Ok(Some(app)) => {
                    if !app.bundle_id.is_empty()
                        && !seen_bundle_ids.insert(app.bundle_id.to_ascii_lowercase())
                    {
                        continue;
                    }
                    apps.push(app);
                }
                Ok(None) => {}
                Err(err) => {
                    eprintln!(
                        "rosemary: prefix sync-apps: skipping {}: {err}",
                        bundle_path.display()
                    );
                }
            }
        }
    }

    for explicit_path in extra_apps {
        let canonical = normalize_path(explicit_path);
        if !canonical.is_dir() {
            return Err(format!(
                "--app path is not a directory: {}",
                explicit_path.display()
            ));
        }
        if !seen_bundles.insert(canonical.clone()) {
            continue;
        }
        let app = inspect_bundle(&canonical, true, allow_system_schemes)?.ok_or_else(|| {
            format!(
                "--app bundle has no usable display name: {}",
                explicit_path.display()
            )
        })?;
        if !app.bundle_id.is_empty() {
            seen_bundle_ids.insert(app.bundle_id.to_ascii_lowercase());
        }
        apps.push(app);
    }

    apps.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| {
                a.bundle_id
                    .to_ascii_lowercase()
                    .cmp(&b.bundle_id.to_ascii_lowercase())
            })
            .then_with(|| a.bundle_path.cmp(&b.bundle_path))
    });

    Ok(apps)
}

fn push_scan_dir(out: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>, dir: PathBuf) {
    if !dir.is_dir() {
        return;
    }
    let key = normalize_path(&dir);
    if seen.insert(key) {
        out.push(dir);
    }
}

pub(crate) fn is_hidden_name(name: &OsStr) -> bool {
    name.to_str().is_some_and(|s| s.starts_with('.'))
}

pub(crate) fn has_app_extension(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("app"))
}

pub(crate) fn ascii_lower_path_cmp(a: &Path, b: &Path) -> std::cmp::Ordering {
    let ka = a.to_string_lossy().to_ascii_lowercase();
    let kb = b.to_string_lossy().to_ascii_lowercase();
    ka.cmp(&kb).then_with(|| a.cmp(b))
}

fn inspect_bundle(
    bundle_path: &Path,
    explicit: bool,
    allow_system_schemes: bool,
) -> Result<Option<DiscoveredApp>, String> {
    let info_path = bundle_path.join("Contents/Info.plist");
    if !info_path.is_file() {
        if explicit {
            return Err(format!("missing {}", info_path.display()));
        }
        return Ok(None);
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

    let associations = extract_bundle_associations(&info, allow_system_schemes);
    let background_only = is_background_only(&info);
    let has_scheme_handler = associations
        .mime_types
        .iter()
        .any(|m| m.starts_with("x-scheme-handler/"));
    if !explicit && background_only && !has_scheme_handler {
        return Ok(None);
    }
    let no_display = !explicit && background_only;

    let folder_stem = bundle_stem(bundle_path);
    let display_name = resolve_display_name(
        plist_str(&info, "CFBundleDisplayName"),
        plist_str(&info, "CFBundleName"),
        folder_stem.as_deref(),
    );
    let Some(name) = display_name else {
        return Ok(None);
    };

    let bundle_id = plist_str(&info, "CFBundleIdentifier")
        .and_then(clean_plist_string)
        .unwrap_or_default();
    let ls_category = plist_str(&info, "LSApplicationCategoryType")
        .and_then(clean_plist_string)
        .unwrap_or_default();
    let categories = categories_from_ls_type(&ls_category);

    let icon = resolve_bundle_icon(bundle_path, &info, folder_stem.as_deref(), &name);

    Ok(Some(DiscoveredApp {
        name,
        bundle_id,
        bundle_path: bundle_path.to_path_buf(),
        categories,
        mime_types: associations.mime_types,
        no_display,
        icon,
    }))
}

pub(crate) fn plist_bool(info: &Value, key: &str) -> bool {
    match info.get(key) {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Integer(n)) => *n != 0,
        Some(Value::String(s)) => {
            matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        }
        _ => false,
    }
}

pub(crate) fn is_background_only(info: &Value) -> bool {
    plist_bool(info, "LSBackgroundOnly")
}

pub(crate) fn plist_str<'a>(info: &'a Value, key: &str) -> Option<&'a str> {
    info.get(key)?.as_str()
}

pub(crate) fn strip_app_suffix(text: &str) -> &str {
    if let Some((stem, ext)) = text.rsplit_once('.')
        && ext.eq_ignore_ascii_case("app")
    {
        return stem;
    }
    text
}

pub(crate) fn bundle_stem(bundle_path: &Path) -> Option<String> {
    let name = bundle_path.file_name()?.to_str()?;
    Some(strip_app_suffix(name).to_string())
}

/// Strip control characters, trim whitespace, and reject placeholder strings
/// such as `"undefined"` or `"null"`.
pub(crate) fn clean_plist_string(raw: &str) -> Option<String> {
    let cleaned: String = raw.chars().filter(|c| !c.is_control()).collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "undefined" | "null" | "(null)"
    ) {
        return None;
    }
    Some(trimmed.to_string())
}

/// Resolve an application display name using the macOS fallback chain:
/// `CFBundleDisplayName` -> `CFBundleName` -> `.app` bundle stem.
pub(crate) fn resolve_display_name(
    display_name: Option<&str>,
    bundle_name: Option<&str>,
    app_stem: Option<&str>,
) -> Option<String> {
    for candidate in [display_name, bundle_name, app_stem].into_iter().flatten() {
        let Some(clean) = clean_plist_string(candidate) else {
            continue;
        };
        if let Some(final_name) = clean_plist_string(strip_app_suffix(&clean)) {
            return Some(final_name);
        }
    }
    None
}

/// Validate and normalize a URL scheme name according to RFC 3986
/// (`ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )`, length >= 2).
pub(crate) fn normalize_url_scheme(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() < 2 {
        return None;
    }
    let mut bytes = trimmed.bytes();
    if !bytes.next()?.is_ascii_alphabetic() {
        return None;
    }
    if !bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Whether `scheme` (already lowercased) is a standard host/system scheme that
/// should not be hijacked by default on Linux desktops.
pub(crate) fn is_system_url_scheme(scheme: &str) -> bool {
    SYSTEM_URL_SCHEMES.contains(&scheme)
}

fn normalize_extension(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches('.');
    if trimmed.is_empty() || trimmed.contains('*') {
        return None;
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'_' | b'.'))
    {
        return None;
    }
    if trimmed.starts_with('.') || trimmed.ends_with('.') || trimmed.contains("..") {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

fn normalize_mime_type(raw: &str) -> Option<String> {
    let bare = raw.split(';').next()?.trim();
    let (kind, subtype) = bare.split_once('/')?;
    if kind.is_empty() || subtype.is_empty() || subtype.contains('/') {
        return None;
    }
    let valid_token = |part: &str| {
        part.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'.' | b'_'))
    };
    if !valid_token(kind) || !valid_token(subtype) {
        return None;
    }
    let lower = format!(
        "{}/{}",
        kind.to_ascii_lowercase(),
        subtype.to_ascii_lowercase()
    );
    if matches!(
        lower.as_str(),
        "application/octet-stream" | "inode/directory"
    ) || lower.starts_with("x-scheme-handler/")
    {
        return None;
    }
    Some(lower)
}

fn mime_for_extension(ext: &str) -> String {
    if let Some((_, mime)) = EXTENSION_MIME_MAP.iter().find(|(e, _)| *e == ext) {
        return (*mime).to_string();
    }
    if let Some(uti) =
        corefoundation::uti::identifier_for(corefoundation::uti::FILENAME_EXTENSION, ext)
        && !uti.starts_with(corefoundation::uti::DYNAMIC)
        && let Some(mime) = corefoundation::uti::tag_for(&uti, corefoundation::uti::MIME_TYPE)
        && let Some(clean) = normalize_mime_type(&mime)
    {
        return clean;
    }
    format!("application/x-extension-{ext}")
}

fn plist_string_list(value: &Value) -> Vec<&str> {
    match value {
        Value::String(s) => vec![s.as_str()],
        Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

fn role_priority(entry: &Value) -> u8 {
    match plist_str(entry, "CFBundleTypeRole")
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("none") => 0,
        Some("shell") => 1,
        Some("viewer") => 2,
        Some("editor") | None => 3,
        Some(_) => 2,
    }
}

fn handler_rank_priority(entry: &Value) -> u8 {
    match plist_str(entry, "LSHandlerRank")
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("none") => 0,
        Some("alternate") => 1,
        Some("default") | None => 2,
        Some("owner") => 3,
        Some(_) => 1,
    }
}

#[derive(Default)]
struct DeclaredUti {
    extensions: Vec<String>,
    mime_types: Vec<String>,
}

fn collect_declared_utis(info: &Value) -> HashMap<String, DeclaredUti> {
    let mut map: HashMap<String, DeclaredUti> = HashMap::new();
    for key in ["UTExportedTypeDeclarations", "UTImportedTypeDeclarations"] {
        let Some(decls) = info.get(key).and_then(Value::as_array) else {
            continue;
        };
        for decl in decls {
            let Some(id) = plist_str(decl, "UTTypeIdentifier")
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let Some(tags) = decl.get("UTTypeTagSpecification") else {
                continue;
            };
            let entry = map.entry(id.to_ascii_lowercase()).or_default();
            if let Some(exts) = tags.get("public.filename-extension") {
                for raw in plist_string_list(exts) {
                    if let Some(ext) = normalize_extension(raw)
                        && !entry.extensions.contains(&ext)
                    {
                        entry.extensions.push(ext);
                    }
                }
            }
            if let Some(mimes) = tags.get("public.mime-type") {
                for raw in plist_string_list(mimes) {
                    if let Some(mime) = normalize_mime_type(raw)
                        && !entry.mime_types.contains(&mime)
                    {
                        entry.mime_types.push(mime);
                    }
                }
            }
        }
    }
    map
}

fn record_extension(
    mime_set: &mut BTreeSet<String>,
    ext_map: &mut HashMap<String, (u8, u8)>,
    ext: String,
    role: u8,
    rank: u8,
) {
    mime_set.insert(mime_for_extension(&ext));
    ext_map
        .entry(ext)
        .and_modify(|(prev_role, prev_rank)| {
            *prev_role = (*prev_role).max(role);
            *prev_rank = (*prev_rank).max(rank);
        })
        .or_insert((role, rank));
}

/// Extract URL schemes, handled document extensions, and Freedesktop `MimeType=`
/// entries from an `Info.plist` dictionary.
pub(crate) fn extract_bundle_associations(
    info: &Value,
    allow_system_schemes: bool,
) -> BundleAssociations {
    let mut scheme_map: HashMap<String, u8> = HashMap::new();
    let mut ext_map: HashMap<String, (u8, u8)> = HashMap::new();
    let mut mime_set: BTreeSet<String> = BTreeSet::new();

    if let Some(url_types) = info.get("CFBundleURLTypes").and_then(Value::as_array) {
        for entry in url_types {
            let role = role_priority(entry);
            let Some(schemes) = entry.get("CFBundleURLSchemes") else {
                continue;
            };
            for raw in plist_string_list(schemes) {
                let Some(scheme) = normalize_url_scheme(raw) else {
                    continue;
                };
                scheme_map
                    .entry(scheme.clone())
                    .and_modify(|prev| *prev = (*prev).max(role))
                    .or_insert(role);
                if allow_system_schemes || !is_system_url_scheme(&scheme) {
                    mime_set.insert(format!("x-scheme-handler/{scheme}"));
                }
            }
        }
    }

    let declared_utis = collect_declared_utis(info);

    if let Some(doc_types) = info.get("CFBundleDocumentTypes").and_then(Value::as_array) {
        for entry in doc_types {
            let role = role_priority(entry);
            if role == 0 {
                // `CFBundleTypeRole = None` declares metadata only, not opening.
                continue;
            }
            let rank = handler_rank_priority(entry);

            if let Some(exts) = entry.get("CFBundleTypeExtensions") {
                for raw in plist_string_list(exts) {
                    if let Some(ext) = normalize_extension(raw) {
                        record_extension(&mut mime_set, &mut ext_map, ext, role, rank);
                    }
                }
            }

            if let Some(mimes) = entry.get("CFBundleTypeMIMETypes") {
                for raw in plist_string_list(mimes) {
                    if let Some(mime) = normalize_mime_type(raw) {
                        mime_set.insert(mime);
                    }
                }
            }

            if let Some(utis) = entry.get("LSItemContentTypes") {
                for raw_uti in plist_string_list(utis) {
                    let uti = raw_uti.trim().to_ascii_lowercase();
                    if uti.is_empty() || GENERIC_UTIS.contains(&uti.as_str()) {
                        continue;
                    }
                    if let Some(decl) = declared_utis.get(&uti) {
                        for mime in &decl.mime_types {
                            mime_set.insert(mime.clone());
                        }
                        for ext in &decl.extensions {
                            record_extension(&mut mime_set, &mut ext_map, ext.clone(), role, rank);
                        }
                    }
                    if let Some((_, mime, exts)) =
                        UTI_MIME_AND_EXTENSIONS.iter().find(|(id, _, _)| *id == uti)
                    {
                        mime_set.insert((*mime).to_string());
                        for ext in *exts {
                            record_extension(
                                &mut mime_set,
                                &mut ext_map,
                                (*ext).to_string(),
                                role,
                                rank,
                            );
                        }
                    } else {
                        if let Some(mime) =
                            corefoundation::uti::tag_for(&uti, corefoundation::uti::MIME_TYPE)
                            && let Some(clean) = normalize_mime_type(&mime)
                        {
                            mime_set.insert(clean);
                        }
                        if let Some(ext) = corefoundation::uti::tag_for(
                            &uti,
                            corefoundation::uti::FILENAME_EXTENSION,
                        ) && let Some(clean) = normalize_extension(&ext)
                        {
                            record_extension(&mut mime_set, &mut ext_map, clean, role, rank);
                        }
                    }
                }
            }
        }
    }

    let mut url_schemes: Vec<SchemeClaim> = scheme_map
        .into_iter()
        .map(|(scheme, role_priority)| SchemeClaim {
            scheme,
            role_priority,
        })
        .collect();
    url_schemes.sort_by(|a, b| a.scheme.cmp(&b.scheme));

    let mut extensions: Vec<ExtensionClaim> = ext_map
        .into_iter()
        .map(
            |(extension, (role_priority, handler_rank))| ExtensionClaim {
                extension,
                role_priority,
                handler_rank,
            },
        )
        .collect();
    extensions.sort_by(|a, b| a.extension.cmp(&b.extension));

    BundleAssociations {
        url_schemes,
        extensions,
        mime_types: mime_set.into_iter().collect(),
    }
}

fn categories_from_ls_type(ls_category: &str) -> Vec<&'static str> {
    let key = ls_category.trim().to_ascii_lowercase();
    if !key.is_empty() {
        if let Some((_, cats)) = LS_CATEGORY_MAP.iter().find(|(k, _)| *k == key) {
            return cats.to_vec();
        }
        if key.starts_with("public.app-category.") && key.ends_with("-games") {
            return vec!["Game"];
        }
    }
    vec!["Utility"]
}

fn resolve_bundle_icon(
    bundle_path: &Path,
    info: &Value,
    folder_stem: Option<&str>,
    display_name: &str,
) -> Option<ExtractedIcon> {
    let res_dir = bundle_path.join("Contents/Resources");
    if !res_dir.is_dir() {
        return None;
    }

    let mut raw_names = Vec::new();
    for key in ["CFBundleIconFile", "CFBundleIconName"] {
        if let Some(val) = plist_str(info, key).and_then(clean_plist_string) {
            raw_names.push(val);
        }
    }
    if let Some(primary) = info
        .get("CFBundleIcons")
        .and_then(|v| v.get("CFBundlePrimaryIcon"))
    {
        if let Some(name) = plist_str(primary, "CFBundleIconName").and_then(clean_plist_string) {
            raw_names.push(name);
        }
        if let Some(files) = primary.get("CFBundleIconFiles").and_then(Value::as_array) {
            for item in files {
                if let Some(name) = item.as_str().and_then(clean_plist_string) {
                    raw_names.push(name);
                }
            }
        }
    }

    let mut candidates = Vec::new();
    let mut seen_candidates = HashSet::new();
    let mut push_candidate = |name: String| {
        if is_safe_resource_filename(&name) && seen_candidates.insert(name.clone()) {
            candidates.push(name);
        }
    };

    for raw in raw_names {
        if !is_safe_resource_filename(&raw) {
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        if lower.ends_with(".icns") || lower.ends_with(".png") {
            push_candidate(raw);
        } else {
            push_candidate(format!("{raw}.icns"));
            push_candidate(format!("{raw}.png"));
            push_candidate(raw);
        }
    }

    push_candidate("AppIcon.icns".to_string());
    if let Some(stem) = folder_stem {
        push_candidate(format!("{stem}.icns"));
    }
    push_candidate(format!("{display_name}.icns"));

    // Build search directories: `Contents/Resources` first, then standard
    // localizations where older or localized bundles may keep their icon.
    let mut search_dirs = vec![res_dir.clone()];
    for sub in ["Base.lproj", "en.lproj", "English.lproj"] {
        let dir = res_dir.join(sub);
        if dir.is_dir() {
            search_dirs.push(dir);
        }
    }

    for cand in &candidates {
        for dir in &search_dirs {
            if let Some(path) = find_file_in_dir(dir, cand)
                && let Some(icon) = load_icon_from_path(&path)
            {
                return Some(icon);
            }
        }
    }

    // Last-resort fallback: largest `.icns` directly under `Contents/Resources`.
    let mut fallback_icns: Vec<(u64, PathBuf)> = std::fs::read_dir(&res_dir)
        .ok()?
        .flatten()
        .filter(|e| !is_hidden_name(&e.file_name()))
        .filter_map(|entry| {
            let path = entry.path();
            let is_icns = path
                .extension()
                .and_then(OsStr::to_str)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("icns"));
            if !is_icns || !path.is_file() {
                return None;
            }
            let size = std::fs::metadata(&path).ok()?.len();
            (size > 0 && size <= MAX_ICON_FILE_BYTES).then_some((size, path))
        })
        .collect();
    fallback_icns.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (_, path) in fallback_icns {
        if let Some(icon) = load_icon_from_path(&path) {
            return Some(icon);
        }
    }

    None
}

fn is_safe_resource_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.chars().any(char::is_control)
}

fn find_file_in_dir(dir: &Path, filename: &str) -> Option<PathBuf> {
    let exact = dir.join(filename);
    if exact.is_file() {
        return Some(exact);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.eq_ignore_ascii_case(filename))
        {
            let path = entry.path();
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn load_icon_from_path(path: &Path) -> Option<ExtractedIcon> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_ICON_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.starts_with(ICNS_MAGIC) {
        extract_icon_from_icns(&bytes)
    } else if bytes.starts_with(PNG_SIGNATURE) {
        let (width, height) = parse_png_dimensions(&bytes)?;
        Some(ExtractedIcon {
            png_bytes: bytes,
            width,
            height,
        })
    } else {
        None
    }
}

/// Validate a PNG signature and IHDR chunk and return `(width, height)`.
fn parse_png_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 24 || !data.starts_with(PNG_SIGNATURE) {
        return None;
    }
    let ihdr_len = u32::from_be_bytes(data[8..12].try_into().ok()?);
    if ihdr_len != 13 || &data[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(data[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(data[20..24].try_into().ok()?);
    if width == 0 || height == 0 || width > MAX_PNG_DIMENSION || height > MAX_PNG_DIMENSION {
        return None;
    }
    Some((width, height))
}

/// Extract the highest-resolution embedded PNG from `.icns` bytes according to
/// [`ICNS_PNG_CHUNKS`] priority, falling back to legacy RLE/ARGB decoding via
/// `appkit::raster::decode`.
fn extract_icon_from_icns(icns_bytes: &[u8]) -> Option<ExtractedIcon> {
    if let Some((png_bytes, width, height, _chunk)) = extract_png_chunk_from_icns(icns_bytes) {
        return Some(ExtractedIcon {
            png_bytes,
            width,
            height,
        });
    }
    let bitmap = appkit::raster::decode(icns_bytes)?;
    let png_bytes = encode_png(&bitmap)?;
    Some(ExtractedIcon {
        png_bytes,
        width: bitmap.width,
        height: bitmap.height,
    })
}

/// Extract the best embedded PNG chunk from raw `.icns` bytes without
/// re-encoding, returning `(png_bytes, width, height, chunk_type)`.
fn extract_png_chunk_from_icns(icns_bytes: &[u8]) -> Option<(Vec<u8>, u32, u32, [u8; 4])> {
    if icns_bytes.len() < 8 || &icns_bytes[..4] != ICNS_MAGIC {
        return None;
    }
    let declared_len = u32::from_be_bytes(icns_bytes[4..8].try_into().ok()?) as usize;
    if declared_len < 8 {
        return None;
    }
    let limit = declared_len.min(icns_bytes.len());

    let mut best_rank: Option<(u32, u32, Reverse<usize>)> = None;
    let mut best_result: Option<(Vec<u8>, u32, u32, [u8; 4])> = None;

    let mut offset = 8usize;
    while offset + 8 <= limit {
        let chunk_type: [u8; 4] = icns_bytes[offset..offset + 4].try_into().ok()?;
        let chunk_len =
            u32::from_be_bytes(icns_bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        if chunk_len < 8 {
            break;
        }
        let Some(end) = offset.checked_add(chunk_len) else {
            break;
        };
        if end > limit {
            break;
        }

        if let Some(priority) = ICNS_PNG_CHUNKS.iter().position(|c| *c == chunk_type) {
            let payload = &icns_bytes[offset + 8..end];
            if let Some((w, h)) = parse_png_dimensions(payload) {
                let rank = (w.max(h), w.min(h), Reverse(priority));
                if best_rank.is_none_or(|prev| rank > prev) {
                    best_rank = Some(rank);
                    best_result = Some((payload.to_vec(), w, h, chunk_type));
                }
            }
        }

        offset = end;
    }

    best_result
}

/// Encode an RGBA8 [`Bitmap`] into a valid PNG image with zlib-compressed IDAT
/// and IEEE CRC-32 chunk checksums.
fn encode_png(bitmap: &Bitmap) -> Option<Vec<u8>> {
    if bitmap.width == 0 || bitmap.height == 0 {
        return None;
    }
    let row_bytes = (bitmap.width as usize).checked_mul(4)?;
    let expected_pixels = row_bytes.checked_mul(bitmap.height as usize)?;
    if bitmap.pixels.len() != expected_pixels {
        return None;
    }

    let raw_len = (row_bytes + 1).checked_mul(bitmap.height as usize)?;
    let mut raw = Vec::with_capacity(raw_len);
    for row in bitmap.pixels.chunks_exact(row_bytes) {
        raw.push(0); // PNG filter type 0 (None)
        raw.extend_from_slice(row);
    }

    let compressed = zlib_compress(&raw)?;

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&bitmap.width.to_be_bytes());
    ihdr.extend_from_slice(&bitmap.height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, non-interlaced

    let mut out = Vec::with_capacity(PNG_SIGNATURE.len() + 25 + compressed.len() + 24);
    out.extend_from_slice(PNG_SIGNATURE);
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &compressed);
    write_png_chunk(&mut out, b"IEND", &[]);
    Some(out)
}

fn zlib_compress(input: &[u8]) -> Option<Vec<u8>> {
    const Z_OK: c_int = 0;
    const Z_DEFAULT_COMPRESSION: c_int = -1;

    let src_len = c_ulong::try_from(input.len()).ok()?;
    // SAFETY: `compressBound` takes a length and performs pure arithmetic.
    let bound = unsafe { compressBound(src_len) } as usize;
    let mut dest = vec![0u8; bound];
    let mut dest_len = bound as c_ulong;
    // SAFETY: `dest` has `dest_len` writable bytes and `input` has `src_len` readable bytes.
    let status = unsafe {
        compress2(
            dest.as_mut_ptr(),
            &mut dest_len,
            input.as_ptr(),
            src_len,
            Z_DEFAULT_COMPRESSION,
        )
    };
    if status != Z_OK {
        return None;
    }
    dest.truncate(dest_len as usize);
    Some(dest)
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = png_crc32(kind, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn png_crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in kind.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn validate_desktop_value(value: &str, field: &str) -> Result<(), String> {
    if value.chars().any(char::is_control) {
        return Err(format!(
            "field {field:?} contains disallowed control characters"
        ));
    }
    Ok(())
}

/// Escape a desktop entry `string` value according to the Freedesktop spec.
fn escape_desktop_string(value: &str) -> String {
    value.replace('\\', "\\\\")
}

/// Unescape a desktop entry `string` value according to the Freedesktop spec.
fn unescape_desktop_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('s') => out.push(' '),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn needs_exec_quoting(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '"' | '\''
                | '\\'
                | '>'
                | '<'
                | '~'
                | '|'
                | '&'
                | ';'
                | '$'
                | '*'
                | '?'
                | '#'
                | '('
                | ')'
                | '`'
                | '='
                | '['
                | ']'
                | '%'
        )
}

/// Quote a single argument for a Freedesktop Desktop Entry `Exec=` value.
///
/// Applies Exec-level quoting (`%%` for `%`, double quotes and `\"`, `` \` ``,
/// `\$`, `\\` inside quotes) followed by Desktop Entry `string`-level backslash
/// escaping (`\` -> `\\`), which GLib/Walker/desktop-file-validate unescape in
/// two passes.
fn xdg_quote_exec_arg(arg: &str) -> Result<String, String> {
    validate_desktop_value(arg, "Exec")?;
    let percent_escaped = arg.replace('%', "%%");
    let exec_token = if percent_escaped.is_empty() || arg.chars().any(needs_exec_quoting) {
        let mut inner = String::with_capacity(percent_escaped.len() + 4);
        for ch in percent_escaped.chars() {
            match ch {
                '\\' | '"' | '`' | '$' => {
                    inner.push('\\');
                    inner.push(ch);
                }
                _ => inner.push(ch),
            }
        }
        format!("\"{inner}\"")
    } else {
        percent_escaped
    };
    Ok(escape_desktop_string(&exec_token))
}

#[allow(clippy::too_many_arguments)]
fn render_desktop_entry(
    name: &str,
    bundle_id: &str,
    bundle_path: &str,
    prefix_path: &str,
    rosemary_bin: &str,
    icon_name: Option<&str>,
    categories: &[&str],
    mime_types: &[String],
    no_display: bool,
) -> Result<String, String> {
    validate_desktop_value(name, "Name")?;
    validate_desktop_value(bundle_id, "BundleId")?;
    validate_desktop_value(bundle_path, "bundle_path")?;
    validate_desktop_value(prefix_path, "prefix")?;
    validate_desktop_value(rosemary_bin, "rosemary_bin")?;

    let exec_cmd = format!(
        "{} open --prefix {} -a {} %U",
        xdg_quote_exec_arg(rosemary_bin)?,
        xdg_quote_exec_arg(prefix_path)?,
        xdg_quote_exec_arg(bundle_path)?,
    );

    let cats = if categories.is_empty() {
        "Utility;".to_string()
    } else {
        format!("{};", categories.join(";"))
    };

    let mut lines = vec![
        "[Desktop Entry]".to_string(),
        "Type=Application".to_string(),
        "Version=1.5".to_string(),
        format!("Name={}", escape_desktop_string(name)),
        format!(
            "Comment={}",
            escape_desktop_string(&format!("Run {name} via Rosemary"))
        ),
        format!("Exec={exec_cmd}"),
    ];
    if let Some(icon) = icon_name {
        validate_desktop_value(icon, "Icon")?;
        lines.push(format!("Icon={icon}"));
    }
    lines.push("Terminal=false".to_string());
    if no_display {
        lines.push("NoDisplay=true".to_string());
    }
    lines.push(format!("Categories={cats}"));
    if !mime_types.is_empty() {
        for mime in mime_types {
            validate_desktop_value(mime, "MimeType")?;
        }
        lines.push(format!("MimeType={};", mime_types.join(";")));
    }
    lines.push("StartupNotify=true".to_string());
    if !bundle_id.is_empty() {
        lines.push(format!(
            "StartupWMClass={}",
            escape_desktop_string(bundle_id)
        ));
    }
    lines.push(format!("{MANAGED_KEY}=true"));
    lines.push(format!(
        "{PREFIX_KEY}={}",
        escape_desktop_string(prefix_path)
    ));
    if !bundle_id.is_empty() {
        lines.push(format!(
            "{BUNDLE_ID_KEY}={}",
            escape_desktop_string(bundle_id)
        ));
    }

    let mut out = lines.join("\n");
    out.push('\n');
    Ok(out)
}

fn slugify(text: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = true;
    for ch in text.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            slug.push(lower);
            prev_dash = false;
        } else if !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    slug
}

fn short_hash(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut hex = String::with_capacity(8);
    for byte in &digest[..4] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn make_unique_slug(name: &str, bundle_id: &str, used_slugs: &mut HashSet<String>) -> String {
    let mut base = slugify(name);
    if base.is_empty() {
        base = slugify(bundle_id);
    }
    if base.is_empty() {
        base = format!("app-{}", short_hash(&format!("{name}\0{bundle_id}")));
    }

    let mut candidate = base.clone();
    if used_slugs.contains(&candidate) {
        let suffix = slugify(bundle_id);
        if !suffix.is_empty() && suffix != base {
            candidate = format!("{base}-{suffix}");
        }
        if used_slugs.contains(&candidate) {
            let mut counter = 2usize;
            loop {
                let numbered = format!("{base}-{counter}");
                if !used_slugs.contains(&numbered) {
                    candidate = numbered;
                    break;
                }
                counter += 1;
            }
        }
    }

    used_slugs.insert(candidate.clone());
    candidate
}

fn is_safe_icon_name(icon_name: &str) -> bool {
    let Some(rest) = icon_name.strip_prefix("rosemary-") else {
        return false;
    };
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn path_exists_no_follow(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

fn is_regular_non_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
}

fn parse_desktop_entry(path: &Path) -> HashMap<String, String> {
    let mut fields = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return fields;
    };
    let mut in_desktop_entry = false;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if line == "[Desktop Entry]" {
                in_desktop_entry = true;
                continue;
            }
            if in_desktop_entry {
                break;
            }
            continue;
        }
        if in_desktop_entry && let Some((key, val)) = line.split_once('=') {
            fields.insert(key.trim().to_string(), unescape_desktop_string(val.trim()));
        }
    }
    fields
}

fn parse_rosemary_managed_desktop(path: &Path) -> Option<HashMap<String, String>> {
    if path.extension() != Some(OsStr::new("desktop")) || !is_regular_non_symlink(path) {
        return None;
    }
    let fields = parse_desktop_entry(path);
    let managed = fields
        .get(MANAGED_KEY)
        .is_some_and(|v| v.eq_ignore_ascii_case("true"));
    managed.then_some(fields)
}

fn is_rosemary_managed_desktop(path: &Path) -> bool {
    parse_rosemary_managed_desktop(path).is_some()
}

/// If `path` is a Rosemary-managed `.desktop` file, return `Some(prefix)`.
fn managed_desktop_prefix(path: &Path) -> Option<Option<String>> {
    let fields = parse_rosemary_managed_desktop(path)?;
    Some(fields.get(PREFIX_KEY).cloned())
}

/// Find installed hicolor (or top-level) PNG files for a verified `rosemary-*`
/// icon name.
fn find_managed_icons(icons_dir: &Path, icon_name: &str) -> Vec<PathBuf> {
    if !is_safe_icon_name(icon_name) {
        return Vec::new();
    }
    let filename = format!("{icon_name}.png");
    let mut matches = BTreeSet::new();

    let hicolor = icons_dir.join("hicolor");
    if let Ok(size_dirs) = std::fs::read_dir(&hicolor) {
        for entry in size_dirs.flatten() {
            let candidate = entry.path().join("apps").join(&filename);
            if is_regular_non_symlink(&candidate) {
                matches.insert(candidate);
            }
        }
    }

    let direct = icons_dir.join(&filename);
    if is_regular_non_symlink(&direct) {
        matches.insert(direct);
    }

    matches.into_iter().collect()
}

fn atomic_write_bytes(dest: &Path, data: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;

    let parent = dest
        .parent()
        .ok_or_else(|| format!("destination has no parent directory: {}", dest.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;

    let file_name = dest
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("rosemary-tmp");
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));

    let write_result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(data)?;
        file.sync_all()?;
        std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o644))?;
        std::fs::rename(&tmp_path, dest)?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("failed to write {}: {err}", dest.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "rosemary-sync-apps-{label}-{}-{seq}",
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

    fn make_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut bitmap = Bitmap::new(width, height);
        for px in bitmap.pixels.as_chunks_mut::<4>().0 {
            *px = rgba;
        }
        encode_png(&bitmap).expect("valid png")
    }

    fn make_icns(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (kind, payload) in chunks {
            body.extend_from_slice(*kind);
            body.extend_from_slice(&(payload.len() as u32 + 8).to_be_bytes());
            body.extend_from_slice(payload);
        }
        let mut out = ICNS_MAGIC.to_vec();
        out.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn make_bundle(parent: &Path, bundle_dir_name: &str, plist_bytes: &[u8]) -> PathBuf {
        let app = parent.join(bundle_dir_name);
        std::fs::create_dir_all(app.join("Contents/Resources")).expect("create bundle");
        std::fs::write(app.join("Contents/Info.plist"), plist_bytes).expect("write Info.plist");
        app
    }

    fn base_options(prefix: &Path, apps_dir: &Path, icons_dir: &Path) -> Options {
        Options {
            prefix: normalize_path(prefix),
            extra_apps: Vec::new(),
            applications_dir: normalize_path(apps_dir),
            icons_dir: normalize_path(icons_dir),
            rosemary_bin: "/usr/local/bin/rosemary".to_string(),
            allow_system_schemes: false,
            dry_run: false,
            no_prune: false,
            remove: false,
            update_desktop_caches: false,
        }
    }

    #[test]
    fn xml_and_binary_plist_display_name_fallback_chain() {
        let tmp = TempDir::new("plist-names");
        let apps_root = tmp.path().join("root/Applications");
        std::fs::create_dir_all(&apps_root).unwrap();

        // 1. XML plist with CFBundleDisplayName (wins over CFBundleName and stem).
        let xml_display = br#"<?xml version="1.0" encoding="UTF-8"?>
        <plist version="1.0"><dict>
            <key>CFBundleDisplayName</key><string>  Pretty &amp; Name  </string>
            <key>CFBundleName</key><string>InternalName</string>
            <key>CFBundleIdentifier</key><string>org.example.pretty</string>
        </dict></plist>"#;
        make_bundle(&apps_root, "StemOne.app", xml_display);

        // 2. Binary plist with literal "undefined" CFBundleDisplayName -> falls back to CFBundleName.
        let bin_undefined = plist::write_binary(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("undefined".into()),
            ),
            (
                "CFBundleName".into(),
                Value::String("Binary\nApp\x07".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.binary".into()),
            ),
        ])));
        make_bundle(&apps_root, "StemTwo.app", &bin_undefined);

        // 3. Binary plist with empty/null names -> falls back to .app stem.
        let bin_stem = plist::write_binary(&Value::Dictionary(BTreeMap::from([
            ("CFBundleDisplayName".into(), Value::String("   ".into())),
            ("CFBundleName".into(), Value::String("(null)".into())),
            ("CFBundleIdentifier".into(), Value::String("null".into())),
        ])));
        make_bundle(&apps_root, "Fallback Stem.app", &bin_stem);

        // 4. Background-only helper is ignored during prefix scan.
        let bg = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            ("CFBundleDisplayName".into(), Value::String("Daemon".into())),
            ("LSBackgroundOnly".into(), Value::Bool(true)),
        ])));
        make_bundle(&apps_root, "Daemon.app", &bg);

        let discovered = discover_apps(tmp.path(), &[], false).expect("discover");
        let names: Vec<(&str, &str)> = discovered
            .iter()
            .map(|a| (a.name.as_str(), a.bundle_id.as_str()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("BinaryApp", "org.example.binary"),
                ("Fallback Stem", ""),
                ("Pretty & Name", "org.example.pretty"),
            ]
        );
    }

    #[test]
    fn icns_png_extraction_prefers_highest_resolution_and_priority_order() {
        let png_32 = make_png(32, 32, [1, 2, 3, 255]);
        let png_256 = make_png(256, 256, [4, 5, 6, 255]);
        let png_512_ic09 = make_png(512, 512, [7, 8, 9, 255]);
        let png_512_ic14 = make_png(512, 512, [10, 11, 12, 255]);
        let png_1024 = make_png(1024, 1024, [13, 14, 15, 255]);
        let fake_jp2 = b"\x00\x00\x00\x0cjP  not-a-png";

        // `ic10` (1024x1024) beats every smaller chunk.
        let icns_1024 = make_icns(&[
            (b"icp5", &png_32),
            (b"ic08", &png_256),
            (b"ic09", &png_512_ic09),
            (b"ic10", &png_1024),
        ]);
        let (bytes, w, h, chunk) = extract_png_chunk_from_icns(&icns_1024).expect("ic10");
        assert_eq!((w, h, &chunk), (1024, 1024, b"ic10"));
        assert_eq!(bytes, png_1024);

        // Tie at 512x512: `ic09` outranks `ic14`, and invalid JP2 `ic10` is skipped.
        let icns_tie = make_icns(&[
            (b"ic10", fake_jp2),
            (b"ic14", &png_512_ic14),
            (b"ic09", &png_512_ic09),
            (b"ic08", &png_256),
        ]);
        let (bytes, w, h, chunk) = extract_png_chunk_from_icns(&icns_tie).expect("ic09 tie-break");
        assert_eq!((w, h, &chunk), (512, 512, b"ic09"));
        assert_eq!(bytes, png_512_ic09);

        // Legacy `icp4` works when nothing higher exists.
        let png_16 = make_png(16, 16, [20, 30, 40, 255]);
        let icns_legacy_png = make_icns(&[(b"icp4", &png_16)]);
        let (_, w, h, chunk) = extract_png_chunk_from_icns(&icns_legacy_png).expect("icp4");
        assert_eq!((w, h, &chunk), (16, 16, b"icp4"));
    }

    #[test]
    fn icns_falls_back_to_legacy_rle_decode_and_encodes_valid_png() {
        // Classic 16x16 RLE (`is32` + `s8mk`): three color planes, each two runs of 128.
        let mut runs = Vec::new();
        for value in [0x11u8, 0x22, 0x33] {
            runs.extend_from_slice(&[128 + 125, value, 128 + 125, value]);
        }
        let mask = vec![0x88u8; 16 * 16];
        let icns = make_icns(&[(b"is32", &runs), (b"s8mk", &mask)]);

        assert!(extract_png_chunk_from_icns(&icns).is_none());
        let extracted = extract_icon_from_icns(&icns).expect("legacy RLE icon");
        assert_eq!((extracted.width, extracted.height), (16, 16));
        assert_eq!(parse_png_dimensions(&extracted.png_bytes), Some((16, 16)));

        let decoded = appkit::raster::decode(&extracted.png_bytes).expect("encoded PNG decodes");
        assert_eq!((decoded.width, decoded.height), (16, 16));
        assert!(
            decoded
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0x11, 0x22, 0x33, 0x88])
        );
    }

    #[test]
    fn exec_quoting_handles_spaces_and_special_characters() {
        assert_eq!(
            xdg_quote_exec_arg("/usr/bin/rosemary").unwrap(),
            "/usr/bin/rosemary"
        );
        assert_eq!(
            xdg_quote_exec_arg("/opt/My Apps/Cool App.app").unwrap(),
            "\"/opt/My Apps/Cool App.app\""
        );
        assert_eq!(
            xdg_quote_exec_arg("ROSEMARY_PREFIX=/tmp/my prefix").unwrap(),
            "\"ROSEMARY_PREFIX=/tmp/my prefix\""
        );
        // Special characters `$`, `"`, `%`, `` ` ``, `\`: Exec-quoted then
        // desktop-string-escaped (`\\`).
        assert_eq!(
            xdg_quote_exec_arg(r#"/tmp/My $App "100%" `x` \y.app"#).unwrap(),
            r#""/tmp/My \\$App \\"100%%\\" \\`x\\` \\\\y.app""#
        );
        assert!(xdg_quote_exec_arg("bad\narg").is_err());

        // Validate a rendered desktop file with special characters in Exec.
        let tmp = TempDir::new("exec-validate");
        let desktop = tmp.path().join("special.desktop");
        let rendered = render_desktop_entry(
            "Special App",
            "org.example.special",
            r#"/tmp/My $App "100%" `x` \y 'z'.app"#,
            "/tmp/my prefix $1",
            "/usr/bin/rosemary",
            Some("rosemary-special-app"),
            &["Utility"],
            &[],
            false,
        )
        .expect("render desktop");
        std::fs::write(&desktop, rendered).unwrap();
        if let Ok(status) = Command::new("desktop-file-validate").arg(&desktop).status() {
            assert!(
                status.success(),
                "desktop-file-validate failed for special Exec chars"
            );
        }
    }

    #[test]
    fn sync_writes_desktop_entries_icons_and_prunes_only_managed_prefix_entries() {
        let tmp = TempDir::new("sync-and-prune");
        let prefix_a = tmp.path().join("prefix-a");
        let prefix_b = tmp.path().join("prefix-b");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        // Unrelated user desktop file and icon that MUST NEVER be touched.
        let unmanaged_desktop = xdg_apps.join("native-editor.desktop");
        std::fs::write(
            &unmanaged_desktop,
            "[Desktop Entry]\nType=Application\nName=Native Editor\nExec=editor\nIcon=native-editor\n",
        )
        .unwrap();
        let unmanaged_icon = xdg_icons.join("hicolor/128x128/apps/native-editor.png");
        std::fs::create_dir_all(unmanaged_icon.parent().unwrap()).unwrap();
        std::fs::write(&unmanaged_icon, make_png(128, 128, [1, 1, 1, 255])).unwrap();

        // Prefix A: one system app under `root/Applications` and one user app under `root/Users/alice/Applications`.
        let a_sys = prefix_a.join("root/Applications");
        let a_user = prefix_a.join("root/Users/alice/Applications");
        std::fs::create_dir_all(&a_sys).unwrap();
        std::fs::create_dir_all(&a_user).unwrap();

        let plist_one = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("Sketch Studio".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.sketch".into()),
            ),
            ("CFBundleIconFile".into(), Value::String("AppIcon".into())),
            (
                "LSApplicationCategoryType".into(),
                Value::String("public.app-category.graphics-design".into()),
            ),
        ])));
        let bundle_one = make_bundle(&a_sys, "Sketch Studio.app", &plist_one);
        let icon_256 = make_png(256, 256, [200, 100, 50, 255]);
        std::fs::write(
            bundle_one.join("Contents/Resources/AppIcon.icns"),
            make_icns(&[(b"ic08", &icon_256)]),
        )
        .unwrap();

        let plist_two = plist::write_binary(&Value::Dictionary(BTreeMap::from([
            ("CFBundleName".into(), Value::String("Pixel Runner".into())),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.runner".into()),
            ),
            (
                "LSApplicationCategoryType".into(),
                Value::String("public.app-category.action-games".into()),
            ),
        ])));
        let bundle_two = make_bundle(&a_user, "Pixel Runner.app", &plist_two);
        let icon_64 = make_png(64, 64, [10, 200, 30, 255]);
        std::fs::write(
            bundle_two.join("Contents/Resources/Pixel Runner.icns"),
            make_icns(&[(b"ic12", &icon_64)]),
        )
        .unwrap();

        // Prefix B: separate app in another prefix to confirm prefix-scoped pruning.
        let b_sys = prefix_b.join("Applications");
        std::fs::create_dir_all(&b_sys).unwrap();
        let plist_b = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("Other Prefix App".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.other".into()),
            ),
        ])));
        make_bundle(&b_sys, "Other Prefix App.app", &plist_b);

        // Sync both prefixes.
        let opts_a = base_options(&prefix_a, &xdg_apps, &xdg_icons);
        let rep_a = run(&opts_a).expect("sync prefix A");
        assert_eq!(rep_a.synced_desktops, 2);
        assert_eq!(rep_a.installed_icons, 2);
        assert_eq!(rep_a.collisions, 0);

        let opts_b = base_options(&prefix_b, &xdg_apps, &xdg_icons);
        let rep_b = run(&opts_b).expect("sync prefix B");
        assert_eq!(rep_b.synced_desktops, 1);

        // Verify generated `.desktop` contents and icon placement.
        let sketch_desktop = xdg_apps.join("rosemary-sketch-studio.desktop");
        let sketch_text = std::fs::read_to_string(&sketch_desktop).unwrap();
        assert!(sketch_text.contains("Type=Application\n"));
        assert!(sketch_text.contains("Name=Sketch Studio\n"));
        assert!(sketch_text.contains("Icon=rosemary-sketch-studio\n"));
        assert!(sketch_text.contains("StartupWMClass=org.example.sketch\n"));
        assert!(sketch_text.contains("Categories=Graphics;\n"));
        assert!(sketch_text.contains("X-Rosemary-Managed=true\n"));
        assert!(sketch_text.contains(&format!("X-Rosemary-Prefix={}\n", opts_a.prefix.display())));
        assert!(sketch_text.contains("X-Rosemary-BundleId=org.example.sketch\n"));
        assert!(sketch_text.contains(&format!(
            "Exec=/usr/local/bin/rosemary open --prefix {} -a \"{}\" %U\n",
            opts_a.prefix.display(),
            normalize_path(&bundle_one).display()
        )));
        assert!(!sketch_text.contains("MimeType="));

        let sketch_icon = xdg_icons.join("hicolor/256x256/apps/rosemary-sketch-studio.png");
        assert_eq!(std::fs::read(&sketch_icon).unwrap(), icon_256);

        let runner_desktop = xdg_apps.join("rosemary-pixel-runner.desktop");
        let runner_text = std::fs::read_to_string(&runner_desktop).unwrap();
        assert!(runner_text.contains("Categories=Game;\n"));
        let runner_icon = xdg_icons.join("hicolor/64x64/apps/rosemary-pixel-runner.png");
        assert_eq!(std::fs::read(&runner_icon).unwrap(), icon_64);

        // Remove Pixel Runner from prefix A, sync with `--no-prune` -> entry stays.
        std::fs::remove_dir_all(&bundle_two).unwrap();
        let mut opts_a_noprune = opts_a.clone();
        opts_a_noprune.no_prune = true;
        let rep_np = run(&opts_a_noprune).expect("sync with no-prune");
        assert_eq!(rep_np.pruned_desktops, 0);
        assert!(runner_desktop.is_file());
        assert!(runner_icon.is_file());

        // Now sync prefix A normally -> Pixel Runner is pruned; Sketch, Prefix B, and unmanaged remain.
        let rep_prune = run(&opts_a).expect("sync with prune");
        assert_eq!(rep_prune.pruned_desktops, 1);
        assert_eq!(rep_prune.pruned_icons, 1);
        assert!(!runner_desktop.exists());
        assert!(!runner_icon.exists());
        assert!(sketch_desktop.is_file());
        assert!(sketch_icon.is_file());
        assert!(xdg_apps.join("rosemary-other-prefix-app.desktop").is_file());
        assert!(unmanaged_desktop.is_file());
        assert!(unmanaged_icon.is_file());
    }

    #[test]
    fn dry_run_and_remove_preserve_unmanaged_and_other_prefix_files() {
        let tmp = TempDir::new("dry-run-and-remove");
        let prefix = tmp.path().join("prefix");
        let extra_parent = tmp.path().join("extra");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(prefix.join("root/Applications")).unwrap();
        std::fs::create_dir_all(&extra_parent).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        let extra_plist = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("Extra Tool".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.extra".into()),
            ),
            ("CFBundleIconName".into(), Value::String("ToolIcon".into())),
        ])));
        let extra_app = make_bundle(&extra_parent, "Extra Tool.app", &extra_plist);
        std::fs::write(
            extra_app.join("Contents/Resources/ToolIcon.png"),
            make_png(128, 128, [40, 50, 60, 255]),
        )
        .unwrap();

        let mut opts = base_options(&prefix, &xdg_apps, &xdg_icons);
        opts.extra_apps.push(normalize_path(&extra_app));

        // `--dry-run` plans the sync without writing anything.
        let mut dry_opts = opts.clone();
        dry_opts.dry_run = true;
        let dry_rep = run(&dry_opts).expect("dry run sync");
        assert_eq!(dry_rep.synced_desktops, 1);
        assert_eq!(dry_rep.installed_icons, 1);
        assert!(!xdg_apps.join("rosemary-extra-tool.desktop").exists());
        assert!(
            !xdg_icons
                .join("hicolor/128x128/apps/rosemary-extra-tool.png")
                .exists()
        );

        // Real sync writes both files.
        let sync_rep = run(&opts).expect("real sync");
        assert_eq!(sync_rep.synced_desktops, 1);
        assert_eq!(sync_rep.installed_icons, 1);
        let desktop = xdg_apps.join("rosemary-extra-tool.desktop");
        let icon = xdg_icons.join("hicolor/128x128/apps/rosemary-extra-tool.png");
        assert!(desktop.is_file());
        assert!(icon.is_file());

        // Add an unmanaged desktop file alongside it.
        let user_desktop = xdg_apps.join("custom-user.desktop");
        std::fs::write(
            &user_desktop,
            "[Desktop Entry]\nType=Application\nName=User App\nExec=true\n",
        )
        .unwrap();

        // `--remove --dry-run` plans removal without deleting anything.
        let mut remove_dry = opts.clone();
        remove_dry.remove = true;
        remove_dry.dry_run = true;
        let rem_dry_rep = run(&remove_dry).expect("dry remove");
        assert_eq!(rem_dry_rep.pruned_desktops, 1);
        assert_eq!(rem_dry_rep.pruned_icons, 1);
        assert!(desktop.is_file());
        assert!(icon.is_file());

        // Real `--remove` deletes only the managed files for this prefix.
        let mut remove_opts = opts;
        remove_opts.remove = true;
        let rem_rep = run(&remove_opts).expect("real remove");
        assert_eq!(rem_rep.pruned_desktops, 1);
        assert_eq!(rem_rep.pruned_icons, 1);
        assert!(!desktop.exists());
        assert!(!icon.exists());
        assert!(user_desktop.is_file());
    }

    #[test]
    fn refuses_to_overwrite_unmanaged_desktop_collision() {
        let tmp = TempDir::new("collision");
        let prefix = tmp.path().join("prefix");
        let apps_root = prefix.join("root/Applications");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(&apps_root).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        let info = plist::write_xml(&Value::Dictionary(BTreeMap::from([(
            "CFBundleDisplayName".into(),
            Value::String("Calculator".into()),
        )])));
        make_bundle(&apps_root, "Calculator.app", &info);

        // Pre-existing unmanaged file at the exact target name.
        let unmanaged = xdg_apps.join("rosemary-calculator.desktop");
        let original = "[Desktop Entry]\nType=Application\nName=Handcrafted\nExec=calc\n";
        std::fs::write(&unmanaged, original).unwrap();

        let opts = base_options(&prefix, &xdg_apps, &xdg_icons);
        let rep = run(&opts).expect("collision reported without panic");
        assert_eq!(rep.collisions, 1);
        assert_eq!(rep.synced_desktops, 0);
        assert_eq!(std::fs::read_to_string(&unmanaged).unwrap(), original);
    }

    #[test]
    fn xdg_default_dir_prefers_xdg_data_home_over_home() {
        assert_eq!(
            default_xdg_dir(
                Some(OsStr::new("/custom/data")),
                Some(OsStr::new("/home/alice")),
                "applications"
            ),
            Some(PathBuf::from("/custom/data/applications"))
        );
        assert_eq!(
            default_xdg_dir(
                Some(OsStr::new("")),
                Some(OsStr::new("/home/alice")),
                "icons"
            ),
            Some(PathBuf::from("/home/alice/.local/share/icons"))
        );
        assert_eq!(default_xdg_dir(None, None, "applications"), None);
    }

    #[test]
    fn handles_unicode_names_and_case_insensitive_icon_lookup() {
        let tmp = TempDir::new("unicode-and-case");
        let apps_root = tmp.path().join("root/Applications");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(&apps_root).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        // Non-ASCII display name with no ASCII chars gets a deterministic hash slug.
        let jp_plist = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("日本語.app\n".into()),
            ),
            ("CFBundleIconFile".into(), Value::String("appicon".into())),
        ])));
        let jp_bundle = make_bundle(&apps_root, "日本語.app", &jp_plist);
        let png_128 = make_png(128, 128, [90, 80, 70, 255]);
        // Uppercase filename on case-sensitive Linux FS still matches "appicon".
        std::fs::write(
            jp_bundle.join("Contents/Resources/AppIcon.ICNS"),
            make_icns(&[(b"ic07", &png_128)]),
        )
        .unwrap();

        // Short UTF-8 name whose byte length is 5 (multi-byte char at offset 1) must not panic.
        assert_eq!(
            resolve_display_name(Some("ééa"), None, Some("Fallback")).as_deref(),
            Some("ééa")
        );

        let opts = base_options(tmp.path(), &xdg_apps, &xdg_icons);
        let rep = run(&opts).expect("sync unicode bundle");
        assert_eq!(rep.synced_desktops, 1);
        assert_eq!(rep.installed_icons, 1);

        let expected_slug = format!("app-{}", short_hash("日本語\0"));
        let desktop = xdg_apps.join(format!("rosemary-{expected_slug}.desktop"));
        let icon = xdg_icons.join(format!("hicolor/128x128/apps/rosemary-{expected_slug}.png"));
        assert!(desktop.is_file());
        assert!(icon.is_file());
        let text = std::fs::read_to_string(&desktop).unwrap();
        assert!(text.contains("Name=日本語\n"));
    }

    #[test]
    fn multi_prefix_same_app_disambiguates_and_removes_independently() {
        let tmp = TempDir::new("multi-prefix");
        let prefix_a = tmp.path().join("prefix-a");
        let prefix_b = tmp.path().join("prefix-b");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(prefix_a.join("root/Applications")).unwrap();
        std::fs::create_dir_all(prefix_b.join("root/Applications")).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        let plist_bytes = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            ("CFBundleDisplayName".into(), Value::String("Notes".into())),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.notes".into()),
            ),
        ])));
        let app_a = make_bundle(
            &prefix_a.join("root/Applications"),
            "Notes.app",
            &plist_bytes,
        );
        let app_b = make_bundle(
            &prefix_b.join("root/Applications"),
            "Notes.app",
            &plist_bytes,
        );
        std::fs::write(
            app_a.join("Contents/Resources/AppIcon.icns"),
            make_icns(&[(b"ic07", &make_png(128, 128, [1, 2, 3, 255]))]),
        )
        .unwrap();
        std::fs::write(
            app_b.join("Contents/Resources/AppIcon.icns"),
            make_icns(&[(b"ic07", &make_png(128, 128, [4, 5, 6, 255]))]),
        )
        .unwrap();

        let opts_a = base_options(&prefix_a, &xdg_apps, &xdg_icons);
        let opts_b = base_options(&prefix_b, &xdg_apps, &xdg_icons);
        run(&opts_a).expect("sync A");
        run(&opts_b).expect("sync B");

        let desktop_a = xdg_apps.join("rosemary-notes.desktop");
        let suffix_b = short_hash(&opts_b.prefix.to_string_lossy());
        let desktop_b = xdg_apps.join(format!("rosemary-notes-{suffix_b}.desktop"));
        assert!(desktop_a.is_file());
        assert!(desktop_b.is_file());

        // Removing Prefix A leaves Prefix B's desktop entry and icon intact.
        let mut remove_a = opts_a;
        remove_a.remove = true;
        let rem = run(&remove_a).expect("remove A");
        assert_eq!(rem.pruned_desktops, 1);
        assert_eq!(rem.pruned_icons, 1);
        assert!(!desktop_a.exists());
        assert!(desktop_b.is_file());
        assert!(
            xdg_icons
                .join(format!(
                    "hicolor/128x128/apps/rosemary-notes-{suffix_b}.png"
                ))
                .is_file()
        );
    }

    #[test]
    fn symlink_entries_are_never_overwritten_or_deleted() {
        let tmp = TempDir::new("symlinks");
        let prefix = tmp.path().join("prefix");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(prefix.join("root/Applications")).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        // A real file outside xdg_apps that claims to be Rosemary-managed,
        // pointed to by a symlink inside xdg_apps.
        let outside = tmp.path().join("outside.desktop");
        std::fs::write(
            &outside,
            format!(
                "[Desktop Entry]\nType=Application\nName=Outside\nExec=true\n\
                 {MANAGED_KEY}=true\n{PREFIX_KEY}={}\n",
                normalize_path(&prefix).display()
            ),
        )
        .unwrap();
        let symlink_desktop = xdg_apps.join("rosemary-stale.desktop");
        std::os::unix::fs::symlink(&outside, &symlink_desktop).unwrap();

        let opts = base_options(&prefix, &xdg_apps, &xdg_icons);
        let rep = run(&opts).expect("sync with symlink present");
        assert_eq!(rep.pruned_desktops, 0);
        assert!(path_exists_no_follow(&symlink_desktop));
        assert!(outside.is_file());
    }

    #[test]
    fn cli_command_parses_all_flags_end_to_end() {
        let tmp = TempDir::new("cli-e2e");
        let prefix = tmp.path().join("my prefix");
        let extra = tmp.path().join("extra dir");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(prefix.join("root/Applications")).unwrap();
        std::fs::create_dir_all(&extra).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        let app_plist = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("CLI Test App".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.cli".into()),
            ),
        ])));
        let app_bundle = make_bundle(&extra, "CLI $Test.app", &app_plist);
        std::fs::write(
            app_bundle.join("Contents/Resources/AppIcon.icns"),
            make_icns(&[(b"ic09", &make_png(512, 512, [12, 34, 56, 255]))]),
        )
        .unwrap();

        let args = |extra_flags: &[&str]| -> Vec<OsString> {
            let mut v = vec![
                OsString::from("--prefix"),
                prefix.as_os_str().to_os_string(),
                OsString::from("--applications-dir"),
                xdg_apps.as_os_str().to_os_string(),
                OsString::from("--icons-dir"),
                xdg_icons.as_os_str().to_os_string(),
                OsString::from("--rosemary-bin"),
                OsString::from("/usr/bin/rosemary"),
            ];
            for f in extra_flags {
                v.push(OsString::from(*f));
            }
            v
        };

        // `--help` succeeds without touching anything.
        assert_eq!(command(&[OsString::from("--help")]), ExitCode::SUCCESS);

        // Conflicting `--remove` and `--no-prune` returns failure.
        assert_eq!(
            command(&args(&["--remove", "--no-prune"])),
            ExitCode::FAILURE
        );

        // Sync explicit `--app`.
        let mut sync_args = args(&[]);
        sync_args.push(OsString::from("--app"));
        sync_args.push(app_bundle.as_os_str().to_os_string());
        assert_eq!(command(&sync_args), ExitCode::SUCCESS);

        let desktop = xdg_apps.join("rosemary-cli-test-app.desktop");
        let icon = xdg_icons.join("hicolor/512x512/apps/rosemary-cli-test-app.png");
        assert!(desktop.is_file());
        assert!(icon.is_file());

        // Validate generated `.desktop` with `desktop-file-validate` if installed.
        if let Ok(status) = Command::new("desktop-file-validate").arg(&desktop).status() {
            assert!(
                status.success(),
                "desktop-file-validate failed on {}",
                desktop.display()
            );
        }

        // `--remove` cleans up both files.
        assert_eq!(command(&args(&["--remove"])), ExitCode::SUCCESS);
        assert!(!desktop.exists());
        assert!(!icon.exists());
    }

    #[test]
    fn icon_upgrade_and_icon_removal_clean_up_stale_icon_files() {
        let tmp = TempDir::new("icon-lifecycle");
        let prefix = tmp.path().join("prefix");
        let apps_root = prefix.join("root/Applications");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(&apps_root).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        let plist_bytes = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            ("CFBundleDisplayName".into(), Value::String("Canvas".into())),
            (
                "CFBundleIdentifier".into(),
                Value::String("org.example.canvas".into()),
            ),
            ("CFBundleIconFile".into(), Value::String("AppIcon".into())),
        ])));
        let bundle = make_bundle(&apps_root, "Canvas.app", &plist_bytes);
        let icns_path = bundle.join("Contents/Resources/AppIcon.icns");
        let icon_128 = make_png(128, 128, [1, 2, 3, 255]);
        std::fs::write(&icns_path, make_icns(&[(b"ic07", &icon_128)])).unwrap();

        let opts = base_options(&prefix, &xdg_apps, &xdg_icons);
        run(&opts).expect("initial sync");
        let dst_128 = xdg_icons.join("hicolor/128x128/apps/rosemary-canvas.png");
        let dst_512 = xdg_icons.join("hicolor/512x512/apps/rosemary-canvas.png");
        assert!(dst_128.is_file());

        // Upgrade icon to 512x512 -> old 128x128 icon is removed.
        let icon_512 = make_png(512, 512, [4, 5, 6, 255]);
        std::fs::write(&icns_path, make_icns(&[(b"ic09", &icon_512)])).unwrap();
        run(&opts).expect("upgrade sync");
        assert!(!dst_128.exists());
        assert_eq!(std::fs::read(&dst_512).unwrap(), icon_512);

        // Remove icon from bundle -> desktop drops Icon= and stale 512x512 icon is pruned.
        std::fs::remove_file(&icns_path).unwrap();
        let rep = run(&opts).expect("icon removal sync");
        assert_eq!(rep.pruned_icons, 1);
        assert!(!dst_512.exists());
        let desktop_text =
            std::fs::read_to_string(xdg_apps.join("rosemary-canvas.desktop")).unwrap();
        assert!(!desktop_text.contains("\nIcon="));
    }

    #[test]
    fn url_schemes_and_document_types_xml_and_binary_filter_system_hijacks() {
        let tmp = TempDir::new("schemes-and-mimes");
        let prefix = tmp.path().join("prefix");
        let apps_root = prefix.join("root/Applications");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(&apps_root).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        // XML plist declaring custom schemes, hijackable system schemes, invalid schemes,
        // document extensions, UTIs, and a Role=None entry that must be ignored.
        let cad_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
        <plist version="1.0"><dict>
            <key>CFBundleDisplayName</key><string>CAD Studio</string>
            <key>CFBundleIdentifier</key><string>com.example.cadstudio</string>
            <key>CFBundleURLTypes</key>
            <array>
                <dict>
                    <key>CFBundleURLName</key><string>CAD Callbacks</string>
                    <key>CFBundleURLSchemes</key>
                    <array>
                        <string>Fusion360</string>
                        <string>adskidmgr</string>
                        <string>My-App+2.0</string>
                        <string>http</string>
                        <string>HTTPS</string>
                        <string>file</string>
                        <string>mailto</string>
                        <string>bad scheme!</string>
                        <string>a</string>
                        <string>123bad</string>
                        <string>foo;bar</string>
                    </array>
                </dict>
            </array>
            <key>CFBundleDocumentTypes</key>
            <array>
                <dict>
                    <key>CFBundleTypeName</key><string>CAD Models</string>
                    <key>CFBundleTypeRole</key><string>Editor</string>
                    <key>CFBundleTypeExtensions</key>
                    <array>
                        <string>step</string>
                        <string>.STP</string>
                        <string>f3d</string>
                        <string>*</string>
                    </array>
                </dict>
                <dict>
                    <key>CFBundleTypeName</key><string>Blender Scene</string>
                    <key>CFBundleTypeRole</key><string>Viewer</string>
                    <key>LSItemContentTypes</key>
                    <array>
                        <string>org.blenderfoundation.blender-file</string>
                        <string>public.data</string>
                    </array>
                </dict>
                <dict>
                    <key>CFBundleTypeName</key><string>Metadata Only</string>
                    <key>CFBundleTypeRole</key><string>None</string>
                    <key>CFBundleTypeExtensions</key>
                    <array>
                        <string>ignored</string>
                    </array>
                </dict>
            </array>
        </dict></plist>"#;
        let cad_bundle = make_bundle(&apps_root, "CAD Studio.app", cad_xml);

        // Binary plist with custom UTI declared via UTExportedTypeDeclarations.
        let bin_plist = plist::write_binary(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("ProjEdit".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("com.example.projedit".into()),
            ),
            (
                "CFBundleURLTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([(
                    "CFBundleURLSchemes".into(),
                    Value::Array(vec![
                        Value::String("myapp".into()),
                        Value::String("https".into()),
                    ]),
                )]))]),
            ),
            (
                "CFBundleDocumentTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([
                    ("CFBundleTypeRole".into(), Value::String("Editor".into())),
                    (
                        "LSItemContentTypes".into(),
                        Value::Array(vec![Value::String("com.example.customproj".into())]),
                    ),
                ]))]),
            ),
            (
                "UTExportedTypeDeclarations".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([
                    (
                        "UTTypeIdentifier".into(),
                        Value::String("com.example.customproj".into()),
                    ),
                    (
                        "UTTypeTagSpecification".into(),
                        Value::Dictionary(BTreeMap::from([
                            (
                                "public.filename-extension".into(),
                                Value::Array(vec![Value::String("cproj".into())]),
                            ),
                            (
                                "public.mime-type".into(),
                                Value::String("application/x-cproj".into()),
                            ),
                        ])),
                    ),
                ]))]),
            ),
        ])));
        make_bundle(&apps_root, "ProjEdit.app", &bin_plist);

        let opts = base_options(&prefix, &xdg_apps, &xdg_icons);
        let rep = run(&opts).expect("sync with schemes and mimes");
        assert_eq!(rep.synced_desktops, 2);

        let cad_desktop = xdg_apps.join("rosemary-cad-studio.desktop");
        let cad_text = std::fs::read_to_string(&cad_desktop).unwrap();
        assert!(cad_text.contains(&format!(
            "Exec=/usr/local/bin/rosemary open --prefix {} -a \"{}\" %U\n",
            opts.prefix.display(),
            normalize_path(&cad_bundle).display()
        )));
        assert!(cad_text.contains(
            "MimeType=application/x-blender;application/x-extension-f3d;model/step;\
             x-scheme-handler/adskidmgr;x-scheme-handler/fusion360;x-scheme-handler/my-app+2.0;\n"
        ));
        assert!(!cad_text.contains("x-scheme-handler/http"));
        assert!(!cad_text.contains("x-scheme-handler/https"));
        assert!(!cad_text.contains("x-scheme-handler/file"));
        assert!(!cad_text.contains("x-scheme-handler/mailto"));
        assert!(!cad_text.contains("ignored"));

        let proj_desktop = xdg_apps.join("rosemary-projedit.desktop");
        let proj_text = std::fs::read_to_string(&proj_desktop).unwrap();
        assert!(proj_text.contains(
            "MimeType=application/x-cproj;application/x-extension-cproj;x-scheme-handler/myapp;\n"
        ));
        assert!(!proj_text.contains("x-scheme-handler/https"));

        if let Ok(status) = Command::new("desktop-file-validate")
            .arg(&cad_desktop)
            .arg(&proj_desktop)
            .status()
        {
            assert!(status.success(), "desktop-file-validate failed");
        }

        // Explicitly opting into system schemes emits them cleanly.
        let mut opt_in = opts;
        opt_in.allow_system_schemes = true;
        run(&opt_in).expect("sync allowing system schemes");
        let cad_opt_in = std::fs::read_to_string(&cad_desktop).unwrap();
        assert!(cad_opt_in.contains("x-scheme-handler/http;"));
        assert!(cad_opt_in.contains("x-scheme-handler/https;"));
        assert!(cad_opt_in.contains("x-scheme-handler/file;"));
        assert!(cad_opt_in.contains("x-scheme-handler/mailto;"));
    }

    #[test]
    fn background_only_scheme_helper_emits_nodisplay_desktop() {
        let tmp = TempDir::new("bg-scheme-helper");
        let prefix = tmp.path().join("prefix");
        let apps_root = prefix.join("root/Applications");
        let xdg_apps = tmp.path().join("xdg/applications");
        let xdg_icons = tmp.path().join("xdg/icons");
        std::fs::create_dir_all(&apps_root).unwrap();
        std::fs::create_dir_all(&xdg_apps).unwrap();
        std::fs::create_dir_all(&xdg_icons).unwrap();

        // Background-only OAuth callback helper with a custom scheme -> synced with NoDisplay=true.
        let helper_plist = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            (
                "CFBundleDisplayName".into(),
                Value::String("Auth Helper".into()),
            ),
            (
                "CFBundleIdentifier".into(),
                Value::String("com.example.authhelper".into()),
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
        make_bundle(&apps_root, "Auth Helper.app", &helper_plist);

        // Background-only daemon with only a filtered system scheme -> still skipped.
        let daemon_plist = plist::write_xml(&Value::Dictionary(BTreeMap::from([
            ("CFBundleDisplayName".into(), Value::String("Daemon".into())),
            ("LSBackgroundOnly".into(), Value::Bool(true)),
            (
                "CFBundleURLTypes".into(),
                Value::Array(vec![Value::Dictionary(BTreeMap::from([(
                    "CFBundleURLSchemes".into(),
                    Value::Array(vec![Value::String("https".into())]),
                )]))]),
            ),
        ])));
        make_bundle(&apps_root, "Daemon.app", &daemon_plist);

        let opts = base_options(&prefix, &xdg_apps, &xdg_icons);
        let rep = run(&opts).expect("sync bg helper");
        assert_eq!(rep.synced_desktops, 1);

        let helper_desktop = xdg_apps.join("rosemary-auth-helper.desktop");
        let text = std::fs::read_to_string(&helper_desktop).unwrap();
        assert!(text.contains("NoDisplay=true\n"));
        assert!(text.contains("MimeType=x-scheme-handler/adskidmgr;\n"));
        assert!(!xdg_apps.join("rosemary-daemon.desktop").exists());

        if let Ok(status) = Command::new("desktop-file-validate")
            .arg(&helper_desktop)
            .status()
        {
            assert!(
                status.success(),
                "desktop-file-validate failed for bg helper"
            );
        }
    }
}
