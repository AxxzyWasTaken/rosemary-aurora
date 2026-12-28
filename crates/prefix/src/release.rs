//! Which macOS release a guest is told it runs on.
//!
//! One answer for the whole runtime: `kern.osrelease`, `Gestalt`,
//! `NSProcessInfo` and `SystemVersion.plist` are the same question, and a
//! program that compares them must never catch them disagreeing. It lives with
//! the prefix because the plist is a file in it.
//!
//! The defaults describe macOS 15.0. A program that branches on the OS version
//! needs a *specific* answer far more than it needs a true one, and the
//! environment is where that belongs rather than a rebuild.

use std::sync::OnceLock;

/// The guest path of the file that states the release.
pub const SYSTEM_VERSION_PLIST: &str = "/System/Library/CoreServices/SystemVersion.plist";

/// The Darwin kernel release, `kern.osrelease`.
///
/// Read once: everything below is derived from it, and must keep agreeing if
/// the variable changes later. When `ROSEMARY_DARWIN_RELEASE` is unset and a
/// read-only macOS system root provides `SystemVersion.plist`, the Darwin
/// release is derived from that plist so `sysctl`, `NSProcessInfo` and
/// `SystemVersion.plist` agree.
pub fn darwin() -> &'static str {
    static RELEASE: OnceLock<String> = OnceLock::new();
    RELEASE.get_or_init(|| {
        if let Ok(value) = std::env::var("ROSEMARY_DARWIN_RELEASE") {
            return value;
        }
        if let Some((darwin, _)) = macos_sys_release() {
            return darwin.clone();
        }
        "24.0.0".to_string()
    })
}

/// The build, `kern.osversion` and the plist's `ProductBuildVersion`.
pub fn build() -> &'static str {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD.get_or_init(|| {
        if let Ok(value) = std::env::var("ROSEMARY_DARWIN_BUILD") {
            return value;
        }
        if let Some((_, build)) = macos_sys_release() {
            return build.clone();
        }
        "24A335".to_string()
    })
}

/// `(darwin_release, product_build_version)` parsed once from
/// `<macos_sys_root>/System/Library/CoreServices/SystemVersion.plist`, if
/// available.
fn macos_sys_release() -> Option<&'static (String, String)> {
    static PARSED: OnceLock<Option<(String, String)>> = OnceLock::new();
    PARSED
        .get_or_init(|| {
            let root = crate::macos_sys_root()?;
            let plist_path = root.join(SYSTEM_VERSION_PLIST.trim_start_matches('/'));
            let xml = std::fs::read_to_string(plist_path).ok()?;
            let (product_version, build) = parse_system_version_plist(&xml)?;
            let darwin = darwin_release_from_macos_version(&product_version)?;
            Some((darwin, build))
        })
        .as_ref()
}

/// Parse `(ProductVersion, ProductBuildVersion)` from an Apple XML
/// `SystemVersion.plist`.
pub(crate) fn parse_system_version_plist(xml: &str) -> Option<(String, String)> {
    let version = plist_string_value(xml, "ProductVersion")?;
    let build = plist_string_value(xml, "ProductBuildVersion")?;
    Some((version, build))
}

fn plist_string_value(xml: &str, key: &str) -> Option<String> {
    let needle = format!("<key>{key}</key>");
    let after_key = xml.split_once(&needle)?.1;
    let after_open = after_key.split_once("<string>")?.1;
    let value = after_open.split_once("</string>")?.0.trim();
    (!value.is_empty()).then(|| value.to_string())
}

/// Inverse of [`macos_version_of`]: convert a macOS `ProductVersion` string
/// (e.g. `"27.2"`, `"15.6"`, `"10.15.6"`) into its Darwin kernel release.
pub(crate) fn darwin_release_from_macos_version(product_version: &str) -> Option<String> {
    let mut parts = product_version.trim().split('.');
    let major: i32 = parts.next()?.parse().ok()?;
    let minor: i32 = parts.next().unwrap_or("0").parse().ok()?;
    let patch: i32 = parts.next().unwrap_or("0").parse().ok()?;
    match major {
        26.. => Some(format!("{}.{}.{}", major - 1, minor, patch)),
        11..=25 => Some(format!("{}.{}.{}", major + 9, minor, patch)),
        10 => Some(format!("{}.{}.0", minor + 4, patch)),
        _ => None,
    }
}

/// The first Darwin of macOS 11, the first major version after 10.x.
const DARWIN_BIG_SUR: i32 = 20;
/// The first Darwin of macOS 26, numbered for its year rather than in sequence.
const DARWIN_TAHOE: i32 = 25;

/// The macOS version [`darwin`] implies, as `(major, minor, patch)`.
///
/// Darwin 20 is macOS 11 and each is one apart up to Darwin 24 (macOS 15);
/// Darwin 25 is macOS 26, when macOS took the year's number. Before Darwin 20,
/// every Darwin was some 10.x.
pub fn macos_version() -> (i32, i32, i32) {
    static VERSION: OnceLock<(i32, i32, i32)> = OnceLock::new();
    *VERSION.get_or_init(|| macos_version_of(darwin()))
}

fn macos_version_of(release: &str) -> (i32, i32, i32) {
    let mut parts = release.split('.').map(|p| p.parse::<i32>().unwrap_or(0));
    let darwin = parts.next().unwrap_or(24);
    let minor = parts.next().unwrap_or(0);
    let patch = parts.next().unwrap_or(0);
    match darwin {
        DARWIN_TAHOE.. => (darwin + 1, minor, patch),
        DARWIN_BIG_SUR.. => (darwin - 9, minor, patch),
        _ => (10, darwin - 4, minor),
    }
}

/// `kern.osproductversion`, spelled as macOS does: no patch component when it
/// is 0.
pub fn product_version() -> String {
    let (major, minor, patch) = macos_version();
    match patch {
        0 => format!("{major}.{minor}"),
        _ => format!("{major}.{minor}.{patch}"),
    }
}

/// `ProductName`, which Big Sur changed along with the major version.
pub fn product_name() -> &'static str {
    match macos_version() {
        (major, _, _) if major >= 11 => "macOS",
        _ => "Mac OS X",
    }
}

/// The contents of [`SYSTEM_VERSION_PLIST`].
///
/// `BuildID`, `ProductCopyright` and `iOSSupportVersion` are left out rather
/// than invented: none of them follows from the release.
pub fn system_version_plist() -> String {
    let version = escape(&product_version());
    format!(
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" ",
            "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n",
            "<plist version=\"1.0\">\n",
            "<dict>\n",
            "\t<key>ProductBuildVersion</key>\n",
            "\t<string>{build}</string>\n",
            "\t<key>ProductName</key>\n",
            "\t<string>{name}</string>\n",
            "\t<key>ProductUserVisibleVersion</key>\n",
            "\t<string>{version}</string>\n",
            "\t<key>ProductVersion</key>\n",
            "\t<string>{version}</string>\n",
            "</dict>\n",
            "</plist>\n",
        ),
        build = escape(build()),
        name = product_name(),
        version = version,
    )
}

/// `text` as plist character data.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_release_and_the_macos_version_keep_agreeing() {
        let version = macos_version();
        let first = darwin();
        // SAFETY: no other test reads or writes this variable.
        unsafe { std::env::set_var("ROSEMARY_DARWIN_RELEASE", "99.0.0") };
        assert_eq!(darwin(), first);
        assert_eq!(macos_version(), version);
        unsafe { std::env::remove_var("ROSEMARY_DARWIN_RELEASE") };
    }

    #[test]
    fn darwin_releases_name_their_macos_versions() {
        assert_eq!(macos_version_of("19.6.0"), (10, 15, 6));
        assert_eq!(macos_version_of("20.1.0"), (11, 1, 0));
        assert_eq!(macos_version_of("24.6.0"), (15, 6, 0));
        assert_eq!(macos_version_of("25.0.0"), (26, 0, 0));
        assert_eq!(macos_version_of("25.2.0"), (26, 2, 0));
        assert_eq!(macos_version_of("26.2.0"), (27, 2, 0));
    }

    #[test]
    fn parses_real_macos_27_2_system_version_plist() {
        let xml = concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<plist version=\"1.0\">\n",
            "<dict>\n",
            "\t<key>ProductBuildVersion</key>\n",
            "\t<string>26B123</string>\n",
            "\t<key>ProductName</key>\n",
            "\t<string>macOS</string>\n",
            "\t<key>ProductVersion</key>\n",
            "\t<string>27.2</string>\n",
            "</dict>\n",
            "</plist>\n",
        );
        let (version, build) = parse_system_version_plist(xml).expect("valid plist");
        assert_eq!(version, "27.2");
        assert_eq!(build, "26B123");
        let darwin = darwin_release_from_macos_version(&version).expect("darwin release");
        assert_eq!(darwin, "26.2.0");
        assert_eq!(macos_version_of(&darwin), (27, 2, 0));
        assert_eq!(
            darwin_release_from_macos_version("15.6").as_deref(),
            Some("24.6.0")
        );
        assert_eq!(
            darwin_release_from_macos_version("10.15.6").as_deref(),
            Some("19.6.0")
        );
    }

    #[test]
    fn the_plist_states_the_advertised_version() {
        let plist = system_version_plist();
        let version = format!("<string>{}</string>", product_version());
        assert_eq!(plist.matches(&version).count(), 2);
        assert!(plist.contains(&format!("<string>{}</string>", build())));
    }
}
