use std::path::PathBuf;

use machish::error::Result;
use machish::namespace::{DylibRequest, DylibSource, FetchedDylib};
use prefix::layout::Prefix;

use crate::cxxlib::Flavor;

/// A [`DylibSource`] that answers system userland libraries out of the current
/// prefix — checking an optional `<prefix>/overlay/` directory ahead of
/// `<prefix>/root/` so Swift/OpenSwiftUI Mach-O overlays layer cleanly on top
/// of immutable MiniDarwin roots — and delegates everything else.
pub struct BaseLibraries<S> {
    inner: S,
    flavor: Flavor,
    /// Optional explicit prefix override (used by unit tests to avoid mutating
    /// process-global `ROSEMARY_PREFIX` state).
    prefix: Option<Prefix>,
}

impl<S> BaseLibraries<S> {
    pub fn new(inner: S, flavor: Flavor) -> Self {
        Self {
            inner,
            flavor,
            prefix: None,
        }
    }

    #[cfg(test)]
    fn with_prefix(inner: S, flavor: Flavor, prefix: Prefix) -> Self {
        Self {
            inner,
            flavor,
            prefix: Some(prefix),
        }
    }

    fn overlay_candidate(&self, install_name: &str) -> Option<PathBuf> {
        match &self.prefix {
            Some(prefix) => prefix::ns::overlay_path_in(prefix, install_name),
            None => prefix::ns::overlay_path(install_name),
        }
    }

    fn root_candidate(&self, install_name: &str) -> PathBuf {
        match &self.prefix {
            Some(prefix) => prefix.drive().join(install_name.trim_start_matches('/')),
            None => prefix::ns::host_path(install_name),
        }
    }

    fn try_load(&self, path: &std::path::Path) -> Option<FetchedDylib> {
        let bytes = machish::Bytes::map(path).ok()?;
        // A library for the other architecture is not an error of the guest's,
        // and the next source (root or provider) is still a better answer than
        // a failed link.
        if !self.flavor.can_load(&bytes) {
            return None;
        }
        Some(FetchedDylib {
            path: path.to_string_lossy().into_owned(),
            bytes,
            implied: Vec::new(),
        })
    }
}

fn trace_overlay_hit(install_name: &str, path: &std::path::Path) {
    let enabled = |var: &str| {
        std::env::var_os(var).is_some_and(|value| value != "0" && !value.is_empty())
    };
    if enabled("ROSEMARY_TRACE_PREFIX") || enabled("ROSEMARY_TRACE_VM") {
        eprintln!("prefix: overlay {install_name} -> {}", path.display());
    }
}

impl<S: DylibSource> DylibSource for BaseLibraries<S> {
    fn fetch(&mut self, request: &DylibRequest<'_>) -> Result<Option<FetchedDylib>> {
        if let Ok(lib) = self.inner.fetch(request)
            && lib.is_some()
        {
            return Ok(lib);
        }
        if let Some(overlay) = self.overlay_candidate(request.install_name)
            && let Some(fetched) = self.try_load(&overlay)
        {
            trace_overlay_hit(request.install_name, &overlay);
            return Ok(Some(fetched));
        }
        // When `ROSEMARY_MACOS_DSC` is active and provides this userspace
        // library, defer to `DscProvider` rather than loading a stale root copy.
        if crate::dsc::provides_for_flavor(request.install_name, self.flavor) {
            return Ok(None);
        }
        let root = self.root_candidate(request.install_name);
        if let Some(fetched) = self.try_load(&root) {
            return Ok(Some(fetched));
        }
        // Neither overlay nor base has it: the providers answer, and an import
        // nothing defines is named at link time like any other.
        self.inner.fetch(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EmptySource;

    impl DylibSource for EmptySource {
        fn fetch(&mut self, _request: &DylibRequest<'_>) -> Result<Option<FetchedDylib>> {
            Ok(None)
        }
    }

    /// Minimal valid 64-bit Mach-O dylib header with an optional payload marker
    /// so tests can prove which file (`overlay/` vs `root/`) was loaded.
    fn fake_dylib(flavor: Flavor, marker: &[u8]) -> Vec<u8> {
        let (cputype, cpusubtype): (u32, u32) = match flavor {
            Flavor::Arm => (0x0100_000C, 0),
            Flavor::Intel => (0x0100_0007, 3),
        };
        let mut bytes = Vec::with_capacity(32 + marker.len());
        bytes.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
        bytes.extend_from_slice(&cputype.to_le_bytes());
        bytes.extend_from_slice(&cpusubtype.to_le_bytes());
        bytes.extend_from_slice(&6u32.to_le_bytes()); // MH_DYLIB
        bytes.extend_from_slice(&0u32.to_le_bytes()); // ncmds
        bytes.extend_from_slice(&0u32.to_le_bytes()); // sizeofcmds
        bytes.extend_from_slice(&0u32.to_le_bytes()); // flags
        bytes.extend_from_slice(&0u32.to_le_bytes()); // reserved
        bytes.extend_from_slice(marker);
        bytes
    }

    fn request(install_name: &str) -> DylibRequest<'_> {
        DylibRequest {
            install_name,
            candidates: &[],
            kind: machish::image::DependencyKind::Load,
            loader_path: None,
        }
    }

    #[test]
    fn overlay_takes_precedence_over_root_and_falls_back_cleanly() {
        let scratch = std::env::temp_dir().join(format!(
            "rosemary-userland-overlay-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&scratch);
        let prefix = Prefix::at(&scratch);

        let install_name = "/usr/lib/swift/libOpenSwiftUI.dylib";
        let fallback_name = "/usr/lib/libBaseOnly.dylib";
        let wrong_arch_name = "/usr/lib/libWrongArchOverlay.dylib";

        let overlay_file = prefix.overlay().join("usr/lib/swift/libOpenSwiftUI.dylib");
        let root_file = prefix.drive().join("usr/lib/swift/libOpenSwiftUI.dylib");
        let root_only_file = prefix.drive().join("usr/lib/libBaseOnly.dylib");
        let wrong_overlay_file = prefix.overlay().join("usr/lib/libWrongArchOverlay.dylib");
        let right_root_file = prefix.drive().join("usr/lib/libWrongArchOverlay.dylib");

        std::fs::create_dir_all(overlay_file.parent().unwrap()).unwrap();
        std::fs::create_dir_all(root_file.parent().unwrap()).unwrap();
        std::fs::write(&overlay_file, fake_dylib(Flavor::Arm, b"OVERLAY")).unwrap();
        std::fs::write(&root_file, fake_dylib(Flavor::Arm, b"ROOT")).unwrap();
        std::fs::write(&root_only_file, fake_dylib(Flavor::Arm, b"BASEONLY")).unwrap();
        std::fs::write(&wrong_overlay_file, fake_dylib(Flavor::Intel, b"WRONGARCH")).unwrap();
        std::fs::write(&right_root_file, fake_dylib(Flavor::Arm, b"RIGHTROOT")).unwrap();

        let mut source = BaseLibraries::with_prefix(EmptySource, Flavor::Arm, prefix);

        // 1. Overlay wins over root when both exist and match architecture.
        let hit = source
            .fetch(&request(install_name))
            .expect("fetch succeeds")
            .expect("overlay dylib loaded");
        assert_eq!(hit.path, overlay_file.to_string_lossy());
        assert!(hit.bytes.ends_with(b"OVERLAY"));

        // 2. Falls back to root when overlay does not contain the library.
        let base = source
            .fetch(&request(fallback_name))
            .expect("fetch succeeds")
            .expect("root dylib loaded");
        assert_eq!(base.path, root_only_file.to_string_lossy());
        assert!(base.bytes.ends_with(b"BASEONLY"));

        // 3. Overlay file for the wrong architecture falls back to matching root.
        let fallback_arch = source
            .fetch(&request(wrong_arch_name))
            .expect("fetch succeeds")
            .expect("root dylib loaded after arch mismatch in overlay");
        assert_eq!(fallback_arch.path, right_root_file.to_string_lossy());
        assert!(fallback_arch.bytes.ends_with(b"RIGHTROOT"));

        // 4. Missing library returns None cleanly.
        assert!(
            source
                .fetch(&request("/usr/lib/libDoesNotExist.dylib"))
                .expect("fetch succeeds")
                .is_none()
        );

        let _ = std::fs::remove_dir_all(&scratch);
    }
}
