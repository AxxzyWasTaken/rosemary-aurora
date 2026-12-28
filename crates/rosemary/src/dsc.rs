//! Opt-in macOS `dyld_shared_cache` runtime integration (`ROSEMARY_MACOS_DSC`).
//!
//! Completely inert unless `ROSEMARY_MACOS_DSC` is set to the path of a real
//! macOS `dyld_shared_cache_*` file (e.g. `dyld_shared_cache_arm64e`).
//!
//! When enabled:
//! - Maps the main cache and all subcaches once per process, strictly read-only
//!   and demand-paged at their native virtual addresses (`slide = 0`).
//! - Enforces an explicit **bottom-floor interpose boundary** so kernel, libc,
//!   pthread, malloc, dispatch, xpc, Metal, IOSurface, SkyLight, IOKit, audio,
//!   and security libraries ALWAYS stay routed to Rosemary's Rust shims.
//! - Uses the cache's Patch Info v4/v3 tables to redirect in-cache client and
//!   shared GOT references pointing at bottom-floor dylibs directly to
//!   Rosemary's shim addresses (rebasing each touched 16 KiB page via Slide
//!   Info v5 first).
//! - Serves userspace frameworks (`libobjc.A.dylib`, `CoreFoundation`,
//!   `Foundation`, `libswift*`, `AttributeGraph`, `RenderBox`, `SwiftUICore`,
//!   `SwiftUI`, `CoreText`, `Accelerate`, `ImageIO`, etc.) directly from the
//!   mapped DSC to guest binaries and `dlopen`/`dlsym`.
//! - Logs concise startup and patching diagnostics when `ROSEMARY_DSC_DIAG=1`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use machish::dsc::image::unversioned_framework_path;
use machish::dsc::{DscMapping, PatchApplyStats};
use machish::exports::ExportKind;
use machish::fixups::{LibraryRef, SymbolRef};
use machish::resolve::{Resolved, SymbolKind, SymbolProvider};
use machish::spec::constants as c;

use crate::cxxlib::Flavor;

/// Environment variable pointing at the main `dyld_shared_cache_*` file.
pub const DSC_PATH_ENV: &str = "ROSEMARY_MACOS_DSC";

/// Environment variable enabling startup and patching diagnostics.
pub const DSC_DIAG_ENV: &str = "ROSEMARY_DSC_DIAG";

/// Fast-path guard so `contains`/`locate` pay only one relaxed atomic load when
/// the DSC loader is not active.
static DSC_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Process-global lazily-loaded DSC runtime.
static RUNTIME: OnceLock<Option<DscRuntime>> = OnceLock::new();

/// Bottom-floor dylib install names that MUST stay interposed by Rosemary shims.
const BOTTOM_FLOOR_DYLIBS: &[&str] = &[
    "/usr/lib/libSystem.B.dylib",
    "/usr/lib/libSystem.dylib",
    "/usr/lib/dyld",
    "/usr/lib/libsharedcache.dylib",
];

/// Bottom-floor framework bundle names (`.framework`) whose hardware, GPU,
/// compositor, audio, kernel I/O, or security surface MUST stay routed to
/// Rosemary's shims rather than raw macOS DSC code.
const BOTTOM_FLOOR_FRAMEWORKS: &[&str] = &[
    "Metal.framework",
    "MetalKit.framework",
    "IOSurface.framework",
    "SkyLight.framework",
    "IOGPU.framework",
    "IOAccelerator.framework",
    "IOKit.framework",
    "CoreDisplay.framework",
    "OpenGL.framework",
    "OpenCL.framework",
    "CoreAudio.framework",
    "AudioToolbox.framework",
    "VideoToolbox.framework",
    "CoreVideo.framework",
    "CoreMedia.framework",
    "AVFoundation.framework",
    "GameController.framework",
    "Security.framework",
    "ForceFeedback.framework",
    "CoreMIDI.framework",
];

/// Summary of bottom-floor Patch Info redirection applied to the mapped DSC.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BottomFloorPatchSummary {
    pub images_scanned: usize,
    pub symbols_patched: usize,
    pub stats: PatchApplyStats,
}

/// Process-global `dyld_shared_cache` runtime state.
pub struct DscRuntime {
    mapping: DscMapping,
    /// Image indices whose writable segments have been Slide-v5-rebased and
    /// made visible to flat lookups.
    activated: Mutex<Vec<u32>>,
    /// One-shot bottom-floor Patch Info application result.
    bottom_floor_patched: OnceLock<BottomFloorPatchSummary>,
}

impl DscRuntime {
    /// Open `path` strictly read-only and index all subcaches & images.
    pub fn open(path: &str) -> machish::Result<Self> {
        let mapping = DscMapping::open(path)?;
        Ok(Self {
            mapping,
            activated: Mutex::new(Vec::new()),
            bottom_floor_patched: OnceLock::new(),
        })
    }

    pub fn mapping(&self) -> &DscMapping {
        &self.mapping
    }

    /// True if this cache's CPU type matches `cpu_type` (e.g. `CPU_TYPE_ARM64`
    /// for native arm64/arm64e guests).
    pub fn matches_cpu_type(&self, cpu_type: i32) -> bool {
        self.mapping.header().cache_cpu_type == cpu_type
    }

    /// True if `install_name` is a non-bottom-floor library present in the DSC.
    pub fn provides(&self, install_name: &str) -> bool {
        !is_bottom_floor(install_name) && self.mapping.index().find_index(install_name).is_some()
    }

    /// Ensure `image_index`'s writable segments (`__DATA`, `__AUTH`,
    /// `__DATA_CONST`, `__AUTH_CONST`, `__TPRO_CONST`) have had Slide Info v5
    /// rebasing applied (idempotent) and record it for flat lookups.
    pub fn activate_image(&self, image_index: u32) {
        if let Err(err) = self.mapping.rebase_image(image_index)
            && diag_enabled()
        {
            let name = self
                .mapping
                .index()
                .get(image_index)
                .map(|i| i.path.as_str())
                .unwrap_or("<unknown>");
            eprintln!("rosemary: dsc: rebase failed for {name}: {err}");
        }
        let mut active = self.activated.lock().unwrap_or_else(|e| e.into_inner());
        if !active.contains(&image_index) {
            active.push(image_index);
        }
    }

    /// Open a userspace DSC image for `dlopen`, returning its mapped Mach-O
    /// header VA as the handle. Returns `None` for bottom-floor libraries or
    /// paths not present in the cache.
    pub fn open_image(&self, path: &str) -> Option<u64> {
        if is_bottom_floor(path) {
            return None;
        }
        let (idx, img) = self.mapping.image(path)?;
        self.activate_image(idx);
        if diag_enabled() {
            eprintln!(
                "rosemary: dsc: dlopen {path} -> {} ({:#x})",
                img.path, img.load_address
            );
        }
        Some(img.load_address)
    }

    /// Resolve `mangled` (leading underscore included) in the DSC image whose
    /// Mach-O header sits at `handle`.
    ///
    /// Follows `LC_REEXPORT_DYLIB` and trie re-export edges across non-bottom-floor
    /// DSC images; halts and returns `None` if an edge enters a bottom-floor
    /// library so Rosemary's shims answer instead.
    pub fn lookup_in_handle(&self, handle: u64, mangled: &str) -> Option<u64> {
        let idx = self.mapping.index().find_by_load_address(handle)?;
        let img = self.mapping.index().get(idx)?;
        if is_bottom_floor(&img.path) {
            return None;
        }
        self.activate_image(idx);
        let sym = self
            .mapping
            .lookup_symbol(idx, mangled, &|p| !is_bottom_floor(p))
            .ok()
            .flatten()?;
        if sym.defining_image_index != idx {
            self.activate_image(sym.defining_image_index);
        }
        Some(sym.addr)
    }

    /// Resolve `mangled` in an image identified by `install_name`.
    pub fn resolve_in_image(&self, install_name: &str, mangled: &str) -> Option<Resolved> {
        if is_bottom_floor(install_name) {
            return None;
        }
        let idx = self.mapping.index().find_index(install_name)?;
        self.activate_image(idx);
        let sym = self
            .mapping
            .lookup_symbol(idx, mangled, &|p| !is_bottom_floor(p))
            .ok()
            .flatten()?;
        if sym.defining_image_index != idx {
            self.activate_image(sym.defining_image_index);
        }
        Some(Resolved {
            addr: sym.addr,
            kind: match sym.kind {
                ExportKind::ThreadLocal => SymbolKind::ThreadLocal,
                _ => SymbolKind::Function,
            },
            tag: 0,
        })
    }

    /// Flat lookup across already-activated userspace DSC images.
    pub fn resolve_flat(&self, mangled: &str) -> Option<Resolved> {
        let snapshot: Vec<u32> = self
            .activated
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for idx in snapshot {
            if let Ok(Some(sym)) =
                self.mapping
                    .lookup_symbol(idx, mangled, &|p| !is_bottom_floor(p))
            {
                if sym.defining_image_index != idx {
                    self.activate_image(sym.defining_image_index);
                }
                return Some(Resolved {
                    addr: sym.addr,
                    kind: match sym.kind {
                        ExportKind::ThreadLocal => SymbolKind::ThreadLocal,
                        _ => SymbolKind::Function,
                    },
                    tag: 0,
                });
            }
        }
        None
    }

    /// Apply Patch Info v4/v3 redirection once per process for every
    /// bottom-floor dylib/framework present in the DSC, pointing in-cache
    /// clients and shared GOT slots at Rosemary's Rust shims.
    pub fn patch_bottom_floor_once(
        &self,
        shim_providers: &[&dyn SymbolProvider],
    ) -> BottomFloorPatchSummary {
        *self.bottom_floor_patched.get_or_init(|| {
            let mut summary = BottomFloorPatchSummary::default();
            for (i, img) in self.mapping.index().images().iter().enumerate() {
                if !is_bottom_floor(&img.path) {
                    continue;
                }
                summary.images_scanned += 1;
                let img_idx = i as u32;
                let path = img.path.as_str();
                let res = self.mapping.apply_image_patches(img_idx, |sym_name| {
                    let two_level = SymbolRef {
                        name: sym_name,
                        library: LibraryRef::InstallName(path),
                        weak_import: true,
                    };
                    let flat = SymbolRef {
                        name: sym_name,
                        library: LibraryRef::Flat,
                        weak_import: true,
                    };
                    let resolved = machish::resolve::resolve_in(shim_providers, &two_level)
                        .or_else(|| machish::resolve::resolve_in(shim_providers, &flat))?;
                    if resolved.kind == SymbolKind::Absent || resolved.addr == 0 {
                        return None;
                    }
                    summary.symbols_patched += 1;
                    Some(resolved.addr)
                });
                match res {
                    Ok(stats) => summary.stats.add_assign(stats),
                    Err(err) if diag_enabled() => {
                        eprintln!("rosemary: dsc: patch info error for {path}: {err}");
                    }
                    Err(_) => {}
                }
            }
            if diag_enabled() {
                eprintln!(
                    "rosemary: dsc: bottom-floor Patch Info applied: {} images scanned, {} symbols matched, \
                     {} client slots + {} GOT slots patched ({} skipped)",
                    summary.images_scanned,
                    summary.symbols_patched,
                    summary.stats.client_sites_patched,
                    summary.stats.got_sites_patched,
                    summary.stats.skipped_unmapped,
                );
            }
            summary
        })
    }

    pub fn contains(&self, va: u64) -> bool {
        self.mapping.contains(va)
    }

    pub fn locate(&self, va: u64) -> Option<String> {
        self.mapping.locate(va)
    }
}

/// [`SymbolProvider`] serving non-bottom-floor userspace frameworks out of the
/// mapped macOS `dyld_shared_cache`.
#[derive(Copy, Clone)]
pub struct DscProvider {
    runtime: &'static DscRuntime,
}

impl DscProvider {
    /// Obtain a provider for `cpu_type` if `ROSEMARY_MACOS_DSC` is configured
    /// and matches `cpu_type`. Peeks the cache header before mapping subcaches
    /// so an `arm64e` cache is never mapped for an emulated `x86_64` guest.
    pub fn for_cpu_type(cpu_type: i32) -> Option<Self> {
        if !is_enabled() && RUNTIME.get().is_none() {
            return None;
        }
        if RUNTIME.get().is_none()
            && let Some(cache_cpu) = peek_configured_cpu_type()
            && cache_cpu != cpu_type
        {
            if diag_enabled() {
                eprintln!(
                    "rosemary: dsc: skipping DSC (cache cputype {cache_cpu:#x} != guest cputype {cpu_type:#x})"
                );
            }
            return None;
        }
        let rt = runtime()?;
        if !rt.matches_cpu_type(cpu_type) {
            if diag_enabled() {
                eprintln!(
                    "rosemary: dsc: skipping DSC (cache cputype {:#x} != guest cputype {:#x})",
                    rt.mapping.header().cache_cpu_type,
                    cpu_type
                );
            }
            return None;
        }
        Some(Self { runtime: rt })
    }

    pub fn runtime(&self) -> &'static DscRuntime {
        self.runtime
    }
}

impl SymbolProvider for DscProvider {
    fn provides(&self, install_name: &str) -> bool {
        self.runtime.provides(install_name)
    }

    fn stands_for(&self, install_name: &str) -> bool {
        self.runtime.provides(install_name)
    }

    fn resolve(&self, sym: &SymbolRef<'_>) -> Option<Resolved> {
        match sym.library {
            LibraryRef::InstallName(name) => self.runtime.resolve_in_image(name, sym.name),
            _ => self.runtime.resolve_flat(sym.name),
        }
    }
}

/// True if `ROSEMARY_MACOS_DSC` is set and non-empty.
pub fn is_enabled() -> bool {
    std::env::var_os(DSC_PATH_ENV).is_some_and(|v| !v.is_empty())
}

/// True if `ROSEMARY_DSC_DIAG` is set to a truthy value (`!= "0"` and non-empty).
pub fn diag_enabled() -> bool {
    std::env::var_os(DSC_DIAG_ENV).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Return the process-global [`DscRuntime`], loading and indexing the shared
/// cache on first call if `ROSEMARY_MACOS_DSC` is set.
pub fn runtime() -> Option<&'static DscRuntime> {
    if !is_enabled() && RUNTIME.get().is_none() {
        return None;
    }
    RUNTIME
        .get_or_init(|| {
            let path = std::env::var(DSC_PATH_ENV).ok()?;
            let path = path.trim();
            if path.is_empty() {
                return None;
            }
            match DscRuntime::open(path) {
                Ok(rt) => {
                    DSC_ACTIVE.store(true, Ordering::Release);
                    if diag_enabled() {
                        log_diagnostics(&rt);
                    }
                    Some(rt)
                }
                Err(err) => {
                    eprintln!("rosemary: dsc: failed to load {path}: {err}");
                    None
                }
            }
        })
        .as_ref()
}

fn log_diagnostics(rt: &DscRuntime) {
    let d = rt.mapping.diagnostics();
    let patch_desc = match d.patch_table_version {
        Some(v) => format!(
            "v{} (images={}, exports={}, clients={}, locs={}, got_clients={}, got_locs={})",
            v.as_u32(),
            d.patch_images_count,
            d.patch_exports_count,
            d.patch_clients_count,
            d.patch_locations_count,
            d.patch_got_clients_count,
            d.patch_got_locations_count,
        ),
        None => "none".to_string(),
    };
    eprintln!(
        "rosemary: dsc: loaded {} [{}] UUID={} macOS {}.{}.{} (NewFormatTLVs={})\n\
         rosemary: dsc:   region={:#x}..{:#x}, subcaches={}, segments={}, images={}\n\
         rosemary: dsc:   slide_v5: {} regions ({} pages), patch_info: {}",
        d.path.display(),
        d.magic,
        d.uuid,
        d.os_version.0,
        d.os_version.1,
        d.os_version.2,
        d.new_format_tlvs,
        d.shared_region_start,
        d.shared_region_start.wrapping_add(d.shared_region_size),
        d.subcache_count,
        d.mapped_segment_count,
        d.image_count,
        d.slide_v5_region_count,
        d.slide_v5_total_pages,
        patch_desc,
    );
}

/// True if `install_name` belongs to the bottom-floor interpose boundary and
/// MUST stay routed to Rosemary's Rust shims rather than raw DSC code.
pub fn is_bottom_floor(install_name: &str) -> bool {
    let normalized = install_name.trim();
    if normalized.starts_with("/usr/lib/system/") {
        return true;
    }
    if BOTTOM_FLOOR_DYLIBS.contains(&normalized) {
        return true;
    }
    let short = unversioned_framework_path(normalized);
    let candidate = short.as_deref().unwrap_or(normalized);
    for fw in BOTTOM_FLOOR_FRAMEWORKS {
        // Matches `.../Metal.framework/Metal` and nested `.../Frameworks/Metal.framework/...`
        if candidate.contains(&format!("/{fw}/")) || candidate.ends_with(&format!("/{fw}")) {
            return true;
        }
    }
    false
}

/// True if the loaded DSC provides `install_name` for `flavor` (used by
/// `userland::BaseLibraries` to avoid shadowing DSC frameworks with stale root
/// files when `ROSEMARY_MACOS_DSC` is active).
pub fn provides_for_flavor(install_name: &str, flavor: Flavor) -> bool {
    if !DSC_ACTIVE.load(Ordering::Acquire) && !is_enabled() {
        return false;
    }
    let cpu = match flavor {
        Flavor::Arm => c::CPU_TYPE_ARM64,
        Flavor::Intel => c::CPU_TYPE_X86_64,
    };
    runtime().is_some_and(|rt| rt.matches_cpu_type(cpu) && rt.provides(install_name))
}

/// Async-signal-safe fault handler for `PROT_NONE` Slide Info v5 DSC pages
/// (shared `__AUTH_GOT`, `__DATA_CONST`, `__AUTH`, `__DATA`, `__TPRO_CONST`).
///
/// Unprotects and rebases the exact faulting 16 KiB page on first touch so
/// stock macOS frameworks never read raw chained pointers and untouched pages
/// cost zero CoW RAM.
#[inline]
pub fn on_fault(signal: i32, info: *mut libc::siginfo_t) -> bool {
    if !DSC_ACTIVE.load(Ordering::Relaxed) || (signal != libc::SIGSEGV && signal != libc::SIGBUS) {
        return false;
    }
    // SAFETY: kernel-provided `siginfo_t` is live for the handler.
    let Some(info) = (unsafe { info.as_ref() }) else {
        return false;
    };
    let Some(rt) = RUNTIME.get().and_then(|o| o.as_ref()) else {
        return false;
    };
    // SAFETY: `si_addr` is defined for `SIGSEGV` and `SIGBUS`.
    let addr = unsafe { darwin::signal::fault_address(info) };
    rt.mapping().handle_fault(addr)
}

/// True if `va` lies inside a mapped DSC segment. Zero-cost when DSC is inactive.
#[inline]
pub fn contains(va: u64) -> bool {
    if !DSC_ACTIVE.load(Ordering::Relaxed) {
        return false;
    }
    RUNTIME
        .get()
        .and_then(|o| o.as_ref())
        .is_some_and(|rt| rt.contains(va))
}

/// Format `va` as `<dsc_image>+<offset>` if it lies in a mapped DSC segment.
pub fn locate(va: u64) -> Option<String> {
    if !DSC_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    RUNTIME.get()?.as_ref()?.locate(va)
}

/// Open a userspace DSC image for `dlopen` if the active execution engine's
/// CPU type matches the loaded DSC.
pub fn open_for_active_engine(path: &str) -> Option<u64> {
    let cpu = active_engine_cpu_type()?;
    let rt = runtime()?;
    if !rt.matches_cpu_type(cpu) {
        return None;
    }
    rt.open_image(path)
}

/// Look up `mangled` in `handle` if `handle` is a mapped DSC image header.
pub fn lookup_in_handle(handle: u64, mangled: &str) -> Option<u64> {
    if !DSC_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    RUNTIME
        .get()?
        .as_ref()?
        .lookup_in_handle(handle, mangled)
}

/// Flat lookup across activated DSC images (for `dlsym(RTLD_DEFAULT, ...)`).
pub fn lookup_in_activated(mangled: &str) -> Option<u64> {
    if !DSC_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let cpu = active_engine_cpu_type()?;
    let rt = RUNTIME.get()?.as_ref()?;
    if !rt.matches_cpu_type(cpu) {
        return None;
    }
    rt.resolve_flat(mangled).map(|r| r.addr)
}

fn peek_configured_cpu_type() -> Option<i32> {
    use std::io::Read;
    let path = std::env::var(DSC_PATH_ENV).ok()?;
    let path = path.trim();
    if path.is_empty() {
        return None;
    }
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 4096];
    let n = f.read(&mut buf).ok()?;
    let hdr = machish::dsc::DscHeader::parse(&buf[..n]).ok()?;
    Some(hdr.cache_cpu_type)
}

fn active_engine_cpu_type() -> Option<i32> {
    match crate::exec::active()?.engine() {
        crate::exec::Engine::Native => Some(if cfg!(target_arch = "aarch64") {
            c::CPU_TYPE_ARM64
        } else {
            c::CPU_TYPE_X86_64
        }),
        crate::exec::Engine::Emulated => Some(c::CPU_TYPE_X86_64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bottom_floor_boundary_separates_system_shims_from_userspace_frameworks() {
        // Bottom-floor dylibs & frameworks MUST stay routed to Rosemary shims.
        for path in [
            "/usr/lib/libSystem.B.dylib",
            "/usr/lib/libSystem.dylib",
            "/usr/lib/system/libsystem_kernel.dylib",
            "/usr/lib/system/libsystem_pthread.dylib",
            "/usr/lib/system/libsystem_platform.dylib",
            "/usr/lib/system/libsystem_malloc.dylib",
            "/usr/lib/system/libsystem_c.dylib",
            "/usr/lib/system/libdispatch.dylib",
            "/usr/lib/system/libxpc.dylib",
            "/usr/lib/system/libdyld.dylib",
            "/usr/lib/system/libunwind.dylib",
            "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
            "/System/Library/Frameworks/Metal.framework/Metal",
            "/System/Library/Frameworks/IOSurface.framework/Versions/A/IOSurface",
            "/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/SkyLight",
            "/System/Library/Frameworks/IOKit.framework/Versions/A/IOKit",
            "/System/Library/Frameworks/Security.framework/Versions/A/Security",
            "/System/Library/Frameworks/CoreAudio.framework/Versions/A/CoreAudio",
        ] {
            assert!(is_bottom_floor(path), "expected bottom-floor: {path}");
        }

        // Userspace frameworks & runtimes MUST be eligible for DSC resolution.
        for path in [
            "/usr/lib/libobjc.A.dylib",
            "/usr/lib/swift/libswiftCore.dylib",
            "/usr/lib/swift/libswift_Concurrency.dylib",
            "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation",
            "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation",
            "/System/Library/Frameworks/Foundation.framework/Foundation",
            "/System/Library/PrivateFrameworks/AttributeGraph.framework/Versions/A/AttributeGraph",
            "/System/Library/PrivateFrameworks/RenderBox.framework/Versions/A/RenderBox",
            "/System/Library/Frameworks/SwiftUICore.framework/Versions/A/SwiftUICore",
            "/System/Library/Frameworks/SwiftUI.framework/Versions/A/SwiftUI",
            "/System/Library/Frameworks/CoreText.framework/Versions/A/CoreText",
            "/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate",
            "/System/Library/Frameworks/ImageIO.framework/Versions/A/ImageIO",
            "/System/Library/Frameworks/QuartzCore.framework/Versions/A/QuartzCore",
            "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit",
        ] {
            assert!(!is_bottom_floor(path), "expected userspace DSC: {path}");
        }
    }
}
