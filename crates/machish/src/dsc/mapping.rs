//! Demand-paged, strictly read-only host mapper for `dyld_shared_cache`.
//!
//! Maps the main cache and all subcaches at their exact native virtual
//! addresses (`MAP_PRIVATE | MAP_FIXED_NOREPLACE`, slide = 0) so:
//! - On-disk DSC files are opened strictly read-only (`O_RDONLY`) and never modified.
//! - Pages are faulted in lazily from the kernel page cache on demand.
//! - Writable segments (`__DATA`, `__AUTH`, `__DATA_CONST`, `__AUTH_CONST`,
//!   `__TPRO_CONST`) use private copy-on-write mappings so Slide Info v5
//!   rebasing and Patch Info v3/v4 redirection only touch process-private pages.
//! - All mappings are cleanly unmapped on drop or on partial-load rollback.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::dsc::header::{
    DscHeader, DscImageTextInfo, DscMappingSlideInfo, DscSubCacheEntry, format_uuid,
};
use crate::dsc::image::{
    DscImageIndex, DscMachOInfo, MAX_REEXPORT_DEPTH, lookup_export_trie,
};
use crate::dsc::patch::{PatchApplyStats, PatchTable, PatchTableVersion};
use crate::dsc::slide::{
    DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE, SlideInfoV5, SlideRebaseStats, rebase_page_v5,
};
use crate::error::{Error, Result};
use crate::exports::{ExportKind, ExportValue};
use crate::memory::host_page_size;
use crate::spec::constants as c;

/// One demand-paged `mmap` region belonging to the shared cache.
#[derive(Clone, Debug)]
pub struct MappedSegment {
    pub va: u64,
    pub len: usize,
    pub executable: bool,
    pub writable: bool,
    pub flags: u64,
    pub subcache_index: Option<usize>,
}

impl MappedSegment {
    pub fn contains(&self, va: u64, len: usize) -> bool {
        let Some(off) = va.checked_sub(self.va) else {
            return false;
        };
        let Ok(off) = usize::try_from(off) else {
            return false;
        };
        off.checked_add(len).is_some_and(|end| end <= self.len)
    }
}

const PAGE_UNREBASED: u8 = 0;
const PAGE_REBASING: u8 = 1;
const PAGE_READY: u8 = 2;

/// One writable mapping backed by Slide Info v5 metadata.
///
/// Mapped initially with `PROT_NONE` so any guest or runtime touch of an
/// un-rebased 16 KiB page (including shared `__AUTH_GOT` / `__DATA_CONST` pages
/// outside a single image's Mach-O segments) faults cleanly into
/// [`DscMapping::handle_fault`], which unprotects and rebases that exact page
/// once in ~2 µs using a lock-free, async-signal-safe `AtomicU8` state machine.
struct SlideRegion {
    va: u64,
    len: usize,
    info: SlideInfoV5,
    page_states: Vec<AtomicU8>,
}

impl SlideRegion {
    fn contains_va(&self, va: u64) -> bool {
        va >= self.va && va.wrapping_sub(self.va) < self.len as u64
    }

    fn rebase_page_index(&self, page_idx: usize) -> Result<SlideRebaseStats> {
        let page_size = self.info.page_size as usize;
        let page_off = page_idx * page_size;
        if page_off + page_size > self.len {
            return Err(Error::OutOfBounds {
                addr: self.va + page_off as u64,
                len: page_size,
            });
        }
        let Some(state) = self.page_states.get(page_idx) else {
            // Tail page beyond `page_starts` still needs `PROT_READ | PROT_WRITE`.
            unsafe {
                libc::mprotect(
                    (self.va as usize + page_off) as *mut c_void,
                    page_size,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
            }
            return Ok(SlideRebaseStats::default());
        };
        if state.load(Ordering::Acquire) == PAGE_READY {
            return Ok(SlideRebaseStats::default());
        }
        match state.compare_exchange(
            PAGE_UNREBASED,
            PAGE_REBASING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                let page_ptr = (self.va as usize + page_off) as *mut u8;
                // SAFETY: `self.va..self.va+self.len` is a `MAP_PRIVATE` mapping
                // owned by `DscMapping` for its lifetime, aligned to `page_size`.
                let rc = unsafe {
                    libc::mprotect(
                        page_ptr as *mut c_void,
                        page_size,
                        libc::PROT_READ | libc::PROT_WRITE,
                    )
                };
                if rc != 0 {
                    state.store(PAGE_UNREBASED, Ordering::Release);
                    return Err(Error::Memory("mprotect failed while rebasing dsc slide page"));
                }
                let page_start = self
                    .info
                    .page_starts
                    .get(page_idx)
                    .copied()
                    .unwrap_or(DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE);
                let stats = if page_start == DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE {
                    Ok(SlideRebaseStats::default())
                } else {
                    // SAFETY: page was just unprotected RW and no other thread
                    // accesses it until `PAGE_READY` is published (or a concurrent
                    // thread spins in the `Err` arm below).
                    let page_slice = unsafe { core::slice::from_raw_parts_mut(page_ptr, page_size) };
                    rebase_page_v5(page_slice, page_start, self.info.value_add, 0)
                };
                state.store(PAGE_READY, Ordering::Release);
                stats
            }
            Err(mut cur) => {
                while cur == PAGE_REBASING {
                    core::hint::spin_loop();
                    cur = state.load(Ordering::Acquire);
                }
                Ok(SlideRebaseStats::default())
            }
        }
    }

    /// Async-signal-safe fault handler for `fault_va` inside this region.
    /// Returns `true` if the page transitioned from `PROT_NONE` to rebased RW
    /// (or another thread just completed that transition), and `false` if the
    /// page was already ready before the fault (indicating a real crash).
    fn handle_fault(&self, fault_va: u64) -> bool {
        let page_size = u64::from(self.info.page_size);
        let page_idx = ((fault_va - self.va) / page_size) as usize;
        if let Some(state) = self.page_states.get(page_idx)
            && state.load(Ordering::Acquire) == PAGE_READY
        {
            return false;
        }
        self.rebase_page_index(page_idx).is_ok()
    }

    fn rebase_va_range(&self, start_va: u64, len: u64) -> Result<SlideRebaseStats> {
        if len == 0 {
            return Ok(SlideRebaseStats::default());
        }
        let region_end = self.va.saturating_add(self.len as u64);
        let req_start = start_va.max(self.va);
        let req_end = start_va.saturating_add(len).min(region_end);
        if req_start >= req_end {
            return Ok(SlideRebaseStats::default());
        }
        let page_size = u64::from(self.info.page_size);
        let first_page = ((req_start - self.va) / page_size) as usize;
        let last_page = ((req_end - 1 - self.va) / page_size) as usize;

        let mut total = SlideRebaseStats::default();
        for p in first_page..=last_page {
            let s = self.rebase_page_index(p)?;
            total.pages_rebased += s.pages_rebased;
            total.pointers_rebased += s.pointers_rebased;
            total.auth_pointers_stripped += s.auth_pointers_stripped;
        }
        Ok(total)
    }

    fn rebase_all(&self) -> Result<SlideRebaseStats> {
        let mut total = SlideRebaseStats::default();
        for p in 0..self.page_states.len() {
            let s = self.rebase_page_index(p)?;
            total.pages_rebased += s.pages_rebased;
            total.pointers_rebased += s.pointers_rebased;
            total.auth_pointers_stripped += s.auth_pointers_stripped;
        }
        Ok(total)
    }
}

/// Preoptimized Objective-C tables published by the shared cache's
/// `objc_optimization_header` (`dyld_cache_header::objcOptsOffset`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DscObjcOpts {
    pub version: u32,
    pub flags: u32,
    pub header_info_ro_va: u64,
    pub header_info_rw_va: u64,
    pub selector_hash_table_va: u64,
    pub class_hash_table_va: u64,
    pub protocol_hash_table_va: u64,
    pub relative_method_selector_base_va: u64,
}

/// Result of resolving a symbol inside a mapped DSC image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscResolvedSymbol {
    pub addr: u64,
    pub kind: ExportKind,
    pub defining_image_index: u32,
    pub defining_image_path: String,
    pub is_weak: bool,
}

/// Diagnostic summary of a loaded shared cache.
#[derive(Clone, Debug)]
pub struct DscDiagnostics {
    pub path: PathBuf,
    pub magic: String,
    pub uuid: String,
    pub os_version: (u16, u8, u8),
    pub new_format_tlvs: bool,
    pub shared_region_start: u64,
    pub shared_region_size: u64,
    pub subcache_count: usize,
    pub mapped_segment_count: usize,
    pub image_count: usize,
    pub slide_v5_region_count: usize,
    pub slide_v5_total_pages: usize,
    pub patch_table_version: Option<PatchTableVersion>,
    pub patch_images_count: u64,
    pub patch_exports_count: u64,
    pub patch_clients_count: u64,
    pub patch_locations_count: u64,
    pub patch_got_clients_count: u64,
    pub patch_got_locations_count: u64,
}

/// A demand-paged, strictly read-only mapping of a macOS `dyld_shared_cache`
/// (main file + all subcaches) at its exact native virtual addresses.
pub struct DscMapping {
    path: PathBuf,
    header: DscHeader,
    subcaches: Vec<DscSubCacheEntry>,
    index: DscImageIndex,
    segments: Vec<MappedSegment>,
    slide_regions: Vec<SlideRegion>,
    macho_cache: Mutex<BTreeMap<u32, DscMachOInfo>>,
    /// Keep read-only file descriptors alive alongside the mappings (not strictly
    /// required by POSIX mmap, but aids `/proc/<pid>/fd` diagnostics and ensures
    /// the files remain pinned).
    _files: Vec<File>,
}

// SAFETY: `DscMapping` owns its fixed `MAP_PRIVATE` regions for its lifetime;
// reads from immutable regions (`__TEXT`, `__LINKEDIT`) are inherently `Sync`,
// and writes to writable regions (Slide Info v5 rebasing and Patch Info
// patching) are synchronized behind `slide_regions`.
unsafe impl Send for DscMapping {}
unsafe impl Sync for DscMapping {}

impl Drop for DscMapping {
    fn drop(&mut self) {
        unmap_all(&self.segments);
    }
}

impl DscMapping {
    /// Open and demand-page map `main_path` and all its subcaches at their
    /// native virtual addresses (slide = 0).
    ///
    /// All cache files are opened strictly read-only (`O_RDONLY`) and mapped
    /// `MAP_PRIVATE | MAP_FIXED_NOREPLACE`. Slide Info v5 tables are parsed on
    /// open; writable pages are rebased either on demand via [`Self::rebase_image`]
    /// / [`Self::rebase_va_range`] or eagerly via [`Self::rebase_all`].
    pub fn open(main_path: impl AsRef<Path>) -> Result<Self> {
        let main_path = main_path.as_ref().to_path_buf();
        let main_file = open_readonly(&main_path)?;
        let main_len = file_len(&main_file)?;

        // Read the header and tables prefix from the main cache file.
        // Main cache headers + subcache array + imagesText sit well within the
        // first mapping (`__TEXT`, ~737 KB on macOS 27.2).
        let probe_len = (main_len as usize).min(4096);
        let probe = read_exact_at(&main_file, 0, probe_len)?;
        let header = DscHeader::parse(&probe)?;

        let first_mappings = header.parse_mappings_with_slide(&probe).or_else(|_| {
            // If mapping table extends past 4096 bytes, read up to the first
            // mapping's size (capped at 16 MiB).
            let buf = read_exact_at(&main_file, 0, (main_len as usize).min(16 * 1024 * 1024))?;
            header.parse_mappings_with_slide(&buf)
        })?;

        let main_meta_len = first_mappings
            .first()
            .map(|m| m.size as usize)
            .unwrap_or(main_len as usize)
            .min(main_len as usize)
            .min(64 * 1024 * 1024);
        let main_meta = read_exact_at(&main_file, 0, main_meta_len)?;
        let main_mappings = header.parse_mappings_with_slide(&main_meta)?;
        let subcaches = header.parse_subcaches(&main_meta)?;
        let images = header.parse_images(&main_meta)?;
        let index = DscImageIndex::build(images);

        let mut segments = Vec::with_capacity(main_mappings.len() + subcaches.len() * 2);
        let mut slide_regions = Vec::new();
        let mut files = Vec::with_capacity(1 + subcaches.len());

        // Map the main cache segments.
        if let Err(err) = map_cache_file(
            &main_file,
            &main_mappings,
            None,
            &mut segments,
            &mut slide_regions,
        ) {
            unmap_all(&segments);
            return Err(err);
        }
        files.push(main_file);

        // Open, validate, and map every subcache.
        let main_path_str = main_path.to_string_lossy();
        for (sub_idx, sub) in subcaches.iter().enumerate() {
            let sub_path = PathBuf::from(format!("{main_path_str}{}", sub.file_suffix));
            let sub_file = match open_readonly(&sub_path) {
                Ok(f) => f,
                Err(err) => {
                    unmap_all(&segments);
                    return Err(err);
                }
            };
            let sub_len = match file_len(&sub_file) {
                Ok(l) => l,
                Err(err) => {
                    unmap_all(&segments);
                    return Err(err);
                }
            };
            let sub_hdr_len = (sub_len as usize).min(16384);
            let sub_hdr_bytes = match read_exact_at(&sub_file, 0, sub_hdr_len) {
                Ok(b) => b,
                Err(err) => {
                    unmap_all(&segments);
                    return Err(err);
                }
            };
            let sub_header = match DscHeader::parse(&sub_hdr_bytes) {
                Ok(h) => h,
                Err(err) => {
                    unmap_all(&segments);
                    return Err(err);
                }
            };
            if sub.uuid != [0u8; 16] && sub_header.uuid != sub.uuid {
                unmap_all(&segments);
                return Err(Error::Custom("dyld shared cache subcache UUID mismatch"));
            }
            let sub_mappings = match sub_header.parse_mappings_with_slide(&sub_hdr_bytes) {
                Ok(m) => m,
                Err(err) => {
                    unmap_all(&segments);
                    return Err(err);
                }
            };
            if let Err(err) = map_cache_file(
                &sub_file,
                &sub_mappings,
                Some(sub_idx),
                &mut segments,
                &mut slide_regions,
            ) {
                unmap_all(&segments);
                return Err(err);
            }
            files.push(sub_file);
        }

        segments.sort_by_key(|s| s.va);
        slide_regions.sort_by_key(|r| r.va);

        Ok(Self {
            path: main_path,
            header,
            subcaches,
            index,
            segments,
            slide_regions,
            macho_cache: Mutex::new(BTreeMap::new()),
            _files: files,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &DscHeader {
        &self.header
    }

    pub fn subcaches(&self) -> &[DscSubCacheEntry] {
        &self.subcaches
    }

    pub fn index(&self) -> &DscImageIndex {
        &self.index
    }

    pub fn segments(&self) -> &[MappedSegment] {
        &self.segments
    }

    /// True if `va` falls inside any mapped shared-cache segment.
    pub fn contains(&self, va: u64) -> bool {
        self.segment_containing(va, 1).is_some()
    }

    /// Find the mapped segment covering `[va, va + len)`.
    pub fn segment_containing(&self, va: u64, len: usize) -> Option<&MappedSegment> {
        let pos = self.segments.partition_point(|s| s.va <= va);
        let seg = self.segments.get(pos.checked_sub(1)?)?;
        seg.contains(va, len).then_some(seg)
    }

    /// Borrow an immutable byte slice directly from a mapped cache segment.
    pub fn slice_at(&self, va: u64, len: usize) -> Result<&[u8]> {
        if len == 0 {
            return Ok(&[]);
        }
        if self.segment_containing(va, len).is_none() {
            return Err(Error::OutOfBounds { addr: va, len });
        }
        // SAFETY: `segment_containing` verified `[va, va + len)` lies inside a
        // readable mapped segment owned by `self` for its full lifetime.
        Ok(unsafe { core::slice::from_raw_parts(va as usize as *const u8, len) })
    }

    /// Read a little-endian `u64` from a mapped cache segment.
    pub fn read_u64(&self, va: u64) -> Result<u64> {
        let bytes = self.slice_at(va, 8)?;
        Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
    }

    /// Async-signal-safe fault handler: if `fault_va` lies inside an un-rebased
    /// `PROT_NONE` Slide Info v5 page (such as shared `__AUTH_GOT` or another
    /// framework's `__DATA`/`__AUTH` page), unprotects it RW and rebases its
    /// chained pointers in place, returning `true` so the faulting instruction
    /// can retry transparently.
    pub fn handle_fault(&self, fault_va: u64) -> bool {
        let pos = self.slide_regions.partition_point(|r| r.va <= fault_va);
        let Some(region) = pos.checked_sub(1).and_then(|i| self.slide_regions.get(i)) else {
            return false;
        };
        if !region.contains_va(fault_va) {
            return false;
        }
        region.handle_fault(fault_va)
    }

    /// Rebase all Slide Info v5 pages overlapping `[start_va, start_va + len)`.
    /// Safe to call repeatedly: each page is rebased at most once.
    pub fn rebase_va_range(&self, start_va: u64, len: u64) -> Result<SlideRebaseStats> {
        let mut total = SlideRebaseStats::default();
        for region in &self.slide_regions {
            let s = region.rebase_va_range(start_va, len)?;
            total.pages_rebased += s.pages_rebased;
            total.pointers_rebased += s.pointers_rebased;
            total.auth_pointers_stripped += s.auth_pointers_stripped;
        }
        Ok(total)
    }

    /// Eagerly rebase every Slide Info v5 page across all writable subcaches.
    /// Idempotent: already-rebased pages are skipped.
    pub fn rebase_all(&self) -> Result<SlideRebaseStats> {
        let mut total = SlideRebaseStats::default();
        for region in &self.slide_regions {
            let s = region.rebase_all()?;
            total.pages_rebased += s.pages_rebased;
            total.pointers_rebased += s.pointers_rebased;
            total.auth_pointers_stripped += s.auth_pointers_stripped;
        }
        Ok(total)
    }

    /// Rebase all writable segments (`__DATA`, `__DATA_CONST`, `__AUTH`,
    /// `__AUTH_CONST`, `__TPRO_CONST`) belonging to image `image_index`.
    pub fn rebase_image(&self, image_index: u32) -> Result<SlideRebaseStats> {
        let info = self.macho_info(image_index)?;
        let mut total = SlideRebaseStats::default();
        for seg in &info.segments {
            if seg.is_writable() && seg.vmsize > 0 {
                let s = self.rebase_va_range(seg.vmaddr, seg.vmsize)?;
                total.pages_rebased += s.pages_rebased;
                total.pointers_rebased += s.pointers_rebased;
                total.auth_pointers_stripped += s.auth_pointers_stripped;
            }
        }
        Ok(total)
    }

    /// Borrow the mapped Patch Info v2/v3/v4 table, if present.
    pub fn patch_table(&self) -> Result<Option<PatchTable<'_>>> {
        if self.header.patch_info_addr == 0 || self.header.patch_info_size == 0 {
            return Ok(None);
        }
        let len = usize::try_from(self.header.patch_info_size).map_err(|_| Error::Truncated {
            what: "dyld_cache_patch_info",
        })?;
        let bytes = self.slice_at(self.header.patch_info_addr, len)?;
        Ok(Some(PatchTable::parse(bytes, self.header.patch_info_addr)?))
    }

    /// Patch every in-cache client and GOT location pointing at `symbol` of
    /// `defining_image_index` to `replacement_addr` (PAC stripped).
    ///
    /// Rebases each touched 16 KiB page via Slide Info v5 BEFORE writing the
    /// patched value so a subsequent on-demand rebase can never clobber the patch.
    pub fn apply_symbol_patches(
        &self,
        defining_image_index: u32,
        symbol: &str,
        replacement_addr: u64,
    ) -> Result<PatchApplyStats> {
        let Some(table) = self.patch_table()? else {
            return Ok(PatchApplyStats::default());
        };
        let Some(export) = table.find_export_by_name(defining_image_index, symbol)? else {
            return Ok(PatchApplyStats::default());
        };
        self.apply_export_patches_inner(&table, defining_image_index, &export, replacement_addr)
    }

    /// Patch every export of `defining_image_index` for which `resolve(export_name)`
    /// returns `Some(replacement_addr)` in a single pass over client and GOT
    /// patch tables.
    pub fn apply_image_patches(
        &self,
        defining_image_index: u32,
        resolve: impl FnMut(&str) -> Option<u64>,
    ) -> Result<PatchApplyStats> {
        let Some(table) = self.patch_table()? else {
            return Ok(PatchApplyStats::default());
        };
        let shared_start = self.header.shared_region_start;
        table.apply_image_patches(
            defining_image_index,
            shared_start,
            resolve,
            |client_idx| self.index.get(client_idx).map(|img| img.load_address),
            |va, value| {
                let Some(seg) = self.segment_containing(va, 8) else {
                    return Ok(false);
                };
                if !seg.writable {
                    return Ok(false);
                }
                for region in &self.slide_regions {
                    if region.contains_va(va) {
                        region.rebase_va_range(va, 8)?;
                        break;
                    }
                }
                // SAFETY: `seg` is a `MAP_PRIVATE` writable segment owned by
                // `self`, bounds-checked for 8 bytes, and unprotected+rebased above.
                unsafe {
                    core::ptr::write_unaligned(va as usize as *mut u64, value);
                }
                Ok(true)
            },
        )
    }

    fn apply_export_patches_inner(
        &self,
        table: &PatchTable<'_>,
        defining_image_index: u32,
        export: &crate::dsc::patch::PatchExport,
        replacement_addr: u64,
    ) -> Result<PatchApplyStats> {
        let shared_start = self.header.shared_region_start;
        table.apply_export_patches(
            defining_image_index,
            export,
            replacement_addr,
            shared_start,
            |client_idx| self.index.get(client_idx).map(|img| img.load_address),
            |va, value| {
                let Some(seg) = self.segment_containing(va, 8) else {
                    return Ok(false);
                };
                if !seg.writable {
                    return Ok(false);
                }
                // Rebase the containing page first so a later Slide v5 pass cannot overwrite us.
                for region in &self.slide_regions {
                    if region.contains_va(va) {
                        region.rebase_va_range(va, 8)?;
                        break;
                    }
                }
                // SAFETY: `seg` is a `MAP_PRIVATE` writable segment owned by
                // `self`, bounds-checked for 8 bytes, and unprotected+rebased above.
                unsafe {
                    core::ptr::write_unaligned(va as usize as *mut u64, value);
                }
                Ok(true)
            },
        )
    }

    /// Parse (and cache) the Mach-O header and load commands of `image_index`.
    pub fn macho_info(&self, image_index: u32) -> Result<DscMachOInfo> {
        if let Some(cached) = self
            .macho_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&image_index)
            .cloned()
        {
            return Ok(cached);
        }
        let img = self
            .index
            .get(image_index)
            .ok_or(Error::Custom("dsc image index out of range"))?;
        let head = self.slice_at(img.load_address, c::MACH_HEADER_64_SIZE)?;
        let sizeofcmds = u32::from_le_bytes(head[20..24].try_into().unwrap()) as usize;
        let total = c::MACH_HEADER_64_SIZE
            .checked_add(sizeofcmds)
            .ok_or(Error::BadLoadCommand {
                why: "sizeofcmds overflow",
            })?;
        let full = self.slice_at(img.load_address, total)?;
        let parsed = DscMachOInfo::parse(full, img.load_address)?;
        self.macho_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(image_index, parsed.clone());
        Ok(parsed)
    }

    /// Parse the cache's `ObjCOptimizationHeader` (`objcOptsOffset`), returning
    /// the mapped VAs of `header_info_ro`, `header_info_rw`, and the prebuilt
    /// Objective-C selector/class/protocol hash tables.
    pub fn objc_opts(&self) -> Option<DscObjcOpts> {
        if self.header.objc_opts_offset == 0 || self.header.objc_opts_size < 0x38 {
            return None;
        }
        let base = self.header.shared_region_start;
        let opts_va = base.checked_add(self.header.objc_opts_offset)?;
        let bytes = self.slice_at(opts_va, 0x38).ok()?;
        let version = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
        let flags = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        let addr_of = |off: usize| -> u64 {
            let rel = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            if rel == 0 { 0 } else { base.wrapping_add(rel) }
        };
        Some(DscObjcOpts {
            version,
            flags,
            header_info_ro_va: addr_of(0x08),
            header_info_rw_va: addr_of(0x10),
            selector_hash_table_va: addr_of(0x18),
            class_hash_table_va: addr_of(0x20),
            protocol_hash_table_va: addr_of(0x28),
            relative_method_selector_base_va: addr_of(0x30),
        })
    }

    /// Collect all initializer function VAs (`S_INIT_FUNC_OFFSETS` and
    /// `S_MOD_INIT_FUNC_POINTERS`) declared by `image_index`.
    pub fn image_initializers(&self, image_index: u32) -> Result<Vec<u64>> {
        use crate::dsc::image::DscInitKind;
        let info = self.macho_info(image_index)?;
        let mut out = Vec::new();
        for sec in &info.init_sections {
            match sec.kind {
                DscInitKind::InitOffsets => {
                    let len = usize::try_from(sec.size).unwrap_or(0);
                    let bytes = self.slice_at(sec.vmaddr, len)?;
                    for chunk in bytes.chunks_exact(4) {
                        let rel = u32::from_le_bytes(chunk.try_into().unwrap());
                        if rel != 0 {
                            out.push(info.text_vmaddr.wrapping_add(u64::from(rel)));
                        }
                    }
                }
                DscInitKind::ModInitFuncPointers => {
                    self.rebase_va_range(sec.vmaddr, sec.size)?;
                    let len = usize::try_from(sec.size).unwrap_or(0);
                    let bytes = self.slice_at(sec.vmaddr, len)?;
                    for chunk in bytes.chunks_exact(8) {
                        let ptr = u64::from_le_bytes(chunk.try_into().unwrap());
                        if ptr != 0 {
                            out.push(ptr);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Locate the DSC image whose `__TEXT` segment contains `va`.
    pub fn image_containing_va(&self, va: u64) -> Option<(u32, &DscImageTextInfo)> {
        if !self.contains(va) {
            return None;
        }
        for (i, img) in self.index.images().iter().enumerate() {
            let end = img.load_address.wrapping_add(u64::from(img.text_segment_size));
            if va >= img.load_address && va < end {
                return Some((i as u32, img));
            }
        }
        None
    }

    /// O(1) lookup of a canonical preoptimized Objective-C selector in the
    /// shared cache's `ObjCStringHashTable` (`selector_hash_table_va`).
    ///
    /// Returns the canonical mapped VA of the NUL-terminated selector string
    /// inside `__OBJC_RO`, matching Apple's `_dyld_get_objc_selector`.
    pub fn lookup_objc_selector(&self, name: &[u8]) -> Option<u64> {
        let opts = self.objc_opts()?;
        let table_va = opts.selector_hash_table_va;
        if table_va == 0 {
            return None;
        }
        let hdr = self.slice_at(table_va, 0x420).ok()?;
        let capacity = u32::from_le_bytes(hdr[4..8].try_into().ok()?) as usize;
        let shift = u32::from_le_bytes(hdr[12..16].try_into().ok()?);
        let mask = u32::from_le_bytes(hdr[16..20].try_into().ok()?) as usize;
        let salt = u64::from_le_bytes(hdr[24..32].try_into().ok()?);
        if capacity == 0 || shift >= 64 {
            return None;
        }

        let val = objc_lookup8(name, salt);
        let tab_idx = (val as usize) & mask;
        let tab_va = table_va.checked_add(0x420)?;
        let t = self.slice_at(tab_va.checked_add(tab_idx as u64)?, 1).ok()?[0] as usize;
        let scramble_off = 0x20 + t * 4;
        let scramble = u32::from_le_bytes(hdr[scramble_off..scramble_off + 4].try_into().ok()?);
        let h = ((val >> shift) as u32 ^ scramble) as usize;
        if h >= capacity {
            return None;
        }

        let off_va = tab_va
            .checked_add((mask + 1) as u64)?
            .checked_add(capacity as u64)?
            .checked_add((h * 4) as u64)?;
        let rel = i32::from_le_bytes(self.slice_at(off_va, 4).ok()?.try_into().ok()?);
        if rel == 0 {
            return None;
        }
        let target_va = table_va.wrapping_add(rel as i64 as u64);
        let candidate = self.slice_at(target_va, name.len() + 1).ok()?;
        if &candidate[..name.len()] == name && candidate[name.len()] == 0 {
            Some(target_va)
        } else {
            None
        }
    }

    /// Look up the mapped Mach-O header VA for a preoptimized Objective-C
    /// `header_info_ro` index (`dylibObjCIndex`).
    pub fn objc_header_info_ro_mh(&self, header_index: u16) -> Option<u64> {
        let opts = self.objc_opts()?;
        let ro_va = opts.header_info_ro_va;
        if ro_va == 0 {
            return None;
        }
        let hdr = self.slice_at(ro_va, 8).ok()?;
        let count = u32::from_le_bytes(hdr[0..4].try_into().ok()?);
        let entsize = u32::from_le_bytes(hdr[4..8].try_into().ok()?);
        if u32::from(header_index) >= count || entsize < 8 {
            return None;
        }
        let entry_va = ro_va
            .checked_add(8)?
            .checked_add(u64::from(header_index) * u64::from(entsize))?;
        let mhdr_off = i64::from_le_bytes(self.slice_at(entry_va, 8).ok()?.try_into().ok()?);
        Some(entry_va.wrapping_add(mhdr_off as u64))
    }

    /// Return the total count of preoptimized Objective-C classes in the cache.
    pub fn objc_class_count(&self) -> u32 {
        let Some(opts) = self.objc_opts() else {
            return 0;
        };
        if opts.class_hash_table_va == 0 {
            return 0;
        }
        self.slice_at(opts.class_hash_table_va + 8, 4)
            .ok()
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    }

    /// Look up all `(object_va, header_index)` pairs matching `name` in a
    /// dyld4 Objective-C object hash table (`class_hash_table_va` or
    /// `protocol_hash_table_va`).
    fn lookup_objc_objects(&self, table_va: u64, name: &[u8]) -> Vec<(u64, u16)> {
        let mut out = Vec::new();
        if table_va == 0 || name.is_empty() {
            return out;
        }
        let Ok(hdr) = self.slice_at(table_va, 0x420) else {
            return out;
        };
        let capacity = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let shift = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let mask = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let salt = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        if capacity == 0 || shift >= 64 {
            return out;
        }

        let val = objc_lookup8(name, salt);
        let tab_idx = (val as usize) & mask;
        let Some(tab_va) = table_va.checked_add(0x420) else {
            return out;
        };
        let Ok(t_byte) = self.slice_at(tab_va.wrapping_add(tab_idx as u64), 1) else {
            return out;
        };
        let scramble_off = 0x20 + (t_byte[0] as usize) * 4;
        let scramble = u32::from_le_bytes(hdr[scramble_off..scramble_off + 4].try_into().unwrap());
        let h = ((val >> shift) as u32 ^ scramble) as usize;
        if h >= capacity {
            return out;
        }

        let off_base = tab_va
            .wrapping_add((mask + 1) as u64)
            .wrapping_add(capacity as u64);
        let Ok(rel_bytes) = self.slice_at(off_base.wrapping_add((h * 4) as u64), 4) else {
            return out;
        };
        let rel = i32::from_le_bytes(rel_bytes.try_into().unwrap());
        if rel == 0 {
            return out;
        }
        let name_va = table_va.wrapping_add(rel as i64 as u64);
        let Ok(cand) = self.slice_at(name_va, name.len() + 1) else {
            return out;
        };
        if &cand[..name.len()] != name || cand[name.len()] != 0 {
            return out;
        }

        let obj_base = off_base.wrapping_add((capacity * 4) as u64);
        let Ok(entry_bytes) = self.slice_at(obj_base.wrapping_add((h * 8) as u64), 8) else {
            return out;
        };
        let entry = u64::from_le_bytes(entry_bytes.try_into().unwrap());
        let cache_base = self.header.shared_region_start;
        if (entry & 1) == 0 {
            let obj_off = (entry >> 1) & ((1u64 << 47) - 1);
            let hdr_idx = (entry >> 48) as u16;
            if obj_off != 0 {
                out.push((cache_base.wrapping_add(obj_off), hdr_idx));
            }
        } else {
            let dup_idx = (entry >> 1) & ((1u64 << 47) - 1);
            let dup_cnt = (entry >> 48) as usize;
            let dup_base = obj_base.wrapping_add((capacity * 8) as u64);
            let dup_count_total = self
                .slice_at(dup_base, 4)
                .ok()
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .unwrap_or(0) as u64;
            let dup_array_va = dup_base.wrapping_add(4);
            for i in 0..dup_cnt {
                let idx = dup_idx.saturating_add(i as u64);
                if idx >= dup_count_total {
                    break;
                }
                let Ok(db) = self.slice_at(dup_array_va.wrapping_add(idx * 8), 8) else {
                    break;
                };
                let de = u64::from_le_bytes(db.try_into().unwrap());
                let obj_off = (de >> 1) & ((1u64 << 47) - 1);
                let hdr_idx = (de >> 48) as u16;
                if obj_off != 0 {
                    out.push((cache_base.wrapping_add(obj_off), hdr_idx));
                }
            }
        }
        out
    }

    /// Look up all preoptimized Objective-C classes named `name`, returning
    /// `(class_va, header_index)` pairs.
    pub fn lookup_objc_classes(&self, name: &[u8]) -> Vec<(u64, u16)> {
        let Some(opts) = self.objc_opts() else {
            return Vec::new();
        };
        self.lookup_objc_objects(opts.class_hash_table_va, name)
    }

    /// Look up all preoptimized Objective-C protocols named `name`, returning
    /// `(protocol_va, header_index)` pairs.
    pub fn lookup_objc_protocols(&self, name: &[u8]) -> Vec<(u64, u16)> {
        let Some(opts) = self.objc_opts() else {
            return Vec::new();
        };
        self.lookup_objc_objects(opts.protocol_hash_table_va, name)
    }

    /// Look up `symbol` (with leading underscore, e.g. `"_objc_msgSend"`) in
    /// `image_index`, following both export-trie re-exports and `LC_REEXPORT_DYLIB`
    /// edges within the shared cache.
    ///
    /// `allow_image(path)` lets callers halt re-export traversal when an edge
    /// crosses into a bottom-floor interposed library (e.g. `libSystem` /
    /// `libsystem_kernel`), returning `Ok(None)` so the caller's shim provider
    /// answers instead.
    pub fn lookup_symbol(
        &self,
        image_index: u32,
        symbol: &str,
        allow_image: &dyn Fn(&str) -> bool,
    ) -> Result<Option<DscResolvedSymbol>> {
        self.lookup_symbol_depth(image_index, symbol, allow_image, 0)
    }

    fn lookup_symbol_depth(
        &self,
        image_index: u32,
        symbol: &str,
        allow_image: &dyn Fn(&str) -> bool,
        depth: usize,
    ) -> Result<Option<DscResolvedSymbol>> {
        if depth > MAX_REEXPORT_DEPTH {
            return Ok(None);
        }
        let Some(img) = self.index.get(image_index) else {
            return Ok(None);
        };
        if !allow_image(&img.path) {
            return Ok(None);
        }
        let info = self.macho_info(image_index)?;
        if let Some(trie_loc) = info.exports_trie {
            let trie_bytes = self.slice_at(trie_loc.va, trie_loc.size)?;
            if let Some(exp) = lookup_export_trie(trie_bytes, img.load_address, symbol)? {
                match exp.value {
                    ExportValue::Reexport {
                        ordinal,
                        imported_name,
                    } => {
                        let dep_idx = usize::from(ordinal).checked_sub(1);
                        if let Some(dep) = dep_idx.and_then(|i| info.dependencies.get(i))
                            && let Some(target_idx) = self.index.find_index(&dep.install_name)
                        {
                            let target_sym = imported_name.as_deref().unwrap_or(symbol);
                            return self.lookup_symbol_depth(
                                target_idx,
                                target_sym,
                                allow_image,
                                depth + 1,
                            );
                        }
                        return Ok(None);
                    }
                    ExportValue::Direct | ExportValue::StubAndResolver { .. } => {
                        if let Some(addr) = exp.address(0) {
                            return Ok(Some(DscResolvedSymbol {
                                addr,
                                kind: exp.kind,
                                defining_image_index: image_index,
                                defining_image_path: img.path.clone(),
                                is_weak: exp.is_weak(),
                            }));
                        }
                    }
                }
            }
        }

        // Not directly in this image's trie: check `LC_REEXPORT_DYLIB` targets.
        for reexp in &info.reexports {
            if let Some(target_idx) = self.index.find_index(reexp)
                && let Some(found) =
                    self.lookup_symbol_depth(target_idx, symbol, allow_image, depth + 1)?
            {
                return Ok(Some(found));
            }
        }

        Ok(None)
    }

    /// Format `va` as `<image_leaf>+<offset>` if it lies in a known image's
    /// `__TEXT` segment (or `<dsc>+<offset>` if in another mapped DSC segment).
    pub fn locate(&self, va: u64) -> Option<String> {
        if !self.contains(va) {
            return None;
        }
        for img in self.index.images() {
            let end = img.load_address.saturating_add(u64::from(img.text_segment_size));
            if va >= img.load_address && va < end {
                let leaf = img.path.rsplit('/').next().unwrap_or(&img.path);
                return Some(format!("{leaf}+{:#x}", va - img.load_address));
            }
        }
        Some(format!(
            "dyld_shared_cache+{:#x}",
            va.wrapping_sub(self.header.shared_region_start)
        ))
    }

    /// Collect diagnostic statistics for `ROSEMARY_DSC_DIAG=1`.
    pub fn diagnostics(&self) -> DscDiagnostics {
        let slide_v5_region_count = self.slide_regions.len();
        let slide_v5_total_pages: usize = self
            .slide_regions
            .iter()
            .map(|r| r.info.page_count())
            .sum();
        let (
            patch_table_version,
            patch_images_count,
            patch_exports_count,
            patch_clients_count,
            patch_locations_count,
            patch_got_clients_count,
            patch_got_locations_count,
        ) = match self.patch_table().ok().flatten() {
            Some(pt) => {
                let h = pt.header();
                (
                    Some(h.version),
                    h.patch_table_array_count,
                    h.patch_image_exports_array_count,
                    h.patch_clients_array_count,
                    h.patch_location_array_count,
                    h.got_clients_array_count,
                    h.got_location_array_count,
                )
            }
            None => (None, 0, 0, 0, 0, 0, 0),
        };

        DscDiagnostics {
            path: self.path.clone(),
            magic: self.header.magic_str().to_string(),
            uuid: format_uuid(&self.header.uuid),
            os_version: self.header.os_version_tuple(),
            new_format_tlvs: self.header.flags.new_format_tlvs,
            shared_region_start: self.header.shared_region_start,
            shared_region_size: self.header.shared_region_size,
            subcache_count: self.subcaches.len(),
            mapped_segment_count: self.segments.len(),
            image_count: self.index.len(),
            slide_v5_region_count,
            slide_v5_total_pages,
            patch_table_version,
            patch_images_count,
            patch_exports_count,
            patch_clients_count,
            patch_locations_count,
            patch_got_clients_count,
            patch_got_locations_count,
        }
    }

    /// Convenience helper exposing an image record by install name.
    pub fn image(&self, install_name: &str) -> Option<(u32, &DscImageTextInfo)> {
        let idx = self.index.find_index(install_name)?;
        Some((idx, self.index.get(idx)?))
    }
}

fn open_readonly(path: &Path) -> Result<File> {
    OpenOptions::new()
        .read(true)
        .write(false)
        .open(path)
        .map_err(|_| Error::Custom("failed to open dyld shared cache file read-only"))
}

fn file_len(file: &File) -> Result<u64> {
    file.metadata()
        .map(|m| m.len())
        .map_err(|_| Error::Custom("failed to stat dyld shared cache file"))
}

fn read_exact_at(file: &File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut f = file
        .try_clone()
        .map_err(|_| Error::Custom("failed to clone dsc fd"))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|_| Error::Truncated {
            what: "dyld shared cache file",
        })?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).map_err(|_| Error::Truncated {
        what: "dyld shared cache file",
    })?;
    Ok(buf)
}

fn map_cache_file(
    file: &File,
    mappings: &[DscMappingSlideInfo],
    subcache_index: Option<usize>,
    out_segments: &mut Vec<MappedSegment>,
    out_slide_regions: &mut Vec<SlideRegion>,
) -> Result<()> {
    let page_size = host_page_size();
    let fd = file.as_raw_fd();

    for m in mappings {
        if m.size == 0 {
            continue;
        }
        if !m.address.is_multiple_of(page_size)
            || !m.size.is_multiple_of(page_size)
            || !m.file_offset.is_multiple_of(page_size)
        {
            return Err(Error::Memory(
                "dsc mapping is not aligned to host page size",
            ));
        }

        let executable = m.is_executable();
        let writable = m.needs_writable_mapping();
        // Slide Info v5 segments start as `PROT_NONE` so any touch of an
        // un-rebased page faults into `DscMapping::handle_fault` and rebases
        // lazily on demand without copying untouched pages.
        let prot = if m.has_slide_info() {
            libc::PROT_NONE
        } else if executable && !writable {
            libc::PROT_READ | libc::PROT_EXEC
        } else if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };

        let len = usize::try_from(m.size)
            .map_err(|_| Error::Memory("dsc mapping size overflows usize"))?;
        let file_off = libc::off_t::try_from(m.file_offset)
            .map_err(|_| Error::Memory("dsc mapping file offset overflows off_t"))?;

        let mapped = mmap_fixed_private(m.address, len, prot, fd, file_off)?;
        if mapped as u64 != m.address {
            // SAFETY: `mapped` was just returned by `mmap` with length `len`.
            unsafe {
                libc::munmap(mapped as *mut c_void, len);
            }
            return Err(Error::Memory(
                "dsc mapping landed at unexpected virtual address",
            ));
        }

        out_segments.push(MappedSegment {
            va: m.address,
            len,
            executable,
            writable,
            flags: m.flags,
            subcache_index,
        });

        if m.has_slide_info() {
            let slide_len = usize::try_from(m.slide_info_file_size).map_err(|_| {
                Error::Truncated {
                    what: "dyld_cache_slide_info5",
                }
            })?;
            let slide_bytes = read_exact_at(file, m.slide_info_file_offset, slide_len)?;
            let info = SlideInfoV5::parse(&slide_bytes)?;
            let total_pages = (len / (info.page_size as usize)).max(info.page_count());
            let page_states = (0..total_pages)
                .map(|_| AtomicU8::new(PAGE_UNREBASED))
                .collect();
            out_slide_regions.push(SlideRegion {
                va: m.address,
                len,
                info,
                page_states,
            });
        }
    }

    Ok(())
}

fn mmap_fixed_private(
    addr: u64,
    len: usize,
    prot: libc::c_int,
    fd: libc::c_int,
    offset: libc::off_t,
) -> Result<usize> {
    #[cfg(target_os = "linux")]
    let flags = libc::MAP_PRIVATE | libc::MAP_FIXED_NOREPLACE;
    #[cfg(not(target_os = "linux"))]
    let flags = libc::MAP_PRIVATE | libc::MAP_FIXED;

    // SAFETY: demand-paged private file mapping at an explicit fixed VA.
    // On Linux `MAP_FIXED_NOREPLACE` fails with `EEXIST` instead of clobbering
    // any pre-existing mapping in the process.
    let ptr = unsafe { libc::mmap(addr as usize as *mut c_void, len, prot, flags, fd, offset) };
    if ptr == libc::MAP_FAILED {
        return Err(Error::Memory(
            "mmap failed while mapping dyld shared cache segment",
        ));
    }
    Ok(ptr as usize)
}

fn unmap_all(segments: &[MappedSegment]) {
    for seg in segments {
        // SAFETY: every `MappedSegment` was mapped by `mmap_fixed_private` with
        // exact `(va, len)` and is unmapped once on rollback or `Drop`.
        unsafe {
            libc::munmap(seg.va as usize as *mut c_void, seg.len);
        }
    }
}

/// Bob Jenkins `lookup8` 64-bit hash used by Apple's `ObjCStringHashTable`
/// (`selector_hash_table`, `class_hash_table`, `protocol_hash_table`).
fn objc_lookup8(k: &[u8], level: u64) -> u64 {
    #[inline(always)]
    fn mix(mut a: u64, mut b: u64, mut c: u64) -> (u64, u64, u64) {
        a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 43);
        b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 9);
        c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 8);
        a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 38);
        b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 23);
        c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 5);
        a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 35);
        b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 49);
        c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 11);
        a = a.wrapping_sub(b).wrapping_sub(c) ^ (c >> 12);
        b = b.wrapping_sub(c).wrapping_sub(a) ^ (a << 18);
        c = c.wrapping_sub(a).wrapping_sub(b) ^ (b >> 22);
        (a, b, c)
    }

    let mut a = level;
    let mut b = level;
    let mut c: u64 = 0x9e37_79b9_7f4a_7c13;
    let mut pos = 0usize;
    let mut rem = k.len();
    while rem >= 24 {
        a = a.wrapping_add(u64::from_le_bytes(k[pos..pos + 8].try_into().unwrap()));
        b = b.wrapping_add(u64::from_le_bytes(k[pos + 8..pos + 16].try_into().unwrap()));
        c = c.wrapping_add(u64::from_le_bytes(k[pos + 16..pos + 24].try_into().unwrap()));
        (a, b, c) = mix(a, b, c);
        pos += 24;
        rem -= 24;
    }
    c = c.wrapping_add(k.len() as u64);
    let tail = &k[pos..];
    for (i, &byte) in tail.iter().enumerate() {
        let v = u64::from(byte);
        if i >= 16 {
            c = c.wrapping_add(v << ((i - 15) * 8));
        } else if i >= 8 {
            b = b.wrapping_add(v << ((i - 8) * 8));
        } else {
            a = a.wrapping_add(v << (i * 8));
        }
    }
    let (_, _, c) = mix(a, b, c);
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsc::header::{MAPPING_AND_SLIDE_INFO_SIZE, SUBCACHE_ENTRY_V2_SIZE};
    use crate::dsc::patch::{PATCH_INFO_V3_SIZE, PatchMetadata};
    use crate::dsc::slide::{DYLD_CACHE_SLIDE_V5, SlidePointerV5};
    use crate::dsc::{DSC_MAGIC_ARM64E, DYLD_CACHE_MAPPING_AUTH_DATA, DYLD_CACHE_MAPPING_CONST_DATA};

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn build_single_export_trie(label: &str, terminal: &[u8]) -> Vec<u8> {
        let mut root = Vec::new();
        root.push(0);
        root.push(1);
        root.extend_from_slice(label.as_bytes());
        root.push(0);
        let child_off_pos = root.len();
        root.push(0);
        let leaf_off = root.len();
        root[child_off_pos] = leaf_off as u8;
        root.push(terminal.len() as u8);
        root.extend_from_slice(terminal);
        root.push(0);
        root
    }

    /// Build a minimal in-cache Mach-O header with `__TEXT`, `__DATA`,
    /// `__LINKEDIT`, optional `LC_REEXPORT_DYLIB`, and `LC_DYLD_EXPORTS_TRIE`.
    fn build_in_cache_macho(
        text_va: u64,
        data_va: u64,
        linkedit_va: u64,
        linkedit_fileoff: u64,
        trie_fileoff: u32,
        trie_size: u32,
        reexport: Option<&str>,
    ) -> Vec<u8> {
        let mut cmds = Vec::new();
        let mut ncmds = 0u32;

        let push_seg = |cmds: &mut Vec<u8>,
                        name: &str,
                        va: u64,
                        size: u64,
                        fileoff: u64,
                        maxprot: u32,
                        initprot: u32| {
            cmds.extend_from_slice(&c::LC_SEGMENT_64.to_le_bytes());
            cmds.extend_from_slice(&(c::SEGMENT_COMMAND_64_SIZE as u32).to_le_bytes());
            let mut seg = [0u8; 16];
            seg[..name.len()].copy_from_slice(name.as_bytes());
            cmds.extend_from_slice(&seg);
            cmds.extend_from_slice(&va.to_le_bytes());
            cmds.extend_from_slice(&size.to_le_bytes());
            cmds.extend_from_slice(&fileoff.to_le_bytes());
            cmds.extend_from_slice(&size.to_le_bytes());
            cmds.extend_from_slice(&maxprot.to_le_bytes());
            cmds.extend_from_slice(&initprot.to_le_bytes());
            cmds.extend_from_slice(&0u32.to_le_bytes());
            cmds.extend_from_slice(&0u32.to_le_bytes());
        };

        push_seg(&mut cmds, "__TEXT", text_va, 0x4000, 0, 5, 5);
        ncmds += 1;
        push_seg(&mut cmds, "__DATA", data_va, 0x4000, 0, 3, 3);
        ncmds += 1;
        push_seg(
            &mut cmds,
            "__LINKEDIT",
            linkedit_va,
            0x8000,
            linkedit_fileoff,
            1,
            1,
        );
        ncmds += 1;

        if let Some(target) = reexport {
            let mut name_bytes = target.as_bytes().to_vec();
            name_bytes.push(0);
            let cmdsize = (24 + name_bytes.len()).div_ceil(8) * 8;
            cmds.extend_from_slice(&c::LC_REEXPORT_DYLIB.to_le_bytes());
            cmds.extend_from_slice(&(cmdsize as u32).to_le_bytes());
            cmds.extend_from_slice(&24u32.to_le_bytes());
            cmds.extend_from_slice(&0u32.to_le_bytes());
            cmds.extend_from_slice(&0u32.to_le_bytes());
            cmds.extend_from_slice(&0u32.to_le_bytes());
            cmds.extend_from_slice(&name_bytes);
            cmds.resize(cmds.len() + (cmdsize - 24 - name_bytes.len()), 0);
            ncmds += 1;
        }

        if trie_size > 0 {
            cmds.extend_from_slice(&c::LC_DYLD_EXPORTS_TRIE.to_le_bytes());
            cmds.extend_from_slice(&16u32.to_le_bytes());
            cmds.extend_from_slice(&trie_fileoff.to_le_bytes());
            cmds.extend_from_slice(&trie_size.to_le_bytes());
            ncmds += 1;
        }

        let mut hdr = Vec::new();
        hdr.extend_from_slice(&c::MH_MAGIC_64.to_le_bytes());
        hdr.extend_from_slice(&(c::CPU_TYPE_ARM64 as u32).to_le_bytes());
        hdr.extend_from_slice(&0x8000_0002u32.to_le_bytes());
        hdr.extend_from_slice(&c::MH_DYLIB.to_le_bytes());
        hdr.extend_from_slice(&ncmds.to_le_bytes());
        hdr.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&cmds);
        hdr
    }

    #[test]
    fn maps_synthetic_multi_subcache_rebases_v5_resolves_exports_and_patches_v4() {
        // Choose a high 16 KiB-aligned VA range well clear of process mappings.
        let base_va = 0x0000_2a00_0000_0000u64;
        let sub01_text_va = base_va + 0x4000; // .01 (__TEXT for 3 images)
        let img0_va = sub01_text_va; // libsystem_c (bottom-floor)
        let img1_va = sub01_text_va + 0x4000; // Foundation (userspace)
        let img2_va = sub01_text_va + 0x8000; // CoreFoundation (re-exported by Foundation)
        let data_sub_text_va = base_va + 0x1_0000; // .02.dylddata header
        let data_va = base_va + 0x1_4000; // .02.dylddata __AUTH_CONST (16 KiB, Slide v5 + Patch v4)
        let data_le_va = base_va + 0x1_8000; // .02.dylddata __LINKEDIT (Slide v5 table)
        let linkedit_sub_text_va = base_va + 0x2_0000; // .03.dyldlinkedit header
        let shared_le_va = base_va + 0x2_4000; // .03.dyldlinkedit __LINKEDIT (tries + patch table)

        let dir = std::env::temp_dir().join(format!("machish-dsc-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let main_path = dir.join("dyld_shared_cache_arm64e");

        let uuid_main = [0x10u8; 16];
        let uuid_01 = [0x11u8; 16];
        let uuid_02 = [0x12u8; 16];
        let uuid_03 = [0x13u8; 16];

        // --- Subcache .03.dyldlinkedit: export tries + Patch Info v4 ---
        let mut sub03 = vec![0u8; 0xc000]; // 0x4000 header + 0x8000 __LINKEDIT
        sub03[0..16].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u32(&mut sub03, 0x10, 0x238);
        write_u32(&mut sub03, 0x14, 0);
        sub03[0x58..0x68].copy_from_slice(&uuid_03);
        write_u32(&mut sub03, 0x138, 0x270);
        write_u32(&mut sub03, 0x13c, 2);
        // mapping[0]: __TEXT
        write_u64(&mut sub03, 0x270, linkedit_sub_text_va);
        write_u64(&mut sub03, 0x278, 0x4000);
        write_u64(&mut sub03, 0x280, 0);
        write_u32(&mut sub03, 0x2a0, 5);
        write_u32(&mut sub03, 0x2a4, 5);
        // mapping[1]: __LINKEDIT
        let m1 = 0x270 + MAPPING_AND_SLIDE_INFO_SIZE;
        write_u64(&mut sub03, m1, shared_le_va);
        write_u64(&mut sub03, m1 + 0x08, 0x8000);
        write_u64(&mut sub03, m1 + 0x10, 0x4000);
        write_u32(&mut sub03, m1 + 0x30, 1);
        write_u32(&mut sub03, m1 + 0x34, 1);

        // Export tries inside .03.dyldlinkedit __LINKEDIT (fileoff starts at 0x4000):
        // img1 (Foundation): exports `_NSLog` at +0x120
        let trie1 = build_single_export_trie("_NSLog", &[0x00, 0xa0, 0x02]); // 0x120 = (0x02<<7)|0x20? Wait: 0x120 = 288 = (2<<7)+32 = [0xa0, 0x02]!
        let trie1_off = 0x4000usize;
        sub03[trie1_off..trie1_off + trie1.len()].copy_from_slice(&trie1);

        // img2 (CoreFoundation): exports `_CFStringCreate` at +0x240 (576 = (4<<7)+64 = [0xc0, 0x04])
        let trie2 = build_single_export_trie("_CFStringCreate", &[0x00, 0xc0, 0x04]);
        let trie2_off = 0x4100usize;
        sub03[trie2_off..trie2_off + trie2.len()].copy_from_slice(&trie2);

        // Patch Info v4 inside .03.dyldlinkedit at fileoff 0x5000 (VA = shared_le_va + 0x1000)
        let patch_va = shared_le_va + 0x1000;
        let mut pt_blob = vec![0u8; PATCH_INFO_V3_SIZE];
        let pt_images_off = pt_blob.len();
        // 3 images: image 0 has 1 client, 1 export; image 1 & 2 have 0
        pt_blob.extend_from_slice(&0u32.to_le_bytes());
        pt_blob.extend_from_slice(&1u32.to_le_bytes());
        pt_blob.extend_from_slice(&0u32.to_le_bytes());
        pt_blob.extend_from_slice(&1u32.to_le_bytes());
        for _ in 0..2 {
            pt_blob.extend_from_slice(&[0u8; 16]);
        }
        let pt_names_off = pt_blob.len();
        pt_blob.extend_from_slice(b"_malloc\0");
        let pt_names_len = pt_blob.len() - pt_names_off;

        let pt_exports_off = pt_blob.len();
        pt_blob.extend_from_slice(&0x80u32.to_le_bytes()); // dylibOffsetOfImpl
        pt_blob.extend_from_slice(&0u32.to_le_bytes()); // nameOffset=0, kind=Regular

        let pt_clients_off = pt_blob.len();
        // Client = image 1 (Foundation), client_exports[0..1]
        pt_blob.extend_from_slice(&1u32.to_le_bytes());
        pt_blob.extend_from_slice(&0u32.to_le_bytes());
        pt_blob.extend_from_slice(&1u32.to_le_bytes());

        let pt_ce_off = pt_blob.len();
        pt_blob.extend_from_slice(&0u32.to_le_bytes()); // imageExportIndex=0
        pt_blob.extend_from_slice(&0u32.to_le_bytes()); // locsStart=0
        pt_blob.extend_from_slice(&1u32.to_le_bytes()); // locsCount=1

        let pt_locs_off = pt_blob.len();
        let auth_meta = PatchMetadata {
            authenticated: true,
            high8: 0,
            is_weak_import: false,
            addend: 0,
            uses_address_diversity: true,
            key: 0,
            discriminator: 0x1111,
        };
        // Client location in Foundation: img1_va + dylibOffsetOfUse = data_va + 0x10
        let dylib_off_of_use = (data_va + 0x10 - img1_va) as u32;
        pt_blob.extend_from_slice(&dylib_off_of_use.to_le_bytes());
        pt_blob.extend_from_slice(&auth_meta.encode_v4().to_le_bytes());

        // GOT clients (3 images; image 0 has 1 GOT export)
        let pt_gc_off = pt_blob.len();
        pt_blob.extend_from_slice(&0u32.to_le_bytes());
        pt_blob.extend_from_slice(&1u32.to_le_bytes());
        pt_blob.extend_from_slice(&[0u8; 16]);
        let pt_ge_off = pt_blob.len();
        pt_blob.extend_from_slice(&0u32.to_le_bytes());
        pt_blob.extend_from_slice(&0u32.to_le_bytes());
        pt_blob.extend_from_slice(&1u32.to_le_bytes());
        let pt_gl_off = pt_blob.len();
        // Shared GOT slot at data_va + 0x20 => cacheOffsetOfUse = (data_va + 0x20) - base_va
        pt_blob.extend_from_slice(&(data_va + 0x20 - base_va).to_le_bytes());
        pt_blob.extend_from_slice(&auth_meta.encode_v4().to_le_bytes());
        pt_blob.extend_from_slice(&0u32.to_le_bytes());

        write_u32(&mut pt_blob, 0x00, 4); // Patch Info v4
        write_u64(&mut pt_blob, 0x08, patch_va + pt_images_off as u64);
        write_u64(&mut pt_blob, 0x10, 3);
        write_u64(&mut pt_blob, 0x18, patch_va + pt_exports_off as u64);
        write_u64(&mut pt_blob, 0x20, 1);
        write_u64(&mut pt_blob, 0x28, patch_va + pt_clients_off as u64);
        write_u64(&mut pt_blob, 0x30, 1);
        write_u64(&mut pt_blob, 0x38, patch_va + pt_ce_off as u64);
        write_u64(&mut pt_blob, 0x40, 1);
        write_u64(&mut pt_blob, 0x48, patch_va + pt_locs_off as u64);
        write_u64(&mut pt_blob, 0x50, 1);
        write_u64(&mut pt_blob, 0x58, patch_va + pt_names_off as u64);
        write_u64(&mut pt_blob, 0x60, pt_names_len as u64);
        write_u64(&mut pt_blob, 0x68, patch_va + pt_gc_off as u64);
        write_u64(&mut pt_blob, 0x70, 3);
        write_u64(&mut pt_blob, 0x78, patch_va + pt_ge_off as u64);
        write_u64(&mut pt_blob, 0x80, 1);
        write_u64(&mut pt_blob, 0x88, patch_va + pt_gl_off as u64);
        write_u64(&mut pt_blob, 0x90, 1);

        sub03[0x5000..0x5000 + pt_blob.len()].copy_from_slice(&pt_blob);
        std::fs::write(format!("{}.03.dyldlinkedit", main_path.display()), &sub03).unwrap();

        // --- Subcache .01: __TEXT with 3 in-cache Mach-O headers ---
        let mut sub01 = vec![0u8; 0xc000];
        sub01[0..16].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u32(&mut sub01, 0x10, 0x238);
        sub01[0x58..0x68].copy_from_slice(&uuid_01);
        write_u32(&mut sub01, 0x138, 0x270);
        write_u32(&mut sub01, 0x13c, 1);
        write_u64(&mut sub01, 0x270, sub01_text_va);
        write_u64(&mut sub01, 0x278, 0xc000);
        write_u64(&mut sub01, 0x280, 0);
        write_u32(&mut sub01, 0x2a0, 5);
        write_u32(&mut sub01, 0x2a4, 5);

        // Place Mach-O headers at offsets 0x4000 (Foundation) and 0x8000 (CoreFoundation).
        // (Image 0 at offset 0 is the subcache header page in this synthetic test; use 0x4000 & 0x8000 for Mach-Os.)
        let mh1 = build_in_cache_macho(
            img1_va,
            data_va,
            shared_le_va,
            0x4000,
            trie1_off as u32,
            trie1.len() as u32,
            Some("/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation"),
        );
        sub01[0x4000..0x4000 + mh1.len()].copy_from_slice(&mh1);

        let mh2 = build_in_cache_macho(
            img2_va,
            data_va,
            shared_le_va,
            0x4000,
            trie2_off as u32,
            trie2.len() as u32,
            None,
        );
        sub01[0x8000..0x8000 + mh2.len()].copy_from_slice(&mh2);
        std::fs::write(format!("{}.01", main_path.display()), &sub01).unwrap();

        // --- Subcache .02.dylddata: __TEXT + __AUTH_CONST (Slide v5) + __LINKEDIT ---
        let mut sub02 = vec![0u8; 0xc000];
        sub02[0..16].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u32(&mut sub02, 0x10, 0x238);
        sub02[0x58..0x68].copy_from_slice(&uuid_02);
        write_u32(&mut sub02, 0x138, 0x270);
        write_u32(&mut sub02, 0x13c, 3);
        // mapping[0]: __TEXT
        write_u64(&mut sub02, 0x270, data_sub_text_va);
        write_u64(&mut sub02, 0x278, 0x4000);
        write_u64(&mut sub02, 0x280, 0);
        write_u32(&mut sub02, 0x2a0, 5);
        write_u32(&mut sub02, 0x2a4, 5);
        // mapping[1]: __AUTH_CONST (InitProt=r--=1, MaxProt=rw-=3, with Slide Info v5 at 0x8000)
        let dm1 = 0x270 + MAPPING_AND_SLIDE_INFO_SIZE;
        write_u64(&mut sub02, dm1, data_va);
        write_u64(&mut sub02, dm1 + 0x08, 0x4000);
        write_u64(&mut sub02, dm1 + 0x10, 0x4000);
        write_u64(&mut sub02, dm1 + 0x18, 0x8000); // slideInfoFileOffset
        write_u64(&mut sub02, dm1 + 0x20, 26); // 24 header + 1 u16 page_start
        write_u64(
            &mut sub02,
            dm1 + 0x28,
            DYLD_CACHE_MAPPING_AUTH_DATA | DYLD_CACHE_MAPPING_CONST_DATA,
        );
        write_u32(&mut sub02, dm1 + 0x30, 3); // maxProt = rw-
        write_u32(&mut sub02, dm1 + 0x34, 1); // initProt = r--
        // mapping[2]: __LINKEDIT
        let dm2 = dm1 + MAPPING_AND_SLIDE_INFO_SIZE;
        write_u64(&mut sub02, dm2, data_le_va);
        write_u64(&mut sub02, dm2 + 0x08, 0x4000);
        write_u64(&mut sub02, dm2 + 0x10, 0x8000);
        write_u32(&mut sub02, dm2 + 0x30, 1);
        write_u32(&mut sub02, dm2 + 0x34, 1);

        // Chained Slide v5 pointers in __AUTH_CONST (file offset 0x4000):
        //   +0x00: auth pointer -> base_va + 0x8120 (next = 2 -> +0x10)
        //   +0x10: auth pointer -> base_va + 0x4080 (next = 2 -> +0x20)  [will be patched by Patch v4!]
        //   +0x20: regular pointer -> base_va + 0x4080, high8=0 (next = 0) [will be patched by GOT v4!]
        let sp0 = SlidePointerV5::encode_auth(0x8120, 0x5555, true, false, 2);
        let sp1 = SlidePointerV5::encode_auth(0x4080, 0x1111, true, false, 2);
        let sp2 = SlidePointerV5::encode_regular(0x4080, 0, 0);
        write_u64(&mut sub02, 0x4000, sp0.0);
        write_u64(&mut sub02, 0x4010, sp1.0);
        write_u64(&mut sub02, 0x4020, sp2.0);

        // Slide Info v5 header at 0x8000 (26 bytes)
        write_u32(&mut sub02, 0x8000, DYLD_CACHE_SLIDE_V5);
        write_u32(&mut sub02, 0x8004, 0x4000);
        write_u32(&mut sub02, 0x8008, 1);
        write_u32(&mut sub02, 0x800c, 0);
        write_u64(&mut sub02, 0x8010, base_va);
        sub02[0x8018..0x801a].copy_from_slice(&0u16.to_le_bytes()); // page_starts[0] = 0

        let sub02_path = format!("{}.02.dylddata", main_path.display());
        std::fs::write(&sub02_path, &sub02).unwrap();

        // --- Main cache file ---
        let mut main = vec![0u8; 0x4000];
        main[0..16].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u32(&mut main, 0x10, 0x238);
        write_u32(&mut main, 0x14, 1);
        main[0x58..0x68].copy_from_slice(&uuid_main);
        write_u64(&mut main, 0x88, 0x400); // imagesTextOffset
        write_u64(&mut main, 0x90, 3); // imagesTextCount
        write_u64(&mut main, 0x98, patch_va);
        write_u64(&mut main, 0xa0, pt_blob.len() as u64);
        write_u32(&mut main, 0xd8, 1); // macOS
        write_u32(&mut main, 0xdc, 1 << 12); // NewFormatTLVs
        write_u64(&mut main, 0xe0, base_va);
        write_u64(&mut main, 0xe8, 0x3_0000);
        write_u32(&mut main, 0x138, 0x270);
        write_u32(&mut main, 0x13c, 1);
        write_u32(&mut main, 0x16c, 0x001b_0200); // 27.2.0
        write_u32(&mut main, 0x188, 0x600); // subCacheArrayOffset
        write_u32(&mut main, 0x18c, 3);
        write_u32(&mut main, 0x228, c::CPU_TYPE_ARM64 as u32);
        write_u32(&mut main, 0x22c, 0x8000_0002);

        // Main mapping[0]
        write_u64(&mut main, 0x270, base_va);
        write_u64(&mut main, 0x278, 0x4000);
        write_u64(&mut main, 0x280, 0);
        write_u32(&mut main, 0x2a0, 5);
        write_u32(&mut main, 0x2a4, 5);

        // Paths at 0x800
        let paths = [
            "/usr/lib/system/libsystem_c.dylib",
            "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation",
            "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation",
        ];
        let load_addrs = [img0_va, img1_va, img2_va];
        let mut str_cursor = 0x800usize;
        for (i, (&p, &addr)) in paths.iter().zip(load_addrs.iter()).enumerate() {
            let off = 0x400 + i * 32;
            write_u64(&mut main, off + 0x10, addr);
            write_u32(&mut main, off + 0x18, 0x4000);
            write_u32(&mut main, off + 0x1c, str_cursor as u32);
            main[str_cursor..str_cursor + p.len()].copy_from_slice(p.as_bytes());
            str_cursor += p.len() + 1;
        }

        // Subcache entries (v2, 56 bytes each) at 0x600
        let subs = [
            (uuid_01, 0x4000u64, ".01"),
            (uuid_02, 0x1_0000u64, ".02.dylddata"),
            (uuid_03, 0x2_0000u64, ".03.dyldlinkedit"),
        ];
        for (i, (u, vm_off, suffix)) in subs.iter().enumerate() {
            let off = 0x600 + i * SUBCACHE_ENTRY_V2_SIZE;
            main[off..off + 16].copy_from_slice(u);
            write_u64(&mut main, off + 0x10, *vm_off);
            main[off + 0x18..off + 0x18 + suffix.len()].copy_from_slice(suffix.as_bytes());
        }
        std::fs::write(&main_path, &main).unwrap();

        // --- Now open and exercise DscMapping end-to-end ---
        {
            let dsc = DscMapping::open(&main_path).expect("DscMapping::open succeeds");
            let diag = dsc.diagnostics();
            assert_eq!(diag.subcache_count, 3);
            assert_eq!(diag.image_count, 3);
            assert_eq!(diag.slide_v5_region_count, 1);
            assert_eq!(diag.slide_v5_total_pages, 1);
            assert_eq!(diag.patch_table_version, Some(PatchTableVersion::V4));
            assert!(diag.new_format_tlvs);

            // Export trie lookup on Foundation (direct) and via LC_REEXPORT_DYLIB into CoreFoundation
            let (fnd_idx, _) = dsc
                .image("/System/Library/Frameworks/Foundation.framework/Foundation")
                .expect("unversioned Foundation lookup");
            assert_eq!(fnd_idx, 1);

            let nslog = dsc
                .lookup_symbol(fnd_idx, "_NSLog", &|_| true)
                .unwrap()
                .expect("_NSLog resolved");
            assert_eq!(nslog.addr, img1_va + 0x120);

            let cfstr = dsc
                .lookup_symbol(fnd_idx, "_CFStringCreate", &|_| true)
                .unwrap()
                .expect("_CFStringCreate resolved via LC_REEXPORT_DYLIB");
            assert_eq!(cfstr.addr, img2_va + 0x240);
            assert_eq!(cfstr.defining_image_index, 2);

            // Patch Info v4: redirect libsystem_c's `_malloc` to Rosemary shim VA.
            // This MUST rebase the page first (decoding +0x00) and then patch +0x10 & +0x20!
            let shim_malloc = 0x0000_7fff_1234_5000u64;
            let pstats = dsc.apply_symbol_patches(0, "_malloc", shim_malloc).unwrap();
            assert_eq!(pstats.client_sites_patched, 1);
            assert_eq!(pstats.got_sites_patched, 1);

            // Slot +0x00 was rebased by Slide v5 (PAC stripped)
            assert_eq!(dsc.read_u64(data_va).unwrap(), base_va + 0x8120);
            // Slot +0x10 (client) and +0x20 (GOT) now point at Rosemary's shim!
            assert_eq!(dsc.read_u64(data_va + 0x10).unwrap(), shim_malloc);
            assert_eq!(dsc.read_u64(data_va + 0x20).unwrap(), shim_malloc);

            // Calling rebase_image afterwards MUST be idempotent and NOT clobber patched slots!
            let rstats = dsc.rebase_image(fnd_idx).unwrap();
            assert_eq!(rstats.pages_rebased, 0);
            assert_eq!(dsc.read_u64(data_va + 0x10).unwrap(), shim_malloc);
            assert_eq!(dsc.read_u64(data_va + 0x20).unwrap(), shim_malloc);
        }

        // Verify strictly read-only guarantee: on-disk `.02.dylddata` was NEVER modified!
        let on_disk = std::fs::read(&sub02_path).unwrap();
        assert_eq!(on_disk, sub02);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
