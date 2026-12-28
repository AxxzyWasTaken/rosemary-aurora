//! Demand-paged macOS `dyld_shared_cache` (`arm64e`, split subcaches, Slide Info v5,
//! Patch Info v2/v3/v4) parser and host mapper.
//!
//! Parsing (`header`, `slide`, `patch`, `image`) is `#![no_std]` + `alloc` so it
//! works in any environment and is straightforward to unit-test on synthetic buffers.
//! Host file opening and demand-paged `mmap` mapping (`mapping`) is enabled under
//! the `std` feature.

pub mod header;
pub mod image;
pub mod patch;
pub mod slide;

#[cfg(feature = "std")]
pub mod mapping;

pub use header::{
    DscHeader, DscHeaderFlags, DscImageTextInfo, DscMappingInfo, DscMappingSlideInfo,
    DscSubCacheEntry, SubCacheEntryVersion,
};
pub use image::{
    DscExportsTrieLoc, DscImageDep, DscImageIndex, DscImageSegment, DscInitKind, DscInitSection,
    DscMachOInfo, DscTlvInfo, lookup_export_trie,
};
pub use patch::{
    PatchApplyStats, PatchExport, PatchKind, PatchLocation, PatchMetadata, PatchTable,
    PatchTableHeader, PatchTableVersion,
};
pub use slide::{
    DYLD_CACHE_SLIDE_V5, DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE, SlideBitmap, SlideInfoV5,
    SlidePointerV5, SlideRebaseStats, rebase_mapping_v5, rebase_page_range_v5, rebase_page_v5,
};

#[cfg(feature = "std")]
pub use mapping::{DscDiagnostics, DscMapping, DscObjcOpts, DscResolvedSymbol};

/// Standard magic prefix for all `dyld_shared_cache` headers.
pub const DSC_MAGIC_PREFIX: &[u8; 7] = b"dyld_v1";

/// Exact 16-byte magic for Apple Silicon `arm64e` shared caches.
pub const DSC_MAGIC_ARM64E: &[u8; 16] = b"dyld_v1  arm64e\0";

/// Native Apple Silicon shared-cache page size (16 KiB).
pub const DSC_PAGE_SIZE: u64 = 16384;

/// `dyld_cache_mapping_and_slide_info::flags` bit definitions.
pub const DYLD_CACHE_MAPPING_AUTH_DATA: u64 = 1 << 0;
pub const DYLD_CACHE_MAPPING_DIRTY_DATA: u64 = 1 << 1;
pub const DYLD_CACHE_MAPPING_CONST_DATA: u64 = 1 << 2;
pub const DYLD_CACHE_MAPPING_TEXT_STUBS: u64 = 1 << 3;
pub const DYLD_CACHE_DYNAMIC_CONFIG_DATA: u64 = 1 << 4;
pub const DYLD_CACHE_READ_ONLY_DATA: u64 = 1 << 5;
pub const DYLD_CACHE_MAPPING_CONST_TPRO_DATA: u64 = 1 << 6;
