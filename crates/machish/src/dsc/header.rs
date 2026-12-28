//! `dyld_cache_header`, mapping, subcache, and image table parsers.
//!
//! Field offsets match Apple's `dyld_cache_format.h` (including macOS 27.2
//! `dyld_v1  arm64e` caches with 81 subcaches, `NewFormatTLVs`, and
//! `mappingOffset == 0x238`).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::dsc::{
    DSC_MAGIC_ARM64E, DSC_MAGIC_PREFIX, DYLD_CACHE_MAPPING_AUTH_DATA,
    DYLD_CACHE_MAPPING_CONST_DATA, DYLD_CACHE_MAPPING_CONST_TPRO_DATA,
    DYLD_CACHE_MAPPING_DIRTY_DATA, DYLD_CACHE_MAPPING_TEXT_STUBS, DYLD_CACHE_READ_ONLY_DATA,
};
use crate::error::{Error, Result};
use crate::raw::View;
use crate::spec::constants as c;

/// Minimum `dyld_cache_header` size (through `mappingCount` / `imagesCountOld`).
const MIN_HEADER_SIZE: usize = 0x20;

/// Offset of `cacheSubType` in `dyld_cache_header`.
///
/// In Apple's `dyld`, `mappingOffset <= 0x1c8` selects `dyld_subcache_entry_v1`
/// (24 bytes, implicit `.1`/`.2` suffixes), whereas `mappingOffset > 0x1c8`
/// selects `dyld_subcache_entry` v2 (56 bytes, explicit 32-byte `fileSuffix`).
const CACHE_SUBTYPE_OFFSET: u32 = 0x1c8;

/// Byte sizes of fixed on-disk structs.
pub const MAPPING_INFO_SIZE: usize = 0x20;
pub const MAPPING_AND_SLIDE_INFO_SIZE: usize = 0x38;
pub const IMAGE_INFO_SIZE: usize = 0x20;
pub const IMAGE_TEXT_INFO_SIZE: usize = 0x20;
pub const SUBCACHE_ENTRY_V1_SIZE: usize = 0x18;
pub const SUBCACHE_ENTRY_V2_SIZE: usize = 0x38;

/// Guardrails against malformed headers.
const MAX_MAPPINGS: u32 = 1024;
const MAX_SUBCACHES: u32 = 1024;
const MAX_IMAGES: u64 = 65536;

/// Subcache table entry format version.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SubCacheEntryVersion {
    /// 24-byte `dyld_subcache_entry_v1` (`uuid` + `cacheVMOffset`, implicit `.N` suffix).
    V1,
    /// 56-byte `dyld_subcache_entry` (`uuid` + `cacheVMOffset` + `fileSuffix[32]`).
    V2,
}

/// Bitfield at `dyld_cache_header + 0xdc`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DscHeaderFlags {
    pub raw: u32,
    pub format_version: u8,
    pub dylibs_expected_on_disk: bool,
    pub simulator: bool,
    pub locally_built_cache: bool,
    pub built_from_chained_fixups: bool,
    pub new_format_tlvs: bool,
}

impl DscHeaderFlags {
    pub fn from_raw(raw: u32) -> Self {
        Self {
            raw,
            format_version: (raw & 0xff) as u8,
            dylibs_expected_on_disk: (raw & (1 << 8)) != 0,
            simulator: (raw & (1 << 9)) != 0,
            locally_built_cache: (raw & (1 << 10)) != 0,
            built_from_chained_fixups: (raw & (1 << 11)) != 0,
            new_format_tlvs: (raw & (1 << 12)) != 0,
        }
    }
}

/// Parsed `dyld_cache_header`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscHeader {
    pub magic: [u8; 16],
    pub mapping_offset: u32,
    pub mapping_count: u32,
    pub images_offset_old: u32,
    pub images_count_old: u32,
    pub dyld_base_address: u64,
    pub code_signature_offset: u64,
    pub code_signature_size: u64,
    pub local_symbols_offset: u64,
    pub local_symbols_size: u64,
    pub uuid: [u8; 16],
    pub cache_type: u64,
    pub dyld_in_cache_mh: u64,
    pub dyld_in_cache_entry: u64,
    pub images_text_offset: u64,
    pub images_text_count: u64,
    pub patch_info_addr: u64,
    pub patch_info_size: u64,
    pub platform: u32,
    pub flags: DscHeaderFlags,
    pub shared_region_start: u64,
    pub shared_region_size: u64,
    pub max_slide: u64,
    pub dylibs_trie_addr: u64,
    pub dylibs_trie_size: u64,
    pub mapping_with_slide_offset: u32,
    pub mapping_with_slide_count: u32,
    pub dylibs_pbl_set_addr: u64,
    pub programs_pbl_set_pool_addr: u64,
    pub programs_pbl_set_pool_size: u64,
    pub program_trie_addr: u64,
    pub program_trie_size: u32,
    pub os_version: u32,
    pub alt_platform: u32,
    pub alt_os_version: u32,
    pub swift_opts_offset: u64,
    pub swift_opts_size: u64,
    pub subcache_array_offset: u32,
    pub subcache_array_count: u32,
    pub symbol_file_uuid: [u8; 16],
    pub images_offset: u32,
    pub images_count: u32,
    pub cache_sub_type: u32,
    pub objc_opts_offset: u64,
    pub objc_opts_size: u64,
    pub dynamic_data_offset: u64,
    pub dynamic_data_max_size: u64,
    pub tpro_mappings_offset: u32,
    pub tpro_mappings_count: u32,
    pub function_variant_info_addr: u64,
    pub function_variant_info_size: u64,
    pub cache_cpu_type: i32,
    pub cache_cpu_subtype: i32,
}

impl DscHeader {
    /// Parse a `dyld_cache_header` from the start of a cache or subcache file.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < MIN_HEADER_SIZE {
            return Err(Error::Truncated {
                what: "dyld_cache_header",
            });
        }
        let view = View::new(bytes);
        let magic_slice = view.slice(0, 16, "dyld_cache_header.magic")?;
        if !magic_slice.starts_with(DSC_MAGIC_PREFIX) {
            return Err(Error::Custom("not a dyld shared cache (bad magic)"));
        }
        let mut magic = [0u8; 16];
        magic.copy_from_slice(magic_slice);

        let mapping_offset = view.u32(0x10)?;
        let mapping_count = view.u32(0x14)?;
        let images_offset_old = view.u32(0x18)?;
        let images_count_old = view.u32(0x1c)?;

        if (mapping_offset as usize) < MIN_HEADER_SIZE {
            return Err(Error::Custom(
                "dyld_cache_header.mappingOffset smaller than minimum header",
            ));
        }

        // Only read fields that fall strictly inside `0..mapping_offset` and `bytes.len()`.
        let hdr_end = (mapping_offset as usize).min(bytes.len());
        let has = |off: usize, len: usize| off.checked_add(len).is_some_and(|e| e <= hdr_end);

        let read_u32 = |off: usize| -> Result<u32> {
            if has(off, 4) { view.u32(off) } else { Ok(0) }
        };
        let read_i32 = |off: usize| -> Result<i32> {
            if has(off, 4) { view.i32(off) } else { Ok(0) }
        };
        let read_u64 = |off: usize| -> Result<u64> {
            if has(off, 8) { view.u64(off) } else { Ok(0) }
        };
        let read_uuid = |off: usize| -> Result<[u8; 16]> {
            let mut out = [0u8; 16];
            if has(off, 16) {
                out.copy_from_slice(view.slice(off, 16, "dyld_cache_header.uuid")?);
            }
            Ok(out)
        };

        let mut cache_cpu_type = read_i32(0x228)?;
        let mut cache_cpu_subtype = read_i32(0x22c)?;
        if cache_cpu_type == 0 {
            let (inferred_type, inferred_sub) = infer_cpu_from_magic(&magic);
            cache_cpu_type = inferred_type;
            cache_cpu_subtype = inferred_sub;
        }

        Ok(Self {
            magic,
            mapping_offset,
            mapping_count,
            images_offset_old,
            images_count_old,
            dyld_base_address: read_u64(0x20)?,
            code_signature_offset: read_u64(0x28)?,
            code_signature_size: read_u64(0x30)?,
            local_symbols_offset: read_u64(0x48)?,
            local_symbols_size: read_u64(0x50)?,
            uuid: read_uuid(0x58)?,
            cache_type: read_u64(0x68)?,
            dyld_in_cache_mh: read_u64(0x78)?,
            dyld_in_cache_entry: read_u64(0x80)?,
            images_text_offset: read_u64(0x88)?,
            images_text_count: read_u64(0x90)?,
            patch_info_addr: read_u64(0x98)?,
            patch_info_size: read_u64(0xa0)?,
            platform: read_u32(0xd8)?,
            flags: DscHeaderFlags::from_raw(read_u32(0xdc)?),
            shared_region_start: read_u64(0xe0)?,
            shared_region_size: read_u64(0xe8)?,
            max_slide: read_u64(0xf0)?,
            dylibs_trie_addr: read_u64(0x108)?,
            dylibs_trie_size: read_u64(0x110)?,
            mapping_with_slide_offset: read_u32(0x138)?,
            mapping_with_slide_count: read_u32(0x13c)?,
            dylibs_pbl_set_addr: read_u64(0x148)?,
            programs_pbl_set_pool_addr: read_u64(0x150)?,
            programs_pbl_set_pool_size: read_u64(0x158)?,
            program_trie_addr: read_u64(0x160)?,
            program_trie_size: read_u32(0x168)?,
            os_version: read_u32(0x16c)?,
            alt_platform: read_u32(0x170)?,
            alt_os_version: read_u32(0x174)?,
            swift_opts_offset: read_u64(0x178)?,
            swift_opts_size: read_u64(0x180)?,
            subcache_array_offset: read_u32(0x188)?,
            subcache_array_count: read_u32(0x18c)?,
            symbol_file_uuid: read_uuid(0x190)?,
            images_offset: read_u32(0x1c0)?,
            images_count: read_u32(0x1c4)?,
            cache_sub_type: read_u32(0x1c8)?,
            objc_opts_offset: read_u64(0x1d0)?,
            objc_opts_size: read_u64(0x1d8)?,
            dynamic_data_offset: read_u64(0x1f0)?,
            dynamic_data_max_size: read_u64(0x1f8)?,
            tpro_mappings_offset: read_u32(0x200)?,
            tpro_mappings_count: read_u32(0x204)?,
            function_variant_info_addr: read_u64(0x208)?,
            function_variant_info_size: read_u64(0x210)?,
            cache_cpu_type,
            cache_cpu_subtype,
        })
    }

    /// The trimmed ASCII magic string (e.g. `"dyld_v1  arm64e"`).
    pub fn magic_str(&self) -> &str {
        let end = self.magic.iter().position(|&b| b == 0).unwrap_or(16);
        core::str::from_utf8(&self.magic[..end]).unwrap_or("")
    }

    /// True if this cache is an `arm64e` shared cache.
    pub fn is_arm64e(&self) -> bool {
        &self.magic == DSC_MAGIC_ARM64E
            || (self.cache_cpu_type == c::CPU_TYPE_ARM64
                && c::subtype_of(self.cache_cpu_subtype) == c::CPU_SUBTYPE_ARM64E)
    }

    /// Canonical uppercase UUID string (`XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX`).
    pub fn uuid_string(&self) -> String {
        format_uuid(&self.uuid)
    }

    /// Decoded `(major, minor, patch)` from `os_version` (`0xXXXXYYZZ`).
    pub fn os_version_tuple(&self) -> (u16, u8, u8) {
        (
            ((self.os_version >> 16) & 0xffff) as u16,
            ((self.os_version >> 8) & 0xff) as u8,
            (self.os_version & 0xff) as u8,
        )
    }

    /// Which `dyld_subcache_entry` struct layout this header uses.
    pub fn subcache_entry_version(&self) -> SubCacheEntryVersion {
        if self.mapping_offset <= CACHE_SUBTYPE_OFFSET {
            SubCacheEntryVersion::V1
        } else {
            SubCacheEntryVersion::V2
        }
    }

    /// Parse `dyld_cache_mapping_info` entries.
    pub fn parse_mappings(&self, bytes: &[u8]) -> Result<Vec<DscMappingInfo>> {
        if self.mapping_count > MAX_MAPPINGS {
            return Err(Error::TooDeep("dsc mapping count"));
        }
        let view = View::new(bytes);
        let base = self.mapping_offset as usize;
        let mut out = Vec::with_capacity(self.mapping_count as usize);
        for i in 0..self.mapping_count as usize {
            let off = base
                .checked_add(i.checked_mul(MAPPING_INFO_SIZE).ok_or(Error::Truncated {
                    what: "dyld_cache_mapping_info",
                })?)
                .ok_or(Error::Truncated {
                    what: "dyld_cache_mapping_info",
                })?;
            out.push(DscMappingInfo {
                address: view.u64(off)?,
                size: view.u64(off + 0x08)?,
                file_offset: view.u64(off + 0x10)?,
                max_prot: view.u32(off + 0x18)?,
                init_prot: view.u32(off + 0x1c)?,
            });
        }
        Ok(out)
    }

    /// Parse `dyld_cache_mapping_and_slide_info` entries, falling back to
    /// `dyld_cache_mapping_info` when `mapping_with_slide_count == 0`.
    pub fn parse_mappings_with_slide(&self, bytes: &[u8]) -> Result<Vec<DscMappingSlideInfo>> {
        if self.mapping_with_slide_count == 0 {
            return Ok(self
                .parse_mappings(bytes)?
                .into_iter()
                .map(DscMappingSlideInfo::from_mapping_info)
                .collect());
        }
        if self.mapping_with_slide_count > MAX_MAPPINGS {
            return Err(Error::TooDeep("dsc mapping_with_slide count"));
        }
        let view = View::new(bytes);
        let base = self.mapping_with_slide_offset as usize;
        let mut out = Vec::with_capacity(self.mapping_with_slide_count as usize);
        for i in 0..self.mapping_with_slide_count as usize {
            let off = base
                .checked_add(
                    i.checked_mul(MAPPING_AND_SLIDE_INFO_SIZE)
                        .ok_or(Error::Truncated {
                            what: "dyld_cache_mapping_and_slide_info",
                        })?,
                )
                .ok_or(Error::Truncated {
                    what: "dyld_cache_mapping_and_slide_info",
                })?;
            out.push(DscMappingSlideInfo {
                address: view.u64(off)?,
                size: view.u64(off + 0x08)?,
                file_offset: view.u64(off + 0x10)?,
                slide_info_file_offset: view.u64(off + 0x18)?,
                slide_info_file_size: view.u64(off + 0x20)?,
                flags: view.u64(off + 0x28)?,
                max_prot: view.u32(off + 0x30)?,
                init_prot: view.u32(off + 0x34)?,
            });
        }
        Ok(out)
    }

    /// Parse subcache descriptors (both v1 and v2 formats).
    pub fn parse_subcaches(&self, bytes: &[u8]) -> Result<Vec<DscSubCacheEntry>> {
        if self.subcache_array_count == 0 {
            return Ok(Vec::new());
        }
        if self.subcache_array_count > MAX_SUBCACHES {
            return Err(Error::TooDeep("dsc subcache count"));
        }
        let view = View::new(bytes);
        let base = self.subcache_array_offset as usize;
        let version = self.subcache_entry_version();
        let entry_size = match version {
            SubCacheEntryVersion::V1 => SUBCACHE_ENTRY_V1_SIZE,
            SubCacheEntryVersion::V2 => SUBCACHE_ENTRY_V2_SIZE,
        };
        let mut out = Vec::with_capacity(self.subcache_array_count as usize);
        for i in 0..self.subcache_array_count as usize {
            let off = base
                .checked_add(i.checked_mul(entry_size).ok_or(Error::Truncated {
                    what: "dyld_subcache_entry",
                })?)
                .ok_or(Error::Truncated {
                    what: "dyld_subcache_entry",
                })?;
            let mut uuid = [0u8; 16];
            uuid.copy_from_slice(view.slice(off, 16, "dyld_subcache_entry.uuid")?);
            let cache_vm_offset = view.u64(off + 0x10)?;
            let file_suffix = match version {
                SubCacheEntryVersion::V1 => format!(".{}", i + 1),
                SubCacheEntryVersion::V2 => {
                    let s = view.fixed_str(off + 0x18, 32)?;
                    if s.is_empty() {
                        format!(".{:02}", i + 1)
                    } else {
                        s.to_string()
                    }
                }
            };
            out.push(DscSubCacheEntry {
                uuid,
                cache_vm_offset,
                file_suffix,
            });
        }
        Ok(out)
    }

    /// Parse the image list from `imagesTextOffset`/`imagesTextCount`, falling
    /// back to `imagesOffset`/`imagesCount` or `imagesOffsetOld`/`imagesCountOld`.
    pub fn parse_images(&self, bytes: &[u8]) -> Result<Vec<DscImageTextInfo>> {
        let view = View::new(bytes);
        if self.images_text_count > 0 {
            if self.images_text_count > MAX_IMAGES {
                return Err(Error::TooDeep("dsc imagesText count"));
            }
            let base = usize::try_from(self.images_text_offset).map_err(|_| Error::Truncated {
                what: "dyld_cache_image_text_info",
            })?;
            let count = self.images_text_count as usize;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let off = base
                    .checked_add(i.checked_mul(IMAGE_TEXT_INFO_SIZE).ok_or(Error::Truncated {
                        what: "dyld_cache_image_text_info",
                    })?)
                    .ok_or(Error::Truncated {
                        what: "dyld_cache_image_text_info",
                    })?;
                let mut uuid = [0u8; 16];
                uuid.copy_from_slice(view.slice(off, 16, "dyld_cache_image_text_info.uuid")?);
                let load_address = view.u64(off + 0x10)?;
                let text_segment_size = view.u32(off + 0x18)?;
                let path_offset = view.u32(off + 0x1c)?;
                let path = view.cstr(path_offset as usize)?.to_string();
                out.push(DscImageTextInfo {
                    uuid,
                    load_address,
                    text_segment_size,
                    path_offset,
                    path,
                });
            }
            return Ok(out);
        }

        // Fallback to `dyld_cache_image_info` when `imagesText` is absent.
        let (img_off, img_count) = if self.images_count > 0 {
            (self.images_offset, self.images_count)
        } else {
            (self.images_offset_old, self.images_count_old)
        };
        if u64::from(img_count) > MAX_IMAGES {
            return Err(Error::TooDeep("dsc images count"));
        }
        let base = img_off as usize;
        let mut out = Vec::with_capacity(img_count as usize);
        for i in 0..img_count as usize {
            let off = base
                .checked_add(i.checked_mul(IMAGE_INFO_SIZE).ok_or(Error::Truncated {
                    what: "dyld_cache_image_info",
                })?)
                .ok_or(Error::Truncated {
                    what: "dyld_cache_image_info",
                })?;
            let load_address = view.u64(off)?;
            let path_offset = view.u32(off + 0x18)?;
            let path = view.cstr(path_offset as usize)?.to_string();
            out.push(DscImageTextInfo {
                uuid: [0u8; 16],
                load_address,
                text_segment_size: 0,
                path_offset,
                path,
            });
        }
        Ok(out)
    }
}

/// Basic `dyld_cache_mapping_info`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DscMappingInfo {
    pub address: u64,
    pub size: u64,
    pub file_offset: u64,
    pub max_prot: u32,
    pub init_prot: u32,
}

/// Extended `dyld_cache_mapping_and_slide_info`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DscMappingSlideInfo {
    pub address: u64,
    pub size: u64,
    pub file_offset: u64,
    pub slide_info_file_offset: u64,
    pub slide_info_file_size: u64,
    pub flags: u64,
    pub max_prot: u32,
    pub init_prot: u32,
}

impl DscMappingSlideInfo {
    pub fn from_mapping_info(m: DscMappingInfo) -> Self {
        Self {
            address: m.address,
            size: m.size,
            file_offset: m.file_offset,
            slide_info_file_offset: 0,
            slide_info_file_size: 0,
            flags: 0,
            max_prot: m.max_prot,
            init_prot: m.init_prot,
        }
    }

    pub fn has_slide_info(&self) -> bool {
        self.slide_info_file_size > 0
    }

    pub fn is_auth_data(&self) -> bool {
        (self.flags & DYLD_CACHE_MAPPING_AUTH_DATA) != 0
    }

    pub fn is_dirty_data(&self) -> bool {
        (self.flags & DYLD_CACHE_MAPPING_DIRTY_DATA) != 0
    }

    pub fn is_const_data(&self) -> bool {
        (self.flags & DYLD_CACHE_MAPPING_CONST_DATA) != 0
    }

    pub fn is_const_tpro_data(&self) -> bool {
        (self.flags & DYLD_CACHE_MAPPING_CONST_TPRO_DATA) != 0
    }

    pub fn is_text_stubs(&self) -> bool {
        (self.flags & DYLD_CACHE_MAPPING_TEXT_STUBS) != 0
    }

    pub fn is_read_only_data(&self) -> bool {
        (self.flags & DYLD_CACHE_READ_ONLY_DATA) != 0
    }

    pub fn is_executable(&self) -> bool {
        (self.init_prot as i32 & c::VM_PROT_EXECUTE) != 0
    }

    /// True if this mapping needs write permission (`PROT_READ | PROT_WRITE`)
    /// in private CoW memory so Slide Info v5 rebasing and Patch Info patching
    /// can update pointers (covers `__DATA`, `__AUTH`, `__DATA_CONST`,
    /// `__AUTH_CONST`, and `__TPRO_CONST` where `max_prot` includes write).
    pub fn needs_writable_mapping(&self) -> bool {
        (self.init_prot as i32 & c::VM_PROT_WRITE) != 0
            || (self.max_prot as i32 & c::VM_PROT_WRITE) != 0
            || self.has_slide_info()
    }
}

/// One subcache reference in the main cache header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscSubCacheEntry {
    pub uuid: [u8; 16],
    pub cache_vm_offset: u64,
    pub file_suffix: String,
}

impl DscSubCacheEntry {
    pub fn uuid_string(&self) -> String {
        format_uuid(&self.uuid)
    }
}

/// One dylib/framework entry from `imagesText` (or `images`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscImageTextInfo {
    pub uuid: [u8; 16],
    pub load_address: u64,
    pub text_segment_size: u32,
    pub path_offset: u32,
    pub path: String,
}

impl DscImageTextInfo {
    pub fn uuid_string(&self) -> String {
        format_uuid(&self.uuid)
    }
}

/// Format a 16-byte big-endian UUID as standard uppercase hyphenated text.
pub fn format_uuid(uuid: &[u8; 16]) -> String {
    format!(
        "{:02X}{:02X}{:02X}{:02X}-{:02X}{:02X}-{:02X}{:02X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}",
        uuid[0],
        uuid[1],
        uuid[2],
        uuid[3],
        uuid[4],
        uuid[5],
        uuid[6],
        uuid[7],
        uuid[8],
        uuid[9],
        uuid[10],
        uuid[11],
        uuid[12],
        uuid[13],
        uuid[14],
        uuid[15],
    )
}

fn infer_cpu_from_magic(magic: &[u8; 16]) -> (i32, i32) {
    let end = magic.iter().position(|&b| b == 0).unwrap_or(16);
    let s = core::str::from_utf8(&magic[..end]).unwrap_or("");
    if s.ends_with("arm64e") {
        (c::CPU_TYPE_ARM64, c::CPU_SUBTYPE_ARM64E)
    } else if s.ends_with("arm64") {
        (c::CPU_TYPE_ARM64, c::CPU_SUBTYPE_ARM64_ALL)
    } else if s.ends_with("x86_64h") {
        (c::CPU_TYPE_X86_64, c::CPU_SUBTYPE_X86_64_H)
    } else if s.ends_with("x86_64") {
        (c::CPU_TYPE_X86_64, c::CPU_SUBTYPE_X86_64_ALL)
    } else {
        (0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn parses_exact_macos272_arm64e_header_layout() {
        // Reconstruct the exact byte pattern of macOS 27.2's dyld_shared_cache_arm64e header.
        let mut buf = vec![0u8; 0x300];
        buf[0x000..0x010].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u64(&mut buf, 0x010, 0x0000_0001_0000_0238); // mappingOffset=0x238, mappingCount=1
        write_u64(&mut buf, 0x028, 0x0000_0000_000b_4000); // codeSignatureOffset
        write_u64(&mut buf, 0x030, 0x0000_0000_0000_4000); // codeSignatureSize
        write_u64(&mut buf, 0x058, 0xe338_5044_8b82_11b4); // UUID low 8
        write_u64(&mut buf, 0x060, 0xf5be_b5b7_e7af_3a97); // UUID high 8
        write_u64(&mut buf, 0x068, 2); // cacheType
        write_u64(&mut buf, 0x078, 0x0000_0001_8048_7000); // dyldInCacheMH
        write_u64(&mut buf, 0x080, 0x0000_0001_8048_bbf0); // dyldInCacheEntry
        write_u64(&mut buf, 0x088, 0x0000_0000_0002_8208); // imagesTextOffset
        write_u64(&mut buf, 0x090, 0x0000_0000_0000_1013); // imagesTextCount = 4115
        write_u64(&mut buf, 0x098, 0x0000_0002_e65e_0660); // patchInfoAddr
        write_u64(&mut buf, 0x0a0, 0x0000_0000_0670_f02c); // patchInfoSize
        write_u64(&mut buf, 0x0d8, 0x0000_1000_0000_0001); // platform=1, newFormatTLVs=1
        write_u64(&mut buf, 0x0e0, 0x0000_0001_8000_0000); // sharedRegionStart
        write_u64(&mut buf, 0x0e8, 0x0000_0001_cbb2_8000); // sharedRegionSize
        write_u64(&mut buf, 0x0f0, 0x0000_0000_2000_0000); // maxSlide
        write_u64(&mut buf, 0x138, 0x0000_0001_0000_0270); // mappingWithSlideOffset=0x270, count=1
        write_u64(&mut buf, 0x168, 0x001b_0200_0004_f938); // programTrieSize + osVersion=27.2.0
        write_u64(&mut buf, 0x170, 0x001b_0200_0000_0006); // altPlatform=6 + altOsVersion=27.2.0
        write_u64(&mut buf, 0x178, 0x0000_0000_7127_4000); // swiftOptsOffset
        write_u64(&mut buf, 0x180, 0x0000_0000_0000_0068); // swiftOptsSize
        write_u64(&mut buf, 0x188, 0x0000_0051_0005_0168); // subCacheArrayOffset + count=81
        write_u64(&mut buf, 0x1c0, 0x0000_1013_0000_02a8); // imagesOffset + count=4115
        write_u64(&mut buf, 0x1d0, 0x0000_0000_7475_3160); // objcOptsOffset
        write_u64(&mut buf, 0x1d8, 0x0000_0000_0000_0088); // objcOptsSize
        write_u64(&mut buf, 0x1f0, 0x0000_0001_cbb2_4000); // dynamicDataOffset
        write_u64(&mut buf, 0x1f8, 0x0000_0000_0000_4000); // dynamicDataMaxSize
        write_u64(&mut buf, 0x228, 0x8000_0002_0100_000c); // ARM64 / ARM64E USR00
        // Mapping[0] at 0x238
        write_u64(&mut buf, 0x238, 0x1_8000_0000);
        write_u64(&mut buf, 0x240, 0xb_4000);
        write_u64(&mut buf, 0x248, 0);
        write_u32(&mut buf, 0x250, 5);
        write_u32(&mut buf, 0x254, 5);
        // MappingWithSlide[0] at 0x270
        write_u64(&mut buf, 0x270, 0x1_8000_0000);
        write_u64(&mut buf, 0x278, 0xb_4000);
        write_u64(&mut buf, 0x280, 0);
        write_u64(&mut buf, 0x288, 0);
        write_u64(&mut buf, 0x290, 0);
        write_u64(&mut buf, 0x298, 0);
        write_u32(&mut buf, 0x2a0, 5);
        write_u32(&mut buf, 0x2a4, 5);

        let hdr = DscHeader::parse(&buf).expect("valid header");
        assert!(hdr.is_arm64e());
        assert_eq!(hdr.magic_str(), "dyld_v1  arm64e");
        assert_eq!(hdr.uuid_string(), "B411828B-4450-38E3-973A-AFE7B7B5BEF5");
        assert_eq!(hdr.os_version_tuple(), (27, 2, 0));
        assert_eq!(hdr.platform, 1);
        assert!(hdr.flags.new_format_tlvs);
        assert_eq!(hdr.flags.format_version, 0);
        assert_eq!(hdr.shared_region_start, 0x1_8000_0000);
        assert_eq!(hdr.shared_region_size, 0x1_cbb2_8000);
        assert_eq!(hdr.images_text_count, 4115);
        assert_eq!(hdr.subcache_array_count, 81);
        assert_eq!(hdr.subcache_entry_version(), SubCacheEntryVersion::V2);
        assert_eq!(hdr.patch_info_addr, 0x2_e65e_0660);
        assert_eq!(hdr.patch_info_size, 0x0670_f02c);
        assert_eq!(hdr.objc_opts_offset, 0x7475_3160);
        assert_eq!(hdr.swift_opts_offset, 0x7127_4000);
        assert_eq!(hdr.cache_cpu_type, c::CPU_TYPE_ARM64);
        assert_eq!(c::subtype_of(hdr.cache_cpu_subtype), c::CPU_SUBTYPE_ARM64E);

        let mappings = hdr.parse_mappings_with_slide(&buf).unwrap();
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].address, 0x1_8000_0000);
        assert_eq!(mappings[0].size, 0xb_4000);
        assert!(mappings[0].is_executable());
        assert!(!mappings[0].needs_writable_mapping());
    }

    #[test]
    fn parses_v1_and_v2_subcaches_and_images_text() {
        // v2 header with 3 subcaches (.01, .25.dylddata, .26.dyldreadonly) + 2 images.
        let mut buf = vec![0u8; 0x800];
        buf[0..16].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u32(&mut buf, 0x10, 0x238);
        write_u32(&mut buf, 0x14, 0);
        write_u64(&mut buf, 0x88, 0x300); // imagesTextOffset
        write_u64(&mut buf, 0x90, 2); // imagesTextCount
        write_u32(&mut buf, 0x188, 0x400); // subCacheArrayOffset
        write_u32(&mut buf, 0x18c, 3); // subCacheArrayCount

        // Path strings at 0x600 and 0x640
        let p0 = b"/usr/lib/libobjc.A.dylib\0";
        let p1 = b"/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation\0";
        buf[0x600..0x600 + p0.len()].copy_from_slice(p0);
        buf[0x640..0x640 + p1.len()].copy_from_slice(p1);

        // imagesText[0]
        buf[0x300..0x310].fill(0x11);
        write_u64(&mut buf, 0x310, 0x1_8040_0000);
        write_u32(&mut buf, 0x318, 0x40000);
        write_u32(&mut buf, 0x31c, 0x600);
        // imagesText[1]
        buf[0x320..0x330].fill(0x22);
        write_u64(&mut buf, 0x330, 0x1_8080_0000);
        write_u32(&mut buf, 0x338, 0x80000);
        write_u32(&mut buf, 0x33c, 0x640);

        // subCache[0..3] (56 bytes each)
        let suffixes = [".01", ".25.dylddata", ".26.dyldreadonly"];
        for (idx, suffix) in suffixes.iter().enumerate() {
            let off = 0x400 + idx * SUBCACHE_ENTRY_V2_SIZE;
            buf[off..off + 16].fill((idx + 1) as u8);
            write_u64(&mut buf, off + 0x10, ((idx + 1) as u64) * 0x100_0000);
            buf[off + 0x18..off + 0x18 + suffix.len()].copy_from_slice(suffix.as_bytes());
        }

        let hdr = DscHeader::parse(&buf).unwrap();
        let subs = hdr.parse_subcaches(&buf).unwrap();
        assert_eq!(subs.len(), 3);
        assert_eq!(subs[0].file_suffix, ".01");
        assert_eq!(subs[1].file_suffix, ".25.dylddata");
        assert_eq!(subs[2].file_suffix, ".26.dyldreadonly");
        assert_eq!(subs[1].cache_vm_offset, 0x200_0000);

        let imgs = hdr.parse_images(&buf).unwrap();
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0].path, "/usr/lib/libobjc.A.dylib");
        assert_eq!(imgs[0].load_address, 0x1_8040_0000);
        assert_eq!(
            imgs[1].path,
            "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation"
        );

        // v1 header check (`mappingOffset == 0x1c0 <= 0x1c8`)
        let mut v1 = vec![0u8; 0x300];
        v1[0..16].copy_from_slice(DSC_MAGIC_ARM64E);
        write_u32(&mut v1, 0x10, 0x1c0);
        write_u32(&mut v1, 0x188, 0x200);
        write_u32(&mut v1, 0x18c, 2);
        v1[0x200..0x210].fill(0xaa);
        write_u64(&mut v1, 0x210, 0x40_0000);
        v1[0x218..0x228].fill(0xbb);
        write_u64(&mut v1, 0x228, 0x80_0000);

        let hdr_v1 = DscHeader::parse(&v1).unwrap();
        assert_eq!(hdr_v1.subcache_entry_version(), SubCacheEntryVersion::V1);
        let subs_v1 = hdr_v1.parse_subcaches(&v1).unwrap();
        assert_eq!(subs_v1.len(), 2);
        assert_eq!(subs_v1[0].file_suffix, ".1");
        assert_eq!(subs_v1[1].file_suffix, ".2");
        assert_eq!(subs_v1[1].cache_vm_offset, 0x80_0000);
    }
}
