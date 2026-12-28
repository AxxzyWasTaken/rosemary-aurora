//! Patch Info v2/v3/v4 (`dyld_cache_patch_info_v2`/`v3`/`v4`) parser and
//! location patcher.
//!
//! Matches Apple's `common/CachePatching.h` and `common/CachePatching.cpp`:
//! lets a runtime redirect every in-cache client data/auth reference and shared
//! GOT slot pointing at an interposed dylib/symbol directly to a host shim VA.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::{Error, Result};
use crate::raw::View;

/// Struct byte sizes from Apple's `CachePatching.h`.
pub const PATCH_INFO_V2_SIZE: usize = 0x68;
pub const PATCH_INFO_V3_SIZE: usize = 0x98;
pub const IMAGE_PATCHES_V2_SIZE: usize = 0x10;
pub const IMAGE_EXPORT_V2_SIZE: usize = 0x08;
pub const IMAGE_CLIENTS_V2_SIZE: usize = 0x0c;
pub const PATCHABLE_EXPORT_V2_SIZE: usize = 0x0c;
pub const PATCHABLE_LOCATION_V2_SIZE: usize = 0x08;
pub const PATCHABLE_LOCATION_V4_SIZE: usize = 0x08;
pub const IMAGE_GOT_CLIENTS_V3_SIZE: usize = 0x08;
pub const PATCHABLE_EXPORT_V3_SIZE: usize = 0x0c;
pub const PATCHABLE_LOCATION_V3_SIZE: usize = 0x10;
pub const PATCHABLE_LOCATION_V4_GOT_SIZE: usize = 0x10;

/// Patch table schema version (`dyld_cache_patch_info::patchTableVersion`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PatchTableVersion {
    V2,
    V3,
    V4,
}

impl PatchTableVersion {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            2 => Ok(Self::V2),
            3 => Ok(Self::V3),
            4 => Ok(Self::V4),
            other => Err(Error::UnknownFixup {
                format: "dyld_cache_patch_info",
                value: other,
            }),
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::V2 => 2,
            Self::V3 => 3,
            Self::V4 => 4,
        }
    }

    pub fn has_got_tables(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
}

/// High 4 bits of `dyld_cache_image_export_v2::exportNameOffset`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PatchKind {
    Regular,
    CfObj2,
    ObjcClass,
    Unknown(u8),
}

impl PatchKind {
    pub fn from_nibble(v: u8) -> Self {
        match v & 0x0f {
            0x0 => Self::Regular,
            0x1 => Self::CfObj2,
            0x8 => Self::ObjcClass,
            other => Self::Unknown(other),
        }
    }
}

/// Parsed `dyld_cache_patch_info_v2` / `_v3` / `_v4` header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PatchTableHeader {
    pub version: PatchTableVersion,
    pub patch_location_version: u32,
    pub patch_table_array_addr: u64,
    pub patch_table_array_count: u64,
    pub patch_image_exports_array_addr: u64,
    pub patch_image_exports_array_count: u64,
    pub patch_clients_array_addr: u64,
    pub patch_clients_array_count: u64,
    pub patch_client_exports_array_addr: u64,
    pub patch_client_exports_array_count: u64,
    pub patch_location_array_addr: u64,
    pub patch_location_array_count: u64,
    pub patch_export_names_addr: u64,
    pub patch_export_names_size: u64,
    // V3 / V4 GOT tables
    pub got_clients_array_addr: u64,
    pub got_clients_array_count: u64,
    pub got_client_exports_array_addr: u64,
    pub got_client_exports_array_count: u64,
    pub got_location_array_addr: u64,
    pub got_location_array_count: u64,
}

impl PatchTableHeader {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < PATCH_INFO_V2_SIZE {
            return Err(Error::Truncated {
                what: "dyld_cache_patch_info",
            });
        }
        let view = View::new(bytes);
        let version = PatchTableVersion::from_u32(view.u32(0x00)?)?;
        let patch_location_version = view.u32(0x04)?;
        if version.has_got_tables() && bytes.len() < PATCH_INFO_V3_SIZE {
            return Err(Error::Truncated {
                what: "dyld_cache_patch_info_v3",
            });
        }

        let (
            got_clients_array_addr,
            got_clients_array_count,
            got_client_exports_array_addr,
            got_client_exports_array_count,
            got_location_array_addr,
            got_location_array_count,
        ) = if version.has_got_tables() {
            (
                view.u64(0x68)?,
                view.u64(0x70)?,
                view.u64(0x78)?,
                view.u64(0x80)?,
                view.u64(0x88)?,
                view.u64(0x90)?,
            )
        } else {
            (0, 0, 0, 0, 0, 0)
        };

        Ok(Self {
            version,
            patch_location_version,
            patch_table_array_addr: view.u64(0x08)?,
            patch_table_array_count: view.u64(0x10)?,
            patch_image_exports_array_addr: view.u64(0x18)?,
            patch_image_exports_array_count: view.u64(0x20)?,
            patch_clients_array_addr: view.u64(0x28)?,
            patch_clients_array_count: view.u64(0x30)?,
            patch_client_exports_array_addr: view.u64(0x38)?,
            patch_client_exports_array_count: view.u64(0x40)?,
            patch_location_array_addr: view.u64(0x48)?,
            patch_location_array_count: view.u64(0x50)?,
            patch_export_names_addr: view.u64(0x58)?,
            patch_export_names_size: view.u64(0x60)?,
            got_clients_array_addr,
            got_clients_array_count,
            got_client_exports_array_addr,
            got_client_exports_array_count,
            got_location_array_addr,
            got_location_array_count,
        })
    }
}

/// Decoded pointer metadata for one patchable slot.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchMetadata {
    pub authenticated: bool,
    /// Top byte value (`high7 << 1`), preserved on regular (non-PAC) slots.
    pub high8: u8,
    pub is_weak_import: bool,
    pub addend: u64,
    pub uses_address_diversity: bool,
    /// ARM64e key index (`0` = IA, `2` = DA).
    pub key: u8,
    pub discriminator: u16,
}

impl PatchMetadata {
    /// Decode v2/v3 packed 32-bit metadata word.
    pub const fn from_v2_v3(word: u32) -> Self {
        let high7 = (word & 0x7f) as u8;
        let addend = ((word >> 7) & 0x1f) as u64;
        let authenticated = ((word >> 12) & 1) != 0;
        let uses_address_diversity = ((word >> 13) & 1) != 0;
        let key = ((word >> 14) & 0x3) as u8;
        let discriminator = ((word >> 16) & 0xffff) as u16;
        Self {
            authenticated,
            high8: high7 << 1,
            is_weak_import: false,
            addend,
            uses_address_diversity,
            key,
            discriminator,
        }
    }

    /// Decode v4 packed 32-bit metadata word (`Auth` or `Regular` union).
    pub const fn from_v4(word: u32) -> Self {
        let authenticated = (word & 1) != 0;
        let high7 = ((word >> 1) & 0x7f) as u8;
        let is_weak_import = ((word >> 8) & 1) != 0;
        if authenticated {
            let addend = ((word >> 9) & 0x1f) as u64;
            let uses_address_diversity = ((word >> 14) & 1) != 0;
            let key_is_d = ((word >> 15) & 1) != 0;
            let discriminator = ((word >> 16) & 0xffff) as u16;
            Self {
                authenticated: true,
                high8: high7 << 1,
                is_weak_import,
                addend,
                uses_address_diversity,
                key: if key_is_d { 2 } else { 0 },
                discriminator,
            }
        } else {
            let addend = ((word >> 9) & 0x7f_ffff) as u64;
            Self {
                authenticated: false,
                high8: high7 << 1,
                is_weak_import,
                addend,
                uses_address_diversity: false,
                key: 0,
                discriminator: 0,
            }
        }
    }

    /// Encode v2/v3 packed 32-bit metadata word (useful for tests).
    pub const fn encode_v2_v3(self) -> u32 {
        (((self.high8 >> 1) as u32) & 0x7f)
            | (((self.addend as u32) & 0x1f) << 7)
            | ((self.authenticated as u32) << 12)
            | ((self.uses_address_diversity as u32) << 13)
            | (((self.key as u32) & 0x3) << 14)
            | ((self.discriminator as u32) << 16)
    }

    /// Encode v4 packed 32-bit metadata word (useful for tests).
    pub const fn encode_v4(self) -> u32 {
        let base = (self.authenticated as u32)
            | ((((self.high8 >> 1) as u32) & 0x7f) << 1)
            | ((self.is_weak_import as u32) << 8);
        if self.authenticated {
            let key_is_d = (self.key == 2) as u32;
            base | (((self.addend as u32) & 0x1f) << 9)
                | ((self.uses_address_diversity as u32) << 14)
                | (key_is_d << 15)
                | ((self.discriminator as u32) << 16)
        } else {
            base | (((self.addend as u32) & 0x7f_ffff) << 9)
        }
    }

    /// Compute the plain unwrapped 64-bit value to write into the slot for
    /// `target_addr` (PAC stripped, addend added, regular `high8` preserved).
    pub const fn encode_unwrapped_target(self, target_addr: u64) -> u64 {
        let with_addend = target_addr.wrapping_add(self.addend);
        if self.authenticated {
            with_addend
        } else {
            with_addend | ((self.high8 as u64) << 56)
        }
    }
}

/// One patchable export defined by an image in the shared cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchExport {
    /// Global index into `patchImageExportsArray`.
    pub export_index: u32,
    /// Offset from the defining image's load address.
    pub dylib_offset_of_impl: u32,
    pub name: String,
    pub kind: PatchKind,
}

/// One patchable pointer slot referencing an exported symbol.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PatchLocation {
    /// Per-client `__DATA`/`__AUTH` slot at `client_load_addr + dylib_offset_of_use`.
    Client {
        client_image_index: u32,
        dylib_offset_of_use: u32,
        meta: PatchMetadata,
    },
    /// Shared cache-wide GOT/AUTH_CONST slot at `shared_region_start + cache_offset_of_use`.
    Got {
        cache_offset_of_use: u64,
        meta: PatchMetadata,
    },
}

impl PatchLocation {
    pub fn meta(&self) -> PatchMetadata {
        match *self {
            Self::Client { meta, .. } | Self::Got { meta, .. } => meta,
        }
    }

    /// Resolve this patch location to its unslid virtual address inside the cache.
    pub fn target_va(
        &self,
        shared_region_start: u64,
        client_load_addr: impl FnOnce(u32) -> Option<u64>,
    ) -> Option<u64> {
        match *self {
            Self::Client {
                client_image_index,
                dylib_offset_of_use,
                ..
            } => client_load_addr(client_image_index)
                .map(|base| base.wrapping_add(u64::from(dylib_offset_of_use))),
            Self::Got {
                cache_offset_of_use,
                ..
            } => Some(shared_region_start.wrapping_add(cache_offset_of_use)),
        }
    }
}

/// Summary of applying patch locations.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchApplyStats {
    pub client_sites_patched: usize,
    pub got_sites_patched: usize,
    pub skipped_unmapped: usize,
}

impl PatchApplyStats {
    pub fn total_patched(&self) -> usize {
        self.client_sites_patched + self.got_sites_patched
    }

    pub fn add_assign(&mut self, other: Self) {
        self.client_sites_patched += other.client_sites_patched;
        self.got_sites_patched += other.got_sites_patched;
        self.skipped_unmapped += other.skipped_unmapped;
    }
}

/// Zero-copy reader over a mapped `dyld_cache_patch_info` blob.
#[derive(Copy, Clone)]
pub struct PatchTable<'a> {
    bytes: &'a [u8],
    table_vm_addr: u64,
    header: PatchTableHeader,
}

impl<'a> PatchTable<'a> {
    /// Parse and bounds-check a Patch Info v2/v3/v4 table.
    pub fn parse(bytes: &'a [u8], table_vm_addr: u64) -> Result<Self> {
        let header = PatchTableHeader::parse(bytes)?;
        let table = Self {
            bytes,
            table_vm_addr,
            header,
        };
        // Validate every array's bounds upfront so subsequent reads cannot overflow.
        table.array_range(
            table.header.patch_table_array_addr,
            table.header.patch_table_array_count,
            IMAGE_PATCHES_V2_SIZE,
            "patchTableArray",
        )?;
        table.array_range(
            table.header.patch_image_exports_array_addr,
            table.header.patch_image_exports_array_count,
            IMAGE_EXPORT_V2_SIZE,
            "patchImageExportsArray",
        )?;
        table.array_range(
            table.header.patch_clients_array_addr,
            table.header.patch_clients_array_count,
            IMAGE_CLIENTS_V2_SIZE,
            "patchClientsArray",
        )?;
        table.array_range(
            table.header.patch_client_exports_array_addr,
            table.header.patch_client_exports_array_count,
            PATCHABLE_EXPORT_V2_SIZE,
            "patchClientExportsArray",
        )?;
        let loc_size = match table.header.version {
            PatchTableVersion::V2 | PatchTableVersion::V3 => PATCHABLE_LOCATION_V2_SIZE,
            PatchTableVersion::V4 => PATCHABLE_LOCATION_V4_SIZE,
        };
        table.array_range(
            table.header.patch_location_array_addr,
            table.header.patch_location_array_count,
            loc_size,
            "patchLocationArray",
        )?;
        table.array_range(
            table.header.patch_export_names_addr,
            table.header.patch_export_names_size,
            1,
            "patchExportNames",
        )?;

        if table.header.version.has_got_tables() {
            table.array_range(
                table.header.got_clients_array_addr,
                table.header.got_clients_array_count,
                IMAGE_GOT_CLIENTS_V3_SIZE,
                "gotClientsArray",
            )?;
            table.array_range(
                table.header.got_client_exports_array_addr,
                table.header.got_client_exports_array_count,
                PATCHABLE_EXPORT_V3_SIZE,
                "gotClientExportsArray",
            )?;
            let got_loc_size = match table.header.version {
                PatchTableVersion::V3 => PATCHABLE_LOCATION_V3_SIZE,
                PatchTableVersion::V4 => PATCHABLE_LOCATION_V4_GOT_SIZE,
                PatchTableVersion::V2 => 0,
            };
            table.array_range(
                table.header.got_location_array_addr,
                table.header.got_location_array_count,
                got_loc_size,
                "gotLocationArray",
            )?;
        }

        Ok(table)
    }

    pub fn header(&self) -> &PatchTableHeader {
        &self.header
    }

    pub fn num_images(&self) -> usize {
        self.header.patch_table_array_count as usize
    }

    fn array_range(
        &self,
        addr: u64,
        count: u64,
        elem_size: usize,
        what: &'static str,
    ) -> Result<(usize, usize)> {
        if count == 0 {
            return Ok((0, 0));
        }
        let off = addr
            .checked_sub(self.table_vm_addr)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Error::Truncated { what })?;
        let count_usize = usize::try_from(count).map_err(|_| Error::Truncated { what })?;
        let byte_len = count_usize
            .checked_mul(elem_size)
            .ok_or(Error::Truncated { what })?;
        let end = off.checked_add(byte_len).ok_or(Error::Truncated { what })?;
        if end > self.bytes.len() {
            return Err(Error::Truncated { what });
        }
        Ok((off, count_usize))
    }

    fn export_names_view(&self) -> Result<View<'a>> {
        let (off, len) = self.array_range(
            self.header.patch_export_names_addr,
            self.header.patch_export_names_size,
            1,
            "patchExportNames",
        )?;
        Ok(View::new(&self.bytes[off..off + len]))
    }

    fn image_patch_entry(&self, image_index: u32) -> Result<Option<(u32, u32, u32, u32)>> {
        let (off, count) = self.array_range(
            self.header.patch_table_array_addr,
            self.header.patch_table_array_count,
            IMAGE_PATCHES_V2_SIZE,
            "patchTableArray",
        )?;
        let idx = image_index as usize;
        if idx >= count {
            return Ok(None);
        }
        let v = View::new(self.bytes);
        let at = off + idx * IMAGE_PATCHES_V2_SIZE;
        Ok(Some((
            v.u32(at)?,
            v.u32(at + 4)?,
            v.u32(at + 8)?,
            v.u32(at + 12)?,
        )))
    }

    fn read_image_export(&self, global_export_index: u32) -> Result<(u32, u32, PatchKind)> {
        let (off, count) = self.array_range(
            self.header.patch_image_exports_array_addr,
            self.header.patch_image_exports_array_count,
            IMAGE_EXPORT_V2_SIZE,
            "patchImageExportsArray",
        )?;
        let idx = global_export_index as usize;
        if idx >= count {
            return Err(Error::Truncated {
                what: "dyld_cache_image_export_v2",
            });
        }
        let v = View::new(self.bytes);
        let at = off + idx * IMAGE_EXPORT_V2_SIZE;
        let dylib_offset_of_impl = v.u32(at)?;
        let packed = v.u32(at + 4)?;
        let name_offset = packed & 0x0fff_ffff;
        let kind = PatchKind::from_nibble((packed >> 28) as u8);
        Ok((dylib_offset_of_impl, name_offset, kind))
    }

    /// List every patchable export declared by `image_index`.
    pub fn exports_for_image(&self, image_index: u32) -> Result<Vec<PatchExport>> {
        let Some((_, _, start, count)) = self.image_patch_entry(image_index)? else {
            return Ok(Vec::new());
        };
        let names = self.export_names_view()?;
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let global_idx = start.checked_add(i).ok_or(Error::Truncated {
                what: "patchImageExportsArray",
            })?;
            let (dylib_offset_of_impl, name_off, kind) = self.read_image_export(global_idx)?;
            let name = names.cstr(name_off as usize)?.to_string();
            out.push(PatchExport {
                export_index: global_idx,
                dylib_offset_of_impl,
                name,
                kind,
            });
        }
        Ok(out)
    }

    /// Find a specific patchable export of `image_index` by symbol name.
    pub fn find_export_by_name(
        &self,
        image_index: u32,
        symbol_name: &str,
    ) -> Result<Option<PatchExport>> {
        let Some((_, _, start, count)) = self.image_patch_entry(image_index)? else {
            return Ok(None);
        };
        let names = self.export_names_view()?;
        for i in 0..count {
            let global_idx = start.checked_add(i).ok_or(Error::Truncated {
                what: "patchImageExportsArray",
            })?;
            let (dylib_offset_of_impl, name_off, kind) = self.read_image_export(global_idx)?;
            if names.cstr(name_off as usize)? == symbol_name {
                return Ok(Some(PatchExport {
                    export_index: global_idx,
                    dylib_offset_of_impl,
                    name: symbol_name.to_string(),
                    kind,
                }));
            }
        }
        Ok(None)
    }

    /// Collect all per-client data/auth patch locations referencing `export` of
    /// `image_index`.
    pub fn client_locations_for_export(
        &self,
        image_index: u32,
        export: &PatchExport,
    ) -> Result<Vec<PatchLocation>> {
        let Some((clients_start, clients_count, _, _)) = self.image_patch_entry(image_index)?
        else {
            return Ok(Vec::new());
        };
        let (clients_off, total_clients) = self.array_range(
            self.header.patch_clients_array_addr,
            self.header.patch_clients_array_count,
            IMAGE_CLIENTS_V2_SIZE,
            "patchClientsArray",
        )?;
        let (ce_off, total_ce) = self.array_range(
            self.header.patch_client_exports_array_addr,
            self.header.patch_client_exports_array_count,
            PATCHABLE_EXPORT_V2_SIZE,
            "patchClientExportsArray",
        )?;
        let loc_size = match self.header.version {
            PatchTableVersion::V2 | PatchTableVersion::V3 => PATCHABLE_LOCATION_V2_SIZE,
            PatchTableVersion::V4 => PATCHABLE_LOCATION_V4_SIZE,
        };
        let (locs_off, total_locs) = self.array_range(
            self.header.patch_location_array_addr,
            self.header.patch_location_array_count,
            loc_size,
            "patchLocationArray",
        )?;

        let v = View::new(self.bytes);
        let mut out = Vec::new();

        for ci in 0..clients_count as usize {
            let c_idx = (clients_start as usize)
                .checked_add(ci)
                .ok_or(Error::Truncated {
                    what: "patchClientsArray",
                })?;
            if c_idx >= total_clients {
                return Err(Error::Truncated {
                    what: "patchClientsArray",
                });
            }
            let c_at = clients_off + c_idx * IMAGE_CLIENTS_V2_SIZE;
            let client_image_index = v.u32(c_at)?;
            let ce_start = v.u32(c_at + 4)? as usize;
            let ce_count = v.u32(c_at + 8)? as usize;

            for ei in 0..ce_count {
                let e_idx = ce_start.checked_add(ei).ok_or(Error::Truncated {
                    what: "patchClientExportsArray",
                })?;
                if e_idx >= total_ce {
                    return Err(Error::Truncated {
                        what: "patchClientExportsArray",
                    });
                }
                let e_at = ce_off + e_idx * PATCHABLE_EXPORT_V2_SIZE;
                let image_export_index = v.u32(e_at)?;
                let matches = image_export_index == export.export_index
                    || self.read_image_export(image_export_index)?.0 == export.dylib_offset_of_impl;
                if !matches {
                    continue;
                }

                let loc_start = v.u32(e_at + 4)? as usize;
                let loc_count = v.u32(e_at + 8)? as usize;
                for li in 0..loc_count {
                    let l_idx = loc_start.checked_add(li).ok_or(Error::Truncated {
                        what: "patchLocationArray",
                    })?;
                    if l_idx >= total_locs {
                        return Err(Error::Truncated {
                            what: "patchLocationArray",
                        });
                    }
                    let l_at = locs_off + l_idx * loc_size;
                    let dylib_offset_of_use = v.u32(l_at)?;
                    let meta_word = v.u32(l_at + 4)?;
                    let meta = match self.header.version {
                        PatchTableVersion::V2 | PatchTableVersion::V3 => {
                            PatchMetadata::from_v2_v3(meta_word)
                        }
                        PatchTableVersion::V4 => PatchMetadata::from_v4(meta_word),
                    };
                    out.push(PatchLocation::Client {
                        client_image_index,
                        dylib_offset_of_use,
                        meta,
                    });
                }
                break;
            }
        }

        Ok(out)
    }

    /// Collect all shared-GOT patch locations referencing `export` of
    /// `image_index` (v3 and v4 patch tables only).
    pub fn got_locations_for_export(
        &self,
        image_index: u32,
        export: &PatchExport,
    ) -> Result<Vec<PatchLocation>> {
        if !self.header.version.has_got_tables() {
            return Ok(Vec::new());
        }
        let (gc_off, gc_count) = self.array_range(
            self.header.got_clients_array_addr,
            self.header.got_clients_array_count,
            IMAGE_GOT_CLIENTS_V3_SIZE,
            "gotClientsArray",
        )?;
        let idx = image_index as usize;
        if idx >= gc_count {
            return Ok(Vec::new());
        }
        let v = View::new(self.bytes);
        let gc_at = gc_off + idx * IMAGE_GOT_CLIENTS_V3_SIZE;
        let ge_start = v.u32(gc_at)? as usize;
        let ge_count = v.u32(gc_at + 4)? as usize;
        if ge_count == 0 {
            return Ok(Vec::new());
        }

        let (ge_off, total_ge) = self.array_range(
            self.header.got_client_exports_array_addr,
            self.header.got_client_exports_array_count,
            PATCHABLE_EXPORT_V3_SIZE,
            "gotClientExportsArray",
        )?;
        let got_loc_size = match self.header.version {
            PatchTableVersion::V3 => PATCHABLE_LOCATION_V3_SIZE,
            PatchTableVersion::V4 => PATCHABLE_LOCATION_V4_GOT_SIZE,
            PatchTableVersion::V2 => return Ok(Vec::new()),
        };
        let (gl_off, total_gl) = self.array_range(
            self.header.got_location_array_addr,
            self.header.got_location_array_count,
            got_loc_size,
            "gotLocationArray",
        )?;

        if ge_start
            .checked_add(ge_count)
            .is_none_or(|end| end > total_ge)
        {
            return Err(Error::Truncated {
                what: "gotClientExportsArray",
            });
        }

        // Apple's cache builder sorts `gotClientExports` by `dylibOffsetOfImpl`.
        // Try binary search first, with a linear scan fallback if unsorted.
        let read_ge = |rel: usize| -> Result<(u32, u32, u32, u32)> {
            let at = ge_off + (ge_start + rel) * PATCHABLE_EXPORT_V3_SIZE;
            let image_export_index = v.u32(at)?;
            let loc_start = v.u32(at + 4)?;
            let loc_count = v.u32(at + 8)?;
            let impl_off = self.read_image_export(image_export_index)?.0;
            Ok((image_export_index, impl_off, loc_start, loc_count))
        };

        let mut matched: Option<(u32, u32)> = None;
        let mut lo = 0usize;
        let mut hi = ge_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (ie_idx, impl_off, loc_start, loc_count) = read_ge(mid)?;
            if ie_idx == export.export_index || impl_off == export.dylib_offset_of_impl {
                matched = Some((loc_start, loc_count));
                break;
            }
            if export.dylib_offset_of_impl < impl_off {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }

        if matched.is_none() {
            for rel in 0..ge_count {
                let (ie_idx, impl_off, loc_start, loc_count) = read_ge(rel)?;
                if ie_idx == export.export_index || impl_off == export.dylib_offset_of_impl {
                    matched = Some((loc_start, loc_count));
                    break;
                }
            }
        }

        let Some((loc_start, loc_count)) = matched else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(loc_count as usize);
        for li in 0..loc_count as usize {
            let l_idx = (loc_start as usize)
                .checked_add(li)
                .ok_or(Error::Truncated {
                    what: "gotLocationArray",
                })?;
            if l_idx >= total_gl {
                return Err(Error::Truncated {
                    what: "gotLocationArray",
                });
            }
            let l_at = gl_off + l_idx * got_loc_size;
            let cache_offset_of_use = v.u64(l_at)?;
            let meta_word = v.u32(l_at + 8)?;
            let meta = match self.header.version {
                PatchTableVersion::V3 => PatchMetadata::from_v2_v3(meta_word),
                PatchTableVersion::V4 => PatchMetadata::from_v4(meta_word),
                PatchTableVersion::V2 => unreachable!(),
            };
            out.push(PatchLocation::Got {
                cache_offset_of_use,
                meta,
            });
        }
        Ok(out)
    }

    /// Collect all patch locations (both per-client data/auth slots and shared
    /// GOT slots) referencing `export` of `image_index`.
    pub fn all_locations_for_export(
        &self,
        image_index: u32,
        export: &PatchExport,
    ) -> Result<Vec<PatchLocation>> {
        let mut locs = self.client_locations_for_export(image_index, export)?;
        locs.extend(self.got_locations_for_export(image_index, export)?);
        Ok(locs)
    }

    /// Apply all patches for `export` of `image_index` using `write_slot(va, value)`.
    ///
    /// `write_slot` returns `Ok(true)` if the slot was written, or `Ok(false)`
    /// if the VA was outside writable memory (counted in `skipped_unmapped`).
    pub fn apply_export_patches(
        &self,
        image_index: u32,
        export: &PatchExport,
        replacement_addr: u64,
        shared_region_start: u64,
        client_load_addr: impl Fn(u32) -> Option<u64>,
        mut write_slot: impl FnMut(u64, u64) -> Result<bool>,
    ) -> Result<PatchApplyStats> {
        let locations = self.all_locations_for_export(image_index, export)?;
        let mut stats = PatchApplyStats::default();
        for loc in locations {
            let Some(va) = loc.target_va(shared_region_start, &client_load_addr) else {
                stats.skipped_unmapped += 1;
                continue;
            };
            let value = loc.meta().encode_unwrapped_target(replacement_addr);
            if write_slot(va, value)? {
                match loc {
                    PatchLocation::Client { .. } => stats.client_sites_patched += 1,
                    PatchLocation::Got { .. } => stats.got_sites_patched += 1,
                }
            } else {
                stats.skipped_unmapped += 1;
            }
        }
        Ok(stats)
    }

    /// Single-pass batch patcher for `image_index`.
    ///
    /// Resolves every export of `image_index` once via `resolve_export(name)`,
    /// then sweeps `patchClientsArray` and `gotClientsArray` in a single linear
    /// pass (O(exports + client_exports + got_exports)) rather than rescanning
    /// all clients per matched export.
    pub fn apply_image_patches(
        &self,
        image_index: u32,
        shared_region_start: u64,
        mut resolve_export: impl FnMut(&str) -> Option<u64>,
        client_load_addr: impl Fn(u32) -> Option<u64>,
        mut write_slot: impl FnMut(u64, u64) -> Result<bool>,
    ) -> Result<PatchApplyStats> {
        let Some((clients_start, clients_count, exports_start, exports_count)) =
            self.image_patch_entry(image_index)?
        else {
            return Ok(PatchApplyStats::default());
        };
        if exports_count == 0 {
            return Ok(PatchApplyStats::default());
        }

        let names = self.export_names_view()?;
        let mut by_export_idx: BTreeMap<u32, u64> = BTreeMap::new();
        let mut by_impl_off: BTreeMap<u32, u64> = BTreeMap::new();
        for i in 0..exports_count {
            let global_idx = exports_start.checked_add(i).ok_or(Error::Truncated {
                what: "patchImageExportsArray",
            })?;
            let (impl_off, name_off, _) = self.read_image_export(global_idx)?;
            let name = names.cstr(name_off as usize)?;
            if let Some(target_addr) = resolve_export(name) {
                by_export_idx.insert(global_idx, target_addr);
                by_impl_off.entry(impl_off).or_insert(target_addr);
            }
        }
        if by_export_idx.is_empty() {
            return Ok(PatchApplyStats::default());
        }

        let v = View::new(self.bytes);
        let mut stats = PatchApplyStats::default();

        // 1. Single pass over per-client patch locations.
        if clients_count > 0 {
            let (clients_off, total_clients) = self.array_range(
                self.header.patch_clients_array_addr,
                self.header.patch_clients_array_count,
                IMAGE_CLIENTS_V2_SIZE,
                "patchClientsArray",
            )?;
            let (ce_off, total_ce) = self.array_range(
                self.header.patch_client_exports_array_addr,
                self.header.patch_client_exports_array_count,
                PATCHABLE_EXPORT_V2_SIZE,
                "patchClientExportsArray",
            )?;
            let loc_size = match self.header.version {
                PatchTableVersion::V2 | PatchTableVersion::V3 => PATCHABLE_LOCATION_V2_SIZE,
                PatchTableVersion::V4 => PATCHABLE_LOCATION_V4_SIZE,
            };
            let (locs_off, total_locs) = self.array_range(
                self.header.patch_location_array_addr,
                self.header.patch_location_array_count,
                loc_size,
                "patchLocationArray",
            )?;

            for ci in 0..clients_count as usize {
                let c_idx = (clients_start as usize)
                    .checked_add(ci)
                    .ok_or(Error::Truncated {
                        what: "patchClientsArray",
                    })?;
                if c_idx >= total_clients {
                    return Err(Error::Truncated {
                        what: "patchClientsArray",
                    });
                }
                let c_at = clients_off + c_idx * IMAGE_CLIENTS_V2_SIZE;
                let client_image_index = v.u32(c_at)?;
                let ce_start = v.u32(c_at + 4)? as usize;
                let ce_count = v.u32(c_at + 8)? as usize;

                let client_base = client_load_addr(client_image_index);

                for ei in 0..ce_count {
                    let e_idx = ce_start.checked_add(ei).ok_or(Error::Truncated {
                        what: "patchClientExportsArray",
                    })?;
                    if e_idx >= total_ce {
                        return Err(Error::Truncated {
                            what: "patchClientExportsArray",
                        });
                    }
                    let e_at = ce_off + e_idx * PATCHABLE_EXPORT_V2_SIZE;
                    let image_export_index = v.u32(e_at)?;
                    let replacement = match by_export_idx.get(&image_export_index).copied() {
                        Some(addr) => Some(addr),
                        None => {
                            let impl_off = self.read_image_export(image_export_index)?.0;
                            by_impl_off.get(&impl_off).copied()
                        }
                    };
                    let Some(replacement_addr) = replacement else {
                        continue;
                    };

                    let loc_start = v.u32(e_at + 4)? as usize;
                    let loc_count = v.u32(e_at + 8)? as usize;
                    let Some(base) = client_base else {
                        stats.skipped_unmapped += loc_count;
                        continue;
                    };
                    for li in 0..loc_count {
                        let l_idx = loc_start.checked_add(li).ok_or(Error::Truncated {
                            what: "patchLocationArray",
                        })?;
                        if l_idx >= total_locs {
                            return Err(Error::Truncated {
                                what: "patchLocationArray",
                            });
                        }
                        let l_at = locs_off + l_idx * loc_size;
                        let dylib_offset_of_use = v.u32(l_at)?;
                        let meta_word = v.u32(l_at + 4)?;
                        let meta = match self.header.version {
                            PatchTableVersion::V2 | PatchTableVersion::V3 => {
                                PatchMetadata::from_v2_v3(meta_word)
                            }
                            PatchTableVersion::V4 => PatchMetadata::from_v4(meta_word),
                        };
                        let va = base.wrapping_add(u64::from(dylib_offset_of_use));
                        let value = meta.encode_unwrapped_target(replacement_addr);
                        if write_slot(va, value)? {
                            stats.client_sites_patched += 1;
                        } else {
                            stats.skipped_unmapped += 1;
                        }
                    }
                }
            }
        }

        // 2. Single pass over shared-GOT patch locations (v3/v4).
        if self.header.version.has_got_tables() {
            let (gc_off, gc_count) = self.array_range(
                self.header.got_clients_array_addr,
                self.header.got_clients_array_count,
                IMAGE_GOT_CLIENTS_V3_SIZE,
                "gotClientsArray",
            )?;
            let idx = image_index as usize;
            if idx < gc_count {
                let gc_at = gc_off + idx * IMAGE_GOT_CLIENTS_V3_SIZE;
                let ge_start = v.u32(gc_at)? as usize;
                let ge_count = v.u32(gc_at + 4)? as usize;
                if ge_count > 0 {
                    let (ge_off, total_ge) = self.array_range(
                        self.header.got_client_exports_array_addr,
                        self.header.got_client_exports_array_count,
                        PATCHABLE_EXPORT_V3_SIZE,
                        "gotClientExportsArray",
                    )?;
                    let got_loc_size = match self.header.version {
                        PatchTableVersion::V3 => PATCHABLE_LOCATION_V3_SIZE,
                        PatchTableVersion::V4 => PATCHABLE_LOCATION_V4_GOT_SIZE,
                        PatchTableVersion::V2 => unreachable!(),
                    };
                    let (gl_off, total_gl) = self.array_range(
                        self.header.got_location_array_addr,
                        self.header.got_location_array_count,
                        got_loc_size,
                        "gotLocationArray",
                    )?;
                    if ge_start
                        .checked_add(ge_count)
                        .is_none_or(|end| end > total_ge)
                    {
                        return Err(Error::Truncated {
                            what: "gotClientExportsArray",
                        });
                    }
                    for rel in 0..ge_count {
                        let at = ge_off + (ge_start + rel) * PATCHABLE_EXPORT_V3_SIZE;
                        let image_export_index = v.u32(at)?;
                        let replacement = match by_export_idx.get(&image_export_index).copied() {
                            Some(addr) => Some(addr),
                            None => {
                                let impl_off = self.read_image_export(image_export_index)?.0;
                                by_impl_off.get(&impl_off).copied()
                            }
                        };
                        let Some(replacement_addr) = replacement else {
                            continue;
                        };
                        let loc_start = v.u32(at + 4)? as usize;
                        let loc_count = v.u32(at + 8)? as usize;
                        for li in 0..loc_count {
                            let l_idx = loc_start.checked_add(li).ok_or(Error::Truncated {
                                what: "gotLocationArray",
                            })?;
                            if l_idx >= total_gl {
                                return Err(Error::Truncated {
                                    what: "gotLocationArray",
                                });
                            }
                            let l_at = gl_off + l_idx * got_loc_size;
                            let cache_offset_of_use = v.u64(l_at)?;
                            let meta_word = v.u32(l_at + 8)?;
                            let meta = match self.header.version {
                                PatchTableVersion::V3 => PatchMetadata::from_v2_v3(meta_word),
                                PatchTableVersion::V4 => PatchMetadata::from_v4(meta_word),
                                PatchTableVersion::V2 => unreachable!(),
                            };
                            let va = shared_region_start.wrapping_add(cache_offset_of_use);
                            let value = meta.encode_unwrapped_target(replacement_addr);
                            if write_slot(va, value)? {
                                stats.got_sites_patched += 1;
                            } else {
                                stats.skipped_unmapped += 1;
                            }
                        }
                    }
                }
            }
        }

        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Synthetic v3 or v4 Patch Info builder for unit tests.
    fn build_patch_table(version: PatchTableVersion, table_vm_addr: u64) -> Vec<u8> {
        let mut blob = Vec::new();
        let header_size = if version.has_got_tables() {
            PATCH_INFO_V3_SIZE
        } else {
            PATCH_INFO_V2_SIZE
        };
        blob.resize(header_size, 0);

        // 2 images: image 0 = libsystem_c (defines `_malloc` at +0x100, `_free` at +0x200),
        //           image 1 = Foundation (client referencing both).
        let images_off = blob.len();
        // Image 0: clients[0..1], exports[0..2]
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&2u32.to_le_bytes());
        // Image 1: clients[0..0], exports[0..0]
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());

        // Export names blob: "_malloc\0_free\0"
        let names_off = blob.len();
        blob.extend_from_slice(b"_malloc\0_free\0");
        let names_size = blob.len() - names_off;

        // Image exports (2 entries):
        let exports_off = blob.len();
        // export 0: dylibOffsetOfImpl=0x100, name_off=0 ("_malloc"), kind=Regular(0)
        blob.extend_from_slice(&0x100u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        // export 1: dylibOffsetOfImpl=0x200, name_off=8 ("_free"), kind=Regular(0)
        blob.extend_from_slice(&0x200u32.to_le_bytes());
        blob.extend_from_slice(&8u32.to_le_bytes());

        // Clients (1 entry): client_image_index=1, client_exports[0..2]
        let clients_off = blob.len();
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&2u32.to_le_bytes());

        // Client exports (2 entries):
        //   ce 0: imageExportIndex=0 (_malloc), locs[0..2]
        //   ce 1: imageExportIndex=1 (_free), locs[2..3]
        let ce_off = blob.len();
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes());
        blob.extend_from_slice(&2u32.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&2u32.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());

        // Client patch locations (3 entries):
        let locs_off = blob.len();
        let meta_auth = PatchMetadata {
            authenticated: true,
            high8: 0,
            is_weak_import: false,
            addend: 0,
            uses_address_diversity: true,
            key: 0,
            discriminator: 0x4242,
        };
        let meta_reg_addend = PatchMetadata {
            authenticated: false,
            high8: 0x04, // high7 = 2 => high8 = 4
            is_weak_import: version == PatchTableVersion::V4,
            addend: if version == PatchTableVersion::V4 {
                0x1234
            } else {
                16
            },
            uses_address_diversity: false,
            key: 0,
            discriminator: 0,
        };
        let enc = |m: PatchMetadata| match version {
            PatchTableVersion::V2 | PatchTableVersion::V3 => m.encode_v2_v3(),
            PatchTableVersion::V4 => m.encode_v4(),
        };
        // loc 0: client offset 0x0010 (auth, addend=0)
        blob.extend_from_slice(&0x0010u32.to_le_bytes());
        blob.extend_from_slice(&enc(meta_auth).to_le_bytes());
        // loc 1: client offset 0x0018 (regular, high8=0x04, addend=0x1234 or 16)
        blob.extend_from_slice(&0x0018u32.to_le_bytes());
        blob.extend_from_slice(&enc(meta_reg_addend).to_le_bytes());
        // loc 2: client offset 0x0020 (_free, auth)
        blob.extend_from_slice(&0x0020u32.to_le_bytes());
        blob.extend_from_slice(&enc(meta_auth).to_le_bytes());

        // GOT tables (for V3 / V4):
        let gc_off = blob.len();
        let mut ge_off = 0usize;
        let mut gl_off = 0usize;
        if version.has_got_tables() {
            // Image 0: got_exports[0..1], Image 1: [0..0]
            blob.extend_from_slice(&0u32.to_le_bytes());
            blob.extend_from_slice(&1u32.to_le_bytes());
            blob.extend_from_slice(&0u32.to_le_bytes());
            blob.extend_from_slice(&0u32.to_le_bytes());

            ge_off = blob.len();
            // got export 0: imageExportIndex=0 (_malloc), got_locs[0..1]
            blob.extend_from_slice(&0u32.to_le_bytes());
            blob.extend_from_slice(&0u32.to_le_bytes());
            blob.extend_from_slice(&1u32.to_le_bytes());

            gl_off = blob.len();
            // got loc 0: cacheOffsetOfUse = 0x2000_0040 (auth)
            blob.extend_from_slice(&0x2000_0040u64.to_le_bytes());
            blob.extend_from_slice(&enc(meta_auth).to_le_bytes());
            blob.extend_from_slice(&0u32.to_le_bytes()); // padding
        }

        // Write header
        let write_u32 = |b: &mut [u8], off: usize, v: u32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_u64 = |b: &mut [u8], off: usize, v: u64| {
            b[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        write_u32(&mut blob, 0x00, version.as_u32());
        write_u32(&mut blob, 0x04, 0);
        write_u64(&mut blob, 0x08, table_vm_addr + images_off as u64);
        write_u64(&mut blob, 0x10, 2);
        write_u64(&mut blob, 0x18, table_vm_addr + exports_off as u64);
        write_u64(&mut blob, 0x20, 2);
        write_u64(&mut blob, 0x28, table_vm_addr + clients_off as u64);
        write_u64(&mut blob, 0x30, 1);
        write_u64(&mut blob, 0x38, table_vm_addr + ce_off as u64);
        write_u64(&mut blob, 0x40, 2);
        write_u64(&mut blob, 0x48, table_vm_addr + locs_off as u64);
        write_u64(&mut blob, 0x50, 3);
        write_u64(&mut blob, 0x58, table_vm_addr + names_off as u64);
        write_u64(&mut blob, 0x60, names_size as u64);
        if version.has_got_tables() {
            write_u64(&mut blob, 0x68, table_vm_addr + gc_off as u64);
            write_u64(&mut blob, 0x70, 2);
            write_u64(&mut blob, 0x78, table_vm_addr + ge_off as u64);
            write_u64(&mut blob, 0x80, 1);
            write_u64(&mut blob, 0x88, table_vm_addr + gl_off as u64);
            write_u64(&mut blob, 0x90, 1);
        }
        blob
    }

    #[test]
    fn patches_v4_client_and_got_locations_into_writable_buffer() {
        let shared_start = 0x1_8000_0000u64;
        let client_base = 0x1_9000_0000u64;
        let got_page_base = 0x1_a000_0000u64; // shared_start + 0x2000_0000
        let table_va = 0x2_e65e_0660u64;

        let blob = build_patch_table(PatchTableVersion::V4, table_va);
        let pt = PatchTable::parse(&blob, table_va).unwrap();
        assert_eq!(pt.header().version, PatchTableVersion::V4);
        assert_eq!(pt.num_images(), 2);

        let exports = pt.exports_for_image(0).unwrap();
        assert_eq!(exports.len(), 2);
        assert_eq!(exports[0].name, "_malloc");
        assert_eq!(exports[1].name, "_free");

        let malloc_exp = pt.find_export_by_name(0, "_malloc").unwrap().unwrap();
        let shim_malloc = 0x0000_aaaa_bbbb_0000u64;

        let mut client_buf = vec![0u8; 0x100];
        let mut got_buf = vec![0u8; 0x100];

        let stats = pt
            .apply_export_patches(
                0,
                &malloc_exp,
                shim_malloc,
                shared_start,
                |idx| (idx == 1).then_some(client_base),
                |va, value| {
                    if va >= client_base && va + 8 <= client_base + 0x100 {
                        let off = (va - client_base) as usize;
                        client_buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
                        Ok(true)
                    } else if va >= got_page_base && va + 8 <= got_page_base + 0x100 {
                        let off = (va - got_page_base) as usize;
                        got_buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                },
            )
            .unwrap();

        assert_eq!(stats.client_sites_patched, 2);
        assert_eq!(stats.got_sites_patched, 1);
        assert_eq!(stats.skipped_unmapped, 0);

        let read_u64 = |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        // Client auth slot at +0x10: plain shim VA (PAC stripped)
        assert_eq!(read_u64(&client_buf, 0x10), shim_malloc);
        // Client regular slot at +0x18: shim + large v4 addend 0x1234 | high8=0x04 << 56
        assert_eq!(
            read_u64(&client_buf, 0x18),
            (shim_malloc + 0x1234) | (0x04u64 << 56)
        );
        // Shared GOT slot at +0x40: plain shim VA
        assert_eq!(read_u64(&got_buf, 0x40), shim_malloc);
    }

    #[test]
    fn patches_v3_client_and_got_locations() {
        let shared_start = 0x1_8000_0000u64;
        let client_base = 0x1_9000_0000u64;
        let got_page_base = 0x1_a000_0000u64;
        let table_va = 0x2_0000_0000u64;

        let blob = build_patch_table(PatchTableVersion::V3, table_va);
        let pt = PatchTable::parse(&blob, table_va).unwrap();
        assert_eq!(pt.header().version, PatchTableVersion::V3);

        let malloc_exp = pt.find_export_by_name(0, "_malloc").unwrap().unwrap();
        let shim_malloc = 0x0000_1234_5678_0000u64;

        let mut client_buf = vec![0u8; 0x100];
        let mut got_buf = vec![0u8; 0x100];
        let stats = pt
            .apply_export_patches(
                0,
                &malloc_exp,
                shim_malloc,
                shared_start,
                |idx| (idx == 1).then_some(client_base),
                |va, value| {
                    if va >= client_base && va + 8 <= client_base + 0x100 {
                        let off = (va - client_base) as usize;
                        client_buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
                        Ok(true)
                    } else if va >= got_page_base && va + 8 <= got_page_base + 0x100 {
                        let off = (va - got_page_base) as usize;
                        got_buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                },
            )
            .unwrap();

        assert_eq!(stats.client_sites_patched, 2);
        assert_eq!(stats.got_sites_patched, 1);
        let read_u64 = |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        assert_eq!(read_u64(&client_buf, 0x10), shim_malloc);
        assert_eq!(
            read_u64(&client_buf, 0x18),
            (shim_malloc + 16) | (0x04u64 << 56)
        );
        assert_eq!(read_u64(&got_buf, 0x40), shim_malloc);
    }

    #[test]
    fn batch_apply_image_patches_v4_and_v3() {
        let shared_start = 0x1_8000_0000u64;
        let client_base = 0x1_9000_0000u64;
        let got_page_base = 0x1_a000_0000u64;
        let table_va = 0x2_0000_0000u64;
        let shim_malloc = 0x0000_1234_5678_0000u64;
        let shim_free = 0x0000_1234_5678_9abc_u64;

        for version in [PatchTableVersion::V4, PatchTableVersion::V3] {
            let blob = build_patch_table(version, table_va);
            let pt = PatchTable::parse(&blob, table_va).unwrap();
            let mut client_buf = vec![0u8; 0x100];
            let mut got_buf = vec![0u8; 0x100];

            let stats = pt
                .apply_image_patches(
                    0,
                    shared_start,
                    |name| match name {
                        "_malloc" => Some(shim_malloc),
                        "_free" => Some(shim_free),
                        _ => None,
                    },
                    |idx| (idx == 1).then_some(client_base),
                    |va, value| {
                        if va >= client_base && va + 8 <= client_base + 0x100 {
                            let off = (va - client_base) as usize;
                            client_buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
                            Ok(true)
                        } else if va >= got_page_base && va + 8 <= got_page_base + 0x100 {
                            let off = (va - got_page_base) as usize;
                            got_buf[off..off + 8].copy_from_slice(&value.to_le_bytes());
                            Ok(true)
                        } else {
                            Ok(false)
                        }
                    },
                )
                .unwrap();

            assert_eq!(stats.client_sites_patched, 3);
            assert_eq!(stats.got_sites_patched, 1);
            assert_eq!(stats.skipped_unmapped, 0);

            let read_u64 =
                |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
            let expected_addend = if version == PatchTableVersion::V4 {
                0x1234
            } else {
                16
            };
            assert_eq!(read_u64(&client_buf, 0x10), shim_malloc);
            assert_eq!(
                read_u64(&client_buf, 0x18),
                (shim_malloc + expected_addend) | (0x04u64 << 56)
            );
            assert_eq!(read_u64(&client_buf, 0x20), shim_free);
            assert_eq!(read_u64(&got_buf, 0x40), shim_malloc);
        }
    }
}
