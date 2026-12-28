//! Slide Info v5 (`DYLD_CACHE_SLIDE_V5`) parser and chained-pointer rebaser.
//!
//! Matches Apple's `dyld_cache_slide_info5` and `dyld_cache_slide_pointer5`
//! (`dyld_chained_ptr_arm64e_shared_cache_rebase` / `_auth_rebase`).
//!
//! Because arm64e pointer authentication is inert on arm64 Linux userland (no
//! kernel PAC keys), authenticated pointers are decoded to plain unwrapped 64-bit
//! virtual addresses (`value_add + runtimeOffset + slide`), while regular
//! pointers retain their `high8 << 56` tag byte.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::error::{Error, Result};
use crate::raw::View;

/// `dyld_cache_slide_info5::version`.
pub const DYLD_CACHE_SLIDE_V5: u32 = 5;

/// `page_starts[i]` sentinel indicating the page contains no slide chains.
pub const DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE: u16 = 0xffff;

/// Size of the fixed header before `page_starts[]` (includes 4-byte alignment
/// padding before `uint64_t value_add`).
pub const SLIDE_INFO_V5_HEADER_SIZE: usize = 24;

/// Stride of `SlidePointerV5::next` in bytes.
const POINTER_STRIDE: usize = 8;

/// 34-bit mask for `runtimeOffset`.
const RUNTIME_OFFSET_MASK: u64 = (1u64 << 34) - 1;

/// Parsed `dyld_cache_slide_info5` table for one writable cache mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlideInfoV5 {
    pub version: u32,
    pub page_size: u32,
    pub page_starts_count: u32,
    pub value_add: u64,
    pub page_starts: Vec<u16>,
}

impl SlideInfoV5 {
    /// Parse a `dyld_cache_slide_info5` blob from a subcache's `__LINKEDIT`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < SLIDE_INFO_V5_HEADER_SIZE {
            return Err(Error::Truncated {
                what: "dyld_cache_slide_info5",
            });
        }
        let view = View::new(bytes);
        let version = view.u32(0x00)?;
        if version != DYLD_CACHE_SLIDE_V5 {
            return Err(Error::UnknownFixup {
                format: "dyld_cache_slide_info",
                value: version,
            });
        }
        let page_size = view.u32(0x04)?;
        if page_size < 4096 || !page_size.is_power_of_two() {
            return Err(Error::Custom("invalid slide_info5 page_size"));
        }
        let page_starts_count = view.u32(0x08)?;
        // +0x0c is 4 bytes of C struct alignment padding before uint64_t value_add.
        let value_add = view.u64(0x10)?;

        let count = page_starts_count as usize;
        let table_bytes = count.checked_mul(2).ok_or(Error::Truncated {
            what: "dyld_cache_slide_info5.page_starts",
        })?;
        let end = SLIDE_INFO_V5_HEADER_SIZE
            .checked_add(table_bytes)
            .ok_or(Error::Truncated {
                what: "dyld_cache_slide_info5.page_starts",
            })?;
        if end > bytes.len() {
            return Err(Error::Truncated {
                what: "dyld_cache_slide_info5.page_starts",
            });
        }

        let mut page_starts = Vec::with_capacity(count);
        for i in 0..count {
            page_starts.push(view.u16(SLIDE_INFO_V5_HEADER_SIZE + i * 2)?);
        }

        Ok(Self {
            version,
            page_size,
            page_starts_count,
            value_add,
            page_starts,
        })
    }

    pub fn page_count(&self) -> usize {
        self.page_starts.len()
    }
}

/// On-disk `union dyld_cache_slide_pointer5` entry.
///
/// Bit layout (from Apple's `mach-o/fixup-chains.h`):
/// - Regular (`auth == 0`):
///   `[0..34) runtimeOffset | [34..42) high8 | [42..52) unused | [52..63) next | [63] auth=0`
/// - Authenticated (`auth == 1`):
///   `[0..34) runtimeOffset | [34..50) diversity | [50] addrDiv | [51] keyIsData | [52..63) next | [63] auth=1`
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlidePointerV5(pub u64);

impl SlidePointerV5 {
    /// Encode a regular (non-PAC) Slide v5 chained pointer.
    pub const fn encode_regular(runtime_offset: u64, high8: u8, next: u16) -> Self {
        let raw = (runtime_offset & RUNTIME_OFFSET_MASK)
            | ((high8 as u64) << 34)
            | (((next as u64) & 0x7ff) << 52);
        Self(raw)
    }

    /// Encode an authenticated (PAC) Slide v5 chained pointer.
    pub const fn encode_auth(
        runtime_offset: u64,
        diversity: u16,
        addr_div: bool,
        key_is_data: bool,
        next: u16,
    ) -> Self {
        let raw = (runtime_offset & RUNTIME_OFFSET_MASK)
            | ((diversity as u64) << 34)
            | ((addr_div as u64) << 50)
            | ((key_is_data as u64) << 51)
            | (((next as u64) & 0x7ff) << 52)
            | (1u64 << 63);
        Self(raw)
    }

    /// True if this slot carries arm64e pointer-authentication metadata.
    pub const fn is_auth(self) -> bool {
        (self.0 >> 63) != 0
    }

    /// Offset from `value_add` to the target within the shared cache (34 bits).
    pub const fn runtime_offset(self) -> u64 {
        self.0 & RUNTIME_OFFSET_MASK
    }

    /// Delta in 8-byte units to the next chained pointer on the same page (`0` ends chain).
    pub const fn next(self) -> u16 {
        ((self.0 >> 52) & 0x7ff) as u16
    }

    /// Top 8 tag bits for a regular pointer (`!is_auth()`).
    pub const fn high8(self) -> u8 {
        ((self.0 >> 34) & 0xff) as u8
    }

    /// 16-bit PAC diversity salt for an authenticated pointer (`is_auth()`).
    pub const fn diversity(self) -> u16 {
        ((self.0 >> 34) & 0xffff) as u16
    }

    /// Address-diversity bit for an authenticated pointer (`is_auth()`).
    pub const fn addr_div(self) -> bool {
        ((self.0 >> 50) & 1) != 0
    }

    /// Key selector for an authenticated pointer (`false` => IA, `true` => DA).
    pub const fn key_is_data(self) -> bool {
        ((self.0 >> 51) & 1) != 0
    }

    /// Decode to a plain unwrapped 64-bit VA (PAC auth metadata stripped).
    pub const fn decode(self, value_add: u64, slide: u64) -> u64 {
        let target = value_add
            .wrapping_add(self.runtime_offset())
            .wrapping_add(slide);
        if self.is_auth() {
            target
        } else {
            target | ((self.high8() as u64) << 56)
        }
    }
}

/// Summary of work performed while rebasing Slide Info v5 pages.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SlideRebaseStats {
    pub pages_rebased: usize,
    pub pointers_rebased: usize,
    pub auth_pointers_stripped: usize,
}

/// Rebase a single page in-place using Slide Info v5.
///
/// `page_start` is the initial byte offset from the start of `page` (or
/// [`DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE`] if the page has no chains).
///
/// Note: rebasing overwrites the encoded chain links in place and MUST only be
/// executed once per page; callers doing incremental/on-demand rebasing should
/// guard pages with [`SlideBitmap`].
pub fn rebase_page_v5(
    page: &mut [u8],
    page_start: u16,
    value_add: u64,
    slide: u64,
) -> Result<SlideRebaseStats> {
    if page_start == DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE {
        return Ok(SlideRebaseStats::default());
    }

    let mut offset = usize::from(page_start);
    if !offset.is_multiple_of(POINTER_STRIDE) {
        return Err(Error::Custom(
            "slide_info5 page_start is not 8-byte aligned",
        ));
    }

    let mut stats = SlideRebaseStats {
        pages_rebased: 1,
        pointers_rebased: 0,
        auth_pointers_stripped: 0,
    };

    loop {
        let end = offset
            .checked_add(POINTER_STRIDE)
            .ok_or(Error::Custom("slide_info5 offset overflow"))?;
        if end > page.len() {
            return Err(Error::OutOfBounds {
                addr: offset as u64,
                len: POINTER_STRIDE,
            });
        }

        let raw = u64::from_le_bytes(page[offset..end].try_into().unwrap());
        let ptr = SlidePointerV5(raw);
        let decoded = ptr.decode(value_add, slide);
        page[offset..end].copy_from_slice(&decoded.to_le_bytes());

        stats.pointers_rebased += 1;
        if ptr.is_auth() {
            stats.auth_pointers_stripped += 1;
        }

        let delta = usize::from(ptr.next());
        if delta == 0 {
            break;
        }
        let byte_delta = delta
            .checked_mul(POINTER_STRIDE)
            .ok_or(Error::Custom("slide_info5 chain stride overflow"))?;
        offset = offset
            .checked_add(byte_delta)
            .ok_or(Error::Custom("slide_info5 chain offset overflow"))?;
    }

    Ok(stats)
}

/// Rebase a range of pages `page_range` within a contiguous writable mapping
/// buffer. Supports both on-demand page-range rebasing and eager full-mapping
/// rebasing.
pub fn rebase_page_range_v5(
    mapping_bytes: &mut [u8],
    info: &SlideInfoV5,
    page_range: Range<usize>,
    slide: u64,
) -> Result<SlideRebaseStats> {
    let page_size = info.page_size as usize;
    let end_page = page_range.end.min(info.page_starts.len());
    let mut total = SlideRebaseStats::default();

    for page_idx in page_range.start..end_page {
        let page_start = info.page_starts[page_idx];
        if page_start == DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE {
            continue;
        }
        let byte_start = page_idx.checked_mul(page_size).ok_or(Error::OutOfBounds {
            addr: page_idx as u64,
            len: page_size,
        })?;
        let byte_end = byte_start
            .checked_add(page_size)
            .ok_or(Error::OutOfBounds {
                addr: byte_start as u64,
                len: page_size,
            })?;
        if byte_end > mapping_bytes.len() {
            return Err(Error::OutOfBounds {
                addr: byte_start as u64,
                len: page_size,
            });
        }

        let s = rebase_page_v5(
            &mut mapping_bytes[byte_start..byte_end],
            page_start,
            info.value_add,
            slide,
        )?;
        total.pages_rebased += s.pages_rebased;
        total.pointers_rebased += s.pointers_rebased;
        total.auth_pointers_stripped += s.auth_pointers_stripped;
    }

    Ok(total)
}

/// Eagerly rebase every page of a writable mapping covered by `info`.
pub fn rebase_mapping_v5(
    mapping_bytes: &mut [u8],
    info: &SlideInfoV5,
    slide: u64,
) -> Result<SlideRebaseStats> {
    rebase_page_range_v5(mapping_bytes, info, 0..info.page_starts.len(), slide)
}

/// Compact 1-bit-per-page tracker ensuring every Slide v5 page is rebased at
/// most once (idempotent on-demand or eager rebasing).
#[derive(Clone, Debug)]
pub struct SlideBitmap {
    bits: Vec<u64>,
    page_count: usize,
}

impl SlideBitmap {
    pub fn new(page_count: usize) -> Self {
        let words = page_count.div_ceil(64);
        Self {
            bits: vec![0u64; words],
            page_count,
        }
    }

    pub fn is_rebased(&self, page_idx: usize) -> bool {
        if page_idx >= self.page_count {
            return true;
        }
        (self.bits[page_idx / 64] >> (page_idx % 64)) & 1 != 0
    }

    /// Marks `page_idx` as rebased. Returns `true` if it was NOT previously
    /// marked (caller should rebase it), `false` if already rebased.
    pub fn mark_rebased(&mut self, page_idx: usize) -> bool {
        if page_idx >= self.page_count {
            return false;
        }
        let word = &mut self.bits[page_idx / 64];
        let mask = 1u64 << (page_idx % 64);
        if (*word & mask) != 0 {
            false
        } else {
            *word |= mask;
            true
        }
    }

    pub fn rebased_count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_slide_info_v5(page_size: u32, value_add: u64, page_starts: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(SLIDE_INFO_V5_HEADER_SIZE + page_starts.len() * 2);
        out.extend_from_slice(&DYLD_CACHE_SLIDE_V5.to_le_bytes());
        out.extend_from_slice(&page_size.to_le_bytes());
        out.extend_from_slice(&(page_starts.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // pad
        out.extend_from_slice(&value_add.to_le_bytes());
        for &ps in page_starts {
            out.extend_from_slice(&ps.to_le_bytes());
        }
        out
    }

    #[test]
    fn decodes_and_rebases_auth_and_regular_v5_chains() {
        let value_add = 0x1_8000_0000u64;
        let page_size = 16384u32;

        // 3 pages:
        //   page 0: chain starting at byte 0x10 -> 0x20 (+2*8) -> 0x48 (+5*8) -> end
        //   page 1: NO_REBASE
        //   page 2: single auth pointer at byte 0x00
        let raw_info = build_slide_info_v5(
            page_size,
            value_add,
            &[0x10, DYLD_CACHE_SLIDE_V5_PAGE_ATTR_NO_REBASE, 0x00],
        );
        let info = SlideInfoV5::parse(&raw_info).unwrap();
        assert_eq!(info.version, 5);
        assert_eq!(info.page_size, 16384);
        assert_eq!(info.value_add, value_add);
        assert_eq!(info.page_starts.len(), 3);

        let mut mem = vec![0u8; 3 * page_size as usize];

        // Page 0, slot 0x10: regular pointer, runtimeOffset=0x48_7000, high8=0, next=2 (+16 bytes -> 0x20)
        let p0 = SlidePointerV5::encode_regular(0x48_7000, 0x00, 2);
        assert!(!p0.is_auth());
        assert_eq!(p0.runtime_offset(), 0x48_7000);
        assert_eq!(p0.high8(), 0);
        assert_eq!(p0.next(), 2);
        mem[0x10..0x18].copy_from_slice(&p0.0.to_le_bytes());

        // Page 0, slot 0x20: auth pointer (IA key, addrDiv=1, diversity=0x1234), runtimeOffset=0x12_3450, next=5 (+40 bytes -> 0x48)
        let p1 = SlidePointerV5::encode_auth(0x12_3450, 0x1234, true, false, 5);
        assert!(p1.is_auth());
        assert_eq!(p1.diversity(), 0x1234);
        assert!(p1.addr_div());
        assert!(!p1.key_is_data());
        assert_eq!(p1.next(), 5);
        mem[0x20..0x28].copy_from_slice(&p1.0.to_le_bytes());

        // Page 0, slot 0x48: regular pointer with high8=0x80 (tagged/ObjC metadata), runtimeOffset=0x2_0000_0000, next=0
        let p2 = SlidePointerV5::encode_regular(0x2_0000_0000, 0x80, 0);
        assert!(!p2.is_auth());
        assert_eq!(p2.high8(), 0x80);
        assert_eq!(p2.next(), 0);
        mem[0x48..0x50].copy_from_slice(&p2.0.to_le_bytes());

        // Page 1: untouched sentinel value
        let p1_sentinel = 0xdead_beef_cafe_babeu64;
        mem[16384..16392].copy_from_slice(&p1_sentinel.to_le_bytes());

        // Page 2, slot 0x00: auth pointer (DA key, addrDiv=0, diversity=0xabcd), runtimeOffset=0x1_0000_0010, next=0
        let p3 = SlidePointerV5::encode_auth(0x1_0000_0010, 0xabcd, false, true, 0);
        assert!(p3.is_auth());
        assert!(p3.key_is_data());
        mem[2 * 16384..2 * 16384 + 8].copy_from_slice(&p3.0.to_le_bytes());

        let stats = rebase_mapping_v5(&mut mem, &info, 0).unwrap();
        assert_eq!(stats.pages_rebased, 2);
        assert_eq!(stats.pointers_rebased, 4);
        assert_eq!(stats.auth_pointers_stripped, 2);

        let read_u64 = |off: usize| u64::from_le_bytes(mem[off..off + 8].try_into().unwrap());
        // Regular pointer decoded cleanly
        assert_eq!(read_u64(0x10), 0x1_8048_7000);
        // Auth pointer decoded with PAC bits completely stripped
        assert_eq!(read_u64(0x20), 0x1_8012_3450);
        // Regular pointer with high8 preserved in top byte
        assert_eq!(read_u64(0x48), 0x8000_0003_8000_0000);
        // Page 1 untouched
        assert_eq!(read_u64(16384), p1_sentinel);
        // Page 2 auth pointer stripped cleanly
        assert_eq!(read_u64(2 * 16384), 0x2_8000_0010);
    }

    #[test]
    fn on_demand_page_range_and_bitmap_are_idempotent() {
        let info = SlideInfoV5::parse(&build_slide_info_v5(16384, 0x1_8000_0000, &[0x00, 0x00]))
            .unwrap();
        let mut mem = vec![0u8; 32768];
        let ptr = SlidePointerV5::encode_auth(0x5000, 0x7777, true, true, 0);
        mem[0..8].copy_from_slice(&ptr.0.to_le_bytes());
        mem[16384..16392].copy_from_slice(&ptr.0.to_le_bytes());

        let mut bitmap = SlideBitmap::new(2);
        // Rebase only page 0 on demand
        assert!(bitmap.mark_rebased(0));
        let s0 = rebase_page_range_v5(&mut mem, &info, 0..1, 0).unwrap();
        assert_eq!(s0.pages_rebased, 1);
        assert_eq!(
            u64::from_le_bytes(mem[0..8].try_into().unwrap()),
            0x1_8000_5000
        );
        // Page 1 is still encoded until requested
        assert_eq!(
            u64::from_le_bytes(mem[16384..16392].try_into().unwrap()),
            ptr.0
        );
        // Second mark on page 0 returns false (idempotent)
        assert!(!bitmap.mark_rebased(0));
        assert_eq!(bitmap.rebased_count(), 1);
    }

    #[test]
    fn rejects_misaligned_or_oob_chain() {
        let mut page = vec![0u8; 16384];
        assert!(rebase_page_v5(&mut page, 4, 0x1_8000_0000, 0).is_err());

        // Chain jumping past end of page
        let oob = SlidePointerV5::encode_regular(0x100, 0, 2047);
        page[16376..16384].copy_from_slice(&oob.0.to_le_bytes());
        assert!(matches!(
            rebase_page_v5(&mut page, 16376, 0x1_8000_0000, 0),
            Err(Error::OutOfBounds { .. })
        ));
    }
}
