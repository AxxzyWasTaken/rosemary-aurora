//! In-cache Mach-O image indexing, header parsing, and export trie lookup.
//!
//! Unlike standalone Mach-O files on disk, images inside a split `dyld_shared_cache`
//! have their `__TEXT`, `__DATA`/`__AUTH`, and `__LINKEDIT` segments placed in
//! separate subcache mappings. This module parses load commands directly from an
//! image's mapped Mach-O header, resolves its export trie VA via
//! `linkedit.vmaddr + (trie_off - linkedit.fileoff)`, and performs O(symbol.len())
//! single-symbol trie lookups with `LC_REEXPORT_DYLIB` and trie-reexport following.

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::dsc::header::DscImageTextInfo;
use crate::error::{Error, Result};
use crate::exports::{Export, ExportKind, ExportValue};
use crate::image::DependencyKind;
use crate::raw::{Cursor, View, Word};
use crate::spec::constants as c;

/// Guardrails matching `machish::image` and `machish::namespace`.
const MAX_LOAD_COMMANDS: u32 = 4096;
const MAX_TRIE_DEPTH: usize = 128;
pub const MAX_REEXPORT_DEPTH: usize = 16;

/// One `LC_SEGMENT_64` parsed from a mapped DSC Mach-O header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscImageSegment {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub maxprot: u32,
    pub initprot: u32,
}

impl DscImageSegment {
    pub fn contains(&self, va: u64) -> bool {
        va >= self.vmaddr && va.wrapping_sub(self.vmaddr) < self.vmsize
    }

    pub fn is_writable(&self) -> bool {
        (self.initprot as i32 & c::VM_PROT_WRITE) != 0
            || (self.maxprot as i32 & c::VM_PROT_WRITE) != 0
    }
}

/// One dependent dylib command (`LC_LOAD_DYLIB`, `LC_REEXPORT_DYLIB`, etc.)
/// recorded in a DSC image, in 1-based ordinal order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscImageDep {
    pub install_name: String,
    pub kind: DependencyKind,
}

/// Mapped VA range of an image's export trie inside `__LINKEDIT`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DscExportsTrieLoc {
    pub va: u64,
    pub size: usize,
}

/// Initializer section encoding found inside a DSC Mach-O image.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DscInitKind {
    /// `S_INIT_FUNC_OFFSETS` (`__TEXT.__init_offsets`): `u32` offsets from `__TEXT` base.
    InitOffsets,
    /// `S_MOD_INIT_FUNC_POINTERS` (`__DATA*.__mod_init_func`): `u64` function pointers.
    ModInitFuncPointers,
}

/// One initializer section (`S_INIT_FUNC_OFFSETS` or `S_MOD_INIT_FUNC_POINTERS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DscInitSection {
    pub kind: DscInitKind,
    pub vmaddr: u64,
    pub size: u64,
}

/// Thread-local variable layout parsed from a DSC image's Mach-O sections
/// (`S_THREAD_LOCAL_REGULAR`, `S_THREAD_LOCAL_ZEROFILL`,
/// `S_THREAD_LOCAL_VARIABLES`, `S_THREAD_LOCAL_INIT_FUNCTION_POINTERS`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DscTlvInfo {
    /// `(vmaddr, size)` of every `S_THREAD_LOCAL_VARIABLES` (`__thread_vars`) section.
    pub thread_vars: Vec<(u64, u64)>,
    /// `(vmaddr, size)` of `S_THREAD_LOCAL_REGULAR` (`__thread_data`), if any.
    pub initial_va: u64,
    pub initial_size: u64,
    /// Total TLS block size (`__thread_data` + `__thread_bss` with alignment).
    pub total_size: u64,
    /// Alignment exponent (`1 << align`).
    pub align: u32,
    /// `(vmaddr, size)` of `S_THREAD_LOCAL_INIT_FUNCTION_POINTERS` (`__thread_init`), if any.
    pub init_sections: Vec<(u64, u64)>,
}

/// Load-command summary parsed directly from a mapped DSC Mach-O header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DscMachOInfo {
    pub load_address: u64,
    pub cputype: i32,
    pub cpusubtype: i32,
    pub filetype: u32,
    pub flags: u32,
    pub install_name: Option<String>,
    pub text_vmaddr: u64,
    pub text_vmsize: u64,
    pub linkedit_vmaddr: u64,
    pub linkedit_vmsize: u64,
    pub linkedit_fileoff: u64,
    pub segments: Vec<DscImageSegment>,
    pub init_sections: Vec<DscInitSection>,
    pub tlv: DscTlvInfo,
    pub dependencies: Vec<DscImageDep>,
    pub reexports: Vec<String>,
    pub exports_trie: Option<DscExportsTrieLoc>,
}

impl DscMachOInfo {
    /// Parse a DSC Mach-O header from mapped header bytes starting at
    /// `load_address` (must cover at least `32 + sizeofcmds` bytes).
    pub fn parse(header_bytes: &[u8], load_address: u64) -> Result<Self> {
        if header_bytes.len() < c::MACH_HEADER_64_SIZE {
            return Err(Error::Truncated {
                what: "dsc mach_header_64",
            });
        }
        let view = View::new(header_bytes);
        let magic = view.u32(0)?;
        if magic != c::MH_MAGIC_64 {
            return Err(Error::BadMagic(magic));
        }
        let cputype = view.i32(4)?;
        let cpusubtype = view.i32(8)?;
        let filetype = view.u32(12)?;
        let ncmds = view.u32(16)?;
        let sizeofcmds = view.u32(20)? as usize;
        let flags = view.u32(24)?;

        if ncmds > MAX_LOAD_COMMANDS {
            return Err(Error::TooDeep("dsc mach-o load command count"));
        }
        let cmds_end = c::MACH_HEADER_64_SIZE
            .checked_add(sizeofcmds)
            .ok_or(Error::BadLoadCommand {
                why: "sizeofcmds overflow",
            })?;
        if cmds_end > header_bytes.len() {
            return Err(Error::Truncated {
                what: "dsc mach-o load commands",
            });
        }

        let mut install_name = None;
        let mut text_vmaddr = load_address;
        let mut text_vmsize = 0u64;
        let mut linkedit: Option<(u64, u64, u64)> = None;
        let mut segments = Vec::new();
        let mut init_sections = Vec::new();
        let mut tlv = DscTlvInfo::default();
        let mut tlv_data: Option<(u64, u64, u32)> = None;
        let mut tlv_bss: Option<(u64, u64, u32)> = None;
        let mut dependencies = Vec::new();
        let mut reexports = Vec::new();
        let mut exports_trie_cmd: Option<(u32, u32)> = None;
        let mut dyld_info_exports: Option<(u32, u32)> = None;

        let mut off = c::MACH_HEADER_64_SIZE;
        for _ in 0..ncmds {
            if off + c::LOAD_COMMAND_SIZE > cmds_end {
                return Err(Error::BadLoadCommand {
                    why: "command header past sizeofcmds",
                });
            }
            let cmd = view.u32(off)?;
            let cmdsize = view.u32(off + 4)? as usize;
            if cmdsize < c::LOAD_COMMAND_SIZE || !cmdsize.is_multiple_of(8) || off + cmdsize > cmds_end
            {
                return Err(Error::BadLoadCommand {
                    why: "malformed cmdsize in dsc mach-o",
                });
            }

            match cmd {
                c::LC_SEGMENT_64 => {
                    if cmdsize < c::SEGMENT_COMMAND_64_SIZE {
                        return Err(Error::BadLoadCommand {
                            why: "dsc segment command too small",
                        });
                    }
                    let name = view.fixed_str(off + 8, 16)?.to_string();
                    let vmaddr = view.u64(off + 24)?;
                    let vmsize = view.u64(off + 32)?;
                    let fileoff = view.u64(off + 40)?;
                    let filesize = view.u64(off + 48)?;
                    let maxprot = view.u32(off + 56)?;
                    let initprot = view.u32(off + 60)?;
                    let nsects = view.u32(off + 64)? as usize;

                    if name == "__TEXT" {
                        text_vmaddr = vmaddr;
                        text_vmsize = vmsize;
                    } else if name == "__LINKEDIT" {
                        linkedit = Some((vmaddr, vmsize, fileoff));
                    }
                    let mut sec_off = off + c::SEGMENT_COMMAND_64_SIZE;
                    for _ in 0..nsects {
                        if sec_off + c::SECTION_64_SIZE > off + cmdsize {
                            break;
                        }
                        let sec_addr = view.u64(sec_off + 32)?;
                        let sec_size = view.u64(sec_off + 40)?;
                        let sec_align = view.u32(sec_off + 52)?;
                        let sec_flags = view.u32(sec_off + 64)?;
                        let sec_type = (sec_flags & c::SECTION_TYPE) as u8;
                        if sec_size > 0 {
                            match sec_type {
                                c::S_INIT_FUNC_OFFSETS => {
                                    init_sections.push(DscInitSection {
                                        kind: DscInitKind::InitOffsets,
                                        vmaddr: sec_addr,
                                        size: sec_size,
                                    });
                                }
                                c::S_MOD_INIT_FUNC_POINTERS => {
                                    init_sections.push(DscInitSection {
                                        kind: DscInitKind::ModInitFuncPointers,
                                        vmaddr: sec_addr,
                                        size: sec_size,
                                    });
                                }
                                c::S_THREAD_LOCAL_VARIABLES => {
                                    tlv.thread_vars.push((sec_addr, sec_size));
                                }
                                c::S_THREAD_LOCAL_REGULAR => {
                                    tlv_data = Some((sec_addr, sec_size, sec_align));
                                }
                                c::S_THREAD_LOCAL_ZEROFILL => {
                                    tlv_bss = Some((sec_addr, sec_size, sec_align));
                                }
                                c::S_THREAD_LOCAL_INIT_FUNCTION_POINTERS => {
                                    tlv.init_sections.push((sec_addr, sec_size));
                                }
                                _ => {}
                            }
                        }
                        sec_off += c::SECTION_64_SIZE;
                    }
                    segments.push(DscImageSegment {
                        name,
                        vmaddr,
                        vmsize,
                        fileoff,
                        filesize,
                        maxprot,
                        initprot,
                    });
                }
                c::LC_ID_DYLIB => {
                    install_name = Some(parse_dylib_name(&view, off, cmdsize)?);
                }
                c::LC_LOAD_DYLIB
                | c::LC_LOAD_WEAK_DYLIB
                | c::LC_REEXPORT_DYLIB
                | c::LC_LOAD_UPWARD_DYLIB => {
                    let name = parse_dylib_name(&view, off, cmdsize)?;
                    let kind = match cmd {
                        c::LC_LOAD_DYLIB => DependencyKind::Load,
                        c::LC_LOAD_WEAK_DYLIB => DependencyKind::Weak,
                        c::LC_REEXPORT_DYLIB => {
                            reexports.push(name.clone());
                            DependencyKind::Reexport
                        }
                        c::LC_LOAD_UPWARD_DYLIB => DependencyKind::Upward,
                        _ => unreachable!(),
                    };
                    dependencies.push(DscImageDep {
                        install_name: name,
                        kind,
                    });
                }
                c::LC_DYLD_EXPORTS_TRIE if cmdsize >= 16 => {
                    let dataoff = view.u32(off + 8)?;
                    let datasize = view.u32(off + 12)?;
                    if datasize > 0 {
                        exports_trie_cmd = Some((dataoff, datasize));
                    }
                }
                c::LC_DYLD_INFO | c::LC_DYLD_INFO_ONLY if cmdsize >= 48 => {
                    let export_off = view.u32(off + 40)?;
                    let export_size = view.u32(off + 44)?;
                    if export_size > 0 {
                        dyld_info_exports = Some((export_off, export_size));
                    }
                }
                _ => {}
            }

            off += cmdsize;
        }

        match (tlv_data, tlv_bss) {
            (Some((d_va, d_sz, d_al)), Some((b_va, b_sz, b_al))) => {
                tlv.initial_va = d_va;
                tlv.initial_size = d_sz;
                let end = b_va.saturating_add(b_sz);
                tlv.total_size = end.saturating_sub(d_va).max(d_sz.saturating_add(b_sz));
                tlv.align = d_al.max(b_al);
            }
            (Some((d_va, d_sz, d_al)), None) => {
                tlv.initial_va = d_va;
                tlv.initial_size = d_sz;
                tlv.total_size = d_sz;
                tlv.align = d_al;
            }
            (None, Some((_b_va, b_sz, b_al))) => {
                tlv.total_size = b_sz;
                tlv.align = b_al;
            }
            (None, None) => {}
        }

        let (linkedit_vmaddr, linkedit_vmsize, linkedit_fileoff) = linkedit.unwrap_or((0, 0, 0));
        let slide = load_address.wrapping_sub(text_vmaddr);
        let exports_trie = exports_trie_cmd.or(dyld_info_exports).and_then(|(dataoff, datasize)| {
            let (_, _, le_fileoff) = linkedit?;
            let off_in_linkedit = u64::from(dataoff).checked_sub(le_fileoff)?;
            let va = linkedit_vmaddr
                .wrapping_add(slide)
                .wrapping_add(off_in_linkedit);
            Some(DscExportsTrieLoc {
                va,
                size: datasize as usize,
            })
        });

        Ok(Self {
            load_address,
            cputype,
            cpusubtype,
            filetype,
            flags,
            install_name,
            text_vmaddr,
            text_vmsize,
            linkedit_vmaddr,
            linkedit_vmsize,
            linkedit_fileoff,
            segments,
            init_sections,
            tlv,
            dependencies,
            reexports,
            exports_trie,
        })
    }
}

fn parse_dylib_name(view: &View<'_>, cmd_off: usize, cmdsize: usize) -> Result<String> {
    if cmdsize < 24 {
        return Err(Error::BadLoadCommand {
            why: "dylib command too small",
        });
    }
    let name_off = view.u32(cmd_off + 8)? as usize;
    if name_off >= cmdsize {
        return Err(Error::BadLoadCommand {
            why: "dylib name offset past cmdsize",
        });
    }
    let sub = view.subview(cmd_off + name_off, cmdsize - name_off, "dylib name")?;
    Ok(sub.cstr(0)?.to_string())
}

/// O(symbol.len()) single-symbol lookup directly in a Mach-O export trie.
///
/// Avoids allocating the entire export table (which can contain tens of
/// thousands of symbols per framework in a shared cache).
pub fn lookup_export_trie(trie: &[u8], image_base: Word, symbol: &str) -> Result<Option<Export>> {
    if trie.is_empty() || symbol.is_empty() {
        return Ok(None);
    }
    let view = View::new(trie);
    let target = symbol.as_bytes();
    let mut node_off = 0usize;
    let mut matched = 0usize;

    for _depth in 0..=MAX_TRIE_DEPTH {
        let mut cur = Cursor::at(view, node_off);
        let terminal_size = cur.uleb128()?;
        let terminal_size = usize::try_from(terminal_size).map_err(|_| Error::Truncated {
            what: "export trie node",
        })?;
        let children_at = cur
            .pos()
            .checked_add(terminal_size)
            .ok_or(Error::Truncated {
                what: "export trie node",
            })?;
        if children_at > trie.len() {
            return Err(Error::Truncated {
                what: "export trie node",
            });
        }

        if matched == target.len() {
            if terminal_size == 0 {
                return Ok(None);
            }
            return parse_terminal(&mut cur, symbol, image_base);
        }

        let mut cur = Cursor::at(view, children_at);
        let nchildren = cur.u8()?;
        let rest = &target[matched..];
        let mut next_node = None;

        for _ in 0..nchildren {
            let label = cur.cstr()?.as_bytes();
            let child = cur.uleb128()?;
            let child = usize::try_from(child).map_err(|_| Error::Truncated {
                what: "export trie child",
            })?;
            if child >= trie.len() {
                return Err(Error::Truncated {
                    what: "export trie child",
                });
            }
            if !label.is_empty() && rest.starts_with(label) {
                matched += label.len();
                next_node = Some(child);
                break;
            }
        }

        match next_node {
            Some(child) => node_off = child,
            None => return Ok(None),
        }
    }

    Err(Error::TooDeep("export trie"))
}

fn parse_terminal(cur: &mut Cursor<'_>, name: &str, image_base: Word) -> Result<Option<Export>> {
    let flags = cur.uleb128()?;
    let flags = u32::try_from(flags).map_err(|_| Error::UnknownFixup {
        format: "export trie",
        value: u32::MAX,
    })?;

    let kind = match flags & c::EXPORT_SYMBOL_FLAGS_KIND_MASK {
        c::EXPORT_SYMBOL_FLAGS_KIND_REGULAR => ExportKind::Regular,
        c::EXPORT_SYMBOL_FLAGS_KIND_THREAD_LOCAL => ExportKind::ThreadLocal,
        c::EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE => ExportKind::Absolute,
        other => {
            return Err(Error::UnknownFixup {
                format: "export symbol kind",
                value: other,
            });
        }
    };

    let (vmaddr, value) = if flags & c::EXPORT_SYMBOL_FLAGS_REEXPORT != 0 {
        let ordinal = cur.uleb128()?;
        let ordinal = u16::try_from(ordinal)
            .map_err(|_| Error::BadLibraryOrdinal(i32::try_from(ordinal).unwrap_or(-1)))?;
        let imported = cur.cstr()?;
        let imported_name = (!imported.is_empty()).then(|| imported.to_owned());
        (
            0,
            ExportValue::Reexport {
                ordinal,
                imported_name,
            },
        )
    } else if flags & c::EXPORT_SYMBOL_FLAGS_STUB_AND_RESOLVER != 0 {
        let stub = cur.uleb128()?;
        let resolver = cur.uleb128()?;
        (
            rebase(stub, kind, image_base),
            ExportValue::StubAndResolver {
                resolver: rebase(resolver, kind, image_base),
            },
        )
    } else {
        (
            rebase(cur.uleb128()?, kind, image_base),
            ExportValue::Direct,
        )
    };

    Ok(Some(Export {
        name: name.to_owned(),
        flags,
        kind,
        vmaddr,
        value,
    }))
}

fn rebase(offset: u64, kind: ExportKind, image_base: Word) -> Word {
    match kind {
        ExportKind::Absolute => offset,
        _ => image_base.wrapping_add(offset),
    }
}

/// Fast index over all images in a shared cache.
///
/// Supports exact install names, macOS unversioned framework paths
/// (`/System/Library/Frameworks/Foo.framework/Foo` -> `Versions/*/Foo`), and
/// common `/usr/lib` compatibility symlinks (`libobjc.dylib` -> `libobjc.A.dylib`).
#[derive(Clone, Debug, Default)]
pub struct DscImageIndex {
    images: Vec<DscImageTextInfo>,
    by_path: BTreeMap<String, u32>,
    by_short_framework: BTreeMap<String, u32>,
    by_load_addr: BTreeMap<u64, u32>,
}

impl DscImageIndex {
    pub fn build(images: Vec<DscImageTextInfo>) -> Self {
        let mut by_path = BTreeMap::new();
        let mut by_short_framework = BTreeMap::new();
        let mut by_load_addr = BTreeMap::new();

        for (i, img) in images.iter().enumerate() {
            let idx = i as u32;
            by_path.insert(img.path.clone(), idx);
            by_load_addr.insert(img.load_address, idx);
            if let Some(short) = unversioned_framework_path(&img.path) {
                by_short_framework.entry(short).or_insert(idx);
            }
        }

        Self {
            images,
            by_path,
            by_short_framework,
            by_load_addr,
        }
    }

    pub fn images(&self) -> &[DscImageTextInfo] {
        &self.images
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    pub fn get(&self, index: u32) -> Option<&DscImageTextInfo> {
        self.images.get(index as usize)
    }

    /// Look up an image index by its exact mapped Mach-O header VA.
    pub fn find_by_load_address(&self, load_address: u64) -> Option<u32> {
        self.by_load_addr.get(&load_address).copied()
    }

    /// Look up an image index by install name or unversioned framework path.
    pub fn find_index(&self, install_name: &str) -> Option<u32> {
        if let Some(&idx) = self.by_path.get(install_name) {
            return Some(idx);
        }
        if let Some(&idx) = self.by_short_framework.get(install_name) {
            return Some(idx);
        }
        // Strip `/Versions/<ver>/` from the query as well (e.g. `Versions/Current/Foo`).
        if let Some(short) = unversioned_framework_path(install_name)
            && let Some(&idx) = self.by_short_framework.get(&short)
        {
            return Some(idx);
        }
        // Common macOS `/usr/lib/` versionless symlinks.
        if let Some(alias) = common_usr_lib_alias(install_name)
            && let Some(&idx) = self.by_path.get(alias)
        {
            return Some(idx);
        }
        None
    }

    /// Look up an image record by install name or unversioned framework path.
    pub fn find(&self, install_name: &str) -> Option<&DscImageTextInfo> {
        self.find_index(install_name).and_then(|idx| self.get(idx))
    }
}

/// Convert `.../Foo.framework/Versions/C/Foo` (or `Versions/Current/Foo`) to
/// `.../Foo.framework/Foo`.
pub fn unversioned_framework_path(path: &str) -> Option<String> {
    let marker = ".framework/Versions/";
    let pos = path.rfind(marker)?;
    let prefix = &path[..pos + ".framework/".len()];
    let after_versions = &path[pos + marker.len()..];
    let slash = after_versions.find('/')?;
    let tail = &after_versions[slash + 1..];
    if tail.is_empty() {
        return None;
    }
    Some(format!("{prefix}{tail}"))
}

fn common_usr_lib_alias(name: &str) -> Option<&'static str> {
    match name {
        "/usr/lib/libobjc.dylib" => Some("/usr/lib/libobjc.A.dylib"),
        "/usr/lib/libSystem.dylib" => Some("/usr/lib/libSystem.B.dylib"),
        "/usr/lib/libc++.dylib" => Some("/usr/lib/libc++.1.dylib"),
        "/usr/lib/libz.dylib" => Some("/usr/lib/libz.1.dylib"),
        "/usr/lib/libicucore.dylib" => Some("/usr/lib/libicucore.A.dylib"),
        "/usr/lib/libxml2.dylib" => Some("/usr/lib/libxml2.2.dylib"),
        "/usr/lib/libbsm.dylib" => Some("/usr/lib/libbsm.0.dylib"),
        "/usr/lib/libbz2.dylib" => Some("/usr/lib/libbz2.1.0.dylib"),
        "/usr/lib/libiconv.dylib" => Some("/usr/lib/libiconv.2.dylib"),
        "/usr/lib/libncurses.dylib" => Some("/usr/lib/libncurses.5.4.dylib"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn build_single_export_trie(label: &str, terminal: &[u8]) -> Vec<u8> {
        let mut root = Vec::new();
        root.push(0); // terminal size = 0
        root.push(1); // 1 child
        root.extend_from_slice(label.as_bytes());
        root.push(0);
        let child_off_pos = root.len();
        root.push(0); // placeholder uleb
        let leaf_off = root.len();
        root[child_off_pos] = leaf_off as u8;
        root.push(terminal.len() as u8);
        root.extend_from_slice(terminal);
        root.push(0); // 0 children
        root
    }

    #[test]
    fn image_index_matches_exact_unversioned_and_symlink_paths() {
        let imgs = vec![
            DscImageTextInfo {
                uuid: [0; 16],
                load_address: 0x1_8040_0000,
                text_segment_size: 0x10000,
                path_offset: 0,
                path: "/usr/lib/libobjc.A.dylib".to_string(),
            },
            DscImageTextInfo {
                uuid: [0; 16],
                load_address: 0x1_8050_0000,
                text_segment_size: 0x20000,
                path_offset: 0,
                path: "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation"
                    .to_string(),
            },
        ];
        let index = DscImageIndex::build(imgs);

        assert_eq!(index.find_index("/usr/lib/libobjc.A.dylib"), Some(0));
        assert_eq!(index.find_index("/usr/lib/libobjc.dylib"), Some(0));
        assert_eq!(
            index.find_index("/System/Library/Frameworks/Foundation.framework/Foundation"),
            Some(1)
        );
        assert_eq!(
            index.find_index(
                "/System/Library/Frameworks/Foundation.framework/Versions/Current/Foundation"
            ),
            Some(1)
        );
        assert_eq!(index.find_by_load_address(0x1_8050_0000), Some(1));
    }

    #[test]
    fn parses_in_cache_macho_header_and_computes_split_linkedit_trie_va() {
        // Build a synthetic Mach-O header with __TEXT, __LINKEDIT, LC_ID_DYLIB,
        // LC_REEXPORT_DYLIB, and LC_DYLD_EXPORTS_TRIE.
        let text_va = 0x1_8040_0000u64;
        let linkedit_va = 0x2_e656_c000u64;
        let linkedit_fileoff = 0x0000_4000u64;
        let trie_fileoff = 0x0001_4200u32;
        let trie_size = 0x400u32;

        let mut cmds = Vec::new();

        // LC_SEGMENT_64 __TEXT
        cmds.extend_from_slice(&c::LC_SEGMENT_64.to_le_bytes());
        cmds.extend_from_slice(&(c::SEGMENT_COMMAND_64_SIZE as u32).to_le_bytes());
        let mut seg = [0u8; 16];
        seg[..6].copy_from_slice(b"__TEXT");
        cmds.extend_from_slice(&seg);
        cmds.extend_from_slice(&text_va.to_le_bytes());
        cmds.extend_from_slice(&0x40000u64.to_le_bytes());
        cmds.extend_from_slice(&0u64.to_le_bytes());
        cmds.extend_from_slice(&0x40000u64.to_le_bytes());
        cmds.extend_from_slice(&5u32.to_le_bytes());
        cmds.extend_from_slice(&5u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes()); // nsects
        cmds.extend_from_slice(&0u32.to_le_bytes()); // flags

        // LC_SEGMENT_64 __LINKEDIT
        cmds.extend_from_slice(&c::LC_SEGMENT_64.to_le_bytes());
        cmds.extend_from_slice(&(c::SEGMENT_COMMAND_64_SIZE as u32).to_le_bytes());
        let mut le = [0u8; 16];
        le[..10].copy_from_slice(b"__LINKEDIT");
        cmds.extend_from_slice(&le);
        cmds.extend_from_slice(&linkedit_va.to_le_bytes());
        cmds.extend_from_slice(&0x1000_0000u64.to_le_bytes());
        cmds.extend_from_slice(&linkedit_fileoff.to_le_bytes());
        cmds.extend_from_slice(&0x1000_0000u64.to_le_bytes());
        cmds.extend_from_slice(&1u32.to_le_bytes());
        cmds.extend_from_slice(&1u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());

        // LC_REEXPORT_DYLIB "/usr/lib/libobjc.A.dylib"
        let reexp_name = b"/usr/lib/libobjc.A.dylib\0";
        let reexp_size = (24 + reexp_name.len()).div_ceil(8) * 8;
        cmds.extend_from_slice(&c::LC_REEXPORT_DYLIB.to_le_bytes());
        cmds.extend_from_slice(&(reexp_size as u32).to_le_bytes());
        cmds.extend_from_slice(&24u32.to_le_bytes()); // name offset
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes());
        cmds.extend_from_slice(reexp_name);
        cmds.resize(cmds.len() + (reexp_size - 24 - reexp_name.len()), 0);

        // LC_DYLD_EXPORTS_TRIE
        cmds.extend_from_slice(&c::LC_DYLD_EXPORTS_TRIE.to_le_bytes());
        cmds.extend_from_slice(&16u32.to_le_bytes());
        cmds.extend_from_slice(&trie_fileoff.to_le_bytes());
        cmds.extend_from_slice(&trie_size.to_le_bytes());

        let mut hdr = Vec::new();
        hdr.extend_from_slice(&c::MH_MAGIC_64.to_le_bytes());
        hdr.extend_from_slice(&(c::CPU_TYPE_ARM64 as u32).to_le_bytes());
        hdr.extend_from_slice(&0x8000_0002u32.to_le_bytes());
        hdr.extend_from_slice(&c::MH_DYLIB.to_le_bytes());
        hdr.extend_from_slice(&4u32.to_le_bytes()); // ncmds
        hdr.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&cmds);

        let info = DscMachOInfo::parse(&hdr, text_va).unwrap();
        assert_eq!(info.reexports, vec!["/usr/lib/libobjc.A.dylib"]);
        let trie = info.exports_trie.expect("exports trie parsed");
        assert_eq!(
            trie.va,
            linkedit_va + (u64::from(trie_fileoff) - linkedit_fileoff)
        );
        assert_eq!(trie.size, trie_size as usize);
    }

    #[test]
    fn fast_export_trie_lookup_handles_direct_and_reexport() {
        let trie = build_single_export_trie("_objc_msgSend", &[0x00, 0xb4, 0x24]);
        let found = lookup_export_trie(&trie, 0x1_8040_0000, "_objc_msgSend")
            .unwrap()
            .expect("symbol found");
        assert_eq!(found.vmaddr, 0x1_8040_1234);
        assert_eq!(found.value, ExportValue::Direct);
        assert!(
            lookup_export_trie(&trie, 0x1_8040_0000, "_missing")
                .unwrap()
                .is_none()
        );

        let mut reexp_term = vec![c::EXPORT_SYMBOL_FLAGS_REEXPORT as u8, 0x01];
        reexp_term.extend_from_slice(b"_real_sym\0");
        let rtrie = build_single_export_trie("_alias_sym", &reexp_term);
        let re = lookup_export_trie(&rtrie, 0x1_8040_0000, "_alias_sym")
            .unwrap()
            .expect("reexport found");
        assert_eq!(
            re.value,
            ExportValue::Reexport {
                ordinal: 1,
                imported_name: Some("_real_sym".to_string()),
            }
        );
    }
}
