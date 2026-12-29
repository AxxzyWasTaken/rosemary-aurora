use std::sync::{Mutex, OnceLock};

use corefoundation::api;
use corefoundation::base::CFTypeRef;
use corefoundation::callbacks::Policy;
use corefoundation::collections;
use objc::object::Id;
use objc::sel::Sel;

use crate::define::{class_methods, methods};

/// `NSGeneralPboard`'s value, so `+generalPasteboard` and
/// `+pasteboardWithName:NSGeneralPboard` are one board, as on a Mac.
const GENERAL: &str = "Apple CFPasteboard general";
const STRING: &str = "public.utf8-plain-text";
const HTML: &str = "public.html";
const RTF: &str = "public.rtf";
const PNG: &str = "public.png";
const TIFF: &str = "public.tiff";

const MIME_TEXT_UTF8: &str = "text/plain;charset=utf-8";
const MIME_TEXT_PLAIN: &str = "text/plain";
const MIME_UTF8_STRING: &str = "UTF8_STRING";
const MIME_HTML: &str = "text/html";
const MIME_HTML_UTF8: &str = "text/html;charset=utf-8";
const MIME_RTF: &str = "text/rtf";
const MIME_APP_RTF: &str = "application/rtf";
const MIME_PNG: &str = "image/png";
const MIME_TIFF: &str = "image/tiff";

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Text,
    Html,
    Rtf,
    Png,
    Tiff,
}

impl Format {
    fn from_type(ty: &[u8]) -> Option<Self> {
        match ty {
            b"public.utf8-plain-text" | b"NSStringPboardType" => Some(Self::Text),
            b"public.html" | b"NSHTMLPboardType" => Some(Self::Html),
            b"public.rtf" | b"NSRTFPboardType" => Some(Self::Rtf),
            b"public.png" | b"NSPNGPboardType" => Some(Self::Png),
            b"public.tiff" | b"NSTIFFPboardType" => Some(Self::Tiff),
            _ => None,
        }
    }

    fn canonical_uti(self) -> &'static [u8] {
        match self {
            Self::Text => STRING.as_bytes(),
            Self::Html => HTML.as_bytes(),
            Self::Rtf => RTF.as_bytes(),
            Self::Png => PNG.as_bytes(),
            Self::Tiff => TIFF.as_bytes(),
        }
    }
}

/// Canonical snapshot of the host-mappable clipboard formats last observed or
/// published, used to detect external changes without re-importing our own
/// multi-format writes or clobbering Mac-only pasteboard flavors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SystemSnapshot {
    text: Option<Vec<u8>>,
    html: Option<Vec<u8>>,
    rtf: Option<Vec<u8>>,
    png: Option<Vec<u8>>,
    tiff: Option<Vec<u8>>,
}

impl SystemSnapshot {
    fn is_empty(&self) -> bool {
        self.text.is_none()
            && self.html.is_none()
            && self.rtf.is_none()
            && self.png.is_none()
            && self.tiff.is_none()
    }

    fn to_mime_entries(&self) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        if let Some(text) = &self.text {
            out.push((MIME_TEXT_UTF8.into(), text.clone()));
            out.push((MIME_TEXT_PLAIN.into(), text.clone()));
        }
        if let Some(html) = &self.html {
            out.push((MIME_HTML.into(), html.clone()));
        }
        if let Some(rtf) = &self.rtf {
            out.push((MIME_RTF.into(), rtf.clone()));
            out.push((MIME_APP_RTF.into(), rtf.clone()));
        }
        if let Some(png) = &self.png {
            out.push((MIME_PNG.into(), png.clone()));
        }
        if let Some(tiff) = &self.tiff {
            out.push((MIME_TIFF.into(), tiff.clone()));
        }
        out
    }
}

// Same zlib already linked by `crate::raster`.
#[link(name = "z")]
unsafe extern "C" {
    fn compressBound(source_len: std::ffi::c_ulong) -> std::ffi::c_ulong;
    fn compress2(
        dest: *mut u8,
        dest_len: *mut std::ffi::c_ulong,
        source: *const u8,
        source_len: std::ffi::c_ulong,
        level: std::ffi::c_int,
    ) -> std::ffi::c_int;
}

const PNG_CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xedb8_8320
            } else {
                c >> 1
            };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn png_crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in kind.iter().chain(data.iter()) {
        crc = PNG_CRC_TABLE[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(kind, data).to_be_bytes());
}

/// Encode an RGBA `Bitmap` as a standard 8-bit non-interlaced PNG.
fn encode_png(bitmap: &crate::raster::Bitmap) -> Option<Vec<u8>> {
    const Z_OK: std::ffi::c_int = 0;
    const Z_BEST_SPEED: std::ffi::c_int = 1;

    if bitmap.width == 0 || bitmap.height == 0 {
        return None;
    }
    let row_bytes = (bitmap.width as usize).checked_mul(4)?;
    let expected = row_bytes.checked_mul(bitmap.height as usize)?;
    if bitmap.pixels.len() != expected {
        return None;
    }
    let raw_len = row_bytes
        .checked_add(1)?
        .checked_mul(bitmap.height as usize)?;
    let mut raw = Vec::with_capacity(raw_len);
    for row in bitmap.pixels.chunks_exact(row_bytes) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    // SAFETY: pure length computation in zlib.
    let bound = unsafe { compressBound(raw.len() as std::ffi::c_ulong) } as usize;
    let mut compressed = vec![0u8; bound];
    let mut dest_len = bound as std::ffi::c_ulong;
    // SAFETY: `compressed` has `dest_len` writable bytes and `raw` is readable.
    let status = unsafe {
        compress2(
            compressed.as_mut_ptr(),
            &mut dest_len,
            raw.as_ptr(),
            raw.len() as std::ffi::c_ulong,
            Z_BEST_SPEED,
        )
    };
    if status != Z_OK {
        return None;
    }
    compressed.truncate(dest_len as usize);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&bitmap.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&bitmap.height.to_be_bytes());
    ihdr[8] = 8; // 8 bits per sample
    ihdr[9] = 6; // RGBA

    let mut out = Vec::with_capacity(PNG_SIGNATURE.len() + 25 + compressed.len() + 24);
    out.extend_from_slice(PNG_SIGNATURE);
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &compressed);
    push_png_chunk(&mut out, b"IEND", &[]);
    Some(out)
}

fn transcode_png_to_tiff(png_bytes: &[u8]) -> Option<Vec<u8>> {
    let bitmap = crate::raster::decode(png_bytes)?;
    Some(crate::raster::encode_tiff(&bitmap))
}

fn transcode_tiff_to_png(tiff_bytes: &[u8]) -> Option<Vec<u8>> {
    let bitmap = crate::raster::decode(tiff_bytes)?;
    encode_png(&bitmap)
}

#[derive(Default)]
struct Entry {
    ty: Vec<u8>,
    data: Option<Vec<u8>>,
    property_list: usize,
}

impl Clone for Entry {
    fn clone(&self) -> Self {
        objc::arc::retain(self.property_list as Id);
        Self {
            ty: self.ty.clone(),
            data: self.data.clone(),
            property_list: self.property_list,
        }
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        objc::arc::release(self.property_list as Id);
    }
}

struct Board {
    object: usize,
    change_count: isize,
    /// The first item's entries, which the declare-and-set API writes to.
    entries: Vec<Entry>,
    /// Every later item `-writeObjects:` wrote.
    more_items: Vec<Vec<Entry>>,
    /// The last host clipboard snapshot observed or published (general board only).
    last_system: Option<SystemSnapshot>,
}

#[derive(Default)]
struct Boards {
    boards: Vec<(Vec<u8>, Board)>,
    next_unique: usize,
}

fn boards() -> &'static Mutex<Boards> {
    static BOARDS: OnceLock<Mutex<Boards>> = OnceLock::new();
    BOARDS.get_or_init(Default::default)
}

fn class() -> &'static objc::class::Class {
    objc::class::lookup(c"NSPasteboard").expect("declared before its methods")
}

fn make_board() -> Board {
    let object = objc::object::create_instance(class(), 0);
    // Named pasteboards outlive every temporary autorelease pool.  The table
    // owns this reference for as long as the board is registered.
    objc::arc::retain(object);
    Board {
        object: object as usize,
        change_count: 0,
        entries: Vec::new(),
        more_items: Vec::new(),
        last_system: None,
    }
}

fn board_mut(all: &mut Boards, receiver: Id) -> Option<&mut Board> {
    all.boards
        .iter_mut()
        .find_map(|(_, board)| ((board.object as Id) == receiver).then_some(board))
}

fn is_general(all: &Boards, receiver: Id) -> bool {
    all.boards
        .iter()
        .any(|(name, board)| name == GENERAL.as_bytes() && board.object as Id == receiver)
}

fn fetch_first_mime(offered: &[String], candidates: &[&str]) -> Option<Vec<u8>> {
    for candidate in candidates {
        let Some(mime) = offered
            .iter()
            .find(|mime| mime.eq_ignore_ascii_case(candidate))
        else {
            continue;
        };
        if let Some(bytes) = sdl3::clipboard::data(mime)
            && !bytes.is_empty()
        {
            return Some(bytes);
        }
    }
    None
}

fn read_system_snapshot() -> Option<SystemSnapshot> {
    let offered = sdl3::clipboard::mime_types()?;
    let mut text = fetch_first_mime(
        &offered,
        &[MIME_TEXT_UTF8, MIME_TEXT_PLAIN, MIME_UTF8_STRING],
    );
    if text.is_none()
        && offered
            .iter()
            .any(|m| m.eq_ignore_ascii_case("TEXT") || m.eq_ignore_ascii_case("STRING"))
    {
        text = sdl3::clipboard::text().filter(|bytes| !bytes.is_empty());
    }
    let html = fetch_first_mime(&offered, &[MIME_HTML, MIME_HTML_UTF8]);
    let rtf = fetch_first_mime(&offered, &[MIME_RTF, MIME_APP_RTF]);
    let png = fetch_first_mime(&offered, &[MIME_PNG]);
    let tiff = fetch_first_mime(&offered, &[MIME_TIFF]);
    Some(SystemSnapshot {
        text,
        html,
        rtf,
        png,
        tiff,
    })
}

fn format_data(entries: &[Entry], format: Format) -> Option<Vec<u8>> {
    let canonical = format.canonical_uti();
    entries
        .iter()
        .find(|entry| entry.ty == canonical)
        .and_then(|entry| entry.data.as_ref())
        .filter(|bytes| !bytes.is_empty())
        .cloned()
        .or_else(|| {
            entries
                .iter()
                .find(|entry| Format::from_type(&entry.ty) == Some(format))
                .and_then(|entry| entry.data.as_ref())
                .filter(|bytes| !bytes.is_empty())
                .cloned()
        })
}

fn snapshot_from_entries(entries: &[Entry]) -> SystemSnapshot {
    let text = format_data(entries, Format::Text);
    let html = format_data(entries, Format::Html);
    let rtf = format_data(entries, Format::Rtf);
    let mut png = format_data(entries, Format::Png);
    let tiff = format_data(entries, Format::Tiff);
    // Offer PNG to host desktop apps when the guest copied TIFF without PNG.
    if png.is_none()
        && let Some(tiff_bytes) = tiff.as_deref()
    {
        png = transcode_tiff_to_png(tiff_bytes);
    }
    SystemSnapshot {
        text,
        html,
        rtf,
        png,
        tiff,
    }
}

fn clear_general_system(board: &mut Board) {
    if sdl3::clipboard::clear() {
        board.last_system = Some(SystemSnapshot::default());
    }
}

fn publish_general(board: &mut Board) {
    let snapshot = snapshot_from_entries(&board.entries);
    if snapshot.is_empty() {
        if board.last_system.as_ref().is_some_and(|s| !s.is_empty()) {
            clear_general_system(board);
        }
        return;
    }
    let entries = snapshot.to_mime_entries();
    if sdl3::clipboard::set_data(&entries) {
        board.last_system = Some(snapshot);
    }
}

/// Pull a rich clipboard change made by another desktop application into the
/// general board before answering a read. SDL is the authority for that one
/// board; named boards remain process-local AppKit objects.
fn sync_system_clipboard(board: &mut Board) {
    let Some(current) = read_system_snapshot() else {
        return;
    };
    if board.last_system.as_ref() == Some(&current) {
        return;
    }
    if board.last_system.is_none() && current.is_empty() {
        // Host clipboard started empty; do not wipe process-local entries written
        // before SDL video initialized or bump the initial change count.
        board.last_system = Some(current);
        return;
    }
    board.entries.clear();
    board.more_items.clear();
    for (ty, data) in [
        (STRING.as_bytes(), current.text.clone()),
        (HTML.as_bytes(), current.html.clone()),
        (RTF.as_bytes(), current.rtf.clone()),
        (PNG.as_bytes(), current.png.clone()),
        (TIFF.as_bytes(), current.tiff.clone()),
    ] {
        if let Some(bytes) = data {
            board.entries.push(Entry {
                ty: ty.to_vec(),
                data: Some(bytes),
                property_list: 0,
            });
        }
    }
    board.last_system = Some(current);
    board.change_count += 1;
}

/// Resolve `ty` from `entries`, checking exact spelling first, then canonical /
/// legacy pasteboard type aliases, then on-demand PNG <-> TIFF conversion.
fn resolve_data(entries: &[Entry], ty: &[u8]) -> Option<Vec<u8>> {
    if let Some(data) = entries
        .iter()
        .find(|entry| entry.ty == ty)
        .and_then(|entry| entry.data.clone())
    {
        return Some(data);
    }
    let wanted = Format::from_type(ty)?;
    if let Some(data) = entries
        .iter()
        .find(|entry| Format::from_type(&entry.ty) == Some(wanted) && entry.data.is_some())
        .and_then(|entry| entry.data.clone())
    {
        return Some(data);
    }
    match wanted {
        Format::Tiff => {
            let png = entries
                .iter()
                .find(|entry| Format::from_type(&entry.ty) == Some(Format::Png))
                .and_then(|entry| entry.data.as_deref())?;
            transcode_png_to_tiff(png)
        }
        Format::Png => {
            let tiff = entries
                .iter()
                .find(|entry| Format::from_type(&entry.ty) == Some(Format::Tiff))
                .and_then(|entry| entry.data.as_deref())?;
            transcode_tiff_to_png(tiff)
        }
        _ => None,
    }
}

fn has_entry_for_type(entries: &[Entry], ty: &[u8]) -> bool {
    if entries.iter().any(|entry| entry.ty == ty) {
        return true;
    }
    let Some(wanted) = Format::from_type(ty) else {
        return false;
    };
    if entries
        .iter()
        .any(|entry| Format::from_type(&entry.ty) == Some(wanted))
    {
        return true;
    }
    match wanted {
        Format::Tiff => entries
            .iter()
            .find(|entry| Format::from_type(&entry.ty) == Some(Format::Png))
            .and_then(|entry| entry.data.as_deref())
            .and_then(crate::raster::decode)
            .is_some(),
        Format::Png => entries
            .iter()
            .find(|entry| Format::from_type(&entry.ty) == Some(Format::Tiff))
            .and_then(|entry| entry.data.as_deref())
            .and_then(crate::raster::decode)
            .is_some(),
        _ => false,
    }
}

/// The current plain text from the desktop-backed general pasteboard.
///
/// Text controls use this rather than reading SDL directly so text copied by
/// this process and text supplied by another desktop application behave the
/// same way.
pub(crate) fn general_text() -> Option<Vec<u8>> {
    let receiver = named(GENERAL.as_bytes());
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let board = board_mut(&mut all, receiver)?;
    sync_system_clipboard(board);
    resolve_data(&board.entries, STRING.as_bytes())
}

/// The general pasteboard's plain text and HTML, with its change count: for a
/// toolkit that keeps a clipboard of its own and has to be handed ours.
pub fn general_text_and_html() -> (isize, Option<Vec<u8>>, Option<Vec<u8>>) {
    let receiver = named(CLIPBOARD);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return (0, None, None);
    };
    sync_system_clipboard(board);
    (
        board.change_count,
        resolve_data(&board.entries, STRING.as_bytes()),
        resolve_data(&board.entries, HTML.as_bytes()),
    )
}

/// Make the general pasteboard hold this text and HTML and nothing else, as
/// a copy in another toolkit does; its new change count.
pub fn set_general_text_and_html(text: Option<Vec<u8>>, html: Option<Vec<u8>>) -> isize {
    let receiver = named(CLIPBOARD);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    clear(board);
    if let Some(text) = text {
        let entry = entry_mut(board, STRING.as_bytes());
        entry.data = Some(text);
    }
    if let Some(html) = html {
        let entry = entry_mut(board, HTML.as_bytes());
        entry.data = Some(html);
    }
    publish_general(board);
    board.change_count
}

/// The board `PasteboardCreate(kPasteboardClipboard)` means.
///
/// The same board as `+[NSPasteboard generalPasteboard]`, because on a Mac the
/// two APIs are two vocabularies for one clipboard - a program that copies
/// through Cocoa and pastes through the Pasteboard Manager has to see its own
/// text. See [`crate::pasteboard_manager`].
pub(crate) const CLIPBOARD: &[u8] = GENERAL.as_bytes();

/// The flavour types a named board currently holds.
///
/// The general board is synchronised with the desktop's clipboard first, for the
/// reason [`sync_system_clipboard`] gives: a read has to see what another
/// application copied.
pub(crate) fn flavors(name: &[u8]) -> Vec<Vec<u8>> {
    let general = name == CLIPBOARD;
    let receiver = named(name);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return Vec::new();
    };
    if general {
        sync_system_clipboard(board);
    }
    board.entries.iter().map(|entry| entry.ty.clone()).collect()
}

/// Whether `name` can answer a read for `ty` (directly, via alias, or via image conversion).
pub(crate) fn has_flavor(name: &[u8], ty: &[u8]) -> bool {
    let general = name == CLIPBOARD;
    let receiver = named(name);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return false;
    };
    if general {
        sync_system_clipboard(board);
    }
    has_entry_for_type(&board.entries, ty)
}

/// One flavour's bytes, or `None` for a flavour the board does not hold.
pub(crate) fn flavor_data(name: &[u8], ty: &[u8]) -> Option<Vec<u8>> {
    let general = name == CLIPBOARD;
    let receiver = named(name);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let board = board_mut(&mut all, receiver)?;
    if general {
        sync_system_clipboard(board);
    }
    resolve_data(&board.entries, ty)
}

/// Write one flavour, replacing whatever that flavour held.
pub(crate) fn put_flavor(name: &[u8], ty: &[u8], bytes: Vec<u8>) {
    let general = name == CLIPBOARD;
    let receiver = named(name);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return;
    };
    let entry = entry_mut(board, ty);
    objc::arc::release(entry.property_list as Id);
    entry.property_list = 0;
    entry.data = Some(bytes);
    board.more_items.clear();
    board.change_count += 1;
    // Publish all populated representations together so later flavors do not
    // clobber earlier ones on the desktop clipboard.
    if general {
        publish_general(board);
    }
}

/// Empty a named board, and return its new change count.
pub(crate) fn clear_named(name: &[u8]) -> isize {
    let general = name == CLIPBOARD;
    let receiver = named(name);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    let count = clear(board);
    if general {
        clear_general_system(board);
    }
    count
}

/// A named board's change count, after taking in anything the desktop changed.
pub(crate) fn change_count_of(name: &[u8]) -> isize {
    let general = name == CLIPBOARD;
    let receiver = named(name);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    if general {
        sync_system_clipboard(board);
    }
    board.change_count
}

fn named(name: &[u8]) -> Id {
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, board)) = all.boards.iter().find(|(n, _)| n == name) {
        return board.object as Id;
    }
    let board = make_board();
    let object = board.object as Id;
    all.boards.push((name.to_vec(), board));
    object
}

fn type_bytes(object: Id) -> Vec<u8> {
    // SAFETY: a string or nil supplied by the guest.
    unsafe { foundation::string::bytes(object) }
}

fn entry_mut<'a>(board: &'a mut Board, ty: &[u8]) -> &'a mut Entry {
    if let Some(at) = board.entries.iter().position(|entry| entry.ty == ty) {
        return &mut board.entries[at];
    }
    board.entries.push(Entry {
        ty: ty.to_vec(),
        data: None,
        property_list: 0,
    });
    board.entries.last_mut().expect("entry just pushed")
}

fn strings(values: impl IntoIterator<Item = Vec<u8>>) -> Id {
    let values: Vec<CFTypeRef> = values
        .into_iter()
        .map(|value| corefoundation::string::from_bytes(&value, false))
        .collect();
    let array = collections::new_array(&values, Policy::from_type_callbacks(), false);
    // The array retained its members.  Balance the construction references.
    for value in values {
        objc::arc::release(value as Id);
    }
    // SAFETY: a new Objective-C object.
    unsafe { api::CFAutorelease(array) as Id }
}

unsafe extern "C" fn general_pasteboard(_class: Id, _sel: Sel) -> Id {
    named(GENERAL.as_bytes())
}

unsafe extern "C" fn pasteboard_with_name(_class: Id, _sel: Sel, name: Id) -> Id {
    named(&type_bytes(name))
}

unsafe extern "C" fn pasteboard_with_unique_name(_class: Id, _sel: Sel) -> Id {
    let name = {
        let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
        all.next_unique += 1;
        format!("NSPasteboard-{}", all.next_unique).into_bytes()
    };
    named(&name)
}

/// `-initWithName:` joins the same named-board registry as the factory.
unsafe extern "C" fn init_with_name(receiver: Id, _sel: Sel, name: Id) -> Id {
    let board = named(&type_bytes(name));
    // The object `alloc` made is only a shell; the registered board is the
    // object's identity.  Give the initializer's caller its owning reference.
    objc::arc::release(receiver);
    objc::arc::retain(board)
}

unsafe extern "C" fn remove_pasteboard_with_name(_class: Id, _sel: Sel, name: Id) {
    let name = type_bytes(name);
    if name == GENERAL.as_bytes() {
        return;
    }
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = all.boards.iter().position(|(n, _)| *n == name) {
        let (_, board) = all.boards.remove(at);
        objc::arc::release(board.object as Id);
    }
}

unsafe extern "C" fn name(receiver: Id, _sel: Sel) -> Id {
    let all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some((name, _)) = all
        .boards
        .iter()
        .find(|(_, board)| (board.object as Id) == receiver)
    else {
        return std::ptr::null_mut();
    };
    let result = corefoundation::string::from_bytes(name, false);
    // SAFETY: a new Objective-C object.
    unsafe { api::CFAutorelease(result) as Id }
}

unsafe extern "C" fn types(receiver: Id, _sel: Sel) -> Id {
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    if general && let Some(board) = board_mut(&mut all, receiver) {
        sync_system_clipboard(board);
    }
    let values: Vec<Vec<u8>> = board_mut(&mut all, receiver)
        .map(|board| board.entries.iter().map(|entry| entry.ty.clone()).collect())
        .unwrap_or_default();
    strings(values)
}

/// `-changeCount`, which a program polls to notice another application's
/// copy, so the general board takes in the desktop's first.
unsafe extern "C" fn change_count(receiver: Id, _sel: Sel) -> isize {
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    board_mut(&mut all, receiver).map_or(0, |board| {
        if general {
            sync_system_clipboard(board);
        }
        board.change_count
    })
}

fn clear(board: &mut Board) -> isize {
    board.entries.clear();
    board.more_items.clear();
    board.change_count += 1;
    board.change_count
}

unsafe extern "C" fn clear_contents(receiver: Id, _sel: Sel) -> isize {
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    let count = clear(board);
    if general {
        clear_general_system(board);
    }
    count
}

unsafe extern "C" fn declare_types(receiver: Id, _sel: Sel, types: Id, _owner: Id) -> isize {
    let requested = unsafe { collections::array(types as CFTypeRef) }
        .map(|array| {
            array
                .values
                .iter()
                .map(|value| type_bytes(*value as Id))
                .collect::<Vec<Vec<u8>>>()
        })
        .unwrap_or_default();
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    clear(board);
    for ty in requested {
        entry_mut(board, &ty);
    }
    if general {
        clear_general_system(board);
    }
    board.change_count
}

unsafe extern "C" fn add_types(receiver: Id, _sel: Sel, types: Id, _owner: Id) -> isize {
    let requested = unsafe { collections::array(types as CFTypeRef) }
        .map(|array| {
            array
                .values
                .iter()
                .map(|value| type_bytes(*value as Id))
                .collect::<Vec<Vec<u8>>>()
        })
        .unwrap_or_default();
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    for ty in requested {
        entry_mut(board, &ty);
    }
    board.change_count += 1;
    board.change_count
}

unsafe extern "C" fn set_data(receiver: Id, _sel: Sel, data: Id, ty: Id) -> u8 {
    let ty = type_bytes(ty);
    let data = unsafe { collections::data(data as CFTypeRef) }.map(|bytes| bytes.clone());
    let Some(data) = data else { return 0 };
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    let entry = entry_mut(board, &ty);
    objc::arc::release(entry.property_list as Id);
    entry.property_list = 0;
    entry.data = Some(data);
    board.more_items.clear();
    board.change_count += 1;
    if general {
        publish_general(board);
    }
    1
}

unsafe extern "C" fn data_for_type(receiver: Id, _sel: Sel, ty: Id) -> Id {
    let ty = type_bytes(ty);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if is_general(&all, receiver)
        && let Some(board) = board_mut(&mut all, receiver)
    {
        sync_system_clipboard(board);
    }
    let Some(data) =
        board_mut(&mut all, receiver).and_then(|board| resolve_data(&board.entries, &ty))
    else {
        return std::ptr::null_mut();
    };
    // SAFETY: a new data object.
    unsafe { api::CFAutorelease(collections::new_data(data)) as Id }
}

unsafe extern "C" fn set_string(receiver: Id, _sel: Sel, string: Id, ty: Id) -> u8 {
    let value = type_bytes(string);
    let ty = type_bytes(ty);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    let entry = entry_mut(board, &ty);
    objc::arc::release(entry.property_list as Id);
    entry.property_list = 0;
    entry.data = Some(value);
    board.more_items.clear();
    board.change_count += 1;
    if general {
        publish_general(board);
    }
    1
}

unsafe extern "C" fn string_for_type(receiver: Id, _sel: Sel, ty: Id) -> Id {
    let ty = type_bytes(ty);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if is_general(&all, receiver)
        && let Some(board) = board_mut(&mut all, receiver)
    {
        sync_system_clipboard(board);
    }
    let Some(value) =
        board_mut(&mut all, receiver).and_then(|board| resolve_data(&board.entries, &ty))
    else {
        return std::ptr::null_mut();
    };
    let string = corefoundation::string::from_bytes(&value, false);
    // SAFETY: a new string object.
    unsafe { api::CFAutorelease(string) as Id }
}

unsafe extern "C" fn set_property_list(receiver: Id, _sel: Sel, value: Id, ty: Id) -> u8 {
    if value.is_null() {
        return 0;
    }
    let ty = type_bytes(ty);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    let entry = entry_mut(board, &ty);
    objc::arc::release(entry.property_list as Id);
    entry.property_list = objc::arc::retain(value) as usize;
    entry.data = None;
    board.more_items.clear();
    board.change_count += 1;
    if general {
        publish_general(board);
    }
    1
}

unsafe extern "C" fn property_list_for_type(receiver: Id, _sel: Sel, ty: Id) -> Id {
    let ty = type_bytes(ty);
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if is_general(&all, receiver)
        && let Some(board) = board_mut(&mut all, receiver)
    {
        sync_system_clipboard(board);
    }
    board_mut(&mut all, receiver)
        .and_then(|board| board.entries.iter().find(|entry| entry.ty == ty))
        .map_or(std::ptr::null_mut(), |entry| {
            // A setter can replace the stored object on another thread after
            // this lock is released, so hand the caller an autoreleased hold.
            unsafe { api::CFAutorelease(objc::arc::retain(entry.property_list as Id)) as Id }
        })
}

unsafe extern "C" fn available_type_from_array(receiver: Id, _sel: Sel, types: Id) -> Id {
    let requested = unsafe { collections::array(types as CFTypeRef) }
        .map(|array| {
            array
                .values
                .iter()
                .map(|value| type_bytes(*value as Id))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if is_general(&all, receiver)
        && let Some(board) = board_mut(&mut all, receiver)
    {
        sync_system_clipboard(board);
    }
    let Some(board) = board_mut(&mut all, receiver) else {
        return std::ptr::null_mut();
    };
    let Some(ty) = requested
        .into_iter()
        .find(|ty| has_entry_for_type(&board.entries, ty))
    else {
        return std::ptr::null_mut();
    };
    let result = corefoundation::string::from_bytes(&ty, false);
    // SAFETY: a new string object.
    unsafe { api::CFAutorelease(result) as Id }
}

unsafe extern "C" fn prepare_for_new_contents(receiver: Id, _sel: Sel, _options: usize) -> isize {
    unsafe { clear_contents(receiver, objc::sel::get("clearContents")) }
}

fn is_string(object: Id) -> bool {
    let Some(string) = objc::class::lookup(c"NSString") else {
        return false;
    };
    // SAFETY: null or an object this runtime allocated.
    unsafe { objc::object::class_of(object) }
        .is_some_and(|class| class.chain().any(|ancestor| std::ptr::eq(ancestor, string)))
}

fn asks_for_strings(classes: Id) -> bool {
    let Some(string) = objc::class::lookup(c"NSString") else {
        return false;
    };
    // SAFETY: an array of class objects, or an object that is not an array.
    unsafe { collections::array(classes as CFTypeRef) }.is_some_and(|classes| {
        classes
            .values
            .iter()
            .any(|class| (*class as usize) == (objc::class::ptr(string) as usize))
    })
}

/// One `-writeObjects:` argument as the item it becomes on the board.
fn written_item(object: Id) -> Option<Vec<Entry>> {
    if is_string(object) {
        return Some(vec![Entry {
            ty: STRING.as_bytes().to_vec(),
            data: Some(type_bytes(object)),
            property_list: 0,
        }]);
    }
    if !is_item(object) {
        return None;
    }
    // SAFETY: an `NSPasteboardItem`, which this module laid out.
    let item = unsafe { &*(object as *const Item) };
    // An item belongs to at most one board; one already written, or read
    // from a board, cannot be written again.
    if !item.board.is_null() {
        return None;
    }
    // SAFETY: null or the item's own contents, from `Box::into_raw`.
    Some(unsafe { item.own.as_ref() }.cloned().unwrap_or_default())
}

/// `-writeObjects:` for strings and `NSPasteboardItem`s, each one item.
///
/// Other objects need an `NSPasteboardWriting` implementation; returning `NO`
/// for one is the API's ordinary way to say it cannot be written, rather than
/// claiming success and losing its contents.
unsafe extern "C" fn write_objects(receiver: Id, _sel: Sel, objects: Id) -> u8 {
    let Some(objects) = (unsafe { collections::array(objects as CFTypeRef) }) else {
        return 0;
    };
    let objects: Vec<Id> = objects.values.iter().map(|object| *object as Id).collect();
    let Some(mut items) = objects
        .iter()
        .map(|object| written_item(*object))
        .collect::<Option<Vec<_>>>()
    else {
        return 0;
    };
    if items.is_empty() {
        return 0;
    }
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return 0;
    };
    clear(board);
    board.entries = items.remove(0);
    board.more_items = items;
    let change_count = board.change_count;
    if general {
        publish_general(board);
    }
    drop(all);
    for (index, object) in objects.into_iter().enumerate() {
        if is_item(object) {
            bind_item(object, receiver, change_count, index);
        }
    }
    1
}

/// The plain text of every item that has some, in item order.
fn item_strings(board: &Board) -> Vec<Vec<u8>> {
    std::iter::once(&board.entries)
        .chain(&board.more_items)
        .filter_map(|entries| resolve_data(entries, STRING.as_bytes()))
        .collect()
}

unsafe extern "C" fn can_read_objects(receiver: Id, _sel: Sel, classes: Id, _options: Id) -> u8 {
    if !asks_for_strings(classes) {
        return 0;
    }
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if is_general(&all, receiver)
        && let Some(board) = board_mut(&mut all, receiver)
    {
        sync_system_clipboard(board);
    }
    board_mut(&mut all, receiver).is_some_and(|board| !item_strings(board).is_empty()) as u8
}

unsafe extern "C" fn read_objects(receiver: Id, _sel: Sel, classes: Id, _options: Id) -> Id {
    if !asks_for_strings(classes) {
        return std::ptr::null_mut();
    }
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    if is_general(&all, receiver)
        && let Some(board) = board_mut(&mut all, receiver)
    {
        sync_system_clipboard(board);
    }
    let Some(values) = board_mut(&mut all, receiver).map(|board| item_strings(board)) else {
        return std::ptr::null_mut();
    };
    strings(values)
}

/// An `NSPasteboardItem`.
///
/// One made with `+alloc`/`-init` keeps its own contents until it is written.
/// A written item, or one `-pasteboardItems` handed out, reads its board live
/// and answers nothing once the board's change count moves on, as an item on
/// a Mac's board does.
#[repr(C)]
struct Item {
    isa: *const std::ffi::c_void,
    board: Id,
    change_count: isize,
    index: usize,
    own: *mut Vec<Entry>,
}

pub const ITEM_INSTANCE_SIZE: usize = size_of::<Item>();

fn item_class() -> &'static objc::class::Class {
    objc::class::lookup(c"NSPasteboardItem").expect("declared before its methods")
}

fn is_item(object: Id) -> bool {
    let class = item_class();
    // SAFETY: null or an object this runtime allocated.
    unsafe { objc::object::class_of(object) }
        .is_some_and(|have| have.chain().any(|ancestor| std::ptr::eq(ancestor, class)))
}

/// Tie an item to its place on a board, dropping any contents of its own.
fn bind_item(object: Id, board: Id, change_count: isize, index: usize) {
    // SAFETY: an `NSPasteboardItem`, which this module laid out.
    let item = unsafe { &mut *(object as *mut Item) };
    if !item.board.is_null() {
        return;
    }
    item.board = objc::arc::retain(board);
    item.change_count = change_count;
    item.index = index;
    if !item.own.is_null() {
        // SAFETY: from `Box::into_raw`, owned by the item until now.
        drop(unsafe { Box::from_raw(item.own) });
        item.own = std::ptr::null_mut();
    }
}

/// The number of items a board holds.
fn item_count(board: &Board) -> usize {
    if board.entries.is_empty() && board.more_items.is_empty() {
        0
    } else {
        1 + board.more_items.len()
    }
}

/// Item `index`'s entries; the first item is the board's own entries, which
/// the declare-and-set API writes to.
fn item_entries(board: &Board, index: usize) -> &[Entry] {
    match index {
        0 => &board.entries,
        _ => board.more_items.get(index - 1).map_or(&[], Vec::as_slice),
    }
}

/// The item's entries, or nothing once its board has changed.
fn current_flavors(receiver: Id) -> Vec<Entry> {
    // SAFETY: an `NSPasteboardItem`, which this module laid out.
    let item = unsafe { &*(receiver as *const Item) };
    if item.board.is_null() {
        // SAFETY: null or the item's own contents, from `Box::into_raw`.
        return unsafe { item.own.as_ref() }.cloned().unwrap_or_default();
    }
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, item.board);
    let Some(board) = board_mut(&mut all, item.board) else {
        return Vec::new();
    };
    if general {
        sync_system_clipboard(board);
    }
    if board.change_count != item.change_count {
        return Vec::new();
    }
    // Cloned, so a property list stays held past the lock, as
    // `-propertyListForType:` on the board does.
    item_entries(board, item.index).to_vec()
}

unsafe extern "C" fn pasteboard_items(receiver: Id, _sel: Sel) -> Id {
    let mut all = boards().lock().unwrap_or_else(|e| e.into_inner());
    let general = is_general(&all, receiver);
    let Some(board) = board_mut(&mut all, receiver) else {
        return std::ptr::null_mut();
    };
    if general {
        sync_system_clipboard(board);
    }
    let change_count = board.change_count;
    let count = item_count(board);
    drop(all);
    let items: Vec<CFTypeRef> = (0..count)
        .map(|index| {
            let object = objc::object::create_instance(item_class(), 0);
            bind_item(object, receiver, change_count, index);
            object as CFTypeRef
        })
        .collect();
    let array = collections::new_array(&items, Policy::from_type_callbacks(), false);
    for item in items {
        objc::arc::release(item as Id);
    }
    // SAFETY: a new Objective-C object.
    unsafe { api::CFAutorelease(array) as Id }
}

unsafe extern "C" fn item_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: an `NSPasteboardItem`, which this module laid out.
    let item = unsafe { &mut *(receiver as *mut Item) };
    objc::arc::release(item.board);
    item.board = std::ptr::null_mut();
    if !item.own.is_null() {
        // SAFETY: from `Box::into_raw`, owned by the item until `-dealloc`.
        drop(unsafe { Box::from_raw(item.own) });
        item.own = std::ptr::null_mut();
    }
    objc::arc::finalize(receiver);
}

/// Store one flavour in an item that is not yet on a board; `NO` for one
/// that is, whose contents are the board's.
fn set_item_flavor(receiver: Id, ty: Id, data: Option<Vec<u8>>, property_list: Id) -> u8 {
    // SAFETY: an `NSPasteboardItem`, which this module laid out.
    let item = unsafe { &mut *(receiver as *mut Item) };
    if !item.board.is_null() {
        return 0;
    }
    if item.own.is_null() {
        item.own = Box::into_raw(Box::default());
    }
    // SAFETY: from `Box::into_raw`, owned by the item.
    let own = unsafe { &mut *item.own };
    let ty = type_bytes(ty);
    let entry = match own.iter().position(|entry| entry.ty == ty) {
        Some(at) => &mut own[at],
        None => {
            own.push(Entry {
                ty,
                data: None,
                property_list: 0,
            });
            own.last_mut().expect("entry just pushed")
        }
    };
    objc::arc::release(entry.property_list as Id);
    entry.property_list = objc::arc::retain(property_list) as usize;
    entry.data = data;
    1
}

unsafe extern "C" fn item_set_data(receiver: Id, _sel: Sel, data: Id, ty: Id) -> u8 {
    let Some(data) = (unsafe { collections::data(data as CFTypeRef) }).map(|bytes| bytes.clone())
    else {
        return 0;
    };
    set_item_flavor(receiver, ty, Some(data), std::ptr::null_mut())
}

unsafe extern "C" fn item_set_string(receiver: Id, _sel: Sel, string: Id, ty: Id) -> u8 {
    if string.is_null() {
        return 0;
    }
    set_item_flavor(receiver, ty, Some(type_bytes(string)), std::ptr::null_mut())
}

unsafe extern "C" fn item_set_property_list(receiver: Id, _sel: Sel, value: Id, ty: Id) -> u8 {
    if value.is_null() {
        return 0;
    }
    set_item_flavor(receiver, ty, None, value)
}

unsafe extern "C" fn item_types(receiver: Id, _sel: Sel) -> Id {
    strings(
        current_flavors(receiver)
            .iter()
            .map(|entry| entry.ty.clone()),
    )
}

fn item_data(receiver: Id, ty: Id) -> Option<Vec<u8>> {
    let ty = type_bytes(ty);
    resolve_data(&current_flavors(receiver), &ty)
}

unsafe extern "C" fn item_data_for_type(receiver: Id, _sel: Sel, ty: Id) -> Id {
    let Some(data) = item_data(receiver, ty) else {
        return std::ptr::null_mut();
    };
    // SAFETY: a new data object.
    unsafe { api::CFAutorelease(collections::new_data(data)) as Id }
}

unsafe extern "C" fn item_string_for_type(receiver: Id, _sel: Sel, ty: Id) -> Id {
    let Some(value) = item_data(receiver, ty) else {
        return std::ptr::null_mut();
    };
    let string = corefoundation::string::from_bytes(&value, false);
    // SAFETY: a new string object.
    unsafe { api::CFAutorelease(string) as Id }
}

unsafe extern "C" fn item_property_list_for_type(receiver: Id, _sel: Sel, ty: Id) -> Id {
    let ty = type_bytes(ty);
    current_flavors(receiver)
        .iter()
        .find(|entry| entry.ty == ty)
        .map_or(std::ptr::null_mut(), |entry| {
            // SAFETY: held by the clone until the caller's pool drains.
            unsafe { api::CFAutorelease(objc::arc::retain(entry.property_list as Id)) as Id }
        })
}

unsafe extern "C" fn item_available_type_from_array(receiver: Id, _sel: Sel, types: Id) -> Id {
    let requested = unsafe { collections::array(types as CFTypeRef) }
        .map(|array| {
            array
                .values
                .iter()
                .map(|value| type_bytes(*value as Id))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let flavors = current_flavors(receiver);
    let Some(ty) = requested
        .into_iter()
        .find(|ty| has_entry_for_type(&flavors, ty))
    else {
        return std::ptr::null_mut();
    };
    let result = corefoundation::string::from_bytes(&ty, false);
    // SAFETY: a new string object.
    unsafe { api::CFAutorelease(result) as Id }
}

unsafe extern "C" fn release_globally(_receiver: Id, _sel: Sel) {}

pub(crate) fn install() {
    let class = class();
    class_methods!(class, {
        "generalPasteboard" => general_pasteboard, c"@16@0:8";
        "pasteboardWithName:" => pasteboard_with_name, c"@24@0:8@16";
        "pasteboardWithUniqueName" => pasteboard_with_unique_name, c"@16@0:8";
        "removePasteboardWithName:" => remove_pasteboard_with_name, c"v24@0:8@16";
    });
    methods!(class, {
        "name" => name, c"@16@0:8";
        "initWithName:" => init_with_name, c"@24@0:8@16";
        "types" => types, c"@16@0:8";
        "changeCount" => change_count, c"q16@0:8";
        "clearContents" => clear_contents, c"q16@0:8";
        "declareTypes:owner:" => declare_types, c"q32@0:8@16@24";
        "addTypes:owner:" => add_types, c"q32@0:8@16@24";
        "setData:forType:" => set_data, c"c32@0:8@16@24";
        "dataForType:" => data_for_type, c"@24@0:8@16";
        "setString:forType:" => set_string, c"c32@0:8@16@24";
        "stringForType:" => string_for_type, c"@24@0:8@16";
        "setPropertyList:forType:" => set_property_list, c"c32@0:8@16@24";
        "propertyListForType:" => property_list_for_type, c"@24@0:8@16";
        "availableTypeFromArray:" => available_type_from_array, c"@24@0:8@16";
        "prepareForNewContentsWithOptions:" => prepare_for_new_contents, c"q24@0:8Q16";
        "writeObjects:" => write_objects, c"c24@0:8@16";
        "canReadObjectForClasses:options:" => can_read_objects, c"c32@0:8@16@24";
        "readObjectsForClasses:options:" => read_objects, c"@32@0:8@16@24";
        "releaseGlobally" => release_globally, c"v16@0:8";
        "pasteboardItems" => pasteboard_items, c"@16@0:8";
    });
    methods!(item_class(), {
        "dealloc" => item_dealloc, c"v16@0:8";
        "types" => item_types, c"@16@0:8";
        "dataForType:" => item_data_for_type, c"@24@0:8@16";
        "stringForType:" => item_string_for_type, c"@24@0:8@16";
        "propertyListForType:" => item_property_list_for_type, c"@24@0:8@16";
        "availableTypeFromArray:" => item_available_type_from_array, c"@24@0:8@16";
        "setData:forType:" => item_set_data, c"c32@0:8@16@24";
        "setString:forType:" => item_set_string, c"c32@0:8@16@24";
        "setPropertyList:forType:" => item_set_property_list, c"c32@0:8@16@24";
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `NSGeneralPboard` names the board `+generalPasteboard` answers.
    #[test]
    fn the_general_board_is_the_one_its_name_constant_names() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        let name = corefoundation::string::from_bytes(b"Apple CFPasteboard general", false) as Id;
        // SAFETY: the two class methods' signatures.
        let (general, by_name) = unsafe {
            (
                general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard")),
                pasteboard_with_name(
                    std::ptr::null_mut(),
                    objc::sel::get("pasteboardWithName:"),
                    name,
                ),
            )
        };
        assert_eq!(general, by_name);
    }

    /// Another application's copy shows in the general board's change count,
    /// which is how a program polling it notices.
    #[test]
    fn change_count_notices_a_copy_made_elsewhere() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        // The desktop clipboard is the video subsystem's.
        if !sdl3::may_pump() || !sdl3::video::init_video() {
            return;
        }
        let sel = objc::sel::get("changeCount");
        // SAFETY: `+generalPasteboard` is `id (Class, SEL)`.
        let board = unsafe {
            general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard"))
        };
        assert!(sdl3::clipboard::set_text(b"first copy elsewhere"));
        // SAFETY: `-changeCount` on the general board.
        let before = unsafe { change_count(board, sel) };
        assert!(sdl3::clipboard::set_text(b"second copy elsewhere"));
        let after = unsafe { change_count(board, sel) };
        assert!(after > before, "{before} -> {after}");
        let ty = corefoundation::string::from_bytes(STRING.as_bytes(), false) as Id;
        // SAFETY: `-stringForType:` on the general board.
        let read = unsafe { string_for_type(board, objc::sel::get("stringForType:"), ty) };
        assert_eq!(
            unsafe { foundation::string::bytes(read) },
            b"second copy elsewhere"
        );
    }

    #[test]
    fn general_pasteboard_keeps_string_data_and_type_order() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        let board = unsafe {
            general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard"))
        };
        let ty = corefoundation::string::from_bytes(STRING.as_bytes(), false) as Id;
        let text = corefoundation::string::from_bytes(b"paste me", false) as Id;
        assert_eq!(
            unsafe { set_string(board, objc::sel::get("setString:forType:"), text, ty) },
            1
        );
        let read = unsafe { string_for_type(board, objc::sel::get("stringForType:"), ty) };
        assert_eq!(unsafe { foundation::string::bytes(read) }, b"paste me");
        let types = unsafe { types(board, objc::sel::get("types")) };
        let array = unsafe { collections::array(types as CFTypeRef) }.expect("array");
        assert_eq!(array.values.len(), 1);
        assert_eq!(
            unsafe { foundation::string::bytes(array.values[0] as Id) },
            STRING.as_bytes()
        );
    }

    #[test]
    fn named_pasteboards_keep_data_and_support_object_reading() {
        crate::bootstrap();
        let name = corefoundation::string::from_bytes(b"pasteboard-test", false) as Id;
        let board = unsafe {
            pasteboard_with_name(
                std::ptr::null_mut(),
                objc::sel::get("pasteboardWithName:"),
                name,
            )
        };
        let ty = corefoundation::string::from_bytes(STRING.as_bytes(), false) as Id;
        let data = collections::new_data(b"bytes".to_vec()) as Id;
        assert_eq!(
            unsafe { set_data(board, objc::sel::get("setData:forType:"), data, ty) },
            1
        );
        let copied = unsafe { data_for_type(board, objc::sel::get("dataForType:"), ty) };
        assert_eq!(
            unsafe { collections::data(copied as CFTypeRef) }.expect("data"),
            b"bytes"
        );

        let string = corefoundation::string::from_bytes(b"object", false) as Id;
        let objects =
            collections::new_array(&[string as CFTypeRef], Policy::from_type_callbacks(), false)
                as Id;
        assert_eq!(
            unsafe { write_objects(board, objc::sel::get("writeObjects:"), objects) },
            1
        );
        let string_class = objc::class::ptr(objc::class::lookup(c"NSString").expect("NSString"));
        let classes = collections::new_array(
            &[string_class as CFTypeRef],
            Policy::from_type_callbacks(),
            false,
        ) as Id;
        assert_eq!(
            unsafe {
                can_read_objects(
                    board,
                    objc::sel::get("canReadObjectForClasses:options:"),
                    classes,
                    std::ptr::null_mut(),
                )
            },
            1
        );
        let read = unsafe {
            read_objects(
                board,
                objc::sel::get("readObjectsForClasses:options:"),
                classes,
                std::ptr::null_mut(),
            )
        };
        let read = unsafe { collections::array(read as CFTypeRef) }.expect("array");
        assert_eq!(
            unsafe { foundation::string::bytes(read.values[0] as Id) },
            b"object"
        );
    }

    fn item_string(item: Id) -> Option<Vec<u8>> {
        let ty = corefoundation::string::from_bytes(STRING.as_bytes(), false) as Id;
        // SAFETY: `-stringForType:` on an `NSPasteboardItem`.
        let read = unsafe { item_string_for_type(item, objc::sel::get("stringForType:"), ty) };
        (!read.is_null()).then(|| unsafe { foundation::string::bytes(read) })
    }

    /// Each written string is its own item, and an item stops answering once
    /// its board is cleared.
    #[test]
    fn pasteboard_items_split_written_strings_and_go_stale_on_change() {
        crate::bootstrap();
        let name = corefoundation::string::from_bytes(b"pasteboard-items-test", false) as Id;
        let board = unsafe {
            pasteboard_with_name(
                std::ptr::null_mut(),
                objc::sel::get("pasteboardWithName:"),
                name,
            )
        };
        let sel = objc::sel::get("pasteboardItems");
        unsafe { clear_contents(board, objc::sel::get("clearContents")) };
        let empty = unsafe { pasteboard_items(board, sel) };
        assert!(
            unsafe { collections::array(empty as CFTypeRef) }
                .expect("array")
                .values
                .is_empty()
        );

        let first = corefoundation::string::from_bytes(b"first", false);
        let second = corefoundation::string::from_bytes(b"second", false);
        let objects =
            collections::new_array(&[first, second], Policy::from_type_callbacks(), false) as Id;
        assert_eq!(
            unsafe { write_objects(board, objc::sel::get("writeObjects:"), objects) },
            1
        );
        let items = unsafe { pasteboard_items(board, sel) };
        let items = unsafe { collections::array(items as CFTypeRef) }.expect("array");
        let items: Vec<Id> = items.values.iter().map(|item| *item as Id).collect();
        assert_eq!(items.len(), 2);
        assert_eq!(item_string(items[0]).as_deref(), Some(&b"first"[..]));
        assert_eq!(item_string(items[1]).as_deref(), Some(&b"second"[..]));

        unsafe { clear_contents(board, objc::sel::get("clearContents")) };
        assert_eq!(item_string(items[0]), None);
        let types = unsafe { item_types(items[1], objc::sel::get("types")) };
        assert!(
            unsafe { collections::array(types as CFTypeRef) }
                .expect("array")
                .values
                .is_empty()
        );
    }

    /// An item made by the program carries all its flavours onto the board,
    /// and is the board's from then on.
    #[test]
    fn written_items_keep_their_flavours_and_become_read_only() {
        crate::bootstrap();
        let name = corefoundation::string::from_bytes(b"pasteboard-write-items", false) as Id;
        let board = unsafe {
            pasteboard_with_name(
                std::ptr::null_mut(),
                objc::sel::get("pasteboardWithName:"),
                name,
            )
        };
        let text = corefoundation::string::from_bytes(STRING.as_bytes(), false) as Id;
        let html = corefoundation::string::from_bytes(HTML.as_bytes(), false) as Id;
        let item = objc::object::create_instance(item_class(), 0);
        let set_string = objc::sel::get("setString:forType:");
        let value = corefoundation::string::from_bytes(b"plain", false) as Id;
        assert_eq!(unsafe { item_set_string(item, set_string, value, text) }, 1);
        let markup = collections::new_data(b"<b>bold</b>".to_vec()) as Id;
        assert_eq!(
            unsafe { item_set_data(item, objc::sel::get("setData:forType:"), markup, html) },
            1
        );
        let second = corefoundation::string::from_bytes(b"second", false);
        let objects = collections::new_array(
            &[item as CFTypeRef, second],
            Policy::from_type_callbacks(),
            false,
        ) as Id;
        assert_eq!(
            unsafe { write_objects(board, objc::sel::get("writeObjects:"), objects) },
            1
        );

        let read = unsafe { data_for_type(board, objc::sel::get("dataForType:"), html) };
        assert_eq!(
            unsafe { collections::data(read as CFTypeRef) }.expect("data"),
            b"<b>bold</b>"
        );
        let items = unsafe { pasteboard_items(board, objc::sel::get("pasteboardItems")) };
        let items = unsafe { collections::array(items as CFTypeRef) }.expect("array");
        assert_eq!(items.values.len(), 2);
        assert_eq!(
            item_string(items.values[1] as Id).as_deref(),
            Some(&b"second"[..])
        );
        assert_eq!(item_string(item).as_deref(), Some(&b"plain"[..]));
        assert_eq!(unsafe { item_set_string(item, set_string, value, html) }, 0);
        // Already on a board, so it cannot be written again.
        assert_eq!(
            unsafe { write_objects(board, objc::sel::get("writeObjects:"), objects) },
            0
        );
    }

    fn sample_bitmap() -> crate::raster::Bitmap {
        let mut bitmap = crate::raster::Bitmap::new(2, 2);
        bitmap.pixels = vec![
            0xff, 0x00, 0x00, 0xff, // red
            0x00, 0xff, 0x00, 0xff, // green
            0x00, 0x00, 0xff, 0xff, // blue
            0x10, 0x20, 0x30, 0x80, // translucent
        ];
        bitmap
    }

    fn ns_string(value: &str) -> Id {
        corefoundation::string::from_bytes(value.as_bytes(), false) as Id
    }

    fn read_bytes(board: Id, ty: &str) -> Option<Vec<u8>> {
        let ty = ns_string(ty);
        // SAFETY: `-dataForType:` on a valid `NSPasteboard`.
        let data = unsafe { data_for_type(board, objc::sel::get("dataForType:"), ty) };
        if data.is_null() {
            return None;
        }
        unsafe { collections::data(data as CFTypeRef) }.cloned()
    }

    fn read_string(board: Id, ty: &str) -> Option<Vec<u8>> {
        let ty = ns_string(ty);
        // SAFETY: `-stringForType:` on a valid `NSPasteboard`.
        let value = unsafe { string_for_type(board, objc::sel::get("stringForType:"), ty) };
        if value.is_null() {
            return None;
        }
        Some(unsafe { foundation::string::bytes(value) })
    }

    fn available_type(board: Id, candidates: &[&str]) -> Option<Vec<u8>> {
        let list: Vec<CFTypeRef> = candidates
            .iter()
            .map(|t| ns_string(t) as CFTypeRef)
            .collect();
        let array = collections::new_array(&list, Policy::from_type_callbacks(), false) as Id;
        // SAFETY: `-availableTypeFromArray:` on a valid `NSPasteboard`.
        let found = unsafe {
            available_type_from_array(board, objc::sel::get("availableTypeFromArray:"), array)
        };
        if found.is_null() {
            return None;
        }
        Some(unsafe { foundation::string::bytes(found) })
    }

    #[test]
    fn png_encoder_produces_valid_crc_and_round_trips_through_raster_decode() {
        let original = sample_bitmap();
        let png = encode_png(&original).expect("encoded png");
        assert!(png.starts_with(PNG_SIGNATURE));
        // The PNG IEND chunk is fixed bytes ending in the IEEE CRC-32 0xae426082.
        assert!(png.ends_with(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82]));
        assert_eq!(crate::raster::decode(&png), Some(original));
    }

    #[test]
    fn rich_formats_round_trip_bidirectionally_between_sdl3_and_general_pasteboard() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() || !sdl3::video::init_video() {
            return;
        }
        let board = unsafe {
            general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard"))
        };

        // 1. Host -> Guest: multi-format HTML + RTF + PNG + TIFF + UTF-8 text.
        let bitmap = sample_bitmap();
        let png_bytes = encode_png(&bitmap).expect("png");
        let tiff_bytes = crate::raster::encode_tiff(&bitmap);
        let html_bytes = b"<p>Hello <b>world</b></p>".to_vec();
        let rtf_bytes = br"{\rtf1\ansi Hello \b world\b0}".to_vec();
        let plain_bytes = b"Hello world".to_vec();

        assert!(sdl3::clipboard::set_data(&[
            (MIME_TEXT_UTF8.into(), plain_bytes.clone()),
            (MIME_HTML.into(), html_bytes.clone()),
            (MIME_RTF.into(), rtf_bytes.clone()),
            (MIME_PNG.into(), png_bytes.clone()),
            (MIME_TIFF.into(), tiff_bytes.clone()),
        ]));

        let cc1 = unsafe { change_count(board, objc::sel::get("changeCount")) };
        // Polling again without an external change must not bump changeCount.
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc1
        );

        // Both modern UTIs and deprecated PboardType spellings resolve cleanly.
        assert_eq!(read_string(board, STRING), Some(plain_bytes.clone()));
        assert_eq!(read_string(board, "NSStringPboardType"), Some(plain_bytes));
        assert_eq!(read_bytes(board, HTML), Some(html_bytes.clone()));
        assert_eq!(read_bytes(board, "NSHTMLPboardType"), Some(html_bytes));
        assert_eq!(read_bytes(board, RTF), Some(rtf_bytes.clone()));
        assert_eq!(read_bytes(board, "NSRTFPboardType"), Some(rtf_bytes));
        assert_eq!(read_bytes(board, PNG), Some(png_bytes.clone()));
        assert_eq!(read_bytes(board, "NSPNGPboardType"), Some(png_bytes));
        assert_eq!(read_bytes(board, TIFF), Some(tiff_bytes.clone()));
        assert_eq!(read_bytes(board, "NSTIFFPboardType"), Some(tiff_bytes));
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc1
        );

        // 2. Host -> Guest with application/rtf alias.
        let app_rtf = br"{\rtf1\ansi app rtf}".to_vec();
        assert!(sdl3::clipboard::set_data(&[(
            MIME_APP_RTF.into(),
            app_rtf.clone()
        )]));
        let cc2 = unsafe { change_count(board, objc::sel::get("changeCount")) };
        assert!(cc2 > cc1);
        assert_eq!(read_bytes(board, RTF), Some(app_rtf));
        assert_eq!(read_string(board, STRING), None);
    }

    #[test]
    fn multi_representation_declare_and_set_publishes_all_formats_without_clobbering_or_looping() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() || !sdl3::video::init_video() {
            return;
        }
        let board = unsafe {
            general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard"))
        };

        let declared = collections::new_array(
            &[
                ns_string(RTF) as CFTypeRef,
                ns_string(HTML) as CFTypeRef,
                ns_string(STRING) as CFTypeRef,
                ns_string("com.rosemary.custom-type") as CFTypeRef,
            ],
            Policy::from_type_callbacks(),
            false,
        ) as Id;
        unsafe {
            declare_types(
                board,
                objc::sel::get("declareTypes:owner:"),
                declared,
                std::ptr::null_mut(),
            );
        }

        let rtf = br"{\rtf1\ansi multi}".to_vec();
        let html = b"<i>multi</i>".to_vec();
        let plain = b"multi".to_vec();
        let custom = b"private-mac-payload".to_vec();

        let rtf_data = collections::new_data(rtf.clone()) as Id;
        let html_data = collections::new_data(html.clone()) as Id;
        let custom_data = collections::new_data(custom.clone()) as Id;
        assert_eq!(
            unsafe {
                set_data(
                    board,
                    objc::sel::get("setData:forType:"),
                    rtf_data,
                    ns_string(RTF),
                )
            },
            1
        );
        assert_eq!(
            unsafe {
                set_data(
                    board,
                    objc::sel::get("setData:forType:"),
                    html_data,
                    ns_string(HTML),
                )
            },
            1
        );
        assert_eq!(
            unsafe {
                set_data(
                    board,
                    objc::sel::get("setData:forType:"),
                    custom_data,
                    ns_string("com.rosemary.custom-type"),
                )
            },
            1
        );
        assert_eq!(
            unsafe {
                set_string(
                    board,
                    objc::sel::get("setString:forType:"),
                    ns_string("multi"),
                    ns_string(STRING),
                )
            },
            1
        );

        // SDL3 must receive ALL mappable representations together, not just plain text.
        assert_eq!(sdl3::clipboard::data(MIME_RTF), Some(rtf.clone()));
        assert_eq!(sdl3::clipboard::data(MIME_APP_RTF), Some(rtf.clone()));
        assert_eq!(sdl3::clipboard::data(MIME_HTML), Some(html.clone()));
        assert_eq!(sdl3::clipboard::data(MIME_TEXT_UTF8), Some(plain.clone()));
        assert_eq!(sdl3::clipboard::data(MIME_TEXT_PLAIN), Some(plain.clone()));
        assert_eq!(sdl3::clipboard::text(), Some(plain.clone()));

        // Anti-loop: reading our own unchanged snapshot does not bump changeCount
        // and preserves the Mac-only custom flavor.
        let cc_after_write = unsafe { change_count(board, objc::sel::get("changeCount")) };
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc_after_write
        );
        assert_eq!(read_bytes(board, RTF), Some(rtf));
        assert_eq!(read_bytes(board, HTML), Some(html));
        assert_eq!(read_string(board, STRING), Some(plain));
        assert_eq!(read_bytes(board, "com.rosemary.custom-type"), Some(custom));
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc_after_write
        );

        // An external copy replaces the stale flavors and bumps changeCount.
        assert!(sdl3::clipboard::set_text(b"external overwrite"));
        let cc_external = unsafe { change_count(board, objc::sel::get("changeCount")) };
        assert!(cc_external > cc_after_write);
        assert_eq!(
            read_string(board, STRING),
            Some(b"external overwrite".to_vec())
        );
        assert_eq!(read_bytes(board, HTML), None);
        assert_eq!(read_bytes(board, RTF), None);
        assert_eq!(read_bytes(board, "com.rosemary.custom-type"), None);
    }

    #[test]
    fn png_and_tiff_convert_cleanly_in_both_directions_without_looping() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() || !sdl3::video::init_video() {
            return;
        }
        let board = unsafe {
            general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard"))
        };
        let bitmap = sample_bitmap();
        let png_bytes = encode_png(&bitmap).expect("png");
        let tiff_bytes = crate::raster::encode_tiff(&bitmap);

        // 1. Host offers only image/png; guest asks for public.tiff and NSTIFFPboardType.
        assert!(sdl3::clipboard::set_data(&[(
            MIME_PNG.into(),
            png_bytes.clone()
        )]));
        assert_eq!(
            available_type(board, &["NSTIFFPboardType"]),
            Some(b"NSTIFFPboardType".to_vec())
        );
        let converted_tiff = read_bytes(board, TIFF).expect("png converted to tiff");
        assert_eq!(crate::raster::decode(&converted_tiff), Some(bitmap.clone()));
        assert_eq!(read_bytes(board, PNG), Some(png_bytes));

        // 2. Guest writes only public.tiff; host receives both image/tiff and transcoded image/png.
        unsafe { clear_contents(board, objc::sel::get("clearContents")) };
        let tiff_data = collections::new_data(tiff_bytes.clone()) as Id;
        assert_eq!(
            unsafe {
                set_data(
                    board,
                    objc::sel::get("setData:forType:"),
                    tiff_data,
                    ns_string(TIFF),
                )
            },
            1
        );
        assert_eq!(sdl3::clipboard::data(MIME_TIFF), Some(tiff_bytes));
        let host_png = sdl3::clipboard::data(MIME_PNG).expect("tiff transcoded to png for host");
        assert_eq!(crate::raster::decode(&host_png), Some(bitmap));

        // Anti-loop: our transcoded PNG on the host must not trigger a re-import bump.
        let cc = unsafe { change_count(board, objc::sel::get("changeCount")) };
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc
        );
    }

    #[test]
    fn write_objects_and_clear_contents_sync_multi_flavor_items_and_clearing() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() || !sdl3::video::init_video() {
            return;
        }
        let board = unsafe {
            general_pasteboard(std::ptr::null_mut(), objc::sel::get("generalPasteboard"))
        };

        let png = encode_png(&sample_bitmap()).expect("png");
        let item = objc::object::create_instance(item_class(), 0);
        let png_data = collections::new_data(png.clone()) as Id;
        assert_eq!(
            unsafe {
                item_set_data(
                    item,
                    objc::sel::get("setData:forType:"),
                    png_data,
                    ns_string(PNG),
                )
            },
            1
        );
        assert_eq!(
            unsafe {
                item_set_string(
                    item,
                    objc::sel::get("setString:forType:"),
                    ns_string("caption"),
                    ns_string(STRING),
                )
            },
            1
        );
        let objects =
            collections::new_array(&[item as CFTypeRef], Policy::from_type_callbacks(), false)
                as Id;
        assert_eq!(
            unsafe { write_objects(board, objc::sel::get("writeObjects:"), objects) },
            1
        );
        assert_eq!(sdl3::clipboard::data(MIME_PNG), Some(png));
        assert_eq!(
            sdl3::clipboard::data(MIME_TEXT_UTF8),
            Some(b"caption".to_vec())
        );

        // Clearing via NSPasteboard clears SDL3 too.
        let cc_clear = unsafe { clear_contents(board, objc::sel::get("clearContents")) };
        assert_eq!(sdl3::clipboard::mime_types(), Some(Vec::new()));
        assert_eq!(sdl3::clipboard::has_text(), Some(false));
        assert_eq!(sdl3::clipboard::has_data(MIME_PNG), Some(false));
        assert_eq!(read_string(board, STRING), None);
        assert_eq!(read_bytes(board, PNG), None);
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc_clear
        );

        // External host clear is noticed once and clears the general pasteboard.
        assert!(sdl3::clipboard::set_text(b"before external clear"));
        let cc_before = unsafe { change_count(board, objc::sel::get("changeCount")) };
        assert_eq!(
            read_string(board, STRING),
            Some(b"before external clear".to_vec())
        );
        assert!(sdl3::clipboard::clear());
        let cc_after = unsafe { change_count(board, objc::sel::get("changeCount")) };
        assert!(cc_after > cc_before);
        assert_eq!(read_string(board, STRING), None);
        assert_eq!(
            unsafe { change_count(board, objc::sel::get("changeCount")) },
            cc_after
        );
    }
}
