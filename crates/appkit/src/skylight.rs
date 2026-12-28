//! `SkyLight.framework` (`SLS*` / `CGS*` private WindowServer SPI).
//!
//! Stock macOS `AppKit`, `CoreGraphics`, `RenderBox`, and `SwiftUI` talk to
//! WindowServer through `/System/Library/PrivateFrameworks/SkyLight.framework`.
//! This module provides Rosemary's bottom-floor `SLS*` and `CGS*` surface,
//! bridging display queries and window geometry/ordering to Rosemary's
//! SDL3/Wayland `screen` and `window` state while tracking SkyLight-owned
//! regions, windows, connections, and properties in-process.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use corefoundation::base::CFTypeRef;
use foundation::geometry::{NSPoint, NSRect, NSSize};
use objc::object::Id;

/// `kCGErrorSuccess` and `kCGErrorIllegalArgument`.
const CG_SUCCESS: i32 = 0;
const CG_ILLEGAL_ARGUMENT: i32 = 1001;

/// `CGSConnectionID` for the default process connection.
const MAIN_CONNECTION_ID: u32 = 1;

/// Standalone SkyLight window IDs start above typical SDL window IDs so the
/// two namespaces never collide.
const FIRST_SLS_WINDOW_ID: u32 = 0x1000_0000;

static NEXT_CONNECTION_ID: AtomicU32 = AtomicU32::new(2);
static NEXT_WINDOW_ID: AtomicU32 = AtomicU32::new(FIRST_SLS_WINDOW_ID);
static NEXT_UPDATE_TOKEN: AtomicU32 = AtomicU32::new(1);
static CURSOR_SEED: AtomicI32 = AtomicI32::new(1);

#[derive(Clone, Copy, Debug, Default)]
struct Region {
    bounds: NSRect,
    empty: bool,
}

#[derive(Debug)]
struct SlsWindow {
    cid: u32,
    bounds: NSRect,
    level: i32,
    alpha: f32,
    opaque: bool,
    ordered_in: bool,
    blur_radius: i32,
    tags: [u32; 2],
    title: String,
}

fn regions() -> &'static Mutex<HashSet<usize>> {
    static REGIONS: std::sync::OnceLock<Mutex<HashSet<usize>>> = std::sync::OnceLock::new();
    REGIONS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn windows() -> &'static Mutex<HashMap<u32, SlsWindow>> {
    static WINDOWS: std::sync::OnceLock<Mutex<HashMap<u32, SlsWindow>>> =
        std::sync::OnceLock::new();
    WINDOWS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn window_properties() -> &'static Mutex<HashMap<(u32, String), usize>> {
    static PROPS: std::sync::OnceLock<Mutex<HashMap<(u32, String), usize>>> =
        std::sync::OnceLock::new();
    PROPS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn connection_properties() -> &'static Mutex<HashMap<(u32, String), usize>> {
    static PROPS: std::sync::OnceLock<Mutex<HashMap<(u32, String), usize>>> =
        std::sync::OnceLock::new();
    PROPS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn cf_string_to_rust(key: CFTypeRef) -> Option<String> {
    if key.is_null() {
        return None;
    }
    // SAFETY: caller provides a live `CFStringRef`.
    unsafe { corefoundation::string::as_string(key) }
        .map(|s| String::from_utf8_lossy(&s.utf8()).into_owned())
}

fn read_region(rgn: *const c_void) -> Option<Region> {
    let addr = rgn as usize;
    if addr == 0 {
        return None;
    }
    let guard = lock(regions());
    if !guard.contains(&addr) {
        return None;
    }
    // SAFETY: `addr` is in the live `regions()` set and was created via `Box::into_raw`.
    Some(unsafe { *(addr as *const Region) })
}

fn find_appkit_window(wid: u32) -> Option<Id> {
    if wid == 0 || wid >= FIRST_SLS_WINDOW_ID {
        return None;
    }
    crate::window::all().into_iter().find(|&win| {
        // SAFETY: `win` is a live `NSWindow` from `window::all()`.
        let sdl = unsafe { crate::window::sdl_window(win) };
        !sdl.is_null() && sdl3::video::window_id(sdl) == wid
    })
}

fn display_uuid_string(display: u32) -> String {
    format!("00000000-0000-0000-0000-{display:012x}")
}

fn primary_display_uuid() -> String {
    let id = sdl3::video::displays().first().copied().unwrap_or(1);
    display_uuid_string(id)
}

fn make_cf_string(text: &str) -> CFTypeRef {
    corefoundation::string::from_bytes(text.as_bytes(), false)
}

// ---------------------------------------------------------------------------
// Connections & Sessions
// ---------------------------------------------------------------------------

/// `CGSConnectionID SLSMainConnectionID(void)` / `CGSMainConnectionID(void)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSMainConnectionID() -> u32 {
    MAIN_CONNECTION_ID
}

/// `CGSConnectionID SLSDefaultConnectionForThread(void)` / `CGSDefaultConnectionForThread(void)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSDefaultConnectionForThread() -> u32 {
    MAIN_CONNECTION_ID
}

/// `CGError SLSNewConnection(int attr, CGSConnectionID *out_cid)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSNewConnection(_attr: i32, out_cid: *mut u32) -> i32 {
    if out_cid.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let cid = NEXT_CONNECTION_ID.fetch_add(1, Ordering::Relaxed);
    // SAFETY: caller states `out_cid` is writable.
    unsafe { out_cid.write(cid) };
    CG_SUCCESS
}

/// `CGError SLSReleaseConnection(CGSConnectionID cid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSReleaseConnection(cid: u32) -> i32 {
    if cid > MAIN_CONNECTION_ID {
        let mut props = lock(connection_properties());
        let removed: Vec<usize> = props
            .iter()
            .filter_map(|(&(c, _), &val)| (c == cid).then_some(val))
            .collect();
        props.retain(|&(c, _), _| c != cid);
        drop(props);
        for val in removed {
            if val != 0 {
                // SAFETY: retained by `SLSSetConnectionProperty`.
                unsafe { corefoundation::api::CFRelease(val as CFTypeRef) };
            }
        }
    }
    CG_SUCCESS
}

/// `CGError SLSCreateSession(CGSConnectionID cid, ...)`: no-op local session.
#[allow(non_snake_case)]
pub extern "C" fn SLSCreateSession(_cid: u32) -> i32 {
    CG_SUCCESS
}

/// `CFDictionaryRef SLSCopyCurrentSessionDictionary(void)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSCopyCurrentSessionDictionary() -> CFTypeRef {
    // SAFETY: forwards to `screen::CGSessionCopyCurrentDictionary`.
    unsafe { crate::screen::CGSessionCopyCurrentDictionary() }
}

/// `bool SLSServerIsConnected(void)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSServerIsConnected() -> bool {
    true
}

/// `CGError SLSGetConnectionIDForPSN(CGSConnectionID cid, const void *psn, CGSConnectionID *out_cid)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetConnectionIDForPSN(
    cid: u32,
    _psn: *const c_void,
    out_cid: *mut u32,
) -> i32 {
    if out_cid.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    // SAFETY: caller states `out_cid` is writable.
    unsafe { out_cid.write(if cid == 0 { MAIN_CONNECTION_ID } else { cid }) };
    CG_SUCCESS
}

/// `uint32_t SLSDisableUpdate(CGSConnectionID cid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSDisableUpdate(_cid: u32) -> u32 {
    NEXT_UPDATE_TOKEN.fetch_add(1, Ordering::Relaxed)
}

/// `CGError SLSReenableUpdate(CGSConnectionID cid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSReenableUpdate(_cid: u32) -> i32 {
    CG_SUCCESS
}

/// `CGError SLSFlushWindow(CGSConnectionID cid, uint32_t wid, void *rgn)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSFlushWindow(_cid: u32, _wid: u32, _rgn: *const c_void) -> i32 {
    CG_SUCCESS
}

/// `CGError SLSSetConnectionProperty(CGSConnectionID cid, CGSConnectionID target_cid,
/// CFStringRef key, CFTypeRef value)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSSetConnectionProperty(
    _cid: u32,
    target_cid: u32,
    key: CFTypeRef,
    value: CFTypeRef,
) -> i32 {
    let Some(key) = cf_string_to_rust(key) else {
        return CG_ILLEGAL_ARGUMENT;
    };
    let cid = if target_cid == 0 {
        MAIN_CONNECTION_ID
    } else {
        target_cid
    };
    let retained = if value.is_null() {
        0
    } else {
        // SAFETY: caller provides a live CF object.
        unsafe { corefoundation::api::CFRetain(value) as usize }
    };
    let previous = {
        let mut props = lock(connection_properties());
        if retained == 0 {
            props.remove(&(cid, key))
        } else {
            props.insert((cid, key), retained)
        }
    };
    if let Some(old) = previous
        && old != 0
    {
        // SAFETY: previously retained here.
        unsafe { corefoundation::api::CFRelease(old as CFTypeRef) };
    }
    CG_SUCCESS
}

/// `CGError SLSCopyConnectionProperty(CGSConnectionID cid, CGSConnectionID target_cid,
/// CFStringRef key, CFTypeRef *out_value)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSCopyConnectionProperty(
    _cid: u32,
    target_cid: u32,
    key: CFTypeRef,
    out_value: *mut CFTypeRef,
) -> i32 {
    if out_value.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let Some(key) = cf_string_to_rust(key) else {
        // SAFETY: caller states `out_value` is writable.
        unsafe { out_value.write(std::ptr::null()) };
        return CG_ILLEGAL_ARGUMENT;
    };
    let cid = if target_cid == 0 {
        MAIN_CONNECTION_ID
    } else {
        target_cid
    };
    let found = lock(connection_properties()).get(&(cid, key)).copied();
    let result = match found {
        Some(val) if val != 0 => {
            // SAFETY: live retained CF object stored in `connection_properties()`.
            unsafe { corefoundation::api::CFRetain(val as CFTypeRef) }
        }
        _ => std::ptr::null(),
    };
    // SAFETY: caller states `out_value` is writable.
    unsafe { out_value.write(result) };
    CG_SUCCESS
}

/// `CGError SLSRegisterConnectionNotifyProc(...)` / `SLSRemoveConnectionNotifyProc(...)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSRegisterConnectionNotifyProc(
    _cid: u32,
    _proc: *const c_void,
    _event: u32,
    _user_data: *mut c_void,
) -> i32 {
    CG_SUCCESS
}

#[allow(non_snake_case)]
pub extern "C" fn SLSRemoveConnectionNotifyProc(
    _cid: u32,
    _proc: *const c_void,
    _event: u32,
    _user_data: *mut c_void,
) -> i32 {
    CG_SUCCESS
}

// ---------------------------------------------------------------------------
// Regions (`CGSRegionRef` / `SLSRegionRef`)
// ---------------------------------------------------------------------------

/// `CGError SLSNewRegionWithRect(const CGRect *rect, CGSRegionRef *out_rgn)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSNewRegionWithRect(
    rect: *const NSRect,
    out_rgn: *mut *mut c_void,
) -> i32 {
    if out_rgn.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let bounds = if rect.is_null() {
        NSRect::default()
    } else {
        // SAFETY: caller states `rect` is readable.
        unsafe { rect.read() }
    };
    let empty = bounds.size.width <= 0.0 || bounds.size.height <= 0.0;
    let ptr = Box::into_raw(Box::new(Region { bounds, empty })) as *mut c_void;
    lock(regions()).insert(ptr as usize);
    // SAFETY: caller states `out_rgn` is writable.
    unsafe { out_rgn.write(ptr) };
    CG_SUCCESS
}

/// `CGError SLSNewEmptyRegion(CGSRegionRef *out_rgn)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSNewEmptyRegion(out_rgn: *mut *mut c_void) -> i32 {
    if out_rgn.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let ptr = Box::into_raw(Box::new(Region {
        bounds: NSRect::default(),
        empty: true,
    })) as *mut c_void;
    lock(regions()).insert(ptr as usize);
    // SAFETY: caller states `out_rgn` is writable.
    unsafe { out_rgn.write(ptr) };
    CG_SUCCESS
}

/// `CGError SLSReleaseRegion(CGSRegionRef rgn)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSReleaseRegion(rgn: *mut c_void) -> i32 {
    let addr = rgn as usize;
    if addr != 0 && lock(regions()).remove(&addr) {
        // SAFETY: `addr` was allocated by `Box::into_raw(Box::new(Region { .. }))`.
        drop(unsafe { Box::from_raw(addr as *mut Region) });
    }
    CG_SUCCESS
}

/// `CGError SLSGetRegionBounds(CGSRegionRef rgn, CGRect *out_rect)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetRegionBounds(rgn: *const c_void, out_rect: *mut NSRect) -> i32 {
    if out_rect.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let bounds = read_region(rgn).map(|r| r.bounds).unwrap_or_default();
    // SAFETY: caller states `out_rect` is writable.
    unsafe { out_rect.write(bounds) };
    CG_SUCCESS
}

/// `bool SLSRegionIsEmpty(CGSRegionRef rgn)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSRegionIsEmpty(rgn: *const c_void) -> bool {
    read_region(rgn).is_none_or(|r| r.empty)
}

// ---------------------------------------------------------------------------
// Windows
// ---------------------------------------------------------------------------

fn create_window_record(cid: u32, x: f32, y: f32, shape_rgn: *const c_void) -> u32 {
    let mut bounds = read_region(shape_rgn).map(|r| r.bounds).unwrap_or_default();
    bounds.origin.x += f64::from(x);
    bounds.origin.y += f64::from(y);
    let wid = NEXT_WINDOW_ID.fetch_add(1, Ordering::Relaxed);
    lock(windows()).insert(
        wid,
        SlsWindow {
            cid: if cid == 0 { MAIN_CONNECTION_ID } else { cid },
            bounds,
            level: 0,
            alpha: 1.0,
            opaque: true,
            ordered_in: false,
            blur_radius: 0,
            tags: [0, 0],
            title: String::new(),
        },
    );
    wid
}

/// `CGError SLSNewWindowWithOpaqueShape(CGSConnectionID cid, int backing_type,
/// float x, float y, CGSRegionRef shape, CGSRegionRef opaque_shape, int flags,
/// uint32_t *tags, int max_tag_size, uint32_t *out_wid)`.
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe extern "C" fn SLSNewWindowWithOpaqueShape(
    cid: u32,
    _backing_type: i32,
    x: f32,
    y: f32,
    shape_rgn: *const c_void,
    _opaque_rgn: *const c_void,
    _flags: i32,
    tags: *const u32,
    max_tag_size: i32,
    out_wid: *mut u32,
) -> i32 {
    if out_wid.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let wid = create_window_record(cid, x, y, shape_rgn);
    if !tags.is_null() && max_tag_size > 0 {
        let mut guard = lock(windows());
        if let Some(win) = guard.get_mut(&wid) {
            // SAFETY: caller passed `tags` with at least 1 word (`max_tag_size` in bits).
            win.tags[0] = unsafe { tags.read() };
            if max_tag_size >= 64 {
                win.tags[1] = unsafe { tags.add(1).read() };
            }
        }
    }
    // SAFETY: caller states `out_wid` is writable.
    unsafe { out_wid.write(wid) };
    CG_SUCCESS
}

/// `CGError SLSNewWindow(CGSConnectionID cid, int backing_type, float x, float y,
/// CGSRegionRef shape, uint32_t *out_wid)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSNewWindow(
    cid: u32,
    _backing_type: i32,
    x: f32,
    y: f32,
    shape_rgn: *const c_void,
    out_wid: *mut u32,
) -> i32 {
    if out_wid.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let wid = create_window_record(cid, x, y, shape_rgn);
    // SAFETY: caller states `out_wid` is writable.
    unsafe { out_wid.write(wid) };
    CG_SUCCESS
}

/// `CGError SLSReleaseWindow(CGSConnectionID cid, uint32_t wid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSReleaseWindow(_cid: u32, wid: u32) -> i32 {
    lock(windows()).remove(&wid);
    let removed: Vec<usize> = {
        let mut props = lock(window_properties());
        let vals: Vec<usize> = props
            .iter()
            .filter_map(|(&(w, _), &val)| (w == wid).then_some(val))
            .collect();
        props.retain(|&(w, _), _| w != wid);
        vals
    };
    for val in removed {
        if val != 0 {
            // SAFETY: retained by `SLSSetWindowProperty`.
            unsafe { corefoundation::api::CFRelease(val as CFTypeRef) };
        }
    }
    CG_SUCCESS
}

/// `CGError SLSOrderWindow(CGSConnectionID cid, uint32_t wid, int mode, uint32_t relative_to)`.
///
/// `mode == 0` is `kCGSOrderOut`; non-zero orders the window in (`Above`/`Below`).
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSOrderWindow(
    _cid: u32,
    wid: u32,
    mode: i32,
    _relative_to: u32,
) -> i32 {
    if let Some(win) = find_appkit_window(wid) {
        let sel = if mode == 0 {
            objc::sel::get("orderOut:")
        } else {
            objc::sel::get("orderFront:")
        };
        // SAFETY: `-orderOut:` and `-orderFront:` are `void (id, SEL, id)`.
        unsafe {
            let f: unsafe extern "C" fn(Id, objc::sel::Sel, Id) =
                std::mem::transmute(objc::msg::entry());
            f(win, sel, std::ptr::null_mut());
        }
        return CG_SUCCESS;
    }
    if let Some(win) = lock(windows()).get_mut(&wid) {
        win.ordered_in = mode != 0;
    }
    CG_SUCCESS
}

/// `CGError SLSSetWindowShape(CGSConnectionID cid, uint32_t wid, float x_off,
/// float y_off, CGSRegionRef shape_rgn)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSSetWindowShape(
    _cid: u32,
    wid: u32,
    x_off: f32,
    y_off: f32,
    shape_rgn: *const c_void,
) -> i32 {
    let mut bounds = read_region(shape_rgn).map(|r| r.bounds).unwrap_or_default();
    bounds.origin.x += f64::from(x_off);
    bounds.origin.y += f64::from(y_off);
    if let Some(win) = lock(windows()).get_mut(&wid) {
        win.bounds = bounds;
    }
    CG_SUCCESS
}

/// `CGError SLSMoveWindow(CGSConnectionID cid, uint32_t wid, const CGPoint *point)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSMoveWindow(_cid: u32, wid: u32, point: *const NSPoint) -> i32 {
    if point.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    // SAFETY: caller states `point` is readable.
    let origin = unsafe { point.read() };
    if let Some(win) = lock(windows()).get_mut(&wid) {
        win.bounds.origin = origin;
    }
    CG_SUCCESS
}

/// `CGError SLSGetWindowBounds(CGSConnectionID cid, uint32_t wid, CGRect *out_rect)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetWindowBounds(_cid: u32, wid: u32, out_rect: *mut NSRect) -> i32 {
    if out_rect.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let rect = if let Some(win) = find_appkit_window(wid) {
        crate::window::surface_frame(win).unwrap_or_else(|| {
            // SAFETY: `-frame` is `NSRect (id, SEL)`.
            unsafe { objc::msg_send!(win, objc::sel::get("frame"); NSRect) }
        })
    } else {
        lock(windows())
            .get(&wid)
            .map(|w| w.bounds)
            .unwrap_or_default()
    };
    // SAFETY: caller states `out_rect` is writable.
    unsafe { out_rect.write(rect) };
    CG_SUCCESS
}

/// `CGError SLSSetWindowLevel(CGSConnectionID cid, uint32_t wid, int level)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSSetWindowLevel(_cid: u32, wid: u32, level: i32) -> i32 {
    if let Some(win) = lock(windows()).get_mut(&wid) {
        win.level = level;
    }
    CG_SUCCESS
}

/// `CGError SLSGetWindowLevel(CGSConnectionID cid, uint32_t wid, int *out_level)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetWindowLevel(_cid: u32, wid: u32, out_level: *mut i32) -> i32 {
    if out_level.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let level = lock(windows()).get(&wid).map_or(0, |w| w.level);
    // SAFETY: caller states `out_level` is writable.
    unsafe { out_level.write(level) };
    CG_SUCCESS
}

/// `CGError SLSSetWindowAlpha(CGSConnectionID cid, uint32_t wid, float alpha)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSSetWindowAlpha(_cid: u32, wid: u32, alpha: f32) -> i32 {
    if let Some(win) = lock(windows()).get_mut(&wid) {
        win.alpha = alpha;
    }
    CG_SUCCESS
}

/// `CGError SLSGetWindowAlpha(CGSConnectionID cid, uint32_t wid, float *out_alpha)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetWindowAlpha(_cid: u32, wid: u32, out_alpha: *mut f32) -> i32 {
    if out_alpha.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let alpha = lock(windows()).get(&wid).map_or(1.0, |w| w.alpha);
    // SAFETY: caller states `out_alpha` is writable.
    unsafe { out_alpha.write(alpha) };
    CG_SUCCESS
}

/// `CGError SLSSetWindowOpacity(CGSConnectionID cid, uint32_t wid, bool opaque)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSSetWindowOpacity(_cid: u32, wid: u32, opaque: bool) -> i32 {
    if let Some(win) = lock(windows()).get_mut(&wid) {
        win.opaque = opaque;
    }
    CG_SUCCESS
}

/// `CGError SLSSetWindowProperty(CGSConnectionID cid, uint32_t wid,
/// CFStringRef key, CFTypeRef value)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSSetWindowProperty(
    _cid: u32,
    wid: u32,
    key: CFTypeRef,
    value: CFTypeRef,
) -> i32 {
    let Some(key) = cf_string_to_rust(key) else {
        return CG_ILLEGAL_ARGUMENT;
    };
    let retained = if value.is_null() {
        0
    } else {
        // SAFETY: caller provides a live CF object.
        unsafe { corefoundation::api::CFRetain(value) as usize }
    };
    let previous = {
        let mut props = lock(window_properties());
        if retained == 0 {
            props.remove(&(wid, key))
        } else {
            props.insert((wid, key), retained)
        }
    };
    if let Some(old) = previous
        && old != 0
    {
        // SAFETY: previously retained here.
        unsafe { corefoundation::api::CFRelease(old as CFTypeRef) };
    }
    CG_SUCCESS
}

/// `CGError SLSCopyWindowProperty(CGSConnectionID cid, uint32_t wid,
/// CFStringRef key, CFTypeRef *out_value)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSCopyWindowProperty(
    _cid: u32,
    wid: u32,
    key: CFTypeRef,
    out_value: *mut CFTypeRef,
) -> i32 {
    if out_value.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let Some(key) = cf_string_to_rust(key) else {
        // SAFETY: caller states `out_value` is writable.
        unsafe { out_value.write(std::ptr::null()) };
        return CG_ILLEGAL_ARGUMENT;
    };
    let found = lock(window_properties()).get(&(wid, key)).copied();
    let result = match found {
        Some(val) if val != 0 => {
            // SAFETY: live retained CF object stored in `window_properties()`.
            unsafe { corefoundation::api::CFRetain(val as CFTypeRef) }
        }
        _ => std::ptr::null(),
    };
    // SAFETY: caller states `out_value` is writable.
    unsafe { out_value.write(result) };
    CG_SUCCESS
}

/// `CGError SLSSetWindowTitle(CGSConnectionID cid, uint32_t wid, CFStringRef title)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSSetWindowTitle(_cid: u32, wid: u32, title: CFTypeRef) -> i32 {
    if let Some(text) = cf_string_to_rust(title)
        && let Some(win) = lock(windows()).get_mut(&wid)
    {
        win.title = text;
    }
    CG_SUCCESS
}

/// `CGError SLSSetWindowTags(CGSConnectionID cid, uint32_t wid, const uint32_t *tags, int max_tag_size)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSSetWindowTags(
    _cid: u32,
    wid: u32,
    tags: *const u32,
    max_tag_size: i32,
) -> i32 {
    if tags.is_null() || max_tag_size <= 0 {
        return CG_SUCCESS;
    }
    if let Some(win) = lock(windows()).get_mut(&wid) {
        // SAFETY: caller provides `tags` of at least 1 word.
        win.tags[0] |= unsafe { tags.read() };
        if max_tag_size >= 64 {
            win.tags[1] |= unsafe { tags.add(1).read() };
        }
    }
    CG_SUCCESS
}

/// `CGError SLSClearWindowTags(CGSConnectionID cid, uint32_t wid, const uint32_t *tags, int max_tag_size)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSClearWindowTags(
    _cid: u32,
    wid: u32,
    tags: *const u32,
    max_tag_size: i32,
) -> i32 {
    if tags.is_null() || max_tag_size <= 0 {
        return CG_SUCCESS;
    }
    if let Some(win) = lock(windows()).get_mut(&wid) {
        // SAFETY: caller provides `tags` of at least 1 word.
        win.tags[0] &= !unsafe { tags.read() };
        if max_tag_size >= 64 {
            win.tags[1] &= !unsafe { tags.add(1).read() };
        }
    }
    CG_SUCCESS
}

/// `CGError SLSGetWindowTags(CGSConnectionID cid, uint32_t wid, uint32_t *tags, int max_tag_size)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetWindowTags(
    _cid: u32,
    wid: u32,
    tags: *mut u32,
    max_tag_size: i32,
) -> i32 {
    if tags.is_null() || max_tag_size <= 0 {
        return CG_ILLEGAL_ARGUMENT;
    }
    let stored = lock(windows()).get(&wid).map_or([0, 0], |w| w.tags);
    // SAFETY: caller provides writable `tags`.
    unsafe {
        tags.write(stored[0]);
        if max_tag_size >= 64 {
            tags.add(1).write(stored[1]);
        }
    }
    CG_SUCCESS
}

/// `CGError SLSSetWindowBackgroundBlurRadius(CGSConnectionID cid, NSInteger wid, int radius)`
/// / `CGSSetWindowBackgroundBlurRadius`.
#[allow(non_snake_case)]
pub extern "C" fn SLSSetWindowBackgroundBlurRadius(_cid: u32, wid: isize, radius: i32) -> i32 {
    if wid > 0
        && let Some(win) = lock(windows()).get_mut(&(wid as u32))
    {
        win.blur_radius = radius;
    }
    CG_SUCCESS
}

/// `CGError SLSGetWindowOwner(CGSConnectionID cid, uint32_t wid, CGSConnectionID *out_cid)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetWindowOwner(_cid: u32, wid: u32, out_cid: *mut u32) -> i32 {
    if out_cid.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let owner = lock(windows())
        .get(&wid)
        .map_or(MAIN_CONNECTION_ID, |w| w.cid);
    // SAFETY: caller states `out_cid` is writable.
    unsafe { out_cid.write(owner) };
    CG_SUCCESS
}

/// `CGError SLSWindowIsOrderedIn(CGSConnectionID cid, uint32_t wid, uint8_t *out_ordered)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSWindowIsOrderedIn(_cid: u32, wid: u32, out_ordered: *mut u8) -> i32 {
    if out_ordered.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let ordered = if let Some(win) = find_appkit_window(wid) {
        crate::window::is_shown(win)
    } else {
        lock(windows()).get(&wid).is_some_and(|w| w.ordered_in)
    };
    // SAFETY: caller states `out_ordered` is writable.
    unsafe { out_ordered.write(u8::from(ordered)) };
    CG_SUCCESS
}

fn collect_onscreen_window_ids() -> Vec<u32> {
    let mut ids: Vec<u32> = crate::window::all()
        .into_iter()
        .filter(|&w| crate::window::is_shown(w))
        .filter_map(|w| {
            // SAFETY: live `NSWindow`.
            let sdl = unsafe { crate::window::sdl_window(w) };
            (!sdl.is_null()).then(|| sdl3::video::window_id(sdl))
        })
        .collect();
    ids.extend(
        lock(windows())
            .iter()
            .filter_map(|(&wid, w)| w.ordered_in.then_some(wid)),
    );
    ids
}

/// `CGError SLSGetOnScreenWindowCount(CGSConnectionID cid, CGSConnectionID target_cid, int *out_count)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetOnScreenWindowCount(
    _cid: u32,
    _target_cid: u32,
    out_count: *mut i32,
) -> i32 {
    if out_count.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let count = collect_onscreen_window_ids().len() as i32;
    // SAFETY: caller states `out_count` is writable.
    unsafe { out_count.write(count) };
    CG_SUCCESS
}

/// `CGError SLSGetOnScreenWindowList(CGSConnectionID cid, CGSConnectionID target_cid,
/// int count, uint32_t *list, int *out_count)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetOnScreenWindowList(
    _cid: u32,
    _target_cid: u32,
    count: i32,
    list: *mut u32,
    out_count: *mut i32,
) -> i32 {
    let ids = collect_onscreen_window_ids();
    let written = if !list.is_null() && count > 0 {
        let n = (count as usize).min(ids.len());
        // SAFETY: caller provides `list` writable for `count` words.
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), list, n) };
        n as i32
    } else {
        0
    };
    if !out_count.is_null() {
        // SAFETY: caller states `out_count` is writable.
        unsafe { out_count.write(written) };
    }
    CG_SUCCESS
}

// ---------------------------------------------------------------------------
// Displays & Spaces (bridging to `crate::screen` / `sdl3::video`)
// ---------------------------------------------------------------------------

/// `CGDirectDisplayID SLSMainDisplayID(void)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSMainDisplayID() -> u32 {
    // SAFETY: forwards to `screen::CGMainDisplayID`.
    unsafe { crate::screen::CGMainDisplayID() }
}

/// `CGRect SLSDisplayBounds(CGDirectDisplayID display)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSDisplayBounds(display: u32) -> NSRect {
    // SAFETY: forwards to `screen::CGDisplayBounds`.
    unsafe { crate::screen::CGDisplayBounds(display) }
}

/// `CGError SLSGetActiveDisplayList(uint32_t max, CGDirectDisplayID *list, uint32_t *count)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetActiveDisplayList(
    max: u32,
    list: *mut u32,
    count: *mut u32,
) -> i32 {
    // SAFETY: forwards to `screen::CGGetOnlineDisplayList`.
    unsafe { crate::screen::CGGetOnlineDisplayList(max, list, count) }
}

/// `size_t SLSDisplayPixelsWide(CGDirectDisplayID display)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSDisplayPixelsWide(display: u32) -> usize {
    // SAFETY: forwards to `screen::CGDisplayPixelsWide`.
    unsafe { crate::screen::CGDisplayPixelsWide(display) as usize }
}

/// `size_t SLSDisplayPixelsHigh(CGDirectDisplayID display)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSDisplayPixelsHigh(display: u32) -> usize {
    // SAFETY: forwards to `screen::CGDisplayPixelsHigh`.
    unsafe { crate::screen::CGDisplayPixelsHigh(display) as usize }
}

/// `CGSize SLSDisplayScreenSize(CGDirectDisplayID display)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSDisplayScreenSize(display: u32) -> NSSize {
    // SAFETY: forwards to `screen::CGDisplayScreenSize`.
    unsafe { crate::screen::CGDisplayScreenSize(display) }
}

/// `boolean_t SLSDisplayIsMain(CGDirectDisplayID display)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSDisplayIsMain(display: u32) -> u32 {
    // SAFETY: forwards to `screen::CGDisplayIsMain`.
    unsafe { crate::screen::CGDisplayIsMain(display) }
}

/// `boolean_t SLSDisplayIsBuiltin(CGDirectDisplayID display)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSDisplayIsBuiltin(display: u32) -> u32 {
    // SAFETY: forwards to `screen::CGDisplayIsBuiltin`.
    unsafe { crate::screen::CGDisplayIsBuiltin(display) }
}

/// `CFArrayRef SLSCopyManagedDisplays(CGSConnectionID cid)`:
/// returns a retained `CFArray` of managed display UUID strings (one per SDL
/// display, or a single synthetic UUID when headless).
#[allow(non_snake_case)]
pub extern "C" fn SLSCopyManagedDisplays(_cid: u32) -> CFTypeRef {
    let displays = sdl3::video::displays();
    let uuids: Vec<CFTypeRef> = if displays.is_empty() {
        vec![make_cf_string(&display_uuid_string(1))]
    } else {
        displays
            .into_iter()
            .map(|d| make_cf_string(&display_uuid_string(d)))
            .collect()
    };
    let array = corefoundation::collections::new_array(
        &uuids,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    for s in uuids {
        // SAFETY: `new_array` retained each element; drop our creation ref.
        unsafe { corefoundation::api::CFRelease(s) };
    }
    array
}

/// `CFStringRef SLSCopyManagedDisplayForWindow(CGSConnectionID cid, uint32_t wid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSCopyManagedDisplayForWindow(_cid: u32, _wid: u32) -> CFTypeRef {
    make_cf_string(&primary_display_uuid())
}

/// `CFStringRef SLSCopyBestManagedDisplayForRect(CGSConnectionID cid, CGRect rect)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSCopyBestManagedDisplayForRect(_cid: u32, _rect: NSRect) -> CFTypeRef {
    make_cf_string(&primary_display_uuid())
}

/// `CFStringRef SLSCopyActiveMenuBarDisplayIdentifier(CGSConnectionID cid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSCopyActiveMenuBarDisplayIdentifier(_cid: u32) -> CFTypeRef {
    make_cf_string(&primary_display_uuid())
}

/// `uint64_t SLSManagedDisplayGetCurrentSpace(CGSConnectionID cid, CFStringRef uuid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSManagedDisplayGetCurrentSpace(_cid: u32, _display_uuid: CFTypeRef) -> u64 {
    1
}

/// `uint64_t SLSGetActiveSpace(CGSConnectionID cid)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSGetActiveSpace(_cid: u32) -> u64 {
    1
}

// ---------------------------------------------------------------------------
// Cursor & Input
// ---------------------------------------------------------------------------

/// `int SLSGetCurrentCursorSeed(void)` / `CGSGetCurrentCursorSeed(void)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSGetCurrentCursorSeed() -> i32 {
    CURSOR_SEED.load(Ordering::Relaxed)
}

/// `CGError SLSGetCursorScale(CGSConnectionID cid, CGFloat *out_scale)` / `CGSGetCursorScale`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetCursorScale(_cid: u32, out_scale: *mut f64) -> i32 {
    if out_scale.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    // SAFETY: caller states `out_scale` is writable.
    unsafe { out_scale.write(1.0) };
    CG_SUCCESS
}

/// `CGError SLSGetCurrentMouseLocation(CGSConnectionID cid, CGPoint *out_point)`.
#[allow(non_snake_case)]
pub unsafe extern "C" fn SLSGetCurrentMouseLocation(_cid: u32, out_point: *mut NSPoint) -> i32 {
    if out_point.is_null() {
        return CG_ILLEGAL_ARGUMENT;
    }
    let point = crate::window::desktop_mouse_state()
        .map(|(x, y, _)| NSPoint {
            x: f64::from(x),
            y: f64::from(y),
        })
        .unwrap_or_default();
    // SAFETY: caller states `out_point` is writable.
    unsafe { out_point.write(point) };
    CG_SUCCESS
}

/// `uint64_t SLSCurrentEventTimestamp(void)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSCurrentEventTimestamp() -> u64 {
    darwin::mach::absolute_time_nanos()
}

/// `uint64_t SLSCurrentEventFlags(void)`.
#[allow(non_snake_case)]
pub extern "C" fn SLSCurrentEventFlags() -> u64 {
    0
}

exports::exports! {
    functions {
        // Connections & Sessions
        "SLSMainConnectionID" | "CGSMainConnectionID" => SLSMainConnectionID,
        "SLSDefaultConnectionForThread" | "CGSDefaultConnectionForThread" => SLSDefaultConnectionForThread,
        "SLSNewConnection" | "CGSNewConnection" => SLSNewConnection,
        "SLSReleaseConnection" | "CGSReleaseConnection" => SLSReleaseConnection,
        "SLSCreateSession" | "CGSCreateSession" => SLSCreateSession,
        "SLSCopyCurrentSessionDictionary" => SLSCopyCurrentSessionDictionary,
        "SLSServerIsConnected" => SLSServerIsConnected,
        "SLSGetConnectionIDForPSN" | "CGSGetConnectionIDForPSN" => SLSGetConnectionIDForPSN,
        "SLSDisableUpdate" | "CGSDisableUpdate" => SLSDisableUpdate,
        "SLSReenableUpdate" | "CGSReenableUpdate" => SLSReenableUpdate,
        "SLSFlushWindow" | "CGSFlushWindow" => SLSFlushWindow,
        "SLSSetConnectionProperty" | "CGSSetConnectionProperty" => SLSSetConnectionProperty,
        "SLSCopyConnectionProperty" | "CGSCopyConnectionProperty" => SLSCopyConnectionProperty,
        "SLSRegisterConnectionNotifyProc" | "CGSRegisterConnectionNotifyProc" => SLSRegisterConnectionNotifyProc,
        "SLSRemoveConnectionNotifyProc" | "CGSRemoveConnectionNotifyProc" => SLSRemoveConnectionNotifyProc,

        // Regions
        "SLSNewRegionWithRect" | "CGSNewRegionWithRect" => SLSNewRegionWithRect,
        "SLSNewEmptyRegion" | "CGSNewEmptyRegion" => SLSNewEmptyRegion,
        "SLSReleaseRegion" | "CGSReleaseRegion" => SLSReleaseRegion,
        "SLSGetRegionBounds" | "CGSGetRegionBounds" => SLSGetRegionBounds,
        "SLSRegionIsEmpty" | "CGSRegionIsEmpty" => SLSRegionIsEmpty,

        // Windows
        "SLSNewWindowWithOpaqueShape" | "CGSNewWindowWithOpaqueShape" => SLSNewWindowWithOpaqueShape,
        "SLSNewWindow" | "CGSNewWindow" => SLSNewWindow,
        "SLSReleaseWindow" | "CGSReleaseWindow" => SLSReleaseWindow,
        "SLSOrderWindow" | "CGSOrderWindow" => SLSOrderWindow,
        "SLSSetWindowShape" | "CGSSetWindowShape" => SLSSetWindowShape,
        "SLSMoveWindow" | "CGSMoveWindow" => SLSMoveWindow,
        "SLSGetWindowBounds" | "CGSGetWindowBounds"
            | "SLSGetScreenRectForWindow" | "CGSGetScreenRectForWindow" => SLSGetWindowBounds,
        "SLSSetWindowLevel" | "CGSSetWindowLevel" => SLSSetWindowLevel,
        "SLSGetWindowLevel" | "CGSGetWindowLevel" => SLSGetWindowLevel,
        "SLSSetWindowAlpha" | "CGSSetWindowAlpha" => SLSSetWindowAlpha,
        "SLSGetWindowAlpha" | "CGSGetWindowAlpha" => SLSGetWindowAlpha,
        "SLSSetWindowOpacity" | "CGSSetWindowOpacity" => SLSSetWindowOpacity,
        "SLSSetWindowProperty" | "CGSSetWindowProperty" => SLSSetWindowProperty,
        "SLSCopyWindowProperty" | "CGSCopyWindowProperty" => SLSCopyWindowProperty,
        "SLSSetWindowTitle" | "CGSSetWindowTitle" => SLSSetWindowTitle,
        "SLSSetWindowTags" | "CGSSetWindowTags" => SLSSetWindowTags,
        "SLSClearWindowTags" | "CGSClearWindowTags" => SLSClearWindowTags,
        "SLSGetWindowTags" | "CGSGetWindowTags" => SLSGetWindowTags,
        "SLSSetWindowBackgroundBlurRadius" | "CGSSetWindowBackgroundBlurRadius" => SLSSetWindowBackgroundBlurRadius,
        "SLSGetWindowOwner" | "CGSGetWindowOwner" => SLSGetWindowOwner,
        "SLSWindowIsOrderedIn" | "CGSWindowIsOrderedIn" => SLSWindowIsOrderedIn,
        "SLSGetOnScreenWindowCount" | "CGSGetOnScreenWindowCount" => SLSGetOnScreenWindowCount,
        "SLSGetOnScreenWindowList" | "CGSGetOnScreenWindowList" => SLSGetOnScreenWindowList,

        // Displays & Spaces
        "SLSMainDisplayID" => SLSMainDisplayID,
        "SLSDisplayBounds" => SLSDisplayBounds,
        "SLSGetActiveDisplayList" | "SLSGetOnlineDisplayList" => SLSGetActiveDisplayList,
        "SLSDisplayPixelsWide" => SLSDisplayPixelsWide,
        "SLSDisplayPixelsHigh" => SLSDisplayPixelsHigh,
        "SLSDisplayScreenSize" => SLSDisplayScreenSize,
        "SLSDisplayIsMain" => SLSDisplayIsMain,
        "SLSDisplayIsBuiltin" => SLSDisplayIsBuiltin,
        "SLSCopyManagedDisplays" => SLSCopyManagedDisplays,
        "SLSCopyManagedDisplayForWindow" => SLSCopyManagedDisplayForWindow,
        "SLSCopyBestManagedDisplayForRect" => SLSCopyBestManagedDisplayForRect,
        "SLSCopyActiveMenuBarDisplayIdentifier" => SLSCopyActiveMenuBarDisplayIdentifier,
        "SLSManagedDisplayGetCurrentSpace" => SLSManagedDisplayGetCurrentSpace,
        "SLSGetActiveSpace" => SLSGetActiveSpace,

        // Cursor & Input
        "SLSGetCurrentCursorSeed" | "CGSGetCurrentCursorSeed" => SLSGetCurrentCursorSeed,
        "SLSGetCursorScale" | "CGSGetCursorScale" => SLSGetCursorScale,
        "SLSGetCurrentMouseLocation" | "CGSGetCurrentMouseLocation" => SLSGetCurrentMouseLocation,
        "SLSCurrentEventTimestamp" => SLSCurrentEventTimestamp,
        "SLSCurrentEventFlags" => SLSCurrentEventFlags,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skylight_window_region_property_and_display_lifecycle() {
        crate::bootstrap();
        let cid = SLSMainConnectionID();
        assert_eq!(cid, MAIN_CONNECTION_ID);
        assert!(SLSServerIsConnected());
        assert_eq!(SLSCreateSession(cid), CG_SUCCESS);
        assert!(SLSGetCurrentCursorSeed() >= 1);

        // SAFETY: local stack buffers and freshly created regions/CFStrings.
        unsafe {
            let mut scale = 0.0f64;
            assert_eq!(SLSGetCursorScale(cid, &mut scale), CG_SUCCESS);
            assert_eq!(scale, 1.0);

            // Create region & window
            let initial = NSRect {
                origin: NSPoint { x: 10.0, y: 20.0 },
                size: NSSize {
                    width: 800.0,
                    height: 600.0,
                },
            };
            let mut rgn = std::ptr::null_mut();
            assert_eq!(SLSNewRegionWithRect(&initial, &mut rgn), CG_SUCCESS);
            assert!(!SLSRegionIsEmpty(rgn));

            let mut wid = 0u32;
            let tags = [0x12u32, 0x34u32];
            assert_eq!(
                SLSNewWindowWithOpaqueShape(
                    cid,
                    2,
                    5.0,
                    15.0,
                    rgn,
                    std::ptr::null(),
                    0,
                    tags.as_ptr(),
                    64,
                    &mut wid
                ),
                CG_SUCCESS
            );
            assert!(wid >= FIRST_SLS_WINDOW_ID);

            let mut bounds = NSRect::default();
            assert_eq!(SLSGetWindowBounds(cid, wid, &mut bounds), CG_SUCCESS);
            assert_eq!(bounds.origin.x, 15.0);
            assert_eq!(bounds.origin.y, 35.0);
            assert_eq!(bounds.size.width, 800.0);
            assert_eq!(bounds.size.height, 600.0);

            // Reshape and order in
            let resized = NSRect {
                origin: NSPoint { x: 0.0, y: 0.0 },
                size: NSSize {
                    width: 1024.0,
                    height: 768.0,
                },
            };
            let mut rgn2 = std::ptr::null_mut();
            assert_eq!(SLSNewRegionWithRect(&resized, &mut rgn2), CG_SUCCESS);
            assert_eq!(SLSSetWindowShape(cid, wid, 50.0, 60.0, rgn2), CG_SUCCESS);
            assert_eq!(SLSGetWindowBounds(cid, wid, &mut bounds), CG_SUCCESS);
            assert_eq!(bounds.origin.x, 50.0);
            assert_eq!(bounds.size.width, 1024.0);

            let mut ordered = 1u8;
            assert_eq!(SLSWindowIsOrderedIn(cid, wid, &mut ordered), CG_SUCCESS);
            assert_eq!(ordered, 0);
            assert_eq!(SLSOrderWindow(cid, wid, 1, 0), CG_SUCCESS);
            assert_eq!(SLSWindowIsOrderedIn(cid, wid, &mut ordered), CG_SUCCESS);
            assert_eq!(ordered, 1);

            // Property round-trip
            let key = make_cf_string("kSLSTestKey");
            let val = make_cf_string("hello-skylight");
            assert_eq!(SLSSetWindowProperty(cid, wid, key, val), CG_SUCCESS);
            let mut got: CFTypeRef = std::ptr::null();
            assert_eq!(SLSCopyWindowProperty(cid, wid, key, &mut got), CG_SUCCESS);
            assert!(!got.is_null());
            assert_eq!(cf_string_to_rust(got).as_deref(), Some("hello-skylight"));
            corefoundation::api::CFRelease(got);
            corefoundation::api::CFRelease(val);
            corefoundation::api::CFRelease(key);

            // Managed displays & active display list
            let managed = SLSCopyManagedDisplays(cid);
            assert!(!managed.is_null());
            let count = corefoundation::collections::array(managed)
                .map(|a| a.values.len())
                .unwrap_or(0);
            assert!(count >= 1);
            corefoundation::api::CFRelease(managed);

            let mut disp_count = 0u32;
            assert_eq!(
                SLSGetActiveDisplayList(0, std::ptr::null_mut(), &mut disp_count),
                CG_SUCCESS
            );

            // Cleanup
            assert_eq!(SLSReleaseRegion(rgn), CG_SUCCESS);
            assert_eq!(SLSReleaseRegion(rgn2), CG_SUCCESS);
            assert_eq!(SLSReleaseWindow(cid, wid), CG_SUCCESS);
        }
    }
}
