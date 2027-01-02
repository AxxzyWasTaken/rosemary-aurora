use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Mutex, OnceLock};

use corefoundation::api;
use corefoundation::base::CFTypeRef;
use corefoundation::callbacks::Policy;
use corefoundation::collections;
use foundation::geometry::NSPoint;
use objc::object::Id;
use objc::sel::Sel;

use crate::define::methods;
use crate::pasteboard::{self, DragItem};

/// `NSDragOperation` bitmask values (from AppKit's `NSDragging.h`).
pub mod operation {
    pub const NONE: usize = 0;
    pub const COPY: usize = 1;
    pub const LINK: usize = 2;
    pub const GENERIC: usize = 4;
    pub const PRIVATE: usize = 8;
    pub const MOVE: usize = 16;
    pub const DELETE: usize = 32;
    pub const EVERY: usize = usize::MAX;
}

/// Operations offered to destinations for host-to-guest drops from outside the
/// application. Move and delete are omitted because the host drop only supplies
/// paths or text to read, not ownership of the source.
pub const EXTERNAL_SOURCE_OPERATIONS: usize =
    operation::COPY | operation::LINK | operation::GENERIC;

pub(crate) const TYPE_FILE_URL: &str = "public.file-url";
pub(crate) const TYPE_FILENAMES: &str = "NSFilenamesPboardType";
pub(crate) const TYPE_STRING: &str = "public.utf8-plain-text";
pub(crate) const TYPE_LEGACY_STRING: &str = "NSStringPboardType";

/// Backing layout of `_NSDraggingInfo`, conforming to `NSDraggingInfo`.
#[repr(C)]
struct DraggingInfo {
    isa: *const c_void,
    window: Id,
    pasteboard: Id,
    source_mask: usize,
    location: NSPoint,
    sequence_number: isize,
    valid_items: isize,
    formation: isize,
    animates: u8,
}

pub const INFO_INSTANCE_SIZE: usize = size_of::<DraggingInfo>();

fn info_class() -> &'static objc::class::Class {
    objc::class::lookup(c"_NSDraggingInfo").expect("declared before its methods")
}

fn info_of(receiver: Id) -> &'static mut DraggingInfo {
    // SAFETY: every instance is allocated with `INFO_INSTANCE_SIZE`.
    unsafe { &mut *(receiver as *mut DraggingInfo) }
}

/// Registered dragged pasteboard types per `NSView` or `NSWindow` pointer.
fn registered() -> &'static Mutex<HashMap<usize, Vec<String>>> {
    static REGISTERED: OnceLock<Mutex<HashMap<usize, Vec<String>>>> = OnceLock::new();
    REGISTERED.get_or_init(Default::default)
}

/// Active host drag session state (single active drag at a time on the main
/// thread).
#[derive(Default)]
struct Session {
    active: bool,
    window_id: u32,
    sequence: isize,
    position: Option<(f32, f32)>,
    files: Vec<String>,
    texts: Vec<String>,
    /// Retained `NSView` or `NSWindow` currently hovered during `DropPosition`.
    hover_target: usize,
    /// Retained `_NSDraggingInfo` created for the active hover.
    hover_info: usize,
    /// Last `NSDragOperation` returned by `hover_target`.
    hover_operation: usize,
    /// Whether `hover_target` was entered with a populated payload pasteboard.
    hover_had_payload: bool,
}

fn session() -> &'static Mutex<Session> {
    static SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
    SESSION.get_or_init(Default::default)
}

fn next_sequence() -> isize {
    static SEQUENCE: AtomicIsize = AtomicIsize::new(1);
    SEQUENCE.fetch_add(1, Ordering::Relaxed)
}

fn make_info(
    window: Id,
    location: NSPoint,
    pasteboard: Id,
    sequence_number: isize,
    valid_items: isize,
) -> Id {
    let object = objc::object::create_instance(info_class(), 0);
    let info = info_of(object);
    info.window = objc::arc::retain(window);
    info.pasteboard = objc::arc::retain(pasteboard);
    info.source_mask = EXTERNAL_SOURCE_OPERATIONS;
    info.location = location;
    info.sequence_number = sequence_number;
    info.valid_items = valid_items;
    info.formation = 0;
    info.animates = 0;
    object
}

unsafe extern "C" fn info_dealloc(receiver: Id, _sel: Sel) {
    let info = info_of(receiver);
    objc::arc::release(std::mem::replace(&mut info.window, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(
        &mut info.pasteboard,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn info_window(receiver: Id, _sel: Sel) -> Id {
    info_of(receiver).window
}

unsafe extern "C" fn info_source_operation_mask(receiver: Id, _sel: Sel) -> usize {
    info_of(receiver).source_mask
}

unsafe extern "C" fn info_location(receiver: Id, _sel: Sel) -> NSPoint {
    info_of(receiver).location
}

unsafe extern "C" fn info_pasteboard(receiver: Id, _sel: Sel) -> Id {
    info_of(receiver).pasteboard
}

unsafe extern "C" fn info_nil(_receiver: Id, _sel: Sel) -> Id {
    std::ptr::null_mut()
}

unsafe extern "C" fn info_sequence_number(receiver: Id, _sel: Sel) -> isize {
    info_of(receiver).sequence_number
}

unsafe extern "C" fn info_valid_items(receiver: Id, _sel: Sel) -> isize {
    info_of(receiver).valid_items
}

unsafe extern "C" fn info_set_valid_items(receiver: Id, _sel: Sel, count: isize) {
    info_of(receiver).valid_items = count;
}

unsafe extern "C" fn info_animates(receiver: Id, _sel: Sel) -> u8 {
    info_of(receiver).animates
}

unsafe extern "C" fn info_set_animates(receiver: Id, _sel: Sel, animates: u8) {
    info_of(receiver).animates = u8::from(animates != 0);
}

unsafe extern "C" fn info_formation(receiver: Id, _sel: Sel) -> isize {
    info_of(receiver).formation
}

unsafe extern "C" fn info_set_formation(receiver: Id, _sel: Sel, formation: isize) {
    info_of(receiver).formation = formation;
}

unsafe extern "C" fn info_slide_image(_receiver: Id, _sel: Sel, _point: NSPoint) {}

unsafe extern "C" fn info_promised_files(_receiver: Id, _sel: Sel, _destination: Id) -> Id {
    let array = collections::new_array(&[], Policy::from_type_callbacks(), false);
    // SAFETY: a newly created CFArray owned by this function.
    unsafe { api::CFAutorelease(array) as Id }
}

pub(crate) fn install() {
    let class = info_class();
    let proto = objc::protocol::lookup(c"NSDraggingInfo").unwrap_or_else(|| {
        let allocated =
            objc::protocol::allocate(c"NSDraggingInfo").expect("NSDraggingInfo protocol");
        objc::protocol::register(allocated);
        allocated
    });
    class.add_protocol(proto);

    methods!(class, {
        "dealloc" => info_dealloc, c"v16@0:8";
        "draggingDestinationWindow" => info_window, c"@16@0:8";
        "draggingSourceOperationMask" => info_source_operation_mask, c"Q16@0:8";
        "draggingLocation" => info_location, c"{CGPoint=dd}16@0:8";
        "draggedImageLocation" => info_location, c"{CGPoint=dd}16@0:8";
        "draggedImage" => info_nil, c"@16@0:8";
        "draggingPasteboard" => info_pasteboard, c"@16@0:8";
        "draggingSource" => info_nil, c"@16@0:8";
        "draggingSequenceNumber" => info_sequence_number, c"q16@0:8";
        "numberOfValidItemsForDrop" => info_valid_items, c"q16@0:8";
        "setNumberOfValidItemsForDrop:" => info_set_valid_items, c"v24@0:8q16";
        "animatesToDestination" => info_animates, c"c16@0:8";
        "setAnimatesToDestination:" => info_set_animates, c"v20@0:8c16";
        "draggingFormation" => info_formation, c"q16@0:8";
        "setDraggingFormation:" => info_set_formation, c"v24@0:8q16";
        "slideDraggedImageTo:" => info_slide_image, c"v32@0:8{CGPoint=dd}16";
        "namesOfPromisedFilesDroppedAtDestination:" => info_promised_files, c"@24@0:8@16";
    });
}

/// `-[NSView registerForDraggedTypes:]` and `-[NSWindow registerForDraggedTypes:]`.
///
/// On macOS, calling `registerForDraggedTypes:` replaces the previously
/// registered pasteboard types for the receiver.
pub(crate) unsafe extern "C" fn register_for_dragged_types(receiver: Id, _sel: Sel, types: Id) {
    if receiver.is_null() {
        return;
    }
    let mut parsed = Vec::new();
    // SAFETY: `types` is nil or an NSArray of NSString supplied by the guest.
    if let Some(array) = unsafe { collections::array(types as CFTypeRef) } {
        for value in &array.values {
            let bytes = unsafe { foundation::string::bytes(*value as Id) };
            let name = String::from_utf8_lossy(&bytes).into_owned();
            if !name.is_empty() && !parsed.contains(&name) {
                parsed.push(name);
            }
        }
    }
    let mut map = registered().lock().unwrap_or_else(|e| e.into_inner());
    if parsed.is_empty() {
        map.remove(&(receiver as usize));
    } else {
        map.insert(receiver as usize, parsed);
    }
}

/// `-[NSView unregisterDraggedTypes]` and `-[NSWindow unregisterDraggedTypes]`.
pub(crate) unsafe extern "C" fn unregister_dragged_types(receiver: Id, _sel: Sel) {
    if receiver.is_null() {
        return;
    }
    registered()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(receiver as usize));
}

/// `-[NSView registeredDraggedTypes]` and `-[NSWindow registeredDraggedTypes]`.
pub(crate) unsafe extern "C" fn registered_dragged_types(receiver: Id, _sel: Sel) -> Id {
    let types = registered()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(receiver as usize))
        .cloned()
        .unwrap_or_default();
    let values: Vec<CFTypeRef> = types
        .iter()
        .map(|ty| corefoundation::string::from_bytes(ty.as_bytes(), false))
        .collect();
    let array = collections::new_array(&values, Policy::from_type_callbacks(), false);
    for value in values {
        objc::arc::release(value as Id);
    }
    // SAFETY: a newly created CFArray owned by this function.
    unsafe { api::CFAutorelease(array) as Id }
}

/// Drop registered types for a view or window that is being deallocated.
pub(crate) fn forget(object: Id) {
    if object.is_null() {
        return;
    }
    let key = object as usize;
    registered()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    let stale_info = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        if s.hover_target == key {
            s.hover_target = 0;
            s.hover_operation = operation::NONE;
            s.hover_had_payload = false;
            std::mem::replace(&mut s.hover_info, 0) as Id
        } else {
            std::ptr::null_mut()
        }
    };
    objc::arc::release(stale_info);
}

/// Abort any active drag session associated with a closing SDL window.
pub(crate) fn window_closed(window_id: u32) {
    let stale = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        if s.active && s.window_id == window_id {
            Some(std::mem::take(&mut *s))
        } else {
            None
        }
    };
    if let Some(stale) = stale {
        release_hover(stale.hover_target as Id, stale.hover_info as Id);
    }
}

fn registered_types_of(object: Id) -> Vec<String> {
    if object.is_null() {
        return Vec::new();
    }
    registered()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(object as usize))
        .cloned()
        .unwrap_or_default()
}

/// Whether `offered` pasteboard type satisfies a destination registered for
/// `registered_type` (exact match, legacy/UTI equivalence, or UTI conformance).
pub(crate) fn type_matches(offered: &str, registered_type: &str) -> bool {
    if offered == registered_type {
        return true;
    }
    // Legacy <-> UTI aliases where guests may spell either form.
    if (offered == TYPE_FILE_URL && registered_type == TYPE_FILENAMES)
        || (offered == TYPE_FILENAMES && registered_type == TYPE_FILE_URL)
        || (offered == TYPE_STRING && registered_type == TYPE_LEGACY_STRING)
        || (offered == TYPE_LEGACY_STRING && registered_type == TYPE_STRING)
    {
        return true;
    }
    let off = corefoundation::string::from_bytes(offered.as_bytes(), false);
    let reg = corefoundation::string::from_bytes(registered_type.as_bytes(), false);
    // SAFETY: two live CFStrings owned by this function.
    let conforms = unsafe { coreservices::uti::UTTypeConformsTo(off, reg) != 0 };
    objc::arc::release(off as Id);
    objc::arc::release(reg as Id);
    conforms
}

/// Whether a receiver's registered dragged types accept at least one of
/// `offered_types`. When `offered_types` is `None` (pre-payload hover), any
/// non-empty registration matches.
fn accepts_types(object: Id, offered_types: Option<&[&str]>) -> bool {
    let regs = registered_types_of(object);
    if regs.is_empty() {
        return false;
    }
    match offered_types {
        None => true,
        Some(offered) => offered
            .iter()
            .any(|off| regs.iter().any(|reg| type_matches(off, reg))),
    }
}

/// Find the deepest hit-tested `NSView` (walking up superviews) or the
/// `NSWindow` itself registered for `offered_types`.
fn find_target(window: Id, point: NSPoint, offered_types: Option<&[&str]>) -> Id {
    if window.is_null() {
        return std::ptr::null_mut();
    }
    let content = crate::window::content_view_of(window);
    // SAFETY: null or the window's live content view.
    let mut view = unsafe { crate::view::hit_test(content, point) };
    // Bounded walk matching `view::window_of` against synthetic cycles.
    for _ in 0..64 {
        if view.is_null() {
            break;
        }
        if accepts_types(view, offered_types) {
            return view;
        }
        // SAFETY: a view hit-tested from this window's hierarchy.
        view = unsafe { crate::view::superview_of(view) };
    }
    if accepts_types(window, offered_types) {
        return window;
    }
    std::ptr::null_mut()
}

/// Resolve the Objective-C receiver and method implementation for `sel` on a
/// matched target (`NSView`, `NSWindow` subclass, or `NSWindow`'s delegate).
fn resolve_receiver(target: Id, sel: Sel) -> Option<(Id, &'static objc::class::Method)> {
    if target.is_null() {
        return None;
    }
    // SAFETY: target is retained by the caller.
    if let Some(method) = unsafe { objc::object::class_of(target) }.and_then(|c| c.method(sel)) {
        return Some((target, method));
    }
    if crate::window::is_window(target) {
        let delegate = crate::window::delegate_of(target);
        if !delegate.is_null()
            // SAFETY: delegate is live while referenced by the retained window.
            && let Some(method) =
                unsafe { objc::object::class_of(delegate) }.and_then(|c| c.method(sel))
        {
            return Some((delegate, method));
        }
    }
    None
}

fn send_dragging_entered(target: Id, info: Id) -> usize {
    let sel = objc::sel::get("draggingEntered:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return EXTERNAL_SOURCE_OPERATIONS;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-draggingEntered:` is `NSDragOperation (id, SEL, id<NSDraggingInfo>)`.
    let op = unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> usize =
            std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info))
    };
    objc::arc::release(receiver);
    op
}

fn send_dragging_updated(target: Id, info: Id, fallback: usize) -> usize {
    let sel = objc::sel::get("draggingUpdated:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return fallback;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-draggingUpdated:` is `NSDragOperation (id, SEL, id<NSDraggingInfo>)`.
    let op = unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> usize =
            std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info))
    };
    objc::arc::release(receiver);
    op
}

fn send_dragging_exited(target: Id, info: Id) {
    let sel = objc::sel::get("draggingExited:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-draggingExited:` is `void (id, SEL, id<NSDraggingInfo>)`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info));
    }
    objc::arc::release(receiver);
}

fn send_prepare(target: Id, info: Id) -> bool {
    let sel = objc::sel::get("prepareForDragOperation:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return true;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-prepareForDragOperation:` is `BOOL (id, SEL, id<NSDraggingInfo>)`.
    let ok = unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> u8 =
            std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info)) != 0
    };
    objc::arc::release(receiver);
    ok
}

fn send_perform(target: Id, info: Id) -> bool {
    let sel = objc::sel::get("performDragOperation:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return false;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-performDragOperation:` is `BOOL (id, SEL, id<NSDraggingInfo>)`.
    let ok = unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> u8 =
            std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info)) != 0
    };
    objc::arc::release(receiver);
    ok
}

fn send_conclude(target: Id, info: Id) {
    let sel = objc::sel::get("concludeDragOperation:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-concludeDragOperation:` is `void (id, SEL, id<NSDraggingInfo>)`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info));
    }
    objc::arc::release(receiver);
}

fn send_dragging_ended(target: Id, info: Id) {
    let sel = objc::sel::get("draggingEnded:");
    let Some((receiver, method)) = resolve_receiver(target, sel) else {
        return;
    };
    objc::arc::retain(receiver);
    // SAFETY: `-draggingEnded:` is `void (id, SEL, id<NSDraggingInfo>)`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(method.implementation());
        darwin::call_as_darwin!(f(receiver, sel, info));
    }
    objc::arc::release(receiver);
}

fn release_hover(target: Id, info: Id) {
    objc::arc::release(target);
    objc::arc::release(info);
}

fn host_path_to_guest(host: &str) -> Option<(String, bool)> {
    if host.is_empty() {
        return None;
    }
    let path = Path::new(host);
    let guest = prefix::ns::to_guest(path).and_then(|g| g.to_str().map(str::to_owned));
    if guest.is_none() {
        eprintln!(
            "rosemary: appkit: {} has no path inside the prefix; it is left out of the drop",
            path.display()
        );
    }
    guest.map(|g| (g, path.is_dir()))
}

fn file_url_bytes(guest_path: &str, directory: bool) -> Vec<u8> {
    let url = corefoundation::url::new_file_url(guest_path, directory);
    // SAFETY: `url` is a live CFURL just constructed above.
    let bytes = unsafe { corefoundation::url::as_url(url) }
        .map(|contents| unsafe { foundation::string::bytes(contents.string() as Id) })
        .unwrap_or_default();
    objc::arc::release(url as Id);
    bytes
}

/// Populate `NSDragPboard` for the accumulated guest files and/or texts.
/// Returns `(drag_pasteboard, offered_types, valid_item_count)`.
fn populate_drag_pasteboard(
    files: &[(String, bool)],
    texts: &[String],
) -> (Id, Vec<&'static str>, isize) {
    let board = pasteboard::drag_pasteboard();
    let mut offered = Vec::new();
    let mut items: Vec<DragItem> = Vec::new();
    let mut filenames_array: Id = std::ptr::null_mut();

    if !files.is_empty() {
        offered.push(TYPE_FILE_URL);
        offered.push(TYPE_FILENAMES);
        let ns_paths: Vec<CFTypeRef> = files
            .iter()
            .map(|(guest, _)| corefoundation::string::from_bytes(guest.as_bytes(), false))
            .collect();
        filenames_array =
            collections::new_array(&ns_paths, Policy::from_type_callbacks(), false) as Id;
        for path in ns_paths {
            objc::arc::release(path as Id);
        }
        for (index, (guest, is_dir)) in files.iter().enumerate() {
            let mut item = DragItem {
                flavors: vec![(TYPE_FILE_URL, file_url_bytes(guest, *is_dir))],
                property_lists: Vec::new(),
            };
            if index == 0 {
                item.property_lists.push((TYPE_FILENAMES, filenames_array));
            }
            items.push(item);
        }
    }

    if !texts.is_empty() {
        offered.push(TYPE_STRING);
        offered.push(TYPE_LEGACY_STRING);
        for (index, text) in texts.iter().enumerate() {
            let bytes = text.as_bytes().to_vec();
            if index == 0 && !items.is_empty() {
                items[0].flavors.push((TYPE_STRING, bytes.clone()));
                items[0].flavors.push((TYPE_LEGACY_STRING, bytes));
            } else {
                items.push(DragItem {
                    flavors: vec![(TYPE_STRING, bytes.clone()), (TYPE_LEGACY_STRING, bytes)],
                    property_lists: Vec::new(),
                });
            }
        }
    }

    let count = items.len() as isize;
    pasteboard::set_items(board, items);
    objc::arc::release(filenames_array);
    (board, offered, count)
}

/// Handle `Event::DropBegin`.
pub(crate) fn begin(window_id: u32) {
    let prev = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::take(&mut *s);
        s.active = true;
        s.window_id = window_id;
        s.sequence = next_sequence();
        old
    };
    if prev.hover_target != 0 {
        if prev.hover_operation != operation::NONE {
            send_dragging_exited(prev.hover_target as Id, prev.hover_info as Id);
        }
        release_hover(prev.hover_target as Id, prev.hover_info as Id);
    }
}

/// Handle `Event::DropPosition`.
pub(crate) fn position(window_id: u32, x: f32, y: f32) {
    let ns_window = crate::event::object_for(window_id);
    if ns_window.is_null() {
        return;
    }
    objc::arc::retain(ns_window);

    let inside = crate::window::accepts_surface_point(ns_window, x, y);
    let point = crate::event::location(ns_window, x, y);

    let (sequence, prev_target, prev_info, prev_op, files, texts) = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        if !s.active || (s.window_id != 0 && s.window_id != window_id) {
            let old_target = std::mem::replace(&mut s.hover_target, 0) as Id;
            let old_info = std::mem::replace(&mut s.hover_info, 0) as Id;
            let old_op = std::mem::replace(&mut s.hover_operation, operation::NONE);
            s.active = true;
            s.window_id = window_id;
            s.sequence = next_sequence();
            s.files.clear();
            s.texts.clear();
            s.hover_had_payload = false;
            drop(s);
            if !old_target.is_null() {
                if old_op != operation::NONE {
                    send_dragging_exited(old_target, old_info);
                }
                release_hover(old_target, old_info);
            }
            let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
            s.position = Some((x, y));
            (
                s.sequence,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                operation::NONE,
                Vec::new(),
                Vec::new(),
            )
        } else {
            if s.window_id == 0 {
                s.window_id = window_id;
            }
            s.position = Some((x, y));
            (
                s.sequence,
                s.hover_target as Id,
                s.hover_info as Id,
                s.hover_operation,
                s.files.clone(),
                s.texts.clone(),
            )
        }
    };

    let guest_files: Vec<(String, bool)> =
        files.iter().filter_map(|p| host_path_to_guest(p)).collect();
    let has_payload = !guest_files.is_empty() || !texts.is_empty();
    let (board, offered_opt, item_count) = if has_payload {
        let (b, off, count) = populate_drag_pasteboard(&guest_files, &texts);
        (b, Some(off), count)
    } else {
        let b = pasteboard::drag_pasteboard();
        pasteboard::set_items(b, Vec::new());
        (b, None, 0)
    };

    let target = if inside {
        find_target(ns_window, point, offered_opt.as_deref())
    } else {
        std::ptr::null_mut()
    };

    if target != prev_target {
        if !prev_target.is_null() {
            objc::arc::retain(prev_target);
            objc::arc::retain(prev_info);
            if prev_op != operation::NONE {
                send_dragging_exited(prev_target, prev_info);
            }
            release_hover(prev_target, prev_info);
        }
        let (new_target, new_info, new_op, new_had_payload) = if !target.is_null() {
            objc::arc::retain(target);
            let info = make_info(ns_window, point, board, sequence, item_count);
            let op = send_dragging_entered(target, info);
            (target, info, op, has_payload)
        } else {
            (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                operation::NONE,
                false,
            )
        };
        let (drop_target, drop_info) = {
            let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
            let old_t = std::mem::replace(&mut s.hover_target, new_target as usize) as Id;
            let old_i = std::mem::replace(&mut s.hover_info, new_info as usize) as Id;
            s.hover_operation = new_op;
            s.hover_had_payload = new_had_payload;
            (old_t, old_i)
        };
        release_hover(drop_target, drop_info);
    } else if !target.is_null() && !prev_info.is_null() {
        objc::arc::retain(target);
        objc::arc::retain(prev_info);
        info_of(prev_info).location = point;
        info_of(prev_info).valid_items = item_count;
        let op = if prev_op != operation::NONE {
            send_dragging_updated(target, prev_info, prev_op)
        } else {
            operation::NONE
        };
        {
            let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
            if s.hover_target == target as usize {
                s.hover_operation = op;
            }
        }
        release_hover(target, prev_info);
    }

    objc::arc::release(ns_window);
}

/// Handle `Event::DropFile`.
pub(crate) fn file(window_id: u32, path: String, x: f32, y: f32) {
    if path.is_empty() {
        return;
    }
    let batched = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        if s.active && (s.window_id == window_id || s.window_id == 0 || window_id == 0) {
            if s.window_id == 0 && window_id != 0 {
                s.window_id = window_id;
            }
            if x != 0.0 || y != 0.0 {
                s.position = Some((x, y));
            }
            s.files.push(path.clone());
            true
        } else {
            false
        }
    };
    if !batched {
        deliver_drop(
            window_id,
            next_sequence(),
            (x, y),
            &[path],
            &[],
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            operation::NONE,
            false,
        );
    }
}

/// Handle `Event::DropText`.
pub(crate) fn text(window_id: u32, text: String, x: f32, y: f32) {
    let batched = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        if s.active && (s.window_id == window_id || s.window_id == 0 || window_id == 0) {
            if s.window_id == 0 && window_id != 0 {
                s.window_id = window_id;
            }
            if x != 0.0 || y != 0.0 {
                s.position = Some((x, y));
            }
            s.texts.push(text.clone());
            true
        } else {
            false
        }
    };
    if !batched {
        deliver_drop(
            window_id,
            next_sequence(),
            (x, y),
            &[],
            &[text],
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            operation::NONE,
            false,
        );
    }
}

/// Handle `Event::DropComplete`.
pub(crate) fn complete(window_id: u32, x: f32, y: f32) {
    let finished = {
        let mut s = session().lock().unwrap_or_else(|e| e.into_inner());
        if !s.active {
            return;
        }
        std::mem::take(&mut *s)
    };

    let target_window = if finished.window_id != 0 {
        finished.window_id
    } else {
        window_id
    };
    let hover_target = finished.hover_target as Id;
    let hover_info = finished.hover_info as Id;

    if finished.files.is_empty() && finished.texts.is_empty() {
        // SDL emits an empty DropBegin..DropComplete pair when a drag leaves
        // the window or is cancelled without dropping.
        if !hover_target.is_null() {
            if finished.hover_operation != operation::NONE {
                send_dragging_exited(hover_target, hover_info);
            }
            send_dragging_ended(hover_target, hover_info);
            release_hover(hover_target, hover_info);
        }
        return;
    }

    let pos = finished.position.unwrap_or((x, y));
    deliver_drop(
        target_window,
        finished.sequence,
        pos,
        &finished.files,
        &finished.texts,
        hover_target,
        hover_info,
        finished.hover_operation,
        finished.hover_had_payload,
    );
}

#[allow(clippy::too_many_arguments)]
fn deliver_drop(
    window_id: u32,
    sequence: isize,
    (x, y): (f32, f32),
    files: &[String],
    texts: &[String],
    hover_target: Id,
    hover_info: Id,
    hover_operation: usize,
    hover_had_payload: bool,
) {
    let guest_files: Vec<(String, bool)> =
        files.iter().filter_map(|p| host_path_to_guest(p)).collect();

    // Windowless file-open drops (`windowID == 0`) are OS-level open-file
    // requests rather than window drops: forward to the application delegate.
    if window_id == 0 {
        if !guest_files.is_empty() {
            let paths: Vec<String> = guest_files.into_iter().map(|(g, _)| g).collect();
            // SAFETY: invoked on the main thread during event delivery.
            unsafe { crate::application::open_files(&paths) };
        }
        release_hover(hover_target, hover_info);
        return;
    }

    let ns_window = crate::event::object_for(window_id);
    if ns_window.is_null()
        || !crate::window::accepts_surface_point(ns_window, x, y)
        || (guest_files.is_empty() && texts.is_empty())
    {
        if !hover_target.is_null() {
            if hover_operation != operation::NONE {
                send_dragging_exited(hover_target, hover_info);
            }
            send_dragging_ended(hover_target, hover_info);
            release_hover(hover_target, hover_info);
        }
        return;
    }

    objc::arc::retain(ns_window);
    let point = crate::event::location(ns_window, x, y);
    let (board, offered, item_count) = populate_drag_pasteboard(&guest_files, texts);
    let target = find_target(ns_window, point, Some(&offered));

    if target.is_null() {
        if !hover_target.is_null() {
            if hover_operation != operation::NONE {
                send_dragging_exited(hover_target, hover_info);
            }
            send_dragging_ended(hover_target, hover_info);
            release_hover(hover_target, hover_info);
        }
        objc::arc::release(ns_window);
        return;
    }

    objc::arc::retain(target);
    let info = make_info(ns_window, point, board, sequence, item_count);

    // If a different destination was entered during hover, exit it first.
    let same_hover = hover_target == target;
    if !hover_target.is_null() && !same_hover && hover_operation != operation::NONE {
        send_dragging_exited(hover_target, hover_info);
    }
    release_hover(hover_target, hover_info);

    // When the same destination already accepted a hover, update it with the
    // populated drop pasteboard. If it had rejected an empty pre-payload hover
    // (or was never entered yet), enter it now with the real payload.
    let op = if same_hover && hover_operation != operation::NONE {
        send_dragging_updated(target, info, hover_operation)
    } else if same_hover && hover_had_payload {
        operation::NONE
    } else {
        send_dragging_entered(target, info)
    };

    if op != operation::NONE && send_prepare(target, info) && send_perform(target, info) {
        send_conclude(target, info);
    }
    send_dragging_ended(target, info);

    objc::arc::release(info);
    objc::arc::release(target);
    objc::arc::release(ns_window);
}

#[cfg(test)]
mod tests {
    use super::*;
    use foundation::geometry::{NSRect, NSSize};
    use sdl3::video::Event;

    fn ns_string(text: &str) -> Id {
        corefoundation::string::from_bytes(text.as_bytes(), false) as Id
    }

    fn ns_string_array(items: &[&str]) -> Id {
        let values: Vec<CFTypeRef> = items.iter().map(|s| ns_string(s) as CFTypeRef).collect();
        let array = collections::new_array(&values, Policy::from_type_callbacks(), false) as Id;
        for value in values {
            objc::arc::release(value as Id);
        }
        array
    }

    fn read_string_array(array: Id) -> Vec<String> {
        // SAFETY: `array` is an NSArray of NSString.
        let Some(arr) = (unsafe { collections::array(array as CFTypeRef) }) else {
            return Vec::new();
        };
        arr.values
            .iter()
            .map(|v| {
                String::from_utf8_lossy(&unsafe { foundation::string::bytes(*v as Id) })
                    .into_owned()
            })
            .collect()
    }

    fn call_register(target: Id, types: &[&str]) {
        let array = ns_string_array(types);
        // SAFETY: `-registerForDraggedTypes:` is `void (id, SEL, NSArray *)`.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc::msg::entry());
            f(target, objc::sel::get("registerForDraggedTypes:"), array);
        }
        objc::arc::release(array);
    }

    fn call_unregister(target: Id) {
        // SAFETY: `-unregisterDraggedTypes` is `void (id, SEL)`.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc::msg::entry());
            f(target, objc::sel::get("unregisterDraggedTypes"));
        }
    }

    fn call_registered(target: Id) -> Vec<String> {
        // SAFETY: `-registeredDraggedTypes` is `NSArray * (id, SEL)`.
        let array = unsafe {
            let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc::msg::entry());
            f(target, objc::sel::get("registeredDraggedTypes"))
        };
        read_string_array(array)
    }

    fn make_test_window(width: f64, height: f64) -> (Id, u32) {
        crate::bootstrap();
        let window = objc::object::create_instance(objc::class::lookup(c"NSWindow").unwrap(), 0);
        let rect = NSRect {
            origin: NSPoint::default(),
            size: NSSize { width, height },
        };
        // SAFETY: fresh window backed by SDL's dummy video driver.
        assert!(unsafe { crate::window::init_with_content_rect_for_tests(window, rect) });
        // SAFETY: SDL window belongs to the window created above.
        let id = sdl3::video::window_id(unsafe { crate::window::sdl_window(window) });
        (window, id)
    }

    fn add_subview(parent: Id, child: Id) {
        // SAFETY: views owned by this test and NSView's declared signature.
        unsafe {
            let add: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc::msg::entry());
            add(parent, objc::sel::get("addSubview:"), child);
        }
    }

    fn make_view_of_class(class: &'static objc::class::Class, rect: NSRect) -> Id {
        let view = objc::object::create_instance(class, 0);
        // SAFETY: newly allocated view instance.
        unsafe { crate::view::init_with_frame(view, objc::sel::get("initWithFrame:"), rect) };
        view
    }

    fn make_drag_class(
        name: &std::ffi::CStr,
        superclass: &std::ffi::CStr,
        entered: Option<unsafe extern "C" fn(Id, Sel, Id) -> usize>,
        updated: Option<unsafe extern "C" fn(Id, Sel, Id) -> usize>,
        exited: Option<unsafe extern "C" fn(Id, Sel, Id)>,
        prepare: Option<unsafe extern "C" fn(Id, Sel, Id) -> u8>,
        perform: Option<unsafe extern "C" fn(Id, Sel, Id) -> u8>,
        conclude: Option<unsafe extern "C" fn(Id, Sel, Id)>,
        ended: Option<unsafe extern "C" fn(Id, Sel, Id)>,
    ) -> &'static objc::class::Class {
        let class =
            objc::class::allocate_pair(objc::class::lookup(superclass), name, 0).expect("class");
        if let Some(f) = entered {
            class.add_method(
                objc::sel::get("draggingEntered:"),
                f as objc::class::Imp,
                c"Q24@0:8@16",
            );
        }
        if let Some(f) = updated {
            class.add_method(
                objc::sel::get("draggingUpdated:"),
                f as objc::class::Imp,
                c"Q24@0:8@16",
            );
        }
        if let Some(f) = exited {
            class.add_method(
                objc::sel::get("draggingExited:"),
                f as objc::class::Imp,
                c"v24@0:8@16",
            );
        }
        if let Some(f) = prepare {
            class.add_method(
                objc::sel::get("prepareForDragOperation:"),
                f as objc::class::Imp,
                c"c24@0:8@16",
            );
        }
        if let Some(f) = perform {
            class.add_method(
                objc::sel::get("performDragOperation:"),
                f as objc::class::Imp,
                c"c24@0:8@16",
            );
        }
        if let Some(f) = conclude {
            class.add_method(
                objc::sel::get("concludeDragOperation:"),
                f as objc::class::Imp,
                c"v24@0:8@16",
            );
        }
        if let Some(f) = ended {
            class.add_method(
                objc::sel::get("draggingEnded:"),
                f as objc::class::Imp,
                c"v24@0:8@16",
            );
        }
        objc::class::register_pair(class);
        class
    }

    #[test]
    fn register_unregister_and_replace_dragged_types() {
        crate::bootstrap();
        let view = objc::object::create_instance(objc::class::lookup(c"NSView").unwrap(), 0);
        let window = objc::object::create_instance(objc::class::lookup(c"NSWindow").unwrap(), 0);

        for target in [view, window] {
            assert!(call_registered(target).is_empty());
            call_register(target, &[TYPE_FILENAMES, TYPE_FILE_URL, TYPE_FILENAMES]);
            assert_eq!(call_registered(target), [TYPE_FILENAMES, TYPE_FILE_URL]);
            // A second registration replaces the previous set.
            call_register(target, &[TYPE_STRING]);
            assert_eq!(call_registered(target), [TYPE_STRING]);
            call_unregister(target);
            assert!(call_registered(target).is_empty());
        }

        objc::arc::release(view);
        objc::arc::release(window);
    }

    #[test]
    fn type_matching_handles_exact_legacy_and_uti_conformance() {
        crate::bootstrap();
        assert!(type_matches(TYPE_FILE_URL, TYPE_FILE_URL));
        assert!(type_matches(TYPE_FILE_URL, TYPE_FILENAMES));
        assert!(type_matches(TYPE_FILENAMES, TYPE_FILE_URL));
        assert!(type_matches(TYPE_STRING, TYPE_LEGACY_STRING));
        assert!(type_matches(TYPE_LEGACY_STRING, TYPE_STRING));
        // UTI conformance: file URL conforms to public.url; utf8-plain-text to public.plain-text.
        assert!(type_matches(TYPE_FILE_URL, "public.url"));
        assert!(type_matches(TYPE_STRING, "public.plain-text"));
        // File drops must not match text-only or unrelated image registrations.
        assert!(!type_matches(TYPE_FILE_URL, TYPE_STRING));
        assert!(!type_matches(TYPE_FILE_URL, TYPE_LEGACY_STRING));
        assert!(!type_matches(TYPE_FILE_URL, "public.png"));
        assert!(!type_matches(TYPE_STRING, TYPE_FILE_URL));
        assert!(!type_matches(TYPE_STRING, TYPE_FILENAMES));
    }

    #[test]
    fn dragging_info_conforms_to_protocol_and_exposes_fields() {
        crate::bootstrap();
        let window = objc::object::create_instance(objc::class::lookup(c"NSWindow").unwrap(), 0);
        let board = pasteboard::drag_pasteboard();
        let loc = NSPoint { x: 42.5, y: 99.0 };
        let info = make_info(window, loc, board, 7, 3);

        let proto = objc::protocol::lookup(c"NSDraggingInfo").expect("NSDraggingInfo");
        assert!(info_class().conforms_to(proto));

        unsafe {
            let msg_id: unsafe extern "C" fn(Id, Sel) -> Id =
                std::mem::transmute(objc::msg::entry());
            let msg_usize: unsafe extern "C" fn(Id, Sel) -> usize =
                std::mem::transmute(objc::msg::entry());
            let msg_isize: unsafe extern "C" fn(Id, Sel) -> isize =
                std::mem::transmute(objc::msg::entry());
            let msg_point: unsafe extern "C" fn(Id, Sel) -> NSPoint =
                std::mem::transmute(objc::msg::entry());
            let msg_set_isize: unsafe extern "C" fn(Id, Sel, isize) =
                std::mem::transmute(objc::msg::entry());
            let msg_bool: unsafe extern "C" fn(Id, Sel) -> u8 =
                std::mem::transmute(objc::msg::entry());
            let msg_set_bool: unsafe extern "C" fn(Id, Sel, u8) =
                std::mem::transmute(objc::msg::entry());

            assert_eq!(
                msg_id(info, objc::sel::get("draggingDestinationWindow")),
                window
            );
            assert_eq!(
                msg_usize(info, objc::sel::get("draggingSourceOperationMask")),
                EXTERNAL_SOURCE_OPERATIONS
            );
            assert_eq!(msg_point(info, objc::sel::get("draggingLocation")), loc);
            assert_eq!(msg_point(info, objc::sel::get("draggedImageLocation")), loc);
            assert_eq!(msg_id(info, objc::sel::get("draggingPasteboard")), board);
            assert!(msg_id(info, objc::sel::get("draggingSource")).is_null());
            assert_eq!(msg_isize(info, objc::sel::get("draggingSequenceNumber")), 7);
            assert_eq!(
                msg_isize(info, objc::sel::get("numberOfValidItemsForDrop")),
                3
            );

            msg_set_isize(info, objc::sel::get("setNumberOfValidItemsForDrop:"), 5);
            assert_eq!(
                msg_isize(info, objc::sel::get("numberOfValidItemsForDrop")),
                5
            );

            assert_eq!(msg_bool(info, objc::sel::get("animatesToDestination")), 0);
            msg_set_bool(info, objc::sel::get("setAnimatesToDestination:"), 1);
            assert_eq!(msg_bool(info, objc::sel::get("animatesToDestination")), 1);

            msg_set_isize(info, objc::sel::get("setDraggingFormation:"), 2);
            assert_eq!(msg_isize(info, objc::sel::get("draggingFormation")), 2);

            // `[NSPasteboard pasteboardWithName:NSDragPboard]` returns the same board.
            let pb_class = objc::class::ptr(objc::class::lookup(c"NSPasteboard").unwrap()) as Id;
            let drag_name = ns_string(pasteboard::DRAG);
            let msg_named: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                std::mem::transmute(objc::msg::entry());
            let by_name = msg_named(pb_class, objc::sel::get("pasteboardWithName:"), drag_name);
            assert_eq!(by_name, board);
            objc::arc::release(drag_name);
        }

        objc::arc::release(info);
        objc::arc::release(window);
    }

    #[test]
    #[cfg_attr(
        target_os = "macos",
        ignore = "SDL's Cocoa video needs the main thread, which libtest gives no test"
    )]
    fn multi_file_drop_dispatches_full_lifecycle_and_populates_pasteboard() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        static LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        static OBSERVED: Mutex<Option<(NSPoint, isize, Vec<String>, Vec<String>, Vec<String>)>> =
            Mutex::new(None);

        unsafe extern "C" fn entered(_r: Id, _s: Sel, _info: Id) -> usize {
            LOG.lock().unwrap().push("entered");
            operation::COPY
        }
        unsafe extern "C" fn updated(_r: Id, _s: Sel, _info: Id) -> usize {
            LOG.lock().unwrap().push("updated");
            operation::COPY
        }
        unsafe extern "C" fn prepare(_r: Id, _s: Sel, _info: Id) -> u8 {
            LOG.lock().unwrap().push("prepare");
            1
        }
        unsafe extern "C" fn perform(_r: Id, _s: Sel, info: Id) -> u8 {
            LOG.lock().unwrap().push("perform");
            let msg_point: unsafe extern "C" fn(Id, Sel) -> NSPoint =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let msg_isize: unsafe extern "C" fn(Id, Sel) -> isize =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let msg_id: unsafe extern "C" fn(Id, Sel) -> Id =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let msg_id_arg: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let msg_read: unsafe extern "C" fn(Id, Sel, Id, Id) -> Id =
                unsafe { std::mem::transmute(objc::msg::entry()) };

            let loc = unsafe { msg_point(info, objc::sel::get("draggingLocation")) };
            let valid = unsafe { msg_isize(info, objc::sel::get("numberOfValidItemsForDrop")) };
            let pb = unsafe { msg_id(info, objc::sel::get("draggingPasteboard")) };

            let filenames_key = ns_string(TYPE_FILENAMES);
            let plist =
                unsafe { msg_id_arg(pb, objc::sel::get("propertyListForType:"), filenames_key) };
            let filenames = read_string_array(plist);
            objc::arc::release(filenames_key);

            let items_arr = unsafe { msg_id(pb, objc::sel::get("pasteboardItems")) };
            let file_url_key = ns_string(TYPE_FILE_URL);
            let mut item_urls = Vec::new();
            if let Some(items) = unsafe { collections::array(items_arr as CFTypeRef) } {
                for item in &items.values {
                    let s = unsafe {
                        msg_id_arg(*item as Id, objc::sel::get("stringForType:"), file_url_key)
                    };
                    item_urls.push(
                        String::from_utf8_lossy(&unsafe { foundation::string::bytes(s) })
                            .into_owned(),
                    );
                }
            }
            objc::arc::release(file_url_key);

            let url_class = objc::class::ptr(objc::class::lookup(c"NSURL").unwrap());
            let classes = collections::new_array(
                &[url_class as CFTypeRef],
                Policy::from_type_callbacks(),
                false,
            ) as Id;
            let urls_arr = unsafe {
                msg_read(
                    pb,
                    objc::sel::get("readObjectsForClasses:options:"),
                    classes,
                    std::ptr::null_mut(),
                )
            };
            let mut read_urls = Vec::new();
            if let Some(urls) = unsafe { collections::array(urls_arr as CFTypeRef) } {
                for url in &urls.values {
                    let contents = unsafe { corefoundation::url::as_url(*url) }.expect("NSURL");
                    read_urls.push(
                        String::from_utf8_lossy(&unsafe {
                            foundation::string::bytes(contents.string() as Id)
                        })
                        .into_owned(),
                    );
                }
            }
            objc::arc::release(classes);

            *OBSERVED.lock().unwrap() = Some((loc, valid, filenames, item_urls, read_urls));
            1
        }
        unsafe extern "C" fn conclude(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("conclude");
        }
        unsafe extern "C" fn ended(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("ended");
        }

        let (window, id) = make_test_window(200.0, 150.0);
        let rect = NSRect {
            origin: NSPoint::default(),
            size: NSSize {
                width: 200.0,
                height: 150.0,
            },
        };
        let class = make_drag_class(
            c"MultiFileDropView",
            c"NSView",
            Some(entered),
            Some(updated),
            None,
            Some(prepare),
            Some(perform),
            Some(conclude),
            Some(ended),
        );
        let view = make_view_of_class(class, rect);
        add_subview(crate::window::content_view_of(window), view);
        call_register(view, &[TYPE_FILENAMES]);

        let inset = crate::window::content_inset(window) as f32;
        crate::event::deliver(Event::DropBegin { window: id });
        crate::event::deliver(Event::DropPosition {
            window: id,
            x: 40.0,
            y: 30.0 + inset,
        });
        crate::event::deliver(Event::DropFile {
            window: id,
            path: "/tmp/first.txt".into(),
            x: 0.0,
            y: 0.0,
        });
        crate::event::deliver(Event::DropFile {
            window: id,
            path: "/tmp/second file.txt".into(),
            x: 0.0,
            y: 0.0,
        });
        crate::event::deliver(Event::DropComplete {
            window: id,
            x: 0.0,
            y: 0.0,
        });

        assert_eq!(
            *LOG.lock().unwrap(),
            [
                "entered", "updated", "prepare", "perform", "conclude", "ended"
            ]
        );
        let (loc, valid, filenames, item_urls, read_urls) =
            OBSERVED.lock().unwrap().take().expect("perform called");
        assert_eq!(loc, NSPoint { x: 40.0, y: 120.0 });
        assert_eq!(valid, 2);
        assert_eq!(filenames, ["/tmp/first.txt", "/tmp/second file.txt"]);
        assert_eq!(
            item_urls,
            ["file:///tmp/first.txt", "file:///tmp/second%20file.txt"]
        );
        assert_eq!(read_urls, item_urls);

        objc::arc::release(view);
        objc::arc::release(window);
    }

    #[test]
    #[cfg_attr(
        target_os = "macos",
        ignore = "SDL's Cocoa video needs the main thread, which libtest gives no test"
    )]
    fn text_drop_delivers_batched_and_standalone_text() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        static RECEIVED: Mutex<Vec<(isize, String, String)>> = Mutex::new(Vec::new());

        unsafe extern "C" fn entered(_r: Id, _s: Sel, _info: Id) -> usize {
            operation::COPY
        }
        unsafe extern "C" fn perform(_r: Id, _s: Sel, info: Id) -> u8 {
            let msg_isize: unsafe extern "C" fn(Id, Sel) -> isize =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let msg_id: unsafe extern "C" fn(Id, Sel) -> Id =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let msg_id_arg: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                unsafe { std::mem::transmute(objc::msg::entry()) };

            let seq = unsafe { msg_isize(info, objc::sel::get("draggingSequenceNumber")) };
            let pb = unsafe { msg_id(info, objc::sel::get("draggingPasteboard")) };
            let uti_key = ns_string(TYPE_STRING);
            let legacy_key = ns_string(TYPE_LEGACY_STRING);
            let uti_val = unsafe { msg_id_arg(pb, objc::sel::get("stringForType:"), uti_key) };
            let legacy_val =
                unsafe { msg_id_arg(pb, objc::sel::get("stringForType:"), legacy_key) };
            let s1 = String::from_utf8_lossy(&unsafe { foundation::string::bytes(uti_val) })
                .into_owned();
            let s2 = String::from_utf8_lossy(&unsafe { foundation::string::bytes(legacy_val) })
                .into_owned();
            objc::arc::release(uti_key);
            objc::arc::release(legacy_key);
            RECEIVED.lock().unwrap().push((seq, s1, s2));
            1
        }

        let (window, id) = make_test_window(200.0, 150.0);
        let rect = NSRect {
            origin: NSPoint::default(),
            size: NSSize {
                width: 200.0,
                height: 150.0,
            },
        };
        let class = make_drag_class(
            c"TextDropView",
            c"NSView",
            Some(entered),
            None,
            None,
            None,
            Some(perform),
            None,
            None,
        );
        let view = make_view_of_class(class, rect);
        add_subview(crate::window::content_view_of(window), view);
        call_register(view, &[TYPE_STRING]);

        let inset = crate::window::content_inset(window) as f32;
        // Batched text drop.
        crate::event::deliver(Event::DropBegin { window: id });
        crate::event::deliver(Event::DropText {
            window: id,
            text: "batched text".into(),
            x: 20.0,
            y: 20.0 + inset,
        });
        crate::event::deliver(Event::DropComplete {
            window: id,
            x: 0.0,
            y: 0.0,
        });
        // Standalone single-event text drop with no Begin/Complete.
        crate::event::deliver(Event::DropText {
            window: id,
            text: "standalone text".into(),
            x: 20.0,
            y: 20.0 + inset,
        });

        let got = RECEIVED.lock().unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, "batched text");
        assert_eq!(got[0].2, "batched text");
        assert_eq!(got[1].1, "standalone text");
        assert_eq!(got[1].2, "standalone text");
        assert!(got[1].0 > got[0].0, "sequence numbers must increase");

        objc::arc::release(view);
        objc::arc::release(window);
    }

    #[test]
    #[cfg_attr(
        target_os = "macos",
        ignore = "SDL's Cocoa video needs the main thread, which libtest gives no test"
    )]
    fn file_drop_walks_superviews_to_matching_window_delegate() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        static LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

        unsafe extern "C" fn child_entered(_r: Id, _s: Sel, _info: Id) -> usize {
            LOG.lock().unwrap().push("child:entered");
            operation::COPY
        }
        unsafe extern "C" fn child_exited(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("child:exited");
        }
        unsafe extern "C" fn child_perform(_r: Id, _s: Sel, _info: Id) -> u8 {
            LOG.lock().unwrap().push("child:perform");
            1
        }
        unsafe extern "C" fn delegate_entered(_r: Id, _s: Sel, _info: Id) -> usize {
            LOG.lock().unwrap().push("delegate:entered");
            operation::COPY
        }
        unsafe extern "C" fn delegate_perform(_r: Id, _s: Sel, _info: Id) -> u8 {
            LOG.lock().unwrap().push("delegate:perform");
            1
        }
        unsafe extern "C" fn delegate_conclude(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("delegate:conclude");
        }

        let (window, id) = make_test_window(200.0, 150.0);
        let rect = NSRect {
            origin: NSPoint::default(),
            size: NSSize {
                width: 200.0,
                height: 150.0,
            },
        };
        let parent = make_view_of_class(objc::class::lookup(c"NSView").unwrap(), rect);
        let child_class = make_drag_class(
            c"TextOnlyChildView",
            c"NSView",
            Some(child_entered),
            None,
            Some(child_exited),
            None,
            Some(child_perform),
            None,
            None,
        );
        let child = make_view_of_class(child_class, rect);
        add_subview(crate::window::content_view_of(window), parent);
        add_subview(parent, child);
        // Child accepts text only; window accepts files and forwards to its delegate.
        call_register(child, &[TYPE_LEGACY_STRING]);
        call_register(window, &[TYPE_FILE_URL]);

        let delegate_class = make_drag_class(
            c"FileWindowDelegate",
            c"NSObject",
            Some(delegate_entered),
            None,
            None,
            None,
            Some(delegate_perform),
            Some(delegate_conclude),
            None,
        );
        let delegate = objc::object::create_instance(delegate_class, 0);
        // SAFETY: `-setDelegate:` on our live NSWindow.
        unsafe {
            let set_del: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc::msg::entry());
            set_del(window, objc::sel::get("setDelegate:"), delegate);
        }

        let inset = crate::window::content_inset(window) as f32;
        crate::event::deliver(Event::DropBegin { window: id });
        crate::event::deliver(Event::DropPosition {
            window: id,
            x: 50.0,
            y: 50.0 + inset,
        });
        crate::event::deliver(Event::DropFile {
            window: id,
            path: "/tmp/doc.pdf".into(),
            x: 0.0,
            y: 0.0,
        });
        crate::event::deliver(Event::DropComplete {
            window: id,
            x: 0.0,
            y: 0.0,
        });

        assert_eq!(
            *LOG.lock().unwrap(),
            [
                "child:entered",
                "child:exited",
                "delegate:entered",
                "delegate:perform",
                "delegate:conclude",
            ]
        );

        objc::arc::release(delegate);
        objc::arc::release(child);
        objc::arc::release(parent);
        objc::arc::release(window);
    }

    #[test]
    #[cfg_attr(
        target_os = "macos",
        ignore = "SDL's Cocoa video needs the main thread, which libtest gives no test"
    )]
    fn destination_can_reject_drop_in_entered_or_prepare() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        static MODE: AtomicIsize = AtomicIsize::new(0);
        static LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

        unsafe extern "C" fn entered(_r: Id, _s: Sel, info: Id) -> usize {
            let msg_isize: unsafe extern "C" fn(Id, Sel) -> isize =
                unsafe { std::mem::transmute(objc::msg::entry()) };
            let count = unsafe { msg_isize(info, objc::sel::get("numberOfValidItemsForDrop")) };
            match MODE.load(Ordering::Relaxed) {
                // Mode 0: rejects empty hover, accepts once drop has payload.
                0 => {
                    if count == 0 {
                        LOG.lock().unwrap().push("entered:empty");
                        operation::NONE
                    } else {
                        LOG.lock().unwrap().push("entered:populated");
                        operation::COPY
                    }
                }
                // Mode 1: always rejects in draggingEntered:.
                1 => {
                    LOG.lock().unwrap().push("entered:reject");
                    operation::NONE
                }
                // Mode 2: accepts in draggingEntered:, rejects in prepareForDragOperation:.
                _ => {
                    LOG.lock().unwrap().push("entered:accept");
                    operation::COPY
                }
            }
        }
        unsafe extern "C" fn prepare(_r: Id, _s: Sel, _info: Id) -> u8 {
            if MODE.load(Ordering::Relaxed) == 2 {
                LOG.lock().unwrap().push("prepare:reject");
                0
            } else {
                LOG.lock().unwrap().push("prepare:ok");
                1
            }
        }
        unsafe extern "C" fn perform(_r: Id, _s: Sel, _info: Id) -> u8 {
            LOG.lock().unwrap().push("perform");
            1
        }
        unsafe extern "C" fn conclude(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("conclude");
        }

        let (window, id) = make_test_window(200.0, 150.0);
        let rect = NSRect {
            origin: NSPoint::default(),
            size: NSSize {
                width: 200.0,
                height: 150.0,
            },
        };
        let class = make_drag_class(
            c"RejectableDropView",
            c"NSView",
            Some(entered),
            None,
            None,
            Some(prepare),
            Some(perform),
            Some(conclude),
            None,
        );
        let view = make_view_of_class(class, rect);
        add_subview(crate::window::content_view_of(window), view);
        call_register(view, &[TYPE_FILE_URL]);
        let inset = crate::window::content_inset(window) as f32;

        // Mode 0: empty pre-payload hover rejected, then real drop succeeds.
        MODE.store(0, Ordering::Relaxed);
        crate::event::deliver(Event::DropBegin { window: id });
        crate::event::deliver(Event::DropPosition {
            window: id,
            x: 30.0,
            y: 30.0 + inset,
        });
        crate::event::deliver(Event::DropFile {
            window: id,
            path: "/tmp/ok.txt".into(),
            x: 0.0,
            y: 0.0,
        });
        crate::event::deliver(Event::DropComplete {
            window: id,
            x: 0.0,
            y: 0.0,
        });
        assert_eq!(
            *LOG.lock().unwrap(),
            [
                "entered:empty",
                "entered:populated",
                "prepare:ok",
                "perform",
                "conclude"
            ]
        );

        // Mode 1: always rejecting in draggingEntered: skips prepare/perform/conclude.
        LOG.lock().unwrap().clear();
        MODE.store(1, Ordering::Relaxed);
        crate::event::deliver(Event::DropFile {
            window: id,
            path: "/tmp/no.txt".into(),
            x: 30.0,
            y: 30.0 + inset,
        });
        assert_eq!(*LOG.lock().unwrap(), ["entered:reject"]);

        // Mode 2: rejecting in prepareForDragOperation: skips perform/conclude.
        LOG.lock().unwrap().clear();
        MODE.store(2, Ordering::Relaxed);
        crate::event::deliver(Event::DropFile {
            window: id,
            path: "/tmp/no2.txt".into(),
            x: 30.0,
            y: 30.0 + inset,
        });
        assert_eq!(*LOG.lock().unwrap(), ["entered:accept", "prepare:reject"]);

        objc::arc::release(view);
        objc::arc::release(window);
    }

    #[test]
    #[cfg_attr(
        target_os = "macos",
        ignore = "SDL's Cocoa video needs the main thread, which libtest gives no test"
    )]
    fn cancelled_hover_sends_dragging_exited() {
        if !sdl3::isolated::run_here_with_dummy_video() {
            return;
        }
        static LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

        unsafe extern "C" fn entered(_r: Id, _s: Sel, _info: Id) -> usize {
            LOG.lock().unwrap().push("entered");
            operation::COPY
        }
        unsafe extern "C" fn exited(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("exited");
        }
        unsafe extern "C" fn prepare(_r: Id, _s: Sel, _info: Id) -> u8 {
            LOG.lock().unwrap().push("prepare");
            1
        }
        unsafe extern "C" fn perform(_r: Id, _s: Sel, _info: Id) -> u8 {
            LOG.lock().unwrap().push("perform");
            1
        }
        unsafe extern "C" fn ended(_r: Id, _s: Sel, _info: Id) {
            LOG.lock().unwrap().push("ended");
        }

        let (window, id) = make_test_window(200.0, 150.0);
        let rect = NSRect {
            origin: NSPoint::default(),
            size: NSSize {
                width: 200.0,
                height: 150.0,
            },
        };
        let class = make_drag_class(
            c"CancelDropView",
            c"NSView",
            Some(entered),
            None,
            Some(exited),
            Some(prepare),
            Some(perform),
            None,
            Some(ended),
        );
        let view = make_view_of_class(class, rect);
        add_subview(crate::window::content_view_of(window), view);
        call_register(view, &[TYPE_FILE_URL]);

        let inset = crate::window::content_inset(window) as f32;
        crate::event::deliver(Event::DropBegin { window: id });
        crate::event::deliver(Event::DropPosition {
            window: id,
            x: 25.0,
            y: 25.0 + inset,
        });
        crate::event::deliver(Event::DropComplete {
            window: id,
            x: 0.0,
            y: 0.0,
        });

        assert_eq!(*LOG.lock().unwrap(), ["entered", "exited", "ended"]);

        objc::arc::release(view);
        objc::arc::release(window);
    }
}
