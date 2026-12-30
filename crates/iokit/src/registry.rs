#![allow(non_snake_case)]

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use corefoundation::base::CFTypeRef;
use corefoundation::callbacks::Policy;
use corefoundation::collections;

type IOReturn = i32;
type KernReturn = i32;
/// `io_object_t`, `io_iterator_t`, `io_service_t`, `io_registry_entry_t`: all
/// `mach_port_t`, represented by SDL instance ids or synthetic iterator handles.
type IoObject = u32;

const SUCCESS: IOReturn = 0;
/// `kIOReturnNoDevice`. The honest failure for a lookup in an empty registry,
/// and distinct from `kIOReturnError` so a caller that tells them apart can.
const NO_DEVICE: IOReturn = 0xe000_02c0u32 as i32;
/// `kIOReturnBadArgument`.
const BAD_ARGUMENT: IOReturn = 0xe000_02c2u32 as i32;
/// `io_name_t` buffer length in `<IOKit/IOTypes.h>`.
const IO_NAME_LEN: usize = 128;
/// `kIORegistryIterateRecursively` from `<IOKit/IOKitLib.h>`.
const ITERATE_RECURSIVELY: u32 = 0x0000_0001;
/// `kIORegistryIterateParents` from `<IOKit/IOKitLib.h>`.
const ITERATE_PARENTS: u32 = 0x0000_0002;

/// Synthetic `io_service_t` for the root `IOPlatformExpertDevice` entry.
/// Kept disjoint from positive SDL joystick instance ids, `ROOT_POWER_DOMAIN`,
/// and iterator handles (`0x8000_0000+`).
const PLATFORM_EXPERT_DEVICE: IoObject = 0x504c_4154;

const DEFAULT_MODEL: &str = "Mac15,3";
const PLATFORM_EXPERT_CLASS: &str = "IOPlatformExpertDevice";
const ROOT_POWER_DOMAIN_CLASS: &str = "IOPMrootDomain";
const HID_DEVICE_CLASS: &str = "IOHIDDevice";
const ITERATOR_CLASS: &str = "OSIterator";

fn platform_model() -> String {
    std::env::var("ROSEMARY_DARWIN_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string())
}

fn platform_uuid() -> Option<String> {
    starnix::system::host_uuid().map(starnix::system::format_uuid_upper)
}

/// Deterministic 10-character uppercase alphanumeric serial derived from
/// `host_uuid`, matching Apple silicon serial syntax (e.g. `Mac15,3`).
// FIXME (ACCURACY): Non-macOS hosts do not expose an unprivileged hardware
// serial number (`/sys/class/dmi/id/product_serial` is root-only on Linux).
// Derive a stable per-host synthetic serial from `host_uuid` so callers
// querying `IOPlatformSerialNumber` receive a consistent machine identifier
// across runs instead of a missing property.
fn platform_serial_number() -> Option<String> {
    starnix::system::host_uuid().map(derive_serial_number)
}

fn derive_serial_number(uuid: [u8; 16]) -> String {
    // 32-symbol uppercase alphanumeric alphabet (5 bits per character).
    const ALPHABET: &[u8; 32] = b"0123456789ABCDEFGHJKLMNPQRSTVWXY";
    const SERIAL_LEN: usize = 10;
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    const MIX_MUL_1: u64 = 0xbf58_476d_1ce4_e5b9;
    const MIX_MUL_2: u64 = 0x94d0_49bb_1331_11eb;

    let mut state = FNV_OFFSET;
    for &byte in b"rosemary:IOPlatformSerialNumber:".iter().chain(&uuid) {
        state ^= u64::from(byte);
        state = state.wrapping_mul(FNV_PRIME);
    }
    // SplitMix64 finalizer so every output character depends on all UUID bytes.
    state ^= state >> 30;
    state = state.wrapping_mul(MIX_MUL_1);
    state ^= state >> 27;
    state = state.wrapping_mul(MIX_MUL_2);
    state ^= state >> 31;

    let mut out = String::with_capacity(SERIAL_LEN);
    for i in 0..SERIAL_LEN {
        let index = ((state >> (i * 5)) & 0x1f) as usize;
        out.push(ALPHABET[index] as char);
    }
    out
}

/// Iterator handles are kept separate from the positive SDL instance ids used
/// as synthetic `io_service_t`s.
static NEXT_ITERATOR: AtomicU32 = AtomicU32::new(0x8000_0000);
/// One level of an `io_iterator_t`. Kept whole rather than drained so
/// `IOIteratorReset` can start it over, and stacked for
/// `IORegistryIteratorEnterEntry`/`IORegistryIteratorExitEntry`.
struct Frame {
    entries: Vec<IoObject>,
    next: usize,
    current: Option<IoObject>,
}

struct Listing {
    plane: Option<Vec<u8>>,
    options: u32,
    frames: Vec<Frame>,
}

static ITERATORS: Mutex<BTreeMap<IoObject, Listing>> = Mutex::new(BTreeMap::new());

fn insert_iterator(plane: Option<Vec<u8>>, options: u32, entries: Vec<IoObject>) -> IoObject {
    let iterator = NEXT_ITERATOR.fetch_add(1, Ordering::Relaxed);
    ITERATORS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        iterator,
        Listing {
            plane,
            options,
            frames: vec![Frame {
                entries,
                next: 0,
                current: None,
            }],
        },
    );
    iterator
}

fn plane_root_entries(plane: &[u8], options: u32) -> Vec<IoObject> {
    if options & ITERATE_PARENTS != 0 {
        return Vec::new();
    }
    match plane {
        b"IOService" => {
            let mut entries = vec![PLATFORM_EXPERT_DEVICE];
            if options & ITERATE_RECURSIVELY != 0 {
                entries.extend(crate::api::services());
            }
            entries
        }
        b"IODeviceTree" => vec![PLATFORM_EXPERT_DEVICE],
        b"IOPower" => vec![ROOT_POWER_DOMAIN],
        _ => Vec::new(),
    }
}

fn entry_relatives(entry: IoObject, plane: &[u8], options: u32) -> Vec<IoObject> {
    if plane != b"IOService" {
        return Vec::new();
    }
    if options & ITERATE_PARENTS != 0 {
        if crate::api::device_for_service(entry).is_some() {
            return vec![PLATFORM_EXPERT_DEVICE];
        }
        return Vec::new();
    }
    if entry == PLATFORM_EXPERT_DEVICE {
        return crate::api::services();
    }
    Vec::new()
}

/// `mach_port_t kIOMasterPortDefault` - and `kIOMainPortDefault`, its current
/// spelling.
///
/// `MACH_PORT_NULL`, which is its value on a Mac too: the constant means "ask
/// for the default", not "here is the master port". A guest loads it and hands
/// it straight to a lookup, so the only thing that matters is that the *cell*
/// exists - an unbound data import here is a load from address zero, which is
/// the fault this symbol was found by.
pub fn data_symbols() -> Vec<(String, u64)> {
    ["_kIOMasterPortDefault", "_kIOMainPortDefault"]
        .into_iter()
        .map(|name| (name.to_string(), corefoundation::base::global_cell(name, 0)))
        .collect()
}

/// `CFMutableDictionaryRef IOServiceMatching(const char *name)`.
///
/// The dictionary really does carry `IOProviderClass`, because a caller is
/// entitled to add keys to it and to read back what it asked for.
pub unsafe extern "C" fn IOServiceMatching(name: *const c_char) -> CFTypeRef {
    // SAFETY: the caller's obligation; a null name gives an empty dictionary,
    // which matches every discoverable HID device.
    let value = match unsafe { corefoundation::string::cstr_bytes(name) } {
        Some(bytes) => corefoundation::string::from_bytes(bytes, false),
        None => return empty_dictionary(),
    };
    let key = corefoundation::string::from_bytes(b"IOProviderClass", false);
    matching_dictionary(key, value)
}

/// `CFMutableDictionaryRef IORegistryEntryIDMatching(uint64_t entryID)`.
pub unsafe extern "C" fn IORegistryEntryIDMatching(entry: u64) -> CFTypeRef {
    let key = corefoundation::string::from_bytes(b"IORegistryEntryID", false);
    let value = collections::new_number(collections::Number::Integer(entry as i64));
    matching_dictionary(key, value)
}

fn matching_dictionary(key: CFTypeRef, value: CFTypeRef) -> CFTypeRef {
    let dictionary = collections::new_dictionary(
        &[(key, value)],
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        true,
    );
    unsafe {
        corefoundation::api::CFRelease(key);
        corefoundation::api::CFRelease(value);
    }
    dictionary
}

fn empty_dictionary() -> CFTypeRef {
    collections::new_dictionary(
        &[],
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        true,
    )
}

/// The matching dictionary is **consumed** by every `IOServiceGetMatching*`
/// call, which is the one piece of IOKit ownership a caller does not do itself.
///
/// # Safety
///
/// `matching` must be null or a CFTypeRef.
unsafe fn consume(matching: CFTypeRef) {
    if !matching.is_null() {
        // SAFETY: the caller's obligation, and the call is a release of a
        // reference the caller has just handed over.
        unsafe { corefoundation::api::CFRelease(matching) };
    }
}

unsafe fn platform_matches(get: impl Fn(&[u8]) -> CFTypeRef) -> bool {
    for key in [
        b"VendorID".as_slice(),
        b"ProductID".as_slice(),
        b"DeviceUsagePage".as_slice(),
        b"DeviceUsage".as_slice(),
        b"BSD Name".as_slice(),
    ] {
        if !get(key).is_null() {
            return false;
        }
    }
    if let Some(id) = unsafe { collections::number(get(b"IORegistryEntryID")) }
        && id.as_i64() != PLATFORM_EXPERT_DEVICE as i64
    {
        return false;
    }
    if let Some(name) = unsafe { corefoundation::string::as_string(get(b"IONameMatch")) }
        && name.utf8() != platform_model().as_bytes()
    {
        return false;
    }
    true
}

unsafe fn matching_services(matching: CFTypeRef) -> Vec<u32> {
    if matching.is_null() {
        return crate::api::services();
    }
    let get = |name: &[u8]| {
        let key = corefoundation::string::from_bytes(name, false);
        let value = unsafe { corefoundation::api::CFDictionaryGetValue(matching, key) };
        unsafe { corefoundation::api::CFRelease(key) };
        value
    };
    let mut matched = Vec::new();
    let provider = get(b"IOProviderClass");
    if let Some(provider) = unsafe { corefoundation::string::as_string(provider) } {
        let class = provider.utf8();
        if class.as_slice() == PLATFORM_EXPERT_CLASS.as_bytes() {
            if unsafe { platform_matches(get) } {
                matched.push(PLATFORM_EXPERT_DEVICE);
            }
            return matched;
        }
        if ![b"IOHIDDevice".as_slice(), b"IOHIDDevice2".as_slice()].contains(&class.as_slice()) {
            return Vec::new();
        }
    } else if (!get(b"IORegistryEntryID").is_null() || !get(b"IONameMatch").is_null())
        && unsafe { platform_matches(get) }
    {
        matched.push(PLATFORM_EXPERT_DEVICE);
    }
    matched.extend(
        crate::hid::Device::discover()
            .into_iter()
            .filter(|device| {
                for (key, actual) in [
                    (b"IORegistryEntryID".as_slice(), device.id as i64),
                    (b"VendorID".as_slice(), device.vendor as i64),
                    (b"ProductID".as_slice(), device.product as i64),
                    (
                        b"DeviceUsagePage".as_slice(),
                        device.elements[0].page as i64,
                    ),
                    (b"DeviceUsage".as_slice(), device.elements[0].usage as i64),
                ] {
                    if let Some(value) = unsafe { collections::number(get(key)) }
                        && value.as_i64() != actual
                    {
                        return false;
                    }
                }
                for key in [b"IONameMatch".as_slice(), b"BSD Name".as_slice()] {
                    if let Some(value) = unsafe { corefoundation::string::as_string(get(key)) }
                        && value.utf8() != device.name.as_bytes()
                    {
                        return false;
                    }
                }
                true
            })
            .map(|d| d.id),
    );
    matched
}

/// `kern_return_t IOServiceGetMatchingServices(port, matching, io_iterator_t *)`.
pub unsafe extern "C" fn IOServiceGetMatchingServices(
    _port: u32,
    matching: CFTypeRef,
    existing: *mut IoObject,
) -> KernReturn {
    let services = unsafe { matching_services(matching) };
    // SAFETY: the reference the caller handed over.
    unsafe { consume(matching) };
    if !existing.is_null() {
        let count = services.len();
        let iterator = insert_iterator(None, 0, services);
        crate::trace_hid(format_args!(
            "IOServiceGetMatchingServices -> {count} service(s)"
        ));
        // SAFETY: an out parameter the caller sized.
        unsafe { existing.write(iterator) };
    }
    SUCCESS
}

/// Resolve the synthetic service id in an `IORegistryEntryIDMatching`
/// dictionary, including HID class, identity, usage, and registry-id filters.
pub unsafe extern "C" fn IOServiceGetMatchingService(_port: u32, matching: CFTypeRef) -> IoObject {
    let entry = unsafe { matching_services(matching) }
        .first()
        .copied()
        .unwrap_or(0);
    unsafe {
        consume(matching);
    }
    entry
}

/// `io_object_t IOIteratorNext(io_iterator_t)`. Zero ends the loop.
pub unsafe extern "C" fn IOIteratorNext(iterator: IoObject) -> IoObject {
    ITERATORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&iterator)
        .and_then(|listing| {
            let frame = listing.frames.last_mut()?;
            let Some(&service) = frame.entries.get(frame.next) else {
                frame.current = None;
                return None;
            };
            frame.next += 1;
            frame.current = Some(service);
            Some(service)
        })
        .unwrap_or(0)
}

/// `void IOIteratorReset(io_iterator_t)`: back to the first service.
pub unsafe extern "C" fn IOIteratorReset(iterator: IoObject) {
    if let Some(listing) = ITERATORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&iterator)
    {
        listing.frames.truncate(1);
        if let Some(root) = listing.frames.first_mut() {
            root.next = 0;
            root.current = None;
        }
    }
}

/// `boolean_t IOIteratorIsValid(io_iterator_t)`.
///
/// True, and that is not the same as "there is something in it": invalid means
/// the registry changed under the iteration and the caller must start again, so
/// answering false would put a program that checks into a loop.
pub unsafe extern "C" fn IOIteratorIsValid(_iterator: IoObject) -> u32 {
    1
}

pub unsafe extern "C" fn IOObjectRelease(object: IoObject) -> KernReturn {
    ITERATORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&object);
    SUCCESS
}

pub unsafe extern "C" fn IOObjectRetain(_object: IoObject) -> KernReturn {
    SUCCESS
}

pub unsafe extern "C" fn IOObjectIsEqualTo(a: IoObject, b: IoObject) -> u32 {
    u32::from(a == b)
}

/// `io_registry_entry_t IORegistryEntryFromPath(port, const io_string_t path)`.
pub unsafe extern "C" fn IORegistryEntryFromPath(_port: u32, path: *const c_char) -> IoObject {
    // SAFETY: the caller's obligation; null or a NUL-terminated path.
    let Some(bytes) = (unsafe { corefoundation::string::cstr_bytes(path) }) else {
        return 0;
    };
    // On macOS, the root of both the IOService and IODeviceTree planes is the
    // IOPlatformExpertDevice entry.
    match bytes {
        b"IOService:/" | b"IODeviceTree:/" => PLATFORM_EXPERT_DEVICE,
        _ => 0,
    }
}

pub unsafe extern "C" fn IORegistryEntryGetParentEntry(
    _entry: IoObject,
    _plane: *const c_char,
    parent: *mut IoObject,
) -> KernReturn {
    if !parent.is_null() {
        // SAFETY: an out parameter the caller sized.
        unsafe { parent.write(0) };
    }
    NO_DEVICE
}

pub unsafe extern "C" fn IORegistryEntryGetRegistryEntryID(
    entry: IoObject,
    id: *mut u64,
) -> KernReturn {
    if !id.is_null() {
        // SAFETY: an out parameter the caller sized.
        unsafe { id.write(entry as u64) };
    }
    match entry {
        0 => NO_DEVICE,
        _ => SUCCESS,
    }
}

/// Write a NUL-terminated string into an `io_name_t` (`char[128]`) buffer.
///
/// # Safety
///
/// `out` must point to a writable `IO_NAME_LEN`-byte buffer.
unsafe fn write_io_name(out: *mut c_char, text: &str) {
    let bytes = text.as_bytes();
    let len = bytes.len().min(IO_NAME_LEN - 1);
    // SAFETY: caller provides an `io_name_t` (`char[128]`).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out, len);
        out.add(len).write(0);
    }
}

/// `kern_return_t IORegistryEntryGetName(io_registry_entry_t, io_name_t)`.
pub unsafe extern "C" fn IORegistryEntryGetName(entry: IoObject, name: *mut c_char) -> KernReturn {
    if name.is_null() {
        return BAD_ARGUMENT;
    }
    let text = if entry == PLATFORM_EXPERT_DEVICE {
        platform_model()
    } else if let Some(device) = crate::api::device_for_service(entry) {
        device.name.clone()
    } else {
        // SAFETY: `io_name_t` is a writable 128-byte char buffer.
        unsafe { name.write(0) };
        return NO_DEVICE;
    };
    // SAFETY: caller provides an `io_name_t` (`char[128]`).
    unsafe { write_io_name(name, &text) };
    SUCCESS
}

fn platform_property(key: &[u8]) -> CFTypeRef {
    match key {
        b"IOPlatformUUID" => platform_uuid().map_or(std::ptr::null_mut(), |uuid| {
            corefoundation::string::from_bytes(uuid.as_bytes(), false)
        }),
        b"IOPlatformSerialNumber" => platform_serial_number().map_or(std::ptr::null_mut(), |s| {
            corefoundation::string::from_bytes(s.as_bytes(), false)
        }),
        b"model" => {
            // macOS stores `IOPlatformExpertDevice`'s `model` as NUL-terminated CFData.
            let mut bytes = platform_model().into_bytes();
            bytes.push(0);
            collections::new_data(bytes)
        }
        _ => std::ptr::null_mut(),
    }
}

fn platform_properties() -> CFTypeRef {
    let mut entries: Vec<(&[u8], CFTypeRef)> =
        vec![(b"model".as_slice(), platform_property(b"model"))];
    for key in [
        b"IOPlatformUUID".as_slice(),
        b"IOPlatformSerialNumber".as_slice(),
    ] {
        let value = platform_property(key);
        if !value.is_null() {
            entries.push((key, value));
        }
    }
    let keys: Vec<_> = entries
        .iter()
        .map(|(key, _)| corefoundation::string::from_bytes(key, false))
        .collect();
    let pairs: Vec<_> = keys
        .iter()
        .zip(&entries)
        .map(|(key, (_, value))| (*key, *value))
        .collect();
    let properties = collections::new_dictionary(
        &pairs,
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        false,
    );
    for key in keys {
        // SAFETY: the dictionary retained each key.
        unsafe { corefoundation::api::CFRelease(key) };
    }
    for (_, value) in entries {
        // SAFETY: the dictionary retained every property value.
        unsafe { corefoundation::api::CFRelease(value) };
    }
    properties
}

fn property(device: &crate::hid::Device, key: &[u8]) -> CFTypeRef {
    let number = |value: i64| collections::new_number(collections::Number::Integer(value));
    match key {
        b"VendorID" => number(device.vendor as i64),
        b"ProductID" => number(device.product as i64),
        b"VersionNumber" => number(device.version as i64),
        b"PrimaryUsagePage" | b"DeviceUsagePage" => number(device.elements[0].page as i64),
        b"PrimaryUsage" | b"DeviceUsage" => number(device.elements[0].usage as i64),
        b"LocationID" | b"IOHIDLocationID" => number(device.id as i64),
        b"MaxInputReportSize" => number(device.max_input_report_size() as i64),
        b"ReportDescriptor" | b"IOHIDReportDescriptorKey" => {
            collections::new_data(device.report_descriptor())
        }
        b"DeviceUsagePairs" => device_usage_pairs(device),
        b"Product" | b"Manufacturer" => {
            corefoundation::string::from_bytes(device.name.as_bytes(), false)
        }
        b"Transport" => corefoundation::string::from_bytes(b"USB", false),
        b"bInterfaceNumber" => number(0),
        _ => std::ptr::null_mut(),
    }
}

fn device_usage_pairs(device: &crate::hid::Device) -> CFTypeRef {
    let page = corefoundation::string::from_bytes(b"DeviceUsagePage", false);
    let usage = corefoundation::string::from_bytes(b"DeviceUsage", false);
    let page_value =
        collections::new_number(collections::Number::Integer(device.elements[0].page as i64));
    let usage_value = collections::new_number(collections::Number::Integer(
        device.elements[0].usage as i64,
    ));
    let pair = collections::new_dictionary(
        &[(page, page_value), (usage, usage_value)],
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: the dictionary retained its entries.
    unsafe {
        corefoundation::api::CFRelease(page);
        corefoundation::api::CFRelease(usage);
        corefoundation::api::CFRelease(page_value);
        corefoundation::api::CFRelease(usage_value);
    }
    let pairs = collections::new_array(&[pair], Policy::from_type_callbacks(), false);
    // SAFETY: the array retained the dictionary.
    unsafe { corefoundation::api::CFRelease(pair) };
    pairs
}

fn registry_properties(device: &crate::hid::Device) -> CFTypeRef {
    let entries = [
        (
            b"IOProviderClass".as_slice(),
            corefoundation::string::from_bytes(b"IOHIDDevice", false),
        ),
        (b"VendorID".as_slice(), property(device, b"VendorID")),
        (b"ProductID".as_slice(), property(device, b"ProductID")),
        (
            b"VersionNumber".as_slice(),
            property(device, b"VersionNumber"),
        ),
        (
            b"PrimaryUsagePage".as_slice(),
            property(device, b"PrimaryUsagePage"),
        ),
        (
            b"PrimaryUsage".as_slice(),
            property(device, b"PrimaryUsage"),
        ),
        (b"LocationID".as_slice(), property(device, b"LocationID")),
        (
            b"MaxInputReportSize".as_slice(),
            property(device, b"MaxInputReportSize"),
        ),
        (
            b"ReportDescriptor".as_slice(),
            property(device, b"ReportDescriptor"),
        ),
        (
            b"DeviceUsagePairs".as_slice(),
            property(device, b"DeviceUsagePairs"),
        ),
        (b"Product".as_slice(), property(device, b"Product")),
        (
            b"Manufacturer".as_slice(),
            property(device, b"Manufacturer"),
        ),
        (b"Transport".as_slice(), property(device, b"Transport")),
        (
            b"bInterfaceNumber".as_slice(),
            property(device, b"bInterfaceNumber"),
        ),
    ];
    let keys: Vec<_> = entries
        .iter()
        .map(|(key, _)| corefoundation::string::from_bytes(key, false))
        .collect();
    let pairs: Vec<_> = keys
        .iter()
        .zip(entries)
        .map(|(key, (_, value))| (*key, value))
        .collect();
    let properties = collections::new_dictionary(
        &pairs,
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        false,
    );
    for key in keys {
        // SAFETY: the dictionary retained each key.
        unsafe { corefoundation::api::CFRelease(key) };
    }
    for (_, value) in entries {
        // SAFETY: the dictionary retained every property value.
        unsafe { corefoundation::api::CFRelease(value) };
    }
    properties
}

/// `CFTypeRef IORegistryEntryCreateCFProperty(entry, key, allocator, options)`.
pub unsafe extern "C" fn IORegistryEntryCreateCFProperty(
    entry: IoObject,
    key: CFTypeRef,
    _allocator: CFTypeRef,
    _options: u32,
) -> CFTypeRef {
    let key = unsafe { corefoundation::string::as_string(key) }
        .map(|s| s.utf8())
        .unwrap_or_default();
    let value = if entry == PLATFORM_EXPERT_DEVICE {
        platform_property(&key)
    } else {
        crate::api::device_for_service(entry)
            .map(|device| property(&device, &key))
            .unwrap_or(std::ptr::null_mut())
    };
    crate::trace_hid(format_args!(
        "IORegistryEntryCreateCFProperty entry={entry} key={} -> {}",
        String::from_utf8_lossy(&key),
        !value.is_null()
    ));
    value
}

/// `CFTypeRef IORegistryEntrySearchCFProperty(entry, plane, key, allocator,
/// options)`.
///
/// The search would go on to the entry's parents or children in `plane`; the
/// entries here have no relatives that carry properties, so it ends at the
/// entry itself.
pub unsafe extern "C" fn IORegistryEntrySearchCFProperty(
    entry: IoObject,
    _plane: *const std::ffi::c_char,
    key: CFTypeRef,
    allocator: CFTypeRef,
    options: u32,
) -> CFTypeRef {
    // SAFETY: the caller's own arguments.
    unsafe { IORegistryEntryCreateCFProperty(entry, key, allocator, options) }
}

pub unsafe extern "C" fn IORegistryEntryCreateCFProperties(
    entry: IoObject,
    properties: *mut CFTypeRef,
    _allocator: CFTypeRef,
    _options: u32,
) -> KernReturn {
    let values = if entry == PLATFORM_EXPERT_DEVICE {
        Some(platform_properties())
    } else {
        crate::api::device_for_service(entry).map(|device| registry_properties(&device))
    };
    crate::trace_hid(format_args!(
        "IORegistryEntryCreateCFProperties entry={entry} -> {}",
        values.is_some()
    ));
    if let Some(values) = values {
        if properties.is_null() {
            // SAFETY: freshly created dictionary with no out-parameter to own it.
            unsafe { corefoundation::api::CFRelease(values) };
            return BAD_ARGUMENT;
        }
        // SAFETY: an out parameter the caller sized.
        unsafe { properties.write(values) };
        SUCCESS
    } else if !properties.is_null() {
        // SAFETY: an out parameter the caller sized.
        unsafe { properties.write(std::ptr::null_mut()) };
        NO_DEVICE
    } else {
        NO_DEVICE
    }
}

/// An `IONotificationPortRef`. Opaque to the guest and never dereferenced by
/// it; it exists so that the pointer is not null.
struct NotificationPort {
    /// The run loop source `IONotificationPortGetRunLoopSource` answers,
    /// made on first request and owned by the port.
    source: CFTypeRef,
    /// Dispatch queue set by `IONotificationPortSetDispatchQueue`, retained
    /// until replaced or the port is destroyed.
    queue: objc::object::Id,
}

/// `IONotificationPortRef IONotificationPortCreate(mach_port_t)`.
///
/// A real allocation, because the calls that follow it - `GetRunLoopSource`,
/// `GetMachPort`, `AddMatchingNotification` - are made without checking, and a
/// null here faults inside the first of them rather than saying anything.
pub unsafe extern "C" fn IONotificationPortCreate(_port: u32) -> *mut c_void {
    Box::into_raw(Box::new(NotificationPort {
        source: std::ptr::null(),
        queue: std::ptr::null_mut(),
    }))
    .cast()
}

/// `void IONotificationPortDestroy(IONotificationPortRef)`.
pub unsafe extern "C" fn IONotificationPortDestroy(port: *mut c_void) {
    if port.is_null() {
        return;
    }
    // SAFETY: the guest hands back what `IONotificationPortCreate` returned,
    // which is this crate's own `Box`.
    let port = unsafe { Box::from_raw(port.cast::<NotificationPort>()) };
    if !port.source.is_null() {
        // SAFETY: the source this port made and owns.
        unsafe {
            corefoundation::api::CFRunLoopSourceInvalidate(port.source);
            corefoundation::api::CFRelease(port.source);
        }
    }
    if !port.queue.is_null() {
        objc::arc::release(port.queue);
    }
}

/// `void IONotificationPortSetDispatchQueue(IONotificationPortRef, dispatch_queue_t)`.
pub unsafe extern "C" fn IONotificationPortSetDispatchQueue(
    port: *mut c_void,
    queue: objc::object::Id,
) {
    if port.is_null() {
        return;
    }
    // SAFETY: a port `IONotificationPortCreate` made.
    let port = unsafe { &mut *port.cast::<NotificationPort>() };
    if !queue.is_null() {
        objc::arc::retain(queue);
    }
    let old = std::mem::replace(&mut port.queue, queue);
    if !old.is_null() {
        objc::arc::release(old);
    }
}

/// `CFRunLoopSourceRef IONotificationPortGetRunLoopSource(IONotificationPortRef)`.
///
/// A source with nothing behind it, which is added to a run loop and never
/// signalled - as no IOKit message ever arrives here.
pub unsafe extern "C" fn IONotificationPortGetRunLoopSource(port: *mut c_void) -> CFTypeRef {
    if port.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a port `IONotificationPortCreate` made.
    let port = unsafe { &mut *port.cast::<NotificationPort>() };
    if port.source.is_null() {
        let context = corefoundation::api::CFRunLoopSourceContext {
            version: 0,
            info: std::ptr::null_mut(),
            retain: std::ptr::null(),
            release: std::ptr::null(),
            copy_description: std::ptr::null(),
            equal: std::ptr::null(),
            hash: std::ptr::null(),
            schedule: std::ptr::null(),
            cancel: std::ptr::null(),
            perform: None,
        };
        // SAFETY: a context that outlives the call, which copies it.
        port.source =
            unsafe { corefoundation::api::CFRunLoopSourceCreate(std::ptr::null(), 0, &context) };
    }
    port.source
}

/// `kern_return_t IOMasterPort(mach_port_t bootstrap, mach_port_t *master)`:
/// `MACH_PORT_NULL`, the default the constant `kIOMasterPortDefault` names.
pub unsafe extern "C" fn IOMasterPort(_bootstrap: u32, master: *mut u32) -> KernReturn {
    if !master.is_null() {
        // SAFETY: the caller's out-parameter.
        unsafe { master.write(0) };
    }
    SUCCESS
}

/// A one-key matching dictionary, as each `IO...Matching` builds.
///
/// # Safety
///
/// `name` is null or a C string.
unsafe fn matching_on(key: &[u8], name: *const c_char) -> CFTypeRef {
    // SAFETY: the caller's obligation.
    let Some(bytes) = (unsafe { corefoundation::string::cstr_bytes(name) }) else {
        return empty_dictionary();
    };
    matching_dictionary(
        corefoundation::string::from_bytes(key, false),
        corefoundation::string::from_bytes(bytes, false),
    )
}

/// `CFMutableDictionaryRef IOServiceNameMatching(const char *name)`.
pub unsafe extern "C" fn IOServiceNameMatching(name: *const c_char) -> CFTypeRef {
    // SAFETY: the caller's C string.
    unsafe { matching_on(b"IONameMatch", name) }
}

/// `CFMutableDictionaryRef IOBSDNameMatching(mach_port_t, uint32_t, const char *)`.
pub unsafe extern "C" fn IOBSDNameMatching(
    _port: u32,
    _options: u32,
    name: *const c_char,
) -> CFTypeRef {
    // SAFETY: the caller's C string.
    unsafe { matching_on(b"BSD Name", name) }
}

/// `kern_return_t IORegistryCreateIterator(port, plane, options, io_iterator_t *)`.
pub unsafe extern "C" fn IORegistryCreateIterator(
    _port: u32,
    plane: *const c_char,
    options: u32,
    iterator: *mut IoObject,
) -> KernReturn {
    if iterator.is_null() {
        return BAD_ARGUMENT;
    }
    let Some(plane) = (unsafe { corefoundation::string::cstr_bytes(plane) }) else {
        // SAFETY: the caller's out-parameter.
        unsafe { iterator.write(0) };
        return BAD_ARGUMENT;
    };
    let entries = plane_root_entries(plane, options);
    let handle = insert_iterator(Some(plane.to_vec()), options, entries);
    // SAFETY: the caller's out-parameter.
    unsafe { iterator.write(handle) };
    SUCCESS
}

/// `kern_return_t IORegistryEntryCreateIterator(entry, plane, options, io_iterator_t *)`.
pub unsafe extern "C" fn IORegistryEntryCreateIterator(
    entry: IoObject,
    plane: *const c_char,
    options: u32,
    iterator: *mut IoObject,
) -> KernReturn {
    if iterator.is_null() {
        return BAD_ARGUMENT;
    }
    let Some(plane) = (unsafe { corefoundation::string::cstr_bytes(plane) }) else {
        // SAFETY: the caller's out-parameter.
        unsafe { iterator.write(0) };
        return BAD_ARGUMENT;
    };
    if entry == 0 {
        // SAFETY: the caller's out-parameter.
        unsafe { iterator.write(0) };
        return BAD_ARGUMENT;
    }
    let entries = entry_relatives(entry, plane, options);
    let handle = insert_iterator(Some(plane.to_vec()), options, entries);
    // SAFETY: the caller's out-parameter.
    unsafe { iterator.write(handle) };
    SUCCESS
}

/// `kern_return_t IORegistryIteratorEnterEntry(io_iterator_t)`.
pub unsafe extern "C" fn IORegistryIteratorEnterEntry(iterator: IoObject) -> KernReturn {
    let target = {
        let iterators = ITERATORS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(listing) = iterators.get(&iterator) else {
            return BAD_ARGUMENT;
        };
        let Some(plane) = listing.plane.clone() else {
            return BAD_ARGUMENT;
        };
        let Some(current) = listing.frames.last().and_then(|frame| frame.current) else {
            return NO_DEVICE;
        };
        (current, plane, listing.options)
    };
    let entries = entry_relatives(target.0, &target.1, target.2);
    let mut iterators = ITERATORS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(listing) = iterators.get_mut(&iterator) else {
        return BAD_ARGUMENT;
    };
    listing.frames.push(Frame {
        entries,
        next: 0,
        current: None,
    });
    SUCCESS
}

/// `kern_return_t IORegistryIteratorExitEntry(io_iterator_t)`.
pub unsafe extern "C" fn IORegistryIteratorExitEntry(iterator: IoObject) -> KernReturn {
    let mut iterators = ITERATORS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(listing) = iterators.get_mut(&iterator) else {
        return BAD_ARGUMENT;
    };
    if listing.plane.is_none() {
        return BAD_ARGUMENT;
    }
    if listing.frames.len() <= 1 {
        return NO_DEVICE;
    }
    listing.frames.pop();
    SUCCESS
}

/// `boolean_t IOObjectConformsTo(io_object_t, const io_name_t className)`:
/// reports class conformance for the platform expert, root power domain, and
/// live HID controller services.
pub unsafe extern "C" fn IOObjectConformsTo(object: IoObject, class: *const c_char) -> u32 {
    let Some(class) = (unsafe { corefoundation::string::cstr_bytes(class) }) else {
        return 0;
    };
    let is_service_base = matches!(class, b"IOService" | b"IORegistryEntry" | b"OSObject");
    let conforms = match object {
        0 => false,
        PLATFORM_EXPERT_DEVICE => class == PLATFORM_EXPERT_CLASS.as_bytes() || is_service_base,
        ROOT_POWER_DOMAIN => class == ROOT_POWER_DOMAIN_CLASS.as_bytes() || is_service_base,
        id if crate::api::device_for_service(id).is_some() => {
            matches!(class, b"IOHIDDevice" | b"IOHIDDevice2") || is_service_base
        }
        _ => false,
    };
    u32::from(conforms)
}

fn object_class(object: IoObject) -> Option<&'static str> {
    match object {
        0 => None,
        PLATFORM_EXPERT_DEVICE => Some(PLATFORM_EXPERT_CLASS),
        ROOT_POWER_DOMAIN => Some(ROOT_POWER_DOMAIN_CLASS),
        id if ITERATORS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&id) =>
        {
            Some(ITERATOR_CLASS)
        }
        id if crate::api::device_for_service(id).is_some() => Some(HID_DEVICE_CLASS),
        _ => None,
    }
}

/// `kern_return_t IOObjectGetClass(io_object_t, io_name_t)`.
pub unsafe extern "C" fn IOObjectGetClass(object: IoObject, class_name: *mut c_char) -> KernReturn {
    if class_name.is_null() {
        return BAD_ARGUMENT;
    }
    let Some(class) = object_class(object) else {
        // SAFETY: `io_name_t` is a writable 128-byte char buffer.
        unsafe { class_name.write(0) };
        return if object == 0 { BAD_ARGUMENT } else { NO_DEVICE };
    };
    // SAFETY: caller provides an `io_name_t` (`char[128]`).
    unsafe { write_io_name(class_name, class) };
    SUCCESS
}

/// `CFStringRef IOObjectCopyClass(io_object_t)`.
pub unsafe extern "C" fn IOObjectCopyClass(object: IoObject) -> CFTypeRef {
    let Some(class) = object_class(object) else {
        return std::ptr::null();
    };
    corefoundation::string::from_bytes(class.as_bytes(), false)
}

/// `kIOReturnUnsupported`.
const UNSUPPORTED: IOReturn = -536_870_201;

/// `IOReturn IOCreatePlugInInterfaceForService(service, pluginType,
/// interfaceType, IOCFPlugInInterface ***, SInt32 *score)`: refused, as no
/// service here has a user-space driver plug-in.
pub unsafe extern "C" fn IOCreatePlugInInterfaceForService(
    _service: IoObject,
    _plugin_type: CFTypeRef,
    _interface_type: CFTypeRef,
    interface: *mut *mut c_void,
    score: *mut i32,
) -> IOReturn {
    // SAFETY: the caller's out-parameters.
    unsafe {
        if !interface.is_null() {
            interface.write(std::ptr::null_mut());
        }
        if !score.is_null() {
            score.write(0);
        }
    }
    UNSUPPORTED
}

/// `kern_return_t IODestroyPlugInInterface(IOCFPlugInInterface **)`.
pub unsafe extern "C" fn IODestroyPlugInInterface(_interface: *mut c_void) -> KernReturn {
    SUCCESS
}

/// The `io_connect_t` `IORegisterForSystemPower` answers: any live-looking
/// port name, since the calls it is passed to accept and ignore it.
const ROOT_POWER_DOMAIN: IoObject = 0x5057_5200;

/// `io_connect_t IORegisterForSystemPower(void *refcon, IONotificationPortRef *,
/// IOServiceInterestCallback, io_object_t *notifier)`
///
/// Registered, and never called back: this host's sleep and wake do not reach
/// the guest, so a program is not told to prepare for either.
pub unsafe extern "C" fn IORegisterForSystemPower(
    _refcon: *mut c_void,
    port: *mut *mut c_void,
    _callback: *const c_void,
    notifier: *mut IoObject,
) -> IoObject {
    // SAFETY: the caller's out-parameters.
    unsafe {
        if !port.is_null() {
            port.write(IONotificationPortCreate(0));
        }
        if !notifier.is_null() {
            notifier.write(ROOT_POWER_DOMAIN);
        }
    }
    ROOT_POWER_DOMAIN
}

/// `IOReturn IODeregisterForSystemPower(io_object_t *notifier)`: the
/// registration above, which never calls back, has nothing to undo.
pub unsafe extern "C" fn IODeregisterForSystemPower(_notifier: *mut IoObject) -> IOReturn {
    SUCCESS
}

/// `IOReturn IOAllowPowerChange(io_connect_t, intptr_t)` and
/// `IOCancelPowerChange`: answers to a notification that never comes.
pub unsafe extern "C" fn IOAllowPowerChange(
    _kernel_port: IoObject,
    _notification: isize,
) -> IOReturn {
    SUCCESS
}

/// `mach_port_t IONotificationPortGetMachPort(IONotificationPortRef)`.
///
/// `MACH_PORT_NULL`. A port from `darwin::mach` would be one nothing ever sends
/// to, and a caller that adds it to a run loop would then wait on a port that
/// cannot receive - which is the same nothing, arrived at more expensively.
pub unsafe extern "C" fn IONotificationPortGetMachPort(_port: *mut c_void) -> u32 {
    0
}

/// `kern_return_t IOServiceAddMatchingNotification(port, type, matching,
/// callback, refcon, io_iterator_t *)`.
///
/// Succeeds with an empty iterator. The caller must drain it - that is what
/// arms the notification on a Mac - and draining nothing is what it does here.
/// The callback is never called, because nothing is ever added to this
/// registry.
pub unsafe extern "C" fn IOServiceAddMatchingNotification(
    _port: *mut c_void,
    _notification_type: *const c_char,
    matching: CFTypeRef,
    _callback: *const c_void,
    _refcon: *mut c_void,
    notification: *mut IoObject,
) -> KernReturn {
    // SAFETY: the reference the caller handed over.
    unsafe { consume(matching) };
    if !notification.is_null() {
        // SAFETY: an out parameter the caller sized.
        unsafe { notification.write(0) };
    }
    SUCCESS
}

/// `kern_return_t IOServiceAddInterestNotification(port, service, interestType,
/// callback, refCon, io_object_t *)`.
pub unsafe extern "C" fn IOServiceAddInterestNotification(
    _port: *mut c_void,
    service: IoObject,
    _interest_type: *const c_char,
    _callback: *const c_void,
    _refcon: *mut c_void,
    notification: *mut IoObject,
) -> KernReturn {
    if service == 0 {
        if !notification.is_null() {
            // SAFETY: caller's out-parameter.
            unsafe { notification.write(0) };
        }
        return NO_DEVICE;
    }
    if !notification.is_null() {
        // SAFETY: caller's out-parameter; `IOObjectRelease` accepts this handle.
        unsafe { notification.write(service) };
    }
    SUCCESS
}

/// `kern_return_t IOServiceOpen(service, owningTask, type, io_connect_t *)`.
///
/// Refused because no kernel user-client drivers are exposed here.
pub unsafe extern "C" fn IOServiceOpen(
    _service: IoObject,
    _owning_task: u32,
    _kind: u32,
    connect: *mut IoObject,
) -> KernReturn {
    if !connect.is_null() {
        // SAFETY: caller's out-parameter.
        unsafe { connect.write(0) };
    }
    UNSUPPORTED
}

/// `kern_return_t IOServiceClose(io_connect_t)`.
pub unsafe extern "C" fn IOServiceClose(connect: IoObject) -> KernReturn {
    match connect {
        0 => BAD_ARGUMENT,
        ROOT_POWER_DOMAIN => SUCCESS,
        _ => NO_DEVICE,
    }
}

/// `void IODispatchCalloutFromMessage(void *unused, mach_msg_header_t *, void *reference)`.
///
/// Nothing here delivers an IOKit message, so there is never one to dispatch.
pub unsafe extern "C" fn IODispatchCalloutFromMessage(
    _unused: *mut c_void,
    _message: *mut c_void,
    _reference: *mut c_void,
) {
}

/// `CFDictionaryRef KextManagerCopyLoadedKextInfo(CFArrayRef ids, CFArrayRef keys)`.
///
/// Empty: there is no kernel extension loaded on a host that has no XNU. A
/// caller looking for a particular bundle id finds it absent, which is the true
/// answer, where a null return would be read as the query itself failing.
pub unsafe extern "C" fn KextManagerCopyLoadedKextInfo(
    _ids: CFTypeRef,
    _keys: CFTypeRef,
) -> CFTypeRef {
    empty_dictionary()
}

/// `CFDictionaryRef IODisplayCreateInfoDictionary(io_service_t, IOOptionBits)`.
///
/// Empty, which is what IOGraphicsLib answers when no display service stands
/// behind the framebuffer - and `CGDisplayIOServicePort` names none here.
/// Never null, as on a Mac.
pub unsafe extern "C" fn IODisplayCreateInfoDictionary(
    _framebuffer: u32,
    _options: u32,
) -> CFTypeRef {
    empty_dictionary()
}

exports::exports! {
    functions {
        "KextManagerCopyLoadedKextInfo" => KextManagerCopyLoadedKextInfo,
        "IODisplayCreateInfoDictionary" => IODisplayCreateInfoDictionary,
        "IOServiceMatching" => IOServiceMatching,
        "IORegistryEntryIDMatching" => IORegistryEntryIDMatching,
        "IOServiceGetMatchingServices" => IOServiceGetMatchingServices,
        "IOServiceGetMatchingService" => IOServiceGetMatchingService,
        "IOIteratorNext" => IOIteratorNext,
        "IOIteratorIsValid" => IOIteratorIsValid,
        "IOIteratorReset" => IOIteratorReset,
        "IOObjectRelease" => IOObjectRelease,
        "IOObjectRetain" => IOObjectRetain,
        "IOObjectIsEqualTo" => IOObjectIsEqualTo,
        "IORegistryEntryFromPath" => IORegistryEntryFromPath,
        "IORegistryEntryGetParentEntry" => IORegistryEntryGetParentEntry,
        "IORegistryEntryGetName" => IORegistryEntryGetName,
        "IORegistryEntryGetRegistryEntryID" => IORegistryEntryGetRegistryEntryID,
        "IORegistryEntryCreateCFProperty" => IORegistryEntryCreateCFProperty,
        "IORegistryEntryCreateCFProperties" => IORegistryEntryCreateCFProperties,
        "IORegistryEntrySearchCFProperty" => IORegistryEntrySearchCFProperty,
        "IONotificationPortCreate" => IONotificationPortCreate,
        "IONotificationPortDestroy" => IONotificationPortDestroy,
        "IONotificationPortGetMachPort" => IONotificationPortGetMachPort,
        "IONotificationPortSetDispatchQueue" => IONotificationPortSetDispatchQueue,
        "IOServiceAddMatchingNotification" => IOServiceAddMatchingNotification,
        "IOServiceAddInterestNotification" => IOServiceAddInterestNotification,
        "IOServiceOpen" => IOServiceOpen,
        "IOServiceClose" => IOServiceClose,
        "IODispatchCalloutFromMessage" => IODispatchCalloutFromMessage,
        "IONotificationPortGetRunLoopSource" => IONotificationPortGetRunLoopSource,
        // `IOMainPort` is the same call under the name macOS 12 gave it.
        "IOMasterPort" | "IOMainPort" => IOMasterPort,
        "IOServiceNameMatching" => IOServiceNameMatching,
        "IOBSDNameMatching" => IOBSDNameMatching,
        "IORegistryCreateIterator" => IORegistryCreateIterator,
        "IORegistryEntryCreateIterator" => IORegistryEntryCreateIterator,
        "IORegistryIteratorEnterEntry" => IORegistryIteratorEnterEntry,
        "IORegistryIteratorExitEntry" => IORegistryIteratorExitEntry,
        "IOObjectConformsTo" => IOObjectConformsTo,
        "IOObjectGetClass" => IOObjectGetClass,
        "IOObjectCopyClass" => IOObjectCopyClass,
        "IOCreatePlugInInterfaceForService" => IOCreatePlugInInterfaceForService,
        "IODestroyPlugInInterface" => IODestroyPlugInInterface,
        "IORegisterForSystemPower" => IORegisterForSystemPower,
        "IODeregisterForSystemPower" => IODeregisterForSystemPower,
        "IOAllowPowerChange" | "IOCancelPowerChange" => IOAllowPowerChange,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notification_port_dispatch_queue_and_service_lifecycle() {
        unsafe {
            let port = IONotificationPortCreate(0);
            assert!(!port.is_null());
            IONotificationPortSetDispatchQueue(port, std::ptr::null_mut());
            IONotificationPortDestroy(port);

            let mut name = [1 as c_char; IO_NAME_LEN];
            assert_eq!(IORegistryEntryGetName(0, name.as_mut_ptr()), NO_DEVICE);
            assert_eq!(name[0], 0);
            assert_eq!(
                IORegistryEntryGetName(0, std::ptr::null_mut()),
                BAD_ARGUMENT
            );

            let mut connect = 42;
            assert_eq!(IOServiceOpen(1, 0, 0, &mut connect), UNSUPPORTED);
            assert_eq!(connect, 0);
            assert_eq!(IOServiceClose(ROOT_POWER_DOMAIN), SUCCESS);
            assert_eq!(IOServiceClose(0), BAD_ARGUMENT);

            let mut notifier = 0;
            assert_eq!(
                IOServiceAddInterestNotification(
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &mut notifier,
                ),
                NO_DEVICE
            );
            assert_eq!(
                IOServiceAddInterestNotification(
                    std::ptr::null_mut(),
                    ROOT_POWER_DOMAIN,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &mut notifier,
                ),
                SUCCESS
            );
            assert_eq!(notifier, ROOT_POWER_DOMAIN);
        }
    }

    #[test]
    fn platform_expert_is_reachable_by_path_and_matching() {
        corefoundation::bootstrap();
        unsafe {
            assert_eq!(IORegistryEntryFromPath(0, std::ptr::null()), 0);
            assert_eq!(
                IORegistryEntryFromPath(0, c"IOService:/nonexistent".as_ptr()),
                0
            );

            let from_service_root = IORegistryEntryFromPath(0, c"IOService:/".as_ptr());
            let from_device_tree = IORegistryEntryFromPath(0, c"IODeviceTree:/".as_ptr());
            assert_eq!(from_service_root, PLATFORM_EXPERT_DEVICE);
            assert_eq!(from_device_tree, PLATFORM_EXPERT_DEVICE);

            let matched = IOServiceGetMatchingService(
                0,
                IOServiceMatching(c"IOPlatformExpertDevice".as_ptr()),
            );
            assert_eq!(matched, PLATFORM_EXPERT_DEVICE);

            let mut iterator = 0;
            assert_eq!(
                IOServiceGetMatchingServices(
                    0,
                    IOServiceMatching(c"IOPlatformExpertDevice".as_ptr()),
                    &mut iterator,
                ),
                SUCCESS
            );
            assert_ne!(iterator, 0);
            assert_eq!(IOIteratorNext(iterator), PLATFORM_EXPERT_DEVICE);
            assert_eq!(IOIteratorNext(iterator), 0);
            let iter_class = IOObjectCopyClass(iterator);
            assert_eq!(
                corefoundation::string::as_string(iter_class).map(|s| s.utf8()),
                Some(ITERATOR_CLASS.as_bytes().to_vec())
            );
            corefoundation::api::CFRelease(iter_class);
            assert_eq!(IOObjectRelease(iterator), SUCCESS);

            let mut entry_id = 0u64;
            assert_eq!(
                IORegistryEntryGetRegistryEntryID(matched, &mut entry_id),
                SUCCESS
            );
            assert_eq!(
                IOServiceGetMatchingService(0, IORegistryEntryIDMatching(entry_id)),
                PLATFORM_EXPERT_DEVICE
            );

            let model = platform_model();
            let model_cstr = std::ffi::CString::new(model.as_str()).unwrap();
            assert_eq!(
                IOServiceGetMatchingService(0, IOServiceNameMatching(model_cstr.as_ptr())),
                PLATFORM_EXPERT_DEVICE
            );

            let mut name = [0 as c_char; IO_NAME_LEN];
            assert_eq!(IORegistryEntryGetName(matched, name.as_mut_ptr()), SUCCESS);
            assert_eq!(
                std::ffi::CStr::from_ptr(name.as_ptr()).to_str().unwrap(),
                model
            );

            assert_eq!(
                IOObjectConformsTo(matched, c"IOPlatformExpertDevice".as_ptr()),
                1
            );
            assert_eq!(IOObjectConformsTo(matched, c"IOService".as_ptr()), 1);
            assert_eq!(IOObjectConformsTo(matched, c"IOHIDDevice".as_ptr()), 0);

            let class = IOObjectCopyClass(matched);
            assert_eq!(
                corefoundation::string::as_string(class).map(|s| s.utf8()),
                Some(PLATFORM_EXPERT_CLASS.as_bytes().to_vec())
            );
            corefoundation::api::CFRelease(class);

            assert_eq!(IOObjectRelease(matched), SUCCESS);
        }
    }

    #[test]
    fn platform_expert_properties_are_stable_and_match_host_uuid() {
        corefoundation::bootstrap();
        unsafe {
            let entry = IORegistryEntryFromPath(0, c"IOService:/".as_ptr());
            assert_ne!(entry, 0);

            let uuid_key = corefoundation::string::from_bytes(b"IOPlatformUUID", false);
            let serial_key = corefoundation::string::from_bytes(b"IOPlatformSerialNumber", false);
            let model_key = corefoundation::string::from_bytes(b"model", false);

            let uuid_1 = IORegistryEntryCreateCFProperty(entry, uuid_key, std::ptr::null(), 0);
            let uuid_2 = IORegistryEntrySearchCFProperty(
                entry,
                c"IOService".as_ptr(),
                uuid_key,
                std::ptr::null(),
                0,
            );
            let serial_1 = IORegistryEntryCreateCFProperty(entry, serial_key, std::ptr::null(), 0);
            let serial_2 = IORegistryEntryCreateCFProperty(entry, serial_key, std::ptr::null(), 0);
            let model_val = IORegistryEntryCreateCFProperty(entry, model_key, std::ptr::null(), 0);

            let expected_uuid =
                starnix::system::host_uuid().map(starnix::system::format_uuid_upper);
            match expected_uuid {
                Some(expected) => {
                    assert!(!uuid_1.is_null());
                    let text_1 = corefoundation::string::as_string(uuid_1)
                        .expect("IOPlatformUUID must be a CFString")
                        .utf8();
                    let text_2 = corefoundation::string::as_string(uuid_2)
                        .expect("searched IOPlatformUUID must be a CFString")
                        .utf8();
                    assert_eq!(text_1, expected.as_bytes());
                    assert_eq!(text_1, text_2);
                    assert_eq!(text_1.len(), 36);

                    assert!(!serial_1.is_null());
                    let s1 = corefoundation::string::as_string(serial_1)
                        .expect("IOPlatformSerialNumber must be a CFString")
                        .utf8();
                    let s2 = corefoundation::string::as_string(serial_2)
                        .expect("repeated IOPlatformSerialNumber must be a CFString")
                        .utf8();
                    assert_eq!(s1, s2);
                    assert_eq!(s1.len(), 10);
                    assert!(
                        s1.iter()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    );

                    corefoundation::api::CFRelease(uuid_1);
                    corefoundation::api::CFRelease(uuid_2);
                    corefoundation::api::CFRelease(serial_1);
                    corefoundation::api::CFRelease(serial_2);
                }
                None => {
                    assert!(uuid_1.is_null());
                    assert!(uuid_2.is_null());
                    assert!(serial_1.is_null());
                    assert!(serial_2.is_null());
                }
            }

            assert!(!model_val.is_null());
            let mut expected_model = platform_model().into_bytes();
            expected_model.push(0);
            assert_eq!(
                collections::data(model_val).map(|b| b.as_slice()),
                Some(expected_model.as_slice())
            );
            corefoundation::api::CFRelease(model_val);

            let mut dict = std::ptr::null();
            assert_eq!(
                IORegistryEntryCreateCFProperties(entry, &mut dict, std::ptr::null(), 0),
                SUCCESS
            );
            assert!(!dict.is_null());
            assert!(!corefoundation::api::CFDictionaryGetValue(dict, model_key).is_null());
            assert_eq!(
                !corefoundation::api::CFDictionaryGetValue(dict, uuid_key).is_null(),
                starnix::system::host_uuid().is_some()
            );
            assert_eq!(
                !corefoundation::api::CFDictionaryGetValue(dict, serial_key).is_null(),
                starnix::system::host_uuid().is_some()
            );

            corefoundation::api::CFRelease(dict);
            corefoundation::api::CFRelease(uuid_key);
            corefoundation::api::CFRelease(serial_key);
            corefoundation::api::CFRelease(model_key);
        }
    }

    #[test]
    fn derived_serial_number_is_deterministic_and_sensitive_to_input() {
        let a = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        let mut b = a;
        b[15] ^= 1;
        let serial_a = derive_serial_number(a);
        assert_eq!(serial_a, derive_serial_number(a));
        assert_eq!(serial_a.len(), 10);
        assert!(
            serial_a
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        );
        assert_ne!(serial_a, derive_serial_number(b));
    }

    #[test]
    fn registry_iterator_walks_enters_exits_and_resets() {
        unsafe {
            let mut iter = 99u32;
            assert_eq!(
                IORegistryCreateIterator(0, std::ptr::null(), 0, &mut iter),
                BAD_ARGUMENT
            );
            assert_eq!(iter, 0);
            assert_eq!(
                IORegistryCreateIterator(0, c"IODeviceTree".as_ptr(), 0, std::ptr::null_mut()),
                BAD_ARGUMENT
            );

            assert_eq!(
                IORegistryCreateIterator(0, c"IODeviceTree".as_ptr(), 0, &mut iter),
                SUCCESS
            );
            assert_ne!(iter, 0);
            // Cannot enter before advancing or exit from the root frame.
            assert_eq!(IORegistryIteratorEnterEntry(iter), NO_DEVICE);
            assert_eq!(IORegistryIteratorExitEntry(iter), NO_DEVICE);

            let entry = IOIteratorNext(iter);
            assert_eq!(entry, PLATFORM_EXPERT_DEVICE);

            assert_eq!(IORegistryIteratorEnterEntry(iter), SUCCESS);
            assert_eq!(IOIteratorNext(iter), 0);
            assert_eq!(IORegistryIteratorEnterEntry(iter), NO_DEVICE);
            assert_eq!(IORegistryIteratorExitEntry(iter), SUCCESS);
            assert_eq!(IOIteratorNext(iter), 0);
            assert_eq!(IORegistryIteratorExitEntry(iter), NO_DEVICE);

            // Reset restores the root frame from the start.
            IOIteratorReset(iter);
            assert_eq!(IOIteratorNext(iter), PLATFORM_EXPERT_DEVICE);
            assert_eq!(IORegistryIteratorEnterEntry(iter), SUCCESS);
            IOIteratorReset(iter);
            assert_eq!(IORegistryIteratorExitEntry(iter), NO_DEVICE);
            assert_eq!(IOIteratorNext(iter), PLATFORM_EXPERT_DEVICE);
            assert_eq!(IOObjectRelease(iter), SUCCESS);

            // `kIORegistryIterateParents` from root yields no entries.
            let mut parents_iter = 0u32;
            assert_eq!(
                IORegistryCreateIterator(
                    0,
                    c"IOService".as_ptr(),
                    ITERATE_PARENTS,
                    &mut parents_iter,
                ),
                SUCCESS
            );
            assert_ne!(parents_iter, 0);
            assert_eq!(IOIteratorNext(parents_iter), 0);
            assert_eq!(IOObjectRelease(parents_iter), SUCCESS);

            // `IORegistryEntryCreateIterator` rejects invalid handles and yields a real iterator.
            let mut child_iter = 99u32;
            assert_eq!(
                IORegistryEntryCreateIterator(0, c"IOService".as_ptr(), 0, &mut child_iter),
                BAD_ARGUMENT
            );
            assert_eq!(child_iter, 0);
            assert_eq!(
                IORegistryEntryCreateIterator(
                    PLATFORM_EXPERT_DEVICE,
                    c"IODeviceTree".as_ptr(),
                    0,
                    &mut child_iter,
                ),
                SUCCESS
            );
            assert_ne!(child_iter, 0);
            assert_eq!(IOIteratorNext(child_iter), 0);
            assert_eq!(IOObjectRelease(child_iter), SUCCESS);
        }
    }

    #[test]
    fn object_get_class_matches_known_and_invalid_objects() {
        unsafe {
            let mut buf = [1 as c_char; IO_NAME_LEN];
            assert_eq!(IOObjectGetClass(0, buf.as_mut_ptr()), BAD_ARGUMENT);
            assert_eq!(buf[0], 0);
            assert_eq!(
                IOObjectGetClass(PLATFORM_EXPERT_DEVICE, std::ptr::null_mut()),
                BAD_ARGUMENT
            );
            assert_eq!(IOObjectGetClass(0x1234_5678, buf.as_mut_ptr()), NO_DEVICE);
            assert_eq!(buf[0], 0);

            assert_eq!(
                IOObjectGetClass(PLATFORM_EXPERT_DEVICE, buf.as_mut_ptr()),
                SUCCESS
            );
            assert_eq!(
                std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap(),
                PLATFORM_EXPERT_CLASS
            );

            assert_eq!(
                IOObjectGetClass(ROOT_POWER_DOMAIN, buf.as_mut_ptr()),
                SUCCESS
            );
            assert_eq!(
                std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap(),
                ROOT_POWER_DOMAIN_CLASS
            );

            let mut iter = 0u32;
            assert_eq!(
                IORegistryCreateIterator(0, c"IOPower".as_ptr(), 0, &mut iter),
                SUCCESS
            );
            assert_eq!(IOObjectGetClass(iter, buf.as_mut_ptr()), SUCCESS);
            assert_eq!(
                std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap(),
                ITERATOR_CLASS
            );
            assert_eq!(IOIteratorNext(iter), ROOT_POWER_DOMAIN);
            assert_eq!(IOObjectRelease(iter), SUCCESS);
        }
    }
}
