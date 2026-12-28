#![allow(non_snake_case)]

use std::ffi::c_void;
use std::io::Write;

use corefoundation::base::{CFTypeID, CFTypeRef};
use corefoundation::callbacks::Policy;
use corefoundation::collections::Number;

#[repr(C)]
struct ColorSpace {
    isa: *const c_void,
    /// The `kCGColorSpace...` name it was made with, retained, or null for one
    /// made without a name.
    name: CFTypeRef,
    /// Colour components: 3 for RGB, 1 for gray, 0 for a pattern space.
    components: usize,
}

/// `CGDataProviderReleaseDataCallback`.
type ReleaseData = Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize)>;

/// `CGDataConsumerPutBytesCallback`.
type PutBytes = Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> usize>;
/// `CGDataConsumerReleaseInfoCallback`.
type ReleaseConsumer = Option<unsafe extern "C" fn(*mut c_void)>;

/// `CGDataConsumerCallbacks`, layout-compatible with CoreGraphics.
#[repr(C)]
pub struct CGDataConsumerCallbacks {
    pub put_bytes: PutBytes,
    pub release_consumer: ReleaseConsumer,
}

enum ConsumerSink {
    Callbacks {
        info: *mut c_void,
        put_bytes: PutBytes,
        release_consumer: ReleaseConsumer,
    },
    CfData(CFTypeRef),
    File(Option<std::fs::File>),
}

#[repr(C)]
struct DataConsumer {
    isa: *const c_void,
    sink: *mut ConsumerSink,
}

#[repr(C)]
struct DataProvider {
    isa: *const c_void,
    info: *mut c_void,
    data: *const u8,
    size: usize,
    release: ReleaseData,
}

/// A `CGImage` over the bytes of a data provider, which it retains.
#[repr(C)]
struct Image {
    isa: *const c_void,
    width: usize,
    height: usize,
    bits_per_component: usize,
    bits_per_pixel: usize,
    bytes_per_row: usize,
    bitmap_info: u32,
    provider: CFTypeRef,
    space: CFTypeRef,
    /// Made by `CGImageMaskCreate`: its samples say where to paint, 0 being
    /// "paint" and full scale "do not".
    is_mask: bool,
    /// A mask's decode array, which maps a sample's 0 and full scale to the
    /// values above: `[0, 1]` unless the caller gave another.
    decode: [f64; 2],
}

/// An ImageIO source. The encoded bytes stay retained (either via a `CFData`
/// or via a `CGDataProvider`) so decoding is deferred until requested.
#[repr(C)]
struct ImageSource {
    isa: *const c_void,
    data: CFTypeRef,
    provider: CFTypeRef,
}

struct DestinationFrame {
    bitmap: crate::raster::Bitmap,
    options: crate::raster::EncodeOptions,
}

struct DestinationState {
    consumer: CFTypeRef,
    format: crate::raster::ImageFormat,
    capacity: usize,
    finalized: bool,
    default_quality: f64,
    default_dpi_x: Option<f64>,
    default_dpi_y: Option<f64>,
    frames: Vec<DestinationFrame>,
}

/// An ImageIO destination that collects frames and writes the encoded container
/// to its `CGDataConsumer` when finalized.
#[repr(C)]
struct ImageDestination {
    isa: *const c_void,
    state: *mut DestinationState,
}

/// `CGImageSourceStatus` values from `<ImageIO/CGImageSource.h>`.
const IMAGE_STATUS_UNEXPECTED_EOF: i32 = -5;
const IMAGE_STATUS_INVALID_DATA: i32 = -4;
const IMAGE_STATUS_UNKNOWN_TYPE: i32 = -3;
const IMAGE_STATUS_COMPLETE: i32 = 0;

pub fn install() {
    let space =
        corefoundation::base::register(c"__CGColorSpace", None, size_of::<ColorSpace>(), true);
    space.replace_method(
        objc::sel::get("dealloc"),
        color_space_dealloc as *const c_void,
        c"v16@0:8",
    );
    let provider =
        corefoundation::base::register(c"__CGDataProvider", None, size_of::<DataProvider>(), true);
    provider.replace_method(
        objc::sel::get("dealloc"),
        provider_dealloc as *const c_void,
        c"v16@0:8",
    );
    let consumer =
        corefoundation::base::register(c"__CGDataConsumer", None, size_of::<DataConsumer>(), true);
    consumer.replace_method(
        objc::sel::get("dealloc"),
        consumer_dealloc as *const c_void,
        c"v16@0:8",
    );
    let image = corefoundation::base::register(c"__CGImage", None, size_of::<Image>(), true);
    image.replace_method(
        objc::sel::get("dealloc"),
        image_dealloc as *const c_void,
        c"v16@0:8",
    );
    let source =
        corefoundation::base::register(c"__CGImageSource", None, size_of::<ImageSource>(), true);
    source.replace_method(
        objc::sel::get("dealloc"),
        image_source_dealloc as *const c_void,
        c"v16@0:8",
    );
    let destination = corefoundation::base::register(
        c"__CGImageDestination",
        None,
        size_of::<ImageDestination>(),
        true,
    );
    destination.replace_method(
        objc::sel::get("dealloc"),
        image_destination_dealloc as *const c_void,
        c"v16@0:8",
    );
}

/// Hands the bytes back to their owner, which is how Qt learns that the
/// `QImage` a `CGImage` was made over may be detached again.
unsafe extern "C" fn provider_dealloc(receiver: objc::object::Id, _sel: objc::sel::Sel) {
    // SAFETY: `-dealloc` of a `__CGDataProvider`, whose body is `DataProvider`.
    unsafe {
        let provider = &mut *(receiver as *mut DataProvider);
        if let Some(release) = provider.release.take() {
            darwin::call_as_darwin!(release(provider.info, provider.data.cast(), provider.size));
        }
        objc::arc::finalize(receiver);
    }
}

unsafe extern "C" fn consumer_dealloc(receiver: objc::object::Id, _sel: objc::sel::Sel) {
    // SAFETY: `-dealloc` of a `__CGDataConsumer`, whose body is `DataConsumer`.
    unsafe {
        let consumer = &mut *(receiver as *mut DataConsumer);
        let sink = std::mem::replace(&mut consumer.sink, std::ptr::null_mut());
        if !sink.is_null() {
            match *Box::from_raw(sink) {
                ConsumerSink::Callbacks {
                    info,
                    release_consumer: Some(release),
                    ..
                } => {
                    darwin::call_as_darwin!(release(info));
                }
                ConsumerSink::Callbacks { .. } => {}
                ConsumerSink::CfData(data) => {
                    if !data.is_null() {
                        corefoundation::api::CFRelease(data);
                    }
                }
                ConsumerSink::File(mut file) => {
                    if let Some(mut f) = file.take() {
                        let _ = f.flush();
                    }
                }
            }
        }
        objc::arc::finalize(receiver);
    }
}

unsafe extern "C" fn color_space_dealloc(receiver: objc::object::Id, _sel: objc::sel::Sel) {
    // SAFETY: `-dealloc` of a `__CGColorSpace`, whose body is `ColorSpace`.
    unsafe {
        let space = &mut *(receiver as *mut ColorSpace);
        let name = std::mem::replace(&mut space.name, std::ptr::null());
        if !name.is_null() {
            corefoundation::api::CFRelease(name);
        }
        objc::arc::finalize(receiver);
    }
}

unsafe extern "C" fn image_dealloc(receiver: objc::object::Id, _sel: objc::sel::Sel) {
    // SAFETY: `-dealloc` of a `__CGImage`, whose body is `Image`.
    unsafe {
        let image = &mut *(receiver as *mut Image);
        for object in [image.provider, image.space] {
            if !object.is_null() {
                corefoundation::api::CFRelease(object);
            }
        }
        image.provider = std::ptr::null();
        image.space = std::ptr::null();
        objc::arc::finalize(receiver);
    }
}

unsafe extern "C" fn image_source_dealloc(receiver: objc::object::Id, _sel: objc::sel::Sel) {
    // SAFETY: `-dealloc` of a `__CGImageSource`, whose body is `ImageSource`.
    unsafe {
        let source = &mut *(receiver as *mut ImageSource);
        for object in [source.data, source.provider] {
            if !object.is_null() {
                corefoundation::api::CFRelease(object);
            }
        }
        source.data = std::ptr::null();
        source.provider = std::ptr::null();
        objc::arc::finalize(receiver);
    }
}

unsafe extern "C" fn image_destination_dealloc(receiver: objc::object::Id, _sel: objc::sel::Sel) {
    // SAFETY: `-dealloc` of a `__CGImageDestination`, whose body is `ImageDestination`.
    unsafe {
        let dest = &mut *(receiver as *mut ImageDestination);
        let state = std::mem::replace(&mut dest.state, std::ptr::null_mut());
        if !state.is_null() {
            let state = Box::from_raw(state);
            if !state.consumer.is_null() {
                corefoundation::api::CFRelease(state.consumer);
            }
        }
        objc::arc::finalize(receiver);
    }
}

fn interned_cfstring(text: &str) -> CFTypeRef {
    corefoundation::base::interned_name(text) as usize as CFTypeRef
}

fn cfstring_to_rust(value: CFTypeRef) -> Option<String> {
    if value.is_null() {
        return None;
    }
    // SAFETY: null checked above; `as_string` checks the CFString class.
    if let Some(string) = unsafe { corefoundation::string::as_string(value) } {
        return String::from_utf8(string.utf8()).ok();
    }
    let ns_string = objc::class::lookup(c"NSString")?;
    // SAFETY: checked to be an `NSString` subclass before sending string selectors.
    if unsafe { corefoundation::base::is_kind_of(value, ns_string) } {
        let bytes = unsafe { foundation::string::bytes(value as objc::object::Id) };
        return Some(String::from_utf8_lossy(&bytes).into_owned());
    }
    None
}

fn file_url_host_path(url: CFTypeRef) -> Option<std::path::PathBuf> {
    // SAFETY: `as_url` checks null and class identity.
    let path = unsafe { corefoundation::url::as_url(url) }?.file_path()?;
    Some(prefix::ns::host_path(&path))
}

fn dict_value(dict: CFTypeRef, key: &str) -> Option<CFTypeRef> {
    if dict.is_null() {
        return None;
    }
    let cf_key = interned_cfstring(key);
    // SAFETY: `CFDictionaryGetValue` validates `dict` before reading it.
    let val = unsafe { corefoundation::api::CFDictionaryGetValue(dict, cf_key) };
    (!val.is_null()).then_some(val)
}

fn dict_f64(dict: CFTypeRef, key: &str) -> Option<f64> {
    let val = dict_value(dict, key)?;
    // SAFETY: `number` checks the object's class.
    unsafe { corefoundation::collections::number(val) }.map(|n| n.as_f64())
}

fn dict_bool(dict: CFTypeRef, key: &str) -> Option<bool> {
    let val = dict_value(dict, key)?;
    // SAFETY: `number` handles both `__NSCFBoolean` and `__NSCFNumber`.
    unsafe { corefoundation::collections::number(val) }.map(|n| n.as_i64() != 0)
}

fn source_bytes<'a>(source: CFTypeRef) -> Option<&'a [u8]> {
    let class = objc::class::lookup(c"__CGImageSource")?;
    // SAFETY: null or an object supplied by the guest; type-checked here.
    if source.is_null() || !unsafe { corefoundation::base::is_kind_of(source, class) } {
        return None;
    }
    // SAFETY: verified above to be a `__CGImageSource`.
    let source = unsafe { &*(source as *const ImageSource) };
    if !source.data.is_null() {
        let length = unsafe { corefoundation::api::CFDataGetLength(source.data) };
        let length = usize::try_from(length).ok()?;
        let bytes = unsafe { corefoundation::api::CFDataGetBytePtr(source.data) };
        if bytes.is_null() {
            return (length == 0).then_some(&[][..]);
        }
        // SAFETY: the retained CFData owns at least `length` readable bytes.
        return Some(unsafe { std::slice::from_raw_parts(bytes, length) });
    }
    if !source.provider.is_null() {
        return provider_bytes(source.provider);
    }
    None
}

fn consumer_of<'a>(consumer: CFTypeRef) -> Option<&'a mut ConsumerSink> {
    let class = objc::class::lookup(c"__CGDataConsumer")?;
    // SAFETY: null or an object supplied by the guest; type-checked here.
    if consumer.is_null() || !unsafe { corefoundation::base::is_kind_of(consumer, class) } {
        return None;
    }
    // SAFETY: verified above to be a `__CGDataConsumer` with a boxed sink.
    unsafe {
        let body = &*(consumer as *const DataConsumer);
        body.sink.as_mut()
    }
}

fn consumer_write_all(consumer: CFTypeRef, mut bytes: &[u8]) -> bool {
    let Some(sink) = consumer_of(consumer) else {
        return false;
    };
    match sink {
        ConsumerSink::CfData(data) => {
            // SAFETY: `*data` was validated and retained in `CGDataConsumerCreateWithCFData`.
            let Some(vec) = (unsafe { corefoundation::collections::data(*data) }) else {
                return false;
            };
            vec.extend_from_slice(bytes);
            true
        }
        ConsumerSink::File(file) => {
            let Some(file) = file.as_mut() else {
                return false;
            };
            file.write_all(bytes).is_ok() && file.flush().is_ok()
        }
        ConsumerSink::Callbacks {
            info, put_bytes, ..
        } => {
            if bytes.is_empty() {
                return true;
            }
            let Some(put) = *put_bytes else {
                return false;
            };
            while !bytes.is_empty() {
                // SAFETY: invokes the caller-supplied `CGDataConsumerPutBytesCallback`.
                let written = unsafe {
                    darwin::call_as_darwin!(put(*info, bytes.as_ptr().cast(), bytes.len()))
                };
                if written == 0 || written > bytes.len() {
                    return false;
                }
                bytes = &bytes[written..];
            }
            true
        }
    }
}

pub unsafe extern "C" fn CGDataConsumerGetTypeID() -> CFTypeID {
    let class = objc::class::lookup(c"__CGDataConsumer").expect("installed during bootstrap");
    corefoundation::base::type_id(class)
}

pub unsafe extern "C" fn CGDataConsumerCreate(
    info: *mut c_void,
    callbacks: *const CGDataConsumerCallbacks,
) -> CFTypeRef {
    if callbacks.is_null() {
        return std::ptr::null();
    }
    // SAFETY: non-null caller-supplied callbacks struct.
    let cb = unsafe { &*callbacks };
    make_consumer(ConsumerSink::Callbacks {
        info,
        put_bytes: cb.put_bytes,
        release_consumer: cb.release_consumer,
    })
}

pub unsafe extern "C" fn CGDataConsumerCreateWithCFData(data: CFTypeRef) -> CFTypeRef {
    // SAFETY: `collections::data` validates that `data` is a CFData.
    if unsafe { corefoundation::collections::data(data) }.is_none() {
        return std::ptr::null();
    }
    // SAFETY: verified above to be a live CFData.
    let retained = unsafe { corefoundation::api::CFRetain(data) };
    make_consumer(ConsumerSink::CfData(retained))
}

pub unsafe extern "C" fn CGDataConsumerCreateWithURL(url: CFTypeRef) -> CFTypeRef {
    let Some(host_path) = file_url_host_path(url) else {
        return std::ptr::null();
    };
    let Ok(file) = std::fs::File::create(host_path) else {
        return std::ptr::null();
    };
    make_consumer(ConsumerSink::File(Some(file)))
}

fn make_consumer(sink: ConsumerSink) -> CFTypeRef {
    let class = objc::class::lookup(c"__CGDataConsumer").expect("installed during bootstrap");
    // SAFETY: `DataConsumer` is the registered class layout.
    let consumer = unsafe { corefoundation::base::allocate::<DataConsumer>(class) };
    // SAFETY: fresh allocation; `sink` is reclaimed in `consumer_dealloc`.
    unsafe {
        (*consumer).sink = Box::into_raw(Box::new(sink));
    }
    consumer as CFTypeRef
}

pub unsafe extern "C" fn CGDataConsumerRetain(consumer: CFTypeRef) -> CFTypeRef {
    if consumer.is_null() {
        return consumer;
    }
    unsafe { corefoundation::api::CFRetain(consumer) }
}

pub unsafe extern "C" fn CGDataConsumerRelease(consumer: CFTypeRef) {
    if !consumer.is_null() {
        unsafe { corefoundation::api::CFRelease(consumer) };
    }
}

pub unsafe extern "C" fn CGImageSourceGetTypeID() -> CFTypeID {
    let class = objc::class::lookup(c"__CGImageSource").expect("installed during bootstrap");
    corefoundation::base::type_id(class)
}

/// Makes an ImageIO source over encoded image data.
pub unsafe extern "C" fn CGImageSourceCreateWithData(
    data: CFTypeRef,
    _options: CFTypeRef,
) -> CFTypeRef {
    // `CFDataGetBytePtr` rejects objects that are not this runtime's CFData.
    // An empty CFData has a non-null sentinel pointer, and is a valid source
    // even though it will not produce an image.
    if unsafe { corefoundation::api::CFDataGetBytePtr(data) }.is_null() {
        return std::ptr::null();
    }
    let class = objc::class::lookup(c"__CGImageSource").expect("installed during bootstrap");
    // SAFETY: `ImageSource` is the registered class layout and `data` was
    // checked above to be a live CFData.
    let source = unsafe { corefoundation::base::allocate::<ImageSource>(class) };
    unsafe {
        (*source).data = corefoundation::api::CFRetain(data);
        (*source).provider = std::ptr::null();
    }
    source as CFTypeRef
}

/// Makes an ImageIO source from a `file:` URL.
pub unsafe extern "C" fn CGImageSourceCreateWithURL(
    url: CFTypeRef,
    options: CFTypeRef,
) -> CFTypeRef {
    let Some(host_path) = file_url_host_path(url) else {
        return std::ptr::null();
    };
    let Ok(bytes) = std::fs::read(host_path) else {
        return std::ptr::null();
    };
    let data = corefoundation::collections::new_data(bytes);
    // SAFETY: `data` is a newly created CFData that `CGImageSourceCreateWithData` retains.
    let source = unsafe { CGImageSourceCreateWithData(data, options) };
    unsafe { corefoundation::api::CFRelease(data) };
    source
}

/// Makes an ImageIO source backed by a `CGDataProvider`.
pub unsafe extern "C" fn CGImageSourceCreateWithDataProvider(
    provider: CFTypeRef,
    _options: CFTypeRef,
) -> CFTypeRef {
    let provider_class =
        objc::class::lookup(c"__CGDataProvider").expect("installed during bootstrap");
    // SAFETY: null or an object supplied by the guest; type-checked here.
    if provider.is_null() || !unsafe { corefoundation::base::is_kind_of(provider, provider_class) }
    {
        return std::ptr::null();
    }
    let class = objc::class::lookup(c"__CGImageSource").expect("installed during bootstrap");
    // SAFETY: `ImageSource` is the registered class layout and `provider` is live.
    let source = unsafe { corefoundation::base::allocate::<ImageSource>(class) };
    unsafe {
        (*source).data = std::ptr::null();
        (*source).provider = corefoundation::api::CFRetain(provider);
    }
    source as CFTypeRef
}

/// `CFArrayRef CGImageSourceCopyTypeIdentifiers(void)`: the formats
/// [`CGImageSourceCreateImageAtIndex`] can decode.
pub unsafe extern "C" fn CGImageSourceCopyTypeIdentifiers() -> CFTypeRef {
    let identifiers: Vec<CFTypeRef> = crate::raster::TYPE_IDENTIFIERS
        .iter()
        .map(|identifier| interned_cfstring(identifier))
        .collect();
    corefoundation::collections::new_array(&identifiers, Policy::from_type_callbacks(), false)
}

/// Number of images/frames in `source`, or 0 for empty or invalid sources.
pub unsafe extern "C" fn CGImageSourceGetCount(source: CFTypeRef) -> usize {
    source_bytes(source).map_or(0, crate::raster::frame_count)
}

/// Unretained UTI `CFStringRef` of `source`'s container format, or null if
/// unrecognized.
pub unsafe extern "C" fn CGImageSourceGetType(source: CFTypeRef) -> CFTypeRef {
    source_bytes(source)
        .and_then(crate::raster::ImageFormat::detect)
        .map_or(std::ptr::null(), |fmt| interned_cfstring(fmt.uti()))
}

/// `CGImageSourceStatus` of the container as a whole.
pub unsafe extern "C" fn CGImageSourceGetStatus(source: CFTypeRef) -> i32 {
    let Some(bytes) = source_bytes(source) else {
        return IMAGE_STATUS_INVALID_DATA;
    };
    if bytes.is_empty() {
        return IMAGE_STATUS_UNEXPECTED_EOF;
    }
    if crate::raster::ImageFormat::detect(bytes).is_none() {
        return IMAGE_STATUS_UNKNOWN_TYPE;
    }
    if crate::raster::frame_count(bytes) > 0 {
        IMAGE_STATUS_COMPLETE
    } else {
        IMAGE_STATUS_INVALID_DATA
    }
}

/// `CGImageSourceStatus` of the image at `index`.
pub unsafe extern "C" fn CGImageSourceGetStatusAtIndex(source: CFTypeRef, index: usize) -> i32 {
    let Some(bytes) = source_bytes(source) else {
        return IMAGE_STATUS_INVALID_DATA;
    };
    if bytes.is_empty() {
        return IMAGE_STATUS_UNEXPECTED_EOF;
    }
    if crate::raster::ImageFormat::detect(bytes).is_none() {
        return IMAGE_STATUS_UNKNOWN_TYPE;
    }
    if crate::raster::inspect_at(bytes, index).is_some() {
        IMAGE_STATUS_COMPLETE
    } else {
        IMAGE_STATUS_INVALID_DATA
    }
}

/// Container-level properties dictionary (`FileSize`), retained.
pub unsafe extern "C" fn CGImageSourceCopyProperties(
    source: CFTypeRef,
    _options: CFTypeRef,
) -> CFTypeRef {
    let Some(bytes) = source_bytes(source) else {
        return std::ptr::null();
    };
    if crate::raster::frame_count(bytes) == 0 {
        return std::ptr::null();
    }
    let file_size = corefoundation::collections::new_number(Number::Integer(bytes.len() as i64));
    let pairs = [(interned_cfstring("FileSize"), file_size)];
    let dict = corefoundation::collections::new_dictionary(
        &pairs,
        Policy::from_type_callbacks(),
        Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: `new_dictionary` retained `file_size`.
    unsafe { corefoundation::api::CFRelease(file_size) };
    dict
}

/// Image-level properties dictionary for the frame at `index`, retained.
pub unsafe extern "C" fn CGImageSourceCopyPropertiesAtIndex(
    source: CFTypeRef,
    index: usize,
    _options: CFTypeRef,
) -> CFTypeRef {
    let Some(bytes) = source_bytes(source) else {
        return std::ptr::null();
    };
    let Some(info) = crate::raster::inspect_at(bytes, index) else {
        return std::ptr::null();
    };

    let mut owned: Vec<CFTypeRef> = Vec::with_capacity(6);
    let mut pairs: Vec<(CFTypeRef, CFTypeRef)> = Vec::with_capacity(10);

    let mut push_num = |key: &str, value: Number| {
        let num = corefoundation::collections::new_number(value);
        owned.push(num);
        pairs.push((interned_cfstring(key), num));
    };

    push_num("PixelWidth", Number::Integer(i64::from(info.width)));
    push_num("PixelHeight", Number::Integer(i64::from(info.height)));
    push_num("Depth", Number::Integer(i64::from(info.depth)));
    push_num("Orientation", Number::Integer(i64::from(info.orientation)));
    if let Some(dx) = info.dpi_x {
        push_num("DPIWidth", Number::Float(dx));
    }
    if let Some(dy) = info.dpi_y {
        push_num("DPIHeight", Number::Float(dy));
    }
    pairs.push((
        interned_cfstring("ColorModel"),
        interned_cfstring(info.color_model.as_str()),
    ));
    pairs.push((
        interned_cfstring("HasAlpha"),
        corefoundation::collections::boolean(info.has_alpha),
    ));
    if info.is_indexed {
        pairs.push((
            interned_cfstring("IsIndexed"),
            corefoundation::collections::boolean(true),
        ));
    }

    let dict = corefoundation::collections::new_dictionary(
        &pairs,
        Policy::from_type_callbacks(),
        Policy::from_type_callbacks(),
        false,
    );
    for num in owned {
        // SAFETY: `new_dictionary` retained each number above.
        unsafe { corefoundation::api::CFRelease(num) };
    }
    dict
}

/// Decodes the image at `index` in a source.
pub unsafe extern "C" fn CGImageSourceCreateImageAtIndex(
    source: CFTypeRef,
    index: usize,
    _options: CFTypeRef,
) -> CFTypeRef {
    let Some(bytes) = source_bytes(source) else {
        return std::ptr::null();
    };
    let has_alpha = crate::raster::inspect_at(bytes, index).is_none_or(|info| info.has_alpha);
    crate::raster::decode_at(bytes, index).map_or(std::ptr::null(), |bitmap| {
        image_from_bitmap_with_alpha(bitmap, has_alpha)
    })
}

/// Creates a thumbnail of the image at `index`, respecting
/// `kCGImageSourceThumbnailMaxPixelSize` and
/// `kCGImageSourceCreateThumbnailWithTransform`.
pub unsafe extern "C" fn CGImageSourceCreateThumbnailAtIndex(
    source: CFTypeRef,
    index: usize,
    options: CFTypeRef,
) -> CFTypeRef {
    let Some(bytes) = source_bytes(source) else {
        return std::ptr::null();
    };
    let info = crate::raster::inspect_at(bytes, index);
    let has_alpha = info.is_none_or(|i| i.has_alpha);
    let Some(mut bitmap) = crate::raster::decode_at(bytes, index) else {
        return std::ptr::null();
    };
    if dict_bool(options, "kCGImageSourceCreateThumbnailWithTransform").unwrap_or(false)
        && let Some(info) = info
    {
        bitmap = crate::raster::apply_orientation(bitmap, info.orientation);
    }
    if let Some(max_size) = dict_f64(options, "kCGImageSourceThumbnailMaxPixelSize")
        && max_size.is_finite()
        && max_size >= 1.0
    {
        let max_px = max_size.floor() as u32;
        let longest = bitmap.width.max(bitmap.height);
        if max_px > 0 && longest > max_px {
            let scale = f64::from(max_px) / f64::from(longest);
            let new_w = ((f64::from(bitmap.width) * scale).round() as u32).clamp(1, max_px);
            let new_h = ((f64::from(bitmap.height) * scale).round() as u32).clamp(1, max_px);
            bitmap = crate::raster::resize_bilinear(&bitmap, new_w, new_h);
        }
    }
    image_from_bitmap_with_alpha(bitmap, has_alpha)
}

pub unsafe extern "C" fn CGImageDestinationGetTypeID() -> CFTypeID {
    let class = objc::class::lookup(c"__CGImageDestination").expect("installed during bootstrap");
    corefoundation::base::type_id(class)
}

/// `CFArrayRef CGImageDestinationCopyTypeIdentifiers(void)`: the formats
/// [`CGImageDestinationFinalize`] can encode.
pub unsafe extern "C" fn CGImageDestinationCopyTypeIdentifiers() -> CFTypeRef {
    let identifiers: Vec<CFTypeRef> = crate::raster::ENCODE_TYPE_IDENTIFIERS
        .iter()
        .map(|identifier| interned_cfstring(identifier))
        .collect();
    corefoundation::collections::new_array(&identifiers, Policy::from_type_callbacks(), false)
}

fn destination_format(kind: CFTypeRef) -> Option<crate::raster::ImageFormat> {
    let uti = cfstring_to_rust(kind)?;
    let fmt = crate::raster::ImageFormat::from_uti(&uti)?;
    fmt.can_encode().then_some(fmt)
}

fn destination_state_mut<'a>(dest: CFTypeRef) -> Option<&'a mut DestinationState> {
    let class = objc::class::lookup(c"__CGImageDestination")?;
    // SAFETY: null or an object supplied by the guest; type-checked here.
    if dest.is_null() || !unsafe { corefoundation::base::is_kind_of(dest, class) } {
        return None;
    }
    // SAFETY: verified above to be a `__CGImageDestination` with a boxed state.
    unsafe {
        let body = &*(dest as *const ImageDestination);
        body.state.as_mut()
    }
}

pub unsafe extern "C" fn CGImageDestinationCreateWithDataConsumer(
    consumer: CFTypeRef,
    kind: CFTypeRef,
    count: usize,
    _options: CFTypeRef,
) -> CFTypeRef {
    if count == 0 || consumer_of(consumer).is_none() {
        return std::ptr::null();
    }
    let Some(format) = destination_format(kind) else {
        return std::ptr::null();
    };
    let class = objc::class::lookup(c"__CGImageDestination").expect("installed during bootstrap");
    // SAFETY: `ImageDestination` is the registered class layout and `consumer` is live.
    let dest = unsafe { corefoundation::base::allocate::<ImageDestination>(class) };
    let state = DestinationState {
        consumer: unsafe { corefoundation::api::CFRetain(consumer) },
        format,
        capacity: count,
        finalized: false,
        default_quality: crate::raster::EncodeOptions::default().quality,
        default_dpi_x: None,
        default_dpi_y: None,
        frames: Vec::with_capacity(count.min(64)),
    };
    // SAFETY: fresh allocation; reclaimed in `image_destination_dealloc`.
    unsafe {
        (*dest).state = Box::into_raw(Box::new(state));
    }
    dest as CFTypeRef
}

pub unsafe extern "C" fn CGImageDestinationCreateWithData(
    data: CFTypeRef,
    kind: CFTypeRef,
    count: usize,
    options: CFTypeRef,
) -> CFTypeRef {
    if count == 0 || destination_format(kind).is_none() {
        return std::ptr::null();
    }
    // SAFETY: `CGDataConsumerCreateWithCFData` validates `data`.
    let consumer = unsafe { CGDataConsumerCreateWithCFData(data) };
    if consumer.is_null() {
        return std::ptr::null();
    }
    let dest = unsafe { CGImageDestinationCreateWithDataConsumer(consumer, kind, count, options) };
    unsafe { CGDataConsumerRelease(consumer) };
    dest
}

pub unsafe extern "C" fn CGImageDestinationCreateWithURL(
    url: CFTypeRef,
    kind: CFTypeRef,
    count: usize,
    options: CFTypeRef,
) -> CFTypeRef {
    // Reject invalid format or count before creating/truncating the file.
    if count == 0 || destination_format(kind).is_none() {
        return std::ptr::null();
    }
    let consumer = unsafe { CGDataConsumerCreateWithURL(url) };
    if consumer.is_null() {
        return std::ptr::null();
    }
    let dest = unsafe { CGImageDestinationCreateWithDataConsumer(consumer, kind, count, options) };
    unsafe { CGDataConsumerRelease(consumer) };
    dest
}

pub unsafe extern "C" fn CGImageDestinationSetProperties(dest: CFTypeRef, properties: CFTypeRef) {
    let Some(state) = destination_state_mut(dest) else {
        return;
    };
    if state.finalized || properties.is_null() {
        return;
    }
    if let Some(q) = dict_f64(properties, "kCGImageDestinationLossyCompressionQuality")
        && q.is_finite()
    {
        state.default_quality = q.clamp(0.0, 1.0);
    }
    if let Some(dx) = dict_f64(properties, "DPIWidth")
        && dx.is_finite()
        && dx > 0.0
    {
        state.default_dpi_x = Some(dx);
    }
    if let Some(dy) = dict_f64(properties, "DPIHeight")
        && dy.is_finite()
        && dy > 0.0
    {
        state.default_dpi_y = Some(dy);
    }
}

pub unsafe extern "C" fn CGImageDestinationAddImage(
    dest: CFTypeRef,
    image: CFTypeRef,
    properties: CFTypeRef,
) {
    let Some(state) = destination_state_mut(dest) else {
        return;
    };
    if state.finalized || state.frames.len() >= state.capacity {
        return;
    }
    let Some((mut bitmap, has_alpha)) = image_rgba_straight(image) else {
        return;
    };
    if let Some(max_size) = dict_f64(properties, "kCGImageDestinationImageMaxPixelSize")
        && max_size.is_finite()
        && max_size >= 1.0
    {
        let max_px = max_size.floor() as u32;
        let longest = bitmap.width.max(bitmap.height);
        if max_px > 0 && longest > max_px {
            let scale = f64::from(max_px) / f64::from(longest);
            let new_w = ((f64::from(bitmap.width) * scale).round() as u32).clamp(1, max_px);
            let new_h = ((f64::from(bitmap.height) * scale).round() as u32).clamp(1, max_px);
            bitmap = crate::raster::resize_bilinear(&bitmap, new_w, new_h);
        }
    }
    let quality = dict_f64(properties, "kCGImageDestinationLossyCompressionQuality")
        .filter(|q| q.is_finite())
        .map_or(state.default_quality, |q| q.clamp(0.0, 1.0));
    let dpi_x = dict_f64(properties, "DPIWidth")
        .filter(|d| d.is_finite() && *d > 0.0)
        .or(state.default_dpi_x);
    let dpi_y = dict_f64(properties, "DPIHeight")
        .filter(|d| d.is_finite() && *d > 0.0)
        .or(state.default_dpi_y);
    state.frames.push(DestinationFrame {
        bitmap,
        options: crate::raster::EncodeOptions {
            quality,
            dpi_x,
            dpi_y,
            has_alpha,
        },
    });
}

pub unsafe extern "C" fn CGImageDestinationAddImageFromSource(
    dest: CFTypeRef,
    source: CFTypeRef,
    index: usize,
    properties: CFTypeRef,
) {
    let Some(state) = destination_state_mut(dest) else {
        return;
    };
    if state.finalized || state.frames.len() >= state.capacity {
        return;
    }
    // SAFETY: `CGImageSourceCreateImageAtIndex` validates `source` and `index`.
    let image = unsafe { CGImageSourceCreateImageAtIndex(source, index, std::ptr::null()) };
    if image.is_null() {
        return;
    }
    unsafe {
        CGImageDestinationAddImage(dest, image, properties);
        CGImageRelease(image);
    }
}

pub unsafe extern "C" fn CGImageDestinationFinalize(dest: CFTypeRef) -> u8 {
    let Some(state) = destination_state_mut(dest) else {
        return 0;
    };
    if state.finalized {
        return 0;
    }
    state.finalized = true;
    let Some(first) = state.frames.first() else {
        return 0;
    };
    let options = first.options;
    let bitmaps: Vec<crate::raster::Bitmap> =
        state.frames.iter().map(|f| f.bitmap.clone()).collect();
    let Some(encoded) = crate::raster::encode(state.format, &bitmaps, &options) else {
        return 0;
    };
    u8::from(consumer_write_all(state.consumer, &encoded))
}

/// The bytes a data provider of this runtime's serves, or `None` for anything
/// else.
pub(crate) fn provider_bytes(provider: CFTypeRef) -> Option<&'static [u8]> {
    let class = objc::class::lookup(c"__CGDataProvider")?;
    // SAFETY: null or an object this runtime allocated; type-checked.
    if !unsafe { corefoundation::base::is_kind_of(provider, class) } {
        return None;
    }
    // SAFETY: a `__CGDataProvider`, whose body is `DataProvider` and whose
    // bytes live as long as it does - which the caller holds a reference for.
    unsafe {
        let provider = &*(provider as *const DataProvider);
        if provider.data.is_null() {
            return (provider.size == 0).then_some(&[][..]);
        }
        Some(std::slice::from_raw_parts(provider.data, provider.size))
    }
}

pub unsafe extern "C" fn CGDataProviderGetTypeID() -> CFTypeID {
    let class = objc::class::lookup(c"__CGDataProvider").expect("installed during bootstrap");
    corefoundation::base::type_id(class)
}

pub unsafe extern "C" fn CGDataProviderCreateWithData(
    info: *mut c_void,
    data: *const c_void,
    size: usize,
    release: ReleaseData,
) -> CFTypeRef {
    let class = objc::class::lookup(c"__CGDataProvider").expect("installed during bootstrap");
    // SAFETY: `DataProvider` is the registered class layout.
    let provider = unsafe { corefoundation::base::allocate::<DataProvider>(class) };
    // SAFETY: a fresh allocation.
    unsafe {
        (*provider).info = info;
        (*provider).data = data.cast();
        (*provider).size = size;
        (*provider).release = release;
    }
    provider as CFTypeRef
}

/// A provider over the bytes of a CFData, which it retains until it goes.
pub unsafe extern "C" fn CGDataProviderCreateWithCFData(data: CFTypeRef) -> CFTypeRef {
    if data.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a CFData supplied by the guest.
    let Ok(size) = usize::try_from(unsafe { corefoundation::api::CFDataGetLength(data) }) else {
        return std::ptr::null();
    };
    // SAFETY: as above; the bytes live as long as the CFData, retained here.
    unsafe {
        let bytes = corefoundation::api::CFDataGetBytePtr(data);
        let data = corefoundation::api::CFRetain(data);
        CGDataProviderCreateWithData(
            data as *mut c_void,
            bytes.cast(),
            size,
            Some(release_cf_data),
        )
    }
}

pub unsafe extern "C" fn CGDataProviderCreateWithURL(url: CFTypeRef) -> CFTypeRef {
    let Some(host_path) = file_url_host_path(url) else {
        return std::ptr::null();
    };
    let Ok(bytes) = std::fs::read(host_path) else {
        return std::ptr::null();
    };
    let data = corefoundation::collections::new_data(bytes);
    // SAFETY: `CGDataProviderCreateWithCFData` retains `data`.
    let provider = unsafe { CGDataProviderCreateWithCFData(data) };
    unsafe { corefoundation::api::CFRelease(data) };
    provider
}

pub unsafe extern "C" fn CGDataProviderCopyData(provider: CFTypeRef) -> CFTypeRef {
    provider_bytes(provider).map_or(std::ptr::null(), |bytes| {
        corefoundation::collections::new_data(bytes.to_vec())
    })
}

pub unsafe extern "C" fn CGDataProviderRetain(provider: CFTypeRef) -> CFTypeRef {
    if provider.is_null() {
        return provider;
    }
    unsafe { corefoundation::api::CFRetain(provider) }
}

/// The `release` of a provider over a CFData: the CFData is its `info`.
unsafe extern "C" fn release_cf_data(info: *mut c_void, _data: *const c_void, _size: usize) {
    // SAFETY: the CFData `CGDataProviderCreateWithCFData` retained.
    unsafe { corefoundation::api::CFRelease(info as CFTypeRef) };
}

pub unsafe extern "C" fn CGDataProviderRelease(provider: CFTypeRef) {
    if !provider.is_null() {
        unsafe { corefoundation::api::CFRelease(provider) };
    }
}

fn is_image(image: CFTypeRef) -> bool {
    let class = objc::class::lookup(c"__CGImage").expect("installed during bootstrap");
    // SAFETY: null or an object a guest received from this runtime.
    !image.is_null() && unsafe { corefoundation::base::is_kind_of(image, class) }
}

fn image_of<'a>(image: CFTypeRef) -> Option<&'a Image> {
    // SAFETY: checked to be a `__CGImage`, whose body is `Image`.
    is_image(image).then(|| unsafe { &*(image as *const Image) })
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn CGImageCreate(
    width: usize,
    height: usize,
    bits_per_component: usize,
    bits_per_pixel: usize,
    bytes_per_row: usize,
    space: CFTypeRef,
    bitmap_info: u32,
    provider: CFTypeRef,
    _decode: *const f64,
    _should_interpolate: u8,
    _intent: i32,
) -> CFTypeRef {
    let class = objc::class::lookup(c"__CGDataProvider").expect("installed during bootstrap");
    // SAFETY: null or an object a guest received from this runtime.
    if provider.is_null() || !unsafe { corefoundation::base::is_kind_of(provider, class) } {
        return std::ptr::null();
    }
    if width == 0 || height == 0 || bits_per_pixel == 0 {
        return std::ptr::null();
    }
    let class = objc::class::lookup(c"__CGImage").expect("installed during bootstrap");
    // SAFETY: `Image` is the registered class layout.
    let image = unsafe { corefoundation::base::allocate::<Image>(class) };
    // SAFETY: a fresh allocation; both retained objects are live.
    unsafe {
        *image = Image {
            isa: (*image).isa,
            width,
            height,
            bits_per_component,
            bits_per_pixel,
            bytes_per_row,
            bitmap_info,
            provider: corefoundation::api::CFRetain(provider),
            space: if space.is_null() {
                space
            } else {
                corefoundation::api::CFRetain(space)
            },
            is_mask: false,
            decode: [0.0, 1.0],
        };
    }
    image as CFTypeRef
}

/// A `CGImage` that owns `pixels`, laid out as the arguments say.
pub(crate) fn image_from_pixels(
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    bytes_per_row: usize,
    bitmap_info: u32,
) -> CFTypeRef {
    unsafe extern "C" fn release(info: *mut c_void, _data: *const c_void, _size: usize) {
        // SAFETY: the box `image_from_pixels` leaked into `info`.
        drop(unsafe { Box::from_raw(info as *mut Vec<u8>) });
    }
    let pixels = Box::new(pixels);
    let (data, size) = (pixels.as_ptr(), pixels.len());
    // SAFETY: the provider owns the box until its release callback frees it,
    // and the vector's buffer does not move while boxed.
    unsafe {
        let provider = CGDataProviderCreateWithData(
            Box::into_raw(pixels).cast(),
            data.cast(),
            size,
            Some(release),
        );
        let space = CGColorSpaceCreateDeviceRGB();
        let image = CGImageCreate(
            width,
            height,
            8,
            32,
            bytes_per_row,
            space,
            bitmap_info,
            provider,
            std::ptr::null(),
            0,
            0,
        );
        CGColorSpaceRelease(space);
        CGDataProviderRelease(provider);
        image
    }
}

/// A `CGImage` over a decoded bitmap, which it takes ownership of.
///
/// Unpremultiplied RGBA with alpha last, big-endian component order - the
/// layout [`crate::raster::Bitmap`] already is, so nothing is converted.
pub(crate) fn image_from_bitmap(bitmap: crate::raster::Bitmap) -> CFTypeRef {
    image_from_bitmap_with_alpha(bitmap, true)
}

/// Like [`image_from_bitmap`], tagging the `CGImage` as opaque
/// (`kCGImageAlphaNoneSkipLast`) when `has_alpha` is `false`.
pub(crate) fn image_from_bitmap_with_alpha(
    bitmap: crate::raster::Bitmap,
    has_alpha: bool,
) -> CFTypeRef {
    unsafe extern "C" fn release(info: *mut c_void, _data: *const c_void, _size: usize) {
        // SAFETY: the box `image_from_bitmap_with_alpha` leaked into `info`.
        drop(unsafe { Box::from_raw(info as *mut Vec<u8>) });
    }
    const ALPHA_LAST: u32 = 3;
    const ALPHA_NONE_SKIP_LAST: u32 = 5;
    let (width, height) = (bitmap.width as usize, bitmap.height as usize);
    let pixels = Box::new(bitmap.pixels);
    let (data, size) = (pixels.as_ptr(), pixels.len());
    let bitmap_info = if has_alpha {
        ALPHA_LAST
    } else {
        ALPHA_NONE_SKIP_LAST
    };
    // SAFETY: the provider owns the box until its release callback frees it,
    // and the vector's buffer does not move while boxed.
    unsafe {
        let provider = CGDataProviderCreateWithData(
            Box::into_raw(pixels).cast(),
            data.cast(),
            size,
            Some(release),
        );
        let space = CGColorSpaceCreateDeviceRGB();
        let image = CGImageCreate(
            width,
            height,
            8,
            32,
            width * 4,
            space,
            bitmap_info,
            provider,
            std::ptr::null(),
            0,
            0,
        );
        CGColorSpaceRelease(space);
        CGDataProviderRelease(provider);
        image
    }
}

/// The pixels stay shared with the original: only the color space differs,
/// and nothing here color-manages.
pub unsafe extern "C" fn CGImageCreateCopyWithColorSpace(
    image: CFTypeRef,
    space: CFTypeRef,
) -> CFTypeRef {
    let Some(original) = image_of(image) else {
        return std::ptr::null();
    };
    unsafe {
        CGImageCreate(
            original.width,
            original.height,
            original.bits_per_component,
            original.bits_per_pixel,
            original.bytes_per_row,
            space,
            original.bitmap_info,
            original.provider,
            std::ptr::null(),
            0,
            0,
        )
    }
}

pub unsafe extern "C" fn CGImageRetain(image: CFTypeRef) -> CFTypeRef {
    if image.is_null() {
        return image;
    }
    unsafe { corefoundation::api::CFRetain(image) }
}

pub unsafe extern "C" fn CGImageRelease(image: CFTypeRef) {
    if !image.is_null() {
        unsafe { corefoundation::api::CFRelease(image) };
    }
}

pub unsafe extern "C" fn CGImageGetWidth(image: CFTypeRef) -> usize {
    image_of(image).map_or(0, |image| image.width)
}

pub unsafe extern "C" fn CGImageGetHeight(image: CFTypeRef) -> usize {
    image_of(image).map_or(0, |image| image.height)
}

pub unsafe extern "C" fn CGImageGetBitsPerComponent(image: CFTypeRef) -> usize {
    image_of(image).map_or(0, |image| image.bits_per_component)
}

pub unsafe extern "C" fn CGImageGetAlphaInfo(image: CFTypeRef) -> u32 {
    image_of(image).map_or(0, |image| image.bitmap_info & ALPHA_INFO_MASK)
}

pub unsafe extern "C" fn CGImageGetColorSpace(image: CFTypeRef) -> CFTypeRef {
    image_of(image).map_or(std::ptr::null(), |image| image.space)
}

const ALPHA_INFO_MASK: u32 = 0x1f;
/// `kCGImageAlphaOnly`.
const ALPHA_ONLY: u32 = 7;
const BYTE_ORDER_MASK: u32 = 0x7000;
const BYTE_ORDER_32_LITTLE: u32 = 0x2000;

/// How much of each pixel an image lets through when it is used as a mask, top
/// row first: an image mask's inverted samples, an image's alpha, or an opaque
/// image's luminance.
pub(crate) fn image_coverage(image: CFTypeRef) -> Option<(usize, usize, Vec<u8>)> {
    let is_mask = image_of(image)?.is_mask;
    let [low, high] = image_of(image)?.decode;
    let has_alpha = matches!(
        image_of(image)?.bitmap_info & ALPHA_INFO_MASK,
        1..=4 | ALPHA_ONLY
    );
    let (width, height, bgra) = image_bgra(image)?;
    let coverage = bgra
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| match (is_mask, has_alpha) {
            (true, _) => {
                let decoded = low + f64::from(p[2]) / 255.0 * (high - low);
                ((1.0 - decoded).clamp(0.0, 1.0) * 255.0).round() as u8
            }
            (false, true) => p[3],
            (false, false) => {
                ((u32::from(p[2]) * 299 + u32::from(p[1]) * 587 + u32::from(p[0]) * 114) / 1000)
                    as u8
            }
        })
        .collect();
    Some((width, height, coverage))
}

/// Whether an image is an image mask, which paints the fill colour where its
/// samples allow rather than drawing pixels of its own.
pub(crate) fn is_image_mask(image: CFTypeRef) -> bool {
    image_of(image).is_some_and(|image| image.is_mask)
}

/// `CGImageRef CGImageMaskCreate(size_t width, size_t height, size_t bpc,
/// size_t bpp, size_t bytesPerRow, CGDataProviderRef, const CGFloat *decode,
/// bool shouldInterpolate)`
///
/// Eight-bit masks only; a one-bit mask is refused rather than read wrongly.
pub unsafe extern "C" fn CGImageMaskCreate(
    width: usize,
    height: usize,
    bits_per_component: usize,
    bits_per_pixel: usize,
    bytes_per_row: usize,
    provider: CFTypeRef,
    decode: *const f64,
    interpolate: u8,
) -> CFTypeRef {
    if bits_per_component != 8 || bits_per_pixel != 8 {
        return std::ptr::null();
    }
    // SAFETY: the caller's provider; a gray image of the same samples.
    let image = unsafe {
        let space = CGColorSpaceCreateDeviceGray();
        let image = CGImageCreate(
            width,
            height,
            8,
            8,
            bytes_per_row,
            space,
            0,
            provider,
            decode,
            interpolate,
            0,
        );
        CGColorSpaceRelease(space);
        image
    };
    if !image.is_null() {
        // SAFETY: an `Image` this call just made; `decode` is one pair for the
        // one component.
        unsafe {
            (*(image as *mut Image)).is_mask = true;
            if !decode.is_null() {
                (*(image as *mut Image)).decode = [*decode, *decode.add(1)];
            }
        }
    }
    image
}

/// `CGImageRef CGImageCreateWithImageInRect(CGImageRef, CGRect)`: the pixels
/// under the rectangle, which is in pixels from the top left and is cut to
/// the image.
pub unsafe extern "C" fn CGImageCreateWithImageInRect(
    image: CFTypeRef,
    rect: foundation::geometry::NSRect,
) -> CFTypeRef {
    let Some((width, height, bgra)) = image_bgra(image) else {
        return std::ptr::null();
    };
    let left = rect.origin.x.floor().max(0.0) as usize;
    let top = rect.origin.y.floor().max(0.0) as usize;
    let right = ((rect.origin.x + rect.size.width).ceil().max(0.0) as usize).min(width);
    let bottom = ((rect.origin.y + rect.size.height).ceil().max(0.0) as usize).min(height);
    if left >= right || top >= bottom {
        return std::ptr::null();
    }
    let (w, h) = (right - left, bottom - top);
    let mut pixels = Vec::with_capacity(w * h * 4);
    for row in top..bottom {
        pixels.extend_from_slice(&bgra[(row * width + left) * 4..(row * width + right) * 4]);
    }
    let mask = image_of(image).filter(|i| i.is_mask).map(|i| i.decode);
    let image = image_from_pixels(pixels, w, h, w * 4, PREMULTIPLIED_BGRA);
    if let Some(decode) = mask
        && !image.is_null()
    {
        // SAFETY: a fresh image of this module's.
        unsafe {
            (*(image as *mut Image)).is_mask = true;
            (*(image as *mut Image)).decode = decode;
        }
    }
    image
}

/// `kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little`, the layout
/// [`image_bgra`] answers in.
pub(crate) const PREMULTIPLIED_BGRA: u32 = 2 | BYTE_ORDER_32_LITTLE;

/// `CGImageRef CGImageCreateWithPNGDataProvider(CGDataProviderRef, const
/// CGFloat *decode, bool, CGColorRenderingIntent)`
pub unsafe extern "C" fn CGImageCreateWithPNGDataProvider(
    provider: CFTypeRef,
    _decode: *const f64,
    _interpolate: u8,
    _intent: i32,
) -> CFTypeRef {
    provider_bytes(provider)
        .and_then(crate::raster::decode)
        .map_or(std::ptr::null(), image_from_bitmap)
}

/// A `CGImage`'s pixels as unpremultiplied R, G, B, A rows, top row first,
/// along with whether the image carries an alpha channel.
///
/// Reads directly from the image's data provider so unpremultiplied images
/// round-trip through lossless encoders without premultiply rounding loss.
pub(crate) fn image_rgba_straight(image: CFTypeRef) -> Option<(crate::raster::Bitmap, bool)> {
    let image = image_of(image)?;
    // SAFETY: a `__CGImage` holds a retained `__CGDataProvider`.
    let provider = unsafe { &*(image.provider as *const DataProvider) };
    if image.bits_per_component != 8 || provider.data.is_null() {
        return None;
    }
    let width = u32::try_from(image.width).ok()?;
    let height = u32::try_from(image.height).ok()?;
    let channels = match image.bits_per_pixel {
        32 => 4,
        24 => 3,
        8 => 1,
        _ => return None,
    };
    let stride = image.bytes_per_row.max(image.width * channels);
    let needed = stride
        .checked_mul(image.height - 1)?
        .checked_add(image.width * channels)?;
    if provider.size < needed {
        return None;
    }
    // SAFETY: checked above that `provider.data` covers `needed` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(provider.data, needed) };
    let alpha_info = image.bitmap_info & ALPHA_INFO_MASK;
    let little = image.bitmap_info & BYTE_ORDER_MASK == BYTE_ORDER_32_LITTLE;
    let alpha_first = matches!(alpha_info, 2 | 4 | 6);
    let has_alpha = matches!(alpha_info, 1..=4) || (channels == 1 && alpha_info == ALPHA_ONLY);
    let premultiplied = matches!(alpha_info, 1 | 2);

    let mut out = crate::raster::Bitmap::new(width, height);
    for row in 0..image.height {
        let from = &bytes[row * stride..row * stride + image.width * channels];
        let to = &mut out.pixels[row * image.width * 4..(row + 1) * image.width * 4];
        for (source, target) in from
            .chunks_exact(channels)
            .zip(to.as_chunks_mut::<4>().0.iter_mut())
        {
            let mut ordered = [0u8; 4];
            ordered[..channels].copy_from_slice(source);
            if little && channels == 4 {
                ordered.reverse();
            }
            let (mut a, mut r, mut g, mut b) = match (channels, alpha_first) {
                (4, true) => (ordered[0], ordered[1], ordered[2], ordered[3]),
                (4, false) => (ordered[3], ordered[0], ordered[1], ordered[2]),
                (1, _) if alpha_info == ALPHA_ONLY => (ordered[0], 0, 0, 0),
                (1, _) => (255, ordered[0], ordered[0], ordered[0]),
                _ => (255, ordered[0], ordered[1], ordered[2]),
            };
            if !has_alpha {
                a = 255;
            } else if premultiplied {
                if a == 0 {
                    r = 0;
                    g = 0;
                    b = 0;
                } else if a < 255 {
                    let unpremul = |c: u8| {
                        ((u16::from(c) * 255 + u16::from(a) / 2) / u16::from(a)).min(255) as u8
                    };
                    r = unpremul(r);
                    g = unpremul(g);
                    b = unpremul(b);
                }
            }
            target.copy_from_slice(&[r, g, b, a]);
        }
    }
    Some((out, has_alpha))
}

/// A `CGImage`'s pixels as premultiplied B, G, R, A rows, top row first -
/// the layout [`crate::backing`] composites in.
///
/// `None` for a pixel layout this does not decode, which is anything but
/// eight bits per component in three or four components.
pub(crate) fn image_bgra(image: CFTypeRef) -> Option<(usize, usize, Vec<u8>)> {
    let image = image_of(image)?;
    // SAFETY: a `__CGImage` holds a retained `__CGDataProvider`.
    let provider = unsafe { &*(image.provider as *const DataProvider) };
    if image.bits_per_component != 8 || provider.data.is_null() {
        return None;
    }
    let channels = match image.bits_per_pixel {
        32 => 4,
        24 => 3,
        8 => 1,
        _ => return None,
    };
    let stride = image.bytes_per_row.max(image.width * channels);
    let needed = stride
        .checked_mul(image.height - 1)?
        .checked_add(image.width * channels)?;
    if provider.size < needed {
        return None;
    }
    // SAFETY: the provider was created over `size` readable bytes, which the
    // check above shows cover every row.
    let bytes = unsafe { std::slice::from_raw_parts(provider.data, needed) };
    let alpha = image.bitmap_info & ALPHA_INFO_MASK;
    let little = image.bitmap_info & BYTE_ORDER_MASK == BYTE_ORDER_32_LITTLE;
    // `First` alphas (and `NoneSkipFirst`) lead the component order; the
    // component order is reversed in memory for a little-endian 32-bit image.
    let alpha_first = matches!(alpha, 2 | 4 | 6);
    let has_alpha = matches!(alpha, 1..=4);
    let premultiplied = matches!(alpha, 1 | 2);
    let mut out = vec![0u8; image.width * image.height * 4];
    for row in 0..image.height {
        let from = &bytes[row * stride..row * stride + image.width * channels];
        let to = &mut out[row * image.width * 4..(row + 1) * image.width * 4];
        for (source, target) in from
            .chunks_exact(channels)
            .zip(to.as_chunks_mut::<4>().0.iter_mut())
        {
            let mut ordered = [0u8; 4];
            ordered[..channels].copy_from_slice(source);
            if little && channels == 4 {
                ordered.reverse();
            }
            let (a, r, g, b) = match (channels, alpha_first) {
                (4, true) => (ordered[0], ordered[1], ordered[2], ordered[3]),
                (4, false) => (ordered[3], ordered[0], ordered[1], ordered[2]),
                // `kCGImageAlphaOnly`: coverage and no colour.
                (1, _) if alpha == ALPHA_ONLY => (ordered[0], 0, 0, 0),
                // Gray, or an image mask read as one.
                (1, _) => (255, ordered[0], ordered[0], ordered[0]),
                _ => (255, ordered[0], ordered[1], ordered[2]),
            };
            let a = if has_alpha || (channels == 1 && alpha == ALPHA_ONLY) {
                a
            } else {
                255
            };
            let scale = |c: u8| match premultiplied || a == 255 {
                true => c.min(a),
                false => ((u16::from(c) * u16::from(a) + 127) / 255) as u8,
            };
            target.copy_from_slice(&[scale(b), scale(g), scale(r), a]);
        }
    }
    Some((image.width, image.height, out))
}

pub unsafe extern "C" fn CGColorSpaceCreateWithName(name: CFTypeRef) -> CFTypeRef {
    let gray = !name.is_null() && {
        // SAFETY: a string, as the parameter is declared.
        let text = unsafe { foundation::string::bytes(name as _) };
        text.windows(4).any(|w| w == b"Gray")
    };
    make_space(name, if gray { 1 } else { 3 })
}

fn make_space(name: CFTypeRef, components: usize) -> CFTypeRef {
    let class = objc::class::lookup(c"__CGColorSpace").expect("installed during bootstrap");
    // SAFETY: `ColorSpace` is the registered class layout.
    let space = unsafe { corefoundation::base::allocate::<ColorSpace>(class) };
    // SAFETY: a fresh allocation, and null or the caller's string.
    unsafe {
        (*space).name = match name.is_null() {
            true => name,
            false => corefoundation::api::CFRetain(name),
        };
        (*space).components = components;
    }
    space as CFTypeRef
}

pub unsafe extern "C" fn CGColorSpaceCreateDeviceGray() -> CFTypeRef {
    make_space(std::ptr::null(), 1)
}

/// `CGColorSpaceCreateWithPlatformColorSpace(const void *profile)`: a
/// ColorSync profile, which is RGB for every display.
pub unsafe extern "C" fn CGColorSpaceCreateWithPlatformColorSpace(
    _profile: *const c_void,
) -> CFTypeRef {
    make_space(std::ptr::null(), 3)
}

/// `CGColorSpaceCreatePattern(CGColorSpaceRef base)`: a space whose colours
/// are patterns. The base, for an uncoloured pattern, is not kept: every
/// colour here is RGB.
pub unsafe extern "C" fn CGColorSpaceCreatePattern(_base: CFTypeRef) -> CFTypeRef {
    make_space(std::ptr::null(), 0)
}

pub unsafe extern "C" fn CGColorSpaceGetNumberOfComponents(space: CFTypeRef) -> usize {
    color_space_of(space).map_or(0, |space| space.components)
}

/// The components of a space, or `None` for something that is not one.
pub(crate) fn space_components(space: CFTypeRef) -> Option<usize> {
    color_space_of(space).map(|space| space.components)
}

fn color_space_of<'a>(space: CFTypeRef) -> Option<&'a ColorSpace> {
    let class = objc::class::lookup(c"__CGColorSpace").expect("installed during bootstrap");
    // SAFETY: null or an object a guest received from this runtime.
    let is_space = !space.is_null() && unsafe { corefoundation::base::is_kind_of(space, class) };
    // SAFETY: checked to be a `__CGColorSpace`, whose body is `ColorSpace`.
    is_space.then(|| unsafe { &*(space as *const ColorSpace) })
}

/// `CFStringRef CGColorSpaceGetName(CGColorSpaceRef)`, not retained.
pub unsafe extern "C" fn CGColorSpaceGetName(space: CFTypeRef) -> CFTypeRef {
    color_space_of(space).map_or(std::ptr::null(), |space| space.name)
}

/// `CFStringRef CGColorSpaceCopyName(CGColorSpaceRef)`, retained.
pub unsafe extern "C" fn CGColorSpaceCopyName(space: CFTypeRef) -> CFTypeRef {
    // SAFETY: as `CGColorSpaceGetName`.
    let name = unsafe { CGColorSpaceGetName(space) };
    match name.is_null() {
        true => name,
        // SAFETY: a live string the space holds.
        false => unsafe { corefoundation::api::CFRetain(name) },
    }
}

/// `CFPropertyListRef CGColorSpaceCopyPropertyList(CGColorSpaceRef)`: a named
/// space is represented by its name. One made without a name - the device
/// space - has no representation to give, and gets NULL.
pub unsafe extern "C" fn CGColorSpaceCopyPropertyList(space: CFTypeRef) -> CFTypeRef {
    // SAFETY: as `CGColorSpaceCopyName`.
    unsafe { CGColorSpaceCopyName(space) }
}

pub unsafe extern "C" fn CGColorSpaceCreateDeviceRGB() -> CFTypeRef {
    make_space(std::ptr::null(), 3)
}

pub unsafe extern "C" fn CGColorSpaceRelease(space: CFTypeRef) {
    if !space.is_null() {
        unsafe { corefoundation::api::CFRelease(space) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_source_decodes_its_first_image() {
        crate::bootstrap();
        // A one-pixel, 24-bit BMP. Its stored BGR pixel is red and the row is
        // padded to four bytes.
        let mut bmp = [0u8; 58];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&58u32.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1u32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1u32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..58].copy_from_slice(&[0, 0, 255, 0]);
        // SAFETY: every object remains live until its matching release.
        unsafe {
            let data = corefoundation::api::CFDataCreate(
                std::ptr::null(),
                bmp.as_ptr(),
                bmp.len() as isize,
            );
            let source = CGImageSourceCreateWithData(data, std::ptr::null());
            corefoundation::api::CFRelease(data);
            assert!(!source.is_null());
            assert!(CGImageSourceCreateImageAtIndex(source, 1, std::ptr::null()).is_null());
            let image = CGImageSourceCreateImageAtIndex(source, 0, std::ptr::null());
            assert_eq!((CGImageGetWidth(image), CGImageGetHeight(image)), (1, 1));
            assert!(!CGImageGetColorSpace(image).is_null());
            CGImageRelease(image);
            corefoundation::api::CFRelease(source);
        }
    }

    #[test]
    fn a_provider_over_cfdata_serves_its_bytes_and_holds_them_until_it_goes() {
        crate::bootstrap();
        let bytes = [1u8, 2, 3, 4];
        // SAFETY: every object remains live until its matching release.
        unsafe {
            assert!(CGDataProviderCreateWithCFData(std::ptr::null()).is_null());
            let data = corefoundation::api::CFDataCreate(std::ptr::null(), bytes.as_ptr(), 4);
            let before = corefoundation::api::CFGetRetainCount(data);
            let provider = CGDataProviderCreateWithCFData(data);
            assert_eq!(corefoundation::api::CFGetRetainCount(data), before + 1);
            assert_eq!(provider_bytes(provider), Some(&bytes[..]));
            CGDataProviderRelease(provider);
            assert_eq!(corefoundation::api::CFGetRetainCount(data), before);
            corefoundation::api::CFRelease(data);
        }
    }

    #[test]
    fn image_over_little_endian_premultiplied_first_reads_as_bgra() {
        crate::bootstrap();
        static RELEASED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "C" fn release(_info: *mut c_void, _data: *const c_void, size: usize) {
            RELEASED.store(size, std::sync::atomic::Ordering::SeqCst);
        }
        // 0xAARRGGBB in host (little) order: two pixels, opaque red and
        // half-transparent green.
        let pixels: [u32; 2] = [0xffff_0000, 0x8000_8000];
        // SAFETY: the provider is released before `pixels` goes out of scope.
        unsafe {
            let provider = CGDataProviderCreateWithData(
                std::ptr::null_mut(),
                pixels.as_ptr().cast(),
                8,
                Some(release),
            );
            let image = CGImageCreate(
                2,
                1,
                8,
                32,
                8,
                std::ptr::null(),
                0x2002,
                provider,
                std::ptr::null(),
                0,
                0,
            );
            CGDataProviderRelease(provider);
            assert_eq!(CGImageGetWidth(image), 2);
            let copy = CGImageCreateCopyWithColorSpace(image, std::ptr::null());
            CGImageRelease(image);
            let (width, height, bgra) = image_bgra(copy).expect("decodable");
            assert_eq!((width, height), (2, 1));
            assert_eq!(bgra, [0, 0, 0xff, 0xff, 0, 0x80, 0, 0x80]);
            assert_eq!(RELEASED.load(std::sync::atomic::Ordering::SeqCst), 0);
            CGImageRelease(copy);
            assert_eq!(RELEASED.load(std::sync::atomic::Ordering::SeqCst), 8);
        }
    }

    fn test_rgba_image(width: u32, height: u32, has_alpha: bool) -> CFTypeRef {
        let mut bitmap = crate::raster::Bitmap::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let i = (y as usize * width as usize + x as usize) * 4;
                bitmap.pixels[i] = ((x * 23 + 30) & 0xff) as u8;
                bitmap.pixels[i + 1] = ((y * 31 + 60) & 0xff) as u8;
                bitmap.pixels[i + 2] = (((x + y) * 17 + 90) & 0xff) as u8;
                bitmap.pixels[i + 3] = if has_alpha {
                    ((x * 29 + y * 13 + 64) & 0xff) as u8
                } else {
                    0xff
                };
            }
        }
        image_from_bitmap_with_alpha(bitmap, has_alpha)
    }

    unsafe fn cf_array_strings(array: CFTypeRef) -> Vec<String> {
        let count = unsafe { corefoundation::api::CFArrayGetCount(array) } as usize;
        (0..count)
            .filter_map(|i| {
                let item =
                    unsafe { corefoundation::api::CFArrayGetValueAtIndex(array, i as isize) };
                cfstring_to_rust(item)
            })
            .collect()
    }

    #[test]
    fn image_source_and_destination_report_type_ids_and_utis() {
        crate::bootstrap();
        unsafe {
            let src_types = CGImageSourceCopyTypeIdentifiers();
            let src_list = cf_array_strings(src_types);
            for uti in [
                "public.png",
                "public.jpeg",
                "public.tiff",
                "com.microsoft.bmp",
                "com.compuserve.gif",
                "org.webmproject.webp",
                "com.apple.icns",
            ] {
                assert!(
                    src_list.iter().any(|u| u == uti),
                    "missing source UTI {uti}"
                );
            }
            corefoundation::api::CFRelease(src_types);

            let dst_types = CGImageDestinationCopyTypeIdentifiers();
            let dst_list = cf_array_strings(dst_types);
            for uti in [
                "public.png",
                "public.jpeg",
                "public.tiff",
                "com.microsoft.bmp",
                "com.compuserve.gif",
                "org.webmproject.webp",
            ] {
                assert!(dst_list.iter().any(|u| u == uti), "missing dest UTI {uti}");
            }
            corefoundation::api::CFRelease(dst_types);

            let data = corefoundation::api::CFDataCreateMutable(std::ptr::null(), 0);
            let consumer = CGDataConsumerCreateWithCFData(data);
            let provider = CGDataProviderCreateWithCFData(data);
            let source = CGImageSourceCreateWithData(data, std::ptr::null());
            let dest = CGImageDestinationCreateWithData(
                data,
                interned_cfstring("public.png"),
                1,
                std::ptr::null(),
            );
            assert_eq!(
                corefoundation::api::CFGetTypeID(consumer),
                CGDataConsumerGetTypeID()
            );
            assert_eq!(
                corefoundation::api::CFGetTypeID(provider),
                CGDataProviderGetTypeID()
            );
            assert_eq!(
                corefoundation::api::CFGetTypeID(source),
                CGImageSourceGetTypeID()
            );
            assert_eq!(
                corefoundation::api::CFGetTypeID(dest),
                CGImageDestinationGetTypeID()
            );
            corefoundation::api::CFRelease(dest);
            corefoundation::api::CFRelease(source);
            CGDataProviderRelease(provider);
            CGDataConsumerRelease(consumer);
            corefoundation::api::CFRelease(data);
        }
    }

    #[test]
    fn image_destination_and_source_round_trip_png_jpeg_tiff_bmp_gif_webp_via_data() {
        crate::bootstrap();
        let formats = [
            ("public.png", true, true),
            ("public.jpeg", false, false),
            ("public.tiff", true, true),
            ("com.microsoft.bmp", true, true),
            ("com.compuserve.gif", false, false),
            ("org.webmproject.webp", true, true),
        ];

        unsafe {
            for (uti, with_alpha, lossless_exact) in formats {
                let image = test_rgba_image(12, 8, with_alpha);
                let (expected_bitmap, _) = image_rgba_straight(image).expect("extract source");
                let out = corefoundation::api::CFDataCreateMutable(std::ptr::null(), 0);
                let dest = CGImageDestinationCreateWithData(
                    out,
                    interned_cfstring(uti),
                    1,
                    std::ptr::null(),
                );
                assert!(!dest.is_null(), "destination for {uti}");

                let dpi = corefoundation::collections::new_number(Number::Float(144.0));
                let quality = corefoundation::collections::new_number(Number::Float(0.92));
                let props = corefoundation::collections::new_dictionary(
                    &[
                        (interned_cfstring("DPIWidth"), dpi),
                        (interned_cfstring("DPIHeight"), dpi),
                        (
                            interned_cfstring("kCGImageDestinationLossyCompressionQuality"),
                            quality,
                        ),
                    ],
                    Policy::from_type_callbacks(),
                    Policy::from_type_callbacks(),
                    false,
                );
                CGImageDestinationAddImage(dest, image, props);
                assert_eq!(CGImageDestinationFinalize(dest), 1, "finalize {uti}");
                corefoundation::api::CFRelease(props);
                corefoundation::api::CFRelease(quality);
                corefoundation::api::CFRelease(dpi);
                corefoundation::api::CFRelease(dest);

                let encoded_len = corefoundation::api::CFDataGetLength(out);
                assert!(encoded_len > 0, "{uti} produced empty bytes");

                let source = CGImageSourceCreateWithData(out, std::ptr::null());
                assert!(!source.is_null(), "source for {uti}");
                assert_eq!(CGImageSourceGetCount(source), 1, "count for {uti}");
                assert_eq!(
                    cfstring_to_rust(CGImageSourceGetType(source)).as_deref(),
                    Some(uti),
                    "type for {uti}"
                );
                assert_eq!(CGImageSourceGetStatus(source), IMAGE_STATUS_COMPLETE);
                assert_eq!(
                    CGImageSourceGetStatusAtIndex(source, 0),
                    IMAGE_STATUS_COMPLETE
                );

                let top_props = CGImageSourceCopyProperties(source, std::ptr::null());
                assert_eq!(dict_f64(top_props, "FileSize"), Some(encoded_len as f64));
                corefoundation::api::CFRelease(top_props);

                let img_props = CGImageSourceCopyPropertiesAtIndex(source, 0, std::ptr::null());
                assert_eq!(dict_f64(img_props, "PixelWidth"), Some(12.0));
                assert_eq!(dict_f64(img_props, "PixelHeight"), Some(8.0));
                assert_eq!(dict_f64(img_props, "Depth"), Some(8.0));
                assert_eq!(dict_f64(img_props, "Orientation"), Some(1.0));
                assert_eq!(
                    dict_value(img_props, "ColorModel")
                        .and_then(cfstring_to_rust)
                        .as_deref(),
                    Some("RGB")
                );
                assert_eq!(dict_bool(img_props, "HasAlpha"), Some(with_alpha));
                if matches!(
                    uti,
                    "public.png" | "public.jpeg" | "public.tiff" | "com.microsoft.bmp"
                ) {
                    let dx = dict_f64(img_props, "DPIWidth").expect("DPIWidth");
                    let dy = dict_f64(img_props, "DPIHeight").expect("DPIHeight");
                    assert!((dx - 144.0).abs() < 0.25, "{uti} DPIWidth={dx}");
                    assert!((dy - 144.0).abs() < 0.25, "{uti} DPIHeight={dy}");
                }
                corefoundation::api::CFRelease(img_props);

                let decoded = CGImageSourceCreateImageAtIndex(source, 0, std::ptr::null());
                assert!(!decoded.is_null(), "decode {uti}");
                assert_eq!(
                    (CGImageGetWidth(decoded), CGImageGetHeight(decoded)),
                    (12, 8)
                );
                if lossless_exact {
                    let (decoded_bitmap, _) =
                        image_rgba_straight(decoded).expect("extract decoded");
                    assert_eq!(
                        decoded_bitmap.pixels, expected_bitmap.pixels,
                        "lossless pixel mismatch for {uti}"
                    );
                }

                CGImageRelease(decoded);
                corefoundation::api::CFRelease(source);
                corefoundation::api::CFRelease(out);
                CGImageRelease(image);
            }
        }
    }

    #[test]
    fn image_destination_and_source_round_trip_via_url_and_provider() {
        crate::bootstrap();
        let dir =
            std::env::temp_dir().join(format!("rosemary-imageio-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        unsafe {
            for (ext, uti, exact) in [
                ("png", "public.png", true),
                ("jpg", "public.jpeg", false),
                ("tiff", "public.tiff", true),
            ] {
                let path = dir.join(format!("sample.{ext}"));
                let path_str = path.to_string_lossy();
                let url = corefoundation::url::new_file_url(&path_str, false);
                let image = test_rgba_image(10, 6, exact);
                let (expected, _) = image_rgba_straight(image).expect("extract");

                let dest = CGImageDestinationCreateWithURL(
                    url,
                    interned_cfstring(uti),
                    1,
                    std::ptr::null(),
                );
                assert!(!dest.is_null(), "URL dest for {uti}");
                CGImageDestinationAddImage(dest, image, std::ptr::null());
                assert_eq!(CGImageDestinationFinalize(dest), 1);
                corefoundation::api::CFRelease(dest);

                let file_bytes = std::fs::read(&path).expect("written file");
                assert!(!file_bytes.is_empty());

                let source = CGImageSourceCreateWithURL(url, std::ptr::null());
                assert!(!source.is_null());
                assert_eq!(CGImageSourceGetCount(source), 1);
                assert_eq!(
                    cfstring_to_rust(CGImageSourceGetType(source)).as_deref(),
                    Some(uti)
                );
                let decoded = CGImageSourceCreateImageAtIndex(source, 0, std::ptr::null());
                assert_eq!(
                    (CGImageGetWidth(decoded), CGImageGetHeight(decoded)),
                    (10, 6)
                );
                if exact {
                    let (actual, _) = image_rgba_straight(decoded).expect("extract decoded");
                    assert_eq!(actual.pixels, expected.pixels, "URL round-trip {uti}");
                }
                CGImageRelease(decoded);
                corefoundation::api::CFRelease(source);

                // Also test CGDataProviderCreateWithURL -> CGImageSourceCreateWithDataProvider.
                let provider = CGDataProviderCreateWithURL(url);
                assert!(!provider.is_null());
                let copied = CGDataProviderCopyData(provider);
                assert_eq!(
                    corefoundation::api::CFDataGetLength(copied) as usize,
                    file_bytes.len()
                );
                corefoundation::api::CFRelease(copied);
                let prov_source = CGImageSourceCreateWithDataProvider(provider, std::ptr::null());
                assert!(!prov_source.is_null());
                assert_eq!(CGImageSourceGetCount(prov_source), 1);
                let prov_img = CGImageSourceCreateImageAtIndex(prov_source, 0, std::ptr::null());
                assert_eq!(
                    (CGImageGetWidth(prov_img), CGImageGetHeight(prov_img)),
                    (10, 6)
                );
                CGImageRelease(prov_img);
                corefoundation::api::CFRelease(prov_source);
                CGDataProviderRelease(provider);

                CGImageRelease(image);
                corefoundation::api::CFRelease(url);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_data_consumer_streams_encoded_bytes_and_runs_release_callback() {
        crate::bootstrap();
        struct Sink {
            bytes: Vec<u8>,
            released: bool,
        }
        unsafe extern "C" fn put_bytes(
            info: *mut c_void,
            buffer: *const c_void,
            count: usize,
        ) -> usize {
            let sink = unsafe { &mut *(info as *mut Sink) };
            // Write at most 17 bytes per call to exercise the chunked write loop.
            let chunk = count.min(17);
            let slice = unsafe { std::slice::from_raw_parts(buffer.cast::<u8>(), chunk) };
            sink.bytes.extend_from_slice(slice);
            chunk
        }
        unsafe extern "C" fn release_info(info: *mut c_void) {
            let sink = unsafe { &mut *(info as *mut Sink) };
            sink.released = true;
        }

        let mut sink = Sink {
            bytes: Vec::new(),
            released: false,
        };
        let callbacks = CGDataConsumerCallbacks {
            put_bytes: Some(put_bytes),
            release_consumer: Some(release_info),
        };
        unsafe {
            let consumer = CGDataConsumerCreate((&mut sink as *mut Sink).cast(), &callbacks);
            assert!(!consumer.is_null());
            let dest = CGImageDestinationCreateWithDataConsumer(
                consumer,
                interned_cfstring("public.png"),
                1,
                std::ptr::null(),
            );
            CGDataConsumerRelease(consumer);
            let image = test_rgba_image(7, 5, true);
            CGImageDestinationAddImage(dest, image, std::ptr::null());
            assert_eq!(CGImageDestinationFinalize(dest), 1);
            assert!(!sink.released);
            CGImageRelease(image);
            corefoundation::api::CFRelease(dest);
            assert!(sink.released);
        }
        let decoded = crate::raster::decode(&sink.bytes).expect("decode streamed PNG");
        assert_eq!((decoded.width, decoded.height), (7, 5));
    }

    #[test]
    fn image_source_creates_scaled_thumbnail_and_transcodes_via_add_from_source() {
        crate::bootstrap();
        unsafe {
            let image = test_rgba_image(40, 20, true);
            let png_data = corefoundation::api::CFDataCreateMutable(std::ptr::null(), 0);
            let dest = CGImageDestinationCreateWithData(
                png_data,
                interned_cfstring("public.png"),
                1,
                std::ptr::null(),
            );
            CGImageDestinationAddImage(dest, image, std::ptr::null());
            assert_eq!(CGImageDestinationFinalize(dest), 1);
            corefoundation::api::CFRelease(dest);
            CGImageRelease(image);

            let source = CGImageSourceCreateWithData(png_data, std::ptr::null());
            let max_10 = corefoundation::collections::new_number(Number::Integer(10));
            let opts = corefoundation::collections::new_dictionary(
                &[(
                    interned_cfstring("kCGImageSourceThumbnailMaxPixelSize"),
                    max_10,
                )],
                Policy::from_type_callbacks(),
                Policy::from_type_callbacks(),
                false,
            );
            let thumb = CGImageSourceCreateThumbnailAtIndex(source, 0, opts);
            assert_eq!((CGImageGetWidth(thumb), CGImageGetHeight(thumb)), (10, 5));
            CGImageRelease(thumb);
            corefoundation::api::CFRelease(opts);
            corefoundation::api::CFRelease(max_10);

            // Max size larger than the source must not upscale.
            let max_100 = corefoundation::collections::new_number(Number::Integer(100));
            let opts_big = corefoundation::collections::new_dictionary(
                &[(
                    interned_cfstring("kCGImageSourceThumbnailMaxPixelSize"),
                    max_100,
                )],
                Policy::from_type_callbacks(),
                Policy::from_type_callbacks(),
                false,
            );
            let unscaled = CGImageSourceCreateThumbnailAtIndex(source, 0, opts_big);
            assert_eq!(
                (CGImageGetWidth(unscaled), CGImageGetHeight(unscaled)),
                (40, 20)
            );
            CGImageRelease(unscaled);
            corefoundation::api::CFRelease(opts_big);
            corefoundation::api::CFRelease(max_100);

            // Transcode into a 2-page TIFF with CGImageDestinationSetProperties + AddImageFromSource.
            let tiff_data = corefoundation::api::CFDataCreateMutable(std::ptr::null(), 0);
            let tiff_dest = CGImageDestinationCreateWithData(
                tiff_data,
                interned_cfstring("public.tiff"),
                2,
                std::ptr::null(),
            );
            let dpi = corefoundation::collections::new_number(Number::Float(240.0));
            let dest_props = corefoundation::collections::new_dictionary(
                &[
                    (interned_cfstring("DPIWidth"), dpi),
                    (interned_cfstring("DPIHeight"), dpi),
                ],
                Policy::from_type_callbacks(),
                Policy::from_type_callbacks(),
                false,
            );
            CGImageDestinationSetProperties(tiff_dest, dest_props);
            CGImageDestinationAddImageFromSource(tiff_dest, source, 0, std::ptr::null());
            CGImageDestinationAddImageFromSource(tiff_dest, source, 0, std::ptr::null());
            assert_eq!(CGImageDestinationFinalize(tiff_dest), 1);
            corefoundation::api::CFRelease(dest_props);
            corefoundation::api::CFRelease(dpi);
            corefoundation::api::CFRelease(tiff_dest);

            let tiff_source = CGImageSourceCreateWithData(tiff_data, std::ptr::null());
            assert_eq!(CGImageSourceGetCount(tiff_source), 2);
            let props1 = CGImageSourceCopyPropertiesAtIndex(tiff_source, 1, std::ptr::null());
            assert_eq!(dict_f64(props1, "PixelWidth"), Some(40.0));
            assert!((dict_f64(props1, "DPIWidth").expect("dpi") - 240.0).abs() < 0.05);
            corefoundation::api::CFRelease(props1);

            corefoundation::api::CFRelease(tiff_source);
            corefoundation::api::CFRelease(tiff_data);
            corefoundation::api::CFRelease(source);
            corefoundation::api::CFRelease(png_data);
        }
    }

    #[test]
    fn image_io_handles_empty_invalid_and_unknown_inputs_cleanly() {
        crate::bootstrap();
        unsafe {
            assert!(CGImageSourceCreateWithData(std::ptr::null(), std::ptr::null()).is_null());
            assert!(CGImageSourceCreateWithURL(std::ptr::null(), std::ptr::null()).is_null());
            assert!(
                CGImageSourceCreateWithDataProvider(std::ptr::null(), std::ptr::null()).is_null()
            );
            assert_eq!(CGImageSourceGetCount(std::ptr::null()), 0);
            assert!(CGImageSourceGetType(std::ptr::null()).is_null());
            assert_eq!(
                CGImageSourceGetStatus(std::ptr::null()),
                IMAGE_STATUS_INVALID_DATA
            );

            // Empty CFData source.
            let empty = corefoundation::api::CFDataCreate(std::ptr::null(), [].as_ptr(), 0);
            let empty_src = CGImageSourceCreateWithData(empty, std::ptr::null());
            assert!(!empty_src.is_null());
            assert_eq!(CGImageSourceGetCount(empty_src), 0);
            assert!(CGImageSourceGetType(empty_src).is_null());
            assert_eq!(
                CGImageSourceGetStatus(empty_src),
                IMAGE_STATUS_UNEXPECTED_EOF
            );
            assert!(CGImageSourceCopyProperties(empty_src, std::ptr::null()).is_null());
            assert!(CGImageSourceCopyPropertiesAtIndex(empty_src, 0, std::ptr::null()).is_null());
            assert!(CGImageSourceCreateImageAtIndex(empty_src, 0, std::ptr::null()).is_null());
            corefoundation::api::CFRelease(empty_src);
            corefoundation::api::CFRelease(empty);

            // Unrecognized bytes.
            let junk = b"not an image";
            let junk_data = corefoundation::api::CFDataCreate(
                std::ptr::null(),
                junk.as_ptr(),
                junk.len() as isize,
            );
            let junk_src = CGImageSourceCreateWithData(junk_data, std::ptr::null());
            assert_eq!(CGImageSourceGetCount(junk_src), 0);
            assert!(CGImageSourceGetType(junk_src).is_null());
            assert_eq!(CGImageSourceGetStatus(junk_src), IMAGE_STATUS_UNKNOWN_TYPE);
            corefoundation::api::CFRelease(junk_src);
            corefoundation::api::CFRelease(junk_data);

            // Truncated PNG header.
            let trunc = b"\x89PNG\r\n\x1a\n\x00";
            let trunc_data = corefoundation::api::CFDataCreate(
                std::ptr::null(),
                trunc.as_ptr(),
                trunc.len() as isize,
            );
            let trunc_src = CGImageSourceCreateWithData(trunc_data, std::ptr::null());
            assert_eq!(
                cfstring_to_rust(CGImageSourceGetType(trunc_src)).as_deref(),
                Some("public.png")
            );
            assert_eq!(CGImageSourceGetCount(trunc_src), 0);
            assert_eq!(CGImageSourceGetStatus(trunc_src), IMAGE_STATUS_INVALID_DATA);
            corefoundation::api::CFRelease(trunc_src);
            corefoundation::api::CFRelease(trunc_data);

            // Unknown/unencodable UTI, count == 0, empty finalize, double finalize.
            let out = corefoundation::api::CFDataCreateMutable(std::ptr::null(), 0);
            assert!(
                CGImageDestinationCreateWithData(
                    out,
                    interned_cfstring("public.bogus"),
                    1,
                    std::ptr::null(),
                )
                .is_null()
            );
            assert!(
                CGImageDestinationCreateWithData(
                    out,
                    interned_cfstring("com.apple.icns"),
                    1,
                    std::ptr::null(),
                )
                .is_null()
            );
            assert!(
                CGImageDestinationCreateWithData(
                    out,
                    interned_cfstring("public.png"),
                    0,
                    std::ptr::null(),
                )
                .is_null()
            );
            let dest = CGImageDestinationCreateWithData(
                out,
                interned_cfstring("public.png"),
                1,
                std::ptr::null(),
            );
            // Finalizing with zero images returns false (0).
            assert_eq!(CGImageDestinationFinalize(dest), 0);
            // Second finalize also returns false (0).
            assert_eq!(CGImageDestinationFinalize(dest), 0);
            corefoundation::api::CFRelease(dest);
            corefoundation::api::CFRelease(out);

            // Non-file URL and missing file URL.
            let http_url = corefoundation::url::new("https://example.com/test.png");
            assert!(CGImageSourceCreateWithURL(http_url, std::ptr::null()).is_null());
            assert!(
                CGImageDestinationCreateWithURL(
                    http_url,
                    interned_cfstring("public.png"),
                    1,
                    std::ptr::null(),
                )
                .is_null()
            );
            corefoundation::api::CFRelease(http_url);

            let missing =
                corefoundation::url::new_file_url("/nonexistent/rosemary-imageio.png", false);
            assert!(CGImageSourceCreateWithURL(missing, std::ptr::null()).is_null());
            corefoundation::api::CFRelease(missing);
        }
    }
}
