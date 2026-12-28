#![allow(clippy::manual_dangling_ptr, clippy::missing_safety_doc)]
#![allow(non_snake_case)]

pub mod pixel_buffer;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// `CVReturn`. Zero is success, and the failures this reports are
/// `kCVReturnInvalidArgument` and `kCVReturnUnsupported`.
const SUCCESS: i32 = 0;
const INVALID_ARGUMENT: i32 = -6661;
const UNSUPPORTED: i32 = -6662;

/// `CVTimeStamp`, which the callback receives twice - "now" and "when this frame
/// will be shown".
///
/// Eighty bytes, and the layout is ABI: a guest reads `videoTime` and
/// `videoTimeScale` out of it to work out how much time has passed. Checked
/// against the header rather than counted.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TimeStamp {
    pub version: u32,
    pub video_time_scale: i32,
    pub video_time: i64,
    pub host_time: u64,
    pub rate_scalar: f64,
    pub video_refresh_period: i64,
    /// `CVSMPTETime`, which nothing here fills in.
    smpte_time: [u8; 24],
    pub flags: u64,
    pub reserved: u64,
}

const _: () = {
    assert!(size_of::<TimeStamp>() == 80);
    assert!(std::mem::offset_of!(TimeStamp, video_time) == 8);
    assert!(std::mem::offset_of!(TimeStamp, host_time) == 16);
    assert!(std::mem::offset_of!(TimeStamp, rate_scalar) == 24);
    assert!(std::mem::offset_of!(TimeStamp, video_refresh_period) == 32);
    assert!(std::mem::offset_of!(TimeStamp, flags) == 64);
};

/// `CVDisplayLinkOutputCallback`.
type OutputCallback = unsafe extern "C" fn(
    *mut c_void,
    *const TimeStamp,
    *const TimeStamp,
    u64,
    *mut u64,
    *mut c_void,
) -> i32;

/// One display link.
struct Link {
    callback: Option<OutputCallback>,
    context: *mut c_void,
    /// Set while the link's thread should keep calling back. Cleared by
    /// [`CVDisplayLinkStop`], which is the thread's only stop signal.
    running: Option<Arc<AtomicBool>>,
    /// The display the link follows, as `CGDirectDisplayID`s are numbered here.
    display: u32,
    /// Seconds between frames, from the display SDL reports.
    period: f64,
    /// How many times the callback has run, which is the `videoTime` a guest
    /// integrates to get elapsed time.
    frame: i64,
    started: std::time::Instant,
}

// SAFETY: the context is the guest's own pointer and is only ever handed back to
// the guest's callback; the callback is a thunk this runtime made.
unsafe impl Send for Link {}

/// Every link this process has made, by the handle the guest holds.
///
/// The handle is the address of the `Arc`'s contents, which is stable and unique
/// for as long as the link is alive - so it is the `CVDisplayLinkRef` itself
/// rather than an index a guest could fabricate.
static LINKS: Mutex<Vec<(usize, Arc<Mutex<Link>>)>> = Mutex::new(Vec::new());

fn link_for(handle: *mut c_void) -> Option<Arc<Mutex<Link>>> {
    LINKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(h, _)| *h == handle as usize)
        .map(|(_, link)| Arc::clone(link))
}

/// The display a link made for `display` follows: a zero display names the
/// primary display, for the active-displays spelling.
fn followed(display: u32) -> u32 {
    match display {
        0 => sdl3::video::primary_display(),
        display => display,
    }
}

/// The refresh period of a display, in seconds.
///
/// Sixty hertz is only a fallback for a host with no SDL video subsystem or no
/// desktop mode; a real display link follows the mode SDL reports.
fn display_period(display: u32) -> f64 {
    let refresh_rate = sdl3::video::display_refresh_rate(display).unwrap_or(60.0);
    1.0 / f64::from(refresh_rate)
}

/// `CVReturn CVDisplayLinkCreateWithCGDisplay(CGDirectDisplayID, CVDisplayLinkRef *)`.
///
/// # Safety
///
/// `out` must be null or a writable pointer-sized slot.
pub unsafe extern "C" fn CVDisplayLinkCreateWithCGDisplay(
    display: u32,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return INVALID_ARGUMENT;
    }
    let display = followed(display);
    let link = Arc::new(Mutex::new(Link {
        callback: None,
        context: std::ptr::null_mut(),
        running: None,
        display,
        period: display_period(display),
        frame: 0,
        started: std::time::Instant::now(),
    }));
    // The handle is the `Mutex`'s address, which the `Arc` in the table keeps
    // alive for as long as the link exists.
    let handle = Arc::as_ptr(&link) as *mut c_void;
    LINKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((handle as usize, link));
    unsafe { *out = handle };
    SUCCESS
}

/// As above, for the "all active displays" spelling. One display link either
/// way: this runtime draws into one window.
///
/// # Safety
///
/// As [`CVDisplayLinkCreateWithCGDisplay`].
pub unsafe extern "C" fn CVDisplayLinkCreateWithActiveCGDisplays(out: *mut *mut c_void) -> i32 {
    unsafe { CVDisplayLinkCreateWithCGDisplay(0, out) }
}

/// # Safety
///
/// `callback` must be a host-callable function of the display link's prototype -
/// which for a guest's own function is the thunk `rosemary`'s ABI layer made,
/// because the table entry names the parameter a callback.
pub unsafe extern "C" fn CVDisplayLinkSetOutputCallback(
    handle: *mut c_void,
    callback: *mut c_void,
    context: *mut c_void,
) -> i32 {
    let Some(link) = link_for(handle) else {
        return INVALID_ARGUMENT;
    };
    let mut link = link.lock().unwrap_or_else(|e| e.into_inner());
    link.callback = (!callback.is_null())
        .then(|| unsafe { std::mem::transmute::<*mut c_void, OutputCallback>(callback) });
    link.context = context;
    SUCCESS
}

pub unsafe extern "C" fn CVDisplayLinkSetCurrentCGDisplay(
    handle: *mut c_void,
    display: u32,
) -> i32 {
    let Some(link) = link_for(handle) else {
        return INVALID_ARGUMENT;
    };
    let display = followed(display);
    let mut link = link.lock().unwrap_or_else(|e| e.into_inner());
    link.display = display;
    link.period = display_period(display);
    SUCCESS
}

/// `CGDirectDisplayID CVDisplayLinkGetCurrentCGDisplay(CVDisplayLinkRef)`, or
/// `kCGNullDirectDisplay` for a handle that is not a link.
pub unsafe extern "C" fn CVDisplayLinkGetCurrentCGDisplay(handle: *mut c_void) -> u32 {
    /// `kCGNullDirectDisplay`.
    const NULL_DISPLAY: u32 = 0;
    link_for(handle).map_or(NULL_DISPLAY, |link| {
        link.lock().unwrap_or_else(|e| e.into_inner()).display
    })
}

pub unsafe extern "C" fn CVDisplayLinkSetCurrentCGDisplayFromOpenGLContext(
    handle: *mut c_void,
    _context: *mut c_void,
    _format: *mut c_void,
) -> i32 {
    match link_for(handle).is_some() {
        true => SUCCESS,
        false => INVALID_ARGUMENT,
    }
}

pub unsafe extern "C" fn CVDisplayLinkGetActualOutputVideoRefreshPeriod(
    handle: *mut c_void,
) -> f64 {
    link_for(handle).map_or(0.0, |link| {
        link.lock().unwrap_or_else(|e| e.into_inner()).period
    })
}

/// `CVTime`: sixteen bytes, so both ABIs return it in two integer registers.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Time {
    pub time_value: i64,
    pub time_scale: i32,
    pub flags: i32,
}

/// `kCVTimeIsIndefinite`, for a handle that names no link.
const TIME_IS_INDEFINITE: i32 = 1;

/// The scale the nominal period is reported in, nanoseconds.
const NOMINAL_SCALE: i32 = 1_000_000_000;

/// `CVTime CVDisplayLinkGetNominalOutputVideoRefreshPeriod(CVDisplayLinkRef)`
///
/// Unity 5 derives its frame rate cap from this; zero reads as "invalid".
pub unsafe extern "C" fn CVDisplayLinkGetNominalOutputVideoRefreshPeriod(
    handle: *mut c_void,
) -> Time {
    match link_for(handle) {
        Some(link) => {
            let period = link.lock().unwrap_or_else(|e| e.into_inner()).period;
            Time {
                time_value: (period * f64::from(NOMINAL_SCALE)).round() as i64,
                time_scale: NOMINAL_SCALE,
                flags: 0,
            }
        }
        None => Time {
            time_value: 0,
            time_scale: 0,
            flags: TIME_IS_INDEFINITE,
        },
    }
}

/// `CVDisplayLinkStart`: start the thread that calls the guest back.
pub unsafe extern "C" fn CVDisplayLinkStart(handle: *mut c_void) -> i32 {
    let Some(link) = link_for(handle) else {
        return INVALID_ARGUMENT;
    };
    let (period, running) = {
        let mut guard = link.lock().unwrap_or_else(|e| e.into_inner());
        if guard.running.is_some() {
            return SUCCESS;
        }
        guard.started = std::time::Instant::now();
        let running = Arc::new(AtomicBool::new(true));
        guard.running = Some(Arc::clone(&running));
        (guard.period, running)
    };

    let period = std::time::Duration::from_secs_f64(period);
    let at = handle as usize;
    // Detached. A guest may stop its link from inside the callback, and a
    // `Stop` that joined would then be the thread waiting for itself.
    std::thread::Builder::new()
        .name("CVDisplayLink".to_string())
        .spawn(move || {
            // The callback is guest code, which reads its thread identity off the
            // thread pointer - its parent's on a new thread until it enters.
            let _darwin = darwin::tls::DarwinThread::enter();
            let mut next = std::time::Instant::now() + period;
            while running.load(Ordering::Acquire) {
                let now = std::time::Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                } else {
                    // Behind: give up the frames that were missed rather than
                    // calling back in a burst to catch up.
                    next = now;
                }
                next += period;
                if !running.load(Ordering::Acquire) {
                    break;
                }
                // SAFETY: `at` is a handle this module made, and the table keeps
                // it alive.
                unsafe { fire(std::ptr::null(), at as *mut c_void) };
            }
        })
        .map_or(INVALID_ARGUMENT, |_| SUCCESS)
}

pub unsafe extern "C" fn CVDisplayLinkStop(handle: *mut c_void) -> i32 {
    let Some(link) = link_for(handle) else {
        return INVALID_ARGUMENT;
    };
    let running = link
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .running
        .take();
    if let Some(running) = running {
        running.store(false, Ordering::Release);
    }
    SUCCESS
}

pub unsafe extern "C" fn CVDisplayLinkRetain(handle: *mut c_void) -> *mut c_void {
    handle
}

pub unsafe extern "C" fn CVDisplayLinkRelease(_handle: *mut c_void) {}

pub unsafe extern "C" fn CVDisplayLinkIsRunning(handle: *mut c_void) -> u8 {
    link_for(handle).is_some_and(|link| {
        link.lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .is_some()
    }) as u8
}

/// One turn of the link: build the two timestamps and call the guest.
///
/// `info` is the link's handle, which is how one function serves them all.
unsafe extern "C" fn fire(_timer: *const c_void, info: *mut c_void) {
    let Some(link) = link_for(info) else {
        return;
    };
    let (callback, context, now, output) = {
        let mut guard = link.lock().unwrap_or_else(|e| e.into_inner());
        let Some(callback) = guard.callback else {
            return;
        };
        guard.frame += 1;
        let scale = 1_000_000_000i32;
        let elapsed = guard.started.elapsed().as_secs_f64();
        let now = TimeStamp {
            version: 0,
            video_time_scale: scale,
            video_time: (elapsed * scale as f64) as i64,
            host_time: elapsed.to_bits(),
            rate_scalar: 1.0,
            video_refresh_period: (guard.period * scale as f64) as i64,
            smpte_time: [0; 24],
            flags: 0,
            reserved: 0,
        };
        // The frame after this one, which is what "output time" means.
        let output = TimeStamp {
            video_time: now.video_time + now.video_refresh_period,
            ..now
        };
        (callback, guard.context, now, output)
    };
    // Called with the lock released: the guest's callback may stop the link, and
    // `CVDisplayLinkStop` takes the same lock.
    let mut flags_out = 0u64;
    // SAFETY: `callback` is the thunk the guest's function was registered
    // through, and the two timestamps outlive the call.
    unsafe { callback(info, &now, &output, 0, &mut flags_out, context) };
}

/// `uint64_t CVGetCurrentHostTime(void)`
pub unsafe extern "C" fn CVGetCurrentHostTime() -> u64 {
    darwin::mach::absolute_time_nanos()
}

/// `double CVGetHostClockFrequency(void)`
pub unsafe extern "C" fn CVGetHostClockFrequency() -> f64 {
    1_000_000_000.0
}

/// `uint32_t CVGetHostClockMinimumTimeDelta(void)`
pub unsafe extern "C" fn CVGetHostClockMinimumTimeDelta() -> u32 {
    1
}

/// `CVMetalTextureCache`: CoreFoundation-boxed cache object retaining the
/// caller's Metal device so callers such as GPUI can create, retain, flush,
/// and release a cache cleanly.
struct MetalTextureCache {
    device: *mut c_void,
}

impl Drop for MetalTextureCache {
    fn drop(&mut self) {
        if !self.device.is_null() {
            objc::arc::release(self.device);
        }
    }
}

fn metal_texture_cache_class() -> &'static objc::class::Class {
    static CLASS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *CLASS.get_or_init(|| {
        corefoundation::bootstrap();
        let class = corefoundation::boxed::register::<MetalTextureCache>(
            c"__NSCVMetalTextureCache",
            None,
            true,
        );
        objc::class::ptr(class) as usize
    });
    // SAFETY: the registered class lives for the process.
    unsafe { &*(addr as *const objc::class::Class) }
}

pub unsafe extern "C" fn CVMetalTextureCacheGetTypeID() -> usize {
    corefoundation::base::type_id(metal_texture_cache_class())
}

pub unsafe extern "C" fn CVMetalTextureCacheCreate(
    _allocator: *const c_void,
    _cache_attributes: *const c_void,
    metal_device: *mut c_void,
    _texture_attributes: *const c_void,
    cache_out: *mut *mut c_void,
) -> i32 {
    if cache_out.is_null() {
        return INVALID_ARGUMENT;
    }
    if metal_device.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *cache_out = std::ptr::null_mut() };
        return INVALID_ARGUMENT;
    }
    let device = objc::arc::retain(metal_device);
    let cache =
        corefoundation::boxed::make(metal_texture_cache_class(), MetalTextureCache { device });
    if cache.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *cache_out = std::ptr::null_mut() };
        return INVALID_ARGUMENT;
    }
    // SAFETY: caller-provided writable pointer.
    unsafe { *cache_out = cache as *mut c_void };
    SUCCESS
}

pub unsafe extern "C" fn CVMetalTextureCacheCreateTextureFromImage(
    _allocator: *const c_void,
    _texture_cache: *mut c_void,
    _source_image: *mut c_void,
    _texture_attributes: *const c_void,
    _pixel_format: usize,
    _width: usize,
    _height: usize,
    _plane_index: usize,
    texture_out: *mut *mut c_void,
) -> i32 {
    if !texture_out.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *texture_out = std::ptr::null_mut() };
    }
    UNSUPPORTED
}

pub unsafe extern "C" fn CVMetalTextureCacheFlush(_texture_cache: *mut c_void, _options: u64) {}

pub unsafe extern "C" fn CVMetalTextureGetTypeID() -> usize {
    0x4356_4D54
}

pub unsafe extern "C" fn CVMetalTextureGetTexture(_image: *mut c_void) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn CVMetalTextureIsFlipped(_image: *mut c_void) -> u8 {
    0
}

pub unsafe extern "C" fn CVMetalTextureGetCleanTexCoords(
    _image: *mut c_void,
    lower_left: *mut f32,
    lower_right: *mut f32,
    upper_right: *mut f32,
    upper_left: *mut f32,
) {
    // SAFETY: if caller provided writable [f32; 2] slots, write unit square.
    unsafe {
        if !lower_left.is_null() {
            *lower_left = 0.0;
            *lower_left.add(1) = 0.0;
        }
        if !lower_right.is_null() {
            *lower_right = 1.0;
            *lower_right.add(1) = 0.0;
        }
        if !upper_right.is_null() {
            *upper_right = 1.0;
            *upper_right.add(1) = 1.0;
        }
        if !upper_left.is_null() {
            *upper_left = 0.0;
            *upper_left.add(1) = 1.0;
        }
    }
}

exports::exports! {
    functions {
        "CVGetCurrentHostTime" => CVGetCurrentHostTime,
        "CVGetHostClockFrequency" => CVGetHostClockFrequency,
        "CVGetHostClockMinimumTimeDelta" => CVGetHostClockMinimumTimeDelta,
        "CVMetalTextureCacheGetTypeID" => CVMetalTextureCacheGetTypeID,
        "CVMetalTextureCacheCreate" => CVMetalTextureCacheCreate,
        "CVMetalTextureCacheCreateTextureFromImage" => CVMetalTextureCacheCreateTextureFromImage,
        "CVMetalTextureCacheFlush" => CVMetalTextureCacheFlush,
        "CVMetalTextureGetTypeID" => CVMetalTextureGetTypeID,
        "CVMetalTextureGetTexture" => CVMetalTextureGetTexture,
        "CVMetalTextureIsFlipped" => CVMetalTextureIsFlipped,
        "CVMetalTextureGetCleanTexCoords" => CVMetalTextureGetCleanTexCoords,
        "CVDisplayLinkCreateWithCGDisplay" => CVDisplayLinkCreateWithCGDisplay,
        "CVDisplayLinkCreateWithActiveCGDisplays" => CVDisplayLinkCreateWithActiveCGDisplays,
        "CVDisplayLinkSetOutputCallback" => CVDisplayLinkSetOutputCallback,
        "CVDisplayLinkSetCurrentCGDisplay" => CVDisplayLinkSetCurrentCGDisplay,
        "CVDisplayLinkGetCurrentCGDisplay" => CVDisplayLinkGetCurrentCGDisplay,
        "CVDisplayLinkSetCurrentCGDisplayFromOpenGLContext" => CVDisplayLinkSetCurrentCGDisplayFromOpenGLContext,
        "CVDisplayLinkGetActualOutputVideoRefreshPeriod" => CVDisplayLinkGetActualOutputVideoRefreshPeriod,
        "CVDisplayLinkGetNominalOutputVideoRefreshPeriod" => CVDisplayLinkGetNominalOutputVideoRefreshPeriod,
        "CVDisplayLinkStart" => CVDisplayLinkStart,
        "CVDisplayLinkStop" => CVDisplayLinkStop,
        "CVDisplayLinkRetain" => CVDisplayLinkRetain,
        "CVDisplayLinkRelease" => CVDisplayLinkRelease,
        "CVDisplayLinkIsRunning" => CVDisplayLinkIsRunning,
        "CVBufferRetain" => pixel_buffer::CVBufferRetain,
        "CVBufferRelease" => pixel_buffer::CVBufferRelease,
        "CVPixelBufferCreate" => pixel_buffer::CVPixelBufferCreate,
        "CVPixelBufferRetain" => pixel_buffer::CVPixelBufferRetain,
        "CVPixelBufferRelease" => pixel_buffer::CVPixelBufferRelease,
        "CVPixelBufferGetTypeID" => pixel_buffer::CVPixelBufferGetTypeID,
        "CVPixelBufferGetWidth" => pixel_buffer::CVPixelBufferGetWidth,
        "CVPixelBufferGetHeight" => pixel_buffer::CVPixelBufferGetHeight,
        "CVPixelBufferGetPixelFormatType" => pixel_buffer::CVPixelBufferGetPixelFormatType,
        "CVPixelBufferIsPlanar" => pixel_buffer::CVPixelBufferIsPlanar,
        "CVPixelBufferGetPlaneCount" => pixel_buffer::CVPixelBufferGetPlaneCount,
        "CVPixelBufferGetDataSize" => pixel_buffer::CVPixelBufferGetDataSize,
        "CVPixelBufferGetBytesPerRow" => pixel_buffer::CVPixelBufferGetBytesPerRow,
        "CVPixelBufferGetWidthOfPlane" => pixel_buffer::CVPixelBufferGetWidthOfPlane,
        "CVPixelBufferGetHeightOfPlane" => pixel_buffer::CVPixelBufferGetHeightOfPlane,
        "CVPixelBufferGetBytesPerRowOfPlane" => pixel_buffer::CVPixelBufferGetBytesPerRowOfPlane,
        "CVPixelBufferGetBaseAddress" => pixel_buffer::CVPixelBufferGetBaseAddress,
        "CVPixelBufferGetBaseAddressOfPlane" => pixel_buffer::CVPixelBufferGetBaseAddressOfPlane,
        "CVPixelBufferLockBaseAddress" => pixel_buffer::CVPixelBufferLockBaseAddress,
        "CVPixelBufferUnlockBaseAddress" => pixel_buffer::CVPixelBufferUnlockBaseAddress,
        "CVPixelBufferGetIOSurface" => pixel_buffer::CVPixelBufferGetIOSurface,
        "CVPixelBufferCreateWithBytes" => pixel_buffer::CVPixelBufferCreateWithBytes,
        "CVPixelBufferCreateWithPlanarBytes" => pixel_buffer::CVPixelBufferCreateWithPlanarBytes,
        "CVPixelBufferGetExtendedPixels" => pixel_buffer::CVPixelBufferGetExtendedPixels,
        "CVImageBufferGetEncodedSize" => pixel_buffer::CVImageBufferGetEncodedSize,
        "CVImageBufferGetDisplaySize" => pixel_buffer::CVImageBufferGetDisplaySize,
        "CVImageBufferCreateColorSpaceFromAttachments" => CVImageBufferCreateColorSpaceFromAttachments,
        "CVColorPrimariesGetStringForIntegerCodePoint" => CVColorPrimariesGetStringForIntegerCodePoint,
        "CVColorPrimariesGetIntegerCodePointForString" => CVColorPrimariesGetIntegerCodePointForString,
        "CVTransferFunctionGetStringForIntegerCodePoint" => CVTransferFunctionGetStringForIntegerCodePoint,
        "CVTransferFunctionGetIntegerCodePointForString" => CVTransferFunctionGetIntegerCodePointForString,
        "CVYCbCrMatrixGetStringForIntegerCodePoint" => CVYCbCrMatrixGetStringForIntegerCodePoint,
        "CVYCbCrMatrixGetIntegerCodePointForString" => CVYCbCrMatrixGetIntegerCodePointForString,
        "CVBufferSetAttachment" => pixel_buffer::CVBufferSetAttachment,
        "CVBufferGetAttachment" => pixel_buffer::CVBufferGetAttachment,
        "CVBufferCopyAttachment" => pixel_buffer::CVBufferCopyAttachment,
        "CVBufferRemoveAttachment" => pixel_buffer::CVBufferRemoveAttachment,
        "CVBufferRemoveAllAttachments" => pixel_buffer::CVBufferRemoveAllAttachments,
        "CVBufferGetAttachments" => pixel_buffer::CVBufferGetAttachments,
        "CVBufferCopyAttachments" => pixel_buffer::CVBufferCopyAttachments,
        "CVBufferSetAttachments" => pixel_buffer::CVBufferSetAttachments,
        "CVBufferPropagateAttachments" => pixel_buffer::CVBufferPropagateAttachments,
        "CVPixelBufferPoolGetTypeID" => pixel_buffer::CVPixelBufferPoolGetTypeID,
        "CVPixelBufferPoolCreate" => pixel_buffer::CVPixelBufferPoolCreate,
        "CVPixelBufferPoolRetain" => pixel_buffer::CVPixelBufferPoolRetain,
        "CVPixelBufferPoolRelease" => pixel_buffer::CVPixelBufferPoolRelease,
        "CVPixelBufferPoolGetAttributes" => pixel_buffer::CVPixelBufferPoolGetAttributes,
        "CVPixelBufferPoolGetPixelBufferAttributes" => pixel_buffer::CVPixelBufferPoolGetPixelBufferAttributes,
        "CVPixelBufferPoolCreatePixelBuffer" => pixel_buffer::CVPixelBufferPoolCreatePixelBuffer,
        "CVPixelBufferPoolCreatePixelBufferWithAuxAttributes" => pixel_buffer::CVPixelBufferPoolCreatePixelBufferWithAuxAttributes,
    "CVPixelBufferPoolFlush" => pixel_buffer::CVPixelBufferPoolFlush,
    }
}

fn cv_interned(text: &str) -> corefoundation::base::CFTypeRef {
    corefoundation::base::interned_name(text) as corefoundation::base::CFTypeRef
}

fn cf_string_utf8(value: corefoundation::base::CFTypeRef) -> Option<String> {
    if value.is_null() {
        return None;
    }
    // SAFETY: caller passed a CFStringRef or other CFTypeRef; `as_string` checks type.
    let s = unsafe { corefoundation::string::as_string(value) }?;
    String::from_utf8(s.utf8()).ok()
}

/// `CFStringRef CVColorPrimariesGetStringForIntegerCodePoint(int32_t)`.
/// Maps ITU-T H.273 / ISO 23091-4 color primaries code points to CoreVideo
/// `kCVImageBufferColorPrimaries_*` constants (get rule: unretained constant).
pub unsafe extern "C" fn CVColorPrimariesGetStringForIntegerCodePoint(
    code_point: i32,
) -> corefoundation::base::CFTypeRef {
    match code_point {
        1 => cv_interned("ITU_R_709_2"),
        5 => cv_interned("EBU_3213"),
        6 => cv_interned("SMPTE_C"),
        9 => cv_interned("ITU_R_2020"),
        11 => cv_interned("DCI_P3"),
        12 => cv_interned("P3_D65"),
        _ => std::ptr::null(),
    }
}

/// `int32_t CVColorPrimariesGetIntegerCodePointForString(CFStringRef)`.
pub unsafe extern "C" fn CVColorPrimariesGetIntegerCodePointForString(
    primaries: corefoundation::base::CFTypeRef,
) -> i32 {
    match cf_string_utf8(primaries).as_deref() {
        Some("ITU_R_709_2") => 1,
        Some("EBU_3213") => 5,
        Some("SMPTE_C") => 6,
        Some("ITU_R_2020") => 9,
        Some("DCI_P3") => 11,
        Some("P3_D65") => 12,
        _ => 2, // Unspecified
    }
}

/// `CFStringRef CVTransferFunctionGetStringForIntegerCodePoint(int32_t)`.
/// Maps ITU-T H.273 / ISO 23091-4 transfer characteristic code points to
/// CoreVideo `kCVImageBufferTransferFunction_*` constants.
pub unsafe extern "C" fn CVTransferFunctionGetStringForIntegerCodePoint(
    code_point: i32,
) -> corefoundation::base::CFTypeRef {
    match code_point {
        1 | 6 => cv_interned("ITU_R_709_2"),
        7 => cv_interned("SMPTE_240M_1995"),
        8 => cv_interned("Linear"),
        13 => cv_interned("IEC_sRGB"),
        14 | 15 => cv_interned("ITU_R_2020"),
        16 => cv_interned("SMPTE_ST_2084_PQ"),
        17 => cv_interned("SMPTE_ST_428_1"),
        18 => cv_interned("ITU_R_2100_HLG"),
        _ => std::ptr::null(),
    }
}

/// `int32_t CVTransferFunctionGetIntegerCodePointForString(CFStringRef)`.
pub unsafe extern "C" fn CVTransferFunctionGetIntegerCodePointForString(
    transfer: corefoundation::base::CFTypeRef,
) -> i32 {
    match cf_string_utf8(transfer).as_deref() {
        Some("ITU_R_709_2") => 1,
        Some("SMPTE_240M_1995") => 7,
        Some("Linear") => 8,
        Some("IEC_sRGB") => 13,
        Some("ITU_R_2020") => 14,
        Some("SMPTE_ST_2084_PQ") => 16,
        Some("SMPTE_ST_428_1") => 17,
        Some("ITU_R_2100_HLG") => 18,
        _ => 2, // Unspecified
    }
}

/// `CFStringRef CVYCbCrMatrixGetStringForIntegerCodePoint(int32_t)`.
/// Maps ITU-T H.273 / ISO 23091-4 matrix coefficient code points to CoreVideo
/// `kCVImageBufferYCbCrMatrix_*` constants.
pub unsafe extern "C" fn CVYCbCrMatrixGetStringForIntegerCodePoint(
    code_point: i32,
) -> corefoundation::base::CFTypeRef {
    match code_point {
        1 => cv_interned("ITU_R_709_2"),
        5 | 6 => cv_interned("ITU_R_601_4"),
        7 => cv_interned("SMPTE_240M_1995"),
        9 => cv_interned("ITU_R_2020"),
        _ => std::ptr::null(),
    }
}

/// `int32_t CVYCbCrMatrixGetIntegerCodePointForString(CFStringRef)`.
pub unsafe extern "C" fn CVYCbCrMatrixGetIntegerCodePointForString(
    matrix: corefoundation::base::CFTypeRef,
) -> i32 {
    match cf_string_utf8(matrix).as_deref() {
        Some("ITU_R_709_2") => 1,
        Some("ITU_R_601_4") => 6,
        Some("SMPTE_240M_1995") => 7,
        Some("ITU_R_2020") => 9,
        _ => 2, // Unspecified
    }
}

/// `CGColorSpaceRef CVImageBufferCreateColorSpaceFromAttachments(CFDictionaryRef)`.
/// Returns a retained `CGColorSpaceRef` matching the attachment dictionary's
/// color primaries and transfer function, or `NULL` if `attachments` is null.
pub unsafe extern "C" fn CVImageBufferCreateColorSpaceFromAttachments(
    attachments: corefoundation::base::CFTypeRef,
) -> corefoundation::base::CFTypeRef {
    if attachments.is_null() {
        return std::ptr::null();
    }
    appkit::bootstrap();
    // SAFETY: caller passed a CFDictionaryRef (or another CF object rejected by `dictionary`).
    let Some(dict) = (unsafe { corefoundation::collections::dictionary(attachments) }) else {
        return std::ptr::null();
    };
    if let Some(existing) = dict.get(cv_interned("CVImageBufferCGColorSpace"))
        && !existing.is_null()
    {
        // SAFETY: live CGColorSpaceRef stored in attachments.
        return unsafe { corefoundation::api::CFRetain(existing) };
    }
    let primaries = dict
        .get(cv_interned("CVImageBufferColorPrimaries"))
        .and_then(cf_string_utf8);
    let transfer = dict
        .get(cv_interned("CVImageBufferTransferFunction"))
        .and_then(cf_string_utf8);

    let cg_name = match (primaries.as_deref(), transfer.as_deref()) {
        (Some("P3_D65" | "DCI_P3"), Some("SMPTE_ST_2084_PQ")) => "kCGColorSpaceDisplayP3_PQ",
        (Some("P3_D65" | "DCI_P3"), Some("ITU_R_2100_HLG")) => "kCGColorSpaceDisplayP3_HLG",
        (Some("P3_D65" | "DCI_P3"), Some("Linear")) => "kCGColorSpaceLinearDisplayP3",
        (Some("DCI_P3"), _) => "kCGColorSpaceDCIP3",
        (Some("P3_D65"), _) => "kCGColorSpaceDisplayP3",
        (Some("ITU_R_2020"), Some("SMPTE_ST_2084_PQ")) => "kCGColorSpaceITUR_2100_PQ",
        (Some("ITU_R_2020"), Some("ITU_R_2100_HLG")) => "kCGColorSpaceITUR_2100_HLG",
        (Some("ITU_R_2020"), Some("Linear")) => "kCGColorSpaceLinearITUR_2020",
        (Some("ITU_R_2020"), _) => "kCGColorSpaceITUR_2020",
        (Some("ITU_R_709_2"), Some("IEC_sRGB")) => "kCGColorSpaceSRGB",
        (Some("ITU_R_709_2"), Some("Linear")) => "kCGColorSpaceLinearSRGB",
        (Some("ITU_R_709_2"), _) => "kCGColorSpaceITUR_709",
        (_, Some("Linear")) => "kCGColorSpaceLinearSRGB",
        _ => "kCGColorSpaceSRGB",
    };
    // SAFETY: `cv_interned(cg_name)` returns an immortal CFStringRef.
    unsafe { appkit::graphics::CGColorSpaceCreateWithName(cv_interned(cg_name)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static FIRED: AtomicUsize = AtomicUsize::new(0);
    static SEEN_CONTEXT: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn record(
        _link: *mut c_void,
        now: *const TimeStamp,
        output: *const TimeStamp,
        _flags: u64,
        _flags_out: *mut u64,
        context: *mut c_void,
    ) -> i32 {
        FIRED.fetch_add(1, Ordering::SeqCst);
        SEEN_CONTEXT.store(context as usize, Ordering::SeqCst);
        // SAFETY: two timestamps the caller built on its own frame.
        unsafe {
            assert!((*output).video_time > (*now).video_time, "output is later");
        }
        SUCCESS
    }

    #[test]
    fn a_started_link_calls_back_on_its_own_thread() {
        FIRED.store(0, Ordering::SeqCst);
        let mut handle = std::ptr::null_mut();
        // SAFETY: a writable slot.
        assert_eq!(
            unsafe { CVDisplayLinkCreateWithCGDisplay(0, &mut handle) },
            SUCCESS
        );
        assert!(!handle.is_null());

        // SAFETY: `record` has the callback's prototype.
        assert_eq!(
            unsafe {
                CVDisplayLinkSetOutputCallback(handle, record as *mut c_void, 0x1234 as *mut c_void)
            },
            SUCCESS
        );
        // SAFETY: a link this test made.
        assert_eq!(unsafe { CVDisplayLinkStart(handle) }, SUCCESS);
        assert_eq!(unsafe { CVDisplayLinkIsRunning(handle) }, 1);

        // Nothing is turned here, which is the whole point: this thread does
        // not serve the link, so a guest may block on it.
        for _ in 0..100 {
            if FIRED.load(Ordering::SeqCst) >= 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(
            FIRED.load(Ordering::SeqCst) >= 2,
            "the link did not call back twice"
        );
        assert_eq!(
            SEEN_CONTEXT.load(Ordering::SeqCst),
            0x1234,
            "the context arrives"
        );

        // SAFETY: a link this test made.
        assert_eq!(unsafe { CVDisplayLinkStop(handle) }, SUCCESS);
        assert_eq!(unsafe { CVDisplayLinkIsRunning(handle) }, 0);

        // And a stopped link stops: the thread notices the flag within a frame.
        std::thread::sleep(std::time::Duration::from_millis(100));
        let settled = FIRED.load(Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(
            FIRED.load(Ordering::SeqCst),
            settled,
            "the thread kept firing"
        );
    }

    /// Unity 5 caps its frame rate from the nominal period, and reads zero as
    /// an invalid rate.
    #[test]
    fn the_nominal_period_is_the_actual_one_as_a_time() {
        let mut handle = std::ptr::null_mut();
        // SAFETY: a writable slot, then the handle it was given.
        unsafe {
            assert_eq!(CVDisplayLinkCreateWithCGDisplay(0, &mut handle), SUCCESS);
            let actual = CVDisplayLinkGetActualOutputVideoRefreshPeriod(handle);
            let nominal = CVDisplayLinkGetNominalOutputVideoRefreshPeriod(handle);
            assert!(nominal.time_value > 0 && nominal.time_scale > 0);
            let seconds = nominal.time_value as f64 / f64::from(nominal.time_scale);
            assert!((seconds - actual).abs() < 1e-6);
            CVDisplayLinkRelease(handle);
            assert_eq!(
                CVDisplayLinkGetNominalOutputVideoRefreshPeriod(0x1 as *mut c_void).flags,
                TIME_IS_INDEFINITE
            );
        }
    }

    /// A link answers the display it follows, which Firefox reads back to
    /// find the screen its vsync comes from.
    #[test]
    fn a_link_reports_the_display_it_follows() {
        let mut handle = std::ptr::null_mut();
        // SAFETY: a writable slot, then the handle it was given.
        unsafe {
            assert_eq!(CVDisplayLinkCreateWithCGDisplay(7, &mut handle), SUCCESS);
            assert_eq!(CVDisplayLinkGetCurrentCGDisplay(handle), 7);
            assert_eq!(CVDisplayLinkSetCurrentCGDisplay(handle, 9), SUCCESS);
            assert_eq!(CVDisplayLinkGetCurrentCGDisplay(handle), 9);
            CVDisplayLinkRelease(handle);
            assert_eq!(CVDisplayLinkGetCurrentCGDisplay(0x1 as *mut c_void), 0);
        }
    }

    /// A handle nothing made is refused rather than dereferenced.
    #[test]
    fn an_unknown_handle_is_an_invalid_argument() {
        // SAFETY: a pointer this module never handed out.
        unsafe {
            assert_eq!(CVDisplayLinkStart(0x1 as *mut c_void), INVALID_ARGUMENT);
            assert_eq!(
                CVDisplayLinkSetOutputCallback(
                    0x1 as *mut c_void,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                INVALID_ARGUMENT
            );
        }
    }

    #[test]
    fn color_code_point_helpers_and_attachment_color_space() {
        appkit::bootstrap();
        // SAFETY: constant lookups and CF object lifecycle managed in this test.
        unsafe {
            // Primaries round-trips.
            let p709 = CVColorPrimariesGetStringForIntegerCodePoint(1);
            assert_eq!(cf_string_utf8(p709).as_deref(), Some("ITU_R_709_2"));
            assert_eq!(CVColorPrimariesGetIntegerCodePointForString(p709), 1);
            let p2020 = CVColorPrimariesGetStringForIntegerCodePoint(9);
            assert_eq!(cf_string_utf8(p2020).as_deref(), Some("ITU_R_2020"));
            assert_eq!(CVColorPrimariesGetIntegerCodePointForString(p2020), 9);
            let p3 = CVColorPrimariesGetStringForIntegerCodePoint(12);
            assert_eq!(cf_string_utf8(p3).as_deref(), Some("P3_D65"));
            assert_eq!(CVColorPrimariesGetIntegerCodePointForString(p3), 12);
            assert!(CVColorPrimariesGetStringForIntegerCodePoint(999).is_null());

            // Transfer functions including SMPTE ST 428-1, sRGB, PQ, HLG, Linear.
            let tf_srgb = CVTransferFunctionGetStringForIntegerCodePoint(13);
            assert_eq!(cf_string_utf8(tf_srgb).as_deref(), Some("IEC_sRGB"));
            assert_eq!(CVTransferFunctionGetIntegerCodePointForString(tf_srgb), 13);
            let tf_428 = CVTransferFunctionGetStringForIntegerCodePoint(17);
            assert_eq!(cf_string_utf8(tf_428).as_deref(), Some("SMPTE_ST_428_1"));
            assert_eq!(CVTransferFunctionGetIntegerCodePointForString(tf_428), 17);
            let tf_pq = CVTransferFunctionGetStringForIntegerCodePoint(16);
            assert_eq!(cf_string_utf8(tf_pq).as_deref(), Some("SMPTE_ST_2084_PQ"));
            let tf_hlg = CVTransferFunctionGetStringForIntegerCodePoint(18);
            assert_eq!(cf_string_utf8(tf_hlg).as_deref(), Some("ITU_R_2100_HLG"));
            assert!(CVTransferFunctionGetStringForIntegerCodePoint(999).is_null());

            // YCbCr matrix round-trips.
            let m709 = CVYCbCrMatrixGetStringForIntegerCodePoint(1);
            assert_eq!(cf_string_utf8(m709).as_deref(), Some("ITU_R_709_2"));
            assert_eq!(CVYCbCrMatrixGetIntegerCodePointForString(m709), 1);
            let m601 = CVYCbCrMatrixGetStringForIntegerCodePoint(6);
            assert_eq!(cf_string_utf8(m601).as_deref(), Some("ITU_R_601_4"));
            assert_eq!(CVYCbCrMatrixGetIntegerCodePointForString(m601), 6);
            assert!(CVYCbCrMatrixGetStringForIntegerCodePoint(999).is_null());

            // Attachment dictionary -> CGColorSpaceRef.
            assert!(CVImageBufferCreateColorSpaceFromAttachments(std::ptr::null()).is_null());
            let policy = corefoundation::callbacks::Policy::from_type_callbacks();
            let dict = corefoundation::collections::new_dictionary(
                &[
                    (cv_interned("CVImageBufferColorPrimaries"), p2020),
                    (cv_interned("CVImageBufferTransferFunction"), tf_pq),
                ],
                policy,
                policy,
                false,
            );
            let cs = CVImageBufferCreateColorSpaceFromAttachments(dict);
            assert!(!cs.is_null());
            let cs_name = appkit::graphics::CGColorSpaceGetName(cs);
            assert_eq!(
                cf_string_utf8(cs_name).as_deref(),
                Some("kCGColorSpaceITUR_2100_PQ")
            );
            appkit::graphics::CGColorSpaceRelease(cs);
            corefoundation::api::CFRelease(dict);
        }
    }

    #[test]
    fn metal_texture_cache_create_returns_a_cf_object_retaining_device() {
        corefoundation::bootstrap();
        let nsobject = objc::class::lookup(c"NSObject").expect("NSObject");
        let device = objc::object::create_instance(nsobject, 0);
        let initial_rc = objc::arc::retain_count(device);

        let mut cache = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                CVMetalTextureCacheCreate(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut cache,
                ),
                INVALID_ARGUMENT
            );
            assert!(cache.is_null());

            assert_eq!(
                CVMetalTextureCacheCreate(
                    std::ptr::null(),
                    std::ptr::null(),
                    device,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                INVALID_ARGUMENT
            );

            assert_eq!(
                CVMetalTextureCacheCreate(
                    std::ptr::null(),
                    std::ptr::null(),
                    device,
                    std::ptr::null(),
                    &mut cache,
                ),
                SUCCESS
            );
            assert!(!cache.is_null());
            assert_eq!(
                corefoundation::api::CFGetTypeID(cache),
                CVMetalTextureCacheGetTypeID()
            );
            assert_eq!(objc::arc::retain_count(device), initial_rc + 1);

            CVMetalTextureCacheFlush(cache, 0);
            let retained = corefoundation::api::CFRetain(cache);
            corefoundation::api::CFRelease(cache);
            assert_eq!(objc::arc::retain_count(device), initial_rc + 1);
            corefoundation::api::CFRelease(retained);
            assert_eq!(objc::arc::retain_count(device), initial_rc);
        }
        objc::arc::release(device);
    }
}
