use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::sync::Mutex;

use objc::object::Id;
use objc::sel::Sel;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CGSize {
    pub width: f64,
    pub height: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MTLClearColor {
    pub red: f64,
    pub green: f64,
    pub blue: f64,
    pub alpha: f64,
}

#[derive(Default)]
struct ViewState {
    device: usize,
    delegate: usize,
    color_pixel_format: usize,
    depth_stencil_pixel_format: usize,
    sample_count: usize,
    preferred_fps: isize,
    enable_set_needs_display: u8,
    paused: u8,
    auto_resize_drawable: u8,
    framebuffer_only: u8,
    drawable_size: CGSize,
    clear_color: MTLClearColor,
}

fn view_states() -> &'static Mutex<HashMap<usize, ViewState>> {
    static STATES: std::sync::OnceLock<Mutex<HashMap<usize, ViewState>>> =
        std::sync::OnceLock::new();
    STATES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn with_view_state<R>(receiver: Id, f: impl FnOnce(&mut ViewState) -> R) -> R {
    let mut map = view_states().lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(receiver as usize).or_insert_with(|| ViewState {
        color_pixel_format: 80, // MTLPixelFormatBGRA8Unorm
        sample_count: 1,
        preferred_fps: 60,
        auto_resize_drawable: 1,
        framebuffer_only: 1,
        ..ViewState::default()
    });
    f(entry)
}

const EXTRA_CLASSES: &[&CStr] = &[
    c"MTKTextureLoader",
    c"MTKMesh",
    c"MTKSubmesh",
    c"MTKMeshBuffer",
    c"MTKMeshBufferAllocator",
];

const NAMED_STRINGS: &[&str] = &[
    "MTKTextureLoaderErrorDomain",
    "MTKTextureLoaderErrorKey",
    "MTKTextureLoaderOptionAllocateMipmaps",
    "MTKTextureLoaderOptionGenerateMipmaps",
    "MTKTextureLoaderOptionSRGB",
    "MTKTextureLoaderOptionTextureUsage",
    "MTKTextureLoaderOptionTextureCPUCacheMode",
    "MTKTextureLoaderOptionTextureStorageMode",
    "MTKTextureLoaderOptionCubeLayout",
    "MTKTextureLoaderCubeLayoutVertical",
    "MTKTextureLoaderOptionOrigin",
    "MTKTextureLoaderOriginTopLeft",
    "MTKTextureLoaderOriginBottomLeft",
    "MTKTextureLoaderOriginFlippedVertically",
    "MTKModelErrorDomain",
    "MTKModelErrorKey",
];

unsafe extern "C" fn view_device(receiver: Id, _sel: Sel) -> Id {
    with_view_state(receiver, |s| s.device as Id)
}
unsafe extern "C" fn view_set_device(receiver: Id, _sel: Sel, dev: Id) {
    with_view_state(receiver, |s| s.device = dev as usize);
}
unsafe extern "C" fn view_delegate(receiver: Id, _sel: Sel) -> Id {
    with_view_state(receiver, |s| s.delegate as Id)
}
unsafe extern "C" fn view_set_delegate(receiver: Id, _sel: Sel, del: Id) {
    with_view_state(receiver, |s| s.delegate = del as usize);
}
unsafe extern "C" fn view_color_pixel_format(receiver: Id, _sel: Sel) -> usize {
    with_view_state(receiver, |s| s.color_pixel_format)
}
unsafe extern "C" fn view_set_color_pixel_format(receiver: Id, _sel: Sel, fmt: usize) {
    with_view_state(receiver, |s| s.color_pixel_format = fmt);
}
unsafe extern "C" fn view_depth_pixel_format(receiver: Id, _sel: Sel) -> usize {
    with_view_state(receiver, |s| s.depth_stencil_pixel_format)
}
unsafe extern "C" fn view_set_depth_pixel_format(receiver: Id, _sel: Sel, fmt: usize) {
    with_view_state(receiver, |s| s.depth_stencil_pixel_format = fmt);
}
unsafe extern "C" fn view_sample_count(receiver: Id, _sel: Sel) -> usize {
    with_view_state(receiver, |s| s.sample_count)
}
unsafe extern "C" fn view_set_sample_count(receiver: Id, _sel: Sel, count: usize) {
    with_view_state(receiver, |s| s.sample_count = count);
}
unsafe extern "C" fn view_preferred_fps(receiver: Id, _sel: Sel) -> isize {
    with_view_state(receiver, |s| s.preferred_fps)
}
unsafe extern "C" fn view_set_preferred_fps(receiver: Id, _sel: Sel, fps: isize) {
    with_view_state(receiver, |s| s.preferred_fps = fps);
}
unsafe extern "C" fn view_enable_set_needs_display(receiver: Id, _sel: Sel) -> u8 {
    with_view_state(receiver, |s| s.enable_set_needs_display)
}
unsafe extern "C" fn view_set_enable_set_needs_display(receiver: Id, _sel: Sel, v: u8) {
    with_view_state(receiver, |s| s.enable_set_needs_display = v);
}
unsafe extern "C" fn view_paused(receiver: Id, _sel: Sel) -> u8 {
    with_view_state(receiver, |s| s.paused)
}
unsafe extern "C" fn view_set_paused(receiver: Id, _sel: Sel, v: u8) {
    with_view_state(receiver, |s| s.paused = v);
}
unsafe extern "C" fn view_auto_resize(receiver: Id, _sel: Sel) -> u8 {
    with_view_state(receiver, |s| s.auto_resize_drawable)
}
unsafe extern "C" fn view_set_auto_resize(receiver: Id, _sel: Sel, v: u8) {
    with_view_state(receiver, |s| s.auto_resize_drawable = v);
}
unsafe extern "C" fn view_framebuffer_only(receiver: Id, _sel: Sel) -> u8 {
    with_view_state(receiver, |s| s.framebuffer_only)
}
unsafe extern "C" fn view_set_framebuffer_only(receiver: Id, _sel: Sel, v: u8) {
    with_view_state(receiver, |s| s.framebuffer_only = v);
}
unsafe extern "C" fn view_drawable_size(receiver: Id, _sel: Sel) -> CGSize {
    with_view_state(receiver, |s| s.drawable_size)
}
unsafe extern "C" fn view_set_drawable_size(receiver: Id, _sel: Sel, size: CGSize) {
    with_view_state(receiver, |s| s.drawable_size = size);
}
unsafe extern "C" fn view_clear_color(receiver: Id, _sel: Sel) -> MTLClearColor {
    with_view_state(receiver, |s| s.clear_color)
}
unsafe extern "C" fn view_set_clear_color(receiver: Id, _sel: Sel, color: MTLClearColor) {
    with_view_state(receiver, |s| s.clear_color = color);
}
unsafe extern "C" fn return_nil(_receiver: Id, _sel: Sel) -> Id {
    std::ptr::null_mut()
}
unsafe extern "C" fn noop_void(_receiver: Id, _sel: Sel) {}
unsafe extern "C" fn init_with_device(receiver: Id, _sel: Sel, _device: Id) -> Id {
    receiver
}
unsafe extern "C" fn new_texture_error(
    _receiver: Id,
    _sel: Sel,
    _src: Id,
    _options: Id,
    error_out: *mut Id,
) -> Id {
    if !error_out.is_null() {
        let err = foundation::error::make(
            "MTKTextureLoaderErrorDomain",
            -1,
            "MTKTextureLoader not implemented",
        );
        unsafe { *error_out = err };
    }
    std::ptr::null_mut()
}

/// Install MetalKit classes and methods. Idempotent.
pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        appkit::bootstrap();
        let ns_view = objc::class::lookup(c"NSView");
        let mtk_view = corefoundation::base::abstract_class(c"MTKView", ns_view);

        mtk_view.replace_method(objc::sel::get("device"), view_device as *const c_void, c"@16@0:8");
        mtk_view.replace_method(objc::sel::get("setDevice:"), view_set_device as *const c_void, c"v24@0:8@16");
        mtk_view.replace_method(objc::sel::get("delegate"), view_delegate as *const c_void, c"@16@0:8");
        mtk_view.replace_method(objc::sel::get("setDelegate:"), view_set_delegate as *const c_void, c"v24@0:8@16");
        mtk_view.replace_method(objc::sel::get("colorPixelFormat"), view_color_pixel_format as *const c_void, c"Q16@0:8");
        mtk_view.replace_method(objc::sel::get("setColorPixelFormat:"), view_set_color_pixel_format as *const c_void, c"v24@0:8Q16");
        mtk_view.replace_method(objc::sel::get("depthStencilPixelFormat"), view_depth_pixel_format as *const c_void, c"Q16@0:8");
        mtk_view.replace_method(objc::sel::get("setDepthStencilPixelFormat:"), view_set_depth_pixel_format as *const c_void, c"v24@0:8Q16");
        mtk_view.replace_method(objc::sel::get("sampleCount"), view_sample_count as *const c_void, c"Q16@0:8");
        mtk_view.replace_method(objc::sel::get("setSampleCount:"), view_set_sample_count as *const c_void, c"v24@0:8Q16");
        mtk_view.replace_method(objc::sel::get("preferredFramesPerSecond"), view_preferred_fps as *const c_void, c"q16@0:8");
        mtk_view.replace_method(objc::sel::get("setPreferredFramesPerSecond:"), view_set_preferred_fps as *const c_void, c"v24@0:8q16");
        mtk_view.replace_method(objc::sel::get("enableSetNeedsDisplay"), view_enable_set_needs_display as *const c_void, c"B16@0:8");
        mtk_view.replace_method(objc::sel::get("setEnableSetNeedsDisplay:"), view_set_enable_set_needs_display as *const c_void, c"v20@0:8B16");
        mtk_view.replace_method(objc::sel::get("isPaused"), view_paused as *const c_void, c"B16@0:8");
        mtk_view.replace_method(objc::sel::get("setPaused:"), view_set_paused as *const c_void, c"v20@0:8B16");
        mtk_view.replace_method(objc::sel::get("autoResizeDrawable"), view_auto_resize as *const c_void, c"B16@0:8");
        mtk_view.replace_method(objc::sel::get("setAutoResizeDrawable:"), view_set_auto_resize as *const c_void, c"v20@0:8B16");
        mtk_view.replace_method(objc::sel::get("framebufferOnly"), view_framebuffer_only as *const c_void, c"B16@0:8");
        mtk_view.replace_method(objc::sel::get("setFramebufferOnly:"), view_set_framebuffer_only as *const c_void, c"v20@0:8B16");
        mtk_view.replace_method(objc::sel::get("drawableSize"), view_drawable_size as *const c_void, c"{CGSize=dd}16@0:8");
        mtk_view.replace_method(objc::sel::get("setDrawableSize:"), view_set_drawable_size as *const c_void, c"v32@0:8{CGSize=dd}16");
        mtk_view.replace_method(objc::sel::get("clearColor"), view_clear_color as *const c_void, c"{MTLClearColor=dddd}16@0:8");
        mtk_view.replace_method(objc::sel::get("setClearColor:"), view_set_clear_color as *const c_void, c"v48@0:8{MTLClearColor=dddd}16");
        for sel in [
            "currentDrawable",
            "currentRenderPassDescriptor",
            "depthStencilTexture",
            "multisampleColorTexture",
        ] {
            mtk_view.replace_method(objc::sel::get(sel), return_nil as *const c_void, c"@16@0:8");
        }
        for sel in ["draw", "releaseDrawables"] {
            mtk_view.replace_method(objc::sel::get(sel), noop_void as *const c_void, c"v16@0:8");
        }

        for &name in EXTRA_CLASSES {
            corefoundation::base::abstract_class(name, None);
        }

        if let Some(loader) = objc::class::lookup(c"MTKTextureLoader") {
            loader.replace_method(
                objc::sel::get("initWithDevice:"),
                init_with_device as *const c_void,
                c"@24@0:8@16",
            );
            for sel in [
                "newTextureWithContentsOfURL:options:error:",
                "newTextureWithData:options:error:",
                "newTextureWithCGImage:options:error:",
            ] {
                loader.replace_method(
                    objc::sel::get(sel),
                    new_texture_error as *const c_void,
                    c"@40@0:8@16@24^@32",
                );
            }
        }
    });
}

/// Objective-C class objects and constants exported by MetalKit.framework.
pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    let mut out = corefoundation::base::named_string_globals(NAMED_STRINGS);
    for &c_name in std::iter::once(&c"MTKView").chain(EXTRA_CLASSES.iter()) {
        let name = c_name.to_str().expect("valid UTF-8 class name");
        let cls = objc::class::lookup(c_name).expect("registered MetalKit class");
        out.push((
            format!("_OBJC_CLASS_$_{name}"),
            objc::class::ptr(cls) as usize as u64,
        ));
        out.push((
            format!("_OBJC_METACLASS_$_{name}"),
            objc::class::ptr(cls.metaclass()) as usize as u64,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtkview_subclasses_nsview_and_stores_properties() {
        bootstrap();
        let cls = objc::class::lookup(c"MTKView").unwrap();
        let view = objc::object::create_instance(cls, 0);
        unsafe {
            objc::msg_send!(view, objc::sel::get("setPreferredFramesPerSecond:"), 120isize => isize; ());
            let fps: isize = objc::msg_send!(view, objc::sel::get("preferredFramesPerSecond"); isize);
            assert_eq!(fps, 120);
            let drawable: Id = objc::msg_send!(view, objc::sel::get("currentDrawable"); Id);
            assert!(drawable.is_null());
        }
        objc::arc::release(view);
    }
}
