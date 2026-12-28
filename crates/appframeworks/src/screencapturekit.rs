use std::ffi::{CStr, c_void};

use objc::object::Id;
use objc::sel::Sel;

const BLOCK_INVOKE_OFFSET: usize = 16;

const CLASSES: &[&CStr] = &[
    c"SCShareableContent",
    c"SCContentFilter",
    c"SCContentSharingPicker",
    c"SCContentSharingPickerConfiguration",
    c"SCStream",
    c"SCStreamConfiguration",
    c"SCDisplay",
    c"SCWindow",
    c"SCRunningApplication",
];

const NAMED_STRINGS: &[&str] = &[
    "SCStreamFrameInfoStatus",
    "SCStreamFrameInfoDisplayTime",
    "SCStreamFrameInfoScaleFactor",
    "SCStreamFrameInfoContentRect",
    "SCStreamFrameInfoBoundingRect",
    "SCStreamFrameInfoContentScale",
    "SCStreamFrameInfoDirtyRects",
    "SCStreamFrameInfoPresenterOverlayContentRect",
    "SCStreamFrameInfoScreenRect",
    "SCStreamErrorDomain",
];

struct PendingCompletion {
    handler: Id,
}

unsafe extern "C" fn invoke_shareable_error(ctx: *mut c_void) {
    let pending = unsafe { Box::from_raw(ctx.cast::<PendingCompletion>()) };
    let invoke = unsafe {
        *(pending.handler as *const u8)
            .add(BLOCK_INVOKE_OFFSET)
            .cast::<Option<unsafe extern "C" fn(Id, Id, Id)>>()
    };
    if let Some(invoke) = invoke {
        let err = foundation::error::create(
            "SCStreamErrorDomain",
            -3801, // SCStreamErrorUserDeclined
            "Screen capture is not available in this environment.",
            &[],
        );
        unsafe { invoke(pending.handler, std::ptr::null_mut(), err) };
        if !err.is_null() {
            objc::arc::release(err);
        }
    }
    objc::block::release(pending.handler);
}

unsafe extern "C" fn get_shareable_content(_class: Id, _sel: Sel, handler: Id) {
    if handler.is_null() {
        return;
    }
    let pending = Box::new(PendingCompletion {
        handler: objc::block::copy(handler),
    });
    unsafe {
        darwin::dispatch::queue::async_f(
            darwin::dispatch::queue::get_global_queue(0, 0),
            Box::into_raw(pending) as u64,
            invoke_shareable_error as *const () as u64,
        );
    }
}

unsafe extern "C" fn get_shareable_content_filtered(
    class: Id,
    sel: Sel,
    _exclude_desktop: u8,
    _on_screen_only: u8,
    handler: Id,
) {
    unsafe { get_shareable_content(class, sel, handler) };
}

unsafe extern "C" fn shared_picker(class: Id, _sel: Sel) -> Id {
    static PICKER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PICKER.get_or_init(|| {
        let cls = unsafe { objc::class::from_ptr(class.cast()) }
            .expect("SCContentSharingPicker class");
        let obj = objc::object::create_instance(cls, 0);
        objc::arc::retain(obj);
        obj as usize
    }) as Id
}

unsafe extern "C" fn empty_array(_receiver: Id, _sel: Sel) -> Id {
    let arr = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    objc::arc::autorelease(arr as Id)
}

pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        for &name in CLASSES {
            corefoundation::base::abstract_class(name, None);
        }
        if let Some(cls) = objc::class::lookup(c"SCShareableContent") {
            let meta = cls.metaclass();
            meta.replace_method(
                objc::sel::get("getShareableContentWithCompletionHandler:"),
                get_shareable_content as *const c_void,
                c"v24@0:8@?16",
            );
            meta.replace_method(
                objc::sel::get(
                    "getShareableContentExcludingDesktopWindows:onScreenWindowsOnly:completionHandler:",
                ),
                get_shareable_content_filtered as *const c_void,
                c"v32@0:8B16B20@?24",
            );
            for sel in ["displays", "windows", "applications"] {
                cls.replace_method(
                    objc::sel::get(sel),
                    empty_array as *const c_void,
                    c"@16@0:8",
                );
            }
        }
        if let Some(picker) = objc::class::lookup(c"SCContentSharingPicker") {
            picker.metaclass().replace_method(
                objc::sel::get("sharedPicker"),
                shared_picker as *const c_void,
                c"@16@0:8",
            );
        }
    });
}

pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    let mut out = corefoundation::base::named_string_globals(NAMED_STRINGS);
    out.extend(crate::export_classes(CLASSES));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_all_screencapturekit_symbols() {
        let syms = data_symbols();
        for name in [
            "_OBJC_CLASS_$_SCShareableContent",
            "_OBJC_CLASS_$_SCContentFilter",
            "_OBJC_CLASS_$_SCContentSharingPicker",
            "_OBJC_CLASS_$_SCStream",
            "_OBJC_CLASS_$_SCStreamConfiguration",
            "_SCStreamFrameInfoBoundingRect",
            "_SCStreamFrameInfoContentRect",
            "_SCStreamFrameInfoContentScale",
            "_SCStreamFrameInfoDirtyRects",
            "_SCStreamFrameInfoPresenterOverlayContentRect",
            "_SCStreamFrameInfoScaleFactor",
            "_SCStreamFrameInfoStatus",
        ] {
            assert!(syms.iter().any(|(n, a)| n == name && *a != 0), "missing {name}");
        }
    }
}
