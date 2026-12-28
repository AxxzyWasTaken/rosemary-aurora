#![allow(non_snake_case)]

use std::ffi::{CStr, c_void};

const CLASSES: &[&CStr] = &[
    c"JSContext",
    c"JSValue",
    c"JSManagedValue",
    c"JSVirtualMachine",
];

pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        for &name in CLASSES {
            corefoundation::base::abstract_class(name, None);
        }
    });
}

pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    crate::export_classes(CLASSES)
}

pub unsafe extern "C" fn JSObjectMakeTypedArrayWithBytesNoCopy(
    _ctx: *mut c_void,
    _array_type: u32,
    _bytes: *mut c_void,
    _byte_length: usize,
    _bytes_deallocator: *const c_void,
    _deallocator_context: *mut c_void,
    exception: *mut *mut c_void,
) -> *mut c_void {
    if !exception.is_null() {
        unsafe { *exception = std::ptr::null_mut() };
    }
    std::ptr::null_mut()
}

exports::exports! {
    functions {
        "JSObjectMakeTypedArrayWithBytesNoCopy" => JSObjectMakeTypedArrayWithBytesNoCopy,
    }
}
