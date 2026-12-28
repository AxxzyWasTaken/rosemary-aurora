use std::ffi::{CStr, c_void};

use objc::class::Class;
use objc::object::Id;
use objc::sel::Sel;

const CLASSES: &[&CStr] = &[
    c"QLThumbnailGenerator",
    c"QLThumbnailGenerationRequest",
    c"QLThumbnailRepresentation",
];

unsafe extern "C" fn shared_generator(class: Id, _sel: Sel) -> Id {
    static GEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GEN.get_or_init(|| {
        let cls = unsafe { objc::class::from_ptr(class as *const Class) }
            .expect("QLThumbnailGenerator");
        let obj = objc::object::create_instance(cls, 0);
        objc::arc::retain(obj);
        obj as usize
    }) as Id
}

pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        for &name in CLASSES {
            corefoundation::base::abstract_class(name, None);
        }
        if let Some(generator) = objc::class::lookup(c"QLThumbnailGenerator") {
            generator.metaclass().replace_method(
                objc::sel::get("sharedGenerator"),
                shared_generator as *const c_void,
                c"@16@0:8",
            );
        }
    });
}

pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    crate::export_classes(CLASSES)
}
