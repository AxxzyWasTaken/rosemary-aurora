use std::ffi::CStr;

const CLASSES: &[&CStr] = &[
    c"SFSafariApplication",
    c"SFSafariExtensionManager",
    c"SFSafariExtensionHandler",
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
