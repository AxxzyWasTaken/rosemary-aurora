use std::ffi::CStr;

const CLASSES: &[&CStr] = &[c"PIPViewController"];

pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        appkit::bootstrap();
        let super_cls = objc::class::lookup(c"NSViewController");
        corefoundation::base::abstract_class(c"PIPViewController", super_cls);
    });
}

pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    crate::export_classes(CLASSES)
}
