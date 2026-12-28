pub mod coredisplay;
pub mod javascriptcore;
pub mod mediaplayer;
pub mod pip;
pub mod quicklook;
pub mod safariservices;
pub mod screencapturekit;

use std::ffi::CStr;

pub(crate) fn export_classes(classes: &[&CStr]) -> Vec<(String, u64)> {
    let mut out = Vec::with_capacity(classes.len() * 2);
    for &c_name in classes {
        let name = c_name.to_str().expect("valid UTF-8 class name");
        let cls = objc::class::lookup(c_name).expect("registered Objective-C class");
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
