#![allow(non_snake_case)]

use corefoundation::base::CFTypeRef;

/// `CFDictionaryRef CoreDisplay_DisplayCreateInfoDictionary(uint32_t display_id)`
///
/// Private framework helper used by media players (IINA/mpv) to inspect EDID /
/// HDR display metadata. Returns an owned (+1) empty `CFDictionaryRef`.
pub unsafe extern "C" fn CoreDisplay_DisplayCreateInfoDictionary(_display_id: u32) -> CFTypeRef {
    corefoundation::collections::new_dictionary(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    )
}

exports::exports! {
    functions {
        "CoreDisplay_DisplayCreateInfoDictionary" => CoreDisplay_DisplayCreateInfoDictionary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_empty_dictionary() {
        foundation::bootstrap();
        let dict = unsafe { CoreDisplay_DisplayCreateInfoDictionary(1) };
        assert!(!dict.is_null());
        unsafe { corefoundation::api::CFRelease(dict) };
    }
}
