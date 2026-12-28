//! `os_variant_*` (`libsystem_darwin`) and `_os_feature_enabled_impl`
//! (`libsystem_featureflags`).
//!
//! Stock Apple frameworks (`CoreFoundation`, `Foundation`, `AppKit`, `RenderBox`,
//! `SwiftUI`) call these at static initialization and throughout runtime paths
//! to check for internal Apple builds and staged feature flags.

use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

/// Customer macOS returns `false` for all internal/factory/recovery variant
/// queries.
pub extern "C" fn os_variant_has_internal_content(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_has_internal_diagnostics(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_has_internal_ui(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_allows_internal_security_policies(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_has_factory_content(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_is_darwinos(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_uses_ephemeral_storage(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_is_recovery(_subsystem: *const c_char) -> bool {
    false
}

pub extern "C" fn os_variant_check(_subsystem: *const c_char, _property: *const c_char) -> bool {
    false
}

/// `char *os_variant_copy_description(const char *subsystem)`:
/// returns a heap-allocated description string the caller frees.
pub extern "C" fn os_variant_copy_description(_subsystem: *const c_char) -> *mut c_char {
    crate::xpc::object::guest_string("Customer")
}

/// Optional `ROSEMARY_FEATURE_FLAGS` override list (`"Domain/Feature,..."` or `"*"`)
/// for enabling specific Apple feature flags during diagnostics.
fn enabled_feature_flags() -> &'static [String] {
    static FLAGS: OnceLock<Vec<String>> = OnceLock::new();
    FLAGS.get_or_init(|| {
        std::env::var("ROSEMARY_FEATURE_FLAGS")
            .unwrap_or_default()
            .split(',')
            .map(|entry| entry.trim().to_owned())
            .filter(|entry| !entry.is_empty())
            .collect()
    })
}

fn feature_matches(list: &[String], domain: &str, feature: &str) -> bool {
    list.iter().any(|entry| {
        if entry == "*" {
            return true;
        }
        match entry.split_once('/') {
            Some((d, f)) => (d == "*" || d == domain) && (f == "*" || f == feature),
            None => entry == feature,
        }
    })
}

/// `bool _os_feature_enabled_impl(const char *domain, const char *feature)`.
///
/// Defaults to `false` unless explicitly enabled via `ROSEMARY_FEATURE_FLAGS`.
///
/// # Safety
///
/// `domain` and `feature` are null or NUL-terminated C strings.
pub unsafe extern "C" fn _os_feature_enabled_impl(
    domain: *const c_char,
    feature: *const c_char,
) -> bool {
    if domain.is_null() || feature.is_null() {
        return false;
    }
    let flags = enabled_feature_flags();
    if flags.is_empty() {
        return false;
    }
    // SAFETY: both pointers are non-null NUL-terminated strings per caller contract.
    let (Ok(domain), Ok(feature)) = (
        unsafe { CStr::from_ptr(domain) }.to_str(),
        unsafe { CStr::from_ptr(feature) }.to_str(),
    ) else {
        return false;
    };
    feature_matches(flags, domain, feature)
}

exports::exports! {
    functions in crate::library::SYSTEM_DARWIN {
        "os_variant_has_internal_content" => os_variant_has_internal_content,
        "os_variant_has_internal_diagnostics" => os_variant_has_internal_diagnostics,
        "os_variant_has_internal_ui" => os_variant_has_internal_ui,
        "os_variant_allows_internal_security_policies" => os_variant_allows_internal_security_policies,
        "os_variant_has_factory_content" => os_variant_has_factory_content,
        "os_variant_is_darwinos" => os_variant_is_darwinos,
        "os_variant_uses_ephemeral_storage" => os_variant_uses_ephemeral_storage,
        "os_variant_is_recovery" => os_variant_is_recovery,
        "os_variant_check" => os_variant_check,
        "os_variant_copy_description" => os_variant_copy_description,
    }
    functions in crate::library::SYSTEM_FEATUREFLAGS {
        "_os_feature_enabled_impl" => _os_feature_enabled_impl,
        "_os_feature_enabled_simple_impl" => _os_feature_enabled_impl,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_queries_report_customer_environment() {
        let sub = c"com.apple.CoreFoundation".as_ptr();
        assert!(!os_variant_has_internal_content(sub));
        assert!(!os_variant_has_internal_diagnostics(sub));
        assert!(!os_variant_has_internal_ui(sub));
        assert!(!os_variant_allows_internal_security_policies(sub));
        assert!(!os_variant_has_factory_content(sub));
        assert!(!os_variant_is_darwinos(sub));
        assert!(!os_variant_uses_ephemeral_storage(sub));
        assert!(!os_variant_is_recovery(sub));
        assert!(!os_variant_check(sub, c"internal".as_ptr()));
        let desc = os_variant_copy_description(sub);
        assert!(!desc.is_null());
        // SAFETY: freshly allocated C string returned by `os_variant_copy_description`.
        unsafe {
            assert_eq!(CStr::from_ptr(desc), c"Customer");
            crate::heap::free(desc.cast());
        }
    }

    #[test]
    fn feature_flag_matching_respects_domain_and_wildcards() {
        let flags = vec![
            "AppKit/Solarium".to_owned(),
            "SwiftUI/*".to_owned(),
            "GlobalFlag".to_owned(),
        ];
        assert!(feature_matches(&flags, "AppKit", "Solarium"));
        assert!(!feature_matches(&flags, "AppKit", "Other"));
        assert!(feature_matches(&flags, "SwiftUI", "Anything"));
        assert!(feature_matches(&flags, "AnyDomain", "GlobalFlag"));
        assert!(!feature_matches(&[], "AppKit", "Solarium"));
        // SAFETY: valid C string literals.
        assert!(!unsafe { _os_feature_enabled_impl(std::ptr::null(), c"Solarium".as_ptr()) });
    }
}
