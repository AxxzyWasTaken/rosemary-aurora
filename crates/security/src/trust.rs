//! Certificates, the basic X.509 policy, and trust evaluation.
//!
//! A program that runs its own TLS stack hands the server's chain to
//! `SecTrustEvaluate` and connects only if it is trusted. The chain is checked
//! for real - signatures, validity dates, and a path to a root - because an
//! answer of "trusted" for anything would turn every such program into one that
//! accepts any server.

#![allow(non_snake_case)]

use std::ffi::c_void;

use corefoundation::base::CFTypeRef;
use objc::class::Class;
use objc::object::Id;
use rustls_pki_types::{CertificateDer, ServerName, TrustAnchor, UnixTime};

type OSStatus = i32;
const SUCCESS: OSStatus = 0;
/// `errSecParam`.
const PARAM: OSStatus = -50;

/// `SecTrustResultType`.
mod result {
    /// `kSecTrustResultUnspecified`: trusted, with no explicit user setting.
    pub const UNSPECIFIED: u32 = 4;
    /// `kSecTrustResultRecoverableTrustFailure`: untrusted, but well formed.
    pub const RECOVERABLE: u32 = 5;
    /// `kSecTrustResultFatalTrustFailure`: a certificate could not be used at all.
    pub const FATAL: u32 = 6;
}

/// `errSecNoTrustSettings`: the domain holds no trust settings.
const NO_TRUST_SETTINGS: OSStatus = -25263;
/// `errSecItemNotFound`.
const ITEM_NOT_FOUND: OSStatus = -25300;

/// `kSecTrustSettingsDomainSystem`: the system's own roots, which on this host
/// are its CA bundle. The user and admin domains hold no settings here.
const DOMAIN_SYSTEM: u32 = 2;

const POLICY_OID: &str = "SecPolicyOid";
/// `kSecPolicyAppleX509Basic`, the OID of [`SecPolicyCreateBasicX509`].
const POLICY_APPLE_X509_BASIC: &str = "1.2.840.113635.100.1.2";

/// The policy key globals, as (Mach-O name, value).
pub const KEYS: &[(&str, &str)] = &[
    ("_kSecPolicyOid", POLICY_OID),
    ("_kSecPolicyAppleX509Basic", POLICY_APPLE_X509_BASIC),
    ("_kSecPolicyAppleSSL", "1.2.840.113635.100.1.3"),
    ("_kSecPolicyClient", "SecPolicyClient"),
];

/// `kSecTrustOptionAllowExpired`.
const ALLOW_EXPIRED: u32 = 0x1;
/// `kSecTrustOptionAllowExpiredRoot`.
const ALLOW_EXPIRED_ROOT: u32 = 0x8;

#[derive(Clone, Debug)]
enum Policy {
    BasicX509,
    Ssl {
        server: bool,
        hostname: Option<String>,
    },
}

enum Payload {
    Certificate(Vec<u8>),
    Policy(Policy),
    Trust {
        chain: Vec<Vec<u8>>,
        options: u32,
        policies: Vec<Policy>,
        anchors: Option<Vec<Vec<u8>>>,
        anchors_only: bool,
        verify_date: Option<f64>,
        ocsp_response: Option<Vec<u8>>,
    },
}

#[repr(C)]
struct Body {
    isa: *const Class,
    payload: *mut Payload,
}

fn class() -> &'static Class {
    static CLASS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let pointer = *CLASS.get_or_init(|| {
        let class =
            corefoundation::base::register(c"__R3SecTrustObject", None, size_of::<Body>(), true);
        class.replace_method(
            objc::sel::get("dealloc"),
            dealloc as *const c_void,
            c"v16@0:8",
        );
        objc::class::ptr(class) as usize
    });
    // SAFETY: a class registered above and kept for the process.
    unsafe { objc::class::from_ptr(pointer as *const Class).expect("a trust object class") }
}

unsafe extern "C" fn dealloc(receiver: Id, _sel: objc::sel::Sel) {
    // SAFETY: this class's layout, and the payload `new` boxed.
    unsafe {
        let body = receiver as *mut Body;
        drop(Box::from_raw((*body).payload));
        objc::arc::finalize(receiver);
    }
}

/// A handle holding `payload`, owned by the caller.
fn new(payload: Payload) -> CFTypeRef {
    // SAFETY: `Body` is the registered layout.
    let body = unsafe { corefoundation::base::allocate::<Body>(class()) };
    if body.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a freshly allocated body.
    unsafe { (*body).payload = Box::into_raw(Box::new(payload)) };
    body as CFTypeRef
}

/// The payload of one of these handles, or `None` for anything else.
///
/// # Safety
///
/// `object` is null or an object this runtime allocated, live for `'a`.
unsafe fn payload<'a>(object: CFTypeRef) -> Option<&'a mut Payload> {
    // SAFETY: the caller's guarantee.
    if object.is_null() || !unsafe { corefoundation::base::is_kind_of(object, class()) } {
        return None;
    }
    // SAFETY: a body of this class, whose payload lives as long as it does.
    Some(unsafe { &mut *(*(object as *const Body)).payload })
}

/// `object` itself, or each element if it is a `CFArray`.
///
/// # Safety
///
/// `object` is null or a live CoreFoundation object.
unsafe fn one_or_many(object: CFTypeRef) -> Vec<CFTypeRef> {
    use corefoundation::api::{
        CFArrayGetCount, CFArrayGetTypeID, CFArrayGetValueAtIndex, CFGetTypeID,
    };
    if object.is_null() {
        return Vec::new();
    }
    // SAFETY: a live object, and an array when its type says so.
    unsafe {
        if CFGetTypeID(object) != CFArrayGetTypeID() {
            return vec![object];
        }
        (0..CFArrayGetCount(object))
            .map(|i| CFArrayGetValueAtIndex(object, i))
            .collect()
    }
}

/// `SecCertificateRef SecCertificateCreateWithData(CFAllocatorRef, CFDataRef)`.
///
/// Null unless the bytes are one DER-encoded X.509 certificate, as Apple's.
///
/// # Safety
///
/// `data` is null or a live `CFData`.
pub unsafe extern "C" fn SecCertificateCreateWithData(
    _allocator: CFTypeRef,
    data: CFTypeRef,
) -> CFTypeRef {
    if data.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a live `CFData`, whose bytes stay put while it does.
    let bytes = unsafe {
        let length = corefoundation::api::CFDataGetLength(data);
        let base = corefoundation::api::CFDataGetBytePtr(data);
        if base.is_null() || length <= 0 {
            return std::ptr::null();
        }
        std::slice::from_raw_parts(base, length as usize).to_vec()
    };
    let der = CertificateDer::from(bytes.as_slice());
    if webpki::EndEntityCert::try_from(&der).is_err() {
        return std::ptr::null();
    }
    new(Payload::Certificate(bytes))
}

/// The host's root certificates, the same set the guest's
/// `SystemRootCertificates.keychain` holds.
fn host_anchors() -> &'static [Vec<u8>] {
    prefix::keychain::host_anchors()
}

/// `OSStatus SecTrustCopyAnchorCertificates(CFArrayRef *anchors)`.
///
/// # Safety
///
/// `anchors` is null or writable.
pub unsafe extern "C" fn SecTrustCopyAnchorCertificates(anchors: *mut CFTypeRef) -> OSStatus {
    if anchors.is_null() {
        return PARAM;
    }
    let certificates: Vec<CFTypeRef> = host_anchors()
        .iter()
        .map(|der| new(Payload::Certificate(der.clone())))
        .filter(|certificate| !certificate.is_null())
        .collect();
    let array = corefoundation::collections::new_array(
        &certificates,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    for certificate in certificates {
        // SAFETY: the array took its own reference.
        unsafe { corefoundation::api::CFRelease(certificate) };
    }
    // SAFETY: writable, per the caller.
    unsafe { anchors.write(array) };
    SUCCESS
}

/// `OSStatus SecTrustSettingsCopyCertificates(SecTrustSettingsDomain domain,
/// CFArrayRef *certArray)`: the system domain's roots are the host's anchors.
///
/// # Safety
///
/// `certificates` is null or writable.
pub unsafe extern "C" fn SecTrustSettingsCopyCertificates(
    domain: u32,
    certificates: *mut CFTypeRef,
) -> OSStatus {
    if domain != DOMAIN_SYSTEM {
        return NO_TRUST_SETTINGS;
    }
    // SAFETY: as the caller states.
    unsafe { SecTrustCopyAnchorCertificates(certificates) }
}

/// `OSStatus SecTrustSettingsCopyTrustSettings(SecCertificateRef,
/// SecTrustSettingsDomain, CFArrayRef *trustSettings)`
///
/// An empty array for a system root, which Apple documents as "always trusted
/// as a root"; nothing for any other certificate or domain.
///
/// # Safety
///
/// `certificate` is null or an object; `settings` is null or writable.
pub unsafe extern "C" fn SecTrustSettingsCopyTrustSettings(
    certificate: CFTypeRef,
    domain: u32,
    settings: *mut CFTypeRef,
) -> OSStatus {
    if settings.is_null() {
        return PARAM;
    }
    // SAFETY: as the caller states.
    let Some(der) = (unsafe { der_of(certificate) }) else {
        return PARAM;
    };
    if domain != DOMAIN_SYSTEM || !host_anchors().iter().any(|anchor| anchor == der) {
        return ITEM_NOT_FOUND;
    }
    let empty = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: writable, per the caller.
    unsafe { settings.write(empty) };
    SUCCESS
}

/// `CFDictionaryRef SecPolicyCopyProperties(SecPolicyRef)`: the policy's OID
/// and parameters.
///
/// # Safety
///
/// `policy` is null or an object.
pub unsafe extern "C" fn SecPolicyCopyProperties(policy: CFTypeRef) -> CFTypeRef {
    // SAFETY: as the caller states.
    let Some(Payload::Policy(kind)) = (unsafe { payload(policy) }) else {
        return std::ptr::null();
    };
    let key = foundation::notification::name_object(POLICY_OID) as CFTypeRef;
    match kind {
        Policy::BasicX509 => {
            let oid = foundation::notification::name_object(POLICY_APPLE_X509_BASIC) as CFTypeRef;
            corefoundation::collections::new_dictionary(
                &[(key, oid)],
                corefoundation::callbacks::Policy::from_key_callbacks(),
                corefoundation::callbacks::Policy::from_type_callbacks(),
                false,
            )
        }
        Policy::Ssl { server, hostname } => {
            let oid = foundation::notification::name_object("1.2.840.113635.100.1.3") as CFTypeRef;
            let mut pairs = vec![(key, oid)];
            let mut owned = Vec::new();
            if !*server {
                let client_key =
                    foundation::notification::name_object("SecPolicyClient") as CFTypeRef;
                let client_val = corefoundation::collections::boolean(true);
                pairs.push((client_key, client_val));
            }
            if let Some(host) = hostname {
                let name_key = foundation::notification::name_object("SecPolicyName") as CFTypeRef;
                let name_val = corefoundation::string::from_bytes(host.as_bytes(), false);
                pairs.push((name_key, name_val));
                owned.push(name_val);
            }
            let dict = corefoundation::collections::new_dictionary(
                &pairs,
                corefoundation::callbacks::Policy::from_key_callbacks(),
                corefoundation::callbacks::Policy::from_type_callbacks(),
                false,
            );
            for obj in owned {
                // SAFETY: the dictionary retained its values.
                unsafe { corefoundation::api::CFRelease(obj) };
            }
            dict
        }
    }
}

/// The DER bytes of a certificate handle.
///
/// # Safety
///
/// As [`payload`].
unsafe fn der_of<'a>(certificate: CFTypeRef) -> Option<&'a [u8]> {
    // SAFETY: the caller's guarantee.
    match unsafe { payload(certificate) } {
        Some(Payload::Certificate(der)) => Some(der),
        _ => None,
    }
}

/// `CFDataRef SecCertificateCopyData(SecCertificateRef)`.
///
/// # Safety
///
/// `certificate` is null or a live object.
pub unsafe extern "C" fn SecCertificateCopyData(certificate: CFTypeRef) -> CFTypeRef {
    // SAFETY: the caller's guarantee.
    match unsafe { der_of(certificate) } {
        Some(der) => corefoundation::collections::new_data(der.to_vec()),
        None => std::ptr::null(),
    }
}

/// `OSStatus SecCertificateGetData(SecCertificateRef, CSSM_DATA *)`.
///
/// `CSSM_DATA` is a length and a pointer, `size_t` wide on LP64. The pointer is
/// into the certificate, which is what Apple hands back too: valid for as long
/// as the caller holds the certificate.
///
/// # Safety
///
/// `certificate` is null or a live object, and `data` is null or writable.
pub unsafe extern "C" fn SecCertificateGetData(
    certificate: CFTypeRef,
    data: *mut (usize, *const u8),
) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(der) = (unsafe { der_of(certificate) }) else {
        return PARAM;
    };
    if data.is_null() {
        return PARAM;
    }
    // SAFETY: writable, per the caller.
    unsafe { data.write((der.len(), der.as_ptr())) };
    SUCCESS
}

/// Extract the last Common Name (`2.5.4.3`, OID bytes `06 03 55 04 03`) from a
/// DER-encoded X.509 certificate, where the subject CN appears after the issuer.
fn extract_common_name(der: &[u8]) -> Option<String> {
    const CN_OID: [u8; 5] = [0x06, 0x03, 0x55, 0x04, 0x03];
    let mut found = None;
    let mut i = 0;
    while i + CN_OID.len() + 2 <= der.len() {
        if der[i..i + CN_OID.len()] == CN_OID {
            let pos = i + CN_OID.len();
            let tag = der[pos];
            // UTF8String (0x0C), PrintableString (0x13), IA5String (0x16), T61String (0x14).
            if matches!(tag, 0x0c | 0x13 | 0x14 | 0x16) {
                let len_byte = der[pos + 1];
                let (len, start) = if len_byte & 0x80 == 0 {
                    (len_byte as usize, pos + 2)
                } else {
                    let count = (len_byte & 0x7f) as usize;
                    if count == 0 || count > 2 || pos + 2 + count > der.len() {
                        i += 1;
                        continue;
                    }
                    let mut l = 0usize;
                    for b in &der[pos + 2..pos + 2 + count] {
                        l = (l << 8) | (*b as usize);
                    }
                    (l, pos + 2 + count)
                };
                if start + len <= der.len()
                    && let Ok(text) = std::str::from_utf8(&der[start..start + len])
                    && !text.is_empty()
                {
                    found = Some(text.to_string());
                }
            }
        }
        i += 1;
    }
    found
}

/// `CFStringRef SecCertificateCopySubjectSummary(SecCertificateRef)`.
///
/// # Safety
///
/// `certificate` is null or a live object.
pub unsafe extern "C" fn SecCertificateCopySubjectSummary(certificate: CFTypeRef) -> CFTypeRef {
    // SAFETY: the caller's guarantee.
    let Some(der) = (unsafe { der_of(certificate) }) else {
        return std::ptr::null();
    };
    let summary = extract_common_name(der).unwrap_or_else(|| "Certificate".to_string());
    corefoundation::string::from_bytes(summary.as_bytes(), false)
}

/// `SecPolicyRef SecPolicyCreateBasicX509(void)`.
///
/// # Safety
///
/// None beyond being called as the C function it is.
pub unsafe extern "C" fn SecPolicyCreateBasicX509() -> CFTypeRef {
    new(Payload::Policy(Policy::BasicX509))
}

/// `SecPolicyRef SecPolicyCreateSSL(Boolean server, CFStringRef hostname)`.
///
/// # Safety
///
/// `hostname` is null or a live `CFString`.
pub unsafe extern "C" fn SecPolicyCreateSSL(server: u8, hostname: CFTypeRef) -> CFTypeRef {
    let host = if hostname.is_null() {
        None
    } else {
        // SAFETY: caller states `hostname` is a live CFString.
        unsafe { corefoundation::string::as_string(hostname) }
            .and_then(|s| String::from_utf8(s.utf8()).ok())
            .filter(|s| !s.is_empty())
    };
    new(Payload::Policy(Policy::Ssl {
        server: server != 0,
        hostname: host,
    }))
}

/// `OSStatus SecTrustCreateWithCertificates(CFTypeRef certificates, CFTypeRef
/// policies, SecTrustRef *trust)`.
///
/// `certificates` is one certificate or an array, the leaf first.
///
/// # Safety
///
/// Both are null or live objects, and `trust` is null or writable.
pub unsafe extern "C" fn SecTrustCreateWithCertificates(
    certificates: CFTypeRef,
    policies: CFTypeRef,
    trust: *mut CFTypeRef,
) -> OSStatus {
    if trust.is_null() {
        return PARAM;
    }
    let mut chain = Vec::new();
    // SAFETY: the caller's guarantee.
    for certificate in unsafe { one_or_many(certificates) } {
        // SAFETY: an element of a live array, or the object itself.
        match unsafe { payload(certificate) } {
            Some(Payload::Certificate(der)) => chain.push(der.clone()),
            _ => return PARAM,
        }
    }
    let mut collected_policies = Vec::new();
    // SAFETY: the caller's guarantee.
    for policy in unsafe { one_or_many(policies) } {
        // SAFETY: as above.
        match unsafe { payload(policy) } {
            Some(Payload::Policy(p)) => collected_policies.push(p.clone()),
            _ => {
                eprintln!(
                    "rosemary: security: SecTrustCreateWithCertificates: unsupported policy"
                );
                return PARAM;
            }
        }
    }
    if chain.is_empty() {
        return PARAM;
    }
    // SAFETY: writable, checked above.
    unsafe {
        trust.write(new(Payload::Trust {
            chain,
            options: 0,
            policies: collected_policies,
            anchors: None,
            anchors_only: false,
            verify_date: None,
            ocsp_response: None,
        }))
    };
    SUCCESS
}

/// `OSStatus SecTrustSetOptions(SecTrustRef, SecTrustOptionFlags)`.
///
/// # Safety
///
/// `trust` is null or a live object.
pub unsafe extern "C" fn SecTrustSetOptions(trust: CFTypeRef, flags: u32) -> OSStatus {
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust { options, .. }) => {
            *options = flags;
            SUCCESS
        }
        _ => PARAM,
    }
}

/// `OSStatus SecTrustSetAnchorCertificates(SecTrustRef, CFArrayRef)`.
///
/// # Safety
///
/// `trust` and `anchor_certificates` are null or live objects.
pub unsafe extern "C" fn SecTrustSetAnchorCertificates(
    trust: CFTypeRef,
    anchor_certificates: CFTypeRef,
) -> OSStatus {
    let custom = if anchor_certificates.is_null() {
        None
    } else {
        let mut list = Vec::new();
        // SAFETY: the caller's guarantee.
        for cert in unsafe { one_or_many(anchor_certificates) } {
            // SAFETY: element of live array.
            match unsafe { payload(cert) } {
                Some(Payload::Certificate(der)) => list.push(der.clone()),
                _ => return PARAM,
            }
        }
        Some(list)
    };
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust {
            anchors,
            anchors_only,
            ..
        }) => {
            *anchors_only = custom.is_some();
            *anchors = custom;
            SUCCESS
        }
        _ => PARAM,
    }
}

/// `OSStatus SecTrustSetAnchorCertificatesOnly(SecTrustRef, Boolean)`.
///
/// # Safety
///
/// `trust` is null or a live object.
pub unsafe extern "C" fn SecTrustSetAnchorCertificatesOnly(
    trust: CFTypeRef,
    anchor_certificates_only: u8,
) -> OSStatus {
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust { anchors_only, .. }) => {
            *anchors_only = anchor_certificates_only != 0;
            SUCCESS
        }
        _ => PARAM,
    }
}

/// `OSStatus SecTrustSetPolicies(SecTrustRef, CFTypeRef)`.
///
/// # Safety
///
/// `trust` and `policies` are null or live objects.
pub unsafe extern "C" fn SecTrustSetPolicies(trust: CFTypeRef, policies: CFTypeRef) -> OSStatus {
    let mut collected = Vec::new();
    // SAFETY: the caller's guarantee.
    for policy in unsafe { one_or_many(policies) } {
        // SAFETY: element of live array or policy object.
        match unsafe { payload(policy) } {
            Some(Payload::Policy(p)) => collected.push(p.clone()),
            _ => return PARAM,
        }
    }
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust {
            policies: target, ..
        }) => {
            *target = collected;
            SUCCESS
        }
        _ => PARAM,
    }
}

/// `OSStatus SecTrustSetVerifyDate(SecTrustRef, CFDateRef)`.
///
/// # Safety
///
/// `trust` and `verify_date` are null or live objects.
pub unsafe extern "C" fn SecTrustSetVerifyDate(
    trust: CFTypeRef,
    verify_date: CFTypeRef,
) -> OSStatus {
    let unix_secs = if verify_date.is_null() {
        None
    } else {
        match foundation::timer::interval_since_1970(verify_date as Id) {
            Some(s) => Some(s),
            None => return PARAM,
        }
    };
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust {
            verify_date: target,
            ..
        }) => {
            *target = unix_secs;
            SUCCESS
        }
        _ => PARAM,
    }
}

/// `OSStatus SecTrustSetOCSPResponse(SecTrustRef, CFTypeRef)`.
///
/// # Safety
///
/// `trust` and `response_data` are null or live objects.
pub unsafe extern "C" fn SecTrustSetOCSPResponse(
    trust: CFTypeRef,
    response_data: CFTypeRef,
) -> OSStatus {
    let bytes = if response_data.is_null() {
        None
    } else {
        // SAFETY: live CFData or CFArray of CFData.
        let items = unsafe { one_or_many(response_data) };
        let mut first = None;
        for item in items {
            let len = unsafe { corefoundation::api::CFDataGetLength(item) };
            let ptr = unsafe { corefoundation::api::CFDataGetBytePtr(item) };
            if !ptr.is_null() && len > 0 {
                first = Some(unsafe { std::slice::from_raw_parts(ptr, len as usize) }.to_vec());
                break;
            }
        }
        first
    };
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust { ocsp_response, .. }) => {
            *ocsp_response = bytes;
            SUCCESS
        }
        _ => PARAM,
    }
}

/// The basic policy's extended key usage check, which is none: a certificate
/// restricted to some purpose is still a valid X.509 certificate.
struct AnyUsage;

impl webpki::ExtendedKeyUsageValidator for AnyUsage {
    fn validate(&self, _iter: webpki::KeyPurposeIdIter<'_, '_>) -> Result<(), webpki::Error> {
        Ok(())
    }
}

/// Evaluate `chain` (leaf first) against roots under `options`, `policies`,
/// custom `anchors`, and optional `verify_date`.
fn evaluate(
    chain: &[Vec<u8>],
    options: u32,
    policies: &[Policy],
    anchors: Option<&[Vec<u8>]>,
    anchors_only: bool,
    verify_date: Option<f64>,
) -> u32 {
    let Some((leaf, rest)) = chain.split_first() else {
        return result::FATAL;
    };
    let leaf = CertificateDer::from(leaf.as_slice());
    let Ok(end_entity) = webpki::EndEntityCert::try_from(&leaf) else {
        return result::FATAL;
    };
    let intermediates: Vec<_> = rest
        .iter()
        .map(|der| CertificateDer::from(der.as_slice()))
        .collect();
    let custom_ders: Vec<CertificateDer<'_>> = anchors
        .unwrap_or(&[])
        .iter()
        .map(|der| CertificateDer::from(der.as_slice()))
        .collect();
    let mut roots: Vec<TrustAnchor<'_>> = Vec::new();
    if !anchors_only || anchors.is_none() {
        roots.extend_from_slice(webpki_roots::TLS_SERVER_ROOTS);
    }
    for der in &custom_ders {
        if let Ok(anchor) = webpki::anchor_from_trusted_cert(der) {
            roots.push(anchor);
        }
    }
    let mut time = match verify_date {
        Some(secs) if secs >= 0.0 => {
            UnixTime::since_unix_epoch(std::time::Duration::from_secs_f64(secs))
        }
        _ => UnixTime::now(),
    };
    // An allowed expiry is honoured by asking again at the moment the expired
    // certificate was last valid - a few times, since each step back can land
    // before another certificate's start.
    let mut verified_chain = false;
    for _ in 0..4 {
        let verified = end_entity.verify_for_usage(
            webpki::ALL_VERIFICATION_ALGS,
            &roots,
            &intermediates,
            time,
            AnyUsage,
            None,
            None,
        );
        match verified {
            Ok(_) => {
                verified_chain = true;
                break;
            }
            Err(webpki::Error::CertExpired { not_after, .. })
                if options & (ALLOW_EXPIRED | ALLOW_EXPIRED_ROOT) != 0 =>
            {
                time = not_after;
            }
            Err(_) => return result::RECOVERABLE,
        }
    }
    if !verified_chain {
        return result::RECOVERABLE;
    }
    for policy in policies {
        if let Policy::Ssl {
            hostname: Some(host),
            ..
        } = policy
        {
            let Ok(server_name) = ServerName::try_from(host.as_str()) else {
                return result::RECOVERABLE;
            };
            if end_entity.verify_is_valid_for_subject_name(&server_name).is_err() {
                return result::RECOVERABLE;
            }
        }
    }
    result::UNSPECIFIED
}

/// `OSStatus SecTrustEvaluate(SecTrustRef, SecTrustResultType *)`.
///
/// # Safety
///
/// `trust` is null or a live object, and `out` is null or writable.
pub unsafe extern "C" fn SecTrustEvaluate(trust: CFTypeRef, out: *mut u32) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(Payload::Trust {
        chain,
        options,
        policies,
        anchors,
        anchors_only,
        verify_date,
        ..
    }) = (unsafe { payload(trust) })
    else {
        return PARAM;
    };
    let verdict = evaluate(
        chain,
        *options,
        policies,
        anchors.as_deref(),
        *anchors_only,
        *verify_date,
    );
    if !out.is_null() {
        // SAFETY: writable, per the caller.
        unsafe { out.write(verdict) };
    }
    SUCCESS
}

/// `int SecRandomCopyBytes(SecRandomRef, size_t, void *)`. The generator
/// argument is `kSecRandomDefault` - null - in every caller.
///
/// # Safety
///
/// `bytes` is writable for `count` bytes.
pub unsafe extern "C" fn SecRandomCopyBytes(_rnd: CFTypeRef, count: usize, bytes: *mut u8) -> i32 {
    if count == 0 {
        return 0;
    }
    if bytes.is_null() {
        return -1;
    }
    // SAFETY: the caller's guarantee.
    let buffer = unsafe { std::slice::from_raw_parts_mut(bytes, count) };
    match getrandom::fill(buffer) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

exports::exports! {
    functions {
        "SecCertificateCreateWithData" => SecCertificateCreateWithData,
        "SecCertificateCopySubjectSummary" => SecCertificateCopySubjectSummary,
        "SecPolicyCreateBasicX509" => SecPolicyCreateBasicX509,
        "SecPolicyCreateSSL" => SecPolicyCreateSSL,
        "SecTrustCreateWithCertificates" => SecTrustCreateWithCertificates,
        "SecTrustSetOptions" => SecTrustSetOptions,
        "SecTrustSetAnchorCertificates" => SecTrustSetAnchorCertificates,
        "SecTrustSetAnchorCertificatesOnly" => SecTrustSetAnchorCertificatesOnly,
        "SecTrustSetPolicies" => SecTrustSetPolicies,
        "SecTrustSetVerifyDate" => SecTrustSetVerifyDate,
        "SecTrustSetOCSPResponse" => SecTrustSetOCSPResponse,
        "SecTrustEvaluate" => SecTrustEvaluate,
        "SecRandomCopyBytes" => SecRandomCopyBytes,
        "SecTrustCopyAnchorCertificates" => SecTrustCopyAnchorCertificates,
        "SecTrustSettingsCopyCertificates" => SecTrustSettingsCopyCertificates,
        "SecTrustSettingsCopyTrustSettings" => SecTrustSettingsCopyTrustSettings,
        "SecPolicyCopyProperties" => SecPolicyCopyProperties,
        "SecCertificateCopyData" => SecCertificateCopyData,
        "SecCertificateGetData" => SecCertificateGetData,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every anchor reads back as the bytes it was made from, through both
    /// spellings of the question.
    #[test]
    fn anchors_read_back_as_their_der() {
        let mut array: CFTypeRef = std::ptr::null();
        assert_eq!(
            unsafe { SecTrustCopyAnchorCertificates(&mut array) },
            SUCCESS
        );
        let count = unsafe { corefoundation::api::CFArrayGetCount(array) };
        if count == 0 {
            // A host with no CA bundle, which is a host and not a failure.
            return;
        }
        let first = unsafe { corefoundation::api::CFArrayGetValueAtIndex(array, 0) };
        let data = unsafe { SecCertificateCopyData(first) };
        let length = unsafe { corefoundation::api::CFDataGetLength(data) } as usize;
        let mut cssm = (0usize, std::ptr::null::<u8>());
        assert_eq!(unsafe { SecCertificateGetData(first, &mut cssm) }, SUCCESS);
        assert_eq!(cssm.0, length);
        assert_eq!(host_anchors()[0].len(), length);
    }

    /// A certificate that chains to nothing: well formed, so it is accepted as a
    /// certificate, but evaluation must not call it trusted.
    #[test]
    fn a_self_signed_certificate_is_not_trusted() {
        objc::bootstrap();
        let der = self_signed();
        let data = data(&der);
        let mut trust = std::ptr::null();
        let mut verdict = 0;
        // SAFETY: objects this test made, and writable out-parameters.
        unsafe {
            let certificate = SecCertificateCreateWithData(std::ptr::null(), data);
            assert!(!certificate.is_null(), "a DER certificate is accepted");
            let policy = SecPolicyCreateBasicX509();
            assert_eq!(
                SecTrustCreateWithCertificates(certificate, policy, &mut trust),
                SUCCESS
            );
            assert_eq!(SecTrustSetOptions(trust, ALLOW_EXPIRED), SUCCESS);
            assert_eq!(SecTrustEvaluate(trust, &mut verdict), SUCCESS);
            assert_eq!(verdict, result::RECOVERABLE);
            for object in [trust, policy, certificate, data] {
                corefoundation::api::CFRelease(object);
            }
        }
    }

    #[test]
    fn bytes_that_are_not_a_certificate_make_no_certificate() {
        objc::bootstrap();
        let data = data(b"not a certificate");
        // SAFETY: a `CFData` this test made.
        unsafe {
            assert!(SecCertificateCreateWithData(std::ptr::null(), data).is_null());
            corefoundation::api::CFRelease(data);
        }
    }

    #[test]
    fn random_bytes_fill_the_buffer() {
        let mut buffer = [0u8; 64];
        // SAFETY: a writable buffer of the stated length.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), buffer.len(), buffer.as_mut_ptr()) },
            0
        );
        assert!(buffer.iter().any(|&b| b != 0));
    }

    /// A self-signed P-256 certificate, `CN=rosemary test`, valid for a century
    /// from its making so the test does not expire.
    fn self_signed() -> Vec<u8> {
        include_bytes!("testdata/self_signed.der").to_vec()
    }

    fn data(bytes: &[u8]) -> CFTypeRef {
        // SAFETY: a live slice of the stated length.
        unsafe {
            corefoundation::api::CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as _)
        }
    }

    #[test]
    fn certificate_summary_ssl_policy_and_trust_setters_work() {
        foundation::bootstrap();
        let raw = self_signed();
        let cf_data = data(&raw);
        let host = corefoundation::string::from_bytes(b"example.com", false);
        unsafe {
            let cert = SecCertificateCreateWithData(std::ptr::null(), cf_data);
            assert!(!cert.is_null());

            let summary = SecCertificateCopySubjectSummary(cert);
            assert!(!summary.is_null());
            let summary_bytes = corefoundation::string::as_string(summary).unwrap().utf8();
            assert_eq!(summary_bytes, b"rosetta3 test");

            let ssl = SecPolicyCreateSSL(1, host);
            assert!(!ssl.is_null());
            let props = SecPolicyCopyProperties(ssl);
            assert!(!props.is_null());

            let mut trust: CFTypeRef = std::ptr::null();
            assert_eq!(SecTrustCreateWithCertificates(cert, ssl, &mut trust), SUCCESS);
            assert!(!trust.is_null());

            let anchors = corefoundation::collections::new_array(
                &[cert],
                corefoundation::callbacks::Policy::from_type_callbacks(),
                false,
            );
            assert_eq!(SecTrustSetAnchorCertificates(trust, anchors), SUCCESS);
            assert_eq!(SecTrustSetAnchorCertificatesOnly(trust, 1), SUCCESS);
            assert_eq!(SecTrustSetPolicies(trust, ssl), SUCCESS);

            let date = foundation::timer::date_since_1970(1_750_000_000.0);
            assert_eq!(SecTrustSetVerifyDate(trust, date as CFTypeRef), SUCCESS);
            assert_eq!(SecTrustSetOCSPResponse(trust, cf_data), SUCCESS);

            let mut verdict = 0u32;
            assert_eq!(SecTrustEvaluate(trust, &mut verdict), SUCCESS);
            // Hostname "example.com" does not match CN=rosemary test -> recoverable failure.
            assert_eq!(verdict, result::RECOVERABLE);

            for o in [anchors, trust, props, ssl, summary, cert, host, cf_data] {
                corefoundation::api::CFRelease(o);
            }
        }
    }
}
