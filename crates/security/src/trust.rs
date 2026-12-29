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
use rustls_pki_types::{CertificateDer, UnixTime};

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

/// `kSecTrustSettingsDomainUser`: per-user trust settings, empty here.
const DOMAIN_USER: u32 = 0;
/// `kSecTrustSettingsDomainAdmin`: administrator trust settings, empty here.
const DOMAIN_ADMIN: u32 = 1;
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

enum Payload {
    Certificate(Vec<u8>),
    /// `SecPolicyCreateBasicX509`: a chain to a trusted root, no name and no
    /// extended key usage required.
    BasicX509,
    Trust {
        chain: Vec<Vec<u8>>,
        options: u32,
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
        if !(*body).payload.is_null() {
            drop(Box::from_raw((*body).payload));
            (*body).payload = std::ptr::null_mut();
        }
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
    if object.is_null()
        || corefoundation::base::is_opaque(object)
        || !unsafe { corefoundation::base::is_kind_of(object, class()) }
    {
        return None;
    }
    // SAFETY: a body of this class, whose payload lives as long as it does.
    let payload = unsafe { (*(object as *const Body)).payload };
    (!payload.is_null()).then(|| unsafe { &mut *payload })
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
    if data.is_null() || corefoundation::base::is_opaque(data) {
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
    if certificates.is_null() {
        return PARAM;
    }
    match domain {
        DOMAIN_USER | DOMAIN_ADMIN => NO_TRUST_SETTINGS,
        // SAFETY: as the caller states.
        DOMAIN_SYSTEM => unsafe { SecTrustCopyAnchorCertificates(certificates) },
        _ => PARAM,
    }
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
    match domain {
        DOMAIN_USER | DOMAIN_ADMIN => return ITEM_NOT_FOUND,
        DOMAIN_SYSTEM => {}
        _ => return PARAM,
    }
    if !host_anchors().iter().any(|anchor| anchor == der) {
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

/// `CFDictionaryRef SecPolicyCopyProperties(SecPolicyRef)`: the policy's OID,
/// for the one policy there is.
///
/// # Safety
///
/// `policy` is null or an object.
pub unsafe extern "C" fn SecPolicyCopyProperties(policy: CFTypeRef) -> CFTypeRef {
    // SAFETY: as the caller states.
    if !matches!(unsafe { payload(policy) }, Some(Payload::BasicX509)) {
        return std::ptr::null();
    }
    let key = foundation::notification::name_object(POLICY_OID) as CFTypeRef;
    let oid = foundation::notification::name_object(POLICY_APPLE_X509_BASIC) as CFTypeRef;
    corefoundation::collections::new_dictionary(
        &[(key, oid)],
        corefoundation::callbacks::Policy::from_key_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    )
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

/// `SecPolicyRef SecPolicyCreateBasicX509(void)`.
///
/// # Safety
///
/// None beyond being called as the C function it is.
pub unsafe extern "C" fn SecPolicyCreateBasicX509() -> CFTypeRef {
    new(Payload::BasicX509)
}

/// `OSStatus SecTrustCreateWithCertificates(CFTypeRef certificates, CFTypeRef
/// policies, SecTrustRef *trust)`.
///
/// `certificates` is one certificate or an array, the leaf first. Only the
/// basic X.509 policy is known; any other is refused rather than evaluated as
/// if it were that one.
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
    if chain.is_empty() {
        return PARAM;
    }
    // SAFETY: the caller's guarantee.
    for policy in unsafe { one_or_many(policies) } {
        // SAFETY: as above.
        if !matches!(unsafe { payload(policy) }, Some(Payload::BasicX509)) {
            eprintln!(
                "rosemary: security: SecTrustCreateWithCertificates: only the basic X.509 policy is supported"
            );
            return PARAM;
        }
    }
    // SAFETY: writable, checked above.
    unsafe { trust.write(new(Payload::Trust { chain, options: 0 })) };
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

/// The basic policy's extended key usage check, which is none: a certificate
/// restricted to some purpose is still a valid X.509 certificate.
struct AnyUsage;

impl webpki::ExtendedKeyUsageValidator for AnyUsage {
    fn validate(&self, _iter: webpki::KeyPurposeIdIter<'_, '_>) -> Result<(), webpki::Error> {
        Ok(())
    }
}

/// Evaluate `chain` (leaf first) against the built-in roots under `options`.
///
/// FIXME (ACCURACY): the anchors are Mozilla's root program (`webpki-roots`),
/// not the keychain's. The two sets largely agree for public servers; a root
/// only Apple ships is untrusted here.
fn evaluate(chain: &[Vec<u8>], options: u32) -> u32 {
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
    let mut time = UnixTime::now();
    // An allowed expiry is honoured by asking again at the moment the expired
    // certificate was last valid - a few times, since each step back can land
    // before another certificate's start.
    for _ in 0..4 {
        let verified = end_entity.verify_for_usage(
            webpki::ALL_VERIFICATION_ALGS,
            webpki_roots::TLS_SERVER_ROOTS,
            &intermediates,
            time,
            AnyUsage,
            None,
            None,
        );
        match verified {
            Ok(_) => return result::UNSPECIFIED,
            Err(webpki::Error::CertExpired { not_after, .. })
                if options & (ALLOW_EXPIRED | ALLOW_EXPIRED_ROOT) != 0 =>
            {
                time = not_after;
            }
            Err(_) => return result::RECOVERABLE,
        }
    }
    result::RECOVERABLE
}

/// `OSStatus SecTrustEvaluate(SecTrustRef, SecTrustResultType *)`.
///
/// # Safety
///
/// `trust` is null or a live object, and `out` is null or writable.
pub unsafe extern "C" fn SecTrustEvaluate(trust: CFTypeRef, out: *mut u32) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(Payload::Trust { chain, options }) = (unsafe { payload(trust) }) else {
        return PARAM;
    };
    let verdict = evaluate(chain, *options);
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
        "SecPolicyCreateBasicX509" => SecPolicyCreateBasicX509,
        "SecTrustCreateWithCertificates" => SecTrustCreateWithCertificates,
        "SecTrustSetOptions" => SecTrustSetOptions,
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

    /// Owned CoreFoundation reference released on drop, even if an assertion fails.
    struct Owned(CFTypeRef);

    impl Owned {
        fn new(object: CFTypeRef) -> Self {
            Self(object)
        }

        fn as_raw(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `Owned` holds one caller-owned reference.
                unsafe { corefoundation::api::CFRelease(self.0) };
            }
        }
    }

    /// Opaque CoreFoundation handle unregistered on drop so tests leave no stale entries.
    struct OpaqueHandle(Box<u8>);

    impl OpaqueHandle {
        fn new() -> Self {
            let marker = Box::new(0x55_u8);
            corefoundation::base::note_opaque((&raw const *marker).cast());
            Self(marker)
        }

        fn as_raw(&self) -> CFTypeRef {
            (&raw const *self.0).cast()
        }
    }

    impl Drop for OpaqueHandle {
        fn drop(&mut self) {
            corefoundation::base::forget_opaque(self.as_raw());
        }
    }

    /// Non-null sentinel pointer for checking that out-parameters stay untouched on error.
    fn sentinel_ref() -> CFTypeRef {
        0x1234_usize as CFTypeRef
    }

    /// A self-signed P-256 certificate, `CN=rosemary test`, valid for a century
    /// from its making so the test does not expire.
    fn self_signed() -> Vec<u8> {
        include_bytes!("testdata/self_signed.der").to_vec()
    }

    fn data(bytes: &[u8]) -> Owned {
        objc::bootstrap();
        // SAFETY: a live slice of the stated length.
        Owned::new(unsafe {
            corefoundation::api::CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as _)
        })
    }

    fn text(value: &str) -> Owned {
        objc::bootstrap();
        Owned::new(corefoundation::string::from_bytes(value.as_bytes(), false))
    }

    fn cf_array(items: &[CFTypeRef]) -> Owned {
        objc::bootstrap();
        Owned::new(corefoundation::collections::new_array(
            items,
            corefoundation::callbacks::Policy::from_type_callbacks(),
            false,
        ))
    }

    /// Array with null callbacks so tests can store null or bogus pointers as elements.
    fn raw_cf_array(items: &[CFTypeRef]) -> Owned {
        objc::bootstrap();
        Owned::new(corefoundation::collections::new_array(
            items,
            corefoundation::callbacks::Policy::NONE,
            false,
        ))
    }

    fn self_signed_certificate() -> Owned {
        let der = data(&self_signed());
        // SAFETY: a `CFData` this test made.
        let cert =
            Owned::new(unsafe { SecCertificateCreateWithData(std::ptr::null(), der.as_raw()) });
        assert!(!cert.as_raw().is_null(), "a DER certificate is accepted");
        cert
    }

    fn basic_policy() -> Owned {
        objc::bootstrap();
        // SAFETY: no arguments.
        let policy = Owned::new(unsafe { SecPolicyCreateBasicX509() });
        assert!(!policy.as_raw().is_null());
        policy
    }

    fn trust_for(certificates: CFTypeRef, policies: CFTypeRef) -> Owned {
        let mut trust = std::ptr::null();
        // SAFETY: live objects (or null) and a writable out-parameter.
        assert_eq!(
            unsafe { SecTrustCreateWithCertificates(certificates, policies, &mut trust) },
            SUCCESS
        );
        assert!(!trust.is_null());
        Owned::new(trust)
    }

    /// Every anchor reads back as the bytes it was made from, through both
    /// spellings of the question.
    #[test]
    fn anchors_read_back_as_their_der() {
        let mut array: CFTypeRef = std::ptr::null();
        // SAFETY: a writable out-parameter.
        assert_eq!(
            unsafe { SecTrustCopyAnchorCertificates(&mut array) },
            SUCCESS
        );
        let array = Owned::new(array);
        // SAFETY: the `CFArray` returned above.
        let count = unsafe { corefoundation::api::CFArrayGetCount(array.as_raw()) };
        assert_eq!(count as usize, host_anchors().len());
        if count == 0 {
            // A host with no CA bundle, which is a host and not a failure.
            return;
        }
        // SAFETY: index 0 is in range, and `first` is a certificate owned by `array`.
        unsafe {
            let first = corefoundation::api::CFArrayGetValueAtIndex(array.as_raw(), 0);
            let copied = Owned::new(SecCertificateCopyData(first));
            assert!(!copied.as_raw().is_null());
            let length = corefoundation::api::CFDataGetLength(copied.as_raw()) as usize;
            let bytes = std::slice::from_raw_parts(
                corefoundation::api::CFDataGetBytePtr(copied.as_raw()),
                length,
            );
            let mut cssm = (0usize, std::ptr::null::<u8>());
            assert_eq!(SecCertificateGetData(first, &mut cssm), SUCCESS);
            assert_eq!(cssm.0, length);
            assert_eq!(
                std::slice::from_raw_parts(cssm.1, cssm.0),
                host_anchors()[0]
            );
            assert_eq!(bytes, host_anchors()[0]);
        }
    }

    #[test]
    fn anchor_certificates_rejects_null_out_parameter() {
        // SAFETY: null out-parameter is explicitly allowed and rejected.
        assert_eq!(
            unsafe { SecTrustCopyAnchorCertificates(std::ptr::null_mut()) },
            PARAM
        );
    }

    #[test]
    fn certificate_creation_rejects_null_wrong_type_empty_and_malformed_data() {
        objc::bootstrap();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();
        let opaque = OpaqueHandle::new();
        let string = text("not data");
        let policy = basic_policy();
        let empty = data(&[]);
        let garbage = data(b"not a certificate");
        let der = self_signed();
        let truncated = data(&der[..der.len() - 1]);
        let mut with_trailing = der.clone();
        with_trailing.push(0x00);
        let trailing = data(&with_trailing);

        for bad in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            policy.as_raw(),
            empty.as_raw(),
            garbage.as_raw(),
            truncated.as_raw(),
            trailing.as_raw(),
        ] {
            // SAFETY: null, opaque, bogus-isa, or live CF objects owned by this test.
            assert!(unsafe { SecCertificateCreateWithData(std::ptr::null(), bad) }.is_null());
        }
    }

    #[test]
    fn certificate_round_trips_der_through_copy_data_and_get_data() {
        let der = self_signed();
        let input = data(&der);
        // SAFETY: default allocator singleton and a live `CFData`.
        let cert = Owned::new(unsafe {
            SecCertificateCreateWithData(
                corefoundation::api::CFAllocatorGetDefault(),
                input.as_raw(),
            )
        });
        assert!(!cert.as_raw().is_null());

        let mut cssm = (0usize, std::ptr::null::<u8>());
        // SAFETY: live certificate and writable out-parameter.
        assert_eq!(
            unsafe { SecCertificateGetData(cert.as_raw(), &mut cssm) },
            SUCCESS
        );
        assert!(!cssm.1.is_null());
        // SAFETY: pointer is valid for `cssm.0` bytes while `cert` is alive.
        assert_eq!(unsafe { std::slice::from_raw_parts(cssm.1, cssm.0) }, der);

        // SAFETY: live certificate.
        let copied = Owned::new(unsafe { SecCertificateCopyData(cert.as_raw()) });
        assert!(!copied.as_raw().is_null());
        drop(cert);

        // SAFETY: `copied` owns its own copy of the DER bytes after `cert` is released.
        unsafe {
            let length = corefoundation::api::CFDataGetLength(copied.as_raw()) as usize;
            let bytes = std::slice::from_raw_parts(
                corefoundation::api::CFDataGetBytePtr(copied.as_raw()),
                length,
            );
            assert_eq!(bytes, der);
        }
    }

    #[test]
    fn certificate_accessors_reject_null_invalid_and_wrong_object_types() {
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let trust = trust_for(cert.as_raw(), policy.as_raw());
        let string = text("not a certificate");
        let raw_data = data(&self_signed());
        let opaque = OpaqueHandle::new();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();

        let sentinel = (999usize, 0x1234_usize as *const u8);
        for bad in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            raw_data.as_raw(),
            policy.as_raw(),
            trust.as_raw(),
        ] {
            // SAFETY: null, opaque, bogus-isa, or live CF objects owned by this test.
            unsafe {
                assert!(SecCertificateCopyData(bad).is_null());
                let mut cssm = sentinel;
                assert_eq!(SecCertificateGetData(bad, &mut cssm), PARAM);
                assert_eq!(cssm, sentinel);
            }
        }

        // SAFETY: valid certificate with null out-parameter, and both null.
        assert_eq!(
            unsafe { SecCertificateGetData(cert.as_raw(), std::ptr::null_mut()) },
            PARAM
        );
        assert_eq!(
            unsafe { SecCertificateGetData(std::ptr::null(), std::ptr::null_mut()) },
            PARAM
        );
    }

    #[test]
    fn policy_copy_properties_returns_basic_x509_oid_and_rejects_invalid_handles() {
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let trust = trust_for(cert.as_raw(), policy.as_raw());
        let string = text("not a policy");
        let opaque = OpaqueHandle::new();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();

        for bad in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            cert.as_raw(),
            trust.as_raw(),
        ] {
            // SAFETY: null, opaque, bogus-isa, or live CF objects owned by this test.
            assert!(unsafe { SecPolicyCopyProperties(bad) }.is_null());
        }

        // SAFETY: live basic X.509 policy.
        let props = Owned::new(unsafe { SecPolicyCopyProperties(policy.as_raw()) });
        assert!(!props.as_raw().is_null());

        let fresh_key = text(POLICY_OID);
        let missing_key = text("SecPolicyClient");
        let interned_key = foundation::notification::name_object(POLICY_OID) as CFTypeRef;
        let interned_oid =
            foundation::notification::name_object(POLICY_APPLE_X509_BASIC) as CFTypeRef;
        // SAFETY: live `CFDictionary` and `CFString` keys owned by this test.
        unsafe {
            assert_eq!(
                corefoundation::api::CFGetTypeID(props.as_raw()),
                corefoundation::api::CFDictionaryGetTypeID()
            );
            assert_eq!(corefoundation::api::CFDictionaryGetCount(props.as_raw()), 1);
            let value = corefoundation::api::CFDictionaryGetValue(props.as_raw(), interned_key);
            assert_eq!(value, interned_oid);
            let by_equal_key =
                corefoundation::api::CFDictionaryGetValue(props.as_raw(), fresh_key.as_raw());
            assert_eq!(by_equal_key, interned_oid);
            let oid_text = corefoundation::string::as_string(by_equal_key).expect("an OID string");
            assert_eq!(oid_text.utf8(), POLICY_APPLE_X509_BASIC.as_bytes());
            assert!(
                corefoundation::api::CFDictionaryGetValue(props.as_raw(), missing_key.as_raw())
                    .is_null()
            );
        }
    }

    #[test]
    fn trust_create_accepts_single_cert_array_chains_and_basic_x509_policies() {
        let der = self_signed();
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let single_cert_array = cf_array(&[cert.as_raw()]);
        let chain_array = cf_array(&[cert.as_raw(), cert.as_raw()]);
        let empty_policies = cf_array(&[]);
        let single_policy_array = cf_array(&[policy.as_raw()]);
        let multi_policy_array = cf_array(&[policy.as_raw(), policy.as_raw()]);

        for (certs, policies, expected_len) in [
            (cert.as_raw(), std::ptr::null(), 1usize),
            (cert.as_raw(), empty_policies.as_raw(), 1),
            (cert.as_raw(), policy.as_raw(), 1),
            (cert.as_raw(), single_policy_array.as_raw(), 1),
            (cert.as_raw(), multi_policy_array.as_raw(), 1),
            (single_cert_array.as_raw(), policy.as_raw(), 1),
            (chain_array.as_raw(), std::ptr::null(), 2),
            (chain_array.as_raw(), single_policy_array.as_raw(), 2),
        ] {
            let trust = trust_for(certs, policies);
            // SAFETY: `trust` is a live `SecTrustRef` created above.
            match unsafe { payload(trust.as_raw()) } {
                Some(Payload::Trust { chain, options }) => {
                    assert_eq!(chain.len(), expected_len);
                    assert!(chain.iter().all(|item| item == &der));
                    assert_eq!(*options, 0);
                }
                _ => panic!("expected Payload::Trust"),
            }
        }

        // Verify distinct certificates keep leaf-first order when an anchor is available.
        let mut anchors = std::ptr::null();
        // SAFETY: writable out-parameter.
        assert_eq!(
            unsafe { SecTrustCopyAnchorCertificates(&mut anchors) },
            SUCCESS
        );
        let anchors = Owned::new(anchors);
        // SAFETY: `CFArray` returned above.
        if unsafe { corefoundation::api::CFArrayGetCount(anchors.as_raw()) } > 0 {
            // SAFETY: index 0 is in range; element is borrowed from `anchors`.
            let anchor =
                unsafe { corefoundation::api::CFArrayGetValueAtIndex(anchors.as_raw(), 0) };
            let ordered = cf_array(&[cert.as_raw(), anchor]);
            let trust = trust_for(ordered.as_raw(), policy.as_raw());
            // SAFETY: `trust` is a live `SecTrustRef` created above.
            match unsafe { payload(trust.as_raw()) } {
                Some(Payload::Trust { chain, .. }) => {
                    assert_eq!(chain.len(), 2);
                    assert_eq!(chain[0], der);
                    assert_eq!(chain[1], host_anchors()[0]);
                }
                _ => panic!("expected Payload::Trust"),
            }
        }
    }

    #[test]
    fn trust_create_rejects_invalid_certificates_policies_and_out_parameter() {
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let trust = trust_for(cert.as_raw(), policy.as_raw());
        let string = text("wrong type");
        let opaque = OpaqueHandle::new();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();

        let empty_array = cf_array(&[]);
        let mixed_certs = cf_array(&[cert.as_raw(), policy.as_raw()]);
        let string_in_certs = cf_array(&[cert.as_raw(), string.as_raw()]);
        let null_in_certs = raw_cf_array(&[cert.as_raw(), std::ptr::null()]);
        let nested_certs = cf_array(&[cf_array(&[cert.as_raw()]).as_raw()]);
        let mixed_policies = cf_array(&[policy.as_raw(), cert.as_raw()]);
        let string_in_policies = cf_array(&[policy.as_raw(), string.as_raw()]);
        let null_in_policies = raw_cf_array(&[policy.as_raw(), std::ptr::null()]);

        // SAFETY: null out-parameter is rejected before writing.
        assert_eq!(
            unsafe {
                SecTrustCreateWithCertificates(cert.as_raw(), policy.as_raw(), std::ptr::null_mut())
            },
            PARAM
        );

        let sentinel = sentinel_ref();
        for bad_certs in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            policy.as_raw(),
            trust.as_raw(),
            empty_array.as_raw(),
            mixed_certs.as_raw(),
            string_in_certs.as_raw(),
            null_in_certs.as_raw(),
            nested_certs.as_raw(),
        ] {
            let mut out = sentinel;
            // SAFETY: valid policy, rejected certificate input, and writable out-parameter.
            assert_eq!(
                unsafe { SecTrustCreateWithCertificates(bad_certs, policy.as_raw(), &mut out) },
                PARAM
            );
            assert_eq!(out, sentinel);
        }

        for bad_policies in [
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            cert.as_raw(),
            trust.as_raw(),
            mixed_policies.as_raw(),
            string_in_policies.as_raw(),
            null_in_policies.as_raw(),
        ] {
            let mut out = sentinel;
            // SAFETY: valid certificate, rejected policy input, and writable out-parameter.
            assert_eq!(
                unsafe { SecTrustCreateWithCertificates(cert.as_raw(), bad_policies, &mut out) },
                PARAM
            );
            assert_eq!(out, sentinel);
        }
    }

    #[test]
    fn trust_set_options_updates_flags_and_rejects_non_trust_handles() {
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let trust = trust_for(cert.as_raw(), policy.as_raw());
        let string = text("not a trust");
        let opaque = OpaqueHandle::new();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();

        for bad in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            cert.as_raw(),
            policy.as_raw(),
        ] {
            // SAFETY: null, opaque, bogus-isa, or live CF objects owned by this test.
            assert_eq!(unsafe { SecTrustSetOptions(bad, ALLOW_EXPIRED) }, PARAM);
        }

        for flags in [
            ALLOW_EXPIRED,
            ALLOW_EXPIRED_ROOT,
            ALLOW_EXPIRED | ALLOW_EXPIRED_ROOT,
            0,
        ] {
            // SAFETY: live `SecTrustRef` owned by this test.
            assert_eq!(
                unsafe { SecTrustSetOptions(trust.as_raw(), flags) },
                SUCCESS
            );
            // SAFETY: inspecting the same live `SecTrustRef`.
            match unsafe { payload(trust.as_raw()) } {
                Some(Payload::Trust { options, .. }) => assert_eq!(*options, flags),
                _ => panic!("expected Payload::Trust"),
            }
        }
    }

    /// A certificate that chains to nothing: well formed, so it is accepted as a
    /// certificate, but evaluation must not call it trusted.
    #[test]
    fn a_self_signed_certificate_is_not_trusted() {
        let certificate = self_signed_certificate();
        let policy = basic_policy();
        let trust = trust_for(certificate.as_raw(), policy.as_raw());
        let mut verdict = 0;
        // SAFETY: live trust object and writable out-parameter.
        unsafe {
            assert_eq!(SecTrustSetOptions(trust.as_raw(), ALLOW_EXPIRED), SUCCESS);
            assert_eq!(SecTrustEvaluate(trust.as_raw(), &mut verdict), SUCCESS);
            assert_eq!(verdict, result::RECOVERABLE);
        }
    }

    #[test]
    fn trust_evaluate_handles_chains_null_verdict_and_invalid_handles() {
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let chain = cf_array(&[cert.as_raw(), cert.as_raw()]);
        let trust = trust_for(chain.as_raw(), policy.as_raw());
        let string = text("not a trust");
        let opaque = OpaqueHandle::new();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();

        let sentinel = 0xdead_beef_u32;
        for bad in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            cert.as_raw(),
            policy.as_raw(),
        ] {
            let mut verdict = sentinel;
            // SAFETY: rejected trust handle and writable out-parameter.
            assert_eq!(unsafe { SecTrustEvaluate(bad, &mut verdict) }, PARAM);
            assert_eq!(verdict, sentinel);
        }

        // SAFETY: invalid handle with null verdict still returns `PARAM`.
        assert_eq!(
            unsafe { SecTrustEvaluate(std::ptr::null(), std::ptr::null_mut()) },
            PARAM
        );
        assert_eq!(
            unsafe { SecTrustEvaluate(policy.as_raw(), std::ptr::null_mut()) },
            PARAM
        );

        // SAFETY: live `SecTrustRef`; null out-parameter is allowed.
        assert_eq!(
            unsafe { SecTrustEvaluate(trust.as_raw(), std::ptr::null_mut()) },
            SUCCESS
        );

        let mut verdict = 0;
        // SAFETY: live `SecTrustRef` and writable out-parameter.
        unsafe {
            assert_eq!(
                SecTrustSetOptions(trust.as_raw(), ALLOW_EXPIRED | ALLOW_EXPIRED_ROOT),
                SUCCESS
            );
            assert_eq!(SecTrustEvaluate(trust.as_raw(), &mut verdict), SUCCESS);
            assert_eq!(verdict, result::RECOVERABLE);
        }
    }

    #[test]
    fn evaluate_reports_fatal_for_empty_or_malformed_chains() {
        let der = self_signed();
        assert_eq!(evaluate(&[], 0), result::FATAL);
        assert_eq!(evaluate(&[b"not a certificate".to_vec()], 0), result::FATAL);
        assert_eq!(evaluate(&[der[..der.len() - 1].to_vec()], 0), result::FATAL);
        assert_eq!(evaluate(std::slice::from_ref(&der), 0), result::RECOVERABLE);
        assert_eq!(
            evaluate(&[der.clone(), der], ALLOW_EXPIRED | ALLOW_EXPIRED_ROOT),
            result::RECOVERABLE
        );
    }

    #[test]
    fn trust_settings_copy_certificates_checks_out_param_and_domains() {
        for domain in [
            DOMAIN_USER,
            DOMAIN_ADMIN,
            DOMAIN_SYSTEM,
            DOMAIN_SYSTEM + 1,
            u32::MAX,
        ] {
            // SAFETY: null out-parameter must return `PARAM` for every domain.
            assert_eq!(
                unsafe { SecTrustSettingsCopyCertificates(domain, std::ptr::null_mut()) },
                PARAM
            );
        }

        let sentinel = sentinel_ref();
        for domain in [DOMAIN_USER, DOMAIN_ADMIN] {
            let mut out = sentinel;
            // SAFETY: writable out-parameter.
            assert_eq!(
                unsafe { SecTrustSettingsCopyCertificates(domain, &mut out) },
                NO_TRUST_SETTINGS
            );
            assert_eq!(out, sentinel);
        }

        for domain in [DOMAIN_SYSTEM + 1, u32::MAX] {
            let mut out = sentinel;
            // SAFETY: writable out-parameter.
            assert_eq!(
                unsafe { SecTrustSettingsCopyCertificates(domain, &mut out) },
                PARAM
            );
            assert_eq!(out, sentinel);
        }

        let mut certs = std::ptr::null();
        // SAFETY: writable out-parameter.
        assert_eq!(
            unsafe { SecTrustSettingsCopyCertificates(DOMAIN_SYSTEM, &mut certs) },
            SUCCESS
        );
        let certs = Owned::new(certs);
        assert!(!certs.as_raw().is_null());
        // SAFETY: `CFArray` returned above.
        assert_eq!(
            unsafe { corefoundation::api::CFArrayGetCount(certs.as_raw()) } as usize,
            host_anchors().len()
        );
    }

    #[test]
    fn trust_settings_copy_trust_settings_checks_handles_domains_and_anchors() {
        let cert = self_signed_certificate();
        let policy = basic_policy();
        let trust = trust_for(cert.as_raw(), policy.as_raw());
        let string = text("not a certificate");
        let opaque = OpaqueHandle::new();
        let mut bogus = 0_u64;
        let invalid = (&raw mut bogus).cast::<c_void>();

        for domain in [DOMAIN_USER, DOMAIN_ADMIN, DOMAIN_SYSTEM, DOMAIN_SYSTEM + 1] {
            // SAFETY: null out-parameter returns `PARAM` regardless of domain.
            assert_eq!(
                unsafe {
                    SecTrustSettingsCopyTrustSettings(cert.as_raw(), domain, std::ptr::null_mut())
                },
                PARAM
            );
        }

        let sentinel = sentinel_ref();
        for bad in [
            std::ptr::null(),
            invalid,
            opaque.as_raw(),
            string.as_raw(),
            policy.as_raw(),
            trust.as_raw(),
        ] {
            let mut out = sentinel;
            // SAFETY: rejected certificate handle and writable out-parameter.
            assert_eq!(
                unsafe { SecTrustSettingsCopyTrustSettings(bad, DOMAIN_SYSTEM, &mut out) },
                PARAM
            );
            assert_eq!(out, sentinel);
        }

        for domain in [DOMAIN_USER, DOMAIN_ADMIN, DOMAIN_SYSTEM] {
            let mut out = sentinel;
            // SAFETY: non-anchor certificate and writable out-parameter.
            assert_eq!(
                unsafe { SecTrustSettingsCopyTrustSettings(cert.as_raw(), domain, &mut out) },
                ITEM_NOT_FOUND
            );
            assert_eq!(out, sentinel);
        }

        for domain in [DOMAIN_SYSTEM + 1, u32::MAX] {
            let mut out = sentinel;
            // SAFETY: valid certificate, out-of-range domain, and writable out-parameter.
            assert_eq!(
                unsafe { SecTrustSettingsCopyTrustSettings(cert.as_raw(), domain, &mut out) },
                PARAM
            );
            assert_eq!(out, sentinel);
        }

        let mut anchors = std::ptr::null();
        // SAFETY: writable out-parameter.
        assert_eq!(
            unsafe { SecTrustCopyAnchorCertificates(&mut anchors) },
            SUCCESS
        );
        let anchors = Owned::new(anchors);
        // SAFETY: `CFArray` returned above.
        if unsafe { corefoundation::api::CFArrayGetCount(anchors.as_raw()) } == 0 {
            return;
        }
        // SAFETY: index 0 is in range; element is borrowed from `anchors`.
        let anchor = unsafe { corefoundation::api::CFArrayGetValueAtIndex(anchors.as_raw(), 0) };

        let mut settings = std::ptr::null();
        // SAFETY: system root in system domain returns an empty settings array.
        assert_eq!(
            unsafe { SecTrustSettingsCopyTrustSettings(anchor, DOMAIN_SYSTEM, &mut settings) },
            SUCCESS
        );
        let settings = Owned::new(settings);
        assert!(!settings.as_raw().is_null());
        // SAFETY: `CFArray` returned above.
        assert_eq!(
            unsafe { corefoundation::api::CFArrayGetCount(settings.as_raw()) },
            0
        );

        // Matching is by DER content, not handle identity.
        let anchor_data = data(&host_anchors()[0]);
        // SAFETY: live `CFData` holding the host anchor's DER bytes.
        let recreated = Owned::new(unsafe {
            SecCertificateCreateWithData(std::ptr::null(), anchor_data.as_raw())
        });
        if !recreated.as_raw().is_null() {
            let mut copied_settings = std::ptr::null();
            // SAFETY: live certificate and writable out-parameter.
            assert_eq!(
                unsafe {
                    SecTrustSettingsCopyTrustSettings(
                        recreated.as_raw(),
                        DOMAIN_SYSTEM,
                        &mut copied_settings,
                    )
                },
                SUCCESS
            );
            let copied_settings = Owned::new(copied_settings);
            // SAFETY: `CFArray` returned above.
            assert_eq!(
                unsafe { corefoundation::api::CFArrayGetCount(copied_settings.as_raw()) },
                0
            );
        }

        for domain in [DOMAIN_USER, DOMAIN_ADMIN] {
            let mut out = sentinel;
            // SAFETY: system root has no trust settings in user/admin domains.
            assert_eq!(
                unsafe { SecTrustSettingsCopyTrustSettings(anchor, domain, &mut out) },
                ITEM_NOT_FOUND
            );
            assert_eq!(out, sentinel);
        }

        let mut out = sentinel;
        // SAFETY: out-of-range domain returns `PARAM` even for a system root.
        assert_eq!(
            unsafe { SecTrustSettingsCopyTrustSettings(anchor, DOMAIN_SYSTEM + 1, &mut out) },
            PARAM
        );
        assert_eq!(out, sentinel);
    }

    #[test]
    fn random_bytes_handles_zero_length_null_buffer_and_non_zero_output() {
        // SAFETY: zero length never dereferences the buffer pointer.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), 0, std::ptr::null_mut()) },
            0
        );

        let mut untouched = [0xA5_u8; 16];
        // SAFETY: zero length leaves the provided buffer intact.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), 0, untouched.as_mut_ptr()) },
            0
        );
        assert_eq!(untouched, [0xA5_u8; 16]);

        // SAFETY: null buffer with non-zero length is rejected.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), 16, std::ptr::null_mut()) },
            -1
        );

        let mut single = [0u8; 1];
        // SAFETY: writable 1-byte buffer.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), single.len(), single.as_mut_ptr()) },
            0
        );

        let mut first = [0u8; 64];
        let mut second = [0u8; 64];
        // SAFETY: two writable 64-byte buffers.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), first.len(), first.as_mut_ptr()) },
            0
        );
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), second.len(), second.as_mut_ptr()) },
            0
        );
        assert!(first.iter().any(|&b| b != 0));
        assert_ne!(first, second);
    }
}
