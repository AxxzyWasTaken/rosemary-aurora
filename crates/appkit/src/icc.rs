//! The ICC profile of the one colour space this runtime draws in, sRGB (see
//! `crate::color`), so a program that reads a screen's or a space's profile is
//! told what the pixels already are. Built here rather than shipped as a blob:
//! every value is a published sRGB constant, written out as an ICC v4 display
//! profile (ICC.1:2022).
//!
//! When a read-only macOS system root (`prefix::macos_sys_root()`) provides
//! real ColorSync `.icc` profiles under `/System/Library/ColorSync/Profiles/`,
//! those genuine profiles are served and cached in memory on first access,
//! falling back to the synthesized sRGB profile when absent.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

/// sRGB's primaries, adapted to the D50 profile connection space with the
/// Bradford transform, as every sRGB profile carries them.
const RED: [f64; 3] = [0.436066, 0.222488, 0.013916];
const GREEN: [f64; 3] = [0.385147, 0.716873, 0.097076];
const BLUE: [f64; 3] = [0.143066, 0.060608, 0.714096];

/// The PCS illuminant, which a v4 display profile also gives as its white.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];

/// The Bradford adaptation from sRGB's D65 white to D50, row by row.
const D65_TO_D50: [f64; 9] = [
    1.047882, 0.022918, -0.050217, //
    0.029586, 0.990478, -0.017075, //
    -0.009247, 0.015075, 0.751678,
];

/// IEC 61966-2-1's transfer function as ICC parametric curve type 3:
/// `Y = (aX + b)^g` for `X >= d`, else `Y = cX`, listed as g, a, b, c, d.
const SRGB_CURVE_FUNCTION: u16 = 3;
const SRGB_CURVE: [f64; 5] = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];

const DESCRIPTION: &str = "sRGB IEC61966-2.1";
const COPYRIGHT: &str = "No copyright, use freely";

const HEADER_LEN: usize = 128;
const TAG_ENTRY_LEN: usize = 12;
const VERSION_4_3: u32 = 0x0430_0000;

fn s15_fixed16(value: f64) -> [u8; 4] {
    ((value * 65536.0).round() as i32).to_be_bytes()
}

fn xyz_numbers(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|&v| s15_fixed16(v)).collect()
}

/// A tag's type signature and the four reserved bytes after it.
fn typed(signature: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [signature.as_slice(), &[0; 4], body].concat()
}

fn xyz(values: [f64; 3]) -> Vec<u8> {
    typed(b"XYZ ", &xyz_numbers(&values))
}

fn parametric_curve() -> Vec<u8> {
    let mut body = SRGB_CURVE_FUNCTION.to_be_bytes().to_vec();
    body.extend([0; 2]);
    body.extend(xyz_numbers(&SRGB_CURVE));
    typed(b"para", &body)
}

/// A one-record `multiLocalizedUnicodeType` in US English.
fn localized(text: &str) -> Vec<u8> {
    const RECORD_LEN: u32 = 12;
    const FIRST_RECORD: u32 = 16;
    let utf16: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
    let mut body = Vec::new();
    body.extend(1u32.to_be_bytes());
    body.extend(RECORD_LEN.to_be_bytes());
    body.extend(b"enUS");
    body.extend((utf16.len() as u32).to_be_bytes());
    body.extend((FIRST_RECORD + RECORD_LEN).to_be_bytes());
    body.extend(utf16);
    typed(b"mluc", &body)
}

/// The profile's bytes.
pub fn srgb_profile() -> Vec<u8> {
    let curve = parametric_curve();
    let tags: [(&[u8; 4], Vec<u8>); 10] = [
        (b"desc", localized(DESCRIPTION)),
        (b"cprt", localized(COPYRIGHT)),
        (b"wtpt", xyz(D50)),
        (b"chad", typed(b"sf32", &xyz_numbers(&D65_TO_D50))),
        (b"rXYZ", xyz(RED)),
        (b"gXYZ", xyz(GREEN)),
        (b"bXYZ", xyz(BLUE)),
        (b"rTRC", curve.clone()),
        (b"gTRC", curve.clone()),
        (b"bTRC", curve),
    ];

    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let mut data = Vec::new();
    let data_start = HEADER_LEN + 4 + tags.len() * TAG_ENTRY_LEN;
    for (signature, body) in &tags {
        // Every tag starts on a four-byte boundary.
        data.resize(data.len().next_multiple_of(4), 0);
        table.extend(*signature);
        table.extend(((data_start + data.len()) as u32).to_be_bytes());
        table.extend((body.len() as u32).to_be_bytes());
        data.extend(body);
    }

    let mut header = [0u8; HEADER_LEN];
    let total = HEADER_LEN + table.len() + data.len();
    header[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    header[8..12].copy_from_slice(&VERSION_4_3.to_be_bytes());
    header[12..16].copy_from_slice(b"mntr");
    header[16..20].copy_from_slice(b"RGB ");
    header[20..24].copy_from_slice(b"XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    header[40..44].copy_from_slice(b"APPL");
    header[68..80].copy_from_slice(&xyz_numbers(&D50));
    [header.as_slice(), &table, &data].concat()
}

/// Candidate ColorSync `.icc` filenames under
/// `/System/Library/ColorSync/Profiles/` for a `CGColorSpace` name and
/// component count.
pub fn profile_filenames_for_space(name: Option<&str>, components: usize) -> &'static [&'static str] {
    match name {
        Some(
            "kCGColorSpaceDisplayP3"
            | "kCGColorSpaceLinearDisplayP3"
            | "kCGColorSpaceExtendedDisplayP3"
            | "kCGColorSpaceExtendedLinearDisplayP3"
            | "kCGColorSpaceDisplayP3_HLG"
            | "kCGColorSpaceDisplayP3_PQ"
            | "kCGColorSpaceDisplayP3_PQ_EOTF",
        ) => &["Display P3.icc"],
        Some("kCGColorSpaceDCIP3") => &["DCI(P3) RGB.icc", "Display P3.icc"],
        Some(
            "kCGColorSpaceSRGB"
            | "kCGColorSpaceExtendedSRGB"
            | "kCGColorSpaceLinearSRGB"
            | "kCGColorSpaceExtendedLinearSRGB",
        ) => &["sRGB Profile.icc"],
        Some("kCGColorSpaceGenericRGB" | "kCGColorSpaceGenericRGBLinear") => {
            &["Generic RGB Profile.icc", "sRGB Profile.icc"]
        }
        Some(
            "kCGColorSpaceITUR_2020"
            | "kCGColorSpaceITUR_2020_sRGBGamma"
            | "kCGColorSpaceLinearITUR_2020"
            | "kCGColorSpaceExtendedITUR_2020"
            | "kCGColorSpaceExtendedLinearITUR_2020"
            | "kCGColorSpaceITUR_2020_PQ"
            | "kCGColorSpaceITUR_2020_PQ_EOTF"
            | "kCGColorSpaceITUR_2020_HLG"
            | "kCGColorSpaceITUR_2100_PQ"
            | "kCGColorSpaceITUR_2100_HLG",
        ) => &["ITU-2020.icc"],
        Some(
            "kCGColorSpaceITUR_709"
            | "kCGColorSpaceITUR_709_PQ"
            | "kCGColorSpaceITUR_709_HLG"
            | "kCGColorSpaceCoreMedia709",
        ) => &["ITU-709.icc"],
        Some("kCGColorSpaceAdobeRGB1998") => &["AdobeRGB1998.icc"],
        Some("kCGColorSpaceACESCGLinear") => &["ACESCG Linear.icc"],
        Some("kCGColorSpaceROMMRGB") => &["ROMM RGB.icc", "Display P3.icc"],
        Some(
            "kCGColorSpaceGenericGrayGamma2_2"
            | "kCGColorSpaceExtendedGray"
            | "kCGColorSpaceLinearGray"
            | "kCGColorSpaceExtendedLinearGray",
        ) => &["Generic Gray Gamma 2.2 Profile.icc"],
        Some("kCGColorSpaceGenericGray") => &[
            "Generic Gray Profile.icc",
            "Generic Gray Gamma 2.2 Profile.icc",
        ],
        Some("kCGColorSpaceGenericCMYK") => &["Generic CMYK Profile.icc"],
        Some("kCGColorSpaceGenericXYZ") => &["Generic XYZ Profile.icc"],
        Some("kCGColorSpaceGenericLab") => &["Generic Lab Profile.icc"],
        None => match components {
            1 => &["Generic Gray Gamma 2.2 Profile.icc"],
            4 => &["Generic CMYK Profile.icc"],
            _ => &["sRGB Profile.icc"],
        },
        Some(_) => match components {
            1 => &["Generic Gray Gamma 2.2 Profile.icc"],
            4 => &["Generic CMYK Profile.icc"],
            _ => &["sRGB Profile.icc"],
        },
    }
}

/// Basic ICC profile header check (`>= 128` bytes and `"acsp"` signature at
/// offset 36).
fn is_valid_icc(bytes: &[u8]) -> bool {
    bytes.len() >= HEADER_LEN && &bytes[36..40] == b"acsp"
}

/// Thread-safe in-memory cache of ColorSync `.icc` profiles loaded on demand
/// from a macOS system root.
#[derive(Default)]
struct ProfileCache {
    entries: RwLock<HashMap<&'static str, Option<Arc<[u8]>>>>,
}

impl ProfileCache {
    fn get_or_load(&self, sys_root: &Path, filename: &'static str) -> Option<Arc<[u8]>> {
        if let Some(hit) = self
            .entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(filename)
        {
            return hit.clone();
        }
        let path = sys_root
            .join("System/Library/ColorSync/Profiles")
            .join(filename);
        let loaded = std::fs::read(path)
            .ok()
            .filter(|bytes| is_valid_icc(bytes))
            .map(Arc::<[u8]>::from);
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(filename, loaded.clone());
        loaded
    }

    fn profile_for_space(
        &self,
        sys_root: Option<&Path>,
        name: Option<&str>,
        components: usize,
    ) -> Vec<u8> {
        if let Some(root) = sys_root {
            for &filename in profile_filenames_for_space(name, components) {
                if let Some(bytes) = self.get_or_load(root, filename) {
                    return bytes.to_vec();
                }
            }
        }
        srgb_profile()
    }
}

/// Return ICC profile bytes for the named (or device) `CGColorSpace`, serving
/// cached real macOS ColorSync `.icc` files when `prefix::macos_sys_root()` is
/// mounted and falling back to [`srgb_profile`] otherwise.
pub fn profile_for_space(name: Option<&str>, components: usize) -> Vec<u8> {
    static CACHE: OnceLock<ProfileCache> = OnceLock::new();
    let cache = CACHE.get_or_init(ProfileCache::default);
    cache.profile_for_space(prefix::macos_sys_root(), name, components)
}

/// Testable entry point for [`profile_for_space`] against an explicit macOS
/// system root.
#[cfg(test)]
pub(crate) fn profile_for_space_in(
    sys_root: Option<&Path>,
    name: Option<&str>,
    components: usize,
) -> Vec<u8> {
    let cache = ProfileCache::default();
    cache.profile_for_space(sys_root, name, components)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(bytes: &[u8], at: usize) -> u32 {
        u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn tag<'a>(profile: &'a [u8], signature: &[u8; 4]) -> &'a [u8] {
        let count = word(profile, HEADER_LEN) as usize;
        (0..count)
            .map(|i| HEADER_LEN + 4 + i * TAG_ENTRY_LEN)
            .find(|&entry| &profile[entry..entry + 4] == signature)
            .map(|entry| {
                let offset = word(profile, entry + 4) as usize;
                &profile[offset..offset + word(profile, entry + 8) as usize]
            })
            .expect("tag present")
    }

    #[test]
    fn the_srgb_profile_is_a_well_formed_v4_display_profile() {
        let profile = srgb_profile();
        assert_eq!(word(&profile, 0) as usize, profile.len());
        assert_eq!(&profile[36..40], b"acsp");
        assert_eq!(&profile[12..24], b"mntrRGB XYZ ");
        // The illuminant is the spec's exact D50 encoding.
        assert_eq!(
            &profile[68..80],
            &[0, 0, 0xf6, 0xd6, 0, 1, 0, 0, 0, 0, 0xd3, 0x2d]
        );

        let count = word(&profile, HEADER_LEN) as usize;
        for i in 0..count {
            let entry = HEADER_LEN + 4 + i * TAG_ENTRY_LEN;
            let (offset, len) = (word(&profile, entry + 4), word(&profile, entry + 8));
            assert_eq!(offset % 4, 0);
            assert!((offset + len) as usize <= profile.len());
        }
    }

    #[test]
    fn the_srgb_profile_carries_srgbs_primaries_and_curve() {
        let profile = srgb_profile();
        let red = tag(&profile, b"rXYZ");
        assert_eq!(&red[..4], b"XYZ ");
        assert_eq!(word(red, 8) as i32, 0x6fa2);

        let curve = tag(&profile, b"gTRC");
        assert_eq!(&curve[..4], b"para");
        assert_eq!(
            u16::from_be_bytes([curve[8], curve[9]]),
            SRGB_CURVE_FUNCTION
        );
        assert_eq!(word(curve, 12) as i32, 0x26666);

        let description = tag(&profile, b"desc");
        let text: Vec<u16> = description[28..]
            .chunks(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(String::from_utf16(&text).unwrap(), DESCRIPTION);
    }

    fn tagged_icc(marker: &[u8; 4]) -> Vec<u8> {
        let mut bytes = srgb_profile();
        // Store a distinct 4-byte marker in the unused device manufacturer field (offset 48..52).
        bytes[48..52].copy_from_slice(marker);
        bytes
    }

    #[test]
    fn loads_real_macos_colorsync_profiles_caches_them_and_falls_back_when_absent() {
        let root = std::env::temp_dir().join(format!("rosemary-icc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let profiles_dir = root.join("System/Library/ColorSync/Profiles");
        std::fs::create_dir_all(&profiles_dir).unwrap();

        let cases: &[(&str, &str, usize, [u8; 4])] = &[
            ("kCGColorSpaceDisplayP3", "Display P3.icc", 3, *b"DP3!"),
            ("kCGColorSpaceSRGB", "sRGB Profile.icc", 3, *b"SRGB"),
            ("kCGColorSpaceITUR_2020", "ITU-2020.icc", 3, *b"2020"),
            ("kCGColorSpaceITUR_709", "ITU-709.icc", 3, *b"0709"),
            ("kCGColorSpaceAdobeRGB1998", "AdobeRGB1998.icc", 3, *b"ADBE"),
            ("kCGColorSpaceACESCGLinear", "ACESCG Linear.icc", 3, *b"ACES"),
            (
                "kCGColorSpaceGenericGrayGamma2_2",
                "Generic Gray Gamma 2.2 Profile.icc",
                1,
                *b"GR22",
            ),
            (
                "kCGColorSpaceGenericCMYK",
                "Generic CMYK Profile.icc",
                4,
                *b"CMYK",
            ),
        ];

        for &(_, filename, _, marker) in cases {
            std::fs::write(profiles_dir.join(filename), tagged_icc(&marker)).unwrap();
        }

        let cache = ProfileCache::default();
        for &(name, _, components, marker) in cases {
            let loaded = cache.profile_for_space(Some(&root), Some(name), components);
            assert_eq!(&loaded[36..40], b"acsp");
            assert_eq!(&loaded[48..52], &marker, "wrong ICC loaded for {name}");
        }

        // Unnamed DeviceRGB / DeviceGray / DeviceCMYK also resolve to real profiles.
        assert_eq!(
            &cache.profile_for_space(Some(&root), None, 3)[48..52],
            b"SRGB"
        );
        assert_eq!(
            &cache.profile_for_space(Some(&root), None, 1)[48..52],
            b"GR22"
        );
        assert_eq!(
            &cache.profile_for_space(Some(&root), None, 4)[48..52],
            b"CMYK"
        );

        // Verify in-memory caching: removing Display P3.icc on disk still serves cached bytes.
        std::fs::remove_file(profiles_dir.join("Display P3.icc")).unwrap();
        assert_eq!(
            &cache.profile_for_space(Some(&root), Some("kCGColorSpaceDisplayP3"), 3)[48..52],
            b"DP3!"
        );

        // Corrupt / truncated ICC file falls back cleanly to synthetic sRGB profile.
        std::fs::write(profiles_dir.join("Display P3.icc"), b"corrupt").unwrap();
        assert_eq!(
            profile_for_space_in(Some(&root), Some("kCGColorSpaceDisplayP3"), 3),
            srgb_profile()
        );

        // Absent macOS sys root preserves existing synthetic sRGB fallback.
        assert_eq!(
            profile_for_space_in(None, Some("kCGColorSpaceDisplayP3"), 3),
            srgb_profile()
        );

        let _ = std::fs::remove_dir_all(root);
    }
}
