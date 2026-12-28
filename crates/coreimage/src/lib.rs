use std::ffi::{CStr, c_void};

use objc::object::Id;
use objc::sel::Sel;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CGRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

const CLASSES: &[&CStr] = &[
    c"CIContext",
    c"CIImage",
    c"CIFilter",
    c"CIColor",
    c"CIVector",
    c"CIKernel",
    c"CIColorKernel",
    c"CIWarpKernel",
    c"CIBlendKernel",
    c"CISampler",
    c"CIDetector",
    c"CIFeature",
    c"CIRenderDestination",
    c"CIRenderTask",
    c"CIRenderInfo",
];

/// String constants whose value matches their name.
const NAMED_STRINGS: &[&str] = &[
    "kCIAttributeClass",
    "kCIAttributeDefault",
    "kCIAttributeDescription",
    "kCIAttributeDisplayName",
    "kCIAttributeFilterAvailable_Mac",
    "kCIAttributeFilterCategories",
    "kCIAttributeFilterDisplayName",
    "kCIAttributeFilterName",
    "kCIAttributeIdentity",
    "kCIAttributeMax",
    "kCIAttributeMin",
    "kCIAttributeName",
    "kCIAttributeReferenceDocumentation",
    "kCIAttributeSliderMax",
    "kCIAttributeSliderMin",
    "kCIAttributeType",
    "kCIAttributeTypeAngle",
    "kCIAttributeTypeBoolean",
    "kCIAttributeTypeColor",
    "kCIAttributeTypeCount",
    "kCIAttributeTypeDistance",
    "kCIAttributeTypeGradient",
    "kCIAttributeTypeImage",
    "kCIAttributeTypeInteger",
    "kCIAttributeTypeOffset",
    "kCIAttributeTypeOpaqueColor",
    "kCIAttributeTypePosition",
    "kCIAttributeTypePosition3",
    "kCIAttributeTypeRectangle",
    "kCIAttributeTypeScalar",
    "kCIAttributeTypeTime",
    "kCIAttributeTypeTransform",
    "kCICategoryBlur",
    "kCICategoryBuiltIn",
    "kCICategoryColorAdjustment",
    "kCICategoryColorEffect",
    "kCICategoryCompositeOperation",
    "kCICategoryDistortionEffect",
    "kCICategoryFilterGenerator",
    "kCICategoryGenerator",
    "kCICategoryGeometryAdjustment",
    "kCICategoryGradient",
    "kCICategoryHalftoneEffect",
    "kCICategoryHighDynamicRange",
    "kCICategoryInterlaced",
    "kCICategoryNonSquarePixels",
    "kCICategoryReduction",
    "kCICategorySharpen",
    "kCICategoryStillImage",
    "kCICategoryStylize",
    "kCICategoryTileEffect",
    "kCICategoryTransition",
    "kCICategoryVideo",
];

/// String constants whose value differs from their C symbol name.
const STRINGS: &[(&str, &str)] = &[
    ("_kCIInputImageKey", "inputImage"),
    ("_kCIInputBackgroundImageKey", "inputBackgroundImage"),
    ("_kCIInputMaskImageKey", "inputMaskImage"),
    ("_kCIInputTargetImageKey", "inputTargetImage"),
    ("_kCIInputExtentKey", "inputExtent"),
    ("_kCIInputTimeKey", "inputTime"),
    ("_kCIInputTransformKey", "inputTransform"),
    ("_kCIInputScaleKey", "inputScale"),
    ("_kCIInputAspectRatioKey", "inputAspectRatio"),
    ("_kCIInputCenterKey", "inputCenter"),
    ("_kCIInputRadiusKey", "inputRadius"),
    ("_kCIInputAngleKey", "inputAngle"),
    ("_kCIInputRefractionKey", "inputRefraction"),
    ("_kCIInputWidthKey", "inputWidth"),
    ("_kCIInputSharpnessKey", "inputSharpness"),
    ("_kCIInputIntensityKey", "inputIntensity"),
    ("_kCIInputEVKey", "inputEV"),
    ("_kCIInputSaturationKey", "inputSaturation"),
    ("_kCIInputColorKey", "inputColor"),
    ("_kCIInputBrightnessKey", "inputBrightness"),
    ("_kCIInputContrastKey", "inputContrast"),
    ("_kCIInputBiasKey", "inputBias"),
    ("_kCIInputWeightsKey", "inputWeights"),
    ("_kCIInputGradientImageKey", "inputGradientImage"),
    ("_kCIInputShadingImageKey", "inputShadingImage"),
    ("_kCIInputVersionKey", "inputVersion"),
    ("_kCIOutputImageKey", "outputImage"),
    ("_kCIContextOutputColorSpace", "output_color_space"),
    ("_kCIContextWorkingColorSpace", "working_color_space"),
    ("_kCIContextWorkingFormat", "working_format"),
    ("_kCIContextHighQualityDownsample", "high_quality_downsample"),
    ("_kCIContextOutputPremultiplied", "output_premultiplied"),
    ("_kCIContextCacheIntermediates", "cache_intermediates"),
    ("_kCIContextPriorityRequestLow", "priority_request_low"),
    ("_kCIContextUseSoftwareRenderer", "software_renderer"),
    ("_kCIContextAllowLowPower", "allow_low_power"),
    ("_kCIContextName", "kCIContextName"),
    ("_kCIImageColorSpace", "kCIImageColorSpace"),
    ("_kCIImageProperties", "kCIImageProperties"),
];

/// `CIFormat` integer constants exported as `const int` globals.
const FORMAT_CONSTANTS: &[(&str, i32)] = &[
    ("_kCIFormatARGB8", 265),
    ("_kCIFormatBGRA8", 266),
    ("_kCIFormatRGBA8", 264),
    ("_kCIFormatABGR8", 267),
    ("_kCIFormatRGBAh", 2053),
    ("_kCIFormatRGBA16", 2052),
    ("_kCIFormatRGBAf", 2312),
    ("_kCIFormatA8", 262),
    ("_kCIFormatA16", 2054),
    ("_kCIFormatAh", 2055),
    ("_kCIFormatAf", 2310),
    ("_kCIFormatR8", 263),
    ("_kCIFormatR16", 2056),
    ("_kCIFormatRh", 2057),
    ("_kCIFormatRf", 2311),
    ("_kCIFormatRG8", 268),
    ("_kCIFormatRG16", 2058),
    ("_kCIFormatRGh", 2059),
    ("_kCIFormatRGf", 2313),
    ("_kCIFormatL8", 269),
    ("_kCIFormatL16", 2060),
    ("_kCIFormatLh", 2061),
    ("_kCIFormatLf", 2314),
    ("_kCIFormatLA8", 270),
    ("_kCIFormatLA16", 2062),
    ("_kCIFormatLAh", 2063),
    ("_kCIFormatLAf", 2315),
];

fn format_globals() -> Vec<(String, u64)> {
    static GLOBALS: std::sync::OnceLock<Vec<(String, u64)>> = std::sync::OnceLock::new();
    GLOBALS
        .get_or_init(|| {
            FORMAT_CONSTANTS
                .iter()
                .map(|&(name, value)| {
                    let cell: &'static i32 = Box::leak(Box::new(value));
                    (name.to_string(), (cell as *const i32) as usize as u64)
                })
                .collect()
        })
        .clone()
}

unsafe extern "C" fn alloc_autoreleased(class: Id, _sel: Sel) -> Id {
    let Some(cls) = (unsafe { objc::class::from_ptr(class.cast()) }) else {
        return std::ptr::null_mut();
    };
    objc::arc::autorelease(objc::object::create_instance(cls, 0))
}

unsafe extern "C" fn alloc_autoreleased_1(class: Id, _sel: Sel, _a: Id) -> Id {
    unsafe { alloc_autoreleased(class, _sel) }
}

unsafe extern "C" fn alloc_autoreleased_2(class: Id, _sel: Sel, _a: Id, _b: Id) -> Id {
    unsafe { alloc_autoreleased(class, _sel) }
}

unsafe extern "C" fn return_nil(_receiver: Id, _sel: Sel) -> Id {
    std::ptr::null_mut()
}

unsafe extern "C" fn return_nil_1(_receiver: Id, _sel: Sel, _a: Id) -> Id {
    std::ptr::null_mut()
}

unsafe extern "C" fn create_cg_image(_receiver: Id, _sel: Sel, _image: Id, _rect: CGRect) -> Id {
    std::ptr::null_mut()
}

unsafe extern "C" fn empty_array(_receiver: Id, _sel: Sel) -> Id {
    let arr = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    objc::arc::autorelease(arr as Id)
}

unsafe extern "C" fn empty_array_1(_receiver: Id, _sel: Sel, _a: Id) -> Id {
    unsafe { empty_array(_receiver, _sel) }
}

unsafe extern "C" fn empty_dict(_receiver: Id, _sel: Sel) -> Id {
    let dict = corefoundation::collections::new_dictionary(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    objc::arc::autorelease(dict as Id)
}

unsafe extern "C" fn zero_rect(_receiver: Id, _sel: Sel) -> CGRect {
    CGRect::default()
}

unsafe extern "C" fn noop_void(_receiver: Id, _sel: Sel) {}

/// Install CoreImage classes and methods. Idempotent.
pub fn bootstrap() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        foundation::bootstrap();
        for &name in CLASSES {
            corefoundation::base::abstract_class(name, None);
        }

        if let Some(ctx) = objc::class::lookup(c"CIContext") {
            let meta = ctx.metaclass();
            meta.replace_method(
                objc::sel::get("context"),
                alloc_autoreleased as *const c_void,
                c"@16@0:8",
            );
            for sel in [
                "contextWithOptions:",
                "contextWithMTLDevice:",
                "contextWithMTLCommandQueue:",
            ] {
                meta.replace_method(
                    objc::sel::get(sel),
                    alloc_autoreleased_1 as *const c_void,
                    c"@24@0:8@16",
                );
            }
            for sel in [
                "contextWithCGContext:options:",
                "contextWithMTLDevice:options:",
                "contextWithMTLCommandQueue:options:",
            ] {
                meta.replace_method(
                    objc::sel::get(sel),
                    alloc_autoreleased_2 as *const c_void,
                    c"@32@0:8@16@24",
                );
            }
            ctx.replace_method(
                objc::sel::get("createCGImage:fromRect:"),
                create_cg_image as *const c_void,
                c"^v56@0:8@16{CGRect={CGPoint=dd}{CGSize=dd}}24",
            );
            ctx.replace_method(
                objc::sel::get("clearCaches"),
                noop_void as *const c_void,
                c"v16@0:8",
            );
        }

        if let Some(img) = objc::class::lookup(c"CIImage") {
            let meta = img.metaclass();
            meta.replace_method(
                objc::sel::get("emptyImage"),
                alloc_autoreleased as *const c_void,
                c"@16@0:8",
            );
            for sel in [
                "imageWithCGImage:",
                "imageWithCVPixelBuffer:",
                "imageWithCVImageBuffer:",
                "imageWithIOSurface:",
                "imageWithColor:",
                "imageWithContentsOfURL:",
                "imageWithData:",
            ] {
                meta.replace_method(
                    objc::sel::get(sel),
                    alloc_autoreleased_1 as *const c_void,
                    c"@24@0:8@16",
                );
            }
            for sel in [
                "imageWithCGImage:options:",
                "imageWithCVPixelBuffer:options:",
                "imageWithIOSurface:options:",
                "imageWithContentsOfURL:options:",
                "imageWithData:options:",
            ] {
                meta.replace_method(
                    objc::sel::get(sel),
                    alloc_autoreleased_2 as *const c_void,
                    c"@32@0:8@16@24",
                );
            }
            img.replace_method(
                objc::sel::get("extent"),
                zero_rect as *const c_void,
                c"{CGRect={CGPoint=dd}{CGSize=dd}}16@0:8",
            );
            img.replace_method(
                objc::sel::get("properties"),
                empty_dict as *const c_void,
                c"@16@0:8",
            );
            img.replace_method(
                objc::sel::get("CGImage"),
                return_nil as *const c_void,
                c"^v16@0:8",
            );
        }

        if let Some(filter) = objc::class::lookup(c"CIFilter") {
            let meta = filter.metaclass();
            meta.replace_method(
                objc::sel::get("filterWithName:"),
                return_nil_1 as *const c_void,
                c"@24@0:8@16",
            );
            meta.replace_method(
                objc::sel::get("filterNamesInCategory:"),
                empty_array_1 as *const c_void,
                c"@24@0:8@16",
            );
            meta.replace_method(
                objc::sel::get("filterNamesInCategories:"),
                empty_array_1 as *const c_void,
                c"@24@0:8@16",
            );
            filter.replace_method(
                objc::sel::get("outputImage"),
                return_nil as *const c_void,
                c"@16@0:8",
            );
            filter.replace_method(
                objc::sel::get("attributes"),
                empty_dict as *const c_void,
                c"@16@0:8",
            );
            filter.replace_method(
                objc::sel::get("inputKeys"),
                empty_array as *const c_void,
                c"@16@0:8",
            );
            filter.replace_method(
                objc::sel::get("outputKeys"),
                empty_array as *const c_void,
                c"@16@0:8",
            );
            filter.replace_method(
                objc::sel::get("setDefaults"),
                noop_void as *const c_void,
                c"v16@0:8",
            );
        }

        if let Some(color) = objc::class::lookup(c"CIColor") {
            let meta = color.metaclass();
            for sel in ["blackColor", "whiteColor", "clearColor", "grayColor", "redColor", "greenColor", "blueColor"] {
                meta.replace_method(
                    objc::sel::get(sel),
                    alloc_autoreleased as *const c_void,
                    c"@16@0:8",
                );
            }
            meta.replace_method(
                objc::sel::get("colorWithCGColor:"),
                alloc_autoreleased_1 as *const c_void,
                c"@24@0:8^v16",
            );
        }
    });
}

/// Objective-C class objects and constants exported by CoreImage.framework.
pub fn data_symbols() -> Vec<(String, u64)> {
    bootstrap();
    let mut out = corefoundation::base::named_string_globals(NAMED_STRINGS);
    out.extend(corefoundation::base::string_globals(STRINGS));
    out.extend(format_globals());
    for &c_name in CLASSES {
        let name = c_name.to_str().expect("valid UTF-8 class name");
        let cls = objc::class::lookup(c_name).expect("registered CoreImage class");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_core_classes_and_constants() {
        let syms = data_symbols();
        for name in [
            "_OBJC_CLASS_$_CIContext",
            "_OBJC_CLASS_$_CIImage",
            "_OBJC_CLASS_$_CIFilter",
            "_OBJC_CLASS_$_CIColor",
            "_OBJC_CLASS_$_CIVector",
            "_kCIInputImageKey",
            "_kCIOutputImageKey",
            "_kCIAttributeClass",
            "_kCICategoryGenerator",
            "_kCIFormatARGB8",
        ] {
            assert!(syms.iter().any(|(n, a)| n == name && *a != 0), "missing {name}");
        }
        let fmt_addr = syms
            .iter()
            .find(|(n, _)| n == "_kCIFormatARGB8")
            .unwrap()
            .1 as *const i32;
        assert_eq!(unsafe { *fmt_addr }, 265);
    }

    #[test]
    fn context_and_filter_methods_run_safely() {
        bootstrap();
        let pool = objc::arc::pool_push();
        let ctx_cls = objc::class::lookup(c"CIContext").unwrap();
        let ctx: Id = unsafe {
            objc::msg_send!(objc::class::ptr(ctx_cls) as Id, objc::sel::get("context"); Id)
        };
        assert!(!ctx.is_null());

        let flt_cls = objc::class::lookup(c"CIFilter").unwrap();
        let names: Id = unsafe {
            objc::msg_send!(
                objc::class::ptr(flt_cls) as Id,
                objc::sel::get("filterNamesInCategory:"),
                std::ptr::null_mut::<c_void>() => Id;
                Id
            )
        };
        assert!(!names.is_null());
        objc::arc::pool_pop(pool);
    }
}
