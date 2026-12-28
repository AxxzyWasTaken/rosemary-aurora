#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::constants::{
    kVTCouldNotFindVideoDecoderErr, kVTCouldNotFindVideoEncoderErr, kVTInvalidSessionErr,
    kVTParameterErr, kVTPixelRotationNotSupportedErr, kVTPixelTransferNotSupportedErr,
    kVTVideoDecoderMalfunctionErr, kVTVideoEncoderMalfunctionErr,
};
use crate::property::{SessionKind, has_session, invalidate_session, register_session};
use crate::types::{
    CMVideoCodecType, CVImageBufferRef, CVPixelBufferPoolRef, CVPixelBufferRef, OSStatus,
    VTCompressionOutputCallback, VTCompressionSessionRef, VTDecodeFrameFlags, VTDecodeInfoFlags,
    VTDecompressionSessionRef, VTEncodeInfoFlags, VTPixelRotationSessionRef,
    VTPixelTransferSessionRef,
};
use corefoundation::{api::CFAllocatorRef, collections::CFDictionaryRef};
use coremedia::format_description::CMVideoFormatDescriptionRef;
use coremedia::sample_buffer::CMSampleBufferRef;
use coremedia::CMTime;

pub(crate) const KEYS: &[(&str, &str)] = &[
    // Compression properties
    (
        "_kVTCompressionPropertyKey_AllowFrameReordering",
        "AllowFrameReordering",
    ),
    (
        "_kVTCompressionPropertyKey_AllowTemporalCompression",
        "AllowTemporalCompression",
    ),
    (
        "_kVTCompressionPropertyKey_AverageBitRate",
        "AverageBitRate",
    ),
    (
        "_kVTCompressionPropertyKey_BaseLayerFrameRate",
        "BaseLayerFrameRate",
    ),
    (
        "_kVTCompressionPropertyKey_BaseLayerFrameRateFraction",
        "BaseLayerFrameRateFraction",
    ),
    (
        "_kVTCompressionPropertyKey_CleanAperture",
        "CleanAperture",
    ),
    (
        "_kVTCompressionPropertyKey_ColorPrimaries",
        "ColorPrimaries",
    ),
    (
        "_kVTCompressionPropertyKey_ConstantBitRate",
        "ConstantBitRate",
    ),
    (
        "_kVTCompressionPropertyKey_DataRateLimits",
        "DataRateLimits",
    ),
    (
        "_kVTCompressionPropertyKey_ExpectedFrameRate",
        "ExpectedFrameRate",
    ),
    (
        "_kVTCompressionPropertyKey_FieldCount",
        "FieldCount",
    ),
    (
        "_kVTCompressionPropertyKey_FieldDetail",
        "FieldDetail",
    ),
    (
        "_kVTCompressionPropertyKey_GammaLevel",
        "GammaLevel",
    ),
    (
        "_kVTCompressionPropertyKey_H264EntropyMode",
        "H264EntropyMode",
    ),
    (
        "_kVTCompressionPropertyKey_HDRMetadataInsertionMode",
        "HDRMetadataInsertionMode",
    ),
    (
        "_kVTCompressionPropertyKey_ICCProfile",
        "ICCProfile",
    ),
    (
        "_kVTCompressionPropertyKey_MaxAllowedFrameQP",
        "MaxAllowedFrameQP",
    ),
    (
        "_kVTCompressionPropertyKey_MaxFrameDelayCount",
        "MaxFrameDelayCount",
    ),
    (
        "_kVTCompressionPropertyKey_MaxH264SliceBytes",
        "MaxH264SliceBytes",
    ),
    (
        "_kVTCompressionPropertyKey_MaxKeyFrameInterval",
        "MaxKeyFrameInterval",
    ),
    (
        "_kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration",
        "MaxKeyFrameIntervalDuration",
    ),
    (
        "_kVTCompressionPropertyKey_MoreFramesAfterEnd",
        "MoreFramesAfterEnd",
    ),
    (
        "_kVTCompressionPropertyKey_MoreFramesBeforeStart",
        "MoreFramesBeforeStart",
    ),
    (
        "_kVTCompressionPropertyKey_PixelAspectRatio",
        "PixelAspectRatio",
    ),
    (
        "_kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality",
        "PrioritizeEncodingSpeedOverQuality",
    ),
    (
        "_kVTCompressionPropertyKey_ProfileLevel",
        "ProfileLevel",
    ),
    ("_kVTCompressionPropertyKey_Quality", "Quality"),
    ("_kVTCompressionPropertyKey_RealTime", "RealTime"),
    (
        "_kVTCompressionPropertyKey_SourceFrameCount",
        "SourceFrameCount",
    ),
    (
        "_kVTCompressionPropertyKey_TransferFunction",
        "TransferFunction",
    ),
    (
        "_kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder",
        "UsingHardwareAcceleratedVideoEncoder",
    ),
    (
        "_kVTCompressionPropertyKey_YCbCrMatrix",
        "YCbCrMatrix",
    ),
    // H.264 entropy modes
    ("_kVTH264EntropyMode_CAVLC", "CAVLC"),
    ("_kVTH264EntropyMode_CABAC", "CABAC"),
    // Encode frame options
    (
        "_kVTEncodeFrameOptionKey_ForceKeyFrame",
        "ForceKeyFrame",
    ),
    // Decompression properties
    ("_kVTDecompressionPropertyKey_RealTime", "RealTime"),
    (
        "_kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder",
        "UsingHardwareAcceleratedVideoDecoder",
    ),
    (
        "_kVTDecompressionPropertyKey_ThreadCount",
        "ThreadCount",
    ),
    (
        "_kVTDecompressionPropertyKey_FieldMode",
        "FieldMode",
    ),
    (
        "_kVTDecompressionPropertyKey_DeinterlaceMode",
        "DeinterlaceMode",
    ),
    (
        "_kVTDecompressionPropertyKey_PixelTransferProperties",
        "PixelTransferProperties",
    ),
    (
        "_kVTDecompressionPropertyKey_OnlyTheseFrames",
        "OnlyTheseFrames",
    ),
    // Decoder / encoder specifications
    (
        "_kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder",
        "EnableHardwareAcceleratedVideoDecoder",
    ),
    (
        "_kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder",
        "RequireHardwareAcceleratedVideoDecoder",
    ),
    (
        "_kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder",
        "EnableHardwareAcceleratedVideoEncoder",
    ),
    (
        "_kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder",
        "RequireHardwareAcceleratedVideoEncoder",
    ),
    (
        "_kVTVideoEncoderSpecification_EnableLowLatencyRateControl",
        "EnableLowLatencyRateControl",
    ),
    (
        "_kVTVideoEncoderSpecification_EncoderID",
        "EncoderID",
    ),
    ("_kVTVideoEncoderList_CodecType", "CodecType"),
    ("_kVTVideoEncoderList_EncoderID", "EncoderID"),
    ("_kVTVideoEncoderList_CodecName", "CodecName"),
    ("_kVTVideoEncoderList_EncoderName", "EncoderName"),
    ("_kVTVideoEncoderList_DisplayName", "DisplayName"),
    // Pixel transfer / rotation properties
    (
        "_kVTPixelTransferPropertyKey_ScalingMode",
        "ScalingMode",
    ),
    (
        "_kVTPixelTransferPropertyKey_DestinationCleanAperture",
        "DestinationCleanAperture",
    ),
    (
        "_kVTPixelTransferPropertyKey_DestinationPixelAspectRatio",
        "DestinationPixelAspectRatio",
    ),
    (
        "_kVTPixelTransferPropertyKey_DownsamplingMode",
        "DownsamplingMode",
    ),
    (
        "_kVTPixelTransferPropertyKey_DestinationColorPrimaries",
        "DestinationColorPrimaries",
    ),
    (
        "_kVTPixelTransferPropertyKey_DestinationTransferFunction",
        "DestinationTransferFunction",
    ),
    (
        "_kVTPixelTransferPropertyKey_DestinationICCProfile",
        "DestinationICCProfile",
    ),
    (
        "_kVTPixelTransferPropertyKey_DestinationYCbCrMatrix",
        "DestinationYCbCrMatrix",
    ),
    (
        "_kVTPixelTransferPropertyKey_RealTime",
        "RealTime",
    ),
    ("_kVTScalingMode_Normal", "Normal"),
    (
        "_kVTScalingMode_CropSourceToCleanAperture",
        "CropSourceToCleanAperture",
    ),
    ("_kVTScalingMode_Letterbox", "Letterbox"),
    ("_kVTScalingMode_Trim", "Trim"),
    (
        "_kVTPixelRotationPropertyKey_Rotation",
        "Rotation",
    ),
    (
        "_kVTPixelRotationPropertyKey_FlipHorizontalOrientation",
        "FlipHorizontalOrientation",
    ),
    (
        "_kVTPixelRotationPropertyKey_FlipVerticalOrientation",
        "FlipVerticalOrientation",
    ),
    ("_kVTRotation_0", "0"),
    ("_kVTRotation_CW90", "CW90"),
    ("_kVTRotation_180", "180"),
    ("_kVTRotation_CCW90", "CCW90"),
    // H.264 / HEVC ProfileLevel constants
    (
        "_kVTProfileLevel_H264_Baseline_1_3",
        "H264_Baseline_1_3",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_3_0",
        "H264_Baseline_3_0",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_3_1",
        "H264_Baseline_3_1",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_3_2",
        "H264_Baseline_3_2",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_4_0",
        "H264_Baseline_4_0",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_4_1",
        "H264_Baseline_4_1",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_4_2",
        "H264_Baseline_4_2",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_5_0",
        "H264_Baseline_5_0",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_5_1",
        "H264_Baseline_5_1",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_5_2",
        "H264_Baseline_5_2",
    ),
    (
        "_kVTProfileLevel_H264_Baseline_AutoLevel",
        "H264_Baseline_AutoLevel",
    ),
    ("_kVTProfileLevel_H264_Main_3_0", "H264_Main_3_0"),
    ("_kVTProfileLevel_H264_Main_3_1", "H264_Main_3_1"),
    ("_kVTProfileLevel_H264_Main_3_2", "H264_Main_3_2"),
    ("_kVTProfileLevel_H264_Main_4_0", "H264_Main_4_0"),
    ("_kVTProfileLevel_H264_Main_4_1", "H264_Main_4_1"),
    ("_kVTProfileLevel_H264_Main_4_2", "H264_Main_4_2"),
    ("_kVTProfileLevel_H264_Main_5_0", "H264_Main_5_0"),
    ("_kVTProfileLevel_H264_Main_5_1", "H264_Main_5_1"),
    ("_kVTProfileLevel_H264_Main_5_2", "H264_Main_5_2"),
    (
        "_kVTProfileLevel_H264_Main_AutoLevel",
        "H264_Main_AutoLevel",
    ),
    (
        "_kVTProfileLevel_H264_Extended_5_0",
        "H264_Extended_5_0",
    ),
    (
        "_kVTProfileLevel_H264_Extended_AutoLevel",
        "H264_Extended_AutoLevel",
    ),
    ("_kVTProfileLevel_H264_High_3_0", "H264_High_3_0"),
    ("_kVTProfileLevel_H264_High_3_1", "H264_High_3_1"),
    ("_kVTProfileLevel_H264_High_3_2", "H264_High_3_2"),
    ("_kVTProfileLevel_H264_High_4_0", "H264_High_4_0"),
    ("_kVTProfileLevel_H264_High_4_1", "H264_High_4_1"),
    ("_kVTProfileLevel_H264_High_4_2", "H264_High_4_2"),
    ("_kVTProfileLevel_H264_High_5_0", "H264_High_5_0"),
    ("_kVTProfileLevel_H264_High_5_1", "H264_High_5_1"),
    ("_kVTProfileLevel_H264_High_5_2", "H264_High_5_2"),
    (
        "_kVTProfileLevel_H264_High_AutoLevel",
        "H264_High_AutoLevel",
    ),
    (
        "_kVTProfileLevel_H264_ConstrainedBaseline_AutoLevel",
        "H264_ConstrainedBaseline_AutoLevel",
    ),
    (
        "_kVTProfileLevel_H264_ConstrainedHigh_AutoLevel",
        "H264_ConstrainedHigh_AutoLevel",
    ),
    (
        "_kVTProfileLevel_HEVC_Main_AutoLevel",
        "HEVC_Main_AutoLevel",
    ),
    (
        "_kVTProfileLevel_HEVC_Main10_AutoLevel",
        "HEVC_Main10_AutoLevel",
    ),
    (
        "_kVTProfileLevel_HEVC_Main42210_AutoLevel",
        "HEVC_Main42210_AutoLevel",
    ),
    ("_kVTPropertyTypeKey", "PropertyType"),
    ("_kVTPropertyReadWriteStatusKey", "ReadWriteStatus"),
];

#[repr(C)]
pub struct VTDecompressionOutputCallbackRecord {
    pub decompression_output_callback: Option<unsafe extern "C" fn()>,
    pub decompression_output_ref_con: *mut c_void,
}

pub unsafe extern "C" fn VTDecompressionSessionCreate(
    _allocator: CFAllocatorRef,
    _videoFormatDescription: CMVideoFormatDescriptionRef,
    _videoDecoderSpecification: CFDictionaryRef,
    _destinationImageBufferAttributes: CFDictionaryRef,
    _outputCallback: *const VTDecompressionOutputCallbackRecord,
    decompressionSessionOut: *mut VTDecompressionSessionRef,
) -> OSStatus {
    if !decompressionSessionOut.is_null() {
        // SAFETY: caller-provided writable out pointer.
        unsafe { *decompressionSessionOut = std::ptr::null_mut() };
    }
    kVTCouldNotFindVideoDecoderErr
}

pub unsafe extern "C" fn VTDecompressionSessionDecodeFrame(
    _session: VTDecompressionSessionRef,
    _sampleBuffer: CMSampleBufferRef,
    _decodeFlags: VTDecodeFrameFlags,
    _sourceFrameRefCon: *mut c_void,
    _infoFlagsOut: *mut VTDecodeInfoFlags,
) -> OSStatus {
    kVTVideoDecoderMalfunctionErr
}

pub unsafe extern "C" fn VTDecompressionSessionInvalidate(_session: VTDecompressionSessionRef) {}

pub unsafe extern "C" fn VTDecompressionSessionWaitForAsynchronousFrames(
    _session: VTDecompressionSessionRef,
) -> OSStatus {
    kVTVideoDecoderMalfunctionErr
}

pub unsafe extern "C" fn VTDecompressionSessionCanAcceptFormatDescription(
    _session: VTDecompressionSessionRef,
    _newFormatDescription: CMVideoFormatDescriptionRef,
) -> bool {
    false
}

pub unsafe extern "C" fn VTDecompressionSessionGetTypeID() -> usize {
    0x5654_4453
}

pub unsafe extern "C" fn VTCompressionSessionCreate(
    _allocator: CFAllocatorRef,
    _width: i32,
    _height: i32,
    _codecType: CMVideoCodecType,
    _encoderSpecification: CFDictionaryRef,
    _sourceImageBufferAttributes: CFDictionaryRef,
    _compressedDataAllocator: CFAllocatorRef,
    _outputCallback: VTCompressionOutputCallback,
    _outputCallbackRefCon: *mut c_void,
    compressionSessionOut: *mut VTCompressionSessionRef,
) -> OSStatus {
    if !compressionSessionOut.is_null() {
        // SAFETY: caller-provided writable out pointer.
        unsafe { *compressionSessionOut = std::ptr::null_mut() };
    }
    kVTCouldNotFindVideoEncoderErr
}

pub unsafe extern "C" fn VTCompressionSessionEncodeFrame(
    _session: VTCompressionSessionRef,
    _imageBuffer: CVImageBufferRef,
    _presentationTimeStamp: CMTime,
    _duration: CMTime,
    _frameProperties: CFDictionaryRef,
    _sourceFrameRefCon: *mut c_void,
    infoFlagsOut: *mut VTEncodeInfoFlags,
) -> OSStatus {
    if !infoFlagsOut.is_null() {
        // SAFETY: caller-provided writable out pointer.
        unsafe { *infoFlagsOut = 0 };
    }
    kVTVideoEncoderMalfunctionErr
}

pub unsafe extern "C" fn VTCompressionSessionEncodeFrameWithOutputHandler(
    _session: VTCompressionSessionRef,
    _imageBuffer: CVImageBufferRef,
    _presentationTimeStamp: CMTime,
    _duration: CMTime,
    _frameProperties: CFDictionaryRef,
    infoFlagsOut: *mut VTEncodeInfoFlags,
    _outputHandler: *mut c_void,
) -> OSStatus {
    if !infoFlagsOut.is_null() {
        // SAFETY: caller-provided writable out pointer.
        unsafe { *infoFlagsOut = 0 };
    }
    kVTVideoEncoderMalfunctionErr
}

pub unsafe extern "C" fn VTCompressionSessionPrepareToEncodeFrames(
    _session: VTCompressionSessionRef,
) -> OSStatus {
    kVTVideoEncoderMalfunctionErr
}

pub unsafe extern "C" fn VTCompressionSessionCompleteFrames(
    _session: VTCompressionSessionRef,
    _completeUntilPresentationTimeStamp: CMTime,
) -> OSStatus {
    kVTVideoEncoderMalfunctionErr
}

pub unsafe extern "C" fn VTCompressionSessionGetPixelBufferPool(
    _session: VTCompressionSessionRef,
) -> CVPixelBufferPoolRef {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn VTCompressionSessionInvalidate(_session: VTCompressionSessionRef) {}

pub unsafe extern "C" fn VTCompressionSessionGetTypeID() -> usize {
    0x5654_4353
}

pub unsafe extern "C" fn VTPixelTransferSessionCreate(
    _allocator: CFAllocatorRef,
    pixelTransferSessionOut: *mut VTPixelTransferSessionRef,
) -> OSStatus {
    if pixelTransferSessionOut.is_null() {
        return kVTParameterErr;
    }
    // SAFETY: caller-provided writable out pointer.
    unsafe { *pixelTransferSessionOut = register_session(SessionKind::PixelTransfer) };
    0
}

pub unsafe extern "C" fn VTPixelTransferSessionInvalidate(session: VTPixelTransferSessionRef) {
    invalidate_session(session);
}

pub unsafe extern "C" fn VTPixelTransferSessionTransferImage(
    session: VTPixelTransferSessionRef,
    sourceBuffer: CVPixelBufferRef,
    destinationBuffer: CVPixelBufferRef,
) -> OSStatus {
    if !has_session(session, SessionKind::PixelTransfer) {
        return kVTInvalidSessionErr;
    }
    if sourceBuffer.is_null() || destinationBuffer.is_null() {
        return kVTParameterErr;
    }
    kVTPixelTransferNotSupportedErr
}

pub unsafe extern "C" fn VTPixelTransferSessionGetTypeID() -> usize {
    0x5654_5054
}

pub unsafe extern "C" fn VTPixelRotationSessionCreate(
    _allocator: CFAllocatorRef,
    pixelRotationSessionOut: *mut VTPixelRotationSessionRef,
) -> OSStatus {
    if pixelRotationSessionOut.is_null() {
        return kVTParameterErr;
    }
    // SAFETY: caller-provided writable out pointer.
    unsafe { *pixelRotationSessionOut = register_session(SessionKind::PixelRotation) };
    0
}

pub unsafe extern "C" fn VTPixelRotationSessionInvalidate(session: VTPixelRotationSessionRef) {
    invalidate_session(session);
}

pub unsafe extern "C" fn VTPixelRotationSessionRotateImage(
    session: VTPixelRotationSessionRef,
    sourceBuffer: CVPixelBufferRef,
    destinationBuffer: CVPixelBufferRef,
) -> OSStatus {
    if !has_session(session, SessionKind::PixelRotation) {
        return kVTInvalidSessionErr;
    }
    if sourceBuffer.is_null() || destinationBuffer.is_null() {
        return kVTParameterErr;
    }
    kVTPixelRotationNotSupportedErr
}

pub unsafe extern "C" fn VTPixelRotationSessionGetTypeID() -> usize {
    0x5654_5052
}

pub unsafe extern "C" fn VTRegisterProfessionalVideoWorkflowVideoDecoders() {}

pub unsafe extern "C" fn VTRegisterProfessionalVideoWorkflowVideoEncoders() {}

pub unsafe extern "C" fn VTRegisterSupplementalVideoDecoderIfAvailable(_codecType: CMVideoCodecType) {}

pub unsafe extern "C" fn VTIsHardwareDecodeSupported(_codecType: CMVideoCodecType) -> u8 {
    0
}

pub unsafe extern "C" fn VTCopySupportedPropertyDictionaryForEncoder(
    _width: i32,
    _height: i32,
    _codecType: CMVideoCodecType,
    _encoderSpecification: CFDictionaryRef,
    encoderIDOut: *mut corefoundation::string::CFStringRef,
    supportedPropertiesOut: *mut CFDictionaryRef,
) -> OSStatus {
    if !encoderIDOut.is_null() {
        // SAFETY: caller-provided writable out pointer.
        unsafe { *encoderIDOut = std::ptr::null() };
    }
    if !supportedPropertiesOut.is_null() {
        // SAFETY: caller-provided writable out pointer.
        unsafe { *supportedPropertiesOut = std::ptr::null() };
    }
    kVTCouldNotFindVideoEncoderErr
}

pub unsafe extern "C" fn VTCopyVideoEncoderList(
    _options: CFDictionaryRef,
    listOfVideoEncodersOut: *mut corefoundation::base::CFTypeRef,
) -> OSStatus {
    if listOfVideoEncodersOut.is_null() {
        return kVTParameterErr;
    }
    let empty = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: caller-provided writable out pointer.
    unsafe { *listOfVideoEncodersOut = empty };
    0
}

exports::exports! {
    functions {
        "VTDecompressionSessionCreate" => VTDecompressionSessionCreate,
        "VTDecompressionSessionDecodeFrame" => VTDecompressionSessionDecodeFrame,
        "VTDecompressionSessionInvalidate" => VTDecompressionSessionInvalidate,
        "VTDecompressionSessionWaitForAsynchronousFrames" => VTDecompressionSessionWaitForAsynchronousFrames,
        "VTDecompressionSessionCanAcceptFormatDescription" => VTDecompressionSessionCanAcceptFormatDescription,
        "VTDecompressionSessionGetTypeID" => VTDecompressionSessionGetTypeID,
        "VTCompressionSessionCreate" => VTCompressionSessionCreate,
        "VTCompressionSessionEncodeFrame" => VTCompressionSessionEncodeFrame,
        "VTCompressionSessionEncodeFrameWithOutputHandler" => VTCompressionSessionEncodeFrameWithOutputHandler,
        "VTCompressionSessionPrepareToEncodeFrames" => VTCompressionSessionPrepareToEncodeFrames,
        "VTCompressionSessionCompleteFrames" => VTCompressionSessionCompleteFrames,
        "VTCompressionSessionGetPixelBufferPool" => VTCompressionSessionGetPixelBufferPool,
        "VTCompressionSessionInvalidate" => VTCompressionSessionInvalidate,
        "VTCompressionSessionGetTypeID" => VTCompressionSessionGetTypeID,
        "VTPixelTransferSessionCreate" => VTPixelTransferSessionCreate,
        "VTPixelTransferSessionInvalidate" => VTPixelTransferSessionInvalidate,
        "VTPixelTransferSessionTransferImage" => VTPixelTransferSessionTransferImage,
        "VTPixelTransferSessionGetTypeID" => VTPixelTransferSessionGetTypeID,
        "VTPixelRotationSessionCreate" => VTPixelRotationSessionCreate,
        "VTPixelRotationSessionInvalidate" => VTPixelRotationSessionInvalidate,
        "VTPixelRotationSessionRotateImage" => VTPixelRotationSessionRotateImage,
        "VTPixelRotationSessionGetTypeID" => VTPixelRotationSessionGetTypeID,
        "VTRegisterProfessionalVideoWorkflowVideoDecoders" => VTRegisterProfessionalVideoWorkflowVideoDecoders,
        "VTRegisterProfessionalVideoWorkflowVideoEncoders" => VTRegisterProfessionalVideoWorkflowVideoEncoders,
        "VTRegisterSupplementalVideoDecoderIfAvailable" => VTRegisterSupplementalVideoDecoderIfAvailable,
        "VTIsHardwareDecodeSupported" => VTIsHardwareDecodeSupported,
        "VTCopySupportedPropertyDictionaryForEncoder" => VTCopySupportedPropertyDictionaryForEncoder,
        "VTCopyVideoEncoderList" => VTCopyVideoEncoderList,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::property::{VTSessionCopyProperty, VTSessionSetProperty};

    #[test]
    fn pixel_transfer_and_rotation_sessions_roundtrip_properties() {
        corefoundation::bootstrap();
        let mut xfer = std::ptr::null_mut();
        let mut rot = std::ptr::null_mut();
        unsafe {
            assert_eq!(VTPixelTransferSessionCreate(std::ptr::null(), &mut xfer), 0);
            assert!(!xfer.is_null());
            assert_eq!(VTPixelRotationSessionCreate(std::ptr::null(), &mut rot), 0);
            assert!(!rot.is_null());

            let key = corefoundation::string::from_bytes(b"ScalingMode", false);
            let val = corefoundation::string::from_bytes(b"Normal", false);
            assert_eq!(VTSessionSetProperty(xfer, key as _, val), 0);

            let mut out = std::ptr::null();
            assert_eq!(
                VTSessionCopyProperty(xfer, key as _, std::ptr::null(), &mut out),
                0
            );
            assert_eq!(out, val);
            corefoundation::api::CFRelease(out);

            VTPixelTransferSessionInvalidate(xfer);
            VTPixelRotationSessionInvalidate(rot);
            assert_eq!(
                VTPixelTransferSessionTransferImage(xfer, std::ptr::null_mut(), std::ptr::null_mut()),
                kVTInvalidSessionErr
            );
            corefoundation::api::CFRelease(key);
            corefoundation::api::CFRelease(val);
        }
    }

    #[test]
    fn compression_session_and_encoder_queries_fail_cleanly() {
        corefoundation::bootstrap();
        let mut session = std::ptr::dangling_mut::<c_void>();
        unsafe {
            assert_eq!(
                VTCompressionSessionCreate(
                    std::ptr::null(),
                    1920,
                    1080,
                    u32::from_be_bytes(*b"avc1"),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    None,
                    std::ptr::null_mut(),
                    &mut session,
                ),
                kVTCouldNotFindVideoEncoderErr
            );
            assert!(session.is_null());
            assert_eq!(VTIsHardwareDecodeSupported(u32::from_be_bytes(*b"avc1")), 0);

            let mut list = std::ptr::null();
            assert_eq!(VTCopyVideoEncoderList(std::ptr::null(), &mut list), 0);
            assert!(!list.is_null());
            corefoundation::api::CFRelease(list as _);
        }
    }
}
