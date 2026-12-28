use std::ffi::c_void;

pub type OSStatus = i32;

pub type VTSessionRef = *mut c_void;
pub type VTDecompressionSessionRef = *mut c_void;
pub type VTCompressionSessionRef = *mut c_void;
pub type VTPixelTransferSessionRef = *mut c_void;
pub type VTPixelRotationSessionRef = *mut c_void;
pub type VTDecodeFrameFlags = u32;
pub type VTDecodeInfoFlags = u32;
pub type VTEncodeInfoFlags = u32;
pub type CVImageBufferRef = *mut c_void;
pub type CVPixelBufferRef = *mut c_void;
pub type CVPixelBufferPoolRef = *mut c_void;
pub type CMVideoCodecType = u32;
pub type VTCompressionOutputCallback = Option<unsafe extern "C" fn()>;
