//! `AudioFile` and `ExtAudioFile` helpers from AudioToolbox.

#![allow(non_snake_case)]

use std::ffi::c_void;

const PARAM_ERR: i32 = -50;
/// `kAudioFileUnsupportedFileTypeError` (`'typ?'`).
const UNSUPPORTED_FILE_TYPE: i32 = i32::from_be_bytes(*b"typ?");
/// `kAudioFileInvalidFileError` (`'dta?'`).
const INVALID_FILE: i32 = i32::from_be_bytes(*b"dta?");
/// `kExtAudioFileError_InvalidProperty` (`-66561`).
const EXT_INVALID_PROPERTY: i32 = -66561;

pub unsafe extern "C" fn AudioFileOpenURL(
    _url: *const c_void,
    _permissions: i8,
    _file_type_hint: u32,
    out_audio_file: *mut *mut c_void,
) -> i32 {
    if !out_audio_file.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_audio_file = std::ptr::null_mut() };
    }
    UNSUPPORTED_FILE_TYPE
}

pub unsafe extern "C" fn AudioFileOpenWithCallbacks(
    _client_data: *mut c_void,
    _read_func: *mut c_void,
    _write_func: *mut c_void,
    _get_size_func: *mut c_void,
    _set_size_func: *mut c_void,
    _file_type_hint: u32,
    out_audio_file: *mut *mut c_void,
) -> i32 {
    if !out_audio_file.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_audio_file = std::ptr::null_mut() };
    }
    UNSUPPORTED_FILE_TYPE
}

pub unsafe extern "C" fn AudioFileCreateWithURL(
    _url: *const c_void,
    _file_type: u32,
    _format: *const c_void,
    _flags: u32,
    out_audio_file: *mut *mut c_void,
) -> i32 {
    if !out_audio_file.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_audio_file = std::ptr::null_mut() };
    }
    UNSUPPORTED_FILE_TYPE
}

pub unsafe extern "C" fn AudioFileClose(_audio_file: *mut c_void) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn AudioFileGetProperty(
    _audio_file: *mut c_void,
    _property_id: u32,
    _io_data_size: *mut u32,
    _out_property_data: *mut c_void,
) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn AudioFileGetPropertyInfo(
    _audio_file: *mut c_void,
    _property_id: u32,
    _out_data_size: *mut u32,
    _is_writable: *mut u32,
) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn AudioFileReadBytes(
    _audio_file: *mut c_void,
    _use_cache: u8,
    _starting_byte: i64,
    _io_num_bytes: *mut u32,
    _out_buffer: *mut c_void,
) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn AudioFileReadPacketData(
    _audio_file: *mut c_void,
    _use_cache: u8,
    _io_num_bytes: *mut u32,
    _out_packet_descriptions: *mut c_void,
    _in_starting_packet: i64,
    _io_num_packets: *mut u32,
    _out_buffer: *mut c_void,
) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn AudioFileWriteBytes(
    _audio_file: *mut c_void,
    _use_cache: u8,
    _starting_byte: i64,
    _io_num_bytes: *mut u32,
    _in_buffer: *const c_void,
) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn AudioFileWritePackets(
    _audio_file: *mut c_void,
    _use_cache: u8,
    _in_num_bytes: u32,
    _in_packet_descriptions: *const c_void,
    _in_starting_packet: i64,
    _io_num_packets: *mut u32,
    _in_buffer: *const c_void,
) -> i32 {
    INVALID_FILE
}

pub unsafe extern "C" fn ExtAudioFileOpenURL(
    _url: *const c_void,
    out_ext_audio_file: *mut *mut c_void,
) -> i32 {
    if !out_ext_audio_file.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_ext_audio_file = std::ptr::null_mut() };
    }
    UNSUPPORTED_FILE_TYPE
}

pub unsafe extern "C" fn ExtAudioFileWrapAudioFileID(
    _file_id: *mut c_void,
    _for_writing: u8,
    out_ext_audio_file: *mut *mut c_void,
) -> i32 {
    if !out_ext_audio_file.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_ext_audio_file = std::ptr::null_mut() };
    }
    UNSUPPORTED_FILE_TYPE
}

pub unsafe extern "C" fn ExtAudioFileCreateWithURL(
    _url: *const c_void,
    _file_type: u32,
    _stream_desc: *const c_void,
    _channel_layout: *const c_void,
    _flags: u32,
    out_ext_audio_file: *mut *mut c_void,
) -> i32 {
    if !out_ext_audio_file.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_ext_audio_file = std::ptr::null_mut() };
    }
    UNSUPPORTED_FILE_TYPE
}

pub unsafe extern "C" fn ExtAudioFileDispose(_ext_audio_file: *mut c_void) -> i32 {
    PARAM_ERR
}

pub unsafe extern "C" fn ExtAudioFileRead(
    _ext_audio_file: *mut c_void,
    _io_number_frames: *mut u32,
    _io_data: *mut c_void,
) -> i32 {
    PARAM_ERR
}

pub unsafe extern "C" fn ExtAudioFileWrite(
    _ext_audio_file: *mut c_void,
    _in_number_frames: u32,
    _io_data: *const c_void,
) -> i32 {
    PARAM_ERR
}

pub unsafe extern "C" fn ExtAudioFileSeek(
    _ext_audio_file: *mut c_void,
    _frame_offset: i64,
) -> i32 {
    PARAM_ERR
}

pub unsafe extern "C" fn ExtAudioFileTell(
    _ext_audio_file: *mut c_void,
    out_frame_offset: *mut i64,
) -> i32 {
    if !out_frame_offset.is_null() {
        // SAFETY: caller-provided writable pointer.
        unsafe { *out_frame_offset = 0 };
    }
    PARAM_ERR
}

pub unsafe extern "C" fn ExtAudioFileGetProperty(
    _ext_audio_file: *mut c_void,
    _property_id: u32,
    _io_property_data_size: *mut u32,
    _out_property_data: *mut c_void,
) -> i32 {
    EXT_INVALID_PROPERTY
}

pub unsafe extern "C" fn ExtAudioFileGetPropertyInfo(
    _ext_audio_file: *mut c_void,
    _property_id: u32,
    _out_size: *mut u32,
    _out_writable: *mut u8,
) -> i32 {
    EXT_INVALID_PROPERTY
}

pub unsafe extern "C" fn ExtAudioFileSetProperty(
    _ext_audio_file: *mut c_void,
    _property_id: u32,
    _in_property_data_size: u32,
    _in_property_data: *const c_void,
) -> i32 {
    EXT_INVALID_PROPERTY
}

exports::exports! {
    functions {
        "AudioFileOpenURL" => AudioFileOpenURL,
        "AudioFileOpenWithCallbacks" => AudioFileOpenWithCallbacks,
        "AudioFileCreateWithURL" => AudioFileCreateWithURL,
        "AudioFileClose" => AudioFileClose,
        "AudioFileGetProperty" => AudioFileGetProperty,
        "AudioFileGetPropertyInfo" => AudioFileGetPropertyInfo,
        "AudioFileReadBytes" => AudioFileReadBytes,
        "AudioFileReadPacketData" => AudioFileReadPacketData,
        "AudioFileWriteBytes" => AudioFileWriteBytes,
        "AudioFileWritePackets" => AudioFileWritePackets,
        "ExtAudioFileOpenURL" => ExtAudioFileOpenURL,
        "ExtAudioFileWrapAudioFileID" => ExtAudioFileWrapAudioFileID,
        "ExtAudioFileCreateWithURL" => ExtAudioFileCreateWithURL,
        "ExtAudioFileDispose" => ExtAudioFileDispose,
        "ExtAudioFileRead" => ExtAudioFileRead,
        "ExtAudioFileWrite" => ExtAudioFileWrite,
        "ExtAudioFileSeek" => ExtAudioFileSeek,
        "ExtAudioFileTell" => ExtAudioFileTell,
        "ExtAudioFileGetProperty" => ExtAudioFileGetProperty,
        "ExtAudioFileGetPropertyInfo" => ExtAudioFileGetPropertyInfo,
        "ExtAudioFileSetProperty" => ExtAudioFileSetProperty,
    }
}
