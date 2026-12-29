//! The byte encoding of everything that crosses the socket.
//!
//! Hand-written rather than derived: both ends are this crate at the same
//! version (the handshake refuses anything else), so there is no schema to
//! evolve, and a dependency for it would be the only one this crate has.

use std::io::{self, Read, Write};

/// A frame larger than this is a corrupt length, not a message. The largest
/// real one is a process list, a few hundred bytes per process.
pub const MAX_FRAME: usize = 16 << 20;

const FRAME_HEADER: usize = size_of::<u32>();

/// Cap on upfront `List` allocation before decoding elements, so a corrupt
/// count in a large frame cannot reserve gigabytes for wide element types
/// before the first element fails.
const MAX_LIST_PREALLOC_BYTES: usize = 64 << 10;

/// A message that ended early or held a value its type cannot have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Malformed;

impl From<Malformed> for io::Error {
    fn from(_: Malformed) -> Self {
        io::Error::new(io::ErrorKind::InvalidData, "malformed server message")
    }
}

pub struct Encoder {
    pub bytes: Vec<u8>,
}

impl Encoder {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    pub fn put<T: Wire>(&mut self, value: &T) -> &mut Self {
        value.put(self);
        self
    }
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Decoder<'a> {
    bytes: &'a [u8],
}

impl<'a> Decoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    pub fn take<T: Wire>(&mut self) -> Result<T, Malformed> {
        T::take(self)
    }

    fn raw(&mut self, len: usize) -> Result<&'a [u8], Malformed> {
        if self.bytes.len() < len {
            return Err(Malformed);
        }
        let (head, rest) = self.bytes.split_at(len);
        self.bytes = rest;
        Ok(head)
    }

    /// A length-prefixed byte string, as `Vec<u8>` encodes one, borrowed from
    /// the message rather than copied out of it.
    pub fn bytes(&mut self) -> Result<&'a [u8], Malformed> {
        let len = take_len(self)?;
        self.raw(len)
    }

    /// Whether every byte was consumed. A message with bytes left over was
    /// encoded from a different shape than it is being decoded into.
    pub fn finished(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// A value with a byte encoding.
pub trait Wire: Sized {
    fn put(&self, out: &mut Encoder);
    fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed>;
}

macro_rules! number {
    ($($ty:ty),*) => {$(
        impl Wire for $ty {
            fn put(&self, out: &mut Encoder) {
                out.bytes.extend_from_slice(&self.to_le_bytes());
            }
            fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
                let raw = input.raw(size_of::<$ty>())?;
                Ok(<$ty>::from_le_bytes(raw.try_into().map_err(|_| Malformed)?))
            }
        }
    )*};
}

number!(u8, u16, u32, u64, i8, i16, i32, i64, f32);

impl Wire for bool {
    fn put(&self, out: &mut Encoder) {
        out.bytes.push(u8::from(*self));
    }
    fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
        match input.raw(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Malformed),
        }
    }
}

fn put_len(out: &mut Encoder, len: usize) {
    u32::try_from(len)
        .expect("wire length exceeds u32::MAX")
        .put(out);
}

fn take_len(input: &mut Decoder<'_>) -> Result<usize, Malformed> {
    let len = u32::take(input)? as usize;
    // Every element is at least a byte, so a count beyond what is left is a
    // lie, and believing it would be a huge allocation.
    if len > input.bytes.len() {
        return Err(Malformed);
    }
    Ok(len)
}

impl Wire for Vec<u8> {
    fn put(&self, out: &mut Encoder) {
        put_len(out, self.len());
        out.bytes.extend_from_slice(self);
    }
    fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
        let len = take_len(input)?;
        Ok(input.raw(len)?.to_vec())
    }
}

impl Wire for String {
    fn put(&self, out: &mut Encoder) {
        put_len(out, self.len());
        out.bytes.extend_from_slice(self.as_bytes());
    }
    fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
        let len = take_len(input)?;
        std::str::from_utf8(input.raw(len)?)
            .map(str::to_owned)
            .map_err(|_| Malformed)
    }
}

impl<T: Wire> Wire for Option<T> {
    fn put(&self, out: &mut Encoder) {
        match self {
            None => false.put(out),
            Some(value) => {
                true.put(out);
                value.put(out);
            }
        }
    }
    fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
        match bool::take(input)? {
            false => Ok(None),
            true => Ok(Some(T::take(input)?)),
        }
    }
}

/// A list of anything but bytes, which have their own, flat, encoding above.
pub struct List<T>(pub Vec<T>);

impl<T: Wire> Wire for List<T> {
    fn put(&self, out: &mut Encoder) {
        put_len(out, self.0.len());
        for item in &self.0 {
            item.put(out);
        }
    }
    fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
        let len = take_len(input)?;
        let cap = len.min(MAX_LIST_PREALLOC_BYTES / size_of::<T>().max(1));
        let mut items = Vec::with_capacity(cap);
        for _ in 0..len {
            items.push(T::take(input)?);
        }
        Ok(List(items))
    }
}

/// `Wire` for a struct, field by field in declaration order.
#[macro_export]
macro_rules! wire_struct {
    ($name:ident { $($field:ident),* $(,)? }) => {
        impl $crate::codec::Wire for $name {
            fn put(&self, out: &mut $crate::codec::Encoder) {
                $( $crate::codec::Wire::put(&self.$field, out); )*
            }
            fn take(
                input: &mut $crate::codec::Decoder<'_>,
            ) -> Result<Self, $crate::codec::Malformed> {
                Ok(Self { $( $field: input.take()?, )* })
            }
        }
    };
}

/// Encode `value` as a whole message.
pub fn encode<T: Wire>(value: &T) -> Vec<u8> {
    let mut out = Encoder::new();
    value.put(&mut out);
    out.bytes
}

/// Decode a whole message, refusing one with bytes left over.
pub fn decode<T: Wire>(bytes: &[u8]) -> Result<T, Malformed> {
    let mut input = Decoder::new(bytes);
    let value = T::take(&mut input)?;
    match input.finished() {
        true => Ok(value),
        false => Err(Malformed),
    }
}

/// Write one length-prefixed frame.
pub fn write_frame(stream: &mut impl Write, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "server message too large",
        ));
    }
    // One write, so a frame is never interleaved with another thread's even
    // if a caller forgets the lock.
    let mut frame = Vec::with_capacity(FRAME_HEADER + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(payload);
    stream.write_all(&frame)
}

/// Read one frame, or `None` at a clean end of stream.
pub fn read_frame(stream: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut len = [0u8; FRAME_HEADER];
    let mut read = 0;
    while read == 0 {
        match stream.read(&mut len) {
            Ok(0) => return Ok(None),
            Ok(n) => read = n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    if read < len.len() {
        stream.read_exact(&mut len[read..])?;
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_FRAME {
        return Err(Malformed.into());
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    Ok(Some(payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Sample {
        a: u32,
        b: String,
        c: Option<i64>,
        d: List<Vec<u8>>,
    }
    wire_struct!(Sample { a, b, c, d });

    #[test]
    fn a_struct_round_trips() {
        let bytes = encode(&Sample {
            a: 7,
            b: "seven".into(),
            c: Some(-7),
            d: List(vec![b"x".to_vec(), Vec::new()]),
        });
        let back: Sample = decode(&bytes).unwrap();
        assert_eq!(back.a, 7);
        assert_eq!(back.b, "seven");
        assert_eq!(back.c, Some(-7));
        assert_eq!(back.d.0, vec![b"x".to_vec(), Vec::new()]);
    }

    #[test]
    fn a_truncated_or_padded_message_is_refused() {
        let bytes = encode(&(5u32));
        assert_eq!(decode::<u64>(&bytes).err(), Some(Malformed));
        let mut long = bytes.clone();
        long.push(0);
        assert_eq!(decode::<u32>(&long).err(), Some(Malformed));
    }

    #[test]
    fn a_length_beyond_the_message_is_refused_before_allocating() {
        let bytes = encode(&u32::MAX);
        assert_eq!(decode::<Vec<u8>>(&bytes).err(), Some(Malformed));
    }

    #[test]
    fn frames_round_trip_and_end_cleanly() {
        let mut wire = Vec::new();
        write_frame(&mut wire, b"one").unwrap();
        write_frame(&mut wire, b"").unwrap();
        let mut reader = wire.as_slice();
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"one");
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"");
        assert!(read_frame(&mut reader).unwrap().is_none());
    }

    #[test]
    fn numbers_and_bools_round_trip_and_invalid_bools_are_refused() {
        macro_rules! check_bounds {
            ($($ty:ty),*) => {$(
                for value in [<$ty>::MIN, 0, <$ty>::MAX] {
                    assert_eq!(decode::<$ty>(&encode(&value)).unwrap(), value);
                }
            )*};
        }
        check_bounds!(u8, u16, u32, u64, i8, i16, i32, i64);

        for value in [
            0.0f32,
            -0.0,
            f32::MIN,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert_eq!(
                decode::<f32>(&encode(&value)).unwrap().to_bits(),
                value.to_bits()
            );
        }

        assert!(!decode::<bool>(&encode(&false)).unwrap());
        assert!(decode::<bool>(&encode(&true)).unwrap());
        assert_eq!(decode::<bool>(&[]), Err(Malformed));
        assert_eq!(decode::<bool>(&[2]), Err(Malformed));
        assert_eq!(decode::<bool>(&[0xff]), Err(Malformed));
    }

    #[test]
    fn strings_and_borrowed_bytes_validate_utf8_and_bounds() {
        for text in ["", "ascii", "rosemary-\u{1f33f}"] {
            assert_eq!(decode::<String>(&encode(&text.to_owned())).unwrap(), text);
        }
        let invalid_utf8 = encode(&vec![0xffu8, 0xfe]);
        assert_eq!(decode::<String>(&invalid_utf8), Err(Malformed));

        let mut enc = Encoder::default();
        enc.put(&b"first".to_vec()).put(&Vec::<u8>::new());
        let mut dec = Decoder::new(&enc.bytes);
        assert!(!dec.finished());
        assert_eq!(dec.bytes().unwrap(), b"first");
        assert_eq!(dec.bytes().unwrap(), b"");
        assert!(dec.finished());

        let mut truncated_len = Decoder::new(&[1, 2]);
        assert_eq!(truncated_len.bytes(), Err(Malformed));
        let mut short_body = Decoder::new(&[4, 0, 0, 0, b'a', b'b']);
        assert_eq!(short_body.bytes(), Err(Malformed));
    }

    #[test]
    fn options_and_lists_refuse_invalid_tags_and_truncated_elements() {
        assert_eq!(decode::<Option<u32>>(&encode(&None::<u32>)).unwrap(), None);
        assert_eq!(
            decode::<Option<u32>>(&encode(&Some(9u32))).unwrap(),
            Some(9)
        );
        assert_eq!(decode::<Option<u32>>(&[2]), Err(Malformed));
        assert_eq!(decode::<Option<u32>>(&[1, 0, 0]), Err(Malformed));
        assert_eq!(decode::<Option<u32>>(&[0, 0]), Err(Malformed));

        assert_eq!(
            decode::<List<u32>>(&encode(&List::<u32>(Vec::new())))
                .unwrap()
                .0,
            Vec::<u32>::new()
        );
        assert_eq!(
            decode::<List<u32>>(&encode(&List(vec![1u32, 2, 3])))
                .unwrap()
                .0,
            vec![1, 2, 3]
        );
        // Two u32 elements claimed, but only six bytes remain.
        let mut truncated = encode(&2u32);
        truncated.extend_from_slice(&[1, 0, 0, 0, 2, 0]);
        assert_eq!(decode::<List<u32>>(&truncated).err(), Some(Malformed));
    }

    #[test]
    fn a_wide_list_with_a_corrupt_count_does_not_over_allocate() {
        #[allow(dead_code)]
        struct Wide([u8; 256 * 1024]);
        impl Wire for Wide {
            fn put(&self, out: &mut Encoder) {
                false.put(out);
            }
            fn take(input: &mut Decoder<'_>) -> Result<Self, Malformed> {
                let _ = bool::take(input)?;
                Err(Malformed)
            }
        }
        // Without a preallocation cap, 1 MiB of remaining bytes would request
        // 256 GiB up front before failing on the first invalid element.
        let count: u32 = 1 << 20;
        let mut bytes = Vec::with_capacity(FRAME_HEADER + count as usize);
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.resize(FRAME_HEADER + count as usize, 2);
        assert_eq!(decode::<List<Wide>>(&bytes).err(), Some(Malformed));
    }

    #[test]
    fn read_frame_rejects_truncated_header_and_truncated_payload() {
        for partial in [&[1u8][..], &[1, 2], &[1, 2, 3]] {
            let mut reader = partial;
            let err = read_frame(&mut reader).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }

        let mut trailing = Vec::new();
        write_frame(&mut trailing, b"ok").unwrap();
        trailing.extend_from_slice(&[5, 0]);
        let mut reader = trailing.as_slice();
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"ok");
        assert_eq!(
            read_frame(&mut reader).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );

        let mut short_payload = 5u32.to_le_bytes().to_vec();
        short_payload.extend_from_slice(b"abc");
        let mut reader = short_payload.as_slice();
        assert_eq!(
            read_frame(&mut reader).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn read_frame_handles_short_reads_and_interrupts() {
        struct Fragmented<'a> {
            bytes: &'a [u8],
            interrupt_next: bool,
        }

        impl Read for Fragmented<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.interrupt_next {
                    self.interrupt_next = false;
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                self.interrupt_next = true;
                if self.bytes.is_empty() || buf.is_empty() {
                    return Ok(0);
                }
                buf[0] = self.bytes[0];
                self.bytes = &self.bytes[1..];
                Ok(1)
            }
        }

        let mut wire = Vec::new();
        write_frame(&mut wire, b"hello").unwrap();
        write_frame(&mut wire, b"").unwrap();
        let mut reader = Fragmented {
            bytes: &wire,
            interrupt_next: true,
        };
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"hello");
        assert_eq!(read_frame(&mut reader).unwrap().unwrap(), b"");
        assert!(read_frame(&mut reader).unwrap().is_none());

        struct Failing(io::ErrorKind);
        impl Read for Failing {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::from(self.0))
            }
        }
        assert_eq!(
            read_frame(&mut Failing(io::ErrorKind::TimedOut))
                .unwrap_err()
                .kind(),
            io::ErrorKind::TimedOut
        );
    }

    #[test]
    fn frame_size_limit_is_enforced_on_read_and_write() {
        let mut wire = Vec::new();
        let oversized = vec![0u8; MAX_FRAME + 1];
        let err = write_frame(&mut wire, &oversized).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(wire.is_empty());

        let exact = vec![0x5au8; MAX_FRAME];
        write_frame(&mut wire, &exact).unwrap();
        let mut reader = wire.as_slice();
        assert_eq!(read_frame(&mut reader).unwrap().unwrap().len(), MAX_FRAME);
        assert!(read_frame(&mut reader).unwrap().is_none());

        for bad_len in [(MAX_FRAME + 1) as u32, u32::MAX] {
            let header = bad_len.to_le_bytes();
            let mut reader = header.as_slice();
            let err = read_frame(&mut reader).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
        assert_eq!(
            io::Error::from(Malformed).kind(),
            io::ErrorKind::InvalidData
        );
    }
}
