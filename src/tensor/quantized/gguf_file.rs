use super::host::{AlignedBytes, QHostStorage};
use super::*;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

// De-wrapped surface (compat->native): the GGUF reader takes/returns the
// concrete native `Device`/`Error`/`Result` (and `Tensor`, already native
// via the quantized module).
use self::layout::{read_string, read_u32, read_u64, value_type};
use crate::tensor::{Device, Error, Result};

/// The GGUF container layout: the single declaration the reader in this module
/// and the writer in [`crate::tensor::gguf_write`] both consume.
///
/// A container is bytes before it is anything else, and every byte of one is
/// decided here - the magic, the version numbers, the order and width of the
/// header fields, the order of the tensor-descriptor fields including the
/// dimension reversal, the metadata value-type ids and the payload alignment
/// rule. Stated once, a reader and a writer of the same file cannot disagree
/// about what the file is; stated twice, they agree only until one is edited.
pub mod layout {
    use super::{TensorInfo, VersionedMagic};
    use crate::tensor::quantized::GgmlDType;
    use crate::tensor::{Error, Result};
    use std::io::Read;

    /// File magic: the four bytes `GGUF`, read little-endian.
    pub const MAGIC: u32 = 0x4655_4747;

    /// The magic as it sits on disk, for checks that peek at a file's first
    /// four bytes instead of parsing it.
    pub const MAGIC_BYTES: [u8; 4] = MAGIC.to_le_bytes();

    /// The version [`crate::tensor::gguf_write::write_gguf`] emits.
    pub const WRITE_VERSION: VersionedMagic = VersionedMagic::GgufV3;

    /// Payload alignment when the metadata declares none.
    pub const DEFAULT_ALIGNMENT: u64 = 32;

    /// The metadata key that overrides [`DEFAULT_ALIGNMENT`].
    pub const ALIGNMENT_KEY: &str = "general.alignment";

    /// Metadata value-type ids, in the order the format assigns them. The
    /// reader dispatches on these; a writer emitting key/value pairs tags them
    /// with the same ids.
    pub mod value_type {
        pub const U8: u32 = 0;
        pub const I8: u32 = 1;
        pub const U16: u32 = 2;
        pub const I16: u32 = 3;
        pub const U32: u32 = 4;
        pub const I32: u32 = 5;
        pub const F32: u32 = 6;
        pub const BOOL: u32 = 7;
        pub const STRING: u32 = 8;
        pub const ARRAY: u32 = 9;
        pub const U64: u32 = 10;
        pub const I64: u32 = 11;
        pub const F64: u32 = 12;
    }

    /// The width of one fixed-width field. Every one is little-endian.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Scalar {
        U32,
        U64,
    }

    /// The container header, in file order: magic, version, tensor count,
    /// key/value count. Both directions traverse this one list, so the order
    /// and the widths are stated once and honoured the same way by each.
    pub const FILE_HEADER: [Scalar; 4] = [Scalar::U32, Scalar::U32, Scalar::U64, Scalar::U64];

    /// Read the listed fields in order, each widened to `u64`.
    pub fn read_scalars<R: Read, const N: usize>(
        r: &mut R,
        fields: &[Scalar; N],
    ) -> Result<[u64; N]> {
        let mut out = [0u64; N];
        for (slot, field) in out.iter_mut().zip(fields) {
            *slot = match field {
                Scalar::U32 => u64::from(read_u32(r)?),
                Scalar::U64 => read_u64(r)?,
            };
        }
        Ok(out)
    }

    /// Append the listed fields in order, each narrowed to its declared width.
    pub fn write_scalars<const N: usize>(
        out: &mut Vec<u8>,
        fields: &[Scalar; N],
        values: &[u64; N],
    ) {
        for (field, value) in fields.iter().zip(values) {
            match field {
                Scalar::U32 => out.extend_from_slice(&(*value as u32).to_le_bytes()),
                Scalar::U64 => out.extend_from_slice(&value.to_le_bytes()),
            }
        }
    }

    pub(super) fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)
            .map_err(|e| Error(format!("gguf read: {e}")))?;
        Ok(u32::from_le_bytes(b))
    }

    pub(super) fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)
            .map_err(|e| Error(format!("gguf read: {e}")))?;
        Ok(u64::from_le_bytes(b))
    }

    /// A string is its byte length as a `u64`, then the bytes.
    /// The buffer grows with the bytes the file holds, never with the length it states.
    pub(super) fn read_string<R: Read>(r: &mut R) -> Result<String> {
        let len = read_u64(r)?;
        let mut buf = Vec::new();
        r.take(len)
            .read_to_end(&mut buf)
            .map_err(|e| Error(format!("gguf read: {e}")))?;
        if buf.len() as u64 != len {
            return Err(Error(format!(
                "gguf read: a string of {len} bytes ends after {}",
                buf.len()
            )));
        }
        String::from_utf8(buf).map_err(|e| Error(format!("gguf string: {e}")))
    }

    /// The writing half of [`read_string`].
    pub fn write_string(out: &mut Vec<u8>, s: &str) {
        write_scalars(out, &[Scalar::U64], &[s.len() as u64]);
        out.extend_from_slice(s.as_bytes());
    }

    /// The file stores dimensions innermost-first; the rest of the stack keeps
    /// them row-major. The mapping is its own inverse, so this one statement of
    /// it serves the reader and the writer alike.
    pub fn flip_dim_order(dims: &mut [usize]) {
        dims.reverse();
    }

    /// The payload begins at the first multiple of `alignment` at or after the
    /// directory's end, and each tensor at the first multiple at or after the
    /// previous one's end; the gaps between are zero padding.
    /// `alignment` is a power of 2, as [`checked_alignment`] holds a read one to.
    pub fn align_up(offset: u64, alignment: u64) -> u64 {
        offset.next_multiple_of(alignment)
    }

    /// `alignment` when it is a power of 2, the only alignments the format allows.
    pub fn checked_alignment(alignment: u64) -> Result<u64> {
        if alignment.is_power_of_two() {
            Ok(alignment)
        } else {
            Err(Error(format!(
                "gguf: alignment {alignment} is not a power of 2"
            )))
        }
    }

    /// One tensor-directory entry, in file order:
    ///
    /// 1. name - `u64` byte length, then the bytes
    /// 2. dimension count - `u32`
    /// 3. the dimensions innermost-first - `u64` each
    /// 4. block dtype id - `u32`
    /// 5. payload offset - `u64`, relative to the aligned start of the data
    ///
    /// The two directions keep their own shapes, because they want different
    /// ones: the writer borrows the name and dims its caller already holds, the
    /// reader hands back owned ones. What they share is this field list and the
    /// order it is walked in.
    pub struct TensorDescriptor<'a> {
        pub name: &'a str,
        /// Row-major, the order the rest of the stack states shapes in.
        pub dims: &'a [usize],
        pub dtype: GgmlDType,
        pub offset: u64,
    }

    impl TensorDescriptor<'_> {
        /// Append this descriptor to `out`.
        pub fn encode(&self, out: &mut Vec<u8>) {
            write_string(out, self.name);
            write_scalars(out, &[Scalar::U32], &[self.dims.len() as u64]);
            let mut dims = self.dims.to_vec();
            flip_dim_order(&mut dims);
            for d in dims {
                write_scalars(out, &[Scalar::U64], &[d as u64]);
            }
            write_scalars(
                out,
                &[Scalar::U32, Scalar::U64],
                &[u64::from(self.dtype.to_u32()), self.offset],
            );
        }

        /// Read one descriptor: the tensor's name and the directory entry it
        /// describes, dimensions restored to row-major.
        ///
        /// The dimensions grow with the bytes the file holds.
        /// A shape whose element count or byte size overflows is refused.
        pub fn decode<R: Read>(r: &mut R) -> Result<(String, TensorInfo)> {
            let name = read_string(r)?;
            let [n_dims] = read_scalars(r, &[Scalar::U32])?;
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                let [d] = read_scalars(r, &[Scalar::U64])?;
                let d = usize::try_from(d)
                    .map_err(|_| Error(format!("gguf: tensor {name}: dimension {d} too large")))?;
                dims.push(d);
            }
            flip_dim_order(&mut dims);
            let [dtype, offset] = read_scalars(r, &[Scalar::U32, Scalar::U64])?;
            let ggml_dtype = GgmlDType::from_u32(dtype as u32)?;
            let fits = dims
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .and_then(|n| (n / ggml_dtype.block_size()).checked_mul(ggml_dtype.type_size()))
                .and_then(|bytes| offset.checked_add(bytes as u64));
            if fits.is_none() {
                return Err(Error(format!(
                    "gguf: tensor {name}: shape {dims:?} at offset {offset} overflows"
                )));
            }
            let info = TensorInfo {
                ggml_dtype,
                shape: dims.into(),
                offset,
            };
            Ok((name, info))
        }
    }
}

/// Refuses a tensor of `len` bytes at `start` that the file behind `r` does not hold,
/// before anything is allocated for it.
fn check_in_file<R: Seek>(r: &mut R, start: u64, len: usize) -> Result<()> {
    let size = r
        .seek(SeekFrom::End(0))
        .map_err(|e| Error::msg(format!("gguf tensor seek: {e}")))?;
    match start.checked_add(len as u64) {
        Some(end) if end <= size => Ok(()),
        _ => Err(Error::msg(format!(
            "gguf tensor of {len} bytes at {start} is past the end of the file ({size} bytes)"
        ))),
    }
}

/// GGUF metadata value with `Result` accessors.
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

fn read_value<R: Read>(r: &mut R, vtype: u32) -> Result<Value> {
    let mut b8 = [0u8; 8];
    Ok(match vtype {
        value_type::U8 => {
            r.read_exact(&mut b8[..1])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::U8(b8[0])
        }
        value_type::I8 => {
            r.read_exact(&mut b8[..1])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::I8(b8[0] as i8)
        }
        value_type::U16 => {
            r.read_exact(&mut b8[..2])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::U16(u16::from_le_bytes([b8[0], b8[1]]))
        }
        value_type::I16 => {
            r.read_exact(&mut b8[..2])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::I16(i16::from_le_bytes([b8[0], b8[1]]))
        }
        value_type::U32 => Value::U32(read_u32(r)?),
        value_type::I32 => {
            r.read_exact(&mut b8[..4])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::I32(i32::from_le_bytes([b8[0], b8[1], b8[2], b8[3]]))
        }
        value_type::F32 => {
            r.read_exact(&mut b8[..4])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::F32(f32::from_le_bytes([b8[0], b8[1], b8[2], b8[3]]))
        }
        value_type::BOOL => {
            r.read_exact(&mut b8[..1])
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::Bool(b8[0] != 0)
        }
        value_type::STRING => Value::String(read_string(r)?),
        value_type::ARRAY => {
            let elem_type = read_u32(r)?;
            if elem_type == value_type::ARRAY {
                return Err(Error("gguf: an array of arrays is not a GGUF value".into()));
            }
            let count = read_u64(r)?;
            // The list grows with the values the file holds, never with the count it states.
            let mut items = Vec::new();
            for _ in 0..count {
                items.push(read_value(r, elem_type)?);
            }
            Value::Array(items)
        }
        value_type::U64 => Value::U64(read_u64(r)?),
        value_type::I64 => {
            r.read_exact(&mut b8)
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::I64(i64::from_le_bytes(b8))
        }
        value_type::F64 => {
            r.read_exact(&mut b8)
                .map_err(|e| Error(format!("gguf: {e}")))?;
            Value::F64(f64::from_le_bytes(b8))
        }
        other => return Err(Error(format!("gguf: unknown value type {other}"))),
    })
}

macro_rules! value_accessor {
    ($fn:ident, $variant:ident, $ty:ty) => {
        pub fn $fn(&self) -> Result<$ty> {
            match self {
                Self::$variant(v) => Ok(*v),
                other => Err(Error::msg(format!(
                    concat!(stringify!($fn), ": not a ", stringify!($variant), " ({:?})"),
                    other
                ))),
            }
        }
    };
}

impl Value {
    value_accessor!(to_u8, U8, u8);
    value_accessor!(to_i8, I8, i8);
    value_accessor!(to_u16, U16, u16);
    value_accessor!(to_i16, I16, i16);
    value_accessor!(to_i32, I32, i32);
    value_accessor!(to_f64, F64, f64);
    value_accessor!(to_bool, Bool, bool);

    /// Which variants carry a whole number, and what number, stated once.
    ///
    /// A metadata key's width is the writer's choice, not the reader's: the same
    /// `block_count` arrives as `U32` from one converter and `I32` from the next. So the
    /// integer is widened to a type that holds every GGUF integer width with its sign
    /// intact, and each accessor below narrows to what it promised.
    fn whole_number(&self) -> Option<i128> {
        Some(match *self {
            Self::U8(v) => v.into(),
            Self::I8(v) => v.into(),
            Self::U16(v) => v.into(),
            Self::I16(v) => v.into(),
            Self::U32(v) => v.into(),
            Self::I32(v) => v.into(),
            Self::U64(v) => v.into(),
            Self::I64(v) => v.into(),
            _ => return None,
        })
    }

    /// Any integer family converts, provided the value fits.
    pub fn to_u32(&self) -> Result<u32> {
        self.to_u64().map(|v| v as u32)
    }

    /// A whole number that is not negative, whichever width it was written at.
    pub fn to_u64(&self) -> Result<u64> {
        self.whole_number()
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| Error::msg(format!("to_u64: not an unsigned value ({self:?})")))
    }

    /// A whole number written signed, or written unsigned in a width narrower than the
    /// answer. `U64` is refused rather than range-checked: a key stored at the full
    /// unsigned width is not a key that was meant to be read as signed.
    pub fn to_i64(&self) -> Result<i64> {
        self.whole_number()
            .filter(|_| !matches!(self, Self::U64(_)))
            .and_then(|v| i64::try_from(v).ok())
            .ok_or_else(|| Error::msg(format!("to_i64: not an integer value ({self:?})")))
    }

    pub fn to_f32(&self) -> Result<f32> {
        match self {
            Self::F32(v) => Ok(*v),
            Self::F64(v) => Ok(*v as f32),
            other => Err(Error::msg(format!("to_f32: not a float value ({other:?})"))),
        }
    }

    #[allow(clippy::inherent_to_string)]
    pub fn to_string(&self) -> Result<&String> {
        match self {
            Self::String(s) => Ok(s),
            other => Err(Error::msg(format!("to_string: not a string ({other:?})"))),
        }
    }

    pub fn to_vec(&self) -> Result<&Vec<Value>> {
        match self {
            Self::Array(v) => Ok(v),
            other => Err(Error::msg(format!("to_vec: not an array ({other:?})"))),
        }
    }
}

/// Tensor directory entry. `shape` is in the row-major order the rest
/// of the stack uses (the GGUF file stores dims reversed; the reader
/// un-reverses).
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub ggml_dtype: GgmlDType,
    pub shape: Shape,
    pub offset: u64,
}

impl TensorInfo {
    pub fn elem_count(&self) -> usize {
        self.shape.elem_count()
    }

    pub fn size_in_bytes(&self) -> usize {
        self.elem_count() / self.ggml_dtype.block_size() * self.ggml_dtype.type_size()
    }

    /// legacy-shaped: read this tensor's blocks from `reader` (offsets
    /// relative to `tensor_data_offset`) and place them on `device`.
    pub fn read<R: Read + Seek>(
        &self,
        reader: &mut R,
        tensor_data_offset: u64,
        device: &Device,
    ) -> Result<QTensor> {
        use std::io::SeekFrom;
        let n = self.size_in_bytes();
        let start = tensor_data_offset
            .checked_add(self.offset)
            .ok_or_else(|| Error::msg("gguf tensor offset overflow"))?;
        check_in_file(reader, start, n)?;
        reader
            .seek(SeekFrom::Start(start))
            .map_err(|e| Error::msg(format!("gguf tensor seek: {e}")))?;
        let mut raw = vec![0u8; n];
        reader
            .read_exact(&mut raw)
            .map_err(|e| Error::msg(format!("gguf tensor read: {e}")))?;
        let qt = QHostTensor::from_bytes(&raw, self.ggml_dtype, self.shape.dims().to_vec())?;
        QTensor::from_native(Arc::new(qt), device)
    }

    /// Zero-copy read from an mmap'd file: slice the tensor bytes DIRECTLY
    /// out of `mmap` instead of `read_exact`ing them into a fresh Vec first.
    /// The loader already holds `mmap: &[u8]` + `tensor_data_offset`, so the
    /// `read`-via-Cursor path above copies the whole model an extra time
    /// (mmap -> raw Vec -> from_bytes' AlignedBytes -> GPU = 2 host copies of
    /// 7.5 GB). This drops the `raw` copy (mmap slice -> AlignedBytes -> GPU).
    pub fn read_slice(
        &self,
        mmap: &[u8],
        tensor_data_offset: u64,
        device: &Device,
    ) -> Result<QTensor> {
        self.read_slice_owned(mmap, tensor_data_offset, device, None)
    }

    /// As `read_slice`, but when `owner` (the `Arc<Mmap>` that backs `mmap`) is
    /// provided, build the native QTensor as a ZERO-COPY VIEW into the mmap
    /// instead of copying its bytes into an owned AlignedBytes buffer. The
    /// `_owner` Arc pins the mmap for the tensor's lifetime (safe: read-only,
    /// never mutated/moved). This removes the last host copy of the model
    /// (mmap -> AlignedBytes, ~7.5 GB) AND the committed heap it occupied - the
    /// GPU upload then reads straight from the mmap view. Falls back to the copy
    /// path when there's no owner or the tensor isn't 8-byte aligned in the file.
    pub fn read_slice_owned(
        &self,
        mmap: &[u8],
        tensor_data_offset: u64,
        device: &Device,
        owner: Option<&Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<QTensor> {
        let n = self.size_in_bytes();
        let start = tensor_data_offset
            .checked_add(self.offset)
            .and_then(|s| usize::try_from(s).ok())
            .ok_or_else(|| Error::msg("gguf tensor offset overflow"))?;
        let end = start
            .checked_add(n)
            .ok_or_else(|| Error::msg("gguf tensor slice overflow"))?;
        let raw = mmap.get(start..end).ok_or_else(|| {
            Error::msg(format!(
                "gguf tensor out of mmap bounds: [{start}..{end}] > {}",
                mmap.len()
            ))
        })?;
        let dims = self.shape.dims().to_vec();
        if let Some(owner) = owner {
            // Zero-copy view (owner Arc pins the backing). view() checks 8-byte
            // alignment; if the tensor isn't aligned in the file it errors, and
            // we fall through to the owned copy below.
            // SAFETY: `raw` above came from `mmap.get(start..end)`, so the
            // range is in bounds of this mapping, and `owner` keeps the mapping
            // alive for as long as the view exists.
            if let Ok(qt) = unsafe {
                QHostTensor::view(
                    owner.clone(),
                    mmap.as_ptr(),
                    start,
                    n,
                    self.ggml_dtype,
                    dims.clone(),
                )
            } {
                return QTensor::from_native(Arc::new(qt), device);
            }
        }
        let qt = QHostTensor::from_bytes(raw, self.ggml_dtype, dims)?;
        QTensor::from_native(Arc::new(qt), device)
    }
}

/// A parsed GGUF whose tensor data stays memory-mapped: the header for lookups
/// plus the mapping every read views into. THE handle to thread through loaders
/// instead of re-opening and re-parsing the file - a re-parse through a plain
/// reader silently drops the mapping and copies every tensor into owned host
/// memory, visible only as committed RAM on exactly the models least able to
/// afford it.
pub struct MappedGguf {
    pub content: Content,
    pub mmap: std::sync::Arc<memmap2::Mmap>,
    /// The mapped file: what page-cache advice about its bytes is addressed to.
    pub file: std::sync::Arc<std::fs::File>,
}

impl std::ops::Deref for MappedGguf {
    type Target = Content;
    fn deref(&self) -> &Content {
        &self.content
    }
}

impl MappedGguf {
    /// Zero-copy read of one tensor, pinned by the mapping.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<QTensor> {
        self.content.tensor_mapped(&self.mmap[..], name, device)
    }

    /// A cursor over the mapped bytes, where callers used to hold `&mut File`.
    pub fn reader(&self) -> std::io::Cursor<&[u8]> {
        std::io::Cursor::new(&self.mmap[..])
    }
}

/// Ask the kernel to read a set of mappings in ahead of use - only when the whole set fits in the
/// memory available now. A model larger than that is served by demand paging: reading it ahead
/// would stream entire files through the page cache in the background, evicting what the model is
/// using and competing on the disk with the reads it actually needs. The decision is the set's,
/// not each file's: every part of a large split model can fit on its own.
pub fn advise_if_it_fits(maps: &[&memmap2::Mmap]) {
    let total: u64 = maps.iter().map(|m| m.len() as u64).sum();
    // The memory this process may take, its control group included.
    if total <= crate::inference::place::layer_executor::available_host_ram_bytes() {
        for m in maps {
            #[cfg(unix)]
            let _ = m.advise(memmap2::Advice::WillNeed);
            #[cfg(not(unix))]
            let _ = m;
        }
    }
}

fn advise_whole_file_if_it_fits(mmap: &memmap2::Mmap) {
    advise_if_it_fits(&[mmap]);
}

/// Open + map + parse in one step, the mapping adopted as the tensor-data owner.
pub fn open_mapped<P: AsRef<std::path::Path>>(path: P) -> Result<MappedGguf> {
    let g = open_mapped_unadvised(path)?;
    advise_whole_file_if_it_fits(&g.mmap);
    Ok(g)
}

/// `open_mapped` without read-ahead advice, for one mapping of a set whose advice is decided
/// for the set as a whole.
pub fn open_mapped_unadvised<P: AsRef<std::path::Path>>(path: P) -> Result<MappedGguf> {
    let path = path.as_ref();
    let file =
        std::fs::File::open(path).map_err(|e| Error(format!("open {}: {e}", path.display())))?;
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .map_err(|e| Error(format!("mmap {}: {e}", path.display())))?;
    let mmap = std::sync::Arc::new(mmap);
    let content = Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())?;
    let file = std::sync::Arc::new(file);
    crate::tensor::mapped::register_file(&mmap, &file);
    Ok(MappedGguf {
        content,
        mmap,
        file,
    })
}

/// Parse over a fresh private mapping of `file`, adopting it as the tensor-data
/// owner - the drop-in upgrade for reader-based sites that hold the File anyway.
pub fn read_mapped_file(file: &std::fs::File) -> Result<Content> {
    let mmap = unsafe { memmap2::Mmap::map(file) }.map_err(|e| Error(format!("gguf mmap: {e}")))?;
    advise_whole_file_if_it_fits(&mmap);
    let mmap = std::sync::Arc::new(mmap);
    Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())
}

/// Header-only parse for metadata probes. The explicit entry point that states no
/// tensor payload will be read, so the call does not look like the dropped-mmap
/// defect the invariant gate hunts for.
/// What a catalogue needs from a header: the architecture, the file type and the parameter
/// count the file declares, read without the vocabulary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeaderFacts {
    pub architecture: Option<String>,
    pub file_type: Option<u64>,
    pub parameter_count: Option<u64>,
    /// The file declares `{architecture}.pooling_type`: its output is a pooled
    /// embedding rather than next-token logits.
    pub pools: bool,
    /// `split.count` when the file is one part of a split set. A part's directory lists only
    /// the tensors it carries, so the set's parameter count is across the parts, not this one's.
    pub split_parts: Option<u64>,
}

/// Read the facts a catalogue lists. The general keys come first in a GGUF and the vocabulary
/// arrays after them, so a few kilobytes are read where the whole header runs to tens of
/// megabytes: the walk stops at the first tokenizer key once it has the parameter count.
///
/// A file that declares no `general.parameter_count` is walked past the vocabulary to the
/// tensor directory, and the count is the sum of the elements its tensors hold.
pub fn read_facts<P: AsRef<std::path::Path>>(path: P) -> Result<HeaderFacts> {
    let path = path.as_ref();
    let f =
        std::fs::File::open(path).map_err(|e| Error(format!("open {}: {e}", path.display())))?;
    let mut r = std::io::BufReader::new(f);
    read_facts_from(&mut r)
}

fn read_facts_from<R: Read + Seek>(r: &mut R) -> Result<HeaderFacts> {
    use layout::value_type;
    use std::io::SeekFrom;
    let [magic, version, tensor_count, kv_count] = layout::read_scalars(r, &layout::FILE_HEADER)?;
    if magic != u64::from(layout::MAGIC) {
        return Err(Error(format!("not a GGUF file (magic {magic:#x})")));
    }
    VersionedMagic::from_u32(version as u32)?;
    fn scalar_len(t: u32) -> Option<u64> {
        Some(match t {
            value_type::U8 | value_type::I8 | value_type::BOOL => 1,
            value_type::U16 | value_type::I16 => 2,
            value_type::U32 | value_type::I32 | value_type::F32 => 4,
            value_type::U64 | value_type::I64 | value_type::F64 => 8,
            _ => return None,
        })
    }
    fn skip<R: Read + Seek>(r: &mut R, t: u32) -> Result<()> {
        if let Some(n) = scalar_len(t) {
            r.seek(SeekFrom::Current(n as i64))
                .map_err(|e| Error(format!("gguf: {e}")))?;
            return Ok(());
        }
        match t {
            value_type::STRING => {
                let n = layout::read_u64(r)?;
                let n = i64::try_from(n)
                    .map_err(|_| Error(format!("gguf: a string of {n} bytes overflows")))?;
                r.seek(SeekFrom::Current(n))
                    .map_err(|e| Error(format!("gguf: {e}")))?;
            }
            value_type::ARRAY => {
                let elem = layout::read_u32(r)?;
                if elem == value_type::ARRAY {
                    return Err(Error("gguf: an array of arrays is not a GGUF value".into()));
                }
                let count = layout::read_u64(r)?;
                if let Some(n) = scalar_len(elem) {
                    let bytes = n
                        .checked_mul(count)
                        .and_then(|b| i64::try_from(b).ok())
                        .ok_or_else(|| {
                            Error(format!("gguf: an array of {count} values overflows"))
                        })?;
                    r.seek(SeekFrom::Current(bytes))
                        .map_err(|e| Error(format!("gguf: {e}")))?;
                } else {
                    for _ in 0..count {
                        skip(r, elem)?;
                    }
                }
            }
            other => return Err(Error(format!("gguf: unknown value type {other}"))),
        }
        Ok(())
    }
    let mut facts = HeaderFacts::default();
    for _ in 0..kv_count {
        let key = layout::read_string(r)?;
        let vtype = layout::read_u32(r)?;
        // The listed keys precede the vocabulary: with the count read the walk stops there.
        // Without it the walk finishes, since the tensor directory follows the vocabulary.
        if key.starts_with("tokenizer.") && facts.parameter_count.is_some() {
            return Ok(facts);
        }
        match key.as_str() {
            "general.architecture" => {
                facts.architecture = read_value(r, vtype)?.to_string().ok().cloned()
            }
            "general.file_type" => facts.file_type = read_value(r, vtype)?.to_u64().ok(),
            "general.parameter_count" => {
                facts.parameter_count = read_value(r, vtype)?.to_u64().ok()
            }
            // A split part: its directory lists only the tensors it carries.
            "split.count" => facts.split_parts = read_value(r, vtype)?.to_u64().ok(),
            k if facts
                .architecture
                .as_deref()
                .is_some_and(|a| k.strip_prefix(a) == Some(".pooling_type")) =>
            {
                facts.pools = true;
                skip(r, vtype)?
            }
            _ => skip(r, vtype)?,
        }
    }
    // No declared count: the reader stands at the tensor directory. Only shapes are read, never
    // tensor data. An empty directory leaves the count absent rather than zero.
    if facts.parameter_count.is_none() {
        if let Some(n) = directory_parameter_count(r, tensor_count)
            .ok()
            .filter(|n| *n > 0)
        {
            facts.parameter_count = Some(n);
        }
    }
    Ok(facts)
}

/// The elements every tensor in the directory holds. An error when the directory cannot be
/// walked.
fn directory_parameter_count<R: Read + Seek>(r: &mut R, tensor_count: u64) -> Result<u64> {
    let mut total: u64 = 0;
    for _ in 0..tensor_count {
        let _name = layout::read_string(r)?;
        let n_dims = layout::read_u32(r)?;
        let mut elems: u64 = 1;
        for _ in 0..n_dims {
            elems = elems.saturating_mul(layout::read_u64(r)?);
        }
        let _dtype = layout::read_u32(r)?;
        let _offset = layout::read_u64(r)?;
        total = total.saturating_add(elems);
    }
    Ok(total)
}

/// Whether `path` is a file that opens with the GGUF magic. A directory, an unreadable
/// file or one shorter than the magic is not.
pub fn has_gguf_magic<P: AsRef<std::path::Path>>(path: P) -> bool {
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok_and(|()| magic == layout::MAGIC_BYTES)
}

/// Parses a header-only GGUF held in memory, such as the metadata a peer sends: no tensor
/// data follows it, so nothing is copied beyond the header.
pub fn read_header_bytes(bytes: &[u8]) -> Result<Content> {
    Content::read(&mut std::io::Cursor::new(bytes))
}

pub fn open_header<P: AsRef<std::path::Path>>(path: P) -> Result<Content> {
    let path = path.as_ref();
    let f =
        std::fs::File::open(path).map_err(|e| Error(format!("open {}: {e}", path.display())))?;
    // The header is read value by value: unbuffered, every integer and string of a vocabulary
    // of two hundred thousand tokens was a system call, and the first chat request waited
    // half a second for it.
    Content::read(&mut std::io::BufReader::with_capacity(1 << 20, f))
}

/// GGUF container version (the reader accepts v2/v3; one loader
/// synthesizes a Content literal with it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionedMagic {
    GgufV1,
    GgufV2,
    GgufV3,
}

impl VersionedMagic {
    /// The version number a variant is written as.
    pub fn to_u32(self) -> u32 {
        match self {
            Self::GgufV1 => 1,
            Self::GgufV2 => 2,
            Self::GgufV3 => 3,
        }
    }

    /// The variant a version number names, for the versions whose container is
    /// the one [`layout`] declares. Version 1 sizes its counts and its string
    /// lengths differently, so it is named here but not parsed.
    pub fn from_u32(version: u32) -> Result<Self> {
        match version {
            2 => Ok(Self::GgufV2),
            3 => Ok(Self::GgufV3),
            v => Err(Error(format!("unsupported GGUF version {v}"))),
        }
    }
}

/// Parsed GGUF container: metadata + tensor directory. ALL-public
/// fields (a loader builds a synthetic Content via a struct literal).
pub struct Content {
    pub magic: VersionedMagic,
    pub metadata: HashMap<String, Value>,
    pub tensor_infos: HashMap<String, TensorInfo>,
    pub tensor_data_offset: u64,
    /// Optional `Arc<Mmap>` (as `dyn Any`) backing the tensor data. When set,
    /// the loader reads weights as zero-copy VIEWS into the mmap (no host copy,
    /// the Arc pins it) instead of copying each tensor into owned host bytes.
    /// Default None -> the copy path. The engine sets this; dev bins don't.
    pub mmap_owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl Content {
    /// The directory entry for `name`, or the one error a missing tensor gives.
    ///
    /// Every read path starts here - through the mapping, through a reader, or host-side  -
    /// so a caller that asks for a name the file does not carry cannot tell which path it
    /// took from the message, there being nothing to tell apart.
    fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor_infos
            .get(name)
            .ok_or_else(|| Error(format!("gguf: no tensor `{name}`")))
    }

    /// Parse a GGUF header AND record what backs the tensor data, in one step.
    ///
    /// `read` leaves `mmap_owner` at None, which is right for a reader that owns no
    /// mapping and wrong everywhere the bytes came from one: the loader then copies
    /// every tensor into owned host memory instead of viewing it. Nothing reports the
    /// difference - the model loads either way - so the copy is only visible as
    /// committed RAM, and it lands on exactly the models that can least afford it,
    /// the ones large enough to have triggered a re-parse in the first place.
    ///
    /// Parsing and adopting the owner together is what keeps them from drifting apart:
    /// a re-parse that forgets the second call is silent, and there is no third place
    /// to notice.
    pub fn read_mapped<R: Read + Seek>(
        r: &mut R,
        owner: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<Self> {
        let mut c = Self::read(r)?;
        c.mmap_owner = Some(owner);
        Ok(c)
    }

    /// Read one tensor out of `data` (the full file bytes this header was parsed
    /// from), honouring `mmap_owner`: parsed over a mapping, the weight is a
    /// zero-copy view pinned by the owner; otherwise an owned host copy. The
    /// reader-based [`Content::tensor`] cannot do this - it has no owner to pin
    /// with - which is how ten call sites silently lost their mmap backing.
    pub fn tensor_mapped(&self, data: &[u8], name: &str, device: &Device) -> Result<QTensor> {
        let info = self.info(name)?;
        info.read_slice_owned(
            data,
            self.tensor_data_offset,
            device,
            self.mmap_owner.as_ref(),
        )
    }

    /// Drop the page-cache residency of one layer's tensors, once they live on a card.
    ///
    /// Loading reads the file front to back, and every byte read stays cached until the
    /// kernel needs the room. On a machine whose RAM is smaller than the file that room is
    /// found by swapping the process's own anonymous memory - its repacked host layers, its
    /// embeddings - which then comes back page by page, mid-decode, from a compressed swap.
    /// Measured on a 42.5 GB model over 64 GB of RAM: 12 GB of the process pushed to zram
    /// during the load, and the same cell decoding anywhere between 1.5 and 2.2 tok/s from one
    /// run to the next depending on what had been pushed. Released here, layer by layer as
    /// each one is uploaded, the cache never holds more than a layer beyond what the host will
    /// actually read. Advice only: a page dropped and touched again comes back from the file.
    pub fn release_layer_pages(&self, layer: usize) {
        let Some(owner) = self.mmap_owner.as_ref() else {
            return;
        };
        let Some(mmap) = owner.downcast_ref::<memmap2::Mmap>() else {
            return;
        };
        self.release_layer_pages_in(mmap, layer);
    }

    /// `release_layer_pages` for a mapping the caller names: the offsets of this header are
    /// relative to `mmap`, which for a part of a split set is the part's own.
    ///
    /// Outside Unix no page is released.
    #[cfg(not(unix))]
    pub fn release_layer_pages_in(&self, _mmap: &memmap2::Mmap, _layer: usize) {}

    /// `release_layer_pages` for a mapping the caller names: the offsets of this header are
    /// relative to `mmap`, which for a part of a split set is the part's own.
    #[cfg(unix)]
    pub fn release_layer_pages_in(&self, mmap: &memmap2::Mmap, layer: usize) {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let prefix = format!("blk.{layer}.");
        let total = mmap.len();
        for (name, info) in self.tensor_infos.iter() {
            if !name.starts_with(&prefix) {
                continue;
            }
            let start = self.tensor_data_offset.saturating_add(info.offset) as usize;
            let a = start / page * page;
            let b = (start + info.size_in_bytes()).div_ceil(page) * page;
            let b = b.min(total);
            if a < b {
                // Read-only shared file mapping: DontNeed discards residency, never data.
                let _ = unsafe {
                    mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, a, b - a)
                };
            }
        }
    }
    /// Parse a GGUF v2/v3 header: magic, metadata KVs, tensor
    /// directory (dims un-reversed to row-major), aligned data offset.
    pub fn read<R: Read + Seek>(r: &mut R) -> Result<Self> {
        let [magic, version, tensor_count, kv_count] =
            layout::read_scalars(r, &layout::FILE_HEADER)?;
        if magic != u64::from(layout::MAGIC) {
            return Err(Error(format!("not a GGUF file (magic {magic:#x})")));
        }
        let magic = VersionedMagic::from_u32(version as u32)?;
        let (tensor_count, kv_count) = (tensor_count as usize, kv_count as usize);

        // The maps grow with the entries the file holds, never with the counts it states.
        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = read_string(r)?;
            let vtype = read_u32(r)?;
            metadata.insert(key, read_value(r, vtype)?);
        }

        let mut tensor_infos = HashMap::new();
        for _ in 0..tensor_count {
            let (name, info) = layout::TensorDescriptor::decode(r)?;
            tensor_infos.insert(name, info);
        }

        let alignment = layout::checked_alignment(
            metadata
                .get(layout::ALIGNMENT_KEY)
                .and_then(|v| v.to_u64().ok())
                .unwrap_or(layout::DEFAULT_ALIGNMENT),
        )?;
        let position = r
            .stream_position()
            .map_err(|e| Error(format!("gguf pos: {e}")))?;
        Ok(Self {
            magic,
            metadata,
            tensor_infos,
            tensor_data_offset: layout::align_up(position, alignment),
            mmap_owner: None,
        })
    }

    /// Read tensor `name`'s blocks and place them on `device`
    /// (signature: reader + name + device).
    pub fn tensor<R: Read + Seek>(
        &self,
        r: &mut R,
        name: &str,
        device: &Device,
    ) -> Result<QTensor> {
        let info = self.info(name)?;
        // Parsed over a mapping, read through it: a zero-copy view pinned by the
        // owner instead of a copy through the reader. Every reader-based caller
        // upgrades the moment its header is parsed mapped, with no signature to
        // change - the reader is only used when there is nothing better.
        if let Some(owner) = self.mmap_owner.as_ref() {
            if let Ok(m) = owner.clone().downcast::<memmap2::Mmap>() {
                return info.read_slice_owned(
                    &m[..],
                    self.tensor_data_offset,
                    device,
                    self.mmap_owner.as_ref(),
                );
            }
        }
        info.read(r, self.tensor_data_offset, device)
    }

    /// Read tensor `name`'s raw blocks into a host-side
    /// [`QHostTensor`] (no device upload - the DiT/QVarBuilder and
    /// zero-copy-view loaders' entry point).
    pub fn host_tensor<R: Read + Seek>(&self, r: &mut R, name: &str) -> Result<QHostTensor> {
        let info = self.info(name)?;
        let start = self
            .tensor_data_offset
            .checked_add(info.offset)
            .ok_or_else(|| Error::msg("gguf tensor offset overflow"))?;
        check_in_file(r, start, info.size_in_bytes())?;
        r.seek(SeekFrom::Start(start))
            .map_err(|e| Error(format!("gguf seek: {e}")))?;
        let mut data = AlignedBytes::zeroed(info.size_in_bytes());
        r.read_exact(data.as_mut_slice())
            .map_err(|e| Error(format!("gguf tensor read: {e}")))?;
        Ok(QHostTensor {
            storage: QHostStorage::Owned(data),
            dtype: info.ggml_dtype,
            dims: info.shape.dims().to_vec(),
            id: crate::tensor::quantized::host::next_tensor_id(),
        })
    }
}

#[cfg(test)]
mod facts_tests {
    use super::*;

    fn kv_string(key: &str, value: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(layout::value_type::STRING.to_le_bytes());
        b.extend((value.len() as u64).to_le_bytes());
        b.extend(value.as_bytes());
        b
    }
    fn kv_u32(key: &str, value: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(layout::value_type::U32.to_le_bytes());
        b.extend(value.to_le_bytes());
        b
    }
    fn kv_strings(key: &str, values: &[&str]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(layout::value_type::ARRAY.to_le_bytes());
        b.extend(layout::value_type::STRING.to_le_bytes());
        b.extend((values.len() as u64).to_le_bytes());
        for v in values {
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        b
    }
    fn header(kvs: &[Vec<u8>]) -> Vec<u8> {
        header_with_tensors(kvs, &[])
    }

    /// A header with a tensor directory: `tensors` are `(name, dims)` in the file's own order.
    fn header_with_tensors(kvs: &[Vec<u8>], tensors: &[(&str, &[usize])]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(layout::MAGIC_BYTES);
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            b.extend(kv);
        }
        for (name, dims) in tensors {
            b.extend((name.len() as u64).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend((dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend((*d as u64).to_le_bytes());
            }
            b.extend(2u32.to_le_bytes()); // GgmlDType::F16
            b.extend(0u64.to_le_bytes()); // offset
        }
        b
    }

    /// The facts are read from the keys before the vocabulary, arrays in between are skipped,
    /// and a declared count ends the walk there - nothing behind the vocabulary can change it.
    #[test]
    fn a_declared_count_ends_the_walk_at_the_vocabulary() {
        let bytes = header(&[
            kv_string("general.architecture", "llama"),
            kv_strings("general.tags", &["chat", "code"]),
            kv_u32("general.file_type", 15),
            kv_u32("general.parameter_count", 7),
            kv_strings("tokenizer.ggml.tokens", &["a", "b", "c"]),
        ]);
        let facts = read_facts_from(&mut std::io::Cursor::new(bytes)).expect("parses");
        assert_eq!(facts.architecture.as_deref(), Some("llama"));
        assert_eq!(facts.file_type, Some(15));
        assert_eq!(facts.parameter_count, Some(7));
    }

    /// A file that declares no count: the walk goes past the vocabulary to the tensor directory
    /// and sums what the tensors hold.
    #[test]
    fn a_missing_count_is_summed_from_the_directory() {
        let bytes = header_with_tensors(
            &[
                kv_string("general.architecture", "qwen3moe"),
                kv_strings("tokenizer.ggml.tokens", &["a", "b"]),
            ],
            &[
                ("token_embd.weight", &[1000, 64]),
                ("blk.0.attn_q.weight", &[64, 64]),
                ("blk.0.ffn_up_exps.weight", &[8, 64, 64]),
            ],
        );
        let facts = read_facts_from(&mut std::io::Cursor::new(bytes)).expect("parses");
        assert_eq!(facts.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(
            facts.parameter_count,
            Some(1000 * 64 + 64 * 64 + 8 * 64 * 64),
            "the sum of what the directory lists"
        );
    }

    /// A part of a split set says so, so a caller knows its summed directory is a share of the
    /// model.
    #[test]
    fn a_split_part_reports_the_set_it_belongs_to() {
        let bytes = header_with_tensors(
            &[
                kv_string("general.architecture", "qwen3moe"),
                kv_u32("split.count", 2),
                kv_u32("split.no", 0),
            ],
            &[("blk.0.attn_q.weight", &[64, 64])],
        );
        let facts = read_facts_from(&mut std::io::Cursor::new(bytes)).expect("parses");
        assert_eq!(facts.split_parts, Some(2));
        assert_eq!(
            facts.parameter_count,
            Some(64 * 64),
            "this file's own share, which the caller must widen across the parts"
        );
    }

    /// A declared count before the vocabulary is read.
    #[test]
    fn a_declared_count_is_read() {
        let bytes = header(&[
            kv_string("general.architecture", "qwen3"),
            kv_u32("general.parameter_count", 600_000_000),
            kv_strings("tokenizer.ggml.tokens", &["a"]),
        ]);
        let facts = read_facts_from(&mut std::io::Cursor::new(bytes)).expect("parses");
        assert_eq!(facts.parameter_count, Some(600_000_000));
        assert!(!facts.pools);
    }

    /// A pooling type under the file's own architecture marks an embedding model; one under
    /// another prefix does not.
    #[test]
    fn a_pooling_type_under_the_architecture_is_read() {
        let bytes = header(&[
            kv_string("general.architecture", "nomic-bert"),
            kv_u32("nomic-bert.pooling_type", 1),
            kv_strings("tokenizer.ggml.tokens", &["a"]),
        ]);
        let facts = read_facts_from(&mut std::io::Cursor::new(bytes)).expect("parses");
        assert!(facts.pools);
        let bytes = header(&[
            kv_string("general.architecture", "llama"),
            kv_u32("bert.pooling_type", 1),
        ]);
        let facts = read_facts_from(&mut std::io::Cursor::new(bytes)).expect("parses");
        assert!(!facts.pools);
    }
}

#[cfg(test)]
mod crafted_header_tests {
    use super::*;

    /// A GGUF v3 header with `tensors` directory entries and `kvs` metadata entries, then `rest`.
    fn header(tensors: u64, kvs: u64, rest: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(layout::MAGIC.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        b.extend(tensors.to_le_bytes());
        b.extend(kvs.to_le_bytes());
        b.extend(rest);
        b
    }

    /// A metadata entry named `key` of type `vtype`, then `value`.
    fn kv(key: &str, vtype: u32, value: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(vtype.to_le_bytes());
        b.extend(value);
        b
    }

    /// A tensor directory entry of `dims`, innermost first, type F32 at offset 0.
    fn tensor(dims: &[u64]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(1u64.to_le_bytes());
        b.extend(b"t");
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b
    }

    /// Each crafted header, a few bytes long, is an error from both readers.
    /// None of them allocates what it states, recurses as deep as it states, or overflows.
    #[test]
    fn a_crafted_header_is_an_error() {
        use layout::value_type::{ARRAY, STRING, U32};
        let mut nested = Vec::new();
        for _ in 0..100_000 {
            nested.extend(ARRAY.to_le_bytes());
            nested.extend(1u64.to_le_bytes());
        }
        let mut array_of_arrays = ARRAY.to_le_bytes().to_vec();
        array_of_arrays.extend(1u64.to_le_bytes());
        array_of_arrays.extend(nested);
        let mut many_strings = STRING.to_le_bytes().to_vec();
        many_strings.extend(u64::MAX.to_le_bytes());
        let mut many_u32 = U32.to_le_bytes().to_vec();
        many_u32.extend(u64::MAX.to_le_bytes());
        // Each case, and whether the header walk of the catalogue also meets the fault.
        // That walk reads the metadata only, so a fault of the tensor directory or of the
        // alignment is the full reader's alone.
        let crafted: Vec<(&str, Vec<u8>, bool)> = vec![
            ("string length", header(0, 1, &u64::MAX.to_le_bytes()), true),
            (
                "string value",
                header(0, 1, &kv("k", STRING, &u64::MAX.to_le_bytes())),
                true,
            ),
            ("kv count", header(0, u64::MAX, &[]), true),
            ("tensor count", header(u64::MAX, 0, &[]), false),
            (
                "array of arrays",
                header(0, 1, &kv("k", ARRAY, &array_of_arrays)),
                true,
            ),
            (
                "array of strings",
                header(0, 1, &kv("k", ARRAY, &many_strings)),
                true,
            ),
            (
                "array of numbers",
                header(0, 1, &kv("k", ARRAY, &many_u32)),
                true,
            ),
            (
                "alignment 0",
                header(0, 1, &kv(layout::ALIGNMENT_KEY, U32, &0u32.to_le_bytes())),
                false,
            ),
            (
                "alignment 3",
                header(0, 1, &kv(layout::ALIGNMENT_KEY, U32, &3u32.to_le_bytes())),
                false,
            ),
            (
                "dimension count",
                {
                    let mut t = 1u64.to_le_bytes().to_vec();
                    t.extend(b"t");
                    t.extend(u32::MAX.to_le_bytes());
                    header(1, 0, &t)
                },
                false,
            ),
            (
                "shape product",
                header(1, 0, &tensor(&[1 << 32, 1 << 32])),
                false,
            ),
        ];
        for (what, bytes, walk_fails) in crafted {
            let read = Content::read(&mut std::io::Cursor::new(&bytes));
            assert!(read.is_err(), "{what}: Content::read");
            let facts = read_facts_from(&mut std::io::Cursor::new(&bytes));
            if walk_fails {
                assert!(facts.is_err(), "{what}: read_facts");
            }
        }
    }

    /// A directory entry whose tensor lies past the end of the file is refused before its bytes
    /// are allocated.
    #[test]
    fn a_tensor_past_the_end_of_the_file_is_refused() {
        let bytes = header(1, 0, &tensor(&[1 << 30, 1 << 20]));
        let content = Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        let mut r = std::io::Cursor::new(&bytes);
        assert!(content.host_tensor(&mut r, "t").is_err());
        assert!(content.tensor(&mut r, "t", &Device::Cpu).is_err());
    }
}
