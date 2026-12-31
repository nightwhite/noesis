//! `noesis::std::fs` — Zero-Copy Completion-Ring File I/O & Fixed-Buffer Line Scanner.
//!
//! Built directly on top of [`crate::io_pal`] (`CompletionRing`, `OwnedBuf`, `OwnedFd`):
//! - [`write_file_owned`] & [`read_file_owned`]: Whole-file zero-copy I/O executing through
//!   [`CompletionRing`] (`io_uring` / `epoll` / `kqueue`).
//! - [`FileRingReader`] & [`FileRingWriter`]: Chunked positioned completion-ring file
//!   streaming with reusable [`OwnedBuf`] allocations and `fsync` durability support.
//! - [`RingFileRead`]: [`io::Read`] adapter streaming file bytes through [`FileRingReader`]
//!   and [`CompletionRing`].
//! - [`BufferedLineScanner`]: Zero-copy slice-yielding line and delimiter scanner backed by
//!   a fixed reusable [`OwnedBuf`], cleanly handling `\n`, `\r\n`, partial reads, lines
//!   spanning buffer boundaries, missing trailing newlines, and empty files.

use std::ffi::c_int;
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::io_pal::os::{open_file, OpenMode, OwnedFd};
use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::CompletionRing;

/// Default chunk size (`64 KiB`) for multi-chunk completion-ring file streaming.
pub const DEFAULT_FILE_CHUNK_SIZE: usize = 64 * 1024;

/// Default safety ceiling (`16 MiB`) for a single oversized line in [`BufferedLineScanner`].
pub const DEFAULT_MAX_LINE_LEN: usize = 16 * 1024 * 1024;

const SEEK_SET: c_int = 0;
const SEEK_END: c_int = 2;
const EINTR: i32 = 4;

static NEXT_FS_TOKEN: AtomicU64 = AtomicU64::new(0x1_0000);

fn next_fs_token() -> u64 {
    NEXT_FS_TOKEN.fetch_add(1, Ordering::Relaxed)
}

#[cfg(unix)]
unsafe extern "C" {
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn fsync(fd: c_int) -> c_int;
}

#[cfg(not(unix))]
unsafe fn lseek(_fd: c_int, _offset: i64, _whence: c_int) -> i64 {
    -1
}

#[cfg(not(unix))]
unsafe fn fsync(_fd: c_int) -> c_int {
    -1
}

/// Queries the byte length of an open regular file descriptor via POSIX `lseek(SEEK_END)`.
fn fd_file_size(fd: i32) -> io::Result<Option<usize>> {
    let end = unsafe { lseek(fd, 0, SEEK_END) };
    if end < 0 {
        let err = io::Error::last_os_error();
        // ESPIPE (non-seekable fd such as pipe/fifo) -> fall back to chunked reads.
        if err.raw_os_error() == Some(29) {
            return Ok(None);
        }
        return Err(err);
    }
    let _ = unsafe { lseek(fd, 0, SEEK_SET) };
    let size = usize::try_from(end).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "file size exceeds addressable usize range",
        )
    })?;
    Ok(Some(size))
}

fn ring_pread_once(
    ring: &mut CompletionRing,
    fd: i32,
    mut buf: OwnedBuf,
    offset: u64,
) -> io::Result<(OwnedBuf, usize)> {
    loop {
        let tok = next_fs_token();
        ring.submit_read(tok, fd, buf, Some(offset))?;
        let mut cqe = ring.wait_one()?;
        let returned = cqe.take_buf().ok_or_else(|| {
            io::Error::other("CompletionRing file Read CQE missing expected OwnedBuf")
        })?;
        if cqe.res == -EINTR {
            buf = returned;
            continue;
        }
        let n = cqe.result_usize()?;
        return Ok((returned, n));
    }
}

fn ring_pwrite_once(
    ring: &mut CompletionRing,
    fd: i32,
    mut buf: OwnedBuf,
    offset: u64,
) -> io::Result<(OwnedBuf, usize)> {
    loop {
        let tok = next_fs_token();
        ring.submit_write(tok, fd, buf, Some(offset))?;
        let mut cqe = ring.wait_one()?;
        let returned = cqe.take_buf().ok_or_else(|| {
            io::Error::other("CompletionRing file Write CQE missing expected OwnedBuf")
        })?;
        if cqe.res == -EINTR {
            buf = returned;
            continue;
        }
        let n = cqe.result_usize()?;
        return Ok((returned, n));
    }
}

/// Writes `data` to `path` (creating or truncating the file) through `ring`, returning the
/// exact same [`OwnedBuf`] allocation (`raw_addr()` and `token_id()` preserved).
///
/// For files larger than a single kernel write, remaining chunks are flushed sequentially
/// through `ring` at explicit file offsets while keeping `data` intact.
pub fn write_file_owned<P: AsRef<Path>>(
    ring: &mut CompletionRing,
    path: P,
    data: OwnedBuf,
) -> io::Result<OwnedBuf> {
    let fd = open_file(path.as_ref(), OpenMode::WriteCreateTrunc)?;
    let total = data.len();
    if total == 0 {
        return Ok(data);
    }

    let (data, written) = ring_pwrite_once(ring, fd.as_raw_fd(), data, 0)?;
    if written == total {
        return Ok(data);
    }
    if written == 0 {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "write_file_owned wrote 0 bytes before completing file",
        ));
    }

    // Complete any remaining tail after a short kernel write using a reusable chunk buffer.
    let mut offset = written;
    let mut chunk = OwnedBuf::new((total - offset).min(DEFAULT_FILE_CHUNK_SIZE));
    while offset < total {
        let remaining = &data.as_slice()[offset..];
        let step = remaining.len().min(chunk.capacity());
        chunk.write_bytes(&remaining[..step])?;
        let (returned, n) = ring_pwrite_once(ring, fd.as_raw_fd(), chunk, offset as u64)?;
        chunk = returned;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "write_file_owned short-write tail flush wrote 0 bytes",
            ));
        }
        offset += n;
    }
    Ok(data)
}

/// Reads the entire contents of `path` into a newly allocated zero-copy [`OwnedBuf`]
/// executing through `ring`.
///
/// Handles empty files, single-shot reads, and multi-chunk files (`> 64 KiB` or short reads).
pub fn read_file_owned<P: AsRef<Path>>(ring: &mut CompletionRing, path: P) -> io::Result<OwnedBuf> {
    let fd = open_file(path.as_ref(), OpenMode::ReadOnly)?;
    let Some(file_size) = fd_file_size(fd.as_raw_fd())? else {
        let mut reader = FileRingReader::from_owned_fd(fd, DEFAULT_FILE_CHUNK_SIZE);
        return reader.read_all_owned(ring);
    };

    if file_size == 0 {
        return Ok(OwnedBuf::new(0));
    }

    // For files <= 64 KiB, read directly in a single zero-copy completion-ring op.
    // For larger files, read the first op directly into the destination OwnedBuf and
    // finish any remaining tail in chunks so even short kernel reads complete cleanly.
    let dest = OwnedBuf::new(file_size);
    let (mut dest, first_n) = ring_pread_once(ring, fd.as_raw_fd(), dest, 0)?;
    if first_n == file_size {
        return Ok(dest);
    }

    let mut total_read = first_n;
    if first_n > 0 && total_read < file_size {
        let mut chunk = OwnedBuf::new((file_size - total_read).min(DEFAULT_FILE_CHUNK_SIZE));
        while total_read < file_size {
            chunk.clear();
            let (returned, n) = ring_pread_once(ring, fd.as_raw_fd(), chunk, total_read as u64)?;
            chunk = returned;
            if n == 0 {
                break;
            }
            let copy_len = n.min(file_size - total_read);
            dest.as_full_mut_slice()[total_read..total_read + copy_len]
                .copy_from_slice(&chunk.as_slice()[..copy_len]);
            total_read += copy_len;
        }
    }
    dest.set_len(total_read);
    Ok(dest)
}

// =============================================================================
// 2. FileRingReader & FileRingWriter (Explicit Chunked CompletionRing Streaming)
// =============================================================================

/// Positioned, chunked file reader executing every read through [`CompletionRing`].
pub struct FileRingReader {
    fd: OwnedFd,
    offset: u64,
    chunk_size: usize,
    eof: bool,
    chunks_read: u64,
    bytes_read: u64,
}

impl FileRingReader {
    /// Opens `path` read-only with the default `64 KiB` chunk size.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        Self::with_chunk_size(path, DEFAULT_FILE_CHUNK_SIZE)
    }

    /// Opens `path` read-only with an explicit chunk size (clamped to `>= 1`).
    pub fn with_chunk_size<P: AsRef<Path>>(path: P, chunk_size: usize) -> io::Result<Self> {
        let fd = open_file(path.as_ref(), OpenMode::ReadOnly)?;
        Ok(Self::from_owned_fd(fd, chunk_size))
    }

    /// Wraps an already-open [`OwnedFd`] with an explicit chunk size.
    pub fn from_owned_fd(fd: OwnedFd, chunk_size: usize) -> Self {
        Self {
            fd,
            offset: 0,
            chunk_size: chunk_size.max(1),
            eof: false,
            chunks_read: 0,
            bytes_read: 0,
        }
    }

    /// Current byte read cursor offset.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Configured chunk size in bytes.
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Total bytes read across all completed chunks.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Number of non-empty chunks read through `CompletionRing`.
    pub fn chunks_read(&self) -> u64 {
        self.chunks_read
    }

    /// Returns `true` once EOF (`0`-byte read) has been observed.
    pub fn is_eof(&self) -> bool {
        self.eof
    }

    /// Underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Reads the next chunk at `self.offset` through `ring`, moving `buf` into the ring
    /// and returning the exact same [`OwnedBuf`] allocation and byte count (`0` on EOF).
    pub fn read_chunk(
        &mut self,
        ring: &mut CompletionRing,
        mut buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize)> {
        buf.clear();
        let (buf, n) = ring_pread_once(ring, self.fd.as_raw_fd(), buf, self.offset)?;
        if n == 0 {
            self.eof = true;
        } else {
            self.offset = self.offset.saturating_add(n as u64);
            self.bytes_read = self.bytes_read.saturating_add(n as u64);
            self.chunks_read += 1;
        }
        Ok((buf, n))
    }

    /// Reads the entire remaining file in chunks of `self.chunk_size` through `ring`,
    /// reusing a single chunk [`OwnedBuf`] across all completion-ring submissions.
    pub fn read_all_owned(&mut self, ring: &mut CompletionRing) -> io::Result<OwnedBuf> {
        let mut collected = Vec::new();
        let mut chunk = OwnedBuf::new(self.chunk_size);
        let chunk_addr = chunk.raw_addr();
        loop {
            let (returned, n) = self.read_chunk(ring, chunk)?;
            debug_assert_eq!(returned.raw_addr(), chunk_addr);
            chunk = returned;
            if n == 0 {
                break;
            }
            collected.extend_from_slice(chunk.as_slice());
        }
        Ok(OwnedBuf::from_bytes(&collected))
    }
}

impl fmt::Debug for FileRingReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileRingReader")
            .field("fd", &self.fd)
            .field("offset", &self.offset)
            .field("chunk_size", &self.chunk_size)
            .field("eof", &self.eof)
            .field("chunks_read", &self.chunks_read)
            .field("bytes_read", &self.bytes_read)
            .finish()
    }
}

/// Positioned, chunked file writer executing every write through [`CompletionRing`].
pub struct FileRingWriter {
    fd: OwnedFd,
    offset: u64,
    chunk_size: usize,
    chunks_written: u64,
    bytes_written: u64,
}

impl FileRingWriter {
    /// Creates or truncates `path` for writing with the default `64 KiB` chunk size.
    pub fn create<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        Self::with_chunk_size(path, DEFAULT_FILE_CHUNK_SIZE)
    }

    /// Creates or truncates `path` with an explicit chunk size (clamped to `>= 1`).
    pub fn with_chunk_size<P: AsRef<Path>>(path: P, chunk_size: usize) -> io::Result<Self> {
        let fd = open_file(path.as_ref(), OpenMode::WriteCreateTrunc)?;
        Ok(Self::from_owned_fd(fd, chunk_size))
    }

    /// Wraps an already-open writable [`OwnedFd`] with an explicit chunk size.
    pub fn from_owned_fd(fd: OwnedFd, chunk_size: usize) -> Self {
        Self {
            fd,
            offset: 0,
            chunk_size: chunk_size.max(1),
            chunks_written: 0,
            bytes_written: 0,
        }
    }

    /// Current byte write cursor offset.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Configured chunk size in bytes.
    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Total bytes written across all completed chunks.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Number of chunks written through `CompletionRing`.
    pub fn chunks_written(&self) -> u64 {
        self.chunks_written
    }

    /// Underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Writes `buf` at `self.offset` through `ring`, returning the exact same [`OwnedBuf`].
    pub fn write_chunk(
        &mut self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize)> {
        if buf.is_empty() {
            return Ok((buf, 0));
        }
        let (buf, n) = ring_pwrite_once(ring, self.fd.as_raw_fd(), buf, self.offset)?;
        self.offset = self.offset.saturating_add(n as u64);
        self.bytes_written = self.bytes_written.saturating_add(n as u64);
        if n > 0 {
            self.chunks_written += 1;
        }
        Ok((buf, n))
    }

    /// Writes all bytes of `data` in chunks of `self.chunk_size` through `ring`, reusing a
    /// single [`OwnedBuf`] allocation across every chunk.
    pub fn write_all_chunked(
        &mut self,
        ring: &mut CompletionRing,
        data: &[u8],
    ) -> io::Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        let mut chunk = OwnedBuf::new(self.chunk_size);
        let chunk_addr = chunk.raw_addr();
        let mut written_total = 0usize;
        while written_total < data.len() {
            let end = (written_total + self.chunk_size).min(data.len());
            chunk.write_bytes(&data[written_total..end])?;
            let (returned, n) = self.write_chunk(ring, chunk)?;
            debug_assert_eq!(returned.raw_addr(), chunk_addr);
            chunk = returned;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "FileRingWriter::write_all_chunked wrote 0 bytes",
                ));
            }
            written_total += n;
        }
        Ok(written_total)
    }

    /// Flushes kernel file metadata and dirty pages to disk via POSIX `fsync`.
    pub fn fsync(&self) -> io::Result<()> {
        loop {
            if unsafe { fsync(self.fd.as_raw_fd()) } == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
    }
}

impl fmt::Debug for FileRingWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileRingWriter")
            .field("fd", &self.fd)
            .field("offset", &self.offset)
            .field("chunk_size", &self.chunk_size)
            .field("chunks_written", &self.chunks_written)
            .field("bytes_written", &self.bytes_written)
            .finish()
    }
}

/// [`io::Read`] adapter backed by a [`FileRingReader`] and [`CompletionRing`], allowing
/// [`BufferedLineScanner`] to stream directly from completion-ring file I/O.
pub struct RingFileRead<'a> {
    reader: &'a mut FileRingReader,
    ring: &'a mut CompletionRing,
    staging: Option<OwnedBuf>,
    staged_pos: usize,
}

impl<'a> RingFileRead<'a> {
    /// Creates an [`io::Read`] adapter over `reader` and `ring`.
    pub fn new(reader: &'a mut FileRingReader, ring: &'a mut CompletionRing) -> Self {
        let cap = reader.chunk_size();
        Self {
            reader,
            ring,
            staging: Some(OwnedBuf::new(cap)),
            staged_pos: 0,
        }
    }
}

impl io::Read for RingFileRead<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let mut buf = self
            .staging
            .take()
            .expect("RingFileRead staging buffer present");

        if self.staged_pos >= buf.len() {
            self.staged_pos = 0;
            let (returned, n) = self.reader.read_chunk(self.ring, buf)?;
            buf = returned;
            if n == 0 {
                self.staging = Some(buf);
                return Ok(0);
            }
        }

        let avail = &buf.as_slice()[self.staged_pos..];
        let copy_len = avail.len().min(out.len());
        out[..copy_len].copy_from_slice(&avail[..copy_len]);
        self.staged_pos += copy_len;
        self.staging = Some(buf);
        Ok(copy_len)
    }
}

// =============================================================================
// 3. BufferedLineScanner (Zero-Copy Slice-Yielding Scanner Over Fixed OwnedBuf)
// =============================================================================

/// Zero-copy slice-yielding line and delimiter scanner backed by a fixed reusable [`OwnedBuf`].
///
/// - For every line fitting within the fixed buffer capacity (including lines spanning read
///   and buffer boundaries), [`next_line`](Self::next_line) and
///   [`next_delimited`](Self::next_delimited) return a borrowed `&[u8]` directly inside the
///   reusable [`OwnedBuf`] with **zero heap allocations**.
/// - Handles `\n`, `\r\n` (including `\r\n` split across read/buffer boundaries), partial
///   reads, missing trailing newlines, and empty inputs.
/// - Lines exceeding the fixed buffer capacity seamlessly spill into a reusable scratch
///   buffer up to `max_line_len` (default 16 MiB) without corrupting or truncating valid lines.
pub struct BufferedLineScanner<R> {
    reader: R,
    buf: OwnedBuf,
    pos: usize,
    filled: usize,
    eof: bool,
    overflow: Vec<u8>,
    max_line_len: usize,
    spill_count: usize,
    lines_yielded: u64,
}

impl<R: io::Read> BufferedLineScanner<R> {
    /// Creates a scanner backed by a fixed cacheline-aligned [`OwnedBuf`] of `capacity` bytes.
    pub fn new(reader: R, capacity: usize) -> Self {
        Self::with_owned_buf(reader, OwnedBuf::new(capacity.max(1)))
    }

    /// Creates a scanner reusing a caller-supplied [`OwnedBuf`].
    pub fn with_owned_buf(reader: R, mut buf: OwnedBuf) -> Self {
        assert!(
            buf.capacity() > 0,
            "BufferedLineScanner requires non-zero OwnedBuf capacity"
        );
        buf.clear();
        Self {
            reader,
            buf,
            pos: 0,
            filled: 0,
            eof: false,
            overflow: Vec::new(),
            max_line_len: DEFAULT_MAX_LINE_LEN,
            spill_count: 0,
            lines_yielded: 0,
        }
    }

    /// Configures the maximum byte length allowed for a single line before returning
    /// `ErrorKind::InvalidData`.
    pub fn with_max_line_len(mut self, max_len: usize) -> Self {
        self.max_line_len = max_len.max(1);
        self
    }

    /// Raw allocation address of the fixed reusable [`OwnedBuf`] (for zero-copy verification).
    pub fn buffer_raw_addr(&self) -> usize {
        self.buf.raw_addr()
    }

    /// Capacity of the fixed reusable [`OwnedBuf`] in bytes.
    pub fn buffer_capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Number of times a line exceeded the fixed buffer capacity and used the overflow spill.
    pub fn spill_count(&self) -> usize {
        self.spill_count
    }

    /// Total number of records yielded so far.
    pub fn lines_yielded(&self) -> u64 {
        self.lines_yielded
    }

    /// Consumes the scanner and returns the underlying reusable [`OwnedBuf`].
    pub fn into_owned_buf(self) -> OwnedBuf {
        self.buf
    }

    /// Scans the next `\n` or `\r\n` terminated line (or trailing line at EOF) and returns
    /// a zero-copy byte slice without the line terminator.
    pub fn next_line(&mut self) -> io::Result<Option<&[u8]>> {
        self.scan_until(b'\n', true)
    }

    /// Scans the next line as a UTF-8 `&str` without allocating.
    pub fn next_line_str(&mut self) -> io::Result<Option<&str>> {
        match self.next_line()? {
            Some(bytes) => {
                let s = std::str::from_utf8(bytes)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                Ok(Some(s))
            }
            None => Ok(None),
        }
    }

    /// Scans the next record delimited by `delim` (without stripping `\r`), returning a
    /// zero-copy byte slice excluding the delimiter.
    pub fn next_delimited(&mut self, delim: u8) -> io::Result<Option<&[u8]>> {
        self.scan_until(delim, false)
    }

    fn scan_until(&mut self, delim: u8, strip_cr: bool) -> io::Result<Option<&[u8]>> {
        enum MatchLoc {
            InBuf(usize, usize),
            InOverflow,
            Eof,
        }

        self.overflow.clear();
        let mut spilling = false;

        let loc = loop {
            if self.pos < self.filled {
                let window = &self.buf.as_full_slice()[self.pos..self.filled];
                if let Some(rel) = window.iter().position(|&b| b == delim) {
                    let start = self.pos;
                    let delim_idx = start + rel;
                    self.pos = delim_idx + 1;

                    if spilling {
                        let extra = &self.buf.as_full_slice()[start..delim_idx];
                        if self.overflow.len().saturating_add(extra.len()) > self.max_line_len {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "line exceeds maximum length of {} bytes",
                                    self.max_line_len
                                ),
                            ));
                        }
                        self.overflow.extend_from_slice(extra);
                        if strip_cr && self.overflow.last() == Some(&b'\r') {
                            self.overflow.pop();
                        }
                        break MatchLoc::InOverflow;
                    } else {
                        let mut end = delim_idx;
                        if strip_cr && end > start && self.buf.as_full_slice()[end - 1] == b'\r' {
                            end -= 1;
                        }
                        break MatchLoc::InBuf(start, end);
                    }
                }
            }

            if self.eof {
                if spilling {
                    if self.pos < self.filled {
                        let extra = &self.buf.as_full_slice()[self.pos..self.filled];
                        if self.overflow.len().saturating_add(extra.len()) > self.max_line_len {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "line exceeds maximum length of {} bytes",
                                    self.max_line_len
                                ),
                            ));
                        }
                        self.overflow.extend_from_slice(extra);
                        self.pos = self.filled;
                    }
                    break MatchLoc::InOverflow;
                } else if self.pos < self.filled {
                    let start = self.pos;
                    let end = self.filled;
                    self.pos = self.filled;
                    break MatchLoc::InBuf(start, end);
                } else {
                    break MatchLoc::Eof;
                }
            }

            // Compact unread tail to the start of the fixed buffer so lines crossing
            // a read boundary remain contiguous inside `self.buf` with zero allocations.
            if self.pos > 0 {
                let remaining = self.filled - self.pos;
                if remaining > 0 {
                    self.buf
                        .as_full_mut_slice()
                        .copy_within(self.pos..self.filled, 0);
                }
                self.pos = 0;
                self.filled = remaining;
            }

            // If the fixed buffer is completely full with no delimiter, spill into `overflow`.
            if self.filled == self.buf.capacity() {
                if !spilling {
                    spilling = true;
                    self.spill_count += 1;
                }
                if self.overflow.len().saturating_add(self.filled) > self.max_line_len {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("line exceeds maximum length of {} bytes", self.max_line_len),
                    ));
                }
                self.overflow
                    .extend_from_slice(&self.buf.as_full_slice()[..self.filled]);
                self.pos = 0;
                self.filled = 0;
            }

            // Refill the remaining free tail of the fixed buffer, retrying on EINTR.
            let n = loop {
                let dst = &mut self.buf.as_full_mut_slice()[self.filled..];
                match self.reader.read(dst) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            };
            if n == 0 {
                self.eof = true;
            } else {
                self.filled += n;
            }
        };

        match loc {
            MatchLoc::InBuf(start, end) => {
                self.lines_yielded += 1;
                Ok(Some(&self.buf.as_full_slice()[start..end]))
            }
            MatchLoc::InOverflow => {
                self.lines_yielded += 1;
                Ok(Some(&self.overflow[..]))
            }
            MatchLoc::Eof => Ok(None),
        }
    }
}
