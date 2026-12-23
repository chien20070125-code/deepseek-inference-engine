//! A file that is read at explicit positions, never through a shared cursor.

use std::fs::File;
use std::io;

pub(crate) struct PosFile {
    #[cfg(any(unix, windows))]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: std::sync::Mutex<File>,
}

impl PosFile {
    pub(crate) fn new(file: File) -> PosFile {
        #[cfg(any(unix, windows))]
        {
            PosFile { file }
        }
        #[cfg(not(any(unix, windows)))]
        {
            PosFile { file: std::sync::Mutex::new(file) }
        }
    }

    fn read_some(&self, buf: &mut [u8], off: u64) -> io::Result<usize> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            self.file.seek_read(buf, off)
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_at(buf, off)
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
            f.seek(SeekFrom::Start(off))?;
            f.read(buf)
        }
    }

    /// Fill `buf` from absolute position `off`; an early end of file is an `UnexpectedEof` error.
    pub(crate) fn read_exact_at(&self, mut buf: &mut [u8], mut off: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match self.read_some(buf, off) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unexpected end of file")),
                Ok(n) => {
                    buf = &mut buf[n..];
                    off += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}
