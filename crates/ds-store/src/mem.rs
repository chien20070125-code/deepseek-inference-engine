//! Host memory the arena and the loader write into.

use crate::{win, Error, Result};

/// A block of host memory, page-locked (ds-cuda `HostBuf` behind a newtype) or ordinary ([`PageMem`]).
///
/// # Safety
/// `ptr()` must stay valid for reads and writes of `len()` bytes, at the same address, for as long as the value
/// lives, and nothing else may access that memory meanwhile.
pub unsafe trait HostMem: Send + Sync {
    fn ptr(&self) -> *mut u8;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Bytes of RAM that programs can still have without taking it from others, and that the system can still promise (RAM and page file; the memory of graphics cards counts
/// there too); 0 if it does not say.
pub fn available_ram() -> u64 {
    let mut s = win::MemoryStatus { len: std::mem::size_of::<win::MemoryStatus>() as u32, ..Default::default() };
    // SAFETY: a structure of the size it says.
    if unsafe { win::GlobalMemoryStatusEx(&mut s) } == 0 { 0 } else { s.available.min(s.page_file[1]) }
}

/// Ordinary (pageable), page-aligned, zeroed memory.
pub struct PageMem {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: PageMem owns its allocation; access goes through &self / &mut self of the owner.
unsafe impl Send for PageMem {}
unsafe impl Sync for PageMem {}

impl PageMem {
    pub fn new(len: usize) -> Result<PageMem> {
        // SAFETY: plain allocation call; the result is checked.
        let p = unsafe { win::VirtualAlloc(std::ptr::null_mut(), len.max(1), win::MEM_COMMIT_RESERVE, win::PAGE_READWRITE) };
        if p.is_null() {
            return Err(Error::Io { what: format!("VirtualAlloc of {len} bytes"), err: std::io::Error::last_os_error() });
        }
        Ok(PageMem { ptr: p as *mut u8, len })
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for len bytes while self lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and &mut self makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

// SAFETY: the allocation lives until drop and does not move.
unsafe impl HostMem for PageMem {
    fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for PageMem {
    fn drop(&mut self) {
        // SAFETY: allocated by VirtualAlloc in new(), freed once.
        unsafe { win::VirtualFree(self.ptr as *mut _, 0, win::MEM_RELEASE) };
    }
}
