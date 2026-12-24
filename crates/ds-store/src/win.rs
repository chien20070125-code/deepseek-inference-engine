//! The few Win32 calls the loader needs. Files themselves are opened and closed through std.

use std::ffi::c_void;

pub const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
pub const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
pub const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
pub const ERROR_HANDLE_EOF: i32 = 38;
pub const ERROR_IO_PENDING: i32 = 997;
pub const PAGE_READONLY: u32 = 2;
pub const FILE_MAP_READ: u32 = 4;
pub const MEM_COMMIT_RESERVE: u32 = 0x3000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const PAGE_READWRITE: u32 = 4;

#[repr(C)]
pub struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub event: *mut c_void,
}

/// WIN32_MEMORY_RANGE_ENTRY.
#[repr(C)]
pub struct MemoryRange {
    pub addr: *mut c_void,
    pub len: usize,
}

/// MEMORYSTATUSEX; `len`: its size.
#[repr(C)]
#[derive(Default)]
pub struct MemoryStatus {
    pub len: u32,
    pub load: u32,
    pub total: u64,
    pub available: u64,
    pub page_file: [u64; 2],
    pub address_space: [u64; 3],
}

#[link(name = "kernel32")]
extern "system" {
    pub fn ReadFile(file: *mut c_void, buf: *mut u8, len: u32, read: *mut u32, ov: *mut Overlapped) -> i32;
    pub fn CreateIoCompletionPort(file: *mut c_void, port: *mut c_void, key: usize, threads: u32) -> *mut c_void;
    pub fn GetQueuedCompletionStatus(port: *mut c_void, bytes: *mut u32, key: *mut usize, ov: *mut *mut Overlapped, ms: u32) -> i32;
    pub fn CreateFileMappingW(file: *mut c_void, security: *mut c_void, protect: u32, size_high: u32, size_low: u32, name: *const u16) -> *mut c_void;
    pub fn MapViewOfFile(section: *mut c_void, access: u32, offset_high: u32, offset_low: u32, len: usize) -> *mut c_void;
    pub fn UnmapViewOfFile(addr: *const c_void) -> i32;
    pub fn PrefetchVirtualMemory(process: *mut c_void, count: usize, ranges: *const MemoryRange, flags: u32) -> i32;
    pub fn GetCurrentProcess() -> *mut c_void;
    pub fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    pub fn VirtualUnlock(addr: *const c_void, size: usize) -> i32;
    pub fn CancelIoEx(file: *mut c_void, ov: *mut Overlapped) -> i32;
    pub fn CloseHandle(h: *mut c_void) -> i32;
    pub fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    pub fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
}
