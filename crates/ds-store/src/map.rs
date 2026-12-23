//! Rows of a long prompt through a mapping of the file. A row that the OS has cached then costs a page fault, not a call into the
//! cache manager, and the rows that it has not are asked from the disk many at once. Rows of windows stay with the reading threads of
//! [`crate::RowReader`]; an unreadable page stops the process here, where a read would return an error.

use crate::rows::{finish_chunk, Job, Shared};
use crate::{win, Error, Result};
use std::ffi::c_void;
use std::fs::File;
use std::os::windows::io::AsRawHandle;
use std::sync::{Arc, Mutex};

/// Rows a thread takes at once: with a few threads that is what the disk has under way for a long prompt, and a window's rows queue
/// behind it.
pub(crate) const CHUNK: usize = 256;
/// Rows through one view before a new one takes its place. Each leaves a page of the table in the working set, which only unmapping
/// gives back to the file cache: at most about 2 GB.
const VIEW_ROWS: u64 = 512 << 10;

struct View(*const u8);

// SAFETY: read-only memory that stays mapped while the View lives.
unsafe impl Send for View {}
unsafe impl Sync for View {}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: mapped by MapViewOfFile, unmapped once, and no reader holds it any more.
        unsafe { win::UnmapViewOfFile(self.0.cast()) };
    }
}

pub(crate) struct Map {
    section: *mut c_void,
    /// The view that new chunks use, and the rows that have gone through it.
    now: Mutex<(Arc<View>, u64)>,
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}

fn view(section: *mut c_void) -> std::io::Result<Arc<View>> {
    // SAFETY: a read-only section; 0 bytes = all of it.
    let p = unsafe { win::MapViewOfFile(section, win::FILE_MAP_READ, 0, 0, 0) };
    if p.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    Ok(Arc::new(View(p as *const u8)))
}

impl Map {
    pub(crate) fn new(file: &File, what: &str) -> Result<Map> {
        let err = |err| Error::Io { what: format!("mapping {what}"), err };
        // SAFETY: an open file; the whole of it, read-only, without a name.
        let section = unsafe { win::CreateFileMappingW(file.as_raw_handle() as _, std::ptr::null_mut(), win::PAGE_READONLY, 0, 0, std::ptr::null()) };
        if section.is_null() {
            return Err(err(std::io::Error::last_os_error()));
        }
        match view(section) {
            Ok(v) => Ok(Map { section, now: Mutex::new((v, 0)) }),
            Err(e) => {
                // SAFETY: the section made above.
                unsafe { win::CloseHandle(section) };
                Err(err(e))
            }
        }
    }

    /// The view for `rows` rows more.
    fn take(&self, rows: u64) -> Arc<View> {
        let mut now = self.now.lock().unwrap_or_else(|p| p.into_inner());
        let mut old = None;
        if now.1 >= VIEW_ROWS {
            // without room for a second view the first one serves on
            if let Ok(v) = view(self.section) {
                old = Some(std::mem::replace(&mut now.0, v));
            }
            now.1 = 0;
        }
        now.1 += rows;
        let v = now.0.clone();
        drop(now);
        // unmapping takes as long as reading the rows did: a thread of its own does it (here, if none can be started)
        if let Some(v) = old {
            let _ = std::thread::Builder::new().stack_size(64 << 10).spawn(move || drop(v));
        }
        v
    }

    /// Read the rows of `jobs` (all of long prompts) into `buf` and hand them on. `offset` + row * bytes lies in the file.
    pub(crate) fn read(&self, sh: &Shared, jobs: &[Job], buf: &mut Vec<u8>, ranges: &mut Vec<win::MemoryRange>) {
        let rb = sh.row_bytes;
        let v = self.take(jobs.len() as u64);
        // SAFETY: rows were checked against the table, and the table against the file, which cannot shrink while it is mapped.
        let at = |row: u64| unsafe { v.0.add(sh.offset as usize + row as usize * rb) };
        ranges.clear();
        ranges.extend(jobs.iter().map(|j| win::MemoryRange { addr: at(j.row) as *mut c_void, len: rb }));
        // one call for all rows that are not in memory; without it they would be read one fault at a time. A hint: nothing to check.
        // SAFETY: ranges inside the view.
        unsafe { win::PrefetchVirtualMemory(win::GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
        buf.resize(jobs.len() * rb, 0);
        for (j, dst) in jobs.iter().zip(buf.chunks_mut(rb)) {
            // SAFETY: as above; the page faults happen here, outside every lock.
            unsafe { std::ptr::copy_nonoverlapping(at(j.row), dst.as_mut_ptr(), rb) };
        }
        finish_chunk(sh, jobs, buf);
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: the section made in new(), closed once; views keep it alive until they are unmapped.
        unsafe { win::CloseHandle(self.section) };
    }
}
