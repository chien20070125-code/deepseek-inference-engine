//! Pinning and the list of cores, fastest first.

/// Bind the calling thread to one logical CPU (0 to 63). Returns false if the system refused.
pub fn pin_thread(core: usize) -> bool {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(h: isize, mask: usize) -> usize;
        }
        // SAFETY: plain Win32 calls on the current thread's pseudo handle.
        core < 64 && unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << core) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = core;
        false
    }
}

/// `(logical CPU, efficiency class)` of processor group 0, highest class (P cores) first; empty if unknown.
pub fn cores() -> Vec<(usize, u8)> {
    let mut out: Vec<(usize, u8)> = Vec::new();
    #[cfg(windows)]
    {
        extern "system" {
            fn GetSystemCpuSetInformation(info: *mut u8, len: u32, ret: *mut u32, process: isize, flags: u32) -> i32;
        }
        let mut need = 0u32;
        let mut buf: Vec<u8>;
        // SAFETY: first call asks for the size, second fills a buffer of that size.
        unsafe {
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut need, 0, 0);
            buf = vec![0u8; need as usize];
            if GetSystemCpuSetInformation(buf.as_mut_ptr(), need, &mut need, 0, 0) == 0 {
                return out;
            }
        }
        // SYSTEM_CPU_SET_INFORMATION: Size u32 @0, Type u32 @4, Id u32 @8, Group u16 @12, LogicalProcessorIndex u8 @14,
        // CoreIndex u8 @15, LastLevelCacheIndex u8 @16, NumaNodeIndex u8 @17, EfficiencyClass u8 @18
        let mut o = 0;
        while o + 19 <= buf.len() {
            let size = u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]) as usize;
            if size < 19 {
                break;
            }
            if buf[o + 12] == 0 && buf[o + 13] == 0 {
                out.push((buf[o + 14] as usize, buf[o + 18]));
            }
            o += size;
        }
        out.sort_by_key(|&(i, c)| (std::cmp::Reverse(c), i));
    }
    out
}
