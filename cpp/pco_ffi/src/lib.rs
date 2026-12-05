//! C ABI over pco::standalone with ChunkConfig::default(), the same config the Python
//! binding builds from `pcodec.ChunkConfig()` (pco_python/src/config.rs). dtype codes follow
//! slr/util.py: 2 u2, 3 i2, 4 u4, 5 i4, 6 u8, 7 i8, 8 f4, 9 f8.
use pco::standalone::{simple_compress, simple_decompress};
use pco::ChunkConfig;
use std::slice;

unsafe fn comp<T: pco::data_types::Number>(src: *const u8, n: usize, out: *mut *mut u8, out_len: *mut usize) -> i32 {
    let s = slice::from_raw_parts(src as *const T, n);
    match simple_compress(s, &ChunkConfig::default()) {
        Ok(v) => {
            let b = v.into_boxed_slice();
            *out_len = b.len();
            *out = Box::into_raw(b) as *mut u8;
            0
        }
        Err(_) => -1,
    }
}

unsafe fn decomp<T: pco::data_types::Number>(src: *const u8, len: usize, dst: *mut u8, n: usize) -> i32 {
    let s = slice::from_raw_parts(src, len);
    match simple_decompress::<T>(s) {
        Ok(v) => {
            if v.len() != n { return -2; }
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, dst, n * std::mem::size_of::<T>());
            0
        }
        Err(_) => -1,
    }
}

/// Compress n values of dtype `dt` at `src`. On success returns 0 and a buffer to free with slr_pco_free.
#[no_mangle]
pub unsafe extern "C" fn slr_pco_compress(dt: i32, src: *const u8, n: usize, out: *mut *mut u8, out_len: *mut usize) -> i32 {
    match dt {
        2 => comp::<u16>(src, n, out, out_len),
        3 => comp::<i16>(src, n, out, out_len),
        4 => comp::<u32>(src, n, out, out_len),
        5 => comp::<i32>(src, n, out, out_len),
        6 => comp::<u64>(src, n, out, out_len),
        7 => comp::<i64>(src, n, out, out_len),
        8 => comp::<f32>(src, n, out, out_len),
        9 => comp::<f64>(src, n, out, out_len),
        _ => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn slr_pco_free(p: *mut u8, len: usize) {
    if !p.is_null() { drop(Box::from_raw(slice::from_raw_parts_mut(p, len))); }
}

/// Decompress a standalone file holding exactly n values of dtype `dt` into dst.
#[no_mangle]
pub unsafe extern "C" fn slr_pco_decompress(dt: i32, src: *const u8, len: usize, dst: *mut u8, n: usize) -> i32 {
    match dt {
        2 => decomp::<u16>(src, len, dst, n),
        3 => decomp::<i16>(src, len, dst, n),
        4 => decomp::<u32>(src, len, dst, n),
        5 => decomp::<i32>(src, len, dst, n),
        6 => decomp::<u64>(src, len, dst, n),
        7 => decomp::<i64>(src, len, dst, n),
        8 => decomp::<f32>(src, len, dst, n),
        9 => decomp::<f64>(src, len, dst, n),
        _ => -3,
    }
}
