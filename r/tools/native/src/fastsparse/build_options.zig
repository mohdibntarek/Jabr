//! Build options for the native dense-front sparse kernels (f64 / i64).
pub const real: []const u8 = "f64";
pub const index: []const u8 = "i64";
pub const cache_l1d: usize = 49152;
pub const cache_l2: usize = 1310720;
pub const cache_l3: usize = 31457280;
pub const cache_line: usize = 64;
pub const blas_mc: usize = 0;
pub const blas_nc: usize = 0;
pub const blas_kc: usize = 0;
