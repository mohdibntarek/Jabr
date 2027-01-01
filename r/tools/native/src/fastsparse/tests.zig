//! Unit-test root of the native sparse kernels, run by `zig build test`
//! (they need libc for `std.heap.c_allocator`, unlike the `jabr.zig` tests).

test {
    _ = @import("amd.zig");
    _ = @import("api.zig");
    _ = @import("blas3.zig");
    _ = @import("chol.zig");
    _ = @import("chol_rightlooking.zig");
    _ = @import("chol_supernodal.zig");
    _ = @import("cpuconfig.zig");
    _ = @import("dense_core.zig");
    _ = @import("lu_structured.zig");
    _ = @import("matrices.zig");
    _ = @import("ord_extra.zig");
    _ = @import("ord_geo_nd.zig");
    _ = @import("qr_core.zig");
    _ = @import("spin_pool.zig");
    _ = @import("supernodal.zig");
    _ = @import("symbolic.zig");
    _ = @import("thread_pool.zig");
    _ = @import("types.zig");
}
