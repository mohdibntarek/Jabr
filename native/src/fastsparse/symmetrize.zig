const std = @import("std");
const matrices = @import("matrices.zig");
const types = @import("types.zig");
const Real = types.Real;
const Index = types.Index;
fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}
threadlocal var g_herm_cursor: []usize = &.{};

fn ensureHermCursor(need: usize) ?[]usize {
    if (g_herm_cursor.len < need) {
        const newcap = @max(need, @max(@as(usize, 64), 2 * g_herm_cursor.len));
        const next = @import("alloc.zig").smp.alloc(usize, newcap) catch return null;
        if (g_herm_cursor.len != 0) @import("alloc.zig").smp.free(g_herm_cursor);
        g_herm_cursor = next;
    }
    return g_herm_cursor[0..need];
}

pub fn isHermitianFull(mat: *const matrices.Mat) bool {
    const n = mat.colptr.len - 1;
    if (mat.n != @as(u64, @intCast(n))) return false;
    // Fast path for a fully stored dense CSC (the dense Cholesky method): when
    // every column is 1..n in order, mirror lookups are direct array indices
    // instead of a binary search per stored lower entry.
    if (mat.nzval.len == n * n) {
        const colptr = mat.colptr;
        const nzval = mat.nzval;
        const ni: Index = @intCast(n);
        var full = true;
        var jj: usize = 1;
        while (jj <= n) : (jj += 1) {
            if (colptr[jj] - colptr[jj - 1] != ni) {
                full = false;
                break;
            }
        }
        // The matrix invariant guarantees ascending row indices in 1..n; n
        // entries per column therefore identify the canonical row sequence
        // 1..n without a rowval scan. Compare the two triangles by cache-sized
        // tiles so both blocks stream contiguously (off-diagonal tiles stage
        // one side in a stack tile and compare against the mirrored tile).
        if (full) {
            const B = 32;
            var tile: [B * B]Real = undefined;
            var c0: usize = 0;
            while (c0 < n) : (c0 += B) {
                const cw = @min(B, n - c0);
                var r0: usize = c0;
                while (r0 < n) : (r0 += B) {
                    const rw = @min(B, n - r0);
                    if (r0 == c0) {
                        // Diagonal tile: compare lower entries within it.
                        var lc: usize = 0;
                        while (lc < cw) : (lc += 1) {
                            const c = c0 + lc;
                            var lr: usize = lc + 1;
                            while (lr < cw) : (lr += 1) {
                                const r = c0 + lr;
                                if (nzval[c * n + r] != nzval[r * n + c]) return false;
                            }
                        }
                    } else {
                        // Lower off-diagonal tile rows r0.., columns c0...
                        var lc: usize = 0;
                        while (lc < cw) : (lc += 1) {
                            const col = c0 + lc;
                            const src_off = col * n + r0;
                            @memcpy(tile[lc * rw .. lc * rw + rw], nzval[src_off .. src_off + rw]);
                        }
                        var lr: usize = 0;
                        while (lr < rw) : (lr += 1) {
                            const col = r0 + lr;
                            const mir_off = col * n + c0;
                            lc = 0;
                            while (lc < cw) : (lc += 1) {
                                if (tile[lc * rw + lr] != nzval[mir_off + lc]) return false;
                            }
                        }
                    }
                }
            }
            return true;
        }
    }
    // General sparse path: one monotone cursor per column. Columns are visited
    // in increasing j, so the mirror row lookup j inside column i only
    // moves forward; the total work is O(nnz + n) rather than a binary search
    // per stored lower entry.
    const cur = ensureHermCursor(n + 1) orelse return false;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        cur[j] = @intCast(mat.colptr[j - 1] - 1);
    }
    var lower: usize = 0;
    var diag: usize = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        const c0: usize = @intCast(mat.colptr[j - 1] - 1);
        const c1: usize = @intCast(mat.colptr[j] - 1);
        var p: usize = c0;
        while (p < c1) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i == j) {
                diag += 1;
                continue;
            }
            if (i < j) continue;
            lower += 1;
            const d1: usize = @intCast(mat.colptr[i] - 1);
            var pos: usize = cur[i];
            while (pos < d1 and @as(usize, @intCast(mat.rowval[pos])) < j) : (pos += 1) {}
            cur[i] = pos;
            if (pos >= d1 or @as(usize, @intCast(mat.rowval[pos])) != j) return false;
            if (mat.nzval[pos] != mat.nzval[p]) return false;
        }
    }
    return 2 * lower + diag == mat.nzval.len;
}

/// True when `mat` (1-based CSC) stores strictly-upper entries but no
/// strictly-lower ones: an upper-triangle-only input that the lower-triangle
/// readers would otherwise silently reduce to its diagonal.
pub fn isStrictUpperOnly(mat: *const matrices.Mat) bool {
    const n = mat.colptr.len - 1;
    var upper = false;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const c0: usize = @intCast(mat.colptr[j - 1] - 1);
        const c1: usize = @intCast(mat.colptr[j] - 1);
        var p: usize = c0;
        while (p < c1) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i > j) return false;
            if (i < j) upper = true;
        }
    }
    return upper;
}

/// Symmetric-normalize `src` with Julia `_symmetricize`'s full-matrix alias
/// fast path: when `src` already stores the complete symmetric matrix, borrow
/// it instead of rebuilding; otherwise materialize a new matrix in `owned`.
pub fn symmetrizeView(
    allocator: std.mem.Allocator,
    src: *const matrices.Mat,
    owned: *?matrices.Mat,
) !*const matrices.Mat {
    if (isHermitianFull(src)) return src;
    owned.* = try symmetrize(allocator, src);
    return if (owned.*) |*m| m else unreachable;
}

pub fn symmetrize(allocator: std.mem.Allocator, mat: *const matrices.Mat) !matrices.Mat {
    const n = try toUsize(mat.n);
    if (n == 0) return error.BadMatrix;
    if (mat.nzval.len == n * n) {
        const ni: Index = std.math.cast(Index, n) orelse return error.SizeOverflow;
        var full = true;
        var cj: usize = 1;
        while (cj <= n) : (cj += 1) {
            if (mat.colptr[cj] - mat.colptr[cj - 1] != ni) {
                full = false;
                break;
            }
        }
        if (full) {
            // Dense full-pattern fast path: lower entries (including the
            // diagonal) copy straight across per column; the strictly-upper
            // triangle is the transpose of the stored lower triangle, staged
            // in cache-sized tiles so both source and destination stream.
            const out_cp = try allocator.alloc(Index, n + 1);
            errdefer allocator.free(out_cp);
            const out_rv = try allocator.alloc(Index, n * n);
            errdefer allocator.free(out_rv);
            const out_v = try allocator.alloc(Real, n * n);
            errdefer allocator.free(out_v);
            out_cp[0] = 1;
            var jc: usize = 1;
            while (jc <= n) : (jc += 1) {
                out_cp[jc] = @intCast(jc * n + 1);
                const dst_base = (jc - 1) * n;
                var ir: usize = 1;
                while (ir <= n) : (ir += 1) out_rv[dst_base + ir - 1] = @intCast(ir);
            }
            const B = 32;
            var tile: [B * B]Real = undefined;
            var c0: usize = 0;
            while (c0 < n) : (c0 += B) {
                const c1 = @min(c0 + B, n);
                const cw = c1 - c0;
                // Lower triangle (including diagonal) for columns in block:
                // contiguous source/destination segments.
                var c = c0;
                while (c < c1) : (c += 1) {
                    const src_col = @as(usize, @intCast(mat.colptr[c])) - 1;
                    const cnt = n - c;
                    @memcpy(out_v[c * n + c .. c * n + c + cnt], mat.nzval[src_col + c .. src_col + c + cnt]);
                }
                // Strictly-upper rows from earlier column blocks.
                var r0: usize = 0;
                while (r0 < c0) : (r0 += B) {
                    const r1 = @min(r0 + B, c0);
                    const rw = r1 - r0;
                    var lr: usize = 0;
                    while (lr < rw) : (lr += 1) {
                        const rr = r0 + lr;
                        const src_col = @as(usize, @intCast(mat.colptr[rr])) - 1;
                        @memcpy(tile[lr * cw .. lr * cw + cw], mat.nzval[src_col + c0 .. src_col + c0 + cw]);
                    }
                    var lc: usize = 0;
                    while (lc < cw) : (lc += 1) {
                        const cc = c0 + lc;
                        const dst_off = cc * n + r0;
                        lr = 0;
                        while (lr < rw) : (lr += 1) {
                            out_v[dst_off + lr] = tile[lr * cw + lc];
                        }
                    }
                }
                // Upper entries within the diagonal block: lower mirror is
                // inside the same block (small scalar loop, cache resident).
                c = c0;
                while (c < c1) : (c += 1) {
                    var r: usize = c0;
                    while (r < c) : (r += 1) {
                        const src_col = @as(usize, @intCast(mat.colptr[r])) - 1;
                        out_v[c * n + r] = mat.nzval[src_col + c];
                    }
                }
            }
            return .{
                .dim = mat.dim,
                .N = mat.N,
                .n = mat.n,
                .nnz = @intCast(n * n),
                .colptr = out_cp,
                .rowval = out_rv,
                .nzval = out_v,
            };
        }
    }
    const colptr = mat.colptr;
    const rowval = mat.rowval;
    const nzval = mat.nzval;

    // updeg[c] = number of strictly-lower entries in row c (the upper mirrors
    // of column c).
    const updeg = try allocator.alloc(Index, n + 1);
    defer allocator.free(updeg);
    @memset(updeg, 0);
    var r: usize = 1;
    while (r <= n) : (r += 1) {
        const c0: usize = @intCast(colptr[r - 1] - 1);
        const c1: usize = @intCast(colptr[r] - 1);
        var p: usize = c0;
        while (p < c1) : (p += 1) {
            const i = rowval[p];
            if (i > @as(Index, @intCast(r))) updeg[@intCast(i)] += 1;
        }
    }

    // fcp[c] (1-based, index 0 dummy) = start of column c in the output;
    // fcp[c+1] = fcp[c] + size(column c), so column c spans fcp[c]..fcp[c+1]-1.
    const fcp = try allocator.alloc(Index, n + 2);
    defer allocator.free(fcp);
    fcp[0] = 1;
    fcp[1] = 1;
    var c: usize = 1;
    while (c <= n) : (c += 1) {
        var lo: Index = 0;
        var hasdiag = false;
        const c0: usize = @intCast(colptr[c - 1] - 1);
        const c1: usize = @intCast(colptr[c] - 1);
        var p: usize = c0;
        while (p < c1) : (p += 1) {
            const i = rowval[p];
            const ci: Index = @intCast(c);
            if (i > ci) lo += 1;
            if (i == ci) hasdiag = true;
        }
        fcp[c + 1] = fcp[c] + updeg[c] + (if (hasdiag) @as(Index, 1) else 0) + lo;
    }
    const k: usize = @intCast(fcp[n + 1] - 1);

    const frow = try allocator.alloc(Index, k);
    errdefer allocator.free(frow);
    const fval = try allocator.alloc(Real, k);
    errdefer allocator.free(fval);

    // Mirrors: for each strictly-lower entry (i, r), place (r, i) in column i.
    const fp = try allocator.alloc(Index, n + 2);
    defer allocator.free(fp);
    @memcpy(fp, fcp);
    r = 1;
    while (r <= n) : (r += 1) {
        const c0: usize = @intCast(colptr[r - 1] - 1);
        const c1: usize = @intCast(colptr[r] - 1);
        const ri: Index = @intCast(r);
        var p: usize = c0;
        while (p < c1) : (p += 1) {
            const i = rowval[p];
            if (i <= ri) continue;
            const idx: usize = @intCast(fp[@intCast(i)] - 1);
            frow[idx] = ri;
            fval[idx] = nzval[p]; // conj for real element types
            fp[@intCast(i)] += 1;
        }
    }

    // Diagonal + stored lower entries (already ascending within the column).
    c = 1;
    while (c <= n) : (c += 1) {
        var pos: usize = @intCast(fcp[c] + updeg[c] - 1);
        const c0: usize = @intCast(colptr[c - 1] - 1);
        const c1: usize = @intCast(colptr[c] - 1);
        const ci: Index = @intCast(c);
        var p: usize = c0;
        while (p < c1) : (p += 1) {
            const i = rowval[p];
            if (i < ci) continue;
            frow[pos] = i;
            fval[pos] = nzval[p];
            pos += 1;
        }
    }

    const out_colptr = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(out_colptr);
    @memcpy(out_colptr, fcp[1 .. n + 2]);
    return .{
        .dim = mat.dim,
        .N = mat.N,
        .n = mat.n,
        .nnz = @intCast(k),
        .colptr = out_colptr,
        .rowval = frow,
        .nzval = fval,
    };
}
