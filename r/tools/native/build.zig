const std = @import("std");
const builtin = @import("builtin");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{
        .default_target = .{
            .cpu_arch = builtin.cpu.arch,
            .os_tag = builtin.os.tag,
            .abi = builtin.abi,
            .cpu_model = .native,
        },
    });
    const fallback_mode: std.builtin.OptimizeMode = switch (b.graph.release_mode) {
        .off, .any, .fast => .ReleaseFast,
        .safe => .ReleaseSafe,
        .small => .ReleaseSmall,
    };
    const optimize_opt = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Prioritize performance, safety, or binary size",
    );
    const optimize = optimize_opt orelse fallback_mode;
    const types_opt = b.option(
        []const u8,
        "types",
        "Comma-separated scalar type tags exported by libjabr (f16,f32,f64,f80,f128,c16,c32,c64,c80,c128) or 'all' (default: f32,f64)",
    ) orelse "f32,f64";

    const jabr_mod = b.createModule(.{
        .root_source_file = b.path("src/jabr.zig"),
        .target = target,
        .optimize = optimize,
    });

    // Unit tests default to ReleaseSafe so bounds/overflow checks stay on
    // (the library/bench default is ReleaseFast). An explicit
    // `-Dtest-optimize=` wins, then an explicit `-Doptimize=`.
    const test_optimize = b.option(
        std.builtin.OptimizeMode,
        "test-optimize",
        "Optimize mode for `zig build test` (default: -Doptimize if given, else ReleaseSafe)",
    ) orelse optimize_opt orelse std.builtin.OptimizeMode.ReleaseSafe;
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/jabr.zig"),
        .target = target,
        .optimize = test_optimize,
    });
    // Always compile with LLVM. Zig 0.17's self-hosted x86_64 backend (the
    // Debug default) miscompiles parts of the threaded GEMM dispatch: Debug
    // multi-threaded transposed-B GEMMs returned wrong values. Release modes
    // already use LLVM.
    const use_llvm = true;
    const test_step = b.step("test", "Run Zig unit tests");
    const unit = b.addTest(.{ .root_module = test_mod, .use_llvm = use_llvm });
    test_step.dependOn(&b.addRunArtifact(unit).step);
    // Native sparse kernels (the f64 backend of the C ABI); they allocate
    // through libc.
    const sparse_test_mod = b.createModule(.{
        .root_source_file = b.path("src/fastsparse/tests.zig"),
        .target = target,
        .optimize = test_optimize,
        .link_libc = true,
    });
    const sparse_unit = b.addTest(.{ .root_module = sparse_test_mod, .use_llvm = use_llvm });
    test_step.dependOn(&b.addRunArtifact(sparse_unit).step);

    const bench_step = b.step("bench", "Build the native Zig BLAS-3 benchmark");
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("bench/bench_blas3.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_mod.addImport("jabr", jabr_mod);
    const bench_exe = b.addExecutable(.{
        .name = "bench_blas3",
        .root_module = bench_mod,
        .use_llvm = use_llvm,
    });
    const bench_install = b.addInstallArtifact(bench_exe, .{});
    bench_step.dependOn(&bench_install.step);
    b.getInstallStep().dependOn(&bench_install.step);

    // Case-driven runner used by benchmark/compare/compare.jl.
    const cases_mod = b.createModule(.{
        .root_source_file = b.path("bench/bench_cases.zig"),
        .target = target,
        .optimize = optimize,
    });
    cases_mod.addImport("jabr", jabr_mod);
    const cases_exe = b.addExecutable(.{
        .name = "bench_cases",
        .root_module = cases_mod,
        .use_llvm = use_llvm,
    });
    const cases_install = b.addInstallArtifact(cases_exe, .{});
    bench_step.dependOn(&cases_install.step);
    b.getInstallStep().dependOn(&cases_install.step);

    // C-ABI library (`libjabr.so`/`.dylib`/`.dll` plus a static archive) and
    // its header, used by the Julia `Jabr.Zig` backend and any other language.
    const lib_step = b.step("lib", "Build the C-ABI shared and static libraries (zig-out/lib, zig-out/include)");
    // Record the `-Dtypes` spec next to the library, so hosts (Jabr's
    // `compile_zig` freshness check) know which types every build exports,
    // including builds run by hand. It is installed only after every library
    // installs, so a failed build leaves the record describing the old library.
    const types_record = b.addWriteFiles().add("libjabr.types", types_opt);
    const record_install = b.addInstallLibFile(types_record, "libjabr.types");
    lib_step.dependOn(&record_install.step);
    // No library installs unless every library compiled, so a partly failed
    // build never pairs a new library with the old record.
    var lib_compiles: [2]?*std.Build.Step = .{ null, null };
    var lib_installs: [2]?*std.Build.Step = .{ null, null };
    inline for (.{ std.builtin.LinkMode.dynamic, std.builtin.LinkMode.static }, 0..) |linkage, li| {
        // wasm has no stable shared-library format: static library only.
        const skip = linkage == .dynamic and target.result.cpu.arch.isWasm();
        if (!skip) {
            const capi_mod = b.createModule(.{
                .root_source_file = b.path("src/capi.zig"),
                .target = target,
                .optimize = optimize,
                .pic = true,
                // Hosts (Julia, C, Python, ...) run on libc, so worker threads must be
                // pthreads; Zig's raw clone-based threads hang inside a glibc process.
                .link_libc = true,
            });
            const capi_options = b.addOptions();
            capi_options.addOption([]const u8, "types", types_opt);
            capi_mod.addOptions("build_options", capi_options);
            // MSVC names both the static archive and the DLL's import library
            // jabr.lib; give the archive its own name so it cannot overwrite
            // the import library (other ABIs use distinct file names).
            const msvc_static = linkage == .static and target.result.abi == .msvc;
            const lib = b.addLibrary(.{
                .name = if (msvc_static) "jabr_static" else "jabr",
                .linkage = linkage,
                .root_module = capi_mod,
                .use_llvm = use_llvm,
            });
            // Static archives do not bundle compiler_rt by default. Include it
            // so C hosts linking libjabr.a with wide float types (f80/f128)
            // resolve their compiler-rt helpers without extra link flags.
            lib.bundle_compiler_rt = true;
            const install = b.addInstallArtifact(lib, .{});
            lib_step.dependOn(&install.step);
            record_install.step.dependOn(&install.step);
            lib_compiles[li] = &lib.step;
            lib_installs[li] = &install.step;
        }
    }
    for (lib_installs, 0..) |maybe_install, i| {
        const install = maybe_install orelse continue;
        for (lib_compiles, 0..) |maybe_compile, j| {
            if (i != j) if (maybe_compile) |compile| install.dependOn(compile);
        }
    }
    const header = b.addInstallHeaderFile(b.path("include/jabr.h"), "jabr.h");
    lib_step.dependOn(&header.step);

    // Standalone WASI WebAssembly module (`jabr.wasm`) for the TypeScript and
    // JavaScript wrapper. It is single-threaded, links no libc and imports
    // nothing from the host, so the same binary runs in browsers, workers,
    // Node.js, Bun and Deno. `jabr_wasm_alloc`/`jabr_wasm_free` let the
    // wrapper allocate matrix buffers in the module's linear memory.
    const wasi_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .wasi,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });
    const wasi_mod = b.createModule(.{
        .root_source_file = b.path("src/capi.zig"),
        .target = wasi_target,
        .optimize = optimize,
        .link_libc = false,
        .single_threaded = true,
        // Strip debug info to keep the module small.
        .strip = true,
    });
    const wasi_options = b.addOptions();
    wasi_options.addOption([]const u8, "types", types_opt);
    wasi_mod.addOptions("build_options", wasi_options);
    const wasi_exe = b.addExecutable(.{
        .name = "jabr",
        .root_module = wasi_mod,
        .use_llvm = use_llvm,
    });
    wasi_exe.entry = .disabled;
    wasi_exe.rdynamic = true;
    const wasi_install = b.addInstallArtifact(wasi_exe, .{
        .dest_dir = .{ .override = .lib },
    });
    const wasi_step = b.step("wasi", "Build the standalone WASI WebAssembly module (zig-out/lib/jabr.wasm)");
    wasi_step.dependOn(&wasi_install.step);
    const wasm_step = b.step("wasm", "Alias for `wasi`");
    wasm_step.dependOn(&wasi_install.step);

    // C example that links the shared library (also a smoke test of jabr.h).
    const c_example_step = b.step("c-example", "Build and run the C usage example against libjabr");
    const c_mod = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
    c_mod.addCSourceFile(.{ .file = b.path("examples/usage.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" } });
    c_mod.addIncludePath(b.path("include"));
    const c_lib_mod = b.createModule(.{
        .root_source_file = b.path("src/capi.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
        .link_libc = true,
    });
    const c_lib_options = b.addOptions();
    // The C example exercises f64, c64 and f80.
    c_lib_options.addOption([]const u8, "types", "all");
    c_lib_mod.addOptions("build_options", c_lib_options);
    const c_lib = b.addLibrary(.{ .name = "jabr", .linkage = .static, .root_module = c_lib_mod, .use_llvm = use_llvm });
    c_lib.bundle_compiler_rt = true;
    c_mod.linkLibrary(c_lib);
    const c_exe = b.addExecutable(.{ .name = "usage_c", .root_module = c_mod, .use_llvm = use_llvm });
    c_example_step.dependOn(&b.addRunArtifact(c_exe).step);

    // Usage example shown in the docs (docs/index.md, README.md).
    const example_mod = b.createModule(.{
        .root_source_file = b.path("examples/usage.zig"),
        .target = target,
        .optimize = test_optimize,
    });
    example_mod.addImport("jabr", jabr_mod);
    const example_exe = b.addExecutable(.{
        .name = "usage",
        .root_module = example_mod,
        .use_llvm = use_llvm,
    });
    const example_step = b.step("example", "Build and run the usage example");
    example_step.dependOn(&b.addRunArtifact(example_exe).step);
}
