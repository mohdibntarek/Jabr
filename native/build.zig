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
    const test_step = b.step("test", "Run Zig unit tests");
    const unit = b.addTest(.{ .root_module = test_mod });
    test_step.dependOn(&b.addRunArtifact(unit).step);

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
    });
    const cases_install = b.addInstallArtifact(cases_exe, .{});
    bench_step.dependOn(&cases_install.step);
    b.getInstallStep().dependOn(&cases_install.step);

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
    });
    const example_step = b.step("example", "Build and run the usage example");
    example_step.dependOn(&b.addRunArtifact(example_exe).step);
}
