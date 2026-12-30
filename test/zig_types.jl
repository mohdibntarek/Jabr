# Preferences.jl-selected Zig scalar types and errors for types missing from
# libjabr. In CI this file also runs standalone against a default `f32`/`f64`
# build with JABR_REQUIRE_MISSING_ZIG_TYPES=1 and JABR_EXPECT_ZIG_TYPES=f32,f64.

module TestJabrZigTypes

using Test, Jabr
using Jabr: Zig

@testset "Zig preferences and compiled types" begin
    @test Jabr._PREF_COMPILE_ZIG isa Bool
    @test Jabr._PREF_ZIG_TYPES isa Vector{String}
    @test !isempty(Jabr._PREF_ZIG_TYPES)
    @test all(t -> t in Jabr._ZIG_TYPE_TAGS, Jabr._PREF_ZIG_TYPES)
    @test Jabr._normalize_zig_types("all") == collect(Jabr._ZIG_TYPE_TAGS)
    @test Jabr._normalize_zig_types("f32, f64, f32") == ["f32", "f64"]
    # Canonical order: the same set always names the same build.
    @test Jabr._normalize_zig_types(["c64", "f64", "f32"]) == ["f32", "f64", "c64"]
    @test_throws ArgumentError Jabr._normalize_zig_types(["not-a-type"])
    @test_throws ArgumentError Jabr._normalize_zig_types(String[])
    # `Zig.configure` validates before writing any preference.
    @test_throws ArgumentError Zig.configure()
    @test_throws ArgumentError Zig.configure(compile_zig="yes")
    @test_throws ArgumentError Zig.configure(types=["not-a-type"])

    require_missing = get(ENV, "JABR_REQUIRE_MISSING_ZIG_TYPES", "") == "1"
    require_missing && @test Zig.isavailable()
    types = Zig.compiled_types()
    @test types isa Vector{String}
    if Zig.isavailable()
        @test !isempty(types)
        @test all(t -> t in Jabr._ZIG_TYPE_TAGS, types)
        expected = get(ENV, "JABR_EXPECT_ZIG_TYPES", "")
        isempty(expected) || @test types == String.(split(expected, ','))
        for (T, tag) in Zig._TYPES
            @test Zig.isavailable(T) == (tag in types)
        end

        missing = [(T, tag) for (T, tag) in Zig._TYPES if !Zig.isavailable(T)]
        require_missing && @test !isempty(missing)
        if !isempty(missing)
            @testset "missing compiled input type: $tag" for (T, tag) in missing
                @test !Zig.isavailable(T)
                # Results of a type the library lacks fall back to `Matrix`, so
                # mixed-type operations (e.g. complex right-hand sides) work.
                Tc = first(S for (S, _) in Zig._TYPES if Zig.isavailable(S))
                @test similar(Zig.ColMajorMatrix{Tc}(undef, 2, 2), T, (3, 3)) isa Matrix{T}
                # A requested Zig backend reports the missing type at every
                # BLAS level instead of silently running the Julia kernels
                # (types Julia can build without libjabr arithmetic).
                if T in (Float16, Float32, Float64, ComplexF16, ComplexF32, ComplexF64)
                    x = ones(T, 3)
                    A = ones(T, 3, 3)
                    Jabr.BLAS.with_backend(:zig) do
                        @test_throws ArgumentError Jabr.BLAS.dot(x, x)
                        @test_throws ArgumentError Jabr.BLAS.gemv!(
                            'N', one(T), A, x, zero(T), zeros(T, 3)
                        )
                        @test_throws ArgumentError Jabr.BLAS.gemm!(
                            'N', 'N', one(T), A, A, zero(T), zeros(T, 3, 3)
                        )
                        # Arrays the Zig kernels never take still run in Julia.
                        v = view(x, [1, 2, 3])
                        @test Jabr.BLAS.dot(v, v) == 3
                        W = view(zeros(T, 6, 6), 1:2:5, 1:2:5)   # strided, no unit stride
                        @test Jabr.BLAS.gemv!('N', one(T), W, x, zero(T), zeros(T, 3)) ==
                            zeros(T, 3)
                        # Mixed element types get the sugar's error, not "not
                        # compiled" (C's type is missing too).
                        S = T === Float16 ? ComplexF16 : Float16
                        r = try
                            Jabr.BLAS.gemm!('N', 'N', one(T), A, A, zero(T), zeros(S, 3, 3))
                        catch e
                            e
                        end
                        @test r isa ArgumentError &&
                            occursin("same element type", sprint(showerror, r))
                        V = view(A, [1, 2, 3], :)
                        @test Jabr.BLAS.gemm!(
                            'N', 'N', one(T), V, V, zero(T), zeros(T, 3, 3)
                        ) == fill(3, 3, 3)
                    end
                end
                for make in (
                    () -> Zig.ColMajorMatrix{T}(undef, 2, 2),
                    () -> Zig.RowMajorMatrix(Matrix{T}(undef, 2, 2)),
                    () -> Zig.PackedSymmetric(Matrix{T}(undef, 2, 2)),
                )
                    err = try
                        make()
                        nothing
                    catch e
                        e
                    end
                    @test err isa ArgumentError
                    if err isa ArgumentError
                        msg = sprint(showerror, err)
                        @test occursin("not compiled", msg)
                        @test occursin(tag, msg)
                        @test occursin("zig_types", msg)
                    end
                end
            end
        end
        if !Zig.isavailable(Float80) && !Zig.isavailable(Complex{Float80})
            err = try
                Float80(1.0)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("f80", sprint(showerror, err))
        end
    else
        @test isempty(types)
        @test !Zig.isavailable(Float64)
    end
end

@testset "compile_zig type record" begin
    # `zig build lib` writes the `-Dtypes` spec beside the library; a build is
    # reused only for exactly the requested set (in any order).
    mktempdir() do d
        lib = Zig._lib_in(d)
        mkpath(dirname(lib))
        @test !Zig._lib_is_fresh(d, ["f64"])
        write(lib, "")
        @test !Zig._lib_is_fresh(d, ["f64"])            # no records
        write(Zig._types_record(d), "f64,f32")
        @test !Zig._lib_is_fresh(d, ["f32", "f64"])     # no source checksum
        crc, manifest = Zig._sources_stamp()
        write(Zig._sources_record(d), join([crc; manifest], "\n"))
        @test Zig._lib_is_fresh(d, ["f32", "f64"])
        @test !Zig._lib_is_fresh(d, ["f64"])
        # Same contents, different mtimes (a fresh checkout): still fresh.
        write(Zig._sources_record(d), join([crc; "0 0 build.zig"], "\n"))
        @test Zig._lib_is_fresh(d, ["f32", "f64"])
        # Other sources: stale.
        write(Zig._sources_record(d), join(["0"; "0 0 build.zig"], "\n"))
        @test !Zig._lib_is_fresh(d, ["f32", "f64"])
        write(Zig._sources_record(d), join([crc; manifest], "\n"))
        write(Zig._types_record(d), "all")
        @test Zig._lib_is_fresh(d, collect(Jabr._ZIG_TYPE_TAGS))
        write(Zig._types_record(d), "f64,bogus")
        @test !Zig._lib_is_fresh(d, ["f64"])
    end
    @test Zig._auto_prefix(["f32", "f64"]) != Zig._auto_prefix(["f64"])
end

# Runs `code` in a fresh Julia on this test environment with extra Jabr
# preferences (from an environment ahead of it in the load path) and `env`.
function run_jabr(
    code::String; prefs::String="", env::Dict{String,String}=Dict{String,String}()
)
    mktempdir() do d
        write(
            joinpath(d, "Project.toml"), "[extras]\nJabr = \"$(Base.PkgId(Jabr).uuid)\"\n"
        )
        write(joinpath(d, "LocalPreferences.toml"), "[Jabr]\n" * prefs)
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`
        e = copy(ENV)
        delete!(e, "JABR_LIB")
        e["JULIA_LOAD_PATH"] = d * (Sys.iswindows() ? ";" : ":") * "@:@stdlib"
        merge!(e, env)
        out, err = IOBuffer(), IOBuffer()
        ok = success(pipeline(setenv(cmd, e); stdout=out, stderr=err))
        return ok, String(take!(out)), String(take!(err))
    end
end

@testset "without libjabr" begin
    ok, out, err = run_jabr(
        """
using Jabr, Test
Z = Jabr.Zig
@test !Z.isavailable() && !Z.isavailable(Float64)
@test Z._load_failure[] !== nothing      # remembered, not retried per call
@test isempty(Z.compiled_types())
# Wrapping needs no kernels; results stay in the Zig family.
A = Jabr.ZigColMajorMatrix(rand(2, 2))
@test similar(A, ComplexF64, (2, 2)) isa Z.ColMajorMatrix{ComplexF64}
e = try Z.Workspace{Float64}(); nothing catch e; e end
@test e isa ErrorException && occursin("cannot load", sprint(showerror, e))
# Zig operands never fall back to Julia silently, at any BLAS level.
@test_throws ErrorException A * rand(2)
@test_throws ErrorException A * A
@test_throws ErrorException Jabr.BLAS.gemv!('N', 1.0, A, rand(2), 0.0, zeros(2))
@test_throws ErrorException Jabr.BLAS.gemm!('N', 'N', 1.0, A, rand(2, 2), 0.0, zeros(2, 2))
@test_throws ErrorException Z.PackedSymmetric([2.0 1.0; 1.0 2.0]) * rand(2)
@test_throws ErrorException Jabr.BLAS.dot(A, A)
@test_throws ErrorException Jabr.BLAS.nrm2(Z.RowMajorMatrix(rand(2, 2)))
# Calls the Zig kernels could never take run in Julia, library or not.
@test Jabr.BLAS.dot(Z.ColMajorMatrix([1.0 2.0; 3.0 4.0]), Float32[1, 1, 1, 1]) == 10
@test Jabr.BLAS.asum(view(vec(Z.RowMajorMatrix([1.0 -2.0; 3.0 4.0])), [1, 2])) == 4
# Plain arrays under the Zig backend use the Julia kernels instead.
x = [1.0, 2.0]
@test Jabr.BLAS.with_backend(() -> Jabr.BLAS.dot(x, x), :zig) == 5.0
print("JABR-OK")
""";
        env=Dict("JABR_LIB" => joinpath(tempdir(), "no-such-dir", "libjabr.so")),
    )
    ok || println(err)
    @test ok && occursin("JABR-OK", out)
end

@testset "build root" begin
    withenv("JABR_ZIG_BUILD_DIR" => "/some/root") do
        # Per Jabr version and source tree below the given root.
        r = Zig._find_prefs_root()
        @test dirname(r) == abspath("/some/root")
        @test startswith(basename(r), "libjabr-$(pkgversion(Jabr))-")
    end
    withenv("JABR_ZIG_BUILD_DIR" => nothing) do
        r = Zig._find_prefs_root()
        local_root = joinpath(Zig._NATIVE_DIR, "zig-out", "prefs")
        @test r == local_root || startswith(r, joinpath(first(DEPOT_PATH), "scratchspaces"))
    end
end

if !Sys.iswindows()
    @testset "killed zig builds are not recorded as failures" begin
        mktempdir() do root
            fake = joinpath(root, "zig")
            write(fake, "#!/bin/sh\nkill -9 \$\$\n")
            chmod(fake, 0o755)
            e = try
                Zig._run_zig_build(fake, "f64", joinpath(root, "p"), String[])
                nothing
            catch err
                err
            end
            @test e isa Zig._ZigBuildError && !e.permanent
            @test occursin("killed by signal", sprint(showerror, e))
        end
    end
end

if Zig.isavailable(Float64)
    @testset "same-type results are inferable" begin
        A = Zig.ColMajorMatrix(rand(3, 3))
        @test @inferred(similar(A)) isa Zig.ColMajorMatrix{Float64}
        @test @inferred(copy(A)) isa Zig.ColMajorMatrix{Float64}
        @test @inferred(A * A) isa Zig.ColMajorMatrix{Float64}
    end
end

@testset "compile_zig failure does not stop Jabr loading" begin
    mktempdir() do root
        # When a real library is at hand, leave a copy where the failed
        # rebuild would install: it is out of date and must not be loaded.
        types = Zig.isavailable() ? Zig.compiled_types() : ["f16"]
        broot = withenv(Zig._find_prefs_root, "JABR_ZIG_BUILD_DIR" => root)
        prefix = joinpath(broot, join(types, "-"))
        # A `zig` whose build fails (a compile error is recorded; a missing
        # `zig` is not, Windows has no shell script to fake one with).
        fake = Sys.iswindows() ? nothing : joinpath(root, "zig")
        if fake !== nothing
            write(fake, "#!/bin/sh\necho 'error: bogus compile error' >&2\nexit 1\n")
            chmod(fake, 0o755)
        end
        if Zig.isavailable()
            lib = Zig._lib_in(prefix)
            mkpath(dirname(lib))
            cp(Zig.libpath(), lib)
            write(Zig._types_record(prefix), join(types, ","))
        end
        ok, out, err = run_jabr(
            """
using Jabr, Test
Z = Jabr.Zig
@test !Z.isavailable()
@test Z._build_error[] !== nothing
B = Jabr.ColMajorMatrix([2.0 0.0; 0.0 3.0])
@test B * B == [4.0 0.0; 0.0 9.0]           # Julia kernels unaffected
e = try Z.Workspace{Float16}(); nothing catch e; e end
@test e isa ErrorException && occursin("compile_zig", sprint(showerror, e))
print("JABR-OK")
""";
            prefs="compile_zig = true\nzig_types = [$(join(repr.(types), ", "))]\n",
            env=Dict(
                "JABR_ZIG" => something(fake, joinpath(tempdir(), "no-such-dir", "zig")),
                "JABR_ZIG_BUILD_DIR" => root,
            ),
        )
        ok || println(err)
        @test ok && occursin("JABR-OK", out)
        @test occursin("automatic compilation of libjabr", err)
        # Recorded, so later loads with the same sources and `zig` skip it.
        fake === nothing || @test isfile(Zig._failure_record(prefix))
        fake === nothing || @test occursin("bogus compile error", err)
    end
end

@testset "invalid preferences do not stop Jabr loading" begin
    ok, out, err = run_jabr(
        """
using Jabr
B = Jabr.ColMajorMatrix([1.0 2.0; 3.0 4.0])
print(B * B == [7.0 10.0; 15.0 22.0] ? "JABR-OK" : "JABR-BAD")
""";
        prefs="compile_zig = false\nzig_types = [\"f63\"]\n",
    )
    ok || println(err)
    @test ok && occursin("JABR-OK", out)
    @test occursin("f63", err)
end

end
