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
                @test !Zig._supported(T)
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

end
