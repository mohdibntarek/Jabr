#!/usr/bin/env julia
# Dependency-free documentation consistency check.
# Verifies required files exist, Markdown code fences are balanced, and
# relative Markdown links resolve to existing paths, and the usage examples
# shown in the docs match the runnable example files.

const ROOT = normpath(joinpath(@__DIR__, ".."))

function fail(msg)
    println(stderr, "docs check: FAIL — ", msg)
    return exit(1)
end

function check_file(path)
    return isfile(joinpath(ROOT, path)) || fail("missing required file: $path")
end

# Drop fenced code blocks and inline code spans so link checks only inspect
# prose; generic syntax such as `NewMatrix[T](rows, cols)` is not a link.
function prose_only(text::String)
    lines = String[]
    in_fence = false
    for line in split(text, '\n')
        if startswith(strip(line), "```")
            in_fence = !in_fence
            continue
        end
        in_fence && continue
        push!(lines, replace(line, r"`[^`]*`" => ""))
    end
    return join(lines, '\n')
end

function check_markdown(path)
    full = joinpath(ROOT, path)
    isfile(full) || fail("missing markdown file: $path")
    text = read(full, String)
    lines = split(text, '\n')
    # Balanced fenced code blocks.
    fences = count(l -> startswith(strip(l), "```"), lines)
    iseven(fences) || fail("unbalanced code fence in $path")
    # Relative links exist in prose (outside code blocks and inline code).
    for m in eachmatch(r"\[[^\]]*\]\(([^)]+)\)", prose_only(text))
        raw = m.captures[1]
        startswith(raw, "http://") && continue
        startswith(raw, "https://") && continue
        startswith(raw, "mailto:") && continue
        startswith(raw, "#") && continue
        target = split(raw, '#')[1]
        isempty(target) && continue
        resolved = isabspath(target) ? target : normpath(joinpath(dirname(full), target))
        isfile(resolved) || fail("broken link in $path: $raw")
    end
    return nothing
end

for f in (
    "Project.toml",
    "LICENSE",
    "README.md",
    "src/Jabr.jl",
    "src/blas3_julia.jl",
    "src/api.jl",
    "src/zig_preferences.jl",
    "src/zig.jl",
    "src/zig_blas12.jl",
    "src/factorization_kernels.jl",
    "src/factorizations.jl",
    "native/build.zig",
    "native/src/jabr.zig",
    "native/src/blas3_config.zig",
    "native/src/complex.zig",
    "native/src/pool.zig",
    "native/src/scalar_ops.zig",
    "native/src/factor_ops.zig",
    "native/src/factorizations.zig",
    "native/bench/bench_blas3.zig",
    "benchmark/bench_blas3.jl",
    "benchmark/bench_dense_factorizations.jl",
    "test/runtests.jl",
    "test/coverage_matrix.jl",
    "test/factorizations.jl",
    "test/api.jl",
    "test/blas3_extended.jl",
    "test/zig_types.jl",
    "scripts/build_docs.jl",
    "scripts/highlight.jl",
    "examples/usage.jl",
    "examples/LocalPreferences.toml",
    "native/examples/usage.zig",
    "native/examples/usage.c",
    "native/include/jabr.h",
    "go/go.mod",
    "go/README.md",
    "go/LICENSE",
    "go/jabr.go",
    "go/matrix.go",
    "go/blas.go",
    "go/factorizations.go",
    "go/linalg.go",
    "go/numpy.go",
    "go/library.go",
    "go/capi.go",
    "go/errors.go",
    "go/jabr_shim.h",
    "go/jabr_shim.c",
    "go/jabr_test.go",
    "go/examples/usage/main.go",
    "rust/Cargo.toml",
    "rust/README.md",
    "rust/LICENSE",
    "rust/build.rs",
    "rust/src/lib.rs",
    "rust/src/error.rs",
    "rust/src/complex.rs",
    "rust/src/sys.rs",
    "rust/src/scalar.rs",
    "rust/src/matrix.rs",
    "rust/src/workspace.rs",
    "rust/src/linalg.rs",
    "rust/src/factorizations.rs",
    "rust/tests/integration.rs",
    "rust/examples/usage.rs",
    "cpp/CMakeLists.txt",
    "cpp/README.md",
    "cpp/LICENSE",
    "cpp/include/jabr/jabr.hpp",
    "cpp/include/jabr/matrix.hpp",
    "cpp/include/jabr/factorizations.hpp",
    "cpp/include/jabr/numpy.hpp",
    "cpp/include/jabr/detail/abi.hpp",
    "cpp/tests/test_jabr.cpp",
    "cpp/examples/usage.cpp",
    "csharp/Jabr.csproj",
    "csharp/Directory.Build.props",
    "csharp/README.md",
    "csharp/LICENSE",
    "csharp/src/JabrException.cs",
    "csharp/src/Loader.cs",
    "csharp/src/Matrix.cs",
    "csharp/src/Native.cs",
    "csharp/src/JabrInfo.cs",
    "csharp/src/Workspace.cs",
    "csharp/src/CholeskyFactor.cs",
    "csharp/src/LUFactor.cs",
    "csharp/src/QRFactor.cs",
    "csharp/src/LDLTFactor.cs",
    "csharp/src/LQFactor.cs",
    "csharp/src/NumPy.cs",
    "csharp/tests/Jabr.Tests.csproj",
    "csharp/tests/Program.cs",
    "csharp/examples/Jabr.Example.csproj",
    "csharp/examples/Program.cs",
    "java/pom.xml",
    "java/README.md",
    "java/LICENSE",
    "java/src/main/java/jabr/JabrException.java",
    "java/src/main/java/jabr/Loader.java",
    "java/src/main/java/jabr/Matrix.java",
    "java/src/main/java/jabr/Native.java",
    "java/src/main/java/jabr/Jabr.java",
    "java/src/main/java/jabr/Op.java",
    "java/src/main/java/jabr/Workspace.java",
    "java/src/main/java/jabr/CholeskyFactor.java",
    "java/src/main/java/jabr/LUFactor.java",
    "java/src/main/java/jabr/QRFactor.java",
    "java/src/main/java/jabr/LDLTFactor.java",
    "java/src/main/java/jabr/LQFactor.java",
    "java/src/main/java/jabr/NumPy.java",
    "java/src/test/java/jabr/TestJabr.java",
    "java/examples/jabr/examples/Usage.java",
    "swift/Package.swift",
    "swift/README.md",
    "swift/LICENSE",
    "swift/Sources/CJabrShim/jabr_shim.c",
    "swift/Sources/CJabrShim/include/jabr_shim.h",
    "swift/Sources/CJabrShim/jabr_swift_f64.c",
    "swift/Sources/Jabr/Library.swift",
    "swift/Sources/Jabr/Matrix.swift",
    "swift/Sources/Jabr/Workspace.swift",
    "swift/Sources/Jabr/Factorizations.swift",
    "swift/Sources/Jabr/NumPy.swift",
    "swift/Tests/JabrTests/JabrTests.swift",
    "swift/examples/Usage.swift",
    "fortran/CMakeLists.txt",
    "fortran/README.md",
    "fortran/LICENSE",
    "fortran/src/jabr_c.f90",
    "fortran/src/jabr.f90",
    "fortran/src/jabr_numpy.f90",
    "fortran/tests/test_linalg.f90",
    "fortran/tests/test_numpy.f90",
    "fortran/examples/usage.f90",
    "fortran/examples/numpy_usage.f90",
    "fsharp/Jabr.FSharp.fsproj",
    "fsharp/Directory.Build.props",
    "fsharp/README.md",
    "fsharp/LICENSE",
    "fsharp/src/Library.fs",
    "fsharp/tests/Jabr.Tests.fsproj",
    "fsharp/tests/Program.fs",
    "fsharp/examples/Jabr.Example.fsproj",
    "fsharp/examples/Program.fs",
    "mojo/README.md",
    "mojo/LICENSE",
    "mojo/run.py",
    "mojo/src/jabr.mojo",
    "mojo/src/jabr_numpy.mojo",
    "mojo/tests/test_jabr.mojo",
    "mojo/examples/usage.mojo",
    "test/layout.jl",
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
    "python/pyproject.toml",
    "python/setup.py",
    "python/_jabr_build.py",
    "python/README.md",
    "python/LICENSE",
    "python/MANIFEST.in",
    "python/jabr/__init__.py",
    "python/jabr/_array.py",
    "python/jabr/_build.py",
    "python/jabr/_capi.py",
    "python/jabr/_errors.py",
    "python/jabr/_lib.py",
    "python/jabr/_util.py",
    "python/jabr/blas.py",
    "python/jabr/factorizations.py",
    "python/jabr/linalg.py",
    "python/jabr/linearalgebra.py",
    "python/jabr/structured.py",
    "python/jabr/py.typed",
    "python/tests/test_jabr.py",
    "python/examples/usage.py",
    "docs/index.md",
    "docs/julia/index.md",
    "docs/julia/matrices.md",
    "docs/julia/operations.md",
    "docs/julia/factorizations.md",
    "docs/julia/sugar.md",
    "docs/julia/blas.md",
    "docs/julia/low-level.md",
    "docs/julia/examples.md",
    "docs/zig/index.md",
    "docs/zig/matrices.md",
    "docs/zig/operations.md",
    "docs/zig/factorizations.md",
    "docs/zig/sugar.md",
    "docs/zig/low-level.md",
    "docs/zig/examples.md",
    "docs/python/index.md",
    "docs/python/arrays.md",
    "docs/python/operations.md",
    "docs/python/factorizations.md",
    "docs/python/linearalgebra.md",
    "docs/python/examples.md",
    "package.json",
    "typescript/tsconfig.json",
    "typescript/README.md",
    "typescript/LICENSE",
    "typescript/src/index.ts",
    "typescript/src/jabr.ts",
    "typescript/src/matrix.ts",
    "typescript/src/abi.ts",
    "typescript/src/blas.ts",
    "typescript/src/packed.ts",
    "typescript/src/types.ts",
    "typescript/src/errors.ts",
    "typescript/src/numpy.ts",
    "typescript/scripts/build.mjs",
    "typescript/scripts/jabr-build.mjs",
    "typescript/test/jabr.test.mjs",
    "typescript/examples/usage.mjs",
    "typescript/dist/index.js",
    "typescript/dist/index.cjs",
    "typescript/dist/index.d.ts",
    "typescript/jabr.wasm",
    "r/DESCRIPTION",
    "r/NAMESPACE",
    "r/LICENSE",
    "r/LICENSE.txt",
    "r/README.md",
    "r/configure",
    "r/configure.win",
    "r/cleanup",
    "r/R/utils.R",
    "r/R/blas.R",
    "r/R/factorizations.R",
    "r/R/linalg.R",
    "r/R/numpy.R",
    "r/src/jabr_r.c",
    "r/man/jabr.Rd",
    "r/man/blas.Rd",
    "r/man/numpy.Rd",
    "r/tests/jabr-tests.R",
    "r/examples/usage.R",
    "r/inst/LICENSE.txt",
    "r/tools/native/build.zig",
    "r/tools/native/include/jabr.h",
    "r/tools/native/src/capi.zig",
    "r/tools/native/src/jabr.zig",
    "docs/typescript/index.md",
    "docs/typescript/matrices.md",
    "docs/typescript/operations.md",
    "docs/typescript/numpy.md",
    "docs/typescript/blas.md",
    "docs/typescript/factorizations.md",
    "docs/typescript/examples.md",
    "docs/javascript/index.md",
    "docs/webassembly/index.md",
    "docs/r/index.md",
    "docs/r/matrices.md",
    "docs/r/operations.md",
    "docs/r/factorizations.md",
    "docs/r/blas.md",
    "docs/r/numpy.md",
    "docs/r/examples.md",
    "docs/go/index.md",
    "docs/go/matrices.md",
    "docs/go/operations.md",
    "docs/go/factorizations.md",
    "docs/go/numpy.md",
    "docs/go/examples.md",
    "docs/rust/index.md",
    "docs/rust/matrices.md",
    "docs/rust/operations.md",
    "docs/rust/factorizations.md",
    "docs/rust/numpy.md",
    "docs/rust/examples.md",
    "docs/cpp/index.md",
    "docs/cpp/matrices.md",
    "docs/cpp/operations.md",
    "docs/cpp/factorizations.md",
    "docs/cpp/numpy.md",
    "docs/cpp/examples.md",
    "docs/csharp/index.md",
    "docs/csharp/matrices.md",
    "docs/csharp/operations.md",
    "docs/csharp/factorizations.md",
    "docs/csharp/numpy.md",
    "docs/csharp/examples.md",
    "docs/java/index.md",
    "docs/kotlin/index.md",
    "docs/java/matrices.md",
    "docs/java/operations.md",
    "docs/java/factorizations.md",
    "docs/java/numpy.md",
    "docs/java/examples.md",
    "docs/swift/index.md",
    "docs/swift/matrices.md",
    "docs/swift/operations.md",
    "docs/swift/factorizations.md",
    "docs/swift/numpy.md",
    "docs/swift/examples.md",
    "docs/fortran/index.md",
    "docs/fortran/matrices.md",
    "docs/fortran/operations.md",
    "docs/fortran/factorizations.md",
    "docs/fortran/numpy.md",
    "docs/fortran/examples.md",
    "docs/fsharp/index.md",
    "docs/fsharp/matrices.md",
    "docs/fsharp/operations.md",
    "docs/fsharp/factorizations.md",
    "docs/fsharp/numpy.md",
    "docs/fsharp/examples.md",
    "docs/mojo/index.md",
    "docs/mojo/matrices.md",
    "docs/mojo/operations.md",
    "docs/mojo/factorizations.md",
    "docs/mojo/numpy.md",
    "docs/mojo/examples.md",
    "docs/capi.md",
    "docs/architecture.md",
    "docs/kernel-design.md",
    "docs/benchmarking.md",
)
    check_file(f)
end

docs = String[]
for (root, _, files) in walkdir(joinpath(ROOT, "docs"))
    for name in files
        endswith(name, ".md") || continue
        push!(docs, relpath(joinpath(root, name), ROOT))
    end
end
for name in readdir(ROOT)
    endswith(name, ".md") || continue
    push!(docs, name)
end
for path in sort(docs)
    check_markdown(path)
end
# The usage examples are embedded verbatim (as fenced blocks) in these docs.
for (doc, example, lang) in (
    ("README.md", "examples/usage.jl", "julia"),
    ("README.md", "native/examples/usage.zig", "zig"),
    ("README.md", "python/examples/usage.py", "python"),
    ("docs/julia/examples.md", "examples/usage.jl", "julia"),
    ("docs/zig/examples.md", "native/examples/usage.zig", "zig"),
    ("docs/python/examples.md", "python/examples/usage.py", "python"),
    ("docs/typescript/examples.md", "typescript/examples/usage.mjs", "js"),
    ("README.md", "r/examples/usage.R", "r"),
    ("docs/r/examples.md", "r/examples/usage.R", "r"),
    ("docs/go/examples.md", "go/examples/usage/main.go", "go"),
    ("docs/rust/examples.md", "rust/examples/usage.rs", "rust"),
    ("docs/cpp/examples.md", "cpp/examples/usage.cpp", "cpp"),
    ("docs/csharp/examples.md", "csharp/examples/Program.cs", "csharp"),
    ("docs/java/examples.md", "java/examples/jabr/examples/Usage.java", "java"),
    ("docs/swift/examples.md", "swift/examples/Usage.swift", "swift"),
    ("docs/fortran/examples.md", "fortran/examples/usage.f90", "fortran"),
    ("docs/fsharp/examples.md", "fsharp/examples/Program.fs", "fsharp"),
    ("docs/mojo/examples.md", "mojo/examples/usage.mojo", "mojo"),
)
    code = rstrip(read(joinpath(ROOT, example), String), '\n')
    block = "```$(lang)\n$(code)\n```"
    occursin(block, read(joinpath(ROOT, doc), String)) ||
        fail("$doc does not contain an up-to-date copy of $example")
end
println("docs check: PASS ($(length(docs)) Markdown files)")
