# `Jabr.Zig`: layout matrices that call the native Zig kernels through the C
# ABI of `libjabr` (see `native/include/jabr.h`).

"""
    Jabr.Zig

Layout matrices backed by the native Zig kernels: [`Zig.LayoutMatrix`](@ref),
with the aliases `Zig.RowMajorMatrix`/`Zig.ColMajorMatrix` (exported from
`Jabr` as `ZigRowMajorMatrix`/`ZigColMajorMatrix`). They store data exactly
like the Julia family (a `Memory` plus offset, rows, cols, leading dimension)
and only differ in the kernels they dispatch to, so conversions between the
families and to/from `Matrix` are zero-copy.

Supported element types are those of the C ABI: `Float16`, `Float32`,
`Float64`, [`Float80`](@ref), [`Float128`](@ref) and `Complex` of each.
A particular `libjabr` build may include only a subset of them (chosen by the
`zig_types` preference, default `f32` and `f64`); see
[`Zig.compiled_types`](@ref) and [`Zig.isavailable`](@ref). `Float80`/`Float128`
mirror Zig's `f80`/`f128` bit for bit; their arithmetic is performed by the Zig
library, so results match Zig exactly.

The library is `native/zig-out/lib/libjabr.$(Base.Libc.Libdl.dlext)` (build it
with `zig build lib` in `native/`), or the path in `ENV["JABR_LIB"]`. Setting
the Jabr preference `compile_zig = true` builds it automatically at
precompile/module-load time with the scalar types in `zig_types`.
[`Zig.isavailable()`](@ref) reports whether it can be loaded.

If no library (or no build of a requested element type) is available, Zig
operations throw an error explaining how to build it; the pure-Julia backend is
unaffected.
"""
module Zig

using ..Jabr: Jabr, AbstractLayoutMatrix, MemoryLayout, RowMajor, ColMajor
using FileWatching: Pidfile
using CRC32c: crc32c

const _Libdl = Base.Libc.Libdl

# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------

# The loaded library and its compiled-type mask. The mask is stored before the
# handle is published (release), and readers load the handle (acquire) before
# the mask, so a thread that sees the library also sees its types.
mutable struct _LibState
    @atomic handle::Ptr{Cvoid}
    @atomic mask::UInt32
end
const _LIB = _LibState(C_NULL, UInt32(0))
@inline _handle() = @atomic :acquire _LIB.handle
@inline _mask() = @atomic :monotonic _LIB.mask

const _SYM_REFS = Ref{Ptr{Cvoid}}[]
const _load_lock = ReentrantLock()
const _NATIVE_DIR = normpath(joinpath(@__DIR__, "..", "native"))

# Root of the automatic (`compile_zig`) builds, one install prefix per type
# set below it, so projects with different `zig_types` sharing this checkout
# never rebuild (or replace) each other's library: `native/zig-out/prefs` in a
# writable checkout; otherwise (a read-only `Pkg.add` install) a scratch
# directory in the first depot. Under a scratch directory or
# `ENV["JABR_ZIG_BUILD_DIR"]` (which takes precedence), the builds live in a
# subdirectory per Jabr version and source tree, so several Jabr trees sharing
# the root do not keep rebuilding each other's libraries.
function _find_prefs_root()
    sub = "libjabr-$(pkgversion(Jabr))-$(string(crc32c(_NATIVE_DIR); base=16))"
    d = get(ENV, "JABR_ZIG_BUILD_DIR", "")
    isempty(d) || return joinpath(abspath(d), sub)
    local_root = joinpath(_NATIVE_DIR, "zig-out", "prefs")
    # `Pkg.add` installs are immutable even when writable (as root), and
    # their tree is shared by every project using that version.
    installed = any(
        d -> startswith(
            _NATIVE_DIR,
            joinpath(abspath(d), "packages") * Base.Filesystem.path_separator,
        ),
        DEPOT_PATH,
    )
    if !installed
        try
            mkpath(local_root)
            Base.Filesystem.iswritable(local_root) && return local_root
        catch e
            e isa InterruptException && rethrow()
        end
    end
    return joinpath(first(DEPOT_PATH), "scratchspaces", string(Base.PkgId(Jabr).uuid), sub)
end

# Cached per session (it is consulted on every library lookup); `_init!` resets it.
const _PREFS_ROOT = Ref{Union{Nothing,String}}(nothing)
function _prefs_root()
    r = _PREFS_ROOT[]
    r === nothing || return r
    return _PREFS_ROOT[] = _find_prefs_root()
end

# A failed load, remembered until the library file changes (or `_init!`),
# so availability checks without a library do not retry `dlopen` and throw
# on every call: (path, mtime, message).
const _load_failure = Ref{Union{Nothing,Tuple{String,Float64,String}}}(nothing)
# Why the last automatic (`compile_zig`) build failed, if it did.
const _build_error = Ref{Union{Nothing,String}}(nothing)

# Where `zig build lib` installs the shared library under `prefix` (Zig puts
# Windows DLLs, without the `lib` name prefix, in `bin/`).
function _lib_in(prefix::AbstractString)
    return if Sys.iswindows()
        joinpath(prefix, "bin", "jabr.dll")
    else
        joinpath(prefix, "lib", "libjabr." * _Libdl.dlext)
    end
end
# Written by `zig build lib` next to the library: the `-Dtypes` spec it was built with.
_types_record(prefix::AbstractString) = joinpath(prefix, "lib", "libjabr.types")
# Written by Jabr after an automatic build: a checksum of the sources it was
# built from (taken before the build started).
_sources_record(prefix::AbstractString) = joinpath(prefix, "lib", "libjabr.sources")
_auto_prefix(types::Vector{String}) = joinpath(_prefs_root(), join(types, "-"))

function _default_libpath()
    Jabr._PREF_COMPILE_ZIG && return _lib_in(_auto_prefix(Jabr._PREF_ZIG_TYPES))
    return _lib_in(joinpath(_NATIVE_DIR, "zig-out"))
end

"""
    Zig.libpath() -> String

Path of the `libjabr` shared library that `Jabr.Zig` loads:
`ENV["JABR_LIB"]` if set; otherwise, with the `compile_zig` preference, the
automatic build for the `zig_types` set
(`native/zig-out/prefs/<types>/lib/libjabr.<ext>` in a writable checkout, a
depot scratch directory for read-only installs, or under
`ENV["JABR_ZIG_BUILD_DIR"]`); otherwise the manual `zig build lib` output
`native/zig-out/lib/libjabr.<ext>` in the Jabr source tree. On Windows the
library is `bin/jabr.dll` instead of `lib/libjabr.dll`.
"""
function libpath()
    p = get(ENV, "JABR_LIB", "")
    isempty(p) || return p
    return _default_libpath()
end

# ---------------------------------------------------------------------------
# Optional automatic compilation (`compile_zig` / `zig_types` preferences)
# ---------------------------------------------------------------------------

function _build_sources()
    paths = String[
        joinpath(_NATIVE_DIR, "build.zig"), joinpath(_NATIVE_DIR, "include", "jabr.h")
    ]
    srcdir = joinpath(_NATIVE_DIR, "src")
    if isdir(srcdir)
        for (root, _, files) in walkdir(srcdir)
            for f in files
                endswith(f, ".zig") && push!(paths, joinpath(root, f))
            end
        end
    end
    return paths
end

# One line per build source: "mtime size relative-path", in path order.
function _sources_manifest()
    lines = String[]
    for p in sort!(_build_sources())
        isfile(p) || continue
        st = stat(p)
        push!(lines, "$(st.mtime) $(st.size) $(relpath(p, _NATIVE_DIR))")
    end
    return lines
end

# CRC-32C of the build sources (paths and contents). Content-based, so a
# fresh checkout (new mtimes) still reuses a library built from the same
# sources, and an edit made while a build runs is never mistaken for built.
function _sources_checksum()
    crc = UInt32(0)
    for p in sort!(_build_sources())
        isfile(p) || continue
        crc = crc32c(relpath(p, _NATIVE_DIR), crc)
        crc = crc32c(read(p), crc)
    end
    return string(crc; base=16)
end

# The build-time sources record: checksum, then the manifest (both taken
# before the build started).
_sources_stamp() = (_sources_checksum(), _sources_manifest())

# The library under `prefix` exists, was built for exactly `types` (per the
# record `zig build lib` writes beside it), from the current sources. Files
# whose mtimes and sizes all match the record skip the checksum.
function _lib_is_fresh(prefix::AbstractString, types::Vector{String})
    isfile(_lib_in(prefix)) || return false
    built = try
        Jabr._normalize_zig_types(read(_types_record(prefix), String); empty_all=true)
    catch
        return false
    end
    built == types || return false
    rec = try
        readlines(_sources_record(prefix))
    catch
        return false
    end
    isempty(rec) && return false
    manifest = _sources_manifest()
    rec[2:end] == manifest && return true
    rec[1] == _sources_checksum() || return false
    # Same contents, new mtimes (a fresh checkout or a downloaded build):
    # record them so later loads skip the checksum. Best effort.
    try
        write(_sources_record(prefix), join([rec[1]; manifest], "\n"))
    catch
    end
    return true
end

# The Zig release pinned in native/tools/zig-pins.txt with the download
# settings it was found with, kept for the session while they are unchanged
# (reset by `_init!`, so a path found while precompiling is not reused).
const _PINNED_ZIG = Ref{Union{Nothing,Tuple{String,String}}}(nothing)

# The settings that decide what fetch-zig.sh / fetch-zig.ps1 provides (where
# its cache is included, so that pointing it elsewhere fetches again, and the
# pinned release, so that a changed pin does too).
function _zig_download_settings()
    keys = ("JABR_ZIG_DOWNLOAD", "JABR_CACHE_DIR", "XDG_CACHE_HOME", "HOME", "LOCALAPPDATA")
    pins = joinpath(_NATIVE_DIR, "tools", "zig-pins.txt")
    pins_crc = isfile(pins) ? string(crc32c(read(pins)); base=16) : "missing"
    return join(("$k=$(repr(get(ENV, k, "")))" for k in keys), " ") * " pins=$pins_crc"
end

# Whether `ENV["JABR_ZIG_DOWNLOAD"]` allows downloading the pinned Zig. Read
# here rather than taken from the script's exit status 3, which another
# failure could also produce; an invalid value is an error.
function _zig_download_enabled()
    raw = get(ENV, "JABR_ZIG_DOWNLOAD", "")
    v = lowercase(strip(raw))
    v in ("", "1", "true", "yes", "on") && return true
    v in ("0", "false", "no", "off") && return false
    return error(
        "Jabr.Zig: JABR_ZIG_DOWNLOAD=\"$raw\" is not a boolean (use 1/true/yes/on or " *
        "0/false/no/off)",
    )
end

# A bare command (`zig`) on PATH, as an absolute path, or `nothing`. Running a
# bare name (or `Sys.which`) would also look in the current directory on
# Windows, which may hold a planted zig.exe; relative PATH entries (an empty
# one means the current directory) are skipped for the same reason.
function _on_path(command::AbstractString)
    # On Windows name.exe, as a shell finds it (also for a name such as
    # zig-0.17, whose ".17" is no program extension); a name ending in a
    # program extension is also tried as given.
    names = if Sys.iswindows()
        ext = lowercase(splitext(command)[2])
        [
            (ext == ".exe" ? String[] : [command * ".exe"]);
            (ext in (".exe", ".com", ".bat", ".cmd") ? [String(command)] : String[])
        ]
    else
        [String(command)]
    end
    for dir in split(get(ENV, "PATH", ""), Sys.iswindows() ? ';' : ':')
        d = Sys.iswindows() ? replace(strip(dir), '"' => "") : dir
        (isempty(d) || !isabspath(d)) && continue
        for name in names
            p = joinpath(d, name)
            isfile(p) && (Sys.iswindows() || Sys.isexecutable(p)) && return String(p)
        end
    end
    return nothing
end

function _zig_on_path()
    zig = _on_path("zig")
    zig === nothing && error(
        "Jabr.Zig: ENV[\"JABR_ZIG_DOWNLOAD\"] turns off downloading the pinned Zig, and no " *
        "`zig` is on PATH; install Zig 0.17+ or set ENV[\"JABR_ZIG\"]",
    )
    return zig
end

# `ENV["JABR_ZIG"]` as an absolute path: builds run inside native/, where a
# relative path would name another file, and a bare name is looked up like
# the default `zig`.
function _requested_zig(requested::AbstractString)
    occursin(Sys.iswindows() ? r"[\\/]" : r"/", requested) &&
        return abspath(String(requested))
    zig = _on_path(requested)
    zig === nothing && error(
        "Jabr.Zig: the requested Zig `$requested` (ENV[\"JABR_ZIG\"]) was not found on PATH",
    )
    return zig
end

# fetch-zig.sh / fetch-zig.ps1 could not provide the pinned Zig.
struct _ZigFetchError <: Exception
    msg::String
end
Base.showerror(io::IO, e::_ZigFetchError) = print(io, e.msg)

# The `zig` builds run: `ENV["JABR_ZIG"]` when set, else the Zig release pinned
# in native/tools/zig-pins.txt, which fetch-zig.sh (fetch-zig.ps1 on Windows)
# reuses from the per-user cache or downloads, verified against the pinned
# SHA-256, so every build uses the Zig version Jabr is tested with and
# installing Jabr needs nothing beyond Julia. `ENV["JABR_ZIG_DOWNLOAD"] = "0"`
# uses `zig` on PATH instead. The script's messages go to stderr.
function _zig_executable()
    requested = strip(get(ENV, "JABR_ZIG", ""))
    isempty(requested) || return _requested_zig(requested)
    _zig_download_enabled() || return _zig_on_path()
    settings = _zig_download_settings()
    cached = _PINNED_ZIG[]
    # Fetched again after the settings change, or when the cached path has
    # since been deleted (cleared cache).
    if cached !== nothing && cached[1] == settings && isfile(cached[2])
        return cached[2]
    end
    _PINNED_ZIG[] = nothing
    script = joinpath(
        _NATIVE_DIR, "tools", Sys.iswindows() ? "fetch-zig.ps1" : "fetch-zig.sh"
    )
    isfile(script) || error(
        "Jabr.Zig: $script, which provides the pinned Zig, is missing; set ENV[\"JABR_ZIG\"] " *
        "to a Zig 0.17+ binary",
    )
    cmd = if Sys.iswindows()
        # By its full path: a bare `powershell` is also looked up in the
        # current directory, which may hold a planted one.
        root = get(ENV, "SystemRoot", "")
        isempty(root) && error(
            "Jabr.Zig: SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) " *
            "cannot be found; set ENV[\"JABR_ZIG\"] to a Zig 0.17+ binary",
        )
        ps = joinpath(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
        # A relative path would be looked up from the current directory.
        (isabspath(ps) && isfile(ps)) || error(
            "Jabr.Zig: $ps (which runs fetch-zig.ps1) was not found; set " *
            "ENV[\"JABR_ZIG\"] to a Zig 0.17+ binary",
        )
        `$ps -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $script`
    else
        # /bin/sh, not `sh` looked up on a PATH that may hold "." or an empty
        # entry.
        `/bin/sh $script`
    end
    out = IOBuffer()
    # No stdin: Windows PowerShell can wait forever on one that stays open.
    # Downloads are on (checked above), so any nonzero status, 3 included,
    # is a failure.
    errpipe = Pipe()
    proc = run(
        pipeline(ignorestatus(cmd); stdin=devnull, stdout=out, stderr=errpipe); wait=false
    )
    close(errpipe.in)
    # The script's messages are shown as they come (a download takes a while)
    # and kept for the error, which a recorded failure repeats on later loads.
    msgs = IOBuffer()
    for line in eachline(errpipe; keep=true)
        print(stderr, line)
        write(msgs, line)
    end
    wait(proc)
    detail = strip(String(take!(msgs)))
    # Killed (interrupted, out of memory): an error, but not recorded as a
    # failed fetch, so the next load tries again.
    proc.termsignal != 0 &&
        error("Jabr.Zig: fetching the pinned Zig was killed by signal $(proc.termsignal)")
    lines = split(strip(String(take!(out))), r"\r?\n"; keepempty=false)
    path = isempty(lines) ? "" : String(strip(last(lines)))
    if !success(proc) || isempty(path)
        throw(
            _ZigFetchError(
                "Jabr.Zig: getting the pinned Zig failed" *
                (isempty(detail) ? "" : ":\n" * detail) *
                "\nSet ENV[\"JABR_ZIG\"] to an installed Zig 0.17+, or " *
                "ENV[\"JABR_ZIG_DOWNLOAD\"] = \"0\" to use `zig` on PATH.",
            ),
        )
    end
    # Run from native/, so a relative path would name another file.
    (isabspath(path) && isfile(path)) || throw(
        _ZigFetchError(
            "Jabr.Zig: fetch-zig printed $path, which is not an absolute path to a file"
        ),
    )
    _PINNED_ZIG[] = (settings, path)
    return path
end

# Identifies the `zig` a build runs (resolved path and mtime), so a recorded
# build failure is retried once Zig is installed, upgraded or swapped.
function _toolchain_id(zig::AbstractString)
    w = Sys.which(zig)
    w === nothing && return "missing $zig"
    # The version too: `JABR_ZIG` may be a wrapper around the real `zig`.
    v = try
        strip(read(`$w version`, String))
    catch e
        e isa InterruptException && rethrow()
        "?"
    end
    return "$w $(mtime(w)) $v"
end

# A failed build is recorded in its prefix with what it was attempted with;
# for an hour, loads skip rebuilding while the sources, types and `zig` are
# unchanged (so a compile error does not cost a full build per session, while
# transient failures such as running out of memory are retried later).
const _FAILURE_TTL = 3600.0
_failure_record(prefix::AbstractString) = joinpath(prefix, "build-failed.txt")
function _failure_key(types, zig)
    return "$(join(types, ",")) $(_sources_checksum()) $(_toolchain_id(zig))"
end
# A failed download of the pinned Zig, recorded like a failed build so that an
# offline machine does not wait for the download on every load.
function _fetch_failure_key(types)
    return "$(join(types, ",")) $(_sources_checksum()) fetch-zig $(_zig_download_settings())"
end

# Throws the recorded failure of an attempt with this same key within the last
# hour, if there is one.
function _check_failure_record(prefix, key::AbstractString)
    rec = _failure_record(prefix)
    (isfile(rec) && time() - mtime(rec) < _FAILURE_TTL) || return nothing
    lines = try
        readlines(rec)
    catch
        String[]
    end
    if !isempty(lines) && lines[1] == key
        throw(
            ErrorException(
                join(lines[2:end], "\n") *
                "\n(Not retried for an hour " *
                "unless the native sources, `zig_types`, `zig` or the Zig download settings " *
                "change; delete $rec to " *
                "retry now.)",
            ),
        )
    end
    return nothing
end

function _compile_zig_lib!(types::Vector{String}, zig::AbstractString)
    spec = join(types, ",")
    prefix = _auto_prefix(types)
    mkpath(prefix)
    # Outside the source tree (read-only installs, JABR_ZIG_BUILD_DIR), keep
    # Zig's cache there too: by default it lives in the (read-only) native/.
    inside = startswith(prefix, _NATIVE_DIR * (Sys.iswindows() ? "\\" : "/"))
    cachearg =
        inside ? String[] : String["--cache-dir", joinpath(dirname(prefix), ".zig-cache")]
    # One build per prefix at a time across processes; a process that waited
    # finds the library fresh and skips its own build.
    Pidfile.mkpidlock(joinpath(prefix, "build.lock"); stale_age=1800) do
        _lib_is_fresh(prefix, types) && return nothing
        # The process holding the lock before us may have just failed.
        _check_failure_record(prefix, _failure_key(types, zig))
        stamp = _sources_stamp()
        # A failed build must not leave the previous library looking current.
        rm(_sources_record(prefix); force=true)
        try
            _run_zig_build(zig, spec, prefix, cachearg)
        catch e
            # Record compile failures only: a build that was killed (out of
            # memory, interrupted) is worth retrying on the next load.
            if e isa _ZigBuildError && e.permanent
                try
                    write(
                        _failure_record(prefix),
                        _failure_key(types, zig) * "\n" * sprint(showerror, e),
                    )
                catch
                end
            end
            rethrow()
        end
        rm(_failure_record(prefix); force=true)
        write(_sources_record(prefix), join([stamp[1]; stamp[2]], "\n"))
        return nothing
    end
    return nothing
end

# A failed `zig build`; `permanent` unless it was killed by a signal (directly,
# or a compiler process it ran), so that only reproducible failures are recorded.
struct _ZigBuildError <: Exception
    msg::String
    permanent::Bool
end
Base.showerror(io::IO, e::_ZigBuildError) = print(io, e.msg)

function _run_zig_build(zig, spec, prefix, cachearg)
    @info "Jabr.Zig: compiling libjabr ($spec) into $prefix"
    outbuf = IOBuffer()
    errbuf = IOBuffer()
    proc = try
        cmd = Cmd(
            Cmd(
                String[
                    zig,
                    "build",
                    "lib",
                    "-Dtypes=" * spec,
                    "--prefix",
                    prefix,
                    cachearg...,
                ],
            );
            dir=_NATIVE_DIR,
        )
        run(pipeline(ignorestatus(cmd); stdout=outbuf, stderr=errbuf))
    catch e
        e isa InterruptException && rethrow()
        throw(
            ErrorException(
                "Jabr.Zig: could not run `$zig build lib -Dtypes=$spec` in $_NATIVE_DIR. " *
                "Set ENV[\"JABR_ZIG\"] to a Zig 0.17+ binary (by default the pinned Zig is " *
                "downloaded; with ENV[\"JABR_ZIG_DOWNLOAD\"] = \"0\" `zig` on PATH is used), " *
                "or disable automatic compilation with the Jabr preference `compile_zig = false` " *
                "(manual builds and ENV[\"JABR_LIB\"] still work). Underlying error: " *
                sprint(showerror, e),
            ),
        )
    end
    # `success`, not `exitcode`: a process killed by a signal reports exit code 0.
    if !success(proc)
        out = String(take!(outbuf))
        err = String(take!(errbuf))
        detail = strip(isempty(err) ? out : err)
        how = if proc.termsignal != 0
            "was killed by signal $(proc.termsignal)"
        else
            "failed with exit code $(proc.exitcode)"
        end
        killed = proc.termsignal != 0 || occursin("terminated with signal", detail)
        throw(
            _ZigBuildError(
                "Jabr.Zig: `$zig build lib -Dtypes=$spec` $how." *
                (isempty(detail) ? "" : "\n" * detail),
                !killed,
            ),
        )
    end
    lib = _lib_in(prefix)
    (isfile(lib) && isfile(_types_record(prefix))) || throw(
        ErrorException(
            "Jabr.Zig: `$zig build lib -Dtypes=$spec` succeeded but did not produce $lib " *
            "and its type record",
        ),
    )
    return nothing
end

function _ensure_zig_lib!()
    # An explicit JABR_LIB path takes precedence over automatic compilation.
    isempty(get(ENV, "JABR_LIB", "")) || return nothing
    isempty(Jabr._PREF_ERRORS) || throw(
        ErrorException(
            "Jabr.Zig: invalid Jabr preferences: " * join(Jabr._PREF_ERRORS, "; ")
        ),
    )
    types = Jabr._PREF_ZIG_TYPES
    prefix = _auto_prefix(types)
    _lib_is_fresh(prefix, types) && return nothing
    zig = _resolve_zig(prefix, types)
    # Do not repeat a build that already failed with these sources and `zig`.
    _check_failure_record(prefix, _failure_key(types, zig))
    _compile_zig_lib!(types, zig)
    return nothing
end

# `_zig_executable()`, recording a failed download of the pinned Zig (and
# throwing a recorded one) as `_check_failure_record` does for builds.
function _resolve_zig(prefix, types)
    # An explicit JABR_ZIG downloads nothing.
    isempty(strip(get(ENV, "JABR_ZIG", ""))) || return _zig_executable()
    key = _fetch_failure_key(types)
    _check_failure_record(prefix, key)
    try
        return _zig_executable()
    catch e
        if e isa _ZigFetchError
            try
                mkpath(prefix)
                write(_failure_record(prefix), key * "\n" * sprint(showerror, e))
            catch
            end
        end
        rethrow()
    end
end

# Automatic compilation that never stops Jabr from loading: a failure (no
# `zig`, wrong version, compile error, read-only checkout, ...) is recorded in
# `_build_error` and reported, the Zig backend stays unavailable, and the
# pure-Julia kernels work as usual.
function _try_ensure_zig_lib!(; report::Bool=true)
    try
        _ensure_zig_lib!()
        _build_error[] = nothing
        return true
    catch e
        e isa InterruptException && rethrow()
        msg = sprint(showerror, e)
        _build_error[] = msg
        report &&
            @error "Jabr.Zig: automatic compilation of libjabr (`compile_zig = true`) " *
                "failed; the Zig backend is unavailable, the pure-Julia kernels " *
                "are unaffected.\n" *
                msg
        return false
    end
end

# Opens `p` and reads its type mask; returns `nothing` on success, else why not.
function _open_lib!(p::String)
    err = _build_error[]
    # After a failed automatic build, an older library left in its prefix is
    # out of date (or for other sources): do not load it.
    h = if err === nothing || p != _default_libpath()
        _Libdl.dlopen(p, _Libdl.RTLD_NOW; throw_error=false)
    else
        nothing
    end
    if h === nothing
        if err !== nothing
            return "Jabr.Zig: cannot load $p: the automatic `compile_zig` build failed " *
                   "(fix the cause and restart Julia, or point ENV[\"JABR_LIB\"] at an " *
                   "existing library):\n" *
                   err
        end
        return "Jabr.Zig: cannot load $p. Build it with `zig build lib` in Jabr's native/ " *
               "directory (Zig 0.17), point ENV[\"JABR_LIB\"] at an existing library, or " *
               "enable automatic compilation with the Jabr preferences " *
               "`compile_zig = true` and `zig_types = [\"f32\", \"f64\"]`."
    end
    ver = _Libdl.dlsym(h, :jabr_version; throw_error=false)
    has = _Libdl.dlsym(h, :jabr_has_type; throw_error=false)
    msg = if ver === nothing
        "Jabr.Zig: $p does not export jabr_version; it is not a libjabr build"
    elseif (v = ccall(ver::Ptr{Cvoid}, Cint, ())) != 4
        "Jabr.Zig: $p has ABI version $v; expected 4 (rebuild with `zig build lib`)"
    elseif has === nothing
        "Jabr.Zig: $p does not export jabr_has_type (rebuild with `zig build lib`)"
    else
        nothing
    end
    if msg !== nothing
        _Libdl.dlclose(h)
        return msg
    end
    mask = UInt32(0)
    for (i, (_, tag)) in enumerate(_TYPES)
        ccall(has::Ptr{Cvoid}, Cint, (Cstring,), tag) != 0 && (mask |= UInt32(1) << (i - 1))
    end
    @atomic :monotonic _LIB.mask = mask
    @atomic :release _LIB.handle = h
    return nothing
end

# Loads the library if needed; `false` (with the reason in `_load_failure`)
# when it cannot be loaded.
function _try_load()
    _handle() != C_NULL && return true
    lock(_load_lock) do
        _handle() != C_NULL && return true
        p = libpath()
        mt = mtime(p)   # 0.0 when missing
        f = _load_failure[]
        f !== nothing && f[1] == p && f[2] == mt && return false
        msg = _open_lib!(p)
        msg === nothing && (_load_failure[]=nothing; return true)
        _load_failure[] = (p, mt, msg)
        return false
    end
end

# Like `_try_load`, but once a load failed it does not look again (no lock,
# no `stat`): for constructors and result allocation, which run on zero-copy
# paths. Kernel calls go through `_load`, which notices a library built since.
@inline function _quick_load()
    _handle() != C_NULL && return true
    _load_failure[] !== nothing && return false
    return _try_load()
end

function _load()
    _try_load() && return _handle()
    f = _load_failure[]
    return throw(
        ErrorException(f === nothing ? "Jabr.Zig: cannot load $(libpath())" : f[3])
    )
end

"""
    Zig.isavailable() -> Bool

Whether the `libjabr` shared library can be loaded.

    Zig.isavailable(T::Type) -> Bool

Whether the library is loadable and was compiled with kernels for element
type `T` (for example `Zig.isavailable(ComplexF64)`).

A failed load is not retried until the library file changes.
"""
isavailable() = _try_load()

@inline function _sym(r::Base.RefValue{Ptr{Cvoid}}, name::Symbol)
    p = r[]
    p != C_NULL && return p
    return _sym_slow(r, name)
end
@noinline function _sym_slow(r, name)
    h = _load()
    p = _Libdl.dlsym(h, name; throw_error=false)
    p === nothing && _missing_symbol(name)
    r[] = p
    return p
end

@noinline function _missing_symbol(name)
    s = String(name)
    msg = "Jabr.Zig: symbol $s is missing from $(libpath())."
    if startswith(s, "jabr_")
        parts = split(s, '_'; limit=3)
        if length(parts) == 3
            tag = parts[2]
            for (T, t) in _TYPES
                if t == tag
                    msg *=
                        " Element type $T ($tag) is not compiled into this libjabr; " *
                        "add \"$tag\" to Jabr's `zig_types` preference (or rebuild with " *
                        "`zig build lib -Dtypes=...`)."
                    break
                end
            end
        end
    end
    throw(ErrorException(msg))
end

# ---------------------------------------------------------------------------
# Float80 / Float128: bit-compatible mirrors of Zig's f80 / f128
# ---------------------------------------------------------------------------

"""
    Float80 <: AbstractFloat

x87 80-bit extended precision (64-bit significand), stored in 16 bytes like
Zig's `f80` (the upper 6 bytes are zero). Arithmetic, comparisons, rounding,
parsing and printing call the Zig library, so they are exactly Zig's.
Convert with `Float80(x)` from `Float64`, integers, `BigFloat` or strings.
"""
primitive type Float80 <: AbstractFloat 128 end

"""
    Float128 <: AbstractFloat

IEEE 754 binary128 (113-bit significand), bit-compatible with Zig's `f128`.
Arithmetic is performed by the Zig library (software quad precision).
"""
primitive type Float128 <: AbstractFloat 128 end

const _ExtFloat = Union{Float80,Float128}

const _MASK80 = (UInt128(1) << 80) - 1
_canon(x::Float80) = reinterpret(Float80, reinterpret(UInt128, x) & _MASK80)
_canon(x::Float128) = x
_signmask(::Type{Float80}) = UInt128(1) << 79
_signmask(::Type{Float128}) = UInt128(1) << 127
_tname(::Type{Float80}) = "f80"
_tname(::Type{Float128}) = "f128"

for (F, t) in ((Float80, "f80"), (Float128, "f128"))
    for f in (
        :from_f64,
        :to_f64,
        :from_i64,
        :to_i64,
        :add,
        :sub,
        :mul,
        :div,
        :rem,
        :fma,
        :sqrt,
        :trunc,
        :floor,
        :ceil,
        :round,
        :cmp,
        :parse,
        :format,
    )
        ref = Symbol(:_p_, t, :_, f)
        name = QuoteNode(Symbol("jabr_", t, "_", f))
        @eval const $ref = Ref{Ptr{Cvoid}}(C_NULL)
        push!(_SYM_REFS, getfield(@__MODULE__, ref))
        @eval @inline _fp(::Type{$F}, ::Val{$(QuoteNode(f))}) = _sym($ref, $name)
    end
end

@inline function _binop(::Type{F}, op::Val, a::F, b::F) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, op), Cvoid, (Ref{F}, Ref{F}, Ref{F}), a, b, out)
    return _canon(out[])
end
@inline function _unop(::Type{F}, op::Val, a::F) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, op), Cvoid, (Ref{F}, Ref{F}), a, out)
    return _canon(out[])
end

function (::Type{F})(x::Float64) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, Val(:from_f64)), Cvoid, (Float64, Ref{F}), x, out)
    return _canon(out[])
end
(::Type{F})(x::Union{Float16,Float32}) where {F<:_ExtFloat} = F(Float64(x))
(::Type{F})(x::Bool) where {F<:_ExtFloat} = F(Float64(x))
function (::Type{F})(x::Int64) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, Val(:from_i64)), Cvoid, (Int64, Ref{F}), x, out)
    return _canon(out[])
end
function (::Type{F})(x::Union{Int8,Int16,Int32,UInt8,UInt16,UInt32}) where {F<:_ExtFloat}
    return F(Int64(x))
end
function (::Type{F})(x::Integer) where {F<:_ExtFloat}
    return typemin(Int64) <= x <= typemax(Int64) ? F(Int64(x)) : parse(F, string(x))
end
function (::Type{F})(x::BigFloat) where {F<:_ExtFloat}
    return isfinite(x) ? parse(F, string(x)) : F(Float64(x))
end
(::Type{F})(x::Rational) where {F<:_ExtFloat} = F(numerator(x)) / F(denominator(x))
(::Type{F})(x::F) where {F<:_ExtFloat} = x
Float80(x::Float128) = parse(Float80, string(x))
Float128(x::Float80) = parse(Float128, string(x))
(::Type{F})(x::AbstractString) where {F<:_ExtFloat} = parse(F, x)

Base.Float64(x::F) where {F<:_ExtFloat} = ccall(_fp(F, Val(:to_f64)), Float64, (Ref{F},), x)
Base.Float32(x::_ExtFloat) = Float32(Float64(x))
Base.Float16(x::_ExtFloat) = Float16(Float64(x))
Base.BigFloat(x::_ExtFloat; kws...) = BigFloat(string(x); kws...)
function Base.Int64(x::F) where {F<:_ExtFloat}
    (
        isfinite(x) &&
        trunc(x) == x &&
        F(-9.223372036854775808e18) <= x < F(9.223372036854775808e18)
    ) || throw(InexactError(:Int64, Int64, x))
    return ccall(_fp(F, Val(:to_i64)), Int64, (Ref{F},), x)
end
(::Type{I})(x::_ExtFloat) where {I<:Integer} = I(Int64(x))
Base.Bool(x::_ExtFloat) =
    if iszero(x)
        false
    elseif x == one(x)
        true
    else
        throw(InexactError(:Bool, Bool, x))
    end

function Base.parse(::Type{F}, s::AbstractString) where {F<:_ExtFloat}
    str = String(strip(s))
    out = Ref{F}()
    st = ccall(
        _fp(F, Val(:parse)), Cint, (Ptr{UInt8}, Csize_t, Ref{F}), str, sizeof(str), out
    )
    st == 0 || throw(ArgumentError("cannot parse $(repr(s)) as $F"))
    return _canon(out[])
end
function Base.tryparse(::Type{F}, s::AbstractString) where {F<:_ExtFloat}
    try
        return parse(F, s)
    catch
        return nothing
    end
end

function Base.string(x::F) where {F<:_ExtFloat}
    buf = Vector{UInt8}(undef, 64)
    n = ccall(
        _fp(F, Val(:format)), Csize_t, (Ref{F}, Ptr{UInt8}, Csize_t), x, buf, length(buf)
    )
    return String(resize!(buf, n))
end
Base.show(io::IO, x::F) where {F<:_ExtFloat} = print(io, F, "(\"", string(x), "\")")
Base.print(io::IO, x::_ExtFloat) = print(io, string(x))

Base.:+(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:add), a, b)
Base.:-(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:sub), a, b)
Base.:*(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:mul), a, b)
Base.:/(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:div), a, b)
Base.rem(a::F, b::F) where {F<:_ExtFloat} = _binop(F, Val(:rem), a, b)
Base.:-(a::F) where {F<:_ExtFloat} = reinterpret(F, reinterpret(UInt128, a) ⊻ _signmask(F))
function Base.abs(a::F) where {F<:_ExtFloat}
    return reinterpret(F, reinterpret(UInt128, a) & ~_signmask(F))
end
Base.signbit(a::F) where {F<:_ExtFloat} = reinterpret(UInt128, a) & _signmask(F) != 0
Base.sqrt(a::F) where {F<:_ExtFloat} = _unop(F, Val(:sqrt), a)
Base.trunc(a::F) where {F<:_ExtFloat} = _unop(F, Val(:trunc), a)
Base.floor(a::F) where {F<:_ExtFloat} = _unop(F, Val(:floor), a)
Base.ceil(a::F) where {F<:_ExtFloat} = _unop(F, Val(:ceil), a)
Base.round(a::F) where {F<:_ExtFloat} = _unop(F, Val(:round), a)
function Base.fma(a::F, b::F, c::F) where {F<:_ExtFloat}
    out = Ref{F}()
    ccall(_fp(F, Val(:fma)), Cvoid, (Ref{F}, Ref{F}, Ref{F}, Ref{F}), a, b, c, out)
    return _canon(out[])
end
Base.muladd(a::F, b::F, c::F) where {F<:_ExtFloat} = a * b + c
function Base.hypot(a::F, b::F) where {F<:_ExtFloat}
    x, y = abs(a), abs(b)
    m = x < y ? y : x
    (iszero(m) || isinf(m)) && return m
    return m * sqrt((x / m) * (x / m) + (y / m) * (y / m))
end
Base.abs(z::Complex{F}) where {F<:_ExtFloat} = hypot(real(z), imag(z))

@inline _cmp(a::F, b::F) where {F<:_ExtFloat} =
    ccall(_fp(F, Val(:cmp)), Cint, (Ref{F}, Ref{F}), a, b)
@inline _cmp(a::Float80, b::Float128) = _cmp(Float128(a), b)
@inline _cmp(a::Float128, b::Float80) = _cmp(a, Float128(b))
Base.:(==)(a::F, b::F) where {F<:_ExtFloat} = _cmp(a, b) == 0
Base.:<(a::F, b::F) where {F<:_ExtFloat} = _cmp(a, b) == -1
Base.:<=(a::F, b::F) where {F<:_ExtFloat} = (c=_cmp(a, b); c == -1 || c == 0)
function Base.isless(a::F, b::F) where {F<:_ExtFloat}
    if isnan(a)
        false
    elseif isnan(b)
        true
    else
        (signbit(a) && !signbit(b) && iszero(a) && iszero(b)) || a < b
    end
end
Base.isnan(a::_ExtFloat) = _cmp(a, a) == 2
Base.isinf(a::F) where {F<:_ExtFloat} = !isnan(a) && isnan(a - a)
Base.isfinite(a::F) where {F<:_ExtFloat} = !isnan(a - a)
Base.iszero(a::F) where {F<:_ExtFloat} = reinterpret(UInt128, abs(a)) == 0
function Base.hash(x::_ExtFloat, h::UInt)
    return if isfinite(x) && Float64(x) == x
        hash(Float64(x), h)
    else
        hash(reinterpret(UInt128, _canon(x)), h)
    end
end

Base.zero(::Type{F}) where {F<:_ExtFloat} = reinterpret(F, UInt128(0))
Base.one(::Type{F}) where {F<:_ExtFloat} = F(1.0)
Base.precision(::Type{Float80}) = 64
Base.precision(::Type{Float128}) = 113
Base.eps(::Type{F}) where {F<:_ExtFloat} = F(2.0^(1 - precision(F)))
Base.floatmax(::Type{Float80}) = parse(Float80, "1.18973149535723176502e4932")
function Base.floatmax(::Type{Float128})
    return parse(Float128, "1.18973149535723176508575932662800702e4932")
end
Base.floatmin(::Type{Float80}) = parse(Float80, "3.36210314311209350626e-4932")
function Base.floatmin(::Type{Float128})
    return parse(Float128, "3.36210314311209350626267781732175260e-4932")
end
Base.typemax(::Type{F}) where {F<:_ExtFloat} = F(Inf)
Base.typemin(::Type{F}) where {F<:_ExtFloat} = F(-Inf)
Base.float(::Type{F}) where {F<:_ExtFloat} = F
Base.widen(::Type{Float80}) = Float128

function Base.promote_rule(
    ::Type{F}, ::Type{<:Union{Float16,Float32,Float64,Integer}}
) where {F<:_ExtFloat}
    return F
end
Base.promote_rule(::Type{F}, ::Type{<:Rational}) where {F<:_ExtFloat} = F
Base.promote_rule(::Type{Float128}, ::Type{Float80}) = Float128
Base.promote_rule(::Type{BigFloat}, ::Type{<:_ExtFloat}) = BigFloat
Base.convert(::Type{F}, x::Real) where {F<:_ExtFloat} = F(x)
Base.convert(::Type{F}, x::F) where {F<:_ExtFloat} = x

# ---------------------------------------------------------------------------
# Supported element types and the matrix family
# ---------------------------------------------------------------------------

const _TYPES = (
    (Float16, "f16"),
    (Float32, "f32"),
    (Float64, "f64"),
    (Float80, "f80"),
    (Float128, "f128"),
    (ComplexF16, "c16"),
    (ComplexF32, "c32"),
    (ComplexF64, "c64"),
    (Complex{Float80}, "c80"),
    (Complex{Float128}, "c128"),
)

"""
    Zig.ScalarTypes

Union of the element types supported by the Zig kernels: `Float16`,
`Float32`, `Float64`, `Float80`, `Float128` and `Complex` of each.
"""
const ScalarTypes = Union{map(first, _TYPES)...}

_abi_supported(::Type{T}) where {T} = T <: ScalarTypes && isconcretetype(T)
# Element types of Zig matrices (results of other types are plain `Matrix`es).
_supported(::Type{T}) where {T} = _abi_supported(T)

# Storage the Zig kernels take (strided or layout); other arrays (non-strided
# views, ...) run in Julia whatever the backend, so a missing element type
# is only an error for these.
function _zig_shaped(a)
    a isa AbstractArray || return true
    a isa AbstractLayoutMatrix && return true
    a isa AbstractVector && return _vdesc(a) !== nothing
    return _mdesc(a) !== nothing
end

for (i, (T, t)) in enumerate(_TYPES)
    bit = UInt32(1) << (i - 1)
    @eval @inline _type_bit(::Type{$T}) = $bit
    @eval @inline _type_tag(::Type{$T}) = $t
end
@inline _type_bit(::Type) = UInt32(0)
@inline _type_tag(::Type{T}) where {T} = string(T)

@inline function _compiled(::Type{T}) where {T}
    bit = _type_bit(T)
    bit == 0 && return false
    _handle() == C_NULL && return false
    return (_mask() & bit) != 0
end

@inline function _available(::Type{T}) where {T}
    bit = _type_bit(T)
    bit == 0 && return false
    if _handle() == C_NULL
        _try_load() || return false
    end
    return (_mask() & bit) != 0
end

function isavailable(::Type{T}) where {T}
    return _available(T)
end

"""
    Zig.configure(; compile_zig=nothing, types=nothing) -> nothing

Write Jabr's `compile_zig` and/or `zig_types` preferences to the active
project's `LocalPreferences.toml` using Preferences.jl. `types` accepts the
same values as the `zig_types` preference (a vector of ABI type tags such as
`["f32", "f64", "c64"]`, or `"all"`). The new settings take effect the next
time `Jabr` is precompiled or reloaded, e.g. after restarting Julia or
running `Pkg.precompile()`.
"""
function configure(; compile_zig=nothing, types=nothing)
    pairs = Pair{String,Any}[]
    if compile_zig !== nothing
        compile_zig isa Bool ||
            throw(ArgumentError("`compile_zig` must be a Bool; got $(repr(compile_zig))"))
        push!(pairs, "compile_zig" => compile_zig)
    end
    if types !== nothing
        push!(pairs, "zig_types" => Jabr._normalize_zig_types(types))
    end
    isempty(pairs) &&
        throw(ArgumentError("specify at least one of `compile_zig` or `types`"))
    Jabr.Preferences.set_preferences!(Jabr, pairs...; force=true)
    return nothing
end

"""
    Zig.compiled_types() -> Vector{String}

Scalar-type tags compiled into the loaded `libjabr` (a subset of `f16`, `f32`,
`f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`), or an empty vector
when the library is unavailable.
"""
function compiled_types()
    isavailable() || return String[]
    mask = _mask()
    return String[
        t for (i, (_, t)) in enumerate(_TYPES) if (mask & (UInt32(1) << (i - 1))) != 0
    ]
end

@noinline function _not_compiled(::Type{T}) where {T}
    throw(
        ArgumentError(
            "Zig matrices support element type $T, but this libjabr ($(libpath())) was not " *
            "compiled with it ($(_type_tag(T))). Add \"$(_type_tag(T))\" to Jabr's `zig_types` " *
            "preference (or rebuild with `zig build lib -Dtypes=...`). Compiled types: " *
            "$(join(compiled_types(), ", ")).",
        ),
    )
end

# Element-type check of the Zig constructors. Without a loadable library,
# wrapping still works (zero-copy conversions need no kernels); kernel calls
# then report how to build the library. With one, `T` must be compiled in.
function _check_eltype(::Type{T}) where {T}
    _abi_supported(T) || throw(
        ArgumentError(
            "Zig matrices support element types $(join(map(t -> string(t[1]), _TYPES), ", ")); got $T",
        ),
    )
    _compiled(T) && return nothing
    _quick_load() || return nothing
    _compiled(T) || _not_compiled(T)
    return nothing
end

"""
    Zig.LayoutMatrix{T,L} <: AbstractLayoutMatrix{T,L}

Matrix stored in `mem::Memory{T}` from element `offset + 1` with layout `L`
and leading dimension `ld`; kernel calls run the native Zig kernels. `T`
must be one of [`Zig.ScalarTypes`](@ref) (anything else throws
`ArgumentError`). Construct like the Julia family:

    Zig.RowMajorMatrix(data, rows, cols; ld=cols)   # wrap a flat buffer (no copy)
    Zig.ColMajorMatrix(A::Matrix)                   # share A's memory (no copy)
    Zig.RowMajorMatrix(transpose(A))                # also shares A's memory
    Zig.ColMajorMatrix(J::Julia.ColMajorMatrix)     # switch backend, no copy
    Zig.ColMajorMatrix{T}(undef, rows, cols)
"""
struct LayoutMatrix{T,L<:MemoryLayout} <: AbstractLayoutMatrix{T,L}
    mem::Memory{T}
    offset::Int
    rows::Int
    cols::Int
    ld::Int

    function LayoutMatrix{T,L}(
        mem::Memory{T}, offset::Int, rows::Int, cols::Int, ld::Int
    ) where {T,L<:MemoryLayout}
        _check_eltype(T)
        return LayoutMatrix{T,L}(Jabr._SkipEltypeCheck(), mem, offset, rows, cols, ld)
    end
    function LayoutMatrix{T,L}(
        ::Jabr._SkipEltypeCheck, mem::Memory{T}, offset::Int, rows::Int, cols::Int, ld::Int
    ) where {T,L<:MemoryLayout}
        Jabr._layout_check(
            L,
            mem,
            offset,
            rows,
            cols,
            ld,
            L === RowMajor ? "Zig.RowMajorMatrix" : "Zig.ColMajorMatrix",
        )
        return new{T,L}(mem, offset, rows, cols, ld)
    end
end

Core.eval(@__MODULE__, Jabr._family_defs("Zig"))
Core.eval(@__MODULE__, Jabr._packed_defs("Zig"))

@doc """
    Zig.RowMajorMatrix{T} = Zig.LayoutMatrix{T,RowMajor}

Row-major matrix on the Zig kernels (exported as `ZigRowMajorMatrix`).
""" RowMajorMatrix

@doc """
    Zig.ColMajorMatrix{T} = Zig.LayoutMatrix{T,ColMajor}

Column-major matrix on the Zig kernels (exported as `ZigColMajorMatrix`).
""" ColMajorMatrix

# ---------------------------------------------------------------------------
# Workspaces and kernel calls
# ---------------------------------------------------------------------------

for (T, t) in _TYPES
    for f in (:workspace_create, :workspace_destroy, :gemm, :rankk, :symm, :trmm, :trsm)
        ref = Symbol(:_p_, t, :_, f)
        name = QuoteNode(Symbol("jabr_", t, "_", f))
        @eval const $ref = Ref{Ptr{Cvoid}}(C_NULL)
        push!(_SYM_REFS, getfield(@__MODULE__, ref))
        @eval @inline _kp(::Type{$T}, ::Val{$(QuoteNode(f))}) = _sym($ref, $name)
    end
end

"""
    Zig.Workspace{T}(max_threads=1)

Packing buffers and worker pool of the Zig kernels for element type `T`.
Threads are native (not Julia) threads; `max_threads` bounds the `threads`
argument of each call. Freed by a finalizer or explicitly with `close(ws)`.
A workspace serves one call at a time; use one per task.
"""
mutable struct Workspace{T}
    ptr::Ptr{Cvoid}
    max_threads::Int
    scratch::Vector{T}

    function Workspace{T}(max_threads::Integer=1) where {T}
        _check_eltype(T)
        max_threads >= 1 || throw(ArgumentError("max_threads must be >= 1"))
        out = Ref{Ptr{Cvoid}}(C_NULL)
        st = ccall(
            _kp(T, Val(:workspace_create)),
            Cint,
            (Csize_t, Ref{Ptr{Cvoid}}),
            max_threads,
            out,
        )
        _check_status(st, "workspace_create")
        ws = new{T}(out[], Int(max_threads), T[])
        finalizer(_destroy!, ws)
        return ws
    end
end
Workspace(::Type{T}, max_threads::Integer=1) where {T} = Workspace{T}(max_threads)

function _destroy!(ws::Workspace{T}) where {T}
    p = ws.ptr
    if p != C_NULL
        ws.ptr = C_NULL
        ccall(_kp(T, Val(:workspace_destroy)), Cvoid, (Ptr{Cvoid},), p)
    end
    return nothing
end
Base.close(ws::Workspace) = _destroy!(ws)
Base.isopen(ws::Workspace) = ws.ptr != C_NULL

function _check_status(st::Cint, what)
    st == 0 && return nothing
    st == 1 && throw(OutOfMemoryError())
    st == 2 && throw(DimensionMismatch("Zig $what: dimension mismatch"))
    st == 3 && throw(ArgumentError("Zig $what: invalid thread count"))
    return throw(ArgumentError("Zig $what: invalid argument (status $st)"))
end

function Jabr._ws_threads(ws::Workspace, threads::Integer)
    ws.ptr == C_NULL && throw(ArgumentError("Zig workspace is closed"))
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    threads <= ws.max_threads ||
        throw(ArgumentError("workspace max_threads=$(ws.max_threads) < requested $threads"))
    return Int(threads)
end

# `jabr_matrix` descriptor.
struct _Mat
    data::Ptr{Cvoid}
    rows::Csize_t
    cols::Csize_t
    ld::Csize_t
    layout::Cint
end
@inline _desc(X::AbstractLayoutMatrix{T,L}) where {T,L} =
    _Mat(Ptr{Cvoid}(pointer(X)), X.rows, X.cols, X.ld, L === RowMajor ? Cint(0) : Cint(1))
@inline _op(tr::Bool, cj::Bool) = Cint(tr) | (Cint(cj) << 1)

function Jabr._lgemm!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    atr::Bool,
    acj::Bool,
    B::AbstractLayoutMatrix{T},
    btr::Bool,
    bcj::Bool,
    a::T,
    b::T,
    nt::Int,
) where {T}
    fp = _kp(T, Val(:gemm))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        db = Ref(_desc(B))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            dc::Ref{_Mat},
            da::Ref{_Mat},
            _op(atr, acj)::Cint,
            db::Ref{_Mat},
            _op(btr, bcj)::Cint,
            Ref(a)::Ref{T},
            Ref(b)::Ref{T},
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, "gemm")
    return C
end

function Jabr._lrankk!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    upper::Bool,
    herm::Bool,
    A::AbstractLayoutMatrix{T},
    ltr::Bool,
    lcj::Bool,
    B::Union{Nothing,AbstractLayoutMatrix{T}},
    rtr::Bool,
    rcj::Bool,
    a::T,
    b::T,
    nt::Int,
) where {T}
    fp = _kp(T, Val(:rankk))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        if B === nothing
            @ccall gc_safe = true $fp(
                ws.ptr::Ptr{Cvoid},
                dc::Ref{_Mat},
                Cint(upper)::Cint,
                Cint(herm)::Cint,
                da::Ref{_Mat},
                _op(ltr, lcj)::Cint,
                C_NULL::Ptr{_Mat},
                Cint(0)::Cint,
                Ref(a)::Ref{T},
                Ref(b)::Ref{T},
                nt::Csize_t,
            )::Cint
        else
            db = Ref(_desc(B))
            @ccall gc_safe = true $fp(
                ws.ptr::Ptr{Cvoid},
                dc::Ref{_Mat},
                Cint(upper)::Cint,
                Cint(herm)::Cint,
                da::Ref{_Mat},
                _op(ltr, lcj)::Cint,
                db::Ref{_Mat},
                _op(rtr, rcj)::Cint,
                Ref(a)::Ref{T},
                Ref(b)::Ref{T},
                nt::Csize_t,
            )::Cint
        end
    end
    _check_status(st, herm ? "rank-k (Hermitian)" : "rank-k")
    return C
end

function Jabr._lsymm!(
    ws::Workspace{T},
    C::AbstractLayoutMatrix{T},
    A::AbstractLayoutMatrix{T},
    ucj::Bool,
    B::AbstractLayoutMatrix{T},
    btr::Bool,
    bcj::Bool,
    a::T,
    b::T,
    side_left::Bool,
    upper::Bool,
    herm::Bool,
    nt::Int,
) where {T}
    fp = _kp(T, Val(:symm))
    st = GC.@preserve ws C A B begin
        dc = Ref(_desc(C))
        da = Ref(_desc(A))
        db = Ref(_desc(B))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            dc::Ref{_Mat},
            da::Ref{_Mat},
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Cint(ucj)::Cint,
            db::Ref{_Mat},
            _op(btr, bcj)::Cint,
            Ref(a)::Ref{T},
            Ref(b)::Ref{T},
            Cint(side_left)::Cint,
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, herm ? "hemm" : "symm")
    return C
end

function Jabr._ltri!(
    ws::Workspace{T},
    A::AbstractLayoutMatrix{T},
    X::AbstractLayoutMatrix{T},
    a::T,
    side_left::Bool,
    upper::Bool,
    tr::Bool,
    cj::Bool,
    unit::Bool,
    nt::Int,
    is_trmm::Bool,
) where {T}
    fp = is_trmm ? _kp(T, Val(:trmm)) : _kp(T, Val(:trsm))
    st = GC.@preserve ws A X begin
        da = Ref(_desc(A))
        dx = Ref(_desc(X))
        @ccall gc_safe = true $fp(
            ws.ptr::Ptr{Cvoid},
            da::Ref{_Mat},
            Cint(upper)::Cint,
            _op(tr, cj)::Cint,
            Cint(unit)::Cint,
            dx::Ref{_Mat},
            Ref(a)::Ref{T},
            Cint(side_left)::Cint,
            nt::Csize_t,
        )::Cint
    end
    _check_status(st, is_trmm ? "trmm" : "trsm")
    return X
end

# Workspace-first layout kernels on Zig workspaces:
#   Zig.gemm!(ws::Zig.Workspace, C, A, B, alpha, beta; transa, transb, threads), ...
function gemm! end
function gemm_nn! end
function gemm_nt! end
function gemm_tn! end
function gemm_tt! end
function syrk! end
function syrk_lower! end
function syrk_upper! end
function syr2k! end
function herk! end
function her2k! end
function symm! end
function hemm! end
function trmm! end
function trsm! end
function trsm_lower! end
function trsm_upper! end
Core.eval(@__MODULE__, Jabr._ws_kernel_defs(:Workspace, :LayoutMatrix))

include("zig_vector.jl")
include("zig_blas12.jl")

# Build at precompile time too, so `Pkg.precompile` does the slow compile up
# front. A failure here is not reported: `__init__` retries and reports it.
if Jabr._PREF_COMPILE_ZIG
    _try_ensure_zig_lib!(; report=false)
end

function _init!()
    for r in _SYM_REFS
        r[] = C_NULL
    end
    @atomic :release _LIB.handle = C_NULL
    @atomic :monotonic _LIB.mask = UInt32(0)
    _load_failure[] = nothing
    _build_error[] = nothing
    _PREFS_ROOT[] = nothing
    _PINNED_ZIG[] = nothing
    if isdefined(Jabr, :_ZIG_FACTOR_SYMS)
        lock(Jabr._ZIG_FACTOR_LOCK) do
            for r in values(Jabr._ZIG_FACTOR_SYMS)
                r[] = C_NULL
            end
        end
    end
    # Packages that depend on Jabr run this while they precompile; the build
    # belongs to Jabr's own precompilation (above) and to real sessions.
    if ccall(:jl_generating_output, Cint, ()) == 0
        # (with `compile_zig` they are reported as the build failure, unless
        # JABR_LIB skips the build)
        if !isempty(Jabr._PREF_ERRORS) &&
            (!Jabr._PREF_COMPILE_ZIG || !isempty(get(ENV, "JABR_LIB", "")))
            @error "Jabr.Zig: ignoring invalid Jabr preferences: " *
                join(Jabr._PREF_ERRORS, "; ")
        end
        # Open a fresh build right away, before another process can replace it.
        Jabr._PREF_COMPILE_ZIG && _try_ensure_zig_lib!() && _try_load()
    end
    return nothing
end

end # module Zig
