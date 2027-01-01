using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace Jabr;

internal static class Loader
{
    internal static readonly string[] AllTags =
    {
        "f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"
    };

    internal static string NormalizeTypes(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) raw = "all";
        var output = new List<string>();
        // Tags are separated by commas or whitespace, as in the types record.
        foreach (var part in raw.Split(new[] { ',', ' ', '\t', '\r', '\n' }))
        {
            var s = part.Trim().ToLowerInvariant();
            if (s.Length == 0) continue;
            if (s == "all" || s == "*")
            {
                foreach (var t in AllTags)
                    if (!output.Contains(t)) output.Add(t);
                continue;
            }
            if (!AllTags.Contains(s))
                throw new JabrException($"unknown scalar type \"{s}\" in JABR_TYPES");
            if (!output.Contains(s)) output.Add(s);
        }
        if (output.Count == 0)
            throw new JabrException("JABR_TYPES must list at least one scalar type");
        return string.Join(",", output);
    }

    private static bool EnvFlag(string name, bool defaultValue)
    {
        var raw = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrWhiteSpace(raw)) return defaultValue;
        return raw.Trim().ToLowerInvariant() switch
        {
            "1" or "true" or "yes" or "on" => true,
            "0" or "false" or "no" or "off" => false,
            // A typo such as "flase" is an error rather than silently ignored.
            _ => throw new JabrException($"{name}=\"{raw}\" is not a boolean (use 1/true/yes/on or 0/false/no/off)"),
        };
    }

    private static string[] LibNames()
    {
        if (OperatingSystem.IsWindows()) return new[] { "jabr.dll", "libjabr.dll" };
        if (OperatingSystem.IsMacOS()) return new[] { "libjabr.dylib", "libjabr.so" };
        return new[] { "libjabr.so" };
    }

    // Jabr's Zig source directory. Automatic builds run `zig build` there, which
    // executes build.zig, so an unrelated Zig project must never qualify.
    private static bool IsNativeDir(string dir)
    {
        return File.Exists(Path.Combine(dir, "build.zig"))
            && File.Exists(Path.Combine(dir, "include", "jabr.h"))
            && File.Exists(Path.Combine(dir, "src", "capi.zig"))
            && File.Exists(Path.Combine(dir, "src", "jabr.zig"));
    }

    // Zig's types record (the raw -Dtypes string), normalized the way capi.zig
    // reads it: tags separated by commas, spaces or tabs, and an empty record
    // meaning every type. null when it is unreadable or invalid.
    private static string? BuiltTypes(string nativeDir)
    {
        try
        {
            var record = File.ReadAllText(Path.Combine(nativeDir, "zig-out", "lib", "libjabr.types"));
            var tags = record.Split(new[] { ',', ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            return NormalizeTypes(string.Join(",", tags));
        }
        catch (Exception e) when (e is IOException or JabrException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    // Whether Zig's types record is missing, invalid, or lacks a type in spec.
    private static bool LacksTypes(string nativeDir, string spec)
    {
        var record = BuiltTypes(nativeDir);
        if (record == null) return true;
        var built = record.Split(',');
        return spec.Split(',').Any(t => !built.Contains(t));
    }

    // Whether the normalized list built has every tag in want. A library with extra types is still fresh: only a missing type forces a
    // rebuild, so bindings that request different sets (f64-only ones add f64)
    // never rebuild in turn.
    private static bool CoversTypes(string built, string want) =>
        !want.Split(',').Except(built.Split(','), StringComparer.Ordinal).Any();

    private static string? FindNativeDir()
    {
        var env = Environment.GetEnvironmentVariable("JABR_NATIVE_DIR");
        if (!string.IsNullOrWhiteSpace(env))
        {
            var p = Path.GetFullPath(env.Trim());
            if (IsNativeDir(p)) return p;
            // An explicit override is never silently replaced by another tree.
            throw new JabrException(
                $"JABR_NATIVE_DIR={p} is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)");
        }
        // Exactly the repository layout: csharp/src/Loader.cs -> native/, from
        // this file's compile-time path. Never the working directory or an
        // arbitrary ancestor of the application (an app under /tmp would find
        // a planted /tmp/native): whoever controls them could plant a native/
        // tree whose library would be loaded, or whose build.zig `zig build`
        // would run. Set JABR_NATIVE_DIR or JABR_LIB instead.
        var source = SourcePath();
        if (!Path.IsPathFullyQualified(source)) return null;
        var srcDir = new DirectoryInfo(Path.GetDirectoryName(source)!);
        var repo = srcDir.Parent?.Parent;
        if (srcDir.Name != "src" || srcDir.Parent?.Name != "csharp" || repo == null) return null;
        var native = Path.Combine(repo.FullName, "native");
        if (!IsNativeDir(native)) return null;
        // The compile-time path is the build machine's (a package built in
        // C:\src\Jabr checks that path wherever it runs), so the tree there
        // must be one no other user can replace. The resolved tree is used
        // from then on.
        return Trust.RequireTrusted(native);
    }

    private static string SourcePath([System.Runtime.CompilerServices.CallerFilePath] string path = "") => path;

    private static string? FindLib(string dir)
    {
        foreach (var name in LibNames())
        {
            var p = Path.Combine(dir, name);
            if (File.Exists(p)) return p;
        }
        return null;
    }

    private static DateTime NewestSourceMtime(string nativeDir)
    {
        var newest = DateTime.MinValue;
        void Consider(string path)
        {
            if (File.Exists(path))
            {
                var t = File.GetLastWriteTimeUtc(path);
                if (t > newest) newest = t;
            }
        }
        Consider(Path.Combine(nativeDir, "build.zig"));
        Consider(Path.Combine(nativeDir, "include", "jabr.h"));
        var src = Path.Combine(nativeDir, "src");
        if (Directory.Exists(src))
            foreach (var f in Directory.EnumerateFiles(src, "*.zig", SearchOption.AllDirectories))
                Consider(f);
        return newest;
    }

    // Where `zig build lib` installs the shared library: Zig puts Windows DLLs
    // in zig-out/bin (import libraries stay in zig-out/lib).
    private static string BuiltLibDir(string nativeDir) =>
        Path.Combine(nativeDir, "zig-out", OperatingSystem.IsWindows() ? "bin" : "lib");

    private static bool Usable(string nativeDir, string lib, string required)
    {
        if (!File.Exists(lib)) return false;
        // Zig records the -Dtypes selection in zig-out/lib on every platform.
        var built = BuiltTypes(nativeDir);
        if (built == null || !CoversTypes(built, required)) return false;
        return File.GetLastWriteTimeUtc(lib) >= NewestSourceMtime(nativeDir);
    }

    // Windows PowerShell by its full path: a bare "powershell" is also looked
    // up in the current directory, which may hold a planted one.
    private static string PowerShell()
    {
        var root = Environment.GetEnvironmentVariable("SystemRoot");
        if (string.IsNullOrWhiteSpace(root))
            throw new JabrException("SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary");
        var ps = System.IO.Path.Combine(root.Trim(), "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
        // A relative path would be looked up from the current directory.
        if (!System.IO.Path.IsPathFullyQualified(ps) || !File.Exists(ps))
            throw new JabrException($"{ps} (which runs fetch-zig.ps1) was not found; set JABR_ZIG to a Zig 0.17+ binary");
        return ps;
    }

    // The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh
    // (fetch-zig.ps1 on Windows) reuses the per-user cached copy or downloads
    // it, verified against the pinned SHA-256, and prints its path. Null when
    // JABR_ZIG_DOWNLOAD=0 turns downloading off (zig on PATH is used instead).
    // The script's messages go straight to stderr.
    private static string? PinnedZig(string nativeDir)
    {
        // Read here rather than taken from the script's exit status 3, which
        // another failure could also produce; an invalid value is an error.
        if (!EnvFlag("JABR_ZIG_DOWNLOAD", true))
            return null;
        var windows = OperatingSystem.IsWindows();
        var script = System.IO.Path.Combine(nativeDir, "tools", windows ? "fetch-zig.ps1" : "fetch-zig.sh");
        if (!File.Exists(script))
            throw new JabrException($"{script}, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary");
        var psi = new ProcessStartInfo
        {
            // /bin/sh, not "sh": .NET looks a bare name up in the current
            // directory too, which may hold a planted one.
            FileName = windows ? PowerShell() : "/bin/sh",
            RedirectStandardOutput = true,
            // Closed right away: Windows PowerShell can wait forever on an
            // inherited stdin pipe that stays open.
            RedirectStandardInput = true,
            // fetch-zig prints the path as UTF-8.
            StandardOutputEncoding = System.Text.Encoding.UTF8,
            UseShellExecute = false,
        };
        if (windows)
            foreach (var a in new[] { "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File" })
                psi.ArgumentList.Add(a);
        psi.ArgumentList.Add(script);
        Process? proc;
        try
        {
            proc = Process.Start(psi);
        }
        catch (Exception e)
        {
            throw new JabrException($"could not run {script}: {e.Message}", inner: e);
        }
        if (proc == null)
            throw new JabrException($"could not run {script}");
        proc.StandardInput.Close();
        var output = proc.StandardOutput.ReadToEnd().Trim();
        proc.WaitForExit();
        var lines = output.Split('\n');
        var path = lines[^1].Trim();
        // Downloads are on (checked above), so any nonzero status, 3
        // included, is a failure.
        if (proc.ExitCode != 0 || path.Length == 0)
            throw new JabrException(
                "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use zig on PATH");
        // Run from native/, so a relative path would name another file.
        if (!System.IO.Path.IsPathFullyQualified(path) || !File.Exists(path))
            throw new JabrException($"fetch-zig printed {path}, which is not an absolute path to a file");
        return path;
    }

    // A bare command (`zig`) on PATH, as an absolute path, or null.
    // Process.Start would also look a bare name up in the application's and
    // the current directory (and, on Windows, the system directories), which
    // may hold a planted zig; relative PATH entries are skipped for the same
    // reason.
    private static string? OnPath(string command)
    {
        // On Windows name.exe, as a shell finds it (also for a name such as
        // zig-0.17, whose ".17" is no program extension); a name ending in a
        // program extension is also tried as given.
        var names = new List<string>();
        if (OperatingSystem.IsWindows())
        {
            var ext = System.IO.Path.GetExtension(command).ToLowerInvariant();
            if (ext != ".exe") names.Add(command + ".exe");
            if (ext is ".exe" or ".com" or ".bat" or ".cmd") names.Add(command);
        }
        else
        {
            names.Add(command);
        }
        var path = Environment.GetEnvironmentVariable("PATH") ?? "";
        foreach (var dir in path.Split(System.IO.Path.PathSeparator))
        {
            var d = OperatingSystem.IsWindows() ? dir.Trim().Replace("\"", "") : dir;
            if (d.Length == 0 || !System.IO.Path.IsPathFullyQualified(d))
                continue;
            foreach (var name in names)
            {
                var candidate = System.IO.Path.Combine(d, name);
                if (!File.Exists(candidate))
                    continue;
                // As the shell does, a file no one may execute is skipped.
                if (!OperatingSystem.IsWindows()
                    && (File.GetUnixFileMode(candidate)
                        & (UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute)) == 0)
                    continue;
                return candidate;
            }
        }
        return null;
    }

    private static string BuildNative(string nativeDir, string spec)
    {
        var zig = Environment.GetEnvironmentVariable("JABR_ZIG");
        var requested = !string.IsNullOrWhiteSpace(zig);
        // By default the pinned Zig release, so the build uses the Zig version
        // Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses zig on PATH.
        zig = requested
            ? zig!.Trim()
            : PinnedZig(nativeDir) ?? OnPath("zig") ?? throw new JabrException(
                "JABR_ZIG_DOWNLOAD=0 turns off downloading the pinned Zig, and no zig is on PATH; install Zig 0.17+ or set JABR_ZIG");
        // A bare JABR_ZIG name is looked up like the default zig (not in the
        // current directory).
        if (requested && zig.IndexOfAny(new[] { '/', '\\' }) < 0)
            zig = OnPath(zig) ?? throw new JabrException($"the requested Zig {zig} (JABR_ZIG) was not found on PATH")
            {
                RequestedZig = true,
            };
        // Zig runs inside native/, so a relative path (one with a separator)
        // is made absolute here first.
        if (requested && zig.IndexOfAny(new[] { '/', '\\' }) >= 0)
        {
            try
            {
                zig = System.IO.Path.GetFullPath(zig);
            }
            catch (Exception e)
            {
                throw new JabrException($"JABR_ZIG={zig} is not a valid path: {e.Message}", inner: e)
                {
                    RequestedZig = true,
                };
            }
            // As a shell does, C:\zig\zig-0.17 also means zig-0.17.exe
            // (CreateProcess appends .exe only without an extension).
            if (OperatingSystem.IsWindows() && !File.Exists(zig) && File.Exists(zig + ".exe"))
                zig += ".exe";
        }
        var psi = new ProcessStartInfo
        {
            FileName = zig,
            WorkingDirectory = nativeDir,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        psi.ArgumentList.Add("build");
        psi.ArgumentList.Add("lib");
        var buildStart = DateTime.UtcNow;
        psi.ArgumentList.Add("-Dtypes=" + spec);
        Process? proc;
        try
        {
            proc = Process.Start(psi);
        }
        catch (Exception e)
        {
            // Zig did not start at all (as opposed to a failed build).
            throw new JabrException($"could not run Zig ({zig}): {e.Message}", inner: e)
            {
                RequestedZig = requested,
            };
        }
        if (proc == null)
            throw new JabrException($"could not start Zig ({zig})") { RequestedZig = requested };
        // Drain both pipes concurrently: reading them one after the other
        // deadlocks once Zig fills the other pipe's buffer.
        var stderrTask = proc.StandardError.ReadToEndAsync();
        var stdout = proc.StandardOutput.ReadToEnd();
        var stderr = stderrTask.GetAwaiter().GetResult();
        proc.WaitForExit();
        if (proc.ExitCode != 0)
        {
            var detail = string.IsNullOrWhiteSpace(stderr) ? stdout : stderr;
            throw new JabrException(
                $"`zig build lib -Dtypes={spec}` failed in {nativeDir} (exit {proc.ExitCode}):\n{detail.Trim()}");
        }
        var lib = FindLib(BuiltLibDir(nativeDir));
        if (lib == null)
            throw new JabrException(
                $"`zig build lib -Dtypes={spec}` succeeded but did not produce libjabr in {BuiltLibDir(nativeDir)}");
        // Zig keeps a cached library's old mtime when sources were touched but
        // not changed; date the library to the build start (not now), so a source
        // saved during the build still looks newer and triggers the next rebuild.
        try { File.SetLastWriteTimeUtc(lib, buildStart); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
        return lib;
    }

    // Cross-process lock around checking and building the library, shared by
    // every Jabr binding: an exclusive lock on byte 0 of
    // <prefix>/.jabr-build.lock. On Unix it is a POSIX record lock (fcntl,
    // through lockf), as the other bindings take; FileStream.Lock is not used
    // there because it throws on macOS, and the flock FileStream takes on
    // open interacts with fcntl locks on macOS and NFS. On Windows it is
    // FileStream.Lock (LockFile). The OS drops the lock when the holder exits,
    // so there is no timeout; Dispose releases it. The file is never
    // truncated or deleted. Record locks belong to the process, not a thread:
    // EnsureLibrary only runs under Native's Gate lock, and a flock on
    // .jabr-build-threads.lock (held per open file) excludes copies of this
    // assembly in other AssemblyLoadContexts, which have their own Gate.
    private sealed class BuildLock : IDisposable
    {
        private const int F_LOCK = 1, F_TLOCK = 2; // the same on Linux and macOS
        private const int LOCK_EX = 2, LOCK_NB = 4; // the same on Linux and macOS
        private const int O_RDWR = 2, ENOENT = 2, EINTR = 4, EACCES = 13;
        private static bool LinuxKernel => OperatingSystem.IsLinux() || OperatingSystem.IsAndroid();
        private static int EAGAIN => LinuxKernel ? 11 : 35;
        // .NET's Process.Start closes no inherited descriptors, so without it
        // a process started meanwhile (Zig, or one the application starts on
        // another thread) would share the flock and hold it after we close.
        private static int O_CLOEXEC => LinuxKernel ? 0x80000 : OperatingSystem.IsFreeBSD() ? 0x100000 : 0x1000000;

        // open is variadic; without O_CREAT its mode argument is never read.
        [DllImport("libc", EntryPoint = "open", SetLastError = true)]
        private static extern int Open([MarshalAs(UnmanagedType.LPUTF8Str)] string path, int flags);

        [DllImport("libc", EntryPoint = "lockf", SetLastError = true)]
        private static extern int Lockf(int fd, int cmd, nint len);

        [DllImport("libc", EntryPoint = "flock", SetLastError = true)]
        private static extern int Flock(int fd, int op);

        [DllImport("libc", EntryPoint = "close")]
        private static extern int Close(int fd);

        private readonly FileStream? _stream; // Windows
        private int _fd = -1, _threadFd = -1; // Unix

        internal BuildLock(string prefix)
        {
            var path = Path.Combine(prefix, ".jabr-build.lock");
            try
            {
                Directory.CreateDirectory(prefix);
                if (OperatingSystem.IsWindows())
                {
                    _stream = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite,
                        FileShare.ReadWrite | FileShare.Delete);
                    var announced = false;
                    while (true)
                    {
                        // LockFile fails at once (ERROR_LOCK_VIOLATION) rather
                        // than waiting, so poll.
                        try { _stream.Lock(0, 1); break; }
                        catch (IOException e) when ((e.HResult & 0xFFFF) == 33)
                        {
                            if (!announced) Waiting(prefix);
                            announced = true;
                            Thread.Sleep(100);
                        }
                    }
                    return;
                }
                // The record lock below belongs to the whole process, so a copy
                // of this assembly in another AssemblyLoadContext would "hold"
                // it too, and the first to close its descriptor would release
                // it for the other. A flock on a separate file, held per open
                // file, excludes them first; the lock file itself is opened
                // only then. (A separate file: on macOS and the BSDs, flock and
                // record locks on one file conflict even within a process.)
                var threadPath = Path.Combine(prefix, ".jabr-build-threads.lock");
                _threadFd = OpenOrCreate(threadPath);
                var waited = false;
                if (Flock(_threadFd, LOCK_EX | LOCK_NB) != 0)
                {
                    var err = Marshal.GetLastPInvokeError();
                    if (err != EAGAIN && err != EINTR) throw Failure(threadPath, "lock", err);
                    Waiting(prefix);
                    waited = true;
                    while (Flock(_threadFd, LOCK_EX) != 0)
                    {
                        err = Marshal.GetLastPInvokeError();
                        if (err != EINTR) throw Failure(threadPath, "lock", err);
                    }
                }
                _fd = OpenOrCreate(path);
                // The file offset is 0, so lockf locks byte 0 alone.
                if (Lockf(_fd, F_TLOCK, 1) != 0)
                {
                    var err = Marshal.GetLastPInvokeError();
                    if (err != EACCES && err != EAGAIN && err != EINTR) throw Failure(path, "lock", err);
                    if (!waited) Waiting(prefix);
                    while (Lockf(_fd, F_LOCK, 1) != 0)
                    {
                        err = Marshal.GetLastPInvokeError();
                        if (err != EINTR) throw Failure(path, "lock", err);
                    }
                }
            }
            catch (Exception e)
            {
                Dispose();
                if (e is JabrException) throw;
                throw new JabrException($"could not lock the build lock {path}: {e.Message}", inner: e);
            }
        }

        // Opened without O_CREAT (see Open), so a missing file is created
        // first. Should the brief flock that FileStream takes meet another
        // process's lock on the file it just created, CreateNew fails and the
        // file, which then exists, is opened.
        private static int OpenOrCreate(string path)
        {
            int fd;
            while ((fd = Open(path, O_RDWR | O_CLOEXEC)) < 0)
            {
                var err = Marshal.GetLastPInvokeError();
                if (err != ENOENT) throw Failure(path, "open", err);
                try
                {
                    // Never readable by other users: a read-only descriptor
                    // is enough to hold a flock or an fcntl read lock, and so
                    // to stall every build here forever.
                    var options = new FileStreamOptions
                    {
                        Mode = FileMode.CreateNew,
                        Access = FileAccess.Write,
                        Share = FileShare.ReadWrite | FileShare.Delete,
                    };
                    if (!OperatingSystem.IsWindows()) // always true here; for the analyzer
                        options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite |
                            UnixFileMode.GroupRead | UnixFileMode.GroupWrite;
                    new FileStream(path, options).Dispose();
                }
                catch (IOException) when (File.Exists(path))
                {
                    // Another process created it; open it now.
                }
            }
            return fd;
        }

        private static void Waiting(string prefix) =>
            Console.Error.WriteLine($"jabr: waiting for another build in {prefix}");

        private static JabrException Failure(string path, string what, int errno) =>
            new($"could not {what} the build lock {path}: {Marshal.GetPInvokeErrorMessage(errno)}");

        // Closing the file releases the lock.
        public void Dispose()
        {
            _stream?.Dispose();
            if (_fd >= 0) Close(_fd);
            _fd = -1;
            if (_threadFd >= 0) Close(_threadFd);
            _threadFd = -1;
        }
    }

    internal static string EnsureLibrary()
    {
        var explicitLib = Environment.GetEnvironmentVariable("JABR_LIB");
        if (!string.IsNullOrWhiteSpace(explicitLib))
        {
            var p = Path.GetFullPath(explicitLib.Trim());
            if (Directory.Exists(p))
            {
                var found = FindLib(p);
                if (found != null) return found;
                throw new JabrException($"JABR_LIB={explicitLib} does not contain libjabr");
            }
            if (File.Exists(p)) return p;
            throw new JabrException($"JABR_LIB={explicitLib} does not exist");
        }
        var nativeDir = FindNativeDir();
        if (nativeDir == null)
            throw new JabrException(
                "could not locate Jabr's native/ directory; clone the Jabr repository, "
                + "build `zig build lib` in native/ and set JABR_LIB, or set JABR_NATIVE_DIR");
        var rawTypes = Environment.GetEnvironmentVariable("JABR_TYPES");
        var explicitTypes = !string.IsNullOrWhiteSpace(rawTypes);
        var spec = NormalizeTypes(rawTypes);
        // These bindings call only jabr_f64_*, so f64 is always built (as R adds f64 and c64).
        if (!spec.Split(',').Contains("f64")) spec += ",f64";
        // The types the existing library must export: the explicit request,
        // or f64 alone (another binding may have built it without f64).
        var required = explicitTypes ? spec : "f64";
        var need = explicitTypes ? $"JABR_TYPES={spec}" : "f64 (the only type the .NET bindings use)";
        var lib = FindLib(BuiltLibDir(nativeDir));
        var autoBuild = EnvFlag("JABR_AUTO_BUILD", true);
        var force = EnvFlag("JABR_REBUILD", false);
        var needsBuild = lib == null;
        if (autoBuild && !needsBuild)
            if (force || !Usable(nativeDir, lib!, required)) needsBuild = true;
        if (autoBuild && needsBuild)
        {
            // Held until the library is built and dated, so another process
            // never builds in between or loads a library from another build.
            using var buildLock = new BuildLock(Path.Combine(nativeDir, "zig-out"));
            // Checked again under the lock: another process may have just built
            // what is needed, and the types record may have changed.
            lib = FindLib(BuiltLibDir(nativeDir));
            if (lib != null && !force && Usable(nativeDir, lib, required)) return lib;
            // Keep every type the existing library exports, so a rebuild never
            // drops types another binding sharing native/ relies on.
            var built = lib == null ? null : BuiltTypes(nativeDir);
            try { return BuildNative(nativeDir, built == null ? spec : NormalizeTypes(built + "," + spec)); }
            catch (JabrException e) when (lib != null && !e.RequestedZig)
            {
                // A needed rebuild that fails is an error, never a reason to run
                // the existing, older library; JABR_AUTO_BUILD=0 uses it as is.
                throw new JabrException(
                    $"rebuilding {lib} failed (set JABR_AUTO_BUILD=0 to use the existing library as is): {e.Message}",
                    inner: e);
            }
        }
        if (lib != null)
        {
            // Also when automatic builds are off: a library lacking a required
            // type is reported at load time. A library with no types record
            // and no JABR_TYPES request is used as is (as in the C++, Go and
            // Rust loaders): binding its f64 functions fails loudly if absent.
            if ((explicitTypes || BuiltTypes(nativeDir) != null) && LacksTypes(nativeDir, required))
                throw new JabrException(
                    $"{lib} was not built for {need}; rebuild it with "
                    + $"`zig build lib -Dtypes={spec}` in native/ or enable JABR_AUTO_BUILD");
            return lib;
        }
        throw new JabrException(
            $"libjabr was not found in {BuiltLibDir(nativeDir)}; "
            + "build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD");
    }
}
