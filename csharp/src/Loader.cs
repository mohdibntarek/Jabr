using System.Diagnostics;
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
        foreach (var part in raw.Split(','))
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
            _ => defaultValue,
        };
    }

    private static string[] LibNames()
    {
        if (OperatingSystem.IsWindows()) return new[] { "jabr.dll", "libjabr.dll" };
        if (OperatingSystem.IsMacOS()) return new[] { "libjabr.dylib", "libjabr.so" };
        return new[] { "libjabr.so" };
    }

    private static bool IsNativeDir(string dir)
    {
        return File.Exists(Path.Combine(dir, "build.zig"));
    }

    private static string? FindNativeDir()
    {
        var env = Environment.GetEnvironmentVariable("JABR_NATIVE_DIR");
        if (!string.IsNullOrWhiteSpace(env))
        {
            var p = Path.GetFullPath(env);
            if (IsNativeDir(p)) return p;
        }
        var candidates = new List<string>();
        foreach (var start in new[] { AppContext.BaseDirectory, Directory.GetCurrentDirectory() })
        {
            var dir = new DirectoryInfo(start);
            for (int i = 0; i < 10 && dir != null; ++i, dir = dir.Parent)
            {
                var native = Path.Combine(dir.FullName, "native");
                if (IsNativeDir(native)) { candidates.Add(native); break; }
                if (IsNativeDir(dir.FullName)) { candidates.Add(dir.FullName); break; }
            }
        }
        var cwd = Directory.GetCurrentDirectory();
        candidates.Add(Path.Combine(cwd, "native"));
        candidates.Add(Path.Combine(cwd, "..", "native"));
        candidates.Add(cwd);
        foreach (var c in candidates)
            if (IsNativeDir(c)) return Path.GetFullPath(c);
        return null;
    }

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

    private static bool Usable(string nativeDir, string lib, string spec, bool explicitTypes)
    {
        if (!File.Exists(lib)) return false;
        if (explicitTypes)
        {
            var marker = Path.Combine(Path.GetDirectoryName(lib)!, ".jabr-types");
            if (!File.Exists(marker)) return false;
            if (File.ReadAllText(marker).Trim() != spec) return false;
        }
        return File.GetLastWriteTimeUtc(lib) >= NewestSourceMtime(nativeDir);
    }

    private static string BuildNative(string nativeDir, string spec)
    {
        var zig = Environment.GetEnvironmentVariable("JABR_ZIG");
        if (string.IsNullOrWhiteSpace(zig)) zig = "zig";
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
        psi.ArgumentList.Add("-Dtypes=" + spec);
        Process? proc;
        try
        {
            proc = Process.Start(psi);
        }
        catch (Exception e)
        {
            throw new JabrException($"could not run Zig ({zig}): {e.Message}", inner: e);
        }
        if (proc == null) throw new JabrException($"could not start Zig ({zig})");
        var stdout = proc.StandardOutput.ReadToEnd();
        var stderr = proc.StandardError.ReadToEnd();
        proc.WaitForExit();
        if (proc.ExitCode != 0)
        {
            var detail = string.IsNullOrWhiteSpace(stderr) ? stdout : stderr;
            throw new JabrException(
                $"`zig build lib -Dtypes={spec}` failed in {nativeDir} (exit {proc.ExitCode}):\n{detail.Trim()}");
        }
        var lib = FindLib(Path.Combine(nativeDir, "zig-out", "lib"));
        if (lib == null)
            throw new JabrException(
                $"`zig build lib -Dtypes={spec}` succeeded but did not produce libjabr in {Path.Combine(nativeDir, "zig-out", "lib")}");
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(lib)!, ".jabr-types"), spec);
        return lib;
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
        var lib = FindLib(Path.Combine(nativeDir, "zig-out", "lib"));
        var autoBuild = EnvFlag("JABR_AUTO_BUILD", true);
        var force = EnvFlag("JABR_REBUILD", false);
        var needsBuild = lib == null;
        if (autoBuild && !needsBuild)
            if (force || !Usable(nativeDir, lib!, spec, explicitTypes)) needsBuild = true;
        if (autoBuild && needsBuild)
        {
            try { return BuildNative(nativeDir, spec); }
            catch (JabrException) when (lib != null) { return lib; }
        }
        if (lib != null) return lib;
        throw new JabrException(
            $"libjabr was not found in {Path.Combine(nativeDir, "zig-out", "lib")}; "
            + "build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD");
    }
}
