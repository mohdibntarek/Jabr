using System.Runtime.InteropServices;

namespace Jabr;

// Whether a native/ tree found from this assembly's compile-time source path
// ([CallerFilePath]) may be used. That path is the build machine's: a
// package built in C:\src\Jabr or under /tmp finds a native/ tree planted at
// the same path on every machine it runs on. As in the Java loader and
// native/tools/fetch-zig.sh, the tree, its parent and every directory above
// them must be owned by this user or root and not writable by other users or
// by a group other than this user's private one; above the parent, a sticky
// directory owned by root or this user (such as /tmp) is fine, and inside a
// user namespace so is the overflow user (nobody) that unmapped owners show
// as. On Windows, as in native/tools/fetch-zig.ps1, each must be owned, by
// SID, by this user, Administrators, SYSTEM or TrustedInstaller (above the
// parent also LOCAL or NETWORK SERVICE), and no allow entry in its DACL may
// give anyone else write, delete or ACL rights (above the parent, rename
// rights in entries that apply to it).
internal static class Trust
{
    // Returns the resolved tree, which callers use from then on: the path as
    // given may pass through links, in directories that are not checked,
    // which could be repointed after the check.
    internal static string RequireTrusted(string dir)
    {
        var real = dir;
        string? why;
        try
        {
            real = RealPath(dir, 0);
            why = OperatingSystem.IsWindows() ? UntrustedWindows(real) : UntrustedUnix(real);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            why = $"its owner and permissions could not be checked ({e.GetType().Name}: {e.Message})";
        }
        if (why != null)
            throw new JabrException(
                $"not using the native/ directory {real}: {why}, so someone else could replace libjabr or build.zig there; "
                + "set JABR_NATIVE_DIR to a Jabr native/ directory only you can write to, or JABR_LIB");
        return real;
    }

    // path with every symlink (and on Windows junction) resolved, component
    // by component, as the loader will traverse it.
    private static string RealPath(string path, int depth)
    {
        if (depth > 40) throw new IOException($"too many levels of symbolic links in {path}");
        var full = Path.GetFullPath(path);
        var root = Path.GetPathRoot(full)!;
        var current = root;
        foreach (var part in full.Substring(root.Length).Split(
                     new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar },
                     StringSplitOptions.RemoveEmptyEntries))
        {
            var next = Path.Combine(current, part);
            var target = new DirectoryInfo(next).LinkTarget;
            current = target == null
                ? next
                : RealPath(Path.IsPathFullyQualified(target) ? target : Path.Combine(current, target), depth + 1);
        }
        return current;
    }

    // The path, its parent, and the directories above them (ancestor: true).
    private static IEnumerable<(string Path, bool Ancestor)> Tree(string real)
    {
        var depth = 0;
        for (string? p = real; p != null; p = Path.GetDirectoryName(p), depth++)
            yield return (p, depth >= 2);
    }

    // ---- POSIX ----

    // The .NET runtime's own stat shim: libc's struct stat differs between
    // platforms (and glibc before 2.33 exports no stat), while the shim's
    // FileStatus has started with these four fields since .NET Core 2.0.
    [StructLayout(LayoutKind.Sequential)]
    private struct FileStatusPrefix
    {
        public int Flags;
        public int Mode;
        public uint Uid;
        public uint Gid;
    }

    [DllImport("libSystem.Native", EntryPoint = "SystemNative_Stat", SetLastError = true)]
    private static extern unsafe int SystemNativeStat([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte* output);

    [DllImport("libc", EntryPoint = "geteuid")]
    private static extern uint GetEUid();

    [DllImport("libc", EntryPoint = "getgrgid_r")]
    private static extern unsafe int GetGrGidR(uint gid, byte* group, byte* buf, nuint len, byte** result);

    private static unsafe FileStatusPrefix Stat(string path)
    {
        // Room for the whole FileStatus (about 120 bytes).
        var buf = stackalloc byte[512];
        if (SystemNativeStat(path, buf) != 0)
            throw new IOException($"cannot stat {path} (errno {Marshal.GetLastPInvokeError()})");
        return *(FileStatusPrefix*)buf;
    }

    private static string? UntrustedUnix(string real)
    {
        var me = GetEUid();
        var overflow = OverflowUid();
        foreach (var (p, ancestor) in Tree(real))
        {
            var st = Stat(p);
            var ownerOk = st.Uid == me || st.Uid == 0 || (ancestor && overflow >= 0 && st.Uid == overflow);
            if (!ownerOk) return $"{p} is owned by another user (uid {st.Uid})";
            if (ancestor && (st.Mode & 0x200) != 0) continue; // sticky (01000)
            if ((st.Mode & 0x2) != 0) return $"other users can write to {p}";
            // Group-writable is fine for this user's private group (named
            // after it), which a umask of 002 (the default for such groups
            // on Debian and Ubuntu) gives every checkout.
            if ((st.Mode & 0x10) != 0 && GroupName(st.Gid) != Environment.UserName)
                return $"its group can write to {p}";
        }
        return null;
    }

    // The overflow uid inside a user namespace (anything but the identity
    // map), or -1 outside one (and off Linux).
    private static long OverflowUid()
    {
        string[] map;
        try
        {
            map = File.ReadAllLines("/proc/self/uid_map");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return -1;
        }
        if (map.Length == 1
            && string.Join(" ", map[0].Split(' ', StringSplitOptions.RemoveEmptyEntries)) == "0 0 4294967295")
            return -1;
        try
        {
            if (long.TryParse(File.ReadAllText("/proc/sys/kernel/overflowuid").Trim(), out var uid) && uid >= 0)
                return uid;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        return 65534;
    }

    private static unsafe string? GroupName(uint gid)
    {
        // struct group starts with its char *gr_name on every POSIX libc.
        var group = stackalloc byte[128];
        for (var size = 16384; size <= 1 << 20; size *= 2)
        {
            var buf = new byte[size];
            fixed (byte* b = buf)
            {
                byte* result = null;
                var rc = GetGrGidR(gid, group, b, (nuint)size, &result);
                if (rc == 0)
                    return result == null ? null : Marshal.PtrToStringUTF8(*(IntPtr*)result);
                if (rc != 34 /* ERANGE on Linux and macOS */) return null;
            }
        }
        return null;
    }

    // ---- Windows ----

    // SYSTEM, Administrators and TrustedInstaller (their names are localized).
    private static readonly string[] TrustedSids =
    {
        "S-1-5-18", "S-1-5-32-544", "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
    };

    // Those, this user and, above the tree's parent, LOCAL SERVICE and
    // NETWORK SERVICE.
    private static bool TrustedSid(string sid, bool ancestor, string me) =>
        TrustedSids.Contains(sid) || (ancestor && sid is "S-1-5-19" or "S-1-5-20") || (sid.Length > 0 && sid == me);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern uint GetNamedSecurityInfoW(string name, int objectType, int securityInfo,
        out IntPtr owner, IntPtr group, out IntPtr dacl, IntPtr sacl, out IntPtr securityDescriptor);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool ConvertSidToStringSidW(IntPtr sid, out IntPtr text);

    [DllImport("advapi32.dll", SetLastError = true)]
    private static extern bool OpenProcessToken(IntPtr process, uint access, out IntPtr token);

    [DllImport("advapi32.dll", SetLastError = true)]
    private static extern bool GetTokenInformation(IntPtr token, int infoClass, IntPtr info, int length, out int returned);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();

    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(IntPtr handle);

    [DllImport("kernel32.dll")]
    private static extern IntPtr LocalFree(IntPtr memory);

    private const int SeFileObject = 1, OwnerSecurityInformation = 1, DaclSecurityInformation = 4, TokenUserClass = 1;
    // fetch-zig.ps1's $writeMask and $renameMask.
    private const uint WriteMask = 0x500D0156, RenameMask = 0x500D0040;
    private const uint TokenQuery = 8;

    private static string SidString(IntPtr sid)
    {
        if (!ConvertSidToStringSidW(sid, out var text))
            throw new IOException($"ConvertSidToStringSidW failed (error {Marshal.GetLastPInvokeError()})");
        try
        {
            return Marshal.PtrToStringUni(text)!;
        }
        finally
        {
            LocalFree(text);
        }
    }

    private static string CurrentUserSid()
    {
        if (!OpenProcessToken(GetCurrentProcess(), TokenQuery, out var token))
            throw new IOException($"OpenProcessToken failed (error {Marshal.GetLastPInvokeError()})");
        // TOKEN_USER (a SID pointer and attributes) and the SID it points into.
        var info = Marshal.AllocHGlobal(256);
        try
        {
            if (!GetTokenInformation(token, TokenUserClass, info, 256, out _))
                throw new IOException($"GetTokenInformation failed (error {Marshal.GetLastPInvokeError()})");
            return SidString(Marshal.ReadIntPtr(info));
        }
        finally
        {
            Marshal.FreeHGlobal(info);
            CloseHandle(token);
        }
    }

    private static string? UntrustedWindows(string real)
    {
        // A local drive only (C:\...): the owners and ACLs a share (or a
        // mapped network drive) reports are the server's, decided by whoever
        // answers for its name.
        var root = Path.GetPathRoot(real) ?? "";
        if (root.StartsWith(@"\\?\", StringComparison.Ordinal)) root = root.Substring(4);
        if (root.Length != 3 || root[1] != ':' || root[2] != '\\' || !char.IsAsciiLetter(root[0])
            || new DriveInfo(root).DriveType == DriveType.Network)
            return $"{real} is not on a local drive";
        var me = CurrentUserSid();
        foreach (var (p, ancestor) in Tree(real))
        {
            var rc = GetNamedSecurityInfoW(p, SeFileObject, OwnerSecurityInformation | DaclSecurityInformation,
                out var owner, IntPtr.Zero, out var dacl, IntPtr.Zero, out var sd);
            if (rc != 0) return $"the owner and permissions of {p} could not be read (error {rc})";
            string? why;
            try
            {
                why = UntrustedAcl(p, ancestor, me, owner, dacl);
            }
            finally
            {
                LocalFree(sd);
            }
            if (why != null) return why;
        }
        return null;
    }

    private static string? UntrustedAcl(string p, bool ancestor, string me, IntPtr owner, IntPtr dacl)
    {
        if (owner == IntPtr.Zero) return $"{p} has no owner";
        var sid = SidString(owner);
        if (!TrustedSid(sid, ancestor, me)) return $"{p} is owned by another account ({sid})";
        if (dacl == IntPtr.Zero) return $"{p} has no access control list, so everyone can write to it";
        // ACL: revision, padding, AclSize, AceCount, padding. Each ACE:
        // AceType, AceFlags, AceSize, Mask, SID.
        int size = (ushort)Marshal.ReadInt16(dacl, 2), count = (ushort)Marshal.ReadInt16(dacl, 4);
        var mask = ancestor ? RenameMask : WriteMask;
        var off = 8;
        for (var i = 0; i < count; i++)
        {
            if (off + 4 > size) throw new IOException($"the access control list of {p} is malformed");
            var type = Marshal.ReadByte(dacl, off);
            var flags = Marshal.ReadByte(dacl, off + 1);
            var aceSize = (ushort)Marshal.ReadInt16(dacl, off + 2);
            if (aceSize < 4 || off + aceSize > size) throw new IOException($"the access control list of {p} is malformed");
            var ace = off;
            off += aceSize;
            if (type is 0x1 or 0xA) continue; // ACCESS_DENIED(_CALLBACK)
            if (type is not (0x0 or 0x9)) // ACCESS_ALLOWED(_CALLBACK)
                return $"{p} has an access control entry of unsupported type {type}";
            // Inherit-only entries apply to what is inside, not to an ancestor.
            if (ancestor && (flags & 0x8) != 0) continue;
            if (aceSize < 16) throw new IOException($"the access control list of {p} is malformed");
            if (((uint)Marshal.ReadInt32(dacl, ace + 4) & mask) == 0) continue;
            var who = SidString(dacl + ace + 8);
            if (who != "S-1-3-0" && !TrustedSid(who, ancestor, me))
                return ancestor ? $"{who} can rename or replace {p}" : $"{who} can write to {p}";
        }
        return null;
    }
}
