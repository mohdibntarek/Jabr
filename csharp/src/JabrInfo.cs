using System.Runtime.InteropServices;

namespace Jabr;

/// <summary>Library information for the Jabr .NET wrapper.</summary>
public static class JabrInfo
{
    public static void Load() { _ = Native.Version(); }
    public static string LibraryPath => Native.Path;
    public static int Version => Native.Version();

    public static bool HasType(string tag)
    {
        IntPtr p = Marshal.StringToCoTaskMemUTF8(tag);
        try { return Native.HasType(p) != 0; }
        finally { Marshal.FreeCoTaskMem(p); }
    }

    public static IReadOnlyList<string> AvailableTags() =>
        Loader.AllTags.Where(HasType).ToArray();

    public static nuint ScalarSize(string tag)
    {
        IntPtr p = Marshal.StringToCoTaskMemUTF8(tag);
        try
        {
            nuint n = Native.ScalarSize(p);
            if (n == 0) throw new JabrException($"unknown scalar type \"{tag}\"");
            return n;
        }
        finally { Marshal.FreeCoTaskMem(p); }
    }

    public static nuint ScalarAlign(string tag)
    {
        IntPtr p = Marshal.StringToCoTaskMemUTF8(tag);
        try
        {
            nuint n = Native.ScalarAlign(p);
            if (n == 0) throw new JabrException($"unknown scalar type \"{tag}\"");
            return n;
        }
        finally { Marshal.FreeCoTaskMem(p); }
    }
}
