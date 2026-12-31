namespace Jabr;

/// <summary>Error raised by libjabr or the .NET wrapper.</summary>
public sealed class JabrException : Exception
{
    public int Status { get; }
    public long Info { get; }

    public JabrException(string message, int status = 4, long info = 0, Exception? inner = null)
        : base(message, inner)
    {
        Status = status;
        Info = info;
    }

    /// <summary>
    /// Set when an explicitly requested Zig (JABR_ZIG) could not be used. Such a
    /// failure is never downgraded to "using the existing library".
    /// </summary>
    internal bool RequestedZig { get; init; }

    public bool IsSingular => Status == 5;
    public bool IsNotPositiveDefinite => Status == 6;
    public bool IsNoConvergence => Status == 7;
}
