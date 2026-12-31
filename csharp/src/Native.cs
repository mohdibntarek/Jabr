using System.Runtime.InteropServices;

namespace Jabr;

internal static unsafe class Native
{
    [StructLayout(LayoutKind.Sequential)]
    internal struct JabrMatrix
    {
        public IntPtr Data;
        public nuint Rows;
        public nuint Cols;
        public nuint Ld;
        public int Layout;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct JabrVector
    {
        public IntPtr Data;
        public nuint Len;
        public nint Inc;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int VersionFn();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int HasTypeFn(IntPtr name);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate IntPtr StatusStringFn(int status);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nuint ScalarSizeFn(IntPtr name);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int WorkspaceCreateFn(nuint maxThreads, out IntPtr ws);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void WorkspaceDestroyFn(IntPtr ws);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate nuint WorkspaceMaxFn(IntPtr ws);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int GemmFn(IntPtr ws, JabrMatrix* c, JabrMatrix* a, int opA,
        JabrMatrix* b, int opB, double* alpha, double* beta, nuint threads);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RankkFn(IntPtr ws, JabrMatrix* c, int upper, int herm,
        JabrMatrix* a, int opA, JabrMatrix* b, int opB, double* alpha, double* beta,
        nuint threads);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SymmFn(IntPtr ws, JabrMatrix* c, JabrMatrix* a, int upper,
        int herm, int conjA, JabrMatrix* b, int opB, double* alpha, double* beta,
        int sideLeft, nuint threads);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int TriMatrixFn(IntPtr ws, JabrMatrix* a, int upper, int opA,
        int unit, JabrMatrix* x, double* alpha, int sideLeft, nuint threads);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int GemmtFn(IntPtr ws, JabrMatrix* c, int upper, JabrMatrix* a,
        int opA, JabrMatrix* b, int opB, double* alpha, double* beta, nuint threads);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int DotFn(JabrVector* x, JabrVector* y, double* outValue);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RealOutFn(JabrVector* x, double* outValue);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int IamaxFn(JabrVector* x, nuint* outValue);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int AxpyFn(double* alpha, JabrVector* x, JabrVector* y);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int AxpbyFn(double* alpha, JabrVector* x, double* beta, JabrVector* y);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int ScalFn(double* alpha, JabrVector* x);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int VecPairFn(JabrVector* x, JabrVector* y);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RotFn(JabrVector* x, JabrVector* y, double* c, double* s);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int RotgFn(double* a, double* b, double* c, double* s);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int GemvFn(JabrMatrix* a, int opA, JabrVector* x, JabrVector* y,
        double* alpha, double* beta);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SymvFn(JabrMatrix* a, int upper, int herm, int conjA,
        JabrVector* x, JabrVector* y, double* alpha, double* beta);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int TriVecFn(JabrMatrix* a, int upper, int opA, int unit,
        JabrVector* x);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int GerFn(JabrMatrix* a, JabrVector* x, JabrVector* y,
        double* alpha, int conjY);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SyrFn(JabrMatrix* a, int upper, int herm, JabrVector* x,
        double* alpha);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int Syr2Fn(JabrMatrix* a, int upper, int herm, JabrVector* x,
        JabrVector* y, double* alpha);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int CholeskyFn(IntPtr ws, JabrMatrix* a, JabrMatrix* l, int upper,
        int herm, int check, nuint threads, nuint* info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int LuFn(IntPtr ws, JabrMatrix* a, JabrMatrix* output, nuint* piv,
        int check, nuint threads, nuint* info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int QrFn(IntPtr ws, JabrMatrix* a, JabrMatrix* output, double* tau,
        nuint* piv, int pivot, nuint threads, nuint* info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int LdltFn(IntPtr ws, JabrMatrix* a, JabrMatrix* l, JabrMatrix* d,
        nuint* perm, byte* block2, int upper, int herm, int check, nuint threads,
        nuint* info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int EigenSymFn(IntPtr ws, JabrMatrix* a, double* values, JabrMatrix* vectors,
        int upper, int herm, nuint threads, nuint* info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int EigenGeneralFn(IntPtr ws, JabrMatrix* a, double* values,
        JabrMatrix* vectors, nuint threads, nuint* info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SvdFn(IntPtr ws, JabrMatrix* a, JabrMatrix* u, double* s, JabrMatrix* vt,
        int full, nuint threads, nuint* info);

    internal static readonly string Path;
    private static readonly IntPtr Handle;

    internal static VersionFn Version = null!;
    internal static HasTypeFn HasType = null!;
    internal static StatusStringFn StatusString = null!;
    internal static ScalarSizeFn ScalarSize = null!;
    internal static ScalarSizeFn ScalarAlign = null!;
    internal static WorkspaceCreateFn WsCreate = null!;
    internal static WorkspaceDestroyFn WsDestroy = null!;
    internal static WorkspaceMaxFn WsMax = null!;
    internal static GemmFn Gemm = null!;
    internal static RankkFn Rankk = null!;
    internal static SymmFn Symm = null!;
    internal static TriMatrixFn Trmm = null!;
    internal static TriMatrixFn Trsm = null!;
    internal static GemmtFn Gemmt = null!;
    internal static DotFn Dotu = null!;
    internal static DotFn Dotc = null!;
    internal static RealOutFn Nrm2 = null!;
    internal static RealOutFn Asum = null!;
    internal static IamaxFn Iamax = null!;
    internal static AxpyFn Axpy = null!;
    internal static AxpbyFn Axpby = null!;
    internal static ScalFn Scal = null!;
    internal static VecPairFn Copy = null!;
    internal static VecPairFn Swap = null!;
    internal static RotFn Rot = null!;
    internal static RotgFn Rotg = null!;
    internal static GemvFn Gemv = null!;
    internal static SymvFn Symv = null!;
    internal static TriVecFn Trmv = null!;
    internal static TriVecFn Trsv = null!;
    internal static GerFn Ger = null!;
    internal static SyrFn Syr = null!;
    internal static Syr2Fn Syr2 = null!;
    internal static CholeskyFn Cholesky = null!;
    internal static LuFn Lu = null!;
    internal static QrFn Qr = null!;
    internal static LdltFn Ldlt = null!;
    internal static LdltFn LdltUnpivoted = null!;
    internal static EigenSymFn EigenSym = null!;
    internal static EigenGeneralFn EigenGeneral = null!;
    internal static SvdFn Svd = null!;

    static Native()
    {
        Path = Loader.EnsureLibrary();
        Handle = NativeLibrary.Load(Path);
        Version = Load<VersionFn>("jabr_version");
        if (Version() != 4)
            throw new JabrException($"{Path} has an incompatible ABI version (expected 4)");
        HasType = Load<HasTypeFn>("jabr_has_type");
        StatusString = Load<StatusStringFn>("jabr_status_string");
        ScalarSize = Load<ScalarSizeFn>("jabr_scalar_size");
        ScalarAlign = Load<ScalarSizeFn>("jabr_scalar_align");
        WsCreate = Load<WorkspaceCreateFn>("jabr_f64_workspace_create");
        WsDestroy = Load<WorkspaceDestroyFn>("jabr_f64_workspace_destroy");
        WsMax = Load<WorkspaceMaxFn>("jabr_f64_workspace_max_threads");
        Gemm = Load<GemmFn>("jabr_f64_gemm");
        Rankk = Load<RankkFn>("jabr_f64_rankk");
        Symm = Load<SymmFn>("jabr_f64_symm");
        Trmm = Load<TriMatrixFn>("jabr_f64_trmm");
        Trsm = Load<TriMatrixFn>("jabr_f64_trsm");
        Gemmt = Load<GemmtFn>("jabr_f64_gemmt");
        Dotu = Load<DotFn>("jabr_f64_dotu");
        Dotc = Load<DotFn>("jabr_f64_dotc");
        Nrm2 = Load<RealOutFn>("jabr_f64_nrm2");
        Asum = Load<RealOutFn>("jabr_f64_asum");
        Iamax = Load<IamaxFn>("jabr_f64_iamax");
        Axpy = Load<AxpyFn>("jabr_f64_axpy");
        Axpby = Load<AxpbyFn>("jabr_f64_axpby");
        Scal = Load<ScalFn>("jabr_f64_scal");
        Copy = Load<VecPairFn>("jabr_f64_copy");
        Swap = Load<VecPairFn>("jabr_f64_swap");
        Rot = Load<RotFn>("jabr_f64_rot");
        Rotg = Load<RotgFn>("jabr_f64_rotg");
        Gemv = Load<GemvFn>("jabr_f64_gemv");
        Symv = Load<SymvFn>("jabr_f64_symv");
        Trmv = Load<TriVecFn>("jabr_f64_trmv");
        Trsv = Load<TriVecFn>("jabr_f64_trsv");
        Ger = Load<GerFn>("jabr_f64_ger");
        Syr = Load<SyrFn>("jabr_f64_syr");
        Syr2 = Load<Syr2Fn>("jabr_f64_syr2");
        Cholesky = Load<CholeskyFn>("jabr_f64_cholesky_factor");
        Lu = Load<LuFn>("jabr_f64_lu_factor_0b");
        Qr = Load<QrFn>("jabr_f64_qr_factor_0b");
        Ldlt = Load<LdltFn>("jabr_f64_ldlt_factor_0b");
        LdltUnpivoted = Load<LdltFn>("jabr_f64_ldlt_unpivoted_factor_0b");
        EigenSym = Load<EigenSymFn>("jabr_f64_eigen_sym");
        EigenGeneral = Load<EigenGeneralFn>("jabr_f64_eigen_general");
        Svd = Load<SvdFn>("jabr_f64_svd_factor");
    }

    private static T Load<T>(string name) where T : Delegate
    {
        IntPtr symbol;
        if (!NativeLibrary.TryGetExport(Handle, name, out symbol))
            throw new JabrException($"symbol {name} is missing from {Path}");
        return (T)Marshal.GetDelegateForFunctionPointer(symbol, typeof(T));
    }

    internal static void CheckStatus(string op, int status, nuint info)
    {
        if (status != 0)
            // For JABR_NO_CONVERGENCE (7) info is not a pivot.
            throw new JabrException(
                $"jabr.{op}: status {status}" + (status == 7
                    ? (info != 0 ? $" (no convergence, info {info})" : " (no convergence)")
                    : (info != 0 ? $" at pivot {info}" : "")),
                status, (long)info);
    }

    internal static JabrMatrix MakeMatrix(double* data, int rows, int cols, int ld, int layout)
    {
        return new JabrMatrix
        {
            Data = (IntPtr)data,
            Rows = (nuint)rows,
            Cols = (nuint)cols,
            Ld = (nuint)ld,
            Layout = layout,
        };
    }

    internal static JabrVector MakeVector(double* data, int len)
    {
        return new JabrVector { Data = (IntPtr)data, Len = (nuint)len, Inc = 1 };
    }
}
