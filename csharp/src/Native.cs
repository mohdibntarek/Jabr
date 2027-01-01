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

    [StructLayout(LayoutKind.Sequential)]
    internal struct JabrSparseCsc
    {
        public IntPtr Data;
        public IntPtr ColPtr;
        public IntPtr RowVal;
        public nuint Rows;
        public nuint Cols;
        public nuint Nnz;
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
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SparseFactorFn(JabrSparseCsc* a, out IntPtr factor, out nuint info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SparseCholeskyFactorFn(JabrSparseCsc* a, int check,
        out IntPtr factor, out nuint info);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int SparseSolveFn(IntPtr factor, double* b, double* x);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void SparseFreeFn(IntPtr factor);

    /// <summary>
    /// The loaded library and its function delegates, loaded lazily by
    /// <see cref="Lib"/>: a failure is a <see cref="JabrException"/> and the
    /// next use tries again (e.g. after a rebuild). A static constructor would
    /// instead fail every later use with TypeInitializationException.
    /// </summary>
    private sealed class Library
    {
        internal readonly string Path;
        private readonly IntPtr Handle;
        internal readonly VersionFn Version;
        internal readonly HasTypeFn HasType;
        internal readonly StatusStringFn StatusString;
        internal readonly ScalarSizeFn ScalarSize;
        internal readonly ScalarSizeFn ScalarAlign;
        internal readonly WorkspaceCreateFn WsCreate;
        internal readonly WorkspaceDestroyFn WsDestroy;
        internal readonly WorkspaceMaxFn WsMax;
        internal readonly GemmFn Gemm;
        internal readonly RankkFn Rankk;
        internal readonly SymmFn Symm;
        internal readonly TriMatrixFn Trmm;
        internal readonly TriMatrixFn Trsm;
        internal readonly GemmtFn Gemmt;
        internal readonly DotFn Dotu;
        internal readonly DotFn Dotc;
        internal readonly RealOutFn Nrm2;
        internal readonly RealOutFn Asum;
        internal readonly IamaxFn Iamax;
        internal readonly AxpyFn Axpy;
        internal readonly AxpbyFn Axpby;
        internal readonly ScalFn Scal;
        internal readonly VecPairFn Copy;
        internal readonly VecPairFn Swap;
        internal readonly RotFn Rot;
        internal readonly RotgFn Rotg;
        internal readonly GemvFn Gemv;
        internal readonly SymvFn Symv;
        internal readonly TriVecFn Trmv;
        internal readonly TriVecFn Trsv;
        internal readonly GerFn Ger;
        internal readonly SyrFn Syr;
        internal readonly Syr2Fn Syr2;
        internal readonly CholeskyFn Cholesky;
        internal readonly LuFn Lu;
        internal readonly QrFn Qr;
        internal readonly LdltFn Ldlt;
        internal readonly LdltFn LdltUnpivoted;
        internal readonly EigenSymFn EigenSym;
        internal readonly EigenGeneralFn EigenGeneral;
        internal readonly SvdFn Svd;
        internal readonly SparseCholeskyFactorFn SparseCholesky;
        internal readonly SparseFactorFn SparseLdlt;
        internal readonly SparseFactorFn SparseLu;
        internal readonly SparseFactorFn SparseQr;
        internal readonly SparseSolveFn SparseSolve;
        internal readonly SparseFreeFn SparseFree;

        internal Library()
        {
            try
            {
                Path = Loader.EnsureLibrary();
            }
            catch (Exception e) when (e is not JabrException)
            {
                throw new JabrException($"could not find or build libjabr: {e.Message}", inner: e);
            }
            try
            {
                Handle = NativeLibrary.Load(Path);
            }
            catch (Exception e)
            {
                // A missing file, the wrong architecture or a damaged library.
                throw new JabrException($"could not load libjabr from {Path}: {e.Message}", inner: e);
            }
            try
            {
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
                SparseCholesky = Load<SparseCholeskyFactorFn>("jabr_f64_sparse_cholesky_factor");
                SparseLdlt = Load<SparseFactorFn>("jabr_f64_sparse_ldlt_factor");
                SparseLu = Load<SparseFactorFn>("jabr_f64_sparse_lu_factor");
                SparseQr = Load<SparseFactorFn>("jabr_f64_sparse_qr_factor");
                SparseSolve = Load<SparseSolveFn>("jabr_f64_sparse_factor_solve");
                SparseFree = Load<SparseFreeFn>("jabr_f64_sparse_factor_free");
            }
            catch (Exception e)
            {
                // Unload a library that fails the checks (wrong ABI, missing
                // symbols), so a later attempt can load a rebuilt one.
                NativeLibrary.Free(Handle);
                if (e is JabrException) throw;
                throw new JabrException($"could not load libjabr from {Path}: {e.Message}", inner: e);
            }
        }

        private T Load<T>(string name) where T : Delegate
        {
            IntPtr symbol;
            if (!NativeLibrary.TryGetExport(Handle, name, out symbol))
                throw new JabrException($"symbol {name} is missing from {Path}");
            return (T)Marshal.GetDelegateForFunctionPointer(symbol, typeof(T));
        }
    }

    private static Library? _library;
    private static readonly object Gate = new();

    /// <summary>The loaded library, loading it on first use (retried after a failure).</summary>
    private static Library Lib()
    {
        var lib = Volatile.Read(ref _library);
        if (lib != null) return lib;
        lock (Gate)
        {
            if (_library == null) Volatile.Write(ref _library, new Library());
            return _library!;
        }
    }

    internal static string Path => Lib().Path;
    internal static VersionFn Version => Lib().Version;
    internal static HasTypeFn HasType => Lib().HasType;
    internal static StatusStringFn StatusString => Lib().StatusString;
    internal static ScalarSizeFn ScalarSize => Lib().ScalarSize;
    internal static ScalarSizeFn ScalarAlign => Lib().ScalarAlign;
    internal static WorkspaceCreateFn WsCreate => Lib().WsCreate;
    internal static WorkspaceDestroyFn WsDestroy => Lib().WsDestroy;
    internal static WorkspaceMaxFn WsMax => Lib().WsMax;
    internal static GemmFn Gemm => Lib().Gemm;
    internal static RankkFn Rankk => Lib().Rankk;
    internal static SymmFn Symm => Lib().Symm;
    internal static TriMatrixFn Trmm => Lib().Trmm;
    internal static TriMatrixFn Trsm => Lib().Trsm;
    internal static GemmtFn Gemmt => Lib().Gemmt;
    internal static DotFn Dotu => Lib().Dotu;
    internal static DotFn Dotc => Lib().Dotc;
    internal static RealOutFn Nrm2 => Lib().Nrm2;
    internal static RealOutFn Asum => Lib().Asum;
    internal static IamaxFn Iamax => Lib().Iamax;
    internal static AxpyFn Axpy => Lib().Axpy;
    internal static AxpbyFn Axpby => Lib().Axpby;
    internal static ScalFn Scal => Lib().Scal;
    internal static VecPairFn Copy => Lib().Copy;
    internal static VecPairFn Swap => Lib().Swap;
    internal static RotFn Rot => Lib().Rot;
    internal static RotgFn Rotg => Lib().Rotg;
    internal static GemvFn Gemv => Lib().Gemv;
    internal static SymvFn Symv => Lib().Symv;
    internal static TriVecFn Trmv => Lib().Trmv;
    internal static TriVecFn Trsv => Lib().Trsv;
    internal static GerFn Ger => Lib().Ger;
    internal static SyrFn Syr => Lib().Syr;
    internal static Syr2Fn Syr2 => Lib().Syr2;
    internal static CholeskyFn Cholesky => Lib().Cholesky;
    internal static LuFn Lu => Lib().Lu;
    internal static QrFn Qr => Lib().Qr;
    internal static LdltFn Ldlt => Lib().Ldlt;
    internal static LdltFn LdltUnpivoted => Lib().LdltUnpivoted;
    internal static EigenSymFn EigenSym => Lib().EigenSym;
    internal static EigenGeneralFn EigenGeneral => Lib().EigenGeneral;
    internal static SvdFn Svd => Lib().Svd;
    internal static SparseCholeskyFactorFn SparseCholesky => Lib().SparseCholesky;
    internal static SparseFactorFn SparseLdlt => Lib().SparseLdlt;
    internal static SparseFactorFn SparseLu => Lib().SparseLu;
    internal static SparseFactorFn SparseQr => Lib().SparseQr;
    internal static SparseSolveFn SparseSolve => Lib().SparseSolve;
    internal static SparseFreeFn SparseFree => Lib().SparseFree;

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
