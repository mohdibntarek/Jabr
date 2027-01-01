/** High-level Julia-like interface to Jabr (matrices, operations, BLAS, factorizations). */
import { ABI, type Runtime } from "./abi.js";
import { type Complex, type Dtype, type RealTypedArray, type ScalarValue } from "./types.js";
import { type JabrOwner, type MatrixLike, type MatrixOptions, ColMajorMatrix, JabrMatrix, JabrVector, RowMajorMatrix } from "./matrix.js";
import { type BLAS } from "./blas.js";
import { type NumpyAPI } from "./numpy.js";
import { PackedSymmetric, PackedHermitian, PackedTriangular } from "./packed.js";
import { SparseMatrixCSC, SparseFactorization, SparseCholeskyFactor, SparseLDLTFactor, SparseLUFactor, SparseQRFactor, type SparseFactorOptions, type SparseMatrixOptions } from "./sparse.js";
export interface LoadOptions {
    /** Load the WASI module for frontend/any-JS use, or the native C ABI for backend use. */
    target?: "frontend" | "backend" | "auto";
    /** Alias for `target`. */
    mode?: "frontend" | "backend" | "auto";
    /** Backend shared library path (`libjabr.so`, `.dylib`, `.dll`); defaults to JABR_LIB or auto-discovery. */
    library?: string;
    /** Frontend WASM bytes/URL/Response/module; defaults to the bundled `jabr.wasm`. */
    wasm?: Uint8Array | ArrayBuffer | WebAssembly.Module | Response | URL | string;
    /** Also accept a pre-instantiated WebAssembly instance (frontend only). */
    instance?: WebAssembly.Instance;
    /** Default thread count used by BLAS-3 calls (default 1). */
    threads?: number;
    /** Maximum cached workspace threads (grows automatically when `threads` rises). */
    maxThreads?: number;
    /** Build libjabr with Zig automatically in backend mode if it is missing (default true). */
    autoBuild?: boolean;
    /**
     * Zig executable for automatic native builds (default JABR_ZIG, else the
     * pinned Zig release, downloaded once; `zig` on PATH with JABR_ZIG_DOWNLOAD=0).
     */
    zig?: string;
    /** Comma-separated scalar type list passed to `zig build` (default `all`). */
    types?: string;
    /** Koffi-compatible FFI override (reserved for custom backends). */
    ffi?: unknown;
}
export interface OperationOptions {
    threads?: number;
    ws?: Workspace;
    check?: boolean;
    upper?: boolean;
    uplo?: "U" | "L" | string | boolean;
    pivot?: boolean;
    full?: boolean;
    herm?: boolean;
    /** eigen/eigvals: `true` for the Hermitian solver, `false` for the general one. */
    hermitian?: boolean;
}
export interface WorkspaceLike {
    dtype: Dtype;
    maxThreads: number;
    readonly closed: boolean;
    _handle(): any;
}
export declare class Workspace implements WorkspaceLike {
    readonly dtype: Dtype;
    readonly maxThreads: number;
    private handle;
    private _closed;
    private owner;
    constructor(owner: Jabr, dtype: Dtype, maxThreads?: number);
    get closed(): boolean;
    _handle(): any;
    close(): void;
    dispose(): void;
}
export declare abstract class DenseFactorization {
    readonly dtype: Dtype;
    readonly info: number;
    protected owner: Jabr;
    protected threads: number;
    constructor(owner: Jabr, dtype: Dtype, info: number, threads: number);
    abstract get rows(): number;
    abstract get cols(): number;
    abstract get uplo(): "U" | "L" | undefined;
    get issuccess(): boolean;
    abstract reconstruct(): JabrMatrix;
    abstract solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    abstract det(): number | Complex;
    abstract logabsdet(): [number, number | Complex];
    ldiv(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    ldivInto(rhs: MatrixLike | JabrVector, opts?: OperationOptions): any;
    solveInto(rhs: MatrixLike | JabrVector, opts?: OperationOptions): any;
}
export declare class CholeskyFactor extends DenseFactorization {
    private _data;
    private _uplo;
    private _n;
    constructor(owner: Jabr, data: JabrMatrix, uplo: "U" | "L", info: number, threads: number);
    get rows(): number;
    get cols(): number;
    get uplo(): "U" | "L";
    get factors(): JabrMatrix;
    get L(): MatrixLike;
    get U(): MatrixLike;
    reconstruct(): JabrMatrix;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    det(): number | Complex;
    logabsdet(): [number, number | Complex];
    logdet(): number;
}
export declare class LDLTFactor extends DenseFactorization {
    private _Lmat;
    private _Ddiag;
    private _Dsub;
    private _p;
    private _block2;
    private _uplo;
    private _herm;
    private _n;
    constructor(owner: Jabr, Lmat: JabrMatrix, Ddiag: ScalarValue[], Dsub: ScalarValue[], p: number[], block2: boolean[], uplo: "U" | "L", herm: boolean, info: number, threads: number);
    get rows(): number;
    get cols(): number;
    get uplo(): "U" | "L";
    get herm(): boolean;
    get p(): number[];
    get perm(): number[];
    get block2(): boolean[];
    get Lmat(): JabrMatrix;
    get L(): MatrixLike;
    get D(): JabrMatrix;
    get Dmat(): JabrMatrix;
    reconstruct(): JabrMatrix;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    det(): number | Complex;
    logabsdet(): [number, number | Complex];
    private detParts;
}
export declare class LUFactor extends DenseFactorization {
    private _data;
    private _p;
    private _ipiv;
    private _m;
    private _n;
    constructor(owner: Jabr, data: JabrMatrix, p: number[], ipiv: number[], info: number, threads: number);
    get rows(): number;
    get cols(): number;
    get uplo(): undefined;
    get p(): number[];
    get ipiv(): number[];
    get factors(): JabrMatrix;
    get L(): MatrixLike;
    get U(): MatrixLike;
    reconstruct(): JabrMatrix;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    det(): number | Complex;
    logabsdet(): [number, number | Complex];
}
export declare class QRFactor extends DenseFactorization {
    private _data;
    private _tauArr;
    private _p;
    private _m;
    private _n;
    private _full;
    private _pivoted;
    constructor(owner: Jabr, data: JabrMatrix, tau: RealTypedArray, p: number[], full: boolean, pivoted: boolean, info: number, threads: number);
    get rows(): number;
    get cols(): number;
    get uplo(): undefined;
    get full(): boolean;
    get pivoted(): boolean;
    get p(): number[];
    get perm(): number[];
    get tau(): Array<number | Complex>;
    get factors(): JabrMatrix;
    private tauAt;
    private qMatrix;
    private rMatrix;
    get Q(): JabrMatrix;
    get R(): JabrMatrix;
    reconstruct(): JabrMatrix;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    det(): number | Complex;
    logabsdet(): [number, number | Complex];
}
export declare class LQFactor extends DenseFactorization {
    private _qr;
    private _m;
    private _n;
    constructor(owner: Jabr, qr: QRFactor, m: number, n: number);
    get rows(): number;
    get cols(): number;
    get uplo(): undefined;
    get qr(): QRFactor;
    get p(): number[];
    get perm(): number[];
    get tau(): Array<number | Complex>;
    get factors(): JabrMatrix;
    get L(): JabrMatrix;
    get Q(): JabrMatrix;
    reconstruct(): JabrMatrix;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<any>, opts?: OperationOptions): any;
    private mulSquare;
    det(): number | Complex;
    logabsdet(): [number, number | Complex];
}
/**
 * Eigendecomposition `A * vectors = vectors * diag(values)`. Hermitian
 * factors have real ascending `values` and orthonormal `vectors`; general
 * factors have complex eigenpairs.
 */
export declare class EigenFactor {
    readonly dtype: Dtype;
    readonly info: number;
    readonly hermitian: boolean;
    private owner;
    private _values;
    private _vectors;
    private _n;
    constructor(owner: Jabr, dtype: Dtype, values: RealTypedArray, vectors: JabrMatrix | null, hermitian: boolean, n: number, info: number);
    get rows(): number;
    get cols(): number;
    get issuccess(): boolean;
    /** Eigenvalues: real numbers (Hermitian) or `Complex` values (general). */
    get values(): Array<number | Complex>;
    /** Eigenvectors as columns (complex for the general solver). */
    get vectors(): JabrMatrix;
    /** `[values, vectors]`, for destructuring. */
    [Symbol.iterator](): Iterator<any>;
    /** Rebuild `A` (`V diag(values) V^H`, or `V diag(values) V^-1` for general factors). */
    reconstruct(): JabrMatrix;
}
/**
 * Singular value decomposition `A = U * diag(S) * Vt` with `S` descending.
 * Thin by default (`U` is m x k, `Vt` is k x n, k = min(m, n)); `full: true`
 * gives square orthogonal/unitary factors.
 */
export declare class SVDFactor {
    readonly dtype: Dtype;
    readonly info: number;
    readonly full: boolean;
    private owner;
    private _U;
    private _S;
    private _Vt;
    private _m;
    private _n;
    constructor(owner: Jabr, dtype: Dtype, U: JabrMatrix | null, S: RealTypedArray, Vt: JabrMatrix | null, full: boolean, m: number, n: number, info: number);
    get rows(): number;
    get cols(): number;
    get issuccess(): boolean;
    private need;
    /** Left singular vectors. */
    get U(): JabrMatrix;
    /** Singular values, descending. */
    get S(): number[];
    /** Adjoint of the right singular vectors. */
    get Vt(): JabrMatrix;
    /** Right singular vectors (`Vt` adjoint). */
    get V(): JabrMatrix;
    /** `[U, S, Vt]`, for destructuring. */
    [Symbol.iterator](): Iterator<any>;
    /** Rebuild `A = U[:, 1:k] * diag(S) * Vt[1:k, :]`. */
    reconstruct(): JabrMatrix;
}
export declare class Jabr implements JabrOwner {
    readonly _abi: ABI;
    readonly target: "frontend" | "backend";
    readonly libraryPath?: string;
    readonly BLAS: BLAS;
    readonly numpy: NumpyAPI;
    readonly np: NumpyAPI;
    readonly LinearAlgebra: Record<string, any>;
    readonly Workspace: new (dtype: Dtype, maxThreads?: number) => Workspace;
    private _defaultThreads;
    private _workspaces;
    private _sparseFactors;
    private _closed;
    constructor(runtime: Runtime, options?: LoadOptions);
    private _makeLinearAlgebra;
    private _bindMethods;
    get version(): number;
    /** True when this instance runs the standalone WASI WebAssembly module. */
    get isWasi(): boolean;
    /** True when this instance runs the native libjabr C ABI (regular host build). */
    get isNative(): boolean;
    get hasTypes(): string[];
    hasType(tag: string): boolean;
    get_num_threads(): number;
    set_num_threads(n: number): void;
    _resolveThreads(threads?: number): number;
    _workspaceHandle(tag: Dtype, threads: number, ws?: WorkspaceLike | Workspace | any): any;
    _requireType(tag: Dtype): void;
    _registerSparseFactor(factor: SparseFactorization): void;
    _unregisterSparseFactor(factor: SparseFactorization): void;
    rowMajor(...args: any[]): RowMajorMatrix;
    colMajor(...args: any[]): ColMajorMatrix;
    private _createDense;
    matrix(source?: any, options?: MatrixOptions): JabrMatrix;
    zeros(rows: number, cols: number, options?: MatrixOptions): JabrMatrix;
    ones(rows: number, cols: number, options?: MatrixOptions): JabrMatrix;
    eye(n: number, options?: MatrixOptions): JabrMatrix;
    identity(n: number, options?: MatrixOptions): JabrMatrix;
    vector(values: ArrayLike<any> | number, options?: any): JabrVector;
    transpose(A: MatrixLike): MatrixLike;
    adjoint(A: MatrixLike): MatrixLike;
    conj(A: MatrixLike): MatrixLike;
    lower(A: MatrixLike): MatrixLike;
    upper(A: MatrixLike): MatrixLike;
    unitlower(A: MatrixLike): MatrixLike;
    unitupper(A: MatrixLike): MatrixLike;
    symmetric(A: MatrixLike, uplo?: "U" | "L" | boolean): MatrixLike;
    hermitian(A: MatrixLike, uplo?: "U" | "L" | boolean): MatrixLike;
    array(source: any, options?: any): any;
    asarray(source: any, options?: any): any;
    matmul(a: any, b: any, outOrOpts?: any): any;
    vdot(a: any, b: any, out?: any): any;
    outer(a: any, b: any, out?: any): any;
    slogdet(a: any, opts?: any): [any, number];
    solve_triangular(a: any, b: any, opts?: any): any;
    /** Conjugating inner product (Julia `LinearAlgebra.dot`). */
    dot(a: any, b: any): number | Complex;
    norm(x: any, ordOrOpts?: any, axis?: number | null, keepdims?: boolean): any;
    normalize(x: any, ord?: any): any;
    inv(A: MatrixLike | any, opts?: OperationOptions): MatrixLike;
    tr(A: MatrixLike, k?: number): number | Complex;
    diag(a: any, k?: number): any;
    diagm(v: any, k?: number): JabrMatrix;
    triu(A: any, k?: number): JabrMatrix;
    tril(A: any, k?: number): JabrMatrix;
    private _scalarEq;
    issymmetric(A: any): boolean;
    ishermitian(A: any): boolean;
    istriu(A: any, k?: number): boolean;
    istril(A: any, k?: number): boolean;
    isdiag(A: any): boolean;
    isposdef(A: any, opts?: OperationOptions): boolean;
    /**
     * Explicitly canonicalize CSC arrays (`rows, cols, colptr, rowval, values[,
     * options]`): sorts each column's rows and sums duplicates into a new matrix.
     */
    canonicalizeCSC(rows: number, cols: number, colptr: ArrayLike<number>, rowval: ArrayLike<number>, values: any, options?: SparseMatrixOptions): SparseMatrixCSC;
    /**
     * Build a canonical 0-based CSC sparse matrix from explicit CSC arrays
     * (`jabr.sparse(rows, cols, colptr, rowval, values[, options])` or the
     * Julia-style `(colptr, rowval, values, rows, cols[, options])`), an object
     * `{ rows, cols, colptr, rowval, values }`, a dense matrix, or a nested array.
     */
    sparse(...args: any[]): SparseMatrixCSC;
    sparseMatrix(...args: any[]): SparseMatrixCSC;
    packedSymmetric(source: any, options?: any): PackedSymmetric;
    packedHermitian(source: any, options?: any): PackedHermitian;
    packedTriangular(source: any, options?: any): PackedTriangular;
    _looksLikeVector(x: unknown): boolean;
    _toVector(x: any, dtype?: Dtype): JabrVector;
    _toMatrix(x: any, dtype?: Dtype): JabrMatrix;
    private _resolve;
    private _coerceResolved;
    private _resultLayout;
    mul(A: any, B: any, opts?: {
        alpha?: ScalarValue;
        beta?: ScalarValue;
        threads?: number;
        ws?: Workspace;
    }): any;
    private _mulMatrixVector;
    mulInto(C: MatrixLike, A: any, B: any, alpha?: ScalarValue, beta?: ScalarValue, opts?: OperationOptions): MatrixLike;
    private _triInplace;
    lmul(A: MatrixLike, B: MatrixLike, opts?: OperationOptions): MatrixLike;
    lmulInto(A: MatrixLike, B: MatrixLike, opts?: OperationOptions): MatrixLike;
    rmul(B: MatrixLike, A: MatrixLike, opts?: OperationOptions): MatrixLike;
    rmulInto(B: MatrixLike, A: MatrixLike, opts?: OperationOptions): MatrixLike;
    ldiv(A: MatrixLike, B: any, opts?: OperationOptions): any;
    ldivInto(A: MatrixLike, B: any, opts?: OperationOptions): any;
    solve(A: MatrixLike, B: any, opts?: OperationOptions): any;
    solveInto(A: MatrixLike, B: any, opts?: OperationOptions): any;
    rdiv(B: any, A: MatrixLike, opts?: OperationOptions): any;
    rdivInto(B: any, A: MatrixLike, opts?: OperationOptions): any;
    private _convertScalar;
    private _parseTrans;
    private _parseUploDefault;
    private _alphaBeta;
    gemm(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    gemmInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    gemmt(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    gemmtInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    syrk(A: MatrixLike, opts?: any): MatrixLike;
    syrkInto(C: MatrixLike, A: MatrixLike, opts?: any): MatrixLike;
    syr2k(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    syr2kInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    herk(A: MatrixLike, opts?: any): MatrixLike;
    herkInto(C: MatrixLike, A: MatrixLike, opts?: any): MatrixLike;
    her2k(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    her2kInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    /** Order of a rank-k result: rows of op(A) for the `trans` option. */
    private _rankkOrder;
    private _rankkInto;
    symm(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    /** The zeroed destination of `symm`/`hemm`: A*op(B) (side L) or op(B)*A (side R). */
    private _symmOutput;
    symmInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    hemm(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    hemmInto(C: MatrixLike, A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    private _symmInto;
    trmm(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    trmmInto(A: MatrixLike, X: MatrixLike, opts?: any): MatrixLike;
    trsm(A: MatrixLike, B: MatrixLike, opts?: any): MatrixLike;
    trsmInto(A: MatrixLike, X: MatrixLike, opts?: any): MatrixLike;
    private _triInto;
    rankUpdate(P: any, x: any, y?: any, alphaOrOpts?: any): any;
    private _outputRef;
    /** Sparse Cholesky `A = L L^H` of a square SPD sparse matrix. */
    sparseCholesky(A: any, opts?: SparseFactorOptions): SparseCholeskyFactor;
    /** Sparse `L D L^T` factorization of a square symmetric sparse matrix. */
    sparseLdlt(A: any, opts?: SparseFactorOptions): SparseLDLTFactor;
    sparseLDLT(A: any, opts?: SparseFactorOptions): SparseLDLTFactor;
    /** Sparse partial-pivoting LU factorization of a square sparse matrix. */
    sparseLU(A: any, opts?: SparseFactorOptions): SparseLUFactor;
    sparseLu(A: any, opts?: SparseFactorOptions): SparseLUFactor;
    /** Sparse Householder QR factorization (`rows >= cols`; least-squares solves). */
    sparseQR(A: any, opts?: SparseFactorOptions): SparseQRFactor;
    sparseQr(A: any, opts?: SparseFactorOptions): SparseQRFactor;
    cholesky(A: MatrixLike, opts?: OperationOptions): CholeskyFactor;
    ldlt(A: MatrixLike, opts?: OperationOptions): LDLTFactor;
    bunchkaufman(A: MatrixLike, opts?: OperationOptions): LDLTFactor;
    private _ldlt;
    lu(A: MatrixLike, opts?: OperationOptions): LUFactor;
    qr(A: MatrixLike, opts?: OperationOptions): QRFactor;
    lq(A: MatrixLike, opts?: OperationOptions): LQFactor;
    /**
     * Eigendecomposition. Symmetric/Hermitian views (`symmetric`/`hermitian`,
     * packed ones) or `hermitian: true` use the Hermitian solver (real ascending
     * values, orthonormal vectors); other matrices use the general solver.
     */
    eigen(A: MatrixLike, opts?: OperationOptions): EigenFactor;
    /** Eigenvalues only (same solver choice as `eigen`). */
    eigvals(A: MatrixLike, opts?: OperationOptions): Array<number | Complex>;
    private _eigen;
    /** Singular value decomposition (thin by default, `full: true` for square factors). */
    svd(A: MatrixLike, opts?: OperationOptions): SVDFactor;
    /** Singular values only, descending. */
    svdvals(A: MatrixLike, opts?: OperationOptions): number[];
    private _svd;
    factorize(A: MatrixLike, opts?: OperationOptions): LUFactor;
    det(x: DenseFactorization | MatrixLike | any, opts?: OperationOptions): number | Complex;
    logabsdet(x: DenseFactorization | MatrixLike | any, opts?: OperationOptions): [number, number | Complex];
    logdet(x: CholeskyFactor | DenseFactorization | MatrixLike | any, opts?: OperationOptions): number | Complex;
    issuccess(F: DenseFactorization): boolean;
    close(): void;
}
export declare function loadJabr(options?: LoadOptions): Promise<Jabr>;
export declare const createJabr: typeof loadJabr;
export declare const initJabr: typeof loadJabr;
