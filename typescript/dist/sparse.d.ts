/** Sparse CSC matrices and direct sparse factorizations backed by libjabr. */
import { type Complex, type Dtype, type RealTypedArray, type SparseCscRef } from "./types.js";
import { type JabrVector, type MatrixLike } from "./matrix.js";
import type { ABI } from "./abi.js";
export interface SparseMatrixOptions {
    dtype?: Dtype;
    /** Treat input colptr/rowval as 1-based (Julia-style) and normalize to 0-based. */
    oneBased?: boolean;
    /** Explicit 0 or 1 index base (a contradictory `oneBased` throws). */
    indexBase?: 0 | 1;
}
export interface SparseCSCInput {
    rows: number;
    cols: number;
    colptr: ArrayLike<number>;
    rowval: ArrayLike<number>;
    values?: RealTypedArray | ArrayLike<number | Complex>;
    data?: RealTypedArray | ArrayLike<number | Complex>;
    nzval?: RealTypedArray | ArrayLike<number | Complex>;
    dtype?: Dtype;
    oneBased?: boolean;
    indexBase?: 0 | 1;
}
export interface SparseFactorOptions {
    /** Cholesky only: throw PosDefError on a non-positive pivot (default true). */
    check?: boolean;
}
export type SparseFactorInput = SparseMatrixCSC | SparseCSCInput | MatrixLike | ArrayLike<any>;
/**
 * Compressed sparse column matrix with validated 0-based indices, matching the
 * C ABI `jabr_sparse_csc` layout. Input must be canonical (row indices strictly
 * ascending within every column); unsorted or duplicate rows throw, naming
 * `canonicalizeCSC`. 0-based `Uint32Array` indices with values in the dtype's
 * typed array are kept without copying (do not modify them while the matrix is
 * used); plain arrays, other index types and 1-based input are converted once. `values` (`data` is an alias) stores `nnz` scalar
 * entries; complex values are interleaved `{re, im}` pairs, like dense matrices.
 */
export declare class SparseMatrixCSC implements SparseCscRef {
    readonly rows: number;
    readonly cols: number;
    readonly dtype: Dtype;
    readonly colptr: Uint32Array;
    readonly rowval: Uint32Array;
    readonly values: RealTypedArray;
    readonly data: RealTypedArray;
    readonly nnz: number;
    _jabr?: any;
    constructor(init: SparseCSCInput);
    constructor(rows: number, cols: number, colptr: ArrayLike<number>, rowval: ArrayLike<number>, values: RealTypedArray | ArrayLike<number | Complex>, options?: SparseMatrixOptions);
    constructor(colptr: ArrayLike<number>, rowval: ArrayLike<number>, values: RealTypedArray | ArrayLike<number | Complex>, rows: number, cols: number, options?: SparseMatrixOptions);
    get shape(): [number, number];
    get length(): number;
    get nzval(): RealTypedArray;
    /**
     * Build a canonical matrix from possibly non-canonical 0-based CSC arrays:
     * each column's row indices are sorted (values permuted along) and
     * duplicate row indices are summed. The inputs are not modified; the result
     * owns new arrays.
     */
    static canonicalize(rows: number, cols: number, colptr: ArrayLike<number>, rowval: ArrayLike<number>, values: RealTypedArray | ArrayLike<number | Complex>, options?: SparseMatrixOptions): SparseMatrixCSC;
    /** Build a canonical CSC matrix from a dense matrix (or nested array). */
    static fromDense(source: MatrixLike | ArrayLike<any>, options?: SparseMatrixOptions): SparseMatrixCSC;
    /** Sparse element lookup; missing entries are zero. */
    get(i: number, j: number): number | Complex;
    /** Nested row-major array copy of the matrix. */
    toArray(): any[];
    /** Dense matrix copy (attached to `owner` or this matrix's owner, if any). */
    toDense(owner?: any): any;
    copy(): SparseMatrixCSC;
    toString(): string;
}
export { SparseMatrixCSC as SparseCSC };
interface SparseOwner {
    readonly _abi: ABI;
    _looksLikeVector(x: unknown): boolean;
    _toVector(x: any, dtype?: Dtype): JabrVector;
    _toMatrix(x: any, dtype?: Dtype): any;
    _requireType(tag: Dtype): void;
    _registerSparseFactor?(factor: SparseFactorization): void;
    _unregisterSparseFactor?(factor: SparseFactorization): void;
}
/** Base class for opaque direct sparse factors. */
export declare abstract class SparseFactorization {
    readonly dtype: Dtype;
    readonly rows: number;
    readonly cols: number;
    readonly info: number;
    readonly kind: "cholesky" | "ldlt" | "lu" | "qr";
    protected owner: SparseOwner;
    private handle;
    private _freed;
    protected constructor(owner: SparseOwner, dtype: Dtype, rows: number, cols: number, info: number, kind: "cholesky" | "ldlt" | "lu" | "qr", handle: any);
    get issuccess(): boolean;
    get freed(): boolean;
    get closed(): boolean;
    get uplo(): undefined;
    private _ensureOpen;
    private _solveRaw;
    solve(rhs: MatrixLike | JabrVector | ArrayLike<any>): any;
    ldiv(rhs: MatrixLike | JabrVector | ArrayLike<any>): any;
    solveInto(rhs: MatrixLike | JabrVector): any;
    ldivInto(rhs: MatrixLike | JabrVector): any;
    free(): void;
    delete(): void;
    dispose(): void;
    [Symbol.dispose](): void;
}
export declare class SparseCholeskyFactor extends SparseFactorization {
    constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
}
export declare class SparseLDLTFactor extends SparseFactorization {
    constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
}
export declare class SparseLUFactor extends SparseFactorization {
    constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
}
export declare class SparseQRFactor extends SparseFactorization {
    constructor(owner: SparseOwner, matrix: SparseFactorInput, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, owner: SparseOwner, options?: SparseFactorOptions);
    constructor(matrix: SparseFactorInput, options?: SparseFactorOptions);
}
