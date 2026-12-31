/** NumPy-style API for the Jabr TS/JS wrapper (`jabr.numpy` / `jabr.np`). */
import { type Dtype } from "./types.js";
import { type MatrixLike, JabrVector } from "./matrix.js";
type NumpyArray = MatrixLike | JabrVector;
export interface NumpyArrayOptions {
    dtype?: Dtype;
    order?: "C" | "F" | "c" | "f" | "row" | "col" | "K" | "A";
    copy?: boolean;
    shape?: number | number[];
    layout?: "row" | "col";
}
export declare class NumpyLinalgAPI {
    private owner;
    constructor(owner: any);
    norm(x: any, ord?: any, axis?: number | null, keepdims?: boolean): any;
    solve(a: any, b: any, opts?: any): any;
    inv(a: any, opts?: any): MatrixLike;
    det(a: any, opts?: any): any;
    slogdet(a: any, opts?: any): [any, number];
    cholesky(a: any, opts?: any): MatrixLike;
    qr(a: any, opts?: any): any;
    lu(a: any, opts?: any): [MatrixLike, MatrixLike, MatrixLike];
    lq(a: any, opts?: any): [MatrixLike, MatrixLike];
    ldlt(a: any, opts?: any): [MatrixLike, MatrixLike, number[]];
    ldl(a: any, opts?: any): [MatrixLike, MatrixLike, number[]];
    solve_triangular(a: any, b: any, opts?: any): any;
    lu_factor(a: any, opts?: any): [MatrixLike, number[]];
    lu_solve(luAndPiv: any, b: any, opts?: any): any;
    cho_factor(a: any, opts?: any): [MatrixLike, boolean];
    cho_solve(choAndLower: any, b: any, opts?: any): any;
    /** Numerical rank; `tol` may be passed positionally or as `{ tol }` (numpy.linalg.matrix_rank). */
    matrix_rank(a: any, opts?: any): number;
    /**
     * General eigenpairs `[w, v]`, like `numpy.linalg.eig`: complex, except that
     * a real input whose eigenvalues are all real gives real `w` and `v`.
     */
    eig(a: any, opts?: any): [JabrVector, MatrixLike];
    /** General eigenvalues, like `numpy.linalg.eigvals` (real when the input and all eigenvalues are real). */
    eigvals(a: any, opts?: any): JabrVector;
    /** Symmetric/Hermitian eigenpairs `[w, v]` from the `UPLO` triangle (default `"L"`). */
    eigh(a: any, opts?: any): [JabrVector, MatrixLike];
    /** Real ascending eigenvalues of a symmetric/Hermitian matrix. */
    eigvalsh(a: any, opts?: any): JabrVector;
    /**
     * Singular value decomposition like `numpy.linalg.svd`: `[U, S, Vh]`
     * (`full_matrices: false` for thin factors), or `S` with `compute_uv: false`.
     */
    svd(a: any, opts?: any): any;
    /** Singular values, descending. */
    svdvals(a: any, opts?: any): JabrVector;
    /** Condition number: singular value ratio for `p` 2/-2 (default), else `norm(a) * norm(inv(a))`. */
    cond(a: any, p?: any): number;
    /** Moore-Penrose pseudo-inverse from Jabr's SVD (NumPy's default `rcond` = 1e-15). */
    pinv(a: any, opts?: any): MatrixLike;
    private _matrixOperand;
}
export declare class NumpyAPI {
    readonly linalg: NumpyLinalgAPI;
    private owner;
    constructor(owner: any);
    array(obj: any, opts?: NumpyArrayOptions): NumpyArray;
    asarray(obj: any, opts?: NumpyArrayOptions): NumpyArray;
    zeros(shape: any, optionsOrCols?: any, maybeOptions?: any): NumpyArray;
    ones(shape: any, optionsOrCols?: any, maybeOptions?: any): NumpyArray;
    empty(shape: any, optionsOrCols?: any, maybeOptions?: any): NumpyArray;
    full(shape: any, fillValue: any, opts?: NumpyArrayOptions): NumpyArray;
    zeros_like(a: any, opts?: NumpyArrayOptions): NumpyArray;
    ones_like(a: any, opts?: NumpyArrayOptions): NumpyArray;
    empty_like(a: any, opts?: NumpyArrayOptions): NumpyArray;
    full_like(a: any, fillValue: any, opts?: NumpyArrayOptions): NumpyArray;
    eye(n: number, mOrOpts?: any, kOrOpts?: any, maybeOpts?: any): MatrixLike;
    identity(n: number, opts?: NumpyArrayOptions): MatrixLike;
    arange(start: number, stopOrOpts?: number | NumpyArrayOptions, stepOrOpts?: number | NumpyArrayOptions, maybeOpts?: NumpyArrayOptions): JabrVector;
    linspace(start: number, stop: number, num?: number, opts?: NumpyArrayOptions): JabrVector;
    matmul(a: any, b: any, outOrOpts?: any): any;
    dot(a: any, b: any, out?: any): any;
    vdot(a: any, b: any, out?: any): any;
    inner(a: any, b: any): any;
    outer(a: any, b: any, out?: any): MatrixLike;
    norm(x: any, ord?: any, axis?: number | null, keepdims?: boolean): any;
    trace(a: any, offset?: number): any;
    diag(a: any, k?: number): any;
    triu(a: any, k?: number): MatrixLike;
    tril(a: any, k?: number): MatrixLike;
    transpose(a: any, axes?: any): any;
    conj(a: any): any;
    conjugate(a: any): any;
    reshape(a: any, ...shapeArgs: any[]): NumpyArray;
    ravel(a: any): JabrVector;
    flatten(a: any): JabrVector;
    astype(a: any, dtype: Dtype): NumpyArray;
    private _makeArray;
    private _allocShape;
    private _asMatrix;
    private _flattenVector;
    private _shapeOf;
    private _dtypeOf;
    private _applyOut;
    private _writeOut;
}
export declare function computeNorm(owner: any, x: any, ord?: any, axis?: number | null, keepdims?: boolean): any;
export declare function createNumpy(owner: any): NumpyAPI;
export {};
