/** `jabr.BLAS`: BLAS levels 1-3 on Jabr's kernels (mutating names match BLAS). */
import { type Complex, type ScalarValue } from "./types.js";
import { type MatrixLike, type JabrVector } from "./matrix.js";
type JabrInternal = any;
export declare class BLAS {
    private owner;
    constructor(owner: JabrInternal);
    get_num_threads(): number;
    set_num_threads(n: number): void;
    private ws;
    private vec;
    private mat;
    /** The dtype an operand has on its own (before any promotion). */
    private vdt;
    private mdt;
    /**
     * A vector operand BLAS updates in place. Its storage must already hold
     * `tag` data: a converted copy would leave the caller's vector unchanged, so
     * a mismatch is an error instead of a silent promotion. (A plain JS array
     * always gets fresh storage, returned as the result, so it may convert.)
     */
    private inplaceVec;
    /**
     * A matrix operand BLAS updates in place (see inplaceVec). A dense matrix or
     * transposed dense view is written directly; a structured view (triangular,
     * symmetric) would be materialized into a copy the caller never sees, so it
     * throws. (A nested array gets fresh storage, returned as the result.)
     */
    private inplaceMat;
    private checkVec;
    dotu(x: any, y: any): number | Complex;
    dotc(x: any, y: any): number | Complex;
    dot(x: any, y: any): number | Complex;
    nrm2(x: any): number;
    asum(x: any): number;
    iamax(x: any): number;
    axpy(alpha: ScalarValue, x: any, y: any): JabrVector;
    axpby(alpha: ScalarValue, x: any, beta: ScalarValue, y: any): JabrVector;
    scal(alpha: ScalarValue, x: any): JabrVector;
    copy(x: any, y: any): JabrVector;
    swap(x: any, y: any): [JabrVector, JabrVector];
    rot(x: any, y: any, c: number, s: ScalarValue): [JabrVector, JabrVector];
    rotg(a: ScalarValue, b: ScalarValue): {
        r: number | Complex;
        c: number;
        s: number | Complex;
    };
    rotm(x: any, y: any, param: ArrayLike<number>): [JabrVector, JabrVector];
    rotmg(d1: number, d2: number, x1: number, y1: number): {
        d1: number;
        d2: number;
        x1: number;
        param: Float32Array | Float64Array;
    };
    gemv(op: unknown, alpha: ScalarValue, A: any, x: any, beta?: ScalarValue, y?: any): JabrVector;
    ger(alpha: ScalarValue, x: any, y: any, A?: any): any;
    geru(alpha: ScalarValue, x: any, y: any, A?: any): any;
    gerc(alpha: ScalarValue, x: any, y: any, A?: any): any;
    private _ger;
    symv(A: any, x: any, opts?: any): JabrVector;
    hemv(A: any, x: any, opts?: any): JabrVector;
    private _symv;
    trmv(A: any, x: any, opts?: any): JabrVector;
    trsv(A: any, x: any, opts?: any): JabrVector;
    private _trv;
    syr(A: any, alpha: ScalarValue, x: any, opts?: any): MatrixLike;
    her(A: any, alpha: ScalarValue, x: any, opts?: any): MatrixLike;
    private _syr;
    syr2(A: any, alpha: ScalarValue, x: any, y: any, opts?: any): MatrixLike;
    her2(A: any, alpha: ScalarValue, x: any, y: any, opts?: any): MatrixLike;
    private _syr2;
    gbmv(op: unknown, alpha: ScalarValue, ab: any, m: number, kl: number, ku: number, x: any, beta?: ScalarValue, y?: any): JabrVector;
    sbmv(alpha: ScalarValue, ab: any, k: number, x: any, opts?: any): JabrVector;
    spmv(alpha: ScalarValue, P: any, x: any, opts?: any): JabrVector;
    tbmv(alpha: ScalarValue, ab: any, k: number, x: any, opts?: any): JabrVector;
    tbsv(alpha: ScalarValue, ab: any, k: number, x: any, opts?: any): JabrVector;
    /** x = alpha*x after a triangular product/solve (op(A)^{-1}(alpha x) = alpha op(A)^{-1} x). */
    private _scaleResult;
    private _tbm;
    tpmv(alpha: ScalarValue, P: any, x: any, opts?: any): JabrVector;
    tpsv(alpha: ScalarValue, P: any, x: any, opts?: any): JabrVector;
    private _tpm;
    spmm(alpha: ScalarValue, P: any, B: any, opts?: any): MatrixLike;
    spmmInto(C: MatrixLike, alpha: ScalarValue, P: any, B: any, opts?: any): MatrixLike;
    tpmm(alpha: ScalarValue, P: any, X: any, opts?: any): MatrixLike;
    tpsm(alpha: ScalarValue, P: any, X: any, opts?: any): MatrixLike;
    private _tpmm;
    gemmt(opA: unknown, opB: unknown, alpha: ScalarValue, A: any, B: any, beta?: ScalarValue, opts?: any): any;
    gemm(opA: unknown, opB: unknown, A: any, B: any, alpha?: ScalarValue, beta?: ScalarValue): any;
    gemvRaw(op: unknown, alpha: ScalarValue, A: any, x: any, beta?: ScalarValue, y?: any): JabrVector;
    symm(side: unknown, uplo: unknown, alpha: ScalarValue, A: any, B: any, beta?: ScalarValue): any;
    hemm(side: unknown, uplo: unknown, alpha: ScalarValue, A: any, B: any, beta?: ScalarValue): any;
    syrk(uplo: unknown, trans: unknown, alpha: ScalarValue, A: any, beta?: ScalarValue): any;
    herk(uplo: unknown, trans: unknown, alpha: ScalarValue, A: any, beta?: ScalarValue): any;
    syr2k(uplo: unknown, trans: unknown, alpha: ScalarValue, A: any, B: any, beta?: ScalarValue): any;
    her2k(uplo: unknown, trans: unknown, alpha: ScalarValue, A: any, B: any, beta?: ScalarValue): any;
    trmm(side: unknown, uplo: unknown, transa: unknown, diag: unknown, alpha: ScalarValue, A: any, B: any): any;
    trsm(side: unknown, uplo: unknown, transa: unknown, diag: unknown, alpha: ScalarValue, A: any, B: any): any;
}
export declare function createBLAS(owner: JabrInternal): BLAS;
export {};
