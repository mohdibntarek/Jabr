/**
 * Low-level bridge to the libjabr C ABI.
 *
 * Two runtimes share one ABI surface:
 *  - `WasmRuntime` loads the standalone WASI-compiled `jabr.wasm` (frontend /
 *    any JavaScript runtime, including browsers and workers). Matrix buffers
 *    are allocated in the module's linear memory through `jabr_wasm_alloc`.
 *  - `NativeRuntime` loads the host `libjabr` shared library through Koffi
 *    (backend / Node.js and N-API compatible runtimes) and passes JS typed
 *    arrays to the C ABI without copying them.
 *
 * Both expose the same `invoke(tag, name, args, ret)` interface, so all
 * higher-level matrix, BLAS and factorization code is shared.
 */
import { type Dtype, type MatRef, type RealTypedArray, type ScalarValue, type SparseCscRef, type VecRef, type WsHandle } from "./types.js";
import { JabrError } from "./errors.js";
export type Dir = "in" | "out" | "inout";
export type RetKind = "i32" | "void" | "usize" | "ptr";
export type Arg = {
    kind: "ws";
    value: WsHandle;
} | {
    kind: "ptr";
    value: any;
} | {
    kind: "mat";
    value: MatRef | null;
    dir?: Dir;
    _tag?: Dtype;
} | {
    kind: "vec";
    value: VecRef | null;
    dir?: Dir;
    _tag?: Dtype;
} | {
    kind: "sparse";
    value: SparseCscRef | null;
    _tag?: Dtype;
} | {
    kind: "scalar";
    value: ScalarValue;
    tag: Dtype;
} | {
    kind: "scalarOut";
    tag: Dtype;
} | {
    kind: "scalarInout";
    value: ScalarValue;
    tag: Dtype;
} | {
    kind: "realOut";
    tag: Dtype;
} | {
    kind: "realInout";
    value: number;
    tag: Dtype;
} | {
    kind: "sizeOut";
} | {
    kind: "ptrOut";
} | {
    kind: "sizeArray";
    count: number;
    dir?: Dir;
    value?: ArrayLike<number>;
} | {
    kind: "typedArray";
    tag: Dtype;
    count: number;
    dir?: Dir;
    value?: RealTypedArray | ArrayLike<number>;
} | {
    kind: "realArray";
    tag: Dtype;
    count: number;
    dir?: Dir;
    value?: RealTypedArray | ArrayLike<number>;
} | {
    kind: "u8Array";
    count: number;
    dir?: Dir;
    value?: Uint8Array | ArrayLike<number>;
} | {
    kind: "int";
    value: number;
} | {
    kind: "size";
    value: number;
} | {
    kind: "cstr";
    value: string;
};
export interface InvokeResult {
    value: any;
    outs: any[];
}
export interface Runtime {
    readonly target: "frontend" | "backend";
    readonly libraryPath?: string;
    readonly isWasm: boolean;
    invoke(tag: string, name: string, args: Arg[], ret: RetKind): InvokeResult;
    invokeGlobal(name: string, args: Arg[], ret: RetKind): InvokeResult;
    hasType(tag: string): boolean;
    scalarSize(tag: string): number;
    scalarAlign(tag: string): number;
    destroy(): void;
}
export interface WasmExports {
    memory: WebAssembly.Memory;
    jabr_version: () => number;
    jabr_has_type: (ptr: number) => number;
    jabr_scalar_size: (ptr: number) => number;
    jabr_scalar_align: (ptr: number) => number;
    jabr_wasm_alloc?: (size: number) => number;
    jabr_wasm_free?: (ptr: number, size: number) => void;
    [name: string]: any;
}
export declare class WasmRuntime implements Runtime {
    readonly target: "frontend";
    readonly isWasm = true;
    readonly exports: WasmExports;
    private encoder;
    private decoder;
    constructor(instance: WebAssembly.Instance);
    get version(): number;
    private alloc;
    private free;
    private writeBytes;
    private readBytes;
    private writeMatrixDescriptor;
    private writeVectorDescriptor;
    private readScalar;
    private writeScalar;
    private readReal;
    private writeReal;
    private invokeWith;
    invoke(tag: string, name: string, args: Arg[], ret: RetKind): InvokeResult;
    invokeGlobal(name: string, args: Arg[], ret: RetKind): InvokeResult;
    hasType(tag: string): boolean;
    scalarSize(tag: string): number;
    scalarAlign(tag: string): number;
    destroy(): void;
}
interface KoffiState {
    koffi: any;
    matName: string;
    vecName: string;
    sparseName: string;
    Mat: any;
    Vec: any;
    SparseCsc: any;
}
export declare function getKoffi(): Promise<KoffiState>;
export declare class NativeRuntime implements Runtime {
    readonly target: "backend";
    readonly isWasm = false;
    readonly libraryPath: string;
    private state;
    private lib;
    private functions;
    private constructor();
    static load(libraryPath: string): Promise<NativeRuntime>;
    private koffiPointerType;
    private argSignature;
    private retSignature;
    private getFunction;
    private invokeWith;
    invoke(tag: string, name: string, args: Arg[], ret: RetKind): InvokeResult;
    invokeGlobal(name: string, args: Arg[], ret: RetKind): InvokeResult;
    hasType(tag: string): boolean;
    scalarSize(tag: string): number;
    scalarAlign(tag: string): number;
    destroy(): void;
}
export interface CallOptions {
    ws?: WsHandle;
    threads?: number;
}
/** C ABI version of libjabr / jabr.wasm that these bindings require. */
export declare const ABI_VERSION = 4;
export declare class ABI {
    readonly runtime: Runtime;
    readonly version: number;
    constructor(runtime: Runtime);
    get target(): "frontend" | "backend";
    hasType(tag: string): boolean;
    scalarSize(tag: string): number;
    scalarAlign(tag: string): number;
    raw(tag: string, name: string, args: Arg[], ret?: RetKind): InvokeResult;
    call(tag: string, name: string, args: Arg[], ret?: RetKind): InvokeResult;
    callStatus(tag: string, name: string, args: Arg[], ret?: RetKind, what?: string): InvokeResult;
    workspaceCreate(tag: Dtype, maxThreads: number): WsHandle;
    workspaceDestroy(tag: Dtype, ws: WsHandle): void;
    workspaceMaxThreads(tag: Dtype, ws: WsHandle): number;
    gemm(tag: Dtype, ws: WsHandle, c: MatRef, a: MatRef, opA: number, b: MatRef, opB: number, alpha: ScalarValue, beta: ScalarValue, threads: number): void;
    gemmt(tag: Dtype, ws: WsHandle, c: MatRef, upper: boolean, a: MatRef, opA: number, b: MatRef, opB: number, alpha: ScalarValue, beta: ScalarValue, threads: number): void;
    rankk(tag: Dtype, ws: WsHandle, c: MatRef, upper: boolean, herm: boolean, a: MatRef, opA: number, b: MatRef | null, opB: number, alpha: ScalarValue, beta: ScalarValue, threads: number): void;
    symm(tag: Dtype, ws: WsHandle, c: MatRef, a: MatRef, upper: boolean, herm: boolean, conjA: boolean, b: MatRef, opB: number, alpha: ScalarValue, beta: ScalarValue, sideLeft: boolean, threads: number): void;
    trmm(tag: Dtype, ws: WsHandle, a: MatRef, upper: boolean, opA: number, unit: boolean, x: MatRef, alpha: ScalarValue, sideLeft: boolean, threads: number): void;
    trsm(tag: Dtype, ws: WsHandle, a: MatRef, upper: boolean, opA: number, unit: boolean, x: MatRef, alpha: ScalarValue, sideLeft: boolean, threads: number): void;
}
export declare function toDtype(tag: string): Dtype;
export declare function statusError(code: number, what: string, info?: number): JabrError;
export {};
