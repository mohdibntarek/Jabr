/** Exceptions raised by the Jabr wrapper and the libjabr C ABI. */

export class JabrError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
  }
}

/**
 * No native backend is available (no libjabr was found, or Koffi is not
 * installed). The "auto" target falls back to WASM only on this error; any
 * other error (a bad setting, a library that fails to load) is reported.
 */
export class NativeUnavailable extends JabrError {}
export class DimensionMismatch extends JabrError {}
export class InvalidArgument extends JabrError {}
export class InvalidThreadCount extends InvalidArgument {}
export class OutOfMemory extends JabrError {}
export class LinAlgError extends JabrError {
  /** 1-based pivot index from libjabr, or 0 when unknown. */
  info: number;
  constructor(message: string, info = 0) {
    super(message);
    this.info = info;
  }
}
export class SingularError extends LinAlgError {}
export class PosDefError extends LinAlgError {}
/** An eigenvalue or SVD iteration did not converge. */
export class ConvergenceError extends LinAlgError {}

export function statusName(code: number): string {
  switch (code) {
    case 0:
      return "ok";
    case 1:
      return "out of memory";
    case 2:
      return "dimension mismatch";
    case 3:
      return "invalid thread count";
    case 4:
      return "invalid argument";
    case 5:
      return "singular";
    case 6:
      return "not positive definite";
    case 7:
      return "no convergence";
    default:
      return `unknown status ${code}`;
  }
}

export function errorFromStatus(code: number, what: string, info = 0): JabrError {
  const msg = `${what}: ${statusName(code)}`;
  switch (code) {
    case 1:
      return new OutOfMemory(msg);
    case 2:
      return new DimensionMismatch(msg);
    case 3:
      return new InvalidThreadCount(msg);
    case 4:
      return new InvalidArgument(msg);
    case 5:
      return new SingularError(msg, info);
    case 6:
      return new PosDefError(msg, info);
    case 7:
      return new ConvergenceError(msg, info);
    default:
      return new JabrError(msg);
  }
}

export function checkStatus(code: number, what: string, info = 0): void {
  if (code !== 0) throw errorFromStatus(code, what, info);
}

/**
 * Reject option-object keys a function does not understand (a misspelled or
 * unsupported option would otherwise be ignored silently). `undefined` and
 * `null` mean "no options"; anything else must be a plain object.
 */
export function checkOptions(opts: unknown, allowed: readonly string[], what: string): void {
  if (opts === undefined || opts === null) return;
  if (typeof opts !== "object" || Array.isArray(opts) || ArrayBuffer.isView(opts))
    throw new InvalidArgument(`${what}: expected an options object, got ${describeOption(opts)}`);
  const unknown = Object.keys(opts).filter((k) => !allowed.includes(k));
  if (unknown.length > 0)
    throw new InvalidArgument(
      `${what}: unknown option${unknown.length > 1 ? "s" : ""} ${unknown.join(", ")}` +
        ` (supported: ${allowed.length ? allowed.join(", ") : "none"})`,
    );
}

/** A strict boolean option: `undefined` gives `fallback`, a non-boolean throws. */
export function boolOpt<T extends boolean | undefined>(
  value: unknown,
  fallback: T,
  what: string,
): boolean | T {
  if (value === undefined) return fallback;
  if (typeof value !== "boolean")
    throw new InvalidArgument(`${what} must be true or false, got ${describeOption(value)}`);
  return value;
}

function describeOption(v: unknown): string {
  if (Array.isArray(v)) return "an array";
  if (ArrayBuffer.isView(v)) return "a typed array";
  return typeof v === "string" ? JSON.stringify(v) : String(v);
}
