// The cross-process build lock shared by every Jabr binding, for build.mjs
// and jabr-build.mjs (the runtime loader in src/jabr.ts has its own,
// asynchronous copy). Builds into one Zig install prefix are serialized by an
// exclusive POSIX record lock (lockf/fcntl, not flock, which does not see
// fcntl locks on Linux) on byte 0 of `<prefix>/.jabr-build.lock`, or on
// Windows by LockFileEx on that byte. The file is created if missing and never
// truncated or deleted.
//
// Node has no file-lock API, so the lock goes through Koffi (an optional
// dependency that the native backend needs anyway). Without Koffi the build
// stops with an error: building unlocked could mix this build with another
// binding's.

import fs from "node:fs";
import path from "node:path";

async function loadKoffi() {
  try {
    const mod = await import("koffi");
    return mod.default ?? mod;
  } catch (err) {
    throw new Error(
      "building libjabr takes a build lock that needs Koffi, which is not installed " +
        `(${err?.message ?? err}); install it (npm install koffi) and build again`,
    );
  }
}

function posixLockf(koffi) {
  // The C library: glibc, then musl (whose loader resolves "libc.so" to
  // itself), macOS, FreeBSD.
  const names =
    process.platform === "darwin"
      ? ["/usr/lib/libSystem.B.dylib", "libSystem.B.dylib"]
      : ["libc.so.6", "libc.so", "libc.so.7"];
  const errors = [];
  for (const name of names) {
    try {
      const libc = koffi.load(name);
      // off_t is `long` in Linux's default ABI and 64-bit on the BSDs and macOS.
      const offT = ["linux", "android"].includes(process.platform) ? "long" : "int64_t";
      return libc.func(`int lockf(int fd, int cmd, ${offT} len)`);
    } catch (err) {
      errors.push(`${name}: ${err?.message ?? err}`);
    }
  }
  throw new Error(`could not load the C library (${errors.join("; ")})`);
}

/**
 * Takes the build lock of the Zig install prefix (creating the prefix if
 * needed), waiting without a timeout while another process holds it, and
 * returns the function that releases it. Any failure is an error.
 */
export async function lockBuildPrefix(prefix) {
  const file = path.join(prefix, ".jabr-build.lock");
  const fail = (why) => {
    throw new Error(
      `cannot take the build lock ${file}, which keeps concurrent libjabr builds apart: ${why}`,
    );
  };
  const koffi = await loadKoffi();
  fs.mkdirSync(prefix, { recursive: true });
  const waiting = () => process.stderr.write(`jabr: waiting for another build in ${prefix}\n`);

  if (process.platform === "win32") {
    const k32 = koffi.load("kernel32.dll");
    const CreateFileW = k32.func(
      "intptr_t __stdcall CreateFileW(const char16_t *name, uint32_t access, uint32_t share, " +
        "void *security, uint32_t disposition, uint32_t flags, intptr_t templ)",
    );
    const LockFileEx = k32.func(
      "int __stdcall LockFileEx(intptr_t file, uint32_t flags, uint32_t reserved, " +
        "uint32_t lenLow, uint32_t lenHigh, void *overlapped)",
    );
    const CloseHandle = k32.func("int __stdcall CloseHandle(intptr_t h)");
    const GetLastError = k32.func("uint32_t __stdcall GetLastError()");
    // Read-write, shared for reading and writing, opened or created (never
    // truncated).
    const h = CreateFileW(file, 0xc0000000, 0x3, null, 4, 0x80, 0);
    if (Number(h) === -1) fail(`CreateFileW failed (error ${GetLastError()})`);
    // Zeroed OVERLAPPED (offset 0); 32 bytes covers 32- and 64-bit layouts.
    const overlapped = new Uint8Array(32);
    const EXCLUSIVE = 0x2;
    const FAIL_IMMEDIATELY = 0x1;
    try {
      // A failed try is taken as "busy" without reading GetLastError (which
      // Koffi may not preserve); a real failure then fails the blocking call.
      if (!LockFileEx(h, EXCLUSIVE | FAIL_IMMEDIATELY, 0, 1, 0, overlapped)) {
        waiting();
        if (!LockFileEx(h, EXCLUSIVE, 0, 1, 0, overlapped)) {
          fail(`LockFileEx failed (error ${GetLastError()})`);
        }
      }
    } catch (err) {
      CloseHandle(h);
      throw err;
    }
    // Closing the handle releases the lock.
    return () => void CloseHandle(h);
  }

  let lockf;
  try {
    lockf = posixLockf(koffi);
  } catch (err) {
    fail(err?.message ?? err);
  }
  // lockf locks from the file position, which is 0 in a freshly opened file.
  const F_LOCK = 1;
  const F_TLOCK = 2;
  const errno = koffi.os?.errno ?? {};
  // Read-write and created if missing, never truncated; Node opens it
  // close-on-exec, so Zig does not inherit it. Never readable by other users:
  // a read-only descriptor is enough to hold an fcntl read lock, and so to
  // stall every build here forever.
  const fd = fs.openSync(file, fs.constants.O_RDWR | fs.constants.O_CREAT, 0o660);
  try {
    if (lockf(fd, F_TLOCK, 1) !== 0) {
      const e = koffi.errno();
      if (e !== errno.EACCES && e !== errno.EAGAIN) fail(`lockf failed (errno ${e})`);
      waiting();
      if (lockf(fd, F_LOCK, 1) !== 0) fail(`lockf failed (errno ${koffi.errno()})`);
    }
  } catch (err) {
    fs.closeSync(fd);
    throw err;
  }
  // Closing the descriptor releases the lock.
  return () => fs.closeSync(fd);
}
