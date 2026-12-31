#!/usr/bin/env node
// Build/rebuild Jabr's Zig artifacts for the TypeScript/JavaScript package:
//   - standalone WASI module: typescript/jabr.wasm (copy of zig-out/lib/jabr.wasm)
//   - native shared library: native/zig-out/lib/libjabr.* (host architecture)
// Works from an installed package too (needs only Node.js and Zig 0.17+).
//
// Usage:
//   jabr-build [--types all|f32,f64,...] [--zig PATH] [--wasi-only | --lib-only] [--force]
//
// Always rebuilds. The native library keeps the types its existing build
// records as well (other bindings sharing native/zig-out may rely on them),
// like the runtime loaders and the Python jabr-build; --force builds exactly
// the requested types. jabr.wasm always has exactly the requested types.
//
// Environment: JABR_TYPES, JABR_ZIG, JABR_NATIVE_DIR, JABR_VERBOSE.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(scriptDir, "..", "..");
const tsDir = path.join(pkgRoot, "typescript");
const wasmTarget = path.join(tsDir, "jabr.wasm");

const TYPE_TAGS = ["f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"];
const DEFAULT_TYPES = (process.env.JABR_TYPES ?? "").trim() || "all";

function normalizeTypes(types) {
  if (types === undefined || types === null || String(types).trim() === "") types = DEFAULT_TYPES;
  const out = [];
  // Tags are separated by commas or whitespace, as in the types record.
  for (const item of String(types).split(/[,\s]+/)) {
    const s = item.trim().toLowerCase();
    if (!s) continue;
    if (s === "all" || s === "*") {
      for (const tag of TYPE_TAGS) if (!out.includes(tag)) out.push(tag);
      continue;
    }
    if (!TYPE_TAGS.includes(s)) {
      throw new Error(
        `unknown scalar type '${s}'; valid tags are ${TYPE_TAGS.join(", ")} or 'all'`,
      );
    }
    if (!out.includes(s)) out.push(s);
  }
  if (out.length === 0)
    throw new Error(`at least one scalar type is required (${TYPE_TAGS.join(", ")} or 'all')`);
  return out.join(",");
}

// Jabr's Zig source directory. `zig build` executes build.zig, so an
// unrelated Zig project must never qualify.
function isNativeDir(dir) {
  return ["build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"].every((rel) =>
    fs.existsSync(path.join(dir, ...rel.split("/"))),
  );
}

function findNativeDir() {
  // A blank value counts as unset, as in the other loaders.
  const env = process.env.JABR_NATIVE_DIR?.trim();
  if (env) {
    if (isNativeDir(env)) return path.resolve(env);
    // An explicit override is never silently replaced by another tree.
    throw new Error(
      `JABR_NATIVE_DIR=${env} is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)`,
    );
  }
  const candidates = [path.join(pkgRoot, "native"), path.resolve(process.cwd(), "native")];
  for (const p of candidates) {
    if (isNativeDir(p)) return p;
  }
  return null;
}

function findZig(requested) {
  // An explicitly requested Zig is used or reported, never silently swapped
  // for the `zig` on PATH.
  const explicit = requested || process.env.JABR_ZIG?.trim();
  // Zig later runs inside native/, so a relative path (one with a
  // separator; a bare name is looked up on PATH) is made absolute here.
  const zig = explicit ? (/[\\/]/.test(explicit) ? path.resolve(explicit) : explicit) : "zig";
  const res = spawnSync(zig, ["version"], { encoding: "utf8" });
  if (res.error || res.status !== 0) {
    if (explicit) {
      throw new Error(
        `the requested Zig '${explicit}' (--zig/JABR_ZIG) could not be run: ${res.error ? res.error.message : `exit code ${res.status}`}`,
      );
    }
    return null;
  }
  const version = String(res.stdout || "").trim();
  const [major, minor] = version.split(".").map(Number);
  if (major > 0 || (major === 0 && minor >= 17)) return { zig, version };
  const msg = `found ${zig} version ${version}, but Zig 0.17+ is required; set JABR_ZIG to a suitable Zig binary`;
  if (explicit) throw new Error(msg);
  process.stderr.write(`[jabr] ${msg}.\n`);
  return null;
}

function libNames() {
  if (process.platform === "win32") return ["jabr.dll", "libjabr.dll"];
  if (process.platform === "darwin") return ["libjabr.dylib", "libjabr.so"];
  return ["libjabr.so"];
}

function parseArgs(argv) {
  const opts = {
    wasiOnly: false,
    libOnly: false,
    types: null,
    zig: null,
    help: false,
    force: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--help" || a === "-h") opts.help = true;
    else if (a === "--wasi-only" || a === "--wasm-only") opts.wasiOnly = true;
    else if (a === "--lib-only" || a === "--native-only") opts.libOnly = true;
    else if (a === "--types") opts.types = argv[++i];
    else if (a.startsWith("--types=")) opts.types = a.slice("--types=".length);
    // Builds always run; --force also drops recorded types (see above).
    else if (a === "--force" || a === "-f") opts.force = true;
    else if (a === "--zig") opts.zig = argv[++i];
    else if (a.startsWith("--zig=")) opts.zig = a.slice("--zig=".length);
    else throw new Error(`unknown option ${a} (try --help)`);
  }
  return opts;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      "Usage: jabr-build [--types all|f32,f64,...] [--zig PATH] [--wasi-only | --lib-only] [--force]\n" +
        "Builds the standalone WASI jabr.wasm and native libjabr for the host architecture.\n" +
        "libjabr keeps its recorded types too, unless --force is given.",
    );
    return 0;
  }
  if (opts.wasiOnly && opts.libOnly)
    throw new Error("--wasi-only and --lib-only are mutually exclusive");
  const nativeDir = findNativeDir();
  if (!nativeDir) {
    throw new Error(
      "cannot build libjabr: no native/ directory with build.zig was found. " +
        "Run from a source checkout, include native/ in the package, or point JABR_LIB at an existing shared library.",
    );
  }
  const types = normalizeTypes(opts.types);
  const zigInfo = findZig(opts.zig);
  if (!zigInfo) {
    throw new Error(
      "cannot build Jabr artifacts: Zig 0.17+ was not found. Install Zig and make sure `zig` is on PATH (or set JABR_ZIG), " +
        "or set JABR_LIB to an existing libjabr shared library.",
    );
  }
  // Parsed like every boolean setting: a typo is an error, not ignored.
  const verboseRaw = String(process.env.JABR_VERBOSE ?? "")
    .trim()
    .toLowerCase();
  let verbose = true;
  if (["0", "false", "no", "off"].includes(verboseRaw)) verbose = false;
  else if (!["", "1", "true", "yes", "on"].includes(verboseRaw))
    throw new Error(
      `JABR_VERBOSE=${JSON.stringify(process.env.JABR_VERBOSE)} is not a boolean (use 1/true/yes/on or 0/false/no/off)`,
    );
  const run = (args, what) => {
    if (verbose) process.stderr.write(`[jabr] ${zigInfo.zig} ${args.join(" ")} (${what})\n`);
    const res = spawnSync(zigInfo.zig, args, { cwd: nativeDir, stdio: "inherit" });
    if (res.error) throw res.error;
    if (res.status !== 0) throw new Error(`${what} failed with exit code ${res.status}`);
  };
  if (!opts.libOnly) {
    run(["build", "wasi", `-Dtypes=${types}`], "zig build wasi");
    const builtWasm = path.join(nativeDir, "zig-out", "lib", "jabr.wasm");
    if (!fs.existsSync(builtWasm)) throw new Error(`Zig did not produce ${builtWasm}`);
    fs.mkdirSync(tsDir, { recursive: true });
    fs.copyFileSync(builtWasm, wasmTarget);
    if (verbose) process.stderr.write(`[jabr] copied ${builtWasm} -> ${wasmTarget}\n`);
  }
  if (!opts.wasiOnly) {
    const buildStart = new Date();
    let libTypes = types;
    if (!opts.force) {
      const record = path.join(nativeDir, "zig-out", "lib", "libjabr.types");
      // Only a record that still describes an installed library counts.
      const sub = process.platform === "win32" ? "bin" : "lib";
      const installed = libNames().some((n) =>
        fs.existsSync(path.join(nativeDir, "zig-out", sub, n)),
      );
      if (installed && fs.existsSync(record)) {
        let recorded = null;
        try {
          recorded = normalizeTypes(fs.readFileSync(record, "utf8").trim() || "all");
        } catch {
          recorded = null; // an unreadable or invalid record adds nothing
        }
        if (recorded) {
          const merged = new Set([...recorded.split(","), ...types.split(",")]);
          libTypes = TYPE_TAGS.filter((t) => merged.has(t)).join(",");
        }
      }
    }
    run(["build", "lib", `-Dtypes=${libTypes}`], "zig build lib");
    const found = libNames()
      // Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
      .map((name) =>
        path.join(nativeDir, "zig-out", process.platform === "win32" ? "bin" : "lib", name),
      )
      .find((p) => fs.existsSync(p));
    if (!found)
      throw new Error(
        "Zig did not produce a shared libjabr library in native/zig-out/lib (bin on Windows)",
      );
    // Zig keeps a cached library's old mtime when sources were touched but not
    // changed; date it to the build start so the loaders' freshness check holds.
    try {
      fs.utimesSync(found, buildStart, buildStart);
    } catch {
      // Best effort: at worst the next load rebuilds (a Zig cache hit).
    }
    console.log(found);
  }
  if (!opts.libOnly) console.log(wasmTarget);
  return 0;
}

try {
  process.exitCode = main();
} catch (err) {
  console.error(`jabr-build: ${err?.message ?? err}`);
  process.exitCode = 1;
}
