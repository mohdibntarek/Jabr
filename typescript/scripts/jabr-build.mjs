#!/usr/bin/env node
// Build/rebuild Jabr's Zig artifacts for the TypeScript/JavaScript package:
//   - standalone WASI module: typescript/jabr.wasm (copy of zig-out/lib/jabr.wasm)
//   - native shared library: native/zig-out/lib/libjabr.* (host architecture)
// Works from an installed package too (needs only Node.js and Zig 0.17+).
//
// Usage:
//   jabr-build [--types all|f32,f64,...] [--zig PATH] [--force]
//              [--wasi-only | --lib-only]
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
const DEFAULT_TYPES = process.env.JABR_TYPES || "all";

function normalizeTypes(types) {
  if (types === undefined || types === null || types === "") types = DEFAULT_TYPES;
  const out = [];
  for (const item of String(types).split(",")) {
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

function findNativeDir() {
  const env = process.env.JABR_NATIVE_DIR;
  if (env && fs.existsSync(path.join(env, "build.zig"))) return path.resolve(env);
  const candidates = [path.join(pkgRoot, "native"), path.resolve(process.cwd(), "native")];
  for (const p of candidates) {
    if (fs.existsSync(path.join(p, "build.zig"))) return p;
  }
  return null;
}

function findZig(requested) {
  const candidates = [requested, process.env.JABR_ZIG, "zig"].filter(Boolean);
  let rejected = null;
  for (const zig of candidates) {
    const res = spawnSync(zig, ["version"], { encoding: "utf8" });
    if (res.status !== 0) continue;
    const version = String(res.stdout || "").trim();
    const [major, minor] = version.split(".").map(Number);
    if (major > 0 || (major === 0 && minor >= 17)) return { zig, version };
    rejected = { zig, version };
  }
  if (rejected) {
    process.stderr.write(
      `[jabr] found ${rejected.zig} version ${rejected.version}, but Zig 0.17+ is required; set JABR_ZIG to a suitable Zig binary.\n`,
    );
  }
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
    force: false,
    types: null,
    zig: null,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--help" || a === "-h") opts.help = true;
    else if (a === "--force" || a === "-f") opts.force = true;
    else if (a === "--wasi-only" || a === "--wasm-only") opts.wasiOnly = true;
    else if (a === "--lib-only" || a === "--native-only") opts.libOnly = true;
    else if (a === "--types") opts.types = argv[++i];
    else if (a.startsWith("--types=")) opts.types = a.slice("--types=".length);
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
      "Usage: jabr-build [--types all|f32,f64,...] [--zig PATH] [--force] [--wasi-only | --lib-only]\n" +
        "Builds the standalone WASI jabr.wasm and native libjabr for the host architecture.",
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
  const verbose = !["0", "false", "no"].includes(
    String(process.env.JABR_VERBOSE ?? "")
      .trim()
      .toLowerCase(),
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
    run(["build", "lib", `-Dtypes=${types}`], "zig build lib");
    const found = libNames()
      .map((name) => path.join(nativeDir, "zig-out", "lib", name))
      .find((p) => fs.existsSync(p));
    if (!found)
      throw new Error("Zig did not produce a shared libjabr library in native/zig-out/lib");
    const markerDir = path.dirname(found);
    try {
      fs.mkdirSync(markerDir, { recursive: true });
      fs.writeFileSync(path.join(markerDir, ".jabr-types"), types);
    } catch {
      // best effort marker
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
