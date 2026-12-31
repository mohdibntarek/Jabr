#!/usr/bin/env node
// Build the Jabr TypeScript package:
//   1. `zig build wasi` -> typescript/jabr.wasm (standalone frontend module)
//   2. `zig build lib`  -> native/zig-out/lib/libjabr.* (backend C ABI library)
//   3. TypeScript declarations + ESM/CJS bundles in typescript/dist.
//
// Flags:
//   --zig-only     only build the wasm and native library with Zig
//   --wasi-only    only build the wasm module with Zig (and copy it)
//   --lib-only     only build the native libjabr library with Zig
//   --skip-zig     only rebuild the JS/TS bundles and declarations
//   --types=...    scalar types passed to Zig (default: all or JABR_TYPES)

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(scriptDir, "..", "..");
const tsDir = path.join(pkgRoot, "typescript");
const nativeDir = path.join(pkgRoot, "native");
const distDir = path.join(tsDir, "dist");
const wasmTarget = path.join(tsDir, "jabr.wasm");

const argv = process.argv.slice(2);
const flags = new Set(argv.filter((a) => a.startsWith("--") && !a.includes("=")));
const typesArg = argv.find((a) => a.startsWith("--types="));
const TYPE_TAGS = ["f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"];

// capi.zig accepts only exact lowercase tags (or "all"): normalize the user's
// list. Tags are separated by commas or whitespace; a blank list means all.
function normalizeTypes(raw) {
  const out = [];
  for (const item of String(raw ?? "").split(/[,\s]+/)) {
    const s = item.toLowerCase();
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
  return out.length ? TYPE_TAGS.filter((t) => out.includes(t)).join(",") : TYPE_TAGS.join(",");
}

const blankToUndefined = (s) => (s && s.trim() ? s : undefined);
// Normalized inside buildZig(), so a bad selection is reported through
// main()'s error handler and never blocks a --skip-zig build.
const requestedTypes = () =>
  normalizeTypes(
    typesArg
      ? typesArg.slice("--types=".length)
      : (blankToUndefined(process.env.JABR_TYPES) ?? blankToUndefined(process.env.JABR_ZIG_TYPES)),
  );

const zigOnly = flags.has("--zig-only");
const wasiOnly = flags.has("--wasi-only");
const libOnly = flags.has("--lib-only");
const skipZig = flags.has("--skip-zig");

function findZig() {
  // An explicitly requested Zig is used or reported, never silently swapped
  // for the `zig` on PATH.
  const explicit = process.env.JABR_ZIG?.trim();
  // Zig later runs inside native/, so a relative path (one with a
  // separator; a bare name is looked up on PATH) is made absolute here.
  const zig = explicit ? (/[\\/]/.test(explicit) ? path.resolve(explicit) : explicit) : "zig";
  const res = spawnSync(zig, ["version"], { encoding: "utf8" });
  if (res.error || res.status !== 0) {
    if (explicit) {
      throw new Error(
        `the requested Zig '${explicit}' (JABR_ZIG) could not be run: ${res.error ? res.error.message : `exit code ${res.status}`}`,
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

function runZig(zig, args, what) {
  process.stderr.write(`[jabr] ${zig} ${args.join(" ")} (${what})\n`);
  const res = spawnSync(zig, args, { cwd: nativeDir, stdio: "inherit" });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`${what} failed with exit code ${res.status}`);
  }
}

function nativeLibPath() {
  const names =
    process.platform === "win32"
      ? ["jabr.dll", "libjabr.dll"]
      : process.platform === "darwin"
        ? ["libjabr.dylib", "libjabr.so"]
        : ["libjabr.so"];
  for (const name of names) {
    // Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
    const p = path.join(nativeDir, "zig-out", process.platform === "win32" ? "bin" : "lib", name);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

async function buildZig() {
  const types = requestedTypes();
  const zigInfo = findZig();
  if (!zigInfo) {
    // Keep existing artifacts only if the ones these flags ask for exist.
    // The default build needs only jabr.wasm (the native backend is optional).
    const have = libOnly ? nativeLibPath() !== null : fs.existsSync(wasmTarget);
    if (have) {
      process.stderr.write(
        `[jabr] Zig was not found; keeping the existing ${libOnly ? "native libjabr" : "typescript/jabr.wasm"}` +
          `${libOnly || wasiOnly ? "" : " and any existing native/zig-out/lib/libjabr.*"}. ` +
          "Install Zig 0.17+ and run `npm run build:zig` to rebuild.\n",
      );
      return;
    }
    throw new Error(
      libOnly
        ? "Zig 0.17+ is required to build the native libjabr (--lib-only), and no built library exists. " +
            "Install Zig (or set JABR_ZIG)."
        : "Zig 0.17+ is required to build Jabr's WASM/native artifacts. " +
            "Install Zig (or set JABR_ZIG), or provide a prebuilt typescript/jabr.wasm.",
    );
  }
  if (!libOnly) {
    runZig(zigInfo.zig, ["build", "wasi", `-Dtypes=${types}`], "zig build wasi");
    const builtWasm = path.join(nativeDir, "zig-out", "lib", "jabr.wasm");
    if (!fs.existsSync(builtWasm)) throw new Error(`Zig did not produce ${builtWasm}`);
    fs.mkdirSync(tsDir, { recursive: true });
    fs.copyFileSync(builtWasm, wasmTarget);
    process.stderr.write(
      `[jabr] copied ${path.relative(pkgRoot, builtWasm)} -> ${path.relative(pkgRoot, wasmTarget)}\n`,
    );
  }
  if (!wasiOnly) {
    const buildStart = new Date();
    // Keep the types the installed library records, so a narrower build never
    // drops types other bindings sharing native/zig-out rely on (as the
    // runtime loaders and jabr-build do).
    let libTypes = types;
    const record = path.join(nativeDir, "zig-out", "lib", "libjabr.types");
    if (nativeLibPath() !== null && fs.existsSync(record)) {
      try {
        libTypes = normalizeTypes(`${types},${fs.readFileSync(record, "utf8").trim() || "all"}`);
      } catch {
        libTypes = types; // an unreadable or invalid record adds nothing
      }
    }
    runZig(zigInfo.zig, ["build", "lib", `-Dtypes=${libTypes}`], "zig build lib");
    const lib = nativeLibPath();
    if (!lib)
      throw new Error(
        "Zig did not produce a shared libjabr library in native/zig-out/lib (bin on Windows)",
      );
    // Zig keeps a cached library's old mtime when sources were touched but not
    // changed; date it to the build start so the loaders' freshness check holds.
    try {
      fs.utimesSync(lib, buildStart, buildStart);
    } catch {
      // Best effort: at worst the next load rebuilds (a Zig cache hit).
    }
    process.stderr.write(`[jabr] built ${path.relative(pkgRoot, lib)}\n`);
  }
}

async function buildTs() {
  // TypeScript declarations.
  const tscJs = path.join(pkgRoot, "node_modules", "typescript", "bin", "tsc");
  if (!fs.existsSync(tscJs)) {
    throw new Error(
      "TypeScript is not installed. Run `npm install` (or your package manager's install) first.",
    );
  }
  fs.mkdirSync(distDir, { recursive: true });
  process.stderr.write("[jabr] emitting declarations with tsc\n");
  let res = spawnSync(
    process.execPath,
    [tscJs, "-p", path.join(tsDir, "tsconfig.json"), "--emitDeclarationOnly", "--outDir", distDir],
    { cwd: pkgRoot, stdio: "inherit" },
  );
  if (res.status !== 0) throw new Error(`tsc failed with exit code ${res.status}`);

  // Bundle ESM and CommonJS builds.
  let esbuild;
  try {
    esbuild = await import("esbuild");
  } catch {
    throw new Error(
      "esbuild is not installed. Run `npm install` (or your package manager's install) first.",
    );
  }
  const common = {
    entryPoints: [path.join(tsDir, "src", "index.ts")],
    bundle: true,
    sourcemap: true,
    target: "es2022",
    logLevel: "info",
  };
  process.stderr.write("[jabr] bundling ESM and CJS builds with esbuild\n");
  await esbuild.build({
    ...common,
    format: "esm",
    platform: "neutral",
    outfile: path.join(distDir, "index.js"),
  });
  await esbuild.build({
    ...common,
    format: "cjs",
    platform: "node",
    outfile: path.join(distDir, "index.cjs"),
  });
}

async function main() {
  if (!skipZig) await buildZig();
  if (!zigOnly && !wasiOnly && !libOnly) await buildTs();
}

main().catch((err) => {
  console.error(`[jabr] build failed: ${err?.message ?? err}`);
  process.exit(1);
});
