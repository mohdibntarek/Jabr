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
const types = typesArg
  ? typesArg.slice("--types=".length)
  : process.env.JABR_TYPES || process.env.JABR_ZIG_TYPES || "all";

const zigOnly = flags.has("--zig-only");
const wasiOnly = flags.has("--wasi-only");
const libOnly = flags.has("--lib-only");
const skipZig = flags.has("--skip-zig");

function findZig() {
  const candidates = [process.env.JABR_ZIG, "zig"].filter(Boolean);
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
      `[jabr] found ${rejected.zig} version ${rejected.version}, but Zig 0.17+ is required; ` +
        "set JABR_ZIG to a suitable Zig binary.\n",
    );
  }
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
    const p = path.join(nativeDir, "zig-out", "lib", name);
    if (fs.existsSync(p)) return p;
  }
  return null;
}

async function buildZig() {
  const zigInfo = findZig();
  if (!zigInfo) {
    if (fs.existsSync(wasmTarget) && (libOnly || nativeLibPath() || skipZig || !wasiOnly)) {
      process.stderr.write(
        "[jabr] Zig was not found on PATH; keeping the checked-in/typescript/jabr.wasm " +
          "and any existing native/zig-out/lib/libjabr.*. Install Zig 0.17+ and run `npm run build:zig` " +
          "to rebuild them.\n",
      );
      return;
    }
    throw new Error(
      "Zig 0.17+ is required to build Jabr's WASM/native artifacts. " +
        "Install Zig (or set JABR_ZIG), or provide a prebuilt typescript/jabr.wasm.",
    );
  }
  const [major, minor] = zigInfo.version.split(".").map(Number);
  if (!(major > 0 || (major === 0 && minor >= 17))) {
    process.stderr.write(
      `[jabr] warning: Zig ${zigInfo.version} found; Jabr is developed with Zig 0.17+\n`,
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
    runZig(zigInfo.zig, ["build", "lib", `-Dtypes=${types}`], "zig build lib");
    const lib = nativeLibPath();
    if (!lib) throw new Error("Zig did not produce a shared libjabr library in native/zig-out/lib");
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
