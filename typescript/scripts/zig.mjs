// Zig lookup shared by build.mjs and jabr-build.mjs.
//
// An explicit Zig (--zig or JABR_ZIG) is used as given, or reported. By
// default the Zig release pinned in native/tools/zig-pins.txt is used:
// native/tools/fetch-zig.sh (fetch-zig.ps1 on Windows) reuses the per-user
// cached copy or downloads it, verified against the pinned SHA-256, so
// installing Jabr needs nothing beyond Node.js. JABR_ZIG_DOWNLOAD=0 uses
// `zig` on PATH instead.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

// On Windows, a bare command name looked up on PATH only (absolute entries),
// or null when none has it: Node (libuv) would otherwise look in the current
// directory first, which may hold a planted zig.exe. Elsewhere the name is
// returned as is (the OS searches PATH).
function commandPath(name) {
  if (process.platform !== "win32" || /[\\/]/.test(name)) return name;
  const exts = /\.[^.]+$/.test(name) ? [""] : [".exe", ".com"];
  for (const raw of String(process.env.PATH ?? "").split(";")) {
    const dir = raw.trim().replace(/^"(.*)"$/, "$1");
    if (!dir || !path.win32.isAbsolute(dir)) continue;
    for (const ext of exts) {
      const p = path.win32.join(dir, name + ext);
      try {
        if (fs.statSync(p).isFile()) return p;
      } catch {
        // not here
      }
    }
  }
  return null;
}

function zigVersion(zig) {
  const res = spawnSync(zig, ["version"], { encoding: "utf8" });
  if (res.error || res.status !== 0)
    return { error: res.error ? res.error.message : `exit code ${res.status}` };
  return { version: String(res.stdout || "").trim() };
}

function supported(version) {
  const [major, minor] = version.split(".").map(Number);
  return major > 0 || (major === 0 && minor >= 17);
}

// Windows PowerShell by its full path: a bare `powershell` is also looked up
// in the current directory, which may hold a planted one.
function powershellPath() {
  const root = process.env.SystemRoot ?? process.env.windir;
  if (!root) {
    throw new Error(
      "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary",
    );
  }
  return path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
}

/** The pinned Zig's path, or null when JABR_ZIG_DOWNLOAD=0. Throws on failure. */
export function pinnedZig(nativeDir) {
  const win = process.platform === "win32";
  const script = path.join(nativeDir, "tools", win ? "fetch-zig.ps1" : "fetch-zig.sh");
  if (!fs.existsSync(script)) {
    throw new Error(
      `${script}, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary`,
    );
  }
  // The script's progress and error messages go straight to stderr.
  const res = win
    ? spawnSync(
        powershellPath(),
        ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script],
        {
          stdio: ["ignore", "pipe", "inherit"],
          encoding: "utf8",
        },
      )
    : spawnSync("sh", [script], { stdio: ["ignore", "pipe", "inherit"], encoding: "utf8" });
  if (res.error) throw new Error(`could not run ${script}: ${res.error.message}`);
  if (res.status === 3) return null;
  const lines = String(res.stdout || "")
    .trim()
    .split(/\r?\n/);
  const found = lines[lines.length - 1]?.trim();
  if (res.status !== 0 || !found) {
    throw new Error(
      "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, " +
        "or JABR_ZIG_DOWNLOAD=0 to use `zig` on PATH",
    );
  }
  // fetch-zig always prints an absolute path; anything else is not run.
  if (!path.isAbsolute(found)) {
    throw new Error(`${script} printed ${JSON.stringify(found)}, not an absolute Zig path`);
  }
  return found;
}

/**
 * `{ zig, version }` for the Zig to build with, or null when downloading is
 * off (JABR_ZIG_DOWNLOAD=0) and no usable `zig` is on PATH.
 */
export function findZig(requested, nativeDir) {
  // An explicitly requested Zig is used or reported, never silently swapped
  // for another one.
  const explicit = requested || process.env.JABR_ZIG?.trim();
  if (explicit) {
    // Zig later runs inside native/, so a relative path (one with a
    // separator; a bare name is looked up on PATH) is made absolute here.
    const zig = /[\\/]/.test(explicit) ? path.resolve(explicit) : commandPath(explicit);
    if (!zig)
      throw new Error(`the requested Zig '${explicit}' (--zig/JABR_ZIG) was not found on PATH`);
    const v = zigVersion(zig);
    if (v.error)
      throw new Error(
        `the requested Zig '${explicit}' (--zig/JABR_ZIG) could not be run: ${v.error}`,
      );
    if (!supported(v.version))
      throw new Error(
        `the requested Zig ${zig} is version ${v.version}, but Zig 0.17+ is required`,
      );
    return { zig, version: v.version };
  }
  const pinned = pinnedZig(nativeDir);
  if (pinned) {
    const v = zigVersion(pinned);
    if (v.error) throw new Error(`the pinned Zig ${pinned} could not be run: ${v.error}`);
    return { zig: pinned, version: v.version };
  }
  const zig = commandPath("zig");
  if (!zig) return null;
  const v = zigVersion(zig);
  if (v.error) return null;
  if (supported(v.version)) return { zig, version: v.version };
  process.stderr.write(
    `[jabr] found zig version ${v.version} on PATH, but Zig 0.17+ is required.\n`,
  );
  return null;
}
