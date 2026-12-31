#!/usr/bin/env node
// npm postinstall: build the native libjabr when the package is installed,
// so the backend is ready on first use. It loads the native backend once,
// which builds libjabr when it is missing or older than its sources, with the
// pinned Zig release (downloaded once into the user cache and verified against
// its SHA-256) unless JABR_ZIG names another Zig. Nothing beyond Node.js is
// needed.
//
// Skipped when JABR_AUTO_BUILD=0 or when Koffi (the optional native FFI
// dependency) is not installed; the WASM module needs no build. A build that
// fails fails the install.

const raw = String(process.env.JABR_AUTO_BUILD ?? "")
  .trim()
  .toLowerCase();
if (["0", "false", "no", "off"].includes(raw)) {
  process.stderr.write(
    "[jabr] JABR_AUTO_BUILD=0: not building the native libjabr at install time.\n",
  );
  process.exit(0);
}
if (!["", "1", "true", "yes", "on"].includes(raw)) {
  process.stderr.write(
    `[jabr] JABR_AUTO_BUILD=${JSON.stringify(process.env.JABR_AUTO_BUILD)} is not a boolean (use 1/true/yes/on or 0/false/no/off)\n`,
  );
  process.exit(1);
}

try {
  await import("koffi");
} catch {
  process.stderr.write(
    "[jabr] Koffi is not installed, so the native backend cannot be used; skipping the native build " +
      "(the bundled WASM module needs none).\n",
  );
  process.exit(0);
}

const { loadJabr } = await import("../dist/index.js");
try {
  await loadJabr({ target: "backend" });
} catch (err) {
  process.stderr.write(`[jabr] building the native libjabr failed: ${err?.message ?? err}\n`);
  process.stderr.write("[jabr] Set JABR_AUTO_BUILD=0 to install without building it.\n");
  process.exit(1);
}
process.stderr.write("[jabr] native libjabr is ready.\n");
