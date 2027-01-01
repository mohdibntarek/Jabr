import Foundation
import CJabrShim

/// Error raised by libjabr or the Swift wrapper.
public struct JabrError: Error, CustomStringConvertible, Equatable {
    public let message: String
    public let status: Int32
    public let info: Int

    public init(message: String, status: Int32 = 4, info: Int = 0) {
        self.message = message
        self.status = status
        self.info = info
    }

    public var isSingular: Bool { status == 5 }
    public var isNotPositiveDefinite: Bool { status == 6 }
    public var isNoConvergence: Bool { status == 7 }
    public var description: String { message }
}

/// BLAS operation flag for transpose/conjugate variants.
public enum Op: Int32 {
    case N = 0
    case T = 1
    case J = 2
    case C = 3
}

internal enum Native {
    static let f64Tag: Int32 = 1
    static let ok: Int32 = 0
    static let invalidArgument: Int32 = 4

    static func i32(_ value: Bool) -> Int32 { value ? 1 : 0 }

    static func check(_ op: String, _ status: Int32, info: Int = 0) throws {
        if status != ok {
            // For JABR_NO_CONVERGENCE (7) info is not a pivot.
            let suffix = status == 7
                ? (info != 0 ? " (no convergence, info \(info))" : " (no convergence)")
                : (info != 0 ? " at pivot \(info)" : "")
            throw JabrError(message: "jabr.\(op): status \(status)\(suffix)", status: status, info: info)
        }
    }

    static func matrixDesc(_ ptr: UnsafeMutableRawPointer?, rows: Int, cols: Int,
                           layout: Int32 = 0) -> jabr_matrix {
        let ld = layout == 0 ? cols : rows
        return jabr_matrix(data: ptr, rows: rows, cols: cols, ld: ld, layout: layout)
    }

    static func vectorDesc(_ ptr: UnsafeMutableRawPointer?, len: Int) -> jabr_vector {
        jabr_vector(data: ptr, len: len, inc: 1)
    }

    static func stringPointer(_ ptr: UnsafePointer<CChar>?) -> String {
        guard let ptr = ptr else { return "" }
        return String(cString: ptr)
    }
}

private let allTags = [
    "f16", "f32", "f64", "f80", "f128",
    "c16", "c32", "c64", "c80", "c128",
]

internal enum Loader {
    private static let lock = NSLock()

    static func normalizeTypes(_ raw: String?) throws -> String {
        var input = raw ?? "all"
        if input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            input = "all"
        }
        var output = [String]()
        // Tags are separated by commas or whitespace, as in the types record.
        for part in input.split(whereSeparator: { $0 == "," || $0.isWhitespace }) {
            let token = part.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if token.isEmpty { continue }
            if token == "all" || token == "*" {
                for t in allTags where !output.contains(t) {
                    output.append(t)
                }
                continue
            }
            guard allTags.contains(token) else {
                throw JabrError(message: "unknown scalar type \"\(token)\" in JABR_TYPES")
            }
            if !output.contains(token) {
                output.append(token)
            }
        }
        if output.isEmpty {
            throw JabrError(message: "JABR_TYPES must list at least one scalar type")
        }
        return output.joined(separator: ",")
    }

    static func env(_ name: String) -> String? {
        // Surrounding whitespace is dropped and a blank value counts as unset.
        guard let raw = ProcessInfo.processInfo.environment[name] else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    static func envFlag(_ name: String, defaultValue: Bool) throws -> Bool {
        guard let raw = env(name) else { return defaultValue }
        switch raw.lowercased() {
        case "1", "true", "yes", "on": return true
        case "0", "false", "no", "off": return false
        // A typo such as "flase" is an error rather than silently ignored.
        default: throw JabrError(message: "\(name)=\"\(raw)\" is not a boolean (use 1/true/yes/on or 0/false/no/off)")
        }
    }

    static func libNames() -> [String] {
        #if os(Windows)
        return ["jabr.dll", "libjabr.dll"]
        #elseif os(macOS)
        return ["libjabr.dylib", "libjabr.so"]
        #else
        return ["libjabr.so"]
        #endif
    }

    /// Whether `url` is Jabr's Zig source directory. Automatic builds run
    /// `zig build` there, which executes build.zig, so an unrelated Zig project
    /// must never qualify.
    static func isNativeDir(_ url: URL) -> Bool {
        ["build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"].allSatisfy {
            FileManager.default.fileExists(atPath: url.appendingPathComponent($0).path)
        }
    }

    // Whether the normalized list built has every tag in want. A library with extra types is still fresh: only a missing type forces a
    // rebuild, so bindings that request different sets (f64-only ones add f64)
    // never rebuild in turn.
    static func coversTypes(_ built: String, _ want: String) -> Bool {
        Set(want.split(separator: ",")).isSubset(of: Set(built.split(separator: ",")))
    }

    static func findLib(in dir: URL) -> URL? {
        for name in libNames() {
            let candidate = dir.appendingPathComponent(name)
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: candidate.path, isDirectory: &isDir) && !isDir.boolValue {
                return candidate
            }
        }
        return nil
    }

    static func findNativeDir() throws -> URL? {
        if let explicit = env("JABR_NATIVE_DIR") {
            let url = URL(fileURLWithPath: explicit).standardizedFileURL
            if isNativeDir(url) { return url }
            // An explicit override is never silently replaced by another tree.
            throw JabrError(message: "JABR_NATIVE_DIR=\(explicit) is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)")
        }
        // Exactly the repository layout: swift/Sources/Jabr/Library.swift ->
        // native/. Never an arbitrary ancestor (a package under /tmp would
        // find a planted /tmp/native) or a relative #filePath, which would be
        // resolved against the working directory.
        let source = #filePath
        let drive = source.dropFirst()  // C:\ or C:/ on Windows
        guard source.hasPrefix("/") || drive.hasPrefix(":\\") || drive.hasPrefix(":/") else { return nil }
        var dir = URL(fileURLWithPath: source).standardizedFileURL.deletingLastPathComponent()
        for name in ["Jabr", "Sources", "swift"] {
            guard dir.lastPathComponent == name else { return nil }
            dir = dir.deletingLastPathComponent()
        }
        let native = dir.appendingPathComponent("native")
        if isNativeDir(native) {
            // #filePath is the build machine's: a package built in
            // C:\src\Jabr or under /tmp finds a native/ tree planted at that
            // path on any machine it runs on. Only one that no other user
            // can replace is used (jabr_trust.c, as the Java loader checks).
            // Room for a resolved path, which is returned when trusted.
            let capacity = 16384
            var why = [CChar](repeating: 0, count: capacity)
            // The file-system representation: URL.path is /C:/... on Windows.
            let untrusted = native.withUnsafeFileSystemRepresentation { path -> Int32 in
                guard let path = path else { return -1 }
                return jabr_swift_untrusted(path, &why, capacity)
            }
            if untrusted != 0 {
                let reason = untrusted < 0 ? "its path has no file-system representation" : String(cString: why)
                throw JabrError(message: "not using the native/ directory \(native.path): \(reason), so someone else could replace libjabr or build.zig there; set JABR_NATIVE_DIR to a Jabr native/ directory only you can write to, or JABR_LIB")
            }
            // The resolved tree that was checked: the path as given may pass
            // through links that could be repointed afterwards.
            return URL(fileURLWithPath: String(cString: why), isDirectory: true)
        }
        // Never the working directory: whoever controls it could plant a
        // native/ tree whose library would be loaded, or whose build.zig
        // `zig build` would run. Set JABR_NATIVE_DIR or JABR_LIB instead.
        return nil
    }

    static func mtime(_ url: URL) -> TimeInterval {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let date = attrs[.modificationDate] as? Date else {
            return 0
        }
        return date.timeIntervalSince1970
    }

    static func newestSourceMtime(_ nativeDir: URL) -> TimeInterval {
        var newest = mtime(nativeDir.appendingPathComponent("build.zig"))
        newest = max(newest, mtime(nativeDir.appendingPathComponent("include").appendingPathComponent("jabr.h")))
        let src = nativeDir.appendingPathComponent("src")
        if let enumerator = FileManager.default.enumerator(at: src, includingPropertiesForKeys: nil) {
            for case let url as URL in enumerator {
                if url.pathExtension == "zig" {
                    newest = max(newest, mtime(url))
                }
            }
        }
        return newest
    }

    // Where `zig build lib` installs the shared library: Zig puts Windows DLLs
    // in zig-out/bin (import libraries stay in zig-out/lib).
    static func builtLibDir(_ nativeDir: URL) -> URL {
        #if os(Windows)
        return nativeDir.appendingPathComponent("zig-out").appendingPathComponent("bin")
        #else
        return nativeDir.appendingPathComponent("zig-out").appendingPathComponent("lib")
        #endif
    }

    /// Zig's types record (always in zig-out/lib; the raw -Dtypes string),
    /// normalized the way capi.zig reads it: tags separated by commas, spaces or
    /// tabs, and an empty record meaning every type. nil when it is unreadable or
    /// invalid.
    static func builtTypes(_ nativeDir: URL) -> String? {
        let marker = nativeDir.appendingPathComponent("zig-out").appendingPathComponent("lib")
            .appendingPathComponent("libjabr.types")
        guard let text = try? String(contentsOf: marker, encoding: .utf8) else { return nil }
        let tags = text.split(whereSeparator: { $0 == "," || $0.isWhitespace }).map(String.init)
        return try? normalizeTypes(tags.joined(separator: ","))
    }

    /// Requested types that the native build's types record lacks.
    static func missingTypes(_ nativeDir: URL, spec: String) -> [String] {
        let built = Set((builtTypes(nativeDir) ?? "").split(separator: ",").map(String.init))
        return spec.split(separator: ",").map(String.init).filter { !built.contains($0) }
    }

    static func usable(nativeDir: URL, lib: URL, required: String) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: lib.path) else { return false }
        guard let built = builtTypes(nativeDir), coversTypes(built, required) else { return false }
        return mtime(lib) >= newestSourceMtime(nativeDir)
    }

    /// The Zig executable: a path is used as given, a bare name is looked up
    /// on PATH (no /usr/bin/env, which Windows lacks).
    static func zigExecutable(_ zig: String) throws -> URL {
        if zig.contains("/") || zig.contains("\\") {
            #if os(Windows)
            // As the shell does, C:\tools\zig\zig names zig.exe.
            if !zig.lowercased().hasSuffix(".exe"), !FileManager.default.fileExists(atPath: zig),
                FileManager.default.fileExists(atPath: zig + ".exe")
            {
                return URL(fileURLWithPath: zig + ".exe")
            }
            #endif
            return URL(fileURLWithPath: zig)
        }
        #if os(Windows)
        let separator: Character = ";"
        let names = zig.lowercased().hasSuffix(".exe") ? [zig] : [zig + ".exe", zig]
        #else
        let separator: Character = ":"
        let names = [zig]
        #endif
        #if os(Windows)
        // Windows variable names are case-insensitive (it is usually "Path").
        let path = ProcessInfo.processInfo.environment.first { $0.key.uppercased() == "PATH" }?.value ?? ""
        #else
        let path = ProcessInfo.processInfo.environment["PATH"] ?? ""
        #endif
        // Only absolute entries are searched, never the current directory
        // (an empty or relative entry), which may hold a planted zig, as in
        // the other bindings. Windows entries may be quoted
        // ("C:\\Program Files\\zig").
        for entry in path.split(separator: separator, omittingEmptySubsequences: false) {
            #if os(Windows)
            let dir = String(entry).trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            let rest = dir.dropFirst()
            guard dir.hasPrefix("\\\\") || rest.hasPrefix(":\\") || rest.hasPrefix(":/") else { continue }
            #else
            let dir = String(entry)
            guard dir.hasPrefix("/") else { continue }
            #endif
            for name in names {
                let candidate = URL(fileURLWithPath: dir).appendingPathComponent(name)
                // isExecutableFile is also true for a searchable directory
                // (e.g. /usr/lib/zig, Zig's std library): require a file.
                var isDir: ObjCBool = false
                if FileManager.default.fileExists(atPath: candidate.path, isDirectory: &isDir),
                   !isDir.boolValue,
                   FileManager.default.isExecutableFile(atPath: candidate.path) {
                    return candidate
                }
            }
        }
        throw JabrError(message: "could not run Zig (\(zig)): not found on PATH; install Zig 0.17+ or set JABR_ZIG")
    }

    /// An explicitly requested Zig (JABR_ZIG) that cannot be found or started.
    /// The loader rethrows its JabrError even when an older library exists,
    /// rather than downgrading it to "using the existing library".
    struct RequestedZigFailure: Error {
        let error: JabrError
    }

    /// The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh
    /// (fetch-zig.ps1 on Windows) reuses the per-user cached copy or downloads
    /// it, verified against the pinned SHA-256, and prints its path. Nil when
    /// JABR_ZIG_DOWNLOAD=0 turns downloading off (zig on PATH is used
    /// instead). The script's messages go straight to stderr.
    static func pinnedZig(_ nativeDir: URL) throws -> String? {
        let tools = nativeDir.appendingPathComponent("tools")
        let process = Process()
        #if os(Windows)
        let script = tools.appendingPathComponent("fetch-zig.ps1")
        // By its full path: a bare name could resolve to a planted
        // powershell.exe in the current directory.
        // Windows variable names are case-insensitive.
        guard let root = ProcessInfo.processInfo.environment.first(where: { $0.key.uppercased() == "SYSTEMROOT" })?.value, !root.isEmpty else {
            throw JabrError(message: "SystemRoot is not set, so PowerShell (which runs \(script.path)) cannot be found; set JABR_ZIG to a Zig 0.17+ binary")
        }
        process.executableURL = URL(fileURLWithPath: root + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
        process.arguments = ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script.path]
        #else
        let script = tools.appendingPathComponent("fetch-zig.sh")
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = [script.path]
        #endif
        guard FileManager.default.fileExists(atPath: script.path) else {
            throw JabrError(message: "\(script.path), which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary")
        }
        let pipe = Pipe()
        process.standardOutput = pipe
        // No stdin: Windows PowerShell can wait forever on one that stays open.
        process.standardInput = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            throw JabrError(message: "could not run \(script.path): \(error.localizedDescription)")
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        // terminationStatus is the signal number for a killed script, so only
        // a normal exit can mean "downloading is off" (3) or success (0).
        let exited = process.terminationReason == .exit
        if exited && process.terminationStatus == 3 { return nil }
        let out = (String(data: data, encoding: .utf8) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let path = (out.split(whereSeparator: { $0 == "\n" || $0 == "\r" }).last.map(String.init) ?? "")
            .trimmingCharacters(in: .whitespaces)
        if !exited || process.terminationStatus != 0 || path.isEmpty {
            throw JabrError(message: "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use zig on PATH")
        }
        // fetch-zig always prints an absolute path; anything else is not run.
        #if os(Windows)
        // C:\... or a UNC path (\\server\share\...).
        let rest = path.dropFirst()
        let absolute = path.hasPrefix("\\\\") || rest.hasPrefix(":\\") || rest.hasPrefix(":/")
        #else
        let absolute = path.hasPrefix("/")
        #endif
        guard absolute else {
            throw JabrError(message: "\(script.path) printed \"\(path)\", not an absolute Zig path")
        }
        return path
    }

    static func buildNative(_ nativeDir: URL, spec: String) throws -> URL {
        let requested = env("JABR_ZIG") != nil
        // By default the pinned Zig release, so the build uses the Zig version
        // Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses zig on PATH.
        let zig = try env("JABR_ZIG") ?? pinnedZig(nativeDir) ?? "zig"
        let buildStart = Date()
        let process = Process()
        do {
            process.executableURL = try zigExecutable(zig)
        } catch let error as JabrError where requested {
            throw RequestedZigFailure(error: error)
        }
        process.arguments = ["build", "lib", "-Dtypes=\(spec)"]
        process.currentDirectoryURL = nativeDir
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do {
            try process.run()
        } catch {
            // Zig did not start at all (as opposed to a failed build).
            let failure = JabrError(message: "could not run Zig (\(zig)): \(error.localizedDescription)")
            if requested { throw RequestedZigFailure(error: failure) }
            throw failure
        }
        let outputData = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let output = String(data: outputData, encoding: .utf8) ?? ""
        if process.terminationStatus != 0 {
            throw JabrError(message: "`zig build lib -Dtypes=\(spec)` failed in \(nativeDir.path) (exit \(process.terminationStatus)):\n\(output.trimmingCharacters(in: .whitespacesAndNewlines))")
        }
        let outDir = builtLibDir(nativeDir)
        guard let lib = findLib(in: outDir) else {
            throw JabrError(message: "`zig build lib -Dtypes=\(spec)` succeeded but did not produce libjabr in \(outDir.path)")
        }
        // Zig keeps a cached library's old mtime when sources were touched but
        // not changed; date the library to the build start (not now), so a source
        // saved during the build still looks newer and triggers the next rebuild.
        try? FileManager.default.setAttributes([.modificationDate: buildStart], ofItemAtPath: lib.path)
        return lib
    }

    /// Runs `body` holding the cross-process build lock that every Jabr
    /// binding takes around checking and building the library: an exclusive
    /// lock on byte 0 of `<prefix>/.jabr-build.lock` (an fcntl record lock, or
    /// LockFileEx on Windows; see jabr_swift_build_lock). It waits without a
    /// timeout, as the OS drops the lock when its holder exits. Such locks
    /// belong to the process, so ensureLibrary's `lock` serializes threads.
    static func withBuildLock<T>(_ prefix: URL, _ body: () throws -> T) throws -> T {
        do {
            try FileManager.default.createDirectory(at: prefix, withIntermediateDirectories: true)
        } catch {
            throw JabrError(message: "could not create \(prefix.path) for the build lock: \(error.localizedDescription)")
        }
        var handle: Int = 0
        guard prefix.path.withCString({ jabr_swift_build_lock($0, &handle) }) == 0 else {
            throw JabrError(message: Native.stringPointer(jabr_swift_last_error()))
        }
        defer { jabr_swift_build_unlock(handle) }
        return try body()
    }

    static func ensureLibrary() throws {
        lock.lock()
        defer { lock.unlock() }
        if jabr_swift_library_loaded() != 0 { return }

        let explicitLib = env("JABR_LIB")
        let path: String
        if let explicitLib = explicitLib {
            let url = URL(fileURLWithPath: explicitLib).standardizedFileURL
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) {
                if isDir.boolValue {
                    guard let found = findLib(in: url) else {
                        throw JabrError(message: "JABR_LIB=\(explicitLib) does not contain libjabr")
                    }
                    path = found.path
                } else {
                    path = url.path
                }
            } else {
                throw JabrError(message: "JABR_LIB=\(explicitLib) does not exist")
            }
        } else {
            guard let nativeDir = try findNativeDir() else {
                throw JabrError(message: "could not locate Jabr's native/ directory; clone the Jabr repository, build `zig build lib` in native/ and set JABR_LIB, or set JABR_NATIVE_DIR")
            }
            let rawTypes = env("JABR_TYPES")
            // A blank JABR_TYPES counts as unset (all types), as in the other bindings.
            let explicitTypes = !(rawTypes?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            var spec = try normalizeTypes(rawTypes)
            // These bindings call only jabr_f64_*, so f64 is always built (as R adds f64 and c64).
            if !spec.split(separator: ",").contains("f64") { spec += ",f64" }
            // The types the existing library must export: the explicit request,
            // or f64 alone (another binding may have built it without f64).
            let required = explicitTypes ? spec : "f64"
            let need = explicitTypes ? "JABR_TYPES=\(spec)" : "f64 (the only type the Swift bindings use)"
            let libDir = builtLibDir(nativeDir)
            var lib = findLib(in: libDir)
            let autoBuild = try envFlag("JABR_AUTO_BUILD", defaultValue: true)
            let force = try envFlag("JABR_REBUILD", defaultValue: false)
            var needsBuild = lib == nil
            if autoBuild && !needsBuild {
                if force || !usable(nativeDir: nativeDir, lib: lib!, required: required) {
                    needsBuild = true
                }
            }
            if autoBuild && needsBuild {
                // Held until the library is built and dated, so another process
                // never builds in between or loads a library from another build.
                lib = try withBuildLock(nativeDir.appendingPathComponent("zig-out")) { () throws -> URL in
                    // Checked again under the lock: another process may have
                    // just built what is needed, and the types record may have
                    // changed.
                    let current = findLib(in: libDir)
                    if let current = current, !force, usable(nativeDir: nativeDir, lib: current, required: required) {
                        return current
                    }
                    // Keep every type the existing library exports, so a rebuild
                    // never drops types another binding sharing native/ relies on.
                    var buildSpec = spec
                    if current != nil, let built = builtTypes(nativeDir) {
                        buildSpec = try normalizeTypes(built + "," + spec)
                    }
                    do {
                        return try buildNative(nativeDir, spec: buildSpec)
                    } catch let failure as RequestedZigFailure {
                        throw failure.error
                    } catch {
                        guard let existing = current else { throw error }
                        // A needed rebuild that fails is an error, never a reason to
                        // run the existing, older library; JABR_AUTO_BUILD=0 uses it
                        // as is.
                        throw JabrError(message: "rebuilding \(existing.path) failed (set JABR_AUTO_BUILD=0 to use the existing library as is): \(error)")
                    }
                }
            }
            guard let resolved = lib else {
                throw JabrError(message: "libjabr was not found in \(libDir.path); build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD")
            }
            // Also when automatic builds are off: a library lacking a
            // required type is reported at load time. A library with no types
            // record and no JABR_TYPES request is used as is (as in the C++,
            // Go and Rust loaders): binding its f64 functions fails loudly if
            // they are absent.
            let missing = explicitTypes || builtTypes(nativeDir) != nil
                ? missingTypes(nativeDir, spec: required) : []
            if !missing.isEmpty {
                throw JabrError(message: "\(resolved.path) was not built for \(need) (missing \(missing.joined(separator: ","))); rebuild it with `zig build lib -Dtypes=\(spec)` in native/ or enable JABR_AUTO_BUILD")
            }
            path = resolved.path
        }

        let rc = path.withCString { jabr_swift_load($0) }
        if rc != 0 {
            let message = Native.stringPointer(jabr_swift_last_error())
            throw JabrError(message: "could not load \(path): \(message)")
        }
        let version = jabr_swift_version()
        if version != 4 {
            // Close it, so later calls do not use it and a retry after a
            // rebuild opens the new library.
            jabr_swift_unload()
            throw JabrError(message: "\(path) has ABI version \(version); expected 4")
        }
    }
}

/// Library information for the Jabr Swift wrapper.
public enum JabrInfo {
    public static func load() throws {
        try Loader.ensureLibrary()
    }

    public static var isLoaded: Bool {
        jabr_swift_library_loaded() != 0
    }

    public static func version() throws -> Int32 {
        try Loader.ensureLibrary()
        return jabr_swift_version()
    }

    public static func hasType(_ tag: String) throws -> Bool {
        try Loader.ensureLibrary()
        return tag.withCString { jabr_swift_has_type($0) != 0 }
    }

    public static func availableTags() throws -> [String] {
        try Loader.ensureLibrary()
        return allTags.filter { tag in
            tag.withCString { jabr_swift_has_type($0) != 0 }
        }
    }

    public static func scalarSize(_ tag: String) throws -> Int {
        try Loader.ensureLibrary()
        let n = tag.withCString { Int(jabr_swift_scalar_size($0)) }
        if n == 0 {
            throw JabrError(message: "unknown scalar type \"\(tag)\"")
        }
        return n
    }

    public static func scalarAlign(_ tag: String) throws -> Int {
        try Loader.ensureLibrary()
        let n = tag.withCString { Int(jabr_swift_scalar_align($0)) }
        if n == 0 {
            throw JabrError(message: "unknown scalar type \"\(tag)\"")
        }
        return n
    }
}
