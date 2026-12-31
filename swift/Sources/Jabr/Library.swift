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
        for part in input.split(separator: ",", omittingEmptySubsequences: false) {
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
        guard let value = ProcessInfo.processInfo.environment[name], !value.isEmpty else {
            return nil
        }
        return value
    }

    static func envFlag(_ name: String, defaultValue: Bool) -> Bool {
        guard let raw = env(name) else { return defaultValue }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "1", "true", "yes", "on": return true
        case "0", "false", "no", "off": return false
        default: return defaultValue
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

    static func isNativeDir(_ url: URL) -> Bool {
        let buildZig = url.appendingPathComponent("build.zig")
        return FileManager.default.fileExists(atPath: buildZig.path)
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

    static func findNativeDir() -> URL? {
        if let explicit = env("JABR_NATIVE_DIR") {
            let url = URL(fileURLWithPath: explicit).standardizedFileURL
            if isNativeDir(url) { return url }
        }
        let fm = FileManager.default
        func ascend(from start: URL) -> URL? {
            var dir = start.standardizedFileURL
            for _ in 0..<12 {
                if isNativeDir(dir) { return dir }
                let nested = dir.appendingPathComponent("native")
                if isNativeDir(nested) { return nested }
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
            return nil
        }
        let sourceDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        if let found = ascend(from: sourceDir) { return found }
        if let found = ascend(from: URL(fileURLWithPath: fm.currentDirectoryPath)) { return found }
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

    static func usable(nativeDir: URL, lib: URL, spec: String, explicitTypes: Bool) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: lib.path) else { return false }
        if explicitTypes {
            let marker = lib.deletingLastPathComponent().appendingPathComponent(".jabr-types")
            guard let text = try? String(contentsOf: marker, encoding: .utf8) else { return false }
            if text.trimmingCharacters(in: .whitespacesAndNewlines) != spec { return false }
        }
        return mtime(lib) >= newestSourceMtime(nativeDir)
    }

    static func buildNative(_ nativeDir: URL, spec: String) throws -> URL {
        let zig = env("JABR_ZIG") ?? "zig"
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [zig, "build", "lib", "-Dtypes=\(spec)"]
        process.currentDirectoryURL = nativeDir
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do {
            try process.run()
        } catch {
            throw JabrError(message: "could not run Zig (\(zig)): \(error.localizedDescription)")
        }
        let outputData = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let output = String(data: outputData, encoding: .utf8) ?? ""
        if process.terminationStatus != 0 {
            throw JabrError(message: "`zig build lib -Dtypes=\(spec)` failed in \(nativeDir.path) (exit \(process.terminationStatus)):\n\(output.trimmingCharacters(in: .whitespacesAndNewlines))")
        }
        let outDir = nativeDir.appendingPathComponent("zig-out").appendingPathComponent("lib")
        guard let lib = findLib(in: outDir) else {
            throw JabrError(message: "`zig build lib -Dtypes=\(spec)` succeeded but did not produce libjabr in \(outDir.path)")
        }
        let marker = lib.deletingLastPathComponent().appendingPathComponent(".jabr-types")
        try? (spec + "\n").write(to: marker, atomically: true, encoding: .utf8)
        return lib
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
            guard let nativeDir = findNativeDir() else {
                throw JabrError(message: "could not locate Jabr's native/ directory; clone the Jabr repository, build `zig build lib` in native/ and set JABR_LIB, or set JABR_NATIVE_DIR")
            }
            let rawTypes = env("JABR_TYPES")
            let explicitTypes = rawTypes != nil
            let spec = try normalizeTypes(rawTypes)
            let libDir = nativeDir.appendingPathComponent("zig-out").appendingPathComponent("lib")
            var lib = findLib(in: libDir)
            let autoBuild = envFlag("JABR_AUTO_BUILD", defaultValue: true)
            let force = envFlag("JABR_REBUILD", defaultValue: false)
            var needsBuild = lib == nil
            if autoBuild && !needsBuild {
                if force || !usable(nativeDir: nativeDir, lib: lib!, spec: spec, explicitTypes: explicitTypes) {
                    needsBuild = true
                }
            }
            if autoBuild && needsBuild {
                do {
                    lib = try buildNative(nativeDir, spec: spec)
                } catch {
                    if lib == nil { throw error }
                }
            }
            guard let resolved = lib else {
                throw JabrError(message: "libjabr was not found in \(libDir.path); build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD")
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
