package jabr;

import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

/** Locates libjabr and builds it with Zig when needed. */
final class Loader {
    static final String[] ALL_TAGS = {
        "f16", "f32", "f64", "f80", "f128",
        "c16", "c32", "c64", "c80", "c128"
    };

    private Loader() {}

    static String normalizeTypes(String raw) {
        if (raw == null || raw.trim().isEmpty()) raw = "all";
        List<String> out = new ArrayList<>();
        for (String part : raw.split(",")) {
            String s = part.trim().toLowerCase(Locale.ROOT);
            if (s.isEmpty()) continue;
            if (s.equals("all") || s.equals("*")) {
                for (String t : ALL_TAGS) if (!out.contains(t)) out.add(t);
                continue;
            }
            boolean known = false;
            for (String t : ALL_TAGS) if (t.equals(s)) known = true;
            if (!known) throw new JabrException("unknown scalar type \"" + s + "\" in JABR_TYPES");
            if (!out.contains(s)) out.add(s);
        }
        if (out.isEmpty()) throw new JabrException("JABR_TYPES must list at least one scalar type");
        return String.join(",", out);
    }

    private static boolean envFlag(String name, boolean def) {
        String raw = System.getenv(name);
        if (raw == null) return def;
        String v = raw.trim().toLowerCase(Locale.ROOT);
        if (v.isEmpty()) return def;
        if (v.equals("1") || v.equals("true") || v.equals("yes") || v.equals("on")) return true;
        if (v.equals("0") || v.equals("false") || v.equals("no") || v.equals("off")) return false;
        return def;
    }

    private static List<String> libNames() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        List<String> names = new ArrayList<>();
        if (os.contains("win")) {
            names.add("jabr.dll");
            names.add("libjabr.dll");
        } else if (os.contains("mac")) {
            names.add("libjabr.dylib");
            names.add("libjabr.so");
        } else {
            names.add("libjabr.so");
        }
        return names;
    }

    private static boolean isNativeDir(Path dir) {
        return Files.isRegularFile(dir.resolve("build.zig"));
    }

    private static Path findNativeDir() {
        String env = System.getenv("JABR_NATIVE_DIR");
        if (env != null && !env.isEmpty()) {
            Path p = Paths.get(env);
            if (isNativeDir(p)) return p.toAbsolutePath().normalize();
        }
        List<Path> candidates = new ArrayList<>();
        try {
            Path loc = Paths.get(Loader.class.getProtectionDomain().getCodeSource().getLocation().toURI());
            Path p = Files.isDirectory(loc) ? loc : loc.getParent();
            for (int i = 0; i < 10 && p != null; ++i) {
                if (isNativeDir(p.resolve("native"))) {
                    candidates.add(p.resolve("native"));
                    break;
                }
                if (p.getFileName() != null && p.getFileName().toString().equals("native") && isNativeDir(p)) {
                    candidates.add(p);
                    break;
                }
                p = p.getParent();
            }
        } catch (URISyntaxException | RuntimeException ignored) {
        }
        Path cwd = Paths.get("").toAbsolutePath();
        candidates.add(cwd.resolve("native"));
        candidates.add(cwd.resolve("..").resolve("native"));
        candidates.add(cwd);
        for (Path c : candidates) {
            Path n = c.toAbsolutePath().normalize();
            if (isNativeDir(n)) return n;
        }
        return null;
    }

    private static String findLib(Path dir) {
        for (String name : libNames()) {
            Path p = dir.resolve(name);
            if (Files.isRegularFile(p)) return p.toString();
        }
        return null;
    }

    private static long newestSourceMtime(Path nativeDir) {
        long newest = 0;
        List<Path> paths = new ArrayList<>();
        paths.add(nativeDir.resolve("build.zig"));
        paths.add(nativeDir.resolve("include").resolve("jabr.h"));
        Path src = nativeDir.resolve("src");
        if (Files.isDirectory(src)) {
            try (Stream<Path> stream = Files.walk(src)) {
                stream.filter(p -> Files.isRegularFile(p) && p.toString().endsWith(".zig"))
                      .forEach(paths::add);
            } catch (IOException ignored) {
            }
        }
        for (Path p : paths) {
            try {
                if (Files.isRegularFile(p)) {
                    newest = Math.max(newest, Files.getLastModifiedTime(p).toMillis());
                }
            } catch (IOException ignored) {
            }
        }
        return newest;
    }

    private static boolean usable(Path nativeDir, String lib, String spec, boolean explicitTypes) {
        try {
            Path libPath = Paths.get(lib);
            if (!Files.isRegularFile(libPath)) return false;
            if (explicitTypes) {
                Path marker = libPath.getParent().resolve(".jabr-types");
                if (!Files.isRegularFile(marker)) return false;
                if (!Files.readString(marker).trim().equals(spec)) return false;
            }
            return Files.getLastModifiedTime(libPath).toMillis() >= newestSourceMtime(nativeDir);
        } catch (IOException e) {
            return false;
        }
    }

    private static String buildNative(Path nativeDir, String spec) {
        String zig = System.getenv("JABR_ZIG");
        if (zig == null || zig.isEmpty()) zig = "zig";
        try {
            ProcessBuilder pb = new ProcessBuilder(zig, "build", "lib", "-Dtypes=" + spec);
            pb.directory(nativeDir.toFile());
            pb.redirectErrorStream(true);
            Process proc = pb.start();
            String output = new String(proc.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            int code = proc.waitFor();
            if (code != 0) {
                throw new JabrException("`zig build lib -Dtypes=" + spec + "` failed in " + nativeDir
                        + " (exit " + code + "):\n" + output.trim());
            }
            String lib = findLib(nativeDir.resolve("zig-out").resolve("lib"));
            if (lib == null) {
                throw new JabrException("`zig build lib -Dtypes=" + spec
                        + "` succeeded but did not produce libjabr in "
                        + nativeDir.resolve("zig-out").resolve("lib"));
            }
            Path marker = Paths.get(lib).getParent().resolve(".jabr-types");
            Files.writeString(marker, spec);
            return lib;
        } catch (IOException e) {
            throw new JabrException("could not run Zig (" + zig + "): " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new JabrException("interrupted while running Zig", e);
        }
    }

    static synchronized String ensureLibrary() {
        String env = System.getenv("JABR_LIB");
        if (env != null && !env.trim().isEmpty()) {
            Path p = Paths.get(env.trim());
            if (Files.isDirectory(p)) {
                String found = findLib(p);
                if (found != null) return found;
                throw new JabrException("JABR_LIB=" + env + " does not contain libjabr");
            }
            if (Files.isRegularFile(p)) return p.toAbsolutePath().normalize().toString();
            throw new JabrException("JABR_LIB=" + env + " does not exist");
        }
        Path nativeDir = findNativeDir();
        if (nativeDir == null) {
            throw new JabrException(
                "could not locate Jabr's native/ directory; clone the Jabr repository, "
                + "build `zig build lib` in native/ and set JABR_LIB, or set JABR_NATIVE_DIR");
        }
        String rawTypes = System.getenv("JABR_TYPES");
        boolean explicitTypes = rawTypes != null && !rawTypes.trim().isEmpty();
        String spec = normalizeTypes(rawTypes);
        String lib = findLib(nativeDir.resolve("zig-out").resolve("lib"));
        boolean autoBuild = envFlag("JABR_AUTO_BUILD", true);
        boolean force = envFlag("JABR_REBUILD", false);
        boolean needsBuild = lib == null;
        if (autoBuild && !needsBuild) {
            if (force || !usable(nativeDir, lib, spec, explicitTypes)) needsBuild = true;
        }
        if (autoBuild && needsBuild) {
            try {
                return buildNative(nativeDir, spec);
            } catch (JabrException e) {
                if (lib != null) return lib;
                throw e;
            }
        }
        if (lib != null) return lib;
        throw new JabrException("libjabr was not found in " + nativeDir.resolve("zig-out").resolve("lib")
                + "; build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD");
    }
}
