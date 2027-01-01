package jabr;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;
import java.net.URISyntaxException;
import java.nio.channels.FileChannel;
import java.nio.channels.OverlappingFileLockException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.OpenOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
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
        // Tags are separated by commas or whitespace, as in the types record.
        for (String part : raw.split("[,\\s]+")) {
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
        // A typo such as "flase" is an error rather than silently ignored.
        throw new JabrException(name + "=\"" + raw + "\" is not a boolean (use 1/true/yes/on or 0/false/no/off)");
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

    /**
     * Whether {@code dir} is Jabr's Zig source directory. Automatic builds run
     * {@code zig build} there, which executes build.zig, so an unrelated Zig
     * project must never qualify.
     */
    private static boolean isNativeDir(Path dir) {
        return Files.isRegularFile(dir.resolve("build.zig"))
                && Files.isRegularFile(dir.resolve("include").resolve("jabr.h"))
                && Files.isRegularFile(dir.resolve("src").resolve("capi.zig"))
                && Files.isRegularFile(dir.resolve("src").resolve("jabr.zig"));
    }

    // Zig's types record (the raw -Dtypes string), normalized the way capi.zig
    // reads it: tags separated by commas, spaces or tabs, and an empty record
    // meaning every type. null when it is unreadable or invalid.
    private static String builtTypes(Path nativeDir) {
        try {
            String record = Files.readString(nativeDir.resolve("zig-out").resolve("lib").resolve("libjabr.types"));
            String tags = String.join(",", record.trim().split("[,\\s]+"));
            return normalizeTypes(tags);
        } catch (IOException | JabrException e) {
            return null;
        }
    }

    // Whether Zig's types record is missing, invalid, or lacks a type in spec.
    private static boolean lacksTypes(Path nativeDir, String spec) {
        String record = builtTypes(nativeDir);
        if (record == null) return true;
        List<String> built = List.of(record.split(","));
        for (String t : spec.split(",")) if (!built.contains(t)) return true;
        return false;
    }

    // Whether the normalized list built has every tag in want. A library with extra types is still fresh: only a missing type forces a
    // rebuild, so bindings that request different sets (f64-only ones add f64)
    // never rebuild in turn.
    private static boolean coversTypes(String built, String want) {
        return List.of(built.split(",")).containsAll(List.of(want.split(",")));
    }

    private static Path findNativeDir() {
        String env = System.getenv("JABR_NATIVE_DIR");
        // A blank value counts as unset, as in the other loaders.
        if (env != null && !env.trim().isEmpty()) {
            Path p = Paths.get(env.trim());
            if (isNativeDir(p)) return p.toAbsolutePath().normalize();
            // An explicit override is never silently replaced by another tree.
            throw new JabrException("JABR_NATIVE_DIR=" + p.toAbsolutePath().normalize()
                    + " is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)");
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
        // Running from inside native/ itself (isNativeDir checks every Jabr
        // file, so an unrelated Zig project never qualifies).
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
            // Absolute, so the loader never searches its own paths for it.
            if (Files.isRegularFile(p)) return p.toAbsolutePath().normalize().toString();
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

    // Where `zig build lib` installs the shared library: Zig puts Windows DLLs
    // in zig-out/bin (import libraries stay in zig-out/lib).
    private static Path builtLibDir(Path nativeDir) {
        boolean windows = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
        return nativeDir.resolve("zig-out").resolve(windows ? "bin" : "lib");
    }

    private static boolean usable(Path nativeDir, String lib, String required) {
        try {
            Path libPath = Paths.get(lib);
            if (!Files.isRegularFile(libPath)) return false;
            // Zig records the -Dtypes selection in zig-out/lib on every platform.
            String built = builtTypes(nativeDir);
            if (built == null || !coversTypes(built, required)) return false;
            return Files.getLastModifiedTime(libPath).toMillis() >= newestSourceMtime(nativeDir);
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * An explicitly requested Zig (JABR_ZIG) that cannot be used. Unlike other build failures it is
     * never downgraded to "using the existing library": the user asked for that Zig.
     */
    static final class RequestedZigException extends JabrException {
        RequestedZigException(String message, Throwable cause) {
            super(message, cause);
        }
    }

    /**
     * Windows PowerShell by its full path: a bare {@code powershell} is also
     * looked up in the current directory, which may hold a planted one.
     */
    private static String powershell() {
        String root = System.getenv("SystemRoot");
        if (root == null || root.isBlank()) {
            throw new JabrException("SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary");
        }
        Path ps = Path.of(root.trim(), "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
        // A relative path would be looked up from the current directory.
        if (!ps.isAbsolute() || !Files.isRegularFile(ps)) {
            throw new JabrException(ps + " (which runs fetch-zig.ps1) was not found; set JABR_ZIG to a Zig 0.17+ binary");
        }
        return ps.toString();
    }

    /**
     * The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh (fetch-zig.ps1 on Windows)
     * reuses the per-user cached copy or downloads it, verified against the pinned SHA-256, and
     * prints its path. Null when JABR_ZIG_DOWNLOAD=0 turns downloading off ({@code zig} on PATH is
     * used instead). The script's messages go straight to stderr.
     */
    private static String pinnedZig(Path nativeDir) {
        // Read here rather than taken from the script's exit status 3, which another failure could
        // also produce; an invalid value is an error.
        if (!envFlag("JABR_ZIG_DOWNLOAD", true)) return null;
        boolean windows = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).startsWith("windows");
        Path script = nativeDir.resolve("tools").resolve(windows ? "fetch-zig.ps1" : "fetch-zig.sh");
        if (!Files.isRegularFile(script)) {
            throw new JabrException(script + ", which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary");
        }
        ProcessBuilder pb = windows
                ? new ProcessBuilder(powershell(), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                        "-File", script.toString())
                : new ProcessBuilder("/bin/sh", script.toString());
        pb.redirectError(ProcessBuilder.Redirect.INHERIT);
        // No stdin: ProcessBuilder's default is a pipe that stays open, on
        // which Windows PowerShell can wait forever.
        pb.redirectInput(ProcessBuilder.Redirect.from(new java.io.File(windows ? "NUL" : "/dev/null")));
        try {
            Process proc = pb.start();
            String out = new String(proc.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim();
            int code = proc.waitFor();
            String[] lines = out.split("\\R");
            String path = lines[lines.length - 1].trim();
            // Downloads are on (checked above), so any nonzero status, 3 included, is a failure.
            if (code != 0 || path.isEmpty()) {
                throw new JabrException("getting the pinned Zig failed (see the fetch-zig messages above); set "
                        + "JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use zig on PATH");
            }
            // Run from native/, so a relative path would name another file.
            Path p;
            try {
                p = Path.of(path);
            } catch (java.nio.file.InvalidPathException e) {
                p = null;
            }
            if (p == null || !p.isAbsolute() || !Files.isRegularFile(p)) {
                throw new JabrException("fetch-zig printed " + path + ", which is not an absolute path to a file");
            }
            return path;
        } catch (IOException e) {
            throw new JabrException("could not run " + script + ": " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new JabrException("interrupted while getting the pinned Zig", e);
        }
    }

    /**
     * A bare command ({@code zig}) on PATH, as an absolute path, or null. On Windows, starting a bare name would also look in
     * the JDK's and the current directory, which may hold a planted zig.exe; relative PATH entries
     * (an empty one means the current directory) are skipped for the same reason.
     */
    private static String onPath(String command) {
        boolean windows = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).startsWith("windows");
        // On Windows name.exe, as a shell finds it (also for a name such as zig-0.17, whose ".17"
        // is no program extension); a name ending in a program extension is also tried as given.
        List<String> names = new ArrayList<>();
        if (windows) {
            int dot = command.lastIndexOf('.');
            String ext = dot < 0 ? "" : command.substring(dot).toLowerCase(Locale.ROOT);
            if (!ext.equals(".exe")) names.add(command + ".exe");
            if (List.of(".exe", ".com", ".bat", ".cmd").contains(ext)) names.add(command);
        } else {
            names.add(command);
        }
        String path = System.getenv("PATH");
        if (path != null) {
            for (String dir : path.split(java.util.regex.Pattern.quote(java.io.File.pathSeparator))) {
                String d = windows ? dir.trim().replace("\"", "") : dir;
                if (d.isEmpty()) continue;
                for (String name : names) {
                    Path candidate;
                    try {
                        Path base = Path.of(d);
                        if (!base.isAbsolute()) break;
                        candidate = base.resolve(name);
                    } catch (java.nio.file.InvalidPathException e) {
                        break;
                    }
                    if (Files.isRegularFile(candidate) && Files.isExecutable(candidate)) return candidate.toString();
                }
            }
        }
        return null;
    }

    private static String buildNative(Path nativeDir, String spec) {
        String zig = System.getenv("JABR_ZIG");
        zig = zig == null ? "" : zig.trim();
        final boolean requested = !zig.isEmpty();
        if (!requested) {
            // By default the pinned Zig release, so the build uses the Zig version Jabr is
            // tested with; JABR_ZIG_DOWNLOAD=0 uses zig on PATH.
            String pinned = pinnedZig(nativeDir);
            zig = pinned != null ? pinned : onPath("zig");
            if (zig == null) {
                throw new JabrException("JABR_ZIG_DOWNLOAD=0 turns off downloading the pinned Zig, and no zig is on "
                        + "PATH; install Zig 0.17+ or set JABR_ZIG");
            }
        } else if (zig.indexOf('/') < 0 && zig.indexOf('\\') < 0) {
            // A bare name, looked up like the default zig (not in the current directory).
            String found = onPath(zig);
            if (found == null) {
                throw new RequestedZigException("the requested Zig " + zig + " (JABR_ZIG) was not found on PATH", null);
            }
            zig = found;
        }
        // Zig runs inside native/, so a relative path (one with a separator)
        // is made absolute here first.
        if (requested && (zig.indexOf('/') >= 0 || zig.indexOf('\\') >= 0)) {
            try {
                zig = Paths.get(zig).toAbsolutePath().toString();
            } catch (java.nio.file.InvalidPathException e) {
                throw new RequestedZigException("JABR_ZIG=" + zig + " is not a valid path: " + e.getMessage(), e);
            }
            // As a shell does, C:\zig\zig-0.17 also means zig-0.17.exe.
            boolean windows = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).startsWith("windows");
            if (windows && !Files.isRegularFile(Path.of(zig)) && Files.isRegularFile(Path.of(zig + ".exe"))) {
                zig = zig + ".exe";
            }
        }
        try {
            long buildStart = System.currentTimeMillis();
            ProcessBuilder pb = new ProcessBuilder(zig, "build", "lib", "-Dtypes=" + spec);
            pb.directory(nativeDir.toFile());
            pb.redirectErrorStream(true);
            Process proc;
            try {
                proc = pb.start();
            } catch (IOException e) {
                // Zig did not start at all (as opposed to a failed build).
                if (requested) {
                    throw new RequestedZigException(
                            "could not run the requested Zig " + zig + " (JABR_ZIG): " + e.getMessage(), e);
                }
                throw e;
            }
            String output = new String(proc.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            int code = proc.waitFor();
            if (code != 0) {
                throw new JabrException("`zig build lib -Dtypes=" + spec + "` failed in " + nativeDir
                        + " (exit " + code + "):\n" + output.trim());
            }
            String lib = findLib(builtLibDir(nativeDir));
            if (lib == null) {
                throw new JabrException("`zig build lib -Dtypes=" + spec
                        + "` succeeded but did not produce libjabr in "
                        + builtLibDir(nativeDir));
            }
            // Zig keeps a cached library's old mtime when sources were touched but
            // not changed; date the library to the build start (not now), so a source
            // saved during the build still looks newer and triggers the next rebuild.
            try {
                Files.setLastModifiedTime(Path.of(lib), java.nio.file.attribute.FileTime.fromMillis(buildStart));
            } catch (IOException | SecurityException ignored) {
                // Best effort: at worst the next load rebuilds (a Zig cache hit).
            }
            return lib;
        } catch (IOException e) {
            throw new JabrException("could not run Zig (" + zig + "): " + e.getMessage(), e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new JabrException("interrupted while running Zig", e);
        }
    }

    /**
     * Cross-process lock around checking and building the library, shared by every Jabr binding:
     * an exclusive lock on byte 0 of {@code <prefix>/.jabr-build.lock} (an fcntl record lock on
     * POSIX, as the other bindings take, and LockFileEx on Windows). The OS drops it when the
     * holder exits, so there is no timeout; closing the returned channel releases it. The file is
     * never truncated or deleted. Callers hold {@link #jvmBuildMonitor}, so this JVM never asks
     * twice (which would throw OverlappingFileLockException). {@code announced}: the wait was
     * already reported (by {@link ThreadsLock}).
     */
    static FileChannel buildLock(Path prefix, boolean announced) {
        Path path = prefix.resolve(".jabr-build.lock");
        FileChannel ch = null;
        try {
            Files.createDirectories(prefix);
            // Never readable by other users: a read-only descriptor is enough to hold an fcntl read
            // lock, and so to stall every build here forever.
            Set<OpenOption> options =
                    Set.of(StandardOpenOption.CREATE, StandardOpenOption.READ, StandardOpenOption.WRITE);
            ch = path.getFileSystem().supportedFileAttributeViews().contains("posix")
                    ? FileChannel.open(path, options,
                            PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rw-rw----")))
                    : FileChannel.open(path, options);
            if (ch.tryLock(0, 1, false) == null) {
                if (!announced) System.err.println("jabr: waiting for another build in " + prefix);
                ch.lock(0, 1, false);
            }
            return ch;
        } catch (IOException | OverlappingFileLockException e) {
            closeQuietly(ch);
            throw new JabrException("could not lock " + path + " (the Jabr build lock): " + e, e);
        }
    }

    /**
     * The flock every other Jabr binding takes on {@code <prefix>/.jabr-build-threads.lock}
     * before the record lock (Linux, macOS, FreeBSD). Record locks belong to the process, so
     * without it a build by another binding in this JVM (C++, Python or Go code loaded through
     * JNI or FFM) would "hold" the record lock along with this one, both would build at once, and
     * whichever closed its descriptor first would release the lock for the other. FileChannel
     * cannot flock, so libc is called through FFM. Taken under {@link #jvmBuildMonitor}; a
     * failure is an error, as for the record lock.
     */
    static final class ThreadsLock {
        private static final String OS = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        private static final boolean LINUX = OS.startsWith("linux");
        private static final boolean FREEBSD = OS.startsWith("freebsd");
        /** Where the other bindings flock (Go skips it on AIX and Solaris; Windows needs none). */
        static final boolean SUPPORTED = LINUX || FREEBSD || OS.startsWith("mac");
        private static final int O_RDWR = 2, LOCK_EX = 2, LOCK_NB = 4, EINTR = 4;
        private static final int O_CLOEXEC = LINUX ? 0x80000 : FREEBSD ? 0x100000 : 0x1000000;
        private static final int EWOULDBLOCK = LINUX ? 11 : 35;
        /** How the JVM encodes file names for the OS. */
        private static final java.nio.charset.Charset PATH_CHARSET =
                java.nio.charset.Charset.forName(System.getProperty("sun.jnu.encoding", "UTF-8"));

        /** The descriptor to close (-1: none) and whether the wait was reported. */
        final int fd;
        final boolean waited;

        private ThreadsLock(int fd, boolean waited) {
            this.fd = fd;
            this.waited = waited;
        }

        /** libc's open, flock and close, with errno captured (loaded on first use). */
        private static final class Libc {
            static final Linker LINKER = Linker.nativeLinker();
            static final StructLayout STATE = Linker.Option.captureStateLayout();
            static final VarHandle ERRNO = STATE.varHandle(MemoryLayout.PathElement.groupElement("errno"));
            // open is variadic; without O_CREAT its mode argument is never read.
            static final MethodHandle OPEN = handle("open", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
            static final MethodHandle FLOCK = handle("flock", FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_INT));
            static final MethodHandle CLOSE = handle("close", FunctionDescriptor.of(JAVA_INT, JAVA_INT));

            private static MethodHandle handle(String name, FunctionDescriptor desc) {
                MemorySegment sym = LINKER.defaultLookup().find(name)
                        .orElseThrow(() -> new UnsatisfiedLinkError("libc has no " + name));
                return LINKER.downcallHandle(sym, desc, Linker.Option.captureCallState("errno"));
            }
        }

        static ThreadsLock acquire(Path prefix) {
            if (!SUPPORTED) return new ThreadsLock(-1, false);
            Path path = prefix.resolve(".jabr-build-threads.lock");
            int fd = -1;
            try (Arena arena = Arena.ofConfined()) {
                Files.createDirectories(prefix);
                // Created here (never readable by other users: a read-only descriptor is enough to
                // hold a flock), then opened through libc, close-on-exec.
                try {
                    Files.createFile(path, PosixFilePermissions.asFileAttribute(
                            PosixFilePermissions.fromString("rw-rw----")));
                } catch (java.nio.file.FileAlreadyExistsException e) {
                    // Opened below.
                }
                MemorySegment state = arena.allocate(Libc.STATE);
                fd = (int) Libc.OPEN.invokeExact(state, arena.allocateFrom(path.toString(), PATH_CHARSET),
                        O_RDWR | O_CLOEXEC);
                if (fd < 0) throw new IOException("open failed (errno " + errno(state) + ")");
                boolean waited = false;
                if ((int) Libc.FLOCK.invokeExact(state, fd, LOCK_EX | LOCK_NB) != 0) {
                    int err = errno(state);
                    if (err != EWOULDBLOCK && err != EINTR) throw new IOException("flock failed (errno " + err + ")");
                    System.err.println("jabr: waiting for another build in " + prefix);
                    waited = true;
                    while ((int) Libc.FLOCK.invokeExact(state, fd, LOCK_EX) != 0) {
                        err = errno(state);
                        if (err != EINTR) throw new IOException("flock failed (errno " + err + ")");
                    }
                }
                return new ThreadsLock(fd, waited);
            } catch (Throwable e) {
                new ThreadsLock(fd, false).release();
                if (e instanceof VirtualMachineError err) throw err;
                throw new JabrException("could not lock " + path + " (the Jabr build lock): " + e, e);
            }
        }

        private static int errno(MemorySegment state) {
            return (int) Libc.ERRNO.get(state, 0L);
        }

        /** Closing the descriptor releases the flock. */
        void release() {
            if (fd < 0) return;
            try (Arena arena = Arena.ofConfined()) {
                int unused = (int) Libc.CLOSE.invokeExact(arena.allocate(Libc.STATE), fd);
            } catch (Throwable ignored) {
                // close does not throw.
            }
        }
    }

    /**
     * A monitor for the build lock on {@code prefix} shared by every copy of this class in the JVM
     * (interned strings are JVM-wide). Each class loader that loads these bindings has its own
     * ensureLibrary lock, and file locks belong to the JVM: a second copy would fail with
     * OverlappingFileLockException, and closing its channel would release the first copy's lock
     * (closing any descriptor of a file drops the process's record locks on it).
     */
    static Object jvmBuildMonitor(Path prefix) {
        Path key = prefix.toAbsolutePath().normalize();
        try {
            Files.createDirectories(key);
            key = key.toRealPath();
        } catch (IOException e) {
            // buildLock reports it.
        }
        return ("jabr build lock " + key).intern();
    }

    private static void closeQuietly(FileChannel ch) {
        try {
            if (ch != null) ch.close();
        } catch (IOException ignored) {
            // The lock goes with the channel regardless.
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
        // These bindings call only jabr_f64_*, so f64 is always built (as R adds f64 and c64).
        if (!List.of(spec.split(",")).contains("f64")) spec += ",f64";
        // The types the existing library must export: the explicit request,
        // or f64 alone (another binding may have built it without f64).
        String required = explicitTypes ? spec : "f64";
        String need = explicitTypes ? "JABR_TYPES=" + spec : "f64 (the only type the Java bindings use)";
        String lib = findLib(builtLibDir(nativeDir));
        boolean autoBuild = envFlag("JABR_AUTO_BUILD", true);
        boolean force = envFlag("JABR_REBUILD", false);
        boolean needsBuild = lib == null;
        if (autoBuild && !needsBuild) {
            if (force || !usable(nativeDir, lib, required)) needsBuild = true;
        }
        if (autoBuild && needsBuild) {
            Path prefix = nativeDir.resolve("zig-out");
            // Held until the library is built and dated, so another process
            // never builds in between or loads a library from another build.
            synchronized (jvmBuildMonitor(prefix)) {
                // The flock first and the record lock second, as in every binding.
                ThreadsLock threads = ThreadsLock.acquire(prefix);
                FileChannel lock;
                try {
                    lock = buildLock(prefix, threads.waited);
                } catch (JabrException e) {
                    threads.release();
                    throw e;
                }
                try {
                    // Checked again under the lock: another process may have just
                    // built what is needed, and the types record may have changed.
                    lib = findLib(builtLibDir(nativeDir));
                    if (lib != null && !force && usable(nativeDir, lib, required)) return lib;
                    // Keep every type the existing library exports, so a rebuild
                    // never drops types another binding sharing native/ relies on.
                    String built = lib == null ? null : builtTypes(nativeDir);
                    return buildNative(nativeDir, built == null ? spec : normalizeTypes(built + "," + spec));
                } catch (JabrException e) {
                    if (lib == null || e instanceof RequestedZigException) throw e;
                    // A needed rebuild that fails is an error, never a reason to run
                    // the existing, older library; JABR_AUTO_BUILD=0 uses it as is.
                    throw new JabrException("rebuilding " + lib
                            + " failed (set JABR_AUTO_BUILD=0 to use the existing library as is): "
                            + e.getMessage(), e);
                } finally {
                    // The record lock first, so no other copy of Jabr in this process takes the
                    // flock while this one still holds the record lock.
                    closeQuietly(lock);
                    threads.release();
                }
            }
        }
        if (lib != null) {
            // Also when automatic builds are off: a library lacking a
            // required type is reported at load time. A library with no types
            // record and no JABR_TYPES request is used as is (as in the C++,
            // Go and Rust loaders): binding its f64 functions fails loudly if
            // they are absent.
            if ((explicitTypes || builtTypes(nativeDir) != null) && lacksTypes(nativeDir, required)) {
                throw new JabrException(lib + " was not built for " + need
                        + "; rebuild it with `zig build lib -Dtypes=" + spec
                        + "` in native/ or enable JABR_AUTO_BUILD");
            }
            return lib;
        }
        throw new JabrException("libjabr was not found in " + builtLibDir(nativeDir)
                + "; build `zig build lib` in native/, set JABR_LIB, or enable JABR_AUTO_BUILD");
    }
}
