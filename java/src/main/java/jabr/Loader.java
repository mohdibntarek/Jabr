package jabr;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_INT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.SymbolLookup;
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
import java.nio.file.attribute.PosixFileAttributeView;
import java.nio.file.attribute.PosixFileAttributes;
import java.nio.file.attribute.PosixFilePermission;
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
        // The known layouts only, relative to these classes: javac -d
        // <repo>/java-build (as documented), or Maven's <repo>/java/target
        // (classes/ or a jar). Never the working directory or an open-ended
        // climb. The code location is arbitrary, though (java-build under
        // /tmp would find a planted /tmp/native), so the tree must also be
        // one only this user (or root) can change.
        List<Path> candidates = new ArrayList<>();
        try {
            Path loc = Paths.get(Loader.class.getProtectionDomain().getCodeSource().getLocation().toURI())
                    .toAbsolutePath().normalize();
            Path base = Files.isDirectory(loc) ? loc : loc.getParent();
            if (base != null) {
                candidates.add(base.resolveSibling("native"));
                Path target = hasName(base, "classes") ? base.getParent() : base;
                if (hasName(target, "target") && hasName(target.getParent(), "java"))
                    candidates.add(target.getParent().resolveSibling("native"));
            }
        } catch (URISyntaxException | RuntimeException ignored) {
        }
        for (Path c : candidates) {
            // The resolved tree is used from then on.
            if (isNativeDir(c)) return requireTrusted(c);
        }
        return null;
    }

    private static boolean hasName(Path p, String name) {
        return p != null && p.getFileName() != null && p.getFileName().toString().equals(name);
    }

    // Like native/tools/fetch-zig.sh: a discovered native/ tree, its parent
    // and every directory above them must be owned by this user or root and
    // not writable by others or by a group other than this user's private
    // one (above the parent, a sticky directory owned by root or this user,
    // such as /tmp, is fine). Whoever could write to any of them could put
    // another libjabr or build.zig in its place. On Windows, as in
    // native/tools/fetch-zig.ps1, each must be owned (by SID) by this user,
    // Administrators, SYSTEM or TrustedInstaller (above the parent also LOCAL
    // or NETWORK SERVICE), and no allow entry in its DACL may give anyone else
    // write, delete or ACL rights (above the parent, rename rights in entries
    // that apply to it). Only a local drive qualifies there: the owners and
    // ACLs a share reports are the server's, decided by whoever answers for
    // its name. Returns the resolved tree, which callers use from then on:
    // the path as given may pass through links, in directories that are not
    // checked, which could be repointed after the check.
    static Path requireTrusted(Path dir) {
        String why;
        Path real = dir;
        try {
            real = dir.toRealPath();
            boolean posix = Files.getFileAttributeView(real, PosixFileAttributeView.class) != null;
            int overflow = posix ? overflowUid() : -1;
            why = posix ? null : WinSid.notLocal(real);
            if (why == null) why = untrusted(real, false, -1);
            if (why == null) why = untrusted(real.getParent(), false, -1);
            for (Path a = real.getParent().getParent(); why == null && a != null; a = a.getParent())
                why = untrusted(a, true, overflow);
        } catch (IOException | RuntimeException | LinkageError e) {
            why = real + "'s owner and permissions could not be checked (" + e + ")";
        }
        if (why != null)
            throw new JabrException("not using the native/ directory " + real + ": " + why
                    + ", so someone else could replace libjabr or build.zig there; set JABR_NATIVE_DIR"
                    + " to a Jabr native/ directory only you can write to, or JABR_LIB");
        return real;
    }

    // Inside a user namespace (a Flatpak sandbox, a rootless container,
    // unprivileged Apptainer), a directory whose owner is not mapped into it,
    // such as the host's root-owned /home, shows as the kernel's overflow
    // user (nobody), which is then also trusted as the owner of a directory
    // above the parent, as in fetch-zig.sh. -1 outside one (the identity map)
    // or off Linux.
    static int overflowUid() {
        Path map = Path.of("/proc/self/uid_map");
        if (!Files.isReadable(map)) return -1;
        try {
            List<String> lines = Files.readAllLines(map);
            if (lines.size() == 1 && lines.get(0).trim().matches("0\\s+0\\s+4294967295")) return -1;
            try {
                // readAllLines: readString trusts the size /proc reports and truncates.
                return Integer.parseInt(Files.readAllLines(Path.of("/proc/sys/kernel/overflowuid")).get(0).trim());
            } catch (IOException | RuntimeException e) {
                return 65534;
            }
        } catch (IOException e) {
            return -1;
        }
    }

    private static String untrusted(Path p, boolean ancestor, int overflow) throws IOException {
        PosixFileAttributeView view = Files.getFileAttributeView(p, PosixFileAttributeView.class);
        if (view == null) return WinSid.untrusted(p, ancestor);
        // By uid, as in the other bindings: a uid without a passwd entry (a
        // container run with --user) has no name to compare.
        int uid = (Integer) Files.getAttribute(p, "unix:uid");
        String me = System.getProperty("user.name", "");
        boolean ownerOk = uid == Euid.EUID || uid == 0 || (ancestor && overflow >= 0 && uid == overflow);
        if (!ownerOk) return p + " is owned by another user (uid " + uid + ")";
        if (ancestor && (((Integer) Files.getAttribute(p, "unix:mode")) & 01000) != 0) return null;
        PosixFileAttributes attrs = view.readAttributes();
        Set<PosixFilePermission> perms = attrs.permissions();
        if (perms.contains(PosixFilePermission.OTHERS_WRITE)) return "other users can write to " + p;
        // Group-writable is fine for this user's private group (named after
        // it), which a umask of 002 (the default for such groups on Debian
        // and Ubuntu) gives every checkout.
        if (perms.contains(PosixFilePermission.GROUP_WRITE) && !attrs.group().getName().equals(me))
            return "its group can write to " + p;
        return null;
    }

    /** This process's effective uid, from libc (POSIX only). */
    static final class Euid {
        static final int EUID = euid();

        private Euid() {}

        private static int euid() {
            Linker linker = Linker.nativeLinker();
            MethodHandle geteuid = linker.downcallHandle(linker.defaultLookup().find("geteuid").orElseThrow(
                    () -> new UnsatisfiedLinkError("no geteuid in the C library")), FunctionDescriptor.of(JAVA_INT));
            try {
                return (int) geteuid.invokeExact();
            } catch (Throwable e) {
                if (e instanceof Error err) throw err;
                throw new IllegalStateException("geteuid failed (" + e + ")", e);
            }
        }
    }

    /**
     * Owner SIDs on Windows, read through advapi32: Java only exposes an
     * owner's localized account name ("VORDEFINIERT\Administratoren"), so
     * names cannot identify the well-known accounts.
     */
    static final class WinSid {
        /** SYSTEM, Administrators and TrustedInstaller. */
        static final Set<String> TRUSTED = Set.of("S-1-5-18", "S-1-5-32-544",
                "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464");
        private static final int SE_FILE_OBJECT = 1, OWNER_SECURITY_INFORMATION = 1, DACL_SECURITY_INFORMATION = 4;
        // fetch-zig.ps1's $writeMask and $renameMask.
        private static final int WRITE_MASK = 0x500D0156, RENAME_MASK = 0x500D0040;
        private static final int TOKEN_QUERY = 8, TOKEN_USER = 1;
        private static final Linker LINKER = Linker.nativeLinker();
        // Both are KnownDLLs, always loaded from System32.
        private static final SymbolLookup ADVAPI32 = SymbolLookup.libraryLookup("advapi32", Arena.global());
        private static final SymbolLookup KERNEL32 = SymbolLookup.libraryLookup("kernel32", Arena.global());
        private static final MethodHandle GET_NAMED_SECURITY_INFO = handle(ADVAPI32, "GetNamedSecurityInfoW",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
        private static final MethodHandle CONVERT_SID_TO_STRING = handle(ADVAPI32, "ConvertSidToStringSidW",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        private static final MethodHandle OPEN_PROCESS_TOKEN = handle(ADVAPI32, "OpenProcessToken",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
        private static final MethodHandle GET_TOKEN_INFORMATION = handle(ADVAPI32, "GetTokenInformation",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
        private static final MethodHandle GET_CURRENT_PROCESS = handle(KERNEL32, "GetCurrentProcess",
                FunctionDescriptor.of(ADDRESS));
        private static final MethodHandle CLOSE_HANDLE = handle(KERNEL32, "CloseHandle",
                FunctionDescriptor.of(JAVA_INT, ADDRESS));
        private static final MethodHandle LOCAL_FREE = handle(KERNEL32, "LocalFree",
                FunctionDescriptor.of(ADDRESS, ADDRESS));
        private static final MethodHandle GET_DRIVE_TYPE = handle(KERNEL32, "GetDriveTypeW",
                FunctionDescriptor.of(JAVA_INT, ADDRESS));
        private static final int DRIVE_REMOTE = 4;
        /** This process's user. */
        static final String CURRENT_USER = currentUser();

        private WinSid() {}

        private static MethodHandle handle(SymbolLookup lib, String name, FunctionDescriptor desc) {
            return LINKER.downcallHandle(lib.find(name).orElseThrow(
                    () -> new UnsatisfiedLinkError("no " + name + " in the Windows system libraries")), desc);
        }

        /** The string form (S-1-...) of the SID at sid. */
        private static String sidString(MemorySegment sid) throws Throwable {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ADDRESS);
                if ((int) CONVERT_SID_TO_STRING.invokeExact(sid, out) == 0)
                    throw new IOException("ConvertSidToStringSidW failed");
                MemorySegment str = out.get(ADDRESS, 0);
                try {
                    return str.reinterpret(Integer.MAX_VALUE).getString(0, StandardCharsets.UTF_16LE);
                } finally {
                    MemorySegment ignored = (MemorySegment) LOCAL_FREE.invokeExact(str);
                }
            }
        }

        /** TRUSTED, this user and, above the tree's parent, LOCAL SERVICE and NETWORK SERVICE. */
        static boolean trusted(String sid, boolean ancestor) {
            return TRUSTED.contains(sid) || (ancestor && (sid.equals("S-1-5-19") || sid.equals("S-1-5-20")))
                    || (!sid.isEmpty() && sid.equals(CURRENT_USER));
        }

        /** Why real is not on a local drive (C:\\, not a share or a mapped network drive), or null. */
        static String notLocal(Path real) {
            String root = real.getRoot() == null ? "" : real.getRoot().toString();
            char letter = root.isEmpty() ? 0 : Character.toLowerCase(root.charAt(0));
            if (root.length() == 3 && letter >= 'a' && letter <= 'z' && root.charAt(1) == ':'
                    && root.charAt(2) == '\\') {
                try (Arena arena = Arena.ofConfined()) {
                    int type = (int) GET_DRIVE_TYPE.invokeExact(arena.allocateFrom(root, StandardCharsets.UTF_16LE));
                    if (type != DRIVE_REMOTE) return null;
                } catch (Throwable e) {
                    if (e instanceof Error err) throw err;
                    return "the drive of " + real + " could not be checked (" + e + ")";
                }
            }
            return real + " is not on a local drive";
        }

        /** Why p's owner or DACL is not trusted, or null. */
        static String untrusted(Path p, boolean ancestor) throws IOException {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment owner = arena.allocate(ADDRESS);
                MemorySegment dacl = arena.allocate(ADDRESS);
                MemorySegment sd = arena.allocate(ADDRESS);
                int rc = (int) GET_NAMED_SECURITY_INFO.invokeExact(
                        arena.allocateFrom(p.toString(), StandardCharsets.UTF_16LE), SE_FILE_OBJECT,
                        OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION, owner, MemorySegment.NULL, dacl,
                        MemorySegment.NULL, sd);
                if (rc != 0) throw new IOException("GetNamedSecurityInfoW failed (error " + rc + ")");
                try {
                    return untrustedAcl(p, ancestor, owner.get(ADDRESS, 0), dacl.get(ADDRESS, 0));
                } finally {
                    MemorySegment ignored = (MemorySegment) LOCAL_FREE.invokeExact(sd.get(ADDRESS, 0));
                }
            } catch (IOException e) {
                throw e;
            } catch (Throwable e) {
                if (e instanceof Error err) throw err;
                throw new IOException(e);
            }
        }

        private static String untrustedAcl(Path p, boolean ancestor, MemorySegment owner, MemorySegment dacl)
                throws Throwable {
            if (owner.equals(MemorySegment.NULL)) throw new IOException("it has no owner");
            String sid = sidString(owner);
            if (!trusted(sid, ancestor)) return p + " is owned by another account (" + sid + ")";
            if (dacl.equals(MemorySegment.NULL)) return p + " has no access control list, so everyone can write to it";
            // ACL: revision, padding, AclSize, AceCount, padding. Each ACE:
            // AceType, AceFlags, AceSize, Mask, SID.
            MemorySegment header = dacl.reinterpret(8);
            int size = Short.toUnsignedInt(header.get(JAVA_SHORT_UNALIGNED, 2));
            int count = Short.toUnsignedInt(header.get(JAVA_SHORT_UNALIGNED, 4));
            MemorySegment acl = dacl.reinterpret(size);
            int mask = ancestor ? RENAME_MASK : WRITE_MASK;
            int off = 8;
            for (int i = 0; i < count; i++) {
                if (off + 4 > size) throw new IOException("its access control list is malformed");
                int type = Byte.toUnsignedInt(acl.get(JAVA_BYTE, off));
                int flags = Byte.toUnsignedInt(acl.get(JAVA_BYTE, off + 1));
                int aceSize = Short.toUnsignedInt(acl.get(JAVA_SHORT_UNALIGNED, off + 2));
                if (aceSize < 4 || off + aceSize > size) throw new IOException("its access control list is malformed");
                int ace = off;
                off += aceSize;
                if (type == 0x1 || type == 0xA) continue; // ACCESS_DENIED(_CALLBACK)
                if (type != 0x0 && type != 0x9) // ACCESS_ALLOWED(_CALLBACK)
                    return p + " has an access control entry of unsupported type " + type;
                // Inherit-only entries apply to what is inside, not to an ancestor.
                if (ancestor && (flags & 0x8) != 0) continue;
                if (aceSize < 16) throw new IOException("its access control list is malformed");
                if ((acl.get(JAVA_INT_UNALIGNED, ace + 4) & mask) == 0) continue;
                String who = sidString(acl.asSlice(ace + 8, aceSize - 8));
                if (!who.equals("S-1-3-0") && !trusted(who, ancestor))
                    return who + (ancestor ? " can rename or replace " : " can write to ") + p;
            }
            return null;
        }

        private static String currentUser() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment token = arena.allocate(ADDRESS);
                MemorySegment process = (MemorySegment) GET_CURRENT_PROCESS.invokeExact();
                if ((int) OPEN_PROCESS_TOKEN.invokeExact(process, TOKEN_QUERY, token) == 0)
                    throw new IllegalStateException("OpenProcessToken failed");
                MemorySegment handle = token.get(ADDRESS, 0);
                try {
                    // TOKEN_USER (a SID pointer and attributes) and the SID it points into.
                    MemorySegment info = arena.allocate(256, 8);
                    MemorySegment len = arena.allocate(JAVA_INT);
                    if ((int) GET_TOKEN_INFORMATION.invokeExact(handle, TOKEN_USER, info, (int) info.byteSize(), len) == 0)
                        throw new IllegalStateException("GetTokenInformation failed");
                    return sidString(info.get(ADDRESS, 0));
                } finally {
                    int ignored = (int) CLOSE_HANDLE.invokeExact(handle);
                }
            } catch (Throwable e) {
                if (e instanceof Error err) throw err;
                throw new IllegalStateException("could not read this process's user SID (" + e + ")", e);
            }
        }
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
