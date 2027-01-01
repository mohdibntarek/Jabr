package jabr

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"
)

const (
	// Zig records the -Dtypes selection next to the library it installs.
	buildMarker = "libjabr.types"
	abiVersion  = 4
)

var allTypeTags = []string{
	"f16", "f32", "f64", "f80", "f128",
	"c16", "c32", "c64", "c80", "c128",
}

var (
	libMu       sync.Mutex
	libLoaded   bool
	libErr      error
	libPathUsed string
)

func libFileNames() []string {
	switch runtime.GOOS {
	case "windows":
		return []string{"jabr.dll", "libjabr.dll"}
	case "darwin":
		return []string{"libjabr.dylib", "libjabr.so"}
	default:
		return []string{"libjabr.so"}
	}
}

func findNativeDir() (string, error) {
	// A blank value counts as unset, as in the other loaders.
	if d := strings.TrimSpace(os.Getenv("JABR_NATIVE_DIR")); d != "" {
		if isNativeDir(d) {
			return d, nil
		}
		// An explicit override is never silently replaced by another tree.
		return "", fmt.Errorf("JABR_NATIVE_DIR=%q is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)", d)
	}
	// Exactly the repository layout: go/library.go -> native/, from this
	// file's compile-time path. Never the working directory, an arbitrary
	// ancestor or the executable's directory (a program under /tmp would find
	// a planted /tmp/native), and never a relative path (-trimpath records
	// "module/go/library.go", which would be resolved against the working
	// directory): whoever controls them could plant a native/ tree whose
	// library would be loaded, or whose build.zig `zig build` would run. Set
	// JABR_NATIVE_DIR or JABR_LIB instead.
	_, file, _, ok := runtime.Caller(0)
	if !ok || !filepath.IsAbs(file) {
		return "", nil
	}
	dir := filepath.Dir(filepath.Clean(file))
	if filepath.Base(dir) != "go" {
		return "", nil
	}
	if c := filepath.Join(filepath.Dir(dir), "native"); isNativeDir(c) {
		// The compile-time path is the build machine's, so the tree there
		// must be one no other user can replace (see requireTrusted).
		if err := requireTrusted(c); err != nil {
			return "", err
		}
		return c, nil
	}
	return "", nil
}

// isNativeDir reports whether dir is Jabr's Zig source directory. Automatic
// builds run `zig build` there, which executes build.zig, so an unrelated Zig
// project's native/build.zig must never qualify.
func isNativeDir(dir string) bool {
	for _, rel := range []string{"build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig"} {
		st, err := os.Stat(filepath.Join(dir, filepath.FromSlash(rel)))
		if err != nil || st.IsDir() {
			return false
		}
	}
	return true
}

func normalizeTypes(raw string) (string, error) {
	if strings.TrimSpace(raw) == "" {
		raw = "all"
	}
	known := make(map[string]bool, len(allTypeTags))
	for _, t := range allTypeTags {
		known[t] = true
	}
	seen := make(map[string]bool)
	var out []string
	add := func(t string) {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	// Tags are separated by commas or whitespace, as in the types record.
	parts := strings.FieldsFunc(raw, func(r rune) bool { return r == ',' || unicode.IsSpace(r) })
	for _, part := range parts {
		s := strings.ToLower(strings.TrimSpace(part))
		if s == "" {
			continue
		}
		if s == "all" || s == "*" {
			for _, t := range allTypeTags {
				add(t)
			}
			continue
		}
		if !known[s] {
			return "", fmt.Errorf("unknown scalar type %q in JABR_TYPES", s)
		}
		add(s)
	}
	if len(out) == 0 {
		return "", fmt.Errorf("JABR_TYPES must list at least one scalar type")
	}
	return strings.Join(out, ","), nil
}

func newestSourceMtime(nativeDir string) time.Time {
	var newest time.Time
	check := func(path string) {
		if st, err := os.Stat(path); err == nil && st.ModTime().After(newest) {
			newest = st.ModTime()
		}
	}
	check(filepath.Join(nativeDir, "build.zig"))
	check(filepath.Join(nativeDir, "include", "jabr.h"))
	srcDir := filepath.Join(nativeDir, "src")
	_ = filepath.WalkDir(srcDir, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(path, ".zig") {
			check(path)
		}
		return nil
	})
	return newest
}

// envFlag parses a boolean environment variable. Unset or blank means def;
// an unrecognized value (a typo such as "flase") is an error.
func envFlag(name string, def bool) (bool, error) {
	raw := os.Getenv(name)
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return def, nil
	case "1", "true", "yes", "on":
		return true, nil
	case "0", "false", "no", "off":
		return false, nil
	default:
		return def, fmt.Errorf("%s=%q is not a boolean (use 1/true/yes/on or 0/false/no/off)", name, raw)
	}
}

func libUsable(nativeDir, lib, spec string) bool {
	st, err := os.Stat(lib)
	if err != nil {
		return false
	}
	// Always checked, also with JABR_TYPES unset (spec is then every type): another
	// binding may have built a library without types this one uses, and such a
	// library is then rebuilt.
	built, ok := builtTypes(nativeDir)
	if !ok || !coversTypes(built, spec) {
		return false
	}
	return !st.ModTime().Before(newestSourceMtime(nativeDir))
}

// builtTypes reads Zig's types record (the raw -Dtypes string) for the native
// build and normalizes it the way capi.zig reads it: tags separated by commas,
// spaces or tabs, with an empty record meaning every type. An unreadable or
// invalid record is reported as not ok.
func builtTypes(nativeDir string) (string, bool) {
	marker, err := os.ReadFile(filepath.Join(nativeDir, "zig-out", "lib", buildMarker))
	if err != nil {
		return "", false
	}
	fields := strings.FieldsFunc(string(marker), func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\n' || r == '\r'
	})
	built, err := normalizeTypes(strings.Join(fields, ","))
	if err != nil {
		return "", false
	}
	return built, true
}

// lacksTypes reports whether Zig's types record for the native build is
// missing (or unreadable) or does not include every type in spec.
func lacksTypes(nativeDir, spec string) bool {
	built, ok := builtTypes(nativeDir)
	if !ok {
		return true
	}
	have := map[string]bool{}
	for _, t := range strings.Split(built, ",") {
		have[t] = true
	}
	for _, t := range strings.Split(spec, ",") {
		if !have[t] {
			return true
		}
	}
	return false
}

// buildSpec is the -Dtypes for an automatic rebuild: the requested types plus
// every type the existing library already exports, so a rebuild never drops
// types another binding sharing native/zig-out relies on.
func buildSpec(nativeDir, lib, spec string) string {
	if lib == "" {
		return spec
	}
	built, ok := builtTypes(nativeDir)
	if !ok {
		return spec
	}
	union, err := normalizeTypes(built + "," + spec)
	if err != nil {
		return spec
	}
	return union
}

// zigExecutable is JABR_ZIG (or zig). Zig runs with its working directory in
// native/, so a relative path is made absolute against ours first; if that
// fails it is an error, since run as given it would name a path in native/.
func zigExecutable() (string, error) {
	z := strings.TrimSpace(os.Getenv("JABR_ZIG"))
	if z == "" {
		return "zig", nil
	}
	if strings.ContainsAny(z, `/\`) && !filepath.IsAbs(z) {
		abs, err := filepath.Abs(z)
		if err != nil {
			return "", &requestedZigError{fmt.Errorf("cannot resolve JABR_ZIG=%s to an absolute path: %w", z, err)}
		}
		return abs, nil
	}
	return z, nil
}

// zigAvailable reports whether zig names an executable. LookPath checks a
// path as given (on Windows also with the PATHEXT suffixes, so C:\zig\zig
// finds zig.exe) and searches PATH for a bare name.
func zigAvailable(zig string) bool {
	_, err := exec.LookPath(zig)
	return err == nil
}

// requestedZigError reports that the Zig JABR_ZIG names cannot be run. It is
// reported as is: an explicit choice is never treated as "Zig is not
// installed".
type requestedZigError struct{ err error }

func (e *requestedZigError) Error() string { return e.err.Error() }
func (e *requestedZigError) Unwrap() error { return e.err }

// pinnedZig returns the Zig release pinned in native/tools/zig-pins.txt:
// fetch-zig.sh (fetch-zig.ps1 on Windows) reuses the per-user cached copy or
// downloads it, verified against the pinned SHA-256, and prints its path. It
// returns "" when JABR_ZIG_DOWNLOAD=0 turns downloading off (`zig` on PATH is
// used instead). The script's messages go straight to stderr.
func pinnedZig(nativeDir string) (string, error) {
	tools := filepath.Join(nativeDir, "tools")
	var script string
	var cmd *exec.Cmd
	if runtime.GOOS == "windows" {
		script = filepath.Join(tools, "fetch-zig.ps1")
		// By its full path: a bare name could resolve to a planted
		// powershell.exe in the current directory.
		root := os.Getenv("SystemRoot")
		if root == "" {
			return "", fmt.Errorf("SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary")
		}
		cmd = exec.Command(filepath.Join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script)
	} else {
		script = filepath.Join(tools, "fetch-zig.sh")
		cmd = exec.Command("/bin/sh", script)
	}
	if st, err := os.Stat(script); err != nil || st.IsDir() {
		return "", fmt.Errorf("%s, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary", script)
	}
	cmd.Stderr = os.Stderr
	out, err := cmd.Output()
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) && exitErr.ExitCode() == 3 {
		return "", nil
	}
	if err != nil && !errors.As(err, &exitErr) {
		// It did not start at all, so it printed nothing.
		return "", fmt.Errorf("could not run %s: %w", script, err)
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	path := strings.TrimSpace(lines[len(lines)-1])
	if err != nil || path == "" {
		return "", fmt.Errorf("getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use zig on PATH")
	}
	// fetch-zig always prints an absolute path; anything else is not run.
	if !filepath.IsAbs(path) {
		return "", fmt.Errorf("%s printed %q, not an absolute Zig path", script, path)
	}
	return path, nil
}

func buildNative(nativeDir, spec string) error {
	zig, err := zigExecutable()
	if err != nil {
		return err
	}
	requested := strings.TrimSpace(os.Getenv("JABR_ZIG")) != ""
	fromPin := false
	if !requested {
		// By default the pinned Zig release, so the build uses the Zig
		// version Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses zig on PATH.
		pinned, err := pinnedZig(nativeDir)
		if err != nil {
			return err
		}
		if pinned != "" {
			zig = pinned
			fromPin = true
		}
	}
	start := time.Now()
	if !zigAvailable(zig) {
		if requested {
			return &requestedZigError{fmt.Errorf("the requested Zig %s (JABR_ZIG) was not found or is not executable", zig)}
		}
		if fromPin {
			return fmt.Errorf("the pinned Zig %s from native/tools/fetch-zig is not executable; delete it to download it again, or set JABR_ZIG", zig)
		}
		return fmt.Errorf("JABR_ZIG_DOWNLOAD=0 turns off downloading Zig, and %s is not installed; install Zig 0.17+ or set JABR_ZIG", zig)
	}
	cmd := exec.Command(zig, "build", "lib", "-Dtypes="+spec)
	cmd.Dir = nativeDir
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		var exitErr *exec.ExitError
		if requested && !errors.As(err, &exitErr) {
			// It did not start at all (as opposed to a failed build).
			return &requestedZigError{fmt.Errorf("could not run the requested Zig %s (JABR_ZIG): %w", zig, err)}
		}
		detail := strings.TrimSpace(out.String())
		if detail == "" {
			return fmt.Errorf("`zig build lib -Dtypes=%s` failed in %s: %w", spec, nativeDir, err)
		}
		return fmt.Errorf("`zig build lib -Dtypes=%s` failed in %s: %w\n%s", spec, nativeDir, err, detail)
	}
	lib := filepath.Join(builtLibDir(nativeDir), libFileNames()[0])
	if _, err := os.Stat(lib); err != nil {
		return fmt.Errorf("`zig build lib -Dtypes=%s` succeeded but did not produce %s", spec, lib)
	}
	// Zig keeps a cached library's old mtime when sources were touched but
	// not changed; date the library to the build start (not now), so a source
	// saved during the build still looks newer and triggers the next rebuild.
	_ = os.Chtimes(lib, start, start)
	return nil
}

// coversTypes reports whether the normalized type list built has every tag in
// want. A library with extra types is still fresh: only a missing type forces a
// rebuild, so bindings that request different sets (f64-only ones add f64)
// never rebuild in turn.
func coversTypes(built, want string) bool {
	have := map[string]bool{}
	for _, t := range strings.Split(built, ",") {
		have[t] = true
	}
	for _, t := range strings.Split(want, ",") {
		if !have[t] {
			return false
		}
	}
	return true
}

// builtLibDir is where `zig build lib` installs the shared library: Zig puts
// Windows DLLs in zig-out/bin (import libraries stay in zig-out/lib).
func builtLibDir(nativeDir string) string {
	if runtime.GOOS == "windows" {
		return filepath.Join(nativeDir, "zig-out", "bin")
	}
	return filepath.Join(nativeDir, "zig-out", "lib")
}

func findBuiltLib(nativeDir string) string {
	for _, name := range libFileNames() {
		p := filepath.Join(builtLibDir(nativeDir), name)
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

// lockedBuild builds libjabr in nativeDir under the build lock every binding
// takes on zig-out (see buildlock_*.go). A process that waited for another
// one checks again with the library and types record as they are now, and
// skips the build when that one already produced what is needed. Load holds
// libMu, so goroutines of this process never build at once (fcntl locks
// belong to the process).
func lockedBuild(nativeDir, spec string, force bool) error {
	unlock, err := lockBuildPrefix(filepath.Join(nativeDir, "zig-out"))
	if err != nil {
		return err
	}
	defer unlock()
	lib := findBuiltLib(nativeDir)
	if lib != "" && !force && libUsable(nativeDir, lib, spec) {
		return nil
	}
	return buildNative(nativeDir, buildSpec(nativeDir, lib, spec))
}

// lockBuildPrefix takes the cross-process build lock for the Zig install
// prefix: an exclusive lock on byte 0 of <prefix>/.jabr-build.lock, a POSIX
// record lock (never flock, which Linux keeps apart from the fcntl locks
// Java can take) or LockFileEx on Windows. If the lock is busy it says so on
// stderr and waits, with no timeout: the OS releases it when the holder
// exits. The file is never deleted. The returned func releases the lock.
// lockFileMode: the lock files are never readable by other users, since a
// read-only descriptor is enough to hold a flock or an fcntl read lock, and
// so to stall every build in the prefix forever.
const lockFileMode = 0o660

func lockBuildPrefix(prefix string) (func(), error) {
	path := filepath.Join(prefix, ".jabr-build.lock")
	if err := os.MkdirAll(prefix, 0o777); err != nil {
		return nil, fmt.Errorf("cannot create the build lock %s: %w", path, err)
	}
	announced := false
	take := func(f *os.File, lock func(*os.File, bool) (bool, error)) error {
		ok, err := lock(f, false)
		if err == nil && !ok {
			if !announced {
				fmt.Fprintf(os.Stderr, "jabr: waiting for another build in %s\n", prefix)
				announced = true
			}
			_, err = lock(f, true)
		}
		return err
	}
	// The record lock belongs to the whole process, so other copies of Jabr
	// in it (e.g. C++ or Swift plugins) would "hold" it too, and the first to
	// close its descriptor would release it for all. A flock on a separate
	// file, held per open file, excludes them first, as those bindings do.
	var threads *os.File
	if needThreadsLock {
		tpath := filepath.Join(prefix, ".jabr-build-threads.lock")
		t, err := os.OpenFile(tpath, os.O_RDWR|os.O_CREATE, lockFileMode)
		if err != nil {
			return nil, fmt.Errorf("cannot open the build lock %s: %w", tpath, err)
		}
		if err := take(t, lockThreads); err != nil {
			t.Close()
			return nil, fmt.Errorf("cannot lock %s: %w", tpath, err)
		}
		threads = t
	}
	release := func() {
		if threads != nil {
			threads.Close()
		}
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, lockFileMode)
	if err != nil {
		release()
		return nil, fmt.Errorf("cannot open the build lock %s: %w", path, err)
	}
	if err := take(f, lockFileByte); err != nil {
		f.Close()
		release()
		return nil, fmt.Errorf("cannot lock %s: %w", path, err)
	}
	// The record lock is released first.
	return func() { f.Close(); release() }, nil
}

func resolveLibrary() (string, error) {
	if p := strings.TrimSpace(os.Getenv("JABR_LIB")); p != "" {
		st, err := os.Stat(p)
		if err != nil {
			return "", fmt.Errorf("JABR_LIB=%q: %w", p, err)
		}
		if st.IsDir() {
			for _, name := range libFileNames() {
				cand := filepath.Join(p, name)
				if _, err := os.Stat(cand); err == nil {
					// Absolute, like the file case: Join(".", name) is a bare
					// name, which dlopen would look up in the system paths.
					if abs, err := filepath.Abs(cand); err == nil {
						return abs, nil
					}
					return cand, nil
				}
			}
			return "", fmt.Errorf("JABR_LIB=%q does not contain libjabr", p)
		}
		// An absolute path: dlopen would search the system library paths for
		// a bare name such as "libjabr.so" instead of using this file.
		if abs, err := filepath.Abs(p); err == nil {
			return abs, nil
		}
		return p, nil
	}

	nativeDir, err := findNativeDir()
	if err != nil {
		return "", err
	}
	if nativeDir == "" {
		return "", fmt.Errorf("could not locate Jabr's native/ directory; clone the Jabr repository, build `zig build lib` in native/, and set JABR_LIB to the library, or set JABR_NATIVE_DIR")
	}
	explicitRaw := strings.TrimSpace(os.Getenv("JABR_TYPES"))
	explicitTypes := explicitRaw != ""
	spec, err := normalizeTypes(explicitRaw)
	if err != nil {
		return "", err
	}
	lib := findBuiltLib(nativeDir)
	autoBuild, err := envFlag("JABR_AUTO_BUILD", true)
	if err != nil {
		return "", err
	}
	forceRebuild, err := envFlag("JABR_REBUILD", false)
	if err != nil {
		return "", err
	}
	needsBuild := lib == ""
	if autoBuild && !needsBuild {
		if forceRebuild || !libUsable(nativeDir, lib, spec) {
			needsBuild = true
		}
	}
	if autoBuild && needsBuild {
		buildErr := lockedBuild(nativeDir, spec, forceRebuild)
		if buildErr != nil {
			// A bad JABR_ZIG is reported as is: the setting needs fixing,
			// not the automatic build.
			var reqErr *requestedZigError
			if lib == "" || errors.As(buildErr, &reqErr) {
				return "", buildErr
			}
			// A needed rebuild that fails is an error, never a reason to run
			// the existing, older library; JABR_AUTO_BUILD=0 uses it as is.
			return "", fmt.Errorf("rebuilding %s failed (set JABR_AUTO_BUILD=0 to use the existing library as is): %w", lib, buildErr)
		} else {
			lib = findBuiltLib(nativeDir)
		}
	}
	if lib != "" {
		// Also when automatic builds are off: a library lacking a type that
		// JABR_TYPES explicitly requests is reported here, not at first use.
		if explicitTypes && lacksTypes(nativeDir, spec) {
			return "", fmt.Errorf("%s was not built for JABR_TYPES=%s; rebuild it with `zig build lib -Dtypes=%s` in %s or enable JABR_AUTO_BUILD", lib, spec, spec, nativeDir)
		}
		return lib, nil
	}
	zig, err := zigExecutable()
	if err != nil {
		return "", err
	}
	return "", fmt.Errorf("libjabr was not found in %s and Zig 0.17+ (%s) is not available; install Zig, build with `zig build lib -Dtypes=%s`, or set JABR_LIB (automatic builds: JABR_AUTO_BUILD, JABR_REBUILD)", nativeDir, zig, spec)
}

// Load ensures libjabr is available and loaded into the process. It builds the
// native Zig library automatically when it is missing or stale. Load is
// idempotent and safe for concurrent use.
func Load() error {
	libMu.Lock()
	defer libMu.Unlock()
	if libLoaded {
		return nil
	}
	if libErr != nil {
		// Allow retrying after the user fixes the environment/build.
		libErr = nil
	}
	path, err := resolveLibrary()
	if err != nil {
		libErr = err
		return err
	}
	if err := cLoadLibrary(path); err != nil {
		libErr = &Error{Op: "Load", Status: StatusInvalidArgument, Err: fmt.Errorf("%s: %w", path, err)}
		return libErr
	}
	if v := cVersion(); v != abiVersion {
		// Close it, so a retry after a rebuild opens the new library.
		cUnloadLibrary()
		libErr = &Error{Op: "Load", Status: StatusInvalidArgument, Err: fmt.Errorf("%s has ABI version %d; expected %d (rebuild with `zig build lib`)", path, v, abiVersion)}
		return libErr
	}
	libPathUsed = path
	libLoaded = true
	return nil
}

// LibPath returns the path of the libjabr loaded by Load.
func LibPath() string {
	libMu.Lock()
	defer libMu.Unlock()
	return libPathUsed
}

// Version returns the C ABI version of the loaded libjabr.
func Version() (int, error) {
	if err := Load(); err != nil {
		return 0, err
	}
	return cVersion(), nil
}

// HasType reports whether the loaded libjabr was compiled with kernels for the
// scalar type tag (for example "f64" or "c64").
func HasType(tag string) (bool, error) {
	if err := Load(); err != nil {
		return false, err
	}
	return cHasType(tag), nil
}

// AvailableTags lists the scalar type tags compiled into libjabr, sorted
// lexicographically.
func AvailableTags() ([]string, error) {
	if err := Load(); err != nil {
		return nil, err
	}
	var tags []string
	for _, t := range allTypeTags {
		if cHasType(t) {
			tags = append(tags, t)
		}
	}
	sort.Strings(tags) // lexicographic order (c128, c16, ..., f64, f80), not ABI order
	return tags, nil
}

// ScalarSize returns the byte size of a scalar type tag.
func ScalarSize(tag string) (int, error) {
	if err := Load(); err != nil {
		return 0, err
	}
	return cScalarSize(tag)
}

// ScalarAlign returns the alignment of a scalar type tag.
func ScalarAlign(tag string) (int, error) {
	if err := Load(); err != nil {
		return 0, err
	}
	return cScalarAlign(tag)
}

func errUncompiledType(tag string) error {
	tags, err := AvailableTags()
	if err != nil {
		return err
	}
	return fmt.Errorf("scalar type %q is not compiled into libjabr (compiled: %s); rebuild with `zig build lib -Dtypes=all` or set JABR_TYPES=all", tag, strings.Join(tags, ", "))
}
