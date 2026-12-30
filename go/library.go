package jabr

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	buildMarker = ".jabr-types"
	abiVersion  = 3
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

func findNativeDir() string {
	if d := os.Getenv("JABR_NATIVE_DIR"); d != "" {
		if isNativeDir(d) {
			return d
		}
	}
	var candidates []string
	if _, file, _, ok := runtime.Caller(0); ok {
		candidates = append(candidates, filepath.Join(filepath.Dir(file), "..", "native"))
	}
	if exe, err := os.Executable(); err == nil {
		candidates = append(candidates, filepath.Join(filepath.Dir(exe), "native"))
	}
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates,
			filepath.Join(wd, "native"),
			filepath.Join(wd, "..", "native"),
		)
	}
	for _, c := range candidates {
		c = filepath.Clean(c)
		if isNativeDir(c) {
			return c
		}
	}
	return ""
}

func isNativeDir(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, "build.zig"))
	return err == nil
}

func normalizeTypes(raw string) (string, error) {
	if strings.TrimSpace(raw) == "" {
		raw = "f32,f64"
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
	for _, part := range strings.Split(raw, ",") {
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

func libFresh(nativeDir, lib, spec string) bool {
	st, err := os.Stat(lib)
	if err != nil {
		return false
	}
	markerPath := filepath.Join(filepath.Dir(lib), buildMarker)
	marker, err := os.ReadFile(markerPath)
	if err != nil || strings.TrimSpace(string(marker)) != spec {
		return false
	}
	return !st.ModTime().Before(newestSourceMtime(nativeDir))
}

func zigExecutable() string {
	if z := os.Getenv("JABR_ZIG"); z != "" {
		return z
	}
	return "zig"
}

func zigAvailable(zig string) bool {
	if strings.ContainsAny(zig, `/\`) {
		_, err := os.Stat(zig)
		return err == nil
	}
	_, err := exec.LookPath(zig)
	return err == nil
}

func buildNative(nativeDir, spec string) error {
	zig := zigExecutable()
	if !zigAvailable(zig) {
		return fmt.Errorf("Zig (%s) is not installed; install Zig 0.17+ or set JABR_ZIG", zig)
	}
	cmd := exec.Command(zig, "build", "lib", "-Dtypes="+spec)
	cmd.Dir = nativeDir
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		detail := strings.TrimSpace(out.String())
		if detail == "" {
			return fmt.Errorf("`zig build lib -Dtypes=%s` failed in %s: %w", spec, nativeDir, err)
		}
		return fmt.Errorf("`zig build lib -Dtypes=%s` failed in %s: %w\n%s", spec, nativeDir, err, detail)
	}
	lib := filepath.Join(nativeDir, "zig-out", "lib", libFileNames()[0])
	if _, err := os.Stat(lib); err != nil {
		return fmt.Errorf("`zig build lib -Dtypes=%s` succeeded but did not produce %s", spec, lib)
	}
	markerPath := filepath.Join(nativeDir, "zig-out", "lib", buildMarker)
	if err := os.WriteFile(markerPath, []byte(spec), 0o644); err != nil {
		return fmt.Errorf("could not write %s: %w", markerPath, err)
	}
	return nil
}

func findBuiltLib(nativeDir string) string {
	for _, name := range libFileNames() {
		p := filepath.Join(nativeDir, "zig-out", "lib", name)
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

func resolveLibrary() (string, error) {
	if p := os.Getenv("JABR_LIB"); p != "" {
		st, err := os.Stat(p)
		if err != nil {
			return "", fmt.Errorf("JABR_LIB=%q: %w", p, err)
		}
		if st.IsDir() {
			for _, name := range libFileNames() {
				cand := filepath.Join(p, name)
				if _, err := os.Stat(cand); err == nil {
					return cand, nil
				}
			}
			return "", fmt.Errorf("JABR_LIB=%q does not contain libjabr", p)
		}
		return p, nil
	}

	nativeDir := findNativeDir()
	if nativeDir == "" {
		return "", fmt.Errorf("could not locate Jabr's native/ directory; clone the Jabr repository, build `zig build lib` in native/, and set JABR_LIB to the library, or set JABR_NATIVE_DIR")
	}
	spec, err := normalizeTypes(os.Getenv("JABR_TYPES"))
	if err != nil {
		return "", err
	}
	lib := findBuiltLib(nativeDir)
	if lib != "" && libFresh(nativeDir, lib, spec) {
		return lib, nil
	}
	zig := zigExecutable()
	if zigAvailable(zig) {
		if err := buildNative(nativeDir, spec); err != nil {
			if lib != "" && !libFresh(nativeDir, lib, spec) {
				// Keep the diagnostic focused on the failed build.
				return "", err
			}
			return "", err
		}
		return findBuiltLib(nativeDir), nil
	}
	if lib != "" {
		// Use an existing build if Zig is not installed.
		return lib, nil
	}
	return "", fmt.Errorf("libjabr was not found in %s and Zig 0.17+ (%s) is not available; install Zig, build with `zig build lib -Dtypes=%s`, or set JABR_LIB", nativeDir, zig, spec)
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

// AvailableTags lists the scalar type tags compiled into libjabr.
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
	sort.Strings(tags) // deterministic, though already in ABI order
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
