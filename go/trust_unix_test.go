//go:build aix || darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd || solaris

package jabr

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A native/ tree found from the compile-time path that other users could
// replace is refused.
func TestRequireTrusted(t *testing.T) {
	root := t.TempDir()
	native := filepath.Join(root, "mid", "native")
	if err := os.MkdirAll(native, 0o755); err != nil {
		t.Fatal(err)
	}
	chmod := func(p string, mode os.FileMode) {
		t.Helper()
		if err := os.Chmod(p, mode); err != nil {
			t.Fatal(err)
		}
	}
	chmod(root, 0o755)
	chmod(filepath.Join(root, "mid"), 0o755)
	if err := requireTrusted(native); err != nil {
		t.Fatalf("a private native/ tree: %v", err)
	}
	chmod(root, 0o777)
	if err := requireTrusted(native); err == nil || !strings.Contains(err.Error(), "other users can write") {
		t.Fatalf("a world-writable ancestor should be refused, got %v", err)
	}
	chmod(root, 0o777|os.ModeSticky)
	if err := requireTrusted(native); err != nil {
		t.Fatalf("a sticky ancestor (like /tmp): %v", err)
	}
	chmod(filepath.Join(root, "mid"), 0o777|os.ModeSticky)
	if err := requireTrusted(native); err == nil || !strings.Contains(err.Error(), "other users can write") {
		t.Fatalf("a world-writable parent should be refused even when sticky, got %v", err)
	}
	chmod(filepath.Join(root, "mid"), 0o755)
	chmod(root, 0o755)
}
