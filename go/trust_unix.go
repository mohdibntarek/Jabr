//go:build aix || darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd || solaris

package jabr

import (
	"fmt"
	"os"
	"os/user"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// resolveTree returns dir, absolute, with every symlink resolved.
func resolveTree(dir string) (string, error) {
	resolved, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return "", err
	}
	return filepath.Abs(resolved)
}

func untrustedTree(resolved string) string {
	overflow := overflowUID()
	me := uint32(os.Geteuid())
	return walkTree(resolved, func(p string, ancestor bool) string {
		st, err := os.Stat(p)
		if err != nil {
			return fmt.Sprintf("%s could not be checked (%v)", p, err)
		}
		sys, ok := st.Sys().(*syscall.Stat_t)
		if !ok {
			return fmt.Sprintf("the owner of %s could not be read", p)
		}
		uid, mode := uint32(sys.Uid), uint32(sys.Mode)
		if uid != me && uid != 0 && !(ancestor && overflow >= 0 && int64(uid) == overflow) {
			return fmt.Sprintf("%s is owned by another user (uid %d)", p, uid)
		}
		if ancestor && mode&0o1000 != 0 { // sticky
			return ""
		}
		if mode&0o002 != 0 {
			return "other users can write to " + p
		}
		if mode&0o020 != 0 && !privateGroup(uint32(sys.Gid)) {
			return "its group can write to " + p
		}
		return ""
	})
}

// overflowUID is the overflow uid inside a user namespace (anything but the
// identity map), or -1 outside one.
func overflowUID() int64 {
	m, err := os.ReadFile("/proc/self/uid_map")
	if err != nil {
		return -1
	}
	lines := strings.Split(strings.TrimSpace(string(m)), "\n")
	if len(lines) == 1 && strings.Join(strings.Fields(lines[0]), " ") == "0 0 4294967295" {
		return -1
	}
	if b, err := os.ReadFile("/proc/sys/kernel/overflowuid"); err == nil {
		if v, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64); err == nil && v >= 0 {
			return v
		}
	}
	return 65534
}

// privateGroup reports whether gid is this user's private group (named
// after the user), which a umask of 002 (the default for such groups on
// Debian and Ubuntu) makes group-writable.
func privateGroup(gid uint32) bool {
	u, err := user.LookupId(strconv.Itoa(os.Geteuid()))
	if err != nil {
		return false
	}
	g, err := user.LookupGroupId(strconv.FormatUint(uint64(gid), 10))
	return err == nil && g.Name == u.Username
}
