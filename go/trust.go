package jabr

import (
	"fmt"
	"path/filepath"
)

// requireTrusted refuses a native/ tree found from this file's compile-time
// path unless no other user can replace it. That path is the build
// machine's: a program built in C:\src\Jabr or under /tmp finds a native/
// tree planted at the same path on every machine it runs on. As in the Java
// loader and native/tools/fetch-zig.sh, the tree, its parent and every
// directory above them must be owned by this user or root and not writable
// by other users or by a group other than this user's private one; above
// the parent, a sticky directory owned by root or this user (such as /tmp)
// is fine, and inside a user namespace so is the overflow user (nobody) that
// unmapped owners show as. On Windows, as in native/tools/fetch-zig.ps1,
// each must be owned, by SID, by this user, Administrators, SYSTEM or
// TrustedInstaller (above the parent also LOCAL or NETWORK SERVICE), and no
// allow entry in its DACL may give anyone else write, delete or ACL rights
// (above the parent, rename rights in entries that apply to it).
func requireTrusted(dir string) error {
	var why string
	resolved, err := filepath.EvalSymlinks(dir)
	if err == nil {
		resolved, err = filepath.Abs(resolved)
	}
	if err != nil {
		why = fmt.Sprintf("it could not be resolved (%v)", err)
	} else {
		why = untrustedTree(resolved)
	}
	if why == "" {
		return nil
	}
	return fmt.Errorf("not using the native/ directory %s: %s, so someone else could replace libjabr or build.zig there; set JABR_NATIVE_DIR to a Jabr native/ directory only you can write to, or JABR_LIB", dir, why)
}

// walkTree checks resolved, its parent and each directory above them (ancestor
// from the parent's parent on), with check reporting why one is not trusted
// ("" when it is).
func walkTree(resolved string, check func(p string, ancestor bool) string) string {
	p := resolved
	for depth := 0; ; depth++ {
		if why := check(p, depth >= 2); why != "" {
			return why
		}
		up := filepath.Dir(p)
		if up == p {
			return ""
		}
		p = up
	}
}
