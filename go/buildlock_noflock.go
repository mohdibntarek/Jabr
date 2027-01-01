//go:build aix || illumos || solaris || windows

package jabr

import "os"

// lockThreads is a no-op where Go has no flock (aix, illumos, solaris) and on
// Windows, whose LockFileEx locks belong to a handle, so copies of Jabr in
// one process already exclude each other.
func lockThreads(f *os.File, wait bool) (bool, error) { return true, nil }

const needThreadsLock = false
