//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package jabr

import (
	"errors"
	"os"
	"syscall"
)

// lockThreads takes an exclusive flock on f, waiting for it when wait is set;
// otherwise it reports false when it is held elsewhere. flock is held per
// open file, so copies of Jabr in one process (which share its fcntl record
// locks) exclude each other with it.
func lockThreads(f *os.File, wait bool) (bool, error) {
	how := syscall.LOCK_EX
	if !wait {
		how |= syscall.LOCK_NB
	}
	for {
		err := syscall.Flock(int(f.Fd()), how)
		switch {
		case err == nil:
			return true, nil
		case errors.Is(err, syscall.EINTR):
			continue
		case !wait && errors.Is(err, syscall.EWOULDBLOCK):
			return false, nil
		default:
			return false, err
		}
	}
}

const needThreadsLock = true
