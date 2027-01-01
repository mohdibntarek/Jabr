//go:build aix || darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd || solaris

package jabr

import (
	"errors"
	"os"
	"syscall"
)

// lockFileByte takes an exclusive fcntl record lock on byte 0 of f, waiting
// for it when wait is set (F_SETLKW); otherwise it reports false when another
// process holds it.
func lockFileByte(f *os.File, wait bool) (bool, error) {
	lk := syscall.Flock_t{Type: syscall.F_WRLCK, Whence: 0, Start: 0, Len: 1}
	cmd := syscall.F_SETLK
	if wait {
		cmd = syscall.F_SETLKW
	}
	for {
		err := syscall.FcntlFlock(f.Fd(), cmd, &lk)
		switch {
		case err == nil:
			return true, nil
		case errors.Is(err, syscall.EINTR):
			continue
		case !wait && (errors.Is(err, syscall.EACCES) || errors.Is(err, syscall.EAGAIN)):
			return false, nil
		default:
			return false, err
		}
	}
}
