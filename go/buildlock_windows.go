//go:build windows

package jabr

import (
	"errors"
	"os"
	"syscall"
	"unsafe"
)

var procLockFileEx = syscall.NewLazyDLL("kernel32.dll").NewProc("LockFileEx")

const (
	lockfileFailImmediately = 0x1
	lockfileExclusiveLock   = 0x2
	errorLockViolation      = syscall.Errno(33)
)

// lockFileByte takes an exclusive LockFileEx lock on byte 0 of f, waiting for
// it when wait is set; otherwise it reports false when another process holds
// it.
func lockFileByte(f *os.File, wait bool) (bool, error) {
	flags := uintptr(lockfileExclusiveLock)
	if !wait {
		flags |= lockfileFailImmediately
	}
	var ol syscall.Overlapped // Offset 0
	r, _, err := procLockFileEx.Call(f.Fd(), flags, 0, 1, 0, uintptr(unsafe.Pointer(&ol)))
	if r != 0 {
		return true, nil
	}
	if !wait && errors.Is(err, errorLockViolation) {
		return false, nil
	}
	return false, err
}
