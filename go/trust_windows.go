//go:build windows

package jabr

import (
	"fmt"
	"syscall"
	"unsafe"
)

var procGetNamedSecurityInfoW = syscall.NewLazyDLL("advapi32.dll").NewProc("GetNamedSecurityInfoW")

const (
	seFileObject             = 1
	ownerSecurityInformation = 1
)

// trustedOwner reports whether sid is SYSTEM, Administrators or
// TrustedInstaller, identified by SID since their names are localized.
func trustedOwner(sid string) bool {
	switch sid {
	case "S-1-5-18", "S-1-5-32-544", "S-1-5-80-956008885-3418522649-1831038044-1851102863-2271500212":
		return true
	}
	return false
}

func untrustedTree(resolved string) string {
	me, err := currentUserSID()
	if err != nil {
		return fmt.Sprintf("this process's user could not be read (%v)", err)
	}
	return walkTree(resolved, func(p string, _ bool) string {
		sid, err := ownerSID(p)
		if err != nil {
			return fmt.Sprintf("the owner of %s could not be read (%v)", p, err)
		}
		if sid == me || trustedOwner(sid) {
			return ""
		}
		return fmt.Sprintf("%s is owned by another account (%s)", p, sid)
	})
}

func currentUserSID() (string, error) {
	token, err := syscall.OpenCurrentProcessToken()
	if err != nil {
		return "", err
	}
	defer token.Close()
	u, err := token.GetTokenUser()
	if err != nil {
		return "", err
	}
	return u.User.Sid.String()
}

// ownerSID is the string form (S-1-...) of the SID that owns path.
func ownerSID(path string) (string, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return "", err
	}
	var owner *syscall.SID
	var sd uintptr
	rc, _, _ := procGetNamedSecurityInfoW.Call(uintptr(unsafe.Pointer(p)), seFileObject, ownerSecurityInformation,
		uintptr(unsafe.Pointer(&owner)), 0, 0, 0, uintptr(unsafe.Pointer(&sd)))
	if rc != 0 {
		return "", syscall.Errno(rc)
	}
	defer syscall.LocalFree(syscall.Handle(sd))
	if owner == nil {
		return "", fmt.Errorf("it has no owner")
	}
	return owner.String()
}
