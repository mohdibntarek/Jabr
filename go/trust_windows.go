//go:build windows

package jabr

import (
	"fmt"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

var (
	procGetNamedSecurityInfoW     = syscall.NewLazyDLL("advapi32.dll").NewProc("GetNamedSecurityInfoW")
	procGetFinalPathNameByHandleW = syscall.NewLazyDLL("kernel32.dll").NewProc("GetFinalPathNameByHandleW")
)

const (
	seFileObject             = 1
	ownerSecurityInformation = 1
	daclSecurityInformation  = 4

	aceAllowed        = 0x0
	aceDenied         = 0x1
	aceAllowedCB      = 0x9
	aceDeniedCB       = 0xA
	aceInheritOnly    = 0x8
	creatorOwnerSID   = "S-1-3-0"
	trustedWriteMask  = 0x500D0156 // fetch-zig.ps1's $writeMask
	trustedRenameMask = 0x500D0040 // fetch-zig.ps1's $renameMask

	fileShareAll = 0x7 // FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
	maxLongPath  = 32768
)

// resolveTree returns dir with every symlink and junction resolved, as the
// loader opens it (filepath.EvalSymlinks leaves junctions in place since Go
// 1.23). Only a path on a local drive qualifies: the owners and ACLs a share
// (or a mapped network drive, which resolves to one) reports are the
// server's, decided by whoever answers for its name.
func resolveTree(dir string) (string, error) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	p, err := syscall.UTF16PtrFromString(abs)
	if err != nil {
		return "", err
	}
	h, err := syscall.CreateFile(p, 0, fileShareAll, nil, syscall.OPEN_EXISTING, syscall.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return "", err
	}
	defer syscall.CloseHandle(h)
	buf := make([]uint16, maxLongPath)
	// Flags 0: FILE_NAME_NORMALIZED | VOLUME_NAME_DOS.
	n, _, callErr := procGetFinalPathNameByHandleW.Call(uintptr(h), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)), 0)
	if n == 0 {
		return "", callErr
	}
	if n >= uintptr(len(buf)) {
		return "", fmt.Errorf("its resolved path is too long")
	}
	final := strings.TrimPrefix(syscall.UTF16ToString(buf[:n]), `\\?\`)
	// A drive letter (VolumeName is "C:"), not UNC\server\share\...
	if len(filepath.VolumeName(final)) != 2 || len(final) < 3 || final[2] != '\\' {
		return "", fmt.Errorf("%s is not on a local drive", final)
	}
	return final, nil
}

// trustedSID reports whether sid is SYSTEM, Administrators, TrustedInstaller
// (identified by SID since their names are localized) or me and, above the
// tree's parent (ancestor), LOCAL SERVICE or NETWORK SERVICE.
func trustedSID(sid string, ancestor bool, me string) bool {
	switch sid {
	case "S-1-5-18", "S-1-5-32-544", "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464":
		return true
	case "S-1-5-19", "S-1-5-20":
		return ancestor
	}
	return sid != "" && sid == me
}

// As in native/tools/fetch-zig.ps1 and the other bindings: each directory
// must have a trusted owner, and no allow entry in its DACL may grant write,
// delete or ACL rights to anyone else but CREATOR OWNER; above the parent
// only rename rights, in entries that apply to the directory itself, count.
func untrustedTree(resolved string) string {
	me, err := currentUserSID()
	if err != nil {
		return fmt.Sprintf("this process's user could not be read (%v)", err)
	}
	return walkTree(resolved, func(p string, ancestor bool) string {
		why, err := untrustedACL(p, ancestor, me)
		if err != nil {
			return fmt.Sprintf("the owner and permissions of %s could not be read (%v)", p, err)
		}
		return why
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

// untrustedACL reports why path's owner or DACL is not trusted ("" when it
// is).
func untrustedACL(path string, ancestor bool, me string) (string, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return "", err
	}
	var owner *syscall.SID
	var dacl *byte
	var sd uintptr
	rc, _, _ := procGetNamedSecurityInfoW.Call(uintptr(unsafe.Pointer(p)), seFileObject,
		ownerSecurityInformation|daclSecurityInformation, uintptr(unsafe.Pointer(&owner)), 0,
		uintptr(unsafe.Pointer(&dacl)), 0, uintptr(unsafe.Pointer(&sd)))
	if rc != 0 {
		return "", syscall.Errno(rc)
	}
	defer syscall.LocalFree(syscall.Handle(sd))
	if owner == nil {
		return "", fmt.Errorf("it has no owner")
	}
	sid, err := owner.String()
	if err != nil {
		return "", err
	}
	if !trustedSID(sid, ancestor, me) {
		return fmt.Sprintf("%s is owned by another account (%s)", path, sid), nil
	}
	if dacl == nil {
		return path + " has no access control list, so everyone can write to it", nil
	}
	// ACL: revision, padding, AclSize (uint16), AceCount (uint16), padding.
	// Each ACE: AceType, AceFlags, AceSize (uint16), Mask (uint32), SID.
	header := unsafe.Slice(dacl, 8)
	acl := unsafe.Slice(dacl, int(header[2])|int(header[3])<<8)
	count := int(header[4]) | int(header[5])<<8
	mask := uint32(trustedWriteMask)
	if ancestor {
		mask = trustedRenameMask
	}
	off := 8
	for i := 0; i < count; i++ {
		if off+4 > len(acl) {
			return "", fmt.Errorf("its access control list is malformed")
		}
		kind, flags, size := acl[off], acl[off+1], int(acl[off+2])|int(acl[off+3])<<8
		if size < 4 || off+size > len(acl) {
			return "", fmt.Errorf("its access control list is malformed")
		}
		ace := acl[off : off+size]
		off += size
		switch kind {
		case aceDenied, aceDeniedCB:
			continue
		case aceAllowed, aceAllowedCB:
		default:
			return fmt.Sprintf("%s has an access control entry of unsupported type %d", path, kind), nil
		}
		// Inherit-only entries apply to what is inside, not to an ancestor.
		if ancestor && flags&aceInheritOnly != 0 {
			continue
		}
		if size < 16 {
			return "", fmt.Errorf("its access control list is malformed")
		}
		rights := uint32(ace[4]) | uint32(ace[5])<<8 | uint32(ace[6])<<16 | uint32(ace[7])<<24
		if rights&mask == 0 {
			continue
		}
		who, err := (*syscall.SID)(unsafe.Pointer(&ace[8])).String()
		if err != nil {
			return "", err
		}
		if who != creatorOwnerSID && !trustedSID(who, ancestor, me) {
			if ancestor {
				return fmt.Sprintf("%s can rename or replace %s", who, path), nil
			}
			return fmt.Sprintf("%s can write to %s", who, path), nil
		}
	}
	return "", nil
}
