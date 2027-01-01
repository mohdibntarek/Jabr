/* The trust check for a native/ tree found from the Swift package's
   compile-time #filePath (see jabr_swift_untrusted in jabr_shim.h). */
#ifndef _WIN32
/* getpwuid_r, getgrgid_r, realpath and S_ISVTX under a strict -std=c11. */
#define _DEFAULT_SOURCE 1
#endif
#include "jabr_shim.h"

#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
/* After windows.h. */
#include <aclapi.h>
#include <sddl.h>
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif
#else
#include <errno.h>
#include <grp.h>
#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static int reason(char *why, size_t len, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(why, len, fmt, ap);
    va_end(ap);
    return 1;
}

#ifdef _WIN32
/* The string form (S-1-...) of sid into out, or "" when it cannot be read. */
static void sid_string(PSID sid, char *out, size_t len) {
    LPWSTR s = NULL;
    size_t i = 0;
    out[0] = '\0';
    if (sid == NULL || !ConvertSidToStringSidW(sid, &s)) return;
    for (; s[i] != 0 && i + 1 < len; i++) out[i] = (char)s[i]; /* ASCII */
    out[i] = '\0';
    LocalFree(s);
}

static void current_user_sid(char *out, size_t len) {
    HANDLE token = NULL;
    DWORD size = 0;
    out[0] = '\0';
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return;
    GetTokenInformation(token, TokenUser, NULL, 0, &size);
    if (size > 0) {
        TOKEN_USER *user = (TOKEN_USER *)malloc(size); /* malloc: aligned for its pointers */
        if (user != NULL && GetTokenInformation(token, TokenUser, user, size, &size))
            sid_string(user->User.Sid, out, len);
        free(user);
    }
    CloseHandle(token);
}

/* SYSTEM, Administrators, TrustedInstaller (by SID: their names are
   localized), this user and, above the tree's parent (ancestor), LOCAL
   SERVICE and NETWORK SERVICE. */
static int trusted_sid(const char *sid, int ancestor, const char *me) {
    static const char *const trusted[] = {"S-1-5-18", "S-1-5-32-544",
                                          "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"};
    size_t i;
    for (i = 0; i < sizeof(trusted) / sizeof(trusted[0]); i++)
        if (strcmp(sid, trusted[i]) == 0) return 1;
    if (ancestor && (strcmp(sid, "S-1-5-19") == 0 || strcmp(sid, "S-1-5-20") == 0)) return 1;
    return sid[0] != '\0' && strcmp(sid, me) == 0;
}

/* As in native/tools/fetch-zig.ps1 and the other bindings: a trusted owner,
   and no allow entry granting write, delete or ACL rights ($writeMask;
   above the parent only rename rights, $renameMask, in entries that apply
   to the directory itself) to anyone else but CREATOR OWNER. */
static int untrusted_acl(const wchar_t *p, int ancestor, const char *me, PSID owner, PACL dacl, char *why,
                         size_t len) {
    const DWORD mask = ancestor ? 0x500D0040 : 0x500D0156;
    char sid[256];
    DWORD i;
    sid_string(owner, sid, sizeof(sid));
    if (!trusted_sid(sid, ancestor, me))
        return reason(why, len, "%ls is owned by another account (%s)", p, sid[0] ? sid : "unknown");
    if (dacl == NULL) return reason(why, len, "%ls has no access control list, so everyone can write to it", p);
    for (i = 0; i < dacl->AceCount; i++) {
        void *ace = NULL;
        const ACE_HEADER *header;
        if (!GetAce(dacl, i, &ace)) return reason(why, len, "the access control list of %ls could not be read", p);
        header = (const ACE_HEADER *)ace;
        if (header->AceType == ACCESS_DENIED_ACE_TYPE || header->AceType == ACCESS_DENIED_CALLBACK_ACE_TYPE)
            continue;
        if (header->AceType != ACCESS_ALLOWED_ACE_TYPE && header->AceType != ACCESS_ALLOWED_CALLBACK_ACE_TYPE)
            return reason(why, len, "%ls has an access control entry of unsupported type %u", p,
                          (unsigned)header->AceType);
        /* Inherit-only entries apply to what is inside, not to an ancestor. */
        if (ancestor && (header->AceFlags & INHERIT_ONLY_ACE)) continue;
        if ((((const ACCESS_ALLOWED_ACE *)ace)->Mask & mask) == 0) continue;
        sid_string((PSID)&((ACCESS_ALLOWED_ACE *)ace)->SidStart, sid, sizeof(sid));
        if (strcmp(sid, "S-1-3-0") != 0 && !trusted_sid(sid, ancestor, me))
            return reason(why, len, ancestor ? "%s can rename or replace %ls" : "%s can write to %ls",
                          sid[0] ? sid : "an unreadable account", p);
    }
    return 0;
}

static int untrusted_path(const wchar_t *p, int ancestor, const char *me, char *why, size_t len) {
    PSID owner = NULL;
    PACL dacl = NULL;
    PSECURITY_DESCRIPTOR sd = NULL;
    int rc;
    DWORD err = GetNamedSecurityInfoW(p, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                                      &owner, NULL, &dacl, NULL, &sd);
    if (err != ERROR_SUCCESS)
        return reason(why, len, "the owner and permissions of %ls could not be read (error %lu)", p,
                      (unsigned long)err);
    rc = untrusted_acl(p, ancestor, me, owner, dacl, why, len);
    LocalFree(sd);
    return rc;
}

int jabr_swift_untrusted(const char *path, char *why, size_t len) {
    wchar_t given[MAX_PATH * 4], real[MAX_PATH * 4];
    wchar_t *p = real;
    char me[256];
    HANDLE h;
    DWORD n;
    size_t end;
    int rc;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, given, MAX_PATH * 4) <= 0)
        return reason(why, len, "its path is not valid UTF-8 or too long");
    /* Resolved through symlinks and junctions, as the loader will open it. */
    h = CreateFileW(given, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                    FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h == INVALID_HANDLE_VALUE) return reason(why, len, "it could not be opened (error %lu)", (unsigned long)GetLastError());
    n = GetFinalPathNameByHandleW(h, real, MAX_PATH * 4, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    CloseHandle(h);
    if (n == 0 || n >= MAX_PATH * 4) return reason(why, len, "it could not be resolved");
    if (wcsncmp(p, L"\\\\?\\", 4) == 0) p += 4;
    /* A local drive only (C:\...): a share's owners are another machine's. */
    if (!(((p[0] >= L'A' && p[0] <= L'Z') || (p[0] >= L'a' && p[0] <= L'z')) && p[1] == L':' && p[2] == L'\\'))
        return reason(why, len, "%ls is not on a local drive", p);
    current_user_sid(me, sizeof(me));
    if (me[0] == '\0') return reason(why, len, "this process's user could not be read");
    /* The resolved path, left in why when trusted (reason() replaces it
       otherwise). */
    if (len > INT_MAX || WideCharToMultiByte(CP_UTF8, 0, p, -1, why, (int)len, NULL, NULL) <= 0)
        return reason(why, len, "its resolved path is too long");
    /* The tree, its parent, and (ancestor) each directory above them up to
       the drive root. */
    for (int depth = 0;; depth++) {
        rc = untrusted_path(p, depth >= 2, me, why, len);
        if (rc != 0) return rc;
        end = wcslen(p);
        if (end <= 3) return 0;
        while (end > 3 && p[end - 1] != L'\\') end--;
        p[end > 3 ? end - 1 : 3] = 0;
    }
}
#else
/* The overflow uid inside a user namespace (anything but the identity map),
   or -1 outside one. */
static long overflow_uid(void) {
    FILE *f = fopen("/proc/self/uid_map", "r");
    char line[256];
    int lines = 0, identity = 0;
    unsigned long long inside, outside, count;
    long uid = 65534;
    if (f == NULL) return -1;
    while (fgets(line, sizeof(line), f) != NULL) {
        lines++;
        if (sscanf(line, "%llu %llu %llu", &inside, &outside, &count) == 3 && inside == 0 && outside == 0 &&
            count == 4294967295ULL)
            identity = 1;
    }
    fclose(f);
    if (lines == 1 && identity) return -1;
    f = fopen("/proc/sys/kernel/overflowuid", "r");
    if (f != NULL) {
        if (fscanf(f, "%ld", &uid) != 1 || uid < 0) uid = 65534;
        fclose(f);
    }
    return uid;
}

/* Whether gid is this user's private group (named after the user), which a
   umask of 002 (the default for such groups on Debian and Ubuntu) makes
   group-writable. */
static int private_group(gid_t gid) {
    size_t size = 16384;
    for (;;) {
        char *buf = (char *)malloc(size);
        struct passwd pw, *pwp = NULL;
        struct group gr, *grp = NULL;
        char user[256];
        int e, yes = 0;
        if (buf == NULL) return 0;
        e = getpwuid_r(geteuid(), &pw, buf, size, &pwp);
        if (e == 0 && pwp != NULL) {
            snprintf(user, sizeof(user), "%s", pwp->pw_name);
            e = getgrgid_r(gid, &gr, buf, size, &grp);
            if (e == 0) yes = grp != NULL && strcmp(user, grp->gr_name) == 0;
        }
        free(buf);
        if (e != ERANGE || size >= (1u << 20)) return yes;
        size *= 2;
    }
}

static int untrusted_path(const char *p, int ancestor, long overflow, char *why, size_t len) {
    struct stat st;
    if (stat(p, &st) != 0) return reason(why, len, "%s could not be checked (%s)", p, strerror(errno));
    if (!(st.st_uid == geteuid() || st.st_uid == 0 || (ancestor && overflow >= 0 && (long)st.st_uid == overflow)))
        return reason(why, len, "%s is owned by another user (uid %ld)", p, (long)st.st_uid);
    if (ancestor && (st.st_mode & S_ISVTX)) return 0;
    if (st.st_mode & S_IWOTH) return reason(why, len, "other users can write to %s", p);
    if ((st.st_mode & S_IWGRP) && !private_group(st.st_gid)) return reason(why, len, "its group can write to %s", p);
    return 0;
}

int jabr_swift_untrusted(const char *path, char *why, size_t len) {
    char *real = realpath(path, NULL);
    long overflow = overflow_uid();
    int rc, ancestor = 0;
    char *slash;
    if (real == NULL) return reason(why, len, "it could not be resolved (%s)", strerror(errno));
    /* The resolved path, left in why when trusted (reason() replaces it
       otherwise). */
    if (strlen(real) >= len) {
        free(real);
        return reason(why, len, "its resolved path is too long");
    }
    memcpy(why, real, strlen(real) + 1);
    /* The tree, its parent, and (ancestor) each directory above them. */
    for (int depth = 0;; depth++) {
        rc = untrusted_path(real, ancestor, overflow, why, len);
        if (rc != 0 || strcmp(real, "/") == 0) break;
        slash = strrchr(real, '/');
        if (slash == real) slash[1] = '\0';
        else *slash = '\0';
        ancestor = depth >= 1;
    }
    free(real);
    return rc;
}
#endif
